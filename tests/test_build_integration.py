"""End-to-end check of the real-data path: GeoTIFF frames + NEON-style crown CSV -> instances -> stage 3."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin  # noqa: E402

from treeheight.config import Config  # noqa: E402
from treeheight.data.build import build_dataset  # noqa: E402
from treeheight.data.instances import load_instance  # noqa: E402
from treeheight.data.synthetic import SyntheticParams, make_scene  # noqa: E402
from treeheight.geometry import ScaleCalibration, tree_height  # noqa: E402

LEFT, TOP, GSD, EPSG = 500000.0, 5000000.0, 0.1, 32614


def _write_frame(path: Path, rgb: np.ndarray) -> None:
    arr = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    s = arr.shape[-1]
    with rasterio.open(
        path, "w", driver="GTiff", height=s, width=s, count=3, dtype="uint8", crs=f"EPSG:{EPSG}", transform=from_origin(LEFT, TOP, GSD, GSD)
    ) as ds:
        ds.write(arr)


def _inputs(tmp_path):
    rng = np.random.default_rng(7)
    p = SyntheticParams(scene_px=1024, n_trees=(10, 14), radius_px=(14, 30), height_m=(5.0, 30.0), ray_steps=64, nadir_a_jitter_px=0.0, random_baseline_axis=False)
    calib = ScaleCalibration()
    scene = make_scene(rng, p, calib)

    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    name_a = "2019_SYNT_1_2019060112_FL001-0001_image.tif"
    name_b = "2019_SYNT_1_2019060112_FL002-0001_image.tif"
    _write_frame(frames_dir / name_a, scene["view_a"])
    _write_frame(frames_dir / name_b, scene["view_b"])
    # true camera positions (footprint centres would coincide because both frames cover the same window)
    nad = pd.DataFrame(
        [
            {"name": name_a, "nadir_x": LEFT + scene["nadir_a"][0] * GSD, "nadir_y": TOP - scene["nadir_a"][1] * GSD},
            {"name": name_b, "nadir_x": LEFT + scene["nadir_b"][0] * GSD, "nadir_y": TOP - scene["nadir_b"][1] * GSD},
        ]
    )
    nad.to_csv(tmp_path / "nadir.csv", index=False)

    # NEON-style crown csv from the crowns visible in view A
    rows = []
    for t in scene["trees"]:
        m = scene["seen_id_a"] == t["id"]
        if m.sum() < 40:
            continue
        ys, xs = np.nonzero(m)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        rows.append(
            {
                "left": LEFT + x0 * GSD, "bottom": TOP - y1 * GSD, "right": LEFT + x1 * GSD, "top": TOP - y0 * GSD,
                "score": 0.9, "label": "Tree", "height": float(np.percentile(scene["hf"][y0:y1, x0:x1], 99)), "area": float(m.sum()) * GSD**2,
                "shp_path": "/x/2019_SYNT_1_500000_4999000_image.shp", "geo_index": "500000_4999000", "Year": 2019, "Site": "SYNT",
            }
        )
    crowns = pd.DataFrame(rows)
    crowns.to_csv(tmp_path / "SYNT_2019.csv")
    return scene, calib, frames_dir, name_a, name_b


def test_build_dataset_from_geotiff_frames(tmp_path):
    scene, calib, frames_dir, name_a, name_b = _inputs(tmp_path)
    cfg = Config()
    index = build_dataset([tmp_path / "SYNT_2019.csv"], [frames_dir], tmp_path / "ds", cfg.data, cfg.geometry, nadir_csv=tmp_path / "nadir.csv", show_progress=False)
    stats = pd.read_json(tmp_path / "ds" / "build_stats.json")
    assert len(index) >= 1, stats
    assert (tmp_path / "ds" / "index.csv").exists()

    inst = load_instance(tmp_path / "ds" / index["instance"].iloc[0])
    assert inst.patch_a.shape == (3, 256, 256) and inst.orientation == "" and inst.epsg == EPSG
    assert abs(inst.baseline_m - calib.baseline_m) < 1e-3 and inst.baseline_vec_m[0] > 0
    assert 40 < inst.disp_offset_px < 50  # disparity of a 12 m tree for the NEON geometry
    assert inst.source_a == name_a and inst.source_b == name_b

    # stage 3 on the *true* disparity of the crop reproduces the label (the network only has to learn this map)
    with rasterio.open(frames_dir / name_a) as ds:
        row, col = ds.index(*inst.centroid_utm)
    win = (slice(row - 128, row + 128), slice(col - 128, col + 128))
    d_true = torch.as_tensor(calib.height_to_disparity(scene["seen_h_a"][win])).view(1, 1, 256, 256)
    h, z1, z0 = tree_height(d_true - inst.disp_offset_px, torch.tensor([inst.bbox_px]), calib, offset_px=torch.tensor([inst.disp_offset_px]))
    assert abs(float(h) - inst.height_m) < 1.5 and abs(float(z0)) < 0.5


def test_build_dataset_per_frame_altitude_and_run_meta(tmp_path):
    """Brief 25.09, B.1: the height of an instance is the mean of its two frames; a missing frame falls back to the
    site value; every build writes run_meta.json."""
    scene, calib, frames_dir, name_a, name_b = _inputs(tmp_path)
    cfg = Config()
    index = build_dataset([tmp_path / "SYNT_2019.csv"], [frames_dir], tmp_path / "ds_frame", cfg.data, cfg.geometry,
                          nadir_csv=tmp_path / "nadir.csv", show_progress=False, altitude_by_frame={name_a: 900.0, name_b: 1100.0})
    assert len(index) >= 1 and np.allclose(index["altitude_m"], 1000.0)
    inst = load_instance(tmp_path / "ds_frame" / index["instance"].iloc[0])
    assert inst.altitude_m == pytest.approx(1000.0)
    stats = pd.read_json(tmp_path / "ds_frame" / "build_stats.json", typ="series")["stats"]
    assert stats["altitude_by_frame"] == len(index) and stats["altitude_fallback"] == 0
    meta = pd.read_json(tmp_path / "ds_frame" / "run_meta.json", typ="series")
    assert meta["kind"] == "build_dataset" and meta["altitude_by_frame_n"] == 2

    idx2 = build_dataset([tmp_path / "SYNT_2019.csv"], [frames_dir], tmp_path / "ds_fallback", cfg.data, cfg.geometry,
                         nadir_csv=tmp_path / "nadir.csv", show_progress=False, altitude_by_site={"SYNT": 850.0},
                         altitude_by_frame={name_a: 900.0})
    assert np.allclose(idx2["altitude_m"], 850.0)
    stats2 = pd.read_json(tmp_path / "ds_fallback" / "build_stats.json", typ="series")["stats"]
    assert stats2["altitude_fallback"] == len(idx2) and stats2["altitude_by_frame"] == 0
