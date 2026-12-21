"""build_dataset(render=True): rendered DTM-orthorectified pairs with true parallax (journal 391), end to end on GeoTIFFs."""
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
from treeheight.data.build import calib_offset_px  # noqa: E402

LEFT, TOP, EPSG = 500000.0, 5000100.0, 32618


def _write(path: Path, arr: np.ndarray, res: float, dtype: str, nodata=None) -> None:
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=arr.shape[0], dtype=dtype,
                       crs=f"EPSG:{EPSG}", transform=from_origin(LEFT, TOP, res, res), nodata=nodata) as ds:
        ds.write(arr)


def test_rendered_build_has_true_parallax(tmp_path):
    rng = np.random.default_rng(3)
    tex = rng.integers(60, 160, size=(3, 1000, 1000), dtype=np.uint8)          # 100 x 100 m true orthophoto at 0.1 m
    tex[:, 498:502, 498:502] = np.array([0, 0, 255], dtype=np.uint8)[:, None, None]  # blue mark on the roof centre
    frames = tmp_path / "frames"; frames.mkdir()
    name_a, name_b = "2019_SYNT_1_2019060112_FL001-0001_image.tif", "2019_SYNT_1_2019060112_FL002-0001_image.tif"
    _write(frames / name_a, tex, 0.1, "uint8")
    _write(frames / name_b, tex, 0.1, "uint8")
    chm = np.zeros((1, 100, 100), dtype=np.float32)
    chm[0, 48:52, 48:52] = 20.0                                                 # a 20 m block under the mark
    chm_dir = tmp_path / "chm"; chm_dir.mkdir()
    _write(chm_dir / "NEON_D00_SYNT_DP3_500000_5000000_CHM.tif", chm, 1.0, "float32", nodata=-9999.0)
    cx, cy = LEFT + 50.0, TOP - 50.0
    pd.DataFrame([{"name": name_a, "nadir_x": cx - 300.0, "nadir_y": cy},
                  {"name": name_b, "nadir_x": cx + 300.0, "nadir_y": cy}]).to_csv(tmp_path / "nadir.csv", index=False)
    pd.DataFrame([{"left": LEFT + 47.0, "bottom": TOP - 53.0, "right": LEFT + 53.0, "top": TOP - 47.0, "score": 0.9, "label": "Tree",
                   "height": 20.0, "area": 36.0, "shp_path": "/x/2019_SYNT_1_500000_5000000_image.shp", "geo_index": "500000_5000000",
                   "Year": 2019, "Site": "SYNT"}]).to_csv(tmp_path / "SYNT_2019.csv")
    cfg = Config()
    index = build_dataset([tmp_path / "SYNT_2019.csv"], [frames], tmp_path / "ds", cfg.data, cfg.geometry, nadir_csv=tmp_path / "nadir.csv",
                          chm_sources=[chm_dir], render=True, altitude_by_frame={name_a: 990.0, name_b: 1010.0}, show_progress=False)
    assert len(index) == 1
    inst = load_instance(tmp_path / "ds" / index["instance"].iloc[0])
    assert inst.altitude_m == pytest.approx(1000.0) and inst.baseline_m == pytest.approx(600.0)
    assert inst.extra["rendered"] and inst.extra["altitude_a_m"] == 990.0
    assert float(inst.height_map.max()) == pytest.approx(20.0, abs=0.01)       # dense reference: height seen in view A
    a, b = inst.patch_a.float() / (255.0 if inst.patch_a.dtype == torch.uint8 else 1.0), inst.patch_b.float() / (255.0 if inst.patch_b.dtype == torch.uint8 else 1.0)
    ma = (a[2] > 0.9) & (a[0] < 0.1)
    mb = (b[2] > 0.9) & (b[0] < 0.1)
    assert int(ma.sum()) > 4 and int(mb.sum()) > 4
    xa = float(torch.nonzero(ma)[:, 1].float().mean())
    xb = float(torch.nonzero(mb)[:, 1].float().mean())
    # x_B = x_A - (d_true - d0): true disparity of the 20 m roof minus the pre-shift of a 12 m tree (both for H = 1000 m)
    d_true = 600.0 * 20.0 / (0.1 * (990.0 - 20.0)) / 2 + 600.0 * 20.0 / (0.1 * (1010.0 - 20.0)) / 2
    d0 = calib_offset_px(cfg.geometry, 1000.0, 600.0, 0.1)
    assert xa - xb == pytest.approx(d_true - d0, abs=1.5)


def _synthetic_site(tmp_path):
    """One 20 m block with a blue mark on its roof, two frames with the same texture (as test_rendered_build_has_true_parallax)."""
    rng = np.random.default_rng(3)
    tex = rng.integers(60, 160, size=(3, 1000, 1000), dtype=np.uint8)
    tex[:, 498:502, 498:502] = np.array([0, 0, 255], dtype=np.uint8)[:, None, None]
    frames = tmp_path / "frames"; frames.mkdir()
    name_a, name_b = "2019_SYNT_1_2019060112_FL001-0001_image.tif", "2019_SYNT_1_2019060112_FL002-0001_image.tif"
    _write(frames / name_a, tex, 0.1, "uint8")
    _write(frames / name_b, tex, 0.1, "uint8")
    chm = np.zeros((1, 100, 100), dtype=np.float32)
    chm[0, 48:52, 48:52] = 20.0
    chm_dir = tmp_path / "chm"; chm_dir.mkdir()
    _write(chm_dir / "NEON_D00_SYNT_DP3_500000_5000000_CHM.tif", chm, 1.0, "float32", nodata=-9999.0)
    cx, cy = LEFT + 50.0, TOP - 50.0
    pd.DataFrame([{"name": name_a, "nadir_x": cx - 300.0, "nadir_y": cy},
                  {"name": name_b, "nadir_x": cx + 300.0, "nadir_y": cy}]).to_csv(tmp_path / "nadir.csv", index=False)
    pd.DataFrame([{"left": LEFT + 47.0, "bottom": TOP - 53.0, "right": LEFT + 53.0, "top": TOP - 47.0, "score": 0.9, "label": "Tree",
                   "height": 20.0, "area": 36.0, "shp_path": "/x/2019_SYNT_1_500000_5000000_image.shp", "geo_index": "500000_5000000",
                   "Year": 2019, "Site": "SYNT"}]).to_csv(tmp_path / "SYNT_2019.csv")
    return frames, chm_dir


def test_virtual_low_flight_has_the_parallax_of_the_drone_geometry(tmp_path):
    """Journal 682: a virtual flight at 50 m with a 10 m step - the roof of the 20 m block moves by B h / (gsd (H - h))."""
    frames, chm_dir = _synthetic_site(tmp_path)
    cfg = Config()
    vf = {"altitude_m": (50.0, 50.0), "step_m": (10.0, 10.0), "across_tan": 0.0, "along_tan": 0.0, "same_texture_prob": 1.0}
    index = build_dataset([tmp_path / "SYNT_2019.csv"], [frames], tmp_path / "ds", cfg.data, cfg.geometry, nadir_csv=tmp_path / "nadir.csv",
                          chm_sources=[chm_dir], render=True, virtual_flight_cfg=vf, show_progress=False)
    assert len(index) == 1
    assert index["altitude_m"].iloc[0] == pytest.approx(50.0) and index["baseline_m"].iloc[0] == pytest.approx(10.0)
    inst = load_instance(tmp_path / "ds" / index["instance"].iloc[0])
    assert inst.altitude_m == pytest.approx(50.0) and inst.baseline_m == pytest.approx(10.0)
    assert inst.extra["virtual_flight"] and inst.extra["steps"] == 1 and inst.source_a == inst.source_b
    assert float(inst.height_map.max()) == pytest.approx(20.0, abs=0.01)
    a, b = inst.patch_a.float() / (255.0 if inst.patch_a.dtype == torch.uint8 else 1.0), inst.patch_b.float() / (255.0 if inst.patch_b.dtype == torch.uint8 else 1.0)
    ma, mb = (a[2] > 0.9) & (a[0] < 0.1), (b[2] > 0.9) & (b[0] < 0.1)
    assert int(ma.sum()) > 4 and int(mb.sum()) > 4
    xa, xb = float(torch.nonzero(ma)[:, 1].float().mean()), float(torch.nonzero(mb)[:, 1].float().mean())
    d_true = 10.0 * 20.0 / (0.1 * (50.0 - 20.0))                                # 66.7 px
    d0 = calib_offset_px(cfg.geometry, 50.0, 10.0, 0.1)                         # 31.6 px: the 12 m pre-shift at 50 m
    assert d0 == pytest.approx(10.0 * 12.0 / (0.1 * 38.0), abs=0.01)
    assert xa - xb == pytest.approx(d_true - d0, abs=1.5)
    # the roof is 30 m from the camera instead of 50 m: the 0.4 m mark looks 50 / 30 times larger than on the ground
    assert float(ma.sum()) ** 0.5 == pytest.approx(4.0 * 50.0 / 30.0, abs=1.5)
    x0, y0, x1, y1 = inst.bbox_px                                              # the 6 m crown box is enlarged in the same ratio
    assert x1 - x0 == pytest.approx(60.0 * 50.0 / 30.0, abs=0.5) and y1 - y0 == pytest.approx(60.0 * 50.0 / 30.0, abs=0.5)


def test_virtual_flight_skips_trees_too_tall_for_the_flight_and_is_deterministic(tmp_path):
    from treeheight.data.build import VIRTUAL_FLIGHT_DEFAULT, virtual_flight

    frames, chm_dir = _synthetic_site(tmp_path)
    cfg = Config()
    vf = {"altitude_m": (25.0, 25.0), "step_m": (10.0, 10.0)}                   # 20 m > 0.7 * 25 m
    index = build_dataset([tmp_path / "SYNT_2019.csv"], [frames], tmp_path / "ds", cfg.data, cfg.geometry, nadir_csv=tmp_path / "nadir.csv",
                          chm_sources=[chm_dir], render=True, virtual_flight_cfg=vf, show_progress=False)
    assert len(index) == 0
    import json as _json
    assert _json.load(open(tmp_path / "ds" / "build_stats.json"))["stats"]["too_tall"] == 1
    p0, p1 = (virtual_flight("HARV", 1000.0, 2000.0, j, VIRTUAL_FLIGHT_DEFAULT, 20.0) for j in (0, 1))
    assert p0 == virtual_flight("HARV", 1000.0, 2000.0, 0, VIRTUAL_FLIGHT_DEFAULT, 20.0)
    assert 35.0 <= p0["altitude_m"] <= 55.0 and 4.0 <= p0["baseline_m"] <= 12.0
    assert p1["altitude_m"] == p0["altitude_m"] and p1["nadir_a"] == p0["nadir_a"]      # the steps of one series
    assert p1["baseline_m"] == pytest.approx(2.0 * p0["baseline_m"])
    # the nadir of A lies tangent * (H - h) from the crown: at most 0.95 across and 0.2 along the track
    clear = p0["altitude_m"] - 20.0
    assert np.hypot(p0["nadir_a"][0] - 1000.0, p0["nadir_a"][1] - 2000.0) <= np.hypot(0.95, 0.2) * clear + 1e-6
    ta, tl = p0["top_tan_a"]
    assert abs(ta) <= 0.95 and abs(tl) <= 0.2
    assert np.hypot(p0["nadir_a"][0] - 1000.0, p0["nadir_a"][1] - 2000.0) == pytest.approx(np.hypot(ta, tl) * clear)
    assert p0["top_along_tan_b"] == pytest.approx(tl - p0["baseline_m"] / clear)
    low = virtual_flight("HARV", 1000.0, 2000.0, 0, VIRTUAL_FLIGHT_DEFAULT, 5.0)         # a lower tree: the same tangents, further away
    assert low["top_tan_a"] == p0["top_tan_a"] and low["altitude_m"] == p0["altitude_m"]
    with pytest.raises(ValueError):
        build_dataset([tmp_path / "SYNT_2019.csv"], [frames], tmp_path / "ds2", cfg.data, cfg.geometry, nadir_csv=tmp_path / "nadir.csv",
                      chm_sources=[chm_dir], virtual_flight_cfg={}, show_progress=False)
