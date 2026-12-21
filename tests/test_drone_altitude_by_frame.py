"""build_drone_dataset with altitude_by_frame (D1 minimal, journal 412): the pair takes the mean height of its two frames,
records the scale source, and skips pairs without a height."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from treeheight.data import drone_dataset as drone
from treeheight.data.instances import load_instance
from treeheight.inference.drone import DronePairGeometry


def test_pair_altitude_rules():
    by = {"a.jpg": (50.0, "s2"), "b.jpg": (54.0, "s2_transfer")}
    assert drone._pair_altitude("a.jpg", "b.jpg", by, None) == (52.0, "mixed")
    assert drone._pair_altitude("a.jpg", "a.jpg", by, None) == (50.0, "s2")
    assert drone._pair_altitude("a.jpg", "c.jpg", by, None) == (None, "")
    assert drone._pair_altitude("a.jpg", "c.jpg", by, 60.0) == (55.0, "mixed")
    assert drone._pair_altitude("a.jpg", "b.jpg", {}, 60.0) == (60.0, "flight_arg")
    assert drone._pair_altitude("a.jpg", "b.jpg", {}, None) == (None, "exif")


def test_builder_uses_per_frame_heights(tmp_path, monkeypatch):
    frames = tmp_path / "frames"
    frames.mkdir()
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        (frames / name).touch()
    pd.DataFrame({"frame": ["a.jpg"], "plot": ["p1"], "tree_id": ["t1"], "split": ["test"], "x": [40], "y": [40],
                  "x0": [30], "y0": [30], "x1": [50], "y1": [50], "height_m": [12.0]}).to_csv(tmp_path / "labels.csv", index=False)
    pd.DataFrame({"frame": ["a.jpg", "b.jpg"], "H_m": [50.0, 54.0], "scale_source": ["s2", "s2_transfer"]}).to_csv(tmp_path / "alt.csv", index=False)
    monkeypatch.setattr(drone, "read_drone_meta", lambda p: SimpleNamespace(lon=0.0, lat=0.0))
    monkeypatch.setattr(drone, "load_rgb", lambda p: np.full((3, 64, 64), 0.5, dtype=np.float32))
    monkeypatch.setattr(drone, "sift_matches", lambda *args: None)
    seen = []

    def solve(meta_a, meta_b, matches, altitude_m, focal_px, _):
        seen.append(altitude_m)
        return DronePairGeometry(direction_xy=(1.0, 0.0), focal_px=100.0, baseline_m=5.0, altitude_m=float(altitude_m),
                                 source="test", ground_disparity_px=8.0, n_matches=10)

    monkeypatch.setattr(drone, "solve_pair_geometry", solve)
    monkeypatch.setattr(drone, "extract_aligned_patch", lambda image, center, angle, scale, size: np.full((3, size, size), 0.5, dtype=np.float32))
    out = tmp_path / "drone"
    idx = drone.build_drone_dataset(frames, tmp_path / "labels.csv", out, pair_steps=(1, 2), patch_size=32, margin_px=4,
                                    altitude_by_frame=tmp_path / "alt.csv", log=lambda *a: None)
    assert seen == [52.0] and len(idx) == 1 and idx.altitude_m.iloc[0] == 52.0  # a->b built from the mean; a->c has no height
    inst = load_instance(out / idx.instance.iloc[0])
    assert inst.altitude_m == 52.0 and inst.extra["scale_source"] == "mixed"
    pairs = pd.read_csv(out / "pairs.csv")
    assert list(pairs.skip_reason.fillna("")) == ["", "no flight height"]
    assert pairs.scale_source.iloc[0] == "mixed" and pairs.altitude_a_m.iloc[0] == 50.0 and pairs.altitude_b_m.iloc[0] == 54.0
    import json

    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["altitude_source"] == "by_frame" and meta["scale_sources"] == {"mixed": 1} and meta["n_pairs_skipped"] == 1
