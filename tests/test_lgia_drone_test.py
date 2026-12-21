"""Drone test on the LGIA sites (rule R-L, journals 627, 631): rules, tiles, decide on synthetic series."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "drone"))
import field_quick_check as fq  # noqa: E402
import lgia_drone_test as lt  # noqa: E402


def _trees(err_a, err_b, n, seed=1):
    rng = np.random.default_rng(seed)
    h = rng.uniform(5, 30, n)
    return pd.DataFrame(dict(h=h, A=h + rng.normal(0, err_a, n), B=h + rng.normal(0, err_b, n)))


def test_paired_rule_better_only_when_clearly_better_and_n_at_least_30():
    assert lt.paired(_trees(2, 6, 60), "A", "B", n_boot=2000)["verdict"] == "A better"
    t = _trees(3, 3, 60); t["A"] = t.B + 0.001
    r = lt.paired(t, "A", "B", n_boot=2000)
    assert r["verdict"] == "A not better" and r["better"] is False
    r = lt.paired(_trees(2, 6, 20), "A", "B", n_boot=2000)
    assert r["verdict"] == "descriptive only (n < 30)" and r["better"] is None
    assert lt.paired(_trees(2, 6, 0), "A", "B")["verdict"] == "no data"


def test_tiles_around_the_photos(tmp_path):
    tj = tmp_path / "tiles.json"
    json.dump([dict(tile="a", x0=0, y0=0, x1=1000, y1=1000), dict(tile="b", x0=1000, y0=0, x1=2000, y1=1000),
               dict(tile="c", x0=3000, y0=0, x1=4000, y1=1000)], open(tj, "w"))
    got = [Path(p).stem for p in lt.tiles_around([900.0], [500.0], tiles_json=tj, las_dir=tmp_path)]
    assert got == ["a", "b"]


def test_checkpoint_hashes_match_weights_manifest():
    manifest = (ROOT / "download_weights.py").read_text(encoding="utf-8").upper()
    server_inf = (ROOT / "site" / "server" / "inference.py").read_text(encoding="utf-8").upper()
    for name, (_, sha) in lt.CHECKPOINTS.items():
        assert len(sha) == 64 and all(c in "0123456789ABCDEF" for c in sha), name
        if name in ("T2R", "FT", "FT4"):
            assert sha in manifest and sha in server_inf, name


def _series(d: Path, x0: float, trees, rng):
    """one synthetic series: tree_tops, labels, label_terrain and the four eval_* prediction tables."""
    (d).mkdir()
    tops = pd.DataFrame(dict(tree_id=[f"L{k:04d}" for k in range(len(trees))], x=x0 + np.arange(len(trees)) * 10.0, y=0.0,
                             h_ref=trees, z_ground=0.0))
    tops.to_csv(d / "tree_tops.csv", index=False)
    pd.DataFrame(dict(frame="F", x=1, y=1, height_m=trees, tree_id=tops.tree_id)).to_csv(d / "labels.csv", index=False)
    pd.DataFrame(dict(tree_id=tops.tree_id, frame="F", z_ground=0.0, plane_at_tree=0.0, r_m=1.0)).to_csv(d / "label_terrain.csv", index=False)
    inst = [f"instances/f000000/r{k:08d}_p00.pt" for k in range(len(trees))]
    for tag, err in (("t2r", 4.0), ("mix", 4.0), ("ft", 1.0), ("ft4", 1.0)):
        e = d / f"eval_{tag}"; e.mkdir()
        pd.DataFrame(dict(instance=inst, tree_id=tops.tree_id, height_m=trees,
                          height_pred_m=trees + 1.0 + rng.normal(0, err, len(trees)))).to_csv(e / "test_pair_predictions.csv", index=False)


def test_decide_pools_series_into_physical_trees(tmp_path):
    rng = np.random.default_rng(0)
    h = rng.uniform(5, 30, 40)
    _series(tmp_path / "s01_50m", 0.0, h, rng)
    _series(tmp_path / "s02_50m", 0.5, h, rng)        # the same 40 tops shot again, 0.5 m off: one physical tree each
    res = lt.decide(tmp_path)
    assert res["rule1_FT_vs_K2"]["n"] == 40
    assert res["rule1_FT_vs_K2"]["verdict"] == "FT better"
    assert res["model_for_use"] in ("FT", "FT4")
    assert res["relief"]["r_mean_m"] == pytest.approx(1.0)
    assert res["relief"]["rmse_minus_r"]["FT"] < res["all"]["FT"]["rmse"]   # predictions were +1 m = r


def test_decide_without_pairs_says_no_data(tmp_path):
    (tmp_path / "s00_50m").mkdir()
    assert lt.decide(tmp_path)["rule1_FT_vs_K2"]["verdict"] == "no data"


def test_quick_check_tilted_gimbal_is_not_a_nadir_series():
    g = pd.DataFrame(dict(pitch=[-88.0] * 20, alt=[50.0] * 20, step_m=[7.0] * 20, yaw_change_deg=[0.0] * 20, climb_m=[0.0] * 20))
    assert fq.verdict(g)[0] == "tilted camera"
    assert fq.verdict(g.assign(pitch=-90.0))[1] == "OK"


def test_quick_check_takeoff_photo_before_the_series():
    t0 = pd.Timestamp("2026-11-10 12:00:00")
    t = pd.DataFrame(dict(ts=[t0, t0 + pd.Timedelta(seconds=60), t0 + pd.Timedelta(seconds=600)], alt=[2.0, 50.0, 50.0]))
    assert fq._takeoff_before(t, t.ts[1]) == "yes"
    assert fq._takeoff_before(t, t.ts[2]).startswith("NO")    # 9 min pause: another flight
