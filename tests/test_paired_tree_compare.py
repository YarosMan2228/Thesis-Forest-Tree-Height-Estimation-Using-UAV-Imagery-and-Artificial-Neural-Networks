"""scripts/diagnostics/paired_tree_compare.py: matching across builds, tree as the unit, paired bootstrap."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "diagnostics"))
import paired_tree_compare as ptc  # noqa: E402


def _side(tmp_path, name, rows):
    pred = pd.DataFrame([{"instance": f"{name}/{t}_{r}.pt", "site": s, "height_m": h, "height_pred_m": p} for t, r, s, h, p in rows])
    idx = pd.DataFrame([{"instance": f"{name}/{t}_{r}.pt", "tree_id": t, "pair_rank": r} for t, r, *_ in rows])
    pred.to_csv(tmp_path / f"{name}_pred.csv", index=False)
    idx.to_csv(tmp_path / f"{name}_index.csv", index=False)
    return ptc.load_side(tmp_path / f"{name}_pred.csv", tmp_path / f"{name}_index.csv")


def test_per_tree_matches_by_tree_and_pair_and_averages_pairs(tmp_path):
    a = _side(tmp_path, "a", [("t1", 0, "HARV", 10.0, 11.0), ("t1", 1, "HARV", 10.0, 13.0), ("t2", 0, "BONA", 5.0, 5.0)])
    b = _side(tmp_path, "b", [("t1", 0, "HARV", 10.0, 10.0), ("t2", 0, "BONA", 5.0, 6.0), ("t3", 0, "BONA", 7.0, 7.0)])
    t, info = ptc.per_tree(a, b)
    assert info == {"instances_a": 3, "instances_b": 3, "matched_instances": 2, "trees": 2, "only_a": 1, "only_b": 1}
    r = t.set_index("tree_id")
    assert r.loc["t1", "pred_a"] == 11.0 and r.loc["t1", "pred_b"] == 10.0  # pair 1 of t1 exists in A only -> dropped


def test_labels_must_agree(tmp_path):
    a = _side(tmp_path, "a", [("t1", 0, "HARV", 10.0, 11.0)])
    b = _side(tmp_path, "b", [("t1", 0, "HARV", 12.0, 11.0)])
    with pytest.raises(ValueError):
        ptc.per_tree(a, b)


def test_paired_bootstrap_is_deterministic_and_brackets_the_difference():
    rng = np.random.default_rng(1)
    ea = rng.normal(0, 2.0, 500)
    eb = ea * 0.9
    d, lo, hi = ptc.paired_bootstrap(ea, eb, n=2000, seed=5)
    assert d == pytest.approx(ptc.rmse(eb) - ptc.rmse(ea)) and lo < d < hi < 0
    assert ptc.paired_bootstrap(ea, eb, n=2000, seed=5) == (d, lo, hi)
    s = ptc.summarize(pd.DataFrame({"site": "HARV", "height_m": 0.0, "pred_a": ea, "pred_b": eb}), n=2000, seed=5)
    assert s["b_better_by_threshold"] and not s["b_worse_by_threshold"] and set(s["by_site"]) == {"HARV"}


def test_height_classes_split_by_reference_height_and_default_adds_nothing():
    rng = np.random.default_rng(2)
    h = np.concatenate([np.full(300, 5.0), np.full(300, 15.0), np.full(300, 25.0)])
    ea = rng.normal(0, 1.0, 900)
    eb = ea.copy()
    eb[600:] *= 0.5  # B better only on the trees of 20 m and taller
    t = pd.DataFrame({"site": "SERC", "height_m": h, "pred_a": h + ea, "pred_b": h + eb})
    assert "by_height_class" not in ptc.summarize(t, n=1000, seed=3)
    s = ptc.summarize(t, n=1000, seed=3, height_classes=(20, 10))
    c = s["by_height_class"]
    assert list(c) == ["<10", "10-20", ">=20"] and [c[k]["n_trees"] for k in c] == [300, 300, 300]
    assert c[">=20"]["b_better_by_threshold"] and c["<10"]["diff_b_minus_a"] == 0.0 and not c["<10"]["b_worse_by_threshold"]
    assert c["10-20"]["bias_a"] == pytest.approx(ea[300:600].mean())
    assert ptc.class_label(20, np.inf) == ">=20" and ptc.class_label(-np.inf, 10) == "<10"


def test_load_side_accepts_predictions_that_carry_the_tree_identity(tmp_path):
    pred = pd.DataFrame({"instance": ["x/0.pt", "x/1.pt"], "site": ["NIWO"] * 2, "height_m": [5.0, 5.0], "height_pred_m": [6.0, 4.0],
                         "tree_id": ["t1", "t1"], "pair_rank": [0, 1]})
    idx = pd.DataFrame({"instance": ["x/0.pt", "x/1.pt"], "tree_id": ["t1", "t1"], "pair_rank": [0, 1]})
    pred.to_csv(tmp_path / "p.csv", index=False)
    idx.to_csv(tmp_path / "i.csv", index=False)
    s = ptc.load_side(tmp_path / "p.csv", tmp_path / "i.csv")
    assert list(s.columns) == ["instance", "tree_id", "pair_rank", "site", "height_m", "height_pred_m"]
    pred.assign(pair_rank=[1, 0]).to_csv(tmp_path / "p2.csv", index=False)
    with pytest.raises(ValueError):
        ptc.load_side(tmp_path / "p2.csv", tmp_path / "i.csv")
