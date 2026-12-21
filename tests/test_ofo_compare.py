"""Metrics and the decision rule R1 of the OFO check (journal 451): tree table from pair predictions, bootstrap
intervals, the 0.03 m rule."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ofo"))
import compare as cmp  # noqa: E402


def test_metrics_of_a_known_error():
    true = np.array([10.0, 20.0, 30.0, 40.0])
    m = cmp.metrics(true + np.array([1.0, -1.0, 3.0, -3.0]), true)
    assert m["rmse"] == pytest.approx(np.sqrt(5.0)) and m["bias"] == 0.0 and m["within_2m"] == 0.5 and m["n"] == 4


def test_tree_table_averages_pairs_like_evaluate_drone(tmp_path):
    p = tmp_path / "test_pair_predictions.csv"
    pd.DataFrame({"tree_id": ["a", "a", "b"], "height_m": [20.0, 20.0, 10.0], "height_pred_m": [18.0, 16.0, 12.0],
                  "h_app": [15.0, 17.0, 11.0], "h_stereo": [20.0, 14.0, 13.0], "alpha": [0.6, 0.4, 0.5],
                  "plot_id": ["P1", "P1", "P2"]}).to_csv(p, index=False)
    t = cmp.tree_table([p]).set_index("tree_id")
    assert t.loc["a", "height_pred_m"] == 17.0 and t.loc["a", "h_app"] == 16.0 and t.loc["a", "n_pairs"] == 2
    assert t.loc["b", "plot_id"] == "P2"


def test_paired_rule_calls_a_clear_gain_better_and_noise_no_difference():
    rng = np.random.default_rng(1)
    true = rng.uniform(5, 30, 400)
    good = true + rng.normal(0, 1.0, 400)
    bad = true + rng.normal(0, 3.0, 400)
    r = cmp.paired_decision(bad, good, true, n_boot=2000)
    assert r["d_rmse"] > 1.5 and r["ci95"][0] > 0 and r["verdict_for_b"] == "better"
    r = cmp.paired_decision(good, bad, true, n_boot=2000)
    assert r["verdict_for_b"] == "worse"
    same = good + rng.normal(0, 0.01, 400)
    assert cmp.paired_decision(good, same, true, n_boot=2000)["verdict_for_b"] == "no difference"


def test_a_gain_below_the_threshold_is_no_difference():
    true = np.zeros(1000)
    a = np.full(1000, 1.02)
    b = np.full(1000, 1.0)  # b is better by 0.02 m everywhere: interval above 0 but below the 0.03 m threshold
    r = cmp.paired_decision(a, b, true, n_boot=500)
    assert r["d_rmse"] == pytest.approx(0.02) and r["ci95"][0] > 0 and r["verdict_for_b"] == "no difference"


def test_plot_bootstrap_keeps_the_trees_of_a_plot_together():
    true = np.zeros(6)
    pred = np.array([1.0, 1.0, 1.0, 3.0, 3.0, 3.0])
    lo, hi = cmp.bootstrap_plots(pred, true, np.array(["a", "a", "a", "b", "b", "b"]), n_boot=500)
    assert lo == pytest.approx(1.0) and hi == pytest.approx(3.0)  # all-a, mixed or all-b


def test_a_variant_is_compared_with_the_primary_result_on_the_same_trees(tmp_path):
    def write(folder, preds):
        folder.mkdir()
        pd.DataFrame({"tree_id": ["a", "b", "c", "d"], "height_m": [10.0, 20.0, 30.0, 40.0], "height_pred_m": preds,
                      "plot_id": ["P"] * 4}).to_csv(folder / "test_pair_predictions.csv", index=False)
    write(tmp_path / "primary", [5.0, 12.0, 20.0, 28.0])
    write(tmp_path / "variant", [9.0, 19.0, 29.0, 39.0])
    cmp.main(["--split", "test", "--eval", str(tmp_path / "variant"), "--primary-eval", str(tmp_path / "primary"),
              "--out", str(tmp_path / "out")])
    import json
    rep = json.loads((tmp_path / "out" / "test_report.json").read_text(encoding="utf-8"))
    rv = rep["Rv_variant_vs_primary"]
    assert rv["n_trees"] == 4 and rv["d_rmse"] > 5 and rv["verdict_for_b"] == "better"
