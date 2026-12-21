"""Pre-registered decision tools for the own-UAV stage (work_plan §0а; journal 298, 344, 365).

* :func:`method4_uav` - Method 4 of journal 298 transferred to the own flight: one additive offset of the appearance
  branch, ``delta = mean(h_app - height)`` over the measured trees of the ``train`` split; the frozen gate and stereo
  branch recompute ``h = alpha * h_st + (1 - alpha) * (h_app - delta)``.  ``val`` is only a guard (worsening <= 0.03 m),
  ``test`` is the held-out evaluation: accepted iff the RMSE improvement is > 0.03 m and its paired bootstrap 95 % CI
  lies entirely above 0 (10 000 repeats, seed 20260918, exactly as ``scripts/diagnostics/method4_calibration.py``).
  ``delta = mean(h_app - h_st)`` (no field heights) is reported as a diagnostic only.
* :func:`compare_tree_predictions` - the §0а rule for ``drone_summer`` (or any candidate) against the frozen zero-shot
  baseline on the same held-out trees: RMSE better by > 0.03 m, paired bootstrap CI above 0, ``|bias|`` not worse by
  more than 0.10 m, and no height bin with n >= 10 worse by more than 0.10 m.

The primary unit is the physical tree (journal 351/352): pair predictions are averaged per ``tree_id`` first, the
bootstrap resamples trees.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluate import aggregate_tree_predictions

HEIGHT_BINS = (0, 5, 10, 15, 20, 30, 100)  # the per_height_bin groups of evaluate-drone (fixed before any UAV result)
BOOTSTRAP_REPEATS = 10_000
BOOTSTRAP_SEED = 20_260_918
MIN_TEST_TREES = 20  # frozen field protocol §0, journal 372/407: smaller samples are descriptive
BRANCH_COLUMNS = ("h_stereo", "h_app", "alpha")


def _rmse(pred, target) -> float:
    pred, target = np.asarray(pred, dtype=float), np.asarray(target, dtype=float)
    return float(np.sqrt(np.mean((pred - target) ** 2)))


def _bias(pred, target) -> float:
    return float(np.mean(np.asarray(pred, dtype=float) - np.asarray(target, dtype=float)))


def paired_bootstrap_improvement(baseline, candidate, target, repeats: int = BOOTSTRAP_REPEATS, seed: int = BOOTSTRAP_SEED):
    """RMSE(baseline) - RMSE(candidate) and its paired percentile 95 % CI (same resampling as the NIWO Method 4 script)."""
    baseline = np.asarray(baseline, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    target = np.asarray(target, dtype=float)
    observed = _rmse(baseline, target) - _rmse(candidate, target)
    rng = np.random.default_rng(seed)
    n = len(target)
    draws = np.empty(repeats, dtype=float)
    for i in range(repeats):
        idx = rng.integers(0, n, size=n)
        draws[i] = _rmse(baseline[idx], target[idx]) - _rmse(candidate[idx], target[idx])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return observed, float(lo), float(hi)


def tree_means(pairs: pd.DataFrame, columns=()) -> pd.DataFrame:
    """Tree-level rows of evaluate-drone (validated by :func:`aggregate_tree_predictions`) plus the tree means of
    extra per-pair ``columns``."""
    trees = aggregate_tree_predictions(pairs)
    if columns:
        extra = pairs.assign(tree_id=pairs["tree_id"].astype(str)).groupby("tree_id", sort=False)[list(columns)].mean()
        trees = trees.merge(extra, left_on="tree_id", right_index=True, how="left")
    return trees


def _check_branches(pairs: pd.DataFrame, name: str) -> None:
    missing = sorted({"tree_id", "height_m", "height_pred_m", *BRANCH_COLUMNS} - set(pairs.columns))
    if missing:
        raise ValueError(f"{name}: pair predictions lack {missing}; re-run evaluate-drone (it stores the branch outputs)")
    fused = pairs["alpha"] * pairs["h_stereo"] + (1.0 - pairs["alpha"]) * pairs["h_app"]
    if not np.allclose(fused.to_numpy(float), pairs["height_pred_m"].to_numpy(float), atol=1e-3):
        raise ValueError(f"{name}: height_pred_m is inconsistent with alpha/h_stereo/h_app")


def _calibrated_pairs(pairs: pd.DataFrame, delta: float) -> pd.DataFrame:
    out = pairs.copy()
    out["h_app"] = out["h_app"] - delta
    out["height_pred_m"] = out["alpha"] * out["h_stereo"] + (1.0 - out["alpha"]) * out["h_app"]
    return out


def method4_uav(train_pairs: pd.DataFrame, val_pairs: pd.DataFrame, test_pairs: pd.DataFrame,
                repeats: int = BOOTSTRAP_REPEATS, seed: int = BOOTSTRAP_SEED) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """-> (summary, metrics table, calibrated tree-level test predictions in the evaluate-drone format)."""
    for name, df in (("train", train_pairs), ("val", val_pairs), ("test", test_pairs)):
        _check_branches(df, name)
    ids = {name: set(df["tree_id"].astype(str)) for name, df in (("train", train_pairs), ("val", val_pairs), ("test", test_pairs))}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = ids[a] & ids[b]
        if shared:
            raise ValueError(f"tree_id in both {a} and {b}: {sorted(shared)[:10]}")

    calib = tree_means(train_pairs, BRANCH_COLUMNS)
    delta_field = float(np.mean(calib["h_app"] - calib["height_m"]))
    delta_stereo = float(np.mean(calib["h_app"] - calib["h_stereo"]))

    rows, trees = [], {}
    for split, pairs in (("val", val_pairs), ("test", test_pairs)):
        for variant, delta in (("baseline", 0.0), ("field_label", delta_field), ("stereo_proxy", delta_stereo)):
            t = tree_means(_calibrated_pairs(pairs, delta), BRANCH_COLUMNS)
            trees[(split, variant)] = t
            rows.append({
                "split": split, "variant": variant, "n_trees": int(len(t)), "delta_m": delta,
                "app_rmse_m": _rmse(t["h_app"], t["height_m"]), "app_bias_m": _bias(t["h_app"], t["height_m"]),
                "fused_rmse_m": _rmse(t["height_pred_m"], t["height_m"]), "fused_bias_m": _bias(t["height_pred_m"], t["height_m"]),
            })
    table = pd.DataFrame(rows)

    def fused(split, variant):
        return float(table[(table.split == split) & (table.variant == variant)]["fused_rmse_m"].iloc[0])

    base_t, cal_t = trees[("test", "baseline")], trees[("test", "field_label")]
    improvement, ci_lo, ci_hi = paired_bootstrap_improvement(base_t["height_pred_m"], cal_t["height_pred_m"], base_t["height_m"], repeats, seed)
    val_guard = fused("val", "field_label") - fused("val", "baseline") <= 0.03
    descriptive_only = len(base_t) < MIN_TEST_TREES
    summary = {
        "delta_field_m": delta_field,
        "delta_stereo_proxy_m": delta_stereo,
        "n_calibration_trees": int(len(calib)),
        "n_test_trees": int(len(base_t)),
        "descriptive_only": descriptive_only,
        "bootstrap_repeats": int(repeats),
        "bootstrap_seed": int(seed),
        "val_guard_pass": bool(val_guard),
        "test_fused_rmse_baseline_m": fused("test", "baseline"),
        "test_fused_rmse_field_calibrated_m": fused("test", "field_label"),
        "test_rmse_improvement_m": improvement,
        "test_improvement_ci95_m": [ci_lo, ci_hi],
        "accept": bool(not descriptive_only and val_guard and improvement > 0.03 and ci_lo > 0.0),
        "rule": "journal 298 on the own flight: delta from train trees; val worsening <= 0.03 m; test improvement > 0.03 m "
                "and paired bootstrap CI entirely > 0; unit = tree; test n < 20 is descriptive only",
    }
    out_trees = cal_t[["tree_id", "height_m", "height_pred_m", "n_pairs"] + [c for c in ("plot_id", "site") if c in cal_t.columns]]
    return summary, table, out_trees


def compare_tree_predictions(baseline: pd.DataFrame, candidate: pd.DataFrame, repeats: int = BOOTSTRAP_REPEATS,
                             seed: int = BOOTSTRAP_SEED, rmse_margin: float = 0.03, bias_margin: float = 0.10,
                             bin_margin: float = 0.10, bin_min_n: int = 10) -> dict:
    """§0а rule on two tree-level prediction tables of the same held-out trees (evaluate-drone ``<split>_predictions.csv``)."""
    for name, df in (("baseline", baseline), ("candidate", candidate)):
        missing = sorted({"tree_id", "height_m", "height_pred_m"} - set(df.columns))
        if missing:
            raise ValueError(f"{name} predictions lack {missing}")
        if df["tree_id"].astype(str).duplicated().any():
            raise ValueError(f"{name} predictions must be tree-level (one row per tree_id)")
    b = baseline.assign(tree_id=baseline["tree_id"].astype(str)).set_index("tree_id")
    c = candidate.assign(tree_id=candidate["tree_id"].astype(str)).set_index("tree_id")
    if set(b.index) != set(c.index):
        raise ValueError("baseline and candidate must cover exactly the same held-out trees")
    c = c.loc[b.index]
    if not np.allclose(b["height_m"].to_numpy(float), c["height_m"].to_numpy(float), rtol=0.0, atol=1e-6):
        raise ValueError("baseline and candidate disagree on the field heights of the same trees")
    target = b["height_m"].to_numpy(float)
    pb, pc = b["height_pred_m"].to_numpy(float), c["height_pred_m"].to_numpy(float)
    improvement, ci_lo, ci_hi = paired_bootstrap_improvement(pb, pc, target, repeats, seed)
    bias_b, bias_c = _bias(pb, target), _bias(pc, target)
    bins = pd.cut(target, bins=list(HEIGHT_BINS), include_lowest=True)
    bin_rows = []
    for k, name in enumerate(bins.categories):
        sel = np.flatnonzero(bins.codes == k)
        if not len(sel):
            continue
        rb, rc = _rmse(pb[sel], target[sel]), _rmse(pc[sel], target[sel])
        bin_rows.append({"height_bin": str(name), "n": int(len(sel)), "rmse_baseline_m": rb, "rmse_candidate_m": rc,
                         "worsening_m": rc - rb, "checked": bool(len(sel) >= bin_min_n)})
    checked = [r for r in bin_rows if r["checked"]]
    conditions = {
        "enough_test_trees": bool(len(target) >= MIN_TEST_TREES),
        "rmse_improvement_gt_margin": bool(improvement > rmse_margin),
        "ci_entirely_above_zero": bool(ci_lo > 0.0),
        "abs_bias_not_worse": bool(abs(bias_c) - abs(bias_b) <= bias_margin),
        "no_height_bin_worse": bool(all(r["worsening_m"] <= bin_margin for r in checked)),
    }
    return {
        "n_trees": int(len(target)),
        "descriptive_only": bool(len(target) < MIN_TEST_TREES),
        "rmse_baseline_m": _rmse(pb, target),
        "rmse_candidate_m": _rmse(pc, target),
        "rmse_improvement_m": improvement,
        "improvement_ci95_m": [ci_lo, ci_hi],
        "bias_baseline_m": bias_b,
        "bias_candidate_m": bias_c,
        "height_bins": bin_rows,
        "n_bins_checked": len(checked),
        "conditions": conditions,
        "accept": bool(all(conditions.values())),
        "bootstrap_repeats": int(repeats),
        "bootstrap_seed": int(seed),
        "rule": f"work_plan section 0a (journal 344): RMSE better by > {rmse_margin} m, paired bootstrap CI > 0, |bias| not worse by > {bias_margin} m, "
                f"no height bin with n >= {bin_min_n} worse by > {bin_margin} m; test n < {MIN_TEST_TREES} is descriptive only",
    }
