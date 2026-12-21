"""scripts/diagnostics/triple_collocation.py: error variances of three sources, crown alignment across seeds, bootstrap."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "diagnostics"))
import triple_collocation as tcm  # noqa: E402


def test_tc_recovers_independent_error_variances():
    rng = np.random.default_rng(0)
    truth = rng.uniform(3, 25, 200_000)
    m, l, f = truth + rng.normal(0.5, 1.9, truth.size), truth + rng.normal(0, 0.7, truth.size), truth + rng.normal(-0.2, 1.8, truth.size)
    r = tcm.tc(m, l, f)
    assert r["sigma_M"] == pytest.approx(1.9, abs=0.02)
    assert r["sigma_L"] == pytest.approx(0.7, abs=0.03)
    assert r["sigma_F"] == pytest.approx(1.8, abs=0.02)
    assert r["s2_ML"] == pytest.approx(np.sqrt(np.mean((m - l) ** 2)) ** 2 - np.mean(m - l) ** 2)  # RMSE^2 - bias^2


def test_thesis_arithmetic_of_section_7_6():
    # s2 = RMSE^2 - bias^2 from Table 7.8 (seed 0): model-label 2.11/-0.55, label-field 2.00/-0.21, model-field 2.78/-0.75
    s2_ml, s2_lf, s2_mf = 2.11 ** 2 - 0.55 ** 2, 2.00 ** 2 - 0.21 ** 2, 2.78 ** 2 - 0.75 ** 2
    assert 0.5 * (s2_ml + s2_lf - s2_mf) == pytest.approx(0.47, abs=0.01)


def _table(pred_shift, ids=("a", "b", "c", "d"), missing=()):
    return pd.DataFrame({"individualID": list(ids), "label_height_m": [10.0, 12.0, 15.0, 8.0], "field_height_m": [11.0, 12.5, 14.0, 9.0],
                         "pred_height_m": [np.nan if i in missing else v + pred_shift for i, v in zip(ids, [10.5, 11.0, 16.0, 8.5])]})


def test_crown_table_keeps_crowns_predicted_in_every_seed_and_checks_labels():
    base, preds = tcm.crown_table([_table(0.0), _table(0.1, missing=("b",))])
    assert list(base.individualID) == ["a", "c", "d"] and preds.shape == (2, 3)
    bad = _table(0.0).assign(label_height_m=[10.0, 12.0, 15.0, 9.0])
    with pytest.raises(ValueError):
        tcm.crown_table([_table(0.0), bad])


def test_bootstrap_interval_brackets_the_estimate_and_main_refuses_overwrite(tmp_path):
    rng = np.random.default_rng(3)
    truth = rng.uniform(3, 25, 150)
    t = pd.DataFrame({"individualID": [f"i{k}" for k in range(150)], "label_height_m": truth + rng.normal(0, 0.7, 150),
                      "field_height_m": truth + rng.normal(0, 1.8, 150)})
    paths = []
    for s in range(3):
        p = tmp_path / f"s{s}.csv"
        t.assign(pred_height_m=truth + rng.normal(0, 1.9, 150)).to_csv(p, index=False)
        paths.append(str(p))
    out = tmp_path / "out"
    tcm.main(["--crowns", *paths, "--boot", "400", "--out", str(out)])
    res = json.loads((out / "triple_collocation.json").read_text(encoding="utf-8"))
    assert res["n_crowns"] == 150 and len(res["per_seed"]) == 3
    for p in res["per_seed"] + [res["mean_over_seeds"]]:
        lo, hi = p["ci95"]["sigma_M"]
        assert lo <= p["sigma_M"] <= hi
    with pytest.raises(SystemExit):
        tcm.main(["--crowns", *paths, "--boot", "400", "--out", str(out)])
