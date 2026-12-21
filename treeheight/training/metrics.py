"""Regression metrics used in chapter 7 (RMSE, MAE, bias, R^2, tolerance rates).

Literature protocol (journal 186, B1): ``delta_125`` = share of trees with max(pred/ref, ref/pred) < 1.25 (Eigen et al. 2014,
as used by DINOvTree §3.3 eq. 3), ``msle`` = mean (ln(pred+1) - ln(ref+1))^2 (DINOvTree §3.3 eq. 4), ``nmae`` = mean
|err|/ref over trees with ref > 2 m (Open-Canopy §3.3; our ``mape`` is the same ratio over ref > 0).
"""
from __future__ import annotations

import numpy as np


def regression_metrics(pred, target) -> dict[str, float]:
    p = np.asarray(pred, dtype=np.float64).ravel()
    t = np.asarray(target, dtype=np.float64).ravel()
    ok = np.isfinite(p) & np.isfinite(t)
    p, t = p[ok], t[ok]
    n = int(len(p))
    if n == 0:
        return {"n": 0, "rmse": float("nan"), "mae": float("nan"), "bias": float("nan"), "r2": float("nan")}
    err = p - t
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((t - t.mean()) ** 2))
    pos = t > 0
    with np.errstate(divide="ignore", invalid="ignore"):  # pred <= 0 -> ratio inf -> counted as a miss
        ratio = np.where(p[pos] > 0, np.maximum(p[pos] / t[pos], t[pos] / p[pos]), np.inf) if pos.any() else np.array([])
    tall = t > 2.0
    return {
        "n": n,
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "mape": float(np.mean(np.abs(err[pos]) / t[pos])) if pos.any() else float("nan"),
        "within_1m": float(np.mean(np.abs(err) <= 1.0)),
        "within_2m": float(np.mean(np.abs(err) <= 2.0)),
        "delta_125": float(np.mean(ratio < 1.25)) if pos.any() else float("nan"),
        "msle": float(np.mean((np.log1p(np.clip(p, 0.0, None)) - np.log1p(np.clip(t, 0.0, None))) ** 2)),
        "nmae": float(np.mean(np.abs(err[tall]) / t[tall])) if tall.any() else float("nan"),
        "ref_mean": float(t.mean()),
        "pred_mean": float(p.mean()),
    }
