"""Plot-level train/val/test split (thesis 5.4.2).

Whole plots (NEON 1 km tiles / synthetic scenes) are assigned to a split so
that neighbouring trees never leak between training and evaluation.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

SPLITS = ("train", "val", "test")


def assign_splits(
    plot_ids: Sequence[str],
    fractions: Sequence[float] = (0.7, 0.15, 0.15),
    seed: int = 42,
    force_test: Iterable[str] = (),
) -> dict[str, str]:
    """Return ``{plot_id: split}`` for the unique plot ids (deterministic for a seed)."""
    if len(fractions) != 3 or abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError("fractions must be three numbers summing to 1")
    force_test = set(force_test)
    plots = sorted(set(plot_ids) - force_test)
    rng = np.random.default_rng(seed)
    rng.shuffle(plots)
    n = len(plots)
    n_train = int(round(fractions[0] * n))
    n_val = int(round(fractions[1] * n))
    if n >= 3:  # guarantee every split gets at least one plot
        n_train = max(1, min(n_train, n - 2))
        n_val = max(1, min(n_val, n - n_train - 1))
    out = {p: "train" for p in plots[:n_train]}
    out.update({p: "val" for p in plots[n_train : n_train + n_val]})
    out.update({p: "test" for p in plots[n_train + n_val :]})
    out.update({p: "test" for p in force_test})
    return out


def check_no_leakage(index: pd.DataFrame) -> None:
    """Raise if any plot appears in more than one split."""
    counts = index.groupby("plot_id")["split"].nunique()
    bad = counts[counts > 1]
    if len(bad):
        raise ValueError(f"plots present in several splits: {list(bad.index)[:10]}")
