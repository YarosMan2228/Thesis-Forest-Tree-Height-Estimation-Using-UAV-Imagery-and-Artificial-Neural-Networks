"""scripts/diagnostics/tile_bootstrap.py: per-tile sums and the tile bootstrap (brief B.5)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "diagnostics"))
import tile_bootstrap as tb  # noqa: E402


def _pred(err_by_tile):
    rows = []
    for t, errs in err_by_tile.items():
        for i, e in enumerate(errs):
            rows.append({"plot_id": t, "tree_id": f"{t}/{i // 2}", "height_m": 10.0, "height_pred_m": 10.0 + e})
    return pd.DataFrame(rows)


def test_per_tile_sums_by_instance_and_by_tree():
    p = _pred({"a": [1.0, 3.0], "b": [2.0, 2.0]})
    inst = tb.per_tile_sums(p, "instance")
    assert inst.loc["a", "sse"] == 10.0 and inst.loc["a", "n"] == 2
    tree = tb.per_tile_sums(p, "tree")                  # tree a/0 = mean(1, 3) = 2 -> sse 4
    assert tree.loc["a", "sse"] == 4.0 and tree.loc["a", "n"] == 1


def test_bootstrap_full_value_and_interval():
    p = _pred({f"t{i}": [float(i)] * 4 for i in range(1, 11)})
    t = tb.per_tile_sums(p, "instance")
    full, dist = tb.bootstrap([t, t], n_draws=2000, seed=1)
    assert full == pytest.approx(np.sqrt(np.mean(np.arange(1, 11) ** 2)))
    lo, hi = np.percentile(dist, [2.5, 97.5])
    assert lo < full < hi and dist.shape == (2000,)


def test_predictions_with_their_own_tree_ids_join_the_index(tmp_path):
    idx = pd.DataFrame({"instance": ["i0", "i1", "i2"], "tree_id": ["a/0", "a/0", "b/0"], "plot_id": ["a", "a", "b"]})
    pred = pd.DataFrame({"instance": ["i0", "i1", "i2"], "tree_id": ["a/0", "a/0", "b/0"], "pair_rank": [0, 1, 0],
                         "height_m": [10.0, 10.0, 12.0], "height_pred_m": [11.0, 9.0, 12.0]})
    pred.to_csv(tmp_path / "p.csv", index=False)
    p = tb.load_predictions(tmp_path / "p.csv", idx)
    assert list(p.tree_id) == ["a/0", "a/0", "b/0"] and "tree_id_x" not in p.columns
    assert tb.per_tile_sums(p, "tree").loc["a", "sse"] == 0.0   # the mean of 11 and 9 is right
    pred.assign(tree_id=["a/0", "a/1", "b/0"]).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="tree_id differs"):
        tb.load_predictions(tmp_path / "bad.csv", idx)
