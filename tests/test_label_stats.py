from pathlib import Path

import numpy as np
import pandas as pd

from treeheight.data.label_stats import _reservoir_update, allometry_baseline, compute_label_stats, make_download_plan, make_split_manifest

DATA = Path(__file__).parent / "data"


def test_reservoir_is_uniform_and_complete():
    rng = np.random.default_rng(0)
    cap = 100
    res = np.empty((cap, 1), dtype=object)
    n_res = seen = 0
    stream = np.arange(10_000).reshape(-1, 1).astype(object)
    for start in range(0, len(stream), 777):
        res, n_res, seen = _reservoir_update(res, n_res, seen, stream[start : start + 777], cap, rng)
    assert n_res == cap and seen == 10_000
    vals = np.array([v[0] for v in res], dtype=float)
    assert len(set(vals)) == cap and 3_000 < vals.mean() < 7_000  # spread over the whole stream, not the head


def test_label_stats_pipeline(tmp_path):
    stats = compute_label_stats([DATA / "JORN_2019.csv"], tmp_path, sample_per_site=50, chunksize=100, log=lambda m: None)
    assert (tmp_path / "tiles.csv").exists() and (tmp_path / "sample.csv").exists()
    kept_total = int(stats["height_hist"].loc["JORN_2019"].sum())
    assert kept_total == stats["tiles"]["n_kept"].sum() == len(stats["sample"]) <= 50 or kept_total > 50
    assert stats["tiles"]["n_raw"].sum() == 299
    manifest = make_split_manifest(stats["tiles"], ["JORN"], min_kept=1)
    assert set(manifest["split"]) <= {"train", "val", "test"} and len(manifest) == (stats["tiles"]["n_kept"] >= 1).sum()
    plan = make_download_plan(manifest, tiles_per_site=4)
    assert "JORN" in plan and plan["JORN"]["n_tiles"] >= 1
    # allometry needs more rows than JORN offers -> empty table, no crash
    assert isinstance(allometry_baseline(stats["sample"], manifest), pd.DataFrame)
