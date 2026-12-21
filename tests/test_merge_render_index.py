"""scripts/merge_render_index.py: per-site rendered builds merged into one index with the site folder prefixed."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("merge_render_index", ROOT / "scripts" / "merge_render_index.py")
mri = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mri)


def _site(root, site, rows):
    (root / site).mkdir(parents=True)
    pd.DataFrame([{"instance": f"instances/{site}_2019/{t}/{i:06d}.pt", "split": sp, "plot_id": t, "site": site, "year": 2019,
                   "height_m": 10.0, "altitude_m": 1000.0, "score": 0.9, "baseline_m": 300.0, "gsd_m": 0.1,
                   "tree_id": f"{t}/{i:06d}", "pair_rank": r} for t, i, r, sp in rows]).to_csv(root / site / "index.csv", index=False)


def test_merge_prefixes_site_folders_and_keeps_tree_ids(tmp_path):
    _site(tmp_path, "HARV", [("1_1", 0, 0, "train"), ("1_1", 0, 1, "train")])
    _site(tmp_path, "BONA", [("2_2", 0, 0, "test")])
    mri.main([str(tmp_path), "HARV", "BONA"])
    idx = pd.read_csv(tmp_path / "index.csv")
    assert idx["instance"].tolist()[0] == "HARV/instances/HARV_2019/1_1/000000.pt" and len(idx) == 3
    assert set(idx["tree_id"]) == {"1_1/000000", "2_2/000000"}
    with pytest.raises(SystemExit):
        mri.main([str(tmp_path), "HARV", "BONA"])  # never overwrites


def test_merge_rejects_duplicates(tmp_path):
    _site(tmp_path, "HARV", [("1_1", 0, 0, "train"), ("1_1", 0, 0, "train")])
    with pytest.raises(ValueError):
        mri.merge(tmp_path, ["HARV"])
