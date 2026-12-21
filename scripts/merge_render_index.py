"""Merge the per-site rendered builds (scripts/build_render.sh, journal 395) into one dataset index.

Each site was built into ``<root>/<SITE>/`` with its own ``index.csv``; the merged ``<root>/index.csv`` lists the instances
with the site folder prefixed, so the loader reads ``<root>/<SITE>/instances/...``.  Tree ids and pair ranks are kept,
but the set of trees matches ``data/neon_multi5_bl`` only on RMNP (1 622 of 6 578 test trees shared; journal 457), so
instance-by-instance comparisons with that set hold on RMNP only.  Refuses to overwrite an existing merged index.

    .venv/Scripts/python scripts/merge_render_index.py data/neon_multi5_render HARV BONA DEJU YELL RMNP
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def merge(root: Path, sites: list[str]) -> pd.DataFrame:
    parts = []
    for s in sites:
        idx = pd.read_csv(root / s / "index.csv")
        idx["instance"] = s + "/" + idx["instance"].astype(str)
        parts.append(idx)
    out = pd.concat(parts, ignore_index=True)
    dup = out.duplicated(["site", "tree_id", "pair_rank"]).sum()
    if dup:
        raise ValueError(f"{dup} duplicated (site, tree_id, pair_rank) rows")
    return out


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    root, sites = Path(argv[0]), argv[1:]
    target = root / "index.csv"
    if target.exists():
        sys.exit(f"{target} exists (nothing is overwritten)")
    from treeheight.data.split import check_no_leakage

    idx = merge(root, sites)
    check_no_leakage(idx)
    idx.to_csv(target, index=False)
    stats = {s: json.loads((root / s / "build_stats.json").read_text(encoding="utf-8")).get("stats", {}) for s in sites
             if (root / s / "build_stats.json").exists()}
    (root / "merge_stats.json").write_text(json.dumps({"sites": sites, "rows": int(len(idx)),
                                                       "split_counts": idx["split"].value_counts().to_dict(),
                                                       "per_site_build_stats": stats}, indent=2), encoding="utf-8")
    print(len(idx), "instances;", idx["split"].value_counts().to_dict())


if __name__ == "__main__":
    main()
