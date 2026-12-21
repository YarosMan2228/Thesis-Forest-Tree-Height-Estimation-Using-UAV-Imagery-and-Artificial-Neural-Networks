"""Clean-label index for the box-cleaning experiment (journal 244): train/val rows of <root>/index.csv whose instance carries no
box/label flag in <root>/box_flags.csv (taller_neighbour / label_off_chm / gap_in_box, box_label_mismatch.py --all) are kept, the
TEST split is kept in full so that the model trained on the clean index is evaluated on exactly the same 15 953 test trees as
the final seeds (the clean/flagged breakdown is done afterwards by the report).  Writes <root>/index_clean.csv.

    .venv/Scripts/python scripts/make_clean_index.py --root data/neon_multi5_bl
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

COLS = ["taller_neighbour", "label_off_chm", "gap_in_box"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/neon_multi5_bl")
    ap.add_argument("--out", default="index_clean.csv")
    ap.add_argument("--keep-test", action="store_true", default=True)
    a = ap.parse_args()
    root = Path(a.root)
    ix = pd.read_csv(root / "index.csv")
    fl = pd.read_csv(root / "box_flags.csv")
    fl["flagged"] = fl[COLS].any(axis=1)
    m = ix.merge(fl[["instance", "flagged"]], on="instance", how="left")
    missing = int(m.flagged.isna().sum())
    m["flagged"] = m.flagged.fillna(False).astype(bool)
    keep = (~m.flagged) | (m.split == "test")
    out = ix[keep.to_numpy()]
    out.to_csv(root / a.out, index=False)
    for s in ("train", "val", "test"):
        print(f"{s}: {int((out.split == s).sum())} of {int((ix.split == s).sum())} kept")
    print(f"flags missing for {missing} instances (kept); written {root / a.out} ({len(out)} rows)")


if __name__ == "__main__":
    main()
