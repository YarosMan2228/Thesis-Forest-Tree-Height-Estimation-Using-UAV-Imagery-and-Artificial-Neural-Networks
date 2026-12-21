"""Does a checkpoint read the parallax?  Rule R1 of journal 395 (same method as scripts/diagnostics/parallax_sensitivity.py,
with a command line and any dataset): patch B is replaced by patch A shifted by a known disparity (x_B = x_A - d), the
expected height follows from the ortho_dtm geometry (d_true = shift + pre-shift), and the slope of predicted on expected
height is reported (1.00 = the parallax is read exactly; the stereo branches trained on parallax-free NEON pairs gave
0.41-0.44).  Output goes to a NEW folder.

    .venv/Scripts/python scripts/diagnostics/parallax_response.py --checkpoint runs/render_stereo_v1/best.pt \
        --root data/neon_multi5_render --split val --n 60 --out runs/render_stereo_v1/eval_analysis/parallax_response_val
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from treeheight.data.dataset import batch_to_device, collate_pairs, instance_to_sample  # noqa: E402
from treeheight.data.instances import load_instance  # noqa: E402
from treeheight.geometry import ScaleCalibration  # noqa: E402
from treeheight.losses import build_criterion  # noqa: E402
from treeheight.training.checkpoint import model_from_checkpoint  # noqa: E402
from treeheight.training.evaluate import _model_kwargs  # noqa: E402


def expected_height(shift_px: float, offset_px: float, gsd: float, altitude: float, baseline: float) -> float:
    """ortho_dtm height of a disparity d = shift + pre-shift: h = d g H / (B + d g)."""
    d = shift_px + offset_px
    return d * gsd * altitude / (baseline + d * gsd)


def fit_slope(expected: np.ndarray, predicted: np.ndarray) -> tuple[float, float]:
    b, a = np.polyfit(expected, predicted, 1)
    return float(b), float(a)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--shifts", type=int, nargs="+", default=[0, 10, 20, 40, 60])
    ap.add_argument("--seed", type=int, default=20260925)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty (nothing is overwritten)")
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    model, cfg, _ = model_from_checkpoint(a.checkpoint, dev, [])
    model.eval()
    criterion = build_criterion(cfg, ScaleCalibration.from_config(cfg.geometry))
    idx = pd.read_csv(Path(a.root) / "index.csv")
    sub = idx[(idx.split == a.split) & (idx.pair_rank == 0)].sample(min(a.n, int(((idx.split == a.split) & (idx.pair_rank == 0)).sum())),
                                                                      random_state=a.seed % (2**32 - 1))
    rows = []
    with torch.no_grad():
        for r in sub.itertuples():
            inst = load_instance(str(Path(a.root) / r.instance))
            s = instance_to_sample(inst)
            for shift in a.shifts:
                sample = dict(s)
                sample["patch_b"] = torch.roll(s["patch_a"], shifts=-shift, dims=2)
                batch = batch_to_device(collate_pairs([sample]), dev)
                o = model(batch["patch_a"], batch["patch_b"], **_model_kwargs(model, batch))
                _, comps = criterion(o, batch)
                h_st = float(comps["h_stereo"][0]) if "h_stereo" in comps else float(comps["h_pred"][0])
                rows.append({"site": r.site, "instance": r.instance, "shift_px": shift, "h_pred": float(comps["h_pred"][0]), "h_stereo": h_st,
                             "h_expected": expected_height(shift, float(inst.disp_offset_px), float(inst.gsd_m), float(inst.altitude_m), float(inst.baseline_m))})
    d = pd.DataFrame(rows)
    d.to_csv(out / "response.csv", index=False)
    slope, icpt = fit_slope(d.h_expected.to_numpy(), d.h_stereo.to_numpy())
    per_site = {s: fit_slope(g.h_expected.to_numpy(), g.h_stereo.to_numpy())[0] for s, g in d.groupby("site") if g.h_expected.nunique() > 1}
    res = {"checkpoint": a.checkpoint, "root": a.root, "split": a.split, "n_trees": int(sub.shape[0]), "shifts": a.shifts,
           "slope_stereo": slope, "intercept_stereo": icpt, "slope_by_site": per_site}
    (out / "response.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
