"""How much does the second frame contribute?  (audit 14.09, journal 202)  Inference-only ablation on an existing checkpoint:
the same test trees are evaluated with the real patch B and with patch B replaced by (a) patch A itself (zero parallax),
(b) patch B of another random tree (wrong parallax, plausible texture), (c) a blurred copy of A.  If the hybrid reads the
parallax, RMSE must rise sharply under (a)-(c); if it guesses height from the crown's appearance, it barely moves.
The stereo branch's own height (h_st), the appearance height (h_app) and the gate's alpha are reported separately.

    .venv/Scripts/python scripts/diagnostics/second_frame_ablation.py --checkpoint runs/hybrid_multi5_ctrl/best.pt \
        [--root data/neon_multi5_bl --split test --max-batches 0 --out runs/hybrid_multi5_ctrl/eval_analysis]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from treeheight.data import PairDataset, make_loader  # noqa: E402
from treeheight.data.dataset import batch_to_device  # noqa: E402
from treeheight.geometry import ScaleCalibration  # noqa: E402
from treeheight.losses import build_criterion  # noqa: E402
from treeheight.training.amp import amp_settings  # noqa: E402
from treeheight.training.checkpoint import model_from_checkpoint  # noqa: E402
from treeheight.training.metrics import regression_metrics  # noqa: E402
from treeheight.training.train import _model_kwargs  # noqa: E402
from treeheight.utils.seed import resolve_device  # noqa: E402

VARIANTS = ("real", "b_is_a", "b_shuffled", "b_blur_a")


def make_b(variant: str, a: torch.Tensor, b: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    if variant == "real":
        return b
    if variant == "b_is_a":
        return a
    if variant == "b_shuffled":
        perm = torch.randperm(a.shape[0], generator=gen)
        if a.shape[0] > 1:
            perm = torch.where(perm == torch.arange(a.shape[0]), (perm + 1) % a.shape[0], perm)  # no tree keeps its own B
        return b[perm.to(b.device)]
    if variant == "b_blur_a":
        k = 9
        w = torch.ones(3, 1, k, k, device=a.device, dtype=a.dtype) / (k * k)
        return F.conv2d(F.pad(a, (k // 2,) * 4, mode="reflect"), w, groups=3)
    raise ValueError(variant)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--root", default="data/neon_multi5_bl")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-batches", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dev = resolve_device(a.device)
    model, cfg, _ = model_from_checkpoint(a.checkpoint, dev)
    criterion = build_criterion(cfg, ScaleCalibration.from_config(cfg.geometry))
    use_amp, amp_dtype = amp_settings(dev, True, True)
    ds = PairDataset(a.root, cfg.data.index_csv, a.split, augment=False)
    loader = make_loader(ds, a.batch_size, shuffle=False, num_workers=4 if dev.type == "cuda" else 0)
    out = Path(a.out) if a.out else Path(a.checkpoint).parent / "eval_analysis"
    out.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(0)
    rows = []
    t0 = time.time()
    hybrid = getattr(model, "kind", "") == "hybrid"
    with torch.no_grad():
        for it, batch in enumerate(loader):
            if a.max_batches and it >= a.max_batches:
                break
            batch = batch_to_device(batch, dev)
            pa, pb = batch["patch_a"], batch["patch_b"]
            for variant in VARIANTS:
                b2 = make_b(variant, pa, pb, gen)
                with torch.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
                    o = model(pa, b2, **_model_kwargs(model, batch))
                _, comps = criterion(o, batch)
                h = comps["h_pred"].float().cpu().numpy()
                hs = comps["h_stereo"].float().cpu().numpy() if hybrid else h
                hap = comps["h_app"].float().cpu().numpy() if hybrid else np.full_like(h, np.nan)
                al = None
                if hybrid:
                    _, alpha = o["fuse"](comps["h_stereo"].float(), comps["h_app"].float(), o["app_feat"].float())
                    al = alpha.float().cpu().numpy()
                t = batch["height_m"].float().cpu().numpy()
                for i in range(len(h)):
                    rows.append({"variant": variant, "instance": batch["instance"][i], "site": batch["site"][i], "height_m": float(t[i]),
                                 "h": float(h[i]), "h_st": float(hs[i]), "h_app": float(hap[i]), "alpha": None if al is None else float(al[i])})
    df = pd.DataFrame(rows)
    df.to_csv(out / f"second_frame_ablation_{Path(a.root).name}_{a.split}.csv", index=False)
    lines = [f"# Что даёт второй кадр: `{a.checkpoint}`, {a.root} {a.split}, n = {int((df.variant == 'real').sum())} деревьев ({time.time() - t0:.0f} с)", "",
             "| вариант B | RMSE гибрида | смещ. | RMSE стерео-ветви h_st | смещ. h_st | RMSE вида h_app | α среднее |", "|:--|--:|--:|--:|--:|--:|--:|"]
    for v in VARIANTS:
        g = df[df.variant == v]
        m, ms, ma = regression_metrics(g.h, g.height_m), regression_metrics(g.h_st, g.height_m), regression_metrics(g.h_app, g.height_m)
        lines.append(f"| {v} | {m['rmse']:.3f} | {m['bias']:+.2f} | {ms['rmse']:.3f} | {ms['bias']:+.2f} | {ma['rmse']:.3f} | {g.alpha.mean() if g.alpha.notna().any() else float('nan'):.3f} |")
    lines += ["", "Чтение: b_is_a = нулевой параллакс (B := A); b_shuffled = кадр B чужого дерева; b_blur_a = размытая копия A. Рост RMSE ветви h_st",
              "относительно real — вклад настоящего второго кадра в стереооценку; рост RMSE гибрида — вклад в итог с учётом затвора."]
    (out / f"second_frame_ablation_{Path(a.root).name}_{a.split}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
