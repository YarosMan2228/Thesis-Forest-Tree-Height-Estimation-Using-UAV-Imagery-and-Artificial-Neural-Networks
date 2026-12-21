"""Weight-space mix of two checkpoints of the same model (WiSE-FT, Wortsman et al., CVPR 2022; journal 520).

theta(alpha) = (1 - alpha) * theta_A + alpha * theta_B for every floating-point tensor of the state dict (BatchNorm
running statistics included); integer tensors (BatchNorm batch counters) are taken from B.  Both checkpoints must hold
the same tensor names and shapes - B fine-tuned from A, as WiSE-FT assumes.  The new checkpoint keeps A's config and
records alpha and both source files with their SHA256; it goes to a NEW folder, nothing is overwritten.

    .venv/Scripts/python scripts/diagnostics/interpolate_checkpoints.py --a runs/render_hybrid_tex_s0/best.pt \\
        --b runs/render_hybrid_tex_tall_s0/best.pt --alpha 0.5 --out runs/wise_tall_a050
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest().upper()


def mix_state(a: dict, b: dict, alpha: float) -> dict:
    """(1 - alpha) * a + alpha * b for floating tensors, b for the others; names, shapes and dtypes must match."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must lie in [0, 1], got {alpha}")
    if set(a) != set(b):
        raise ValueError(f"different tensors: only in A {sorted(set(a) - set(b))[:3]}, only in B {sorted(set(b) - set(a))[:3]}")
    out = {}
    for k, ta in a.items():
        tb = b[k]
        if ta.shape != tb.shape or ta.dtype != tb.dtype:
            raise ValueError(f"{k}: {tuple(ta.shape)} {ta.dtype} in A against {tuple(tb.shape)} {tb.dtype} in B")
        if ta.is_floating_point():
            out[k] = ((1.0 - alpha) * ta.float() + alpha * tb.float()).to(ta.dtype)
        else:
            out[k] = tb.clone()
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="checkpoint the fine-tuning started from")
    ap.add_argument("--b", required=True, help="fine-tuned checkpoint")
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--out", required=True, help="new run folder; best.pt is written there")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: nothing is overwritten")
    from treeheight.training.checkpoint import load_checkpoint

    ca, cb = load_checkpoint(a.a), load_checkpoint(a.b)
    state = mix_state(ca["model"], cb["model"], a.alpha)
    meta = {"tool": "scripts/diagnostics/interpolate_checkpoints.py", "journal": 520, "alpha": a.alpha,
            "a": {"path": a.a, "sha256": sha256(a.a), "epoch": ca.get("epoch")},
            "b": {"path": a.b, "sha256": sha256(a.b), "epoch": cb.get("epoch")}}
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": state, "config": ca["config"], "epoch": -1, "best_rmse": float("nan"), "optimizer": None,
                "scheduler": None, "scaler": None, "extra": {"wise_ft": meta}}, out / "best.pt")
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps({"out": str(out / "best.pt"), "alpha": a.alpha, "tensors": len(state)}))


if __name__ == "__main__":
    main()
