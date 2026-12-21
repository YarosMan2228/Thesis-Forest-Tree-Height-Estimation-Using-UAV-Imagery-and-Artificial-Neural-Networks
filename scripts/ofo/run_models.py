"""The descriptive models of journal 451 on the pairs already built by run_split.py: evaluate-drone of another checkpoint
with the frozen protocol (z0 ring_median) for every plot whose primary run is 'ok', into new folders
runs/ofo_<tag>_<name>/<plot>.  Descriptive only: no decision is taken on them (journal 451).
--z0-mode passes another ground to evaluate-drone (journal 524: T2-R with the ground plane of the pair, z0 zero, the mode
of the own flight since journal 473); without it the frozen protocol's default ring_median is used, as before.

    .venv/Scripts/python scripts/ofo/run_models.py --tag test0929b --split test \
        --model bnfixed=runs/hybrid_multi5_bnfixed_s0/best.pt --model single=runs/single_image_multi5/best.pt

Plots whose folder already holds predictions are skipped (resume); every outcome goes to runs/ofo_<tag>_<name>/status.csv
with the SHA256 prefix of the checkpoint.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_split import ROOT, read_status, sha256, step  # noqa: E402

PY = sys.executable


def eval_cmd(ckpt: str, ds: Path, split: str, out: Path, z0_mode: str | None = None) -> list[str]:
    """The evaluate-drone command of one plot; z0_mode None keeps the CLI default (ring_median)."""
    cmd = [PY, "-X", "utf8", "-m", "treeheight", "evaluate-drone", "--checkpoint", ckpt, "--data", str(ds), "--split", split,
           "--out", str(out)]
    return cmd + (["--z0-mode", z0_mode] if z0_mode else [])


def pending(ok: list[tuple[str, str]], out_root: Path, split: str) -> list[tuple[str, str]]:
    """The (plot, mission) pairs of `ok` whose folder under out_root has no predictions yet."""
    return [(p, m) for p, m in ok if not (out_root / p / f"{split}_pair_predictions.csv").exists()]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--model", action="append", required=True, help="name=checkpoint, repeatable")
    ap.add_argument("--z0-mode", choices=["zero", "ring_median", "ring_percentile"], default=None,
                    help="ground passed to evaluate-drone (default: the CLI default, ring_median)")
    a = ap.parse_args(argv)
    ok = [(r["plot_id"], r["mission_id"]) for r in read_status(ROOT / "runs" / f"ofo_{a.tag}" / "status.csv") if r["status"] == "ok"]
    for spec in a.model:
        name, ckpt = spec.split("=", 1)
        digest = sha256(ROOT / ckpt)[:16]
        out_root = ROOT / "runs" / f"ofo_{a.tag}_{name}"
        out_root.mkdir(parents=True, exist_ok=True)
        status = out_root / "status.csv"
        new = not status.exists()
        with open(status, "a", newline="", encoding="utf-8") as sf:
            w = csv.writer(sf)
            if new:
                w.writerow(["plot_id", "mission_id", "checkpoint", "sha256", "status", "reason", "seconds", "finished"])
            for plot, mission in pending(ok, out_root, a.split):
                t0 = time.time()
                ds = ROOT / "data" / "ofo" / f"{mission}_{plot}_{a.tag}" / "dataset"
                good, why = step(eval_cmd(ckpt, ds, a.split, out_root / plot, a.z0_mode), out_root / f"{plot}.log")
                w.writerow([plot, mission, ckpt, digest, "ok" if good else "failed", why, round(time.time() - t0, 1),
                            datetime.now().astimezone().isoformat(timespec="seconds")])
                sf.flush()
                print(f"{name} {plot}: {'ok' if good else 'FAILED ' + why}", flush=True)


if __name__ == "__main__":
    main()
