"""The OFO check for a list of plots (journal 451): for every plot of the list, the protocol inputs
(prepare_mission.py), the pairs (build-drone-dataset) and the frozen T2 (evaluate-drone), then the metrics and the
decision rule once over all plots (compare.py).

    .venv/Scripts/python scripts/ofo/run_split.py --plots docs/ofo_test_plots_2026-09-29.csv --split test \
        --catalog <catalogue folder> --tag test0929

Every step writes into its own new folder (data/ofo/<mission>_<plot>_<tag>, runs/ofo_<tag>/<plot>); a plot whose
folder is complete is skipped (resume after an interruption), a failed step is recorded in
runs/ofo_<tag>/status.csv with its reason and the plot is left out, never re-run with other rules.  The SHA256 of
the checkpoint is checked first (the frozen T2 of docs/frozen_uav_checkpoint_t2.md).

--retry-network runs again, with the same rules, only the plots whose last row failed on the network before any of their
folders was written (a DNS outage failed six plots in 10 s, journal 463); the new outcome is appended as a second row, and
readers take the last row of each plot (read_status).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
T2 = "runs/render_hybrid_s0/best.pt"
T2_SHA256 = "f76d3cdb"  # prefix recorded in journals 432 and 451
NETWORK = re.compile(r"URLError|getaddrinfo|ConnectionError|ConnectionResetError|RemoteDisconnected|IncompleteRead|"
                     r"TimeoutError|timed out|HTTP Error 5\d\d")


def read_status(path: Path) -> list[dict]:
    """The last row of every plot of a status.csv, in the order the plots first appear (a retried plot has two rows)."""
    last: dict[str, dict] = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                last[r["plot_id"]] = r
    return list(last.values())


def plots_to_retry(rows: list[dict], folders) -> set[str]:
    """Plots whose last row failed on the network while none of their folders exists: re-running them with the same
    rules writes nothing twice.  `folders(row)` gives the folders the plot's steps write."""
    return {r["plot_id"] for r in rows
            if r["status"] == "failed" and NETWORK.search(r["reason"] or "") and not any(p.exists() for p in folders(r))}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def step(cmd: list[str], log: Path) -> tuple[bool, str]:
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        r = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    if r.returncode == 0:
        return True, ""
    tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:]
    return False, (tail[0] if tail else f"exit {r.returncode}")[:300]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plots", required=True, help="CSV with plot_id and mission_id")
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--checkpoint", default=T2)
    ap.add_argument("--retry-network", action="store_true",
                    help="run again, with the same rules, the plots whose last row failed on the network before writing any folder")
    a = ap.parse_args(argv)
    digest = sha256(ROOT / a.checkpoint)
    if a.checkpoint == T2 and not digest.startswith(T2_SHA256):
        raise SystemExit(f"{a.checkpoint}: SHA256 {digest[:16]} is not the frozen T2 ({T2_SHA256}...)")
    runs = ROOT / "runs" / f"ofo_{a.tag}"
    runs.mkdir(parents=True, exist_ok=True)
    status_csv = runs / "status.csv"
    rows = read_status(status_csv)
    done = {r["plot_id"] for r in rows}
    if a.retry_network:
        retry = plots_to_retry(rows, lambda r: [ROOT / "data" / "ofo" / f"{r['mission_id']}_{r['plot_id']}_{a.tag}", runs / r["plot_id"]])
        print(f"retrying after network failures: {sorted(retry)}", flush=True)
        done -= retry
    with open(ROOT / a.plots, encoding="utf-8") as f:
        plots = [(r["plot_id"].zfill(4), r["mission_id"].zfill(6)) for r in csv.DictReader(f)]
    new_file = not status_csv.exists()
    with open(status_csv, "a", newline="", encoding="utf-8") as sf:
        w = csv.writer(sf)
        if new_file:
            w.writerow(["plot_id", "mission_id", "status", "reason", "seconds", "finished"])
        for plot, mission in plots:
            if plot in done:
                continue
            t0 = time.time()
            prep = ROOT / "data" / "ofo" / f"{mission}_{plot}_{a.tag}"
            ds = prep / "dataset"
            ev = runs / plot
            log = runs / f"{plot}.log"
            ok, why = step([PY, "-X", "utf8", "scripts/ofo/prepare_mission.py", "--mission", mission, "--plot", plot, "--split", a.split,
                            "--catalog", a.catalog, "--out", str(prep)], log)
            if ok:
                ok, why = step([PY, "-X", "utf8", "-m", "treeheight", "build-drone-dataset", "--frames", str(prep / "frames"),
                                "--labels", str(prep / "labels.csv"), "--out", str(ds), "--camera", str(prep / "camera.json"),
                                "--align", "ground", "--target-gsd", "0.10", "--altitude-by-frame", str(prep / "altitude_by_frame.csv"),
                                "--pair-steps", "1", "2"], log)
            if ok:
                ok, why = step([PY, "-X", "utf8", "-m", "treeheight", "evaluate-drone", "--checkpoint", a.checkpoint, "--data", str(ds),
                                "--split", a.split, "--out", str(ev)], log)
            w.writerow([plot, mission, "ok" if ok else "failed", why, round(time.time() - t0, 1),
                        datetime.now().astimezone().isoformat(timespec="seconds")])
            sf.flush()
            print(f"{plot} {mission}: {'ok' if ok else 'FAILED ' + why} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
