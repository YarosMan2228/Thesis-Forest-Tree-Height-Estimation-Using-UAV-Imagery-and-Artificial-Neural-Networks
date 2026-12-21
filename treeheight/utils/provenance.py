"""Provenance record for every training / evaluation output folder (audit 15.09, finding "no provenance in run artefacts";
journal 213).  ``write_run_meta`` drops ``run_meta.json`` next to the results with: git commit + dirty flag, host, platform,
python / torch versions, resolved device and precision, the config used, the sha256 of the dataset index and a UTC start time.
It never raises: a failure to collect one field becomes ``null`` and a failure to write is logged and ignored, so it cannot
stop a run (the numbers of chapter 7 are recomputed by scripts/make_results.py from these folders, and the thesis must be
able to say on which machine and code version each number was produced)."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import platform
import socket
import subprocess
import sys
from pathlib import Path


def git_state(cwd: str | Path | None = None) -> dict:
    """{"commit": short hash or None, "dirty": bool or None} without raising when git is absent."""
    out = {"commit": None, "dirty": None}
    try:
        kw = {"cwd": str(cwd) if cwd else None, "stderr": subprocess.DEVNULL, "timeout": 10}
        out["commit"] = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], **kw).decode().strip()
        status = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], **kw).decode()
        out["dirty"] = bool(status.strip())
    except Exception:  # noqa: BLE001 - git missing, not a repo, timeout: provenance must never break a run
        pass
    return out


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while True:
                b = f.read(chunk)
                if not b:
                    break
                h.update(b)
        return h.hexdigest()
    except OSError:
        return None


def collect_run_meta(cfg=None, device=None, precision: str | None = None, extra: dict | None = None) -> dict:
    meta = {
        "started_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "git": git_state(Path(__file__).resolve().parents[2]),
        "device": str(device) if device is not None else None,
        "precision": precision,
        "torch": None,
        "cuda": None,
        "gpu": None,
        "config_path": None,
        "data_root": None,
        "index_csv": None,
        "index_sha256": None,
    }
    try:
        import torch

        meta["torch"] = torch.__version__
        meta["cuda"] = torch.version.cuda
        if device is not None and getattr(device, "type", str(device)) == "cuda" and torch.cuda.is_available():
            meta["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    if cfg is not None:
        try:
            root = Path(getattr(cfg.data, "root", ""))
            idx = root / str(getattr(cfg.data, "index_csv", "index.csv"))
            meta["data_root"] = str(root)
            meta["index_csv"] = str(idx)
            meta["index_sha256"] = file_sha256(idx) if idx.exists() else None
            meta["config_path"] = getattr(cfg, "source_path", None)
        except Exception:  # noqa: BLE001
            pass
    if extra:
        meta.update(extra)
    return meta


def write_run_meta(out_dir: str | Path, cfg=None, device=None, precision: str | None = None, extra: dict | None = None,
                   log=None) -> dict | None:
    """Write ``<out_dir>/run_meta.json``; returns the record, or None if it could not be written."""
    try:
        meta = collect_run_meta(cfg, device, precision, extra)
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "run_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        return meta
    except Exception as e:  # noqa: BLE001
        if log:
            log(f"run_meta.json not written: {e}")
        return None
