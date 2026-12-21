"""Start the local app:

    python -m server --repo "<main working tree>" [--port 8765] [--device auto|cuda|cpu] [--open] [--online]

The models come from the main branch's runs folder; DeepForest's weights from the local Hugging Face cache, so by default
the app does not touch the network (--online allows downloads).  Uploads live in var/jobs for 24 hours.

Without --port the first free port from 8765 is used: a port can be reserved by Windows itself (on the author's laptop
8000 belongs to an HTTP.sys service and cannot be bound, journal 443).  --open opens the app in the browser once the
server answers.  If the app already runs on one of those ports, a second start only opens it there (one server, one
GPU queue; journal 449).  Old jobs are removed at start and every hour.
"""
from __future__ import annotations

import argparse
import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

DEFAULT_PORT = 8765


def free_port(host: str, start: int, tries: int = 20) -> int:
    """The first port from ``start`` that can be bound on ``host``."""
    for port in range(start, start + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
            except OSError:
                continue
            return port
    raise SystemExit(f"No free port in {start}-{start + tries - 1}: pass another one with --port")


def check_port(host: str, port: int) -> None:
    """An explicitly requested port must be free; a clear message instead of a traceback from the server."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, port))
        except OSError as e:
            raise SystemExit(f"Port {port} cannot be used ({e.strerror}): leave out --port or choose another one") from e


def open_when_ready(url: str, timeout_s: float = 120.0) -> None:
    """Open ``url`` in the browser as soon as the health endpoint answers (runs in a background thread)."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url.rstrip("/") + "/api/health", timeout=2):
                webbrowser.open(url.rstrip("/") + "/app")
                return
        except OSError:
            time.sleep(0.5)


def running_instance(host: str, start: int = DEFAULT_PORT, tries: int = 20) -> str | None:
    """URL of this app if it already answers on one of the ports from ``start``."""
    import json

    for port in range(start, start + tries):
        url = f"http://{host}:{port}/"
        try:
            with urllib.request.urlopen(url + "api/health", timeout=0.5) as r:
                if json.loads(r.read().decode("utf-8")).get("app") == "treeheight-site":
                    return url
        except (OSError, ValueError):
            continue
    return None


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]), help="repository root with treeheight/ and runs/ (default: parent repo root)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=None, help=f"default: the first free port from {DEFAULT_PORT}")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--open", action="store_true", help="open the app in the browser when the server is ready")
    ap.add_argument("--online", action="store_true", help="allow Hugging Face downloads (DeepForest weights)")
    ap.add_argument("--offline", action="store_true", help="never contact Hugging Face (require local DeepForest cache)")
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # a redirected Windows console is cp1252: never crash on a path
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    from .inference import Engine, deepforest_cached

    if a.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    elif not a.online:
        if deepforest_cached():
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
        else:
            print("DeepForest weights are not in the local cache yet; they will be downloaded once on first use.", flush=True)
    if a.port is None:
        existing = running_instance(a.host)
        if existing:
            print(f"The app already runs at {existing}app - opening it there.")
            webbrowser.open(existing + "app")
            return
        port = free_port(a.host, DEFAULT_PORT)
    else:
        check_port(a.host, a.port)
        port = a.port
    repo = Path(a.repo).resolve()
    sys.path.insert(0, str(repo))  # the treeheight package of the main branch

    import uvicorn

    from .app import LOCAL_HOSTS, SITE, clean_old_jobs, create_app, prune_jobs

    jobs = SITE / "var" / "jobs"
    removed = clean_old_jobs(jobs)
    engine = Engine(repo, jobs, device=a.device, hash_now=True)
    app = create_app(engine, allowed_hosts=tuple(dict.fromkeys(LOCAL_HOSTS + (a.host,))))

    def cleanup():
        while True:
            time.sleep(3600)
            clean_old_jobs(jobs)
            prune_jobs(app.state.jobs)

    threading.Thread(target=cleanup, name="cleanup", daemon=True).start()
    url = f"http://{a.host}:{port}/"
    print(f"Two Views of a Tree: {url}app  (models from {repo}; {removed} old jobs removed)")
    print("Keep this window open while you use the app; closing it stops the app.", flush=True)
    if a.open:
        threading.Thread(target=open_when_ready, args=(url,), daemon=True).start()
    uvicorn.run(app, host=a.host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
