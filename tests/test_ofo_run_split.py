"""run_split.py of the OFO check (journal 463): the last row of a plot is its status, and a plot is retried only after a
network failure that wrote none of its folders."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ofo"))
import run_split as rs  # noqa: E402


def test_last_row_wins_and_only_clean_network_failures_are_retried(tmp_path):
    st = tmp_path / "status.csv"
    st.write_text("plot_id,mission_id,status,reason,seconds,finished\n"
                  "0001,000010,ok,,100,t\n"
                  "0002,000020,failed,ValueError: UAV split 'test' has no instances,90,t\n"
                  "0003,000030,failed,urllib.error.URLError: <urlopen error [Errno 11001] getaddrinfo failed>,2,t\n"
                  "0004,000040,failed,urllib.error.URLError: <urlopen error [Errno 11001] getaddrinfo failed>,2,t\n"
                  "0005,000050,failed,urllib.error.URLError: <urlopen error timed out>,2,t\n"
                  "0005,000050,ok,,120,t\n", encoding="utf-8")
    rows = rs.read_status(st)
    assert [r["plot_id"] for r in rows] == ["0001", "0002", "0003", "0004", "0005"] and rows[-1]["status"] == "ok"
    (tmp_path / "000040_0004").mkdir()  # 0004 wrote a folder before it failed: re-running it could mix two attempts
    assert rs.plots_to_retry(rows, lambda r: [tmp_path / f"{r['mission_id']}_{r['plot_id']}"]) == {"0003"}
    assert rs.read_status(tmp_path / "missing.csv") == []


def test_descriptive_models_skip_plots_that_already_have_predictions(tmp_path):
    """run_models.py (journal 466) resumes: a plot whose folder holds predictions is not evaluated again."""
    import run_models as rm

    (tmp_path / "0001").mkdir()
    (tmp_path / "0001" / "test_pair_predictions.csv").write_text("x\n", encoding="utf-8")
    (tmp_path / "0002").mkdir()  # a folder without predictions (an interrupted run) is still pending
    ok = [("0001", "000010"), ("0002", "000020"), ("0003", "000030")]
    assert rm.pending(ok, tmp_path, "test") == [("0002", "000020"), ("0003", "000030")]


def test_descriptive_models_pass_the_ground_mode_only_when_asked(tmp_path):
    """run_models.py --z0-mode (journal 524): the ground plane of the pair for T2-R; without it the CLI default stays."""
    import run_models as rm

    base = rm.eval_cmd("runs/x/best.pt", tmp_path / "ds", "test", tmp_path / "out")
    assert "--z0-mode" not in base and base[base.index("--checkpoint") + 1] == "runs/x/best.pt"
    plane = rm.eval_cmd("runs/x/best.pt", tmp_path / "ds", "test", tmp_path / "out", "zero")
    assert plane[-2:] == ["--z0-mode", "zero"] and plane[:-2] == base
