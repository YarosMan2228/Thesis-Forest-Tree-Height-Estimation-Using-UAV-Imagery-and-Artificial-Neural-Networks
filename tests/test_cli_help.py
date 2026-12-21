"""The command-line help must print under any console encoding (journal 707)."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMANDS = ("select-sites", "label-stats", "download-neon", "build-dataset", "train", "evaluate", "build-drone-dataset",
            "evaluate-drone")                         # the commands named in Table A2.1 of the thesis


def test_help_prints_when_the_output_encoding_has_no_latvian_letters():
    env = dict(os.environ, PYTHONIOENCODING="cp1252")   # what Windows uses for redirected output
    r = subprocess.run([sys.executable, "-m", "treeheight", "--help"], cwd=ROOT, env=env, capture_output=True, timeout=300)
    assert r.returncode == 0, r.stderr.decode("cp1252", "replace")[-800:]
    out = r.stdout.decode("cp1252", "replace")
    for c in COMMANDS:
        assert c in out
