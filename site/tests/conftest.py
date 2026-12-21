"""Tests of the site and its app server (journal 443).  Run with the main branch's environment:

    "<main working tree>/.venv/Scripts/python" -m pytest tests -q
"""
import sys
from pathlib import Path

SITE = Path(__file__).resolve().parents[1]
if str(SITE) not in sys.path:
    sys.path.insert(0, str(SITE))
