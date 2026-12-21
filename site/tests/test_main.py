"""Start-up of the app: a busy or reserved port is skipped, an explicitly requested busy port gives a clear message
(journal 443: port 8000 of the author's laptop is reserved by Windows, WinError 10013)."""
import socket

import pytest

from server import __main__ as start


def test_free_port_skips_a_busy_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        busy = s.getsockname()[1]
        port = start.free_port("127.0.0.1", busy, tries=10)
        assert busy < port < busy + 10


def test_free_port_gives_up_with_a_message(monkeypatch):
    class Busy(socket.socket):
        def bind(self, addr):
            raise OSError(10013, "forbidden")

    monkeypatch.setattr(start.socket, "socket", Busy)
    with pytest.raises(SystemExit, match="No free port in 8765-8767"):
        start.free_port("127.0.0.1", 8765, tries=3)


def test_explicit_busy_port_is_refused_clearly():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        with pytest.raises(SystemExit, match=f"Port {s.getsockname()[1]} cannot be used"):
            start.check_port("127.0.0.1", s.getsockname()[1])


def test_open_when_ready_opens_the_app_page(monkeypatch):
    opened = []

    class Answer:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(start.urllib.request, "urlopen", lambda url, timeout: Answer())
    monkeypatch.setattr(start.webbrowser, "open", opened.append)
    start.open_when_ready("http://127.0.0.1:8765/", timeout_s=1)
    assert opened == ["http://127.0.0.1:8765/app"]
