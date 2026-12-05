"""Terminal (Phase 7b): /ws/term auth + Origin, a real shell on a pty (POSIX), venv on PATH."""
import os, re, sys, time
from pathlib import Path

import pytest

pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

from qubit import term  # noqa: E402
from qubit.server import create_app  # noqa: E402

BASE = "ws://127.0.0.1:8765"


@pytest.fixture()
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("QUBIT_SHELL", "/bin/sh" if os.name != "nt" else "")
    ws, fe = tmp_path / "ws", tmp_path / "fe"
    ws.mkdir(), fe.mkdir()
    (fe / "index.html").write_text("x", encoding="utf-8")
    return create_app(ws, "tok", 8765, vendor=tmp_path / "v", frontend=fe, runs=tmp_path / "runs")


def read_until(w, text, n=400):
    buf = ""
    for _ in range(n):
        m = w.receive_json()
        if m["type"] == "exit":
            break
        buf += m.get("data", "")
        if text in buf:
            return buf
    raise AssertionError(f"{text!r} not in terminal output: {buf[-400:]!r}")


def test_term_rejects_bad_token_and_origin(app):
    with TestClient(app, base_url="http://127.0.0.1:8765") as c:
        for url, hdr in ((f"{BASE}/ws/term?token=bad", {}), (f"{BASE}/ws/term", {}),
                         (f"{BASE}/ws/term?token=tok", {"origin": "http://evil.example"}),
                         ("ws://evil.example:8765/ws/term?token=tok", {})):
            with pytest.raises(WebSocketDisconnect):
                with c.websocket_connect(url, headers=hdr) as w:
                    w.receive_json()


@pytest.mark.skipif(os.name == "nt", reason="ConPTY (pywinpty) is checked by hand on Windows: see docs/CLAUDE.md checklist")
def test_term_echo_resize_and_exit(app):
    with TestClient(app, base_url="http://127.0.0.1:8765") as c:
        with c.websocket_connect(f"{BASE}/ws/term?token=tok&cols=90&rows=20", headers={"origin": "http://127.0.0.1:8765"}) as w:
            w.send_json({"type": "input", "data": "echo qb_$((40+2))\n"})
            assert "qb_42" in read_until(w, "qb_42")
            w.send_json({"type": "input", "data": "stty size\n"})
            read_until(w, "20 90")
            w.send_json({"type": "resize", "cols": 120, "rows": 40})
            w.send_json({"type": "input", "data": "stty size; echo CWD=$(pwd)\n"})
            out = read_until(w, "40 120")
            out += "" if f"CWD={term.ROOT.resolve()}" in out else read_until(w, f"CWD={term.ROOT.resolve()}")  # cwd = repo root
            w.send_json({"type": "input", "data": "exit 4\n"})
            while (m := w.receive_json())["type"] != "exit":
                pass
            assert m["code"] == 4


@pytest.mark.skipif(os.name == "nt", reason="POSIX pty")
def test_term_kill_on_close(app):
    with TestClient(app, base_url="http://127.0.0.1:8765") as c:
        with c.websocket_connect(f"{BASE}/ws/term?token=tok") as w:
            w.send_json({"type": "input", "data": "sleep 300 & echo PID=$!\n"})
            buf = ""
            while not (m := re.search(r"PID=(\d+)\s", buf)):
                buf += w.receive_json().get("data", "")
            pid = int(m.group(1))
        for _ in range(50):  # the backgrounded child dies with the shell's process group
            try:
                os.kill(pid, 0)
                stat = Path(f"/proc/{pid}/stat")
                if stat.exists() and stat.read_text().split(")")[1].split()[0] == "Z":
                    break
            except ProcessLookupError:
                break
            time.sleep(0.1)
        else:
            pytest.fail("background job survived the closed terminal")


def test_shell_env_puts_venv_first(monkeypatch):
    monkeypatch.setenv("QB_RUN_DIR", "/x")
    env = term.shell_env()
    first = env["PATH"].split(os.pathsep)[0]
    assert Path(first).name in ("bin", "Scripts") and "QB_RUN_DIR" not in env and env["TERM"] == "xterm-256color"
    assert (Path(first) / ("python.exe" if os.name == "nt" else "python")).exists()


def test_shell_cmd_choice(monkeypatch):
    monkeypatch.delenv("QUBIT_SHELL", raising=False)
    argv = term.shell_cmd()
    if os.name == "nt":
        assert argv[-2:] == ["--login", "-i"] or "powershell" in argv[0].lower()
    else:
        monkeypatch.setenv("SHELL", "/bin/zsh-custom")
        assert term.shell_cmd() == ["/bin/zsh-custom", "-i"]
    assert sys.platform  # nothing else to assert portably
