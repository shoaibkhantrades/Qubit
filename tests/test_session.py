"""Session mode (Phase 7b): real child process, shared namespace, tracebacks, items, interrupt, restart, server rules."""
import asyncio, json, os, time
from pathlib import Path

import pytest

from qubit.results import RunStore
from qubit.session import Session, describe, scan

ROOT = Path(__file__).resolve().parent.parent


def drive(tmp_path, steps, timeout=60):
    """Run `steps(s, wait)` against a real Session; returns every message the clients saw."""
    msgs = []

    async def main():
        s = Session(tmp_path / "ws", RunStore(tmp_path / "runs"))
        (tmp_path / "ws").mkdir(exist_ok=True)

        async def got(m):
            msgs.append(m)

        s.clients.add(got)

        async def wait(cid, state=("ok", "error")):
            for _ in range(int(timeout * 20)):
                if any(m.get("type") == "cell" and m.get("id") == cid and m.get("state") in state for m in msgs):
                    return next(m for m in msgs if m.get("type") == "cell" and m.get("id") == cid and m["state"] in state)
                await asyncio.sleep(0.05)
            raise AssertionError(f"cell {cid} never reached {state}: {msgs[-5:]}")

        try:
            await steps(s, wait)
        finally:
            await s.stop()

    asyncio.run(main())
    return msgs


def out(msgs, stream=None):
    return "".join(m["data"] for m in msgs if m.get("type") == "output" and (stream is None or m["stream"] == stream))


def test_namespace_persists_stdout_and_items(tmp_path):
    async def steps(s, wait):
        await s.run_cell("a", "x = 41\nprint('hello', x)", "nb.py", 0)
        assert (await wait("a"))["state"] == "ok"
        await s.run_cell("b", "x += 1\nprint(x)\nqb.show('card', title='T')\nimport subprocess, sys\nsubprocess.run([sys.executable, '-c', 'print(7)'])", "nb.py", 5)
        r = await wait("b")
        assert r["state"] == "ok" and r["vars"] >= 1 and r["seconds"] >= 0
        for _ in range(40):  # items.jsonl tail polls every 100 ms
            await asyncio.sleep(0.05)
        assert s.status()["state"] == "idle" and s.status()["run"] == s.run_id

    msgs = drive(tmp_path, steps)
    assert "hello 41" in out(msgs, "stdout") and "42" in out(msgs, "stdout")
    assert "7" in out(msgs)  # a subprocess writing to fd 1 reaches the Console and does not break the protocol
    res = [m for m in msgs if m["type"] == "result"]
    assert any(m["item"].get("title") == "T" and m["item"]["kind"] == "text" for m in res)
    assert all(m["run"] == res[0]["run"] for m in res)  # session items carry the session run id
    var = [m["item"] for m in res if m["item"].get("id") == "__vars"]
    assert var and var[-1]["tab"] == "Variables" and var[-1]["kind"] == "table"
    meta = json.loads((tmp_path / "runs" / res[0]["run"] / "meta.json").read_text())
    assert meta["path"] == "session" and meta["session"] is True


def test_traceback_maps_to_file_lines(tmp_path):
    async def steps(s, wait):
        await s.run_cell("a", "y = 1\n\n1 / 0\n", "pkg/study.py", 10)
        assert (await wait("a"))["state"] == "error"
        await s.run_cell("b", "def f(:\n", "pkg/study.py", 20)
        assert (await wait("b"))["state"] == "error"
        await s.run_cell("c", "print(y)", "pkg/study.py", 0)  # an error never kills the session or the namespace
        assert (await wait("c"))["state"] == "ok"

    msgs = drive(tmp_path, steps)
    err = out(msgs, "stderr")
    assert 'File "pkg/study.py", line 13' in err and "ZeroDivisionError" in err and "1 / 0" in err
    assert 'pkg/study.py", line 21' in err and "SyntaxError" in err
    assert "qubit/session.py" not in err.replace("\\", "/")  # session frames are stripped
    assert out(msgs, "stdout").strip().endswith("1")


def test_restart_clears_namespace(tmp_path):
    async def steps(s, wait):
        await s.run_cell("a", "z = 5", "nb.py", 0)
        await wait("a")
        first = s.run_id
        await s.restart()
        assert s.run_id != first
        await s.run_cell("b", "print(z)", "nb.py", 0)
        assert (await wait("b"))["state"] == "error"

    msgs = drive(tmp_path, steps)
    assert "NameError" in out(msgs, "stderr")
    assert any(m["type"] == "session" and m["state"] == "off" and m.get("message") == "Session stopped" for m in msgs)


def test_one_cell_at_a_time_and_interrupt(tmp_path):
    async def steps(s, wait):
        await s.run_cell("a", "import time\nn = 0\nwhile True:\n    n += 1\n    time.sleep(0.01)\n", "nb.py", 0)
        await wait("a", ("running",))
        with pytest.raises(RuntimeError):
            await s.run_cell("b", "print(1)", "nb.py", 0)
        assert s.interrupt()
        assert (await wait("a"))["state"] == "error"
        await s.run_cell("c", "print('n alive', n > 0)", "nb.py", 0)
        assert (await wait("c"))["state"] == "ok"
        assert not s.interrupt()  # idle: nothing to interrupt

    msgs = drive(tmp_path, steps)
    assert "KeyboardInterrupt" in out(msgs, "stderr") and "n alive True" in out(msgs, "stdout")


def test_child_death_is_reported(tmp_path):
    async def steps(s, wait):
        await s.run_cell("a", "import os\nos._exit(3)", "nb.py", 0)
        await wait("a", ("error",))
        await asyncio.wait_for(s.life, 20)
        assert not s.alive and s.status()["state"] == "off"

    msgs = drive(tmp_path, steps)
    off = [m for m in msgs if m["type"] == "session" and m["state"] == "off"]
    assert off and off[-1]["code"] == 3 and "next cell starts a new session" in off[-1]["message"]


def test_describe_variables():
    np = pytest.importorskip("numpy")
    pl = pytest.importorskip("polars")
    a = describe("a", np.zeros((1000, 3)))
    assert a["type"] == "ndarray" and a["shape"] == "(1000, 3)" and a["size_mb"] == 0.024 and a["value"].startswith("float64")
    d = describe("df", pl.DataFrame({"ts": [1, 2], "close": [1.0, 2.0]}))
    assert d["shape"] == "(2, 2)" and d["value"] == "columns: ts, close"
    s = describe("s", "x" * 500)
    assert len(s["value"]) <= 80 and s["shape"] == "len 500"
    rows = {r["name"] for r in scan({"x": 1, "_p": 2, "np": np, "f": len, "g": lambda: 0, "L": [1, 2]})}
    assert rows == {"x", "L"}


@pytest.mark.skipif(os.name == "nt", reason="interrupt of a blocking sleep is a POSIX SIGINT feature")
def test_interrupt_blocking_sleep(tmp_path):
    async def steps(s, wait):
        await s.run_cell("a", "import time\ntime.sleep(60)", "nb.py", 0)
        await wait("a", ("running",))
        await asyncio.sleep(0.3)
        t0 = time.monotonic()
        s.interrupt()
        await wait("a")
        assert time.monotonic() - t0 < 5

    drive(tmp_path, steps)


# ---- server rules over the WebSocket ----
def test_ws_cell_rules(tmp_path):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from qubit.server import create_app

    ws, fe = tmp_path / "ws", tmp_path / "fe"
    ws.mkdir(), fe.mkdir()
    (fe / "index.html").write_text("x", encoding="utf-8")
    app = create_app(ws, "tok", 8765, vendor=tmp_path / "v", frontend=fe, runs=tmp_path / "runs")
    with TestClient(app, base_url="http://127.0.0.1:8765") as c:  # one event loop for the app's lifetime (like uvicorn)
        _ws_rules(c, app)


def _ws_rules(c, app):
    with c.websocket_connect("ws://127.0.0.1:8765/ws?token=tok") as w:
        assert w.receive_json() == {"type": "session", "state": "off", "run": None, "vars": 0, "cell": None}
        w.send_json({"type": "cell", "id": "c1", "code": "print('hi')", "path": "../x.py", "line0": 0})
        assert w.receive_json()["type"] == "error"  # path guard
        w.send_json({"type": "cell", "id": "c1", "code": 5, "path": "a.py"})
        assert w.receive_json()["message"] == "invalid cell"
        w.send_json({"type": "cell", "id": "c1", "code": "print('hi')", "path": "a.py", "line0": 0})
        seen = []
        for _ in range(200):
            m = w.receive_json()
            seen.append(m)
            if m["type"] == "cell" and m["state"] == "ok":
                break
        assert any(m["type"] == "output" and "hi" in m["data"] for m in seen)
    assert app.state.session.alive  # tab closed: the session survives for reattach
    with c.websocket_connect("ws://127.0.0.1:8765/ws?token=tok") as w:
        st = w.receive_json()
        assert st["type"] == "session" and st["state"] == "idle" and st["vars"] == 0
        w.send_json({"type": "session", "action": "stop"})
        while (m := w.receive_json())["type"] != "session" or m["state"] != "off":
            pass
    assert not app.state.session.alive
