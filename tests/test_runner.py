import asyncio
import os
import sys
import time
from pathlib import Path

import pytest

from qubit.runner import Runner


def go(tmp_path, code, stop_on_output=False):
    script = tmp_path / "s.py"
    script.write_text(code, encoding="utf-8")
    msgs = []

    async def send(m):
        msgs.append(m)

    async def main():
        r = Runner(tmp_path)
        task = asyncio.create_task(r.run(script, send))
        if stop_on_output:
            while not any(m["type"] == "output" for m in msgs):
                await asyncio.sleep(0.05)
            assert r.stop()
        await asyncio.wait_for(task, 30)
        assert not r.busy

    asyncio.run(main())
    return msgs


def text(msgs, stream):
    return "".join(m["data"] for m in msgs if m["type"] == "output" and m["stream"] == stream)


def test_output_exit_code_and_env(tmp_path):
    msgs = go(tmp_path, "import os, sys\nprint('hi \u2713')\nprint('bad', file=sys.stderr)\n"
                        "print(os.path.isdir(os.environ['QB_RUN_DIR']), os.getcwd())\nsys.exit(3)\n")
    assert msgs[0]["type"] == "started" and msgs[-1]["type"] == "exit"
    assert msgs[-1]["code"] == 3 and not msgs[-1]["stopped"]
    assert "hi \u2713" in text(msgs, "stdout") and "True" in text(msgs, "stdout")
    assert str(tmp_path.resolve()) in text(msgs, "stdout") or str(tmp_path) in text(msgs, "stdout")
    assert "bad" in text(msgs, "stderr")


def test_stop_kills_quickly(tmp_path):
    t0 = time.monotonic()
    msgs = go(tmp_path, "import time\nprint('x', flush=True)\ntime.sleep(60)\n", stop_on_output=True)
    assert msgs[-1]["stopped"] is True
    assert time.monotonic() - t0 < 20


def alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(")")[1].split()[0] != "Z"
    except OSError:
        return True


@pytest.mark.skipif(os.name == "nt", reason="pid probing is POSIX-only here")
def test_stop_kills_grandchild(tmp_path):
    code = ("import subprocess, sys\n"
            "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            "print(c.pid, flush=True)\nimport time; time.sleep(60)\n")
    msgs = go(tmp_path, code, stop_on_output=True)
    pid = int(text(msgs, "stdout").split()[0])
    for _ in range(40):
        if not alive(pid):
            break
        time.sleep(0.1)
    assert not alive(pid)


def test_second_run_rejected(tmp_path):
    script = tmp_path / "s.py"
    script.write_text("import time; print('x', flush=True); time.sleep(30)")

    async def main():
        r = Runner(tmp_path)

        async def send(m):
            pass

        t = asyncio.create_task(r.run(script, send))
        while not r.busy:
            await asyncio.sleep(0.05)
        with pytest.raises(RuntimeError):
            await r.run(script, send)
        r.stop()
        await asyncio.wait_for(t, 30)

    asyncio.run(main())
