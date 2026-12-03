"""Server smoke test (used by CI): start, hit endpoints, run + stop a script over WebSocket, shut down."""
import json, re, subprocess, sys, threading, urllib.error, urllib.request
from pathlib import Path

from websockets.sync.client import connect

ROOT = Path(__file__).resolve().parent.parent
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
p = subprocess.Popen([sys.executable, "-m", "qubit", "start", "--no-browser"], cwd=ROOT,
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
threading.Timer(120, p.kill).start()  # hard timeout
try:
    url = next(m.group(0) for m in (re.search(r"http://\S+", line) for line in p.stdout) if m)
    base, token = url.split("/?t=")

    def get(path, headers=None):
        return http.open(urllib.request.Request(base + path, headers=headers or {}), timeout=15)

    assert json.load(get("/api/health"))["ok"]
    assert token in get("/?t=" + token).read().decode()
    try:
        get("/api/tree")
        sys.exit("FAIL: /api/tree reachable without token")
    except urllib.error.HTTPError as e:
        assert e.code == 401, e.code
    assert get("/api/tree", {"X-Qubit-Token": token}).status == 200
    assert get("/vendor/monaco-editor/min/vs/loader.js").status == 200  # needs `qubit assets` first
    assert get("/static/app.js").status == 200

    with connect(f"ws://{base[len('http://'):]}/ws?token={token}") as ws:
        ws.send(json.dumps({"type": "run", "path": "examples/hello.py"}))
        stopped = False
        while True:
            m = json.loads(ws.recv(timeout=30))
            if m["type"] == "output" and not stopped:
                ws.send(json.dumps({"type": "stop"}))
                stopped = True
            if m["type"] == "exit":
                assert m["stopped"], m
                break
    with connect(f"ws://{base[len('http://'):]}/ws?token={token}") as ws:  # results protocol: a tiny script emits text + metrics
        ws.send(json.dumps({"type": "run", "path": "examples/results_demo.py"}))
        kinds = set()
        while True:
            m = json.loads(ws.recv(timeout=60))
            if m["type"] == "result":
                kinds.add(m["item"]["kind"])
            if m["type"] == "exit":
                assert m["code"] == 0, m
                break
        assert {"table", "plot", "metrics"} <= kinds, kinds
    print("smoke OK")
finally:
    p.terminate()
