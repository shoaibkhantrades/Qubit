"""Server smoke test (used by CI): start, hit endpoints, run + stop a script over WebSocket, shut down."""
import json, re, subprocess, sys, threading, urllib.error, urllib.parse, urllib.request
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
    assert get("/static/echarts.js").status == 200 and get("/vendor/echarts/dist/echarts.min.js").status == 200  # P5c (needs `qubit assets`)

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
    H = {"X-Qubit-Token": token, "Content-Type": "application/json"}
    call = lambda method, path, body=None: json.load(http.open(urllib.request.Request(base + path, json.dumps(body).encode() if body else None, H, method=method), timeout=15))
    r = call("POST", "/api/lang/lint", {"code": "import os\nprint(nope)\n", "path": "_smoke_lint.py"})  # Phase 7a: Ruff diagnostics + format
    assert {"F401", "F821"} <= {d["code"] for d in r["diagnostics"]}, r
    assert call("POST", "/api/lang/format", {"code": "x=[1,2]\n"})["code"] == "x = [1, 2]\n"
    for _ in range(4):  # Jedi: the first request can wait for the background warm-up
        try:
            if "loads" in {i["label"] for i in call("POST", "/api/lang/complete", {"code": "import json\njson.lo", "line": 2, "col": 8})["items"]}:
                break
        except urllib.error.HTTPError as e:
            assert e.code == 504, e.code
    else:
        sys.exit("FAIL: jedi completion")
    call("PUT", "/api/file", {"path": "_smoke_fail.py", "content": "import qb\nqb.text('partial')\nraise ValueError('smoke boom')\n"})
    try:  # Phase 2.5: a failing run streams an error card (stderr tail), the run store restores it over REST, and the run can be deleted
        with connect(f"ws://{base[len('http://'):]}/ws?token={token}") as ws:
            ws.send(json.dumps({"type": "run", "path": "_smoke_fail.py"}))
            items, rid = [], None
            while True:
                m = json.loads(ws.recv(timeout=60))
                rid = m.get("run", rid)
                if m["type"] == "result":
                    items.append(m["item"])
                if m["type"] == "exit":
                    assert m["code"] == 1, m
                    break
        err = [i for i in items if i.get("id") == "__error"]
        assert len(err) == 1 and "smoke boom" in err[0]["text"] and err[0]["opts"] == {"error": True}, items
        assert any(i.get("id") == "__error" for i in call("GET", f"/api/run/{rid}/items")["items"])
        assert call("DELETE", f"/api/run/{rid}") == {"ok": True}
        assert rid not in [r["id"] for r in call("GET", "/api/runs")]
    finally:
        call("DELETE", "/api/file?path=_smoke_fail.py")
    call("PUT", "/api/file", {"path": "_smoke_lod.py", "content": "import numpy as np, qb\nx = np.arange(300000.0)\nqb.plot({'data': [{'type': 'scattergl', 'mode': 'lines', 'x': x, 'y': np.sin(x / 500)}]}, title='big')\nqb.table({'g': ['a', 'b', 'a'], 'v': [1.0, 2.0, 3.0]}, title='t')\n"})
    try:  # Phase 2.6: zoom LOD, summary (derived table) and table -> chart over real HTTP
        with connect(f"ws://{base[len('http://'):]}/ws?token={token}") as ws:
            ws.send(json.dumps({"type": "run", "path": "_smoke_lod.py"}))
            items, rid = {}, None
            while True:
                m = json.loads(ws.recv(timeout=60))
                rid = m.get("run", rid)
                if m["type"] == "result":
                    items[m["item"]["kind"]] = m["item"]
                if m["type"] == "exit":
                    assert m["code"] == 0, m
                    break
        pn, tn = items["plot"]["n"], items["table"]["n"]
        assert items["plot"]["opts"]["lod"]["0"]["n"] == 300000
        lod = call("GET", f"/api/run/{rid}/item/{pn}/lod?trace=0&x0=1000&x1=2000&points=300")
        assert lod["lod"] and len(lod["x"]) == 300 and lod["n"] > 900, lod
        sm = call("POST", f"/api/run/{rid}/item/{tn}/summary", {"group_by": ["g"], "aggs": [{"col": "v", "fn": "sum"}]})
        assert sm["n"] < 0 and call("GET", f"/api/run/{rid}/item/{sm['n']}/rows")["rows"] == [["a", 4.0], ["b", 2.0]]
        ch = call("GET", f"/api/run/{rid}/item/{tn}/chart?req=" + urllib.parse.quote(json.dumps({"type": "histogram", "x": "v", "bins": 5})))
        assert sum(ch["data"][0]["y"]) == 3
        for bad in (f"/api/run/{rid}/item/{pn}/lod?trace=0&x0=5&x1=1", f"/api/run/{rid}/item/{tn}/chart?req=%7Bbad"):
            try:
                call("GET", bad)
                sys.exit("FAIL: bad request accepted " + bad)
            except urllib.error.HTTPError as e:
                assert e.code == 400, e.code
        assert get("/static/popout.html").status == 200 and get("/static/ui.js").status == 200
    finally:
        call("DELETE", "/api/file?path=_smoke_lod.py")
    call("PUT", "/api/file", {"path": "_smoke_data.py", "content": "import qb\nd = qb.data.synthetic(2000, seed=1)\nh = qb.data.resample(d, '1h')\nqb.table(h, title='h')\nqb.plot({'data': [{'type': 'candlestick', 'x': h['ts'].to_numpy(), 'open': h['open'], 'high': h['high'], 'low': h['low'], 'close': h['close']}]}, title='c')\n"})
    try:  # Phase 3: qb.data works inside a run (lazy import, synthetic path, no network) and results reach the viewer
        with connect(f"ws://{base[len('http://'):]}/ws?token={token}") as ws:
            ws.send(json.dumps({"type": "run", "path": "_smoke_data.py"}))
            kinds = set()
            while True:
                m = json.loads(ws.recv(timeout=60))
                if m["type"] == "result":
                    kinds.add(m["item"]["kind"])
                if m["type"] == "exit":
                    assert m["code"] == 0, m
                    break
        assert {"table", "plot"} <= kinds, kinds
    finally:
        call("DELETE", "/api/file?path=_smoke_data.py")
    with connect(f"ws://{base[len('http://'):]}/ws?token={token}") as ws:  # Phase 4a: research_demo (synthetic data when nothing is stored) -> auto views in tabs
        ws.send(json.dumps({"type": "run", "path": "examples/research_demo.py"}))
        tabs, kinds = set(), set()
        while True:
            m = json.loads(ws.recv(timeout=90))
            if m["type"] == "result":
                tabs.add(m["item"].get("tab"))
                kinds.add(m["item"]["kind"])
            if m["type"] == "exit":
                assert m["code"] == 0, m
                break
        assert {"Overview", "Calendar", "Risk", "Time", "Trades", "Benchmark"} <= tabs and {"metrics", "table", "plot"} <= kinds, (tabs, kinds)
    with connect(f"ws://{base[len('http://'):]}/ws?token={token}") as ws:  # Phase 4b: cookbook 01 (daily + crosstab + perf, synthetic fallback)
        ws.send(json.dumps({"type": "run", "path": "examples/cookbook/01_first_candle_direction.py"}))
        tabs, ids = set(), set()
        while True:
            m = json.loads(ws.recv(timeout=120))
            if m["type"] == "result":
                tabs.add(m["item"].get("tab"))
                ids.add(m["item"].get("id"))
            if m["type"] == "exit":
                assert m["code"] == 0, m
                break
        assert {"Overview", "Stability", "Calendar"} <= tabs and {"study_crosstab.matrix", "edge", "rule:perf.equity"} <= ids, (tabs, ids)
    call("PUT", "/api/file", {"path": "_smoke_sweep.py", "content": "import numpy as np, qb\nfrom qb.verify import synthetic\n\n@qb.kernel\ndef k(o, h, l, c, v, ts, n):\n    m = qb.nb.sma(c, n)\n    return np.where(c > m, 1.0, 0.0)\n\nsw = qb.sweep(k, synthetic(1500, seed=2), grid={'n': range(5, 45)}, name='smoke')\nsw.show()\n"})
    try:  # Phase 6c: qb.sweep inside a run (numba compile + live card + sweep views in tabs)
        with connect(f"ws://{base[len('http://'):]}/ws?token={token}") as ws:
            ws.send(json.dumps({"type": "run", "path": "_smoke_sweep.py"}))
            tabs, ids = set(), set()
            while True:
                m = json.loads(ws.recv(timeout=180))
                if m["type"] == "result":
                    tabs.add(m["item"].get("tab"))
                    ids.add(m["item"].get("id"))
                if m["type"] == "exit":
                    assert m["code"] == 0, m
                    break
        assert {"sweep.overview", "sweep.importance"} <= ids and {"Overview", "Top"} <= tabs, (tabs, ids)
    finally:
        call("DELETE", "/api/file?path=_smoke_sweep.py")
    assert get("/static/results.js").status == 200
    print("smoke OK")
finally:
    p.terminate()
