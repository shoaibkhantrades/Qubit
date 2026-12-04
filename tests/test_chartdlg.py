"""P5v: chart dialog + Edit chart. Server contract the dialog relies on (catalog `uses`, /columns, /chart round trip of opts.chart), the REAL frontend/chartdlg.js helpers
through Node (skipped without Node), and static rules (tokens only, no innerHTML/eval/CDN, accessible names, script order untouched). The DOM itself is covered by the manual checklist."""
import json, re, shutil, subprocess, sys
from pathlib import Path

import pytest

pl = pytest.importorskip("polars")
import qb  # noqa: E402
import qb.charts as ch  # noqa: E402
from test_chart_api import G, seed  # noqa: E402
from test_results import client_for  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
JS = (ROOT / "frontend" / "chartdlg.js").read_text("utf-8")
FRAMES = {"ts": ch._d_ts, "cat": ch._d_cat, "ohlc": ch._d_ohlc, "corr": ch._d_corr, "flow": ch._d_flow, "hier": ch._d_hier}


def test_catalog_uses_are_registry_driven(tmp_path):
    c, ws, H = client_for(tmp_path)
    cat = {e["type"]: e for e in c.get("/api/charts/catalog", headers=H).json()}
    assert all(set(e["uses"]) <= set(e["opts"]) for e in cat.values()) and all(e["uses"] == [] for e in cat.values() if e["status"] == "planned")
    assert {"agg", "top", "sort"} <= set(cat["bar"]["uses"]) and {"bins", "normal"} <= set(cat["histogram"]["uses"]) and "bins" not in cat["bar"]["uses"] and {"layout", "directed"} <= set(cat["graph"]["uses"])
    assert "window" in cat["line"]["uses"] and "brick" in cat["renko"]["uses"] and set(ch.CHARTS["waterfall"].opts) <= set(cat["waterfall"]["uses"])


def test_js_constants_match_the_registry():
    assert re.search(r"const AGGS = \[" + ", ".join(f"'{a}'" for a in ch.AGGS) + r"\]", JS)
    known = re.search(r"const KNOWN = \{(.*?)\};", JS, re.S).group(1)
    assert set(re.findall(r"(\w+): \['", known)) <= ch.COMMON  # every built-in control is a COMMON option the server accepts
    assert set(re.findall(r"'(percent|zscore)'", known)) == {"percent", "zscore"}


@pytest.mark.parametrize("kind", ["line", "echarts"])
def test_edit_chart_round_trip(tmp_path, monkeypatch, kind):
    """What Edit chart does: read opts.chart + the source columns of a script plot, ask /chart for another type, get a spec for it."""
    c, ws, H = client_for(tmp_path)
    rid, u = seed(c, monkeypatch)
    df = ch._d_ts().filter(pl.col("sym") != "SOL")
    qb.chart("line" if kind == "line" else "graph", df if kind == "line" else ch._d_flow(), **({"x": "ts", "y": "price", "color": "sym"} if kind == "line" else {"source": "source", "target": "target", "value": "value"}), title="orig")
    it = c.get(f"/api/run/{rid}/items", headers=H).json()["items"][0]
    assert it["kind"] == ("plot" if kind == "line" else "echarts") and it["opts"]["chart"]["type"] == ("line" if kind == "line" else "graph")
    cols = c.get(f"{u}/{it['n']}/columns", headers=H).json()
    assert ({"ts", "price", "sym"} if kind == "line" else {"source", "target", "value"}) <= {x["name"] for x in cols}
    req = {"type": "area", "roles": {"x": "ts", "y": ["price"], "color": "sym"}, "opts": {"normalize": "percent"}} if kind == "line" else {"type": "graph", "roles": {"source": "source", "target": "target"}, "opts": {"layout": "circular", "directed": True}}
    r = G(c, H, f"{u}/{it['n']}/chart", req)
    assert r.status_code == 200, r.text
    sp = r.json()
    assert ("data" in sp) if kind == "line" else sp["kind"] == "echarts"
    assert G(c, H, f"{u}/{it['n']}/chart", {"type": "nope", "roles": {}}).status_code == 400 and G(c, H, f"{u}/{it['n']}/chart", {"type": "histogram", "roles": {"x": "sym"}}).status_code == 400  # wrong dtype stays an error the dialog shows


def test_plot_without_source_is_not_editable(tmp_path, monkeypatch):
    c, ws, H = client_for(tmp_path)
    rid, u = seed(c, monkeypatch)
    qb.chart("histogram", ch._d_ts(), x="ret", editable=False)
    it = c.get(f"/api/run/{rid}/items", headers=H).json()["items"][0]
    assert "chart" not in it.get("opts", {}) and c.get(f"{u}/{it['n']}/columns", headers=H).status_code in (400, 404)


NODE = r"""
import { assign, suggest, missing, parseOpt, accepts, classes, toItem } from './chartdlg.mjs';
import fs from 'node:fs';
const { cat, frames } = JSON.parse(fs.readFileSync('in.json', 'utf8')), out = { assign: {}, suggest: {} };
for (const [f, cols] of Object.entries(frames)) {
  out.suggest[f] = suggest(cat, cols).map((c) => c.type);
  out.assign[f] = Object.fromEntries(cat.filter((c) => c.status === 'ready').map((c) => [c.type, missing(c, assign(c, cols)).length ? null : assign(c, cols)]));
}
const line = cat.find((c) => c.type === 'line'), cols = frames.ts;
out.keep = assign(line, cols, { x: 'ts', y: ['volume'], color: 'sym' }); out.drop = assign(line, cols, { y: ['nope'] }); out.cls = ['Int64', 'UInt8', 'Float32', 'Decimal(10, 2)', "Datetime(time_unit='ms', time_zone='UTC')", 'Date', 'String', 'Boolean', 'Categorical', 'List(Int64)'].map(classes);
out.opt = ['', ' true', 'false', '12', '2.5', '60, 80,100', 'abc', '1,x'].map(parseOpt);
out.item = [toItem({ kind: 'echarts', option: { title: { text: 'T' }, series: [] }, sampled: [9, 3] }), toItem({ data: [], layout: { title: { text: 'P' } } }, { height: 300 })];
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed (the dialog helpers are tested only where Node exists)")
def test_js_helpers_agree_with_the_server_binder(tmp_path):
    from qubit import results
    (tmp_path / "chartdlg.mjs").write_text(JS, "utf-8")
    (tmp_path / "t.mjs").write_text(NODE, "utf-8")
    frames = {k: [{"name": n, "dtype": str(t)} for n, t in f().schema.items()] for k, f in FRAMES.items()}
    (tmp_path / "in.json").write_text(json.dumps({"cat": results.catalog(), "frames": frames}), "utf-8")
    r = subprocess.run(["node", "t.mjs"], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout)
    n_ok = 0
    for f, mk in FRAMES.items():  # every role assignment the dialog would make must pass the server's own validation (dtype classes, arity)
        df = mk()
        for t, roles in o["assign"][f].items():
            if roles is not None:
                ch.bind(ch.CHARTS[t], df, dict(roles))
                n_ok += 1
        assert set(o["suggest"][f]) == {t for t, r_ in o["assign"][f].items() if r_ is not None}
    assert n_ok > 150 and o["suggest"]["ts"][0] == "line" and "histogram" in o["suggest"]["cat"] and "candlestick" in o["suggest"]["ohlc"] and "sankey" in o["suggest"]["flow"]
    assert o["keep"] == {"x": "ts", "y": ["volume"], "color": "sym"} and o["drop"]["y"] == ["ret"]  # earlier picks survive a type switch while valid
    assert o["cls"] == [["num", "cat"], ["num", "cat"], ["num"], ["num"], ["time"], ["time"], ["cat"], ["cat"], ["cat"], []]
    assert o["opt"] == [None, True, False, 12, 2.5, [60, 80, 100], "abc", "1,x"]
    assert o["item"][0] == {"kind": "echarts", "title": "T", "option": {"title": {"text": "T"}, "series": []}, "opts": {"sampled": [9, 3]}}
    assert o["item"][1]["kind"] == "plot" and o["item"][1]["title"] == "P" and o["item"][1]["opts"]["height"] == 300


def test_dialog_static_rules():
    css = (ROOT / "frontend" / "app.css").read_text("utf-8")
    block = css[css.index("/* chart dialog"):]
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b|rgb\(|hsl\(", block) and "var(--accent)" in block  # tokens only
    assert "innerHTML" not in JS and "eval(" not in JS and "http" not in JS and not re.search(r"\bimport\b.*from", JS)  # no markup injection, no CDN, nothing imported
    for needle in ("aria-label", "ariaLabel: 'Search chart types'", "role: 'listbox'", "role: 'option'", "showModal()", "ariaLive: 'polite'", "AbortController", "'Tab'", "opener"):
        assert needle.replace("aria-label", "ariaLabel") in JS
    res = (ROOT / "frontend" / "results.js").read_text("utf-8")
    assert "from '/static/chartdlg.js'" in res and "chartDialog(cdenv" in res and "Plot from table" in res and "Edit chart" in res and "Undo chart edit" in res
    assert "histogram', 'Histogram'" not in res  # the old 4-type panel is gone; the legacy REST form stays server side (test_chart_api)
    html = (ROOT / "frontend" / "index.html").read_text("utf-8")
    assert "chartdlg" not in html  # loaded by results.js, so the script load order is untouched
    app = (ROOT / "frontend" / "app.js").read_text("utf-8")
    assert "dialog[open]" in app  # global shortcuts are blocked by ANY modal, so Mod+Enter cannot run a script under the dialog
