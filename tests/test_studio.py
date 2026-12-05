"""Studio mode (P8a): opts.studio validation, qb.show / qb.chart passthrough, and static checks on the frontend wiring (no browser)."""
import importlib, json, re, shutil, subprocess
from pathlib import Path

import pytest

import qb

S = importlib.import_module("qb.show")  # `qb.show` the attribute is the function; the module is reached through importlib

FE = Path(__file__).resolve().parents[1] / "frontend"


def items(d):
    return [json.loads(x) for x in (Path(d) / "items.jsonl").read_text("utf-8").splitlines()]


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setenv("QB_RUN_DIR", str(tmp_path))
    return tmp_path


def test_studio_opts_whitelist_and_caps():
    assert S.studio_opts({"title": "T", "subtitle": None, "note": "n" * 999, "seq": 2}) == {"title": "T", "note": "n" * 300, "seq": 2}
    for bad in ({"colour": "red"}, {"seq": -1}, {"seq": True}, {"seq": "1"}, "title", ["x"]):
        with pytest.raises(ValueError):
            S.studio_opts(bad)


def test_show_passthrough_all_helpers(run):
    st = dict(title="Edge", subtitle="BTC 1h", note="n=10")
    qb.show("hello", id="a", studio=st)
    qb.metrics({"x": 1}, id="b", studio=st)
    qb.plot({"data": [{"x": [1, 2], "y": [1, 2]}], "layout": {}}, id="c", studio=dict(seq=1))
    qb.table([{"a": 1}], id="d", studio=st)
    qb.show("no preset", id="e", studio=None)
    got = {i["id"]: i.get("opts", {}).get("studio") for i in items(run)}
    assert got == {"a": st, "b": st, "c": {"seq": 1}, "d": st, "e": None}


def test_chart_passthrough_and_rejects_bad_keys(run):
    data = {"x": list(range(5)), "y": [1.0, 2.0, 3.0, 2.0, 1.0]}
    qb.chart("line", data, x="x", y="y", id="ch", studio=dict(title="Equity"))
    assert items(run)[-1]["opts"]["studio"] == {"title": "Equity"}
    with pytest.raises(ValueError):
        qb.chart("line", data, x="x", y="y", studio=dict(bogus=1))


def test_frontend_wiring():
    js, res, app = (FE / "studio.js").read_text("utf-8"), (FE / "results.js").read_text("utf-8"), (FE / "app.js").read_text("utf-8")
    assert "qubit.studio" in js and "showModal" in js and "textContent" in js
    assert not re.search(r"innerHTML|#[0-9a-fA-F]{6}\b", js), "Studio must not use innerHTML or hard-coded colours"
    assert "openStudio" in res and "'Studio'" in res and "studioBtn" in app and "KeyS" in app
    assert 'id="studio"' in (FE / "index.html").read_text("utf-8")


JS = r"""
import { _look } from './studio.mjs';
const { fxBase, figFx, optFx, G } = _look, tok = { 'ch-bg': '#131B2E', 'chl-bg': '#FFFFFF', 'ch-text': '#8A97AD', 'ch-fg': '#E8EDF5', head: 'Space Grotesk' };
const mk = (o = {}) => Object.create(fxBase, { C: { value: (n) => tok[n] || '#000000' }, title: { value: 'Edge' }, sub: { value: 'BTC 1h' }, note: { value: 'n=10' }, ...o });
const fig = () => ({ data: [], layout: { title: { text: 'old' }, template: { layout: { font: { size: 12 } } }, margin: {} } });
const out = {}, live = mk(), baked = Object.create(live, { bake: { value: true } });
out.live = figFx.call(live, fig(), 1280).layout; out.baked = figFx.call(baked, fig(), 1920).layout; out.bakedClear = (G.bg = 'clear', figFx.call(baked, fig(), 1280).layout.paper_bgcolor); G.bg = 'light';
out.light = [live.p, live.bgc()]; G.bg = 'slate'; G.pos = 'tl'; out.tl = figFx.call(baked, fig(), 1280).layout.annotations.map((a) => [a.text, a.xanchor, a.y]);
G.pos = 'br'; out.eliveHas = optFx.call(live, { title: { text: 'old' }, series: [], xAxis: {} }); out.ebaked = optFx.call(baked, { series: [], xAxis: {} });
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
def test_js_look_live_vs_baked(tmp_path):
    (tmp_path / "studio.mjs").write_text((FE / "studio.js").read_text("utf-8"), "utf-8")
    (tmp_path / "t.mjs").write_text(JS, "utf-8")
    r = subprocess.run(["node", "t.mjs"], cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    g = json.loads(r.stdout)
    assert "title" not in g["live"] and g["live"]["annotations"] == [] and g["live"]["font"]["size"] == 13 and g["live"]["margin"]["l"] == 56  # on screen: DOM text, 1x layout
    b = g["baked"]  # export at 1920 px = 1.5x: title, subtitle, watermark (bottom right) and note (bottom left) live in the layout, so SVG keeps them
    assert b["title"]["text"] == "Edge" and b["title"]["subtitle"]["text"] == "BTC 1h" and b["margin"]["l"] == 84 and b["font"]["size"] == 20
    assert {(a["text"], a["xanchor"]) for a in b["annotations"]} == {("Qubit", "right"), ("n=10", "left")}
    assert g["bakedClear"] == "rgba(0,0,0,0)" and g["light"] == ["chl", "#FFFFFF"]
    assert [a[0] for a in g["tl"]] == ["Qubit", "n=10"] and g["tl"][0][2] == 1 and g["tl"][1][2] == 0  # top-left watermark above the plot, note at the bottom
    assert "title" not in g["eliveHas"] and "graphic" not in g["eliveHas"] and g["eliveHas"]["backgroundColor"] == "#131B2E"
    e = g["ebaked"]
    assert e["title"]["text"] == "Edge" and e["title"]["subtext"] == "BTC 1h" and {x["style"]["text"] for x in e["graphic"]} == {"Qubit", "n=10"} and e["grid"]["containLabel"] is True
