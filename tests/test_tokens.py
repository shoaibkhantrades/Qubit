"""Viewer colour-token resolver (frontend/tokens.js). Runs the REAL JS through Node when it is installed (skipped otherwise: Qubit itself needs no Node);
the Python side always checks that every ready chart only uses whitelisted tokens and valid alpha forms."""
import json, re, shutil, subprocess
from pathlib import Path

import pytest

pl = pytest.importorskip("polars")
import qb.charts as ch  # noqa: E402
from qb.show import _json  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
NAMES = "gain loss accent amber violet dim text grid bg".split()
TOK = re.compile(r"@([a-z]+)(?:/(\d{1,3}))?")
walk = lambda o: [s for v in (o.values() if isinstance(o, dict) else o) for s in (walk(v) if isinstance(v, (dict, list, tuple)) else [v] if isinstance(v, str) else [])] if isinstance(o, (dict, list, tuple)) else []


def test_js_whitelist_matches_python():
    js = (ROOT / "frontend" / "tokens.js").read_text("utf-8")
    assert re.search(r"NAMES = \[(.*?)\]", js).group(1).replace("'", "").replace(" ", "").split(",") == NAMES
    for pal in ("ch", "chl"):  # every token maps to a CSS variable that exists in app.css
        css = (ROOT / "frontend" / "app.css").read_text("utf-8")
        for v in re.search(pal + r": \{(.*?)\}", js).group(1).split(","):
            assert f"--{v.split(':')[1].strip().strip(chr(39))}:" in css, v


@pytest.mark.parametrize("name", sorted(ch.CHARTS))
def test_every_chart_uses_only_whitelisted_tokens(name):
    df, kw = ch.CHARTS[name].sample()
    for s in walk(_json(ch.spec(name, df, **kw))):
        if s.startswith("@") and TOK.fullmatch(s):
            n, a = TOK.fullmatch(s).groups()
            assert n in NAMES and (a is None or 0 <= int(a) <= 100), (name, s)


JS = r"""
import { resolve, withAlpha, parseColor } from './tokens.mjs';
const rd = (n) => ({ gain: '#16C784', loss: '#FF4D5E', dim: '#8A97AD', accent: '#00C2FF' }[n] || '#123456'), warns = [];
const o = { data: [{ marker: { color: '@gain', colorscale: [[0, '@loss'], [1, '@gain']], line: { color: '@dim/30' } }, x: ['@gain', 'b'], y: Array.from({ length: 40 }, (_, i) => i), name: '@mention', text: '@loss' }],
  layout: { annotations: [{ text: '@accent', font: { color: '@accent/15' } }], shapes: [{ fillcolor: '@nope', line: { color: '@dim/100' } }], title: { text: '@loss' } } };
resolve(o, rd, (m) => warns.push(m));
console.log(JSON.stringify({ o, warns, a: withAlpha('#ff0000', 50), b: withAlpha('rgb(0,128,255)', 15), c: parseColor('#abc'), d: withAlpha('#ff000080', 50), e: withAlpha('#000', 250) }));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed (the resolver is tested only where Node exists; see manual checklist in docs)")
def test_js_resolver_real_behaviour(tmp_path):
    (tmp_path / "tokens.mjs").write_text((ROOT / "frontend" / "tokens.js").read_text("utf-8"), "utf-8")
    (tmp_path / "t.mjs").write_text(JS, "utf-8")
    r = subprocess.run(["node", "t.mjs"], cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    t, lay = d["o"]["data"][0], d["o"]["layout"]
    assert t["marker"]["color"] == "#16C784" and t["marker"]["colorscale"] == [[0, "#FF4D5E"], [1, "#16C784"]]
    assert t["marker"]["line"]["color"] == "rgba(138,151,173,0.3)" and lay["annotations"][0]["font"]["color"] == "rgba(0,194,255,0.15)"
    assert t["x"] == ["@gain", "b"] and t["name"] == "@mention" and t["text"] == "@loss" and lay["annotations"][0]["text"] == "@accent" and lay["title"]["text"] == "@loss"  # data/labels untouched
    assert lay["shapes"][0]["fillcolor"] == "#8A97AD" and len(d["warns"]) == 1 and "@nope" in d["warns"][0]  # unknown token: warning + @dim, no crash
    assert lay["shapes"][0]["line"]["color"] == "rgba(138,151,173,1)"
    assert d["a"] == "rgba(255,0,0,0.5)" and d["b"] == "rgba(0,128,255,0.15)" and d["c"][:3] == [170, 187, 204] and d["d"] == "rgba(255,0,0,0.251)" and d["e"] == "rgba(0,0,0,1)"
