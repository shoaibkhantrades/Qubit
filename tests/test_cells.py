"""Session cells (Phase 7b frontend): cell splitting + run queue with real Node when present, static wiring/security rules always."""
import json, re, shutil, subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FE = ROOT / "frontend"

JS = r"""
import { splitCells, cellCode, isEmpty, initCells } from './cells.js';
const t = '# %%\nx = 1\n# %% second\ny = 2\n\n# %%\n# only a comment\n';
const head = 'import os\n# %% a\nz = 1';
const out = { a: splitCells(t), b: splitCells(head), c: splitCells('print(1)\nprint(2)'), d: cellCode(t, splitCells(t)[1]), e: [isEmpty('# %%\n# hi\n\n'), isEmpty('x = 1')] };
// run queue with stubs: Run All sends one cell at a time, skips comment-only cells, stops at the first error
class Range { constructor(a, b, c, d) { Object.assign(this, { a, b, c, d }); } }
const sent = [], keys = new Map(), states = [];
const model = { getValue: () => t.replace('# only a comment', 'z = 3'), getLanguageId: () => 'python', isDisposed: () => false, uri: { toString: () => 'file:///a.py' }, getLineContent: (n) => t.split('\n')[n - 1], getDecorationRange: () => null, deltaDecorations: (o, n) => n.map((_, i) => 'd' + i) };
const chip = { hidden: true, dataset: {}, textContent: '' };
const editor = { addCommand: (k, f) => { keys.set(k, f); return 'cmd' + keys.size; }, addAction() {}, getModel: () => model, getPosition: () => ({ lineNumber: 1 }), getSelection: () => null, setPosition() {}, revealLineInCenterIfOutsideViewport() {} };
const M = { Range, Uri: { parse: (s) => s }, editor: { getModel: () => model }, languages: { registerCodeLensProvider() {} }, KeyMod: { Shift: 1024, CtrlCmd: 2048 }, KeyCode: { Enter: 3 } };
const c = initCells({ monaco: M, editor, $: () => chip, menu() {}, toast() {}, send: (m) => (sent.push(m), true), pathOf: () => 'a.py', onState: (s) => states.push(s) });
keys.get(2048 | 1024 | 3)(); // Mod+Shift+Enter
const first = sent.length;
c.handle({ type: 'session', state: 'busy', run: 5, vars: 0, cell: 'c1' });
const busy1 = c.busy();
c.handle({ type: 'cell', id: 'c1', state: 'running' }); c.handle({ type: 'cell', id: 'c1', state: 'ok', seconds: 0.1, vars: 1 });
const afterOk = sent.length;
c.handle({ type: 'cell', id: 'c2', state: 'running' }); c.handle({ type: 'cell', id: 'c2', state: 'error', seconds: 0.1 });
out.q = { first, afterOk, total: sent.length, ids: sent.map((m) => m.id), line0: sent.map((m) => m.line0), busy1, chip: chip.textContent, shown: !chip.hidden, states };
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed (cells.js is checked by the static tests below)")
def test_split_and_run_queue_in_node(tmp_path):
    (tmp_path / "cells.js").write_text((FE / "cells.js").read_text("utf-8"), "utf-8")
    (tmp_path / "t.mjs").write_text(JS, "utf-8")
    r = subprocess.run(["node", "t.mjs"], cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert [(c["start"], c["end"]) for c in d["a"]] == [(1, 2), (3, 5), (6, 8)] and d["a"][1]["title"] == "second"
    assert d["b"][0] == {"start": 1, "end": 1, "title": ""} and d["b"][1] == {"start": 2, "end": 3, "title": "a"}  # code before the first marker is its own cell
    assert d["c"] == [{"start": 1, "end": 2, "title": ""}]  # no marker = the whole file is one cell
    assert d["e"] == [True, False] and d["d"].startswith("# %% second")
    q = d["q"]
    assert q["first"] == 1 and q["ids"][0] == "c1" and q["line0"][0] == 0  # one cell at a time; padding = first line - 1
    assert q["afterOk"] == 2 and q["line0"][1] == 2  # cell 1 finished OK -> cell 2 (starts at line 3) is sent
    assert q["total"] == 2  # cell 2 failed -> cell 3 is dropped
    assert q["busy1"] is True and q["shown"] is True and q["chip"].startswith("Session busy")


def test_static_rules():
    js, app, css, html = ((FE / n).read_text("utf-8") for n in ("cells.js", "app.js", "app.css", "index.html"))
    assert "innerHTML" not in js and "eval(" not in js and "http" not in js and not re.search(r"#[0-9a-fA-F]{3,8}\b|rgb\(", js)  # no markup injection, no colours
    block = css[css.index("/* Phase 7b"):]
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b|rgb\(|hsl\(", block) and all(f"var(--{t})" in block for t in ("accent", "gain", "loss"))
    assert "from '/static/cells.js'" in app and "initCells(" in app and "cells?.handle(m)" in app and "cells?.busy() ? cells.interrupt()" in app
    assert "mod && !e.shiftKey && e.key === 'Enter' ? runCurrent" in app  # Mod+Shift+Enter belongs to Run All Cells
    assert "m.run === viewRun" in app and "(m.type === 'result' || m.type === 'clear') && m.run" in app  # session items never leak into another run's view or the pop-out
    assert 'id="st-sess"' in html and "Run all cells" in html and "Run cell (# %%)" in html and "cells.js" not in html  # loaded by app.js, script order untouched
    for needle in ("registerCodeLensProvider", "!suggestWidgetVisible", "qubit.restartSession", "qubit.interruptSession", "isWholeLine"):
        assert needle in js
