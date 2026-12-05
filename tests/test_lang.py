"""Phase 7a: editor language tools. Pure mapping tests always run; real Ruff / Jedi / HTTP tests skip when the package is missing."""
import ast, re, subprocess, sys, time
from pathlib import Path

import pytest

from qubit import ROOT, lang

try:
    ok = subprocess.run([sys.executable, "-m", "ruff", "--version"], capture_output=True, timeout=30).returncode == 0
except Exception:
    ok = False
needs_ruff = pytest.mark.skipif(not ok, reason="ruff not installed")
try:
    import jedi  # noqa: F401
    HAVE_JEDI = True
except ImportError:
    HAVE_JEDI = False
needs_jedi = pytest.mark.skipif(not HAVE_JEDI, reason="jedi not installed")


def apply(code, edits):  # (1-based line, column) edits -> text, independent of how ruff splits a fix
    starts = [0]
    for ln in code.splitlines(True):
        starts.append(starts[-1] + len(ln))
    off = lambda line, col: starts[line - 1] + col - 1
    for e in sorted(edits, key=lambda e: (e["line"], e["col"]), reverse=True):
        code = code[:off(e["line"], e["col"])] + e["text"] + code[off(e["end_line"], e["end_col"]):]
    return code


def codes(code, ws=None):
    return {d["code"]: d for d in lang.lint(code, str((ws or ROOT / "workspace") / "t.py"))["diagnostics"]}


# ---- pure: ruff JSON -> our diagnostics (positions stay 1-based, end exclusive = Monaco) ----
def test_diag_mapping():
    raw = {"code": "F401", "message": "`os` imported but unused", "location": {"row": 1, "column": 8}, "end_location": {"row": 1, "column": 10}, "url": "u",
           "fix": {"applicability": "safe", "message": "Remove unused import: `os`", "edits": [{"content": "", "location": {"row": 1, "column": 1}, "end_location": {"row": 2, "column": 1}}]}}
    d = lang._diag(raw)
    assert (d["line"], d["col"], d["end_line"], d["end_col"]) == (1, 8, 1, 10)
    assert d["sev"] == "warning" and d["unused"] and d["fix"]["safe"] and d["fix"]["edits"][0] == {"line": 1, "col": 1, "end_line": 2, "end_col": 1, "text": ""}
    assert lang._diag({**raw, "code": "F821", "fix": None})["sev"] == "error"
    assert lang._diag({**raw, "code": "invalid-syntax", "fix": None})["sev"] == "error"  # ruff 0.14 names parse errors like this
    assert lang._diag({**raw, "code": None, "fix": None})["code"] == "E999" and lang._diag({**raw, "code": None, "fix": None})["sev"] == "error"
    assert lang._diag({**raw, "code": "W605", "fix": None})["sev"] == "info" and lang._diag({**raw, "code": "B006", "fix": None})["sev"] == "warning"
    assert lang._diag({**raw, "fix": {**raw["fix"], "applicability": "unsafe"}})["fix"]["safe"] is False


def test_jedi_position_is_zero_based_column(tmp_path, monkeypatch):
    seen = {}

    class S:
        def complete(self, line, col): seen["c"] = (line, col); return []
        def help(self, line, col): seen["h"] = (line, col); return []
        def get_signatures(self, line, col): seen["s"] = (line, col); return []
        def goto(self, line, col, **k): seen["g"] = (line, col); return []
    monkeypatch.setattr(lang, "_script", lambda *a: S())
    for kind in ("complete", "hover", "signature", "definition"):
        lang.run(kind, tmp_path, "abc\n", None, 2, 5)
    assert set(seen.values()) == {(2, 4)}  # Monaco col 5 (1-based) -> Jedi col 4
    with pytest.raises(lang.LangError) as e:
        lang.run("hover", tmp_path, "x", None, 0, 1)
    assert e.value.status == 400


def test_stale_request_is_dropped(tmp_path, monkeypatch):
    monkeypatch.setattr(lang, "_jedi_call", lambda *a: {"ok": 1})
    orig = lang._submit
    monkeypatch.setattr(lang, "_submit", lambda fn, timeout=None: (lang._LATEST.__setitem__(("hover", "None"), 10**9), orig(fn))[1])  # a newer request arrives while this one waits
    assert lang.run("hover", tmp_path, "x", None, 1, 1) == {"stale": True}


def test_timeouts_and_limits(tmp_path, monkeypatch):
    def slow(*a, **k): raise subprocess.TimeoutExpired("ruff", 1)
    monkeypatch.setattr(lang.subprocess, "run", slow)
    with pytest.raises(lang.LangError) as e:
        lang.lint("x = 1\n", "a.py")
    assert e.value.status == 504
    monkeypatch.setattr(lang, "JEDI_TIMEOUT", 0.2)
    monkeypatch.setattr(lang, "_jedi_call", lambda *a: time.sleep(1))
    with pytest.raises(lang.LangError) as e:
        lang.run("hover", tmp_path, "x", None, 1, 1)
    assert e.value.status == 504
    with pytest.raises(lang.LangError) as e:
        lang.run("lint", tmp_path, "x" * (lang.MAX_CODE + 1), None)
    assert e.value.status == 413


# ---- qb lazy exports: the TYPE_CHECKING block (what Jedi reads) must mirror the lazy table (what runtime serves) ----
def _qb_tree():
    src = (ROOT / "qb" / "__init__.py").read_text("utf-8")
    t = ast.parse(src)
    lazy = next(n for n in t.body if isinstance(n, ast.Assign) and n.targets[0].id == "_RESEARCH")
    keys = {k.value for k in lazy.value.keys} | {"load", "pull", "update", "sql", "data"}  # the data names come from __getattr__'s first branch
    tc = next(n for n in t.body if isinstance(n, ast.If) and getattr(n.test, "id", "") == "TYPE_CHECKING")
    return keys, tc


def _defined(modfile: Path):
    names = set()
    for n in ast.parse(modfile.read_text("utf-8")).body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            names.add(n.name)
        elif isinstance(n, ast.Assign):
            names |= {t.id for t in n.targets if isinstance(t, ast.Name)}
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            names |= {(a.asname or a.name).split(".")[0] for a in n.names}
    return names


def test_qb_type_checking_block_matches_lazy_table():
    keys, tc = _qb_tree()
    bound = {(a.asname or a.name) for n in tc.body for a in n.names}
    assert bound == keys, (keys - bound, bound - keys)
    for n in tc.body:  # every imported name really exists in its module
        for a in n.names:
            if n.module is None:
                assert (ROOT / "qb" / f"{a.name}.py").is_file() or (ROOT / "qb" / a.name / "__init__.py").is_file(), a.name
            else:
                f = ROOT / "qb" / n.module / "__init__.py"  # a package wins over a same-named module (qb/charts/ shadows the stale qb/charts.py)
                f = f if f.is_file() else ROOT / "qb" / f"{n.module}.py"
                assert a.name in _defined(f), (n.module, a.name)


def test_public_qb_functions_have_docstrings():  # hover / signature help show these
    only = {"show": {"show", "table", "plot", "metrics", "text", "html", "image", "echarts", "progress", "clear"}}
    for mod in ("show", "nb", "ta", "stats", "jit"):
        t = ast.parse((ROOT / "qb" / f"{mod}.py").read_text("utf-8"))
        bad = [n.name for n in t.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_") and n.name in only.get(mod, {n.name}) and not ast.get_docstring(n)]
        assert not bad, (mod, bad)


# ---- static checks of the frontend contract ----
def test_frontend_is_token_only_and_safe():
    js = (ROOT / "frontend" / "lang.js").read_text("utf-8")
    assert "innerHTML" not in js and not re.search(r"#[0-9a-fA-F]{3,8}\b", js.replace("# %%", "")), "no innerHTML, no ad hoc colours in lang.js"
    assert "supportHtml: false" in js and "isTrusted: false" in js
    assert "/static/lang.js" in (ROOT / "frontend" / "app.js").read_text("utf-8")
    idx = (ROOT / "frontend" / "index.html").read_text("utf-8")
    assert idx.index("xterm.js") < idx.index("plotly.min.js") < idx.index("loader.js") and 'id="p-problems"' in idx and 'id="st-lt"' in idx


# ---- real Ruff ----
@needs_ruff
def test_lint_known_bad_code():
    code = "import os\nprint(undefined_name)\n"
    c = codes(code)
    assert (c["F401"]["line"], c["F401"]["col"], c["F401"]["end_col"]) == (1, 8, 10) and c["F401"]["unused"] and c["F401"]["sev"] == "warning"
    assert (c["F821"]["line"], c["F821"]["col"], c["F821"]["end_col"]) == (2, 7, 21) and c["F821"]["sev"] == "error"
    fix = c["F401"]["fix"]
    assert fix["safe"] and apply(code, fix["edits"]) == "print(undefined_name)\n"


@needs_ruff
def test_lint_syntax_error_and_rule_set():
    d = lang.lint("def f(:\n    pass\n", str(ROOT / "workspace" / "t.py"))["diagnostics"]
    assert d and d[0]["sev"] == "error" and d[0]["line"] == 1
    c = codes("from qb import *\nload('x')\nl = 1\ndef f(x=[]):\n    return x\n")
    assert not ({"F403", "F405", "E741"} & set(c)) and c["B006"]["sev"] == "warning"  # star import + o/h/l/c names are fine, bugbear is on
    assert "E501" not in codes("x = '" + "a" * 130 + "'\n")


@needs_ruff
def test_unicode_columns():
    c = codes("print('é€', nope)\n")  # columns count characters, not UTF-8 bytes (bytes would give 16)
    assert c["F821"]["col"] == 13


@needs_ruff
def test_format_idempotent_and_syntax_error():
    a = lang.format_code("x=[1,2,  3]\ndef f( a ):\n  return a\n", "a.py")["code"]
    assert a == "x = [1, 2, 3]\n\n\ndef f(a):\n    return a\n" and lang.format_code(a, "a.py")["code"] == a
    with pytest.raises(lang.LangError) as e:
        lang.format_code("def (:\n", "a.py")
    assert e.value.status == 422


# ---- real Jedi (project = tmp workspace + repo root) ----
def names(r): return {i["label"] for i in r["items"]}


@needs_jedi
def test_complete_stdlib_and_columns(tmp_path):
    assert "loads" in names(lang.run("complete", tmp_path, "import json\njson.lo", None, 2, 8))
    r = lang.run("complete", tmp_path, "import json\njson.", None, 2, 6)  # right after the dot
    assert {"loads", "dumps"} <= names(r)


@needs_jedi
def test_complete_hover_signature_qb(tmp_path):
    assert "load" in names(lang.run("complete", tmp_path, "import qb\nqb.lo", tmp_path / "m.py", 2, 6))  # lazy export visible through TYPE_CHECKING
    h = lang.run("hover", tmp_path, "import qb\nqb.show", tmp_path / "m.py", 2, 5)
    assert h["head"].startswith("show(") and "Output panel" in h["doc"]
    s = lang.run("signature", tmp_path, "import qb\nqb.load(", tmp_path / "m.py", 2, 9)
    assert s["signatures"][0]["label"].startswith("load(") and "symbol" in s["signatures"][0]["params"][0]
    s = lang.run("signature", tmp_path, "import qb\nqb.load('BTCUSDT', ", tmp_path / "m.py", 2, 20)
    assert s["active"] == 1


@needs_jedi
def test_polars_and_workspace_function(tmp_path):
    pytest.importorskip("polars")
    assert "with_columns" in names(lang.run("complete", tmp_path, "import polars as pl\ndf = pl.DataFrame({'a': [1]})\ndf.wit", tmp_path / "m.py", 3, 7))
    (tmp_path / "helper.py").write_text('def my_helper(a, b=1):\n    """Add things."""\n    return a + b\n', encoding="utf-8")
    code = "from helper import my_helper\nmy_helper(1, "
    assert "my_helper" in names(lang.run("complete", tmp_path, "from helper import my_", tmp_path / "m.py", 1, 23))
    s = lang.run("signature", tmp_path, code, tmp_path / "m.py", 2, 14)
    assert s["signatures"][0]["label"] == "my_helper(a, b=1)" and s["active"] == 1 and "Add things" in s["signatures"][0]["doc"]
    d = lang.run("definition", tmp_path, "from helper import my_helper\nmy_helper", tmp_path / "m.py", 2, 3)["locations"][0]
    assert (d["scope"], d["path"], d["line"]) == ("workspace", "helper.py", 1) and "def my_helper" in d["source"]


@needs_jedi
def test_definition_only_workspace_and_qb(tmp_path):
    assert lang.run("definition", tmp_path, "import json\njson.loads", tmp_path / "m.py", 2, 7)["locations"] == []  # stdlib is never exposed
    d = lang.run("definition", tmp_path, "import qb\nqb.show", tmp_path / "m.py", 2, 5)["locations"][0]
    assert (d["scope"], d["path"]) == ("qb", "qb/show.py")


# ---- HTTP: token, Origin, size cap, path guard ----
PORT, TOKEN = 8766, "lang-token"


@pytest.fixture()
def client(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from qubit.server import create_app
    ws, fe = tmp_path / "ws", tmp_path / "fe"
    ws.mkdir(), fe.mkdir()
    (fe / "index.html").write_text("x", encoding="utf-8")
    return TestClient(create_app(ws, TOKEN, PORT, vendor=tmp_path / "vendor", frontend=fe), base_url=f"http://127.0.0.1:{PORT}")


H = {"X-Qubit-Token": TOKEN}


def test_lang_endpoint_guards(client):
    body = {"code": "x = 1\n", "path": "a.py"}
    assert client.post("/api/lang/lint", json=body).status_code == 401
    assert client.post("/api/lang/lint", json=body, headers={"X-Qubit-Token": "no"}).status_code == 401
    assert client.post("/api/lang/lint", json=body, headers={**H, "Origin": "http://evil.example"}).status_code == 403
    assert client.post("/api/lang/nope", json=body, headers=H).status_code == 404
    assert client.post("/api/lang/lint", json={"code": "x" * (lang.MAX_CODE + 1)}, headers=H).status_code == 413
    for kind in ("lint", "format", "definition"):  # path guard: outside the workspace, drive letters, symlink-style tricks
        for bad in ("../evil.py", "a/../../evil.py", "C:/Windows/x.py"):
            assert client.post(f"/api/lang/{kind}", json={**body, "path": bad}, headers=H).status_code == 400, (kind, bad)


@needs_ruff
def test_lang_endpoint_lint_and_format(client):
    r = client.post("/api/lang/lint", json={"code": "import os\nprint(nope)\n", "path": "a.py"}, headers=H)
    assert r.status_code == 200 and {"F401", "F821"} <= {d["code"] for d in r.json()["diagnostics"]}
    assert client.post("/api/lang/format", json={"code": "x=[1,2]\n"}, headers=H).json() == {"code": "x = [1, 2]\n"}
    assert client.post("/api/lang/format", json={"code": "def (:\n"}, headers=H).status_code == 422
