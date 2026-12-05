"""Editor language tools: Ruff diagnostics/format (subprocess) + Jedi completion/hover/signature/definition. Pure functions, no FastAPI (server.py wires them)."""
import json, os, queue, re, subprocess, sys, threading
from concurrent.futures import Future, TimeoutError as FutTimeout
from pathlib import Path

from . import ROOT

MAX_CODE, TIMEOUT, JEDI_TIMEOUT = 1_000_000, 10, 8  # chars, seconds
KINDS = {"lint", "format", "complete", "hover", "signature", "definition"}
CONFIG = ROOT / "pyproject.toml"  # [tool.ruff]: rule set + line-length 120
ERR = ("E9", "F5", "F7", "F82")  # syntax / undefined names / bad format strings = error; other F + B = warning; W6/E7 = info
UNUSED = ("F401", "F841", "F842")  # drawn faded by the editor
_RUFF = threading.BoundedSemaphore(4)
_LATEST, _LK = {}, threading.Lock()


class LangError(Exception):
    def __init__(self, status: int, msg: str):
        super().__init__(msg)
        self.status = status


def _flags() -> dict:  # no console window flash on Windows
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


def _ruff(args: list, code: str, name: str) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", "ruff", *args, *(["--config", str(CONFIG)] if CONFIG.is_file() else []), "--stdin-filename", name, "-"]
    try:
        with _RUFF:
            return subprocess.run(cmd, input=code.encode("utf-8"), capture_output=True, timeout=TIMEOUT, cwd=ROOT,
                                  env={**os.environ, "PYTHONUTF8": "1", "NO_COLOR": "1"}, **_flags())
    except subprocess.TimeoutExpired:
        raise LangError(504, "ruff timed out")
    except OSError as e:
        raise LangError(503, f"cannot start ruff: {e}")


def _diag(d: dict) -> dict:
    code, a, b, fix = d.get("code"), d["location"], d["end_location"], d.get("fix")
    syntax = code is None or not re.fullmatch(r"[A-Z]+[0-9]+", code)  # ruff reports parse errors without a rule code ("invalid-syntax" in 0.14, null before)
    return {"code": code or "E999", "message": d["message"], "line": a["row"], "col": a["column"], "end_line": b["row"], "end_col": b["column"],  # 1-based, end exclusive (= Monaco)
            "sev": "error" if syntax or code.startswith(ERR) else "info" if code.startswith(("W", "E")) else "warning", "unused": code in UNUSED, "url": d.get("url"),
            "fix": fix and {"safe": fix.get("applicability") == "safe", "message": fix.get("message") or "Apply fix",
                            "edits": [{"line": e["location"]["row"], "col": e["location"]["column"], "end_line": e["end_location"]["row"], "end_col": e["end_location"]["column"], "text": e["content"]} for e in fix["edits"]]}}


def lint(code: str, name: str) -> dict:
    p = _ruff(["check", "--output-format=json", "--exit-zero", "--no-cache"], code, name)
    if p.returncode:  # --exit-zero: anything else is ruff failing (bad config, crash)
        raise LangError(500, (p.stderr.decode("utf-8", "replace").strip().splitlines() or ["ruff failed"])[-1][:300])
    try:
        return {"diagnostics": [_diag(d) for d in json.loads(p.stdout.decode("utf-8") or "[]")]}
    except (ValueError, KeyError):
        raise LangError(500, "unexpected ruff output")


def format_code(code: str, name: str) -> dict:
    p = _ruff(["format"], code, name)
    if p.returncode:  # syntax error etc.: leave the text alone
        raise LangError(422, (p.stderr.decode("utf-8", "replace").strip().splitlines() or ["cannot format"])[0][:300])
    return {"code": p.stdout.decode("utf-8")}


# ---- Jedi: ONE worker thread (jedi caches are not thread-safe); queued work is cancelled on timeout, a newer request per (kind, file) makes older ones stale ----
_Q, _PR = queue.Queue(), {}


def _work():
    while True:
        fn, fut = _Q.get()
        if fut.set_running_or_notify_cancel():
            try:
                fut.set_result(fn())
            except BaseException as e:  # delivered to the waiting request
                fut.set_exception(e)


threading.Thread(target=_work, daemon=True, name="qubit-jedi").start()


def _submit(fn, timeout=None):
    fut = Future()
    _Q.put((fn, fut))
    try:
        return fut.result(timeout or JEDI_TIMEOUT)
    except FutTimeout:
        fut.cancel()
        raise LangError(504, "language tools timed out")


def _jedi():
    try:
        import jedi
        return jedi
    except ImportError:
        raise LangError(503, "jedi is not installed")


def _script(workspace: Path, code: str, path: Path | None):
    jedi = _jedi()
    if workspace not in _PR:  # project = workspace + repo root (so `import qb` resolves), environment = the venv this server runs in
        _PR[workspace] = jedi.Project(str(workspace), added_sys_path=[str(ROOT)], environment_path=sys.prefix if sys.prefix != sys.base_prefix else None)
    return jedi.Script(code, path=str(path) if path else None, project=_PR[workspace])


def preload(workspace: Path) -> None:
    """Warm Jedi's caches for the libraries research code uses (background, at server start)."""
    def go():  # one small job per module, so a user request that arrives meanwhile is served between them
        for mod in ("qb", "numpy", "polars"):
            try:
                _submit(lambda mod=mod: (_script(workspace, "", None), _jedi().preload_module(mod)), 120)
            except Exception:  # jedi missing / timeout: the editor just warms up lazily
                return
    threading.Thread(target=go, daemon=True).start()


def _where(workspace: Path, p) -> tuple | None:  # only workspace and the qb package are ever exposed; anything else (stdlib, site-packages, other drives) is dropped
    if not p or Path(p).suffix != ".py":
        return None
    r = Path(p).resolve()
    for base, label, prefix in ((workspace, "workspace", ""), (ROOT / "qb", "qb", "qb/")):
        base = base.resolve()
        if base in r.parents:
            return label, prefix + r.relative_to(base).as_posix()
    return None


def _jedi_call(kind: str, workspace: Path, code: str, path: Path | None, line: int, col: int, resolve: str) -> dict:
    s, c = _script(workspace, code, path), col - 1  # Monaco columns are 1-based, Jedi's 0-based
    if kind == "complete":
        cs = s.complete(line, c)
        if resolve:  # lazy documentation for the highlighted item
            return {"doc": next(((x.docstring(raw=True) or "")[:4000] for x in cs if x.name == resolve), "")}
        return {"items": [{"label": x.name, "kind": x.type, "detail": (x.description or "")[:100], **({"insert": x.name_with_symbols} if x.type == "param" else {})} for x in cs[:200]]}
    if kind == "hover":
        for n in s.help(line, c):
            sg = n.get_signatures()
            return {"head": sg[0].to_string() if sg else n.description, "doc": (n.docstring(raw=True) or "").strip()[:4000], "kind": n.type, "name": n.full_name or n.name}
        return {}
    if kind == "signature":
        sg = s.get_signatures(line, c)
        return {"signatures": [{"label": g.to_string(), "doc": (g.docstring(raw=True) or "")[:2000], "params": [p.to_string() for p in g.params]} for g in sg],
                "active": next((g.index for g in sg if g.index is not None), 0)}
    out = []
    for n in s.goto(line, c, follow_imports=True):
        w = _where(workspace, n.module_path)
        if w and n.line:
            f = Path(n.module_path)
            if f.stat().st_size <= MAX_CODE:
                out.append({"scope": w[0], "path": w[1], "line": n.line, "col": n.column + 1, "name": n.name, "source": f.read_text("utf-8", "replace")})
    return {"locations": out[:5]}


def run(kind: str, workspace: Path, code: str, path: Path | None, line: int = 1, col: int = 1, resolve: str = "") -> dict:
    if kind not in KINDS:
        raise LangError(404, "unknown language action")
    if not isinstance(code, str) or len(code) > MAX_CODE:
        raise LangError(413, "code is larger than 1 MB")
    name = str(path) if path else str(workspace / "untitled.py")
    if kind == "lint":
        return lint(code, name)
    if kind == "format":
        return format_code(code, name)
    if line < 1 or col < 1:
        raise LangError(400, "line and col are 1-based")
    key = (kind, str(path))
    with _LK:
        _LATEST[key] = gen = _LATEST.get(key, 0) + 1

    def job():
        if _LATEST.get(key) != gen:  # a newer request for the same file superseded this one while it waited
            return {"stale": True}
        try:
            return _jedi_call(kind, workspace, code, path, line, col, resolve)
        except (ValueError, IndexError) as e:  # position outside the text
            raise LangError(400, str(e))
    return _submit(job)
