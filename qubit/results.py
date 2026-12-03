"""Results (server side): per-run folders, items.jsonl tail, table paging over Parquet (polars, lazy import)."""
import asyncio, json, os, re, shutil
from datetime import datetime
from pathlib import Path

KEEP = 30
MAX_LIMIT = 2000
RUN_ID = re.compile(r"[0-9]{1,9}")
DATA_FILE = re.compile(r"[0-9]{1,9}\.(parquet|json|html|png|jpg|gif|webp|svg)")
OPS = {"contains", "=", "!=", ">", ">=", "<", "<=", "between", "isnull"}
MIME = {"json": "application/json", "html": "text/plain; charset=utf-8", "png": "image/png", "jpg": "image/jpeg",
        "gif": "image/gif", "webp": "image/webp", "svg": "image/svg+xml", "parquet": "application/octet-stream"}


class ResultError(ValueError):
    """Bad client input (run id, item, filter): the server maps it to HTTP 400/404."""


def atomic_json(p: Path, obj) -> None:
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj), "utf-8")
    os.replace(tmp, p)


def parse_lines(buf: bytes):
    """Split buf into (complete decoded items, remainder). A line without a trailing newline is still being written."""
    *lines, rest = buf.split(b"\n")
    items = []
    for ln in lines:
        try:
            it = json.loads(ln.decode("utf-8"))
            if isinstance(it, dict):
                items.append(it)
        except ValueError:
            pass  # corrupt line: skip, never crash the run
    return items, rest


class Tail:
    """Incremental reader of items.jsonl. Opens/closes per poll (default Windows share mode lets the child append meanwhile)."""

    def __init__(self, run_dir: Path):
        self.path, self.pos, self.rest = Path(run_dir) / "items.jsonl", 0, b""

    def read_new(self) -> list:
        try:
            with open(self.path, "rb") as f:
                f.seek(self.pos)
                chunk = f.read()
        except OSError:
            return []
        self.pos += len(chunk)
        items, self.rest = parse_lines(self.rest + chunk)
        return items


class RunStore:
    def __init__(self, root: Path, keep: int = KEEP):
        self.root, self.keep = Path(root), keep
        self.root.mkdir(parents=True, exist_ok=True)

    def ids(self) -> list:
        return sorted((int(d.name) for d in self.root.iterdir() if d.is_dir() and RUN_ID.fullmatch(d.name)), reverse=True)

    def new(self, script: str) -> tuple:
        rid = str((self.ids() or [0])[0] + 1)
        d = self.root / rid
        (d / "data").mkdir(parents=True)
        (d / "items.jsonl").touch()
        atomic_json(d / "meta.json", {"id": rid, "path": script, "started": datetime.now().isoformat(timespec="seconds"),
                                       "seconds": None, "code": None, "stopped": False})
        return rid, d

    def finish(self, rid: str, seconds: float, code, stopped: bool) -> None:
        d = self.dir(rid)
        meta = self.meta(rid) or {"id": rid}
        atomic_json(d / "meta.json", {**meta, "seconds": seconds, "code": code, "stopped": stopped})
        for old in self.ids()[self.keep:]:
            shutil.rmtree(self.root / str(old), ignore_errors=True)

    def delete(self, rid: str) -> None:
        shutil.rmtree(self.dir(rid), ignore_errors=True)

    def clear(self, keep: str | None = None) -> int:
        gone = [i for i in self.ids() if str(i) != keep]
        for i in gone:
            shutil.rmtree(self.root / str(i), ignore_errors=True)
        return len(gone)

    def dir(self, rid: str) -> Path:
        if not isinstance(rid, str) or not RUN_ID.fullmatch(rid):
            raise ResultError("invalid run id")
        d = self.root / str(int(rid))
        if not d.is_dir():
            raise ResultError("run not found")
        return d

    def meta(self, rid: str):
        try:
            return json.loads((self.dir(rid) / "meta.json").read_text("utf-8"))
        except (OSError, ValueError, ResultError):
            return None

    def runs(self) -> list:
        return [m for m in (self.meta(str(i)) for i in self.ids()) if m]

    def items(self, rid: str) -> list:
        try:
            data = (self.dir(rid) / "items.jsonl").read_bytes()
        except OSError:
            return []
        return parse_lines(data)[0]

    def item(self, rid: str, n) -> dict:
        if not isinstance(n, int) or isinstance(n, bool):
            raise ResultError("invalid item number")
        for it in self.items(rid):
            if it.get("n") == n:
                return it
        raise ResultError("item not found")

    def file(self, rid: str, n: int) -> Path:
        name = self.item(rid, n).get("file", "")
        if not isinstance(name, str) or not DATA_FILE.fullmatch(name):
            raise ResultError("item has no data file")
        p = self.dir(rid) / "data" / name
        if not p.is_file():
            raise ResultError("data file missing")
        return p


ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
ERR_N = 900_000_000  # reserved item number of the synthetic error card (user items count from 1)


def error_item(run_dir: Path, tail: str, code) -> None:
    """Append the error card of a failed run (non-zero exit) to items.jsonl; it is restored with the run like any item."""
    text = ANSI.sub("", tail).strip()[-4000:] or "(no stderr output)"
    it = {"n": ERR_N, "kind": "text", "title": f"Run failed (exit {code})", "tab": "Error", "id": "__error", "text": text, "opts": {"error": True}}
    with open(Path(run_dir) / "items.jsonl", "ab") as f:
        f.write((json.dumps(it, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))


async def follow(run_dir: Path, send, done: asyncio.Event) -> None:
    """Poll items.jsonl (~100 ms) and forward every complete item over the WebSocket; drains once more after `done`."""
    tail = Tail(run_dir)
    while True:
        finished = done.is_set()
        for it in tail.read_new():
            await send({"type": "clear"} if it.get("kind") == "clear" else {"type": "result", "item": it})
        if finished:
            return
        await asyncio.sleep(0.1)


# ---- tables: structured filters only (no eval, no SQL strings) ----
def _pl():
    try:
        import polars as pl
    except ImportError:
        raise ResultError("polars is not installed (run: uv sync)")
    return pl


def _lazy(p: Path):
    pl = _pl()
    try:
        return pl.scan_parquet(p), pl
    except Exception as e:
        raise ResultError(f"cannot read table: {e}")


def _expr(pl, schema, f):
    if not isinstance(f, dict) or f.get("op") not in OPS or f.get("col") not in schema:
        raise ResultError("invalid filter")
    col, op, v, dt = pl.col(f["col"]), f["op"], f.get("value"), schema[f["col"]]
    if op == "isnull":
        return col.is_null()
    num = dt.is_numeric()
    if op == "=" and dt.is_temporal() and v is not None:  # "2023-05-01" matches every timestamp of that day
        return col.cast(pl.Utf8).str.starts_with(str(v)).fill_null(False)
    try:
        if op == "between":
            lo, hi = v
            lo, hi = (float(lo), float(hi)) if num else (str(lo), str(hi))
            return (col if num else col.cast(pl.Utf8)).is_between(pl.lit(lo), pl.lit(hi)).fill_null(False)  # lit: bare strings would be read as column names
        if op == "contains":
            return col.cast(pl.Utf8).str.to_lowercase().str.contains(str(v).lower(), literal=True).fill_null(False)
        c, v = (col, float(v)) if num else (col, v == "true" or v is True) if dt == pl.Boolean else (col.cast(pl.Utf8), str(v))
    except (TypeError, ValueError):
        raise ResultError("invalid filter value")
    out = {"=": c == v, "!=": c != v, ">": c > v, ">=": c >= v, "<": c < v, "<=": c <= v}[op]
    return out.fill_null(False)


def _query(p: Path, sort, filters, search):
    lf, pl = _lazy(p)
    schema = lf.collect_schema()
    for f in filters or []:
        lf = lf.filter(_expr(pl, schema, f))
    if search:
        lf = lf.filter(pl.any_horizontal(*[pl.col(c).cast(pl.Utf8).str.to_lowercase().str.contains(str(search).lower(), literal=True).fill_null(False)
                                          for c in schema])) if schema else lf
    sort = sort or []
    if sort:
        if not all(isinstance(s, dict) and s.get("col") in schema for s in sort):
            raise ResultError("invalid sort")
        lf = lf.sort([s["col"] for s in sort], descending=[bool(s.get("desc")) for s in sort], nulls_last=True)
    return lf, pl, schema


def _safe_cols(pl, schema):
    keep = lambda dt: dt.is_numeric() or dt in (pl.Boolean, pl.Utf8)
    return [pl.col(c) if keep(t) else pl.col(c).cast(pl.Utf8) for c, t in schema.items()]


def rows(p: Path, offset=0, limit=500, sort=None, filters=None, search=""):
    lf, pl, schema = _query(p, sort, filters, search)
    offset, limit = max(0, int(offset)), min(max(1, int(limit)), MAX_LIMIT)
    total = lf.select(pl.len()).collect().item()
    df = lf.slice(offset, limit).select(_safe_cols(pl, schema)).collect()
    clean = lambda v: None if isinstance(v, float) and v != v else v
    return {"total": total, "offset": offset, "rows": [[clean(v) for v in r] for r in df.rows()]}


def csv_chunks(p: Path, sort=None, filters=None, search="", step=50_000):
    lf, pl, schema = _query(p, sort, filters, search)
    off = 0
    while True:
        df = lf.slice(off, step).collect()
        if df.height == 0 and off:
            return
        yield df.write_csv(include_header=off == 0)
        off += step
        if df.height < step:
            return


def stats(p: Path, col: str, filters=None, search=""):
    lf, pl, schema = _query(p, None, filters, search)
    if col not in schema:
        raise ResultError("unknown column")
    c, num = pl.col(col), schema[col].is_numeric()
    r = lf.select(n=pl.len(), nulls=c.null_count(), uniq=c.n_unique(),
                  **({"min": c.min(), "max": c.max(), "mean": c.mean()} if num else {})).collect().row(0, named=True)
    return {k: (None if isinstance(v, float) and v != v else v) for k, v in r.items()}
