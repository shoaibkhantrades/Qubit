"""qb.show: result protocol, child side. Heavy payloads go to $QB_RUN_DIR/data/<n>.<ext> (tmp + os.replace, atomic),
then ONE complete JSON line is appended to items.jsonl. Without QB_RUN_DIR everything falls back to stdout."""
import base64, datetime as dt, itertools, json, os
from pathlib import Path

import numpy as np

KINDS = ("text", "metrics", "table", "plot", "html", "image")
_n = itertools.count(1)
_TYPED = {"int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2", "int32": "i4", "uint32": "u4", "float32": "f4", "float64": "f8"}
_IMG = {b"\x89PNG": "png", b"\xff\xd8\xff": "jpg", b"GIF8": "gif", b"RIFF": "webp", b"<svg": "svg", b"<?xm": "svg"}


def _dir():
    d = os.environ.get("QB_RUN_DIR")
    return Path(d) if d else None


def _np(a: np.ndarray):
    """Plotly typed-array encoding for big numeric arrays (compact for 100k+ points), plain lists otherwise."""
    if a.dtype.kind == "M":
        return a.astype("datetime64[ms]").astype(str).tolist()
    if a.size < 500 or a.dtype.kind not in "iuf":
        return a.tolist()
    if a.dtype.kind == "i" and a.dtype.itemsize == 8:  # Plotly has no int64
        a = a.astype("int32") if a.min() >= -2**31 and a.max() < 2**31 else a.astype("float64")
    elif a.dtype.kind == "u" and a.dtype.itemsize == 8:
        a = a.astype("float64")
    t = _TYPED[a.dtype.name]
    out = {"dtype": t, "bdata": base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")}
    if a.ndim > 1:
        out["shape"] = ", ".join(map(str, a.shape))
    return out


def _json(o):
    """Recursively make a Plotly spec JSON-safe (numpy, datetime, to_plotly_json objects)."""
    if isinstance(o, np.ndarray):
        return _np(o)
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, dict):
        return {str(k): _json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json(v) for v in o]
    if hasattr(o, "to_plotly_json"):
        return _json(o.to_plotly_json())
    if isinstance(o, (dt.datetime, dt.date)):
        return o.isoformat()
    if isinstance(o, float) and o != o:
        return None
    return o


def _write(n: int, ext: str, data: bytes) -> str:
    d = _dir() / "data"
    d.mkdir(exist_ok=True)
    name = f"{n}.{ext}"
    tmp = d / (name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, d / name)  # readers never see a half-written payload
    return name


def _emit(item: dict) -> int:
    n = item["n"]
    line = (json.dumps(item, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
    with open(_dir() / "items.jsonl", "ab") as f:  # one write = one complete line; the server only reads newline-terminated lines
        f.write(line)
        f.flush()
    return n


def _item(kind, title, tab, id, opts, **extra) -> dict:
    it = {"n": next(_n), "kind": kind, **extra}
    for k, v in (("title", title), ("tab", tab), ("id", id)):
        if v is not None:
            it[k] = str(v)
    if opts:
        it["opts"] = _json(opts)
    return it


def _frame(obj):
    import polars as pl
    if isinstance(obj, pl.DataFrame):
        return obj
    if isinstance(obj, pl.Series):
        return obj.to_frame(obj.name or "value")
    if isinstance(obj, np.ndarray):
        if obj.ndim == 1:
            return pl.DataFrame({"value": obj})
        return pl.DataFrame({f"c{i}": obj[:, i] for i in range(obj.shape[1])})
    if isinstance(obj, dict):
        return pl.DataFrame({str(k): (v if len(v) else []) for k, v in obj.items()})
    if isinstance(obj, (list, tuple)) and obj and isinstance(obj[0], dict):
        return pl.DataFrame(list(obj))
    raise TypeError(f"cannot make a table from {type(obj).__name__}")


def _ascii(df, rows=20) -> str:
    cols = df.columns
    body = [[str(v) for v in r] for r in df.head(rows).rows()]
    w = [max(len(c), *(len(r[i]) for r in body), 1) for i, c in enumerate(cols)] if body else [len(c) for c in cols]
    fmt = lambda r: "  ".join(x.rjust(w[i]) for i, x in enumerate(r))
    more = f"\n... {df.height - rows} more rows" if df.height > rows else ""
    return "\n".join([fmt(cols), fmt(["-" * x for x in w]), *map(fmt, body)]) + more + f"\n[{df.height} rows x {len(cols)} cols]"


def _is_scalar(v):
    return v is None or isinstance(v, (str, bool, int, float, np.generic))


def detect(obj) -> str:
    mod = type(obj).__module__
    if isinstance(obj, str):
        return "text"
    if isinstance(obj, (bytes, bytearray)):
        return "image"
    if isinstance(obj, dict):
        if "data" in obj and isinstance(obj["data"], (list, tuple)):
            return "plot"
        if obj and all(_is_scalar(v) or (isinstance(v, dict) and "value" in v) for v in obj.values()):
            return "metrics"
        return "table"
    if hasattr(obj, "to_plotly_json"):
        return "plot"
    if mod.startswith("polars") or isinstance(obj, (np.ndarray, list, tuple)):
        return "table"
    raise TypeError(f"qb.show cannot display {type(obj).__name__}; pass kind= explicitly")


def show(obj, title=None, tab=None, id=None, kind=None, **opts):
    """Display obj in the Output panel (stdout when run outside Qubit). Same `id` replaces the earlier item."""
    kind = kind or detect(obj)
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    standalone = _dir() is None
    if kind == "text":
        s = str(obj)
        if standalone:
            return print(f"== {title} ==\n{s}" if title else s)
        return _emit(_item(kind, title, tab, id, opts, text=s))
    if kind == "metrics":
        rows = [{"label": str(k), **(v if isinstance(v, dict) else {"value": v})} for k, v in dict(obj).items()]
        if standalone:
            return print((f"== {title} ==\n" if title else "") + "\n".join(f"{r['label']}: {r['value']}" for r in rows))
        return _emit(_item(kind, title, tab, id, opts, metrics=_json(rows)))
    if kind == "table":
        df = _frame(obj)
        if standalone:
            return print((f"== {title} ==\n" if title else "") + _ascii(df))
        it = _item(kind, title, tab, id, opts, file="")
        n = it["n"]
        it["file"] = _write(n, "parquet", _parquet(df))
        it["rows"], it["columns"] = df.height, [{"name": c, "dtype": str(t)} for c, t in df.schema.items()]
        return _emit(it)
    if kind == "plot":
        spec = _json(obj)
        if standalone:
            return print(f"[plot: {title or 'untitled'}, {len(spec.get('data', []))} traces]")
        it = _item(kind, title, tab, id, opts, file="")
        n = it["n"]
        it["file"] = _write(n, "json", json.dumps(spec, ensure_ascii=False, allow_nan=False).encode("utf-8"))
        return _emit(it)
    if kind == "image":
        data = Path(obj).read_bytes() if isinstance(obj, (str, os.PathLike)) else bytes(obj)
        ext = next((e for sig, e in _IMG.items() if data[:4].startswith(sig) or data.lstrip()[:4] == sig), "png")
        if standalone:
            return print(f"[image: {title or 'untitled'}, {len(data)} bytes]")
        it = _item(kind, title, tab, id, opts, file="")
        n = it["n"]
        it["file"] = _write(n, ext, data)
        return _emit(it)
    s = str(obj)  # html
    if standalone:
        return print(f"[html: {title or 'untitled'}, {len(s)} chars]")
    it = _item(kind, title, tab, id, opts, file="")
    n = it["n"]
    it["file"] = _write(n, "html", s.encode("utf-8"))
    return _emit(it)


def _parquet(df) -> bytes:
    import io
    b = io.BytesIO()
    df.write_parquet(b)
    return b.getvalue()


def clear():
    """Remove all items from the Output panel (new `clear` line in items.jsonl)."""
    if _dir() is not None:
        _emit({"n": next(_n), "kind": "clear"})


def table(df, title=None, tab=None, id=None, **o): return show(df, title, tab, id, "table", **o)
def plot(fig, title=None, tab=None, id=None, **o): return show(fig, title, tab, id, "plot", **o)
def metrics(d, title=None, tab=None, id=None, **o): return show(d, title, tab, id, "metrics", **o)
def text(s, title=None, tab=None, id=None, **o): return show(s, title, tab, id, "text", **o)
def html(s, title=None, tab=None, id=None, **o): return show(s, title, tab, id, "html", **o)
def image(b, title=None, tab=None, id=None, **o): return show(b, title, tab, id, "image", **o)
