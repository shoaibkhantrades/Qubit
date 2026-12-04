"""Local Parquet store: <root>/<provider>/<market>/<kind>/<interval>/<SYMBOL>/<YYYY-MM>.parquet + _catalog.json.
Month files are written atomically (tmp + os.replace); load() prunes files by month; other intervals are derived from 1m."""
import hashlib, json, os, re, shutil, threading, time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

from . import binance as bn
from .binance import REGISTRY, DataError, check

UTC = timezone.utc
LOCK = threading.RLock()
UNIT_MS = {"m": 60_000, "h": 3_600_000, "d": 86_400_000, "w": 604_800_000}
_AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "quote_volume": "sum", "trades": "sum",
        "taker_buy_volume": "sum", "taker_buy_quote_volume": "sum"}


def root() -> Path:
    p = os.environ.get("QB_DATA_DIR") or os.environ.get("QUBIT_DATA")
    return Path(p).expanduser() if p else Path(__file__).resolve().parents[2] / "data"


def sym_dir(provider, market, kind, interval, symbol) -> Path:
    check(symbol, market, kind, interval)
    if not re.fullmatch(r"[a-z0-9_]{1,20}", provider):
        raise ValueError(f"invalid provider {provider!r}")
    return root() / provider / market / kind / interval / symbol


def to_dt(x) -> datetime | None:
    """None | 'now' | 'YYYY-MM' | 'YYYY-MM-DD[ HH:MM]' | date | datetime -> tz-aware UTC datetime."""
    if x is None:
        return None
    if isinstance(x, str):
        s = x.strip()
        if s == "now":
            return datetime.now(UTC)
        x = datetime.fromisoformat(s + "-01" if re.fullmatch(r"\d{4}-\d{2}", s) else s)
    if not isinstance(x, datetime):
        x = datetime(x.year, x.month, x.day)
    return x.replace(tzinfo=UTC) if x.tzinfo is None else x.astimezone(UTC)


def parse_itv(itv: str) -> tuple[int, str]:
    check(interval=itv)
    return int(itv[:-1]), itv[-1]


def step_ms(itv: str) -> int | None:
    n, u = parse_itv(itv)
    return n * UNIT_MS[u] if u in UNIT_MS and u != "w" else None  # w/M have no fixed grid for gap/fill


def _floor(dt: datetime, itv: str) -> datetime:
    n, u = parse_itv(itv)
    if u == "M":
        return dt.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    if u == "w":
        return (dt - timedelta(days=dt.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)
    ms = n * UNIT_MS[u]
    return datetime.fromtimestamp(int(dt.timestamp() * 1000) // ms * ms / 1000, UTC)


# ---------------------------------------------------------------- catalog + atomic writes
def _replace(tmp: Path, dst: Path) -> None:
    for i in range(10):  # Windows: a reader holding the file open makes os.replace raise PermissionError for a moment
        try:
            return os.replace(tmp, dst)
        except PermissionError:
            if i == 9:
                raise
            time.sleep(0.1 * (i + 1))


def read_cat(d: Path) -> dict:
    try:
        return json.loads((d / "_catalog.json").read_text("utf-8"))
    except (OSError, ValueError):
        return {"files": {}}


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def frame(a: dict) -> pl.DataFrame:
    """{col: array} with `ts` as int64 ms -> DataFrame with ts Datetime[ms, UTC]."""
    return pl.DataFrame(a).with_columns(pl.col("ts").cast(pl.Datetime("ms")).dt.replace_time_zone("UTC"))


def bad_ohlc(df: pl.DataFrame) -> int:
    if not {"open", "high", "low", "close"} <= set(df.columns):
        return 0
    return df.filter((pl.col("high") < pl.max_horizontal("open", "close")) | (pl.col("low") > pl.min_horizontal("open", "close"))
                     | (pl.col("high") < pl.col("low"))).height


def put(provider, market, kind, interval, symbol, month, df, merge=False, partial=False, **meta) -> dict:
    """Write one month file atomically and record it in _catalog.json. merge=True keeps rows of the existing file (new rows win)."""
    d = sym_dir(provider, market, kind, interval, symbol)
    d.mkdir(parents=True, exist_ok=True)
    p, tmp = d / f"{month}.parquet", d / f"{month}.parquet.{os.getpid()}.{threading.get_ident()}.tmp"
    with LOCK:
        if merge and p.exists():
            df = pl.concat([pl.read_parquet(p), df], how="diagonal_relaxed")
        df = df.sort("ts", maintain_order=True).unique("ts", keep="last", maintain_order=True)
        df.write_parquet(tmp, compression="zstd")
        _replace(tmp, p)
        ts = df["ts"].dt.epoch("ms")
        e = dict(rows=df.height, first=ts.min(), last=ts.max(), partial=bool(partial), bytes=p.stat().st_size, sha256=_sha(p),
                 bad_ohlc=bad_ohlc(df), ingested_at=datetime.now(UTC).isoformat(timespec="seconds"), **meta)
        cat = read_cat(d)
        cat.update(provider=provider, market=market, kind=kind, interval=interval, symbol=symbol)
        cat["files"][month] = e
        ctmp = d / f"_catalog.json.{os.getpid()}.tmp"
        ctmp.write_text(json.dumps(cat, indent=1), "utf-8")
        _replace(ctmp, d / "_catalog.json")
    return e


# ---------------------------------------------------------------- load / resample / gaps
def _src(symbol, interval, market, kind, provider):
    s = REGISTRY[kind]
    native, base = (interval if s["interval"] else "all"), (s.get("base") or "all")
    for pv in ([provider] if provider else ["binance", "import"]):
        for iv in dict.fromkeys([native, base]):
            fs = sorted(sym_dir(pv, market, kind, iv, symbol).glob("????-??.parquet"))
            if fs:
                return fs, iv
    raise DataError(f"no stored {kind} for {symbol} ({market}). Run: qb.pull('{symbol}', market='{market}') "
                    f"or `qubit data pull {symbol}`, or qb.data.import_csv(...). Data root: {root()}")


def _resample(lf: pl.LazyFrame, itv: str) -> pl.LazyFrame:
    n, u = parse_itv(itv)
    if u in "wM" and n != 1:
        raise ValueError("weekly/monthly intervals must be 1w or 1M")
    cols = lf.collect_schema().names()
    aggs = [getattr(pl.col(c), f)().alias(c) for c, f in _AGG.items() if c in cols]
    kw = {"start_by": "monday"} if u == "w" else {}
    return lf.group_by_dynamic("ts", every=f"{n}{'mo' if u == 'M' else u}", closed="left", label="left", **kw).agg(aggs)


def _fill(df: pl.DataFrame, itv: str) -> pl.DataFrame:
    ms = step_ms(itv)
    if ms is None or df.is_empty():
        raise ValueError("fill='ffill' needs a fixed interval (m/h/d) and data")
    t = df["ts"].dt.epoch("ms")
    out = frame({"ts": np.arange(t.min(), t.max() + 1, ms, dtype="int64")}).join(df, on="ts", how="left")
    c = [x for x in ("open", "high", "low", "close") if x in out.columns]
    if "close" in c:
        out = out.with_columns(pl.col("close").fill_null(strategy="forward"))
        out = out.with_columns([pl.col(x).fill_null(pl.col("close")) for x in c if x != "close"])
    return out.with_columns([pl.col(x).fill_null(0) for x in out.columns if x in _AGG and x not in c])


def resample(df, interval: str, fill: str = "none"):
    """Aggregate a sorted klines frame (DataFrame or LazyFrame) to `interval` (UTC aligned, bar open time). Empty windows are
    absent (no trade = no bar); fill='ffill' creates them: OHLC = previous close, volumes 0."""
    lazy = isinstance(df, pl.LazyFrame)
    out = _resample((df if lazy else df.lazy()).sort("ts"), interval)
    if fill == "ffill":
        out = _fill(out.collect(), interval).lazy()
    return out if lazy else out.collect()


def load(symbol, interval="1m", market="spot", start=None, end=None, kind="klines", lazy=False, columns=None, fill="none", provider=None):
    """Stored data as a Polars frame (ts = bar open, UTC). start inclusive, end exclusive. Only the needed month files are read."""
    check(symbol, market, kind, interval)
    if fill not in ("none", "ffill"):
        raise ValueError("fill must be 'none' or 'ffill'")
    t0, t1 = to_dt(start), to_dt(end)
    files, have = _src(symbol, interval, market, kind, provider)
    derive = REGISTRY[kind]["interval"] and interval != have
    t0f = _floor(t0, interval) if (derive and t0) else t0  # first derived bar must be complete
    lo, hi = (t0f.strftime("%Y-%m") if t0f else "0000-00"), (t1.strftime("%Y-%m") if t1 else "9999-99")
    files = [f for f in files if lo <= f.stem <= hi]
    lf = pl.concat([pl.scan_parquet(str(f)) for f in files], how="diagonal_relaxed").set_sorted("ts") if files else None
    if lf is None:
        raise DataError(f"{symbol} {kind}: nothing stored in {start}..{end} (stored months: see qb.data.catalog())")
    if t0f:
        lf = lf.filter(pl.col("ts") >= t0f)
    if t1:
        lf = lf.filter(pl.col("ts") < t1)
    if derive:
        lf = _resample(lf, interval)
    if fill == "ffill":
        lf = _fill(lf.collect(), interval).lazy()
    if columns:
        bad = [c for c in columns if c not in lf.collect_schema().names()]
        if bad:
            raise DataError(f"unknown columns {bad}; available: {lf.collect_schema().names()}")
        lf = lf.select(["ts"] + [c for c in columns if c != "ts"])
    return lf if lazy else lf.collect()


def gaps(symbol, interval="1m", market="spot", start=None, end=None, kind="klines", provider=None) -> pl.DataFrame:
    """Missing bars inside the stored range: gap_start (first missing bar), gap_end (last missing bar), missing (count)."""
    ms = step_ms(interval)
    if ms is None:
        raise ValueError("gaps need a fixed interval (m/h/d)")
    t = load(symbol, interval, market, start, end, kind, columns=["ts"], provider=provider)
    d = t.with_columns(prev=pl.col("ts").shift(1)).filter((pl.col("ts") - pl.col("prev")) > timedelta(milliseconds=ms))
    return d.select(gap_start=pl.col("prev") + timedelta(milliseconds=ms), gap_end=pl.col("ts") - timedelta(milliseconds=ms),
                    missing=(pl.col("ts") - pl.col("prev")).dt.total_milliseconds() // ms - 1)


# ---------------------------------------------------------------- catalog / verify / rm / import / sql
def _cats(symbol=None, market=None, kind=None, interval=None, provider=None):
    for cp in sorted(root().glob("*/*/*/*/*/_catalog.json")):
        pv, mk, kd, iv, sy = cp.relative_to(root()).parts[:5]
        if all(w is None or w == v for w, v in ((provider, pv), (market, mk), (kind, kd), (interval, iv), (symbol, sy))):
            yield cp.parent, pv, mk, kd, iv, sy, read_cat(cp.parent)


def _dtm(ms):
    return None if ms is None else datetime.fromtimestamp(ms / 1000, UTC)


def catalog() -> pl.DataFrame:
    """One row per stored dataset. gaps = missing bars between first and last (klines, fixed intervals; from the catalog, no scan)."""
    rows = []
    for d, pv, mk, kd, iv, sy, cat in _cats():
        fs = list(cat["files"].values())
        if not fs:
            continue
        n, a, b = sum(f["rows"] for f in fs), min(f["first"] for f in fs), max(f["last"] for f in fs)
        ms = step_ms(iv) if iv != "all" else None
        rows.append(dict(symbol=sy, market=mk, kind=kd, interval=iv, first=_dtm(a), last=_dtm(b), rows=n,
                         size_mb=round(sum(f["bytes"] for f in fs) / 1e6, 3), partial=any(f["partial"] for f in fs),
                         gaps=max((b - a) // ms + 1 - n, 0) if ms else None, provider=pv))
    sch = {"symbol": pl.Utf8, "market": pl.Utf8, "kind": pl.Utf8, "interval": pl.Utf8, "first": pl.Datetime("ms", "UTC"),
           "last": pl.Datetime("ms", "UTC"), "rows": pl.Int64, "size_mb": pl.Float64, "partial": pl.Boolean, "gaps": pl.Int64,
           "provider": pl.Utf8}
    return pl.DataFrame(rows, schema=sch)


def verify(symbol=None, market=None, kind=None) -> pl.DataFrame:
    """Re-check every stored month: file exists, sha256 = recorded, row count, ts sorted+unique, schema. Removes stale *.tmp files."""
    out = []
    for d, pv, mk, kd, iv, sy, cat in _cats(symbol, market, kind):
        for t in d.glob("*.tmp"):
            t.unlink(missing_ok=True)
        for m, e in sorted(cat["files"].items()):
            p, prob = d / f"{m}.parquet", []
            try:
                if not p.exists():
                    prob.append("file missing")
                else:
                    if _sha(p) != e["sha256"]:
                        prob.append("sha256 differs from catalog (file changed or corrupt)")
                    ts = pl.read_parquet(p, columns=["ts"])["ts"]
                    if ts.len() != e["rows"]:
                        prob.append(f"rows {ts.len()} != catalog {e['rows']}")
                    if not (ts.is_sorted() and ts.n_unique() == ts.len()):
                        prob.append("ts not sorted/unique")
                    names = pl.read_parquet_schema(p)
                    if not isinstance(names.get("ts"), pl.Datetime):
                        prob.append("ts is not a Datetime column")
                    if e.get("bad_ohlc"):
                        prob.append(f"{e['bad_ohlc']} rows violate OHLC invariant (reported, data unchanged)")
            except Exception as ex:  # corrupt parquet etc.
                prob.append(f"unreadable: {ex}")
            out.append(dict(file=str(p.relative_to(root())), ok=not prob, problem="; ".join(prob)))
    return pl.DataFrame(out, schema={"file": pl.Utf8, "ok": pl.Boolean, "problem": pl.Utf8})


def remove(symbol, market=None, kind=None, interval=None, provider=None) -> int:
    check(symbol)
    n = 0
    with LOCK:
        for d, *_ in list(_cats(symbol, market, kind, interval, provider)):
            shutil.rmtree(d, ignore_errors=True)
            n += 1
    return n


def import_csv(path, symbol, market="spot", interval="1m", kind="klines", ts=None) -> dict:
    """Store an OHLCV CSV/Parquet from ANOTHER source (mirror, exchange export) under provider 'import' (load() finds it).
    Needs a time column (ts/timestamp/open_time/time/datetime/date; epoch s/ms/us or text, naive = UTC) and open/high/low/close."""
    check(symbol, market, kind, interval)
    p = Path(path)
    df = pl.read_parquet(p) if p.suffix.lower() == ".parquet" else pl.read_csv(p, infer_schema_length=10000)
    low = {c.lower().strip(): c for c in df.columns}
    tc = ts or next((low[k] for k in ("ts", "timestamp", "open_time", "time", "datetime", "date") if k in low), None)
    if tc is None or any(k not in low for k in ("open", "high", "low", "close")):
        raise DataError(f"need a time column + open/high/low/close; found {df.columns}")
    c = df[tc]
    if isinstance(c.dtype, pl.Datetime):
        c = c.dt.replace_time_zone("UTC") if c.dtype.time_zone is None else c.dt.convert_time_zone("UTC")
        ms = c.dt.epoch("ms").to_numpy()
    elif c.dtype.is_numeric():
        v = c.to_numpy().astype("float64")
        ms = bn.to_ms(v * 1000 if np.nanmax(np.abs(v)) < 1e11 else v)  # epoch seconds / ms / us
    else:
        ms = c.str.to_datetime(time_zone="UTC", strict=False).dt.epoch("ms").to_numpy()
    ren = {"count": "trades", "number_of_trades": "trades"}
    cols = {"ts": np.asarray(ms, dtype="int64")}
    for k, orig in low.items():
        k2 = ren.get(k, k)
        if orig != tc and (k2 in _AGG):
            cols[k2] = df[orig].cast(pl.Int64 if k2 == "trades" else pl.Float64).to_numpy()
    new = frame(cols).filter(pl.col("ts").is_not_null())
    new = new.with_columns(m=pl.col("ts").dt.strftime("%Y-%m"))
    res = {"rows": new.height, "months": 0}
    for m in new["m"].unique().sort().to_list():
        put("import", market, kind, interval, symbol, m, new.filter(pl.col("m") == m).drop("m"), merge=True, source=str(p))
        res["months"] += 1
    return res


def sql(query: str, lazy: bool = False, **frames):
    """Run a Polars SQL query over keyword frames and stored datasets referenced by name: <symbol>_<interval>, e.g. btcusdt_1m
    (spot klines; other markets prefixed um_/cm_, e.g. um_btcusdt_1h). Returns a DataFrame (LazyFrame when lazy=True)."""
    ctx = pl.SQLContext(frames=frames)
    q = query.lower()
    for d, pv, mk, kd, iv, sy, cat in _cats(kind="klines"):
        name = ("" if mk == "spot" else mk + "_") + f"{sy}_{iv}".lower()
        if re.search(rf"\b{re.escape(name)}\b", q) and name not in frames:
            ctx.register(name, load(sy, iv, mk, provider=pv, lazy=True))
    out = ctx.execute(query)
    return out if lazy else out.collect()
