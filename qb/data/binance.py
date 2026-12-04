"""Binance Vision (data.binance.vision) provider: kind REGISTRY, strict validation, HTTP with retry, S3 listing,
checksummed zip download, tolerant CSV parsing. stdlib + numpy only (no polars here, so it is cheap to import/test).

Layout/URL facts below come from github.com/binance/binance-public-data and are UNVERIFIED in the sandbox that wrote them
(see docs/CLAUDE.md "Data layer"); fix a mismatch by editing REGISTRY (columns/path) or the parse helpers, nothing else."""
import csv, hashlib, io, os, re, time, urllib.error, urllib.parse, urllib.request, zipfile
import xml.etree.ElementTree as ET
from datetime import date

import numpy as np

BASE = "https://data.binance.vision"
LIST_BASE = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
MARKETS = {"spot": "spot", "um": "futures/um", "cm": "futures/cm"}
MAX_UNZIPPED = 1 << 30  # 1 GB cap on the single zip member
MAX_DOWNLOAD = 512 << 20
_sleep = time.sleep  # tests replace this to skip backoff

_SYM = re.compile(r"^[A-Z0-9\u3400-\u9fff]{2,20}(_[A-Z0-9]{2,12})?$")  # Binance has a few CJK-named symbols (e.g. 币安人生USDT)
_ITV = re.compile(r"^[1-9][0-9]?(m|h|d|w|M)$")
_PERIOD = re.compile(r"^\d{4}-(0[1-9]|1[0-2])(-(0[1-9]|[12]\d|3[01]))?$")

# provider "binance" kinds. cols = default header-less column order; ts = raw time column; keep = raw -> stored name
# (None keeps the raw name); drop = raw columns not stored; every other column is stored as Float64 unless in ints.
REGISTRY = {
    "klines": dict(provider="binance", freq=("monthly", "daily"), interval=True, base="1m", ohlc=True, ts="open_time",
                   cols=["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "count",
                         "taker_buy_volume", "taker_buy_quote_volume", "ignore"],
                   keep={"open_time": "ts", "count": "trades"}, drop=["close_time", "ignore"], ints=["trades"], markets=("spot", "um", "cm")),
    "funding": dict(provider="binance", freq=("monthly",), interval=False, path="fundingRate", ts="calc_time",
                    cols=["calc_time", "funding_interval_hours", "last_funding_rate"],
                    keep={"calc_time": "ts", "last_funding_rate": "funding_rate"}, drop=[], ints=["funding_interval_hours"], markets=("um", "cm")),
    "metrics": dict(provider="binance", freq=("daily",), interval=False, path="metrics", ts="create_time",
                    cols=["create_time", "symbol", "sum_open_interest", "sum_open_interest_value", "count_toptrader_long_short_ratio",
                          "sum_toptrader_long_short_ratio", "count_long_short_ratio", "sum_taker_long_short_vol_ratio"],
                    keep={"create_time": "ts"}, drop=["symbol"], ints=[], markets=("um",)),
}


class DataError(RuntimeError):
    pass


class NotFound(DataError):
    pass


class ChecksumError(DataError):
    pass


def check(symbol=None, market=None, kind=None, interval=None, period=None):
    """Strict whitelist for everything that ends up in a URL or a path. Returns the values unchanged or raises ValueError."""
    if symbol is not None and not (isinstance(symbol, str) and _SYM.match(symbol)):
        raise ValueError(f"invalid symbol {symbol!r} (expected e.g. BTCUSDT, upper-case letters/digits)")
    if market is not None and market not in MARKETS:
        raise ValueError(f"invalid market {market!r} (spot|um|cm)")
    if kind is not None and kind not in REGISTRY:
        raise ValueError(f"invalid kind {kind!r} ({'|'.join(REGISTRY)})")
    if interval is not None and not (isinstance(interval, str) and (_ITV.match(interval) or interval == "all")):
        raise ValueError(f"invalid interval {interval!r} (e.g. 1m 5m 1h 4h 1d 1w 1M)")
    if period is not None and not (isinstance(period, str) and _PERIOD.match(period)):
        raise ValueError(f"invalid period {period!r} (YYYY-MM or YYYY-MM-DD)")
    if kind and market and market not in REGISTRY[kind]["markets"]:
        raise ValueError(f"kind {kind!r} is not available for market {market!r} (only {REGISTRY[kind]['markets']})")
    return symbol


def base_url() -> str:
    return (os.environ.get("QUBIT_MIRROR") or BASE).rstrip("/")


def list_url() -> str:
    return (os.environ.get("QUBIT_MIRROR") or LIST_BASE).rstrip("/")


def prefix(market, kind, freq, symbol, interval=None) -> str:
    """S3 key prefix (no trailing file name), e.g. data/spot/monthly/klines/BTCUSDT/1m/"""
    check(symbol, market, kind, interval)
    s = REGISTRY[kind]
    mid = ("klines" if kind == "klines" else s["path"])
    return f"data/{MARKETS[market]}/{freq}/{mid}/{symbol}/" + (f"{interval}/" if s["interval"] else "")


def file_url(market, kind, freq, symbol, interval, period) -> str:
    check(symbol, market, kind, interval, period)
    s = REGISTRY[kind]
    tag = interval if s["interval"] else s["path"]
    return f"{base_url()}/" + urllib.parse.quote(f"{prefix(market, kind, freq, symbol, interval)}{symbol}-{tag}-{period}.zip")  # ASCII URL even for CJK symbols


# ---------------------------------------------------------------- HTTP
def _opener(url):
    host = urllib.parse.urlsplit(url).hostname or ""
    return urllib.request.build_opener(urllib.request.ProxyHandler({})) if host in ("127.0.0.1", "localhost", "::1") \
        else urllib.request.build_opener()  # default opener honours HTTP(S)_PROXY / system proxy


def get(url: str, retries: int = 4, backoff: float = 0.5, timeout: float = 30, method: str = "GET") -> bytes:
    """GET with retry + exponential backoff on network errors, 429 and 5xx. 404 -> NotFound (never retried)."""
    last = None
    for i in range(retries + 1):
        try:
            req = urllib.request.Request(url, method=method, headers={"User-Agent": "qubit-data/0.1"})
            with _opener(url).open(req, timeout=timeout) as r:
                body = r.read(MAX_DOWNLOAD + 1) if method == "GET" else b""
            if len(body) > MAX_DOWNLOAD:
                raise DataError(f"response larger than {MAX_DOWNLOAD >> 20} MB: {url}")
            return body
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise NotFound(url) from None
            if e.code not in (408, 425, 429) and e.code < 500:
                raise DataError(f"HTTP {e.code} for {url}") from None
            last = e
        except (urllib.error.URLError, OSError, TimeoutError) as e:  # includes IncompleteRead (HTTPException is not OSError)
            last = e
        except Exception as e:  # http.client.HTTPException etc.
            last = e
        if i < retries:
            _sleep(backoff * 2 ** i)
    raise DataError(f"network error after {retries + 1} tries: {url}: {last}")


def fetch_zip(url: str, retries: int = 4, backoff: float = 0.5) -> tuple[bytes, str]:
    """Download <url> and <url>.CHECKSUM, verify sha256, return (zip bytes, sha256). Mismatch/missing checksum -> ChecksumError
    after retries; nothing is ever returned (or stored) unverified. QUBIT_SKIP_CHECKSUM=1 disables the check (mirrors without it)."""
    last = None
    for i in range(retries + 1):
        data = get(url, retries, backoff)
        got = hashlib.sha256(data).hexdigest()
        if os.environ.get("QUBIT_SKIP_CHECKSUM") == "1":
            return data, got
        try:
            m = re.search(r"\b[0-9a-fA-F]{64}\b", get(url + ".CHECKSUM", retries, backoff).decode("utf-8", "replace"))
        except NotFound:
            raise ChecksumError(f"no .CHECKSUM file for {url} (set QUBIT_SKIP_CHECKSUM=1 to accept unverified data)") from None
        if m and m.group(0).lower() == got:
            return data, got
        last = ChecksumError(f"sha256 mismatch for {url}: expected {m.group(0).lower() if m else 'n/a'}, got {got}")
        if i < retries:
            _sleep(backoff * 2 ** i)
    raise last


# ---------------------------------------------------------------- listing (S3 XML, marker pagination)
def list_prefix(pfx: str, retries: int = 4) -> tuple[list[tuple[str, int]], list[str]]:
    """All (key, size) and CommonPrefixes under an S3 prefix; follows marker pagination (max 1000 per page)."""
    keys, prefixes, marker = [], [], ""
    while True:
        q = f"?delimiter=/&prefix={urllib.parse.quote(pfx)}" + (f"&marker={urllib.parse.quote(marker)}" if marker else "")
        root = ET.fromstring(get(list_url() + "/" + q, retries))
        tag = lambda e: e.tag.rsplit("}", 1)[-1]  # namespace tolerant
        nxt, trunc, last = None, False, None
        for e in root:
            t = tag(e)
            if t == "IsTruncated":
                trunc = (e.text or "").strip().lower() == "true"
            elif t == "NextMarker":
                nxt = e.text
            elif t == "Contents":
                f = {tag(c): (c.text or "") for c in e}
                keys.append((f.get("Key", ""), int(f.get("Size") or 0)))
                last = f.get("Key")
            elif t == "CommonPrefixes":
                p = next((c.text for c in e if tag(c) == "Prefix"), "")
                prefixes.append(p)
                last = p
        if not trunc:
            return keys, prefixes
        marker = nxt or last
        if not marker:
            raise DataError("listing is truncated but has no marker")


def list_symbols(market: str, kind: str = "klines", freq: str = "monthly") -> list[str]:
    check(None, market, kind)
    mid = "klines" if kind == "klines" else REGISTRY[kind]["path"]
    pfx = f"data/{MARKETS[market]}/{freq}/{mid}/"
    return sorted(p[len(pfx):].strip("/") for p in list_prefix(pfx)[1] if p[len(pfx):].strip("/"))


def list_files(market, kind, freq, symbol, interval=None) -> dict[str, int]:
    """{period: zip size in bytes} for one dataset (.CHECKSUM and unknown names ignored)."""
    out = {}
    for key, size in list_prefix(prefix(market, kind, freq, symbol, interval))[0]:
        m = re.search(r"-(\d{4}-\d{2}(?:-\d{2})?)\.zip$", key)
        if m:
            out[m.group(1)] = size
    return out


# ---------------------------------------------------------------- parsing
def _num(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def to_ms(v: np.ndarray) -> np.ndarray:
    """Epoch (ms OR us, by magnitude) or datetime strings -> int64 UTC milliseconds. Spot switched to microseconds on 2025-01-01."""
    if v.dtype.kind in "US" or v.dtype == object:
        s = np.char.strip(v.astype(str))
        if s.size and _num(s[0]):
            v = s.astype("float64").astype("int64")
        else:
            return np.char.replace(s, "T", " ").astype("datetime64[ms]").astype("int64")
    v = v.astype("int64")
    return np.where(np.abs(v) >= 10**14, v // 1000, v)  # ms epoch stays < 1e14 until year 5138


def parse_zip(data: bytes, kind: str) -> dict[str, np.ndarray]:
    """One-member zip (memory only, nothing extracted to disk) -> {stored column: array}, `ts` as int64 ms, header-driven,
    tolerant to a missing header, to extra/reordered columns and to ms/us timestamps. Sorted by ts, duplicates dropped (last wins)."""
    s = REGISTRY[kind]
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
        if len(infos) != 1:
            raise DataError(f"expected exactly 1 file in zip, found {len(infos)}")
        if infos[0].file_size > MAX_UNZIPPED:
            raise DataError(f"zip member too large ({infos[0].file_size >> 20} MB uncompressed)")
        with z.open(infos[0]) as f:
            rows = list(csv.reader(io.TextIOWrapper(f, encoding="utf-8-sig", newline="")))
    rows = [r for r in rows if r]
    if not rows:
        raise DataError("empty csv")
    if _num(rows[0][0]) or re.match(r"^\d{4}-\d{2}-\d{2}", rows[0][0].strip()):  # no header: registry column order
        names, body = list(s["cols"]), rows
    else:
        names, body = [c.strip().lower() for c in rows[0]], rows[1:]
    if s["ts"] not in names:
        raise DataError(f"time column {s['ts']!r} not in header {names}")
    cols = {n: np.array([r[i] if i < len(r) else "" for r in body]) for i, n in enumerate(names)}
    out = {"ts": to_ms(cols[s["ts"]])}
    for n, a in cols.items():
        if n == s["ts"] or n in s["drop"]:
            continue
        name = s["keep"].get(n, n)
        a = np.where(np.char.str_len(a) == 0, "nan", a)
        out[name] = a.astype("float64").astype("int64") if name in s["ints"] else a.astype("float64")
    order = np.argsort(out["ts"], kind="stable")
    ts = out["ts"][order]
    last = np.r_[ts[1:] != ts[:-1], True] if ts.size else np.zeros(0, bool)  # keep the last of duplicate timestamps
    return {k: v[order][last] for k, v in out.items()}


def days_in(month: str) -> list[str]:
    y, m = int(month[:4]), int(month[5:7])
    n = (date(y + (m == 12), m % 12 + 1, 1) - date(y, m, 1)).days
    return [f"{month}-{d:02d}" for d in range(1, n + 1)]
