"""fetch (pull / update / symbols; named fetch so it does not shadow qb.data.pull): plan from the S3 listing (sizes known up front), then parallel, resumable, checksummed download.
Everything is month-granular: start/end only choose which month files to fetch; qb.load() trims rows exactly."""
import json, os, re, socket, ssl, time, urllib.parse, urllib.request
from email.utils import parsedate_to_datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta

import polars as pl

from . import binance as bn, store
from .binance import REGISTRY, DataError, NotFound, check

TTL = 24 * 3600


def _auto_progress():
    last = [0.0]

    def f(done, total, label):
        if total and (done >= total or time.monotonic() - last[0] > 0.4):
            last[0] = time.monotonic()
            import qb
            qb.progress(done, total, id="pull", title="Data pull", label=label)
    return f


def _months(lo, hi):
    y, m, out = int(lo[:4]), int(lo[5:7]), []
    while f"{y:04d}-{m:02d}" <= hi and len(out) < 600:
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def _plan_one(sym, kind, market, start, end):
    spec = REGISTRY[kind]
    itv = spec.get("base") if spec["interval"] else None
    stored = itv or "all"
    now = datetime.now(store.UTC)
    lo, hi = (start.strftime("%Y-%m") if start else "0000-00"), (end or now).strftime("%Y-%m")
    cat = store.read_cat(store.sym_dir("binance", market, kind, stored, sym))["files"]
    d = store.sym_dir("binance", market, kind, stored, sym)
    if start and "monthly" in spec["freq"] and hi < now.strftime("%Y-%m"):  # fully stored past range: no network at all
        ms = _months(lo, hi)
        if ms and all(cat.get(m) and not cat[m]["partial"] and (d / f"{m}.parquet").exists() for m in ms):
            return [], len(ms)
    monthly = bn.list_files(market, kind, "monthly", sym, itv) if "monthly" in spec["freq"] else {}
    daily = bn.list_files(market, kind, "daily", sym, itv) if "daily" in spec["freq"] else {}
    jobs, skipped = [], 0
    for m in sorted(monthly):
        if not lo <= m <= hi:
            continue
        e = cat.get(m)
        if e and not e["partial"] and (d / f"{m}.parquet").exists():
            skipped += 1
        else:
            jobs.append(dict(sym=sym, kind=kind, market=market, itv=itv, stored=stored, type="month", month=m, periods=[m], bytes=monthly[m]))
    by_month = {}
    for p in sorted(daily):
        if lo <= p[:7] <= hi and p[:7] not in monthly:
            by_month.setdefault(p[:7], []).append(p)
    for m, days in by_month.items():
        have = set((cat.get(m) or {}).get("days", []))
        new = [p for p in days if p not in have]
        skipped += len(days) - len(new)
        if new:
            jobs.append(dict(sym=sym, kind=kind, market=market, itv=itv, stored=stored, type="days", month=m, periods=new,
                             bytes=sum(daily[p] for p in new)))
    return jobs, skipped


def _run(job):
    sym, kind, market, itv, stored, m = (job[k] for k in ("sym", "kind", "market", "itv", "stored", "month"))
    if job["type"] == "month":
        url = bn.file_url(market, kind, "monthly", sym, itv, m)
        data, sha = bn.fetch_zip(url)
        df = store.frame(bn.parse_zip(data, kind))
        store.put("binance", market, kind, stored, sym, m, df, partial=False, source=url, zip_sha256=sha)
        return df.height
    frames, got, url = [], [], ""
    for p in job["periods"]:
        try:
            url = bn.file_url(market, kind, "daily", sym, itv, p)
            data, _ = bn.fetch_zip(url)
        except NotFound:
            continue
        frames.append(store.frame(bn.parse_zip(data, kind)))
        got.append(p)
    if not frames:
        return 0
    d = store.sym_dir("binance", market, kind, stored, sym)
    days = sorted(set((store.read_cat(d)["files"].get(m) or {}).get("days", [])) | set(got))
    full = "monthly" not in REGISTRY[kind]["freq"] and len(days) == len(bn.days_in(m)) and m < datetime.now(store.UTC).strftime("%Y-%m")
    store.put("binance", market, kind, stored, sym, m, pl.concat(frames, how="diagonal_relaxed"), merge=True, partial=not full,
              days=days, source=url)
    return sum(f.height for f in frames)


def pull(symbols, interval="1m", market="spot", kinds=("klines",), start=None, end=None, workers=6, dry_run=False, progress=None) -> dict:
    """Download + store. Resumable (stored finished months are skipped), parallel, retried, checksummed. Returns a summary dict;
    dry_run=True only lists what would be fetched (file count and MB)."""
    symbols = [symbols] if isinstance(symbols, str) else list(symbols)
    kinds = (kinds,) if isinstance(kinds, str) else tuple(kinds)
    if interval != "1m":
        raise ValueError("only the 1m base interval is downloaded; derive others with qb.load(..., interval='1h')")
    for s in symbols:
        check(s, market)
    for k in kinds:
        check(None, market, k)
    t0, t1 = store.to_dt(start), store.to_dt(end)
    t_start = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, min(workers, 16))) as ex:
        plans = list(ex.map(lambda sk: _plan_one(*sk, market, t0, t1), [(s, k) for s in symbols for k in kinds]))
    jobs = [j for p, _ in plans for j in p]
    skipped = sum(s for _, s in plans)
    nfiles = sum(len(j["periods"]) for j in jobs)
    mb = round(sum(j["bytes"] for j in jobs) / 1e6, 1)
    if dry_run:
        by = {}
        for j in jobs:
            r = by.setdefault((j["sym"], j["kind"]), dict(symbol=j["sym"], kind=j["kind"], files=0, mb=0.0, first=j["month"], last=j["month"]))
            r["files"] += len(j["periods"]); r["mb"] = round(r["mb"] + j["bytes"] / 1e6, 1)
            r["first"], r["last"] = min(r["first"], j["month"]), max(r["last"], j["month"])
        print(f"dry run: {nfiles} files, {mb} MB to download, {skipped} already stored (nothing was downloaded)")
        return dict(files=nfiles, mb=mb, skipped=skipped, datasets=list(by.values()))
    prog, done, rows, failed, ok = progress or _auto_progress(), 0, 0, [], 0
    prog(0, max(nfiles, 1), "starting")
    ex = ThreadPoolExecutor(max_workers=max(1, min(workers, 16)))
    try:
        futs = {ex.submit(_run, j): j for j in jobs}
        for f in as_completed(futs):
            j = futs[f]
            try:
                rows += f.result()
                ok += len(j["periods"])
            except Exception as e:  # keep going: one bad month must not abort the whole pull
                failed.append(dict(symbol=j["sym"], kind=j["kind"], month=j["month"], error=str(e)[:300]))
            done += len(j["periods"])
            prog(done, max(nfiles, 1), f"{j['sym']} {j['kind']} {j['month']}")
    except BaseException:
        ex.shutdown(wait=False, cancel_futures=True)  # Stop / Ctrl+C: finished months are kept, nothing is half-written
        raise
    ex.shutdown(wait=True)
    if not jobs:
        prog(1, 1, "up to date")
    out = dict(files=ok, rows=rows, skipped=skipped, failed=failed, seconds=round(time.monotonic() - t_start, 1))
    print(f"pull: {out['files']} files, {rows:,} rows, {skipped} already stored, {len(failed)} failed, {out['seconds']}s")
    if failed and not out["files"]:
        raise DataError(f"every download failed (first error: {failed[0]['error']}). Run `qubit data doctor`; try a VPN/proxy "
                        "(HTTPS_PROXY), QUBIT_MIRROR=<base url>, or qb.data.import_csv(...)")
    return out


def update(symbols=None, workers=6, dry_run=False, progress=None) -> dict:
    """Fetch new months/days for every stored binance dataset (or only `symbols`), starting at each dataset's first stored month."""
    cat, groups = store.catalog().filter(pl.col("provider") == "binance"), {}
    if symbols is not None:
        cat = cat.filter(pl.col("symbol").is_in([symbols] if isinstance(symbols, str) else list(symbols)))
    for r in cat.iter_rows(named=True):
        groups.setdefault((r["market"], r["kind"], r["first"].strftime("%Y-%m")), []).append(r["symbol"])
    tot = dict(files=0, mb=0.0, rows=0, skipped=0, failed=[], datasets=[])
    for (mk, kd, first), syms in groups.items():
        r = pull(syms, "1m", mk, (kd,), start=first, workers=workers, dry_run=dry_run, progress=progress)
        for k in ("files", "mb", "rows", "skipped"):
            tot[k] = tot[k] + r.get(k, 0)
        tot["failed"] += r.get("failed", [])
        tot["datasets"] += r.get("datasets", [])
    return tot


def _months_of(market):
    def f(s):
        try:
            return sorted(bn.list_files(market, "klines", "monthly", s, "1m"))
        except (ValueError, DataError):  # one odd symbol must not abort the whole table
            return []
    return f


def symbols(market="spot", quote="USDT", include_delisted=True, exclude_leveraged=True, ranges=True, refresh=False) -> pl.DataFrame:
    """Symbols on data.binance.vision incl. delisted (24h cache): symbol, first_month, last_month, listed. With ranges=True (default;
    one 1m-listing request per symbol, ~1 min the first time) first/last_month are filled and listed = newest monthly file is recent
    (no monthly file yet = new listing, judged by daily files). ranges=False is fast but listed is null (unknown): the daily
    folder also keeps delisted symbols, so it cannot tell."""
    check(None, market)
    cp = store.root() / "_cache" / f"symbols-{market}-{quote or 'all'}.json"
    try:
        c = json.loads(cp.read_text("utf-8"))
        fresh = not refresh and time.time() - c["t"] < TTL and (c["ranges"] or not ranges)
    except (OSError, ValueError, KeyError):
        fresh = False
    if not fresh:
        allsym, active = bn.list_symbols(market), set(bn.list_symbols(market, freq="daily"))
        if quote:  # list ranges only for the symbols we will return
            allsym = [x for x in allsym if x.split("_")[0].endswith(quote)]
        rng, cut = {}, (datetime.now(store.UTC).replace(day=1) - timedelta(days=45)).strftime("%Y-%m")
        if ranges:
            print(f"listing {len(allsym)} symbols (first call only, cached 24h)...")
            with ThreadPoolExecutor(max_workers=8) as ex:
                for s, fs in zip(allsym, ex.map(_months_of(market), allsym)):
                    rng[s] = (fs[0], fs[-1]) if fs else (None, None)
        lst = lambda s: ((rng[s][1] >= cut) if rng[s][1] else (s in active)) if ranges else None
        c = dict(t=time.time(), ranges=ranges, rows=[[s, *rng.get(s, (None, None)), lst(s)] for s in allsym])
        cp.parent.mkdir(parents=True, exist_ok=True)
        tmp = cp.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(c), "utf-8")
        store._replace(tmp, cp)
    rows = c["rows"]
    if quote:
        rows = [r for r in rows if r[0].split("_")[0].endswith(quote)]
    if exclude_leveraged:
        bases = {r[0][:-len(quote)] for r in rows} if quote else set()
        rows = [r for r in rows if not (quote and re.search(r"(UP|DOWN|BULL|BEAR)$", r[0][:-len(quote)])
                                        and re.sub(r"(UP|DOWN|BULL|BEAR)$", "", r[0][:-len(quote)]) in bases)]
    if not include_delisted:
        rows = [r for r in rows if r[3] is not False]
    return pl.DataFrame(rows, schema={"symbol": pl.Utf8, "first_month": pl.Utf8, "last_month": pl.Utf8, "listed": pl.Boolean}, orient="row")


def doctor() -> list[tuple]:
    """Connectivity checks for data.binance.vision + the S3 listing: [(ok True|False|None, name, detail, fix)]. ok=None is a warning."""
    rows, mirror = [], os.environ.get("QUBIT_MIRROR")
    prox = {k: v for k, v in os.environ.items() if k.upper() in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY") and v}
    rows.append((None if prox else True, "proxy", ", ".join(f"{k}={v}" for k, v in prox.items()) or "none (direct)", ""))
    rows.append((True, "mirror", mirror or "off (QUBIT_MIRROR not set)", ""))
    hint = "Try a VPN/proxy (set HTTPS_PROXY), or a mirror (QUBIT_MIRROR=<base url>), or load files yourself with qb.data.import_csv(...)"
    for name, base in (("files", bn.base_url()), ("listing", bn.list_url())):
        host = urllib.parse.urlsplit(base).hostname
        try:
            t = time.monotonic()
            socket.getaddrinfo(host, None)
            rows.append((True, f"dns {host}", f"{(time.monotonic() - t) * 1000:.0f} ms", ""))
        except OSError as e:
            rows.append((False, f"dns {host}", str(e), hint))
            continue
        if base.startswith("https") and not prox:
            try:
                with socket.create_connection((host, 443), timeout=10) as raw, ssl.create_default_context().wrap_socket(raw, server_hostname=host) as s:
                    rows.append((True, f"tls {host}", s.version(), ""))
            except (OSError, ssl.SSLError) as e:
                rows.append((False, f"tls {host}", str(e), hint + ". Also check the system clock and antivirus HTTPS scanning"))
                continue
    try:
        url = bn.file_url("spot", "klines", "monthly", "BTCUSDT", "1m", "2020-01") + ".CHECKSUM"
        t = time.monotonic()
        with bn._opener(url).open(urllib.request.Request(url, method="HEAD"), timeout=20) as r:
            ms, date = (time.monotonic() - t) * 1000, r.headers.get("Date")
        rows.append((True, "files", f"HEAD {url.rsplit('/', 1)[-1]}: {ms:.0f} ms", ""))
        if date:
            skew = abs((parsedate_to_datetime(date) - datetime.now(store.UTC)).total_seconds())
            rows.append((skew < 300 or None, "clock", f"{skew:.0f} s off server time", "Sync your system clock (TLS and signatures need it)"))
    except Exception as e:
        rows.append((False, "files", str(e), hint))
    try:
        t = time.monotonic()
        n = len(bn.list_prefix("data/spot/monthly/klines/BTCUSDT/1m/", retries=1)[0])
        rows.append((n > 0, "listing", f"{n} keys, {(time.monotonic() - t) * 1000:.0f} ms" + ("" if n else " (empty: URL layout changed or mirror lacks listing)"), hint if not n else ""))
    except Exception as e:
        rows.append((False, "listing", str(e), hint))
    return rows
