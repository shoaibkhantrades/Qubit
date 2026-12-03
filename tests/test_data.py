"""Data layer tests, fully offline: a local http.server mimics data.binance.vision (S3 XML listing with marker pagination,
monthly + daily zips, .CHECKSUM, header/no-header CSV, ms/us timestamps, 404s). QUBIT_MIRROR points the code at it."""
import hashlib, io, json, subprocess, sys, threading, zipfile
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest

pl = pytest.importorskip("polars")
from qb.data import binance as bn, store  # noqa: E402
import qb  # noqa: E402

T0 = 1704067200000  # 2024-01-01T00:00:00Z
HDR = "open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore"
NS = "http://s3.amazonaws.com/doc/2006-03-01/"


def kcsv(t0, mins, header=False, us=False):
    rows = [HDR] if header else []
    for i in mins:
        t = (t0 + i * 60000) * (1000 if us else 1)
        rows.append(f"{t},{i + 1},{i + 2},{i},{i + 1.5},1,{t + 59999},2,3,0.5,1,0")
    return "\n".join(rows) + "\n"


def kkey(m, p, sym="BTCUSDT", freq="monthly", mk="spot"):
    return f"data/{mk}/{freq}/klines/{sym}/1m/{sym}-1m-{p}.zip"


class Srv:
    def __init__(self):
        self.files, self.hits, self.page, self.flaky = {}, Counter(), 1000, Counter()

    def add(self, key, csv, bad=False, nocheck=False):
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(key.rsplit("/", 1)[-1][:-4] + ".csv", csv)
        self.files[key] = b.getvalue()
        if not nocheck:
            sha = "0" * 64 if bad else hashlib.sha256(b.getvalue()).hexdigest()
            self.files[key + ".CHECKSUM"] = f"{sha}  {key.rsplit('/', 1)[-1]}\n".encode()


@pytest.fixture
def srv(tmp_path, monkeypatch):
    S = Srv()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def do_GET(self):
            u = urlsplit(self.path)
            S.hits[u.path.lstrip("/") or "/"] += 1
            if S.flaky[u.path.lstrip("/")] > 0:
                S.flaky[u.path.lstrip("/")] -= 1
                return self.send_error(500)
            if u.path == "/":
                q = parse_qs(u.query)
                pfx, marker = q.get("prefix", [""])[0], q.get("marker", [""])[0]
                ents, seen = [], set()
                for k in sorted(S.files):
                    if not k.startswith(pfx):
                        continue
                    rest = k[len(pfx):]
                    if "/" in rest:
                        cp = pfx + rest.split("/")[0] + "/"
                        if cp not in seen:
                            seen.add(cp), ents.append(("P", cp, 0))
                    else:
                        ents.append(("K", k, len(S.files[k])))
                ents = [e for e in ents if e[1] > marker]
                page = ents[:S.page]
                body = f'<?xml version="1.0"?><ListBucketResult xmlns="{NS}"><Prefix>{pfx}</Prefix><IsTruncated>{str(len(ents) > S.page).lower()}</IsTruncated>'
                if len(ents) > S.page:
                    body += f"<NextMarker>{page[-1][1]}</NextMarker>"
                for t, k, n in page:
                    body += f"<CommonPrefixes><Prefix>{k}</Prefix></CommonPrefixes>" if t == "P" else f"<Contents><Key>{k}</Key><Size>{n}</Size></Contents>"
                return self._ok(body.encode() + b"</ListBucketResult>")
            b = S.files.get(u.path.lstrip("/"))
            self._ok(b) if b is not None else self.send_error(404)

        def _ok(self, b):
            self.send_response(200)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setenv("QUBIT_MIRROR", f"http://127.0.0.1:{httpd.server_port}")
    monkeypatch.setenv("QUBIT_DATA", str(tmp_path / "data"))
    monkeypatch.delenv("QB_DATA_DIR", raising=False)
    monkeypatch.delenv("QB_RUN_DIR", raising=False)
    monkeypatch.setattr(bn, "_sleep", lambda s: S.hits.update({"slept": 1}) or None)
    yield S
    httpd.shutdown()


def ts_ms(df):
    return df["ts"].dt.epoch("ms").to_list()


# ---------------------------------------------------------------- parsing (no server)
def zipped(txt):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("a.csv", txt)
    return b.getvalue()


def test_parse_header_noheader_unsorted_dups_us():
    a = bn.parse_zip(zipped(kcsv(T0, [1, 0, 1], header=True)), "klines")  # unsorted + duplicate ts
    assert a["ts"].tolist() == [T0, T0 + 60000] and a["trades"].dtype.kind == "i" and "ignore" not in a and "close_time" not in a
    assert bn.parse_zip(zipped(kcsv(T0, [0, 1])), "klines")["ts"].tolist() == [T0, T0 + 60000]  # no header
    us = bn.parse_zip(zipped(kcsv(T0, [0, 1], us=True)), "klines")  # microseconds (spot 2025+) -> ms
    assert us["ts"].tolist() == [T0, T0 + 60000]


def test_parse_funding_header_driven_and_metrics_datetime_strings():
    f = bn.parse_zip(zipped("calc_time,funding_interval_hours,last_funding_rate\n1704067200000,8,0.0001\n"), "funding")
    assert f["funding_rate"].tolist() == [0.0001] and f["funding_interval_hours"].tolist() == [8]
    f = bn.parse_zip(zipped("calc_time,last_funding_rate\n1704067200000,0.0002\n"), "funding")  # older column set
    assert list(f) == ["ts", "funding_rate"]
    m = bn.parse_zip(zipped("create_time,symbol,sum_open_interest\n2024-01-01 00:05:00,BTCUSDT,100\n"), "metrics")
    assert m["ts"].tolist() == [T0 + 300000] and "symbol" not in m


def test_parse_rejects_bad_zip():
    for bad in (b"not a zip", zipped("")):
        with pytest.raises(Exception):
            bn.parse_zip(bad, "klines")
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("a.csv", "1,2"), z.writestr("b.csv", "1,2")
    with pytest.raises(bn.DataError, match="exactly 1"):
        bn.parse_zip(b.getvalue(), "klines")


def test_whitelist_and_traversal(srv):
    for kw in (dict(symbol="../etc"), dict(symbol="btcusdt"), dict(symbol="BTC/USDT"), dict(symbol="A\\B"), dict(symbol="BTCUSDT", market="x"),
               dict(symbol="BTCUSDT", kind="trades"), dict(symbol="BTCUSDT", interval="1x"), dict(symbol="BTCUSDT", period="2024-13")):
        with pytest.raises(ValueError):
            bn.check(**kw)
    for fn in (lambda: qb.load("../../x"), lambda: qb.pull("..\\x"), lambda: qb.data.remove("a/b")):
        with pytest.raises(ValueError):
            fn()
    assert bn.check("币安人生USDT") and bn.file_url("spot", "klines", "monthly", "币安人生USDT", "1m", "2024-01").isascii()  # CJK symbols exist
    with pytest.raises(ValueError):
        bn.check(symbol="BTCUSDT", market="spot", kind="funding")  # funding is futures only


# ---------------------------------------------------------------- listing, retry, checksum
def test_listing_pagination_symbols_and_files(srv):
    srv.page = 2
    for p in ("2024-01", "2024-02", "2024-03", "2024-04", "2024-05"):
        srv.add(kkey(0, p), kcsv(T0, [0]))
    srv.add(kkey(0, "2024-01", "ETHUSDT"), kcsv(T0, [0]))
    assert sorted(bn.list_files("spot", "klines", "monthly", "BTCUSDT", "1m")) == ["2024-01", "2024-02", "2024-03", "2024-04", "2024-05"]
    assert bn.list_symbols("spot") == ["BTCUSDT", "ETHUSDT"]
    assert srv.hits["/"] >= 4  # several pages were requested


def test_retry_with_backoff_then_success(srv):
    k = kkey(0, "2024-01")
    srv.add(k, kcsv(T0, [0, 1]))
    srv.flaky[k] = 2
    data, sha = bn.fetch_zip(bn.file_url("spot", "klines", "monthly", "BTCUSDT", "1m", "2024-01"))
    assert srv.hits[k] == 3 and srv.hits["slept"] and hashlib.sha256(data).hexdigest() == sha
    srv.flaky[k] = 99
    with pytest.raises(bn.DataError, match="network error"):
        bn.get(bn.base_url() + "/" + k, retries=2)


def test_checksum_mismatch_rejected_and_nothing_stored(srv):
    srv.add(kkey(0, "2024-01"), kcsv(T0, [0, 1]), bad=True)
    with pytest.raises(bn.DataError):
        qb.pull("BTCUSDT", start="2024-01", end="2024-01")
    assert not list(store.root().rglob("*.parquet")) and not list(store.root().rglob("_catalog.json"))
    srv.add(kkey(0, "2024-02"), kcsv(T0, [0]), nocheck=True)  # missing .CHECKSUM is also rejected
    with pytest.raises(bn.DataError):
        qb.pull("BTCUSDT", start="2024-02", end="2024-02")


# ---------------------------------------------------------------- pull / resume / partial / load
def test_dry_run_resume_and_404_month(srv):
    srv.add(kkey(0, "2024-01"), kcsv(T0, range(10)))
    srv.add(kkey(0, "2024-02"), kcsv(T0 + 31 * 86400000, range(5)))
    r = qb.pull("BTCUSDT", start="2024-01", end="2024-02", dry_run=True)
    assert r["files"] == 2 and r["mb"] >= 0 and r["datasets"][0]["first"] == "2024-01" and not list(store.root().rglob("*.parquet"))
    assert qb.pull("BTCUSDT", start="2024-01", end="2024-02")["rows"] == 15
    n, lists = srv.hits[kkey(0, "2024-01")], srv.hits["/"]
    r = qb.pull("BTCUSDT", start="2024-01", end="2024-02")  # resume: nothing re-downloaded, and no listing request either
    assert r["files"] == 0 and r["skipped"] == 2 and srv.hits[kkey(0, "2024-01")] == n and srv.hits["/"] == lists
    srv.add(kkey(0, "2024-03"), kcsv(T0, [0]))  # listed, then vanishes -> one failure, the rest is fine
    del srv.files[kkey(0, "2024-03")]
    srv.add(kkey(0, "2024-04"), kcsv(T0 + 91 * 86400000, [0]))
    srv.files[kkey(0, "2024-03")] = b"x"  # listed but corrupt
    r = qb.pull("BTCUSDT", start="2024-03", end="2024-04")
    assert len(r["failed"]) == 1 and r["failed"][0]["month"] == "2024-03" and r["files"] == 1


def test_partial_month_from_daily_then_monthly_replaces(srv):
    d1, d2 = T0 + 31 * 86400000, T0 + 32 * 86400000  # 2024-02-01, 2024-02-02
    srv.add(kkey(0, "2024-02-01", freq="daily"), kcsv(d1, [0, 1]))
    srv.add(kkey(0, "2024-02-02", freq="daily"), kcsv(d2, [0]))
    qb.pull("BTCUSDT", start="2024-02", end="2024-02")
    c = qb.data.catalog().row(0, named=True)
    assert c["rows"] == 3 and c["partial"] is True
    srv.add(kkey(0, "2024-02-03", freq="daily"), kcsv(d2 + 86400000, [0]))
    assert qb.pull("BTCUSDT", start="2024-02", end="2024-02")["rows"] == 1  # only the new day is fetched, merged
    assert qb.data.catalog()["rows"][0] == 4
    srv.add(kkey(0, "2024-02"), kcsv(d1, range(10)))  # monthly zip published -> replaces the partial file
    qb.pull("BTCUSDT", start="2024-02", end="2024-02")
    c = qb.data.catalog().row(0, named=True)
    assert c["rows"] == 10 and c["partial"] is False and qb.data.verify()["ok"].all()


def test_load_prunes_files_trims_range_and_us_timestamps(srv, monkeypatch):
    srv.add(kkey(0, "2024-01"), kcsv(T0, range(10), header=True))
    srv.add(kkey(0, "2024-02"), kcsv(T0 + 31 * 86400000, range(10), header=True))
    srv.add(kkey(0, "2025-01"), kcsv(1735689600000, range(10), us=True))  # microsecond era
    qb.pull("BTCUSDT", start="2024-01", end="2025-01")
    seen = []
    orig = pl.scan_parquet
    monkeypatch.setattr(store.pl, "scan_parquet", lambda p, *a, **k: (seen.append(Path(p).name), orig(p, *a, **k))[1])
    df = qb.load("BTCUSDT", start="2024-02-01 00:03", end="2024-02-01 00:06")
    assert seen == ["2024-02.parquet"] and ts_ms(df) == [T0 + 31 * 86400000 + i * 60000 for i in (3, 4, 5)]  # start incl, end excl
    assert str(df.schema["ts"]) == "Datetime(time_unit='ms', time_zone='UTC')" and df["ts"].is_sorted()
    assert qb.load("BTCUSDT", start="2025-01")["ts"][0].timestamp() == 1735689600  # us -> ms normalised
    assert qb.load("BTCUSDT", columns=["close"], lazy=True).collect().columns == ["ts", "close"]
    with pytest.raises(bn.DataError):
        qb.load("ETHUSDT")


def test_load_derives_intervals_gaps_catalog_fill(srv):
    mins = [0, 1, 2, 4, 5, 6, 12]  # minutes 3 and 7..11 are missing
    srv.add(kkey(0, "2024-01"), kcsv(T0, mins))
    qb.pull("BTCUSDT", start="2024-01", end="2024-01")
    h = qb.load("BTCUSDT", "5m")
    assert ts_ms(h) == [T0, T0 + 300000, T0 + 600000]
    r = h.row(0, named=True)  # window 0: minutes 0,1,2,4 (3 missing, not fabricated)
    assert (r["open"], r["high"], r["low"], r["close"], r["volume"], r["trades"]) == (1, 6.0, 0, 5.5, 4, 12)
    g = qb.data.gaps("BTCUSDT")
    assert g["missing"].to_list() == [1, 5] and g["gap_start"][0].timestamp() == (T0 + 180000) / 1000
    c = qb.data.catalog().row(0, named=True)
    assert (c["rows"], c["gaps"], c["interval"], c["market"]) == (7, 6, "1m", "spot")
    f = qb.load("BTCUSDT", end="2024-01-01 00:13", fill="ffill")
    assert f.height == 13 and f["volume"][3] == 0 and f["open"][3] == f["close"][3] == f["close"][2]


def test_futures_funding_and_metrics_kinds(srv):
    srv.add("data/futures/um/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate-2024-01.zip",
            "calc_time,funding_interval_hours,last_funding_rate\n1704096000000,8,0.0001\n1704124800000,8,-0.0002\n")
    srv.add("data/futures/um/daily/metrics/BTCUSDT/BTCUSDT-metrics-2024-01-01.zip",
            "create_time,symbol,sum_open_interest,sum_open_interest_value\n2024-01-01 00:05:00,BTCUSDT,10,500\n")
    qb.pull("BTCUSDT", market="um", kinds=("funding", "metrics"), start="2024-01", end="2024-01")
    f = qb.load("BTCUSDT", market="um", kind="funding")
    assert f["funding_rate"].to_list() == [0.0001, -0.0002] and "funding_interval_hours" in f.columns
    m = qb.load("BTCUSDT", market="um", kind="metrics")
    assert m["sum_open_interest"].to_list() == [10.0] and ts_ms(m) == [T0 + 300000]
    assert set(qb.data.catalog()["kind"]) == {"funding", "metrics"}


# ---------------------------------------------------------------- resample, verify, import, sql, misc
def test_resample_hand_computed_and_ffill():
    ms = np.array([0, 1, 2, 4, 5]) * 60000 + T0
    df = store.frame(dict(ts=ms, open=[10., 11, 12, 9, 8], high=[12., 13, 12, 10, 14], low=[9., 10, 8, 7, 8],
                          close=[11., 12, 9, 8, 13], volume=[1., 2, 3, 4, 5]))
    r = qb.data.resample(df, "5m")
    assert r.rows() == [(r["ts"][0], 10.0, 13.0, 7.0, 8.0, 10.0), (r["ts"][1], 8.0, 14.0, 8.0, 13.0, 5.0)]
    f = qb.data.resample(df, "1m", fill="ffill")
    assert f.height == 6 and f.row(3)[1:] == (9.0, 9.0, 9.0, 9.0, 0.0)
    assert qb.data.resample(df.lazy(), "5m").collect().height == 2


def test_verify_detects_corruption_and_ohlc_anomaly(srv):
    bad = kcsv(T0, [0, 1]).replace(",1,2,0,1.5,1,", ",1,0.5,0,1.5,1,", 1)  # first bar: high 0.5 < open/close
    srv.add(kkey(0, "2024-01"), bad)
    qb.pull("BTCUSDT", start="2024-01", end="2024-01")
    v = qb.data.verify()
    assert qb.data.catalog().height == 1 and "OHLC" in v["problem"][0] and qb.load("BTCUSDT").height == 2  # reported, never altered
    p = next(store.root().rglob("2024-01.parquet"))
    p.write_bytes(p.read_bytes()[:-20] + b"x" * 20)
    assert "sha256" in qb.data.verify()["problem"][0] or "unreadable" in qb.data.verify()["problem"][0]


def test_import_csv_sql_remove_synthetic(tmp_path, srv):
    csv = tmp_path / "x.csv"
    csv.write_text("timestamp,Open,High,Low,Close,Volume\n2024-01-01 00:00:00,1,2,0.5,1.5,10\n2024-01-01 00:01:00,1.5,2,1,1.8,5\n", "utf-8")
    assert qb.data.import_csv(csv, "ABCUSDT") == {"rows": 2, "months": 1}
    df = qb.load("ABCUSDT")
    assert ts_ms(df) == [T0, T0 + 60000] and df["close"].to_list() == [1.5, 1.8]
    s = qb.sql("select count(*) as n, max(close) as hi from abcusdt_1m")
    assert s.row(0) == (2, 1.8) and qb.sql("select sum(x) as s from t", t=pl.DataFrame({"x": [1, 2]}))["s"][0] == 3
    assert qb.data.remove("ABCUSDT") == 1 and qb.data.catalog().is_empty()
    sy = qb.data.synthetic(500, seed=3, freq="1h")
    assert sy.height == 500 and sy["ts"].is_sorted() and (sy["high"] >= sy[["open", "close"]].max_horizontal()).all() \
        and (sy["low"] <= sy[["open", "close"]].min_horizontal()).all() and sy.equals(qb.data.synthetic(500, seed=3, freq="1h"))


def test_symbols_table_filters_leveraged_and_listed_flag(srv):
    from datetime import datetime, timedelta, timezone
    prev = (datetime.now(timezone.utc).replace(day=1) - timedelta(days=1)).strftime("%Y-%m")
    for s in ("BTCUSDT", "BTCUPUSDT", "JUPUSDT", "ETHBTC", "OLDUSDT"):
        srv.add(kkey(0, "2024-01" if s in ("OLDUSDT", "ETHBTC") else prev, s), kcsv(T0, [0]))
        srv.add(kkey(0, "2024-01-01", s, "daily"), kcsv(T0, [0]))  # daily folders keep delisted symbols too
    t = qb.data.symbols()
    assert t["symbol"].to_list() == ["BTCUSDT", "JUPUSDT", "OLDUSDT"]  # leveraged BTCUP out, JUP (base ends in UP) kept, ETHBTC not USDT
    assert t["listed"].to_list() == [True, True, False] and t["first_month"][0] == prev and t["last_month"][2] == "2024-01"
    assert qb.data.symbols(include_delisted=False)["symbol"].to_list() == ["BTCUSDT", "JUPUSDT"]
    assert qb.data.symbols(ranges=False)["listed"].to_list() == [True, True, False]  # fresh cache with ranges is reused


def test_qb_outside_qubit_is_lazy_and_works(tmp_path):
    root = Path(__file__).resolve().parent.parent
    code = "import sys, qb\nassert 'polars' not in sys.modules\nd = qb.data.synthetic(20)\nassert d.height == 20\nqb.progress(1, 4)\nprint(qb.data.root())"
    r = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, env={**__import__("os").environ, "QUBIT_DATA": str(tmp_path), "PYTHONPATH": str(root)})
    assert r.returncode == 0, r.stderr
    assert "25%" in r.stdout and str(tmp_path) in r.stdout


def test_plot_spec_accepts_polars_series(srv):
    import importlib, json
    show = importlib.import_module("qb.show")  # `qb.show` the attribute is the show() function
    df = qb.data.synthetic(50, freq="1h")
    spec = show._json(show._poly({"data": [{"type": "candlestick", "x": df["ts"], "open": df["open"], "close": [df["close"]]}]}))
    out = json.loads(json.dumps(spec, allow_nan=False))
    assert len(out["data"][0]["x"]) == 50 and out["data"][0]["x"][0].startswith("2020-01-01") and out["data"][0]["open"][0] == df["open"][0]
