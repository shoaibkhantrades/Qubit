"""Phase 4b: qb.study (daily, by, bucket, crosstab, event, relation, seasonality, across) with planted effects + views/qb.show integration. No network."""
import datetime as dt
import json
import sys

import numpy as np
import polars as pl
import pytest

import qb
from qb import study as sd

approx = pytest.approx


@pytest.fixture()
def rd(tmp_path, monkeypatch):
    monkeypatch.setenv("QB_RUN_DIR", str(tmp_path))
    monkeypatch.setattr(sys.modules["qb.show"], "_n", iter(range(1, 10**6)))
    return tmp_path


items = lambda d: [json.loads(x) for x in (d / "items.jsonl").read_text("utf-8").splitlines()]


def hourly(days, seed, drift_hour=None, drift=0.0, sd_=0.01):
    ts = pl.datetime_range(dt.datetime(2022, 1, 1), dt.datetime(2022, 1, 1) + dt.timedelta(hours=24 * days - 1), "1h", eager=True, time_zone="UTC")
    r = np.random.default_rng(seed).normal(0, sd_, len(ts))
    if drift_hour is not None:
        r[ts.dt.hour().to_numpy() == drift_hour] += drift
    return pl.DataFrame({"ts": ts, "ret": r})


def test_daily_hand_built_two_days():
    ts = [dt.datetime(2024, 1, 1, h) for h in (0, 6, 12, 18)] + [dt.datetime(2024, 1, 2, h) for h in (0, 6, 12, 18)]
    o = [100.0, 101, 99, 102, 103, 104, 103, 100]
    c = [101.0, 99, 102, 103, 104, 103, 100, 98]
    df = pl.DataFrame({"ts": ts, "open": o, "high": [max(a, b) + 1.0 for a, b in zip(o, c)], "low": [min(a, b) - 1.0 for a, b in zip(o, c)], "close": c, "volume": [1.0] * 8}).with_columns(pl.col("ts").dt.replace_time_zone("UTC"))
    d = sd.daily(df, open_range=1)
    assert d["date"].to_list() == [dt.date(2024, 1, 1), dt.date(2024, 1, 2)] and d["bars"].to_list() == [4, 4]
    assert d["open"].to_list() == [100, 103] and d["close"].to_list() == [103, 98] and d["high"].to_list() == [104, 105] and d["low"].to_list() == [98, 97]
    assert d["ret"].to_list() == approx([0.03, 98 / 103 - 1]) and d["ret_cc"][1] == approx(98 / 103 - 1) and d["ret_cc"][0] is None
    assert d["or_ret"].to_list() == approx([0.01, 1 / 103]) and d["or_dir"].to_list() == [1, 1] and d["rest_ret"].to_list() == approx([103 / 101 - 1, 98 / 104 - 1])
    assert d["rest_dir"].to_list() == [1, -1] and d["dir"].to_list() == [1, -1] and d["last_ts"][0].hour == 18 and d["volume"].to_list() == [4, 4]
    w = sd.daily(df, open_range="00:00-12:00")  # first two bars of each day
    assert w["or_bars"].to_list() == [2, 2] and w["or_close"].to_list() == [99, 103] and w["or_high"][0] == 102 and w["or_end"][0].hour == 6
    k = sd.daily(df, tz="Asia/Dhaka", open_range=1)  # UTC+6: the 18:00 UTC bar belongs to the next local day
    assert k["bars"].to_list() == [3, 4, 1] and k["open"][1] == 102
    with pytest.raises(ValueError):
        sd.daily(df, open_range="9 to 5")


def test_by_detects_planted_hour():
    df = hourly(400, 1, drift_hour=14, drift=0.004)
    b = sd.by(df, "hour")
    t = b.table.sort("p")
    assert t["hour"][0] == 14 and t["p"][0] < 1e-6 and t["q"][0] < 0.001 and t["ci_lo"][0] > 0
    assert t["ci_lo"][0] < 0.004 < t["ci_hi"][0] and int((b.table["q"] < 0.05).sum()) <= 2
    r = sd.by(df, "hour", vs="rest").table.sort("p")
    assert r["hour"][0] == 14 and r["p"][0] < 1e-6
    two = sd.by(df, ["weekday", "hour"])
    assert two.table.height == 7 * 24 and set(two.table.columns) >= {"weekday", "hour", "n", "mean", "t", "p", "q", "ci_lo", "ci_hi", "p_hit", "skew", "hit"}
    assert b.summary()["best"] == "14" and b.summary()["sig_q05"] >= 1 and "24 groups" in repr(b)


def test_by_no_effect_false_positive_rate():
    """No effect: p-values ~ uniform; share below 0.05 ~ 5%. 120 data sets x 24 hours = 2880 tests."""
    p = np.concatenate([sd.by(hourly(60, s), "hour").table["p"].to_numpy() for s in range(120)])
    assert 0.035 < (p < 0.05).mean() < 0.065
    h = np.histogram(p, bins=10, range=(0, 1))[0] / len(p)
    assert h.min() > 0.07 and h.max() < 0.13


def test_by_value_from_close_and_keys():
    df = qb.data.synthetic(24 * 30, seed=2, freq="1h")
    b = sd.by(df, "session")  # value "ret" computed from close; session from UTC hours
    assert set(b.table["session"]) == {"asia", "europe", "us", "late"} and b.base["n"] == df.height - 1
    e = sd.by(df.with_columns(qb.ta.returns()), pl.col("ts").dt.hour().alias("h"), value="ret")
    assert e.keys == ["h"] and e.table.height == 24
    with pytest.raises(ValueError):
        sd.by(df, "nonsense")


def test_bucket_full_and_expanding():
    x = pl.DataFrame({"x": [5.0, 1, 4, 2, 3, None, 10, 0]})
    f = x.with_columns(sd.bucket("x", 2))["x_q2"].to_list()
    assert f == [2, 1, 2, 1, 1, None, 2, 1]
    a = np.random.default_rng(0).normal(size=3000)
    e = pl.DataFrame({"x": a}).with_columns(sd.bucket("x", 4, expanding=True, min_periods=50))["x_q4"].to_numpy()
    brute = [None if i < 50 else min(int((a[:i] <= a[i]).mean() * 4), 3) + 1 for i in range(3000)]
    assert [None if v != v else int(v) for v in e] == brute  # equals a brute-force past-only rank (chunk boundaries at 1024 included)
    head = pl.DataFrame({"x": a[:1500]}).with_columns(sd.bucket("x", 4, expanding=True, min_periods=50))["x_q4"].to_numpy()
    assert np.array_equal(np.nan_to_num(head, nan=-1), np.nan_to_num(e[:1500], nan=-1))  # no look-ahead


def test_crosstab_independent_vs_planted():
    rng = np.random.default_rng(5)
    n = 2000
    a = rng.choice([-1, 1], n)
    date = pl.date_range(dt.date(2018, 1, 1), dt.date(2018, 1, 1) + dt.timedelta(days=n - 1), eager=True)
    ind = sd.crosstab(pl.DataFrame({"date": date, "a": a, "b": rng.choice([-1, 1], n)}), "a", "b")
    assert ind.chi2.p > 0.01 and ind.cells["lift"].to_numpy() == approx(1, abs=0.1)
    b = np.where(rng.random(n) < 0.6, a, -a)  # P(b = a) = 0.6
    dep = sd.crosstab(pl.DataFrame({"date": date, "a": a, "b": b}), "a", "b")
    c = dep.cells.filter(pl.col("a") == pl.col("b"))
    assert dep.chi2.p < 1e-10 and (c["share"].to_numpy() == approx(0.6, abs=0.04)) and (c["q"] < 1e-4).all()
    assert dep.counts["total"].sum() == n and dep.consistency["share_beat"].min() >= 0.8  # 6 years, every one should beat base
    assert set(dep.stability["period"]) == {str(y) for y in range(2018, 2024)} and (dep.stability.filter(pl.col("n") >= 100)["diff"] > 0).all()
    assert dep.chi2.chi2 == approx(qb.stats.chi2_test(np.array([[((a == i) & (b == j)).sum() for j in (-1, 1)] for i in (-1, 1)])).chi2)


def walk(n, seed, events, drift=0.0, hold=5):
    r = np.random.default_rng(seed).normal(0, 0.002, n)
    for i in events:
        r[i + 1:i + 1 + hold] += drift / hold  # returns of bars after the event bar
    ts = pl.datetime_range(dt.datetime(2023, 1, 1), dt.datetime(2023, 1, 1) + dt.timedelta(hours=n - 1), "1h", eager=True, time_zone="UTC")
    return pl.DataFrame({"ts": ts, "close": 100 * np.exp(np.cumsum(r))})


def test_event_detects_planted_drift_and_min_gap():
    ev = np.arange(50, 19_000, 97)
    df = walk(20_000, 3, ev, drift=0.005).with_columns(e=pl.int_range(pl.len()).is_in(ev.tolist()))
    e = sd.event(df, "e", horizons=[1, 5, 20])
    h = {r["h"]: r for r in e.horizons.iter_rows(named=True)}
    assert e.events.height == len(ev) and h[5]["p"] < 1e-10 and h[5]["ci_lo"] < 0.005 < h[5]["ci_hi"] and h[5]["overlap"] == 0
    assert h[1]["excess"] == approx(np.expm1(0.001), abs=4e-4) and h[5]["hit"] > h[5]["base_hit"] and e.path["offset"].max() == 20
    assert e.horizons["n"].to_list() == [len(ev)] * 3 and abs(sd.event(df, "e", horizons=[5], side=-1).horizons["excess"][0] + h[5]["excess"]) < 1e-3
    null = sd.event(walk(20_000, 4, []).with_columns(e=pl.int_range(pl.len()).is_in(ev.tolist())), "e", horizons=[5])
    assert null.horizons["p"][0] > 0.01  # nothing planted -> nothing found (seeded)
    dense = df.with_columns(e=pl.int_range(pl.len()) % 2 == 0)  # every other bar: overlapping windows
    d = sd.event(dense, "e", horizons=[1, 10])
    assert d.horizons["overlap"][1] == 1.0 and any("CAUTION overlapping" in s for s in d.notes)
    g = sd.event(dense, "e", horizons=[1, 10], min_gap=10)
    assert np.diff(g.events["ts"].dt.epoch("ms").to_numpy()).min() >= 10 * 3_600_000 and g.horizons["overlap"].max() == 0 and g.n_raw == 10_000


def test_event_matched_baseline_removes_seasonality():
    df = hourly(300, 9, drift_hour=10, drift=0.003).with_columns(close=100 * (1 + pl.col("ret")).cum_prod())
    ev = (pl.col("ts").dt.hour() == 9)  # event at 09:00 close: the next bar (10:00) carries the seasonal drift, not the event
    a, m = sd.event(df, ev, horizons=[1]), sd.event(df, ev, horizons=[1], baseline="matched")
    assert a.horizons["p"][0] < 1e-4 and m.horizons["excess"][0] == approx(0, abs=1e-12)


def test_relation_and_seasonality():
    rng = np.random.default_rng(2)
    x = rng.normal(size=3000)
    r = sd.relation(pl.DataFrame({"x": x, "y": 0.1 * x + rng.normal(size=3000)}), "x", "y")
    assert r.ols.slope == approx(0.1, abs=0.04) and r.pearson.p < 1e-4 and r.bins.height == 10 and r.bins["mean"][9] > r.bins["mean"][0] and r.sample.height == 3000
    s = sd.seasonality(hourly(100, 1, drift_hour=3, drift=0.005))
    assert list(s._parts) == ["hour", "weekday_hour", "weekday", "month", "dom"] and s["hour"].table.sort("p")["hour"][0] == 3


def test_across_isolates_errors():
    df = qb.data.synthetic(500, seed=1, freq="1h")

    def load(s):
        if s == "BAD":
            raise FileNotFoundError("nothing stored")
        return df

    def fn(d):
        if d.height < 0:
            raise AssertionError
        return {"mean": float(d["close"].mean()), "n": d.height}

    a = qb.across(["A", "BAD", "C"], fn, loader=load, progress=False, workers=2)
    t = a.table
    assert t["symbol"].to_list() == ["A", "BAD", "C"] and t["error"][1].startswith("FileNotFoundError") and t["mean"][0] == approx(df["close"].mean())
    assert a.metric == "mean" and a.errors.height == 1 and t["rows"][2] == 500
    b = qb.across(["X"], lambda d: sd.by(d, "hour"), loader=load, progress=False)
    assert b.table["groups"][0] == 24 and qb.across(["X"], lambda d: 1 / 0, loader=load, progress=False).table["error"][0].startswith("ZeroDivisionError")
    bt = qb.across(["X"], lambda d: qb.backtest(d, position=1.0), loader=load, progress=False)
    assert "sharpe" in bt.table.columns and bt.metric == "sharpe"


def test_views_gating_and_show(rd):
    df = hourly(40, 1)
    qb.show(sd.by(df, "hour"), title="H")
    it = items(rd)
    assert [i["kind"] for i in it] == ["plot", "table", "text"] and [i["id"] for i in it] == ["study_by.chart", "study_by.table", "study_by.notes"]
    assert it[0]["title"] == "H | Mean by group" and "error_y" in json.loads((rd / "data" / it[0]["file"].split("/")[-1]).read_text())["data"][0]
    one = sd.crosstab(pl.DataFrame({"date": [dt.date(2024, 1, d) for d in range(1, 29)], "a": [1, -1] * 14, "b": [1, 1, -1, -1] * 7}), "a", "b")
    names = [v["name"] for v in one.views() if v["shown"]]
    assert "stability" not in names and "matrix" in names  # one year only: stability views gated
    n0 = len(items(rd))
    one.show(prefix="x:")
    new = items(rd)[n0:]
    assert new[-1]["title"] == "Not shown" and "periods" in new[-1]["text"]
    ev = sd.event(walk(3000, 1, []).with_columns(e=pl.int_range(pl.len()) % 50 == 0), "e", horizons=[1, 5])
    assert {v["tab"] for v in ev.views() if v["shown"]} == {"Overview", "Distribution"}
    n0 = len(items(rd))
    sd.seasonality(df).show()
    assert {i["tab"] for i in items(rd)[n0:]} == {"Hour", "Weekday x hour", "Weekday", "Month", "Day of month"}
    qb.show(qb.stats.t_test([1, 2, 3]), title="t")
    assert items(rd)[-1]["kind"] == "metrics" and any(m["label"] == "p" for m in items(rd)[-1]["metrics"])
