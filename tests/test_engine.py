"""qb.engine: equivalence with qb.backtest (no stops), hand-computed SL/TP/trail/latch/max_hold bars, costs, streaming metrics == qb.perf.
Runs in whatever mode is active (QB_NOJIT=1 = pure Python; otherwise numba when installed)."""
import numpy as np
import pytest
from bars import make, ohlc

pl = pytest.importorskip("polars")
import qb  # noqa: E402
from qb import engine, jit, nb  # noqa: E402


def sim(df, pos, **kw):
    pos = np.asarray(pos, float)
    kw.setdefault("bps", 0.0)
    risk = (kw.pop("sl", 0), kw.pop("tp", 0), kw.pop("trail", 0), kw.pop("mh", 0))
    return engine.simulate(lambda o, h, l, c, v, ts: pos, 0, engine.arrays(df), (), risk, **kw)


def rand_pos(n, seed=0):
    r = np.random.default_rng(seed)
    return np.repeat(r.choice([-1, -0.5, 0, 0, 0.5, 1.0], n // 7 + 1), 7)[:n]


@pytest.mark.parametrize("sizing", ["compound", "fixed"])
@pytest.mark.parametrize("delay", [1, 2])
def test_equals_backtest_without_stops(sizing, delay):
    df, pos = make(1500, 3), rand_pos(1500, 5)
    bt = qb.backtest(df, position=pos, price="open", delay=delay, fee_bps=4, slippage_bps=1, sizing=sizing)
    r = engine.simulate(lambda o, h, l, c, v, ts: pos, 0, engine.arrays(df), (), delay=delay, bps=5.0, fixed=sizing == "fixed")
    assert np.allclose(r["ret"], bt.returns["ret"].to_numpy(), atol=1e-12)
    assert np.allclose(r["x"], bt.position["position"].to_numpy())
    t = bt.trades
    assert len(r["trades"]) == t.height
    assert np.allclose(r["trades"][:, 6], t["ret"].to_numpy(), atol=1e-10) and np.allclose(r["trades"][:, 5], t["fee"].to_numpy(), atol=1e-12)
    assert np.allclose(r["trades"][:, 3], t["entry_px"].to_numpy()) and np.allclose(r["trades"][:, 4], t["exit_px"].to_numpy())
    assert r["costs"] == pytest.approx(bt.costs["costs"], abs=1e-12) and r["gross"] == pytest.approx(bt.costs["gross"], abs=1e-12)


def test_cost_equals_turnover_times_bps():
    df, pos = make(800, 2), rand_pos(800, 1)
    r = sim(df, pos, bps=7.0, lev=2.0)
    x = r["x"]
    assert r["costs"] == pytest.approx(7e-4 * 2.0 * np.abs(np.diff(np.r_[0.0, x])).sum(), rel=1e-12)


def test_daily_metrics_equal_qb_perf_on_daily_returns():
    df, pos = make(2400, 4), rand_pos(2400, 2)
    r = engine.simulate(lambda o, h, l, c, v, ts: pos, 0, engine.arrays(df), (), (0.03, 0.05, 0.0, 0), bps=5.0)
    d = pl.DataFrame({"ts": df["ts"], "ret": r["ret"]}).group_by(pl.col("ts").dt.truncate("1d"), maintain_order=True).agg(((pl.col("ret") + 1).product() - 1)).sort("ts")
    assert d.height == len(r["daily"]) and np.allclose(d["ret"].to_numpy(), r["daily"], atol=1e-12)
    m, p = r["metrics"], qb.perf(d).metrics
    for k in ("total_return", "cagr", "vol", "sharpe", "sortino", "max_dd", "calmar"):
        assert m[k] == pytest.approx(p[k], rel=1e-9, abs=1e-12), k
    tr = r["trades"][:, 6]
    assert m["n_trades"] == len(tr) and m["win_rate"] == pytest.approx((tr > 0).mean()) and m["avg_trade"] == pytest.approx(tr.mean())
    assert m["profit_factor"] == pytest.approx(tr[tr > 0].sum() / -tr[tr < 0].sum()) and m["exposure"] == pytest.approx((np.abs(r["x"][:-1]) > 0).sum() / 2400)
    assert m["turnover"] == pytest.approx(np.abs(np.diff(np.r_[0.0, r["x"]])).sum() / (len(d) / 365), rel=0.2)  # stops add exits, so only roughly


FLAT = [100.0] * 8


def bars_with(**kv):  # o/h/l of 8 flat bars with overrides {bar: (o, h, l)}
    o, h, l = list(FLAT), list(FLAT), list(FLAT)
    for k, (a, b, c) in kv.items():
        o[int(k[1:])], h[int(k[1:])], l[int(k[1:])] = a, b, c
    return ohlc(o, h, l)


def test_stop_loss_fills_at_the_level_and_latches():
    r = sim(bars_with(b1=(100, 101, 97)), np.ones(8), sl=0.02)
    assert r["ret"][2] == pytest.approx(-0.02) and abs(r["ret"][3:]).sum() == 0 and abs(r["ret"][:2]).sum() == 0
    assert r["x"].tolist() == [0, 1, 0, 0, 0, 0, 0, 0]  # stopped during candle 1 (flat from open 2); target stays +1 but the latch keeps it flat
    t = r["trades"]
    assert len(t) == 1 and t[0, 4] == pytest.approx(98) and t[0, 6] == pytest.approx(-0.02) and t[0, 0] == 1 and t[0, 1] == 1


def test_take_profit_and_sl_first_when_both_hit_same_bar():
    assert sim(bars_with(b1=(100, 104, 99.5)), np.ones(8), tp=0.03)["ret"][2] == pytest.approx(0.03)
    assert sim(bars_with(b1=(100, 104, 97)), np.ones(8), sl=0.02, tp=0.03)["ret"][2] == pytest.approx(-0.02)  # conservative: SL first


def test_short_stop_and_target():
    assert sim(bars_with(b1=(100, 103, 99)), -np.ones(8), sl=0.02)["ret"][2] == pytest.approx(-0.02)
    assert sim(bars_with(b1=(100, 100.5, 96)), -np.ones(8), tp=0.03)["ret"][2] == pytest.approx(0.03)


def test_gap_through_stop_fills_at_the_open():
    o = [100, 100, 97, 97, 97, 97, 97, 97]
    df = ohlc(o, [100, 100.5, 97, 97, 97, 97, 97, 97], [100, 99.5, 97, 97, 97, 97, 97, 97])
    r = engine.simulate(lambda *a: np.ones(8), 0, engine.arrays(df), (), (0.02, 0, 0, 0), bps=0.0)
    assert r["ret"][2] == pytest.approx(-0.03) and r["ret"][3] == 0  # the gap loss is booked on the way in, the stop adds nothing
    assert r["trades"][0, 4] == 97 and r["trades"][0, 6] == pytest.approx(-0.03)


def test_trailing_stop_worst_case_path():
    o, h, l = [100, 100, 101, 108, 100, 100, 100, 100], [100, 102, 110, 108.5, 100, 100, 100, 100], [100, 99.9, 105.5, 103, 100, 100, 100, 100]
    r = engine.simulate(lambda *a: np.ones(8), 0, engine.arrays(ohlc(o, h, l)), (), (0, 0, 0.05, 0), bps=0.0)
    assert r["trades"][0, 4] == pytest.approx(104.5) and r["trades"][0, 6] == pytest.approx(0.045)
    assert r["ret"][4] == pytest.approx(104.5 / 108 - 1)
    # the trail is raised by the candle's own high first (worst case): +10% high then 100.0 low stops out at 104.5
    r2 = sim(bars_with(b1=(100, 110, 100)), np.ones(8), trail=0.05)
    assert r2["ret"][2] == pytest.approx(0.045)


def test_latch_clears_on_flat_or_flip():
    pos = [1, 1, 1, 0, 1, 1, 1, 1]
    r = sim(bars_with(b1=(100, 101, 97)), pos, sl=0.02)
    assert r["x"].tolist() == [0, 1, 0, 0, 0, 1, 1, 1]  # stopped, flat while the target is +1, target 0 clears the latch, +1 again enters
    r = sim(bars_with(b1=(100, 101, 97)), [1, 1, 1, -1, -1, -1, -1, -1], sl=0.02)
    assert r["x"].tolist() == [0, 1, 0, 0, -1, -1, -1, -1]  # the opposite sign is not latched: it enters at once


def test_max_hold():
    r = sim(bars_with(), np.ones(8), mh=2)
    assert r["x"].tolist() == [0, 1, 1, 0, 0, 0, 0, 0]  # entered at open 1, held candles 1 and 2, left at open 3, latched
    r = sim(bars_with(), [1, 1, 1, 1, 0, 1, 1, 1], mh=2)
    assert r["x"].tolist() == [0, 1, 1, 0, 0, 0, 1, 1]  # target 0 at bar 4 clears the latch, +1 again -> re-enter at open 6
    assert r["trades"].shape[0] == 2


def test_nan_and_out_of_range_positions_are_sanitised():
    r = sim(bars_with(), [np.nan, 3.0, 3.0, -9.0, 0, 0, 0, 0])
    assert r["x"].tolist() == [0, 0, 1, 1, -1, 0, 0, 0]


def test_jit_equals_python_mode_when_numba_present():
    if not jit.HAVE:
        pytest.skip("numba not active (QB_NOJIT or not installed): JIT == Python equivalence not testable here")
    df = make(1200, 9)

    def k(o, h, l, c, v, ts, a, b):
        f, s = nb.sma(c, a), nb.sma(c, b)
        return np.where(f > s, 1.0, -1.0)
    kj = jit.njit(k)
    arr = engine.arrays(df)
    a = engine.simulate(kj, 2, arr, (8, 30), (0.02, 0.04, 0.03, 40), bps=5.0)
    b = engine.simulate(k, 2, arr, (8, 30), (0.02, 0.04, 0.03, 40), bps=5.0)  # plain python kernel, jitted _sim
    assert all(a["metrics"][m] == pytest.approx(b["metrics"][m], nan_ok=True) for m in engine.METRICS)
