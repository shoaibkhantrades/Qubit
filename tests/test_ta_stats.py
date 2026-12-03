"""Phase 4b: qb.ta vs small pure-Python reference implementations, look-ahead (truncation) guard, qb.stats known values. No network."""
import math

import numpy as np
import polars as pl
import pytest

import qb
from qb import stats as st
from qb import ta

approx = pytest.approx
DF = qb.data.synthetic(400, seed=3, freq="1h")
C, H, L, V = (DF[c].to_list() for c in ("close", "high", "low", "volume"))


def col(*exprs):
    return DF.with_columns(*exprs)


def close(a, b, warm):  # same nulls during warm-up, same values after
    a = [None if v is None or (isinstance(v, float) and math.isnan(v)) else v for v in a]
    assert all(v is None for v in a[:warm]) and None not in a[warm:]
    assert a[warm:] == approx(b[warm:], rel=1e-9, abs=1e-9)


# ---- references (TA-Lib conventions) ----
def ref_wilder(x, n):  # x[0] may be None (diff); seed = mean of the first n non-null values
    out, vals, prev = [None] * len(x), [], None
    for i, v in enumerate(x):
        if v is None:
            continue
        if prev is None:
            vals.append(v)
            if len(vals) == n:
                prev = sum(vals) / n
                out[i] = prev
        else:
            prev = prev + (v - prev) / n
            out[i] = prev
    return out


def ref_rsi(c, n):
    d = [None] + [c[i] - c[i - 1] for i in range(1, len(c))]
    up = ref_wilder([None if v is None else max(v, 0) for v in d], n)
    dn = ref_wilder([None if v is None else max(-v, 0) for v in d], n)
    return [None if u is None else 100 * u / (u + w) for u, w in zip(up, dn)]


def ref_ema(c, n):
    out, a = [None] * len(c), 2 / (n + 1)
    out[n - 1] = sum(c[:n]) / n
    for i in range(n, len(c)):
        out[i] = out[i - 1] + a * (c[i] - out[i - 1])
    return out


def test_rsi_ema_wma_match_reference():
    d = col(ta.rsi("close", 14), ta.ema("close", 20), ta.wma("close", 5), ta.sma("close", 7))
    close(d["rsi_14"].to_list(), ref_rsi(C, 14), 14)  # first RSI at bar n (TA-Lib)
    close(d["ema_20"].to_list(), ref_ema(C, 20), 19)  # SMA seed at bar n-1
    close(d["wma_5"].to_list(), [None] * 4 + [sum((k + 1) * C[i - 4 + k] for k in range(5)) / 15 for i in range(4, len(C))], 4)
    close(d["sma_7"].to_list(), [None] * 6 + [sum(C[i - 6:i + 1]) / 7 for i in range(6, len(C))], 6)
    f = col(ta.ema("close", 20, seed="first"))["ema_20"].to_list()  # pandas adjust=False convention: seeded with the first value
    e = [C[0]]
    for v in C[1:]:
        e.append(e[-1] + 2 / 21 * (v - e[-1]))
    close(f, [None] * 19 + e[19:], 19)
    assert pl.DataFrame({"close": [1.0] * 30}).with_columns(ta.rsi())["rsi_14"][-1] == 50  # flat window is neutral, not NaN


def test_atr_bollinger_stoch_obv_vwap_reference():
    tr = [H[0] - L[0]] + [max(H[i] - L[i], abs(H[i] - C[i - 1]), abs(L[i] - C[i - 1])) for i in range(1, len(C))]
    d = col(ta.true_range(), ta.atr(14), *ta.bollinger(n=20, k=2), *ta.stochastic(14, 3, 3), ta.obv(), ta.vwap(), *ta.donchian(20, lag=1))
    close(d["tr"].to_list(), tr, 0)
    close(d["atr_14"].to_list(), ref_wilder(tr, 14), 13)
    i = 50
    w = np.array(C[i - 19:i + 1])
    assert d["bb_up"][i] == approx(w.mean() + 2 * w.std()) and d["bb_pctb"][i] == approx((C[i] - (w.mean() - 2 * w.std())) / (4 * w.std()))
    raw = lambda j: 100 * (C[j] - min(L[j - 13:j + 1])) / (max(H[j - 13:j + 1]) - min(L[j - 13:j + 1]))
    k = lambda j: sum(raw(j - m) for m in range(3)) / 3
    assert d["stoch_k"][i] == approx(k(i)) and d["stoch_d"][i] == approx((k(i) + k(i - 1) + k(i - 2)) / 3)
    o = [0.0]
    for j in range(1, len(C)):
        o.append(o[-1] + (V[j] if C[j] > C[j - 1] else -V[j] if C[j] < C[j - 1] else 0))
    close(d["obv"].to_list(), o, 0)
    tp = [(h + l + c) / 3 for h, l, c in zip(H, L, C)]  # synthetic starts at 00:00 UTC, 1h bars: day 2 starts at row 24
    assert d["vwap"][23] == approx(sum(t * v for t, v in zip(tp[:24], V[:24])) / sum(V[:24])) and d["vwap"][24] == approx(tp[24])
    assert d["dc_up"][30] == max(H[10:30])  # lag=1: channel of the 20 bars BEFORE the current one


def test_adx_supertrend_sane():
    d = col(*ta.adx(14), *ta.supertrend(10, 3), *ta.ichimoku(), *ta.keltner())
    a = d["adx"].drop_nulls()
    assert d["adx"].null_count() == 27 and a.min() >= 0 and a.max() <= 100  # DX from bar 14, ADX = Wilder(DX, 14) from bar 27
    assert set(d["st_dir"].drop_nulls().unique()) <= {1.0, -1.0}
    up = d.filter(pl.col("st_dir") == 1)
    assert (up["st"] <= up["close"]).all()  # in an uptrend the band is support (below the close)
    assert d["ichi_span_b"].null_count() == 51 + 26


@pytest.mark.parametrize("make", [lambda: ta.rsi(), lambda: ta.ema(), lambda: ta.atr(), lambda: ta.bollinger(), lambda: ta.macd(), lambda: ta.stochastic(3, 3, 3), lambda: ta.donchian(),
                                  lambda: ta.zscore(), lambda: ta.vol(method="gk"), lambda: ta.vol(), lambda: ta.vwap(), lambda: ta.obv(), lambda: ta.drawdown(), lambda: ta.rank(n=30),
                                  lambda: ta.adx(), lambda: ta.keltner(), lambda: ta.supertrend(), lambda: ta.ichimoku(), lambda: ta.wma(), lambda: ta.roc(), lambda: ta.returns(log=True)])
def test_no_lookahead_truncation(make):
    """Value at row t must not change when rows after t are removed."""
    e = make()
    e = e if isinstance(e, list) else [e]
    full = DF.with_columns(e).drop(DF.columns)
    for cut in (60, 200, 333):
        part = DF.head(cut).with_columns(e).drop(DF.columns)
        assert part.equals(full.head(cut)) or all(part[c].to_list() == approx(full[c].head(cut).to_list(), nan_ok=True) for c in part.columns)


def test_rank_and_over_groups():
    d = pl.DataFrame({"x": [1.0, 3, 2, 5, 4]}).with_columns(ta.rank("x", 3))
    assert d["rank_3"].to_list() == [None, None, approx(2 / 3), 1.0, approx(2 / 3)]
    two = pl.concat([DF.with_columns(sym=pl.lit("A")), DF.with_columns(sym=pl.lit("B"))])  # several symbols: .over() keeps them apart
    r = two.with_columns(ta.rsi().over("sym"))["rsi_14"]
    assert r.null_count() == 28 and r[400 + 50] == approx(r[50])


# ---- stats: known values ----
def test_t_tests():
    t = st.t_test([1, 2, 3, 4, 5])  # mean 3, se 1/sqrt(2), t = 4.2426, df 4
    assert t.t == approx(3 * math.sqrt(2)) and t.df == 4 and t.p == approx(0.013236, abs=2e-6)
    assert st.t_cdf(1.0, 1) == approx(0.75) and st.t_cdf(-2.0, 2) == approx(0.5 - 1 / math.sqrt(6))  # Cauchy; df=2 closed form
    assert st.t_ppf(0.975, 10) == approx(2.228139, abs=1e-6) and t.ci_hi - 3 == approx(st.t_ppf(0.975, 4) / math.sqrt(2))
    w = st.t_test([1, 2, 3, 4], [2, 4, 6, 8, 10])  # Welch df by hand
    v1, v2 = np.var([1, 2, 3, 4], ddof=1) / 4, np.var([2, 4, 6, 8, 10], ddof=1) / 5
    assert w.estimate == -3.5 and w.df == approx((v1 + v2) ** 2 / (v1**2 / 3 + v2**2 / 4)) and w.t == approx(-3.5 / math.sqrt(v1 + v2))
    assert st.t_test([1, 1, 1]).p != st.t_test([1, 1, 1]).p  # zero variance: undefined (NaN), never a fake 0


def test_binomial_wilson_chi2_bh():
    assert st.binom_test(9, 10).p == approx(22 / 1024) and st.binom_test(9, 10, alternative="greater").p == approx(11 / 1024)
    assert st.binom_test(5, 10).p == approx(1.0) and st.binom_test(3, 10, 0.3).p == approx(1.0)
    big = st.binom_test(5300, 10_000)
    assert big.method == "exact" and big.p == approx(2 * (1 - st._N.cdf((300 - 0.5) / 50)), rel=0.02)
    assert st.binom_test(53_000, 100_000).method == "normal+cc"
    z, p, n = 1.959964, 0.8, 10
    c = (p + z * z / 20) / (1 + z * z / 10)
    h = z * math.sqrt(p * 0.2 / 10 + z * z / 400) / (1 + z * z / 10)
    assert st.proportion_ci(8, 10) == approx((c - h, c + h), abs=1e-6)
    x = st.chi2_test([[10, 20], [30, 40]])  # E = [[12,18],[28,42]]: chi2 = 4/12 + 4/18 + 4/28 + 4/42
    assert x.chi2 == approx(4 / 12 + 4 / 18 + 4 / 28 + 4 / 42) and x.df == 1 and x.p == approx(math.erfc(math.sqrt(x.chi2 / 2)))
    assert st.chi2_sf(3.0, 2) == approx(math.exp(-1.5)) and st.chi2_sf(18.307, 10) == approx(0.05, abs=1e-4)
    assert st.bh_fdr([0.01, 0.04, 0.03, 0.005]).tolist() == approx([0.02, 0.04, 0.04, 0.02])
    q = st.bh_fdr([0.5, np.nan, 0.01])
    assert np.isnan(q[1]) and q[2] == approx(0.02) and q[0] == approx(0.5)


def test_bootstrap_sharpe_corr_ols_ljungbox():
    x = np.random.default_rng(0).normal(0.1, 1, 300)
    a, b = st.bootstrap_ci(x, seed=7), st.bootstrap_ci(x, seed=7)
    assert a == b and a.ci_lo < x.mean() < a.ci_hi and a.se == approx(x.std(ddof=1) / math.sqrt(300), rel=0.15)
    assert st.bootstrap_ci(x, block=10, seed=1) == st.bootstrap_ci(x, block=10, seed=1) != a
    idx = st._idx(np.random.default_rng(0), 50, 5)
    assert len(idx) == 50 and (np.diff(idx) % 50 == 1).mean() > 0.6  # mostly contiguous blocks
    s = st.sharpe_ci(x, ppy=1)
    assert s.sharpe == approx(x.mean() / x.std(ddof=1)) and s.ci_lo < s.sharpe < s.ci_hi
    assert st.sharpe_ci(x, ppy=1, method="bootstrap", seed=2).ci_lo < s.sharpe
    r = st.correlation([1, 2, 3, 4, 5], [2, 4, 5, 4, 5])
    assert r.r == approx(0.774597, abs=1e-6) and r.p == approx(0.124, abs=1e-3)
    assert st.correlation([1, 2, 3, 4], [1, 4, 9, 100], "spearman").r == approx(1.0)
    o = st.ols([0, 1, 2, 3], [1, 3, 5, 7.5])
    assert o.slope == approx(2.15) and o.intercept == approx(0.9) and 0.99 < o.r2 < 1
    assert st.ols(np.arange(200.0), np.arange(200.0) + np.random.default_rng(0).normal(size=200), nw_lags="auto").nw_lags == 4
    y = [1.0, 2, 3, 2, 1, 2, 3, 2]  # Ljung-Box by hand, lag 1-2
    d = np.array(y) - np.mean(y)
    ac = [(d[k:] * d[:-k]).sum() / (d * d).sum() for k in (1, 2)]
    lb = st.ljung_box(y, 2)
    assert lb.q == approx(8 * 10 * (ac[0] ** 2 / 7 + ac[1] ** 2 / 6)) and lb.p == approx(math.exp(-lb.q / 2))
    assert "p=" in repr(lb) and st.autocorr(y, 2).columns == ["lag", "acf", "ljung_box", "p"]
