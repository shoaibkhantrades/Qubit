"""qb.ta: technical indicators as polars expressions. `df.with_columns(qb.ta.rsi("close", 14))` adds column `rsi_14`;
`.alias()` renames. Multi-output indicators return a LIST of named expressions (`df.with_columns(qb.ta.macd())`).
Rules: every value at row t uses rows <= t only (no look-ahead; tested by truncation), the first bars are null until the window
is full (warm-up), nulls propagate instead of raising. Inputs: a column name or any pl.Expr. Several symbols in one frame:
`qb.ta.rsi("close").over("symbol")` (single-output) or compute per symbol.
Seeding (documented on purpose, it changes the first ~3n values): ema/wilder smoothing start from the SMA of the first n values
(TA-Lib convention); `ema(seed="first")` starts from the first value instead (pandas `ewm(adjust=False)`)."""
import math

import numpy as np
import polars as pl


def _c(x) -> pl.Expr:
    return pl.col(x) if isinstance(x, str) else x


def _smooth(x, n, alpha, seed="sma"):
    x = _c(x)
    if seed == "first":
        return x.ewm_mean(alpha=alpha, adjust=False, min_samples=n, ignore_nulls=True)
    k = x.cum_count()  # non-null values seen so far: the seed sits on the n-th one
    return pl.when(k < n).then(None).when(k == n).then(x.rolling_mean(n)).otherwise(x).ewm_mean(alpha=alpha, adjust=False, ignore_nulls=True)


def returns(x="close", n=1, log=False) -> pl.Expr:
    """Simple x_t/x_{t-n}-1 or log return ln(x_t/x_{t-n}) over the last n bars (the bar's own return when n=1)."""
    x = _c(x)
    return ((x / x.shift(n)).log() if log else x / x.shift(n) - 1).alias(f"{'logret' if log else 'ret'}" + (f"_{n}" if n != 1 else ""))


def sma(x="close", n=20) -> pl.Expr:
    """Simple moving average of column x over n bars -> column `sma_<n>`."""
    return _c(x).rolling_mean(n).alias(f"sma_{n}")


def ema(x="close", n=20, seed="sma") -> pl.Expr:
    """EMA alpha=2/(n+1); first value at the n-th bar (seed "sma" = mean of the first n, "first" = first value)."""
    return _smooth(x, n, 2 / (n + 1), seed).alias(f"ema_{n}")


def wilder(x, n=14) -> pl.Expr:
    """Wilder's smoothing (RMA): alpha=1/n, SMA seed. Used by rsi/atr/adx."""
    return _smooth(x, n, 1 / n)


def wma(x="close", n=20) -> pl.Expr:
    """Linearly weighted MA, newest weight n: sum((n-i) x_{t-i}) / (n(n+1)/2)."""
    x = _c(x)
    return (sum((n - i) * x.shift(i) for i in range(n)) / (n * (n + 1) / 2)).alias(f"wma_{n}")


def rsi(x="close", n=14) -> pl.Expr:
    """Wilder RSI (TA-Lib values): 100*avg_up/(avg_up+avg_down), Wilder-smoothed changes; first value at bar n; flat window = 50."""
    d = _c(x).diff()
    up, dn = wilder(d.clip(lower_bound=0), n), wilder((-d).clip(lower_bound=0), n)
    return pl.when(up + dn == 0).then(50.0).otherwise(100 * up / (up + dn)).alias(f"rsi_{n}")


def true_range(high="high", low="low", close="close") -> pl.Expr:
    """max(h-l, |h-c_prev|, |l-c_prev|); the first bar has no previous close and uses h-l."""
    h, l, pc = _c(high), _c(low), _c(close).shift(1)
    return pl.max_horizontal(h - l, (h - pc).abs(), (l - pc).abs()).alias("tr")


def atr(n=14, high="high", low="low", close="close") -> pl.Expr:
    """Wilder ATR, seeded with the mean of the first n true ranges (first value at bar n-1)."""
    return wilder(true_range(high, low, close), n).alias(f"atr_{n}")


def bollinger(x="close", n=20, k=2.0, prefix="bb") -> list[pl.Expr]:
    """mid = SMA n, up/low = mid +- k * population std (Bollinger's ddof=0), pctb = (x-low)/(up-low), width = (up-low)/mid."""
    x = _c(x)
    mid, sd = x.rolling_mean(n), x.rolling_std(n, ddof=0)
    up, lo = mid + k * sd, mid - k * sd
    return [mid.alias(f"{prefix}_mid"), up.alias(f"{prefix}_up"), lo.alias(f"{prefix}_low"), ((x - lo) / (up - lo)).alias(f"{prefix}_pctb"), ((up - lo) / mid).alias(f"{prefix}_width")]


def macd(x="close", fast=12, slow=26, signal=9, prefix="macd") -> list[pl.Expr]:
    """line = EMA fast - EMA slow, signal = EMA(signal) of the line, hist = line - signal (SMA-seeded EMAs)."""
    line = _smooth(x, fast, 2 / (fast + 1)) - _smooth(x, slow, 2 / (slow + 1))
    sig = _smooth(line, signal, 2 / (signal + 1))
    return [line.alias(prefix), sig.alias(f"{prefix}_signal"), (line - sig).alias(f"{prefix}_hist")]


def stochastic(k=14, d=3, smooth=1, high="high", low="low", close="close", prefix="stoch") -> list[pl.Expr]:
    """%K = 100 (c - LL_k)/(HH_k - LL_k) smoothed by an SMA(smooth) (1 = fast, 3 = slow), %D = SMA(d) of %K; flat range = 50."""
    ll, hh = _c(low).rolling_min(k), _c(high).rolling_max(k)
    raw = pl.when(hh == ll).then(50.0).otherwise(100 * (_c(close) - ll) / (hh - ll))
    kk = raw.rolling_mean(smooth) if smooth > 1 else raw
    return [kk.alias(f"{prefix}_k"), kk.rolling_mean(d).alias(f"{prefix}_d")]


def donchian(n=20, lag=0, high="high", low="low", prefix="dc") -> list[pl.Expr]:
    """Highest high / lowest low of the last n bars (incl. the current one). For a breakout rule (`close > dc_up`) use lag=1,
    otherwise the channel already contains the bar you compare against."""
    hh, ll = _c(high).rolling_max(n).shift(lag), _c(low).rolling_min(n).shift(lag)
    return [hh.alias(f"{prefix}_up"), ll.alias(f"{prefix}_low"), ((hh + ll) / 2).alias(f"{prefix}_mid")]


def stdev(x="close", n=20, ddof=1) -> pl.Expr:
    """Rolling standard deviation of column x over n bars -> column `std_<n>`."""
    return _c(x).rolling_std(n, ddof=ddof).alias(f"std_{n}")


def zscore(x="close", n=20) -> pl.Expr:
    """(x - rolling mean) / rolling std (ddof=1), window includes the current bar."""
    x = _c(x)
    return ((x - x.rolling_mean(n)) / x.rolling_std(n)).alias(f"z_{n}")


def vol(n=20, method="cc", ann=1.0, open="open", high="high", low="low", close="close") -> pl.Expr:
    """Rolling realized volatility per bar, times sqrt(ann) (ann = bars per year to annualise, e.g. 365 for 1d crypto).
    cc: std of log close-to-close returns; parkinson: sqrt(mean(ln(h/l)^2)/(4 ln 2)); gk (Garman-Klass): sqrt(mean(0.5 ln(h/l)^2 - (2 ln 2 - 1) ln(c/o)^2))."""
    hl, co = (_c(high) / _c(low)).log(), (_c(close) / _c(open)).log()
    if method == "cc":
        v = (_c(close) / _c(close).shift(1)).log().rolling_std(n)
    elif method == "parkinson":
        v = ((hl**2).rolling_mean(n) / (4 * math.log(2))).sqrt()
    elif method == "gk":
        v = (0.5 * hl**2 - (2 * math.log(2) - 1) * co**2).rolling_mean(n).sqrt()
    else:
        raise ValueError('method must be "cc" | "parkinson" | "gk"')
    return (v * math.sqrt(ann)).alias(f"vol_{method}_{n}")


def roc(x="close", n=10) -> pl.Expr:
    """Rate of change: x / x.shift(n) - 1 -> column `roc_<n>`."""
    x = _c(x)
    return (x / x.shift(n) - 1).alias(f"roc_{n}")


def vwap(tz="UTC", ts="ts", high="high", low="low", close="close", volume="volume") -> pl.Expr:
    """Session VWAP of the typical price (h+l+c)/3, reset at local midnight in `tz`; needs rows sorted by ts."""
    tp, v = (_c(high) + _c(low) + _c(close)) / 3, _c(volume)
    day = _c(ts).dt.convert_time_zone(tz).dt.date()
    return ((tp * v).cum_sum().over(day) / v.cum_sum().over(day)).alias("vwap")


def obv(close="close", volume="volume") -> pl.Expr:
    """On-balance volume: cumulative sum of sign(close change) x volume, starting at 0."""
    return (_c(close).diff().sign().fill_null(0) * _c(volume)).cum_sum().alias("obv")


def drawdown(x="close") -> pl.Expr:
    """x / running max - 1 (0 at a new high, < 0 below it)."""
    return (_c(x) / _c(x).cum_max() - 1).alias("dd")


def rank(x="close", n=100) -> pl.Expr:
    """Rolling percentile of the current value inside its last n values: share of the window <= x_t, in (0, 1]."""
    return (_c(x).rolling_rank(n, method="max").cast(pl.Float64) / n).alias(f"rank_{n}")


# ---- tier 2 ----
def adx(n=14, high="high", low="low", close="close", prefix="adx") -> list[pl.Expr]:
    """Wilder ADX with +DI / -DI. +DM = up move if > down move and > 0; DX = 100 |+DI - -DI| / (+DI + -DI); ADX = Wilder(DX)."""
    h, l = _c(high), _c(low)
    um, dm = h - h.shift(1), l.shift(1) - l
    first = um.is_null() | dm.is_null()  # bar 0 has no previous bar: null, so all three series seed on the same n bars
    pdm = pl.when(first).then(None).when((um > dm) & (um > 0)).then(um).otherwise(0.0)
    mdm = pl.when(first).then(None).when((dm > um) & (dm > 0)).then(dm).otherwise(0.0)
    st = wilder(pl.when(first).then(None).otherwise(true_range(high, low, close)), n)
    pdi, mdi = 100 * wilder(pdm, n) / st, 100 * wilder(mdm, n) / st
    dx = pl.when(pdi + mdi == 0).then(0.0).otherwise(100 * (pdi - mdi).abs() / (pdi + mdi))
    return [wilder(dx, n).alias(prefix), pdi.alias(f"{prefix}_pdi"), mdi.alias(f"{prefix}_mdi")]


def keltner(n=20, k=2.0, atr_n=10, high="high", low="low", close="close", prefix="kc") -> list[pl.Expr]:
    """mid = EMA n of close, up/low = mid +- k * ATR(atr_n)."""
    mid, a = _smooth(close, n, 2 / (n + 1)), atr(atr_n, high, low, close)
    return [mid.alias(f"{prefix}_mid"), (mid + k * a).alias(f"{prefix}_up"), (mid - k * a).alias(f"{prefix}_low")]


def _st(s: pl.Series, k: float) -> pl.Series:
    h, l, c, a = (s.struct.field(f).to_numpy().astype("float64") for f in ("h", "l", "c", "a"))
    n = len(c)
    up, dn, st, dr = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    bu, bd = (h + l) / 2 + k * a, (h + l) / 2 - k * a
    d = 1.0
    for i in range(n):  # sequential by nature (numba in P6); one pass, O(n)
        if not np.isfinite(bu[i]):
            continue
        p = i - 1 if i and np.isfinite(up[i - 1]) else -1
        up[i] = bu[i] if p < 0 or bu[i] < up[p] or c[p] > up[p] else up[p]
        dn[i] = bd[i] if p < 0 or bd[i] > dn[p] or c[p] < dn[p] else dn[p]
        if p >= 0:
            d = 1.0 if c[i] > up[p] else -1.0 if c[i] < dn[p] else d
        st[i], dr[i] = (dn[i] if d > 0 else up[i]), d
    return pl.DataFrame({"st": st, "dir": dr}).fill_nan(None).to_struct()


def supertrend(n=10, k=3.0, high="high", low="low", close="close", prefix="st") -> list[pl.Expr]:
    """SuperTrend on hl2 +- k * ATR(n): `st` = active band (support in an uptrend), `st_dir` = +1 up / -1 down. Python loop (~1 s per 1M bars)."""
    s = pl.struct(h=_c(high), l=_c(low), c=_c(close), a=atr(n, high, low, close)).map_batches(lambda x: _st(x, k), return_dtype=pl.Struct({"st": pl.Float64, "dir": pl.Float64}))
    return [s.struct.field("st").alias(prefix), s.struct.field("dir").alias(f"{prefix}_dir")]


def ichimoku(tenkan=9, kijun=26, senkou=52, high="high", low="low", prefix="ichi") -> list[pl.Expr]:
    """tenkan/kijun = midpoints of the last 9/26 bars; span_a/span_b are shifted FORWARD by `kijun` bars, so the value at row t was known
    at t-kijun (the cloud you see at t). No chikou span: it is the close shifted into the past (needs future data at t)."""
    mid = lambda m: (_c(high).rolling_max(m) + _c(low).rolling_min(m)) / 2
    t, kj = mid(tenkan), mid(kijun)
    return [t.alias(f"{prefix}_tenkan"), kj.alias(f"{prefix}_kijun"), ((t + kj) / 2).shift(kijun).alias(f"{prefix}_span_a"), mid(senkou).shift(kijun).alias(f"{prefix}_span_b")]
