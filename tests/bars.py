"""Test helper: deterministic synthetic OHLCV frames (independent of qb.data) and a tiny kernel."""
import numpy as np
import polars as pl


def make(n=3000, seed=1, step_ms=3_600_000, t0=1_577_836_800_000):
    r = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(r.normal(0, 0.01, n)))
    o = np.r_[100.0, c[:-1]] * np.exp(r.normal(0, 0.002, n))
    h = np.maximum(o, c) * (1 + np.abs(r.normal(0, 0.004, n)))
    l = np.minimum(o, c) * (1 - np.abs(r.normal(0, 0.004, n)))
    ts = t0 + np.arange(n) * step_ms
    return pl.DataFrame({"ts": pl.Series(ts).cast(pl.Datetime("ms", "UTC")), "open": o, "high": h, "low": l, "close": c, "volume": r.uniform(1, 2, n)})


def ohlc(o, h, l, c=None, step_ms=3_600_000, t0=1_577_836_800_000):
    """Hand-written bars: lists of equal length."""
    n = len(o)
    return pl.DataFrame({"ts": pl.Series(t0 + np.arange(n) * step_ms).cast(pl.Datetime("ms", "UTC")), "open": np.asarray(o, float), "high": np.asarray(h, float),
                         "low": np.asarray(l, float), "close": np.asarray(c if c is not None else o, float), "volume": np.ones(n)})
