"""Synthetic OHLCV (geometric Brownian motion) for demos, tests and null/permutation experiments. NOT real market data."""
import numpy as np


def synthetic(n=10_000, seed=0, freq="1m", start="2020-01-01", price=100.0, vol=0.6, drift=0.0):
    """n bars of GBM OHLCV with the stored klines schema. vol/drift are annualised; the OHLC invariant always holds."""
    import polars as pl
    from . import store
    ms = store.step_ms(freq)
    if ms is None:
        raise ValueError("synthetic freq must be m/h/d, e.g. '1m', '1h', '1d'")
    rng = np.random.default_rng(seed)
    dt = ms / (365 * 86_400_000)
    ret = (drift - 0.5 * vol**2) * dt + vol * np.sqrt(dt) * rng.standard_normal(n)
    close = price * np.exp(np.cumsum(ret))
    open_ = np.r_[price, close[:-1]]
    wick = vol * np.sqrt(dt) * 0.5 * np.abs(rng.standard_normal((2, n)))
    high, low = np.maximum(open_, close) * np.exp(wick[0]), np.minimum(open_, close) * np.exp(-wick[1])
    volume = rng.lognormal(3.0, 0.7, n)
    t0 = int(store.to_dt(start).timestamp() * 1000)
    return store.frame(dict(ts=t0 + ms * np.arange(n, dtype="int64"), open=open_, high=high, low=low, close=close, volume=volume,
                            quote_volume=volume * close, trades=rng.integers(1, 500, n), taker_buy_volume=volume * rng.uniform(0.3, 0.7, n),
                            taker_buy_quote_volume=volume * close * rng.uniform(0.3, 0.7, n)))
