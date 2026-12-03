"""Trades: normalise a trades frame, derive period returns, trade tables and the [Trades] views of qb.perf.
Frame: entry_ts, exit_ts, side (+1/-1), entry_px, exit_px + optional qty, fee, ret, symbol. `fee` is a fractional round-trip cost in
return units (0.001 = 10 bps); `ret` (if given) is used as is, else side*(exit/entry-1)-fee. `qty` is informational (returns are per unit of capital)."""
import numpy as np
import polars as pl

from . import charts as ch
from .result import view

_SIDE = {"long": 1, "buy": 1, "short": -1, "sell": -1}


def norm_ts(s: pl.Series) -> pl.Series:
    """Any date/datetime Series -> Datetime[ms, UTC] (naive = UTC, other zones are converted)."""
    d = s.dtype
    if d == pl.Date:
        s, d = s.cast(pl.Datetime("ms")), pl.Datetime("ms")
    if not isinstance(d, pl.Datetime):
        raise TypeError(f"time column {s.name!r} must be Date/Datetime, got {d} (epoch integers are ambiguous: convert them first)")
    s = s.dt.replace_time_zone("UTC") if d.time_zone is None else s.dt.convert_time_zone("UTC")
    return s.cast(pl.Datetime("ms", "UTC"))


def normalize(df: pl.DataFrame) -> pl.DataFrame:
    miss = {"entry_ts", "exit_ts", "side", "entry_px", "exit_px"} - set(df.columns)
    if miss:
        raise ValueError(f"trades frame misses column(s) {sorted(miss)}; need entry_ts, exit_ts, side, entry_px, exit_px (+ optional qty, fee, ret, symbol)")
    side = df["side"]
    if side.dtype == pl.String:
        side = side.str.to_lowercase().replace_strict(_SIDE, default=None)
    t = df.with_columns(norm_ts(df["entry_ts"]), norm_ts(df["exit_ts"]), side.cast(pl.Int8).alias("side"))
    if t["side"].is_null().any() or not t["side"].is_in([1, -1]).all():
        raise ValueError("trades.side must be +1 (long) or -1 (short) (or 'long'/'short')")
    if (t["exit_ts"] < t["entry_ts"]).any():
        raise ValueError("trades: exit_ts before entry_ts")
    fee = pl.col("fee").fill_null(0.0) if "fee" in t.columns else pl.lit(0.0)
    if "ret" not in t.columns:
        t = t.with_columns((pl.col("side") * (pl.col("exit_px") / pl.col("entry_px") - 1) - fee).alias("ret"))
    t = t.with_columns(((pl.col("exit_ts") - pl.col("entry_ts")).dt.total_seconds() / 3600).alias("hold_h")).sort("exit_ts", maintain_order=True)
    if t["ret"].is_null().any() or not t["ret"].is_finite().all():
        raise ValueError("trades: ret has null/non-finite values (check prices and fee)")
    return t.select(["entry_ts", "exit_ts", "side", "entry_px", "exit_px", *[c for c in ("qty", "fee", "symbol") if c in t.columns], "ret", "hold_h"])


def to_returns(t, freq, tz, calendar, mode) -> pl.DataFrame:
    """Trades -> period returns (ts, ret): trades are bucketed by exit_ts in `tz` local time at `freq`; fixed = sum, compound = product-1
    (trades in one period treated as sequential). Periods without exits are filled with 0 (flat) on the full grid, so vol/Sharpe are not
    inflated by missing days; calendar="equities" skips weekends unless a trade exited then."""
    agg = pl.col("ret").sum() if mode == "fixed" else (pl.col("ret") + 1).product() - 1
    g = t.with_columns(pl.col("exit_ts").dt.convert_time_zone(tz).dt.truncate(freq).alias("b")).group_by("b").agg(agg)
    grid = pl.datetime_range(g["b"].min(), g["b"].max(), interval=freq, time_zone=tz, eager=True).dt.cast_time_unit("ms").alias("b").to_frame()
    out = grid.join(g.with_columns(pl.lit(True).alias("has")), on="b", how="left").with_columns(pl.col("ret").fill_null(0.0))
    if calendar == "equities" and freq.endswith("d"):
        out = out.filter(pl.col("has").fill_null(False) | (pl.col("b").dt.weekday() <= 5))
    return out.select(pl.col("b").dt.convert_time_zone("UTC").dt.cast_time_unit("ms").alias("ts"), "ret")


def runs(sign: np.ndarray, ret: np.ndarray, mode: str):
    """Consecutive same-sign runs (zeros skipped): (kind +1/-1, length, summed/compounded ret, first idx, last idx) arrays."""
    nz = np.flatnonzero(sign != 0)
    s, r = np.sign(sign[nz]), ret[nz]
    if not len(s):
        return (np.empty(0),) * 5
    st = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    ln = np.diff(np.r_[st, len(s)])
    rr = np.add.reduceat(r, st) if mode == "fixed" else np.multiply.reduceat(1 + r, st) - 1
    return s[st], ln, rr, nz[st], nz[np.r_[st[1:], len(s)] - 1]


def streak_summary(kind, ln) -> pl.DataFrame:
    rows = [{"kind": n, "streaks": int((kind == k).sum()), "longest": int(ln[kind == k].max()) if (kind == k).any() else 0,
             "mean_length": float(ln[kind == k].mean()) if (kind == k).any() else float("nan")} for n, k in (("win", 1), ("loss", -1))]
    return pl.DataFrame(rows)


def stats(t: pl.DataFrame, mode: str) -> dict:
    r = t["ret"].to_numpy()
    w, l = r[r > 0], r[r < 0]
    kind, ln, *_ = runs(r, r, mode)
    n, sd = len(r), (r.std(ddof=1) if len(r) > 1 else np.nan)
    with np.errstate(all="ignore"):
        return {"n_trades": n, "hit_rate": len(w) / n, "avg_win": w.mean() if len(w) else np.nan, "avg_loss": l.mean() if len(l) else np.nan,
                "payoff": w.mean() / abs(l.mean()) if len(w) and len(l) else np.nan, "profit_factor": w.sum() / abs(l.sum()) if len(l) else (np.inf if len(w) else np.nan),
                "expectancy": r.mean(), "median": float(np.median(r)), "t_stat": r.mean() / (sd / np.sqrt(n)) if sd > 0 else np.nan,
                "best": r.max(), "worst": r.min(), "avg_hold_h": float(t["hold_h"].mean()),
                "max_consec_wins": int(ln[kind == 1].max()) if (kind == 1).any() else 0, "max_consec_losses": int(ln[kind == -1].max()) if (kind == -1).any() else 0,
                "n_long": int((t["side"] == 1).sum()), "n_short": int((t["side"] == -1).sum())}


def by(t: pl.DataFrame, key: pl.Expr, tz: str) -> pl.DataFrame:
    """Expectancy table grouped by a key of the LOCAL entry time: key, n, expectancy (mean ret), hit_rate, total (sum ret)."""
    loc = t.with_columns(pl.col("entry_ts").dt.convert_time_zone(tz).alias("_e")).with_columns(key.alias("key"))
    return loc.group_by("key").agg(pl.len().alias("n"), pl.col("ret").mean().alias("expectancy"), (pl.col("ret") > 0).mean().alias("hit_rate"),
                                   pl.col("ret").sum().alias("total")).sort("key")


def union_fraction(t: pl.DataFrame, span_ms: float) -> float:
    """Share of the time span covered by at least one open trade (overlaps counted once)."""
    e = t.sort("entry_ts")
    a, b = e["entry_ts"].dt.epoch("ms").to_numpy().astype("float64"), e["exit_ts"].dt.epoch("ms").to_numpy().astype("float64")
    prev = np.r_[-np.inf, np.maximum.accumulate(b)[:-1]]
    return float(np.clip(np.maximum(0, b - np.maximum(a, prev)).sum() / span_ms, 0, 1)) if span_ms > 0 else float("nan")


def facts(t: pl.DataFrame, tz: str) -> dict:
    e = t["entry_ts"].dt.convert_time_zone(tz)
    return {"trades": t.height, "sides": t["side"].n_unique(), "entry_weekdays": e.dt.weekday().n_unique(), "entry_hours": e.dt.hour().n_unique(), "entry_months": e.dt.month().n_unique()}


# ---- views: tab "Trades" (shown by qb.show(qb.perf(trades | backtest))) ----
_pc = lambda v, d=1: "n/a" if not np.isfinite(v) else f"{v * 100:+.{d}f}%"


@view("trade_cards", tab="Trades", needs={"trades": 1})
def _(p):
    s = p.trade_stats
    c = lambda v: "gain" if v > 0 else "loss"
    return {"Trades": f"{s['n_trades']:,}", "Expectancy / trade": {"value": _pc(s["expectancy"], 3), "color": c(s["expectancy"])}, "t-stat of mean": f"{s['t_stat']:.2f}",
            "Hit rate": f"{s['hit_rate'] * 100:.1f}%", "Payoff (avg win / avg loss)": f"{s['payoff']:.2f}", "Profit factor": f"{s['profit_factor']:.2f}",
            "Avg win": {"value": _pc(s["avg_win"], 2), "color": "gain"}, "Avg loss": {"value": _pc(s["avg_loss"], 2), "color": "loss"},
            "Best / worst": f"{_pc(s['best'], 2)} / {_pc(s['worst'], 2)}", "Avg hold": f"{s['avg_hold_h']:.1f} h",
            "Max consecutive W / L": f"{s['max_consec_wins']} / {s['max_consec_losses']}", "Long / short": f"{s['n_long']} / {s['n_short']}"}


@view("trades_table", tab="Trades", needs={"trades": 1})
def _(p):
    t = p.trades.with_row_index("trade", offset=1)
    f = {"ret": {"percent": 2}, "entry_ts": {"datetime": "%Y-%m-%d %H:%M"}, "exit_ts": {"datetime": "%Y-%m-%d %H:%M"}, "hold_h": {"decimals": 1}}
    return t, {"formats": {k: v for k, v in f.items() if k in t.columns}, "colors": {"ret": "diverging"}, "freeze": True, "span": "full", "height": 360}


@view("pnl_hist", tab="Trades", needs={"trades": 5}, title="Trade return distribution")
def _(p):
    return ch.histogram(p.trades["ret"], bins=int(np.clip(2 * np.sqrt(p.trades.height), 10, 60)), fmt=".1%", xtitle="return per trade")


@view("cum_pnl", tab="Trades", needs={"trades": 2}, title="Cumulative return by trade number")
def _(p):
    r = p.trades["ret"].to_numpy()
    return ch.line(np.arange(1, len(r) + 1), np.cumsum(r) if p.mode == "fixed" else np.cumprod(1 + r) - 1, name="cumulative", fmt=".0%", xtitle="trade #", shape="hv")


@view("hold_hist", tab="Trades", needs={"trades": 5}, title="Holding time")
def _(p):
    h, u = p.trades["hold_h"], "hours"
    if h.median() > 48:
        h, u = h / 24, "days"
    return ch.histogram(h, bins=int(np.clip(2 * np.sqrt(len(h)), 10, 60)), xtitle=u)


@view("streaks", tab="Trades", needs={"trades": 5}, title="Win / loss streaks (trades)")
def _(p):
    return p.trade_streaks, {"formats": {"mean_length": {"decimals": 2}}, "height": 150}


def _exp(key, names=None):
    def fn(p):
        d = p.expectancy[key]
        x = ["long" if k > 0 else "short" for k in d["key"]] if key == "side" else [names[int(k) - 1] for k in d["key"]] if names else d["key"].cast(pl.String)
        return ch.bar(x, d["expectancy"], name="expectancy", fmt=".2%", ytitle="mean return / trade", text=[f"n={n}" for n in d["n"]])
    return fn


_WD = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
_MO = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
for _n, _k, _need, _nm, _t in (("expectancy_side", "side", {"sides": 2}, ("long", "short"), "Expectancy by side"), ("expectancy_weekday", "weekday", {"entry_weekdays": 2}, _WD, "Expectancy by entry weekday"),
                               ("expectancy_hour", "hour", {"entry_hours": 2}, None, "Expectancy by entry hour"), ("expectancy_month", "month", {"entry_months": 2}, _MO, "Expectancy by entry month")):
    view(_n, tab="Trades", needs={"trades": 5, **_need}, title=_t)(_exp(_k, _nm if _k != "side" else None))
