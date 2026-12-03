"""qb.perf: performance report from returns, equity, trades or a Backtest. Returns a Perf (Result): numbers + polars tables + auto views.
Conventions (see docs/CLAUDE.md "Research library"): `ts` = Datetime[ms, UTC]; a row at `ts` is the bar that OPENS at ts; equity = growth of 1."""
import sys
import time
import types
from functools import cached_property

import numpy as np
import polars as pl

from . import charts as ch
from . import trades as tr
from .result import Result, view
from .trades import norm_ts

DAY = 86_400_000.0
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
_RET, _EQ = ("ret", "returns", "return"), ("equity", "equity_curve", "eq", "nav")


def _dt(ms) -> pl.Series:
    return pl.Series(np.asarray(ms, dtype="int64")).cast(pl.Datetime("ms", "UTC"))


def _frame(x, kind, ts, bench=False):
    """Input -> (kind, DataFrame with ts + ret|equity|trade columns). kind in returns|equity|trades."""
    if isinstance(x, pl.LazyFrame):
        x = x.collect()
    if isinstance(x, (list, tuple)) and x and isinstance(x[0], dict):
        x = pl.DataFrame(list(x))
    if isinstance(x, (pl.Series, np.ndarray, list, tuple)):
        if ts is None:
            raise ValueError("a bare Series/array has no time axis: pass ts=<datetimes> or a DataFrame with a `ts` column")
        x = pl.DataFrame({"ts": ts, (kind or "returns").replace("returns", "ret"): pl.Series(np.asarray(x, dtype="float64"))})
    if not isinstance(x, pl.DataFrame):
        raise TypeError(f"qb.perf cannot use {type(x).__name__}; pass a polars DataFrame/Series, numpy array, list of dicts or a Backtest")
    cols = set(x.columns)
    if kind is None:
        kind = "trades" if {"entry_ts", "exit_ts"} <= cols else "returns" if cols & set(_RET) else "equity" if cols & set(_EQ) else "equity" if (bench and "close" in cols) else None
    if kind is None:
        raise ValueError(f"cannot tell what the frame holds (columns {x.columns}); use columns ts + ret|equity, a trades frame, or kind=")
    if kind == "trades":
        return kind, x
    col = next((c for c in (_RET if kind == "returns" else (*_EQ, "close")) if c in cols), None)
    if "ts" not in cols or col is None:
        raise ValueError(f"{kind} frame needs columns `ts` and `{'ret' if kind == 'returns' else 'equity'}`; got {x.columns}")
    x = x.with_columns(norm_ts(x["ts"])).rename({col: "ret" if kind == "returns" else "equity"} if col not in ("ret", "equity") else {})
    return kind, x.sort("ts")


def _returns(kind, x, bench=False):
    if kind == "equity":
        e = x["equity"].to_numpy().astype("float64")
        if len(e) < 2 or (e <= 0).any():
            raise ValueError("equity must have >= 2 rows and stay > 0 (first row is the baseline; its own return is unknown)")
        x = x.with_columns((pl.col("equity") / pl.col("equity").shift(1) - 1).alias("ret")).slice(1)
    x = x.filter(pl.col("ret").is_not_null() & pl.col("ret").is_not_nan())
    if x["ts"].n_unique() != x.height:
        raise ValueError("duplicate ts in returns/equity (one row per bar)")
    if not x["ret"].is_finite().all() or (x["ret"] <= -1).any() and not bench:
        raise ValueError("returns must be finite and > -100%")
    return x


def perf(x, benchmark=None, calendar="crypto", tz="UTC", sizing="compound", rf=0.0, freq="1d", *, kind=None, ts=None, ppy=None, window=None, top=10, drop_last=False):
    """Performance report. x: returns frame (ts, ret) | equity frame (ts, equity) | trades frame | Backtest | Series/array (+ ts=).
    benchmark: same kinds except trades (a klines frame with `close` works); aligned on exact ts. sizing: "compound" | "fixed" (see docs).
    calendar: "crypto" (365 d/yr, 24/7) | "equities" (252). tz: calendar tables/boundaries zone. rf: annual, simple per-period split.
    freq: bucket for trades -> returns. ppy: override periods per year. window: rolling window (bars). top: drawdown rows. drop_last: drop last bar."""
    if calendar not in ("crypto", "equities") or sizing not in ("compound", "fixed"):
        raise ValueError('calendar must be "crypto"|"equities", sizing "compound"|"fixed"')
    try:
        from zoneinfo import ZoneInfo
        ZoneInfo(tz)
    except Exception as e:
        raise ValueError(f"unknown time zone {tz!r} ({e}); use e.g. 'UTC', 'Asia/Dhaka' (Windows: the tzdata package is installed by uv sync)") from None
    trades, expo, notes, basis = None, None, [], None
    if hasattr(x, "_perf_inputs"):  # Backtest
        df, trades = x._perf_inputs()
        trades = tr.normalize(trades) if trades.height else None
        notes += list(x.notes)
        expo = df["exposure"].to_numpy() if "exposure" in df.columns else None
        basis = "share of bars with a non-zero position"
    else:
        k, df = _frame(x, kind, ts)
        if k == "trades":
            trades = tr.normalize(df)
            df = tr.to_returns(trades, freq, tz, calendar, sizing)
            notes.append(f"returns derived from {trades.height} trades bucketed by exit time at freq={freq} in {tz} (empty periods = 0)")
        else:
            df = _returns(k, df)
    if drop_last and df.height > 1:
        df = df.slice(0, df.height - 1)
        expo = expo[:-1] if expo is not None else None
    if df.height < 2:
        raise ValueError("need at least 2 return periods")
    bret = None
    if benchmark is not None:
        bk, bf = _frame(benchmark, None, ts, bench=True)
        if bk == "trades":
            raise ValueError("benchmark must be returns/equity/prices, not trades")
        b = _returns(bk, bf, True).select("ts", pl.col("ret").alias("bench"))
        bret = df.select("ts").join(b, on="ts", how="inner")
        if bret.height < 2:
            raise ValueError("benchmark shares < 2 timestamps with the strategy: use the same bar frequency (qb.load(..., interval=...) / qb.data.resample)")
        if bret.height < 0.9 * df.height:
            notes.append(f"benchmark overlaps only {bret.height}/{df.height} periods")
    return Perf(df.select("ts", "ret"), trades=trades, expo=expo, basis=basis, mode=sizing, calendar=calendar, tz=tz, rf=rf, freq=freq, ppy=ppy, window=window, top=top, bench=bret, notes=notes)


class Perf(Result):
    """Result of qb.perf. Numbers: `.metrics` (dict). Tables (polars): `.returns .equity .underwater .drawdowns .monthly .yearly
    .month_of_year .weekday .hour .hour_weekday .rolling .streaks`, with trades also `.trades .trade_stats .expectancy .trade_streaks`,
    with a benchmark `.bench` (dict). `.data` = all available as {name: DataFrame | dict}. `.show(only=, exclude=)`, `.views()`."""
    rtype = "perf"

    def __init__(self, ret, *, trades, expo, basis, mode, calendar, tz, rf, freq, ppy, window, top, bench, notes):
        self.returns, self.trades, self.mode, self.calendar, self.tz, self.rf, self.freq, self.top, self.notes = ret, trades, mode, calendar, tz, rf, freq, top, list(notes)
        self.r = ret["ret"].to_numpy().astype("float64")
        self.t = ret["ts"].dt.epoch("ms").to_numpy().astype("int64")
        self.step = float(np.median(np.diff(self.t)))
        lt = pl.col("ts").dt.convert_time_zone(tz)
        self.cal = ret.select("ts", "ret", year=lt.dt.year(), month=lt.dt.month(), day=lt.dt.day(), wd=lt.dt.weekday(), hour=lt.dt.hour())
        self.intraday = self.step < 0.99 * DAY
        D = 365.0 if calendar == "crypto" else 252.0
        if ppy:
            self.ppy = float(ppy)
        elif self.intraday:
            self.ppy = D * float(self.cal.group_by("year", "month", "day").len()["len"].median())  # bars per active local day
        else:
            self.ppy = (D if self.step < 6.99 * DAY else 365.25) / (self.step / DAY)
        self.eq = np.cumsum(self.r) + 1 if mode == "fixed" else np.cumprod(1 + self.r)
        self.equity = pl.DataFrame({"ts": ret["ts"], "equity": self.eq})
        peak = np.maximum.accumulate(np.r_[1.0, self.eq])[1:]
        self.dd = self.eq / peak - 1
        self.underwater = pl.DataFrame({"ts": ret["ts"], "drawdown": self.dd})
        self.bret = bench
        self.window = int(window or np.clip(round(self.ppy * 0.25), 20, max(20, len(self.r) // 2)))
        self.exposure, self.basis = self._exposure(expo, basis)
        if (self.t[-1] + self.step) / 1000 > time.time():
            self.notes.append("last bar may still be open (incomplete): pass drop_last=True to exclude it")

    # ---- core numbers ----
    def _exposure(self, expo, basis):
        if expo is not None:
            return float((expo != 0).mean()), basis
        if self.trades is not None:
            return tr.union_fraction(self.trades, self.t[-1] + self.step - self.t[0]), "share of the time span with an open trade"
        return float((self.r != 0).mean()), "share of periods with a non-zero return (proxy: no position data)"

    @cached_property
    def _dd_all(self) -> pl.DataFrame:
        n, dd, t = len(self.dd), self.dd, self.t
        d = np.diff(np.r_[False, dd < -1e-12, False].astype(int))
        s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)  # underwater rows [s, e)
        if not len(s):
            return pl.DataFrame(schema={"start": pl.Datetime("ms", "UTC"), "trough": pl.Datetime("ms", "UTC"), "recovery": pl.Datetime("ms", "UTC"), "depth": pl.Float64, "days": pl.Float64})
        idx = np.flatnonzero(dd < -1e-12)
        g = np.searchsorted(s, idx, side="right") - 1
        o = np.lexsort((dd[idx], g))
        tro = idx[o][np.r_[0, np.flatnonzero(np.diff(g[o])) + 1]]
        rec, has = t[np.minimum(e, n - 1)], e < n
        end = np.where(has, rec, t[-1])
        out = pl.DataFrame({"start": _dt(t[np.maximum(s - 1, 0)]), "trough": _dt(t[tro]), "rec": _dt(rec), "has": has, "depth": dd[tro], "days": (end - t[np.maximum(s - 1, 0)]) / DAY})
        return out.with_columns(pl.when(pl.col("has")).then(pl.col("rec")).alias("recovery")).select("start", "trough", "recovery", "depth", "days")

    @cached_property
    def drawdowns(self) -> pl.DataFrame:
        """Top drawdown episodes by depth: start (last peak), trough, recovery (null = not recovered), depth (<0), days (peak -> recovery or end)."""
        return self._dd_all.sort("depth").head(self.top)

    @cached_property
    def metrics(self) -> dict:
        r, n, ppy, rp = self.r, len(self.r), self.ppy, self.rf / self.ppy
        with np.errstate(all="ignore"):
            mu, sd = r.mean(), r.std(ddof=1)
            sp = (mu - rp) / sd if sd > 1e-12 else np.nan  # per-period Sharpe; zero volatility = undefined
            se = np.sqrt(ppy) * np.sqrt((1 + 0.5 * sp**2) / n)  # Lo (2002), iid, annualised
            sr = sp * np.sqrt(ppy)
            dsd = np.sqrt(np.mean(np.minimum(r - rp, 0) ** 2))
            days = (self.t[-1] + self.step - self.t[0]) / DAY
            cagr = self.eq[-1] ** (365.25 / days) - 1 if self.eq[-1] > 0 and days > 0 else np.nan
            mdd = float(self.dd.min())
            m2 = np.mean((r - mu) ** 2)
            pos, neg = r[r > 0].sum(), -r[r < 0].sum()
            q = np.quantile(r, 0.05)
            out = {"total_return": self.eq[-1] - 1, "cagr": cagr, "vol": sd * np.sqrt(ppy), "sharpe": sr, "sharpe_se": se, "sharpe_lo": sr - 1.96 * se, "sharpe_hi": sr + 1.96 * se,
                   "sortino": (mu - rp) / dsd * np.sqrt(ppy) if dsd > 0 else np.nan, "calmar": cagr / abs(mdd) if mdd < 0 else np.nan, "max_dd": mdd,
                   "max_dd_days": float(self._dd_all["days"].max()) if self._dd_all.height else 0.0, "avg_period": mu, "best_period": r.max(), "worst_period": r.min(),
                   "hit_rate": (r > 0).sum() / max((r != 0).sum(), 1), "profit_factor": pos / neg if neg > 0 else (np.inf if pos > 0 else np.nan),
                   "skew": np.mean((r - mu) ** 3) / m2**1.5 if m2 > 0 else np.nan, "kurtosis": np.mean((r - mu) ** 4) / m2**2 - 3 if m2 > 0 else np.nan,
                   "var95": q, "cvar95": r[r <= q].mean(), "exposure": self.exposure, "n_periods": n, "periods_per_year": ppy, "n_trades": self.trades.height if self.trades is not None else None}
        return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in out.items()}

    # ---- calendar tables (local time in `tz`) ----
    def _agg(self, col="ret"):
        c = pl.col(col)
        return (c.sum() if self.mode == "fixed" else (c + 1).product() - 1).alias(col)

    @cached_property
    def _cal2(self):  # calendar frame incl. benchmark return column when there is one
        return self.cal.join(self.bret, on="ts", how="left") if self.bret is not None else self.cal

    @cached_property
    def _mlong(self) -> pl.DataFrame:
        return self.cal.group_by("year", "month").agg(self._agg(), pl.len().alias("n")).sort("year", "month")

    @cached_property
    def yearly(self) -> pl.DataFrame:
        """Per local calendar year: ret (compounded or summed per `sizing`), n periods, bench (if a benchmark was given)."""
        c = self._cal2
        a = [self._agg(), *( [self._agg("bench")] if "bench" in c.columns else [])]
        return c.group_by("year").agg(*a, pl.len().alias("n")).sort("year")

    @cached_property
    def monthly(self) -> pl.DataFrame:
        """year x month matrix of period-aggregated returns (null = no data) + `Year`."""
        m, y = self._mlong, self.yearly
        yrs = y["year"].to_numpy()
        z = np.full((len(yrs), 12), np.nan)
        z[np.searchsorted(yrs, m["year"].to_numpy()), m["month"].to_numpy() - 1] = m["ret"].to_numpy()
        return pl.DataFrame({"year": yrs, **{MONTHS[i]: z[:, i] for i in range(12)}, "Year": y["ret"]}).fill_nan(None)

    @cached_property
    def month_of_year(self) -> pl.DataFrame:
        """Seasonality: for each calendar month, mean / median of the monthly returns across years, hit_rate, count."""
        d = self._mlong.group_by("month").agg(pl.col("ret").mean().alias("mean"), pl.col("ret").median().alias("median"), (pl.col("ret") > 0).mean().alias("hit_rate"), pl.len().alias("count")).sort("month")
        return d.with_columns(pl.col("month").map_elements(lambda m: MONTHS[m - 1], return_dtype=pl.String).alias("name"))

    def _stat(self, keys, by):
        a = self.cal.group_by(*keys).agg(self._agg()).group_by(*by).agg(pl.col("ret").mean().alias("mean"), (pl.col("ret") > 0).mean().alias("hit_rate"), pl.len().alias("count")).sort(*by)
        return a

    @cached_property
    def weekday(self) -> pl.DataFrame:
        """Mean DAILY return (bars aggregated to local days) by weekday: weekday 1=Mon, name, mean, hit_rate, count."""
        return self._stat(("year", "month", "day", "wd"), ("wd",)).rename({"wd": "weekday"}).with_columns(pl.col("weekday").map_elements(lambda w: WEEKDAYS[w - 1], return_dtype=pl.String).alias("name"))

    @cached_property
    def hour(self) -> pl.DataFrame | None:
        """Mean HOURLY return (bars aggregated to local hours) by hour of day 0..23: hour, mean, hit_rate, count. None for non-intraday data."""
        return self._stat(("year", "month", "day", "hour"), ("hour",)) if self.intraday else None

    @cached_property
    def hour_weekday(self) -> pl.DataFrame | None:
        """Mean hourly return by (weekday, hour): weekday, hour, mean, hit_rate, count. None for non-intraday data."""
        return self._stat(("year", "month", "day", "hour", "wd"), ("wd", "hour")).rename({"wd": "weekday"}) if self.intraday else None

    @cached_property
    def rolling(self) -> pl.DataFrame:
        """Rolling annualised Sharpe and volatility over `.window` bars (auto: ~3 months, clamped to 20..n/2)."""
        s, w = pl.Series(self.r), self.window
        sd = s.rolling_std(w)
        return pl.DataFrame({"ts": self.returns["ts"], "sharpe": (s.rolling_mean(w) - self.rf / self.ppy) / sd * np.sqrt(self.ppy), "vol": sd * np.sqrt(self.ppy)}).drop_nulls().fill_nan(None)

    @cached_property
    def streaks(self) -> pl.DataFrame:
        """Longest consecutive win/loss periods (zero-return periods skipped): kind, length, start, end, ret."""
        k, ln, rr, a, b = tr.runs(self.r, self.r, self.mode)
        d = pl.DataFrame({"kind": np.where(k > 0, "win", "loss"), "length": ln, "start": _dt(self.t[a.astype(int)]), "end": _dt(self.t[b.astype(int)]), "ret": rr})
        return d.sort("length", descending=True).head(20)

    # ---- trades ----
    @cached_property
    def trade_stats(self) -> dict | None:
        return tr.stats(self.trades, self.mode) if self.trades is not None else None

    @cached_property
    def trade_streaks(self):
        if self.trades is None:
            return None
        r = self.trades["ret"].to_numpy()
        k, ln, *_ = tr.runs(r, r, self.mode)
        return tr.streak_summary(k, ln)

    @cached_property
    def expectancy(self) -> dict:
        e, t = pl.col("_e"), self.trades
        return {"side": tr.by(t, pl.col("side"), self.tz), "weekday": tr.by(t, e.dt.weekday(), self.tz), "hour": tr.by(t, e.dt.hour(), self.tz), "month": tr.by(t, e.dt.month(), self.tz)}

    # ---- benchmark ----
    @cached_property
    def bench(self) -> dict | None:
        """Benchmark stats on the overlapping periods: beta, alpha (annualised Jensen, arithmetic), correlation, up/down capture
        (mean strategy return / mean benchmark return on benchmark up/down periods), tracking error, information ratio, benchmark total/CAGR/Sharpe."""
        if self.bret is None:
            return None
        j = self.returns.join(self.bret, on="ts", how="inner")
        r, b, ppy, rp = j["ret"].to_numpy(), j["bench"].to_numpy(), self.ppy, self.rf / self.ppy
        with np.errstate(all="ignore"):
            beta = np.cov(r, b, ddof=1)[0, 1] / b.var(ddof=1)
            eq_b = np.cumsum(b) + 1 if self.mode == "fixed" else np.cumprod(1 + b)
            days = (j["ts"].dt.epoch("ms").to_numpy()[-1] + self.step - j["ts"].dt.epoch("ms").to_numpy()[0]) / DAY
            up, dn, ex = b > 0, b < 0, r - b
            return {"beta": beta, "alpha": ((r.mean() - rp) - beta * (b.mean() - rp)) * ppy, "correlation": np.corrcoef(r, b)[0, 1],
                    "up_capture": r[up].mean() / b[up].mean() if up.any() else np.nan, "down_capture": r[dn].mean() / b[dn].mean() if dn.any() else np.nan,
                    "tracking_error": ex.std(ddof=1) * np.sqrt(ppy), "information_ratio": ex.mean() * ppy / (ex.std(ddof=1) * np.sqrt(ppy)),
                    "bench_total_return": eq_b[-1] - 1, "bench_cagr": eq_b[-1] ** (365.25 / days) - 1, "bench_sharpe": (b.mean() - rp) / b.std(ddof=1) * np.sqrt(ppy), "n_overlap": len(r)}

    @cached_property
    def bench_equity(self):
        if self.bret is None:
            return None
        b = self.bret["bench"].to_numpy()
        return pl.DataFrame({"ts": self.bret["ts"], "bench": np.cumsum(b) + 1 if self.mode == "fixed" else np.cumprod(1 + b)})

    # ---- Result API ----
    def facts(self) -> dict:
        c, f = self.cal, {}
        f.update(periods=len(self.r), years=c["year"].n_unique(), months=self._mlong.height, days=c.select("year", "month", "day").n_unique(), intraday=self.intraday,
                 benchmark=self.bret is not None, drawdowns=self._dd_all.height)
        return {**f, **(tr.facts(self.trades, self.tz) if self.trades is not None else {"trades": 0})}

    @property
    def data(self) -> dict:
        names = ("returns", "equity", "underwater", "drawdowns", "monthly", "yearly", "month_of_year", "weekday", "hour", "hour_weekday", "rolling", "streaks", "bench", "trades",
                 "trade_stats", "trade_streaks")
        return {"metrics": self.metrics, **{k: v for k in names if (v := getattr(self, k)) is not None}, **({f"expectancy_{k}": v for k, v in self.expectancy.items()} if self.trades is not None else {})}

    def __repr__(self):
        m = self.metrics
        return f"Perf({len(self.r)} periods, total {m['total_return']:+.1%}, CAGR {m['cagr']:+.1%}, Sharpe {m['sharpe']:.2f}, maxDD {m['max_dd']:.1%}, sizing={self.mode})"


# ---- views (tab order: Overview, Calendar, Risk, Time, Trades, Benchmark; Trades views live in qb/trades.py) ----
def _p(v, d=1):
    return "n/a" if v is None or not np.isfinite(v) else f"{v * 100:+.{d}f}%"


def _x(v, d=2):
    return "n/a" if v is None or not np.isfinite(v) else f"{v:.{d}f}"


def _c(v):
    return "gain" if v > 0 else "loss" if v < 0 else "accent"


@view("metrics", tab="Overview")
def _(p):
    m = p.metrics
    return {"Total return": {"value": _p(m["total_return"]), "color": _c(m["total_return"])}, "CAGR": {"value": _p(m["cagr"]), "color": _c(m["cagr"])}, "Volatility (ann.)": _p(m["vol"]).lstrip("+"),
            "Sharpe": {"value": _x(m["sharpe"]), "color": _c(m["sharpe"])}, "Sharpe 95% CI (Lo 2002)": f"[{_x(m['sharpe_lo'])}, {_x(m['sharpe_hi'])}]", "Sortino": _x(m["sortino"]), "Calmar": _x(m["calmar"]),
            "Max drawdown": {"value": _p(m["max_dd"]), "color": "loss"}, "Longest drawdown": f"{m['max_dd_days']:.0f} d", "Avg / best / worst period": f"{_p(m['avg_period'], 3)} / {_p(m['best_period'])} / {_p(m['worst_period'])}",
            "Hit rate": f"{m['hit_rate'] * 100:.1f}%", "Profit factor": _x(m["profit_factor"]), "Skew / excess kurtosis": f"{_x(m['skew'])} / {_x(m['kurtosis'])}",
            "VaR / CVaR 95% (period)": f"{_p(m['var95'], 2)} / {_p(m['cvar95'], 2)}", "Exposure": f"{m['exposure'] * 100:.0f}%", "Periods": f"{m['n_periods']:,}" + (f" ({m['n_trades']:,} trades)" if m["n_trades"] else "")}


@view("notes", tab="Overview", title="Setup and notes")
def _(p):
    st = p.step / DAY
    sp = (p.t[-1] + p.step - p.t[0]) / DAY
    L = [f"Sizing: {p.mode} ({'period return = sum of returns, equity = 1 + cumsum' if p.mode == 'fixed' else 'period returns compound, equity = cumprod(1 + r)'}); equity = growth of 1",
         f"Annualisation: {p.ppy:,.1f} periods/yr ({p.calendar} calendar, bars every {st:g} d)" if st >= 1 else f"Annualisation: {p.ppy:,.0f} periods/yr ({p.calendar} calendar, bars every {p.step / 60000:g} min)",
         f"Sample: {len(p.r):,} periods, {sp:.0f} days, calendar tables in {p.tz}; rf={p.rf:g}/yr; exposure = {p.basis}"]
    if p.trades is not None and p.trades.height < 30:
        L.append(f"CAUTION small sample: only {p.trades.height} trades (< 30), treat every statistic as anecdotal")
    elif len(p.r) < 30:
        L.append(f"CAUTION small sample: only {len(p.r)} periods (< 30)")
    if sp < 365:
        L.append("CAUTION CAGR annualises a sample shorter than one year")
    return "\n".join(L + p.notes), {"height": 120}


@view("equity", tab="Overview", title="Equity (growth of 1)")
def _(p):
    y = {"Strategy": p.eq, **({"Benchmark": (p.bench_equity["ts"], p.bench_equity["bench"])} if p.bench_equity is not None else {})}
    return ch.line(p.equity["ts"], y, fmt=",.2f", ytitle="growth of 1"), {"max_points": 20000, "link": "group"}


@view("underwater", tab="Overview", title="Drawdown (underwater)")
def _(p):
    return ch.area(p.underwater["ts"], p.underwater["drawdown"], name="drawdown", fmt=".0%"), {"max_points": 20000, "link": "group", "height": 240}


@view("monthly_table", tab="Calendar", needs={"months": 2}, title="Monthly returns")
def _(p):
    d = p.monthly
    return d, {"formats": {"year": {"decimals": 0, "thousands": False}, **{c: {"percent": 1} for c in (*MONTHS, "Year")}}, "colors": {c: "diverging" for c in (*MONTHS, "Year")}, "freeze": True, "span": "full"}


@view("monthly_heatmap", tab="Calendar", needs={"months": 2}, title="Monthly returns heatmap")
def _(p):
    d = p.monthly
    z = d.select(MONTHS).to_numpy().astype(float)
    return ch.heatmap(z, MONTHS, [str(y) for y in d["year"]], fmt=".1%", text=[["" if v != v else f"{v * 100:.1f}%" for v in row] for row in z], zmid=0), {"height": 120 + 36 * d.height}


@view("yearly", tab="Calendar", needs={"years": 2}, title="Yearly returns")
def _(p):
    d, y = p.yearly, {"Strategy": p.yearly["ret"]}
    if "bench" in d.columns:
        y["Benchmark"] = d["bench"]
    return ch.bar([str(v) for v in d["year"]], y, fmt=".0%", ytitle="return")


@view("seasonality", tab="Calendar", needs={"years": 2}, title="Seasonality: mean monthly return")
def _(p):
    d = p.month_of_year
    return ch.bar(d["name"], d["mean"], name="mean", fmt=".1%", text=[f"hit {h * 100:.0f}% n={n}" for h, n in zip(d["hit_rate"], d["count"])])


@view("histogram", tab="Risk", needs={"periods": 10}, title="Return distribution")
def _(p):
    r = p.r[p.r != 0] if (p.r == 0).mean() > 0.2 else p.r
    return ch.histogram(r, bins=int(np.clip(2 * np.sqrt(len(r)), 15, 80)), normal=True, fmt=".1%", xtitle="period return" + (" (zero periods excluded)" if len(r) < len(p.r) else ""))


@view("drawdowns", tab="Risk", needs={"drawdowns": 1}, title="Top drawdowns")
def _(p):
    return p.drawdowns, {"formats": {"start": {"datetime": "%Y-%m-%d"}, "trough": {"datetime": "%Y-%m-%d"}, "recovery": {"datetime": "%Y-%m-%d"}, "depth": {"percent": 1}, "days": {"decimals": 0}}, "colors": {"depth": "diverging"}, "height": 300}


@view("rolling", tab="Risk", needs={"periods": 60}, title="Rolling Sharpe and volatility")
def _(p):
    d = p.rolling
    a = ch.line(d["ts"], d["sharpe"], name="Sharpe", ytitle=f"Sharpe ({p.window}-bar window)", fmt=".1f")
    b = ch.line(d["ts"], d["vol"], name="Vol", fmt=".0%")
    b["data"][0]["yaxis"] = "y2"
    return {"data": [*a["data"], *b["data"]], "layout": {**a["layout"], "showlegend": True, "yaxis2": {"overlaying": "y", "side": "right", "tickformat": ".0%", "title": {"text": "volatility (ann.)"}}}}, {"max_points": 20000, "link": "group"}


@view("weekday", tab="Time", needs={"days": 14}, title="Mean daily return by weekday")
def _(p):
    d = p.weekday
    return ch.bar(d["name"], d["mean"], name="mean", fmt=".2%", text=[f"hit {h * 100:.0f}% n={n}" for h, n in zip(d["hit_rate"], d["count"])])


@view("hour", tab="Time", needs={"intraday": True, "days": 2}, title="Mean hourly return by hour of day")
def _(p):
    d = p.hour
    return ch.bar(d["hour"], d["mean"], name="mean", fmt=".3%", xtitle=f"hour ({p.tz})", text=[f"n={n}" for n in d["count"]])


@view("hour_weekday", tab="Time", needs={"intraday": True, "days": 14}, title="Mean hourly return: weekday x hour")
def _(p):
    d = p.hour_weekday
    z = np.full((7, 24), np.nan)
    z[d["weekday"].to_numpy() - 1, d["hour"].to_numpy()] = d["mean"].to_numpy()
    return ch.heatmap(z, list(range(24)), list(WEEKDAYS), fmt=".3%", xtitle=f"hour ({p.tz})", zmid=0), {"height": 340}


@view("benchmark", tab="Benchmark", needs={"benchmark": True}, title="Benchmark comparison")
def _(p):
    b, m = p.bench, p.metrics
    rows = [("Beta", _x(b["beta"])), ("Alpha (annualised)", _p(b["alpha"])), ("Correlation", _x(b["correlation"])), ("Up capture", _x(b["up_capture"])), ("Down capture", _x(b["down_capture"])),
            ("Tracking error", _p(b["tracking_error"]).lstrip("+")), ("Information ratio", _x(b["information_ratio"])), ("Strategy total / CAGR", f"{_p(m['total_return'])} / {_p(m['cagr'])}"),
            ("Benchmark total / CAGR", f"{_p(b['bench_total_return'])} / {_p(b['bench_cagr'])}"), ("Strategy / benchmark Sharpe", f"{_x(m['sharpe'])} / {_x(b['bench_sharpe'])}"), ("Overlapping periods", f"{b['n_overlap']:,}")]
    return pl.DataFrame(rows, schema=["metric", "value"], orient="row"), {"height": 380}


class _Callable(types.ModuleType):  # `qb.perf(...)` works whether or not the submodule was imported first
    def __call__(self, *a, **k):
        return perf(*a, **k)


sys.modules[__name__].__class__ = _Callable
