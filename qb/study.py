"""qb.study: tools for research QUESTIONS ("does the day follow its first candle?", "which hour drifts up?", "what happens after RSI<30?").
Each returns a Result (P4a view registry: `qb.show(res)` shows its charts/tables/notes) with sample sizes, p-values and CIs, so a
pattern is never shown without its evidence. Conventions: `ts` = bar OPEN time (UTC); an event/condition at row t is known at the CLOSE
of bar t; forward returns start at that close. Calendar keys use local time in `tz`. All p-values are single tests: `q` columns are
Benjamini-Hochberg across the groups/cells of ONE study; searching many studies is multiple testing (P6). See docs "Research recipes"."""
import datetime as _dt
import math
import os

import numpy as np
import polars as pl

from . import charts as ch
from . import stats as st
from .result import Result, view

SESSIONS = ((0, "asia"), (8, "europe"), (13, "us"), (21, "late"))  # UTC start hours of the "session" key: asia 00-08, europe 08-13, us 13-21, late 21-24
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def _c(x):
    return pl.col(x) if isinstance(x, str) else x


def _name(e, default):
    try:
        return e if isinstance(e, str) else e.meta.output_name()
    except Exception:
        return default


def key(name, tz="UTC", ts="ts") -> pl.Expr:
    """Calendar key from `ts` in local time `tz`: hour | weekday (1=Mon) | month | year | dom (day of month) | minute | date | session (UTC, see SESSIONS)."""
    t = _c(ts).dt.convert_time_zone(tz) if name != "session" else _c(ts)
    e = {"hour": lambda: t.dt.hour(), "weekday": lambda: t.dt.weekday(), "month": lambda: t.dt.month(), "year": lambda: t.dt.year(), "dom": lambda: t.dt.day(),
         "minute": lambda: t.dt.hour().cast(pl.Int32) * 60 + t.dt.minute(), "date": lambda: t.dt.date(),
         "session": lambda: pl.when(t.dt.hour() < 8).then(pl.lit("asia")).when(t.dt.hour() < 13).then(pl.lit("europe")).when(t.dt.hour() < 21).then(pl.lit("us")).otherwise(pl.lit("late"))}.get(name)
    if e is None:
        raise ValueError(f"unknown key {name!r}: use a column name, a pl.Expr, or one of hour weekday month year dom minute date session")
    return e().alias(name)


def _key(df, k, tz):
    if isinstance(k, pl.Expr):
        return k
    if k in df.columns:
        return pl.col(k)
    return key(k, tz, "ts" if "ts" in df.columns else "date")


def _value(df, value):
    if isinstance(value, str) and value not in df.columns:
        if value == "ret" and "close" in df.columns:
            return (pl.col("close") / pl.col("close").shift(1) - 1).alias("ret")
        raise ValueError(f"value column {value!r} not in {df.columns}")
    return _c(value)


def _tcrit(df, conf=0.95):
    return st._N.inv_cdf(0.5 + conf / 2) if not np.isfinite(df) or df > 2000 else st.t_ppf(0.5 + conf / 2, df)


def _isret(name):
    return any(s in str(name) for s in ("ret", "dd", "rest", "excess"))


def _pc(v, d=2):
    return "n/a" if v is None or not np.isfinite(v) else f"{v * 100:+.{d}f}%"


def _fp(p):
    return "n/a" if p is None or not np.isfinite(p) else ("<0.0001" if p < 1e-4 else f"{p:.4f}")


def _fmt(df, pct, cols_pct, cols_dec=(), cols_p=()):
    f = {c: ({"percent": 3} if pct else {"decimals": 5}) for c in cols_pct if c in df.columns}
    f.update({c: {"decimals": 2} for c in cols_dec if c in df.columns})
    f.update({c: {"decimals": 4} for c in cols_p if c in df.columns})
    return f


def _df(x):
    return x.collect() if isinstance(x, pl.LazyFrame) else x


# ---------------------------------------------------------------- daily
def daily(df, tz="UTC", open_range=1, ts="ts") -> pl.DataFrame:
    """Intraday bars -> one row per LOCAL day (tz): date, ts / last_ts (first / last bar open time), open high low close, ret (close/open-1), ret_cc (vs previous close),
    range ((h-l)/open), dir (+1/-1/0), bars, volume; opening range (open_range = first n bars, or "HH:MM-HH:MM" local window):
    or_open or_high or_low or_close or_ret or_dir or_bars or_end (ts of the last OR bar), and rest_ret/rest_dir = close vs or_close, i.e. the
    part of the day AFTER the opening range. Use rest_* as the outcome when the condition is the opening range (ret contains it: mechanical
    correlation). Days with fewer bars (data start/end, gaps) keep their real `bars` count: filter them yourself."""
    d = _df(df).sort(ts).with_columns(_lt=pl.col(ts).dt.convert_time_zone(tz))
    d = d.with_columns(date=pl.col("_lt").dt.date())
    if isinstance(open_range, int):
        if open_range < 1:
            raise ValueError("open_range must be >= 1 bar or 'HH:MM-HH:MM'")
        orm = pl.int_range(pl.len()).over("date") < open_range
    else:
        try:
            a, b = (_dt.time.fromisoformat(s.strip()) for s in str(open_range).split("-"))
        except ValueError:
            raise ValueError(f"open_range {open_range!r}: use an int (bars) or 'HH:MM-HH:MM' (local time in tz)") from None
        t = pl.col("_lt").dt.time()
        orm = (t >= a) & (t < b)
    d = d.with_columns(_or=orm)
    o = lambda c: pl.col(c).filter(pl.col("_or"))
    agg = [pl.col(ts).first().alias("ts"), pl.col(ts).last().alias("last_ts"), pl.col("open").first(), pl.col("high").max(), pl.col("low").min(), pl.col("close").last(), pl.len().alias("bars"),
           (pl.col("close").first() / pl.col("open").first() - 1).alias("first_ret"), ((pl.col("high").first() - pl.col("low").first()) / pl.col("open").first()).alias("first_range"),
           o("open").first().alias("or_open"), o("high").max().alias("or_high"), o("low").min().alias("or_low"), o("close").last().alias("or_close"),
           pl.col("_or").sum().alias("or_bars"), o(ts).last().alias("or_end")]
    if "volume" in d.columns:
        agg += [pl.col("volume").sum(), pl.col("volume").first().alias("first_volume")]
    sg = lambda e: e.sign().cast(pl.Int8)
    out = d.group_by("date", maintain_order=True).agg(agg).sort("date")
    return out.with_columns(ret=pl.col("close") / pl.col("open") - 1, ret_cc=pl.col("close") / pl.col("close").shift(1) - 1, range=(pl.col("high") - pl.col("low")) / pl.col("open"),
                            or_ret=pl.col("or_close") / pl.col("or_open") - 1, rest_ret=pl.col("close") / pl.col("or_close") - 1).with_columns(
        dir=sg(pl.col("ret")), or_dir=sg(pl.col("or_ret")), rest_dir=sg(pl.col("rest_ret")))


# ---------------------------------------------------------------- bucket
def _expanding_pct(a, min_periods):
    """Share of PAST finite values <= a_t (the current value excluded), NaN before min_periods. Chunked: O(n log n + n*B)."""
    n, out, past, B = len(a), np.full(len(a), np.nan), np.empty(0), 1024
    for s in range(0, n, B):
        c = a[s:s + B]
        ok = np.isfinite(c)
        within = ((c[None, :] <= c[:, None]) & np.tri(len(c), k=-1, dtype=bool) & ok[None, :]).sum(1)
        tot = len(past) + np.r_[0, np.cumsum(ok)[:-1]]
        pct = (np.searchsorted(past, c, side="right") + within) / np.maximum(tot, 1)
        out[s:s + B] = np.where(ok & (tot >= min_periods), pct, np.nan)
        past = np.sort(np.concatenate([past, c[ok]]), kind="stable")
    return out


def bucket(x, q=10, expanding=False, min_periods=100) -> pl.Expr:
    """Quantile bucket 1..q of x. Default: full-sample quantiles (DESCRIPTIVE only: the cut points use the whole history = look-ahead).
    expanding=True: bucket from the share of PAST values <= x_t (null for the first min_periods values) = usable as a trading condition."""
    e, nm = _c(x), f"{_name(x, 'x')}_q{q}"
    if expanding:
        f = lambda s: pl.Series(np.minimum(np.floor(_expanding_pct(s.cast(pl.Float64).fill_null(np.nan).to_numpy(), min_periods) * q), q - 1) + 1).fill_nan(None).cast(pl.Int32)
        return e.map_batches(f, return_dtype=pl.Int32).alias(nm)
    return ((e.rank("min") - 1) * q / e.count()).floor().cast(pl.Int32).add(1).alias(nm)


# ---------------------------------------------------------------- by
class By(Result):
    """qb.study.by result: `.table` (keys, n, mean, median, std, hit, skew, t, p, q, ci_lo, ci_hi, p_hit), `.base` (all rows), `.summary()`."""
    rtype = "study_by"

    def __init__(self, table, keys, value, vs, base, notes):
        self.table, self.keys, self.value, self.vs, self.base, self.notes = table, keys, value, vs, base, notes

    def facts(self):
        return {"groups": self.table.height}

    @property
    def data(self):
        return {"table": self.table, "base": self.base}

    def summary(self):
        t = self.table.sort("p")
        return {"groups": t.height, "n": self.base["n"], "base_mean": self.base["mean"], "min_p": t["p"][0] if t.height else None, "min_q": float(t["q"].min()) if t.height else None,
                "best": str(t[self.keys[0]][0]) if t.height else None, "best_mean": t["mean"][0] if t.height else None, "sig_q05": int((t["q"] < 0.05).sum())}

    def __repr__(self):
        s = self.summary()
        return f"By({'x'.join(self.keys)} -> {self.value}: {s['groups']} groups, n={s['n']:,}, min p={_fp(s['min_p'])}, {s['sig_q05']} with q<0.05)"


def by(df, key, value="ret", tz="UTC", vs="zero", conf=0.95, min_n=30) -> By:
    """Conditional stats of `value` grouped by 1-2 keys (column, pl.Expr, or calendar name: hour weekday month year dom session ...).
    vs="zero": t-test of each group mean vs 0; vs="rest": Welch test vs all other rows (use for seasonality: drift is removed).
    Columns: n mean median std hit (share > 0) skew t p q (BH across groups) ci_lo ci_hi (group mean) p_hit (binomial vs 50%).
    Assumes independent rows: overlapping multi-bar returns inflate t (use non-overlapping data, e.g. daily())."""
    df = _df(df)
    keys = key if isinstance(key, (list, tuple)) else [key]
    if not 1 <= len(keys) <= 2 or vs not in ("zero", "rest"):
        raise ValueError('by: 1 or 2 keys; vs="zero"|"rest"')
    ke = [_key(df, k, tz).alias(_name(k, f"key{i}")) for i, k in enumerate(keys)]
    kn = [_name(k, f"key{i}") for i, k in enumerate(keys)]
    vname = _name(value, "value")
    d0 = df.select(*ke, _value(df, value).alias(vname))
    d = d0.drop_nulls(kn).filter(pl.col(vname).is_finite())
    if d.height == 0:
        raise ValueError("no rows with a finite value")
    v = pl.col(vname)
    gm = d[vname].mean()
    g = d.group_by(kn).agg(n=pl.len(), mean=v.mean(), median=v.median(), std=v.std(), hit=(v > 0).mean(), skew=v.skew(), _s=(v - gm).sum(), _ss=((v - gm) ** 2).sum(), _k=(v > 0).sum()).sort(kn)
    N, SS = d.height, float(((d[vname] - gm) ** 2).sum())
    rows = []
    for n, m, sd, s, ss, k in zip(*(g[c].to_numpy() for c in ("n", "mean", "std", "_s", "_ss", "_k"))):
        se = sd / math.sqrt(n) if n > 1 else np.nan
        if vs == "zero":
            t, df_ = (m / se if se > 0 else np.nan), n - 1
        else:
            nr = N - n
            mr = -s / nr if nr else np.nan
            vr = (SS - ss - nr * mr * mr) / (nr - 1) if nr > 1 else np.nan
            se2 = math.sqrt(sd * sd / n + vr / nr) if n > 1 and nr > 1 else np.nan
            t = (s / n - mr) / se2 if se2 and se2 > 0 else np.nan
            df_ = (sd * sd / n + vr / nr) ** 2 / ((sd * sd / n) ** 2 / (n - 1) + (vr / nr) ** 2 / (nr - 1)) if np.isfinite(t) else np.nan
        h = _tcrit(n - 1, conf) * se if n > 1 else np.nan
        rows.append((t, st._p(t, df_, "two-sided"), m - h, m + h, st.binom_test(int(k), int(n)).p))
    t, p, lo, hi, ph = (np.array(c, dtype=float) for c in zip(*rows))
    g = g.drop("_s", "_ss", "_k").with_columns(t=t, p=p, q=st.bh_fdr(p), ci_lo=lo, ci_hi=hi, p_hit=ph)
    a = d[vname].to_numpy()
    tt = st.t_test(a)
    base = {"n": N, "mean": float(a.mean()), "median": float(np.median(a)), "std": float(a.std(ddof=1)) if N > 1 else np.nan, "hit": float((a > 0).mean()), "t": tt.t, "p": tt.p}
    notes = [f"value: {vname}; groups by {' x '.join(kn)} ({'local time ' + tz if any(isinstance(k, str) and k not in df.columns for k in keys) else 'given columns'}); "
             f"test: {'group mean vs 0 (one-sample t)' if vs == 'zero' else 'group mean vs all other rows (Welch t)'}; CI = {conf:.0%} of the group mean",
             "chart: bars = group mean with CI whiskers, dotted line = mean of all rows; heatmap cells marked * have BH q<0.05",
             f"all rows: n={N:,}, mean {base['mean']:.6g}, hit {base['hit']:.1%}, t {base['t']:.2f}, p {_fp(base['p'])}",
             f"{int((g['p'] < 0.05).sum())} of {g.height} groups have p<0.05 (about {0.05 * g.height:.1f} expected by pure chance); {int((g['q'] < 0.05).sum())} survive BH-FDR q<0.05"]
    if d.height < d0.height:
        notes.append(f"{d0.height - d.height:,} rows dropped (null key, e.g. indicator warm-up, or non-finite value)")
    small = int((g["n"] < min_n).sum())
    if small:
        notes.append(f"CAUTION {small} group(s) with n < {min_n}: anecdotal")
    return By(g, kn, vname, vs, base, notes)


@view("chart", tab="Overview", result="study_by", title="Mean by group")
def _(b):
    t, wd = b.table, lambda vs: [WEEKDAYS[v - 1] for v in vs]
    fmt = ".3%" if _isret(b.value) else None
    if len(b.keys) == 1:
        k = b.keys[0]
        f = ch.bar(wd(t[k]) if k == "weekday" else [str(v) for v in t[k]], t["mean"], name="mean", fmt=fmt, xtitle=k, ytitle=f"mean {b.value}", text=[f"n={n:,}" for n in t["n"]])
        m = t["mean"].to_numpy()
        f["data"][0]["error_y"] = {"type": "data", "symmetric": False, "array": t["ci_hi"].to_numpy() - m, "arrayminus": m - t["ci_lo"].to_numpy()}
        f["layout"]["shapes"] = [{"type": "line", "xref": "paper", "x0": 0, "x1": 1, "y0": b.base["mean"], "y1": b.base["mean"], "line": {"dash": "dot", "width": 1}}]
        return f
    a, c = b.keys
    ys, xs = t[a].unique().sort().to_list(), t[c].unique().sort().to_list()
    z, txt = np.full((len(ys), len(xs)), np.nan), [[""] * len(xs) for _ in ys]
    for r in t.iter_rows(named=True):
        i, j = ys.index(r[a]), xs.index(r[c])
        z[i, j] = r["mean"]
        txt[i][j] = ("*" if r["q"] < 0.05 else "") + f"n={r['n']}"
    return ch.heatmap(z, [str(v) for v in xs], wd(ys) if a == "weekday" else [str(v) for v in ys], fmt=fmt, xtitle=c, text=txt), {"height": 140 + 26 * len(ys)}


@view("table", tab="Overview", result="study_by", title="Group statistics")
def _(b):
    t = b.table
    return t, {"formats": _fmt(t, _isret(b.value), ("mean", "median", "std", "ci_lo", "ci_hi"), ("t", "skew"), ("p", "q", "p_hit")) | {"hit": {"percent": 1}},
               "colors": {"mean": "diverging", "t": "diverging"}, "height": min(520, 90 + 24 * t.height)}


@view("notes", tab="Overview", result="study_by", title="Evidence and caveats")
def _(b):
    return "\n".join(b.notes), {"height": 120}


# ---------------------------------------------------------------- crosstab
class Crosstab(Result):
    """qb.study.crosstab result: `.counts` (wide), `.cells` (a, b, n, row_n, share, base, lift, p, q, ci_lo, ci_hi), `.chi2` (stats.Test),
    `.stability` (period, a, target, n, share, base, diff), `.consistency` (a, target, periods, beat_base, share_beat)."""
    rtype = "study_crosstab"

    def __init__(self, a, b, counts, cells, chi2, stability, consistency, notes):
        self.a, self.b, self.counts, self.cells, self.chi2, self.stability, self.consistency, self.notes = a, b, counts, cells, chi2, stability, consistency, notes

    def facts(self):
        return {"periods": self.stability["period"].n_unique() if self.stability is not None else 0}

    @property
    def data(self):
        return {"counts": self.counts, "cells": self.cells, "stability": self.stability, "consistency": self.consistency}

    def summary(self):
        c = self.cells.sort("p")
        return {"n": self.chi2.n, "chi2_p": self.chi2.p, "cramers_v": self.chi2.cramers_v, "best_cell": f"{c[self.a][0]}->{c[self.b][0]}", "best_share": c["share"][0], "best_lift": c["lift"][0], "best_p": c["p"][0]}

    def __repr__(self):
        return f"Crosstab({self.a} x {self.b}: n={self.chi2.n:,}, chi2 p={_fp(self.chi2.p)}, Cramer's V {self.chi2.cramers_v:.3f})"


def crosstab(df, a, b, time=None, period="year", min_n=20) -> Crosstab:
    """Condition `a` vs outcome `b` (columns or named exprs, e.g. or_dir vs rest_dir from daily()). counts, share = P(b|a), base = P(b),
    lift = share/base, per-cell exact binomial p vs base (+ BH q), chi-square independence test. Stability: for each a-level the outcome with
    the highest lift ("target") is tracked per period (year|quarter|month of `time`, default `date` or `ts`): share vs that period's base;
    an edge that lives in one lucky year shows up here."""
    df = _df(df)
    an, bn = _name(a, "a"), _name(b, "b")
    tcol = time or ("date" if "date" in df.columns else "ts" if "ts" in df.columns else None)
    cols = [_c(a).alias(an), _c(b).alias(bn)] + ([_c(tcol).alias("_t")] if tcol else [])
    d = df.select(cols).drop_nulls([an, bn])
    al, bl = d[an].unique().sort().to_list(), d[bn].unique().sort().to_list()
    cnt = d.group_by(an, bn).len()
    M = np.zeros((len(al), len(bl)))
    for x, y, n in cnt.iter_rows():
        M[al.index(x), bl.index(y)] = n
    rn, base = M.sum(1), M.sum(0) / M.sum()
    cells = []
    for i, x in enumerate(al):
        for j, y in enumerate(bl):
            bt = st.binom_test(int(M[i, j]), int(rn[i]), float(base[j]))
            cells.append({an: x, bn: y, "n": int(M[i, j]), "row_n": int(rn[i]), "share": M[i, j] / rn[i] if rn[i] else np.nan, "base": float(base[j]),
                          "lift": (M[i, j] / rn[i]) / base[j] if rn[i] and base[j] else np.nan, "p": bt.p, "ci_lo": bt.ci_lo, "ci_hi": bt.ci_hi})
    cells = pl.DataFrame(cells)
    cells = cells.with_columns(q=st.bh_fdr(cells["p"].to_numpy()))
    chi = st.chi2_test(M)
    counts = pl.DataFrame({an: al, **{f"{bn}={y}": M[:, j].astype(int) for j, y in enumerate(bl)}, "total": rn.astype(int)})
    stab = cons = None
    notes = [f"chi-square independence: chi2={chi.chi2:.3f}, df={chi.df}, p={_fp(chi.p)}, Cramer's V={chi.cramers_v:.3f}, n={chi.n:,}" + (" (min expected < 5: p unreliable)" if chi.min_expected < 5 else ""),
             f"cells with p<0.05: {int((cells['p'] < 0.05).sum())} of {cells.height}; BH q<0.05: {int((cells['q'] < 0.05).sum())}"]
    if tcol and "_t" in d.columns:
        tt = d["_t"]
        tt = tt.dt.convert_time_zone("UTC") if isinstance(tt.dtype, pl.Datetime) and tt.dtype.time_zone else tt
        per = {"year": tt.dt.year().cast(pl.Utf8), "month": tt.dt.strftime("%Y-%m"), "quarter": tt.dt.year().cast(pl.Utf8) + "-Q" + tt.dt.quarter().cast(pl.Utf8)}[period]
        d = d.with_columns(period=per)
        tgt = {r[an]: r[bn] for r in cells.sort("lift", descending=True, nulls_last=True).unique(an, keep="first").iter_rows(named=True)}
        rows = []
        for (pp,), g in d.group_by("period", maintain_order=True):
            for x in al:
                gx = g.filter(pl.col(an) == x)
                if gx.height:
                    s, bs = float((gx[bn] == tgt[x]).mean()), float((g[bn] == tgt[x]).mean())
                    rows.append({"period": pp, an: x, "target": tgt[x], "n": gx.height, "share": s, "base": bs, "diff": s - bs})
        stab = pl.DataFrame(rows).sort("period", an)
        cons = stab.filter(pl.col("n") >= min_n).group_by(an, "target").agg(periods=pl.len(), beat_base=(pl.col("diff") > 0).sum()).with_columns(share_beat=pl.col("beat_base") / pl.col("periods")).sort(an)
        for r in cons.iter_rows(named=True):
            notes.append(f"{an}={r[an]} -> {bn}={r['target']}: beat its period base in {r['beat_base']} of {r['periods']} {period}s (periods with n>={min_n})")
    return Crosstab(an, bn, counts, cells, chi, stab, cons, notes)


@view("matrix", tab="Overview", result="study_crosstab", title="P(outcome | condition)")
def _(c):
    al, bl = c.counts[c.a].to_list(), c.cells[c.b].unique().sort().to_list()
    z, txt = np.full((len(al), len(bl)), np.nan), [[""] * len(bl) for _ in al]
    for r in c.cells.iter_rows(named=True):
        i, j = al.index(r[c.a]), bl.index(r[c.b])
        z[i, j] = r["lift"] - 1
        txt[i][j] = f"{r['share'] * 100:.1f}% (lift {r['lift']:.2f}, n={r['n']}){'*' if r['q'] < 0.05 else ''}"
    return ch.heatmap(z, [f"{c.b}={v}" for v in bl], [f"{c.a}={v}" for v in al], fmt="+.1%", text=txt, title="colour = lift - 1, * = q<0.05"), {"height": 140 + 50 * len(al)}


@view("cells", tab="Overview", result="study_crosstab", title="Cells: share, lift, binomial p vs base")
def _(c):
    return c.cells, {"formats": {"share": {"percent": 1}, "base": {"percent": 1}, "ci_lo": {"percent": 1}, "ci_hi": {"percent": 1}, "lift": {"decimals": 3}, "p": {"decimals": 4}, "q": {"decimals": 4}},
                     "colors": {"lift": "bar"}, "height": min(420, 90 + 24 * c.cells.height)}


@view("notes", tab="Overview", result="study_crosstab", title="Evidence and caveats")
def _(c):
    return "\n".join(c.notes), {"height": 130}


@view("stability", tab="Stability", needs={"periods": 2}, result="study_crosstab", title="Stability: share minus period base, per period")
def _(c):
    s = c.stability
    ys = {f"{c.a}={x} -> {c.b}={g['target'][0]}": (g["period"], g["diff"]) for (x,), g in s.group_by(c.a, maintain_order=True)}
    return ch.bar(s["period"].unique().sort(), ys, fmt="+.1%", ytitle="share - base")


@view("stability_table", tab="Stability", needs={"periods": 2}, result="study_crosstab", title="Per-period table")
def _(c):
    return c.stability, {"formats": {"share": {"percent": 1}, "base": {"percent": 1}, "diff": {"percent": 1}}, "colors": {"diff": "diverging"}}


# ---------------------------------------------------------------- event
class Event(Result):
    """qb.study.event result: `.horizons` (h, n, mean, base, excess, t, p, ci_lo, ci_hi, hit, base_hit, p_hit, overlap), `.path` (offset, n,
    mean, lo, hi, base), `.events` (ts of the kept events), `.dist` {h, event, base} forward returns at the middle horizon."""
    rtype = "study_event"

    def __init__(self, horizons, path, events, dist, n_raw, notes):
        self.horizons, self.path, self.events, self.dist, self.n_raw, self.notes = horizons, path, events, dist, n_raw, notes

    def facts(self):
        return {"events": self.events.height, "path": self.path.height}

    @property
    def data(self):
        return {"horizons": self.horizons, "path": self.path, "events": self.events}

    def summary(self):
        h = self.horizons
        return {"events": self.events.height, **{f"excess_{r['h']}": r["excess"] for r in h.iter_rows(named=True)}, **{f"p_{r['h']}": r["p"] for r in h.iter_rows(named=True)}}

    def __repr__(self):
        return f"Event({self.events.height} events: " + ", ".join(f"h={r['h']} excess {_pc(r['excess'], 3)} p={_fp(r['p'])}" for r in self.horizons.iter_rows(named=True)) + ")"


def event(df, event, horizons=(1, 5, 15, 60), price="close", baseline="all", min_gap=None, tz="UTC", conf=0.95, side=1) -> Event:
    """Forward returns after `event` (bool expr/column, known at the CLOSE of its bar; entry = that close) at each horizon h (bars):
    r_h = price[t+h]/price[t]-1 (times side=-1 for a short view). baseline "all": unconditional mean over every bar; "matched": mean of bars
    with the same local hour (removes intraday seasonality). excess = event - baseline, t-test of excess vs 0, hit vs baseline hit (binomial).
    Overlap: events closer than h bars share returns, inflating t; `min_gap=g` keeps an event only if >= g bars after the last kept one
    (use g >= max horizon for fully independent windows). Events without h future bars are left out of that horizon."""
    df = _df(df).sort("ts") if "ts" in df.columns else _df(df)
    p = df[price].to_numpy().astype("float64")
    n, hs = len(p), sorted({int(h) for h in horizons})
    ev = df.select(_c(event).fill_null(False).cast(pl.Boolean)).to_series().to_numpy()
    idx = np.flatnonzero(ev)
    n_raw = len(idx)
    if min_gap:
        keep, last = [], -10**18
        for i in idx:
            if i - last >= min_gap:
                keep.append(i)
                last = i
        idx = np.array(keep, dtype=int)
    if baseline == "matched":
        grp = df.select(key("hour", tz)).to_series().to_numpy() if "ts" in df.columns else np.zeros(n, int)
    elif baseline == "all":
        grp = np.zeros(n, int)
    else:
        raise ValueError('baseline must be "all" | "matched"')
    _, gi = np.unique(grp, return_inverse=True)
    fwd = lambda h: np.r_[side * (p[h:] / p[:-h] - 1), np.full(h, np.nan)] if h < n else np.full(n, np.nan)

    def stats(h):
        r = fwd(h)
        ok = np.isfinite(r)
        gm = np.bincount(gi[ok], r[ok], gi.max() + 1) / np.maximum(np.bincount(gi[ok], minlength=gi.max() + 1), 1)
        gh = np.bincount(gi[ok], (r[ok] > 0), gi.max() + 1) / np.maximum(np.bincount(gi[ok], minlength=gi.max() + 1), 1)
        e = idx[ok[idx]] if len(idx) else idx
        return r, e, gm[gi[e]], gh[gi[e]]

    rows, H = [], max(hs)
    for h in hs:
        r, e, b, bh = stats(h)
        x = r[e]
        tt = st.t_test(x - b, conf=conf)
        k, m = int((x > 0).sum()), len(x)
        rows.append({"h": h, "n": m, "mean": float(x.mean()) if m else np.nan, "base": float(b.mean()) if m else np.nan, "excess": tt.estimate, "t": tt.t, "p": tt.p,
                     "ci_lo": tt.ci_lo, "ci_hi": tt.ci_hi, "hit": k / m if m else np.nan, "base_hit": float(bh.mean()) if m else np.nan,
                     "p_hit": st.binom_test(k, m, float(np.clip(bh.mean(), 1e-9, 1 - 1e-9))).p if m else np.nan,
                     "overlap": float((np.diff(e) < h).mean()) if len(e) > 1 else 0.0})
    tab = pl.DataFrame(rows)
    offs = np.unique(np.linspace(1, H, min(H, 240)).astype(int)) if H > 0 else np.array([], int)
    pr = []
    for k in offs:
        r, e, b, _ = stats(int(k))
        x = r[e]
        se = x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else np.nan
        hw = _tcrit(len(x) - 1, conf) * se if len(x) > 1 else np.nan
        pr.append({"offset": int(k), "n": len(x), "mean": float(x.mean()) if len(x) else np.nan, "lo": float(x.mean() - hw) if len(x) > 1 else np.nan, "hi": float(x.mean() + hw) if len(x) > 1 else np.nan, "base": float(b.mean()) if len(x) else np.nan})
    hm = hs[len(hs) // 2]
    r, e, *_ = stats(hm)
    evs = df[idx]["ts"].to_frame("ts") if "ts" in df.columns else pl.DataFrame({"row": idx})
    notes = [f"{n_raw:,} raw events" + (f", {len(idx):,} kept with min_gap={min_gap} bars" if min_gap else "") + f" in {n:,} bars; entry at the close of the event bar, side={side:+d}",
             f"baseline: {'every bar' if baseline == 'all' else 'bars with the same local hour (' + tz + ')'}; excess = event forward return - baseline; CI {conf:.0%}"]
    ov = tab.filter(pl.col("overlap") > 0)
    if ov.height:
        notes.append(f"CAUTION overlapping windows at h={', '.join(map(str, ov['h'].to_list()))} (share of events closer than h: up to {ov['overlap'].max():.0%}): "
                     f"t/p are optimistic; rerun with min_gap={H} for independent windows")
    if len(idx) < 30:
        notes.append(f"CAUTION small sample: {len(idx)} events (< 30)")
    notes.append(f"{int((tab['p'] < 0.05).sum())} of {tab.height} horizons with p<0.05 (horizons are strongly correlated, not independent evidence)")
    return Event(tab, pl.DataFrame(pr), evs, {"h": hm, "event": r[e], "base": r[np.isfinite(r)]}, n_raw, notes)


@view("summary", tab="Overview", result="study_event", title="Event study")
def _(v):
    out = {"Events": f"{v.events.height:,}" + (f" (of {v.n_raw:,})" if v.n_raw != v.events.height else "")}
    for r in v.horizons.iter_rows(named=True):
        out[f"h={r['h']} excess (p)"] = {"value": f"{_pc(r['excess'], 3)} ({_fp(r['p'])})", "color": "gain" if r["excess"] > 0 and r["p"] < 0.05 else "loss" if r["excess"] < 0 and r["p"] < 0.05 else "accent"}
    return out


@view("path", tab="Overview", needs={"path": 2}, result="study_event", title="Mean forward return after the event (CI band) vs baseline")
def _(v):
    p = v.path
    return {"data": [{"type": "scatter", "mode": "lines", "name": "CI high", "x": p["offset"].to_numpy(), "y": p["hi"].to_numpy(), "line": {"width": 0}, "showlegend": False, "hoverinfo": "skip"},
                     {"type": "scatter", "mode": "lines", "name": "CI", "x": p["offset"].to_numpy(), "y": p["lo"].to_numpy(), "line": {"width": 0}, "fill": "tonexty", "hoverinfo": "skip"},
                     {"type": "scatter", "mode": "lines", "name": "event", "x": p["offset"].to_numpy(), "y": p["mean"].to_numpy()},
                     {"type": "scatter", "mode": "lines", "name": "baseline", "x": p["offset"].to_numpy(), "y": p["base"].to_numpy(), "line": {"dash": "dot"}}],
            "layout": {"xaxis": {"title": {"text": "bars after the event"}}, "yaxis": {"tickformat": ".2%", "title": {"text": "mean cumulative return"}}, "showlegend": True}}


@view("horizons", tab="Overview", result="study_event", title="By horizon")
def _(v):
    t = v.horizons
    return t, {"formats": _fmt(t, True, ("mean", "base", "excess", "ci_lo", "ci_hi"), ("t",), ("p", "p_hit")) | {c: {"percent": 1} for c in ("hit", "base_hit", "overlap")},
               "colors": {"excess": "diverging", "t": "diverging"}, "height": 90 + 24 * t.height}


@view("notes", tab="Overview", result="study_event", title="Evidence and caveats")
def _(v):
    return "\n".join(v.notes), {"height": 120}


@view("distribution", tab="Distribution", needs={"events": 5}, result="study_event", title="Forward return distribution (middle horizon)")
def _(v):
    e, b = v.dist["event"], v.dist["base"]
    edges = np.histogram_bin_edges(np.r_[e, np.quantile(b, [0.005, 0.995])], bins=int(np.clip(2 * np.sqrt(len(e)), 15, 60)))
    mid = (edges[:-1] + edges[1:]) / 2
    tr = [{"type": "bar", "name": n, "x": mid, "y": np.histogram(a, edges)[0] / max(len(a), 1), "opacity": 0.6} for n, a in (("event", e), ("baseline", b))]
    return {"data": tr, "layout": {"barmode": "overlay", "bargap": 0.02, "xaxis": {"tickformat": ".1%", "title": {"text": f"forward return, h={v.dist['h']} bars"}}, "yaxis": {"tickformat": ".0%", "title": {"text": "share"}}, "showlegend": True}}


# ---------------------------------------------------------------- relation
class Relation(Result):
    """qb.study.relation result: `.pearson .spearman .ols` (stats.Test), `.bins` (bin, n, x_mean, mean, ci_lo, ci_hi), `.sample` (x, y)."""
    rtype = "study_relation"

    def __init__(self, x, y, pearson, spearman, ols, bins, sample, notes):
        self.x, self.y, self.pearson, self.spearman, self.ols, self.bins, self.sample, self.notes = x, y, pearson, spearman, ols, bins, sample, notes

    def summary(self):
        return {"n": self.pearson.n, "pearson": self.pearson.r, "pearson_p": self.pearson.p, "spearman": self.spearman.r, "spearman_p": self.spearman.p, "slope": self.ols.slope, "slope_p": self.ols.p}

    def __repr__(self):
        return f"Relation({self.x} -> {self.y}: n={self.pearson.n:,}, r={self.pearson.r:.3f} (p={_fp(self.pearson.p)}), rho={self.spearman.r:.3f})"


def relation(df, x, y, bins=10, sample=5000, nw_lags=None, seed=0) -> Relation:
    """y vs x (e.g. funding rate vs next-8h return): Pearson + Spearman (p, CI), OLS (Newey-West with nw_lags, for overlapping y), and mean y per
    full-sample quantile bin of x (descriptive: the bin edges use the whole sample; for a tradable rule use bucket(expanding=True))."""
    df = _df(df)
    xn, yn = _name(x, "x"), _name(y, "y")
    d = df.select(_c(x).cast(pl.Float64).alias(xn), _c(y).cast(pl.Float64).alias(yn)).filter(pl.col(xn).is_finite() & pl.col(yn).is_finite())
    xa, ya = d[xn].to_numpy(), d[yn].to_numpy()
    d = d.with_columns(bucket(xn, bins).alias("bin"))
    bt = d.group_by("bin").agg(n=pl.len(), x_mean=pl.col(xn).mean(), mean=pl.col(yn).mean(), _sd=pl.col(yn).std()).sort("bin")
    hw = np.array([_tcrit(k - 1) if k > 1 else np.nan for k in bt["n"]]) * bt["_sd"].to_numpy() / np.sqrt(bt["n"].to_numpy())
    bt = bt.with_columns(ci_lo=bt["mean"] - hw, ci_hi=bt["mean"] + hw).drop("_sd")
    s = d.sample(min(sample, d.height), seed=seed).select(xn, yn) if d.height else d.select(xn, yn)
    o = st.ols(xa, ya, nw_lags=nw_lags)
    notes = [f"n={len(xa):,}; Pearson r={st.correlation(xa, ya).r:.4f}; OLS slope {o.slope:.4g} (t {o.t:.2f}, p {_fp(o.p)}, R2 {o.r2:.4f}{', Newey-West ' + str(o.nw_lags) + ' lags' if nw_lags else ', classic se'})",
             "bins use full-sample quantiles of x (descriptive, look-ahead); a tiny R2 can still be significant with large n: judge the size, not just p"]
    return Relation(xn, yn, st.correlation(xa, ya), st.correlation(xa, ya, "spearman"), o, bt, s, notes)


@view("metrics", tab="Overview", result="study_relation", title="Relation")
def _(r):
    return {"n": f"{r.pearson.n:,}", "Pearson r (p)": f"{r.pearson.r:.4f} ({_fp(r.pearson.p)})", "Pearson 95% CI": f"[{r.pearson.ci_lo:.4f}, {r.pearson.ci_hi:.4f}]",
            "Spearman rho (p)": f"{r.spearman.r:.4f} ({_fp(r.spearman.p)})", "OLS slope (t)": f"{r.ols.slope:.4g} ({r.ols.t:.2f})", "R2": f"{r.ols.r2:.4f}"}


@view("binned", tab="Overview", result="study_relation", title="Mean y per quantile bin of x (95% CI)")
def _(r):
    b = r.bins
    f = ch.bar([str(v) for v in b["bin"]], b["mean"], name=r.y, fmt=".3%" if _isret(r.y) else None, xtitle=f"{r.x} bin (1 = lowest)", ytitle=f"mean {r.y}", text=[f"n={n:,}" for n in b["n"]])
    m = b["mean"].to_numpy()
    f["data"][0]["error_y"] = {"type": "data", "symmetric": False, "array": b["ci_hi"].to_numpy() - m, "arrayminus": m - b["ci_lo"].to_numpy()}
    return f


@view("scatter", tab="Overview", result="study_relation", title="Scatter (sample) + OLS line")
def _(r):
    s, o = r.sample, r.ols
    f = ch.scatter(s[r.x], s[r.y], name="sample", xtitle=r.x, ytitle=r.y)
    xs = np.array([s[r.x].min(), s[r.x].max()]) if s.height else np.array([0.0, 0.0])
    f["data"].append({"type": "scatter", "mode": "lines", "name": "OLS", "x": xs, "y": o.intercept + o.slope * xs})
    f["data"][0]["marker"] = {"size": 3, "opacity": 0.4}
    return f


@view("notes", tab="Overview", result="study_relation", title="Evidence and caveats")
def _(r):
    return "\n".join(r.notes), {"height": 90}


# ---------------------------------------------------------------- seasonality
class Seasonality(Result):
    """qb.study.seasonality result: `.parts` = {name: By}; each part shows in its own tab."""
    rtype = "study_season"

    def __init__(self, parts):
        self._parts = parts

    def parts(self):
        return list(self._parts.values())

    def __getitem__(self, k):
        return self._parts[k]

    def summary(self):
        return {f"{k}_min_q": v.summary()["min_q"] for k, v in self._parts.items()}

    def show(self, only=None, exclude=None, prefix="", label=None, tab=None):
        names = {"hour": "Hour", "weekday_hour": "Weekday x hour", "weekday": "Weekday", "month": "Month", "dom": "Day of month"}
        return [x for k, v in self._parts.items() for x in v.show(only, exclude, prefix=f"{prefix}{k}:", label=label, tab=names.get(k, k))]

    def __repr__(self):
        return "Seasonality(" + "; ".join(f"{k}: {v!r}" for k, v in self._parts.items()) + ")"


def seasonality(df, value="ret", tz="UTC", vs="rest") -> Seasonality:
    """Shortcut: by() over hour, weekday x hour (intraday data only), weekday, month, day of month, each vs the rest (drift removed)."""
    df = _df(df)
    intraday = "ts" in df.columns and df.height > 2 and float(df["ts"].head(1000).diff().dt.total_milliseconds().drop_nulls().median()) < 86_400_000
    ks = ({"hour": "hour", "weekday_hour": ["weekday", "hour"]} if intraday else {}) | {"weekday": "weekday", "month": "month", "dom": "dom"}
    return Seasonality({n: by(df, k, value, tz=tz, vs=vs) for n, k in ks.items()})


# ---------------------------------------------------------------- data helper + across
def data(symbol="BTCUSDT", interval="1m", market="spot", start=None, end=None, seed=0, **kw):
    """qb.load(...) if the data is stored, else SYNTHETIC GBM bars over the same range (NOT market data) with a warning.
    Returns (df, source_label). For cookbooks/demos that must run everywhere."""
    import qb
    from .data import store
    from .data.binance import DataError
    try:
        return qb.load(symbol, interval, market=market, start=start, end=end, **kw), f"{symbol} {interval} {market} (real, Binance Vision)"
    except (DataError, OSError) as e:
        ms = store.step_ms(interval) or 60_000
        t0 = store.to_dt(start or "2024-01-01")
        t1 = store.to_dt(end) if end else t0 + _dt.timedelta(days=365)
        n = int(min(max((t1 - t0).total_seconds() * 1000 // ms, 100), 600_000))
        print(f"No stored {symbol} {interval} data ({str(e)[:120]}). Using SYNTHETIC data. Get real data: qb.pull('{symbol}', start=..., end=...)")
        return qb.data.synthetic(n, seed=seed, freq=interval, start=t0.strftime("%Y-%m-%d %H:%M"), price=40_000), f"SYNTHETIC GBM {interval}: NOT market data, results mean nothing"


def _summary(out):
    if hasattr(out, "summary") and callable(out.summary):
        out = out.summary()
    elif hasattr(out, "metrics") and isinstance(getattr(out, "metrics"), dict):
        out = out.metrics
    elif hasattr(out, "perf") and hasattr(out.perf, "metrics"):
        out = out.perf.metrics
    if isinstance(out, (int, float, np.number)):
        return {"value": float(out)}
    if isinstance(out, dict):
        return {k: (float(v) if isinstance(v, np.number) else v) for k, v in out.items() if v is None or isinstance(v, (str, bool, int, float, np.number))}
    raise TypeError(f"fn must return a Result, dict or number, got {type(out).__name__}")


class Across(Result):
    """qb.across result: `.table` (symbol, rows, <metrics>, error), `.metric` (column used by the bar chart), `.errors`."""
    rtype = "across"

    def __init__(self, table, metric, notes):
        self.table, self.metric, self.notes = table, metric, notes
        self.errors = table.filter(pl.col("error").is_not_null()).select("symbol", "error")

    def facts(self):
        return {"metric": self.metric is not None, "errors": self.errors.height}

    @property
    def data(self):
        return {"table": self.table}

    def __repr__(self):
        return f"Across({self.table.height} symbols, {self.errors.height} failed, metric={self.metric})"


def across(symbols, fn, interval="1h", market="spot", start=None, end=None, workers=None, progress=True, metric=None, loader=None, **load_kw) -> Across:
    """Run fn(df) on every symbol (df = qb.load(symbol, interval, market, start, end, **load_kw)). fn returns a Result (its .summary() / .metrics),
    a dict of scalars or a number. One failing symbol never stops the others: its error goes to the `error` column. Threads (`workers`,
    default min(4, cpus)); a live qb.progress card; Ctrl+C/Stop leaves no partial files (nothing is written until the end).
    Do not qb.show inside fn (cards from threads interleave). Picking the best of N symbols is selection bias: judge the whole table."""
    import qb
    from concurrent.futures import ThreadPoolExecutor, as_completed
    syms = [symbols] if isinstance(symbols, str) else list(symbols)
    load = loader or (lambda s: qb.load(s, interval, market=market, start=start, end=end, **load_kw))
    rows, bad = {}, 0

    def one(s):
        try:
            df = load(s)
            return {"symbol": s, "rows": df.height if hasattr(df, "height") else None, **_summary(fn(df)), "error": None}
        except Exception as e:
            return {"symbol": s, "error": f"{type(e).__name__}: {str(e)[:200]}"}

    with ThreadPoolExecutor(max_workers=workers or min(4, os.cpu_count() or 1)) as ex:
        fut = {ex.submit(one, s): s for s in syms}
        try:
            for i, f in enumerate(as_completed(fut), 1):
                r = f.result()
                rows[r["symbol"]] = r
                bad += r["error"] is not None
                if progress:
                    qb.progress(i, len(syms), id="across", title="Across symbols", label=f"{r['symbol']} done ({bad} failed)")
        except KeyboardInterrupt:
            for f in fut:
                f.cancel()
            print(f"across: interrupted after {len(rows)} of {len(syms)} symbols")
    out = [rows.get(s, {"symbol": s, "error": "not run (interrupted)"}) for s in syms]
    cols = list(dict.fromkeys(k for r in out for k in r if k != "error")) + ["error"]
    tab = pl.DataFrame([{c: r.get(c) for c in cols} for r in out], infer_schema_length=None)
    num = [c for c in tab.columns if tab[c].dtype.is_numeric() and c != "rows"]
    metric = metric if metric in tab.columns else next((c for c in ("sharpe", "excess", "best_mean", "mean", "total_return", "value") if c in num), num[0] if num else None)
    notes = [f"{tab.height - tab['error'].is_not_null().sum()} of {tab.height} symbols ok; interval {interval}, market {market}, {start or 'start'} .. {end or 'end'}",
             "selection bias: the best of many symbols looks good by chance; look at the share that agree and include delisted symbols (survivorship)"]
    return Across(tab, metric, notes)


@view("table", tab="Overview", result="across", title="Per symbol")
def _(a):
    t = a.table
    return t, {"colors": {a.metric: "diverging"} if a.metric and t[a.metric].dtype.is_float() else {}, "freeze": True, "height": min(560, 90 + 24 * t.height)}


@view("bar", tab="Overview", needs={"metric": True}, result="across", title="Metric by symbol")
def _(a):
    t = a.table.filter(pl.col(a.metric).is_not_null()).sort(a.metric, descending=True)
    return ch.bar(t["symbol"], t[a.metric], name=a.metric, ytitle=a.metric)


@view("errors", tab="Overview", needs={"errors": 1}, result="across", title="Failed symbols")
def _(a):
    return a.errors, {"height": min(300, 90 + 24 * a.errors.height)}


@view("notes", tab="Overview", result="across", title="Notes")
def _(a):
    return "\n".join(a.notes), {"height": 80}
