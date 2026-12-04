"""Time and sequence charts (P5a Tier A): line family, slope/bump, run/control charts, candlestick/OHLC, pareto."""
import numpy as np

from . import L, _cat, _pl, agg, arr, chart, clean, demo, lab, line as _line, split


def series(df, r, o, pct_ok=True):
    """[(name, x, y)] per colour level and y column: sorted by x, duplicate x (or an explicit agg) aggregated, then window (rolling mean) and normalize
    (percent = % change from the first value, zscore)."""
    pl, x, c = _pl(), r["x"], r.get("color")
    out = []
    for lb, d in split(df, c, 30):
        for y in r["y"]:
            t = d.select(x, y).drop_nulls(x)
            t = agg(t, [x], y, o) if o.get("agg") or t[x].is_duplicated().any() else t.select(pl.col(x), pl.col(y).cast(pl.Float64).alias("v")).sort(x)
            v = t["v"]
            if o.get("window"):
                v = v.rolling_mean(o["window"])
            v = v.to_numpy()
            if o.get("normalize") == "percent" and pct_ok:
                f = v[np.isfinite(v)]
                v = (v / f[0] - 1) * 100 if len(f) and f[0] else v
            elif o.get("normalize") == "zscore":
                v = (v - np.nanmean(v)) / (np.nanstd(v) or 1)
            out.append((lb + (" " if lb and len(r["y"]) > 1 else "") + (y if len(r["y"]) > 1 or not lb else ""), arr(t[x]), v))
    return out


def _lines(df, r, o, mode="lines", shape=None, fill=None, stack=False, hover=None):
    ser = series(df, r, o, pct_ok=not stack)
    sp = _line(ser[0][1], {n: (x, v) for n, x, v in ser}, mode=mode, shape=shape, fill=fill, xtitle=r["x"], ytitle=", ".join(r["y"]) + (f" ({o['normalize']})" if o.get("normalize") in ("percent", "zscore") else ""), fmt=o.get("fmt"))
    _cat(sp["layout"]["xaxis"], ser[0][1])
    if o.get("log"):
        sp["layout"]["yaxis"]["type"] = "log"
    if hover:
        sp["layout"]["hovermode"] = hover
    if stack:
        for t in sp["data"]:
            t["stackgroup"] = "one"
            if o.get("normalize") == "percent":
                t["groupnorm"] = "percent"
    return sp


@chart("line", "time", "x:time|num|cat y:num* color:cat?", sample=demo("ts", x="ts", y="price", color="sym"))
def line(df, r, o):
    """Lines of y over x (several y columns and/or a colour split); window=N rolling mean, normalize=percent|zscore, agg for duplicate x; long series are LTTB-thinned with zoom LOD."""
    return _lines(df, r, o)


@chart("multi_line", "time", "x:time|num|cat y:num* color:cat?", sample=demo("ts", x="ts", y="price", color="sym", normalize="percent"))
def multi_line(df, r, o):
    """Several series compared on one axis with a shared hover (normalize=percent rebases to % change from the first value)."""
    return _lines(df, r, o, hover="x unified")


@chart("step", "time", "x:time|num|cat y:num* color:cat?", sample=demo("ts", x="ts", y="volume", color="sym", window=5))
def step(df, r, o):
    """Step (hv) lines: values that hold until the next observation (positions, funding rates, regimes)."""
    return _lines(df, r, o, shape="hv")


@chart("area", "time", "x:time|num|cat y:num* color:cat?", sample=demo("ts", x="ts", y="volume", color="sym"))
def area(df, r, o):
    """Lines filled to zero."""
    return _lines(df, r, o, fill="tozeroy")


@chart("stacked_area", "time", "x:time|num|cat y:num* color:cat?", sample=demo("ts", x="ts", y="volume", color="sym", normalize="percent"))
def stacked_area(df, r, o):
    """Areas stacked on top of each other; normalize=percent gives shares of the total (100% stack)."""
    return _lines(df, r, o, stack=True)


@chart("slope", "time", "x:cat|time|num y:num color:cat", sample=demo("cat", x="period", y="value", color="item", agg="sum"))
def slope(df, r, o):
    """Change of each series between the first and last x (two columns of values joined by lines; gain/loss coloured, top=N largest moves)."""
    g = agg(df, [r["color"], r["x"]], r["y"], {**o, "top": None})
    xs = g[r["x"]].unique().sort().to_list()
    if len(xs) < 2:
        raise ValueError("slope needs at least two distinct x values")
    a, b = xs[0], xs[-1]
    rows = []
    for k, d in g.partition_by(r["color"], as_dict=True).items():
        m = dict(zip(d[r["x"]].to_list(), d["v"].to_list()))
        if a in m and b in m:
            rows.append((str(k[0]), m[a], m[b]))
    rows = sorted(rows, key=lambda t: -abs(t[2] - t[1]))[:o.get("top", 30)]
    xl = [str(a), str(b)]
    return {"data": [{"type": "scatter", "mode": "lines+markers+text", "name": n, "x": xl, "y": [v0, v1], "text": [f"{n} {v0:.3g}", f"{v1:.3g}"], "textposition": ["middle left", "middle right"],
                      "line": {"color": "@gain" if v1 >= v0 else "@loss"}, "marker": {"color": "@gain" if v1 >= v0 else "@loss", "size": 7}} for n, v0, v1 in rows],
            "layout": L(r, o, xaxis={"type": "category", "range": [-0.5, 1.5]}, showlegend=False)}


@chart("bump", "time", "x:time|num|cat y:num color:cat", opts=("ascending",), sample=demo("ts", x="hour", y="ret", color="sym"))
def bump(df, r, o):
    """Rank of every series at each x (1 = highest y, ascending=True flips it); top=N keeps the N series with the best average rank."""
    pl = _pl()
    g = agg(df, [r["color"], r["x"]], r["y"], {**o, "top": None})
    keep = g.group_by(r["color"]).agg(pl.col("v").mean()).sort("v", descending=not o.get("ascending")).head(o.get("top", 10))[r["color"]].to_list()
    g = g.filter(pl.col(r["color"]).is_in(keep)).with_columns(pl.col("v").rank("ordinal", descending=not o.get("ascending")).over(r["x"]).alias("rank"))
    tr = [{"type": "scatter", "mode": "lines+markers", "name": str(k[0]), "x": arr(d[r["x"]]), "y": d["rank"].to_numpy(), "line": {"shape": "spline", "width": 3}, "marker": {"size": 8}} for k, d in g.sort(r["x"]).partition_by(r["color"], as_dict=True, maintain_order=True).items()]
    return {"data": tr, "layout": L(r, o, y="rank", yaxis={"autorange": "reversed", "dtick": 1}, showlegend=True)}


def _xy(df, r):
    pl = _pl()
    d = df.select([r["x"], r["y"]] if r.get("x") else [r["y"]]).drop_nulls()
    d = d.filter(pl.col(r["y"]).cast(pl.Float64).is_finite())
    return (arr(d[r["x"]]) if r.get("x") else np.arange(d.height)), d[r["y"]].cast(pl.Float64).to_numpy()


@chart("run_chart", "time", "x:time|num? y:num", sample=demo("btc", x="ts", y="ret"))
def run_chart(df, r, o):
    """Values in time order with the median line; runs of points on one side of the median reveal shifts and trends."""
    x, y = _xy(df, r)
    md = float(np.median(y))
    s = np.sign(y - md)
    s = s[s != 0]
    runs = int(1 + (np.diff(s) != 0).sum()) if len(s) else 0
    return {"data": [{"type": "scatter", "mode": "lines+markers", "name": r["y"], "x": x, "y": y, "marker": {"size": 4}},
                     {"type": "scatter", "mode": "lines", "name": f"median {md:.4g} ({runs} runs)", "x": x[[0, -1]], "y": [md, md], "line": {"color": "@amber", "dash": "dash"}}], "layout": L(r, o, x=r.get("x") or "row")}


@chart("control_chart", "time", "x:time|num? y:num", opts=("baseline",), sample=demo("btc", x="ts", y="ret", baseline=120))
def control_chart(df, r, o):
    """Individuals (I-MR) chart: centre line, limits at +-3 sigma with sigma = mean moving range / 1.128, out-of-control points flagged; baseline=N fixes the limits on the first N points."""
    x, y = _xy(df, r)
    base = y[:int(o["baseline"])] if o.get("baseline") else y
    if len(base) < 3:
        raise ValueError("control_chart needs at least 3 points")
    cl, sig = float(base.mean()), float(np.abs(np.diff(base)).mean() / 1.128)
    ucl, lcl = cl + 3 * sig, cl - 3 * sig
    bad = (y > ucl) | (y < lcl)
    ends = x[[0, -1]]
    lim = lambda n, v, c, d: {"type": "scatter", "mode": "lines", "name": n, "x": ends, "y": [v, v], "line": {"color": c, "dash": d}}
    return {"data": [{"type": "scatter", "mode": "lines+markers", "name": r["y"], "x": x, "y": y, "marker": {"size": 4}}, lim("CL", cl, "@dim", "solid"), lim("UCL", ucl, "@loss", "dash"), lim("LCL", lcl, "@loss", "dash"),
                     {"type": "scatter", "mode": "markers", "name": f"out of control ({int(bad.sum())})", "x": x[bad], "y": y[bad], "marker": {"color": "@loss", "size": 9, "symbol": "circle-open", "line": {"width": 2}}}],
            "layout": L(r, o, x=r.get("x") or "row")}


def _ohlc(df, r, o, kind):
    pl = _pl()
    cols = [r[k] for k in ("x", "open", "high", "low", "close")] + ([r["volume"]] if r.get("volume") else [])
    d = clean(df, cols).sort(r["x"])
    n, sampled = d.height, None
    if n > 5000:  # aggregate consecutive bars (first open, max high, min low, last close): never ship 100k candles
        k = -(-n // 5000)
        d = d.with_columns((pl.int_range(pl.len()) // k).alias("_g")).group_by("_g", maintain_order=True).agg(
            pl.col(r["x"]).first(), pl.col(r["open"]).first(), pl.col(r["high"]).max(), pl.col(r["low"]).min(), pl.col(r["close"]).last(), *([pl.col(r["volume"]).sum()] if r.get("volume") else []))
        sampled = [n, d.height]
    x = arr(d[r["x"]])
    tr = [{"type": kind, "x": x, "open": arr(d[r["open"]]), "high": arr(d[r["high"]]), "low": arr(d[r["low"]]), "close": arr(d[r["close"]]), "name": "price"}]
    lay = L(r, o, x=r["x"], y=r["close"], xaxis={"rangeslider": {"visible": False}}, showlegend=False)
    if r.get("volume"):
        tr.append({"type": "bar", "x": x, "y": arr(d[r["volume"]]), "yaxis": "y2", "name": "volume", "marker": {"color": "@dim/45"}})
        lay["yaxis"]["domain"], lay["yaxis2"] = [0.24, 1], {"domain": [0, 0.2], "title": {"text": "volume"}}
    return {"data": tr, "layout": lay, **({"sampled": sampled} if sampled else {})}


_OHLC = "x:time|num|cat open:num high:num low:num close:num volume:num?"


@chart("candlestick", "time", _OHLC, sample=demo("ohlc", x="ts", open="open", high="high", low="low", close="close", volume="volume"))
def candlestick(df, r, o):
    """Candles (viewer colours up/down); optional volume panel; more than 5000 bars are aggregated (badge `sampled`)."""
    return _ohlc(df, r, o, "candlestick")


@chart("ohlc", "time", _OHLC, sample=demo("ohlc", x="ts", open="open", high="high", low="low", close="close"))
def ohlc(df, r, o):
    """OHLC bars (open tick left, close tick right)."""
    return _ohlc(df, r, o, "ohlc")


@chart("pareto", "time", "x:cat y:num?", sample=demo("cat", x="item", y="loss", agg="sum"))
def pareto(df, r, o):
    """Bars sorted by size plus the cumulative share (right axis, ends at 100%); top=N (default 15) keeps the largest and folds the rest into Other."""
    g = agg(df, [r["x"]], r.get("y"), {"top": 15, **o}, "sum")
    big = g.drop_nulls("v").sort("v", descending=True)
    v = big["v"].to_numpy()
    if len(v) and v.min() < 0:
        raise ValueError("pareto needs non-negative values")
    labs = [str(a) for a in big[r["x"]].to_list()]
    cum = 100 * np.cumsum(v) / v.sum() if v.sum() else np.zeros(len(v))
    return {"data": [{"type": "bar", "x": labs, "y": v, "name": f"{o.get('agg', 'sum')}({r['y']})" if r.get("y") else "count"},
                     {"type": "scatter", "mode": "lines+markers", "x": labs, "y": cum, "yaxis": "y2", "name": "cumulative %", "hovertemplate": "%{x}<br>%{y:.1f}%<extra></extra>"}],
            "layout": L(r, o, xaxis={"type": "category"}, yaxis2={"overlaying": "y", "side": "right", "range": [0, 105], "ticksuffix": "%", "showgrid": False},
                        shapes=[{"type": "line", "xref": "paper", "x0": 0, "x1": 1, "yref": "y2", "y0": 80, "y1": 80, "line": {"dash": "dot", "color": "@amber"}}])}


# ======================= P5b Tier B: calendar heatmap, gantt, spiral, streamgraph, sparkline grid =======================
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
DAYS = "Mon Tue Wed Thu Fri Sat Sun".split()


def _rw(n, seed, drift=0.0, vol=0.01):
    return 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(drift, vol, n)))


def cal_grid(dates, values):
    """Dates (datetime64[D]) + values -> {year: (z[7 weekdays Mon..Sun][54 weeks], date text, [(week, month index)])}; weeks start on Monday and week 0
    holds Jan 1 (GitHub-style layout). Days without data are NaN."""
    d = np.asarray(dates).astype("datetime64[D]")
    yr = d.astype("datetime64[Y]")
    jan1 = yr.astype("datetime64[D]")
    wd1 = (jan1.astype(int) + 3) % 7  # 1970-01-01 was a Thursday: Monday = 0
    week, wd = ((d - jan1).astype(int) + wd1) // 7, (d.astype(int) + 3) % 7
    out = {}
    for y in np.unique(yr):
        m = yr == y
        z, t = np.full((7, 54), np.nan), np.full((7, 54), "", dtype=object)
        z[wd[m], week[m]], t[wd[m], week[m]] = np.asarray(values, float)[m], np.datetime_as_string(d[m], "D")
        j1 = np.datetime64(str(y), "D")
        firsts = [(int(((np.datetime64(f"{y}-{k:02d}-01", "D") - j1).astype(int) + (j1.astype(int) + 3) % 7) // 7), k - 1) for k in range(1, 13)]
        out[int(str(y))] = (z, t, firsts)
    return out


def _s_cal():
    pl, rng = _pl(), np.random.default_rng(5)
    d = np.datetime64("2023-01-01") + np.arange(540)
    return pl.DataFrame({"date": d.astype("datetime64[ms]"), "ret": rng.standard_t(4, 540) * 0.02}), {"x": "date", "y": "ret", "agg": "sum"}


@chart("calendar_heatmap", "time", "x:time y:num", tier="B", sample=_s_cal)
def calendar_heatmap(df, r, o):
    """GitHub-style calendar: one cell per day (weeks across, Mon..Sun down, one panel per year, newest 8), agg (default sum) of y per day, month labels on top; diverging scale when values cross 0."""
    pl = _pl()
    d = df.select(pl.col(r["x"]).dt.date().alias("_d"), pl.col(r["y"]).cast(pl.Float64).alias("_v")).drop_nulls()
    g = agg(d, ["_d"], "_v", o, "sum").filter(pl.col("v").is_finite())
    if not g.height:
        raise ValueError("no finite values")
    grids = cal_grid(g["_d"].to_numpy(), g["v"].to_numpy())
    ys = sorted(grids)[-8:]
    v = g["v"].to_numpy()
    lo, hi, n = float(v.min()), float(v.max()), len(ys)
    gap = 0.07 / max(n - 1, 1) if n > 1 else 0
    h = (1 - gap * (n - 1)) / n
    lay, tr, ann = {}, [], []
    for i, y in enumerate(ys):
        z, t, firsts = grids[y]
        top = 1 - i * (h + gap)
        k = "" if i == 0 else str(i + 1)
        lay["yaxis" + k] = {"domain": [top - h, top], "tickvals": list(range(7)), "ticktext": DAYS, "range": [6.5, -0.5], "showgrid": False, "zeroline": False, "fixedrange": True}
        lay["xaxis" + k] = {"domain": [0, 1], "anchor": "y" + k, "range": [-0.5, 53.5], "side": "top", "tickvals": [w for w, _ in firsts], "ticktext": [MONTHS[m] for _, m in firsts], "showgrid": False, "zeroline": False, "fixedrange": True}
        ann.append({"text": str(y), "xref": "paper", "yref": "paper", "x": 1, "y": top - h, "xanchor": "right", "yanchor": "top", "showarrow": False})
        tr.append({"type": "heatmap", "name": str(y), "z": z, "x": np.arange(54), "y": np.arange(7), "text": t, "xgap": 2, "ygap": 2, "hoverongaps": False, "zmin": lo, "zmax": hi, "showscale": i == 0,
                   "hovertemplate": "%{text}<br>%{z:.4g}<extra></extra>", "xaxis": "x" + k, "yaxis": "y" + k, **({"zmid": 0} if lo < 0 < hi else {})})
    return {"data": tr, "layout": {**lay, "annotations": ann, "showlegend": False}}


def _s_gantt():
    pl, rng = _pl(), np.random.default_rng(6)
    names = ["Data pull", "Feature build", "Backtest", "Walk-forward", "Review", "Paper trade", "Deploy"]
    s = np.datetime64("2024-03-01") + np.cumsum(rng.integers(2, 9, 7)).astype("timedelta64[D]")
    e = s + rng.integers(5, 20, 7).astype("timedelta64[D]")
    return pl.DataFrame({"task": names, "start": s.astype("datetime64[ms]"), "end": e.astype("datetime64[ms]"), "phase": ["data", "data", "research", "research", "gate", "live", "live"]}), {"task": "task", "start": "start", "end": "end", "color": "phase"}


@chart("gantt", "time", "task:cat start:time end:time color:cat?", tier="B", sample=_s_gantt)
def gantt(df, r, o):
    """Timeline of bars from start to end, one row per task in data order (a task repeated = several bars on its row, e.g. trades per symbol); optional colour split. Rows with end < start are rejected."""
    pl, tk = _pl(), r["task"]
    d = clean(df, [tk, r["start"], r["end"]] + ([r["color"]] if r.get("color") else []))
    d = d.with_columns(pl.col(r["start"]).dt.replace_time_zone(None).alias("_s"), pl.col(r["end"]).dt.replace_time_zone(None).alias("_e"))
    dur = (d["_e"] - d["_s"]).dt.total_milliseconds()
    if (dur < 0).any():
        raise ValueError(f"{int((dur < 0).sum())} rows have end < start")
    if d.height > 5000:
        raise ValueError(f"gantt draws one bar per row (at most 5000, got {d.height}); filter or aggregate first")
    d = d.with_columns(dur.alias("_dur"))
    rows = d[tk].cast(pl.Utf8).unique(maintain_order=True).to_list()
    tr = []
    for nm, p in split(d, r.get("color"), 30):
        s, e = (np.datetime_as_string(p[c].to_numpy().astype("datetime64[ms]"), "ms") for c in ("_s", "_e"))
        tr.append({"type": "bar", "orientation": "h", "name": nm or tk, "y": lab(p[tk]), "x": p["_dur"].to_numpy(), "base": s, "customdata": np.c_[s, e, p["_dur"].to_numpy() / 864e5], "width": 0.6,
                   "hovertemplate": "%{y}<br>%{customdata[0]} to %{customdata[1]}<br>%{customdata[2]:.3g} days<extra></extra>"})
    return {"data": tr, "layout": L(r, o, x="time", y=tk, barmode="overlay", showlegend=len(tr) > 1, xaxis={"type": "date"}, yaxis={"type": "category", "categoryorder": "array", "categoryarray": rows, "autorange": "reversed"})}


def spiral_pos(x, period):
    """x (datetime64 or numbers) -> (turn, fraction of the period elapsed in [0, 1)). Calendar periods day|week|month|year align to the calendar; a number = a period length in x units."""
    if np.asarray(x).dtype.kind == "M":
        t = np.asarray(x).astype("datetime64[ms]")
        if period in ("day", "week"):
            s = t.astype("datetime64[D]")
            if period == "week":
                s = s - ((s.astype(int) + 3) % 7).astype("timedelta64[D]")
            ln, st = np.timedelta64(1 if period == "day" else 7, "D").astype("timedelta64[ms]").astype(float), s.astype("datetime64[ms]")
            tn = ((st - st.min()).astype(float) / ln).round()
            return tn, (t - st).astype(float) / ln
        u = {"month": "M", "year": "Y"}[period]
        s = t.astype(f"datetime64[{u}]")
        a, b = s.astype("datetime64[ms]"), (s + np.timedelta64(1, u)).astype("datetime64[ms]")
        return (s - s.min()).astype(float), (t - a).astype(float) / (b - a).astype(float)
    v = np.asarray(x, float)
    q = (v - np.nanmin(v)) / float(period)
    return np.floor(q), q - np.floor(q)


def _s_spiral():
    pl, rng = _pl(), np.random.default_rng(7)
    d = np.datetime64("2021-01-01") + np.arange(1095)
    return pl.DataFrame({"date": d.astype("datetime64[ms]"), "vol": 40 + 15 * np.sin(2 * np.pi * (d - d[0]).astype(float) / 365.25 - 1) + rng.normal(0, 4, 1095)}), {"x": "date", "y": "vol", "period": "year"}


@chart("spiral", "time", "x:time|num y:num", opts=("period",), tier="B", sample=_s_spiral)
def spiral(df, r, o):
    """Spiral plot: time winds outwards, one turn per period (period=day|week|month|year or a number in x units; default from the span); colour = y, so seasonality shows as a coloured spoke."""
    d = clean(df, [r["x"], r["y"]]).sort(r["x"])
    samp = None
    if d.height > 20_000:  # evenly spaced rows keep the spiral readable
        k = -(-d.height // 20_000)
        d, samp = d.gather_every(k), [d.height, -(-d.height // k)]
    x, y = arr(d[r["x"]]), d[r["y"]].cast(float).to_numpy()
    p = o.get("period")
    if np.asarray(x).dtype.kind == "M":
        span = (x[-1] - x[0]).astype("timedelta64[D]").astype(float)
        p = p or ("year" if span >= 730 else "month" if span >= 90 else "week" if span >= 21 else "day")
        if p not in ("day", "week", "month", "year"):
            raise ValueError("spiral period for a time axis must be day|week|month|year")
    elif not p:
        raise ValueError("spiral needs period=<length in x units> for a numeric x")
    turn, fr = spiral_pos(x, p)
    rad, th, kind = turn + fr + 0.5, fr * 360, "scatterpolargl" if len(d) > 5000 else "scatterpolar"
    ticks = {"year": ([i / 12 * 360 for i in range(12)], MONTHS), "week": ([i / 7 * 360 for i in range(7)], DAYS), "day": ([i * 90 for i in range(4)], ["00h", "06h", "12h", "18h"])}.get(p)
    ang = {"direction": "clockwise", "rotation": 90, **({"tickmode": "array", "tickvals": ticks[0], "ticktext": ticks[1]} if ticks else {})}
    lab_x = [str(v)[:16].replace("T", " ") for v in x] if np.asarray(x).dtype.kind == "M" else x
    return {"data": [{"type": kind, "mode": "lines", "theta": th, "r": rad, "line": {"color": "@dim/30", "width": 1}, "hoverinfo": "skip", "showlegend": False},
                     {"type": kind, "mode": "markers", "name": r["y"], "theta": th, "r": rad, "customdata": np.c_[lab_x, y] if kind == "scatterpolar" else None, "text": lab_x, "hovertemplate": "%{text}<br>%{marker.color:.4g}<extra></extra>",
                      "marker": {"size": 7, "color": y, "showscale": True, "colorbar": {"title": {"text": r["y"]}}}}],
            "layout": {"polar": {"angularaxis": ang, "radialaxis": {"range": [0, float(turn.max()) + 1.2], "title": {"text": f"turn (1 per {p})"}}}, "showlegend": False}, **({"sampled": samp} if samp else {})}


def wide(df, x, color, y, top=12):
    """Long -> wide: (sorted x values, [series names], matrix[series][x]) with sums per (x, series); only the `top` biggest series are kept, the rest become 'Other'."""
    pl = _pl()
    g = df.select(x, color, y).drop_nulls().with_columns(pl.col(color).cast(pl.Utf8), pl.col(y).cast(pl.Float64)).group_by([x, color]).agg(pl.col(y).sum().alias("v"))
    tot = g.group_by(color).agg(pl.col("v").abs().sum().alias("t")).sort("t", descending=True)
    keep = tot[color].to_list()[:top]
    if len(tot) > top:
        g = g.with_columns(pl.when(pl.col(color).is_in(keep)).then(pl.col(color)).otherwise(pl.lit("Other")).alias(color)).group_by([x, color]).agg(pl.col("v").sum())
        keep += ["Other"]
    xs = g[x].unique().sort()
    xi, si = {v: i for i, v in enumerate(xs.to_list())}, {v: i for i, v in enumerate(keep)}
    m = np.zeros((len(keep), len(xs)))
    for a, b, v in zip(g[x].to_list(), g[color].to_list(), g["v"].to_list()):
        m[si[b], xi[a]] += v
    return arr(xs), keep, m


def stream_baseline(V, offset="silhouette"):
    """Baseline under the first layer of a streamgraph. silhouette = -total/2 (centred); wiggle = Byron & Wattenberg (d3.stackOffsetWiggle): minimises
    the weighted slope of the layers, x step by step."""
    V = np.asarray(V, float)
    if offset == "silhouette":
        return -V.sum(0) / 2
    dv = V[:, 1:] - V[:, :-1]
    s3 = dv / 2 + np.cumsum(dv, 0) - dv
    s1, s2 = V[:, 1:].sum(0), (s3 * V[:, 1:]).sum(0)
    return np.r_[0.0, -np.cumsum(np.divide(s2, s1, out=np.zeros_like(s1), where=s1 > 0))]


@chart("streamgraph", "time", "x:time|num|cat y:num color:cat", opts=("offset",), tier="B", sample=demo("ts", x="ts", y="volume", color="sym", window=3))
def streamgraph(df, r, o):
    """Stacked areas around a moving centre line: layer thickness = value (sum per x and series, top=12 + Other); offset=silhouette (default) | wiggle. Values must be >= 0."""
    off = o.get("offset", "silhouette")
    if off not in ("silhouette", "wiggle"):
        raise ValueError("streamgraph offset must be silhouette|wiggle")
    xs, names, V = wide(df, r["x"], r["color"], r["y"], o.get("top", 12))
    if (V < 0).any():
        raise ValueError("streamgraph needs non-negative values")
    samp = None
    if len(xs) > 1500:  # long series: mean of equal chunks of x (keeps the thickness scale), badge `sampled`
        ch = np.array_split(np.arange(len(xs)), 1000)
        samp, xs, V = [len(xs), 1000], xs[[c[0] for c in ch]], np.column_stack([V[:, c].mean(1) for c in ch])
    if o.get("window"):
        k = o["window"]
        V = np.array([np.convolve(np.pad(v, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, "valid") for v in V])
    order = []
    for i in np.argsort(-V.sum(1)):  # biggest layers in the middle (inside-out)
        order.append(int(i)) if len(order) % 2 else order.insert(0, int(i))
    V = V[order]
    base = stream_baseline(V, off)
    cum = base + np.cumsum(V, 0)
    tr = [{"type": "scatter", "mode": "lines", "x": xs, "y": base, "line": {"width": 0}, "hoverinfo": "skip", "showlegend": False}]
    tr += [{"type": "scatter", "mode": "lines", "name": names[j], "x": xs, "y": cum[i], "fill": "tonexty", "line": {"width": 0.5}, "customdata": V[i], "hovertemplate": "%{x}<br>%{customdata:,.4g}<extra>%{fullData.name}</extra>"} for i, j in enumerate(order)]
    return {"data": tr, "layout": L(r, o, y=f"{r['y']} (thickness)", yaxis={"showticklabels": False, "zeroline": False}), **({"sampled": samp} if samp else {})}


def minmax_idx(y, n):
    """Indices of at most ~n points that keep every bucket's min and max (so spikes survive thinning)."""
    if len(y) <= n:
        return np.arange(len(y))
    b = np.array_split(np.arange(len(y)), max(n // 2, 1))
    return np.unique(np.concatenate([[p[np.argmin(y[p])], p[np.argmax(y[p])]] for p in b]))


def _s_spark():
    pl = _pl()
    n, k = 120, 12
    return pl.DataFrame({"ts": np.tile(np.datetime64("2024-01-01", "ms") + np.arange(n) * np.timedelta64(86_400_000, "ms"), k), "sym": np.repeat([f"COIN{i:02d}" for i in range(k)], n),
                         "px": np.concatenate([_rw(n, 20 + i, (i - 5) * 0.0008, 0.015) for i in range(k)])}), {"x": "ts", "y": "px", "color": "sym", "ncols": 4}


@chart("sparkline_grid", "time", "x:time|num y:num color:cat", opts=("ncols", "shared_y"), tier="B", sample=_s_spark)
def sparkline_grid(df, r, o):
    """Small multiples: one axis-free line per colour level (own y scale unless shared_y=True; top=24 largest panels), label + last value, end dot gain/loss by the change over the panel; ncols=N."""
    parts = split(df, r["color"], o.get("top", 24))
    n = len(parts)
    nc = int(o.get("ncols") or min(n, 4 if n > 4 else n))
    nr = -(-n // nc)
    gx, gy = 0.02, 0.06
    w, h = (1 - gx * (nc - 1)) / nc, (1 - gy * (nr - 1)) / nr
    series = []
    for nm, p in parts:
        q = clean(p, [r["x"], r["y"]]).sort(r["x"])
        series.append((nm, arr(q[r["x"]]), q[r["y"]].cast(float).to_numpy()))
    allv = np.concatenate([v for _, _, v in series]) if o.get("shared_y") else None
    lay, tr, ann = {"showlegend": False}, [], []
    for i, (nm, x, y) in enumerate(series):
        ci, ri = i % nc, i // nc
        x0, y1 = ci * (w + gx), 1 - ri * (h + gy)
        k = "" if i == 0 else str(i + 1)
        ax = {"visible": False, "fixedrange": True}
        lay["xaxis" + k], lay["yaxis" + k] = {**ax, "domain": [x0, x0 + w], "anchor": "y" + k}, {**ax, "domain": [y1 - h, y1 - h * 0.12], "anchor": "x" + k, **({"range": [float(allv.min()), float(allv.max())]} if allv is not None else {})}
        ix = minmax_idx(y, 600)
        up = len(y) < 2 or y[-1] >= y[0]
        tr += [{"type": "scatter", "mode": "lines", "x": x[ix], "y": y[ix], "line": {"color": "@accent", "width": 1.5}, "xaxis": "x" + k, "yaxis": "y" + k, "name": nm, "hovertemplate": "%{x}<br>%{y:.4g}<extra>" + nm + "</extra>"},
               {"type": "scatter", "mode": "markers", "x": x[-1:], "y": y[-1:], "marker": {"color": "@gain" if up else "@loss", "size": 7}, "xaxis": "x" + k, "yaxis": "y" + k, "hoverinfo": "skip"}]
        ann.append({"text": f"<b>{nm}</b>  {y[-1]:.4g}", "xref": "paper", "yref": "paper", "x": x0, "y": y1, "xanchor": "left", "yanchor": "top", "showarrow": False})
    return {"data": tr, "layout": {**lay, "annotations": ann}}


def _s_fan():
    rng = np.random.default_rng(7)
    paths = np.cumprod(1 + rng.normal(0.0005, 0.02, (400, 250)), axis=1)
    q = np.quantile(paths, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0)
    return _pl().DataFrame({"day": np.arange(250), **{f"p{p}": q[i] for i, p in enumerate((5, 25, 50, 75, 95))}, "actual": paths[0]}), {"x": "day", "y": ["p5", "p25", "p50", "p75", "p95"], "actual": "actual"}


@chart("fan_chart", "time", "x:time|num y:num* actual:num?", tier="B", sample=_s_fan)
def fan_chart(df, r, o):
    """Fan / percentile cone: y = quantile columns in ascending order (odd count, middle = median line); pairs from the outside in become shaded bands; optional actual path."""
    ys = r["y"] if isinstance(r["y"], list) else [r["y"]]
    if len(ys) % 2 == 0 or len(ys) < 3:
        raise ValueError("fan_chart needs an odd number (>= 3) of quantile columns in ascending order, e.g. y=['p5','p25','p50','p75','p95']")
    d = clean(df, [r["x"], *ys, *([r["actual"]] if r.get("actual") else [])]).sort(r["x"])
    x, tr, h = arr(d[r["x"]]), [], len(ys) // 2
    for i in range(h):
        lo, hi = d[ys[i]].to_numpy(), d[ys[-1 - i]].to_numpy()
        tr += [{"type": "scatter", "mode": "lines", "x": x, "y": lo, "line": {"width": 0}, "showlegend": False, "hoverinfo": "skip", "name": ys[i]},
               {"type": "scatter", "mode": "lines", "x": x, "y": hi, "line": {"width": 0}, "fill": "tonexty", "fillcolor": f"@accent/{18 + 22 * i}", "name": f"{ys[i]}..{ys[-1 - i]}"}]
    tr.append({"type": "scatter", "mode": "lines", "x": x, "y": d[ys[h]].to_numpy(), "line": {"color": "@accent", "width": 2}, "name": ys[h]})
    if r.get("actual"):
        tr.append({"type": "scatter", "mode": "lines", "x": x, "y": d[r["actual"]].to_numpy(), "line": {"color": "@amber", "width": 1.5}, "name": r["actual"]})
    return {"data": tr, "layout": L(r, o, y="value")}
