"""Comparison, composition and flow charts (P5a Tier A). Builders: fn(df, roles, opts) -> Plotly spec; semantic colours are "@token" strings only."""
import numpy as np

from . import L, _pl, cats, chart, clean, demo, lab

VT = lambda r, o, k="y": f"{o.get('agg', 'mean')}({r[k]})" if r.get(k) else "count"  # axis title of an aggregated value


def _bars(df, r, o, mode="group", horiz=False, sort=None, token=False):
    labs, ser = cats(df, r["x"], r.get("y"), r.get("color"), o, sort, mode != "group")
    tr = []
    for n, v in ser.items():
        t = {"type": "bar", "name": n, "orientation": "h" if horiz else "v", **({"y": labs, "x": v} if horiz else {"x": labs, "y": v})}
        if token:  # diverging: gain/loss tokens per bar
            t["marker"] = {"color": ["@gain" if (a or 0) >= 0 else "@loss" for a in v]}
        tr.append(t)
    cat, val = ("y", "x") if horiz else ("x", "y")
    ax = {cat + "axis": {"type": "category", **({"autorange": "reversed"} if horiz else {})}, **({val + "axis": {"type": "log"}} if o.get("log") else {})}
    return {"data": tr, "layout": L(r, o, **{cat: r["x"], val: VT(r, o)}, barmode=mode, showlegend=len(tr) > 1, **ax)}


@chart("bar", "comparison", "x:cat|num y:num? color:cat?", sample=demo("cat", x="item", y="value", sort="value"))
def bar(df, r, o):
    """Horizontal bars: one per category (agg of y, row count without y), optional colour split; sort=value|x."""
    return _bars(df, r, o, horiz=True)


@chart("column", "comparison", "x:cat|time|num y:num? color:cat?", sample=demo("cat", x="item", y="score", agg="sum"))
def column(df, r, o):
    """Vertical bars: one per x (agg of y, row count without y), optional colour split."""
    return _bars(df, r, o)


@chart("grouped_bar", "comparison", "x:cat|num y:num color:cat", sample=demo("cat", x="item", y="value", color="period"))
def grouped_bar(df, r, o):
    """Side-by-side bars per x, one bar per colour level."""
    return _bars(df, r, o, "group")


@chart("stacked_bar", "comparison", "x:cat|num y:num? color:cat", sample=demo("cat", x="item", y="score", color="period", normalize="percent"))
def stacked_bar(df, r, o):
    """Stacked bars per x; normalize=percent gives 100% stacks."""
    return _bars(df, r, o, "stack")


@chart("diverging_bar", "comparison", "x:cat|num y:num", sample=demo("cat", x="item", y="value", agg="sum"))
def diverging_bar(df, r, o):
    """Horizontal bars around zero, gain/loss coloured, largest first."""
    return _bars(df, r, o, horiz=True, sort="value", token=True)


@chart("lollipop", "comparison", "x:cat|num y:num", sample=demo("cat", x="item", y="score", agg="sum", sort="value"))
def lollipop(df, r, o):
    """Stem + dot per category (a lighter bar chart)."""
    labs, ser = cats(df, r["x"], r["y"], None, o, "value")
    v = ser[""]
    sx, sy = [], []
    for a, b in zip(labs, v):
        sx += [a, a, None]
        sy += [0, b, None]
    return {"data": [{"type": "scatter", "mode": "lines", "x": sx, "y": sy, "line": {"color": "@dim", "width": 2}, "hoverinfo": "skip", "showlegend": False},
                     {"type": "scatter", "mode": "markers", "x": labs, "y": v, "name": VT(r, o), "marker": {"size": 10}}], "layout": L(r, o, y=VT(r, o), xaxis={"type": "category"}, showlegend=False)}


@chart("dumbbell", "comparison", "y:cat a:num b:num", sample=demo("cat", y="item", a="score", b="loss"))
def dumbbell(df, r, o):
    """Two values per category joined by a segment (before/after, in-sample/out-of-sample); sort=value orders by b."""
    pl = _pl()
    g = df.group_by(r["y"]).agg(*[getattr(pl.col(r[k]).cast(pl.Float64), o.get("agg", "mean"))().alias(k) for k in "ab"]).sort("b", descending=o.get("sort") != "-value")
    ys, a, b = [str(v) for v in g[r["y"]].to_list()], g["a"].to_numpy(), g["b"].to_numpy()
    sx, sy = [], []
    for i, y in enumerate(ys):
        sx += [a[i], b[i], None]
        sy += [y, y, None]
    return {"data": [{"type": "scatter", "mode": "lines", "x": sx, "y": sy, "line": {"color": "@dim", "width": 2}, "hoverinfo": "skip", "showlegend": False},
                     {"type": "scatter", "mode": "markers", "x": a, "y": ys, "name": r["a"], "marker": {"size": 10}}, {"type": "scatter", "mode": "markers", "x": b, "y": ys, "name": r["b"], "marker": {"size": 10}}],
            "layout": L(r, o, x=f"{o.get('agg', 'mean')} value", y=r["y"], yaxis={"type": "category", "autorange": "reversed"})}


@chart("dot_plot", "comparison", "y:cat x:num color:cat?", sample=demo("cat", y="item", x="value", color="period"))
def dot_plot(df, r, o):
    """Cleveland dot plot: one dot per category on a value axis (readable with many categories)."""
    labs, ser = cats(df, r["y"], r["x"], r.get("color"), o, "value")
    return {"data": [{"type": "scatter", "mode": "markers", "name": n, "x": v, "y": labs, "marker": {"size": 9}} for n, v in ser.items()],
            "layout": L(r, o, x=VT(r, o, "x"), y=r["y"], yaxis={"type": "category", "autorange": "reversed"}, showlegend=len(ser) > 1)}


@chart("radar", "comparison", "theta:cat r:num color:cat?", sample=demo("cat", theta="item", r="score", color="period"))
def radar(df, r, o):
    """Spider chart: one axis per category, one polygon per colour level (use normalize=zscore for mixed scales)."""
    labs, ser = cats(df, r["theta"], r["r"], r.get("color"), o)
    return {"data": [{"type": "scatterpolar", "name": n, "r": list(v) + [v[0]], "theta": labs + [labs[0]], "fill": "toself", "opacity": 0.75} for n, v in ser.items()],
            "layout": {"polar": {"radialaxis": {"visible": True}}, "showlegend": len(ser) > 1}}


def _pie(df, r, o, hole):
    labs, ser = cats(df, r["label"], r.get("value"), None, {"top": 12, "sort": "value", **o}, default="sum")
    v = ser[""]
    if np.nanmin(v) < 0:
        raise ValueError("pie/donut need non-negative values")
    return {"data": [{"type": "pie", "labels": labs, "values": v, "hole": hole, "sort": False, "textinfo": "label+percent"}], "layout": {"showlegend": len(labs) <= 8}}


@chart("pie", "composition", "label:cat value:num?", sample=demo("cat", label="item", value="score"))
def pie(df, r, o):
    """Share of a total per category (top=12 + Other by default; count rows without value)."""
    return _pie(df, r, o, 0)


@chart("donut", "composition", "label:cat value:num?", sample=demo("cat", label="item", value="score"))
def donut(df, r, o):
    """Pie with a hole."""
    return _pie(df, r, o, 0.55)


def _tree(df, r, o, kind):
    pl, path, v = _pl(), r["path"], r.get("value")
    d = df.select([pl.col(p).cast(pl.Utf8).fill_null("(null)") for p in path] + ([pl.col(v).cast(pl.Float64)] if v else [])).drop_nulls()
    ids, labels, parents, vals = [], [], [], []
    for k in range(1, len(path) + 1):
        g = d.group_by(path[:k]).agg((pl.col(v).sum() if v else pl.len()).alias("_v")).sort(path[:k])
        for row in g.rows():
            ids.append(" / ".join(row[:k])), labels.append(row[k - 1]), parents.append(" / ".join(row[:k - 1])), vals.append(row[k])
        if len(ids) > 4000:
            raise ValueError("too many nodes (> 4000): use fewer levels or filter the data first")
    if vals and min(vals) < 0:
        raise ValueError(f"{kind} needs non-negative values")
    return {"data": [{"type": kind, "ids": ids, "labels": labels, "parents": parents, "values": vals, "branchvalues": "total", "hovertemplate": "%{label}<br>%{value:,.4g}<extra></extra>"}], "layout": {"margin": {"t": 50, "l": 10, "r": 10, "b": 10}}}


@chart("sunburst", "composition", "path:cat* value:num?", sample=demo("hier", path=["region", "sector", "asset"], value="value"))
def sunburst(df, r, o):
    """Hierarchy as rings; path = columns from the root down, value summed (rows counted without value)."""
    return _tree(df, r, o, "sunburst")


@chart("treemap", "composition", "path:cat* value:num?", sample=demo("hier", path=["region", "sector", "asset"], value="value"))
def treemap(df, r, o):
    """Hierarchy as nested rectangles; path = columns from the root down, value summed."""
    return _tree(df, r, o, "treemap")


@chart("waterfall", "composition", "x:cat y:num", opts=("total",), sample=demo("cat", x="item", y="value", agg="sum"))
def waterfall(df, r, o):
    """Running total built from steps in data order (rows with the same x are summed); total=False hides the final bar."""
    pl = _pl()
    g = df.select(r["x"], pl.col(r["y"]).cast(pl.Float64)).drop_nulls().group_by(r["x"], maintain_order=True).agg(pl.col(r["y"]).sum())
    x, y = lab(g[r["x"]]), g[r["y"]].to_numpy()
    tot = o.get("total", True)
    run = np.cumsum(y)
    return {"data": [{"type": "waterfall", "x": x + (["Total"] if tot else []), "y": np.r_[y, run[-1] if len(y) else 0] if tot else y, "measure": ["relative"] * len(y) + (["total"] if tot else []),
                      "customdata": np.r_[run, run[-1] if len(y) else 0] if tot else run, "hovertemplate": "%{x}<br>%{y:,.4g}<br>running total %{customdata:,.4g}<extra></extra>",
                      "increasing": {"marker": {"color": "@gain"}}, "decreasing": {"marker": {"color": "@loss"}}, "totals": {"marker": {"color": "@accent"}}, "connector": {"line": {"color": "@dim"}}}],
            "layout": L(r, o, xaxis={"type": "category"}, showlegend=False)}


@chart("funnel", "composition", "stage:cat value:num", sample=demo("cat", stage="item", value="score", agg="sum"))
def funnel(df, r, o):
    """Stages in data order with the share of the first stage (conversion)."""
    pl = _pl()
    g = df.select(r["stage"], pl.col(r["value"]).cast(pl.Float64)).drop_nulls().group_by(r["stage"], maintain_order=True).agg(pl.col(r["value"]).sum())
    return {"data": [{"type": "funnel", "y": lab(g[r["stage"]]), "x": g[r["value"]].to_numpy(), "textinfo": "value+percent initial"}], "layout": {"funnelmode": "stack"}}


@chart("sankey", "flow", "source:cat target:cat value:num?", sample=demo("flow", source="source", target="target", value="value"))
def sankey(df, r, o):
    """Flows between nodes (links with the same source/target are summed; top=N strongest links, default 100)."""
    pl = _pl()
    d = df.select(pl.col(r["source"]).cast(pl.Utf8).alias("s"), pl.col(r["target"]).cast(pl.Utf8).alias("t"), (pl.col(r["value"]).cast(pl.Float64) if r.get("value") else pl.lit(1.0)).alias("v")).drop_nulls()
    g = d.filter(pl.col("s") != pl.col("t")).group_by("s", "t").agg(pl.col("v").sum()).filter(pl.col("v") > 0).sort("v", descending=True).head(o.get("top", 100))
    nodes = list(dict.fromkeys(g["s"].to_list() + g["t"].to_list()))
    ix = {n: i for i, n in enumerate(nodes)}
    return {"data": [{"type": "sankey", "arrangement": "snap", "node": {"label": nodes, "pad": 14, "thickness": 14}, "link": {"source": [ix[s] for s in g["s"]], "target": [ix[t] for t in g["t"]], "value": g["v"].to_list()}}], "layout": {}}


@chart("gauge", "flow", "value:num", opts=("min", "max", "target"), sample=demo("ts", value="price", agg="last", target=110))
def gauge(df, r, o):
    """One number on a dial: agg of value (default last), range min..max (auto), optional target mark."""
    s, a = clean(df, [r["value"]])[r["value"]].cast(_pl().Float64), o.get("agg", "last")
    v = float(len(s) if a == "count" else getattr(s, a)())
    hi = o.get("max", 10 ** np.ceil(np.log10(abs(v) * 1.25)) if v else 1)
    lo = o.get("min", -hi if v < 0 else 0)
    g = {"axis": {"range": [lo, hi]}, "bar": {"color": "@accent"}}
    if o.get("target") is not None:
        g["threshold"] = {"line": {"color": "@amber", "width": 3}, "value": o["target"]}
    return {"data": [{"type": "indicator", "mode": "gauge+number" + ("+delta" if o.get("target") is not None else ""), "value": v, "gauge": g, **({"delta": {"reference": o["target"]}} if o.get("target") is not None else {})}], "layout": {}}


# ======================= P5b Tier B: bullet, nightingale rose, semi donut, marimekko, waffle, pyramid, population pyramid =======================
def _df(**cols):
    return _pl().DataFrame(cols)


def _s_bullet():
    return _df(strategy=["Trend", "Carry", "Value", "Momentum", "Basis"], sharpe=[1.4, 0.7, 0.4, 1.9, 1.1], goal=[1.2, 1.0, 0.8, 1.5, 1.0]), {"y": "strategy", "value": "sharpe", "target": "goal", "ranges": [0.6, 1.2, 2.0]}


@chart("bullet", "comparison", "y:cat value:num target:num?", opts=("ranges",), tier="B", sample=_s_bullet)
def bullet(df, r, o):
    """Bullet chart: a bar for the value (agg per category, default mean) over three qualitative bands (ranges=[a, b, c] upper limits, default 60/80/100% of the largest value x 1.15) with a tick for the target."""
    pl = _pl()
    d = clean(df, [r["y"], r["value"]] + ([r["target"]] if r.get("target") else []))
    a = o.get("agg", "mean")
    cols = [getattr(pl.col(r["value"]).cast(pl.Float64), a)().alias("v")] + ([getattr(pl.col(r["target"]).cast(pl.Float64), a)().alias("t")] if r.get("target") else [])
    g = d.group_by(r["y"], maintain_order=True).agg(cols)
    if o.get("sort") in ("value", "-value"):
        g = g.sort("v", descending=o["sort"] == "value")
    labs, v = lab(g[r["y"]]), g["v"].to_numpy()
    top = float(np.nanmax(np.r_[v, g["t"].to_numpy() if r.get("target") else v])) * 1.15
    rg = list(o.get("ranges") or [0.6 * top, 0.8 * top, top])
    if len(rg) != 3 or sorted(rg) != rg:
        raise ValueError("bullet ranges must be three ascending upper limits")
    tr = [{"type": "bar", "orientation": "h", "y": labs, "x": [lim] * len(labs), "width": 0.8, "marker": {"color": f"@dim/{a}"}, "name": f"band {k + 1}", "hoverinfo": "skip", "showlegend": False} for k, (lim, a) in reversed(list(enumerate(zip(rg, (14, 26, 40)))))]
    tr.append({"type": "bar", "orientation": "h", "y": labs, "x": v, "width": 0.28, "marker": {"color": "@accent"}, "name": r["value"], "hovertemplate": "%{y}<br>%{x:.4g}<extra></extra>"})
    if r.get("target"):
        tr.append({"type": "scatter", "mode": "markers", "y": labs, "x": g["t"].to_numpy(), "name": r["target"], "marker": {"symbol": "line-ns", "size": 22, "color": "@amber", "line": {"color": "@amber", "width": 3}}, "hovertemplate": "%{y}<br>target %{x:.4g}<extra></extra>"})
    return {"data": tr, "layout": L(r, o, x=r["value"], y=r["y"], barmode="overlay", showlegend=True, yaxis={"type": "category", "autorange": "reversed"})}


def _nice(m, k=4):
    return [float(f"{m * i / k:.2g}") for i in range(1, k + 1)]


@chart("nightingale_rose", "comparison", "theta:cat r:num color:cat?", opts=("scale",), tier="B", sample=demo("ts", theta="hour", r="volume", agg="sum"))
def nightingale_rose(df, r, o):
    """Rose / coxcomb / polar area (barpolar): one wedge per category, equal angles; scale=area (default: wedge AREA = value, radius = sqrt) or radius; colour split stacks (sum per wedge, values >= 0). Aliases: coxcomb, polar_area, polar_bar (= scale radius)."""
    sc = o.get("scale", "area")
    if sc not in ("area", "radius"):
        raise ValueError("nightingale_rose scale must be area|radius")
    labs, ser = cats(df, r["theta"], r["r"], r.get("color"), o, None, True, "sum")
    if any(np.nanmin(v) < 0 for v in ser.values()):
        raise ValueError("nightingale_rose needs non-negative values")
    f = np.sqrt if sc == "area" else (lambda a: a)
    cum, tr = np.zeros(len(labs)), []
    for n, v in ser.items():
        v = np.nan_to_num(v)
        tr.append({"type": "barpolar", "name": n or r["r"], "theta": labs, "base": f(cum), "r": f(cum + v) - f(cum), "customdata": v, "hovertemplate": "%{theta}<br>%{customdata:,.4g}<extra>%{fullData.name}</extra>"})
        cum = cum + v
    tk = _nice(float(cum.max()) or 1.0)
    rad = {"tickvals": [float(f(t)) for t in tk], "ticktext": [f"{t:g}" for t in tk]} if sc == "area" else {}
    return {"data": tr, "layout": {"polar": {"barmode": "overlay", "angularaxis": {"type": "category", "direction": "clockwise", "rotation": 90}, "radialaxis": rad}, "showlegend": len(tr) > 1}}


@chart("semi_donut", "composition", "label:cat value:num?", tier="B", sample=demo("cat", label="item", value="score", agg="sum"))
def semi_donut(df, r, o):
    """Half-ring share chart (180 degrees, left to right, sorted by size; top=12 + Other): arc length = share of the total, which is in the title."""
    from . import agg
    g = agg(df.select([c for c in (r["label"], r.get("value")) if c]).drop_nulls(), [r["label"]], r.get("value"), o, "sum").filter(_pl().col("v") > 0).sort("v", descending=True)
    labs, v = lab(g[r["label"]]), g["v"].to_numpy()
    if not len(v):
        raise ValueError("semi_donut needs positive values")
    w = 180 * v / v.sum()
    mid = np.cumsum(w) - w / 2
    tr = [{"type": "barpolar", "name": n, "theta": [m], "width": [wi], "r": [1], "base": 0, "customdata": [[x, 100 * x / v.sum()]], "hovertemplate": "%{fullData.name}<br>%{customdata[0]:,.4g} (%{customdata[1]:.1f}%)<extra></extra>"} for n, m, wi, x in zip(labs, mid, w, v)]
    return {"data": tr, "layout": {"title": {"text": f"semi donut: {r['label']} (total {v.sum():,.6g})"}, "polar": {"sector": [0, 180], "hole": 0.5, "barmode": "overlay", "radialaxis": {"visible": False, "range": [0, 1]}, "angularaxis": {"visible": False, "direction": "clockwise", "rotation": 180}}, "showlegend": True}}


def _s_mekko():
    return _df(venue=["Spot"] * 3 + ["Futures"] * 3 + ["Options"] * 3, asset=["BTC", "ETH", "SOL"] * 3, volume=[50.0, 30, 20, 120, 60, 40, 15, 10, 2]), {"x": "venue", "y": "asset", "value": "volume"}


@chart("marimekko", "composition", "x:cat y:cat value:num?", tier="B", sample=_s_mekko)
def marimekko(df, r, o):
    """Mekko / mosaic: column WIDTH = share of the total of each x, stacked HEIGHT = share of each y level inside the column (columns sum to 100%); value summed, rows counted without value; largest columns first (sort=x for data order). Alias: mosaic."""
    pl = _pl()
    d = df.select(pl.col(r["x"]).cast(pl.Utf8).alias("x"), pl.col(r["y"]).cast(pl.Utf8).alias("y"), (pl.col(r["value"]).cast(pl.Float64) if r.get("value") else pl.lit(1.0)).alias("v")).drop_nulls().filter(pl.col("v") > 0)
    g = d.group_by("x", "y").agg(pl.col("v").sum())
    tx = g.group_by("x").agg(pl.col("v").sum().alias("t"))
    tx = tx.sort("x") if o.get("sort") == "x" else tx.sort("t", descending=True)
    xs, tot = tx["x"].to_list(), tx["t"].to_numpy()
    ys = g.group_by("y").agg(pl.col("v").sum().alias("t")).sort("t", descending=True)["y"].to_list()
    if len(xs) > 30 or len(ys) > 20:
        raise ValueError(f"marimekko: too many cells ({len(xs)} x {len(ys)}); keep at most 30 columns and 20 levels (aggregate rare ones first)")
    wd = 100 * tot / tot.sum()
    left = np.cumsum(wd) - wd
    cell = {(a, b): v for a, b, v in g.iter_rows()}
    tr = []
    for yl in ys:
        v = np.array([cell.get((x, yl), 0.0) for x in xs])
        sh = 100 * v / tot
        tr.append({"type": "bar", "name": yl, "x": left + wd / 2, "y": sh, "width": wd, "customdata": np.c_[v, sh, wd], "text": [f"{s:.0f}%" if s >= 7 else "" for s in sh], "textposition": "inside", "marker": {"line": {"width": 1, "color": "@dim/40"}},
                   "hovertemplate": "%{customdata[0]:,.4g} (%{customdata[1]:.1f}% of column)<extra>%{fullData.name}</extra>"})
    return {"data": tr, "layout": L(r, o, x=f"{r['x']} (width = share of total)", y=f"{r['y']} (share of column)", barmode="stack", xaxis={"range": [0, 100], "tickvals": (left + wd / 2).tolist(), "ticktext": [f"{x} ({w:.0f}%)" for x, w in zip(xs, wd)]}, yaxis={"range": [0, 100], "ticksuffix": "%"})}


def hamilton(values, total):
    """Largest-remainder apportionment: integer cell counts proportional to `values` that sum to exactly `total` (ties go to the larger value, then to the first)."""
    v = np.asarray(values, float)
    q = v / v.sum() * total
    n = np.floor(q + 1e-9).astype(int)
    for i in np.lexsort((np.arange(len(v)), -v, -(q - n)))[: int(total - n.sum())]:
        n[i] += 1
    return n


@chart("waffle", "composition", "label:cat value:num?", opts=("rows", "cols"), tier="B", sample=demo("cat", label="item", value="score", agg="sum", top=6))
def waffle(df, r, o):
    """Unit-square share chart: rows x cols cells (default 10 x 10 = 1 cell per 1%), cells apportioned by largest remainder so they sum exactly; filled left to right from the top; top=12 + Other."""
    from . import agg
    rows, cols = (int(min(max(o.get(k, 10), 2), 50)) for k in ("rows", "cols"))
    g = agg(df.select([c for c in (r["label"], r.get("value")) if c]).drop_nulls(), [r["label"]], r.get("value"), o, "sum").filter(_pl().col("v") > 0).sort("v", descending=True)
    labs, v = lab(g[r["label"]]), g["v"].to_numpy()
    if not len(v):
        raise ValueError("waffle needs positive values")
    n, tr, k0 = hamilton(v, rows * cols), [], 0
    for lb, c, x in zip(labs, n, v):
        i = np.arange(k0, k0 + c)
        k0 += c
        if c:
            tr.append({"type": "bar", "name": lb, "x": i % cols, "y": np.full(c, 0.9), "base": rows - 1 - i // cols + 0.05, "width": 0.9, "customdata": [[int(c), x]] * int(c), "hovertemplate": "%{fullData.name}: %{customdata[0]} cells (value %{customdata[1]:,.4g})<extra></extra>"})
    return {"data": tr, "layout": L(r, o, x=f"1 square = {v.sum() / (rows * cols):,.4g}" + (f" {r['value']}" if r.get("value") else " rows"), y="", barmode="overlay", xaxis={"visible": True, "showticklabels": False, "showgrid": False, "range": [-0.5, cols - 0.5]},
                                  yaxis={"showticklabels": False, "showgrid": False, "range": [-0.05, rows], "scaleanchor": "x"})}


def _s_pyr():
    return _df(stage=["Live", "Paper traded", "Walk-forward", "Backtested", "Ideas"], n=[2.0, 6, 20, 60, 120]), {"stage": "stage", "value": "n"}


def pyramid_layers(v):
    """Values (apex layer first) -> [(depth0, depth1)] in 0..1 where depth is measured from the apex of a triangle; area of a layer is proportional to its value
    (cumulative area grows with depth^2, so boundaries sit at sqrt(cumulative share))."""
    c = np.cumsum(np.asarray(v, float))
    b = np.sqrt(c / c[-1])
    return list(zip(np.r_[0, b[:-1]], b))


@chart("pyramid", "composition", "stage:cat value:num", tier="B", sample=_s_pyr)
def pyramid(df, r, o):
    """Triangle cut into layers, first row at the apex; each layer's AREA is proportional to its value (sort=value|-value orders them). Use funnel for conversion rates."""
    d = clean(df, [r["stage"], r["value"]])
    g = d.group_by(r["stage"], maintain_order=True).agg(_pl().col(r["value"]).cast(_pl().Float64).sum().alias("v"))
    if o.get("sort") in ("value", "-value"):
        g = g.sort("v", descending=o["sort"] == "-value")
    labs, v = lab(g[r["stage"]]), g["v"].to_numpy()
    if (v <= 0).any() or not len(v):
        raise ValueError("pyramid needs positive values")
    tr, tx, ty, tt = [], [], [], []
    for n, x, (a, b) in zip(labs, v, pyramid_layers(v)):
        px = [-a / 2, a / 2, b / 2, -b / 2, -a / 2]
        py = [1 - a, 1 - a, 1 - b, 1 - b, 1 - a]
        tr.append({"type": "scatter", "mode": "lines", "name": n, "x": px, "y": py, "fill": "toself", "hoveron": "fills", "text": f"{n}: {x:,.6g} ({100 * x / v.sum():.1f}%)", "hoverinfo": "text", "line": {"width": 1}})
        if b - a >= 0.06:  # thin layers are labelled by hover only
            tx.append(0), ty.append(1 - (a + b) / 2), tt.append(f"{n}<br>{x:,.4g}")
    tr.append({"type": "scatter", "mode": "text", "x": tx, "y": ty, "text": tt, "hoverinfo": "skip", "showlegend": False})
    return {"data": tr, "layout": {"xaxis": {"visible": False, "range": [-0.55, 0.55]}, "yaxis": {"visible": False, "range": [-0.02, 1.02]}, "showlegend": False}}


def _s_poppyr():
    b = ["00-09", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69"]
    return _df(bucket=b * 2, side=["Long"] * 7 + ["Short"] * 7, trades=[40.0, 90, 150, 120, 80, 40, 15, 25, 70, 110, 140, 100, 60, 30]), {"y": "bucket", "x": "trades", "color": "side"}


@chart("population_pyramid", "comparison", "y:cat x:num color:cat", tier="B", sample=_s_poppyr)
def population_pyramid(df, r, o):
    """Back-to-back horizontal bars: exactly two colour levels (first on the left), one row per y category (agg of x, default sum; categories listed bottom to top in sorted order, sort=-x reverses)."""
    labs, ser = cats(df, r["y"], r["x"], r["color"], o, None, False, "sum")
    if len(ser) != 2:
        raise ValueError(f"population_pyramid needs exactly 2 levels in {r['color']!r}, got {len(ser)}")
    (n1, a), (n2, b) = ser.items()
    a, b = np.nan_to_num(a), np.nan_to_num(b)
    m = float(max(a.max(), b.max())) or 1.0
    tk = np.linspace(-m, m, 7)
    tr = [{"type": "bar", "orientation": "h", "name": n, "y": labs, "x": s * q, "customdata": s, "hovertemplate": "%{y}<br>%{customdata:,.4g}<extra>%{fullData.name}</extra>"} for n, s, q in ((n1, a, -1), (n2, b, 1))]
    return {"data": tr, "layout": L(r, o, x=r["x"], y=r["y"], barmode="overlay", bargap=0.08, xaxis={"tickvals": tk.tolist(), "ticktext": [f"{abs(t):.3g}" for t in tk]}, yaxis={"type": "category"})}
