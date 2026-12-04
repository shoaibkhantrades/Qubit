"""Relationship charts (P5a Tier A): scatter family, gridded charts (heatmap/contour/2-D density), correlation, ACF/PACF."""
import numpy as np

from . import GL, L, SCATTER_MAX, _pl, arr, chart, clean, demo, fin, norm, split


def _scatter(df, r, o, bubble=False):
    pl = _pl()
    xc, yc, cc, sc = r["x"], r["y"], r.get("color"), r.get("size")
    d = clean(df, [xc, yc] + [c for c in (cc, sc) if c])
    n, tr, sampled = d.height, [], None
    if sc and d[sc].min() < 0:
        raise ValueError("size must be non-negative")
    trend = None
    if o.get("trend") and d.schema[xc].is_numeric():
        x, y = d[xc].cast(pl.Float64).to_numpy(), d[yc].cast(pl.Float64).to_numpy()
        if n > 2 and x.std() > 0:
            b, a = np.polyfit(x, y, 1)
            r2 = np.corrcoef(x, y)[0, 1] ** 2
            xs = np.array([x.min(), x.max()])
            trend = {"type": "scatter", "mode": "lines", "name": f"OLS y={b:.3g}x{a:+.3g} (R2={r2:.2f})", "x": xs, "y": a + b * xs, "line": {"dash": "dash", "color": "@dim"}}
    cap = o.get("max_points", SCATTER_MAX)
    if n > cap:  # never send a million raw points: seeded random sample (the trend line above used all rows)
        d, sampled = d[np.sort(np.random.default_rng(0).choice(n, cap, replace=False))], [n, cap]
    col = lambda p, c: p[c].cast(pl.Float32).to_numpy() if sampled and p.schema[c].is_float() else arr(p[c])  # float32 halves the payload of a sampled cloud
    cont = bool(cc) and (d.schema[cc].is_float() or (d.schema[cc].is_integer() and d[cc].n_unique() > 12))
    kind, ref = "scattergl" if d.height > GL // 4 else "scatter", (2 * float(d[sc].max() or 1) / 40**2 if sc else None)
    for nm, p in [("", d)] if cont or not cc else split(d, cc):
        mk = {"size": p[sc].to_numpy() if sc else 8, **({"sizemode": "area", "sizeref": ref, "sizemin": 2} if sc else {})}
        if cont:  # numeric colour -> continuous scale
            mk.update(color=arr(p[cc]), showscale=True, colorbar={"title": {"text": cc}})
        tr.append({"type": kind, "mode": "markers", "name": nm or yc, "x": col(p, xc), "y": col(p, yc), "marker": mk, "opacity": 0.75 if d.height > 2000 else 1})
    if trend:
        tr.append(trend)
    sp = {"data": tr, "layout": L(r, o, showlegend=len(tr) > 1)}
    if sampled:
        sp["sampled"] = sampled
    return sp


@chart("scatter", "relationship", "x:num|time y:num color:cat|num? size:num?", opts=("trend",), sample=demo("corr", x="a", y="b", color="grp", trend=True))
def scatter(df, r, o):
    """Points; trend=True adds the OLS line (+ R2); numeric colour = continuous scale; > max_points (200k) are sampled (badge `sampled`)."""
    return _scatter(df, r, o)


@chart("bubble", "relationship", "x:num|time y:num size:num color:cat|num?", opts=("trend",), sample=demo("corr", x="a", y="b", size="e", color="grp"))
def bubble(df, r, o):
    """Scatter with point area = size (non-negative)."""
    return _scatter(df, r, o, True)


@chart("connected_scatter", "relationship", "x:num|time y:num t:time|num?", sample=demo("ohlc", x="close", y="volume", t="ts"))
def connected_scatter(df, r, o):
    """Path through (x, y) in time/row order with start and end marked."""
    d = clean(df, [r["x"], r["y"]] + ([r["t"]] if r.get("t") else []))
    d = d.sort(r["t"]) if r.get("t") else d
    sampled = None
    if d.height > 5000:
        k = -(-d.height // 5000)
        d, sampled = d.gather_every(k), [d.height, -(-d.height // k)]
    x, y = arr(d[r["x"]]), arr(d[r["y"]])
    sp = {"data": [{"type": "scatter", "mode": "lines+markers", "name": "path", "x": x, "y": y, "marker": {"size": 5}},
                   {"type": "scatter", "mode": "markers", "name": "start", "x": x[:1], "y": y[:1], "marker": {"size": 12, "symbol": "circle-open", "line": {"width": 2}}},
                   {"type": "scatter", "mode": "markers", "name": "end", "x": x[-1:], "y": y[-1:], "marker": {"size": 12, "symbol": "diamond"}}], "layout": L(r, o)}
    if sampled:
        sp["sampled"] = sampled
    return sp


def levels(df, c, bins):
    """(codes, labels) of a column: few distinct values keep their own level (sorted), numeric/time columns with > 60 values are cut into `bins` equal bins."""
    s = df[c]
    if (s.dtype.is_numeric() or s.dtype.is_temporal()) and s.n_unique() > 60:
        a = arr(s)
        t = a.astype("datetime64[ms]").astype("int64").astype(float) if a.dtype.kind == "M" else a.astype(float)
        e = np.linspace(t.min(), t.max(), bins + 1)
        mid = (e[:-1] + e[1:]) / 2
        return np.clip(np.searchsorted(e, t, side="right") - 1, 0, bins - 1), (mid.astype("int64").astype("datetime64[ms]").astype(str) if a.dtype.kind == "M" else np.round(mid, 8)).tolist()
    u, code = np.unique(s.cast(_pl().Utf8).to_numpy() if s.dtype in (_pl().Utf8, _pl().Boolean, _pl().Categorical) else arr(s), return_inverse=True)
    return code, [str(v) for v in u]


def _grid(df, r, o, zrole="z", default="mean"):
    """x/y levels + z matrix [y][x] (agg of z; counts when z is absent)."""
    d = clean(df, [r["x"], r["y"]] + ([r[zrole]] if r.get(zrole) else []))
    if not d.height:
        raise ValueError("no rows with all values present")
    b = o.get("bins", 30)
    (kx, lx), (ky, ly) = levels(d, r["x"], b), levels(d, r["y"], b)
    idx, a = ky * len(lx) + kx, o.get("agg") or (default if r.get(zrole) else "count")
    if a not in ("mean", "sum", "count"):
        raise ValueError("gridded charts support agg=mean|sum|count")
    n = np.bincount(idx, minlength=len(ly) * len(lx)).astype(float)
    s = np.bincount(idx, d[r[zrole]].cast(_pl().Float64).to_numpy(), minlength=len(ly) * len(lx)) if r.get(zrole) else n
    z = {"count": n, "sum": s, "mean": s / np.where(n > 0, n, np.nan)}[a if r.get(zrole) else "count"]
    z = np.where(n > 0, z, np.nan).reshape(len(ly), len(lx))
    return lx, ly, norm(z, o), a


@chart("heatmap", "relationship", "x:cat|num|time y:cat|num|time z:num?", sample=demo("ts", x="hour", y="sym", z="ret"))
def heatmap(df, r, o):
    """Grid of cells: agg (mean|sum|count) of z per (x, y); many distinct numeric/time values are binned (bins=N); diverging scale when z crosses 0."""
    lx, ly, z, a = _grid(df, r, o)
    small = z.size <= 120
    tr = {"type": "heatmap", "z": z, "x": lx, "y": ly, "hoverongaps": False, "colorbar": {"title": {"text": f"{a}({r['z']})" if r.get("z") else "count"}}}
    if np.nanmin(z) < 0 < np.nanmax(z):
        tr["zmid"] = 0
    if small:
        tr.update(texttemplate="%{z:" + (o.get("fmt") or ".3g") + "}")
    return {"data": [tr], "layout": L(r, o, xaxis={"type": "category"}, yaxis={"type": "category", "autorange": "reversed"})}


@chart("contour", "relationship", "x:num y:num z:num?", sample=demo("corr", x="a", y="b", bins=30))
def contour(df, r, o):
    """Filled contours of z over a binned (x, y) grid (point density when z is omitted)."""
    lx, ly, z, _ = _grid(df, r, o)
    return {"data": [{"type": "contour", "z": np.nan_to_num(z) if not r.get("z") else z, "x": [float(v) for v in lx], "y": [float(v) for v in ly], "contours": {"coloring": "heatmap"}, "line": {"width": 0.5}}], "layout": L(r, o)}


@chart("density_2d", "relationship", "x:num y:num", sample=demo("corr", x="a", y="b", bins=40))
def density_2d(df, r, o):
    """2-D histogram (point counts per cell, 60x60 by default; log=True colours log10(1+count)): the answer to overplotted scatters."""
    lx, ly, z, _ = _grid(df, {**r, "z": None}, {**o, "bins": o.get("bins", 60)})
    z = np.nan_to_num(z)
    return {"data": [{"type": "heatmap", "z": np.log10(1 + z) if o.get("log") else z, "x": [float(v) for v in lx], "y": [float(v) for v in ly], "colorbar": {"title": {"text": "log10(1+n)" if o.get("log") else "count"}}}],
            "layout": L(r, o, yaxis={})}


@chart("corr_matrix", "relationship", "cols:num*?", opts=("method",), sample=demo("corr", method="pearson"))
def corr_matrix(df, r, o):
    """Correlation matrix of the numeric columns (cols=[..] or all; method=pearson|spearman; rows with any missing value dropped) with values in cells."""
    from ..stats import rankdata
    pl, m = _pl(), o.get("method", "pearson")
    if m not in ("pearson", "spearman"):
        raise ValueError("corr_matrix method must be pearson|spearman")
    cols = r["cols"] = r.get("cols") or [c for c, t in df.schema.items() if t.is_numeric()][:30]
    if len(cols) < 2:
        raise ValueError("corr_matrix needs at least 2 numeric columns")
    d = clean(df, cols)
    M = np.column_stack([d[c].cast(pl.Float64).to_numpy() for c in cols])
    if m == "spearman":
        M = np.column_stack([rankdata(M[:, i]) for i in range(M.shape[1])])
    c = np.corrcoef(M.T)
    return {"data": [{"type": "heatmap", "z": c, "x": cols, "y": cols, "zmid": 0, "zmin": -1, "zmax": 1, "text": [[f"{v:.2f}" for v in row] for row in c], "texttemplate": "%{text}",
                      "hovertemplate": "%{y} / %{x}<br>r=%{z:.3f}<extra></extra>", "colorbar": {"title": {"text": m}}}],
            "layout": {"xaxis": {"type": "category"}, "yaxis": {"type": "category", "autorange": "reversed"}, "annotations": [{"text": f"{m}, n={d.height}", "xref": "paper", "yref": "paper", "x": 1, "y": -0.12, "showarrow": False, "xanchor": "right"}]}}


def pacf(ac):
    """Partial autocorrelation phi_kk (k = 1..len(ac)) from autocorrelations rho_1..rho_L by the Durbin-Levinson recursion."""
    L_ = len(ac)
    phi, out = np.zeros((L_ + 1, L_ + 1)), [ac[0]]
    phi[1, 1] = ac[0]
    for k in range(2, L_ + 1):
        num = ac[k - 1] - sum(phi[k - 1, j] * ac[k - 1 - j] for j in range(1, k))
        den = 1 - sum(phi[k - 1, j] * ac[j - 1] for j in range(1, k))
        phi[k, k] = num / den if den else np.nan
        for j in range(1, k):
            phi[k, j] = phi[k - 1, j] - phi[k, k] * phi[k - 1, k - j]
        out.append(phi[k, k])
    return np.array(out)


@chart("correlogram", "relationship", "y:num", opts=("lags", "kind"), sample=demo("btc", y="ret", lags=30))
def correlogram(df, r, o):
    """ACF (kind=acf) or PACF (kind=pacf) stems with the +-1.96/sqrt(n) white-noise band; ACF comes from qb.stats.autocorr."""
    from ..stats import autocorr
    v, kind = fin(df[r["y"]]), o.get("kind", "acf")
    if kind not in ("acf", "pacf"):
        raise ValueError("correlogram kind must be acf|pacf")
    lags = int(min(max(o.get("lags", 40), 1), max(len(v) // 2, 1), 400))
    if len(v) < 5:
        raise ValueError("correlogram needs at least 5 values")
    ac = autocorr(v, lags)["acf"].to_numpy()
    y, x, band = (pacf(ac) if kind == "pacf" else ac), np.arange(1, lags + 1), 1.96 / np.sqrt(len(v))
    bx = [0.5, lags + 0.5]
    return {"data": [{"type": "scatter", "mode": "lines", "x": bx, "y": [band, band], "line": {"width": 0}, "hoverinfo": "skip", "showlegend": False},
                     {"type": "scatter", "mode": "lines", "x": bx, "y": [-band, -band], "line": {"width": 0}, "fill": "tonexty", "fillcolor": "@accent/15", "hoverinfo": "skip", "name": "95% white noise"},
                     {"type": "bar", "x": x, "y": y, "width": 0.12, "name": kind.upper(), "hovertemplate": "lag %{x}<br>%{y:.3f}<extra></extra>"},
                     {"type": "scatter", "mode": "markers", "x": x, "y": y, "marker": {"size": 6}, "showlegend": False, "hoverinfo": "skip"}],
            "layout": L(r, o, x="lag", y=kind.upper(), xaxis={"range": bx}, yaxis={"range": [-1, 1]}, showlegend=False)}


# ======================= P5b Tier B: splom, ternary, parallel coordinates, Andrews curves, hexbin, surface3d, scatter3d =======================
CAP3 = 20_000  # points sent to the browser by the WebGL charts (seeded sample, badge `sampled`)


def _sample(d, cap):
    """(frame, [orig, kept] | None): seeded random row sample when the frame has more than `cap` rows."""
    if d.height <= cap:
        return d, None
    return d[np.sort(np.random.default_rng(0).choice(d.height, cap, replace=False))], [d.height, cap]


def _scene(x, y, z):
    ax = lambda t: {"title": {"text": t}, "gridcolor": "@dim/30", "zerolinecolor": "@dim/50", "showbackground": False}
    return {"xaxis": ax(x), "yaxis": ax(y), "zaxis": ax(z)}


def _s_tern():
    pl, rng = _pl(), np.random.default_rng(8)
    w = np.vstack([rng.dirichlet(a, 60) for a in ([8, 2, 2], [2, 8, 2], [2, 2, 8])])
    return pl.DataFrame({"trend": w[:, 0], "carry": w[:, 1], "value": w[:, 2], "regime": np.repeat(["risk-on", "risk-off", "chop"], 60)}), {"a": "trend", "b": "carry", "c": "value", "color": "regime"}


@chart("splom", "relationship", "cols:num* color:cat?", tier="B", sample=demo("corr", cols=["a", "b", "c", "d"], color="grp"))
def splom(df, r, o):
    """Scatter-plot matrix (lower triangle, 2-8 numeric columns), optional colour split; at most 3000 rows are drawn (seeded sample, badge `sampled`). Alias: scatter_matrix."""
    cols = r["cols"]
    if not 2 <= len(cols) <= 8:
        raise ValueError(f"splom needs 2-8 columns, got {len(cols)}")
    d, samp = _sample(clean(df, cols + ([r["color"]] if r.get("color") else [])), 3000)
    tr = [{"type": "splom", "name": n or "rows", "dimensions": [{"label": c, "values": arr(p[c])} for c in cols], "showupperhalf": False, "diagonal": {"visible": False}, "marker": {"size": 3, "opacity": 0.6}}
          for n, p in split(d, r.get("color"))]
    return {"data": tr, "layout": {"showlegend": len(tr) > 1, "hovermode": "closest", "dragmode": "select"}, **({"sampled": samp} if samp else {})}


@chart("ternary", "relationship", "a:num b:num c:num color:cat?", tier="B", sample=_s_tern)
def ternary(df, r, o):
    """Three-part composition scatter: every row is rescaled so a + b + c = 100% (rows with a negative part or a zero sum are rejected/dropped); optional colour split, at most 20k points."""
    d = clean(df, [r["a"], r["b"], r["c"]] + ([r["color"]] if r.get("color") else []))
    if min(d[c].min() for c in (r["a"], r["b"], r["c"])) < 0:
        raise ValueError("ternary parts must be >= 0")
    s = sum(d[c].cast(_pl().Float64) for c in (r["a"], r["b"], r["c"]))
    d = d.filter(s > 0).with_columns(*[(100 * _pl().col(c).cast(_pl().Float64) / s.filter(s > 0)).alias(c) for c in (r["a"], r["b"], r["c"])])
    d, samp = _sample(d, CAP3)
    tr = [{"type": "scatterternary", "mode": "markers", "name": n or "rows", "a": p[r["a"]].to_numpy(), "b": p[r["b"]].to_numpy(), "c": p[r["c"]].to_numpy(), "marker": {"size": 6, "opacity": 0.8},
           "hovertemplate": f"{r['a']} %{{a:.1f}}%<br>{r['b']} %{{b:.1f}}%<br>{r['c']} %{{c:.1f}}%<extra></extra>"} for n, p in split(d, r.get("color"))]
    ax = lambda k: {"title": {"text": r[k]}, "ticksuffix": "%", "gridcolor": "@dim/30"}
    return {"data": tr, "layout": {"ternary": {"sum": 100, "bgcolor": "@dim/10", "aaxis": ax("a"), "baxis": ax("b"), "caxis": ax("c")}, "showlegend": len(tr) > 1}, **({"sampled": samp} if samp else {})}


@chart("parallel_coordinates", "relationship", "cols:num* color:num?", tier="B", sample=demo("corr", cols=["a", "b", "c", "d"], color="e"))
def parallel_coordinates(df, r, o):
    """One polyline per row across 2-12 numeric axes (each axis scaled to its own range; drag on an axis to filter); colour = a numeric column; at most 5000 rows (seeded sample, badge `sampled`)."""
    cols = r["cols"]
    if not 2 <= len(cols) <= 12:
        raise ValueError(f"parallel_coordinates needs 2-12 columns, got {len(cols)}")
    cc = r.get("color")
    d, samp = _sample(clean(df, cols + ([cc] if cc and cc not in cols else [])), 5000)
    ln = {"color": d[cc].to_numpy(), "showscale": True, "colorbar": {"title": {"text": cc}}} if cc else {"color": "@accent/45"}
    return {"data": [{"type": "parcoords", "dimensions": [{"label": c, "values": d[c].cast(_pl().Float64).to_numpy()} for c in cols], "line": ln}], "layout": {"margin": {"l": 60, "r": 40, "t": 60, "b": 30}}, **({"sampled": samp} if samp else {})}


def andrews(X, t):
    """Andrews (1972) curves: f_x(t) = x1/sqrt(2) + x2 sin t + x3 cos t + x4 sin 2t + x5 cos 2t + ... for rows X (n x p) on the grid t -> (n x len(t))."""
    X = np.atleast_2d(np.asarray(X, float))
    out = np.tile(X[:, [0]] / np.sqrt(2), (1, len(t)))
    for j in range(1, X.shape[1]):
        k = (j + 1) // 2
        out += X[:, [j]] * (np.sin(k * t) if j % 2 else np.cos(k * t))[None, :]
    return out


def _s_andrews():
    pl, rng = _pl(), np.random.default_rng(9)
    m = np.array([[0, 0, 0, 0], [2.0, 1.5, -1, 0.5], [-1.5, 2.0, 1, -1]])
    X = np.vstack([rng.normal(mu, 0.6, (40, 4)) for mu in m])
    return pl.DataFrame({"ret": X[:, 0], "vol": X[:, 1], "skew": X[:, 2], "carry": X[:, 3], "regime": np.repeat(["A", "B", "C"], 40)}), {"cols": ["ret", "vol", "skew", "carry"], "color": "regime"}


@chart("andrews_curves", "relationship", "cols:num* color:cat?", tier="B", sample=_s_andrews)
def andrews_curves(df, r, o):
    """Each row becomes the Fourier curve x1/sqrt(2) + x2 sin t + x3 cos t + ... on t in [-pi, pi]; similar rows give similar curves. Columns are z-scored first (normalize=none to disable); at most 150 rows per colour level."""
    cols = r["cols"]
    d = clean(df, cols + ([r["color"]] if r.get("color") else []))
    X = d.select(_pl().col(c).cast(_pl().Float64) for c in cols).to_numpy()
    if o.get("normalize", "zscore") == "zscore":
        X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    d = d.with_columns(_pl().Series("_i", np.arange(d.height)))
    t, tr = np.linspace(-np.pi, np.pi, 121), []
    for n, p in split(d, r.get("color")):
        ix = p["_i"].to_numpy()
        ix = ix if len(ix) <= 150 else np.sort(np.random.default_rng(0).choice(ix, 150, replace=False))
        Y = andrews(X[ix], t)
        tr.append({"type": "scatter", "mode": "lines", "name": n or "rows", "x": np.tile(np.r_[t, np.nan], len(ix)), "y": np.c_[Y, np.full(len(ix), np.nan)].ravel(), "opacity": 0.5, "line": {"width": 1}, **({} if n else {"line": {"width": 1, "color": "@accent"}}), "hoverinfo": "name"})
    return {"data": tr, "layout": L(r, o, x="t", y="f(t)", showlegend=len(tr) > 1, xaxis={"tickvals": [-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi], "ticktext": ["-pi", "-pi/2", "0", "pi/2", "pi"]})}


def hex_bins(x, y, nx, ar=0.6):
    """Exact hexagonal binning -> (centre x, centre y, count) of the non-empty cells, in data units. Pointy-top hexagons, `nx` cell widths across the x range;
    cell height follows the y range so the hexagons look regular on a plot of aspect ratio h/w = ar. Each point is assigned to the nearest of two
    interleaved rectangular lattices in isotropic units (that IS the hexagonal Voronoi cell), so counts sum to n exactly."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    x0, y0 = x.min(), y.min()
    xr, yr = (np.ptp(x) or 1.0), (np.ptp(y) or 1.0)
    dx, dy = xr / nx, yr / (nx * ar)
    p, q, s3 = (x - x0) / dx, (y - y0) / dy, np.sqrt(3)
    i1, j1 = np.round(p), np.round(q / s3)
    i2, j2 = np.floor(p) + 0.5, np.floor(q / s3) + 0.5
    one = (p - i1) ** 2 + (q - s3 * j1) ** 2 <= (p - i2) ** 2 + (q - s3 * j2) ** 2
    ci, cq = np.where(one, i1, i2), np.where(one, j1, j2) * s3
    col2, row = np.round(ci * 2).astype(np.int64), np.round(cq / (s3 / 2)).astype(np.int64)
    key = (row - row.min()) * (col2.max() - col2.min() + 1) + (col2 - col2.min())
    u, first, cnt = np.unique(key, return_index=True, return_counts=True)
    return x0 + ci[first] * dx, y0 + cq[first] * dy, cnt, dx, dy


def _s_hex():
    pl, rng = _pl(), np.random.default_rng(10)
    z = rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], 20_000)
    return pl.DataFrame({"x": z[:, 0], "y": z[:, 1]}), {"x": "x", "y": "y", "bins": 28}


@chart("hexbin", "relationship", "x:num y:num", tier="B", sample=_s_hex)
def hexbin(df, r, o):
    """Hexagonal 2-D histogram with exact counts (sum = rows). Plotly has no hexbin trace, so hexagons are drawn as true polygons in data coordinates, one trace per count level (8 levels, opacity of the accent colour; log=True spaces levels on log10(1+count)); hover shows the exact count per cell; bins = hexagons across x (default 30)."""
    d = clean(df, [r["x"], r["y"]])
    if d.height < 2:
        raise ValueError("hexbin needs at least 2 rows")
    nx = o.get("bins", 30)
    cx, cy, cnt, dx, dy = hex_bins(d[r["x"]].to_numpy(), d[r["y"]].to_numpy(), nx)
    f = (lambda c: np.log10(1 + c)) if o.get("log") else (lambda c: c.astype(float))
    lv = np.clip(np.ceil(8 * f(cnt) / f(cnt.max())).astype(int), 1, 8)
    ang = np.radians(30 + 60 * np.arange(7))
    R, tr = 1 / np.sqrt(3), []
    for k in range(1, 9):
        m = lv == k
        if not m.any():
            continue
        vx = (cx[m][:, None] + R * dx * np.cos(ang)[None, :])
        vy = (cy[m][:, None] + R * dy * np.sin(ang)[None, :])
        px, py = (np.c_[v, np.full(len(v), np.nan)].ravel() for v in (vx, vy))
        lo, hi = cnt[m].min(), cnt[m].max()
        tr.append({"type": "scatter", "mode": "lines", "name": f"{lo}" if lo == hi else f"{lo}-{hi}", "x": px, "y": py, "fill": "toself", "fillcolor": f"@accent/{12 + 11 * (k - 1)}", "line": {"width": 0.5, "color": "@accent/60"}, "hoverinfo": "skip"})
    tr.append({"type": "scatter", "mode": "markers", "name": "cells", "x": cx, "y": cy, "customdata": cnt, "marker": {"size": 8, "opacity": 0}, "showlegend": False, "hovertemplate": "count %{customdata}<br>x %{x:.4g}, y %{y:.4g}<extra></extra>"})
    return {"data": tr, "layout": L(r, {**o, "log": False}, showlegend=True, legend={"title": {"text": "count"}})}


def _s_surf():
    pl, rng = _pl(), np.random.default_rng(11)
    x, y = rng.uniform(-3, 3, (2, 4000))
    return pl.DataFrame({"x": x, "y": y, "z": np.sin(x) * np.cos(y) + rng.normal(0, 0.05, 4000)}), {"x": "x", "y": "y", "z": "z", "bins": 24}


@chart("surface3d", "relationship", "x:num y:num z:num", tier="B", sample=_s_surf)
def surface3d(df, r, o):
    """3-D surface of z over a bins x bins grid of (x, y) (agg mean|sum|count|min|max, default mean); cells without points stay empty. WebGL: rotate with the mouse."""
    a, n = o.get("agg", "mean"), o.get("bins", 30)
    if a not in ("mean", "sum", "count", "min", "max"):
        raise ValueError("surface3d agg must be mean|sum|count|min|max")
    d = clean(df, [r["x"], r["y"], r["z"]])
    x, y, z = (d[c].cast(_pl().Float64).to_numpy() for c in (r["x"], r["y"], r["z"]))
    ix = np.clip(np.floor((x - x.min()) / (np.ptp(x) or 1) * n).astype(int), 0, n - 1)
    iy = np.clip(np.floor((y - y.min()) / (np.ptp(y) or 1) * n).astype(int), 0, n - 1)
    cnt, s = np.zeros((n, n)), np.zeros((n, n))
    np.add.at(cnt, (iy, ix), 1)
    if a in ("mean", "sum", "count"):
        np.add.at(s, (iy, ix), z)
        g = {"mean": s / np.where(cnt, cnt, np.nan), "sum": s, "count": cnt}[a]
    else:
        g = np.full((n, n), np.inf if a == "min" else -np.inf)
        (np.minimum if a == "min" else np.maximum).at(g, (iy, ix), z)
    g = np.where(cnt > 0, g, np.nan)
    cxs, cys = (np.linspace(v.min(), v.max(), n + 1)[:-1] + np.ptp(v) / n / 2 if np.ptp(v) else np.full(n, v.min()) for v in (x, y))
    return {"data": [{"type": "surface", "x": cxs, "y": cys, "z": g, "connectgaps": False, "colorbar": {"title": {"text": f"{a}({r['z']})"}}}], "layout": {"scene": _scene(r["x"], r["y"], r["z"]), "margin": {"l": 0, "r": 0, "t": 50, "b": 0}}}


@chart("scatter3d", "relationship", "x:num y:num z:num color:cat|num? size:num?", tier="B", sample=demo("corr", x="a", y="b", z="c", color="grp"))
def scatter3d(df, r, o):
    """3-D scatter (WebGL): colour = category (one trace each) or a number (continuous scale), optional size column; at most 20k points (seeded sample, badge `sampled`)."""
    pl, cc, sc = _pl(), r.get("color"), r.get("size")
    d = clean(df, [r["x"], r["y"], r["z"]] + [c for c in (cc, sc) if c])
    if sc and d[sc].min() < 0:
        raise ValueError("size must be non-negative")
    d, samp = _sample(d, CAP3)
    cont = bool(cc) and (d.schema[cc].is_float() or (d.schema[cc].is_integer() and d[cc].n_unique() > 12))
    tr = []
    for n, p in [("", d)] if cont or not cc else split(d, cc):
        mk = {"size": 3 if not sc else (2 + 8 * p[sc].to_numpy() / (float(d[sc].max()) or 1)), "opacity": 0.8}
        if cont:
            mk.update(color=p[cc].to_numpy(), showscale=True, colorbar={"title": {"text": cc}})
        tr.append({"type": "scatter3d", "mode": "markers", "name": n or r["z"], "x": p[r["x"]].to_numpy(), "y": p[r["y"]].to_numpy(), "z": p[r["z"]].to_numpy(), "marker": mk})
    return {"data": tr, "layout": {"scene": _scene(r["x"], r["y"], r["z"]), "showlegend": len(tr) > 1, "margin": {"l": 0, "r": 0, "t": 50, "b": 0}}, **({"sampled": samp} if samp else {})}
