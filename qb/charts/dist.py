"""Distribution charts (P5a Tier A). Everything is summarised in numpy (bins, quantiles, KDE, ECDF) so a million rows stay a few KB."""
from statistics import NormalDist

import numpy as np

from . import L, _DEMO, _pl, chart, demo, fin, split

GROUPS = 30  # box/violin/ridgeline: at most this many groups (the largest are kept)


def groups(df, g, y, top=GROUPS):
    """[(label, finite float array)] per value of column g (one group named y when g is None), sorted by key, at most `top` largest groups."""
    if not g:
        return [(y, fin(df[y]))]
    items = [(k[0], fin(p[y])) for k, p in df.select(g, y).drop_nulls(g).partition_by(g, as_dict=True).items()]
    if len(items) > top:
        items = sorted(items, key=lambda t: -len(t[1]))[:top]
    return [(str(k), v) for k, v in sorted(items, key=lambda t: t[0]) if len(v)]


def kde(v, n=256, bw=None, lo=None, hi=None):
    """Gaussian KDE on a grid -> (grid, density). Silverman bandwidth; above 4000 points a binned approximation is used (density integrates to ~1)."""
    v = fin(v)
    if not len(v):
        raise ValueError("no finite values")
    s, iqr = v.std(), float(np.subtract(*np.percentile(v, [75, 25])))
    a = min(s, iqr / 1.34) if iqr > 0 else s
    bw = bw or (0.9 * a * len(v) ** -0.2 if a > 0 else 1.0)
    g = np.linspace(v.min() - 4 * bw if lo is None else lo, v.max() + 4 * bw if hi is None else hi, n)
    if len(v) <= 4000:
        return g, np.exp(-0.5 * ((g[:, None] - v[None, :]) / bw) ** 2).sum(1) / (len(v) * bw * np.sqrt(2 * np.pi))
    cnt, e = np.histogram(v, bins=2000, range=(g[0], g[-1]))
    step, k = e[1] - e[0], int(4 * bw / (e[1] - e[0])) + 1
    ker = np.exp(-0.5 * (np.arange(-k, k + 1) * step / bw) ** 2)
    return g, np.interp(g, (e[:-1] + e[1:]) / 2, np.convolve(cnt, ker / ker.sum(), mode="same") / (len(v) * step))


@chart("histogram", "distribution", "x:num color:cat?", opts=("normal",), sample=demo("ts", x="ret", color="sym", bins=40))
def histogram(df, r, o):
    """Counts per bin (shared bin edges across colour levels); normalize=percent, normal=True overlays the fitted normal."""
    parts = [(n, fin(d[r["x"]])) for n, d in split(df, r.get("color"))]
    allv = np.concatenate([v for _, v in parts])
    if not len(allv):
        raise ValueError("no finite values")
    edges = np.histogram_bin_edges(allv, o.get("bins", 40))
    mid, w, pct = (edges[:-1] + edges[1:]) / 2, edges[1] - edges[0], o.get("normalize") == "percent"
    tr = []
    for n, v in parts:
        c = np.histogram(v, edges)[0].astype(float)
        tr.append({"type": "bar", "name": n or r["x"], "x": mid, "y": 100 * c / max(len(v), 1) if pct else c, **({"opacity": 0.7} if len(parts) > 1 else {})})
    if o.get("normal") and len(allv) > 2 and allv.std() > 0:
        mu, sd = allv.mean(), allv.std()
        f = (100 if pct else len(allv)) * w * np.exp(-0.5 * ((mid - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
        tr.append({"type": "scatter", "mode": "lines", "name": "normal", "x": mid, "y": f})
    return {"data": tr, "layout": L(r, o, y="% of values" if pct else "count", barmode="overlay", bargap=0.02, showlegend=len(tr) > 1)}


@chart("ecdf", "distribution", "x:num color:cat?", opts=("kind",), sample=demo("ts", x="ret", color="sym"))
def ecdf(df, r, o):
    """Empirical CDF (0..1); kind=count gives cumulative frequency, kind=ogive cumulative counts at bin edges (bins=N)."""
    kind, tr = o.get("kind", "ecdf"), []
    if kind not in ("ecdf", "count", "ogive"):
        raise ValueError("ecdf kind must be ecdf|count|ogive")
    for n, d in split(df, r.get("color")):
        v = np.sort(fin(d[r["x"]]))
        if not len(v):
            continue
        if kind == "ogive":
            c, e = np.histogram(v, o.get("bins", 30))
            x, y, sh = e[1:], np.cumsum(c).astype(float), "linear"
        else:
            x, y, sh = (v, np.arange(1, len(v) + 1) / len(v), "hv") if len(v) <= 2000 else (np.quantile(v, np.linspace(0, 1, 1001)), np.linspace(0, 1, 1001), "hv")
            y = y * len(v) if kind == "count" else y
        tr.append({"type": "scatter", "mode": "lines", "name": n or r["x"], "x": x, "y": y, "line": {"shape": sh}})
    return {"data": tr, "layout": L(r, o, y="cumulative count" if kind != "ecdf" else "P(X <= x)", showlegend=len(tr) > 1, **({} if kind != "ecdf" else {"yaxis": {"range": [0, 1.02]}}))}


@chart("box", "distribution", "y:num x:cat?", sample=demo("ts", y="ret", x="sym"))
def box(df, r, o):
    """Quartile boxes per group (precomputed in numpy: q1/median/q3, Tukey 1.5 IQR whiskers, mean, <=300 outliers per group)."""
    st, rng, ox, oy = [], np.random.default_rng(0), [], []
    for n, v in groups(df, r.get("x"), r["y"], o.get("top", GROUPS)):
        q1, md, q3 = np.percentile(v, [25, 50, 75])
        iqr = q3 - q1
        lo_f, hi_f = v[v >= q1 - 1.5 * iqr].min(), v[v <= q3 + 1.5 * iqr].max()
        out = v[(v < lo_f) | (v > hi_f)]
        out = out if len(out) <= 300 else rng.choice(out, 300, replace=False)
        st.append((n, q1, md, q3, lo_f, hi_f, v.mean(), len(v)))
        ox += [n] * len(out)
        oy += out.tolist()
    c = list(zip(*st))
    return {"data": [{"type": "box", "name": r["y"], "x": list(c[0]), "q1": list(c[1]), "median": list(c[2]), "q3": list(c[3]), "lowerfence": list(c[4]), "upperfence": list(c[5]), "mean": list(c[6]), "boxmean": True,
                      "customdata": list(c[7]), "hovertemplate": "%{x}<br>n=%{customdata}<extra></extra>"},
                     {"type": "scatter", "mode": "markers", "name": "outliers", "x": ox, "y": oy, "marker": {"size": 4, "opacity": 0.6, "color": "@dim"}, "hoverinfo": "y"}],
            "layout": L(r, o, xaxis={"type": "category"}, showlegend=False)}


@chart("violin", "distribution", "y:num x:cat?", sample=demo("ts", y="ret", x="sym"))
def violin(df, r, o):
    """Mirrored KDE per group with inner quartile bar and median dot (density computed in numpy; width = relative density)."""
    gs = groups(df, r.get("x"), r["y"], o.get("top", GROUPS))
    tr, bx, by, mx, my = [], [], [], [], []
    for i, (n, v) in enumerate(gs):
        if len(v) < 2:
            continue
        g, d = kde(v, 128, lo=v.min(), hi=v.max())
        w = 0.45 * d / d.max()
        q1, md, q3 = np.percentile(v, [25, 50, 75])
        tr.append({"type": "scatter", "mode": "lines", "name": n, "fill": "toself", "x": np.r_[i + w, (i - w)[::-1]], "y": np.r_[g, g[::-1]], "hoverinfo": "name", "showlegend": False})
        bx += [i, i, None]
        by += [q1, q3, None]
        mx.append(i)
        my.append(md)
    tr += [{"type": "scatter", "mode": "lines", "x": bx, "y": by, "line": {"color": "@dim", "width": 5}, "hoverinfo": "skip", "showlegend": False},
           {"type": "scatter", "mode": "markers", "x": mx, "y": my, "name": "median", "marker": {"color": "@accent", "size": 7}, "showlegend": False}]
    return {"data": tr, "layout": L(r, o, xaxis={"tickvals": list(range(len(gs))), "ticktext": [n for n, _ in gs], "range": [-0.7, len(gs) - 0.3]})}


@chart("density", "distribution", "x:num color:cat?", opts=("bw",), sample=demo("ts", x="ret", color="sym"))
def density(df, r, o):
    """Kernel density estimate per colour level (Gaussian, Silverman bandwidth unless bw=...; integrates to ~1)."""
    parts = [(n, fin(d[r["x"]])) for n, d in split(df, r.get("color"))]
    allv = np.concatenate([v for _, v in parts])
    bw = o.get("bw")
    lo, hi = allv.min() - 3 * (bw or allv.std() * 0.3), allv.max() + 3 * (bw or allv.std() * 0.3)
    tr = []
    for n, v in parts:
        g, d = kde(v, 256, bw, lo, hi)
        tr.append({"type": "scatter", "mode": "lines", "name": n or r["x"], "x": g, "y": d, "fill": "tozeroy"})
    return {"data": tr, "layout": L(r, o, y="density", showlegend=len(tr) > 1)}


@chart("ridgeline", "distribution", "x:num by:cat", opts=("bw",), sample=demo("ts", x="ret", by="hour", top=12))
def ridgeline(df, r, o):
    """One stacked density ridge per category (e.g. return distribution per hour of day)."""
    gs = groups(df, r["by"], r["x"], o.get("top", 20))
    ks = [kde(v, 160, o.get("bw")) for _, v in gs]
    lo, hi = min(g[0] for g, _ in ks), max(g[-1] for g, _ in ks)
    ks = [kde(v, 160, o.get("bw"), lo, hi) for _, v in gs]
    sc, tr = 1.7 / max(d.max() for _, d in ks), []
    for i, ((n, _), (g, d)) in enumerate(zip(gs, ks)):
        off = len(gs) - 1 - i
        tr += [{"type": "scatter", "mode": "lines", "x": [lo, hi], "y": [off, off], "hoverinfo": "skip", "showlegend": False},
               {"type": "scatter", "mode": "lines", "name": n, "x": g, "y": off + d * sc, "fill": "tonexty", "showlegend": False, "hoverinfo": "name"}]
    return {"data": tr, "layout": L(r, o, y=r["by"], yaxis={"tickvals": list(range(len(gs))), "ticktext": [n for n, _ in gs][::-1], "zeroline": False})}


def _ppf(dist, df=5):
    from ..stats import t_ppf
    return {"norm": NormalDist().inv_cdf, "expon": lambda p: -np.log(1 - p), "uniform": lambda p: p, "logistic": lambda p: np.log(p / (1 - p)),
            "laplace": lambda p: np.sign(p - 0.5) * -np.log(1 - 2 * abs(p - 0.5)), "t": lambda p: t_ppf(p, df)}[dist]


@chart("qq", "distribution", "y:num", opts=("dist", "df"), sample=demo("btc", y="ret"))
def qq(df, r, o):
    """Q-Q plot of the sample against a theoretical distribution (dist=norm|t|expon|uniform|logistic|laplace; df for t) with the quartile line."""
    dist = o.get("dist", "norm")
    if dist not in ("norm", "t", "expon", "uniform", "logistic", "laplace"):
        raise ValueError("qq dist must be norm|t|expon|uniform|logistic|laplace")
    v = np.sort(fin(df[r["y"]]))
    if len(v) < 3:
        raise ValueError("qq needs at least 3 values")
    n = min(len(v), 300 if dist == "t" else 2000)
    p = (np.arange(n) + 0.5) / n if len(v) > n else (np.arange(1, len(v) + 1) - 0.5) / len(v)
    y = np.quantile(v, p) if len(v) > n else v
    f = _ppf(dist, o.get("df", 5))
    x = np.array([f(q) for q in p])
    tq, sq = np.array([f(0.25), f(0.75)]), np.percentile(v, [25, 75])
    b = (sq[1] - sq[0]) / (tq[1] - tq[0])
    xs = np.array([x.min(), x.max()])
    return {"data": [{"type": "scatter", "mode": "markers", "name": "sample", "x": x, "y": y, "marker": {"size": 5}},
                     {"type": "scatter", "mode": "lines", "name": "quartile line", "x": xs, "y": sq[0] + b * (xs - tq[0]), "line": {"color": "@dim", "dash": "dash"}}],
            "layout": L(r, o, x=f"theoretical quantiles ({dist})", y=f"sample quantiles ({r['y']})", showlegend=False)}


# ======================= P5b Tier B: frequency polygon, strip, beeswarm, raincloud, stem & leaf, P-P, Wilkinson dot plot =======================
RAW_CAP = 2000  # raw points kept per group by strip/raincloud/beeswarm (seeded sample; the chart reports `sampled`)
SW_H, SW_SLOT = 480.0, 140.0  # beeswarm nominal geometry in px: plot height, width of one group's slot (see beeswarm)


def _cap(gs, cap=RAW_CAP):
    """[(name, values)] -> same with at most `cap` seeded-random values per group, and [orig, kept] totals (None when nothing was dropped)."""
    rng, out, n0 = np.random.default_rng(0), [], sum(len(v) for _, v in gs)
    for n, v in gs:
        out.append((n, np.sort(rng.choice(v, cap, replace=False)) if len(v) > cap else v))
    n1 = sum(len(v) for _, v in out)
    return out, ([n0, n1] if n1 < n0 else None)


def _xtick(gs, **kw):
    return {"tickvals": list(range(len(gs))), "ticktext": [n for n, _ in gs], "range": [-0.7, len(gs) - 0.3], **kw}


@chart("frequency_polygon", "distribution", "x:num color:cat?", tier="B", sample=demo("ts", x="ret", color="sym", bins=30))
def frequency_polygon(df, r, o):
    """Histogram counts joined by lines at the bin midpoints (shared edges across colour levels), closed with an empty bin at each end; normalize=percent."""
    parts = [(n, fin(d[r["x"]])) for n, d in split(df, r.get("color"))]
    allv = np.concatenate([v for _, v in parts])
    if not len(allv):
        raise ValueError("no finite values")
    edges = np.histogram_bin_edges(allv, o.get("bins", 30))
    w = edges[1] - edges[0]
    mid, pct, tr = np.r_[edges[0] - w / 2, (edges[:-1] + edges[1:]) / 2, edges[-1] + w / 2], o.get("normalize") == "percent", []
    for n, v in parts:
        c = np.histogram(v, edges)[0].astype(float)
        tr.append({"type": "scatter", "mode": "lines+markers", "name": n or r["x"], "x": mid, "y": np.r_[0, 100 * c / max(len(v), 1) if pct else c, 0], "marker": {"size": 4}})
    return {"data": tr, "layout": L(r, o, y="% of values" if pct else "count", showlegend=len(tr) > 1)}


@chart("strip", "distribution", "y:num x:cat?", opts=("jitter",), tier="B", sample=demo("ts", y="ret", x="sym"))
def strip(df, r, o):
    """Every raw value as a dot, jittered sideways per group (seeded, jitter=0.35 half-width); at most 2000 dots per group (random sample, badge `sampled`)."""
    gs, samp = _cap(groups(df, r.get("x"), r["y"], o.get("top", GROUPS)))
    rng, j, tr = np.random.default_rng(1), float(o.get("jitter", 0.35)), []
    kind = "scattergl" if sum(len(v) for _, v in gs) > 20_000 else "scatter"
    for i, (n, v) in enumerate(gs):
        tr.append({"type": kind, "mode": "markers", "name": n, "x": i + rng.uniform(-j, j, len(v)), "y": v, "marker": {"size": 5, "opacity": 0.6}, "hovertemplate": f"{n}<br>%{{y:.6g}}<extra></extra>", "showlegend": False})
    return {"data": tr, "layout": L(r, o, x=r.get("x") or "", xaxis=_xtick(gs)), **({"sampled": samp} if samp else {})}


def swarm_offsets(ypx, d):
    """Beeswarm placement. ypx = point positions along the value axis in px; d = marker diameter in px -> sideways offsets in px such that no two
    points are closer than d. Points are placed in value order, each at the free position nearest the centre line (candidates: 0 and the edges of
    the forbidden intervals left by already placed neighbours)."""
    order = np.argsort(ypx, kind="stable")
    ys, xs = np.asarray(ypx, float)[order], np.zeros(len(ypx))
    lo = 0
    for i in range(len(ys)):
        while ys[i] - ys[lo] >= d:
            lo += 1
        if i == lo:
            continue
        dy, cx = ys[i] - ys[lo:i], xs[lo:i]
        half = np.sqrt(np.maximum(d * d - dy * dy, 0))
        cand = np.r_[0.0, cx - half, cx + half]
        cand = cand[np.argsort(np.abs(cand) + 1e-9 * (np.arange(len(cand)) % 2), kind="stable")]
        ok = ~(np.abs(cand[:, None] - cx[None, :]) < half[None, :] - 1e-9).any(1)
        xs[i] = cand[np.argmax(ok)]
    out = np.zeros(len(ys))
    out[order] = xs
    return out


@chart("beeswarm", "distribution", "y:num x:cat?", opts=("size",), tier="B", sample=demo("ts", y="ret", x="sym"))
def beeswarm(df, r, o):
    """Raw values as non-overlapping dots (swarm placement in numpy, size=marker px, default 6). Assumes a plot ~480 px high and 140 px per group: a much smaller card compresses the swarm (use height=); at most 2000 dots per group."""
    gs, samp = _cap(groups(df, r.get("x"), r["y"], o.get("top", GROUPS)), 1500)
    d = float(o.get("size", 6))
    allv = np.concatenate([v for _, v in gs])
    lo, hi = allv.min(), allv.max()
    k = SW_H / ((hi - lo) or 1.0)  # px per y unit
    tr = []
    for i, (n, v) in enumerate(gs):
        tr.append({"type": "scatter", "mode": "markers", "name": n, "x": i + swarm_offsets((v - lo) * k, d) / SW_SLOT, "y": v, "marker": {"size": d, "opacity": 0.85}, "hovertemplate": f"{n}<br>%{{y:.6g}}<extra></extra>", "showlegend": False})
    return {"data": tr, "layout": L(r, o, x=r.get("x") or "", xaxis=_xtick(gs)), **({"sampled": samp} if samp else {})}


@chart("raincloud", "distribution", "y:num x:cat?", tier="B", sample=demo("ts", y="ret", x="sym"))
def raincloud(df, r, o):
    """Per group: half violin (KDE, right) + box (centre: quartiles, 1.5 IQR whiskers) + the raw points as rain (left, jittered; at most 600 per group, badge `sampled`)."""
    full = groups(df, r.get("x"), r["y"], o.get("top", 12))
    gs, samp = _cap(full, 600)
    rng, tr = np.random.default_rng(2), []
    for i, (n, v) in enumerate(full):
        if len(v) < 2:
            continue
        g, dn = kde(v, 128, lo=v.min(), hi=v.max())
        w = 0.4 * dn / dn.max()
        q1, md, q3 = np.percentile(v, [25, 50, 75])
        iqr = q3 - q1
        tr += [{"type": "scatter", "mode": "lines", "name": n, "x": np.r_[i + 0.08 + w, np.full(1, i + 0.08), (np.full(len(g), i + 0.08))[::-1]], "y": np.r_[g, g[-1], g[::-1]], "fill": "toself", "fillcolor": "@accent/35", "line": {"color": "@accent", "width": 1}, "hoverinfo": "name", "showlegend": False},
               {"type": "box", "name": n, "x": [i], "q1": [q1], "median": [md], "q3": [q3], "lowerfence": [v[v >= q1 - 1.5 * iqr].min()], "upperfence": [v[v <= q3 + 1.5 * iqr].max()], "width": 0.12, "line": {"color": "@dim"}, "fillcolor": "@dim/25", "showlegend": False, "hoverinfo": "name"}]
        p = gs[i][1] if gs[i][0] == n else v
        tr.append({"type": "scatter", "mode": "markers", "name": n, "x": i - 0.12 - rng.uniform(0, 0.22, len(p)), "y": p, "marker": {"size": 4, "color": "@amber/70"}, "hovertemplate": f"{n}<br>%{{y:.6g}}<extra></extra>", "showlegend": False})
    return {"data": tr, "layout": L(r, o, x=r.get("x") or "", xaxis=_xtick(full)), **({"sampled": samp} if samp else {})}


def stem_leaf(v, unit):
    """Sorted values -> ([(stem label, leaves string)], key text). One leaf digit = `unit`; values are truncated toward zero to the leaf unit; empty
    stems between the smallest and largest are kept; negative stems come first ('-0' holds values in (-10 unit, 0))."""
    v = np.sort(np.asarray(v, float))
    k = np.trunc(v / unit + np.sign(v) * 1e-9).astype(int)
    lines = {}
    for neg, s, leaf, x in zip(v < 0, np.abs(k) // 10, np.abs(k) % 10, v):
        lines.setdefault((bool(neg), int(s)), []).append((x, int(leaf)))
    order = lambda t: -t[1] - 0.5 if t[0] else t[1]  # '-0' just below 0, '-1' below that, ...
    lo, hi = min(lines, key=order), max(lines, key=order)
    top_n, top_p = max((s for n, s in lines if n), default=-1), max((s for n, s in lines if not n), default=-1)
    allk = [(True, s) for s in range(top_n, -1, -1)] + [(False, s) for s in range(top_p + 1)]
    allk = [t for t in allk if order(lo) <= order(t) <= order(hi)]
    out = [(("-" if t[0] else "") + str(t[1]), "".join(f" {c}" for _, c in sorted(lines.get(t, [])))) for t in allk]
    return out, f"Key: 1 | 2 = {12 * unit:.6g}"


def _s_stem():
    return _DEMO["btc"]().head(90), {"x": "price"}


@chart("stem_leaf", "distribution", "x:num", opts=("unit",), tier="B", sample=_s_stem)
def stem_leaf_chart(df, r, o):
    """Stem-and-leaf display as a monospace text card (every value visible, sorted); unit=<leaf digit size> (a power of ten; default picks ~2*sqrt(n) stems). At most 2000 values."""
    v = fin(df[r["x"]])
    if not len(v):
        raise ValueError("no finite values")
    if len(v) > 2000:
        raise ValueError(f"stem_leaf shows every value (at most 2000, got {len(v)}); use histogram or sample first")
    u = o.get("unit")
    if not u:
        u = 10.0 ** (np.floor(np.log10((np.ptp(v) or 1) / 5)) + 1)
        while u > 1e-12 and (np.trunc(v.max() / u / 10) - np.trunc(v.min() / u / 10)) < max(np.sqrt(len(v)) / 2, 4) and u / 10 > np.ptp(v) / 1e4:
            u /= 10
    lines, key = stem_leaf(v, u)
    w = max(len(a) for a, _ in lines)
    nb = " "
    text = "<br>".join([f"{a.rjust(w)} |{b}".replace(" ", nb) for a, b in lines] + ["", f"n = {len(v)}   {key}".replace(" ", nb)])
    return {"data": [{"type": "scatter", "mode": "markers", "x": [], "y": [], "showlegend": False}],
            "layout": {"xaxis": {"visible": False}, "yaxis": {"visible": False}, "showlegend": False, "annotations": [{"text": text, "xref": "paper", "yref": "paper", "x": 0.02, "y": 0.98, "xanchor": "left", "yanchor": "top", "showarrow": False, "align": "left", "font": {"family": "monospace", "size": 14}}]}}


def _cdf(dist, v, fit, df=5):
    """Fitted CDF of `dist` evaluated at sorted values v (parameters by moments: norm mean/sd, logistic mean/sd, laplace median/mean abs dev, uniform min/max, expon min + mean, t mean/sd with df)."""
    mu, sd = fit.mean(), fit.std() or 1.0
    if dist == "norm":
        return np.array([NormalDist(mu, sd).cdf(t) for t in v])
    if dist == "logistic":
        return 1 / (1 + np.exp(-(v - mu) / (sd * np.sqrt(3) / np.pi)))
    if dist == "laplace":
        m = np.median(fit)
        b = np.abs(fit - m).mean() or 1.0
        return np.where(v < m, 0.5 * np.exp((v - m) / b), 1 - 0.5 * np.exp(-(v - m) / b))
    if dist == "uniform":
        return (v - fit.min()) / (np.ptp(fit) or 1.0)
    if dist == "expon":
        return 1 - np.exp(-(v - fit.min()) / ((mu - fit.min()) or 1.0))
    from ..stats import t_cdf
    return np.array([t_cdf((t - mu) / (sd * np.sqrt((df - 2) / df)), df) for t in v], float)


@chart("pp", "distribution", "y:num", opts=("dist", "df"), tier="B", sample=demo("btc", y="ret", dist="t", df=4))
def pp(df, r, o):
    """P-P plot: fitted theoretical CDF (x) against the empirical CDF (i - 0.5) / n (y) of the sorted sample; dist=norm|t|logistic|laplace|uniform|expon (parameters fitted by moments), df for t (>2). Sensitive in the centre, QQ in the tails."""
    dist = o.get("dist", "norm")
    if dist not in ("norm", "t", "logistic", "laplace", "uniform", "expon"):
        raise ValueError("pp dist must be norm|t|logistic|laplace|uniform|expon")
    if dist == "t" and o.get("df", 5) <= 2:
        raise ValueError("pp: t needs df > 2")
    v = np.sort(fin(df[r["y"]]))
    if len(v) < 3:
        raise ValueError("pp needs at least 3 values")
    p = (np.arange(1, len(v) + 1) - 0.5) / len(v)
    i = np.linspace(0, len(v) - 1, min(len(v), 2000)).astype(int)  # plot at most 2000 order statistics (fit uses all)
    x, p = _cdf(dist, v[i], v, o.get("df", 5)), p[i]
    return {"data": [{"type": "scatter", "mode": "markers", "name": "sample", "x": x, "y": p, "marker": {"size": 4}}, {"type": "scatter", "mode": "lines", "name": "y = x", "x": [0, 1], "y": [0, 1], "line": {"color": "@dim", "dash": "dash"}}],
            "layout": L(r, o, x=f"theoretical CDF ({dist})", y="empirical CDF", showlegend=False, xaxis={"range": [0, 1]}, yaxis={"range": [0, 1], "scaleanchor": "x"})}


def wilkinson_bins(v, w):
    """Wilkinson dot plot grouping: starting at the smallest value, every value within [start, start + w) joins one stack placed at the mean of its members -> [(centre, count)]."""
    v, out, i = np.sort(np.asarray(v, float)), [], 0
    while i < len(v):
        j = int(np.searchsorted(v, v[i] + w, side="left"))
        out.append((float(v[i:j].mean()), j - i))
        i = j
    return out


@chart("wilkinson_dot", "distribution", "x:num", tier="B", sample=demo("ts", x="ret", top=1, bins=40))
def wilkinson_dot(df, r, o):
    """Wilkinson dot plot: one dot per value, stacked in bins of width range/bins (default 30); dots are true circles of the bin width (y axis is not a measure). At most 3000 values."""
    v = fin(df[r["x"]])
    if len(v) < 2:
        raise ValueError("wilkinson_dot needs at least 2 values")
    if len(v) > 3000:
        raise ValueError(f"wilkinson_dot draws one dot per value (at most 3000, got {len(v)}); use histogram or sample first")
    w = (np.ptp(v) or 1.0) / o.get("bins", 30)
    st = wilkinson_bins(v, w)
    t = np.linspace(0, 2 * np.pi, 17)
    px, py, cx, cy, cn = [], [], [], [], []
    for c, n in st:
        for k in range(n):
            px += (c + w / 2 * np.cos(t)).tolist() + [None]
            py += ((k + 0.5) * w + w / 2 * np.sin(t)).tolist() + [None]
            cx.append(c), cy.append((k + 0.5) * w), cn.append(n)
    return {"data": [{"type": "scatter", "mode": "lines", "x": px, "y": py, "fill": "toself", "fillcolor": "@accent/60", "line": {"color": "@accent", "width": 1}, "hoverinfo": "skip", "showlegend": False},
                     {"type": "scatter", "mode": "markers", "x": cx, "y": cy, "marker": {"size": 10, "opacity": 0}, "customdata": cn, "hovertemplate": "x = %{x:.6g}<br>stack of %{customdata}<extra></extra>", "showlegend": False}],
            "layout": L(r, o, y="", yaxis={"showticklabels": False, "scaleanchor": "x", "rangemode": "tozero"}, showlegend=False)}
