"""Set / hierarchy / flow charts (P5b Tier B): venn (euler), upset, dendrogram, alluvial. Sets come as BOOLEAN membership columns (one row per element)."""
import numpy as np

from . import L, _pl, chart, clean, lab

TOK = ("@accent", "@amber", "@violet")


def _flags(df, cols):
    """Boolean (n x k) membership matrix from boolean (or 0/1) columns; null = not a member."""
    pl, out = _pl(), []
    for c in cols:
        s = df[c]
        if s.dtype == pl.Boolean:
            out.append(s.fill_null(False).to_numpy())
        elif s.dtype.is_integer() and set(s.drop_nulls().unique().to_list()) <= {0, 1}:
            out.append(s.fill_null(0).to_numpy() == 1)
        else:
            raise ValueError(f"set column {c!r} must be boolean (True = member of the set) or 0/1, got {s.dtype}")
    return np.column_stack(out) if out else np.zeros((df.height, 0), bool)


def _s_flags():
    pl, rng = _pl(), np.random.default_rng(12)
    n = 400
    z = rng.normal(size=n)
    return pl.DataFrame({"above_ma": z + rng.normal(0, 1, n) > 0, "high_vol": rng.normal(size=n) - 0.3 * z > 0.4, "funding_pos": z * 0.6 + rng.normal(0, 1, n) > 0.3, "new_high": z + rng.normal(0, 0.8, n) > 1.0}), {"sets": ["above_ma", "high_vol", "funding_pos"]}


# ---------------- venn / euler ----------------
def lens_area(r1, r2, d):
    """Area of the intersection of two circles with radii r1, r2 whose centres are d apart."""
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return float(np.pi * min(r1, r2) ** 2)
    a = r1 * r1 * np.arccos((d * d + r1 * r1 - r2 * r2) / (2 * d * r1)) + r2 * r2 * np.arccos((d * d + r2 * r2 - r1 * r1) / (2 * d * r2))
    return float(a - 0.5 * np.sqrt((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2)))


def solve_distance(r1, r2, area):
    """Centre distance at which two circles overlap in exactly `area` (bisection; the lens area falls monotonically as d grows)."""
    lo, hi = abs(r1 - r2), r1 + r2
    if area >= np.pi * min(r1, r2) ** 2 - 1e-12:
        return lo
    if area <= 0:
        return hi
    for _ in range(80):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if lens_area(r1, r2, m) > area else (lo, m)
    return (lo + hi) / 2


def venn_layout(sizes, pairs):
    """Circle areas = set sizes; the distance of every pair is solved so that its lens area equals the pair's intersection size (exact for 2 sets).
    sizes: [n_i]; pairs: {(i, j): |i and j|} -> (centres (k x 2), radii). With 3 sets the third circle is placed by the triangle of the three distances."""
    rad = np.sqrt(np.asarray(sizes, float) / np.pi)
    k = len(rad)
    dist = {p: solve_distance(rad[p[0]], rad[p[1]], a) for p, a in pairs.items()}
    c = np.zeros((k, 2))
    c[1, 0] = dist[(0, 1)]
    if k == 3:
        ab, ac, bc = dist[(0, 1)], dist[(0, 2)], dist[(1, 2)]
        x = (ac * ac - bc * bc + ab * ab) / (2 * ab) if ab else 0.0
        c[2] = [x, np.sqrt(max(ac * ac - x * x, 0.0))]
    return c, rad


def _poly(c, r, n=120):
    t = np.linspace(0, 2 * np.pi, n)
    return c[0] + r * np.cos(t), c[1] + r * np.sin(t)


@chart("venn", "composition", "sets:cat*", tier="B", sample=_s_flags)
def venn(df, r, o):
    """Venn / Euler diagram of 2 or 3 sets from boolean columns: circle AREA = set size and, for each pair, the overlap area = the pair's intersection size (exact for 2 sets; with 3 sets the triple region is not fitted). Numbers are exclusive region counts. Alias: euler."""
    cols = r["sets"]
    if len(cols) not in (2, 3):
        raise ValueError(f"venn needs 2 or 3 set columns, got {len(cols)}; use upset for more")
    M = _flags(df.select(cols), cols)
    sizes = M.sum(0)
    if (sizes == 0).any():
        raise ValueError(f"set {cols[int(np.argmin(sizes))]!r} is empty")
    pairs = {(i, j): int((M[:, i] & M[:, j]).sum()) for i in range(len(cols)) for j in range(i + 1, len(cols))}
    c, rad = venn_layout(sizes, pairs)
    tr = []
    for i, nm in enumerate(cols):
        x, y = _poly(c[i], rad[i])
        tr.append({"type": "scatter", "mode": "lines", "name": f"{nm} ({int(sizes[i]):,})", "x": x, "y": y, "fill": "toself", "fillcolor": TOK[i] + "/25", "line": {"color": TOK[i], "width": 2}, "hoverinfo": "name"})
    lo, hi = (c - rad[:, None]).min(0), (c + rad[:, None]).max(0)  # label each exclusive region at the centroid of its pixels
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 300), np.linspace(lo[1], hi[1], 300))
    code = sum(((gx - c[i, 0]) ** 2 + (gy - c[i, 1]) ** 2 <= rad[i] ** 2).astype(int) << i for i in range(len(cols)))
    pat = (M * (1 << np.arange(len(cols)))).sum(1)
    tx, ty, tt, hid = [], [], [], 0
    for cd in np.unique(pat[pat > 0]):
        n = int((pat == cd).sum())
        m = code == cd
        if m.any():
            tx.append(float(gx[m].mean())), ty.append(float(gy[m].mean())), tt.append(f"{n:,}")
        else:
            hid += 1
    tr.append({"type": "scatter", "mode": "text", "x": tx, "y": ty, "text": tt, "hoverinfo": "skip", "showlegend": False})
    note = f" ({hid} region(s) not drawable at this fit)" if hid else ""
    return {"data": tr, "layout": {"title": {"text": "venn: " + ", ".join(cols) + note}, "xaxis": {"visible": False, "scaleanchor": "y"}, "yaxis": {"visible": False}, "showlegend": True}}


# ---------------- upset ----------------
def upset_counts(M):
    """Boolean membership matrix (n x k) -> {tuple of set indices: number of rows that are in EXACTLY those sets}; rows in no set are not counted."""
    out = {}
    for row in map(tuple, np.asarray(M, bool)):
        key = tuple(i for i, b in enumerate(row) if b)
        if key:
            out[key] = out.get(key, 0) + 1
    return out


@chart("upset", "composition", "sets:cat*", tier="B", sample=_s_flags)
def upset(df, r, o):
    """UpSet plot (readable beyond 3 sets): bars = size of each EXACT intersection (rows in exactly those sets), dot matrix underneath marks its sets, left bars = set sizes; top=20 largest intersections (sort=x orders by degree)."""
    cols = r["sets"]
    if not 2 <= len(cols) <= 12:
        raise ValueError(f"upset needs 2-12 set columns, got {len(cols)}")
    M = _flags(df.select(cols), cols)
    cnt = upset_counts(M)
    if not cnt:
        raise ValueError("no row belongs to any set")
    items = sorted(cnt.items(), key=(lambda kv: (len(kv[0]), -kv[1])) if o.get("sort") == "x" else (lambda kv: (-kv[1], len(kv[0]))))[: o.get("top", 20)]
    k, m = len(cols), len(items)
    xs, ys = np.arange(m), np.array([v for _, v in items], float)
    mx, my, lx, ly = [], [], [], []
    for j, (key, _) in enumerate(items):
        mx += [j] * k
        my += list(range(k))
        lx += [j, j, None]
        ly += [min(key), max(key), None]
    hit = [(j, i) for j, (key, _) in enumerate(items) for i in key]
    sizes = M.sum(0)
    tr = [{"type": "scatter", "mode": "markers", "x": mx, "y": my, "marker": {"size": 10, "color": "@dim/25"}, "hoverinfo": "skip", "showlegend": False},
          {"type": "scatter", "mode": "lines", "x": lx, "y": ly, "line": {"color": "@accent", "width": 3}, "hoverinfo": "skip", "showlegend": False},
          {"type": "scatter", "mode": "markers", "x": [a for a, _ in hit], "y": [b for _, b in hit], "marker": {"size": 10, "color": "@accent"}, "hoverinfo": "skip", "showlegend": False},
          {"type": "bar", "x": xs, "y": ys, "xaxis": "x2", "yaxis": "y2", "marker": {"color": "@accent"}, "text": [f"{int(v):,}" for v in ys], "textposition": "outside", "customdata": [" + ".join(cols[i] for i in key) for key, _ in items], "hovertemplate": "%{customdata}<br>%{y:,} rows<extra></extra>", "showlegend": False, "cliponaxis": False},
          {"type": "bar", "orientation": "h", "x": sizes, "y": np.arange(k), "xaxis": "x3", "yaxis": "y3", "marker": {"color": "@dim/60"}, "hovertemplate": "%{x:,} rows<extra></extra>", "showlegend": False}]
    rng = [-0.5, m - 0.5]
    hid = {"showgrid": False, "zeroline": False}
    return {"data": tr, "layout": {"xaxis": {"domain": [0.25, 1], "range": rng, "showticklabels": False, **hid, "anchor": "y"},
                                   "yaxis": {"domain": [0, 0.5], "tickvals": list(range(k)), "ticktext": cols, "range": [k - 0.5, -0.5], **hid, "anchor": "x"},
                                   "xaxis2": {"domain": [0.25, 1], "range": rng, "showticklabels": False, "anchor": "y2", **hid}, "yaxis2": {"domain": [0.55, 1], "anchor": "x2", "title": {"text": "rows in exactly these sets"}},
                                   "xaxis3": {"domain": [0, 0.2], "autorange": "reversed", "anchor": "y3", "title": {"text": "set size"}, **hid}, "yaxis3": {"domain": [0, 0.5], "range": [k - 0.5, -0.5], "showticklabels": False, "anchor": "x3", **hid},
                                   "showlegend": False, "bargap": 0.35}}


# ---------------- dendrogram ----------------
def linkage(X, method="average"):
    """Agglomerative clustering of the rows of X (Euclidean) -> Z (n-1 rows: id1, id2, height, size); new clusters get ids n, n+1, ... in merge order (scipy layout).
    method single|complete|average (UPGMA) via Lance-Williams; ward = merge minimising the increase of within-cluster sum of squares, height sqrt(2 n1 n2 / (n1 + n2)) * |c1 - c2|."""
    if method not in ("single", "complete", "average", "ward"):
        raise ValueError("dendrogram method must be single|complete|average|ward")
    X = np.asarray(X, float)
    n = len(X)
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    ids, sz, cen, Z = list(range(n)), np.ones(n), X.copy(), []
    for step in range(n - 1):
        a = len(ids)
        if method == "ward":
            d2 = ((cen[:, None, :] - cen[None, :, :]) ** 2).sum(-1) * (2 * sz[:, None] * sz[None, :] / (sz[:, None] + sz[None, :]))
            np.fill_diagonal(d2, np.inf)
            i, j = sorted(np.unravel_index(np.argmin(d2), d2.shape))
            h = float(np.sqrt(d2[i, j]))
        else:
            M = D.copy()
            np.fill_diagonal(M, np.inf)
            i, j = sorted(np.unravel_index(np.argmin(M), M.shape))
            h = float(M[i, j])
        Z.append((ids[i], ids[j], h, sz[i] + sz[j]))
        if method != "ward":
            new = {"single": np.minimum, "complete": np.maximum}.get(method, lambda p, q: (sz[i] * p + sz[j] * q) / (sz[i] + sz[j]))(D[i], D[j])
            D[i, :], D[:, i] = new, new
            D = np.delete(np.delete(D, j, 0), j, 1)
        cen[i] = (sz[i] * cen[i] + sz[j] * cen[j]) / (sz[i] + sz[j])
        sz[i] += sz[j]
        ids[i] = n + step
        ids.pop(j)
        cen, sz = np.delete(cen, j, 0), np.delete(sz, j)
    return np.array(Z, float)


def _s_dendro():
    pl, rng = _pl(), np.random.default_rng(13)
    names = ["BTC", "ETH", "BNB", "SOL", "ADA", "XRP", "DOGE", "AVAX", "DOT", "LINK", "UNI", "AAVE", "LTC", "BCH", "ATOM", "NEAR"]
    X = np.vstack([rng.normal(mu, 0.5, (len(g), 3)) for mu, g in ((0, names[:4]), (2.5, names[4:10]), (-2.0, names[10:]))])
    return pl.DataFrame({"asset": names, "ret": X[:, 0], "vol": X[:, 1], "beta": X[:, 2]}), {"cols": ["ret", "vol", "beta"], "label": "asset"}


@chart("dendrogram", "relationship", "cols:num* label:cat?", opts=("method",), tier="B", sample=_s_dendro)
def dendrogram(df, r, o):
    """Hierarchical clustering tree of the ROWS over the numeric columns (z-scored unless normalize=none; Euclidean; method=average|single|complete|ward); heights = merge distance; label = leaf names; at most 200 rows."""
    cols, lb = r["cols"], r.get("label")
    d = clean(df, cols + ([lb] if lb else []))
    if not 2 <= d.height <= 200:
        raise ValueError(f"dendrogram needs 2-200 rows, got {d.height}; aggregate or sample first")
    X = d.select(_pl().col(c).cast(_pl().Float64) for c in cols).to_numpy()
    if o.get("normalize", "zscore") == "zscore":
        X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    Z, n = linkage(X, o.get("method", "average")), d.height
    names = lab(d[lb]) if lb else [str(i) for i in range(n)]
    kids = {n + i: (int(z[0]), int(z[1])) for i, z in enumerate(Z)}
    order, st = [], [n + len(Z) - 1]
    while st:  # depth-first leaf order, left child first
        v = st.pop()
        (st.extend(kids[v][::-1]) if v in kids else order.append(v))
    pos = {v: float(i) for i, v in enumerate(order)}
    hgt = {v: 0.0 for v in range(n)}
    px, py, mx, my, mc = [], [], [], [], []
    for i, z in enumerate(Z):
        u, v, h = int(z[0]), int(z[1]), float(z[2])
        pos[n + i], hgt[n + i] = (pos[u] + pos[v]) / 2, h
        px += [pos[u], pos[u], pos[v], pos[v], None]
        py += [hgt[u], h, h, hgt[v], None]
        mx.append(pos[n + i]), my.append(h), mc.append(int(z[3]))
    return {"data": [{"type": "scatter", "mode": "lines", "x": px, "y": py, "line": {"color": "@accent", "width": 1.5}, "hoverinfo": "skip", "showlegend": False},
                     {"type": "scatter", "mode": "markers", "x": mx, "y": my, "customdata": mc, "marker": {"size": 5, "color": "@amber"}, "hovertemplate": "merge at %{y:.4g}<br>%{customdata} rows<extra></extra>", "showlegend": False}],
            "layout": L(r, o, x="", y=f"merge distance ({o.get('method', 'average')})", showlegend=False, xaxis={"tickvals": list(range(n)), "ticktext": [names[v] for v in order], "tickangle": -60 if n > 12 else 0, "showgrid": False, "automargin": True})}


# ---------------- alluvial ----------------
def _s_alluvial():
    pl, rng = _pl(), np.random.default_rng(14)
    n = 800
    reg = rng.choice(["Bull", "Bear", "Range"], n, p=[0.4, 0.3, 0.3])
    sig = np.array([rng.choice(["Long", "Flat", "Short"], p={"Bull": [0.6, 0.3, 0.1], "Bear": [0.1, 0.3, 0.6], "Range": [0.3, 0.4, 0.3]}[g]) for g in reg])
    out = np.where(rng.random(n) < np.where(sig == "Flat", 0.5, 0.58), "Win", "Loss")
    return pl.DataFrame({"regime": reg, "signal": sig, "outcome": out}), {"dims": ["regime", "signal", "outcome"]}


@chart("alluvial", "flow", "dims:cat* value:num?", tier="B", sample=_s_alluvial)
def alluvial(df, r, o):
    """Alluvial / parallel-categories diagram: 2-6 categorical columns left to right, ribbons = rows sharing the same path (value summed, rows counted without value; ribbons coloured by the first column; each dimension keeps its top=12 categories + Other). Alias: parallel_categories."""
    pl, dims = _pl(), r["dims"]
    if not 2 <= len(dims) <= 6:
        raise ValueError(f"alluvial needs 2-6 category columns, got {len(dims)}")
    d = df.select([pl.col(c).cast(pl.Utf8).fill_null("(null)") for c in dims] + [(pl.col(r["value"]).cast(pl.Float64) if r.get("value") else pl.lit(1.0)).alias("_v")]).filter(pl.col("_v") > 0)
    top = o.get("top", 12)
    for c in dims:
        keep = d.group_by(c).agg(pl.col("_v").sum()).sort("_v", descending=True)[c].to_list()[:top]
        d = d.with_columns(pl.when(pl.col(c).is_in(keep)).then(pl.col(c)).otherwise(pl.lit("Other")).alias(c))
    g = d.group_by(dims).agg(pl.col("_v").sum()).sort(dims)
    if g.height > 20_000:
        raise ValueError(f"alluvial: {g.height:,} distinct paths; use fewer columns or a smaller top")
    first = g[dims[0]].to_list()
    code = {k: i for i, k in enumerate(dict.fromkeys(first))}
    return {"data": [{"type": "parcats", "dimensions": [{"label": c, "values": g[c].to_list()} for c in dims], "counts": g["_v"].to_numpy(), "line": {"color": [code[k] for k in first], "shape": "hspline"}, "hoveron": "color", "arrangement": "freeform"}], "layout": {"margin": {"l": 70, "r": 70, "t": 60, "b": 30}}}
