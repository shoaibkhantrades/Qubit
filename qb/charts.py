"""Plotly spec builders (plain dicts, no plotly package). One consistent signature: chart(x, y, *, name, title, xtitle, ytitle, fmt, **layout).
No colours or fonts here: the viewer applies the brand template. `fmt` = d3 tick format of the y axis (".1%", ",.0f"); extra kwargs are
merged into the layout. `y` may be an array or {series name: array}. NaN becomes null. P5's chart registry extends this module."""
import numpy as np

GL = 20_000  # above this many points use WebGL traces


def arr(v):
    """list / numpy / polars Series -> numpy (tz-aware datetimes become naive wall-clock time in that zone, like qb.plot)."""
    if hasattr(v, "dtype") and hasattr(v, "to_numpy") and type(v).__module__.startswith("polars"):
        tz = getattr(v.dtype, "time_zone", None)
        v = (v.dt.replace_time_zone(None) if tz else v).to_numpy()
    return np.asarray(v)


def _layout(title, xtitle, ytitle, fmt, layout):
    lay = {"xaxis": {}, "yaxis": {}}
    if title:
        lay["title"] = {"text": title}
    if xtitle:
        lay["xaxis"]["title"] = {"text": xtitle}
    if ytitle:
        lay["yaxis"]["title"] = {"text": ytitle}
    if fmt:
        lay["yaxis"]["tickformat"] = fmt
    for k, v in layout.items():
        lay[k] = {**lay.get(k, {}), **v} if isinstance(v, dict) and isinstance(lay.get(k), dict) else v
    return lay


def _cat(ax, v):
    """String labels (even "2024") must be a category axis, else Plotly reads them as numbers."""
    if arr(v).dtype.kind in "US" or arr(v).dtype == object:
        ax["type"] = "category"


def _series(y, name):
    return y if isinstance(y, dict) else {name: y}


def _hover(fmt):
    return f"%{{x}}<br>%{{y:{fmt or ''}}}<extra>%{{fullData.name}}</extra>"


def line(x, y, *, name="", title=None, xtitle=None, ytitle=None, fmt=None, mode="lines", shape=None, fill=None, **layout):
    x = arr(x)
    xy = {n: v if isinstance(v, tuple) else (x, v) for n, v in _series(y, name).items()}  # a series may bring its own (x, y)
    tr = [{"type": "scattergl" if len(arr(a)) > GL else "scatter", "mode": mode, "name": n, "x": arr(a), "y": arr(b), "hovertemplate": _hover(fmt),
           **({"line": {"shape": shape}} if shape else {}), **({"fill": fill} if fill else {})} for n, (a, b) in xy.items()]
    return {"data": tr, "layout": _layout(title, xtitle, ytitle, fmt, {"showlegend": len(tr) > 1, **layout})}


def area(x, y, **kw):
    return line(x, y, fill="tozeroy", **kw)


def scatter(x, y, **kw):
    return line(x, y, mode="markers", **kw)


def bar(x, y, *, name="", title=None, xtitle=None, ytitle=None, fmt=None, text=None, **layout):
    """Bars; `text` = per-bar labels (list of str). Several series -> grouped."""
    x = arr(x)
    tr = [{"type": "bar", "name": n, "x": x, "y": arr(v), "hovertemplate": _hover(fmt), **({"text": text, "textposition": "auto"} if text is not None else {})}
          for n, v in _series(y, name).items()]
    lay = _layout(title, xtitle, ytitle, fmt, {"showlegend": len(tr) > 1, "barmode": "group", **layout})
    _cat(lay["xaxis"], x)
    return {"data": tr, "layout": lay}


def heatmap(z, x, y, *, name="", title=None, xtitle=None, ytitle=None, fmt=None, text=None, zmid=0, **layout):
    """z[row=y][col=x]; `text` = matrix of cell labels. zmid=0 centres the diverging scale (use None for a sequential one)."""
    tr = {"type": "heatmap", "name": name, "z": arr(z).astype(float), "x": arr(x), "y": arr(y), "hoverongaps": False,
          "hovertemplate": f"%{{y}} %{{x}}<br>%{{z:{fmt or ''}}}<extra></extra>", **({"zmid": zmid} if zmid is not None else {}),
          **({"text": text, "texttemplate": "%{text}"} if text is not None else {})}
    lay = _layout(title, xtitle, ytitle, None, {"yaxis": {"autorange": "reversed"}, **layout})
    _cat(lay["xaxis"], x)
    _cat(lay["yaxis"], y)
    return {"data": [tr], "layout": lay}


def histogram(values, *, bins=40, normal=False, name="", title=None, xtitle=None, ytitle="count", fmt=None, **layout):
    """Histogram computed in numpy (so 1M values stay small); normal=True overlays the normal pdf with the same mean/std, scaled to counts."""
    v = arr(values).astype(float)
    v = v[np.isfinite(v)]
    cnt, edges = np.histogram(v, bins=bins)
    mid = (edges[:-1] + edges[1:]) / 2
    tr = [{"type": "bar", "name": name or "count", "x": mid, "y": cnt, "hovertemplate": f"%{{x:{fmt or ''}}}<br>%{{y}}<extra></extra>"}]
    if normal and len(v) > 2 and v.std() > 0:
        mu, sd = v.mean(), v.std()
        tr.append({"type": "scatter", "mode": "lines", "name": "normal", "x": mid, "y": len(v) * (edges[1] - edges[0]) * np.exp(-0.5 * ((mid - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))})
    lay = _layout(title, xtitle, ytitle, None, {"showlegend": normal, "bargap": 0.02, **layout})
    if fmt:
        lay["xaxis"]["tickformat"] = fmt
    return {"data": tr, "layout": lay}
