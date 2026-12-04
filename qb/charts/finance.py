"""Price-action charts that ignore time (P5b Tier B): renko, kagi, point & figure. All are CLOSE based and computed in numpy; the pure
functions (renko_bricks, kagi_segments, pnf_columns) are what the tests check by hand."""
import numpy as np

from . import L, arr, chart, clean, demo

_R = "x:time|num|cat close:num high:num? low:num?"


def _prep(df, r):
    """Rows sorted by x with finite values -> (x labels, close, high|None, low|None)."""
    cols = [r["x"], r["close"]] + [r[k] for k in ("high", "low") if r.get(k)]
    d = clean(df, cols).sort(r["x"])
    f = lambda c: d[c].cast(float).to_numpy()
    return arr(d[r["x"]]), f(r["close"]), f(r["high"]) if r.get("high") else None, f(r["low"]) if r.get("low") else None


def atr_first(c, n, h=None, lo=None):
    """Wilder ATR(n) at its first valid bar (= mean of the first n true ranges; past-only, never re-fitted on later data).
    Without high/low the true range is |close - previous close|."""
    if len(c) <= n:
        raise ValueError(f"need more than {n} rows for ATR({n}); pass brick=<size> instead")
    pc = c[:-1]
    tr = np.abs(c[1:] - pc) if h is None else np.maximum.reduce([h[1:] - lo[1:], np.abs(h[1:] - pc), np.abs(lo[1:] - pc)])
    return float(tr[:n].mean())


def _size(c, h, lo, o, what="brick"):
    b = o.get(what) or o.get("brick")
    if b is None:
        b = atr_first(c, int(o.get("atr", 14)), h, lo)
    if not b > 0:
        raise ValueError(f"{what} size must be > 0 (got {b})")
    return float(b)


MAXB = 20_000


def _guard(n, what, how):
    if n > MAXB:
        raise ValueError(f"{what} would draw {n:,} marks (at most {MAXB:,}); {how}")


def _ticks(labels, n=8):
    """Evenly spaced tick positions/labels for an index axis (labels = x values of the events, dates shortened)."""
    s = [str(v)[:16].replace("T", " ") for v in labels]
    idx = np.unique(np.linspace(0, len(s) - 1, min(n, len(s))).astype(int))
    return {"tickmode": "array", "tickvals": idx.tolist(), "ticktext": [s[i] for i in idx]}


def renko_bricks(close, brick):
    """Classic close-based renko -> [(open, close, source row)]. A brick forms when close moves one brick beyond the last brick's close in the trend
    direction; a reversal needs TWO bricks against it (the new brick opens at the last brick's open level)."""
    out, last, d, eps = [], float(close[0]), 0, brick * 1e-9
    for i, c in enumerate(np.asarray(close, float)[1:], 1):
        if d >= 0 and c >= last + brick - eps:
            d = 1
        elif d <= 0 and c <= last - brick + eps:
            d = -1
        elif d == 1 and c <= last - 2 * brick + eps:
            d, last = -1, last - brick
        elif d == -1 and c >= last + 2 * brick - eps:
            d, last = 1, last + brick
        else:
            continue
        while d * (c - last) >= brick - eps:
            out.append((last, last + d * brick, i))
            last += d * brick
    return out


@chart("renko", "time", _R, opts=("brick", "atr"), tier="B", sample=demo("ohlc", x="ts", close="close", high="high", low="low", atr=10))
def renko(df, r, o):
    """Fixed-size bricks, close based, time ignored: brick=<size> or atr=N (default 14; Wilder ATR at the first valid bar, past-only); reversal needs 2 bricks."""
    x, c, h, lo = _prep(df, r)
    b = _size(c, h, lo, o)
    br = renko_bricks(c, b)
    if not br:
        raise ValueError(f"no brick formed: the whole move is smaller than brick={b:.6g}; use a smaller brick")
    _guard(len(br), "renko", "use a larger brick")
    op, cl, src = (np.array(v) for v in zip(*br))
    up, n = cl > op, len(br)
    return {"data": [{"type": "bar", "name": "bricks", "x": np.arange(n), "y": cl - op, "base": op, "width": 1, "marker": {"color": ["@gain" if u else "@loss" for u in up], "line": {"width": 0}},
                      "customdata": [str(x[i])[:16].replace("T", " ") for i in src], "hovertemplate": "%{customdata}<br>%{base:.6g} -> %{y:+.6g}<extra></extra>"}],
            "layout": L(r, o, x=f"brick # (size {b:.6g})", y=r["close"], bargap=0, showlegend=False, xaxis=_ticks([x[i] for i in src]))}


def kagi_segments(close, reversal=None, pct=4.0):
    """Kagi lines -> [(y0, y1, thick)] vertical pieces in order (a segment that crosses the previous shoulder/waist is split there) and
    the turning points. Reversal = `reversal` (absolute) or `pct` % of the current extreme. Starts thick when the first move is up."""
    rev = (lambda ref: reversal) if reversal else (lambda ref: abs(ref) * pct / 100)
    c = np.asarray(close, float)
    p0, d, ext, start = c[0], 0, c[0], c[0]
    segs, turns, thick, peak, trough = [], [], True, None, None

    def close_seg(y0, y1, up):
        nonlocal thick, peak, trough
        edge = peak if up else trough
        crossed = edge is not None and ((up and y1 > edge) or (not up and y1 < edge)) and ((up and y0 < edge) or (not up and y0 > edge))
        if crossed:
            segs.append((y0, edge, thick))
            thick = up
            segs.append((edge, y1, thick))
        else:
            if edge is not None and ((up and y0 >= edge) or (not up and y0 <= edge)):
                thick = up
            segs.append((y0, y1, thick))
        if up:
            peak = y1
        else:
            trough = y1
        turns.append(y1)

    for v in c[1:]:
        if d == 0:
            if abs(v - p0) >= rev(p0):
                d, ext, start = (1 if v > p0 else -1), v, p0
        elif d * (v - ext) > 0:
            ext = v
        elif d * (ext - v) >= rev(ext):
            close_seg(start, ext, d > 0)
            start, d, ext = ext, -d, v
    if d:
        close_seg(start, ext, d > 0)
    return segs, turns


@chart("kagi", "time", "x:time|num|cat close:num", opts=("reversal", "pct"), tier="B", sample=demo("ohlc", x="ts", close="close", pct=1.5))
def kagi(df, r, o):
    """Kagi chart, close based, time ignored: a vertical line reverses when price retraces by reversal=<abs> or pct=% (default 4); thick = broke the previous high, thin = broke the previous low."""
    _, c, _, _ = _prep(df, r)
    segs, turns = kagi_segments(c, o.get("reversal"), o.get("pct", 4.0))
    _guard(len(segs), "kagi", "use a larger reversal/pct")
    if not segs:
        raise ValueError("no kagi line formed: price never moved by the reversal amount; use a smaller reversal/pct")
    xs, i, pd, py = {True: [], False: []}, 0, 0, None
    for y0, y1, th in segs:  # pieces of one vertical line share x; a direction change starts the next line, joined by a horizontal connector
        dr = np.sign(y1 - y0)
        if pd and dr != pd:
            i += 1
            xs[th] += [(i - 1, y0), (i, y0), None]
        xs[th] += [(i, y0), (i, y1), None]
        pd = dr
    tn = {True: "thick (yang)", False: "thin (yin)"}
    return {"data": [{"type": "scatter", "mode": "lines", "name": tn[th], "x": [p[0] if p else None for p in v], "y": [p[1] if p else None for p in v], "line": {"color": "@gain" if th else "@loss", "width": 4 if th else 1.5, "shape": "linear"}, "hoverinfo": "y"}
                     for th, v in xs.items() if v], "layout": L(r, o, x="line #", y=r["close"])}


def pnf_columns(close, box, reversal=3):
    """Point & figure (close method) -> [('X'|'O', k_low, k_high)] with box index k = floor(price / box); the first column starts in the box of the first
    close; a reversal needs `reversal` boxes against the column."""
    k = np.floor(np.asarray(close, float) / box + 1e-9).astype(int)
    cols, d, lo, hi = [], 0, k[0], k[0]
    for v in k[1:]:
        if d >= 0 and v > hi:
            d, hi = 1, v
        elif d <= 0 and v < lo:
            d, lo = -1, v
        elif d == 1 and v <= hi - reversal:
            cols.append(("X", lo, hi))
            d, hi, lo = -1, hi - 1, v
        elif d == -1 and v >= lo + reversal:
            cols.append(("O", lo, hi))
            d, lo, hi = 1, lo + 1, v
    if d:
        cols.append(("X" if d > 0 else "O", lo, hi))
    return cols


@chart("point_figure", "time", _R, opts=("box", "brick", "atr", "reversal"), tier="B", sample=demo("ohlc", x="ts", close="close", high="high", low="low", atr=10))
def point_figure(df, r, o):
    """Point & figure (X rising / O falling columns), close based: box=<size> or atr=N (as renko), reversal=<boxes> (default 3)."""
    x, c, h, lo = _prep(df, r)
    b = _size(c, h, lo, o, "box")
    cols = pnf_columns(c, b, int(o.get("reversal", 3)))
    if not cols:
        raise ValueError(f"no column formed: the whole move is smaller than box={b:.6g}; use a smaller box")
    _guard(sum(z - a + 1 for _, a, z in cols), "point_figure", "use a larger box")
    tr = []
    for sym, name, colr in (("X", "X (rising)", "@gain"), ("O", "O (falling)", "@loss")):
        px, py = [], []
        for j, (s, a, z) in enumerate(cols):
            if s == sym:
                ks = np.arange(a, z + 1)
                px += [j] * len(ks)
                py += ((ks + 0.5) * b).tolist()
        tr.append({"type": "scatter", "mode": "markers", "name": name, "x": px, "y": py, "marker": {"symbol": "x-thin" if sym == "X" else "circle-open", "size": 9, "color": colr, "line": {"width": 2, "color": colr}}, "hovertemplate": "col %{x}<br>%{y:.6g}<extra></extra>"})
    return {"data": tr, "layout": L(r, o, x=f"column # (box {b:.6g}, reversal {int(o.get('reversal', 3))})", y=r["close"])}
