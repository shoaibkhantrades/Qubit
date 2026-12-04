"""P5b Tier B charts: hand-computed known answers (every expected value below was derived on paper, not by running the code)."""
import json
import numpy as np
import pytest

pl = pytest.importorskip("polars")
import qb.charts as ch  # noqa: E402
from qb.show import _json  # noqa: E402

dump = lambda sp: json.dumps(_json(sp), allow_nan=False)


def S(t, **kw):
    df, k = ch.CHARTS[t].sample()
    return ch.spec(t, df, **{**k, **kw})


def test_tier_b_registered_and_aliases():
    for a, t in (("coxcomb", "nightingale_rose"), ("polar_area", "nightingale_rose"), ("mosaic", "marimekko"), ("scatter_matrix", "splom"), ("parallel_categories", "alluvial"), ("timeline", "gantt"), ("euler", "venn")):
        if t in ch.CHARTS:
            sp, sp2 = S(t), ch.spec(a, *ch.CHARTS[t].sample()[:1], **ch.CHARTS[t].sample()[1])
            assert len(sp["data"]) == len(sp2["data"])
    assert "hexbin" in ch.CHARTS or "hexbin" in ch.catalog().filter(pl.col("status") == "planned")["type"].to_list()
    assert not set(ch.CHARTS) & set(ch.catalog().filter(pl.col("status") == "planned")["type"])


# ---------------- finance ----------------
def test_renko_brick_sequence():
    from qb.charts.finance import atr_first, renko_bricks
    # brick 1, base 10: 11.5 -> up 10-11; 13.2 -> up 11-12, 12-13; 11.0 is a 2-brick reversal -> down 12-11; 9.9 -> down 11-10; 11.0 no reversal yet; 12.2 -> up 11-12
    b = renko_bricks([10, 11.5, 13.2, 12.5, 11.0, 9.9, 11.0, 12.2], 1)
    assert [(o, c) for o, c, _ in b] == [(10, 11), (11, 12), (12, 13), (12, 11), (11, 10), (11, 12)]
    assert renko_bricks([10, 10.9, 9.1], 1) == []  # moves smaller than one brick form nothing
    assert atr_first(np.array([10.0, 12, 11, 15]), 2) == 1.5  # TR = 2, 1, 4 -> mean of the first two
    with pytest.raises(ValueError, match="more than"):
        atr_first(np.array([1.0, 2]), 5)


def test_kagi_reversal_and_thickness():
    from qb.charts.finance import kagi_segments
    segs, turns = kagi_segments([10, 13, 10.5, 14, 9, 12], reversal=2)
    assert [float(t) for t in turns] == [13, 10.5, 14, 9, 12]
    # up 10-13, down 13-10.5, up 10.5-14 (crosses the old shoulder 13), down 14-9 (crosses the old waist 10.5 -> turns thin), up 9-12 stays thin
    assert [(float(a), float(b), t) for a, b, t in segs] == [(10, 13, True), (13, 10.5, True), (10.5, 13, True), (13, 14, True), (14, 10.5, True), (10.5, 9, False), (9, 12, False)]
    assert kagi_segments([10, 10.5, 11], reversal=2)[0] == []  # never moved by the reversal amount
    assert [float(t) for t in kagi_segments([100, 110, 105.6, 120], pct=4)[1]] == [110, 105.6, 120]  # 4% of 110 = 4.4: 110 -> 105.6 reverses


def test_point_figure_columns():
    from qb.charts.finance import pnf_columns
    c = pnf_columns([10.2, 11.5, 13.1, 12.4, 10.9, 10.1, 9.7, 12.6], 1, 3)
    assert [(s, int(a), int(b)) for s, a, b in c] == [("X", 10, 13), ("O", 9, 12), ("X", 10, 12)]


def test_finance_charts_validate():
    df = pl.DataFrame({"t": np.arange(5), "c": [1.0, 1.1, 1.2, 1.1, 1.0]})
    with pytest.raises(ValueError, match="more than"):
        ch.spec("renko", df, x="t", close="c")  # default ATR(14) needs 15 rows
    with pytest.raises(ValueError, match="no brick"):
        ch.spec("renko", df, x="t", close="c", brick=5)
    assert len(ch.spec("renko", df, x="t", close="c", brick=0.1)["data"][0]["x"]) >= 2


# ---------------- time ----------------
def test_calendar_heatmap_grid():
    from qb.charts.time import cal_grid
    d = np.array(["2024-01-01", "2024-03-15", "2024-12-31", "2025-01-01"], "datetime64[D]")
    g = cal_grid(d, [1.0, 2.0, 3.0, 4.0])
    z, t, firsts = g[2024]
    assert z[0, 0] == 1 and z[4, 10] == 2 and t[4, 10] == "2024-03-15"  # Monday week 0; Friday doy 75 -> week (74 + 0) // 7 = 10
    assert z[1, 52] == 3 and np.isnan(z).sum() == 7 * 54 - 3  # Tue 2024-12-31: doy0 365, week 365 // 7 = 52
    assert g[2025][0][2, 0] == 4 and firsts[2] == (8, 2)  # Wed 2025-01-01 is week 0; 1 Mar 2024 = doy 60 -> week 8


def test_gantt_durations_and_order():
    df = pl.DataFrame({"k": ["b", "a", "b"], "s": [np.datetime64("2024-01-01", "ms"), np.datetime64("2024-01-05", "ms"), np.datetime64("2024-01-10", "ms")],
                       "e": [np.datetime64("2024-01-03", "ms"), np.datetime64("2024-01-06", "ms"), np.datetime64("2024-01-11", "ms")]})
    sp = ch.spec("gantt", df, task="k", start="s", end="e")
    assert sp["data"][0]["x"].tolist() == [172_800_000, 86_400_000, 86_400_000] and sp["layout"]["yaxis"]["categoryarray"] == ["b", "a"]
    with pytest.raises(ValueError, match="end < start"):
        ch.spec("gantt", df.rename({"s": "e", "e": "s"}), task="k", start="s", end="e")


def test_spiral_position():
    from qb.charts.time import spiral_pos
    t, f = spiral_pos(np.array(["2024-07-01", "2025-07-01", "2024-01-01"], "datetime64[ms]"), "year")
    assert np.allclose(f, [182 / 366, 181 / 365, 0]) and t.tolist() == [0, 1, 0]  # 2024 is a leap year
    t, f = spiral_pos(np.array(["2024-01-01T00", "2024-01-07T12", "2024-01-08"], "datetime64[ms]"), "week")  # Monday-based weeks
    assert np.allclose(f, [0, 6.5 / 7, 0]) and t.tolist() == [0, 0, 1]
    t, f = spiral_pos(np.array([0.0, 5, 12]), 10)
    assert t.tolist() == [0, 0, 1] and np.allclose(f, [0, 0.5, 0.2])
    with pytest.raises(ValueError, match="period"):
        ch.spec("spiral", pl.DataFrame({"x": [1.0, 2], "y": [1.0, 2]}), x="x", y="y")


def test_streamgraph_baselines_and_thickness():
    from qb.charts.time import stream_baseline
    V = np.array([[1.0, 3], [1, 1]])  # d3 stackOffsetWiggle by hand: s1 = 3 + 1 = 4, s2 = 1*3 + 2*1 = 5 -> baseline [0, -1.25]
    assert np.allclose(stream_baseline(V, "wiggle"), [0, -1.25]) and np.allclose(stream_baseline(V), [-1, -2])
    for off in ("silhouette", "wiggle"):
        sp = S("streamgraph", offset=off)
        for a, b in zip(sp["data"][:-1], sp["data"][1:]):  # layer thickness == the series value at every x
            assert np.allclose(np.asarray(b["y"]) - np.asarray(a["y"]), b["customdata"])
    with pytest.raises(ValueError, match="non-negative"):
        ch.spec("streamgraph", pl.DataFrame({"x": [1, 2], "y": [-1.0, 1], "c": ["a", "a"]}), x="x", y="y", color="c")


def test_sparkline_thinning_keeps_spikes():
    from qb.charts.time import minmax_idx
    y = np.zeros(5000)
    y[1234], y[3000] = 50, -40
    ix = minmax_idx(y, 600)
    assert len(ix) <= 700 and 1234 in ix and 3000 in ix
    assert len(S("sparkline_grid")["data"]) == 24 and len(S("sparkline_grid", ncols=3)["layout"]["annotations"]) == 12


# ---------------- distribution ----------------
def test_frequency_polygon_counts():
    df = pl.DataFrame({"x": [0.5, 1.5, 1.6, 2.5, 2.6, 2.7]})
    sp = ch.spec("frequency_polygon", df, x="x", bins=3)["data"][0]  # edges 0.5, 1.1667, 1.8333, 2.7 -> counts 1, 2, 3? computed by numpy edges below
    y, x = np.asarray(sp["y"]), np.asarray(sp["x"])
    assert y[0] == 0 and y[-1] == 0 and y.sum() == 6 and len(y) == 5
    assert np.allclose(np.diff(x), np.diff(x)[0])  # equally spaced midpoints incl. the two empty end bins
    assert np.allclose(ch.spec("frequency_polygon", df, x="x", bins=3, normalize="percent")["data"][0]["y"].sum(), 100)


def test_strip_and_raincloud_cap_and_sample():
    rng = np.random.default_rng(0)
    df = pl.DataFrame({"v": rng.normal(size=9000), "g": np.repeat(["a", "b", "c"], 3000)})
    sp = ch.spec("strip", df, y="v", x="g")
    assert [len(t["y"]) for t in sp["data"]] == [2000] * 3 and sp["sampled"] == [9000, 6000]
    rc = ch.spec("raincloud", df, y="v", x="g")
    assert rc["sampled"] == [9000, 1800] and sum(1 for t in rc["data"] if t["type"] == "box") == 3
    b = rc["data"][1]
    v = df.filter(pl.col("g") == "a")["v"].to_numpy()
    assert np.allclose([b["q1"][0], b["median"][0], b["q3"][0]], np.percentile(v, [25, 50, 75]))


def test_beeswarm_no_overlap():
    from qb.charts.dist import SW_H, SW_SLOT, swarm_offsets
    rng = np.random.default_rng(3)
    y = rng.normal(size=800) * 40
    off = swarm_offsets(y, 6.0)
    d = np.hypot(off[:, None] - off[None, :], y[:, None] - y[None, :]) + np.eye(800) * 1e9
    assert d.min() >= 6.0 - 1e-6 and np.abs(off).max() > 0  # every pair at least one marker diameter apart
    assert np.allclose(swarm_offsets(np.array([0.0, 100.0]), 6.0), 0)  # far apart points stay on the centre line
    o = swarm_offsets(np.array([0.0, 1.0]), 6.0)  # two touching points: one on the line, one pushed sideways by sqrt(36 - 1)
    assert abs(abs(o[0] - o[1]) - np.sqrt(35)) < 1e-9
    df = pl.DataFrame({"v": rng.normal(size=600), "g": np.repeat(["a", "b"], 300)})
    sp = ch.spec("beeswarm", df, y="v", x="g", size=8)  # chart level: same px geometry as the module constants
    allv = df["v"].to_numpy()
    k = SW_H / np.ptp(allv)
    for i, t in enumerate(sp["data"]):
        px, py = (np.asarray(t["x"]) - i) * SW_SLOT, (np.asarray(t["y"]) - allv.min()) * k
        dd = np.hypot(px[:, None] - px[None, :], py[:, None] - py[None, :]) + np.eye(len(px)) * 1e9
        assert dd.min() >= 8 - 1e-6


def test_stem_and_leaf():
    from qb.charts.dist import stem_leaf
    assert stem_leaf([12, 15, 21, 23, 23, 38, 5], 1)[0] == [("0", " 5"), ("1", " 2 5"), ("2", " 1 3 3"), ("3", " 8")]
    lines, key = stem_leaf([1.2, 1.5, 2.1, 4.0], 0.1)
    assert lines == [("1", " 2 5"), ("2", " 1"), ("3", ""), ("4", " 0")] and key == "Key: 1 | 2 = 1.2"  # empty stem 3 is kept
    assert stem_leaf([-1.2, -0.4, 0.3], 0.1)[0] == [("-1", " 2"), ("-0", " 4"), ("0", " 3")]
    sp = ch.spec("stem_leaf", pl.DataFrame({"x": [12.0, 15, 21, 23, 23, 38, 5]}), x="x", unit=1)
    t = sp["layout"]["annotations"][0]["text"]
    assert "n = 7" in t and t.count("<br>") == 5  # 4 stem lines, a blank line and the key line = 5 separators
    with pytest.raises(ValueError, match="at most 2000"):
        ch.spec("stem_leaf", pl.DataFrame({"x": np.arange(3000.0)}), x="x")


def test_pp_known_points():
    sp = ch.spec("pp", pl.DataFrame({"y": [1.0, 2, 3]}), y="y", dist="uniform")["data"][0]  # F = (v-1)/2 = 0, .5, 1; empirical (i-.5)/3
    assert np.allclose(sp["x"], [0, 0.5, 1]) and np.allclose(sp["y"], [1 / 6, 0.5, 5 / 6])
    rng = np.random.default_rng(4)
    n = ch.spec("pp", pl.DataFrame({"y": rng.normal(size=4000)}), y="y")["data"][0]
    assert len(n["x"]) == 2000 and np.abs(np.asarray(n["x"]) - np.asarray(n["y"])).max() < 0.03  # normal data on a normal fit hugs y = x
    with pytest.raises(ValueError, match="df > 2"):
        ch.spec("pp", pl.DataFrame({"y": [1.0, 2, 3]}), y="y", dist="t", df=2)


def test_wilkinson_stacks():
    from qb.charts.dist import wilkinson_bins
    assert wilkinson_bins([1, 1.2, 1.4, 3, 3.1, 7], 1) == [(pytest.approx(1.2), 3), (pytest.approx(3.05), 2), (7.0, 1)]
    sp = ch.spec("wilkinson_dot", pl.DataFrame({"x": [1.0, 1.2, 1.4, 3.0, 3.1, 7.0]}), x="x", bins=6)  # width = 6 / 6 = 1
    assert sum(sp["data"][1]["customdata"]) == 3 * 3 + 2 * 2 + 1  # one hover point per dot, carrying its stack size
    assert sp["data"][0]["x"].count(None) == 6


# ---------------- composition ----------------
def test_bullet_values_targets_bands():
    sp = S("bullet")
    v = next(t for t in sp["data"] if t["name"] == "sharpe")
    assert v["x"].tolist() == [1.4, 0.7, 0.4, 1.9, 1.1] and next(t for t in sp["data"] if t["name"] == "goal")["x"].tolist() == [1.2, 1.0, 0.8, 1.5, 1.0]
    assert [t["x"][0] for t in sp["data"][:3]] == [2.0, 1.2, 0.6]  # bands drawn widest first
    df = pl.DataFrame({"k": ["a", "a", "b"], "v": [1.0, 3.0, 5.0]})
    assert ch.spec("bullet", df, y="k", value="v")["data"][-1]["x"].tolist() == [2.0, 5.0]  # mean per category; default top = 5 * 1.15
    with pytest.raises(ValueError, match="ascending"):
        ch.spec("bullet", df, y="k", value="v", ranges=[3, 2, 1])


def test_nightingale_rose_area_scale_and_stack():
    df = pl.DataFrame({"h": ["a", "b", "a", "b"], "c": ["x", "x", "y", "y"], "v": [4.0, 9.0, 5.0, 7.0]})
    t = ch.spec("nightingale_rose", df, theta="h", r="v", color="c")["data"]
    assert np.allclose(t[0]["r"], [2, 3]) and np.allclose(t[0]["base"], 0)  # area scale: radius = sqrt(value)
    assert np.allclose(t[1]["base"], [2, 3]) and np.allclose(t[1]["r"], [1, np.sqrt(16) - 3])  # a: sqrt(9) - 2 = 1; b: sqrt(16) - 3 = 1
    assert np.allclose(np.asarray(t[1]["base"]) + np.asarray(t[1]["r"]), [3, 4])  # outer radius = sqrt(cumulative value): sqrt(9), sqrt(16)
    pb = ch.spec("polar_bar", df, theta="h", r="v")["data"][0]  # alias with scale=radius: summed per wedge (4+5, 9+7)
    assert np.allclose(pb["r"], [9, 16])
    with pytest.raises(ValueError, match="non-negative"):
        ch.spec("nightingale_rose", df.with_columns(pl.lit(-1.0).alias("v")), theta="h", r="v")


def test_semi_donut_arcs():
    sp = ch.spec("semi_donut", pl.DataFrame({"k": ["a", "b", "c"], "v": [50.0, 30, 20]}), label="k", value="v")
    w = [t["width"][0] for t in sp["data"]]
    assert np.allclose(w, [90, 54, 36]) and abs(sum(w) - 180) < 1e-9 and sp["layout"]["polar"]["sector"] == [0, 180]
    assert np.allclose([t["theta"][0] for t in sp["data"]], [45, 117, 162])  # arc centres: 90/2, 90 + 27, 144 + 18


def test_marimekko_widths_and_heights():
    sp = S("marimekko")
    w = np.asarray(sp["data"][0]["width"])
    assert abs(w.sum() - 100) < 1e-9 and np.allclose(w, 100 * np.array([220, 100, 27]) / 347)  # Futures 120+60+40, Spot 50+30+20, Options 15+10+2
    col = np.vstack([np.asarray(t["y"]) for t in sp["data"]])
    assert np.allclose(col.sum(0), 100)  # every column is a 100% stack
    left = np.asarray(sp["data"][0]["x"]) - w / 2
    assert np.allclose(left, [0, w[0], w[0] + w[1]])
    assert np.allclose(sorted(col[:, 0]), sorted([120 / 220 * 100, 60 / 220 * 100, 40 / 220 * 100]))  # Futures: 120/60/40 of 220
    cnt = ch.spec("mosaic", pl.DataFrame({"a": ["p", "p", "q"], "b": ["u", "v", "u"]}), x="a", y="b")["data"]  # alias, row counts: p has 2 rows, q 1
    assert np.allclose(cnt[0]["width"], [100 * 2 / 3, 100 / 3])


def test_waffle_cells():
    from qb.charts.comp import hamilton
    assert hamilton([10, 20, 70], 100).tolist() == [10, 20, 70]
    assert hamilton([0.335, 0.335, 0.33], 100).tolist() == [34, 33, 33]  # 33.5, 33.5, 33.0 -> floors 33,33,33 + the first tie-break
    assert hamilton([1, 1, 1], 100).tolist() == [34, 33, 33] and hamilton([3, 3, 3, 1], 10).sum() == 10
    sp = ch.spec("waffle", pl.DataFrame({"k": ["a", "b", "c"], "v": [50.0, 30, 20]}), label="k", value="v")
    assert [len(t["x"]) for t in sp["data"]] == [50, 30, 20]
    cells = {(int(x), float(b)) for t in sp["data"] for x, b in zip(t["x"], t["base"])}
    assert len(cells) == 100  # no two squares share a cell
    assert sum(len(t["x"]) for t in ch.spec("waffle", pl.DataFrame({"k": list("abc"), "v": [1.0, 1, 1]}), label="k", value="v", rows=4, cols=5)["data"]) == 20


def test_pyramid_layer_areas():
    from qb.charts.comp import pyramid_layers
    assert np.allclose(pyramid_layers([1, 3]), [(0, 0.5), (0.5, 1)])  # cumulative share 1/4 -> depth sqrt(1/4)
    sp = ch.spec("pyramid", pl.DataFrame({"s": list("abc"), "v": [1.0, 3, 4]}), stage="s", value="v")
    area = lambda x, y: abs(sum(x[i] * y[i + 1] - x[i + 1] * y[i] for i in range(len(x) - 1))) / 2  # shoelace
    a = [area(t["x"], t["y"]) for t in sp["data"][:3]]
    assert np.allclose(a, np.array([1, 3, 4]) / 8 * 0.5) and abs(sum(a) - 0.5) < 1e-12  # triangle area 0.5 split 1:3:4


def test_population_pyramid_two_levels():
    sp = S("population_pyramid")
    left, right = sp["data"]
    assert (np.asarray(left["x"]) <= 0).all() and np.allclose(-np.asarray(left["x"]), left["customdata"]) and np.allclose(right["x"], right["customdata"])
    assert left["y"] == ["00-09", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69"] and right["customdata"][0] == 25
    with pytest.raises(ValueError, match="exactly 2"):
        ch.spec("population_pyramid", pl.DataFrame({"y": ["a"] * 3, "x": [1.0, 2, 3], "c": ["p", "q", "r"]}), y="y", x="x", color="c")


# ---------------- relationship ----------------
def test_splom_ternary_parcoords_limits():
    df, kw = ch.CHARTS["splom"].sample()
    sp = ch.spec("splom", df, **kw)
    assert all(len(t["dimensions"]) == 4 for t in sp["data"]) and sum(len(t["dimensions"][0]["values"]) for t in sp["data"]) == df.height
    with pytest.raises(ValueError, match="2-8"):
        ch.spec("splom", df, cols=["a"])
    big = pl.DataFrame({"a": np.arange(10_000.0), "b": np.arange(10_000.0)[::-1]})
    s2 = ch.spec("splom", big, cols=["a", "b"])
    assert s2["sampled"] == [10_000, 3000] and ch.spec("parallel_coordinates", pl.concat([big] * 2), cols=["a", "b"])["sampled"] == [20_000, 5000]
    pc = ch.spec("parallel_coordinates", df, cols=["a", "b", "c"], color="e")["data"][0]
    assert [d["label"] for d in pc["dimensions"]] == ["a", "b", "c"] and np.allclose(pc["dimensions"][1]["values"], df["b"].to_numpy())
    t = ch.spec("ternary", pl.DataFrame({"a": [1.0, 2, 0], "b": [1.0, 6, 0], "c": [2.0, 2, 0]}), a="a", b="b", c="c")["data"][0]
    assert np.allclose(t["a"], [25, 20]) and np.allclose(t["b"], [25, 60]) and np.allclose(t["c"], [50, 20])  # (1,1,2)/4 and (2,6,2)/10 in %; the all-zero row is dropped
    assert np.allclose(np.asarray(t["a"]) + np.asarray(t["b"]) + np.asarray(t["c"]), 100)
    with pytest.raises(ValueError, match=">= 0"):
        ch.spec("ternary", pl.DataFrame({"a": [-1.0], "b": [1.0], "c": [1.0]}), a="a", b="b", c="c")


def test_andrews_curve_formula():
    from qb.charts.rel import andrews
    t = np.array([np.pi / 2, 0.0])
    f = andrews([[1, 2, 3, 4]], t)[0]  # 1/sqrt2 + 2 sin t + 3 cos t + 4 sin 2t
    assert np.allclose(f, [1 / np.sqrt(2) + 2 + 0 + 0, 1 / np.sqrt(2) + 0 + 3 + 0])
    assert np.allclose(andrews([[0, 0, 0, 0, 5]], np.array([np.pi / 4]))[0], 5 * np.cos(np.pi / 2))  # x5 pairs with cos 2t
    sp = ch.spec("andrews_curves", pl.DataFrame({"a": [1.0, 2, 3], "b": [3.0, 1, 2]}), cols=["a", "b"], normalize="none")["data"][0]
    y = np.asarray(sp["y"], float)[:121]
    assert np.allclose(y, 1 / np.sqrt(2) + 2 * 0 + 0 + (np.sin(np.linspace(-np.pi, np.pi, 121)) * 3))  # first row: x1 = 1, x2 = 3 -> 1/sqrt2 + 3 sin t


def test_hexbin_exact_counts():
    from qb.charts.rel import hex_bins
    # nx = 4 over x in [0, 4], y range 4 with ar = 1 -> isotropic coordinates equal the data; centres are (i, sqrt3 j) and (i + .5, sqrt3 (j + .5))
    x, y = np.array([0, 4, 0.1, 0.5, 0.55]), np.array([0, 4, 0.1, 0.9, 0.85])
    cx, cy, cnt, dx, dy = hex_bins(x, y, 4, 1.0)
    got = sorted(zip(np.round(cx, 6), np.round(cy, 6), cnt.tolist()))
    s3 = np.sqrt(3)
    assert got == sorted([(0.0, 0.0, 2), (0.5, round(s3 / 2, 6), 2), (4.0, round(2 * s3, 6), 1)]) and dx == 1 and dy == 1
    rng = np.random.default_rng(5)
    df = pl.DataFrame({"x": rng.normal(size=5000), "y": rng.normal(size=5000)})
    sp = ch.spec("hexbin", df, x="x", y="y", bins=20)
    assert sum(sp["data"][-1]["customdata"]) == 5000  # every row lands in exactly one hexagon
    assert sum(1 for t in sp["data"][:-1] for v in t["x"] if v is None or (isinstance(v, float) and np.isnan(v))) == len(sp["data"][-1]["customdata"])  # one polygon per cell
    for t in sp["data"][:-1]:
        assert t["fillcolor"].startswith("@accent/") and 12 <= int(t["fillcolor"].split("/")[1]) <= 89
    assert ch.spec("hexbin", df, x="x", y="y", log=True)["layout"]["yaxis"].get("type") != "log"


def test_surface_grid_and_scatter3d_cap():
    g = np.arange(6.0)
    xx, yy = np.meshgrid(g, g)
    df = pl.DataFrame({"x": xx.ravel(), "y": yy.ravel(), "z": (2 * xx + 10 * yy).ravel()})
    s = ch.spec("surface3d", df, x="x", y="y", z="z", bins=6)["data"][0]
    assert np.asarray(s["z"]).shape == (6, 6) and np.allclose(s["z"], 2 * xx + 10 * yy) and np.allclose(s["x"], (g + 0.5) * 5 / 6) and np.allclose(s["y"], (g + 0.5) * 5 / 6)  # z[row = y][col = x]; axes = bin centres (width 5/6)
    sparse = ch.spec("surface3d", pl.DataFrame({"x": [0.0, 10], "y": [0.0, 10], "z": [1.0, 2]}), x="x", y="y", z="z", bins=4)["data"][0]["z"]
    assert np.isnan(np.asarray(sparse)).sum() == 14 and np.nanmax(sparse) == 2  # only two occupied cells
    with pytest.raises(ValueError, match="agg must be"):
        ch.spec("surface3d", df, x="x", y="y", z="z", agg="median")
    big = pl.DataFrame({"x": np.arange(50_000.0), "y": np.arange(50_000.0), "z": np.arange(50_000.0)})
    assert ch.spec("scatter3d", big, x="x", y="y", z="z")["sampled"] == [50_000, 20_000]


# ---------------- sets / flow ----------------
def test_venn_areas():
    from qb.charts.sets import lens_area, solve_distance, venn_layout
    assert abs(lens_area(1, 1, 1) - (2 * np.pi / 3 - np.sqrt(3) / 2)) < 1e-12  # unit circles one radius apart: 1.2283696986
    assert lens_area(1, 1, 2) == 0 and abs(lens_area(2, 1, 0.5) - np.pi) < 1e-12  # disjoint / small circle inside the big one
    c, rad = venn_layout([100, 50], {(0, 1): 20})
    assert abs(rad[0] ** 2 / rad[1] ** 2 - 2) < 1e-12 and abs(np.pi * rad[0] ** 2 - 100 * 1) < 1e-9  # area ratio 2:1, area = size
    assert abs(lens_area(rad[0], rad[1], c[1, 0]) - 20) < 1e-8  # overlap area = intersection size
    assert abs(solve_distance(1, 1, np.pi) - 0) < 1e-9 and abs(solve_distance(1, 1, 0) - 2) < 1e-9
    c3, r3 = venn_layout([100, 100, 100], {(0, 1): 30, (0, 2): 30, (1, 2): 30})
    for i, j in ((0, 1), (0, 2), (1, 2)):
        assert abs(lens_area(r3[i], r3[j], np.hypot(*(c3[i] - c3[j]))) - 30) < 1e-6
    sp = S("venn")
    df, kw = ch.CHARTS["venn"].sample()
    m = df.select(kw["sets"]).to_numpy()
    assert sum(int(t.replace(",", "")) for t in sp["data"][-1]["text"]) == int(m.any(1).sum())  # exclusive region counts add up to the rows in at least one set
    with pytest.raises(ValueError, match="2 or 3"):
        ch.spec("venn", df, sets=list(df.columns))
    with pytest.raises(ValueError, match="boolean"):
        ch.spec("venn", pl.DataFrame({"a": [1, 2], "b": [True, False]}), sets=["a", "b"])


def test_upset_intersections():
    from qb.charts.sets import upset_counts
    M = np.array([[1, 0, 0]] * 3 + [[1, 1, 0]] * 2 + [[0, 1, 0]] * 2 + [[1, 1, 1]] + [[0, 0, 0]] * 4, bool)
    assert upset_counts(M) == {(0,): 3, (0, 1): 2, (1,): 2, (0, 1, 2): 1}  # exact intersections; the 4 empty rows are not counted
    df = pl.DataFrame({"A": M[:, 0], "B": M[:, 1], "C": M[:, 2]})
    sp = ch.spec("upset", df, sets=["A", "B", "C"])
    top = next(t for t in sp["data"] if t["type"] == "bar" and t.get("xaxis") == "x2")
    assert top["y"].tolist() == [3, 2, 2, 1] and next(t for t in sp["data"] if t.get("xaxis") == "x3")["x"].tolist() == [6, 5, 1]  # set sizes: A 3+2+1, B 2+2+1, C 1
    assert len(ch.spec("upset", df, sets=["A", "B", "C"], top=2)["data"][3]["y"]) == 2


def test_dendrogram_merge_order():
    from qb.charts.sets import linkage
    X = np.array([[0.0], [1], [5], [6.5]])  # points on a line: (0,1) at 1, (5,6.5) at 1.5, then the two pairs
    for m, h in (("single", 4), ("complete", 6.5), ("average", 5.25), ("ward", np.sqrt(2) * 5.25)):  # centres .5 and 5.75; ward = sqrt(2 * 2 * 2 / 4) * 5.25
        Z = linkage(X, m)
        assert Z[:, :2].tolist() == [[0, 1], [2, 3], [4, 5]] and np.allclose(Z[:, 2], [1, 1.5, h]) and Z[:, 3].tolist() == [2, 2, 4]
    sp = ch.spec("dendrogram", pl.DataFrame({"v": [0.0, 1, 5, 6.5], "n": list("abcd")}), cols=["v"], label="n", normalize="none", method="single")
    assert sp["layout"]["xaxis"]["ticktext"] == ["a", "b", "c", "d"] and sp["data"][1]["y"] == [1, 1.5, 4]
    with pytest.raises(ValueError, match="2-200"):
        ch.spec("dendrogram", pl.DataFrame({"v": np.arange(300.0)}), cols=["v"])


def test_alluvial_counts():
    df = pl.DataFrame({"a": ["x", "x", "y", "y", "y"], "b": ["p", "q", "p", "p", "q"], "w": [1.0, 2, 3, 4, 5]})
    t = ch.spec("alluvial", df, dims=["a", "b"])["data"][0]
    assert t["counts"].sum() == 5 and [d["label"] for d in t["dimensions"]] == ["a", "b"] and len(t["counts"]) == 4  # paths: xp xq yp yq
    t = ch.spec("parallel_categories", df, dims=["a", "b"], value="w")["data"][0]  # alias; values summed
    assert t["counts"].sum() == 15 and dict(zip(zip(t["dimensions"][0]["values"], t["dimensions"][1]["values"]), t["counts"].tolist()))[("y", "p")] == 7
    with pytest.raises(ValueError, match="2-6"):
        ch.spec("alluvial", df, dims=["a"])


def test_big_data_stays_small_and_fast():
    import time
    rng = np.random.default_rng(6)
    n = 1_000_000
    df = pl.DataFrame({"x": rng.normal(size=n), "y": rng.normal(size=n), "z": rng.normal(size=n), "g": rng.integers(0, 6, n), "t": np.datetime64("2020-01-01", "ms") + (np.arange(n) * 60_000).astype("timedelta64[ms]"),
                       "p": rng.uniform(0.1, 1, n), "q": rng.uniform(0.1, 1, n), "r": rng.uniform(0.1, 1, n), "h": rng.integers(0, 3, n)})
    t0 = time.time()
    for t, kw in (("strip", {"y": "x", "x": "g"}), ("beeswarm", {"y": "x", "x": "g"}), ("raincloud", {"y": "x", "x": "g"}), ("frequency_polygon", {"x": "x"}), ("hexbin", {"x": "x", "y": "y"}), ("splom", {"cols": ["x", "y", "z"]}),
                  ("ternary", {"a": "p", "b": "q", "c": "r"}), ("parallel_coordinates", {"cols": ["x", "y", "z"]}), ("andrews_curves", {"cols": ["x", "y", "z"], "color": "g"}), ("surface3d", {"x": "x", "y": "y", "z": "z"}),
                  ("scatter3d", {"x": "x", "y": "y", "z": "z"}), ("alluvial", {"dims": ["g", "h"]}), ("calendar_heatmap", {"x": "t", "y": "x"}), ("sparkline_grid", {"x": "t", "y": "x", "color": "g"}), ("streamgraph", {"x": "t", "y": "p", "color": "g", "top": 4})):
        sp = ch.spec(t, df.head(300_000) if t in ("streamgraph", "calendar_heatmap") else df, **kw)
        assert len(dump(sp)) < 3_500_000, t
    assert time.time() - t0 < 60


def test_mark_guards():
    df = pl.DataFrame({"t": np.arange(30_000), "c": np.cumsum(np.tile([1.0, -1.0], 15_000)) * 0 + np.tile([0.0, 5.0], 15_000)})
    with pytest.raises(ValueError, match="at most 20,000"):
        ch.spec("renko", df, x="t", close="c", brick=1)  # 30k alternating 5-point swings with 1-point bricks
    with pytest.raises(ValueError, match="at most 5000"):
        ch.spec("gantt", pl.DataFrame({"k": ["a"] * 6000, "s": np.zeros(6000, "datetime64[ms]"), "e": np.ones(6000, "datetime64[ms]")}), task="k", start="s", end="e")
