"""Result base class + view registry. A Result holds data (`.data`) and a set of *views*: functions registered with
`@view(name, tab=..., needs=...)` that turn a result into a chart / table / metric card. `qb.show(result)` shows every view
whose `needs` are met and lists the others in one small "Not shown" card. Register your own at runtime with `@qb.view`."""
from dataclasses import dataclass, field

TABS = ("Overview", "Calendar", "Risk", "Time", "Trades", "Benchmark")  # canonical Output tab order; other tab names go last
VIEWS: dict = {}  # (rtype, name) -> View


@dataclass
class View:
    name: str
    fn: object
    rtype: str = "perf"
    tab: str = "Overview"
    needs: dict = field(default_factory=dict)  # {fact: minimum} (numbers: have >= min) or {fact: True} (flag); facts come from Result.facts()
    title: str = ""
    opts: dict = field(default_factory=dict)  # card opts (height, span, link, ...) merged under the ones the view returns
    order: int = 0

    def unmet(self, facts: dict) -> str | None:
        """None when applicable, else a human reason such as 'needs >= 2 years, have 1'."""
        for k, need in self.needs.items():
            have = facts.get(k, 0)
            if need is True and not have:
                return f"needs {k.replace('_', ' ')}"
            if need is not True and not (have >= need):
                return f"needs >= {need:g} {k.replace('_', ' ')}, have {have:g}"
        return None


def view(name, tab="Overview", needs=None, result="perf", title=None, **opts):
    """Decorator: register `fn(res) -> obj | (obj, opts)` as view `name` of result type `result`. `obj` is anything qb.show takes
    (Plotly dict, DataFrame, metrics dict, text). `needs` e.g. {"years": 2, "benchmark": True}; `opts` e.g. height=320, span=2."""
    def deco(fn):
        VIEWS[(result, name)] = View(name, fn, result, tab, dict(needs or {}), title or name.replace("_", " ").capitalize(), opts, len(VIEWS))
        return fn
    return deco


class Result:
    """Base: subclasses set `rtype`, implement `facts()` and `data`, optionally `parts()` (sub-results shown after this one)."""
    rtype = "result"

    def facts(self) -> dict:
        return {}

    @property
    def data(self) -> dict:
        return {}

    def parts(self) -> list:
        return [self]

    def views(self) -> list[dict]:
        """Every registered view of this result: [{name, tab, title, shown, reason}] in display order."""
        out = []
        for r in self.parts():
            f = r.facts()
            vs = sorted((v for (t, _), v in VIEWS.items() if t == r.rtype),
                        key=lambda v: (TABS.index(v.tab) if v.tab in TABS else len(TABS), v.order))
            out += [{"name": v.name, "tab": v.tab, "title": v.title, "shown": (why := v.unmet(f)) is None, "reason": why or "", "_r": r, "_v": v} for v in vs]
        return out

    def show(self, only=None, exclude=None, prefix="", label=None, tab=None):
        """Show the applicable views in the Output panel. only/exclude = view names (see `.views()`); prefix namespaces card ids
        (show two results in one script), label is prepended to card titles, tab (optional) puts every card in that tab. Returns the list of shown view names."""
        import qb
        vs = self.views()
        unknown = {*(only or []), *(exclude or [])} - {v["name"] for v in vs}
        if unknown:
            raise ValueError(f"unknown view(s) {sorted(unknown)}; available: {[v['name'] for v in vs]}")
        vs = [v for v in vs if (not only or v["name"] in only) and v["name"] not in (exclude or ())]
        shown = []
        for v in vs:
            if not v["shown"]:
                continue
            vw, res = v["_v"], v["_r"]
            obj = vw.fn(res)
            obj, o = obj if isinstance(obj, tuple) else (obj, {})
            qb.show(obj, title=f"{label} | {vw.title}" if label else vw.title, tab=tab or vw.tab, id=f"{prefix}{vw.rtype}.{vw.name}", **{**vw.opts, **o})
            shown.append(vw.name)
        skipped = []
        for tab in dict.fromkeys(v["tab"] for v in vs if not v["shown"]):  # a tab with no applicable view collapses to one line
            t = [v for v in vs if v["tab"] == tab]
            skipped += [f"not shown: {', '.join(v['name'] for v in t)} ({t[0]['reason']})"] if not any(v["shown"] for v in t) and len(t) > 1 else [f"not shown: {v['name']} ({v['reason']})" for v in t if not v["shown"]]
        if skipped:
            qb.text("\n".join(skipped), title="Not shown", tab=tab or "Overview", id=f"{prefix}{self.rtype}.omitted")
        return shown

    def __qb_show__(self, title=None, tab=None, id=None, **opts):  # hook called by qb.show(result, title=label, id=prefix, only=, exclude=)
        return self.show(prefix=f"{id}:" if id else "", label=title, **opts)
