"""qb: user-facing research library (data, analysis, charts, backtest, optimize). Phase 2: qb.show result protocol."""
import os

__version__ = "0.1.0"
RUN_DIR = os.environ.get("QB_RUN_DIR")  # per-run folder set by the Qubit runner (result protocol, see qb/show.py)
from .show import clear, echarts, html, image, metrics, plot, progress, show, table, text  # noqa: E402,F401


_RESEARCH = {"perf": ("perf", None), "backtest": ("backtest", None), "charts": ("charts", None), "chart": ("charts", "draw"), "trades": ("trades", None), "ta": ("ta", None), "stats": ("stats", None), "study": ("study", None), "across": ("study", "across"),
             "view": ("result", "view"), "verify": ("verify", None), "sweep": ("sweep", None), "sweeps": ("sweep", "sweeps"), "sweep_load": ("sweep", "sweep_load"),
             "kernel": ("jit", "njit"), "nb": ("nb", None), "engine": ("engine", None),
             "Result": ("result", "Result"), "Perf": ("perf", "Perf"), "Backtest": ("backtest", "Backtest")}


def __getattr__(name):  # lazy: `import qb` stays fast (polars + data layer load on first use)
    if name in ("load", "pull", "update", "sql", "data"):
        import importlib
        data = importlib.import_module(".data", __name__)  # not `from . import data`: that re-enters __getattr__
        return data if name == "data" else globals().setdefault(name, getattr(data, name))
    if name in _RESEARCH:  # Phase 4a/4b research library; qb.perf / qb.backtest are callable modules (see the end of perf.py / backtest.py)
        import importlib
        mod, attr = _RESEARCH[name]
        m = importlib.import_module(f".{mod}", __name__)
        return globals().setdefault(name, getattr(m, attr) if attr else m)
    raise AttributeError(f"module 'qb' has no attribute {name!r}")
