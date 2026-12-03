"""qb: user-facing research library (data, analysis, charts, backtest, optimize). Phase 2: qb.show result protocol."""
import os

__version__ = "0.1.0"
RUN_DIR = os.environ.get("QB_RUN_DIR")  # per-run folder set by the Qubit runner (result protocol, see qb/show.py)
from .show import clear, html, image, metrics, plot, progress, show, table, text  # noqa: E402,F401


def __getattr__(name):  # lazy: `import qb` stays fast (polars + data layer load on first use)
    if name in ("load", "pull", "update", "sql", "data"):
        import importlib
        data = importlib.import_module(".data", __name__)  # not `from . import data`: that re-enters __getattr__
        return data if name == "data" else globals().setdefault(name, getattr(data, name))
    raise AttributeError(f"module 'qb' has no attribute {name!r}")
