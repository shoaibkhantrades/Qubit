"""qb: user-facing research library (data, analysis, charts, backtest, optimize). Phase 2: qb.show result protocol."""
import os

__version__ = "0.1.0"
RUN_DIR = os.environ.get("QB_RUN_DIR")  # per-run folder set by the Qubit runner (result protocol, see qb/show.py)
from .show import clear, html, image, metrics, plot, progress, show, table, text  # noqa: E402,F401
