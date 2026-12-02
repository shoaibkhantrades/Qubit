"""qb: user-facing research library (data, analysis, charts, backtest, optimize). Phase 1: placeholder."""
import os

__version__ = "0.1.0"
RUN_DIR = os.environ.get("QB_RUN_DIR")  # per-run folder set by the Qubit runner (used from Phase 2)
