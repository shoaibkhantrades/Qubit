import os
from pathlib import Path

__version__ = "0.1.0"
ROOT = Path(__file__).resolve().parent.parent  # project root (qubit is installed editable)
WORKSPACE, FRONTEND, CONFIG = ROOT / "workspace", ROOT / "frontend", ROOT / "config"
VENDOR = ROOT / ".qubit" / "vendor"
RUNS = ROOT / ".qubit" / "runs"
DATA = Path(os.environ.get("QUBIT_DATA") or ROOT / "data")  # Parquet data root (gitignored; outside workspace/ and never touched by the file API)
