"""qubit CLI: start | doctor | update | version | assets | data (thin wrapper over qb.data) | sweep-bench."""
import argparse, importlib.metadata as md, json, shutil, socket, subprocess, sys, tempfile

from . import CONFIG, ROOT, VENDOR, WORKSPACE, __version__, assets

LOCK = CONFIG / "assets.lock.json"


def _cfg() -> dict:
    return json.loads((CONFIG / "assets.json").read_text("utf-8"))


def cmd_start(a) -> int:
    from .server import serve  # imported lazily so `doctor` works even if fastapi is missing
    serve(getattr(a, "port", 0), not getattr(a, "no_browser", False))
    return 0


def cmd_assets(_=None) -> int:
    try:
        assets.sync(_cfg(), LOCK, VENDOR)
    except (assets.AssetError, OSError) as e:
        print(f"ERROR: {e}")
        return 1
    return 0


def cmd_doctor(_=None) -> int:
    bad = 0

    def row(ok, name, detail, fix=""):
        nonlocal bad
        bad += ok is False
        print(f"[{'OK  ' if ok else 'WARN' if ok is None else 'FAIL'}] {name}: {detail}")
        if fix and not ok:
            print(f"       fix: {fix}")

    uv = shutil.which("uv")
    row(bool(uv), "uv", uv or "not found", "run install.sh (or install.ps1)")
    row(sys.version_info[:2] == (3, 12), "python", sys.version.split()[0], "run: uv sync (project pins Python 3.12)")
    for pkg in ("fastapi", "uvicorn", "websockets"):
        try:
            row(True, pkg, md.version(pkg))
        except md.PackageNotFoundError:
            row(False, pkg, "missing", "run: uv sync")
    for key, ok in assets.status(_cfg(), LOCK, VENDOR).items():
        row(ok, "asset " + key, "ready" if ok else "missing or not verified", "run: uv run qubit assets")
    try:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            row(True, "port", f"free port available ({s.getsockname()[1]})")
    except OSError as e:
        row(False, "port", str(e), "check firewall/security software")
    for d in (WORKSPACE, VENDOR.parent):
        try:
            d.mkdir(parents=True, exist_ok=True)
            tempfile.TemporaryFile(dir=d).close()
            row(True, "write", str(d))
        except OSError as e:
            row(False, "write", f"{d}: {e}", "move the project to a folder you can write to")
    row(True if shutil.which("git") else None, "git", shutil.which("git") or "not found (needed for `qubit update`)")
    print("\nAll good." if not bad else f"\n{bad} problem(s) found.")
    return 1 if bad else 0


def cmd_update(_=None) -> int:
    for c in (["git", "pull", "--ff-only"], ["uv", "sync"]):
        try:
            failed = subprocess.call(c, cwd=ROOT)
        except FileNotFoundError:
            failed = 1
        if failed:
            print(f"ERROR: '{' '.join(c)}' failed. Fix the error above and re-run.\n"
                  "On Windows, if a file is in use, run instead: uv run python -m qubit update")
            return 1
    return cmd_assets()


def _bar(done, total, label):
    sys.stdout.write(f"\r[{'#' * int(20 * done / total):<20}] {done}/{total} {label[:38]:<38}" + ("\n" if done >= total else ""))
    sys.stdout.flush()


def cmd_data(a) -> int:
    import polars as pl
    from qb import data
    from qb.data.binance import DataError
    pl.Config.set_tbl_rows(100), pl.Config.set_tbl_cols(20), pl.Config.set_tbl_width_chars(200)
    c, w = a.dcmd, getattr(a, "workers", 6)
    try:
        if c == "doctor":
            from qb.data import fetch
            rows = fetch.doctor()
            for ok, name, detail, fix in rows:
                print(f"[{'OK  ' if ok else 'WARN' if ok is None else 'FAIL'}] {name}: {detail}" + (f"\n       fix: {fix}" if fix and not ok else ""))
            return int(any(r[0] is False for r in rows))
        if c == "pull":
            data.pull(a.symbols, a.tf, a.market, a.kinds.split(","), a.from_, a.to, w, a.dry_run, None if a.dry_run else _bar)
        elif c == "update":
            data.update(a.symbols or None, w, a.dry_run, None if a.dry_run else _bar)
        elif c == "list":
            print(data.catalog())
        elif c == "verify":
            v = data.verify()
            print(v.filter(~pl.col("ok")) if (~v["ok"]).any() else "")
            print(f"{int(v['ok'].sum())}/{v.height} files OK")
            return int(not v["ok"].all())
        elif c == "symbols":
            print(data.symbols(a.market, a.quote or None, ranges=not a.fast, refresh=a.refresh))
        elif c == "rm":
            print(f"removed {sum(data.remove(s, a.market) for s in a.symbols)} dataset(s)")
    except (ValueError, DataError, OSError) as e:
        print(f"ERROR: {e}")
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted. Finished files are kept; re-run the same command to resume.")
        return 130
    return 0


def cmd_sweep_bench(a) -> int:
    """Engine speed on this machine: built-in SMA-cross kernel, synthetic (or stored, --symbol) bars, nothing is stored."""
    import os
    if "numba" not in sys.modules:  # numba reads these once at import; changing them afterwards (tests, notebooks) raises
        os.environ.setdefault("NUMBA_NUM_THREADS", str(max(1, (os.cpu_count() or 2) - 1)))
        os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".qubit" / "numba"))
    import numpy as np
    import qb
    from qb.verify import _SMA, synthetic
    try:
        df = qb.load(a.symbol, a.tf) if a.symbol else synthetic(a.bars)
        k = max(1, a.variants // 100)
        qb.sweep(_SMA, df, {"fast": np.arange(2, 102), "slow": np.arange(20, 20 + k)}, bench=True)
    except (ValueError, TypeError, OSError) as e:
        print(f"ERROR: {e}")
        return 1
    return 0


def cmd_version(_=None) -> int:
    print(f"qubit {__version__}")
    return 0


def main(argv=None) -> None:
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="qubit", description="Qubit: local quant research environment")
    sub = ap.add_subparsers(dest="cmd")
    st = sub.add_parser("start", help="start the server and open the browser")
    st.add_argument("--port", type=int, default=0, help="preferred port (default: 8765, else any free port)")
    st.add_argument("--no-browser", action="store_true")
    for n, h in (("doctor", "check the installation"), ("update", "git pull + uv sync + assets"),
                 ("assets", "download/verify frontend libraries"), ("version", "print version")):
        sub.add_parser(n, help=h)
    sb = sub.add_parser("sweep-bench", help="variants/s of the sweep engine on this machine (nothing is stored)")
    sb.add_argument("--variants", type=int, default=20_000)
    sb.add_argument("--bars", type=int, default=17_520, help="synthetic bars (default 2 years of 1h)")
    sb.add_argument("--symbol", default=None, help="use stored klines instead of synthetic bars")
    sb.add_argument("--tf", default="1h")
    ds = sub.add_parser("data", help="crypto data layer (Binance Vision -> Parquet)").add_subparsers(dest="dcmd", required=True)
    ds.add_parser("doctor", help="test connectivity to data.binance.vision")
    for n, h in (("pull", "download + store"), ("update", "fetch new months/days of stored data"), ("rm", "delete stored data")):
        q = ds.add_parser(n, help=h)
        q.add_argument("symbols", nargs="+" if n != "update" else "*", metavar="SYM")
        q.add_argument("--market", choices=["spot", "um", "cm"], default="spot" if n != "update" else None)
        if n != "rm":
            q.add_argument("--dry-run", action="store_true", help="list file count and MB only")
            q.add_argument("--workers", type=int, default=6)
        if n == "pull":
            q.add_argument("--tf", default="1m", help="base interval (only 1m is downloaded)")
            q.add_argument("--kinds", default="klines", help="comma list: klines,funding,metrics")
            q.add_argument("--from", dest="from_", default=None, help="first month, e.g. 2020-01")
            q.add_argument("--to", default=None, help="last month or 'now'")
    ds.add_parser("list", help="stored datasets")
    ds.add_parser("verify", help="checksum + schema check of stored files")
    q = ds.add_parser("symbols", help="symbols on data.binance.vision (incl. delisted)")
    q.add_argument("--market", choices=["spot", "um", "cm"], default="spot")
    q.add_argument("--quote", default="USDT", help="quote asset filter ('' = all)")
    q.add_argument("--fast", action="store_true", help="skip per-symbol ranges (listed becomes null)")
    q.add_argument("--refresh", action="store_true")
    a = ap.parse_args(argv)
    sys.exit({"start": cmd_start, "doctor": cmd_doctor, "update": cmd_update, "assets": cmd_assets, "data": cmd_data,
              "version": cmd_version, "sweep-bench": cmd_sweep_bench}[a.cmd or "start"](a))
