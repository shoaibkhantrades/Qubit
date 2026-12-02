"""qubit CLI: start | doctor | update | version | assets."""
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
    a = ap.parse_args(argv)
    sys.exit({"start": cmd_start, "doctor": cmd_doctor, "update": cmd_update, "assets": cmd_assets,
              "version": cmd_version}[a.cmd or "start"](a))
