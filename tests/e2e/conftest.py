"""Browser E2E fixtures: real `qubit start` subprocess, headless chromium (Playwright), console/network guard, screenshots.
Opt-in: `uv run pytest -m e2e` (needs `uv sync --group e2e` + `uv run playwright install chromium` + `uv run python -m qubit assets`).
QUBIT_E2E_REQUIRED=1 (CI) turns a missing prerequisite into a failure instead of a skip."""
import json, os, re, signal, socket, subprocess, sys, threading, urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
SHOTS = Path(__file__).parent / "shots"
REQUIRED = os.environ.get("QUBIT_E2E_REQUIRED") == "1"


def need(reason):
    (pytest.fail if REQUIRED else pytest.skip)(reason)


def pytest_collection_modifyitems(config, items):
    # Playwright's sync API keeps an asyncio loop running in the main thread while the session browser is open, and any later
    # `asyncio.run()` test would fail with "cannot be called from a running event loop". So e2e tests always run LAST.
    items.sort(key=lambda it: bool(it.get_closest_marker("e2e")))  # stable: everything else keeps its order
    expr = config.getoption("-m") or ""
    if "e2e" in expr and "not e2e" not in expr:
        return
    skip = pytest.mark.skip(reason="e2e is opt-in: run `uv run pytest -m e2e` (after `uv sync --group e2e` and `uv run playwright install chromium`)")
    for it in items:
        if it.get_closest_marker("e2e"):
            it.add_marker(skip)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    out = yield
    setattr(item, "rep_" + call.when, out.get_result())


def _kill_tree(p):
    if p.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
    else:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(p.pid, sig)
                p.wait(5)
                break
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass


@pytest.fixture(scope="session")
def server():
    if not (ROOT / ".qubit/vendor/monaco-editor/min/vs/loader.js").exists():
        need("frontend libraries missing: run `uv run python -m qubit assets`")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "QB_NOJIT": "1"}  # NOJIT: sweep/kernels run as plain Python, no numba compile time
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    p = subprocess.Popen([sys.executable, "-m", "qubit", "start", "--no-browser", "--port", str(port)], cwd=ROOT, env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", **kw)
    log, found, url = [], threading.Event(), []

    def pump():  # keeps draining the pipe for the whole session (a full pipe would block the server)
        for line in p.stdout:
            log.append(line)
            m = re.search(r"http://\S+/\?t=\S+", line)
            if m and not url:
                url.append(m.group(0))
                found.set()

    threading.Thread(target=pump, daemon=True).start()
    try:
        if not found.wait(90):
            pytest.fail("qubit start did not print its URL within 90 s. Output:\n" + "".join(log[-25:]))
        base, token = url[0].split("/?t=")
        yield SimpleNamespace(base=base, token=token, url=url[0], log=log)
    finally:
        _kill_tree(p)


def api(server, method, path, body=None):
    req = urllib.request.Request(server.base + path, json.dumps(body).encode() if body is not None else None,
                                 {"X-Qubit-Token": server.token, "Content-Type": "application/json"}, method=method)
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=20) as r:
        return json.load(r)


@pytest.fixture(scope="session")
def browser():
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        need("playwright not installed: run `uv sync --group e2e`")
    with sync_playwright() as pw:
        try:
            b = pw.chromium.launch()
        except Exception as e:
            need("chromium not installed: run `uv run playwright install chromium` (" + str(e).splitlines()[0] + ")")
        yield b
        b.close()


@pytest.fixture
def ui(browser, server, request):
    """Page on the live server. Collects console errors, page errors, failed/external requests (all pages incl. pop-outs); a
    non-empty list fails the test at teardown. `ui.shot(name)` = full page + Output panel PNG in tests/e2e/shots/."""
    ctx = browser.new_context(viewport={"width": 1440, "height": 900}, reduced_motion="reduce")
    ctx.set_default_timeout(20_000)
    bad, local = [], (server.base, "data:", "blob:", "about:", "ws://127.0.0.1")
    ctx.on("console", lambda m: m.type == "error" and bad.append(f"console.error: {m.text}"))
    ctx.on("weberror", lambda w: bad.append(f"uncaught page error: {w.error}\n{(w.error.stack or '')[:700]}"))
    ctx.on("requestfailed", lambda r: "ERR_ABORTED" in (r.failure or "") or bad.append(f"request failed: {r.url} ({r.failure})"))
    ctx.on("request", lambda r: r.url.startswith(local) or bad.append(f"EXTERNAL request (no-external-network rule): {r.url}"))
    ctx.on("response", lambda r: r.status < 400 or r.url.endswith("/favicon.ico") or bad.append(f"HTTP {r.status}: {r.url}"))
    page = ctx.new_page()
    name = re.sub(r"\W+", "_", request.node.name)
    n = [0]

    def shot(label):
        n[0] += 1
        SHOTS.mkdir(exist_ok=True)
        page.screenshot(path=str(SHOTS / f"{name}-{n[0]}-{label}.png"), full_page=True)
        page.locator("#results").screenshot(path=str(SHOTS / f"{name}-{n[0]}-{label}-output.png"))

    def put(path, code):  # write a script into workspace/ and refresh the explorer
        api(server, "PUT", "/api/file", {"path": path, "content": code})
        put.made.append(path)
        page.click("#refresh")

    put.made = []

    def open_file(path):  # click through the explorer tree like a user
        parts = path.split("/")
        for i, part in enumerate(parts):
            row = page.locator("#tree .row").filter(has_text=re.compile(rf"^\s*{re.escape(part)}\s*$")).first
            row.wait_for()
            if i == len(parts) - 1 or row.get_attribute("aria-expanded") != "true":
                row.click()
        page.locator("#tabs .tab.on").filter(has_text=parts[-1]).wait_for()  # the file is open and active

    def run():
        page.click("#run")

    def finished(timeout=60_000):
        page.wait_for_function("document.querySelector('#runinfo').dataset.s === 'ok'", timeout=timeout)

    page.goto(server.url)
    page.wait_for_function("window.monaco && monaco.editor && document.querySelector('#tree .row')")
    u = SimpleNamespace(page=page, ctx=ctx, bad=bad, shot=shot, put=put, open=open_file, run=run, finished=finished,
                        cards=page.locator("#results-body .card"), server=server)
    try:
        yield u
    finally:
        failed = getattr(request.node, "rep_call", None) and request.node.rep_call.failed
        if failed:
            try:
                shot("FAILED")
            except Exception:
                pass
        for path in put.made:
            try:
                api(server, "DELETE", "/api/file?path=" + path)
            except Exception:
                pass
        ctx.close()
    if bad and not failed:
        pytest.fail("browser reported problems:\n  " + "\n  ".join(bad))
