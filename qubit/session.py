"""Session mode (Phase 7b): ONE long-lived Python process, cells run in a shared namespace (Jupyter-like, `# %%` cells).
Child  (`python -m qubit.session`): commands = JSON lines on stdin; protocol = JSON lines on a PRIVATE dup of the original
stdout pipe; sys.stdout/sys.stderr are framed into `output` messages; fd 1/2 (C code, subprocesses) go raw to the stderr pipe.
Server (`Session`): owns the child + one run folder (QB_RUN_DIR fixed for the session; qb.show items stream like a run)."""
import asyncio, codecs, json, os, signal, subprocess, sys, time
from pathlib import Path

WIN = os.name == "nt"
GB = 1 << 30


# ---------------- child side ----------------
def _child() -> None:
    import builtins, io, linecache, queue, threading, traceback, _thread

    if os.environ.get("QB_SESSION_DEBUG"):  # startup hang diagnosis: dump every thread's stack to the raw stderr pipe after 8 s
        import faulthandler

        faulthandler.dump_traceback_later(8, file=sys.__stderr__)
    proto = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)  # anything writing to fd 1 directly can never corrupt the protocol
    if WIN:  # child processes inherit the Win32 std handle, not the CRT fd: point it at the raw pipe as well
        import ctypes, msvcrt

        ctypes.windll.kernel32.SetStdHandle(-11, msvcrt.get_osfhandle(1))
    # Commands arrive on a PRIVATE (non-inheritable) dup of stdin; fd 0 itself becomes NUL. Windows: a pending blocking read on a pipe
    # blocks anything that touches that pipe object, so a cell's subprocess inheriting it (python -c, git, ...) hung at startup.
    cmd_in = os.fdopen(os.dup(0), "rb")
    nul = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nul, 0)
    os.close(nul)
    if WIN:
        import ctypes, msvcrt

        ctypes.windll.kernel32.SetStdHandle(-10, msvcrt.get_osfhandle(0))
    lock = threading.Lock()

    def emit(m: dict) -> None:
        b = (json.dumps(m, ensure_ascii=False, default=str) + "\n").encode("utf-8")
        with lock:
            proto.write(b)

    class Out(io.TextIOBase):
        def __init__(self, name):
            self.name, self.buf, self.lk = name, "", threading.Lock()

        encoding, errors = "utf-8", "replace"

        def writable(self):
            return True

        def isatty(self):
            return False

        def fileno(self):
            return 2  # raw pipe (faulthandler & co.)

        def write(self, s):
            with self.lk:
                self.buf += str(s)
                full = "\n" in s or "\r" in s or len(self.buf) > 8192
            if full:
                self.flush()
            return len(s)

        def flush(self):
            with self.lk:
                b, self.buf = self.buf, ""
            if b:
                emit({"type": "output", "stream": self.name, "data": b})

    sys.stdout, sys.stderr = Out("stdout"), Out("stderr")
    busy = {"on": False}

    def on_int(*_):  # interrupt only while a cell executes; ignored when idle
        if busy["on"]:
            raise KeyboardInterrupt

    signal.signal(signal.SIGINT, on_int)
    cmds = queue.Queue()

    def reader():  # stdin: commands; `interrupt` is handled here (Windows path; POSIX gets a real SIGINT)
        for line in cmd_in:
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if m.get("type") == "interrupt":
                if busy["on"]:
                    _thread.interrupt_main(signal.SIGINT)
            else:
                cmds.put(m)
        cmds.put(None)  # server gone: exit

    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())  # workspace (cwd) importable like in a run
    import qb

    ns, warned, me = {"__name__": "__main__", "__builtins__": builtins, "qb": qb}, set(), os.path.abspath(__file__)

    def strip(tb):  # drop this module's frames from tracebacks
        while tb is not None and os.path.abspath(tb.tb_frame.f_code.co_filename) == me:
            tb = tb.tb_next
        return tb

    def cell(m: dict) -> None:
        cid, fn, line0 = str(m.get("id", "")), str(m.get("filename") or "<cell>"), max(0, int(m.get("line0") or 0))
        src = "\n" * line0 + str(m.get("code", ""))  # padding = traceback line numbers are the file's line numbers
        linecache.cache[fn] = (len(src), None, src.splitlines(True), fn)  # unsaved buffer text shows in tracebacks
        if m.get("file"):
            ns["__file__"] = m["file"]
            d = os.path.dirname(m["file"])
            if d and d not in sys.path:
                sys.path.insert(1, d)
        emit({"type": "cell", "id": cid, "state": "running"})
        t0, ok = time.perf_counter(), True
        try:
            code = compile(src, fn, "exec")
            busy["on"] = True
            try:
                exec(code, ns)
            finally:
                busy["on"] = False
        except BaseException as e:  # noqa: BLE001 (SystemExit/KeyboardInterrupt end the CELL, never the session)
            ok = False
            traceback.print_exception(type(e), e, strip(e.__traceback__), file=sys.stderr)
        secs = round(time.perf_counter() - t0, 3)
        n = 0
        try:
            n = show_vars(ns, warned)
        except Exception as e:  # noqa: BLE001
            print(f"[session] variables table failed: {e}", file=sys.stderr)
        sys.stdout.flush(), sys.stderr.flush()
        emit({"type": "cell", "id": cid, "state": "ok" if ok else "error", "seconds": secs, "vars": n})

    emit({"type": "ready", "pid": os.getpid()})
    # Windows: a thread blocked in a read on stdin must not exist while the main thread is still importing/initialising
    # (it blocked the child forever), so the reader starts only after `ready`; commands wait in the pipe until then.
    threading.Thread(target=reader, daemon=True).start()
    for m in iter(cmds.get, None):
        try:
            if m.get("type") == "exec":
                cell(m)
            elif m.get("type") == "clear":
                qb.clear()
        except KeyboardInterrupt:  # late interrupt between cells
            pass
    sys.stdout.flush(), sys.stderr.flush()


SKIP = ("module", "function", "builtin_function_or_method", "type", "method", "CPUDispatcher", "ABCMeta")


def describe(name: str, v) -> dict:
    """One Variables row: type, shape/len, size in MB (numpy nbytes, polars estimated_size, else shallow sizeof), repr <= 80."""
    t, shape, size = type(v), None, None
    tn = t.__name__
    if hasattr(v, "estimated_size") and hasattr(v, "shape"):  # polars DataFrame / Series
        shape, size = str(tuple(v.shape)), v.estimated_size()
        r = "columns: " + ", ".join(map(str, v.columns)) if hasattr(v, "columns") else f"{v.name}: {v.dtype}"
    elif hasattr(v, "nbytes") and hasattr(v, "shape") and hasattr(v, "dtype"):  # numpy (and friends)
        shape, size = str(tuple(v.shape)), int(v.nbytes)
        r = f"{v.dtype} " + " ".join(repr(v).split())
    else:
        try:
            shape = f"len {len(v)}"
        except Exception:  # noqa: BLE001
            pass
        size = sys.getsizeof(v, 0)
        try:
            import reprlib

            r = reprlib.Repr(maxstring=80, maxother=80, maxlist=8, maxdict=6, maxtuple=8, maxset=6).repr(v)
        except Exception as e:  # noqa: BLE001
            r = f"<repr failed: {type(e).__name__}>"
    r = " ".join(str(r).split())
    return {"name": name, "type": tn, "shape": shape, "size_mb": round(size / 1e6, 3) if size is not None else None,
            "value": r[:77] + "..." if len(r) > 80 else r, "_bytes": size or 0}


def scan(ns: dict) -> list:
    return [describe(k, v) for k, v in list(ns.items())
            if not k.startswith("_") and type(v).__name__ not in SKIP and not callable(getattr(v, "py_func", None))]


def show_vars(ns: dict, warned: set) -> int:
    import qb

    rows = scan(ns)
    for r in rows:
        key = (r["name"], id(ns.get(r["name"])))
        if r["_bytes"] > GB and key not in warned:
            warned.add(key)
            print(f"Warning: `{r['name']}` holds {r['_bytes'] / GB:.1f} GB in the session (del {r['name']} or Restart session to free it)", file=sys.stderr)
        del r["_bytes"]
    if rows:
        qb.show(rows, title="Variables", tab="Variables", id="__vars", kind="table")
    return len(rows)


# ---------------- server side ----------------
class Session:
    """The session child of one server. `clients` = async send callables (every connected tab sees the session)."""

    def __init__(self, workspace: Path, runs, python: str = sys.executable):
        self.workspace, self.runs, self.python = Path(workspace), runs, python
        self.p = self.run_id = self.cell = None
        self.vars, self.clients, self.stopping, self.done = 0, set(), False, None

    @property
    def alive(self) -> bool:
        return self.p is not None and self.p.poll() is None

    @property
    def busy(self) -> bool:
        return self.alive and self.cell is not None

    def status(self, **extra) -> dict:
        return {"type": "session", "state": "busy" if self.busy else "idle" if self.alive else "off",
                "run": self.run_id, "vars": self.vars, "cell": self.cell, **extra}

    async def send(self, m: dict) -> None:
        for c in list(self.clients):
            await c(m)

    async def start(self) -> None:
        from .results import atomic_json, follow
        from .runner import SPAWN, child_env

        rid, d = self.runs.new("session")
        atomic_json(d / "meta.json", {**(self.runs.meta(rid) or {}), "session": True})
        self.p = subprocess.Popen([self.python, "-u", "-m", "qubit.session"], cwd=self.workspace, env=child_env(d),
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **SPAWN)
        self.run_id, self.cell, self.vars, self.stopping, t0 = rid, None, 0, False, time.monotonic()
        self.runs.live.add(rid)
        self.done, self.ready, p, loop = asyncio.Event(), asyncio.Event(), self.p, asyncio.get_running_loop()
        await self.send(self.status())

        async def tagged(m):  # result/clear of the session run carry its id (the viewer may show another run)
            await self.send({**m, "run": rid})

        async def raw():  # fd-level output (subprocesses, C extensions, fatal errors)
            dec = codecs.getincrementaldecoder("utf-8")("replace")
            while chunk := await loop.run_in_executor(None, p.stderr.read1, 65536):
                await self.send({"type": "output", "stream": "stdout", "data": dec.decode(chunk), "session": True})

        async def proto():
            while line := await loop.run_in_executor(None, p.stdout.readline):
                try:
                    m = json.loads(line)
                except ValueError:
                    continue
                if m.get("type") == "ready":
                    self.ready.set()
                elif m.get("type") == "output":
                    await self.send({**m, "session": True})
                elif m.get("type") == "cell":
                    if m["state"] != "running":
                        self.cell, self.vars = None, m.get("vars", self.vars)
                    await self.send(m)
                    await self.send(self.status())

        async def life():
            tail = asyncio.create_task(follow(d, tagged, self.done))
            await asyncio.gather(raw(), proto(), return_exceptions=True)
            code = await loop.run_in_executor(None, p.wait)
            self.done.set()
            await tail
            self.runs.live.discard(rid)
            self.runs.finish(rid, round(time.monotonic() - t0, 2), code, self.stopping)
            if self.cell is not None:
                await self.send({"type": "cell", "id": self.cell, "state": "error", "seconds": None})
            if self.p is p:
                self.p, self.cell = None, None
            msg = "Session stopped" if self.stopping else f"Session process ended (exit {code}); variables are gone, the next cell starts a new session"
            await self.send({"type": "session", "state": "off", "run": rid, "vars": 0, "cell": None, "code": code, "message": msg})

        self.life = asyncio.create_task(life())

    def _write(self, m: dict) -> None:
        self.p.stdin.write((json.dumps(m, ensure_ascii=False) + "\n").encode("utf-8"))
        self.p.stdin.flush()

    async def run_cell(self, cid: str, code: str, filename: str, line0: int, file: str = "") -> None:
        if self.busy:
            raise RuntimeError("A cell is still running in the session")
        if not self.alive:
            await self.start()
        self.cell = cid  # reserved while the child boots (a second cell is refused meanwhile)
        # Windows: a command that is already in the stdin pipe while the child is still starting hangs it (no `ready`, ever),
        # so nothing is written before the child said `ready`; a child that dies during start ends the wait (`done`).
        waits = [asyncio.ensure_future(e.wait()) for e in (self.ready, self.done)]
        await asyncio.wait(waits, timeout=60, return_when=asyncio.FIRST_COMPLETED)
        for w in waits:
            w.cancel()
        if not self.ready.is_set():
            self.cell = None
            raise RuntimeError("The session process did not start; restart the session")
        try:
            await asyncio.get_running_loop().run_in_executor(None, self._write, {"type": "exec", "id": cid, "code": code, "filename": filename, "line0": line0, "file": file})
        except OSError:
            self.cell = None
            raise RuntimeError("The session process is not responding; restart the session") from None
        await self.send(self.status())

    def interrupt(self) -> bool:
        """KeyboardInterrupt in the running cell. POSIX: SIGINT to the child. Windows: the child has no console
        (CREATE_NO_WINDOW), so CTRL_BREAK cannot reach it; the child's stdin thread calls _thread.interrupt_main()."""
        if not self.busy:
            return False
        try:
            os.kill(self.p.pid, signal.SIGINT) if not WIN else self._write({"type": "interrupt"})
        except OSError:
            return False
        return True

    def clear(self) -> None:
        if self.alive and not self.busy:
            self._write({"type": "clear"})

    async def stop(self) -> None:
        if self.alive:
            from .runner import kill_tree

            self.stopping = True
            kill_tree(self.p)
            await asyncio.gather(self.life, return_exceptions=True)

    async def restart(self) -> None:
        await self.stop()
        await self.start()

    def kill(self) -> None:  # sync, for shutdown / atexit
        if self.alive:
            from .runner import kill_tree

            self.stopping = True
            kill_tree(self.p)


if __name__ == "__main__":
    _child()
