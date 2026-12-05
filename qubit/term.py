"""Terminal bridge (Phase 7b): one real interactive shell per browser tab over a pseudo-terminal.
POSIX: stdlib pty (setsid + controlling tty), read via the event loop. Windows: ConPTY through pywinpty, read in a thread."""
import asyncio, codecs, os, shutil, signal, subprocess, sys
from pathlib import Path

from . import ROOT

WIN = os.name == "nt"


def shell_cmd() -> list:
    """Windows: Git Bash (login, interactive), else PowerShell. POSIX: $SHELL -i. QUBIT_SHELL overrides both (a path)."""
    if os.environ.get("QUBIT_SHELL"):
        exe = os.environ["QUBIT_SHELL"]
        return [exe, "--login", "-i"] if WIN and Path(exe).stem.lower() == "bash" else [exe] + ([] if WIN else ["-i"])
    if WIN:
        git = shutil.which("git")  # ...\Git\cmd\git.exe -> ...\Git\bin\bash.exe; never plain `bash` (that can be WSL's System32 stub)
        cands = [Path(os.environ.get(v, "")) / "Git" / "bin" / "bash.exe" for v in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)")]
        cands += [Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Git" / "bin" / "bash.exe"]
        cands += [Path(git).resolve().parent.parent / "bin" / "bash.exe"] if git else []
        for c in cands:
            if c.is_file() and c.is_absolute():
                return [str(c), "--login", "-i"]
        return [shutil.which("powershell.exe") or "powershell.exe", "-NoLogo"]
    return [os.environ.get("SHELL") or shutil.which("bash") or "/bin/sh", "-i"]


def shell_env() -> dict:
    """The user's own environment, with the project venv first on PATH (python, qubit, ruff) and no run-only variables."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("QB_")}
    venv = Path(sys.prefix) if sys.prefix != sys.base_prefix else ROOT / ".venv"
    env["PATH"] = os.pathsep.join(filter(None, [str(venv / ("Scripts" if WIN else "bin")), env.get("PATH")]))
    env.update(VIRTUAL_ENV=str(venv), TERM="xterm-256color", COLORTERM="truecolor", PYTHONUTF8="1",
               PYTHONIOENCODING="utf-8", CHERE_INVOKING="1", QUBIT_TERMINAL="1")  # CHERE_INVOKING: Git Bash --login keeps cwd
    return env


class Pty:
    """A shell on a pseudo-terminal. `await read()` -> text, None at EOF; write/resize/kill are non-blocking."""

    def __init__(self, cwd: Path = ROOT, cols: int = 100, rows: int = 30, argv: list | None = None):
        argv, env = argv or shell_cmd(), shell_env()
        self.loop, self.code = asyncio.get_running_loop(), None
        cols, rows = max(2, min(int(cols), 1000)), max(2, min(int(rows), 500))
        if WIN:
            from winpty import PtyProcess  # pywinpty (ConPTY); dependency only on Windows

            self.p = PtyProcess.spawn(argv, cwd=str(cwd), env=env, dimensions=(rows, cols))
            self.pid = self.p.pid
            return
        import fcntl, pty, termios

        master, slave = pty.openpty()
        self._winsz(slave, cols, rows)

        def ctty():  # child: new session, the pty becomes its controlling terminal (job control, Ctrl+C)
            fcntl.ioctl(0, termios.TIOCSCTTY, 0)

        try:
            self.p = subprocess.Popen(argv, cwd=cwd, env=env, stdin=slave, stdout=slave, stderr=slave,
                                      start_new_session=True, preexec_fn=ctty, close_fds=True)
        finally:
            os.close(slave)
        self.fd, self.pid, self.q = master, self.p.pid, asyncio.Queue()
        self.dec = codecs.getincrementaldecoder("utf-8")("replace")
        os.set_blocking(master, False)
        self.loop.add_reader(master, self._ready)

    @staticmethod
    def _winsz(fd, cols, rows):
        import fcntl, struct, termios

        fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))

    def _ready(self):
        try:
            b = os.read(self.fd, 65536)
        except BlockingIOError:
            return
        except OSError:  # EIO: the shell (and every holder of the slave) is gone
            b = b""
        if not b:
            self.loop.remove_reader(self.fd)
            self.q.put_nowait(None)
        else:
            self.q.put_nowait(self.dec.decode(b))

    async def read(self):
        if WIN:
            try:
                return await self.loop.run_in_executor(None, self.p.read, 65536)
            except EOFError:
                self.code = self.p.exitstatus
                return None
        s = await self.q.get()
        while s is not None and not self.q.empty() and len(s) < 262144:  # coalesce bursts (cat of a big file)
            nxt = self.q.get_nowait()
            if nxt is None:
                self.q.put_nowait(None)
                break
            s += nxt
        if s is None:
            self.code = self.p.poll()
        return s

    def write(self, data: str) -> None:
        if WIN:
            self.p.write(data)
            return
        b = data.encode("utf-8")
        while b:  # pty input buffer is small; a big paste must not be dropped
            try:
                b = b[os.write(self.fd, b):]
            except BlockingIOError:
                import select

                select.select([], [self.fd], [], 1)
            except OSError:
                return

    def resize(self, cols: int, rows: int) -> None:
        cols, rows = max(2, min(int(cols), 1000)), max(2, min(int(rows), 500))
        try:
            self.p.setwinsize(rows, cols) if WIN else self._winsz(self.fd, cols, rows)
        except OSError:
            pass

    def kill(self) -> None:
        """Kill the shell and everything started from it (process group / taskkill tree)."""
        try:
            if WIN:
                subprocess.run(["taskkill", "/PID", str(self.pid), "/T", "/F"], capture_output=True,
                               creationflags=subprocess.CREATE_NO_WINDOW)
                self.p.terminate(force=True)
            else:  # SIGHUP like a closed terminal, then SIGKILL every process of the shell's SESSION (background jobs have own groups)
                try:
                    os.killpg(self.pid, signal.SIGHUP)
                    self.p.wait(0.5)
                except (OSError, subprocess.TimeoutExpired):
                    pass
                try:
                    sess = subprocess.run(["pgrep", "-s", str(self.pid)], capture_output=True, text=True, timeout=5).stdout.split()
                except (OSError, subprocess.SubprocessError):  # no pgrep: the process group is still gone
                    sess = []
                for pid in [self.pid] + [int(x) for x in sess if x.isdigit()]:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except OSError:
                        pass
                self.p.wait(2)
        except (OSError, subprocess.TimeoutExpired, Exception):
            pass
        if not WIN and self.fd is not None:
            try:
                self.loop.remove_reader(self.fd)
                os.close(self.fd)
            except (OSError, ValueError):
                pass
            self.fd = None
