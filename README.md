# Qubit

A local, free, open-source, cross-platform (Windows, macOS, Linux) quant **research** environment.
Write Python in the built-in editor, press **Run**, and see console output (charts and tables arrive in later phases).
No Docker, no .NET, no Node. Phase 1 is a walking skeleton: editor, runner, console, results shell.

## Install (one command)

Git Bash / macOS / Linux:

```bash
git clone https://github.com/shoaibkhantrades/Qubit.git && cd Qubit && bash install.sh
```

Windows PowerShell:

```powershell
Set-ExecutionPolicy Bypass -Scope Process -Force; git clone https://github.com/shoaibkhantrades/Qubit.git; cd Qubit; .\install.ps1
```

The installer is re-runnable. It installs [uv](https://docs.astral.sh/uv/) (user-level, no admin) if missing, runs `uv sync`
(Python 3.12 + pinned deps in `.venv`), downloads the frontend libraries from the npm registry with sha512 verification, then runs `qubit doctor`.

## Run

Double-click `start.bat` (Windows) / `start.command` (macOS), or `bash start.sh`. The browser opens at
`http://127.0.0.1:<port>/?t=<token>`; the token is per session, so use the URL printed in the terminal.
Open `examples/hello.py`, press **Run** (Ctrl+Enter). **Stop** kills the whole process tree. Ctrl+S saves.

## Tests

`uv run pytest` (unit, fast). Browser tests: `uv sync --group e2e && uv run playwright install chromium && uv run pytest -m e2e` (see `tests/e2e/README.md`).

## Commands

`uv run qubit start | doctor | update | assets | version | data doctor|pull|update|list|verify|symbols|rm`
(on Windows, `uv run python -m qubit update` avoids a locked `qubit.exe` during updates.)

## Layout

`qubit/` server, runner, assets, cli. `qb/` the user-facing library (placeholder in Phase 1). `frontend/` vanilla JS UI.
`config/assets.json` pinned frontend libraries (+ `assets.lock.json` integrity). `workspace/` your code (only `examples/` is tracked).
See `docs/CLAUDE.md` for architecture, the run protocol and the roadmap.

## Security

Binds to 127.0.0.1 only; Host/Origin checked; per-session token on every API call and the WebSocket; workspace path guard
(no `..`, no symlinks, no drive letters); 2 MB request limit.

## License

MIT
