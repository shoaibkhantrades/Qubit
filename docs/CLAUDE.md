# Qubit: instructions for AI assistants

Local, free, cross-platform quant research environment. The user writes Python in a browser editor, presses Run,
and sees output (tables/charts from Phase 2+). Backtest/optimize are just library functions, not platform concepts.
Chat language with the owner: Banglish, short answers. Code, comments, docs: English.

## Architecture

Browser UI (Monaco + xterm console + Results panel) <-WebSocket-> FastAPI server (`qubit/`) -> user `.py` in a subprocess -> `qb` library.
- Server: 127.0.0.1 only, free port, per-session token, Host/Origin check, workspace path guard, 2 MB body limit.
- Frontend: vanilla ES modules, no build step, no Node, no framework. Libraries live in `.qubit/vendor` (see Assets). UI conventions: see Frontend / UI.
- Runner: one run at a time; child = project venv python, cwd=`workspace/`, own process group; Stop kills the tree.

## Folders

```
qubit/    server.py runner.py assets.py cli.py paths.py   (platform code)
qb/       user-facing library (import qb)                  (research code)
frontend/ index.html app.css app.js
config/   assets.json (pinned libs), assets.lock.json (sha512, committed)
workspace/  user code; only examples/ is tracked
tests/    pytest + smoke.py (CI)      .qubit/  vendor + runtime data (gitignored)
```

## Frontend / UI (redesigned after Phase 1)

Files: `frontend/index.html` (static shell), `app.css` (tokens + components), `app.js` (one ES module). Keep them dense; budget ~ css 400 / js 550 / html 100 lines.
- **Tokens**: every colour, font, radius and size is a CSS variable in `:root` of `app.css` (palette: ink/bg/panel/raised/hover/line, text/dim, one accent = brass, gain/loss = semantic only; `--syn-*` syntax colours, `--a0..--a15` ANSI, `--ui`/`--mono` font stacks, `--r1`/`--r2` radii, `--top-h`/`--status-h`). Never hard-code a colour in CSS or JS. Monaco (`defineTheme('qubit')`) and xterm (`theme`) are built from the tokens at startup via `C('token')`, so a light theme = override tokens under `:root[data-theme=light]` (+ set `--monaco-base: vs`).
- **Type scale** 11 (caps labels) / 12 (chrome) / 13 (body) / 15 (titles) / 20 (hero). Spacing on a 4px grid. Radius 3px controls, 6px floating surfaces. Fonts: system stacks only (no font files; offline by design).
- **Icons**: `ICONS` map in `app.js` (16px stroke paths). HTML uses `<i data-i="name">` placeholders; JS uses `ic('name')`. No emoji/text icons. Add an icon = one line in the map.
- **Shortcuts**: write `Mod+X` in `data-k` / `title`; boot code rewrites `Mod` to Ctrl or the Mac command key.
- **Layout**: grid `#main` = explorer | editor column (`#center`: tabs, editor, bottom panel) | results. Splitters (`.split`, `data-var/axis/sign`) write `--explorer-w/--results-w/--bottom-h`, persisted in `localStorage` key `qubit.layout.v2` (bump the version when the layout contract changes). Grids that hold Monaco/xterm need `grid-template-columns:minmax(0,1fr)` or children overflow. Min supported width 900px.
- **Components** (all in `app.js`): `toast(msg, kind)` (error|ok|info), `ask({title,msg,value,ok,danger})` custom dialog (never `alert/prompt/confirm`), `menu(x,y,items)` context menu, `guard(fn)` turns thrown errors into toasts, `ui(state,text)` sets run state (pill, status bar, topbar sweep), `onMsg` handles WebSocket messages. Explorer tree is one tab stop with `aria-activedescendant` (arrows, Enter, F2, Delete, Shift+F10).
- **Results panel (Phase 2+)**: render into `#results-body` (it is `position:relative; flex:1`, currently holding the `.empty` state; replace it with `replaceChildren` and restore it when cleared). Fullscreen toggles class `.full` on `#results`; the panel must keep working in both sizes. Pop-out button `#popout` is disabled until a later phase. Use tokens for chart colours (read with `C()`), keep contrast AA, honour `prefers-reduced-motion`.
- **Rules**: no framework, no build, no CDN, no new server messages for cosmetic reasons; animation only as a response to user action (open, press, run), never on page load; every control needs a visible `:focus-visible` state and an accessible name (`aria-label`/`title`); do not touch script load order in `index.html` (xterm UMD before Monaco loader).

## Run protocol

Env for the child: `PYTHONUNBUFFERED=1`, `PYTHONIOENCODING=utf-8`, `PYTHONUTF8=1`, `FORCE_COLOR=1`, `QB_RUN_DIR=<per-run temp dir>`
(reserved for Phase 2 results; deleted after the run), `PYTHONPATH` includes the project root.

WebSocket `/ws?token=...`, JSON messages `{type, ...}`:
- client -> server: `{type:"run", path}` (path relative to workspace, `.py`), `{type:"stop"}`, `{type:"ping"}`
- server -> client: `{type:"started", path}`, `{type:"output", stream:"stdout"|"stderr", data}`,
  `{type:"exit", code, seconds, stopped}`, `{type:"error", message}`, `{type:"pong"}`
New message types must keep this shape. A second `run` while busy is rejected with `error`.
REST (header `X-Qubit-Token`): `GET /api/health` (public), `GET /api/tree`, `GET|PUT|DELETE /api/file`, `POST /api/create`, `POST /api/rename`.
Workspace files are always saved with LF.

## Writing user code

Put scripts in `workspace/` (examples in `workspace/examples/`). Use `import qb`. Print goes to the Console.
Scripts run with cwd=`workspace/`; write outputs under `QB_RUN_DIR` once the Phase 2 protocol exists.

## qb API

(empty; filled from Phase 3 onward)

## Assets (frontend libraries)

Add a line to `config/assets.json`: `"pkg": {"version": "<exact>", "extract": ["<tarball sub-paths>"]}`. `qubit assets` fetches
the tarball from registry.npmjs.org, verifies `dist.integrity` (sha512), extracts only those paths to `.qubit/vendor/<pkg>/`, and records
the hash in `config/assets.lock.json`. Later runs must match the lock. UMD libs load with `<script>` BEFORE Monaco's AMD loader.
Current: monaco-editor 0.52.2, @xterm/xterm 5.5.0, @xterm/addon-fit 0.10.0.

## Rules for future code

- Minimal code: dense modules, no boilerplate, no placeholder files, no new Python dependency without a strong reason (now: fastapi, uvicorn, websockets).
- No Node, no CDN, no build step. Must work offline after install.
- Cross-platform first: Windows paths, LF/CRLF (.bat/.ps1 are CRLF), process-tree kill, UTF-8 console, ASCII-only .ps1/.bat.
- Security rules above are not optional. Never read/write outside `workspace/`.
- Python is pinned to 3.12 (wheel availability for numpy/numba/duckdb/polars on all 3 OS).

## Roadmap

P1 walking skeleton (this) | P2 result protocol + viewer | P3 crypto data (Binance Vision, Parquet/DuckDB/Polars) |
P4 research library (monthly/yearly tables, backtest) | P5 chart registry (100+ charts, Plotly/ECharts/D3) |
P6 optimization + edge verification | P7 editor power (Problems/Ruff, autocomplete, terminal, cells) |
P8 exotic charts + studio mode | P9 CI/docs/v1.0. Results panel will get a pop-out window later.
