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
qubit/    server.py runner.py results.py assets.py cli.py paths.py   (platform code)
qb/       user-facing library (import qb); show.py = result protocol (research code)
frontend/ index.html app.css app.js results.js
config/   assets.json (pinned libs), assets.lock.json (sha512, committed)
workspace/  user code; only examples/ is tracked
tests/    pytest + smoke.py (CI)      .qubit/  vendor + runtime data (gitignored)
```

## Frontend / UI (redesigned after Phase 1)

Files: `frontend/index.html` (static shell), `app.css` (tokens + components), `app.js` (ES module), `results.js` (ES module imported by app.js: the whole Output viewer). Keep them dense; budget ~ css 400 / js 550 / html 100 lines.
- **Brand**: the UI follows the Shoaib Khan brand identity guide. Dark is primary (Ink Navy `#0A0F1C` chrome/console, Deep Slate `#131B2E` editor/cards, Signal Cyan `#00C2FF` the single accent, Volt Amber `#FFB020`, Quant Violet, Truth Red `#FF3B4E`); light is the supporting theme (Mist/White, Deep Cyan `#0077A8`, Dark Amber `#9A6200`). Rules: 60% base / 30% panels / 10% accent; never bright cyan/amber as text on white; green/red only for market data and status (finished = green, fail/stop = red, unsaved/stopped = amber); the cyan-to-violet gradient only as a thin strip (run sweep) and the Q of the Qubit wordmark.
- **Tokens**: every colour, font, radius and size is a CSS variable in `:root` of `app.css` (dark) with overrides in `:root[data-theme=light]`. Mapping: `--panel` chrome, `--bg` editor/cards, `--ink` console/inputs, `--raised` menus/dialogs, `--hover`, `--line/--line2`, `--text/--dim`, `--accent/--accent-fg`, `--amber`, `--violet`, `--gain`, `--loss`, `--syn-*` syntax, `--a0..--a15` ANSI, `--head/--ui/--mono` fonts. Never hard-code a colour in CSS or JS. `applyTheme(mode)` in `app.js` sets `<html data-theme>` (saved in localStorage `qubit.theme`, default dark) and rebuilds the Monaco theme (`qubit-dark`/`qubit-light`) and the xterm theme from the tokens via `C('token')`, so a new theme = new token block.
- **Charts (Phase 2+)**: per the brand guide, charts sit on a dark panel in BOTH modes. Use `--ch-*` (bg, grid, text, up, down, fast, slow, sup, cb1/cb2 = colour-blind-safe pair) for the Results panel; `--chl-*` is the light set, only for export/print/PDF. Green/red are for candles and P&L only; indicators use cyan/amber/violet. Read tokens with `C()` at render time; re-render on theme change.
- **Type**: Space Grotesk 700 (brand, titles, dialog headings), Inter 400/500 (UI), JetBrains Mono 400/500 (code, console, numbers, kbd). Scale 11 caps labels / 12 chrome / 13 body / 16 titles / 22 hero. Fonts are vendored latin woff2 via `@fontsource/*` in `config/assets.json` (served at `/vendor/@fontsource/<pkg>/files/`, declared with `@font-face` in `app.css`); `app.js` awaits `document.fonts.load` before creating xterm/Monaco. Need another weight/subset = add the file path to `assets.json`, run `qubit assets`. Spacing 4px grid; radius 3px controls, 6px floating surfaces.
- **Icons**: `ICONS` map in `app.js` (16px stroke paths). HTML uses `<i data-i="name">` placeholders; JS uses `ic('name')`. No emoji/text icons. Add an icon = one line in the map.
- **Shortcuts**: write `Mod+X` / `Alt+X` in `data-k` / `title`; boot code rewrites them to Ctrl/Alt or the Mac ⌘/⌥. Global keys (one capture-phase `keydown` handler in `app.js`, so a focused Monaco can never swallow them): Mod+Enter run, Mod+. stop, Mod+S save, Alt+N new file, Alt+Shift+N new folder, Alt+W close tab, Mod+B toggle Explorer, Mod+J toggle bottom panel, Mod+Alt+B toggle Output; in the explorer F2 rename, Del delete. Alt-based because Ctrl+N/W are reserved by browsers. New shortcut = handler entry + welcome table row (`.keys`) + tooltip.
- **Layout**: grid `#main` = explorer | editor column (`#center`: tabs, editor, bottom panel) | results. Splitters (`.split`, `data-var/axis/sign`) write `--explorer-w/--results-w/--bottom-h`, persisted in `localStorage` key `qubit.layout.v3` (sizes + `off` list; v2 sizes are still read; bump the version when the layout contract changes). **Collapsible panels** (`PN` map, `off` set, `togglePanel(name, hide?)`, `applyLayout()` in `app.js`): Explorer (left), bottom panel, Output (right) toggle from the top-bar layout buttons (`#lay-*`, `aria-pressed`), the shortcuts, the in-panel chevron (`#hide-*`), a rail click, or by dragging a splitter more than 50px past its minimum (snaps shut, remembers the pre-drag size). `#app[data-off="explorer bottom results"]` drives the grid tracks via `--ew/--rw/--bh`; Explorer/Output shrink to a `--rail` (32px) strip (`.rail` button, vertical label), the bottom panel shrinks to its tab bar (clicking a tab reopens it); panels stay in the grid (never `display:none` a grid child, auto-placement would shift), only their children hide. Reopening restores the saved size. The `.anim` class on `#app` (set for 250ms by a toggle, never on drag/load) enables the track transition. A run reveals the console when the bottom panel is minimised; hiding Output leaves fullscreen first. Grids that hold Monaco/xterm need `grid-template-columns:minmax(0,1fr)` or children overflow. Min supported width 900px.
- **Components** (all in `app.js`): `toast(msg, kind)` (error|ok|info), `ask({title,msg,value,ok,danger})` custom dialog for confirmations (never `alert/prompt/confirm`); new file/folder and rename are INLINE in the explorer tree like VS Code (`startEdit`/`commit`/`cancelEdit`, `.row.edit` + `.rin` input: Enter commits, Esc cancels, blur commits, empty cancels), never a popup, `menu(x,y,items)` context menu, `guard(fn)` turns thrown errors into toasts, `ui(state,text)` sets run state (pill, status bar, topbar sweep), `onMsg` handles WebSocket messages. Welcome (no file open) = muted wordmark + VS Code-style shortcut table (static HTML, `.keys`). Brand = text wordmark (`.wm`, gradient Q + "ubit", no icon tile). Topbar right: theme toggle + quiet status pill. Run (icon + text) | Stop (icon only) is a segmented `.seg` at the right end of the tab row (`#run`, `#stop`; `ui()` toggles them); shortcuts live in tooltips; the right panel is called "Output" (charts/tables, Phase 2+); the empty explorer shows a `.empty` state after the first `loadTree`. Colours and fonts are frozen: change only via tokens, never ad hoc. Explorer tree is one tab stop with `aria-activedescendant` (arrows, Enter, F2, Delete, Shift+F10).
- **Explorer (VS Code-like)**: everything is inline, never a popup. Multi-select (`picked` set, `sel` = focused item/target for New+Paste, `anchor` = Shift range): Ctrl/Cmd+click toggles, Shift+click or Shift+arrows ranges, Ctrl+A all. Clipboard `clip={mode,paths}`: Ctrl+C / Ctrl+X / Ctrl+V (cut rows are dimmed; copy name clash -> `name copy.py`, `name copy 2.py`; move onto an existing name is refused, nothing is ever overwritten); context menu also has Duplicate, Copy relative path, Reveal in File Explorer. Drag & drop in the tree moves (Ctrl/Alt = copy); hovering a closed folder opens it (the tree never scrolls while dragging, `renderTree` skips `scrollIntoView` when `drag` is set); workspace root = the blank `.tail` strip at the end of the tree (shows a dashed "move to root" hint while nested items are dragged), any blank tree space, or the Explorer header; clicking blank space selects the root (so cut + click blank + Ctrl+V moves an item out of its folder); a folder cannot go into itself; files dragged in from the OS are blocked with a toast (a drop would navigate the page away). Failed cut-paste items stay on the clipboard. Server file ops turn OS errors (permission, file in use, file-as-folder) into a readable 400 via `fs_errors`. `retarget(src,dst)` keeps open tabs (same Monaco model, unsaved edits survive) and expanded state across rename/move. Type-ahead jumps to names, header buttons: New file, New folder, Refresh, Collapse all; open folders persist in localStorage `qubit.expanded`. Name boxes: Enter commits, Esc cancels, blur commits, empty cancels. `menu()` items: `null` = separator.
- **Results panel (Phase 2, `frontend/results.js`)**: `mount(container, {token, C, ic, menu, toast, runsel, colsBtn})` renders into `#results-body` (a pop-out can mount the same function later; `#popout` stays disabled) and returns `{add, clear, runStarted, runEnded, theme, refreshRuns, destroy}`. `app.js` only forwards WS messages (`result` -> `add`, `clear` -> `clear`, `started.run` -> `runStarted`), calls `theme()` from `applyTheme`, and owns the header controls (`#runsel` run history, `#cols` 1/2-column toggle). Item reducer: same `id` replaces the card in place (live update), otherwise append + scroll into view. Card = header (title, kind, collapse, per-card fullscreen `.cfull`, menu) + body; `tab` field -> tab bar (items without one are "Main"); `opts.height` (px) sizes a card. Everything is `position:absolute` inside `#results-body`, so `#results.full` keeps working; the empty-state node is restored by `clear`.
  - **Kinds**: `text` (`<pre>`, textContent); `metrics` (grid: label, value, delta coloured by sign, optional `color` gain|loss|accent|amber|violet); `table` (hand-written virtual grid: 24px rows, 200-row pages from `/rows`, server-side sort/filter/search, Shift+click multi-sort, per-column filter + stats popover, resize, hide, copy cell/row/selection, arrow/PageUp/PageDown keys, CSV via `/csv`; float columns holding negatives get --gain/--loss, null is muted); `plot` (Plotly.js; `Plotly.react` with a layout `template` built from `--ch-*` at render time, re-rendered by `theme()`; export PNG as shown / 4K / SVG / light PNG for print (`--chl-*`) / copy image, all rendered offscreen); `html` (iframe `sandbox="allow-scripts"`, never `allow-same-origin`, so user HTML cannot read the token); `image` (blob URL).
  - **Security**: user strings only via `textContent`/properties, never `innerHTML`; filters are structured JSON `{col,op,value}` validated server-side (`contains,=,!=,>,>=,<,<=,between,isnull`), no eval/SQL.
- **Rules**: no framework, no build, no CDN, no new server messages for cosmetic reasons; animation only as a response to user action (open, press, run), never on page load; every control needs a visible `:focus-visible` state and an accessible name (`aria-label`/`title`); do not touch script load order in `index.html` (xterm and Plotly UMD before the Monaco loader).

## Run protocol

Env for the child: `PYTHONUNBUFFERED=1`, `PYTHONIOENCODING=utf-8`, `PYTHONUTF8=1`, `FORCE_COLOR=1`, `QB_RUN_DIR=.qubit/runs/<run_id>/`
(persistent; the last 30 runs are kept, older ones pruned when a run finishes), `PYTHONPATH` includes the project root.

Run folder: `meta.json` (id, path, started, seconds, code, stopped), `items.jsonl`, `data/<n>.<ext>`. Child (`qb/show.py`): write the payload to `data/<n>.<ext>` via tmp file + `os.replace`, THEN append one complete JSON line to `items.jsonl` (single write + flush). Server (`results.follow`): polls `items.jsonl` every ~100 ms, parses only newline-terminated lines, forwards each as `result` (kind `clear` becomes `{type:"clear"}`), drains once more after the child exits so no item is lost before `exit`. Item: `{n, kind: text|metrics|table|plot|html|image, id?, title?, tab?, opts?, ...}`; `text`/`metrics` are inline (`text`, `metrics:[{label,value,delta?,color?}]`), the others carry `file` (+ `rows`, `columns:[{name,dtype}]` for tables) and are fetched over REST. Run ids are `[0-9]{1,9}`, item numbers integers, data file names must match `<n>.<ext>` from a fixed list.

WebSocket `/ws?token=...`, JSON messages `{type, ...}`:
- client -> server: `{type:"run", path}` (path relative to workspace, `.py`), `{type:"stop"}`, `{type:"ping"}`
- server -> client: `{type:"started", path, run}`, `{type:"clear"}` (right after started, and from `qb.clear()`), `{type:"result", item}`, `{type:"output", stream:"stdout"|"stderr", data}`,
  `{type:"exit", code, seconds, stopped, run}`, `{type:"error", message}`, `{type:"pong"}`
New message types must keep this shape. A second `run` while busy is rejected with `error`.
REST (header `X-Qubit-Token`): `GET /api/health` (public), `GET /api/tree`, `GET|PUT|DELETE /api/file`, `POST /api/create`, `POST /api/rename` (move; a folder cannot move into itself), `POST /api/copy {src,dst}` (file or folder, 409 if dst exists), `POST /api/reveal {path}` (opens the OS file manager; `""` = workspace root).
Results REST (token header, gzip): `GET /api/runs` (newest first), `GET /api/run/<id>/items` (`{meta, items}`), `GET /api/run/<id>/item/<n>/data` (plot json / html / image / parquet bytes, CSP sandbox), `.../rows?offset&limit<=2000&sort=[{col,desc}]&filter=[{col,op,value}]&q=` (`{total, offset, rows}`), `.../stats?col&filter&q`, `.../csv?sort&filter&q` (streamed, same filter/sort). Bad id/item/filter = 400/404.
Workspace files are always saved with LF.

## Writing user code

Put scripts in `workspace/` (examples in `workspace/examples/`). Use `import qb`. Print goes to the Console.
Scripts run with cwd=`workspace/`; show results with `qb.show` (never write into `QB_RUN_DIR` by hand).

## qb API

Everything below is `import qb`; outside Qubit (no `QB_RUN_DIR`) each call prints a text version to stdout (tables: head, ASCII).

- `qb.show(obj, title=None, tab=None, id=None, kind=None, **opts)` auto-detects: `str` -> text; dict of scalars (or `{"value":..,"delta":..,"color":..}`) -> metrics; polars DataFrame/Series, numpy array, list of dicts, dict of lists -> table; dict with a `"data"` list (Plotly spec) or an object with `.to_plotly_json()` -> plot; `bytes` -> image. `kind=` forces one of text|metrics|table|plot|html|image.
- Shortcuts with the same arguments: `qb.table(df, ...)`, `qb.plot(fig, ...)`, `qb.metrics({...}, ...)`, `qb.text(s, ...)`, `qb.html(s, ...)`, `qb.image(bytes_or_path, ...)`, `qb.clear()`.
- `id` makes a later `show` replace the earlier card (live progress); `tab` groups cards under a tab bar; `opts` are stored on the item (`height=<px>` is honoured).
- Plots are plain Plotly figure dicts (`{"data":[{...}], "layout":{...}}`), no Python plotly needed. numpy arrays (and datetime64) are fine anywhere in the spec; arrays of 500+ numbers become Plotly typed arrays (`bdata`). Do NOT set colours or fonts: the viewer applies the brand template (colorway cyan/amber/violet/cb1/cb2, candle up/down, diverging heatmap scale with `zmid`). Use `scattergl` for 100k+ points.
- Tables are stored as Parquet and paged server-side: pass the full DataFrame, never pre-truncate. `html` is untrusted and sandboxed (scripts allowed, no network/token access), so inline any JS library it needs.
- Example: `workspace/examples/results_demo.py`.

## Assets (frontend libraries)

Add a line to `config/assets.json`: `"pkg": {"version": "<exact>", "extract": ["<tarball sub-paths>"]}`. `qubit assets` fetches
the tarball from registry.npmjs.org, verifies `dist.integrity` (sha512), extracts only those paths to `.qubit/vendor/<pkg>/`, and records
the hash in `config/assets.lock.json`. Later runs must match the lock. UMD libs load with `<script>` BEFORE Monaco's AMD loader.
Current: plotly.js-dist-min 2.35.2 (`plotly.min.js`, UMD, loaded before the Monaco loader), monaco-editor 0.52.2, @xterm/xterm 5.5.0, @xterm/addon-fit 0.10.0, @fontsource/{space-grotesk,inter,jetbrains-mono} 5.3.0 (latin woff2 only).

## Rules for future code

- Minimal code: dense modules, no boilerplate, no placeholder files, no new Python dependency without a strong reason (now: fastapi, uvicorn, websockets, numpy, polars; no pandas/pyarrow/plotly).
- No Node, no CDN, no build step. Must work offline after install.
- Cross-platform first: Windows paths, LF/CRLF (.bat/.ps1 are CRLF), process-tree kill, UTF-8 console, ASCII-only .ps1/.bat.
- Security rules above are not optional. Never read/write outside `workspace/`.
- Python is pinned to 3.12 (wheel availability for numpy/numba/duckdb/polars on all 3 OS).

## Roadmap

P1 walking skeleton (done) | P2 result protocol + viewer (done) | P3 crypto data (Binance Vision, Parquet/DuckDB/Polars) |
P4 research library (monthly/yearly tables, backtest) | P5 chart registry (100+ charts, Plotly/ECharts/D3) |
P6 optimization + edge verification | P7 editor power (Problems/Ruff, autocomplete, terminal, cells) |
P8 exotic charts + studio mode | P9 CI/docs/v1.0. Results panel will get a pop-out window later.
