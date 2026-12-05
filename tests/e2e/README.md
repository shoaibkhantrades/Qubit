# Browser E2E (P9a)

Real `qubit start` subprocess + headless chromium (Playwright). Opt-in: a plain `uv run pytest` skips these tests with a reason.

```bash
uv sync --group e2e                  # Playwright lives in the `e2e` dependency group only (not a runtime dependency)
uv run playwright install chromium   # Linux CI also uses --with-deps
uv run python -m qubit assets        # frontend libraries (Monaco, Plotly, ...) must exist
uv run pytest -m e2e                 # screenshots: tests/e2e/shots/ (gitignored, CI artifact for 7 days)
```

- `conftest.py`: `server` (free port, token parsed from stdout, process tree killed at the end), `browser`, `ui` (page + guard +
  `ui.shot/put/open/run/finished`). The guard fails a test on `console.error`, uncaught page errors, failed requests, HTTP >= 400 and
  ANY request outside `127.0.0.1` (the no-CDN rule). Aborted requests (stale table pages) are ignored.
- `test_ui.py`: boot, hello run/stop, results cards, chart galleries (token resolve scan), theme + contrast, chart dialog / Edit chart,
  editor tooling, session cells, terminal, pop-out, sweep views. The server runs with `QB_NOJIT=1` (no numba compile, no retries needed).
- `QUBIT_E2E_REQUIRED=1` (set in CI): missing playwright / chromium / assets fails instead of skipping.
- No fixed sleeps: every wait is an `expect` / `wait_for_function` with a timeout. Failed tests save `*-FAILED*.png`.
- New UI feature = one test here. Selectors follow `docs/CLAUDE.md` (ids and classes of the frozen UI contract).
