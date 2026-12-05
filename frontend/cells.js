// Session mode (Phase 7b): `# %%` cells run in ONE long-lived Python process (shared variables) over the existing /ws.
// Editor side: CodeLens "Run Cell / Run Below", Shift+Enter (cell or selection, then advance), Mod+Shift+Enter (all cells),
// a state bar per cell (running/ok/error, tokens in app.css) and a status-bar chip with the session menu. Colours: tokens only.
const MARK = /^\s*#\s*%%/, BLANK = /^\s*(#.*)?$/;

export function splitCells(text) { // pure: [{start, end, title}] with 1-based inclusive line numbers; code before the first marker is cell 0
  const lines = text.split('\n'), at = [];
  lines.forEach((l, i) => { if (MARK.test(l)) at.push(i + 1); });
  if (!at.length) return [{ start: 1, end: lines.length, title: '' }];
  if (at[0] > 1) at.unshift(1);
  return at.map((s, i) => ({ start: s, end: i + 1 < at.length ? at[i + 1] - 1 : lines.length, title: MARK.test(lines[s - 1]) ? lines[s - 1].replace(MARK, '').trim() : '' }));
}
export const cellCode = (text, c) => text.split('\n').slice(c.start - 1, c.end).join('\n');
export const isEmpty = (code) => code.split('\n').every((l) => BLANK.test(l));

export function initCells({ monaco: M, editor, $, menu, toast, send, pathOf, onState }) {
  const sess = { state: 'off', vars: 0, cell: null }, marks = new Map(), pending = new Map(); // marks: model -> decoration ids; pending: cell id -> {model, range}
  let queue = [], seq = 0;
  const chip = $('#st-sess'), isPy = (m) => m && !m.isDisposed() && m.getLanguageId() === 'python' && pathOf(m) !== undefined;
  const mark = (id, state) => { // one state bar per cell; a new state replaces the previous bar of the same lines
    const p = pending.get(id); if (!p || p.model.isDisposed()) return;
    const r = p.model.getDecorationRange(p.dec) || p.range, old = marks.get(p.model) || new Set();
    if (p.dec) { old.delete(p.dec); }
    p.dec = p.model.deltaDecorations(p.dec ? [p.dec] : [], [{ range: r, options: { isWholeLine: true, linesDecorationsClassName: 'cell-' + state } }])[0];
    old.add(p.dec); marks.set(p.model, old);
    if (state !== 'running') pending.delete(id);
  };
  const clearMarks = () => { for (const [m, s] of marks) if (!m.isDisposed()) m.deltaDecorations([...s], []); marks.clear(); pending.clear(); };
  function runCode(model, code, from, to) { // one cell/selection; resolves false when it cannot start
    const id = 'c' + ++seq, path = pathOf(model);
    if (path === undefined || sess.cell) { toast(sess.cell ? 'A cell is still running (Stop interrupts it)' : 'Open a .py file to run cells', 'info'); return false; }
    if (!send({ type: 'cell', id, code, path, line0: from - 1 })) return false;
    pending.set(id, { model, range: new M.Range(from, 1, to, 1) }); mark(id, 'running'); sess.cell = id; return true;
  }
  const cells = (m) => splitCells(m.getValue());
  const cellAt = (m, line) => cells(m).find((c) => line >= c.start && line <= c.end) || cells(m)[0];
  function runCell(m, c) { const code = cellCode(m.getValue(), c); return runCode(m, code, c.start, c.end); }
  function runMany(m, list) { // sequential: the next cell starts when the previous one finished OK; an error drops the rest
    queue = list.filter((c) => !isEmpty(cellCode(m.getValue(), c))).map((c) => ({ m, c }));
    next();
  }
  function next() { const q = queue.shift(); if (q && !runCell(q.m, q.c)) queue = []; }
  function runHere(advance) { // Shift+Enter: selection (whole lines) or the current cell
    const m = editor.getModel(); if (!isPy(m)) return;
    const s = editor.getSelection(), text = m.getValue();
    if (s && !s.isEmpty()) { const to = s.endColumn === 1 && s.endLineNumber > s.startLineNumber ? s.endLineNumber - 1 : s.endLineNumber; runCode(m, text.split('\n').slice(s.startLineNumber - 1, to).join('\n'), s.startLineNumber, to); return; }
    const all = cells(m), line = editor.getPosition().lineNumber, i = Math.max(0, all.findIndex((c) => line >= c.start && line <= c.end));
    if (runCell(m, all[i]) && advance && all[i + 1]) { editor.setPosition({ lineNumber: all[i + 1].start, column: 1 }); editor.revealLineInCenterIfOutsideViewport(all[i + 1].start); }
  }
  const runAll = (from = 1) => { const m = editor.getModel(); if (isPy(m)) runMany(m, cells(m).filter((c) => c.end >= from)); };
  const interrupt = () => send({ type: 'interrupt' });
  const sact = (action) => () => send({ type: 'session', action });
  const restart = () => { queue = []; clearMarks(); send({ type: 'session', action: 'restart' }); };

  const CMD = { run: editor.addCommand(0, (_, uri, line) => { const m = M.editor.getModel(M.Uri.parse(uri)); if (m) runCell(m, cellAt(m, line)); }), below: editor.addCommand(0, (_, uri, line) => { const m = M.editor.getModel(M.Uri.parse(uri)); if (m) runMany(m, cells(m).filter((c) => c.end >= line)); }) };
  M.languages.registerCodeLensProvider('python', { provideCodeLenses(m) {
    if (!isPy(m)) return { lenses: [], dispose() {} };
    const all = cells(m), multi = all.length > 1 || MARK.test(m.getLineContent(1)), lenses = [];
    if (multi) for (const c of all) { const r = new M.Range(c.start, 1, c.start, 1), a = [m.uri.toString(), c.start]; lenses.push({ range: r, command: { id: CMD.run, title: '\u25B6 Run Cell', arguments: a } }, { range: r, command: { id: CMD.below, title: 'Run Below', arguments: a } }); }
    return { lenses, dispose() {} };
  } });
  const SE = M.KeyMod.Shift | M.KeyCode.Enter, CSE = M.KeyMod.CtrlCmd | M.KeyMod.Shift | M.KeyCode.Enter;
  editor.addCommand(SE, () => runHere(true), '!suggestWidgetVisible'); editor.addCommand(CSE, () => runAll());
  for (const [id, label, run] of [['qubit.runCell', 'Run Cell (session)', () => runHere(false)], ['qubit.runAllCells', 'Run All Cells (session)', () => runAll()], ['qubit.restartSession', 'Restart Session', restart], ['qubit.interruptSession', 'Interrupt Cell', interrupt], ['qubit.clearSessionOutputs', 'Clear Session Outputs', sact('clear')]]) editor.addAction({ id, label, run });

  const paint = () => { // status chip: hidden until a session exists
    chip.hidden = sess.state === 'off' && !sess.vars; chip.dataset.s = sess.state;
    chip.textContent = sess.state === 'off' ? 'Session off' : `Session ${sess.state}${sess.vars ? ' \u00b7 ' + sess.vars + ' vars' : ''}`;
  };
  chip.onclick = () => { const r = chip.getBoundingClientRect(); menu(r.left, r.top - 120, [
    sess.state === 'busy' ? ['stop', 'Interrupt cell', 'Mod+.', interrupt] : null, ['refresh', 'Restart session', '', restart], ['ban', 'Clear outputs', '', sact('clear')], ['x', 'Stop session', '', sact('stop'), true]]); };
  return {
    busy: () => sess.cell !== null || sess.state === 'busy', interrupt,
    handle(m) { // WebSocket messages; true = consumed
      if (m.type === 'session') {
        const was = sess.state; Object.assign(sess, { state: m.state, vars: m.vars || 0, cell: m.cell ?? null }); paint();
        if (m.state === 'off') { queue = []; clearMarks(); if (m.message && was !== 'off') toast(m.message, 'info'); onState('off'); }
        return true;
      }
      if (m.type === 'cell') {
        if (m.state === 'running') onState('running', m); else { mark(m.id, m.state === 'ok' ? 'ok' : 'error'); sess.cell = null; onState(m.state, m); if (m.state === 'ok') next(); else queue = []; }
        return true;
      }
      if (m.type === 'error' && m.cell) { pending.delete(m.cell); sess.cell = null; queue = []; toast(m.message); onState('rejected', m); return true; }
      return false;
    },
  };
}
