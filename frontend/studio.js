// Qubit Studio mode (P8a): a clean, letterboxed stage for screen recording and image export. Vanilla ES module, no dependencies.
// It is a modal <dialog> (native focus trap; the app's global shortcuts pause while a dialog is open) that re-renders a card through the
// normal renderer (env.mount), so plot / echarts / table / metrics / text all work. Title, subtitle, note: DOM text on screen (contenteditable,
// textContent only); the export bakes the same text into the Plotly layout / ECharts option, so SVG keeps it. Every colour is a token.
const LS = 'qubit.studio', REF = 1280, TR = 'rgba(0,0,0,0)'; // REF: a 1280 px wide stage is font scale 1x
const ASP = { '16:9': 16 / 9, '9:16': 9 / 16, '1:1': 1, '4:3': 4 / 3 }, BGS = { navy: 'Ink navy', slate: 'Slate', light: 'Light', clear: 'Transparent' }, POS = { br: 'Bottom right', bl: 'Bottom left', tr: 'Top right', tl: 'Top left' };
let S = {}; try { S = JSON.parse(localStorage.getItem(LS)) || {}; } catch { /* storage blocked */ }
S = S && typeof S === 'object' ? S : {}; S.c ||= {}; // S.g = global settings, S.c[card key] = {title, sub, note}; key = script path + card id (same scheme as qubit.cardprefs)
const DUR = { 2000: '2 s', 4000: '4 s', 8000: '8 s' }, EASE = { 'ease-in-out': (t) => (t < 0.5 ? 2 * t * t : 1 - (2 - 2 * t) ** 2 / 2), 'ease-out': (t) => 1 - (1 - t) ** 3, linear: (t) => t };
const G = { asp: '16:9', bg: 'slate', k: 1, wm: 'Qubit', pos: 'br', strip: false, dur: 4000, ease: 'ease-in-out', ...S.g }; S.g = G;
if (!(G.asp in ASP)) G.asp = '16:9'; if (!(G.bg in BGS)) G.bg = 'slate'; if (!(G.pos in POS)) G.pos = 'br'; G.k = Math.min(2, Math.max(1, +G.k || 1)); G.wm = String(G.wm ?? 'Qubit').slice(0, 40); if (!(G.dur in DUR)) G.dur = 4000; if (!(G.ease in EASE)) G.ease = 'ease-in-out';
const keep = () => { try { const k = Object.keys(S.c); k.slice(0, Math.max(0, k.length - 150)).forEach((x) => delete S.c[x]); localStorage.setItem(LS, JSON.stringify(S)); } catch { /* storage blocked */ } };
const dark = (hex) => { const n = parseInt(String(hex).replace('#', ''), 16) || 0; return `rgb(${[16, 8, 0].map((s) => Math.round(((n >> s) & 255) * 0.55)).join()})`; }; // "ink navy" = the chart panel token, darkened

// ---- look: shared by the live stage and the export (fx is handed to the Plotly / ECharts renderers as card.fx) ----
function figFx(f, w) { // Plotly figure -> stage look; when baking (export) the title, subtitle, note and watermark live inside the layout, so SVG keeps them
  const s = this.s(w), m = (x) => Math.round(x * s), L = f.layout, c = this.pal(), b = this.bake, bg = this.bgc(), head = this.C('head'), ttl = b && this.title, sub = b && this.sub;
  const top = b && this.wm && this.pos[0] === 't', bot = b && (this.note || (this.wm && this.pos[0] === 'b'));
  L.template.layout.font.size = m(13);
  Object.assign(L, { paper_bgcolor: bg, plot_bgcolor: bg, font: { ...L.font, size: m(13) }, margin: { l: m(56), r: m(28), t: m(ttl || sub ? (sub ? 104 : 72) : top ? 38 : 24), b: m(bot ? 84 : 48), pad: 0 } });
  delete L.title;
  if (ttl || sub) L.title = { text: ttl || ' ', x: 0, xref: 'paper', xanchor: 'left', y: 1, yref: 'container', yanchor: 'top', pad: { t: m(22) }, font: { size: m(28), color: c.fg, family: head }, ...(sub ? { subtitle: { text: sub, font: { size: m(15), color: c.text } } } : {}) };
  const an = (text, right, y, dy, size) => ({ text, xref: 'paper', yref: 'paper', x: +right, y, xanchor: right ? 'right' : 'left', yanchor: y ? 'bottom' : 'top', yshift: dy, showarrow: false, font: { size: m(size), color: c.text, family: head } });
  const wr = this.pos[1] === 'r', add = [];
  if (b && this.wm) add.push(an(this.wm, wr, this.pos[0] === 't' ? 1 : 0, this.pos[0] === 't' ? m(8) : -m(62), 13));
  if (b && this.note) add.push(an(this.note, this.pos[0] === 'b' && !wr && this.wm ? true : false, 0, -m(62), 13));
  L.annotations = [...(L.annotations || []), ...add];
  return f;
}
function optFx(o) { // ECharts option -> stage look (sizes are in the virtual 1280/k px canvas; the host is scaled by CSS / pixelRatio, so no per-font maths here)
  const c = this.pal(), b = this.bake, head = this.C('head'), ttl = b && this.title, sub = b && this.sub, wr = this.pos[1] === 'r';
  o.backgroundColor = this.bgc(); delete o.title;
  if (ttl || sub) o.title = { text: ttl, subtext: sub, left: 28, top: 20, textStyle: { fontSize: 28, color: c.fg, fontFamily: head }, subtextStyle: { fontSize: 15, color: c.text } };
  if (o.xAxis && !Array.isArray(o.grid)) o.grid = { ...o.grid, containLabel: true, left: 28, right: 28, top: ttl || sub ? (sub ? 110 : 84) : 36, bottom: b && (this.note || this.wm) ? 76 : 44 };
  const tx = (text, right, y) => ({ type: 'text', silent: true, z: 100, ...(right ? { right: 24 } : { left: 24 }), ...(y ? { top: 12 } : { bottom: 12 }), style: { text, fill: c.text, font: `13px ${head}` } });
  if (b && (this.wm || this.note)) o.graphic = [...(this.wm ? [tx(this.wm, wr, this.pos[0] === 't')] : []), ...(this.note ? [tx(this.note, this.pos[0] === 'b' && !wr && this.wm, false)] : [])];
  return o;
}
const fxBase = { fig: figFx, opt: optFx, bake: false, w: REF,
  get k() { return G.k; }, get p() { return G.bg === 'light' ? 'chl' : 'ch'; }, get wm() { return G.wm; }, get pos() { return G.pos; },
  pal() { return { text: this.C(`${this.p}-text`), fg: this.C(`${this.p}-fg`) }; },
  bgc() { return G.bg === 'clear' ? TR : G.bg === 'light' ? this.C('chl-bg') : G.bg === 'navy' ? dark(this.C('ch-bg')) : this.C('ch-bg'); },
  s(w) { return Math.max(0.4, G.k * (w || this.w) / REF); } }; // pixel scale of the virtual canvas at stage width w

export const _look = { figFx, optFx, fxBase, G }; // for the Node tests (tests/test_studio.py): the look maths has no DOM access

export function openStudio(env) { // env = { h, ic, C, toast, save, slug, c: start card, groups() -> [{name, cards}], mount(card, host, fx) -> renderer api }
  if (document.querySelector('dialog.stu')) return;
  const { h, ic, C } = env, opener = document.activeElement; let cur = env.c, api = {}, host = null, clean = false, idle = 0, ro = null, rt = 0;
  const tbox = h('div', { className: 'stu-toasts' }); // the app's #toasts sit under a modal dialog (top layer), so Studio shows its own
  const toast = (msg, kind = 'error') => { const t = h('div', { className: 'toast ' + kind, role: kind === 'error' ? 'alert' : 'status', onclick: () => t.remove() }, h('span', { textContent: msg })); tbox.append(t); while (tbox.children.length > 3) tbox.firstChild.remove(); setTimeout(() => t.remove(), kind === 'error' ? 6000 : 2500); };
  const cs = () => (S.c[cur.key] ||= {}), pre = () => cur.it.opts?.studio || {};
  const val = (k) => (k in cs() ? cs()[k] : k === 'title' ? pre().title ?? cur.label : pre()[k === 'sub' ? 'subtitle' : k] ?? ''); // saved edit > qb.show(studio=...) preset > card title
  const fx = Object.create(fxBase, { C: { value: C }, title: { get: () => val('title') }, sub: { get: () => val('sub') }, note: { get: () => val('note') } });
  const ed = (cls, label, ph, get, set) => { // inline editable text: textContent only, Enter/Esc leave the field, pasted text is plain and single-line
    const e = h('div', { className: cls, role: 'textbox', ariaLabel: label, tabIndex: 0, spellcheck: false }); e.dataset.ph = ph;
    try { e.contentEditable = 'plaintext-only'; } catch { e.contentEditable = 'true'; }
    e.oninput = () => { if (!e.textContent.trim()) e.replaceChildren(); set(e.textContent); keep(); };
    e.onkeydown = (ev) => { ev.stopPropagation(); if (ev.key === 'Enter' || ev.key === 'Escape') { ev.preventDefault(); e.blur(); } };
    e.onpaste = (ev) => { ev.preventDefault(); document.execCommand('insertText', false, (ev.clipboardData.getData('text/plain') || '').replace(/\s*\n\s*/g, ' ')); };
    e.fill = () => { e.textContent = get(); }; return e;
  };
  const tt = ed('stu-t', 'Title', 'Title', () => val('title'), (t) => { cs().title = t; }), sb = ed('stu-s', 'Subtitle', 'Subtitle', () => val('sub'), (t) => { cs().sub = t; });
  const nt = ed('stu-n', 'Footnote', 'Footnote', () => val('note'), (t) => { cs().note = t; }), wm = ed('stu-w', 'Watermark', 'Watermark', () => G.wm, (t) => { G.wm = t.slice(0, 40); });
  const hd = h('div', { className: 'stu-hd' }, h('div', { className: 'stu-tt' }, tt, sb)), ft = h('div', { className: 'stu-ft' }, nt);
  const bodyEl = h('div', { className: 'stu-body' }), stage = h('div', { className: 'stu-stage' }, hd, bodyEl, ft, h('div', { className: 'stu-strip' }));
  const view = h('div', { className: 'stu-view' }, stage), dlg = h('dialog', { className: 'stu', ariaLabel: 'Studio mode', tabIndex: -1 });
  const lab = (t, el) => h('label', { className: 'stu-l' }, h('span', { textContent: t }), el);
  const sel = (label, map, v, on) => { const s = h('select', { ariaLabel: label, title: label }, ...Object.entries(map).map(([k, t]) => h('option', { value: k, textContent: t, selected: k === v }))); s.onchange = () => { on(s.value); dlg.focus(); }; return s; };
  const btn = (icon, label, fn, extra) => h('button', { className: 'ib', ariaLabel: label, title: label, onclick: fn, ...extra }, ic(icon));
  const place = () => { stage.dataset.pos = G.pos; (G.pos[0] === 't' ? hd : ft).append(wm); if (G.pos[1] === 'l') (G.pos[0] === 't' ? hd : ft).prepend(wm); };
  const size = () => { const s = fx.s(stage.clientWidth || REF); fx.w = stage.clientWidth || REF; stage.style.setProperty('--s', s); };
  const paint = () => { // colours come from the tokens of the chosen variant; the same values feed the Plotly / ECharts export
    const st = stage.style, p = fx.p; st.setProperty('--ar', ASP[G.asp]); st.setProperty('--bg', fx.bgc()); st.setProperty('--ch-bg', fx.bgc()); st.background = G.bg === 'clear' ? '' : fx.bgc();
    for (const [v, t] of [['--text', 'fg'], ['--dim', 'text'], ['--line', 'grid']]) st.setProperty(v, C(`${p}-${t}`));
    stage.dataset.bg = G.bg; stage.classList.toggle('strip', G.strip); place(); size();
  };
  const redraw = () => { paint(); api.theme?.(); };
  const show = (c) => { // (re)build the content: destroy the old renderer, mount a fresh one in a new host
    cancelAnimationFrame(raf); api.destroy?.(); cur = c; bodyEl.replaceChildren(); const plain = c.it.kind === 'plot'; // plots scale their layout fonts (fx.fig); every other kind is a CSS-scaled virtual canvas
    bodyEl.className = 'stu-body k-' + c.it.kind; host = h('div', { className: 'cb stu-fit' + (plain ? ' plain' : '') }); bodyEl.append(host); // k-<kind> + .cb: the card CSS for tables / metrics applies as in a card api = env.mount(c, host, fx);
    for (const e of [tt, sb, nt, wm]) e.fill(); mark(); dlg.setAttribute('aria-label', `Studio mode: ${c.label || c.it.kind}`);
  };
  // ---- navigation: Left/Right (PageUp/PageDown) = previous/next card in this tab, Up/Down = previous/next tab, Ctrl+Left/Right = across all tabs; order = opts.studio.seq, then Output order ----
  const status = h('div', { className: 'sr', role: 'status', ariaLive: 'polite' }), dots = h('span', { className: 'stu-dots', role: 'group', ariaLabel: 'Cards in this tab' });
  const grp = () => { const gs = env.groups(), i = gs.findIndex((x) => x.cards.includes(cur)); return { gs, i, g: gs[i] || { name: '', cards: [cur] } }; };
  const go = (c) => { if (c && c !== cur) { show(c); dlg.focus(); } };
  const step = (scope, d) => { const { gs, i, g } = grp(), all = gs.flatMap((x) => x.cards); go(scope === 'all' ? all[all.indexOf(cur) + d] : scope === 'tab' ? g.cards[g.cards.indexOf(cur) + d] : gs[i + d]?.cards[0]); };
  const mark = () => { const { gs, g } = grp(), lb = (c) => c.label || c.it.kind;
    dots.replaceChildren(...(gs.length > 1 ? [h('small', { className: 'stu-tab', textContent: g.name })] : []), ...g.cards.map((c, j) => h('button', { className: 'stu-dot', ariaLabel: `Card ${j + 1} of ${g.cards.length}: ${lb(c)}`, title: lb(c), ariaCurrent: String(c === cur), onclick: () => go(c) })));
    status.textContent = `${g.cards.indexOf(cur) + 1} of ${g.cards.length}: ${lb(cur)}`; };
  // ---- Play (explicit user action only): line / area / equity traces are drawn on left to right by clipping the Plotly scatter layers from a requestAnimationFrame loop (no data copies, no re-layout, so it records smoothly); ECharts replays its own animation ----
  let raf = 0;
  const layers = () => (host ? [...host.querySelectorAll('.scatterlayer')] : []);
  function play() {
    cancelAnimationFrame(raf); if (cur.it.kind === 'echarts') return api.theme?.();
    const L = layers(); if (!L.length) return toast('Play works for line, area and equity charts and for ECharts', 'info');
    const t0 = performance.now(), ease = EASE[G.ease], tick = (now) => { const t = Math.min(1, (now - t0) / G.dur), p = ease(t); L.forEach((l) => { l.style.clipPath = t >= 1 ? '' : `inset(0 ${((1 - p) * 100).toFixed(2)}% 0 0)`; }); if (t < 1) raf = requestAnimationFrame(tick); };
    tick(t0);
  }
  // ---- export: the stage content at 1080p / 4K of the chosen aspect (or SVG), title + subtitle + note + watermark baked in (fx.bake) ----
  const dims = (mult) => { const r = ASP[G.asp], sh = 1080 * mult; return r >= 1 ? [Math.round(sh * r), sh] : [sh, Math.round(sh / r)]; };
  async function exportImg(v) {
    if (!api.shot) return toast('Image export is for chart cards. For tables and metrics, record the screen (OBS)', 'info');
    const [fmt, mult] = { png: ['png', 1], '4k': ['png', 2], svg: ['svg', 1] }[v] || [], [w, hh] = dims(mult || 1), x = Object.create(fx, { bake: { value: true } });
    try { const u = await api.shot(fmt, w, hh, x); env.save(await (await fetch(u)).blob(), `${env.slug(val('title') || cur.it.title)}-${w}x${hh}.${fmt}`); toast(`Saved ${w}x${hh} ${fmt.toUpperCase()}`, 'ok'); } catch (e) { toast('Export failed: ' + e.message); }
  }
  const close = () => { cancelAnimationFrame(raf); clearTimeout(idle); clearTimeout(rt); ro.disconnect(); api.destroy?.(); if (document.fullscreenElement) document.exitFullscreen?.(); dlg.close(); dlg.remove(); opener?.isConnected && opener.focus?.(); };
  const full = () => (document.fullscreenElement ? document.exitFullscreen() : dlg.requestFullscreen?.().catch((e) => toast('Fullscreen blocked: ' + e.message)));
  const setClean = (on) => { clean = on; dlg.classList.toggle('clean', on); dlg.classList.remove('idle'); if (on) toast('Clean mode: press C to bring the controls back', 'info'); };
  const k = h('input', { type: 'range', min: 1, max: 2, step: 0.05, value: G.k, ariaLabel: 'Font scale', title: 'Font scale 1x to 2x' }), kv = h('output', { textContent: G.k.toFixed(2) + 'x' });
  k.oninput = () => { G.k = +k.value; kv.textContent = G.k.toFixed(2) + 'x'; keep(); redraw(); }; k.onchange = () => dlg.focus();
  const wmIn = h('input', { value: G.wm, maxLength: 40, ariaLabel: 'Watermark text', title: 'Watermark text (empty = none)' }); wmIn.oninput = () => { G.wm = wmIn.value; wm.fill(); keep(); api.theme?.(); };
  const strip = btn('slider', 'Brand strip (screen only)', () => { G.strip = !G.strip; strip.ariaPressed = String(G.strip); keep(); paint(); }, { ariaPressed: String(G.strip) });
  const bar = h('div', { className: 'stu-bar', role: 'toolbar', ariaLabel: 'Studio controls' },
    lab('Aspect', sel('Aspect ratio', Object.fromEntries(Object.keys(ASP).map((a) => [a, a])), G.asp, (v) => { G.asp = v; keep(); paint(); redraw(); })),
    lab('Background', sel('Background', BGS, G.bg, (v) => { G.bg = v; keep(); redraw(); })), lab('Font', h('span', { className: 'stu-k' }, k, kv)),
    lab('Watermark', h('span', { className: 'stu-k' }, wmIn, sel('Watermark position', POS, G.pos, (v) => { G.pos = v; keep(); place(); redraw(); }))),
    lab('Play', h('span', { className: 'stu-k' }, btn('play', 'Play: draw the line on (Space)', play), sel('Play duration', DUR, String(G.dur), (v) => { G.dur = +v; keep(); }), sel('Play easing', Object.fromEntries(Object.keys(EASE).map((x) => [x, x])), G.ease, (v) => { G.ease = v; keep(); }))),
    dots, h('span', { className: 'stu-sp' }), sel('Export image', { '': 'Export...', png: 'PNG 1080p', '4k': 'PNG 4K', svg: 'SVG' }, '', (v) => { if (v) exportImg(v); dlg.querySelector('[aria-label="Export image"]').value = ''; }), strip, btn('collapse', 'Clean mode, hides the controls (C)', () => setClean(true)), btn('expand', 'Fullscreen (F)', full), btn('x', 'Exit Studio (Esc)', close, { className: 'ib stu-x' }));
  dlg.append(bar, view, status, tbox);
  dlg.onkeydown = (e) => {
    if (e.metaKey || e.altKey || e.isComposing || /^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName) || e.target.closest?.('.k-table')) return; // a focused table keeps its own arrow keys
    const key = e.key, nav = { ArrowRight: ['tab', 1], ArrowLeft: ['tab', -1], PageDown: ['tab', 1], PageUp: ['tab', -1], ArrowDown: ['grp', 1], ArrowUp: ['grp', -1] }[key];
    if (nav && (!e.ctrlKey || /^Arrow(Left|Right)$/.test(key))) { e.preventDefault(); step(e.ctrlKey ? 'all' : nav[0], nav[1]); } else if (!e.ctrlKey && key.toLowerCase() === 'f') { e.preventDefault(); full(); } else if (!e.ctrlKey && key.toLowerCase() === 'c') { e.preventDefault(); setClean(!clean); } else if (key === ' ' && e.target.tagName !== 'BUTTON') { e.preventDefault(); play(); }
  };
  dlg.oncancel = (e) => { e.preventDefault(); close(); };
  dlg.onpointermove = () => { if (!clean) return; dlg.classList.remove('idle'); clearTimeout(idle); idle = setTimeout(() => dlg.classList.add('idle'), 2000); }; // clean mode: the cursor hides after 2 s idle
  document.body.append(dlg); dlg.showModal(); paint(); show(cur);
  ro = new ResizeObserver(() => { size(); clearTimeout(rt); if (cur.it.kind === 'plot') rt = setTimeout(() => api.theme?.(), 120); }); ro.observe(stage);
}
