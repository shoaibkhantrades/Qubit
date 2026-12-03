// Qubit results viewer: cards, tabs, run history, virtual table, Plotly, sandboxed HTML. Mountable: mount(container, deps).
// deps = { token, C (token reader), ic (icon), menu, toast, runsel?, colsBtn? }. Nothing here hard-codes a colour; all text via textContent.
const h = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const OPS = { contains: 'contains', '=': '=', '!=': '!=', '>': '>', '>=': '>=', '<': '<', '<=': '<=', between: 'between', isnull: 'is null' };
const TONE = { gain: 'var(--gain)', loss: 'var(--loss)', accent: 'var(--accent)', amber: 'var(--amber)', violet: 'var(--violet)' };
const RM = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
const slug = (s) => String(s || 'qubit').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'qubit';
const nf = new Intl.NumberFormat(undefined, { maximumFractionDigits: 4 }), ni = new Intl.NumberFormat(undefined, { maximumFractionDigits: 0 });
const isNum = (d) => /^(Int|UInt|Float|Decimal)/.test(d), isFloat = (d) => /^(Float|Decimal)/.test(d);

export function mount(container, deps) {
  const { token, C, ic, menu, toast } = deps;
  const empty = [...container.childNodes];
  const rv = h('div', { className: 'rv' }), tabbar = h('div', { className: 'rtabs', role: 'tablist', hidden: true, ariaLabel: 'Output tabs' }), stack = h('div', { className: 'rstack' });
  rv.append(tabbar, stack);
  let cards = [], tab = null, cols = 1, viewRun = null, liveRun = null;
  const GET = (path) => fetch(path, { headers: { 'X-Qubit-Token': token } }).then((r) => { if (!r.ok) return r.json().catch(() => ({})).then((j) => { throw new Error(j.detail || j.error || r.statusText); }); return r; });
  const J = (path) => GET(path).then((r) => r.json());
  const save = (blob, name) => { const a = h('a', { href: URL.createObjectURL(blob), download: name }); a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1e4); };
  const copyText = (t) => navigator.clipboard.writeText(t).then(() => toast('Copied', 'ok'), () => toast('Clipboard blocked by the browser'));

  // ---- plot ----
  const palette = (p) => { const g = (n) => C(`${p}-${n}`); return { bg: g('bg'), grid: g('grid'), text: g('text'), up: g('up'), down: g('down'), way: [g('fast'), g('slow'), g('sup'), g('cb1'), g('cb2'), g('up'), g('down')] }; };
  function template(p) {
    const c = palette(p), ax = { gridcolor: c.grid, zerolinecolor: c.grid, linecolor: c.grid, tickcolor: c.grid, automargin: true };
    return { layout: { paper_bgcolor: c.bg, plot_bgcolor: c.bg, font: { color: c.text, family: C('ui'), size: 12 }, colorway: c.way, xaxis: ax, yaxis: ax,
      title: { font: { family: C('head'), color: c.text } }, legend: { bgcolor: 'rgba(0,0,0,0)' }, hoverlabel: { font: { family: C('mono') } },
      colorscale: { sequential: [[0, c.bg], [1, c.way[0]]], diverging: [[0, c.down], [0.5, c.grid], [1, c.up]] } },
      data: { candlestick: [{ increasing: { line: { color: c.up } }, decreasing: { line: { color: c.down } } }], ohlc: [{ increasing: { line: { color: c.up } }, decreasing: { line: { color: c.down } } }] } };
  }
  const figure = (spec, p, size) => ({ data: structuredClone(spec.data || []), layout: { margin: { l: 56, r: 24, t: 40, b: 44 }, ...structuredClone(spec.layout || {}), template: template(p), ...(size ? { width: size[0], height: size[1], autosize: false } : { autosize: true }) } });
  async function toImage(spec, p, fmt, w, hgt) { // renders offscreen so export size/palette do not depend on the card
    const d = h('div', { style: `position:fixed;left:-99999px;top:0;width:${w}px;height:${hgt}px` }); document.body.append(d);
    try { const f = figure(spec, p, [w, hgt]); await Plotly.newPlot(d, f.data, f.layout, { staticPlot: true }); return await Plotly.toImage(d, { format: fmt, width: w, height: hgt }); } finally { Plotly.purge(d); d.remove(); }
  }
  const dataURLBlob = (u) => fetch(u).then((r) => r.blob());

  // ---- renderers: (item, body, card) => { menu?, destroy?, theme? } ----
  const R = {
    text(it, body) { body.append(h('pre', { className: 'rtext', textContent: it.text })); return { menu: [['copy', 'Copy text', '', () => copyText(it.text)]] }; },
    metrics(it, body) {
      const g = h('div', { className: 'mgrid' });
      for (const m of it.metrics) {
        const v = typeof m.value === 'number' ? nf.format(m.value) : String(m.value ?? ''), d = m.delta;
        const dc = typeof d === 'number' ? (d > 0 ? 'var(--gain)' : d < 0 ? 'var(--loss)' : '') : '';
        const c = h('div', { className: 'metric' }, h('small', { textContent: m.label }), h('b', { textContent: v }));
        if (TONE[m.color]) c.querySelector('b').style.color = TONE[m.color];
        if (d != null) { const e = h('span', { textContent: typeof d === 'number' ? (d > 0 ? '+' : '') + nf.format(d) : String(d) }); if (dc) e.style.color = dc; c.append(e); }
        g.append(c);
      }
      body.append(g); return { menu: [['copy', 'Copy as JSON', '', () => copyText(JSON.stringify(Object.fromEntries(it.metrics.map((m) => [m.label, m.value])), null, 2))]] };
    },
    image(it, body, card) {
      const img = h('img', { alt: it.title || 'image', className: 'rimg' }); body.append(img); let url;
      GET(`${card.base}/item/${it.n}/data`).then((r) => r.blob()).then((b) => { url = URL.createObjectURL(b); img.src = url; }).catch((e) => body.append(h('p', { className: 'rerr', textContent: e.message })));
      return { destroy: () => url && URL.revokeObjectURL(url), menu: [['download', 'Download', '', async () => save(await (await GET(`${card.base}/item/${it.n}/data`)).blob(), `${slug(it.title)}.${it.file.split('.').pop()}`)]] };
    },
    html(it, body, card) {
      const f = h('iframe', { className: 'rhtml', title: it.title || 'HTML output' }); f.setAttribute('sandbox', 'allow-scripts'); // opaque origin: cannot read the token or call the API
      body.append(f); GET(`${card.base}/item/${it.n}/data`).then((r) => r.text()).then((t) => { f.srcdoc = t; }).catch((e) => body.append(h('p', { className: 'rerr', textContent: e.message })));
      return {};
    },
    plot(it, body, card) {
      if (!window.Plotly) { body.append(h('p', { className: 'rerr', textContent: 'Plotly is missing. Run: uv run qubit assets' })); return {}; }
      const gd = h('div', { className: 'rplot' }); body.append(gd); let spec, ro;
      const draw = () => { const f = figure(spec, 'ch'); return Plotly.react(gd, f.data, f.layout, { responsive: false, displaylogo: false, displayModeBar: 'hover', scrollZoom: true }); };
      J(`${card.base}/item/${it.n}/data`).then((s) => { spec = s; return draw(); }).then(() => { ro = new ResizeObserver(() => gd.clientWidth && Plotly.Plots.resize(gd)); ro.observe(gd); }).catch((e) => body.append(h('p', { className: 'rerr', textContent: e.message })));
      const exp = (name, p, fmt, w, hh, ext) => async () => { try { const u = await toImage(spec, p, fmt, w || gd.clientWidth, hh || gd.clientHeight); save(await dataURLBlob(u), `${slug(it.title)}${name}.${ext || fmt}`); } catch (e) { toast('Export failed: ' + e.message); } };
      return { destroy: () => { ro?.disconnect(); window.Plotly && Plotly.purge(gd); }, theme: () => spec && draw(),
        menu: [['download', 'PNG (as shown)', '', exp('', 'ch', 'png')], ['download', 'PNG 4K (3840x2160)', '', exp('-4k', 'ch', 'png', 3840, 2160)], ['download', 'SVG', '', exp('', 'ch', 'svg')],
          ['download', 'PNG light, for print', '', exp('-print', 'chl', 'png', 1600, 900)],
          ['copy', 'Copy image', '', async () => { try { const u = await toImage(spec, 'ch', 'png', gd.clientWidth, gd.clientHeight); await navigator.clipboard.write([new ClipboardItem({ 'image/png': await dataURLBlob(u) })]); toast('Image copied', 'ok'); } catch (e) { toast('Copy failed: ' + e.message); } }]] };
    },
    table(it, body, card) { return table(it, body, card); },
  };

  // ---- table: virtual grid, every page/sort/filter is a server request (polars scan_parquet) ----
  function table(it, body, card) {
    const RH = 24, PS = 200, OB = 6, url = `${card.base}/item/${it.n}`;
    const T = { cols: it.columns, total: it.rows, sort: [], filters: [], q: '', hidden: new Set(), w: new Map(it.columns.map((c) => [c.name, isNum(c.dtype) ? 110 : 160])), pages: new Map(), busy: new Set(), ver: 0, cur: { r: 0, c: 0 }, anchor: 0, neg: new Set() };
    const bar = h('div', { className: 'tbar' }), info = h('span', { className: 'tinfo', ariaLive: 'polite' });
    const search = h('input', { type: 'search', placeholder: 'Search all columns', ariaLabel: 'Search table', className: 'tsearch', spellcheck: false });
    const bcols = h('button', { className: 'ib', ariaLabel: 'Show or hide columns', title: 'Columns' }, ic('cols')), bcsv = h('button', { className: 'ib', ariaLabel: 'Export CSV', title: 'Export CSV (filter and sort applied)' }, ic('download'));
    bar.append(search, info, bcols, bcsv);
    const sc = h('div', { className: 'tscroll', tabIndex: 0, role: 'grid', ariaLabel: it.title || 'Table' }), hd = h('div', { className: 'thead', role: 'row' }), sizer = h('div', { className: 'tsizer' }), rows = h('div', { className: 'trows' });
    sizer.append(rows); sc.append(hd, sizer); body.append(bar, sc);
    const vis = () => T.cols.map((c, i) => ({ ...c, i })).filter((c) => !T.hidden.has(c.name)), W = (c) => T.w.get(c.name);
    const qs = () => `sort=${encodeURIComponent(JSON.stringify(T.sort))}&filter=${encodeURIComponent(JSON.stringify(T.filters))}&q=${encodeURIComponent(T.q)}`;
    const fmt = (c, v) => v == null ? null : typeof v === 'number' ? (isFloat(c.dtype) ? nf.format(v) : ni.format(v)) : String(v);
    function head() {
      hd.replaceChildren(); let x = 0;
      for (const c of vis()) {
        const s = T.sort.findIndex((e) => e.col === c.name), f = T.filters.some((e) => e.col === c.name);
        const cell = h('div', { className: 'th' + (isNum(c.dtype) ? ' num' : ''), role: 'columnheader', tabIndex: -1, style: `width:${W(c)}px` });
        cell.setAttribute('aria-sort', s < 0 ? 'none' : T.sort[s].desc ? 'descending' : 'ascending');
        const lab = h('span', { className: 'tl', textContent: c.name, title: `${c.name} (${c.dtype})` });
        const ind = h('i', { className: 'tsort' + (s < 0 ? '' : T.sort[s].desc ? ' desc' : ' asc'), textContent: s >= 0 && T.sort.length > 1 ? s + 1 : '' });
        const fb = h('button', { className: 'tf' + (f ? ' on' : ''), ariaLabel: `Filter and stats for ${c.name}`, title: 'Filter / stats' }, ic('filter'));
        const rz = h('span', { className: 'trz', role: 'separator', ariaLabel: `Resize ${c.name}` });
        lab.onclick = ind.onclick = (e) => sortBy(c.name, e.shiftKey);
        fb.onclick = (e) => { e.stopPropagation(); pop(c, cell); };
        rz.onpointerdown = (e) => { e.preventDefault(); e.stopPropagation(); rz.setPointerCapture(e.pointerId); const x0 = e.clientX, w0 = W(c); rz.onpointermove = (m) => { T.w.set(c.name, Math.max(50, w0 + m.clientX - x0)); cell.style.width = W(c) + 'px'; layout(); draw(); }; rz.onpointerup = () => { rz.onpointermove = null; }; };
        cell.append(lab, ind, fb, rz); hd.append(cell); x += W(c);
      }
      hd.style.width = x + 'px';
    }
    const layout = () => { const w = vis().reduce((a, c) => a + W(c), 0); sizer.style.width = w + 'px'; sizer.style.height = T.total * RH + 'px'; hd.style.width = w + 'px'; };
    function sortBy(col, multi) {
      const i = T.sort.findIndex((e) => e.col === col), cur = i < 0 ? null : T.sort[i];
      const nxt = !cur ? { col, desc: false } : !cur.desc ? { col, desc: true } : null;
      T.sort = multi ? (nxt ? (cur ? T.sort.map((e) => (e === cur ? nxt : e)) : [...T.sort, nxt]) : T.sort.filter((e) => e !== cur)) : (nxt ? [nxt] : []);
      reload();
    }
    async function page(p, ver) {
      if (T.pages.has(p) || T.busy.has(p)) return; T.busy.add(p);
      try {
        const r = await J(`${url}/rows?offset=${p * PS}&limit=${PS}&${qs()}`);
        if (ver !== T.ver) return;
        T.pages.set(p, r.rows); if (T.total !== r.total) { T.total = r.total; layout(); }
        r.rows.forEach((row) => row.forEach((v, i) => { if (typeof v === 'number' && v < 0) T.neg.add(T.cols[i].name); })); draw(); info.textContent = `${ni.format(T.total)} of ${ni.format(it.rows)} rows`;
      } catch (e) { if (ver === T.ver) toast(e.message); } finally { T.busy.delete(p); }
    }
    function reload() { T.ver++; T.pages.clear(); T.busy.clear(); sc.scrollTop = 0; head(); page(0, T.ver); draw(); }
    const rowAt = (r) => T.pages.get(Math.floor(r / PS))?.[r % PS];
    function draw() {
      const first = Math.max(0, Math.floor(sc.scrollTop / RH) - OB), last = Math.min(T.total - 1, Math.ceil((sc.scrollTop + sc.clientHeight) / RH) + OB), v = vis();
      for (let p = Math.floor(first / PS); p <= Math.floor(Math.max(last, 0) / PS); p++) page(p, T.ver);
      rows.style.transform = `translateY(${first * RH}px)`; const frag = document.createDocumentFragment();
      for (let r = first; r <= last; r++) {
        const d = rowAt(r), tr = h('div', { className: 'tr' + (r % 2 ? ' odd' : '') + (inSel(r) ? ' sel' : ''), role: 'row' });
        tr.setAttribute('aria-rowindex', r + 2); tr.dataset.r = r;
        v.forEach((c, k) => {
          const val = d ? d[c.i] : undefined, s = d ? fmt(c, val) : '', td = h('div', { className: 'td' + (isNum(c.dtype) ? ' num' : '') + (val == null && d ? ' nul' : '') + (r === T.cur.r && k === T.cur.c ? ' cur' : ''), role: 'gridcell', style: `width:${W(c)}px`, textContent: val == null && d ? 'null' : s });
          td.dataset.c = k; if (isFloat(c.dtype) && T.neg.has(c.name) && typeof val === 'number' && val !== 0) td.style.color = val > 0 ? 'var(--gain)' : 'var(--loss)';
          tr.append(td);
        });
        frag.append(tr);
      }
      rows.replaceChildren(frag);
    }
    const inSel = (r) => r >= Math.min(T.anchor, T.cur.r) && r <= Math.max(T.anchor, T.cur.r) && T.anchor !== T.cur.r;
    const cellText = (r, k) => { const c = vis()[k], v = rowAt(r)?.[c.i]; return v == null ? '' : String(v); };
    const rowText = (r) => vis().map((_, k) => cellText(r, k)).join('\t');
    const selText = () => { const a = Math.min(T.anchor, T.cur.r), b = Math.max(T.anchor, T.cur.r); return a === b ? cellText(T.cur.r, T.cur.c) : Array.from({ length: b - a + 1 }, (_, i) => rowText(a + i)).join('\n'); };
    function move(r, k, ext) {
      T.cur = { r: Math.min(Math.max(r, 0), T.total - 1), c: Math.min(Math.max(k, 0), vis().length - 1) }; if (!ext) T.anchor = T.cur.r;
      const top = T.cur.r * RH; if (top < sc.scrollTop) sc.scrollTop = top; else if (top + RH > sc.scrollTop + sc.clientHeight - RH) sc.scrollTop = top + 2 * RH - sc.clientHeight; draw();
    }
    sc.onscroll = () => requestAnimationFrame(draw);
    sc.onclick = (e) => { const td = e.target.closest('.td'); if (!td) return; const r = +td.parentNode.dataset.r; move(r, +td.dataset.c, e.shiftKey); sc.focus(); };
    sc.onkeydown = (e) => {
      const pg = Math.floor(sc.clientHeight / RH) - 1, { r, c } = T.cur, k = { ArrowDown: [r + 1, c], ArrowUp: [r - 1, c], ArrowRight: [r, c + 1], ArrowLeft: [r, c - 1], PageDown: [r + pg, c], PageUp: [r - pg, c], Home: [e.ctrlKey ? 0 : r, 0], End: [e.ctrlKey ? T.total - 1 : r, 1e9] }[e.key];
      if (k) { e.preventDefault(); move(k[0], k[1], e.shiftKey && !/Right|Left|Home|End/.test(e.key)); } else if ((e.ctrlKey || e.metaKey) && e.key === 'c') { e.preventDefault(); copyText(selText()); }
    };
    sc.oncontextmenu = (e) => {
      const td = e.target.closest('.td'); if (!td) return; e.preventDefault(); const r = +td.parentNode.dataset.r, k = +td.dataset.c; if (!inSel(r)) move(r, k); const c = vis()[k], v = rowAt(r)?.[c.i];
      menu(e.clientX, e.clientY, [['copy', 'Copy cell', '', () => copyText(cellText(r, k))], ['copy', 'Copy row', '', () => copyText(rowText(r))], ['copy', 'Copy selection', 'Mod+C', () => copyText(selText())], null,
        ['filter', 'Filter to this value', '', () => { T.filters = [...T.filters.filter((f) => f.col !== c.name), v == null ? { col: c.name, op: 'isnull', value: null } : { col: c.name, op: '=', value: isNum(c.dtype) ? v : String(v) }]; reload(); }],
        ['x', 'Hide column', '', () => { T.hidden.add(c.name); head(); layout(); draw(); }]]);
    };
    let st; search.oninput = () => { clearTimeout(st); st = setTimeout(() => { T.q = search.value.trim(); reload(); }, 250); };
    bcols.onclick = () => { const r = bcols.getBoundingClientRect(); menu(r.left, r.bottom + 2, T.cols.map((c) => [T.hidden.has(c.name) ? 'x' : 'check', c.name, '', () => { T.hidden.has(c.name) ? T.hidden.delete(c.name) : T.hidden.add(c.name); head(); layout(); draw(); }])); };
    bcsv.onclick = async () => { try { save(await (await GET(`${url}/csv?${qs()}`)).blob(), `${slug(it.title)}.csv`); } catch (e) { toast('CSV export failed: ' + e.message); } };
    function pop(c, anchor) { // filter + stats popover
      body.querySelector('.tpop')?.remove(); const cur = T.filters.find((f) => f.col === c.name);
      const op = h('select', { ariaLabel: 'Filter operator' }), v1 = h('input', { ariaLabel: 'Filter value', spellcheck: false }), v2 = h('input', { ariaLabel: 'Upper value', spellcheck: false }), stat = h('div', { className: 'tstat', textContent: 'Loading stats...' });
      for (const [k, l] of Object.entries(OPS)) op.append(h('option', { value: k, textContent: l }));
      if (cur) { op.value = cur.op; if (cur.op === 'between') [v1.value, v2.value] = cur.value; else v1.value = cur.value ?? ''; }
      const sync = () => { v2.hidden = op.value !== 'between'; v1.hidden = op.value === 'isnull'; }; op.onchange = sync; sync();
      const apply = () => { const o = op.value, n = isNum(c.dtype), cast = (x) => (n && x !== '' && !isNaN(+x) ? +x : x); T.filters = T.filters.filter((f) => f.col !== c.name); if (o === 'isnull') T.filters.push({ col: c.name, op: o, value: null }); else if (v1.value !== '') T.filters.push({ col: c.name, op: o, value: o === 'between' ? [cast(v1.value), cast(v2.value)] : cast(v1.value) }); p.remove(); reload(); };
      const p = h('div', { className: 'tpop', role: 'dialog', ariaLabel: `Filter ${c.name}` }, h('b', { textContent: c.name }), stat, op, v1, v2,
        h('div', { className: 'btns' }, h('button', { className: 'btn', textContent: 'Clear', onclick: () => { T.filters = T.filters.filter((f) => f.col !== c.name); p.remove(); reload(); } }), h('button', { className: 'btn', textContent: 'Hide', onclick: () => { T.hidden.add(c.name); p.remove(); head(); layout(); draw(); } }), h('button', { className: 'btn', textContent: 'Apply', onclick: apply })));
      p.onkeydown = (e) => { if (e.key === 'Enter') apply(); if (e.key === 'Escape') { p.remove(); sc.focus(); } };
      body.append(p); p.style.left = Math.max(0, Math.min(anchor.getBoundingClientRect().left - body.getBoundingClientRect().left, body.clientWidth - 232)) + 'px'; v1.focus();
      J(`${url}/stats?col=${encodeURIComponent(c.name)}&filter=${encodeURIComponent(JSON.stringify(T.filters.filter((f) => f.col !== c.name)))}&q=${encodeURIComponent(T.q)}`).then((s) => { stat.replaceChildren(...Object.entries(s).filter(([, x]) => x != null).map(([k, x]) => h('span', {}, h('small', { textContent: k }), h('code', { textContent: typeof x === 'number' ? nf.format(x) : String(x) })))); }).catch((e) => { stat.textContent = e.message; });
    }
    new ResizeObserver(draw).observe(sc); head(); layout(); page(0, T.ver); info.textContent = `${ni.format(it.rows)} rows`;
    return { menu: [['download', 'Export CSV', '', () => bcsv.click()], ['copy', 'Copy selection', 'Mod+C', () => copyText(selText())]] };
  }

  // ---- cards, tabs, run state ----
  const tabOf = (it) => it.tab || 'Main';
  function card(it) {
    const body = h('div', { className: 'cb' }), c = { it, base: `/api/run/${viewRun}`, body };
    const exp = h('button', { className: 'ib', ariaLabel: 'Fullscreen card', title: 'Fullscreen card', ariaPressed: 'false' }, ic('expand')), col = h('button', { className: 'ib', ariaLabel: 'Collapse card', title: 'Collapse', ariaExpanded: 'true' }, ic('collapse')), mn = h('button', { className: 'ib', ariaLabel: 'Card menu', title: 'Menu' }, ic('dots'));
    c.el = h('section', { className: 'card k-' + it.kind, ariaLabel: it.title || it.kind }, h('header', { className: 'ch' }, h('span', { className: 'ct', textContent: it.title || '' }), h('small', { className: 'ck', textContent: it.kind }), col, exp, mn), body);
    if (it.opts?.height) c.el.style.setProperty('--h', Math.min(2000, Math.max(120, +it.opts.height | 0)) + 'px');
    col.onclick = () => { const o = c.el.classList.toggle('collapsed'); col.ariaExpanded = String(!o); col.title = col.ariaLabel = o ? 'Expand' : 'Collapse'; };
    exp.onclick = () => { const f = c.el.classList.toggle('cfull'); exp.replaceChildren(ic(f ? 'shrink' : 'expand')); exp.ariaPressed = String(f); };
    c.api = {};
    try { c.api = R[it.kind]?.(it, body, c) || {}; } catch (e) { body.append(h('p', { className: 'rerr', textContent: `Cannot render ${it.kind}: ${e.message}` })); }
    mn.onclick = () => { const r = mn.getBoundingClientRect(); menu(r.right - 190, r.bottom + 2, [...(c.api.menu || []), ...(c.api.menu ? [null] : []), ['copy', 'Copy item JSON', '', () => copyText(JSON.stringify(it, null, 2))]]); };
    return c;
  }
  function render() {
    const names = [...new Set(cards.map((c) => tabOf(c.it)))], multi = names.length > 1 || cards.some((c) => c.it.tab);
    if (!names.includes(tab)) tab = names[0] ?? null;
    tabbar.hidden = !multi; tabbar.replaceChildren(...(multi ? names.map((n) => { const b = h('button', { className: 'rtab', role: 'tab', textContent: n, ariaSelected: String(n === tab) }); b.onclick = () => { tab = n; render(); }; return b; }) : []));
    for (const c of cards) c.el.hidden = multi && tabOf(c.it) !== tab;
  }
  function add(it) {
    if (it.kind === 'clear') return clear();
    if (rv.parentNode !== container) container.replaceChildren(rv);
    const key = (c) => (it.id != null && c.it.id === it.id);
    const i = cards.findIndex(key), nc = card(it);
    if (i >= 0) { const old = cards[i], was = old.el.classList.contains('collapsed'); old.api.destroy?.(); old.el.replaceWith(nc.el); if (was) nc.el.classList.add('collapsed'); cards[i] = nc; } else { cards.push(nc); stack.append(nc.el); }
    render(); if (i < 0) nc.el.scrollIntoView({ block: 'nearest', behavior: 'auto' });
  }
  function clear() { cards.forEach((c) => c.api.destroy?.()); cards = []; stack.replaceChildren(); tab = null; tabbar.hidden = true; container.replaceChildren(...empty); }
  const setCols = (n) => { cols = n; stack.style.setProperty('--cols', n); if (deps.colsBtn) deps.colsBtn.ariaPressed = String(n === 2); };
  if (deps.colsBtn) deps.colsBtn.onclick = () => setCols(cols === 1 ? 2 : 1);
  setCols(1);

  // ---- run history ----
  async function refreshRuns() {
    const sel = deps.runsel; if (!sel) return;
    try {
      const runs = await J('/api/runs'); sel.hidden = !runs.length; sel.replaceChildren(...runs.map((m) => h('option', { value: m.id, textContent: `#${m.id} ${m.path.split('/').pop()} ${(m.started || '').slice(11, 16)}` }))); if (viewRun) sel.value = viewRun;
    } catch { /* history is optional */ }
  }
  async function load(id) {
    const r = await J(`/api/run/${id}/items`); viewRun = id; clear(); r.items.forEach(add);
  }
  if (deps.runsel) deps.runsel.onchange = () => load(deps.runsel.value).catch((e) => toast(e.message));
  return {
    add: (it) => { if (viewRun === liveRun) add(it); }, clear: () => { if (viewRun === liveRun) clear(); },
    runStarted(id) { liveRun = viewRun = id; clear(); refreshRuns().then(() => { if (deps.runsel) deps.runsel.value = id; }); },
    runEnded: refreshRuns, theme: () => cards.forEach((c) => c.api.theme?.()), refreshRuns,
    destroy() { cards.forEach((c) => c.api.destroy?.()); rv.remove(); },
  };
}
