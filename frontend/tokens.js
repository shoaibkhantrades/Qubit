// Semantic colour tokens inside chart specs ("@gain", "@dim/30") -> concrete CSS colours. Pure module (no DOM): resolve() mutates the
// CLONED spec it is given (results.js figure()), so the original spec is kept for theme toggles, export, report and pop-out.
// Whitelist: @gain @loss @accent @amber @violet @dim @text @grid @bg, optional /NN = opacity in percent (0..100).
export const NAMES = ['gain', 'loss', 'accent', 'amber', 'violet', 'dim', 'text', 'grid', 'bg'];
// token -> CSS custom property per palette: charts sit on a dark panel in BOTH modes (`ch`, readable variants); `chl` = light print/export set.
export const MAP = {
  ch: { gain: 'ch-up', loss: 'ch-down', accent: 'ch-fast', amber: 'ch-slow', violet: 'ch-sup', dim: 'ch-text', text: 'ch-fg', grid: 'ch-grid', bg: 'ch-bg' },
  chl: { gain: 'chl-up', loss: 'chl-down', accent: 'chl-fast', amber: 'chl-slow', violet: 'chl-sup', dim: 'chl-text', text: 'chl-fg', grid: 'chl-grid', bg: 'chl-bg' },
};
const RE = /^@([a-z]+)(?:\/(\d{1,3}))?$/;
// keys whose values are data or labels, never colours (a category named "@mention" must survive); numeric arrays are skipped by length
const SKIP = new Set(['x', 'y', 'z', 'text', 'label', 'labels', 'name', 'hovertext', 'hovertemplate', 'texttemplate', 'customdata', 'ids', 'parents', 'values', 'ticktext', 'tickvals', 'categoryarray', 'bdata', 'legendgroup', 'meta']);

export function parseColor(c) { // '#rgb' | '#rrggbb' | '#rrggbbaa' | 'rgb(a)(r,g,b[,a])' -> [r, g, b, a] | null
  c = String(c).trim();
  let m = /^#([0-9a-f]{3,8})$/i.exec(c);
  if (m) { let x = m[1]; if (x.length === 3 || x.length === 4) x = [...x].map((d) => d + d).join(''); if (x.length !== 6 && x.length !== 8) return null; return [0, 2, 4].map((i) => parseInt(x.slice(i, i + 2), 16)).concat(x.length === 8 ? parseInt(x.slice(6), 16) / 255 : 1); }
  m = /^rgba?\(\s*([\d.]+)[ ,]+([\d.]+)[ ,]+([\d.]+)(?:\s*[,/]\s*([\d.]+%?))?\s*\)$/i.exec(c);
  if (m) return [+m[1], +m[2], +m[3], m[4] == null ? 1 : m[4].endsWith('%') ? parseFloat(m[4]) / 100 : +m[4]];
  return null;
}
export function withAlpha(c, pct) { // colour at pct% opacity as an rgba() string (Plotly does not read color-mix()); unparseable input is returned as is
  const p = parseColor(c); if (!p) return c;
  return `rgba(${Math.round(p[0])},${Math.round(p[1])},${Math.round(p[2])},${+(p[3] * Math.min(100, Math.max(0, pct)) / 100).toFixed(3)})`;
}
// read(cssVarName without the leading --) -> current computed colour. Unknown "@xyz": one console warning per name, falls back to @dim.
export function resolve(spec, read, warn = console.warn) {
  const seen = new Set(), one = (s) => {
    const m = RE.exec(s); if (!m) return s;
    let name = m[1]; if (!NAMES.includes(name)) { if (!seen.has(name)) { seen.add(name); warn(`qubit: unknown chart colour token "@${name}" (use ${NAMES.map((n) => '@' + n).join(' ')}), using @dim`); } name = 'dim'; }
    const col = read(name);
    return m[2] == null ? col : withAlpha(col, +m[2]);
  };
  const walk = (v) => {
    if (typeof v === 'string') return v.charCodeAt(0) === 64 ? one(v) : v;
    if (Array.isArray(v)) { if (v.length > 16 && typeof v[0] === 'number') return v; for (let i = 0; i < v.length; i++) v[i] = walk(v[i]); return v; } // long numeric arrays (data) are never scanned; [[0,"@loss"],[1,"@gain"]] colorscales are
    if (v && typeof v === 'object' && !ArrayBuffer.isView(v)) for (const k in v) if (!SKIP.has(k)) v[k] = walk(v[k]);
    return v;
  };
  return walk(spec);
}
