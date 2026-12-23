// Beta-reduction of untyped lambda terms, one redex at a time, with capture-avoiding substitution.
// Normal order contracts the leftmost-outermost redex; applicative order the leftmost-innermost one.
const V = (x) => ({ k: 'v', x }), L = (x, b) => ({ k: 'l', x, b }), A = (f, a) => ({ k: 'a', f, a });
export function parse(src) {
  const t = src.match(/[λ.()]|[a-z][0-9']*/g); let i = 0;
  const atom = () => { if (t[i] === '(') { i++; const e = expr(); i++; return e; } if (t[i] === 'λ') return expr(); return V(t[i++]); };
  const expr = () => {
    if (t[i] === 'λ') { const x = t[++i]; i += 2; return L(x, expr()); }
    let e = atom(); while (i < t.length && t[i] !== ')') e = A(e, atom()); return e;
  };
  return expr();
}
const free = (t) => (t.k === 'v' ? new Set([t.x]) : t.k === 'a' ? new Set([...free(t.f), ...free(t.a)]) : new Set([...free(t.b)].filter((y) => y !== t.x)));
export function subst(t, x, u) {
  if (t.k === 'v') return t.x === x ? u : t;
  if (t.k === 'a') return A(subst(t.f, x, u), subst(t.a, x, u));
  if (t.x === x) return t;
  const fu = free(u), fb = free(t.b);
  if (!fu.has(t.x) || !fb.has(x)) return L(t.x, subst(t.b, x, u));
  let y = t.x; while (fu.has(y) || fb.has(y)) y += "'"; // rename the binder so that it captures nothing
  return L(y, subst(subst(t.b, t.x, V(y)), x, u));
}
const isRedex = (t) => t.k === 'a' && t.f.k === 'l';
/** The redex that the strategy contracts next, or null at a normal form. */
export function next(t, outer) {
  if (t.k === 'v') return null;
  if (t.k === 'l') return next(t.b, outer);
  if (outer && isRedex(t)) return t;
  return next(t.f, outer) || next(t.a, outer) || (isRedex(t) ? t : null);
}
export const contract = (t, r) => (t === r ? subst(r.f.b, r.f.x, r.a) : t.k === 'l' ? L(t.x, contract(t.b, r)) : t.k === 'a' ? A(contract(t.f, r), contract(t.a, r)) : t);
export const show = (t) => (t.k === 'v' ? t.x : t.k === 'l' ? `λ${t.x}.${show(t.b)}` : `${t.f.k === 'l' ? `(${show(t.f)})` : show(t.f)} ${t.a.k === 'v' ? t.a.x : `(${show(t.a)})`}`);
export function numeral(t) { if (t.k !== 'l' || t.b.k !== 'l' || t.x === t.b.x) return null; let n = 0, b = t.b.b; while (b.k === 'a' && b.f.k === 'v' && b.f.x === t.x) { n++; b = b.a; } return b.k === 'v' && b.x === t.b.x ? n : null; }
const size = (t) => (t.k === 'v' ? 1 : t.k === 'l' ? 1 + size(t.b) : 1 + size(t.f) + size(t.a));
const TWO = '(λf.λx.f (f x))';
export const TERMS = {
  discard: ['Discard a loop: (λx.λy.x) z Ω', '(λx.λy.x) z ((λx.x x) (λx.x x))'],
  dup: ['Duplicate work: (λx.x x) (I I)', '(λx.x x) ((λy.y) (λz.z))'],
  capture: ['Variable capture: (λx.λy.x y) y', '(λx.λy.x y) y'],
  add: ['Church 2 + 1', `(λm.λn.λf.λx.m f (n f x)) ${TWO} (λf.λx.f x)`],
  mul: ['Church 2 × 2', `(λm.λn.λf.m (n f)) ${TWO} ${TWO}`],
  omega: ['Ω, which never stops', '(λx.x x) (λx.x x)'],
};
const LIMIT = 20;
// Substitution copies references; give every occurrence its own node so that one step contracts one redex.
const clone = (t) => (t.k === 'v' ? V(t.x) : t.k === 'l' ? L(t.x, clone(t.b)) : A(clone(t.f), clone(t.a)));
export function run(src, outer) { const out = [parse(src)]; let r; while (out.length <= LIMIT && (r = next(out[out.length - 1], outer))) out.push(clone(contract(out[out.length - 1], r))); return out; }

export default function (lab) {
  const s = lab.canvas({ aspect: 0.47, minHeight: 400, maxHeight: 420, label: 'Syntax tree of the current lambda term, with the next redex highlighted' });
  const term = lab.select({ label: 'Term', options: Object.entries(TERMS).map(([k, [t]]) => [k, t]), value: 'discard', onChange: reset });
  const strat = lab.select({ label: 'Strategy', options: [['n', 'Normal order (outermost first)'], ['a', 'Applicative order (innermost first)']], value: 'n', onChange: reset });
  const at = lab.slider({ label: 'Step', min: 0, max: 5, step: 1, value: 0, format: String });
  lab.button('Reduce once', () => { at.value = Math.min(at.value + 1, seq.length - 1); }, { primary: true });
  lab.button('Restart', () => { at.value = 0; });
  const r1 = lab.readout('Steps taken');
  const r2 = lab.readout('State');
  const r3 = lab.readout('Nodes in the tree');
  lab.legend([['c1', 'function being applied'], ['c2', 'argument to substitute'], ['accent', 'the application (@) reduced next']]);
  let seq;
  function reset() { seq = run(TERMS[term.value][1], strat.value === 'n'); at.input.max = seq.length - 1; at.value = 0; }
  reset();

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), t = seq[at.value], r = next(t, strat.value === 'n'), w = s.w;
    // The term as text, coloured by role and wrapped by hand.
    const runs = [];
    const emit = (u, col) => {
      if (u === r) { runs.push(['(', c.c1]); emit(u.f, c.c1); runs.push([') ', c.c1]); const p = u.a.k !== 'v'; if (p) runs.push(['(', c.c2]); emit(u.a, c.c2); if (p) runs.push([')', c.c2]); return; }
      if (u.k === 'v') runs.push([u.x, col]);
      else if (u.k === 'l') { runs.push([`λ${u.x}.`, col]); emit(u.b, col); }
      else { const pf = u.f.k === 'l', pa = u.a.k !== 'v'; if (pf) runs.push(['(', col]); emit(u.f, col); runs.push([pf ? ') ' : ' ', col]); if (pa) runs.push(['(', col]); emit(u.a, col); if (pa) runs.push([')', col]); }
    };
    emit(t, c.ink);
    const mono = '"JetBrains Mono", ui-monospace, Consolas, monospace', fs = w < 480 ? 14 : 16;
    ctx.font = `500 ${fs}px ${mono}`; ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
    let x = 4, y = 22;
    for (const [text, col] of runs) { const tw = ctx.measureText(text).width; if (x + tw > w - 4) { x = 18; y += fs * 1.45; } ctx.fillStyle = col; ctx.fillText(text, x, y); x += tw; }
    // The syntax tree: leaves evenly spaced, parents above the middle of their children.
    let leaf = 0, deep = 0; const pos = new Map();
    const place = (u, d) => { deep = Math.max(deep, d); let px; if (u.k === 'v') px = leaf++; else if (u.k === 'l') px = place(u.b, d + 1); else px = (place(u.f, d + 1) + place(u.a, d + 1)) / 2; pos.set(u, [px, d]); return px; };
    place(t, 0);
    const top = y + 34, dx = Math.min(64, (w - 40) / Math.max(leaf - 1, 1)), dy = Math.min(64, (s.h - top - 16) / Math.max(deep, 1)), x0 = (w - dx * (leaf - 1)) / 2;
    const P = (u) => { const [a, d] = pos.get(u); return [x0 + a * dx, top + d * dy]; };
    const edges = (u, col, wd) => { const [a, b] = P(u); [u.f, u.a, u.b].filter(Boolean).forEach((v) => { const cc = u === r ? (v === u.f ? c.c1 : c.c2) : col, ww = u === r || wd > 2 ? 2.6 : 1.4; const [p, q] = P(v); ctx.strokeStyle = cc; ctx.lineWidth = ww; ctx.beginPath(); ctx.moveTo(a, b); ctx.lineTo(p, q); ctx.stroke(); edges(v, cc, ww); }); };
    edges(t, c.line2, 1.4);
    const node = (u, col) => {
      const [a, b] = P(u), label = u.k === 'a' ? '@' : u.k === 'l' ? `λ${u.x}` : u.x, hot = u === r, rr = dx < 22 ? 9 : 12;
      ctx.beginPath(); ctx.arc(a, b, hot ? rr + 2 : rr, 0, 7); ctx.fillStyle = hot ? c.accent : c.bg; ctx.fill();
      s.text(label, a, b + 0.5, { align: 'center', base: 'middle', size: dx < 22 ? 13 : 15, weight: 600, color: hot ? c.bg : u.k === 'a' && col === c.ink ? c.ink3 : col });
      [u.f, u.a, u.b].filter(Boolean).forEach((v) => node(v, hot ? (v === u.f ? c.c1 : c.c2) : col));
    };
    node(t, c.ink);
    const num = r ? null : numeral(t);
    r1(at.value);
    r2(r ? (at.value === LIMIT ? 'stopped after 20 steps, no end in sight' : 'reducible') : `normal form${num === null ? '' : `, the numeral ${num}`}`);
    r3(size(t));
  });
}
