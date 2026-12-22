// Regular expression -> epsilon-NFA (Thompson's construction) -> DFA (subset
// construction) -> minimal DFA (Moore partition refinement).
// Syntax: letters and digits, | * + ? and parentheses.
export function parse(src) {
  let i = 0;
  const alt = () => { let l = cat(); while (src[i] === '|') { i++; l = { op: '|', l, r: cat() }; } return l; };
  const cat = () => { let l = null; while (i < src.length && src[i] !== '|' && src[i] !== ')') { const n = rep(); l = l ? { op: '.', l, r: n } : n; } return l || { op: 'e' }; };
  const rep = () => { let a = atom(); while ('*+?'.includes(src[i] || ' ')) a = { op: src[i++], l: a }; return a; };
  const atom = () => {
    if (src[i] === '(') { i++; const a = alt(); if (src[i++] !== ')') throw new Error('missing )'); return a; }
    if (/[a-z0-9]/i.test(src[i] || '')) return { op: 'c', c: src[i++] };
    throw new Error(`unexpected ${src[i]}`);
  };
  const t = alt();
  if (i < src.length) throw new Error('unmatched )');
  return t;
}
/** Thompson NFA with a drawing: every fragment is laid out in a box (columns x, rows y). */
export function thompson(tree) {
  const pos = [], edges = [];
  const node = (x, y) => pos.push([x, y]) - 1;
  const add = (a, b, c, bend = 0) => edges.push({ a, b, c, bend });
  const size = (t) => {
    if (t.op === 'c' || t.op === 'e') return [1, 1];
    if (t.op === '.') { const [a, b] = [size(t.l), size(t.r)]; return [a[0] + b[0], Math.max(a[1], b[1])]; }
    if (t.op === '|') { const [a, b] = [size(t.l), size(t.r)]; return [Math.max(a[0], b[0]) + 2, a[1] + b[1]]; }
    const a = size(t.l); return [a[0] + 2, a[1] + 1.1];
  };
  // draw t between existing start state s and the returned end state
  const build = (t, s, x, y, endAt) => {
    const [w] = size(t), end = () => endAt ?? node(x + w, y);
    if (t.op === 'c' || t.op === 'e') { const e = end(); add(s, e, t.op === 'c' ? t.c : null); return e; }
    if (t.op === '.') { const m = build(t.l, s, x, y); return build(t.r, m, x + size(t.l)[0], y, endAt); }
    if (t.op === '|') {
      const [a, b] = [size(t.l), size(t.r)], ya = y - b[1] / 2, yb = y + a[1] / 2, xa = x + 1 + (w - 2 - a[0]) / 2, xb = x + 1 + (w - 2 - b[0]) / 2;
      const p = node(xa, ya), q = build(t.l, p, xa, ya), u = node(xb, yb), v = build(t.r, u, xb, yb), e = end();
      add(s, p, null); add(s, u, null); add(q, e, null); add(v, e, null); return e;
    }
    const h = size(t.l)[1], p = node(x + 1, y), q = build(t.l, p, x + 1, y), e = end();
    add(s, p, null); add(q, e, null);
    if (t.op !== '?') add(q, p, null, -(h / 2 + 0.35));
    if (t.op !== '+') add(s, e, null, h / 2 + 0.45);
    return e;
  };
  const start = node(0, 0), accept = build(tree, start, 0, 0);
  return { pos, edges, start, accept, size: size(tree) };
}
const closure = (nfa, set) => { const out = new Set(set), todo = [...set]; while (todo.length) { const q = todo.pop(); nfa.edges.forEach((e) => { if (e.a === q && e.c === null && !out.has(e.b)) { out.add(e.b); todo.push(e.b); } }); } return [...out].sort((a, b) => a - b); };
export const startSet = (nfa) => closure(nfa, [nfa.start]);
export const move = (nfa, set, c) => closure(nfa, nfa.edges.filter((e) => e.c === c && set.includes(e.a)).map((e) => e.b));
/** states: [{set, to: {symbol: index}, ok}]; the empty set (dead state) is left out. */
export function subset(nfa) {
  const sigma = [...new Set(nfa.edges.map((e) => e.c).filter((c) => c !== null))].sort();
  const states = [], index = new Map();
  const get = (set) => { const k = set.join(); if (!index.has(k)) { index.set(k, states.length); states.push({ set, to: {}, ok: set.includes(nfa.accept) }); } return index.get(k); };
  get(startSet(nfa));
  for (let i = 0; i < states.length && states.length < 400; i++) sigma.forEach((c) => { const t = move(nfa, states[i].set, c); if (t.length) states[i].to[c] = get(t); });
  return { sigma, states };
}
export function minimise({ sigma, states }) {
  let cls = states.map((s) => +s.ok), n = 0;
  for (;;) { // refine until no block splits; -1 stands for the dead state
    const keys = states.map((s, i) => [cls[i], ...sigma.map((c) => (c in s.to ? cls[s.to[c]] : -1))].join());
    const ids = [...new Set(keys)];
    cls = keys.map((k) => ids.indexOf(k));
    if (ids.length === n) break;
    n = ids.length;
  }
  const out = Array.from({ length: n }, (_, k) => { const s = states[cls.indexOf(k)]; return { set: s.set, ok: s.ok, to: Object.fromEntries(Object.entries(s.to).map(([c, t]) => [c, cls[t]])) }; });
  return { sigma, states: out, cls };
}

export default function (lab) {
  const s = lab.canvas({ height: 300, label: 'Thompson NFA of the regular expression with the currently active states highlighted' });
  const g = lab.canvas({ height: 250, label: 'Deterministic automaton from the subset construction with the current state highlighted' });
  let nfa, dfa, min, err = '';
  const field = (label, value, max, fn) => {
    const box = document.createElement('label'); box.className = 'lab__ctl';
    const cap = document.createElement('span'); cap.textContent = label;
    const input = document.createElement('input');
    Object.assign(input, { type: 'text', value, maxLength: max, spellcheck: false, autocomplete: 'off', autocapitalize: 'off' });
    input.addEventListener('input', () => { fn(); lab.redraw(); });
    box.append(cap, input); lab.controls.append(box);
    return input;
  };
  const ex = lab.select({ label: 'Example', options: [['(a|b)*abb', 'Ends in abb'], ['(a|b)*a(a|b)(a|b)', 'Third from the end is a'], ['(ab|ba)*', 'Pairs ab, ba'], ['a*b*', 'a*b*'], ['(a|b)*(aa|bb)', 'Ends in a double letter'], ['(aa|aaa)+', 'Two or more a']], value: '(a|b)*abb', onChange: (v) => { re.value = v; compile(); } });
  const re = field('Regular expression', '(a|b)*abb', 18, () => compile());
  const input = field('Input string', 'babbabb', 16, () => { at.input.max = input.value.length; at.value = input.value.length; });
  const at = lab.slider({ label: 'Symbols read', min: 0, max: 7, step: 1, value: 5, format: String });
  const small = lab.toggle({ label: 'Minimise the DFA' });
  const cur = lab.readout('Active NFA states'), count = lab.readout('Sizes'), ok = lab.readout('Verdict');
  function compile() { try { nfa = thompson(parse(re.value.replace(/\s/g, ''))); dfa = subset(nfa); min = minimise(dfa); err = ''; } catch (e) { err = e.message; } }
  compile();
  const mono = (cv, t, x, y, color, size = 14, w = 500) => { cv.font(size, w, '"JetBrains Mono Variable", Consolas, monospace'); cv.ctx.textAlign = 'center'; cv.ctx.textBaseline = 'middle'; cv.ctx.fillStyle = color; cv.ctx.fillText(t, x, y); };
  const label = (cv, t, x, y, color) => { cv.ctx.fillStyle = lab.colors.bg; const w = t.length * 8 + 4; cv.ctx.fillRect(x - w / 2, y - 8, w, 16); mono(cv, t, x, y, color, 13, 650); };
  const state = (cv, x, y, R, text, on, fin) => {
    const c = lab.colors, { ctx } = cv;
    ctx.lineWidth = 1.6; ctx.strokeStyle = on ? c.accent : c.ink2; ctx.fillStyle = on ? c.accent : c.bg;
    ctx.beginPath(); ctx.arc(x, y, R, 0, 7); ctx.fill(); ctx.stroke();
    if (fin) { ctx.beginPath(); ctx.arc(x, y, R + 3.5, 0, 7); ctx.stroke(); }
    if (text) cv.text(text, x, y + 0.5, { align: 'center', base: 'middle', size: 12, weight: 650, color: on ? c.bg : c.ink });
  };
  // quadratic curve from circle to circle with an arrowhead
  const curve = (cv, x1, y1, mx, my, x2, y2, R1, R2, color, width) => {
    const { ctx } = cv, u = Math.atan2(my - y1, mx - x1), v = Math.atan2(my - y2, mx - x2);
    const ax = x1 + R1 * Math.cos(u), ay = y1 + R1 * Math.sin(u), bx = x2 + (R2 + 2) * Math.cos(v), by = y2 + (R2 + 2) * Math.sin(v);
    ctx.strokeStyle = ctx.fillStyle = color; ctx.lineWidth = width;
    ctx.beginPath(); ctx.moveTo(ax, ay); ctx.quadraticCurveTo(mx, my, bx + 5 * Math.cos(v), by + 5 * Math.sin(v)); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(bx, by); ctx.lineTo(bx + 8 * Math.cos(v - 0.42), by + 8 * Math.sin(v - 0.42)); ctx.lineTo(bx + 8 * Math.cos(v + 0.42), by + 8 * Math.sin(v + 0.42)); ctx.closePath(); ctx.fill();
  };

  lab.draw(() => {
    const c = lab.colors;
    s.clear(); g.clear();
    if (err) { s.text(`Not a complete regular expression yet: ${err}`, 6, 60, { color: c.ink2 }); cur('–'); count('–'); ok('–'); return; }
    const w = [...input.value], n = Math.min(at.value, w.length);
    let set = startSet(nfa), before = null, q = 0;
    for (let i = 0; i < n; i++) { before = set; set = move(nfa, set, w[i]); q = q === null || !(w[i] in dfa.states[q].to) ? null : dfa.states[q].to[w[i]]; }
    // input
    const u = Math.min(24, s.w / 17), x0 = s.w / 2 - (w.length * u) / 2;
    w.forEach((ch, i) => { s.ctx.fillStyle = i < n ? lab.mix(c.bg, c.accent, 0.2) : c.surface; s.ctx.fillRect(x0 + i * u, 4, u - 2, 24); mono(s, ch, x0 + (i + 0.5) * u - 1, 17, i < n ? c.ink : c.ink2, 14, i === n - 1 ? 750 : 450); });
    // NFA
    const ys = nfa.pos.map((p) => p[1]), bends = nfa.edges.map((e) => nfa.pos[e.a][1] + e.bend);
    const lo = Math.min(...ys, ...bends), hi = Math.max(...ys, ...bends), cols = nfa.size[0];
    const dx = Math.min((s.w - 44) / cols, 86), dy = Math.min((s.h - 78) / Math.max(hi - lo, 0.5), 62), R = Math.min(12, dx * 0.3);
    const ox = (s.w - dx * cols) / 2, oy = 52 + (s.h - 78 - dy * (hi - lo)) / 2 - lo * dy, P = nfa.pos.map(([x, y]) => [ox + x * dx, oy + y * dy]);
    s.text('NFA', 2, 48, { weight: 650 });
    nfa.edges.forEach((e) => {
      const [x1, y1] = P[e.a], [x2, y2] = P[e.b], hot = before && e.c !== null && e.c === w[n - 1] && before.includes(e.a);
      const col = hot ? c.c2 : e.c === null ? c.ink3 : c.ink2;
      const my = e.bend ? (y1 + y2) / 2 + 2 * e.bend * dy : (y1 + y2) / 2;
      s.ctx.setLineDash(e.c === null ? [4, 4] : []);
      curve(s, x1, y1, (x1 + x2) / 2, my, x2, y2, R, e.b === nfa.accept ? R + 3 : R, col, hot ? 3 : 1.5);
      s.ctx.setLineDash([]);
      if (e.c !== null) label(s, e.c, (x1 + x2) / 2, (y1 + y2) / 2 - (dx < 40 ? 13 : 0), hot ? c.c2 : c.ink);
    });
    P.forEach(([x, y], i) => state(s, x, y, R, R >= 8.5 ? String(i) : '', set.includes(i), i === nfa.accept));
    s.text('dashed = ε-move', s.w - 2, 48, { align: 'right', color: c.ink2, size: 12.5 });
    // DFA as an arc diagram: forward arcs above the line, backward arcs below
    const D = small.value ? min : dfa, now = q === null ? null : small.value ? min.cls[q] : q, N = D.states.length;
    g.text(small.value ? 'Minimal DFA, starting at A' : 'DFA, starting at A', 2, 14, { weight: 650 });
    if (N > 16) g.text(`${N} states: too many to draw`, 2, 40, { color: c.ink2 });
    else {
      const sx = Math.min((g.w - 40) / Math.max(N - 1, 1), 110), gx = (g.w - sx * (N - 1)) / 2, gy = g.h / 2 + 4, r = Math.min(14, sx * 0.34);
      const name = (i) => String.fromCharCode(65 + i), arcs = new Map();
      D.states.forEach((st, i) => Object.entries(st.to).forEach(([ch, j]) => { const k = `${i},${j}`; arcs.set(k, [...(arcs.get(k) || []), ch]); }));
      const hmax = g.h / 2 - 34, tall = (d) => (d === 1 ? 18 : 62 + ((d - 2) / Math.max(N - 3, 1)) * (hmax - 62));
      arcs.forEach((chs, k) => {
        const [i, j] = k.split(',').map(Number), xi = gx + i * sx, xj = gx + j * sx, col = i === now ? c.ink : c.ink3, wd = i === now ? 2.4 : 1.4, t = chs.join(',');
        const pad = D.states[j].ok ? r + 3 : r;
        if (i === j) {
          g.ctx.strokeStyle = g.ctx.fillStyle = col; g.ctx.lineWidth = wd;
          g.ctx.beginPath(); g.ctx.arc(xi, gy - r - 9, 9, 0.75 * Math.PI, 2.2 * Math.PI); g.ctx.stroke();
          label(g, t, xi, gy - r - 29, col === c.ink ? c.ink : c.ink2); return;
        }
        const up = j > i ? -1 : 1, h = tall(Math.abs(i - j)) * up;
        curve(g, xi, gy, (xi + xj) / 2, gy + 2 * h, xj, gy, r, pad, col, wd);
        label(g, t, (xi + xj) / 2, gy + h, col === c.ink ? c.ink : c.ink2);
      });
      D.states.forEach((st, i) => state(g, gx + i * sx, gy, r, name(i), i === now, st.ok));
      g.text(now === null ? 'No transition: the string is already rejected' : `Now in ${name(now)}, which stands for NFA states {${dfa.states[q].set.join(', ')}}`, 2, g.h - 4, { color: c.ink2, size: g.w < 420 ? 12 : 13 });
    }
    cur(set.length ? `{${set.join(', ')}}` : 'none');
    count(`${P.length} NFA, ${dfa.states.length} DFA, ${min.states.length} minimal`);
    ok(`${set.includes(nfa.accept) ? 'accepts' : 'rejects'} "${w.slice(0, n).join('')}"`);
  });
}
