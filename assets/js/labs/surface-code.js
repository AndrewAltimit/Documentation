// Rotated surface code of distance d, bit-flip (X) errors only, perfect syndrome measurement.
// Z checks sit on alternate faces; an X error flips the one or two Z checks it touches.
// Decoding is exact minimum-weight perfect matching of the flipped checks to each other or to the
// top/bottom boundary. The run fails if error + correction flips the logical Z (odd parity on row 0).
function build(d) {
  const faces = [], id = new Map(), other = [];
  for (let r = -1; r < d; r++) for (let c = -1; c < d; c++) {
    const z = (r + c + 2) % 2 === 0, side = c < 0 || c === d - 1, cap = r < 0 || r === d - 1;
    if ((side && cap) || (z && cap) || (!z && side)) continue;
    if (z) { id.set(`${r},${c}`, faces.length); faces.push([r, c]); } else other.push([r, c]);
  }
  // Each data qubit is an edge between two Z checks, or between a check and the boundary (-1).
  const touch = [], adj = faces.map(() => []), edge = faces.map(() => []);
  for (let r = 0; r < d; r++) for (let c = 0; c < d; c++) {
    const q = r * d + c, f = [[r - 1, c - 1], [r - 1, c], [r, c - 1], [r, c]].map((k) => id.get(k.join())).filter((k) => k != null);
    touch.push(f);
    if (f.length === 2) { adj[f[0]].push([f[1], q]); adj[f[1]].push([f[0], q]); } else edge[f[0]].push(q);
  }
  const path = [], out = [];                        // qubits on a shortest path to each check, and to the boundary
  faces.forEach((_, a) => {
    const row = Array(faces.length).fill(null); row[a] = [];
    for (let queue = [a], i = 0; i < queue.length; i++) for (const [b, q] of adj[queue[i]]) if (!row[b]) { row[b] = [...row[queue[i]], q]; queue.push(b); }
    path.push(row);
    let best = null;
    row.forEach((p, b) => { if (edge[b].length && (!best || p.length + 1 < best.length)) best = [...p, edge[b][0]]; });
    out.push(best);
  });
  return { d, faces, other, touch, path, out };
}
function syndrome(code, err) { const s = new Uint8Array(code.faces.length); err.forEach((e, q) => { if (e) for (const f of code.touch[q]) s[f] ^= 1; }); return s; }
/** Exact minimum-weight matching: dynamic programming inside clusters that could profitably pair up. */
function decode(code, err) {
  const hot = [...syndrome(code, err).entries()].filter((x) => x[1]).map((x) => x[0]), fix = [], seen = new Set();
  const cost = (a, b) => code.path[a][b].length, rim = (a) => code.out[a].length;
  for (const h of hot) {
    if (seen.has(h)) continue;
    const g = [h]; seen.add(h);
    for (let i = 0; i < g.length; i++) for (const k of hot) if (!seen.has(k) && cost(g[i], k) < rim(g[i]) + rim(k)) { seen.add(k); g.push(k); }
    const memo = new Map([[0, [0, null]]]);
    const solve = (mask) => {
      const hit = memo.get(mask);
      if (hit) return hit[0];
      const i = 31 - Math.clz32(mask), rest = mask ^ (1 << i);
      let best = [solve(rest) + rim(g[i]), [i, -1]];
      for (let j = 0; j < i; j++) if (rest & (1 << j) && cost(g[i], g[j]) < rim(g[i]) + rim(g[j])) { const w = solve(rest ^ (1 << j)) + cost(g[i], g[j]); if (w < best[0]) best = [w, [i, j]]; }
      memo.set(mask, best);
      return best[0];
    };
    let m = 2 ** g.length - 1;
    solve(m);
    while (m) { const [, [i, j]] = memo.get(m); fix.push(j < 0 ? code.out[g[i]] : code.path[g[i]][g[j]]); m ^= (1 << i) | (j < 0 ? 0 : 1 << j); }
  }
  let flip = 0;
  for (let c = 0; c < code.d; c++) flip ^= err[c];
  fix.forEach((p) => p.forEach((q) => { if (q < code.d) flip ^= 1; }));
  return { hot, fix, failed: flip === 1 };
}
const CODES = { 3: build(3), 5: build(5), 7: build(7) };
const RATES = [0.02, 0.03, 0.045, 0.06, 0.08, 0.1, 0.12, 0.15, 0.18], SHOTS = 12000;

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.95, minHeight: 300, maxHeight: 400, drag: false, label: 'Surface code patch: data qubits on a grid, with checks between them that light up next to errors' });
  const g = lab.canvas({ parent: right, aspect: 0.95, minHeight: 300, maxHeight: 400, label: 'Logical error rate against physical error rate for distances 3, 5 and 7; the curves cross near ten percent' });
  const dist = lab.select({ label: 'Code distance', options: [['3', 'd = 3'], ['5', 'd = 5'], ['7', 'd = 7']], value: '5', onChange: preset });
  const rate = lab.slider({ label: 'Error rate p', min: 0.01, max: 0.18, step: 0.01, value: 0.08, format: (v) => `${(100 * v).toFixed(0)}%` });
  const rnd = lab.rng(11);
  let err;
  function preset() { const d = +dist.value; err = new Uint8Array(d * d); if (d > 3) { err[d + 2] = 1; err[2 * d + 2] = 1; } else err[4] = 1; }
  lab.button('Random errors', () => { err = err.map(() => (rnd() < rate.value ? 1 : 0)); }, { primary: true });
  lab.button('Clear', () => { err = err.map(() => 0); });
  lab.legend([['c5', 'X error'], ['c2', 'Flipped check'], ['c1', 'Correction chosen by the decoder']]);
  const outErr = lab.readout('Errors'), outHot = lab.readout('Flipped checks'), outFix = lab.readout('Correction size'), outRes = lab.readout('Logical qubit');
  preset();

  const tally = [3, 5, 7].flatMap((d) => RATES.map((p) => ({ d, p, n: 0, bad: 0 })));
  function sample(cell, k) {
    const code = CODES[cell.d], e = new Uint8Array(cell.d ** 2);
    for (let i = 0; i < k; i++) { for (let q = 0; q < e.length; q++) e[q] = rnd() < cell.p ? 1 : 0; cell.bad += decode(code, e).failed; cell.n += 1; }
  }
  tally.forEach((c) => sample(c, 150));

  const geo = () => { const d = +dist.value, u = Math.min(s.w, s.h) / (d + 1.1); return { d, u, X: (c) => s.w / 2 + (c - (d - 1) / 2) * u, Y: (r) => s.h / 2 + (r - (d - 1) / 2) * u }; };
  s.pointer({ onDown(x, y) {
    const { d, u, X, Y } = geo(), c = Math.round((x - X(0)) / u), r = Math.round((y - Y(0)) / u);
    if (c < 0 || r < 0 || c >= d || r >= d) return false;
    err[r * d + c] ^= 1;
    return true;
  } });

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), { d, u, X, Y } = geo(), code = CODES[d], res = decode(code, err);
    const face = ([r, k], fill, alpha) => {
      ctx.beginPath();
      if (r < 0) ctx.arc(X(k + 0.5), Y(0), u / 2, Math.PI, 0);
      else if (r === d - 1) ctx.arc(X(k + 0.5), Y(r), u / 2, 0, Math.PI);
      else if (k < 0) ctx.arc(X(0), Y(r + 0.5), u / 2, Math.PI / 2, 1.5 * Math.PI);
      else if (k === d - 1) ctx.arc(X(k), Y(r + 0.5), u / 2, 1.5 * Math.PI, Math.PI / 2);
      else ctx.rect(X(k), Y(r), u, u);
      ctx.closePath(); ctx.globalAlpha = alpha; ctx.fillStyle = fill; ctx.fill(); ctx.globalAlpha = 1;
      ctx.strokeStyle = c.line2; ctx.lineWidth = 1; ctx.stroke();
    };
    const mid = ([r, k]) => [k < 0 ? X(-0.22) : k === d - 1 ? X(k + 0.22) : X(k + 0.5), Y(r + 0.5)];
    code.other.forEach((f) => face(f, c.ink3, 0.1));
    code.faces.forEach((f, i) => face(f, c.c2, res.hot.includes(i) ? 0.75 : 0.14));
    code.faces.forEach((f, i) => { const [x, y] = mid(f); s.text(res.hot.includes(i) ? '−1' : 'Z', x, y, { align: 'center', base: 'middle', size: 13, weight: res.hot.includes(i) ? 700 : 400, color: res.hot.includes(i) ? c.ink : c.ink2 }); });
    const fixed = new Set(res.fix.flat()), R = Math.min(u * 0.2, 13);
    err.forEach((e, q) => {
      const x = X(q % d), y = Y(Math.floor(q / d));
      if (fixed.has(q)) { ctx.beginPath(); ctx.arc(x, y, R + 6, 0, 7); ctx.strokeStyle = c.c1; ctx.lineWidth = 4; ctx.stroke(); }
      s.dot(x, y, R, e ? c.c5 : c.ink3);
      if (e) s.text('X', x, y + 0.5, { align: 'center', base: 'middle', size: Math.max(12, R), weight: 700, color: c.bg });
    });
    g.clear();
    const lo = 3e-4;
    const p = g.plot({ x: [0, 0.18], y: [lo, 1], log: 'y', xticks: [0, 0.05, 0.1, 0.15], xfmt: (v) => `${Math.round(100 * v)}%`, yfmt: (v) => lab.pow10(Math.log10(v)), xlabel: 'physical error rate p', ylabel: 'logical error rate' });
    p.line((x) => x, { color: c.ink3, dash: [5, 5], width: 1.5 });
    g.text('unencoded', p.X(0.178), p.Y(0.1), { size: 12, color: c.ink2, align: 'right' });
    [[3, c.c3, [2, 5]], [5, c.c4, [9, 5]], [7, c.c1, []]].forEach(([k, col, dash]) => {
      const pts = tally.filter((t) => t.d === k && t.bad >= 4).map((t) => [t.p, t.bad / t.n]);
      p.line(pts, { color: col, dash, width: k === d ? 3.5 : 2 });
      p.points(pts, { color: col, r: k === d ? 5 : 3.5 });
      if (pts.length) { const [x, y] = pts[0]; g.text(`d = ${k}`, p.X(x) - 9, p.Y(y) + 4, { size: 13, weight: 600, color: c.ink, align: 'right' }); }
    });
    p.vline(rate.value, { color: c.accent });
    const n = err.reduce((a, b) => a + b, 0);
    outErr(n); outHot(res.hot.length); outFix(fixed.size); outRes(res.failed ? 'flipped: logical error' : 'intact');
  });
  lab.loop(() => {
    const stop = performance.now() + 8, open = tally.filter((t) => t.n < SHOTS);
    if (!open.length) { lab.play(false); return; }
    while (performance.now() < stop) sample(open[Math.floor(rnd() * open.length)], 10);
  });
}
