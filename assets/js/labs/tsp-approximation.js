// Metric TSP on points in the plane: the double-tree and Christofides-Serdyukov
// algorithms next to the exact optimum (Held-Karp dynamic programme). The
// minimum-weight matching is exact too (dynamic programme over subsets).
export const dist = (P) => P.map((a) => P.map((b) => Math.hypot(a[0] - b[0], a[1] - b[1])));
export function mst(d) {
  const n = d.length, inT = new Set([0]), E = [];
  while (inT.size < n) { let best = [Infinity]; for (const i of inT) for (let j = 0; j < n; j++) if (!inT.has(j) && d[i][j] < best[0]) best = [d[i][j], i, j]; inT.add(best[2]); E.push([best[1], best[2]]); }
  return E;
}
export function matching(d, V) {
  const n = V.length, f = new Float64Array(1 << n).fill(Infinity), pick = [];
  f[0] = 0;
  for (let S = 1; S < 1 << n; S++) { let i = 0; while (!((S >> i) & 1)) i++; for (let j = i + 1; j < n; j++) if ((S >> j) & 1) { const v = f[S ^ (1 << i) ^ (1 << j)] + d[V[i]][V[j]]; if (v < f[S]) { f[S] = v; pick[S] = [i, j]; } } }
  const E = []; for (let S = (1 << n) - 1; S;) { const [i, j] = pick[S]; E.push([V[i], V[j]]); S ^= (1 << i) | (1 << j); }
  return E;
}
/** Hierholzer's Euler circuit of a connected multigraph with even degrees, then shortcuts. */
export function eulerTour(n, E) {
  const adj = Array.from({ length: n }, () => []);
  E.forEach(([a, b], k) => { adj[a].push([b, k]); adj[b].push([a, k]); });
  const used = new Set(), stack = [0], walk = [];
  while (stack.length) { const v = stack[stack.length - 1]; while (adj[v].length && used.has(adj[v][adj[v].length - 1][1])) adj[v].pop(); if (!adj[v].length) walk.push(stack.pop()); else { const [u, k] = adj[v].pop(); used.add(k); stack.push(u); } }
  return [...new Set(walk)];
}
export function optimal(d) {
  const n = d.length, m = n - 1, F = Array.from({ length: 1 << m }, () => new Float64Array(m).fill(Infinity)), from = Array.from({ length: 1 << m }, () => new Int8Array(m).fill(-1));
  for (let j = 0; j < m; j++) F[1 << j][j] = d[0][j + 1];
  for (let S = 1; S < 1 << m; S++) for (let j = 0; j < m; j++) if ((S >> j) & 1 && F[S][j] < Infinity) for (let k = 0; k < m; k++) if (!((S >> k) & 1)) { const T = S | (1 << k), v = F[S][j] + d[j + 1][k + 1]; if (v < F[T][k]) { F[T][k] = v; from[T][k] = j; } }
  let S = (1 << m) - 1, j = 0; for (let k = 0; k < m; k++) if (F[S][k] + d[k + 1][0] < F[S][j] + d[j + 1][0]) j = k;
  const tour = [0]; while (j >= 0) { tour.push(j + 1); const p = from[S][j]; S ^= 1 << j; j = p; }
  return tour;
}
export const cost = (d, E) => E.reduce((a, [i, j]) => a + d[i][j], 0);
export const cycle = (t) => t.map((v, i) => [v, t[(i + 1) % t.length]]);
export function solve(P) {
  const d = dist(P), n = P.length, T = mst(d), deg = Array(n).fill(0);
  T.forEach(([a, b]) => { deg[a]++; deg[b]++; });
  const odd = deg.map((x, i) => (x % 2 ? i : -1)).filter((i) => i >= 0), M = matching(d, odd);
  return { d, T, odd, M, chr: cycle(eulerTour(n, [...T, ...M])), dbl: cycle(eulerTour(n, [...T, ...T])), opt: cycle(optimal(d)) };
}

export default function (lab) {
  const s = lab.canvas({ aspect: 0.52, minHeight: 300, maxHeight: 430, drag: true, label: 'Cities with the spanning tree, matching and tour of the chosen stage' });
  let seed = 4, P, held = -1;
  const stage = lab.select({ label: 'Show', options: [['tree', '1. Minimum spanning tree'], ['match', '2. Add matching on odd vertices'], ['chr', '3. Shortcut: Christofides tour'], ['dbl', 'Double-tree tour'], ['opt', 'Optimal tour']], value: 'match' });
  const n = lab.slider({ label: 'Cities', min: 5, max: 12, step: 1, value: 10, format: String, onInput: () => fresh() });
  const ghost = lab.toggle({ label: 'Overlay the optimal tour', value: false });
  lab.button('New cities', () => { seed++; fresh(); });
  // A strip of near-equilateral triangles: the ratio tends to 3/2 as the strip grows.
  lab.button('Hard case', () => { n.value = 11; const dy = (0.074 * s.w) / s.h; P = Array.from({ length: 11 }, (_, i) => [0.06 + 0.088 * i, 0.5 + (i % 2 ? -dy : dy)]); });
  const a = lab.readout('Tree'), b = lab.readout('Matching'), cr = lab.readout('Christofides'), db = lab.readout('Double tree');
  function fresh() { const r = lab.rng(seed); P = []; while (P.length < n.value) { const p = [0.05 + 0.9 * r(), 0.07 + 0.86 * r()]; if (P.every((q) => Math.hypot((q[0] - p[0]) * 1.9, q[1] - p[1]) > 0.17)) P.push(p); } }
  fresh();
  const pos = () => P.map(([x, y]) => [x * s.w, y * s.h]);
  s.pointer({
    onDown(x, y) { const q = pos().map((p) => Math.hypot(p[0] - x, p[1] - y)); held = q.indexOf(Math.min(...q)); if (q[held] > 26) { held = -1; return false; } return true; },
    onMove(x, y) { if (held >= 0) P[held] = [lab.clamp(x / s.w, 0.02, 0.98), lab.clamp(y / s.h, 0.04, 0.96)]; },
    onUp() { held = -1; },
  });
  lab.legend([['c1', 'Spanning tree'], ['c2', 'Matching'], ['accent', 'Tour'], ['ink3', 'Optimal tour (dashed)']]);
  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), Q = pos(), r = solve(Q), best = cost(r.d, r.opt), v = stage.value;
    const lines = (E, color, width, dash = [], alpha = 1) => { ctx.globalAlpha = alpha; ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash); E.forEach(([i, j]) => { ctx.beginPath(); ctx.moveTo(...Q[i]); ctx.lineTo(...Q[j]); ctx.stroke(); }); ctx.setLineDash([]); ctx.globalAlpha = 1; };
    if (ghost.value && v !== 'opt') lines(r.opt, c.ink3, 2.5, [7, 6]);
    if (v !== 'opt') lines(r.T, c.c1, v === 'tree' || v === 'match' ? 3.5 : 7, [], v === 'tree' || v === 'match' ? 1 : 0.22);
    if (v === 'match' || v === 'chr') lines(r.M, c.c2, v === 'match' ? 3.5 : 7, [], v === 'match' ? 1 : 0.25);
    if (v === 'chr' || v === 'dbl' || v === 'opt') lines(r[v], c.accent, 2.8);
    Q.forEach((p, i) => { const o = r.odd.includes(i) && (v === 'tree' || v === 'match'); s.dot(p[0], p[1], o ? 9 : 7, o ? c.c2 : c.ink2); });
    const pc = (x) => (x / best).toFixed(3);
    a(`${pc(cost(r.d, r.T))} × optimum`); b(`${pc(cost(r.d, r.M))} (at most 0.5)`); cr(`${pc(cost(r.d, r.chr))} (at most 1.5)`); db(`${pc(cost(r.d, r.dbl))} (at most 2)`);
  });
}
