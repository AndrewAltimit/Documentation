// Lloyd's algorithm, one half-step at a time: assign every point to its nearest centroid, then move
// every centroid to the mean of its points. Inertia J = sum of squared distances; neither step can raise it.
const SETS = {
  blobs: ['Five round clusters', (r, g, i) => { const m = [[-2.1, 1.5], [-0.9, 2.0], [2.0, 1.5], [1.6, -1.6], [-1.6, -1.5]][i % 5]; return [m[0] + 0.36 * g(), m[1] + 0.36 * g()]; }],
  uneven: ['One wide, two tight', (r, g, i) => (i % 10 < 8 ? [-0.9 + 0.95 * g(), 0.75 * g()] : i % 10 === 8 ? [2.2 + 0.16 * g(), 0.8 + 0.16 * g()] : [2.2 + 0.16 * g(), -0.8 + 0.16 * g()])],
  moons: ['Two moons', (r, g, i) => { const t = Math.PI * r(), a = 1.7; return i % 2 ? [a * (0.5 - Math.cos(t)) + 0.12 * g(), a * (0.25 - Math.sin(t)) + 0.12 * g()] : [a * (Math.cos(t) - 0.5) + 0.12 * g(), a * (Math.sin(t) - 0.25) + 0.12 * g()]; }],
  none: ['No clusters at all', (r) => [6 * r() - 3, 5 * r() - 2.5]],
};
const d2 = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;
export const assign = (P, C) => P.map((p) => { let b = 0; for (let j = 1; j < C.length; j++) if (d2(p, C[j]) < d2(p, C[b])) b = j; return b; });
export const inertia = (P, C, L) => P.reduce((s, p, i) => s + d2(p, C[L[i]]), 0);
export const means = (P, C, L) => C.map((c, j) => { const m = P.filter((_, i) => L[i] === j); return m.length ? [0, 1].map((k) => m.reduce((s, p) => s + p[k], 0) / m.length) : c; });
export function seedCentroids(P, K, plus, r) {
  const C = [P[Math.floor(r() * P.length)]];
  while (C.length < K) {
    const w = P.map((p) => (plus ? Math.min(...C.map((c) => d2(p, c))) : C.includes(p) ? 0 : 1));   // k-means++: probability ~ squared distance
    let u = r() * w.reduce((a, b) => a + b, 0), i = 0; while (i < P.length - 1 && (u -= w[i]) > 0) i++;
    C.push(P[i]);
  }
  return C.map((c) => [...c]);
}
export function solve(P, C) { let L = assign(P, C); for (;;) { C = means(P, C, L); const M = assign(P, C); if (M.every((v, i) => v === L[i])) return inertia(P, C, L); L = M; } }

export default function (lab) {
  const [left, right] = lab.row(2), XR = 3.4, YR = 2.9;
  const s = lab.canvas({ parent: left, aspect: 0.88, maxHeight: 400, drag: true, label: 'Points coloured by nearest centroid, with draggable numbered centroids' });
  const g = lab.canvas({ parent: right, aspect: 0.88, maxHeight: 400, label: 'Inertia after each half-step, with the best result of 200 restarts' });
  let P, C, L, hist, moveNext, done, best, seed = 1, trail, clock = 0, held = -1;
  const data = lab.select({ label: 'Data', options: Object.entries(SETS).map(([k, v]) => [k, v[0]]), value: 'blobs', onChange: fresh });
  const K = lab.slider({ label: 'Clusters K', min: 1, max: 8, step: 1, value: 5, onInput: rerun });
  const init = lab.select({ label: 'Starting centroids', options: [['rand', 'Random points'], ['plus', 'k-means++']], value: 'rand', onChange: restart });
  lab.legend([['ink2', 'Assign step'], ['accent', 'Move step'], ['ink3', 'Best of 200 k-means++ restarts']]);
  const st = lab.readout('State'), jr = lab.readout('Inertia'), gap = lab.readout('Above the best');
  const col = (j) => lab.colors[`c${j + 1}`];
  const X = (x) => s.w / 2 + (x / XR) * (s.w / 2), Y = (y) => s.h / 2 - (y / YR) * (s.h / 2);

  function fresh() { const r = lab.rng(5), n = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(6.283185 * r()); P = Array.from({ length: 200 }, (_, i) => SETS[data.value][1](r, n, i)); rerun(); }
  function rerun() { const r = lab.rng(77); best = Infinity; for (let i = 0; i < 200; i++) best = Math.min(best, solve(P, seedCentroids(P, K.value, true, r))); restart(); }
  function restart() { place(seedCentroids(P, K.value, init.value === 'plus', lab.rng(seed * 31))); }
  function place(c) { C = c; L = assign(P, C); trail = C.map((p) => [p]); hist = [[0, inertia(P, C, L), 0]]; moveNext = true; done = false; }
  function step() {
    if (done) return;
    if (moveNext) { C = means(P, C, L); C.forEach((p, j) => trail[j].push(p)); } else { const M = assign(P, C); done = M.every((v, i) => v === L[i]); L = M; }
    if (!done) hist.push([hist.length, inertia(P, C, L), moveNext ? 1 : 0]);
    moveNext = !moveNext;
  }
  s.pointer({
    onDown(px, py) { held = C.findIndex((c) => Math.hypot(X(c[0]) - px, Y(c[1]) - py) < 24); if (held < 0) return false; lab.play(false); return true; },
    onMove(px, py) { const c = C.map((p) => [...p]); c[held] = [lab.clamp((px / s.w) * 2 - 1, -1, 1) * XR, lab.clamp(1 - (py / s.h) * 2, -1, 1) * YR]; place(c); },
    onUp() { held = -1; },
  });
  fresh();

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), q = 6;
    ctx.globalAlpha = 0.13;
    for (let x = 0; x < s.w; x += q) for (let y = 0; y < s.h; y += q) {
      const p = [((x + q / 2) / s.w * 2 - 1) * XR, (1 - (y + q / 2) / s.h * 2) * YR];
      ctx.fillStyle = col(assign([p], C)[0]); ctx.fillRect(x, y, q, q);
    }
    ctx.globalAlpha = 1;
    P.forEach((p, i) => s.dot(X(p[0]), Y(p[1]), 3.6, col(L[i])));
    trail.forEach((t) => { ctx.strokeStyle = c.ink; ctx.lineWidth = 1.5; ctx.setLineDash([3, 4]); ctx.beginPath(); t.forEach((p, i) => (i ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1])))); ctx.stroke(); });
    ctx.setLineDash([]);
    C.forEach((p, j) => { s.dot(X(p[0]), Y(p[1]), 12, c.ink); s.text(String(j + 1), X(p[0]), Y(p[1]) + 0.5, { color: c.bg, align: 'center', base: 'middle', weight: 700 }); });
    g.clear();
    const n = Math.max(12, hist.length), top = hist[0][1] * 1.08;
    const p = g.plot({ x: [-0.4, n], y: [0, top], xlabel: 'half-steps', ylabel: 'inertia (sum of squared distances)', yfmt: (v) => String(Math.round(v)) });
    p.hline(best, { label: 'best found' });
    p.line(hist, { color: c.line2 });
    p.points(hist.filter((h) => !h[2]), { color: c.ink2, r: 5 }); p.points(hist.filter((h) => h[2]), { color: c.accent, r: 5 });
    const J = hist[hist.length - 1][1];
    st(done ? 'converged' : moveNext ? 'assigned; next: move' : 'moved; next: assign'); jr(J.toFixed(1)); gap(`${Math.max(0, 100 * (J / best - 1)).toFixed(0)}%`);
  });
  lab.loop((dt) => { clock += dt; if (clock < 0.7) return; clock = 0; step(); if (done) lab.play(false); }, { autoplay: false });
  lab.button('One step', () => { lab.play(false); step(); });
  lab.button('New start', () => { seed++; restart(); });
}
