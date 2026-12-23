// Double descent in one dimension, computed live. The model is linear in p cosine
// features phi_k(x) = sqrt(2) cos(k pi x) / sqrt(k) (phi_0 = 1), so larger models contain smaller ones.
// p <= n: ordinary least squares. p > n: the interpolant with the smallest weight norm,
// which is where gradient descent from zero converges. A ridge term is optional.
// Both cases use a QR factorisation (never the normal equations), so the spike at p = n is real.
const N = 20, SEEDS = 40, PMAX = 300;
const SIZES = [1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 17, 18, 19, 20, 21, 22, 23, 25, 28, 32, 40, 55, 80, 130, 200, 300];
const GRID = Array.from({ length: 100 }, (_, i) => (i + 0.5) / 100);
const TARGETS = {
  wave: (x) => Math.sin(2 * Math.PI * x) + 0.6 * Math.cos(3 * Math.PI * x),
  step: (x) => (x < 0.35 ? -0.8 : x < 0.7 ? 0.9 : 0),
};
const features = (x) => Float64Array.from({ length: PMAX }, (_, k) => (k ? (Math.SQRT2 * Math.cos(k * Math.PI * x)) / Math.sqrt(k) : 1));
const GRID_F = GRID.map(features);
const dot = (a, b, m) => { let s = 0; for (let i = 0; i < m; i++) s += a[i] * b[i]; return s; };

/** Gram-Schmidt twice: columns become orthonormal, returns upper-triangular R. */
function qr(cols, rows) {
  const c = cols.length, R = cols.map(() => new Float64Array(c));
  for (let j = 0; j < c; j++) {
    const v = cols[j];
    for (let pass = 0; pass < 2; pass++) {
      for (let i = 0; i < j; i++) {
        const q = cols[i], s = dot(q, v, rows);
        R[i][j] += s;
        for (let t = 0; t < rows; t++) v[t] -= s * q[t];
      }
    }
    R[j][j] = Math.sqrt(dot(v, v, rows)) || 1e-300;
    for (let t = 0; t < rows; t++) v[t] /= R[j][j];
  }
  return R;
}
/** Minimise |Phi w - y|^2 + lambda |w|^2; lambda = 0 with p > n gives the minimum-norm interpolant. */
function fit(phi, y, p, lambda) {
  const n = y.length, w = new Float64Array(p), extra = lambda ? Math.min(n, p) : 0, root = Math.sqrt(lambda);
  if (p <= n) {
    const A = Array.from({ length: p }, (_, j) => { const v = new Float64Array(n + extra); for (let i = 0; i < n; i++) v[i] = phi[i][j]; if (extra) v[n + j] = root; return v; });
    const R = qr(A, n + extra);
    for (let i = p - 1; i >= 0; i--) { let s = dot(A[i], y, n); for (let k = i + 1; k < p; k++) s -= R[i][k] * w[k]; w[i] = s / R[i][i]; }
    return w;
  }
  const A = phi.map((row, i) => { const v = new Float64Array(p + extra); v.set(row.subarray(0, p)); if (extra) v[p + i] = root; return v; });
  const R = qr(A, p + extra), b = new Float64Array(n);
  for (let i = 0; i < n; i++) { let s = y[i]; for (let k = 0; k < i; k++) s -= R[k][i] * b[k]; b[i] = s / R[i][i]; for (let j = 0; j < p; j++) w[j] += A[i][j] * b[i]; }
  return w;
}
const median = (a) => { const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.82, minHeight: 280, maxHeight: 380, label: 'Twenty noisy training points, the true function, and the model fitted with the chosen number of features' });
  const g = lab.canvas({ parent: right, aspect: 0.82, minHeight: 280, maxHeight: 380, drag: true, label: 'Training and test error against the number of features, with a peak where features equal samples' });
  const size = lab.slider({ label: 'Features p', min: 0, max: SIZES.length - 1, step: 1, value: SIZES.indexOf(20), format: (i) => String(SIZES[i]) });
  const noise = lab.slider({ label: 'Label noise', min: 0, max: 0.6, step: 0.05, value: 0.3, onInput: rebuild });
  const ridge = lab.slider({ label: 'Ridge penalty', min: -7, max: 0, step: 0.5, value: -7, format: (v) => (v <= -7 ? 'none' : (10 ** v).toPrecision(1)), onInput: rebuild });
  const target = lab.select({ label: 'True function', options: [['wave', 'Smooth wave'], ['step', 'Steps']], onChange: rebuild });
  let seed = 7;
  lab.button('New data', () => { seed += 1; rebuild(); });
  lab.legend([['ink3', 'True function'], ['c1', 'Fitted model, test error'], ['c2', 'Training error']]);
  const outRatio = lab.readout('p / n'), outTrain = lab.readout('Training MSE'), outTest = lab.readout('Test MSE'), outNorm = lab.readout('Weight norm');
  let sets, curves;

  function data(k) {
    const r = lab.rng(k * 1000 + 7), truth = TARGETS[target.value];
    const gauss = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
    const x = Array.from({ length: N }, (_, i) => Math.abs((i + 0.5 + 2 * (r() - 0.5)) / N)).map((v) => (v > 1 ? 2 - v : v));
    return { x, y: x.map((v) => truth(v) + noise.value * gauss()), phi: x.map(features) };
  }
  const lambda = () => (ridge.value <= -7 ? 0 : 10 ** ridge.value);
  function evaluate(d, p) {
    const w = fit(d.phi, d.y, p, lambda()), truth = TARGETS[target.value];
    const curve = GRID_F.map((f) => dot(f, w, p));
    const test = curve.reduce((a, v, i) => a + (v - truth(GRID[i])) ** 2, 0) / GRID.length;
    const train = d.phi.reduce((a, f, i) => a + (dot(f, w, p) - d.y[i]) ** 2, 0) / N;
    return { curve, test, train, norm: Math.sqrt(dot(w, w, p)) };
  }
  function rebuild() {
    sets = Array.from({ length: SEEDS }, (_, k) => data(seed + k));
    curves = SIZES.map((p) => { const runs = sets.map((d) => evaluate(d, p)); return [p, median(runs.map((r) => r.test)), median(runs.map((r) => r.train))]; });
  }
  const pick = (px) => {
    if (!axes) return;
    const v = Math.log(axes.invX(px));
    let best = 0;
    SIZES.forEach((p, i) => { if (Math.abs(Math.log(p) - v) < Math.abs(Math.log(SIZES[best]) - v)) best = i; });
    size.value = best;
  };
  let axes = null;
  g.pointer({ onDown: pick, onMove: pick });
  rebuild();

  lab.draw(() => {
    const c = lab.colors, p = SIZES[size.value], d = sets[0], now = evaluate(d, p), truth = TARGETS[target.value];
    s.clear();
    const a = s.plot({ x: [0, 1], y: [-2.6, 2.6], xlabel: 'input x', ylabel: `one data set, p = ${p}` });
    a.line(truth, { color: c.ink3, width: 2, dash: [6, 5] });
    a.line(GRID.map((x, i) => [x, now.curve[i]]), { color: c.c1, width: 2.5 });
    a.points(d.x.map((x, i) => [x, d.y[i]]), { color: c.ink, r: 4 });
    g.clear();
    const lo = 1e-4, hi = 100;
    axes = g.plot({ x: [1, PMAX], y: [lo, hi], log: 'xy', xticks: [1, 5, 20, 100, 300], xfmt: String, yfmt: (v) => lab.pow10(Math.log10(v)), xlabel: 'features p (log scale)', ylabel: `median error, ${SEEDS} data sets` });
    axes.vline(N, { label: 'p = n = 20' });
    axes.line(curves.map(([q, , t]) => [q, Math.max(t, lo / 10)]), { color: c.c2, dash: [6, 4] });
    axes.line(curves.map(([q, t]) => [q, t]), { color: c.c1, width: 2.5 });
    const clip = (v) => lab.clamp(v, lo, hi);
    axes.points([[p, clip(curves[size.value][2])]], { color: c.c2, r: 5 });
    axes.points([[p, clip(curves[size.value][1])]], { color: c.c1, r: 6 });
    outRatio(lab.fmt(p / N));
    outTrain(now.train < 1e-12 ? '0' : lab.fmt(now.train, 2));
    outTest(lab.fmt(now.test, 2));
    outNorm(lab.fmt(now.norm, 2));
  });
}
