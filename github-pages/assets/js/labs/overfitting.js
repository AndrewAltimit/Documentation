// Polynomial regression in a Legendre basis on [-1, 1], solved through an SVD (one-sided Jacobi).
// The intercept is not penalised. With lambda = 0 and more coefficients than points this returns the
// minimum-norm interpolant. "New data" error is exact: mean (fit - f)^2 over x, plus the noise variance.
const DMAX = 30, GRID = 200;
const f = (x) => Math.sin(Math.PI * x) * 0.9 + 0.35 * x;
const legendre = (x) => { const P = [1, x]; for (let k = 2; k <= DMAX; k++) P.push(((2 * k - 1) * x * P[k - 1] - (k - 1) * P[k - 2]) / k); return P.map((v, k) => v * Math.sqrt(2 * k + 1)); };
const xs = Array.from({ length: GRID }, (_, i) => -1 + (2 * i + 1) / GRID);
const basis = xs.map(legendre);

/** Singular triples of the matrix whose columns are given: [{s, u, v}], by one-sided Jacobi rotations. */
export function svd(cols) {
  const A = cols.map((c) => Float64Array.from(c)), p = A.length;
  const V = A.map((_, i) => { const e = new Float64Array(p); e[i] = 1; return e; });
  const turn = (a, b, c, s) => { for (let i = 0; i < a.length; i++) { const t = a[i]; a[i] = c * t - s * b[i]; b[i] = s * t + c * b[i]; } };
  for (let sweep = 0, off = 1; sweep < 30 && off > 1e-12; sweep++) {
    off = 0;
    for (let i = 0; i < p; i++) for (let j = i + 1; j < p; j++) {
      let a = 0, b = 0, g = 0;
      for (let k = 0; k < A[i].length; k++) { a += A[i][k] ** 2; b += A[j][k] ** 2; g += A[i][k] * A[j][k]; }
      if (Math.abs(g) < 1e-13 * Math.sqrt(a * b) || g === 0) continue;
      off = Math.max(off, Math.abs(g) / Math.sqrt(a * b));
      const z = (b - a) / (2 * g), t = (z < 0 ? -1 : 1) / (Math.abs(z) + Math.hypot(1, z)), c = 1 / Math.hypot(1, t);
      turn(A[i], A[j], c, c * t); turn(V[i], V[j], c, c * t);
    }
  }
  return A.map((u, i) => { const s = Math.hypot(...u); return { s, u: s ? u.map((x) => x / s) : u, v: V[i] }; });
}

/** Coefficients [intercept, w1..wd] minimising mean squared error + lambda |w|^2. */
export function fit(data, d, lambda) {
  const n = data.length, my = data.reduce((a, p) => a + p[1], 0) / n, y = data.map((p) => p[1] - my);
  if (!d) return [my];
  const P = data.map((p) => legendre(p[0]));
  const mean = Array.from({ length: d }, (_, k) => P.reduce((a, r) => a + r[k + 1], 0) / n);
  const X = P.map((r) => mean.map((m, k) => r[k + 1] - m));               // rows
  const wide = d > n, T = svd(wide ? X : mean.map((_, k) => X.map((r) => r[k])));
  const top = Math.max(...T.map((t) => t.s)), w = new Array(d).fill(0);
  for (const { s, u, v } of T) {
    if (s < top * 1e-9) continue;
    const [left, right] = wide ? [v, u] : [u, v];
    let c = 0; for (let i = 0; i < n; i++) c += left[i] * y[i];
    c *= s / (s * s + n * lambda);
    for (let k = 0; k < d; k++) w[k] += c * right[k];
  }
  return [my - w.reduce((a, b, k) => a + b * mean[k], 0), ...w];
}
const evalAt = (w, P) => { let v = 0; for (let k = 0; k < w.length; k++) v += w[k] * P[k]; return v; };

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.85, maxHeight: 380, label: 'Training points, the true curve and the fitted polynomial' });
  const e = lab.canvas({ parent: right, aspect: 0.85, maxHeight: 380, label: 'Error on the training points and on new data against polynomial degree' });
  let seed = 6, data, fits;
  const deg = lab.slider({ label: 'Polynomial degree', min: 0, max: DMAX, step: 1, value: 11 });
  const n = lab.slider({ label: 'Training points', min: 8, max: 100, step: 1, value: 15, onInput: sample });
  const noise = lab.slider({ label: 'Noise (std. dev.)', min: 0.05, max: 0.6, step: 0.05, value: 0.25, onInput: sample });
  const reg = lab.slider({ label: 'Ridge penalty λ', min: -6, max: 0, step: 0.5, value: -6, format: (v) => (v <= -6 ? 'off' : lab.fmt(10 ** v, 2)), onInput: solve });
  lab.button('New sample', () => { seed++; sample(); });
  lab.legend([['c1', 'Fitted polynomial, training error'], ['c2', 'Error on new data'], ['ink3', 'True curve, noise floor']]);
  const tr = lab.readout('Training MSE'), te = lab.readout('New-data MSE'), best = lab.readout('Best degree here');

  function sample() {
    const r = lab.rng(seed * 101), g = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
    data = Array.from({ length: n.value }, (_, i) => { const x = -1 + (2 * (i + r())) / n.value;   // one point per equal slice
      return [x, f(x) + noise.value * g()]; });
    solve();
  }
  function solve() {
    const lambda = reg.value <= -6 ? 0 : 10 ** reg.value, P = data.map((p) => legendre(p[0]));
    fits = Array.from({ length: DMAX + 1 }, (_, d) => {
      const w = fit(data, d, lambda);
      return { w, train: data.reduce((a, p, i) => a + (p[1] - evalAt(w, P[i])) ** 2, 0) / data.length,
        test: noise.value ** 2 + xs.reduce((a, x, i) => a + (f(x) - evalAt(w, basis[i])) ** 2, 0) / GRID };
    });
  }
  e.pointer({ sideways: true, onDown(px) { deg.value = pick(px); }, onMove(px) { deg.value = pick(px); } });
  let pe = null;
  const pick = (px) => (pe ? lab.clamp(Math.round(pe.invX(px)), 0, DMAX) : deg.value);
  sample();

  lab.draw(() => {
    const c = lab.colors, F = fits[deg.value], fine = Array.from({ length: 401 }, (_, i) => -1 + i / 200);
    s.clear();
    const p = s.plot({ x: [-1, 1], y: [-2, 2], xlabel: 'x', ylabel: 'y' });
    p.line(fine.map((x) => [x, f(x)]), { color: c.ink3, dash: [6, 5] });
    p.line(fine.map((x) => [x, evalAt(F.w, legendre(x))]), { color: c.c1, width: 2.5 });
    p.points(data, { color: c.ink, r: 4 });
    e.clear();
    const lo = 1e-3, hi = 1e4;
    pe = e.plot({ x: [0, DMAX], y: [lo, hi], log: 'y', xlabel: 'polynomial degree', ylabel: 'mean squared error', yfmt: (v) => lab.pow10(Math.log10(v)) });
    const cap = (v) => lab.clamp(v, lo, hi);
    pe.hline(noise.value ** 2, { label: 'noise floor' });
    if (data.length - 1 <= DMAX && data.length > 9) pe.vline(data.length - 1, { label: 'fits every point' });
    pe.line(fits.map((t, d) => [d, cap(t.train)]), { color: c.c1, dash: [6, 4] });
    pe.line(fits.map((t, d) => [d, cap(t.test)]), { color: c.c2, width: 2.5 });
    pe.points([[deg.value, cap(F.train)]], { color: c.c1, r: 5 });
    pe.points([[deg.value, cap(F.test)]], { color: c.c2, r: 6 });
    tr(F.train < 1e-12 ? '0' : lab.fmt(F.train, 2)); te(lab.fmt(F.test, 2));
    best(fits.reduce((b, t, d) => (t.test < fits[b].test ? d : b), 0));
  });
}
