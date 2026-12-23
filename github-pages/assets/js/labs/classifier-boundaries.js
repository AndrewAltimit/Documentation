// Five classifiers trained in the browser on the same 2D points:
//   k-NN (Euclidean, majority vote), logistic regression on polynomial features (Newton's method, small L2 penalty),
//   a CART tree (Gini, greedy), gradient boosting (log-loss, depth-2 trees, Newton leaf values, rate 0.2),
//   and RBF kernel logistic regression (Newton's method on the dual coefficients).
// Test error uses 800 fresh points from the same generator. Class 1 is c2.
const sig = (z) => 1 / (1 + Math.exp(-z));
/** Solve A x = b for symmetric positive definite A (Cholesky; A is overwritten). */
function solve(A, b) {
  const n = b.length, x = Float64Array.from(b);
  for (let j = 0; j < n; j++) {
    const Aj = A[j]; let d = Aj[j]; for (let k = 0; k < j; k++) d -= Aj[k] ** 2;
    d = Math.sqrt(Math.max(d, 1e-12)); Aj[j] = d;
    for (let i = j + 1; i < n; i++) { const Ai = A[i]; let t = Ai[j]; for (let k = 0; k < j; k++) t -= Ai[k] * Aj[k]; Ai[j] = t / d; }
  }
  for (let i = 0; i < n; i++) { let t = x[i]; for (let k = 0; k < i; k++) t -= A[i][k] * x[k]; x[i] = t / A[i][i]; }
  for (let i = n - 1; i >= 0; i--) { let t = x[i]; for (let k = i + 1; k < n; k++) t -= A[k][i] * x[k]; x[i] = t / A[i][i]; }
  return x;
}
const poly = (d) => (x, y) => { const o = [1]; for (let t = 1; t <= d; t++) for (let j = 0; j <= t; j++) o.push((x / 2) ** (t - j) * (y / 2) ** j); return o; };
function logistic(D, d) {
  const phi = poly(d), X = D.map((p) => phi(p[0], p[1])), m = X[0].length;
  let w = new Float64Array(m);
  const z = (r) => { let t = 0; for (let k = 0; k < m; k++) t += w[k] * r[k]; return t; };
  for (let it = 0; it < 25; it++) {
    const H = X[0].map((_, i) => X[0].map((__, j) => (i === j ? 0.01 : 0))), g = Array.from(w, (v) => -0.01 * v);
    X.forEach((r, i) => { const p = sig(z(r)), v = p * (1 - p); for (let a = 0; a < m; a++) { g[a] += (D[i][2] - p) * r[a]; for (let b = 0; b <= a; b++) H[a][b] += v * r[a] * r[b]; } });
    const s = solve(H, g); w = w.map((v, k) => v + s[k]);
    if (Math.max(...s.map(Math.abs)) < 1e-6) break;
  }
  return (x, y) => sig(z(phi(x, y)));
}
function kernel(D, gamma, lambda = 0.1) {
  const n = D.length, k = (a, b, c, d) => Math.exp(-gamma * ((a - c) ** 2 + (b - d) ** 2)), K = D.map((p) => D.map((q) => k(p[0], p[1], q[0], q[1])));
  let a = new Float64Array(n);
  for (let it = 0; it < 12; it++) {                                      // (K + lambda W^-1) a = f + W^-1 (y - p)
    const F = K.map((r) => { let t = 0; for (let j = 0; j < n; j++) t += r[j] * a[j]; return t; });
    const W = F.map((v) => Math.max(sig(v) * (1 - sig(v)), 1e-4));
    a = solve(K.map((r, i) => r.map((v, j) => (i === j ? v + lambda / W[i] : v))), F.map((v, i) => v + (D[i][2] - sig(v)) / W[i]));
  }
  return (x, y) => { let t = 0; for (let j = 0; j < n; j++) t += a[j] * k(x, y, D[j][0], D[j][1]); return sig(t); };
}
/** Greedy least-squares tree on targets t (for 0/1 targets this is the Gini criterion). */
function grow(D, t, idx, depth, leaf, min = 1) {
  const n = idx.length, S = idx.reduce((a, i) => a + t[i], 0);
  if (!depth || n < 2 * min || idx.every((i) => t[i] === t[idx[0]])) { const v = leaf(idx); return () => v; }
  let best = null;
  for (const ax of [0, 1]) {
    const o = [...idx].sort((a, b) => D[a][ax] - D[b][ax]); let L = 0;
    for (let k = 1; k < n; k++) {
      L += t[o[k - 1]];
      if (k < min || n - k < min || D[o[k]][ax] === D[o[k - 1]][ax]) continue;
      const g = (L * L) / k + ((S - L) ** 2) / (n - k);
      if (!best || g > best.g + 1e-12) best = { g, ax, cut: (D[o[k]][ax] + D[o[k - 1]][ax]) / 2 };
    }
  }
  if (!best) { const v = leaf(idx); return () => v; }
  const { ax, cut } = best, side = (s) => grow(D, t, idx.filter((i) => (D[i][ax] <= cut) === s), depth - 1, leaf, min), l = side(true), r = side(false);
  return (x, y) => ((ax ? y : x) <= cut ? l(x, y) : r(x, y));
}
const all = (D) => D.map((_, i) => i);
function boost(D, sizes) {
  const y = D.map((p) => p[2]), p0 = lim(y.reduce((a, b) => a + b, 0) / D.length), F0 = Math.log(p0 / (1 - p0)), F = D.map(() => F0), trees = [];
  for (let m = 0; m < Math.max(...sizes); m++) {
    const p = F.map(sig), r = y.map((v, i) => v - p[i]);
    const h = grow(D, r, all(D), 2, (ix) => ix.reduce((a, i) => a + r[i], 0) / (ix.reduce((a, i) => a + p[i] * (1 - p[i]), 0) + 0.1));
    trees.push(h); D.forEach((q, i) => { F[i] += 0.2 * h(q[0], q[1]); });
  }
  return sizes.map((s) => (x, y2) => { let v = F0; for (let m = 0; m < s; m++) v += 0.2 * trees[m](x, y2); return sig(v); });
}
const lim = (p) => Math.min(0.999, Math.max(0.001, p));
const knn = (D, k) => {
  const K = Math.min(k, D.length), bd = new Float64Array(K), bc = new Uint8Array(K);
  return (x, y) => {
    bd.fill(Infinity);
    for (const [a, b, c] of D) { const d = (a - x) ** 2 + (b - y) ** 2; if (d >= bd[K - 1]) continue; let i = K - 1; while (i > 0 && bd[i - 1] > d) { bd[i] = bd[i - 1]; bc[i] = bc[i - 1]; i--; } bd[i] = d; bc[i] = c; }
    return bc.reduce((s, c) => s + c, 0) / K;
  };
};
// Each family: settings ordered from least to most flexible, and a trainer returning one predictor per setting.
export const MODELS = {
  knn: { name: 'k-nearest neighbors', par: 'k', v: [61, 41, 25, 15, 9, 5, 3, 1], fit: (D, v) => v.map((k) => knn(D, k)) },
  logit: { name: 'Logistic regression (polynomial features)', par: 'degree', v: [1, 2, 3, 4, 5, 6, 7, 8], fit: (D, v) => v.map((d) => logistic(D, d)) },
  tree: { name: 'Decision tree', par: 'max depth', v: [1, 2, 3, 4, 5, 6, 8, 12], fit: (D, v) => v.map((d) => grow(D, D.map((p) => p[2]), all(D), d, (ix) => ix.reduce((a, i) => a + D[i][2], 0) / ix.length)) },
  boost: { name: 'Gradient-boosted trees', par: 'trees', v: [1, 3, 8, 20, 50, 100, 200, 400], fit: boost },
  rbf: { name: 'RBF kernel machine', par: 'γ', v: [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 40], fit: (D, v) => v.map((g) => kernel(D, g)) },
};
const SETS = {
  moons: ['Two moons', (r, g, c) => { const t = Math.PI * r(); return c ? [1 - Math.cos(t) - 0.5, 0.5 - Math.sin(t) - 0.25] : [Math.cos(t) - 0.5, Math.sin(t) - 0.25]; }, 0.27, 1.6],
  blobs: ['Two overlapping blobs', (r, g, c) => (c ? [0.65, 0.45] : [-0.65, -0.45]), 0.75, 1.3],
  rings: ['Ring around a disc', (r, g, c) => { const t = 6.2832 * r(), q = c ? 1.35 + 0.2 * r() : 0.75 * Math.sqrt(r()); return [q * Math.cos(t), q * Math.sin(t)]; }, 0.18, 1.5],
  xor: ['Checkerboard (XOR)', (r, g, c) => { const a = r() < 0.5 ? 1 : -1; return [a * (0.1 + 1.4 * r()), (c ? -a : a) * (0.1 + 1.4 * r())]; }, 0.15, 1.5],
};
export function make(set, n, rnd) {
  const g = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(6.283185 * rnd()), [, at, sd, k] = SETS[set];
  return Array.from({ length: n }, (_, i) => { const c = i % 2, [x, y] = at(rnd, g, c); return [k * (x + sd * g()), k * (y + sd * g()), c]; });
}

export default function (lab) {
  const [left, right] = lab.row(2), R = 3, N = 90;
  const s = lab.canvas({ parent: left, aspect: 1, maxHeight: 420, label: 'Two classes of points and the regions a classifier assigns to each. Tap to add a point.' });
  const e = lab.canvas({ parent: right, aspect: 1, maxHeight: 420, label: 'Training and test error against the flexibility of the model' });
  let D, test, preds, curve, img, seed = 3;
  const model = lab.select({ label: 'Classifier', options: Object.entries(MODELS).map(([k, m]) => [k, m.name]), value: 'knn', onChange: train });
  const data = lab.select({ label: 'Data', options: Object.entries(SETS).map(([k, v]) => [k, v[0]]), value: 'moons', onChange: sample });
  const flex = lab.slider({ label: 'Flexibility', min: 0, max: 7, step: 1, value: 7, format: (v) => `${MODELS[model.value].par} = ${MODELS[model.value].v[v]}`, onInput: paint });
  const add = lab.select({ label: 'Tap to add', options: [['1', 'Squares'], ['0', 'Circles']], value: '1' });
  lab.button('New data', () => { seed++; sample(); });
  const tr = lab.readout('Training error'), te = lab.readout('Test error');
  const size = () => Math.min(s.w, s.h), X = (x) => s.w / 2 + (x / R) * (size() / 2), Y = (y) => s.h / 2 - (y / R) * (size() / 2);

  function sample() { D = make(data.value, 140, lab.rng(seed * 17)); test = make(data.value, 800, lab.rng(9001)); train(); }
  function train() {
    preds = MODELS[model.value].fit(D, MODELS[model.value].v);
    const err = (P, set) => set.reduce((a, p) => a + ((P(p[0], p[1]) > 0.5) !== (p[2] === 1)), 0) / set.length;
    curve = preds.map((P) => [err(P, D), err(P, test)]);
    flex.value = flex.value; paint();                                    // refresh the label for the new family
  }
  function paint() {
    const P = preds[flex.value];
    img = Array.from({ length: N }, (_, j) => Array.from({ length: N }, (__, i) => P(-R + (2 * R * (i + 0.5)) / N, R - (2 * R * (j + 0.5)) / N)));
  }
  let at = null;
  s.pointer({
    onDown(px, py) { at = [px, py]; },
    onUp(px, py, ev) {
      if (ev.type === 'pointercancel' || Math.hypot(px - at[0], py - at[1]) > 8) return;   // a scroll, not a tap
      const x = ((px - s.w / 2) / (size() / 2)) * R, y = ((s.h / 2 - py) / (size() / 2)) * R;
      if (Math.abs(x) < R && Math.abs(y) < R) { D.push([x, y, +add.value]); train(); }
    },
  });
  sample();

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), q = size() / N, x0 = X(-R), y0 = Y(R);
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
      const p = img[j][i];
      ctx.globalAlpha = 0.1 + 0.35 * Math.abs(2 * p - 1); ctx.fillStyle = p > 0.5 ? c.c2 : c.c1;
      const a = Math.round((x0 + i * q) * s.dpr) / s.dpr, b = Math.round((y0 + j * q) * s.dpr) / s.dpr;
      ctx.fillRect(a, b, Math.round((x0 + (i + 1) * q) * s.dpr) / s.dpr - a, Math.round((y0 + (j + 1) * q) * s.dpr) / s.dpr - b);
    }
    ctx.globalAlpha = 1; ctx.strokeStyle = c.ink; ctx.lineWidth = 1.6; ctx.beginPath();
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
      const v = img[j][i] > 0.5, x = x0 + (i + 1) * q, y = y0 + (j + 1) * q;
      if (i < N - 1 && v !== img[j][i + 1] > 0.5) { ctx.moveTo(x, y - q); ctx.lineTo(x, y); }
      if (j < N - 1 && v !== img[j + 1][i] > 0.5) { ctx.moveTo(x - q, y); ctx.lineTo(x, y); }
    }
    ctx.stroke();
    for (const [x, y, k] of D) {
      if (k) { ctx.fillStyle = c.c2; ctx.strokeStyle = c.bg; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.rect(X(x) - 3.8, Y(y) - 3.8, 7.6, 7.6); ctx.fill(); ctx.stroke(); } else s.dot(X(x), Y(y), 4.2, c.c1);
    }
    e.clear();
    const M = MODELS[model.value], top = Math.max(0.1, ...curve.flat()) * 1.12;
    const p = e.plot({ x: [-0.3, 7.3], y: [0, top], xlabel: `${M.par} (more flexible to the right)`, ylabel: 'error rate', xticks: [0, 1, 2, 3, 4, 5, 6, 7], xfmt: (v) => String(M.v[v]), yfmt: (v) => `${Math.round(v * 1000) / 10}%` });
    p.vline(flex.value);
    p.line(curve.map((v, i) => [i, v[0]]), { color: c.ink2, dash: [6, 4] }); p.line(curve.map((v, i) => [i, v[1]]), { color: c.c3, width: 2.5 });
    p.points(curve.map((v, i) => [i, v[0]]), { color: c.ink2, r: 4 }); p.points(curve.map((v, i) => [i, v[1]]), { color: c.c3, r: 5 });
    tr(`${(100 * curve[flex.value][0]).toFixed(1)}%`); te(`${(100 * curve[flex.value][1]).toFixed(1)}%`);
  });
  lab.legend([['c1', 'Class A (circles)'], ['c2', 'Class B (squares)'], ['c3', 'Test error'], ['ink2', 'Training error (dashed)']]);
}
