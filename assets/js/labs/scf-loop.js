// Kohn-Sham self-consistency for electrons in a one-dimensional harmonic trap (w = 0.3), atomic units.
//   [-1/2 d2/dx2 + x^2 w^2/2 + g v_H[rho] - g (3 rho/pi)^(1/3)] phi = eps phi,  rho = 2 sum |phi|^2
// v_H uses the soft-Coulomb kernel 1/sqrt(x^2 + 1); g scales the interaction. Three-point stencil,
// occupied orbitals by Sturm bisection and inverse iteration. The start is off centre on purpose.
// Linear mixing: rho += a (rho_out - rho). Pulay (Anderson form): least squares over the last 5 residuals.
const N = 241, L = 24, DX = L / (N - 1), OFF = -0.5 / DX ** 2;
export const xs = Float64Array.from({ length: N }, (_, i) => -L / 2 + i * DX);
const kernel = Float64Array.from({ length: N }, (_, d) => DX / Math.sqrt((d * DX) ** 2 + 1));

/** k-th eigenpair (k = 0, 1, ...) of the tridiagonal matrix with diagonal d and constant off-diagonal OFF. */
function eigenpair(d, k) {
  let lo = Math.min(...d) - 2 * Math.abs(OFF), hi = lo + 4 * Math.abs(OFF) + 60;
  for (let it = 0; it < 60; it++) {
    const mid = (lo + hi) / 2;
    let below = 0, q = 1;
    for (let i = 0; i < N; i++) { q = d[i] - mid - (i ? OFF * OFF / q : 0); if (q === 0) q = 1e-300; if (q < 0) below++; }
    if (below > k) hi = mid; else lo = mid;
  }
  const e = (lo + hi) / 2, c = new Float64Array(N);
  let v = Float64Array.from({ length: N }, (_, i) => 1 + 0.3 * Math.sin(1.7 * i + k));
  for (let it = 0; it < 4; it++) {
    let b = d[0] - e - 1e-9; c[0] = OFF / b; v[0] /= b;
    for (let i = 1; i < N; i++) { b = d[i] - e - 1e-9 - OFF * c[i - 1]; c[i] = OFF / b; v[i] = (v[i] - OFF * v[i - 1]) / b; }
    for (let i = N - 2; i >= 0; i--) v[i] -= c[i] * v[i + 1];
    const s = 1 / Math.sqrt(v.reduce((a, x) => a + x * x, 0) * DX);
    v = v.map((x) => x * s);
  }
  return [e, v];
}

export function potential(rho, g, w) {
  return rho.map((r, i) => { let h = 0; for (let j = 0; j < N; j++) h += kernel[Math.abs(i - j)] * rho[j]; return 0.5 * (w * xs[i]) ** 2 + g * h - g * Math.cbrt((3 * Math.max(r, 0)) / Math.PI); });
}
export function densityFrom(v, pairs) {
  const d = v.map((x) => x - 2 * OFF), rho = new Float64Array(N), eps = [];
  for (let k = 0; k < pairs; k++) { const [e, phi] = eigenpair(d, k); eps.push(e); phi.forEach((p, i) => { rho[i] += 2 * p * p; }); }
  return { rho, eps };
}
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
/** Solve a small dense system by Gaussian elimination with pivoting. */
function solve(A, b) {
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    const p = M.reduce((best, r, i) => (i >= c && Math.abs(r[c]) > Math.abs(M[best][c]) ? i : best), c);
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < n; r++) if (r !== c) { const f = M[r][c] / M[c][c]; for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
  }
  return M.map((r, i) => r[n] / r[i]);
}

export function run({ g, a, method, pairs = 3, w = 0.3, steps = 60 }) {
  let rho = xs.map((x) => Math.exp(-((x - 2) ** 2) / 4));
  const scale = (2 * pairs) / (rho.reduce((s, x) => s + x, 0) * DX);
  rho = rho.map((x) => x * scale);
  const hist = [], frames = [];
  for (let it = 0; it < steps; it++) {
    const v = potential(rho, g, w), { rho: out, eps } = densityFrom(v, pairs), F = out.map((x, i) => x - rho[i]);
    const err = F.reduce((s, x) => s + Math.abs(x), 0) * DX;
    frames.push({ rho, out, v, eps, err });
    if (err < 1e-9) break;
    hist.push({ rho, F });
    if (hist.length > 6) hist.shift();
    let next = rho.map((x, i) => x + a * F[i]);
    if (method === 'pulay' && hist.length > 1) {
      const dF = hist.slice(0, -1).map((h, j) => hist[j + 1].F.map((x, i) => x - h.F[i]));
      const dR = hist.slice(0, -1).map((h, j) => hist[j + 1].rho.map((x, i) => x - h.rho[i]));
      const A = dF.map((p, i) => dF.map((q, j) => dot(p, q) * (i === j ? 1 + 1e-10 : 1)));
      const c = solve(A, dF.map((p) => dot(p, F)));
      if (c.every(Number.isFinite)) next = next.map((x, i) => x - c.reduce((s, cj, j) => s + cj * (dR[j][i] + a * dF[j][i]), 0));
    }
    rho = next;
  }
  return frames;
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.8, minHeight: 280, maxHeight: 340, label: 'Input and output electron density at the current iteration' });
  const g = lab.canvas({ parent: right, aspect: 0.8, minHeight: 280, maxHeight: 340, label: 'Density error against iteration on a log scale' });
  let frames, old = null, at = 0, hold = 0;
  const go = () => { old = frames; frames = run({ g: force.value, a: mix.value, method: how.value }); at = 0; hold = 0; };
  const how = lab.select({ label: 'Mixing scheme', options: [['linear', 'Linear'], ['pulay', 'Pulay / DIIS']], value: 'linear', onChange: go });
  const mix = lab.slider({ label: 'Mixing fraction α', min: 0.05, max: 1, step: 0.05, value: 0.4, format: (v) => v.toFixed(2), onInput: go });
  const force = lab.slider({ label: 'Interaction strength', min: 0, max: 2, step: 0.1, value: 1, format: (v) => v.toFixed(1), onInput: go });
  lab.legend([['c1', 'Density in'], ['c2', 'Density out'], ['ink3', 'Effective potential (scaled); on the right, the previous run']]);
  const oIt = lab.readout('Iteration'), oErr = lab.readout('Electrons in the wrong place'), oEnd = lab.readout('Outcome');
  go(); old = null; at = 3;

  lab.draw(() => {
    const c = lab.colors, f = frames[Math.min(Math.floor(at), frames.length - 1)];
    s.clear();
    const p = s.plot({ x: [-8, 8], y: [0, 1.6], xlabel: 'position (bohr)', ylabel: 'electrons per bohr' });
    const v0 = Math.min(...f.v);
    p.line(Array.from(xs, (x, i) => [x, (f.v[i] - v0) * 0.25]), { color: c.ink3, width: 1.5, dash: [4, 4] });
    p.area(Array.from(xs, (x, i) => [x, f.rho[i]]), { color: c.c1 });
    p.line(Array.from(xs, (x, i) => [x, f.rho[i]]), { color: c.c1 });
    p.line(Array.from(xs, (x, i) => [x, f.out[i]]), { color: c.c2 });
    g.clear();
    const q = g.plot({ x: [0, 60], y: [1e-9, 20], log: 'y', xlabel: 'iteration', ylabel: 'electrons in the wrong place', yfmt: (v) => lab.pow10(Math.log10(v)) });
    if (old) q.line(old.map((o, i) => [i, Math.max(o.err, 1e-9)]), { color: c.ink3, width: 1.5 });
    q.line(frames.map((o, i) => [i, Math.max(o.err, 1e-9)]), { color: c.accent });
    q.points([[Math.min(Math.floor(at), frames.length - 1), Math.max(f.err, 1e-9)]], { color: c.accent, r: 5 });
    oIt(Math.min(Math.floor(at), frames.length - 1));
    oErr(lab.fmt(f.err / 2, 2));
    const last = frames[frames.length - 1].err;
    oEnd(last < 1e-9 ? `converged in ${frames.length - 1}` : last < 0.01 ? 'still converging at 60' : 'never settles');
  });
  lab.loop((dt) => { if (at < frames.length - 1) at += dt * (frames.length > 25 ? 7 : 4); else if ((hold += dt) > 2.5) { at = 0; hold = 0; } });
}
