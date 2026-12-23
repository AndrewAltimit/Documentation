// One-dimensional Anderson model: psi(i+1) + psi(i-1) + eps_i psi_i = E psi_i, eps_i uniform in [-W/2, W/2] (units of t).
// Eigenvalues by Sturm bisection, eigenvectors by inverse iteration, localisation length from the Lyapunov exponent.
const N = 400;

/** Number of eigenvalues below E (Sturm sequence; unit hopping). */
function below(eps, E) {
  let q = 1, n = 0;
  for (let i = 0; i < eps.length; i++) { q = eps[i] - E - (i ? 1 / q : 0); if (Math.abs(q) < 1e-300) q = 1e-300; if (q < 0) n++; }
  return n;
}
function level(eps, k, lo, hi) {
  for (let i = 0; i < 52; i++) { const m = (lo + hi) / 2; if (below(eps, m) > k) hi = m; else lo = m; }
  return (lo + hi) / 2;
}
/** Eigenvector for eigenvalue E: three steps of inverse iteration, LU with partial pivoting. */
function vector(eps, E) {
  const n = eps.length, a = eps.map((x) => x - E), b = new Array(n).fill(1), c = new Array(n).fill(0), l = new Array(n).fill(0), sw = new Array(n).fill(false);
  b[n - 1] = 0;
  for (let i = 0; i < n - 1; i++) {
    if (Math.abs(a[i]) >= 1) { l[i] = 1 / a[i]; a[i + 1] -= l[i] * b[i]; } else {
      sw[i] = true; l[i] = a[i];
      const ub = b[i], an = a[i + 1], bn = b[i + 1];
      a[i] = 1; b[i] = an; c[i] = bn; a[i + 1] = ub - l[i] * an; b[i + 1] = -l[i] * bn;
    }
  }
  for (let i = 0; i < n; i++) if (Math.abs(a[i]) < 1e-14) a[i] = 1e-14;
  let x = eps.map((_, i) => 1 + 0.3 * Math.sin(1.7 * i));
  for (let s = 0; s < 3; s++) {
    for (let i = 0; i < n - 1; i++) { if (sw[i]) [x[i], x[i + 1]] = [x[i + 1], x[i]]; x[i + 1] -= l[i] * x[i]; }
    for (let i = n - 1; i >= 0; i--) {
      x[i] = (x[i] - (i < n - 1 ? b[i] * x[i + 1] : 0) - (i < n - 2 ? c[i] * x[i + 2] : 0)) / a[i];
      if (Math.abs(x[i]) > 1e200) for (let j = 0; j < n; j++) x[j] *= 1e-200;
    }
    const m = Math.max(...x.map(Math.abs)); x = x.map((q) => q / m);
    const nn = Math.sqrt(x.reduce((q, y) => q + y * y, 0)); x = x.map((q) => q / nn);
  }
  return x;
}
/** Localisation length 1/gamma: growth rate of the recursion along a chain of M sites. */
function xi(E, W, M, rnd) {
  let r = 1.3, sum = 0;
  for (let i = 0; i < M; i++) { r = E - (rnd() - 0.5) * W - 1 / r; if (Math.abs(r) < 1e-12) r = 1e-12; sum += Math.log(Math.abs(r)); }
  return M / sum;
}
const thouless = (E, W) => (24 * (4 - E * E)) / (W * W);

export default function (lab) {
  const s = lab.canvas({ aspect: 0.36, minHeight: 250, maxHeight: 330, label: 'Probability density of one eigenstate along a disordered chain of 400 sites' });
  const [l, r] = lab.row(2);
  const p = lab.canvas({ parent: l, aspect: 0.7, minHeight: 250, maxHeight: 310, drag: true, label: 'Number of sites occupied by each eigenstate against its energy' });
  const g = lab.canvas({ parent: r, aspect: 0.7, minHeight: 250, maxHeight: 310, label: 'Localisation length against disorder strength, log-log axes' });
  const W = lab.slider({ label: 'Disorder W / t', min: 0, max: 6, step: 0.05, value: 2, format: (x) => x.toFixed(2) });
  const E = lab.slider({ label: 'Target energy E / t', min: -3, max: 3, step: 0.01, value: 0.5, format: (x) => x.toFixed(2) });
  const log = lab.toggle({ label: 'Logarithmic scale', value: false });
  let seed = 4, base, key = '', st = null, curve = null, box = null;
  lab.button('New sample', () => { seed++; });
  lab.legend([['c1', 'Eigenstate |ψ|²'], ['c2', 'Envelope exp(−2|x − x₀|/ξ)']]);
  const oE = lab.readout('Energy'), oP = lab.readout('Sites occupied, 1/P₂'), oX = lab.readout('Localization length ξ'), oT = lab.readout('exp(−2N/ξ)');
  const pick = (x) => { if (box) E.value = lab.clamp(box.invX(x), -3, 3); };
  p.pointer({ onDown: pick, onMove: pick });

  function solve() {
    const k = `${seed}/${W.value}`;
    if (k === key) return;
    key = k;
    const rnd = lab.rng(seed); base = Array.from({ length: N }, () => rnd() - 0.5);
    const eps = base.map((x) => x * W.value), lim = 2 + W.value / 2 + 0.01;
    st = { eps, E: Array.from({ length: N }, (_, i) => level(eps, i, -lim, lim)) };
    st.psi = st.E.map((e) => vector(eps, e));
    st.n = st.psi.map((v) => 1 / v.reduce((q, y) => q + y ** 4, 0));
  }

  lab.draw(() => {
    const c = lab.colors;
    solve();
    let j = 0;
    st.E.forEach((e, i) => { if (Math.abs(e - E.value) < Math.abs(st.E[j] - E.value)) j = i; });
    const rho = st.psi[j].map((x) => x * x), x0 = rho.reduce((a, q, i) => a + q * i, 0), e = st.E[j];
    const len = W.value > 0 ? xi(e, W.value, 60000, lab.rng(77)) : Infinity;
    s.clear();
    const top = Math.max(...rho) * 1.15;
    const a = s.plot({ x: [0, N], y: log.value ? [1e-16, 1] : [0, top], log: log.value ? 'y' : '', xlabel: 'site', ylabel: 'probability per site', ...(log.value ? { yfmt: (v) => lab.pow10(Math.log10(v)), yticks: [1e-16, 1e-12, 1e-8, 1e-4, 1] } : {}) });
    a.area(rho.map((q, i) => [i, q]), { color: c.c1, alpha: 0.25 });
    a.line(rho.map((q, i) => [i, log.value ? Math.max(q, 1e-40) : q]), { color: c.c1, width: 1.4 });
    if (len < N) a.line((x) => (log.value ? Math.max(...rho) : top / 1.15) * Math.exp((-2 * Math.abs(x - x0)) / len), { color: c.c2, dash: [6, 5] });
    p.clear();
    box = p.plot({ x: [-4, 4], y: [1, N], log: 'y', xlabel: 'energy / t', ylabel: 'sites occupied, 1/P₂', yticks: [1, 10, 100, 400] });
    box.points(st.E.map((q, i) => [q, st.n[i]]), { color: c.c1, r: 2, alpha: 0.75 });
    box.points([[e, st.n[j]]], { color: c.accent, r: 6 });
    curve ||= [0.5, 0.7, 1, 1.4, 2, 2.8, 4, 6].map((w) => [w, xi(0.5, w, 400000, lab.rng(5))]);
    g.clear();
    const q = g.plot({ x: [0.4, 8], y: [0.5, 1000], log: 'xy', xlabel: 'disorder W / t', ylabel: 'ξ in sites, at E = 0.5 t', xticks: [0.5, 1, 2, 4, 8], yticks: [1, 10, 100, 1000] });
    q.line((w) => thouless(0.5, w), { color: c.ink3, dash: [5, 5] });
    q.points(curve, { color: c.c2, r: 4 });
    q.hline(N, { label: 'chain length' });
    if (W.value >= 0.4) q.vline(W.value, { color: c.accent, dash: [] });
    oE(`${e.toFixed(3)} t`); oP(st.n[j].toFixed(0));
    oX(Number.isFinite(len) ? `${lab.fmt(len, 3)} sites` : 'infinite');
    oT(Number.isFinite(len) ? lab.fmt(Math.exp((-2 * N) / len), 2) : '1');
  });
}
