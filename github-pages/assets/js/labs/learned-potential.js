// Gaussian-process interatomic potential for a diatomic (the one-dimensional case of GAP).
// Reference, standing in for DFT: Morse curve V(r) = (1 - exp(-A (r - 1)))^2 - 1 in units of the well depth
// and of the equilibrium distance. Squared-exponential kernel, scale S, length ELL, prior mean 0.
// Training on forces uses the exact derivative covariances of the kernel. Both trajectories are
// integrated with velocity Verlet, reduced mass 1, from the outer turning point of the true curve.
const A = 3, S = 1.5, ELL = 0.17, NOISE = 1e-3;
export const morse = (r) => { const q = 1 - Math.exp(-A * (r - 1)); return [q * q - 1, -2 * A * q * (1 - q)]; }; // energy, force

/** Covariance of (energy or slope at x) with (energy or slope at y). */
function cov(x, dx, y, dy) {
  const d = x - y, l2 = ELL * ELL, k = S * S * Math.exp((-d * d) / (2 * l2));
  if (dx && dy) return (k / l2) * (1 - (d * d) / l2);
  return dx ? (-d / l2) * k : dy ? (d / l2) * k : k;
}
export function fit(points, forces) {
  const obs = points.flatMap((r) => (forces ? [[r, 0, morse(r)[0]], [r, 1, -morse(r)[1]]] : [[r, 0, morse(r)[0]]])), n = obs.length;
  const C = obs.map(() => new Float64Array(n)); // Cholesky factor
  for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
    let v = cov(obs[i][0], obs[i][1], obs[j][0], obs[j][1]) + (i === j ? (NOISE * (obs[i][1] ? 5 : 1)) ** 2 : 0);
    for (let k = 0; k < j; k++) v -= C[i][k] * C[j][k];
    C[i][j] = i === j ? Math.sqrt(Math.max(v, 1e-14)) : v / C[j][j];
  }
  const down = (b) => { const y = Float64Array.from(b); for (let i = 0; i < n; i++) { for (let k = 0; k < i; k++) y[i] -= C[i][k] * y[k]; y[i] /= C[i][i]; } return y; };
  const w = down(obs.map((o) => o[2]));
  for (let i = n - 1; i >= 0; i--) { for (let k = i + 1; k < n; k++) w[i] -= C[k][i] * w[k]; w[i] /= C[i][i]; }
  const mean = (r, d) => obs.reduce((s, o, i) => s + cov(r, d, o[0], o[1]) * w[i], 0);
  return { energy: (r) => mean(r, 0), force: (r) => -mean(r, 1), sd: (r) => Math.sqrt(Math.max(0, S * S - down(obs.map((o) => cov(r, 0, o[0], o[1]))).reduce((s, x) => s + x * x, 0))) };
}
const DT = 0.01;
export function trajectory(force, r0, steps = 1200) {
  let r = r0, v = 0, f = force(r);
  const out = [[0, r, v]];
  for (let i = 1; i <= steps; i++) {
    v += (DT / 2) * f; r += DT * v;
    if (r < 0.3 || r > 6) { out.push([i * DT, r, v]); break; }
    f = force(r); v += (DT / 2) * f; out.push([i * DT, r, v]);
  }
  return out;
}
/** Turning points of the Morse curve at energy -1 + e. */
export const turning = (e) => [1 - Math.log(1 + Math.sqrt(e)) / A, 1 - Math.log(1 - Math.sqrt(e)) / A];

const START = [0.92, 1.0, 1.1, 1.2], LO = 0.7, HI = 2.2;
export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.85, minHeight: 300, maxHeight: 370, label: 'Energy against distance: reference curve, learned curve with uncertainty band, and training points. Click to add a point.' });
  const g = lab.canvas({ parent: right, aspect: 0.85, minHeight: 300, maxHeight: 370, label: 'Bond length against time under the reference and the learned force' });
  let points = START.slice(), model, ref, sim, plot, clock = 0;
  const heat = lab.slider({ label: 'Vibrational energy', min: 0.02, max: 0.8, step: 0.01, value: 0.45, format: (v) => `${(100 * v).toFixed(0)}% of the well`, onInput: refit });
  const forces = lab.toggle({ label: 'Train on forces as well', value: false, onChange: refit });
  const range = () => turning(heat.value);
  function worst() { const [a, b] = range(); let m = [0, a]; for (let i = 0; i <= 80; i++) { const r = a + ((b - a) * i) / 80, u = model.sd(r); if (u > m[0]) m = [u, r]; } return m; }
  function refit() { model = fit(points, forces.value); const r0 = range()[1]; ref = trajectory((r) => morse(r)[1], r0); sim = trajectory(model.force, r0); clock = 12; }
  const add = (r) => { if (points.length < 14 && points.every((p) => Math.abs(p - r) > 0.015)) { points.push(r); refit(); } };
  lab.button('Label the least certain point', () => add(worst()[1]), { primary: true });
  lab.button('Reset', () => { points = START.slice(); refit(); });
  lab.legend([['ink2', 'Reference ("DFT")'], ['c1', 'Learned potential, with two-sigma band'], ['c2', 'Training points']]);
  const oN = lab.readout('Labels'), oU = lab.readout('Largest uncertainty on the path'), oE = lab.readout('Largest energy error on the path'), oT = lab.readout('Trajectory');
  s.pointer({ onDown(px) { if (plot) { const r = plot.invX(px); if (r > LO && r < HI) add(Math.round(r * 100) / 100); } } });
  refit();

  lab.draw(() => {
    const c = lab.colors, [a, b] = range(), grid = Array.from({ length: 151 }, (_, i) => LO + ((HI - LO) * i) / 150);
    s.clear();
    const p = plot = s.plot({ x: [LO, HI], y: [-1.3, 1], xlabel: 'bond length (equilibrium = 1)', ylabel: 'energy (well depths)' });
    p.area([[a, 1], [b, 1]], { color: c.ink3, alpha: 0.12, baseline: -1.3 });
    s.text('visited by the', (p.X(a) + p.X(b)) / 2, p.box.y + 14, { size: 12, color: c.ink2, align: 'center' });
    s.text('true motion', (p.X(a) + p.X(b)) / 2, p.box.y + 28, { size: 12, color: c.ink2, align: 'center' });
    const sd = grid.map((r) => model.sd(r)), mu = grid.map((r) => model.energy(r));
    p.area([...grid.map((r, i) => [r, mu[i] + 2 * sd[i]]), ...grid.map((r, i) => [r, mu[i] - 2 * sd[i]]).reverse()], { color: c.c1, alpha: 0.2, baseline: -9 });
    p.line((r) => morse(r)[0], { color: c.ink2, dash: [6, 4] });
    p.line(grid.map((r, i) => [r, mu[i]]), { color: c.c1 });
    p.points(points.map((r) => [r, morse(r)[0]]), { color: c.c2, r: 5 });
    g.clear();
    const q = g.plot({ x: [0, 12], y: [0.5, 2.6], xlabel: 'time (reduced units)', ylabel: 'bond length' });
    q.line(ref.map((t) => [t[0], t[1]]), { color: c.ink2, dash: [6, 4] });
    q.line(sim.filter((t) => t[0] <= clock).map((t) => [t[0], t[1]]), { color: c.c1 });
    let err = 0;
    for (let i = 0; i <= 80; i++) { const r = a + ((b - a) * i) / 80; err = Math.max(err, Math.abs(model.energy(r) - morse(r)[0])); }
    const rs = sim.map((t) => t[1]), off = Math.max(...ref.map((t, i) => (sim[i] ? Math.abs(t[1] - sim[i][1]) : 9)));
    oN(`${points.length} configurations`);
    oU(lab.fmt(worst()[0], 2)); oE(lab.fmt(err, 2));
    oT(Math.max(...rs) > 2.5 * b || Math.min(...rs) < 0.35 ? 'broken: the bond flies apart' : off < 0.02 ? 'indistinguishable from the reference' : `off by up to ${lab.fmt(off, 2)}`);
  });
}
