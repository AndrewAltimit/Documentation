// Rectified flow in one dimension, with the exact velocity field.
// Data: three narrow Gaussians, multiplied by an amplitude `a`. Path: x_t = (1-t) x0 + t eps, t = 1 is noise.
// For a Gaussian mixture v(x, t) = E[eps - x0 | x_t = x] has a closed form, so no network is needed:
// what is drawn is the field an ideally trained model would learn.
// Amplitude stands for resolution: n equal pixels carry one value sqrt(n) times more reliably, which is
// the argument used by Esser et al. (2024) to derive the timestep shift t' = s t / (1 + (s-1) t).
const MU = [-1, 0.25, 1.1], W = [0.35, 0.25, 0.4], SD = 0.07;
export const MEAN = MU.reduce((s, m, i) => s + m * W[i], 0);
export const shift = (t, s) => (s * t) / (1 + (s - 1) * t);

/** Exact marginal velocity E[eps - x0 | x_t = x]. */
export function velocity(x, t, a) {
  const u = 1 - t, sd = SD * a, V = u * u * sd * sd + t * t;
  const q = MU.map((m, i) => Math.log(W[i]) - (x - u * m * a) ** 2 / (2 * V));
  const top = Math.max(...q);
  let Z = 0, out = 0;
  q.forEach((l, i) => {
    const w = Math.exp(l - top), r = (x - u * MU[i] * a) / V;
    Z += w; out += w * (t * r - (MU[i] * a + u * sd * sd * r));
  });
  return out / Z;
}
/** Euler from t = 1 to 0 on the shifted schedule; returns [[t, x], ...]. */
export function euler(x, n, s, a) {
  const path = [[1, x]];
  for (let i = 0; i < n; i++) {
    const t = shift(1 - i / n, s), next = shift(1 - (i + 1) / n, s);
    x += (next - t) * velocity(x, t, a);
    path.push([next, x]);
  }
  return path;
}
const inverseNormal = (p) => { let lo = -5, hi = 5; for (let k = 0; k < 40; k++) { const m = (lo + hi) / 2; if (cdf(m) < p) lo = m; else hi = m; } return (lo + hi) / 2; };
function cdf(z) { let s = 0; const n = 200, h = (z + 6) / n; for (let i = 0; i <= n; i++) { const y = -6 + i * h; s += (i === 0 || i === n ? 0.5 : 1) * Math.exp((-y * y) / 2); } return (s * h) / Math.sqrt(2 * Math.PI); }
const STARTS = Array.from({ length: 21 }, (_, i) => inverseNormal((i + 0.5) / 21));

export default function (lab) {
  const [left, right] = lab.row(2);
  const g = lab.canvas({ parent: left, aspect: 0.86, minHeight: 300, maxHeight: 400, label: 'Sample value against noise level: exact flow lines and the Euler path taken by the sampler' });
  const e = lab.canvas({ parent: right, aspect: 0.86, minHeight: 300, maxHeight: 400, label: 'Mean sampling error against shift for the current number of steps' });
  const steps = lab.slider({ label: 'Euler steps', min: 1, max: 40, step: 1, value: 6 });
  const sh = lab.slider({ label: 'Shift s', min: 1, max: 10, step: 0.1, value: 1 });
  const amp = lab.select({ label: 'Detail carried by', options: [['1', '1 pixel'], ['4', '4 pixels'], ['16', '16 pixels']], value: '16' });
  lab.legend([['ink3', 'Exact flow'], ['c1', 'Euler samples'], ['c2', 'Data modes']]);
  const err = lab.readout('Mean error');
  const best = lab.readout('Best shift at this step count');
  const cache = {};
  const exact = (a) => (cache[a] ??= STARTS.map((x) => euler(x, 1200, 3, a)));
  const errorAt = (n, s, a) => { const ref = exact(a); return STARTS.reduce((sum, x, i) => { const p = euler(x, n, s, a); return sum + Math.abs(p[n][1] - ref[i][1200][1]); }, 0) / (STARTS.length * a); };

  lab.draw(() => {
    const c = lab.colors, a = Math.sqrt(+amp.value), n = steps.value, s = sh.value;
    g.clear();
    const Y = 2.3 * Math.max(1, a * 0.72);
    const p = g.plot({ x: [1, 0], y: [-Y, Y], xlabel: 'noise level t  (1 = noise, 0 = image)', ylabel: 'sample value', xticks: [1, 0.75, 0.5, 0.25, 0] });
    for (let i = 0; i <= n; i++) p.line([[shift(1 - i / n, s), -Y], [shift(1 - i / n, s), Y]], { color: c.line2, width: 1 });
    exact(a).forEach((path) => p.line(path.filter((_, i) => i % 8 === 0), { color: c.ink3, width: 1 }));
    STARTS.forEach((x, i) => { if (i % 2 === 0) { const path = euler(x, n, s, a); p.line(path, { color: c.c1, width: 1.8 }); p.points([path[n]], { color: c.c1, r: 4 }); } });
    MU.forEach((m) => { g.ctx.fillStyle = c.c2; g.ctx.fillRect(p.X(0) + 2, p.Y(m * a) - 6, 9, 12); });

    e.clear();
    const S = Array.from({ length: 37 }, (_, i) => 1 + i * 0.25);
    const curve = S.map((v) => [v, errorAt(n, v, a)]);
    const now = errorAt(n, s, a);
    const top = Math.max(0.05, ...curve.map((q) => q[1])) * 1.12;
    const q = e.plot({ x: [1, 10], y: [0, top], xlabel: 'shift s', ylabel: 'mean error (in units of the data)', xticks: [1, 2, 4, 6, 8, 10] });
    q.line(curve, { color: c.accent });
    q.points([[s, now]], { color: c.c1, r: 6 });
    const b = curve.reduce((m, v) => (v[1] < m[1] ? v : m));
    if (n > 1) q.vline(b[0], { label: 'best' });
    err(now.toFixed(3));
    best(n > 1 ? b[0].toFixed(1) : 'none: one step ignores it');
  });
}
