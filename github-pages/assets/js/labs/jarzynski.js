// Overdamped bead dragged by a harmonic trap. Units: trap relaxation time, kT = 1, length sqrt(kT/k).
// dx = -(x - vt) dt + sqrt(2) dB, W = Int -v (x - vt) dt. Moving a trap leaves its free energy unchanged, so dF = 0.
// Exact: W is Gaussian with mean v^2 (tau - 1 + e^-tau) and variance twice the mean.
export const meanWork = (d, tau) => (d / tau) ** 2 * (tau - 1 + Math.exp(-tau));
export function pull(d, tau, gauss) {
  const v = d / tau, n = Math.max(40, Math.ceil(tau / 0.02)), h = tau / n;
  const e = Math.exp(-h), s = Math.sqrt(1 - e * e);
  let y = gauss(), w = 0;                                            // y = x - vt, starting in equilibrium
  for (let i = 0; i < n; i++) { const z = (y + v) * e - v + s * gauss(); w -= (v * h * (y + z)) / 2; y = z; }
  return w;
}
export const normal = (rand) => () => Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());

export default function (lab) {
  const [left, right] = lab.row(2);
  const a = lab.canvas({ parent: left, aspect: 0.8, minHeight: 270, maxHeight: 360, label: 'Histogram of work over many repeated pulls, with the exact Gaussian' });
  const b = lab.canvas({ parent: right, aspect: 0.8, minHeight: 270, maxHeight: 360, label: 'Free-energy estimates against the number of pulls' });
  const gauss = normal(lab.rng(5)), MAX = 20000;
  let works, sum, exp, track, neg;
  const d = lab.slider({ label: 'Distance', min: 1, max: 6, step: 0.5, value: 4, format: (v) => `${v} thermal widths`, onInput: () => reset() });
  const tau = lab.slider({ label: 'Duration', min: -1, max: 1.5, step: 0.1, value: 0.6, format: (v) => `${(10 ** v).toFixed(1)} relaxation times`, onInput: () => reset() });
  lab.legend([['c1', 'Average work'], ['c2', 'Jarzynski estimate']]);
  const n = lab.readout('Pulls'), avg = lab.readout('Average work'), est = lab.readout('Jarzynski estimate of ΔF (true: 0)'), viol = lab.readout('Pulls with W < 0');
  function add(k) {
    for (let i = 0; i < k && works.length < MAX; i++) {
      const w = pull(d.value, 10 ** tau.value, gauss);
      works.push(w); sum += w; exp += Math.exp(-w); if (w < 0) neg++;
      const m = works.length;
      if (m >= (track.length ? track[track.length - 1][0] * 1.06 : 1)) track.push([m, sum / m, -Math.log(exp / m)]);
    }
  }
  function reset() { works = []; track = []; sum = exp = neg = 0; add(300); }
  reset();
  lab.draw(() => {
    const c = lab.colors, m = meanWork(d.value, 10 ** tau.value), sd = Math.sqrt(2 * m), lo = Math.min(-2, m - 4 * sd), hi = m + 4 * sd, B = 36, w = (hi - lo) / B;
    a.clear(); b.clear();
    const h = new Float64Array(B); works.forEach((x) => { const i = Math.floor((x - lo) / w); if (i >= 0 && i < B) h[i]++; });
    const peak = 1 / (sd * Math.sqrt(2 * Math.PI)), p = a.plot({ x: [lo, hi], y: [0, peak * 1.35], xlabel: 'work done on the bead (kT)', ylabel: 'probability density' });
    const { ctx } = a;
    h.forEach((q, i) => { const x = lo + i * w, y = p.Y(Math.min(q / works.length / w, peak * 1.35)); ctx.globalAlpha = 0.4; ctx.fillStyle = x + w / 2 < 0 ? c.c2 : c.c1; ctx.fillRect(p.X(x) + 0.5, y, p.X(x + w) - p.X(x) - 1, p.Y(0) - y); });
    ctx.globalAlpha = 1;
    p.line((x) => peak * Math.exp((-((x - m) ** 2)) / (4 * m)), { color: c.ink2 });
    p.vline(0, { label: 'ΔF = 0' });
    const top = Math.max(1, ...track.filter((q) => q[0] > 5).map((q) => q[1])) * 1.3;
    const q = b.plot({ x: [1, MAX], y: [Math.min(-1, -0.4 * top), top], log: 'x', xlabel: 'number of pulls', ylabel: 'estimate of ΔF (kT)', xfmt: (v) => lab.pow10(Math.log10(v)) });
    q.hline(0, { label: 'true ΔF' });
    q.line(track.map((r) => [r[0], r[1]]), { color: c.c1 }); q.line(track.map((r) => [r[0], r[2]]), { color: c.c2, width: 2.5 });
    const k = works.length;
    n(k.toLocaleString('en')); avg(`${(sum / k).toFixed(2)} kT (exact ${m.toFixed(2)})`); est(`${(-Math.log(exp / k)).toFixed(2)} kT`); viol(`${((100 * neg) / k).toFixed(1)}%`);
  });
  lab.loop(() => add(Math.max(3, Math.min(60, Math.round(40000 / Math.max(40, 10 ** tau.value / 0.02) / 5)))));
  lab.button('Start again', reset);
}
