// How often does the worse model win a benchmark? Model B is truly better than A.
// Each simulated benchmark run draws n questions; per question the pair (A right, B right) is a
// correlated Bernoulli pair. Histogram: 3,000 runs. Curve: normal approximation with the paired SE.
const RUNS = 3000;
export function joint(pa, pb, rho) {
  const sd = Math.sqrt(pa * (1 - pa) * pb * (1 - pb));
  const both = Math.min(pa * pb + rho * sd, pa, pb);       // largest feasible overlap
  return { b: pb - both, a: pa - both, rho: (both - pa * pb) / sd };
}
export const seDiff = (j, n) => Math.sqrt((j.a + j.b - (j.b - j.a) ** 2) / n);
export function phi(z) {                                     // normal CDF, Abramowitz and Stegun 26.2.17
  const t = 1 / (1 + 0.2316419 * Math.abs(z)), d = 0.3989423 * Math.exp((-z * z) / 2);
  const q = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))));
  return z > 0 ? 1 - q : q;
}
// Binomial draw: exact by summation for small n, normal approximation above 400.
function binom(n, p, rand) {
  if (n > 400 && n * p > 20) { const z = Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand()); return Math.max(0, Math.min(n, Math.round(n * p + z * Math.sqrt(n * p * (1 - p))))); }
  let k = 0;
  for (let i = 0; i < n; i++) if (rand() < p) k += 1;
  return k;
}

export default function (lab) {
  const s = lab.canvas({ aspect: 0.46, minHeight: 280, maxHeight: 380, label: 'Distribution of the measured score difference between two models over repeated benchmark runs' });
  const nq = lab.slider({ label: 'Questions', min: 1.5, max: 4, step: 0.05, value: 2.3, format: (v) => Math.round(10 ** v).toLocaleString('en-US') });
  const gap = lab.slider({ label: 'True lead of B', min: 0, max: 10, step: 0.5, value: 3, format: (v) => `${v.toFixed(1)} points` });
  const base = lab.slider({ label: 'Accuracy of A', min: 0.1, max: 0.9, step: 0.01, value: 0.7, format: (v) => `${(100 * v).toFixed(0)}%` });
  const cor = lab.slider({ label: 'Shared difficulty', min: 0, max: 0.9, step: 0.05, value: 0.5, format: (v) => v.toFixed(2) });
  lab.legend([['c1', 'B scores higher (correct ranking)'], ['c2', 'A scores higher or ties']]);
  const wrong = lab.readout('Wrong or tied ranking');
  const ci = lab.readout('95% interval on the gap');
  const need = lab.readout('Questions for 80% power');

  lab.draw(() => {
    const c = lab.colors, n = Math.round(10 ** nq.value), pa = base.value, d = gap.value / 100, pb = Math.min(pa + d, 0.995);
    const j = joint(pa, pb, cor.value), se = seDiff(j, n), rand = lab.rng(11);
    const runs = new Float64Array(RUNS);
    let bad = 0;
    for (let i = 0; i < RUNS; i++) {
      const dis = binom(n, j.a + j.b, rand), up = binom(dis, j.b / (j.a + j.b), rand);
      runs[i] = (2 * up - dis) / n;
      if (runs[i] <= 0) bad += 1;
    }
    s.clear();
    const span = lab.clamp(4 * se + d, 0.03, 0.4);
    // Bins at least one question wide, with an edge just above zero so ties count as wrong.
    const width = Math.max(1, Math.round((span * 2 * n) / 60)) / n, edge = 0.5 / n, bins = new Map();
    runs.forEach((x) => { const b = Math.floor((x - edge) / width); bins.set(b, (bins.get(b) || 0) + 1); });
    const dens = (x) => (100 * width * Math.exp(-0.5 * ((x / 100 - (pb - pa)) / se) ** 2)) / (se * Math.sqrt(2 * Math.PI));
    const top = Math.max(dens((pb - pa) * 100), ...[...bins.values()].map((v) => (100 * v) / RUNS)) * 1.12;
    const p = s.plot({ x: [-span * 100, span * 100], y: [0, top], xlabel: 'measured lead of B over A (percentage points)', ylabel: '% of runs', xfmt: (v) => (v > 0 ? `+${lab.fmt(v)}` : lab.fmt(v)) });
    const { ctx } = s, B = p.box, y0 = B.y + B.h;
    bins.forEach((v, b) => {
      const l = Math.max(p.X(100 * (edge + b * width)), B.x), r = Math.min(p.X(100 * (edge + (b + 1) * width)), B.x + B.w);
      if (r <= l) return;
      const y = p.Y((100 * v) / RUNS);
      ctx.fillStyle = b < 0 ? c.c2 : c.c1;
      ctx.fillRect(l + 0.5, y, Math.max(r - l - 1, 1), y0 - y);
    });
    p.line(dens, { color: c.ink2, width: 1.5 });
    p.vline(0, { color: c.ink2, dash: [] });
    p.vline((pb - pa) * 100, { label: 'true lead' });
    wrong(`${((100 * bad) / RUNS).toFixed(bad < 30 ? 1 : 0)}% of runs`);
    ci(`±${(196 * se).toFixed(1)} points`);
    need(d ? Math.ceil((((1.96 + 0.8416) / (pb - pa)) ** 2) * (seDiff(j, 1) ** 2)).toLocaleString('en-US') : 'no gap to find');
  });
}
