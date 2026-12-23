// Monte Carlo central limit theorem. Draws 20,000 sums of n independent values
// and standardises each with the exact mean and variance of the source, so the
// histogram is compared with the standard normal and nothing is fitted.
// The Cauchy source has no mean or variance; there the sample mean is scaled so
// that its quartiles would match a normal's.
const T = 20000;
const COUNTS = [1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 70, 100];
const gauss = (u) => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u());
const E = Math.E;
// draw, mean, sd, skewness; step = spacing of a lattice distribution; pdf or pmf for the left panel
export const SOURCES = {
  Exponential: { draw: (u) => -Math.log(1 - u()), m: 1, sd: 1, skew: 2, x: [0, 5], pdf: (x) => Math.exp(-x) },
  'Fair die': { draw: (u) => 1 + Math.floor(6 * u()), m: 3.5, sd: Math.sqrt(35 / 12), skew: 0, step: 1, x: [0, 7], pmf: [1, 2, 3, 4, 5, 6].map((k) => [k, 1 / 6]) },
  'Rare event (p = 0.05)': { draw: (u) => (u() < 0.05 ? 1 : 0), m: 0.05, sd: Math.sqrt(0.0475), skew: 0.9 / Math.sqrt(0.0475), step: 1, x: [-0.5, 1.5], pmf: [[0, 0.95], [1, 0.05]] },
  'U-shaped': { draw: (u) => Math.cos(Math.PI * u()), m: 0, sd: Math.SQRT1_2, skew: 0, x: [-1, 1], pdf: (x) => 1 / (Math.PI * Math.sqrt(Math.max(1 - x * x, 1e-3))) },
  'Log-normal (long tail)': { draw: (u) => Math.exp(gauss(u)), m: Math.sqrt(E), sd: Math.sqrt((E - 1) * E), skew: (E + 2) * Math.sqrt(E - 1), x: [0, 8], pdf: (x) => (x > 0 ? Math.exp(-(Math.log(x) ** 2) / 2) / (x * Math.sqrt(2 * Math.PI)) : 0) },
  'Cauchy (no variance)': { draw: (u) => Math.tan(Math.PI * (u() - 0.5)), cauchy: true, x: [-8, 8], pdf: (x) => 1 / (Math.PI * (1 + x * x)) },
};
export const Phi = (z) => { // Abramowitz and Stegun 26.2.17, error below 1e-7
  const t = 1 / (1 + 0.2316419 * Math.abs(z));
  const q = (Math.exp((-z * z) / 2) / Math.sqrt(2 * Math.PI)) * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  return z > 0 ? 1 - q : q;
};

export function simulate(src, n, u) {
  const z = new Float64Array(T);
  for (let i = 0; i < T; i++) {
    let sum = 0;
    for (let j = 0; j < n; j++) sum += src.draw(u);
    z[i] = src.cauchy ? (0.67449 * sum) / n : (sum - n * src.m) / (src.sd * Math.sqrt(n));
  }
  z.sort();
  let gap = 0, tail = 0;
  for (let i = 0; i < T;) { // supremum of |F_n - Phi|, checking both sides of each jump
    let j = i; while (j < T && z[j] - z[i] < 1e-9) j++;
    const p = Phi(z[i]);
    gap = Math.max(gap, Math.abs(i / T - p), Math.abs(j / T - p));
    if (z[i] > 3) tail += j - i;
    i = j;
  }
  return { z, gap, tail: tail / T };
}

export default function (lab) {
  const [l, r] = lab.row(2);
  const opt = { aspect: 0.75, minHeight: 250, maxHeight: 340 };
  const a = lab.canvas({ ...opt, parent: l, label: 'Distribution of a single draw from the chosen source' });
  const b = lab.canvas({ ...opt, parent: r, label: 'Histogram of standardised sums of n draws, against the normal density' });
  let seed = 1, key = '', res;
  const kind = lab.select({ label: 'Each value drawn from', options: Object.keys(SOURCES), value: 'Exponential' });
  const n = lab.slider({ label: 'Values in each sum, n', min: 0, max: COUNTS.length - 1, step: 1, value: 4, format: (i) => COUNTS[i] });
  lab.button('Draw again', () => { seed++; });
  lab.legend([['c1', 'Source'], ['c2', 'Sums of n values, 20,000 of them'], ['ink', 'Normal']]);
  const skew = lab.readout('Skewness of the sum'), gap = lab.readout('Largest gap in cumulative probability'), tail = lab.readout('Beyond +3 on the axis');

  lab.draw(() => {
    const c = lab.colors, src = SOURCES[kind.value], N = COUNTS[n.value];
    const k = `${kind.value}|${N}|${seed}`;
    if (k !== key) { res = simulate(src, N, lab.rng(seed * 7919 + N)); key = k; }
    a.clear();
    const top = src.pmf ? 1 : 1.05;
    const p = a.plot({ x: src.x, y: [0, src.pmf ? (src.pmf.length > 2 ? 0.4 : top) : src.cauchy ? 0.4 : top], xlabel: 'one value', ylabel: src.pmf ? 'probability' : 'density' });
    if (src.pmf) src.pmf.forEach(([v, q]) => { p.line([[v, 0], [v, q]], { color: c.c1, width: 7 }); });
    else { p.area(src.pdf, { color: c.c1 }); p.line(src.pdf, { color: c.c1 }); }
    if (!src.cauchy) p.vline(src.m, { label: 'mean' });

    b.clear();
    const q = b.plot({ x: [-4, 4], y: [0, 0.6], xlabel: src.cauchy ? 'mean of n values, rescaled' : 'sum, in standard deviations from its mean', ylabel: 'density' });
    // For a lattice source use bins that hold a whole number of lattice points, or the bars alias.
    const lat = src.step ? src.step / (src.sd * Math.sqrt(N)) : 0;
    const w = lat ? lat * Math.max(1, Math.round(0.2 / lat)) : 0.2;
    const at = lat ? (-N * src.m) / (src.sd * Math.sqrt(N)) - lat / 2 : 0;
    const bins = new Map();
    for (const v of res.z) if (Math.abs(v) < 5) { const i = Math.floor((v - at) / w); bins.set(i, (bins.get(i) || 0) + 1); }
    for (const [i, m] of bins) { const x0 = at + i * w, h = m / (T * w); q.area([[x0 + w * 0.04, h], [x0 + w * 0.96, h]], { color: c.c2, alpha: 0.6 }); }
    q.line((x) => Math.exp((-x * x) / 2) / Math.sqrt(2 * Math.PI), { color: c.ink, width: 2 });
    skew(src.cauchy ? 'does not exist' : lab.fmt(src.skew / Math.sqrt(N), 2));
    gap(`${(100 * res.gap).toFixed(1)} points`);
    tail(`${(100 * res.tail).toFixed(2)}% (normal: 0.13%)`);
  });
}
