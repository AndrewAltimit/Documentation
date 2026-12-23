// Exact distribution of the number of pulls to the first rare item. Pull n succeeds with
// h(n) = base, then base + ramp * (n - soft + 1) from the soft-pity pull, and 1 at hard pity.
export function chances(base, soft, ramp, hard, max) {
  const cdf = [0];
  let alive = 1, mean = 0;
  for (let n = 1; n <= max; n++) {
    const h = n >= hard ? 1 : Math.min(1, base + (n >= soft ? ramp * (n - soft + 1) : 0));
    mean += alive; alive *= 1 - h; cdf.push(1 - alive);
  }
  return { cdf, mean };
}
const RAMP = 0.06;

export default function (lab) {
  const s = lab.canvas({ aspect: 0.45, minHeight: 280, maxHeight: 400, label: 'Share of players who have the item against number of pulls' });
  const rate = lab.slider({ label: 'Advertised rate', min: 0.002, max: 0.03, step: 0.001, value: 0.006, format: (v) => `${(100 * v).toFixed(1)}%` });
  const hard = lab.slider({ label: 'Hard pity at pull', min: 40, max: 200, step: 5, value: 90, format: String });
  const soft = lab.toggle({ label: 'Soft pity over the last 17 pulls', value: false });
  const price = lab.slider({ label: 'Price per pull', min: 0.5, max: 5, step: 0.1, value: 2, format: (v) => `$${v.toFixed(2)}` });
  const mean = lab.readout('Average pulls');
  const med = lab.readout('Median');
  const nine = lab.readout('1 in 10 needs at least');
  const cost = lab.readout('Average / worst cost');
  lab.legend([['c1', 'With pity'], ['c2', 'Same rate, no pity']]);
  lab.draw(() => {
    const c = lab.colors, max = 250, N = hard.value;
    s.clear();
    const on = chances(rate.value, soft.value ? N - 16 : Infinity, RAMP, N, max), off = chances(rate.value, Infinity, 0, Infinity, max);
    const p = s.plot({ x: [0, max], y: [0, 1], xlabel: 'pulls made', ylabel: 'players who have the item', yfmt: (v) => `${Math.round(v * 100)}%` });
    const steps = (cdf) => cdf.flatMap((v, i) => (i ? [[i, cdf[i - 1]], [i, v]] : [[0, 0]]));
    p.area(steps(on.cdf), { color: c.c1, alpha: 0.12 });
    p.line(steps(off.cdf), { color: c.c2 });
    p.line(steps(on.cdf), { color: c.c1, width: 2.5 });
    p.vline(on.mean, { label: `average ${on.mean.toFixed(0)}` });
    const quantile = (q) => on.cdf.findIndex((v) => v >= q - 1e-12);
    mean(on.mean.toFixed(1)); med(quantile(0.5)); nine(on.cdf.findIndex((v) => v > 0.9 + 1e-12));
    cost(`$${(on.mean * price.value).toFixed(0)} / $${(N * price.value).toFixed(0)}`);
  });
}
