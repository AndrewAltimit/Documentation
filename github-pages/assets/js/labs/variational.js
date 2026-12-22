// Variational Monte Carlo for the helium atom (Z = 2, atomic units, fixed nucleus). Trial function
//   psi = exp(-z (r1 + r2)) * exp(r12 / (2 (1 + b r12)))     the second factor is optional
// sampled by Metropolis on psi^2, with the exact local energy H psi / psi. The curve is independent
// of the sampling: the same expectation value by quadrature over r1, r2 and r12.
// Checks: without the correlation factor E = z^2 - 27 z / 8, least at z = 27/16 (-2.84766).
const EXACT = -2.903724, HF = -2.861680, WALKERS = 600;

export function localEnergy(z, b, r1, r2, r12, on) {
  let e = (z - 2) * (1 / r1 + 1 / r2) + 1 / r12 - z * z;
  if (on) {
    const c = (r1 * r1 + r2 * r2 - r12 * r12) / (2 * r1 * r2), q = 1 + b * r12, f = 1 / (2 * q * q);
    e += f * ((z * (r1 + r2) * (1 - c)) / r12 - f - 2 / r12 + (2 * b) / q);
  }
  return e;
}
const amp2 = (z, b, r1, r2, r12, on) => Math.exp(-2 * z * (r1 + r2) + (on ? r12 / (1 + b * r12) : 0));

// 12-point Gauss-Legendre rule on [0, 1]
const GX = [0.1252334085, 0.3678314990, 0.5873179543, 0.7699026742, 0.9041172564, 0.9815606342];
const GW = [0.2491470458, 0.2334925365, 0.2031674267, 0.1600783285, 0.1069393260, 0.0471753364];
const rule = GX.flatMap((x, i) => [[(1 + x) / 2, GW[i] / 2], [(1 - x) / 2, GW[i] / 2]]);
/** <H> by quadrature: r1 > r2, volume element r1 r2 r12 dr1 dr2 dr12. */
export function energy(z, b, on) {
  let num = 0, den = 0;
  const span = 6 / z;
  for (let panel = 0; panel < 2; panel++) for (const [u, wu] of rule) {
    const r1 = span * (panel + u);
    for (const [v, wv] of rule) {
      const r2 = r1 * v;
      for (const [t, wt] of rule) {
        const r12 = r1 - r2 + 2 * r2 * t;
        const w = wu * wv * r1 * wt * 2 * r2 * r1 * r2 * r12 * amp2(z, b, r1, r2, r12, on);
        num += w * localEnergy(z, b, r1, r2, r12, on); den += w;
      }
    }
  }
  return num / den;
}

/** An ensemble of walkers, each holding both electrons. */
export function sampler(seed, random) {
  const rnd = random(seed), W = Float64Array.from({ length: WALKERS * 6 }, () => 1.6 * (rnd() - 0.5));
  const radii = (o) => [Math.hypot(W[o], W[o + 1], W[o + 2]), Math.hypot(W[o + 3], W[o + 4], W[o + 5]), Math.hypot(W[o] - W[o + 3], W[o + 1] - W[o + 4], W[o + 2] - W[o + 5])];
  return {
    sweep(z, b, on, each) {
      for (let i = 0; i < WALKERS; i++) {
        const o = 6 * i;
        for (let e = 0; e < 2; e++) {
          const before = amp2(z, b, ...radii(o), on), keep = W.slice(o + 3 * e, o + 3 * e + 3);
          for (let k = 0; k < 3; k++) W[o + 3 * e + k] += (2.2 / z) * (rnd() - 0.5);
          if (rnd() * before > amp2(z, b, ...radii(o), on)) W.set(keep, o + 3 * e);
        }
        if (each) { const [r1, r2, r12] = radii(o); each(localEnergy(z, b, r1, r2, r12, on), (r1 * r1 + r2 * r2 - r12 * r12) / (2 * r1 * r2)); }
      }
    },
  };
}

const BINS = 16;
export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.85, minHeight: 300, maxHeight: 370, label: 'Variational energy of helium against effective charge' });
  const g = lab.canvas({ parent: right, aspect: 0.85, minHeight: 300, maxHeight: 370, label: 'Distribution of the angle between the two electrons' });
  let mc, n, sum, sum2, blocks, bins, curve, best;
  const restart = () => {
    mc = sampler(7, lab.rng); n = sum = sum2 = 0; blocks = []; bins = new Float64Array(BINS);
    for (let i = 0; i < 60; i++) mc.sweep(z.value, beta(), corr.value);
    for (let i = 0; i < 40; i++) measure();
  };
  const recurve = () => {
    curve = Array.from({ length: 121 }, (_, i) => { const x = 1.2 + i * 0.01; return [x, energy(x, beta(), corr.value)]; });
    best = curve.reduce((m, p) => (p[1] < m[1] ? p : m));
    restart();
  };
  const z = lab.slider({ label: 'Effective charge ζ', min: 1.2, max: 2.4, step: 0.01, value: 1.69, format: (v) => v.toFixed(2), onInput: restart });
  const corr = lab.toggle({ label: 'Let the electrons avoid each other', value: false, onChange: recurve });
  const b = lab.slider({ label: 'Avoidance range 1/b', min: 0.8, max: 8, step: 0.1, value: 2.9, format: (v) => `${v.toFixed(1)} bohr`, onInput: recurve });
  const beta = () => 1 / b.value;
  const oE = lab.readout('Sampled energy'), oX = lab.readout('Quadrature'), oS = lab.readout('Spread of local energy'), oC = lab.readout('Correlation energy recovered');
  function measure() {
    let m = 0;
    mc.sweep(z.value, beta(), corr.value, (e, c) => { m += e; sum += e; sum2 += e * e; n++; bins[Math.min(BINS - 1, Math.floor(((c + 1) / 2) * BINS))]++; });
    blocks.push(m / WALKERS);
  }
  /** Standard error from averages over long blocks, which absorbs the correlation between sweeps. */
  function stderr() {
    const size = Math.max(1, Math.floor(blocks.length / 20)), m = [];
    for (let i = 0; i + size <= blocks.length; i += size) m.push(blocks.slice(i, i + size).reduce((a, x) => a + x, 0) / size);
    const mean = m.reduce((a, x) => a + x, 0) / m.length;
    return Math.sqrt(m.reduce((a, x) => a + (x - mean) ** 2, 0) / (m.length - 1) / m.length);
  }
  recurve();

  lab.draw(() => {
    const c = lab.colors, E = sum / n, err = stderr();
    s.clear();
    const p = s.plot({ x: [1.2, 2.4], y: [-2.93, -2.6], xlabel: 'effective charge ζ', ylabel: 'energy (hartree)', yticks: [-2.9, -2.8, -2.7, -2.6], yfmt: (v) => v.toFixed(1) });
    p.area([[1.2, EXACT], [2.4, EXACT]], { color: c.ink3, alpha: 0.18, baseline: -2.93 });
    p.hline(EXACT, { color: c.ink2, dash: [] });
    p.hline(HF);
    s.text('Hartree–Fock limit', p.X(2.38), p.Y(HF) - 5, { size: 12, color: c.ink2, align: 'right' });
    s.text('exact: nothing gets below', p.X(1.22), p.Y(EXACT) + 13, { size: 12, color: c.ink2 });
    p.line(curve, { color: c.c1 });
    p.line([[z.value, E - 2 * err], [z.value, E + 2 * err]], { color: c.c2, width: 3 });
    p.points([[z.value, E]], { color: c.c2, r: 5.5 });
    g.clear();
    const q = g.plot({ x: [-1, 1], y: [0, 1.6], xlabel: 'cos θ, angle between the electrons', ylabel: 'probability, relative to independent electrons', xticks: [-1, -0.5, 0, 0.5, 1], yticks: [0, 0.5, 1, 1.5] });
    Array.from(bins).forEach((k, i) => { const x0 = -1 + (2 * i) / BINS + 0.012, x1 = -1 + (2 * (i + 1)) / BINS - 0.012, y = (k / n) * BINS; q.area([[x0, y], [x1, y]], { color: c.c2, alpha: 0.55 }); });
    q.hline(1);
    g.text('opposite sides', q.X(-0.97), q.Y(1.45), { size: 12, color: c.ink2 });
    g.text('same side', q.X(0.97), q.Y(1.45), { size: 12, color: c.ink2, align: 'right' });
    oE(`${E.toFixed(4)} ± ${err.toFixed(4)} Ha`);
    oX(`${energy(z.value, beta(), corr.value).toFixed(4)} Ha (curve bottoms at ${best[1].toFixed(4)}, ζ = ${best[0].toFixed(2)})`);
    oS(`${Math.sqrt(sum2 / n - E * E).toFixed(2)} Ha`);
    const frac = (HF - energy(z.value, beta(), corr.value)) / (HF - EXACT);
    oC(frac > 0 ? `${(100 * frac).toFixed(0)}%` : 'none');
  });
  lab.loop(() => { if (blocks.length < 4000) for (let i = 0; i < 3; i++) measure(); });
}
