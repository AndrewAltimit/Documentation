// Euclidean scalar field on an N x N periodic lattice, spacing a = 1:
//   S = sum_x [ (1/2) sum_mu (phi(x+mu) - phi(x))^2 + (1/2) m^2 phi^2 + (lambda/4!) phi^4 ].
// Heat bath for the quadratic part with a Metropolis accept for the quartic, alternated with
// over-relaxation. The mass is read from the zero-momentum correlator C(t) ~ cosh(E(N/2 - t)).
const N = 40, V = N * N, HALF = N / 2;
/** Energy of a zero-momentum particle for bare mass m: 2 cosh E = 2 + m^2. */
export const energy = (m) => 2 * Math.asinh(m / 2);
/** Free correlator of the field averaged over a line of N sites. */
export const freeC = (t, m) => { const E = energy(m); return Math.cosh(E * (HALF - t)) / (2 * N * Math.sinh(E) * Math.sinh(E * HALF)); };
/** <phi^2> of the free lattice theory. */
export function tadpole(m2) {
  let g = 0;
  const k = Array.from({ length: N }, (_, i) => 4 * Math.sin((Math.PI * i) / N) ** 2);
  for (const a of k) for (const b of k) g += 1 / (m2 + a + b);
  return g / V;
}
/** Mass with the one-loop tadpole inserted self-consistently: M^2 = m^2 + (lambda/2) <phi^2>_M. */
export function gapMass(m, lam) {
  let lo = m * m, hi = m * m + 2 * lam + 1;
  for (let i = 0; i < 50; i++) { const M = (lo + hi) / 2; if (M < m * m + (lam / 2) * tadpole(M)) lo = M; else hi = M; }
  return Math.sqrt((lo + hi) / 2);
}
export class Field {
  constructor(rand) { this.rand = rand; this.f = new Float64Array(V); this.spare = null; }
  gauss() {
    if (this.spare !== null) { const g = this.spare; this.spare = null; return g; }
    const r = Math.sqrt(-2 * Math.log(1 - this.rand())), a = 2 * Math.PI * this.rand();
    this.spare = r * Math.sin(a); return r * Math.cos(a);
  }
  sweep(m2, lam, relax) {
    const { f, rand } = this, A = 4 + m2, sd = 1 / Math.sqrt(A), q = lam / 24;
    for (let c = 0; c < 2; c++) for (let y = 0; y < N; y++) {
      const row = y * N, up = (y ? y - 1 : N - 1) * N, dn = (y < N - 1 ? y + 1 : 0) * N;
      for (let x = (y + c) % 2; x < N; x += 2) {
        const i = row + x, mean = (f[up + x] + f[dn + x] + f[row + (x ? x - 1 : N - 1)] + f[row + (x < N - 1 ? x + 1 : 0)]) / A;
        const old = f[i], v = relax ? 2 * mean - old : mean + sd * this.gauss();
        if (!q || rand() < Math.exp(q * (old ** 4 - v ** 4))) f[i] = v;
      }
    }
  }
  /** Zero-momentum correlator, averaged over origins and both lattice directions. */
  correlator() {
    const { f } = this, r = new Float64Array(N), c = new Float64Array(N), out = new Float64Array(HALF + 1);
    for (let i = 0; i < V; i++) { r[(i / N) | 0] += f[i] / N; c[i % N] += f[i] / N; }
    for (let t = 0; t <= HALF; t++) { let s = 0; for (let i = 0; i < N; i++) { const j = (i + t) % N; s += r[i] * r[j] + c[i] * c[j]; } out[t] = s / (2 * N); }
    return out;
  }
}
/** Least-squares energy from C(1..8): periodic cosh form, free amplitude. The noise on C is nearly independent of t, so absolute residuals. */
export function fitEnergy(C) {
  const cost = (E) => {
    let gg = 0, gc = 0, cc = 0;
    for (let t = 1; t <= 8; t++) { const g = Math.cosh(E * (HALF - t)) / Math.cosh(E * (HALF - 1)); gg += g * g; gc += g * C[t]; cc += C[t] * C[t]; }
    return cc - (gc * gc) / gg;
  };
  let best = 0.05;
  for (let step = 0.05, lo = 0.05, hi = 2.5; step > 1e-4; step /= 8) {
    for (let E = lo; E <= hi; E += step) if (cost(E) < cost(best)) best = E;
    lo = Math.max(best - step, 0.01); hi = best + step;
  }
  return best;
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.9, minHeight: 290, maxHeight: 390, label: 'One field configuration on the lattice, colour showing the sign and size of the field' });
  const g = lab.canvas({ parent: right, aspect: 0.9, minHeight: 310, maxHeight: 390, label: 'Correlator against separation on a log scale, measured and predicted' });
  const mass = lab.slider({ label: 'Mass in the Lagrangian, m', min: 0.15, max: 1, step: 0.05, value: 0.3, format: (v) => `${v.toFixed(2)} / a`, onInput: restart });
  const coup = lab.slider({ label: 'Coupling λ', min: 0, max: 6, step: 0.25, value: 0, format: (v) => v.toFixed(2), onInput: restart });
  lab.legend([['c1', 'measured'], ['ink3', 'free particle of mass m'], ['c2', 'mass with loop correction']]);
  const got = lab.readout('Measured mass × a'), want = lab.readout('Predicted'), nconf = lab.readout('Configurations');
  const BIN = 200;
  const im = document.createElement('canvas'); im.width = im.height = N;
  let field, sum, bin, bins, fits, count, M;
  function advance(n) {
    for (let k = 0; k < n; k++) {
      field.sweep(mass.value ** 2, coup.value, false); field.sweep(mass.value ** 2, coup.value, true);
      const C = field.correlator();
      for (let t = 0; t <= HALF; t++) { sum[t] += C[t]; bin[t] += C[t] / BIN; }
      if (++count % BIN === 0) { bins.push(bin); fits.push(fitEnergy(bin)); bin = new Float64Array(HALF + 1); }
    }
  }
  function restart() {
    field = new Field(lab.rng(11)); sum = new Float64Array(HALF + 1); bin = new Float64Array(HALF + 1); bins = []; fits = []; count = 0;
    for (let i = 0; i < 150; i++) { field.sweep(mass.value ** 2, coup.value, false); field.sweep(mass.value ** 2, coup.value, true); }   // thermalize
    M = coup.value ? gapMass(mass.value, coup.value) : mass.value;
    advance(2 * BIN);
  }
  restart();
  const hex = (h) => { const v = parseInt(h.replace('#', ''), 16); return [v >> 16, (v >> 8) & 255, v & 255]; };

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), px = im.getContext('2d'), data = px.createImageData(N, N);
    const base = hex(c.bg), pos = hex(c.c2), neg = hex(c.c1);
    field.f.forEach((v, i) => { const w = Math.min(Math.abs(v) / 1.8, 1), to = v > 0 ? pos : neg; for (let k = 0; k < 3; k++) data.data[4 * i + k] = base[k] + w * (to[k] - base[k]); data.data[4 * i + 3] = 255; });
    px.putImageData(data, 0, 0);
    const z = Math.min(s.w, s.h - 26), x0 = (s.w - z) / 2;
    ctx.imageSmoothingEnabled = false; ctx.drawImage(im, x0, 22, z, z);
    ctx.strokeStyle = c.line2; ctx.lineWidth = 1; ctx.strokeRect(x0, 22, z, z);
    s.text('field φ (blue < 0 < orange)', x0, 14, { color: c.ink2 });

    g.clear();
    const C = Array.from(sum, (v) => v / count), T = 12;
    const top = 10 ** Math.ceil(Math.log10(Math.max(freeC(0, mass.value), C[0]))), low = top / 1e4;
    const p = g.plot({ x: [0, T + 0.5], y: [low, top], log: 'y', xticks: [0, 2, 4, 6, 8, 10, 12], xlabel: 'separation t (lattice units)', ylabel: 'correlator C(t)', yfmt: (v) => lab.pow10(Math.log10(v)) });
    const curve = (m) => Array.from({ length: 61 }, (_, i) => [(i * T) / 60, freeC((i * T) / 60, m)]);
    p.line(curve(mass.value), { color: c.ink3, dash: [5, 5] });
    if (coup.value) p.line(curve(M), { color: c.c2 });
    for (let t = 0; t <= T; t++) {
      const v = bins.reduce((a, b) => a + (b[t] - C[t]) ** 2, 0), e = Math.sqrt(v / bins.length / Math.max(bins.length - 1, 1));
      p.line([[t, Math.max(C[t] - e, low / 10)], [t, C[t] + e]], { color: c.c1, width: 2 });
    }
    p.points(C.slice(0, T + 1).map((v, t) => [t, v]).filter(([, v]) => v > low));
    const E = fitEnergy(C), mu = fits.reduce((a, b) => a + b, 0) / fits.length;
    const err = Math.sqrt(fits.reduce((a, b) => a + (b - mu) ** 2, 0) / fits.length / Math.max(fits.length - 1, 1));
    got(`${E.toFixed(3)} ± ${err.toFixed(3)}`);
    want(coup.value ? `${energy(M).toFixed(3)} (free: ${energy(mass.value).toFixed(3)})` : energy(mass.value).toFixed(3));
    nconf(count.toLocaleString('en-US'));
  });
  lab.loop(() => { if (count < 60000) advance(10); });
  lab.button('Restart', restart);
}
