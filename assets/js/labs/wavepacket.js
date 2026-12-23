// One electron on a line: the time-dependent Schroedinger equation, integrated with the
// Strang split-operator method, exp(-iV dt/2h) exp(-iT dt/h) exp(-iV dt/2h), with an FFT
// between position and momentum space. Units: nm, fs, eV. Probability that reaches the ends
// of the grid is absorbed and tallied, so nothing wraps around.
// The prediction beside it is independent: exact plane-wave T(E) from slab transfer
// matrices, averaged over the momentum distribution of the packet.
const HBAR = 0.6582120; // eV fs
const HB2M = 0.0380998; // hbar^2 / 2m for an electron, eV nm^2
const N = 2048, L = 140, DX = L / N, DT = 0.05, GAP = 3, TRAP = 20;
const xs = Float64Array.from({ length: N }, (_, i) => (i - N / 2) * DX);

const cosT = new Float64Array(N / 2), sinT = new Float64Array(N / 2);
for (let i = 0; i < N / 2; i++) { cosT[i] = Math.cos((2 * Math.PI * i) / N); sinT[i] = Math.sin((2 * Math.PI * i) / N); }
function fft(re, im, sign) {
  for (let i = 1, j = 0; i < N; i++) {
    let bit = N >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
  }
  for (let len = 2; len <= N; len <<= 1) {
    const half = len >> 1, step = N / len;
    for (let i = 0; i < N; i += len) for (let k = 0; k < half; k++) {
      const c = cosT[k * step], s = sign * sinT[k * step], a = i + k, b = a + half;
      const xr = re[b] * c - im[b] * s, xi = re[b] * s + im[b] * c;
      re[b] = re[a] - xr; im[b] = im[a] - xi; re[a] += xr; im[a] += xi;
    }
  }
}

/** Slabs [left, right, height] of a preset. A negative height is a well. */
export function slabs(kind, V0, a) {
  if (kind === 'double') return [[-GAP / 2 - a, -GAP / 2, V0], [GAP / 2, GAP / 2 + a, V0]];
  return kind === 'trap' ? [] : [[-a / 2, a / 2, V0]];
}
/** Exact transmission probability of a plane wave with energy E through the slabs. */
export function transmission(E, list) {
  let m = [1, 0, 0, 1], at = list[0][0];
  const k = Math.sqrt(E / HB2M);
  const slab = (w, V) => {
    const d = (E - V) / HB2M, q = Math.sqrt(Math.abs(d)) || 1e-6;
    const C = d > 0 ? Math.cos(q * w) : Math.cosh(q * w), S = d > 0 ? Math.sin(q * w) : Math.sinh(q * w);
    const s = [C, S / q, (d > 0 ? -1 : 1) * q * S, C];
    m = [s[0] * m[0] + s[1] * m[2], s[0] * m[1] + s[1] * m[3], s[2] * m[0] + s[3] * m[2], s[2] * m[1] + s[3] * m[3]];
  };
  for (const [l, r, V] of list) { if (l > at) slab(l - at, 0); slab(r - l, V); at = r; }
  return 4 / ((m[0] + m[3]) ** 2 + (k * m[1] - m[2] / k) ** 2);
}
/** T(E) averaged over the Gaussian momentum distribution of the packet. */
export function packetTransmission(E0, sigma, list) {
  const k0 = Math.sqrt(E0 / HB2M), sk = 1 / (2 * sigma);
  let sum = 0, norm = 0;
  for (let z = -5; z <= 5; z += 0.02) {
    const k = k0 + z * sk, w = Math.exp(-z * z / 2);
    norm += w; if (k > 0) sum += w * transmission(HB2M * k * k, list);
  }
  return sum / norm;
}

export class Packet {
  constructor({ kind, E, V0, a, sigma, x0 = -20 }) {
    const list = slabs(kind, V0, a);
    this.right = list.length ? list[list.length - 1][1] : 0;
    this.left = list.length ? list[0][0] : 0;
    this.V = xs.map((x) => (kind === 'trap' ? Math.min(0.3 * (x / TRAP) ** 2, 1.5)
      : list.reduce((v, [l, r, h]) => v + h * Math.max(0, Math.min(x + DX / 2, r) - Math.max(x - DX / 2, l)) / DX, 0)));
    const k0 = Math.sqrt(E / HB2M);
    const norm = (2 * Math.PI * sigma * sigma) ** -0.25;
    if (kind === 'trap') x0 = 0;
    this.re = xs.map((x) => norm * Math.exp(-(((x - x0) / (2 * sigma)) ** 2)) * Math.cos(k0 * x));
    this.im = xs.map((x) => norm * Math.exp(-(((x - x0) / (2 * sigma)) ** 2)) * Math.sin(k0 * x));
    this.vc = this.V.map((v) => Math.cos((v * DT) / 2 / HBAR));
    this.vs = this.V.map((v) => -Math.sin((v * DT) / 2 / HBAR));
    const kin = (i) => { const k = (2 * Math.PI * (i < N / 2 ? i : i - N)) / L; return (HB2M * k * k * DT) / HBAR; };
    this.kc = xs.map((_, i) => Math.cos(kin(i)) / N);
    this.ks = xs.map((_, i) => -Math.sin(kin(i)) / N);
    this.mask = xs.map((x) => { const d = Math.max(0, Math.abs(x) - 52) / 18; return Math.exp(-0.1 * d * d); });
    this.t = 0; this.outL = 0; this.outR = 0;
  }

  kick() { const { re, im, vc, vs } = this; for (let i = 0; i < N; i++) { const r = re[i]; re[i] = r * vc[i] - im[i] * vs[i]; im[i] = r * vs[i] + im[i] * vc[i]; } }

  step() {
    const { re, im, kc, ks, mask } = this;
    this.kick();
    fft(re, im, -1);
    for (let i = 0; i < N; i++) { const r = re[i]; re[i] = r * kc[i] - im[i] * ks[i]; im[i] = r * ks[i] + im[i] * kc[i]; }
    fft(re, im, 1);
    this.kick();
    for (let i = 0; i < N; i++) {
      if (mask[i] === 1) continue;
      const p = (re[i] * re[i] + im[i] * im[i]) * DX * (1 - mask[i] * mask[i]);
      if (xs[i] < 0) this.outL += p; else this.outR += p;
      re[i] *= mask[i]; im[i] *= mask[i];
    }
    this.t += DT;
  }

  stats() {
    let R = this.outL, T = this.outR, M = 0, x1 = 0, x2 = 0;
    for (let i = 0; i < N; i++) {
      const p = (this.re[i] ** 2 + this.im[i] ** 2) * DX;
      x1 += p * xs[i]; x2 += p * xs[i] * xs[i];
      if (xs[i] > this.right) T += p; else if (xs[i] < this.left) R += p; else M += p;
    }
    return { R, T, M, mean: x1, spread: Math.sqrt(Math.max(x2 - x1 * x1, 0)) };
  }
}

export default function (lab) {
  const s = lab.canvas({ height: 300, label: 'Probability density of an electron wave packet meeting a potential, against position' });
  const g = lab.canvas({ height: 190, label: 'Exact transmission probability against energy, with the energy distribution of the packet' });
  const kind = lab.select({ label: 'Potential', options: [['barrier', 'Barrier'], ['well', 'Well'], ['double', 'Double barrier'], ['trap', 'Harmonic trap']], onChange: preset });
  const eV = (v) => `${v.toFixed(2)} eV`, nm = (v) => `${v.toFixed(1)} nm`;
  const E = lab.slider({ label: 'Packet energy E', min: 0.1, max: 0.6, step: 0.01, value: 0.3, format: eV, onInput: reset });
  const V0 = lab.slider({ label: 'Barrier height or well depth', min: 0, max: 0.6, step: 0.01, value: 0.4, format: eV, onInput: reset });
  const a = lab.slider({ label: 'Barrier or well width', min: 0.2, max: 3, step: 0.1, value: 0.6, format: nm, onInput: reset });
  const sig = lab.slider({ label: 'Packet width', min: 1.5, max: 6, step: 0.1, value: 4, format: nm, onInput: reset });
  const time = lab.readout('Time'), out1 = lab.readout('Transmitted so far'), out2 = lab.readout('Predicted from T(E)');
  const label1 = lab.figure.querySelectorAll('.lab__readouts span');
  let psi, list, predict, track, rest;

  function preset(k) {
    [E.value, V0.value, a.value, sig.value] = { barrier: [0.3, 0.4, 0.6, 4], well: [0.12, 0.4, 1.8, 4], double: [0.26, 0.5, 0.5, 6], trap: [0.3, 0.4, 0.6, 1.9] }[k];
    V0.input.disabled = a.input.disabled = k === 'trap';
    reset();
  }
  function reset() {
    const V = kind.value === 'well' ? -V0.value : V0.value;
    list = slabs(kind.value, V, a.value);
    psi = new Packet({ kind: kind.value, E: E.value, V0: V, a: a.value, sigma: sig.value });
    predict = list.length ? packetTransmission(E.value, sig.value, list) : null;
    track = [[0, 0]]; rest = 0;
    if (lab.reducedMotion) advance(list.length ? 75 : 50);
  }
  function advance(fs) {
    for (let i = Math.round(fs / DT); i > 0; i--) psi.step();
    track.push([psi.t, psi.stats().mean]);
  }
  reset();

  lab.draw(() => {
    const c = lab.colors, trap = kind.value === 'trap', st = psi.stats();
    s.clear();
    const lo = kind.value === 'well' ? -0.65 : 0;
    const p = s.plot({ x: [-42, 42], y: [lo, 1.2], xlabel: 'position (nm)', ylabel: 'energy (eV); dashed: mean energy of the packet' });
    const pts = (f) => { const o = []; for (let i = 0; i < N; i++) if (Math.abs(xs[i]) < 43) o.push([xs[i], f(i)]); return o; };
    const pot = trap ? pts((i) => psi.V[i]) : [[-43, 0], ...list.flatMap(([l, r, h]) => [[l, 0], [l, h], [r, h], [r, 0]]), [43, 0]];
    p.area(pot, { color: c.ink3, alpha: 0.28 });
    p.line(pot, { color: c.ink2, width: 1.6 });
    p.hline(E.value);
    const k = 0.28 * Math.sqrt(2 * Math.PI) * sig.value; // initial peak drawn 0.28 eV tall
    p.line(pts((i) => E.value + psi.re[i] * Math.sqrt(k) * 0.4), { color: c.c2, width: 1 });
    const dens = pts((i) => E.value + (psi.re[i] ** 2 + psi.im[i] ** 2) * k);
    p.area(dens, { color: c.c1, alpha: 0.3, baseline: E.value });
    p.line(dens, { color: c.c1 });

    g.clear();
    if (trap) {
      const w = Math.sqrt((4 * 0.3 * HB2M) / (TRAP * TRAP)) / HBAR, amp = (Math.sqrt(E.value / 0.3)) * TRAP;
      const q = g.plot({ x: [0, 800], y: [-32, 32], yticks: [-30, -15, 0, 15, 30], xlabel: 'time (fs)', ylabel: 'mean position (nm); dashed: classical particle' });
      q.line((t) => amp * Math.sin(w * t), { color: c.ink2, dash: [5, 5], width: 1.5 });
      q.line(track, { color: c.c1, width: 2.4 });
      out1(`${st.mean.toFixed(1)} nm`); out2(`${st.spread.toFixed(1)} nm`);
    } else {
      const q = g.plot({ x: [0, 1], y: [0, 1], yticks: [0, 0.5, 1], xlabel: 'energy (eV)', ylabel: 'transmission probability T(E); shaded: packet energies' });
      const sk = 1 / (2 * sig.value), k0 = Math.sqrt(E.value / HB2M);
      q.area((e) => (e <= 0 ? 0 : 0.85 * Math.exp(-(((Math.sqrt(e / HB2M) - k0) / sk) ** 2) / 2) * Math.sqrt(E.value / e)), { color: c.c1, alpha: 0.25 });
      q.line((e) => (e <= 0 ? 0 : transmission(e, list)), { color: c.c4, width: 2.4 });
      out1(`${(100 * st.T).toFixed(1)}%`); out2(`${(100 * predict).toFixed(1)}%`);
    }
    label1[1].firstChild.data = trap ? 'Mean position' : 'Transmitted so far';
    label1[2].firstChild.data = trap ? 'Spread' : 'Predicted from T(E)';
    time(`${psi.t.toFixed(0)} fs`);
  });
  lab.legend([['c1', 'Probability density'], ['c2', 'Real part of the wave function'], ['c4', 'Transmission']]);
  lab.loop((dt) => {
    if (rest > 0) { rest -= dt; if (rest <= 0) reset(); return; }
    advance(Math.max(DT, dt * 45));
    if (psi.t > (list.length ? 260 : 800)) rest = 2.5;
  });
  lab.button('Restart', reset);
}
