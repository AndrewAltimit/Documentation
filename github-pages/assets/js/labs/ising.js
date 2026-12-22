// 2D Ising model on an L x L torus, J = k_B = 1. Metropolis (checkerboard sweeps) or
// Wolff cluster updates; the field enters Wolff as an accept step on the whole cluster.
// References: Yang's magnetization and Onsager's energy for the infinite lattice.
export const TC = 2 / Math.log(1 + Math.SQRT2);
export const exactM = (T) => (T < TC ? (1 - Math.sinh(2 / T) ** -4) ** 0.125 : 0);
export function exactE(T) {
  const K = 1 / T, k = (2 * Math.sinh(2 * K)) / Math.cosh(2 * K) ** 2;
  let a = 1, b = Math.sqrt(Math.max(1 - k * k, 1e-24));             // complete elliptic K(k) by the AGM
  for (let i = 0; i < 30; i++) [a, b] = [(a + b) / 2, Math.sqrt(a * b)];
  return -(1 + (2 / Math.PI) * (2 * Math.tanh(2 * K) ** 2 - 1) * (Math.PI / (2 * a))) / Math.tanh(2 * K);
}
export class Ising {
  constructor(L, rand) { this.L = L; this.N = L * L; this.rand = rand; this.s = new Int8Array(this.N); this.stack = new Int32Array(this.N); this.randomize(); }
  randomize() { for (let i = 0; i < this.N; i++) this.s[i] = this.rand() < 0.5 ? 1 : -1; }
  fill(v) { this.s.fill(v); }
  neighbours(i) { const { L, N } = this, x = i % L; return [x ? i - 1 : i + L - 1, x < L - 1 ? i + 1 : i - L + 1, i >= L ? i - L : i + N - L, i < N - L ? i + L : i - N + L]; }
  metropolis(T, h) {
    const { L, N, s, rand } = this;
    const p = [-4, -2, 0, 2, 4].map((nn) => [-1, 1].map((v) => Math.exp((-2 * v * (nn + h)) / T)));  // acceptance by (neighbour sum, spin)
    for (let c = 0; c < 2; c++) for (let y = 0; y < L; y++) {
      const up = y ? -L : N - L, dn = y < L - 1 ? L : L - N;
      for (let x = (y + c) % 2; x < L; x += 2) {
        const i = y * L + x, nn = s[i + up] + s[i + dn] + s[x ? i - 1 : i + L - 1] + s[x < L - 1 ? i + 1 : i - L + 1];
        const a = p[(nn + 4) / 2][(s[i] + 1) / 2];
        if (a >= 1 || rand() < a) s[i] = -s[i];
      }
    }
  }
  wolff(T, h) {
    const { N, s, stack, rand } = this, add = 1 - Math.exp(-2 / T);
    const seed = Math.floor(rand() * N), v = s[seed], members = [seed];
    let n = 1; stack[0] = seed; s[seed] = -v;
    while (n) for (const j of this.neighbours(stack[--n])) if (s[j] === v && rand() < add) { s[j] = -v; stack[n++] = j; members.push(j); }
    if (h && rand() >= Math.exp((-2 * h * v * members.length) / T)) for (const i of members) s[i] = v;
    return members.length;
  }
  /** About one sweep of Wolff updates. The number of clusters is fixed in advance: stopping on a big cluster would bias averages. */
  wolffSweep(T, h) {
    const k = Math.min(200, Math.max(1, Math.round(this.N / (this.mean || this.N))));
    let n = 0; for (let i = 0; i < k; i++) n += this.wolff(T, h);
    this.mean = 0.98 * (this.mean || n / k) + 0.02 * (n / k);
  }
  measure(h) {
    const { L, N, s } = this; let m = 0, e = 0;
    for (let i = 0; i < N; i++) { m += s[i]; e -= s[i] * (s[i % L < L - 1 ? i + 1 : i - L + 1] + s[i < N - L ? i + L : i - N + L]); }
    return { m: m / N, e: (e - h * m) / N };
  }
}

export default function (lab) {
  const L = 128, sim = new Ising(L, lab.rng(7));
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 1, minHeight: 280, maxHeight: 420, label: 'Lattice of up and down spins, showing domains of every size at the critical temperature' });
  const g = lab.canvas({ parent: right, aspect: 1, minHeight: 330, maxHeight: 420, label: 'Magnetization against temperature compared with the exact curve, and magnetization against time' });
  let samples = [], trace = [], sweeps = 0, since = 0, sum = 0, count = 0;
  const settle = () => { since = sum = count = 0; };
  const T = lab.slider({ label: 'Temperature', min: 1, max: 4, step: 0.01, value: 2.27, format: (v) => `${v.toFixed(2)} J/k`, onInput: settle });
  const h = lab.slider({ label: 'Field', min: -0.5, max: 0.5, step: 0.01, value: 0, format: (v) => `${v.toFixed(2)} J`, onInput: settle });
  const rule = lab.select({ label: 'Update rule', options: [['metropolis', 'Metropolis (single spins)'], ['wolff', 'Wolff (whole clusters)']], onChange: settle });
  const start = (f) => () => { f(); trace = []; sweeps = 0; settle(); };
  const outM = lab.readout('Magnetization'), outX = lab.readout('Exact |m|, h = 0'), outE = lab.readout('Energy per spin'), outEx = lab.readout('Exact energy, h = 0');
  const tile = document.createElement('canvas'); tile.width = tile.height = L;
  const tctx = tile.getContext('2d'), img = tctx.createImageData(L, L);

  function step() {
    if (rule.value === 'wolff') sim.wolffSweep(T.value, h.value);
    if (rule.value !== 'wolff' || h.value) sim.metropolis(T.value, h.value);   // in a field most cluster flips are refused
    sweeps++; since++;
    const { m } = sim.measure(h.value);
    trace.push([sweeps, m]);
    if (trace.length > 1200) trace.shift();
    if (since > 150) {                                               // average only after settling
      sum += Math.abs(m); count++;
      if (count >= 50) { const key = T.value; samples = samples.filter((p) => p[0] !== key || p[2] !== h.value); samples.push([key, sum / count, h.value]); }
    }
  }
  for (let i = 0; i < 400; i++) step();

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear();
    const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
    const up = rgb(c.c1), dn = rgb(lab.mix(c.bg, c.c1, 0.12));
    for (let i = 0; i < sim.N; i++) { const q = sim.s[i] > 0 ? up : dn; img.data[4 * i] = q[0]; img.data[4 * i + 1] = q[1]; img.data[4 * i + 2] = q[2]; img.data[4 * i + 3] = 255; }
    tctx.putImageData(img, 0, 0);
    const a = Math.min(s.w, s.h) - 2, x0 = (s.w - a) / 2, y0 = (s.h - a) / 2;
    ctx.imageSmoothingEnabled = false; ctx.drawImage(tile, x0, y0, a, a);
    ctx.lineWidth = 1; ctx.strokeStyle = c.line2; ctx.strokeRect(x0, y0, a, a);

    g.clear();
    const top = g.h * 0.58;
    const p = g.plot({ x: [1, 4], y: [0, 1.05], yticks: [0, 0.5, 1], xlabel: 'temperature (J/k)', ylabel: '|m|: measured (dots), exact at h = 0 (line)', box: { x: 0, y: 0, w: g.w, h: top } });
    p.vline(TC, { label: 'Tc = 2.269' });
    p.line(Array.from({ length: 601 }, (_, i) => { const t = 1 + (i / 600) * 3; return [t, exactM(t)]; }).concat([[TC - 1e-6, exactM(TC - 1e-6)]]).sort((u, v) => u[0] - v[0]), { color: c.ink2 });
    p.points(samples.filter((q) => q[2]).map((q) => [q[0], q[1]]), { color: c.c2 });
    p.points(samples.filter((q) => !q[2]).map((q) => [q[0], q[1]]), { color: c.c1 });
    p.points([[T.value, Math.abs(trace[trace.length - 1]?.[1] ?? 0)]], { color: c.accent, r: 6 });
    const x1 = Math.max(sweeps, 1200);
    const q = g.plot({ x: [x1 - 1200, x1], y: [-1, 1], yticks: [-1, 0, 1], xticks: 4, xlabel: 'sweeps', ylabel: 'magnetization over time', box: { x: 0, y: top, w: g.w, h: g.h - top } });
    q.line(trace, { color: c.c1, width: 1.5 });
    const { m, e } = sim.measure(h.value);
    outM(m.toFixed(3)); outX(exactM(T.value).toFixed(3)); outE(e.toFixed(3)); outEx(exactE(T.value).toFixed(3));
  });
  lab.legend([['c1', 'Spin up; averages at h = 0'], ['c2', 'Averages in a field'], ['accent', 'Now']]);
  lab.loop(() => { for (let i = 0; i < 3; i++) step(); });
  lab.button('Randomize', start(() => sim.randomize()));
  lab.button('All up', start(() => sim.fill(1)));
}
