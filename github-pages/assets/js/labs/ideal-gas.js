// Elastic hard discs (m = 1) in a box, moved with a short fixed step; overlapping pairs that
// approach exchange momentum along the line of centres, so energy is conserved exactly.
// k_B T = kinetic energy per disc. Reference: 2D Maxwell-Boltzmann f(v) = (v/kT) exp(-v^2/2kT).
export const W = 1.5, H = 1;
export class Gas {
  constructor(n, r, kind, rand) {
    Object.assign(this, { n, r, t: 0, hits: 0, impulse: 0 });
    this.x = new Float64Array(n); this.y = new Float64Array(n); this.u = new Float64Array(n); this.v = new Float64Array(n);
    const cols = Math.ceil(Math.sqrt((n * W) / H)), rows = Math.ceil(n / cols);
    for (let i = 0; i < n; i++) {                                    // jittered lattice: no initial overlaps
      const a = W / cols, b = H / rows, j = (z) => (rand() - 0.5) * Math.max(0, z - 2.05 * r);
      this.x[i] = ((i % cols) + 0.5) * a + j(a); this.y[i] = (Math.floor(i / cols) + 0.5) * b + j(b);
      const th = 2 * Math.PI * rand();
      let sp = Math.SQRT2;                                           // every start has kT = 1 before rescaling
      if (kind === 'hot') sp = this.x[i] < W / 5 ? Math.sqrt(10) : 0;
      if (kind === 'streams') { this.u[i] = i % 2 ? Math.SQRT2 : -Math.SQRT2; this.v[i] = 0.02 * (rand() - 0.5); } else { this.u[i] = sp * Math.cos(th); this.v[i] = sp * Math.sin(th); }
    }
    const f = 1 / Math.sqrt(this.kT()); for (let i = 0; i < n; i++) { this.u[i] *= f; this.v[i] *= f; }
  }
  kT() { let e = 0; for (let i = 0; i < this.n; i++) e += this.u[i] ** 2 + this.v[i] ** 2; return e / (2 * this.n); }
  step(dt) {
    const { n, r, x, y, u, v } = this;
    for (let i = 0; i < n; i++) {
      x[i] += u[i] * dt; y[i] += v[i] * dt;
      if ((x[i] < r && u[i] < 0) || (x[i] > W - r && u[i] > 0)) { this.impulse += 2 * Math.abs(u[i]); u[i] = -u[i]; }
      if ((y[i] < r && v[i] < 0) || (y[i] > H - r && v[i] > 0)) { this.impulse += 2 * Math.abs(v[i]); v[i] = -v[i]; }
    }
    const s = Math.max(2 * r, 0.03), nx = Math.ceil(W / s) + 1, ny = Math.ceil(H / s) + 1;
    const head = new Int32Array(nx * ny).fill(-1), next = new Int32Array(n);
    for (let i = 0; i < n; i++) {
      const cx = Math.max(0, Math.min(nx - 1, Math.floor(x[i] / s))), cy = Math.max(0, Math.min(ny - 1, Math.floor(y[i] / s)));
      for (let a = Math.max(0, cx - 1); a <= Math.min(nx - 1, cx + 1); a++) for (let b = Math.max(0, cy - 1); b <= Math.min(ny - 1, cy + 1); b++) {
        for (let j = head[b * nx + a]; j >= 0; j = next[j]) {
          const dx = x[i] - x[j], dy = y[i] - y[j], d2 = dx * dx + dy * dy;
          if (d2 >= 4 * r * r || d2 === 0) continue;
          const k = ((u[i] - u[j]) * dx + (v[i] - v[j]) * dy) / d2;
          if (k >= 0) continue;                                      // already separating
          u[i] -= k * dx; v[i] -= k * dy; u[j] += k * dx; v[j] += k * dy; this.hits++;
        }
      }
      next[i] = head[cy * nx + cx]; head[cy * nx + cx] = i;
    }
    this.t += dt;
  }
  /** Measured P A / N k T from wall impulses, using the area open to disc centres. */
  z() { const a = W - 2 * this.r, b = H - 2 * this.r; return ((this.impulse / this.t / (2 * (a + b))) * a * b) / (this.n * this.kT()); }
}

export default function (lab) {
  const N = 400, BINS = 24, VMAX = 4.2;
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.69, minHeight: 220, label: 'Box of moving hard discs coloured by speed' });
  const g = lab.canvas({ parent: right, aspect: 0.69, minHeight: 260, label: 'Histogram of disc speeds approaching the two-dimensional Maxwell-Boltzmann curve' });
  const kind = lab.select({ label: 'Start', options: [['same', 'All the same speed'], ['streams', 'Two opposed streams'], ['hot', 'Hot corner, rest frozen']], onChange: () => reset() });
  const rad = lab.slider({ label: 'Disc diameter', min: 0.006, max: 0.03, step: 0.002, value: 0.014, format: (v) => `${(v * 100).toFixed(1)}% of height`, onInput: () => reset() });
  lab.legend([['c1', 'Measured speeds'], ['c2', 'Maxwell–Boltzmann, 2D']]);
  const hits = lab.readout('Collisions per disc'), ratio = lab.readout('Mean / rms speed (0.886 in equilibrium)'), press = lab.readout('PA / NkT from wall hits');
  let gas, hist, weight;
  function count(decay) {
    for (let b = 0; b < BINS; b++) hist[b] *= decay;
    weight = weight * decay + N;
    for (let i = 0; i < N; i++) { const b = Math.floor((Math.hypot(gas.u[i], gas.v[i]) / VMAX) * BINS); if (b < BINS) hist[b]++; }
  }
  function reset() { gas = new Gas(N, rad.value / 2, kind.value, lab.rng(3)); hist = new Float64Array(BINS); weight = 0; count(0); }
  const advance = (time) => { const h = 0.0005, n = Math.max(1, Math.round(time / h)); for (let i = 0; i < n; i++) gas.step(h); count(0.96); };
  reset();
  for (let i = 0; i < 16; i++) advance(0.005);                       // so the paused figure shows relaxation under way

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear();
    const k = Math.min((s.w - 4) / W, (s.h - 4) / H), x0 = (s.w - k * W) / 2, y0 = (s.h - k * H) / 2;
    ctx.lineWidth = 1.5; ctx.strokeStyle = c.ink3; ctx.strokeRect(x0, y0, k * W, k * H);
    for (let i = 0; i < N; i++) {
      ctx.beginPath(); ctx.arc(x0 + k * gas.x[i], y0 + k * gas.y[i], Math.max(k * gas.r, 1.4), 0, 7);
      ctx.fillStyle = lab.mix(c.c1, c.c2, Math.hypot(gas.u[i], gas.v[i]) / 2.8); ctx.fill();
    }
    g.clear();
    const w = VMAX / BINS, dens = Array.from(hist, (q) => q / weight / w), top = Math.max(1, Math.ceil(Math.max(...dens) * 2.2) / 2);
    const p = g.plot({ x: [0, VMAX], y: [0, top], xlabel: 'speed (units of √(kT/m))', ylabel: 'probability density' });
    ctxBars(g.ctx, p, dens, w, c);
    p.line((v) => v * Math.exp((-v * v) / 2), { color: c.c2, width: 2.5 });
    let m = 0; for (let i = 0; i < N; i++) m += Math.hypot(gas.u[i], gas.v[i]);
    const phi = (N * Math.PI * gas.r ** 2) / (W * H);
    hits((2 * gas.hits / N).toFixed(1));
    ratio((m / N / Math.sqrt(2 * gas.kT())).toFixed(3));
    press(`${gas.t > 0.5 ? gas.z().toFixed(2) : '…'}  (hard-disc theory ${((1 + phi * phi / 8) / (1 - phi) ** 2).toFixed(2)})`);
  });
  function ctxBars(ctx, p, d, w, c) {
    d.forEach((q, i) => { const a = p.X(i * w) + 1, b = p.X((i + 1) * w) - 1, y = p.Y(q); ctx.globalAlpha = 0.35; ctx.fillStyle = c.c1; ctx.fillRect(a, y, b - a, p.Y(0) - y); ctx.globalAlpha = 1; ctx.fillRect(a, y, b - a, 2); });
  }
  lab.loop((dt) => advance(dt * 0.35));
  lab.button('Restart', reset);
}
