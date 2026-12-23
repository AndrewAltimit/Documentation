// Two-dimensional Lennard-Jones atoms in a periodic box, reduced units (epsilon = sigma = m = k_B = 1).
// Velocity Verlet with dt = 0.005; the potential is cut at 2.5 and shifted to zero there. With the heat bath on,
// each step is the BAOAB splitting of Langevin dynamics, which samples the canonical ensemble. A Verlet
// neighbour list (skin 0.4) is rebuilt when an atom has moved half the skin.
const RC = 2.5, SKIN = 0.4, RC2 = RC * RC, SHIFT = 4 * (RC ** -12 - RC ** -6);
export const DT = 0.005;

export class MD {
  /** nx columns by ny rows (ny even) of a triangular lattice at number density rho. */
  constructor(nx, ny, rho, T, rand) {
    Object.assign(this, { n: nx * ny, nx, ny, rand, spare: null });
    for (const k of ['x', 'y', 'vx', 'vy', 'fx', 'fy', 'x0', 'y0']) this[k] = new Float64Array(this.n);
    this.pairs = new Int32Array(this.n * 60);
    this.lattice(rho, T);
  }
  gauss() {
    if (this.spare != null) { const g = this.spare; this.spare = null; return g; }
    const r = Math.sqrt(-2 * Math.log(1 - this.rand())), a = 2 * Math.PI * this.rand();
    this.spare = r * Math.sin(a); return r * Math.cos(a);
  }
  lattice(rho, T) {
    const a = Math.sqrt(2 / (Math.sqrt(3) * rho)), { nx, ny, n } = this;
    this.Lx = nx * a; this.Ly = (ny * a * Math.sqrt(3)) / 2;
    let px = 0, py = 0;
    for (let i = 0; i < n; i++) {
      const row = Math.floor(i / nx);
      this.x[i] = ((i % nx) + 0.25 + 0.5 * (row % 2)) * a; this.y[i] = ((row + 0.5) * a * Math.sqrt(3)) / 2;
      this.vx[i] = this.gauss() * Math.sqrt(T); this.vy[i] = this.gauss() * Math.sqrt(T); px += this.vx[i]; py += this.vy[i];
    }
    for (let i = 0; i < n; i++) { this.vx[i] -= px / n; this.vy[i] -= py / n; }
    this.list(); this.forces();
  }
  get rho() { return this.n / (this.Lx * this.Ly); }
  /** Move toward a new density by a small uniform stretch of the box and the positions. */
  stretch(rho) {
    const f = Math.min(1.002, Math.max(0.998, Math.sqrt(this.rho / rho)));
    if (Math.abs(f - 1) < 1e-9) return;
    this.Lx *= f; this.Ly *= f;
    for (let i = 0; i < this.n; i++) { this.x[i] *= f; this.y[i] *= f; }
    this.list(); this.forces();
  }
  list() {
    const { n, x, y, Lx, Ly } = this, R2 = (RC + SKIN) ** 2;
    let m = 0;
    for (let i = 0; i < n; i++) { x[i] -= Lx * Math.floor(x[i] / Lx); y[i] -= Ly * Math.floor(y[i] / Ly); }
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      let dx = x[i] - x[j], dy = y[i] - y[j];
      if (dx > Lx / 2) dx -= Lx; else if (dx < -Lx / 2) dx += Lx;
      if (dy > Ly / 2) dy -= Ly; else if (dy < -Ly / 2) dy += Ly;
      if (dx * dx + dy * dy < R2) {
        if (m + 2 > this.pairs.length) { const bigger = new Int32Array(this.pairs.length * 2); bigger.set(this.pairs); this.pairs = bigger; }
        this.pairs[m++] = i; this.pairs[m++] = j;
      }
    }
    this.m = m; this.x0.set(x); this.y0.set(y);
  }
  forces() {
    const { x, y, fx, fy, Lx, Ly, m, pairs } = this;
    fx.fill(0); fy.fill(0);
    let pot = 0, vir = 0;
    for (let k = 0; k < m; k += 2) {
      const i = pairs[k], j = pairs[k + 1];
      let dx = x[i] - x[j], dy = y[i] - y[j];
      dx -= Lx * Math.round(dx / Lx); dy -= Ly * Math.round(dy / Ly);
      const r2 = dx * dx + dy * dy;
      if (r2 >= RC2) continue;
      const q = 1 / (r2 * r2 * r2), f = (24 * (2 * q * q - q)) / r2;
      pot += 4 * (q * q - q) - SHIFT; vir += f * r2;
      fx[i] += f * dx; fy[i] += f * dy; fx[j] -= f * dx; fy[j] -= f * dy;
    }
    this.pot = pot; this.vir = vir;
  }
  /** One time step. gamma = 0 gives plain velocity Verlet (constant energy). */
  step(T, gamma, dt = DT) {
    const { n, x, y, vx, vy, fx, fy } = this, c1 = Math.exp(-gamma * dt), c2 = Math.sqrt((1 - c1 * c1) * T);
    let far = 0;
    for (let i = 0; i < n; i++) {
      vx[i] += 0.5 * dt * fx[i]; vy[i] += 0.5 * dt * fy[i];
      x[i] += 0.5 * dt * vx[i]; y[i] += 0.5 * dt * vy[i];
      if (gamma) { vx[i] = c1 * vx[i] + c2 * this.gauss(); vy[i] = c1 * vy[i] + c2 * this.gauss(); }
      x[i] += 0.5 * dt * vx[i]; y[i] += 0.5 * dt * vy[i];
      far = Math.max(far, (x[i] - this.x0[i]) ** 2 + (y[i] - this.y0[i]) ** 2);
    }
    if (far > (SKIN / 2) ** 2) this.list();
    this.forces();
    for (let i = 0; i < n; i++) { vx[i] += 0.5 * dt * fx[i]; vy[i] += 0.5 * dt * fy[i]; }
  }
  get kin() { let k = 0; for (let i = 0; i < this.n; i++) k += this.vx[i] ** 2 + this.vy[i] ** 2; return k / 2; }
  get pressure() { return (this.kin + this.vir / 2) / (this.Lx * this.Ly); }
  /** Pair-distance histogram out to R, normalised so that an ideal gas gives 1 (radial distribution function). */
  addPairs(h, R) {
    const { n, x, y, Lx, Ly } = this, w = h.length / R, unit = (2 * h.length ** 2) / (n * this.rho * Math.PI * R * R);
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      let dx = x[i] - x[j], dy = y[i] - y[j];
      dx -= Lx * Math.round(dx / Lx); dy -= Ly * Math.round(dy / Ly);
      const b = Math.floor(Math.sqrt(dx * dx + dy * dy) * w);
      if (b < h.length) h[b] += unit / (2 * b + 1);
    }
  }
  /** Per-atom hexatic order |psi_6| from neighbours within 1.5, written to out. Returns the modulus of the
   *  mean over all atoms: near 1 for one aligned triangular crystal, near 0 for a liquid or gas. */
  hexatic(out) {
    const re = new Float64Array(this.n), im = new Float64Array(this.n), z = new Float64Array(this.n);
    const { x, y, Lx, Ly } = this;
    for (let k = 0; k < this.m; k += 2) {
      const i = this.pairs[k], j = this.pairs[k + 1];
      let dx = x[i] - x[j], dy = y[i] - y[j];
      dx -= Lx * Math.round(dx / Lx); dy -= Ly * Math.round(dy / Ly);
      if (dx * dx + dy * dy > 2.25) continue;
      const a = 6 * Math.atan2(dy, dx), c = Math.cos(a), s = Math.sin(a);
      re[i] += c; im[i] += s; z[i]++; re[j] += c; im[j] += s; z[j]++;
    }
    let sr = 0, si = 0;
    for (let i = 0; i < this.n; i++) { const w = 1 / Math.max(z[i], 6); out[i] = z[i] > 2 ? Math.hypot(re[i], im[i]) * w : 0; sr += re[i] * w; si += im[i] * w; }
    return Math.hypot(sr, si) / this.n;
  }
}

const STATES = { solid: [0.86, 0.35], liquid: [0.75, 0.55], gas: [0.12, 1], drop: [0.35, 0.38] };

export default function (lab) {
  const md = new MD(20, 20, 0.75, 0.55, lab.rng(4)), BINS = 90, R = 5;
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.88, minHeight: 280, maxHeight: 400, label: 'Atoms in a periodic box, shaded by how crystalline their surroundings are' });
  const g = lab.canvas({ parent: right, aspect: 0.88, minHeight: 330, maxHeight: 400, label: 'Radial distribution function above, energies per atom against time below' });
  let hist, seen, trace, time, order = new Float64Array(md.n), e0 = 0;
  const forget = () => { hist = new Float64Array(BINS); seen = 0; };
  const pick = lab.select({ label: 'Go to state', options: [['liquid', 'Liquid'], ['solid', 'Solid'], ['gas', 'Gas'], ['drop', 'Droplet in vapour']], onChange: (k) => { [rho.value, T.value] = STATES[k]; load(); } });
  const T = lab.slider({ label: 'Bath temperature', min: 0.1, max: 1.5, step: 0.01, value: 0.55, format: (v) => `${v.toFixed(2)} ε/k`, onInput: forget });
  const rho = lab.slider({ label: 'Density', min: 0.1, max: 0.95, step: 0.01, value: 0.75, format: (v) => `${v.toFixed(2)} /σ²`, onInput: forget });
  const bath = lab.toggle({ label: 'Heat bath on', value: true, onChange: () => { e0 = (md.kin + md.pot) / md.n; forget(); } });
  lab.legend([['accent', 'Crystalline surroundings'], ['c1', 'Kinetic energy'], ['c2', 'Potential energy'], ['c3', 'Total energy']]);
  const outT = lab.readout('Temperature'), outP = lab.readout('Pressure'), outO = lab.readout('Crystal alignment (0 to 1)'), outE = lab.readout('Total energy per atom');

  const advance = (k) => {
    if (Math.abs(md.rho / rho.value - 1) > 1e-6) { md.stretch(rho.value); forget(); }
    for (let i = 0; i < k; i++) md.step(T.value, bath.value ? 1 : 0);
    time += k * DT; trace.push([time, md.kin / md.n, md.pot / md.n]);
    if (trace.length > 400) trace.shift();
  };
  const sample = () => { if (seen >= 60) { hist = hist.map((v) => (v * 59) / 60); seen = 59; } md.addPairs(hist, R); seen++; };
  function load() {
    md.lattice(rho.value, 2 * T.value);
    forget(); trace = []; time = 0;
    for (let i = 0; i < 60; i++) { advance(10); if (i > 40) sample(); }
    e0 = (md.kin + md.pot) / md.n;
  }
  load();

  let pave = 0;
  lab.draw(() => {
    if (!seen) sample();
    const c = lab.colors, ctx = s.clear();
    const k = Math.min(s.w / md.Lx, s.h / md.Ly), ox = (s.w - k * md.Lx) / 2, oy = (s.h - k * md.Ly) / 2;
    const aligned = md.hexatic(order);
    ctx.save(); ctx.beginPath(); ctx.rect(ox, oy, k * md.Lx, k * md.Ly); ctx.clip();
    const rad = k * 0.5;
    for (let i = 0; i < md.n; i++) {
      const X = md.x[i] - md.Lx * Math.floor(md.x[i] / md.Lx), Y = md.y[i] - md.Ly * Math.floor(md.y[i] / md.Ly);
      ctx.fillStyle = lab.mix(c.line2, c.accent, (order[i] - 0.55) / 0.3);
      for (const px of X < 0.6 ? [X, X + md.Lx] : X > md.Lx - 0.6 ? [X, X - md.Lx] : [X]) for (const py of Y < 0.6 ? [Y, Y + md.Ly] : Y > md.Ly - 0.6 ? [Y, Y - md.Ly] : [Y]) {
        ctx.beginPath(); ctx.arc(ox + px * k, oy + py * k, rad * 0.93, 0, 7); ctx.fill();
      }
    }
    ctx.restore();
    ctx.strokeStyle = c.line2; ctx.lineWidth = 1; ctx.strokeRect(ox + 0.5, oy + 0.5, k * md.Lx - 1, k * md.Ly - 1);
    g.clear();
    const gr = Array.from(hist, (v, i) => [((i + 0.5) * R) / BINS, v / Math.max(seen, 1)]), top = Math.max(3.2, 1.08 * Math.max(...gr.map((q) => q[1])));
    const p = g.plot({ x: [0, R], y: [0, top], yticks: 4, xlabel: 'distance r (σ)', ylabel: 'g(r): atoms at distance r, relative to random', box: { x: 0, y: 0, w: g.w, h: g.h * 0.56 } });
    p.hline(1); p.area(gr, { color: c.accent }); p.line(gr, { color: c.accent });
    const t0 = trace[0][0], lo = Math.min(-0.5, ...trace.map((q) => q[2])) - 0.2, hi = Math.max(...trace.map((q) => q[1])) + 0.3;
    const q = g.plot({ x: [t0, Math.max(time, t0 + 3)], y: [lo, hi], yticks: 4, xlabel: 'time (τ)', ylabel: 'energy per atom (ε)', box: { x: 0, y: g.h * 0.56, w: g.w, h: g.h * 0.44 } });
    q.line(trace.map((v) => [v[0], v[1]]), { color: c.c1 }); q.line(trace.map((v) => [v[0], v[2]]), { color: c.c2 }); q.line(trace.map((v) => [v[0], v[1] + v[2]]), { color: c.c3, width: 2.5 });
    const e = (md.kin + md.pot) / md.n;
    pave = pave ? pave * 0.95 + md.pressure * 0.05 : md.pressure;
    outT(`${(md.kin / md.n).toFixed(2)} ε/k`); outP(`${pave.toFixed(2)} ε/σ²`.replace('-', '−')); outO(aligned.toFixed(2));
    outE(`${e.toFixed(3)} ε${bath.value ? '' : `, changed by ${(e - e0).toFixed(5)}`}`.replaceAll('-', '−'));
  });
  let tick = 0;
  lab.loop(() => { advance(8); if (++tick % 3 === 0) sample(); });
  lab.button('Restart', load);
}
