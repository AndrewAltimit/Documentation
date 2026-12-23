// Two-dimensional flow past an obstacle by the lattice Boltzmann method (D2Q9, two-relaxation-time
// collision with magic parameter 1/4, half-way bounce-back walls). Lattice units: dx = dt = 1.
// Re = U D / nu, where D is the obstacle's height across the stream and nu = (tau - 1/2) / 3.
const CX = [0, 1, 0, -1, 0, 1, -1, -1, 1], CY = [0, 0, 1, 0, -1, 1, 1, -1, -1];
const OPP = [0, 3, 4, 1, 2, 7, 8, 5, 6], WT = [4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36];
const U = 0.1, D = 18, MAGIC = 1 / 4;

export function createFlow(W, HT) {
  const n = W * HT, f = Array.from({ length: 9 }, () => new Float32Array(n)), g = f.map(() => new Float32Array(n));
  const ux = new Float32Array(n), uy = new Float32Array(n), rho = new Float32Array(n), solid = new Uint8Array(n);
  const rates = { re: 0, p: new Float32Array(n), m: new Float32Array(n) };
  const flow = { W, HT, ux, uy, rho, solid, re: 100, fx: 0, fy: 0, a: f, b: g };
  const eq = (i, r, u, v) => { const cu = 3 * (CX[i] * u + CY[i] * v); return WT[i] * r * (1 + cu + 0.5 * cu * cu - 1.5 * (u * u + v * v)); };
  flow.set = (k, r, u, v) => { rho[k] = r; ux[k] = u; uy[k] = v; for (let i = 0; i < 9; i++) flow.a[i][k] = eq(i, r, u, v); };
  /** Mark walls from inside(x, y); cells that become fluid start from the free stream. */
  flow.shape = (inside) => { for (let k = 0; k < n; k++) { const s = inside(k % W, (k / W) | 0) ? 1 : 0; if (solid[k] && !s) flow.set(k, 1, U, 0); solid[k] = s; if (s) { ux[k] = uy[k] = 0; rho[k] = 1; } } };
  flow.step = () => {
    const { a, b } = flow, [a0, a1, a2, a3, a4, a5, a6, a7, a8] = a;
    // Relaxation rates; viscosity rises in a thin rim and over the last 30 columns, which absorbs
    // the starting sound wave and the departing wake instead of reflecting them.
    if (rates.re !== flow.re) {
      rates.re = flow.re;
      for (let k = 0; k < n; k++) {
        const x = k % W, y = (k / W) | 0, rim = Math.max(0, 8 - Math.min(x, y, HT - 1 - y)) / 8, out = Math.max(0, x - W + 30) / 30;
        const half = (3 * U * D) / flow.re + 0.25 * Math.max(rim, out) ** 2;
        rates.p[k] = 1 / (0.5 + half); rates.m[k] = 1 / (0.5 + MAGIC / half);
      }
    }
    // Collision: relax the even and odd parts of each opposite pair at separate rates wp and wm.
    for (let k = 0; k < n; k++) {
      if (solid[k]) continue;
      const wp = rates.p[k], wm = rates.m[k];
      const f0 = a0[k], f1 = a1[k], f2 = a2[k], f3 = a3[k], f4 = a4[k], f5 = a5[k], f6 = a6[k], f7 = a7[k], f8 = a8[k];
      const r = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8, u = (f1 + f5 + f8 - f3 - f6 - f7) / r, v = (f2 + f5 + f6 - f4 - f7 - f8) / r;
      rho[k] = r; ux[k] = u; uy[k] = v;
      const q = 1 - 1.5 * (u * u + v * v), c = u + v, d = u - v, A = r / 9, B = r / 36;
      a0[k] = f0 + wp * (4 * A * q - f0);
      let p = wp * ((f1 + f3) / 2 - A * (q + 4.5 * u * u)), m = wm * ((f1 - f3) / 2 - 3 * A * u);
      a1[k] = f1 - p - m; a3[k] = f3 - p + m;
      p = wp * ((f2 + f4) / 2 - A * (q + 4.5 * v * v)); m = wm * ((f2 - f4) / 2 - 3 * A * v);
      a2[k] = f2 - p - m; a4[k] = f4 - p + m;
      p = wp * ((f5 + f7) / 2 - B * (q + 4.5 * c * c)); m = wm * ((f5 - f7) / 2 - 3 * B * c);
      a5[k] = f5 - p - m; a7[k] = f7 - p + m;
      p = wp * ((f8 + f6) / 2 - B * (q + 4.5 * d * d)); m = wm * ((f8 - f6) / 2 - 3 * B * d);
      a8[k] = f8 - p - m; a6[k] = f6 - p + m;
    }
    // Streaming, with bounce-back; the momentum handed to the wall gives drag and lift.
    let fx = 0, fy = 0;
    for (let i = 0; i < 9; i++) {
      const src = a[i], dst = b[i], back = a[OPP[i]], off = CX[i] + CY[i] * W;
      for (let y = 1; y < HT - 1; y++) for (let k = y * W + 1, e = y * W + W - 1; k < e; k++) {
        if (solid[k]) continue;
        if (solid[k - off]) { dst[k] = back[k]; fx -= 2 * CX[i] * back[k]; fy -= 2 * CY[i] * back[k]; } else dst[k] = src[k - off];
      }
    }
    flow.fx = fx; flow.fy = fy; flow.a = b; flow.b = a;
    // Free stream at inlet, top and bottom; fixed pressure and zero velocity gradient at the outlet.
    const edge = (k) => { for (let i = 0; i < 9; i++) b[i][k] = eq(i, 1, U, 0); };
    for (let x = 0; x < W; x++) { edge(x); edge((HT - 1) * W + x); }
    for (let y = 1; y < HT - 1; y++) { const k = y * W + W - 1; edge(y * W); for (let i = 0; i < 9; i++) b[i][k] = eq(i, 1, ux[k - 1], uy[k - 1]); }
  };
  return flow;
}

const SHAPES = {
  cylinder: ['Cylinder', (x, y) => x * x + y * y <= (D / 2) ** 2],
  plate: ['Flat plate, broadside', (x, y) => Math.abs(x) <= 1.5 && Math.abs(y) <= D / 2],
  square: ['Square', (x, y) => Math.abs(x) <= D / 2 && Math.abs(y) <= D / 2],
  wing: ['Tilted ellipse (20°)', (x, y) => { const a = x * 0.94 - y * 0.342, b = x * 0.342 + y * 0.94; return (a / 24) ** 2 + (b / 4) ** 2 <= 1; }],
};

export default function (lab) {
  const W = 250, HT = 110, flow = createFlow(W, HT);
  const s = lab.canvas({ aspect: HT / W, minHeight: 140, maxHeight: 420, drag: true, label: 'Simulated flow from left to right past an obstacle' });
  const re = lab.slider({ label: 'Reynolds number', min: Math.log10(5), max: Math.log10(300), step: 0.01, value: 2, format: (v) => (10 ** v).toFixed(0), onInput: () => { flow.re = 10 ** re.value; lift = []; } });
  const kind = lab.select({ label: 'Obstacle', options: Object.entries(SHAPES).map(([k, v]) => [k, v[0]]), value: 'cylinder', onChange: () => { at = [62, HT / 2 - 0.5]; reset(); } });
  const view = lab.select({ label: 'Show', options: [['vort', 'Vorticity'], ['speed', 'Speed'], ['smoke', 'Smoke streaklines']], value: 'vort' });
  const drag = lab.readout('Drag coefficient');
  const strouhal = lab.readout('Strouhal number');
  const img = document.createElement('canvas'); img.width = W; img.height = HT;
  let at = [62, HT / 2 - 0.5], tick = 0, lift = [], cd = 0, smoke = [], budget = 10;

  const place = () => { const f = SHAPES[kind.value][1]; flow.shape((x, y) => f(x - at[0], y - at[1])); };
  function reset() {
    flow.solid.fill(0); smoke = []; lift = []; tick = 0; cd = 0; flow.re = 10 ** re.value;
    // Seed the wake with a staggered row of Gaussian vortices so shedding starts at once;
    // the solver replaces this guess with its own wake within a few shedding periods.
    for (let k = 0; k < W * HT; k++) {
      const x = k % W, y = (k / W) | 0; let u = U, v = 0;
      if (flow.re > 47) for (let j = 0; j < 8; j++) {
        const sg = j % 2 ? 1 : -1, dx = x - at[0] - 26 - j * 38, dy = y - at[1] - sg * 5, r2 = dx * dx + dy * dy + 1e-6;
        const w = (sg * 0.55 * (1 - Math.exp(-r2 / 50))) / r2; u += w * dy; v -= w * dx;
      }
      flow.set(k, 1, u, v);
    }
    place();
    advance(500);
  }
  function advance(m) {
    for (let i = 0; i < m; i++) {
      flow.step(); tick++;
      const q = 0.5 * U * U * D;
      cd += (flow.fx / q - cd) * 0.002; if (tick < 40) cd = flow.fx / q;
      lift.push(flow.fy / q); if (lift.length > 3000) lift.shift();
      if (tick % 6 === 0) for (let y = 8; y < HT; y += 8.5) smoke.push([1, y]);
      smoke = smoke.filter((p) => { const k = Math.round(p[1]) * W + Math.round(p[0]); p[0] += flow.ux[k]; p[1] += flow.uy[k]; return p[0] < W - 2 && p[1] > 1 && p[1] < HT - 2 && !flow.solid[k]; });
    }
  }
  /** Shedding frequency from upward crossings of the mean lift over the last 3000 steps (about 3 periods). */
  function frequency() {
    const L = lift, m = L.reduce((a, b) => a + b, 0) / L.length, z = [];
    if (Math.max(...L.slice(-1500)) - Math.min(...L.slice(-1500)) < 0.02) return 0;
    for (let i = 1; i < L.length; i++) if (L[i - 1] < m && L[i] >= m && (!z.length || i - z[z.length - 1] > 200)) z.push(i);
    return z.length > 1 ? (z.length - 1) / (z[z.length - 1] - z[0]) : 0;
  }
  s.pointer({
    onDown() { return true; },
    onMove(x, y) { at = [lab.clamp((x / s.w) * W, 30, 170), lab.clamp((y / s.h) * HT, 24, HT - 24)]; place(); lift = []; },
  });
  reset();

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), g = img.getContext('2d'), data = g.createImageData(W, HT), px = data.data;
    const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
    const bg = hex(c.bg), pos = hex(c.c2), neg = hex(c.c1), ink = hex(c.ink3), { ux, uy, solid } = flow;
    for (let y = 0; y < HT; y++) for (let x = 0; x < W; x++) {
      const k = y * W + x, X = Math.min(Math.max(x, 1), W - 2), Y = Math.min(Math.max(y, 1), HT - 2), m = Y * W + X;
      let v = 0;
      if (view.value === 'vort') v = (((uy[m + 1] - uy[m - 1] - ux[m + W] + ux[m - W]) / 2) * D) / U / 5;
      else if (view.value === 'speed') v = Math.hypot(ux[k], uy[k]) / U / 1.6;
      const to = solid[k] ? ink : v > 0 ? pos : neg, a = solid[k] ? 1 : Math.min(1, Math.abs(v)) ** 0.8;
      for (let i = 0; i < 3; i++) px[4 * k + i] = bg[i] + (to[i] - bg[i]) * a;
      px[4 * k + 3] = 255;
    }
    g.putImageData(data, 0, 0);
    ctx.drawImage(img, 0, 0, s.w, s.h);
    if (view.value === 'smoke') { ctx.fillStyle = c.c1; smoke.forEach(([x, y]) => ctx.fillRect((x / W) * s.w - 1, (y / HT) * s.h - 1, 2.2, 2.2)); }
    ctx.strokeStyle = c.line2; ctx.lineWidth = 1; ctx.strokeRect(0.5, 0.5, s.w - 1, s.h - 1);
    drag(tick < 1500 ? 'settling' : cd.toFixed(2));
    const fr = frequency();
    strouhal(lift.length < 2500 || tick < 4500 ? 'measuring' : fr ? ((fr * D) / U).toFixed(3) : 'no shedding');
  });
  lab.loop(() => {
    const t0 = performance.now();
    advance(budget);
    const ms = performance.now() - t0; // keep the solver within about 11 ms of each frame
    budget = lab.clamp(Math.round(budget * (ms > 13 ? 0.8 : ms < 9 ? 1.15 : 1)), 2, 16);
  });
  lab.button('Restart', () => reset());
}
