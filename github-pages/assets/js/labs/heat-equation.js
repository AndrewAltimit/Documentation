// One-dimensional heat equation u_t = alpha u_xx on a rod with ends held at zero, solved with the
// theta scheme: theta = 0 is FTCS (explicit), 1/2 is Crank-Nicolson, 1 is backward Euler. Implicit steps
// solve the tridiagonal system exactly (Thomas algorithm). alpha = 1, rod length 1, r = alpha dt / dx^2.
// The dotted reference is the exact Fourier sine series of the continuous problem.
export const N = 40;                                              // grid intervals
export const SHAPES = {
  hat: (x) => (x > 0.3625 && x < 0.6375 ? 1 : 0),
  sine: (x) => Math.sin(Math.PI * x),
  spike: (x) => (Math.abs(x - 0.5) < 0.5 / N ? 1 : 0),
};
export const THETA = { ftcs: 0, cn: 0.5, be: 1 };
/** Growth per step of the Fourier mode with phase angle a = k dx between neighbouring nodes. */
export const growth = (a, r, th) => { const q = 4 * r * Math.sin(a / 2) ** 2; return (1 - (1 - th) * q) / (1 + th * q); };

export function step(u, r, th) {
  const d = u.map((v, j) => (j && j < N ? v + (1 - th) * r * (u[j - 1] - 2 * v + u[j + 1]) : 0));
  if (!th) return d;
  const a = -th * r, b = 1 + 2 * th * r, c = new Array(N + 1).fill(0), out = new Array(N + 1).fill(0);
  for (let j = 1; j < N; j++) { const m = b - a * c[j - 1]; c[j] = a / m; d[j] = (d[j] - a * (d[j - 1] || 0)) / m; }
  for (let j = N - 1; j > 0; j--) out[j] = d[j] - c[j] * out[j + 1];
  return out;
}

/** Sine coefficients b_n of the initial shape: closed forms, so the series is exact for the continuous problem. */
export function coefficients(shape, count = 200) {
  const [lo, hi] = shape === 'hat' ? [0.3625, 0.6375] : [0.5 - 0.5 / N, 0.5 + 0.5 / N];
  return Array.from({ length: count }, (_, i) => { const w = (i + 1) * Math.PI; return shape === 'sine' ? +(i === 0) : (2 / w) * (Math.cos(w * lo) - Math.cos(w * hi)); });
}
export const exact = (b, x, t) => b.reduce((s, c, i) => { const w = (i + 1) * Math.PI; return s + c * Math.exp(-w * w * t) * Math.sin(w * x); }, 0);

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.8, minHeight: 270, maxHeight: 360, label: 'Temperature along the rod: numerical solution and exact solution' });
  const g = lab.canvas({ parent: right, aspect: 0.8, minHeight: 270, maxHeight: 360, label: 'Growth factor per time step for each spatial wavelength, with the stable band between minus one and one shaded' });
  let u, t, n, b, acc, frozen;
  const scheme = lab.select({ label: 'Scheme', options: [['ftcs', 'Explicit (FTCS)'], ['cn', 'Crank–Nicolson'], ['be', 'Backward Euler']], onChange: restart });
  const shape = lab.select({ label: 'Starting shape', options: [['hat', 'Hot block'], ['spike', 'One hot node'], ['sine', 'Smooth hump']], onChange: restart });
  const r = lab.slider({ label: 'Step size r = αΔt/Δx²', min: 0.1, max: 2, step: 0.01, value: 0.52, format: (v) => v.toFixed(2) });
  lab.legend([['c1', 'Computed'], ['c2', 'Exact']]);
  const steps = lab.readout('Steps'), peak = lab.readout('Largest |u|'), grid = lab.readout('Growth of the shortest wave'), verdict = lab.readout('Scheme is');

  function restart() {
    u = Array.from({ length: N + 1 }, (_, j) => (j && j < N ? SHAPES[shape.value](j / N) : 0));
    b = coefficients(shape.value); t = n = acc = 0; frozen = false;
  }
  function advance() {
    if (frozen) return;
    u = step(u, r.value, THETA[scheme.value]); t += r.value / N ** 2; n += 1;
    frozen = t > 0.6 || Math.max(...u.map(Math.abs)) > 1e3;
  }
  restart();
  for (let i = 0; i < 36; i++) advance();

  lab.draw(() => {
    const c = lab.colors, th = THETA[scheme.value];
    const m = Math.max(...u.map(Math.abs)), zoom = Math.max(1, m / 1.1);   // axis widens once the solution blows up
    s.clear();
    const p = s.plot({ x: [0, 1], y: zoom > 1 ? [-1.2 * zoom, 1.2 * zoom] : [-0.4, 1.2], xlabel: 'position along the rod', ylabel: 'temperature' });
    p.hline(0, { dash: [] });
    p.line(u.map((v, j) => [j / N, v]), { color: c.c1, width: 1.5 });
    p.points(u.map((v, j) => [j / N, v]), { color: c.c1, r: 2.6 });
    p.line(t ? (x) => exact(b, x, t) : (x) => SHAPES[shape.value](x), { color: c.c2, width: 2, dash: [6, 4] });
    g.clear();
    const top = 1.4, low = -2.2;
    const q = g.plot({ x: [0, 180], y: [low, top], xticks: [0, 45, 90, 135, 180], xfmt: (v) => `${v}°`, xlabel: 'phase change between neighbouring nodes', ylabel: 'growth factor per step' });
    q.area([[0, 1], [180, 1]], { color: c.c3, alpha: 0.13, baseline: -1 });
    q.hline(1); q.hline(-1); g.text('unstable below −1', q.box.x + 8, q.Y(-1) + 17, { color: c.ink2, size: 12 });
    q.line((d) => Math.exp(-r.value * ((d * Math.PI) / 180) ** 2), { color: c.c2, dash: [6, 4] });
    q.line((d) => growth((d * Math.PI) / 180, r.value, th), { color: c.c1, width: 2.5 });
    const G = growth(Math.PI, r.value, th);
    if (G > low) q.points([[180, G]], { color: c.c1, r: 5 }); else g.text(`${G.toFixed(1)} ↓`, q.box.x + q.box.w - 6, q.box.y + q.box.h - 8, { align: 'right' });
    steps(n); peak(m > 1e3 ? 'over 1000, stopped' : m.toFixed(3));
    grid(`× ${G.toFixed(2).replace('-', '−')}`);
    verdict(G < -1.0000001 ? 'unstable' : G < 0 ? 'stable, short waves flip sign' : 'stable, no overshoot');
  });
  lab.loop((dt) => { acc += dt * 20; while (acc >= 1) { acc -= 1; advance(); } });
  lab.button('Restart', restart);
}
