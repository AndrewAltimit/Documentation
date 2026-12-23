// x'' + (w0/Q) x' + w0^2 x = w0^2 cos(w t), starting from rest at x = 0, with w0 = 1.
// Displacement is in units of the static response F0/k. Exact solution (Q > 1/2):
// steady state A cos(w t - delta) plus a decaying transient fixed by the initial conditions.
const T0 = 2 * Math.PI, W = [0.2, 2];
const amp = (w, Q) => 1 / Math.sqrt((1 - w * w) ** 2 + (w / Q) ** 2);
const lag = (w, Q) => Math.atan2(w / Q, 1 - w * w);

function solve(w, Q) {
  const A = amp(w, Q), d = lag(w, Q), g = 1 / (2 * Q), wd = Math.sqrt(1 - g * g);
  const a = -A * Math.cos(d), b = (g * a - A * w * Math.sin(d)) / wd; // x(0) = 0 and x'(0) = 0
  return {
    A, d, g,
    steady: (t) => A * Math.cos(w * t - d),
    transient: (t) => Math.exp(-g * t) * (a * Math.cos(wd * t) + b * Math.sin(wd * t)),
  };
}

export default function (lab) {
  const s = lab.canvas({ aspect: 0.34, minHeight: 220, maxHeight: 300, label: 'Displacement of the driven oscillator against time, with its transient and steady-state envelope' });
  const [left, right] = lab.row(2);
  const g = lab.canvas({ parent: left, aspect: 0.62, maxHeight: 290, drag: true, label: 'Resonance curve, with the current drive frequency marked' });
  const h = lab.canvas({ parent: right, aspect: 0.62, maxHeight: 290, drag: true, label: 'Phase lag against drive frequency' });
  const w = lab.slider({ label: 'Drive frequency ω/ω₀', min: W[0], max: W[1], step: 0.005, value: 0.9, format: (v) => v.toFixed(3) });
  const lq = lab.slider({ label: 'Quality factor Q', min: Math.log10(0.6), max: Math.log10(50), step: 0.01, value: Math.log10(15), format: (v) => lab.fmt(10 ** v, 2) });
  const parts = lab.toggle({ label: 'Show the transient', value: true });
  lab.legend([['c1', 'Displacement'], ['c2', 'Transient part'], ['ink3', 'Steady-state amplitude']]);
  const A = lab.readout('Steady amplitude'), D = lab.readout('Phase lag'), N = lab.readout('Transient falls to 1/e in'), M = lab.readout('Largest swing');

  let pg = null;
  const pick = (x) => { if (pg) w.value = Math.round(lab.clamp(pg.invX(x), ...W) * 200) / 200; };
  const pickH = (x) => { if (ph) w.value = Math.round(lab.clamp(ph.invX(x), ...W) * 200) / 200; };
  let ph = null;
  g.pointer({ sideways: true, onDown: pick, onMove: pick });
  h.pointer({ sideways: true, onDown: pickH, onMove: pickH });

  lab.draw(() => {
    const c = lab.colors, Q = 10 ** lq.value, f = w.value, sol = solve(f, Q), n = s.w < 480 ? 20 : 40, pts = [], tr = [];
    let top = sol.A;
    const steps = Math.round(n * 48);
    for (let i = 0; i <= steps; i++) {
      const u = (i / steps) * n, t = u * T0, q = sol.transient(t), x = sol.steady(t) + q;
      pts.push([u, x]); tr.push([u, q]); top = Math.max(top, Math.abs(x));
    }
    const lim = Math.max(1.2, top * 1.08);
    s.clear();
    const p = s.plot({ x: [0, n], y: [-lim, lim], xlabel: 'time (natural periods)', ylabel: 'displacement ÷ static displacement', xticks: 8 });
    [1, -1].forEach((k) => p.hline(k * sol.A, { color: c.ink3 }));
    if (parts.value) p.line(tr, { color: c.c2, width: 1.5 });
    p.line(pts, { color: c.c1 });

    g.clear();
    const peak = Q > Math.SQRT1_2 ? Q / Math.sqrt(1 - 1 / (4 * Q * Q)) : 1;
    pg = g.plot({ x: W, y: [0, Math.max(1.5, peak * 1.1)], xlabel: 'drive frequency ω/ω₀', ylabel: 'steady amplitude' });
    pg.vline(f, { color: c.accent });
    // sample finely around the peak so that high-Q curves are drawn to full height
    const xs = new Set();
    for (let i = 0; i <= 300; i++) { xs.add(W[0] + (i / 300) * (W[1] - W[0])); xs.add(lab.clamp(1 + ((i - 150) / 150) * (4 / Q), ...W)); }
    const grid = [...xs].sort((a, b) => a - b);
    pg.line(grid.map((x) => [x, amp(x, Q)]), { color: c.c1 });
    pg.points([[f, sol.A]], { color: c.accent, r: 6 });

    h.clear();
    ph = h.plot({ x: W, y: [0, 180], yticks: [0, 90, 180], yfmt: (v) => `${v}°`, xlabel: 'drive frequency ω/ω₀', ylabel: 'phase lag behind the drive' });
    ph.vline(f, { color: c.accent });
    ph.line(grid.map((x) => [x, (lag(x, Q) * 180) / Math.PI]), { color: c.c1 });
    ph.points([[f, (sol.d * 180) / Math.PI]], { color: c.accent, r: 6 });

    A(`${lab.fmt(sol.A)} × static`); D(`${((sol.d * 180) / Math.PI).toFixed(0)}°`);
    N(`${lab.fmt(Q / Math.PI, 2)} periods`); M(`${lab.fmt(top)} × static`);
  });
}
