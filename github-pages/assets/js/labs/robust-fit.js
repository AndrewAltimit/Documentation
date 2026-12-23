// One line fitted to the same points under squared, absolute and Huber loss.
// Least squares in closed form; least absolute deviations exactly, by trying every line
// through two points (an optimal one always passes through two); Huber by reweighting.
const X = [0.5, 1.2, 2.1, 2.9, 3.8, 4.6, 5.5, 6.3, 7.2, 8.1, 9.3];
const NOISE = [0.2, -0.3, 0.15, 0.35, -0.25, 0.1, -0.35, 0.3, -0.1, 0.2, -0.15];

export function wls(p, w) {
  let s = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
  p.forEach(([x, y], i) => { const k = w ? w[i] : 1; s += k; sx += k * x; sy += k * y; sxx += k * x * x; sxy += k * x * y; });
  const b = (s * sxy - sx * sy) / (s * sxx - sx * sx);
  return [(sy - b * sx) / s, b];
}
export function lad(p) {
  let best = null, low = Infinity;
  for (let i = 0; i < p.length; i++) for (let j = i + 1; j < p.length; j++) {
    if (Math.abs(p[i][0] - p[j][0]) < 1e-9) continue;
    const b = (p[j][1] - p[i][1]) / (p[j][0] - p[i][0]), a = p[i][1] - b * p[i][0];
    const L = p.reduce((t, [x, y]) => t + Math.abs(y - a - b * x), 0);
    if (L < low - 1e-12) { low = L; best = [a, b]; }
  }
  return best;
}
export function huber(p, d) {
  let f = lad(p);
  for (let k = 0; k < 300; k++) f = wls(p, p.map(([x, y]) => { const r = Math.abs(y - f[0] - f[1] * x); return r <= d ? 1 : d / r; }));
  return f;
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.9, maxHeight: 380, drag: true, label: 'Points and three fitted lines' });
  const g = lab.canvas({ parent: right, aspect: 0.9, maxHeight: 380, label: 'Pull of each point on the fit against its residual' });
  let pts;
  const reset = () => { pts = X.map((x, i) => [x, 1 + 0.6 * x + NOISE[i]]); pts[9][1] = 1.2; };
  reset();
  const delta = lab.slider({ label: 'Huber threshold δ', min: 0.1, max: 5, step: 0.1, value: 1 });
  lab.button('Reset points', reset);
  lab.legend([['c1', 'Squared error (MSE)'], ['c2', 'Absolute error (MAE)'], ['c3', 'Huber']]);
  const out = [['MSE slope', 0], ['MAE slope', 1], ['Huber slope', 2]].map(([n]) => lab.readout(n));
  let plot, held = -1, moved = 9;
  s.pointer({
    onDown(px, py) { let d = 26; held = -1; pts.forEach(([x, y], i) => { const q = Math.hypot(plot.X(x) - px, plot.Y(y) - py); if (q < d) { d = q; held = i; } }); if (held < 0) return false; moved = held; return true; },
    onMove(px, py) { pts[held] = [lab.clamp(plot.invX(px), 0.1, 13.9), lab.clamp(plot.invY(py), 0.1, 9.9)]; },
  });
  lab.draw(() => {
    const c = lab.colors, d = delta.value;
    const fits = [wls(pts), lad(pts), huber(pts, d)], cols = [c.c1, c.c2, c.c3], dash = [[], [8, 5], [2, 5]];
    s.clear();
    plot = s.plot({ x: [0, 14], y: [0, 10], xlabel: 'x', ylabel: 'y (drag any point)' });
    plot.line((x) => 1 + 0.6 * x, { color: c.ink3, width: 6 }); // the line that generated the clean points
    fits.forEach(([a, b], i) => plot.line((x) => a + b * x, { color: cols[i], dash: dash[i], width: 2.6 }));
    pts.forEach(([x, y], i) => s.dot(plot.X(x), plot.Y(y), i === moved ? 7 : 5.5, i === moved ? c.accent : c.ink));
    s.text('grey: true line', plot.box.x + 8, plot.box.y + 14, { size: 12.5, color: c.ink2 });

    g.clear();
    const res = fits.map(([a, b]) => pts.map(([x, y]) => y - a - b * x));
    const m = Math.max(3, ...res.flat().map(Math.abs)) * 1.05;
    const q = g.plot({ x: [-m, m], y: [-m, m], xlabel: 'residual r', ylabel: 'pull on the fit (gradient)' });
    const psi = [(r) => r, Math.sign, (r) => lab.clamp(r, -d, d)];
    psi.forEach((f, i) => q.line(f, { color: cols[i], dash: dash[i], width: 2 }));
    res.forEach((r, i) => q.points(r.filter((_, k) => k !== moved).map((v) => [v, psi[i](v)]), { color: cols[i], r: 3 }));
    res.forEach((r, i) => q.points([[r[moved], psi[i](r[moved])]], { color: cols[i], r: 7 }));
    fits.forEach((f, i) => out[i](f[1].toFixed(2)));
  });
}
