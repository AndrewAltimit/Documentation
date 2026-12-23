// Euler sampling of a one-dimensional flow whose exact velocity field is known.
// Data: a mixture of two Gaussians. Path: x_t = (1-t) noise + t data, so
// v(x, t) = E[data - noise | x_t = x], in closed form. "Reflow" is the ideal second
// rectification: each noise value travels in a straight line to its exact endpoint.
const MIX = [{ w: 0.6, m: 1.1, s: 0.22 }, { w: 0.4, m: -1.3, s: 0.22 }];

function velocity(x, t) {
  let n = 0, v = 0;
  for (const { w, m, s } of MIX) {
    const V = t * t * s * s + (1 - t) ** 2, r = x - t * m;
    const p = (w / Math.sqrt(V)) * Math.exp((-r * r) / (2 * V));
    n += p; v += p * (m + ((t * s * s - (1 - t)) / V) * r);
  }
  return n > 1e-300 ? v / n : -x / Math.max(1 - t, 1e-3);
}
/** Step times from noise (0) to data (1), with the usual shift toward the noisy end. */
const grid = (n, s) => Array.from({ length: n + 1 }, (_, i) => { const u = 1 - i / n; return 1 - (s * u) / (1 + (s - 1) * u); });
function euler(x, ts) {
  const path = [[0, x]];
  for (let i = 0; i + 1 < ts.length; i++) { x += (ts[i + 1] - ts[i]) * velocity(x, ts[i]); path.push([ts[i + 1], x]); }
  return path;
}
const density = (x) => MIX.reduce((a, { w, m, s }) => a + (w / (s * Math.sqrt(2 * Math.PI))) * Math.exp(-((x - m) ** 2) / (2 * s * s)), 0);

export default function (lab) {
  const s = lab.canvas({ aspect: 0.5, minHeight: 330, maxHeight: 430, label: 'Sampling paths from noise on the left to data on the right, with the distribution of results at the far right' });
  const steps = lab.slider({ label: 'Euler steps', min: 1, max: 30, step: 1, value: 3, format: (v) => String(v) });
  const shift = lab.slider({ label: 'Timestep shift', min: 1, max: 5, step: 0.1, value: 1, format: (v) => v.toFixed(1) });
  const field = lab.select({ label: 'Model', options: [['flow', 'Flow matching'], ['reflow', 'After ideal reflow']], value: 'flow' });
  lab.legend([['c1', 'Exact path'], ['c2', 'Path taken with this many steps']]);
  const err = lab.readout('Mean distance from the exact endpoint');
  const lost = lab.readout('Samples between the two modes');

  // Quantiles of the standard normal, by bisection on its CDF via numerical integration.
  const Z = (() => {
    const out = [], K = 600; let acc = 0, x = -5; const h = 1e-3;
    for (let i = 0; i < K; i++) { const q = (i + 0.5) / K; while (acc < q && x < 5) { acc += (h * Math.exp(-((x + h / 2) ** 2) / 2)) / Math.sqrt(2 * Math.PI); x += h; } out.push(x); }
    return out;
  })();
  const fine = grid(400, 1);
  const exact = Z.map((z) => euler(z, fine));
  const shown = Array.from({ length: 13 }, (_, i) => Math.round(((i + 0.5) / 13) * Z.length));

  lab.draw(() => {
    const c = lab.colors, ts = grid(steps.value, shift.value);
    const ctx = s.clear();
    const side = lab.clamp(s.w * 0.2, 70, 170);
    const Yr = [-2.8, 2.8];
    const p = s.plot({ x: [0, 1], y: Yr, xlabel: 'time t: noise at 0, data at 1', ylabel: 'sample value', box: { x: 0, y: 0, w: s.w - side, h: s.h } });
    const straight = field.value === 'reflow';
    const run = Z.map((z, i) => (straight ? ts.map((t) => [t, z + t * (exact[i][400][1] - z)]) : euler(z, ts)));
    ts.forEach((t) => p.vline(t, { color: c.line2, dash: [2, 4] }));
    shown.forEach((i) => p.line(straight ? [[0, Z[i]], [1, exact[i][400][1]]] : exact[i], { color: c.c1, width: 1.5 }));
    shown.forEach((i) => { p.line(run[i], { color: c.c2, width: 2, dash: [6, 4] }); p.points(run[i].slice(1), { color: c.c2, r: 2.5 }); });

    // Results: histogram of 600 evenly spaced noise quantiles against the true density.
    const bins = 56, w = (Yr[1] - Yr[0]) / bins, count = new Array(bins).fill(0);
    run.forEach((r) => { const j = Math.floor((r[r.length - 1][1] - Yr[0]) / w); if (j >= 0 && j < bins) count[j]++; });
    const x0 = s.w - side + 4, sc = (side - 14) / 1.35;
    ctx.fillStyle = c.c2; ctx.globalAlpha = 0.45;
    count.forEach((q, j) => { const y = Yr[0] + j * w; ctx.fillRect(x0, p.Y(y + w), Math.min((q / Z.length / w) * sc, side - 8), p.Y(y) - p.Y(y + w) - 0.5); });
    ctx.globalAlpha = 1; ctx.strokeStyle = c.c1; ctx.lineWidth = 2; ctx.beginPath();
    for (let j = 0; j <= 200; j++) { const y = Yr[0] + (j / 200) * (Yr[1] - Yr[0]); const X = x0 + density(y) * sc; if (j) ctx.lineTo(X, p.Y(y)); else ctx.moveTo(X, p.Y(y)); }
    ctx.stroke();
    s.text('results', x0, 14, { color: c.ink2 });

    const ends = run.map((r) => r[r.length - 1][1]);
    err((ends.reduce((a, e, i) => a + Math.abs(e - exact[i][400][1]), 0) / ends.length).toFixed(2));
    lost(`${((100 * ends.filter((e) => e > -0.6 && e < 0.4).length) / ends.length).toFixed(0)}%`);
  });
}
