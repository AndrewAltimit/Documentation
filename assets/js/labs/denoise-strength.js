// img2img on a toy "image space" where the ideal denoiser is known exactly.
// Data: nine tight Gaussians in the plane, in three groups of three. The source is
// noised to z = (1-t) x0 + t eps, then the rectified-flow ODE dz/dt = (z - E[x0|z]) / t
// is integrated back to t = 0 with Heun steps, using the closed-form posterior mean.
const SD = 0.05;
const MODES = [];
for (let g = 0; g < 3; g++) for (let k = 0; k < 3; k++) {
  const a = Math.PI * (7 / 6 + (2 * g) / 3), b = Math.PI * (1 / 2 + (2 * k) / 3);
  MODES.push({ g, x: 1.3 * Math.cos(a) + 0.3 * Math.cos(b), y: 1.3 * Math.sin(a) + 0.3 * Math.sin(b) });
}
const SRC = 0;
const shifted = (t, s) => (s * t) / (1 + (s - 1) * t);

function denoised(x, y, t, w) {
  const a = 1 - t, v = a * a * SD * SD + t * t, l = MODES.map((m, i) => Math.log(w[i]) - ((x - a * m.x) ** 2 + (y - a * m.y) ** 2) / (2 * v));
  const top = Math.max(...l), g = (a * SD * SD) / v;
  let n = 0, X = 0, Y = 0;
  MODES.forEach((m, i) => { const p = Math.exp(l[i] - top); n += p; X += p * (m.x + g * (x - a * m.x)); Y += p * (m.y + g * (y - a * m.y)); });
  return [X / n, Y / n];
}
function sample(eps, d, w, s, steps, keep) {
  const T = (i) => shifted(d * (1 - i / steps), s);
  const t0 = T(0), m = MODES[SRC];
  let x = (1 - t0) * m.x + t0 * eps[0], y = (1 - t0) * m.y + t0 * eps[1];
  const path = [[x, y]];
  for (let i = 0; i < steps; i++) {
    const t = T(i), u = T(i + 1), h = u - t;
    if (t <= 0) break;
    const p = denoised(x, y, t, w), vx = (x - p[0]) / t, vy = (y - p[1]) / t;
    if (u <= 0) { [x, y] = p; } else {
      const q = denoised(x + h * vx, y + h * vy, u, w);
      const ux = (x + h * vx - q[0]) / u, uy = (y + h * vy - q[1]) / u;
      x += (h * (vx + ux)) / 2; y += (h * (vy + uy)) / 2;
    }
    if (keep) path.push([x, y]);
  }
  let near = 0, best = Infinity;
  MODES.forEach((o, i) => { const r = Math.hypot(o.x - x, o.y - y); if (r < best) { best = r; near = i; } });
  return { x, y, near, path };
}

export default function (lab) {
  const [a, b] = lab.row(2);
  const s = lab.canvas({ parent: a, aspect: 0.95, minHeight: 290, maxHeight: 360, label: 'Plane with nine possible images in three groups, and the paths of edits that start from one of them' });
  const g = lab.canvas({ parent: b, aspect: 0.95, minHeight: 290, maxHeight: 360, label: 'Share of edits that keep the source layout and the source detail, against denoise strength' });
  const d = lab.slider({ label: 'Denoise strength', min: 0, max: 1, step: 0.01, value: 0.4, format: (v) => v.toFixed(2) });
  const shift = lab.slider({ label: 'Timestep shift', min: 1, max: 4, step: 0.1, value: 1, format: (v) => v.toFixed(1), onInput: sweep });
  const prompt = lab.select({ label: 'Prompt', options: [['same', 'Neutral'], ['b', 'Asks for the right-hand group']], value: 'same', onChange: sweep });
  lab.legend([['c1', 'Kept the layout (same group)'], ['c2', 'Kept the detail (same dot)']]);
  const start = lab.readout('Starting noise level');
  const keptG = lab.readout('Layout kept');
  const keptD = lab.readout('Detail kept');

  const rand = lab.rng(5);
  const n = () => Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());
  const noise = Array.from({ length: 400 }, () => [n(), n()]);
  const weights = () => MODES.map((m) => (prompt.value === 'b' && m.g === 1 ? 20 : 1));
  const share = (res) => [res.filter((r) => MODES[r.near].g === MODES[SRC].g).length / res.length, res.filter((r) => r.near === SRC).length / res.length];
  let layout, detail;
  function sweep() {
    layout = []; detail = [];
    const w = weights();
    for (let i = 0; i <= 25; i++) {
      const v = i / 25, [L, D] = v ? share(noise.map((e) => sample(e, v, w, shift.value, 20))) : [1, 1];
      layout.push([v, L]); detail.push([v, D]);
    }
  }
  sweep();

  lab.draw(() => {
    const c = lab.colors, w = weights(), v = d.value;
    const ctx = s.clear();
    const k = Math.min(s.w, s.h) / 4.3, X = (x) => s.w / 2 + k * x, Y = (y) => s.h * 0.53 - k * y;
    const all = v ? noise.map((e, i) => sample(e, v, w, shift.value, 30, i < 60)) : noise.map(() => ({ ...MODES[SRC], near: SRC, path: [] }));
    MODES.forEach((m) => { ctx.beginPath(); ctx.arc(X(m.x), Y(m.y), k * 0.13, 0, 7); ctx.fillStyle = c.surface; ctx.fill(); ctx.strokeStyle = c.line2; ctx.lineWidth = 1.5; ctx.stroke(); });
    all.slice(0, 60).forEach((r) => {
      if (!r.path.length) return;
      ctx.globalAlpha = 0.4; ctx.strokeStyle = c.ink3; ctx.lineWidth = 1;
      ctx.beginPath(); r.path.forEach((p, i) => (i ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1])))); ctx.stroke();
      ctx.globalAlpha = 0.8; s.dot(X(r.path[0][0]), Y(r.path[0][1]), 2, c.ink3, false);
    });
    ctx.globalAlpha = 1;
    all.slice(0, 60).forEach((r) => s.dot(X(r.x), Y(r.y), 3, r.near === SRC ? c.c2 : MODES[r.near].g === MODES[SRC].g ? c.c1 : c.ink2, false));
    const m = MODES[SRC];
    ctx.beginPath(); ctx.arc(X(m.x), Y(m.y), k * 0.19, 0, 7); ctx.strokeStyle = c.accent; ctx.lineWidth = 2.5; ctx.stroke();
    s.text('source', X(m.x) - k * 0.25, Y(m.y) - k * 0.24, { align: 'right', weight: 600 });
    s.text('60 edits: small dots are the noised starts', 6, 14, { color: c.ink2, size: 12 });

    g.clear();
    const p = g.plot({ x: [0, 1], y: [0, 1], xlabel: 'denoise strength', ylabel: 'share of edits', yfmt: (q) => `${Math.round(100 * q)}%` });
    p.line(layout, { color: c.c1 }); p.line(detail, { color: c.c2 });
    p.vline(v, { color: c.accent });
    const [L, D] = share(all);
    p.points([[v, L]], { color: c.c1, r: 5 }); p.points([[v, D]], { color: c.c2, r: 5 });
    start(`${Math.round(100 * shifted(v, shift.value))}% noise`);
    keptG(`${Math.round(100 * L)}%`); keptD(`${Math.round(100 * D)}%`);
  });
}
