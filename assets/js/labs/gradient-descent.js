// Gradient descent, heavy-ball momentum and Adam (with bias correction, b1 = 0.9 b2 = 0.999)
// run from the same start on analytic 2D surfaces with exact gradients.
const STEPS = 300;
// Rosenbrock uses b = 10 instead of the usual 100, to keep the step-size range readable.
const SURF = {
  valley: { name: 'Narrow valley (κ = 25)', x: [-5, 5], y: [-3, 3], start: [-4.4, 1.6], lr: -1.25, ad: -0.7, min: [[0, 0]], fmin: 0,
    f: (x, y) => 0.5 * (x * x + 25 * y * y), g: (x, y) => [x, 25 * y] },
  rosen: { name: 'Curved valley (Rosenbrock)', x: [-2, 2], y: [-1, 3], start: [-1.5, 2.3], lr: -2.2, ad: -1, min: [[1, 1]], fmin: 0,
    f: (x, y) => (1 - x) ** 2 + 10 * (y - x * x) ** 2, g: (x, y) => [-2 * (1 - x) - 40 * x * (y - x * x), 20 * (y - x * x)] },
  himmel: { name: 'Four minima (Himmelblau)', x: [-5.5, 5.5], y: [-5, 5], start: [-0.4, -0.8], lr: -2, ad: -0.7, min: [[3, 2], [-2.805118, 3.131313], [-3.77931, -3.283186], [3.584428, -1.848127]], fmin: 0,
    f: (x, y) => (x * x + y - 11) ** 2 + (x + y * y - 7) ** 2, g: (x, y) => { const a = x * x + y - 11, b = x + y * y - 7; return [4 * x * a + 2 * b, 2 * a + 4 * y * b]; } },
  saddle: { name: 'Saddle between two minima', x: [-2, 2], y: [-1.6, 1.6], start: [-1.7, 0.002], lr: -1, ad: -1.3, min: [[0, 1], [0, -1]], fmin: -0.25,
    f: (x, y) => 0.5 * x * x - 0.5 * y * y + 0.25 * y ** 4, g: (x, y) => [x, -y + y ** 3] },
};
const KEYS = [['c1', 'Gradient descent'], ['c2', 'Momentum'], ['c3', 'Adam']];

function run(S, p0, lr, beta, ad) {
  const go = (step) => { const path = [p0]; let p = p0; for (let i = 1; i <= STEPS; i++) { p = step(p, S.g(...p), i); path.push(p); if (!(Math.hypot(...p) < 1e6)) break; } return path; };
  let v = [0, 0], m = [0, 0], w = [0, 0];
  return [
    go((p, g) => p.map((x, i) => x - lr * g[i])),
    go((p, g) => { v = v.map((a, i) => beta * a - lr * g[i]); return p.map((x, i) => x + v[i]); }),
    go((p, g, t) => {
      m = m.map((a, i) => 0.9 * a + 0.1 * g[i]); w = w.map((a, i) => 0.999 * a + 0.001 * g[i] * g[i]);
      return p.map((x, i) => x - (ad * (m[i] / (1 - 0.9 ** t))) / (Math.sqrt(w[i] / (1 - 0.999 ** t)) + 1e-8));
    }),
  ];
}
/** Largest |eigenvalue| of the Hessian at p, by central differences of the exact gradient. */
function sharpness(S, [x, y]) {
  const h = 1e-4, a = S.g(x + h, y), b = S.g(x - h, y), c = S.g(x, y + h), d = S.g(x, y - h);
  const xx = (a[0] - b[0]) / (2 * h), xy = (a[1] - b[1]) / (2 * h), yy = (c[1] - d[1]) / (2 * h), r = Math.hypot((xx - yy) / 2, xy);
  return Math.max(Math.abs((xx + yy) / 2 + r), Math.abs((xx + yy) / 2 - r));
}
/** Marching-squares segments for one level, in data coordinates. */
function contour(S, lev, n = 90) {
  const at = (i, j) => [S.x[0] + ((S.x[1] - S.x[0]) * i) / n, S.y[0] + ((S.y[1] - S.y[0]) * j) / n];
  const v = Array.from({ length: n + 1 }, (_, i) => Array.from({ length: n + 1 }, (_, j) => S.f(...at(i, j)) - S.fmin - lev));
  const seg = [];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    const q = [[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]], hit = [];
    for (let e = 0; e < 4; e++) { const a = q[e], b = q[(e + 1) % 4], u = v[a[0]][a[1]], w = v[b[0]][b[1]]; if (u < 0 !== w < 0) { const t = u / (u - w); hit.push(at(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)); } }
    for (let e = 0; e + 1 < hit.length; e += 2) seg.push([hit[e], hit[e + 1]]);
  }
  return seg;
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.9, maxHeight: 400, drag: true, label: 'Contour map with the path of each optimiser' });
  const h = lab.canvas({ parent: right, aspect: 0.9, maxHeight: 400, label: 'Log-scale plot of the gap to the minimum against iteration' });
  const pow = (v) => lab.fmt(10 ** v, 2);
  const surf = lab.select({ label: 'Surface', value: 'valley', options: Object.entries(SURF).map(([k, v]) => [k, v.name]), onChange: load });
  const lr = lab.slider({ label: 'Step size (GD, momentum)', min: -4, max: 0, step: 0.05, value: -1.25, format: pow, onInput: solve });
  const beta = lab.slider({ label: 'Momentum', min: 0, max: 0.99, step: 0.01, value: 0.8, onInput: solve });
  const ad = lab.slider({ label: 'Step size (Adam)', min: -3, max: 0, step: 0.05, value: -0.7, format: pow, onInput: solve });
  lab.legend(KEYS);
  const it = lab.readout('Iteration');
  const sharp = lab.readout('Step × curvature (GD, now)');
  const hits = lab.readout('Steps to reach 0.001 (GD / momentum / Adam)');
  let S, start, paths, lines, k = STEPS, plot;

  function solve() { paths = run(S, start, 10 ** lr.value, beta.value, 10 ** ad.value); }
  function load() {
    S = SURF[surf.value]; start = [...S.start]; lr.value = S.lr; ad.value = S.ad;
    const corner = Math.max(S.f(S.x[0], S.y[0]), S.f(S.x[1], S.y[1])) - S.fmin;
    lines = Array.from({ length: 11 }, (_, i) => contour(S, corner * 0.75 * 0.52 ** i));
    solve(); k = lab.playing ? 0 : STEPS;
  }
  load();
  const move = (px, py) => { start = [lab.clamp(plot.invX(px), ...S.x), lab.clamp(plot.invY(py), ...S.y)]; k = STEPS; solve(); };
  s.pointer({ onDown: move, onMove: move, onUp() { k = lab.playing ? 0 : STEPS; } });

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), n = Math.floor(k);
    plot = s.plot({ x: S.x, y: S.y, xlabel: 'x: drag to move the start', ylabel: 'y', grid: false });
    const { X, Y, box } = plot;
    ctx.save(); ctx.beginPath(); ctx.rect(box.x, box.y, box.w, box.h); ctx.clip();
    lines.forEach((seg, i) => { ctx.strokeStyle = lab.mix(c.line2, c.ink2, i / 14); ctx.lineWidth = 1; ctx.beginPath(); seg.forEach(([a, b]) => { ctx.moveTo(X(a[0]), Y(a[1])); ctx.lineTo(X(b[0]), Y(b[1])); }); ctx.stroke(); });
    ctx.restore();
    S.min.forEach((m) => { const x = X(m[0]), y = Y(m[1]); ctx.strokeStyle = c.ink; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x - 5, y - 5); ctx.lineTo(x + 5, y + 5); ctx.moveTo(x + 5, y - 5); ctx.lineTo(x - 5, y + 5); ctx.stroke(); });
    paths.forEach((path, i) => { const part = path.slice(0, n + 1), col = c[KEYS[i][0]]; plot.line(part, { color: col, width: 2 }); plot.points(part.slice(0, 40), { color: col, r: 2.4 }); });
    paths.forEach((path, i) => plot.points([path[Math.min(n, path.length - 1)]], { color: c[KEYS[i][0]], r: 6 }));
    plot.points([start], { color: c.ink, r: 5 });

    h.clear();
    const gap = (p) => lab.clamp(S.f(...p) - S.fmin, 1e-12, 1e12);
    const q = h.plot({ x: [0, STEPS], y: [1e-8, 1e3], log: 'y', xlabel: 'iteration', ylabel: 'f minus its minimum', yfmt: (v) => lab.pow10(Math.log10(v)) });
    paths.forEach((path, i) => q.line(path.slice(0, n + 1).map((p, j) => [j, gap(p)]), { color: c[KEYS[i][0]] }));
    it(n);
    const at = paths[0][Math.min(n, paths[0].length - 1)], r = 10 ** lr.value * sharpness(S, at);
    sharp(Number.isFinite(r) && r < 1e3 ? `${r.toFixed(2)}${r > 2 ? ' (over 2: unstable)' : ''}` : 'diverged');
    hits(paths.map((p) => { const j = p.findIndex((u) => S.f(...u) - S.fmin < 1e-3); return j < 0 ? 'no' : j; }).join(' / '));
  });
  lab.loop((dt) => { if (k < STEPS) k = Math.min(k + dt * (k < 40 ? 14 : 45), STEPS); });
  lab.button('Replay', () => { k = 0; lab.play(true); });
}
