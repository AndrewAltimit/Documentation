// Three solvers for the 2D Poisson equation (five-point stencil, zero boundary), all starting from the
// same error: damped Jacobi (weight 4/5), conjugate gradients, and multigrid V-cycles with one Jacobi
// sweep before and two after each coarse-grid correction, full weighting and bilinear interpolation.
// The equation is A u = 0, so the exact solution is 0 and the iterate itself is the error.
// Work is counted in stencil applications on the fine grid. Inner products are free here, which
// flatters conjugate gradients on a large machine.
const WEIGHT = 0.8, MAXWORK = 4000;
const at = (n, i, j) => j * (n + 2) + i; // arrays carry a border of zeros

/** r = f - A u, with A = 4u - neighbours, i.e. h^2 times the Laplacian. */
function residual(n, u, f) {
  const r = new Float64Array(u.length), s = n + 2;
  for (let j = 1; j <= n; j++) for (let i = 1, p = at(n, 1, j); i <= n; i++, p++) r[p] = (f ? f[p] : 0) - 4 * u[p] + u[p - 1] + u[p + 1] + u[p - s] + u[p + s];
  return r;
}
function smooth(n, u, f) { const r = residual(n, u, f); for (let p = 0; p < u.length; p++) u[p] += (WEIGHT / 4) * r[p]; }

/** One V-cycle on A u = f. Returns its cost in point updates. */
export function vcycle(n, u, f) {
  if (n === 1) { u[at(1, 1, 1)] = f[at(1, 1, 1)] / 4; return 1; }
  smooth(n, u, f);
  const r = residual(n, u, f), m = (n - 1) / 2, s = n + 2, R = new Float64Array((m + 2) ** 2), E = new Float64Array((m + 2) ** 2);
  for (let j = 1; j <= m; j++) for (let i = 1; i <= m; i++) {
    const p = at(n, 2 * i, 2 * j); // full weighting times 4, because h^2 is inside A
    R[at(m, i, j)] = (4 * r[p] + 2 * (r[p - 1] + r[p + 1] + r[p - s] + r[p + s]) + r[p - s - 1] + r[p - s + 1] + r[p + s - 1] + r[p + s + 1]) / 4;
  }
  const cost = vcycle(m, E, R);
  for (let j = 1; j <= n; j++) for (let i = 1; i <= n; i++) {
    const a = i >> 1, b = j >> 1, c = i & 1, d = j & 1;
    u[at(n, i, j)] += (E[at(m, a, b)] + E[at(m, a + c, b)] + E[at(m, a, b + d)] + E[at(m, a + c, b + d)]) / 4;
  }
  smooth(n, u, f); smooth(n, u, f);
  return cost + 4 * n * n;
}

const norm = (v) => Math.sqrt(v.reduce((a, x) => a + x * x, 0));
/** Run one method; returns snapshots {work, steps, err, u}, thinned to about 24 per decade of work. */
export function solve(method, n, start, tol = 1e-8) {
  const u = start.slice(), zero = new Float64Array(u.length), e0 = norm(u), snaps = [{ work: 0, steps: 0, err: 1, u: u.slice() }];
  let work = 0, r = residual(n, u), d = r.slice(), rr = r.reduce((a, x) => a + x * x, 0), next = 1;
  for (let k = 1; work < MAXWORK; k++) {
    if (method === 'jacobi') { smooth(n, u, zero); work++; } else if (method === 'mg') work += vcycle(n, u, zero) / (n * n);
    else {
      const Ad = residual(n, d).map((x) => -x), a = rr / d.reduce((s, x, i) => s + x * Ad[i], 0);
      for (let i = 0; i < u.length; i++) { u[i] += a * d[i]; r[i] -= a * Ad[i]; }
      const old = rr; rr = r.reduce((s, x) => s + x * x, 0);
      for (let i = 0; i < d.length; i++) d[i] = r[i] + (rr / old) * d[i];
      work++;
    }
    const err = norm(u) / e0, done = err < tol;
    if (work >= next || done || work >= MAXWORK) { snaps.push({ work, steps: k, err, u: Float32Array.from(u) }); next = Math.max(work * 1.1, work + 0.5); }
    if (done) break;
  }
  return snaps;
}
/** Smooth hills plus noise of similar size, zero on the border. */
export function initial(n, rnd) {
  const u = new Float64Array((n + 2) ** 2);
  for (let j = 1; j <= n; j++) for (let i = 1; i <= n; i++) {
    const x = i / (n + 1), y = j / (n + 1), S = Math.sin, P = Math.PI;
    u[at(n, i, j)] = S(P * x) * S(P * y) * 0.6 + 0.6 * S(2 * P * x) * S(3 * P * y) + 1.6 * (rnd() - 0.5);
  }
  return u;
}

const NAMES = [['jacobi', 'Jacobi', 'c1', 'sweeps'], ['cg', 'Conjugate gradients', 'c2', 'iterations'], ['mg', 'Multigrid', 'c3', 'V-cycles']];
export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 1, minHeight: 280, maxHeight: 360, label: 'Map of the remaining error of the selected solver' });
  const g = lab.canvas({ parent: right, aspect: 1, minHeight: 280, maxHeight: 360, label: 'Error against work for the three solvers, both on log scales' });
  let runs, hold = 0;
  const build = () => { const u = initial(+size.value, lab.rng(5)); runs = Object.fromEntries(NAMES.map(([id]) => [id, solve(id, +size.value, u)])); };
  const how = lab.select({ label: 'Show the error of', options: NAMES.map(([id, name]) => [id, name]), value: 'jacobi' });
  const size = lab.select({ label: 'Grid', options: [['31', '31 × 31'], ['63', '63 × 63'], ['127', '127 × 127']], value: '63', onChange: build });
  const work = lab.slider({ label: 'Work so far', min: 0, max: 3.6, step: 0.01, value: 1.04, format: (v) => `${(10 ** v).toFixed(0)} sweeps` });
  lab.legend(NAMES.map(([, name, c]) => [c, name]));
  const outs = NAMES.map(([, name]) => lab.readout(`${name}, to 1e-8`));
  const oNow = lab.readout('Shown');
  const tile = document.createElement('canvas');
  build();

  lab.draw(() => {
    const c = lab.colors, n = +size.value, w = 10 ** work.value;
    const now = (id) => runs[id].reduce((m, q) => (q.work <= w + 1e-9 ? q : m));
    const f = now(how.value), top = Math.max(...f.u.map(Math.abs)) || 1, ctx = s.clear();
    tile.width = tile.height = n + 2;
    const img = tile.getContext('2d').createImageData(n + 2, n + 2), rgb = (h) => [1, 3, 5].map((k) => parseInt(h.slice(k, k + 2), 16));
    const mid = rgb(c.bg), pos = rgb(c.c2), neg = rgb(c.c1);
    f.u.forEach((v, p) => { const t = Math.min(1, Math.abs(v) / top), e = v > 0 ? pos : neg; for (let k = 0; k < 3; k++) img.data[4 * p + k] = mid[k] + (e[k] - mid[k]) * t; img.data[4 * p + 3] = 255; });
    tile.getContext('2d').putImageData(img, 0, 0);
    const side = Math.min(s.w - 16, s.h - 34), x0 = (s.w - side) / 2;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(tile, x0, 26, side, side);
    ctx.lineWidth = 1; ctx.strokeStyle = c.line2; ctx.strokeRect(x0, 26, side, side);
    const meta = NAMES.find(([id]) => id === how.value);
    s.text(`${meta[1]}: error, colour scale ± ${lab.fmt(top, 2)}`, x0, 16, { color: c.ink2 });
    g.clear();
    const p = g.plot({ x: [1, MAXWORK], y: [1e-8, 1.5], log: 'xy', xlabel: 'work (fine-grid stencil sweeps)', ylabel: 'error, relative to the start', yfmt: (v) => lab.pow10(Math.log10(v)), xfmt: (v) => String(v) });
    NAMES.forEach(([id, , col]) => p.line(runs[id].slice(1).map((q) => [q.work, q.err]), { color: c[col], width: id === how.value ? 3 : 1.8 }));
    p.vline(w);
    NAMES.forEach(([id, , col]) => { const q = now(id); if (q.work) p.points([[q.work, Math.max(q.err, 1e-8)]], { color: c[col], r: id === how.value ? 6 : 4 }); });
    NAMES.forEach(([id, , , unit], i) => { const q = runs[id][runs[id].length - 1]; outs[i](q.err < 1e-8 ? `${q.steps} ${unit}` : `more than ${MAXWORK} ${unit}`); });
    oNow(`${f.steps} ${meta[3]}, error ${f.err < 1e-3 ? f.err.toExponential(1) : lab.fmt(f.err, 2)}`);
  });
  lab.loop((dt) => { if (work.value < 3.59) work.value += dt * 0.3; else if ((hold += dt) > 2) { work.value = 0; hold = 0; } }, { autoplay: false });
}
