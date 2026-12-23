// A 2x2 matrix as a map of the plane. The left panel is the input, the right
// panel the output. Drag the two columns of A on the right, or x on the left.
// Eigenvalues come from the characteristic polynomial, singular values from
// the eigenproblem of A^T A; both are closed forms in two dimensions.
const PRESETS = {
  Stretch: [2, 1, 1, 2],            // [a, b, c, d] for [[a, b], [c, d]]
  'Two eigenvectors, not perpendicular': [2, 1, 0, 1],
  Shear: [1, 1, 0, 1],
  Rotation: [0.8, -0.6, 0.6, 0.8],
  'Rotation and scaling': [1, -1, 1, 1],
  Reflection: [0.6, 0.8, 0.8, -0.6],
  'Nearly singular': [2, 1.9, 1, 1],
  'Projection (singular)': [0.8, 0.4, 0.4, 0.2],
  Identity: [1, 0, 0, 1],
};
const R = 3.35; // half-width of each panel in units

export function eigen([a, b, c, d]) {
  const m = (a + d) / 2, q = m * m - (a * d - b * c);
  if (q < -1e-9) return { complex: true, re: m, im: Math.sqrt(-q), vecs: [] };
  const r = Math.sqrt(Math.max(q, 0));
  const vals = [m + r, m - r];
  if (Math.abs(b) + Math.abs(c) + Math.abs(a - d) < 1e-9) return { vals, every: true, vecs: [] };
  const vec = (l) => { const u = [b, l - a], v = [l - d, c]; const w = Math.hypot(...u) > Math.hypot(...v) ? u : v; const n = Math.hypot(...w); return [w[0] / n, w[1] / n]; };
  return { vals, vecs: r < 1e-6 ? [vec(m)] : vals.map(vec) };
}
export function svd([a, b, c, d]) {
  const p = a * a + c * c, q = b * b + d * d, o = a * b + c * d;
  const t = 0.5 * Math.atan2(2 * o, p - q); // principal angle of A^T A
  const v1 = [Math.cos(t), Math.sin(t)], v2 = [-v1[1], v1[0]];
  return { s1: Math.hypot(a * v1[0] + b * v1[1], c * v1[0] + d * v1[1]), s2: Math.hypot(a * v2[0] + b * v2[1], c * v2[0] + d * v2[1]), v1, v2 };
}

export default function (lab) {
  const [l, r] = lab.row(2);
  const opt = { aspect: 1, minHeight: 240, maxHeight: 420, drag: true };
  const s = lab.canvas({ ...opt, parent: l, label: 'Input plane: unit square, unit circle and a draggable vector x' });
  const g = lab.canvas({ ...opt, parent: r, label: 'Output plane: the image of the grid, square, circle and x under the matrix, with draggable columns' });
  let A = [...PRESETS.Stretch], x = [1.3, 0.3], held = -1;
  const pre = lab.select({ label: 'Matrix', options: Object.keys(PRESETS), value: 'Stretch', onChange: (k) => { if (PRESETS[k]) A = [...PRESETS[k]]; } });
  const showE = lab.toggle({ label: 'Eigenvectors', value: true });
  const showS = lab.toggle({ label: 'Singular vectors', value: true });
  lab.legend([['c1', 'First column'], ['c2', 'Second column'], ['c3', 'x and Ax'], ['c4', 'Eigenvector lines'], ['c5', 'Circle and singular vectors']]);
  const outA = lab.readout('A'), outD = lab.readout('det'), outE = lab.readout('Eigenvalues'), outS = lab.readout('Singular values'), outK = lab.readout('Condition number'), outT = lab.readout('Angle from x to Ax');

  const map = ([p, q]) => [A[0] * p + A[1] * q, A[2] * p + A[3] * q];
  const view = (f) => { const k = Math.min(f.w, f.h) / (2 * R); return { k, P: ([p, q]) => [f.w / 2 + p * k, f.h / 2 - q * k], Q: (u, v) => [(u - f.w / 2) / k, (f.h / 2 - v) / k] }; };
  const snap = (v) => lab.clamp(Math.round(v * 10) / 10, -3, 3) || 0;
  const setX = (u, v) => { x = view(s).Q(u, v).map(snap); };
  s.pointer({ onDown: setX, onMove: setX });
  g.pointer({
    onDown(u, v) {
      const p = view(g).Q(u, v);
      const d = [0, 1].map((j) => Math.hypot(p[0] - A[j], p[1] - A[j + 2]));
      held = d[0] < d[1] ? 0 : 1;
      return d[held] * view(g).k < 40;
    },
    onMove(u, v) { const p = view(g).Q(u, v).map(snap); A[held] = p[0]; A[held + 2] = p[1]; pre.input.selectedIndex = -1; },
  });

  function panel(f, M, title) {
    const c = lab.colors, ctx = f.clear(), { P, k } = view(f);
    const seg = (a, b, col, w, dash = []) => { ctx.strokeStyle = col; ctx.lineWidth = w; ctx.setLineDash(dash); ctx.beginPath(); ctx.moveTo(...P(a)); ctx.lineTo(...P(b)); ctx.stroke(); ctx.setLineDash([]); };
    for (let i = -8; i <= 8; i++) { seg([i, -20], [i, 20], c.grid, 1); seg([-20, i], [20, i], c.grid, 1); }
    ctx.globalAlpha = 0.5;
    if (f === g) for (let i = -30; i <= 30; i++) { seg(M([i, -40]), M([i, 40]), c.c1, 1); seg(M([-40, i]), M([40, i]), c.c2, 1); }
    ctx.globalAlpha = 1;
    seg([-20, 0], [20, 0], c.line2, 1.4); seg([0, -20], [0, 20], c.line2, 1.4);
    ctx.globalAlpha = 0.22; ctx.fillStyle = c.accent; ctx.beginPath();
    [[0, 0], [1, 0], [1, 1], [0, 1]].forEach((p, i) => ctx[i ? 'lineTo' : 'moveTo'](...P(M(p)))); ctx.closePath(); ctx.fill(); ctx.globalAlpha = 1;
    const e = eigen(A), sv = svd(A);
    if (showE.value) e.vecs.forEach((v) => seg([-9 * v[0], -9 * v[1]], [9 * v[0], 9 * v[1]], c.c4, 2, [7, 5]));
    ctx.strokeStyle = c.c5; ctx.lineWidth = 2; ctx.beginPath();
    for (let i = 0; i <= 90; i++) { const t = (i * Math.PI) / 45; ctx[i ? 'lineTo' : 'moveTo'](...P(M([Math.cos(t), Math.sin(t)]))); }
    ctx.stroke();
    const o = P([0, 0]);
    const vec = (p, col, name, w = 2.6, side = 0) => { // side: label beside the shaft, clear of the column labels
      const q = P(p), n = Math.hypot(...p);
      f.arrow(...o, ...q, col, w, 11);
      if (n * k > 12) f.text(name, q[0] + ((side ? p[1] : p[0]) / n) * (side || 14), q[1] - ((side ? -p[0] : p[1]) / n) * (side || 13), { align: 'center', base: 'middle', size: 14, weight: 650 });
    };
    if (showS.value && sv.s1 - sv.s2 > 0.01) { // equal singular values: every perpendicular pair would do
      vec(M(sv.v1), c.c5, f === g ? '\u03c3\u2081u\u2081' : 'v\u2081', 1.6, 17); if (sv.s2 > 0.05 || f === s) vec(M(sv.v2), c.c5, f === g ? '\u03c3\u2082u\u2082' : 'v\u2082', 1.6, -17); }
    if (f === g) { vec([A[0], A[2]], c.c1, 'a\u2081'); vec([A[1], A[3]], c.c2, 'a\u2082'); f.dot(...P([A[0], A[2]]), 6, c.c1); f.dot(...P([A[1], A[3]]), 6, c.c2); }
    vec(M(x), c.c3, f === g ? 'Ax' : 'x', 3);
    if (f === s) f.dot(...P(x), 6, c.c3);
    ctx.fillStyle = c.bg; ctx.globalAlpha = 0.85; ctx.fillRect(0, 0, f === g ? 118 : 86, 22); ctx.globalAlpha = 1;
    f.text(title, 6, 15, { weight: 650 });
  }

  lab.draw(() => {
    panel(s, (p) => p, 'Input: drag x');
    panel(g, map, 'Output: drag a\u2081, a\u2082');
    const n = (v) => (Math.abs(v) < 5e-7 ? '0' : v.toFixed(2).replace(/\.?0+$/, '').replace('-', '\u2212'));
    const e = eigen(A), { s1, s2 } = svd(A), y = map(x);
    outA(`[${n(A[0])} ${n(A[1])}; ${n(A[2])} ${n(A[3])}]`);
    outD(n(A[0] * A[3] - A[1] * A[2]));
    outE(e.complex ? `${n(e.re)} \u00b1 ${n(e.im)}i` : `${n(e.vals[0])}, ${n(e.vals[1])}`);
    outS(`${n(s1)}, ${n(s2)}`);
    outK(s2 < 1e-6 ? 'infinite' : lab.fmt(s1 / s2, 3));
    const ang = Math.atan2(x[0] * y[1] - x[1] * y[0], x[0] * y[0] + x[1] * y[1]);
    outT(Math.hypot(...x) < 1e-9 || Math.hypot(...y) < 1e-6 ? 'undefined' : `${n((ang * 180) / Math.PI)}\u00b0`);
  });
}
