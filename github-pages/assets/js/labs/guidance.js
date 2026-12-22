// Classifier-free guidance on a 2D mixture whose denoisers are known in closed form.
// Three "prompts" each own a forked set of Gaussians; the unconditional model is their union.
// The model's Gaussians are wider than the data's (M > W): this imitates a finite network, which smooths
// the score it learns, and is why unguided samples stray (Karras et al., "Guiding a Diffusion Model with
// a Bad Version of Itself", 2024). Guided denoiser: D = D_uncond + w (D_cond - D_uncond), DPM++ 2M.
const W = 0.06, M = 0.2, S_MAX = 14.61, S_MIN = 0.03, STEPS = 24, N = 300, REACH = 0.13;

/** Component means [x, y, class]: a stem that starts near the shared centre, then a fork. */
export const mixture = (() => {
  const out = [];
  for (let k = 0; k < 3; k++) {
    const a0 = Math.PI / 2 + (k * 2 * Math.PI) / 3;
    const put = (r, side) => out.push([r * Math.cos(a0) - side * Math.sin(a0), r * Math.sin(a0) + side * Math.cos(a0), k]);
    for (let i = 0; i < 8; i++) put(0.1 + i * 0.12, 0.1 * Math.sin(i * 0.8));
    for (let i = 1; i <= 8; i++) { put(0.94 + i * 0.09, i * 0.1); put(0.94 + i * 0.07, -i * 0.11); }
  }
  const n = out.length, v = out.reduce((s, m) => s + m[0] ** 2 + m[1] ** 2, 0) / (2 * n), k = Math.sqrt((1 - W * W) / v);
  return out.map((m) => [m[0] * k, m[1] * k, m[2]]);
})();

/** Denoiser outputs for one prompt and for the whole mixture. */
export function denoisers(x, y, sigma, cls) {
  const V = M * M + sigma * sigma;
  let near = Infinity, min = Infinity;
  const q = mixture.map((m) => { const e = ((x - m[0]) ** 2 + (y - m[1]) ** 2) / (2 * V); if (e < near && m[2] === cls) near = e; if (e < min) min = e; return e; });
  const acc = [[0, 0, 0], [0, 0, 0]];
  mixture.forEach((m, i) => {
    const u = Math.exp(min - q[i]); acc[1][0] += u; acc[1][1] += u * m[0]; acc[1][2] += u * m[1];
    if (m[2] === cls) { const c = Math.exp(near - q[i]); acc[0][0] += c; acc[0][1] += c * m[0]; acc[0][2] += c * m[1]; }
  });
  const g = (M * M) / V;
  const [cond, uncond] = acc.map(([w, a, b]) => [g * x + ((1 - g) * a) / w, g * y + ((1 - g) * b) / w]);
  return { cond, uncond };
}
const SIG = [...Array.from({ length: STEPS }, (_, i) => (S_MAX ** (1 / 7) + (i / (STEPS - 1)) * (S_MIN ** (1 / 7) - S_MAX ** (1 / 7))) ** 7), 0];

/** Sample one point; `band` applies guidance only at intermediate noise (Kynkaanniemi et al., 2024). */
export function sample(z, cls, w, band) {
  let x = z[0] * S_MAX, y = z[1] * S_MAX, old = null;
  const path = [[x, y]];
  for (let i = 0; i < STEPS; i++) {
    const s = SIG[i], t = SIG[i + 1], d = denoisers(x, y, s, cls);
    const k = band && (s < 0.28 || s > 2.9) ? 1 : w;
    const D = [0, 1].map((j) => d.uncond[j] + k * (d.cond[j] - d.uncond[j]));
    const c = old && t > 0 ? Math.log(s / t) / (2 * Math.log(SIG[i - 1] / s)) : 0, r = t / s;
    x = r * x + (1 - r) * (D[0] + (c ? c * (D[0] - old[0]) : 0));
    y = r * y + (1 - r) * (D[1] + (c ? c * (D[1] - old[1]) : 0));
    old = D; path.push([x, y]);
  }
  return path;
}
const near = (p, set) => set.some((q) => (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 < REACH * REACH);
/** Precision: share of samples that land on real data. Recall: share of real data that has a sample nearby. */
export const measure = (pts, real) => ({ hit: pts.filter((p) => near(p, real)).length / pts.length, cover: real.filter((p) => near(p, pts)).length / real.length });

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 1, maxHeight: 420, label: 'Samples for one prompt drawn over the real data of all three prompts' });
  const g = lab.canvas({ parent: right, aspect: 1, maxHeight: 420, label: 'Fidelity and coverage against guidance scale' });
  const w = lab.slider({ label: 'Guidance scale w', min: 0, max: 6, step: 0.1, value: 1, format: (v) => v.toFixed(1), onInput: () => build() });
  const cls = lab.select({ label: 'Prompt', options: [[0, 'A'], [1, 'B'], [2, 'C']], value: 0, onChange: () => { curve = null; build(); } });
  const band = lab.toggle({ label: 'Guide only at medium noise', onChange: () => { curve = null; build(); } });
  lab.legend([['c1', 'Generated for this prompt'], ['c2', 'Real data for this prompt'], ['ink3', 'Real data for the others']]);
  const fid = lab.readout('Samples on real data');
  const cov = lab.readout('Real data covered');

  const r = lab.rng(5);
  const normal = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
  const noise = Array.from({ length: N }, () => [normal(), normal()]);
  const real = Array.from({ length: 1050 }, (_, i) => { const m = mixture[i % mixture.length]; return [m[0] + W * normal(), m[1] + W * normal(), m[2]]; });
  const scales = [0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6];
  let paths, now, curve = null;
  function build() {
    const k = +cls.value, mine = real.filter((p) => p[2] === k);
    const run = (v) => noise.map((z) => sample(z, k, v, band.value));
    const ends = (ps) => measure(ps.map((p) => p[STEPS]), mine);
    if (!curve) curve = scales.map((v) => [v, ends(run(v))]);
    paths = run(w.value); now = ends(paths);
  }
  build();

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), k = +cls.value;
    const zoom = Math.min(s.w, s.h) / 2 / 2.9, X = (x) => s.w / 2 + x * zoom, Y = (y) => s.h * 0.55 - y * zoom;
    const dot = (p, rad) => { ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), rad, 0, 7); ctx.fill(); };
    real.forEach((p) => { ctx.fillStyle = p[2] === k ? c.c2 : c.ink3; ctx.globalAlpha = p[2] === k ? 0.45 : 0.25; dot(p, 2.8); });
    // Paths are drawn in x / sqrt(1 + sigma^2), so the starting noise fits on screen.
    ctx.strokeStyle = c.c1; ctx.lineWidth = 1.1; ctx.globalAlpha = 0.4;
    for (let i = 0; i < N; i += 20) { ctx.beginPath(); paths[i].forEach((p, j) => { const q = 1 / Math.sqrt(1 + SIG[j] ** 2); if (j) ctx.lineTo(X(p[0] * q), Y(p[1] * q)); else ctx.moveTo(X(p[0] * q), Y(p[1] * q)); }); ctx.stroke(); }
    ctx.fillStyle = c.c1; ctx.globalAlpha = 0.9;
    paths.forEach((p) => dot(p[STEPS], 2.2));
    ctx.globalAlpha = 1;
    ['A', 'B', 'C'].forEach((n, i) => { const a = Math.PI / 2 + (i * 2 * Math.PI) / 3; s.text(n, X(1.95 * Math.cos(a)), Y(1.95 * Math.sin(a)) + 5, { weight: 700, size: 16, align: 'center', color: i === k ? c.ink : c.ink2 }); });

    g.clear();
    const p = g.plot({ x: [0, 6], y: [0, 112], xlabel: 'guidance scale w', ylabel: 'percent', yticks: [0, 25, 50, 75, 100] });
    p.vline(1, { label: 'w = 1: no guidance' });
    const rows = [['hit', c.c4, 'samples on real data', now.hit], ['cover', c.c5, 'real data covered', now.cover]];
    rows.forEach(([key, col, , v]) => { p.line(curve.map(([x, m]) => [x, 100 * m[key]]), { color: col }); p.points([[w.value, 100 * v]], { color: col, r: 5.5 }); });
    // Name the upper curve above both lines and the lower one beneath them.
    const v3 = rows.map(([key]) => curve[6][1][key]), v4 = rows.map(([key]) => curve[7][1][key]), top = v4[0] > v4[1] ? 0 : 1;
    g.text(rows[top][2], p.X(5.95), p.Y(100 * Math.max(...v3)) - 8, { color: rows[top][1], align: 'right', weight: 600 });
    g.text(rows[1 - top][2], p.X(3.7), p.Y(100 * Math.min(...v4)) + 14, { color: rows[1 - top][1], align: 'right', weight: 600 });
    fid(`${(100 * now.hit).toFixed(0)}%`);
    cov(`${(100 * now.cover).toFixed(0)}%`);
  });
}
