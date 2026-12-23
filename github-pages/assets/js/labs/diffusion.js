// Diffusion in two dimensions with the exact denoiser.
// The data distribution is a mixture of many small Gaussians, so for x = x0 + sigma * noise the ideal
// denoiser D(x; sigma) = E[x0 | x] has a closed form and no network has to be trained. Sampling integrates
// the probability-flow ODE dx/dsigma = (x - D) / sigma (Karras et al., 2022) with the same update rules
// the image samplers use. Data has unit variance, like the scaled latents of SD, and the noise range is SD's.
const S_MAX = 14.61, S_MIN = 0.03, WIDTH = 0.05, N = 420;

const RAW = {
  spiral: () => Array.from({ length: 64 }, (_, i) => { const a = 0.9 + (i / 63) * 9.6; return [a * Math.cos(a), a * Math.sin(a)]; }),
  moons: () => Array.from({ length: 48 }, (_, i) => { const a = ((i % 24) / 23) * Math.PI; return i < 24 ? [Math.cos(a), Math.sin(a)] : [1 - Math.cos(a), 0.5 - Math.sin(a)]; }),
  ring: () => Array.from({ length: 8 }, (_, i) => [Math.cos((i * Math.PI) / 4), Math.sin((i * Math.PI) / 4)]),
};
/** Centre the components and scale them to unit variance per axis. */
export function shape(name) {
  const p = RAW[name](), n = p.length;
  const mx = p.reduce((s, q) => s + q[0], 0) / n, my = p.reduce((s, q) => s + q[1], 0) / n;
  const v = p.reduce((s, q) => s + (q[0] - mx) ** 2 + (q[1] - my) ** 2, 0) / (2 * n);
  const k = Math.sqrt((1 - WIDTH * WIDTH) / v);
  return p.map(([x, y]) => [(x - mx) * k, (y - my) * k]);
}
/** E[x0 | x] for the mixture, evaluated with a log-sum-exp shift. */
export function denoise(mu, x, y, sigma) {
  const V = WIDTH * WIDTH + sigma * sigma;
  let best = Infinity;
  const d = mu.map(([a, b]) => { const q = ((x - a) ** 2 + (y - b) ** 2) / (2 * V); if (q < best) best = q; return q; });
  let w = 0, cx = 0, cy = 0;
  for (let i = 0; i < mu.length; i++) { const e = Math.exp(best - d[i]); w += e; cx += e * mu[i][0]; cy += e * mu[i][1]; }
  const g = (WIDTH * WIDTH) / V;
  return [g * x + (1 - g) * (cx / w), g * y + (1 - g) * (cy / w)];
}
/** Noise levels visited: n values from S_MAX down to S_MIN, then 0. */
export function sigmas(kind, n) {
  const at = {
    karras: (u) => (S_MAX ** (1 / 7) + u * (S_MIN ** (1 / 7) - S_MAX ** (1 / 7))) ** 7,
    exponential: (u) => S_MAX * (S_MIN / S_MAX) ** u,
    even: (u) => S_MAX + u * (S_MIN - S_MAX),
  }[kind];
  return [...Array.from({ length: n }, (_, i) => at(n > 1 ? i / (n - 1) : 0)), 0];
}
/** Run a sampler from pure noise. Returns every state and every denoiser output. */
export function sample(mu, sig, method, start, normal) {
  let x = start.map(([a, b]) => [a * S_MAX, b * S_MAX]);
  const states = [x], guesses = [];
  let old = null;
  for (let i = 0; i < sig.length - 1; i++) {
    const s = sig[i], t = sig[i + 1];
    const D = x.map(([a, b]) => denoise(mu, a, b, s));
    guesses.push(D);
    let to = t, up = 0, G = D;
    if (method === 'ancestral' && t > 0) { up = Math.sqrt((t * t * (s * s - t * t)) / (s * s)); to = Math.sqrt(t * t - up * up); }
    if (method === 'dpm' && old && t > 0) { // DPM++ 2M: extrapolate the denoised estimate in log-sigma
      const c = Math.log(s / t) / (2 * Math.log(sig[i - 1] / s));
      G = D.map((d, j) => [d[0] + c * (d[0] - old[j][0]), d[1] + c * (d[1] - old[j][1])]);
    }
    x = x.map((p, j) => { const r = to / s; return [0, 1].map((k) => r * p[k] + (1 - r) * G[j][k] + (up ? up * normal() : 0)); });
    states.push(x); old = D;
  }
  return { states, guesses };
}
/** Sliced Wasserstein-1 distance between two equally sized point sets. */
export function distance(A, B) {
  let sum = 0;
  for (let k = 0; k < 24; k++) {
    const c = Math.cos((k * Math.PI) / 24), s = Math.sin((k * Math.PI) / 24);
    const f = (P) => Float64Array.from(P, (p) => p[0] * c + p[1] * s).sort();
    const a = f(A), b = f(B);
    for (let i = 0; i < a.length; i++) sum += Math.abs(a[i] - b[i]) / a.length;
  }
  return sum / 24;
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 1, maxHeight: 430, label: 'Two-dimensional samples moving between the data distribution and pure noise' });
  const g = lab.canvas({ parent: right, aspect: 1, maxHeight: 430, drag: true, label: 'Noise level against progress: a smooth rise while noise is added, then one dot per sampling step' });
  const kind = lab.select({ label: 'Data', options: [['spiral', 'Spiral'], ['moons', 'Two moons'], ['ring', 'Eight clusters']], onChange: () => build() });
  const method = lab.select({ label: 'Sampler', options: [['euler', 'Euler'], ['ancestral', 'Euler ancestral'], ['dpm', 'DPM++ 2M']], onChange: () => build() });
  const sched = lab.select({ label: 'Schedule', options: [['karras', 'Karras'], ['exponential', 'Exponential'], ['even', 'Even in sigma']], onChange: () => build() });
  const steps = lab.slider({ label: 'Sampling steps', min: 1, max: 50, step: 1, value: 20, onInput: () => build() });
  const guess = lab.toggle({ label: "Show the denoiser's current guess" });
  lab.legend([['ink3', 'Target distribution'], ['c2', 'Real data, being noised'], ['c1', 'Generated samples'], ['c3', "Denoiser's guess"]]);
  const where = lab.readout('Now');
  const level = lab.readout('Noise level');
  const err = lab.readout('Final distance from target');

  let mu, data, eps, sig, run, target, score, floor;
  let u = 1.6, hold = 0; // u: 0..1 adds noise, 1..2 generates
  function build() {
    const r = lab.rng(12);
    const normal = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
    mu = shape(kind.value);
    const draw = () => Array.from({ length: N }, (_, i) => { const m = mu[Math.floor(((i + r()) / N) * mu.length)]; return [m[0] + WIDTH * normal(), m[1] + WIDTH * normal()]; });
    data = draw(); target = draw();
    const loose = () => Array.from({ length: N }, () => { const m = mu[Math.floor(r() * mu.length)]; return [m[0] + WIDTH * normal(), m[1] + WIDTH * normal()]; });
    floor = [0, 1, 2, 3].reduce((s) => s + distance(loose(), target) / 4, 0); // what random sampling alone gives
    eps = data.map(() => [normal(), normal()]);
    sig = sigmas(sched.value, steps.value);
    run = sample(mu, sig, method.value, eps, normal);
    score = distance(run.states[steps.value], target);
  }
  build();
  const forward = (v) => S_MIN * (S_MAX / S_MIN) ** v;
  g.pointer({ sideways: true,
    onDown(px) { lab.play(false); scrub(px); },
    onMove(px) { scrub(px); },
  });
  let axes = null;
  const scrub = (px) => { if (axes) { u = lab.clamp(axes.invX(px), 0, 2); hold = 0; } };

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear();
    const R = Math.min(s.w, s.h) / 2, zoom = R / 2.75;
    const px = (p, q) => [s.w / 2 + p[0] * q * zoom, s.h / 2 - p[1] * q * zoom];
    const unit = (sg) => 1 / Math.sqrt(1 + sg * sg); // keep the cloud the same size on screen
    ctx.fillStyle = c.ink3; ctx.globalAlpha = 0.3;
    target.forEach((p) => { ctx.beginPath(); ctx.arc(...px(p, 1), 2.2, 0, 7); ctx.fill(); });
    ctx.globalAlpha = 1;
    let sg, pts, col;
    if (u < 1) {
      sg = forward(u); col = c.c2;
      pts = data.map((p, i) => px([p[0] + sg * eps[i][0], p[1] + sg * eps[i][1]], unit(sg)));
      where('adding noise');
    } else {
      const f = Math.min((u - 1) * steps.value, steps.value - 1e-9), k = Math.floor(f), w = f - k;
      const at = (i, j) => px(run.states[j][i], unit(sig[j]));
      sg = sig[k] + w * (sig[k + 1] - sig[k]); col = c.c1;
      pts = data.map((_, i) => { const a = at(i, k), b = at(i, k + 1); return [a[0] + w * (b[0] - a[0]), a[1] + w * (b[1] - a[1])]; });
      ctx.strokeStyle = c.c1; ctx.lineWidth = 1.2; ctx.globalAlpha = 0.55;
      for (let i = 0; i < N; i += 26) { ctx.beginPath(); for (let j = 0; j <= k; j++) { const q = at(i, j); if (j) ctx.lineTo(...q); else ctx.moveTo(...q); } ctx.lineTo(...pts[i]); ctx.stroke(); }
      ctx.globalAlpha = 1;
      if (guess.value) { ctx.fillStyle = c.c3; run.guesses[k].forEach((p) => { ctx.beginPath(); ctx.arc(...px(p, 1), 2.6, 0, 7); ctx.fill(); }); }
      where(`generating, step ${k + 1} of ${steps.value}`);
    }
    ctx.fillStyle = col; ctx.globalAlpha = 0.85;
    pts.forEach((p) => { ctx.beginPath(); ctx.arc(p[0], p[1], 2.1, 0, 7); ctx.fill(); });
    ctx.globalAlpha = 1;

    g.clear();
    axes = g.plot({ x: [0, 2.12], y: [0.02, 30], log: 'y', xticks: [0, 1, 2], xfmt: (v) => ['data', 'noise', 'image'][v], ylabel: 'noise level σ (log scale), drag to scrub', yfmt: (v) => String(v) });
    axes.vline(1);
    axes.line([[0, S_MIN], [1, S_MAX]], { color: c.c2, width: 2.5 });
    const dots = sig.slice(0, -1).map((v, i) => [1 + i / steps.value, v]);
    axes.line([...dots, [2, 0.02]], { color: c.c1, width: 1.5 });
    axes.points(dots, { color: c.c1, r: 3, ring: false });
    axes.vline(u, { color: c.accent, dash: [] });
    level(`σ = ${sg < 0.01 ? '0' : lab.fmt(sg, 2)}`);
    err(`${score.toFixed(2)} (perfect sampling: ${floor.toFixed(2)})`);
  });
  lab.loop((dt) => {
    if (hold > 0) { hold -= dt; if (hold <= 0) u = 0; return; }
    u += dt / (u < 1 ? 2.2 : 4.5);
    if (u >= 2) { u = 2; hold = 2.2; }
  });
}
