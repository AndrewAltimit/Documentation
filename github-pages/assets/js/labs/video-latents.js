// From clip to tokens to compute, using each model's published configuration:
// VAE strides, patch size, width, depth and feed-forward size.
//   latent frames T = (frames - 1) / st + 1 (causal VAE keeps the first frame)
//   attention scores: 2 matmuls (Q K^T, then A V) = 4 * N * M * a FLOPs per layer,
//   N = query tokens, M = tokens each one can see, a = total attention width.
//   other layers: 2 FLOPs per weight that a video token passes through.
// Text and audio tokens, normalisation and modulation are left out (small).
const MODELS = {
  wan: { name: 'Wan 2.2 A14B', fps: 16, st: 4, ss: 8, ch: 16, p: 2, d: 5120, a: 5120, heads: 40, L: 40, w: 6 * 5120 ** 2 + 2 * 5120 * 13824 },
  wan5: { name: 'Wan 2.2 TI2V-5B', fps: 24, st: 4, ss: 16, ch: 48, p: 2, d: 3072, a: 3072, heads: 24, L: 30, w: 6 * 3072 ** 2 + 2 * 3072 * 14336 },
  hy: { name: 'HunyuanVideo 1.5', fps: 24, st: 4, ss: 16, ch: 32, p: 1, d: 2048, a: 2048, heads: 16, L: 54, w: 12 * 2048 ** 2 },
  h3: { name: 'MiniMax H3', fps: 24, st: 4, ss: 16, ch: 24, p: 2, d: 5376, a: 7168, heads: 56, L: 50, w: 4 * 5376 * 7168 + 3 * 5376 * 14336 },
  ltx: { name: 'LTX-2 (video stream)', fps: 24, st: 8, ss: 32, ch: 128, p: 1, d: 4096, a: 4096, heads: 32, L: 48, w: 14 * 4096 ** 2 },
};
const SIZES = { 480: [832, 480], 720: [1280, 720], 1080: [1920, 1088], 2160: [3840, 2176] };
const REACH = 2; // latent frames either side in the local option
const H100 = 0.58; // PFLOP/s sustained, inferred from the LTX-2 paper's Wan 2.2 timing

function count(m, size, seconds, attn) {
  const [W, H] = SIZES[size];
  const cell = m.ss * m.p;
  const T = Math.max(1, Math.round((seconds * m.fps) / m.st)) + 1;
  const w = Math.floor(W / cell), h = Math.floor(H / cell), S = w * h, N = T * S;
  let pairs = N * N;
  let extra = 0;
  if (attn === 'split') { pairs = N * (S + T); extra = 4 * m.d * m.a; } // a second set of Q, K, V, O projections
  if (attn === 'local') { pairs = 0; for (let t = 0; t < T; t++) pairs += S * S * (Math.min(T - 1, t + REACH) - Math.max(0, t - REACH) + 1); }
  return { frames: (T - 1) * m.st + 1, T, w, h, S, N, cell, lat: [m.ch, T, h * m.p, w * m.p], pairs,
    score: (4 * pairs * m.a * m.L) / 1e15, rest: (2 * N * (m.w + extra) * m.L) / 1e15,
    ratio: (3 * ((T - 1) * m.st + 1) * m.ss * m.ss) / (m.ch * T), matrix: pairs * m.heads * 2 };
}
const bytes = (b) => (b >= 1e12 ? `${(b / 1e12).toFixed(1)} TB` : b >= 1e10 ? `${(b / 1e9).toFixed(0)} GB` : `${(b / 1e9).toFixed(1)} GB`);
const flops = (p) => (p >= 100 ? p.toFixed(0) : p >= 1 ? p.toFixed(1) : p.toFixed(2));

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.86, minHeight: 300, maxHeight: 400, label: 'The clip as a stack of latent frames divided into tokens, with the tokens one query attends to shaded' });
  const g = lab.canvas({ parent: right, aspect: 0.86, minHeight: 300, maxHeight: 400, label: 'Compute per forward pass against clip length, split into attention scores and all other layers' });
  const model = lab.select({ label: 'Model', options: Object.entries(MODELS).map(([k, m]) => [k, m.name]), value: 'wan' });
  const size = lab.select({ label: 'Resolution', options: Object.entries(SIZES).map(([k, [w, h]]) => [k, `${w} × ${h}`]), value: '720' });
  const attn = lab.select({ label: 'Attention', options: [['full', 'Full 3D'], ['local', 'Local: 2 frames either side'], ['split', 'Factorised: space, then time']], value: 'full' });
  const secs = lab.slider({ label: 'Clip length', min: 1, max: 20, step: 0.5, value: 5, format: (v) => `${v} s` });
  lab.legend([['accent', 'Query token'], ['c1', 'Attention scores'], ['c2', 'All other layers']]);
  const oLat = lab.readout('Latent (C × T × H × W)');
  const oTok = lab.readout('Tokens');
  const oMat = lab.readout('Scores per layer if stored, fp16');
  const oFlop = lab.readout('One forward pass');

  function stack(c, r, m) {
    const ctx = s.clear();
    const px = Math.min(s.w * 0.5, 230), py = px * (r.h / r.w);
    const gapX = Math.min((s.w - px - 24) / Math.max(r.T - 1, 1), 26), gapY = gapX * 0.42;
    const top = 52, dx = gapX * (r.T - 1), dy = Math.min(gapY * (r.T - 1), s.h * 0.3);
    const x0 = (s.w - px - dx) / 2, y0 = top + dy;
    const at = (t) => [x0 + gapX * t, y0 - (r.T > 1 ? (dy * t) / (r.T - 1) : 0)];
    const q = 0, qi = Math.floor(r.w * 0.35), qj = Math.floor(r.h * 0.45), k = px / r.w;
    const seen = (t) => attn.value === 'full' || (attn.value === 'local' && Math.abs(t - q) <= REACH) || (attn.value === 'split' && t === q);
    for (let t = r.T - 1; t >= 0; t--) {
      const [x, y] = at(t);
      ctx.fillStyle = seen(t) ? lab.mix(c.bg, c.c1, 0.3) : c.surface;
      ctx.fillRect(x, y, px, py);
      ctx.strokeStyle = seen(t) ? c.c1 : c.line2; ctx.lineWidth = 1; ctx.strokeRect(x, y, px, py);
      // Factorised: the same position in every other frame. Only its right edge shows, so mark that row there.
      if (attn.value === 'split' && t !== q) { ctx.fillStyle = c.c1; ctx.fillRect(x + px - Math.max(gapX - 2, 1), y + qj * k, Math.max(gapX - 2, 1), Math.max(k, 5)); }
    }
    // The front frame carries the token grid.
    const [fx, fy] = at(0);
    ctx.globalAlpha = k < 4 ? 0.35 : 0.6; ctx.lineWidth = 0.5; ctx.strokeStyle = c.ink3; ctx.beginPath();
    for (let i = 1; i < r.w; i++) { ctx.moveTo(fx + i * k, fy); ctx.lineTo(fx + i * k, fy + py); }
    for (let j = 1; j < r.h; j++) { ctx.moveTo(fx, fy + j * k); ctx.lineTo(fx + px, fy + j * k); }
    ctx.stroke(); ctx.globalAlpha = 1;
    s.dot(fx + (qi + 0.5) * k, fy + (qj + 0.5) * k, 5, c.accent);
    s.text(`${r.T} latent frames of ${r.w} × ${r.h} tokens`, 8, 18, { weight: 600 });
    s.text(`${r.frames} video frames, ${m.fps} fps, time ÷${m.st}`, 8, 36, { color: c.ink2 });
    // Inset at a fixed scale: a 128 px square of the picture.
    const n = 128 / r.cell, z = 72, ix = 12, iy = s.h - z - 10;
    ctx.fillStyle = c.bg; ctx.fillRect(ix, iy, z, z);
    ctx.strokeStyle = c.ink2; ctx.lineWidth = 1; ctx.beginPath();
    for (let i = 0; i <= n; i++) { const o = (i * z) / n; ctx.moveTo(ix + o, iy); ctx.lineTo(ix + o, iy + z); ctx.moveTo(ix, iy + o); ctx.lineTo(ix + z, iy + o); }
    ctx.stroke();
    s.text('128 × 128 px of picture', ix + z + 12, iy + 28, { color: c.ink2 });
    s.text(`is ${n * n} tokens, ${r.cell} px each`, ix + z + 12, iy + 46, { color: c.ink2 });
  }

  lab.draw(() => {
    const c = lab.colors, m = MODELS[model.value];
    const r = count(m, size.value, secs.value, attn.value);
    stack(c, r, m);
    g.clear();
    const xs = Array.from({ length: 39 }, (_, i) => 1 + i / 2);
    const all = xs.map((x) => [x, count(m, size.value, x, attn.value)]);
    const p = g.plot({ x: [0, 21], y: [0.001, 1000], log: 'y', xlabel: 'clip length (s)', ylabel: 'PFLOP per forward pass', yfmt: (v) => (v >= 1 || v < 0.001 ? String(v) : v.toFixed(Math.round(-Math.log10(v)))) });
    p.line(all.map(([x, a]) => [x, a.rest]), { color: c.c2 });
    p.line(all.map(([x, a]) => [x, a.score]), { color: c.c1, width: 2.5 });
    p.vline(secs.value);
    p.points([[secs.value, r.rest]], { color: c.c2, r: 5 });
    p.points([[secs.value, r.score]], { color: c.c1, r: 5 });
    oLat(r.lat.join(' × '));
    oTok(r.N.toLocaleString('en-US'));
    oMat(bytes(r.matrix));
    const tot = r.score + r.rest, sec = tot / H100;
    oFlop(`${flops(tot)} PFLOP, about ${sec < 10 ? sec.toFixed(1) : sec.toFixed(0)} s on an H100`);
  });
}
