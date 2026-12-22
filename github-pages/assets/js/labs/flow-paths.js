// From noise to data in one dimension, with the exact velocity field instead of a trained network.
// Data: a mixture of narrow Gaussians, so E[x0 | x_t] has a closed form and every error shown comes
// from taking too few steps. Training pairs follow x_t = a(t) x0 + b(t) eps:
//   rectified flow  a = 1 - t,       b = t            (straight pairs)
//   diffusion       a = cos(pi t/2), b = sin(pi t/2)  (variance preserving)
// Sampling: x_s = a_s x0hat + b_s epshat, which is DDIM, and for the flow path exactly an Euler step.
// Reflow retrains on (noise, endpoint) pairs produced by the exact flow. In 1D that map is monotone, so
// each noise quantile is joined to the same data quantile, the lines never cross, and one step is exact.
const MODES = [[-2, 0.4], [0.6, 0.25], [2, 0.35]];
const SD = 0.22, YM = 3.6, M = 600, W = 160, HT = 180;
const PATHS = {
  flow: (t) => [1 - t, t],
  diffusion: (t) => [Math.cos((Math.PI * t) / 2), Math.sin((Math.PI * t) / 2)],
  reflow: (t) => [1 - t, t],
};
const gaussian = (x, m, s) => Math.exp(-0.5 * ((x - m) / s) ** 2) / (s * Math.sqrt(2 * Math.PI));

/** Density of x_t at x, and the mean of x0 given x_t = x. */
function posterior(x, a, b) {
  const v = a * a * SD * SD + b * b, gain = (a * SD * SD) / v;
  const logs = MODES.map(([m, w]) => Math.log(w) - (x - a * m) ** 2 / (2 * v)), top = Math.max(...logs);
  let p = 0, mean = 0;
  MODES.forEach(([m], i) => { const q = Math.exp(logs[i] - top); p += q; mean += q * (m + gain * (x - a * m)); });
  return [(p * Math.exp(top)) / Math.sqrt(2 * Math.PI * v), mean / p];
}
/** x at n evenly spaced quantiles of a density, by integrating it. */
function quantiles(pdf, n) {
  const h = 0.001, out = []; let x = -5, cdf = 0;
  for (let i = 0; i < n; i++) { while (cdf < (i + 0.5) / n && x < 5) { cdf += pdf(x + h / 2) * h; x += h; } out.push(x); }
  return out;
}
const target = (x) => posterior(x, 1, 0)[0];

export default function (lab) {
  const s = lab.canvas({ aspect: 0.52, minHeight: 320, maxHeight: 470, label: 'Left: sample paths from noise to data, drawn over the density at every time. Right: distribution of the finished samples against the target' });
  const path = lab.select({ label: 'Trained on', options: [['flow', 'Rectified flow: straight pairs'], ['diffusion', 'Diffusion: curved pairs'], ['reflow', 'Rectified flow, after reflow']], onChange: run });
  const steps = lab.slider({ label: 'Steps (network calls)', min: 1, max: 50, step: 1, value: 20, onInput: run });
  const pairs = lab.toggle({ label: 'Show training pairs instead' });
  lab.legend([['c2', 'Generated samples'], ['c1', 'Exact density']]);
  const err = lab.readout('Average error of a sample');
  const between = lab.readout('Samples between the modes');
  const noise = quantiles((x) => gaussian(x, 0, 1), M), data = quantiles(target, M);
  const rnd = lab.rng(5), order = data.map((_, i) => [rnd(), i]).sort((p, q) => p[0] - q[0]).map((p) => p[1]);
  const heats = {};
  let runs;

  function run() {
    const f = PATHS[path.value], n = steps.value;
    runs = noise.map((z, i) => {
      let x = z; const p = [x];
      for (let k = 0; k < n; k++) {
        const [a, b] = f(1 - k / n), [as, bs] = k === n - 1 ? [1, 0] : f(1 - (k + 1) / n);
        const hat = path.value === 'reflow' ? data[i] : posterior(x, a, b)[1];
        x = as * hat + (bs * (x - a * hat)) / b;
        p.push(x);
      }
      return p;
    });
  }
  /** Density of x_t over all times as an image; alpha carries the density. */
  function heat(color) {
    const key = path.value + color;
    if (heats[key]) return heats[key];
    const f = PATHS[path.value], el = document.createElement('canvas'), dy = (2 * YM) / HT;
    el.width = W; el.height = HT;
    const g = el.getContext('2d'), img = g.createImageData(W, HT), rgb = [1, 3, 5].map((i) => parseInt(color.slice(i, i + 2), 16));
    for (let i = 0; i < W; i++) {
      const [a, b] = f(1 - (i + 0.5) / W), col = new Float64Array(HT);
      if (path.value === 'reflow') {
        const at = noise.map((z, j) => (YM - (a * data[j] + b * z)) / dy);
        for (let j = 0; j + 1 < M; j++) { // spread each 1/M of probability evenly between neighbouring quantiles
          const hi = at[j], lo = at[j + 1], d = 1 / (M * dy * Math.max(hi - lo, 1e-6));
          for (let r = Math.max(0, Math.floor(lo)); r <= Math.min(HT - 1, Math.floor(hi)); r++) col[r] += d * Math.max(0, Math.min(hi, r + 1) - Math.max(lo, r));
        }
      } else for (let r = 0; r < HT; r++) col[r] = posterior(YM - dy * (r + 0.5), a, b)[0];
      col.forEach((d, r) => { const o = 4 * (r * W + i); rgb.forEach((v, c) => { img.data[o + c] = v; }); img.data[o + 3] = 190 * Math.min(1, Math.sqrt(d / 0.75)); });
    }
    g.putImageData(img, 0, 0);
    heats[key] = el;
    return el;
  }
  run();

  lab.draw(() => {
    const ctx = s.clear(), k = lab.colors, n = steps.value, f = PATHS[path.value];
    const wide = Math.round(s.w * (s.w < 480 ? 0.7 : 0.76));
    const p = s.plot({ x: [0, 1], y: [-YM, YM], xticks: [], xlabel: 'pure noise (left) to data (right)', ylabel: 'value of the sample', box: { x: 0, y: 0, w: wide, h: s.h }, grid: false });
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(heat(k.c1), p.box.x, p.box.y, p.box.w, p.box.h);
    for (let i = 7; i < M; i += 24) {
      const line = pairs.value && path.value !== 'reflow'
        ? Array.from({ length: 41 }, (_, j) => { const [a, b] = f(1 - j / 40); return [j / 40, a * data[order[i]] + b * noise[i]]; })
        : runs[i].map((x, j) => [j / n, x]);
      p.line(line, { color: pairs.value ? k.ink2 : k.c2, width: 1.4 });
      if (!pairs.value && n <= 12) p.points(line, { color: k.c2, r: 2.5, ring: false });
    }
    const ends = runs.map((r) => r[n]).sort((a, b) => a - b), bins = 60, dx = (2 * YM) / bins, count = new Array(bins).fill(0);
    ends.forEach((x) => { const b = Math.floor((x + YM) / dx); if (b >= 0 && b < bins) count[b] += 1; });
    const L = wide + 4, scale = (d) => L + (s.w - L - 8) * Math.min(1, d / 0.85);
    ctx.fillStyle = k.c2; ctx.globalAlpha = 0.6;
    count.forEach((c, b) => { if (c) { const top = p.Y(-YM + (b + 1) * dx), low = p.Y(-YM + b * dx); ctx.fillRect(L, top + 0.5, scale(c / (M * dx)) - L, low - top - 1); } });
    ctx.globalAlpha = 1; ctx.strokeStyle = k.c1; ctx.lineWidth = 2; ctx.beginPath();
    for (let i = 0; i <= 300; i++) { const y = -YM + (2 * YM * i) / 300; ctx[i ? 'lineTo' : 'moveTo'](scale(target(y)), p.Y(y)); }
    ctx.stroke();
    ctx.strokeStyle = k.line2; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(L + 0.5, p.box.y); ctx.lineTo(L + 0.5, p.box.y + p.box.h); ctx.stroke();
    s.text('result', L + 4, 14, { color: k.ink2 });
    err((ends.reduce((a, x, i) => a + Math.abs(x - data[i]), 0) / M).toFixed(3));
    between(`${((100 * ends.filter((x) => MODES.every(([m]) => Math.abs(x - m) > 3 * SD)).length) / M).toFixed(0)}%`);
  });
}
