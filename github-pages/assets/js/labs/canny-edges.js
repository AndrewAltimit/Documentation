// The Canny detector on a small synthetic photo: Gaussian blur, Sobel gradient, non-maximum suppression,
// then hysteresis (a weak pixel survives only if 8-connected to a strong one). Magnitude is |gx| + |gy| on
// 0-255 values, as in cv2.Canny's default (L2gradient=False), so the thresholds are on OpenCV's scale.
const W = 192, H = 144;

/** A house on a hill against a sky gradient, with grass texture and sensor noise. */
export function scene(rand) {
  const im = new Float32Array(W * H);
  const wave = Array.from({ length: 60 }, () => [rand() * 6.28, 0.25 + rand() * 0.9, (rand() - 0.5) * 1.6]);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    let v = 205 - y * 0.35;                                                              // sky
    if (Math.hypot(x - 158, y - 28) < 13) v = 246;                                       // sun
    const hill = 96 + 9 * Math.sin(x / 31);
    if (y > hill) { v = 104; for (const [p, k, m] of wave) v += 1.7 * Math.sin(p + k * (x + m * y)); } // grass
    if (x > 48 && x < 112 && y > 62 && y < 116) v = 166;                                 // wall
    if (x > 84 && x < 112 && y > 62 && y < 116) v = 150;                                 // shaded side: a faint edge
    if (y > 34 && y <= 62 && Math.abs(x - 80) < (y - 34) * 1.42) v = 78;                 // roof
    if (x > 60 && x < 73 && y > 86 && y < 116) v = 60;                                   // door
    if (x > 91 && x < 105 && y > 78 && y < 92) v = 214;                                  // window
    im[y * W + x] = Math.min(255, Math.max(0, v + (rand() + rand() + rand() - 1.5) * 9));
  }
  return im;
}
export function blur(src, sigma) {
  if (sigma < 0.2) return src;
  const r = Math.ceil(3 * sigma), k = Array.from({ length: 2 * r + 1 }, (_, i) => Math.exp(-((i - r) ** 2) / (2 * sigma * sigma)));
  const sum = k.reduce((a, b) => a + b), tmp = new Float32Array(W * H), out = new Float32Array(W * H);
  const cl = (v, m) => Math.min(m - 1, Math.max(0, v));
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { let s = 0; for (let i = -r; i <= r; i++) s += k[i + r] * src[y * W + cl(x + i, W)]; tmp[y * W + x] = s / sum; }
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { let s = 0; for (let i = -r; i <= r; i++) s += k[i + r] * tmp[cl(y + i, H) * W + x]; out[y * W + x] = s / sum; }
  return out;
}
/** Gradient magnitude after non-maximum suppression (0 where suppressed). */
export function thin(im) {
  const mag = new Float32Array(W * H), gx = new Float32Array(W * H), gy = new Float32Array(W * H), out = new Float32Array(W * H);
  for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
    const i = y * W + x, a = im[i - W - 1], b = im[i - W], c = im[i - W + 1], d = im[i - 1], f = im[i + 1], g = im[i + W - 1], h = im[i + W], k = im[i + W + 1];
    gx[i] = c + 2 * f + k - a - 2 * d - g; gy[i] = g + 2 * h + k - a - 2 * b - c; mag[i] = Math.abs(gx[i]) + Math.abs(gy[i]);
  }
  for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
    const i = y * W + x, ax = Math.abs(gx[i]), ay = Math.abs(gy[i]);
    const step = ay < 0.4142 * ax ? 1 : ay > 2.4142 * ax ? W : gx[i] * gy[i] > 0 ? W + 1 : W - 1;
    if (mag[i] > mag[i - step] && mag[i] >= mag[i + step]) out[i] = mag[i];
  }
  return out;
}
/** 2 = strong, 1 = weak but kept, 3 = weak and dropped, 0 = nothing. */
export function hysteresis(m, lo, hi) {
  const out = new Uint8Array(W * H), stack = [];
  for (let i = 0; i < W * H; i++) if (m[i] > hi) { out[i] = 2; stack.push(i); } else if (m[i] > lo) out[i] = 3;
  while (stack.length) { const i = stack.pop(); for (const d of [-W - 1, -W, -W + 1, -1, 1, W - 1, W, W + 1]) if (out[i + d] === 3) { out[i + d] = 1; stack.push(i + d); } }
  return out;
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const a = lab.canvas({ parent: left, aspect: 0.75, minHeight: 200, maxHeight: 420, label: 'Synthetic photograph of a house on a grassy hill' });
  const b = lab.canvas({ parent: right, aspect: 0.75, minHeight: 200, maxHeight: 420, label: 'Canny edge map of the photograph' });
  const lo = lab.slider({ label: 'Low threshold', min: 10, max: 300, step: 5, value: 100, onInput: (v) => { if (hi.value < v) hi.value = v; } });
  const hi = lab.slider({ label: 'High threshold', min: 10, max: 400, step: 5, value: 200, onInput: (v) => { if (lo.value > v) lo.value = v; } });
  const sg = lab.slider({ label: 'Blur first (sigma)', min: 0, max: 3, step: 0.1, value: 0, format: (v) => `${v.toFixed(1)} px` });
  const show = lab.toggle({ label: 'Show dropped weak pixels', value: true });
  lab.legend([['ink', 'Strong edge'], ['c1', 'Weak, kept by a strong neighbour'], ['c2', 'Weak, dropped']]);
  const out = lab.readout('Edge pixels in the map');
  const src = scene(lab.rng(7));
  const tile = document.createElement('canvas'); tile.width = W; tile.height = H;
  const tc = tile.getContext('2d');
  const paint = (s, pix) => {
    const img = tc.createImageData(W, H);
    for (let i = 0; i < W * H; i++) { const [r, g, bl] = pix(i); img.data.set([r, g, bl, 255], i * 4); }
    tc.putImageData(img, 0, 0);
    const k = Math.min(s.w / W, s.h / H), ctx = s.clear();
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(tile, (s.w - W * k) / 2, (s.h - H * k) / 2, W * k, H * k);
  };
  const rgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  let last = -1, soft, ridge;
  lab.draw(() => {
    const c = lab.colors;
    if (sg.value !== last) { last = sg.value; soft = blur(src, last); ridge = thin(soft); }
    const e = hysteresis(ridge, lo.value, hi.value);
    paint(a, (i) => [soft[i], soft[i], soft[i]]);
    const pal = [rgb(c.surface), rgb(c.c1), rgb(c.ink), show.value ? rgb(c.c2) : rgb(c.surface)];
    paint(b, (i) => pal[e[i]]);
    const n = e.reduce((s, v) => s + (v === 1 || v === 2), 0);
    out(`${n} (${((100 * n) / (W * H)).toFixed(1)}%)`);
  });
}
