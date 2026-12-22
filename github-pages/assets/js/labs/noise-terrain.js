// Fractal terrain from 2D gradient (Perlin) noise: 8 unit gradients, quintic fade,
// a seeded permutation table. Colours are fixed land tints, as in a printed map.
const TINT = [[0, [28, 74, 120]], [0.44, [92, 152, 186]], [0.5, [205, 194, 150]], [0.53, [104, 146, 82]], [0.66, [92, 116, 66]], [0.78, [128, 112, 92]], [0.9, [226, 228, 230]], [1, [250, 250, 252]]];
const SPAN = 4;        // map width in units of the first octave's wavelength
const WATER = 0.5;     // normalised sea level

export function makeNoise(random) {
  const perm = Uint8Array.from({ length: 256 }, (_, i) => i);
  for (let i = 255; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [perm[i], perm[j]] = [perm[j], perm[i]]; }
  const gx = [], gy = [];
  for (let i = 0; i < 8; i++) { gx.push(Math.cos((i * Math.PI) / 4)); gy.push(Math.sin((i * Math.PI) / 4)); }
  const fade = (t) => t * t * t * (t * (6 * t - 15) + 10);
  return (x, y) => {
    const xi = Math.floor(x), yi = Math.floor(y), u = x - xi, v = y - yi;
    const corner = (dx, dy) => { const h = perm[(perm[(xi + dx) & 255] + yi + dy) & 255] & 7; return gx[h] * (u - dx) + gy[h] * (v - dy); };
    const a = fade(u), b = fade(v);
    const top = corner(0, 0) + a * (corner(1, 0) - corner(0, 0));
    const bottom = corner(0, 1) + a * (corner(1, 1) - corner(0, 1));
    return (top + b * (bottom - top)) * Math.SQRT2;       // scaled to [-1, 1]
  };
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.8, maxHeight: 380, drag: true, label: 'Shaded relief map of generated terrain, with a horizontal section line' });
  const g = lab.canvas({ parent: right, aspect: 0.8, maxHeight: 380, label: 'Height profile along the section line' });
  const style = lab.select({ label: 'Octave shape', options: [['fbm', 'fBm (plain noise)'], ['ridged', 'Ridged, (1 − |n|)²'], ['billow', 'Billow, |n|']], value: 'fbm' });
  const oct = lab.slider({ label: 'Octaves', min: 1, max: 8, step: 1, value: 6, format: String });
  const lac = lab.slider({ label: 'Lacunarity', min: 1.5, max: 3, step: 0.05, value: 2, format: (v) => v.toFixed(2) });
  const gain = lab.slider({ label: 'Gain', min: 0.2, max: 0.9, step: 0.01, value: 0.5, format: (v) => v.toFixed(2) });
  let seed = 5;
  lab.button('New seed', () => { seed += 1; noise = makeNoise(lab.rng(seed)); });
  const hurst = lab.readout('Roughness exponent H');
  const share = lab.readout('First octave share of amplitude');
  const land = lab.readout('Land');
  let noise = makeNoise(lab.rng(seed));
  let cut = 0.45;
  s.pointer({ onDown: (x, y) => { cut = lab.clamp(y / s.h, 0.01, 0.99); }, onMove: (x, y) => { cut = lab.clamp(y / s.h, 0.01, 0.99); } });

  // Height in [0, 1]. `n` limits the octaves but keeps the full normalisation.
  function height(x, y, n = oct.value) {
    let amp = 1, freq = 1, sum = 0, norm = 0;
    for (let i = 0; i < oct.value; i++) {
      if (i < n) {
        const v = noise(x * freq + 17.3 * i + 40, y * freq + 9.1 * i + 40);
        sum += amp * (style.value === 'fbm' ? v : style.value === 'ridged' ? 2 * (1 - Math.abs(v)) ** 2 - 1.05 : 2.6 * Math.abs(v) - 0.65);
      }
      norm += amp; amp *= gain.value; freq *= lac.value;
    }
    return lab.clamp(0.5 + 0.62 * (sum / norm) + 0.03, 0, 1);
  }
  const tint = (h) => {
    let i = 1;
    while (i < TINT.length - 1 && h > TINT[i][0]) i++;
    const [a, ca] = TINT[i - 1], [b, cb] = TINT[i], t = (h - a) / (b - a);
    return ca.map((c, k) => c + (cb[k] - c) * t);
  };
  const buffer = document.createElement('canvas');
  let key = '';
  let wet = 0;

  function render() {
    const W = Math.min(320, Math.round(s.w)), H = Math.round((W * s.h) / s.w);
    const k = [seed, style.value, oct.value, lac.value, gain.value, W, H].join();
    if (k === key) return;                                // the section line moves without recomputing
    key = k; buffer.width = W; buffer.height = H;
    const h = new Float32Array((W + 1) * (H + 1));
    for (let y = 0; y <= H; y++) for (let x = 0; x <= W; x++) h[y * (W + 1) + x] = height((x / W) * SPAN, (y / W) * SPAN);
    const b = buffer.getContext('2d'), img = b.createImageData(W, H);
    wet = 0;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const i = y * (W + 1) + x, z = h[i], sea = z < WATER;
      if (sea) wet++;
      // Lambert shading, light from the upper left; vertical scale exaggerated for relief
      const dx = (h[i + 1] - z) * W * 0.16, dy = (h[i + W + 1] - z) * W * 0.16;
      const lit = sea ? 1 : 0.35 + (0.95 * Math.max(0, 0.5 * dx + 0.5 * dy + 0.707)) / Math.hypot(dx, dy, 1);
      const c = tint(z), o = (y * W + x) * 4;
      for (let q = 0; q < 3; q++) img.data[o + q] = c[q] * lit;
      img.data[o + 3] = 255;
    }
    b.putImageData(img, 0, 0);
    wet /= W * H;
  }

  lab.draw(() => {
    const c = lab.colors;
    render();
    const ctx = s.clear();
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(buffer, 0, 0, s.w, s.h);
    const y = cut * s.h;
    ctx.lineWidth = 4; ctx.strokeStyle = 'rgba(0,0,0,.45)'; ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(s.w, y); ctx.stroke();
    ctx.lineWidth = 1.8; ctx.strokeStyle = '#fff'; ctx.stroke();
    g.clear();
    const p = g.plot({ x: [0, SPAN], y: [0, 1], xlabel: 'distance (wavelengths of octave 1)', ylabel: 'height along the line' });
    const row = (y / s.w) * SPAN;
    p.hline(WATER, { label: 'sea level' });
    p.line((x) => height(x, row, 1), { color: c.c2, dash: [5, 4], width: 1.8 });
    p.line((x) => height(x, row), { color: c.c1 });
    hurst((-Math.log(gain.value) / Math.log(lac.value)).toFixed(2));
    let sum = 0;
    for (let i = 0; i < oct.value; i++) sum += gain.value ** i;
    share(`${(100 / sum).toFixed(0)}%`);
    land(`${(100 * (1 - wet)).toFixed(0)}%`);
  });
  lab.legend([['c1', 'All octaves'], ['c2', 'First octave alone (dashed)']]);
}
