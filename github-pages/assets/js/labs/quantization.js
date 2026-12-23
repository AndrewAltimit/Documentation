// Symmetric uniform quantization of real weights: q = clamp(round(w / s), -m, m),
// m = 2^(bits-1) - 1, s = clip * max|w| / m, with one s per tensor, row or group of 32.
// DATA is 16 rows x 128 columns of model.layers.14.mlp.down_proj.weight from
// Qwen2.5-1.5B (Apache-2.0), stored as int16 / 32767 * PEAK, base64. Rows are spread evenly
// over the layer's row maxima; the last one holds the largest weight in the matrix.
const ROWS = 16, COLS = 128, PEAK = 0.828125, FULL_ROW = 8960;
const DATA = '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';

function load() {
  const raw = atob(DATA);
  return Float64Array.from({ length: ROWS * COLS }, (_, i) => {
    const v = raw.charCodeAt(2 * i) | (raw.charCodeAt(2 * i + 1) << 8);
    return ((v > 32767 ? v - 65536 : v) / 32767) * PEAK;
  });
}

function quantize(w, size, bits, clip) {
  const m = 2 ** (bits - 1) - 1;
  const out = new Float64Array(w.length), steps = [];
  for (let g = 0; g < w.length; g += size) {
    let max = 0;
    for (let i = g; i < g + size; i++) max = Math.max(max, Math.abs(w[i]));
    const s = (clip * max) / m;
    steps.push(s);
    for (let i = g; i < g + size; i++) out[i] = Math.min(m, Math.max(-m, Math.round(w[i] / s))) * s;
  }
  return { out, steps, m };
}

export default function (lab) {
  const w = load();
  const strip = lab.canvas({ height: 270, label: 'The 128 weights of one row, the levels available to them, and the values they are rounded to' });
  const hist = lab.canvas({ height: 210, label: 'Histogram of the rounding error over all 2,048 weights, with the weights themselves for comparison' });
  const bits = lab.slider({ label: 'Bits', min: 2, max: 8, step: 1, value: 4, format: (v) => `INT${v}` });
  const gran = lab.select({ label: 'One scale per', value: 'tensor', options: [['tensor', 'Tensor'], ['row', 'Row (channel)'], ['group', 'Group of 32']] });
  const clip = lab.slider({ label: 'Range covered', min: 0.2, max: 1, step: 0.05, value: 1, format: (v) => `${Math.round(v * 100)}% of max` });
  const row = lab.slider({ label: 'Row shown', min: 1, max: ROWS, step: 1, value: 8, format: (v) => (v === ROWS ? `${v} (largest outlier)` : String(v)) });
  lab.legend([['c1', 'Original weight'], ['c2', 'Stored value'], ['c4', 'Error']]);
  const rSnr = lab.readout('Signal-to-noise');
  const rRel = lab.readout('Relative error');
  const rZero = lab.readout('Rounded to zero');
  const rBits = lab.readout('Bits per weight with scales');

  lab.draw(() => {
    const c = lab.colors;
    const size = { tensor: ROWS * COLS, row: COLS, group: 32 }[gran.value];
    const { out, steps, m } = quantize(w, size, bits.value, clip.value);

    // One row: dots are weights, short bars are the levels they land on.
    const r0 = (row.value - 1) * COLS;
    let top = 0;
    for (let i = 0; i < COLS; i++) top = Math.max(top, Math.abs(w[r0 + i]));
    const ctx = strip.clear();
    const p = strip.plot({ x: [0, COLS], y: [-1.12 * top, 1.12 * top], xlabel: 'position in the row', ylabel: 'weight', xticks: [0, 32, 64, 96, 128], grid: false });
    const span = Math.min(size, COLS);
    for (let g = 0; g < COLS; g += span) {
      const s = steps[Math.floor((r0 + g) / size)];
      ctx.strokeStyle = c.line2; ctx.lineWidth = 1;
      if (s * (p.Y(0) - p.Y(1)) < 2.5) continue;     // too dense to draw as separate lines
      for (let q = -m; q <= m; q++) {
        if (Math.abs(q * s) > 1.12 * top) continue;
        const y = p.Y(q * s);
        ctx.beginPath(); ctx.moveTo(p.X(g) + 2, y); ctx.lineTo(p.X(g + span) - 2, y); ctx.stroke();
      }
    }
    ctx.save(); ctx.beginPath(); ctx.rect(p.box.x, p.box.y, p.box.w, p.box.h); ctx.clip();
    for (let i = 0; i < COLS; i++) {
      const x = p.X(i + 0.5), a = p.Y(w[r0 + i]), b = p.Y(out[r0 + i]);
      ctx.globalAlpha = 0.45; ctx.strokeStyle = c.c4; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x, a); ctx.lineTo(x, b); ctx.stroke();
      ctx.globalAlpha = 1;
      ctx.fillStyle = c.c2; ctx.fillRect(x - 2.5, b - 1.5, 5, 3);
      strip.dot(x, a, 2.2, c.c1, false);
    }
    ctx.restore();

    // Error histogram over the whole sample, on the scale of the weights.
    const R = 0.1, N = 81, at = (v) => Math.floor(((v + R) / (2 * R)) * N);
    const he = new Float64Array(N), hw = new Float64Array(N);
    let sig = 0, noise = 0, zero = 0;
    for (let i = 0; i < w.length; i++) {
      const e = out[i] - w[i];
      sig += w[i] ** 2; noise += e * e; if (out[i] === 0) zero++;
      const a = at(e), b = at(w[i]);
      if (a >= 0 && a < N) he[a]++;
      if (b >= 0 && b < N) hw[b]++;
    }
    const share = (h) => Array.from(h, (v, i) => [-R + ((i + 0.5) * 2 * R) / N, Math.max((100 * v) / w.length, 0.02)]);
    const hc = hist.clear();
    const q = hist.plot({ x: [-R, R], y: [0.03, 130], log: 'y', xlabel: 'error (same units as the weights)', ylabel: 'share of weights (%, log scale)' });
    const bw = q.X((2 * R) / N) - q.X(0);
    hc.globalAlpha = 0.75; hc.fillStyle = c.c4;
    for (const [x, y] of share(he)) if (y > 0.03) hc.fillRect(q.X(x) - bw / 2 + 0.5, q.Y(y), bw - 1, q.box.y + q.box.h - q.Y(y));
    hc.globalAlpha = 1;
    q.line(share(hw), { color: c.c1 });

    const snr = 10 * Math.log10(sig / noise);
    rSnr(`${snr.toFixed(1)} dB`);
    rRel(`${(100 * Math.sqrt(noise / sig)).toFixed(snr > 20 ? 1 : 0)}%`);
    rZero(`${((100 * zero) / w.length).toFixed(1)}%`);
    // 16-bit scales; a full row of this matrix has 8,960 weights.
    const over = { tensor: 0, row: 16 / FULL_ROW, group: 16 / 32 }[gran.value];
    rBits((bits.value + over).toFixed(over > 0.01 ? 1 : 2).replace(/\.0+$/, ''));
  });
}
