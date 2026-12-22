// A 3x3 kernel sliding over a small image (cross-correlation, as in every deep-learning
// library). Drag the window on either picture; edit any weight.
const S = 28;
const PRESETS = {
  edgev: ['Vertical edges (Sobel)', [-1, 0, 1, -2, 0, 2, -1, 0, 1]],
  edgeh: ['Horizontal edges (Sobel)', [-1, -2, -1, 0, 0, 0, 1, 2, 1]],
  blur: ['Blur (mean)', Array(9).fill(1 / 9)],
  sharp: ['Sharpen', [0, -1, 0, -1, 5, -1, 0, -1, 0]],
  lap: ['Laplacian', [0, 1, 0, 1, -4, 1, 0, 1, 0]],
  same: ['Identity', [0, 0, 0, 0, 1, 0, 0, 0, 0]],
  shift: ['Shift by one pixel', [0, 0, 0, 1, 0, 0, 0, 0, 0]],
};
const IMAGES = {
  scene(x, y) { // house, sun, hill
    if (Math.hypot(x - 21, y - 6) < 3.3) return 1;
    if (x >= 6 && x <= 16 && y >= 13 && y <= 23) { if (x >= 10 && x <= 12 && y >= 17) return 0.1; if (x >= 14 && x <= 15 && y >= 15 && y <= 16) return 0.9; return 0.6; }
    if (y >= 6 && y <= 12 && Math.abs(x - 11) <= (y - 5) * 0.95) return 0.85;
    if (y > 23 - 3 * Math.exp(-(((x - 23) / 4) ** 2))) return 0.35;
    return 0.15 + 0.008 * y;
  },
  digit(x, y) { const t = Math.hypot((x - 13.5) / 5.2, (y - 8.6) / 4.6), u = Math.hypot((x - 13.5) / 6.2, (y - 18.6) / 5.4); const d = Math.min(Math.abs(t - 1) * 4.8, Math.abs(u - 1) * 5.8); return Math.min(1, Math.max(0.05, 1.65 - d)); },
  ball(x, y) { const u = (x - 13.5) / 10, v = (y - 13.5) / 10, q = 1 - u * u - v * v; return q <= 0 ? 0.1 : Math.max(0.12, 0.95 * (-0.5 * u - 0.5 * v + 0.7 * Math.sqrt(q))); },
  stripes(x, y) { return y < 14 ? (Math.floor(x / 3) % 2 ? 0.85 : 0.15) : (Math.floor(y / 3) % 2 ? 0.85 : 0.15); },
};
/** Correlate img (h x w arrays) with a flat 3x3 kernel. */
export function convolve(img, K, stride = 1, pad = 0) {
  const n = Math.floor((img.length + 2 * pad - 3) / stride) + 1;
  return Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => {
    let s = 0;
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) s += K[3 * a + b] * (img[i * stride + a - pad]?.[j * stride + b - pad] ?? 0);
    return s;
  }));
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const opts = { aspect: 1, minHeight: 250, maxHeight: 360, drag: true };
  const A = lab.canvas({ ...opts, parent: left, label: 'Input image with the kernel window' });
  const B = lab.canvas({ ...opts, parent: right, label: 'Output feature map' });
  const M = lab.canvas({ height: 156, label: 'Pixels under the window times kernel weights, summed' });
  let K = [...PRESETS.edgev[1]], pos = [16, 6], sweep = -1;

  const box = document.createElement('div');
  box.className = 'lab__ctl';
  box.style.cssText = 'max-width:13rem';
  box.innerHTML = '<span>Kernel weights</span><div style="display:grid;grid-template-columns:repeat(3,1fr);gap:4px"></div>';
  const inputs = K.map((_, i) => {
    const e = document.createElement('input');
    Object.assign(e, { type: 'text', inputMode: 'decimal', autocomplete: 'off', className: 'lab__num' });
    e.setAttribute('aria-label', `Weight row ${Math.floor(i / 3) + 1}, column ${(i % 3) + 1}`);
    e.style.textAlign = 'center';
    e.addEventListener('input', () => { const v = parseFloat(e.value.replace('−', '-')); K[i] = Number.isFinite(v) ? v : 0; preset.value = 'custom'; lab.redraw(); });
    box.lastChild.append(e);
    return e;
  });
  const show = () => inputs.forEach((e, i) => { e.value = String(+K[i].toFixed(3)); });
  const preset = lab.select({ label: 'Kernel', value: 'edgev', options: [...Object.entries(PRESETS).map(([k, [n]]) => [k, n]), ['custom', 'Custom']], onChange: (k) => { if (PRESETS[k]) { K = [...PRESETS[k][1]]; show(); } } });
  lab.controls.append(box);
  show();
  const image = lab.select({ label: 'Image', value: 'scene', options: [['scene', 'House'], ['digit', 'Digit'], ['ball', 'Shaded ball'], ['stripes', 'Stripes']] });
  const stride = lab.select({ label: 'Stride', value: '1', options: ['1', '2'], onChange: () => { sweep = -1; } });
  const pad = lab.toggle({ label: 'Zero padding (1 pixel)', onChange: () => { sweep = -1; } });
  const relu = lab.toggle({ label: 'ReLU on the output' });
  const oS = lab.readout('Output size'), oP = lab.readout('Weights'), oD = lab.readout('A dense layer would need');

  const size = () => Math.floor((S + 2 * pad.value - 3) / +stride.value) + 1;
  const geo = (s, n) => { const c = Math.min(s.w, s.h - 22) / n; return { c, x: (s.w - c * n) / 2, y: 22 }; };
  const place = (s, input) => (px, py) => {
    const n = size(), P = pad.value ? 1 : 0, g = geo(s, input ? S + 2 * P : n), u = (px - g.x) / g.c, v = (py - g.y) / g.c, st = +stride.value;
    pos = (input ? [(u - 1.5) / st, (v - 1.5) / st] : [u - 0.5, v - 0.5]).map((t) => lab.clamp(Math.round(t), 0, n - 1));
    sweep = -1; lab.play(false);
  };
  A.pointer({ onDown: place(A, true), onMove: place(A, true) });
  B.pointer({ onDown: place(B, false), onMove: place(B, false) });

  const grey = (v) => lab.mix('#0e1318', '#f6f6f4', v);
  /** Cells snapped to device-independent pixels, so no seams show between them. */
  const cellRect = (ctx, g, x, y) => { const a = Math.round(g.x + x * g.c), b = Math.round(g.y + y * g.c); ctx.fillRect(a, b, Math.round(g.x + (x + 1) * g.c) - a, Math.round(g.y + (y + 1) * g.c) - b); };
  const num = (v) => (Math.abs(v) < 5e-3 ? '0' : String(+v.toFixed(2))).replace('-', '−');
  lab.draw(() => {
    const c = lab.colors, n = size(), P = pad.value ? 1 : 0, st = +stride.value;
    pos = pos.map((t) => lab.clamp(t, 0, n - 1));
    if (sweep >= 0) pos = [Math.floor(sweep) % n, Math.floor(sweep / n)];
    const img = Array.from({ length: S }, (_, y) => Array.from({ length: S }, (_, x) => Math.round(20 * IMAGES[image.value](x, y)) / 20));
    const out = convolve(img, K, st, P).map((r) => r.map((v) => (relu.value ? Math.max(v, 0) : v)));
    const signed = K.some((k) => k < 0);
    const top = Math.max(1e-9, signed ? 0 : 1, ...out.flat().map(Math.abs));
    const shade = (v) => (signed ? lab.mix(c.bg, v < 0 ? c.c2 : c.c1, Math.abs(v) / top) : grey(v / top));

    let ctx = A.clear();
    let g = geo(A, S + 2 * P);
    A.text('Input, 28 × 28', g.x, 14, { color: c.ink2 });
    ctx.fillStyle = grey(0); ctx.globalAlpha = 0.35; ctx.fillRect(g.x, g.y, g.c * (S + 2 * P), g.c * (S + 2 * P)); ctx.globalAlpha = 1;
    img.forEach((r, y) => r.forEach((v, x) => { ctx.fillStyle = grey(v); cellRect(ctx, g, x + P, y + P); }));
    ctx.lineWidth = 3; ctx.strokeStyle = c.accent; ctx.strokeRect(g.x + pos[0] * st * g.c, g.y + pos[1] * st * g.c, 3 * g.c, 3 * g.c);

    ctx = B.clear();
    g = geo(B, n);
    B.text(`Output, ${n} × ${n}${signed ? ': blue positive, orange negative' : ''}`, g.x, 14, { color: c.ink2 });
    out.forEach((r, y) => r.forEach((v, x) => { if (sweep >= 0 && y * n + x > sweep) return; ctx.fillStyle = shade(v); cellRect(ctx, g, x, y); }));
    ctx.lineWidth = 1; ctx.strokeStyle = c.line2; ctx.strokeRect(g.x, g.y, g.c * n, g.c * n);
    ctx.lineWidth = 3; ctx.strokeStyle = c.accent; ctx.strokeRect(g.x + pos[0] * g.c - 1, g.y + pos[1] * g.c - 1, g.c + 2, g.c + 2);

    ctx = M.clear();
    const cell = Math.min(42, (M.w - 60) / 9), gap = 26, W = 9 * cell + 2 * gap, wide = M.w > W + 130, x0 = (M.w - W - (wide ? 130 : 0)) / 2, y0 = 30, ch = 32;
    const px = K.map((_, i) => img[pos[1] * st + Math.floor(i / 3) - P]?.[pos[0] * st + (i % 3) - P] ?? 0);
    const grid = (k, title, vals, fill, ink) => {
      const X = x0 + k * (3 * cell + gap);
      M.text(title, X, 22, { color: c.ink2 });
      vals.forEach((v, i) => { const x = X + (i % 3) * cell, y = y0 + Math.floor(i / 3) * ch; ctx.fillStyle = fill(v); ctx.fillRect(x + 1, y + 1, cell - 2, ch - 2); M.text(num(v), x + cell / 2, y + ch / 2, { align: 'center', base: 'middle', size: 12.5, color: ink(v) }); });
      if (k) M.text(k === 1 ? '×' : '=', X - gap / 2, y0 + 1.5 * ch, { align: 'center', base: 'middle', size: 18 });
    };
    grid(0, 'Pixels', px, grey, (v) => (v > 0.5 ? '#0e1318' : '#f6f6f4'));
    const mk = Math.max(...K.map(Math.abs), 1e-9);
    grid(1, 'Kernel', K, (v) => lab.mix(c.surface, v < 0 ? c.c2 : c.c1, (0.45 * Math.abs(v)) / mk), () => c.ink);
    const pr = K.map((k, i) => k * px[i]), mp = Math.max(...pr.map(Math.abs), 1e-9);
    grid(2, 'Products', pr, (v) => lab.mix(c.surface, v < 0 ? c.c2 : c.c1, (0.45 * Math.abs(v)) / mp), () => c.ink);
    const sum = pr.reduce((a, b) => a + b, 0), txt = `sum = ${num(sum)}${relu.value ? ` → ${num(Math.max(sum, 0))}` : ''}`;
    if (wide) M.text(txt, x0 + W + 14, y0 + 1.5 * ch, { base: 'middle', size: 17, weight: 650 }); else M.text(txt, x0 + W, y0 + 3 * ch + 21, { align: 'right', size: 16, weight: 650 });

    oS(`${n} × ${n}`); oP('9'); oD(`${(S * S * n * n).toLocaleString('en-US')} weights`);
  });
  lab.loop((dt) => { if (sweep < 0) sweep = 0; sweep += dt * 90 / +stride.value; if (sweep >= size() ** 2) { sweep = -1; pos = [16, 6]; lab.play(false); } }, { autoplay: false });
}
