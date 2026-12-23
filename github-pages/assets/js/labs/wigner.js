// Wigner functions of standard oscillator states after loss, in closed form.
// Convention [X, P] = i: vacuum W = exp(-X^2 - P^2) / pi. eta = fraction of photons kept.
const PI = Math.PI;
const laguerre = (n, x) => { let a = 1, b = 1 - x; if (!n) return a; for (let k = 1; k < n; k++) [a, b] = [b, ((2 * k + 1 - x) * b - k * a) / (k + 1)]; return b; };
const binom = (n, k) => { let r = 1; for (let i = 0; i < k; i++) r = (r * (n - i)) / (i + 1); return r; };
const STATES = {
  cat(size, eta) { // |a> + |-a>, separation 2 x0; loss damps the fringes by exp(-x0^2 (1 - eta))
    const x0 = 0.6 * size, y0 = x0 * Math.sqrt(eta), f = Math.exp(-x0 * x0 * (1 - eta)), norm = 2 * PI * (1 + Math.exp(-x0 * x0));
    return (x, p) => (Math.exp(-((x - y0) ** 2) - p * p) + Math.exp(-((x + y0) ** 2) - p * p) + 2 * f * Math.exp(-x * x - p * p) * Math.cos(2 * y0 * p)) / norm;
  },
  fock(size, eta) { // loss turns |n> into a binomial mixture of |m>, m <= n
    const n = Math.round(size) - 1, w = Array.from({ length: n + 1 }, (_, m) => binom(n, m) * eta ** m * (1 - eta) ** (n - m));
    return (x, p) => { const r = x * x + p * p; return w.reduce((s, q, m) => s + q * (m % 2 ? -1 : 1) * laguerre(m, 2 * r), 0) * Math.exp(-r) / PI; };
  },
  coherent(size, eta) { const x0 = 0.6 * size * Math.sqrt(eta); return (x, p) => Math.exp(-((x - x0) ** 2) - p * p) / PI; },
  squeezed(size, eta) {
    const r = 0.25 * (size - 1), a = eta * Math.exp(-2 * r) + 1 - eta, b = eta * Math.exp(2 * r) + 1 - eta;
    return (x, p) => Math.exp(-(x * x) / a - (p * p) / b) / (PI * Math.sqrt(a * b));
  },
};

export default function (lab) {
  const s = lab.canvas({ aspect: 0.72, minHeight: 330, maxHeight: 520, label: 'Wigner function as a colour map, with the position distribution beneath it' });
  const kind = lab.select({ label: 'State', value: 'cat', options: [['cat', 'Cat state |α⟩ + |−α⟩'], ['fock', 'Number state |n⟩'], ['coherent', 'Coherent state'], ['squeezed', 'Squeezed vacuum']] });
  const size = lab.slider({ label: 'Size', min: 1, max: 6, step: 1, value: 5, format: (v) => ({ cat: `x₀ = ±${(0.6 * v).toFixed(1)}`, fock: `n = ${v - 1}`, coherent: `x₀ = ${(0.6 * v).toFixed(1)}`, squeezed: `${(20 * Math.log10(Math.E) * 0.25 * (v - 1)).toFixed(1)} dB` }[kind.value]) });
  kind.input.addEventListener('change', () => { size.value = kind.value === 'fock' ? 2 : 5; });
  const loss = lab.slider({ label: 'Photons lost', min: 0, max: 1, step: 0.01, value: 0, format: (v) => `${(100 * v).toFixed(0)}%` });
  lab.legend([['c1', 'Positive'], ['c2', 'Negative']]);
  const neg = lab.readout('Negative volume'), mid = lab.readout('W at the origin');
  const off = document.createElement('canvas');
  const L = 5, n = 160;
  off.width = off.height = n;
  const rgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));

  lab.draw(() => {
    const c = lab.colors, W = STATES[kind.value](size.value, 1 - loss.value), ctx = s.clear();
    const strip = Math.max(70, s.h * 0.17), top = 8, side = Math.min(s.h - strip - 46 - top, s.w - 70), x0 = (s.w - side) / 2 + 12;
    const octx = off.getContext('2d'), img = octx.createImageData(n, n), bg = rgb(c.bg), pos = rgb(c.c1), ne = rgb(c.c2), h = (2 * L) / n;
    const marg = new Float64Array(n);
    let nv = 0;
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const v = W(-L + (i + 0.5) * h, L - (j + 0.5) * h), t = Math.min(1, Math.abs(v) * PI) ** 0.6, to = v < 0 ? ne : pos, o = 4 * (j * n + i);
      marg[i] += v * h; if (v < 0) nv -= v * h * h;
      for (let k = 0; k < 3; k++) img.data[o + k] = bg[k] + (to[k] - bg[k]) * t;
      img.data[o + 3] = 255;
    }
    octx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(off, x0, top, side, side);
    ctx.lineWidth = 1; ctx.strokeStyle = c.line2; ctx.strokeRect(x0, top, side, side);
    ctx.strokeStyle = c.ink3; ctx.globalAlpha = 0.35; ctx.beginPath(); ctx.moveTo(x0, top + side / 2); ctx.lineTo(x0 + side, top + side / 2); ctx.moveTo(x0 + side / 2, top); ctx.lineTo(x0 + side / 2, top + side); ctx.stroke(); ctx.globalAlpha = 1;
    const X = (x) => x0 + ((x + L) / (2 * L)) * side, base = s.h - 38;
    [-4, -2, 0, 2, 4].forEach((v) => { s.text(String(v).replace('-', '−'), x0 - 7, top + side / 2 - (v / L) * (side / 2), { align: 'right', base: 'middle', size: 12, color: c.ink2 }); s.text(String(v).replace('-', '−'), X(v), base + 16, { align: 'center', size: 12, color: c.ink2 }); });
    s.text('P', x0 - 36, top + side / 2, { base: 'middle', color: c.ink2 }); s.text('X', X(0), base + 33, { align: 'center', color: c.ink2 });
    const sc = (strip - 22) / Math.max(...marg);
    ctx.beginPath(); ctx.moveTo(X(-L), base); marg.forEach((v, i) => ctx.lineTo(X(-L + (i + 0.5) * h), base - v * sc)); ctx.lineTo(X(L), base); ctx.closePath();
    ctx.globalAlpha = 0.2; ctx.fillStyle = c.c3; ctx.fill(); ctx.globalAlpha = 1; ctx.strokeStyle = c.c3; ctx.lineWidth = 2; ctx.stroke();
    s.text('distribution of X', x0 + 4, base - strip + 16, { size: 12, color: c.ink2 });
    neg(nv < 5e-4 ? 'none' : nv.toFixed(3)); mid(`${(W(0, 0) * PI).toFixed(2).replace('-', '−')} / π`);
    size.value = size.value; // refresh the label, whose units depend on the state
  });
}
