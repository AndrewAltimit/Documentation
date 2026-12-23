// Gray-mapped square QAM over an additive white Gaussian noise channel.
// Average symbol energy is 1, so noise variance per dimension is 1/(2 SNR), SNR = Es/N0.
// The simulated bits are counted symbol by symbol; the predicted error rate sums the
// exact transition probabilities; the "ideal coding" curve is the mutual information of
// the constellation with equiprobable points.
const SCHEMES = [[4, 'QPSK'], [16, '16-QAM'], [64, '64-QAM'], [256, '256-QAM'], [1024, '1024-QAM'], [4096, '4096-QAM']];
const TARGET = 1e-3;
const gray = (i) => i ^ (i >> 1);
const popcount = (x) => { let n = 0; for (; x; x &= x - 1) n++; return n; };
const levels = (M) => { const L = Math.sqrt(M), d = Math.sqrt(1.5 / (M - 1)); return Array.from({ length: L }, (_, i) => (2 * i - L + 1) * d); };

// Gaussian tail Q(x): Numerical Recipes erfc approximation, relative error below 1.2e-7
export function Q(x) {
  const z = Math.abs(x) / Math.SQRT2, t = 1 / (1 + z / 2);
  const p = [-1.26551223, 1.00002368, 0.37409196, 0.09678418, -0.18628806, 0.27886807, -1.13520398, 1.48851587, -0.82215223, 0.17087277];
  const e = t * Math.exp(-z * z + p.reduceRight((a, c) => a * t + c, 0));
  return x >= 0 ? e / 2 : 1 - e / 2;
}
/** Exact bit error rate of square M-QAM: both axes are independent sqrt(M)-level PAM. */
export function ber(M, snr) {
  const L = Math.sqrt(M), d = Math.sqrt(1.5 / (M - 1)), s = Math.sqrt(1 / (2 * snr));
  let sum = 0;
  for (let i = 0; i < L; i++) for (let j = 0; j < L; j++) {
    if (i === j) continue;
    const k = Math.abs(i - j), outer = j === 0 || j === L - 1;
    sum += popcount(gray(i) ^ gray(j)) * (Q(((2 * k - 1) * d) / s) - (outer ? 0 : Q(((2 * k + 1) * d) / s)));
  }
  return sum / (L * Math.log2(L));
}
/** Bits per symbol an ideal code could carry over this constellation (numerical integration). */
export function mutualInfo(M, snr) {
  const a = levels(M), L = a.length, s = Math.sqrt(1 / (2 * snr)), n = 40, w = 5;
  let h = 0;
  for (let i = 0; i < L / 2; i++) for (let q = 0; q <= n; q++) {
    const u = -w + (2 * w * q) / n;
    let sum = 0;
    for (let j = 0; j < L; j++) { const e = (a[i] - a[j]) / s + u; const x = (u * u - e * e) / 2; if (x > -40) sum += Math.exp(x); }
    h += (Math.exp((-u * u) / 2) / Math.sqrt(2 * Math.PI)) * Math.log2(sum) * ((2 * w) / n);
  }
  return 2 * (Math.log2(L) - h / (L / 2));
}
/** SNR in dB at which the uncoded error rate falls to the target. */
export function threshold(M, target = TARGET) {
  let lo = -5, hi = 60;
  for (let i = 0; i < 50; i++) { const m = (lo + hi) / 2; if (ber(M, 10 ** (m / 10)) > target) lo = m; else hi = m; }
  return hi;
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 1, maxHeight: 420, label: 'Constellation diagram with received noisy symbols; wrongly decoded symbols are marked with crosses' });
  const g = lab.canvas({ parent: right, aspect: 1, maxHeight: 420, label: 'Bits per symbol against signal-to-noise ratio, with the Shannon limit' });
  const need = SCHEMES.map(([M]) => threshold(M));
  const curves = {};
  const curve = (M) => (curves[M] ??= Array.from({ length: 46 }, (_, i) => [i, mutualInfo(M, 10 ** (i / 10))]));
  const best = (db) => { let k = 0; need.forEach((t, i) => { if (db >= t) k = i; }); return SCHEMES[k][0]; };
  const scheme = lab.select({ label: 'Modulation', options: SCHEMES, value: 64, onChange: () => { adapt.value = false; reset(); } });
  const snr = lab.slider({ label: 'Signal-to-noise ratio', min: 0, max: 45, step: 0.5, value: 19, format: (v) => `${v} dB`, onInput: () => { if (adapt.value) scheme.value = best(snr.value); reset(); } });
  const adapt = lab.toggle({ label: 'Adapt modulation to SNR', onChange: (on) => { if (on) scheme.value = best(snr.value); reset(); } });
  lab.legend([['c1', 'Received, decoded correctly'], ['c2', 'Decoded wrongly'], ['c3', 'This constellation with ideal coding']]);
  const rSeen = lab.readout('Bit errors seen'), rBer = lab.readout('Predicted rate'), rCap = lab.readout('Shannon limit');
  let R, rx, bits, errs;

  function send(n) {
    const M = +scheme.value, a = levels(M), L = a.length, d = a[1] - a[0], sd = Math.sqrt(1 / (2 * 10 ** (snr.value / 10)));
    const near = (v) => lab.clamp(Math.round((v - a[0]) / d), 0, L - 1);
    for (let q = 0; q < n; q++) {
      const i = Math.floor(R() * L), j = Math.floor(R() * L), r = sd * Math.sqrt(-2 * Math.log(1 - R())), t = 2 * Math.PI * R();
      const x = a[i] + r * Math.cos(t), y = a[j] + r * Math.sin(t);
      const e = popcount(gray(i) ^ gray(near(x))) + popcount(gray(j) ^ gray(near(y)));
      bits += Math.log2(M); errs += e;
      rx.push([x, y, e > 0]);
    }
    if (rx.length > 1800) rx.splice(0, rx.length - 1800);
  }
  function reset() { R = lab.rng(7); rx = []; bits = errs = 0; send(1800); }
  reset();

  lab.draw(() => {
    const c = lab.colors, M = +scheme.value, a = levels(M), L = a.length;
    const ctx = s.clear();
    const R0 = Math.min(s.w, s.h) / 2 - 22, cx = s.w / 2, cy = s.h / 2, k = R0 / 1.5;
    ctx.save();
    ctx.beginPath(); ctx.rect(cx - R0, cy - R0, 2 * R0, 2 * R0); ctx.clip();
    ctx.lineWidth = 1; ctx.strokeStyle = c.grid;
    if (M <= 1024) for (let i = 1; i < L; i++) {   // decision boundaries
      const p = ((a[i] + a[i - 1]) / 2) * k;
      ctx.beginPath(); ctx.moveTo(cx + p, cy - R0); ctx.lineTo(cx + p, cy + R0); ctx.moveTo(cx - R0, cy - p); ctx.lineTo(cx + R0, cy - p); ctx.stroke();
    }
    ctx.strokeStyle = c.line2; ctx.beginPath(); ctx.moveTo(cx - R0, cy); ctx.lineTo(cx + R0, cy); ctx.moveTo(cx, cy - R0); ctx.lineTo(cx, cy + R0); ctx.stroke();
    ctx.fillStyle = c.c1; ctx.globalAlpha = 0.55;
    rx.forEach(([x, y, bad]) => { if (!bad) ctx.fillRect(cx + x * k - 1.2, cy - y * k - 1.2, 2.4, 2.4); });
    ctx.globalAlpha = 1; ctx.strokeStyle = c.c2; ctx.lineWidth = 1.5; ctx.beginPath();
    rx.forEach(([x, y, bad]) => { if (!bad) return; const X = cx + x * k, Y = cy - y * k; ctx.moveTo(X - 2.5, Y - 2.5); ctx.lineTo(X + 2.5, Y + 2.5); ctx.moveTo(X - 2.5, Y + 2.5); ctx.lineTo(X + 2.5, Y - 2.5); });
    ctx.stroke();
    if (M <= 256) { ctx.fillStyle = c.ink; const r = M <= 64 ? 2.4 : 1.6; a.forEach((x) => a.forEach((y) => { ctx.beginPath(); ctx.arc(cx + x * k, cy - y * k, r, 0, 7); ctx.fill(); })); }
    ctx.restore();
    ctx.strokeStyle = c.line2; ctx.lineWidth = 1; ctx.strokeRect(cx - R0, cy - R0, 2 * R0, 2 * R0);
    s.text('in-phase amplitude', cx, cy + R0 + 16, { color: c.ink2, align: 'center', size: 12 });
    s.text('quadrature amplitude', cx - R0, cy - R0 - 7, { color: c.ink2, size: 12 });

    g.clear();
    const p = g.plot({ x: [0, 45], y: [0, 14], xlabel: 'signal-to-noise ratio (dB)', ylabel: 'bits per symbol', yticks: [0, 2, 4, 6, 8, 10, 12, 14] });
    const shannon = (db) => Math.log2(1 + 10 ** (db / 10));
    p.line(shannon, { color: c.ink, width: 2.5 });
    g.text('Shannon limit', p.X(17), p.Y(9.2), { color: c.ink, align: 'right', size: 12, weight: 600 });
    p.line(curve(M), { color: c.c3, width: 2.5 });
    SCHEMES.forEach(([m, name], i) => {
      const on = m === M, y = Math.log2(m);
      g.dot(p.X(need[i]), p.Y(y), on ? 6 : 4, on ? c.accent : c.ink3);
      if (need[i] < 36) g.text(name, p.X(need[i]) + 8, p.Y(y) + 13, { color: on ? c.ink : c.ink2, size: 12, weight: on ? 600 : 400 });
      else g.text(name, p.X(need[i]), p.Y(y) + 20, { color: on ? c.ink : c.ink2, size: 12, weight: on ? 600 : 400, align: 'center' });
    });
    p.vline(snr.value, { color: c.accent });
    rSeen(`${errs} in ${bits.toLocaleString('en')}`);
    const b = ber(M, 10 ** (snr.value / 10));
    rBer(b < 1e-12 ? 'below 1e-12' : lab.fmt(b, 2));
    rCap(`${shannon(snr.value).toFixed(2)} bits/symbol; sending ${Math.log2(M)}`);
  });
  lab.loop(() => { if (bits < 5e7) send(120); });
}
