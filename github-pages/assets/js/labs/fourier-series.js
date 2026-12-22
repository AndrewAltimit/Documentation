// Partial Fourier sums as rotating circles. The presets use their exact coefficients;
// a drawn wave is sampled at N points and analysed with a direct DFT.
const N = 512, MAX = 60, TAU = 2 * Math.PI;
const WAVES = {
  square: { f: (t) => (t % TAU < Math.PI ? 1 : -1), b: (n) => (n % 2 ? 4 / (Math.PI * n) : 0), jump: 2, peak: 1 },
  saw: { f: (t) => (t % TAU) / Math.PI - 1, b: (n) => -2 / (Math.PI * n), jump: 2, peak: 1 },
  triangle: { f: (t) => (2 / Math.PI) * Math.asin(Math.sin(t)), b: (n) => (n % 2 ? ((8 / (Math.PI * n) ** 2) * (n % 4 === 1 ? 1 : -1)) : 0) },
};

export default function (lab) {
  const [left, right] = lab.row(2);
  const e = lab.canvas({ parent: left, aspect: 0.78, minHeight: 250, maxHeight: 340, label: 'Rotating circles whose tip height is the partial sum' });
  const s = lab.canvas({ parent: right, aspect: 0.78, minHeight: 250, maxHeight: 340, drag: true, label: 'The wave and its partial Fourier sum over one period' });
  const g = lab.canvas({ height: 150, label: 'Amplitude of each harmonic' });
  const wave = lab.select({ label: 'Wave (or draw on the plot)', value: 'square', options: [['square', 'Square'], ['saw', 'Sawtooth'], ['triangle', 'Triangle'], ['drawn', 'Drawn by hand']], onChange: analyse });
  const k = lab.slider({ label: 'Harmonics', min: 1, max: MAX, step: 1, value: 7 });
  const fejer = lab.toggle({ label: 'Fejér averaging' });
  const over = lab.readout('Overshoot past the peak');
  const rms = lab.readout('RMS error');
  lab.legend([['c2', 'Wave'], ['c1', 'Partial sum'], ['c3', 'Harmonics not yet used']]);

  let samples = Array.from({ length: N }, (_, i) => { const t = (i / N) * TAU; return 0.55 * Math.sin(t) + 0.35 * Math.sin(2 * t + 1) + (t > 3.6 && t < 4.4 ? 0.5 : 0); });
  let a0, A, B, t = 0.9;
  function analyse() {
    a0 = 0; A = [0]; B = [0];
    const w = WAVES[wave.value];
    if (w) { for (let n = 1; n <= MAX; n++) { A.push(0); B.push(w.b(n)); } samples = samples.map((_, i) => w.f((i / N) * TAU)); return; }
    a0 = samples.reduce((x, y) => x + y, 0) / N;
    for (let n = 1; n <= MAX; n++) {
      let a = 0, b = 0;
      for (let i = 0; i < N; i++) { a += samples[i] * Math.cos((TAU * n * i) / N); b += samples[i] * Math.sin((TAU * n * i) / N); }
      A.push((2 * a) / N); B.push((2 * b) / N);
    }
  }
  analyse();
  // Fejér's mean damps harmonic n by (1 - n/(K+1)); the plain partial sum uses weight 1.
  const weight = (n) => (n > k.value ? 0 : fejer.value ? 1 - n / (k.value + 1) : 1);
  const sum = (x) => { let y = a0; for (let n = 1; n <= k.value; n++) y += weight(n) * (A[n] * Math.cos(n * x) + B[n] * Math.sin(n * x)); return y; };

  let p, prev;
  const put = (px, py) => {
    const i = lab.clamp(Math.round((p.invX(px) / TAU) * N), 0, N - 1), y = lab.clamp(p.invY(py), -1.3, 1.3);
    const [i0, y0] = prev || [i, y], n = Math.max(Math.abs(i - i0), 1);
    for (let j = 0; j <= n; j++) samples[Math.round(i0 + ((i - i0) * j) / n)] = y0 + ((y - y0) * j) / n;
    prev = [i, y];
    analyse();
  };
  s.pointer({ onDown(x, y) { wave.value = 'drawn'; prev = null; put(x, y); }, onMove: put });

  lab.draw(() => {
    const c = lab.colors;
    s.clear();
    p = s.plot({ x: [0, TAU], y: [-1.5, 1.5], xlabel: 'phase (radians)', ylabel: 'f', xticks: [0, Math.PI / 2, Math.PI, 1.5 * Math.PI, TAU], xfmt: (v) => ['0', 'π/2', 'π', '3π/2', '2π'][Math.round(v / (Math.PI / 2))] });
    p.line(samples.map((y, i) => [(i / N) * TAU, y]), { color: c.c2, width: 1.8 });
    const curve = Array.from({ length: 1501 }, (_, i) => { const x = (i / 1500) * TAU; return [x, sum(x)]; });
    p.line(curve, { color: c.c1, width: 2.2 });
    const now = sum(t);

    // Circles share the plot's vertical scale, so the tip lines up with the curve.
    const ctx = e.clear(), unit = p.Y(0) - p.Y(1);
    let x = e.w * 0.42, y = p.Y(a0);
    ctx.strokeStyle = c.grid; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(0, p.Y(0)); ctx.lineTo(e.w, p.Y(0)); ctx.stroke();
    for (let n = 1; n <= k.value; n++) {
      const r = weight(n) * Math.hypot(A[n], B[n]) * unit;
      if (r < 0.05) continue;
      const th = n * t + Math.atan2(A[n], B[n]), nx = x + r * Math.cos(th), ny = y - r * Math.sin(th);
      ctx.strokeStyle = c.line2; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.stroke();
      ctx.strokeStyle = c.ink2; ctx.lineWidth = 1.8; ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(nx, ny); ctx.stroke();
      x = nx; y = ny;
    }
    ctx.setLineDash([4, 4]); ctx.strokeStyle = c.c1; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(e.w, y); ctx.stroke(); ctx.setLineDash([]);
    e.dot(x, y, 5, c.c1);
    p.line([[0, now], [t, now]], { color: c.c1, width: 1.5, dash: [4, 4] });
    p.points([[t, now]], { color: c.c1, r: 5 });

    const amp = A.map((a, n) => Math.hypot(a, B[n]));
    const top = Math.max(...amp, 0.1), gc = g.clear();
    const q = g.plot({ x: [0, 40], y: [0, top * 1.05], xlabel: 'harmonic number n', ylabel: 'amplitude', yticks: 3, xticks: 8 });
    const bw = Math.max((q.X(1) - q.X(0)) * 0.6, 2);
    for (let n = 1; n < 40; n++) {
      const used = n <= k.value, h = used ? weight(n) * amp[n] : 0;
      gc.globalAlpha = 0.45; gc.fillStyle = c.c3; gc.fillRect(q.X(n) - bw / 2, q.Y(amp[n]), bw, q.Y(h) - q.Y(amp[n]));
      gc.globalAlpha = 1; gc.fillStyle = c.c1; gc.fillRect(q.X(n) - bw / 2, q.Y(h), bw, q.Y(0) - q.Y(h));
    }

    const w = WAVES[wave.value];
    if (w?.jump) { let m = -9; for (const [, v] of curve) m = Math.max(m, v); over(`${((100 * Math.max(m - w.peak, 0)) / w.jump).toFixed(1)}% of the jump`); } else over('no jump');
    let err = 0; for (let i = 0; i < N; i++) err += (samples[i] - sum((i / N) * TAU)) ** 2;
    rms(Math.sqrt(err / N).toFixed(3));
  });
  lab.loop((dt) => { t = (t + dt * 0.8) % TAU; });
}
