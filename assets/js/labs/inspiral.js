// Quasi-circular, non-spinning compact-binary inspiral, TaylorT4 to 3.5PN order.
//   x = (pi G M f / c^3)^(2/3),  dx/dt = (64 nu / 5M) x^5 F(x),  dphi_gw/dt = 2 x^(3/2) / M
// integrated back from x = 1/6 (the Schwarzschild ISCO), where the approximation is stopped.
// The strain is the leading-order plus polarization of a face-on source: h = (4 G M nu / c^2 D) x cos(phi_gw).
const MSUN = 4.925491e-6;              // G Msun / c^3 in seconds
const MPC = 1.029271e14;               // Mpc / c in seconds
const GAMMA = 0.5772156649, PI = Math.PI;

export function flux(x, nu, order) {
  if (!order) return 1;
  const s = Math.sqrt(x);
  return 1 - (743 / 336 + (11 / 4) * nu) * x + 4 * PI * x * s
    + (34103 / 18144 + (13661 / 2016) * nu + (59 / 18) * nu * nu) * x * x
    - PI * (4159 / 672 + (189 / 8) * nu) * x * x * s
    + (16447322263 / 139708800 - (1712 / 105) * GAMMA + (16 / 3) * PI * PI + (-56198689 / 217728 + (451 / 48) * PI * PI) * nu
      + (541 / 896) * nu * nu - (5605 / 2592) * nu ** 3 - (856 / 105) * Math.log(16 * x)) * x ** 3
    + PI * (-4415 / 4032 + (358675 / 6048) * nu + (91495 / 1512) * nu * nu) * x ** 3 * s;
}
/** Table of [t (s, 0 at the ISCO), gw phase, f (Hz), x] from f0 up to the ISCO. */
export function inspiral(m1, m2, f0 = 20, order = 7, n = 6000) {
  const M = (m1 + m2) * MSUN, nu = (m1 * m2) / (m1 + m2) ** 2;
  const xf = 1 / 6, x0 = Math.min((PI * M * f0) ** (2 / 3), xf * 0.98);
  const d = Math.log(xf / x0) / n;                       // uniform steps in ln x, Simpson's rule
  const T = (x) => (5 * M) / (64 * nu * x ** 4 * flux(x, nu, order)), P = (x) => (2 * x ** 1.5 * T(x)) / M;
  const out = [[0, 0, xf ** 1.5 / (PI * M), xf]];
  let t = 0, ph = 0;
  for (let i = 0; i < n; i++) {
    const a = xf * Math.exp(-i * d), m = a * Math.exp(-d / 2), b = a * Math.exp(-d);
    t -= (d / 6) * (T(a) + 4 * T(m) + T(b));
    ph -= (d / 6) * (P(a) + 4 * P(m) + P(b));
    out.push([t, ph, b ** 1.5 / (PI * M), b]);
  }
  return out.reverse();
}
export const chirpMass = (a, b) => (a * b) ** 0.6 / (a + b) ** 0.2;
export const strain = (m1, m2, D, x) => (4 * MSUN * ((m1 * m2) / (m1 + m2)) * x) / (D * MPC);

export default function (lab) {
  const s = lab.canvas({ aspect: 0.3, minHeight: 210, maxHeight: 280, label: 'Gravitational-wave strain against time up to the innermost stable orbit' });
  const g = lab.canvas({ aspect: 0.3, minHeight: 220, maxHeight: 280, label: 'Gravitational-wave frequency against time' });
  const logS = (label, lo, hi, v, f, unit) => {
    const c = lab.slider({ label, min: Math.log10(lo), max: Math.log10(hi), step: 0.002, value: Math.log10(v), format: (q) => `${f(10 ** q)} ${unit}`, onInput: solve });
    return { get v() { return 10 ** c.value; }, set v(x) { c.value = Math.log10(x); } };
  };
  const m1 = logS('Mass 1', 1, 150, 36, (v) => v.toPrecision(3), 'M☉');
  const m2 = logS('Mass 2', 1, 150, 31, (v) => v.toPrecision(3), 'M☉');
  const D = logS('Distance', 20, 5000, 430, (v) => v.toFixed(0), 'Mpc');
  const span = logS('Time shown', 0.05, 5, 0.3, (v) => v.toPrecision(2), 's');
  const preset = (name, a, b, d, w) => lab.button(name, () => { m1.v = a; m2.v = b; D.v = d; span.v = w; solve(); });
  preset('GW150914-like', 39, 32, 430, 0.3);
  preset('GW170817-like', 1.46, 1.27, 40, 0.3);
  lab.button('Play sound', play, { primary: true });
  lab.legend([['c1', '3.5PN'], ['c2', 'Leading order (Newtonian chirp)']]);
  const mc = lab.readout('Chirp mass'), dur = lab.readout('Time from 20 Hz'), cyc = lab.readout('Cycles from 20 Hz'), fi = lab.readout('f at ISCO'), hp = lab.readout('Peak strain'), vc = lab.readout('v/c at the end');
  let full, newt, wave, audio;

  const lookup = (tab, t) => {
    let a = 0, b = tab.length - 1;
    while (b - a > 1) { const m = (a + b) >> 1; if (tab[m][0] <= t) a = m; else b = m; }
    const f = (t - tab[a][0]) / (tab[b][0] - tab[a][0]);
    return tab[a].map((v, i) => v + f * (tab[b][i] - v));
  };
  function solve() {
    full = inspiral(m1.v, m2.v, 20); newt = inspiral(m1.v, m2.v, 5, 0);
    // Extend below 20 Hz only for drawing, so short signals still fill the window.
    const draw = inspiral(m1.v, m2.v, 4);
    const T0 = Math.max(-span.v, draw[0][0]);
    const [, ph0] = lookup(draw, T0), n = Math.min(24000, Math.max(1500, Math.ceil((-ph0 / (2 * PI)) * 24)));
    wave = { f: draw, pts: Array.from({ length: n + 1 }, (_, i) => { const t = T0 * (1 - i / n), [, p, , x] = lookup(draw, Math.min(t, 0)); return [t, strain(m1.v, m2.v, D.v, x) * Math.cos(p)]; }) };
  }
  function play() {
    audio ||= new (window.AudioContext || window.webkitAudioContext)();
    audio.resume?.();
    const rate = audio.sampleRate, T = Math.min(-full[0][0], 5), n = Math.ceil(T * rate);
    const buf = audio.createBuffer(1, n + 2000, rate), ch = buf.getChannelData(0);
    let j = 0;
    for (let i = 0; i < n; i++) {
      const t = i / rate - T;
      while (j < full.length - 2 && full[j + 1][0] < t) j++;
      const a = full[j], b = full[j + 1], f = (t - a[0]) / (b[0] - a[0]);
      ch[i] = 0.5 * Math.min(1, i / 2000) * ((a[3] + f * (b[3] - a[3])) * 6) * Math.cos(a[1] + f * (b[1] - a[1]));
    }
    for (let i = 0; i < 2000; i++) ch[n + i] = ch[n - 1] * (1 - i / 2000);
    const src = audio.createBufferSource(); src.buffer = buf; src.connect(audio.destination); src.start();
  }
  solve();

  lab.draw(() => {
    const c = lab.colors, W = span.v;
    const x = [-W, W * 0.03], hmax = strain(m1.v, m2.v, D.v, 1 / 6), e = Math.floor(Math.log10(hmax)), top = (1.15 * hmax) / 10 ** e;
    s.clear();
    const p = s.plot({ x, y: [-top, top], ylabel: `strain h (${lab.pow10(e)})`, xfmt: (v) => String(+v.toFixed(3)), yticks: 4 });
    p.line(wave.pts.map(([t, h]) => [t, h / 10 ** e]), { color: c.c1, width: wave.pts.length > 9000 ? 1 : 1.8 });
    p.vline(0, { label: 'ISCO' });
    g.clear();
    const fmax = full[full.length - 1][2];
    const q = g.plot({ x, y: [10, Math.max(1000, fmax * 1.3)], log: 'y', xlabel: 'time before the innermost stable orbit (s)', ylabel: 'frequency (Hz)', xfmt: (v) => String(+v.toFixed(3)), yfmt: (v) => String(v) });
    q.hline(20);
    g.text('20 Hz: LIGO starts to hear it', q.box.x + 6, q.Y(20) + 15, { size: 12, color: c.ink2 });
    q.line(newt.map((r) => [r[0], r[2]]), { color: c.c2, dash: [6, 5] });
    q.line(wave.f.map((r) => [r[0], r[2]]), { color: c.c1, width: 2.4 });
    q.vline(0);
    mc(`${chirpMass(m1.v, m2.v).toPrecision(3)} M☉`);
    const T = -full[0][0];
    const low = fmax <= 20.5;
    dur(low ? 'never reaches it' : T > 100 ? `${T.toFixed(0)} s` : `${T.toPrecision(2)} s`);
    cyc(low ? '0' : (-full[0][1] / (2 * PI)).toFixed(-full[0][1] > 60 ? 0 : 1));
    fi(`${fmax.toFixed(0)} Hz`);
    hp(`${(hmax / 10 ** e).toFixed(1)} × ${lab.pow10(e)}`);
    vc(Math.sqrt(1 / 6).toFixed(2));
  });
}
