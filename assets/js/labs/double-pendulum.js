// Two double pendulums released a tiny angle apart, integrated with RK4.
// Equal masses and rod lengths, g = 9.81, l = 1.
const G = 9.81;
function deriv([a, b, p, q]) {
  const d = a - b, s = Math.sin(d), k = Math.cos(d), den = 2 - k * k;
  return [p, q,
    (-G * 2 * Math.sin(a) + G * Math.sin(b) * k - s * (q * q + p * p * k)) / den,
    (2 * s * p * p + 2 * G * Math.sin(a) * k - 2 * G * Math.sin(b) + s * k * q * q) / den];
}
function rk4(y, h) {
  const add = (u, v, f) => u.map((x, i) => x + v[i] * f);
  const k1 = deriv(y), k2 = deriv(add(y, k1, h / 2)), k3 = deriv(add(y, k2, h / 2)), k4 = deriv(add(y, k3, h));
  return y.map((x, i) => x + (h / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
}
const wrap = (x) => Math.atan2(Math.sin(x), Math.cos(x));

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.95, maxHeight: 400, drag: true, label: 'Two double pendulums' });
  const g = lab.canvas({ parent: right, aspect: 0.95, maxHeight: 400, label: 'Log-scale plot of the angular separation between the two pendulums against time' });
  let start = [2.1, 2.5];
  let A, B, trail, gap, t;
  const eps = lab.slider({ label: 'Initial difference', min: -8, max: -1, step: 1, value: -4, format: (v) => `${lab.pow10(v)} rad`, onInput: reset });
  lab.legend([['c1', 'Pendulum A'], ['c2', 'Pendulum B']]);
  const time = lab.readout('Time');
  const sep = lab.readout('Separation');

  function reset() {
    A = [start[0], start[1], 0, 0];
    B = [start[0] + 10 ** eps.value, start[1], 0, 0];
    trail = [[], []]; gap = []; t = 0;
  }
  const tips = ([a, b]) => {
    const L = Math.min(s.w, s.h) * 0.23, x = s.w / 2, y = s.h * 0.47;
    const x1 = x + L * Math.sin(a), y1 = y + L * Math.cos(a);
    return [x, y, x1, y1, x1 + L * Math.sin(b), y1 + L * Math.cos(b)];
  };
  let held = 0;
  let was = true;
  s.pointer({
    onDown(px, py) {
      const [, , x1, y1, x2, y2] = tips(A);
      held = Math.hypot(px - x2, py - y2) < 32 ? 2 : Math.hypot(px - x1, py - y1) < 32 ? 1 : 0;
      if (!held) return false;
      was = lab.playing; lab.play(false); start = [A[0], A[1]]; reset();
      return true;
    },
    onMove(px, py) {
      const [x, y, x1, y1] = tips(A);
      if (held === 1) start[0] = Math.atan2(px - x, py - y); else start[1] = Math.atan2(px - x1, py - y1);
      reset();
    },
    onUp() { held = 0; lab.play(was); },
  });
  reset();

  lab.draw(() => {
    const c = lab.colors;
    const ctx = s.clear();
    [[B, trail[1], c.c2], [A, trail[0], c.c1]].forEach(([y, tr, col]) => {
      tr.forEach((p, i) => { if (!i) return; ctx.globalAlpha = (i / tr.length) * 0.7; ctx.strokeStyle = col; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(...tr[i - 1]); ctx.lineTo(...p); ctx.stroke(); });
      ctx.globalAlpha = 1;
      const [x0, y0, x1, y1, x2, y2] = tips(y);
      ctx.strokeStyle = c.ink2; ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
      s.dot(x0, y0, 4, c.ink2, false); s.dot(x1, y1, 9, col); s.dot(x2, y2, 9, col);
    });
    g.clear();
    const T = Math.max(12, t);
    const p = g.plot({ x: [0, T], y: [1e-8, 10], log: 'y', xlabel: 'time (s)', ylabel: 'angular separation (rad)', yfmt: (v) => lab.pow10(Math.log10(v)) });
    p.line(gap, { color: c.accent });
    time(`${t.toFixed(1)} s`);
    sep(gap.length ? `${lab.fmt(gap[gap.length - 1][1], 2)} rad` : '');
  });
  lab.loop((dt) => {
    const n = Math.ceil(dt / 0.002);
    for (let i = 0; i < n; i++) { A = rk4(A, dt / n); B = rk4(B, dt / n); }
    t += dt;
    gap.push([t, Math.max(Math.hypot(wrap(A[0] - B[0]), wrap(A[1] - B[1])), 1e-9)]);
    if (gap.length > 4000) gap = gap.filter((_, i) => i % 2);
    [A, B].forEach((y, i) => { trail[i].push(tips(y).slice(4)); if (trail[i].length > 110) trail[i].shift(); });
  });
  lab.button('Restart', reset);
}
