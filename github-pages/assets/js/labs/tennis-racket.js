// Free rotation of a uniform box. The body-frame angular momentum obeys Euler's equation
// L' = L x w with w_i = L_i / I_i, and the attitude quaternion obeys q' = q (0, w) / 2.
// Internal friction adds a slip a (L x w) to the angular velocity, which lowers the energy
// while keeping L fixed in space (dT/dt = a[(w.L)^2 - w^2 L^2] <= 0).
// Integrated with RK4; |L| = 1 and |q| = 1 are restored after each step.
const HALF = [1.15, 0.62, 0.13]; // half-sides along e1, e2, e3, so that I1 < I2 < I3
const raw = [HALF[1] ** 2 + HALF[2] ** 2, HALF[0] ** 2 + HALF[2] ** 2, HALF[0] ** 2 + HALF[1] ** 2];
const I = raw.map((x) => x / raw[1]); // intermediate moment = 1
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const twoT = (L) => L[0] ** 2 / I[0] + L[1] ** 2 / I[1] + L[2] ** 2 / I[2];
const unit = (v) => { const n = Math.hypot(...v); return v.map((x) => x / n); };

function deriv(y, a) {
  const L = y.slice(0, 3), [q0, q1, q2, q3] = y.slice(3), w0 = L.map((x, i) => x / I[i]), g = cross(L, w0);
  const [p, q, r] = w0.map((x, i) => x + a * g[i]);
  return [...cross(L, [p, q, r]), (-q1 * p - q2 * q - q3 * r) / 2, (q0 * p + q2 * r - q3 * q) / 2, (q0 * q + q3 * p - q1 * r) / 2, (q0 * r + q1 * q - q2 * p) / 2];
}
function step(y, h, a) {
  const add = (k, f) => y.map((x, i) => x + k[i] * f);
  const k1 = deriv(y, a), k2 = deriv(add(k1, h / 2), a), k3 = deriv(add(k2, h / 2), a), k4 = deriv(add(k3, h), a);
  const z = y.map((x, i) => x + (h / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
  return [...unit(z.slice(0, 3)), ...unit(z.slice(3))];
}
const rotate = ([w, x, y, z], v) => { const u = [x, y, z], t = cross(u, v).map((k) => 2 * k), c = cross(u, t); return v.map((k, i) => k + w * t[i] + c[i]); };
/** Quaternion turning unit vector a into unit vector b. */
const between = (a, b) => { const c = cross(a, b), w = 1 + dot(a, b); return w < 1e-6 ? [0, 1, 0, 0] : unit([w, ...c]); };

/** Closed curve of constant energy on the unit L-sphere, around the axis it encircles (sign g). */
function polhode(e, g, n = 120) {
  const around = e > 1 / I[1] ? 0 : 2, [j, k] = around ? [0, 1] : [1, 2], out = [];
  const A = Math.sqrt((e - 1 / I[around]) / (1 / I[j] - 1 / I[around])), B = Math.sqrt((e - 1 / I[around]) / (1 / I[k] - 1 / I[around]));
  for (let i = 0; i <= n; i++) { const L = [0, 0, 0], f = (2 * Math.PI * i) / n; L[j] = A * Math.cos(f); L[k] = B * Math.sin(f); L[around] = g * Math.sqrt(Math.max(0, 1 - L[j] ** 2 - L[k] ** 2)); out.push(L); }
  return out;
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.86, maxHeight: 360, label: 'Spinning box seen from the side, with its angular momentum held vertical' });
  const g = lab.canvas({ parent: right, aspect: 0.86, maxHeight: 360, label: 'Sphere of possible angular momentum directions in the body frame, with constant-energy curves' });
  const m = lab.canvas({ height: 150, label: 'Components of angular momentum along the three body axes against time' });
  const axis = lab.select({ label: 'Spin about', options: [['0', 'long axis'], ['1', 'intermediate axis'], ['2', 'thin axis']], value: '1', onChange: reset });
  const tilt = lab.slider({ label: 'Error in the throw', min: 0.1, max: 20, step: 0.1, value: 3, format: (v) => `${v.toFixed(1)}°`, onInput: reset });
  const fr = lab.toggle({ label: 'Internal friction', value: false });
  const T = lab.readout('Energy 2TI₂/L²'), F = lab.readout('Flips'), P = lab.readout('Time between flips');
  let y, hist, t, flips, sign, last, gap;
  const SPAN = 60;

  function advance(dt) {
    const n = Math.ceil(dt / 0.01);
    for (let i = 0; i < n; i++) y = step(y, dt / n, fr.value ? 0.06 : 0);
    t += dt; hist.push([t, y[0], y[1], y[2]]);
    while (hist[0][0] < t - SPAN) hist.shift();
    const k = +axis.value;
    if (y[k] * sign < -0.2) { flips++; sign = -sign; if (last) gap = t - last; last = t; }
  }
  function reset() {
    const k = +axis.value, a = (tilt.value * Math.PI) / 180, L = [0, 0, 0];
    L[k] = Math.cos(a); L[(k + 1) % 3] = Math.sin(a) * 0.6; L[(k + 2) % 3] = Math.sin(a) * 0.8;
    y = [...L, ...between(L, [0, 0, 1])]; hist = [[0, ...L]]; t = 0; flips = 0; sign = 1; last = 0; gap = 0;
    // a paused figure should already show the motion: run on, then keep the history
    if (!lab.playing) for (let i = 0; i < 1000; i++) advance(0.04);
  }

  // Orthographic cameras: rows are screen right, screen up, towards the viewer.
  const camera = (az, el) => { const [ca, sa, ce, se] = [Math.cos(az), Math.sin(az), Math.cos(el), Math.sin(el)]; return [[-sa, ca, 0], [-se * ca, -se * sa, ce], [ce * ca, ce * sa, se]]; };
  const see = (C, v) => C.map((r) => dot(r, v));
  const lab3 = camera(-1.2, 0.3), body = camera(1.08, 0.42);
  const FACES = [[0, 1], [0, -1], [1, 1], [1, -1], [2, 1], [2, -1]];

  function drawBox(c) {
    const ctx = s.clear(), R = Math.min(s.w, s.h) * 0.29, cx = s.w / 2, cy = s.h * 0.53, q = y.slice(3);
    const at = (v) => { const p = see(lab3, rotate(q, v)); return [cx + R * p[0], cy - R * p[1], p[2]]; };
    const e = [0, 1, 2].map((i) => see(lab3, rotate(q, [0, 1, 2].map((j) => +(i === j)))));
    const draw = (pts, fill) => { ctx.beginPath(); pts.forEach((p, i) => { const a = at(p); if (i) ctx.lineTo(a[0], a[1]); else ctx.moveTo(a[0], a[1]); }); ctx.closePath(); ctx.fillStyle = fill; ctx.fill(); ctx.strokeStyle = c.ink2; ctx.lineWidth = 1.3; ctx.stroke(); };
    s.arrow(cx, cy, cx, cy - R * 1.68, c.ink2, 2, 10);
    s.text('L (fixed)', cx + 10, cy - R * 1.6, { color: c.ink2 });
    // a convex box: faces turned towards the viewer never overlap each other
    FACES.filter(([i, d]) => d * e[i][2] > 0).forEach(([i, d]) => {
      const [j, k] = [(i + 1) % 3, (i + 2) % 3], corner = (a, b) => { const v = [0, 0, 0]; v[i] = d * HALF[i]; v[j] = a * HALF[j]; v[k] = b * HALF[k]; return v; };
      const col = i === 2 ? (d > 0 ? c.c1 : c.c2) : c.ink3;
      draw([corner(1, 1), corner(1, -1), corner(-1, -1), corner(-1, 1)], lab.mix(c.bg, col, i === 2 ? 0.45 + 0.4 * Math.abs(e[i][2]) : 0.35 + 0.3 * Math.abs(e[i][2])));
      if (i === 2) draw([[0.8, -0.42], [0.8, 0.42], [0.98, 0.42], [0.98, -0.42]].map(([a, b]) => [a, b, d * HALF[2]]), c.bg); // a mark at one end
    });
  }

  function drawSphere(c) {
    const ctx = g.clear(), R = Math.min(g.w, g.h) * 0.39, cx = g.w / 2, cy = g.h / 2 + 4;
    const at = (v) => { const p = see(body, v); return [cx + R * p[0], cy - R * p[1], p[2]]; };
    ctx.beginPath(); ctx.arc(cx, cy, R, 0, 7); ctx.fillStyle = c.surface; ctx.fill(); ctx.strokeStyle = c.line2; ctx.lineWidth = 1.3; ctx.stroke();
    const curve = (pts, col, width) => { for (const front of [false, true]) { ctx.beginPath(); let pen = false; pts.forEach((v) => { const a = at(v), on = a[2] >= 0 === front; if (on && pen) ctx.lineTo(a[0], a[1]); else if (on) ctx.moveTo(a[0], a[1]); pen = on; }); ctx.globalAlpha = front ? 1 : 0.22; ctx.strokeStyle = col; ctx.lineWidth = width; ctx.stroke(); } ctx.globalAlpha = 1; };
    const lo = 1 / I[2], mid = 1, hi = 1 / I[0];
    for (const f of [0.12, 0.45, 0.8]) for (const d of [1, -1]) { curve(polhode(mid + (hi - mid) * f, d), c.ink3, 1); curve(polhode(mid - (mid - lo) * f, d), c.ink3, 1); }
    for (const d of [1, -1]) curve(polhode(mid + 1e-9, d, 200), c.c3, 1.8);
    curve(hist.map((h) => h.slice(1)), c.accent, 3);
    ['long', 'intermediate', 'thin'].forEach((n, i) => { const v = [0, 0, 0]; v[i] = 1; const a = at(v); g.dot(a[0], a[1], 3.5, c.ink2, false); const o = [[-10, 16], [8, 18], [0, -10]][i]; g.text(n, a[0] + o[0], a[1] + o[1], { color: c.ink, size: 12.5, weight: 600, align: ['right', 'left', 'center'][i] }); });
    const p = at(y.slice(0, 3)); ctx.globalAlpha = p[2] < 0 ? 0.4 : 1; g.dot(p[0], p[1], 7, c.accent); ctx.globalAlpha = 1;
    g.text('L as the body sees it', 6, 14, { color: c.ink2 });
  }

  lab.legend([['c1', 'Along the long axis'], ['c2', 'Along the intermediate axis'], ['c3', 'Along the thin axis']]);
  reset();
  lab.draw(() => {
    const c = lab.colors;
    drawBox(c); drawSphere(c);
    m.clear();
    const a = Math.max(0, t - SPAN), p = m.plot({ x: [a, a + SPAN], y: [-1.1, 1.1], yticks: [-1, 0, 1], xlabel: 'time (1 = I₂/L)', ylabel: 'share of L' });
    ['c1', 'c2', 'c3'].forEach((k, i) => p.line(hist.map((h) => [h[0], h[i + 1]]), { color: c[k], width: 2 }));
    T(twoT(y).toFixed(3)); F(flips); P(gap ? gap.toFixed(1) : '-');
  });
  lab.loop((dt) => advance(dt * 2.2));
  lab.button('Throw again', reset);
}
