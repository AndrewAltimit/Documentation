// Exact electric field lines, in the plane of motion, of a point charge moving at any speed (c = 1).
// A field line at time t is the set of points r(s) + (t - s) n(s) over emission times s: each point
// left the charge at time s along n and has moved at c since. Requiring the curve to be tangent to
// the Lienard-Wiechert field gives dn/ds = -gamma^2 n x ((n - b) x db/ds), integrated here (midpoint rule).
const PERIOD = 6; // light-units, so the wavelength at low speed is 6 units
const SPAN = 26; // how far back the history must reach to fill the view

const smooth = (u) => (u <= 0 ? 0 : u >= 1 ? 1 : u - Math.sin(2 * Math.PI * u) / (2 * Math.PI));
const dsmooth = (u) => (u <= 0 || u >= 1 ? 0 : 1 - Math.cos(2 * Math.PI * u));
// velocity [bx, by] and its derivative [ax, ay] at time t for peak speed b
const MOTIONS = {
  oscillate: (t, b) => { const w = (2 * Math.PI) / PERIOD; return [0, b * Math.cos(w * t), 0, -b * w * Math.sin(w * t)]; },
  circle: (t, b) => { const w = (2 * Math.PI) / PERIOD; return [-b * Math.sin(w * t), b * Math.cos(w * t), -b * w * Math.cos(w * t), -b * w * Math.sin(w * t)]; },
  jolt: (t, b) => { // start, coast, stop, wait; then the same in reverse
    const T = 14, u = ((t % (2 * T)) + 2 * T) % (2 * T), sign = u < T ? 1 : -1, s = u % T, r = 0.7;
    return [sign * b * (smooth(s / r) - smooth((s - 6) / r)), 0, (sign * b * (dsmooth(s / r) - dsmooth((s - 6) / r))) / r, 0];
  },
};

export default function (lab) {
  const s = lab.canvas({ aspect: 0.6, minHeight: 320, maxHeight: 520, drag: true, label: 'Electric field lines around a moving point charge' });
  const mode = lab.select({ label: 'Motion', options: [['jolt', 'Start, coast, stop'], ['oscillate', 'Oscillate'], ['circle', 'Circle'], ['drag', 'Follow my pointer']], value: 'jolt', onChange: reset });
  const speed = lab.slider({ label: 'Peak speed', min: 0.05, max: 0.9, step: 0.05, value: 0.5, format: (v) => `${v.toFixed(2)} c`, onInput: reset });
  const count = lab.slider({ label: 'Field lines', min: 8, max: 32, step: 4, value: 20, format: String, onInput: reset });
  const rings = lab.toggle({ label: 'Mark wavefronts', value: false });
  const oV = lab.readout('Speed now'), oG = lab.readout('γ'), oP = lab.readout('Radiating');

  let t, pos, vel, acc, ang, hist, target;
  const slope = (phi, [bx, by, ax, ay]) => {
    const nx = Math.cos(phi), ny = Math.sin(phi);
    return ((nx * ax + ny * ay) * (-bx * ny + by * nx) + (1 - nx * bx - ny * by) * (-ax * ny + ay * nx)) / (1 - bx * bx - by * by);
  };
  function chase(dt) { // critically damped pursuit with a speed limit
    const k = 1.1, vmax = speed.value;
    let vx = vel[0] + (k * (target[0] - pos[0]) - 2 * Math.sqrt(k) * vel[0]) * dt;
    let vy = vel[1] + (k * (target[1] - pos[1]) - 2 * Math.sqrt(k) * vel[1]) * dt;
    const m = Math.hypot(vx, vy);
    if (m > vmax) { vx *= vmax / m; vy *= vmax / m; }
    return [(vel[0] + vx) / 2, (vel[1] + vy) / 2, (vx - vel[0]) / dt, (vy - vel[1]) / dt, vx, vy];
  }
  function advance(span) {
    let left = span;
    while (left > 1e-9) {
      const now = [vel[0], vel[1], acc[0], acc[1]];
      let fastest = 0;
      for (const p of ang) fastest = Math.max(fastest, Math.abs(slope(p, now)));
      const dt = Math.min(left, 0.04, 0.045 / (fastest + 1e-9) + 0.004);
      const free = mode.value === 'drag';
      const mid = free ? chase(dt) : MOTIONS[mode.value](t + dt / 2, speed.value);
      ang = ang.map((p) => p + dt * slope(p + (dt / 2) * slope(p, now), mid));
      pos = [pos[0] + mid[0] * dt, pos[1] + mid[1] * dt];
      t += dt; left -= dt;
      const end = free ? [mid[4], mid[5], mid[2], mid[3]] : MOTIONS[mode.value](t, speed.value);
      vel = [end[0], end[1]]; acc = [end[2], end[3]];
      hist.push({ t, x: pos[0], y: pos[1], ang });
    }
    let cut = 0;
    while (hist[cut].t < t - SPAN) cut++;
    if (cut) hist.splice(0, cut);
  }
  function reset() {
    const n = count.value, b = speed.value, w = (2 * Math.PI) / PERIOD;
    const kind = mode.value;
    // Begin so that the path is centred, then run until the start-up transient has left the view.
    t = kind === 'jolt' ? 0 : -5 * PERIOD;
    pos = kind === 'circle' ? [b / w, 0] : kind === 'jolt' ? [-3 * b, 0] : [0, 0];
    target = [0, 0];
    const v0 = kind === 'drag' ? [0, 0, 0, 0] : MOTIONS[kind](t, b);
    vel = [v0[0], v0[1]]; acc = [v0[2], v0[3]];
    // Equal angles in the rest frame, aberrated into the lab frame.
    const dir = Math.atan2(vel[1], vel[0]), v = Math.hypot(vel[0], vel[1]);
    ang = Array.from({ length: n }, (_, i) => { const a = (2 * Math.PI * (i + 0.5)) / n; return dir + Math.atan2(Math.sin(a) * Math.sqrt(1 - v * v), Math.cos(a) + v); });
    hist = [];
    for (let u = -SPAN; u < 0; u += 0.25) hist.push({ t: t + u, x: pos[0] + vel[0] * u, y: pos[1] + vel[1] * u, ang });
    hist.push({ t, x: pos[0], y: pos[1], ang });
    advance(kind === 'jolt' ? 11.4 : 5 * PERIOD);
  }
  const unit = () => s.w / Math.max(14, Math.min(22, s.w / 34));
  const aim = (px, py) => { const k = unit(); target = [(px - s.w / 2) / k, (s.h / 2 - py) / k]; };
  s.pointer({ onDown(px, py) { mode.value = 'drag'; aim(px, py); lab.play(true); }, onMove: aim });
  reset();

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), k = unit();
    const X = (x) => s.w / 2 + x * k, Y = (y) => s.h / 2 - y * k;
    if (rings.value) {
      ctx.strokeStyle = c.c3; ctx.lineWidth = 1.2; ctx.setLineDash([4, 5]);
      for (let e = Math.floor(t), j = hist.length - 1; e > t - SPAN; e--) {
        while (j > 0 && hist[j].t > e) j--;
        ctx.beginPath(); ctx.arc(X(hist[j].x), Y(hist[j].y), (t - hist[j].t) * k, 0, 7); ctx.stroke();
      }
      ctx.setLineDash([]);
    }
    ctx.strokeStyle = c.c1; ctx.lineWidth = 1.7;
    for (let i = 0; i < ang.length; i++) {
      ctx.beginPath();
      let lx = X(pos[0]), ly = Y(pos[1]);
      ctx.moveTo(lx, ly);
      for (let j = hist.length - 1; j >= 0; j--) {
        const h = hist[j], R = t - h.t, x = X(h.x + R * Math.cos(h.ang[i])), y = Y(h.y + R * Math.sin(h.ang[i]));
        if (Math.abs(x - lx) + Math.abs(y - ly) < 1.5) continue;
        ctx.lineTo(x, y); lx = x; ly = y;
      }
      ctx.stroke();
    }
    const v = Math.hypot(...vel), a2 = acc[0] ** 2 + acc[1] ** 2;
    if (v > 0.02) s.arrow(X(pos[0]), Y(pos[1]), X(pos[0] + vel[0] * 2.6), Y(pos[1] + vel[1] * 2.6), c.accent, 3, 10);
    s.dot(X(pos[0]), Y(pos[1]), 8, c.accent);
    s.text('+', X(pos[0]), Y(pos[1]) + 0.5, { color: c.bg, align: 'center', base: 'middle', size: 14, weight: 700 });
    oV(`${v.toFixed(2)} c`); oG((1 / Math.sqrt(1 - v * v)).toFixed(2));
    oP(a2 > 1e-4 ? 'yes, accelerating' : 'no, steady velocity');
  });
  lab.loop((dt) => advance(dt * 2.6));
  lab.button('Restart', reset);
}
