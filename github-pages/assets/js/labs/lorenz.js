// Lorenz (1963) system, sigma = 10, beta = 8/3, variable rho. Classical RK4, step 0.005.
// A cloud of 400 states released from a tiny ball shows how a forecast ensemble spreads.
const S = 10, B = 8 / 3, H = 0.005, N = 400;
const deriv = (x, y, z, r) => [S * (y - x), x * (r - z) - y, x * y - B * z];
function rk4([x, y, z], r, h) {
  const a = deriv(x, y, z, r);
  const b = deriv(x + (h / 2) * a[0], y + (h / 2) * a[1], z + (h / 2) * a[2], r);
  const c = deriv(x + (h / 2) * b[0], y + (h / 2) * b[1], z + (h / 2) * b[2], r);
  const d = deriv(x + h * c[0], y + h * c[1], z + h * c[2], r);
  return [x + (h / 6) * (a[0] + 2 * b[0] + 2 * c[0] + d[0]), y + (h / 6) * (a[1] + 2 * b[1] + 2 * c[1] + d[1]), z + (h / 6) * (a[2] + 2 * b[2] + 2 * c[2] + d[2])];
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.95, maxHeight: 420, drag: true, label: 'The Lorenz attractor in three dimensions with an ensemble of nearby states' });
  const g = lab.canvas({ parent: right, aspect: 0.95, maxHeight: 420, label: 'Plot of x against time for two ensemble members, or the map between successive maxima of z' });
  let cloud, track, hist, maxima, t, acc = 0, yaw = 0.75, tilt = 0.12, grab = null;

  const rho = lab.slider({ label: 'Heating ρ', min: 0.5, max: 60, step: 0.5, value: 28, onInput: () => reset() });
  const eps = lab.slider({ label: 'Initial spread', min: -5, max: 0, step: 1, value: -3, format: (v) => lab.pow10(v), onInput: () => reset() });
  const show = lab.select({ label: 'Right-hand plot', options: [['time', 'x(t) for two members'], ['map', 'Successive maxima of z']], value: 'time' });
  lab.legend([['c1', 'Member A'], ['c2', 'Member B and the rest of the ensemble']]);
  const clock = lab.readout('Time since release');
  const spread = lab.readout('Ensemble spread (rms)');
  const regime = lab.readout('Regime');

  function reset() {
    const rnd = lab.rng(7), r = rho.value;
    let p = [1, 1.5, r * 0.6 + 1];
    track = []; maxima = []; hist = []; t = 0;
    let z1 = p[2], z2 = p[2];
    // Settle on the attractor and collect maxima of z for the return map.
    for (let i = 0; i < 60000; i++) {
      p = rk4(p, r, H);
      if (i > 6000 && z1 > z2 && z1 > p[2]) maxima.push(z1);
      z2 = z1; z1 = p[2];
      if (i >= 53000) track.push(p);
    }
    const e = 10 ** eps.value;
    cloud = Array.from({ length: N }, (_, i) => p.map((v) => v + (i ? e * (rnd() + rnd() + rnd() - 1.5) : 0)));
    for (let i = 0; i < 1000; i++) advance();
  }
  function advance() {
    const r = rho.value;
    cloud = cloud.map((p) => rk4(p, r, H));
    t += H;
    track.push(cloud[0]); if (track.length > 7000) track.shift();
    hist.push([t, cloud[0][0], cloud[1][0]]); if (hist.length > 5000) hist.shift();
  }
  function rms() {
    const m = [0, 1, 2].map((k) => cloud.reduce((a, p) => a + p[k], 0) / N);
    return Math.sqrt(cloud.reduce((a, p) => a + (p[0] - m[0]) ** 2 + (p[1] - m[1]) ** 2 + (p[2] - m[2]) ** 2, 0) / N);
  }
  s.pointer({ sideways: true,
    onDown(x, y) { grab = [x, y, yaw, tilt]; },
    onMove(x, y) { yaw = grab[2] + (x - grab[0]) * 0.01; tilt = lab.clamp(grab[3] + (y - grab[1]) * 0.008, -1.5, 1.5); },
  });
  reset();

  lab.draw(() => {
    const c = lab.colors, r = rho.value, ctx = s.clear();
    const mid = Math.max(r - 1, 4), k = Math.min(s.w, s.h) / (30 + 1.15 * Math.max(r, 12));
    const cy = Math.cos(yaw), sy = Math.sin(yaw), ct = Math.cos(tilt), st = Math.sin(tilt);
    const proj = ([x, y, z]) => { const u = x * cy + y * sy, v = -x * sy + y * cy; return [s.w / 2 + k * u, s.h / 2 - k * ((z - mid) * ct + v * st)]; };
    ctx.strokeStyle = c.ink3; ctx.lineWidth = 0.9; ctx.globalAlpha = 0.55;
    ctx.beginPath(); track.forEach((p, i) => { const q = proj(p); if (i) ctx.lineTo(...q); else ctx.moveTo(...q); }); ctx.stroke();
    ctx.globalAlpha = 1; ctx.strokeStyle = c.c1; ctx.lineWidth = 1.8;
    ctx.beginPath(); track.slice(-260).forEach((p, i) => { const q = proj(p); if (i) ctx.lineTo(...q); else ctx.moveTo(...q); }); ctx.stroke();
    ctx.fillStyle = c.c2; ctx.globalAlpha = 0.75;
    cloud.forEach((p) => { const [x, y] = proj(p); ctx.fillRect(x - 1.3, y - 1.3, 2.6, 2.6); });
    ctx.globalAlpha = 1;
    s.dot(...proj(cloud[1]), 5, c.c2); s.dot(...proj(cloud[0]), 5, c.c1);
    if (r > 1) {
      const q = Math.sqrt(B * (r - 1));
      [[q, q, r - 1], [-q, -q, r - 1]].forEach((p) => { const [x, y] = proj(p); ctx.strokeStyle = c.ink; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(x - 4, y); ctx.lineTo(x + 4, y); ctx.moveTo(x, y - 4); ctx.lineTo(x, y + 4); ctx.stroke(); });
    }
    s.text('drag to rotate; crosses mark the fixed points', 8, s.h - 8, { color: c.ink2, size: 12 });

    g.clear();
    if (show.value === 'time') {
      const T = Math.max(t, 25), y = Math.max(12, 0.75 * r + 1);
      const p = g.plot({ x: [T - 25, T], y: [-y, y], xlabel: 'time since release', ylabel: 'x' });
      p.line(hist.map(([a, , b]) => [a, b]), { color: c.c2 });
      p.line(hist.map(([a, b]) => [a, b]), { color: c.c1 });
    } else {
      const lo = maxima.length ? Math.min(...maxima) : r - 1, hi = maxima.length ? Math.max(...maxima) : r, pad = Math.max((hi - lo) * 0.08, 0.5);
      const p = g.plot({ x: [lo - pad, hi + pad], y: [lo - pad, hi + pad], xlabel: 'maximum of z', ylabel: 'next maximum of z' });
      p.line([[lo - pad, lo - pad], [hi + pad, hi + pad]], { color: c.ink3, width: 1.5 });
      p.points(maxima.slice(1).map((m, i) => [maxima[i], m]), { color: c.c3, r: 2 });
    }
    clock(t.toFixed(1)); spread(lab.fmt(rms(), 2));
    regime(r <= 1 ? 'no convection: decays to the origin' : r < 13.93 ? 'steady convection' : r < 24.06 ? 'transient chaos, then steady' : r < 24.74 ? 'chaos and steady states coexist' : 'chaotic');
  });
  lab.loop((dt) => { acc += dt * 1.1; while (acc > H) { advance(); acc -= H; } });
  lab.button('Release again', () => reset());
}
