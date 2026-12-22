// Parallel transport of a tangent vector around a closed loop on the unit sphere.
// The loop is a chain of short great-circle arcs. Along an arc from n to m the
// Levi-Civita transport is exactly the rotation about n x m that carries n to m, so
// the vector is moved by composing those rotations (exact for a geodesic triangle,
// converging as the step shrinks for a circle of latitude).
// Check: the rotation on return equals the enclosed area times the curvature K = 1.
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const comb = (a, x, b, y) => a.map((v, i) => v * x + b[i] * y);
const unit = (a) => { const n = Math.hypot(...a); return a.map((v) => v / n); };
const polar = (th, ph) => [Math.sin(th) * Math.cos(ph), Math.sin(th) * Math.sin(ph), Math.cos(th)];
const slerp = (a, b, f) => { const w = Math.acos(Math.min(1, dot(a, b))); return w < 1e-9 ? a : comb(a, Math.sin((1 - f) * w) / Math.sin(w), b, Math.sin(f * w) / Math.sin(w)); };
function carry(v, n, m) { // rotate v by the rotation taking n to m
  const k = cross(n, m), s = Math.hypot(...k), c = dot(n, m);
  if (s < 1e-12) return v;
  const u = k.map((x) => x / s), kv = cross(u, v), d = dot(u, v) * (1 - c);
  return v.map((x, i) => x * c + kv[i] * s + u[i] * d);
}
const DEG = 180 / Math.PI;

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.95, minHeight: 300, maxHeight: 430, drag: true, label: 'A vector carried around a loop on a sphere without turning' });
  const g = lab.canvas({ parent: right, aspect: 0.95, minHeight: 260, maxHeight: 430, label: 'Rotation of the vector on return, against the area enclosed by the loop' });
  const loop = lab.select({ label: 'Loop', options: [['tri', 'Geodesic triangle'], ['lat', 'Circle of latitude']], value: 'tri', onChange: resize });
  const size = lab.slider({ label: 'Loop size', min: 5, max: 90, step: 1, value: 55, format: (v) => `${v.toFixed(0)}°`, onInput: resize });
  const pos = lab.slider({ label: 'Progress', min: 0, max: 1, step: 0.002, value: 0.62, format: (v) => `${(100 * v).toFixed(0)}%`, onInput: () => lab.play(false) });
  const areaOut = lab.readout('Enclosed area');
  const rotOut = lab.readout('Rotation on return');
  const angOut = lab.readout('Triangle angles');
  lab.legend([['c1', 'Transported vector'], ['c2', 'After the full loop'], ['accent', 'Direction of travel']]);

  let verts, path, vecs, area, turn, tried = [];
  let yaw = 0.35, tilt = 0.75; // camera

  const AXIS = unit([0.35, 0.3, 0.9]); // centre of the loops, off the pole so the shape is easy to see
  const e1 = unit(cross([0, 1, 0], AXIS)), e2 = cross(AXIS, e1);
  const around = (th, ph) => { const p = polar(th, ph); return [0, 1, 2].map((i) => e1[i] * p[0] + e2[i] * p[1] + AXIS[i] * p[2]); };

  function resize() { verts = [-Math.PI / 2, Math.PI / 6, (5 * Math.PI) / 6].map((ph) => around(size.value / DEG, ph)); tried.push([area, turn]); build(); }
  function corner(a, b, c) { const u = unit(comb(b, 1, a, -dot(a, b))), w = unit(comb(c, 1, a, -dot(a, c))); return Math.acos(lab.clamp(dot(u, w), -1, 1)); }
  function build() {
    const N = 360;
    let angles = null;
    if (loop.value === 'tri') {
      const [a, b, c] = verts;
      path = [];
      [[a, b], [b, c], [c, a]].forEach(([p, q]) => { for (let i = 0; i < N / 3; i++) path.push(slerp(p, q, i / (N / 3))); });
      path.push(a);
      angles = [corner(a, b, c), corner(b, c, a), corner(c, a, b)];
      area = angles.reduce((x, y) => x + y, 0) - Math.PI; // spherical excess
      if (dot(a, cross(b, c)) < 0) area = -area; // traversed clockwise
    } else {
      const th = size.value / DEG;
      path = Array.from({ length: N + 1 }, (_, i) => around(th, -Math.PI / 2 + (2 * Math.PI * i) / N));
      area = 2 * Math.PI * (1 - Math.cos(th));
    }
    const n0 = path[0];
    // Start by pointing at the centre of the loop.
    const mid = loop.value === 'tri' ? unit([0, 1, 2].map((i) => verts[0][i] + verts[1][i] + verts[2][i])) : AXIS;
    vecs = [unit(comb(mid, 1, n0, -dot(mid, n0)))];
    for (let i = 1; i < path.length; i++) vecs.push(carry(vecs[i - 1], path[i - 1], path[i]));
    const a = vecs[0], z = vecs[vecs.length - 1];
    turn = Math.atan2(dot(cross(a, z), n0), dot(a, z));
    turn += 2 * Math.PI * Math.round((area - turn) / (2 * Math.PI)); // whole turns are invisible
    if (tried.length > 60) tried.shift();
    tried = tried.filter((p) => p && Number.isFinite(p[0]));
    angOut(angles ? `sum ${(angles.reduce((x, y) => x + y, 0) * DEG).toFixed(0)}°` : 'none');
    areaOut(`${Math.abs(area).toFixed(3)} a²`);
    rotOut(`${(turn * DEG).toFixed(1)}° = ${turn.toFixed(3)} rad`);
  }

  // Orthographic camera: right, up and towards-viewer axes.
  function camera() {
    const f = [Math.cos(tilt) * Math.cos(yaw), Math.cos(tilt) * Math.sin(yaw), Math.sin(tilt)];
    const r = [-Math.sin(yaw), Math.cos(yaw), 0];
    const rad = Math.min(s.w, s.h) * 0.42;
    return { f, r, u: cross(f, r), rad, cx: s.w / 2, cy: s.h / 2 };
  }
  const put = (k, p) => [k.cx + k.rad * dot(p, k.r), k.cy - k.rad * dot(p, k.u), dot(p, k.f)];

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), k = camera();
    ctx.fillStyle = c.surface; ctx.strokeStyle = c.line2; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.arc(k.cx, k.cy, k.rad, 0, 7); ctx.fill(); ctx.stroke();
    const curve = (pts, color, width, back = 0.25) => {
      for (const front of [false, true]) {
        ctx.globalAlpha = front ? 1 : back; ctx.strokeStyle = color; ctx.lineWidth = width; ctx.beginPath();
        let pen = false;
        for (const p of pts) { const [x, y, z] = put(k, p); if ((z >= 0) !== front) { pen = false; continue; } if (pen) ctx.lineTo(x, y); else ctx.moveTo(x, y); pen = true; }
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    };
    for (let a = 0; a < 180; a += 30) curve(Array.from({ length: 73 }, (_, i) => polar((i * 5) / DEG, a / DEG)), c.line2, 1, 0.3);
    for (let a = 30; a < 180; a += 30) curve(Array.from({ length: 73 }, (_, i) => polar(a / DEG, (i * 5) / DEG)), c.line2, 1, 0.3);
    if (path.every((p) => dot(p, k.f) > 0)) {
      ctx.fillStyle = c.accent; ctx.globalAlpha = 0.13; ctx.beginPath();
      path.forEach((p, i) => { const [x, y] = put(k, p); if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); });
      ctx.fill(); ctx.globalAlpha = 1;
    }
    curve(path, c.accent, 2.4, 0.35);
    const arrow = (i, color, width, alpha = 1) => {
      const [x, y, z] = put(k, path[i]), [x2, y2] = put(k, comb(path[i], 1, vecs[i], 0.34));
      ctx.globalAlpha = z < -0.02 ? 0.25 * alpha : alpha;
      s.arrow(x, y, x2, y2, color, width, 9); ctx.globalAlpha = 1;
    };
    const now = Math.round(pos.value * (path.length - 1));
    const every = Math.round((path.length - 1) / 18);
    for (let i = 0; i < now; i += every) arrow(i, c.c1, 1.8, i ? 0.5 : 1);
    if (now) { // where the vector will point on return, and the angle turned through
      const [x, y] = put(k, path[0]), [x2, y2] = put(k, comb(path[0], 1, vecs[vecs.length - 1], 0.34));
      ctx.globalAlpha = 0.75; ctx.setLineDash([3, 4]); s.arrow(x, y, x2, y2, c.c2, 2.4, 9); ctx.setLineDash([]); ctx.globalAlpha = 1;
    }
    arrow(now, now === path.length - 1 ? c.c2 : c.c1, 3.4);
    if (loop.value === 'tri') verts.forEach((p, i) => { const [x, y, z] = put(k, p); ctx.globalAlpha = z < 0 ? 0.35 : 1; s.dot(x, y, 7, c.accent); s.text('PQR'[i], x + 11, y + 15, { weight: 650 }); ctx.globalAlpha = 1; });
    const [x, y] = put(k, path[now]); s.dot(x, y, 4.5, c.ink);

    g.clear();
    const yt = [-180, -90, 0, 90, 180, 270, 360];
    const lo = area < 0 ? -200 : 0;
    const p = g.plot({ x: [lo / DEG, 2 * Math.PI], y: [lo, 360], xlabel: 'enclosed area (a², a = radius)', ylabel: 'rotation on return (degrees)', yticks: yt.filter((q) => q >= lo), yfmt: (q) => `${q}°` });
    p.line((q) => q * DEG, { color: c.ink3, dash: [5, 4], width: 1.6 });
    p.points(tried.map(([q, r]) => [q, r * DEG]), { color: c.c2, r: 3, alpha: 0.4 });
    p.points([[area, turn * DEG]], { color: c.c2, r: 7 });
    g.text('rotation = K × area', p.X(2 * Math.PI) - 6, p.Y(150), { color: c.ink2, size: 12.5, align: 'right' });
  });

  let held = -1, last = [0, 0];
  s.pointer({
    onDown(x, y) {
      const k = camera();
      held = loop.value === 'tri' ? verts.findIndex((p) => { const [a, b, z] = put(k, p); return z > 0 && Math.hypot(a - x, b - y) < 24; }) : -1;
      last = [x, y];
      return true;
    },
    onMove(x, y) {
      const k = camera();
      if (held < 0) { yaw -= (x - last[0]) * 0.008; tilt = lab.clamp(tilt + (y - last[1]) * 0.008, -1.4, 1.4); last = [x, y]; return; }
      let a = (x - k.cx) / k.rad, b = (k.cy - y) / k.rad;
      const h = Math.hypot(a, b); if (h > 0.98) { a *= 0.98 / h; b *= 0.98 / h; }
      const z = Math.sqrt(1 - a * a - b * b);
      const q = [0, 1, 2].map((i) => k.r[i] * a + k.u[i] * b + k.f[i] * z);
      if (verts.some((v, i) => i !== held && (dot(v, q) > 0.995 || dot(v, q) < -0.98))) return;
      verts[held] = q; tried.push([area, turn]); build();
    },
    onUp() { held = -1; },
  });
  resize();
  lab.loop((dt) => { pos.value = pos.value >= 1 ? 0 : Math.min(1, pos.value + dt / 9); }, { autoplay: false });
}
