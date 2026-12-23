// A camera, its frustum and the image it produces. All geometry goes through the real chain:
// world -> view -> clip (Direct3D/Vulkan depth range 0..1) -> homogeneous clipping -> divide by w.
const EYE = 1.7;                       // camera height, metres; it looks along -z, level
const ASPECT = 4 / 3;
const DEPTH = 14;                      // far plane sits this far behind the subject
const FACES = [[0, 1, 3, 2], [5, 4, 6, 7], [4, 0, 2, 6], [1, 5, 7, 3], [2, 3, 7, 6], [4, 5, 1, 0]];
const CUBES = [{ at: [0, 0], s: 1.4, col: 'c1' }, { at: [-2.4, -4.5], s: 1.8, col: 'c2' }, { at: [2.6, -9], s: 2.4, col: 'c3' }]
  .map((c) => ({ ...c, v: Array.from({ length: 8 }, (_, i) => [c.at[0] + (i & 1 ? 0.5 : -0.5) * c.s, i & 2 ? c.s : 0, c.at[1] + (i & 4 ? -0.5 : 0.5) * c.s]) }));
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const mid = (vs) => vs[0].map((_, k) => vs.reduce((s, v) => s + v[k], 0) / vs.length);
const PLANES = [(p) => p[3] + p[0], (p) => p[3] - p[0], (p) => p[3] + p[1], (p) => p[3] - p[1], (p) => p[2], (p) => p[3] - p[2]];
/** Sutherland-Hodgman against the six clip-space planes, before the divide. */
function clip(poly, closed = true) {
  for (const f of PLANES) {
    const out = [];
    for (let i = 0; i < poly.length; i++) {
      const a = poly[i], b = poly[(i + 1) % poly.length], da = f(a), db = f(b);
      if (da >= 0) out.push(a);
      if (da * db < 0 && (closed || i + 1 < poly.length)) out.push(a.map((x, k) => x + ((b[k] - x) * da) / (da - db)));
    }
    poly = out;
  }
  return poly;
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const w3 = lab.canvas({ parent: left, aspect: 0.86, minHeight: 270, maxHeight: 400, drag: true, label: 'The camera, its view frustum and three cubes seen from outside' });
  const im = lab.canvas({ parent: right, aspect: 0.86, minHeight: 270, maxHeight: 400, label: 'The image the camera produces' });
  let yaw = -0.95, pitch = 0.42;
  const REF = { d: 6, fov: 45 };       // dolly-zoom reference framing
  const dolly = () => (360 / Math.PI) * Math.atan((REF.d * Math.tan((REF.fov * Math.PI) / 360)) / dist.value);
  const fov = lab.slider({ label: 'Vertical field of view', min: 15, max: 100, step: 1, value: 45, format: (v) => `${v.toFixed(0)}°`, onInput: () => { lock.value = false; } });
  const dist = lab.slider({ label: 'Camera to blue cube', min: 2, max: 14, step: 0.1, value: 6, format: (v) => `${v.toFixed(1)} m`, onInput: () => { if (lock.value) fov.value = dolly(); } });
  const near = lab.slider({ label: 'Near plane', min: 0.1, max: 5, step: 0.1, value: 1, format: (v) => `${v.toFixed(1)} m` });
  const space = lab.select({ label: 'Left view shows', options: [['world', 'World space'], ['ndc', 'After the divide (NDC)']] });
  const lock = lab.toggle({ label: 'Dolly zoom: hold the blue cube’s size', onChange: (on) => { if (on) fov.value = dolly(); } });
  const rView = lab.readout('Marked corner, view z');
  const rClip = lab.readout('Clip (x, y, z, w)');
  const rNdc = lab.readout('NDC (x, y, z)');
  let x0, y0;
  w3.pointer({ onDown(x, y) { x0 = x; y0 = y; }, onMove(x, y) { yaw -= (x - x0) * 0.01; pitch = lab.clamp(pitch + (y - y0) * 0.01, -0.1, 1.4); x0 = x; y0 = y; } });

  lab.draw(() => {
    const c = lab.colors, d = dist.value, n = near.value, f = d + DEPTH, fy = 1 / Math.tan((fov.value * Math.PI) / 360);
    const toClip = ([x, y, z]) => { const v = d - z; return [(fy / ASPECT) * x, fy * (y - EYE), (f * (v - n)) / (f - n), v]; };  // w = view distance
    const ndc = (p) => [p[0] / p[3], p[1] / p[3], p[2] / p[3]];
    const lines = [];
    for (let x = -8; x <= 8; x += 2) lines.push([[x, 0, 4], [x, 0, -14]]);
    for (let z = 4; z >= -14; z -= 2) lines.push([[-8, 0, z], [8, 0, z]]);
    const mark = CUBES[0].v[3];
    const shade = (k) => [0.42, 0.42, 0.26, 0.26, 0.62, 0.2][k];
    const face = (ctx, pts, col, a) => {
      ctx.beginPath(); pts.forEach((p, i) => (i ? ctx.lineTo(...p) : ctx.moveTo(...p))); ctx.closePath();
      ctx.fillStyle = lab.mix(c.bg, col, a); ctx.fill(); ctx.strokeStyle = col; ctx.lineWidth = 1.4; ctx.stroke();
    };
    const sorted = [...CUBES].reverse();

    // Right: the rendered image.
    let ctx = im.clear();
    const W = Math.min(im.w, (im.h - 26) * ASPECT), H = W / ASPECT, ox = (im.w - W) / 2;
    const px = (p) => { const q = ndc(p); return [ox + ((q[0] + 1) / 2) * W, 22 + ((1 - q[1]) / 2) * H]; };
    im.text('Rendered image', ox, 14, { weight: 600 });
    ctx.fillStyle = c.surface; ctx.fillRect(ox, 22, W, H);
    ctx.strokeStyle = c.line2; ctx.lineWidth = 1;
    lines.forEach((l) => { const q = clip(l.map(toClip), false); if (q.length > 1) { ctx.beginPath(); ctx.moveTo(...px(q[0])); ctx.lineTo(...px(q[1])); ctx.stroke(); } });
    const eye = [0, EYE, d];
    sorted.forEach((cube) => FACES.forEach((ix, k) => {
      const q = ix.map((i) => cube.v[i]);
      const out = sub(mid(q), mid(cube.v));
      if (dot(out, sub(eye, q[0])) <= 0) return;                      // back-face
      const poly = clip(q.map(toClip));
      if (poly.length > 2) face(ctx, poly.map(px), c[cube.col], shade(k));
    }));
    const mc = toClip(mark), mn = ndc(mc);
    if (PLANES.every((g) => g(mc) >= 0)) im.dot(...px(mc), 5, c.accent);
    ctx.strokeStyle = c.ink2; ctx.lineWidth = 1.5; ctx.strokeRect(ox, 22, W, H);

    // Left: outside view of the world, or of normalized device coordinates.
    ctx = w3.clear();
    const isN = space.value === 'ndc';
    w3.text(isN ? 'NDC: the frustum is now a box' : 'World (drag to orbit)', 2, 14, { weight: 600 });
    const S = isN ? 4 : 1;                                              // NDC box drawn 8 units wide, 8 deep
    const place = (p) => (isN ? [p[0] * S, p[1] * S, 4 - p[2] * 8] : p);
    const target = isN ? [0, 0, 0] : [0, 0.8, (d - DEPTH) / 2];
    const cp = Math.cos(pitch), dir = [Math.sin(yaw) * cp, Math.sin(pitch), Math.cos(yaw) * cp];
    const R = isN ? 19 : 14 + d + (1.8 * f) / fy, cam = target.map((t, k) => t + dir[k] * R);
    const rt = [Math.cos(yaw), 0, -Math.sin(yaw)], up = cross(dir, rt);
    const raw = (p) => { const r = sub(p, cam), z = Math.max(-dot(r, dir), 0.1); return [dot(r, rt) / z, -dot(r, up) / z]; };
    const corner = (x, y, z) => { if (isN) return place([x, y, z]); const v = z ? f : n; return [(x * v * ASPECT) / fy, EYE + (y * v) / fy, d - v]; };
    const Q = [[-1, -1], [1, -1], [1, 1], [-1, 1]];
    // Fit the camera, the cubes and the frustum into the canvas; a very wide far plane may run off the edge.
    const box = (ps) => { const q = ps.map(raw); return [0, 1].flatMap((k) => [Math.min(...q.map((p) => p[k])), Math.max(...q.map((p) => p[k]))]); };
    const core = isN ? [] : [eye, ...CUBES.flatMap((q) => q.v)];
    const all = box([...core, ...Q.flatMap(([x, y]) => [corner(x, y, 0), corner(x, y, 1)])]);
    const cb = isN ? all : box(core), wide = !isN && fov.value > 60 ? 0.6 : 1;
    const bb = all.map((v, k) => cb[k] + (v - cb[k]) * wide);
    const F = Math.min((w3.w - 60) / (bb[1] - bb[0]), (w3.h - 64) / (bb[3] - bb[2]));
    const see = (p) => { const q = raw(p); return [w3.w / 2 + F * (q[0] - (bb[0] + bb[1]) / 2), w3.h / 2 + 6 + F * (q[1] - (bb[2] + bb[3]) / 2)]; };
    const seg = (a, b, col, w = 1) => { ctx.strokeStyle = col; ctx.lineWidth = w; ctx.beginPath(); ctx.moveTo(...see(a)); ctx.lineTo(...see(b)); ctx.stroke(); };
    lines.forEach((l) => {
      if (!isN) return seg(...l, c.line);
      const q = clip(l.map(toClip), false);
      if (q.length > 1) seg(place(ndc(q[0])), place(ndc(q[1])), c.line);
    });
    const far = (p) => { const r = sub(p, cam); return dot(r, r); };
    CUBES.flatMap((cube) => FACES.map((ix, k) => {
      const q = ix.map((i) => cube.v[i]);
      const poly = isN ? clip(q.map(toClip)).map((p) => place(ndc(p))) : q;
      return { poly, col: c[cube.col], k };
    })).filter((o) => o.poly.length > 2).sort((a, b) => far(mid(b.poly)) - far(mid(a.poly))).forEach((o) => face(ctx, o.poly.map(see), o.col, shade(o.k)));
    Q.forEach(([x, y], i) => {
      const [u, v] = Q[(i + 1) % 4];
      seg(corner(x, y, 0), corner(u, v, 0), c.accent, 2.4); seg(corner(x, y, 1), corner(u, v, 1), c.ink3, 1.4); seg(corner(x, y, 0), corner(x, y, 1), c.ink3, 1.4);
      if (!isN) seg(eye, corner(x, y, 0), c.accent, 1);
    });
    if (!isN) { w3.dot(...see(eye), 6, c.accent); const e = see(eye); w3.text('camera', e[0], e[1] + 20, { color: c.ink2, align: 'center' }); }
    const lab3 = (t, p, dy) => { const e = see(p); w3.text(t, lab.clamp(e[0], 30, w3.w - 30), e[1] + dy, { color: c.ink2, align: 'center', size: 12 }); };
    lab3('near', corner(0, 1, 0), -6); lab3('far', corner(0, 1, 1), -6);
    if (!isN || PLANES.every((g) => g(mc) >= 0)) w3.dot(...see(isN ? place(mn) : mark), 5, c.accent);

    const t = (a) => `(${a.map((x) => x.toFixed(2)).join(', ')})`;
    rView(`${(-mc[3]).toFixed(2)} m`); rClip(t(mc)); rNdc(mc[2] < 0 ? 'clipped by near plane' : t(mn));
  });
}
