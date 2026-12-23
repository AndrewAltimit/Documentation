// Foveated shading. Acuity model: minimum angle of resolution MAR(e) = 1' (1 + e / 2.3 deg).
// A coarse rate n x n is allowed where n display pixels still subtend no more than the MAR,
// evaluated at the worst-case eccentricity e - (gaze error). Field: 100 x 100 deg, treated as flat.
const FIELD = 100, E2 = 2.3;
const mar = (e) => 1 + Math.max(e, 0) / E2;                          // arcminutes
export const radius = (n, ppd, err) => Math.max(0, (n * 60 / ppd - 1) * E2) + err;

// Test scene in degrees; returns a value 0..1 with detail at many scales.
function scene(x, y) {
  const r = Math.hypot(x, y), a = Math.atan2(y, x);
  const star = Math.sin(a * 36) > 0 ? 1 : 0;
  const rings = Math.sin(r * 1.1) > 0.3 ? 1 : 0;
  return r > 46 ? 0.12 : r > 30 ? star * 0.85 : r > 28 ? 0.1 : rings * 0.7 + 0.1;
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 1, minHeight: 260, maxHeight: 400, drag: true, label: 'One eye’s field of view, shaded coarsely away from the gaze point' });
  const g = lab.canvas({ parent: right, aspect: 1, minHeight: 260, maxHeight: 400, label: 'Shading pixel size and visual acuity limit against angle from the gaze point' });
  let gaze = [12, -8];
  const ppd = lab.slider({ label: 'Display pixels per degree', min: 15, max: 60, step: 1, value: 25, format: (v) => v.toFixed(0) });
  const err = lab.slider({ label: 'Gaze uncertainty', min: 0, max: 25, step: 0.5, value: 3, format: (v) => `±${v}°` });
  lab.button('Eye-tracked', () => { err.value = 3; });
  lab.button('Fixed foveation', () => { err.value = 20; gaze = [0, 0]; });
  const cost = lab.readout('Fragments shaded');
  const areas = lab.readout('Area at 1×1 / 2×2 / 4×4');
  const set = (x, y) => { const k = FIELD / Math.min(s.w, s.h); gaze = [lab.clamp((x - s.w / 2) * k, -49, 49), lab.clamp((y - s.h / 2) * k, -49, 49)]; };
  s.pointer({ sideways: true, onDown: set, onMove: set });

  lab.draw(() => {
    const c = lab.colors, r2 = radius(2, ppd.value, err.value), r4 = radius(4, ppd.value, err.value);
    const ctx = s.clear();
    const N = 240, size = Math.min(s.w, s.h), q = size / N, ox = (s.w - size) / 2, oy = (s.h - size) / 2, deg = FIELD / N;
    const count = [0, 0, 0];
    for (let by = 0; by < N; by += 4) for (let bx = 0; bx < N; bx += 4) {
      const e = Math.hypot((bx + 2) * deg - 50 - gaze[0], (by + 2) * deg - 50 - gaze[1]);
      const k = e > r4 ? 2 : e > r2 ? 1 : 0, n = 1 << k;
      count[k]++;
      for (let j = 0; j < 4; j += n) for (let i = 0; i < 4; i += n) {
        ctx.fillStyle = lab.mix(c.bg, c.ink, scene((bx + i + n / 2) * deg - 50, (by + j + n / 2) * deg - 50) * 0.8 + 0.05);
        ctx.fillRect(ox + (bx + i) * q, oy + (by + j) * q, n * q + 0.4, n * q + 0.4);
      }
    }
    ctx.save(); ctx.beginPath(); ctx.rect(ox, oy, size, size); ctx.clip();
    const gx = ox + ((gaze[0] + 50) * size) / FIELD, gy = oy + ((gaze[1] + 50) * size) / FIELD;
    [[r2, c.c1], [r4, c.c2]].forEach(([r, col]) => { ctx.strokeStyle = c.bg; ctx.lineWidth = 6; ctx.beginPath(); ctx.arc(gx, gy, (r * size) / FIELD, 0, 7); ctx.stroke(); ctx.strokeStyle = col; ctx.lineWidth = 3; ctx.stroke(); });
    s.dot(gx, gy, 7, c.c8);
    ctx.restore();
    const tot = count[0] + count[1] + count[2], fr = count.map((x) => x / tot);
    cost(`${(100 * (fr[0] + fr[1] / 4 + fr[2] / 16)).toFixed(0)}% of full rate`);
    areas(fr.map((x) => `${(100 * x).toFixed(0)}%`).join(' / '));

    g.clear();
    const px = 60 / ppd.value;
    const p = g.plot({ x: [0, 60], y: [0, Math.max(20, px * 4.6)], xlabel: 'angle from gaze (degrees)', ylabel: 'arcminutes' });
    p.line((e) => mar(e - err.value), { color: c.c3, width: 2.5 });
    p.line([[0, px], [r2, px], [r2, 2 * px], [r4, 2 * px], [r4, 4 * px], [60, 4 * px]], { color: c.ink, width: 2.5 });
    p.vline(r2, { color: c.c1 }); p.vline(r4, { color: c.c2 });
  });
  lab.legend([['c3', 'Finest detail the eye resolves'], ['ink', 'Size of one shaded pixel'], ['c1', 'Start of 2×2'], ['c2', 'Start of 4×4']]);
}
