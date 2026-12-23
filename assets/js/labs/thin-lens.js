// Ideal thin lens: 1/so + 1/si = 1/f, m = -si/so. Every ray is refracted by the paraxial
// rule  slope_out = slope_in - y/f, so the image position is where the drawn rays really meet.
const TYPES = { real: 'real, inverted', virtual: 'virtual, upright' };

export default function (lab) {
  const s = lab.canvas({ aspect: 0.5, minHeight: 300, maxHeight: 440, drag: true, label: 'Ray diagram of a thin lens with a movable object and its image' });
  const kind = lab.select({ label: 'Lens', options: [['1', 'Converging'], ['-1', 'Diverging']] });
  const focal = lab.slider({ label: 'Focal length', min: 4, max: 16, step: 0.5, value: 8, format: (v) => `${kind.value === '-1' ? '−' : ''}${v} cm` });
  const dist = lab.slider({ label: 'Object distance', min: 1, max: 30, step: 0.25, value: 20, format: (v) => `${v} cm` });
  const rays = lab.select({ label: 'Rays drawn', options: [['three', 'Three principal rays'], ['fan', 'Fan filling the lens']] });
  kind.input.addEventListener('change', () => { focal.value = focal.value; });
  const oI = lab.readout('Image distance'), oM = lab.readout('Magnification'), oT = lab.readout('Image');
  let height = 3;
  const HALF = 32, APERTURE = 7.2; // cm
  const view = () => { const k = s.w / (2 * HALF), ky = Math.min(s.h / 21, k * 2.2); return { k, ky, X: (x) => s.w / 2 + x * k, Y: (y) => s.h / 2 - y * ky }; };
  const move = (px, py) => {
    const v = view(), h = lab.clamp((s.h / 2 - py) / v.ky, -6, 6);
    dist.value = lab.clamp((s.w / 2 - px) / v.k, 1, 30);
    height = Math.abs(h) < 0.8 ? 0.8 * (Math.sign(h) || 1) : h;
  };
  s.pointer({ onDown(px, py) { if (Math.abs(px - view().X(-dist.value)) > 34) return false; move(px, py); return true; }, onMove: move });

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), { X, Y } = view();
    const f = focal.value * +kind.value, so = dist.value, h = height;
    const atF = Math.abs(so - f) < 1e-6, si = atF ? Infinity : (so * f) / (so - f), m = atF ? Infinity : -si / so;
    const seg = (x1, y1, x2, y2, color, width = 2, dash) => { ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash || []); ctx.beginPath(); ctx.moveTo(X(x1), Y(y1)); ctx.lineTo(X(x2), Y(y2)); ctx.stroke(); ctx.setLineDash([]); };
    // axis with a 5 cm scale
    seg(-HALF, 0, HALF, 0, c.ink3, 1.2);
    for (let x = -30; x <= 30; x += 5) { if (!x) continue; ctx.strokeStyle = c.ink3; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(X(x), Y(0) - 3); ctx.lineTo(X(x), Y(0) + 3); ctx.stroke(); if (x % 10 === 0) s.text(String(Math.abs(x)), X(x), s.h - 8, { color: c.ink2, align: 'center', size: 12 }); }
    s.text('cm', X(0), s.h - 8, { color: c.ink2, align: 'center', size: 12 });
    // lens
    const b = f > 0 ? 9 : -9, e = f > 0 ? 1 : 8, y1 = Y(APERTURE), y2 = Y(-APERTURE), x0 = X(0);
    ctx.beginPath(); ctx.moveTo(x0 - e, y1); ctx.quadraticCurveTo(x0 - e - b * 1.4, Y(0), x0 - e, y2); ctx.lineTo(x0 + e, y2); ctx.quadraticCurveTo(x0 + e + b * 1.4, Y(0), x0 + e, y1); ctx.closePath();
    ctx.fillStyle = c.c1; ctx.globalAlpha = 0.2; ctx.fill(); ctx.globalAlpha = 1; ctx.strokeStyle = c.c1; ctx.lineWidth = 1.6; ctx.stroke();
    // rays, given by the height at which each meets the lens plane
    let list = [[h, c.c1], [0, c.c2]];
    if (!atF && Math.abs(so - f) > 0.05) list.push([(-h * f) / (so - f), c.c3]);
    if (rays.value === 'fan') list = Array.from({ length: 9 }, (_, i) => [APERTURE * 0.94 * (i / 4 - 1), c.c1]);
    for (const [y, col] of list) {
      const out = (y - h) / so - y / f;
      if (Math.abs(y) > APERTURE) { // misses this lens: show the construction line only
        seg(-so, h, 0, y, col, 1.4, [2, 5]); seg(0, y, HALF, y + out * HALF, col, 1.4, [2, 5]);
      } else { seg(-so, h, 0, y, col); seg(0, y, HALF, y + out * HALF, col); }
      if (si < 0) seg(0, y, -HALF, y - out * HALF, col, 1.3, [6, 5]);
    }
    for (const x of [-Math.abs(f), Math.abs(f)]) { s.dot(X(x), Y(0), 4.5, c.ink2); s.text('F', X(x), Y(0) + 20, { color: c.ink2, align: 'center', size: 14, weight: 600 }); }
    // object and image
    s.arrow(X(-so), Y(0), X(-so), Y(h), c.accent, 4, 12);
    s.text('object', X(-so), Y(h) + (h > 0 ? -9 : 18), { color: c.ink, align: X(-so) < 30 ? 'left' : 'center', weight: 600 });
    if (Number.isFinite(si) && Math.abs(si) < HALF) {
      const hi = m * h;
      ctx.globalAlpha = si > 0 ? 1 : 0.65;
      s.arrow(X(si), Y(0), X(si), Y(hi), c.c4, 4, 12);
      ctx.globalAlpha = 1;
      s.text('image', X(si), lab.clamp(Y(hi) + (hi > 0 ? -9 : 18), 14, s.h - 26), { color: c.ink, align: 'center', weight: 600 });
    } else s.text(atF ? 'rays leave parallel' : `image ${Math.abs(si).toFixed(0)} cm ${si > 0 ? 'right' : 'left'}, off the diagram`, s.w - 8, 18, { color: c.ink2, align: 'right' });
    const neg = (v, u) => `${v < 0 ? '−' : ''}${Math.abs(v).toFixed(2)}${u}`;
    oI(atF ? 'infinite' : neg(si, ' cm')); oM(atF ? 'infinite' : neg(m, '')); oT(atF ? 'at infinity' : si > 0 ? TYPES.real : TYPES.virtual);
  });
}
