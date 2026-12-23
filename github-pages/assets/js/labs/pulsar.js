// Lighthouse model of a pulsar. A cone of emission of half-width rho is fixed to each
// magnetic pole; the magnetic axis is tilted by alpha from the spin axis and the observer
// sits at angle zeta from the spin axis. The angle delta between observer and pole obeys
//   cos(delta) = cos(alpha) cos(zeta) + sin(alpha) sin(zeta) cos(phase),
// and the polarization angle follows the rotating vector model (Radhakrishnan & Cooke 1969).
const D = Math.PI / 180, { sin, cos, acos, abs, min, max } = Math;
const cl = (x) => min(1, max(-1, x));
const sep = (al, ze, ph) => acos(cl(cos(al) * cos(ze) + sin(al) * sin(ze) * cos(ph)));
/** Brightness seen at rotation phase ph (0 when the first pole points closest to us). */
function flux(al, ze, rho, ph) {
  const d = sep(al, ze, ph), beam = (x) => (x < rho ? Math.exp(-4 * (x / rho) ** 2) : 0);
  return beam(d) + beam(Math.PI - d);
}
/** Full width of the pulse from the pole at colatitude al, in radians of rotation. */
function width(al, ze, rho) {
  const k = (cos(rho) - cos(al) * cos(ze)) / (sin(al) * sin(ze) || 1e-9);
  return k >= 1 ? 0 : k <= -1 ? 2 * Math.PI : 2 * acos(k);
}
const hull = (pts) => {
  const p = [...pts].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const half = (q) => { const h = []; for (const r of q) { while (h.length > 1 && (h.at(-1)[0] - h.at(-2)[0]) * (r[1] - h.at(-2)[1]) - (h.at(-1)[1] - h.at(-2)[1]) * (r[0] - h.at(-2)[0]) <= 0) h.pop(); h.push(r); } h.pop(); return h; };
  return [...half(p), ...half(p.reverse())];
};

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.95, maxHeight: 400, label: 'Spinning neutron star with tilted magnetic axis and two radio beams; Earth is to the right' });
  const g = lab.canvas({ parent: right, aspect: 0.95, maxHeight: 400, label: 'Received intensity and polarization angle over one rotation' });
  const alpha = lab.slider({ label: 'Magnetic tilt', min: 0, max: 90, step: 1, value: 50, format: (v) => `${v}°` });
  const zeta = lab.slider({ label: 'Observer angle', min: 0, max: 90, step: 1, value: 54, format: (v) => `${v}°` });
  const beam = lab.slider({ label: 'Beam half-width', min: 3, max: 30, step: 1, value: 12, format: (v) => `${v}°` });
  const pulses = lab.readout('Pulses per turn'), wid = lab.readout('Main pulse width'), sky = lab.readout('Directions that see pulses');
  let phase = 0.35; // radians past closest approach

  lab.draw(() => {
    const c = lab.colors, al = alpha.value * D, ze = zeta.value * D, rho = beam.value * D;
    const ctx = s.clear();
    const cx = s.w * 0.46, cy = s.h * 0.52, R = min(s.w, s.h) * 0.075, len = min(s.w, s.h) * 0.41;
    const proj = ([x, y]) => [cx + x, cy - y];
    // Basis with u along the magnetic axis. x points toward Earth's side, y is the spin axis, z faces the reader.
    const u = [sin(al) * cos(phase), cos(al), sin(al) * sin(phase)];
    const e1 = [cos(al) * cos(phase), -sin(al), cos(al) * sin(phase)], e2 = [-sin(phase), 0, cos(phase)];
    const dir = (th, az, r) => [0, 1, 2].map((i) => r * (cos(th) * u[i] + sin(th) * (cos(az) * e1[i] + sin(az) * e2[i])));
    const lit = (sg) => { const d = sep(al, ze, phase); return (sg > 0 ? d : Math.PI - d) < rho; };
    // Dipole field lines r = r0 sin^2(theta).
    ctx.strokeStyle = c.line2; ctx.lineWidth = 1.2;
    for (let k = 0; k < 6; k++) for (const r0 of [R * 2.6, R * 4]) {
      ctx.beginPath();
      for (let i = 0; i <= 40; i++) { const th = (i / 40) * Math.PI, r = r0 * sin(th) ** 2; const q = proj(dir(th, (k * Math.PI) / 3, r)); if (i) ctx.lineTo(...q); else ctx.moveTo(...q); }
      ctx.stroke();
    }
    const cone = (sg) => {
      const pts = [proj([0, 0, 0])];
      for (let i = 0; i < 48; i++) pts.push(proj(dir(sg > 0 ? rho : Math.PI - rho, (i / 48) * 2 * Math.PI, len)));
      ctx.beginPath(); hull(pts).forEach((q, i) => (i ? ctx.lineTo(...q) : ctx.moveTo(...q))); ctx.closePath();
      ctx.fillStyle = ctx.strokeStyle = c.c4; ctx.globalAlpha = lit(sg) ? 0.75 : 0.28; ctx.fill(); ctx.globalAlpha = 1; ctx.lineWidth = 1.2; ctx.stroke();
    };
    const star = () => { s.dot(cx, cy, R, c.c1, false); };
    const front = u[2] > 0 ? 1 : -1;
    cone(-front); star(); cone(front);
    ctx.setLineDash([5, 5]); ctx.strokeStyle = c.ink2; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(cx, cy + len * 1.08); ctx.lineTo(cx, cy - len * 1.08); ctx.stroke(); ctx.setLineDash([]);
    s.text('spin axis', cx - 6, cy - len * 1.08 + 4, { align: 'right', size: 12.5, color: c.ink2 });
    const q = proj([len * 1.1 * sin(ze), len * 1.1 * cos(ze)]);
    const q0 = proj([R * 1.3 * sin(ze), R * 1.3 * cos(ze)]);
    s.arrow(q0[0], q0[1], q[0], q[1], c.accent, 2);
    s.text('to Earth', min(q[0] + 4, s.w - 52), lab.clamp(q[1] - 7, 14, s.h - 6), { size: 13, weight: 600 });

    g.clear();
    const deg = (v) => `${v}°`;
    const top = g.plot({ x: [-90, 270], y: [0, 1.1], ylabel: 'received intensity', xticks: [-90, 0, 90, 180, 270], yticks: [0, 1], xfmt: deg, box: { x: 0, y: 0, w: g.w, h: g.h * 0.56 } });
    const curve = Array.from({ length: 721 }, (_, i) => { const a = -90 + i / 2; return [a, flux(al, ze, rho, a * D)]; });
    top.area(curve, { color: c.c4, alpha: 0.3 }); top.line(curve, { color: c.c4 });
    const now = ((((phase / D + 90) % 360) + 360) % 360) - 90;
    top.vline(now, { color: c.accent, dash: [] });
    const bot = g.plot({ x: [-90, 270], y: [-90, 90], xlabel: 'rotation phase', ylabel: 'polarization angle', xticks: [-90, 0, 90, 180, 270], yticks: [-90, 0, 90], xfmt: deg, yfmt: deg, box: { x: 0, y: g.h * 0.56, w: g.w, h: g.h * 0.44 } });
    const pa = curve.map(([a, f]) => { const psi = Math.atan(sin(al) * sin(a * D) / (sin(ze) * cos(al) - cos(ze) * sin(al) * cos(a * D))) / D; return [a, psi, f]; });
    bot.points(pa.filter((_, i) => i % 6 === 0).map(([a, b]) => [a, b]), { color: c.line2, r: 1.3, ring: false });
    bot.points(pa.filter((r) => r[2] > 0).map(([a, b]) => [a, b]), { color: c.c1, r: 2, ring: false });
    bot.vline(now, { color: c.accent, dash: [] });

    const w1 = width(al, ze, rho), w2 = width(Math.PI - al, ze, rho);
    const always = w1 >= 2 * Math.PI - 1e-9 || w2 >= 2 * Math.PI - 1e-9;
    pulses(always ? 'never switches off' : (w1 > 0) + (w2 > 0) || 'none: we miss the beam');
    const w = max(w1, w2);
    wid(w ? `${(w / D).toFixed(0)}° (${((100 * w) / (2 * Math.PI)).toFixed(1)}% of a turn)` : '0');
    // Fraction of the sphere swept by either beam.
    let hit = 0;
    for (let i = 0; i < 2000; i++) { const z = acos(1 - (2 * (i + 0.5)) / 2000); if (abs(z - al) < rho || abs(z - (Math.PI - al)) < rho) hit++; }
    sky(`${Math.round(hit / 20)}%`);
  });
  lab.loop((dt) => { phase = (phase + dt * 1.4) % (2 * Math.PI); });
}
