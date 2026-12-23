// Test-particle orbits around a Schwarzschild black hole, G = c = M = 1.
//   (dr/dtau)^2 = E^2 - V(r),  V = (1 - 2/r)(1 + L^2/r^2),  dphi/dtau = L/r^2
// The orbit shape solves u'' = 1/L^2 - u + 3u^2 with u = 1/r (RK4 in phi). Dropping the 3u^2 term gives
// the Newtonian conic. The particle is released with dr/dtau = 0 at r0, so E^2 = V(r0).
const RMAX = 46;
export const V = (r, L) => (1 - 2 / r) * (1 + (L * L) / (r * r));

/** Trace from a turning point. Returns the path, how it ended, and the angle back to the same kind of apsis. */
export function trace(r0, L, gr = 1, turns = 9) {
  const h = 0.004, f = (u) => 1 / (L * L) - u + 3 * gr * u * u;
  let u = 1 / r0, w = 0, phi = 0, tau = 0, zeros = 0, apsis = null, end = 'bound';
  const pts = [[r0, 0, 0]];
  const n = Math.ceil((turns * 2 * Math.PI) / h);
  for (let i = 1; i <= n; i++) {
    const k1 = w, l1 = f(u), k2 = w + (h * l1) / 2, l2 = f(u + (h * k1) / 2), k3 = w + (h * l2) / 2, l3 = f(u + (h * k2) / 2), k4 = w + h * l3, l4 = f(u + h * k3);
    const u1 = u + (h * (k1 + 2 * k2 + 2 * k3 + k4)) / 6, w1 = w + (h * (l1 + 2 * l2 + 2 * l3 + l4)) / 6;
    if (i > 1 && w * w1 < 0 && ++zeros === 2 && !apsis) apsis = phi + (h * w) / (w - w1);
    phi += h;
    tau += h / (L * Math.max((u * u + u1 * u1) / 2, 1e-8)); // dtau = dphi / (L u^2)
    u = u1; w = w1;
    if (u >= 0.5) { pts.push([2, phi, tau]); end = 'plunge'; break; }
    if (u <= 1 / 90) { end = 'escape'; break; }
    if (i % 5 === 0) pts.push([1 / u, phi, tau]);
  }
  return { pts, end, apsis };
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const g = lab.canvas({ parent: left, aspect: 0.95, maxHeight: 410, drag: true, label: 'Effective potential against radius, with the energy of the orbit' });
  const s = lab.canvas({ parent: right, aspect: 0.95, maxHeight: 410, label: 'Orbit in the equatorial plane around the black hole' });
  const L = lab.slider({ label: 'Angular mom. L/M', min: 3, max: 6, step: 0.005, value: 4.3, format: (v) => v.toFixed(3), onInput: reset });
  const R = lab.slider({ label: 'Release radius r₀/M', min: 3, max: 40, step: 0.05, value: 30, format: (v) => v.toFixed(2), onInput: reset });
  const set = (l, r) => () => { L.value = l; R.value = r; reset(); };
  lab.button('Precess', set(4.3, 30));
  lab.button('Zoom-whirl', set(3.8, 33.7));
  lab.button('Plunge', set(3.4, 12));
  lab.button('Fly-by', set(5, 5.6));
  const newton = lab.toggle({ label: 'Newtonian orbit', value: true });
  lab.legend([['c1', 'Relativistic'], ['c2', 'Newtonian, same L and r₀']]);
  const kind = lab.readout('Orbit'), eOut = lab.readout('Energy E'), prec = lab.readout('Advance per orbit'), weak = lab.readout('Weak-field 6πM²/L²');
  let orb, cls, ell, t = 0;

  function reset() {
    const l = L.value, r = R.value, dV = V(r + 1e-3, l) - V(r - 1e-3, l);
    orb = trace(r, l);
    if (orb.end === 'escape') { // r0 is the periapsis: prepend the mirror-image approach
      const T = orb.pts[orb.pts.length - 1][2];
      orb.pts = [...orb.pts.slice(1).reverse().map(([a, b, c]) => [a, -b, T - c]), ...orb.pts.map(([a, b, c]) => [a, b, T + c])];
    }
    // Circular if the release point sits at an extremum of V.
    const disc = l * l - 12, circ = disc >= 0 ? [(l * l + l * Math.sqrt(disc)) / 2, (l * l - l * Math.sqrt(disc)) / 2] : [];
    cls = orb.end === 'plunge' ? 'plunges' : orb.end === 'escape' ? 'fly-by' : Math.abs(r - circ[0]) < 0.06 ? 'circular' : 'bound, precessing';
    if (dV > 0 && orb.end === 'plunge') cls = 'plunges (no barrier in the way)';
    // Newtonian: r = p/(1 + e cos phi) with p = L^2 and an apsis at r0.
    const p = l * l, e = p / r - 1;
    ell = Array.from({ length: 721 }, (_, i) => { const a = (i / 720 - 0.5) * 2 * Math.PI, d = 1 + e * Math.cos(a); return d > 1e-3 ? [p / d, a] : null; }).filter((q) => q && q[0] < 90);
    t = 0;
  }
  const pick = (x) => { if (g.p) { R.value = lab.clamp(g.p.invX(x), 3, 40); reset(); } };
  g.pointer({ onDown: pick, onMove: pick });
  reset();

  lab.draw(() => {
    const c = lab.colors, l = L.value, r0 = R.value, E2 = V(r0, l);
    g.clear();
    const peak = l * l > 12 ? V((l * l - l * Math.sqrt(l * l - 12)) / 2, l) : 1;
    const top = E2 > 1 ? Math.max(E2 + 0.05, Math.min(peak + 0.04, 1.6)) : Math.max(1.03, Math.min(peak + 0.02, 1.12)), lo = l < 3.7 || r0 < 3.5 ? 0.82 : 0.9;
    const p = (g.p = g.plot({ x: [2, 40], y: [lo, top], xlabel: 'radius r/M', ylabel: 'effective potential V, and E²', yfmt: (v) => v.toFixed(2) }));
    p.hline(1, { label: 'escape: E² = 1' });
    const now = at(t);
    p.line((r) => V(r, l), { color: c.c1, width: 2.4 });
    if (newton.value) p.line((r) => 1 - 2 / r + (l * l) / (r * r), { color: c.c2, dash: [6, 5], width: 1.8 });
    const reach = orb.pts.map((q) => q[0]);
    p.line([[Math.max(2, Math.min(...reach)), E2], [Math.min(40, Math.max(...reach)), E2]], { color: c.accent, width: 2 });
    p.points([[r0, E2]], { color: c.accent, r: 6 });
    p.points([[now[0], E2]], { color: c.ink, r: 4 });

    const ctx = s.clear();
    const far = orb.end === 'escape' ? RMAX : Math.min(RMAX, Math.max(12, ...reach, newton.value ? Math.max(...ell.map((q) => Math.min(q[0], RMAX))) : 0));
    const k = Math.min(s.w, s.h) / (2.12 * far), cx = s.w / 2, cy = s.h / 2;
    const xy = (r, a) => [cx + k * r * Math.cos(a), cy - k * r * Math.sin(a)];
    const path = (pts, col, width, alpha, dash = []) => { ctx.strokeStyle = col; ctx.lineWidth = width; ctx.globalAlpha = alpha; ctx.setLineDash(dash); ctx.beginPath(); pts.forEach((q, i) => (i ? ctx.lineTo(...xy(q[0], q[1])) : ctx.moveTo(...xy(q[0], q[1])))); ctx.stroke(); ctx.globalAlpha = 1; ctx.setLineDash([]); };
    ctx.strokeStyle = c.line2; ctx.lineWidth = 1.2; ctx.setLineDash([3, 5]);
    ctx.beginPath(); ctx.arc(cx, cy, 6 * k, 0, 7); ctx.stroke(); ctx.setLineDash([]);
    if (newton.value) path(ell, c.c2, 1.8, 0.95, [6, 5]);
    path(orb.pts, c.c1, 1.3, 0.45);
    path(orb.pts.filter((q) => q[2] <= t % total() && q[2] > (t % total()) - 260), c.c1, 2.8, 1);
    ctx.fillStyle = '#0a0d0d'; ctx.beginPath(); ctx.arc(cx, cy, 2 * k, 0, 7); ctx.fill();
    ctx.strokeStyle = c.ink2; ctx.lineWidth = 1.2; ctx.stroke();
    s.text('6M', cx + 6 * k * 0.71 + 4, cy + 6 * k * 0.71 + 10, { color: c.ink2, size: 12 });
    s.dot(...xy(now[0], now[1]), 6, c.accent);

    kind(cls);
    eOut(Math.sqrt(E2).toFixed(4));
    prec(orb.end === 'bound' && cls !== 'circular' && orb.apsis ? `${(((orb.apsis - 2 * Math.PI) * 180) / Math.PI).toFixed(1)}°` : 'none');
    weak(`${((6 * 180) / (l * l)).toFixed(1)}°`);
  });
  const total = () => orb.pts[orb.pts.length - 1][2] * 1.04;
  function at(time) {
    const x = Math.min(time % total(), total() / 1.04), P = orb.pts;
    let a = 0, b = P.length - 1;
    while (b - a > 1) { const m = (a + b) >> 1; if (P[m][2] <= x) a = m; else b = m; }
    const f = (x - P[a][2]) / (P[b][2] - P[a][2] || 1);
    return [P[a][0] + f * (P[b][0] - P[a][0]), P[a][1] + f * (P[b][1] - P[a][1])];
  }
  lab.loop((dt) => { t += dt * 130; }); // 130 M of proper time per second
}
