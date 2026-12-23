// Two bodies under gravity, reduced to the relative coordinate r = r2 - r1.
// Units: G(m1 + m2) = 1, launch separation 1, so the circular speed is 1 and escape is sqrt(2).
// The optional extra force is d / r^3 (attractive), for which the orbit is known exactly:
// r = p / (1 + e cos(kappa phi)), p = L^2 - d, kappa = sqrt(1 - d / L^2).
// Motion uses RK4 with a step proportional to r^1.5 (the local free-fall time).
const HIT = 0.03; // separation at which the bodies are taken to collide

function deriv([x, y, u, v], d) {
  const r2 = x * x + y * y, r = Math.sqrt(r2), a = -(1 / r2 + d / (r2 * r)) / r;
  return [u, v, a * x, a * y];
}
function rk4(s, h, d) {
  const add = (k, f) => s.map((q, i) => q + k[i] * f);
  const a = deriv(s, d), b = deriv(add(a, h / 2), d), c = deriv(add(b, h / 2), d), e = deriv(add(c, h), d);
  return s.map((q, i) => q + (h / 6) * (a[i] + 2 * b[i] + 2 * c[i] + e[i]));
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.95, maxHeight: 410, drag: true, label: 'Orbit of two bodies with a draggable launch velocity' });
  const g = lab.canvas({ parent: right, aspect: 0.95, maxHeight: 410, label: 'Effective potential with the energy level and the current separation' });
  let v0 = [0, 1.2];
  let st, trail, t, ended;
  const ratio = lab.slider({ label: 'Mass ratio m₂/m₁', min: 0, max: 1, step: 0.01, value: 0, format: (q) => (q === 0 ? '0 (test body)' : q.toFixed(2)), onInput: reset });
  const extra = lab.slider({ label: 'Extra 1/r³ force', min: 0, max: 0.2, step: 0.01, value: 0, format: (q) => (q === 0 ? 'none' : q.toFixed(2)), onInput: reset });
  lab.button('Circular', () => { v0 = [0, Math.sqrt(1 + extra.value)]; reset(); });
  lab.button('Restart', reset);
  const kind = lab.readout('Orbit'), eOut = lab.readout('Energy E/μ'), lOut = lab.readout('L/μ'), ecc = lab.readout('Eccentricity'), per = lab.readout('Period');

  function reset() { st = [1, 0, v0[0], v0[1]]; trail = [[1, 0]]; t = 0; ended = false; }
  const energy = ([x, y, u, v]) => { const r = Math.hypot(x, y); return (u * u + v * v) / 2 - 1 / r - extra.value / (2 * r * r); };
  const angmom = ([x, y, u, v]) => x * v - y * u;

  /** Exact orbit elements from the launch state. */
  function elements() {
    const d = extra.value, L = v0[1], E = energy([1, 0, ...v0]), p = L * L - d;
    return { d, L, E, p, e: p > 0 ? Math.sqrt(Math.max(0, 1 + 2 * E * p)) : NaN, kappa: p > 0 ? Math.sqrt(p) / Math.abs(L) : 0 };
  }
  /** Points of the predicted orbit; bound ones are drawn for several turns when they precess. */
  function predicted() {
    const { d, L, E, p, e, kappa } = elements();
    if (!(p > 0.004)) return [];
    const phase = Math.atan2(v0[0] * Math.sqrt(p), p - 1); // radial phase at launch: e sin = r' sqrt(p), e cos = p/r - 1
    const lim = E < 0 ? Infinity : Math.acos(-1 / e) - 1e-3, out = [];
    const span = E < 0 ? 2 * Math.PI * (d > 0 ? 4 : 1) : 8, n = E < 0 ? (d > 0 ? 1100 : 360) : 900;
    for (let i = E < 0 ? 0 : -n; i <= n; i++) {
      const phi = (i / n) * span, a = kappa * phi * Math.sign(L) + phase;
      if (Math.abs(a) > lim) continue;
      const r = p / (1 + e * Math.cos(a));
      if (r < 60) out.push([r * Math.cos(phi), r * Math.sin(phi)]);
    }
    return out;
  }

  // View: fits the orbit when bound, capped so that the arrow stays usable.
  const view = () => {
    const { E, p, e } = elements();
    const far = E < 0 && p > 0 ? p / (1 - e) : 3;
    const half = lab.clamp(far * 1.12, 1.75, 4.2);
    return { cx: s.w / 2, cy: s.h / 2, k: Math.min(s.w, s.h) / 2 / half };
  };
  const ARROW = 0.55; // length of a unit velocity, in units of the launch separation
  let frozen = null;
  const tip = (w) => { const f = 1 / (1 + ratio.value); return [w.cx + w.k * f * (1 + ARROW * v0[0]), w.cy - w.k * f * ARROW * v0[1]]; };
  let was = true;
  s.pointer({
    onDown(x, y) {
      const w = view(), [a, b] = tip(w);
      if (Math.hypot(x - a, y - b) > 34) return false;
      frozen = w; was = lab.playing; lab.play(false); reset();
      return true;
    },
    onMove(x, y) {
      const q = 1 + ratio.value;
      let u = (((x - frozen.cx) / frozen.k) * q - 1) / ARROW, v = (((frozen.cy - y) / frozen.k) * q) / ARROW;
      const m = Math.hypot(u, v);
      if (m > 1.8) { u *= 1.8 / m; v *= 1.8 / m; }
      v0 = [Math.abs(u) < 0.04 ? 0 : u, Math.abs(v) < 0.04 ? 0 : v]; reset();
    },
    onUp() { frozen = null; lab.play(was); },
  });
  reset();

  lab.draw(() => {
    const c = lab.colors, w = frozen || view(), q = ratio.value, f2 = 1 / (1 + q), f1 = -q / (1 + q);
    const P = (x, y, f) => [w.cx + w.k * f * x, w.cy - w.k * f * y];
    const ctx = s.clear();
    const path = (pts, f, col, width, alpha) => { ctx.beginPath(); pts.forEach(([x, y], i) => { const a = P(x, y, f); if (i) ctx.lineTo(...a); else ctx.moveTo(...a); }); ctx.globalAlpha = alpha; ctx.strokeStyle = col; ctx.lineWidth = width; ctx.stroke(); ctx.globalAlpha = 1; };
    ctx.save(); ctx.beginPath(); ctx.rect(0, 0, s.w, s.h); ctx.clip();
    const orbit = predicted();
    path(orbit, f2, c.c1, 1.4, 0.45);
    path(trail, f2, c.c1, 2.4, 1);
    if (q > 0) { path(orbit, f1, c.c2, 1.4, 0.45); path(trail, f1, c.c2, 2.4, 1); s.dot(w.cx, w.cy, 2.5, c.ink3, false); }
    const start = P(1, 0, f2), end = tip(w);
    s.dot(...start, 3.5, c.ink3, false);
    s.arrow(...start, ...end, c.accent, 2.5, 11);
    ctx.beginPath(); ctx.arc(...end, 13, 0, 7); ctx.strokeStyle = c.accent; ctx.globalAlpha = 0.5; ctx.lineWidth = 1.5; ctx.stroke(); ctx.globalAlpha = 1;
    s.dot(...P(st[0], st[1], f1), 11, c.c2);
    s.dot(...P(st[0], st[1], f2), 6 + 5 * q, c.c1);
    ctx.restore();
    s.text('launch velocity: drag', 8, s.h - 8, { color: c.ink2 });

    g.clear();
    const { d, L, E, p, e } = elements(), rmax = 4.2;
    const V = (r) => (L * L - d) / (2 * r * r) - 1 / r;
    const plot = g.plot({ x: [0, rmax], y: [-1.6, 1.1], xlabel: 'separation r', ylabel: 'energy per unit reduced mass' });
    plot.line((r) => (r > 0.01 ? -1 / r : NaN), { color: c.ink3, width: 1.5, dash: [4, 4] });
    plot.line((r) => (r > 0.01 ? V(r) : NaN), { color: c.c3, width: 2.4 });
    plot.hline(0, { color: c.ink3, dash: [] });
    plot.line([[0, E], [rmax, E]], { color: c.accent, width: 1.5, dash: [6, 4] });
    const lo = p > 0 ? p / (1 + e) : 0, hi = E < 0 && p > 0 ? p / (1 - e) : E < 0 ? -1 / E : rmax;
    plot.line([[lo, E], [Math.min(hi, rmax), E]], { color: c.accent, width: 3 });
    const r = Math.hypot(st[0], st[1]);
    if (r <= rmax) { plot.line([[r, V(r)], [r, E]], { color: c.c1, width: 1.5 }); plot.points([[r, E]], { color: c.c1, r: 6 }); }
    g.text(`E = ${E.toFixed(2)}`, plot.X(rmax) - 4, lab.clamp(plot.Y(E), plot.box.y + 18, plot.box.y + plot.box.h - 18) + (E < 0 ? 17 : -7), { color: c.accent, size: 13, align: 'right' });

    kind(p <= 0.004 ? 'falls to the center' : Math.abs(E) < 0.006 ? 'parabola (escape speed)' : E > 0 ? 'hyperbola' : e < 0.012 ? 'circle' : d > 0 ? 'precessing ellipse' : 'ellipse');
    eOut(energy(ended ? [1, 0, ...v0] : st).toFixed(3)); lOut(angmom(ended ? [1, 0, ...v0] : st).toFixed(3));
    ecc(Number.isFinite(e) ? e.toFixed(3) : '-');
    per(E < -0.006 && p > 0.004 ? `${(2 * Math.PI * (-2 * E) ** -1.5).toFixed(2)}${d > 0 ? ' (radial)' : ''}` : '-');
  });
  lab.loop((dt) => {
    if (ended) { t += dt; if (t > 1) reset(); return; }
    let left_ = dt * 1.4;
    while (left_ > 0) {
      const r = Math.hypot(st[0], st[1]);
      if (r < HIT) { ended = true; t = 0; return; }
      const h = Math.min(left_, 0.02 * r ** 1.5);
      st = rk4(st, h, extra.value); left_ -= h;
    }
    trail.push([st[0], st[1]]);
    if (trail.length > 900) trail.shift();
    if (Math.hypot(st[0], st[1]) > 9 && energy(st) > -0.006) reset();
  });
}
