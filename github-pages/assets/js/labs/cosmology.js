// Scale factor a(t) of a matter + radiation + Lambda universe with curvature. In units of 1/H0:
//   (da/dt)^2 = Om/a + Or/a^2 + OL a^2 + Ok,  Ok = 1 - Om - OL - Or
//   d2a/dt2   = -Om/(2a^2) - Or/a^3 + OL a
// The second-order form is integrated (RK4) both ways from a = 1, da/dt = 1, so turning points need no special case.
const OR = 9e-5;
const GYR = 977.79; // 1/(km/s/Mpc) in Gyr

export function history(Om, OL, H0) {
  const acc = (a) => -Om / (2 * a * a) - OR / a ** 3 + OL * a;
  const run = (dir) => {
    let a = 1, v = 1, t = 0;
    const pts = [[0, 1]];
    let end = 'open', turned = false;
    for (let i = 0; i < 60000; i++) {
      const h = dir * Math.min(0.004, (0.01 * a) / Math.max(Math.abs(v), 0.05));
      const k1 = v, l1 = acc(a), k2 = v + (h * l1) / 2, l2 = acc(a + (h * k1) / 2), k3 = v + (h * l2) / 2, l3 = acc(a + (h * k2) / 2), k4 = v + h * l3, l4 = acc(a + h * k3);
      const v1 = v + (h * (l1 + 2 * l2 + 2 * l3 + l4)) / 6;
      a += (h * (k1 + 2 * k2 + 2 * k3 + k4)) / 6; t += h;
      if (v1 * v < 0) turned = true;
      v = v1;
      if (a < 2e-3) { // finish analytically: radiation-dominated, a = sqrt(2 sqrt(Or) t) near a = 0
        const n = 400; let dt = 0;
        for (let j = 0; j < n; j++) { const b = Math.max(a, 1e-9) * ((j + 0.5) / n); dt += (Math.max(a, 0) / n) / Math.sqrt(Math.max(Om / b + OR / (b * b), 1e-9)); }
        t += dir * dt; pts.push([t, 0]); end = 'bang'; break;
      }
      pts.push([t, a]);
      if (a > 12 || Math.abs(t) > 9) break;
    }
    return { pts, end, turned };
  };
  const back = run(-1), fwd = run(1), k = GYR / H0;
  return {
    pts: [...back.pts.slice(1).reverse(), ...fwd.pts].map(([t, a]) => [t * k, a]),
    age: back.end === 'bang' ? -back.pts[back.pts.length - 1][0] * k : Infinity,
    crunch: fwd.end === 'bang' ? fwd.pts[fwd.pts.length - 1][0] * k : Infinity,
  };
}
/** Boundaries in the (Om, OL) plane, matter + Lambda only (Carroll, Press & Turner 1992). */
export const recollapse = (Om) => (Om <= 1 ? 0 : 4 * Om * Math.cos(Math.acos((1 - Om) / Om) / 3 + (4 * Math.PI) / 3) ** 3);
export const noBang = (Om) => { if (Om < 1e-6) return 1; const q = (1 - Om) / Om; return 4 * Om * (Om < 0.5 ? Math.cosh(Math.acosh(q) / 3) : Math.cos(Math.acos(q) / 3)) ** 3; };

export default function (lab) {
  const [left, right] = lab.row(2);
  const g = lab.canvas({ parent: left, aspect: 0.95, maxHeight: 410, label: 'Scale factor against time for the chosen universe and three reference models' });
  const s = lab.canvas({ parent: right, aspect: 0.95, maxHeight: 410, drag: true, label: 'Plane of matter density and cosmological constant; drag to choose a universe' });
  const Om = lab.slider({ label: 'Matter density Ωₘ', min: 0, max: 2.5, step: 0.005, value: 0.315, format: (v) => v.toFixed(3), onInput: solve });
  const OL = lab.slider({ label: 'Dark energy (Λ) density', min: -1, max: 2, step: 0.005, value: 0.685, format: (v) => v.toFixed(3), onInput: solve });
  const H0 = lab.slider({ label: 'H₀ (km/s/Mpc)', min: 50, max: 90, step: 0.1, value: 67.4, format: (v) => v.toFixed(1), onInput: solve });
  const set = (a, b) => () => { Om.value = a; OL.value = b; solve(); };
  lab.button('Planck 2018', set(0.315, 0.685));
  lab.button('Matter only', set(1, 0));
  lab.button('Recollapse', set(2, 0));
  lab.button('Bounce', set(0.2, 1.8));
  lab.legend([['accent', 'Your universe'], ['c2', 'Matter only, Ωₘ = 1'], ['ink3', 'Empty']]);
  const age = lab.readout('Age'), fate = lab.readout('Future'), geo = lab.readout('Space'), q0 = lab.readout('Deceleration q₀');
  let mine, refs;
  function solve() {
    mine = history(Om.value, OL.value, H0.value);
    refs = [[1, 0, 'Ωₘ = 1'], [0, 0, 'empty']].map(([a, b, name]) => ({ ...history(a, b, H0.value), name }));
  }
  const pick = (x, y) => {
    if (!s.p) return;
    Om.value = lab.clamp(s.p.invX(x), 0, 2.5); OL.value = lab.clamp(s.p.invY(y), -1, 2);
    solve();
  };
  s.pointer({ sideways: true, onDown: pick, onMove: pick });
  solve();

  lab.draw(() => {
    const c = lab.colors;
    g.clear();
    const p = g.plot({ x: [-20, 40], y: [0, 3], xlabel: 'time from today (Gyr)', ylabel: 'scale factor a (today = 1)' });
    refs.forEach((r, i) => p.line(r.pts, { color: i ? c.ink3 : c.c2, dash: [5, 5], width: 1.6 }));
    p.vline(0, { label: 'today' });
    p.line(mine.pts, { color: c.accent, width: 3 });
    p.points([[0, 1]], { color: c.accent, r: 5 });

    const ctx = s.clear();
    const P = (s.p = s.plot({ x: [0, 2.5], y: [-1, 2], xlabel: 'matter density Ωₘ', ylabel: 'dark energy density (cosmological constant)' }));
    const xs = Array.from({ length: 161 }, (_, i) => (i / 160) * 2.5);
    const fill = (f, edge, col) => { ctx.save(); ctx.beginPath(); ctx.rect(P.box.x, P.box.y, P.box.w, P.box.h); ctx.clip(); ctx.beginPath(); ctx.moveTo(P.X(0), P.Y(edge)); xs.forEach((x) => ctx.lineTo(P.X(x), P.Y(f(x)))); ctx.lineTo(P.X(2.5), P.Y(edge)); ctx.closePath(); ctx.globalAlpha = 0.16; ctx.fillStyle = col; ctx.fill(); ctx.restore(); };
    fill(noBang, 2, c.c3);
    fill(recollapse, -1, c.c2);
    P.line(xs.map((x) => [x, noBang(x)]), { color: c.c3, width: 1.6 });
    P.line(xs.map((x) => [x, recollapse(x)]), { color: c.c2, width: 1.6 });
    P.line([[0, 1], [2.5, -1.5]], { color: c.ink2, width: 1.6 });
    P.line([[0, 0], [2.5, 1.25]], { color: c.c1, width: 1.6, dash: [6, 5] });
    const lab2 = (t, x, y, col = c.ink2, align = 'left') => s.text(t, P.X(x), P.Y(y), { size: 12, color: col, align });
    lab2('← no Big Bang', 0.56, 1.8); lab2('recollapses', 0.1, -0.6); lab2('flat', 1.42, -0.32);
    lab2('accelerating', 1.62, 1.12, c.ink2); lab2('decelerating', 1.62, 0.5, c.ink2);
    s.dot(P.X(Om.value), P.Y(OL.value), 7, c.accent);

    age(Number.isFinite(mine.age) ? `${mine.age.toFixed(2)} Gyr` : 'no beginning (bounce)');
    fate(Number.isFinite(mine.crunch) ? (mine.crunch < 200 ? `Big Crunch in ${mine.crunch.toFixed(0)} Gyr` : 'Big Crunch') : recollapse(Om.value) > OL.value ? 'recollapses' : 'expands forever');
    const k = 1 - Om.value - OL.value;
    geo(Math.abs(k) < 0.003 ? 'flat' : k > 0 ? 'open' : 'closed');
    q0((Om.value / 2 - OL.value).toFixed(2));
  });
}
