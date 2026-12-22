// Kepler orbit (GM = a = 1, period 2 pi) advanced by three fixed-step integrators.
// State [x, y, vx, vy]; relative energy error is measured against H = v^2/2 - 1/r = -1/2.
const acc = (x, y) => { const k = -1 / (x * x + y * y) ** 1.5; return [k * x, k * y]; };
const energy = ([x, y, u, v]) => (u * u + v * v) / 2 - 1 / Math.hypot(x, y);
const deriv = ([x, y, u, v]) => { const [a, b] = acc(x, y); return [u, v, a, b]; };
const add = (s, k, h) => s.map((q, i) => q + h * k[i]);
const STEP = {
  euler: (s, h) => add(s, deriv(s), h),
  rk4(s, h) {
    const a = deriv(s), b = deriv(add(s, a, h / 2)), c = deriv(add(s, b, h / 2)), d = deriv(add(s, c, h));
    return s.map((q, i) => q + (h / 6) * (a[i] + 2 * b[i] + 2 * c[i] + d[i]));
  },
  leap([x, y, u, v], h) {
    let [a, b] = acc(x, y);
    u += (h / 2) * a; v += (h / 2) * b; x += h * u; y += h * v;
    [a, b] = acc(x, y);
    return [x, y, u + (h / 2) * a, v + (h / 2) * b];
  },
};
const METHODS = [['leap', 'c1', 'Leapfrog'], ['rk4', 'c2', 'RK4'], ['euler', 'c3', 'Euler']];

export default function (lab) {
  const [left, right] = lab.row(2);
  const o = lab.canvas({ parent: left, aspect: 0.95, maxHeight: 420, label: 'Orbits computed by the three integrators over the last few revolutions' });
  const g = lab.canvas({ parent: right, aspect: 0.95, maxHeight: 420, label: 'Relative energy error against number of orbits, logarithmic axes' });
  let runs, orbits, exact;
  const steps = lab.slider({ label: 'Force evaluations per orbit', min: 40, max: 400, step: 20, value: 100, onInput: () => reset() });
  const ecc = lab.slider({ label: 'Eccentricity', min: 0, max: 0.8, step: 0.05, value: 0.4, format: (v) => v.toFixed(2), onInput: () => reset() });
  const speed = lab.slider({ label: 'Orbits per second', min: 0, max: 2, step: 0.1, value: 0.7, format: (v) => (10 ** v).toFixed(0) });
  const fair = lab.toggle({ label: 'Equal cost: RK4 takes steps 4 times longer', value: false, onChange: () => reset() });
  lab.legend(METHODS.map(([, c, name]) => [c, name]));
  const count = lab.readout('Orbits');
  const outs = METHODS.map(([, , name]) => lab.readout(`${name} energy error`));

  function reset(run = 12) {
    const e = ecc.value, s0 = [1 - e, 0, 0, Math.sqrt((1 + e) / (1 - e))];
    exact = Array.from({ length: 181 }, (_, i) => { const E = (i * Math.PI) / 90; return [Math.cos(E) - e, Math.sqrt(1 - e * e) * Math.sin(E)]; });
    runs = METHODS.map(([id]) => ({ id, s: s0, trail: [[s0[0], s0[1]]], err: [], peak: 0, n: 0 }));
    orbits = 0;
    if (run) advance(run);
  }
  function advance(d) {
    orbits += d;
    runs.forEach((m) => {
      const per = fair.value && m.id === 'rk4' ? steps.value / 4 : steps.value;
      const keep = Math.ceil(per * 2.5);
      while (m.n < orbits * per) {
        m.s = STEP[m.id](m.s, (2 * Math.PI) / per);
        m.n++;
        const r = Math.hypot(m.s[0], m.s[1]);
        if (r < 40) { m.trail.push([m.s[0], m.s[1]]); if (m.trail.length > keep) m.trail.shift(); }
        m.peak = Math.max(m.peak, Math.abs(energy(m.s) / -0.5 - 1));
        // Plot the largest error seen so far, sampled evenly on the logarithmic axis.
        const at = m.n / per, last = m.err[m.err.length - 1];
        if (at >= 0.2 && (!last || at > last[0] * 1.02)) m.err.push([at, Math.max(m.peak, 1e-12)]);
      }
    });
  }
  reset();

  lab.draw(() => {
    const c = lab.colors, ctx = o.clear();
    const e = ecc.value, half = 1.75, k = Math.min(o.w, o.h) / (2 * half), X = (x) => o.w / 2 + k * (x + e * 0.75), Y = (y) => o.h / 2 - k * y;
    const trace = (pts) => { ctx.beginPath(); pts.forEach(([x, y], i) => { if (i) ctx.lineTo(X(x), Y(y)); else ctx.moveTo(X(x), Y(y)); }); ctx.stroke(); };
    ctx.strokeStyle = c.ink3; ctx.lineWidth = 1.5; ctx.setLineDash([5, 5]); trace(exact); ctx.setLineDash([]);
    [...runs].reverse().forEach((m, i) => {
      const col = c[METHODS[2 - i][1]];
      ctx.strokeStyle = col; ctx.lineWidth = 1.7; trace(m.trail);
      const [x, y] = m.trail[m.trail.length - 1];
      if (Math.abs(X(x) - o.w / 2) < o.w / 2 && Math.abs(Y(y) - o.h / 2) < o.h / 2) o.dot(X(x), Y(y), 6, col);
      else if (m.id === 'euler') o.text('Euler has left the frame', o.w - 8, 16, { color: c.ink2, size: 12, align: 'right' });
    });
    o.dot(X(0), Y(0), 7, c.ink);
    o.text('dashed: exact orbit', 8, o.h - 8, { color: c.ink2, size: 12 });

    g.clear();
    const T = Math.max(100, 10 ** Math.ceil(Math.log10(orbits)));
    const p = g.plot({ x: [0.2, T], y: [1e-8, 10], log: 'xy', xlabel: 'orbits completed', ylabel: 'largest relative energy error so far', xfmt: (v) => String(v), yfmt: (v) => lab.pow10(Math.log10(v)) });
    runs.forEach((m, i) => p.line(m.err, { color: c[METHODS[i][1]], width: 2.4 }));
    count(orbits.toFixed(0));
    runs.forEach((m, i) => outs[i](lab.fmt(m.peak, 2)));
  });
  // Slow start after a restart, so that Euler's spiral is visible.
  lab.loop((dt) => { if (orbits < 10000) advance(dt * Math.min(10 ** speed.value, 0.5 + orbits / 2)); });
  lab.button('Restart', () => reset(0));
}
