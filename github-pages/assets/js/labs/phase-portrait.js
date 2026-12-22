// Phase portrait of x' = A x with A = [[0, 1], [-D, T]]: trace T, determinant D.
// This is the oscillator x'' = T x' - D x written as a first-order system.
// Trajectories use the exact 2x2 matrix exponential, so there is no integrator error.
const R = 3; // half-width of the phase plane

/** exp(At) for the companion matrix, from the closed form exp(Tt/2)(c I + s (A - T/2 I)). */
function expm(T, D, t) {
  const d = (T * T) / 4 - D, q = Math.sqrt(Math.abs(d)), g = Math.exp((T * t) / 2);
  const c = d > 1e-12 ? Math.cosh(q * t) : d < -1e-12 ? Math.cos(q * t) : 1;
  const s = d > 1e-12 ? Math.sinh(q * t) / q : d < -1e-12 ? Math.sin(q * t) / q : t;
  return [g * (c - (s * T) / 2), g * s, -g * s * D, g * (c + (s * T) / 2)];
}
const apply = (m, [x, y]) => [m[0] * x + m[1] * y, m[2] * x + m[3] * y];

function classify(T, D) {
  const e = 0.015, disc = T * T - 4 * D;
  if (Math.abs(D) < e) return Math.abs(T) < e ? 'Shear (both eigenvalues zero)' : `Line of fixed points (${T < 0 ? 'attracting' : 'repelling'})`;
  if (D < 0) return 'Saddle (unstable)';
  if (Math.abs(T) < e) return 'Centre (neutrally stable)';
  const kind = Math.abs(disc) < 0.03 ? 'degenerate node' : disc > 0 ? 'node' : 'spiral';
  return T < 0 ? `Stable ${kind}` : `Unstable ${kind}`;
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const plane = lab.canvas({ parent: left, aspect: 0.9, maxHeight: 400, drag: true, label: 'Trace-determinant plane with a draggable point' });
  const s = lab.canvas({ parent: right, aspect: 0.9, maxHeight: 400, drag: true, label: 'Phase portrait of the chosen linear system' });
  const T = lab.slider({ label: 'Trace', min: -3, max: 3, step: 0.02, value: -0.5, format: (v) => v.toFixed(2) });
  const D = lab.slider({ label: 'Determinant', min: -2, max: 3, step: 0.02, value: 1.5, format: (v) => v.toFixed(2) });
  const type = lab.readout('Type');
  const eig = lab.readout('Eigenvalues');
  let user = [];
  const rand = lab.rng(4);
  const spawn = () => [(rand() * 2 - 1) * R, (rand() * 2 - 1) * R, rand() * 3];
  let motes = Array.from({ length: 110 }, spawn);

  let P, Q;
  const pick = (px, py) => {
    const snap = (v) => (Math.abs(v) < 0.06 ? 0 : v);
    T.value = snap(lab.clamp(P.invX(px), -3, 3));
    D.value = snap(lab.clamp(P.invY(py), -2, 3));
  };
  plane.pointer({ onDown: pick, onMove: pick });
  s.pointer({ onDown(px, py) { user.push([Q.invX(px), Q.invY(py)]); if (user.length > 8) user.shift(); } });

  /** Follow the exact flow from p in one time direction until it leaves the window. */
  const orbit = (p, dir) => {
    const h = 0.03 * dir, m = expm(T.value, D.value, h), out = [p];
    let q = p;
    for (let i = 0; i < 700; i++) {
      q = apply(m, q);
      out.push(q);
      if (Math.hypot(...q) > 2.2 * R || Math.hypot(...q) < 0.012) break;
    }
    return out;
  };

  lab.draw(() => {
    const c = lab.colors, t = T.value, d = D.value;
    let ctx = plane.clear();
    P = plane.plot({ x: [-3, 3], y: [-2, 3], xlabel: 'trace', ylabel: 'determinant' });
    P.area([[-3, 0], [3, 0]], { color: c.c2, baseline: -2, alpha: 0.12 });
    P.area([[-3, 3], [0, 3]], { color: c.c1, baseline: 0, alpha: 0.12 });
    P.line((x) => (x * x) / 4, { color: c.ink2, width: 1.8 });
    P.hline(0, { dash: [], color: c.ink3 });
    P.line([[0, 0], [0, 3]], { color: c.ink3, width: 1.5 });
    const say = (str, x, y) => plane.text(str, P.X(x), P.Y(y), { align: 'center', color: c.ink2, size: 12 });
    say('saddles', 0, -1.1);
    say('stable', -1.0, 2.55); say('spirals', -1.0, 2.25);
    say('unstable', 1.0, 2.55); say('spirals', 1.0, 2.25);
    say('nodes', -2.45, 0.5); say('nodes', 2.45, 0.5);
    plane.dot(P.X(t), P.Y(d), 8, c.accent);

    ctx = s.clear();
    Q = s.plot({ x: [-R, R], y: [-R, R], xlabel: 'x', ylabel: 'y = dx/dt' });
    const line = (p, color, width) => { const a = orbit(p, -1).reverse().concat(orbit(p, 1).slice(1)); Q.line(a, { color, width }); return a; };
    for (let i = 0; i < 14; i++) {
      const th = (i / 14) * 2 * Math.PI + 0.2, r = i % 2 ? 2.5 : 1.3, p = [r * Math.cos(th), r * Math.sin(th)];
      line(p, c.c1, 1.4);
      const v = [p[1], -d * p[0] + t * p[1]], n = Math.hypot(...v);
      if (n > 0.02) { const x = Q.X(p[0]), y = Q.Y(p[1]), k = 9 / n; s.arrow(x - v[0] * k * 0.5, y + v[1] * k * 0.5, x + v[0] * k * 0.5, y - v[1] * k * 0.5, c.c1, 1.4, 8); }
    }
    const disc = (t * t) / 4 - d;
    if (disc > 0) {
      // For a companion matrix the eigenvector of l is (1, l).
      [t / 2 + Math.sqrt(disc), t / 2 - Math.sqrt(disc)].forEach((l) => Q.line([[-R, -R * l], [R, R * l]], { color: c.c2, width: 1.8, dash: [6, 5] }));
    }
    user.forEach((p) => { line(p, c.c3, 2.4); Q.points([p], { color: c.c3, r: 5 }); });
    Q.points(motes.map((m) => [m[0], m[1]]), { color: c.ink2, r: 1.8, alpha: 0.75 });
    type(classify(t, d));
    const f = (v) => (Math.abs(v) < 0.005 ? 0 : v).toFixed(2);
    eig(disc >= 0 ? `${f(t / 2 + Math.sqrt(disc))}, ${f(t / 2 - Math.sqrt(disc))}` : `${Math.abs(t) < 0.005 ? '' : `${f(t / 2)} `}± ${f(Math.sqrt(-disc))}i`);
  });
  lab.legend([['c1', 'Trajectories'], ['c2', 'Eigenvector directions (real eigenvalues)'], ['c3', 'Yours: tap the phase plane']]);
  lab.loop((dt) => {
    const m = expm(T.value, D.value, dt * 0.7);
    motes = motes.map((p) => {
      const q = apply(m, p), life = p[2] - dt;
      return life < 0 || Math.hypot(...q) > 1.6 * R || Math.hypot(...q) < 0.03 ? [...spawn().slice(0, 2), 2 + rand() * 2] : [...q, life];
    });
  });
  lab.button('Clear mine', () => { user = []; });
}
