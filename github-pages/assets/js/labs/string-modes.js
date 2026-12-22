// Exact classical motions of a free relativistic string, in conformal gauge and in the
// rest frame: X = (R/2) [F(tau + sigma) + G(tau - sigma)] with |F'| = |G'| = 1, so the
// constraints (X_tau +- X_sigma)^2 = 0 hold identically (time is X0 = R tau).
// F and G are circles traversed m and n times: one left- and one right-moving mode.
// Quantum numbers use the bosonic string: open alpha' M^2 = N - 1, closed alpha' M^2 = 4(N - 1).
const gcd = (a, b) => (b ? gcd(b, a % b) : a);

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.95, maxHeight: 380, label: 'A vibrating relativistic string, coloured by local speed' });
  const g = lab.canvas({ parent: right, aspect: 0.95, maxHeight: 380, label: 'Spin against mass squared, with the selected state on the lattice of allowed states' });
  const type = lab.select({ label: 'String', options: [['closed', 'Closed'], ['open', 'Open, free ends']], value: 'closed', onChange: (v) => { rm.input.disabled = v === 'open'; } });
  const lm = lab.slider({ label: 'Left-moving mode', min: 1, max: 3, step: 1, value: 2 });
  const rm = lab.select({ label: 'Right-moving mode', options: [['1', '1, same sense'], ['2', '2, same sense'], ['3', '3, same sense'], ['-1', '1, opposite sense'], ['-2', '2, opposite sense'], ['-3', '3, opposite sense']], value: '1' });
  const lev = lab.slider({ label: 'Excitation', min: 1, max: 3, step: 1, value: 1, format: (v) => `×${v}` });
  lab.legend([['c1', 'Slow'], ['c2', 'Near light speed'], ['c3', 'At light speed']]);
  const rN = lab.readout('Level');
  const rM = lab.readout('α′M²');
  const rJ = lab.readout('Spin J');
  const rQ = lab.readout('Quanta');
  let tau = 0.55;

  function state() {
    const open = type.value === 'open';
    const m = lm.value, r = open ? m : Math.abs(+rm.value), sg = open ? 1 : Math.sign(+rm.value);
    // Level matching: the same N must be built from quanta of m (left) and of r (right).
    const N = (lev.value * m * r) / gcd(m, r);
    const spin = open ? N / m : Math.abs(N / m + (sg * N) / r);
    return { open, m, r, sg, N, spin, mass: open ? N - 1 : 4 * (N - 1), kl: N / m, kr: N / r };
  }
  // Position in units of R/2, and speed as a fraction of c.
  function at(q, sig, t) {
    const u = q.m * (t + sig), v = q.r * (t - sig);
    return [Math.cos(u) / q.m + Math.cos(v) / q.r, Math.sin(u) / q.m + (q.sg * Math.sin(v)) / q.r,
      Math.hypot(-Math.sin(u) - Math.sin(v), Math.cos(u) + q.sg * Math.cos(v)) / 2];
  }

  lab.draw(() => {
    const c = lab.colors, q = state();
    const ctx = s.clear();
    const span = q.open ? Math.PI : 2 * Math.PI, K = 360;
    const scale = (Math.min(s.w, s.h) * 0.43) / (1 / q.m + 1 / q.r);
    const cx = s.w / 2, cy = s.h / 2;
    const curve = (t) => Array.from({ length: K + 1 }, (_, i) => { const [x, y, v] = at(q, (span * i) / K, t); return [cx + x * scale, cy - y * scale, v]; });
    for (let j = 5; j >= 1; j--) {
      ctx.globalAlpha = 0.34 - 0.05 * j; ctx.strokeStyle = c.ink3; ctx.lineWidth = 1.2; ctx.beginPath();
      curve(tau - 0.13 * j).forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    const now = curve(tau);
    ctx.lineWidth = 3.5;
    for (let i = 0; i < K; i++) {
      ctx.strokeStyle = lab.mix(c.c1, c.c2, now[i][2] ** 3); ctx.beginPath(); ctx.moveTo(now[i][0], now[i][1]); ctx.lineTo(now[i + 1][0], now[i + 1][1]); ctx.stroke();
    }
    // Points at the speed of light: local maxima of the speed that reach 1 (cusps, folds and free ends).
    for (let i = 0; i < (q.open ? K + 1 : K); i++) {
      const v = now[i][2], a = q.open ? now[i - 1]?.[2] ?? 0 : now[(i + K - 1) % K][2], b = q.open ? now[i + 1]?.[2] ?? 0 : now[(i + 1) % K][2];
      if (v > 0.9995 && v >= a - 1e-12 && v > b - 1e-12) s.dot(now[i][0], now[i][1], 5, c.c3);
    }
    const len = (at0) => at0.reduce((t, p, i) => (i ? t + Math.hypot(p[0] - at0[i - 1][0], p[1] - at0[i - 1][1]) : 0), 0);
    if (len(now) < 12) s.dot(cx, cy, 5, c.c3);
    s.text(q.open ? 'two free ends' : 'closed loop', 8, 18, { color: c.ink2, size: 12 });

    g.clear();
    const top = Math.max(q.N, q.open ? 5 : 3), slope = q.open ? 1 : 2, unit = q.open ? 1 : 4;
    const p = g.plot({ x: [-1.6 * unit, (top - 0.6) * unit], y: [0, slope * top + 0.5], xlabel: 'α′M²', ylabel: 'spin J in the plane', xticks: 5 });
    p.line([[-unit, 0], [(top + 1) * unit, slope * (top + 2)]], { color: c.ink3, dash: [5, 5], width: 1.5 });
    const pts = [];
    for (let N = 0; N <= top; N++) for (let j = 0; j <= slope * N; j++) pts.push([(N - 1) * unit, j]);
    p.points(pts, { color: c.ink3, r: top > 9 ? 1.8 : 3, ring: false });
    p.points([[q.mass, q.spin]], { color: c.accent, r: 8 });
    g.text(q.open ? 'J = α′M² + 1' : 'J = ½α′M² + 2', p.box.x + 10, p.box.y + 16, { color: c.ink2 });
    rN(q.open ? `N = ${q.N}` : `N = Ñ = ${q.N}`);
    rM(q.mass === 0 ? '0 (massless)' : q.mass);
    rJ(q.spin);
    rQ(q.open ? `${q.kl} of mode ${q.m}` : `${q.kl} left of mode ${q.m}, ${q.kr} right of mode ${q.r}`);
  });
  lab.loop((dt) => { tau = (tau + dt * 0.55) % (2 * Math.PI); });
}
