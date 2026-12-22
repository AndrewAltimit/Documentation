// Point addition on y^2 = x^3 + ax + b, over the reals and over a prime field F_p.
// Both sides use the same chord-and-tangent formulas; only the meaning of "divide" changes.
const mod = (n, p) => ((n % p) + p) % p;
export function inv(n, p) { let [a, b, u, v] = [mod(n, p), p, 1, 0]; while (b) { const q = Math.floor(a / b); [a, b, u, v] = [b, a - q * b, v, u - q * v]; } return mod(u, p); }
/** Add points over F_p. A point is [x, y]; null is the point at infinity O. Returns [sum, slope]. */
export function addP(P, Q, a, p) {
  if (!P) return [Q, null];
  if (!Q) return [P, null];
  const [x1, y1] = P, [x2, y2] = Q;
  if (x1 === x2 && mod(y1 + y2, p) === 0) return [null, null];
  const m = x1 === x2 ? mod(mod(3 * x1 * x1 + a, p) * inv(2 * y1, p), p) : mod(mod(y2 - y1, p) * inv(x2 - x1, p), p);
  const x = mod(m * m - x1 - x2, p);
  return [[x, mod(m * (x1 - x) - y1, p)], m];
}
/** The same over the reals; nearly vertical chords count as vertical. */
export function addR(P, Q, a) {
  if (!P) return [Q, null];
  if (!Q) return [P, null];
  const [x1, y1] = P, [x2, y2] = Q, same = Math.abs(x1 - x2) < 1e-9;
  if (same && Math.abs(y1 + y2) < 1e-9) return [null, null];
  const m = same ? (3 * x1 * x1 + a) / (2 * y1) : (y2 - y1) / (x2 - x1);
  const x = m * m - x1 - x2;
  return [[x, m * (x1 - x) - y1], m];
}
export const curveP = (a, b, p) => { const out = []; for (let x = 0; x < p; x++) for (let y = 0; y < p; y++) if (mod(y * y - x * x * x - a * x - b, p) === 0) out.push([x, y]); return out; };
const CURVES = [[-3, 3], [-4, 1], [0, 7]];
const name = ([a, b]) => `y² = x³${a ? ` ${a < 0 ? '−' : '+'} ${Math.abs(a)}x` : ''} + ${b}`;

export default function (lab) {
  const [lv, rv] = lab.row(2);
  const L = lab.canvas({ parent: lv, aspect: 0.98, minHeight: 320, maxHeight: 440, drag: true, label: 'The curve over the real numbers, with P, Q and their sum' });
  const R = lab.canvas({ parent: rv, aspect: 0.98, minHeight: 320, maxHeight: 440, drag: true, label: 'The points of the same curve over a small prime field' });
  const cur = lab.select({ label: 'Curve', options: CURVES.map((c, i) => [i, name(c)]), value: 0, onChange: reset });
  const prime = lab.select({ label: 'Prime p', options: [17, 61, 97], value: 17, onChange: reset });
  const mode = lab.select({ label: 'Show', options: [['add', 'P + Q'], ['mul', 'multiples of P']], value: 'add' });
  const k = lab.slider({ label: 'k (for multiples)', min: 1, max: 40, step: 1, value: 8, format: String, onInput: () => { mode.value = 'mul'; } });
  const r1 = lab.readout('Real sum');
  const r2 = lab.readout('Field sum');
  const r3 = lab.readout('Group size');
  const r4 = lab.readout('Order of P');
  lab.legend([['c1', 'P'], ['c2', 'Q'], ['c3', 'line through P and Q'], ['accent', 'result']]);
  const f = (x) => { const [a, b] = CURVES[+cur.value]; return x * x * x + a * x + b; };
  const X = [-3.2, 5], Y = [-9, 9];
  let real = [], pts = [], Pr, Qr, Pp, Qp, order, axL, axR, grab = null;

  function reset() {
    const [a, b] = CURVES[+cur.value], p = +prime.value;
    // Branches of the real curve, with the roots of the cubic found by bisection so the ends meet the axis.
    real = [];
    let seg = null;
    for (let i = 0; i <= 1640; i++) {
      const x = X[0] + i * 0.005, on = f(x) >= 0;
      if (on !== !!seg) { let lo = x - 0.005, hi = x; for (let j = 0; j < 40; j++) { const m = (lo + hi) / 2; if ((f(m) >= 0) === on) hi = m; else lo = m; } if (on) real.push((seg = [[hi, 0]])); else { seg.push([lo, 0]); seg = null; } }
      if (on) seg.push([x, Math.sqrt(f(x))]);
    }
    pts = curveP(a, b, p);
    Pr = near(-1.5, 2); Qr = near(0.4, 1.4);
    if (+cur.value === 2) { Pr = near(-1.6, 2); Qr = near(0.6, 3); }
    // Start from a point of the largest order available.
    let best = 0;
    for (const q of pts) { let n = 1, S = q; while (S) { S = addP(S, q, a, p)[0]; n++; } if (n > best) { best = n; Pp = q; } }
    Qp = pts.find((q) => q[0] > Pp[0] + 2 && q[1] !== Pp[1] && q[1]) || pts[pts.length - 1];
    orderOf();
  }
  function orderOf() { const [a] = CURVES[+cur.value], p = +prime.value; order = 1; for (let S = Pp; S; order++) S = addP(S, Pp, a, p)[0]; k.input.max = order; k.value = Math.min(k.value, order); }
  function near(x, y) { let best, d = Infinity; for (const seg of real) for (const [u, v] of seg) for (const s of [1, -1]) { const e = (u - x) ** 2 + ((s * v - y) * 0.45) ** 2; if (e < d) { d = e; best = [u, s * v]; } } return best; }
  const nearP = (x, y) => pts.reduce((m, q) => (Math.hypot(q[0] - x, q[1] - y) < Math.hypot(m[0] - x, m[1] - y) ? q : m));
  const pick = (ax, x, y, P, Q) => { const d = (q) => Math.hypot(ax.X(q[0]) - x, ax.Y(q[1]) - y); return mode.value === 'mul' || d(P) <= d(Q) ? 'P' : 'Q'; };
  L.pointer({
    onDown: (x, y) => { grab = pick(axL, x, y, Pr, Qr); moveL(x, y); }, onMove: moveL,
  });
  function moveL(x, y) { const q = near(axL.invX(x), axL.invY(y)); if (grab === 'P') Pr = q; else Qr = q; }
  R.pointer({ onDown: (x, y) => { grab = pick(axR, x, y, Pp, Qp); moveR(x, y); }, onMove: moveR });
  function moveR(x, y) { const q = nearP(axR.invX(x), axR.invY(y)); if (grab === 'P') { Pp = q; orderOf(); } else Qp = q; }
  reset();

  const tag = (s, ax, q, text, color, r = 6) => {
    const x = ax.X(q[0]), y = ax.Y(q[1]), b = ax.box, off = y < b.y - 2 || y > b.y + b.h + 2 || x > b.x + b.w + 2;
    if (off) return false;
    s.dot(x, y, r, color);
    const right = x > b.x + b.w - 52;
    s.text(text, x + (right ? -10 : 10), y + (y < b.y + 22 ? 16 : -9), { weight: 650, size: 14, align: right ? 'right' : 'left' });
    return true;
  };

  lab.draw(() => {
    const c = lab.colors, [a] = CURVES[+cur.value], p = +prime.value, mul = mode.value === 'mul';
    L.clear();
    axL = L.plot({ x: X, y: Y, ylabel: 'over the real numbers' });
    for (const seg of real) { axL.line(seg, { color: c.ink2 }); axL.line(seg.map(([x, y]) => [x, -y]), { color: c.ink2 }); }
    let S, m;
    if (!mul) {
      const Q = Math.abs(Pr[0] - Qr[0]) < 0.004 && Pr[1] * Qr[1] > 0 ? Pr : Qr; // on top of each other: use the tangent
      [S, m] = addR(Pr, Q, a);
      if (S) {
        axL.line((x) => Pr[1] + m * (x - Pr[0]), { color: c.c3 });
        axL.line([[S[0], -S[1]], S], { color: c.c3, dash: [5, 5] });
        axL.points([[S[0], -S[1]]], { color: c.c3, r: 4 });
      } else axL.vline(Pr[0], { color: c.c3, dash: [] });
      tag(L, axL, Qr, 'Q', c.c2);
      if (S && !tag(L, axL, S, 'P + Q', c.accent, 7)) L.text('P + Q is off this plot', axL.box.x + axL.box.w - 6, axL.box.y + 16, { align: 'right', color: c.ink2 });
    } else {
      const seq = [Pr];
      for (let i = 1; i < k.value; i++) seq.push(addR(seq[i - 1], Pr, a)[0]);
      S = seq[seq.length - 1];
      axL.points(seq.slice(0, -1).filter(Boolean), { color: c.ink3, r: 3.5 });
      if (S && !tag(L, axL, S, `${k.value}P`, c.accent, 7)) L.text(`${k.value}P is off this plot`, axL.box.x + axL.box.w - 6, axL.box.y + 16, { align: 'right', color: c.ink2 });
    }
    if (!mul || k.value > 1) tag(L, axL, Pr, 'P', c.c1);
    r1(S ? `(${S.map((v) => (Math.abs(v) < 5e-3 ? '0' : Math.abs(v) >= 1000 ? v.toExponential(1) : v.toFixed(2)).replace('-', '−')).join(', ')})` : 'O (infinity)');

    const ctx = R.clear();
    const tk = lab.ticks(0, p - 1, 5);
    axR = R.plot({ x: [-0.6, p - 0.4], y: [-0.6, p - 0.4], xticks: tk, yticks: tk, grid: p > 20, ylabel: `modulo ${p}` });
    ctx.strokeStyle = c.line2; ctx.lineWidth = 1.2; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(axR.X(-0.6), axR.Y(p / 2)); ctx.lineTo(axR.X(p - 0.4), axR.Y(p / 2)); ctx.stroke(); ctx.setLineDash([]);
    const rad = p < 20 ? 4 : 2.6;
    axR.points(pts, { color: c.ink2, r: rad, ring: false });
    let T, lam = null;
    if (!mul) {
      [T, lam] = addP(Pp, Qp, a, p);
      // The "line" mod p: every (x, y) with y = lam (x - x1) + y1.
      const line = Array.from({ length: p }, (_, i) => (lam === null ? [Pp[0], i] : [i, mod(lam * (i - Pp[0]) + Pp[1], p)]));
      ctx.strokeStyle = c.c3; ctx.lineWidth = 1.6;
      for (const q of line) { ctx.beginPath(); ctx.arc(axR.X(q[0]), axR.Y(q[1]), rad + 2.5, 0, 7); ctx.stroke(); }
      if (T) axR.line([[T[0], mod(-T[1], p)], T], { color: c.c3, dash: [5, 5] });
      tag(R, axR, Qp, Qp === Pp ? '' : 'Q', c.c2);
      if (T) tag(R, axR, T, 'P + Q', c.accent, 7);
      r2(T ? `(${T.join(', ')}), slope ${lam}` : 'O (infinity)');
    } else {
      const seq = [Pp];
      for (let i = 1; i < k.value; i++) seq.push(addP(seq[i - 1], Pp, a, p)[0]);
      T = seq[seq.length - 1];
      axR.line(seq.filter(Boolean), { color: c.c3, width: 1.2 });
      axR.points(seq.filter(Boolean), { color: c.c3, r: rad + 1, ring: false });
      if (T) tag(R, axR, T, `${k.value}P`, c.accent, 7);
      r2(T ? `${k.value}P = (${T.join(', ')})` : `${k.value}P = O (infinity)`);
    }
    if (!mul || k.value > 1) tag(R, axR, Pp, 'P', c.c1);
    r3(`${pts.length + 1} (with O)`);
    r4(order);
  });
}
