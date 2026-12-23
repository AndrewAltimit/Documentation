// Minkowski diagrams of the same events in two inertial frames, S and S'.
// The frames share the event A as origin; S' moves at velocity beta (in units of c) along x.
//   ct' = g (ct - b x),   x' = g (x - b ct),   g = 1 / sqrt(1 - b^2)
// Units: x in light-years, ct in light-years (so t in years).
const R = 6; // half-width of each diagram
const TOP = 26; // strip above each diagram for its title
const boost = ([x, t], b) => { const g = 1 / Math.sqrt(1 - b * b); return [g * (x - b * t), g * (t - b * x)]; };
const sgn = (v) => `${v < 0 ? '−' : ''}${Math.abs(v).toFixed(2)}`;

export default function (lab) {
  const [left, right] = lab.row(2);
  const opt = { aspect: 1.08, minHeight: 300, maxHeight: 460, drag: true };
  const P = lab.canvas({ ...opt, parent: left, label: 'Spacetime diagram in frame S, with the tilted axes of the moving frame' });
  const Q = lab.canvas({ ...opt, parent: right, label: 'The same events drawn in the moving frame, whose axes are now at right angles' });
  const beta = lab.slider({ label: 'Velocity of S′, v/c', min: -0.8, max: 0.8, step: 0.01, value: 0.6, format: (v) => sgn(v) });
  const scene = lab.select({ label: 'Show', options: [['events', 'Two events'], ['clock', 'A moving clock'], ['rod', 'A moving rod']], value: 'events' });
  const hyper = lab.toggle({ label: 'Invariant hyperbolas', value: true });
  lab.legend([['ink2', 'Axes of S'], ['c1', 'Axes of S′'], ['c4', 'Light from A']]);
  const outs = [lab.readout('γ'), lab.readout('A to B'), lab.readout('A to C')];
  const heads = outs.map((_, i) => lab.figure.querySelectorAll('.lab__readouts > span')[i].firstChild);
  const say = (i, head, value) => { if (heads[i].nodeValue !== head) heads[i].nodeValue = head; outs[i](value); };
  const ev = { B: [2, 4], C: [3.6, 1.2] };

  const view = (s) => { const k = Math.min(s.w, s.h - TOP) / (2 * R), cy = (s.h + TOP) / 2; return { k, cy, X: (x) => s.w / 2 + k * x, Y: (t) => cy - k * t }; };

  // One diagram. `mine` maps S coordinates into the frame being drawn.
  function diagram(s, primed) {
    const c = lab.colors, ctx = s.clear(), v = view(s), b = beta.value;
    const mine = primed ? (p) => boost(p, b) : (p) => p;
    const fromPrimed = (p) => mine(boost(p, -b)); // S' coordinates -> drawing
    const seg = (p, q, color, width = 2, dash = []) => { ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash); ctx.beginPath(); ctx.moveTo(v.X(p[0]), v.Y(p[1])); ctx.lineTo(v.X(q[0]), v.Y(q[1])); ctx.stroke(); ctx.setLineDash([]); };
    // Light cone of A: |ct| > |x|
    ctx.fillStyle = c.c4;
    ctx.globalAlpha = 0.1;
    for (const d of [1, -1]) { ctx.beginPath(); ctx.moveTo(v.X(0), v.Y(0)); ctx.lineTo(v.X(-2 * R), v.Y(2 * R * d)); ctx.lineTo(v.X(2 * R), v.Y(2 * R * d)); ctx.fill(); }
    ctx.globalAlpha = 1;
    // Unit grid of S', which is square in its own diagram and sheared in the other.
    ctx.globalAlpha = 0.22;
    for (let i = -12; i <= 12; i++) {
      seg(fromPrimed([i, -30]), fromPrimed([i, 30]), c.c1, 1);
      seg(fromPrimed([-30, i]), fromPrimed([30, i]), c.c1, 1);
    }
    ctx.globalAlpha = 1;
    seg([-9, -9], [9, 9], c.c4, 1.8); seg([-9, 9], [9, -9], c.c4, 1.8);
    seg(mine([0, -30]), mine([0, 30]), c.ink2, 1.6); seg(mine([-30, 0]), mine([30, 0]), c.ink2, 1.6);
    seg(fromPrimed([0, -30]), fromPrimed([0, 30]), c.c1, 2.2); seg(fromPrimed([-30, 0]), fromPrimed([30, 0]), c.c1, 2.2);
    // Axis names, placed where each axis leaves the frame.
    const name = (dir, text, color, dy) => {
      const m = (R - 0.45) / Math.max(Math.abs(dir[0]), Math.abs(dir[1]));
      const vertical = Math.abs(dir[1]) > Math.abs(dir[0]);
      const side = primed === (color === c.c1) ? 1 : -1;
      const flip = dir[vertical ? 0 : 1] >= 0 ? 1 : -1;
      if (vertical) s.text(text, v.X(dir[0] * m) + 8 * flip * (side > 0 && b ? -side : 1), v.Y(dir[1] * m) + 4, { color, weight: 650, align: flip * (side > 0 && b ? -side : 1) > 0 ? 'left' : 'right' });
      else s.text(text, v.X(dir[0] * m), v.Y(dir[1] * m) + dy, { color, weight: 650, align: 'center' });
    };
    name(mine([0, 1]), 'ct', c.ink2, 0); name(mine([1, 0]), 'x', c.ink2, b * (primed ? -1 : 1) >= 0 ? 18 : -9);
    name(fromPrimed([0, 1]), 'ct′', c.c1, 0); name(fromPrimed([1, 0]), 'x′', c.c1, b * (primed ? -1 : 1) >= 0 ? -9 : 18);
    return { c, ctx, v, mine, fromPrimed, seg };
  }

  // The set of events at a fixed interval from A, through p. It is the same curve in every frame.
  function hyperbola(d, p, color) {
    const s2 = p[0] * p[0] - p[1] * p[1], { ctx, v } = d;
    if (!hyper.value || Math.abs(s2) < 0.02) return;
    ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.setLineDash([2, 5]); ctx.beginPath();
    for (let u = -3.5; u <= 3.5; u += 0.05) {
      const r = Math.sqrt(Math.abs(s2)), a = r * Math.sinh(u), h = r * Math.cosh(u);
      const q = s2 < 0 ? [a, Math.sign(p[1]) * h] : [Math.sign(p[0]) * h, a];
      if (u === -3.5) ctx.moveTo(v.X(q[0]), v.Y(q[1])); else ctx.lineTo(v.X(q[0]), v.Y(q[1]));
    }
    ctx.stroke(); ctx.setLineDash([]);
  }
  function mark(s, d, p, name, color) {
    const m = R - 0.25, q = [lab.clamp(p[0], -m, m), lab.clamp(p[1], -m, m)];
    const off = q[0] !== p[0] || q[1] !== p[1];
    const x = d.v.X(q[0]), y = d.v.Y(q[1]);
    if (off) { const a = Math.atan2(-(p[1] - q[1]), p[0] - q[0]); s.arrow(x - 16 * Math.cos(a), y - 16 * Math.sin(a), x, y, color, 2.5, 10); } else s.dot(x, y, 7, color);
    s.text(name, x + (q[0] > m - 0.8 ? -12 : 12), y - 9, { color: d.c.ink, weight: 650, size: 15, align: q[0] > m - 0.8 ? 'right' : 'left' });
  }

  const drawings = {
    events(s, d, primed) {
      const { c, seg, mine, fromPrimed } = d;
      const cols = { B: c.c2, C: c.c3 };
      for (const n of ['B', 'C']) {
        const p = ev[n], q = boost(p, beta.value);
        hyperbola(d, mine(p), cols[n]);
        // Read the time of the event on both time axes.
        seg(mine(p), mine([0, p[1]]), c.ink3, 1.4, [5, 4]);
        seg(fromPrimed(q), fromPrimed([0, q[1]]), c.c1, 1.6, [5, 4]);
      }
      for (const n of ['B', 'C']) mark(s, d, mine(ev[n]), n, cols[n]);
      mark(s, d, [0, 0], 'A', c.ink);
    },
    clock(s, d) {
      const { c, seg, mine, fromPrimed } = d;
      const g = 1 / Math.sqrt(1 - beta.value ** 2);
      for (let i = 1; i <= 5; i++) hyperbola(d, [0, i], c.ink3);
      seg(mine([0, 3 * g]), fromPrimed([0, 3]), c.ink2, 2, [6, 4]);
      seg(fromPrimed([0, 3]), mine([0, 3 / g]), c.c1, 2, [6, 4]);
      for (let i = 0; i <= 6; i++) {
        for (const [p, col, a] of [[mine([0, i]), c.ink2, -1], [fromPrimed([0, i]), c.c1, 1]]) {
          if (Math.abs(p[1]) > R - 0.3 || Math.abs(p[0]) > R - 0.3) continue;
          s.dot(d.v.X(p[0]), d.v.Y(p[1]), 5, col);
          const right = beta.value >= 0 ? a : -a;
          if (i) s.text(String(i), d.v.X(p[0]) + 10 * right, d.v.Y(p[1]) + 4, { size: 12, color: col, align: right > 0 ? 'left' : 'right' });
        }
      }
    },
    rod(s, d, primed) {
      const { c, ctx, v, seg, fromPrimed } = d;
      const g = 1 / Math.sqrt(1 - beta.value ** 2), L0 = 3;
      ctx.fillStyle = c.c2; ctx.globalAlpha = 0.16; ctx.beginPath();
      [[0, -30], [0, 30], [L0, 30], [L0, -30]].map(fromPrimed).forEach((p, i) => (i ? ctx.lineTo(v.X(p[0]), v.Y(p[1])) : ctx.moveTo(v.X(p[0]), v.Y(p[1]))));
      ctx.fill(); ctx.globalAlpha = 1;
      for (const x of [0, L0]) seg(fromPrimed([x, -30]), fromPrimed([x, 30]), c.c2, 2);
      // Ends located at one instant of S (t = 0), and at one instant of S' (t' = 0).
      seg(d.mine([0, 0]), d.mine([L0 / g, 0]), c.ink, 5);
      seg([0, 0], fromPrimed([L0, 0]), c.c1, 5);
      for (const p of [d.mine([L0 / g, 0]), fromPrimed([L0, 0]), [0, 0]]) s.dot(v.X(p[0]), v.Y(p[1]), 5, c.ink);
      if (!primed) s.text('rod', v.X(L0 * 0.5 / g - 3.4 * beta.value), v.Y(-3.4), { align: 'center', color: c.ink2 });
    },
  };

  const kind = (s2) => (Math.abs(s2) < 0.05 ? 'lightlike' : s2 < 0 ? `timelike, τ = ${Math.sqrt(-s2).toFixed(2)} yr` : `spacelike, ${Math.sqrt(s2).toFixed(2)} ly`);
  lab.draw(() => {
    const b = beta.value, g = 1 / Math.sqrt(1 - b * b);
    for (const [s, primed] of [[P, false], [Q, true]]) {
      const d = diagram(s, primed);
      drawings[scene.value](s, d, primed);
      d.ctx.clearRect(0, 0, s.w, TOP);
      s.text(primed ? 'As measured in S′' : 'As measured in S', 0, 16, { weight: 650, color: d.c.ink });
    }
    outs[0](g.toFixed(3));
    if (scene.value === 'events') {
      ['B', 'C'].forEach((n, i) => {
        const [x, t] = ev[n];
        say(i + 1, `A to ${n}`, `t = ${sgn(t)}, t′ = ${sgn(boost(ev[n], b)[1])} yr; ${kind(x * x - t * t)}`);
      });
    } else if (scene.value === 'clock') {
      say(1, 'S: when the moving clock reads 3, the S clock reads', (3 * g).toFixed(2));
      say(2, 'S′: when the moving clock reads 3, the S clock reads', (3 / g).toFixed(2));
    } else {
      say(1, 'Length in S′ (at rest)', '3.00 ly');
      say(2, 'Length in S', `${(3 / g).toFixed(2)} ly`);
    }
  });

  let held = null;
  for (const [s, primed] of [[P, false], [Q, true]]) {
    const at = (px, py) => { const v = view(s); return [(px - s.w / 2) / v.k, (v.cy - py) / v.k]; };
    s.pointer({
      onDown(px, py, e) {
        if (scene.value !== 'events') return false;
        const v = view(s);
        const d = ['B', 'C'].map((n) => { const q = primed ? boost(ev[n], beta.value) : ev[n]; return Math.hypot(v.X(q[0]) - px, v.Y(q[1]) - py); });
        const i = d[0] < d[1] ? 0 : 1;
        if (d[i] > 34) return false;
        held = 'BC'[i]; e?.preventDefault?.();
        return true;
      },
      onMove(px, py) {
        let p = at(px, py).map((q) => lab.clamp(q, -R + 0.4, R - 0.4));
        if (primed) p = boost(p, -beta.value).map((q) => lab.clamp(q, -R + 0.4, R - 0.4));
        ev[held] = p.map((q) => Math.round(q * 20) / 20);
      },
      onUp() { held = null; },
    });
  }
}
