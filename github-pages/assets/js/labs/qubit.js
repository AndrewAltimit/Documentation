// One qubit: exact 2x2 unitaries acting on (alpha, beta), drawn on the Bloch sphere.
// Each gate is e^{i g} R_n(angle); animating the angle and g together ends on the
// textbook matrix, so the amplitudes shown include the global phase the sphere hides.
const Q = Math.SQRT1_2;
const GATES = {
  X: [[1, 0, 0], Math.PI, Math.PI / 2], Y: [[0, 1, 0], Math.PI, Math.PI / 2], Z: [[0, 0, 1], Math.PI, Math.PI / 2],
  H: [[Q, 0, Q], Math.PI, Math.PI / 2], S: [[0, 0, 1], Math.PI / 2, Math.PI / 4], T: [[0, 0, 1], Math.PI / 4, Math.PI / 8],
};
const mul = ([a, b], [c, d]) => [a * c - b * d, a * d + b * c];
const add = (u, v) => [u[0] + v[0], u[1] + v[1]];
const abs2 = ([a, b]) => a * a + b * b;

/** e^{i g} exp(-i t n.sigma / 2) applied to [alpha, beta]. */
function rotate([a, b], [x, y, z], t, g) {
  const c = Math.cos(t / 2), s = Math.sin(t / 2), ph = [Math.cos(g), Math.sin(g)];
  const u = [[c, -s * z], [-s * y, -s * x], [s * y, -s * x], [c, s * z]];
  return [mul(ph, add(mul(u[0], a), mul(u[1], b))), mul(ph, add(mul(u[2], a), mul(u[3], b)))];
}
function bloch([a, b]) {
  const o = mul([a[0], -a[1]], b);
  return [2 * o[0], 2 * o[1], abs2(a) - abs2(b)];
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.95, maxHeight: 400, drag: true, label: 'Bloch sphere with the current state vector; drag to turn the view' });
  const g = lab.canvas({ parent: right, aspect: 0.95, maxHeight: 400, label: 'The two complex amplitudes as arrows, with measurement probabilities' });
  let state, trail, axis = null, seq, anim = null, az = 0.5, el = 0.33, grab;
  const set = (a, b, names) => { state = [a, b]; trail = [bloch(state)]; axis = null; anim = null; seq = names; };
  // Open on T H |0>: a superposition with a visible relative phase.
  const opening = () => { set([1, 0], [0, 0], []); ['H', 'T'].forEach((k) => step(k, 1)); };
  function step(k, frac, from = state) {
    const [n, t, ph] = GATES[k];
    for (let i = 1; i <= 24; i++) trail.push(bloch(rotate(from, n, (t * frac * i) / 24, 0)));
    state = rotate(from, n, t * frac, ph * frac); axis = n; seq.push(k);
  }
  function finish() { if (anim) { state = rotate(anim.from, ...anim.g); anim = null; } }
  function apply(k) {
    finish();
    if (seq.length > 9) { seq = seq.slice(-9); }
    if (trail.length > 240) trail = trail.slice(-160);
    if (lab.reducedMotion) { step(k, 1); return; }
    seq.push(k); axis = GATES[k][0];
    const me = (anim = { from: state, g: GATES[k], t0: performance.now() });
    const tick = (now) => {
      if (anim !== me) return;
      const f = Math.min((now - me.t0) / 550, 1), e = f * f * (3 - 2 * f);
      state = rotate(me.from, me.g[0], me.g[1] * e, me.g[2] * e);
      trail.push(bloch(state));
      if (f >= 1) anim = null; else requestAnimationFrame(tick);
      lab.redraw();
    };
    requestAnimationFrame(tick);
  }
  opening();

  s.pointer({ onDown(x, y) { grab = [x, y, az, el]; }, onMove(x, y) { az = grab[2] - (x - grab[0]) * 0.01; el = lab.clamp(grab[3] + (y - grab[1]) * 0.01, -1.4, 1.4); } });
  Object.keys(GATES).forEach((k) => lab.button(k, () => apply(k)));
  lab.button('Measure', () => { finish(); const one = Math.random() < abs2(state[1]); set(one ? [0, 0] : [1, 0], one ? [1, 0] : [0, 0], [`measured ${one ? 1 : 0}`]); }, { primary: true });
  lab.button('Reset to |0⟩', () => set([1, 0], [0, 0], []));
  const hist = lab.readout('Applied'), ang = lab.readout('Bloch vector');

  function phasor(cx, cy, r, amp, col, name) {
    const c = lab.colors, ctx = g.ctx;
    ctx.lineWidth = 1.2; ctx.strokeStyle = c.line2;
    ctx.beginPath(); ctx.arc(cx, cy, r, 0, 7); ctx.stroke();
    ctx.strokeStyle = c.grid; ctx.beginPath(); ctx.moveTo(cx - r, cy); ctx.lineTo(cx + r, cy); ctx.moveTo(cx, cy - r); ctx.lineTo(cx, cy + r); ctx.stroke();
    const m = Math.sqrt(abs2(amp));
    if (m > 0.01) g.arrow(cx, cy, cx + r * amp[0], cy - r * amp[1], col, 3, 10);
    g.text(name, cx, cy - r - 10, { align: 'center', weight: 650 });
    const sg = (v) => (Math.abs(v) < 0.0005 ? 0 : v);
    g.text(`${sg(amp[0]).toFixed(2)} ${sg(amp[1]) < 0 ? '−' : '+'} ${Math.abs(sg(amp[1])).toFixed(2)}i`.replace(/^-/, '−'), cx, cy + r + 19, { align: 'center', color: c.ink2 });
  }

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear();
    const R = Math.min(s.w, s.h) * 0.37, cx = s.w / 2, cy = s.h / 2;
    const ca = Math.cos(az), sa = Math.sin(az), ce = Math.cos(el), se = Math.sin(el);
    // viewer direction is (ca ce, sa ce, se); returns screen x, y and depth
    const P = ([x, y, z]) => [cx + R * (-sa * x + ca * y), cy - R * (ce * z - se * (ca * x + sa * y)), ce * (ca * x + sa * y) + se * z];
    ctx.fillStyle = c.surface; ctx.beginPath(); ctx.arc(cx, cy, R, 0, 7); ctx.fill();
    ctx.lineWidth = 1.3; ctx.strokeStyle = c.line2; ctx.stroke();
    const curve = (fn) => {
      for (let i = 0; i < 72; i++) {
        const a = P(fn((i * Math.PI) / 36)), b = P(fn(((i + 1) * Math.PI) / 36));
        ctx.globalAlpha = a[2] > 0 ? 1 : 0.35; ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
      }
      ctx.globalAlpha = 1;
    };
    ctx.lineWidth = 1.2;
    curve((t) => [Math.cos(t), Math.sin(t), 0]);
    curve((t) => [Math.sin(t), 0, Math.cos(t)]);
    ctx.lineWidth = 1; ctx.strokeStyle = c.ink3;
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach((v) => { const a = P(v), b = P(v.map((q) => -q)); ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); });
    [['|0⟩', [0, 0, 1]], ['|1⟩', [0, 0, -1]], ['|+⟩', [1, 0, 0]], ['|−⟩', [-1, 0, 0]], ['|+i⟩', [0, 1, 0]], ['|−i⟩', [0, -1, 0]]].forEach(([t, v]) => {
      const p = P(v.map((q) => q * 1.16)); s.text(t, p[0], p[1], { align: 'center', base: 'middle', color: p[2] < -0.05 ? c.ink3 : c.ink });
    });
    if (axis) {
      const a = P(axis.map((q) => q * 1.02)), b = P(axis.map((q) => -q * 1.02));
      ctx.setLineDash([6, 5]); ctx.lineWidth = 2; ctx.strokeStyle = c.c2; ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); ctx.setLineDash([]);
    }
    ctx.strokeStyle = c.c1; ctx.lineWidth = 2;
    trail.forEach((q, i) => { if (!i) return; const a = P(trail[i - 1]), b = P(q); ctx.globalAlpha = (0.15 + (0.6 * i) / trail.length) * (b[2] > 0 ? 1 : 0.45); ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); });
    ctx.globalAlpha = 1;
    const v = bloch(state), e = P(v);
    s.arrow(cx, cy, e[0], e[1], c.accent, 3.5, 12);

    g.clear();
    const r = Math.min(g.w * 0.19, g.h * 0.21), y0 = r + 34, p0 = abs2(state[0]);
    phasor(g.w * 0.26, y0, r, state[0], c.c1, 'amplitude of |0⟩');
    phasor(g.w * 0.74, y0, r, state[1], c.c3, 'amplitude of |1⟩');
    const x0 = 46, w = g.w - x0 - 54, by = y0 + r + 58, bh = Math.min(30, (g.h - by - 20) / 2.6);
    g.text('Probability if measured now', 8, by - 12, { color: c.ink2 });
    [[p0, c.c1, '|0⟩'], [1 - p0, c.c3, '|1⟩']].forEach(([p, col, t], i) => {
      const y = by + i * bh * 1.35;
      g.text(t, 10, y + bh / 2, { base: 'middle' });
      g.ctx.fillStyle = c.surface; g.ctx.fillRect(x0, y, w, bh);
      g.ctx.fillStyle = col; g.ctx.fillRect(x0, y, w * p, bh);
      g.text(`${(100 * p).toFixed(0)}%`, x0 + w + 8, y + bh / 2, { base: 'middle', weight: 650 });
    });
    hist(seq.length ? seq.join(' → ') : 'nothing yet');
    ang(`(${v.map((q) => (Math.abs(q) < 0.005 ? 0 : q).toFixed(2).replace('-', '−')).join(', ')})`);
  });
}
