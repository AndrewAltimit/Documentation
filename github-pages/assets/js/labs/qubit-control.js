// A driven two-level system in the frame rotating with the drive.
// Optical Bloch equations with relaxation T1 (towards |0>) and coherence time T2, integrated with RK4.
// Time is in units of the resonant Rabi period 2 pi / Omega.
const W = 2 * Math.PI;
const deriv = ([u, v, w], d, g1, g2) => [-d * v - g2 * u, d * u - W * w - g2 * v, W * v - g1 * (w - 1)];
function solve(d, T1, T2, tmax, n) {
  let y = [0, 0, 1];
  const h = tmax / n, out = [y], g1 = 1 / T1, g2 = 1 / T2;
  const mv = (a, k, f) => a.map((q, i) => q + f * k[i]);
  for (let i = 0; i < n; i++) {
    const a = deriv(y, d, g1, g2), b = deriv(mv(y, a, h / 2), d, g1, g2), c = deriv(mv(y, b, h / 2), d, g1, g2), e = deriv(mv(y, c, h), d, g1, g2);
    y = y.map((q, j) => q + (h / 6) * (a[j] + 2 * b[j] + 2 * c[j] + e[j]));
    out.push(y);
  }
  return out;
}

export default function (lab) {
  const TM = 4, N = 1200;
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.92, maxHeight: 380, label: 'Path of the Bloch vector during the pulse' });
  const g = lab.canvas({ parent: right, aspect: 0.92, maxHeight: 380, label: 'Probability of the excited state against pulse length' });
  const det = lab.slider({ label: 'Detuning Δ/Ω', min: -3, max: 3, step: 0.05, value: 0, format: (v) => v.toFixed(2) });
  const dur = lab.slider({ label: 'Pulse length (Rabi periods)', min: 0, max: TM, step: 0.01, value: 0.5, format: (v) => v.toFixed(2) });
  const coh = lab.slider({ label: 'T₂ (Rabi periods)', min: 0, max: 3, step: 0.05, value: 3, format: (v) => (v >= 3 ? '∞' : (10 ** v).toFixed(v < 1 ? 1 : 0)) });
  lab.legend([['c1', 'Path so far'], ['accent', 'State when the pulse ends'], ['c2', 'Rotation axis']]);
  const p1 = lab.readout('P(1)'), len = lab.readout('Bloch vector length'), eff = lab.readout('Rotation rate');

  lab.draw(() => {
    const c = lab.colors, d = det.value * W, T2 = coh.value >= 3 ? 1e9 : 10 ** coh.value;
    // T1 = T2 here, so the pure-dephasing part is 1/T2 - 1/(2 T1) = 1/(2 T2).
    const y = solve(d, T2, T2, TM, N), k = Math.round((dur.value / TM) * N);
    const ctx = s.clear(), R = Math.min(s.w, s.h) * 0.37, cx = s.w / 2, cy = s.h / 2;
    const az = 0.55, el = 0.3, ca = Math.cos(az), sa = Math.sin(az), ce = Math.cos(el), se = Math.sin(el);
    const P = ([a, b, z]) => [cx + R * (-sa * a + ca * b), cy - R * (ce * z - se * (ca * a + sa * b)), ce * (ca * a + sa * b) + se * z];
    ctx.fillStyle = c.surface; ctx.beginPath(); ctx.arc(cx, cy, R, 0, 7); ctx.fill(); ctx.lineWidth = 1.3; ctx.strokeStyle = c.line2; ctx.stroke();
    ctx.lineWidth = 1.1;
    for (let i = 0; i < 72; i++) { const a = P([Math.cos(i * W / 72), Math.sin(i * W / 72), 0]), b = P([Math.cos((i + 1) * W / 72), Math.sin((i + 1) * W / 72), 0]); ctx.globalAlpha = a[2] > 0 ? 1 : 0.4; ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); }
    ctx.globalAlpha = 1;
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach((v) => { const a = P(v), b = P(v.map((q) => -q)); ctx.strokeStyle = c.line2; ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); });
    [['|0⟩', [0, 0, 1.14]], ['|1⟩', [0, 0, -1.14]], ['x', [1.18, 0, 0]], ['y', [0, 1.12, 0]]].forEach(([t, v]) => { const p = P(v); s.text(t, p[0], p[1], { align: 'center', base: 'middle', color: c.ink2 }); });
    const m = Math.hypot(1, det.value), ax = [1 / m, 0, det.value / m], a0 = P(ax), a1 = P(ax.map((q) => -q));
    ctx.setLineDash([6, 5]); ctx.lineWidth = 2; ctx.strokeStyle = c.c2; ctx.beginPath(); ctx.moveTo(a0[0], a0[1]); ctx.lineTo(a1[0], a1[1]); ctx.stroke(); ctx.setLineDash([]);
    ctx.strokeStyle = c.c1; ctx.lineWidth = 2;
    for (let i = 4; i <= k; i += 4) { const a = P(y[i - 4]), b = P(y[i]); ctx.globalAlpha = b[2] > 0 ? 0.9 : 0.4; ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); }
    ctx.globalAlpha = 1;
    const e = P(y[k]);
    s.arrow(cx, cy, e[0], e[1], c.accent, 3.5, 12);

    g.clear();
    const p = g.plot({ x: [0, TM], y: [0, 1], xlabel: 'pulse length (Rabi periods)', ylabel: 'P(1) after the pulse' });
    const pts = y.filter((_, i) => i % 4 === 0).map((q, i) => [(i * 4 * TM) / N, (1 - q[2]) / 2]);
    if (det.value) p.line((t) => Math.sin(Math.PI * t) ** 2, { color: c.line2, dash: [4, 4] });
    p.line(pts, { color: c.c1 });
    p.vline(dur.value);
    const pe = (1 - y[k][2]) / 2;
    p.points([[dur.value, pe]], { color: c.accent, r: 7 });
    p1(pe.toFixed(3)); len(Math.hypot(...y[k]).toFixed(3)); eff(`${m.toFixed(2)} Ω`);
  });
}
