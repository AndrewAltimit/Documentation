// Normal modes of the diatomic chain: masses M1 (light) and M2 (heavy), equal springs C, cell length a.
// Frequencies are in units of sqrt(C/M1). The motion shown is the exact eigenvector of the 2x2 dynamical matrix:
//   (2 - w^2) u1 = 2 cos(ka/2) u2,   (2 - M w^2) u2 = 2 cos(ka/2) u1,   with M = M2/M1.
function mode(ka, M, optical) {
  const S = 1 + 1 / M, s2 = Math.sin(ka / 2) ** 2;
  const hi = S + Math.sqrt(Math.max(S * S - (4 * s2) / M, 0));
  const w2 = optical ? hi : (4 * s2) / M / hi; // product of roots, stable near k = 0
  const c = 2 * Math.cos(ka / 2);
  const A = [c, 2 - w2], B = [2 - M * w2, c]; // same direction, except where one degenerates
  let v = Math.hypot(...A) > Math.hypot(...B) ? A : B;
  if (Math.hypot(...v) < 1e-6) v = optical ? [1, 0] : [0, 1];
  const n = Math.max(Math.abs(v[0]), Math.abs(v[1]));
  const sg = v[optical ? 0 : 1] < 0 ? -1 : 1;
  return { w: Math.sqrt(w2), u: [(sg * v[0]) / n, (sg * v[1]) / n] };
}

export default function (lab) {
  const chain = lab.canvas({ height: 170, label: 'Chain of alternating light and heavy atoms vibrating in the selected normal mode' });
  const disp = lab.canvas({ aspect: 0.42, minHeight: 250, maxHeight: 340, drag: true, label: 'Acoustic and optical branches of frequency against wavevector, with the selected mode marked' });
  const k = lab.slider({ label: 'Wavevector ka / π', min: 0, max: 1, step: 0.01, value: 0.25, format: (v) => v.toFixed(2) });
  const ratio = lab.slider({ label: 'Mass ratio M₂ / M₁', min: 1, max: 5, step: 0.1, value: 2, format: (v) => v.toFixed(1) });
  const branch = lab.select({ label: 'Branch', options: [['ac', 'Acoustic'], ['op', 'Optical']], value: 'ac' });
  const dir = lab.select({ label: 'Motion', options: [['t', 'Transverse'], ['l', 'Longitudinal']], value: 't' });
  lab.legend([['c1', 'Light atoms, mass M₁'], ['c2', 'Heavy atoms, mass M₂']]);
  const freq = lab.readout('Frequency'), vg = lab.readout('Group velocity / sound speed'), amp = lab.readout('Amplitude light : heavy');
  let phase = 0, plot = null;

  const pick = (x, y) => {
    if (!plot) return;
    k.value = lab.clamp(Math.abs(plot.invX(x)), 0, 1);
    const M = ratio.value, ka = Math.PI * k.value, target = plot.invY(y);
    branch.value = Math.abs(mode(ka, M, true).w - target) < Math.abs(mode(ka, M, false).w - target) ? 'op' : 'ac';
  };
  disp.pointer({ sideways: true, onDown: pick, onMove: pick });

  lab.draw(() => {
    const c = lab.colors, M = ratio.value, ka = Math.PI * k.value, opt = branch.value === 'op';
    const m = mode(ka, M, opt);
    // ---- atoms: cell j sits at x = j a, the heavy atom at (j + 1/2) a
    const ctx = chain.clear(), cells = chain.w > 560 ? 12 : 7, a = chain.w / cells, y0 = 88, tr = dir.value === 't';
    const A = tr ? 36 : a * 0.17;
    const at = (n) => { // n counts atoms; even = light
      const x = n / 2, u = m.u[n & 1] * Math.cos(ka * x - phase);
      return tr ? [(x + 0.25) * a, y0 - A * u] : [(x + 0.25) * a + A * u, y0];
    };
    const wave = (i) => Array.from({ length: 161 }, (_, q) => { const x = -1 + ((cells + 2) * q) / 160; return [(x + 0.25) * a, y0 - A * m.u[i] * Math.cos(ka * x - phase)]; });
    chain.text(opt ? 'Optical branch' : 'Acoustic branch', 4, 16, { weight: 650 });
    chain.text(ka < 1e-9 ? 'infinite wavelength' : `wavelength ${(2 / k.value).toFixed(k.value > 0.2 ? 1 : 0)} a`, chain.w - 4, 16, { color: c.ink2, align: 'right' });
    if (tr) [0, 1].forEach((i) => { ctx.strokeStyle = i ? c.c2 : c.c1; ctx.globalAlpha = 0.45; ctx.lineWidth = 1.3; ctx.setLineDash([4, 4]); ctx.beginPath(); wave(i).forEach((p, q) => (q ? ctx.lineTo(...p) : ctx.moveTo(...p))); ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1; });
    ctx.strokeStyle = c.ink3; ctx.lineWidth = 1.6;
    ctx.beginPath(); for (let n = -2; n < 2 * cells + 2; n++) { const p = at(n); if (n === -2) ctx.moveTo(...p); else ctx.lineTo(...p); } ctx.stroke();
    if (!tr) for (let n = 0; n < 2 * cells; n++) { const x = (n / 2 + 0.25) * a; ctx.strokeStyle = c.line2; ctx.beginPath(); ctx.moveTo(x, y0 + 22); ctx.lineTo(x, y0 + 32); ctx.stroke(); }
    for (let n = -2; n < 2 * cells + 2; n++) chain.dot(...at(n), n & 1 ? 6 * Math.min(Math.cbrt(M), 1.6) + 1 : 6, n & 1 ? c.c2 : c.c1);
    ctx.strokeStyle = c.ink2; ctx.lineWidth = 1.3;
    const bx = 0.25 * a, by = 146;
    ctx.beginPath(); ctx.moveTo(bx, by - 4); ctx.lineTo(bx, by + 4); ctx.moveTo(bx, by); ctx.lineTo(bx + a, by); ctx.moveTo(bx + a, by - 4); ctx.lineTo(bx + a, by + 4); ctx.stroke();
    chain.text('one cell, a', bx + a + 8, by + 4, { color: c.ink2, size: 12 });

    // ---- dispersion
    disp.clear();
    const p = plot = disp.plot({ x: [-1, 1], y: [0, 2.2], xlabel: 'ka / π', ylabel: 'frequency ω (√(C/M₁))', xticks: [-1, -0.5, 0, 0.5, 1] });
    const lo = Math.sqrt(2 / M), hi = Math.SQRT2, d2 = disp.ctx;
    if (hi - lo > 0.01) {
      d2.fillStyle = c.accent; d2.globalAlpha = 0.11; d2.fillRect(p.box.x, p.Y(hi), p.box.w, p.Y(lo) - p.Y(hi)); d2.globalAlpha = 1;
      if (p.Y(lo) - p.Y(hi) > 15) disp.text('gap: no travelling waves', p.X(0), (p.Y(lo) + p.Y(hi)) / 2, { color: c.ink2, align: 'center', base: 'middle', size: 12 });
    }
    const vs = Math.sqrt(1 / (2 * (1 + M))); // sound speed in units of a sqrt(C/M1)
    p.line((x) => vs * Math.PI * Math.abs(x), { color: c.ink3, width: 1.3, dash: [3, 4] });
    [false, true].forEach((o) => p.line((x) => mode(Math.PI * Math.abs(x), M, o).w, { color: o === opt ? c.accent : c.ink3, width: o === opt ? 3 : 2 }));
    p.points([[k.value, m.w]], { color: c.accent, r: 7 });
    disp.text('optical', p.X(0), p.Y(mode(0, M, true).w) - 8, { align: 'center', size: 13, weight: 650 });
    disp.text('acoustic', p.X(-0.68), p.Y(mode(0.68 * Math.PI, M, false).w) + 30, { align: 'center', size: 13, weight: 650 });

    const h = 1e-4, x0 = lab.clamp(ka, h, Math.PI - h);
    const v = ka < 1e-9 && !opt ? vs : ka < 1e-9 || ka > Math.PI - 1e-9 ? 0 : (mode(x0 + h, M, opt).w - mode(x0 - h, M, opt).w) / (2 * h);
    freq(`${m.w.toFixed(2)} √(C/M₁)`);
    vg((v / vs).toFixed(2).replace('-0.00', '0.00'));
    amp(m.u.map((u) => u.toFixed(2).replace('-0.00', '0.00')).join(' : '));
  });
  // Real frequencies, slowed so that the acoustic motion is easy to follow.
  lab.loop((dt) => { phase += dt * 2.6 * mode(Math.PI * k.value, ratio.value, branch.value === 'op').w; });
}
