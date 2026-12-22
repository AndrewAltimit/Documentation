// Plane wave with E = (cos psi cos(kz - wt), sin psi cos(kz - wt + delta), 0).
// Left: the field along the beam at one instant. Right: the field at one plane over
// time, seen looking back toward the source. Transmission from the Stokes parameters.
const RAD = Math.PI / 180;
const PRESETS = { linear: [45, 0], circL: [45, 90], circR: [45, -90], ellipse: [30, 60], horiz: [0, 0] };

export default function (lab) {
  const [left, right] = lab.row(2);
  left.style.flexGrow = 2.2;
  const w = lab.canvas({ parent: left, aspect: 0.62, minHeight: 270, maxHeight: 350, label: 'Travelling wave in perspective: the electric field vector along the beam with its horizontal and vertical components' });
  const e = lab.canvas({ parent: right, aspect: 1, minHeight: 250, maxHeight: 350, label: 'Path traced by the tip of the electric field, facing the source, with the analyser axis' });
  let phase = 0.6;
  const kind = lab.select({ label: 'Preset', options: [['circL', 'Circular, positive helicity'], ['circR', 'Circular, negative helicity'], ['linear', 'Linear at 45°'], ['horiz', 'Linear, horizontal'], ['ellipse', 'Elliptical'], ['', 'Custom']], onChange: (v) => { if (v) [psi.value, del.value] = PRESETS[v]; } });
  const custom = () => { kind.value = ''; };
  const deg = (v) => `${v < 0 ? '−' : ''}${Math.abs(v)}°`;
  const psi = lab.slider({ label: 'Amplitude angle ψ', min: 0, max: 90, step: 1, value: 45, format: deg, onInput: custom });
  const del = lab.slider({ label: 'Phase of y relative to x, δ', min: -180, max: 180, step: 5, value: 90, format: deg, onInput: custom });
  const ana = lab.slider({ label: 'Analyser angle', min: 0, max: 180, step: 1, value: 30, format: deg });
  lab.legend([['c1', 'x component'], ['c2', 'y component'], ['accent', 'total E'], ['c3', 'analyser axis']]);
  const oState = lab.readout('State'), oAxis = lab.readout('Axis ratio'), oT = lab.readout('Through analyser');
  const E = (ph) => [Math.cos(psi.value * RAD) * Math.cos(ph), Math.sin(psi.value * RAD) * Math.cos(ph + del.value * RAD)];

  lab.draw(() => {
    const c = lab.colors;
    // --- wave along the beam. Screen: z to the right, y up, x into the screen (drawn up and to the right).
    let ctx = w.clear();
    const z0 = w.w * 0.1, len = w.w * 0.74, cy = w.h * 0.53, A = w.h * 0.26;
    const at = (u, x, y) => [z0 + u * len + 0.42 * A * x, cy - A * y - 0.5 * A * x];
    const N = 180, ph = (u) => 2 * Math.PI * 2 * u - phase; // two wavelengths in view
    const curve = (f, color, width, dash) => { ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash || []); ctx.beginPath(); for (let i = 0; i <= N; i++) { const p = f(i / N); if (i) ctx.lineTo(...p); else ctx.moveTo(...p); } ctx.stroke(); ctx.setLineDash([]); };
    ctx.globalAlpha = 0.13;
    for (const [f, col] of [[(u) => at(u, E(ph(u))[0], 0), c.c1], [(u) => at(u, 0, E(ph(u))[1]), c.c2]]) { ctx.fillStyle = col; ctx.beginPath(); ctx.moveTo(...at(0, 0, 0)); for (let i = 0; i <= N; i++) ctx.lineTo(...f(i / N)); ctx.lineTo(...at(1, 0, 0)); ctx.fill(); }
    ctx.globalAlpha = 1;
    w.arrow(z0 - 12, cy, Math.min(z0 + len + 58, w.w - 8), cy, c.ink2, 1.5);
    w.text('z', Math.min(z0 + len + 54, w.w - 12), cy + 18, { color: c.ink2 });
    curve((u) => at(u, E(ph(u))[0], 0), c.c1, 1.8, [6, 4]);
    curve((u) => at(u, 0, E(ph(u))[1]), c.c2, 1.8, [6, 4]);
    ctx.globalAlpha = 0.5;
    for (let i = 0; i < 48; i++) { const u = i / 48, a = at(u, 0, 0), b = at(u, ...E(ph(u))); ctx.strokeStyle = c.accent; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke(); }
    ctx.globalAlpha = 1;
    curve((u) => at(u, ...E(ph(u))), c.accent, 2.6);
    // the observation plane at the far end
    ctx.fillStyle = ctx.strokeStyle = c.ink3; ctx.lineWidth = 1.2; ctx.beginPath();
    [[-1.08, -1.08], [1.08, -1.08], [1.08, 1.08], [-1.08, 1.08]].forEach((p) => ctx.lineTo(...at(1, ...p))); ctx.closePath(); ctx.globalAlpha = 0.1; ctx.fill(); ctx.globalAlpha = 1; ctx.stroke();
    const tip = E(ph(1));
    w.arrow(...at(1, 0, 0), ...at(1, ...tip), c.accent, 3.5, 11);
    w.text('one instant, along the beam', 4, 14, { color: c.ink2 });

    // --- end-on view: x right, y up, wave coming out of the screen
    ctx = e.clear();
    const X0 = e.w / 2, Y0 = e.h / 2 + 8, R = Math.min(e.w, e.h - 40) * 0.42;
    ctx.strokeStyle = c.grid; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.arc(X0, Y0, R, 0, 7); ctx.stroke();
    e.arrow(X0 - R * 1.08, Y0, X0 + R * 1.12, Y0, c.ink3, 1.2, 7); e.arrow(X0, Y0 + R * 1.08, X0, Y0 - R * 1.08, c.ink3, 1.2, 7);
    e.text('x', X0 + R * 1.05, Y0 + 17, { color: c.ink2 }); e.text('y', X0 + 8, Y0 - R * 1.0, { color: c.ink2 });
    const an = ana.value * RAD, ax = Math.cos(an), ay = Math.sin(an);
    ctx.strokeStyle = c.c3; ctx.lineWidth = 2; ctx.setLineDash([7, 5]); ctx.beginPath(); ctx.moveTo(X0 - R * ax, Y0 + R * ay); ctx.lineTo(X0 + R * ax, Y0 - R * ay); ctx.stroke(); ctx.setLineDash([]);
    ctx.strokeStyle = c.accent; ctx.lineWidth = 2.6; ctx.beginPath();
    for (let i = 0; i <= 120; i++) { const [x, y] = E((2 * Math.PI * i) / 120); ctx.lineTo(X0 + R * x, Y0 - R * y); } ctx.stroke();
    const S1 = Math.cos(2 * psi.value * RAD), S2 = Math.sin(2 * psi.value * RAD) * Math.cos(del.value * RAD), S3 = Math.sin(2 * psi.value * RAD) * Math.sin(del.value * RAD);
    const p = tip[0] * ax + tip[1] * ay;
    ctx.strokeStyle = c.ink3; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(X0 + R * tip[0], Y0 - R * tip[1]); ctx.lineTo(X0 + R * p * ax, Y0 - R * p * ay); ctx.stroke();
    e.dot(X0 + R * p * ax, Y0 - R * p * ay, 5, c.c3);
    e.arrow(X0, Y0, X0 + R * tip[0], Y0 - R * tip[1], c.accent, 3.5, 12);
    e.text('one plane, facing the source', 4, 14, { color: c.ink2 });

    const chi = 0.5 * Math.asin(lab.clamp(S3, -1, 1)), ratio = Math.tan(Math.abs(chi));
    const turn = S3 > 0 ? 'counterclockwise' : 'clockwise';
    oState(ratio < 0.01 ? 'linear' : ratio > 0.99 ? `circular, ${turn}` : `elliptical, ${turn}`);
    oAxis(ratio.toFixed(2));
    oT(`${(50 * (1 + S1 * Math.cos(2 * an) + S2 * Math.sin(2 * an))).toFixed(0)}%`);
  });
  lab.loop((dt) => { phase = (phase + 2.2 * dt) % (2 * Math.PI); });
}
