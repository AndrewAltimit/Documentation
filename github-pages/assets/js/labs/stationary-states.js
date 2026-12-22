// Superposition of two energy eigenstates of an electron in a 1 nm box with infinite walls.
// Exact: psi(x,t) = c_a f_a(x) exp(-iE_a t/h) + c_b f_b(x) exp(-iE_b t/h), f_n = sqrt(2/L) sin(n pi x / L).
// "Measure energy" draws an outcome with the Born rule and applies the projection.
const HBAR = 0.6582120, E1 = 0.376030; // eV fs; eV for L = 1 nm
export const level = (n) => E1 * n * n;
export const eigen = (n, x) => Math.SQRT2 * Math.sin(n * Math.PI * x);

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.8, minHeight: 260, maxHeight: 340, label: 'Probability density in the box, against position' });
  const g = lab.canvas({ parent: right, aspect: 0.8, minHeight: 260, maxHeight: 340, label: 'The two complex amplitudes as rotating arrows' });
  const na = lab.slider({ label: 'Level n', min: 1, max: 5, step: 1, value: 1, onInput: clear });
  const nb = lab.slider({ label: 'Level k', min: 1, max: 5, step: 1, value: 2, onInput: clear });
  const w = lab.slider({ label: 'Probability of level k', min: 0, max: 1, step: 0.01, value: 0.5, format: (v) => `${Math.round(100 * v)}%`, onInput: clear });
  const outE = lab.readout('Mean energy'), outT = lab.readout('Period'), outX = lab.readout('Mean position'), outM = lab.readout('Last measurement');
  let t = 0.35, pb = 0.5, last = 'none';
  function clear() { pb = w.value; last = 'none'; }

  lab.draw(() => {
    const c = lab.colors, a = na.value, b = nb.value, same = a === b;
    const ca = Math.sqrt(1 - pb), cb = Math.sqrt(pb), pa = (level(a) * t) / HBAR, ph = (level(b) * t) / HBAR;
    const dens = (x) => { const u = ca * eigen(a, x), v = cb * eigen(b, x); return same ? eigen(a, x) ** 2 : u * u + v * v + 2 * u * v * Math.cos(ph - pa); };
    s.clear();
    const p = s.plot({ x: [0, 1], y: [0, 4.2], xlabel: 'position (nm)', ylabel: 'probability density (per nm)', xticks: 5 });
    p.area(dens, { color: c.accent }); p.line(dens, { color: c.accent, width: 2.4 });
    let mean = 0; for (let i = 0; i < 400; i++) { const x = (i + 0.5) / 400; mean += (x * dens(x)) / 400; }
    p.vline(mean, { label: 'mean' });

    const ctx = g.clear(), R = Math.min(g.w, g.h) / 2 - 30, x0 = g.w / 2, y0 = g.h / 2 + 8;
    g.text('Amplitudes in the complex plane', 6, 14, { color: c.ink2 });
    ctx.strokeStyle = c.line2; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.arc(x0, y0, R, 0, 7); ctx.moveTo(x0 - R, y0); ctx.lineTo(x0 + R, y0); ctx.moveTo(x0, y0 - R); ctx.lineTo(x0, y0 + R); ctx.stroke();
    const arm = (n, amp, phase, col) => {
      if (amp < 0.02) return;
      const r = amp * R, x = x0 + r * Math.cos(phase), y = y0 + r * Math.sin(phase);
      g.arrow(x0, y0, x, y, col, 3, 11);
      g.text(`n = ${n}`, x + 18 * Math.cos(phase), y + 16 * Math.sin(phase), { color: col, align: 'center', base: 'middle', weight: 650 });
    };
    if (same) arm(a, 1, pa, c.c1); else { arm(a, ca, pa, c.c1); arm(b, cb, ph, c.c2); }

    const dE = Math.abs(level(a) - level(b)), still = same || pb === 0 || pb === 1;
    outE(`${((1 - pb) * level(a) + pb * level(b)).toFixed(2)} eV`);
    outT(still ? 'stationary' : `${((2 * Math.PI * HBAR) / dE).toFixed(2)} fs`);
    outX(`${mean.toFixed(2)} nm`);
    outM(last);
  });
  lab.loop((dt) => { t += dt * 0.9; });
  lab.button('Measure energy', () => {
    pb = Math.random() < pb ? 1 : 0;
    const n = pb ? nb.value : na.value;
    last = `${level(n).toFixed(2)} eV, state is now n = ${n}`;
  });
  lab.button('Prepare again', clear);
}
