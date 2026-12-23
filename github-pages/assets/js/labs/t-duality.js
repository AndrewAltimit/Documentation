// Closed string on a circle of radius R (rho = R / sqrt(alpha')).
// Bosonic: alpha' M^2 = (n/rho)^2 + (w rho)^2 + 2 (NL + NR - 2),  |NL - NR| = |n w|.
// Type II (levels counted after the GSO projection): the same without the -4.
// Shown: the lightest state for each (|n|, |w|), i.e. NL + NR = |n w|.
const TOP = 14; // top of the axis; at most n = 16 fits below it for R / sqrt(alpha') <= 4

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.95, maxHeight: 400, drag: true, label: 'Mass squared of momentum and winding states against the radius of the circle' });
  const g = lab.canvas({ parent: right, aspect: 0.95, maxHeight: 400, label: 'Energy levels at the chosen radius and at the dual radius, side by side' });
  const rad = lab.slider({ label: 'Radius R / √α′', min: -2, max: 2, step: 0.02, value: 0.84, format: (v) => (2 ** v).toFixed(2) });
  const theory = lab.select({ label: 'Theory', options: [['bosonic', 'Bosonic string'], ['ii', 'Type II superstring']], value: 'bosonic' });
  const pick = lab.select({ label: 'Follow state (n, w)', options: ['1,0', '0,1', '1,1', '2,0', '0,2', '2,1', '1,2'].map((v) => [v, `(${v.replace(',', ', ')})`]), value: '1,0' });
  const wind = lab.toggle({ label: 'Strings can wind', value: true });
  lab.legend([['c1', 'Momentum only'], ['c2', 'Winding only'], ['c3', 'Both'], ['c4', 'Neither']]);
  const rM = lab.readout('State at R');
  const rD = lab.readout('Partner at α′/R');
  const rV = lab.readout('Spectra');

  const m2 = (n, w, rho) => (n / rho) ** 2 + (w * rho) ** 2 + 2 * n * w - (theory.value === 'ii' ? 0 : 4);
  const col = (n, w) => { const c = lab.colors; return n && w ? c.c3 : n ? c.c1 : w ? c.c2 : c.c4; };
  // The minimum of M^2 over all radii is 4nw - 4, which prunes the mixed states.
  const states = () => { const o = []; for (let n = 0; n <= 16; n++) for (let w = 0; w <= (wind.value ? 16 : 0); w++) if (4 * n * w - 4 <= TOP) o.push([n, w]); return o; };
  let plot;
  const set = (x) => { rad.value = lab.clamp(Math.log2(plot.invX(x)), -2, 2); };
  s.pointer({ sideways: true, onDown: set, onMove: set });
  const num = (x) => (Math.abs(x) < 5e-3 ? '0' : x.toFixed(2)).replace('-', '−');

  function ladder(x, width, rho, title, sub, lo) {
    const c = lab.colors, T = 44, B = g.h - 14, Y = (v) => B - ((v - lo) / (TOP - lo)) * (B - T);
    g.text(title, x + width / 2, 16, { align: 'center', weight: 600 });
    g.text(sub, x + width / 2, 33, { align: 'center', color: c.ink2, size: 12 });
    const isHit = (n, w) => `${n},${w}` === pick.value || `${w},${n}` === pick.value;
    // Coincident levels share one line, split into one coloured segment per state.
    const groups = [];
    states().map(([n, w]) => ({ v: m2(n, w, rho), n, w, hit: isHit(n, w) })).filter((a) => a.v <= TOP).sort((a, b) => a.v - b.v).forEach((a) => {
      const g0 = groups[groups.length - 1];
      if (g0 && a.v - g0[0].v < 1e-6) g0.push(a); else groups.push([a]);
    });
    const used = [];
    const len = width - 46;
    // Highlighted levels come first so that they always get a label.
    groups.sort((a, b) => b.some((q) => q.hit) - a.some((q) => q.hit)).forEach((grp) => {
      const y = Y(grp[0].v), seg = len / grp.length;
      grp.forEach((q, i) => {
        g.ctx.strokeStyle = col(q.n, q.w); g.ctx.lineWidth = q.hit ? 4.5 : 2; g.ctx.lineCap = 'butt';
        g.ctx.beginPath(); g.ctx.moveTo(x + i * seg, y); g.ctx.lineTo(x + (i + 1) * seg - (i < grp.length - 1 ? 3 : 0), y); g.ctx.stroke();
      });
      if (used.some((u) => Math.abs(u - y) <= 13)) return;
      const q = grp.find((a) => a.hit) || grp[0];
      g.text(`(${q.n}, ${q.w})${grp.length > 1 ? '+' : ''}`, x + len + 5, y + 4, { size: 12, color: q.hit ? c.ink : c.ink2, weight: q.hit ? 600 : 400 });
      used.push(y);
    });
  }

  lab.draw(() => {
    const c = lab.colors, rho = 2 ** rad.value, lo = theory.value === 'ii' ? -0.5 : -4.6;
    const [pn, pw] = pick.value.split(',').map(Number);
    s.clear();
    plot = s.plot({ x: [0.25, 4], y: [lo, TOP], log: 'x', xticks: [0.25, 0.5, 1, 2, 4], xlabel: 'R / √α′ (log scale)', ylabel: 'α′M²' });
    plot.hline(0, { dash: [] });
    states().forEach(([n, w]) => {
      const f = (r) => m2(n, w, r), hit = n === pn && w === pw;
      s.ctx.globalAlpha = hit ? 1 : 0.45;
      plot.line(f, { color: col(n, w), width: hit ? 4 : 1.4 });
      s.ctx.globalAlpha = 1;
    });
    plot.vline(rho, { color: c.ink, dash: [], label: 'R' });
    if (Math.abs(rad.value) > 0.12) plot.vline(1 / rho, { color: c.ink2, label: 'α′/R' });
    const a = m2(pn, pw, rho);
    if (wind.value || !pw) plot.points([[rho, a]], { color: col(pn, pw), r: 7 });
    if (wind.value || !pn) plot.points([[1 / rho, m2(pw, pn, 1 / rho)]], { color: col(pw, pn), r: 7 });

    g.clear();
    const gap = 18, W = (g.w - gap - 8) / 2;
    ladder(4, W, rho, `R = ${rho.toFixed(2)} √α′`, 'levels (n, w)', lo);
    ladder(4 + W + gap, W, 1 / rho, `R = ${(1 / rho).toFixed(2)} √α′`, 'levels (n, w)', lo);
    rM(wind.value || !pw ? `(${pn}, ${pw}): α′M² = ${num(a)}` : 'needs winding');
    rD(wind.value || !pn ? `(${pw}, ${pn}): α′M² = ${num(m2(pw, pn, 1 / rho))}` : 'needs winding');
    rV(wind.value || Math.abs(rho - 1) < 1e-9 ? 'identical' : 'different: a particle can tell R from α′/R');
  });
}
