// Kronig-Penney model with delta-function barriers (Dirac comb), solved exactly.
// With x = qa and E = hbar^2 q^2 / 2m, Bloch's theorem gives
//     cos(ka) = F(x) = cos x + P sin(x) / x,   P = m V0 b a / hbar^2.
// Band n occupies the part of ((n-1)pi, n pi] where |F| <= 1; its upper edge is always x = n pi.
const E1 = 37.6030 / 9; // hbar^2 pi^2 / 2 m a^2 in eV for a = 3 angstrom
const NB = 5, NK = 120, EMAX = 44;
const energy = (x) => E1 * (x / Math.PI) ** 2;
const F = (x, P) => (x < 1e-9 ? 1 + P : Math.cos(x) + (P * Math.sin(x)) / x);

/** Root x of F(x) = cos(ka) in band n (n = 1, 2, ...). */
function root(n, ka, P) {
  let lo = (n - 1) * Math.PI, hi = n * Math.PI;
  const sign = n % 2 ? 1 : -1, target = sign * Math.cos(ka);
  for (let i = 0; i < 50; i++) { const m = (lo + hi) / 2; if (sign * F(m, P) > target) lo = m; else hi = m; }
  return (lo + hi) / 2;
}
/** States per eV per cell, both spins: (2/pi) |d(ka)/dE|. The integral over a band is 2. */
function dos(x, P) {
  const f = F(x, P), s = 1 - f * f;
  if (s <= 1e-12) return NaN;
  const df = -Math.sin(x) + P * (Math.cos(x) / x - Math.sin(x) / (x * x));
  return ((2 / Math.PI) * Math.abs(df)) / Math.sqrt(s) / ((2 * x * E1) / Math.PI ** 2);
}

export default function (lab) {
  const wrap = lab.canvas({ aspect: 0.56, minHeight: 330, maxHeight: 460, label: 'Energy bands of a one-dimensional crystal against wavevector, with occupied states highlighted, beside the density of states' });
  const barrier = lab.slider({ label: 'Barrier strength P', min: 0, max: 12, step: 0.1, value: 2, format: (v) => v.toFixed(1) });
  const fill = lab.slider({ label: 'Electrons per cell', min: 0.5, max: 6, step: 0.5, value: 2, format: (v) => v.toFixed(1) });
  const zone = lab.select({ label: 'Zone scheme', options: [['reduced', 'Reduced (first zone)'], ['extended', 'Extended']], value: 'reduced' });
  lab.legend([['c1', 'Occupied'], ['ink3', 'Empty'], ['c2', 'Fermi level'], ['c3', 'Free electron (P = 0)']]);
  const verdict = lab.readout('Verdict'), gapOut = lab.readout('First gap'), fermi = lab.readout('Fermi level'), mass = lab.readout('Mass at band bottom');

  lab.draw(() => {
    const s = wrap, c = lab.colors, ctx = s.clear();
    const P = barrier.value, N = fill.value, ext = zone.value === 'extended';
    const bands = Array.from({ length: NB }, (_, b) => Array.from({ length: NK + 1 }, (_, i) => energy(root(b + 1, (Math.PI * i) / NK, P))));
    const edge = (b, top) => (((b % 2 === 0) === top) ? bands[b][NK] : bands[b][0]); // b = 0, 2, ... have their minimum at k = 0
    // Fill from the bottom: each band takes two electrons per cell.
    const nb = Math.ceil(N / 2 - 1e-9) - 1, frac = N / 2 - nb;
    const full = frac > 1 - 1e-9;
    const gap = (b) => edge(b + 1, false) - edge(b, true);
    const metal = !full || gap(nb) < 1e-3;
    const kF = nb % 2 === 0 ? Math.PI * frac : Math.PI * (1 - frac);
    const EF = full ? edge(nb, true) + gap(nb) / 2 : energy(root(nb + 1, kF, P));

    const wide = s.w > 560, wL = wide ? s.w * 0.66 : s.w * 0.64;
    const K = ext ? 3 : 1;
    const xt = ext ? [-3, -2, -1, 0, 1, 2, 3] : [-1, -0.5, 0, 0.5, 1];
    const p = s.plot({ x: [-K, K], y: [0, EMAX], xlabel: 'ka / π', ylabel: 'energy (eV), a = 3 Å', xticks: xt, box: { x: 0, y: 0, w: wL, h: s.h } });
    const g = s.plot({ x: [0, 1], y: [0, EMAX], xlabel: wide ? 'states per eV per cell' : 'states / eV', ylabel: '', xticks: [0, 0.5, 1], yfmt: () => '', box: { x: wL - 22, y: 16, w: s.w - wL + 22, h: s.h - 16 } });
    // gaps, shaded across both panels
    for (let b = 0; b < NB - 1; b++) {
      const lo = edge(b, true), hi = Math.min(edge(b + 1, false), EMAX);
      if (hi - lo < 0.02 || lo > EMAX) continue;
      ctx.fillStyle = c.accent; ctx.globalAlpha = 0.11;
      [p, g].forEach((q) => ctx.fillRect(q.box.x, q.Y(hi), q.box.w, q.Y(lo) - q.Y(hi)));
      ctx.globalAlpha = 1;
    }
    // free-electron parabola, folded into the chosen zone
    const free = (n, sg) => Array.from({ length: 61 }, (_, i) => { const u = n - 1 + i / 60; const k = ext ? u : (n % 2 ? u - (n - 1) : u - n); return [sg * k, E1 * u * u]; });
    for (let n = 1; n <= 4; n++) for (const sg of [1, -1]) p.line(free(n, sg), { color: c.c3, width: 1.3, dash: [3, 4] });
    // bands, occupied part drawn heavier
    bands.forEach((E, b) => {
      const odd = b % 2 === 0;
      const at = (i) => { const u = i / NK; return ext ? (odd ? b + u : b + 1 - u) : u; };
      for (const sg of [1, -1]) {
        p.line(E.map((e, i) => [sg * at(i), e]), { color: c.ink3, width: 1.8 });
        const occ = b < nb || (b === nb && full) ? E.map((e, i) => [sg * at(i), e]) : b === nb ? E.map((e, i) => [sg * at(i), e]).filter((_, i) => (odd ? (Math.PI * i) / NK <= kF + 1e-9 : (Math.PI * i) / NK >= kF - 1e-9)) : [];
        if (occ.length) p.line(occ, { color: c.c1, width: 4 });
      }
      // density of states, sampled uniformly in energy between the band edges
      const x0 = root(b + 1, odd ? 0 : Math.PI, P), x1 = (b + 1) * Math.PI;
      const pts = Array.from({ length: 160 }, (_, i) => { const x = x0 + (x1 - x0) * (0.5 - 0.5 * Math.cos((Math.PI * (i + 0.5)) / 160)); return [Math.min(dos(x, P), 1.6), energy(x)]; }).filter((q) => Number.isFinite(q[0]) && q[1] <= EMAX);
      if (pts.length < 2) return;
      const shape = (list, col, alpha) => {
        if (list.length < 2) return;
        ctx.save(); ctx.beginPath(); ctx.rect(g.box.x, g.box.y, g.box.w, g.box.h); ctx.clip();
        ctx.beginPath(); ctx.moveTo(g.X(0), g.Y(list[0][1])); list.forEach((q) => ctx.lineTo(g.X(q[0]), g.Y(q[1]))); ctx.lineTo(g.X(0), g.Y(list[list.length - 1][1])); ctx.closePath();
        ctx.fillStyle = col; ctx.globalAlpha = alpha; ctx.fill(); ctx.restore();
      };
      shape(pts, c.ink3, 0.22);
      shape(b < nb || (b === nb && full) ? pts : b === nb ? pts.filter((q) => q[1] <= EF) : [], c.c1, 0.6);
      g.line(pts, { color: c.ink2, width: 1.5 });
    });
    p.hline(EF, { color: c.c2, dash: [7, 4] }); g.hline(EF, { color: c.c2, dash: [7, 4] });

    verdict(metal ? 'metal' : `insulator, gap ${gap(nb).toFixed(2)} eV`);
    gapOut(`${Math.max(gap(0), 0).toFixed(2)} eV (weak-barrier estimate ${((4 * P * E1) / Math.PI ** 2).toFixed(2)})`);
    fermi(`${EF.toFixed(1)} eV`);
    // m*/m = (hbar^2/m) / (d2E/dk2), by finite difference at k = 0
    const h = 0.05, curv = (2 * (energy(root(1, h, P)) - energy(root(1, 0, P)))) / (h * h); // eV per (1/a)^2
    mass(`${((2 * E1) / Math.PI ** 2 / curv).toFixed(2)} mₑ`);
  });
}
