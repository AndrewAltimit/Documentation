// Ideal gases at fixed density in 3D (one spin state). Units: k T0 = 2 pi hbar^2 n^(2/3) / m, so that
// n lambda^3 = (T0/T)^(3/2). The chemical potential solves n lambda^3 = (4/sqrt(pi)) Int y^2 dy / (e^(y^2 + a) +- 1), a = -mu/kT.
const SIGN = { fermi: 1, bose: -1 };
export function filling(a, sign) {
  const top = Math.sqrt(Math.max(0, -a) + 40), n = 800, h = top / n;
  const f = (y) => { const e = y * y + a; if (sign < 0 && e < 1e-9) return 1; return (y * y) / (sign < 0 ? Math.expm1(e) : Math.exp(e) + 1); };
  let s = f(0) + f(top); for (let i = 1; i < n; i++) s += f(i * h) * (i % 2 ? 4 : 2);
  return ((4 / Math.sqrt(Math.PI)) * s * h) / 3;
}
export const TBEC = 2.6123753486854883 ** (-2 / 3);                  // T_c / T0
export const EF = (6 * Math.PI ** 2) ** (2 / 3) / (4 * Math.PI);     // E_F / k T0
/** mu / k T0 at temperature T (units of T0). */
export function mu(kind, T) {
  const want = T ** -1.5;
  if (kind === 'classical') return T * Math.log(want);
  if (kind === 'bose' && T <= TBEC) return 0;
  let lo = kind === 'bose' ? 0 : -EF / T - 2, hi = 30;
  for (let i = 0; i < 60; i++) { const m = (lo + hi) / 2; if (filling(m, SIGN[kind]) > want) lo = m; else hi = m; }
  return (-T * (lo + hi)) / 2;
}
const occ = (kind, e, T, m) => { const x = (e - m) / T; return kind === 'classical' ? Math.exp(-x) : kind === 'fermi' ? 1 / (Math.exp(x) + 1) : 1 / Math.expm1(x); };

export default function (lab) {
  const [left, right] = lab.row(2);
  const a = lab.canvas({ parent: left, aspect: 0.8, minHeight: 270, maxHeight: 360, label: 'Occupation of energy levels for fermions, bosons and classical particles' });
  const b = lab.canvas({ parent: right, aspect: 0.8, minHeight: 270, maxHeight: 360, label: 'Chemical potential against temperature for the three kinds of particle' });
  const T = lab.slider({ label: 'Temperature', min: 0.05, max: 3, step: 0.01, value: 0.35, format: (v) => `${v.toFixed(2)} T₀` });
  const view = lab.select({ label: 'Left plot shows', options: [['occ', 'Occupation of a level'], ['dos', 'Particles per unit energy']] });
  lab.legend([['c1', 'Fermions'], ['c2', 'Bosons'], ['c3', 'Classical']]);
  const deg = lab.readout('nλ³'), cond = lab.readout('Condensate fraction'), mf = lab.readout('μ, fermions'), mb = lab.readout('μ, bosons');
  const KINDS = [['classical', 'c3'], ['bose', 'c2'], ['fermi', 'c1']];
  const grid = Array.from({ length: 75 }, (_, i) => 0.04 + (i / 74) * 2.96);
  const curves = Object.fromEntries(KINDS.map(([k]) => [k, grid.map((t) => [t, mu(k, t)])]));
  lab.draw(() => {
    const c = lab.colors, t = T.value, weighted = view.value === 'dos';
    a.clear(); b.clear();
    const p = a.plot({ x: [0, 4], y: [0, weighted ? 1.6 : 3], xlabel: 'energy (units of kT₀)', ylabel: weighted ? 'particles per unit energy' : 'mean occupation' });
    // g(e) = (2/sqrt(pi)) sqrt(e) per particle in these units, so each area is the fraction of particles in excited levels
    KINDS.forEach(([k, col]) => {
      const m = mu(k, t), f = (e) => (weighted ? (2 / Math.sqrt(Math.PI)) * Math.sqrt(e) : 1) * occ(k, Math.max(e, 1e-6), t, m);
      if (weighted) p.area(f, { color: c[col], alpha: 0.1 });
      p.line(f, { color: c[col], width: 2.5, dash: k === 'classical' ? [6, 5] : undefined });
    });
    p.vline(EF, { label: 'Fermi energy' });
    const q = b.plot({ x: [0, 3], y: [-4, 2], xlabel: 'temperature (units of T₀)', ylabel: 'chemical potential (units of kT₀)' });
    q.hline(0, { color: c.line2, dash: [] });
    KINDS.forEach(([k, col]) => { q.line(curves[k], { color: c[col], width: 2.5, dash: k === 'classical' ? [6, 5] : undefined }); q.points([[t, mu(k, t)]], { color: c[col], r: 5 }); });
    q.vline(TBEC, { label: 'BEC below 0.53' });
    const n0 = t < TBEC ? 1 - (t / TBEC) ** 1.5 : 0;
    deg(lab.fmt(t ** -1.5)); cond(`${(100 * n0).toFixed(0)}%`); mf(`${mu('fermi', t).toFixed(2)} kT₀`); mb(`${mu('bose', t).toFixed(2)} kT₀`);
  });
}
