// One-loop running of the three gauge couplings, exact solution of the RGE:
//   1/alpha_i(mu) = 1/alpha_i(mu0) - b_i/(2 pi) ln(mu/mu0),   GUT-normalized hypercharge.
// Inputs at M_Z (MS-bar): 1/alpha = 127.93, sin^2(theta) = 0.23122, alpha_s = 0.1180 (PDG).
const MZ = 91.188, AEM = 127.93, S2 = 0.23122, AS = 0.118, LZ = Math.log10(MZ);
export const START = [0.6 * (1 - S2) * AEM, S2 * AEM, 1 / AS];
/** One-loop coefficients for Ng complete generations and nH Higgs doublets. */
export const coeffs = (susy, Ng, nH) => (susy
  ? [2 * Ng + 0.3 * nH, -6 + 2 * Ng + nH / 2, -9 + 2 * Ng]
  : [(4 / 3) * Ng + nH / 10, -22 / 3 + (4 / 3) * Ng + nH / 6, -11 + (4 / 3) * Ng]);
const K = Math.LN10 / (2 * Math.PI);
/** 1/alpha_i at mu = 10^t GeV, with the Standard Model below 10^ts and b above it. */
export const inverse = (i, t, ts, b) => {
  const sm = coeffs(false, 3, 1)[i], s = Math.max(ts, LZ);
  return START[i] - K * (sm * (Math.min(t, s) - LZ) + b[i] * Math.max(t - s, 0));
};

export default function (lab) {
  const s = lab.canvas({ aspect: 0.52, minHeight: 330, maxHeight: 460, label: 'Inverse gauge couplings against energy scale, with the point where the first two meet' });
  const model = lab.select({ label: 'Above the threshold', options: [['sm', 'Standard Model'], ['mssm', 'Supersymmetric (MSSM)']], value: 'sm' });
  const th = lab.slider({ label: 'New-particle scale', min: 2, max: 16, step: 0.1, value: 3.3, format: (v) => `${lab.pow10(Math.floor(v)).replace(/^10/, `${(10 ** (v % 1)).toFixed(1)}×10`)} GeV` });
  const extraH = lab.slider({ label: 'Extra Higgs doublets', min: 0, max: 8, step: 1, value: 0, format: String });
  const extraG = lab.slider({ label: 'Extra full generations', min: 0, max: 3, step: 1, value: 0, format: String });
  lab.legend([['c1', '1/α₁ hypercharge'], ['c2', '1/α₂ weak SU(2)'], ['c3', '1/α₃ strong SU(3)']]);
  const meet = lab.readout('α₁ = α₂ at');
  const miss = lab.readout('1/α₃ minus the others there');
  const need = lab.readout('α₃ at the Z mass needed to unify');

  lab.draw(() => {
    const c = lab.colors, susy = model.value === 'mssm', ts = th.value;
    const b = coeffs(susy, 3 + extraG.value, (susy ? 2 : 1) + extraH.value);
    const f = (i) => (t) => inverse(i, t, ts, b);
    s.clear();
    const p = s.plot({ x: [2, 18], y: [0, 64], xlabel: 'energy scale μ (GeV)', ylabel: 'inverse coupling 1/α', xticks: s.w < 480 ? [2, 6, 10, 14, 18] : [2, 4, 6, 8, 10, 12, 14, 16, 18], xfmt: lab.pow10 });
    if (susy || extraH.value || extraG.value) p.vline(ts, { label: 'new particles' });
    // 1/alpha <= 0 is a Landau pole: perturbation theory has already failed, so stop the line.
    [c.c1, c.c2, c.c3].forEach((color, i) => p.line((t) => { const v = f(i)(t); return v > 0 ? v : NaN; }, { color, width: 2.5 }));
    // The difference 1/a1 - 1/a2 is linear on each side of the threshold; bisect for its zero.
    const gap = (t) => f(0)(t) - f(1)(t);
    let lo = LZ, hi = 40;
    if (gap(hi) < 0) {
      for (let k = 0; k < 60; k++) { const m = (lo + hi) / 2; if (gap(m) > 0) lo = m; else hi = m; }
      const v = f(0)(lo), d = f(2)(lo) - v;
      meet(`${lab.pow10(Math.floor(lo)).replace(/^10/, `${(10 ** (lo % 1)).toFixed(1)}×10`)} GeV`);
      miss(v > 0 ? `${d > 0 ? '+' : '−'}${Math.abs(d).toFixed(1)}` : 'past a Landau pole');
      const a3 = 1 / (START[2] - d);
      need(v > 0 && a3 > 0 ? `${a3.toFixed(3)} (measured 0.118)` : 'none');
      if (v > 0 && lo < 18) {
        const x = p.X(lo), y = p.Y(v), y3 = p.Y(Math.max(f(2)(lo), 0));
        const { ctx } = s; ctx.strokeStyle = c.ink; ctx.lineWidth = 2;
        if (Math.abs(y3 - y) > 9) { ctx.setLineDash([3, 4]); ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x, y3); ctx.stroke(); ctx.setLineDash([]); }
        ctx.beginPath(); ctx.arc(x, y, 9, 0, 7); ctx.stroke();
      }
    } else { meet('never'); miss('none'); need('none'); }
  });
}
