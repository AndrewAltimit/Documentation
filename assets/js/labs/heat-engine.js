// Reversible air-standard cycles for one mole of a diatomic ideal gas (gamma = 1.4), cold side 300 K.
// Each leg is sampled as (V, T); P = RT/V and S = Cv ln T + R ln V. Work is the integral of P dV and
// heat the integral of T dS along the legs, so the efficiency is measured, not looked up.
export const R = 8.314462618, G = 1.4, CV = 2.5 * R, TC = 300, V1 = (R * TC) / 1e5;
const N = 60;
const iso = (T, a, b) => Array.from({ length: N + 1 }, (_, i) => [a * (b / a) ** (i / N), T]);
const adia = (T, a, b) => iso(T, a, b).map(([v]) => [v, T * (a / v) ** (G - 1)]);
const isoV = (v, a, b) => Array.from({ length: N + 1 }, (_, i) => [v, a + ((b - a) * i) / N]);
const isoP = (v, a, b) => isoV(v, a, b).map(([, T]) => [(v * T) / a, T]);
export const PRESET = { carnot: [600, 10], otto: [1500, 8], diesel: [1800, 18], brayton: [1200, 6], stirling: [900, 4] };

/** Legs of a cycle with peak temperature TH and volume ratio r, or {error}. */
export function cycle(kind, TH, r) {
  const Vs = V1 / r, T2 = TC * r ** (G - 1), need = (TH / TC) ** (1 / (G - 1));
  if (kind === 'stirling') return [['Heat at constant volume', isoV(Vs, TC, TH)], ['Expand at T_H', iso(TH, Vs, V1)], ['Cool at constant volume', isoV(V1, TH, TC)], ['Compress at T_C', iso(TC, V1, Vs)]];
  if (kind === 'carnot') {
    if (r <= need * 1.001) return { error: `Carnot needs a volume ratio above ${need.toFixed(1)} at this T_H` };
    return [['Expand at T_H, heat in', iso(TH, Vs, V1 / need)], ['Expand, no heat', adia(TH, V1 / need, V1)], ['Compress at T_C, heat out', iso(TC, V1, Vs * need)], ['Compress, no heat', adia(TC, Vs * need, Vs)]];
  }
  if (r >= need * 0.999) return { error: `Compression alone reaches ${T2.toFixed(0)} K: no room to add heat` };
  const squeeze = ['Compress, no heat', adia(TC, V1, Vs)];
  if (kind === 'otto') return [squeeze, ['Burn at constant volume', isoV(Vs, T2, TH)], ['Expand, no heat', adia(TH, Vs, V1)], ['Cool at constant volume', isoV(V1, (TH * TC) / T2, TC)]];
  const V3 = (Vs * TH) / T2;
  if (kind === 'diesel') {
    if (V3 >= V1) return { error: 'Heat addition fills the whole stroke: raise the ratio or lower T_H' };
    const T4 = TH * (V3 / V1) ** (G - 1);
    return [squeeze, ['Burn at constant pressure', isoP(Vs, T2, TH)], ['Expand, no heat', adia(TH, V3, V1)], ['Cool at constant volume', isoV(V1, T4, TC)]];
  }
  const T4 = (TH * TC) / T2, V4 = (V1 * T4) / TC;
  return [squeeze, ['Heat at constant pressure', isoP(Vs, T2, TH)], ['Expand, no heat', adia(TH, V3, V4)], ['Cool at constant pressure', isoP(V4, T4, TC)]];
}
export const S = ([v, T]) => CV * Math.log(T / TC) + R * Math.log(v / V1);
export function budget(legs) {
  let work = 0, qin = 0;
  for (const [, p] of legs) for (let i = 1; i < p.length; i++) {
    const [a, b] = [p[i - 1], p[i]];
    work += ((R * a[1]) / a[0] + (R * b[1]) / b[0]) / 2 * (b[0] - a[0]);
    qin += Math.max(0, ((a[1] + b[1]) / 2) * (S(b) - S(a)));
  }
  return { work, qin, eta: work / qin };
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const a = lab.canvas({ parent: left, aspect: 0.8, minHeight: 270, maxHeight: 360, label: 'Cycle on a pressure-volume diagram; the enclosed area is the work' });
  const b = lab.canvas({ parent: right, aspect: 0.8, minHeight: 270, maxHeight: 360, label: 'The same cycle on a temperature-entropy diagram; the enclosed area is the same work' });
  const kind = lab.select({ label: 'Cycle', options: [['otto', 'Otto (petrol engine)'], ['diesel', 'Diesel'], ['brayton', 'Brayton (gas turbine)'], ['carnot', 'Carnot'], ['stirling', 'Stirling, no regenerator']], onChange: (k) => { [TH.value, r.value] = PRESET[k]; } });
  const TH = lab.slider({ label: 'Peak temperature', min: 400, max: 2400, step: 10, value: 1500, format: (v) => `${v} K` });
  const r = lab.slider({ label: 'Volume ratio', min: 2, max: 30, step: 0.5, value: 8, format: (v) => `${v} : 1` });
  lab.legend([['c2', 'Heat in'], ['c1', 'Heat out'], ['ink3', 'No heat']]);
  const work = lab.readout('Work per cycle'), qin = lab.readout('Heat in'), eta = lab.readout('Efficiency'), lim = lab.readout('Carnot limit'), now = lab.readout('Now');
  let phase = 0.4;

  lab.draw(() => {
    const c = lab.colors, legs = cycle(kind.value, TH.value, r.value);
    a.clear(); b.clear();
    lim(`${(100 * (1 - TC / TH.value)).toFixed(1)}%`);
    if (legs.error) {
      [a, b].forEach((s) => { const words = legs.error.split(' '); let line = '', y = s.h / 2 - 20; for (const w of words) { if ((line + w).length > 34) { s.text(line, s.w / 2, y, { align: 'center', color: c.ink2, size: 14 }); y += 20; line = ''; } line += `${w} `; } s.text(line, s.w / 2, y, { align: 'center', color: c.ink2, size: 14 }); });
      [work, qin, eta, now].forEach((f) => f('none')); return;
    }
    const all = legs.flatMap(([, p]) => p), pv = ([v, T]) => [v * 1000, (R * T) / v / 1e5], ts = (q) => [S(q), q[1]];
    const span = (d, pad) => { const lo = Math.min(...d), hi = Math.max(...d); return [lo - pad * (hi - lo), hi + pad * (hi - lo)]; };
    const p = a.plot({ x: [0, Math.max(...all.map((q) => q[0])) * 1080], y: [0, Math.max(...all.map((q) => pv(q)[1])) * 1.08], xlabel: 'volume (litres per mole)', ylabel: 'pressure (bar)' });
    const t = b.plot({ x: span(all.map(S), 0.08), y: [0, TH.value * 1.1], xlabel: 'entropy (J/K per mole, from the cold start)', ylabel: 'temperature (K)' });
    [[p, pv], [t, ts]].forEach(([plot, f]) => {
      const { ctx } = plot === p ? a : b;
      ctx.beginPath(); all.forEach((q, i) => { const [x, y] = f(q); if (i) ctx.lineTo(plot.X(x), plot.Y(y)); else ctx.moveTo(plot.X(x), plot.Y(y)); }); ctx.closePath();
      ctx.globalAlpha = 0.14; ctx.fillStyle = c.accent; ctx.fill(); ctx.globalAlpha = 1;
      legs.forEach(([, q]) => { const dS = S(q[N]) - S(q[0]); plot.line(q.map(f), { width: 3, color: Math.abs(dS) < 1e-6 ? c.ink3 : dS > 0 ? c.c2 : c.c1 }); });
      const i = Math.min(3, Math.floor(phase * 4)), q = legs[i][1][Math.min(N, Math.floor((phase * 4 - i) * N))], [x, y] = f(q);
      (plot === p ? a : b).dot(plot.X(x), plot.Y(y), 7);
    });
    const e = budget(legs);
    work(`${(e.work / 1000).toFixed(2)} kJ/mol`); qin(`${(e.qin / 1000).toFixed(2)} kJ/mol`); eta(`${(100 * e.eta).toFixed(1)}%`); now(legs[Math.min(3, Math.floor(phase * 4))][0].replace('_H', 'ₕ').replace('_C', 'c').replace('Tₕ', 'peak T').replace('Tc', '300 K'));
  });
  lab.loop((dt) => { phase = (phase + dt / 7) % 1; });
}
