// Two groups scored by a perfectly calibrated model: P(Y = 1 | score = s) = s in both.
// Scores follow Beta(k p, k (1 - p)), whose mean is the base rate p, so calibration holds by
// construction. Each policy picks a threshold per group; rates are integrals of the density.
const K = 5, n = 1000;
const POLICIES = {
  same: ['One threshold for everyone', null],
  parity: ['Equal selection rates', 'sel'],
  tpr: ['Equal true-positive rates', 'tpr'],
  fpr: ['Equal false-positive rates', 'fpr'],
};
function density(p) {
  const d = Array.from({ length: n }, (_, i) => { const s = (i + 0.5) / n; return s ** (K * p - 1) * (1 - s) ** (K * (1 - p) - 1); });
  const z = d.reduce((a, b) => a + b, 0);
  return d.map((v) => v / z);
}
function rates(d, t) {
  let sel = 0, tp = 0, pos = 0;
  d.forEach((v, i) => { const s = (i + 0.5) / n, w = Math.min(1, Math.max(0, i + 1 - t * n)); sel += w * v; tp += w * v * s; pos += v * s; });
  return { sel, tpr: tp / pos, fpr: (sel - tp) / (1 - pos), ppv: sel > 1e-9 ? tp / sel : 1 };
}
function match(d, key, goal) {
  let lo = 0, hi = 1;
  for (let i = 0; i < 40; i++) { const m = (lo + hi) / 2; if (rates(d, m)[key] > goal) lo = m; else hi = m; }
  return (lo + hi) / 2;
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const h = lab.canvas({ parent: left, aspect: 0.85, minHeight: 300, maxHeight: 380, label: 'Score distributions of groups A and B with their thresholds' });
  const b = lab.canvas({ parent: right, aspect: 0.85, minHeight: 300, maxHeight: 380, label: 'Selection rate, true-positive rate, false-positive rate and precision for each group' });
  const policy = lab.select({ label: 'Rule', options: Object.entries(POLICIES).map(([k, v]) => [k, v[0]]) });
  const cut = lab.slider({ label: 'Threshold for group A', min: 0.1, max: 0.9, step: 0.01, value: 0.5, format: (v) => v.toFixed(2) });
  const base = lab.slider({ label: 'Base rate of group B', min: 0.15, max: 0.8, step: 0.01, value: 0.3, format: (v) => `${Math.round(v * 100)}%` });
  lab.legend([['c1', 'Group A (base rate 50%)'], ['c2', 'Group B']]);
  const tOut = lab.readout('Threshold for group B');
  const gap = lab.readout('Largest gap between groups');

  lab.draw(() => {
    const k = lab.colors, key = POLICIES[policy.value][1];
    const dA = density(0.5), dB = density(base.value), rA = rates(dA, cut.value);
    const tB = key ? match(dB, key, rA[key]) : cut.value, rB = rates(dB, tB);

    h.clear();
    const half = h.h / 2;
    [[dA, cut.value, k.c1, 'A'], [dB, tB, k.c2, 'B']].forEach(([d, t, col, name], i) => {
      const pts = d.map((v, j) => [(j + 0.5) / n, v * n]);
      const p = h.plot({ x: [0, 1], y: [0, 3], yticks: [], xlabel: i ? 'score = probability of a good outcome' : '', ylabel: ' ', box: { x: -34, y: i * half - (i ? 14 : 0), w: h.w + 34, h: half + (i ? 14 : -14) } });
      h.text(`Group ${name}: number of people at each score`, 2, i * half + (i ? 0 : 14), { color: k.ink2 });
      p.area(pts, { color: k.ink3, alpha: 0.18 });
      p.area(pts.filter(([s]) => s >= t), { color: col, alpha: 0.5 });
      p.line(pts, { color: col });
      p.vline(t, { color: k.ink, dash: [], label: t > 0.72 ? `${t.toFixed(2)}` : `accept above ${t.toFixed(2)}` });
    });

    const ctx = b.clear(), rows = [['sel', 'Selected'], ['tpr', 'True-positive rate'], ['fpr', 'False-positive rate'], ['ppv', 'Precision of selection']];
    const rowH = b.h / 4, X = 8, room = b.w - 60;
    let worst = ['', 0];
    rows.forEach(([r, name], i) => {
      const y = i * rowH + 18, d = Math.abs(rA[r] - rB[r]);
      if (d > worst[1]) worst = [name.toLowerCase(), d];
      b.text(name, X, y, { weight: 600 });
      b.text(d < 0.005 ? 'equal' : `gap ${(100 * d).toFixed(0)} points`, b.w - 8, y, { align: 'right', color: k.ink2 });
      [[rA[r], k.c1, 'A'], [rB[r], k.c2, 'B']].forEach(([v, col, g], j) => {
        const yy = y + 8 + j * 21, bh = 16;
        ctx.fillStyle = k.grid; ctx.fillRect(X + 16, yy, room - 16, bh);
        ctx.fillStyle = col; ctx.fillRect(X + 16, yy, (room - 16) * v, bh);
        b.text(g, X, yy + bh / 2, { base: 'middle', color: k.ink2 });
        b.text(`${(100 * v).toFixed(0)}%`, b.w - 8, yy + bh / 2, { align: 'right', base: 'middle' });
      });
    });
    tOut(tB.toFixed(2));
    gap(worst[1] < 0.005 ? 'none' : `${(100 * worst[1]).toFixed(0)} points (${worst[0]})`);
  });
}
