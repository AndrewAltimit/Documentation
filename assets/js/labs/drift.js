// One feature, forty daily windows. A change starts on day 20. Each day is compared
// with the training reference by PSI over the reference's ten deciles and by the
// Kolmogorov-Smirnov statistic (against the exact reference CDF, alpha = 0.05).
// Labels follow P(y=1|x) = sigmoid(3(x - b)); the frozen model predicts 1 when x > 0.
const DAYS = 40, ONSET = 20, B = 10;
// Decile edges of a standard normal.
const EDGES = [-1.281552, -0.841621, -0.524401, -0.253347, 0, 0.253347, 0.524401, 0.841621, 1.281552];
const BINS = 640, LO = -8, HI = 8;             // fine grid for the empirical CDF

/** Standard normal CDF (Abramowitz and Stegun 7.1.26, error below 1.5e-7). */
function cdf(x) {
  const t = 1 / (1 + 0.3275911 * Math.abs(x) / Math.SQRT2);
  const e = 1 - t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * Math.exp(-x * x / 2);
  return 0.5 * (1 + Math.sign(x) * e);
}
const pdf = (x, m = 0, s = 1) => Math.exp(-0.5 * ((x - m) / s) ** 2) / (s * Math.sqrt(2 * Math.PI));
const GRID = Array.from({ length: BINS + 1 }, (_, i) => cdf(LO + ((HI - LO) * i) / BINS));

export default function (lab) {
  const [a, b] = lab.row(2);
  const dist = lab.canvas({ parent: a, height: 390, label: 'Feature distribution in training and in the most recent window, with decile bins' });
  const time = lab.canvas({ parent: b, height: 390, label: 'Daily PSI and model accuracy over forty days, with a change on day 20' });
  const kind = lab.select({ label: 'What changes on day 20', value: 'mean', options: [['mean', 'The average moves'], ['spread', 'The spread grows'], ['concept', 'Only the right answer changes'], ['none', 'Nothing']] });
  const size = lab.slider({ label: 'Size of change (SDs)', min: 0, max: 1.5, step: 0.05, value: 0.5, format: (v) => v.toFixed(2) });
  const logN = lab.slider({ label: 'Rows per day', min: 2, max: 4, step: 0.1, value: 3, format: (v) => Math.round(10 ** v).toLocaleString('en-US') });
  lab.legend([['c1', 'Training reference'], ['c2', 'Live data'], ['c3', 'Accuracy (needs labels)']]);
  const rPsi = lab.readout('Mean PSI before / after');
  const rKs = lab.readout('Days the KS test rejects, before / after');
  const rAcc = lab.readout('Accuracy before / after');
  let key = '', days = [];

  function simulate() {
    const n = Math.round(10 ** logN.value), d = size.value;
    const rand = lab.rng(11);
    const crit = 1.3581 / Math.sqrt(n);
    days = [];
    for (let day = 0; day < DAYS; day++) {
      const on = day >= ONSET;
      const mu = on && kind.value === 'mean' ? d : 0;
      const sd = on && kind.value === 'spread' ? 1 + d : 1;
      const edge = on && kind.value === 'concept' ? d : 0;
      const bin = new Float64Array(B), fine = new Float64Array(BINS);
      let right = 0;
      for (let i = 0; i < n; i++) {
        const x = mu + sd * Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());
        let k = 0; while (k < B - 1 && x > EDGES[k]) k++;
        bin[k]++;
        fine[lab.clamp(Math.floor(((x - LO) / (HI - LO)) * BINS), 0, BINS - 1)]++;
        const y = rand() < 1 / (1 + Math.exp(-3 * (x - edge)));
        if (y === x > 0) right++;
      }
      let psi = 0;
      for (const c of bin) { const p = Math.max(c / n, 1e-4); psi += (p - 1 / B) * Math.log(p * B); }
      let cum = 0, ks = 0;
      for (let i = 0; i < BINS; i++) { cum += fine[i]; ks = Math.max(ks, Math.abs(cum / n - GRID[i + 1])); }
      days.push({ psi, reject: ks > crit, acc: right / n, bin: Array.from(bin, (c) => c / n) });
    }
  }

  lab.draw(() => {
    const k = [kind.value, size.value, logN.value].join();
    if (k !== key) { key = k; simulate(); }
    const c = lab.colors;
    const last = days[DAYS - 1], d = size.value;
    const mu = kind.value === 'mean' ? d : 0, sd = kind.value === 'spread' ? 1 + d : 1;

    dist.clear();
    const top = dist.plot({ x: [-4, 4], y: [0, 0.45], xlabel: 'feature value (training SDs)', ylabel: 'density', yticks: 3, box: { x: 0, y: 0, w: dist.w, h: 215 } });
    EDGES.forEach((e) => top.vline(e, { dash: [], color: c.grid }));
    top.area((x) => pdf(x), { color: c.c1 }); top.line((x) => pdf(x), { color: c.c1 });
    top.line((x) => pdf(x, mu, sd), { color: c.c2 });
    const peak = Math.max(0.3, ...last.bin);
    const bars = dist.plot({ x: [0, B], y: [0, peak], xlabel: 'reference decile', ylabel: 'share of rows on day 40', xticks: [], yticks: 3, yfmt: (v) => `${Math.round(v * 100)}%`, box: { x: 0, y: 215, w: dist.w, h: 175 } });
    const { ctx } = dist;
    last.bin.forEach((v, i) => { ctx.fillStyle = c.c2; ctx.fillRect(bars.X(i) + 2, bars.Y(v), bars.X(1) - bars.X(0) - 4, bars.Y(0) - bars.Y(v)); });
    bars.hline(1 / B, { color: c.c1, dash: [6, 4] });

    time.clear();
    const hi = Math.max(0.4, 1.1 * Math.max(...days.map((q) => q.psi)));
    const p = time.plot({ x: [0, DAYS], y: [0, hi], ylabel: 'PSI (filled: KS test rejects)', yticks: 4, box: { x: 0, y: 0, w: time.w, h: 205 } });
    p.vline(ONSET);
    [0.1, 0.25].forEach((v) => { p.hline(v); time.text(String(v), p.X(0) + 4, p.Y(v) - 5, { color: c.ink2, size: 12 }); });
    p.line(days.map((q, i) => [i + 0.5, q.psi]), { color: c.c2, width: 1.5 });
    days.forEach((q, i) => {
      time.dot(p.X(i + 0.5), p.Y(q.psi), 4, q.reject ? c.c2 : c.bg, false);
      Object.assign(time.ctx, { strokeStyle: c.c2, lineWidth: 1.5 });
      time.ctx.stroke();                          // outline the same circle
    });
    const acc = time.plot({ x: [0, DAYS], y: [0.5, 1], xlabel: 'day', ylabel: 'accuracy of the frozen model', yticks: 3, yfmt: (v) => `${Math.round(v * 100)}%`, box: { x: 0, y: 205, w: time.w, h: 185 } });
    acc.vline(ONSET, { label: 'change' });
    acc.line(days.map((q, i) => [i + 0.5, q.acc]), { color: c.c3 });

    const mean = (f, from, to) => days.slice(from, to).reduce((s, q) => s + f(q), 0) / (to - from);
    const pair = (f, show) => `${show(mean(f, 0, ONSET))} / ${show(mean(f, ONSET, DAYS))}`;
    rPsi(pair((q) => q.psi, (v) => v.toFixed(3)));
    rKs(pair((q) => (q.reject ? ONSET : 0), (v) => `${Math.round(v)} of ${ONSET}`));
    rAcc(pair((q) => q.acc, (v) => `${(100 * v).toFixed(1)}%`));
  });
}
