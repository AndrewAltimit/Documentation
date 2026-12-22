// Bayes' theorem by counting. 1,000 people are split by condition and test
// result at the expected frequencies (rounded to whole people); the readouts
// and the curve use the exact formula.
const N = 1000;
export const ppv = (p, se, sp) => (p * se) / (p * se + (1 - p) * (1 - sp));
export const npv = (p, se, sp) => ((1 - p) * sp) / ((1 - p) * sp + p * (1 - se));

export default function (lab) {
  const [l, r] = lab.row(2);
  const s = lab.canvas({ parent: l, aspect: 0.78, minHeight: 270, maxHeight: 380, label: 'One thousand people as dots, coloured by condition and outlined by test result' });
  const g = lab.canvas({ parent: r, aspect: 0.78, minHeight: 270, maxHeight: 380, label: 'Probability of having the condition after a positive test, against prevalence' });
  const pct = (v, d = 1) => `${+(100 * v).toFixed(d)}%`;
  const prev = lab.slider({ label: 'Base rate', min: -3, max: -0.3, step: 0.05, value: -2, format: (v) => pct(10 ** v, v < -1 ? 1 : 0) });
  const sens = lab.slider({ label: 'Sensitivity', min: 0.5, max: 1, step: 0.01, value: 0.9, format: (v) => pct(v) });
  const spec = lab.slider({ label: 'Specificity', min: 0.5, max: 1, step: 0.005, value: 0.91, format: (v) => pct(v) });
  const only = lab.toggle({ label: 'Keep only the positive tests' });
  lab.legend([['c2', 'Has the condition'], ['c1', 'Does not'], ['ink-3', 'Faded: tested negative']]);
  const o1 = lab.readout('Has it, given a positive'), o2 = lab.readout('Does not, given a negative'), o3 = lab.readout('Positives'), o4 = lab.readout('Odds multiplier of a positive');

  lab.draw(() => {
    const c = lab.colors, p = 10 ** prev.value, se = sens.value, sp = spec.value;
    const ill = Math.round(N * p), tp = Math.round(ill * se), fp = Math.round((N - ill) * (1 - sp));
    const ctx = s.clear();
    // Order: true positives, false positives, false negatives, true negatives.
    const cols = 40, rows = N / cols, top = 26, d = Math.min((s.w - 4) / cols, (s.h - top - 28) / rows);
    const x0 = (s.w - d * cols) / 2;
    s.text(only.value ? `${tp + fp} positive tests` : `${N.toLocaleString('en')} people, positives first`, x0, 15, { weight: 650 });
    for (let i = 0; i < N; i++) {
      const pos = i < tp + fp, has = i < tp || (pos ? false : i < fp + ill);
      if (only.value && !pos) break;
      const x = x0 + ((i % cols) + 0.5) * d, y = top + (Math.floor(i / cols) + 0.5) * d;
      ctx.globalAlpha = pos ? 1 : has ? 0.55 : 0.2;
      ctx.fillStyle = has ? c.c2 : c.c1;
      ctx.beginPath();
      if (has) ctx.rect(x - d * 0.4, y - d * 0.4, d * 0.8, d * 0.8); else ctx.arc(x, y, d * 0.38, 0, 7);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
    s.text(`${tp} true and ${fp} false positives; ${ill - tp} missed`, x0, s.h - 6, { color: c.ink2 });

    g.clear();
    const q = g.plot({ x: [0.001, 0.5], y: [0, 1], log: 'x', xlabel: 'base rate', ylabel: 'probability of the condition', yfmt: (v) => pct(v), xfmt: (v) => pct(v) });
    q.line((v) => v, { color: c.ink3, dash: [5, 4] });
    q.line((v) => ppv(v, se, sp), { color: c.c2, width: 2.6 });
    const val = ppv(p, se, sp);
    s.ctx.globalAlpha = 1;
    g.arrow(q.X(p), q.Y(p), q.X(p), q.Y(val) + 7, c.ink2, 1.6, 8);
    g.dot(q.X(p), q.Y(val), 6, c.c2);
    g.text('solid: after a positive', q.box.x + 8, q.box.y + 16, { color: c.ink, size: 13 });
    g.text(pct(val), Math.max(q.X(p) - 9, q.box.x + 52), q.Y(val) - 9, { weight: 650, size: 15, align: 'right' });
    g.text('dashed: before the test', q.box.x + 8, q.box.y + 33, { color: c.ink2, size: 13 });
    o1(pct(val)); o2(pct(npv(p, se, sp), 2)); o3(pct(p * se + (1 - p) * (1 - sp)));
    o4(sp >= 1 ? 'unlimited' : `\u00d7${lab.fmt(se / (1 - sp), 3)}`);
  });
}
