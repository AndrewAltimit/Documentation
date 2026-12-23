// Base-rate arithmetic for a detection rule. Expected values, not a simulation:
// alerts = attacks x TPR + benign x FPR, precision = true alerts / all alerts.
// When alerts exceed capacity, a random subset is investigated.
const TPR = 0.9;
export function triage({ events, attacks, fpr, capacity, both }) {
  const t = both ? TPR * TPR : TPR, f = both ? fpr * fpr : fpr;
  const tp = attacks * t, fp = (events - attacks) * f, alerts = tp + fp;
  return { tp, fp, alerts, precision: tp / alerts, seen: tp * Math.min(1, capacity / alerts) };
}

export default function (lab) {
  const [l, r] = lab.row(2);
  const s = lab.canvas({ parent: l, aspect: 0.8, minHeight: 280, maxHeight: 380, label: 'Alert precision against false-positive rate' });
  const g = lab.canvas({ parent: r, aspect: 0.8, minHeight: 280, maxHeight: 380, label: 'Alerts per day against false-positive rate, with the capacity of the team' });
  const big = (n) => (n >= 1e9 ? `${+(n / 1e9).toPrecision(2)}B` : n >= 1e6 ? `${+(n / 1e6).toPrecision(2)}M` : n >= 1e3 ? `${+(n / 1e3).toPrecision(2)}k` : n >= 10 ? `${Math.round(n)}` : `${+n.toPrecision(2)}`);
  const pct = (v) => (v >= 0.1 ? `${Math.round(100 * v)}%` : `${+(100 * v).toPrecision(2)}%`);
  const rate = (f) => `1 in ${big(1 / f)}`;
  const ev = lab.slider({ label: 'Events examined per day', min: 5, max: 9, step: 0.1, value: 7, format: (v) => big(10 ** v) });
  const at = lab.slider({ label: 'Malicious events per day', min: 1, max: 100, step: 1, value: 10 });
  const fp = lab.slider({ label: 'False-positive rate', min: -7, max: -2, step: 0.05, value: -4, format: (v) => rate(10 ** v) });
  const cap = lab.slider({ label: 'Alerts the team can work per day', min: 10, max: 1000, step: 10, value: 200 });
  const both = lab.toggle({ label: 'Alert only when two independent signals agree' });
  const o1 = lab.readout('Alerts per day'), o2 = lab.readout('Precision'), o3 = lab.readout('False alerts per real one'), o4 = lab.readout('Attacks investigated');

  lab.draw(() => {
    const c = lab.colors;
    const at0 = (fpr) => triage({ events: 10 ** ev.value, attacks: at.value, fpr, capacity: cap.value, both: both.value });
    const f = 10 ** fp.value, now = at0(f);
    const x = [1e-7, 1e-2], xfmt = (v) => lab.pow10(Math.log10(v));
    s.clear();
    const p = s.plot({ x, y: [0, 1], log: 'x', xlabel: 'false-positive rate of one signal', ylabel: 'alerts that are real', xfmt, yfmt: (v) => `${Math.round(100 * v)}%` });
    p.area((v) => at0(v).precision, { color: c.c1, alpha: 0.12 });
    p.line((v) => at0(v).precision, { color: c.c1, width: 2.6 });
    p.vline(f);
    s.dot(p.X(f), p.Y(now.precision), 6, c.c1);
    const under = now.precision > 0.5 && f > 1e-6, lft = under || f > 1e-3; // under a high curve, above a low one
    s.text(pct(now.precision), p.X(f) + (lft ? -10 : 10), under ? p.Y(now.precision) + 24 : Math.max(p.Y(now.precision) - 10, p.box.y + 28), { weight: 650, size: 15, align: lft ? 'right' : 'left' });

    const ctx = g.clear();
    const q = g.plot({ x, y: [1, 1e7], log: 'xy', xlabel: 'false-positive rate of one signal', ylabel: 'alerts per day', xfmt, yfmt: big });
    ctx.globalAlpha = 0.1; ctx.fillStyle = c.c3;
    ctx.fillRect(q.box.x, q.Y(cap.value), q.box.w, q.box.y + q.box.h - q.Y(cap.value));
    ctx.globalAlpha = 1;
    q.hline(cap.value, { color: c.c3 });
    g.text('within capacity', q.box.x + 8, q.Y(cap.value) + 17, { color: c.ink2, size: 12 });
    q.line((v) => at0(v).alerts, { color: c.c2, width: 2.6 });
    q.vline(f);
    g.dot(q.X(f), q.Y(now.alerts), 6, c.c2);
    g.text(big(now.alerts), q.X(f) - 10, q.Y(now.alerts) - 10, { weight: 650, size: 15, align: 'right' });

    o1(big(now.alerts)); o2(pct(now.precision)); o3(big(now.fp / now.tp));
    o4(`${+now.seen.toPrecision(2)} of ${at.value}`);
  });
}
