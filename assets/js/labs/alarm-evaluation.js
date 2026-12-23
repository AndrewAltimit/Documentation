// CloudWatch "M out of N" alarm evaluation on synthetic one-minute data: the alarm is in ALARM whenever at least M of
// the last N datapoints are above the threshold. The incident starts at minute 150.
const T = 240, START = 150;
export function series(rng) {
  const out = [];
  let hump = 0;
  for (let i = 0; i < T; i++) {
    if (rng() < 0.035) hump = 1.2 + 2.2 * rng();            // a short blip, one or two minutes long
    const base = 0.35 + 0.3 * rng() * rng() + 0.15 * Math.sin(i / 19);
    const inc = i >= START ? 2.1 * (1 - Math.exp(-(i - START) / 4)) + 0.9 * (rng() - 0.5) * Math.min(1, (i - START) / 6) : 0;
    out.push(Math.max(0, base + hump + inc));
    hump = hump > 0 && rng() < 0.35 ? hump * 0.8 : 0;
  }
  return out;
}
export function evaluate(data, thr, m, n) {
  return data.map((_, i) => data.slice(Math.max(0, i - n + 1), i + 1).filter((v) => v > thr).length >= m);
}

export default function (lab) {
  const s = lab.canvas({ aspect: 0.46, minHeight: 300, maxHeight: 380, label: 'Error rate per minute with threshold, and the alarm state underneath' });
  let seed = 4, data = series(lab.rng(seed));
  const n = lab.slider({ label: 'Evaluation periods (N)', min: 1, max: 15, step: 1, value: 1, format: String, onInput: () => { if (m.value > n.value) m.value = n.value; } });
  const m = lab.slider({ label: 'Datapoints to alarm (M)', min: 1, max: 15, step: 1, value: 1, format: String, onInput: () => { if (m.value > n.value) n.value = m.value; } });
  const thr = lab.slider({ label: 'Threshold', min: 0.4, max: 4, step: 0.1, value: 1, format: (v) => `${v.toFixed(1)}%` });
  lab.button('Another day', () => { seed += 1; data = series(lab.rng(seed)); });
  const falseN = lab.readout('False alarms before the incident'), delay = lab.readout('Incident detected after');

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear();
    const on = evaluate(data, thr.value, m.value, n.value);
    const p = s.plot({ x: [0, T], y: [0, 5], box: { x: 0, y: 0, w: s.w, h: s.h - 44 }, xlabel: 'minutes', ylabel: 'error rate (%)' });
    p.area([[START, 5], [T, 5]], { color: c.c4, alpha: 0.12 });
    p.line(data.map((v, i) => [i, v]), { color: c.c1, width: 1.6 });
    p.points(data.map((v, i) => [i, v]).filter((d) => d[1] > thr.value), { color: c.c2, r: 2.6, ring: false });
    p.hline(thr.value, { color: c.c2 });
    p.vline(START, { label: 'incident starts' });
    const y = s.h - 34, w = p.box.w / T;
    on.forEach((a, i) => { ctx.fillStyle = a ? c.c2 : lab.mix(c.bg, c.c3, 0.35); ctx.fillRect(p.X(i), a ? y : y + 9, w + 0.5, a ? 14 : 5); });
    s.text('alarm state: tall bar = ALARM, thin line = OK', p.box.x, y + 29, { size: 12.5, color: c.ink2 });
    const rises = on.map((a, i) => a && !on[i - 1]);
    const first = on.findIndex((a, i) => a && i >= START);
    falseN(rises.filter((r, i) => r && i < START).length);
    delay(first < 0 ? 'never' : `${first - START + 1} min`);
  });
}
