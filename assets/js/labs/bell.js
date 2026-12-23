// CHSH test on simulated pairs. Every pair gets a random setting on each side.
// Quantum: outcomes drawn from the singlet, P(A = B) = (1 - cos(a - b)) / 2.
// Local model: the pair shares a random direction L in the plane; A = sign(a.L), B = -sign(b.L),
// so E = -1 + 2|a - b|/pi. "Discard misses" lets Bob's detector fire with probability |b.L| and
// drops the rest (Gisin and Gisin 1999): the kept pairs then reproduce -cos(a - b) exactly.
const RAD = Math.PI / 180, PAIRS = [[0, 2], [0, 3], [1, 2], [1, 3]], SIGN = [1, -1, 1, 1], MAX = 1e6;
export const quantum = (d) => -Math.cos(d);
export const local = (d) => -1 + (2 * Math.acos(Math.cos(d))) / Math.PI;
/** One pair: returns A*B, or 0 when Bob's particle is missed. */
export function samplePair(a, b, model, rnd) {
  if (model === 'quantum') return rnd() < (1 - Math.cos(a - b)) / 2 ? 1 : -1;
  const L = 2 * Math.PI * rnd(), pb = Math.cos(b - L);
  if (model === 'misses' && rnd() > Math.abs(pb)) return 0;
  return -Math.sign(Math.cos(a - L)) * Math.sign(pb) || 1;
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const d = lab.canvas({ parent: left, aspect: 0.85, minHeight: 270, maxHeight: 340, drag: true, label: 'Dial with the two measurement directions of Alice and the two of Bob' });
  const e = lab.canvas({ parent: right, aspect: 0.85, minHeight: 270, maxHeight: 340, label: 'Correlation against the angle between the settings, for the quantum and the local model' });
  const s = lab.canvas({ height: 240, label: 'Running estimate of S against the number of pairs' });
  const names = ['a', "a'", 'b', "b'"];
  let ang, tally, hist, n, sent, kept, rnd = lab.rng(7);
  const step = lab.slider({ label: 'Angle between neighbours', min: 0, max: 90, step: 1, value: 45, format: (v) => `${v}°`, onInput: spread });
  const model = lab.select({ label: 'Local model', options: [['all', 'Count every pair'], ['misses', 'Discard misses']], onChange: reset });
  const outN = lab.readout('Pairs'), outQ = lab.readout('|S| quantum'), outL = lab.readout('|S| local'), outD = lab.readout('Pairs kept by local model');

  function spread() { const t = step.value; ang = [0, 2 * t, t, 3 * t]; reset(); } // a, a', b, b'
  function reset() { tally = ['quantum', 'local'].map(() => PAIRS.map(() => [0, 0])); hist = [[], []]; n = 0; sent = 0; kept = 0; run(400); }
  const E = (w, i) => (tally[w][i][1] ? tally[w][i][0] / tally[w][i][1] : 0);
  const S = (w) => PAIRS.reduce((v, _, i) => v + SIGN[i] * E(w, i), 0);
  const exact = (f) => PAIRS.reduce((v, [i, j], k) => v + SIGN[k] * f((ang[i] - ang[j]) * RAD), 0);
  function run(count) {
    for (let c = 0; c < count && n < MAX; c++) {
      const i = Math.floor(4 * rnd()), [p, q] = PAIRS[i], a = ang[p] * RAD, b = ang[q] * RAD;
      ['quantum', model.value].forEach((m, w) => {
        const r = samplePair(a, b, m, rnd);
        if (w) { sent++; if (r) kept++; }
        if (r) { tally[w][i][0] += r; tally[w][i][1]++; }
      });
      n++;
      if (n >= 20 && (!hist[0].length || n > hist[0][hist[0].length - 1][0] * 1.025)) hist.forEach((h, w) => h.push([n, Math.abs(S(w))]));
    }
  }
  spread();

  const dial = () => ({ x: d.w / 2, y: d.h / 2 + 4, R: Math.min(d.w, d.h) / 2 - 34 });
  let held = -1;
  d.pointer({
    onDown(x, y) {
      const o = dial();
      held = -1; let best = 34;
      ang.forEach((t, i) => { const r = o.R * (i < 2 ? 1 : 0.72), m = Math.hypot(o.x + r * Math.sin(t * RAD) - x, o.y - r * Math.cos(t * RAD) - y); if (m < best) { best = m; held = i; } });
      return held >= 0;
    },
    onMove(x, y) { const o = dial(); ang[held] = Math.round((Math.atan2(x - o.x, o.y - y) / RAD + 360) % 360); reset(); },
  });

  lab.draw(() => {
    const c = lab.colors, ctx = d.clear(), o = dial();
    d.text('Settings (drag the arrows)', 6, 14, { color: c.ink2 });
    ctx.strokeStyle = c.line2; ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.arc(o.x, o.y, o.R, 0, 7); ctx.stroke();
    ang.forEach((t, i) => {
      const r = o.R * (i < 2 ? 1 : 0.72), u = Math.sin(t * RAD), v = -Math.cos(t * RAD), col = i < 2 ? c.c3 : c.c5;
      d.arrow(o.x, o.y, o.x + r * u, o.y + r * v, col, i % 2 ? 2 : 3.2, 11);
      d.text(names[i], o.x + (r + 14) * u, o.y + (r + 14) * v, { color: col, align: 'center', base: 'middle', size: 16, weight: 650 });
    });
    d.text('Alice', 8, d.h - 10, { color: c.c3, weight: 650 });
    d.text('Bob', d.w - 8, d.h - 10, { color: c.c5, weight: 650, align: 'right' });

    e.clear();
    const loc = model.value === 'misses' ? quantum : local;
    const p = e.plot({ x: [0, 180], y: [-1.08, 1.08], xticks: e.w > 300 ? [0, 45, 90, 135, 180] : [0, 90, 180], yticks: [-1, -0.5, 0, 0.5, 1], xlabel: 'angle between settings (degrees)', ylabel: 'correlation E' });
    p.line((x) => quantum(x * RAD), { color: c.c1 });
    p.line((x) => loc(x * RAD), { color: c.c2, dash: [6, 5] });
    PAIRS.forEach(([i, j], k) => {
      const x = Math.acos(Math.cos((ang[i] - ang[j]) * RAD)) / RAD;
      p.points([[x, E(1, k)]], { color: c.c2, r: 5 }); p.points([[x, E(0, k)]], { color: c.c1, r: 5 });
    });

    s.clear();
    const q = s.plot({ x: [20, MAX], y: [0, 4], log: 'x', yticks: [0, 1, 2, 3, 4], xfmt: (v) => lab.pow10(Math.log10(v)), xlabel: 'pairs measured', ylabel: '|S| so far' });
    q.hline(2, { color: c.ink2, label: 'local limit 2' });
    q.hline(2 * Math.SQRT2, { color: c.ink2, label: 'quantum limit 2.83' });
    q.line(hist[1], { color: c.c2 }); q.line(hist[0], { color: c.c1 });
    outN(n.toLocaleString('en'));
    outQ(`${Math.abs(S(0)).toFixed(3)} (exact ${Math.abs(exact(quantum)).toFixed(3)})`);
    outL(`${Math.abs(S(1)).toFixed(3)} (exact ${Math.abs(exact(loc)).toFixed(3)})`);
    outD(`${((100 * kept) / Math.max(sent, 1)).toFixed(0)}%`);
  });
  lab.legend([['c1', 'Quantum singlet'], ['c2', 'Local hidden-variable model']]);
  lab.loop((dt) => run(Math.min(Math.ceil(Math.max(n * dt * 0.9, 2)), 20000)));
  lab.button('Restart', () => reset());
}
