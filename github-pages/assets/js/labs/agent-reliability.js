// A task is n steps that must all come out right. Each attempt at a step is correct with
// probability p. A check catches a wrong attempt with probability d and the step is retried,
// at most r times; when the retries run out the agent stops and says so. Steps are independent
// and the check never rejects correct work. Closed forms below; the grid is a simulation.
export function model(p, d, r) {
  const c = (1 - p) * d;                       // wrong and caught
  let A = 0;                                   // expected attempts per step
  for (let i = 0; i <= r; i++) A += c ** i;
  return { q: p * A, silent: (1 - p) * (1 - d) * A, stop: c ** (r + 1), A };
}
export function outcome(m, n) {
  const ok = m.q ** n, alive = (1 - m.stop) ** n;
  let reached = 0;
  for (let j = 0; j < n; j++) reached += (1 - m.stop) ** j;
  return { ok, wrong: Math.max(0, alive - ok), stopped: 1 - alive, calls: m.A * reached };
}
const pct = (x) => `${(100 * x).toFixed(x > 0.995 && x < 1 ? 1 : 0)}%`;

export default function (lab) {
  const [a, b] = lab.row(2);
  const g = lab.canvas({ parent: a, aspect: 0.86, maxHeight: 380, minHeight: 280, label: 'Probability of finishing the whole task correctly against number of steps, with and without checks' });
  const s = lab.canvas({ parent: b, aspect: 0.86, maxHeight: 380, minHeight: 280, label: 'Forty simulated runs, one per row, showing where each went wrong or stopped' });
  const p = lab.slider({ label: 'Success per attempt', min: 0.8, max: 0.999, step: 0.001, value: 0.95, format: (v) => `${(100 * v).toFixed(1)}%` });
  const n = lab.slider({ label: 'Steps in the task', min: 1, max: 100, step: 1, value: 30 });
  const d = lab.slider({ label: 'Errors the check catches', min: 0, max: 1, step: 0.01, value: 0.8, format: pct });
  const r = lab.slider({ label: 'Retries per step', min: 0, max: 4, step: 1, value: 1 });
  let seed = 3;
  lab.button('Run again', () => { seed++; });
  lab.legend([['c1', 'Correct'], ['c2', 'Undetected error'], ['c3', 'Caught, retries exhausted']]);
  const o0 = lab.readout('No checks'), o1 = lab.readout('With checks'), o2 = lab.readout('Wrong but reported done'), o3 = lab.readout('Stopped and said so'), o4 = lab.readout('Attempts per task');

  lab.draw(() => {
    const c = lab.colors, m = model(p.value, d.value, r.value), out = outcome(m, n.value);
    g.clear();
    const P = g.plot({ x: [0, 100], y: [0, 1], xlabel: 'steps in the task', ylabel: 'whole task correct', yfmt: (v) => `${Math.round(v * 100)}%`, xticks: 5 });
    P.line((x) => p.value ** x, { color: c.ink3, dash: [6, 5] });
    P.line((x) => m.q ** x, { color: c.c1, width: 3 });
    P.vline(n.value);
    P.points([[n.value, p.value ** n.value]], { color: c.ink3, r: 5 });
    P.points([[n.value, out.ok]], { color: c.c1, r: 6 });
    // Label each curve where the two are well apart, otherwise only near the marker.
    const lx = Math.min(78, Math.max(n.value + 4, 8));
    g.text('with checks', P.X(lx), Math.max(P.Y(m.q ** lx) - 10, P.box.y + 12), { color: c.c1, weight: 600 });
    if (P.Y(p.value ** lx) - P.Y(m.q ** lx) > 24) g.text('no checks', P.X(lx), P.Y(p.value ** lx) - 8, { color: c.ink2 });

    const ctx = s.clear(), rows = 40, rng = lab.rng(seed);
    const L = 6, T = 26, W = s.w - 12 - 62, H = s.h - T - 24, cw = W / n.value, ch = H / rows;
    const runs = Array.from({ length: rows }, () => {
      const cells = [];
      for (let j = 0; j < n.value; j++) {
        let state = 'stop';
        for (let k = 0; k <= r.value && state === 'stop'; k++) state = rng() < p.value ? 'ok' : rng() < d.value ? 'stop' : 'bad';
        cells.push(state);
        if (state === 'stop') break;
      }
      const end = cells.includes('stop') ? 'stopped' : cells.includes('bad') ? 'wrong' : 'correct';
      return { cells, end };
    }).sort((x, y) => ['correct', 'wrong', 'stopped'].indexOf(x.end) - ['correct', 'wrong', 'stopped'].indexOf(y.end));
    s.text('40 simulated runs, one per row', L, 14, { color: c.ink2 });
    const count = { correct: 0, wrong: 0, stopped: 0 };
    runs.forEach((run, i) => {
      count[run.end]++;
      let bad = false;
      run.cells.forEach((k, j) => {
        bad ||= k === 'bad';
        ctx.fillStyle = k === 'stop' ? c.c3 : bad ? c.c2 : c.c1;
        ctx.globalAlpha = k === 'ok' ? (bad ? 0.3 : 0.4) : 1;
        ctx.fillRect(L + j * cw, T + i * ch, Math.max(cw - (cw > 5 ? 1 : 0), 0.8), ch - 1.5);
      });
    });
    ctx.globalAlpha = 1;
    let y = 0;
    for (const k of ['correct', 'wrong', 'stopped']) {
      if (!count[k]) continue;
      const mid = T + (y + count[k] / 2) * ch;
      s.text(String(count[k]), L + W + 8, mid - 1, { weight: 700, size: 15 });
      s.text(k, L + W + 8, mid + 13, { color: c.ink2, size: 12 });
      y += count[k];
    }
    s.text('step 1', L, s.h - 7, { color: c.ink2, size: 12 });
    s.text(`step ${n.value}`, L + W, s.h - 7, { color: c.ink2, size: 12, align: 'right' });
    o0(pct(p.value ** n.value)); o1(pct(out.ok)); o2(pct(out.wrong)); o3(pct(out.stopped)); o4(out.calls.toFixed(1));
  });
}
