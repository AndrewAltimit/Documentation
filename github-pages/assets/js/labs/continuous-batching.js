// Discrete simulation of LLM request scheduling. Same 24 requests, two policies:
// static batching (fill the batch, run until its longest member ends) and
// continuous batching (after every decode step, finished requests leave and waiting ones join).
// Cost model per step: 18 ms + 0.4 ms per decoding request; prefill 0.12 ms per prompt token.
const N = 24, STEP = 0.018, PER = 0.0004, PREFILL = 0.00012;

export function makeTrace(rand, rate, spread) {
  let t = 0;
  return Array.from({ length: N }, (_, id) => {
    if (id) t -= Math.log(1 - rand()) / rate;
    // Log-normal output lengths with fixed mean of about 120 tokens.
    const z = Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());
    return { id, at: t, prompt: Math.round(200 + 1300 * rand()), out: Math.max(4, Math.round(120 * Math.exp(spread * z - (spread * spread) / 2))) };
  });
}

export function simulate(reqs, slots, continuous) {
  const queue = reqs.map((r) => ({ ...r, left: r.out }));
  const run = Array(slots).fill(null), bars = [];
  let t = 0, busy = 0, first = 0;
  while (queue.length || run.some(Boolean)) {
    const empty = run.every((r) => !r);
    if (empty && queue[0].at > t) t = queue[0].at;
    let pre = 0;
    const joined = [];
    if (continuous || empty) {
      for (let i = 0; i < slots; i++) {
        if (!run[i] && queue.length && queue[0].at <= t) { run[i] = queue.shift(); run[i].start = t; run[i].slot = i; pre += run[i].prompt * PREFILL; joined.push(run[i]); }
      }
    }
    if (pre) {
      t += pre;                                  // prefill emits the first token
      joined.forEach((r) => { r.first = t; r.left -= 1; first += t - r.at; });
    }
    const act = run.filter((r) => r && r.left > 0);
    const dt = STEP + PER * act.length;
    if (act.length) { t += dt; busy += dt * act.length; act.forEach((r) => { r.left -= 1; }); }
    run.forEach((r) => { if (r && r.left <= 0 && !r.end) { r.end = t; bars.push(r); } });
    if (continuous) run.forEach((r, i) => { if (r?.end) run[i] = null; });
    else if (run.every((r) => !r || r.end)) run.forEach((r, i) => { if (r) { r.release = t; run[i] = null; } });
  }
  const tokens = reqs.reduce((a, r) => a + r.out, 0);
  return { bars, end: t, thr: tokens / t, ttft: first / reqs.length, use: busy / (t * slots) };
}

export default function (lab) {
  const top = lab.canvas({ height: 206, label: 'Timeline of batch slots under static batching' });
  const bot = lab.canvas({ height: 206, label: 'Timeline of batch slots under continuous batching' });
  let seed = 14;
  const rate = lab.slider({ label: 'Arrival rate', min: 0.5, max: 8, step: 0.5, value: 4, format: (v) => `${v.toFixed(1)} req/s` });
  const slots = lab.slider({ label: 'Batch slots', min: 1, max: 6, step: 1, value: 4, format: (v) => String(v) });
  const spread = lab.slider({ label: 'Length variation', min: 0, max: 1.4, step: 0.1, value: 0.9, format: (v) => (v === 0 ? 'none' : v < 0.6 ? 'low' : v < 1 ? 'typical' : 'high') });
  lab.button('New requests', () => { seed += 1; });
  lab.legend([['c2', 'Prefill'], ['c1', 'Decode'], ['line-2', 'Finished, slot still held']]);
  const thr = lab.readout('Tokens/s, static → continuous');
  const tt = lab.readout('Mean time to first token');
  const use = lab.readout('Slots doing useful decode');

  const gantt = (s, title, r, n, T) => {
    const c = lab.colors;
    s.clear();
    const { ctx } = s;
    const x0 = 6, x1 = s.w - 10, y0 = 28, y1 = s.h - 38, h = Math.min((y1 - y0) / n, 34);
    const X = (t) => x0 + ((x1 - x0) * t) / T;
    s.text(title, x0, 16, { weight: 650, size: 14 });
    s.text(`all done at ${r.end.toFixed(1)} s`, x1, 16, { align: 'right', color: c.ink2, size: 13 });
    ctx.lineWidth = 1;
    lab.ticks(0, T, s.w < 480 ? 5 : 9).forEach((t) => {
      ctx.strokeStyle = c.grid; ctx.beginPath(); ctx.moveTo(X(t), y0); ctx.lineTo(X(t), y0 + n * h); ctx.stroke();
      s.text(lab.fmt(t), X(t), y0 + n * h + 15, { align: t ? 'center' : 'left', color: c.ink2, size: 12 });
    });
    s.text('time (s)', (x0 + x1) / 2, y0 + n * h + 31, { align: 'center', color: c.ink2, size: 12 });
    for (let i = 0; i < n; i++) { ctx.strokeStyle = c.line; ctx.strokeRect(x0, y0 + i * h + 2, x1 - x0, h - 4); }
    r.bars.forEach((b) => {
      const y = y0 + b.slot * h + 2, box = (a, z, col) => { ctx.fillStyle = col; ctx.fillRect(X(a), y, Math.max(X(z) - X(a), 1), h - 4); };
      box(b.start, b.first, c.c2);
      box(b.first, b.end, c.c1);
      if (b.release > b.end) box(b.end, b.release, c.line2);
      ctx.strokeStyle = c.bg; ctx.lineWidth = 1.5; ctx.strokeRect(X(b.start), y, Math.max(X(b.end) - X(b.start), 1), h - 4);
      const w = X(b.end) - X(b.first);
      if (w > 20 && h > 18) s.text(String(b.id + 1), X(b.first) + w / 2, y + (h - 4) / 2 + 1, { align: 'center', base: 'middle', color: c.bg, weight: 650, size: 12 });
    });
  };

  lab.draw(() => {
    const trace = makeTrace(lab.rng(seed), rate.value, spread.value), n = slots.value;
    const a = simulate(trace, n, false), b = simulate(trace, n, true);
    const T = Math.max(a.end, b.end) * 1.01;
    gantt(top, 'Static batching', a, n, T);
    gantt(bot, 'Continuous batching', b, n, T);
    thr(`${a.thr.toFixed(0)} → ${b.thr.toFixed(0)}`);
    tt(`${a.ttft.toFixed(1)} s → ${b.ttft.toFixed(1)} s`);
    use(`${(100 * a.use).toFixed(0)}% → ${(100 * b.use).toFixed(0)}%`);
  });
}
