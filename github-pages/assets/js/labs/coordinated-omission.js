// The same server measured by two load generators. The server handles one request at a time in 2 ms, first come first
// served, and freezes once at t = 10 s. Open loop: requests arrive at a fixed rate whatever happens. Closed loop: each
// of n connections sends, waits for the reply, then pauses so that a healthy server sees the same rate.
const SERVICE = 0.002, FREEZE_AT = 10, TEST = 30;

/** Returns [[send time, latency], ...] in seconds, for requests sent during the test. */
export function run(kind, rate, conns, freeze) {
  const out = [];
  let free = 0;                                                         // when the server is next idle
  const serve = (t) => {
    let start = Math.max(t, free);
    if (start < FREEZE_AT + freeze && start + SERVICE > FREEZE_AT) start = FREEZE_AT + freeze;   // caught by the freeze
    free = start + SERVICE;
    return free;
  };
  if (kind === 'open') {
    for (let i = 0; i < rate * TEST; i++) { const t = i / rate; out.push([t, serve(t) - t]); }
    return out;
  }
  const cycle = conns / rate, next = Array.from({ length: conns }, (_, i) => i / rate);
  for (;;) {
    let j = 0;
    for (let i = 1; i < conns; i++) if (next[i] < next[j]) j = i;       // earliest sender goes first
    const t = next[j];
    if (t >= TEST) return out;
    const done = serve(t);
    out.push([t, done - t]);
    next[j] = Math.max(t + cycle, done);                                // the schedule slips: this is the omission
  }
}
export function quantile(rows, q) {
  const v = rows.map((r) => r[1]).sort((a, b) => a - b);
  return v[Math.min(v.length - 1, Math.ceil(q * v.length) - 1)];
}
const ms = (x) => (x >= 1 ? `${x.toFixed(2)} s` : `${+(x * 1000).toPrecision(3)} ms`);

export default function (lab) {
  const [l, r] = lab.row(2);
  const a = lab.canvas({ parent: l, aspect: 0.85, minHeight: 280, maxHeight: 360, label: 'Latency of each request against the time it was sent, for both generators' });
  const b = lab.canvas({ parent: r, aspect: 0.85, minHeight: 280, maxHeight: 360, label: 'Latency percentiles reported by each generator' });
  const freeze = lab.slider({ label: 'Server freezes for', min: 0, max: 8, step: 0.1, value: 3, format: (v) => `${v.toFixed(1)} s` });
  const conns = lab.slider({ label: 'Closed-loop connections', min: 0, max: 7, step: 1, value: 2, format: (v) => String(2 ** v) });
  const rate = lab.slider({ label: 'Target rate', min: 20, max: 300, step: 20, value: 100, format: (v) => `${v} req/s` });
  const o1 = lab.readout('Closed loop: p99'), o2 = lab.readout('slower than 100 ms'), o3 = lab.readout('Open loop: p99'), o4 = lab.readout('slower than 100 ms');

  lab.draw(() => {
    const c = lab.colors;
    const open = run('open', rate.value, 0, freeze.value), closed = run('closed', rate.value, 2 ** conns.value, freeze.value);
    a.clear();
    const hi = Math.max(1, freeze.value * 1.15);
    const p = a.plot({ x: [0, TEST], y: [0, hi], xlabel: 'time the request was sent (s)', ylabel: 'latency (s)' });
    p.points(open.filter((_, i) => i % Math.ceil(rate.value / 40) === 0), { color: c.c1, r: 2, ring: false });
    p.points(closed.filter((q) => q[1] > 0.1), { color: c.c2, r: 4, ring: false });
    p.points(closed.filter((q, i) => q[1] <= 0.1 && i % Math.ceil(rate.value / 20) === 0), { color: c.c2, r: 2, ring: false });

    b.clear();
    const qs = [0.5, 0.9, 0.95, 0.99, 0.999], names = ['p50', 'p90', 'p95', 'p99', 'p99.9'];
    const g = b.plot({ x: [-0.3, 4.3], y: [0.001, 10], log: 'y', ylabel: 'reported latency (log)', xlabel: 'percentile', xticks: [0, 1, 2, 3, 4], xfmt: (i) => names[i] || '', yfmt: (v) => (v >= 1 ? `${v} s` : `${+(v * 1000).toPrecision(1)} ms`) });
    [[closed, c.c2], [open, c.c1]].forEach(([rows, col]) => { const pts = qs.map((q, i) => [i, quantile(rows, q)]); g.line(pts, { color: col, width: 2.4 }); g.points(pts, { color: col, r: 5 }); });
    const slow = (rows) => rows.filter((q) => q[1] > 0.1).length;
    o1(ms(quantile(closed, 0.99))); o2(`${slow(closed)} of ${closed.length}`);
    o3(ms(quantile(open, 0.99))); o4(`${slow(open)} of ${open.length}`);
  });
  lab.legend([['c2', 'Closed loop: waits for replies'], ['c1', 'Open loop: keeps the schedule']]);
}
