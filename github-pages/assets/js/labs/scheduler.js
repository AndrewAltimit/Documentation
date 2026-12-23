// EEVDF on one CPU, following kernel/sched/fair.c in outline:
//   V = sum(w v) / sum(w),  eligible if v <= V,  deadline d = v + r / w  (w relative to nice 0),
//   pick the eligible task with the earliest deadline.
// The running task is protected until its request is used up (RUN_TO_PARITY) unless a task with a shorter
// slice wakes (PREEMPT_SHORT). A task that sleeps with negative lag stays queued until the debt is
// repaid (DELAY_DEQUEUE); positive lag is kept, clamped, and restored on wakeup (PLACE_LAG).
const WEIGHT = [88761, 71755, 56483, 46273, 36291, 29154, 23254, 18705, 14949, 11916, 9548, 7620, 6100, 4904, 3906, 3121, 2501, 1991, 1586, 1277,
  1024, 820, 655, 526, 423, 335, 272, 215, 172, 137, 110, 87, 70, 56, 45, 36, 29, 23, 18, 15]; // sched_prio_to_weight
const H = 0.05;      // simulation quantum, ms
const BASE = 2.8;    // default slice on a machine with 8 or more CPUs, ms
const SHOW = 120;    // timeline length, ms
const RUN = 20000;   // statistics length, ms

function simulate({ niceB, sliceC, workC }, rng) {
  const mk = (id, nice, r) => ({ id, w: WEIGHT[nice + 20] / 1024, r, v: 0, d: 0, on: true, asleep: false, lag: 0, cpu: 0 });
  const A = mk(0, 0, BASE), B = mk(1, niceB, BASE), C = mk(2, 0, sliceC);
  const T = [A, B, C];
  T.forEach((t) => { t.d = t.v + t.r / t.w; });
  C.on = false; C.asleep = true;
  const avg = () => { let s = 0, w = 0; for (const t of T) if (t.on) { s += t.w * t.v; w += t.w; } return s / w; };
  const pick = () => { const V = avg() + 1e-9; let best = null; for (const t of T) if (t.on && t.v <= V && (!best || t.d < best.d - 1e-9)) best = t; return best; };
  const log = [], lags = [], wakes = [], waits = [], dones = [];
  let cur = null, wakeAt = 7, left = 0, woke = 0, started = false;
  for (let k = 0; k * H < RUN; k++) {
    const now = k * H;
    if (C.asleep && now >= wakeAt) {
      C.asleep = false; left = workC; woke = wakeAt; started = false;
      if (now < SHOW) wakes.push(now);
      if (!C.on) { // place with the lag it left with, scaled so that it survives joining the average
        const V = avg(), W = A.w + B.w;
        C.v = V - C.lag * (W + C.w) / W; C.d = C.v + C.r / C.w; C.on = true;
      }
      const short = cur && C.r < cur.r;
      if (short && pick() === C) cur = null;
    }
    // a sleeper that is no longer in debt finally leaves the queue
    if (C.on && C.asleep && C !== cur && C.v <= avg() + 1e-9) { C.on = false; C.lag = 0; }
    if (!cur) cur = pick();
    if (cur === C && !started) { started = true; waits.push(now - woke); }
    if (now < SHOW) {
      const last = log[log.length - 1];
      if (last && last.id === cur.id) last.b = now + H; else log.push({ id: cur.id, a: now, b: now + H });
      if (k % 4 === 0) { const V = avg(); lags.push([now, ...T.map((t) => (t.on ? t.w * (V - t.v) : NaN))]); }
    }
    cur.cpu += H; cur.v += H / cur.w;
    if (cur === C) {
      left -= H;
      if (left < H / 2) {
        dones.push(now + H - woke);
        C.asleep = true; wakeAt = now + H + 12 + 12 * rng();
        const l = avg() - C.v;
        if (l >= 0) { C.on = false; C.lag = Math.min(l, 2 * C.r / C.w); }
        cur = null; continue;
      }
    }
    if (cur.v >= cur.d - 1e-9) { cur.d = cur.v + cur.r / cur.w; cur = null; } // request consumed: new deadline, pick again
  }
  const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;
  const p99 = (a) => [...a].sort((x, y) => x - y)[Math.floor(a.length * 0.99)];
  return { log, lags, wakes, share: T.map((t) => t.cpu / RUN), wait: mean(waits), wait99: p99(waits), done: mean(dones) };
}

export default function (lab) {
  const s = lab.canvas({ height: 190, label: 'Timeline of which task runs on the CPU over 120 milliseconds' });
  const g = lab.canvas({ height: 210, label: 'Lag of each task over the same 120 milliseconds' });
  const niceB = lab.slider({ label: 'Nice value of B', min: -10, max: 19, step: 1, value: 5, format: String });
  const sliceC = lab.slider({ label: 'Slice requested by C', min: 0.2, max: 6, step: 0.1, value: 2.8, format: (v) => `${v.toFixed(1)} ms` });
  const workC = lab.slider({ label: 'CPU time C needs per wakeup', min: 0.5, max: 12, step: 0.5, value: 1, format: (v) => `${v.toFixed(1)} ms` });
  lab.legend([['c1', 'A: busy loop, nice 0'], ['c2', 'B: busy loop, nice as set'], ['c3', 'C: sleeps, wakes, works briefly']]);
  const share = lab.readout('CPU share A / B / C');
  const wait = lab.readout('C waits to start, mean / p99');
  const done = lab.readout('C finishes after, mean');
  let key = '', r;

  lab.draw(() => {
    const p = { niceB: niceB.value, sliceC: sliceC.value, workC: workC.value };
    if (JSON.stringify(p) !== key) { key = JSON.stringify(p); r = simulate(p, lab.rng(4)); }
    const c = lab.colors, col = [c.c1, c.c2, c.c3];
    const span = s.w < 520 ? 60 : SHOW;
    const ctx = s.clear();
    const L = 48, R = s.w - 14, X = (t) => L + (t / span) * (R - L);
    ['A', 'B', 'C'].forEach((name, i) => {
      const y = 28 + i * 42;
      s.text(name, 26, y + 15, { base: 'middle', weight: 650, align: 'center' });
      ctx.fillStyle = c.surface; ctx.fillRect(L, y, R - L, 30);
    });
    for (const { id, a, b } of r.log) {
      if (a >= span) break;
      const x0 = X(a), x1 = X(Math.min(b, span));
      ctx.fillStyle = col[id]; ctx.fillRect(x0, 28 + id * 42, Math.max(x1 - x0 - 0.6, 0.8), 30);
    }
    for (const w of r.wakes) if (w < span) s.arrow(X(w), 100, X(w), 111, c.ink, 1.5, 6);
    s.text('running on the CPU (arrows: C wakes)', L, 16, { color: c.ink2 });
    lab.ticks(0, span, 6).forEach((t) => s.text(`${t}`, X(t), 164, { color: c.ink2, align: 'center', size: 12 }));
    s.text('time (ms)', (L + R) / 2, 183, { color: c.ink2, align: 'center' });
    g.clear();
    const big = Math.max(1, ...r.lags.filter((d) => d[0] <= span).flatMap((d) => d.slice(1).filter(Number.isFinite).map(Math.abs)));
    const q = g.plot({ x: [0, span], y: [-big * 1.1, big * 1.1], xlabel: 'time (ms)', ylabel: 'lag (ms of CPU owed; negative: overdrawn, not eligible)' });
    q.hline(0, { dash: [] });
    [0, 1, 2].forEach((i) => q.line(r.lags.map((d) => [d[0], d[i + 1]]), { color: col[i], width: 1.8 }));
    share(r.share.map((x) => `${(100 * x).toFixed(1)}%`).join(' / '));
    wait(`${r.wait.toFixed(2)} / ${r.wait99.toFixed(2)} ms`);
    done(`${r.done.toFixed(2)} ms`);
  });
}
export { simulate };
