// Wi-Fi channel access (802.11 DCF) with n saturated stations, simulated slot by slot,
// next to Bianchi's analytic model (IEEE JSAC 18(3), 2000). As in that model, counters
// step once per idle slot or busy period and frames are retried until they succeed.
// Timing: 9 us slots, SIFS 16, DIFS 34, 40 us preamble, control frames at 24 Mb/s.
const SLOT = 9, SIFS = 16, DIFS = 34, PREAMBLE = 40, ACK = 28, BLOCKACK = 32, RTS = 28, CTS = 28;
const MPDU = 1540 * 8;     // 1,500-byte packet plus MAC header, delimiter and check sequence
const CWMIN = 16, STAGES = 6;

export function timing(rate, frames, rts) {
  const payload = (frames * 1500 * 8) / rate, data = PREAMBLE + (frames * MPDU) / rate, ack = frames > 1 ? BLOCKACK : ACK;
  const pre = rts ? RTS + SIFS + CTS + SIFS : 0;
  return { payload, pre, data, ack, ok: pre + data + SIFS + ack + DIFS, bad: rts ? RTS + SIFS + CTS + DIFS : data + SIFS + ack + DIFS };
}
/** Fraction of airtime that carries payload, from Bianchi's fixed point. */
export function bianchi(n, T) {
  let lo = 0, hi = 0.9999;   // collision probability p, by bisection
  const tau = (p) => 2 / (1 + CWMIN + p * CWMIN * Array.from({ length: STAGES }, (_, i) => (2 * p) ** i).reduce((a, b) => a + b, 0));
  for (let i = 0; i < 60; i++) { const p = (lo + hi) / 2; if (1 - (1 - tau(p)) ** (n - 1) > p) lo = p; else hi = p; }
  const t = tau(lo), any = 1 - (1 - t) ** n, one = n * t * (1 - t) ** (n - 1);
  return { share: (one * T.payload) / ((1 - any) * SLOT + one * T.ok + (any - one) * T.bad), p: lo };
}
export function station(random) { return { stage: 0, count: Math.floor(random() * CWMIN) }; }
/** Advance to the next event. Returns { type, dur, who }. */
export function step(st, T, random) {
  const who = [];
  st.forEach((x, i) => { if (x.count === 0) who.push(i); });
  if (!who.length) { const m = Math.min(...st.map((x) => x.count)); st.forEach((x) => { x.count -= m; }); return { type: 'idle', dur: m * SLOT, who }; }
  const good = who.length === 1;
  st.forEach((x, i) => {
    if (!who.includes(i)) { x.count--; return; }
    x.stage = good ? 0 : Math.min(x.stage + 1, STAGES);
    x.count = Math.floor(random() * CWMIN * 2 ** x.stage);
  });
  return { type: good ? 'ok' : 'bad', dur: good ? T.ok : T.bad, who };
}

export default function (lab) {
  const s = lab.canvas({ height: 210, label: 'Timeline of transmissions, collisions and idle backoff slots for each station' });
  const [left, right] = lab.row(2);
  const g = lab.canvas({ parent: left, aspect: 0.6, minHeight: 230, maxHeight: 280, label: 'Share of airtime carrying payload against number of stations' });
  const b = lab.canvas({ parent: right, aspect: 0.6, minHeight: 230, maxHeight: 280, label: 'Where the airtime goes' });
  const count = lab.slider({ label: 'Stations with data to send', min: 1, max: 50, step: 1, value: 8, onInput: reset });
  const rate = lab.select({ label: 'Link rate', options: [[54, '54 Mb/s (802.11a/g)'], [300, '300 Mb/s (Wi-Fi 4)'], [1201, '1.2 Gb/s (Wi-Fi 6)'], [2882, '2.9 Gb/s (Wi-Fi 7)']], value: 300, onChange: reset });
  const agg = lab.slider({ label: 'Packets per transmission', min: 1, max: 64, step: 1, value: 1, onInput: reset });
  const rts = lab.toggle({ label: 'RTS/CTS', onChange: reset });
  lab.legend([['c1', 'Payload'], ['c4', 'Preamble, headers, gaps, ACK'], ['c2', 'Collision'], ['ink-3', 'Idle (backoff)']]);
  const rThr = lab.readout('Throughput'), rShare = lab.readout('Share of link rate'), rCol = lab.readout('Attempts that collide');
  let T, st, R, log, t, sum, tries, hits, view;

  function advance() {
    const e = step(st, T, R);
    log.push([t, e]);
    t += e.dur;
    if (e.type === 'ok') { sum.pay += T.payload; sum.over += T.ok - T.payload; } else sum[e.type] += e.dur;
    tries += e.who.length;
    if (e.type === 'bad') hits += e.who.length;
  }
  function reset() {
    T = timing(+rate.value, agg.value, rts.value);
    R = lab.rng(11); st = Array.from({ length: count.value }, () => station(R));
    log = []; t = 0; tries = hits = 0; sum = { pay: 0, over: 0, bad: 0, idle: 0 };
    for (let i = 0; i < 6000; i++) advance();
    log = log.slice(-400);
    view = t;
  }
  reset();
  const span = () => Math.max(2500, 7 * T.ok);

  lab.draw(() => {
    const c = lab.colors, n = count.value, rows = Math.min(n, 8), W = span();
    const ctx = s.clear();
    const x0 = 62, x1 = s.w - 8, top = 24, h = (s.h - top - 24) / rows, X = (u) => x0 + ((u - (view - W)) / W) * (x1 - x0);
    s.text(n > 8 ? `Air, last ${(W / 1000).toFixed(1)} ms (stations 8 to ${n} share a row)` : `Air, last ${(W / 1000).toFixed(1)} ms`, x0, 14, { color: c.ink2, size: 12 });
    for (let i = 0; i < rows; i++) {
      const y = top + i * h;
      ctx.strokeStyle = c.grid; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x0, y + h - 0.5); ctx.lineTo(x1, y + h - 0.5); ctx.stroke();
      s.text(n > 8 && i === 7 ? '8 to ' + n : `Sta ${i + 1}`, 8, y + h / 2, { color: c.ink2, size: 12, base: 'middle' });
    }
    ctx.save(); ctx.beginPath(); ctx.rect(x0, top - 4, x1 - x0, s.h); ctx.clip();
    log.forEach(([u, e]) => {
      if (u + e.dur < view - W || u > view) return;
      if (e.type === 'idle') { ctx.fillStyle = c.ink3; ctx.globalAlpha = 0.18; ctx.fillRect(X(u), top, X(u + e.dur) - X(u), rows * h); ctx.globalAlpha = 1; return; }
      const good = e.type === 'ok', busy = good ? T.pre + T.data : rts.value ? RTS : T.data;
      e.who.forEach((i) => {
        const y = top + Math.min(i, rows - 1) * h + 2, H = Math.max(h - 5, 4);
        ctx.fillStyle = good ? c.c4 : c.c2; ctx.fillRect(X(u), y, Math.max(X(u + busy) - X(u), 1.5), H);
        if (good) { ctx.fillStyle = c.c1; ctx.fillRect(X(u + busy - T.payload), y, Math.max(X(u + busy) - X(u + busy - T.payload), 1), H); ctx.fillStyle = c.c4; ctx.fillRect(X(u + busy + SIFS), y, Math.max(X(u + busy + SIFS + T.ack) - X(u + busy + SIFS), 1), H); }
      });
    });
    ctx.restore();
    s.text('time', x1, s.h - 6, { color: c.ink2, size: 12, align: 'right' });

    const all = sum.pay + sum.over + sum.bad + sum.idle;
    g.clear();
    const p = g.plot({ x: [0, 52], y: [0, 1], xlabel: 'stations', ylabel: 'share of airtime carrying payload', yfmt: (v) => `${Math.round(v * 100)}%` });
    p.line(Array.from({ length: 50 }, (_, i) => [i + 1, bianchi(i + 1, T).share]), { color: c.c1 });
    p.points([[n, sum.pay / all]], { color: c.accent, r: 6 });
    g.text('line: Bianchi model; dot: this run', p.X(52), p.Y(0.93), { color: c.ink2, size: 12, align: 'right' });

    b.clear();
    b.text('where the airtime goes', 6, 14, { color: c.ink2 });
    const parts = [['Payload', sum.pay, c.c1], ['Overhead', sum.over, c.c4], ['Collisions', sum.bad, c.c2], ['Idle backoff', sum.idle, c.ink3]];
    const bh = (b.h - 34) / 4;
    parts.forEach(([name, v, col], i) => {
      const y = 28 + i * bh, w = b.w - 100 - 52;
      b.text(name, 6, y + bh / 2, { base: 'middle' });
      b.ctx.fillStyle = col; b.ctx.fillRect(92, y + bh * 0.2, Math.max((v / all) * w, 1), bh * 0.6);
      b.text(`${((100 * v) / all).toFixed(1)}%`, 98 + (v / all) * w, y + bh / 2, { base: 'middle' });
    });
    rThr(`${((sum.pay / all) * +rate.value).toFixed(0)} Mb/s`);
    rShare(`${((100 * sum.pay) / all).toFixed(0)}%`);
    rCol(`${((100 * hits) / tries).toFixed(0)}%`);
  });
  lab.loop((dt) => {   // slow motion: 1 s on screen is a fifth of the window
    view += dt * span() * 0.2;
    while (t < view) advance();
    if (log.length > 900) log = log.slice(-400);
  });
}
