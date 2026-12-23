// Packet-level simulation of one or two bulk flows through a drop-tail FIFO.
// 20 Mbit/s, 40 ms base RTT, 1500-byte packets, so one time slot (0.6 ms) sends
// one packet and the BDP is 66.7 packets. Reno (RFC 5681 with SACK-style
// recovery), CUBIC (RFC 9438 without HyStart++) and BBRv1 (startup, drain, the
// eight-phase gain cycle, and ProbeRTT) run their real per-ACK update rules.
const SLOT = 0.0006, RTT = 0.04, BDP = RTT / SLOT, END = 40, JOIN = 6;
const NAMES = { reno: 'Reno', cubic: 'CUBIC', bbr: 'BBRv1' };

function sender(kind, start) {
  const f = { kind, start, seq: 0, inflight: 0, delivered: 0, deliveredAt: start, cwnd: 10, ssthresh: 1e9, recover: -1, losses: [], lost: 0, sent: 0, srtt: RTT, lastAck: start, nextSend: start };
  let wMax = 0, epoch = null, K = 0, est = 0;                                   // CUBIC
  let mode = 'startup', bw = 0, minRtt = Infinity, minAt = start, samples = [], round = 0, nextRound = 0, full = 0, fullN = 0, phase = 0, phaseAt = start, probeEnd = 0;
  f.gain = 2.885;
  f.rate = () => (bw ? bw * f.gain : 10 / RTT * f.gain);

  f.onLoss = (now) => {
    f.lost++;
    if (kind === 'bbr') return;                                                // v1 does not treat loss as congestion
    if (kind === 'reno') f.ssthresh = Math.max(f.cwnd / 2, 2);
    else {
      wMax = f.cwnd < wMax ? f.cwnd * 0.85 : f.cwnd;                            // fast convergence
      f.ssthresh = Math.max(f.cwnd * 0.7, 2);
      K = Math.cbrt(Math.max(wMax - f.ssthresh, 0) / 0.4); epoch = now; est = f.ssthresh;
    }
    f.cwnd = f.ssthresh;
  };
  f.onTimeout = (now) => {
    f.inflight = 0; f.losses = []; f.epochSeq = f.seq; f.lastAck = now;
    if (kind === 'bbr') return;
    f.ssthresh = Math.max(f.cwnd / 2, 2); wMax = f.cwnd; epoch = null; f.cwnd = 1; f.recover = f.seq;
  };
  f.onAck = (p, now) => {
    f.delivered++; f.deliveredAt = now; f.lastAck = now;
    const rtt = now - p.t;
    f.srtt += (rtt - f.srtt) / 8;
    if (kind !== 'bbr') {
      if (p.seq <= f.recover) return;                                          // no growth during recovery
      if (f.cwnd < f.ssthresh) f.cwnd += 1;
      else if (kind === 'reno') f.cwnd += 1 / f.cwnd;
      else {
        if (epoch === null) { epoch = now; wMax = Math.max(wMax, f.cwnd); K = Math.cbrt((wMax - f.cwnd) / 0.4); est = f.cwnd; }
        const target = Math.min(Math.max(0.4 * (now - epoch + f.srtt - K) ** 3 + wMax, f.cwnd), 1.5 * f.cwnd);
        est += (est < wMax ? (3 * 0.3) / 1.7 : 1) / f.cwnd;
        f.cwnd = Math.max(f.cwnd + (target - f.cwnd) / f.cwnd, est);
      }
      return;
    }
    let newRound = false;
    if (p.delivered >= nextRound) { round++; nextRound = f.delivered; newRound = true; }
    const r = (f.delivered - p.delivered) / Math.max(now - p.deliveredAt, SLOT);
    while (samples.length && samples[samples.length - 1][1] <= r) samples.pop();
    samples.push([round, r]);
    while (samples[0][0] < round - 10) samples.shift();
    bw = samples[0][1];                                                        // windowed max, 10 rounds
    const stale = now - minAt > 10;
    if (rtt <= minRtt || stale) { minRtt = rtt; minAt = now; }                  // windowed min, 10 s
    if (stale && mode !== 'probertt') { mode = 'probertt'; f.gain = 1; probeEnd = 0; }
    const bdp = bw * minRtt;
    if (mode === 'startup' && newRound) {
      if (bw > full * 1.25) { full = bw; fullN = 0; } else if (++fullN >= 3) { mode = 'drain'; f.gain = 1 / 2.885; }
    }
    if (mode === 'drain' && f.inflight <= bdp) { mode = 'probebw'; phase = 2; phaseAt = now; f.gain = 1; }
    if (mode === 'probebw') {
      if (now - phaseAt > minRtt || (phase === 1 && f.inflight <= bdp)) { phase = (phase + 1) % 8; phaseAt = now; }
      f.gain = phase === 0 ? 1.25 : phase === 1 ? 0.75 : 1;
    }
    if (mode === 'probertt') {
      f.cwnd = 4;
      if (!probeEnd && f.inflight <= 4) probeEnd = now + 0.2;
      if (probeEnd && now > probeEnd) { minAt = now; mode = 'probebw'; phase = 2; phaseAt = now; f.cwnd = Math.max(2 * bdp, 4); }
    } else f.cwnd = Math.max(mode === 'startup' ? 2.885 * bdp : 2 * bdp, mode === 'startup' ? 10 : 4);
  };
  return f;
}

export function simulate(kinds, bufBdp, loss, rng) {
  const buffer = Math.max(4, Math.round(bufBdp * BDP)), n = Math.round(END / SLOT);
  const flows = kinds.map((k, i) => sender(k, i * JOIN));
  const queue = [], acks = [], trace = [], BIN = 167;                            // 0.1 s per sample
  let qh = 0, ah = 0, sum = 0;
  const got = flows.map(() => 0), late = { got: flows.map(() => 0), q: 0, n: 0 };
  for (let k = 0; k < n; k++) {
    const now = k * SLOT;
    if (qh < queue.length) { const p = queue[qh++]; got[p.f]++; if (now > 15) late.got[p.f]++; acks.push([now + SLOT + RTT, p]); }
    while (ah < acks.length && acks[ah][0] <= now + 1e-9) {
      const p = acks[ah++][1], f = flows[p.f];
      if (p.seq < (f.epochSeq || 0)) continue;
      f.inflight--; f.onAck(p, now);
      while (f.losses.length && p.seq >= f.losses[0] + 3) {                      // three later packets arrived
        const s = f.losses.shift(); f.inflight--;
        if (s > f.recover) { f.recover = f.seq; f.onLoss(now); } else f.lost++;
      }
    }
    const first = rng() < 0.5 ? 0 : 1;
    for (let j = 0; j < flows.length; j++) {
      const i = (j + first) % flows.length, f = flows[i];
      if (now < f.start) continue;
      if (f.inflight > 0 && now - f.lastAck > Math.max(0.2, 2 * f.srtt)) f.onTimeout(now);
      for (let b = 0; b < 4 && f.inflight < Math.floor(f.cwnd); b++) {
        if (f.kind === 'bbr') { if (now < f.nextSend) break; f.nextSend = Math.max(f.nextSend, now - SLOT) + 1 / f.rate(); }
        const p = { f: i, seq: ++f.seq, t: now, delivered: f.delivered, deliveredAt: f.inflight ? f.deliveredAt : now };
        f.inflight++; f.sent++;
        if (queue.length - qh >= buffer || rng() < loss) f.losses.push(p.seq); else queue.push(p);
      }
    }
    const q = queue.length - qh; sum += q;
    if (now > 15) { late.q += q; late.n++; }
    if (k % BIN === BIN - 1) {
      trace.push({ t: now, q: (sum / BIN) * SLOT * 1000, w: flows.map((f) => (now < f.start ? NaN : f.cwnd)), r: got.map((g, i) => (now < flows[i].start ? NaN : (g / BIN) * 20)) });
      sum = 0; got.fill(0);
      if (qh > 5000) { queue.splice(0, qh); qh = 0; }
      if (ah > 5000) { acks.splice(0, ah); ah = 0; }
    }
  }
  return { trace, rates: late.got.map((g) => (g / late.n) * 20), qms: (late.q / late.n) * SLOT * 1000, drops: flows.map((f) => f.lost / Math.max(f.sent, 1)) };
}

export default function (lab) {
  const s = lab.canvas({ height: 520, label: 'Congestion window, throughput and queueing delay over 40 seconds for flows sharing a bottleneck' });
  const all = Object.entries(NAMES);
  const a = lab.select({ label: 'Flow A (from 0 s)', options: all, value: 'cubic', onChange: run });
  const b = lab.select({ label: 'Flow B (from 6 s)', options: [...all, ['none', 'No second flow']], value: 'bbr', onChange: run });
  const buf = lab.slider({ label: 'Bottleneck buffer', min: -2, max: 3, step: 0.5, value: 0, format: (v) => `${lab.fmt(2 ** v, 2)} × BDP`, onInput: run });
  const loss = lab.select({ label: 'Random loss', options: [['0', 'None'], ['0.0001', '0.01%'], ['0.001', '0.1%'], ['0.01', '1%']], value: '0', onChange: run });
  const o1 = lab.readout('Flow A'), o2 = lab.readout('Flow B'), o3 = lab.readout('Link used'), o4 = lab.readout('Mean queueing delay');
  let res;
  function run() {
    res = simulate(b.value === 'none' ? [a.value] : [a.value, b.value], 2 ** buf.value, +loss.value, lab.rng(7));
    lab.legend([['c1', `Flow A: ${NAMES[a.value]}`], ...(b.value === 'none' ? [] : [['c2', `Flow B: ${NAMES[b.value]}`]])]);
  }
  run();
  // Three-sample moving average of the throughput trace.
  const smooth = (v) => v.map((x, i) => (i && i < v.length - 1 ? (v[i - 1] + x + v[i + 1]) / 3 : x));
  lab.draw(() => {
    s.clear();
    const c = lab.colors, cols = [c.c1, c.c2], { trace, rates } = res, t = trace.map((p) => p.t);
    const h = s.h / 3, x = [0, END];
    const wTop = Math.max(20, ...trace.slice(20).flatMap((p) => p.w.filter(Number.isFinite))) * 1.1;
    const p1 = s.plot({ x, y: [0, wTop], ylabel: 'congestion window (packets)', yticks: 4, box: { x: 0, y: 0, w: s.w, h } });
    const p2 = s.plot({ x, y: [0, 21], ylabel: 'throughput (Mbit/s)', yticks: [0, 5, 10, 15, 20], box: { x: 0, y: h, w: s.w, h } });
    const cap = Math.max(4 * SLOT, 2 ** buf.value * RTT) * 1000;
    const p3 = s.plot({ x, y: [0, cap * 1.12], ylabel: 'queueing delay (ms)', xlabel: 'time (s)', yticks: 3, box: { x: 0, y: 2 * h, w: s.w, h } });
    rates.forEach((_, i) => {
      p1.line(trace.map((p) => [p.t, p.w[i]]), { color: cols[i] });
      const r = smooth(trace.map((p) => p.r[i]));
      p2.line(r.map((v, j) => [t[j], v]), { color: cols[i] });
    });
    p1.hline(BDP, { label: 'BDP' });
    p3.area(trace.map((p) => [p.t, p.q]), { color: c.c3 });
    p3.line(trace.map((p) => [p.t, p.q]), { color: c.c3 });
    p3.hline(cap, { label: 'buffer full' });
    o1(`${rates[0].toFixed(1)} Mbit/s`);
    o2(rates.length > 1 ? `${rates[1].toFixed(1)} Mbit/s` : 'off');
    o3(`${(5 * rates.reduce((u, v) => u + v, 0)).toFixed(0)}%`);
    o4(`${res.qms.toFixed(0)} ms`);
  });
}
