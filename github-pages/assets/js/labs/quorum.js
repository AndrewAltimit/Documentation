// One write followed by one read against N leaderless replicas, using the "WARS" delay model
// of probabilistically bounded staleness (Bailis et al., 2012): write request, acknowledgement,
// read request, read response. The write is acknowledged at the W-th fastest reply, the read
// starts `gap` ms later and returns the newest version among the first R replies.
// No read repair, no hinted handoff. One-way delay = 1 ms + Exp(mean 4 ms), x6 on a slow replica.
const TIMEOUT = 100;
export const STATES = ['up', 'slow', 'down', 'missed'];
const LABEL = { up: 'up', slow: 'slow', down: 'down', missed: 'missed write' };
const TRIALS = 6000;

export const delays = (n, rnd) => Array.from({ length: n }, () => Array.from({ length: 4 }, () => 1 - 4 * Math.log(1 - rnd())));

/** d[i] = [write, ack, read request, read response] for replica i. */
export function run(d, st, W, R, gap) {
  const reps = d.map((x, i) => {
    const k = st[i] === 'slow' ? 6 : 1, gone = st[i] === 'down' || st[i] === 'missed';
    const land = gone ? Infinity : x[0] * k;
    return { i, land, ack: land + x[1] * k, up: st[i] !== 'down', rq: x[2] * k, rs: x[3] * k };
  });
  const acks = reps.map((r) => r.ack).filter((t) => t <= TIMEOUT).sort((a, b) => a - b);
  const ok = acks.length >= W, tw = ok ? acks[W - 1] : TIMEOUT, start = tw + gap;
  reps.forEach((r) => { r.at = r.up ? start + r.rq : Infinity; r.reply = r.at + r.rs; r.fresh = r.land <= r.at && r.up; });
  const order = reps.filter((r) => r.reply - start <= TIMEOUT).sort((a, b) => a.reply - b.reply);
  const used = order.slice(0, R), readOk = order.length >= R;
  return { reps, ok, tw, acks: acks.length, start, used, readOk, end: readOk ? used[R - 1].reply : start + TIMEOUT, fresh: used.some((r) => r.fresh) };
}
export function staleRate(sample, st, W, R, gap) {
  let bad = 0, n = 0;
  for (const d of sample) { const x = run(d, st, W, R, gap); if (x.ok && x.readOk) { n++; if (!x.fresh) bad++; } }
  return n ? bad / n : NaN;
}

export default function (lab) {
  const s = lab.canvas({ height: 340, label: 'Timeline of one write and one read across the replicas, showing which replies each waits for' });
  const g = lab.canvas({ height: 220, label: 'Probability of a stale read against the time between the write and the read' });
  let st = ['up', 'up', 'up', 'up', 'up'], seed = 14, d, sample, curve = [], key = '';
  const n = lab.select({ label: 'Replicas (N)', options: [['3', '3'], ['5', '5']], value: '3', onChange: () => { fix(); fresh(); } });
  const w = lab.slider({ label: 'Write quorum (W)', min: 1, max: 5, step: 1, value: 1, onInput: () => fix() });
  const r = lab.slider({ label: 'Read quorum (R)', min: 1, max: 5, step: 1, value: 1, onInput: () => fix() });
  const gap = lab.slider({ label: 'Read starts after', min: 0, max: 40, step: 1, value: 0, format: (v) => `${v} ms` });
  lab.button('New sample', () => { seed++; fresh(); }, { primary: true });
  lab.button('Reset replicas', () => { st = st.map(() => 'up'); });
  lab.legend([['c3', 'Reply with new value'], ['c2', 'Reply with old value'], ['c1', 'Write in flight']]);
  const rW = lab.readout('Write'), rR = lab.readout('Read'), rS = lab.readout('Stale reads, 6000 runs'), rG = lab.readout('Overlap');

  function fix() { const N = +n.value; [w, r].forEach((c) => { c.input.max = N; c.value = Math.min(c.value, N); }); }
  function fresh() {
    const N = +n.value; d = delays(N, lab.rng(seed));
    const rnd = lab.rng(42); sample = Array.from({ length: TRIALS }, () => delays(N, rnd)); key = '';
  }
  fix(); fresh();
  const top = 44, rowH = () => (s.h - top - 40) / +n.value;
  s.pointer({ onDown: (x, y) => { const i = Math.floor((y - top) / rowH()); if (i < 0 || i >= +n.value) return false; st[i] = STATES[(STATES.indexOf(st[i]) + 1) % 4]; return true; } });

  lab.draw(() => {
    const c = lab.colors, N = +n.value, W = w.value, R = r.value, ctx = s.clear();
    const x = run(d, st, W, R, gap.value), left = 92, right = s.w - 12;
    const far = Math.max(x.end, x.tw, ...x.reps.map((q) => (q.ack <= TIMEOUT ? q.ack : 0))) * 1.06 + 1;
    const X = (t) => left + (Math.min(t, far) / far) * (right - left), rh = rowH(), bottom = top + rh * N;
    // phases
    const mark = (t, text, y) => { ctx.strokeStyle = c.ink2; ctx.lineWidth = 1.5; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(X(t), y + 4); ctx.lineTo(X(t), bottom); ctx.stroke(); ctx.setLineDash([]); s.font(12); const flip = X(t) + ctx.measureText(text).width + 5 > s.w; const tw = ctx.measureText(text).width; ctx.fillStyle = c.bg; ctx.fillRect(X(t) + (flip ? -7 - tw : 3), y - 11, tw + 4, 14); s.text(text, X(t) + (flip ? -5 : 5), y, { size: 12, color: c.ink2, align: flip ? 'right' : 'left' }); };
    mark(x.tw, x.ok ? 'write acknowledged' : 'write timed out', 12);
    mark(x.end, x.readOk ? 'read returns' : 'read timed out', 30);
    x.reps.forEach((q, i) => {
      const y = top + rh * (i + 0.5), used = x.used.includes(q) && x.readOk;
      ctx.lineWidth = 1; ctx.strokeStyle = c.line; ctx.strokeRect(0.5, y - rh / 2 + 4.5, 82, rh - 9);
      s.text(`Replica ${i + 1}`, 7, y - 3, { size: 13, weight: 650 });
      s.text(LABEL[st[i]], 7, y + 13, { size: 12, color: st[i] === 'up' ? c.ink2 : c.c2, weight: st[i] === 'up' ? 400 : 650 });
      const y1 = y - rh * 0.17, y2 = y + rh * 0.2, ends = X(far);
      ctx.strokeStyle = c.grid; ctx.beginPath(); ctx.moveTo(left, y1); ctx.lineTo(ends, y1); ctx.stroke();
      if (q.land < Infinity) {
        ctx.lineWidth = 3; ctx.strokeStyle = c.c1; ctx.beginPath(); ctx.moveTo(left, y1); ctx.lineTo(X(q.land), y1); ctx.stroke();
        ctx.lineWidth = 7; ctx.globalAlpha = 0.3; ctx.strokeStyle = c.c3; ctx.beginPath(); ctx.moveTo(X(q.land), y1); ctx.lineTo(ends, y1); ctx.stroke(); ctx.globalAlpha = 1;
        s.dot(X(q.land), y1, 5, c.c1);
        if (q.land < far * 0.86) {
          s.font(12); ctx.fillStyle = c.bg; ctx.fillRect(X(q.land) + 6, y1 - 18, ctx.measureText('v2 stored').width + 4, 14);
          s.text('v2 stored', X(q.land) + 8, y1 - 7, { size: 12, color: c.ink2 });
        }
      } else s.text(q.up ? 'never received the write: holds v1' : 'unreachable', left + 4, y1 - 5, { size: 12, color: c.ink2 });
      if (q.up && q.at <= far) {
        const col = q.fresh ? c.c3 : c.c2, off = !used;
        ctx.globalAlpha = off ? 0.4 : 1; ctx.strokeStyle = col; ctx.lineWidth = used ? 3 : 1.6; ctx.setLineDash(off ? [3, 4] : []);
        ctx.beginPath(); ctx.moveTo(X(x.start), y2); ctx.lineTo(X(q.reply), y2); ctx.stroke(); ctx.setLineDash([]);
        s.dot(X(q.at), y2, used ? 5 : 3.5, col); ctx.globalAlpha = 1;
        if (used) s.text(q.fresh ? 'v2' : 'v1', X(q.at), y2 + 18, { size: 12, weight: 650, align: 'center' });
      }
    });
    lab.ticks(0, far, Math.max(3, Math.floor(s.w / 110))).filter((t) => t <= far).forEach((t) => s.text(`${lab.fmt(t)}`, X(t), bottom + 16, { size: 12, color: c.ink2, align: 'center' }));
    s.text('time (ms). Tap a replica to change its state', s.w / 2, bottom + 34, { size: 12, color: c.ink2, align: 'center' });

    const k = JSON.stringify([N, W, R, st]);
    if (k !== key) { key = k; curve = Array.from({ length: 21 }, (_, i) => [i * 2, 100 * staleRate(sample, st, W, R, i * 2)]); }
    g.clear();
    const hi = Math.max(10, Math.ceil(Math.max(0, ...curve.map((p) => p[1]).filter(Number.isFinite)) / 10) * 10 + 5);
    const p = g.plot({ x: [0, 40], y: [0, Math.min(hi, 105)], xlabel: g.w < 420 ? 'delay before the read (ms)' : 'delay between write acknowledgement and read (ms)', ylabel: 'stale reads (%)', yticks: 4 });
    p.line(curve, { color: c.accent });
    const now = 100 * staleRate(sample, st, W, R, gap.value);
    if (Number.isFinite(now)) p.points([[gap.value, now]], { color: c.accent, r: 5 });
    else g.text('No run completes: too few reachable replicas', g.w / 2, g.h / 2 - 10, { align: 'center', color: c.ink2 });

    rW(x.ok ? `acknowledged after ${x.tw.toFixed(1)} ms` : `failed, ${x.acks} of ${W} acks (not rolled back)`);
    rR(!x.readOk ? `failed, too few of ${R} replies` : `${x.fresh ? 'v2' : 'v1'} after ${(x.end - x.start).toFixed(1)} ms${x.fresh ? '' : x.ok ? ', stale' : ''}`);
    rS(Number.isFinite(now) ? `${now.toFixed(1)}%` : 'none completed');
    rG(W + R > N ? `W + R = ${W + R} > ${N}, guaranteed` : `W + R = ${W + R}, not above ${N}`);
  });
}
