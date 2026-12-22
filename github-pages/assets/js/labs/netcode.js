// One moving player seen by three machines: its own client, an authoritative
// server, and another client. Everything here is the real algorithm on a
// simulated network, not an animation of it:
//   client  - 60 inputs/s, each packet repeats the last 3; predicts with step();
//             on a snapshot adopts the server state and replays unacknowledged inputs
//   server  - runs step() once per input, in order; sends snapshots at a fixed rate
//   viewer  - renders two snapshot intervals in the past, extrapolates up to 0.25 s
const DT = 1 / 60, SPEED = 5, W = 14;               // s, m/s, arena width in m
const step = ({ x, v }, dir) => {                   // movement code shared by client and server
  const nv = v + (dir * SPEED - v) * 12 * DT;
  const nx = x + nv * DT;
  return nx < 0.6 ? { x: 0.6, v: 0 } : nx > W - 0.6 ? { x: W - 0.6, v: 0 } : { x: nx, v: nv };
};

export default function (lab) {
  const s = lab.canvas({ height: 292, drag: true, label: 'Three strips showing the same player on its own screen, on the server and on another player’s screen, with packets travelling between them' });
  const g = lab.canvas({ height: 230, label: 'Position of the player against time as drawn on each machine' });
  const refresh = () => { if (!lab.playing) rebuild(); };
  const rtt = lab.slider({ label: 'Round trip', min: 0, max: 400, step: 10, value: 200, format: (v) => `${v} ms`, onInput: refresh });
  const loss = lab.slider({ label: 'Packet loss', min: 0, max: 40, step: 1, value: 5, format: (v) => `${v}%`, onInput: refresh });
  const rate = lab.slider({ label: 'Snapshots per second', min: 5, max: 60, step: 5, value: 20, onInput: refresh });
  const predict = lab.toggle({ label: 'Client prediction', value: true, onChange: refresh });
  const replay = lab.toggle({ label: 'Reconciliation (replay)', value: true, onChange: refresh });
  const interp = lab.toggle({ label: 'Interpolation', value: true, onChange: refresh });
  const slow = lab.toggle({ label: 'Quarter speed', value: true });
  lab.legend([['c1', 'Your screen'], ['c2', 'Server'], ['c3', 'Other player’s screen']]);
  const outDelay = lab.readout('Your input to your screen');
  const outView = lab.readout('Your input to their screen');
  const outCorr = lab.readout('Largest correction, last 3 s');

  let now, acc, rand, seq, pending, me, offset, srv, lastSeq, lastIn, nextSnap, wire, snapA, snapB, hist, corr, aim, delayA, delayB;

  function rebuild() {
    now = 0; acc = 0; seq = 0; lastSeq = 0; lastIn = 0; nextSnap = 0; offset = 0; aim = null; delayA = delayB = 0;
    rand = lab.rng(7); pending = []; wire = []; hist = []; corr = []; snapB = [];
    me = { x: 3.5, v: 0 }; srv = { ...me }; snapA = { st: 0, ...me, it: 0, ack: 0 }; snapB.push(snapA);
    for (let i = 0; i < 228; i++) { if (i === 150) knock(); tick(); }
  }
  function knock() { srv.v = srv.x > W / 2 ? -18 : 18; }   // the client cannot foresee this
  function send(kind, data, x) {
    wire.push({ kind, data, x, t0: now, t1: now + (rtt.value / 2000) * (1 + 0.15 * rand()), lost: rand() * 100 < loss.value });
  }
  const autopilot = (t) => { const p = t % 3.6; return p < 1.3 ? 1 : p < 1.8 ? 0 : p < 3.1 ? -1 : 0; };

  function onSnapshot(snap) {
    if (snap.st <= snapA.st) return;                       // out of order: a newer one is already applied
    snapA = snap;
    pending = pending.filter((i) => i.seq > snap.ack);
    if (!predict.value) return;
    const before = me.x + offset;
    let y = { x: snap.x, v: snap.v };
    if (replay.value) for (const i of pending) y = step(y, i.dir);
    const err = me.x - y.x;
    me = y;
    offset = replay.value ? offset + err : 0;              // simulation jumps, the drawn body is eased over
    const jump = replay.value ? Math.abs(err) : Math.abs(before - me.x);
    if (jump > 1e-6) corr.push([now, jump]);
  }
  function viewer() {
    const last = snapB[snapB.length - 1];
    if (!interp.value) return last;
    const t = now - rtt.value / 2000 - 2 / rate.value;     // two snapshot intervals behind the newest arrival
    let i = snapB.length - 1;
    while (i > 0 && snapB[i].st > t) i--;
    const a = snapB[i], b = snapB[i + 1];
    if (!b) { const e = Math.min(Math.max(t - a.st, 0), 0.25); return { x: a.x + a.v * e, it: a.it + e }; }
    const f = lab.clamp((t - a.st) / (b.st - a.st), 0, 1);
    return { x: a.x + (b.x - a.x) * f, it: a.it + (b.it - a.it) * f };
  }
  function tick() {
    now += DT;
    // client: sample input, predict at once, send with redundancy
    const seen = predict.value ? me.x + offset : snapA.x;
    const dir = aim == null ? autopilot(now) : Math.abs(aim - seen) < 0.2 ? 0 : Math.sign(aim - seen);
    pending.push({ seq: ++seq, dir, t: now });
    me = step(me, dir);
    offset *= Math.exp(-12 * DT);
    send('in', pending.slice(-3), me.x);
    // deliveries, oldest arrival first
    const due = wire.filter((p) => !p.lost && !p.done && p.t1 <= now).sort((a, b) => a.t1 - b.t1);
    for (const p of due) {
      p.done = true;
      if (p.kind === 'in') { for (const i of p.data) if (i.seq > lastSeq) { srv = step(srv, i.dir); lastSeq = i.seq; lastIn = i.t; } }
      else if (p.kind === 'a') onSnapshot(p.data);
      else if (p.data.st > snapB[snapB.length - 1].st) { snapB.push(p.data); if (snapB.length > 90) snapB.shift(); }
    }
    wire = wire.filter((p) => !p.done && now < p.t1 + 0.1);
    if (now >= nextSnap) {
      nextSnap = Math.max(nextSnap + 1 / rate.value, now - DT);
      const snap = { st: now, x: srv.x, v: srv.v, ack: lastSeq, it: lastIn };
      send('a', snap, srv.x); send('b', snap, srv.x);
    }
    const b = viewer();
    delayA = predict.value ? 0 : now - snapA.it;
    delayB = now - b.it;
    hist.push([now, predict.value ? me.x + offset : snapA.x, srv.x, b.x]);
    if (hist.length > 200) hist.shift();
    corr = corr.filter(([t]) => t > now - 3);
  }
  lab.button('Knock player back', () => { knock(); if (!lab.playing) for (let i = 0; i < 40; i++) tick(); });
  rebuild();

  const X = (x) => 14 + (x / W) * (s.w - 28);
  s.pointer({
    onDown(px) { aim = ((px - 14) / (s.w - 28)) * W; },
    onMove(px) { aim = ((px - 14) / (s.w - 28)) * W; },
    onUp() { aim = null; },
  });

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear();
    const H = 58, tops = [2, 117, 232], cols = [c.c1, c.c2, c.c3], f = acc / DT;
    const names = ['Your screen', 'Server (authority)', 'Other player’s screen'];
    const [h0, h1] = hist.slice(-2);
    const pos = [1, 2, 3].map((k) => h0[k] + (h1[k] - h0[k]) * f);
    tops.forEach((y, k) => {
      ctx.fillStyle = c.surface; ctx.strokeStyle = c.line2; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.rect(1, y, s.w - 2, H); ctx.fill(); ctx.stroke();
      s.text(names[k], 9, y + 17, { color: c.ink2, weight: 600 });
    });
    // packets: x is where the sender had the player, so a slanted view of time builds up between strips
    const t = now + acc - DT;
    for (const p of wire) {
      const q = lab.clamp((t - p.t0) / Math.max(p.t1 - p.t0, 1e-6), 0, 1);
      const [y0, y1, col] = p.kind === 'in' ? [tops[0] + H, tops[1], c.c1] : p.kind === 'a' ? [tops[1], tops[0] + H, c.c2] : [tops[1] + H, tops[2], c.c2];
      const x = X(p.x) + (p.kind === 'in' ? -6 : p.kind === 'a' ? 6 : 0), r = p.kind === 'in' ? 2 : 3.5;
      if (p.lost && q > 0.5) {
        const y = (y0 + y1) / 2; ctx.strokeStyle = c.ink2; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.moveTo(x - 3.5, y - 3.5); ctx.lineTo(x + 3.5, y + 3.5); ctx.moveTo(x + 3.5, y - 3.5); ctx.lineTo(x - 3.5, y + 3.5); ctx.stroke();
      } else if (q < 1) s.dot(x, y0 + (y1 - y0) * q, r, col, false);
    }
    if (s.w > 480) s.text('small dots: inputs   large dots: snapshots   ×: lost', s.w - 10, tops[1] + 17, { color: c.ink2, size: 12, align: 'right' });
    tops.forEach((y, k) => {
      const cy = y + 40;
      if (k !== 1) { ctx.strokeStyle = c.c2; ctx.lineWidth = 1.5; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.arc(X(pos[1]), cy, 11, 0, 7); ctx.stroke(); ctx.setLineDash([]); }
      s.dot(X(pos[k]), cy, 10, cols[k]);
    });
    if (aim != null) s.arrow(X(aim), tops[0] + 12, X(aim), tops[0] + 27, c.c1, 2, 7);

    g.clear();
    const p = g.plot({ x: [-3, 0], y: [0, W], xlabel: 'time before now (s)', ylabel: 'position (m)', yticks: [0, 4, 8, 12] });
    [[2, c.c2, 4], [3, c.c3, 2], [1, c.c1, 2]].forEach(([k, color, width]) => p.line(hist.map((h) => [h[0] - now, h[k]]), { color, width }));
    outDelay(predict.value && !replay.value ? '0 ms, then undone' : `${Math.round(delayA * 1000)} ms`);
    outView(`${Math.round(delayB * 1000)} ms`);
    outCorr(corr.length ? `${Math.max(...corr.map((e) => e[1])).toFixed(2)} m` : 'none');
  });
  lab.loop((dt) => {
    acc += dt * (slow.value ? 0.25 : 1);
    while (acc >= DT) { tick(); acc -= DT; }
  });
}
