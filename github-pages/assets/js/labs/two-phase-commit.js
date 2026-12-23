// Two-phase commit with presumed abort, one coordinator and two participants, run as a
// discrete-event simulation. One-way message 10 ms, forced log write 5 ms, participant
// timeout 100 ms. A participant that has voted YES may not decide alone; one that has not
// voted may abort. A recovered coordinator commits only if COMMIT is in its log.
export const CRASH = ['before PREPARE', 'votes in flight', 'votes in, nothing logged', 'COMMIT logged, unsent', 'COMMIT sent to A only', 'COMMIT sent to both', 'never'];
const NET = 10, LOG = 5, WAIT = 100;

export function simulate({ crash, voteB = true, back = Infinity, peers = false }) {
  const q = [], msgs = [], life = { A: [[0, 'working']], B: [[0, 'working']], C: [[0, 'running']] };
  const st = { A: 'working', B: 'working' }, acked = {};
  let up = true, epoch = 0, logged = null, votes = {}, decided = null;
  const at = (t, f) => q.push([t, q.n = (q.n || 0) + 1, f]);
  const set = (t, n, v) => { if (n !== 'C') st[n] = v; life[n].push([t, v]); };
  const send = (t, from, to, text, f) => { msgs.push({ t, u: t + NET, from, to, text }); at(t + NET, f); };
  const done = (n) => st[n] === 'committed' || st[n] === 'aborted';
  const finish = (t, n, d) => { if (!done(n)) set(t, n, d === 'COMMIT' ? 'committed' : 'aborted'); };
  const toC = (t, n, text, f) => send(t, n, 'C', text, (u) => { if (up) f(u); });
  const deliver = (t, n) => send(t, 'C', n, decided, (u) => { finish(u, n, decided); toC(u, n, 'ACK', (v) => { acked[n] = 1; if (acked.A && acked.B) set(v, 'C', 'finished'); }); });
  const die = (t) => {
    up = false; epoch++; set(t, 'C', 'down');
    if (back < Infinity) at(back, (u) => { up = true; decided = logged || 'ABORT'; set(u, 'C', logged ? 'log: COMMIT' : 'no record'); ['A', 'B'].forEach((n) => { if (!done(n) || logged) deliver(u, n); else acked[n] = 1; }); });
  };
  const decide = (t, d) => {
    decided = d;
    if (d === 'ABORT') { set(t, 'C', 'abort'); ['A', 'B'].forEach((n) => { if (st[n] !== 'aborted') deliver(t, n); else acked[n] = 1; }); return; }
    if (crash === 2) { at(t + 2, die); return; }
    const e = epoch; set(t, 'C', 'forcing log');
    at(t + LOG, (u) => {
      if (e !== epoch) return;
      logged = 'COMMIT'; set(u, 'C', 'log: COMMIT');
      if (crash === 3) { at(u + 2, die); return; }
      deliver(u, 'A');
      if (crash !== 4) deliver(u, 'B');
      if (crash === 4 || crash === 5) at(u + 2, die);
    });
  };
  const prepare = (t, n) => {
    const yes = n === 'A' || voteB;
    at(t + LOG, (u) => {
      set(u, n, yes ? 'in doubt' : 'aborted');
      toC(u, n, yes ? 'YES' : 'NO', (v) => { votes[n] = yes; if (decided) return; if (!yes) decide(v, 'ABORT'); else if (votes.A && votes.B) decide(v, 'COMMIT'); });
    });
  };
  const ask = (t, n) => {
    if (done(n)) return;
    if (st[n] === 'working') { finish(t, n, 'ABORT'); return; }     // never voted: free to abort
    if (!peers) return;
    const o = n === 'A' ? 'B' : 'A';
    send(t, n, o, '?', (u) => { const s = st[o]; send(u, o, n, s === 'in doubt' ? 'unsure' : s, (v) => { if (s === 'committed') finish(v, n, 'COMMIT'); if (s === 'aborted') finish(v, n, 'ABORT'); }); });
  };
  if (crash === 0) at(2, die);
  else { at(0, (t) => { set(t, 'C', 'collecting'); ['A', 'B'].forEach((n) => send(t, 'C', n, 'PREPARE', (u) => prepare(u, n))); }); if (crash === 1) at(17, die); }
  if (crash < 6) ['A', 'B'].forEach((n) => at(WAIT, (t) => ask(t, n)));
  while (q.length) { q.sort((a, b) => a[0] - b[0] || a[1] - b[1]); const [t, , f] = q.shift(); f(t); }
  const freed = (n) => (done(n) ? life[n].find((e) => e[1] === st[n])[0] : Infinity);
  return { msgs, life, st, freed: { A: freed('A'), B: freed('B') } };
}
export const ms = (t) => (t === Infinity ? 'for ever' : t >= 1000 ? `${(t / 1000).toFixed(2)} s` : `${t} ms`);

export default function (lab) {
  const s = lab.canvas({ height: 520, label: 'Sequence diagram of two-phase commit with the state of each node over time' });
  const crash = lab.slider({ label: 'Coordinator crashes', min: 0, max: 6, step: 1, value: 3, format: (v) => CRASH[v] });
  const back = lab.select({ label: 'Coordinator is', value: '30000', options: [['Infinity', 'one machine, never returns'], ['30000', 'one machine, back after 30 s'], ['3000', 'replicated, new leader after 3 s']] });
  const vote = lab.select({ label: 'B votes', value: 'yes', options: [['yes', 'YES'], ['no', 'NO']] });
  const peers = lab.toggle({ label: 'In-doubt participants ask each other', value: true });
  lab.legend([['c1', 'Working, may abort alone'], ['c2', 'In doubt: locked, cannot decide'], ['c3', 'Committed'], ['c4', 'Aborted']]);
  const out = lab.readout('Outcome'), la = lab.readout('A holds its locks'), lb = lab.readout('B holds its locks');

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), r = simulate({ crash: crash.value, back: +back.value, voteB: vote.value === 'yes', peers: peers.value });
    const times = [...new Set([0, ...r.msgs.flatMap((m) => [m.t, m.u]), ...Object.values(r.life).flat().map((e) => e[0])])].sort((a, b) => a - b);
    const open = r.freed.A === Infinity || r.freed.B === Infinity;
    const small = s.w < 520, tx = small ? 46 : 78, bw = Math.min((s.w - tx) * 0.235, 132), y0 = 40, y1 = s.h - 14;
    const rows = times.length, Y = (t) => y0 + ((y1 - y0) * times.indexOf(t)) / rows;
    const mid = (tx + s.w) / 2, X = { A: tx + bw / 2, C: mid, B: s.w - bw / 2 - 1 };
    times.forEach((t, i) => {
      s.text(ms(t), tx - 8, Y(t) + 4, { size: 12, color: c.ink2, align: 'right' });
      ctx.strokeStyle = c.grid; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(tx, Y(t)); ctx.lineTo(s.w, Y(t)); ctx.stroke();
      if (i && t - times[i - 1] > 40) s.text('⋮', tx - 24, (Y(t) + Y(times[i - 1])) / 2 + 5, { size: 14, color: c.ink2 });
    });
    const tint = { working: c.c1, 'in doubt': c.c2, committed: c.c3, aborted: c.c4, down: c.ink3 };
    [['A', 'Participant A'], ['C', 'Coordinator'], ['B', 'Participant B']].forEach(([n, title]) => {
      s.text(small ? title.replace('Participant ', '').replace('Coordinator', 'Coord.') : title, X[n], 20, { align: 'center', weight: 650, size: 14 });
      const ev = r.life[n].filter((e, i, a) => !a[i + 1] || a[i + 1][0] !== e[0]);
      ev.forEach(([t, v], i) => {
        const top = Y(t), end = ev[i + 1] ? Y(ev[i + 1][0]) : y1, col = tint[v];
        ctx.fillStyle = lab.mix(c.bg, col || c.ink3, col ? (v === 'in doubt' ? 0.34 : 0.2) : 0.07); ctx.fillRect(X[n] - bw / 2, top, bw, end - top);
        ctx.strokeStyle = col || c.line2; ctx.lineWidth = 1.3; if (v === 'down') ctx.setLineDash([4, 4]); ctx.strokeRect(X[n] - bw / 2, top, bw, end - top); ctx.setLineDash([]);
        if (end - top > 15) s.text(v, X[n], top + Math.min((end - top) / 2, 26) + 4, { size: 12, align: 'center', weight: v === 'in doubt' || v === 'down' ? 650 : 400 });
      });
    });
    r.msgs.forEach((m) => {
      const dir = X[m.to] > X[m.from] ? 1 : -1, a = X[m.from] + (dir * bw) / 2, b = X[m.to] - (dir * bw) / 2, peer = m.from !== 'C' && m.to !== 'C';
      ctx.globalAlpha = 0.9; s.arrow(a, Y(m.t), b, Y(m.u), c.ink2, 1.6, 7); ctx.globalAlpha = 1;
      const f = peer ? 0.2 : 0.5, lx = a + (b - a) * f, ly = Y(m.t) + (Y(m.u) - Y(m.t)) * f - 4;
      const text = small && m.text === 'PREPARE' ? 'PREP' : m.text;
      s.font(12, 650); const tw = ctx.measureText(text).width; ctx.fillStyle = c.bg; ctx.globalAlpha = 0.85; ctx.fillRect(lx - tw / 2 - 2, ly - 11, tw + 4, 14); ctx.globalAlpha = 1;
      s.text(text, lx, ly, { size: 12, align: 'center', weight: 650 });
    });
    const unreached = vote.value === 'no' && crash.value > 1 && crash.value < 6;
    out(unreached ? 'aborted everywhere: B refused, so this crash point is never reached' : open ? 'undecided, participants blocked' : r.st.A === r.st.B ? `${r.st.A} everywhere` : 'SPLIT');
    la(ms(r.freed.A)); lb(ms(r.freed.B));
  });
}
