// Synchronous rumour spreading on a complete graph. Every round each node picks `fanout`
// distinct random peers. Push: informed nodes send. Pull: uninformed nodes ask. Push-pull: both.
// Whoever learns the rumour in a round starts passing it on in the next one.
export function gossipRound(known, { mode, fanout, loss }, rand) {
  const n = known.length, next = known.slice(), links = [];
  let messages = 0;
  for (let i = 0; i < n; i++) {
    const talks = mode === 'both' || (mode === 'push' ? known[i] : !known[i]);
    if (!talks) continue;
    const picked = new Set();
    while (picked.size < Math.min(fanout, n - 1)) { const j = Math.floor(rand() * n); if (j !== i) picked.add(j); }
    for (const j of picked) {
      messages++;
      if (rand() < loss) { links.push([i, j, 'lost']); continue; }
      let hit = false;
      if (mode !== 'pull' && known[i] && !known[j]) { hit = !next[j]; next[j] = true; }
      if (mode !== 'push' && known[j] && !known[i]) { hit = !next[i]; next[i] = true; }
      links.push([i, j, hit ? 'new' : 'idle']);
    }
  }
  return { next, links, messages };
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 1, maxHeight: 400, label: 'Nodes that have heard the rumour, and the messages of the last round' });
  const g = lab.canvas({ parent: right, aspect: 1, maxHeight: 400, label: 'Number of informed nodes after each round' });
  let known, links, history, sent, wait, rand, seed = 11, origin = 0;
  const mode = lab.select({ label: 'Style', value: 'push', options: [['push', 'Push'], ['pull', 'Pull'], ['both', 'Push-pull']], onChange: () => reset() });
  const size = lab.slider({ label: 'Nodes', min: 4, max: 10, step: 1, value: 7, format: (x) => String(2 ** x), onInput: () => { origin = 0; reset(); } });
  const fan = lab.slider({ label: 'Peers contacted per round', min: 1, max: 4, step: 1, value: 1, onInput: () => reset() });
  const loss = lab.slider({ label: 'Messages lost', min: 0, max: 0.6, step: 0.05, value: 0, format: (x) => `${Math.round(100 * x)}%`, onInput: () => reset() });
  lab.legend([['accent', 'Informed'], ['ink3', 'Not yet'], ['c2', 'Message that told someone new']]);
  const round = lab.readout('Round');
  const heard = lab.readout('Informed');
  const msgs = lab.readout('Messages per node');
  const theory = lab.readout('Theory for push to 1 peer, log₂N + ln N');

  const count = () => known.reduce((a, x) => a + x, 0);
  function reset(from = origin) {
    origin = from; rand = lab.rng(seed);
    known = Array.from({ length: 2 ** size.value }, (_, i) => i === origin);
    links = []; history = [[0, 1]]; sent = 0; wait = 0.9;
  }
  function step() {
    if (count() === known.length) { links = []; return; }
    const r = gossipRound(known, { mode: mode.value, fanout: fan.value, loss: loss.value }, rand);
    known = r.next; links = r.links; sent += r.messages;
    history.push([history.length, count()]);
  }
  const place = (i) => { const n = known.length, r = (Math.min(s.w, s.h) / 2 - 14) * Math.sqrt((i + 0.5) / n), a = i * 2.399963; return [s.w / 2 + r * Math.cos(a), s.h / 2 + r * Math.sin(a)]; };
  s.pointer({ onDown(x, y) {
    let near = 0, d = Infinity;
    known.forEach((_, i) => { const [a, b] = place(i), e = Math.hypot(a - x, b - y); if (e < d) { d = e; near = i; } });
    seed++; reset(near); return true;
  } });
  reset();
  for (let i = 0; i < 6; i++) step(); // start mid-spread so a paused lab shows something

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), n = known.length;
    const order = { idle: 0, lost: 1, new: 2 };
    if (n <= 256) [...links].sort((a, b) => order[a[2]] - order[b[2]]).forEach(([i, j, kind]) => {
      ctx.globalAlpha = kind === 'new' ? 1 : 0.35; ctx.lineWidth = kind === 'new' ? 1.8 : 1;
      ctx.strokeStyle = kind === 'new' ? c.c2 : c.ink3; ctx.setLineDash(kind === 'lost' ? [2, 5] : []);
      ctx.beginPath(); ctx.moveTo(...place(i)); ctx.lineTo(...place(j)); ctx.stroke();
    });
    ctx.globalAlpha = 1; ctx.setLineDash([]);
    const r = lab.clamp(60 / Math.sqrt(n), 3, 9);
    known.forEach((k, i) => {
      const [x, y] = place(i);
      s.dot(x, y, k ? r : r * 0.8, k ? c.accent : c.bg, false);
      if (!k) { ctx.lineWidth = 1.4; ctx.strokeStyle = c.ink3; ctx.stroke(); }
      if (i === origin) { ctx.beginPath(); ctx.arc(x, y, r + 4, 0, 7); ctx.lineWidth = 2; ctx.strokeStyle = c.ink; ctx.stroke(); }
    });
    g.clear();
    const pushTime = Math.log2(n) + Math.log(n);
    const p = g.plot({ x: [0, Math.max(Math.ceil(pushTime) + 2, history.length)], y: [0, n * 1.06], xlabel: 'round', ylabel: 'informed nodes', yfmt: (v) => String(Math.round(v)) });
    p.hline(n, { label: 'everyone' });
    p.line(history, { color: c.accent });
    p.points(history, { color: c.accent, r: 4 });
    round(history.length - 1); heard(`${count()} of ${n}`); msgs((sent / n).toFixed(1)); theory(`${pushTime.toFixed(1)} rounds`);
  });
  lab.loop((dt) => { wait -= dt; if (wait > 0) return; wait = 0.9; if (count() === known.length) { if (links.length) links = []; } else step(); });
  lab.button('One round', () => { lab.play(false); step(); });
  lab.button('New rumour', () => { seed++; reset(Math.floor(rand() * known.length)); lab.play(true); });
}
