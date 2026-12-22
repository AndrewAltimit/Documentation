// One topic and one consumer group. Records are placed with Kafka's real default rule for
// keyed records, toPositive(murmur2(key)) % partitions. Members get a sticky, balanced
// assignment; a partition changes hands only when it must. Offsets are committed on a
// timer, so a crash replays whatever was processed since the last commit.
// Time is compressed: commit every 1.5 s (Kafka default 5 s), session timeout 3 s (default 45 s).
const SERVICE = 4, COMMIT = 1.5, SESSION = 3, KEYS = 8;

export function murmur2(bytes) {
  const m = 0x5bd1e995, n = bytes.length;
  let h = (0x9747b28c ^ n) | 0, i = 0;
  for (; i + 4 <= n; i += 4) {
    let k = bytes[i] | (bytes[i + 1] << 8) | (bytes[i + 2] << 16) | (bytes[i + 3] << 24);
    k = Math.imul(k, m); k ^= k >>> 24; k = Math.imul(k, m);
    h = Math.imul(h, m) ^ k;
  }
  if (n - i === 3) h ^= bytes[i + 2] << 16;
  if (n - i >= 2) h ^= bytes[i + 1] << 8;
  if (n - i >= 1) { h ^= bytes[i]; h = Math.imul(h, m); }
  h ^= h >>> 13; h = Math.imul(h, m); h ^= h >>> 15;
  return h | 0;
}
export const partitionFor = (key, count) => (murmur2(new TextEncoder().encode(key)) & 0x7fffffff) % count;

/** Keep what each live member has, up to its fair share, then hand out the rest. */
export function assign(partitions, members) {
  const n = members.length;
  if (!n) { partitions.forEach((p) => { p.owner = null; }); return; }
  const lo = Math.floor(partitions.length / n);
  let extra = partitions.length % n;
  const has = new Map(members.map((c) => [c.id, 0]));
  const order = members.slice().sort((a, b) => partitions.filter((p) => p.owner === b.id).length - partitions.filter((p) => p.owner === a.id).length);
  const cap = new Map(order.map((c) => [c.id, lo + (extra-- > 0 ? 1 : 0)]));
  const orphans = partitions.filter((p) => !has.has(p.owner) || (has.set(p.owner, has.get(p.owner) + 1), has.get(p.owner) > cap.get(p.owner)));
  orphans.forEach((p) => {
    const c = order.find((m) => partitions.filter((q) => q.owner === m.id && !orphans.includes(q)).length + orphans.filter((q) => q.next === m.id).length < cap.get(m.id));
    p.next = c.id;
  });
  orphans.forEach((p) => { p.owner = p.next; delete p.next; p.position = p.committed; });
}

export function cluster(partitionCount, consumerCount, random) {
  const S = { t: 0, parts: [], members: [], dups: 0, nextId: 1, history: [], due: 0, event: '' };
  const live = () => S.members.filter((c) => !c.dead);
  const part = () => ({ log: [], position: 0, committed: 0, owner: null, read: 0 });
  const commit = (c) => S.parts.forEach((p) => { if (p.owner === c.id) p.committed = p.position; });
  S.live = live;
  S.lag = (p) => p.log.length - p.committed;
  S.join = () => { S.members.push({ id: S.nextId++, credit: 0, clock: random() * COMMIT, dead: 0, turn: 0 }); live().forEach(commit); assign(S.parts, S.members); S.event = 'joined'; };
  S.leave = () => { const c = live().pop(); if (!c) return; commit(c); S.members.splice(S.members.indexOf(c), 1); live().forEach(commit); assign(S.parts, S.members); };
  // The victim is whoever has the most processed but uncommitted work, so the replay is visible.
  S.crash = () => { const open = (c) => S.parts.reduce((n, p) => n + (p.owner === c.id ? p.position - p.committed : 0), 0), c = live().sort((a, b) => open(b) - open(a))[0]; if (c) c.dead = S.t + SESSION; };
  S.addPartition = () => { S.parts.push(part()); live().forEach(commit); assign(S.parts, S.members); };
  S.step = (dt, rate, hot) => {
    S.t += dt;
    S.due += rate * dt;
    while (S.due >= 1) {
      S.due -= 1;
      const k = hot && random() < 0.5 ? 1 : 1 + Math.floor(random() * KEYS);
      S.parts[partitionFor(`truck-${k}`, S.parts.length)].log.push(k);
    }
    const expired = S.members.filter((c) => c.dead && c.dead <= S.t);
    if (expired.length) { S.members = S.members.filter((c) => !expired.includes(c)); live().forEach(commit); assign(S.parts, S.members); }
    live().forEach((c) => {
      const mine = S.parts.filter((p) => p.owner === c.id);
      c.credit = Math.min(c.credit + SERVICE * dt, 1.5);
      while (c.credit >= 1) {
        const ready = mine.filter((p) => p.position < p.log.length);
        if (!ready.length) break;
        const p = ready[c.turn++ % ready.length];
        if (p.position < p.read) S.dups++; else p.read = p.position + 1;
        p.position++; c.credit--;
      }
      c.clock += dt;
      if (c.clock >= COMMIT) { c.clock -= COMMIT; commit(c); }
    });
    if (!S.history.length || S.t - S.history[S.history.length - 1][0] >= 0.2) S.history.push([S.t, S.parts.reduce((a, p) => a + S.lag(p), 0)]);
  };
  for (let i = 0; i < partitionCount; i++) S.parts.push(part());
  for (let i = 0; i < consumerCount; i++) S.join();
  return S;
}

export default function (lab) {
  const s = lab.canvas({ aspect: 0.42, minHeight: 330, maxHeight: 370, label: 'Partitions of a topic as rows of records, with the consumers that own them' });
  const g = lab.canvas({ height: 170, label: 'Total consumer lag against time' });
  let S;
  const rate = lab.slider({ label: 'Produce rate', min: 2, max: 24, step: 1, value: 10, format: (v) => `${v} records/s` });
  const count = lab.slider({ label: 'Consumers in the group', min: 1, max: 6, step: 1, value: 3, onInput(v) { while (S.live().length < v) S.join(); while (S.live().length > v) S.leave(); } });
  const hot = lab.toggle({ label: 'One hot key (half the traffic)' });
  const lagOut = lab.readout('Total lag'), idleOut = lab.readout('Idle consumers'), dupOut = lab.readout('Processed twice'), splitOut = lab.readout('Keys in two partitions');
  const reset = () => { S = cluster(4, count.value, lab.rng(4)); for (let i = 0; i < 160; i++) S.step(0.05, rate.value, hot.value); };
  reset();

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), narrow = s.w < 560;
    const L = 30, boxW = narrow ? 82 : 150, R = s.w - boxW, stripR = R - (narrow ? 54 : 120), n = S.parts.length;
    const rowH = Math.min((s.h - 34) / n, 74), cell = Math.min(rowH * 0.5, narrow ? 17 : 24), cells = Math.floor((stripR - L) / cell);
    const top = 26, py = (i) => top + rowH * (i + 0.5);
    const cy = (i) => top + ((rowH * n) / S.members.length) * (i + 0.5);
    s.text(narrow ? 'Partitions (newest right)' : 'Partitions, newest record on the right', L, 14, { color: c.ink2, size: 12.5 });
    s.text('Consumers', s.w - boxW, 14, { color: c.ink2, size: 12.5 });
    S.parts.forEach((p, i) => {
      const y = py(i), from = Math.max(0, p.log.length - cells), x0 = stripR - cells * cell;
      s.text(`P${i}`, 2, y, { base: 'middle', weight: 600 });
      ctx.strokeStyle = c.line2; ctx.lineWidth = 1; ctx.strokeRect(x0 - 0.5, y - cell / 2 - 0.5, cells * cell + 1, cell + 1);
      for (let o = from; o < p.log.length; o++) {
        const k = p.log[o], x = x0 + (o - from + cells - (p.log.length - from)) * cell, done = o < p.position;
        ctx.globalAlpha = done ? 0.22 : 1; ctx.fillStyle = c[`c${k}`]; ctx.fillRect(x + 1, y - cell / 2 + 1, cell - 2, cell - 2); ctx.globalAlpha = 1;
        s.text(String(k), x + cell / 2, y + 0.5, { align: 'center', base: 'middle', size: 12, weight: 600, color: done ? c.ink2 : c.bg });
      }
      const at = p.committed - from + cells - (p.log.length - from);
      if (at >= 0) { const x = x0 + at * cell, b = y + cell / 2 + 2; ctx.fillStyle = c.ink; ctx.beginPath(); ctx.moveTo(x, b); ctx.lineTo(x - 5, b + 8); ctx.lineTo(x + 5, b + 8); ctx.fill(); }
      const j = S.members.findIndex((m) => m.id === p.owner), lag = S.lag(p);
      s.text(narrow ? `${lag}` : `lag ${lag}`, stripR + 6, y, { base: 'middle', size: 12, weight: 600, color: lag > 20 ? c.c2 : c.ink2 });
      if (j >= 0) { ctx.setLineDash(S.members[j].dead ? [4, 4] : []); s.arrow(stripR + (narrow ? 28 : 52), y, R - 3, cy(j), S.members[j].dead ? c.ink3 : c.ink2, 1.6, 7); ctx.setLineDash([]); }
    });
    S.members.forEach((m, j) => {
      const owned = S.parts.map((p, i) => (p.owner === m.id ? `P${i}` : '')).filter(Boolean), y = cy(j), h = Math.min(38, (rowH * n) / S.members.length - 5);
      ctx.fillStyle = c.surface; ctx.strokeStyle = m.dead ? c.c2 : owned.length ? c.accent : c.line2; ctx.lineWidth = 1.6;
      ctx.setLineDash(m.dead || !owned.length ? [4, 4] : []); ctx.beginPath(); ctx.rect(R + 1, y - h / 2, boxW - 3, h); ctx.fill(); ctx.stroke(); ctx.setLineDash([]);
      const note = m.dead ? 'crashed' : owned.length ? owned.join(' ') : 'idle';
      s.text(narrow ? `C${m.id}` : `Consumer ${m.id}`, R + 8, y - 7, { base: 'middle', size: 12.5, weight: 600 });
      s.text(note, R + 8, y + 9, { base: 'middle', size: 12, color: m.dead ? c.c2 : c.ink2 });
    });
    g.clear();
    const t1 = Math.max(S.t, 20), h = S.history.filter((d) => d[0] >= t1 - 40), lag = h[h.length - 1][1];
    const p = g.plot({ x: [Math.max(0, t1 - 40), t1], y: [0, Math.max(20, ...h.map((d) => d[1])) * 1.1], xlabel: 'time (s)', ylabel: 'total lag (records not yet committed)', yticks: 3 });
    p.area(h, { color: c.accent }); p.line(h, { color: c.accent });
    lagOut(lag);
    idleOut(S.live().filter((m) => !S.parts.some((q) => q.owner === m.id)).length);
    dupOut(S.dups);
    const homes = Array.from({ length: KEYS }, (_, k) => S.parts.filter((q) => q.log.includes(k + 1)).length);
    splitOut(homes.filter((x) => x > 1).length);
  });
  lab.loop((dt) => { S.step(dt, rate.value, hot.value); if (count.value !== Math.max(1, S.live().length)) count.value = S.live().length; });
  lab.button('Crash a consumer', () => { if (S.live().length > 1) { S.crash(); count.value = S.live().length; } });
  lab.button('Add a partition', () => { if (S.parts.length < 6) S.addPartition(); });
  lab.button('Reset', () => { count.value = 3; reset(); });
}
