// Five Raft servers exchanging real RequestVote and AppendEntries messages (Ongaro and
// Ousterhout, 2014, Figure 2), plus the no-op entry a new leader commits (section 8).
// Not included: PreVote, CheckQuorum, membership changes and snapshots.
// Election timeouts are the paper's 150-300 ms. Heartbeats every 50 ms and a 16-24 ms one-way delay are chosen to suit.
const HEARTBEAT = 50;

export class Raft {
  constructor(rand, n = 5) {
    Object.assign(this, { rand, t: 0, msgs: [], events: [], applied: [], leaders: {}, seq: 0, violation: '' });
    this.nodes = Array.from({ length: n }, (_, id) => ({ id, up: true, side: 0, role: 'follower', term: 0, vote: null, log: [], commit: 0, votes: new Set(), next: [], match: [] }));
    this.majority = Math.floor(n / 2) + 1;
    this.nodes.forEach((s) => this.resetTimer(s));
  }
  note(text) { this.events.push([this.t, text]); if (this.events.length > 30) this.events.shift(); }
  resetTimer(s) { s.span = 150 + 150 * this.rand(); s.deadline = this.t + s.span; }
  send(from, to, m) { this.msgs.push({ ...m, term: from.term, from, to, t0: this.t, t1: this.t + 16 + 8 * this.rand() }); }
  others(s) { return this.nodes.filter((o) => o !== s); }
  lastTerm(s) { return s.log.length ? s.log[s.log.length - 1].term : 0; }

  tick(ms) { for (let i = 0; i < ms; i++) this.step(); }
  step() {
    this.t += 1;
    const live = [];
    const due = [];
    for (const m of this.msgs) {
      // A partition swallows the message half way; a crashed server never sees it.
      if (!m.crossed && this.t >= (m.t0 + m.t1) / 2) { if (m.from.side !== m.to.side) continue; m.crossed = true; }
      (this.t >= m.t1 ? due : live).push(m);
    }
    this.msgs = live;
    due.forEach((m) => { if (m.to.up) this.receive(m.to, m); });
    for (const s of this.nodes) {
      if (!s.up) continue;
      if (s.role === 'leader') { if (this.t >= s.beat) this.broadcast(s); } else if (this.t >= s.deadline) this.campaign(s);
    }
  }
  campaign(s) {
    s.role = 'candidate'; s.term += 1; s.vote = s.id; s.votes = new Set([s.id]);
    this.resetTimer(s);
    this.note(`S${s.id + 1} timed out: candidate for term ${s.term}`);
    this.others(s).forEach((o) => this.send(s, o, { type: 'vote', lastIndex: s.log.length, lastTerm: this.lastTerm(s) }));
  }
  lead(s) {
    s.role = 'leader';
    s.next = this.nodes.map(() => s.log.length + 1);
    s.match = this.nodes.map(() => 0);
    if (this.leaders[s.term] != null && this.leaders[s.term] !== s.id) this.violation = `two leaders in term ${s.term}`;
    this.leaders[s.term] = s.id;
    this.note(`S${s.id + 1} won term ${s.term} with ${s.votes.size} votes`);
    s.log.push({ term: s.term, cmd: '–' });
    this.broadcast(s);
  }
  broadcast(s) { s.beat = this.t + HEARTBEAT; this.others(s).forEach((o) => this.append(s, o)); }
  append(s, o) {
    const prev = s.next[o.id] - 1;
    this.send(s, o, { type: 'append', prev, prevTerm: prev ? s.log[prev - 1].term : 0, entries: s.log.slice(prev), commit: s.commit });
  }
  receive(s, m) {
    if (m.term > s.term) {
      if (s.role === 'leader') { this.note(`S${s.id + 1} saw term ${m.term} and stepped down`); this.resetTimer(s); }
      s.term = m.term; s.vote = null; s.role = 'follower';
    }
    if (m.type === 'vote') {
      const fresh = m.lastTerm > this.lastTerm(s) || (m.lastTerm === this.lastTerm(s) && m.lastIndex >= s.log.length);
      const ok = m.term === s.term && (s.vote === null || s.vote === m.from.id) && fresh;
      if (ok) { s.vote = m.from.id; this.resetTimer(s); }
      this.send(s, m.from, { type: 'voted', ok });
    } else if (m.type === 'voted') {
      if (s.role !== 'candidate' || m.term !== s.term || !m.ok) return;
      s.votes.add(m.from.id);
      if (s.votes.size >= this.majority) this.lead(s);
    } else if (m.type === 'append') {
      if (m.term < s.term) { this.send(s, m.from, { type: 'appended', ok: false, prev: m.prev }); return; }
      s.role = 'follower';
      this.resetTimer(s);
      if (m.prev && s.log[m.prev - 1]?.term !== m.prevTerm) { this.send(s, m.from, { type: 'appended', ok: false, prev: m.prev }); return; }
      m.entries.forEach((e, i) => {
        const at = m.prev + i;
        if (s.log[at] && s.log[at].term !== e.term) { this.note(`S${s.id + 1} dropped conflicts from index ${at + 1}`); s.log.length = at; }
        if (!s.log[at]) s.log.push(e);
      });
      const last = m.prev + m.entries.length;
      this.commitTo(s, Math.min(m.commit, last));
      this.send(s, m.from, { type: 'appended', ok: true, match: last });
    } else if (s.role === 'leader' && m.term === s.term) {
      const f = m.from.id;
      if (m.ok) {
        s.match[f] = Math.max(s.match[f], m.match);
        s.next[f] = Math.max(s.next[f], s.match[f] + 1);
        const stored = this.nodes.map((o) => (o === s ? s.log.length : s.match[o.id])).sort((a, b) => b - a)[this.majority - 1];
        // Only an entry of the leader's own term is committed by counting replicas.
        if (stored > s.commit && s.log[stored - 1].term === s.term) this.commitTo(s, stored);
      } else if (m.prev === s.next[f] - 1) { s.next[f] = Math.max(s.match[f] + 1, m.prev); this.append(s, m.from); }
    }
  }
  commitTo(s, index) {
    for (; s.commit < index; s.commit++) {
      const e = s.log[s.commit], known = this.applied[s.commit];
      if (known && (known.term !== e.term || known.cmd !== e.cmd)) this.violation = `different entries committed at index ${s.commit + 1}`;
      if (!known) this.applied[s.commit] = e;
    }
  }
  write() {
    const heads = this.nodes.filter((s) => s.up && s.role === 'leader');
    if (!heads.length) this.note('Client: no leader, the write is refused');
    heads.forEach((s) => {
      const cmd = String.fromCharCode(97 + (this.seq++ % 26));
      s.log.push({ term: s.term, cmd });
      this.note(`S${s.id + 1} appended “${cmd}” in term ${s.term}`);
      this.broadcast(s);
    });
  }
  crash(s) { // term, vote and log are on disk; everything else is lost
    s.up = !s.up;
    this.note(`S${s.id + 1} ${s.up ? 'restarted from its disk' : 'crashed'}`);
    s.role = 'follower'; s.commit = 0; this.resetTimer(s);
  }
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const g = lab.canvas({ parent: left, height: 400, label: 'Five Raft servers and the messages between them' });
  const l = lab.canvas({ parent: right, height: 400, label: 'The replicated log on each server, and recent events' });
  let raft, pos, seed = 4;
  const mode = lab.select({ label: 'Clicking a server', value: 'move', options: [['move', 'moves it across a partition'], ['crash', 'crashes or restarts it']] });
  const speed = lab.slider({ label: 'Network time per second', min: 10, max: 250, step: 5, value: 45, format: (v) => `${v} ms` });
  lab.legend([['accent', 'Leader'], ['c4', 'Candidate, vote messages'], ['c1', 'AppendEntries (large if it carries entries); hollow: replies']]);
  const who = lab.readout('Leaders');
  const done = lab.readout('Committed entries');
  const safe = lab.readout('Safety');

  const R = 21;
  const cut = () => new Set(raft.nodes.map((s) => s.side)).size > 1;
  function target(s) {
    const group = cut() ? raft.nodes.filter((o) => o.side === s.side) : raft.nodes;
    const a = (2 * Math.PI * group.indexOf(s)) / group.length - Math.PI / 2;
    const rad = group.length === 1 ? 0 : cut() ? Math.min(g.w * 0.145, 62) + (group.length > 3 ? 6 : 0) : Math.min(g.w * 0.36, 138);
    const cx = cut() ? g.w * (s.side ? 0.755 : 0.245) : g.w / 2;
    return [cx + rad * Math.cos(a), g.h / 2 + rad * Math.sin(a) * (cut() ? 1.45 : 1)];
  }
  function reset() {
    raft = new Raft(lab.rng(seed++)); pos = null;
    const isLed = () => raft.nodes.some((s) => s.role === 'leader');
    while (!isLed()) raft.tick(1);
    raft.tick(70); raft.write(); raft.tick(110); raft.write(); raft.tick(9);
  }
  g.pointer({ onDown(x, y) {
    const s = raft.nodes.find((o) => Math.hypot(x - pos[o.id][0], y - pos[o.id][1]) < R + 9);
    if (!s) return false;
    if (mode.value === 'crash') raft.crash(s);
    else { s.side = 1 - s.side; raft.note(cut() ? `S${s.id + 1} moved across the partition` : 'Network whole again'); }
    return true;
  } });
  reset();

  const termColor = (t) => lab.colors[`c${((t - 1) % 8) + 1}`];
  function drawNet() {
    const c = lab.colors, ctx = g.clear();
    if (!pos || !lab.playing) pos = raft.nodes.map(target);
    ctx.lineWidth = 1.2; ctx.strokeStyle = c.line2;
    raft.nodes.forEach((a) => raft.nodes.slice(a.id + 1).forEach((b) => {
      if (a.side !== b.side) return;
      ctx.beginPath(); ctx.moveTo(...pos[a.id]); ctx.lineTo(...pos[b.id]); ctx.stroke();
    }));
    if (cut()) {
      ctx.strokeStyle = c.c2; ctx.lineWidth = 2; ctx.setLineDash([7, 6]);
      ctx.beginPath(); ctx.moveTo(g.w / 2, 30); ctx.lineTo(g.w / 2, g.h - 10); ctx.stroke(); ctx.setLineDash([]);
      g.text('network partition', g.w / 2, 20, { align: 'center', color: c.ink2 });
    }
    raft.msgs.forEach((m) => {
      const f = (raft.t - m.t0) / (m.t1 - m.t0), [ax, ay] = pos[m.from.id], [bx, by] = pos[m.to.id];
      const reply = m.type === 'voted' || m.type === 'appended', col = m.type.startsWith('vote') ? c.c4 : c.c1;
      ctx.beginPath(); ctx.arc(ax + (bx - ax) * f, ay + (by - ay) * f, m.entries?.length ? 7 : 4.5, 0, 7);
      ctx.fillStyle = reply ? c.bg : col; ctx.fill();
      ctx.lineWidth = 2; ctx.strokeStyle = reply && !m.ok ? c.c2 : col; ctx.stroke();
    });
    raft.nodes.forEach((s) => {
      const [x, y] = pos[s.id], head = s.role === 'leader';
      ctx.globalAlpha = s.up ? 1 : 0.55;
      ctx.beginPath(); ctx.arc(x, y, R, 0, 7);
      ctx.fillStyle = head ? c.accent : s.role === 'candidate' ? lab.mix(c.bg, c.c4, 0.35) : c.surface; ctx.fill();
      ctx.lineWidth = 1.8; ctx.strokeStyle = head ? c.accent : s.role === 'candidate' ? c.c4 : c.ink3;
      ctx.setLineDash(s.up ? [] : [4, 4]); ctx.stroke(); ctx.setLineDash([]);
      g.text(`S${s.id + 1}`, x, y - 2, { align: 'center', weight: 650, color: head ? c.bg : c.ink });
      g.text(`t${s.term}`, x, y + 13, { align: 'center', size: 12, color: head ? c.bg : c.ink2 });
      ctx.globalAlpha = 1;
      if (s.up && !head) { // time left before this server starts an election
        ctx.strokeStyle = c.ink3; ctx.lineWidth = 3;
        ctx.beginPath(); ctx.arc(x, y, R + 5, -Math.PI / 2, -Math.PI / 2 + 2 * Math.PI * lab.clamp((s.deadline - raft.t) / 300, 0, 1)); ctx.stroke();
      }
      const tag = !s.up ? 'crashed' : s.role === 'follower' ? '' : s.role;
      if (tag) { ctx.lineWidth = 5; ctx.strokeStyle = c.bg; ctx.textAlign = 'center'; g.font(12); ctx.strokeText(tag, x, y + R + 19); g.text(tag, x, y + R + 19, { align: 'center', size: 12, color: c.ink2 }); }
    });
  }
  function drawLogs() {
    const c = lab.colors, ctx = l.clear(), x0 = 32, cw = 31, rowH = 45, y0 = 40;
    const fit = Math.floor((l.w - x0) / cw), max = Math.max(...raft.nodes.map((s) => s.log.length));
    const from = Math.max(0, max - fit);
    l.text('Log index', 0, 12, { size: 12, color: c.ink2 });
    for (let i = from; i < from + fit; i++) l.text(i + 1, x0 + (i - from) * cw + cw / 2, 30, { size: 12, color: c.ink2, align: 'center' });
    raft.nodes.forEach((s, r) => {
      const y = y0 + r * rowH;
      l.text(`S${s.id + 1}`, 0, y + 22, { weight: s.role === 'leader' ? 700 : 400, color: s.up ? c.ink : c.ink3 });
      s.log.slice(from).forEach((e, i) => {
        const fixed = from + i < s.commit, col = termColor(e.term), x = x0 + i * cw;
        ctx.fillStyle = fixed ? col : lab.mix(c.bg, col, 0.12); ctx.fillRect(x + 1, y, cw - 3, 36);
        ctx.strokeStyle = col; ctx.lineWidth = 1.5; ctx.setLineDash(fixed ? [] : [4, 3]); ctx.strokeRect(x + 1, y, cw - 3, 36); ctx.setLineDash([]);
        l.text(e.cmd, x + cw / 2, y + 15, { align: 'center', weight: 650, color: fixed ? c.bg : c.ink });
        l.text(`t${e.term}`, x + cw / 2, y + 30, { align: 'center', size: 12, color: fixed ? c.bg : c.ink2 });
      });
    });
    const y1 = y0 + 5 * rowH + 12;
    l.text('Solid: known committed here. Dashed: not yet known.', 0, y1, { size: 12, color: c.ink2 });
    raft.events.slice(-5).forEach(([t, text], i, all) => {
      const col = i === all.length - 1 ? c.ink : c.ink2;
      l.text(`${t} ms`, 0, y1 + 27 + i * 20, { size: 12, color: c.ink2 }); l.text(text, 62, y1 + 27 + i * 20, { size: 12.5, color: col });
    });
  }
  lab.draw(() => {
    drawNet(); drawLogs();
    who(raft.nodes.filter((s) => s.up && s.role === 'leader').map((s) => `S${s.id + 1} (term ${s.term})`).join(', ') || 'none');
    done(raft.applied.length);
    safe(raft.violation || 'no conflict');
  });
  let owed = 0;
  lab.loop((dt) => {
    owed += dt * speed.value;
    raft.tick(Math.floor(owed)); owed %= 1;
    pos ||= raft.nodes.map(target);
    pos = pos.map((p, i) => { const q = target(raft.nodes[i]), k = 1 - Math.exp(-dt * 9); return [p[0] + (q[0] - p[0]) * k, p[1] + (q[1] - p[1]) * k]; });
  });
  lab.button('Client write', () => raft.write());
  lab.button('Cut off the leader', () => {
    const head = raft.nodes.filter((s) => s.up && s.role === 'leader').sort((a, b) => b.term - a.term)[0];
    if (!head) return;
    const mate = raft.nodes[(head.id + 1) % 5];
    raft.nodes.forEach((s) => { s.side = s === head || s === mate ? 1 : 0; });
    raft.note(`Partition: S${head.id + 1} and S${mate.id + 1} against the other three`);
  });
  lab.button('Heal', () => { raft.nodes.forEach((s) => { s.side = 0; if (!s.up) raft.crash(s); }); raft.note('Network whole again, all servers up'); });
  lab.button('Reset', reset);
}
