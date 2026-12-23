// A discrete simulation of the loops that keep a ReplicaSet at its desired count.
//   ReplicaSet controller: counts pods that are not terminating, creates or deletes the difference.
//   Scheduler: takes one unbound pod at a time, filters nodes (cordon, taint, free slots), picks the emptiest.
//   Kubelet: starts bound pods, reports Ready, and finishes deletions.
//   Node lifecycle controller: 50 s without a heartbeat -> NotReady and tainted; pods tolerate the taint for 300 s.
// Those two node timers and drain's 5 s retry are the Kubernetes defaults; start-up latencies are illustrative.
const NODES = ['node-a', 'node-b', 'node-c'], SLOTS = 4, GRACE = 50, TOLERATE = 300, H = 0.05;
const CH = 'bcdfghjklmnpqrstvwxz2456789';

export default function (lab) {
  const s = lab.canvas({ height: 262, label: 'Three nodes and the pods bound to them, with a strip for pods that have no node' });
  const [a, b] = lab.row(2);
  const g = lab.canvas({ parent: a, height: 210, label: 'Desired replicas, Service endpoints and pods really serving, against time' });
  const l = lab.canvas({ parent: b, height: 210, label: 'Log of recent actions by each component' });
  let rand, t, pods, nodes, log, hist, next, mark, busy, blocked, eps, budget;

  const say = (who, what) => { if (log.length && log[log.length - 1].what === what) return; log.push({ t, who, what }); if (log.length > 40) log.shift(); busy = t; };
  const live = (p) => !p.end;
  const isReady = (p) => p.phase === 'Running' && p.ready;      // what the API server believes
  const serving = (p) => isReady(p) && live(p) && nodes[p.node].up;
  const remove = (p, who) => { p.end = t + 2.5; say(who, `${who === 'drain' ? 'evict' : 'delete'} pod ${p.id}`); };
  const cp = () => plane.value;

  const want = lab.slider({ label: 'Desired replicas', min: 0, max: 12, step: 1, value: 6, onInput: (v) => { poke(); say('you', `set replicas: ${v}`); } });
  const plane = lab.select({ label: 'Control plane', options: [['ok', 'All running'], ['sched', 'Scheduler stopped'], ['cm', 'Controller manager stopped']], onChange: (v) => { poke(); say('you', { ok: 'start all components', sched: 'stop the scheduler', cm: 'stop controller manager' }[v]); } });
  const clock = lab.readout('Cluster clock');
  const ep = lab.readout('Service endpoints');
  const sv = lab.readout('Really serving');
  const state = lab.readout('State');

  function poke() { mark = t; busy = t; lab.play(true); }
  function boot() {
    rand = lab.rng(7); t = 0; pods = []; log = []; hist = []; mark = 0; busy = 0; blocked = false; eps = 0; budget = 0;
    nodes = NODES.map((name) => ({ name, up: true, ready: true, cordon: false, drain: false, seen: 0 }));
    next = { rs: 0.4, sched: 0.6, drain: 0 };
    say('you', `apply, replicas: ${want.value}`);
    for (let i = 0; i < 14 / H; i++) step(H);
  }

  function step(h) {
    t += h;
    const cm = cp() !== 'cm', sch = cp() !== 'sched';
    // node lifecycle controller
    nodes.forEach((n, i) => {
      if (n.up) { n.seen = t; if (!n.ready && cm) { n.ready = true; pods.forEach((p) => { if (p.node === i && p.phase === 'Running') p.ready = p.boot <= t; }); say('node ctrl', `${n.name} is Ready again`); } return; }
      if (!cm) return;
      if (n.ready && t - n.seen >= GRACE) { n.ready = false; n.bad = t; pods.forEach((p) => { if (p.node === i) p.ready = false; }); say('node ctrl', `${n.name} is NotReady`); }
      if (!n.ready && t - n.bad >= TOLERATE) pods.forEach((p) => { if (p.node === i && live(p)) { p.end = Infinity; say('node ctrl', `evict pods from ${n.name}`); } });
    });
    // ReplicaSet controller
    if (cm && t >= next.rs) {
      next.rs = t + 0.4;
      const act = pods.filter(live), diff = want.value - act.length;
      if (diff > 0) { for (let i = 0; i < diff; i++) pods.push({ id: Array.from({ length: 3 }, () => CH[Math.floor(rand() * CH.length)]).join(''), born: t, node: null, phase: 'Pending', ready: false }); say('replicaset', `${act.length} of ${want.value}: create ${diff}`); }
      if (diff < 0) {
        const all = [...act], co = (p) => all.filter((q) => q.node === p.node && q.ready).length; // the controller's own ranking, in outline
        act.sort((p, q) => (p.node === null ? 0 : 1) - (q.node === null ? 0 : 1) || p.ready - q.ready || co(q) - co(p) || q.born - p.born);
        act.slice(0, -diff).forEach((p) => { p.end = t + 2.5; });
        say('replicaset', `${act.length} of ${want.value}: delete ${-diff}`);
      }
    }
    // The EndpointSlice and disruption-budget (maxUnavailable: 1) controllers also live in the controller manager.
    if (cm) { eps = pods.filter((p) => isReady(p) && live(p)).length; budget = Math.max(0, eps - (want.value - 1)); }
    // scheduler
    if (sch && t >= next.sched) {
      next.sched = t + 0.35;
      const p = pods.find((q) => q.node === null && live(q));
      if (p) {
        const used = nodes.map((_, i) => pods.filter((q) => q.node === i).length);
        const fit = nodes.map((n, i) => i).filter((i) => nodes[i].ready && !nodes[i].cordon && used[i] < SLOTS).sort((i, j) => used[i] - used[j]);
        if (fit.length) { p.node = fit[0]; p.phase = 'Creating'; p.boot = t + 2.5 + 2 * rand(); say('scheduler', `bind ${p.id} to ${nodes[fit[0]].name}`); p.why = false; }
        else if (!p.why) { p.why = true; say('scheduler', '0/3 nodes are available'); }
      }
    }
    // kubelets: only a live node does anything
    pods.forEach((p) => {
      if (p.node === null || !nodes[p.node].up) return;
      if (p.phase === 'Creating' && t >= p.boot) { p.phase = 'Running'; p.ready = true; say('kubelet', `${p.id} is Ready`); }
      if (p.end === Infinity) p.end = t + 1;
    });
    pods = pods.filter((p) => live(p) || (p.node === null ? false : t < p.end || !nodes[p.node].up));
    // kubectl drain asks for evictions; the budget may refuse, and drain retries every 5 s
    nodes.forEach((n, i) => {
      if (!n.drain || !n.up) return;
      const mine = pods.filter((p) => p.node === i && live(p));
      if (!mine.length) { n.drain = false; blocked = false; if (!pods.some((p) => p.node === i)) say('drain', `${n.name} drained`); return; }
      if (t < next.drain) return;
      if (budget > 0) { budget--; remove(mine[0], 'drain'); blocked = false; } else { if (!blocked) say('drain', 'budget: 1 already down, wait'); blocked = true; next.drain = t + 5; }
    });
    hist.push([t, eps, pods.filter(serving).length, want.value]);
    if (hist.length > 16000) hist.splice(0, 4000);
  }

  const waiting = () => cp() !== 'cm' && nodes.some((n, i) => !n.up && (n.ready || pods.some((p) => p.node === i && live(p))));
  const rate = () => (t - busy > 6 && waiting() ? 40 : 1.5);
  const idle = () => t - busy > 8 && !waiting();
  lab.loop((dt) => { if (idle()) return; for (let i = Math.max(1, Math.round((dt * rate()) / H)); i > 0; i--) step(H); });
  lab.button('Delete a pod', () => { const p = pods.filter((q) => live(q) && q.node !== null && nodes[q.node].up); if (p.length) { poke(); remove(p[Math.floor(rand() * p.length)], 'you'); } });
  lab.button('Drain a node', () => { const n = nodes.find((x) => x.up && !x.cordon); if (n) { poke(); n.cordon = n.drain = true; next.drain = t; say('you', `drain ${n.name}`); } });
  lab.button('Crash a node', () => { const n = [...nodes].reverse().find((x) => x.up); if (n) { poke(); n.up = false; say('you', `cut power to ${n.name}`); } });
  lab.button('Restore nodes', () => { poke(); nodes.forEach((n, i) => { if (!n.up) pods.forEach((p) => { if (p.node === i && live(p)) { p.phase = 'Creating'; p.ready = false; p.boot = t + 2 + 2 * rand(); } }); n.up = true; n.cordon = n.drain = false; }); say('you', 'repair and uncordon nodes'); });
  lab.legend([['c1', 'Ready'], ['c2', 'Pending or starting'], ['c3', 'Terminating'], ['c8', 'On a dead node']]);
  boot();

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear();
    const box = (x, y, w, h, col, fill, dash) => { ctx.beginPath(); ctx.roundRect(x, y, w, h, 6); if (fill) { ctx.fillStyle = fill; ctx.fill(); } ctx.strokeStyle = col; ctx.lineWidth = 1.5; ctx.setLineDash(dash || []); ctx.stroke(); ctx.setLineDash([]); };
    const gap = 10, W = (s.w - 2 * gap - 2) / 3, pw = Math.min((W - 24) / 2, 104), ph = 46;
    const pod = (p, x, y, w, h) => {
      const dead = p.node !== null && !nodes[p.node].up;
      const col = dead ? c.c8 : !live(p) ? c.c3 : p.phase === 'Running' && p.ready ? c.c1 : c.c2;
      box(x, y, w, h, col, lab.mix(c.bg, col, dead ? 0.05 : 0.18), live(p) && !dead ? [] : [4, 3]);
      s.text(p.id, x + w / 2, y + (h > 30 ? 19 : 16), { align: 'center', weight: 650 });
      if (h > 30 && w >= 32) {
        const word = !live(p) ? 'Terminating' : p.phase === 'Creating' ? 'Creating' : p.ready ? 'Ready' : 'Unready';
        const short = { Terminating: 'Term', Creating: 'Start', Ready: 'Ready', Unready: 'Unrdy' }[word];
        s.text(w > 76 ? word : short, x + w / 2, y + 36, { align: 'center', size: 12, color: c.ink2 });
      }
    };
    const free = pods.filter((p) => p.node === null);
    s.text(free.length ? 'Pending, no node' : 'Pending, no node: none', 1, 15, { color: c.ink2 });
    const per = Math.max(1, Math.floor((s.w - (s.w > 500 ? 130 : 0)) / 46));
    free.slice(0, per).forEach((p, i) => pod(p, (s.w > 500 ? 130 : 1) + i * 46, s.w > 500 ? 1 : 22, 40, 24));
    nodes.forEach((n, i) => {
      const x = 1 + i * (W + gap), y = 58;
      box(x, y, W, 190, n.up ? c.line2 : c.c8, c.surface, n.up ? [] : [6, 4]);
      s.text(n.name, x + 10, y + 21, { weight: 650 });
      const st = !n.ready ? 'NotReady' : n.cordon ? 'cordoned' : 'Ready';
      s.text(st, x + 10, y + 39, { size: 12, color: st === 'Ready' ? c.ink2 : c.c8 });
      if (!n.up && W > 170) s.text('no power', x + W - 10, y + 21, { size: 12, align: 'right', color: c.c8 });
      const mine = pods.filter((p) => p.node === i), x0 = x + (W - 2 * pw - 6) / 2;
      for (let k = 0; k < SLOTS; k++) {
        const px = x0 + (k % 2) * (pw + 6), py = y + 52 + Math.floor(k / 2) * (ph + 8);
        if (mine[k]) pod(mine[k], px, py, pw, ph); else box(px, py, pw, ph, c.line, null, [2, 4]);
      }
      s.text(`${mine.length}/${SLOTS} slots`, x + 10, y + 178, { size: 12, color: c.ink2 });
    });

    g.clear();
    const from = Math.max(0, mark - 6), view = hist.filter((h) => h[0] >= from), k = Math.max(1, Math.floor(view.length / 600));
    const pick = (j) => view.filter((_, i) => i % k === 0 || i === view.length - 1).map((h) => [h[0], h[j]]);
    const p = g.plot({ x: [from, Math.max(t, from + 24)], y: [0, 12.5], yticks: [0, 4, 8, 12], xlabel: 'cluster time (s)', ylabel: 'pods' });
    p.line(pick(3), { color: c.ink3, dash: [5, 4] });
    p.line(pick(1), { color: c.c2, width: 2.5 });
    p.line(pick(2), { color: c.c1, width: 2.5 });
    const right = p.box.x + p.box.w;
    [['desired', c.ink2], ['endpoints', c.c2], ['serving', c.c1]].forEach(([w, col], i) => g.text(w, right - [140, 70, 0][i] + (i === 1 ? 10 : 0), 14, { size: 12, align: 'right', color: col, weight: 650 }));

    l.clear();
    const rows = log.slice(-9);
    l.text('Who did what', 4, 14, { color: c.ink2 });
    rows.forEach((r, i) => {
      const y = 36 + i * 20;
      l.text(`${Math.round(r.t)}s`, 34, y, { size: 12, align: 'right', color: c.ink3 });
      l.text(r.who, 42, y, { size: 12, weight: 650, color: r.who === 'you' ? c.accent : c.ink });
      l.text(r.what, 112, y, { size: 12, color: c.ink2 });
    });
    const r = pods.filter(serving).length;
    clock(`${Math.floor(t)} s${lab.playing && rate() > 2 && !idle() ? ' (×40)' : ''}`);
    ep(eps); sv(r);
    state(idle() ? (r === want.value && !free.length ? 'converged' : 'stuck: nothing left to act') : 'reconciling');
  });
}
