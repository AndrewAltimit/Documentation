// Pods arrive one at a time and are placed the way kube-scheduler does it, in outline:
//   Filter (NodeResourcesFit): requests already on the node + this pod's requests <= allocatable, CPU and memory.
//   Score: LeastAllocated or MostAllocated averaged over CPU and memory, plus BalancedAllocation (change in the
//          spread between the two fractions). Pods without requests count as 100m / 200 MB for scoring only.
// Then each node's *actual* memory use is compared with allocatable, and the kubelet evicts in its documented order:
// pods using more than they requested first, larger excess first (all pods here have equal priority).
const CPU = 4, MEM = 16, N = 4;
const queue = (web, req, use) => {
  const q = [];
  const db = { kind: 'db', cpu: 1, mem: 4, use: 3.5 }, job = { kind: 'job', cpu: 0, mem: 0, use: 0.75 };
  for (let i = 0; i < Math.max(web, 4); i++) {
    if (i < 3) q.push({ ...db });
    if (i < 4) q.push({ ...job });
    if (i < web) q.push({ kind: 'web', cpu: 0.5, mem: req, use });
  }
  return q;
};
function place(q, pack) {
  const nodes = Array.from({ length: N }, () => ({ cpu: 0, mem: 0, scpu: 0, smem: 0, pods: [], out: [] }));
  const pending = [], why = { cpu: 0, mem: 0 };
  for (const p of q) {
    let best = null, top = -1, noCpu = 0;
    const sc = p.cpu || 0.1, sm = p.mem || 0.19;
    for (const n of nodes) {
      if (n.cpu + p.cpu > CPU + 1e-9) { noCpu++; continue; }
      if (n.mem + p.mem > MEM + 1e-9) continue;
      const f = [Math.min(1, (n.scpu + sc) / CPU), Math.min(1, (n.smem + sm) / MEM)], g = [n.scpu / CPU, n.smem / MEM];
      const fit = 100 * (pack ? (f[0] + f[1]) / 2 : 1 - (f[0] + f[1]) / 2);
      const bal = p.cpu || p.mem ? 75 + 25 * (Math.abs(g[0] - g[1]) - Math.abs(f[0] - f[1])) : 0;
      if (fit + bal > top + 1e-9) { top = fit + bal; best = n; }
    }
    if (!best) { pending.push(p); if (noCpu === N) why.cpu++; else why.mem++; continue; }
    best.cpu += p.cpu; best.mem += p.mem; best.scpu += sc; best.smem += sm; best.pods.push(p);
  }
  for (const n of nodes) {
    let used = n.pods.reduce((a, p) => a + p.use, 0);
    n.peak = used;
    const rank = [...n.pods].sort((a, b) => (b.use > b.mem) - (a.use > a.mem) || (b.use - b.mem) - (a.use - a.mem));
    while (used > MEM + 1e-9) { const p = rank.shift(); p.evicted = true; used -= p.use; n.out.push(p); }
  }
  return { nodes, pending, why };
}

export default function (lab) {
  const s = lab.canvas({ aspect: 0.46, minHeight: 330, maxHeight: 400, label: 'CPU requests, memory requests and memory use on four nodes' });
  const web = lab.slider({ label: 'Web replicas', min: 0, max: 36, step: 1, value: 20 });
  const req = lab.slider({ label: 'Web memory request', min: 0.25, max: 3, step: 0.25, value: 1, format: (v) => `${v} GiB` });
  const use = lab.slider({ label: 'Web memory in use', min: 0.25, max: 3, step: 0.25, value: 2.25, format: (v) => `${v} GiB` });
  const mode = lab.select({ label: 'Node scoring', options: [['spread', 'LeastAllocated (default)'], ['pack', 'MostAllocated (bin packing)']] });
  lab.legend([['c1', 'web: 500m CPU, Burstable'], ['c2', 'db: 1 CPU, 4 GiB, Guaranteed'], ['c3', 'job: no requests, BestEffort']]);
  const out = ['Pending', 'CPU requested', 'Memory requested', 'Evicted', 'Empty nodes'].map((n) => lab.readout(n));

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), col = { web: c.c1, db: c.c2, job: c.c3 };
    const r = place(queue(web.value, req.value, use.value), mode.value === 'pack');
    const max = Math.max(1.25, ...r.nodes.map((n) => n.peak / MEM));
    const gap = 10, W = (s.w - 3 * gap) / N, T = 30, B = s.h - 46, Y = (f) => B - (f / max) * (B - T);
    r.nodes.forEach((n, i) => {
      const x = i * (W + gap), bw = Math.min((W - 20) / 3, 44), x0 = x + (W - 3 * bw - 12) / 2;
      ctx.fillStyle = c.surface; ctx.beginPath(); ctx.roundRect(x, 0, W, s.h, 6); ctx.fill();
      s.text(`node-${i + 1}`, x + W / 2, 17, { align: 'center', weight: 650 });
      const bar = (k, f, cap, name) => {
        const bx = x0 + k * (bw + 6);
        ctx.strokeStyle = c.line2; ctx.lineWidth = 1; ctx.strokeRect(bx, Y(1), bw, B - Y(1));
        let at = 0;
        [...n.pods].sort((a, b) => (a.evicted || 0) - (b.evicted || 0) || a.kind.localeCompare(b.kind)).forEach((p) => {
          const v = f(p) / cap; if (!v) return;
          const y1 = Y(at + v), h = Y(at) - y1; at += v;
          const gone = k === 2 && p.evicted;
          ctx.globalAlpha = gone ? 0.25 : k === 2 ? 0.55 : 0.85; ctx.fillStyle = col[p.kind]; ctx.fillRect(bx + 1, y1 + 0.5, bw - 2, Math.max(h - 1, 1)); ctx.globalAlpha = 1;
          if (gone) { ctx.strokeStyle = c.c8; ctx.lineWidth = 1.4; ctx.beginPath(); ctx.moveTo(bx + 3, y1 + h - 2); ctx.lineTo(bx + bw - 3, y1 + 2); ctx.stroke(); }
        });
        name.forEach((w, j) => s.text(w, bx + bw / 2, B + 16 + j * 15, { align: 'center', size: 12, color: c.ink2 }));
      };
      const tiny = s.w < 520;
      bar(0, (p) => p.cpu, CPU, [tiny ? 'C' : 'CPU', tiny ? '' : 'req']);
      bar(1, (p) => p.mem, MEM, [tiny ? 'M' : 'mem', tiny ? '' : 'req']);
      bar(2, (p) => p.use, MEM, [tiny ? 'U' : 'mem', tiny ? '' : 'used']);
    });
    if (s.w < 520) s.text('C, M: CPU and memory requested. U: memory used.', s.w / 2, B + 38, { size: 12, color: c.ink2, align: 'center' });
    ctx.strokeStyle = c.ink; ctx.lineWidth = 1.5; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(0, Y(1)); ctx.lineTo(s.w, Y(1)); ctx.stroke(); ctx.setLineDash([]);
    s.text(s.w < 500 ? 'allocatable' : 'allocatable: 4 CPU, 16 GiB', 6, Y(1) - 6, { size: 12, color: c.ink2 });
    const pct = (k, cap) => `${Math.round((100 * r.nodes.reduce((a, n) => a + n[k], 0)) / (N * cap))}%`;
    const gone = r.nodes.flatMap((n) => n.out), kinds = ['web', 'db', 'job'].map((k) => [gone.filter((p) => p.kind === k).length, k]).filter((x) => x[0]);
    out[0](r.pending.length ? `${r.pending.length} (Insufficient ${r.why.cpu ? 'cpu' : 'memory'})` : '0');
    out[1](pct('cpu', CPU)); out[2](pct('mem', MEM));
    out[3](kinds.length ? kinds.map((x) => x.join(' ')).join(', ') : '0');
    out[4](r.nodes.filter((n) => !n.pods.length).length);
  });
}
