// Synchronous distance-vector routing (RIP rules: hop count, infinity = 16) to
// one destination network behind router A, before and after link A-B fails.
// Each round every router recomputes its route from the vectors its neighbours
// sent at the end of the previous round, honouring split horizon if enabled.
const INF = 16, FAIL = 2, ROUNDS = 24;
const NETS = {
  line: { pos: { A: [0.08, 0.5], B: [0.36, 0.5], C: [0.64, 0.5], D: [0.92, 0.5] }, links: ['AB', 'BC', 'CD'] },
  loop: { pos: { A: [0.08, 0.5], B: [0.42, 0.5], C: [0.88, 0.2], D: [0.88, 0.8] }, links: ['AB', 'BC', 'CD', 'BD'] },
};

function converge(net, rule) {
  const names = ['A', 'B', 'C', 'D'];
  const near = (links) => Object.fromEntries(names.map((n) => [n, links.filter((l) => l.includes(n)).map((l) => l.replace(n, ''))]));
  const step = (st, adj) => Object.fromEntries(names.map((n) => {
    if (n === 'A') return [n, { d: 0, via: null }];
    let best = { d: INF, via: null };
    // The current next hop is considered first, so ties keep the old route.
    for (const m of [...adj[n]].sort((u, v) => (v === st[n].via) - (u === st[n].via))) {
      if (rule === 'split' && st[m].via === n) continue;
      const d = Math.min(INF, st[m].d + 1);
      if (d < best.d) best = { d, via: m };
    }
    return [n, best];
  }));
  let st = Object.fromEntries(names.map((n) => [n, { d: n === 'A' ? 0 : INF, via: null }]));
  for (let i = 0; i < 6; i++) st = step(st, near(net.links));
  const out = [st], cut = near(net.links.slice(1));
  for (let r = 1; r <= ROUNDS; r++) { st = step(st, r >= FAIL ? cut : near(net.links)); out.push(st); }
  return out;
}

export default function (lab) {
  const [l, r] = lab.row(2);
  const g = lab.canvas({ parent: l, aspect: 0.8, minHeight: 260, maxHeight: 340, label: 'Four routers with their current distance and next hop toward the network behind A' });
  const s = lab.canvas({ parent: r, aspect: 0.8, minHeight: 260, maxHeight: 340, label: 'Advertised distance to the network behind A against exchange round, for routers B, C and D' });
  const topo = lab.select({ label: 'Topology', options: [['line', 'Line: A, B, C, D'], ['loop', 'B, C and D in a triangle']], value: 'line', onChange: run });
  const rule = lab.select({ label: 'Advertise', options: [['none', 'Everything to everyone'], ['split', 'Split horizon']], value: 'none', onChange: run });
  const at = lab.slider({ label: 'Exchange round', min: 0, max: ROUNDS, step: 1, value: 7, format: String, onInput: (v) => { clock = v; lab.play(false); } });
  const o1 = lab.readout('State'), o2 = lab.readout('All know A is gone');
  lab.legend([['c1', 'Router B'], ['c2', 'Router C'], ['c3', 'Router D']]);
  let hist, clock = 7;
  function run() { hist = converge(NETS[topo.value], rule.value); }
  run();
  lab.draw(() => {
    const c = lab.colors, col = { A: c.ink2, B: c.c1, C: c.c2, D: c.c3 }, n = at.value, st = hist[n], net = NETS[topo.value];
    const ctx = g.clear(), R = 20, P = (k) => [R + 6 + net.pos[k][0] * (g.w - 2 * R - 12), 46 + net.pos[k][1] * (g.h - 100)];
    net.links.forEach((e, i) => {
      const [a, b] = [P(e[0]), P(e[1])], dead = i === 0 && n >= FAIL;
      ctx.strokeStyle = dead ? c.ink3 : c.line2; ctx.lineWidth = 2; ctx.setLineDash(dead ? [4, 6] : []);
      ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke(); ctx.setLineDash([]);
      if (dead) { const [x, y] = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]; ctx.strokeStyle = c.c2; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(x - 7, y - 7); ctx.lineTo(x + 7, y + 7); ctx.moveTo(x + 7, y - 7); ctx.lineTo(x - 7, y + 7); ctx.stroke(); }
    });
    for (const k of 'BCD') {
      if (!st[k].via) continue;
      const [a, b] = [P(k), P(st[k].via)], d = Math.hypot(b[0] - a[0], b[1] - a[1]), ux = (b[0] - a[0]) / d, uy = (b[1] - a[1]) / d, o = 7;
      g.arrow(a[0] + ux * (R + 3) - uy * o, a[1] + uy * (R + 3) + ux * o, a[0] + ux * Math.min(d - R - 4, R + 40) - uy * o, a[1] + uy * Math.min(d - R - 4, R + 40) + ux * o, col[k], 2.5);
    }
    for (const k of 'ABCD') {
      const [x, y] = P(k), top = net.pos[k][1] < 0.4;
      g.dot(x, y, R, col[k]);
      g.text(k, x, y + 1, { color: c.bg, align: 'center', base: 'middle', size: 16, weight: 650 });
      g.text(k === 'A' ? '0' : st[k].d >= INF ? '∞' : `${st[k].d} hop${st[k].d > 1 ? 's' : ''}`, x, top ? y - R - 9 : y + R + 19, { align: 'center', weight: 650 });
    }
    g.text('Arrows: next hop toward A', 6, 14, { color: c.ink2 });
    s.clear();
    const p = s.plot({ x: [0, ROUNDS], y: [0, 17], xlabel: 'exchange round', ylabel: 'distance to A (hops)', yticks: [0, 4, 8, 12, 16] });
    p.vline(FAIL, { label: 'A–B fails' });
    ['B', 'C', 'D'].forEach((k, i) => {
      const off = (i - 1) * 0.14, pts = hist.map((h, j) => [j, h[k].d + off]);
      p.line(pts, { color: col[k], width: 1.4, dash: [2, 5] });
      p.line(pts.slice(0, n + 1), { color: col[k], width: 2.4 });
      p.points([pts[n]], { color: col[k] });
    });
    const done = hist.findIndex((h, i) => i >= FAIL && 'BCD'.split('').every((k) => h[k].d >= INF));
    const looping = 'BCD'.split('').some((k) => { let x = k; for (let i = 0; i < 5; i++) { x = st[x].via; if (!x || x === 'A') return false; } return true; });
    o1(n < FAIL ? 'converged' : n >= done ? 'unreachable everywhere' : looping ? 'forwarding loop' : 'stale routes');
    o2(`round ${done} (${done - FAIL + 1} rounds)`);
  });
  lab.loop((dt) => { clock += dt * 2.5; if (clock > ROUNDS) clock = 0; at.value = Math.floor(clock); }, { autoplay: false });
}
