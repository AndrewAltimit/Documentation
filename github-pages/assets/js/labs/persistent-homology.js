// Vietoris-Rips persistence of a small planar point set, dimensions 0 and 1, over F2.
// The filtration has every vertex, edge and triangle; a simplex enters at its longest edge (its diameter),
// and the barcode comes from the standard column reduction of the filtered boundary matrix.
export function ripsBars(pts) {
  const n = pts.length, d = (i, j) => Math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]);
  const S = [];
  for (let i = 0; i < n; i++) S.push({ v: [i], t: 0 });
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
    S.push({ v: [i, j], t: d(i, j) });
    for (let k = j + 1; k < n; k++) S.push({ v: [i, j, k], t: Math.max(d(i, j), d(i, k), d(j, k)) });
  }
  S.sort((a, b) => a.t - b.t || a.v.length - b.v.length || a.v[0] - b.v[0] || (a.v[1] ?? 0) - (b.v[1] ?? 0) || (a.v[2] ?? 0) - (b.v[2] ?? 0));
  const index = new Map(S.map((s, i) => [s.v.join(), i]));
  const owner = new Map(), cols = [], bars = [], dead = new Set(), positive = [];
  S.forEach((s, j) => {
    // A column is the set of row indices of the faces; adding two columns mod 2 is a symmetric difference.
    let col = new Set(s.v.length > 1 ? s.v.map((_, m) => index.get(s.v.filter((__, q) => q !== m).join())) : []);
    let low = Math.max(-1, ...col);
    while (low >= 0 && owner.has(low)) {
      for (const r of cols[owner.get(low)]) if (!col.delete(r)) col.add(r);
      low = Math.max(-1, ...col);
    }
    cols[j] = col;
    if (low < 0) { if (s.v.length < 3) positive.push(j); return; }
    owner.set(low, j); dead.add(low);
    // The reduced column is a cycle that represents the class on [birth, death).
    bars.push({ dim: S[low].v.length - 1, birth: S[low].t, death: s.t, cycle: s.v.length === 3 ? [...col].map((i) => S[i].v) : [] });
  });
  for (const j of positive) if (!dead.has(j)) bars.push({ dim: S[j].v.length - 1, birth: S[j].t, death: Infinity, cycle: [] });
  return { simplices: S, bars: bars.filter((b) => b.death > b.birth + 1e-12).sort((a, b) => a.dim - b.dim || a.birth - b.birth || a.death - b.death) };
}

export default function (lab) {
  const [lv, rv] = lab.row(2);
  const A = lab.canvas({ parent: lv, aspect: 0.95, minHeight: 310, maxHeight: 430, drag: true, label: 'Points with growing disks, and the Vietoris-Rips complex they span' });
  const B = lab.canvas({ parent: rv, aspect: 0.95, minHeight: 310, maxHeight: 430, drag: true, label: 'Barcode: one bar per component and per loop' });
  const ring = (n, cx, cy, r, jit, rand, a0 = 0) => Array.from({ length: n }, (_, i) => { const a = a0 + (2 * Math.PI * i) / n, q = r * (1 + jit * (rand() - 0.5)); return [cx + q * Math.cos(a), cy + q * Math.sin(a)]; });
  const SETS = {
    circle: () => ring(13, 0, 0, 1, 0.3, lab.rng(4)),
    eight: () => { const r = lab.rng(11); return [...ring(8, -0.62, 0, 0.56, 0.12, r, 0.39), ...ring(8, 0.62, 0, 0.56, 0.12, r)]; },
    clusters: () => { const r = lab.rng(7); return [[-0.7, -0.55], [0.75, -0.35], [0, 0.75]].flatMap(([x, y]) => Array.from({ length: 5 }, () => [x + 0.5 * (r() - 0.5), y + 0.5 * (r() - 0.5)])); },
    square: () => [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]],
    random: () => { const r = lab.rng(18); return Array.from({ length: 14 }, () => [2.1 * (r() - 0.5), 2.1 * (r() - 0.5)]); },
  };
  const MAX = 2;
  let pts, res, grab = -1, box, start = SETS.circle();
  const set = lab.select({ label: 'Points', options: [['circle', 'Noisy circle'], ['eight', 'Figure eight'], ['clusters', 'Three clusters'], ['random', 'Random'], ['square', 'Unit square']], value: 'circle', onChange: (v) => { start = SETS[v](); load(start); } });
  const eps = lab.slider({ label: 'Scale ε (disk diameter)', min: 0, max: MAX, step: 0.005, value: 0.72, format: (v) => v.toFixed(2) });
  const r0 = lab.readout('Components b₀');
  const r1 = lab.readout('Loops b₁');
  const r2 = lab.readout('Edges');
  const r3 = lab.readout('Triangles');
  lab.legend([['c1', 'H₀: components'], ['c2', 'H₁: loops, and one cycle for each live loop']]);
  function load(p) { pts = p.map((q) => [...q]); res = ripsBars(pts); }
  load(start);

  const map = () => { const s = Math.min(A.w, A.h) / 3.05; return { X: (x) => A.w / 2 + x * s, Y: (y) => A.h / 2 - y * s, iX: (p) => (p - A.w / 2) / s, iY: (p) => (A.h / 2 - p) / s, s }; };
  A.pointer({
    onDown: (x, y) => { const m = map(); grab = -1; let d = 26; pts.forEach((q, i) => { const e = Math.hypot(m.X(q[0]) - x, m.Y(q[1]) - y); if (e < d) { d = e; grab = i; } }); if (grab < 0) return false; },
    onMove: (x, y) => { const m = map(); pts[grab] = [lab.clamp(m.iX(x), -1.25, 1.25), lab.clamp(m.iY(y), -1.25, 1.25)]; res = ripsBars(pts); },
  });
  const scrub = (x) => { eps.value = lab.clamp(((x - box.x) / box.w) * MAX, 0, MAX); };
  B.pointer({ onDown: scrub, onMove: scrub });

  lab.draw(() => {
    const c = lab.colors, e = eps.value, ctx = A.clear(), m = map();
    const live = res.bars.filter((b) => b.birth <= e && e < b.death);
    ctx.fillStyle = c.c1; ctx.globalAlpha = 0.1;
    for (const q of pts) { ctx.beginPath(); ctx.arc(m.X(q[0]), m.Y(q[1]), (e / 2) * m.s, 0, 7); ctx.fill(); }
    let ne = 0, nt = 0;
    const path = (v) => { ctx.beginPath(); v.forEach((i, j) => ctx[j ? 'lineTo' : 'moveTo'](m.X(pts[i][0]), m.Y(pts[i][1]))); };
    ctx.fillStyle = c.c3; ctx.globalAlpha = 0.16;
    for (const s of res.simplices) if (s.t <= e && s.v.length === 3) { nt++; path(s.v); ctx.closePath(); ctx.fill(); }
    ctx.globalAlpha = 1; ctx.strokeStyle = c.ink3; ctx.lineWidth = 1.3;
    for (const s of res.simplices) if (s.t <= e && s.v.length === 2) { ne++; path(s.v); ctx.stroke(); }
    ctx.strokeStyle = c.c2; ctx.lineWidth = 3.5;
    for (const b of live) for (const v of b.cycle) { path(v); ctx.stroke(); }
    pts.forEach((q, i) => A.dot(m.X(q[0]), m.Y(q[1]), i === grab ? 7 : 5.5, c.c1));

    const g = B.clear(), h0 = res.bars.filter((b) => b.dim === 0), h1 = res.bars.filter((b) => b.dim === 1);
    const p = B.plot({ x: [0, MAX], y: [0, 1], xlabel: 'scale ε', yticks: [], xticks: 5 });
    box = p.box;
    const rows = h0.length + Math.max(h1.length, 1) + 2.2, dy = box.h / rows;
    const bars = (list, y0, color, label) => {
      B.text(label, 8, y0 + dy * 0.7 + (list.length * dy) / 2, { weight: 650, size: 15, base: 'middle', color: c.ink });
      list.forEach((b, i) => {
        const y = y0 + dy * (i + 1), on = b.birth <= e && e < b.death;
        g.globalAlpha = on ? 1 : 0.38; g.strokeStyle = color; g.lineWidth = Math.min(7, dy * 0.55); g.lineCap = 'butt';
        g.beginPath(); g.moveTo(p.X(b.birth), y); g.lineTo(p.X(Math.min(b.death, MAX)), y); g.stroke();
        g.globalAlpha = 1;
        if (b.death > MAX) B.arrow(p.X(MAX) - 14, y, p.X(MAX) + 9, y, color, 2, 9);
      });
    };
    bars(h0, box.y, c.c1, 'H₀');
    bars(h1, box.y + dy * (h0.length + 1), c.c2, 'H₁');
    if (!h1.length) B.text('no loops at any scale', p.X(0.1), box.y + dy * (h0.length + 2), { color: c.ink2, base: 'middle' });
    g.strokeStyle = c.accent; g.lineWidth = 2; g.beginPath(); g.moveTo(p.X(e), box.y); g.lineTo(p.X(e), box.y + box.h); g.stroke();
    B.dot(p.X(e), box.y, 5, c.accent);
    r0(live.filter((b) => b.dim === 0).length); r1(live.filter((b) => b.dim === 1).length); r2(ne); r3(nt);
  });
  lab.loop((dt) => { let x = eps.value + dt * 0.16; if (x > MAX) { x = MAX; lab.play(false); } eps.value = x; }, { autoplay: false });
  lab.button('From zero', () => { eps.value = 0; lab.play(true); });
  lab.button('Reset points', () => load(start));
}
