// Consistent hashing (Karger et al., 1997) with virtual nodes against hash(key) mod n.
// Every server hashes to V points on a ring; a key belongs to the first point clockwise.
// Keys are 20,000 strings hashed with FNV-1a and the MurmurHash3 finaliser.
const KEYS = 20000;

export function hash(str) {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) h = Math.imul(h ^ str.charCodeAt(i), 0x01000193);
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b); h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  return (h ^ (h >>> 16)) >>> 0;
}
export const buildRing = (ids, v) => ids.flatMap((id) => Array.from({ length: v }, (_, i) => [hash(`server-${id}#${i}`), id])).sort((a, b) => a[0] - b[0]);
export function owner(ring, h) {
  let lo = 0, hi = ring.length;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (ring[mid][0] < h) lo = mid + 1; else hi = mid; }
  return ring[lo % ring.length][1];
}

export default function (lab) {
  const keys = Array.from({ length: KEYS }, (_, i) => hash(`user:${i}`));
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 1, maxHeight: 400, label: 'Hash ring divided into arcs, one colour per server' });
  const b = lab.canvas({ parent: right, aspect: 1, maxHeight: 400, label: 'Share of keys held by each server, and share of keys moved by the last change' });
  let ids = [1, 2, 3, 4, 5], before = [1, 2, 3, 4];
  const v = lab.slider({ label: 'Virtual nodes per server', min: 0, max: 8, step: 1, value: 3, format: (x) => String(2 ** x) });
  const max = lab.readout('Largest share / fair share');
  const moved = lab.readout('Keys moved, ring');
  const mod = lab.readout('Keys moved, mod n');
  const best = lab.readout('Fewest possible');
  const col = (id) => lab.colors[`c${((id - 1) % 8) + 1}`];

  function remove(id) { if (ids.length > 2) { before = ids; ids = ids.filter((x) => x !== id); } }
  const A = (h) => (h / 2 ** 32) * 2 * Math.PI - Math.PI / 2;
  s.pointer({ onDown(x, y) {
    const dx = x - s.w / 2, dy = y - s.h / 2, d = Math.hypot(dx, dy);
    if (d < s.h * 0.2 || d > s.h * 0.5) return false;
    const turn = ((Math.atan2(dy, dx) + Math.PI / 2) / (2 * Math.PI) + 1) % 1;
    remove(owner(buildRing(ids, 2 ** v.value), turn * 2 ** 32));
    return true;
  } });

  lab.draw(() => {
    const c = lab.colors, n = ids.length;
    const ring = buildRing(ids, 2 ** v.value), old = buildRing(before, 2 ** v.value);
    const count = new Map(ids.map((id) => [id, 0]));
    let ringMoves = 0, modMoves = 0;
    for (const h of keys) {
      const o = owner(ring, h);
      count.set(o, count.get(o) + 1);
      if (o !== owner(old, h)) ringMoves++;
      if (ids[h % n] !== before[h % before.length]) modMoves++;
    }
    const pc = (x) => `${(100 * x).toFixed(1)}%`;

    const ctx = s.clear(), cx = s.w / 2, cy = s.h / 2, r = Math.min(s.w, s.h) / 2 - 30;
    ctx.lineCap = 'butt';
    const arc = (h0, h1, rad, width, color) => { ctx.strokeStyle = color; ctx.lineWidth = width; ctx.beginPath(); ctx.arc(cx, cy, rad, A(h0), A(h1 < h0 ? h1 + 2 ** 32 : h1)); ctx.stroke(); };
    ring.forEach(([h, id], i) => arc(ring[(i || ring.length) - 1][0], h, r, 22, col(id)));
    // Outer band: the arcs whose owner changed.
    const cuts = [...ring, ...old].map((p) => p[0]).sort((a, z) => a - z);
    cuts.forEach((h, i) => { if (owner(ring, h) !== owner(old, h)) arc(cuts[(i || cuts.length) - 1], h, r + 18, 6, c.ink); });
    if (ring.length <= 48) ring.forEach(([h, id]) => s.dot(cx + r * Math.cos(A(h)), cy + r * Math.sin(A(h)), 6, col(id)));
    keys.slice(0, 90).forEach((h) => s.dot(cx + (r - 22) * Math.cos(A(h)), cy + (r - 22) * Math.sin(A(h)), 2.6, col(owner(ring, h)), false));
    const added = ids.find((x) => !before.includes(x)), gone = before.find((x) => !ids.includes(x));
    s.text(`${n} servers`, cx, cy - 12, { align: 'center', size: 17, weight: 650 });
    s.text(`${ring.length} points on the ring`, cx, cy + 9, { align: 'center', color: c.ink2 });
    s.text(added ? `last change: added S${added}` : `last change: removed S${gone}`, cx, cy + 29, { align: 'center', color: c.ink2 });

    const g = b.clear(), W = b.w, x0 = 34, wide = W - x0 - 58, top = Math.max(...count.values()) / KEYS, scale = wide / Math.max(top, 1.6 / n);
    b.text('Share of keys per server', 0, 14, { weight: 650 });
    const h0 = Math.min(26, (b.h - 150) / n);
    ids.forEach((id, i) => {
      const y = 28 + i * h0, share = count.get(id) / KEYS;
      b.text(`S${id}`, 0, y + h0 / 2, { base: 'middle' });
      g.fillStyle = col(id); g.fillRect(x0, y + 2, Math.max(share * scale, 1), h0 - 5);
      const end = x0 + share * scale, line = x0 + scale / n;     // keep the figure clear of the fair-share line
      b.text(pc(share), (end < line && end + 44 > line ? line : end) + 6, y + h0 / 2, { base: 'middle', size: 12, color: c.ink2 });
    });
    const yEnd = 28 + n * h0, fair = x0 + scale / n;
    g.strokeStyle = c.ink; g.lineWidth = 1.5; g.setLineDash([4, 4]); g.beginPath(); g.moveTo(fair, 26); g.lineTo(fair, yEnd + 4); g.stroke(); g.setLineDash([]);
    b.text(`fair share ${pc(1 / n)}`, fair, yEnd + 18, { size: 12, color: c.ink2, align: 'center' });
    const y2 = b.h - 74;
    b.text('Keys that changed server', 0, y2, { weight: 650 });
    [['ring', ringMoves, c.accent], ['mod n', modMoves, c.ink3]].forEach(([name, m, color], i) => {
      const y = y2 + 10 + i * 28, w = (m / KEYS) * (W - 48 - 58);
      b.text(name, 0, y + 11, { base: 'middle' });
      g.fillStyle = color; g.fillRect(48, y, Math.max(w, 1), 21);
      b.text(pc(m / KEYS), 48 + w + 6, y + 11, { base: 'middle', size: 12, color: c.ink2 });
    });
    max(`${(top * n).toFixed(2)}×`);
    moved(pc(ringMoves / KEYS)); mod(pc(modMoves / KEYS)); best(pc(1 / Math.max(n, before.length)));
  });
  lab.button('Add a server', () => { if (ids.length < 8) { before = ids; let id = 1; while (ids.includes(id)) id++; ids = [...ids, id].sort((x, y) => x - y); } }, { primary: true });
  lab.button('Remove a server', () => remove(ids[Math.floor(ids.length / 2)]));
}
