// A B+ tree with a small, adjustable page capacity: real insertion with leaf and inner
// splits, root-to-leaf search, and a range scan along the leaf chain. Every page touched is
// counted. Leaves hold the keys; inner pages hold separators (first key of the right child).
export class BPlusTree {
  constructor(cap, tight = false) { this.cap = cap; this.tight = tight; this.splits = 0; this.root = { leaf: true, keys: [], next: null }; }
  /** Pages from root to the leaf that owns k. A separator equal to k sends the search right. */
  path(k) {
    const p = [this.root];
    for (let n = this.root; !n.leaf; p.push(n)) n = n.kids[n.keys.filter((s) => s <= k).length];
    return p;
  }
  insert(k) {
    const p = this.path(k), leaf = p.at(-1), touched = new Set(p);
    if (leaf.keys.includes(k)) return { p, touched, fresh: new Set() };
    const fresh = new Set();
    leaf.keys.splice(leaf.keys.filter((x) => x < k).length, 0, k);
    for (let d = p.length - 1; d >= 0 && p[d].keys.length > this.cap; d--) {
      const n = p[d], right = { leaf: n.leaf, keys: [], next: null };
      // PostgreSQL's fast path: the rightmost leaf split leaves the old page (almost) full.
      const last = n.leaf && !n.next && n.keys.at(-1) === k && this.tight;
      const at = last ? this.cap : Math.ceil((this.cap + 1) / 2);
      let up;
      if (n.leaf) { right.keys = n.keys.splice(at); right.next = n.next; n.next = right; up = right.keys[0]; } else {
        const m = Math.floor(n.keys.length / 2);
        right.keys = n.keys.splice(m + 1); up = n.keys.pop(); right.kids = n.kids.splice(m + 1);
      }
      this.splits++; fresh.add(right); touched.add(right);
      if (d === 0) { this.root = { leaf: false, keys: [up], kids: [n, right] }; fresh.add(this.root); touched.add(this.root); } else {
        const q = p[d - 1], i = q.kids.indexOf(n);
        q.keys.splice(i, 0, up); q.kids.splice(i + 1, 0, right);
      }
    }
    return { p, touched, fresh };
  }
  range(a, b) {
    const p = this.path(a);
    for (let n = p.at(-1); n.keys.every((k) => k <= b) && n.next; p.push(n)) n = n.next;
    return p;
  }
  levels() { const out = [[this.root]]; while (!out.at(-1)[0].leaf) out.push(out.at(-1).flatMap((n) => n.kids)); return out; }
}

const MAX = 48, NARROW = 26;                                // fewer keys on phones, so page labels stay legible
export default function (lab) {
  const s = lab.canvas({ height: 360, label: 'A B+ tree drawn as pages: root at the top, linked leaf pages at the bottom' });
  let tree, keys, seen, msg;
  const cap = lab.slider({ label: 'Keys per page', min: 3, max: 8, step: 1, value: 4, onInput: () => rebuild(keys.length) });
  const order = lab.select({ label: 'Key order', options: [['random', 'Random (UUIDv4)'], ['up', 'Ascending (identity, UUIDv7)'], ['tight', 'Ascending, rightmost-split fast path']], onChange: () => rebuild(keys.length) });
  lab.button('Insert', () => add(1), { primary: true });
  lab.button('Insert 10', () => add(10));
  lab.button('Search', () => search(keys[Math.floor(Math.random() * keys.length)]));
  lab.button('Range scan', () => { const a = [...keys].sort((x, y) => x - y), i = Math.floor(a.length * 0.3); scan(a[i], a[Math.min(a.length - 1, i + 9)]); });
  lab.button('Reset', () => rebuild(12));
  const rPages = lab.readout('Pages touched'), rFull = lab.readout('Full scan'), rH = lab.readout('Height'), rFill = lab.readout('Leaf fill'), rSplit = lab.readout('Splits');
  // The same shuffled key sequence every time, so layouts can be compared.
  const rnd = lab.rng(11), seq = Array.from({ length: MAX }, (_, i) => i + 1);
  const shuffled = seq.map((k) => [rnd(), k]).sort((a, b) => a[0] - b[0]).map((x) => x[1]);
  const nextKey = () => (order.value === 'random' ? shuffled : seq)[keys.length];

  function add(n) {
    let r = null, k, before = tree.splits;
    const most = s.w < 520 ? NARROW : MAX;
    for (let i = 0; i < n && keys.length < most; i++) { k = nextKey(); keys.push(k); r = tree.insert(k); }
    if (!r) { msg = `Stopping at ${most} keys. Reset to start again.`; return; }
    const sp = tree.splits - before;
    seen = { pages: r.p.length + r.fresh.size, on: r.touched, fresh: r.fresh, hit: new Set([k]) };
    msg = `Insert ${k}: ${n > 1 ? `last of ${n}, which split ${sp} page${sp === 1 ? '' : 's'}` : sp ? `the leaf was full, so ${sp} page${sp === 1 ? '' : 's'} split` : 'room in the leaf, no split'}.`;
  }
  function search(k) {
    const p = tree.path(k);
    seen = { pages: p.length, on: new Set(p), fresh: new Set(), hit: new Set(p.at(-1).keys.includes(k) ? [k] : []) };
    msg = `Search ${k}: one page per level.`;
  }
  function scan(a, b) {
    const p = tree.range(a, b);
    seen = { pages: p.length, on: new Set(p), fresh: new Set(), hit: new Set(keys.filter((k) => k >= a && k <= b)), chain: true };
    msg = `Range ${a} to ${b}: one descent, then along the leaf chain.`;
  }
  function rebuild(n) {
    tree = new BPlusTree(cap.value, order.value === 'tight'); keys = [];
    for (let i = 0; i < n; i++) { const k = nextKey(); keys.push(k); tree.insert(k); }
    search(keys[Math.floor(n / 2)]);
  }
  let boxes = [];
  s.pointer({ onDown(x, y) { const b = boxes.find((q) => x >= q[0] && x <= q[0] + q[2] && y >= q[1] && y <= q[1] + 15); if (!b) return false; search(b[3]); return true; } });
  rebuild(s.w < 520 ? 14 : 24);

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), L = tree.levels(), leaves = L.at(-1), n = leaves.length;
    const slot = Math.min(s.w / n, 74), pw = Math.min(slot * 0.72, 40), x0 = (s.w - slot * n) / 2, rowH = 16;
    const leafY = 204, gapY = L.length > 1 ? Math.min(72, 160 / (L.length - 1)) : 0;
    const pos = new Map();
    leaves.forEach((p, i) => pos.set(p, [x0 + (i + 0.5) * slot, leafY]));
    for (let d = L.length - 2; d >= 0; d--) L[d].forEach((p) => pos.set(p, [(pos.get(p.kids[0])[0] + pos.get(p.kids.at(-1))[0]) / 2, leafY - (L.length - 1 - d) * gapY]));
    const kw = s.w < 520 ? 17 : 21, width = (p) => (p.leaf ? pw : p.keys.length * kw + 6);
    const page = (p, x, y, w, h) => {
      const on = seen.on.has(p), fresh = seen.fresh.has(p);
      ctx.fillStyle = on ? lab.mix(c.bg, fresh ? c.c2 : c.c1, 0.2) : c.surface; ctx.strokeStyle = on ? (fresh ? c.c2 : c.c1) : c.line2; ctx.lineWidth = on ? 2 : 1.2;
      ctx.beginPath(); ctx.rect(x - w / 2, y, w, h); ctx.fill(); ctx.stroke();
    };
    L.slice(0, -1).flat().forEach((p) => {
      const [x, y] = pos.get(p), w = width(p);
      p.kids.forEach((q, i) => {
        const [qx, qy] = pos.get(q), hot = seen.on.has(p) && seen.on.has(q) && !(seen.chain && q.leaf && q !== [...seen.on].find((z) => z.leaf));
        ctx.strokeStyle = hot ? c.c1 : c.line2; ctx.lineWidth = hot ? 2.4 : 1.2;
        ctx.beginPath(); ctx.moveTo(x - w / 2 + 3 + i * kw, y + 22); ctx.lineTo(qx, qy); ctx.stroke();
      });
      page(p, x, y, w, 22);
      p.keys.forEach((k, i) => s.text(String(k), x - w / 2 + 3 + (i + 0.5) * kw, y + 12, { align: 'center', base: 'middle', size: 12, weight: 600 }));
    });
    boxes = [];
    const ph = tree.cap * rowH + 6;
    leaves.forEach((p, i) => {
      const [x, y] = pos.get(p);
      page(p, x, y, pw, ph);
      p.keys.forEach((k, j) => {
        const hit = seen.hit.has(k), ky = y + 3 + j * rowH;
        if (hit) { ctx.fillStyle = c.accent; ctx.fillRect(x - pw / 2 + 1.5, ky, pw - 3, rowH - 1); }
        s.text(String(k), x, ky + rowH / 2 + 0.5, { align: 'center', base: 'middle', size: 12, color: hit ? c.bg : c.ink, weight: hit ? 650 : 400 });
        boxes.push([x - pw / 2, ky, pw, k]);
      });
      if (i < n - 1) s.arrow(x + pw / 2 + 1, y + ph - 8, pos.get(leaves[i + 1])[0] - pw / 2 - 1, y + ph - 8, seen.chain && seen.on.has(p) && seen.on.has(leaves[i + 1]) ? c.c1 : c.ink3, 1.5, 6);
    });
    s.text(msg, 0, 14, { size: 13, weight: 650 });
    s.text(`${keys.length} keys in ${n} leaf pages`, s.w, s.h - 6, { align: 'right', size: 12, color: c.ink2 });
    rPages(seen.pages); rFull(`${n} pages`); rH(L.length); rFill(`${Math.round((100 * keys.length) / (n * tree.cap))}%`); rSplit(tree.splits);
  });
  lab.legend([['c1', 'Page read'], ['c2', 'Page created by a split'], ['accent', 'Matching keys']]);
}
