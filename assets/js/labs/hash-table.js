// A 32-slot hash table with separate chaining, linear probing or double hashing.
// The chart repeats the experiment on a 4,096-slot table and compares it with the
// classical expectations (Knuth, TAOCP vol. 3, section 6.4).
const M = 32, BIG = 4096;
const mix32 = (k) => { let x = (k + 0x9e3779b9) | 0; x = Math.imul(x ^ (x >>> 16), 0x85ebca6b); x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35); return (x ^ (x >>> 16)) >>> 0; };

export const KEYS = {
  mixed: { key: (i) => mix32(i * 7919 + 11) % 1000003, home: (k, m) => mix32(k) % m },
  seq: { key: (i) => 1000 + i, home: (k, m) => k % m },
  stride: { key: (i) => 32 * (125 + i), home: (k, m) => k % m },
};
// An odd stride visits every slot of a power-of-two table.
const strideOf = (k, m, how) => (how === 'double' ? ((mix32(k ^ 0x5bd1e995) % m) | 1) : 1);

/** Insert n keys; returns slots (or chains) plus the cost of finding each key again. */
export function build(how, kind, m, n) {
  const { key, home } = KEYS[kind];
  const slots = Array.from({ length: m }, () => (how === 'chain' ? [] : null));
  const cost = [];
  let last = [];
  for (let i = 0; i < n; i++) {
    const k = key(i);
    let j = home(k, m);
    last = [j];
    if (how === 'chain') { slots[j].push(k); cost.push(slots[j].length); continue; }
    const d = strideOf(k, m, how);
    while (slots[j]) { j = (j + d) % m; last.push(j); }
    slots[j] = { k, probes: last.length };
    cost.push(last.length);
  }
  return { slots, cost, last };
}
/** Slots examined when looking up an absent key that hashes to `start`. */
export function missPath(slots, start, d) {
  const path = [];
  for (let j = start, i = 0; i < slots.length; i++, j = (j + d) % slots.length) { path.push(j); if (!slots[j]) break; }
  return path;
}
/** Mean cost of an unsuccessful search over all hash values. */
export function meanMiss(how, t) {
  const m = t.slots.length;
  if (how === 'chain') return t.slots.reduce((a, c) => a + c.length, 0) / m;
  let sum = 0, count = 0;
  const strides = how === 'double' ? (m > 64 ? [1, 37, 411, 1233, 2047, 3001] : Array.from({ length: m / 2 }, (_, i) => 2 * i + 1)) : [1];
  for (const d of strides) for (let s = 0; s < m; s++) { sum += missPath(t.slots, s, d).length; count++; }
  return sum / count;
}
export const THEORY = {
  chain: [(a) => 1 + a / 2, (a) => a],
  linear: [(a) => (1 + 1 / (1 - a)) / 2, (a) => (1 + 1 / (1 - a) ** 2) / 2],
  double: [(a) => (a ? Math.log(1 / (1 - a)) / a : 1), (a) => 1 / (1 - a)],
};
const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0);

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, height: 300, label: 'The 32 slots of the table, with the cost of finding each key drawn as a stack' });
  const g = lab.canvas({ parent: right, height: 300, label: 'Average entries examined against load factor, theory and measurement' });
  let table, path = null, curves;
  const how = lab.select({ label: 'Collision strategy', value: 'linear', options: [['linear', 'Linear probing'], ['double', 'Double hashing'], ['chain', 'Separate chaining']], onChange: () => { rebuild(); sweep(); } });
  const kind = lab.select({ label: 'Keys and hash', value: 'mixed', options: [['mixed', 'Any keys, mixing hash'], ['seq', '1000, 1001, 1002…; k mod m'], ['stride', 'Multiples of 32; k mod m']], onChange: () => { rebuild(); sweep(); } });
  const n = lab.slider({ label: 'Keys stored', min: 0, max: 31, step: 1, value: 22, format: (v) => `${v} of ${M}`, onInput: () => rebuild() });
  lab.button('Insert one key', () => { if (n.value < 31) { n.value += 1; rebuild(); path = { slots: table.last, insert: true }; } });
  lab.legend([['c1', 'Found on first look, and average hit'], ['c2', 'Extra entries examined, and average miss']]);
  const hit = lab.readout('Average hit, this table');
  const miss = lab.readout('Average miss, this table');
  const worst = lab.readout('Worst hit');
  const note = lab.readout('');

  function rebuild() { path = null; table = build(how.value, kind.value, M, n.value); }
  function sweep() {
    curves = [[], []];
    for (let a = 0.05; a < 0.96; a += 0.05) {
      const t = build(how.value, kind.value, BIG, Math.round(a * BIG));
      curves[0].push([a, mean(t.cost)]); curves[1].push([a, meanMiss(how.value, t)]);
    }
  }
  const slotW = () => (s.w - 8) / M;
  s.pointer({ onDown(x) {
    const j = lab.clamp(Math.floor((x - 4) / slotW()), 0, M - 1);
    if (how.value === 'chain') path = { slots: [j], start: j, cost: table.slots[j].length };
    else { const p = missPath(table.slots, j, how.value === 'double' ? 5 : 1); path = { slots: p, start: j, cost: p.length }; }
  } });

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), w = slotW(), base = s.h - 46;
    const chain = how.value === 'chain';
    const heights = table.slots.map((v) => (chain ? v.length : v ? v.probes : 0));
    const unit = Math.min(18, (base - 34) / Math.max(...heights, 6));
    s.text(chain ? 'Keys in each bucket' : 'Slots examined to find the key stored here', 4, 14, { color: c.ink2 });
    heights.forEach((h, j) => {
      const x = 4 + j * w, on = path && path.slots.includes(j);
      for (let i = 0; i < h; i++) { ctx.fillStyle = i ? c.c2 : c.c1; ctx.globalAlpha = 0.8; ctx.fillRect(x + 1, base - (i + 1) * unit + 1, w - 2, unit - (unit > 5 ? 1.5 : 0.5)); }
      ctx.globalAlpha = 1;
      ctx.fillStyle = h ? lab.mix(c.bg, c.ink2, 0.35) : c.surface;
      ctx.fillRect(x + 0.5, base + 5, w - 1, 14);
      ctx.lineWidth = on ? 2.5 : 1; ctx.strokeStyle = on ? c.accent : c.line2;
      ctx.strokeRect(x + 1, base + 5, w - 2, 14);
      if (j % 8 === 0) s.text(String(j), x + w / 2, base + 36, { size: 12, align: 'center', color: c.ink2 });
    });
    if (path) {
      const x = 4 + (path.slots[0] + 0.5) * w;
      s.arrow(x, base - unit * heights[path.slots[0]] - 26, x, base - unit * heights[path.slots[0]] - 5, c.accent, 2, 8);
    }
    g.clear();
    const p = g.plot({ x: [0, 1], y: [0, 12], xlabel: 'load factor, keys / slots', ylabel: `entries examined (dots: ${BIG.toLocaleString('en-US')}-slot table)`, yticks: 6 });
    p.vline(n.value / M, { color: c.accent });
    THEORY[how.value].forEach((f, i) => { const col = i ? c.c2 : c.c1; p.line((a) => (a < 0.999 ? f(a) : NaN), { color: col }); p.points(curves[i].filter((q) => q[1] <= 12), { color: col, r: 4 }); });
    hit(table.cost.length ? mean(table.cost).toFixed(2) : 'n/a');
    miss(meanMiss(how.value, table).toFixed(2));
    worst(table.cost.length ? Math.max(...table.cost) : 'n/a');
    note(!path ? 'Tap a slot to look up an absent key there' : path.insert ? `Last insert examined ${path.slots.length} ${chain ? 'bucket' : `slot${path.slots.length > 1 ? 's' : ''}`}` : `Absent key hashing to ${path.start}: ${path.cost} examined`);
  });
  rebuild(); sweep();
}
