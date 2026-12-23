// Two replicas edited offline, each holding the same data twice: as a state-based
// CRDT and as one last-writer-wins (LWW) value.
//   PN-counter:  one increment and one decrement slot per replica; merge = slot-wise max.
//   OR-set:      every add gets a unique tag, a remove tombstones the tags it can see;
//                merge = union of tags and of tombstones; present = a tag without tombstone.
//   LWW:         the whole value with a (time, replica) stamp; merge keeps the larger stamp.
export const ITEMS = ['milk', 'eggs', 'tea'];
export const fresh = () => ({ P: [0, 0], N: [0, 0], tags: {}, dead: {}, seq: 0, lww: { n: 0, set: [], at: 0, by: 0 } });
export const total = (r) => r.P[0] + r.P[1] - r.N[0] - r.N[1];
export const live = (r, item) => Object.keys(r.tags).filter((t) => r.tags[t] === item && !r.dead[t]);
export const has = (r, item) => live(r, item).length > 0;

export function count(r, me, d, now) {
  (d > 0 ? r.P : r.N)[me] += 1;
  r.lww = { ...r.lww, n: r.lww.n + d, at: now, by: me };
}
export function toggle(r, me, item, now) {
  if (has(r, item)) live(r, item).forEach((t) => { r.dead[t] = true; });
  else r.tags[`${'AB'[me]}${++r.seq}`] = item;
  const inSet = r.lww.set.includes(item);
  r.lww = { ...r.lww, set: inSet ? r.lww.set.filter((x) => x !== item) : [...r.lww.set, item], at: now, by: me };
}
export function merge(into, from) {
  into.P = into.P.map((x, i) => Math.max(x, from.P[i]));
  into.N = into.N.map((x, i) => Math.max(x, from.N[i]));
  Object.assign(into.tags, from.tags);
  Object.assign(into.dead, from.dead);
  const a = into.lww, b = from.lww;
  if (b.at > a.at || (b.at === a.at && b.by > a.by)) into.lww = b;
}

export default function (lab) {
  const kind = lab.select({ label: 'Data type', options: [['counter', 'Counter (PN-counter)'], ['set', 'Shopping list (OR-set)']], value: 'counter', onChange: reset });
  const view = lab.row(2).map((parent, i) => lab.canvas({ parent, height: 262, label: `Replica ${'AB'[i]}: current value, CRDT state and last-writer-wins value. Tap to edit.` }));
  const agree = lab.readout('CRDT copies'), lww = lab.readout('LWW copies'), note = lab.readout('Last step');
  let R, now, truth;
  const send = (from, to) => { merge(R[to], R[from]); note(`${'AB'[to]} merged a copy of ${'AB'[from]}`); };
  lab.button('Send A to B', () => send(0, 1), { primary: true });
  lab.button('Send B to A', () => send(1, 0), { primary: true });
  lab.button('Start again', reset);
  function edit(i, what) {
    now += 1;
    if (kind.value === 'counter') { count(R[i], i, what, now); truth += what; note(`${'AB'[i]} ${what > 0 ? 'added' : 'subtracted'} 1`); } else { const was = has(R[i], what); toggle(R[i], i, what, now); note(`${'AB'[i]} ${was ? 'removed' : 'added'} ${what}`); }
  }
  function reset() {
    R = [fresh(), fresh()]; now = 0; truth = 0;
    if (kind.value === 'counter') { [1, 1, 1].forEach((d) => edit(0, d)); [1, 1, -1].forEach((d) => edit(1, d)); } else {
      edit(0, 'milk'); edit(0, 'eggs'); merge(R[1], R[0]);        // shared start, then offline edits
      edit(0, 'milk'); edit(0, 'eggs'); edit(1, 'milk'); edit(1, 'milk'); edit(1, 'tea');
    }
    note('both replicas edited while offline');
  }
  // tap targets, in canvas coordinates
  const zones = (s) => (kind.value === 'counter'
    ? [{ x: s.w - 128, y: 38, w: 52, h: 44, what: -1, text: '−1' }, { x: s.w - 66, y: 38, w: 52, h: 44, what: 1, text: '+1' }]
    : ITEMS.map((what, k) => { const w = (s.w - 28 - 16) / 3; return { x: 14 + k * (w + 8), y: 38, w, h: 44, what, text: what }; }));
  view.forEach((s, i) => s.pointer({
    onDown(x, y) { const z = zones(s).find((q) => x >= q.x && x <= q.x + q.w && y >= q.y && y <= q.y + q.h); if (z) edit(i, z.what); return !!z; },
    onHover(x, y) { s.el.style.cursor = zones(s).some((q) => x >= q.x && x <= q.x + q.w && y >= q.y && y <= q.y + q.h) ? 'pointer' : ''; },
  }));
  reset();

  lab.draw(() => {
    const c = lab.colors, counter = kind.value === 'counter';
    view.forEach((s, i) => {
      const ctx = s.clear(), r = R[i], col = [c.c1, c.c2][i];
      const box = (x, y, w, h, fill, line, width = 1.3) => { ctx.beginPath(); ctx.roundRect(x, y, w, h, 7); if (fill) { ctx.fillStyle = fill; ctx.fill(); } ctx.strokeStyle = line; ctx.lineWidth = width; ctx.stroke(); };
      box(1, 1, s.w - 2, s.h - 2, null, c.line2);
      s.text(`Replica ${'AB'[i]}`, 14, 25, { weight: 650, size: 15, color: col });
      s.text('tap to edit', s.w - 14, 25, { align: 'right', size: 12, color: c.ink2 });
      zones(s).forEach((z) => {
        const on = !counter && has(r, z.what);
        box(z.x, z.y, z.w, z.h, on ? lab.mix(c.bg, col, 0.2) : c.surface, on ? col : c.line2, on ? 2 : 1.3);
        s.text(counter ? z.text : `${on ? '✓ ' : ''}${z.text}`, z.x + z.w / 2, z.y + 23, { align: 'center', base: 'middle', size: 15, weight: 600, color: counter || on ? c.ink : c.ink2 });
      });
      if (counter) s.text(String(total(r)), 14, 76, { size: 40, weight: 650 });
      s.text('CRDT state', 14, 112, { size: 12, weight: 650, color: c.ink2 });
      if (counter) {
        ['added', 'subtracted'].forEach((name, row) => {
          s.text(name, 14, 138 + row * 32, { color: c.ink2 });
          [0, 1].forEach((k) => {
            const w = Math.min(92, (s.w - 118) / 2), x = 100 + k * (w + 6), y = 121 + row * 32;
            box(x, y, w, 26, k === i ? lab.mix(c.bg, col, 0.14) : null, k === i ? col : c.line2);
            s.text(`by ${'AB'[k]}: ${[r.P, r.N][row][k]}`, x + w / 2, y + 14, { align: 'center', base: 'middle' });
          });
        });
      } else {
        ITEMS.forEach((item, row) => {
          const y = 133 + row * 22;
          s.text(item, 14, y, { color: c.ink2 });
          const tags = Object.keys(r.tags).filter((t) => r.tags[t] === item).sort();
          let x = 58;
          if (!tags.length) s.text('no tags', x, y, { color: c.ink3 });
          const room = Math.max(1, Math.floor((s.w - 70) / 34)), skip = tags.length > room ? tags.length - room + 1 : 0;
          if (skip) { s.text(`+${skip}`, x, y, { color: c.ink3 }); x += 34; }
          tags.slice(skip).forEach((t) => {
            const gone = r.dead[t];
            s.text(t, x, y, { weight: gone ? 400 : 650, color: gone ? c.ink3 : c.ink });
            if (gone) { const w = ctx.measureText(t).width; ctx.strokeStyle = c.ink3; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(x - 2, y - 4); ctx.lineTo(x + w + 2, y - 4); ctx.stroke(); }
            x += 34;
          });
        });
      }
      ctx.strokeStyle = c.line2; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(14, 199.5); ctx.lineTo(s.w - 14, 199.5); ctx.stroke();
      s.text('Same edits, last writer wins', 14, 219, { size: 12, weight: 650, color: c.ink2 });
      const l = r.lww;
      s.text(counter ? String(l.n) : (l.set.length ? [...l.set].sort().join(', ') : 'empty'), 14, 244, { size: 17, weight: 600 });
      s.text(`stamp ${l.at}${'AB'[l.by]}`, s.w - 14, 244, { align: 'right', color: c.ink2, size: 12 });
    });
    const [a, b] = R, show = (r) => ITEMS.filter((x) => has(r, x)).join(', ') || 'empty';
    if (counter) {
      agree(total(a) === total(b) ? `agree on ${total(a)}, true total ${truth}` : `differ: ${total(a)} and ${total(b)}, true total ${truth}`);
      lww(a.lww.n === b.lww.n ? `agree on ${a.lww.n}${a.lww.n === truth ? '' : `, off by ${Math.abs(truth - a.lww.n)}`}` : `differ: ${a.lww.n} and ${b.lww.n}`);
    } else {
      agree(show(a) === show(b) ? `agree: ${show(a)}` : 'differ');
      const f = (r) => [...r.lww.set].sort().join(', ') || 'empty';
      lww(f(a) === f(b) ? `agree: ${f(a)}` : 'differ');
    }
  });
}
