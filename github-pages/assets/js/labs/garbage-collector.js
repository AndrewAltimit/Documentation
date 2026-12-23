// Two tracing collectors on the same 40-word heap: tri-colour mark-sweep, and Cheney's
// copying algorithm (breadth-first, the to-space is the work queue). Every step is computed
// up front by simulate(), so the slider can scrub in both directions.
export const HEAP = 40;
const REQUEST = 6;
const LAYOUT = [['A', 4, 'CD'], ['E', 4, 'G'], ['C', 3, 'F'], ['B', 3, 'E'], ['D', 5, 'CH'], ['G', 3, 'E'], ['F', 2, ''], ['K', 4, 'I'], ['H', 3, 'A'], ['I', 3, ''], ['J', 4, 'F']];
export const OBJ = {};
let at = 0;
for (const [id, size, refs] of LAYOUT) { OBJ[id] = { id, size, refs: [...refs], addr: at }; at += size; }
const IDS = Object.keys(OBJ);
const list = (a) => (a.length ? a.join(', ') : 'none');

/** Free blocks [start, length] of a space, given the [addr, size] pairs still occupied. */
export function holes(used) {
  const out = []; let p = 0;
  for (const [a, n] of [...used].sort((x, y) => x[0] - y[0])) { if (a > p) out.push([p, a - p]); p = a + n; }
  if (p < HEAP) out.push([p, HEAP - p]);
  return out;
}
export function simulate(kind, roots) {
  const steps = [], state = {}, moved = {}, freed = new Set();
  let queue = [], sweep = null, scan = 0, free = 0, touched = 0;
  IDS.forEach((id) => { state[id] = 'white'; });
  const snap = (msg, done = false, active = null) => {
    let gaps;
    if (kind === 'copy') gaps = done ? (free < HEAP ? [[free, HEAP - free]] : []) : holes(IDS.map((i) => [OBJ[i].addr, OBJ[i].size]));
    else gaps = holes(IDS.filter((i) => !freed.has(i)).map((i) => [OBJ[i].addr, OBJ[i].size]));
    steps.push({ msg, done, active, state: { ...state }, moved: { ...moved }, freed: new Set(freed), queue: [...queue], sweep, scan, free, touched, gaps });
  };
  snap('The mutator is paused. The collector does not yet know which objects are in use.');
  if (kind === 'mark') {
    const shade = (id) => { if (state[id] !== 'white') return false; state[id] = 'grey'; queue.push(id); touched++; return true; };
    roots.forEach(shade);
    snap(`Mark: the roots point at ${list(queue)}. Colour them grey and push them on the mark stack.`);
    while (queue.length) {
      const id = queue.pop();
      const found = OBJ[id].refs.filter(shade);
      state[id] = 'black';
      snap(`Mark: pop ${id} and scan its fields. ${found.length ? `Newly found: ${list(found)}.` : 'Nothing new.'} ${id} is now black.`, false, id);
    }
    snap(`Mark is finished: nothing is grey, so every white object is unreachable (${list(IDS.filter((i) => state[i] === 'white'))}).`);
    for (const id of IDS) {
      touched++;
      sweep = OBJ[id].addr + OBJ[id].size;
      const live = state[id] === 'black';
      if (live) state[id] = 'white'; else freed.add(id);
      snap(live ? `Sweep: ${id} is marked. Keep it and clear the mark.` : `Sweep: ${id} is unmarked. Put its ${OBJ[id].size} words on the free list.`, false, id);
    }
    sweep = null;
    snap('Done. Nothing moved, so every pointer is still valid, but the free space is in pieces.', true);
  } else {
    const copy = (id) => { if (id in moved) return false; moved[id] = free; free += OBJ[id].size; state[id] = 'grey'; queue.push(id); touched++; return true; };
    roots.forEach(copy);
    snap(`Copy the objects the roots point at (${list(queue)}) and leave a forwarding address in each old copy.`);
    while (queue.length) {
      const id = queue.shift();
      const found = OBJ[id].refs.filter(copy);
      const known = OBJ[id].refs.filter((r) => !found.includes(r));
      state[id] = 'black';
      scan += OBJ[id].size;
      snap(`Scan ${id}. ${found.length ? `Copy ${list(found)}. ` : ''}${known.length ? `${list(known)} already moved: use the forwarding address. ` : ''}${OBJ[id].refs.length ? '' : 'It has no references. '}`, false, id);
    }
    snap('Scan has caught up with free. Swap the spaces: the old one is now empty, and no dead object was ever visited.', true);
  }
  return steps;
}

export default function (lab) {
  const s = lab.canvas({ height: 430, label: 'A heap drawn as a strip of memory, with references as arcs, being garbage collected step by step' });
  let steps = [], clock = 0;
  const reset = () => {
    steps = simulate(kind.value, [r1.value && 'A', r2.value && 'J'].filter(Boolean));
    step.input.max = steps.length - 1; step.value = 0; clock = 0;
  };
  const kind = lab.select({ label: 'Collector', options: [['mark', 'Mark-sweep'], ['copy', 'Copying (Cheney)']], onChange: reset });
  const step = lab.slider({ label: 'Step', min: 0, max: 40, step: 1, value: 0, format: (v) => `${v} of ${steps.length - 1}`, onInput: () => lab.play(false) });
  const r1 = lab.toggle({ label: 'Root r1', value: true, onChange: reset });
  const r2 = lab.toggle({ label: 'Root r2', value: true, onChange: reset });
  const rFree = lab.readout('Free'), rBig = lab.readout('Largest block'), rFit = lab.readout(`Allocate ${REQUEST} words`), rWork = lab.readout('Object visits');
  lab.legend([['line-2', 'White: not reached'], ['c2', 'Grey: reached, fields not scanned'], ['c1', 'Black: reached and scanned']]);
  reset();
  step.value = 4;

  const wrap = (text, width) => {
    const out = ['']; s.font(14);
    for (const w of text.split(' ')) { const t = `${out[out.length - 1]} ${w}`.trim(); if (s.ctx.measureText(t).width > width) out.push(w); else out[out.length - 1] = t; }
    return out;
  };

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), S = steps[step.value], copy = kind.value === 'copy';
    const u = (s.w - 4) / HEAP, X = (a) => 2 + a * u, H = 32, top = 168, low = 322;
    wrap(S.msg, s.w - 4).slice(0, 4).forEach((t, i) => s.text(t, 2, 15 + i * 18, { size: 14 }));
    const strip = (y, label) => {
      ctx.fillStyle = c.surface; ctx.fillRect(2, y, HEAP * u, H);
      ctx.strokeStyle = c.line2; ctx.lineWidth = 1; ctx.strokeRect(2, y, HEAP * u, H);
      s.text(label, 2, y + H + 15, { color: c.ink2, size: 12 });
    };
    const block = (id, a, y, look, active) => {
      const x = X(a) + 1, w = OBJ[id].size * u - 2;
      ctx.globalAlpha = look === 'ghost' ? 0.45 : 1;
      ctx.fillStyle = look === 'black' ? c.c1 : look === 'grey' ? lab.mix(c.bg, c.c2, 0.35) : c.bg;
      ctx.fillRect(x, y + 2, w, H - 4);
      ctx.strokeStyle = look === 'black' ? c.c1 : look === 'grey' ? c.c2 : c.ink3; ctx.lineWidth = active ? 3 : 1.4;
      if (active) ctx.strokeStyle = c.ink;
      ctx.strokeRect(x, y + 2, w, H - 4);
      s.text(id, x + w / 2, y + H / 2 + 1, { align: 'center', base: 'middle', weight: 650, color: look === 'black' ? c.bg : c.ink });
      ctx.globalAlpha = 1;
    };
    const mid = (id, a) => X(a + OBJ[id].size / 2);
    // Reference drawn as an arc on one side of a strip; dir = -1 above, 1 below.
    const arc = (x1, x2, y, dir, color, reach) => {
      const off = x2 > x1 ? 4 : -4; x1 += off; x2 -= off;
      const h = 16 + (Math.abs(x2 - x1) / s.w) * reach;
      ctx.strokeStyle = color; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(x1, y); ctx.bezierCurveTo(x1, y + dir * h * 1.33, x2, y + dir * h * 1.33, x2, y + dir * 5); ctx.stroke();
      s.arrow(x2, y + dir * 8, x2, y, color, 1.5, 7);
    };
    const pointer = (a, y, label, color) => { const x = X(a); ctx.strokeStyle = color; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.moveTo(x, y - 5); ctx.lineTo(x, y + H + 5); ctx.stroke(); s.text(label, lab.clamp(x, 18, s.w - 18), y + H + 17, { color, align: 'center', size: 12, weight: 650 }); };

    strip(top, copy ? 'From-space' : 'Heap');
    if (copy) strip(low, '');
    const flipped = copy && S.done;
    for (const id of IDS) {
      if (S.freed.has(id) || flipped) continue;
      const gone = id in S.moved;
      if (!gone) OBJ[id].refs.forEach((r) => { if (!S.freed.has(r)) arc(mid(id, OBJ[id].addr), mid(r, OBJ[r].addr), top, -1, S.state[id] === 'black' ? c.c1 : c.ink3, 90); });
      block(id, OBJ[id].addr, top, gone ? 'ghost' : S.state[id], !copy && S.active === id);
    }
    if (copy) {
      for (const [id, a] of Object.entries(S.moved)) {
        if (!flipped) { ctx.setLineDash([3, 4]); ctx.strokeStyle = c.ink3; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(mid(id, OBJ[id].addr), top + H); ctx.lineTo(mid(id, a), low); ctx.stroke(); ctx.setLineDash([]); }
        if (S.state[id] === 'black') OBJ[id].refs.forEach((r) => arc(mid(id, a), mid(r, S.moved[r]), low + H, 1, c.c1, 60));
        block(id, a, low, S.state[id], S.active === id);
      }
      if (S.free && !S.done) { pointer(S.free, low, 'free', c.c3); if (S.scan !== S.free) pointer(S.scan, low, 'scan', c.c2); }
      s.text(S.done ? 'To-space, now the heap' : 'To-space', 2, low + H + 62, { color: c.ink2, size: 12 });
    } else {
      if (S.sweep != null) pointer(S.sweep, top, 'sweep', c.c3);
      s.text(`Mark stack: ${S.queue.length ? S.queue.join(' ') : 'empty'}`, 2, low + 8);
      s.text('Free blocks, in words:', 2, low + 38);
      let x = 2;
      S.gaps.forEach(([, n]) => { const w = n * u; ctx.setLineDash([3, 3]); ctx.strokeStyle = c.ink2; ctx.lineWidth = 1.2; ctx.strokeRect(x, low + 48, w, 24); ctx.setLineDash([]); s.text(String(n), x + w / 2, low + 61, { align: 'center', base: 'middle', size: 12 }); x += w + 5; });
    }
    [['r1', r1.value, 'A', 0.4], ['r2', r2.value, 'J', 0.66]].forEach(([name, on, id, f]) => {
      const x = s.w * f, y = top + H + 44;
      if (on) { const gone = id in S.moved; if (gone) s.arrow(x, y + 11, mid(id, S.moved[id]), low - 1, c.ink, 1.8); else s.arrow(x, y - 11, mid(id, OBJ[id].addr), top + H + 1, c.ink, 1.8); }
      ctx.fillStyle = c.bg; ctx.strokeStyle = on ? c.ink : c.line2; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.rect(x - 15, y - 11, 30, 22); ctx.fill(); ctx.stroke();
      s.text(name, x, y + 1, { align: 'center', base: 'middle', color: on ? c.ink : c.ink3 });
    });
    const big = Math.max(0, ...S.gaps.map((g) => g[1]));
    rFree(`${S.gaps.reduce((a, g) => a + g[1], 0)} words`); rBig(`${big} words`); rFit(big >= REQUEST ? 'fits' : 'does not fit'); rWork(S.touched);
  });
  lab.loop((dt) => { clock += dt; if (clock < 1.3) return; clock = 0; if (step.value >= steps.length - 1) step.value = 0; else step.value += 1; if (step.value === steps.length - 1) lab.play(false); }, { autoplay: false });
  lab.button('Next step', () => { lab.play(false); if (step.value < steps.length - 1) step.value += 1; });
  lab.button('Restart', reset);
}
