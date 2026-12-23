// Two threads each increment a shared counter x. One call to step() is one indivisible
// memory operation, and memory is sequentially consistent. outcomes() explores every
// remaining interleaving exactly, so the bar chart is a count, not a simulation.
const PROGRAMS = {
  none: [['load', 'r = load x'], ['add', 'r = r + 1'], ['store', 'store x = r']],
  lock: [['lock', 'lock m'], ['load', 'r = load x'], ['add', 'r = r + 1'], ['store', 'store x = r'], ['unlock', 'unlock m']],
  cas: [['load', 'old = load x'], ['add', 'r = old + 1'], ['cas', 'CAS x: old, r']],
  faa: [['faa', 'fetch_add x, 1']],
};
export const start = (mode, n) => ({ mode, n, x: 0, owner: -1, t: [{ pc: 0, r: null, old: null }, { pc: 0, r: null, old: null }] });
export const finished = (s, i) => s.t[i].pc >= PROGRAMS[s.mode].length * s.n;
/** Run one operation of thread i. Returns [newState, label, ok], or null if it is finished or blocked. */
export function step(s, i) {
  if (finished(s, i)) return null;
  const P = PROGRAMS[s.mode], op = P[s.t[i].pc % P.length][0];
  if (op === 'lock' && s.owner >= 0) return null;
  const q = { ...s, t: s.t.map((t) => ({ ...t })) }, t = q.t[i];
  t.pc++;
  if (op === 'lock') { q.owner = i; return [q, 'lock', true]; }
  if (op === 'unlock') { q.owner = -1; return [q, 'unlock', true]; }
  if (op === 'load') { t.r = t.old = s.x; return [q, `R${s.x}`, true]; }
  if (op === 'add') { t.r++; return [q, '+1', true]; }
  if (op === 'faa') { q.x++; t.r = q.x; return [q, `W${q.x}`, true]; }
  if (op === 'cas' && s.x !== t.old) { t.pc -= P.length; return [q, 'fail', false]; }
  q.x = t.r;
  return [q, `W${q.x}`, true];
}
const memo = new Map();
/** Map from final value of x to the number of schedules that end there. */
export function outcomes(s) {
  const key = JSON.stringify(s);
  if (memo.has(key)) return memo.get(key);
  const out = new Map(), next = [0, 1].map((i) => step(s, i)).filter(Boolean);
  if (!next.length) out.set(s.x, 1);
  next.forEach(([q]) => outcomes(q).forEach((k, v) => out.set(v, (out.get(v) || 0) + k)));
  memo.set(key, out);
  return out;
}

export default function (lab) {
  const s = lab.canvas({ height: 318, label: 'Two threads, their registers and the shared counter, with the interleaving executed so far' });
  const g = lab.canvas({ height: 190, label: 'Share of remaining schedules that end at each final value of the counter' });
  let state, trace;
  const reset = () => { state = start(mode.value, +count.value); trace = []; };
  const mode = lab.select({ label: 'Synchronisation', options: [['none', 'None'], ['lock', 'Mutex'], ['cas', 'CAS loop'], ['faa', 'Atomic fetch_add']], onChange: reset });
  const count = lab.select({ label: 'Increments per thread', options: [['1', '1'], ['2', '2']], onChange: reset });
  const go = (i) => { const r = step(state, i); if (!r) return false; state = r[0]; trace.push([i, r[1], r[2]]); return true; };
  lab.button('Step A', () => go(0), { primary: true });
  lab.button('Step B', () => go(1), { primary: true });
  /** Steer towards the lowest final value that is still reachable. */
  const worst = () => {
    const low = Math.min(...outcomes(state).keys());
    for (let done = false; !done;) done = ![0, 1].some((i) => { const r = step(state, i); return r && outcomes(r[0]).has(low) && go(i); });
  };
  lab.button('Finish badly', worst);
  lab.button('Finish at random', () => { for (;;) { const i = Math.random() < 0.5 ? 0 : 1; if (!go(i) && !go(1 - i)) break; } });
  lab.button('Reset', reset);
  const rX = lab.readout('x'), rWant = lab.readout('Expected at the end'), rVerdict = lab.readout('Result');
  reset();
  go(0); go(1);

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), P = PROGRAMS[state.mode], L = P.length, want = 2 * state.n;
    const mono = '"JetBrains Mono Variable", Consolas, monospace', cols = [c.c1, c.c2];
    const cw = Math.min((s.w - 84) / 2, 250), xs = [1, s.w - cw - 1];
    [0, 1].forEach((i) => {
      const t = state.t[i], x = xs[i], over = finished(state, i), here = t.pc % L;
      const blocked = !over && !step(state, i);
      s.text(`Thread ${'AB'[i]}`, x, 16, { weight: 650, color: cols[i], size: 14 });
      s.text(over ? 'finished' : blocked ? 'blocked' : `pass ${Math.floor(t.pc / L) + 1} of ${state.n}`, x + cw, 16, { align: 'right', size: 12, color: c.ink2 });
      P.forEach(([, code], k) => {
        const y = 26 + k * 25;
        ctx.fillStyle = !over && k === here ? lab.mix(c.bg, cols[i], 0.25) : c.surface;
        ctx.fillRect(x, y, cw, 23);
        if (!over && k === here) { ctx.fillStyle = cols[i]; ctx.fillRect(x, y, 3, 23); }
        s.font(12.5, 400, mono); ctx.fillStyle = c.ink; ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.fillText(code, x + 9, y + 12);
      });
      s.text(`${state.mode === 'cas' ? `old = ${t.old ?? '?'}, ` : ''}r = ${t.r ?? '?'}`, x + 9, 26 + L * 25 + 15, { color: c.ink2 });
    });
    const mx = s.w / 2;
    ctx.fillStyle = c.bg; ctx.strokeStyle = c.accent; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.rect(mx - 27, 42, 54, 46); ctx.fill(); ctx.stroke();
    s.text(String(state.x), mx, 66, { align: 'center', base: 'middle', size: 24, weight: 650 });
    s.text('shared x', mx, 32, { align: 'center', size: 12, color: c.ink2 });
    if (state.mode === 'lock') s.text(state.owner < 0 ? 'm free' : `m: ${'AB'[state.owner]}`, mx, 108, { align: 'center', color: state.owner < 0 ? c.ink2 : cols[state.owner], weight: 650 });
    // Executed interleaving, one column per operation, time running to the right.
    const y0 = 212, slots = Math.max(12, trace.length), tw = (s.w - 22) / slots;
    s.text(`Interleaving so far (R read, W write${tw > 38 || state.mode === 'none' || state.mode === 'faa' ? '' : state.mode === 'lock' ? ', [ ] lock' : ', × failed'})`, 1, y0 - 12, { color: c.ink2, size: 12 });
    [0, 1].forEach((i) => {
      s.text('AB'[i], 2, y0 + 20 + i * 42, { color: cols[i], weight: 650, base: 'middle' });
      ctx.strokeStyle = c.grid; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(20, y0 + 20 + i * 42); ctx.lineTo(s.w, y0 + 20 + i * 42); ctx.stroke();
    });
    trace.forEach(([i, label, ok], k) => {
      const x = 20 + k * tw, y = y0 + 4 + i * 42, wide = tw > 38, small = { lock: '[', unlock: ']', fail: '×' }[label];
      const write = label[0] === 'W';
      ctx.fillStyle = write ? cols[i] : ok ? lab.mix(c.bg, cols[i], 0.2) : c.bg; ctx.strokeStyle = cols[i]; ctx.lineWidth = 1.3;
      ctx.beginPath(); ctx.rect(x + 1, y, Math.max(tw - 2, 4), 32); ctx.fill(); ctx.stroke();
      s.text(wide || !small ? label : small, x + tw / 2, y + 17, { align: 'center', base: 'middle', size: 12, color: write ? c.bg : c.ink });
    });
    const over = finished(state, 0) && finished(state, 1);
    s.text(over ? (state.x < want ? `${want - state.x} of ${want} increments lost.` : 'Every increment counted.') : '', 1, 310, { weight: 650, color: state.x < want ? c.c2 : c.c3 });
    rX(state.x); rWant(want); rVerdict(over ? (state.x < want ? 'lost update' : 'correct') : 'still running');

    const now = outcomes(state), all = outcomes(start(state.mode, state.n)), G = g.clear();
    const sum = (m) => [...m.values()].reduce((a, b) => a + b, 0), nNow = sum(now), nAll = sum(all);
    g.text(`Final x over the ${nNow} schedule${nNow === 1 ? '' : 's'} still possible (of ${nAll})`, 1, 15, { size: 13, color: c.ink2 });
    const base = 160, bw = Math.min((g.w - 10) / want, 150), x0 = (g.w - bw * want) / 2;
    for (let v = 1; v <= want; v++) {
      const x = x0 + (v - 1) * bw + bw * 0.16, w = bw * 0.68, f = (now.get(v) || 0) / nNow, f0 = (all.get(v) || 0) / nAll;
      G.fillStyle = v === want ? c.c3 : c.c2; G.fillRect(x, base - f * 108, w, f * 108);
      G.setLineDash([3, 3]); G.strokeStyle = c.ink3; G.lineWidth = 1.2; if (f0) G.strokeRect(x, base - f0 * 108, w, f0 * 108); G.setLineDash([]);
      g.text(f ? `${lab.fmt(100 * f, 3)}%` : '0', x + w / 2, base - Math.max(f, f0) * 108 - 6, { align: 'center', size: 12, weight: 650 });
      g.text(v === want ? `${v} (correct)` : String(v), x + w / 2, base + 17, { align: 'center', size: 12, color: c.ink2 });
    }
    G.strokeStyle = c.line2; G.lineWidth = 1; G.beginPath(); G.moveTo(x0, base); G.lineTo(x0 + bw * want, base); G.stroke();
  });
  lab.legend([['c2', 'Updates lost'], ['c3', 'Correct'], ['line-2', 'Dashed: before the first step']]);
}
