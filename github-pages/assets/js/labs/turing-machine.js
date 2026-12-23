// Deterministic single-tape Turing machines. A rule is state -> symbol ->
// [write, move, next state]; a missing rule means "halt and reject". The run is
// computed in full (up to CAP steps), so the step slider can move both ways.
const CAP = 3000;
const rules = (text) => {
  const t = {};
  text.trim().split(/\s*;\s*/).forEach((r) => { const [q, a, b, d, n] = r.trim().split(/\s+/); (t[q] ||= {})[a] = [b, d === 'R' ? 1 : -1, n]; });
  return t;
};
/** Standard busy-beaver text format, e.g. 1RB1LB_1LA0LC; Z is the halting state. */
const beaver = (s) => Object.fromEntries(s.split('_').map((row, i) => ['ABCDE'[i], Object.fromEntries([0, 1].map((k) => { const [b, d, n] = row.slice(3 * k, 3 * k + 3); return [String(k), [b, d === 'R' ? 1 : -1, n === 'Z' ? 'halt' : n]]; }))]));
export const MACHINES = {
  anbn: { name: 'Decide aⁿbⁿ', blank: '_', start: 'find', tape: 'aaabbb', chars: /[^ab]/g, note: 'Cross off one a and one b per round trip.',
    t: rules('find a X R seek; find Y Y R check; find _ _ R accept; seek a a R seek; seek Y Y R seek; seek b Y L back; back a a L back; back Y Y L back; back X X R find; check Y Y R check; check _ _ R accept') },
  pal: { name: 'Decide palindromes', blank: '_', start: 'pick', tape: 'abbabba', chars: /[^ab]/g, note: 'Remember the first letter in the state, compare it with the last.',
    t: rules('pick a _ R goA; pick b _ R goB; pick _ _ R accept; goA a a R goA; goA b b R goA; goA _ _ L isA; goB a a R goB; goB b b R goB; goB _ _ L isB; isA a _ L back; isA _ _ R accept; isB b _ L back; isB _ _ R accept; back a a L back; back b b L back; back _ _ R pick') },
  inc: { name: 'Add one in binary', blank: '_', start: 'right', tape: '10111', chars: /[^01]/g, note: 'Find the right end, then carry leftwards.',
    t: rules('right 0 0 R right; right 1 1 R right; right _ _ L carry; carry 1 0 L carry; carry 0 1 L halt; carry _ 1 L halt') },
  bb4: { name: 'Busy beaver, 4 states', blank: '0', start: 'A', tape: '', chars: /[^01]/g, note: 'From a blank tape: the longest halting run any 4-state machine can make.', t: beaver('1RB1LB_1LA0LC_1RZ1LD_1RD0RA') },
  bb5: { name: 'Busy beaver, 5 states', blank: '0', start: 'A', tape: '', chars: /[^01]/g, note: `Halts after 47,176,870 steps. The first ${CAP} are shown.`, t: beaver('1RB1LC_1RC1RB_1RD0LE_1LA1LD_1RZ0LA') },
};
const HALT = ['accept', 'reject', 'halt'];
/** Every configuration: {q, h (head), tape: Map(cell -> symbol)}. Tapes are shared until written. */
export function run(m, input, cap = CAP) {
  let tape = new Map([...input].map((c, i) => [i, c])), q = m.start, h = 0;
  const out = [{ q, h, tape }];
  while (!HALT.includes(q) && out.length <= cap) {
    const a = tape.get(h) ?? m.blank, r = m.t[q]?.[a];
    if (!r) { q = 'reject'; out.push({ q, h, tape }); break; }
    if (r[0] !== a) { tape = new Map(tape); tape.set(h, r[0]); }
    h += r[1]; q = r[2];
    out.push({ q, h, tape });
  }
  return out;
}

export default function (lab) {
  const s = lab.canvas({ height: 132, label: 'The tape around the head, with the machine state above the scanned cell' });
  const [left, right] = lab.row(2);
  const g = lab.canvas({ parent: left, height: 300, label: 'Space-time diagram: each row is the tape after one more step' });
  const r = lab.canvas({ parent: right, height: 300, label: 'Transition table of the machine with the rule about to be applied highlighted' });
  let m = MACHINES.anbn, hist, k = 0, acc = 0;
  const mono = (cv, t, x, y, color, size = 14, align = 'center') => { cv.font(size, 500, '"JetBrains Mono Variable", Consolas, monospace'); cv.ctx.textAlign = align; cv.ctx.textBaseline = 'middle'; cv.ctx.fillStyle = color; cv.ctx.fillText(t, x, y); };
  const pick = lab.select({ label: 'Machine', options: Object.entries(MACHINES).map(([id, x]) => [id, x.name]), value: 'anbn', onChange: (id) => { m = MACHINES[id]; tape.value = m.tape; rebuild(); } });
  const box = document.createElement('label');
  box.className = 'lab__ctl';
  const cap = document.createElement('span'); cap.textContent = 'Input tape';
  const tape = document.createElement('input');
  Object.assign(tape, { type: 'text', value: m.tape, maxLength: 14, spellcheck: false, autocomplete: 'off', autocapitalize: 'off' });
  tape.addEventListener('input', () => { tape.value = tape.value.toLowerCase().replace(m.chars, ''); rebuild(); lab.redraw(); });
  box.append(cap, tape); lab.controls.append(box);
  const step = lab.slider({ label: 'Step', min: 0, max: 1, step: 1, value: 0, format: String, onInput: (v) => { k = v; } });
  const speed = lab.slider({ label: 'Speed', min: 0, max: 3, step: 0.1, value: 0.7, format: (v) => `${Math.round(10 ** v)} steps/s` });
  const verdict = lab.readout('Result'), space = lab.readout('Cells visited'), ones = lab.readout('Non-blank cells now');
  const go = (v) => { k = lab.clamp(v, 0, hist.length - 1); step.value = k; };
  function rebuild() { hist = run(m, tape.value); step.input.max = hist.length - 1; go(0); acc = 0; }
  rebuild();
  g.pointer({ onDown(x, y) { go(Math.round(((y - 20) / (g.h - 26)) * (hist.length - 1))); }, onMove(x, y) { go(Math.round(((y - 20) / (g.h - 26)) * (hist.length - 1))); } });

  lab.draw(() => {
    const c = lab.colors, now = hist[k], last = hist[hist.length - 1];
    const syms = [...new Set(Object.values(m.t).flatMap((row) => [...Object.keys(row), ...Object.values(row).map((x) => x[0])]))].filter((x) => x !== m.blank).sort();
    const fill = { a: c.c1, b: c.c2, X: c.c3, Y: c.c4, 0: c.c2, 1: c.c1 };
    // tape window centred on the head
    let ctx = s.clear();
    const u = Math.min(46, s.w / 9), n = Math.floor(s.w / u / 2) + 1, y = 58;
    for (let i = -n; i <= n; i++) {
      const cell = now.h + i, a = now.tape.get(cell) ?? m.blank, x = s.w / 2 + (i - 0.5) * u;
      ctx.fillStyle = a === m.blank ? c.surface : lab.mix(c.bg, fill[a], 0.22);
      ctx.fillRect(x, y, u, u);
      ctx.strokeStyle = c.line2; ctx.lineWidth = 1; ctx.strokeRect(x, y, u, u);
      mono(s, a === '_' ? '␣' : a, x + u / 2, y + u / 2 + 1, a === m.blank ? c.ink3 : c.ink, 18);
    }
    ctx.strokeStyle = c.accent; ctx.lineWidth = 3; ctx.strokeRect(s.w / 2 - u / 2, y, u, u);
    const wq = Math.max(64, now.q.length * 9 + 24);
    ctx.fillStyle = c.accent; ctx.beginPath(); ctx.roundRect(s.w / 2 - wq / 2, 14, wq, 28, 6); ctx.fill();
    s.text(now.q, s.w / 2, 28, { color: c.bg, align: 'center', base: 'middle', size: 15, weight: 650 });
    s.arrow(s.w / 2, 42, s.w / 2, 57, c.accent, 2, 7);
    s.text(m.note, s.w / 2, y + u + 20, { color: c.ink2, align: 'center', size: s.w < 420 ? 12 : 13 });

    // space-time diagram
    ctx = g.clear();
    const rows = hist.length;
    let lo = Infinity, hi = -Infinity;
    hist.forEach((q) => { lo = Math.min(lo, q.h); hi = Math.max(hi, q.h); });
    space(hi - lo + 1);
    const top = 20, H = g.h - 26, rh = Math.min(H / rows, 16), cw = Math.min((g.w - 4) / (hi - lo + 1), 26), x0 = (g.w - cw * (hi - lo + 1)) / 2;
    g.text('Tape after each step, time running down', 0, 12, { color: c.ink2, size: 12.5 });
    const every = Math.max(1, Math.floor(1 / rh));
    for (let i = 0; i < rows; i += every) {
      const q = hist[i], yy = top + i * rh;
      ctx.globalAlpha = i <= k ? 1 : 0.28;
      for (let x = lo; x <= hi; x++) { const a = q.tape.get(x) ?? m.blank; ctx.fillStyle = a === m.blank ? c.surface : lab.mix(c.bg, fill[a], 0.55); ctx.fillRect(x0 + (x - lo) * cw, yy, cw - (cw > 6 ? 1 : 0), Math.max(rh * every - (rh > 5 ? 1 : 0), 1)); }
      ctx.fillStyle = c.ink; ctx.fillRect(x0 + (q.h - lo) * cw + cw * 0.3, yy + rh * 0.2, Math.max(cw * 0.4, 1.5), Math.max(rh * every * 0.6, 1));
    }
    ctx.globalAlpha = 1; ctx.strokeStyle = c.accent; ctx.lineWidth = 2;
    ctx.strokeRect(x0 - 1, top + k * rh - 1, cw * (hi - lo + 1) + 1, Math.max(rh, 2) + 1);

    // transition table
    ctx = r.clear();
    const qs = Object.keys(m.t), cols = [...syms, m.blank], w0 = 58, w = Math.min((r.w - w0) / cols.length, 92), rowH = 34;
    r.text('Write, move, next state', 0, 12, { color: c.ink2, size: 12.5 });
    cols.forEach((a, j) => mono(r, a === '_' ? '␣' : a, w0 + (j + 0.5) * w, 34, c.ink, 14));
    const cur = now.tape.get(now.h) ?? m.blank;
    qs.forEach((q, i) => {
      const yy = 48 + i * rowH;
      r.text(q, 0, yy + rowH / 2, { base: 'middle', weight: q === now.q ? 700 : 400, color: q === now.q ? c.accent : c.ink });
      cols.forEach((a, j) => {
        const rule = m.t[q][a], on = q === now.q && a === cur, x = w0 + j * w;
        ctx.fillStyle = on ? c.accent : c.surface; ctx.fillRect(x + 1, yy + 1, w - 2, rowH - 2);
        const col = on ? c.bg : rule ? c.ink : c.ink3;
        if (!rule) { r.text('–', x + w / 2, yy + rowH / 2, { align: 'center', base: 'middle', color: col }); return; }
        mono(r, `${rule[0] === '_' ? '␣' : rule[0]} ${rule[1] > 0 ? '→' : '←'}`, x + w / 2, yy + 11, col, 12);
        r.text(rule[2], x + w / 2, yy + 24, { align: 'center', base: 'middle', color: col, size: 12 });
      });
    });
    if (qs.length * rowH + 74 < r.h) r.text('– means no rule: halt and reject', 0, 48 + qs.length * rowH + 18, { color: c.ink2, size: 12.5 });
    const done = HALT.includes(last.q);
    verdict(!done ? `still running after ${CAP} steps` : k === hist.length - 1 ? `${last.q} after ${k} steps` : `running, step ${k} of ${hist.length - 1}`);
    ones([...now.tape.values()].filter((x) => x !== m.blank).length);
  });
  lab.loop((dt) => {
    acc += dt * 10 ** speed.value;
    if (k >= hist.length - 1) { if (acc > 10 ** speed.value * 2.5) { go(0); acc = 0; } return; }
    const n = Math.floor(acc); if (n) { acc -= n; go(k + n); }
  });
  lab.button('Step', () => { lab.play(false); go(k + 1); });
  lab.button('Restart', () => { go(0); acc = 0; });
}
