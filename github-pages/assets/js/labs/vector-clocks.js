// Space-time diagram for three processes. The reader adds events and messages; every event
// carries a Lamport clock C and a vector clock V, computed by the textbook update rules.
// Past / future / concurrent are decided by comparing vectors only (a -> b iff V(a) < V(b)).
const PROCS = 3, GAP = 0.085, HOP = 0.07;
const SCENARIOS = {
  mixed: [['e', 0, 0.06], ['e', 2, 0.1], ['m', 0, 0.18, 1, 0.32], ['m', 2, 0.24, 0, 0.56], ['m', 1, 0.46, 2, 0.6], ['e', 1, 0.64], ['m', 0, 0.7, 1, 0.84], ['e', 2, 0.76], ['e', 2, 0.92]],
  writes: [['e', 0, 0.08], ['e', 2, 0.14], ['m', 0, 0.2, 1, 0.36], ['m', 2, 0.28, 1, 0.5], ['m', 1, 0.62, 0, 0.78], ['m', 1, 0.72, 2, 0.88]],
  empty: [],
};
/** V(a) < V(b): every component <=, at least one strictly less. */
const before = (a, b) => a.V.every((x, i) => x <= b.V[i]) && a.V.some((x, i) => x < b.V[i]);

export default function (lab) {
  const s = lab.canvas({ aspect: 0.46, minHeight: 440, maxHeight: 460, drag: true, label: 'Space-time diagram of three processes exchanging messages, each event labelled with its clock value' });
  let events = [], msgs = [], history = [], sel = null, drag = null;

  /** First free time at or after t on process p, or null when the line is full. */
  function slot(p, t) {
    const busy = events.filter((e) => e.p === p).map((e) => e.t).sort((a, b) => a - b);
    let u = Math.max(t, 0.02);
    for (const b of busy) if (Math.abs(b - u) < GAP - 1e-9) u = b + GAP;
    return u <= 1.0001 ? u : null;
  }
  const add = (p, t, kind) => { const e = { p, t, kind }; events.push(e); return e; };
  function local(p, t) { const u = slot(p, t); if (u == null) return null; return add(p, u, 'local'); }
  function send(p, t, q, t2) {
    const u = slot(p, t);
    if (u == null) return null;
    const v = slot(q, Math.max(t2, u + HOP));
    if (v == null) return null;
    const a = add(p, u, 'send'), b = add(q, v, 'receive');
    msgs.push({ a, b });
    return b;
  }
  /** Replay in time order; messages always point forward, so this is a topological order. */
  function clocks() {
    const V = Array.from({ length: PROCS }, () => Array(PROCS).fill(0)), C = Array(PROCS).fill(0);
    events.sort((a, b) => a.t - b.t);
    for (const e of events) {
      const m = e.kind === 'receive' && msgs.find((k) => k.b === e);
      if (m) { V[e.p] = V[e.p].map((x, i) => Math.max(x, m.a.V[i])); C[e.p] = Math.max(C[e.p], m.a.C); }
      V[e.p][e.p] += 1; C[e.p] += 1;
      e.V = [...V[e.p]]; e.C = C[e.p];
    }
  }
  const save = () => history.push([[...events], [...msgs], sel]);
  function load(name) {
    events = []; msgs = []; history = []; sel = null;
    SCENARIOS[name].forEach(([k, ...a]) => (k === 'e' ? local(...a) : send(...a)));
    clocks();
    sel = events.find((e) => (name === 'mixed' ? e.p === 1 && e.kind === 'receive' : e.kind === 'local')) || null;
  }

  const show = lab.select({ label: 'Clock shown', options: [['V', 'Vector clock'], ['C', 'Lamport clock']] });
  const scene = lab.select({ label: 'Start from', options: [['mixed', 'Mixed traffic'], ['writes', 'Conflicting writes'], ['empty', 'Blank']], onChange: load });
  lab.button('Undo', () => { const h = history.pop(); if (h) { [events, msgs, sel] = h; clocks(); } });
  lab.button('Clear', () => { save(); events = []; msgs = []; sel = null; });
  lab.legend([['accent', 'Selected event'], ['c1', 'Happened before it (circle)'], ['c2', 'Happened after it (diamond)'], ['ink3', 'Concurrent with it (ring)']]);
  const outSel = lab.readout('Selected'), outPast = lab.readout('Before'), outFut = lab.readout('After'), outCon = lab.readout('Concurrent'), outTrap = lab.readout('Concurrent but larger C');
  load(scene.value);

  // Time runs right on wide screens and down on narrow ones.
  const tall = () => s.w < 560;
  const at = (p, t) => (tall() ? [s.w * (0.14 + 0.31 * p), 46 + t * (s.h - 74)] : [62 + t * (s.w - 100), 58 + (p * (s.h - 120)) / (PROCS - 1)]);
  const timeOf = (x, y) => lab.clamp(tall() ? (y - 46) / (s.h - 74) : (x - 62) / (s.w - 100), 0, 1);
  const lineAt = (x, y) => {
    const d = Array.from({ length: PROCS }, (_, p) => (tall() ? Math.abs(x - at(p, 0)[0]) : Math.abs(y - at(p, 0)[1])));
    const p = d.indexOf(Math.min(...d));
    return d[p] < (tall() ? 46 : 60) ? p : -1;
  };
  const eventAt = (x, y) => events.find((e) => { const [a, b] = at(e.p, e.t); return Math.hypot(a - x, b - y) < 17; });
  s.pointer({
    onDown(x, y) {
      const e = eventAt(x, y), p = e ? e.p : lineAt(x, y);
      if (p < 0) return false;
      drag = { e, p, t: e ? e.t : timeOf(x, y), x0: x, y0: y, x, y };
      return true;
    },
    onMove(x, y) { if (drag) { drag.x = x; drag.y = y; } },
    onUp(x, y) {
      const d = drag; drag = null;
      if (!d) return;
      if (Math.hypot(x - d.x0, y - d.y0) < 12) {
        if (d.e) { sel = d.e; return; }
        save(); const e = local(d.p, d.t); if (e) sel = e; else history.pop();
      } else {
        const q = lineAt(x, y);
        if (q < 0 || q === d.p) return;
        save(); const e = send(d.p, d.t, q, timeOf(x, y)); if (e) sel = e; else history.pop();
      }
      clocks();
    },
  });
  /** Process at the other end of the event's message, so labels can keep clear of the arrow. */
  const peer = (e) => { const m = msgs.find((k) => k.a === e || k.b === e); return !m ? PROCS : m.a === e ? m.b.p : m.a.p; };
  const relation = (e) => (!sel ? 'none' : e === sel ? 'self' : before(e, sel) ? 'past' : before(sel, e) ? 'future' : 'concurrent');

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), v = tall();
    const label = (t, x, y, align, color, weight) => {
      s.font(13, weight); ctx.textAlign = align; ctx.textBaseline = 'middle';
      ctx.lineWidth = 5; ctx.strokeStyle = c.bg; ctx.strokeText(t, x, y);
      s.text(t, x, y, { align, base: 'middle', color, weight });
    };
    for (let p = 0; p < PROCS; p++) {
      const [x1, y1] = at(p, 0), [x2, y2] = at(p, 1);
      ctx.strokeStyle = c.line2; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(x1 - (v ? 0 : 14), y1 - (v ? 14 : 0)); ctx.lineTo(x2 + (v ? 0 : 20), y2 + (v ? 16 : 0)); ctx.stroke();
      s.text(`P${p + 1}`, v ? x1 : 14, v ? 18 : y1, { align: v ? 'center' : 'left', base: 'middle', weight: 600, size: 15 });
    }
    s.text(v ? 'time ↓' : 'time →', s.w - 8, v ? 18 : s.h - 10, { align: 'right', color: c.ink2 });
    const paint = { none: c.ink2, self: c.accent, past: c.c1, future: c.c2, concurrent: c.ink3 };
    msgs.forEach(({ a, b }) => {
      const ra = relation(a), rb = relation(b);
      const col = ra === 'past' && (rb === 'past' || rb === 'self') ? c.c1 : (ra === 'self' || ra === 'future') && rb === 'future' ? c.c2 : c.ink3;
      const [x1, y1] = at(a.p, a.t), [x2, y2] = at(b.p, b.t), L = Math.hypot(x2 - x1, y2 - y1);
      s.arrow(x1, y1, x2 - ((x2 - x1) / L) * 9, y2 - ((y2 - y1) / L) * 9, col, 2, 10);
    });
    events.forEach((e) => {
      const r = relation(e), [x, y] = at(e.p, e.t), col = paint[r];
      if (r === 'future') { ctx.fillStyle = col; ctx.beginPath(); ctx.moveTo(x, y - 9); ctx.lineTo(x + 9, y); ctx.lineTo(x, y + 9); ctx.lineTo(x - 9, y); ctx.closePath(); ctx.fill(); }
      else if (r === 'concurrent') { ctx.beginPath(); ctx.arc(x, y, 6, 0, 7); ctx.fillStyle = c.bg; ctx.fill(); ctx.strokeStyle = col; ctx.lineWidth = 2.5; ctx.stroke(); }
      else s.dot(x, y, r === 'self' ? 9 : 7, col);
      const text = show.value === 'V' ? `[${e.V.join(',')}]` : String(e.C);
      if (v) label(text, x + 13, y, 'left', c.ink, r === 'self' ? 700 : 400);
      else label(text, x, y + (e.p === PROCS - 1 || (e.p > 0 && peer(e) < e.p) ? 22 : -21), 'center', c.ink, r === 'self' ? 700 : 400);
    });
    if (drag && Math.hypot(drag.x - drag.x0, drag.y - drag.y0) >= 12) s.arrow(...at(drag.p, drag.t), drag.x, drag.y, c.accent, 2.5, 11);
    if (!events.length) s.text(v ? 'Tap a line, or drag between lines' : 'Click a process line to add an event, or drag from one line to another to send a message', s.w / 2, s.h * 0.37, { align: 'center', color: c.ink2 });
    const group = (k) => events.filter((e) => relation(e) === k);
    outSel(sel ? `P${sel.p + 1} ${sel.kind}, V = [${sel.V.join(',')}], C = ${sel.C}` : 'none');
    outPast(group('past').length); outFut(group('future').length); outCon(group('concurrent').length);
    outTrap(group('concurrent').filter((e) => e.C > sel.C).length);
  });
}
