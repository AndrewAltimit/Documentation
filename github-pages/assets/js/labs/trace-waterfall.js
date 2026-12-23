// A checkout trace. Each span has its own work before, between and after its children; children run in sequence unless
// grouped in an array, in which case they run in parallel. The critical path is found the way trace tools do it: from
// the end of a span, step back to the child that finished last, recurse into it, and continue from that child's start.
export const SPANS = {
  frontend: { label: 'GET /checkout', svc: 'frontend', gap: 5, kids: ['auth', ['cart', 'stock'], 'payment'] },
  auth: { label: 'verify_token', svc: 'auth', self: 18 },
  cart: { label: 'get_items', svc: 'cart', gap: 4, kids: ['cache', 'db'] },
  cache: { label: 'GET cart:42', svc: 'cache', self: 5 },
  db: { label: 'SELECT items', svc: 'db', self: 78 },
  stock: { label: 'reserve', svc: 'inventory', self: 70 },
  payment: { label: 'charge', svc: 'payment', gap: 4, kids: ['stripe'] },
  stripe: { label: 'POST /charges', svc: 'stripe', self: 82 },
};
const ORDER = ['frontend', 'auth', 'cart', 'cache', 'db', 'stock', 'payment', 'stripe'];

/** Returns { id: [start, end] } with `faster` applied to the self time of span `target`. */
export function schedule(target, faster, serial) {
  const at = {};
  const run = (id, t0) => {
    const s = SPANS[id], k = id === target ? 1 - faster : 1;
    let t = t0;
    if (s.self) t += s.self * k;
    else {
      const groups = serial ? s.kids.flat() : s.kids;
      groups.forEach((g) => { t += s.gap * k; t = Math.max(...[g].flat().map((c) => run(c, t))); });
      t += s.gap * k;
    }
    at[id] = [t0, t];
    return t;
  };
  run('frontend', 0);
  return at;
}
/** Segments [id, from, to] on the critical path; they cover the whole root span exactly once. */
export function critical(at) {
  const out = [];
  const walk = (id, until) => {
    let t = until;
    const kids = (SPANS[id].kids || []).flat().sort((a, b) => at[b][1] - at[a][1]);
    for (const k of kids) {
      if (at[k][1] > t + 1e-9) continue;                       // overlaps a later sibling already on the path
      if (t > at[k][1]) out.push([id, at[k][1], t]);
      walk(k, at[k][1]);
      t = at[k][0];
    }
    if (t > at[id][0]) out.push([id, at[id][0], t]);
  };
  walk('frontend', at.frontend[1]);
  return out;
}

export default function (lab) {
  const s = lab.canvas({ height: 320, label: 'Waterfall of a checkout trace with the critical path marked. Tap a span to choose it' });
  const pick = lab.select({ label: 'Make this span faster', options: ORDER.map((id) => [id, `${SPANS[id].svc}: ${SPANS[id].label}`]), value: 'db' });
  const cut = lab.slider({ label: 'Time removed from its own work', min: 0, max: 90, step: 1, value: 0, format: (v) => `${v}%` });
  const serial = lab.toggle({ label: 'Call cart and inventory one after the other' });
  const total = lab.readout('Request'), removed = lab.readout('Removed from the span'), saved = lab.readout('Saved on the request'), share = lab.readout('Its own time on the critical path');
  const ROW = 32, TOP = 30;
  s.pointer({ onDown: (x, y) => { const i = Math.floor((y - TOP) / ROW); if (i >= 0 && i < ORDER.length) pick.value = ORDER[i]; return false; } });
  s.el.addEventListener('pointerdown', () => lab.redraw());

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear();
    const id = pick.value, base = schedule(id, 0, serial.value), at = schedule(id, cut.value / 100, serial.value);
    const path = critical(at), narrow = s.w < 480;
    const L = narrow ? 74 : 190, R = s.w - 8, max = serial.value ? 300 : 230;
    const X = (t) => L + (t / max) * (R - L);
    lab.ticks(0, max, narrow ? 3 : 6).forEach((t) => {
      ctx.strokeStyle = c.grid; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(X(t), TOP - 6); ctx.lineTo(X(t), TOP + ROW * ORDER.length); ctx.stroke();
      s.text(`${t} ms`, X(t), 16, { size: 12, color: c.ink2, align: t > max * 0.95 ? 'right' : 'center' });
    });
    ORDER.forEach((k, i) => {
      const y = TOP + i * ROW, sp = SPANS[k];
      if (k === id) { ctx.fillStyle = c.surface; ctx.fillRect(0, y - 1, s.w, ROW - 2); }
      const depth = k === 'frontend' ? 0 : ['cache', 'db', 'stripe'].includes(k) ? 2 : 1;
      s.text(sp.svc, 4 + depth * (narrow ? 5 : 12), y + 18, { size: 13, weight: k === id ? 650 : 400 });
      if (!narrow) s.text(sp.label, 86, y + 18, { size: 12, color: c.ink2 });
      const [a, b] = at[k];
      ctx.globalAlpha = 0.3; ctx.fillStyle = c.c1; ctx.fillRect(X(a), y + 5, Math.max(X(b) - X(a), 2), 17); ctx.globalAlpha = 1;
      if (cut.value && Math.abs(base[k][1] - b) > 0.5) { ctx.strokeStyle = c.ink3; ctx.lineWidth = 1.2; ctx.setLineDash([3, 3]); ctx.strokeRect(X(base[k][0]), y + 5, X(base[k][1]) - X(base[k][0]), 17); ctx.setLineDash([]); }
      path.filter((q) => q[0] === k).forEach(([, u, v]) => { ctx.fillStyle = c.c2; ctx.fillRect(X(u), y + 15, Math.max(X(v) - X(u), 1.5), 7); });
      const len = `${Math.round(b - a)} ms`;
      const right = X(b) + 52 < R;
      s.text(len, right ? X(b) + 6 : X(b) - 5, right ? y + 18 : y + 13, { size: 12, align: right ? 'left' : 'right' });
    });
    const sp = SPANS[id], own = sp.self || sp.gap * ((serial.value ? sp.kids.flat() : sp.kids).length + 1);
    total(`${Math.round(at.frontend[1])} ms`);
    removed(`${Math.round((own * cut.value) / 100)} ms`);
    saved(`${Math.round(base.frontend[1] - at.frontend[1])} ms`);
    share(`${Math.round(path.filter((q) => q[0] === id).reduce((a, q) => a + q[2] - q[1], 0))} ms`);
  });
  lab.legend([['c1', 'Span'], ['c2', 'On the critical path']]);
}
