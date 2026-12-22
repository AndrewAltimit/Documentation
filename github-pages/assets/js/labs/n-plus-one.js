// Cost of loading N customers with their orders under three ORM loading strategies.
// Model (stated in the caption): each statement costs one network round trip plus
// 0.1 ms on the server, and each returned row costs 5 microseconds to transfer and hydrate.
export const STATEMENT = 0.1, ROW = 0.005, BATCH = 500; // ms, ms, parent keys per IN list
/** Statements as arrays of returned row counts. k = rows of a second collection (0 = not loaded). */
export function plan(kind, n, m, k) {
  const kids = k ? [m, k] : [m];
  if (kind === 'lazy') return [n, ...Array.from({ length: n }, () => kids).flat()];
  if (kind === 'selectin') {
    const batches = [];
    for (const size of kids) for (let i = 0; i < n; i += BATCH) batches.push(Math.min(BATCH, n - i) * size);
    return [n, ...batches];
  }
  return [n * m * (k || 1)];
}
export const cost = (rows, rtt) => rows.reduce((t, r) => t + rtt + STATEMENT + r * ROW, 0);
const ms = (t) => (t >= 1000 ? `${(t / 1000).toFixed(2)} s` : t >= 10 ? `${t.toFixed(0)} ms` : `${t.toFixed(1)} ms`);
const NAMES = [['lazy', 'Lazy loading in a loop', 'c1'], ['selectin', 'Select-IN', 'c2'], ['join', 'Single JOIN', 'c3']];

export default function (lab) {
  const s = lab.canvas({ height: 270, label: 'Timeline of the database work for lazy loading, select-IN loading and a single join' });
  const n = lab.slider({ label: 'Customers (N)', min: 1, max: 1000, step: 1, value: 60, format: String });
  const m = lab.slider({ label: 'Orders per customer', min: 1, max: 50, step: 1, value: 10, format: String });
  const rtt = lab.slider({ label: 'Network round trip', min: -1, max: 1.5, step: 0.05, value: 0, format: (v) => `${(10 ** v).toPrecision(2)} ms` });
  const two = lab.toggle({ label: 'Also load 10 tickets per customer' });
  const fast = lab.readout('Fastest here');
  const ratio = lab.readout('Lazy is slower by');

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), r = 10 ** rtt.value;
    const runs = NAMES.map(([kind, name, col]) => { const rows = plan(kind, n.value, m.value, two.value ? 10 : 0); return { name, col, rows, t: cost(rows, r) }; });
    const max = Math.max(...runs.map((x) => x.t));
    const L = 4, R = s.w - 16, X = (t) => L + ((R - L) * t) / max;
    lab.ticks(0, max, s.w < 480 ? 3 : 6).forEach((t) => {
      ctx.fillStyle = c.grid; ctx.fillRect(X(t), 6, 1, 226);
      s.text(ms(t).replace('0.0 ms', '0'), X(t), 248, { size: 12, color: c.ink2, align: t === 0 ? 'left' : t > max * 0.95 ? 'right' : 'center' });
    });
    s.text('elapsed time', (L + R) / 2, 266, { size: 12, color: c.ink2, align: 'center' });
    runs.forEach((x, i) => {
      const y = 22 + i * 74, w = Math.max(X(x.t) - L, 2);
      s.text(x.name, L, y, { weight: 650 });
      s.text(`${x.rows.length.toLocaleString('en-US')} ${x.rows.length > 1 ? 'queries' : 'query'} · ${x.rows.reduce((a, b) => a + b, 0).toLocaleString('en-US')} rows · ${ms(x.t)}`, L, y + 17, { size: 13, color: c.ink2 });
      ctx.globalAlpha = 0.35; ctx.fillStyle = c[x.col]; ctx.fillRect(L, y + 24, w, 22); ctx.globalAlpha = 1;
      // Solid part: rows. Pale part: waiting on the round trip and statement overhead.
      if (w / x.rows.length > 3) {
        let t = 0;
        for (const rows of x.rows) { const a = X(t + r + STATEMENT), b = X(t + r + STATEMENT + rows * ROW); ctx.fillStyle = c[x.col]; ctx.fillRect(a, y + 24, Math.max(b - a, 1), 22); t += r + STATEMENT + rows * ROW; }
      } else { ctx.fillStyle = c[x.col]; ctx.fillRect(L, y + 38, (w * x.rows.reduce((a, b) => a + b, 0) * ROW) / x.t, 8); }
    });
    const best = runs.reduce((a, b) => (b.t < a.t ? b : a));
    fast(`${best.name}, ${ms(best.t)}`);
    ratio(`${(runs[0].t / best.t).toFixed(1)}×`);
  });
}
