// Multiwindow, multi-burn-rate alerting (Google SRE Workbook, chapter 5) on a 30-day SLO.
// Traffic is constant and one incident with a fixed error ratio starts at t = 0, so every sliding-window
// error ratio has a closed form: error ratio times the part of the window that overlaps the incident.
const PERIOD = 720;                                                    // hours in 30 days
export const RULES = [
  { name: 'Page 14.4×', long: 1, short: 1 / 12, burn: 14.4, key: 'c1' },
  { name: 'Page 6×', long: 6, short: 0.5, burn: 6, key: 'c2' },
  { name: 'Ticket 1×', long: 72, short: 6, burn: 1, key: 'c3' },
];
/** Burn rate seen through a trailing window of w hours at time t, for burn rate b during [0, d]. */
export const seen = (t, w, b, d) => (b * Math.max(0, Math.min(t, d) - Math.max(t - w, 0))) / w;
/** [start, end] during which the rule fires, or null. Start: both windows above; end: the first one to fall below. */
export function firing(rule, b, d, useShort = true) {
  if (b < rule.burn) return null;
  const start = (rule.long * rule.burn) / b;                           // the long window is the slower one to fill
  if (start > d) return null;
  // After the incident a window of w hours still overlaps it by d + w - t, so it drops below the threshold here:
  const end = (w) => d + w - (rule.burn * w) / b;
  return [start, useShort ? Math.min(end(rule.long), end(rule.short)) : end(rule.long)];
}
const span = (h) => (h < 1 / 60 ? `${Math.round(h * 3600)} s` : h < 1 ? `${+(h * 60).toFixed(h < 1 / 6 ? 1 : 0)} min` : h < 48 ? `${+h.toFixed(1)} h` : `${+(h / 24).toFixed(1)} days`);
const pct = (x) => `${+(x * 100).toPrecision(2)}%`;

export default function (lab) {
  const s = lab.canvas({ aspect: 0.62, minHeight: 430, maxHeight: 500, label: 'Burn rate in each alert window, when each alert fires, and the error budget left' });
  const slo = lab.select({ label: 'SLO over 30 days', options: [['0.99', '99%'], ['0.995', '99.5%'], ['0.999', '99.9%'], ['0.9995', '99.95%']], value: '0.999' });
  const err = lab.slider({ label: 'Requests failing in the incident', min: -4, max: 0, step: 0.05, value: -1.7, format: (v) => pct(10 ** v) });
  const dur = lab.slider({ label: 'Incident length', min: -1.8, max: 2.2, step: 0.05, value: 0.3, format: (v) => span(10 ** v) });
  const short = lab.toggle({ label: 'Require the short window too', value: true });
  const rb = lab.readout('Burn rate'), first = lab.readout('First page after'), spent = lab.readout('Budget spent by then'), total = lab.readout('Spent by the end'), clear = lab.readout('Page clears');

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear();
    const b = 10 ** err.value / (1 - +slo.value), d = 10 ** dur.value;
    const T1 = Math.max(d * 1.9, d + 1.3), T0 = -T1 * 0.06, H = s.h, top = H * 0.46, W = s.w;
    const unit = T1 < 2.5 ? [60, 'minutes'] : T1 < 72 ? [1, 'hours'] : [1 / 24, 'days'];
    const xt = { x: [T0 * unit[0], T1 * unit[0]], xfmt: (v) => String(+v.toFixed(1)) };
    const ymax = Math.max(20, b * 1.15);
    const p = s.plot({ ...xt, y: [0.3, ymax * 1.6], log: 'y', ylabel: 'burn rate seen by each long window (log)', yfmt: (v) => `${v}×`, yticks: [1, 6, 14.4, 100, 1000].filter((v) => v < ymax * 1.6), box: { x: 0, y: 0, w: W, h: top } });
    // Shade the incident across all three panels.
    ctx.save(); ctx.globalAlpha = 0.09; ctx.fillStyle = c.c8; ctx.fillRect(p.X(0), p.box.y, p.X(d * unit[0]) - p.X(0), H - 42 - p.box.y); ctx.restore();
    s.text('incident', p.X(0) + 4, p.box.y + 11, { size: 12, color: c.ink2 });
    RULES.forEach((u) => {
      const pts = Array.from({ length: 401 }, (_, i) => { const t = T0 + ((T1 - T0) * i) / 400, v = seen(t, u.long, b, d); return [t * unit[0], v > 0.01 ? v : NaN]; });
      p.hline(u.burn, { color: c[u.key] }); p.line(pts, { color: c[u.key], width: 2.4 });
    });
    // Alert lanes.
    const lane0 = top + 8;
    const fires = RULES.map((u) => firing(u, b, d, short.value));
    RULES.forEach((u, i) => {
      const y = lane0 + i * 22;
      ctx.fillStyle = c.surface; ctx.fillRect(p.box.x, y, p.box.w, 17);
      const f = fires[i];
      if (f) { const x1 = p.X(f[0] * unit[0]), x2 = Math.min(p.X(f[1] * unit[0]), p.box.x + p.box.w); ctx.fillStyle = c[u.key]; ctx.globalAlpha = 0.45; ctx.fillRect(x1, y, Math.max(x2 - x1, 3), 17); ctx.globalAlpha = 1; }
      s.text(`${u.name}${f ? ' fires' : ' silent'}`, p.box.x + 5, y + 13, { size: 12 });
    });
    // Budget left.
    const y0 = lane0 + 74, used = (b * d) / PERIOD, lo = Math.min(0, 1 - used);
    const g = s.plot({ ...xt, y: [Math.max(lo, -1), 1], ylabel: 'error budget left', xlabel: `time since the incident began (${unit[1]})`, yticks: 4, yfmt: (v) => `${Math.round(v * 100)}%`, box: { x: 0, y: y0, w: W, h: H - y0 } });
    g.line([[T0 * unit[0], 1], [0, 1], [d * unit[0], 1 - used], [T1 * unit[0], 1 - used]], { color: c.accent, width: 2.6 });
    const pages = fires.slice(0, 2).filter(Boolean);
    const at = pages.length ? Math.min(...pages.map((f) => f[0])) : null;
    if (at != null) s.dot(g.X(at * unit[0]), g.Y(1 - (b * at) / PERIOD), 5, c.ink);
    rb(`${+b.toPrecision(3)}×`);
    first(at == null ? 'no page' : span(at));
    spent(at == null ? '-' : pct((b * at) / PERIOD));
    total(pct(used));
    clear(at == null ? '-' : `${span(Math.max(...pages.map((f) => f[1])) - d)} after the end`);
  });
  lab.legend([['c1', '1 h window, 14.4×'], ['c2', '6 h window, 6×'], ['c3', '3 day window, 1×']]);
}
