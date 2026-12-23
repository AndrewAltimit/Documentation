// The PostgreSQL lock queue. A report holds ACCESS SHARE on a table from t = 0. At t = 5 s an
// ALTER TABLE asks for ACCESS EXCLUSIVE and waits. Lock requests are granted in queue order,
// so ordinary queries that arrive later wait behind it, although they do not conflict with the
// report. With lock_timeout the ALTER gives up, the queue drains, and it retries 5 s later.
export const START = 5, PAUSE = 5, HOLD = 0.02, HORIZON = 60;
/** Attempts of the ALTER: [begin, end, acquired]. timeout = Infinity means none. */
export function attempts(release, timeout) {
  const out = [];
  for (let t = START; t < 1e4;) {
    const wait = Math.max(release - t, 0);
    if (wait < timeout) { out.push([t, t + wait, true]); return out; }
    out.push([t, t + timeout, false]);
    t += timeout + PAUSE;
  }
  return out;
}
export const waiting = (list, t, rate) => { const a = list.find(([b, e, ok]) => t >= b && t < e + (ok ? HOLD : 0)); return a ? (t - a[0]) * rate : 0; };
const TIMEOUTS = [['none', 'Off (the default)'], ['10', '10 s'], ['3', '3 s'], ['1', '1 s'], ['0.2', '200 ms']];

export default function (lab) {
  const top = lab.canvas({ height: 128, label: 'Timeline: the report, the ALTER TABLE attempts and whether application queries run' });
  const g = lab.canvas({ height: 230, label: 'Number of application queries waiting for the table lock against time' });
  const rel = lab.slider({ label: 'Report runs until', min: 1, max: 55, step: 1, value: 40, format: (v) => `${v} s` });
  const to = lab.select({ label: 'lock_timeout on the ALTER', options: TIMEOUTS, value: 'none' });
  const rate = lab.slider({ label: 'Application queries', min: 5, max: 200, step: 5, value: 50, format: (v) => `${v} /s` });
  const pool = lab.slider({ label: 'Connections in the pool', min: 10, max: 400, step: 10, value: 100, format: String });
  const outWait = lab.readout('Longest application wait');
  const outQ = lab.readout('Peak queue');
  const outPool = lab.readout('Pool exhausted for');
  const outDone = lab.readout('ALTER done at');

  lab.draw(() => {
    const c = lab.colors, list = attempts(rel.value, to.value === 'none' ? Infinity : +to.value), r = rate.value;
    const ctx = top.clear(), L = 48, R = top.w - 14, X = (t) => L + ((R - L) * t) / HORIZON;
    const bar = (a, b, y, col, alpha = 1) => { ctx.globalAlpha = alpha; ctx.fillStyle = col; ctx.fillRect(X(a), y, Math.max(X(b) - X(a), 2), 14); ctx.globalAlpha = 1; };
    s3('Report: SELECT, holds ACCESS SHARE', 14); bar(0, rel.value, 19, c.c1);
    s3('ALTER TABLE: waiting (pale), applied (solid)', 54);
    list.forEach(([a, b, ok]) => { bar(a, b, 59, c.c2, 0.4); if (ok) bar(b, b + 0.4, 59, c.c2); });
    s3('App queries: served (solid), stuck (pale)', 94);
    let t0 = 0;
    list.forEach(([a, b]) => { bar(t0, a, 99, c.c3); if (b > a) bar(a, b, 99, c.c3, 0.3); t0 = b; });
    bar(t0, HORIZON, 99, c.c3);
    function s3(txt, y) { top.text(txt, L, y, { size: 12, color: c.ink2 }); }
    g.clear();
    const longest = Math.max(...list.map(([a, b]) => b - a)), peak = longest * r;
    const p = g.plot({ x: [0, HORIZON], y: [0, Math.max(peak, pool.value) * 1.15], xlabel: 'time (s)', ylabel: 'application queries waiting' });
    const pts = [[0, 0]];
    list.forEach(([a, b]) => pts.push([a, 0], [b, (b - a) * r], [b, 0]));
    pts.push([HORIZON, 0]);
    p.area(pts, { color: c.c3 }); p.line(pts, { color: c.c3 });
    p.hline(pool.value, { color: c.accent, label: 'pool size: beyond this, requests fail' });
    outWait(longest ? `${longest.toFixed(longest < 1 ? 2 : 0)} s` : '0');
    outQ(Math.round(peak).toLocaleString('en-US'));
    const over = list.reduce((s, [a, b]) => s + Math.max(b - a - pool.value / r, 0), 0);
    outPool(over ? `${over.toFixed(over < 10 ? 1 : 0)} s` : 'never');
    outDone(`${list[list.length - 1][1].toFixed(1)} s (${list.length} attempt${list.length > 1 ? 's' : ''})`);
  });
}
