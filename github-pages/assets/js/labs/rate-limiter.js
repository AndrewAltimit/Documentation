// The same 60 s of requests offered to three limiters, each nominally "N requests per 10 s":
// a fixed window, a sliding window counter (previous count weighted by its remaining
// overlap) and a token bucket (refill N/10 per second, capacity B, starts full).
export const W = 10, T = 60;

export function traffic(kind, rate, random) {
  const out = [];
  const poisson = (a, b, r) => { let t = a; for (;;) { t -= Math.log(1 - random()) / r; if (t >= b) return; out.push(t); } };
  if (kind === 'steady') for (let t = 0.5 / rate; t < T; t += 1 / rate) out.push(t);
  if (kind === 'poisson') poisson(0, T, rate);
  if (kind === 'edge') [18.6, 20.2, 48.6, 50.2].forEach((t0) => { const n = Math.round(rate * 7.5); for (let i = 0; i < n; i++) out.push(t0 + (1.2 * i) / n); });
  if (kind === 'onoff') for (let t = 3; t < T; t += 14) poisson(t, t + 5, rate * 2.8);
  return out.sort((a, b) => a - b);
}
/** Each returns [{t, ok, level}], level being the limiter's fill from 0 (idle) to 1 (refusing). */
export function fixedWindow(ts, N) {
  let win = -1, n = 0;
  return ts.map((t) => { const w = Math.floor(t / W); if (w !== win) { win = w; n = 0; } const ok = n < N; if (ok) n++; return { t, ok }; });
}
export function slidingWindow(ts, N) {
  let win = 0, cur = 0, prev = 0;
  return ts.map((t) => {
    const w = Math.floor(t / W);
    if (w !== win) { prev = w === win + 1 ? cur : 0; cur = 0; win = w; }
    const ok = prev * (1 - (t / W - w)) + cur + 1 <= N + 1e-9;
    if (ok) cur++;
    return { t, ok };
  });
}
export function tokenBucket(ts, N, B) {
  let tokens = B, last = 0;
  return ts.map((t) => { tokens = Math.min(B, tokens + ((t - last) * N) / W); last = t; const ok = tokens >= 1 - 1e-9; if (ok) tokens--; return { t, ok, tokens }; });
}
/** Most requests admitted in any interval of length W. */
export function worst(res) {
  const a = res.filter((r) => r.ok).map((r) => r.t);
  let best = 0;
  for (let i = 0, j = 0; i < a.length; i++) { while (a[i] - a[j] >= W) j++; best = Math.max(best, i - j + 1); }
  return best;
}
const rolling = (res) => {
  const a = res.filter((r) => r.ok).map((r) => r.t);
  return Array.from({ length: 601 }, (_, i) => { const t = i / 10; return [t, a.filter((x) => x <= t && x > t - W).length]; });
};

export default function (lab) {
  const s = lab.canvas({ aspect: 0.62, minHeight: 470, maxHeight: 520, label: 'Requests admitted and refused by three rate limiters over 60 seconds, with the admitted count in the last 10 seconds' });
  const kind = lab.select({ label: 'Traffic', value: 'edge', options: [['edge', 'Bursts across a window edge'], ['onoff', 'On and off'], ['poisson', 'Random arrivals'], ['steady', 'Steady']] });
  const rate = lab.slider({ label: 'Offered load', min: 0.5, max: 4, step: 0.1, value: 2, format: (v) => `${v.toFixed(1)} req/s` });
  const limit = lab.slider({ label: 'Limit N', min: 5, max: 20, step: 1, value: 10, format: (v) => `${v} per 10 s` });
  const bucket = lab.slider({ label: 'Bucket capacity B', min: 1, max: 20, step: 1, value: 5, format: (v) => `${v} tokens` });
  lab.legend([['c1', 'Admitted'], ['c2', 'Refused (429)'], ['accent', 'Admitted in the last 10 s']]);

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), N = limit.value, ts = traffic(kind.value, rate.value, lab.rng(7));
    const lanes = [['Fixed window', fixedWindow(ts, N)], ['Sliding window counter', slidingWindow(ts, N)], ['Token bucket', tokenBucket(ts, N, bucket.value)]];
    const L = 30, R = s.w - 8, X = (t) => L + ((R - L) * t) / T, H = (s.h - 34) / 3, top = Math.max(2 * N + 2, 12);
    ctx.lineWidth = 1;
    for (let t = 0; t <= T; t += W) {
      const x = Math.round(X(t)) + 0.5;
      ctx.strokeStyle = c.grid; ctx.beginPath(); ctx.moveTo(x, 24); ctx.lineTo(x, H * 3); ctx.stroke();
      s.text(String(t), x, H * 3 + 14, { color: c.ink2, size: 12, align: t === T ? 'right' : 'center' });
    }
    s.text('time (s), window edges marked', (L + R) / 2, s.h - 4, { color: c.ink2, align: 'center', size: 12.5 });
    lanes.forEach(([name, res], i) => {
      const y0 = i * H, base = y0 + H - 34, Y = (v) => base - ((base - y0 - 26) * v) / top, ok = res.filter((r) => r.ok).length, w = worst(res);
      s.text(name, L, y0 + 15, { weight: 650, size: 14 });
      s.text(`${s.w < 560 ? '' : 'admitted '}${ok} of ${res.length}, worst 10 s: ${w}`, R, y0 + 15, { align: 'right', size: 13, color: w > N ? c.c2 : c.ink2, weight: w > N ? 650 : 400 });
      const pts = rolling(res);
      ctx.beginPath(); ctx.moveTo(X(0), base); pts.forEach(([t, v]) => ctx.lineTo(X(t), Y(v))); ctx.lineTo(X(T), base); ctx.closePath();
      ctx.globalAlpha = 0.16; ctx.fillStyle = c.accent; ctx.fill(); ctx.globalAlpha = 1;
      ctx.beginPath(); pts.forEach(([t, v], j) => (j ? ctx.lineTo(X(t), Y(v)) : ctx.moveTo(X(t), Y(v)))); ctx.strokeStyle = c.accent; ctx.lineWidth = 1.8; ctx.stroke();
      ctx.setLineDash([5, 4]); ctx.strokeStyle = c.ink2; ctx.lineWidth = 1.3; ctx.beginPath(); ctx.moveTo(L, Y(N)); ctx.lineTo(R, Y(N)); ctx.stroke(); ctx.setLineDash([]);
      s.text(String(N), L - 5, Y(N), { align: 'right', base: 'middle', size: 12, color: c.ink2 });
      s.text('0', L - 5, base, { align: 'right', base: 'middle', size: 12, color: c.ink2 });
      ctx.strokeStyle = c.line2; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(L, base + 0.5); ctx.lineTo(R, base + 0.5); ctx.stroke();
      ctx.lineWidth = 1.6;
      res.forEach((r) => { ctx.strokeStyle = r.ok ? c.c1 : c.c2; ctx.beginPath(); ctx.moveTo(X(r.t), base + (r.ok ? 3 : 14)); ctx.lineTo(X(r.t), base + (r.ok ? 12 : 23)); ctx.stroke(); });
    });
  });
}
