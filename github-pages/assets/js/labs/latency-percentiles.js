// Latency as a two-part log-normal mixture: most calls are fast (median 20 ms), a small share is slow (median 200 ms).
// Everything is computed from the exact CDF, not sampled. A request that fans out to n independent calls and waits for
// all of them has CDF F(x)^n. The right panel pools eight equally loaded servers, one of them degraded.
const FAST = [Math.log(20), 0.35], SLOW = [Math.log(200), 0.4], OK_SHARE = 0.005, SERVERS = 8;

const phi = (z) => {                                          // normal CDF, Abramowitz and Stegun 26.2.17
  const t = 1 / (1 + 0.2316419 * Math.abs(z));
  const p = 0.3989422804 * Math.exp((-z * z) / 2) * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  return z > 0 ? 1 - p : p;
};
const F = (x, s) => (1 - s) * phi((Math.log(x) - FAST[0]) / FAST[1]) + s * phi((Math.log(x) - SLOW[0]) / SLOW[1]);
/** Quantile q of the slowest of n calls, by bisection on log x. */
export function quantile(q, s, n = 1) {
  const target = q ** (1 / n);
  let lo = 0, hi = Math.log(1e5);
  for (let i = 0; i < 60; i++) { const m = (lo + hi) / 2; if (F(Math.exp(m), s) < target) lo = m; else hi = m; }
  return Math.exp((lo + hi) / 2);
}
export const mean = (s) => (1 - s) * Math.exp(FAST[0] + FAST[1] ** 2 / 2) + s * Math.exp(SLOW[0] + SLOW[1] ** 2 / 2);
export function fleet(bad) {
  const p99s = Array.from({ length: SERVERS }, (_, i) => quantile(0.99, i === SERVERS - 1 ? bad : OK_SHARE));
  return { p99s, average: p99s.reduce((a, b) => a + b, 0) / SERVERS, actual: quantile(0.99, (OK_SHARE * (SERVERS - 1) + bad) / SERVERS) };
}
const ms = (x) => `${x < 100 ? x.toFixed(0) : Math.round(x / 5) * 5} ms`;

export default function (lab) {
  const [l, r] = lab.row(2);
  const a = lab.canvas({ parent: l, aspect: 0.85, minHeight: 290, maxHeight: 370, label: 'Distribution of the latency of one call and of a request that waits for many calls' });
  const b = lab.canvas({ parent: r, aspect: 0.85, minHeight: 290, maxHeight: 370, label: 'p99 of eight servers, the average of those values, and the p99 of all requests together' });
  const share = lab.slider({ label: 'Slow calls', min: 0, max: 0.1, step: 0.001, value: 0.02, format: (v) => `${(v * 100).toFixed(1)}%` });
  const fan = lab.slider({ label: 'Calls each request waits for', min: 0, max: 7, step: 1, value: 5, format: (v) => String(2 ** v) });
  const bad = lab.slider({ label: 'Slow calls on server 8', min: 0.005, max: 0.5, step: 0.005, value: 0.3, format: (v) => `${(v * 100).toFixed(1)}%` });
  const out = [lab.readout('One call: mean'), lab.readout('p50'), lab.readout('p99'), lab.readout('Request: p50'), lab.readout('hits a slow call')];

  lab.draw(() => {
    const c = lab.colors, s = share.value, n = 2 ** fan.value;
    a.clear();
    const density = (k) => (x) => (F(x * 1.02, s) ** k - F(x / 1.02, s) ** k) / (2 * Math.log(1.02));   // per unit of ln x
    const one = density(1), many = density(n);
    let top = 0;
    for (let i = 0; i <= 200; i++) { const x = 5 * 200 ** (i / 200); top = Math.max(top, one(x), many(x)); }
    const p = a.plot({ x: [5, 1000], y: [0, top * 1.32], log: 'x', xlabel: 'latency (ms, log scale)', ylabel: 'share of calls or requests', xticks: [5, 10, 20, 50, 100, 200, 500, 1000].filter((v) => a.w > 330 || ![5, 20, 200].includes(v)), xfmt: String, yticks: [] });
    p.area(one, { color: c.c1 }); p.line(one, { color: c.c1 });
    if (n > 1) p.line(many, { color: c.c2, width: 2.5 });
    const marks = [['p50', quantile(0.5, s)], ['mean', mean(s)], ['p99', quantile(0.99, s)]];
    marks.forEach(([t, x], i) => {
      p.vline(x, { color: c.ink2 });
      const y = p.box.y + 12 + 15 * (i % 3);
      a.text(t, p.X(x) + (i ? 4 : -4), y, { size: 12, color: c.ink, align: i ? 'left' : 'right' });
    });
    const q50 = quantile(0.5, s, n);

    b.clear();
    const f = fleet(bad.value), hi = Math.max(...f.p99s) * 1.2;
    const g = b.plot({ x: [0.3, 8.7], y: [0, hi], xlabel: 'server', ylabel: 'p99 latency (ms)', xticks: [1, 2, 3, 4, 5, 6, 7, 8], xfmt: String });
    const bw = Math.min(26, (g.X(2) - g.X(1)) * 0.62);
    f.p99s.forEach((v, i) => { b.ctx.fillStyle = c.c1; b.ctx.globalAlpha = 0.75; b.ctx.fillRect(g.X(i + 1) - bw / 2, g.Y(v), bw, g.Y(0) - g.Y(v)); });
    b.ctx.globalAlpha = 1;
    [[f.average, c.c2], [f.actual, c.c3]].forEach(([v, col]) => g.line([[0.3, v], [8.7, v]], { color: col, width: 2.5 }));
    const close = Math.abs(g.Y(f.average) - g.Y(f.actual)) < 34;
    const upper = f.actual >= f.average;
    const tag = (t, y) => {
      b.font(13, 650);
      b.ctx.fillStyle = c.bg; b.ctx.globalAlpha = 0.85; b.ctx.fillRect(g.box.x + 3, y - 12, b.ctx.measureText(t).width + 6, 16); b.ctx.globalAlpha = 1;
      b.text(t, g.box.x + 6, y, { size: 13, weight: 650 });
    };
    tag(`all requests: ${ms(f.actual)}`, g.Y(f.actual) + (close && !upper ? 16 : -6));
    tag(`average of p99s: ${ms(f.average)}`, g.Y(f.average) + (close && upper ? 16 : -6));
    out[0](ms(mean(s))); out[1](ms(quantile(0.5, s))); out[2](ms(quantile(0.99, s))); out[3](ms(q50));
    out[4](`${((1 - (1 - s) ** n) * 100).toFixed(0)}%`);
  });
  lab.legend([['c1', 'One call, or one server'], ['c2', 'Left: a request that waits for all its calls. Right: average of p99s'], ['c3', 'True p99 of the fleet']]);
}
