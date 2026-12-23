// c servers, Poisson arrivals, exponential service (mean 1). Two ways to organise them:
//   shared:   one queue feeding all servers (M/M/c)
//   separate: each arrival is sent to a random server with its own queue (c copies of M/M/1)
// Both are simulated customer by customer and compared with the exact formulas.
const N = 120000, WARM = 5000;

/** Erlang C: probability that an arrival has to wait, by the stable Erlang B recursion. */
export function erlangC(c, a) {
  let b = 1;
  for (let k = 1; k <= c; k++) b = (a * b) / (k + a * b);
  const rho = a / c;
  return b / (1 - rho * (1 - b));
}
/** Mean time in system, in service times. */
export const meanT = (c, rho) => 1 + erlangC(c, c * rho) / (c * (1 - rho));
/** P(T > t) for M/M/c. */
export function tail(c, rho, t) {
  const a = c * rho, pw = erlangC(c, a), d = c - a - 1;
  const extra = Math.abs(d) < 1e-6 ? t : (1 - Math.exp(-d * t)) / d;
  return Math.exp(-t) * (1 + pw * extra);
}
export function quantile(c, rho, q) {
  let lo = 0, hi = 1;
  while (tail(c, rho, hi) > 1 - q) hi *= 2;
  for (let i = 0; i < 60; i++) { const m = (lo + hi) / 2; if (tail(c, rho, m) > 1 - q) lo = m; else hi = m; }
  return hi;
}
export function simulate(c, rho, rand) {
  const exp = (m) => -Math.log(1 - rand()) * m;
  const shared = new Float64Array(c), own = new Float64Array(c);   // time at which each server becomes free
  const A = new Float64Array(N), B = new Float64Array(N);
  let t = 0;
  for (let i = -WARM; i < N; i++) {
    t += exp(1 / (c * rho));
    const s = exp(1);
    let j = 0;
    for (let k = 1; k < c; k++) if (shared[k] < shared[j]) j = k;
    shared[j] = Math.max(t, shared[j]) + s;
    const m = Math.floor(rand() * c);
    own[m] = Math.max(t, own[m]) + s;
    if (i >= 0) { A[i] = shared[j] - t; B[i] = own[m] - t; }
  }
  A.sort(); B.sort();
  return [A, B];
}
const avg = (v) => v.reduce((x, y) => x + y, 0) / v.length;

export default function (lab) {
  const [a, b] = lab.row(2);
  const g = lab.canvas({ parent: a, aspect: 0.88, maxHeight: 390, label: 'Mean response time against utilization, for separate queues and one shared queue' });
  const h = lab.canvas({ parent: b, aspect: 0.88, maxHeight: 390, label: 'Fraction of requests slower than a given time, log scale' });
  let seed = 1, key = '', sim = null, inv = null;
  const rho = lab.slider({ label: 'Utilization', min: 0.1, max: 0.97, step: 0.01, value: 0.8, format: (v) => `${Math.round(100 * v)}%` });
  const srv = lab.slider({ label: 'Servers', min: 1, max: 16, step: 1, value: 4 });
  lab.button('New random run', () => { seed++; });
  lab.legend([['c2', 'A queue for each server'], ['c1', 'One shared queue'], ['ink3', 'Lines: exact. Dots: simulated']]);
  const r1 = lab.readout('Mean, separate'), r2 = lab.readout('Mean, shared'), r3 = lab.readout('p99, separate'), r4 = lab.readout('p99, shared'), r5 = lab.readout('Must wait, shared');
  const set = (x) => { if (inv) rho.value = lab.clamp(inv(x), 0.1, 0.97); };
  g.pointer({ onDown: set, onMove: set });

  lab.draw(() => {
    const c = lab.colors, r = rho.value, n = srv.value;
    const id = `${r} ${n} ${seed}`;
    if (id !== key) { sim = simulate(n, r, lab.rng(seed * 7919 + n)); key = id; }
    g.clear();
    const p = g.plot({ x: [0, 1], y: [0, 20], xlabel: 'utilization', ylabel: 'mean response time (service times)', xticks: 5, xfmt: (v) => `${Math.round(100 * v)}%` });
    inv = p.invX;
    p.line((x) => (x > 0 && x < 1 ? 1 / (1 - x) : NaN), { color: c.c2, width: 2.5 });
    p.line((x) => (x > 0 && x < 1 ? meanT(n, x) : NaN), { color: c.c1, width: 2.5 });
    p.hline(1);
    p.vline(r);
    p.points([[r, avg(sim[1])]], { color: c.c2, r: 6 }); p.points([[r, avg(sim[0])]], { color: c.c1, r: 6 });

    h.clear();
    const q1 = quantile(1, r, 0.99), T = lab.clamp(q1 * 1.15, 8, 160);
    // For M/M/1 at load r the time in system is exponential with rate 1 - r; tail(1, r, t) gives that.
    const o = h.plot({ x: [0, T], y: [1e-3, 1], log: 'y', xlabel: 'response time t (service times)', ylabel: 'fraction slower than t', yfmt: (v) => (v >= 0.99 ? '100%' : `${+(100 * v).toPrecision(1)}%`) });
    o.hline(0.01, { label: 'p99' });
    o.line((t) => tail(1, r, t), { color: c.c2 });
    o.line((t) => tail(n, r, t), { color: c.c1 });
    [[sim[1], c.c2], [sim[0], c.c1]].forEach(([v, col]) => {
      const pts = [0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002].map((f) => [v[Math.floor(N * (1 - f))], f]);
      o.points(pts.filter(([t]) => t <= T), { color: col, r: 4 });
    });
    const f = (v) => v.toFixed(v < 10 ? 2 : 1);
    r1(`${f(1 / (1 - r))} (sim ${f(avg(sim[1]))})`); r2(`${f(meanT(n, r))} (sim ${f(avg(sim[0]))})`);
    r3(f(q1)); r4(f(quantile(n, r, 0.99))); r5(`${Math.round(100 * erlangC(n, n * r))}%`);
  });
}
