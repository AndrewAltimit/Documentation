// A single FIFO output port simulated packet by packet with Lindley's recursion,
// W[k] = max(0, W[k-1] + S[k-1] - A[k]), next to the Kingman estimate.
// Service times are exponential (c_s = 1), mean 1. Inter-arrival times: Erlang-4
// (c_a^2 = 1/4), exponential (1), or two-phase hyperexponential (4).
const CA2 = { smooth: 0.25, poisson: 1, bursty: 4 };
const N = 200000, SHOW = 600;

export function simulate(rho, kind, rng) {
  const exp = (m) => -Math.log(1 - rng()) * m, m = 1 / rho;
  const p1 = 0.5 * (1 + Math.sqrt((4 - 1) / (4 + 1)));                          // balanced means, c^2 = 4
  const gap = kind === 'poisson' ? () => exp(m)
    : kind === 'smooth' ? () => exp(m / 4) + exp(m / 4) + exp(m / 4) + exp(m / 4)
      : () => (rng() < p1 ? exp(m / (2 * p1)) : exp(m / (2 * (1 - p1))));
  let w = 0, sum = 0, t = 0, s = 0;
  const trace = [], all = new Float64Array(N);
  for (let k = 0; k < N; k++) {
    const a = gap();
    w = Math.max(0, w + s - a); s = exp(1); t += a;
    sum += w; all[k] = w;
    if (t < SHOW) trace.push([t, 0], [t, w]);
  }
  all.sort();
  return { trace, mean: sum / N, p99: all[Math.floor(0.99 * N)] };
}

export default function (lab) {
  const [l, r] = lab.row(2);
  const g = lab.canvas({ parent: l, aspect: 0.8, minHeight: 260, maxHeight: 340, label: 'Waiting time of each arriving packet over time' });
  const s = lab.canvas({ parent: r, aspect: 0.8, minHeight: 260, maxHeight: 340, label: 'Mean waiting time against utilization for three arrival patterns' });
  const rho = lab.slider({ label: 'Utilization', min: 0.1, max: 0.96, step: 0.01, value: 0.8, format: (v) => `${Math.round(v * 100)}%`, onInput: run });
  const kind = lab.select({ label: 'Arrivals', options: [['smooth', 'Paced (c² = 0.25)'], ['poisson', 'Poisson (c² = 1)'], ['bursty', 'Bursty (c² = 4)']], value: 'poisson', onChange: run });
  const o1 = lab.readout('Mean wait, simulated'), o2 = lab.readout('Kingman estimate'), o3 = lab.readout('99th percentile');
  lab.legend([['c1', 'Paced'], ['c2', 'Poisson'], ['c3', 'Bursty']]);
  const king = (x, ca2) => (x / (1 - x)) * ((ca2 + 1) / 2);
  let res;
  function run() { res = simulate(rho.value, kind.value, lab.rng(11)); }
  run();
  lab.draw(() => {
    const c = lab.colors, col = { smooth: c.c1, poisson: c.c2, bursty: c.c3 }, here = col[kind.value];
    g.clear();
    const top = Math.max(20, ...res.trace.map((q) => q[1])) * 1.05;
    const p = g.plot({ x: [0, SHOW], y: [0, top], xlabel: 'time (packet times)', ylabel: 'wait of each packet (packet times)' });
    p.line(res.trace, { color: here, width: 1 });
    p.hline(res.mean, { color: c.ink, label: 'mean' });
    s.clear();
    const q = s.plot({ x: [0, 1], y: [0, 40], xlabel: 'utilization', ylabel: 'mean wait (packet times)', xfmt: (v) => `${Math.round(v * 100)}%`, xticks: [0, 0.25, 0.5, 0.75, 1] });
    Object.entries(CA2).forEach(([k, v]) => q.line((x) => (x < 0.999 ? king(x, v) : NaN), { color: col[k], width: k === kind.value ? 3 : 1.5 }));
    q.points([[rho.value, Math.min(res.mean, 40)]], { color: here, r: 6 });
    s.text('dot: simulated', q.box.x + 10, q.box.y + 16, { color: c.ink2 });
    s.text('lines: Kingman', q.box.x + 10, q.box.y + 34, { color: c.ink2 });
    o1(`${lab.fmt(res.mean)} packets`); o2(`${lab.fmt(king(rho.value, CA2[kind.value]))} packets`); o3(`${lab.fmt(res.p99)} packets`);
  });
}
