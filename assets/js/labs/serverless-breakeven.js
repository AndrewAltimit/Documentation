// Monthly compute cost of one request-driven service on Lambda, Fargate and EC2.
// AWS price list, US East (N. Virginia), arm64, on demand, December 2026. No free tier,
// load balancer, API Gateway, storage or data transfer.
const MONTH_H = 730, MONTH_S = MONTH_H * 3600;
const GBS = [[7.5e9, 0.0000133334], [18.75e9, 0.0000120001], [Infinity, 0.0000106667]]; // tier ceiling, USD per GB-s
const REQ = 0.2e-6;
const FARGATE = { vcpu: 1, hour: 0.03238 + 2 * 0.00356 };   // 1 vCPU, 2 GB task
const EC2 = { vcpu: 2, hour: 0.07976 };                      // c8g.large, 2 vCPU, 4 GiB
const TARGET = 0.6;                                          // CPU headroom kept at peak

const lambdaCost = (rps, sec, gb) => {
  let left = rps * MONTH_S * sec * gb, cost = rps * MONTH_S * REQ, floor = 0;
  for (const [top, price] of GBS) { const q = Math.min(left, top - floor); cost += q * price; left -= q; floor = top; if (left <= 0) break; }
  return cost;
};
// Fixed fleet: enough CPU for the peak at 60% utilization, and never fewer than two for availability.
const fleet = (rps, cpuSec, peak, unit) => Math.max(2, Math.ceil((rps * peak * cpuSec) / (unit.vcpu * TARGET) - 1e-9));
const fleetCost = (rps, cpuSec, peak, unit) => fleet(rps, cpuSec, peak, unit) * unit.hour * MONTH_H;

const ms = (x) => (x >= 1000 ? `${(x / 1000).toFixed(1)} s` : `${Math.round(x)} ms`);
const usd = (v) => v >= 1e6 ? `$${v / 1e6}M` : `$${v >= 1000 ? `${+(v / 1000).toPrecision(3)}k` : +v.toPrecision(3)}`;

export default function (lab) {
  const s = lab.canvas({ aspect: 0.52, minHeight: 320, label: 'Log-log plot of monthly compute cost against average requests per second for Lambda, Fargate and EC2' });
  const dur = lab.slider({ label: 'Request duration', min: 1, max: 3.7, step: 0.05, value: 2, format: (v) => ms(10 ** v) });
  const cpu = lab.slider({ label: 'Share of duration on CPU', min: 5, max: 100, step: 5, value: 10, format: (v) => `${v}%` });
  const mem = lab.slider({ label: 'Lambda memory', min: 0, max: 5, step: 1, value: 2, format: (v) => `${128 * 2 ** v} MB` });
  const peak = lab.slider({ label: 'Peak / average traffic', min: 1, max: 20, step: 1, value: 3, format: (v) => `${v}x` });
  lab.legend([['c1', 'Lambda'], ['c2', 'Fargate (1 vCPU, 2 GB tasks)'], ['c3', 'EC2 (c8g.large)']]);
  const beF = lab.readout('Lambda = Fargate at');
  const beE = lab.readout('Lambda = EC2 at');
  const per = lab.readout('Lambda per million requests');
  const lo = 0.01, hi = 10000;

  lab.draw(() => {
    const c = lab.colors;
    const sec = 10 ** dur.value / 1000, gb = (128 * 2 ** mem.value) / 1024, cs = (sec * cpu.value) / 100;
    const L = (r) => lambdaCost(r, sec, gb);
    const F = (r) => fleetCost(r, cs, peak.value, FARGATE);
    const E = (r) => fleetCost(r, cs, peak.value, EC2);
    // Lowest rate above which Lambda stays dearer than the fleet (the fleet cost is a staircase).
    const cross = (G) => { let last = null; for (let i = 6000; i >= 0; i--) { const r = lo * (hi / lo) ** (i / 6000); if (L(r) <= G(r)) break; last = r; } return last; };
    s.clear();
    const p = s.plot({ x: [lo, hi], y: [0.1, 1e6], log: 'xy', xlabel: 'average requests per second', ylabel: 'USD per month (compute only)', yfmt: usd, xfmt: (v) => (v >= 1000 ? `${v / 1000}k` : String(+v.toPrecision(2))) });
    p.line(E, { color: c.c3 }); p.line(F, { color: c.c2 }); p.line(L, { color: c.c1, width: 3 });
    const f = cross(F), e = cross(E);
    if (f) { p.vline(f); p.points([[f, L(f)]], { color: c.c2, r: 6 }); }
    if (e) p.points([[e, L(e)]], { color: c.c3, r: 6 });
    const say = (r) => (r === null ? 'none, Lambda cheaper' : `${+r.toPrecision(2)} req/s`);
    beF(say(f)); beE(say(e));
    per(`$${(1e6 * (sec * gb * GBS[0][1] + REQ)).toFixed(2)}`);
  });
}
