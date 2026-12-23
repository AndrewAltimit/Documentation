// The HorizontalPodAutoscaler control loop, following replica_calculator.go for a CPU utilization target:
//   every 15 s: ratio = average utilization of ready pods / target; skip if within 10%;
//   when scaling up with pods that are not ready, count those pods at 0% and recompute;
//   desired = ceil(ratio * pods), limited to max(+100%, +4 pods) per 15 s going up,
//   and to the highest recommendation inside the stabilization window going down.
// Simplifications: usage is averaged over the previous 15 s, new pods are all ready after the same delay,
// and a pod can burst to 160% of its request before requests start to be turned away.
const REQ = 0.5, BURST = 1.6, MIN = 2, MAX = 40, END = 1800, SYNC = 15;
const LOADS = {
  step: (t) => (t > 180 && t < 1080 ? 8 : 1.5),
  spikes: (t) => (t > 180 && t < 1260 && (t - 180) % 240 < 90 ? 6 : 1.5),
  wave: (t) => 4.5 - 3.5 * Math.cos((2 * Math.PI * t) / 900),
};
export function run(load, target, delay, windowS) {
  let want = Math.max(MIN, Math.ceil(load(0) / REQ / target)), acc = 0, dropped = 0, total = 0, cost = 0, changes = 0;
  let pods = Array.from({ length: want }, () => -1e9); // creation times
  const rec = [], out = [];
  for (let t = 0; t <= END; t++) {
    const need = load(t), ready = pods.filter((b) => t - b >= delay).length;
    const util = need / (ready * REQ), used = Math.min(util, BURST);
    acc += used; total += need; dropped += Math.max(0, need - ready * REQ * BURST); cost += pods.length;
    if (t && t % SYNC === 0) {
      const ratio = acc / SYNC / target; acc = 0;
      // a pod whose latest sample predates its becoming ready is still set aside, as in the real controller
      const n = pods.length, seen = pods.filter((b) => t - b >= delay + SYNC).length;
      let d = n;
      if (ratio > 1 && seen < n) { const r2 = (ratio * seen) / n; if (r2 > 1.1) d = Math.ceil(r2 * n - 1e-9); }
      else if (Math.abs(ratio - 1) > 0.1) d = Math.ceil(ratio * seen - 1e-9);
      d = Math.min(MAX, Math.max(MIN, d));
      rec.push([t, d]);
      if (d < n) d = Math.min(n, Math.max(...rec.filter((r) => t - r[0] <= windowS).map((r) => r[1])));
      d = Math.min(d, Math.max(2 * n, n + 4));
      if (d !== n) changes++;
      while (pods.length < d) pods.push(t);
      if (pods.length > d) pods = pods.slice(0, d); // newest (not ready) go first
    }
    out.push([t / 60, pods.length, pods.filter((b) => t - b >= delay).length, need / REQ / target, 100 * util]);
  }
  return { out, dropped: dropped / total, cost: cost / 60, changes, peak: Math.max(...out.map((o) => o[1])) };
}

export default function (lab) {
  const s = lab.canvas({ aspect: 0.36, minHeight: 250, maxHeight: 310, label: 'Replicas requested, replicas ready and replicas needed, over 30 minutes' });
  const u = lab.canvas({ aspect: 0.24, minHeight: 170, maxHeight: 200, label: 'CPU utilization per ready pod, over 30 minutes' });
  const load = lab.select({ label: 'Load', options: [['step', 'Step'], ['spikes', 'Repeated spikes'], ['wave', 'Slow wave']] });
  const target = lab.slider({ label: 'CPU target', min: 30, max: 95, step: 5, value: 60, format: (v) => `${v}% of request` });
  const delay = lab.slider({ label: 'Pod start to Ready', min: 5, max: 240, step: 5, value: 60, format: (v) => `${v} s` });
  const win = lab.slider({ label: 'Scale-down window', min: 0, max: 600, step: 30, value: 300, format: (v) => `${v} s` });
  lab.legend([['c1', 'Ready pods'], ['c2', 'Pods requested by the HPA'], ['c3', 'Pods needed to sit exactly at the target']]);
  const drop = lab.readout('Load turned away'), cost = lab.readout('Pod-minutes'), ch = lab.readout('Scaling actions'), peak = lab.readout('Peak replicas');
  lab.draw(() => {
    const c = lab.colors, r = run(LOADS[load.value], target.value / 100, delay.value, win.value), col = (j) => r.out.map((o) => [o[0], o[j]]);
    s.clear();
    const p = s.plot({ x: [0, 30], y: [0, Math.max(10, r.peak * 1.1)], xlabel: 'time (min)', ylabel: 'pods' });
    p.area(col(2), { color: c.c1 });
    p.line(col(3), { color: c.c3, dash: [6, 4] });
    p.line(col(1), { color: c.c2 });
    p.line(col(2), { color: c.c1, width: 2.5 });
    u.clear();
    const q = u.plot({ x: [0, 30], y: [0, 300], yticks: [0, 100, 200, 300], xlabel: 'time (min)', ylabel: 'CPU demand per ready pod (% of request)' });
    q.hline(target.value, { label: 'target' });
    q.hline(BURST * 100, { color: c.c8, label: 'saturated: requests turned away' });
    q.line(col(4), { color: c.c1 });
    drop(`${(100 * r.dropped).toFixed(1)}%`); cost(Math.round(r.cost)); ch(r.changes); peak(r.peak);
  });
}
