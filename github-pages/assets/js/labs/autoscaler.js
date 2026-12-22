// The HorizontalPodAutoscaler control loop on a CPU utilisation target, following
// pkg/controller/podautoscaler: sync every 15 s, 10% tolerance, unready Pods count
// as 0% on the way up, the default scale-up policy max(+100%, +4 Pods) per 15 s,
// and scale-down to the highest recommendation inside the stabilisation window.
const SYNC = 15, MIN = 2, MAX = 40, CAP = 100, LIMIT = 2; // one Pod: 100 req/s at 100% of its request, limit = 2x request
const END = 3600;

export function loads(rand = Math.random) {
  const noise = Array.from({ length: 241 }, () => rand() - 0.5);
  const bump = (t, a, b, e) => Math.min(Math.max((t - a) / e, 0), 1) * Math.min(Math.max((b - t) / e, 0), 1);
  return {
    spike: (t) => 300 + 900 * bump(t, 600, 1500, 30),
    wave: (t) => 700 - 500 * Math.cos((2 * Math.PI * t) / 1800),
    bursts: (t) => 300 + 600 * bump(t % 480, 120, 270, 15),
    noisy: (t) => 600 * (1 + 0.9 * noise[Math.min(Math.floor(t / 30), 240)]),
  };
}

export function simulate({ load, target, window, startup, tol = 0.1 }) {
  let pods = Array.from({ length: Math.min(MAX, Math.max(MIN, Math.ceil(load(0) / (CAP * target)))) }, () => -1); // readiness times
  const recs = [[-SYNC, pods.length]];
  const out = [];
  let used = 0, n = 0, changes = 0, podSeconds = 0, overloaded = 0;
  for (let t = 0; t <= END; t++) {
    const ready = pods.filter((r) => r <= t).length;
    const util = load(t) / (CAP * Math.max(ready, 1)); // demand per ready Pod, relative to its request
    used += Math.min(util, LIMIT); n++;               // measured usage saturates at the limit
    podSeconds += pods.length;
    if (util > LIMIT * 0.999) overloaded++;
    out.push({ t, spec: pods.length, ready, util });
    if (t % SYNC || !t) continue;
    const avg = used / n; used = n = 0;                // metrics-server window: the last 15 s
    const cur = pods.length;
    let count = pods.filter((r) => r + SYNC <= t || r < 0).length; // a Pod counts once it has a full window of samples
    let ratio = avg / target;
    if (ratio > 1 && count < cur) { ratio = Math.max(1, (ratio * count) / cur); count = cur; }
    const raw = Math.abs(ratio - 1) <= tol + 1e-9 ? cur : Math.ceil(ratio * count - 1e-9);
    recs.push([t, raw]);
    const highest = Math.max(raw, ...recs.filter(([a]) => a > t - window).map(([, r]) => r));
    let want = cur < raw ? raw : Math.min(cur, highest);
    want = Math.min(want, Math.max(cur * 2, cur + 4)); // scale-up rate limit; down is limited to 100% per 15 s
    want = Math.min(MAX, Math.max(MIN, want));
    if (want !== cur) changes++;
    if (want > cur) for (let i = cur; i < want; i++) pods.push(t + startup);
    else pods = pods.sort((a, b) => a - b).slice(0, want); // not-ready Pods go first
  }
  return { out, changes, podHours: podSeconds / 3600, overloaded };
}

export default function (lab) {
  const curves = loads(lab.rng(7));
  const s = lab.canvas({ height: 480, label: 'Replicas chosen by the autoscaler against the number the load needs, with CPU utilisation below' });
  const kind = lab.select({ label: 'Load', value: 'bursts', options: [['spike', 'One spike'], ['bursts', 'Repeated bursts'], ['wave', 'Slow wave'], ['noisy', 'Noisy but steady']] });
  const target = lab.slider({ label: 'Target utilisation', min: 30, max: 95, step: 5, value: 60, format: (v) => `${v}%` });
  const win = lab.slider({ label: 'Scale-down window', min: 0, max: 600, step: 15, value: 300, format: (v) => `${v} s` });
  const start = lab.slider({ label: 'Pod start-up time', min: 0, max: 240, step: 5, value: 45, format: (v) => `${v} s` });
  lab.legend([['c1', 'Replicas requested'], ['c3', 'Replicas Ready'], ['c2', 'Replicas the load needs at the target']]);
  const changes = lab.readout('Scaling actions');
  const cost = lab.readout('Pod-hours used');
  const over = lab.readout('Time overloaded');

  lab.draw(() => {
    const c = lab.colors, tg = target.value / 100, load = curves[kind.value];
    const r = simulate({ load, target: tg, window: win.value, startup: start.value });
    s.clear();
    const need = r.out.map((o) => [o.t / 60, load(o.t) / (CAP * tg)]);
    const step = (key) => r.out.map((o) => [o.t / 60, o[key]]);
    const top = Math.max(...need.map((p) => p[1]), ...r.out.map((o) => o.spec)) * 1.12;
    const split = Math.round(s.h * 0.56);
    const p = s.plot({ x: [0, 60], y: [0, top], ylabel: 'Pods', box: { x: 0, y: 0, w: s.w, h: split } });
    p.area(need, { color: c.c2, alpha: 0.22 });
    p.line(need, { color: c.c2, width: 1.4 });
    p.line(step('spec'), { color: c.c1, width: 2.4 });
    p.line(step('ready'), { color: c.c3, width: 1.8, dash: [5, 4] });
    const u = s.plot({ x: [0, 60], y: [0, 250], yticks: [0, 50, 100, 150, 200], xlabel: 'time (minutes)', ylabel: 'CPU demanded per Ready Pod (% of request)', box: { x: 0, y: split, w: s.w, h: s.h - split } });
    u.line(r.out.map((o) => [o.t / 60, 100 * o.util]), { color: c.c4, width: 1.8 });
    u.hline(target.value, { label: `target ${target.value}%` });
    u.hline(200, { color: c.c2, label: 'CPU limit: requests queue' });
    changes(r.changes);
    cost(r.podHours.toFixed(1));
    over(`${r.overloaded} s of 60 min`);
  });
}
