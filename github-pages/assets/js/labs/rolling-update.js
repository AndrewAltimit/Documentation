// A Deployment rolling update, driven by the two rules in the real controller
// (pkg/controller/deployment/rolling.go): scale the new ReplicaSet up to
// replicas + maxSurge, then scale the old one down as far as availability and
// not-yet-available new Pods allow. The controller counts Pods as "available";
// the lab also tracks which Pods can really serve.
const GRACE = 5; // seconds a stopped Pod takes to exit

export function rollout({ replicas, surge, unavail, ready, serve }) {
  if (surge === 0 && unavail === 0) unavail = 1; // the API rejects 0/0
  const minAvail = replicas - unavail;
  const old = Array.from({ length: replicas }, () => ({ from: -1e9, serve: -1e9, end: Infinity }));
  const fresh = [];
  let t = 0, done = Infinity, steps = 0;
  for (let guard = 0; guard < 500; guard++) {
    for (let changed = true; changed;) { // reconcile until nothing changes at time t
      changed = false;
      const oldLive = old.filter((p) => p.end === Infinity);
      const room = Math.min(replicas + surge - oldLive.length - fresh.length, replicas - fresh.length);
      if (room > 0) {
        for (let i = 0; i < room; i++) fresh.push({ from: t, ready: t + ready, serve: t + serve, end: Infinity });
        changed = true; steps++;
        continue;
      }
      const freshOk = fresh.filter((p) => p.ready <= t).length;
      const guardDown = oldLive.length + fresh.length - minAvail - (fresh.length - freshOk);
      const down = Math.min(guardDown, oldLive.length + freshOk - minAvail, oldLive.length);
      if (down > 0) {
        oldLive.slice(-down).forEach((p) => { p.end = t; });
        changed = true; steps++;
      }
    }
    if (fresh.length === replicas && fresh.every((p) => p.ready <= t) && old.every((p) => p.end < Infinity)) { done = t; break; }
    const next = Math.min(...fresh.filter((p) => p.ready > t).map((p) => p.ready));
    if (!Number.isFinite(next)) break; // stalled: nothing left to wait for
    t = next;
  }
  return { old, fresh, done, minAvail, steps };
}
/** Pods able to answer requests at time t. */
export const serving = (r, t) => r.old.filter((p) => t < p.end).length + r.fresh.filter((p) => p.serve <= t).length;

export default function (lab) {
  const N = 10;
  const s = lab.canvas({ height: 520, label: 'Timeline of old and new Pods during a rolling update, with the number of serving Pods below' });
  const surge = lab.slider({ label: 'maxSurge', min: 0, max: N, step: 1, value: 3, onInput: (v) => { if (!v && !unavail.value) unavail.value = 1; } });
  const unavail = lab.slider({ label: 'maxUnavailable', min: 0, max: N, step: 1, value: 2, onInput: (v) => { if (!v && !surge.value) surge.value = 1; } });
  const delay = lab.slider({ label: 'Start-up time', min: 2, max: 60, step: 1, value: 20, format: (v) => `${v} s` });
  const mode = lab.select({ label: 'New version', value: 'good', options: [
    ['good', 'Works, has a readiness probe'],
    ['bad', 'Bad image: never becomes Ready'],
    ['noprobe', 'Works, but no readiness probe'],
    ['broken', 'Starts but cannot serve, no probe'],
  ] });
  lab.legend([['c1', 'Old version, serving'], ['c3', 'New version, serving'], ['c2', 'New version, not serving']]);
  const took = lab.readout('Rollout');
  const low = lab.readout('Fewest Pods serving');
  const peak = lab.readout('Most Pods at once, terminating included');
  let hover = null;
  s.pointer({ onHover: (x) => { hover = x; }, onDown: (x) => { hover = x; }, onMove: (x) => { hover = x; }, onLeave: () => { hover = null; } });

  lab.draw(() => {
    const c = lab.colors, D = delay.value, m = mode.value;
    const r = rollout({
      replicas: N, surge: surge.value, unavail: unavail.value,
      ready: m === 'good' ? D : m === 'bad' ? Infinity : 1, // without a probe a Pod is Ready once its container runs
      serve: m === 'good' || m === 'noprobe' ? D : Infinity,
    });
    const lastServe = Math.max(...r.fresh.map((p) => p.serve).filter(Number.isFinite), 0);
    const T = Math.max(Number.isFinite(r.done) ? r.done : 0, lastServe, 12) * 1.12 + GRACE;
    const T0 = -0.06 * T;
    s.clear();
    const rows = N + r.fresh.length, top = 24, rowH = Math.min(14, 268 / rows);
    const q = s.plot({ x: [T0, T], y: [0, N + Math.max(surge.value, 1.5)], xlabel: 'time since kubectl apply (s)', ylabel: 'Pods serving', yticks: 4, box: { x: 0, y: 318, w: s.w, h: s.h - 318 } });
    const { ctx } = s;
    const bar = (i, a, b, color, alpha) => {
      const x1 = q.X(Math.max(a, T0)), x2 = q.X(Math.min(b, T));
      ctx.globalAlpha = alpha; ctx.fillStyle = color;
      ctx.fillRect(x1, top + i * rowH, Math.max(x2 - x1, 1), rowH - 2);
      ctx.globalAlpha = 1;
    };
    s.text('Pods, one row each', 6, 14, { color: c.ink2 });
    r.old.forEach((p, i) => { bar(i, T0, p.end, c.c1, 0.85); if (p.end < T) bar(i, p.end, p.end + GRACE, c.c1, 0.25); });
    r.fresh.forEach((p, i) => {
      const y = N + i;
      bar(y, p.from, p.serve, c.c2, 0.45);
      if (p.serve < T) bar(y, p.serve, T, c.c3, 0.9);
    });
    s.text('old', 40, top + (N * rowH) / 2, { color: c.ink2, align: 'right', base: 'middle', size: 12 });
    s.text('new', 40, top + (N + r.fresh.length / 2) * rowH, { color: c.ink2, align: 'right', base: 'middle', size: 12 });

    const times = [...new Set([0, ...r.old.map((p) => p.end), ...r.fresh.map((p) => p.serve)])].filter((t) => t >= 0 && t < T).sort((a, b) => a - b);
    const pts = [[T0, N], [0, N]];
    times.forEach((t) => pts.push([t, pts[pts.length - 1][1]], [t, serving(r, t)]));
    pts.push([T, pts[pts.length - 1][1]]);
    q.area(pts, { color: c.c3, alpha: 0.14 });
    q.line(pts, { color: c.c3, width: 2.4 });
    q.hline(r.minAvail);
    s.text(`floor: replicas − maxUnavailable = ${r.minAvail}`, q.box.x + 8, q.Y(r.minAvail) + (r.minAvail > 2 ? 15 : -6), { color: c.ink2, size: 12 });
    if (Number.isFinite(r.done)) {
      ctx.strokeStyle = c.ink3; ctx.lineWidth = 1.5; ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(q.X(r.done), top - 4); ctx.lineTo(q.X(r.done), q.box.y + q.box.h); ctx.stroke(); ctx.setLineDash([]);
    }
    if (hover != null && hover > q.box.x && hover < q.box.x + q.box.w) {
      const t = q.invX(hover);
      ctx.strokeStyle = c.ink2; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(hover, top - 4); ctx.lineTo(hover, q.box.y + q.box.h); ctx.stroke();
      s.dot(hover, q.Y(serving(r, t)), 4, c.c3);
      const right = hover > s.w - 120;
      s.text(`${Math.max(t, 0).toFixed(0)} s: ${serving(r, t)} serving`, hover + (right ? -6 : 6), q.box.y + q.box.h - 8, { size: 12, align: right ? 'right' : 'left' });
    }
    const minServe = Math.min(N, ...times.map((t) => serving(r, t)));
    const all = [...r.old, ...r.fresh];
    const most = Math.max(...[0, ...r.fresh.map((p) => p.from)].map((t) => all.filter((p) => p.from <= t && t < p.end + GRACE).length));
    took(Number.isFinite(r.done) ? `complete after ${r.done.toFixed(0)} s` : 'stuck');
    low(`${minServe} of ${N}`);
    peak(most);
  });
}
