// Discrete-event simulation of clients calling one overloaded service.
// Server: 10 workers, service times uniform on 50-150 ms (mean 100 ms, so 100
// requests/s at full use), one unbounded FIFO queue. Open-loop Poisson arrivals
// from 20 clients; every attempt times out after 1 s. By default the server cannot
// tell that a caller has given up, so it completes dead work at full cost. Options:
// discard entries whose caller has already gone, or reject arrivals past MAXQ waiting.
const WORKERS = 10, SERVICE = 0.1, TIMEOUT = 1, CLIENTS = 20, END = 120, SPIKE = [20, 30], RETRIES = 3, MAXQ = 40;
export const CAPACITY = WORKERS / SERVICE;

function heap() {                                      // binary min-heap on [time, ...]
  const h = [];
  return {
    get size() { return h.length; },
    push(e) { let i = h.push(e) - 1; while (i) { const p = (i - 1) >> 1; if (h[p][0] <= h[i][0]) break; [h[p], h[i]] = [h[i], h[p]]; i = p; } },
    pop() {
      const top = h[0], last = h.pop();
      if (h.length) { h[0] = last; for (let i = 0; ;) { let m = i; for (const j of [2 * i + 1, 2 * i + 2]) if (j < h.length && h[j][0] < h[m][0]) m = j; if (m === i) break; [h[m], h[i]] = [h[i], h[m]]; i = m; } }
      return top;
    },
  };
}

/** Circuit breaker: opens at 50% failures over the last 20 calls (at least 10), waits 5-10 s, then 3 probes. */
function breaker(rng) {
  let state = 'closed', results = [], until = 0, admitted = 0, passed = 0, epoch = 0;
  const trip = (t) => { state = 'open'; until = t + 5 + 5 * rng(); results = []; epoch++; };
  return {
    admit(t) {
      if (state === 'open') { if (t < until) return -1; state = 'half'; admitted = passed = 0; epoch++; }
      if (state === 'half' && admitted++ >= 3) return -1;
      return epoch;
    },
    record(ok, t, e) {
      if (e !== epoch) return;                         // outcome of a call sent before the last transition
      if (state === 'half') { if (!ok) trip(t); else if (++passed === 3) { state = 'closed'; results = []; epoch++; } return; }
      results.push(ok); if (results.length > 20) results.shift();
      if (results.length >= 10 && results.filter((r) => !r).length / results.length >= 0.5) trip(t);
    },
  };
}

export function simulate({ load, spike, policy, server, rng }) {
  const ev = heap(), bins = Array.from({ length: END }, () => ({ fresh: 0, sent: 0, good: 0 }));
  const queue = []; let head = 0, busy = 0, work = 0, dead = 0;
  const depth = new Float64Array(END), tokens = new Float64Array(CLIENTS).fill(10);
  const cb = Array.from({ length: CLIENTS }, () => breaker(rng));
  const exp = (r) => -Math.log(1 - rng()) / r, bin = (t) => bins[Math.min(END - 1, Math.floor(t))];
  const begin = (t) => {
    while (busy < WORKERS && head < queue.length) {
      const a = queue[head++];
      if (server === 'skip' && t > a.sent + TIMEOUT) continue;      // caller already gone: discard for free
      busy++; ev.push([t + SERVICE * (0.5 + rng()), 'done', a]);
    }
  };
  const fail = (t, { req, epoch }) => {                // timeout or 503
    if (policy === 'breaker') cb[req.client].record(false, t, epoch);
    if (policy === 'none' || req.tries >= RETRIES) return;
    if (policy === 'budget') { if (tokens[req.client] < 1) return; tokens[req.client] -= 1; }
    const n = req.tries++;
    ev.push([t + (policy === 'now' ? 0 : rng() * Math.min(10, 0.5 * 2 ** n)), 'retry', req]);     // full jitter
  };
  const send = (t, req) => {
    const e = policy === 'breaker' ? cb[req.client].admit(t) : 0;
    if (e < 0) return;                                 // rejected locally; the user sees a fast error
    const a = { sent: t, req, ok: false, epoch: e };
    bin(t).sent++;
    if (server === 'bound' && queue.length - head >= MAXQ) { fail(t, a); return; }
    queue.push(a); ev.push([t + TIMEOUT, 'timeout', a]); begin(t);
  };
  // thinning: draw at the peak rate, keep a fraction outside the spike
  const peak = Math.max(load, spike);
  for (let t = exp(peak); t < END; t += exp(peak)) {
    const now = t >= SPIKE[0] && t < SPIKE[1] ? spike : load;
    if (rng() < now / peak) ev.push([t, 'new', { client: Math.floor(rng() * CLIENTS), tries: 0 }]);
  }
  for (let s = 0; s < END; s++) ev.push([s + 0.5, 'sample', s]);
  while (ev.size) {
    const [t, kind, x] = ev.pop();
    if (t >= END) break;
    if (kind === 'new') { bin(t).fresh++; tokens[x.client] = Math.min(10, tokens[x.client] + 0.1); send(t, x); }
    else if (kind === 'retry') send(t, x);
    else if (kind === 'sample') depth[x] = queue.length - head;
    else if (kind === 'done') {
      busy--; work++;
      if (t <= x.sent + TIMEOUT) { x.ok = true; bin(t).good++; if (policy === 'breaker') cb[x.req.client].record(true, t, x.epoch); } else dead++;
      begin(t);
    } else if (!x.ok) fail(t, x);                      // timeout fired with no reply
  }
  const tail = bins.slice(END - 20), sum = (k) => tail.reduce((s, b) => s + b[k], 0);
  const share = (i, n) => { const w = bins.slice(i, i + n); return w.reduce((v, b) => v + b.good, 0) / w.reduce((v, b) => v + b.fresh, 0); };
  let rec = SPIKE[1]; while (rec < END - 5 && share(rec, 5) < 0.9) rec++;
  return { bins, depth, final: sum('good') / sum('fresh'), amp: sum('sent') / sum('fresh'), wasted: dead / work, recovered: rec < END - 5 && sum('good') > 0.9 * sum('fresh') ? rec - SPIKE[1] : null };
}

export default function (lab) {
  const s = lab.canvas({ aspect: 0.62, minHeight: 440, maxHeight: 520, label: 'Request rates and queue length over two minutes, with a ten-second load spike' });
  const load = lab.slider({ label: 'Normal load', min: 10, max: 95, step: 5, value: 70, format: (v) => `${v} req/s`, onInput: run });
  const spike = lab.slider({ label: 'Spike load', min: 50, max: 300, step: 10, value: 200, format: (v) => `${v} req/s`, onInput: run });
  const policy = lab.select({ label: 'On timeout, clients', value: 'now', onChange: run, options: [['none', 'Give up'], ['now', 'Retry 3x at once'], ['jitter', 'Retry 3x, backoff + jitter'], ['budget', 'Same, with a 10% budget'], ['breaker', 'Same, with circuit breakers']] });
  const server = lab.select({ label: 'Server queue', value: 'fifo', onChange: run, options: [['fifo', 'Unbounded, serves everything'], ['skip', 'Skips abandoned requests'], ['bound', 'Rejects past 40 waiting']] });
  const o1 = lab.readout('Last 20 s, served in time'), o2 = lab.readout('Recovery after spike'), o3 = lab.readout('Attempts per request at the end'), o4 = lab.readout('Server work wasted');
  lab.legend([['ink3', 'New requests'], ['c2', 'Attempts sent'], ['c1', 'Answered in time']]);
  let r;
  function run() { r = simulate({ load: load.value, spike: spike.value, policy: policy.value, server: server.value, rng: lab.rng(7) }); }
  run();
  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), H = Math.round(s.h * 0.62);
    const curve = (k) => r.bins.map((b, i) => [i + 0.5, [i - 1, i, i + 1].reduce((v, j) => v + (r.bins[j] || b)[k], 0) / 3]);
    const top = Math.max(150, ...curve('sent').map((q) => q[1])) * 1.08;
    const shade = (p) => { ctx.globalAlpha = 0.12; ctx.fillStyle = c.c4; ctx.fillRect(p.X(SPIKE[0]), p.box.y, p.X(SPIKE[1]) - p.X(SPIKE[0]), p.box.h); ctx.globalAlpha = 1; };
    const p = s.plot({ x: [0, END], y: [0, top], ylabel: 'requests per second', box: { x: 0, y: 0, w: s.w, h: H } });
    shade(p);
    s.text('spike', p.X(25), p.box.y + 12, { color: c.ink2, align: 'center', size: 12 });
    p.hline(CAPACITY, { color: c.ink2, label: 'server capacity' });
    p.line(curve('fresh'), { color: c.ink3, width: 1.6, dash: [5, 4] });
    p.line(curve('sent'), { color: c.c2 });
    p.area(curve('good'), { color: c.c1 }); p.line(curve('good'), { color: c.c1, width: 2.6 });
    const deep = [...r.depth].map((d, i) => [i + 0.5, d]);
    const q = s.plot({ x: [0, END], y: [0, Math.max(100, ...r.depth) * 1.08], yticks: 3, xlabel: 'time (s)', ylabel: 'requests waiting in the server queue', box: { x: 0, y: H, w: s.w, h: s.h - H }, yfmt: (v) => (v >= 1000 ? `${v / 1000}k` : String(v)) });
    shade(q); q.area(deep, { color: c.c3 }); q.line(deep, { color: c.c3 });
    o1(`${Math.min(100, Math.round(100 * r.final))}% of requests`);
    o2(r.recovered == null ? 'not within 90 s' : r.recovered < 1 ? 'immediate' : `${r.recovered} s`);
    o3(r.amp.toFixed(1)); o4(`${(100 * r.wasted).toFixed(0)}%`);
  });
}
