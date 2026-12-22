// One faulty release shipped three ways. Requests go to the new version in proportion to its traffic
// share s(t); a fraction e of those requests fail. An alert fires once the watched error ratio has been
// above 1% for D minutes without a break, and the strategy's own rollback starts at that moment.
// Rolling watches the whole service (ratio e*s) unless told to compare versions (ratio e).
// 100,000 users each send one request a minute, routed independently of earlier ones, so
// failures per user are Poisson with mean  E = integral of e*s dt  and P(user hit) = 1 - exp(-E).
const USERS = 1e5;
const LIMIT = 0.01; // alert threshold on the error ratio
const HORIZON = 180; // minutes simulated
const DT = 1 / 60; // one-second steps
const SWITCH = 10 / 60; // a router change takes 10 s
const CANARY = [0.05, 0.25, 0.5];

/** kind: 'rolling' | 'bluegreen' | 'canary'; e = error rate, hold = alert delay, len = rollout length (min) */
export function release({ kind, e, hold, len, perVersion }) {
  const batch = len / 10;
  const forward = (t) => (kind === 'bluegreen' ? 1
    : kind === 'canary' ? CANARY[Math.floor(t / (len / 3) + 1e-9)] ?? 1
      : Math.min(1, (Math.floor(t / batch + 1e-9) + 1) / 10));
  const seen = kind === 'rolling' && !perVersion ? (s) => e * s : (s) => (s > 0 ? e : 0);
  let above = 0, alert = Infinity, atAlert = 0, clear = Infinity, E = 0, peak = 0;
  const path = [];
  for (let i = 0; i <= HORIZON / DT; i++) {
    const t = i * DT;
    let s;
    if (alert === Infinity) s = forward(t);
    else if (kind === 'rolling') s = Math.max(0, atAlert - (Math.floor((t - alert) / batch + 1e-9) + 1) / 10); // batches in reverse
    else s = t - alert < SWITCH ? atAlert : 0;
    if (s < 1e-9) s = 0;
    path.push([t, s]);
    if (alert < Infinity && s === 0) { clear = t; break; }
    peak = Math.max(peak, s);
    E += e * s * DT;
    if (alert === Infinity) {
      above = seen(s) > LIMIT + 1e-9 ? above + DT : 0;
      if (above >= hold - 1e-9) { alert = t + DT; atAlert = s; }
    }
  }
  return { path, alert, clear, peak, failed: USERS * E, users: USERS * (1 - Math.exp(-E)) };
}

export default function (lab) {
  const s = lab.canvas({ height: 520, label: 'Share of traffic on a faulty new version over time for rolling, blue-green and canary releases, with the users affected by each' });
  const e = lab.slider({ label: 'Requests the new version fails', min: 0.5, max: 50, step: 0.5, value: 5, format: (v) => `${v}%` });
  const hold = lab.slider({ label: 'Alert delay', min: 1, max: 20, step: 1, value: 5, format: (v) => `${v} min` });
  const len = lab.slider({ label: 'Rolling / canary duration', min: 5, max: 60, step: 5, value: 30, format: (v) => `${v} min` });
  const per = lab.toggle({ label: 'Rolling: compare error rate per version' });
  lab.legend([['c1', 'Traffic on the new version'], ['c2', 'Users who saw an error']]);
  const ratio = lab.readout('Users hit, blue-green / canary');
  const n = (x) => (x < 1000 ? Math.round(x) : Math.round(x / 100) * 100).toLocaleString('en-US');

  lab.draw(() => {
    const c = lab.colors;
    const ctx = s.clear();
    const kinds = [['Rolling', 'rolling'], ['Blue-green', 'bluegreen'], ['Canary', 'canary']];
    const runs = kinds.map(([, kind]) => release({ kind, e: e.value / 100, hold: hold.value, len: len.value, perVersion: per.value }));
    const ends = runs.map((r) => r.clear).filter(Number.isFinite);
    const T = Math.min(HORIZON, Math.max(...ends, len.value) * 1.12 + 1);
    const rowH = 126;
    runs.forEach((r, i) => {
      const y = i * rowH;
      const stuck = !Number.isFinite(r.clear);
      s.text(kinds[i][0], 6, y + 15, { weight: 650, size: 14 });
      s.text(stuck ? 'never detected: the fault stays live' : `detected ${r.alert.toFixed(0)} min, recovered ${r.clear.toFixed(1)} min`, s.w - 14, y + 15, { color: stuck ? c.c2 : c.ink2, align: 'right' });
      const p = s.plot({ x: [0, T], y: [0, 1], yticks: [0, 0.5, 1], yfmt: (v) => `${v * 100}%`, xlabel: i === 2 ? 'minutes since the release started' : '', box: { x: 0, y: y + 19, w: s.w, h: rowH - 19 + (i === 2 ? 18 : 0) } });
      p.area(r.path, { color: c.c1, alpha: 0.25 });
      p.line(r.path, { color: c.c1 });
      if (r.alert < T) p.vline(r.alert, { color: c.ink2, label: 'alert' });
    });
    const top = 3 * rowH + 48;
    s.text(`Users who saw at least one error, of 100,000${runs.some((r) => r.clear === Infinity) ? ' (first 3 hours)' : ''}`, 6, top, { color: c.ink2 });
    const max = Math.max(...runs.map((r) => r.users), 1), x0 = 82, W = s.w - x0 - 66;
    runs.forEach((r, i) => {
      const y = top + 10 + i * 25;
      s.text(kinds[i][0], x0 - 8, y + 13, { align: 'right', size: 12.5 });
      const w = Math.max(2, (r.users / max) * W);
      ctx.fillStyle = c.c2;
      ctx.beginPath(); ctx.roundRect(x0, y, w, 17, [0, 4, 4, 0]); ctx.fill();
      s.text(n(r.users), x0 + w + 7, y + 13, { weight: 650 });
    });
    ratio(`${(runs[1].users / runs[2].users).toFixed(1)}×`);
  });
}
