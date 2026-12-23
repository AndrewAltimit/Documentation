// Which targets does a build have to run after an edit? Every target has a cache key: a hash of its own
// sources plus something from each dependency. Chained keys fold in the dependency's *key* (or its
// sources), so any edit reaches all dependents. Digest keys fold in the hash of the dependency's
// *output*, so a rebuild that produces identical bytes stops the spread ("early cutoff").
// Execution is greedy list scheduling on p workers, longest remaining chain first. Seconds are illustrative.
const G = {
  utils: { t: 20, deps: [], col: 0, row: 1.75 },
  logging: { t: 10, deps: ['utils'], col: 1, row: 2.9 },
  ui: { t: 60, deps: ['utils'], col: 1, row: 1 },
  api: { t: 40, deps: ['utils', 'logging'], col: 2, row: 2.3 },
  'ui test': { t: 40, deps: ['ui'], col: 2, row: 0 },
  web: { t: 90, deps: ['ui', 'api'], col: 3, row: 1.4 },
  admin: { t: 70, deps: ['ui', 'api'], col: 3, row: 0.5 },
  billing: { t: 50, deps: ['api', 'logging'], col: 3, row: 3.2 },
  'api test': { t: 30, deps: ['api'], col: 3, row: 2.3 },
  'web e2e': { t: 120, deps: ['web'], col: 4, row: 1.4 },
};
const NAMES = Object.keys(G); // already in topological order

/** Returns the set of targets that must execute. */
export function plan({ changed, comment, rule }) {
  if (rule === 'none') return new Set(NAMES);
  const run = new Set(), differs = new Set(); // differs: what dependents see has changed
  for (const n of NAMES) {
    if (changed.has(n) || G[n].deps.some((d) => differs.has(d))) {
      run.add(n);
      const sameBytes = rule === 'digest' && comment;
      if (!sameBytes) differs.add(n);
    }
  }
  return run;
}
/** Greedy schedule; returns bars, makespan and the longest dependent chain among the targets run. */
export function schedule(run, workers) {
  const tail = {}; // time from a target's start to the end of the longest chain below it
  [...NAMES].reverse().forEach((n) => { tail[n] = run.has(n) ? G[n].t + Math.max(0, ...NAMES.filter((m) => run.has(m) && G[m].deps.includes(n)).map((m) => tail[m])) : 0; });
  const free = Array(workers).fill(0), end = {}, bars = [];
  const todo = new Set(run);
  let now = 0;
  while (todo.size) {
    const ready = [...todo].filter((n) => G[n].deps.every((d) => !run.has(d) || end[d] <= now)).sort((a, b) => tail[b] - tail[a]);
    for (const n of ready) {
      const w = free.findIndex((f) => f <= now);
      if (w < 0) break;
      bars.push({ n, w, a: now, b: now + G[n].t });
      free[w] = end[n] = now + G[n].t;
      todo.delete(n);
    }
    const next = Math.min(...Object.values(end).filter((x) => x > now));
    if (!Number.isFinite(next)) break;
    now = next;
  }
  return { bars, span: Math.max(0, ...Object.values(end)), chain: Math.max(0, ...Object.values(tail)) };
}

export default function (lab) {
  const ROW = 58, GH = ROW * 4 + 10;
  const s = lab.canvas({ height: 480, label: 'Dependency graph of ten build targets with the ones that must rerun highlighted, above a schedule of that work on parallel workers' });
  const changed = new Set(['api']);
  const rule = lab.select({ label: 'Cache key covers dependencies’', value: 'chain', options: [['chain', 'inputs (Turborepo, Nx style)'], ['digest', 'output digests (Bazel, Please style)'], ['none', 'no cache: build everything']] });
  const kind = lab.select({ label: 'Kind of edit', value: 'real', options: [['real', 'Changes the output'], ['comment', 'Comment only: same output bytes']] });
  const workers = lab.slider({ label: 'Workers', min: 1, max: 6, step: 1, value: 2 });
  lab.button('Clear edits', () => changed.clear());
  lab.legend([['c2', 'Must run'], ['c1', 'Restored from cache']]);
  const ran = lab.readout('Targets run');
  const work = lab.readout('Compute');
  const wall = lab.readout('Wall clock');
  const crit = lab.readout('Longest chain');

  const place = (n) => {
    const cw = (s.w - 4) / 5, w = Math.min(cw - (s.w < 480 ? 7 : 34), 122);
    return { x: 2 + G[n].col * cw + (cw - w) / 2, y: 6 + G[n].row * ROW, w, h: 40 };
  };
  s.pointer({ onDown(px, py) {
    const n = NAMES.find((m) => { const b = place(m); return px > b.x - 3 && px < b.x + b.w + 3 && py > b.y - 3 && py < b.y + b.h + 3; });
    if (!n) return false;
    if (changed.has(n)) changed.delete(n); else changed.add(n);
    return true;
  } });

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear();
    const run = plan({ changed, comment: kind.value === 'comment', rule: rule.value });
    const r = schedule(run, workers.value);
    NAMES.forEach((n) => G[n].deps.forEach((d) => {
      const a = place(d), b = place(n), live = run.has(n) && run.has(d);
      s.arrow(a.x + a.w, a.y + a.h / 2, b.x - 1, b.y + b.h / 2, live ? c.c2 : c.line2, live ? 2 : 1.4, 7);
    }));
    NAMES.forEach((n) => {
      const b = place(n), on = run.has(n);
      ctx.beginPath(); ctx.roundRect(b.x, b.y, b.w, b.h, 6);
      ctx.fillStyle = lab.mix(c.bg, on ? c.c2 : c.c1, on ? 0.24 : 0.07); ctx.fill();
      ctx.strokeStyle = on ? c.c2 : c.c1; ctx.lineWidth = changed.has(n) ? 3 : 1.4;
      ctx.setLineDash(on ? [] : [4, 3]); ctx.stroke(); ctx.setLineDash([]);
      s.text(n, b.x + b.w / 2, b.y + 17, { align: 'center', weight: 650, size: s.w < 480 ? 12 : 14 });
      s.text(changed.has(n) ? (s.w < 480 ? 'edited' : `edited, ${G[n].t} s`) : on ? `${G[n].t} s` : 'cached', b.x + b.w / 2, b.y + 33, { align: 'center', size: 12, color: c.ink2 });
    });
    s.text('Click a target to edit it', 6, GH + 12, { color: c.ink3, size: 12.5 });
    const y0 = GH + 28, T = Math.max(r.span, 60), H = s.h - y0;
    const p = s.plot({ x: [0, T], y: [0, workers.value], yticks: [], xlabel: 'seconds since the build started', box: { x: -36, y: y0 + 16, w: s.w + 36, h: H - 16 } });
    s.text('Schedule, one row per worker', 6, y0 + 14, { color: c.ink2 });
    const h = p.box.h / workers.value;
    r.bars.forEach(({ n, w, a, b }) => {
      const x = p.X(a) + 1, bw = p.X(b) - p.X(a) - 2, y = p.box.y + w * h + 2;
      ctx.beginPath(); ctx.roundRect(x, y, bw, h - 4, 3);
      ctx.fillStyle = lab.mix(c.bg, c.c2, 0.24); ctx.fill(); ctx.strokeStyle = c.c2; ctx.lineWidth = 1.2; ctx.stroke();
      s.font(12);
      if (ctx.measureText(n).width < bw - 6) s.text(n, x + bw / 2, y + (h - 4) / 2, { align: 'center', base: 'middle', size: 12 });
    });
    if (!r.bars.length) s.text('Nothing to do: every target is a cache hit', p.box.x + p.box.w / 2, p.box.y + p.box.h / 2, { align: 'center', base: 'middle', color: c.ink2 });
    const total = [...run].reduce((a, n) => a + G[n].t, 0);
    ran(`${run.size} of ${NAMES.length}`);
    work(`${total} s`);
    wall(`${r.span} s`);
    crit(`${r.chain} s`);
  });
}
