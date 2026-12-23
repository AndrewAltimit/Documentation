// Two transactions, interleaved one statement at a time, under six isolation levels as
// PostgreSQL and InnoDB implement them. The rules below are the engines' own: row locks held
// to the end of the transaction, snapshots taken at the first statement, first-updater-wins
// under snapshot isolation, rw-antidependency tracking for SSI, shared next-key locks for
// InnoDB serializable. count() explores every interleaving, so the table is exact.
const R = (k, sql) => ({ op: 'r', k, sql });
const W = (k, f, sql) => ({ op: 'w', k, f, sql });
const C = { op: 'c', sql: 'COMMIT' }, X = { op: 'x', sql: 'ROLLBACK' };
const ALL = '*';
const bal = (d) => `${d.x}`, both = (d) => `${d.a} + ${d.b}`;
export const SCENARIOS = {
  dirty: { name: 'Dirty read', short: 'Dirty read', db: { x: 500 }, show: bal, head: 'balance', t: [[R('x', 'SELECT balance'), C], [W('x', () => 0, 'SET balance = 0'), X]],
    bad: (s) => s.t[0].reads[0] === 0, why: 'T1 read a balance that was never committed.' },
  fuzzy: { name: 'Non-repeatable read', short: 'Non-repeat.', db: { x: 500 }, show: bal, head: 'balance', t: [[R('x', 'SELECT balance'), R('x', 'SELECT balance'), C], [W('x', () => 400, 'SET balance = 400'), C]],
    bad: (s) => s.t[0].reads[0] !== s.t[0].reads[1], why: 'T1 read the same row twice and got two answers.' },
  phantom: { name: 'Phantom read', short: 'Phantom', db: { p: 1, q: 1, n: 0 }, show: (d) => `${d.p + d.q + d.n} rows`, head: 'open orders', t: [[R(ALL, 'SELECT count(*)'), R(ALL, 'SELECT count(*)'), C], [W('n', () => 1, 'INSERT an order'), C]],
    bad: (s) => s.t[0].reads[0] !== s.t[0].reads[1], why: 'A row appeared inside T1\'s search condition.' },
  skew: { name: 'Read skew', short: 'Read skew', db: { a: 500, b: 500 }, show: both, head: 'A + B', t: [[R('a', 'SELECT A'), R('b', 'SELECT B'), C], [W('a', () => 400, 'SET A = 400'), W('b', () => 600, 'SET B = 600'), C]],
    bad: (s) => s.t[0].reads[0] + s.t[0].reads[1] !== 1000, why: 'T1 saw a total that no committed state ever had.' },
  lost: { name: 'Lost update', short: 'Lost update', db: { x: 500 }, show: bal, head: 'balance', t: [[R('x', 'SELECT balance'), W('x', (r) => r - 100, 'SET balance ='), C], [R('x', 'SELECT balance'), W('x', (r) => r - 50, 'SET balance ='), C]],
    bad: (s) => s.t.every((t) => t.st === 'done') && s.db.x !== 350, why: 'Both withdrawals committed, but one has vanished (350 expected).' },
  wskew: { name: 'Write skew', short: 'Write skew', db: { a: 1, b: 1 }, show: (d) => `${d.a + d.b}`, head: 'on call', t: [[R(ALL, 'count on call'), W('a', (r) => (r > 1 ? 0 : 1), 'Alice'), C], [R(ALL, 'count on call'), W('b', (r) => (r > 1 ? 0 : 1), 'Bob'), C]],
    bad: (s) => s.db.a + s.db.b === 0, why: 'Each saw a colleague on call. Now nobody is.' },
};
export const LEVELS = [['ru', 'Read uncommitted (InnoDB)', 'RU'], ['rc', 'Read committed (PostgreSQL)', 'RC'], ['rr', 'Repeatable read (InnoDB)', 'RR'], ['si', 'Repeatable read (PostgreSQL: snapshot)', 'SI'], ['ssi', 'Serializable (PostgreSQL: SSI)', 'SSI'], ['2pl', 'Serializable (InnoDB: locking)', '2PL']];

export const start = (sc, lv) => ({ sc, lv, ts: 0, db: { ...SCENARIOS[sc].db }, ver: {}, edge: [false, false], log: [],
  t: [0, 1].map(() => ({ pc: 0, st: 'run', snap: null, at: 0, w: {}, s: [], reads: [], end: 0 })) });
export const over = (s) => s.t.every((t) => t.st === 'done' || t.st === 'abort');
const active = (t) => t.st === 'run' || t.st === 'wait';
const total = (o) => Object.values(o).reduce((a, b) => a + b, 0);

/** Attempt the next statement of transaction i on state s (mutated). Returns 'wait', 'abort' or 'ok'. */
function attempt(s, i) {
  const t = s.t[i], o = s.t[1 - i], p = SCENARIOS[s.sc].t[i][t.pc], { lv } = s, ssi = lv === 'ssi', snapshot = lv === 'si' || ssi;
  const log = (text, kind = p.op) => s.log.push([i, text, kind, { ...s.db }]);
  const abort = (why) => { t.st = 'abort'; t.w = {}; t.s = []; s.edge = [false, false]; log(why, 'abort'); return 'abort'; };
  if (t.doom) return abort('ERROR 40001');
  if (p.op === 'c' || p.op === 'x') {
    if (p.op === 'c') {
      Object.keys(t.w).forEach((k) => { s.db[k] = t.w[k]; s.ver[k] = s.ts + 1; });
      s.ts++;
      if (s.edge[0] && s.edge[1] && active(o)) o.doom = true;       // SSI: the first committer wins
    }
    t.st = p.op === 'c' ? 'done' : 'abort'; t.end = s.ts; t.w = {}; t.pc++;
    log(p.sql);
    return 'ok';
  }
  if (!t.snap && lv !== 'ru' && lv !== 'rc' && !(lv === 'rr' && p.op === 'w')) { t.snap = { ...s.db }; t.at = s.ts; }
  const hit = (k, keys) => keys.some((q) => q === k || q === ALL || k === ALL);
  if (p.op === 'r') {
    if (lv === '2pl' && hit(p.k, Object.keys(o.w))) return 'wait';
    if (ssi && (hit(p.k, Object.keys(o.w)) || Object.keys(s.ver).some((k) => hit(p.k, [k]) && s.ver[k] > t.at && !(k in t.w)))) s.edge[i] = true;
    const view = { ...(lv === 'ru' ? { ...s.db, ...o.w } : lv === 'rc' || lv === '2pl' ? s.db : t.snap), ...t.w };
    t.reads.push(p.k === ALL ? total(view) : view[p.k]);
    t.s.push(p.k);
    if (ssi && s.edge[0] && s.edge[1] && !active(o)) return abort('ERROR 40001');
    log(`${p.sql} → ${t.reads.at(-1)}`);
  } else {
    if (p.k in o.w || (lv === '2pl' && hit(p.k, o.s))) return 'wait';
    if (snapshot && s.ver[p.k] > t.at) return abort('ERROR 40001');
    if (ssi && hit(p.k, o.s) && (active(o) || o.end > t.at)) s.edge[1 - i] = true;
    if (ssi && s.edge[0] && s.edge[1] && !active(o)) return abort('ERROR 40001');
    const v = p.f(t.reads.at(-1));
    t.w[p.k] = v;
    log(s.sc === 'lost' ? `${p.sql} ${v}` : s.sc === 'wskew' ? `${p.sql} ${v ? 'stays on' : 'goes off'} call` : p.sql);
  }
  t.pc++;
  return 'ok';
}
/** Issue one statement of transaction i. Returns the new state, or null if it is finished or blocked. */
export function step(s0, i) {
  if (s0.t[i].st !== 'run') return null;
  const s = structuredClone(s0), t = s.t[i], o = s.t[1 - i];
  if (attempt(s, i) === 'wait') {
    if (o.st === 'wait') { t.st = 'abort'; t.w = {}; t.s = []; s.log.push([i, 'ERROR: deadlock', 'abort', { ...s.db }]); } else { t.st = 'wait'; s.log.push([i, 'waits for lock', 'wait', { ...s.db }]); }
  }
  if (!active(t)) { t.s = s.lv === 'ssi' && t.st === 'done' ? t.s : []; if (o.st === 'wait') { o.st = 'run'; attempt(s, 1 - i); } }
  return s;
}
const memo = new Map();
export const verdict = (s) => (SCENARIOS[s.sc].bad(s) && !(s.t[0].st === 'abort') ? 'bad' : s.log.some((e) => e[2] === 'abort') ? 'abort' : 'fine');
/** [anomalous, aborted, all] over every interleaving that is still possible. */
export function count(s) {
  if (over(s)) { const v = verdict(s); return [+(v === 'bad'), +(v === 'abort'), 1]; }
  const key = JSON.stringify({ ...s, log: s.log.some((e) => e[2] === 'abort') });
  if (!memo.has(key)) memo.set(key, [0, 1].map((i) => step(s, i)).filter(Boolean).map(count).reduce((a, b) => a.map((x, j) => x + b[j]), [0, 0, 0]));
  return memo.get(key);
}

export default function (lab) {
  const s = lab.canvas({ height: 306, label: 'The statements of two transactions in the order they ran, with the committed data after each' });
  const g = lab.canvas({ height: 262, label: 'Table of anomalies against isolation levels: the number of interleavings that end in the anomaly' });
  let st;
  const reset = () => { st = start(sc.value, lv.value); };
  const go = (i) => { const n = step(st, i); if (n) st = n; return !!n; };
  /** Steer towards the anomaly while it is reachable, otherwise towards an abort. */
  const worst = () => {
    while (!over(st)) {
      const opts = [0, 1].map((i) => step(st, i)).filter(Boolean), c = opts.map(count);
      const j = [0, 1].map((k) => c.findIndex((x) => x[k] > 0)).find((x) => x >= 0) ?? 0;
      st = opts[j];
    }
  };
  const again = () => { reset(); worst(); };
  const sc = lab.select({ label: 'Scenario', options: Object.entries(SCENARIOS).map(([k, v]) => [k, v.name]), value: 'wskew', onChange: again });
  const lv = lab.select({ label: 'Isolation level', options: LEVELS.map(([k, n]) => [k, n]), value: 'si', onChange: again });
  lab.button('Step T1', () => go(0), { primary: true });
  lab.button('Step T2', () => go(1), { primary: true });
  lab.button('Worst case', again);
  lab.button('Clear', reset);
  const rOut = lab.readout('Result'), rLeft = lab.readout('Interleavings from here');
  const names = Object.keys(SCENARIOS);
  const grid = () => { const x0 = g.w < 520 ? 84 : 150; return { x0, y0: 44, cw: (g.w - x0) / 6, ch: 35 }; };
  g.pointer({ onDown(x, y) { const { x0, y0, cw, ch } = grid(), i = Math.floor((x - x0) / cw), j = Math.floor((y - y0) / ch); if (i < 0 || j < 0 || i > 5 || j > 5) return false; lv.value = LEVELS[i][0]; sc.value = names[j]; again(); return true; } });
  reset(); worst();

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), S = SCENARIOS[st.sc], cols = [c.c1, c.c2], rh = 30, y0 = 28;
    const mid = Math.min(110, s.w * 0.2), cw = Math.min((s.w - mid) / 2, 330), xs = [0, s.w - cw];
    [0, 1].forEach((i) => s.text(`T${i + 1}`, xs[i] + 8, 16, { weight: 650, size: 14, color: cols[i] }));
    s.text(s.w < 520 ? 'data' : `committed ${S.head}`, s.w / 2, 16, { align: 'center', size: 12, color: c.ink2 });
    st.log.forEach(([i, text, kind, db], k) => {
      const y = y0 + k * rh, x = xs[i];
      ctx.fillStyle = kind === 'abort' ? lab.mix(c.bg, c.c8, 0.2) : kind === 'wait' ? c.bg : lab.mix(c.bg, cols[i], kind === 'w' ? 0.3 : 0.12);
      ctx.strokeStyle = kind === 'abort' ? c.c8 : cols[i]; ctx.lineWidth = 1.2; ctx.setLineDash(kind === 'wait' ? [4, 4] : []);
      ctx.beginPath(); ctx.rect(x + 1, y, cw - 2, rh - 5); ctx.fill(); ctx.stroke(); ctx.setLineDash([]);
      s.text(text, x + 8, y + 13, { base: 'middle', size: s.w < 400 ? 12 : 13, weight: kind === 'c' || kind === 'abort' ? 650 : 400 });
      s.text(S.show(db), s.w / 2, y + 13, { base: 'middle', align: 'center', size: 12, color: c.ink2 });
    });
    const y = y0 + st.log.length * rh;
    [0, 1].forEach((i) => { const t = st.t[i]; if (t.st === 'run') s.text(`next: ${S.t[i][t.pc].sql}`, xs[i] + 8, y + 13, { base: 'middle', size: 12, color: c.ink3 }); });
    const done = over(st), v = done && verdict(st);
    if (done) s.text(v === 'bad' ? S.why : v === 'abort' ? s.w < 400 ? 'No anomaly: one aborted and must retry.' : 'No anomaly: one transaction was aborted and must retry.' : 'No anomaly in this interleaving.', 0, 298, { weight: 650, size: s.w < 400 ? 12 : 14, color: v === 'bad' ? c.c8 : c.c3 });
    rOut(done ? { bad: S.name.toLowerCase(), abort: 'aborted, retry', fine: 'correct' }[v] : 'running');
    const [b, a, n] = count(st);
    rLeft(`${n}: ${b} anomalous, ${a} aborted`);

    const G = g.clear(), { x0, y0: t0, cw: w, ch } = grid(), wide = g.w >= 520;
    g.text(wide ? 'Interleavings that end in the anomaly. Click a cell to load it.' : 'Anomalous interleavings (tap a cell)', 0, 14, { size: 13, color: c.ink2 });
    LEVELS.forEach(([, , short], i) => g.text(wide ? { RU: 'Read uncomm.', RC: 'Read comm.', RR: 'Rep. read', SI: 'Snapshot', SSI: 'Serial. SSI', '2PL': 'Serial. 2PL' }[short] : short, x0 + (i + 0.5) * w, t0 - 9, { align: 'center', size: 12, weight: 650 }));
    names.forEach((k, j) => {
      g.text(wide ? SCENARIOS[k].name : SCENARIOS[k].short, 0, t0 + (j + 0.5) * ch, { base: 'middle', size: wide ? 13 : 12 });
      LEVELS.forEach(([l], i) => {
        const [bad, ab, all] = count(start(k, l)), x = x0 + i * w, yy = t0 + j * ch, here = k === st.sc && l === st.lv;
        G.fillStyle = lab.mix(c.bg, bad ? c.c8 : c.c3, bad ? 0.3 : 0.13);
        G.fillRect(x + 1.5, yy + 1.5, w - 3, ch - 3);
        if (here) { G.strokeStyle = c.ink; G.lineWidth = 2; G.strokeRect(x + 2, yy + 2, w - 4, ch - 4); }
        g.text(bad ? `${bad}${wide ? ' of ' : '/'}${all}` : !wide ? '0' : ab ? `never, ${ab} abort` : 'never', x + w / 2, yy + ch / 2 + 1, { align: 'center', base: 'middle', size: 12, weight: bad ? 650 : 400 });
      });
    });
  });
}
