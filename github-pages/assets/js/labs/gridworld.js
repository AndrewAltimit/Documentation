// Tabular control on a small gridworld: synchronous value iteration (uses the model),
// Q-learning and SARSA (use sampled steps only). The intended move succeeds with probability
// 1 - slip; otherwise the agent moves to one side. Walls and edges block. Each step costs 0.02;
// entering a goal pays +1 and a pit -1, and both end the episode.
const W = 8, H = 6, N = W * H, STEP = -0.02, ALPHA = 0.2, EPS = 0.1;
const DIRS = [[0, -1], [1, 0], [0, 1], [-1, 0]];
const MAP = [
  '........',
  '.####...',
  '.#......',
  '.#.#....',
  '........',
  'S.xxxx.G',
];

export default function (lab) {
  const [left, right] = lab.row(2);
  const g = lab.canvas({ parent: left, aspect: H / W, minHeight: 200, maxHeight: 420, drag: true, label: 'Grid of cells with a value and a policy arrow in each' });
  const c = lab.canvas({ parent: right, aspect: H / W, minHeight: 240, maxHeight: 420, label: 'Value of the start cell: current estimate, true value of the current greedy policy, and the optimum' });
  let cell, start, V, Q, count, trail, hist, best, acc, done, rnd, delta;

  const method = lab.select({ label: 'Algorithm', options: [['vi', 'Value iteration'], ['q', 'Q-learning'], ['sarsa', 'SARSA']], onChange: () => { reset(); lab.play(true); } });
  const brush = lab.select({ label: 'Click a cell to place', options: [['#', 'Wall'], ['x', 'Pit (-1)'], ['G', 'Goal (+1)'], ['.', 'Nothing (erase)'], ['S', 'Start']] });
  const slip = lab.slider({ label: 'Chance of slipping', min: 0, max: 0.6, step: 0.05, value: 0, format: (v) => `${Math.round(v * 100)}%`, onInput: retune });
  const gamma = lab.slider({ label: 'Discount', min: 0.5, max: 0.99, step: 0.01, value: 0.95, format: (v) => v.toFixed(2), onInput: retune });
  const nOut = lab.readout('Sweeps or episodes');
  const agree = lab.readout('Cells with an optimal arrow');
  const vOut = lab.readout('Greedy policy from start');
  lab.legend([['c1', 'Current estimate at start'], ['c2', 'True value of the arrows shown']]);

  const terminal = (s) => cell[s] === 'G' || cell[s] === 'x';
  const free = (s) => cell[s] === '.';
  function move(s, a) {
    const x = (s % W) + DIRS[a][0], y = Math.floor(s / W) + DIRS[a][1];
    return x < 0 || y < 0 || x >= W || y >= H || cell[y * W + x] === '#' ? s : y * W + x;
  }
  const reward = (s) => STEP + (cell[s] === 'G' ? 1 : cell[s] === 'x' ? -1 : 0);
  const outcomes = (s, a) => [[1 - slip.value, move(s, a)], [slip.value / 2, move(s, (a + 1) % 4)], [slip.value / 2, move(s, (a + 3) % 4)]];
  // One-step lookahead with the model. Terminal cells keep V = 0.
  const look = (U, s, a) => outcomes(s, a).reduce((t, [p, n]) => t + p * (reward(n) + gamma.value * U[n]), 0);
  const argmax = (q) => { const m = Math.max(...q); return q.findIndex((v) => v > m - 1e-9); };
  const actions = (s) => (method.value === 'vi' ? [0, 1, 2, 3].map((a) => look(V, s, a)) : Q[s]);
  const seen = (s) => Q[s].some((v) => v !== 0);

  function sweep(U, pick) {
    let d = 0;
    const out = U.map((v, s) => { if (!free(s)) return 0; const n = pick(U, s); d = Math.max(d, Math.abs(n - v)); return n; });
    return [out, d];
  }
  const greedyBackup = (U, s) => Math.max(...[0, 1, 2, 3].map((a) => look(U, s, a)));
  function solve(pick) {
    let U = new Array(N).fill(0), d = 1;
    for (let k = 0; k < 2500 && d > 1e-7; k++) [U, d] = sweep(U, pick);
    return U;
  }
  function record() {
    const pi = cell.map((_, s) => (free(s) ? argmax(actions(s)) : 0));
    const real = solve((U, s) => look(U, s, pi[s]));
    hist.push([count, method.value === 'vi' ? V[start] : Math.max(...Q[start]), real[start]]);
  }
  function retune() { best = solve(greedyBackup); done = false; hist = []; count = 0; record(); lab.play(true); }
  function reset() {
    V = new Array(N).fill(0); Q = Array.from({ length: N }, () => [0, 0, 0, 0]);
    trail = []; acc = 0; delta = 1; rnd = lab.rng(7);
    best = solve(greedyBackup); done = false; hist = []; count = 0; record();
  }
  function clearMap() {
    cell = MAP.join('').split('').map((ch) => (ch === 'S' ? '.' : ch));
    start = MAP.join('').indexOf('S');
    reset();
  }

  const act = (s) => { if (rnd() < EPS) return Math.floor(rnd() * 4); const m = Math.max(...Q[s]); const ties = [0, 1, 2, 3].filter((a) => Q[s][a] === m); return ties[Math.floor(rnd() * ties.length)]; };
  function episode() {
    let s = start, a = act(s);
    trail = [s];
    for (let t = 0; t < 400 && !terminal(s); t++) {
      let u = rnd(), n = s;
      for (const [p, o] of outcomes(s, a)) { n = o; u -= p; if (u < 0) break; }
      const b = terminal(n) ? 0 : act(n);
      const next = terminal(n) ? 0 : method.value === 'q' ? Math.max(...Q[n]) : Q[n][b];
      Q[s][a] += ALPHA * (reward(n) + gamma.value * next - Q[s][a]);
      s = n; a = b; trail.push(s);
    }
  }
  function advance() {
    if (done) return;
    if (method.value === 'vi') {
      [V, delta] = sweep(V, greedyBackup);
      count += 1; done = delta < 1e-4;
    } else { episode(); count += 1; done = count >= 2000; }
    record();
  }

  function paint(px, py) {
    const [x0, y0, z] = frame();
    const x = Math.floor((px - x0) / z), y = Math.floor((py - y0) / z);
    if (x < 0 || y < 0 || x >= W || y >= H) return false;
    const s = y * W + x;
    if (brush.value === 'S') { if (!free(s)) return true; start = s; } else if (s === start || cell[s] === brush.value) return true;
    else { cell[s] = brush.value; V[s] = 0; Q[s] = [0, 0, 0, 0]; }
    trail = [];
    retune();
    return true;
  }
  const frame = () => { const z = Math.floor(Math.min((g.w - 2) / W, (g.h - 2) / H)); return [Math.round((g.w - z * W) / 2), Math.round((g.h - z * H) / 2), z]; };
  g.pointer({ onDown: paint, onMove: paint });

  lab.loop((dt) => {
    acc += dt;
    const every = method.value === 'vi' ? 0.4 : count < 20 ? 0.15 : 0.03;
    if (acc >= every) { acc = 0; advance(); }
  });
  lab.button('Step', () => { lab.play(false); advance(); });
  lab.button('Forget', () => { reset(); });
  lab.button('Original map', () => { clearMap(); });
  clearMap();
  for (let k = 0; k < 4; k++) advance();

  lab.draw(() => {
    const k = lab.colors, ctx = g.clear(), [x0, y0, z] = frame();
    let good = 0, all = 0;
    for (let s = 0; s < N; s++) {
      const x = x0 + (s % W) * z, y = y0 + Math.floor(s / W) * z, cx = x + z / 2, ch = cell[s];
      const qs = free(s) ? actions(s) : [0], v = method.value === 'vi' ? V[s] : Math.max(...qs);
      ctx.fillStyle = ch === '#' ? k.ink3 : ch === 'G' ? k.c3 : ch === 'x' ? k.c2 : lab.mix(k.bg, v >= 0 ? k.c1 : k.c2, Math.min(Math.abs(v), 1) * 0.55);
      ctx.fillRect(x, y, z, z);
      ctx.strokeStyle = k.line2; ctx.lineWidth = 1; ctx.strokeRect(x + 0.5, y + 0.5, z, z);
      if (ch === 'G' || ch === 'x') g.text(ch === 'G' ? '+1' : '−1', cx, y + z / 2, { align: 'center', base: 'middle', weight: 650, size: 15, color: k.bg });
      if (!free(s)) continue;
      all += 1;
      const opt = [0, 1, 2, 3].map((a) => look(best, s, a)), a = argmax(qs), known = method.value === 'vi' ? count > 0 : seen(s);
      if (known && opt[a] > Math.max(...opt) - 1e-6) good += 1;
      if (known) { const [dx, dy] = DIRS[a], r = z * 0.2, cy = y + z * 0.36; g.arrow(cx - dx * r, cy - dy * r, cx + dx * r, cy + dy * r, k.ink, 1.8, 7); }
      g.text(known ? v.toFixed(2).replace('-', '−') : '·', cx, y + z - 6, { align: 'center', size: 12, color: k.ink2 });
      if (s === start) { ctx.strokeStyle = k.accent; ctx.lineWidth = 3; ctx.strokeRect(x + 2.5, y + 2.5, z - 4, z - 4); }
    }
    if (method.value !== 'vi' && trail.length > 1) {
      ctx.strokeStyle = k.accent; ctx.globalAlpha = 0.55; ctx.lineWidth = 3; ctx.beginPath();
      trail.forEach((s, i) => ctx[i ? 'lineTo' : 'moveTo'](x0 + ((s % W) + 0.5) * z, y0 + (Math.floor(s / W) + 0.36) * z));
      ctx.stroke(); ctx.globalAlpha = 1;
    }
    c.clear();
    const top = method.value === 'vi' ? Math.max(20, count) : Math.max(50, count);
    const p = c.plot({ x: [0, top], y: [-1, 1], xlabel: method.value === 'vi' ? 'sweeps over all cells' : 'episodes', ylabel: 'expected discounted return from the start' });
    p.hline(best[start], { label: `optimum ${best[start].toFixed(2)}` });
    p.line(hist.map((h) => [h[0], h[2]]), { color: k.c2, dash: [6, 4] });
    p.line(hist.map((h) => [h[0], h[1]]), { color: k.c1 });
    const last = hist[hist.length - 1];
    p.points([[last[0], last[2]]], { color: k.c2 }); p.points([[last[0], last[1]]], { color: k.c1 });
    nOut(count + (done ? ' (finished)' : ''));
    agree(`${good} of ${all}`);
    vOut(`${last[2].toFixed(3)} (best ${best[start].toFixed(3)})`.replace(/-/g, '−'));
  });
}
