// BFS, Dijkstra, greedy best-first and A* on a 4-connected grid the reader can edit.
// Entering a cell costs 1, or 5 on rough ground. The heuristic is Manhattan distance,
// which is admissible and consistent because no step costs less than 1.
export const COLS = 27, ROWS = 15, N = COLS * ROWS, ROUGH = 5;
const at = (x, y) => y * COLS + x;
const WALL = 1, MUD = 2;
const NAMES = { bfs: 'BFS', dijkstra: 'Dijkstra', greedy: 'Greedy', astar: 'A*' };

export const MAPS = {
  trap() { const g = new Uint8Array(N); for (let y = 3; y <= 11; y++) g[at(17, y)] = WALL; for (let x = 10; x <= 17; x++) g[at(x, 3)] = g[at(x, 11)] = WALL; return g; },
  rough() { const g = new Uint8Array(N); for (let y = 2; y < ROWS; y++) for (let x = 10; x <= 15; x++) g[at(x, y)] = MUD; for (let x = 3; x < 8; x++) g[at(x, 4)] = WALL; return g; },
  open() { return new Uint8Array(N); },
  maze() { // randomised depth-first carving on odd cells, then a few extra openings
    const g = new Uint8Array(N).fill(WALL); let a = 5;
    const rnd = () => { a = (Math.imul(a, 1103515245) + 12345) & 0x7fffffff; return (a >>> 8) / 0x800000; };
    const st = [[1, 1]]; g[at(1, 1)] = 0;
    while (st.length) {
      const [x, y] = st[st.length - 1];
      const o = [[2, 0], [-2, 0], [0, 2], [0, -2]].filter(([i, j]) => x + i > 0 && y + j > 0 && x + i < COLS - 1 && y + j < ROWS - 1 && g[at(x + i, y + j)]);
      if (!o.length) { st.pop(); continue; }
      const [i, j] = o[Math.floor(rnd() * o.length)];
      g[at(x + i / 2, y + j / 2)] = g[at(x + i, y + j)] = 0; st.push([x + i, y + j]);
    }
    for (let k = 0; k < 60; k++) { const x = 2 + Math.floor(rnd() * (COLS - 4)), y = 1 + Math.floor(rnd() * (ROWS - 2)); if ((x + y) % 2 && k % 4 === 0) g[at(x, y)] = 0; }
    return g;
  },
};

/** Run a search to completion. seen/done hold the step at which a cell joined the frontier / was expanded. */
export function search(kind, grid, start, goal) {
  const g = new Float64Array(N).fill(Infinity), from = new Int32Array(N).fill(-1), seen = new Int32Array(N).fill(-1), done = new Int32Array(N).fill(-1);
  const h = (i) => Math.abs((i % COLS) - (goal % COLS)) + Math.abs(Math.floor(i / COLS) - Math.floor(goal / COLS));
  const heap = []; let tick = 0, steps = 0;
  // Priority, then for A* the larger g (deeper first), then insertion order.
  const push = (i) => { heap.push([kind === 'bfs' ? 0 : kind === 'dijkstra' ? g[i] : kind === 'greedy' ? h(i) : g[i] + h(i), kind === 'astar' ? -g[i] : 0, tick++, i]); up(heap.length - 1); };
  const lt = (a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2];
  const up = (k) => { while (k && lt(heap[k], heap[(k - 1) >> 1]) < 0) { const p = (k - 1) >> 1; [heap[k], heap[p]] = [heap[p], heap[k]]; k = p; } };
  const pop = () => { const top = heap[0], x = heap.pop(); if (heap.length) { heap[0] = x; let k = 0; for (;;) { let c = 2 * k + 1; if (c >= heap.length) break; if (c + 1 < heap.length && lt(heap[c + 1], heap[c]) < 0) c++; if (lt(heap[k], heap[c]) <= 0) break; [heap[k], heap[c]] = [heap[c], heap[k]]; k = c; } } return top[3]; };
  g[start] = 0; seen[start] = 0; push(start);
  const byCost = kind === 'dijkstra' || kind === 'astar';
  while (heap.length) {
    const i = pop();
    if (done[i] >= 0) continue; // stale entry left by a later improvement
    done[i] = ++steps;
    if (i === goal) break;
    const x = i % COLS, y = Math.floor(i / COLS);
    for (const [u, v] of [[x + 1, y], [x, y + 1], [x - 1, y], [x, y - 1]]) {
      if (u < 0 || v < 0 || u >= COLS || v >= ROWS) continue;
      const j = at(u, v), d = g[i] + (grid[j] === MUD ? ROUGH : 1);
      if (grid[j] === WALL || done[j] >= 0 || (byCost ? d >= g[j] : seen[j] >= 0)) continue;
      g[j] = d; from[j] = i; if (seen[j] < 0) seen[j] = steps; push(j);
    }
  }
  const path = [];
  if (done[goal] >= 0) for (let i = goal; i >= 0; i = from[i]) path.push(i);
  return { g, seen, done, steps, path: path.reverse(), cost: g[goal] };
}

export default function (lab) {
  const s = lab.canvas({ aspect: ROWS / COLS, minHeight: 120, maxHeight: 480, drag: true, label: 'Grid with walls, rough ground, a start and a goal, coloured by the progress of the search' });
  let grid = MAPS.trap(), start = at(5, 7), goal = at(22, 7), runs, k = 0, ended = false, held = null, paint = 0;
  const algo = lab.select({ label: 'Algorithm', value: 'astar', options: [['bfs', 'Breadth-first search'], ['dijkstra', 'Dijkstra'], ['greedy', 'Greedy best-first'], ['astar', 'A*']], onChange: () => replay() });
  const map = lab.select({ label: 'Map', value: 'trap', options: [['trap', 'Dead end'], ['rough', 'Rough ground'], ['maze', 'Maze with loops'], ['open', 'Open field']], onChange: () => { grid = MAPS[map.value](); start = map.value === 'maze' ? at(1, 1) : at(5, 7); goal = map.value === 'maze' ? at(25, 13) : at(22, 7); solve(); replay(); } });
  const brush = lab.select({ label: 'Draw with', value: '1', options: [['1', 'Wall'], ['2', 'Rough ground (cost 5)']] });
  const scrub = lab.slider({ label: 'Cells expanded', min: 0, max: 100, step: 1, value: 0, onInput: (v) => { lab.play(false); k = v; } });
  lab.legend([['c1', 'Expanded (stronger = farther)'], ['c4', 'Frontier'], ['c2', 'Path'], ['ink-3', 'Wall']]);
  const outs = Object.fromEntries(Object.entries(NAMES).map(([id, t]) => [id, lab.readout(t)]));

  const cur = () => runs[algo.value];
  function seek(v) { k = v; scrub.value = Math.floor(v); }
  function solve() {
    runs = {};
    for (const id of Object.keys(NAMES)) { const r = runs[id] = search(id, grid, start, goal); outs[id](r.path.length ? `${r.steps} expanded, cost ${r.cost}` : 'no path'); }
    scrub.input.max = cur().steps;
  }
  function replay() { scrub.input.max = cur().steps; ended = false; seek(0); if (lab.reducedMotion) seek(cur().steps); else lab.play(true); }
  function edited() { solve(); seek(cur().steps); ended = true; }

  const geom = () => { const u = Math.min(s.w / COLS, s.h / ROWS); return [u, (s.w - u * COLS) / 2]; };
  const cell = (px, py) => { const [u, x0] = geom(); const x = Math.floor((px - x0) / u), y = Math.floor(py / u); return x < 0 || y < 0 || x >= COLS || y >= ROWS ? -1 : at(x, y); };
  let lastCell = -1;
  s.pointer({
    onDown(px, py) {
      const i = cell(px, py);
      if (i < 0) return false;
      lab.play(false); lastCell = i;
      held = i === start ? 'start' : i === goal ? 'goal' : 'paint';
      if (held === 'paint') { paint = grid[i] === +brush.value ? 0 : +brush.value; grid[i] = paint; }
      edited();
      return true;
    },
    onMove(px, py) {
      const i = cell(px, py);
      if (i < 0 || i === lastCell) return;
      // Fill the cells between samples so that fast strokes leave no gaps.
      const n = Math.max(Math.abs((i % COLS) - (lastCell % COLS)), Math.abs(Math.floor(i / COLS) - Math.floor(lastCell / COLS)));
      if (held === 'paint') for (let q = 1; q <= n; q++) { const x = Math.round((lastCell % COLS) + ((i % COLS) - (lastCell % COLS)) * q / n), y = Math.round(Math.floor(lastCell / COLS) + (Math.floor(i / COLS) - Math.floor(lastCell / COLS)) * q / n), j = at(x, y); if (j !== start && j !== goal) grid[j] = paint; }
      else if (i !== start && i !== goal && grid[i] !== WALL) { if (held === 'start') start = i; else goal = i; }
      lastCell = i;
      edited();
    },
  });

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), r = cur(), [u, x0] = geom(), t = Math.floor(k);
    const far = Math.max(1, ...r.g.filter((v, i) => Number.isFinite(v) && r.done[i] >= 0));
    const gap = u > 14 ? 1 : 0.5;
    for (let i = 0; i < N; i++) {
      const x = x0 + (i % COLS) * u, y = Math.floor(i / COLS) * u;
      const open = r.seen[i] >= 0 && r.seen[i] <= t && (r.done[i] < 0 || r.done[i] > t);
      const shut = r.done[i] >= 0 && r.done[i] <= t;
      ctx.fillStyle = grid[i] === WALL ? c.ink3 : shut ? lab.mix(c.bg, c.c1, 0.2 + 0.5 * (r.g[i] / far)) : open && t > 0 ? lab.mix(c.bg, c.c4, 0.75) : c.surface;
      ctx.fillRect(x, y, u - gap, u - gap);
      if (grid[i] === MUD) { ctx.fillStyle = c.ink2; for (const [a, b] of [[0.3, 0.3], [0.7, 0.3], [0.5, 0.55], [0.3, 0.8], [0.7, 0.8]]) { ctx.beginPath(); ctx.arc(x + a * u, y + b * u, Math.max(0.8, u * 0.05), 0, 7); ctx.fill(); } }
    }
    const centre = (i) => [x0 + ((i % COLS) + 0.46) * u, (Math.floor(i / COLS) + 0.46) * u];
    if (t >= r.steps && r.path.length) { ctx.strokeStyle = c.c2; ctx.lineWidth = Math.max(3, u * 0.2); ctx.beginPath(); r.path.forEach((i, q) => (q ? ctx.lineTo(...centre(i)) : ctx.moveTo(...centre(i)))); ctx.stroke(); }
    [[start, 'S'], [goal, 'G']].forEach(([i, ch]) => { const [x, y] = centre(i); s.dot(x, y, Math.max(7, u * 0.44), c.ink); s.text(ch, x, y + 0.5, { color: c.bg, align: 'center', base: 'middle', size: 12, weight: 700 }); });
  });
  solve();
  if (lab.reducedMotion) { seek(cur().steps); ended = true; }
  lab.loop((dt) => {
    if (ended) { ended = false; seek(0); }
    const end = cur().steps;
    seek(Math.min(end, k + dt * Math.max(18, end / 7)));
    if (k >= end) { ended = true; lab.play(false); }
  });
}
