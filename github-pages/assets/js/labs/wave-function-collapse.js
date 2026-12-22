// Wave function collapse, simple tiled model, on pipe tiles. A tile is a 4-bit mask of
// open edges (N=1, E=2, S=4, W=8); two neighbours fit when their shared edges agree.
// Observe the lowest-entropy cell, collapse it, propagate to a fixed point, repeat.
const DIRS = [[0, -1, 1, 4], [1, 0, 2, 8], [0, 1, 4, 1], [-1, 0, 8, 2]];   // dx, dy, my bit, neighbour's bit
const bits = (m) => (m & 1) + ((m >> 1) & 1) + ((m >> 2) & 1) + ((m >> 3) & 1);
const WEIGHT = [3, 1, 2, 1, 0.6];                                         // by number of open edges
const SETS = {
  all: Array.from({ length: 16 }, (_, m) => m),
  noends: Array.from({ length: 16 }, (_, m) => m).filter((m) => bits(m) !== 1),
  loops: Array.from({ length: 16 }, (_, m) => m).filter((m) => bits(m) === 0 || bits(m) === 2),
};

export default function (lab) {
  const s = lab.canvas({ aspect: 0.56, minHeight: 300, maxHeight: 460, label: 'Grid of pipe tiles being filled in; undecided cells show how many tiles are still possible' });
  const set = lab.select({ label: 'Tile set', options: [['all', 'All 16 tiles'], ['noends', 'No dead ends'], ['loops', 'Straights and corners only']], value: 'loops', onChange: () => restart(true) });
  const pick = lab.select({ label: 'Next cell', options: [['entropy', 'Lowest entropy'], ['random', 'Any undecided cell']], value: 'entropy', onChange: () => restart(true) });
  const decided = lab.readout('Decided');
  const fails = lab.readout('Contradictions');
  const parts = lab.readout('Separate networks');
  let W = 18, H = 10, random = lab.rng(4), cells, last, bad, failures, done, hold = 0, seed = 4, clock = 0;
  const at = (x, y) => y * W + x;

  function propagate(stack) {
    while (stack.length) {
      const i = stack.pop(), x = i % W, y = (i / W) | 0;
      for (const [dx, dy, mine, theirs] of DIRS) {
        const nx = x + dx, ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;
        const open = cells[i].some((t) => t & mine), shut = cells[i].some((t) => !(t & mine));
        const j = at(nx, ny), keep = cells[j].filter((t) => (t & theirs ? open : shut));
        if (keep.length === cells[j].length) continue;
        cells[j] = keep;
        if (!keep.length) { bad = j; return false; }
        stack.push(j);
      }
    }
    return true;
  }
  function clearGrid() {
    // No pipe may leave the map: a constraint fixed before solving starts.
    cells = Array.from({ length: W * H }, (_, i) => {
      const x = i % W, y = (i / W) | 0;
      return SETS[set.value].filter((t) => !((y === 0 && t & 1) || (x === W - 1 && t & 2) || (y === H - 1 && t & 4) || (x === 0 && t & 8)));
    });
    last = bad = -1; done = false;
    propagate(cells.map((_, i) => i));
  }
  function restart(all) { if (all) { failures = 0; hold = 0; } clearGrid(); }
  const entropy = (opts) => { let sum = 0, log = 0; for (const t of opts) { const w = WEIGHT[bits(t)]; sum += w; log += w * Math.log(w); } return Math.log(sum) - log / sum; };

  function step(chosen = -1) {
    if (bad >= 0) { clearGrid(); return; }
    if (done) return;
    let best = chosen;
    if (best < 0) {
      let low = Infinity;
      cells.forEach((o, i) => { if (o.length < 2) return; const e = (pick.value === 'entropy' ? entropy(o) : 0) + random() * (pick.value === 'entropy' ? 1e-4 : 1); if (e < low) { low = e; best = i; } });
      if (best < 0) { done = true; return; }
    }
    let r = random() * cells[best].reduce((a, t) => a + WEIGHT[bits(t)], 0);
    cells[best] = [cells[best].find((t) => (r -= WEIGHT[bits(t)]) <= 0) ?? cells[best][0]];
    last = best;
    if (!propagate([best])) { failures++; hold = 0.7; } else if (cells.every((o) => o.length === 1)) done = true;
  }
  function networks() {
    const seen = new Set(); let count = 0;
    cells.forEach((o, i) => {
      if (seen.has(i) || !o[0]) return;
      count++; const queue = [i]; seen.add(i);
      for (const k of queue) for (const [dx, dy, mine] of DIRS) { const j = k + dx + dy * W; if (cells[k][0] & mine && !seen.has(j)) { seen.add(j); queue.push(j); } }
    });
    return count;
  }
  const geom = () => { const q = Math.min(s.w / W, s.h / H); return [q, (s.w - q * W) / 2, (s.h - q * H) / 2]; };
  s.pointer({ onDown(px, py) { const [q, ox, oy] = geom(), x = Math.floor((px - ox) / q), y = Math.floor((py - oy) / q); if (x < 0 || y < 0 || x >= W || y >= H || bad >= 0 || cells[at(x, y)].length < 2) return false; step(at(x, y)); return true; } });

  const fit = () => { const w = s.w < 520 ? 10 : 18; if (w !== W) { W = w; restart(true); for (let i = 0; i < 30; i++) step(); } };
  lab.draw(() => {
    fit();
    const c = lab.colors, ctx = s.clear(), [q, ox, oy] = geom(), full = SETS[set.value].length;
    cells.forEach((o, i) => {
      const x = ox + (i % W) * q, y = oy + ((i / W) | 0) * q, m = x + q / 2, n = y + q / 2;
      ctx.fillStyle = i === bad ? c.c2 : o.length > 1 ? lab.mix(c.bg, c.accent, 0.08 + 0.34 * (1 - o.length / full)) : c.surface;
      ctx.fillRect(x + 0.5, y + 0.5, q - 1, q - 1);
      if (i === bad) s.text('×', m, n, { align: 'center', base: 'middle', size: 20, weight: 700, color: c.bg });
      else if (o.length > 1) s.text(o.length, m, n + 1, { align: 'center', base: 'middle', size: 12, color: c.ink2 });
      else if (o[0]) {
        ctx.strokeStyle = c.c1; ctx.lineWidth = q * 0.26; ctx.lineCap = 'butt'; ctx.beginPath();
        for (const [dx, dy, mine] of DIRS) if (o[0] & mine) { ctx.moveTo(m, n); ctx.lineTo(m + (dx * q) / 2, n + (dy * q) / 2); }
        ctx.stroke(); ctx.beginPath(); ctx.arc(m, n, q * (bits(o[0]) === 1 ? 0.24 : 0.13), 0, 7); ctx.fillStyle = c.c1; ctx.fill();
      }
      if (i === last && bad < 0) { ctx.strokeStyle = c.ink; ctx.lineWidth = 2; ctx.strokeRect(x + 1, y + 1, q - 2, q - 2); }
    });
    decided(`${cells.filter((o) => o.length === 1).length} of ${W * H}`);
    fails(failures);
    parts(done ? networks() : 'when finished');
  });
  lab.loop((dt) => {
    if (hold > 0) { hold -= dt; return; }
    clock += dt;
    if (clock > 0.05) { clock = 0; step(); }
  }, { autoplay: false });
  lab.button('Step', () => { lab.play(false); step(); });
  lab.button('Finish', () => { lab.play(false); for (let i = 0; i < 60000 && !done; i++) step(); });
  lab.button('New run', () => { random = lab.rng(++seed); restart(true); });
  restart(true);
  for (let i = 0; i < 45; i++) step();
}
