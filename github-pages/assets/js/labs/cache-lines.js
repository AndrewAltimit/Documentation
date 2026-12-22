// A 16 x 16 matrix of 4-byte numbers, stored row by row, read through a real set-associative cache
// model with LRU replacement. Lines are 16 bytes (4 numbers) so they fit on screen; set = line mod sets.
const N = 16, PER = 4, HIT = 1, MISS = 100;   // nominal costs in ns

export function order(kind) {
  const out = [];
  if (kind === 'tile') {
    for (let r0 = 0; r0 < N; r0 += 4) for (let c0 = 0; c0 < N; c0 += 4) for (let c = c0; c < c0 + 4; c++) for (let r = r0; r < r0 + 4; r++) out.push([r, c]);
  } else for (let a = 0; a < N; a++) for (let b = 0; b < N; b++) out.push(kind === 'row' ? [a, b] : [b, a]);
  return out;
}
/** Run the first `steps` accesses. pitch = numbers from one row start to the next. */
export function run({ kind, lines, ways, pitch, steps = N * N }) {
  const w = Math.min(ways, lines), sets = lines / w;
  const cache = Array.from({ length: sets }, () => []);   // each set: line numbers, most recent first
  const seen = Array.from({ length: N }, () => Array(N).fill(-1));
  const path = order(kind);
  let hits = 0, last = null;
  for (let i = 0; i < steps; i++) {
    const [r, c] = path[i], line = Math.floor((r * pitch + c) / PER), set = cache[line % sets];
    const at = set.indexOf(line), hit = at >= 0;
    if (hit) set.splice(at, 1); else if (set.length === w) set.pop();
    set.unshift(line);
    if (hit) hits++;
    seen[r][c] = hit ? 1 : 0;
    last = { r, c, line, set: line % sets, hit };
  }
  return { cache, seen, hits, misses: steps - hits, last, sets, ways: w };
}

export default function (lab) {
  const [a, b] = lab.row(2);
  const m = lab.canvas({ parent: a, aspect: 1, maxHeight: 420, label: 'Matrix cells coloured by whether reading them hit or missed the cache' });
  const k = lab.canvas({ parent: b, aspect: 1, maxHeight: 420, label: 'The cache: one row per set, showing which memory line each slot holds' });
  let step = 88, clock = 0;
  const restart = () => { step = 0; clock = 0; };
  const kind = lab.select({ label: 'Order of the loop', options: [['row', 'Along rows'], ['col', 'Down columns'], ['tile', 'Down columns in 4 x 4 tiles']], value: 'col' });
  const size = lab.select({ label: 'Cache size', options: [['8', '8 lines'], ['16', '16 lines'], ['32', '32 lines'], ['64', '64 lines (whole matrix)']], value: '16' });
  const ways = lab.select({ label: 'Associativity', options: [['1', 'Direct-mapped'], ['2', '2-way'], ['4', '4-way'], ['64', 'Fully associative']], value: '4' });
  const pad = lab.toggle({ label: 'Pad each row by one line' });
  lab.legend([['c1', 'Hit'], ['c2', 'Miss: the line had to be fetched']]);
  const so = lab.readout('So far'), full = lab.readout('Whole pass'), cost = lab.readout('Time at 1 ns a hit, 100 ns a miss');
  const cfg = (steps) => ({ kind: kind.value, lines: +size.value, ways: +ways.value, pitch: N + (pad.value ? PER : 0), steps });

  lab.draw(() => {
    const c = lab.colors, now = run(cfg(step)), all = run(cfg(N * N)), narrow = m.w < 300;
    const x = m.clear();
    m.text('Matrix, row by row in memory', 4, 14, { weight: 600 });
    const u = Math.min((m.w - 8) / N, (m.h - 30) / N), y0 = 24;
    for (let r = 0; r < N; r++) for (let q = 0; q < N; q++) {
      const s = now.seen[r][q], px = 4 + q * u, py = y0 + r * u;
      x.fillStyle = s < 0 ? c.surface : s ? lab.mix(c.bg, c.c1, 0.5) : lab.mix(c.bg, c.c2, 0.8);
      x.fillRect(px + 1, py + 1, u - 2, u - 2);
      if (s === 0) { x.fillStyle = c.bg; x.fillRect(px + u / 2 - 1.5, py + u / 2 - 1.5, 3, 3); }   // not by colour alone
    }
    x.lineWidth = 1; x.strokeStyle = c.line2;
    for (let r = 0; r < N; r++) for (let q = 0; q < N; q += PER) x.strokeRect(4 + q * u + 0.5, y0 + r * u + 0.5, PER * u - 1, u - 1);
    if (now.last) {
      const { r, c: q } = now.last;
      x.strokeStyle = c.ink; x.lineWidth = 1.5; x.strokeRect(4 + (q - (q % PER)) * u, y0 + r * u, PER * u, u);
      x.lineWidth = 3; x.strokeRect(4 + q * u, y0 + r * u, u, u);
    }

    const y = k.clear(), pitch = cfg().pitch;
    k.text(`Cache: ${now.sets} set${now.sets > 1 ? 's' : ''} of ${now.ways}`, 4, 14, { weight: 600 });
    // A fully associative cache is one set; wrap it over several rows.
    const cols = now.sets === 1 ? (now.ways > 32 ? 8 : 4) : now.ways, rows = now.sets === 1 ? Math.ceil(now.ways / cols) : now.sets;
    const L = now.sets === 1 ? 4 : 46, cw = Math.min((k.w - L - 4) / cols, 130), ch = Math.min((k.h - 30) / rows, 34);
    for (let r = 0; r < rows; r++) {
      if (now.sets > 1 && (ch >= 13 || r % 2 === 0)) k.text(`set ${r}`, 4, y0 + r * ch + ch / 2, { color: now.last?.set === r ? c.ink : c.ink2, base: 'middle', size: 12, weight: now.last?.set === r ? 650 : 400 });
      for (let q = 0; q < cols; q++) {
        const line = now.sets === 1 ? now.cache[0][r * cols + q] : now.cache[r][q];
        const px = L + q * cw, py = y0 + r * ch, cur = line != null && line === now.last?.line;
        y.fillStyle = line == null ? c.surface : cur ? lab.mix(c.bg, now.last.hit ? c.c1 : c.c2, 0.45) : lab.mix(c.bg, c.ink3, 0.16);
        y.fillRect(px + 1, py + 1, cw - 2, ch - 2);
        if (cur) { y.strokeStyle = c.ink; y.lineWidth = 2; y.strokeRect(px + 1.5, py + 1.5, cw - 3, ch - 3); }
        if (line == null || ch < 13) continue;
        const row = Math.floor((line * PER) / pitch), from = (line * PER) % pitch;
        k.text(cw > 86 ? `row ${row}, ${from}-${from + 3}` : `r${row}${cw > 52 ? `:${from}` : ''}`, px + cw / 2, py + ch / 2 + 0.5, { align: 'center', base: 'middle', size: 12, color: c.ink });
      }
    }
    if (!narrow && rows * ch + y0 + 22 < k.h) k.text(now.sets === 1 ? 'most recent first; the last is evicted' : 'each set: most recent left; the right one is evicted', 4, y0 + rows * ch + 18, { size: 12, color: c.ink2 });
    so(`${now.misses} misses in ${step} reads`);
    full(`${all.misses} misses in ${N * N} (${Math.round((100 * all.misses) / (N * N))}%)`);
    cost(`${((all.hits * HIT + all.misses * MISS) / 1000).toFixed(1)} µs`);
  });
  lab.loop((dt) => {
    clock += dt * 14;
    if (clock >= 1) { step += Math.floor(clock); clock %= 1; }
    if (step >= N * N) { step = N * N; lab.play(false); }
  }, { autoplay: false });
  lab.button('Step', () => { lab.play(false); step = step >= N * N ? 1 : step + 1; });
  lab.button('Restart', () => { restart(); lab.play(true); });
}
