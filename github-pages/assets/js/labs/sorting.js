// Four comparison sorts run on the same array. Each sort is executed for real on
// an instrumented copy; every comparison and every array write is logged, and the
// figure replays the logs in lockstep, one comparison per step for each algorithm.
function record(input, sort) {
  const a = input.slice(), log = [];
  let cmp = 0;
  sort({
    n: a.length,
    get: (i) => a[i],
    /** Compare two values (counted); i and j are the slots to highlight. */
    less(x, y, i, j) { cmp++; log.push([-1, i, j]); return x < y; },
    set(i, v) { a[i] = v; log.push([i, v]); },
    swap(i, j) { const t = a[i]; this.set(i, a[j]); this.set(j, t); },
  });
  return { log, cmp, sorted: a.every((v, i) => !i || a[i - 1] <= v) };
}

export const SORTS = {
  Insertion(t) {
    for (let i = 1; i < t.n; i++) {
      const x = t.get(i);
      let j = i;
      while (j > 0 && t.less(x, t.get(j - 1), j, j - 1)) { t.set(j, t.get(j - 1)); j--; }
      if (j !== i) t.set(j, x);
    }
  },
  Merge(t) {
    const go = (lo, hi) => {
      if (hi - lo < 2) return;
      const mid = (lo + hi) >> 1;
      go(lo, mid); go(mid, hi);
      const buf = [];
      for (let i = lo; i < hi; i++) buf.push(t.get(i));
      const m = mid - lo, e = hi - lo;
      let i = 0, j = m, k = lo;
      while (i < m && j < e) t.set(k++, t.less(buf[j], buf[i], lo + j, k) ? buf[j++] : buf[i++]);
      while (i < m) t.set(k++, buf[i++]);
      while (j < e) t.set(k++, buf[j++]);
    };
    go(0, t.n);
  },
  Quick(t) { // Lomuto partition, last element as pivot: the textbook version, traps included
    const go = (lo, hi) => {
      if (lo >= hi) return;
      const p = t.get(hi);
      let s = lo;
      for (let i = lo; i < hi; i++) if (t.less(t.get(i), p, i, hi)) { if (i !== s) t.swap(i, s); s++; }
      if (s !== hi) t.swap(s, hi);
      go(lo, s - 1); go(s + 1, hi);
    };
    go(0, t.n - 1);
  },
  Heap(t) {
    const down = (i, n) => {
      for (;;) {
        let c = 2 * i + 1;
        if (c >= n) return;
        if (c + 1 < n && t.less(t.get(c), t.get(c + 1), c, c + 1)) c++;
        if (!t.less(t.get(i), t.get(c), i, c)) return;
        t.swap(i, c); i = c;
      }
    };
    for (let i = (t.n >> 1) - 1; i >= 0; i--) down(i, t.n);
    for (let e = t.n - 1; e > 0; e--) { t.swap(0, e); down(0, e); }
  },
};

export function data(kind, n, random) {
  const a = Array.from({ length: n }, (_, i) => i + 1);
  if (kind === 'reversed') return a.reverse();
  if (kind === 'sorted') return a;
  if (kind === 'few') return a.map(() => Math.ceil(random() * 4) * n / 4);
  if (kind === 'nearly') { // a few neighbours two apart swapped
    for (let k = 0; k < Math.round(n / 8); k++) { const i = Math.floor(random() * (n - 2)); [a[i], a[i + 2]] = [a[i + 2], a[i]]; }
    return a;
  }
  for (let i = n - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
}
export const run = (name, input) => record(input, SORTS[name]);

export default function (lab) {
  const s = lab.canvas({ aspect: 0.56, minHeight: 340, maxHeight: 460, label: 'Bars being sorted by insertion, merge, quick and heap sort at the same number of comparisons' });
  const names = Object.keys(SORTS);
  let runs, step, most, seed = 3, ended = false;
  const kind = lab.select({ label: 'Starting order', value: 'random', options: [['random', 'Random'], ['nearly', 'Nearly sorted'], ['sorted', 'Already sorted'], ['reversed', 'Reversed'], ['few', 'Four distinct values']], onChange: () => restart() });
  const size = lab.slider({ label: 'Items', min: 16, max: 64, step: 4, value: 40, onInput: () => restart() });
  const scrub = lab.slider({ label: 'Comparisons so far', min: 0, max: 100, step: 1, value: 0, onInput: (v) => { lab.play(false); seek(v); } });
  const lower = lab.readout('Fewest possible in the worst case, log₂ n!');
  const all = lab.readout('All pairs, n(n−1)/2');

  function restart() {
    const n = size.value, input = data(kind.value, n, lab.rng(seed));
    runs = names.map((name) => ({ name, input, ...run(name, input) }));
    most = Math.max(...runs.map((r) => r.cmp));
    scrub.input.max = most;
    let bits = 0;
    for (let i = 2; i <= n; i++) bits += Math.log2(i);
    lower(Math.ceil(bits)); all(n * (n - 1) / 2);
    ended = false;
    seek(0);
  }
  function seek(v) { step = v; scrub.value = Math.floor(v); }

  // Array contents and highlighted slots after k comparisons (and the writes that follow the k-th).
  function state(r, k) {
    const a = r.input.slice();
    let seen = 0, hot = [];
    for (const op of r.log) {
      if (op[0] === -1) { if (seen === k) break; seen++; hot = [op[1], op[2]]; } else a[op[0]] = op[1];
    }
    return { a, hot, seen };
  }

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear();
    const gap = 22, W = (s.w - gap) / 2, H = (s.h - 14) / 2;
    runs.forEach((r, i) => {
      const x0 = (i % 2) * (W + gap), y0 = (i >> 1) * (H + 14);
      const { a, hot, seen } = state(r, Math.floor(step));
      const done = seen >= r.cmp;
      s.text(r.name, x0, y0 + 14, { weight: 650, size: 14 });
      s.text(`${seen}${done ? ' ✓ done' : ''}`, x0 + W, y0 + 14, { align: 'right', color: done ? c.c6 : c.ink2, weight: done ? 650 : 400 });
      const n = a.length, w = W / n, top = y0 + 24, h = H - 26;
      a.forEach((v, j) => {
        const bh = Math.max(2, (v / n) * h);
        ctx.fillStyle = !done && hot.includes(j) ? c.c2 : done ? c.c6 : c.c1;
        ctx.globalAlpha = !done && hot.includes(j) ? 1 : 0.72;
        ctx.fillRect(x0 + j * w, top + h - bh, Math.max(1, w - (w > 5 ? 1.5 : 0.7)), bh);
      });
      ctx.globalAlpha = 1;
      ctx.strokeStyle = c.line2; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x0, top + h + 0.5); ctx.lineTo(x0 + W, top + h + 0.5); ctx.stroke();
    });
  });
  restart();
  if (lab.reducedMotion) seek(100);
  lab.loop((dt) => {
    if (ended || step >= most) { ended = false; seek(0); }
    seek(Math.min(most, step + dt * most / 14)); // the slowest sort takes 14 s
    if (step >= most) { ended = true; lab.play(false); }
  });
  lab.button('New data', () => { seed++; restart(); });
}
