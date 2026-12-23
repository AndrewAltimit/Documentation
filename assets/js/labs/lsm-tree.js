// One stream of writes fed to two real (small) LSM engines, leveled and size-tiered.
// Memtable 32 entries, SSTables of up to 64 entries, 2,048 possible keys.
// Leveled: 4 overlapping L0 files trigger a merge into L1; L1 holds 128 entries and each
// level below holds T times more; an oversized level pushes one file (round robin, as in
// LevelDB) into the overlapping files of the next. Tiered: T runs on a level merge into one
// run on the next level.
export const MEM = 32, FILE = 64, KEYS = 2048, L0_TRIGGER = 4, L1_CAP = 128;

const split = (run) => { const out = []; for (let i = 0; i < run.length; i += FILE) out.push(run.slice(i, i + FILE)); return out; };
/** k-way merge that keeps only the newest version of each key. Entries are [key, seq]. */
function merge(runs) {
  const newest = new Map();
  for (const run of runs) for (const [k, seq] of run) if (!(newest.get(k) > seq)) newest.set(k, seq);
  return [...newest].sort((a, b) => a[0] - b[0]);
}
const overlaps = (f, lo, hi) => f[0][0] <= hi && f[f.length - 1][0] >= lo;

export class Engine {
  /** levels[i] is a list of runs, newest first; a run is a list of sorted files. */
  constructor(kind, T) { Object.assign(this, { kind, T, mem: new Map(), levels: [[]], written: 0, user: 0, cursor: [], fresh: new Set(), latest: new Map(), last: '' }); }

  put(key, seq) {
    this.user++;
    this.mem.set(key, seq); this.latest.set(key, seq);
    if (this.mem.size < MEM) return false;
    this.fresh = new Set();
    const file = [...this.mem].sort((a, b) => a[0] - b[0]);
    this.mem = new Map();
    this.levels[0].unshift(this.store([file]));
    this.last = 'flush';
    if (this.kind === 'leveled') this.level(); else this.tier();
    return true;
  }
  store(files) { for (const f of files) { this.written += f.length; this.fresh.add(f); } return files; }

  tier() {
    for (let i = 0; i < this.levels.length && this.levels[i].length >= this.T; i++) {
      const run = merge(this.levels[i].map((r) => r.flat()));
      this.levels[i] = [];
      (this.levels[i + 1] ||= []).unshift(this.store(split(run)));
      this.last = `flush, then merge into L${i + 1}`;
    }
  }
  level() {
    if (this.levels[0].length >= L0_TRIGGER) { this.into(1, this.levels[0].flat()); this.levels[0] = []; }
    for (let i = 1; i < this.levels.length; i++) {
      const cap = L1_CAP * this.T ** (i - 1);
      while (this.levels[i][0].reduce((n, f) => n + f.length, 0) > cap) {
        const files = this.levels[i][0];
        const at = files.findIndex((f) => f[0][0] > (this.cursor[i] ?? -1));
        const [f] = files.splice(Math.max(at, 0), 1);
        this.cursor[i] = f[0][0];
        this.into(i + 1, [f]);
      }
    }
  }
  into(i, incoming) {
    const lo = Math.min(...incoming.map((f) => f[0][0])), hi = Math.max(...incoming.map((f) => f[f.length - 1][0]));
    const files = (this.levels[i] ||= [[]])[0];
    const hit = files.filter((f) => overlaps(f, lo, hi));
    // A single file that overlaps nothing is moved by metadata alone, as LevelDB does.
    const out = hit.length || incoming.length > 1 ? this.store(split(merge([...incoming, ...hit]))) : incoming;
    this.levels[i][0] = [...files.filter((f) => !hit.includes(f)), ...out].sort((a, b) => a[0][0] - b[0][0]);
    this.last = `flush, then merge into L${i}`;
  }

  /** Files examined, newest first, until the key is found: [level, file, found]. */
  probe(key) {
    const path = [];
    if (this.mem.has(key)) return path;
    for (let i = 0; i < this.levels.length; i++) for (const run of this.levels[i]) {
      const f = run.find((x) => overlaps(x, key, key));
      if (!f) continue;
      const found = f.some((e) => e[0] === key);
      path.push([i, f, found]);
      if (found) return path;
    }
    return path;
  }
  get stored() { return this.levels.flat(2).reduce((n, f) => n + f.length, 0); }
  amps() {
    const keys = [...this.latest.keys()].filter((k) => !this.mem.has(k));
    let probes = 0, n = 0;
    for (let i = 0; i < keys.length; i += Math.max(1, Math.floor(keys.length / 80))) { probes += this.probe(keys[i]).length; n++; }
    const live = new Set(this.levels.flat(3).map((e) => e[0])).size;
    return { write: this.written / this.user, read: n ? probes / n : 0, space: live ? this.stored / live : 1 };
  }
}

export const WORKLOADS = {
  uniform: (r) => Math.floor(r() * KEYS),
  hot: (r) => (r() < 0.9 ? Math.floor(r() * KEYS * 0.1) * 10 : Math.floor(r() * KEYS)),
};
const LIMIT = 16000;

export default function (lab) {
  const panes = lab.row(2);
  const views = panes.map((parent, i) => lab.canvas({ parent, height: 320, label: `${i ? 'Size-tiered' : 'Leveled'} tree: every SSTable drawn across the key range it covers` }));
  const plots = lab.row(3).map((parent, i) => lab.canvas({ parent, height: 190, label: `${['Write', 'Read', 'Space'][i]} amplification against writes, for both strategies` }));
  let engines, rand, n, hist;
  const load = lab.select({ label: 'Workload', value: 'uniform', options: [['uniform', 'Random keys'], ['hot', '90% of writes to 10% of keys']], onChange: () => reset() });
  const T = lab.slider({ label: 'Size ratio T', min: 2, max: 10, step: 1, value: 4, onInput: () => reset() });
  const look = lab.slider({ label: 'Look up key', min: 0, max: KEYS - 1, step: 1, value: 1200, format: (v) => String(v) });
  const bloom = lab.toggle({ label: 'Bloom filters (1% false positives)' });
  lab.legend([['c1', 'Leveled, current versions'], ['c2', 'Size-tiered, current versions'], ['c3', 'Overwritten versions, still on disk'], ['accent', 'Outline: written by the last flush']]);
  const outN = lab.readout('Writes');
  const outs = ['Leveled', 'Size-tiered'].map((x) => lab.readout(`${x} write / read / space`));

  function write(k) {
    for (let i = 0; i < k && n < LIMIT; i++) {
      const key = WORKLOADS[load.value](rand);
      let flushed = false;
      for (const e of engines) flushed = e.put(key, n) || flushed;
      n++;
      if (!flushed) continue;
      hist.push([n, ...engines.map((e) => e.amps())]);
      // Reads saw-tooth with every flush and merge, so show the mean over the last 2,048 writes.
      const recent = hist.slice(-64);
      [1, 2].forEach((j) => { hist[hist.length - 1][j].avg = recent.reduce((a, h) => a + h[j].read, 0) / recent.length; });
    }
  }
  function flushOne() { const h = hist.length; while (hist.length === h && n < LIMIT) write(1); }
  function reset() { engines = [new Engine('leveled', T.value), new Engine('tiered', T.value)]; rand = lab.rng(7); n = 0; hist = []; write(5000); }
  const reads = (p) => (bloom.value ? (p ? 1 + 0.01 * (p - 1) : 0) : p);

  function tree(s, e, name, live) {
    const c = lab.colors, ctx = s.clear();
    const L = 34, R = s.w - 44, X = (k) => L + ((R - L) * k) / KEYS;
    s.text(name, L, 16, { weight: 650 });
    s.text(`last step: ${e.last}`, R + 40, 16, { align: 'right', size: 12, color: c.ink2 });
    s.text('RAM', 2, 40, { size: 12, color: c.ink2 });
    ctx.fillStyle = c.grid; ctx.fillRect(L, 30, R - L, 12);
    ctx.fillStyle = live; ctx.fillRect(L, 30, ((R - L) * e.mem.size) / MEM, 12);
    s.text(`${e.mem.size}/${MEM}`, R + 5, 41, { size: 12, color: c.ink2 });
    const rows = e.levels.reduce((a, l) => a + Math.max(l.length, 1), 0), gaps = e.levels.length * 9;
    const h = Math.min(26, (s.h - 78 - gaps) / rows);
    const path = e.probe(look.value);
    let y = 56;
    e.levels.forEach((runs, i) => {
      const top = y;
      (runs.length ? runs : [[]]).forEach((run) => {
        ctx.fillStyle = c.grid; ctx.fillRect(L, y + h / 2 - 0.5, R - L, 1);
        for (const f of run) {
          const x = X(f[0][0]), w = Math.max(X(f[f.length - 1][0]) - x - 1, 1.5), bh = Math.max(h - 2, 3);
          const old = f.filter(([k, q]) => e.latest.get(k) !== q).length / f.length;
          const hit = path.find((p) => p[1] === f);
          ctx.globalAlpha = hit ? 1 : 0.55;
          ctx.fillStyle = live; ctx.fillRect(x, y, w, bh);
          ctx.fillStyle = c.c3; ctx.fillRect(x, y + bh * (1 - old), w, bh * old);
          ctx.globalAlpha = 1;
          if (e.fresh.has(f)) { ctx.strokeStyle = c.accent; ctx.lineWidth = 1.5; ctx.strokeRect(x, y, w, bh); }
        }
        y += h;
      });
      s.text(`L${i}`, 8, (top + y) / 2 + 4, { size: 12, color: c.ink2 });
      s.text(String(runs.flat(2).length), R + 5, (top + y) / 2 + 4, { size: 12, color: c.ink2 });
      y += 9;
    });
    const kx = X(look.value);
    ctx.strokeStyle = c.ink; ctx.lineWidth = 1.5; ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(kx, 48); ctx.lineTo(kx, y); ctx.stroke(); ctx.setLineDash([]);
    const msg = e.mem.has(look.value) ? 'found in the memtable' : path.length && path[path.length - 1][2] ? `found after ${path.length} file${path.length > 1 ? 's' : ''}` : `absent: ${path.length} files checked`;
    s.text(`key ${look.value}: ${msg}`, L, y + 10, { size: 12, color: c.ink });
    s.text('entries', R + 40, y + 10, { size: 12, color: c.ink2, align: 'right' });
  }

  reset();
  lab.draw(() => {
    const c = lab.colors;
    tree(views[0], engines[0], 'Leveled', c.c1);
    tree(views[1], engines[1], 'Size-tiered', c.c2);
    ['write', 'read', 'space'].forEach((key, i) => {
      const g = plots[i]; g.clear();
      const val = (h, j) => (key === 'read' ? reads(h[j].avg) : h[j][key]);
      const top = Math.max(2, ...hist.map((h) => Math.max(val(h, 1), val(h, 2)))) * 1.1;
      const p = g.plot({ x: [0, LIMIT], y: [0, top], xticks: 3, yticks: 4, xfmt: (v) => (v ? `${v / 1000}k` : '0'), xlabel: 'writes', ylabel: ['Write: entries written per write', 'Read: files per lookup (mean)', 'Space: entries stored per live key'][i] });
      p.line(hist.map((h) => [h[0], val(h, 1)]), { color: c.c1 });
      p.line(hist.map((h) => [h[0], val(h, 2)]), { color: c.c2 });
    });
    outN(n.toLocaleString('en-US'));
    const h = hist[hist.length - 1];
    [1, 2].forEach((j) => outs[j - 1](`${h[j].write.toFixed(1)} / ${reads(h[j].avg).toFixed(2)} / ${h[j].space.toFixed(2)}`));
  });
  let carry = 0;
  lab.loop((dt) => { carry += dt * 400; const k = Math.floor(carry); carry -= k; write(k); if (n >= LIMIT) lab.play(false); }, { autoplay: false });
  lab.button('Next flush', flushOne);
  lab.button('Restart', reset);
}
