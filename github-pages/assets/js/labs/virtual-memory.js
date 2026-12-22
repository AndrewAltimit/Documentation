// A small paged machine: 18-bit virtual addresses, 4 KiB pages, a two-level page table (3 + 3 index bits),
// a fully associative LRU TLB with 4 entries and 10 physical frames with LRU replacement to swap.
// Costs are round figures for the counters: 1 ns hit, +20 ns walk, 1 us minor fault, 100 us major fault.
const TLB = 4, FRAMES = 10;
const COST = { hit: 1, walk: 21, minor: 1000, major: 100000 };
const REGIONS = [
  { name: 'text', from: 0, to: 2, perm: 'r-x' },
  { name: 'heap', from: 16, to: 31, perm: 'rw-' },
  { name: 'stack', from: 62, to: 63, perm: 'rw-' },
];
const region = (vpn) => REGIONS.find((r) => vpn >= r.from && vpn <= r.to);
const bin = (x, n) => x.toString(2).padStart(n, '0');

export class Machine {
  constructor() { this.clock = 0; this.pt = new Map(); this.frames = Array(FRAMES).fill(null); this.tlb = []; this.history = []; this.last = null; }
  access(vpn, write, offset = 0) {
    this.clock++;
    const r = region(vpn), out = { vpn, write, offset };
    if (!r || (write && !r.perm.includes('w'))) { this.last = { ...out, kind: 'segv', why: r ? 'the region is mapped read-only' : 'no region covers this address' }; return this.last; }
    const e = this.tlb.findIndex((t) => t.vpn === vpn);
    if (e >= 0) out.kind = 'hit';
    else {
      const pte = this.pt.get(vpn);
      if (pte?.pfn != null) out.kind = 'walk';
      else {
        out.kind = pte?.swapped ? 'major' : 'minor';
        let pfn = this.frames.indexOf(null);
        if (pfn < 0) { // evict the least recently used page, and shoot down its translation
          pfn = this.frames.reduce((b, f, i) => (f.used < this.frames[b].used ? i : b), 0);
          const old = this.frames[pfn];
          out.evicted = old.vpn;
          this.pt.set(old.vpn, { swapped: true });
          this.tlb = this.tlb.filter((t) => t.vpn !== old.vpn);
        }
        this.frames[pfn] = { vpn, used: 0, dirty: false };
        this.pt.set(vpn, { pfn });
      }
    }
    const { pfn } = this.pt.get(vpn);
    this.tlb = [{ vpn, pfn }, ...this.tlb.filter((t) => t.vpn !== vpn)].slice(0, TLB);
    this.frames[pfn].used = this.clock;
    if (write) this.frames[pfn].dirty = true;
    out.pfn = pfn;
    this.history.push(out.kind); if (this.history.length > 200) this.history.shift();
    this.last = out;
    return out;
  }
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const top = lab.canvas({ parent: left, height: 372, label: 'Virtual address split into fields, and the page table as an eight by eight grid' });
  const mem = lab.canvas({ parent: right, height: 372, label: 'TLB entries, physical frames and the outcome of the last access' });
  const pattern = lab.select({ label: 'Access pattern', options: [['loop', 'Loop over the set'], ['random', 'Random in the set'], ['local', 'Random, 90% to 3 pages']], onChange: warm });
  const size = lab.slider({ label: 'Working set', min: 1, max: 16, step: 1, value: 6, format: (v) => `${v} page${v > 1 ? 's' : ''}`, onInput: warm });
  const write = lab.toggle({ label: 'Accesses are writes' });
  const rate = lab.readout('Last 200: TLB hit / walk / fault');
  const cost = lab.readout('Average cost');
  let m, rand, i, clock = 0;

  function next() {
    const n = size.value;
    let k = i++ % n;
    if (pattern.value === 'random') k = Math.floor(rand() * n);
    if (pattern.value === 'local') k = Math.floor(rand() * (rand() < 0.9 ? Math.min(3, n) : n));
    m.access(16 + k, write.value, Math.floor(rand() * 512) * 8);
  }
  function warm() { m = new Machine(); rand = lab.rng(7); i = 0; for (let k = 0; k < size.value + 2; k++) next(); }
  warm();

  const grid = () => { const x = 70, cell = Math.min(34, (top.w - x - 6) / 8); return { x, y: 118, cell, h: 30 }; };
  top.pointer({ onDown(px, py) {
    const q = grid(), col = Math.floor((px - q.x) / q.cell), row = Math.floor((py - q.y) / q.h);
    if (col < 0 || col > 7 || row < 0 || row > 7) return false;
    lab.play(false); m.access(row * 8 + col, write.value, Math.floor(rand() * 512) * 8);
    return true;
  } });

  lab.draw(() => {
    const c = lab.colors, a = m.last, dir = a.vpn >> 3, idx = a.vpn & 7;
    let ctx = top.clear();
    top.text(`${a.write ? 'write' : 'read'} 0x${((a.vpn << 12) | a.offset).toString(16).padStart(5, '0')}`, 4, 18, { weight: 650, size: 15 });
    const f = Math.min(1, top.w / 330);
    [[bin(dir, 3), 'directory', c.c1, 72], [bin(idx, 3), 'table', c.c2, 62], [bin(a.offset, 12), 'offset in page', c.ink3, 150]].reduce((x, [bits, name, color, w]) => {
      ctx.strokeStyle = color; ctx.lineWidth = 1.8; ctx.strokeRect(x + 1, 30, w * f, 26);
      top.text(bits, x + 1 + (w * f) / 2, 48, { align: 'center', size: 14 });
      top.text(name, x + 1 + (w * f) / 2, 72, { align: 'center', size: 12, color: c.ink2 });
      return x + w * f + 8;
    }, 2);
    const q = grid();
    top.text('Page table (click an entry to touch that page)', 4, 100, { color: c.ink2 });
    for (let r = 0; r < 8; r++) {
      const y = q.y + r * q.h;
      const live = [...m.pt.keys()].some((v) => v >> 3 === r);
      const on = a.kind !== 'hit' && r === dir;
      top.text(bin(r, 3), 6, y + q.h / 2, { base: 'middle', size: 12, color: r === dir ? c.c1 : c.ink2, weight: r === dir ? 650 : 400 });
      ctx.lineWidth = on ? 2.4 : 1.2; ctx.strokeStyle = on ? c.c1 : live ? c.line2 : c.line; ctx.setLineDash(live ? [] : [3, 3]);
      ctx.strokeRect(32, y + 4, 26, q.h - 8); ctx.setLineDash([]);
      if (live) top.arrow(50, y + q.h / 2, q.x - 1, y + q.h / 2, on ? c.c1 : c.ink3, 1.4, 6);
      for (let k = 0; k < 8; k++) {
        const v = r * 8 + k, x = q.x + k * q.cell, reg = region(v), pte = m.pt.get(v);
        if (reg) { ctx.fillStyle = pte?.pfn != null ? lab.mix(c.bg, c.c3, 0.28) : pte?.swapped ? lab.mix(c.bg, c.c4, 0.3) : c.surface; ctx.fillRect(x + 1.5, y + 2, q.cell - 3, q.h - 4); }
        ctx.lineWidth = v === a.vpn ? 2.6 : 1; ctx.strokeStyle = v === a.vpn ? (a.kind === 'segv' ? c.c8 : c.c2) : reg ? c.line2 : c.line;
        if (!reg && v !== a.vpn) { ctx.globalAlpha = 0.6; }
        ctx.strokeRect(x + 1.5, y + 2, q.cell - 3, q.h - 4); ctx.globalAlpha = 1;
        const t = pte?.pfn != null ? String(pte.pfn) : pte?.swapped ? 'sw' : reg ? '-' : '';
        top.text(t, x + q.cell / 2, y + q.h / 2 + 1, { align: 'center', base: 'middle', color: pte ? c.ink : c.ink2 });
      }
    }

    if (top.w > q.x + 8 * q.cell + 46) for (const r of REGIONS) top.text(r.name, q.x + 8 * q.cell + 8, q.y + ((r.from >> 3) + (r.to >> 3) + 1) * q.h / 2, { base: 'middle', color: c.ink2 });

    ctx = mem.clear();
    const W = mem.w;
    mem.text(`TLB: ${TLB} entries`, 4, 18, { color: c.ink2 });
    const tw = (W - 8) / TLB;
    for (let k = 0; k < TLB; k++) {
      const e = m.tlb[k], x = 4 + k * tw, on = e && e.vpn === a.vpn && a.kind !== 'segv';
      ctx.fillStyle = on ? lab.mix(c.bg, a.kind === 'hit' ? c.c3 : c.c2, 0.25) : c.surface; ctx.fillRect(x + 1, 28, tw - 4, 40);
      ctx.lineWidth = on ? 2.2 : 1; ctx.strokeStyle = on ? (a.kind === 'hit' ? c.c3 : c.c2) : c.line2; ctx.strokeRect(x + 1, 28, tw - 4, 40);
      if (e) mem.text(`${bin(e.vpn >> 3, 3)} ${bin(e.vpn & 7, 3)}`, x + tw / 2 - 1, 45, { align: 'center', size: 12 });
      if (e) mem.text(`frame ${e.pfn}`, x + tw / 2 - 1, 61, { align: 'center', size: 12, color: c.ink2 });
    }
    mem.text(`Physical memory: ${FRAMES} frames`, 4, 100, { color: c.ink2 });
    const fw = (W - 8) / 5;
    m.frames.forEach((fr, k) => {
      const x = 4 + (k % 5) * fw, y = 110 + Math.floor(k / 5) * 58, on = a.pfn === k;
      ctx.fillStyle = fr ? lab.mix(c.bg, c.c3, on ? 0.3 : 0.12) : c.surface; ctx.fillRect(x + 1, y, fw - 4, 50);
      ctx.lineWidth = on ? 2.4 : 1; ctx.strokeStyle = on ? c.c3 : c.line2; ctx.strokeRect(x + 1, y, fw - 4, 50);
      mem.text(String(k), x + 6, y + 15, { size: 12, color: c.ink2 });
      if (fr?.dirty) mem.text('dirty', x + fw - 7, y + 15, { size: 12, color: c.ink2, align: 'right' });
      mem.text(fr ? `${bin(fr.vpn >> 3, 3)} ${bin(fr.vpn & 7, 3)}` : 'free', x + fw / 2, y + 37, { align: 'center', color: fr ? c.ink : c.ink2 });
    });
    const say = {
      hit: ['TLB hit', 'No page-table access at all.', c.c3],
      walk: ['TLB miss, page walk', 'Two table reads find the frame; now cached.', c.c2],
      minor: ['Minor fault', 'First touch: the kernel supplies a zeroed frame.', c.c1],
      major: ['Major fault', 'The page was swapped out: read it back.', c.c4],
      segv: ['Segmentation fault', `SIGSEGV: ${a.why}.`, c.c8],
    }[a.kind];
    ctx.fillStyle = say[2]; ctx.fillRect(4, 246, 5, 84);
    mem.text(say[0], 18, 264, { weight: 650, size: 16 });
    const words = say[1].split(' '); let line = '', y = 286;
    mem.font(13);
    for (const w of words) { if (ctx.measureText(`${line} ${w}`).width > W - 26) { mem.text(line, 18, y); line = ''; y += 18; } line = line ? `${line} ${w}` : w; }
    mem.text(line, 18, y);
    if (a.evicted != null) mem.text(`Evicted page ${bin(a.evicted >> 3, 3)} ${bin(a.evicted & 7, 3)} to make room.`, 18, y + 18, { color: c.ink2 });

    const n = m.history.length || 1, count = (k) => m.history.filter((h) => h === k).length, pc = (x) => `${Math.round((100 * x) / n)}%`;
    rate(`${pc(count('hit'))} / ${pc(count('walk'))} / ${pc(count('minor') + count('major'))}`);
    const ns = m.history.reduce((t, h) => t + COST[h], 0) / n;
    cost(ns < 1000 ? `${ns.toFixed(ns < 10 ? 1 : 0)} ns` : `${(ns / 1000).toFixed(1)} µs`);
  });
  lab.loop((dt) => { clock += dt; if (clock > 0.22) { clock = 0; next(); } }, { autoplay: false });
  lab.button('Step', () => { lab.play(false); next(); });
  lab.button('Run 200', () => { for (let k = 0; k < 200; k++) next(); });
  lab.button('Reset', warm);
}
