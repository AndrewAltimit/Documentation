// Three scaling laws from one description of a program.
//   Amdahl     S(N) = 1 / (s + (1 - s)/N)                       fixed amount of work
//   Gustafson  S(N) = s + (1 - s) N                             fixed time, work grows with N
//   Universal scalability law (Gunther)
//              C(N) = N / (1 + s (N - 1) + k N (N - 1))         k: cost of keeping each pair of workers coherent
// With k = 0 the USL is exactly Amdahl's law, so one serial fraction s drives all three.
const MAX = 256;
export const amdahl = (s, n) => 1 / (s + (1 - s) / n);
export const gustafson = (s, n) => s + (1 - s) * n;
export const usl = (s, k, n) => n / (1 + s * (n - 1) + k * n * (n - 1));
export const peak = (s, k) => (k > 0 ? Math.sqrt((1 - s) / k) : Infinity);

export default function (lab) {
  const [a, b] = lab.row(2);
  const g = lab.canvas({ parent: a, aspect: 0.9, maxHeight: 400, label: 'Speedup against number of cores under three laws, log-log axes' });
  const h = lab.canvas({ parent: b, aspect: 0.9, maxHeight: 400, label: 'Where the time goes: serial work, parallel work and coordination on the chosen number of cores' });
  const ser = lab.slider({ label: 'Serial fraction', min: 0, max: 0.3, step: 0.005, value: 0.05, format: (v) => `${(100 * v).toFixed(1)}%` });
  const coh = lab.slider({ label: 'Coordination cost per pair', min: 0, max: 40, step: 1, value: 4, format: (v) => `${(v / 100).toFixed(2)}%` });
  const cores = lab.slider({ label: 'Cores', min: 0, max: 8, step: 0.25, value: 5, format: (v) => String(Math.round(2 ** v)) });
  lab.legend([['c1', 'Amdahl: same work'], ['c3', 'Gustafson: work grows with the machine'], ['c2', 'With coordination (USL)']]);
  const r1 = lab.readout('Amdahl'), r3 = lab.readout('Gustafson'), r2 = lab.readout('With coordination'), lim = lab.readout('Amdahl limit'), pk = lab.readout('Best core count');
  g.pointer({ sideways: true, onDown: (x) => set(x), onMove: (x) => set(x) });
  let inv = null;
  function set(x) { if (inv) cores.value = lab.clamp(Math.log2(inv(x)), 0, 8); }

  lab.draw(() => {
    const c = lab.colors, s = ser.value, k = coh.value / 1e4, n = Math.round(2 ** cores.value);
    const A = amdahl(s, n), G = gustafson(s, n), U = usl(s, k, n);
    g.clear();
    // Powers of two on a log axis: plot log2 of both quantities on linear axes.
    const lg = Math.log2, t = [0, 2, 4, 6, 8];
    const p = g.plot({ x: [0, 8], y: [0, 8], xlabel: 'cores', ylabel: 'speedup', xticks: t, yticks: t, xfmt: (v) => String(2 ** v), yfmt: (v) => String(2 ** v) });
    inv = (x) => 2 ** p.invX(x);
    p.line((v) => v, { color: c.ink3, width: 1.5, dash: [5, 5] });
    p.line((v) => lg(gustafson(s, 2 ** v)), { color: c.c3 });
    p.line((v) => lg(amdahl(s, 2 ** v)), { color: c.c1, width: 2.5 });
    p.line((v) => lg(usl(s, k, 2 ** v)), { color: c.c2, width: 2.5 });
    if (s > 0 && 1 / s < MAX) p.hline(lg(1 / s), { label: `limit ${lab.fmt(1 / s)}`, color: c.c1 });
    p.vline(lg(n));
    p.points([[lg(n), lg(G)]], { color: c.c3 }); p.points([[lg(n), lg(A)]], { color: c.c1 }); p.points([[lg(n), Math.max(lg(U), 0)]], { color: c.c2 });

    // Bars: run time of the fixed job, in units of the one-core time. USL time = (1 + s(N-1) + kN(N-1)) / N.
    const x = h.clear(), L = 8, W = h.w - 16;
    h.text(`The same job, one core and ${n}`, L, 14, { weight: 600 });
    const serial = s, par = (1 - s) / n, wait = k * (n - 1), tot = serial + par + wait, scale = W / Math.max(1, tot);
    const bh = Math.min(38, h.h * 0.12);
    const bar = (y, parts) => { let px = L; for (const [v, col] of parts) { const w = v * scale; x.fillStyle = lab.mix(c.bg, col, 0.7); x.fillRect(px, y, w, bh); x.strokeStyle = c.bg; x.lineWidth = 1; x.strokeRect(px, y, w, bh); px += w; } return px; };
    const pct = (v) => `${(100 * v).toFixed(v < 0.1 ? 1 : 0)}%`;
    h.text('One core', L, 42, { color: c.ink2 });
    bar(50, [[s, c.c4], [1 - s, c.c1]]);
    const y2 = 50 + bh + 28;
    h.text(`${n} core${n > 1 ? 's' : ''}: ${pct(tot)} of the time`, L, y2 - 8, { color: c.ink2 });
    bar(y2, [[serial, c.c4], [par, c.c1], [wait, c.c2]]);
    const rows = [[c.c4, 'Serial: never shrinks', serial], [c.c1, 'Parallel share: shrinks as 1/N', par], [c.c2, 'Coordination: grows with N', wait]];
    let yy = y2 + bh + 30;
    rows.forEach(([col, name, v]) => {
      x.fillStyle = lab.mix(c.bg, col, 0.7); x.fillRect(L, yy - 11, 13, 13);
      h.text(name, L + 20, yy); h.text(pct(v), h.w - 8, yy, { align: 'right', weight: 600 }); yy += 24;
    });
    if (yy + 20 < h.h) {
      const big = rows.reduce((m, r) => (r[2] > m[2] ? r : m));
      h.text(`Largest part now: ${big[1].split(':')[0].toLowerCase()}`, L, yy + 10, { color: c.ink2 });
      if (yy + 40 < h.h) h.text(`Efficiency: ${pct(U / n)} of the cores' time is useful`, L, yy + 32, { color: c.ink2 });
    }
    const f = (v) => `${v.toFixed(v < 10 ? 2 : 1)}x`;
    r1(f(A)); r3(f(G)); r2(f(U));
    lim(s > 0 ? `${lab.fmt(1 / s)}x` : 'none');
    pk(k > 0 ? String(Math.max(1, Math.round(peak(s, k)))) : 'no peak');
  });
}
