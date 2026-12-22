// Speculative decoding: a draft proposes g tokens, the target verifies them in one pass.
// Each draft token is accepted independently with probability a (the model of Leviathan et al., 2023).
// Expected tokens per round = (1 - a^(g+1)) / (1 - a); round cost = 1 + c g target passes.
export const tokens = (a, g) => (a >= 0.9999 ? g + 1 : (1 - a ** (g + 1)) / (1 - a));
export const speedup = (a, g, c) => tokens(a, g) / (1 + c * g);

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.8, minHeight: 280, maxHeight: 340, label: 'Eight simulated rounds of draft, accept and reject' });
  const g = lab.canvas({ parent: right, aspect: 0.8, minHeight: 280, maxHeight: 340, label: 'Expected speedup against number of drafted tokens' });
  let seed = 3;
  const acc = lab.slider({ label: 'Acceptance rate', min: 0.1, max: 0.98, step: 0.01, value: 0.75, format: (v) => `${(100 * v).toFixed(0)}%` });
  const len = lab.slider({ label: 'Draft length', min: 1, max: 12, step: 1, value: 4, format: (v) => `${v} tokens` });
  const cost = lab.slider({ label: 'Draft cost', min: 0, max: 0.4, step: 0.01, value: 0.08, format: (v) => `${v.toFixed(2)} passes` });
  lab.button('Resample', () => { seed += 1; });
  lab.legend([['c1', 'Draft token accepted'], ['line-2', 'Rejected or never checked'], ['c2', 'Token from the target']]);
  const out = lab.readout('Tokens per target pass');
  const sp = lab.readout('Speedup');
  const best = lab.readout('Best draft length');

  lab.draw(() => {
    const c = lab.colors, a = acc.value, n = len.value, k = cost.value, rand = lab.rng(seed);
    s.clear();
    const { ctx } = s;
    const rows = 8, top = 26, h = (s.h - top - 6) / rows, x0 = 30, w = Math.min((s.w - x0 - 40) / 13, 30);
    s.text('round', 0, 14, { color: c.ink2, size: 12 });
    s.text('tokens gained', s.w, 14, { color: c.ink2, size: 12, align: 'right' });
    for (let r = 0; r < rows; r++) {
      const y = top + r * h, sz = Math.min(w - 3, h - 8);
      const u = Array.from({ length: 12 }, () => rand());          // same luck when the sliders move
      let ok = 0;
      while (ok < n && u[ok] < a) ok += 1;
      s.text(String(r + 1), 8, y + h / 2, { base: 'middle', color: c.ink2, size: 12 });
      for (let i = 0; i <= n; i++) {
        const x = x0 + i * w, yy = y + (h - sz) / 2;
        if (i < n) {
          ctx.fillStyle = i < ok ? c.c1 : c.line2;
          ctx.fillRect(x, yy, sz, sz);
          if (i >= ok) { ctx.strokeStyle = c.ink3; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(x + 5, yy + 5); ctx.lineTo(x + sz - 5, yy + sz - 5); ctx.stroke(); }
        }
        if (i === ok) { ctx.strokeStyle = c.c2; ctx.lineWidth = 3; ctx.strokeRect(x + 1, yy + 1, sz - 2, sz - 2); }
      }
      s.text(`+${ok + 1}`, s.w - 4, y + h / 2, { base: 'middle', align: 'right', weight: 650, size: 13 });
    }
    g.clear();
    const pts = Array.from({ length: 13 }, (_, i) => [i, speedup(a, i, k)]);
    const top2 = Math.max(2, ...pts.map((p) => p[1])) * 1.08;
    const p = g.plot({ x: [0, 12], y: [0, top2], xlabel: 'draft length (tokens)', ylabel: 'expected speedup (×)', xticks: [0, 2, 4, 6, 8, 10, 12] });
    p.hline(1, { label: 'no speculation' });
    p.line(pts, { color: c.accent });
    p.points(pts.slice(1), { color: c.accent, r: 3 });
    p.points([pts[n]], { color: c.accent, r: 7 });
    const b = pts.reduce((m, q) => (q[1] > m[1] ? q : m));
    out(tokens(a, n).toFixed(2));
    sp(`${pts[n][1].toFixed(2)}×`);
    best(b[0] ? `${b[0]} (${b[1].toFixed(2)}×)` : 'do not speculate');
  });
}
