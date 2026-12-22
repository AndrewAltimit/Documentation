// Grover search as an exact state-vector iteration on N amplitudes:
// oracle = sign flip on marked items, diffusion = inversion about the mean.
export default function (lab) {
  const s = lab.canvas({ aspect: 0.34, minHeight: 230, maxHeight: 300, label: 'Bar chart of the amplitude of every item, with the mean amplitude' });
  const g = lab.canvas({ aspect: 0.26, minHeight: 190, maxHeight: 230, label: 'Probability of measuring a marked item against number of iterations' });
  let psi, marked, half, before, t0 = -1;
  const size = lab.select({ label: 'Items N', options: ['8', '16', '32', '64'], value: '32', onChange: reset });
  const many = lab.slider({ label: 'Marked items M', min: 1, max: 4, step: 1, value: 1, format: (v) => String(v), onInput: reset });
  function reset() {
    const N = +size.value;
    marked = [11, 5, 26, 19].map((k) => k % N).filter((k, i, a) => a.indexOf(k) === i);
    for (let k = 1; marked.length < 4; k += 2) if (!marked.includes(k)) marked.push(k);
    marked = marked.slice(0, many.value);
    psi = new Float64Array(N).fill(1 / Math.sqrt(N)); half = 0; before = null;
  }
  const mean = () => psi.reduce((a, b) => a + b, 0) / psi.length;
  function advance() {
    before = psi.slice();
    if (half % 2 === 0) marked.forEach((k) => { psi[k] = -psi[k]; });
    else { const m = mean(); psi = psi.map((a) => 2 * m - a); }
    half++;
    if (lab.reducedMotion) return;
    t0 = performance.now();
    const tick = () => { lab.redraw(); if (performance.now() - t0 < 380) requestAnimationFrame(tick); };
    tick();
  }
  reset();
  // Open three iterations in, halfway through the fourth, so both operations are visible.
  for (let i = 0; i < 3; i++) { marked.forEach((k) => { psi[k] *= -1; }); const m = mean(); psi = psi.map((a) => 2 * m - a); }
  marked.forEach((k) => { psi[k] *= -1; }); half = 7;

  const next = lab.button('Next: diffusion', advance, { primary: true });
  lab.button('Start over', reset);
  lab.legend([['c2', 'Marked'], ['c1', 'Not marked'], ['ink3', 'Mean amplitude']]);
  const it = lab.readout('Iterations'), pr = lab.readout('Chance of success'), best = lab.readout('Best stopping point');

  lab.draw(() => {
    const c = lab.colors, N = psi.length, f = lab.clamp((performance.now() - t0) / 350, 0, 1);
    const show = Array.from(psi, (a, i) => (before && t0 > 0 ? before[i] + (a - before[i]) * f : a));
    next.textContent = half % 2 ? 'Next: diffusion' : 'Next: oracle';
    s.clear();
    const p = s.plot({ x: [-0.7, N - 0.3], y: [-1, 1], ylabel: 'amplitude', yticks: [-1, -0.5, 0, 0.5, 1], xticks: N > 16 ? [0, N / 4, N / 2, (3 * N) / 4, N - 1] : [0, N / 2, N - 1], xlabel: 'item' });
    const w = Math.max((p.box.w / N) * 0.72, 2);
    show.forEach((a, i) => { s.ctx.fillStyle = marked.includes(i) ? c.c2 : c.c1; s.ctx.fillRect(p.X(i) - w / 2, Math.min(p.Y(0), p.Y(a)), w, Math.abs(p.Y(a) - p.Y(0))); });
    const m = show.reduce((a, b) => a + b, 0) / N;
    p.hline(m, { color: c.ink3 });
    g.clear();
    const th = Math.asin(Math.sqrt(marked.length / N)), kmax = Math.max(10, Math.ceil(half / 2) + 1, Math.ceil(Math.PI / th));
    const q = g.plot({ x: [0, kmax], y: [0, 1], xlabel: 'iterations', ylabel: 'chance of success' });
    q.line((k) => Math.sin((2 * k + 1) * th) ** 2, { color: c.line2 });
    q.points(Array.from({ length: kmax + 1 }, (_, k) => [k, Math.sin((2 * k + 1) * th) ** 2]), { color: c.ink3, r: 3 });
    const ok = marked.reduce((a, k) => a + psi[k] ** 2, 0), k = Math.floor(half / 2);
    q.points([[k, ok]], { color: c.accent, r: 7 });
    it(half % 2 ? `${k} and a half (oracle done)` : String(k));
    pr(`${(100 * ok).toFixed(1)}%`);
    const kb = Math.max(0, Math.round(Math.PI / (4 * th) - 0.5));
    best(`${kb} iteration${kb === 1 ? '' : 's'}, ${(100 * Math.sin((2 * kb + 1) * th) ** 2).toFixed(1)}%`);
  });
}
