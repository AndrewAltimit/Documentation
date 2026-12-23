// Chinchilla parametric loss L(N, D) = E + A/N^α + B/D^β under a compute budget
//   C = 6·N·D (training) + 2·N·T (serving T tokens over the model's life).
// The split between N and D is found numerically. Constants: Hoffmann et al. (2022),
// and the re-fit by Besiroglu et al. (2024, arXiv:2404.10102, Table 1).
const FITS = {
  refit: { E: 1.8172, A: 482.01, a: 0.3478, B: 2085.43, b: 0.3658 },
  orig: { E: 1.6934, A: 406.4, a: 0.3392, B: 410.7, b: 0.2849 },
};
const MODELS = [['GPT-3', 175e9, 300e9], ['Chinchilla', 70e9, 1.4e12], ['Llama 3 8B', 8.03e9, 15e12], ['Llama 3.1 405B', 405e9, 15.6e12], ['Olmo 3 32B', 32.2e9, 5.5e12]];
export const loss = (f, N, D) => (D > 0 ? f.E + f.A / N ** f.a + f.B / D ** f.b : Infinity);
export const tokens = (C, N, T) => (C / N - 2 * T) / 6;
export function optimum(f, C, T = 0) {
  let best = [Infinity, 1e8];
  for (let i = 0; i <= 5000; i++) { const N = 10 ** (7 + i / 1000); const l = loss(f, N, tokens(C, N, T)); if (l < best[0]) best = [l, N]; }
  return best[1];
}
const si = (x) => { const [d, s] = x >= 1e15 ? [1e15, 'P'] : x >= 1e12 ? [1e12, 'T'] : x >= 1e9 ? [1e9, 'B'] : [1e6, 'M']; const v = x / d; return `${v >= 100 ? Math.round(v) : v.toPrecision(v >= 10 ? 3 : 2)}${s}`; };

export default function (lab) {
  const [l, r] = lab.row(2);
  const s = lab.canvas({ parent: l, aspect: 0.95, minHeight: 300, maxHeight: 400, drag: true, label: 'Predicted loss against parameter count at a fixed compute budget' });
  const g = lab.canvas({ parent: r, aspect: 0.95, minHeight: 300, maxHeight: 400, label: 'Parameters against training tokens: loss contours, the budget line, and real models' });
  const C = lab.slider({ label: 'Budget (FLOP)', min: 21, max: 27, step: 0.1, value: 24, format: (v) => `${(10 ** (v - Math.floor(v + 1e-9))).toFixed(1)} × ${lab.pow10(Math.floor(v + 1e-9))}` });
  const T = lab.slider({ label: 'Tokens served', min: 9, max: 15, step: 0.1, value: 9, format: (v) => (v <= 9 ? 'ignore' : si(10 ** v)) });
  const fit = lab.select({ label: 'Constants', value: 'refit', options: [['refit', 'Besiroglu et al. 2024 re-fit'], ['orig', 'Hoffmann et al. 2022']] });
  const snap = lab.button('Snap to optimum', () => { pick = null; });
  snap.style.alignSelf = 'end';
  const oN = lab.readout('Parameters'), oD = lab.readout('Training tokens'), oR = lab.readout('Tokens per parameter'), oL = lab.readout('Predicted loss'), oG = lab.readout('Training on 1,000 H100s');
  lab.legend([['c1', 'This budget'], ['c3', 'Best split'], ['c2', 'Your split']]);
  let pick = 8e9, plot = null;
  const move = (x) => { if (plot) pick = lab.clamp(plot.invX(x), 1e8, 1e13); };
  s.pointer({ sideways: true, onDown: move, onMove: move });

  lab.draw(() => {
    const c = lab.colors, f = FITS[fit.value], c0 = 10 ** C.value, t = T.value <= 9 ? 0 : 10 ** T.value;
    const best = optimum(f, c0, t), N = pick ?? best, D = tokens(c0, N, t);
    const Lbest = loss(f, best, tokens(c0, best, t));
    const power = (v) => lab.pow10(Math.log10(v));

    s.clear();
    const lo = Math.floor((Lbest - 0.06) * 10) / 10;
    plot = s.plot({ x: [1e8, 1e13], y: [lo, lo + 1], log: 'x', xlabel: 'parameters N', ylabel: 'predicted loss (nats per token)', xfmt: power, yfmt: (v) => v.toFixed(1) });
    [-1, 1].forEach((k) => {
      const curve = (n) => loss(f, n, tokens(c0 * 10 ** k, n, t));
      plot.line(curve, { color: c.ink3, width: 1.4, dash: [5, 4] });
    });
    plot.line((n) => loss(f, n, tokens(c0, n, t)), { color: c.c1, width: 2.6 });
    plot.vline(best, { color: c.c3 });
    plot.points([[best, Lbest]], { color: c.c3, r: 6 });
    if (D > 0) plot.points([[N, loss(f, N, D)]], { color: c.c2, r: 7 });
    s.text('dashed: 10× less, 10× more compute', plot.box.x + plot.box.w - 4, plot.box.y + plot.box.h - 8, { color: c.ink2, size: 12, align: 'right' });

    g.clear();
    const p = g.plot({ x: [1e8, 1e13], y: [1e9, 1e15], log: 'xy', xlabel: 'parameters N', ylabel: 'training tokens D', xfmt: power, yfmt: power });
    for (let v = Math.ceil(f.E * 10 + 0.3) / 10; v < f.E + 1.3; v += 0.1) {
      p.line((n) => { const rest = v - f.E - f.A / n ** f.a; return rest > 0 ? (f.B / rest) ** (1 / f.b) : NaN; }, { color: c.line2, width: 1.3 });
    }
    p.line((n) => { const x = tokens(c0, n, t); return x > 0 ? x : NaN; }, { color: c.c1, width: 2.6 });
    MODELS.forEach(([name, n, d2]) => {
      const x = p.X(n), y = p.Y(d2), left = /8B|32B|Chin/.test(name);
      g.dot(x, y, 4, c.ink2);
      g.text(name, x + (left ? -8 : /405B/.test(name) ? 0 : 8), y + (/8B|Olmo/.test(name) ? 4 : /405B/.test(name) ? -8 : 13), { size: 12, color: c.ink2, align: left ? 'right' : /405B/.test(name) ? 'center' : 'left' });
    });
    p.points([[best, tokens(c0, best, t)]], { color: c.c3, r: 6 });
    if (D > 0) p.points([[N, D]], { color: c.c2, r: 7 });

    if (D > 0) {
      oN(si(N)); oD(si(D)); oR(lab.fmt(D / N, 3)); oL(`${loss(f, N, D).toFixed(3)} (best ${Lbest.toFixed(3)})`);
      const days = (6 * N * D) / (1000 * 989e12 * 0.4 * 86400); // 989 TFLOP/s BF16 peak at 40% utilisation
      oG(days < 1 ? `${(days * 24).toFixed(1)} h` : `${days < 100 ? days.toFixed(1) : Math.round(days).toLocaleString('en')} days`);
    } else { oN(si(N)); oD('none left: serving uses the whole budget'); oR('0'); oL('undefined'); oG('0'); }
  });
}
