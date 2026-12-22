// The Laplace mechanism on a counting query (sensitivity 1), and what repeated
// queries give away. Two worlds: you are in the data (true count N) or you are
// not (N - 1). The attacker starts at 50:50 and updates with the exact Laplace
// likelihood ratio, which pure epsilon-DP bounds by e^(k eps) after k answers.
const N = 120;
const START = 12;
/** Standard Laplace sample from a uniform u in (0, 1), by inverting the CDF. */
export const laplace = (u) => (u < 0.5 ? Math.log(2 * u) : -Math.log(2 * (1 - u)));
export const pdf = (x, mu, b) => Math.exp(-Math.abs(x - mu) / b) / (2 * b);
/** Log-likelihood ratio, "in" against "out", contributed by one answer y. */
export const evidence = (y, eps) => eps * (Math.abs(y - (N - 1)) - Math.abs(y - N));
const logistic = (x) => 1 / (1 + Math.exp(-x));

export default function (lab) {
  const [l, r] = lab.row(2);
  const s = lab.canvas({ parent: l, aspect: 0.8, minHeight: 280, maxHeight: 380, label: 'Distribution of the noisy answer with and without your record, with the answers released so far' });
  const g = lab.canvas({ parent: r, aspect: 0.8, minHeight: 280, maxHeight: 380, label: 'Attacker belief that you are in the data against the number of answers, with the bound guaranteed by differential privacy' });
  let next, u;
  const more = (n) => { for (let i = 0; i < n && u.length < 400; i++) u.push(Math.min(Math.max(next(), 1e-9), 1 - 1e-9)); };
  const reset = (seed) => { next = lab.rng(seed); u = []; };
  const allowed = () => Math.floor(budget.value / eps.value + 1e-9);
  let seed = 45;
  reset(seed); more(START);

  const knob = lab.slider({ label: 'ε per query', min: -1.3, max: 0.5, step: 0.01, value: Math.log10(0.25), format: (v) => (10 ** v).toFixed(2) });
  const eps = { get value() { return +(10 ** knob.value).toFixed(2); } }; // exactly the value shown
  const budget = lab.slider({ label: 'Total budget', min: 0.5, max: 20, step: 0.5, value: 6, format: (v) => `ε = ${v}` });
  const ask = (n) => () => { u.length = Math.min(u.length, allowed()); more(Math.min(n, allowed() - u.length)); };
  lab.button('Ask once', ask(1), { primary: true });
  lab.button('Ask 10 times', ask(10));
  lab.button('Start again', () => { seed += 1; reset(seed); more(1); });
  lab.legend([['c1', 'You are in the data'], ['c2', 'You are not'], ['c3', 'Released answers']]);
  const o1 = lab.readout('Noise scale'), o2 = lab.readout('Answers'), o3 = lab.readout('Budget spent'), o4 = lab.readout('Average answer'), o5 = lab.readout('Attacker belief');

  lab.draw(() => {
    const c = lab.colors, e = eps.value, b = 1 / e, max = allowed();
    const ys = u.slice(0, max).map((q) => N + b * laplace(q));
    const k = ys.length;

    s.clear();
    const top = 1 / (2 * b);
    const p = s.plot({ x: [N - 12, N + 12], y: [-0.22 * top, 1.12 * top], yticks: lab.ticks(0, top, 4), xlabel: 'released count', ylabel: 'probability density' });
    p.area((x) => pdf(x, N, b), { color: c.c1, alpha: 0.12 });
    p.line((x) => pdf(x, N, b), { color: c.c1, width: 2.4 });
    p.line((x) => pdf(x, N - 1, b), { color: c.c2, width: 2.4, dash: [7, 4] });
    p.points(ys.map((y) => [y, -0.11 * top]), { color: c.c3, r: 4, alpha: 0.6 });
    const off = ys.filter((y) => Math.abs(y - N) > 12).length;
    if (off) s.text(`${off} off scale`, p.box.x + p.box.w - 4, p.box.y + 12, { color: c.ink2, size: 12, align: 'right' });

    g.clear();
    const X = Math.max(20, Math.min(Math.ceil(Math.max(k, 1) * 1.25), 400));
    const q = g.plot({ x: [0, X], y: [0, 1], xlabel: 'answers released', ylabel: 'belief that you are in the data', yfmt: (v) => `${Math.round(100 * v)}%` });
    const hi = [], lo = [];
    for (let i = 0; i <= 200; i++) { const x = (X * i) / 200; hi.push([x, logistic(x * e)]); lo.push([x, logistic(-x * e)]); }
    const { ctx } = g;
    ctx.beginPath();
    hi.concat(lo.slice().reverse()).forEach(([x, y], i) => (i ? ctx.lineTo(q.X(x), q.Y(y)) : ctx.moveTo(q.X(x), q.Y(y))));
    ctx.globalAlpha = 0.12; ctx.fillStyle = c.c1; ctx.fill(); ctx.globalAlpha = 1;
    q.line(hi, { color: c.c1, width: 1.6 });
    q.line(lo, { color: c.c1, width: 1.6 });
    let L = 0;
    const path = [[0, 0.5]];
    ys.forEach((y, i) => { L += evidence(y, e); path.push([i + 1, logistic(L)]); });
    q.line(path, { color: c.c3, width: 2.6 });
    q.points([path[path.length - 1]], { color: c.c3, r: 5 });
    if (max <= X) q.vline(max, { label: 'budget spent' });
    g.text('shaded: what ε-DP allows', q.box.x + q.box.w - 6, q.Y(0.27), { color: c.ink2, size: 12, align: 'right' });

    o1(`± ${b.toFixed(b < 10 ? 2 : 1)}`);
    o2(k >= max ? `${k}, further queries refused` : `${k}`);
    o3(`ε = ${(k * e).toFixed(2)} of ${budget.value}`);
    o4(k ? (ys.reduce((a, y) => a + y, 0) / k).toFixed(2) + ` (true ${N})` : 'none');
    o5(`${(100 * logistic(L)).toFixed(1)}%, limit ${(100 * logistic(k * e)).toFixed(1)}%`);
  });
}
