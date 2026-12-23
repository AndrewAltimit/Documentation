// Next-token sampling on a full 32,000-token vocabulary: temperature, then top-k,
// top-p and min-p, applied in that order (as Hugging Face Transformers does).
// The probabilities are invented but shaped like real ones: a few named tokens and a power-law tail.
const V = 32000;
const CONTEXTS = {
  open: { prompt: 'Once upon a time there was a', tail: 0.42, s: 1.12, top: [['little', 0.135], ['young', 0.105], ['man', 0.07], ['girl', 0.058], ['king', 0.05], ['small', 0.042], ['beautiful', 0.034], ['boy', 0.028], ['poor', 0.022], ['woman', 0.019], ['great', 0.017]] },
  sure: { prompt: 'The capital of France is', tail: 0.03, s: 1.12, top: [['Paris', 0.88], ['the', 0.026], ['a', 0.016], ['located', 0.013], ['one', 0.009], ['known', 0.007], ['not', 0.006], ['called', 0.005], ['home', 0.004], ['Lyon', 0.0025], ['in', 0.0015]] },
};
for (const c of Object.values(CONTEXTS)) {
  const p = new Float64Array(V);
  c.top.forEach(([, q], i) => { p[i] = q; });
  const n = c.top.length;
  // Shifted power law, starting below the last named token.
  let z = 0;
  const shift = 30;
  for (let i = n; i < V; i++) { p[i] = (i - n + shift) ** -c.s; z += p[i]; }
  for (let i = n; i < V; i++) p[i] *= c.tail / z;
  const sum = p.reduce((a, b) => a + b, 0);
  c.logp = p.map((q) => Math.log(q / sum));
  c.p = p.map((q) => q / sum);
}

/** Returns the final distribution and how many tokens survive each filter. Tokens are sorted, so every filter keeps a prefix. */
export function sample(logp, T, k, topP, minP) {
  const q = new Float64Array(logp.length);
  if (T < 0.01) { q[0] = 1; return { q, heated: q, keep: 1, by: 'greedy' }; }
  let z = 0;
  for (let i = 0; i < q.length; i++) { q[i] = Math.exp((logp[i] - logp[0]) / T); z += q[i]; }
  for (let i = 0; i < q.length; i++) q[i] /= z;
  let keep = q.length, by = 'nothing';
  if (k > 0 && k < keep) { keep = k; by = 'top-k'; }
  let mass = 0;
  for (let i = 0; i < keep; i++) mass += q[i];
  if (topP < 1) {
    let c = 0, n = 0;
    while (n < keep && c < topP * mass) c += q[n++];
    if (n < keep) { keep = n; by = 'top-p'; }
  }
  if (minP > 0) {
    let n = 0;
    while (n < keep && q[n] >= minP * q[0]) n++;
    if (n < keep) { keep = n; by = 'min-p'; }
  }
  mass = 0;
  for (let i = 0; i < keep; i++) mass += q[i];
  const out = new Float64Array(q.length);
  for (let i = 0; i < keep; i++) out[i] = q[i] / mass;
  return { q: out, heated: q, keep, by };
}

export default function (lab) {
  const s = lab.canvas({ height: 398, label: 'Bar chart of next-token probabilities before and after temperature and truncation' });
  const ctxSel = lab.select({ label: 'Context', options: [['open', 'Story opening'], ['sure', 'Known fact']], value: 'open' });
  const T = lab.slider({ label: 'Temperature', min: 0, max: 2, step: 0.05, value: 1.3, format: (v) => (v < 0.01 ? '0 (greedy)' : v.toFixed(2)) });
  const K = lab.slider({ label: 'Top-k', min: 0, max: 100, step: 1, value: 0, format: (v) => (v ? String(v) : 'off') });
  const P = lab.slider({ label: 'Top-p', min: 0.05, max: 1, step: 0.01, value: 1, format: (v) => (v >= 1 ? 'off' : v.toFixed(2)) });
  const M = lab.slider({ label: 'Min-p', min: 0, max: 0.5, step: 0.01, value: 0, format: (v) => (v ? v.toFixed(2) : 'off') });
  lab.legend([['ink-3', 'Model output (T = 1)'], ['c1', 'What is sampled from']]);
  const kept = lab.readout('Candidates left');
  const cut = lab.readout('Last cut by');
  const ent = lab.readout('Effective choices');
  const tailOut = lab.readout('Chance of a tail token');
  const pct = (x) => (x === 0 ? '0' : x >= 0.0995 ? `${(100 * x).toFixed(0)}%` : x >= 0.001 ? `${(100 * x).toFixed(1)}%` : '<0.1%');

  lab.draw(() => {
    const c = lab.colors, d = CONTEXTS[ctxSel.value], n = d.top.length;
    const r = sample(d.logp, T.value, K.value, P.value, M.value);
    s.clear();
    const { ctx } = s;
    const rest = (a) => { let t = 0; for (let i = n; i < V; i++) t += a[i]; return t; };
    const rows = d.top.map(([w], i) => [w, d.p[i], r.q[i], i < r.keep]);
    const tail = rest(r.q);
    rows.push([`${(V - n).toLocaleString('en-US')} others`, rest(d.p), tail, r.keep > n]);
    const max = Math.max(...rows.map((x) => Math.max(x[1], x[2]))) * 1.02;
    s.text(`“${d.prompt} …”`, 0, 18, { color: c.ink2, size: 14 });
    const x0 = 92, x1 = s.w - 52, top = 34, h = (s.h - top - 14) / rows.length;
    rows.forEach(([w, a, b, on], i) => {
      const y = top + i * h + (i === n ? 10 : 0);
      if (i === n) { ctx.strokeStyle = c.line2; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(0, y - 5); ctx.lineTo(s.w, y - 5); ctx.stroke(); }
      s.text(w, x0 - 8, y + h / 2, { align: 'right', base: 'middle', size: 13, color: on ? c.ink : c.ink3, weight: on ? 600 : 400 });
      const L = (v) => ((x1 - x0) * v) / max;
      ctx.fillStyle = c.c1;
      ctx.fillRect(x0, y + 4, L(b), h - 10);
      ctx.strokeStyle = c.ink3; ctx.lineWidth = 1.5;
      ctx.strokeRect(x0, y + 4, Math.max(L(a), 1), h - 10);
      s.text(pct(b), x0 + Math.max(L(a), L(b)) + 7, y + h / 2, { base: 'middle', size: 12, color: on ? c.ink : c.ink3 });
    });
    let H = 0;
    for (let i = 0; i < r.keep; i++) if (r.q[i] > 0) H -= r.q[i] * Math.log(r.q[i]);
    kept(r.keep.toLocaleString('en-US'));
    cut(r.by);
    ent(lab.fmt(Math.exp(H), 3));
    tailOut(pct(tail));
  });
}
