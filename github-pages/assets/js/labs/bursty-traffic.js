// Two packet-count traces with the same mean and variance per 1 ms slot: independent
// slots, and fractional Gaussian noise with Hurst parameter H (long-range dependent).
// Exact synthesis by circulant embedding (Davies and Harte, 1987). Each trace then feeds
// a queue with a fixed service rate: Q[t+1] = max(0, Q[t] + arrivals - service).
const N = 1 << 16, MEAN = 100, SD = 10;

function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) { let b = n >> 1; for (; j & b; b >>= 1) j ^= b; j ^= b; if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; } }
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1, wr = new Float64Array(half), wi = new Float64Array(half);
    for (let k = 0; k < half; k++) { wr[k] = Math.cos((2 * Math.PI * k) / len); wi[k] = -Math.sin((2 * Math.PI * k) / len); }
    for (let i = 0; i < n; i += len) for (let k = 0; k < half; k++) {
      const a = i + k, b = a + half, xr = re[b] * wr[k] - im[b] * wi[k], xi = re[b] * wi[k] + im[b] * wr[k];
      re[b] = re[a] - xr; im[b] = im[a] - xi; re[a] += xr; im[a] += xi;
    }
  }
}
export function fgn(H, random, n = N) {
  const m = 2 * n, re = new Float64Array(m), im = new Float64Array(m);
  const gam = (k) => 0.5 * ((k + 1) ** (2 * H) + Math.abs(k - 1) ** (2 * H) - 2 * k ** (2 * H));
  for (let k = 0; k <= n; k++) { re[k] = gam(k); if (k && k < n) re[m - k] = re[k]; }
  fft(re, im);
  for (let k = 0; k < m; k++) {
    const a = Math.sqrt(Math.max(re[k], 0) / m), r = Math.sqrt(-2 * Math.log(1 - random())), u = 2 * Math.PI * random();
    re[k] = a * r * Math.cos(u); im[k] = a * r * Math.sin(u);
  }
  fft(re, im);
  return re.slice(0, n);
}
export const average = (x, m) => { const out = new Float64Array(Math.floor(x.length / m)); for (let i = 0; i < out.length; i++) { let s = 0; for (let j = 0; j < m; j++) s += x[i * m + j]; out[i] = s / m; } return out; };
const variance = (x) => { let a = 0, b = 0; x.forEach((v) => { a += v; b += v * v; }); return b / x.length - (a / x.length) ** 2; };

export default function (lab) {
  const s = lab.canvas({ aspect: 0.4, minHeight: 280, maxHeight: 360, label: 'Two traffic traces averaged over the chosen window' });
  const [left, right] = lab.row(2);
  const v = lab.canvas({ parent: left, aspect: 0.75, maxHeight: 300, label: 'Variance of the averaged traffic against averaging window, both axes logarithmic' });
  const q = lab.canvas({ parent: right, aspect: 0.75, maxHeight: 300, label: 'Probability that the queue exceeds a given backlog' });
  let seed = 3, tr, vt;
  const H = lab.slider({ label: 'Hurst parameter H', min: 0.5, max: 0.95, step: 0.05, value: 0.85, format: (x) => x.toFixed(2), onInput: make });
  const win = lab.slider({ label: 'Averaging window', min: 0, max: 8, step: 1, value: 0, format: (x) => `${2 ** x} ms` });
  const load = lab.slider({ label: 'Link utilisation', min: 0.8, max: 0.98, step: 0.01, value: 0.92, format: (x) => `${Math.round(x * 100)}%` });
  lab.legend([['c1', 'Independent slots'], ['c2', 'Long-range dependent, same mean and variance']]);
  const r1 = lab.readout('99th-percentile queue, independent'), r2 = lab.readout('long-range dependent'), r3 = lab.readout('H estimated from the slope');

  function make() {
    const R = lab.rng(seed);
    tr = [fgn(0.5, R), fgn(H.value, R)].map((x) => x.map((z) => Math.max(0, MEAN + SD * z)));
    vt = tr.map((x) => Array.from({ length: 9 }, (_, i) => [2 ** i, variance(average(x, 2 ** i))]));
  }
  make();
  const queue = (x, service) => { const h = new Float64Array(x.length); let b = 0; x.forEach((a, i) => { b = Math.max(0, b + a - service); h[i] = b; }); return h.sort(); };

  lab.draw(() => {
    const c = lab.colors, m = 2 ** win.value, svc = MEAN / load.value, cols = [c.c1, c.c2];
    s.clear();
    const hh = s.h / 2;
    tr.forEach((x, i) => {
      const n = 240, a = average(x.subarray(0, n * m), m), k = m / 1000;
      const p = s.plot({ x: [0, n * k], y: [60, 140], box: { x: 0, y: i * (hh - 10), w: s.w, h: hh + (i ? 10 : -10) }, yticks: [60, 100, 140], xlabel: i ? 'time (s)' : '', ylabel: i ? '' : s.w > 420 ? 'packets per ms, averaged over the window' : 'packets per ms' });
      p.line(Array.from(a, (y, j) => [(j + 0.5) * k, y]), { color: cols[i], width: 1.5 });
      p.hline(svc, { color: c.ink3 });
      if (!i) s.text(s.w > 420 ? 'dashed: link capacity' : 'dashed: capacity', p.X(n * k), 14, { color: c.ink2, align: 'right', size: 12 });
    });
    v.clear();
    const pv = v.plot({ x: [1, 256], y: [0.1, 200], log: 'xy', xlabel: 'averaging window (ms)', ylabel: 'variance of the average', xfmt: String, yfmt: String });
    vt.forEach((d, i) => { pv.line(d, { color: cols[i] }); pv.points(d, { color: cols[i], r: 4 }); });
    pv.vline(m, { color: c.accent });
    q.clear();
    const Q = tr.map((x) => queue(x, svc)), at = (h, f) => h[Math.min(h.length - 1, Math.floor(f * h.length))];
    const top = Math.max(at(Q[1], 0.999), at(Q[0], 0.999), 20);
    const pq = q.plot({ x: [0, top], y: [1e-3, 1], log: 'y', xlabel: 'backlog b (packets)', ylabel: 'P(queue > b)', yfmt: (t) => lab.pow10(Math.log10(t)) });
    Q.forEach((h, i) => pq.line(Array.from({ length: 120 }, (_, k) => { const f = 10 ** ((-3 * k) / 119); return [at(h, 1 - f), f]; }), { color: cols[i] }));
    r1(`${at(Q[0], 0.99).toFixed(0)} packets`);
    r2(`${at(Q[1], 0.99).toFixed(0)} packets`);
    const lg = vt[1].map(([a, b]) => [Math.log(a), Math.log(b)]), mx = lg.reduce((a, d) => a + d[0], 0) / 9, my = lg.reduce((a, d) => a + d[1], 0) / 9;
    r3((1 + lg.reduce((a, d) => a + (d[0] - mx) * (d[1] - my), 0) / lg.reduce((a, d) => a + (d[0] - mx) ** 2, 0) / 2).toFixed(2));
  });
  lab.button('New trace', () => { seed++; make(); });
}
