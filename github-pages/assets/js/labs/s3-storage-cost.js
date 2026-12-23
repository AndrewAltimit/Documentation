// All-in monthly cost of keeping 1 TB (1,000 GB) in four S3 classes, as a function of how often it is read.
// AWS price list, US East (N. Virginia), first 50 TB tier, December 2026. Reads stay in the Region.
// put/get: USD per request. min: minimum billed days. floor: minimum billed KB per object.
const CLASSES = [
  { key: 'c1', name: 'Standard', gb: 0.023, put: 5e-6, get: 4e-7, out: 0, min: 0, floor: 0 },
  { key: 'c2', name: 'Standard-IA', gb: 0.0125, put: 1e-5, get: 1e-6, out: 0.01, min: 30, floor: 128 },
  { key: 'c3', name: 'Glacier Instant Retrieval', gb: 0.004, put: 2e-5, get: 1e-5, out: 0.03, min: 90, floor: 128 },
  // A bulk restore request per object plus the GET; 32 KB of index at the archive rate and 8 KB at the Standard rate.
  { key: 'c4', name: 'Deep Archive (bulk restore)', gb: 0.00099, put: 5e-5, get: 2.5e-5 + 4e-7, out: 0.0025, min: 180, floor: 0, index: true },
];
const LIFE = [7, 14, 30, 90, 180, 365, 730, 2555];
const usd = (v) => `$${v >= 1000 ? `${+(v / 1000).toPrecision(3)}k` : +v.toPrecision(3)}`;
const KB_PER_TB = 1e9, DAYS = 365 / 12;

function cost(k, reads, kb, days) {
  const n = KB_PER_TB / kb;
  let store = ((n * Math.max(kb, k.floor)) / 1e6) * k.gb;
  if (k.index) store += (n * (32 * k.gb + 8 * 0.023)) / 1e6;
  store *= Math.max(days, k.min) / days;                 // early deletion still pays the minimum duration
  return store + (n * k.put) / (days / DAYS) + reads * (1000 * k.out + n * k.get);
}

export default function (lab) {
  const s = lab.canvas({ aspect: 0.52, minHeight: 320, drag: true, label: 'Log-log plot of total monthly cost per terabyte against reads per month for four S3 storage classes' });
  const reads = lab.slider({ label: 'Full reads per month', min: -3, max: 1, step: 0.02, value: -1, format: (v) => `${+(10 ** v).toPrecision(2)}` });
  const size = lab.slider({ label: 'Average object size', min: 0, max: 17, step: 1, value: 13, format: (v) => { const k = 8 * 2 ** v; return k >= 1048576 ? `${k / 1048576} GB` : k >= 1024 ? `${k / 1024} MB` : `${k} KB`; } });
  const life = lab.slider({ label: 'Kept for', min: 0, max: 7, step: 1, value: 5, format: (i) => `${LIFE[i]} days` });
  lab.legend(CLASSES.map((k) => [k.key, k.name]));
  const best = lab.readout('Cheapest with millisecond access');
  const all = lab.readout('Standard costs');
  let inv = null;
  const move = (x) => { if (inv) reads.value = lab.clamp(Math.log10(inv(x)), -3, 1); };
  s.pointer({ sideways: true, onDown: move, onMove: move });

  lab.draw(() => {
    const c = lab.colors, kb = 8 * 2 ** size.value, days = LIFE[life.value], at = 10 ** reads.value;
    const lines = CLASSES.map((k) => (r) => cost(k, r, kb, days));
    const top = Math.max(1000, ...lines.map((f) => f(10)));
    s.clear();
    const p = s.plot({ x: [1e-3, 10], y: [1, 10 ** Math.ceil(Math.log10(top))], log: 'xy', xlabel: 'times the whole data set is read per month', ylabel: 'USD per TB per month, all charges', yfmt: usd, xfmt: (v) => String(+v.toPrecision(1)) });
    inv = p.invX;
    lines.forEach((f, i) => p.line(f, { color: c[CLASSES[i].key], dash: i === 3 ? [6, 5] : undefined }));
    p.vline(at);
    p.points(lines.map((f) => [at, f(at)]).slice(0, 4), { color: c.ink2, r: 4 });
    const costs = lines.slice(0, 3).map((f) => f(at));
    const w = costs.indexOf(Math.min(...costs));
    p.points([[at, costs[w]]], { color: c[CLASSES[w].key], r: 7 });
    best(`${CLASSES[w].name}, ${usd(costs[w])} per TB`);
    all(`${usd(costs[0])} per TB`);
  });
}
