// Write traffic on a 16-partition DynamoDB table. Each partition key value is hashed to one partition,
// and a partition accepts at most 1,000 WCU per second, whatever the table-level capacity is.
const PARTS = 16, LIMIT = 1000;
const DESIGNS = { user: { keys: 5000, label: 'User ID (5,000 active users)' }, status: { keys: 5, label: 'Order status (5 values)' }, date: { keys: 1, label: "Today's date (1 value)" } };
const hash = (a, b) => { // 32-bit avalanche mix; stands in for DynamoDB's internal hash
  let h = (Math.imul(a + 1, 0x9e3779b1) ^ Math.imul(b + 7, 0x85ebca6b)) >>> 0;
  h = Math.imul(h ^ (h >>> 16), 0x7feb352d); h = Math.imul(h ^ (h >>> 15), 0x846ca68b);
  return ((h ^ (h >>> 16)) >>> 0) % PARTS;
};

export default function (lab) {
  const s = lab.canvas({ aspect: 0.48, minHeight: 300, label: 'Bar chart of writes per second offered to each of 16 partitions, split into accepted and throttled' });
  const key = lab.select({ label: 'Partition key', options: Object.entries(DESIGNS).map(([k, d]) => [k, d.label]), value: 'status' });
  const load = lab.slider({ label: 'Offered writes', min: 500, max: 16000, step: 500, value: 6000, format: (v) => `${v.toLocaleString('en-US')} /s` });
  const skew = lab.slider({ label: 'Popularity skew (Zipf s)', min: 0, max: 1.5, step: 0.1, value: 0.5, format: (v) => v.toFixed(1) });
  const shards = lab.slider({ label: 'Random suffixes per key', min: 0, max: 7, step: 1, value: 0, format: (v) => (v ? String(2 ** v) : 'none') });
  lab.legend([['c1', 'Accepted'], ['c2', 'Throttled']]);
  const ok = lab.readout('Accepted');
  const bad = lab.readout('Throttled');
  const cost = lab.readout('Queries to read one logical key');

  lab.draw(() => {
    const c = lab.colors, n = DESIGNS[key.value].keys, f = 2 ** shards.value;
    let H = 0;
    for (let k = 1; k <= n; k++) H += k ** -skew.value;
    const part = new Array(PARTS).fill(0);
    for (let k = 1; k <= n; k++) { const w = (load.value * k ** -skew.value) / H / f; for (let j = 0; j < f; j++) part[hash(k, j)] += w; }
    const accepted = part.reduce((a, w) => a + Math.min(w, LIMIT), 0);

    const ctx = s.clear();
    const top = Math.max(1500, ...part) * 1.1;
    const p = s.plot({ x: [0, PARTS], y: [0, top], xticks: [], xlabel: 'partition', ylabel: 'writes per second (1 KB items)', yfmt: (v) => v.toLocaleString('en-US') });
    part.forEach((w, i) => {
      const x = p.X(i + 0.14), wd = p.X(i + 0.86) - x, a = Math.min(w, LIMIT);
      ctx.fillStyle = c.c1; ctx.fillRect(x, p.Y(a), wd, p.Y(0) - p.Y(a));
      if (w > LIMIT) { ctx.fillStyle = c.c2; ctx.fillRect(x, p.Y(w), wd, p.Y(LIMIT) - p.Y(w)); }
      s.text(String(i + 1), x + wd / 2, p.Y(0) + 16, { color: c.ink2, align: 'center', size: 12 });
    });
    p.hline(LIMIT, { color: c.ink, label: '1,000 WCU per partition' });
    const pc = Math.round((100 * accepted) / load.value);
    ok(`${Math.round(accepted).toLocaleString('en-US')} /s (${pc}%)`);
    bad(`${Math.max(0, Math.round(load.value - accepted)).toLocaleString('en-US')} /s`);
    cost(String(f));
  });
}
