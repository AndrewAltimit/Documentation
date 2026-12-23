// A real Bloom filter over 32-bit keys: k separately seeded hashes into m bits.
// The false positive rate is measured by querying 20,000 keys that were never inserted.
const KMAX = 12, PROBES = 20000;
const mix32 = (h) => { h ^= h >>> 16; h = Math.imul(h, 0x85ebca6b); h ^= h >>> 13; h = Math.imul(h, 0xc2b2ae35); return (h ^ (h >>> 16)) >>> 0; };
const seed = Array.from({ length: KMAX }, (_, i) => mix32(0x9e3779b9 * (i + 1)));
const hash = (x, i) => mix32((x ^ seed[i]) >>> 0);
/** FNV-1a turns a typed word into a 32-bit key. */
const wordKey = (w) => { let h = 0x811c9dc5; for (const ch of w) h = Math.imul(h ^ ch.codePointAt(0), 0x01000193); return h >>> 0; };
const probeHash = Array.from({ length: KMAX }, (_, i) => Uint32Array.from({ length: PROBES }, (_x, p) => hash(0x80000000 + p, i)));
const pct = (x) => (x >= 0.1 ? `${(100 * x).toFixed(1)}%` : x >= 0.0001 ? `${(100 * x).toPrecision(2)}%` : x > 0 ? '<0.01%' : '0%');

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.8, minHeight: 260, maxHeight: 360, label: 'Bit array of the Bloom filter with the bits probed by the last operation outlined' });
  const g = lab.canvas({ parent: right, aspect: 0.8, minHeight: 260, maxHeight: 360, label: 'False positive rate against the number of keys inserted, measured and predicted' });
  let bits, keys = [], measured, last = null, m = 512;

  const size = lab.select({ label: 'Bits, m', options: [['256', '256'], ['512', '512'], ['1024', '1,024']], value: '512', onChange: rebuild });
  const kk = lab.slider({ label: 'Hash functions, k', min: 1, max: KMAX, step: 1, value: 4, onInput: rebuild });
  const box = document.createElement('label');
  box.className = 'lab__ctl';
  const cap = document.createElement('span');
  cap.textContent = 'Word';
  const input = document.createElement('input');
  Object.assign(input, { type: 'text', value: 'otter', maxLength: 16, spellcheck: false, autocomplete: 'off' });
  input.setAttribute('autocapitalize', 'off');
  box.append(cap, input);
  lab.controls.append(box);

  const slots = (key) => Array.from({ length: kk.value }, (_, i) => hash(key, i) % m);
  function rate() {
    let hits = 0;
    const k = kk.value;
    for (let p = 0; p < PROBES; p++) { let i = 0; while (i < k && bits[probeHash[i][p] % m]) i++; if (i === k) hits++; }
    return hits / PROBES;
  }
  const put = (key) => { for (const b of slots(key)) bits[b] = 1; };
  const maxN = () => m / 4;
  /** Replay every insertion so the measured curve matches the current m and k. */
  function rebuild() {
    m = +size.value;
    keys = keys.slice(0, maxN());
    bits = new Uint8Array(m);
    measured = [[0, 0]];
    const every = m / 128;
    keys.forEach((key, n) => { put(key); if ((n + 1) % every === 0 || n + 1 === keys.length) measured.push([n + 1, rate()]); });
    if (last) look(last.word);
  }
  function add(key) { if (keys.length >= maxN()) return; keys.push(key); put(key); measured.push([keys.length, rate()]); }
  function look(word) {
    const at = slots(wordKey(word));
    const yes = at.every((b) => bits[b]);
    const real = keys.includes(wordKey(word));
    last = { word, at, text: !yes ? 'definitely not inserted' : real ? 'maybe (it was inserted)' : 'maybe: a false positive' };
  }
  let next = 1;
  const word = () => input.value.trim().toLowerCase();
  lab.button('Insert', () => { const w = word(); if (!w) return; if (!keys.includes(wordKey(w))) add(wordKey(w)); look(w); }, { primary: true });
  lab.button('Query', () => { if (word()) look(word()); });
  lab.button('Insert 10 random keys', () => { for (let i = 0; i < 10; i++) add(next++); if (last) look(last.word); });
  lab.button('Clear', () => { keys = []; next = 1; last = null; rebuild(); });
  lab.legend([['c1', 'Bit set / measured rate'], ['c2', 'Formula'], ['accent', 'Bits probed for the word']]);
  const nOut = lab.readout('Keys');
  const fOut = lab.readout('Bits set');
  const mOut = lab.readout('Measured');
  const pOut = lab.readout('Formula');
  const oOut = lab.readout('Best k for this load');
  rebuild();
  for (let i = 0; i < 60; i++) add(next++);
  look('otter');

  const theory = (n) => (1 - Math.exp((-kk.value * n) / m)) ** kk.value;
  lab.draw(() => {
    const c = lab.colors, ctx = s.clear();
    const cols = Math.ceil(Math.sqrt(m * 1.25)), rows = Math.ceil(m / cols), u = Math.min(s.w / cols, (s.h - 40) / rows);
    const x0 = (s.w - u * cols) / 2;
    const at = (b) => [x0 + (b % cols) * u, 2 + Math.floor(b / cols) * u];
    for (let b = 0; b < m; b++) {
      const [x, y] = at(b);
      ctx.fillStyle = bits[b] ? c.c1 : lab.mix(c.bg, c.ink3, 0.18);
      ctx.fillRect(x + 0.75, y + 0.75, u - 1.5, u - 1.5);
    }
    if (last) {
      ctx.strokeStyle = c.accent; ctx.lineWidth = 2.5;
      for (const b of last.at) { const [x, y] = at(b); ctx.strokeRect(x - 0.5, y - 0.5, u + 1, u + 1); }
    }
    const ty = Math.min(s.h - 10, 2 + rows * u + 24);
    s.text(last ? `“${last.word}”: ${last.text}` : 'Empty filter. Insert something.', s.w / 2, ty, { align: 'center', weight: 600, size: 14 });

    g.clear();
    const N = maxN(), top = Math.max(0.05, Math.ceil(theory(N) * 11) / 10);
    const p = g.plot({ x: [0, N], y: [0, Math.min(1, top)], xlabel: 'keys inserted, n', ylabel: 'false positive rate', yfmt: (v) => `${+(100 * v).toFixed(1)}%` });
    p.line(theory, { color: c.c2, width: 2, dash: [6, 4] });
    p.line(measured, { color: c.c1, width: 2 });
    p.points([measured[measured.length - 1]], { color: c.c1, r: 5 });
    const n = keys.length;
    nOut(n >= N ? `${n} (full)` : n);
    fOut(`${((100 * bits.reduce((a, b) => a + b, 0)) / m).toFixed(0)}%`);
    mOut(pct(measured[measured.length - 1][1]));
    pOut(pct(theory(n)));
    oOut(n ? Math.max(1, Math.round((m / n) * Math.LN2)) : 'any');
  });
}
