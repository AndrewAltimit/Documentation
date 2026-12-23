// A tiny Git repository hashed for real: every object is "<type> <size>\0" plus
// its content, and the object ID is SHA-1 of those bytes. SHA-1 is written out
// here (FIPS 180-4) so the lab is synchronous and works without WebCrypto.
// The IDs match `git hash-object`, `git write-tree` and `git commit-tree`.
const enc = new TextEncoder();
export function sha1(src) {
  const n = src.length, m = new Uint8Array((((n + 8) >> 6) + 1) * 64);
  m.set(src); m[n] = 0x80;
  const dv = new DataView(m.buffer);
  dv.setUint32(m.length - 4, n * 8);
  const h = [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0], w = new Int32Array(80);
  const rot = (x, r) => (x << r) | (x >>> (32 - r));
  for (let o = 0; o < m.length; o += 64) {
    for (let i = 0; i < 80; i++) w[i] = i < 16 ? dv.getInt32(o + i * 4) : rot(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
    let [a, b, c, d, e] = h;
    for (let i = 0; i < 80; i++) {
      const [f, k] = i < 20 ? [(b & c) | (~b & d), 0x5a827999] : i < 40 ? [b ^ c ^ d, 0x6ed9eba1] : i < 60 ? [(b & c) | (b & d) | (c & d), 0x8f1bbcdc] : [b ^ c ^ d, 0xca62c1d6];
      const t = (rot(a, 5) + f + e + k + w[i]) | 0;
      e = d; d = c; c = rot(b, 30); b = a; a = t;
    }
    [a, b, c, d, e].forEach((v, i) => { h[i] = (h[i] + v) | 0; });
  }
  return h.map((v) => (v >>> 0).toString(16).padStart(8, '0')).join('');
}
const unhex = (s) => Uint8Array.from(s.match(/../g), (x) => parseInt(x, 16));
/** parts: strings, or {oid} for 20 raw bytes. Returns the object with its ID and its bytes as labelled parts. */
function object(type, name, parts) {
  const bytes = (p) => (p.oid ? unhex(p.oid) : enc.encode(p));
  const size = parts.reduce((n, p) => n + bytes(p).length, 0);
  const all = [`${type} ${size}\0`, ...parts];
  const buf = new Uint8Array(all.reduce((n, p) => n + bytes(p).length, 0));
  let at = 0;
  all.forEach((p) => { buf.set(bytes(p), at); at += bytes(p).length; });
  return { type, name, size, parts: all, oid: sha1(buf) };
}
const WHO = 'Jane Dev <jane@example.com>';
export function build({ greeting, code, message, time }) {
  const readme = object('blob', 'README.md', ['# Demo\n']);
  const greet = object('blob', 'greeting.txt', [greeting]);
  const main = object('blob', 'main.py', [code]);
  const src = object('tree', 'src/', ['100644 main.py\0', { oid: main.oid }]);
  const root = object('tree', '/', ['100644 README.md\0', { oid: readme.oid }, '100644 greeting.txt\0', { oid: greet.oid }, '40000 src\0', { oid: src.oid }]);
  const commit = object('commit', 'root commit', [`tree ${root.oid}\nauthor ${WHO} ${time} +0200\ncommitter ${WHO} ${time} +0200\n\n${message}\n`]);
  return { commit, root, readme, greet, src, main };
}
const START = { greeting: 'hello\n', code: 'print("hi")\n', message: 'Add greeting', time: 1758528000 };
const BASE = build(START);
const flipped = (a, b) => unhex(a).reduce((n, x, i) => { let v = x ^ unhex(b)[i]; while (v) { n += v & 1; v >>= 1; } return n; }, 0);

export default function (lab) {
  const s = lab.canvas({ height: 292, label: 'The six objects of a small repository with their object IDs; those that differ from the starting state are marked' });
  const g = lab.canvas({ height: lab.view.clientWidth > 600 ? 170 : 262, label: 'The exact bytes that are hashed for the selected object' });
  let state = { ...START, code: 'print("hi!")\n' }, objs = build(state), pick = 'root';
  const inputs = [];
  const field = (label, key, tail) => {
    const box = document.createElement('label');
    box.className = 'lab__ctl';
    const cap = document.createElement('span');
    cap.textContent = label;
    const input = document.createElement('input');
    Object.assign(input, { type: 'text', value: state[key].replace(/\n$/, ''), maxLength: 40, spellcheck: false, autocomplete: 'off' });
    input.setAttribute('autocapitalize', 'off');
    input.addEventListener('input', () => { state[key] = input.value + tail; objs = build(state); lab.redraw(); });
    inputs.push([input, key]);
    box.append(cap, input);
    lab.controls.append(box);
  };
  field('greeting.txt', 'greeting', '\n');
  field('src/main.py', 'code', '\n');
  field('Commit message', 'message', '');
  const later = lab.toggle({ label: 'Commit one second later', onChange: (v) => { state.time = START.time + (v ? 1 : 0); objs = build(state); } });
  lab.button('Undo all edits', () => { state = { ...START }; later.value = false; inputs.forEach(([el, key]) => { el.value = START[key].replace(/\n$/, ''); }); objs = build(state); });
  const count = lab.readout('New objects');
  const bits = lab.readout('Commit ID bits that differ');
  lab.legend([['c1', 'Same as before the edits'], ['c2', 'New object']]);

  const mono = (surf, size = 12.5, weight = 400) => surf.font(size, weight, '"JetBrains Mono Variable", Consolas, monospace');
  const layout = () => {
    const W = s.w, gap = W > 520 ? 24 : 6, w = Math.min(210, (W - 2 * gap) / 3), h = 56, col = (i) => W / 2 + (i - 1) * (w + gap) - w / 2;
    const y = [2, 80, 158, 236].map((v) => v * 0.985);
    return { w, h, at: { commit: [col(1), y[0]], root: [col(1), y[1]], readme: [col(0), y[2]], greet: [col(1), y[2]], src: [col(2), y[2]], main: [col(2), y[3]] } };
  };
  s.pointer({ onDown: (x, y) => {
    const { w, h, at } = layout();
    const hit = Object.keys(at).find((k) => x >= at[k][0] && x <= at[k][0] + w && y >= at[k][1] && y <= at[k][1] + h);
    if (hit) { pick = hit; lab.redraw(); }
    return false;
  } });

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), { w, h, at } = layout();
    const fresh = (k) => objs[k].oid !== BASE[k].oid;
    [['commit', 'root'], ['root', 'readme'], ['root', 'greet'], ['root', 'src'], ['src', 'main']].forEach(([a, b]) => {
      const x1 = at[a][0] + w / 2, x2 = at[b][0] + w / 2, y1 = at[a][1] + h, y2 = at[b][1];
      s.arrow(x1 + (x2 - x1) * 0.2, y1, x2, y2 - 1, fresh(b) ? c.c2 : c.ink3, 1.6, 7);
    });
    for (const k of Object.keys(at)) {
      const o = objs[k], [x, y] = at[k], col = fresh(k) ? c.c2 : c.c1;
      ctx.beginPath(); ctx.roundRect(x + 1, y, w - 2, h, 5);
      ctx.fillStyle = lab.mix(c.bg, col, 0.15); ctx.fill();
      ctx.strokeStyle = k === pick ? c.ink : col; ctx.lineWidth = k === pick ? 2.6 : 1.4; ctx.stroke();
      s.text(`${o.type} ${k === 'commit' ? '' : o.name}`.trim(), x + w / 2, y + 17, { align: 'center', weight: 650, size: w < 125 ? 12 : 13.5 });
      mono(s, 12.5); ctx.fillStyle = c.ink; ctx.textAlign = 'center';
      ctx.fillText(o.oid.slice(0, w > 160 ? 12 : 8), x + w / 2, y + 34);
      s.text(fresh(k) ? 'new' : 'unchanged', x + w / 2, y + 49, { align: 'center', size: 12, color: c.ink2 });
    }
    // The hashed bytes of the selected object.
    const o = objs[pick], g2 = g.clear();
    g.text(`Bytes hashed for ${o.type} ${o.name}`, 0, 15, { weight: 650 });
    let x = 0, y = 40;
    mono(g); const cw = g2.measureText('0').width, cols = Math.max(20, Math.floor(g.w / cw));
    let col = 0;
    const put = (str, color, bg) => {
      for (const ch of str) {
        if (col >= cols) { col = 0; y += 19; }
        x = col * cw;
        if (bg) { g2.fillStyle = bg; g2.fillRect(x, y - 13, cw + 0.5, 17); }
        g2.fillStyle = color; g2.textAlign = 'left'; g2.fillText(ch, x, y); col++;
      }
    };
    o.parts.forEach((p, i) => {
      mono(g);
      if (p.oid) { put(p.oid, c.ink, lab.mix(c.bg, c.c3, 0.25)); return; }
      for (const ch of p) {
        if (ch === '\0') put('\\0', c.ink2); else if (ch === '\n') { put('\\n', c.ink2); if (o.type === 'commit') { col = 0; y += 19; } } else put(ch, c.ink, i ? null : lab.mix(c.bg, c.accent, 0.2));
      }
    });
    y += 26;
    if (o.type === 'tree') g.text('Shaded entries are 20 raw bytes each, shown here as hex.', 0, y, { color: c.ink2, size: 12.5 });
    y += o.type === 'tree' ? 20 : 0;
    g.text(g.w > 480 ? `SHA-1 = ${o.oid}` : `SHA-1 = ${o.oid.slice(0, 20)}…`, 0, y, { weight: 650, size: 13 });
    count(`${Object.keys(objs).filter(fresh).length} of 6`);
    bits(`${flipped(objs.commit.oid, BASE.commit.oid)} of 160`);
  });
}
