// Byte-pair encoding trained on the text you type. Text is split into words that keep
// their leading space (as GPT-2 does), each word becomes its UTF-8 bytes, and every
// step merges the most frequent adjacent pair. Ties go to the pair seen first.
const MAX = 80;
const decoder = new TextDecoder('utf-8', { fatal: true });
const show = (bytes) => { try { return decoder.decode(new Uint8Array(bytes)).replace(/ /g, '·').replace(/\n/g, '↵'); } catch { return bytes.map((b) => b.toString(16).toUpperCase().padStart(2, '0')).join(' '); } };
const split = (t) => (t.match(/ ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+/gu) || []).map((w) => [...new TextEncoder().encode(w)]);
const pairKey = (a, b) => a * 65536 + b;

function mergeWord(w, a, b, id) {
  const out = [];
  for (let i = 0; i < w.length; i++) { if (i < w.length - 1 && w[i] === a && w[i + 1] === b) { out.push(id); i++; } else out.push(w[i]); }
  return out;
}
export function count(ws) {
  const m = new Map();
  for (const w of ws) for (let i = 0; i + 1 < w.length; i++) { const k = pairKey(w[i], w[i + 1]); m.set(k, (m.get(k) || 0) + 1); }
  return [...m].map(([k, n]) => [Math.floor(k / 65536), k % 65536, n]).sort((x, y) => y[2] - x[2]); // stable sort keeps first-seen order
}
export function train(text) {
  const bytes = Array.from({ length: 256 }, (_, i) => [i]);
  let ws = split(text);
  const states = [ws], merges = [];
  while (merges.length < MAX) {
    const best = count(ws)[0];
    if (!best || best[2] < 2) break;
    const id = bytes.length;
    bytes.push([...bytes[best[0]], ...bytes[best[1]]]);
    merges.push([...best, id]);
    ws = ws.map((w) => mergeWord(w, best[0], best[1], id));
    states.push(ws);
  }
  return { bytes, states, merges };
}

export default function (lab) {
  // Narrow screens need more lines for the same text.
  const top = lab.canvas({ get height() { return lab.view.clientWidth < 600 ? 270 : 172; }, label: 'The text split into its current tokens' });
  const [l, r] = lab.row(2);
  const pairs = lab.canvas({ parent: l, height: 226, label: 'Most frequent adjacent pairs; the first will be merged next' });
  const chart = lab.canvas({ parent: r, height: 226, label: 'Tokens needed for the text against number of merges' });

  const field = (label, value, max, basis) => {
    const box = document.createElement('label');
    box.className = 'lab__ctl';
    box.style.cssText = `flex:${basis};max-width:none`;
    const s = document.createElement('span'); s.textContent = label;
    const input = document.createElement('input');
    Object.assign(input, { type: 'text', maxLength: max, value, autocomplete: 'off', spellcheck: false });
    box.append(s, input);
    lab.controls.append(box);
    return input;
  };
  const text = field('Training text', "She sells seashells by the seashore. The shells she sells are seashells, I'm sure. If she sells seashells on the seashore, I'm sure they're seashore shells.", 180, '1 1 100%');
  const probe = field('Then encode a word', 'shellfish', 24, '1 1 9rem');
  let bpe = train(text.value);
  const n = lab.slider({ label: 'Merges learned', min: 0, max: bpe.merges.length, step: 1, value: 6, format: (v) => `${v} of ${bpe.merges.length}` });
  lab.button('Merge next pair', () => { n.value = Math.min(n.value + 1, bpe.merges.length); }, { primary: true });
  const outT = lab.readout('Tokens'), outV = lab.readout('Vocabulary'), outB = lab.readout('Bytes per token'), outM = lab.readout('Last merge');
  text.addEventListener('input', () => { const keep = n.value; bpe = train(text.value); n.input.max = bpe.merges.length; n.value = Math.min(keep, bpe.merges.length); lab.redraw(); });
  probe.addEventListener('input', () => lab.redraw());

  function chips(ws, x0, y0, last) {
    const { ctx } = top, c = lab.colors;
    let x = x0, y = y0;
    for (const w of ws) for (const id of w) {
      const s = show(bpe.bytes[id]);
      top.font(14);
      const wd = ctx.measureText(s).width + 7;
      if (x + wd > top.w - 2) { x = 2; y += 25; }
      ctx.fillStyle = id === last ? lab.mix(c.bg, c.c2, 0.4) : id > 255 ? lab.mix(c.bg, c.c1, 0.22) : c.surface;
      ctx.fillRect(x, y - 15, wd - 1.5, 21);
      top.text(s, x + 3, y, { size: 14 });
      x += wd;
    }
    return y;
  }
  lab.draw(() => {
    const c = lab.colors, k = Math.min(n.value, bpe.merges.length), ws = bpe.states[k], last = k ? bpe.merges[k - 1][3] : -1;
    top.clear();
    chips(ws, 2, 18, last);
    let enc = split(probe.value);
    bpe.merges.slice(0, k).forEach(([a, b, , id]) => { enc = enc.map((w) => mergeWord(w, a, b, id)); });
    top.text(`Encoding of "${probe.value}": ${enc.flat().length} tokens`, 2, top.h - 38, { color: c.ink2 });
    chips(enc, 2, top.h - 14, -1);

    const ctx = pairs.clear();
    const list = count(ws).slice(0, 7), big = list[0]?.[2] || 1;
    pairs.text('Most frequent pairs now', 2, 14, { color: c.ink2 });
    if (!list.length || big < 2) pairs.text('No pair occurs twice. Training stops.', 2, 44);
    else list.forEach(([a, b, f], i) => {
      const y = 38 + i * 27, w = ((pairs.w - 160) * f) / big;
      pairs.text(`${show(bpe.bytes[a])}  +  ${show(bpe.bytes[b])}`, 2, y, { base: 'middle', size: 14, weight: i ? 400 : 700 });
      ctx.fillStyle = i ? c.c1 : c.c2; ctx.fillRect(126, y - 8, w, 16);
      pairs.text(f, 132 + w, y, { base: 'middle', color: c.ink2 });
    });

    chart.clear();
    const len = bpe.states.map((s) => s.reduce((t, w) => t + w.length, 0));
    const p = chart.plot({ x: [0, Math.max(bpe.merges.length, 1)], y: [0, Math.max(len[0], 1)], xlabel: 'merges learned', ylabel: 'tokens in the text', yticks: 4, xfmt: String });
    p.line(len.map((v, i) => [i, v]), { color: c.c1 });
    p.points([[k, len[k]]], { color: c.c2, r: 6 });

    outT(`${len[k]} (from ${len[0]} bytes)`);
    outV(`256 bytes + ${k}`);
    outB(len[k] ? (len[0] / len[k]).toFixed(2) : '0');
    outM(k ? `"${show(bpe.bytes[bpe.merges[k - 1][0]])}" + "${show(bpe.bytes[bpe.merges[k - 1][1]])}", ${bpe.merges[k - 1][2]} times` : 'none');
  });
}
