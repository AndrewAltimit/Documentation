// Huffman's algorithm on the letters of a short text: repeatedly merge the two
// lightest trees. Ties go to the tree that was created first.
export function build(text) {
  const n = {};
  [...text].forEach((ch) => { n[ch] = (n[ch] || 0) + 1; });
  let forest = Object.entries(n).sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1)).map(([ch, w], i) => ({ ch, w, id: i }));
  const leaves = forest, stages = [forest];
  let id = forest.length;
  while (forest.length > 1) {
    const [a, b] = [...forest].sort((x, y) => x.w - y.w || x.id - y.id);
    const node = { w: a.w + b.w, id: id++, kids: [b, a] }; // heavier child on the 0 branch
    forest = forest.filter((t) => t !== a && t !== b).concat(node);
    stages.push(forest);
  }
  const code = {};
  const walk = (t, c) => { if (t.ch !== undefined) code[t.ch] = c || '0'; else { walk(t.kids[0], `${c}0`); walk(t.kids[1], `${c}1`); } };
  if (leaves.length) walk(forest[0], '');
  return { leaves, stages, code };
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, height: 340, label: 'The forest of Huffman trees after the chosen number of merges' });
  const g = lab.canvas({ parent: right, height: 340, label: 'Code words and their lengths against the ideal length' });
  const box = document.createElement('label'); box.className = 'lab__ctl';
  const cap = document.createElement('span'); cap.textContent = 'Text';
  const input = document.createElement('input');
  Object.assign(input, { type: 'text', value: 'abracadabra', maxLength: 40, spellcheck: false, autocomplete: 'off' });
  input.addEventListener('input', () => { update(); lab.redraw(); });
  box.append(cap, input); lab.controls.append(box);
  let r;
  const step = lab.slider({ label: 'Merges done', min: 0, max: 4, step: 1, value: 4, format: String });
  const H = lab.readout('Entropy'), L = lab.readout('Average code length'), T = lab.readout('Total');
  function update() { r = build([...input.value].slice(0, 40)); step.input.max = Math.max(r.stages.length - 1, 0); step.value = r.stages.length - 1; }
  update();
  lab.legend([['c1', 'Huffman code length'], ['ink', 'Ideal length log₂(1/p)']]);
  const show = (ch) => (ch === ' ' ? '␣' : ch);
  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), total = r.leaves.reduce((a, x) => a + x.w, 0);
    g.clear();
    if (!total) { s.text('Type some text to build a code for it.', 4, 40, { color: c.ink2 }); H('–'); L('–'); T('–'); return; }
    // Leaves are placed in final-tree order so nothing jumps between stages.
    const order = [], visit = (t) => (t.kids ? t.kids.forEach(visit) : order.push(t));
    visit(r.stages[r.stages.length - 1][0]);
    const u = s.w / order.length, R = Math.min(15, u * 0.44), depth = (t) => (t.kids ? 1 + Math.max(...t.kids.map(depth)) : 0);
    const D = Math.max(depth(r.stages[r.stages.length - 1][0]), 1), dy = (s.h - 66) / D, xs = new Map(order.map((t, i) => [t, (i + 0.5) * u]));
    const X = (t) => { if (!xs.has(t)) xs.set(t, (X(t.kids[0]) + X(t.kids[1])) / 2); return xs.get(t); }, Y = (t) => s.h - 42 - depth(t) * dy;
    const forest = r.stages[step.value], sorted = [...forest].sort((a, b) => a.w - b.w || a.id - b.id), next = new Set(forest.length > 1 ? sorted.slice(0, 2) : []);
    const draw = (t, root) => {
      if (t.kids) t.kids.forEach((k, i) => { ctx.strokeStyle = c.ink3; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(X(t), Y(t)); ctx.lineTo(X(k), Y(k)); ctx.stroke(); const f = 0.52; s.text(i, X(t) + (X(k) - X(t)) * f + (i ? 7 : -7), Y(t) + (Y(k) - Y(t)) * f, { align: 'center', base: 'middle', size: 13, weight: 650, color: c.ink2 }); draw(k); });
      const hot = root && next.has(t);
      ctx.beginPath(); ctx.arc(X(t), Y(t), R, 0, 7); ctx.fillStyle = hot ? c.c2 : t.kids ? c.bg : lab.mix(c.bg, c.c1, 0.22); ctx.fill(); ctx.strokeStyle = hot ? c.c2 : t.kids ? c.ink2 : c.c1; ctx.lineWidth = 1.6; ctx.stroke();
      if (R > 7) s.text(t.w, X(t), Y(t) + 0.5, { align: 'center', base: 'middle', size: 12.5, weight: 650, color: hot ? c.bg : c.ink });
      if (!t.kids) s.text(show(t.ch), X(t), s.h - 10, { align: 'center', size: 15, weight: 650 });
    };
    forest.forEach((t) => draw(t, true));
    if (forest.length > 1) s.text(`next: join the two lightest, ${sorted[0].w} + ${sorted[1].w}`, 2, 14, { color: c.ink2, size: 13 });
    // code table with bars
    const rows = r.leaves.slice(0, 14), rh = Math.min((g.h - 30) / rows.length, 34), ideal = (x) => Math.log2(total / x.w), longest = Math.max(...r.leaves.map((x) => Math.max(r.code[x.ch].length, ideal(x))));
    const bx = 118, bw = (g.w - bx - 8) / Math.max(longest, 1);
    g.text('letter', 0, 14, { color: c.ink2, size: 12.5 }); g.text('code', 46, 14, { color: c.ink2, size: 12.5 }); g.text('bits', bx, 14, { color: c.ink2, size: 12.5 });
    rows.forEach((x, i) => {
      const y = 24 + i * rh, code = r.code[x.ch], done = forest.length === 1;
      g.text(`${show(x.ch)} ×${x.w}`, 0, y + rh / 2, { base: 'middle', weight: 600 });
      g.font(13, 500, '"JetBrains Mono Variable", Consolas, monospace'); g.ctx.fillStyle = done ? c.ink : c.ink3; g.ctx.textBaseline = 'middle'; g.ctx.fillText(done ? code : '…', 46, y + rh / 2);
      g.ctx.fillStyle = c.c1; g.ctx.globalAlpha = done ? 0.75 : 0.15; g.ctx.fillRect(bx, y + rh * 0.22, code.length * bw, rh * 0.56); g.ctx.globalAlpha = 1;
      g.ctx.strokeStyle = c.ink; g.ctx.lineWidth = 2.5; g.ctx.beginPath(); g.ctx.moveTo(bx + ideal(x) * bw, y + rh * 0.1); g.ctx.lineTo(bx + ideal(x) * bw, y + rh * 0.9); g.ctx.stroke();
    });
    const bits = r.leaves.reduce((a, x) => a + x.w * r.code[x.ch].length, 0);
    H(`${r.leaves.reduce((a, x) => a + (x.w / total) * ideal(x), 0).toFixed(3)} bits/letter`);
    L(`${(bits / total).toFixed(3)} bits/letter`);
    T(`${bits} bits, against ${8 * total} in ASCII`);
  });
}
