// Levenshtein distance by the Wagner-Fischer table, filled in row order.
// D[i][j] = distance between the first i letters of A and the first j letters of B.
const MAX = 10;
function table(a, b) {
  const D = Array.from({ length: a.length + 1 }, (_, i) => Array.from({ length: b.length + 1 }, (_, j) => (i && j ? 0 : i + j)));
  for (let i = 1; i <= a.length; i++) for (let j = 1; j <= b.length; j++) D[i][j] = Math.min(D[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1), D[i - 1][j] + 1, D[i][j - 1] + 1);
  return D;
}
/** Walk back from (i, j); ties go to the diagonal. Returns [[i, j, op], ...] from the start. */
function traceback(D, a, b, i, j) {
  const out = [];
  while (i || j) {
    if (i && j && D[i][j] === D[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1)) { out.push([i, j, a[i - 1] === b[j - 1] ? 'keep' : 'sub']); i--; j--; }
    else if (i && D[i][j] === D[i - 1][j] + 1) { out.push([i, j, 'del']); i--; }
    else { out.push([i, j, 'ins']); j--; }
  }
  return out.reverse();
}
/** Calls made by the plain recursion with no table. */
function naiveCalls(m, n) {
  const T = Array.from({ length: m + 1 }, () => Array(n + 1).fill(1));
  for (let i = 1; i <= m; i++) for (let j = 1; j <= n; j++) T[i][j] = 1 + T[i - 1][j] + T[i][j - 1] + T[i - 1][j - 1];
  return T[m][n];
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.92, minHeight: 300, maxHeight: 400, label: 'Table of edit distances between prefixes of the two words, with the traceback path' });
  const g = lab.canvas({ parent: right, height: 300, label: 'The calculation for the selected cell, and the alignment read from the traceback' });
  let a = 'kitten', b = 'sitting', D, filled, pick = null, acc = 0;

  const word = (label, value, set) => {
    const box = document.createElement('label');
    box.className = 'lab__ctl';
    const cap = document.createElement('span');
    cap.textContent = label;
    const input = document.createElement('input');
    Object.assign(input, { type: 'text', value, maxLength: MAX, spellcheck: false, autocomplete: 'off' });
    input.setAttribute('autocapitalize', 'off');
    input.addEventListener('input', () => { set(Array.from(input.value.toLowerCase()).slice(0, MAX).join('')); lab.play(false); rebuild(); lab.redraw(); });
    box.append(cap, input);
    lab.controls.append(box);
  };
  const total = () => a.length * b.length;
  function rebuild() { D = table(a, b); filled = total(); pick = null; }
  const cellAt = (n) => [Math.floor((n - 1) / b.length) + 1, ((n - 1) % b.length) + 1];
  const isFilled = (i, j) => !i || !j || (i - 1) * b.length + j <= filled;
  function step() { if (filled >= total()) filled = 0; filled = Math.min(filled + 1, total()); pick = null; }

  word('From', a, (v) => { a = v; });
  word('To', b, (v) => { b = v; });
  rebuild();
  lab.loop((dt) => {
    if (!total()) { lab.play(false); return; }
    if (filled >= total() && !acc) filled = 0;
    acc += dt;
    if (acc > 0.16) { acc = 1e-6; filled++; pick = null; if (filled >= total()) { acc = 0; lab.play(false); } }
  }, { autoplay: false });
  lab.button('Step', () => { lab.play(false); step(); });
  lab.button('Fill all', () => { lab.play(false); acc = 0; filled = total(); pick = null; });
  const dist = lab.readout('Distance');
  const cells = lab.readout('Table cells');
  const calls = lab.readout('Calls without a table');
  lab.legend([['c1', 'Keep'], ['c2', 'Substitute'], ['c3', 'Delete'], ['c4', 'Insert']]);

  const geom = () => { const u = Math.min(s.w / (b.length + 2), s.h / (a.length + 2), 46); return { u, x: (s.w - u * (b.length + 2)) / 2 + u, y: u }; };
  const choose = (px, py) => {
    const { u, x, y } = geom(), j = Math.floor((px - x) / u), i = Math.floor((py - y) / u);
    pick = i >= 0 && j >= 0 && i <= a.length && j <= b.length && isFilled(i, j) ? [i, j] : null;
  };
  s.pointer({ onDown: (x, y) => { choose(x, y); return false; }, onHover: choose });
  // A lifted finger also "leaves"; keep the tapped cell selected.
  s.el.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') { pick = null; lab.redraw(); } });
  s.el.addEventListener('pointerdown', () => lab.redraw());

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), { u, x, y } = geom();
    const tone = { keep: c.c1, sub: c.c2, del: c.c3, ins: c.c4 };
    const done = filled >= total();
    const cur = pick || (done ? [a.length, b.length] : filled ? cellAt(filled) : [0, 0]);
    const path = done || pick ? traceback(D, a, b, ...cur) : [];
    const on = new Map(path.map(([i, j, op]) => [`${i},${j}`, op]));
    const fs = Math.max(12, Math.min(17, u * 0.45));
    const mid = (i, j) => [x + (j + 0.5) * u, y + (i + 0.5) * u];
    for (let j = 0; j < b.length; j++) s.text(b[j], mid(0, j + 1)[0], y - u * 0.35, { align: 'center', size: fs, weight: 650 });
    for (let i = 0; i < a.length; i++) s.text(a[i], x - u * 0.4, mid(i + 1, 0)[1], { align: 'center', base: 'middle', size: fs, weight: 650 });
    const span = Math.max(1, a.length, b.length);
    for (let i = 0; i <= a.length; i++) for (let j = 0; j <= b.length; j++) {
      const ok = isFilled(i, j), op = on.get(`${i},${j}`) || (path.length && !i && !j ? 'start' : null);
      ctx.fillStyle = !ok ? c.bg : op ? lab.mix(c.bg, tone[op] || c.ink3, 0.32) : lab.mix(c.bg, c.ink3, 0.05 + (0.3 * D[i][j]) / span);
      ctx.fillRect(x + j * u, y + i * u, u, u);
      ctx.strokeStyle = c.line2; ctx.lineWidth = 1; ctx.strokeRect(x + j * u, y + i * u, u, u);
      if (ok) s.text(D[i][j], ...mid(i, j), { align: 'center', base: 'middle', size: fs, weight: op ? 700 : 400 });
    }
    ctx.strokeStyle = c.accent; ctx.lineWidth = 3;
    ctx.strokeRect(x + cur[1] * u + 1, y + cur[0] * u + 1, u - 2, u - 2);

    // Right panel: the recurrence at the current cell, then the alignment.
    g.clear();
    const [i, j] = cur;
    const q = (t) => `“${t}”`;
    let ty = 18;
    const line = (t, o = {}) => { g.text(t, 4, ty, o); ty += 21; };
    line(`From ${q(a.slice(0, i))} to ${q(b.slice(0, j))}: ${D[i][j]}`, { weight: 650, size: 15 });
    if (i && j) {
      const same = a[i - 1] === b[j - 1];
      const opts = [[D[i - 1][j - 1] + (same ? 0 : 1), `diagonal ${D[i - 1][j - 1]} + ${same ? 0 : 1}`, same ? `keep ${a[i - 1]}` : `${a[i - 1]} becomes ${b[j - 1]}`], [D[i - 1][j] + 1, `above ${D[i - 1][j]} + 1`, `delete ${a[i - 1]}`], [D[i][j - 1] + 1, `left ${D[i][j - 1]} + 1`, `insert ${b[j - 1]}`]];
      for (const [v, how, what] of opts) line(`${how} = ${v}   (${what})${v === D[i][j] ? '  ← min' : ''}`, { color: v === D[i][j] ? c.ink : c.ink2, weight: v === D[i][j] ? 600 : 400 });
    } else line(i || j ? 'Edge: one word is empty, so the cost is the length of the other.' : 'Two empty strings: nothing to do.', { color: c.ink2, size: 12.5 });
    ty = 124;
    if (path.length) {
      line('Alignment (follow the coloured path)', { weight: 650 });
      const w = Math.min(30, (g.w - 8) / path.length), f = Math.max(12, w * 0.6);
      path.forEach(([pi, pj, op], n) => {
        const cx = 4 + (n + 0.5) * w;
        g.ctx.fillStyle = lab.mix(c.bg, tone[op], 0.32);
        g.ctx.fillRect(4 + n * w + 1, 138, w - 2, 86);
        g.text(op === 'ins' ? '–' : a[pi - 1], cx, 158, { align: 'center', size: f, base: 'middle' });
        g.text({ keep: '=', sub: '≠', del: '×', ins: '+' }[op], cx, 181, { align: 'center', size: 13, base: 'middle', color: c.ink2 });
        g.text(op === 'del' ? '–' : b[pj - 1], cx, 204, { align: 'center', size: f, base: 'middle' });
      });
      const n = (k) => path.filter((p) => p[2] === k).length;
      g.text(`${n('keep')} kept, ${n('sub')} substituted, ${n('del')} deleted, ${n('ins')} inserted`, 4, 248, { color: c.ink2 });
    } else if (!done) line('The alignment appears once the table is full.', { color: c.ink2 });
    dist(done ? D[a.length][b.length] : '…');
    cells(`${(a.length + 1) * (b.length + 1)}`);
    calls(naiveCalls(a.length, b.length).toLocaleString('en-US'));
  });
}
