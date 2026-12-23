// Myers' greedy O(ND) diff (1986). Each letter stands for one line of a file.
// The edit graph has A across and B down: right = delete a line of A, down =
// insert a line of B, diagonal = keep a matching line for free. V[k] is the
// furthest x reached on diagonal k = x - y using d edits.
export function myers(a, b) {
  const N = a.length, M = b.length, V = new Map([[1, 0]]), hist = [], moves = [];
  for (let d = 0; d <= N + M; d++) {
    hist.push(new Map(V));
    for (let k = -d; k <= d; k += 2) {
      const down = k === -d || (k !== d && V.get(k - 1) < V.get(k + 1));
      const x0 = down ? V.get(k + 1) : V.get(k - 1), y0 = x0 - (down ? k + 1 : k - 1);
      const x1 = down ? x0 : x0 + 1, y1 = x1 - k;
      let x = x1, y = y1;
      while (x < N && y < M && a[x] === b[y]) { x++; y++; }
      V.set(k, x);
      if (x1 <= N && y1 <= M) moves.push({ d, k, x0, y0, x1, y1, x, y });
      if (x >= N && y >= M) return { d, hist, moves };
    }
  }
  return null;
}
/** Read the script back from the end: [[op, text, x, y], ...] with op '=', '-', '+'. */
export function script(a, b, r) {
  let x = a.length, y = b.length;
  const out = [];
  for (let d = r.d; d >= 0; d--) {
    const V = r.hist[d], k = x - y;
    const down = k === -d || (k !== d && V.get(k - 1) < V.get(k + 1));
    const px = down ? V.get(k + 1) : V.get(k - 1), py = px - (down ? k + 1 : k - 1);
    const sx = d ? (down ? px : px + 1) : 0, sy = d ? sx - k : 0;
    while (x > sx && y > sy) { x--; y--; out.push(['=', a[x], x, y]); }
    if (d) { out.push(down ? ['+', b[py], px, py] : ['-', a[px], px, py]); x = px; y = py; }
  }
  return out.reverse();
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.95, minHeight: 300, maxHeight: 430, label: 'Edit graph of the two sequences with the furthest-reaching paths for each number of edits' });
  const g = lab.canvas({ parent: right, aspect: 0.95, minHeight: 300, maxHeight: 430, label: 'The diff read from the shortest path' });
  let a = 'ABCABBA', b = 'CBABAC', r, path, steps;
  const word = (label, value, set) => {
    const box = document.createElement('label');
    box.className = 'lab__ctl';
    const cap = document.createElement('span');
    cap.textContent = label;
    const input = document.createElement('input');
    Object.assign(input, { type: 'text', value, maxLength: 12, spellcheck: false, autocomplete: 'off' });
    input.addEventListener('input', () => { set(Array.from(input.value.toUpperCase()).slice(0, 12)); rebuild(); lab.redraw(); });
    box.append(cap, input);
    lab.controls.append(box);
  };
  word('Old file (one letter per line)', a, (v) => { a = v; });
  word('New file', b, (v) => { b = v; });
  steps = lab.slider({ label: 'Edits explored, d', min: 0, max: 5, step: 1, value: 5, format: String });
  const rebuild = () => { r = myers(a, b); path = script(a, b, r); steps.input.max = r.d; steps.value = r.d; };
  a = [...a]; b = [...b];
  rebuild();
  const edits = lab.readout('Shortest edit script');
  const kept = lab.readout('Lines kept');
  const seen = lab.readout('Endpoints explored');
  lab.legend([['c1', 'Furthest-reaching paths so far'], ['c2', 'Reached with exactly d edits'], ['ink', 'Shortest path']]);

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), N = a.length, M = b.length, d = steps.value, done = d >= r.d;
    const u = Math.min((s.w - 44) / Math.max(N, 1), (s.h - 44) / Math.max(M, 1), 62), ox = 30 + (s.w - 44 - u * N) / 2, oy = 30;
    const X = (x) => ox + x * u, Y = (y) => oy + y * u;
    const seg = (x1, y1, x2, y2, color, width, dash = []) => { ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash); ctx.beginPath(); ctx.moveTo(X(x1), Y(y1)); ctx.lineTo(X(x2), Y(y2)); ctx.stroke(); ctx.setLineDash([]); };
    for (let x = 0; x <= N; x++) seg(x, 0, x, M, c.line, 1);
    for (let y = 0; y <= M; y++) seg(0, y, N, y, c.line, 1);
    a.forEach((ch, i) => s.text(ch, X(i + 0.5), oy - 11, { align: 'center', size: 15, weight: 650 }));
    b.forEach((ch, j) => s.text(ch, ox - 15, Y(j + 0.5), { align: 'center', base: 'middle', size: 15, weight: 650 }));
    for (let x = 0; x < N; x++) for (let y = 0; y < M; y++) if (a[x] === b[y]) seg(x, y, x + 1, y + 1, c.line2, 1.6, [4, 4]);
    const live = r.moves.filter((m) => m.d <= d);
    live.forEach((m) => { if (m.d) seg(m.x0, m.y0, m.x1, m.y1, c.c1, 2); if (m.x > m.x1) seg(m.x1, m.y1, m.x, m.y, c.c1, 2); });
    if (done) path.forEach(([op, , x, y]) => seg(x, y, x + (op !== '+'), y + (op !== '-'), c.ink, 4.5));
    live.forEach((m) => { const now = m.d === d; s.dot(X(m.x), Y(m.y), now ? 9 : 4, now ? c.c2 : c.c1, now); if (now) s.text(m.d, X(m.x), Y(m.y) + 0.5, { color: c.bg, align: 'center', base: 'middle', size: 12, weight: 700 }); });

    g.clear();
    g.text(done ? 'Diff read from the path' : `After ${d} edit${d === 1 ? '' : 's'}`, 4, 18, { weight: 650, size: 15 });
    if (!done) {
      ['No path has reached the bottom-right', 'corner yet. Each numbered point is as far', 'as any path can get on its diagonal.'].forEach((t, i) => g.text(t, 4, 44 + i * 20, { color: c.ink2 }));
    } else {
      const rows = path.length, two = rows * 21 + 40 > g.h, per = two ? Math.ceil(rows / 2) : rows, w = two ? g.w / 2 - 6 : Math.min(g.w - 8, 240);
      path.forEach(([op, ch], i) => {
        const x = 4 + Math.floor(i / per) * (w + 8), y = 32 + (i % per) * 21;
        if (op !== '=') { g.ctx.fillStyle = lab.mix(c.bg, op === '+' ? c.c3 : c.c2, 0.22); g.ctx.fillRect(x, y, w, 20); }
        g.font(14, op === '=' ? 400 : 650, '"JetBrains Mono Variable", Consolas, monospace');
        g.ctx.textAlign = 'left'; g.ctx.fillStyle = c.ink; g.ctx.fillText(`${op === '=' ? ' ' : op} ${ch}`, x + 8, y + 15);
        g.text({ '=': 'keep', '-': 'delete', '+': 'insert' }[op], x + 52, y + 15, { color: c.ink2, size: 12.5 });
      });
    }
    edits(done ? `${r.d} edits` : `more than ${d}`);
    kept(done ? path.filter((p) => p[0] === '=').length : '…');
    seen(`${live.length} of ${(N + 1) * (M + 1)} grid points`);
  });
}
