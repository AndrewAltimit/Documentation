// State-vector simulator for three qubits. Each column applies its gates at once;
// a control dot in a column conditions every other gate in that column on that qubit being 1.
const R = Math.SQRT1_2, c8 = Math.cos(Math.PI / 4);
const M = { // [[re, im] x 4], row major
  H: [[R, 0], [R, 0], [R, 0], [-R, 0]], X: [[0, 0], [1, 0], [1, 0], [0, 0]], Z: [[1, 0], [0, 0], [0, 0], [-1, 0]],
  S: [[1, 0], [0, 0], [0, 0], [0, 1]], T: [[1, 0], [0, 0], [0, 0], [c8, c8]],
};
const NQ = 3, COLS = 7;
// One string per qubit, one character per column.
const PRESETS = {
  ghz: ['H●.....', '.X●....', '..X....'],
  bell: ['H●.....', '.X.....', '.......'],
  phase: ['HTTH...', 'HTTTTH.', '.......'],
  secret: ['H.●H...', 'H..H...', 'XHXH...'],
  grover: ['H●HX●XH', 'HZHXZXH', '.......'],
};

function run(grid, upto) {
  let v = Array.from({ length: 1 << NQ }, (_, i) => [i ? 0 : 1, 0]);
  for (let c = 0; c < upto; c++) {
    let mask = 0;
    for (let q = 0; q < NQ; q++) if (grid[q][c] === '●') mask |= 1 << (NQ - 1 - q);
    for (let q = 0; q < NQ; q++) {
      const u = M[grid[q][c]];
      if (!u) continue;
      const bit = 1 << (NQ - 1 - q), out = v.map((a) => a.slice());
      for (let i = 0; i < v.length; i++) {
        if (i & bit || (i & mask) !== mask) continue;
        const a = v[i], b = v[i | bit];
        const lin = (p, r) => [p[0] * a[0] - p[1] * a[1] + r[0] * b[0] - r[1] * b[1], p[0] * a[1] + p[1] * a[0] + r[0] * b[1] + r[1] * b[0]];
        out[i] = lin(u[0], u[1]); out[i | bit] = lin(u[2], u[3]);
      }
      v = out;
    }
  }
  return v;
}
/** Entanglement of qubit q with the rest: entropy in bits of its reduced state. */
function entropy(v, q) {
  const bit = 1 << (NQ - 1 - q);
  let p = 0, x = 0, y = 0;
  v.forEach((a, i) => { if (i & bit) return; const b = v[i | bit]; p += a[0] ** 2 + a[1] ** 2; x += a[0] * b[0] + a[1] * b[1]; y += a[0] * b[1] - a[1] * b[0]; });
  const r = Math.min(1, Math.hypot(2 * p - 1, 2 * x, 2 * y));
  return [(1 + r) / 2, (1 - r) / 2].reduce((h, t) => h - (t > 1e-12 ? t * Math.log2(t) : 0), 0);
}

export default function (lab) {
  const s = lab.canvas({ aspect: 0.28, minHeight: 200, maxHeight: 230, label: 'Circuit of three qubit wires; tap a cell to place the selected gate' });
  const g = lab.canvas({ aspect: 0.34, minHeight: 250, maxHeight: 290, label: 'Probability and phase of each of the eight basis states' });
  let grid, at = COLS;
  const preset = lab.select({ label: 'Load a circuit', value: 'ghz', options: [['ghz', 'GHZ state'], ['bell', 'Bell pair'], ['phase', 'Phase becomes probability'], ['secret', 'Bernstein–Vazirani, s = 10'], ['grover', 'Grover on two qubits']], onChange: load });
  const tool = lab.select({ label: 'Gate to place', value: 'H', options: [['H', 'H'], ['X', 'X'], ['Z', 'Z'], ['S', 'S'], ['T', 'T'], ['●', '● control'], ['.', 'Erase']] });
  function load() { grid = PRESETS[preset.value].map((r) => r.split('')); at = COLS; }
  load();
  lab.button('Clear', () => { grid = Array.from({ length: NQ }, () => Array(COLS).fill('.')); at = COLS; });
  lab.button('Step', () => { at = at >= COLS ? 0 : at + 1; }, { primary: true });
  const ent = [0, 1, 2].map((q) => lab.readout(`Entanglement of q${q}`));

  const geo = () => { const x0 = 62, cw = (s.w - x0 - 14) / COLS, rh = (s.h - 34) / NQ; return { x0, cw, rh, y: (q) => 24 + rh * (q + 0.5), x: (c) => x0 + cw * (c + 0.5) }; };
  s.el.addEventListener('click', (e) => {
    const r = s.el.getBoundingClientRect(), k = geo();
    const c = Math.floor((e.clientX - r.left - k.x0) / k.cw), q = Math.floor((e.clientY - r.top - 24) / k.rh);
    if (c < 0 || c >= COLS || q < 0 || q >= NQ) return;
    grid[q][c] = grid[q][c] === tool.value ? '.' : tool.value; at = COLS;
    lab.redraw();
  });
  s.el.style.cursor = 'pointer';

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), k = geo(), b = Math.min(k.cw, k.rh) * 0.68;
    if (at < COLS) { ctx.fillStyle = c.surface; ctx.fillRect(k.x0 + at * k.cw, 18, s.w - k.x0 - at * k.cw - 8, s.h - 24); }
    for (let q = 0; q < NQ; q++) {
      s.text(`q${q}: |0⟩`, 4, k.y(q), { base: 'middle', color: c.ink2 });
      ctx.lineWidth = 1.5; ctx.strokeStyle = c.ink3; ctx.beginPath(); ctx.moveTo(k.x0 - 6, k.y(q)); ctx.lineTo(s.w - 6, k.y(q)); ctx.stroke();
    }
    for (let col = 0; col < COLS; col++) {
      const used = [0, 1, 2].filter((q) => grid[q][col] !== '.');
      if (used.length > 1 && used.some((q) => grid[q][col] === '●')) { ctx.strokeStyle = c.ink2; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(k.x(col), k.y(used[0])); ctx.lineTo(k.x(col), k.y(used[used.length - 1])); ctx.stroke(); }
      for (let q = 0; q < NQ; q++) {
        const t = grid[q][col], x = k.x(col), y = k.y(q);
        if (t === '●') s.dot(x, y, 7, c.ink, false);
        else if (M[t]) {
          ctx.fillStyle = lab.mix(c.bg, c.c1, 0.16); ctx.strokeStyle = c.c1; ctx.lineWidth = 1.5;
          ctx.beginPath(); ctx.rect(x - b / 2, y - b / 2, b, b); ctx.fill(); ctx.stroke();
          s.text(t, x, y, { align: 'center', base: 'middle', weight: 650, size: 15 });
        } else { ctx.fillStyle = c.line2; ctx.beginPath(); ctx.arc(x, y, 2, 0, 7); ctx.fill(); }
      }
    }
    const lx = k.x0 + at * k.cw;
    ctx.setLineDash([5, 4]); ctx.strokeStyle = c.accent; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(lx, 18); ctx.lineTo(lx, s.h - 6); ctx.stroke(); ctx.setLineDash([]);
    s.text('state shown here', lx, 12, { color: c.accent, size: 12, align: at < 2 ? 'left' : at > COLS - 2 ? 'right' : 'center' });

    const v = run(grid, at);
    g.clear();
    const box = { x: 0, y: 0, w: g.w, h: g.h - 46 };
    const p = g.plot({ box, x: [-0.6, 7.6], y: [0, 1], ylabel: 'probability', xticks: [], yticks: [0, 0.25, 0.5, 0.75, 1] });
    const w = (p.box.w / 8.2) * 0.62;
    v.forEach((a, i) => {
      const pr = a[0] ** 2 + a[1] ** 2, x = p.X(i);
      g.ctx.fillStyle = c.c1; g.ctx.fillRect(x - w / 2, p.Y(pr), w, p.Y(0) - p.Y(pr));
      g.text(`|${i.toString(2).padStart(3, '0')}⟩`, x, p.Y(0) + 18, { align: 'center', size: g.w < 420 ? 12 : 13 });
      const r = 11, y = p.Y(0) + 40;
      g.ctx.lineWidth = 1.2; g.ctx.strokeStyle = pr > 1e-6 ? c.ink3 : c.line; g.ctx.beginPath(); g.ctx.arc(x, y, r, 0, 7); g.ctx.stroke();
      if (pr > 1e-6) { const m = Math.sqrt(pr); g.arrow(x, y, x + (r * a[0]) / m, y - (r * a[1]) / m, c.c2, 2, 6); }
    });
    g.text('phase', 4, p.Y(0) + 44, { size: 12, color: c.ink2 });
    ent.forEach((r, q) => r(`${(entropy(v, q) + 1e-9).toFixed(2)} bit`));
  });
}
