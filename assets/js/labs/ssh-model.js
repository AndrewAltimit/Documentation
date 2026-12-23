// Su-Schrieffer-Heeger chain with open ends: H = sum v |A,n><B,n| + w |B,n><A,n+1| + h.c.
// The open chain is a real symmetric tridiagonal matrix, diagonalised with the implicit QL algorithm.
const CELLS = 20, N = 2 * CELLS;

/** Eigenvalues of a symmetric tridiagonal matrix (diagonal d, off-diagonal e); with vecs, also the eigenvectors z[row][state]. */
function tridiag(d0, e0, vecs) {
  const n = d0.length, d = [...d0], e = [...e0, 0];
  const z = vecs ? d.map((_, i) => d.map((__, j) => +(i === j))) : null;
  for (let l = 0; l < n; l++) {
    for (let it = 0; it < 60; it++) {
      let m = l;
      for (; m < n - 1; m++) if (Math.abs(e[m]) <= 1e-15 * (Math.abs(d[m]) + Math.abs(d[m + 1])) + 1e-18) break;
      if (m === l) break;
      let g = (d[l + 1] - d[l]) / (2 * e[l]), r = Math.hypot(g, 1);
      g = d[m] - d[l] + e[l] / (g + (g >= 0 ? r : -r));
      let s = 1, c = 1, p = 0, i = m - 1;
      for (; i >= l; i--) {
        let f = s * e[i];
        const b = c * e[i];
        r = Math.hypot(f, g); e[i + 1] = r;
        if (r === 0) { d[i + 1] -= p; e[m] = 0; break; }
        s = f / r; c = g / r;
        g = d[i + 1] - p; r = (d[i] - g) * s + 2 * c * b;
        p = s * r; d[i + 1] = g + p; g = c * r - b;
        if (z) for (let k = 0; k < n; k++) { f = z[k][i + 1]; z[k][i + 1] = s * z[k][i] + c * f; z[k][i] = c * z[k][i] - s * f; }
      }
      if (r === 0 && i >= l) continue;
      d[l] -= p; e[l] = g; e[m] = 0;
    }
  }
  const order = d.map((_, i) => i).sort((a, b) => d[a] - d[b]);
  return { E: order.map((i) => d[i]), vec: (k) => z.map((row) => row[order[k]]) };
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.72, minHeight: 260, maxHeight: 340, drag: true, label: 'Energy levels of the open chain against the intra-cell hopping v; two levels sit at zero energy when v is less than w' });
  const g = lab.canvas({ parent: right, aspect: 0.72, minHeight: 260, maxHeight: 340, label: 'The vector h(k) tracing a circle in the plane; it encloses the origin when v is less than w' });
  const b = lab.canvas({ height: 230, label: 'Probability of the two levels nearest zero energy on each site of the chain' });
  const v = lab.slider({ label: 'Hopping v (w = 1)', min: 0, max: 2, step: 0.01, value: 0.55, format: (x) => x.toFixed(2) });
  const kind = lab.select({ label: 'Disorder', options: [['none', 'None'], ['hop', 'Random hoppings'], ['site', 'Random on-site energies']], value: 'none' });
  const W = lab.slider({ label: 'Disorder strength', min: 0, max: 1, step: 0.05, value: 0.4, format: (x) => x.toFixed(2) });
  let seed = 3;
  lab.button('New sample', () => { seed++; });
  lab.legend([['c1', 'A sites'], ['c2', 'B sites']]);
  const wind = lab.readout('Winding number (clean chain)'), gap = lab.readout('Clean bulk gap'), near = lab.readout('Levels nearest zero'), len = lab.readout('Edge-state decay length');
  s.pointer({ onDown: (x) => set(x), onMove: (x) => set(x) });
  let plot = null;
  const set = (x) => { if (plot) v.value = lab.clamp(plot.invX(x), 0, 2); };

  const chain = (vv) => {
    const r = lab.rng(seed), on = kind.value, d = [], e = [];
    for (let i = 0; i < N; i++) {
      const a = (r() - 0.5) * W.value, q = (r() - 0.5) * W.value;
      d.push(on === 'site' ? a : 0);
      if (i < N - 1) e.push((i % 2 ? 1 : vv) + (on === 'hop' ? q : 0));
    }
    return [d, e];
  };

  lab.draw(() => {
    const c = lab.colors, vv = v.value;
    // spectrum against v
    s.clear();
    plot = s.plot({ x: [0, 2], y: [-3, 3], xlabel: 'intra-cell hopping v / w', ylabel: 'energy / w', xticks: 4 });
    const cols = [];
    for (let i = 0; i <= 80; i++) cols.push(tridiag(...chain(i / 40)).E);
    for (let k = 0; k < N; k++) {
      const mid = k === CELLS || k === CELLS - 1;
      plot.line(cols.map((E, i) => [i / 40, E[k]]), { color: mid ? c.accent : c.ink3, width: mid ? 2.6 : 1 });
    }
    plot.vline(vv, { color: c.ink, dash: [] });
    // winding of h(k) = (v + w cos k, w sin k)
    const ctx = g.clear();
    const R = Math.min(g.w / 6.6, g.h / 3.2), ox = g.w * 0.34, oy = g.h * 0.53;
    ctx.strokeStyle = c.line2; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(8, oy); ctx.lineTo(g.w - 8, oy); ctx.moveTo(ox, 24); ctx.lineTo(ox, g.h - 14); ctx.stroke();
    g.text('hx = v + w cos k', g.w - 8, oy - 8, { color: c.ink2, align: 'right', size: 12 });
    g.text('hy = w sin k', ox + 6, 22, { color: c.ink2, size: 12 });
    const inside = vv < 1, col = vv === 1 ? c.c3 : inside ? c.accent : c.ink2;
    ctx.beginPath(); ctx.arc(ox + vv * R, oy, R, 0, 7); ctx.globalAlpha = 0.12; ctx.fillStyle = col; ctx.fill(); ctx.globalAlpha = 1;
    ctx.strokeStyle = col; ctx.lineWidth = 2.4; ctx.stroke();
    g.arrow(ox + vv * R + R * Math.cos(0.85), oy - R * Math.sin(0.85), ox + vv * R + R * Math.cos(0.97), oy - R * Math.sin(0.97), col, 2, 11);
    g.dot(ox, oy, 5.5, c.ink);
    g.text(vv === 1 ? 'Circle touches the origin: gap closed' : inside ? 'Circle winds once around the origin' : 'Origin is outside: no winding', g.w / 2, g.h - 6, { align: 'center', weight: 600 });
    // mid-gap states in real space
    const [d, e] = chain(vv), sol = tridiag(d, e, true), p1 = sol.vec(CELLS - 1), p2 = sol.vec(CELLS);
    const rho = p1.map((x, i) => x * x + p2[i] * p2[i]);
    const cx = b.clear(), X = (i) => 20 + (i + 0.5) * ((b.w - 40) / N), y0 = b.h - 46, H = b.h - 82, top = Math.max(0.2, ...rho);
    b.text('Weight per site of the two levels nearest E = 0', 20, 16, { color: c.ink2 });
    const bw = Math.max(2.5, ((b.w - 40) / N) * 0.62);
    rho.forEach((q, i) => { cx.fillStyle = i % 2 ? c.c2 : c.c1; const h = (H * q) / top; cx.fillRect(X(i) - bw / 2, y0 - h, bw, h); });
    e.forEach((t, i) => { cx.strokeStyle = c.ink2; cx.lineWidth = 0.4 + 3.4 * Math.abs(t); cx.lineCap = 'butt'; if (Math.abs(t) > 0.01) { cx.beginPath(); cx.moveTo(X(i), y0 + 14); cx.lineTo(X(i + 1), y0 + 14); cx.stroke(); } });
    for (let i = 0; i < N; i++) b.dot(X(i), y0 + 14, Math.min(4, bw * 0.5), i % 2 ? c.c2 : c.c1, false);
    b.text('Bond thickness shows hopping strength', b.w / 2, b.h - 8, { color: c.ink2, align: 'center', size: 12 });
    wind(vv === 1 ? 'undefined' : inside ? '1' : '0');
    gap(`${(2 * Math.abs(1 - vv)).toFixed(2)} w`);
    const E1 = sol.E[CELLS - 1], E2 = sol.E[CELLS], show = (x) => (Math.abs(x) < 1e-12 ? '0' : lab.fmt(x, 2));
    near(`${show(E1)}, ${show(E2)}`);
    len(inside ? (vv < 0.01 ? 'one site' : `${(1 / Math.log(1 / vv)).toFixed(1)} cells`) : 'no edge state');
  });
}
