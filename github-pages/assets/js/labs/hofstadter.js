// Hofstadter butterfly: square lattice, hopping t, flux p/q per plaquette. Harper equation
//   psi(m+1) + psi(m-1) + 2 cos(2 pi m p/q + ky) psi(m) = E psi(m),  psi(m+q) = exp(i q kx) psi(m).
// det(E - H) depends on k only through cos(q kx) + cos(q ky), so band edges sit at (0, 0) and (pi/q, pi/q).
// Gap r has Hall conductance t e^2/h from the TKNN Diophantine equation r = q s + p t, |t| <= q/2.
const gcd = (a, b) => (b ? gcd(b, a % b) : a);

/** Eigenvalues of a small real symmetric matrix by cyclic Jacobi rotations. */
function eig(A) {
  const n = A.length;
  for (let sweep = 0; sweep < 30; sweep++) {
    let off = 0;
    for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) off += A[i][j] ** 2;
    if (off < 1e-18) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      const apq = A[p][q];
      if (Math.abs(apq) < 1e-14) continue;
      const th = (A[q][q] - A[p][p]) / (2 * apq), t = (th >= 0 ? 1 : -1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < n; k++) { const a = A[k][p], b = A[k][q]; A[k][p] = c * a - s * b; A[k][q] = s * a + c * b; }
      for (let k = 0; k < n; k++) { const a = A[p][k], b = A[q][k]; A[p][k] = c * a - s * b; A[q][k] = s * a + c * b; }
    }
  }
  return A.map((row, i) => row[i]).sort((a, b) => a - b);
}
function edges(p, q, shift) {
  const A = Array.from({ length: q }, () => new Array(q).fill(0)), corner = shift ? -1 : 1;
  for (let m = 0; m < q; m++) A[m][m] = 2 * Math.cos((2 * Math.PI * p * m) / q + (shift ? Math.PI / q : 0));
  for (let m = 0; m < q; m++) { const n = (m + 1) % q, h = m === q - 1 ? corner : 1; A[m][n] += h; A[n][m] += h; }
  return eig(A);
}
function chern(r, p, q) {
  for (let t = 0; t <= q / 2; t++) for (const x of [t, -t]) if ((((r - p * x) % q) + q) % q === 0) return x;
  return 0;
}
/** Bands [lo, hi] and open gaps {lo, hi, t} at flux p/q. */
function spectrum(p, q) {
  const a = edges(p, q, false), b = edges(p, q, true);
  const bands = a.map((x, i) => [Math.min(x, b[i]), Math.max(x, b[i])]), gaps = [];
  for (let r = 1; r < q; r++) if (bands[r][0] - bands[r - 1][1] > 1e-6) gaps.push({ lo: bands[r - 1][1], hi: bands[r][0], t: chern(r, p, q), r });
  return { p, q, f: p / q, bands, gaps };
}

export default function (lab) {
  const [l, r] = lab.row(2);
  const s = lab.canvas({ parent: l, aspect: 0.95, minHeight: 300, maxHeight: 460, drag: true, label: 'Hofstadter butterfly: allowed energies against magnetic flux per unit cell, with gaps coloured by Hall conductance' });
  const g = lab.canvas({ parent: r, aspect: 0.95, minHeight: 300, maxHeight: 460, label: 'Hall conductance against Fermi energy at the selected flux' });
  const Q = 24, all = [];
  for (let q = 2; q <= Q; q++) for (let p = 1; p < q; p++) if (gcd(p, q) === 1) all.push([p, q]);
  all.sort((a, b) => a[0] / a[1] - b[0] / b[1]);
  const half = all.filter(([p, q]) => 2 * p <= q).map(([p, q]) => spectrum(p, q));
  // flux 1 - phi has the same bands with opposite Hall conductance
  const data = [...half, ...half.filter((d) => d.q > 2).reverse().map((d) => ({ ...d, p: d.q - d.p, f: 1 - d.f, gaps: d.gaps.map((x) => ({ ...x, t: -x.t })) }))];
  const flux = lab.slider({ label: 'Flux per cell', min: 0, max: data.length - 1, step: 1, value: data.findIndex((d) => d.p === 1 && d.q === 5), format: (i) => `${data[i].p}/${data[i].q}` });
  const EF = lab.slider({ label: 'Fermi energy / t', min: -4, max: 4, step: 0.01, value: -2.1, format: (x) => x.toFixed(2) });
  const tint = lab.toggle({ label: 'Colour the gaps', value: true });
  lab.legend([['c1', 'Hall conductance > 0'], ['c2', 'Hall conductance < 0'], ['ink2', 'Bands']]);
  const oS = lab.readout('Hall conductance'), oN = lab.readout('Electrons per site'), oB = lab.readout('Magnetic subbands');
  let P = null;
  const pick = (x, y) => {
    if (!P) return;
    const f = P.invX(x); let j = 0;
    data.forEach((d, i) => { if (Math.abs(d.f - f) < Math.abs(data[j].f - f)) j = i; });
    flux.value = j; EF.value = lab.clamp(P.invY(y), -4, 4);
  };
  s.pointer({ onDown: pick, onMove: pick });

  lab.draw(() => {
    const c = lab.colors, d = data[flux.value], ef = EF.value;
    const shade = (t) => lab.mix(c.bg, t > 0 ? c.c1 : c.c2, t === 0 ? 0 : Math.max(0.16, 0.85 / Math.abs(t) ** 0.65));
    let ctx = s.clear();
    P = s.plot({ x: [0, 1], y: [-4, 4], xlabel: 'flux per unit cell (h/e)', ylabel: 'energy / t', grid: false, xticks: 4, yticks: 4 });
    // strip boundaries halfway between neighbouring fluxes; 1/2 has no open gap, so its neighbours meet there
    const edge = (i) => (i < 0 ? 0 : i >= data.length - 1 ? 1 : data[i].q === 2 || data[i + 1].q === 2 ? 0.5 : (data[i].f + data[i + 1].f) / 2);
    if (tint.value) data.forEach((u, i) => {
      const a = P.X(edge(i - 1)), b = P.X(edge(i));
      u.gaps.forEach((h) => { if (!h.t) return; ctx.fillStyle = shade(h.t); ctx.fillRect(a, P.Y(h.hi), b - a + 0.4, P.Y(h.lo) - P.Y(h.hi)); });
    });
    ctx.fillStyle = c.ink2;
    data.forEach((u) => u.bands.forEach(([lo, hi]) => ctx.fillRect(P.X(u.f) - 0.6, P.Y(hi), 1.2, Math.max(1, P.Y(lo) - P.Y(hi)))));
    P.vline(d.f, { color: c.ink, dash: [] });
    s.dot(P.X(d.f), P.Y(ef), 5.5, c.accent);

    ctx = g.clear();
    const m = Math.max(2, ...d.gaps.map((h) => Math.abs(h.t))), lim = Math.min(m, 8) + 0.6;
    const G = g.plot({ x: [-lim, lim], y: [-4, 4], xlabel: 'Hall conductance (e²/h)', ylabel: `flux ${d.p}/${d.q}`, yticks: 4, xticks: lab.ticks(-Math.floor(lim), Math.floor(lim), 6).filter(Number.isInteger) });
    ctx.fillStyle = c.ink3; ctx.globalAlpha = 0.28;
    d.bands.forEach(([lo, hi]) => ctx.fillRect(G.box.x, G.Y(hi), G.box.w, Math.max(1.5, G.Y(lo) - G.Y(hi))));
    ctx.globalAlpha = 1;
    [{ lo: -4, hi: d.bands[0][0], t: 0 }, ...d.gaps, { lo: d.bands[d.q - 1][1], hi: 4, t: 0 }].forEach((h) => {
      G.line([[h.t, h.lo], [h.t, h.hi]], { color: h.t > 0 ? c.c1 : h.t < 0 ? c.c2 : c.ink2, width: 5 });
      if (h.t && h.hi - h.lo > 0.22 && Math.abs(h.t) <= 8) g.text(String(h.t).replace('-', '−'), G.X(h.t) + (h.t > 0 ? -9 : 9), G.Y((h.lo + h.hi) / 2) + 4, { align: h.t > 0 ? 'right' : 'left', weight: 600 });
    });
    G.hline(ef, { color: c.accent, dash: [] });
    const hit = d.gaps.find((h) => ef > h.lo && ef < h.hi), empty = ef <= d.bands[0][0], full = ef >= d.bands[d.q - 1][1];
    oS(hit ? `${hit.t} e²/h` : empty || full ? '0 (empty or full)' : 'not quantized: in a band');
    oN(hit ? `${hit.r}/${d.q}` : empty ? '0' : full ? '1' : 'partly filled band');
    oB(d.q);
  });
}
