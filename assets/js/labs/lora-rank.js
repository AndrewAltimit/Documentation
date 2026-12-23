// Best rank-r approximation of a 64 x 96 matrix. The SVD is computed here with
// one-sided Jacobi rotations; truncating it is optimal in Frobenius norm
// (Eckart-Young), so the error shown is a floor for any rank-r factorisation BA.
const M = 64, N = 96;

/** SVD of `mat` (M rows of N). Returns singular triples, largest first. */
function svd(mat) {
  // Orthogonalise the M rows; each ends up as sigma * v, and U collects the rotations.
  const R = mat.map((r) => Float64Array.from(r));
  const U = Array.from({ length: M }, (_, i) => { const e = new Float64Array(M); e[i] = 1; return e; });
  for (let sweep = 0; sweep < 30; sweep++) {
    let worst = 0;
    for (let p = 0; p < M - 1; p++) for (let q = p + 1; q < M; q++) {
      let a = 0, b = 0, g = 0;
      for (let k = 0; k < N; k++) { a += R[p][k] ** 2; b += R[q][k] ** 2; g += R[p][k] * R[q][k]; }
      if (Math.abs(g) < 1e-12 * Math.sqrt(a * b) + 1e-18) continue;
      worst = Math.max(worst, Math.abs(g) / Math.sqrt(a * b));
      const z = (b - a) / (2 * g);
      const t = (z < 0 ? -1 : 1) / (Math.abs(z) + Math.sqrt(1 + z * z));
      const c = 1 / Math.sqrt(1 + t * t), s = c * t;
      for (const X of [R, U]) for (let k = 0; k < X[p].length; k++) {
        const x = X[p][k], y = X[q][k];
        X[p][k] = c * x - s * y; X[q][k] = s * x + c * y;
      }
    }
    if (worst < 1e-9) break;
  }
  // R = Q * mat with Q's rows in U, so mat = sum_i U[i]^T R[i].
  return R.map((r, i) => ({ s: Math.hypot(...r), v: r, u: U[i] })).sort((a, b) => b.s - a.s);
}

/** A small landscape: smooth sky, sun, two ridges, a house and fence posts. */
function picture() {
  const img = [];
  for (let y = 0; y < M; y++) {
    const row = [];
    for (let x = 0; x < N; x++) {
      let v = 0.85 - 0.35 * (y / M);
      if (Math.hypot(x - 72, y - 14) < 7.5) v = 1;
      if (y > 30 - 9 * Math.sin(x / 15) - 3 * Math.sin(x / 5.3)) v = 0.45;
      if (y > 45 + 4 * Math.sin(x / 21 + 1)) v = 0.25;
      if (x >= 18 && x < 38 && y >= 36 && y < 54) v = 0.7;
      if (y >= 26 && y < 36 && Math.abs(x - 28) <= (y - 25) * 1.25) v = 0.1;
      if ((x >= 22 && x < 26 && y >= 40 && y < 45) || (x >= 30 && x < 35 && y >= 43 && y < 54)) v = 0.05;
      if (x > 46 && x % 6 < 2 && y > 48 && y < 58) v = 0.9;
      row.push(v);
    }
    img.push(row);
  }
  return img;
}
function gaussian(rand) { return () => Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand()); }
function noise(g) { return Array.from({ length: M }, () => Array.from({ length: N }, g)); }
/** Four strong shared directions plus weak full-rank noise. */
function update(g) {
  const out = noise(() => 0.25 * g());
  [1, 0.75, 0.55, 0.4].forEach((a) => {
    const u = Array.from({ length: M }, g), v = Array.from({ length: N }, g);
    for (let i = 0; i < M; i++) for (let j = 0; j < N; j++) out[i][j] += a * u[i] * v[j];
  });
  return out;
}

export default function (lab) {
  const [a, b] = lab.row(2);
  const pics = lab.canvas({ parent: a, aspect: 0.82, minHeight: 240, maxHeight: 390, label: 'Target matrix, its rank-r approximation, and the difference, as greyscale images' });
  const plot = lab.canvas({ parent: b, aspect: 0.82, minHeight: 280, maxHeight: 390, label: 'Relative error of the best rank-r approximation against rank' });
  const kinds = {
    picture: { label: 'A picture', make: picture },
    update: { label: 'Rank-4 signal plus noise', make: () => update(gaussian(lab.rng(4))) },
    random: { label: 'Pure random noise', make: () => noise(gaussian(lab.rng(9))) },
  };
  const cache = {};
  const data = () => (cache[kind.value] ||= build(kinds[kind.value].make()));
  const kind = lab.select({ label: 'Matrix to approximate', options: Object.entries(kinds).map(([k, v]) => [k, v.label]), value: 'picture' });
  const rank = lab.slider({ label: 'Rank r', min: 1, max: M, step: 1, value: 6, format: (v) => String(v) });
  lab.legend([['c1', 'This matrix'], ['c2', 'Same size, random noise']]);
  const err = lab.readout('Relative error');
  const par = lab.readout('Numbers stored');
  const pct = lab.readout('Share of full matrix');

  function build(mat) {
    const parts = svd(mat);
    const total = parts.reduce((t, p) => t + p.s ** 2, 0);
    let left = total;
    const curve = [[0, 1]];
    parts.forEach((p, i) => { left -= p.s ** 2; curve.push([i + 1, Math.sqrt(Math.max(left, 0) / total)]); });
    const flat = mat.flat();
    return { mat, parts, curve, lo: Math.min(...flat), hi: Math.max(...flat) };
  }
  function approx({ parts }, r) {
    const out = Array.from({ length: M }, () => new Float64Array(N));
    for (let k = 0; k < r; k++) for (let i = 0; i < M; i++) { const ui = parts[k].u[i]; for (let j = 0; j < N; j++) out[i][j] += ui * parts[k].v[j]; }
    return out;
  }
  const tile = document.createElement('canvas');
  tile.width = N; tile.height = M;
  function paint(ctx, f, x, y, w, h) {
    const t = tile.getContext('2d');
    const px = t.createImageData(N, M);
    for (let i = 0; i < M; i++) for (let j = 0; j < N; j++) {
      const v = 255 * lab.clamp(f(i, j), 0, 1), o = 4 * (i * N + j);
      px.data[o] = px.data[o + 1] = px.data[o + 2] = v; px.data[o + 3] = 255;
    }
    t.putImageData(px, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(tile, x, y, w, h);
  }

  lab.draw(() => {
    const c = lab.colors, d = data(), r = rank.value, ap = approx(d, r);
    const ctx = pics.clear();
    const gap = 26, top = 20;
    const h = Math.min((pics.h - top * 2 - gap + 10) / 2, (pics.w - 14) / 2 / 1.5), w = h * 1.5;
    const x0 = (pics.w - 2 * w - 14) / 2, x1 = x0 + w + 14, y1 = top + h + gap;
    const norm = (v) => (v - d.lo) / (d.hi - d.lo);
    const lab1 = (s, x, y) => pics.text(s, x, y - 6, { color: c.ink2, size: 13 });
    lab1('Target', x0, top); paint(ctx, (i, j) => norm(d.mat[i][j]), x0, top, w, h);
    lab1(`Rank ${r}`, x1, top); paint(ctx, (i, j) => norm(ap[i][j]), x1, top, w, h);
    lab1('Difference', x1, y1); paint(ctx, (i, j) => 0.5 + (ap[i][j] - d.mat[i][j]) / (d.hi - d.lo), x1, y1, w, h);
    // The two factors at a common scale: B is 64 x r, A is r x 96.
    const u = Math.min(h / M, (w - 6) / (r + N));
    lab1('Factors B and A', x0, y1);
    ctx.fillStyle = c.c1; ctx.fillRect(x0, y1, r * u, M * u);
    ctx.fillStyle = c.c3; ctx.fillRect(x0 + r * u + 6, y1, N * u, r * u);

    plot.clear();
    const p = plot.plot({ x: [0, M], y: [0, 1], xlabel: 'rank r', ylabel: 'relative error (Frobenius norm)', xticks: [0, 8, 16, 32, 48, 64], yfmt: (v) => `${Math.round(v * 100)}%` });
    const even = (M * N) / (M + N);
    p.vline(even, { label: 'no saving past here' });
    cache.random ||= build(kinds.random.make());
    p.line(cache.random.curve, { color: c.c2, dash: [6, 4] });
    p.line(d.curve, { color: c.c1, width: 2.5 });
    p.points([d.curve[r]], { color: c.accent, r: 6 });
    err(`${(100 * d.curve[r][1]).toFixed(1)}%`);
    par(`${(r * (M + N)).toLocaleString('en-US')} of ${(M * N).toLocaleString('en-US')}`);
    pct(`${((100 * r * (M + N)) / (M * N)).toFixed(0)}%`);
  });
}
