// A small multilayer perceptron trained in the browser. Two inputs, one or two hidden
// layers, one sigmoid output, binary cross-entropy, full-batch gradients from
// hand-written backpropagation, Adam (beta 0.9 / 0.999) for the update.
const ACT = {
  tanh: [Math.tanh, (z, a) => 1 - a * a],
  relu: [(z) => (z > 0 ? z : 0), (z) => (z > 0 ? 1 : 0)],
  sigmoid: [(z) => 1 / (1 + Math.exp(-z)), (z, a) => a * (1 - a)],
  linear: [(z) => z, () => 1],
};
const gauss = (r) => Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r());

export class Net {
  constructor(sizes, act, r) {
    this.sizes = sizes;
    [this.f, this.df] = ACT[act];
    const gain = act === 'relu' ? 2 : 1;
    this.layers = sizes.slice(1).map((n, l) => {
      const m = sizes[l], s = Math.sqrt((l === sizes.length - 2 ? 1 : gain) / m);
      // Hidden biases are spread out so the units do not all start as lines through the origin.
      return { m, n, W: Float64Array.from({ length: n * m }, () => gauss(r) * s), b: Float64Array.from({ length: n }, () => (l === sizes.length - 2 ? 0 : 0.5 * gauss(r))) };
    });
    this.opt = this.layers.map(({ m, n }) => [new Float64Array(n * m), new Float64Array(n * m), new Float64Array(n), new Float64Array(n)]);
    this.t = 0;
  }

  /** Activations per layer for one point; the last entry is the output logit. */
  forward(x) {
    const Z = [], A = [x];
    this.layers.forEach(({ m, n, W, b }, l) => {
      const a = A[l], z = new Float64Array(n), out = new Float64Array(n);
      for (let i = 0; i < n; i++) { let s = b[i]; for (let j = 0; j < m; j++) s += W[i * m + j] * a[j]; z[i] = s; out[i] = l === this.layers.length - 1 ? s : this.f(s); }
      Z.push(z); A.push(out);
    });
    return { Z, A };
  }

  /** Mean cross-entropy and its gradient over points [x1, x2, label]. */
  gradient(pts) {
    const G = this.layers.map(({ m, n }) => ({ W: new Float64Array(n * m), b: new Float64Array(n) }));
    let loss = 0;
    for (const [x1, x2, y] of pts) {
      const { Z, A } = this.forward([x1, x2]);
      const s = A[A.length - 1][0];
      loss += Math.max(s, 0) - s * y + Math.log1p(Math.exp(-Math.abs(s)));
      let d = [1 / (1 + Math.exp(-s)) - y];                       // dL/dlogit = p - y
      for (let l = this.layers.length - 1; l >= 0; l--) {
        const { m, n, W } = this.layers[l], a = A[l], g = G[l];
        for (let i = 0; i < n; i++) { g.b[i] += d[i]; for (let j = 0; j < m; j++) g.W[i * m + j] += d[i] * a[j]; }
        if (!l) break;
        const e = new Float64Array(m);                            // W^T delta, times f'(z)
        for (let j = 0; j < m; j++) { for (let i = 0; i < n; i++) e[j] += W[i * m + j] * d[i]; e[j] *= this.df(Z[l - 1][j], a[j]); }
        d = e;
      }
    }
    const k = 1 / pts.length;
    G.forEach((g) => { for (let i = 0; i < g.W.length; i++) g.W[i] *= k; for (let i = 0; i < g.b.length; i++) g.b[i] *= k; });
    return { loss: loss * k, G };
  }

  step(pts, lr) {
    const { loss, G } = this.gradient(pts);
    this.t++;
    const c1 = 1 - 0.9 ** this.t, c2 = 1 - 0.999 ** this.t;
    const upd = (p, g, m, v) => { for (let i = 0; i < p.length; i++) { m[i] = 0.9 * m[i] + 0.1 * g[i]; v[i] = 0.999 * v[i] + 0.001 * g[i] * g[i]; p[i] -= (lr * m[i] / c1) / (Math.sqrt(v[i] / c2) + 1e-8); } };
    this.layers.forEach((L, l) => { const o = this.opt[l]; upd(L.W, G[l].W, o[0], o[1]); upd(L.b, G[l].b, o[2], o[3]); });
    return loss;
  }

  evaluate(pts) {
    let loss = 0, ok = 0;
    for (const [x1, x2, y] of pts) { const s = this.forward([x1, x2]).A.at(-1)[0]; loss += Math.max(s, 0) - s * y + Math.log1p(Math.exp(-Math.abs(s))); ok += (s > 0) === (y === 1); }
    return { loss: loss / pts.length, acc: ok / pts.length };
  }
}

export function dataset(kind, n, r) {
  return Array.from({ length: n }, (_, i) => {
    const y = i % 2, e = () => gauss(r);
    if (kind === 'xor') { const a = r() < 0.5 ? 1 : -1, b = y ? -a : a; return [a * (0.35 + 1.3 * r()), b * (0.35 + 1.3 * r()), y]; }
    if (kind === 'circles') { const t = 2 * Math.PI * r(), q = (y ? 0.55 : 1.45) + 0.14 * e(); return [q * Math.cos(t), q * Math.sin(t), y]; }
    if (kind === 'moons') { const t = Math.PI * r(); return y ? [Math.cos(t) - 0.5 + 0.13 * e(), Math.sin(t) - 0.25 + 0.13 * e(), y] : [0.5 - Math.cos(t) + 0.13 * e(), 0.25 - Math.sin(t) + 0.13 * e(), y]; }
    const q = Math.sqrt(0.03 + 0.97 * r()), t = q * 3.1 * Math.PI + y * Math.PI;    // spiral
    return [1.7 * q * Math.cos(t) + 0.045 * e(), 1.7 * q * Math.sin(t) + 0.045 * e(), y];
  });
}
const R = 2; // plotted range is [-R, R] on both axes
const N = 56; // grid for the field pictures

export default function (lab) {
  const [left, right] = lab.row(2);
  const big = lab.canvas({ parent: left, aspect: 1, minHeight: 280, maxHeight: 430, label: 'Training points with the network output, or one hidden unit, as a coloured field' });
  const side = lab.canvas({ parent: right, aspect: 1, minHeight: 400, maxHeight: 430, label: 'Network diagram with the response of each hidden unit, and the loss curve' });
  let net, train, test, hist, sel, epoch;
  const reset = () => {
    const sizes = [2, units.value, ...(+depth.value === 2 ? [units.value] : []), 1];
    net = new Net(sizes, act.value, lab.rng(seed));
    train = dataset(data.value, 200, lab.rng(11));
    test = dataset(data.value, 400, lab.rng(12));
    hist = []; sel = null; epoch = 0; log();
  };
  const log = () => { const a = net.evaluate(train), b = net.evaluate(test); hist.push([epoch, a.loss, b.loss, a.acc, b.acc]); if (hist.length > 700) hist = hist.filter((_, i) => i % 2 === 0 || i === hist.length - 1); };
  let seed = 3;
  const data = lab.select({ label: 'Data', value: 'moons', options: [['moons', 'Two moons'], ['circles', 'Circle in a ring'], ['xor', 'XOR'], ['spiral', 'Two spirals']], onChange: () => reset() });
  const depth = lab.select({ label: 'Hidden layers', value: '1', options: ['1', '2'], onChange: () => reset() });
  const units = lab.slider({ label: 'Units per layer', min: 1, max: 8, step: 1, value: 4, onInput: () => reset() });
  const act = lab.select({ label: 'Activation', value: 'tanh', options: [['tanh', 'tanh'], ['relu', 'ReLU'], ['sigmoid', 'sigmoid'], ['linear', 'none (linear)']], onChange: () => reset() });
  const rate = lab.slider({ label: 'Learning rate', min: -3, max: 0, step: 0.25, value: -1.5, format: (v) => lab.fmt(10 ** v, 2) });
  lab.legend([['c1', 'Class 0'], ['c2', 'Class 1 (output near 1)']]);
  const oE = lab.readout('Epoch'), oP = lab.readout('Parameters'), oA = lab.readout('Accuracy, train'), oT = lab.readout('test');
  reset();

  const buf = document.createElement('canvas');
  buf.width = buf.height = N;
  const bctx = buf.getContext('2d');
  let lut, key;
  const colours = () => {
    const c = lab.colors, k = c.bg + c.c1 + c.c2;
    if (k === key) return;
    key = k;
    lut = Array.from({ length: 129 }, (_, i) => { const t = (i - 64) / 64, h = lab.mix(c.bg, t < 0 ? c.c1 : c.c2, Math.abs(t) * 0.62); return [1, 3, 5].map((j) => parseInt(h.slice(j, j + 2), 16)); });
  };
  /** field in [-1, 1], drawn at x, y with size s */
  const picture = (ctx, field, x, y, s) => {
    const img = bctx.createImageData(N, N);
    for (let i = 0; i < N * N; i++) { const [r, g, b] = lut[Math.round(64 + 64 * lab.clamp(field[i], -1, 1))]; img.data[4 * i] = r; img.data[4 * i + 1] = g; img.data[4 * i + 2] = b; img.data[4 * i + 3] = 255; }
    bctx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(buf, x, y, s, s);
  };
  const nodes = () => {
    const H = side.h - 158, cols = net.sizes.length, max = Math.max(...net.sizes);
    const t = Math.min(36, H / max - 5);
    return net.sizes.map((n, l) => Array.from({ length: n }, (_, i) => { const s = l === cols - 1 ? Math.min(46, H / 3) : l ? t : 24; return { x: 14 + ((side.w - 62) * l) / (cols - 1), y: 22 + (H - 22) * ((i + 0.5) / n), s, l, i }; }));
  };
  side.pointer({ onDown(px, py) {
    const hit = nodes().flat().find((u) => u.l && Math.abs(px - u.x - u.s / 2) < u.s / 2 + 3 && Math.abs(py - u.y) < u.s / 2 + 3);
    if (!hit) return false;
    sel = hit.l === net.sizes.length - 1 || (sel && sel.l === hit.l && sel.i === hit.i) ? null : hit;
    return true;
  } });

  lab.draw(() => {
    const c = lab.colors, L = net.sizes.length;
    colours();
    const fields = net.sizes.slice(1).map((n) => Array.from({ length: n }, () => new Float32Array(N * N)));
    for (let k = 0; k < N * N; k++) {
      const { A } = net.forward([-R + (2 * R * ((k % N) + 0.5)) / N, R - (2 * R * (Math.floor(k / N) + 0.5)) / N]);
      for (let l = 1; l < L; l++) for (let i = 0; i < A[l].length; i++) fields[l - 1][i][k] = A[l][i];
    }
    const out = fields[L - 2][0].map((s) => 2 / (1 + Math.exp(-s)) - 1);
    const unit = (l, i) => { const f = fields[l - 1][i]; if (act.value === 'tanh') return f; if (act.value === 'sigmoid') return f.map((a) => 2 * a - 1); const m = f.reduce((a, b) => Math.max(a, Math.abs(b)), 1e-6); return f.map((a) => a / m); };

    let ctx = big.clear();
    const S = Math.min(big.w, big.h), ox = (big.w - S) / 2;
    const px = ([x, y]) => [ox + ((x + R) / (2 * R)) * S, ((R - y) / (2 * R)) * S];
    ctx.save(); ctx.beginPath(); ctx.rect(ox, 0, S, S); ctx.clip();
    picture(ctx, sel ? unit(sel.l, sel.i) : out, ox, 0, S);
    // zero contour of the output logit, by marching squares
    const f = fields[L - 2][0], at = (i, j) => f[j * N + i], P = (i, j) => [ox + ((i + 0.5) / N) * S, ((j + 0.5) / N) * S];
    ctx.strokeStyle = c.ink; ctx.lineWidth = 2; ctx.beginPath();
    for (let j = 0; j < N - 1; j++) for (let i = 0; i < N - 1; i++) {
      const q = [[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]], v = q.map(([a, b]) => at(a, b)), hits = [];
      for (let e = 0; e < 4; e++) { const g = (e + 1) % 4; if ((v[e] > 0) !== (v[g] > 0)) { const t = v[e] / (v[e] - v[g]), a = P(...q[e]), b = P(...q[g]); hits.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]); } }
      for (let h = 0; h + 1 < hits.length; h += 2) { ctx.moveTo(...hits[h]); ctx.lineTo(...hits[h + 1]); }
    }
    ctx.stroke();
    for (const p of train) { const [x, y] = px(p); if (p[2]) { ctx.beginPath(); ctx.rect(x - 3.4, y - 3.4, 6.8, 6.8); ctx.fillStyle = c.c2; ctx.fill(); ctx.lineWidth = 1.5; ctx.strokeStyle = c.bg; ctx.stroke(); } else { big.dot(x, y, 4, c.c1, false); ctx.lineWidth = 1.5; ctx.strokeStyle = c.bg; ctx.stroke(); } }
    ctx.restore();
    ctx.lineWidth = 1; ctx.strokeStyle = c.line2; ctx.strokeRect(ox + 0.5, 0.5, S - 1, S - 1);
    const tag = sel ? `Hidden layer ${sel.l}, unit ${sel.i + 1}` : 'Network output';
    big.font(13, 600); const tw = ctx.measureText(tag).width;
    ctx.fillStyle = c.bg; ctx.globalAlpha = 0.88; ctx.fillRect(ox + 6, 6, tw + 14, 23); ctx.globalAlpha = 1;
    big.text(tag, ox + 13, 22, { weight: 600 });

    ctx = side.clear();
    const nd = nodes();
    net.layers.forEach(({ m, n, W }, l) => { for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) { const a = nd[l][j], b = nd[l + 1][i], w = W[i * m + j]; ctx.strokeStyle = w < 0 ? c.c1 : c.c2; ctx.globalAlpha = Math.min(0.15 + Math.abs(w) / 4, 0.9); ctx.lineWidth = Math.min(0.5 + Math.abs(w) * 0.9, 5); ctx.beginPath(); ctx.moveTo(a.x + a.s, a.y); ctx.lineTo(b.x, b.y); ctx.stroke(); } });
    ctx.globalAlpha = 1;
    nd.flat().forEach((u) => {
      if (!u.l) { ctx.fillStyle = c.surface; ctx.fillRect(u.x, u.y - 12, 24, 24); side.text(u.i ? 'x₂' : 'x₁', u.x + 12, u.y, { align: 'center', base: 'middle' }); } else picture(ctx, u.l === L - 1 ? out : unit(u.l, u.i), u.x, u.y - u.s / 2, u.s);
      const on = sel ? sel.l === u.l && sel.i === u.i : u.l === L - 1;
      ctx.lineWidth = on ? 2.5 : 1; ctx.strokeStyle = on ? c.accent : c.line2; ctx.strokeRect(u.x, u.y - u.s / 2, u.s, u.s);
    });
    side.text('Click a unit to enlarge it', side.w / 2, 13, { align: 'center', size: 12.5, color: c.ink2 });
    const box = { x: 0, y: side.h - 148, w: side.w, h: 148 };
    const T = Math.max(200, epoch), lo = Math.min(0.1, ...hist.map((h) => Math.min(h[1], h[2])));
    const p = side.plot({ box, x: [0, T], y: [Math.max(10 ** Math.floor(Math.log10(Math.max(lo, 1e-5))), 1e-5), Math.max(1, ...hist.map((h) => Math.min(h[2], 10)))], log: 'y', xticks: 4, xlabel: 'epoch', ylabel: 'loss: train (solid), test (dashed)' });
    p.line(hist.map((h) => [h[0], Math.max(h[1], 1e-5)]), { color: c.accent });
    p.line(hist.map((h) => [h[0], Math.max(h[2], 1e-5)]), { color: c.ink2, dash: [5, 4], width: 1.6 });

    const h = hist.at(-1);
    oE(epoch); oP(net.layers.reduce((s, q) => s + q.W.length + q.b.length, 0));
    oA(`${(100 * h[3]).toFixed(1)}%`); oT(`${(100 * h[4]).toFixed(1)}%`);
  });
  lab.loop(() => { for (let i = 0; i < 4; i++) { net.step(train, 10 ** rate.value); epoch++; } if (epoch % 8 === 0) log(); });
  lab.button('Restart', () => { reset(); lab.play(true); });
  lab.button('New random weights', () => { seed++; reset(); });
}
