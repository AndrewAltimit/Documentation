// Chirikov standard map: I' = I + K sin(theta), theta' = theta + I' (mod 2 pi).
// Each orbit is classed regular or chaotic by its finite-time Lyapunov exponent (tangent map).
const TAU = 2 * Math.PI, KC = 0.971635;
const mod = (x) => x - TAU * Math.floor(x / TAU);

/** Iterate n kicks; returns wrapped points, unwrapped action history and growth rate. */
function orbit(th, I, K, n) {
  const pts = new Float32Array(2 * n), act = new Float32Array(n);
  let a = 1, b = 0.3, log = 0, J = I;
  for (let i = 0; i < n; i++) {
    const c = K * Math.cos(th);
    b += c * a; a += b; // tangent map uses the angle before the kick
    J += K * Math.sin(th); th = mod(th + J);
    const s = Math.hypot(a, b); log += Math.log(s); a /= s; b /= s;
    pts[2 * i] = th; pts[2 * i + 1] = mod(J + Math.PI) - Math.PI; act[i] = J;
  }
  return { pts, act, lyap: log / n };
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 1, maxHeight: 440, label: 'Phase portrait of the standard map; regular orbits and the chaotic sea in different colours' });
  const g = lab.canvas({ parent: right, aspect: 1, maxHeight: 440, label: 'Unwrapped action of the selected orbit against number of kicks' });
  const layer = document.createElement('canvas');
  let key = '', share = 0, sel = [0.05, 0.05], plot = null;
  const K = lab.slider({ label: 'Kick strength K', min: 0, max: 3, step: 0.01, value: 0.97, format: (v) => v.toFixed(2) });
  lab.legend([['c1', 'Regular'], ['c2', 'Chaotic'], ['c3', 'Selected orbit']]);
  const frac = lab.readout('Chaotic share of these orbits');
  const range = lab.readout('Selected orbit: range of action');
  const rate = lab.readout('Its Lyapunov exponent');

  function render(b, c) {
    const k = [b.w, b.h, K.value, c.c1, c.c2].join();
    if (k === key) return;
    key = k;
    layer.width = b.w * s.dpr; layer.height = b.h * s.dpr;
    const ctx = layer.getContext('2d'), rnd = lab.rng(3), n = 500, M = 150;
    ctx.scale(s.dpr, s.dpr);
    let chaotic = 0;
    for (let i = 0; i < M; i++) {
      const o = orbit(rnd() * TAU, (rnd() - 0.5) * TAU, K.value, n), wild = o.lyap > 0.022;
      chaotic += wild;
      ctx.fillStyle = wild ? c.c2 : c.c1;
      ctx.globalAlpha = wild ? 0.65 : 0.85;
      for (let j = 0; j < n; j++) ctx.fillRect((o.pts[2 * j] / TAU) * b.w - 0.5, (0.5 - o.pts[2 * j + 1] / TAU) * b.h - 0.5, 1.1, 1.1);
    }
    share = chaotic / M;
  }
  const pick = (x, y) => { if (!plot) return false; sel = [lab.clamp(plot.invX(x), 0, TAU), lab.clamp(plot.invY(y), -Math.PI, Math.PI)]; return true; };
  s.pointer({ onDown: pick, onMove: pick });

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear();
    const deg = (v) => (Math.abs(v) < 0.01 ? '0' : `${v < 0 ? '-' : ''}${Math.abs(v) > 6 ? 2 : ''}π`);
    plot = s.plot({ x: [0, TAU], y: [-Math.PI, Math.PI], xlabel: 'angle θ', ylabel: 'action I (mod 2π)', xticks: [0, Math.PI, TAU], yticks: [-Math.PI, 0, Math.PI], xfmt: deg, yfmt: deg });
    const b = plot.box;
    render(b, c);
    ctx.drawImage(layer, b.x, b.y, b.w, b.h);
    const long = orbit(sel[0], sel[1], K.value, 20000);
    ctx.fillStyle = c.c3;
    for (let j = 0; j < 4000; j++) ctx.fillRect(plot.X(long.pts[2 * j]) - 0.8, plot.Y(long.pts[2 * j + 1]) - 0.8, 1.6, 1.6);
    s.dot(plot.X(sel[0]), plot.Y(sel[1]), 5, c.c3);

    let lo = Infinity, hi = -Infinity;
    const hist = [];
    long.act.forEach((v, i) => { lo = Math.min(lo, v); hi = Math.max(hi, v); if (i % 10 === 0) hist.push([i / 1000, v / TAU]); });
    const top = Math.max(1, Math.ceil(Math.max(Math.abs(lo), Math.abs(hi)) / TAU));
    g.clear();
    const p = g.plot({ x: [0, 20], y: [-top, top], xlabel: 'kicks (thousands)', ylabel: 'action I / 2π, not wrapped' });
    p.line(hist, { color: c.c3, width: 1.4 });
    if (top === 1) g.text(K.value < KC ? 'K below 0.9716: invariant curves confine I' : 'K above 0.9716: no barrier, but leaks can be slow', p.box.x + 6, p.box.y + 16, { color: c.ink2, size: 12 });
    frac(`${Math.round(share * 100)}%`);
    range(`${((hi - lo) / TAU).toFixed(2)} × 2π`);
    rate(long.lyap.toFixed(3));
  });
}
