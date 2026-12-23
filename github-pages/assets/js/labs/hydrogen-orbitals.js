// Exact hydrogen eigenfunctions in atomic units (a0 = 1), drawn in the x-z plane.
// psi = R_nl(r) * Y_lm: associated Laguerre and Legendre functions from their recurrences.
// The hue is the sign of the wave function (cos(m phi) form for m > 0) and the strength is |psi|^0.8
// relative to the maximum: a plain |psi|^2 scale would hide everything but the centre.
const fact = (n) => { let f = 1; for (let i = 2; i <= n; i++) f *= i; return f; };
function laguerre(k, a, x) {
  let l0 = 1, l1 = 1 + a - x;
  if (k === 0) return 1;
  for (let i = 1; i < k; i++) [l0, l1] = [l1, ((2 * i + 1 + a - x) * l1 - (i + a) * l0) / (i + 1)];
  return l1;
}
/** Radial function, normalised so that the integral of R^2 r^2 dr is 1. */
export function radial(n, l, r) {
  const rho = (2 * r) / n;
  return Math.sqrt((8 / n ** 3) * fact(n - l - 1) / (2 * n * fact(n + l))) * Math.exp(-rho / 2) * rho ** l * laguerre(n - l - 1, 2 * l + 1, rho);
}
/** Theta part of Y_lm for m >= 0, including its normalisation. */
export function polar(l, m, u) {
  let p = 1, q = Math.sqrt(Math.max(0, 1 - u * u));
  for (let i = 1; i <= m; i++) p *= -(2 * i - 1) * q;
  let p1 = u * (2 * m + 1) * p, k = m + 1;
  if (l === m) p1 = p; else for (; k < l; k++) [p, p1] = [p1, ((2 * k + 1) * u * p1 - (k + m) * p) / (k - m + 1)];
  return Math.sqrt(((2 * l + 1) / (4 * Math.PI)) * fact(l - m) / fact(l + m)) * p1;
}
const LETTER = 'spdfg', M = 260;

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 1, minHeight: 280, maxHeight: 420, label: 'Slice through a hydrogen orbital in a plane containing the z axis' });
  const g = lab.canvas({ parent: right, aspect: 1, minHeight: 280, maxHeight: 420, label: 'Radial probability density against distance from the nucleus' });
  const n = lab.slider({ label: 'n (energy and size)', min: 1, max: 5, step: 1, value: 4, onInput: limit });
  const l = lab.slider({ label: 'l (shape)', min: 0, max: 3, step: 1, value: 2, format: (v) => `${v} (${LETTER[v]})`, onInput: limit });
  const m = lab.slider({ label: '|m| (orientation)', min: 0, max: 2, step: 1, value: 0, onInput: limit });
  const same = lab.toggle({ label: 'Same length scale for all n', onChange: () => { key = ''; } });
  const name = lab.readout('Orbital'), energy = lab.readout('Energy'), nodes = lab.readout('Nodes'), mean = lab.readout('Mean radius');
  const buf = document.createElement('canvas');
  buf.width = buf.height = M;
  let key = '';
  function limit() {
    const ln = Math.min(l.value, n.value - 1);
    l.input.max = n.value - 1; l.value = ln; l.input.disabled = n.value === 1;
    const mn = Math.min(m.value, ln);
    m.input.max = Math.max(ln, 1); m.value = mn; m.input.disabled = ln === 0;
  }
  limit();
  const extent = (k) => (same.value ? 65 : k * (2 * k + 3));

  function render(N, l0, m0, R) {
    const v = new Float32Array(M * M), c = lab.colors;
    let top = 0;
    for (let j = 0; j < M; j++) for (let i = 0; i < M; i++) {
      const x = ((i + 0.5) / M - 0.5) * 2 * R, z = (0.5 - (j + 0.5) / M) * 2 * R, r = Math.hypot(x, z);
      const f = radial(N, l0, r) * polar(l0, m0, z / r) * (x < 0 && m0 % 2 ? -1 : 1);
      v[j * M + i] = f; top = Math.max(top, Math.abs(f));
    }
    const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
    const bg = hex(c.bg), pos = hex(c.c1), neg = hex(c.c2), ctx = buf.getContext('2d'), img = ctx.createImageData(M, M);
    v.forEach((f, i) => {
      const a = Math.min(1, 1.25 * (Math.abs(f) / top) ** 0.8), k = f >= 0 ? pos : neg;
      for (let j = 0; j < 3; j++) img.data[4 * i + j] = bg[j] + (k[j] - bg[j]) * a;
      img.data[4 * i + 3] = 255;
    });
    ctx.putImageData(img, 0, 0);
  }

  lab.draw(() => {
    const c = lab.colors, N = n.value, L = l.value, m0 = m.value, R = extent(N);
    const now = [N, L, m0, R, c.bg, c.c1].join();
    if (now !== key) { render(N, L, m0, R); key = now; }
    const ctx = s.clear(), w = Math.min(s.w, s.h), x0 = (s.w - w) / 2;
    ctx.drawImage(buf, x0, 0, w, w);
    ctx.strokeStyle = c.line2; ctx.lineWidth = 1; ctx.strokeRect(x0 + 0.5, 0.5, w - 1, w - 1);
    s.arrow(x0 + 20, w - 14, x0 + 20, w - 54, c.ink2, 1.5, 7); s.text('z', x0 + 28, w - 46, { color: c.ink2 });
    const bar = [1, 2, 5, 10, 20].filter((b) => b < R * 0.6).pop(), px = (bar / (2 * R)) * w;
    ctx.strokeStyle = c.ink2; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x0 + w - 14 - px, w - 14); ctx.lineTo(x0 + w - 14, w - 14); ctx.stroke();
    s.text(`${bar} Bohr radi${bar > 1 ? 'i' : 'us'}`, x0 + w - 14, w - 22, { align: 'right', color: c.ink2 });

    g.clear();
    const P = (r) => (r * radial(N, L, r)) ** 2;
    let top = 0; for (let r = 0; r < R; r += R / 600) top = Math.max(top, P(r));
    const p = g.plot({ x: [0, R], y: [0, top * 1.12], xlabel: 'distance from nucleus (Bohr radii)', ylabel: 'radial probability density (per Bohr radius)' });
    p.area(P, { color: c.accent }); p.line(P, { color: c.accent });
    const avg = (3 * N * N - L * (L + 1)) / 2;
    p.vline(avg, { label: 'mean' });
    name(`${N}${LETTER[L]}, |m| = ${m0}`);
    energy(`${(-13.6057 / (N * N)).toFixed(2)} eV`);
    nodes(`${N - L - 1} radial, ${L} angular`);
    mean(`${avg} Bohr radii`);
  });
  lab.legend([['c1', 'Wave function positive'], ['c2', 'Wave function negative']]);
}
