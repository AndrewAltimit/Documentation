// Fraunhofer pattern of N equal slits on a screen 1 m away, exact in sin(theta):
// I/Imax = sinc^2(pi a sin/lambda) * [sin(N pi d sin/lambda) / (N sin(pi d sin/lambda))]^2.
// Colours: CIE 1931 matching functions (Wyman, Sloan & Shirley 2013 fit) -> linear sRGB -> gamma.
const L = 1000; // slit-to-screen distance, mm
const g = (x, m, s1, s2) => Math.exp(-0.5 * ((x - m) / (x < m ? s1 : s2)) ** 2);
function rgb(nm) {
  const X = 1.056 * g(nm, 599.8, 37.9, 31) + 0.362 * g(nm, 442, 16, 26.7) - 0.065 * g(nm, 501.1, 20.4, 26.2);
  const Y = 0.821 * g(nm, 568.8, 46.9, 40.5) + 0.286 * g(nm, 530.9, 16.3, 31.1);
  const Z = 1.217 * g(nm, 437, 11.8, 36) + 0.681 * g(nm, 459, 26, 13.8);
  return [3.2406 * X - 1.5372 * Y - 0.4986 * Z, -0.9689 * X + 1.8758 * Y + 0.0415 * Z, 0.0557 * X - 0.204 * Y + 1.057 * Z];
}
const pure = (nm) => { const c = rgb(nm).map((v) => Math.max(v, 0)), m = Math.max(...c); return c.map((v) => v / m); };
const encode = (v) => { const x = Math.min(1, Math.max(0, v)); return 255 * (x <= 0.0031308 ? 12.92 * x : 1.055 * x ** (1 / 2.4) - 0.055); };
const BAND = Array.from({ length: 61 }, (_, i) => 400 + 5 * i);
const BANDRGB = BAND.map(rgb);
const WHITE = BANDRGB.reduce((a, c) => a.map((v, i) => v + c[i]), [0, 0, 0]);

const sinc2 = (u) => (Math.abs(u) < 1e-7 ? 1 : (Math.sin(u) / u) ** 2);
const comb = (N, u) => { const d = Math.sin(u); return Math.abs(d) < 1e-7 ? 1 : (Math.sin(N * u) / (N * d)) ** 2; };
const sine = (x) => x / Math.hypot(x, L);
const envelope = (x, a, nm) => sinc2((Math.PI * a * 1000 * sine(x)) / nm);

export default function (lab) {
  const s = lab.canvas({ aspect: 0.56, minHeight: 390, maxHeight: 500, label: 'Slits drawn to scale, the pattern on the screen in true colour, and a graph of intensity against position' });
  const light = lab.select({ label: 'Light', options: [['one', 'One wavelength'], ['white', 'White, 400–700 nm']] });
  const N = lab.slider({ label: 'Number of slits', min: 1, max: 12, step: 1, value: 2, format: String });
  const a = lab.slider({ label: 'Slit width a', min: 4, max: 80, step: 1, value: 12, format: (v) => `${v} µm`, onInput: (v) => { if (d.value < v + 4) d.value = v + 4; } });
  const d = lab.slider({ label: 'Slit spacing d', min: 10, max: 150, step: 1, value: 50, format: (v) => `${v} µm`, onInput: (v) => { if (a.value > v - 4) a.value = v - 4; } });
  const w = lab.slider({ label: 'Wavelength', min: 400, max: 700, step: 1, value: 633, format: (v) => `${v} nm` });
  const oF = lab.readout('Bright-fringe spacing λL/d'), oE = lab.readout('First envelope zero λL/a'), oW = lab.readout('Fringe half-width λL/Nd');
  const strip = document.createElement('canvas');
  strip.height = 1;

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), n = N.value, A = a.value, D = d.value, nm = w.value, white = light.value === 'white';
    const half = 100;
    const inten = (x, l) => envelope(x, A, l) * comb(n, (Math.PI * D * 1000 * sine(x)) / l);
    const top = 128;
    const p = s.plot({ x: [-half, half], y: [0, 1.05], xlabel: 'position on a screen 1 m away (mm)', ylabel: 'intensity', yticks: [0, 0.5, 1], box: { x: 0, y: top, w: s.w, h: s.h - top } });
    const { x: L0, w: W } = p.box;
    // Mask, drawn to scale: 0.4 mm across, or the whole array if wider
    const span = Math.max(400, (n - 1) * D + A + 60), k = W / span, mid = L0 + W / 2;
    s.text(`the slits, to scale (${span >= 1000 ? (span / 1000).toFixed(1) + ' mm' : Math.round(span) + ' µm'} across)`, L0, 14, { color: c.ink2 });
    ctx.fillStyle = c.ink2; ctx.fillRect(L0, 21, W, 24);
    ctx.fillStyle = white ? '#fffdf2' : `rgb(${pure(nm).map(encode).map(Math.round)})`;
    for (let i = 0; i < n; i++) ctx.fillRect(mid + ((i - (n - 1) / 2) * D - A / 2) * k, 21, Math.max(A * k, 1), 24);
    // Screen
    s.text('the pattern on the screen', L0, 65, { color: c.ink2 });
    const px = Math.max(200, Math.round(W * s.dpr)), sub = 3, base = pure(nm);
    strip.width = px;
    const sx = strip.getContext('2d'), img = sx.createImageData(px, 1);
    const lam = white ? BAND : [nm], cols = white ? BANDRGB : [base];
    for (let i = 0; i < px; i++) {
      const sum = [0, 0, 0];
      for (let q = 0; q < sub; q++) { // average within the pixel so fine fringes do not alias
        const x = -half + (2 * half * (i + (q + 0.5) / sub)) / px;
        lam.forEach((l, j) => { const v = inten(x, l); for (let m = 0; m < 3; m++) sum[m] += v * cols[j][m]; });
      }
      for (let m = 0; m < 3; m++) img.data[4 * i + m] = encode(sum[m] / sub / (white ? WHITE[m] : 1));
      img.data[4 * i + 3] = 255;
    }
    sx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(strip, L0, 72, W, 44);
    // Graph
    const M = Math.max(1200, Math.round(W * 3)), pts = [];
    for (let i = 0; i <= M; i++) { const x = -half + (2 * half * i) / M; pts.push([x, white ? BAND.reduce((t, l) => t + inten(x, l), 0) / BAND.length : inten(x, nm)]); }
    p.area(pts, { color: c.c1, alpha: 0.15 });
    p.line(pts, { color: c.c1, width: 1.7 });
    if (n > 1 && !white) p.line((x) => envelope(x, A, nm), { color: c.c2, dash: [6, 5], width: 1.7 });
    const mm = (v) => `${v.toFixed(1)} mm`, tag = white ? ' at 550 nm' : '', l0 = white ? 550 : nm;
    oF(n > 1 ? mm((l0 * L) / D / 1000) + tag : 'one slit: none');
    oE(mm(l0 * L / A / 1000) + tag);
    oW(n > 1 ? mm(l0 * L / (n * D) / 1000) + tag : 'one slit: none');
  });
  lab.legend([['c1', 'Intensity'], ['c2', 'Single-slit envelope']]);
}
