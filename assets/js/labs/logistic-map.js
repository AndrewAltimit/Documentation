// Logistic map x -> r x (1 - x): cobweb diagram beside a zoomable bifurcation diagram.
// The bifurcation image is computed for the visible window only, so zooming reveals real detail.
const f = (r, x) => r * x * (1 - x);
const FULL = { r: [2.8, 4], x: [0, 1] };
const VIEWS = {
  full: ['Whole cascade', FULL, 3.2],
  zoom1: ['Upper branch, enlarged', { r: [3.4, 3.6], x: [0.8, 0.9] }, 3.5],
  zoom2: ['Upper branch, enlarged again', { r: [3.54, 3.5746], x: [0.878, 0.896] }, 3.56],
  three: ['Period-3 window', { r: [3.82, 3.865], x: [0.44, 0.56] }, 3.845],
};

/** Lyapunov exponent: orbit average of ln|f'(x)| = ln|r (1 - 2x)|. */
function lyapunov(r, skip, n) {
  let x = 0.4, sum = 0;
  for (let i = 0; i < skip; i++) x = f(r, x);
  for (let i = 0; i < n; i++) { sum += Math.log(Math.max(Math.abs(r * (1 - 2 * x)), 1e-12)); x = f(r, x); }
  return sum / n;
}
/** Smallest period up to 64 after a long transient, or 0. */
function period(r) {
  let x = 0.4;
  for (let i = 0; i < 40000; i++) x = f(r, x);
  const x0 = x;
  for (let k = 1; k <= 64; k++) { x = f(r, x); if (Math.abs(x - x0) < 1e-7) return k; }
  return 0;
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const web = lab.canvas({ parent: left, aspect: 1, maxHeight: 430, label: 'Cobweb diagram: parabola, diagonal and the staircase of successive iterates' });
  const bif = lab.canvas({ parent: right, aspect: 1, maxHeight: 430, label: 'Bifurcation diagram of the logistic map above a plot of its Lyapunov exponent' });
  let view = { r: [...FULL.r], x: [...FULL.x] };
  let focus = 0.8;
  const img = document.createElement('canvas');
  let key = '', lam = [];

  const r = lab.slider({ label: 'Parameter r', min: 2.8, max: 4, value: 3.2, format: (v) => v.toFixed(view.r[1] - view.r[0] < 0.1 ? 5 : 3) });
  const x0 = lab.slider({ label: 'Starting value', min: 0.02, max: 0.98, step: 0.01, value: 0.15, format: (v) => v.toFixed(2) });
  const settled = lab.toggle({ label: 'Hide the transient', value: false });
  const jump = lab.select({ label: 'Window', options: Object.entries(VIEWS).map(([k, v]) => [k, v[0]]), value: 'full', onChange: (k) => show(VIEWS[k][1], VIEWS[k][2]) });
  lab.button('Zoom in 3×', () => {
    const wr = (view.r[1] - view.r[0]) / 3, wx = (view.x[1] - view.x[0]) / 3;
    if (wr < 1e-6) return;
    const a = lab.clamp(r.value - wr / 2, 2.8, 4 - wr), b = lab.clamp(focus - wx / 2, 0, 1 - wx);
    show({ r: [a, a + wr], x: [b, b + wx] }, r.value);
  });
  lab.button('Reset view', () => { jump.value = 'full'; show(FULL, r.value); });
  const kind = lab.readout('Long-run behaviour');
  const lyap = lab.readout('Lyapunov exponent');

  function show(v, at) {
    view = { r: [...v.r], x: [...v.x] };
    Object.assign(r.input, { min: v.r[0], max: v.r[1] });
    r.value = at;
  }

  /** One column per device pixel; more iterates when the window covers little of [0, 1]. */
  function render(w, h, color) {
    const k = [w, h, color, ...view.r, ...view.x].join();
    if (k === key) return;
    key = k;
    img.width = w; img.height = h;
    const ctx = img.getContext('2d'), data = ctx.createImageData(w, h);
    const [cr, cg, cb] = [1, 3, 5].map((i) => parseInt(color.slice(i, i + 2), 16));
    const span = view.x[1] - view.x[0];
    const keep = Math.round(Math.min(500 / Math.sqrt(span), 4000));
    lam = [];
    for (let i = 0; i < w; i++) {
      const rr = view.r[0] + ((i + 0.5) / w) * (view.r[1] - view.r[0]);
      let x = 0.4;
      for (let j = 0; j < 900; j++) x = f(rr, x);
      for (let j = 0; j < keep; j++) {
        x = f(rr, x);
        const y = Math.floor(((view.x[1] - x) / span) * h);
        if (y < 0 || y >= h) continue;
        const p = (y * w + i) * 4;
        data.data[p] = cr; data.data[p + 1] = cg; data.data[p + 2] = cb;
        data.data[p + 3] = Math.min(255, data.data[p + 3] + 70);
      }
      if (i % 2 === 0) lam.push([rr, lyapunov(rr, 600, 500)]);
    }
    ctx.putImageData(data, 0, 0);
  }

  let plot = null;
  const pick = (px, py) => {
    if (!plot || px < plot.box.x || px > plot.box.x + plot.box.w) return false;
    r.value = plot.invX(px);
    if (py < plot.box.y + plot.box.h) focus = lab.clamp(plot.invY(py), ...view.x);
    return true;
  };
  bif.pointer({ onDown: pick, onMove: pick });

  lab.draw(() => {
    const c = lab.colors, R = r.value;
    const digits = Math.max(1, Math.ceil(-Math.log10((view.r[1] - view.r[0]) / 4)) + 1);
    let ctx = bif.clear();
    const H1 = bif.h * 0.7;
    const xt = lab.ticks(...view.r, bif.w < 380 ? 2 : 4);
    const xdigits = Math.max(1, Math.ceil(-Math.log10((view.x[1] - view.x[0]) / 5) - 0.01));
    plot = bif.plot({ x: view.r, y: view.x, ylabel: 'long-run x', xticks: xt, xfmt: () => '', yfmt: (v) => v.toFixed(xdigits), box: { x: 0, y: 0, w: bif.w, h: H1 } });
    const b = plot.box;
    render(Math.round(b.w * bif.dpr), Math.round(b.h * bif.dpr), c.c1);
    ctx.drawImage(img, b.x, b.y, b.w, b.h);
    plot.vline(R, { color: c.c2, dash: [] });
    const lp = bif.plot({ x: view.r, y: [-1.5, 0.8], xlabel: 'parameter r', ylabel: 'Lyapunov exponent', xticks: xt, xfmt: (v) => v.toFixed(digits), yticks: [-1, 0], box: { x: 0, y: H1 - 6, w: bif.w, h: bif.h - H1 + 6 } });
    lp.hline(0);
    lp.line(lam, { color: c.c3, width: 1.4 });
    lp.vline(R, { color: c.c2, dash: [] });

    ctx = web.clear();
    const p = web.plot({ x: [0, 1], y: [0, 1], xlabel: 'x, this step', ylabel: 'x, next step' });
    p.line([[0, 0], [1, 1]], { color: c.ink3, width: 1.5 });
    p.line((t) => f(R, t), { color: c.c1, width: 2.5 });
    let x = x0.value;
    const skip = settled.value ? 3000 : 0, pts = settled.value ? [] : [[x, 0]];
    for (let i = 0; i < skip; i++) x = f(R, x);
    for (let i = 0; i < 90; i++) { const y = f(R, x); pts.push([x, settled.value && !i ? x : i ? x : 0], [x, y], [y, y]); x = y; }
    p.line(pts, { color: c.c2, width: 1.3 });
    const fixed = 1 - 1 / R;
    p.points([[fixed, fixed]], { color: c.ink2, r: 4 });

    const L = lyapunov(R, 20000, 20000), k = period(R);
    kind(k ? (k === 1 ? 'settles to one value' : `repeats every ${k} steps`) : L > 0.002 ? 'chaotic' : 'long period or borderline');
    lyap(L < -5 ? 'below -5' : L.toFixed(3));
  });
}
