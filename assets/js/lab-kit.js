// Small kit for the interactive figures ("labs"). Each module in ./labs/
// exports a default function that receives a `lab`; see CONTRIBUTING.md.

const COLOR_VARS = {
  bg: '--bg', surface: '--surface', ink: '--ink', ink2: '--ink-2', ink3: '--ink-3', line: '--line', line2: '--line-2', grid: '--grid', accent: '--accent',
  c1: '--c1', c2: '--c2', c3: '--c3', c4: '--c4', c5: '--c5', c6: '--c6', c7: '--c7', c8: '--c8',
};
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
let nextId = 0;

const make = (tag, cls, parent, text) => {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text != null) el.textContent = text;
  parent?.append(el);
  return el;
};

/** "Nice" tick positions covering [lo, hi]. */
export function ticks(lo, hi, n = 5) {
  const raw = (hi - lo) / Math.max(n, 1);
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw * 0.999) || raw;
  const out = [];
  for (let t = Math.ceil(lo / step - 1e-9) * step; t <= hi + step * 1e-6; t += step) out.push(Math.abs(t) < step * 1e-9 ? 0 : t);
  return out;
}
export const fmt = (x, d = 3) => (x === 0 ? '0' : Math.abs(x) >= 1e5 || Math.abs(x) < 1e-3 ? x.toExponential(1).replace('e+', 'e') : String(+x.toPrecision(d)));
export const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
/** 10 to an integer power with real superscripts, e.g. pow10(-4) -> 10⁻⁴. */
export const pow10 = (n) => `10${String(Math.round(n)).replace(/[-\d]/g, (d) => (d === '-' ? '⁻' : '⁰¹²³⁴⁵⁶⁷⁸⁹'[d]))}`;
/** Small seedable random generator, so a lab can be reset to the same run. */
export function rng(seed = 1) {
  let a = seed >>> 0;
  return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
/** Mix two hex colours; t = 0 gives a. */
export function mix(a, b, t) {
  const p = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  const A = p(a), B = p(b);
  return `#${A.map((x, i) => Math.round(x + (B[i] - x) * clamp(t, 0, 1)).toString(16).padStart(2, '0')).join('')}`;
}

class Surface {
  constructor(lab, view, opts) {
    this.lab = lab;
    this.opts = opts;
    this.el = make('canvas', opts.drag ? 'is-drag' : '', view);
    this.el.setAttribute('role', 'img');
    this.el.setAttribute('aria-label', opts.label || lab.title);
    this.ctx = this.el.getContext('2d');
    this.resize();
  }

  resize() {
    const box = this.el.parentElement;
    const pad = getComputedStyle(box);
    const w = Math.max(box.clientWidth - parseFloat(pad.paddingLeft) - parseFloat(pad.paddingRight), 200);
    const { height, aspect = 0.5, minHeight = 240, maxHeight = 520 } = this.opts;
    const h = height || clamp(w * aspect, minHeight, maxHeight);
    const dpr = Math.min(devicePixelRatio || 1, 2);
    if (w === this.w && h === this.h && dpr === this.dpr) return false;
    Object.assign(this, { w, h, dpr });
    this.el.width = Math.round(w * dpr);
    this.el.height = Math.round(h * dpr);
    this.el.style.height = `${h}px`;
    return true;
  }

  /** Reset the transform, clear, and set house defaults. Coordinates are CSS pixels. */
  clear() {
    const { ctx } = this;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.globalAlpha = 1;
    ctx.setLineDash([]);
    ctx.clearRect(0, 0, this.w, this.h);
    ctx.lineWidth = 2;
    ctx.lineJoin = ctx.lineCap = 'round';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
    ctx.strokeStyle = ctx.fillStyle = this.lab.colors.ink;
    this.font();
    return ctx;
  }

  font(size = 13, weight = 400, family = '"Source Sans 3 Variable", "Segoe UI", sans-serif') { this.ctx.font = `${weight} ${size}px ${family}`; }

  text(s, x, y, { color, align = 'left', base = 'alphabetic', size = 13, weight = 400 } = {}) {
    const { ctx } = this;
    this.font(size, weight);
    ctx.fillStyle = color || this.lab.colors.ink;
    ctx.textAlign = align;
    ctx.textBaseline = base;
    ctx.fillText(s, x, y);
  }

  dot(x, y, r = 5, color = this.lab.colors.accent, ring = true) {
    const { ctx } = this;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, 7);
    ctx.fillStyle = color;
    ctx.fill();
    if (ring) { ctx.lineWidth = 2; ctx.strokeStyle = this.lab.colors.bg; ctx.stroke(); }
  }

  arrow(x1, y1, x2, y2, color = this.lab.colors.ink2, width = 2, head = 8) {
    const { ctx } = this;
    const a = Math.atan2(y2 - y1, x2 - x1);
    if (Math.hypot(x2 - x1, y2 - y1) < 1) return;
    ctx.strokeStyle = ctx.fillStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2 - Math.cos(a) * head * 0.7, y2 - Math.sin(a) * head * 0.7); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - head * Math.cos(a - 0.42), y2 - head * Math.sin(a - 0.42));
    ctx.lineTo(x2 - head * Math.cos(a + 0.42), y2 - head * Math.sin(a + 0.42));
    ctx.closePath(); ctx.fill();
  }

  /**
   * Axes in a rectangle. Returns { X, Y, invX, invY, line, area, points, vline, hline, box }.
   * x and y are [min, max]; `box` is {x, y, w, h} in CSS px and defaults to the whole canvas.
   */
  plot({ x, y, xlabel, ylabel, xticks = 6, yticks = 5, xfmt = fmt, yfmt = fmt, log = '', box = { x: 0, y: 0, w: this.w, h: this.h }, grid = true } = {}) {
    const { ctx } = this;
    const c = this.lab.colors;
    const L = box.x + 48, R = box.x + box.w - 14, T = box.y + (ylabel ? 26 : 10), B = box.y + box.h - (xlabel ? 42 : 24);
    const scale = (d, a, b, isLog) => {
      const f = isLog ? Math.log10 : (t) => t;
      const g = isLog ? (t) => 10 ** t : (t) => t;
      const lo = f(d[0]), hi = f(d[1]);
      return [(t) => a + ((f(t) - lo) / (hi - lo)) * (b - a), (p) => g(lo + ((p - a) / (b - a)) * (hi - lo)), () => (isLog ? ticks(lo, hi, 6).filter(Number.isInteger).map(g) : null)];
    };
    const [X, invX, lx] = scale(x, L, R, log.includes('x'));
    const [Y, invY, ly] = scale(y, B, T, log.includes('y'));
    ctx.save();
    ctx.lineWidth = 1;
    (Array.isArray(yticks) ? yticks : ly() || ticks(y[0], y[1], yticks)).forEach((t) => {
      const p = Math.round(Y(t)) + 0.5;
      if (grid) { ctx.strokeStyle = c.grid; ctx.beginPath(); ctx.moveTo(L, p); ctx.lineTo(R, p); ctx.stroke(); }
      this.text(yfmt(t), L - 7, p, { color: c.ink2, align: 'right', base: 'middle', size: 12 });
    });
    (Array.isArray(xticks) ? xticks : lx() || ticks(x[0], x[1], Math.min(xticks, Math.floor((R - L) / 55)))).forEach((t) => {
      const p = Math.round(X(t)) + 0.5;
      if (grid) { ctx.strokeStyle = c.grid; ctx.beginPath(); ctx.moveTo(p, T); ctx.lineTo(p, B); ctx.stroke(); }
      this.text(xfmt(t), p, B + 16, { color: c.ink2, align: 'center', size: 12 });
    });
    ctx.strokeStyle = c.line2;
    ctx.beginPath(); ctx.moveTo(L, B + 0.5); ctx.lineTo(R, B + 0.5); ctx.stroke();
    if (xlabel) this.text(xlabel, (L + R) / 2, B + 35, { color: c.ink2, align: 'center' });
    if (ylabel) this.text(ylabel, box.x + 6, box.y + 14, { color: c.ink2 });
    ctx.restore();
    const inside = (fn) => { ctx.save(); ctx.beginPath(); ctx.rect(L, T - 4, R - L, B - T + 8); ctx.clip(); fn(); ctx.restore(); };
    const trace = (pts) => { let pen = false; ctx.beginPath(); for (const [a, b] of pts) { if (!Number.isFinite(b)) { pen = false; continue; } const py = clamp(Y(b), -1e4, 1e4); if (pen) ctx.lineTo(X(a), py); else ctx.moveTo(X(a), py); pen = true; } };
    const api = {
      X, Y, invX, invY, box: { x: L, y: T, w: R - L, h: B - T },
      /** pts: [[x, y], ...] or a function sampled across the axis */
      line: (pts, { color = c.c1, width = 2, dash } = {}) => inside(() => {
        const data = typeof pts === 'function' ? Array.from({ length: 401 }, (_, i) => { const a = invX(L + ((R - L) * i) / 400); return [a, pts(a)]; }) : pts;
        ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash || []); trace(data); ctx.stroke();
      }),
      area: (pts, { color = c.c1, alpha = 0.18, baseline = 0 } = {}) => inside(() => {
        const data = typeof pts === 'function' ? Array.from({ length: 401 }, (_, i) => { const a = invX(L + ((R - L) * i) / 400); return [a, pts(a)]; }) : pts;
        if (!data.length) return;
        trace(data); const b0 = log.includes('y') ? B : Y(baseline);
        ctx.lineTo(X(data[data.length - 1][0]), b0); ctx.lineTo(X(data[0][0]), b0); ctx.closePath(); ctx.globalAlpha = alpha; ctx.fillStyle = color; ctx.fill();
      }),
      points: (pts, { color = c.c1, r = 4, alpha = 1, ring = r >= 4 } = {}) => inside(() => { ctx.globalAlpha = alpha; for (const [a, b] of pts) this.dot(X(a), Y(b), r, color, ring); }),
      vline: (a, { color = c.ink3, dash = [4, 4], label } = {}) => { inside(() => { ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.setLineDash(dash); ctx.beginPath(); ctx.moveTo(X(a), T); ctx.lineTo(X(a), B); ctx.stroke(); }); if (label) this.text(label, X(a) + (X(a) > R - 90 ? -5 : 5), T + 11, { color: c.ink2, size: 12, align: X(a) > R - 90 ? 'right' : 'left' }); },
      hline: (b, { color = c.ink3, dash = [4, 4], label } = {}) => { inside(() => { ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.setLineDash(dash); ctx.beginPath(); ctx.moveTo(L, Y(b)); ctx.lineTo(R, Y(b)); ctx.stroke(); }); if (label) this.text(label, R - 4, Y(b) - 5, { color: c.ink2, size: 12, align: 'right' }); },
    };
    return api;
  }

  /** Pointer handling in CSS px. onDown may return false to ignore the gesture; sideways: true leaves vertical swipes to the page. */
  pointer({ onDown, onMove, onUp, onHover, onLeave, sideways = false } = {}) {
    const at = (e) => { const r = this.el.getBoundingClientRect(); return [((e.clientX - r.left) * this.w) / r.width, ((e.clientY - r.top) * this.h) / r.height]; };
    let down = false;
    this.el.addEventListener('pointerdown', (e) => { if (onDown?.(...at(e), e) === false) return; down = true; try { this.el.setPointerCapture(e.pointerId); } catch { /* synthetic event */ } this.lab.redraw(); });
    this.el.addEventListener('pointermove', (e) => { if (down) { onMove?.(...at(e), e); this.lab.redraw(); } else if (onHover) { onHover(...at(e), e); this.lab.redraw(); } });
    // A finger scrolls the page unless onDown took hold of something draggable.
    if (sideways) this.el.style.touchAction = 'pan-y';
    else if (onMove) this.el.addEventListener('touchstart', (e) => { if (down) e.preventDefault(); }, { passive: false });
    const end = (e) => { if (!down) return; down = false; onUp?.(...at(e), e); this.lab.redraw(); };
    this.el.addEventListener('pointerup', end);
    this.el.addEventListener('pointercancel', end);
    if (onLeave) this.el.addEventListener('pointerleave', () => { if (!down) { onLeave(); this.lab.redraw(); } });
    return this;
  }
}

export function mount(figure, setup) {
  const stage = figure.querySelector('.lab__stage');
  stage.textContent = '';
  const view = make('div', 'lab__view', stage);
  const legendEl = make('div', 'lab__legend', stage);
  legendEl.hidden = true;
  const controls = make('div', 'lab__controls', stage);
  const readouts = make('div', 'lab__readouts', stage);
  const surfaces = [];
  let drawFn = null;
  let stepFn = null;
  let playing = false;
  let visible = false;
  let raf = 0;
  let last = 0;
  let playBtn = null;
  let dirty = false;

  const lab = {
    figure, view, controls,
    id: figure.dataset.lab,
    title: figure.querySelector('.lab__title')?.textContent || 'Interactive figure',
    colors: {},
    reducedMotion: reduced.matches,
    ticks, fmt, clamp, rng, mix, pow10,

    /** A crisp, responsive canvas. {aspect, height, minHeight, maxHeight, label, drag, parent} */
    canvas(opts = {}) { const s = new Surface(lab, opts.parent || view, opts); surfaces.push(s); ro.observe(opts.parent || view); return s; },
    /** Side-by-side containers inside the view; pass one as `parent` to canvas(). */
    row(n = 2) { const r = make('div', 'lab__row', view); return Array.from({ length: n }, () => make('div', '', r)); },

    /** Register the render function; runs on parameter, size and theme changes and every animation frame. */
    draw(fn) { drawFn = fn; lab.redraw(); },
    redraw() { if (dirty) return; dirty = true; requestAnimationFrame(() => { dirty = false; if (!raf) paint(); }); },
    /** fn(dt, t): advance the simulation. dt is seconds, capped at 1/20. Adds Pause; stops off screen. */
    loop(fn, { autoplay = true } = {}) {
      stepFn = fn;
      playBtn = lab.button('Pause', () => lab.play(!playing), { primary: true });
      lab.play(autoplay && !reduced.matches);
    },
    play(on = true) { playing = on; if (playBtn) playBtn.textContent = on ? 'Pause' : 'Play'; schedule(); },
    get playing() { return playing; },

    slider({ label, min, max, step = 'any', value, format = fmt, onInput }) {
      const id = `lab-ctl-${nextId++}`;
      const box = make('label', 'lab__ctl', controls);
      box.htmlFor = id;
      const head = make('span', '', box);
      make('span', '', head, label);
      const out = make('output', '', head);
      const input = make('input', '', box);
      Object.assign(input, { type: 'range', id, min, max, step });
      input.value = value;
      const ctl = { input, get value() { return +input.value; }, set value(x) { input.value = x; out.textContent = format(+input.value); } };
      out.textContent = format(+input.value);
      input.addEventListener('input', () => { out.textContent = format(ctl.value); onInput?.(ctl.value); lab.redraw(); });
      return ctl;
    },
    select({ label, options, value, onChange }) {
      const box = make('label', 'lab__ctl', controls);
      make('span', '', box, label);
      const input = make('select', '', box);
      options.forEach((o) => { const [val, text] = Array.isArray(o) ? o : [o, o]; const el = make('option', '', input, text); el.value = val; });
      if (value != null) input.value = value;
      input.addEventListener('change', () => { onChange?.(input.value); lab.redraw(); });
      return { input, get value() { return input.value; }, set value(x) { input.value = x; } };
    },
    toggle({ label, value = false, onChange }) {
      const box = make('label', 'lab__check', controls);
      const input = make('input', '', box);
      input.type = 'checkbox';
      input.checked = value;
      make('span', '', box, label);
      input.addEventListener('change', () => { onChange?.(input.checked); lab.redraw(); });
      return { input, get value() { return input.checked; }, set value(x) { input.checked = x; } };
    },
    button(text, fn, { primary = false } = {}) {
      const b = make('button', `lab__btn${primary ? ' is-primary' : ''}`, controls, text);
      b.type = 'button';
      b.addEventListener('click', () => { fn?.(); lab.redraw(); });
      return b;
    },
    /** A live number under the figure; returns a setter. */
    readout(label) { const s = make('span', '', readouts, label); const b = make('b', '', s, ''); return (x) => { const t = String(x); if (b.textContent !== t) b.textContent = t; }; },
    /** [[colorKey, label], ...] e.g. [['c1', 'Exact'], ['c2', 'Euler']] */
    legend(items) {
      legendEl.textContent = '';
      legendEl.hidden = false;
      items.forEach(([key, text]) => { const s = make('span', '', legendEl); make('i', '', s).style.background = `var(${COLOR_VARS[key] || `--${key}`})`; s.append(text); });
    },
  };

  const readColors = () => { const css = getComputedStyle(figure); for (const [k, name] of Object.entries(COLOR_VARS)) lab.colors[k] = css.getPropertyValue(name).trim(); };
  function paint() { if (!drawFn) return; try { drawFn(); } catch (e) { console.error(`lab ${lab.id}:`, e); drawFn = null; playing = false; } }
  let time = 0;
  function frame(now) {
    raf = 0;
    const dt = Math.min((now - last) / 1000, 0.05);
    last = now;
    time += dt;
    try { stepFn(dt, time); } catch (e) { console.error(`lab ${lab.id}:`, e); playing = false; }
    paint();
    schedule(true);
  }
  function schedule(running) {
    if (raf || !playing || !visible || !stepFn) return;
    if (!running) last = performance.now();
    raf = requestAnimationFrame(frame);
  }
  const ro = new ResizeObserver(() => { let changed = false; surfaces.forEach((s) => { changed = s.resize() || changed; }); if (changed) lab.redraw(); });
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; if (visible) schedule(); else if (raf) { cancelAnimationFrame(raf); raf = 0; } }).observe(figure);
  addEventListener('themechange', () => { readColors(); lab.redraw(); });

  readColors();
  setup(lab);
  document.fonts?.ready.then(() => lab.redraw());
  return lab;
}
