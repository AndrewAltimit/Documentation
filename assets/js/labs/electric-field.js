// Point charges in vacuum, seen in the plane that contains them. Field lines are
// streamlines of the exact 3D Coulomb field, integrated with RK4. Equipotentials
// are contours of V = kq/r (marching squares), a constant step apart.
const K = 8.9875; // V·m/nC
const LINES = 8; // field lines per nC
const PRESETS = {
  dipole: [[-0.15, 0, 2], [0.15, 0, -2]],
  unequal: [[-0.14, 0, 4], [-0.04, 0, -2]],
  like: [[-0.14, 0, 2], [0.14, 0, 2]],
  quadrupole: [[-0.12, 0.12, 2], [0.12, 0.12, -2], [0.12, -0.12, 2], [-0.12, -0.12, -2]],
  plates: [-0.2, -0.1, 0, 0.1, 0.2].flatMap((x) => [[x, 0.09, 1], [x, -0.09, -1]]),
};

const field = (Q, x, y) => {
  let ex = 0, ey = 0;
  for (const c of Q) { const dx = x - c.x, dy = y - c.y, r2 = dx * dx + dy * dy + 1e-12, f = (K * c.q) / (r2 * Math.sqrt(r2)); ex += f * dx; ey += f * dy; }
  return [ex, ey];
};
const potential = (Q, x, y) => Q.reduce((v, c) => v + (K * c.q) / Math.max(Math.hypot(x - c.x, y - c.y), 1e-6), 0);

/** Follow the field (dir = 1) or run against it (-1) until a charge, a null, or far away. */
function trace(Q, from, angle, dir, R0 = 0.008) {
  const unit = (x, y) => { const [a, b] = field(Q, x, y), m = Math.hypot(a, b) || 1; return [(dir * a) / m, (dir * b) / m]; };
  let x = from.x + R0 * Math.cos(angle), y = from.y + R0 * Math.sin(angle);
  const pts = [[x, y]];
  for (let i = 0; i < 1500; i++) {
    let near = 9;
    for (const c of Q) near = Math.min(near, Math.hypot(x - c.x, y - c.y));
    const h = Math.hypot(x, y) < 0.45 ? Math.min(Math.max(near * 0.12, 0.0015), 0.012) : near * 0.1;
    const k1 = unit(x, y), k2 = unit(x + (h / 2) * k1[0], y + (h / 2) * k1[1]);
    const k3 = unit(x + (h / 2) * k2[0], y + (h / 2) * k2[1]), k4 = unit(x + h * k3[0], y + h * k3[1]);
    x += (h / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]);
    y += (h / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]);
    pts.push([x, y]);
    const hit = Q.find((c) => c.q * dir < 0 && Math.hypot(x - c.x, y - c.y) < 0.008);
    if (hit) return { pts, hit, at: Math.atan2(y - hit.y, x - hit.x) };
    if (Math.hypot(x, y) > 50) break;
  }
  return { pts };
}

function allLines(Q) {
  const out = [], landed = new Map(Q.map((c) => [c, []]));
  const total = Q.reduce((a, c) => a + c.q, 0), first = total >= 0 ? 1 : -1; // start from the more abundant sign
  const count = (c) => Math.round(LINES * Math.abs(c.q));
  for (const c of Q.filter((d) => d.q * first > 0)) {
    // Aim the fan so that it is symmetric about the local external field.
    const [ex, ey] = field(Q.filter((d) => d !== c), c.x, c.y), a0 = Math.atan2(ey, ex), n = count(c);
    for (let i = 0; i < n; i++) { const L = trace(Q, c, a0 + (2 * Math.PI * (i + 0.5)) / n, first); out.push([L.pts, first]); if (L.hit) landed.get(L.hit).push(L.at); }
  }
  // Charges of the other sign: fill the widest gaps until each has its share.
  for (const c of Q.filter((d) => d.q * first < 0)) {
    const a = landed.get(c), n = count(c);
    if (!a.length) a.push(0);
    while (a.length < n) {
      a.sort((p, q) => p - q);
      let best = 0, gap = -1;
      a.forEach((v, i) => { const g = (i + 1 < a.length ? a[i + 1] : a[0] + 2 * Math.PI) - v; if (g > gap + 1e-9) { gap = g; best = i; } });
      const at = a[best] + gap / 2;
      out.push([trace(Q, c, at, -first).pts, -first]);
      a.push(Math.atan2(Math.sin(at), Math.cos(at)));
    }
  }
  // Equal angles in a plane can leave wide gaps, for example behind a small charge
  // next to a large one. Run an extra line through any point far from all others.
  const cell = 0.045, used = new Set(), key = (i, j) => `${i},${j}`;
  const mark = (pts) => pts.forEach(([x, y]) => used.add(key(Math.round(x / cell), Math.round(y / cell))));
  out.forEach(([pts]) => mark(pts));
  for (let i = -8; i <= 8; i++) for (let j = -5; j <= 5; j++) {
    const at = { x: i * cell, y: j * cell };
    if (Q.some((c) => Math.hypot(c.x - at.x, c.y - at.y) < 1.5 * cell)) continue;
    if ([-1, 0, 1].some((a) => [-1, 0, 1].some((b) => used.has(key(i + a, j + b))))) continue;
    const back = trace(Q, at, 0, -1, 0).pts.reverse(), pts = back.concat(trace(Q, at, 0, 1, 0).pts.slice(1));
    mark(pts); out.push([pts, 1]);
  }
  return out;
}

export default function (lab) {
  const s = lab.canvas({ aspect: 0.56, minHeight: 300, maxHeight: 500, drag: true, label: 'Electric field lines and equipotentials of movable point charges, with a probe showing the field vector' });
  let Q, sel, probe, held = null, lines = null;
  const load = (name) => { Q = PRESETS[name].map(([x, y, q]) => ({ x, y, q })); sel = Q[0]; probe = { x: 0.03, y: name === 'plates' ? 0 : 0.17 }; lines = null; };
  load('dipole');
  const scale = () => Math.min(s.w / 0.72, s.h / 0.44); // px per metre
  const X = (x) => s.w / 2 + x * scale(), Y = (y) => s.h / 2 - y * scale();
  const signed = (v) => `${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(v)} nC`;

  lab.select({ label: 'Arrangement', options: [['dipole', 'Dipole'], ['unequal', 'Unequal: +4 and −2'], ['like', 'Two equal charges'], ['quadrupole', 'Quadrupole'], ['plates', 'Two rows (capacitor)']], onChange: (v) => { load(v); charge.value = sel.q; } });
  const charge = lab.slider({ label: 'Selected charge', min: -4, max: 4, step: 1, value: 2, format: signed, onInput: (v) => { sel.q = v; lines = null; } });
  const eq = lab.toggle({ label: 'Equipotentials', value: true });
  lab.button('Add charge', () => { if (Q.length >= 12) return; sel = { x: 0.06 * ((Q.length % 5) - 2), y: -0.17 + 0.03 * (Q.length % 3), q: 1 }; Q.push(sel); charge.value = 1; lines = null; });
  lab.button('Remove', () => { if (Q.length < 2) return; Q = Q.filter((c) => c !== sel); sel = Q[Q.length - 1]; charge.value = sel.q; lines = null; });
  const outE = lab.readout('Field at probe'), outV = lab.readout('Potential at probe'), outQ = lab.readout('Total charge');

  s.pointer({
    onDown(px, py) {
      const d = (o) => Math.hypot(px - X(o.x), py - Y(o.y));
      held = [...Q, probe].sort((a, b) => d(a) - d(b))[0];
      if (d(held) > 30) { held = null; return false; }
      if (held !== probe) { sel = held; charge.value = sel.q; }
      return true;
    },
    onMove(px, py) {
      if (!held) return;
      const mx = (s.w / 2 - 14) / scale(), my = (s.h / 2 - 14) / scale();
      const x = lab.clamp((px - s.w / 2) / scale(), -mx, mx), y = lab.clamp((s.h / 2 - py) / scale(), -my, my);
      if (held !== probe && Q.some((c) => c !== held && Math.hypot(c.x - x, c.y - y) < 0.035)) return;
      held.x = x; held.y = y;
      if (held !== probe) lines = null;
    },
    onUp() { held = null; },
  });

  function contours(ctx, c) {
    const cell = 6, nx = Math.ceil(s.w / cell), ny = Math.ceil(s.h / cell), k = scale(), V = [];
    for (let j = 0; j <= ny; j++) for (let i = 0; i <= nx; i++) V.push(potential(Q, (i * cell - s.w / 2) / k, (s.h / 2 - j * cell) / k));
    const step = 50; // volts between neighbours
    ctx.lineWidth = 1.2; ctx.strokeStyle = c.c3; ctx.setLineDash([]);
    for (let n = -10; n <= 10; n++) {
      const v = n * step + 1e-7;
      ctx.globalAlpha = n ? 0.6 : 1; ctx.beginPath();
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const a = j * (nx + 1) + i, f = [V[a], V[a + 1], V[a + nx + 2], V[a + nx + 1]].map((u) => u - v), p = [];
        const P = [[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]];
        for (let e = 0; e < 4; e++) { const g = (e + 1) % 4; if ((f[e] > 0) !== (f[g] > 0)) { const t = f[e] / (f[e] - f[g]); p.push([(P[e][0] + (P[g][0] - P[e][0]) * t) * cell, (P[e][1] + (P[g][1] - P[e][1]) * t) * cell]); } }
        for (let m = 0; m + 1 < p.length; m += 2) { ctx.moveTo(...p[m]); ctx.lineTo(...p[m + 1]); }
      }
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear();
    if (eq.value) contours(ctx, c);
    lines ||= allLines(Q.filter((q) => q.q));
    for (const [pts, dir] of lines) {
      ctx.strokeStyle = c.ink2; ctx.lineWidth = 1.5; ctx.beginPath();
      pts.forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y)))); ctx.stroke();
      // One arrowhead about 55 px from the start, pointing along E.
      let run = 0;
      for (let i = 1; i < pts.length; i++) {
        const [a, b] = [pts[i - 1], pts[i]]; if (X(b[0]) < 0 || X(b[0]) > s.w || Y(b[1]) < 0 || Y(b[1]) > s.h) continue;
        run += Math.hypot(b[0] - a[0], b[1] - a[1]) * scale();
        if (run < 55) continue;
        const ang = Math.atan2(Y(b[1]) - Y(a[1]), X(b[0]) - X(a[0])) + (dir > 0 ? 0 : Math.PI), x = X(b[0]), y = Y(b[1]);
        ctx.fillStyle = c.ink2; ctx.beginPath();
        [[5, 0], [-4, 4], [-4, -4]].forEach(([u, v]) => ctx.lineTo(x + u * Math.cos(ang) - v * Math.sin(ang), y + u * Math.sin(ang) + v * Math.cos(ang)));
        ctx.fill(); break;
      }
    }
    for (const q of Q) {
      const r = 9 + 1.5 * Math.abs(q.q);
      s.dot(X(q.x), Y(q.y), r, q.q > 0 ? c.c2 : q.q < 0 ? c.c1 : c.ink3);
      if (q === sel) { ctx.strokeStyle = c.ink; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(X(q.x), Y(q.y), r + 4, 0, 7); ctx.stroke(); }
      s.text(q.q > 0 ? '+' : q.q < 0 ? '−' : '0', X(q.x), Y(q.y) + 1, { color: c.bg, align: 'center', base: 'middle', size: 17, weight: 700 });
    }
    const [ex, ey] = field(Q, probe.x, probe.y), E = Math.hypot(ex, ey), px = X(probe.x), py = Y(probe.y);
    if (E > 1e-6) { const L = lab.clamp(26 * Math.log10(1 + E / 30), 0, 95); s.arrow(px, py, px + (L * ex) / E, py - (L * ey) / E, c.c8, 3.5, 12); }
    s.dot(px, py, 6, c.c8);
    s.text('probe', px, py + 21, { color: c.ink, align: 'center', weight: 600 });
    s.arrow(s.w - 84, s.h - 14, s.w - 84 + scale() * 0.1, s.h - 14, c.ink2, 1.5, 0.01);
    s.text('10 cm', s.w - 84 + scale() * 0.05, s.h - 20, { color: c.ink2, align: 'center', size: 12 });
    outE(`${lab.fmt(E)} V/m`); outV(`${potential(Q, probe.x, probe.y).toFixed(0)} V`); outQ(signed(Q.reduce((a, q) => a + q.q, 0)));
  });
}
