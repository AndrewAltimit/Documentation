// Parallel light rays past a Schwarzschild black hole. Null geodesics obey
//   d²u/dφ² = 3M u² - u,   u = 1/r   (G = c = 1)
// and are integrated with RK4, starting from the left edge of the frame.
export default function (lab) {
  const hero = lab.figure.classList.contains('hero__art');
  const s = lab.canvas({ aspect: hero ? 0.82 : 0.56, minHeight: 280, maxHeight: 560, drag: !hero, label: 'Light rays bending around a black hole; rays passing too close are captured' });
  const hole = { x: hero ? 0.56 : 0.45, y: 0.5 };
  const mass = hero ? null : lab.slider({ label: 'Mass M', min: 6, max: 34, value: 20, format: (v) => v.toFixed(0) });
  const count = hero ? null : lab.slider({ label: 'Rays', min: 11, max: 61, step: 2, value: 37 });
  const bOut = hero ? null : lab.readout('Critical impact parameter');
  const nOut = hero ? null : lab.readout('Rays captured');
  let rays = [];
  let key = '';

  function trace(x0, dy, M, w, h, cx, cy) {
    // Position relative to the hole, travelling in +x.
    let x = x0 - cx, y = dy;
    const pts = [[x0, cy + dy]];
    const r0 = Math.hypot(x, y);
    const b = Math.abs(dy);
    if (b < 1e-6) { pts.push([cx - 2 * M, cy]); return { pts, caught: true }; }
    const side = Math.sign(dy);
    const phi0 = Math.atan2(b, x);
    let u = 1 / r0;
    // Straight line r sin(phi) = b has du/dphi = cos(phi)/b; the angle decreases, so flip the sign.
    let du = -Math.cos(phi0) / b;
    let phi = 0;
    const f = (v) => 3 * M * v * v - v;
    for (let i = 0; i < 2600; i++) {
      const d = 0.012;
      const k1 = du, l1 = f(u), k2 = du + (d * l1) / 2, l2 = f(u + (d * k1) / 2), k3 = du + (d * l2) / 2, l3 = f(u + (d * k2) / 2), k4 = du + d * l3, l4 = f(u + d * k3);
      u += (d * (k1 + 2 * k2 + 2 * k3 + k4)) / 6;
      du += (d * (l1 + 2 * l2 + 2 * l3 + l4)) / 6;
      phi += d;
      if (u <= 1e-5) break;
      const r = 1 / u;
      const a = phi0 - phi;
      x = r * Math.cos(a);
      y = side * r * Math.sin(a);
      if (r <= 2 * M) { pts.push([cx + x, cy + y]); return { pts, caught: true }; }
      pts.push([cx + x, cy + y]);
      if (cx + x > w + 60 || cx + x < -400 || cy + y < -400 || cy + y > h + 400) break;
    }
    return { pts, caught: false };
  }

  function compute() {
    const M = hero ? s.h * 0.05 : mass.value;
    const n = hero ? 33 : count.value;
    const k = [s.w, s.h, hole.x, hole.y, M, n].join();
    if (k === key) return M;
    key = k;
    const cx = hole.x * s.w, cy = hole.y * s.h;
    rays = Array.from({ length: n }, (_, i) => {
      const y = ((i + 0.5) / n) * (s.h + 120) - 60;
      const ray = trace(Math.min(-40, cx - 300), y - cy, M, s.w, s.h, cx, cy);
      ray.len = [0];
      for (let j = 1; j < ray.pts.length; j++) ray.len.push(ray.len[j - 1] + Math.hypot(ray.pts[j][0] - ray.pts[j - 1][0], ray.pts[j][1] - ray.pts[j - 1][1]));
      return ray;
    });
    bOut?.(`${(Math.sqrt(27) * M).toFixed(0)} px = 5.196 M`);
    nOut?.(`${rays.filter((r) => r.caught).length} of ${n}`);
    return M;
  }

  const move = (x, y) => { hole.x = lab.clamp(x / s.w, 0.15, 0.9); hole.y = lab.clamp(y / s.h, 0.12, 0.88); };
  s.pointer(hero ? { sideways: true, onHover: move, onDown: move, onMove: move } : { sideways: true, onDown: move, onMove: move });

  let t = 0;
  lab.draw(() => {
    const M = compute();
    const ctx = s.clear();
    const c = lab.colors;
    const cx = hole.x * s.w, cy = hole.y * s.h;
    for (const { pts, len, caught } of rays) {
      ctx.strokeStyle = caught ? c.c2 : c.accent;
      ctx.globalAlpha = 0.45;
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.stroke();
      // A wavefront travels along every ray.
      ctx.globalAlpha = 1;
      ctx.lineWidth = 2.4;
      const total = Math.max(s.w, 500) + 300;
      for (let k = 0; k < 3; k++) {
        const head = (t * 70 + (k * total) / 3) % total;
        ctx.beginPath();
        let on = false;
        for (let i = 0; i < pts.length; i++) {
          if (len[i] < head - 22) continue;
          if (len[i] > head) break;
          if (on) ctx.lineTo(pts[i][0], pts[i][1]); else ctx.moveTo(pts[i][0], pts[i][1]);
          on = true;
        }
        if (on) ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;
    ctx.setLineDash([3, 5]);
    ctx.lineWidth = 1.4;
    ctx.strokeStyle = c.ink2;
    ctx.beginPath(); ctx.arc(cx, cy, 3 * M, 0, 7); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#0a0d0d';
    ctx.beginPath(); ctx.arc(cx, cy, 2 * M, 0, 7); ctx.fill();
    ctx.strokeStyle = c.c2;
    ctx.lineWidth = 1.5;
    ctx.stroke();
    if (!hero) {
      s.text('photon sphere, r = 3M', cx, cy - 3 * M - 8, { align: 'center', color: c.ink2, size: 12 });
      if (M > 15) s.text('horizon', cx, cy, { align: 'center', base: 'middle', color: '#e4eae9', size: 12 });
    }
  });
  if (hero) {
    const tick = () => { t += 1 / 60; };
    if (!lab.reducedMotion) { lab.loop(tick); lab.controls.hidden = true; lab.controls.style.display = 'none'; } else t = 2;
  } else lab.loop((dt) => { t += dt; });
}
