// Reynolds' boids (1987) written as steering behaviours (1999): each rule yields
// a desired velocity at full speed, steering = desired - velocity, the weighted
// sum is truncated to a maximum force and integrated with semi-implicit Euler.
const N = 90, SPEED = 95, FORCE = 190;              // px/s and px/s^2 (unit mass)
const cut = (x, y, m) => { const l = Math.hypot(x, y); return l > m ? [(x * m) / l, (y * m) / l] : [x, y]; };

export default function (lab) {
  const s = lab.canvas({ aspect: 0.52, minHeight: 320, maxHeight: 440, drag: true, label: 'A flock of 90 agents; one agent shows its neighbourhood and its three steering forces' });
  const kS = lab.slider({ label: 'Separation', min: 0, max: 3, step: 0.1, value: 1.6 });
  const kA = lab.slider({ label: 'Alignment', min: 0, max: 3, step: 0.1, value: 1 });
  const kC = lab.slider({ label: 'Cohesion', min: 0, max: 3, step: 0.1, value: 0.8 });
  const R = lab.slider({ label: 'Neighbour radius', min: 15, max: 120, step: 5, value: 55, format: (v) => `${v} px` });
  const mode = lab.select({ label: 'Hold the pointer to', options: [['flee', 'Scare them (flee)'], ['seek', 'Lead them (seek)']], value: 'flee' });
  lab.legend([['c1', 'Separation'], ['c2', 'Alignment'], ['c3', 'Cohesion']]);
  const outOrder = lab.readout('Heading agreement');
  const outGap = lab.readout('Median gap to nearest');
  const outSeen = lab.readout('Average neighbours');
  let flock = [], hand = null, w0 = s.w, h0 = s.h;

  function forces(b) {
    let n = 0, sx = 0, sy = 0, vx = 0, vy = 0, cx = 0, cy = 0, near = Infinity;
    const r = R.value, close = r * 0.5;
    for (const o of flock) {
      if (o === b) continue;
      const dx = b.x - o.x, dy = b.y - o.y, d = Math.hypot(dx, dy) || 1e-6;
      if (d < near) near = d;
      if (d >= r) continue;
      n++; vx += o.vx; vy += o.vy; cx += o.x; cy += o.y;
      if (d < close) { sx += dx / (d * d); sy += dy / (d * d); }   // repulsion falls off as 1/d
    }
    const steer = (x, y) => { const l = Math.hypot(x, y); return l < 1e-9 ? [0, 0] : cut((x / l) * SPEED - b.vx, (y / l) * SPEED - b.vy, FORCE); };
    return { n, near, sep: steer(sx, sy), ali: n ? steer(vx, vy) : [0, 0], coh: n ? steer(cx / n - b.x, cy / n - b.y) : [0, 0], steer };
  }
  function advance(dt) {
    const all = flock.map(forces);
    flock.forEach((b, i) => {
      const f = all[i];
      let ax = kS.value * f.sep[0] + kA.value * f.ali[0] + kC.value * f.coh[0];
      let ay = kS.value * f.sep[1] + kA.value * f.ali[1] + kC.value * f.coh[1];
      if (hand) {
        const dx = hand[0] - b.x, dy = hand[1] - b.y, flee = mode.value === 'flee';
        if (!flee || Math.hypot(dx, dy) < 110) { const [x, y] = f.steer(flee ? -dx : dx, flee ? -dy : dy); ax += (flee ? 5 : 1.2) * x; ay += (flee ? 5 : 1.2) * y; }
      }
      [ax, ay] = cut(ax, ay, FORCE);
      const m = 45;                                      // containment has priority: added after truncation
      if (b.x < m) ax += FORCE * 2 * (1 - b.x / m); if (b.x > s.w - m) ax -= FORCE * 2 * (1 - (s.w - b.x) / m);
      if (b.y < m) ay += FORCE * 2 * (1 - b.y / m); if (b.y > s.h - m) ay -= FORCE * 2 * (1 - (s.h - b.y) / m);
      b.ax = ax; b.ay = ay;
    });
    for (const b of flock) {
      b.vx += b.ax * dt; b.vy += b.ay * dt;
      const v = Math.hypot(b.vx, b.vy) || 1, u = lab.clamp(v, SPEED * 0.45, SPEED);
      b.vx *= u / v; b.vy *= u / v;
      b.x = lab.clamp(b.x + b.vx * dt, 2, s.w - 2); b.y = lab.clamp(b.y + b.vy * dt, 2, s.h - 2);
    }
  }
  function reset() {
    const r = lab.rng(4);
    flock = Array.from({ length: N }, () => { const a = r() * 6.283; return { x: 20 + r() * (s.w - 40), y: 20 + r() * (s.h - 40), vx: SPEED * Math.cos(a), vy: SPEED * Math.sin(a) }; });
    w0 = s.w; h0 = s.h;
    for (let i = 0; i < 420; i++) advance(1 / 60);       // start with a formed flock
  }
  reset();
  const grab = (x, y) => { hand = [x, y]; };
  s.pointer({ onDown: grab, onMove: grab, onUp() { hand = null; } });

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear();
    if (w0 !== s.w || h0 !== s.h) { for (const b of flock) { b.x *= s.w / w0; b.y *= s.h / h0; } w0 = s.w; h0 = s.h; }
    const hero = flock[0], all = flock.map(forces), f = all[0];
    ctx.fillStyle = c.accent; ctx.globalAlpha = 0.1; ctx.beginPath(); ctx.arc(hero.x, hero.y, R.value, 0, 7); ctx.fill();
    ctx.globalAlpha = 1; ctx.strokeStyle = c.accent; ctx.lineWidth = 1.2; ctx.setLineDash([4, 4]); ctx.stroke(); ctx.setLineDash([]);
    flock.forEach((b, i) => {
      const a = Math.atan2(b.vy, b.vx), k = i ? 6.5 : 9;
      const seen = i && Math.hypot(b.x - hero.x, b.y - hero.y) < R.value;
      ctx.fillStyle = i === 0 ? c.accent : seen ? c.ink : c.ink3;
      ctx.beginPath(); ctx.moveTo(b.x + k * 1.3 * Math.cos(a), b.y + k * 1.3 * Math.sin(a));
      ctx.lineTo(b.x + k * Math.cos(a + 2.5), b.y + k * Math.sin(a + 2.5)); ctx.lineTo(b.x + k * Math.cos(a - 2.5), b.y + k * Math.sin(a - 2.5)); ctx.closePath(); ctx.fill();
    });
    [[f.sep, kS, c.c1], [f.ali, kA, c.c2], [f.coh, kC, c.c3]].forEach(([v, w, col]) => s.arrow(hero.x, hero.y, hero.x + v[0] * w.value * 0.3, hero.y + v[1] * w.value * 0.3, col, 2.5, 8));
    if (hand) { ctx.strokeStyle = c.ink2; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(hand[0], hand[1], mode.value === 'flee' ? 110 : 12, 0, 7); ctx.stroke(); }
    let ux = 0, uy = 0;
    for (const b of flock) { const v = Math.hypot(b.vx, b.vy); ux += b.vx / v; uy += b.vy / v; }
    outOrder(`${Math.round((100 * Math.hypot(ux, uy)) / N)}%`);
    outGap(`${Math.round(all.map((q) => q.near).sort((a, b) => a - b)[N >> 1])} px`);
    outSeen((all.reduce((t, q) => t + q.n, 0) / N).toFixed(1));
  });
  lab.loop((dt) => advance(dt));
  lab.button('Scatter', () => { const r = lab.rng(Date.now()); for (const b of flock) { const a = r() * 6.283; b.x = r() * s.w; b.y = r() * s.h; b.vx = SPEED * Math.cos(a); b.vy = SPEED * Math.sin(a); } });
}
