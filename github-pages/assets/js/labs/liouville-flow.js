// A closed loop of pendulum initial conditions carried by the phase flow
// q' = p, p' = -sin q - g p (units m = l = grav = 1). With g = 0 the flow is Hamiltonian and the
// enclosed area is constant; with friction it shrinks exactly as exp(-g t). RK4, step 0.02.
const N = 3000, H = 0.02;
function step(q, p, g, h) {
  const a1 = p, b1 = -Math.sin(q) - g * p;
  const p2 = p + (h / 2) * b1, a2 = p2, b2 = -Math.sin(q + (h / 2) * a1) - g * p2;
  const p3 = p + (h / 2) * b2, a3 = p3, b3 = -Math.sin(q + (h / 2) * a2) - g * p3;
  const p4 = p + h * b3, b4 = -Math.sin(q + h * a3) - g * p4;
  return [q + (h / 6) * (a1 + 2 * a2 + 2 * a3 + p4), p + (h / 6) * (b1 + 2 * b2 + 2 * b3 + b4)];
}
const area = (P) => { let s = 0; for (let i = 0; i < N; i++) { const [a, b] = P[i], [c, d] = P[(i + 1) % N]; s += a * d - c * b; } return Math.abs(s) / 2; };

export default function (lab) {
  const s = lab.canvas({ aspect: 0.52, minHeight: 280, maxHeight: 460, drag: true, label: 'Phase portrait of the pendulum with a region of initial conditions carried by the flow' });
  const size = lab.slider({ label: 'Region radius', min: 0.1, max: 0.8, step: 0.05, value: 0.45, onInput: () => reset() });
  const damp = lab.slider({ label: 'Friction', min: 0, max: 0.3, step: 0.01, value: 0, onInput: () => reset() });
  const clock = lab.readout('Time');
  const now = lab.readout('Area now / area at start');
  const want = lab.readout('Predicted');
  let centre = [-1.3, 0.9], loop, ghost, a0, t, left = 0, plot, was = true;

  function reset(run = 2.4) {
    loop = Array.from({ length: N }, (_, i) => { const f = (2 * Math.PI * i) / N; return [centre[0] + size.value * Math.cos(f), centre[1] + size.value * Math.sin(f)]; });
    ghost = loop.filter((_, i) => i % 20 === 0);
    a0 = area(loop); t = 0; left = 0;
    for (let i = 0; i < run / H; i++) advance();
  }
  function advance() { loop = loop.map(([q, p]) => step(q, p, damp.value, H)); t += H; }
  s.pointer({
    onDown(x, y) { was = lab.playing; lab.play(false); centre = [plot.invX(x), plot.invY(y)]; reset(0); },
    onMove(x, y) { centre = [lab.clamp(plot.invX(x), -3.1, 3.1), lab.clamp(plot.invY(y), -2.4, 2.4)]; reset(0); },
    onUp() { lab.play(was); },
  });
  reset();

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear(), PI = Math.PI;
    const deg = (v) => (Math.abs(v) < 0.01 ? '0' : v < 0 ? '-π' : 'π');
    plot = s.plot({ x: [-PI, PI], y: [-3, 3], xlabel: 'angle q', ylabel: 'momentum p', xticks: [-PI, 0, PI], yticks: [-2, 0, 2], xfmt: deg });
    // Level sets of H = p^2/2 + 1 - cos q; the separatrix is H = 2.
    [0.15, 0.6, 1.3, 2, 2.9, 4.1].forEach((E) => [1, -1].forEach((sg) => {
      const top = E < 2 ? Math.acos(1 - E) : PI;
      plot.line(Array.from({ length: 161 }, (_, i) => { const q = -top * Math.cos((PI * i) / 160); return [q, sg * Math.sqrt(Math.max(0, 2 * (E - 1 + Math.cos(q))))]; }), { color: E === 2 ? c.ink2 : c.line2, width: E === 2 ? 2 : 1.2, dash: E === 2 ? [7, 5] : [] });
    }));
    const { x, y, w, h } = plot.box;
    ctx.save(); ctx.beginPath(); ctx.rect(x, y, w, h); ctx.clip();
    const shape = (P, fill, edge) => {
      const qs = P.map((v) => v[0]), lo = Math.floor((Math.min(...qs) + PI) / (2 * PI)), hi = Math.floor((Math.max(...qs) + PI) / (2 * PI));
      for (let k = lo; k <= hi; k++) {
        ctx.beginPath(); P.forEach(([q, p], i) => { const a = plot.X(q - 2 * PI * k), b = plot.Y(p); if (i) ctx.lineTo(a, b); else ctx.moveTo(a, b); }); ctx.closePath();
        if (fill) { ctx.fillStyle = fill; ctx.globalAlpha = 0.45; ctx.fill('evenodd'); ctx.globalAlpha = 1; }
        ctx.strokeStyle = edge; ctx.lineWidth = 1.6; ctx.setLineDash(fill ? [] : [4, 4]); ctx.stroke();
      }
      ctx.setLineDash([]);
    };
    shape(ghost, null, c.ink2);
    shape(loop, c.c2, c.c2);
    ctx.restore();
    s.dot(plot.X(0), plot.Y(0), 4, c.ink);
    if (w > 420) {
      s.text('separatrix', plot.X(1.75), plot.Y(1.55), { color: c.ink2, size: 12 });
      s.text('over the top', plot.X(-3), plot.Y(2.75), { color: c.ink2, size: 12 });
      s.text('swinging', plot.X(0.1), plot.Y(-0.32), { color: c.ink2, size: 12 });
    }
    clock(t.toFixed(1)); now((area(loop) / a0).toFixed(3)); want(Math.exp(-damp.value * t).toFixed(3));
  });
  lab.loop((dt) => { if (t > 40) reset(0); left += dt * 1.2; while (left > H) { advance(); left -= H; } });
  lab.button('Restart', () => reset(0));
}
