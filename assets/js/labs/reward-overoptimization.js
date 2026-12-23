// The KL-regularised optimum on a toy set of response types: pi(y) = ref(y) exp(r(y) / beta) / Z,
// which is the exact solution that PPO and DPO both aim at. r is the proxy reward the
// optimiser sees; `true` is the quality people wanted. One rare response type fools the proxy.
const KINDS = [
  // name, reference probability, true quality, proxy reward
  ['Wrong', 0.3, 0, 0.1],
  ['Vague', 0.32, 0.4, 0.45],
  ['Good', 0.28, 1.0, 1.0],
  ['Excellent', 0.0985, 1.5, 1.4],
  ['Exploit', 0.0015, -0.5, null],
];
export function solve(press, bonus) {
  const r = KINDS.map((k) => k[3] ?? 1.4 + bonus);
  const m = Math.max(...r);
  const w = KINDS.map((k, i) => k[1] * Math.exp((r[i] - m) * press));
  const z = w.reduce((a, b) => a + b, 0), pi = w.map((x) => x / z);
  const dot = (v) => pi.reduce((a, p, i) => a + p * v[i], 0);
  return { pi, proxy: dot(r), gold: dot(KINDS.map((k) => k[2])), kl: pi.reduce((a, p, i) => a + (p > 0 ? p * Math.log(p / KINDS[i][1]) : 0), 0) };
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.85, minHeight: 290, maxHeight: 350, label: 'Probability of each response type before and after optimisation' });
  const g = lab.canvas({ parent: right, aspect: 0.85, minHeight: 290, maxHeight: 350, label: 'Proxy reward and true quality against KL divergence from the reference policy' });
  const press = lab.slider({ label: 'Optimisation pressure 1/β', min: 0, max: 20, step: 0.1, value: 7, format: (v) => v.toFixed(1) });
  const flaw = lab.slider({ label: 'Exploit bonus', min: 0, max: 1.5, step: 0.05, value: 0.6, format: (v) => `+${v.toFixed(2)}` });
  lab.legend([['ink-3', 'Before (reference)'], ['c1', 'Policy; reward the optimiser sees'], ['c2', 'True quality']]);
  const kl = lab.readout('KL from reference');
  const pr = lab.readout('Proxy reward');
  const go = lab.readout('True quality');
  const ex = lab.readout('Exploit rate');

  lab.draw(() => {
    const c = lab.colors, now = solve(press.value, flaw.value);
    s.clear();
    const { ctx } = s, h = (s.h - 30) / KINDS.length, x0 = 72, W = s.w - x0 - 52;
    s.text('share of responses', x0, 14, { color: c.ink2 });
    KINDS.forEach(([name, ref], i) => {
      const y = 26 + i * h, p = now.pi[i];
      s.text(name, x0 - 8, y + h / 2, { align: 'right', base: 'middle', weight: 600 });
      ctx.fillStyle = c.c1; ctx.fillRect(x0, y + 8, W * p, h - 18);
      ctx.strokeStyle = c.ink3; ctx.lineWidth = 1.5; ctx.strokeRect(x0, y + 8, Math.max(W * ref, 1), h - 18);
      s.text(`${(100 * p).toFixed(p < 0.0995 ? 1 : 0)}%`, x0 + W * Math.max(p, ref) + 7, y + h / 2, { base: 'middle', size: 12 });
    });
    g.clear();
    const path = Array.from({ length: 401 }, (_, i) => solve(i / 20, flaw.value));
    const xm = Math.max(path[400].kl * 1.03, 0.5), ym = Math.max(2, path[400].proxy * 1.08);
    const p = g.plot({ x: [0, xm], y: [-0.6, ym], xlabel: 'KL from reference (nats)', ylabel: 'expected reward' });
    p.hline(0, { dash: [] });
    p.line(path.map((q) => [q.kl, q.proxy]), { color: c.c1 });
    p.line(path.map((q) => [q.kl, q.gold]), { color: c.c2 });
    p.points([[now.kl, now.proxy]], { color: c.c1, r: 6 });
    p.points([[now.kl, now.gold]], { color: c.c2, r: 6 });
    kl(`${now.kl.toFixed(2)} nats`); pr(now.proxy.toFixed(2)); go(now.gold.toFixed(2)); ex(`${(100 * now.pi[4]).toFixed(1)}%`);
  });
}
