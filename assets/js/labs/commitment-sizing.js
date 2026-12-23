// How large a Savings Plan to buy. A commitment that covers C dollars per hour of On-Demand usage costs C(1 - d) every
// hour, used or not; usage above C is billed On-Demand. The cost over the week is therefore minimised where the share
// of hours with usage above C equals 1 - d (the newsvendor condition).
export function week(swing) {
  const load = [];
  for (let h = 0; h < 168; h++) {
    const day = Math.floor(h / 24), hour = h % 24;
    const shape = Math.exp(-(((hour - 14) / 4.6) ** 2)) * (day > 4 ? 0.35 : 1);
    load.push(10 * (1 + swing * shape) * (1 + 0.025 * Math.sin(h * 1.7) + 0.02 * Math.sin(h * 0.61)));
  }
  return load;
}
export const cost = (load, C, d) => load.reduce((sum, L) => sum + C * (1 - d) + Math.max(0, L - C), 0);
export function best(load, d) {
  // The cost is piecewise linear in C, so its minimum lies on one of the observed loads (or at zero).
  return [0, ...load].reduce((a, C) => (cost(load, C, d) < cost(load, a, d) ? C : a), 0);
}

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.8, minHeight: 280, maxHeight: 340, label: 'Hourly compute usage over one week with the committed level' });
  const g = lab.canvas({ parent: right, aspect: 0.8, minHeight: 280, maxHeight: 340, label: 'Weekly bill against the size of the commitment' });
  const commit = lab.slider({ label: 'Usage covered', min: 0, max: 40, step: 0.5, value: 16, format: (v) => `$${v.toFixed(1)}/h` });
  const disc = lab.slider({ label: 'Discount', min: 10, max: 66, step: 1, value: 28, format: (v) => `${v}%` });
  const swing = lab.slider({ label: 'Daytime peak above base', min: 0, max: 300, step: 10, value: 150, format: (v) => `${v}%` });
  lab.legend([['c1', 'Covered by the commitment'], ['c2', 'Billed On-Demand'], ['c4', 'Paid for but unused']]);
  const save = lab.readout('Saving'), util = lab.readout('Utilization'), cov = lab.readout('Coverage'), opt = lab.readout('Cheapest commitment');

  lab.draw(() => {
    const c = lab.colors, d = disc.value / 100, C = commit.value;
    const load = week(swing.value / 100), od = load.reduce((a, b) => a + b, 0);
    const top = Math.max(...load, C) * 1.12;
    const ctx = s.clear();
    const p = s.plot({ x: [0, 168], y: [0, top], xlabel: 'hour of the week (Monday first)', ylabel: 'usage at On-Demand prices ($/h)', xticks: [0, 24, 48, 72, 96, 120, 144, 168], xfmt: (v) => (v % 48 ? '' : String(v)) });
    const bw = p.box.w / 168;
    load.forEach((L, h) => {
      const x = p.X(h), y0 = p.Y(0), used = Math.min(L, C);
      ctx.globalAlpha = 0.55; ctx.fillStyle = c.c1; ctx.fillRect(x, p.Y(used), bw + 0.4, y0 - p.Y(used));
      if (L > C) { ctx.fillStyle = c.c2; ctx.fillRect(x, p.Y(L), bw + 0.4, p.Y(C) - p.Y(L)); }
      else { ctx.fillStyle = c.c4; ctx.fillRect(x, p.Y(C), bw + 0.4, p.Y(L) - p.Y(C)); }
    });
    ctx.globalAlpha = 1;
    p.hline(C, { color: c.ink, dash: [] });

    g.clear();
    const all = Array.from({ length: 121 }, (_, i) => { const x = (40 * i) / 120; return [x, cost(load, x, d)]; });
    const hi = Math.max(od * 1.4, cost(load, C, d) * 1.1), b = best(load, d);
    const q = g.plot({ x: [0, 40], y: [0, hi], xlabel: 'usage covered by the commitment ($/h)', ylabel: 'weekly bill ($)', yfmt: (v) => String(Math.round(v)) });
    q.hline(od, { label: 'all On-Demand' });
    q.line(all, { color: c.accent });
    q.points([[b, cost(load, b, d)]], { color: c.c3, r: 6 });
    q.points([[C, cost(load, C, d)]], { color: c.ink, r: 6 });
    g.text('cheapest', q.X(b), q.Y(cost(load, b, d)) + 22, { align: 'center', size: 12.5, color: c.ink2 });
    const used = load.reduce((a, L) => a + Math.min(L, C), 0), pct = 100 * (1 - cost(load, C, d) / od);
    save(`${pct.toFixed(1)}%`);
    util(C ? `${((100 * used) / (168 * C)).toFixed(0)}%` : 'n/a');
    cov(`${((100 * used) / od).toFixed(0)}%`);
    opt(`$${b.toFixed(1)}/h, in use ${((100 * load.filter((L) => L >= b).length) / 168).toFixed(0)}% of hours, saves ${(100 * (1 - cost(load, b, d) / od)).toFixed(1)}%`);
  });
}
