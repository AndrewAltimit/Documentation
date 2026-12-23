// Lossless 50-ohm line with a matched generator and a resistive load. The exact
// (d'Alembert) solution of the telegrapher's equations is an incident wave f and its
// echo scaled by G = (R - Z0)/(R + Z0):
//   V = f(t - x/v) + G f(t - (2L - x)/v),   Z0 I = f(t - x/v) - G f(t - (2L - x)/v).
const Z0 = 50, L = 10, VEL = 0.2; // ohm, m, m/ns
const LAMBDA = 5; // m, for the sine drive

export default function (lab) {
  const s = lab.canvas({ aspect: 0.42, minHeight: 260, maxHeight: 340, label: 'Voltage and current along a transmission line with a load at the right-hand end' });
  let t = 34;
  const restart = () => { t = drive.value === 'pulse' ? 0 : 200; };
  const drive = lab.select({ label: 'Drive', options: [['pulse', 'Single pulse'], ['sine', 'Steady 40 MHz sine']], onChange: restart });
  const kind = lab.select({ label: 'Load', options: [['short', 'Short circuit'], ['open', 'Open circuit'], ['r', 'Resistor']], value: 'r', onChange: restart });
  const load = lab.slider({ label: 'Resistor (log scale)', min: 0, max: 4, step: 0.01, value: 1.1, format: (v) => `${lab.fmt(10 ** v, 2)} Ω`, onInput: () => { kind.value = 'r'; } });
  lab.legend([['c2', 'Voltage'], ['c1', 'Current × 50 Ω']]);
  const oG = lab.readout('Reflection coefficient Γ'), oP = lab.readout('Power reflected'), oS = lab.readout('Standing-wave ratio'), oT = lab.readout('Time');

  lab.draw(() => {
    const c = lab.colors, ctx = s.clear();
    const R = kind.value === 'short' ? 0 : kind.value === 'open' ? Infinity : 10 ** load.value;
    const G = R === Infinity ? 1 : (R - Z0) / (R + Z0);
    const pulse = drive.value === 'pulse';
    const f = pulse ? (u) => Math.exp(-(((u - 9) / 3.4) ** 2)) : (u) => Math.sin((2 * Math.PI * VEL * u) / LAMBDA);
    const p = s.plot({ x: [0, L], y: [-2.2, 2.2], yticks: [-2, -1, 0, 1, 2], xlabel: 'position along the line (m)', ylabel: 'volts, for a 1 V incident wave' });
    const inc = (x) => f(t - x / VEL), ref = (x) => G * f(t - (2 * L - x) / VEL);
    if (!pulse) {
      const k = (2 * Math.PI) / LAMBDA, env = (x) => Math.sqrt(1 + G * G + 2 * G * Math.cos(2 * k * (L - x)));
      p.line(env, { color: c.c2, width: 1.3, dash: [5, 5] }); p.line((x) => -env(x), { color: c.c2, width: 1.3, dash: [5, 5] });
    }
    p.line((x) => inc(x) - ref(x), { color: c.c1, width: 2.2 });
    p.line((x) => inc(x) + ref(x), { color: c.c2, width: 2.8 });
    ctx.fillStyle = c.accent; ctx.fillRect(p.X(L) - 2, p.box.y, 5, p.box.h);
    s.text(R === 0 ? 'short' : R === Infinity ? 'open' : `${lab.fmt(R, 2)} Ω load`, p.X(L) - 9, p.box.y + 14, { align: 'right', weight: 600 });
    const g = Math.abs(G);
    oG((Math.abs(G) < 0.005 ? '0.00' : G.toFixed(2)).replace('-', '−')); oP(`${(100 * G * G).toFixed(0)}%`);
    oS(g > 0.9999 ? '∞' : ((1 + g) / (1 - g)).toFixed(2)); oT(pulse ? `${t.toFixed(0)} ns` : 'steady state');
  });
  lab.loop((dt) => { t += dt * (drive.value === 'pulse' ? 26 : 9); if (drive.value === 'pulse' && t > 118) t = 0; });
  lab.button('Restart', restart);
}
