// Layer offload as in llama.cpp: whole layers, with their KV cache, sit on the GPU until
// it is full; the rest run from system RAM. Decoding one token reads every weight and the
// whole cache once, so time = bytes_gpu / BW_gpu + bytes_cpu / BW_cpu. This is an upper bound
// on speed: compute, transfers and overhead are left out. Memory bandwidths are vendor figures.
const GB = 1e9, RESERVE = 1.5;                 // GB kept back for buffers and the desktop
// Parameters (billions), layers, KV heads x head dimension.
const MODELS = {
  l8: { name: 'Llama 3.1 8B', n: 8.03, L: 32, kv: 8 * 128 },
  q32: { name: 'Qwen3 32B', n: 32.8, L: 64, kv: 8 * 128 },
  l70: { name: 'Llama 3.3 70B', n: 70.6, L: 80, kv: 8 * 128 },
};
const GPUS = {
  a: { name: 'RTX 4070, 12 GB', gb: 12, bw: 504 },
  b: { name: 'RTX 4090, 24 GB', gb: 24, bw: 1008 },
  c: { name: 'RTX 5090, 32 GB', gb: 32, bw: 1792 },
};
const CPU_BW = 96;                             // dual-channel DDR5-6000, GB/s
// Average bits per weight measured by llama.cpp for Llama 3.1 8B.
const QUANTS = { F16: 16, Q8_0: 8.5, Q5_K_M: 5.7, Q4_K_M: 4.89, IQ3_XS: 3.5, IQ2_XS: 2.59 };
const names = (o) => Object.entries(o).map(([k, v]) => [k, v.name]);

export default function (lab) {
  const [a, b] = lab.row(2);
  const mem = lab.canvas({ parent: a, height: 300, label: 'Weights and KV cache split between GPU memory and system memory' });
  const plot = lab.canvas({ parent: b, height: 300, label: 'Upper bound on tokens per second against the share of layers on the GPU' });
  const model = lab.select({ label: 'Model', options: names(MODELS), value: 'q32' });
  const gpu = lab.select({ label: 'GPU', options: names(GPUS), value: 'b' });
  const quant = lab.select({ label: 'Quantization', options: Object.entries(QUANTS).map(([k, v]) => [k, `${k} (${v} bits)`]), value: 'Q5_K_M' });
  const ctx = lab.slider({ label: 'Context (tokens)', min: 11, max: 17, step: 1, value: 13, format: (v) => `${2 ** (v - 10)}K` });
  lab.legend([['c1', 'Weights'], ['c2', 'KV cache (16-bit)']]);
  const rLay = lab.readout('Layers on GPU');
  const rTps = lab.readout('At most');
  const rWhy = lab.readout('Time spent waiting for system RAM');

  lab.draw(() => {
    const c = lab.colors, m = MODELS[model.value], g = GPUS[gpu.value];
    const wl = (m.n * QUANTS[quant.value]) / 8 / m.L;                            // GB per layer
    const kl = (2 * m.kv * 2 * 2 ** ctx.value) / GB;                             // GB per layer
    const time = (k) => (k * (wl + kl)) / g.bw + ((m.L - k) * (wl + kl)) / CPU_BW;
    const on = Math.min(m.L, Math.max(0, Math.floor((g.gb - RESERVE) / (wl + kl))));

    const x = mem.clear();
    const need = m.L * (wl + kl);
    const top = Math.max(g.gb, (m.L - on) * (wl + kl), 8) * 1.08;
    const H = mem.h - 60, Y = (v) => 24 + H * (1 - v / top), W = Math.min(110, mem.w * 0.32);
    [[mem.w * 0.27, on, 'GPU'], [mem.w * 0.73, m.L - on, 'System RAM']].forEach(([cx, k, name], i) => {
      const l = cx - W / 2;
      x.fillStyle = c.c1; x.fillRect(l, Y(k * wl), W, Y(0) - Y(k * wl));
      x.fillStyle = c.c2; x.fillRect(l, Y(k * (wl + kl)), W, Y(k * wl) - Y(k * (wl + kl)));
      x.strokeStyle = c.ink2; x.lineWidth = 1.5;
      if (i === 0) x.strokeRect(l - 3, Y(g.gb), W + 6, Y(0) - Y(g.gb));
      else { x.beginPath(); x.moveTo(l - 3, Y(0)); x.lineTo(l + W + 3, Y(0)); x.stroke(); }
      mem.text(name, cx, Y(0) + 18, { align: 'center', weight: 600 });
      mem.text(`${(k * (wl + kl)).toFixed(1)} GB`, cx, Y(0) + 34, { align: 'center', color: c.ink2, size: 13 });
    });
    mem.text(`${g.gb} GB card, ${need.toFixed(1)} GB needed`, 4, 14, { color: c.ink2, size: 13 });

    plot.clear();
    const best = 1 / time(m.L);
    const p = plot.plot({ x: [0, 100], y: [0, best * 1.12], xlabel: 'layers on the GPU (%)', ylabel: 'tokens per second (upper bound)', xticks: 5 });
    p.line((s) => 1 / time((s / 100) * m.L), { color: c.c1, width: 2.5 });
    p.points([[(100 * on) / m.L, 1 / time(on)]], { color: c.accent, r: 6 });

    const t = 1 / time(on), wait = ((m.L - on) * (wl + kl)) / CPU_BW / time(on);
    rLay(`${on} of ${m.L}`);
    rTps(`${t < 10 ? t.toFixed(1) : Math.round(t)} tokens/s`);
    rWhy(`${Math.round(100 * wait)}%`);
  });
}
