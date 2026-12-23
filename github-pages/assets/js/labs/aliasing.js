// Sampling a cosine of frequency f at rate fs. The samples are identical to those of a
// cosine at f - fs*round(f/fs), which is what ideal (sinc) reconstruction returns.
const PHASE = 0.7, SPAN = 1; // seconds shown

export default function (lab) {
  const s = lab.canvas({ aspect: 0.36, minHeight: 230, maxHeight: 320, label: 'Input cosine, its samples, and the reconstructed cosine' });
  const g = lab.canvas({ aspect: 0.3, minHeight: 220, maxHeight: 270, drag: true, label: 'Folding diagram: reconstructed frequency against input frequency' });
  const f = lab.slider({ label: 'Input frequency', min: 0.5, max: 40, step: 0.1, value: 17, format: (v) => `${v.toFixed(1)} Hz` });
  const fs = lab.slider({ label: 'Sample rate', min: 5, max: 60, step: 1, value: 20, format: (v) => `${v} Hz` });
  const lp = lab.toggle({ label: 'Ideal anti-aliasing filter' });
  lab.legend([['c2', 'Input'], ['c1', 'Reconstruction from the samples']]);
  const heard = lab.readout('Reconstructed as');
  const per = lab.readout('Samples per input cycle');
  const verdict = lab.readout('Verdict');
  let q;
  const pick = (px) => { f.value = lab.clamp(q.invX(px), 0.5, 40); };
  g.pointer({ sideways: true, onDown: pick, onMove: pick });

  lab.draw(() => {
    const c = lab.colors, F = f.value, S = fs.value, nyq = S / 2;
    const signed = F - S * Math.round(F / S), out = Math.abs(signed);
    const edge = Math.abs(F - nyq) < 1e-6, bad = F > nyq + 1e-6;
    const gain = lp.value && F >= nyq - 1e-6 ? 0 : 1;
    // At exactly fs/2 only the cosine part cos(PHASE) survives sampling.
    const recon = (t) => gain * (edge ? Math.cos(PHASE) * Math.cos(2 * Math.PI * F * t) : Math.cos(2 * Math.PI * signed * t + PHASE));
    const input = (t) => Math.cos(2 * Math.PI * F * t + PHASE);

    s.clear();
    const p = s.plot({ x: [0, SPAN], y: [-1.25, 1.25], xlabel: 'time (s)', ylabel: 'amplitude', yticks: [-1, 0, 1] });
    const n = 1600, trace = (fn) => Array.from({ length: n + 1 }, (_, i) => [(i / n) * SPAN, fn((i / n) * SPAN)]);
    p.line(trace(input), { color: c.c2, width: 1.4 });
    p.line(trace(recon), { color: c.c1, width: 2.6 });
    p.points(Array.from({ length: Math.floor(SPAN * S + 1e-9) + 1 }, (_, i) => [i / S, gain * input(i / S)]), { color: c.ink, r: 4.5 });

    g.clear();
    q = g.plot({ x: [0, 40], y: [0, 32], xlabel: 'input frequency (Hz): drag to change', ylabel: 'reconstructed frequency (Hz)', yticks: 4 });
    q.area([[0, 32], [nyq, 32]], { color: c.c1, alpha: 0.1 });
    q.line([[0, 0], [32, 32]], { color: c.ink3, width: 1.3, dash: [3, 5] });
    const cut = lp.value ? nyq : 40;
    const fold = (x) => Math.abs(x - S * Math.round(x / S));
    q.line(Array.from({ length: 1601 }, (_, i) => (i / 1600) * 40).filter((x) => x <= cut).map((x) => [x, fold(x)]), { color: c.c1 });
    q.vline(nyq, { label: `Nyquist ${lab.fmt(nyq)} Hz` });
    if (gain) { q.line([[F, 0], [F, out]], { color: c.c2, width: 1.6 }); q.points([[F, out]], { color: c.accent, r: 7 }); } else q.points([[F, 0]], { color: c.ink3, r: 7 });

    heard(gain ? `${out.toFixed(1)} Hz` : 'silence');
    per((S / F).toFixed(2));
    verdict(!gain ? 'removed before sampling' : edge ? 'exactly at Nyquist: ambiguous' : bad ? (signed < 0 ? 'aliased, phase reversed' : 'aliased') : 'recovered');
  });
}
