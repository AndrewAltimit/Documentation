// Subtractive synthesis: a harmonically rich source, a biquad low-pass and an ADSR gain.
// The curves are computed from the RBJ low-pass that Web Audio's BiquadFilterNode uses;
// sound is created only when Play is pressed.
const F0 = 110, FS = 48000, DECAY = 0.15, SUSTAIN = 0.6, HOLD = 0.7;

/** |H(f)| of the RBJ cookbook low-pass, linear Q. */
export function lowpass(f, fc, q, fs = FS) {
  const w0 = (2 * Math.PI * fc) / fs, cos = Math.cos(w0), alpha = Math.sin(w0) / (2 * q), w = (2 * Math.PI * f) / fs;
  const mag = (b0, b1, b2) => Math.hypot(b0 + b1 * Math.cos(w) + b2 * Math.cos(2 * w), b1 * Math.sin(w) + b2 * Math.sin(2 * w));
  return mag((1 - cos) / 2, 1 - cos, (1 - cos) / 2) / mag(1 + alpha, -2 * cos, 1 - alpha);
}
const dB = (x) => 20 * Math.log10(Math.max(x, 1e-9));

export default function (lab) {
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 0.72, minHeight: 270, maxHeight: 340, label: 'Spectrum of the source before and after the low-pass filter' });
  const g = lab.canvas({ parent: right, aspect: 0.72, minHeight: 270, maxHeight: 340, label: 'Amplitude envelope against time' });
  const source = lab.select({ label: 'Source', options: [['sawtooth', 'Sawtooth, 110 Hz'], ['square', 'Square, 110 Hz'], ['noise', 'White noise']], value: 'sawtooth' });
  const cut = lab.slider({ label: 'Cutoff', min: Math.log10(80), max: Math.log10(18000), step: 0.005, value: Math.log10(1000), format: (v) => (v >= 3 ? `${(10 ** v / 1000).toFixed(1)} kHz` : `${Math.round(10 ** v)} Hz`), onInput: live });
  const res = lab.slider({ label: 'Resonance Q', min: 0.5, max: 12, step: 0.1, value: 2, format: (v) => v.toFixed(1), onInput: live });
  const att = lab.slider({ label: 'Attack', min: 0.002, max: 0.6, step: 0.002, value: 0.02, format: (v) => `${Math.round(v * 1000)} ms` });
  const rel = lab.slider({ label: 'Release', min: 0.02, max: 1.2, step: 0.01, value: 0.4, format: (v) => `${Math.round(v * 1000)} ms` });
  const peak = lab.readout('Gain at cutoff');
  const oct = lab.readout('Gain two octaves up');
  lab.legend([['ink3', 'Source'], ['c1', 'After the filter'], ['c2', 'Filter response']]);
  let audio = null, voice = null;

  function live() { if (voice) { voice.filter.frequency.setTargetAtTime(10 ** cut.value, audio.currentTime, 0.01); voice.filter.Q.setTargetAtTime(dB(res.value), audio.currentTime, 0.01); } }
  function stop() { if (!voice) return; const v = voice; voice = null; v.amp.gain.cancelScheduledValues(audio.currentTime); v.amp.gain.setTargetAtTime(0, audio.currentTime, 0.01); v.src.stop(audio.currentTime + 0.08); }

  function play() {
    audio ||= new AudioContext();
    audio.resume();
    stop();
    let src;
    if (source.value === 'noise') {
      const buf = audio.createBuffer(1, audio.sampleRate * 2, audio.sampleRate), d = buf.getChannelData(0);
      for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
      src = new AudioBufferSourceNode(audio, { buffer: buf, loop: true });
    } else src = new OscillatorNode(audio, { type: source.value, frequency: F0 });
    // Web Audio takes the low-pass Q in decibels.
    const filter = new BiquadFilterNode(audio, { type: 'lowpass', frequency: 10 ** cut.value, Q: dB(res.value) });
    const amp = new GainNode(audio, { gain: 0 }), out = new GainNode(audio, { gain: 0.16 }), limit = new DynamicsCompressorNode(audio, { threshold: -12, ratio: 20, knee: 0 });
    src.connect(filter).connect(amp).connect(out).connect(limit).connect(audio.destination);
    const t0 = audio.currentTime + 0.02, a = att.value, r = rel.value, held = t0 + a + DECAY + HOLD;
    amp.gain.setValueAtTime(0, t0);
    amp.gain.linearRampToValueAtTime(1, t0 + a);
    amp.gain.linearRampToValueAtTime(SUSTAIN, t0 + a + DECAY);
    amp.gain.setValueAtTime(SUSTAIN, held);
    amp.gain.linearRampToValueAtTime(0, held + r);
    src.start(t0); src.stop(held + r + 0.05);
    const v = { src, filter, amp, t0 };
    voice = v;
    src.onended = () => { if (voice === v) voice = null; lab.redraw(); };
    const tick = () => { if (voice === v) { lab.redraw(); requestAnimationFrame(tick); } };
    tick();
  }
  lab.button('Play note', play, { primary: true });
  lab.button('Stop', stop);

  const level = (n) => (source.value === 'square' && n % 2 === 0 ? 0 : 1 / n);    // harmonic amplitudes, fundamental = 1
  lab.draw(() => {
    const c = lab.colors, fc = 10 ** cut.value, q = res.value, H = (f) => lowpass(f, fc, q);
    const ctx = s.clear();
    const p = s.plot({ x: [50, 20000], y: [-60, 30], log: 'x', xlabel: 'frequency (Hz)', ylabel: 'level (dB)', yticks: [-60, -40, -20, 0, 20], xticks: [100, 1000, 10000], xfmt: (v) => (v >= 1000 ? `${v / 1000}k` : v) });
    const floor = p.box.y + p.box.h;
    const stem = (f, a, color, w) => { const y = p.Y(Math.max(dB(a), -60)); if (y >= floor) return; ctx.strokeStyle = color; ctx.lineWidth = w; ctx.lineCap = 'butt'; ctx.beginPath(); ctx.moveTo(p.X(f), floor); ctx.lineTo(p.X(f), y); ctx.stroke(); };
    if (source.value === 'noise') {
      p.line(() => -12, { color: c.ink3, width: 1.5 });
      p.area((f) => dB(H(f)) - 12, { color: c.c1, alpha: 0.35, baseline: -60 });
      p.line((f) => dB(H(f)) - 12, { color: c.c1 });
    } else {
      for (let n = 1; n * F0 < 20000; n++) { const a = level(n); if (a) stem(n * F0, a, c.ink3, n < 12 ? 5 : 2); }
      for (let n = 1; n * F0 < 20000; n++) { const a = level(n) * H(n * F0); if (a) stem(n * F0, a, c.c1, n < 12 ? 2.6 : 1.2); }
    }
    p.line((f) => dB(H(f)), { color: c.c2 });
    p.vline(fc, { label: 'cutoff' });
    peak(`${dB(H(fc)).toFixed(1)} dB`.replace('-', '−'));
    oct(4 * fc < FS / 2 ? `${dB(H(4 * fc)).toFixed(0)} dB`.replace('-', '−') : 'beyond 24 kHz');

    g.clear();
    const a = att.value, r = rel.value, end = a + DECAY + HOLD + r;
    const e = g.plot({ x: [0, 2.7], y: [0, 1.1], xlabel: 'time (s)', ylabel: 'envelope gain', yticks: [0, 0.2, 0.4, 0.6, 0.8, 1] });
    const env = [[0, 0], [a, 1], [a + DECAY, SUSTAIN], [end - r, SUSTAIN], [end, 0]];
    e.area(env, { color: c.c3 }); e.line(env, { color: c.c3 });
    g.text('sustain', e.X(a + DECAY + HOLD / 2), e.Y(SUSTAIN) - 8, { align: 'center', color: c.ink2 });
    if (voice) e.vline(lab.clamp(audio.currentTime - voice.t0, 0, 2.7), { color: c.ink, dash: [] });
  });
}
