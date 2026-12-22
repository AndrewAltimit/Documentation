// A collider detector seen along the beam. Tracks are exact circles of radius R = pT / (0.3 B) in a
// uniform solenoid field (energy loss in the thin tracker is neglected), and the field outside the
// coil is taken as reversed at 40% strength for the return yoke. dE/dx uses the restricted Bethe
// formula (PDG eq. 34.8, Tcut = 10 keV) in argon gas with the Sternheimer density correction.
const ME = 0.51099895, K = 0.307075;
const AR = { ZA: 0.45059, I: 188e-6, C: 11.948, a: 0.19714, m: 2.9618, x0: 1.7635, x1: 4.4855 };
const TCUT = 0.01; // MeV
const KIND = {
  e: { name: 'electron', sym: 'e', m: 0.000511, c: 'c1' }, mu: { name: 'muon', sym: 'μ', m: 0.10566, c: 'c2' },
  pi: { name: 'pion', sym: 'π', m: 0.13957, c: 'c3' }, K: { name: 'kaon', sym: 'K', m: 0.49368, c: 'c5' },
  p: { name: 'proton', sym: 'p', m: 0.93827, c: 'c7' }, g: { name: 'photon', sym: 'γ', m: 0 },
};
const CHARGED = ['e', 'mu', 'pi', 'K', 'p'];
const R = { track: 1.1, ecal: 1.4, hcal: 2.1, coil: 2.4, muon: 3.7 }; // outer radii, metres

export function dedx(p, m) { // MeV cm2/g; p and m in GeV
  const bg = p / m, b2 = (bg * bg) / (1 + bg * bg), g = Math.sqrt(1 + bg * bg), r = ME / (m * 1000);
  const tmax = (2 * ME * bg * bg) / (1 + 2 * g * r + r * r), cut = Math.min(TCUT, tmax);
  const x = Math.log10(bg);
  const d = x >= AR.x1 ? 2 * Math.LN10 * x - AR.C : x >= AR.x0 ? 2 * Math.LN10 * x - AR.C + AR.a * (AR.x1 - x) ** AR.m : 0;
  return ((K * AR.ZA) / b2) * (0.5 * Math.log((2 * ME * bg * bg * cut) / (AR.I * AR.I)) - (b2 / 2) * (1 + cut / tmax) - d / 2);
}

export default function (lab) {
  let truth = 'K', sign = 1, hidden = false, noise = 0, seed = 7;
  const [left, right] = lab.row(2);
  const s = lab.canvas({ parent: left, aspect: 1, minHeight: 300, maxHeight: 420, label: 'Cross-section of a cylindrical detector with one particle track' });
  const g = lab.canvas({ parent: right, aspect: 1, minHeight: 300, maxHeight: 420, label: 'Ionisation energy loss against momentum, with a band for each particle type and the measured point' });
  const kind = lab.select({ label: 'Particle', options: [...Object.entries(KIND).map(([k, v]) => [k, v.name]), ['?', 'mystery']], value: 'K', onChange: (v) => (v === '?' ? mystery() : fresh(v)) });
  const mom = lab.slider({ label: 'Momentum', min: -1, max: 1.3, step: 0.01, value: Math.log10(0.6), format: (v) => (hidden ? 'hidden' : `${(10 ** v).toPrecision(2)} GeV/c`), onInput: () => { if (hidden) fresh(truth); } });
  const field = lab.slider({ label: 'Magnetic field', min: 0.2, max: 4, step: 0.1, value: 1, format: (v) => `${v.toFixed(1)} T` });
  lab.button('Mystery particle', mystery, { primary: true });
  const show = lab.button('Reveal', () => { hidden = false; kind.value = truth; mom.value = mom.value; });
  const rad = lab.readout('Radius'), pm = lab.readout('0.3 × B × R'), loss = lab.readout('dE/dx'), id = lab.readout('Particle');

  function fresh(k) { truth = k; hidden = false; noise = 0; sign = k === 'e' ? -1 : 1; kind.value = k; mom.value = mom.value; }
  function mystery() {
    const r = lab.rng((seed += 101)); r();
    truth = CHARGED[Math.floor(r() * 5)]; sign = r() < 0.5 ? -1 : 1; hidden = true;
    noise = (r() + r() + r() - 1.5) * 0.09; // about 4.5% resolution on dE/dx
    mom.value = Math.log10(0.2) + r() * (Math.log10(12) - Math.log10(0.2));
    kind.value = '?';
  }

  // Step along the arc; returns the path and the radius where the particle stops.
  function path(p, B, q, stop, depth) {
    const pts = [[0, 0]]; let x = 0, y = 0, a = -0.6, len = 0, deep = 0;
    const h = 0.01;
    while (len < 14) {
      const r = Math.hypot(x, y), b = r < R.coil ? B : -0.4 * B, k = (q * 0.3 * b) / p;
      a += (k * h) / 2; x += h * Math.cos(a); y += h * Math.sin(a); a += (k * h) / 2; len += h;
      pts.push([x, y]);
      const now = Math.hypot(x, y);
      if (now >= R.track) deep += h;
      if (now >= stop || deep > depth || (deep && now < R.track)) break; // absorbed in the calorimeters
      if (len > 0.5 && Math.hypot(x, y) < 0.02) break; // closed a full circle
    }
    return pts;
  }

  lab.draw(() => {
    const c = lab.colors, k = KIND[truth], p = 10 ** mom.value, B = field.value, photon = truth === 'g';
    const ctx = s.clear(), S = Math.min(s.w, s.h) / 2 / (R.muon + 0.05), cx = s.w / 2, cy = s.h / 2;
    const ring = (ro, ri, fill) => { ctx.beginPath(); ctx.arc(cx, cy, ro * S, 0, 2 * Math.PI); ctx.arc(cx, cy, ri * S, 0, 2 * Math.PI, true); ctx.fillStyle = fill; ctx.fill(); };
    ring(R.muon, R.coil, lab.mix(c.bg, c.c2, 0.1)); ring(R.coil, R.hcal, lab.mix(c.bg, c.ink, 0.3));
    ring(R.hcal, R.ecal, lab.mix(c.bg, c.c4, 0.25)); ring(R.ecal, R.track, lab.mix(c.bg, c.c1, 0.22));
    ctx.strokeStyle = c.line; ctx.lineWidth = 1;
    for (let r = 0.2; r < R.track; r += 0.2) { ctx.beginPath(); ctx.arc(cx, cy, r * S, 0, 7); ctx.stroke(); }
    [['muon chambers', 3.35], ['HCAL', 1.8], ['ECAL', 1.22], ['tracker', 0.8]].forEach(([t, r]) => s.text(t, cx, cy + r * S, { size: 12, color: c.ink2, align: 'center', base: 'middle' }));

    const stop = photon || truth === 'e' ? 1.25 : truth === 'mu' ? (p < 3 ? 1.75 : R.muon) : 1.75;
    const col = hidden ? c.ink : photon ? c.ink2 : c[k.c];
    const pts = photon ? [[0, 0], [1.25 * Math.cos(-0.6), 1.25 * Math.sin(-0.6)]] : path(p, B, -sign, stop, truth === 'mu' ? (p < 3 ? 0.2 + 0.4 * p : 9) : 0.75);
    ctx.strokeStyle = col; ctx.lineWidth = 2.5; ctx.setLineDash(photon ? [5, 6] : []);
    ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(cx + x * S, cy + y * S) : ctx.moveTo(cx, cy))); ctx.stroke(); ctx.setLineDash([]);
    if (!photon) { // hits where the track crosses each tracker layer
      let last = 0;
      pts.forEach(([x, y]) => { const r = Math.hypot(x, y); if (r <= R.track && Math.floor(r / 0.2 + 1e-6) !== Math.floor(last / 0.2 + 1e-6)) s.dot(cx + x * S, cy + y * S, 3.5, col); last = r; });
    }
    const [ex, ey] = pts[pts.length - 1], er = Math.hypot(ex, ey), reach = er >= R.track;
    if (reach && truth !== 'mu') { // shower: a fan of secondaries starting at the end point
      const r = lab.rng(5), wide = truth === 'e' || photon ? 0.16 : 0.34, [px, py] = pts[Math.max(0, pts.length - 4)];
      const a0 = Math.atan2(ey - py, ex - px); ctx.lineWidth = 1.4; ctx.strokeStyle = col;
      for (let i = 0; i < 16; i++) { const a = a0 + (r() - 0.5) * 1.6, l = wide * (0.4 + 0.6 * r()) * S; ctx.beginPath(); ctx.moveTo(cx + ex * S, cy + ey * S); ctx.lineTo(cx + ex * S + l * Math.cos(a), cy + ey * S + l * Math.sin(a)); ctx.stroke(); }
    }
    s.dot(cx, cy, 4, c.ink, false);
    s.text(`B = ${B.toFixed(1)} T`, 4, 14, { size: 12, color: c.ink2 });

    g.clear();
    const q = g.plot({ x: [0.1, 20], y: [0.8, 5], log: 'x', xlabel: 'momentum (GeV/c)', ylabel: 'dE/dx in argon gas (MeV cm²/g)', xticks: [0.1, 0.3, 1, 3, 10] });
    CHARGED.forEach((t) => q.line((x) => dedx(x, KIND[t].m), { color: c[KIND[t].c], width: 2 }));
    [['p', 0.62], ['K', 0.33], ['pi', 0.115], ['mu', 0.107], ['e', 4]].forEach(([t, x], i) => { const y = dedx(x, KIND[t].m); g.text(KIND[t].sym, q.X(x) + (i === 3 ? -2 : 7), i === 4 ? q.Y(y) - 8 : q.Y(y) - 2 + (i === 3 ? 24 : 0), { color: c[KIND[t].c], size: 14, weight: 650 }); });
    const meas = photon ? 0 : dedx(p, k.m) * (1 + noise);
    if (!photon) { q.vline(p, { color: c.ink3 }); q.points([[p, Math.min(meas, 4.95)]], { color: hidden ? c.ink : c[k.c], r: 6 }); }

    const rho = p / (0.3 * B);
    show.disabled = !hidden;
    rad(photon ? 'straight, no track' : `${rho.toPrecision(3)} m`);
    pm(photon ? 'none' : `${(0.3 * B * rho).toPrecision(3)} GeV/c`);
    loss(photon ? 'none' : meas.toFixed(2));
    id(hidden ? `? (${reach ? (truth === 'mu' && p >= 3 ? 'reaches muon chambers' : truth === 'e' ? 'stops in ECAL' : 'stops in HCAL') : 'curls up in tracker'})` : photon ? 'photon' : truth === 'p' && sign < 0 ? 'antiproton' : truth === 'e' ? (sign > 0 ? 'positron' : 'electron') : `${k.name}, charge ${sign > 0 ? '+' : '−'}`);
  });
}
