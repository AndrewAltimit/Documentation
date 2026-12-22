// Three-flavour neutrino oscillation, vacuum or constant-density matter, computed exactly:
// S = exp(-i H L) by scaling and squaring of the 3x3 Hermitian Hamiltonian. No two-flavour shortcuts.
// Parameters: PDG 2026 / NuFIT 6.1 normal-ordering values.
const TH12 = Math.asin(Math.sqrt(0.308)), TH13 = Math.asin(Math.sqrt(0.0222)), TH23 = Math.asin(Math.sqrt(0.533));
const D21 = 7.5e-5, D32 = 2.445e-3; // eV^2
const mul = (A, B) => { // complex 3x3 as flat [re, im] x 9
  const C = new Float64Array(18);
  for (let i = 0; i < 3; i++) for (let k = 0; k < 3; k++) { const ar = A[6 * i + 2 * k], ai = A[6 * i + 2 * k + 1]; for (let j = 0; j < 3; j++) { const br = B[6 * k + 2 * j], bi = B[6 * k + 2 * j + 1]; C[6 * i + 2 * j] += ar * br - ai * bi; C[6 * i + 2 * j + 1] += ar * bi + ai * br; } }
  return C;
};
function pmns(delta) { // rows e, mu, tau
  const [s12, c12, s13, c13, s23, c23] = [Math.sin(TH12), Math.cos(TH12), Math.sin(TH13), Math.cos(TH13), Math.sin(TH23), Math.cos(TH23)];
  const cd = Math.cos(delta), sd = Math.sin(delta);
  return [[[c12 * c13, 0], [s12 * c13, 0], [s13 * cd, -s13 * sd]],
    [[-s12 * c23 - c12 * s23 * s13 * cd, -c12 * s23 * s13 * sd], [c12 * c23 - s12 * s23 * s13 * cd, -s12 * s23 * s13 * sd], [s23 * c13, 0]],
    [[s12 * s23 - c12 * c23 * s13 * cd, -c12 * c23 * s13 * sd], [-c12 * s23 - s12 * c23 * s13 * cd, -s12 * c23 * s13 * sd], [c23 * c13, 0]]];
}
/** Probabilities from flavour `a` to e, mu, tau. E in GeV, L in km, rho in g/cm3 (Ye = 0.5). */
export function probs(a, E, L, { delta = 0, inverted = false, anti = false, rho = 0 }) {
  const U = pmns(anti ? -delta : delta), m = [0, D21, inverted ? D21 - D32 : D21 + D32];
  const f = (2 * 1.26693 * L) / E; // dm2 L / 2E in natural units
  const X = new Float64Array(18); // -i H L
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
    let re = 0, im = 0;
    for (let k = 0; k < 3; k++) { const [ar, ai] = U[i][k], [br, bi] = U[j][k]; re += m[k] * (ar * br + ai * bi); im += m[k] * (ai * br - ar * bi); }
    if (i === 0 && j === 0) re += (anti ? -1 : 1) * 1.52e-4 * 0.5 * rho * E; // A = 2 sqrt2 GF Ne E, eV^2
    X[6 * i + 2 * j] = im * f; X[6 * i + 2 * j + 1] = -re * f;
  }
  const norm = Math.max(...X.map(Math.abs)) * 3, n = Math.max(0, Math.ceil(Math.log2(norm / 0.25)));
  const Y = X.map((v) => v / 2 ** n), I = new Float64Array(18); I[0] = I[8] = I[16] = 1;
  let S = I;
  for (let k = 9; k >= 1; k--) { S = mul(Y, S).map((v) => v / k); S[0] += 1; S[8] += 1; S[16] += 1; }
  for (let k = 0; k < n; k++) S = mul(S, S);
  return [0, 1, 2].map((b) => S[6 * b + 2 * a] ** 2 + S[6 * b + 2 * a + 1] ** 2);
}
const EXPT = {
  t2k: { name: 'T2K / Hyper-K: 295 km', a: 1, L: 295, E: 0.6, range: [0.2, 3], rho: 2.6 },
  nova: { name: 'NOvA: 810 km', a: 1, L: 810, E: 2, range: [0.4, 6], rho: 2.84 },
  dune: { name: 'DUNE: 1285 km', a: 1, L: 1285, E: 2.5, range: [0.4, 10], rho: 2.85 },
  juno: { name: 'JUNO reactor: 52.5 km', a: 0, L: 52.5, E: 0.004, range: [0.0018, 0.009], rho: 2.6 },
};

export default function (lab) {
  const s = lab.canvas({ aspect: 0.46, minHeight: 300, maxHeight: 380, label: 'Oscillation probabilities against neutrino energy' });
  const expt = lab.select({ label: 'Experiment', options: Object.entries(EXPT).map(([k, v]) => [k, v.name]), value: 'dune', onChange: (v) => { anti.value = v === 'juno'; } });
  const delta = lab.slider({ label: 'CP phase δ', min: 0, max: 360, step: 5, value: 270, format: (v) => `${v}°` });
  const order = lab.select({ label: 'Mass ordering', options: [['n', 'normal'], ['i', 'inverted']], value: 'n' });
  const anti = lab.toggle({ label: 'Antineutrinos', value: false });
  const matter = lab.toggle({ label: 'Matter effect', value: true });
  const at = lab.readout('Probability of appearing as an electron neutrino'), surv = lab.readout('Survival');

  lab.draw(() => {
    const c = lab.colors, x = EXPT[expt.value], reactor = x.a === 0, unit = reactor ? 1000 : 1;
    const opt = { delta: (delta.value * Math.PI) / 180, inverted: order.value === 'i', anti: anti.value, rho: matter.value ? x.rho : 0 };
    s.clear();
    const [lo, hi] = x.range.map((v) => v * unit), N = Math.round(lab.clamp(s.w, 300, 600));
    const pts = Array.from({ length: N + 1 }, (_, i) => { const E = lo * (hi / lo) ** (i / N); return [E, probs(x.a, E / unit, x.L, opt)]; });
    const p = s.plot({ x: [lo, hi], y: [0, 1], log: 'x', xlabel: `neutrino energy (${reactor ? 'MeV' : 'GeV'})`, ylabel: `probability after ${x.L} km`, xticks: [0.2, 0.5, 1, 2, 3, 4, 5, 6, 8, 10].filter((t) => t >= lo && t <= hi) });
    [['c1', 0], ['c2', 1], ['c3', 2]].forEach(([k, i]) => p.line(pts.map(([E, P]) => [E, P[i]]), { color: c[k] }));
    p.vline(x.E * unit, { label: reactor ? 'peak of detected spectrum' : 'beam peak' });
    const P = probs(x.a, x.E, x.L, opt), pc = (v) => `${(100 * v).toFixed(1)}%`;
    at(reactor ? 'not applicable (starts as one)' : pc(P[0])); surv(pc(P[x.a]));
  });
  lab.legend([['c1', 'Found as electron neutrino'], ['c2', 'as muon neutrino'], ['c3', 'as tau neutrino']]);
}
