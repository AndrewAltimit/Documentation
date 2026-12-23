---
layout: docs
title: "Particle Physics & Detectors"
description: "How elementary particles are produced, identified and measured, and what the experiments say as of December 2026."
permalink: /docs/physics/nuclear-and-particle/particle.html
---

No one has seen a Higgs boson. It decays in about $10^{-22}$ s, and what a detector records is a few electrons, muons, photons or sprays of hadrons that carried away its energy. This page explains how to get from those traces back to the particle: what the particles are, how accelerators make them, how each layer of a detector responds, and how a peak in a histogram becomes a discovery. It ends with neutrinos, the Higgs, and the measurements that currently disagree with expectation.

The Lagrangian behind all of this is on [Gauge theory and the Standard Model](../gauge-and-standard-model.html). Here $c = 1$, so masses and momenta are in GeV.

## The particles

<figure class="fig fig--wide">
<svg viewBox="0 0 720 380" role="img" aria-label="Table of the Standard Model particles: six quarks and six leptons in three generations, gluon, photon, Z and W bosons, and the Higgs, with masses and charges">
<text class="t2" x="156" y="20" text-anchor="middle">1st generation</text>
<rect class="w1" x="96" y="30" width="120" height="78" rx="6"/>
<text class="ti" x="110" y="72"><tspan font-size="30">u</tspan></text>
<text class="tm" x="206" y="50" text-anchor="end">+2/3</text>
<text class="t2" x="110" y="96">up</text>
<text class="t2" x="206" y="72" text-anchor="end">2.16 MeV</text>
<rect class="w1" x="96" y="116" width="120" height="78" rx="6"/>
<text class="ti" x="110" y="158"><tspan font-size="30">d</tspan></text>
<text class="tm" x="206" y="136" text-anchor="end">−1/3</text>
<text class="t2" x="110" y="182">down</text>
<text class="t2" x="206" y="158" text-anchor="end">4.70 MeV</text>
<rect class="w3" x="96" y="202" width="120" height="78" rx="6"/>
<text class="ti" x="110" y="244"><tspan font-size="30">e</tspan></text>
<text class="tm" x="206" y="222" text-anchor="end">−1</text>
<text class="t2" x="110" y="268">electron</text>
<text class="t2" x="206" y="244" text-anchor="end">0.511 MeV</text>
<rect class="w3" x="96" y="288" width="120" height="78" rx="6"/>
<text class="ti" x="110" y="330"><tspan font-size="30">ν</tspan><tspan dy="5" font-size="14">e</tspan></text>
<text class="tm" x="206" y="308" text-anchor="end">0</text>
<text class="t2" x="110" y="354">e neutrino</text>
<text class="t2" x="206" y="330" text-anchor="end">&lt; 0.45 eV</text>
<text class="t2" x="284" y="20" text-anchor="middle">2nd</text>
<rect class="w1" x="224" y="30" width="120" height="78" rx="6"/>
<text class="ti" x="238" y="72"><tspan font-size="30">c</tspan></text>
<text class="tm" x="334" y="50" text-anchor="end">+2/3</text>
<text class="t2" x="238" y="96">charm</text>
<text class="t2" x="334" y="72" text-anchor="end">1.273 GeV</text>
<rect class="w1" x="224" y="116" width="120" height="78" rx="6"/>
<text class="ti" x="238" y="158"><tspan font-size="30">s</tspan></text>
<text class="tm" x="334" y="136" text-anchor="end">−1/3</text>
<text class="t2" x="238" y="182">strange</text>
<text class="t2" x="334" y="158" text-anchor="end">92.9 MeV</text>
<rect class="w3" x="224" y="202" width="120" height="78" rx="6"/>
<text class="ti" x="238" y="244"><tspan font-size="30">μ</tspan></text>
<text class="tm" x="334" y="222" text-anchor="end">−1</text>
<text class="t2" x="238" y="268">muon</text>
<text class="t2" x="334" y="244" text-anchor="end">105.66 MeV</text>
<rect class="w3" x="224" y="288" width="120" height="78" rx="6"/>
<text class="ti" x="238" y="330"><tspan font-size="30">ν</tspan><tspan dy="5" font-size="14">μ</tspan></text>
<text class="tm" x="334" y="308" text-anchor="end">0</text>
<text class="t2" x="238" y="354">μ neutrino</text>
<text class="t2" x="334" y="330" text-anchor="end">&lt; 0.45 eV</text>
<text class="t2" x="412" y="20" text-anchor="middle">3rd</text>
<rect class="w1" x="352" y="30" width="120" height="78" rx="6"/>
<text class="ti" x="366" y="72"><tspan font-size="30">t</tspan></text>
<text class="tm" x="462" y="50" text-anchor="end">+2/3</text>
<text class="t2" x="366" y="96">top</text>
<text class="t2" x="462" y="72" text-anchor="end">172.6 GeV</text>
<rect class="w1" x="352" y="116" width="120" height="78" rx="6"/>
<text class="ti" x="366" y="158"><tspan font-size="30">b</tspan></text>
<text class="tm" x="462" y="136" text-anchor="end">−1/3</text>
<text class="t2" x="366" y="182">bottom</text>
<text class="t2" x="462" y="158" text-anchor="end">4.186 GeV</text>
<rect class="w3" x="352" y="202" width="120" height="78" rx="6"/>
<text class="ti" x="366" y="244"><tspan font-size="30">τ</tspan></text>
<text class="tm" x="462" y="222" text-anchor="end">−1</text>
<text class="t2" x="366" y="268">tau</text>
<text class="t2" x="462" y="244" text-anchor="end">1.7769 GeV</text>
<rect class="w3" x="352" y="288" width="120" height="78" rx="6"/>
<text class="ti" x="366" y="330"><tspan font-size="30">ν</tspan><tspan dy="5" font-size="14">τ</tspan></text>
<text class="tm" x="462" y="308" text-anchor="end">0</text>
<text class="t2" x="366" y="354">τ neutrino</text>
<text class="t2" x="462" y="330" text-anchor="end">&lt; 0.45 eV</text>
<text class="th" x="14" y="112">Quarks</text>
<text class="t2" x="14" y="130">spin ½</text>
<text class="t2" x="14" y="146">colour: yes</text>
<text class="th" x="14" y="284">Leptons</text>
<text class="t2" x="14" y="302">spin ½</text>
<text class="t2" x="14" y="318">colour: no</text>
<rect class="w2" x="492" y="30" width="120" height="78" rx="6"/>
<text class="ti" x="506" y="72"><tspan font-size="30">g</tspan></text>
<text class="tm" x="602" y="50" text-anchor="end">0</text>
<text class="t2" x="506" y="96">gluon ×8: strong</text>
<text class="t2" x="602" y="72" text-anchor="end">0</text>
<rect class="w2" x="492" y="116" width="120" height="78" rx="6"/>
<text class="ti" x="506" y="158"><tspan font-size="30">γ</tspan></text>
<text class="tm" x="602" y="136" text-anchor="end">0</text>
<text class="t2" x="506" y="182">photon: EM</text>
<text class="t2" x="602" y="158" text-anchor="end">0</text>
<rect class="w2" x="492" y="202" width="120" height="78" rx="6"/>
<text class="ti" x="506" y="244"><tspan font-size="30">Z</tspan></text>
<text class="tm" x="602" y="222" text-anchor="end">0</text>
<text class="t2" x="506" y="268">Z boson: weak</text>
<text class="t2" x="602" y="244" text-anchor="end">91.188 GeV</text>
<rect class="w2" x="492" y="288" width="120" height="78" rx="6"/>
<text class="ti" x="506" y="330"><tspan font-size="30">W</tspan></text>
<text class="tm" x="602" y="308" text-anchor="end">±1</text>
<text class="t2" x="506" y="354">W boson: weak</text>
<text class="t2" x="602" y="330" text-anchor="end">80.363 GeV</text>
<rect class="w7" x="624" y="30" width="88" height="78" rx="6"/>
<text class="ti" x="638" y="72"><tspan font-size="30">H</tspan></text>
<text class="tm" x="702" y="50" text-anchor="end">0</text>
<text class="t2" x="638" y="96">Higgs</text>
<text class="t2" x="702" y="72" text-anchor="end"></text>
<text class="t2" x="704" y="72" text-anchor="end">125.1</text>
<text class="t2" x="552" y="20" text-anchor="middle">Force carriers, spin 1</text>
<text class="t2" x="668" y="20" text-anchor="middle">Spin 0</text>
</svg>
<figcaption>The known elementary particles, with electric charge (top right of each cell) and mass from the 2026 Review of Particle Physics. Higgs mass in GeV. Each fermion has an antiparticle of opposite charge; each quark comes in three colours. Neutrino masses are known to be nonzero, and the bound shown is the direct laboratory limit.</figcaption>
</figure>

Ordinary matter needs only the first column. The second and third repeat it with larger masses and decay down to it. No one knows why there are three, but the count itself is measured (see [the Z resonance](#counting-the-generations)).

The masses run from below 1 eV to 173 GeV with no evident pattern. Light-quark masses are inferred from hadrons, because quarks are never seen alone. The proton shows how little they matter for everyday mass: two up quarks and a down quark add to 9 MeV out of 938. The rest is the energy of the gluon field and of the quarks' motion.

### Hadrons

Quarks bind into colour-neutral combinations: **mesons** ($q\bar q$), **baryons** ($qqq$), and since 2003 a growing list of **exotic** tetraquark and pentaquark states. Hundreds are known, but only a handful live long enough to cross a detector.

| Particle | Quarks | Mass (MeV) | Lifetime | $c\tau$ | What a detector sees |
|---|---|---|---|---|---|
| $p$ | $uud$ | 938.3 | none observed | | Track, hadronic shower |
| $n$ | $udd$ | 939.6 | 878 s | | Hadronic shower, no track |
| $\pi^\pm$ | $u\bar d$ | 139.6 | 26 ns | 7.8 m | Track, hadronic shower |
| $K^\pm$ | $u\bar s$ | 493.7 | 12.4 ns | 3.7 m | Track, hadronic shower |
| $K^0_S$ | $d\bar s, s\bar d$ | 497.6 | 90 ps | 2.7 cm | Two tracks from a displaced point |
| $\Lambda$ | $uds$ | 1115.7 | 0.26 ns | 7.9 cm | Proton and pion from a displaced point |
| $B^\pm, B^0$ | $\bar b u, \bar b d$ | 5279 | 1.6 ps | 0.5 mm | Vertex millimetres from the beam |
| $\pi^0$ | $u\bar u, d\bar d$ | 135.0 | $8\times10^{-17}$ s | 25 nm | Two photons |
| $J/\psi$ | $c\bar c$ | 3096.9 | $7\times10^{-21}$ s | | Two leptons at 3.097 GeV |

Add the leptons: the muon ($\tau = 2.2$ μs, $c\tau = 659$ m) is effectively stable inside a detector, and the tau (0.29 ps, $c\tau = 87$ μm) is seen only through its decay products.

## Conservation laws

Most questions of the form "can this happen?" need no dynamics.

| Quantity | Strong | Electromagnetic | Weak |
|---|---|---|---|
| Energy, momentum, angular momentum, charge, colour | yes | yes | yes |
| Baryon number $B$ | yes | yes | yes, in every experiment so far |
| Lepton number $L$ | yes | yes | yes, in every experiment so far |
| Lepton flavour ($L_e$, $L_\mu$, $L_\tau$) | yes | yes | violated by neutrino oscillation |
| Quark flavour (strangeness, charm, bottom) | yes | yes | **no** |
| Parity $P$, charge conjugation $C$ | yes | yes | **no**, maximally |
| $CP$ | yes | yes | **no**, slightly |
| Isospin | nearly | no | no |

**Worked examples.**

- $\pi^- p \to K^0\Lambda$: strangeness $0 \to (+1) + (-1)$. Allowed by the strong force, and strange particles are always made in pairs.
- $\Lambda \to p\,\pi^-$: strangeness $-1 \to 0$. Only the weak force can do it, so the lifetime is $10^{-10}$ s rather than $10^{-23}$ s. This mismatch, copious production and slow decay, is what made these particles "strange".
- $\mu^+ \to e^+\gamma$: energy and charge balance, but muon and electron number do not. The rate allowed through neutrino mixing is below $10^{-50}$, so a single convincing event would be new physics.
- $p \to e^+\pi^0$: violates $B$ and $L$. Super-Kamiokande puts the lifetime for this mode above $2\times10^{34}$ years.

## Cross-section and luminosity

The number of events of a given kind is

$$N = \sigma \int \mathcal{L}\,dt \times \varepsilon,$$

where $\sigma$ belongs to physics, the **integrated luminosity** belongs to the accelerator, and the efficiency $\varepsilon$ belongs to the detector. For two beams of $n_b$ bunches with $N_b$ particles each, revolving at frequency $f$,

$$\mathcal{L} = \frac{N_b^2\,n_b\,f\,\gamma}{4\pi\,\varepsilon_n\,\beta^*}\,F.$$

$\varepsilon_n$ is the normalised emittance (the beam's intrinsic spread), $\beta^*$ measures how tightly it is focused at the collision point, and $F$ is a loss from the crossing angle.

**Worked example.** LHC design values: $N_b = 1.15\times10^{11}$, $n_b = 2808$, $f = 11{,}245$ Hz, $\gamma = 7461$, $\varepsilon_n = 3.75$ μm, $\beta^* = 0.55$ m, $F = 0.84$. The formula gives $1.0\times10^{34}$ cm⁻²s⁻¹. The machine later ran at twice that. With an inelastic cross-section of about 79 mb, $2\times10^{34}$ means 1.6 billion collisions per second, spread over 32 million bunch crossings: about 50 overlapping collisions each time. This **pile-up** is the price of luminosity.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 302" role="img" aria-label="Bar chart on a log scale of LHC cross-sections from 80 millibarn for any inelastic collision to 0.034 picobarn for Higgs pairs">
<path class="grid" d="M255.7 30.0L255.7 258.0"/>
<text class="t2" x="255.66" y="275" text-anchor="middle">10⁻²</text>
<path class="grid" d="M323.0 30.0L323.0 258.0"/>
<text class="t2" x="322.99" y="275" text-anchor="middle">10⁰</text>
<path class="grid" d="M390.3 30.0L390.3 258.0"/>
<text class="t2" x="390.31" y="275" text-anchor="middle">10²</text>
<path class="grid" d="M457.6 30.0L457.6 258.0"/>
<text class="t2" x="457.63" y="275" text-anchor="middle">10⁴</text>
<path class="grid" d="M525.0 30.0L525.0 258.0"/>
<text class="t2" x="524.96" y="275" text-anchor="middle">10⁶</text>
<path class="grid" d="M592.3 30.0L592.3 258.0"/>
<text class="t2" x="592.28" y="275" text-anchor="middle">10⁸</text>
<path class="grid" d="M659.6 30.0L659.6 258.0"/>
<text class="t2" x="659.61" y="275" text-anchor="middle">10¹⁰</text>
<text x="214" y="51" text-anchor="end">any inelastic pp</text>
<rect class="f1" x="222" y="38" width="467.8" height="17" rx="2"/>
<text class="t2 inv" x="681.82" y="51" text-anchor="end">2.4 × 10¹⁶</text>
<text x="214" y="79" text-anchor="end">W → ℓν (each ℓ, both signs)</text>
<rect class="f1" x="222" y="66" width="246.5" height="17" rx="2"/>
<text class="t2" x="475.48" y="79">6.3 × 10⁹</text>
<text x="214" y="107" text-anchor="end">Z → ℓℓ (each ℓ)</text>
<rect class="f1" x="222" y="94" width="212.1" height="17" rx="2"/>
<text class="t2" x="441.11" y="107">6.0 × 10⁸</text>
<text x="214" y="135" text-anchor="end">top pair</text>
<rect class="f1" x="222" y="122" width="200.8" height="17" rx="2"/>
<text class="t2" x="429.75" y="135">2.8 × 10⁸</text>
<text x="214" y="163" text-anchor="end">Higgs, all modes</text>
<rect class="f2" x="222" y="150" width="160.6" height="17" rx="2"/>
<text class="t2" x="389.6" y="163">1.8 × 10⁷</text>
<text x="214" y="191" text-anchor="end">Higgs → γγ</text>
<rect class="f2" x="222" y="178" width="71.6" height="17" rx="2"/>
<text class="t2" x="300.59" y="191">40,200</text>
<text x="214" y="219" text-anchor="end">Higgs pair</text>
<rect class="f2" x="222" y="206" width="51.6" height="17" rx="2"/>
<text class="t2" x="280.55" y="219">10,200</text>
<text x="214" y="247" text-anchor="end">Higgs → 4 leptons (e, μ)</text>
<rect class="f2" x="222" y="234" width="29.2" height="17" rx="2"/>
<text class="t2" x="258.21" y="247">2,200</text>
<text class="t2" x="460" y="295" text-anchor="middle">cross-section at 13.6 TeV (pb, log scale)</text>
<text class="t2" x="222" y="20">labels: events produced in 300 fb⁻¹</text>
</svg>
<figcaption>Approximate LHC production rates. Twelve orders of magnitude separate an ordinary collision from a Higgs pair, which is why the trigger, not the accelerator, decides most of what is ever analysed. Numbers beside the bars are events produced in one experiment, before detection efficiency.</figcaption>
</figure>

## Accelerators

An accelerator does two things: electric fields in radio-frequency cavities add energy, and magnets steer and focus. Three relations set the size and cost.

**Bending.** A particle of momentum $p$ and unit charge in field $B$ follows radius $R$ with

$$p\,[\text{GeV}] = 0.3\,B\,[\text{T}]\,R\,[\text{m}].$$

With 8.33 T dipoles and a bending radius of 2,804 m this gives 7.0 TeV, the LHC's design energy per beam. Reaching higher energy means stronger magnets or a bigger ring.

**Radiation.** A circulating charge loses energy per turn as $\gamma^4/\rho$. For electrons,

$$U_0\,[\text{MeV}] = 0.0885\,\frac{E^4\,[\text{GeV}^4]}{\rho\,[\text{m}]}.$$

At LEP's highest energy (104.5 GeV, $\rho \approx 3{,}030$ m) that is 3.5 GeV per turn. A proton, 1,836 times heavier, radiates $10^{13}$ times less at the same energy. This is why the same tunnel holds 0.1 TeV electrons or 7 TeV protons.

**Collisions.** A beam of energy $E$ striking a proton at rest has $\sqrt{s} \approx \sqrt{2 E m_p}$; two colliding beams have $\sqrt{s} = 2E$. A 6.8 TeV beam on a fixed target gives 113 GeV. Against another beam it gives 13,600 GeV.

| Machine | Beams | $\sqrt{s}$ | Peak luminosity (cm⁻²s⁻¹) | Status, December 2026 |
|---|---|---|---|---|
| LEP | $e^+e^-$ | 91 to 209 GeV | $10^{32}$ | 1989 to 2000 |
| Tevatron | $p\bar p$ | 1.96 TeV | $4\times10^{32}$ | Closed 2011 |
| RHIC | heavy ions, polarised $p$ | 200 GeV per nucleon pair (Au) | | Final collisions February 2026; being converted to the Electron-Ion Collider |
| SuperKEKB | $e^+e^-$ | 10.58 GeV | $5.3\times10^{34}$ (record, June 2026) | Running; Belle II passed Belle's dataset in 2026 |
| LHC | $pp$, ions | 13.6 TeV | $2\times10^{34}$ | Run 3 ended June 2026, with nearly 550 fb⁻¹ delivered since 2010 |
| HL-LHC | $pp$ | up to 14 TeV | $5$ to $7.5\times10^{34}$ (design) | Being installed in Long Shutdown 3; first beam planned for mid-2030, goal 3,000 fb⁻¹ |
| FCC-ee | $e^+e^-$ | 91 to 365 GeV | | Named CERN's preferred next collider by the Council in May 2026; decision expected around 2028 |

Protons are bags of quarks and gluons, so each LHC collision that matters is between two partons carrying unknown fractions $x_1$, $x_2$ of the beam energy, with $\hat s = x_1x_2 s$. Hadron colliders therefore scan a wide range of energies at once and suit discovery. Electron colliders have a known, tunable energy and clean events, and suit precision.

### Counting the generations

The best example of that precision is the Z resonance. Near $\sqrt{s} = m_Z$,

$$\sigma(e^+e^- \to \text{hadrons}) = \frac{12\pi}{m_Z^2}\,\frac{s\,\Gamma_{ee}\Gamma_{\text{had}}}{(s - m_Z^2)^2 + s^2\Gamma_Z^2/m_Z^2}.$$

The total width $\Gamma_Z$ includes decays to neutrinos, which no detector can see.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 344" role="img" aria-label="Computed Z resonance curves for two, three and four light neutrino species; more species make the peak lower and wider">
<path class="grid" d="M64.0 300.0L634.0 300.0"/>
<text class="t2" x="57" y="304" text-anchor="end">0</text>
<path class="grid" d="M64.0 249.0L634.0 249.0"/>
<text class="t2" x="57" y="253.04" text-anchor="end">10</text>
<path class="grid" d="M64.0 198.1L634.0 198.1"/>
<text class="t2" x="57" y="202.08" text-anchor="end">20</text>
<path class="grid" d="M64.0 147.1L634.0 147.1"/>
<text class="t2" x="57" y="151.12" text-anchor="end">30</text>
<path class="grid" d="M64.0 96.2L634.0 96.2"/>
<text class="t2" x="57" y="100.15" text-anchor="end">40</text>
<path class="grid" d="M64.0 45.2L634.0 45.2"/>
<text class="t2" x="57" y="49.192" text-anchor="end">50</text>
<path class="grid" d="M64.0 35.0L64.0 300.0"/>
<text class="t2" x="64" y="318" text-anchor="middle">88</text>
<path class="grid" d="M145.4 35.0L145.4 300.0"/>
<text class="t2" x="145.43" y="318" text-anchor="middle">89</text>
<path class="grid" d="M226.9 35.0L226.9 300.0"/>
<text class="t2" x="226.86" y="318" text-anchor="middle">90</text>
<path class="grid" d="M308.3 35.0L308.3 300.0"/>
<text class="t2" x="308.29" y="318" text-anchor="middle">91</text>
<path class="grid" d="M389.7 35.0L389.7 300.0"/>
<text class="t2" x="389.71" y="318" text-anchor="middle">92</text>
<path class="grid" d="M471.1 35.0L471.1 300.0"/>
<text class="t2" x="471.14" y="318" text-anchor="middle">93</text>
<path class="grid" d="M552.6 35.0L552.6 300.0"/>
<text class="t2" x="552.57" y="318" text-anchor="middle">94</text>
<path class="grid" d="M634.0 35.0L634.0 300.0"/>
<text class="t2" x="634" y="318" text-anchor="middle">95</text>
<path class="axis" d="M64.0 300.0L634.0 300.0"/>
<text class="t2" x="349" y="338" text-anchor="middle">collision energy √s (GeV)</text>
<text class="t2" x="24" y="23">σ(e⁺e⁻ → hadrons) (nb)</text>
<path class="s2" d="M64.0 272.1L68.1 271.3L72.1 270.4L76.2 269.5L80.3 268.6L84.4 267.7L88.4 266.7L92.5 265.6L96.6 264.6L100.6 263.4L104.7 262.2L108.8 261.0L112.9 259.7L116.9 258.3L121.0 256.9L125.1 255.4L129.1 253.9L133.2 252.2L137.3 250.5L141.4 248.7L145.4 246.8L149.5 244.9L153.6 242.8L157.6 240.6L161.7 238.3L165.8 235.9L169.9 233.3L173.9 230.7L178.0 227.8L182.1 224.9L186.1 221.8L190.2 218.5L194.3 215.0L198.4 211.4L202.4 207.6L206.5 203.6L210.6 199.3L214.6 194.9L218.7 190.3L222.8 185.4L226.9 180.3L230.9 175.0L235.0 169.4L239.1 163.7L243.1 157.7L247.2 151.5L251.3 145.2L255.4 138.6L259.4 132.0L263.5 125.2L267.6 118.4L271.6 111.6L275.7 104.9L279.8 98.2L283.9 91.8L287.9 85.7L292.0 80.0L296.1 74.7L300.1 70.0L304.2 65.9L308.3 62.6L312.4 60.0L316.4 58.3L320.5 57.4L324.6 57.5L328.6 58.4L332.7 60.2L336.8 62.8L340.9 66.2L344.9 70.3L349.0 75.0L353.1 80.3L357.1 86.0L361.2 92.0L365.3 98.4L369.4 104.9L373.4 111.6L377.5 118.3L381.6 125.0L385.6 131.6L389.7 138.2L393.8 144.6L397.9 150.8L401.9 156.9L406.0 162.8L410.1 168.5L414.1 173.9L418.2 179.2L422.3 184.2L426.4 189.0L430.4 193.5L434.5 197.9L438.6 202.1L442.6 206.0L446.7 209.8L450.8 213.4L454.9 216.8L458.9 220.1L463.0 223.1L467.1 226.1L471.1 228.9L475.2 231.5L479.3 234.1L483.4 236.5L487.4 238.8L491.5 240.9L495.6 243.0L499.6 245.0L503.7 246.9L507.8 248.7L511.9 250.4L515.9 252.0L520.0 253.6L524.1 255.1L528.1 256.5L532.2 257.9L536.3 259.2L540.4 260.4L544.4 261.6L548.5 262.8L552.6 263.9L556.6 264.9L560.7 265.9L564.8 266.9L568.9 267.8L572.9 268.7L577.0 269.6L581.1 270.4L585.1 271.2L589.2 271.9L593.3 272.7L597.4 273.4L601.4 274.0L605.5 274.7L609.6 275.3L613.6 275.9L617.7 276.5L621.8 277.1L625.9 277.6L629.9 278.1L634.0 278.6"/>
<path class="s1" d="M64.0 272.5L68.1 271.7L72.1 270.9L76.2 270.1L80.3 269.2L84.4 268.3L88.4 267.3L92.5 266.3L96.6 265.3L100.6 264.2L104.7 263.0L108.8 261.9L112.9 260.6L116.9 259.3L121.0 258.0L125.1 256.6L129.1 255.1L133.2 253.5L137.3 251.9L141.4 250.2L145.4 248.4L149.5 246.6L153.6 244.6L157.6 242.6L161.7 240.4L165.8 238.2L169.9 235.8L173.9 233.4L178.0 230.8L182.1 228.1L186.1 225.2L190.2 222.2L194.3 219.1L198.4 215.8L202.4 212.4L206.5 208.8L210.6 205.0L214.6 201.1L218.7 197.0L222.8 192.7L226.9 188.3L230.9 183.7L235.0 178.9L239.1 174.0L243.1 168.9L247.2 163.7L251.3 158.3L255.4 152.9L259.4 147.4L263.5 141.9L267.6 136.3L271.6 130.9L275.7 125.5L279.8 120.2L283.9 115.2L287.9 110.4L292.0 105.9L296.1 101.9L300.1 98.3L304.2 95.2L308.3 92.6L312.4 90.7L316.4 89.4L320.5 88.8L324.6 88.8L328.6 89.6L332.7 91.0L336.8 93.0L340.9 95.6L344.9 98.8L349.0 102.4L353.1 106.5L357.1 111.0L361.2 115.7L365.3 120.8L369.4 126.0L373.4 131.3L377.5 136.7L381.6 142.2L385.6 147.6L389.7 153.0L393.8 158.3L397.9 163.6L401.9 168.7L406.0 173.7L410.1 178.5L414.1 183.2L418.2 187.7L422.3 192.0L426.4 196.2L430.4 200.2L434.5 204.1L438.6 207.8L442.6 211.3L446.7 214.7L450.8 217.9L454.9 221.0L458.9 223.9L463.0 226.7L467.1 229.4L471.1 232.0L475.2 234.4L479.3 236.7L483.4 238.9L487.4 241.1L491.5 243.1L495.6 245.0L499.6 246.9L503.7 248.6L507.8 250.3L511.9 251.9L515.9 253.5L520.0 254.9L524.1 256.4L528.1 257.7L532.2 259.0L536.3 260.2L540.4 261.4L544.4 262.6L548.5 263.6L552.6 264.7L556.6 265.7L560.7 266.7L564.8 267.6L568.9 268.5L572.9 269.3L577.0 270.1L581.1 270.9L585.1 271.7L589.2 272.4L593.3 273.1L597.4 273.8L601.4 274.5L605.5 275.1L609.6 275.7L613.6 276.3L617.7 276.9L621.8 277.4L625.9 277.9L629.9 278.5L634.0 278.9"/>
<path class="s3" d="M64.0 273.0L68.1 272.2L72.1 271.4L76.2 270.6L80.3 269.8L84.4 268.9L88.4 267.9L92.5 267.0L96.6 266.0L100.6 265.0L104.7 263.9L108.8 262.7L112.9 261.6L116.9 260.3L121.0 259.0L125.1 257.7L129.1 256.3L133.2 254.8L137.3 253.3L141.4 251.7L145.4 250.1L149.5 248.3L153.6 246.5L157.6 244.6L161.7 242.6L165.8 240.5L169.9 238.3L173.9 236.1L178.0 233.7L182.1 231.2L186.1 228.6L190.2 225.9L194.3 223.0L198.4 220.1L202.4 217.0L206.5 213.8L210.6 210.4L214.6 206.9L218.7 203.3L222.8 199.6L226.9 195.7L230.9 191.7L235.0 187.6L239.1 183.4L243.1 179.0L247.2 174.6L251.3 170.1L255.4 165.6L259.4 161.1L263.5 156.5L267.6 152.0L271.6 147.5L275.7 143.2L279.8 138.9L283.9 134.9L287.9 131.1L292.0 127.6L296.1 124.5L300.1 121.7L304.2 119.3L308.3 117.3L312.4 115.9L316.4 114.9L320.5 114.4L324.6 114.5L328.6 115.1L332.7 116.2L336.8 117.8L340.9 119.8L344.9 122.3L349.0 125.2L353.1 128.4L357.1 132.0L361.2 135.8L365.3 139.8L369.4 144.0L373.4 148.3L377.5 152.7L381.6 157.2L385.6 161.6L389.7 166.1L393.8 170.6L397.9 175.0L401.9 179.3L406.0 183.5L410.1 187.6L414.1 191.7L418.2 195.6L422.3 199.3L426.4 203.0L430.4 206.5L434.5 209.9L438.6 213.2L442.6 216.3L446.7 219.3L450.8 222.2L454.9 225.0L458.9 227.7L463.0 230.2L467.1 232.6L471.1 235.0L475.2 237.2L479.3 239.3L483.4 241.4L487.4 243.4L491.5 245.2L495.6 247.0L499.6 248.7L503.7 250.4L507.8 252.0L511.9 253.5L515.9 254.9L520.0 256.3L524.1 257.6L528.1 258.9L532.2 260.1L536.3 261.3L540.4 262.4L544.4 263.5L548.5 264.5L552.6 265.5L556.6 266.5L560.7 267.4L564.8 268.3L568.9 269.1L572.9 270.0L577.0 270.8L581.1 271.5L585.1 272.2L589.2 273.0L593.3 273.6L597.4 274.3L601.4 274.9L605.5 275.5L609.6 276.1L613.6 276.7L617.7 277.2L621.8 277.8L625.9 278.3L629.9 278.8L634.0 279.3"/>
<text class="th" x="325.76" y="50.383" text-anchor="middle">2 neutrino types</text>
<text class="th" x="418.21" y="111.44">3: matches LEP</text>
<text class="th" x="323.76" y="136.44" text-anchor="middle">4</text>
<path class="edge" d="M414.1 107.4L361.8 112.8"/>
</svg>
<figcaption>The Z resonance computed at tree level (photon radiation left out) for two, three and four light neutrino types. Invisible decays never appear in the detector, but each one adds 167 MeV to the width and lowers the peak. LEP measured a peak of 41.5 nb and so counted the generations.</figcaption>
</figure>

LEP's measured value was $N_\nu = 2.984 \pm 0.008$, later corrected to $2.996 \pm 0.007$ when the luminosity calculation improved. There is no fourth light neutrino of the ordinary kind, and so probably no fourth generation.

## Detectors

A collider detector is a set of nested layers, each of which absorbs or measures something different. The order matters: measure momentum first, with as little material as possible, then destroy the particle to measure its energy.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 356" role="img" aria-label="Slice through a collider detector showing which layers respond to electrons, photons, charged hadrons, neutral hadrons, muons and neutrinos">
<rect class="box" x="112" y="34" width="118" height="312"/>
<text class="t2 th" x="171" y="24" text-anchor="middle">Tracker</text>
<rect class="w1" x="230" y="34" width="80" height="312"/>
<text class="t2 th" x="270" y="24" text-anchor="middle">ECAL</text>
<rect class="w4" x="310" y="34" width="130" height="312"/>
<text class="t2 th" x="375" y="24" text-anchor="middle">HCAL</text>
<rect class="box" x="440" y="34" width="34" height="312"/>
<text class="t2 th" x="457" y="24" text-anchor="middle">Coil</text>
<rect class="w2" x="474" y="34" width="196" height="312"/>
<text class="t2 th" x="572" y="24" text-anchor="middle">Muon chambers in iron</text>
<path class="grid" d="M135.0 34.0L135.0 346.0"/>
<path class="grid" d="M157.0 34.0L157.0 346.0"/>
<path class="grid" d="M179.0 34.0L179.0 346.0"/>
<path class="grid" d="M201.0 34.0L201.0 346.0"/>
<path class="grid" d="M220.0 34.0L220.0 346.0"/>
<path class="grid" d="M520.0 34.0L520.0 346.0"/>
<path class="grid" d="M570.0 34.0L570.0 346.0"/>
<path class="grid" d="M620.0 34.0L620.0 346.0"/>
<path class="grid" d="M660.0 34.0L660.0 346.0"/>
<text class="th" x="8" y="62">electron</text>
<text class="t2" x="8" y="79">e</text>
<path class="s1" d="M112 62Q175.0 61 238 53"/>
<path class="s8" d="M238 53l37 1M238 53l42 3M238 53l51 -11M238 53l29 9M238 53l38 -7M238 53l64 -1M238 53l58 -1M238 53l51 -9M238 53l51 10"/>
<path class="f1" d="M132.0 61.7a3 3 0 1 0 6 0a3 3 0 1 0 -6 0M154.0 60.9a3 3 0 1 0 6 0a3 3 0 1 0 -6 0M176.0 59.5a3 3 0 1 0 6 0a3 3 0 1 0 -6 0M198.0 57.5a3 3 0 1 0 6 0a3 3 0 1 0 -6 0M217.0 55.4a3 3 0 1 0 6 0a3 3 0 1 0 -6 0"/>
<text class="th" x="8" y="113">photon</text>
<text class="t2" x="8" y="130">γ</text>
<path class="edge dash" d="M112.0 113.0L238.0 113.0"/>
<path class="s8" d="M238 113l47 6M238 113l52 -11M238 113l55 2M238 113l39 -12M238 113l59 -1M238 113l54 10M238 113l54 11M238 113l43 8M238 113l44 11"/>
<text class="th" x="8" y="164">charged hadron</text>
<text class="t2" x="8" y="181">π±, K±, p</text>
<path class="s1" d="M112 164Q221.0 163 330 155"/>
<path class="s8" d="M330 155l93 -14M330 155l52 -10M330 155l98 -2M330 155l79 -7M330 155l73 -4M330 155l64 3M330 155l77 14M330 155l83 15M330 155l92 17M330 155l82 -11M330 155l92 16"/>
<path class="f1" d="M132.0 163.9a3 3 0 1 0 6 0a3 3 0 1 0 -6 0M154.0 163.6a3 3 0 1 0 6 0a3 3 0 1 0 -6 0M176.0 163.1a3 3 0 1 0 6 0a3 3 0 1 0 -6 0M198.0 162.4a3 3 0 1 0 6 0a3 3 0 1 0 -6 0M217.0 161.7a3 3 0 1 0 6 0a3 3 0 1 0 -6 0"/>
<text class="th" x="8" y="215">neutral hadron</text>
<text class="t2" x="8" y="232">n, K⁰</text>
<path class="edge dash" d="M112.0 215.0L330.0 215.0"/>
<path class="s8" d="M330 215l95 2M330 215l84 -10M330 215l91 3M330 215l61 -15M330 215l92 17M330 215l50 10M330 215l68 -12M330 215l61 9M330 215l93 -15M330 215l79 -15M330 215l85 -6"/>
<text class="th" x="8" y="266">muon</text>
<text class="t2" x="8" y="283">μ</text>
<path class="s1" d="M112 266Q300 250 457 260T690 252"/>
<path class="f1" d="M132.0 265.4a3 3 0 1 0 6 0a3 3 0 1 0 -6 0M154.0 264.6a3 3 0 1 0 6 0a3 3 0 1 0 -6 0M176.0 263.6a3 3 0 1 0 6 0a3 3 0 1 0 -6 0M198.0 262.4a3 3 0 1 0 6 0a3 3 0 1 0 -6 0M217.0 261.2a3 3 0 1 0 6 0a3 3 0 1 0 -6 0"/>
<path class="f1" d="M517.0 263.0a3 3 0 1 0 6 0a3 3 0 1 0 -6 0M567.0 263.0a3 3 0 1 0 6 0a3 3 0 1 0 -6 0M617.0 260.0a3 3 0 1 0 6 0a3 3 0 1 0 -6 0M657.0 255.0a3 3 0 1 0 6 0a3 3 0 1 0 -6 0"/>
<text class="th" x="8" y="317">neutrino</text>
<text class="t2" x="8" y="334">ν</text>
<path class="edge dash" d="M112.0 317.0L690.0 317.0"/>
<text class="t2" x="560" y="308" text-anchor="middle">escapes: seen as missing momentum</text>
</svg>
<figcaption>Particle identification by elimination, moving outwards from the beam (left). Solid curves are charged tracks with hits; dashed lines are neutral particles, which leave no hits in the tracker; red fans are showers. Thicknesses are not to scale.</figcaption>
</figure>

| Layer | Principle | Typical performance |
|---|---|---|
| Silicon pixels and strips | Charge released in thin sensors | 5 to 20 μm per point; finds vertices displaced by 0.1 mm |
| Gas tracker | Ionisation drifting to wires or pads | About 100 μm per point, plus $dE/dx$ |
| Electromagnetic calorimeter | Bremsstrahlung and pair production cascade; depth about 25 radiation lengths | $\sigma_E/E \approx 3$ to $10\%/\sqrt{E}$ |
| Hadronic calorimeter | Nuclear cascade; depth about 10 interaction lengths | $\sigma_E/E \approx 50$ to $100\%/\sqrt{E}$ |
| Muon chambers | Tracks behind metres of absorber | 50 to 100 μm per point |

$E$ is in GeV. Calorimeters get *better* with energy, since a shower is a counting experiment, while trackers get worse. A track's curvature is seen as a sagitta

$$s = \frac{0.3\,B L^2}{8\,p_T},$$

which for $B = 3.8$ T, $L = 1.1$ m and $p_T = 100$ GeV is only 1.7 mm. At 1 TeV it is 0.17 mm, comparable with alignment errors.

### Momentum and energy loss identify the particle

Curvature gives momentum, not mass. A second measurement that depends on velocity separates the species. The commonest is ionisation, described by the Bethe formula: energy loss per unit length falls as $1/\beta^2$ at low speed, has a minimum near $\beta\gamma \approx 3.5$, then rises slowly to a plateau. Since it depends on $\beta\gamma = p/m$, the same curve appears shifted sideways for each mass.

{% include lab.html id="particle-tracks" title="Identify the particle" caption="Left: a track in a solenoid, seen along the beam. Right: ionisation against momentum, where each species has its own band. Lower the momentum or raise the field until the track curls up before reaching the calorimeters. Then press Mystery particle and name it from the measured point and from where it stops, before revealing it. Above about 1 GeV the pion, kaon and proton bands cross and this method fails." %}

| Method | Measures | Separates $\pi$ from $K$ up to about |
|---|---|---|
| $dE/dx$ | $\beta\gamma$ | 0.7 GeV, and again weakly on the relativistic rise |
| Time of flight | $\beta$ | 1 to 3 GeV. Over 1 m at 1 GeV the difference is 350 ps |
| Cherenkov ring | $\cos\theta_C = 1/n\beta$ | 100 GeV with gas radiators (LHCb) |

At high momentum all charged hadrons look alike to a general-purpose detector, and ATLAS and CMS usually just call them pions.

### The trigger

The LHC crosses bunches 40 million times a second, and each crossing would take about a megabyte to store. Custom electronics decide within a few microseconds which 100,000 or so per second to read out, and a computer farm keeps a few thousand of those. Anything the trigger does not recognise is lost forever, which is a real limit on searches for unexpected signatures.

## Reading an event

Invariant mass is the central tool. For particles from one parent, $m^2 = (\sum E)^2 - |\sum\mathbf{p}|^2$ is the same in every frame. For two light particles at a hadron collider,

$$m^2 = 2\,p_{T1}\,p_{T2}\left(\cosh\Delta\eta - \cos\Delta\phi\right),$$

with $p_T$ the momentum transverse to the beam, $\phi$ the azimuth, and $\eta = -\ln\tan(\theta/2)$ the **pseudorapidity**, which is zero at right angles to the beam.

**Worked example.** An event has two opposite-sign muons with $p_T = 48$ and 43 GeV, $\Delta\eta = 0.4$ and $\Delta\phi = 2.9$. Then $m^2 = 2(48)(43)(1.081 + 0.971) = 8470$ GeV², so $m = 92$ GeV: most likely a Z.

**What is missing also counts.** The transverse momenta must sum to zero. An imbalance, $E_T^{\text{miss}}$, signals a neutrino or something new. One lepton plus missing momentum with **transverse mass** $m_T = \sqrt{2p_T E_T^{\text{miss}}(1 - \cos\Delta\phi)}$ below 80 GeV is the signature of a W.

**Jets.** A quark or gluon turns into a collimated spray of hadrons. A jet containing tracks that meet a millimetre or more from the collision point came from a $b$ quark: with $c\tau = 0.5$ mm and $\beta\gamma = 10$, a B meson travels about 5 mm.

| Pattern | First hypothesis |
|---|---|
| Two opposite-sign leptons, $m \approx 91$ GeV | Z |
| One lepton and missing momentum | W |
| Two $b$ jets, two leptons, missing momentum | Top pair, both $t \to Wb \to b\ell\nu$ |
| Two photons, $m \approx 125$ GeV | Higgs, on top of a much larger smooth background |
| Four leptons, $m \approx 125$ GeV | Higgs $\to ZZ^*$, almost background-free |
| One jet and large missing momentum | $Z \to \nu\bar\nu$ plus a jet, or dark matter |

### From a bump to a discovery

With an expected background $B$ and an excess $S$, the significance is roughly $S/\sqrt{B}$ standard deviations. Particle physics asks for 5σ, a probability of $2.9\times10^{-7}$ for a background fluctuation, before claiming discovery, and calls 3σ "evidence". The bar is high for two reasons. A search that scans hundreds of mass values will find 3σ bumps by chance (the **look-elsewhere effect**), and systematic errors rarely follow a Gaussian. The 750 GeV diphoton excess of 2015 reached nearly 4σ locally in one experiment and disappeared with more data. Analyses are now usually **blinded**: the signal region is not opened until the method is frozen.

## The Higgs boson

ATLAS and CMS discovered it in July 2012. What has been measured since:

- **Mass** $125.13 \pm 0.11$ GeV (PDG 2026). The Standard Model does not predict it, but once it is fixed, every other Higgs property follows.
- **Production** at 13.6 TeV totals about 59 pb: 88% from gluon fusion through a top-quark loop, 7% from vector-boson fusion, 4% with a W or Z, 1% with a top pair.
- **Decays** go mostly to the heaviest particles available: $b\bar b$ 58%, $WW^*$ 21%, $gg$ 8%, $\tau\tau$ 6%, $c\bar c$ 3%, $ZZ^*$ 2.6%, $\gamma\gamma$ 0.23%, $\mu\mu$ 0.02%. It was discovered in the rare $\gamma\gamma$ and $ZZ^* \to 4\ell$ modes, because those are measured precisely and the $b\bar b$ background is overwhelming.
- **Width** predicted to be 4.1 MeV, far below detector resolution. Comparing on-shell and off-shell production gives $3.0^{+1.5}_{-0.7}$ MeV under some assumptions.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 290" role="img" aria-label="Measured Higgs boson signal strengths by decay channel, all consistent with one, combined 1.03 plus or minus 0.04">
<path class="grid" d="M130.0 24.0L130.0 246.0"/>
<text class="t2" x="130" y="263" text-anchor="middle">0</text>
<path class="grid" d="M213.3 24.0L213.3 246.0"/>
<text class="t2" x="213.33" y="263" text-anchor="middle">0.5</text>
<path class="grid" d="M296.7 24.0L296.7 246.0"/>
<text class="t2" x="296.67" y="263" text-anchor="middle">1</text>
<path class="grid" d="M380.0 24.0L380.0 246.0"/>
<text class="t2" x="380" y="263" text-anchor="middle">1.5</text>
<path class="grid" d="M463.3 24.0L463.3 246.0"/>
<text class="t2" x="463.33" y="263" text-anchor="middle">2</text>
<path class="grid" d="M546.7 24.0L546.7 246.0"/>
<text class="t2" x="546.67" y="263" text-anchor="middle">2.5</text>
<path class="grid" d="M630.0 24.0L630.0 246.0"/>
<text class="t2" x="630" y="263" text-anchor="middle">3</text>
<path class="s2" d="M296.7 18.0L296.7 246.0"/>
<text class="t2" x="302.67" y="18">Standard Model</text>
<text x="118" y="46" text-anchor="end">WW</text>
<path class="s1" d="M283.3 42.0L310.0 42.0"/>
<circle class="f1" cx="296.7" cy="42.0" r="5"/>
<text class="t2" x="319" y="46">1.00 ± 0.08</text>
<text x="118" y="73" text-anchor="end">ZZ</text>
<path class="s1" d="M286.7 69.0L313.3 69.0"/>
<circle class="f1" cx="300.0" cy="69.0" r="5"/>
<text class="t2" x="322.33" y="73">1.02 ± 0.08</text>
<text x="118" y="100" text-anchor="end">γγ</text>
<path class="s1" d="M303.3 96.0L323.3 96.0"/>
<circle class="f1" cx="313.3" cy="96.0" r="5"/>
<text class="t2" x="332.33" y="100">1.10 ± 0.06</text>
<text x="118" y="127" text-anchor="end">ττ</text>
<path class="s1" d="M266.7 123.0L296.7 123.0"/>
<circle class="f1" cx="281.7" cy="123.0" r="5"/>
<text class="t2" x="305.67" y="127">0.91 ± 0.09</text>
<text x="118" y="154" text-anchor="end">bb</text>
<path class="s1" d="M268.3 150.0L305.0 150.0"/>
<circle class="f1" cx="286.7" cy="150.0" r="5"/>
<text class="t2" x="314" y="154">0.94 ± 0.11</text>
<text x="118" y="181" text-anchor="end">μμ</text>
<path class="s1" d="M300.0 177.0L396.7 177.0"/>
<circle class="f1" cx="348.3" cy="177.0" r="5"/>
<text class="t2" x="405.67" y="181">1.31 ± 0.29</text>
<text x="118" y="208" text-anchor="end">Zγ</text>
<path class="s1" d="M380.0 204.0L613.3 204.0"/>
<circle class="f1" cx="496.7" cy="204.0" r="5"/>
<text class="t2" x="622.33" y="208">2.20 ± 0.70</text>
<text class="th" x="118" y="235" text-anchor="end">all combined</text>
<path class="s1" d="M295.0 231.0L308.3 231.0"/>
<circle class="f1" cx="301.7" cy="231.0" r="5"/>
<text class="t2" x="317.33" y="235">1.03 ± 0.04</text>
<text class="t2" x="380" y="283" text-anchor="middle">signal strength (measured rate / predicted rate)</text>
</svg>
<figcaption>Higgs rates relative to the Standard Model, by decay channel (2026 Review of Particle Physics averages). The well-measured channels agree with 1 to about 10%. The rare modes, μμ and Zγ, still leave the most room for surprises.</figcaption>
</figure>

Two measurements are still in progress. The coupling to the second generation: in December 2026 ATLAS reported $H \to \mu\mu$ at 4.3σ (3.0σ expected) from its full Run 2 and Run 3 data, short of the 5σ needed for observation. And the **self-coupling**, which fixes the shape of the Higgs potential and can only be reached through Higgs pairs: the combined ATLAS and CMS Run 2 data limit it to between $-0.71$ and 6.1 times the predicted value. A real measurement is a main goal of the HL-LHC.

## Neutrino oscillations

Neutrinos are produced and detected as $\nu_e$, $\nu_\mu$, $\nu_\tau$, but these are mixtures of three states of definite mass. The mass states acquire phase at different rates, so the mixture changes along the way. With only two flavours,

$$P(\nu_\alpha \to \nu_\beta) = \sin^2 2\theta\;\sin^2\!\left(1.267\,\frac{\Delta m^2\,[\text{eV}^2]\;L\,[\text{km}]}{E\,[\text{GeV}]}\right).$$

The amplitude gives the mixing angle, the wavelength gives the *difference* of squared masses. Super-Kamiokande (atmospheric neutrinos, 1998) and SNO (solar, 2001 to 2002) established the effect, which requires that at least two neutrinos have mass.

**Worked example.** With $\Delta m^2 = 2.51\times10^{-3}$ eV² the first maximum lies where the phase is $\pi/2$: 0.60 GeV for T2K (295 km) and 2.6 GeV for DUNE (1,285 km). The beams are built around those numbers.

{% include lab.html id="neutrino-oscillation" title="Three-flavour oscillation" caption="Exact three-flavour probabilities, with constant-density matter. For DUNE, compare neutrinos with antineutrinos, then change the ordering: matter pushes the two apart in opposite directions, which is how the ordering will be found. Change δ to see the smaller effect of CP violation. For the JUNO reactor baseline, the slow dip comes from the small mass splitting, and the fine ripple on it shifts phase with the ordering." %}

| Parameter | Value (normal ordering) | Best source |
|---|---|---|
| $\sin^2\theta_{12}$ | $0.308 \pm 0.011$ | Solar, KamLAND, JUNO |
| $\sin^2\theta_{13}$ | $0.0222 \pm 0.0006$ | Reactors: Daya Bay, RENO, Double Chooz |
| $\sin^2\theta_{23}$ | 0.47 or 0.56; octant undecided | T2K, NOvA, atmospheric |
| $\Delta m^2_{21}$ | $(7.5 \pm 0.1)\times10^{-5}$ eV² | JUNO, KamLAND |
| $\lvert\Delta m^2_{32}\rvert$ | $(2.45 \pm 0.02)\times10^{-3}$ eV² | T2K, NOvA, Daya Bay, IceCube |
| $\delta_{CP}$ | Poorly known; near 180° fits normal ordering, near 270° fits inverted | T2K, NOvA |

The angles and splittings follow the PDG 2026 review and the NuFIT 6.1 global fit. Three questions remain.

- **Ordering.** Is the third mass state the heaviest (normal) or the lightest (inverted)? Global fits lean mildly to normal when atmospheric data are included, not enough to settle it. JUNO, in China, published its first result in *Nature* in June 2026: 59 days of data improved $\theta_{12}$ and $\Delta m^2_{21}$ by a factor of 1.6 over everything before. Its reading of the ordering needs several more years.
- **CP violation.** T2K and NOvA published a joint analysis in 2025 that does not decide. Hyper-Kamiokande expects first data in 2028 and DUNE its beam around 2031.
- **Absolute mass.** Oscillations fix only differences. They require the three masses to sum to at least 0.06 eV (normal) or 0.10 eV (inverted). KATRIN limits the effective electron-neutrino mass to below 0.45 eV; cosmology gives tighter limits on the sum that depend on the cosmological model.

Neutrino mass is the one confirmed failure of the original Standard Model, which has no way to generate it without adding something.

## Anomalies and open questions, December 2026

A list of anomalies ages quickly, and most have faded with better data or better theory.

| Topic | Status |
|---|---|
| **Muon $g-2$** | Largely resolved. Fermilab's final result (2025, 127 ppb) gives a world average of $116\,592\,071.5(14.5)\times10^{-11}$. The prediction using lattice QCD is $116\,592\,033(62)\times10^{-11}$, a difference of 0.6σ. The older 4 to 5σ gap came from $e^+e^-$ data, which disagree among themselves; that puzzle remains. |
| **W mass** | CDF's 2022 value, $80\,433.5 \pm 9.4$ MeV, stands alone. CMS (*Nature*, 2026) found $80\,360.2 \pm 9.9$, and the PDG 2026 average, which leaves CDF out, is $80\,362.5 \pm 7.7$, in line with the predicted $80\,357 \pm 6$. No error in CDF's analysis has been identified. |
| **$B \to D^{(*)}\tau\nu$** | The rates relative to light leptons, $R(D)$ and $R(D^*)$, sit above prediction. The August 2026 HFLAV average differs by 3.7σ, but including a preliminary BaBar result reduces it to about 2σ. |
| **$b \to s\mu\mu$** | Angular distributions and rates in $B^0 \to K^{*0}\mu\mu$ keep deviating in LHCb's full Run 1 and 2 analysis (2026). How much depends on hadronic effects that are hard to calculate. The related ratios of muons to electrons, once 3σ low, have agreed with 1 since LHCb's 2022 reanalysis. |
| **First-row CKM unitarity** | $\lvert V_{ud}\rvert^2 + \lvert V_{us}\rvert^2 + \lvert V_{ub}\rvert^2 = 0.9983(7)$, about 2σ below 1. |
| **Neutron lifetime** | Trapped neutrons live 877.8 ± 0.3 s; counting decay protons in a beam gives 888.1 ± 2.0 s. A J-PARC beam experiment that counts electrons finds 877.2 s with errors of about 4 s, favouring the traps. |
| **Light sterile neutrinos** | MicroBooNE and KATRIN (both *Nature*, 2025) exclude most of what a single sterile neutrino needs to explain LSND, MiniBooNE and the gallium deficit. The gallium deficit itself is still above 5σ and unexplained. |
| **Top pairs at threshold** | CMS and ATLAS see an excess above 5σ just at $2m_t$, matching the short-lived quasi-bound state expected from QCD ("toponium"). Other explanations are not excluded. |
| **Direct dark matter** | Nothing. LZ excludes spin-independent cross-sections down to $2.2\times10^{-48}$ cm² for a WIMP of about 40 GeV. |

The larger questions have no anomaly attached: what dark matter is, why matter outnumbers antimatter, why the Higgs is so light, and why there are three generations with the masses they have. LHC direct searches exclude many new particles below roughly 1 to 6 TeV, depending on how they couple.

## See also

- [Gauge theory and the Standard Model](../gauge-and-standard-model.html): symmetries, the Higgs mechanism and the full Lagrangian.
- [Nuclear physics](nuclear.html): beta decay, cross-sections and dose.
- [Renormalization](../renormalization.html): why couplings change with energy.
- [Special relativity](../relativity/special-relativity.html): four-vectors, invariant mass and time dilation.
- [Probability and statistics](../../math/probability-and-statistics.html): the reasoning behind significance and limits.
- [Cosmology](../relativity/cosmology.html): dark matter and neutrino mass from the sky.
