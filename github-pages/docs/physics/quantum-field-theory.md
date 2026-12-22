---
layout: docs
title: Quantum Field Theory
permalink: /docs/physics/quantum-field-theory.html
description: "Why combining quantum mechanics with relativity requires fields, how a calculation runs from Lagrangian to measured number, and where the theory stands."
---

**Quantum field theory** (QFT) combines quantum mechanics with special relativity. Its basic objects are fields defined throughout spacetime, and particles are the quantized excitations of those fields, which can be created and destroyed. It is the language of the Standard Model, and it is used just as heavily in condensed matter, statistical mechanics and cosmology. This page explains why fields are needed, shows one complete calculation in outline, and points to the pages that develop each step.

## Why Fields?

Non-relativistic quantum mechanics describes a fixed number of particles with a wavefunction $\psi(\mathbf{x}_1, \ldots, \mathbf{x}_N, t)$. Relativity breaks that description in three ways:

- **Particle number is not conserved.** Because $E = mc^2$, energy can become matter. A high-energy photon near a nucleus can convert into an electron-positron pair, and one collision at the LHC routinely produces dozens of new particles. A fixed-$N$ Hilbert space cannot describe these processes.
- **Single-particle relativistic wave equations fail.** The Klein-Gordon and Dirac equations, read as wavefunction equations, have negative-energy solutions and, for Klein-Gordon, no positive probability density.
- **Causality requires antiparticles.** A relativistic particle's propagation amplitude is non-zero outside the light cone. Measurements at spacelike separation commute only because a particle going one way cancels an antiparticle going the other.

A quantum field solves all three problems. Each species has a field operator $\phi(x)$ at every spacetime point. Quantizing a free field turns each momentum mode into a harmonic oscillator, and the quanta of those oscillators are the particles. Particle number can therefore change, the negative-frequency modes describe antiparticles, and field operators at spacelike separation commute ([microcausality](qft-quantization.html#microcausality)). Every electron in the universe is an excitation of the same electron field, which is why electrons are exactly identical. Whether they obey Bose or Fermi statistics is fixed by their spin.

| Field | Spin | Quanta | Role in the Standard Model |
|-------|------|--------|----------------------------|
| Fermion fields | 1/2 | quarks, leptons and their antiparticles | matter |
| Gauge fields | 1 | photon, $W^\pm$, $Z$, 8 gluons | forces, required by the gauge principle |
| Higgs field | 0 | Higgs boson (125 GeV) | electroweak symmetry breaking, masses |
| Metric perturbation | 2 | graviton | gravity as an effective field theory; not part of the Standard Model |

## How a QFT Calculation Works

Almost every quantitative result in particle physics follows the same path. The symmetries fix the allowed terms in the Lagrangian, each interaction term becomes a vertex, vertices joined by propagators make diagrams, and the sum of diagrams is an amplitude whose square gives a rate.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 410" role="img" aria-label="Four steps from a Lagrangian term to a number: the electron-photon interaction, the tree diagram for electron-positron annihilation into muons, the squared amplitude as a function of angle, and the total cross-section falling with energy">
  <rect class="box" x="10" y="10" width="340" height="185" rx="6"/>
  <text class="th" x="24" y="34">1  Interaction term</text>
  <rect class="box" x="370" y="10" width="340" height="185" rx="6"/>
  <text class="th" x="384" y="34">2  Diagram</text>
  <rect class="box" x="10" y="215" width="340" height="185" rx="6"/>
  <text class="th" x="24" y="239">3  Squared amplitude</text>
  <rect class="box" x="370" y="215" width="340" height="185" rx="6"/>
  <text class="th" x="384" y="239">4  Cross-section</text>
  <text class="ti" x="180" y="82" text-anchor="middle">−<tspan font-style="italic">e</tspan> ψ̄ γ<tspan dy="-6" font-size="12">μ</tspan><tspan dy="6"> ψ A</tspan><tspan dy="5" font-size="12">μ</tspan></text>
  <text class="t2" x="180" y="118" text-anchor="middle">the only renormalizable coupling that local</text>
  <text class="t2" x="180" y="135" text-anchor="middle">U(1) symmetry allows for an electron</text>
  <text class="t2" x="180" y="172" text-anchor="middle">coupling: α = e²/4π ≈ 1/137</text>
  <path class="s1" d="M420 60L490 110"/>
  <path class="f1" d="M464.2 91.6L451.5 87.6L456.4 80.8Z"/>
  <path class="s1" d="M490 110L420 160"/>
  <path class="f1" d="M445.8 141.6L453.6 130.8L458.5 137.6Z"/>
  <path class="s2" d="M490 110L491.4 112.9L492.9 114.8L494.3 114.8L495.7 112.9L497.1 110L498.6 107.1L500 105.2L501.4 105.2L502.9 107.1L504.3 110L505.7 112.9L507.1 114.8L508.6 114.8L510 112.9L511.4 110L512.9 107.1L514.3 105.2L515.7 105.2L517.1 107.1L518.6 110L520 112.9L521.4 114.8L522.9 114.8L524.3 112.9L525.7 110L527.1 107.1L528.6 105.2L530 105.2L531.4 107.1L532.9 110L534.3 112.9L535.7 114.8L537.1 114.8L538.6 112.9L540 110L541.4 107.1L542.9 105.2L544.3 105.2L545.7 107.1L547.1 110L548.6 112.9L550 114.8L551.4 114.8L552.9 112.9L554.3 110L555.7 107.1L557.1 105.2L558.6 105.2L560 107.1L561.4 110L562.9 112.9L564.3 114.8L565.7 114.8L567.1 112.9L568.6 110L570 107.1L571.4 105.2L572.9 105.2L574.3 107.1L575.7 110L577.1 112.9L578.6 114.8L580 114.8L581.4 112.9L582.9 110L584.3 107.1L585.7 105.2L587.1 105.2L588.6 107.1L590 110"/>
  <path class="s3" d="M590 110L660 60"/>
  <path class="f3" d="M634.2 78.4L626.4 89.2L621.5 82.4Z"/>
  <path class="s3" d="M660 160L590 110"/>
  <path class="f3" d="M615.8 128.4L628.5 132.4L623.6 139.2Z"/>
  <circle class="head" cx="490" cy="110" r="4"/>
  <circle class="head" cx="590" cy="110" r="4"/>
  <text class="ti" x="410" y="58" text-anchor="end">e⁻</text>
  <text class="ti" x="410" y="170" text-anchor="end">e⁺</text>
  <text class="ti" x="670" y="58">μ⁻</text>
  <text class="ti" x="670" y="170">μ⁺</text>
  <text class="t2" x="540" y="96" text-anchor="middle">γ, momentum q² = s</text>
  <path class="grid" d="M60 358L325 358"/>
  <text class="t2" x="53" y="362" text-anchor="end">0</text>
  <path class="grid" d="M60 314.4L325 314.4"/>
  <text class="t2" x="53" y="318.4" text-anchor="end">1</text>
  <path class="grid" d="M60 270.7L325 270.7"/>
  <text class="t2" x="53" y="274.7" text-anchor="end">2</text>
  <path class="grid" d="M60 358L60 262"/>
  <text class="t2" x="60" y="375" text-anchor="middle">−1</text>
  <path class="grid" d="M126.2 358L126.2 262"/>
  <text class="t2" x="126.2" y="375" text-anchor="middle">−0.5</text>
  <path class="grid" d="M192.5 358L192.5 262"/>
  <text class="t2" x="192.5" y="375" text-anchor="middle">0</text>
  <path class="grid" d="M258.8 358L258.8 262"/>
  <text class="t2" x="258.8" y="375" text-anchor="middle">0.5</text>
  <path class="grid" d="M325 358L325 262"/>
  <text class="t2" x="325" y="375" text-anchor="middle">1</text>
  <path class="axis" d="M60 262L60 358L325 358"/>
  <path class="s1" d="M60 270.7L62.2 272.2L64.4 273.6L66.6 275L68.8 276.4L71 277.7L73.2 279L75.5 280.3L77.7 281.6L79.9 282.8L82.1 284.1L84.3 285.3L86.5 286.4L88.7 287.6L90.9 288.7L93.1 289.8L95.3 290.9L97.5 292L99.8 293L102 294L104.2 295L106.4 295.9L108.6 296.9L110.8 297.8L113 298.7L115.2 299.5L117.4 300.4L119.6 301.2L121.8 302L124 302.7L126.2 303.5L128.5 304.2L130.7 304.9L132.9 305.5L135.1 306.2L137.3 306.8L139.5 307.4L141.7 308L143.9 308.5L146.1 309L148.3 309.5L150.5 310L152.8 310.4L155 310.9L157.2 311.3L159.4 311.6L161.6 312L163.8 312.3L166 312.6L168.2 312.9L170.4 313.2L172.6 313.4L174.8 313.6L177 313.8L179.2 313.9L181.5 314.1L183.7 314.2L185.9 314.3L188.1 314.3L190.3 314.4L192.5 314.4L194.7 314.4L196.9 314.3L199.1 314.3L201.3 314.2L203.5 314.1L205.8 313.9L208 313.8L210.2 313.6L212.4 313.4L214.6 313.2L216.8 312.9L219 312.6L221.2 312.3L223.4 312L225.6 311.6L227.8 311.3L230 310.9L232.2 310.4L234.5 310L236.7 309.5L238.9 309L241.1 308.5L243.3 308L245.5 307.4L247.7 306.8L249.9 306.2L252.1 305.5L254.3 304.9L256.5 304.2L258.8 303.5L261 302.7L263.2 302L265.4 301.2L267.6 300.4L269.8 299.5L272 298.7L274.2 297.8L276.4 296.9L278.6 295.9L280.8 295L283 294L285.2 293L287.5 292L289.7 290.9L291.9 289.8L294.1 288.7L296.3 287.6L298.5 286.4L300.7 285.3L302.9 284.1L305.1 282.8L307.3 281.6L309.5 280.3L311.8 279L314 277.7L316.2 276.4L318.4 275L320.6 273.6L322.8 272.2L325 270.7"/>
  <text class="t2" x="192" y="390" text-anchor="middle">cos θ</text>
  <text x="192" y="284" text-anchor="middle">|M|² = e⁴ (1 + cos²θ)</text>
  <path class="grid" d="M430 358L690 358"/>
  <text class="t2" x="423" y="362" text-anchor="end">0.01</text>
  <path class="grid" d="M430 331.3L690 331.3"/>
  <text class="t2" x="423" y="335.3" text-anchor="end">0.1</text>
  <path class="grid" d="M430 304.7L690 304.7"/>
  <text class="t2" x="423" y="308.7" text-anchor="end">1</text>
  <path class="grid" d="M430 278L690 278"/>
  <text class="t2" x="423" y="282" text-anchor="end">10</text>
  <path class="grid" d="M430 358L430 262"/>
  <text class="t2" x="430" y="375" text-anchor="middle">2</text>
  <path class="grid" d="M500 358L500 262"/>
  <text class="t2" x="500" y="375" text-anchor="middle">5</text>
  <path class="grid" d="M553 358L553 262"/>
  <text class="t2" x="553" y="375" text-anchor="middle">10</text>
  <path class="grid" d="M606 358L606 262"/>
  <text class="t2" x="606" y="375" text-anchor="middle">20</text>
  <path class="grid" d="M676.1 358L676.1 262"/>
  <text class="t2" x="676.1" y="375" text-anchor="middle">50</text>
  <path class="axis" d="M430 262L430 358L690 358"/>
  <path class="s1" d="M430 269.1L432.2 269.7L434.3 270.4L436.5 271L438.7 271.7L440.8 272.4L443 273L445.2 273.7L447.3 274.3L449.5 275L451.7 275.6L453.8 276.3L456 276.9L458.2 277.6L460.3 278.3L462.5 278.9L464.7 279.6L466.8 280.2L469 280.9L471.2 281.5L473.3 282.2L475.5 282.8L477.7 283.5L479.8 284.2L482 284.8L484.2 285.5L486.3 286.1L488.5 286.8L490.7 287.4L492.8 288.1L495 288.8L497.2 289.4L499.3 290.1L501.5 290.7L503.7 291.4L505.8 292L508 292.7L510.2 293.3L512.3 294L514.5 294.7L516.7 295.3L518.8 296L521 296.6L523.2 297.3L525.3 297.9L527.5 298.6L529.7 299.3L531.8 299.9L534 300.6L536.2 301.2L538.3 301.9L540.5 302.5L542.7 303.2L544.8 303.8L547 304.5L549.2 305.2L551.3 305.8L553.5 306.5L555.7 307.1L557.8 307.8L560 308.4L562.2 309.1L564.3 309.8L566.5 310.4L568.7 311.1L570.8 311.7L573 312.4L575.2 313L577.3 313.7L579.5 314.3L581.7 315L583.8 315.7L586 316.3L588.2 317L590.3 317.6L592.5 318.3L594.7 318.9L596.8 319.6L599 320.2L601.2 320.9L603.3 321.6L605.5 322.2L607.7 322.9L609.8 323.5L612 324.2L614.2 324.8L616.3 325.5L618.5 326.2L620.7 326.8L622.8 327.5L625 328.1L627.2 328.8L629.3 329.4L631.5 330.1L633.7 330.7L635.8 331.4L638 332.1L640.2 332.7L642.3 333.4L644.5 334L646.7 334.7L648.8 335.3L651 336L653.2 336.7L655.3 337.3L657.5 338L659.7 338.6L661.8 339.3L664 339.9L666.2 340.6L668.3 341.2L670.5 341.9L672.7 342.6L674.8 343.2L677 343.9L679.2 344.5L681.3 345.2L683.5 345.8L685.7 346.5L687.8 347.1L690 347.8"/>
  <circle class="fa" cx="553" cy="306.3" r="4.5"/>
  <text x="562" y="299.3">0.87 nb at 10 GeV</text>
  <text class="t2" x="560" y="392" text-anchor="middle">collision energy √s (GeV)</text>
  <text class="t2" x="384" y="254">σ (nb)</text>
</svg>
<figcaption>A complete calculation in miniature: $e^+e^-\to\mu^+\mu^-$. One interaction term fixes the vertex, two vertices and a propagator make the diagram, squaring it gives the angular distribution, and integrating over angles gives $\sigma = 4\pi\alpha^2/3s$, or 0.87 nb at a collision energy of 10 GeV. The plot is photon exchange only, which is a good approximation well below the $Z$ mass.</figcaption>
</figure>

This is the lowest order. Diagrams with closed loops are the quantum corrections, and most of the machinery of the subject exists to compute them and to make sense of the infinities they contain:

```mermaid
graph TD
    SYM["Symmetries"] --> LAG["Lagrangian"]
    LAG --> RULES["Feynman rules"]
    RULES --> TREE["Tree diagrams"]
    RULES --> LOOPS["Loop diagrams"]
    LOOPS --> RENORM["Renormalize, run couplings"]
    TREE --> AMP["Amplitude"]
    RENORM --> AMP
    AMP --> OBS["Cross-sections, decay rates, g-2"]
    LAG -->|"strong coupling"| LAT["Lattice simulation"]
    LAT --> OBS
```

**Conventions used on these pages.** Natural units $\hbar = c = 1$. Mostly-minus metric $\mathrm{diag}(+,-,-,-)$, so on-shell momenta satisfy $p^2 = m^2$. Relativistic state normalization $\langle\mathbf{p}|\mathbf{q}\rangle = 2E_p(2\pi)^3\delta^3(\mathbf{p}-\mathbf{q})$. These are the conventions of Peskin & Schroeder and Schwartz.

## Pages in This Section

| | Page | What you can do after reading it | Needs |
|---|------|--------|-----------|
| 1 | [Canonical Quantization](qft-quantization.html) | turn a classical field into particles; derive the propagators for spin 0, 1/2 and 1 | the quantum harmonic oscillator, special relativity |
| 2 | [Path Integrals & Methods](qft-methods.html) | derive and use Feynman rules; compute a tree-level cross-section; read a loop calculation | 1 |
| 3 | [Renormalization & the RG](renormalization.html) | handle divergent loops; run a coupling between scales; decide which interactions matter at low energy | 2 |
| 4 | [Gauge Theories & the Standard Model](gauge-and-standard-model.html) | build QED, QCD and the electroweak theory from local symmetry; derive the $W$ and $Z$ masses | 1; parts of 2 and 3 |
| 5 | [Modern Frontiers](qft-frontiers.html) | follow current work on amplitudes, holography, anomalies and quantum gravity | all of the above |

A reader who mainly wants to know what the forces are can go straight from page 1 to page 4 and return for the loops.

## Status of the Theory

As of December 2026:

- **Electron magnetic moment.** Measured to 0.13 parts per trillion and matched by QED through five loops. The comparison is limited by how well $\alpha$ is known from other experiments.
- **Muon magnetic moment.** The final Fermilab measurement (2025) and the current Standard Model prediction agree. The earlier discrepancy went away when the prediction switched to lattice QCD for its hadronic part, and the older electron-positron data have not yet been reconciled with it. See [precision status](renormalization.html#precision-status-2026).
- **$W$ mass.** The world average, $80.3625 \pm 0.0077$ GeV, agrees with the Standard Model. The 2022 CDF result does not agree with either and is left out of the average. See [current status](gauge-and-standard-model.html#current-status-2026).
- **Strong coupling.** Its running is confirmed from about 1 GeV to several TeV, with $\alpha_s(M_Z) = 0.1180 \pm 0.0009$.
- **Higgs boson.** Its couplings to $W$, $Z$ and the third generation agree with the Standard Model within 5 to 20%. Its self-coupling is barely constrained.

**Open problems.** Neutrino masses, dark matter, the baryon asymmetry, the smallness of the Higgs mass ([hierarchy problem](renormalization.html#open-problems)) and of the cosmological constant, the strong CP problem and quantum gravity all lie outside the Standard Model. On the mathematical side, no interacting four-dimensional QFT has been constructed rigorously, and the Yang-Mills mass gap remains a Millennium Prize problem.

## Further Reading

- M. Peskin and D. Schroeder, *An Introduction to Quantum Field Theory* (1995). The standard graduate text, and the source of the conventions used here.
- M. Schwartz, *Quantum Field Theory and the Standard Model* (2014). A modern treatment with strong coverage of effective theory and renormalization.
- M. Srednicki, *Quantum Field Theory* (2007). Built around the path integral; uses the mostly-plus metric.
- A. Zee, *Quantum Field Theory in a Nutshell* (2nd ed., 2010). A conceptual first pass.
- S. Weinberg, *The Quantum Theory of Fields*, vols. I-III (1995-2000). Derives QFT from symmetry and the S-matrix.
- D. Tong, *Lectures on Quantum Field Theory* (Cambridge, freely available online). A concise introduction.

## See also

- [Quantum Mechanics](quantum-mechanics/): the non-relativistic theory that QFT generalizes.
- [Special Relativity](relativity/special-relativity.html): the Lorentz symmetry that constrains every field theory.
- [Particle Physics & Detectors](nuclear-and-particle/particle.html): the experimental side of the same subject.
- [Statistical Mechanics](statistical-mechanics/): the Euclidean path integral as a partition function.
