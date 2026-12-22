---
layout: docs
title: "Condensed Matter: Superconductivity, Quantum Hall & Topological Phases"
description: "Phases that exist only because many particles act together: superconductors, quantum Hall fluids, topological insulators, skyrmions, correlated metals and soft matter."
permalink: /docs/physics/condensed-matter/emergent-phases.html
---

A superconductor, a quantum Hall plateau and a topological insulator have no counterpart in a single atom. Each exists only because very many particles act together, and each has a property fixed far more precisely than the material that hosts it: exactly zero resistance, or a Hall conductance quantized to parts in $10^{10}$. This page explains where that rigidity comes from, phase by phase, and gives the experimental status of the headline claims as of December 2026.

The full field-theoretic machinery is on [Graduate-Level Formalism](advanced-formalism.html). The role of disorder in the quantum Hall effect is on [Disorder & Localization](disorder-and-localization.html).

## Organizing principles

Landau's paradigm classifies phases by **spontaneous symmetry breaking**: a magnet
breaks spin-rotation symmetry, a crystal breaks translation symmetry, a
superconductor breaks the U(1) phase symmetry of the electron wavefunction, and
each is described by a local order parameter. Since the discovery of the quantum
Hall effect in 1980 it has been clear that this is not the whole story. Some
gapped phases differ not in any local order parameter but in a global,
quantized property of their ground-state wavefunction, and that difference can
only change if the energy gap closes.

```mermaid
flowchart TD
    G["Gapped phases of matter"] --> SSB["Symmetry breaking<br/>local order parameter<br/>(magnets, crystals, superfluids, superconductors)"]
    G --> SRE["Short-range entangled,<br/>no symmetry breaking"]
    G --> LRE["Long-range entangled:<br/>intrinsic topological order"]
    SRE --> TRIV["Trivial insulators<br/>(adiabatically connected to a product state)"]
    SRE --> INV["Invertible topological phases<br/>no symmetry needed<br/>(integer QH, Chern insulators)"]
    SRE --> SPT["Symmetry-protected topological<br/>(Z2 topological insulators, Haldane chain)"]
    LRE --> TO["Fractionalized phases with anyons<br/>(fractional QH, Z2 spin liquids)"]
```

Gapless phases (metals, Dirac and Weyl semimetals, critical points) sit outside
this chart and are classified by the topology of their Fermi surfaces or band
touchings. The recurring theme is the **bulk-boundary correspondence**: a
nontrivial bulk invariant forces gapless states on the boundary, which is what
most experiments detect.

## Superconductivity

Superconductivity was discovered by Kamerlingh Onnes in 1911 in mercury below
4.2 K. It is a thermodynamic phase with a set of sharply defined properties:

| Property | Observation | Explanation |
|---|---|---|
| Zero dc resistance | Persistent currents in rings show no measurable decay over years | Phase-coherent condensate; dissipation requires phase slips |
| Meissner effect | Magnetic field expelled from the bulk on cooling, not just frozen in | A thermodynamic state, not merely a perfect conductor |
| Flux quantization | Flux through a ring is $n\,\Phi_0$, $\Phi_0 = h/2e \approx 2.068\times 10^{-15}$ Wb | Single-valued pair wavefunction of charge $2e$ |
| Energy gap | Exponential specific heat and thermal conductivity; tunneling gap $2\Delta$ | Pairing gap in the excitation spectrum |
| Isotope effect | $T_c \propto M^{-1/2}$ in many elements | Lattice vibrations mediate the attraction |

### London equations

The London brothers (1935) described the electrodynamics with a supercurrent
proportional to the vector potential, $\mathbf{j}_s = -(n_se^2/m)\mathbf{A}$.
Combined with Ampère's law this gives

$$\nabla^2\mathbf{B} = \frac{\mathbf{B}}{\lambda_L^2}, \qquad \lambda_L = \sqrt{\frac{m}{\mu_0 n_s e^2}},$$

so a field decays exponentially over the **London penetration depth** $\lambda_L$,
typically 50-500 nm. This is the Meissner effect.

### Ginzburg-Landau theory and the two types of superconductor

Ginzburg-Landau (GL) theory (1950) writes the free energy near $T_c$ in terms of a
complex order parameter $\psi(\mathbf{r})$, with $|\psi|^2$ the superfluid density:

$$F = \int d^3r\left[\alpha|\psi|^2 + \frac{\beta}{2}|\psi|^4 + \frac{1}{2m^*}\left|(-i\hbar\nabla - 2e\mathbf{A})\psi\right|^2 + \frac{B^2}{2\mu_0}\right], \qquad \alpha \propto T - T_c .$$

Two lengths emerge: the **coherence length** $\xi = \hbar/\sqrt{2m^\ast|\alpha|}$, over
which $\psi$ can vary, and the **penetration depth** $\lambda$, over which fields
are screened. Their ratio, the GL parameter $\kappa = \lambda/\xi$, divides
superconductors into two classes:

| | Type I | Type II |
|---|---|---|
| Criterion | $\kappa < 1/\sqrt{2}$ | $\kappa > 1/\sqrt{2}$ |
| Normal-superconductor interface energy | positive | negative |
| Behaviour in a field | Complete Meissner state up to $H_c$, then normal | Meissner below $H_{c1}$; vortex (mixed) state between $H_{c1}$ and $H_{c2}$; normal above $H_{c2}$ |
| Examples | Al ($T_c$ 1.2 K), Pb (7.2 K), Hg | Nb (9.3 K), NbTi, Nb₃Sn (18 K), MgB₂ (39 K), cuprates, iron pnictides |

In the mixed state, flux enters as **Abrikosov vortices**, each carrying one flux
quantum $\Phi_0$ around a normal core of radius $\sim\xi$, and they arrange into a
triangular lattice. The upper critical field is $\mu_0H_{c2} = \Phi_0/(2\pi\xi^2)$, the
field at which vortex cores begin to overlap. A coherence length of 3.6 nm, typical of
Nb₃Sn, gives 25 T; the 1.5 nm of a cuprate gives nearly 150 T.

A current pushes vortices sideways, and a moving vortex dissipates. Zero resistance in the
mixed state therefore requires defects that **pin** the vortices. That is why useful wires
(NbTi, Nb₃Sn, REBCO tapes) are deliberately full of defects.

<figure class="fig">
<svg viewBox="0 0 760 320" role="img" aria-label="Left: field-temperature phase diagram of a type II superconductor. Right: order parameter and magnetic field across a single vortex">
  <path class="grid" d="M56 36L56 262"/>
  <text class="t2" x="56" y="281" text-anchor="middle">0</text>
  <path class="grid" d="M206 36L206 262"/>
  <text class="t2" x="206" y="281" text-anchor="middle">0.5</text>
  <path class="grid" d="M356 36L356 262"/>
  <text class="t2" x="356" y="281" text-anchor="middle">1</text>
  <path class="axis" d="M56 262L356 262"/>
  <path class="axis" d="M56 36L56 262"/>
  <text class="t2" x="206" y="303" text-anchor="middle">temperature T / T<tspan dy="3">c</tspan></text>
  <text class="t2" x="22" y="24">field H</text>
  <path class="w1" d="M56 52.7L61.1 52.8L66.2 53L71.3 53.3L76.3 53.7L81.4 54.2L86.5 54.9L91.6 55.7L96.7 56.6L101.8 57.6L106.8 58.8L111.9 60L117 61.4L122.1 62.9L127.2 64.5L132.3 66.3L137.4 68.1L142.4 70.1L147.5 72.2L152.6 74.4L157.7 76.8L162.8 79.3L167.9 81.8L172.9 84.5L178 87.4L183.1 90.3L188.2 93.4L193.3 96.6L198.4 99.9L203.5 103.3L208.5 106.8L213.6 110.5L218.7 114.3L223.8 118.2L228.9 122.2L234 126.4L239.1 130.6L244.1 135L249.2 139.5L254.3 144.2L259.4 148.9L264.5 153.8L269.6 158.8L274.6 163.9L279.7 169.1L284.8 174.5L289.9 179.9L295 185.5L300.1 191.2L305.2 197.1L310.2 203L315.3 209.1L320.4 215.3L325.5 221.6L330.6 228L335.7 234.6L340.7 241.3L345.8 248.1L350.9 255L356 262L356 262L350.9 260.5L345.8 258.9L340.7 257.4L335.7 256L330.6 254.5L325.5 253.1L320.4 251.7L315.3 250.4L310.2 249L305.2 247.7L300.1 246.4L295 245.2L289.9 243.9L284.8 242.7L279.7 241.6L274.6 240.4L269.6 239.3L264.5 238.2L259.4 237.1L254.3 236.1L249.2 235.1L244.1 234.1L239.1 233.1L234 232.2L228.9 231.3L223.8 230.4L218.7 229.5L213.6 228.7L208.5 227.9L203.5 227.1L198.4 226.3L193.3 225.6L188.2 224.9L183.1 224.2L178 223.6L172.9 223L167.9 222.4L162.8 221.8L157.7 221.3L152.6 220.7L147.5 220.2L142.4 219.8L137.4 219.3L132.3 218.9L127.2 218.6L122.1 218.2L117 217.9L111.9 217.6L106.8 217.3L101.8 217L96.7 216.8L91.6 216.6L86.5 216.4L81.4 216.3L76.3 216.2L71.3 216.1L66.2 216L61.1 216L56 216Z"/>
  <path class="w2" d="M56 216L61.1 216L66.2 216L71.3 216.1L76.3 216.2L81.4 216.3L86.5 216.4L91.6 216.6L96.7 216.8L101.8 217L106.8 217.3L111.9 217.6L117 217.9L122.1 218.2L127.2 218.6L132.3 218.9L137.4 219.3L142.4 219.8L147.5 220.2L152.6 220.7L157.7 221.3L162.8 221.8L167.9 222.4L172.9 223L178 223.6L183.1 224.2L188.2 224.9L193.3 225.6L198.4 226.3L203.5 227.1L208.5 227.9L213.6 228.7L218.7 229.5L223.8 230.4L228.9 231.3L234 232.2L239.1 233.1L244.1 234.1L249.2 235.1L254.3 236.1L259.4 237.1L264.5 238.2L269.6 239.3L274.6 240.4L279.7 241.6L284.8 242.7L289.9 243.9L295 245.2L300.1 246.4L305.2 247.7L310.2 249L315.3 250.4L320.4 251.7L325.5 253.1L330.6 254.5L335.7 256L340.7 257.4L345.8 258.9L350.9 260.5L356 262L56 262Z"/>
  <text class="th" x="146" y="153.2" text-anchor="middle">vortex state</text>
  <text class="t2" x="146" y="174.1" text-anchor="middle">flux enters as quanta h/2e</text>
  <text class="th" x="146" y="247.4" text-anchor="middle">Meissner state</text>
  <text class="th" x="305" y="84.1" text-anchor="middle">normal</text>
  <text x="254" y="132.3">H<tspan class="t2" dy="4">c2</tspan></text>
  <text x="296" y="236.9">H<tspan class="t2" dy="4">c1</tspan></text>
  <path class="grid" d="M430 262L740 262"/>
  <text class="t2" x="422" y="266.5" text-anchor="end">0</text>
  <path class="grid" d="M430 52.7L740 52.7"/>
  <text class="t2" x="422" y="57.2" text-anchor="end">1</text>
  <path class="grid" d="M430 36L430 262"/>
  <text class="t2" x="430" y="281" text-anchor="middle">−6</text>
  <path class="grid" d="M507.5 36L507.5 262"/>
  <text class="t2" x="507.5" y="281" text-anchor="middle">−3</text>
  <path class="grid" d="M585 36L585 262"/>
  <text class="t2" x="585" y="281" text-anchor="middle">0</text>
  <path class="grid" d="M662.5 36L662.5 262"/>
  <text class="t2" x="662.5" y="281" text-anchor="middle">3</text>
  <path class="grid" d="M740 36L740 262"/>
  <text class="t2" x="740" y="281" text-anchor="middle">6</text>
  <path class="axis" d="M430 262L740 262"/>
  <path class="axis" d="M430 36L430 262"/>
  <text class="t2" x="585" y="303" text-anchor="middle">distance from vortex axis, in units of ξ</text>
  <text class="t2" x="410" y="24">relative value</text>
  <path class="s1" d="M430 58.3L448.1 59.8L461 61.3L470 62.6L477.8 63.9L484.2 65.3L489.4 66.5L494.6 68L498.5 69.2L502.3 70.6L506.2 72.2L508.8 73.3L511.4 74.5L514 75.9L516.5 77.4L519.1 79L521.7 80.8L524.3 82.7L526.9 84.8L528.2 86L529.5 87.2L530.8 88.4L532 89.8L533.3 91.1L534.6 92.6L535.9 94.1L537.2 95.8L538.5 97.5L539.8 99.2L541.1 101.1L542.4 103.1L543.7 105.2L545 107.4L546.2 109.7L547.5 112.2L548.8 114.8L550.1 117.5L551.4 120.4L552.7 123.4L554 126.6L555.3 130L556.6 133.5L557.9 137.3L559.2 141.2L560.5 145.3L561.8 149.6L563 154.2L564.3 159L565.6 164L566.9 169.2L568.2 174.6L569.5 180.3L570.8 186.2L572.1 192.2L574.7 205L577.2 218.6L579.8 232.7L585 262L590.2 232.7L592.8 218.6L595.3 205L597.9 192.2L599.2 186.2L600.5 180.3L601.8 174.6L603.1 169.2L604.4 164L605.7 159L607 154.2L608.2 149.6L609.5 145.3L610.8 141.2L612.1 137.3L613.4 133.5L614.7 130L616 126.6L617.3 123.4L618.6 120.4L619.9 117.5L621.2 114.8L622.5 112.2L623.8 109.7L625 107.4L626.3 105.2L627.6 103.1L628.9 101.1L630.2 99.2L631.5 97.5L632.8 95.8L634.1 94.1L635.4 92.6L636.7 91.1L638 89.8L639.2 88.4L640.5 87.2L641.8 86L643.1 84.8L645.7 82.7L648.3 80.8L650.9 79L653.5 77.4L656 75.9L658.6 74.5L661.2 73.3L663.8 72.2L667.7 70.6L671.5 69.2L675.4 68L680.6 66.5L685.8 65.3L692.2 63.9L701.2 62.4L712.9 60.8L729.7 59.1L740 58.3"/>
  <path class="s2" d="M430 239.1L436.5 236.7L441.6 234.6L446.8 232.3L452 229.8L457.1 227.1L461 225L464.9 222.6L468.8 220.1L472.6 217.5L476.5 214.7L480.4 211.6L484.2 208.4L488.1 205L492 201.3L494.6 198.7L497.2 196.1L499.8 193.2L502.3 190.3L504.9 187.2L507.5 184L510.1 180.7L512.7 177.2L515.2 173.5L517.8 169.7L520.4 165.8L523 161.7L525.6 157.4L528.2 152.9L530.8 148.3L534.6 141L538.5 133.4L542.4 125.4L547.5 114.3L557.9 91.2L561.8 82.8L564.3 77.4L566.9 72.3L568.2 69.8L569.5 67.5L570.8 65.4L572.1 63.3L573.4 61.4L574.7 59.7L576 58.1L577.2 56.7L578.5 55.5L579.8 54.5L581.1 53.8L582.4 53.2L583.7 52.9L585 52.7L586.3 52.9L587.6 53.2L588.9 53.8L590.2 54.5L591.5 55.5L592.8 56.7L594 58.1L595.3 59.7L596.6 61.4L597.9 63.3L599.2 65.4L600.5 67.5L601.8 69.8L603.1 72.3L605.7 77.4L608.2 82.8L618.6 105.7L625 119.9L628.9 128.1L632.8 136L636.7 143.5L639.2 148.3L641.8 152.9L644.4 157.4L647 161.7L649.6 165.8L652.2 169.7L654.8 173.5L657.3 177.2L659.9 180.7L662.5 184L665.1 187.2L667.7 190.3L670.2 193.2L672.8 196.1L675.4 198.7L679.3 202.6L683.2 206.2L687 209.5L690.9 212.7L694.8 215.6L698.7 218.4L702.5 221L706.4 223.4L710.3 225.7L715.5 228.5L720.6 231.1L725.8 233.5L731 235.7L737.4 238.2L740 239.1"/>
  <text x="688.3" y="54.8">|ψ|</text>
  <text x="688.3" y="199.2">field B</text>
  <path class="edge dash" d="M585 262L585 42.3"/>
</svg>
<figcaption>Left: between the two critical fields it is cheaper to admit flux in quanta than to expel all of it. Right: one vortex for κ = 3 (Clem’s variational solution). Pairing is lost over about ξ, while the field spreads over λ = 3ξ. The lower critical field is drawn larger than in real high-κ materials, where it is a small fraction of the upper one.</figcaption>
</figure>

### BCS theory

The microscopic theory of Bardeen, Cooper, and Schrieffer (1957) rests on
Cooper's observation that a filled Fermi sea is unstable to pairing under *any*
net attraction, however weak. In conventional superconductors the attraction is
phonon-mediated: an electron distorts the lattice, and the slowly relaxing
distortion attracts a second electron. Pairs form between time-reversed states
$(\mathbf{k}\uparrow, -\mathbf{k}\downarrow)$ within the Debye energy
$\hbar\omega_D$ of the Fermi surface. The ground state is a coherent
superposition of pair occupancies,

$$|\text{BCS}\rangle = \prod_{\mathbf{k}}\left(u_{\mathbf{k}} + v_{\mathbf{k}}\,c_{\mathbf{k}\uparrow}^\dagger c_{-\mathbf{k}\downarrow}^\dagger\right)|0\rangle, \qquad |u_{\mathbf{k}}|^2 + |v_{\mathbf{k}}|^2 = 1,$$

whose excitations are Bogoliubov quasiparticles with energy
$E_{\mathbf{k}} = \sqrt{\xi_{\mathbf{k}}^2 + |\Delta_{\mathbf{k}}|^2}$, where
$\xi_{\mathbf{k}}$ is the band energy measured from the Fermi level. The gap is
determined self-consistently by the **gap equation**

$$\Delta_{\mathbf{k}} = -\sum_{\mathbf{k}'}V_{\mathbf{k}\mathbf{k}'}\,\frac{\Delta_{\mathbf{k}'}}{2E_{\mathbf{k}'}}\tanh\frac{E_{\mathbf{k}'}}{2k_BT}.$$

For a constant attraction $V$ within $\hbar\omega_D$ of the Fermi surface and
density of states $N(0)$ per spin, BCS theory gives universal weak-coupling
results:

| Quantity | BCS result |
|---|---|
| Critical temperature | $k_BT_c = 1.13\,\hbar\omega_D\,e^{-1/N(0)V}$ |
| Zero-temperature gap | $\Delta(0) = 1.764\,k_BT_c$, i.e. $2\Delta(0)/k_BT_c \approx 3.53$ |
| Gap near $T_c$ | $\Delta(T) \approx 3.06\,k_BT_c\sqrt{1 - T/T_c}$ |
| Specific-heat jump | $\Delta C/\gamma T_c \approx 1.43$ |
| Pippard coherence length | $\xi_0 = \hbar v_F/(\pi\Delta(0))$ |

<figure class="fig">
<svg viewBox="0 0 760 316" role="img" aria-label="Left: BCS gap against temperature. Right: BCS quasiparticle density of states with peaks at plus and minus the gap">
  <path class="grid" d="M60 260L360 260"/>
  <text class="t2" x="52" y="264.5" text-anchor="end">0</text>
  <path class="grid" d="M60 159.1L360 159.1"/>
  <text class="t2" x="52" y="163.6" text-anchor="end">0.5</text>
  <path class="grid" d="M60 58.2L360 58.2"/>
  <text class="t2" x="52" y="62.7" text-anchor="end">1</text>
  <path class="grid" d="M60 34L60 260"/>
  <text class="t2" x="60" y="279" text-anchor="middle">0</text>
  <path class="grid" d="M190.4 34L190.4 260"/>
  <text class="t2" x="190.4" y="279" text-anchor="middle">0.5</text>
  <path class="grid" d="M320.9 34L320.9 260"/>
  <text class="t2" x="320.9" y="279" text-anchor="middle">1</text>
  <path class="axis" d="M60 260L360 260"/>
  <path class="axis" d="M60 34L60 260"/>
  <text class="t2" x="210" y="301" text-anchor="middle">T / T<tspan dy="3">c</tspan></text>
  <text class="t2" x="16" y="22">Δ(T) / Δ(0)</text>
  <path class="s1" d="M67.8 58.2L99.1 58.2L114.8 58.3L122.6 58.3L130.4 58.5L138.3 58.8L146.1 59.3L153.9 59.9L161.7 60.9L169.6 62.1L177.4 63.6L185.2 65.5L193 67.7L200.9 70.4L208.7 73.4L216.5 77L224.3 81L232.2 85.7L240 90.9L247.8 96.8L255.7 103.4L263.5 111L271.3 119.5L279.1 129.2L287 140.5L294.8 153.8L296.2 156.4L297.5 159.1L298.9 161.9L300.3 164.8L301.6 167.8L303 170.9L304.4 174.2L305.8 177.7L307.1 181.4L308.5 185.2L309.9 189.3L311.3 193.8L312.6 198.5L314 203.8L315.4 209.6L316.8 216.3L318.1 224.2L319.5 234.6L320.9 260L360 260"/>
  <path class="s2 dash" d="M221.7 43.6L228.5 51L235.2 58.8L241.9 66.8L246.9 73.1L252 79.6L257 86.3L262.1 93.3L265.4 98.1L268.8 103.1L272.1 108.3L275.5 113.6L278.9 119.1L282.2 124.9L285.6 130.9L288.9 137.2L290.6 140.5L292.3 143.8L294 147.3L295.7 150.9L297.3 154.6L299 158.4L300.7 162.4L302.4 166.5L304.1 170.9L305.7 175.5L307.4 180.3L309.1 185.4L310.8 191L312.5 197L314.1 203.6L315.8 211.2L317.5 220.2L319.2 231.8L320.9 260"/>
  <text x="91.3" y="82.4">numerical solution</text>
  <text class="t2" x="169.6" y="49.1" text-anchor="end">1.74 √(1 − T/T<tspan dy="3">c</tspan><tspan dy="-3">)</tspan></text>
  <path class="grid" d="M440 260L740 260"/>
  <text class="t2" x="432" y="264.5" text-anchor="end">0</text>
  <path class="grid" d="M440 203.5L740 203.5"/>
  <text class="t2" x="432" y="208" text-anchor="end">1</text>
  <path class="grid" d="M440 147L740 147"/>
  <text class="t2" x="432" y="151.5" text-anchor="end">2</text>
  <path class="grid" d="M440 90.5L740 90.5"/>
  <text class="t2" x="432" y="95" text-anchor="end">3</text>
  <path class="grid" d="M440 34L740 34"/>
  <text class="t2" x="432" y="38.5" text-anchor="end">4</text>
  <path class="grid" d="M440 34L440 260"/>
  <text class="t2" x="440" y="279" text-anchor="middle">−3</text>
  <path class="grid" d="M490 34L490 260"/>
  <text class="t2" x="490" y="279" text-anchor="middle">−2</text>
  <path class="grid" d="M540 34L540 260"/>
  <text class="t2" x="540" y="279" text-anchor="middle">−1</text>
  <path class="grid" d="M590 34L590 260"/>
  <text class="t2" x="590" y="279" text-anchor="middle">0</text>
  <path class="grid" d="M640 34L640 260"/>
  <text class="t2" x="640" y="279" text-anchor="middle">1</text>
  <path class="grid" d="M690 34L690 260"/>
  <text class="t2" x="690" y="279" text-anchor="middle">2</text>
  <path class="grid" d="M740 34L740 260"/>
  <text class="t2" x="740" y="279" text-anchor="middle">3</text>
  <path class="axis" d="M440 260L740 260"/>
  <path class="axis" d="M440 34L440 260"/>
  <text class="t2" x="590" y="301" text-anchor="middle">energy from E<tspan class="t2" dy="3">F</tspan><tspan dy="-3"> / Δ</tspan></text>
  <text class="t2" x="396" y="22">N(E) / N(0)</text>
  <path class="s1" d="M440 200.1L448 199.6L455.4 199.1L462.1 198.6L468.4 198L474.1 197.4L479.4 196.7L484.2 195.9L488.7 195L492.8 194.1L496.6 193.1L498.3 192.6L500 192L501.7 191.5L503.2 190.9L504.7 190.3L506.2 189.6L507.5 188.9L508.9 188.3L510.1 187.5L511.4 186.8L512.5 186L513.7 185.2L514.7 184.4L515.8 183.6L516.7 182.7L517.7 181.8L518.6 180.8L519.5 179.9L520.3 178.9L521.1 177.9L521.9 176.8L522.6 175.7L523.3 174.6L524 173.4L524.7 172.2L525.9 169.7L527 167.1L528.1 164.3L529 161.3L529.9 158.2L530.7 154.9L531.4 151.4L532.1 147.8L532.8 143.9L533.6 137.8L534.4 131.2L535 124.1L535.8 113.8L536.4 102.5L537.1 86.8L537.8 61.7L538.3 36.8"/>
  <path class="s1" d="M641.7 36.8L642.3 65.5L642.9 86.8L643.6 102.5L644.2 113.8L645 124.1L645.6 131.2L646.4 137.8L647.2 143.9L647.9 147.8L648.6 151.4L649.3 154.9L650.1 158.2L651 161.3L651.9 164.3L653 167.1L654.1 169.7L655.3 172.2L656 173.4L656.7 174.6L657.4 175.7L658.1 176.8L658.9 177.9L659.7 178.9L660.5 179.9L661.4 180.8L662.3 181.8L663.3 182.7L664.2 183.6L665.3 184.4L666.3 185.2L667.5 186L668.6 186.8L669.9 187.5L671.1 188.3L672.5 188.9L673.8 189.6L675.3 190.3L676.8 190.9L678.3 191.5L680 192L681.7 192.6L683.4 193.1L687.2 194.1L691.3 195L695.8 195.9L700.6 196.7L705.9 197.4L711.6 198L717.9 198.6L724.6 199.1L732 199.6L740 200.1"/>
  <path class="s1" d="M540 260L640 260"/>
  <path class="grid dash" d="M440 203.5L740 203.5"/>
  <text class="t2" x="590" y="240.2" text-anchor="middle">no states</text>
  <text x="590" y="141.3" text-anchor="middle">2Δ</text>
  <path class="edge" d="M590 149.8L545.6 149.8"/>
  <path class="head" d="M540 149.8L547.3 146.6L547.3 153.1Z"/>
  <path class="edge" d="M590 149.8L634.4 149.8"/>
  <path class="head" d="M640 149.8L632.7 153.1L632.7 146.6Z"/>
</svg>
<figcaption>Two weak-coupling BCS predictions with no adjustable parameters once T<sub>c</sub> is known. The gap opens with a square-root onset and is nearly flat below T<sub>c</sub>/2. The states removed from inside the gap pile up at its edges, which is what tunneling spectra show.</figcaption>
</figure>

For aluminium, $T_c = 1.2$ K gives $\Delta(0) = 0.18$ meV, so a photon needs a frequency
$2\Delta/h \approx 88$ GHz to break a pair. Aluminium qubits run near 5 GHz, far below that.

The function $e^{-1/N(0)V}$ has no power series in $V$, which is why pairing is invisible
to perturbation theory at any order. Coherence lengths range from about 1.6 μm in aluminium to 1-2
nm in cuprates. Strong electron-phonon coupling (Pb, Hg, hydrides) is treated by
**Eliashberg theory**, which raises $2\Delta/k_BT_c$ above 3.53. The Anderson-Higgs
mechanism, by which the photon acquires a mass inside a superconductor, is the
condensed-matter prototype of the Higgs mechanism of particle physics.

### Josephson effects and superconducting circuits

Two superconductors separated by a thin barrier (an insulator, normal metal, or
constriction) exchange Cooper pairs coherently. Josephson (1962) predicted:

$$I = I_c\sin\varphi \quad (\text{dc effect}), \qquad \frac{d\varphi}{dt} = \frac{2eV}{\hbar} \quad (\text{ac effect}),$$

where $\varphi$ is the phase difference across the junction. A dc supercurrent
flows with no voltage; a dc voltage $V$ produces an alternating current at
$f = 2eV/h \approx 483.6\ \text{GHz per mV}$. Irradiating a junction with microwaves
produces constant-voltage Shapiro steps at $V_n = nhf/2e$, which since the 2019 SI
redefinition (exact $e$ and $h$) realize the volt.

Josephson junctions are the active element of superconducting electronics:

- **SQUIDs.** Two junctions in a loop form an interferometer whose critical current oscillates with period $\Phi_0$ in the enclosed flux, giving magnetometers sensitive to below $10^{-6}\,\Phi_0/\sqrt{\text{Hz}}$, used in materials characterization, geophysics, and magnetoencephalography.
- **Superconducting qubits.** The junction is a nonlinear, dissipationless inductor. Shunted by a capacitor it becomes an anharmonic oscillator whose lowest two levels form a qubit; the transmon, which operates with $E_J/E_C$ of order 50 to suppress charge noise, is the basis of most superconducting quantum processors. The 2025 Nobel Prize in Physics (Clarke, Devoret, Martinis) recognized the 1980s experiments demonstrating macroscopic quantum tunneling and energy quantization in such circuits.

### Unconventional superconductors

In conventional superconductors the gap is nodeless and has the full symmetry of
the crystal (s-wave). In **unconventional** superconductors the gap changes sign
over the Fermi surface, which usually signals a pairing mechanism based on
electronic (often spin-fluctuation) rather than phonon attraction.

<figure class="fig fig--wide">
<svg viewBox="0 0 860 470" role="img" aria-label="Superconducting critical temperature against year of discovery, separating ambient-pressure materials, high-pressure materials and retracted claims">
  <path class="grid" d="M58 406L738 406"/>
  <text class="t2" x="50" y="410.5" text-anchor="end">0</text>
  <path class="grid" d="M58 346L738 346"/>
  <text class="t2" x="50" y="350.5" text-anchor="end">50</text>
  <path class="grid" d="M58 286L738 286"/>
  <text class="t2" x="50" y="290.5" text-anchor="end">100</text>
  <path class="grid" d="M58 226L738 226"/>
  <text class="t2" x="50" y="230.5" text-anchor="end">150</text>
  <path class="grid" d="M58 166L738 166"/>
  <text class="t2" x="50" y="170.5" text-anchor="end">200</text>
  <path class="grid" d="M58 106L738 106"/>
  <text class="t2" x="50" y="110.5" text-anchor="end">250</text>
  <path class="grid" d="M58 46L738 46"/>
  <text class="t2" x="50" y="50.5" text-anchor="end">300</text>
  <path class="grid" d="M124.9 34L124.9 406"/>
  <text class="t2" x="124.9" y="425" text-anchor="middle">1920</text>
  <path class="grid" d="M236.4 34L236.4 406"/>
  <text class="t2" x="236.4" y="425" text-anchor="middle">1940</text>
  <path class="grid" d="M347.8 34L347.8 406"/>
  <text class="t2" x="347.8" y="425" text-anchor="middle">1960</text>
  <path class="grid" d="M459.3 34L459.3 406"/>
  <text class="t2" x="459.3" y="425" text-anchor="middle">1980</text>
  <path class="grid" d="M570.8 34L570.8 406"/>
  <text class="t2" x="570.8" y="425" text-anchor="middle">2000</text>
  <path class="grid" d="M682.3 34L682.3 406"/>
  <text class="t2" x="682.3" y="425" text-anchor="middle">2020</text>
  <path class="axis" d="M58 406L738 406"/>
  <path class="axis" d="M58 34L58 406"/>
  <text class="t2" x="14" y="22">critical temperature (K)</text>
  <path class="edge dash" d="M58 313.6L738 313.6"/>
  <text class="t2" x="69.1" y="306.6">liquid nitrogen, 77 K</text>
  <path class="edge dash" d="M58 54.4L738 54.4"/>
  <text class="t2" x="69.1" y="71.4">room temperature, 293 K</text>
  <circle class="f1" cx="74.7" cy="401" r="5"/>
  <text class="t2" x="82.7" y="395">Hg</text>
  <circle class="f1" cx="180.6" cy="395" r="5"/>
  <text class="t2" x="180.6" y="385">Nb</text>
  <circle class="f1" cx="314.4" cy="384.4" r="5"/>
  <text class="t2" x="294.4" y="374.4">Nb₃Sn</text>
  <circle class="f1" cx="420.3" cy="378.4" r="5"/>
  <text class="t2" x="400.3" y="395.4">Nb₃Ge</text>
  <circle class="f1" cx="492.8" cy="364" r="5"/>
  <text class="t2" x="412.8" y="359">La-Ba-Cu-O</text>
  <circle class="f1" cx="498.3" cy="295.6" r="5"/>
  <text class="t2" x="450.3" y="291.6">YBCO</text>
  <circle class="f1" cx="531.8" cy="246.4" r="5"/>
  <text class="t2" x="467.8" y="250.4">Hg-1223</text>
  <circle class="f1" cx="576.4" cy="359.2" r="5"/>
  <text class="t2" x="560.4" y="379.2">MgB₂</text>
  <circle class="f1" cx="615.4" cy="340" r="5"/>
  <text class="t2" x="585.4" y="330">SmFeAsO</text>
  <circle class="f1" cx="710.1" cy="330.4" r="5"/>
  <text class="t2" x="720.1" y="335.4">nickelate film</text>
  <circle class="f1" cx="715.7" cy="224.8" r="5"/>
  <text class="t2" x="725.7" y="229.8">Hg-1223, quenched</text>
  <path class="f2" d="M537.3 202.2L543.8 214.2L530.8 214.2Z"/>
  <text class="t2" x="415.3" y="203.2">Hg-1223, ~30 GPa</text>
  <path class="f2" d="M654.4 155.4L660.9 167.4L647.9 167.4Z"/>
  <text class="t2" x="554.4" y="166.4">H₃S, 150 GPa</text>
  <path class="f2" d="M676.7 99L683.2 111L670.2 111Z"/>
  <text class="t2" x="560.7" y="110">LaH₁₀, 170 GPa</text>
  <path class="f2" d="M715.1 283.8L721.6 295.8L708.6 295.8Z"/>
  <text class="t2" x="725.1" y="295.8">nickelate, 20+ GPa</text>
  <path class="f2" d="M717.4 78.6L723.9 90.6L710.9 90.6Z"/>
  <text class="t2" x="727.4" y="90.6">La-Sc-H, 250 GPa</text>
  <path class="edge" d="M676.3 54.4L688.3 66.4"/>
  <path class="edge" d="M676.3 66.4L688.3 54.4"/>
  <text class="t2" x="596.3" y="75">C-S-H 2020</text>
  <path class="edge" d="M693 47.2L705 59.2"/>
  <path class="edge" d="M693 59.2L705 47.2"/>
  <text class="t2" x="711" y="49.2">Lu-N-H 2023</text>
  <circle class="f1" cx="70" cy="453" r="5"/>
  <text class="t2" x="82" y="458">ambient pressure</text>
  <path class="f2" d="M222 446L228.5 458L215.5 458Z"/>
  <text class="t2" x="236" y="458">under high pressure (onset for La-Sc-H)</text>
  <path class="edge" d="M494 447L506 459"/>
  <path class="edge" d="M494 459L506 447"/>
  <text class="t2" x="514" y="458">paper retracted</text>
</svg>
<figcaption>Selected critical temperatures by year of report. Every point above 164 K needs well over a million atmospheres. The two crosses are room-temperature claims whose papers were withdrawn; LK-99 is not drawn because it is not a superconductor at any temperature.</figcaption>
</figure>

| Family | Discovered | Highest $T_c$ | Pairing / notes |
|---|---|---|---|
| Heavy fermions (CeCu₂Si₂, UPt₃, CeCoIn₅) | 1979 | ~2 K (Pu compounds ~18 K) | Near magnetic quantum critical points; UTe₂ (2019) a spin-triplet candidate |
| Cuprates (YBCO, Bi-2212, Hg-1223) | 1986 | 133 K stable at ambient pressure, ~164 K under pressure (both Hg-1223) | $d_{x^2-y^2}$ pairing established by phase-sensitive experiments. In 2026 a pressure-quenched Hg-1223 crystal kept 151 K at ambient pressure, but only metastably |
| Organics, Sr₂RuO₄ | 1980s, 1994 | ~1-14 K | Sr₂RuO₄, long thought chiral p-wave, was reassessed after 2019 NMR results |
| MgB₂ | 2001 | 39 K | Conventional phonon pairing, two distinct gaps |
| Iron pnictides and chalcogenides | 2008 | ~55 K bulk; higher reported in monolayer FeSe on SrTiO₃ | Sign-changing $s_\pm$ between electron and hole pockets |
| Hydrides under pressure (H₃S, LaH₁₀, La-Sc-H) | 2015 | ~250 K near 170 GPa (LaH₁₀); onset near 270 K in La-Sc-H at about 190-270 GPa | Conventional phonon pairing at strong coupling |
| Moiré and rhombohedral graphene | 2018 | ~1-3 K | Superconductivity near correlated insulators; chiral superconductivity reported in rhombohedral multilayers (2025) |
| Nickelates | 2019 (infinite-layer films) | ~80 K in La₃Ni₂O₇ above ~14 GPa (2023); up to 96 K in Sm-substituted crystals (2025) | Compressively strained bilayer films superconduct at ambient pressure: onset above 40 K at first (2025), about 63 K in later work |

### How close is room temperature? {#room-temperature-claims}

It depends on which claim is meant, because they rest on very different evidence.

| Claim | Evidence | Status, December 2026 |
|---|---|---|
| La-Sc-H, onset near 270 K at about 190-270 GPa | Three *Nature* papers published together on 16 December 2026. Zero resistance reached at up to 262 K, 243 K and 236 K on cooling; $T_c$ falls in a magnetic field; one group sees a shift with deuterium, another sees hysteresis from vortex pinning | The strongest case yet above 250 K. The groups disagree on the crystal structure, expulsion of flux (Meissner effect) has not been measured, and an earlier independent attempt failed to reproduce it |
| La-Sc-H at 298 K | An October 2025 preprint from the group behind one of those papers | The published version claims "above 270 K", and its best zero-resistance value on warming is 287 K |
| C-S-H at 288 K (2020) and Lu-N-H at 294 K (2023) | Resistance and susceptibility data that others could not reproduce | Both *Nature* papers retracted |
| LK-99 at ambient pressure (2023) | A resistance drop and partial levitation | Not a superconductor. The resistance drop came from a Cu₂S impurity ([more](experimental-techniques.html#combining-probes)) |

Two cautions apply to any new report. An **onset** temperature is where resistance starts to fall, and it can sit tens of kelvin above the temperature where resistance reaches zero. And zero resistance alone does not prove superconductivity: a bulk superconductor also expels flux and shows an anomaly in its specific heat, both extremely hard to measure on a sample tens of micrometres wide squeezed between diamonds. No material superconducts at room temperature and ambient pressure.

## Quantum Hall effects

Confine electrons to two dimensions, cool them to a few kelvin or below, and apply
a strong perpendicular magnetic field: the Hall resistance locks onto
$h/(\nu e^2)$ with $\nu$ an integer or a simple fraction, reproducible to parts in
$10^{10}$ regardless of sample geometry, material, or disorder. That precision is
the first laboratory signature of **topology** in a material: the Hall
conductance counts a topological invariant that cannot change under smooth
deformation. The von Klitzing constant $R_K = h/e^2 = 25\,812.807\,45\ldots\ \Omega$
is exact in the 2019 SI, and quantum Hall devices, increasingly made of graphene,
realize the ohm.

<figure class="fig">
<svg viewBox="0 0 760 400" role="img" aria-label="Hall resistance with quantized plateaus and longitudinal resistance with zeros, against magnetic field">
  <path class="grid" d="M64 84.8L724 84.8"/>
  <text class="t2" x="56" y="89.3" text-anchor="end">1</text>
  <path class="grid" d="M64 169.4L724 169.4"/>
  <text class="t2" x="56" y="173.9" text-anchor="end">1/2</text>
  <path class="grid" d="M64 197.6L724 197.6"/>
  <text class="t2" x="56" y="202.1" text-anchor="end">1/3</text>
  <path class="grid" d="M64 211.7L724 211.7"/>
  <text class="t2" x="56" y="216.2" text-anchor="end">1/4</text>
  <path class="axis" d="M64 254L724 254"/>
  <path class="axis" d="M64 34L64 254"/>
  <text class="t2" x="14" y="22">Hall resistance (h/e²)</text>
  <path class="edge dash" d="M64 254L712.4 48"/>
  <path class="s1" d="M104.5 241L105.8 241L106.2 240.9L106.6 240.5L107 240L107.4 239.9L109.5 239.9L109.9 239.8L110.7 238.8L111.1 238.7L113.6 238.6L114 238.5L114.4 238.3L114.9 237.7L115.3 237.3L115.7 237.1L118.6 237.1L119 237L119.4 236.9L119.8 236.6L120.2 236L120.6 235.5L121.1 235.3L121.5 235.2L124.8 235.2L125.2 235.2L125.6 235.1L126 234.9L126.4 234.5L127.3 233.4L127.7 233.1L128.1 232.9L128.9 232.9L132.6 232.8L133.5 232.7L133.9 232.6L134.3 232.4L134.7 232L135.5 230.8L135.9 230.4L136.3 230.1L136.8 230L137.6 229.9L143 229.8L143.8 229.7L144.2 229.6L144.6 229.4L145 229.2L145.4 228.8L146.7 227.1L147.1 226.6L147.5 226.3L147.9 226.1L148.3 226L149.2 225.9L157 225.7L157.8 225.6L158.2 225.6L158.7 225.4L159.1 225.2L159.5 225L159.9 224.6L160.3 224.2L162 221.9L162.4 221.5L162.8 221.1L163.2 220.8L163.6 220.6L164 220.5L164.9 220.3L176.8 220.1L178.1 219.9L178.9 219.7L179.7 219.4L180.2 219.1L180.6 218.9L181 218.5L181.4 218.1L182.2 217.1L183.9 214.7L184.7 213.7L185.1 213.4L185.5 213L185.9 212.7L186.8 212.3L187.6 212.1L188.8 211.9L207 211.6L209.1 211.3L210.3 211.1L211.1 210.8L212 210.5L212.8 210L213.6 209.4L214.5 208.7L215.3 207.8L216.5 206.1L219 202.6L219.8 201.6L220.7 200.8L221.5 200L222.3 199.4L223.1 199L224 198.6L225.2 198.3L227.3 197.9L252.5 197.6L261.6 197.2L264.9 196.8L266.9 196.3L268.6 195.8L270.2 195L271.5 194.3L272.7 193.4L274 192.4L275.2 191.1L276.9 189.2L283.5 179.9L285.1 177.8L286.8 176.1L288 174.9L289.3 173.9L290.9 172.9L292.6 172L294.6 171.2L297.5 170.5L303.3 169.8L328.5 169.4L353.7 169.3L378.9 168.7L389.3 167.7L395.5 166.5L400 165.1L403.7 163.6L407 162L410.3 160L413.6 157.5L416.9 154.6L420.7 150.8L424.8 145.9L439.3 125.4L446.3 115.7L450.8 110.1L455 105.7L458.7 102.2L462.4 99.3L466.5 96.5L471.1 94.1L476.5 91.8L483.1 89.8L493.4 87.7L518.6 85.7L543.8 85.1L569 84.9L594.2 84.8L619.4 84.8L644.7 84.8L669.9 84.8L695.1 84.8L720.3 84.8L724 84.8"/>
  <text x="515.6" y="75.8" text-anchor="middle">ν = 1</text>
  <text x="336.1" y="160.4" text-anchor="middle">ν = 2</text>
  <text x="237.7" y="189.6" text-anchor="middle">3</text>
  <text x="193.7" y="203.7" text-anchor="middle">4</text>
  <text class="t2" x="648.7" y="50.9" text-anchor="end">classical line B/ne</text>
  <path class="grid" d="M64 350L724 350"/>
  <text class="t2" x="56" y="354.5" text-anchor="end">0</text>
  <path class="grid" d="M64 291.8L724 291.8"/>
  <text class="t2" x="56" y="296.3" text-anchor="end">1/2</text>
  <path class="grid" d="M64 286L64 350"/>
  <text class="t2" x="64" y="369" text-anchor="middle">0</text>
  <path class="grid" d="M179.8 286L179.8 350"/>
  <text class="t2" x="179.8" y="369" text-anchor="middle">1</text>
  <path class="grid" d="M295.6 286L295.6 350"/>
  <text class="t2" x="295.6" y="369" text-anchor="middle">2</text>
  <path class="grid" d="M411.4 286L411.4 350"/>
  <text class="t2" x="411.4" y="369" text-anchor="middle">3</text>
  <path class="grid" d="M527.2 286L527.2 350"/>
  <text class="t2" x="527.2" y="369" text-anchor="middle">4</text>
  <path class="grid" d="M642.9 286L642.9 350"/>
  <text class="t2" x="642.9" y="369" text-anchor="middle">5</text>
  <path class="axis" d="M64 350L724 350"/>
  <path class="axis" d="M64 286L64 350"/>
  <text class="t2" x="394" y="391" text-anchor="middle">magnetic field (T), for n = 1.1 × 10¹¹ cm⁻²</text>
  <text class="t2" x="14" y="274">longitudinal resistance (h/e²)</text>
  <path class="s2" d="M104.5 350L105.4 350L105.8 349.9L106.6 349.6L107.4 349.9L107.8 350L108.7 350L109.1 350L109.5 349.9L110.3 349.6L110.7 349.7L111.1 349.8L111.6 349.9L112.8 350L113.6 349.9L114 349.8L114.4 349.6L114.9 349.5L115.7 349.8L116.1 349.9L117.3 350L118.2 349.9L118.6 349.9L119 349.8L119.8 349.4L120.2 349.4L121.1 349.7L121.5 349.8L122.3 349.9L123.9 350L124.8 349.9L125.2 349.8L125.6 349.6L126.4 349.3L126.8 349.2L127.3 349.3L128.1 349.7L128.5 349.8L129.3 349.9L131.4 349.9L132.6 349.8L133.5 349.6L134.7 349.1L135.1 349L135.5 349L136.8 349.6L137.6 349.8L138.8 349.9L141.3 349.9L142.5 349.8L143.4 349.7L144.2 349.4L145.4 348.8L145.9 348.6L146.3 348.6L146.7 348.7L148.3 349.4L149.2 349.7L150.4 349.8L153.7 349.9L155.8 349.8L157 349.6L157.8 349.4L158.7 349L160.3 348.2L160.7 348.1L161.1 348.1L161.6 348.1L162 348.2L164 349.1L165.3 349.5L166.9 349.7L171.9 349.9L174.8 349.7L176.4 349.5L177.7 349.2L178.9 348.7L181.4 347.5L182.2 347.2L182.6 347.1L183 347.1L183.5 347.1L183.9 347.2L184.7 347.5L187.2 348.6L188.8 349.1L190.9 349.5L196.7 349.8L202.9 349.6L206.2 349.2L208.3 348.8L210.3 348L215.3 345.7L216.1 345.4L216.9 345.2L217.8 345.2L218.6 345.3L219.4 345.5L224.8 347.8L227.3 348.5L230.6 349.2L240.1 349.7L252.1 349.3L257.8 348.6L262 347.7L265.3 346.7L269 345.1L275.6 341.6L277.3 341L278.5 340.6L279.7 340.4L281 340.3L282.2 340.4L283.5 340.6L285.1 341.1L295 345.3L299.6 346.8L305.8 348L321.5 349.3L346.7 349L365.7 347.4L377.7 345.2L386.8 342.7L395.5 339.4L406.6 333.8L421.5 325.5L426 323.4L429.8 322.1L433.1 321.3L436 321L438.9 320.9L442.2 321.2L445.9 321.9L451.2 323.5L474.4 333.1L488.4 337.9L505.8 342L530.6 345.2L555.8 346.8L581 347.4L606.2 347.5L631.4 347.1L656.6 346.4L681.8 345.3L707.1 343.9L724 342.6"/>
</svg>
<figcaption>Integer quantum Hall traces computed for a 2D electron gas in which each Landau level has one extended energy at its centre, with the semicircle relation between σ<sub>xx</sub> and σ<sub>xy</sub> at each transition. The classical line crosses every plateau at integer filling; the plateau’s width on either side is the range of field over which the Fermi level sits in localized states.</figcaption>
</figure>

### Landau levels

A perpendicular field $B$ quantizes the cyclotron motion of 2D electrons into
**Landau levels**

$$E_n = \hbar\omega_c\left(n + \tfrac{1}{2}\right), \qquad \omega_c = \frac{eB}{m^*},$$

each with degeneracy $eB/h$ per unit area (one state per flux quantum $h/e$). The
**filling factor** $\nu = nh/(eB)$ counts filled levels. In graphene the Dirac
dispersion gives instead $E_n = \pm v_F\sqrt{2e\hbar B|n|}$ with a zero-energy
level, producing plateaus at $\nu = \pm 2, \pm 6, \pm 10, \ldots$

Numbers at $B = 10$ T show why the effect needs cold samples. In GaAs ($m^* = 0.067\,m_e$)
the levels are $\hbar\omega_c = 17$ meV apart, about 200 K, and disorder broadening eats into
that. In graphene ($v_F \approx 10^6$ m/s) the first gap is 115 meV, about 1300 K, and the
effect survives to room temperature in strong fields.

### Integer quantum Hall effect

Discovered by von Klitzing in 1980 (Nobel Prize 1985). When $\nu$ integer levels
are filled the bulk is gapped and the Hall conductance is

$$\sigma_{xy} = \nu\,\frac{e^2}{h}, \qquad \sigma_{xx} = 0 .$$

Three complementary explanations exist:

- **Topology.** $\sigma_{xy}$ is $e^2/h$ times the sum of the Chern numbers of the filled bands (the TKNN formula), an integer by construction.
- **Edge states.** At the sample edge the confining potential bends Landau levels up through the Fermi energy, creating $\nu$ chiral edge channels that propagate in one direction only. Backscattering would require an electron to cross the sample, so transport along the edge is dissipationless and each channel contributes $e^2/h$ (Landauer-Büttiker).
- **Disorder.** Plateaus of finite width require **localized** states: as $B$ changes, the Fermi level moves through localized states that carry no current, so $\sigma_{xy}$ stays fixed. Only one energy per Landau level hosts extended states, where the plateau transition occurs (see [Disorder & Localization](disorder-and-localization.html#where-single-parameter-scaling-is-modified)).

### Fractional quantum Hall effect

Tsui, Störmer, and Gossard found a plateau at $\nu = 1/3$ in 1982 (Nobel Prize
1998, shared with Laughlin). At fractional filling the non-interacting picture
predicts a partially filled, massively degenerate level with no gap; the plateau
exists only because Coulomb interactions select a unique, incompressible
correlated state. Laughlin's wavefunction for $\nu = 1/m$ ($m$ odd),

$$\Psi_m = \prod_{i<j}(z_i - z_j)^m\,\exp\left(-\sum_i\frac{|z_i|^2}{4\ell_B^2}\right), \qquad \ell_B = \sqrt{\frac{\hbar}{eB}},$$

with $z = x + iy$, keeps electrons apart with an $m$-th order zero and is an
excellent approximation to the exact ground state. Its excitations are
**fractionally charged** quasiparticles of charge $e/m$ with **anyonic**
exchange statistics $\theta = \pi/m$.

| Milestone | Year |
|---|---|
| Even-denominator state at $\nu = 5/2$ observed; Moore-Read Pfaffian with non-abelian anyons proposed | 1987 / 1991 |
| Composite-fermion theory explains the sequence $\nu = p/(2p \pm 1)$ (Jain) | 1989 |
| Fractional charge $e/3$ measured by shot noise | 1997 |
| Half-integer thermal Hall conductance at $\nu = 5/2$, as expected for a non-abelian state | 2018 |
| Fractional quantum Hall states in graphene, including even-denominator states in bilayers | 2009 onward |
| Anyonic braiding statistics seen in Fabry-Pérot interferometry and anyon collision experiments at $\nu = 1/3$ | 2020 |

The composite-fermion picture (electrons bound to two flux quanta, moving in a
reduced effective field) and the Chern-Simons effective theory are developed on
[Graduate-Level Formalism](advanced-formalism.html#composite-fermions).
Non-abelian anyons at $\nu = 5/2$ and related states are the original motivation
for **topological quantum computation**, in which information is stored
nonlocally and processed by braiding. Braiding of *abelian* anyons has been seen;
braiding of non-abelian ones has not been demonstrated as of December 2026.

### Anomalous quantum Hall effects

A quantized Hall conductance needs broken time-reversal symmetry and nonzero
Chern number, not a magnetic field as such. Haldane showed in 1988 that a
honeycomb lattice with complex hoppings realizes a **Chern insulator** at zero
net field.

A lattice in a real magnetic field shows how much richer this is than a ladder of Landau
levels. When the flux per unit cell is a fraction $p/q$ of $h/e$, one band splits into $q$
subbands, and every gap carries its own Chern number, given by the integer solutions of
$r = q\,s + p\,t$ for the $r$-th gap (TKNN, 1982). Moiré superlattices have cells large enough
to reach this regime with laboratory fields.

{% include lab.html id="hofstadter" title="Hofstadter butterfly" caption="Click anywhere on the butterfly to choose a flux and a Fermi energy; the right panel shows the Hall conductance across the whole band at that flux. At small flux the lowest gaps count 1, 2, 3, like Landau levels. Now try 2/5: the first gap jumps to −2. The large gaps keep one colour as the flux varies, because a Chern number cannot change while the gap stays open." %}

At zero net field there are two versions of the effect.

- **Quantum anomalous Hall (QAH) effect.** Observed in 2013 in magnetically doped (Cr- or V-doped) (Bi,Sb)₂Te₃ films, where ferromagnetism gaps the topological surface state, and later in the intrinsic magnetic topological insulator MnBi₂Te₄ (2020) and in moiré graphene.
- **Fractional quantum anomalous Hall (FQAH) effect.** Fractionally quantized Hall resistance at zero field was observed in 2023 in twisted bilayer MoTe₂ (at $\nu = -2/3$ and $-3/5$) and in 2024 in rhombohedral pentalayer graphene aligned with hBN. These are lattice analogues of FQH states (fractional Chern insulators), formed in flat Chern bands whose Berry curvature is nearly uniform, and they have become a leading platform for zero-field anyons.

## Topological phases

### Berry phase and Chern number

Start with the simplest case, a chain of atoms with alternating strong and weak bonds (the
Su-Schrieffer-Heeger model of polyacetylene). Both ways of alternating have the same energy
bands. They differ in a winding number, which counts how often the vector $h(k)$ circles the
origin as $k$ crosses the Brillouin zone, and that integer decides whether a cut end of the
chain holds a state at zero energy.

{% include lab.html id="ssh-model" title="Edge states of the SSH chain" caption="Drag v through 1. The gap closes, the circle crosses the origin, and the two zero-energy states at the ends vanish. Then set v = 0.5 and add disorder. Random hoppings leave the pair pinned at zero, because they respect the symmetry between A and B sites. Random on-site energies break that symmetry, and the pair drifts." %}

The lab contains the whole logic of the subject: an integer defined in the bulk, a boundary
state it forces to exist, a symmetry that protects both, and a gap closing as the only way
out. In higher dimensions the integer comes from the **Berry phase**, the geometric phase a state
acquires when its Hamiltonian is carried slowly around a closed loop in parameter
space:

$$\gamma_n = i\oint\langle n(\mathbf{R})|\nabla_{\mathbf{R}}n(\mathbf{R})\rangle\cdot d\mathbf{R}.$$

For Bloch electrons the parameter space is the Brillouin zone. The Berry curvature
of band $n$ is $\Omega_n(\mathbf{k}) = \nabla_{\mathbf{k}}\times i\langle u_{n\mathbf{k}}|\nabla_{\mathbf{k}}u_{n\mathbf{k}}\rangle$,
and in two dimensions its integral over the closed Brillouin zone is an integer,
the **Chern number**:

$$C_n = \frac{1}{2\pi}\int_{\text{BZ}}d^2k\;\Omega_n(\mathbf{k}) \in \mathbb{Z}.$$

A nonzero total Chern number of the filled bands implies $|C|$ chiral edge states
and a quantized Hall conductance $Ce^2/h$. Berry curvature also has
non-quantized consequences in metals: the intrinsic anomalous Hall effect,
orbital magnetization, and the nonlinear Hall effect.

### Topological insulators

With time-reversal symmetry the Chern number vanishes, but spin-orbit coupling
can produce a band inversion with a $\mathbb{Z}_2$ invariant $\nu = 0$ (trivial)
or $1$ (topological).

<figure class="fig fig--wide">
<svg viewBox="0 0 800 330" role="img" aria-label="Energy bands of a strip against momentum along the edge: a trivial insulator, a Chern insulator with one edge mode per side, and a quantum spin Hall insulator with a helical pair">
  <path class="grid" d="M50 221L276 221"/>
  <text class="t2" x="42" y="225.5" text-anchor="end">−2</text>
  <path class="grid" d="M50 151L276 151"/>
  <text class="t2" x="42" y="155.5" text-anchor="end">0</text>
  <path class="grid" d="M50 81L276 81"/>
  <text class="t2" x="42" y="85.5" text-anchor="end">2</text>
  <path class="grid" d="M50 46L50 256"/>
  <text class="t2" x="50" y="275" text-anchor="middle">−π</text>
  <path class="grid" d="M163 46L163 256"/>
  <text class="t2" x="163" y="275" text-anchor="middle">0</text>
  <path class="grid" d="M276 46L276 256"/>
  <text class="t2" x="276" y="275" text-anchor="middle">π</text>
  <path class="axis" d="M50 256L276 256"/>
  <path class="axis" d="M50 46L50 256"/>
  <text class="t2" x="163" y="297" text-anchor="middle">momentum along edge</text>
  <path class="w4" d="M50 46L52.8 46L55.6 46L58.5 46L61.3 46L64.1 46L67 46L69.8 46L72.6 46L75.4 46L78.2 46L81.1 46L83.9 46L86.7 46L89.5 46L92.4 46L95.2 46L98 46L100.8 46L103.7 46L106.5 46L109.3 46L112.2 46L115 46L117.8 46L120.6 46L123.5 46L126.3 46L129.1 46L131.9 46L134.8 46.8L137.6 49L140.4 51.2L143.2 53.1L146.1 54.9L148.9 56.4L151.7 57.7L154.5 58.7L157.3 59.4L160.2 59.9L163 60L165.8 59.9L168.7 59.4L171.5 58.7L174.3 57.7L177.1 56.4L179.9 54.9L182.8 53.1L185.6 51.2L188.4 49L191.2 46.8L194.1 46L196.9 46L199.7 46L202.6 46L205.4 46L208.2 46L211 46L213.8 46L216.7 46L219.5 46L222.3 46L225.2 46L228 46L230.8 46L233.6 46L236.4 46L239.3 46L242.1 46L244.9 46L247.8 46L250.6 46L253.4 46L256.2 46L259.1 46L261.9 46L264.7 46L267.5 46L270.4 46L273.2 46L276 46L276 60L273.2 60.1L270.4 60.3L267.5 60.6L264.7 61.1L261.9 61.7L259.1 62.4L256.2 63.2L253.4 64.2L250.6 65.3L247.8 66.5L244.9 67.9L242.1 69.4L239.3 70.9L236.4 72.6L233.6 74.4L230.8 76.4L228 78.4L225.2 80.5L222.3 82.7L219.5 85L216.7 87.3L213.8 89.8L211 92.3L208.2 94.9L205.4 97.5L202.6 100.2L199.7 102.9L196.9 105.6L194.1 108.4L191.2 111.1L188.4 113.8L185.6 116.5L182.8 119.1L179.9 121.5L177.1 123.8L174.3 125.8L171.5 127.6L168.7 128.9L165.8 129.7L163 130L160.2 129.7L157.3 128.9L154.5 127.6L151.7 125.8L148.9 123.8L146.1 121.5L143.2 119.1L140.4 116.5L137.6 113.8L134.8 111.1L131.9 108.4L129.1 105.6L126.3 102.9L123.5 100.2L120.6 97.5L117.8 94.9L115 92.3L112.2 89.8L109.3 87.3L106.5 85L103.7 82.7L100.8 80.5L98 78.4L95.2 76.4L92.4 74.4L89.5 72.6L86.7 70.9L83.9 69.4L81.1 67.9L78.2 66.5L75.4 65.3L72.6 64.2L69.8 63.2L67 62.4L64.1 61.7L61.3 61.1L58.5 60.6L55.6 60.3L52.8 60.1L50 60Z"/>
  <path class="w4" d="M50 256L52.8 256L55.6 256L58.5 256L61.3 256L64.1 256L67 256L69.8 256L72.6 256L75.4 256L78.2 256L81.1 256L83.9 256L86.7 256L89.5 256L92.4 256L95.2 256L98 256L100.8 256L103.7 256L106.5 256L109.3 256L112.2 256L115 256L117.8 256L120.6 256L123.5 256L126.3 256L129.1 256L131.9 256L134.8 255.2L137.6 253L140.4 250.8L143.2 248.9L146.1 247.1L148.9 245.6L151.7 244.3L154.5 243.3L157.3 242.6L160.2 242.1L163 242L165.8 242.1L168.7 242.6L171.5 243.3L174.3 244.3L177.1 245.6L179.9 247.1L182.8 248.9L185.6 250.8L188.4 253L191.2 255.2L194.1 256L196.9 256L199.7 256L202.6 256L205.4 256L208.2 256L211 256L213.8 256L216.7 256L219.5 256L222.3 256L225.2 256L228 256L230.8 256L233.6 256L236.4 256L239.3 256L242.1 256L244.9 256L247.8 256L250.6 256L253.4 256L256.2 256L259.1 256L261.9 256L264.7 256L267.5 256L270.4 256L273.2 256L276 256L276 242L273.2 241.9L270.4 241.7L267.5 241.4L264.7 240.9L261.9 240.3L259.1 239.6L256.2 238.8L253.4 237.8L250.6 236.7L247.8 235.5L244.9 234.1L242.1 232.6L239.3 231.1L236.4 229.4L233.6 227.6L230.8 225.6L228 223.6L225.2 221.5L222.3 219.3L219.5 217L216.7 214.7L213.8 212.2L211 209.7L208.2 207.1L205.4 204.5L202.6 201.8L199.7 199.1L196.9 196.4L194.1 193.6L191.2 190.9L188.4 188.2L185.6 185.5L182.8 182.9L179.9 180.5L177.1 178.2L174.3 176.2L171.5 174.4L168.7 173.1L165.8 172.3L163 172L160.2 172.3L157.3 173.1L154.5 174.4L151.7 176.2L148.9 178.2L146.1 180.5L143.2 182.9L140.4 185.5L137.6 188.2L134.8 190.9L131.9 193.6L129.1 196.4L126.3 199.1L123.5 201.8L120.6 204.5L117.8 207.1L115 209.7L112.2 212.2L109.3 214.7L106.5 217L103.7 219.3L100.8 221.5L98 223.6L95.2 225.6L92.4 227.6L89.5 229.4L86.7 231.1L83.9 232.6L81.1 234.1L78.2 235.5L75.4 236.7L72.6 237.8L69.8 238.8L67 239.6L64.1 240.3L61.3 240.9L58.5 241.4L55.6 241.7L52.8 241.9L50 242Z"/>
  <path class="edge dash" d="M50 151L276 151"/>
  <text class="th" x="163" y="22" text-anchor="middle">Trivial insulator</text>
  <text class="t2" x="163" y="39"></text>
  <text class="t2" x="163" y="318" text-anchor="middle">gap, no edge states</text>
  <text class="t2" x="163" y="88.5" text-anchor="middle">conduction</text>
  <text class="t2" x="163" y="221.5" text-anchor="middle">valence</text>
  <path class="grid" d="M304 46L304 256"/>
  <text class="t2" x="304" y="275" text-anchor="middle">−π</text>
  <path class="grid" d="M417 46L417 256"/>
  <text class="t2" x="417" y="275" text-anchor="middle">0</text>
  <path class="grid" d="M530 46L530 256"/>
  <text class="t2" x="530" y="275" text-anchor="middle">π</text>
  <path class="axis" d="M304 256L530 256"/>
  <path class="axis" d="M304 46L304 256"/>
  <text class="t2" x="417" y="297" text-anchor="middle">momentum along edge</text>
  <path class="w4" d="M304 46L306.8 46L309.6 46L312.5 46L315.3 46L318.1 46L320.9 46L323.8 46L326.6 46L329.4 46L332.2 46.3L335.1 47.8L337.9 49.4L340.7 51.1L343.6 53L346.4 55L349.2 57.1L352 59.3L354.9 61.6L357.7 64L360.5 66.4L363.3 69L366.1 71.6L369 74.2L371.8 76.9L374.6 79.6L377.4 82.4L380.3 85.1L383.1 87.9L385.9 90.6L388.8 93.2L391.6 95.7L394.4 98.1L397.2 100.4L400.1 102.5L402.9 104.4L405.7 106L408.5 107.3L411.4 108.2L414.2 108.8L417 109L419.8 108.8L422.6 108.2L425.5 107.3L428.3 106L431.1 104.4L433.9 102.5L436.8 100.4L439.6 98.1L442.4 95.7L445.2 93.2L448.1 90.6L450.9 87.9L453.7 85.1L456.6 82.4L459.4 79.6L462.2 76.9L465 74.2L467.9 71.6L470.7 69L473.5 66.4L476.3 64L479.1 61.6L482 59.3L484.8 57.1L487.6 55L490.4 53L493.3 51.1L496.1 49.4L498.9 47.8L501.8 46.3L504.6 46L507.4 46L510.2 46L513 46L515.9 46L518.7 46L521.5 46L524.4 46L527.2 46L530 46L530 109L527.2 109L524.4 109.1L521.5 109.2L518.7 109.3L515.9 109.4L513 109.6L510.2 109.9L507.4 110.1L504.6 110.4L501.8 110.7L498.9 111.1L496.1 111.5L493.3 111.9L490.4 112.3L487.6 112.8L484.8 113.2L482 113.7L479.1 114.2L476.3 114.8L473.5 115.3L470.7 115.8L467.9 116.4L465 116.9L462.2 117.5L459.4 118L456.6 118.6L453.7 119.1L450.9 119.6L448.1 120.1L445.2 120.5L442.4 121L439.6 121.4L436.8 121.7L433.9 122.1L431.1 122.3L428.3 122.6L425.5 122.8L422.6 122.9L419.8 123L417 123L414.2 123L411.4 122.9L408.5 122.8L405.7 122.6L402.9 122.3L400.1 122.1L397.2 121.7L394.4 121.4L391.6 121L388.8 120.5L385.9 120.1L383.1 119.6L380.3 119.1L377.4 118.6L374.6 118L371.8 117.5L369 116.9L366.1 116.4L363.3 115.8L360.5 115.3L357.7 114.8L354.9 114.2L352 113.7L349.2 113.2L346.4 112.8L343.6 112.3L340.7 111.9L337.9 111.5L335.1 111.1L332.2 110.7L329.4 110.4L326.6 110.1L323.8 109.9L320.9 109.6L318.1 109.4L315.3 109.3L312.5 109.2L309.6 109.1L306.8 109L304 109Z"/>
  <path class="w4" d="M304 256L306.8 256L309.6 256L312.5 256L315.3 256L318.1 256L320.9 256L323.8 256L326.6 256L329.4 256L332.2 255.7L335.1 254.2L337.9 252.6L340.7 250.9L343.6 249L346.4 247L349.2 244.9L352 242.7L354.9 240.4L357.7 238L360.5 235.6L363.3 233L366.1 230.4L369 227.8L371.8 225.1L374.6 222.4L377.4 219.6L380.3 216.9L383.1 214.1L385.9 211.4L388.8 208.8L391.6 206.3L394.4 203.9L397.2 201.6L400.1 199.5L402.9 197.6L405.7 196L408.5 194.7L411.4 193.8L414.2 193.2L417 193L419.8 193.2L422.6 193.8L425.5 194.7L428.3 196L431.1 197.6L433.9 199.5L436.8 201.6L439.6 203.9L442.4 206.3L445.2 208.8L448.1 211.4L450.9 214.1L453.7 216.9L456.6 219.6L459.4 222.4L462.2 225.1L465 227.8L467.9 230.4L470.7 233L473.5 235.6L476.3 238L479.1 240.4L482 242.7L484.8 244.9L487.6 247L490.4 249L493.3 250.9L496.1 252.6L498.9 254.2L501.8 255.7L504.6 256L507.4 256L510.2 256L513 256L515.9 256L518.7 256L521.5 256L524.4 256L527.2 256L530 256L530 193L527.2 193L524.4 192.9L521.5 192.8L518.7 192.7L515.9 192.6L513 192.4L510.2 192.1L507.4 191.9L504.6 191.6L501.8 191.3L498.9 190.9L496.1 190.5L493.3 190.1L490.4 189.7L487.6 189.2L484.8 188.8L482 188.3L479.1 187.8L476.3 187.2L473.5 186.7L470.7 186.2L467.9 185.6L465 185.1L462.2 184.5L459.4 184L456.6 183.4L453.7 182.9L450.9 182.4L448.1 181.9L445.2 181.5L442.4 181L439.6 180.6L436.8 180.3L433.9 179.9L431.1 179.7L428.3 179.4L425.5 179.2L422.6 179.1L419.8 179L417 179L414.2 179L411.4 179.1L408.5 179.2L405.7 179.4L402.9 179.7L400.1 179.9L397.2 180.3L394.4 180.6L391.6 181L388.8 181.5L385.9 181.9L383.1 182.4L380.3 182.9L377.4 183.4L374.6 184L371.8 184.5L369 185.1L366.1 185.6L363.3 186.2L360.5 186.7L357.7 187.2L354.9 187.8L352 188.3L349.2 188.8L346.4 189.2L343.6 189.7L340.7 190.1L337.9 190.5L335.1 190.9L332.2 191.3L329.4 191.6L326.6 191.9L323.8 192.1L320.9 192.4L318.1 192.6L315.3 192.7L312.5 192.8L309.6 192.9L306.8 193L304 193Z"/>
  <path class="s1" d="M369 185L371.8 184.3L374.6 183.3L377.4 182.2L380.3 180.8L383.1 179.3L385.9 177.6L388.8 175.7L391.6 173.7L394.4 171.6L397.2 169.3L400.1 166.9L402.9 164.4L405.7 161.8L411.4 156.5L422.6 145.5L428.3 140.2L431.1 137.6L433.9 135.1L436.8 132.7L439.6 130.4L442.4 128.3L445.2 126.3L448.1 124.4L450.9 122.7L453.7 121.2L456.6 119.8L459.4 118.7L462.2 117.7L465 117"/>
  <path class="s1 dash" d="M369 117L371.8 117.7L374.6 118.7L377.4 119.8L380.3 121.2L383.1 122.7L385.9 124.4L388.8 126.3L391.6 128.3L394.4 130.4L397.2 132.7L400.1 135.1L402.9 137.6L405.7 140.2L411.4 145.5L422.6 156.5L428.3 161.8L431.1 164.4L433.9 166.9L436.8 169.3L439.6 171.6L442.4 173.7L445.2 175.7L448.1 177.6L450.9 179.3L453.7 180.8L456.6 182.2L459.4 183.3L462.2 184.3L465 185"/>
  <path class="edge dash" d="M304 151L530 151"/>
  <text class="th" x="417" y="22" text-anchor="middle">Chern insulator, C = 1</text>
  <text class="t2" x="417" y="39"></text>
  <text class="t2" x="417" y="318" text-anchor="middle">one mode per edge, one direction</text>
  <path class="grid" d="M558 46L558 256"/>
  <text class="t2" x="558" y="275" text-anchor="middle">−π</text>
  <path class="grid" d="M671 46L671 256"/>
  <text class="t2" x="671" y="275" text-anchor="middle">0</text>
  <path class="grid" d="M784 46L784 256"/>
  <text class="t2" x="784" y="275" text-anchor="middle">π</text>
  <path class="axis" d="M558 256L784 256"/>
  <path class="axis" d="M558 46L558 256"/>
  <text class="t2" x="671" y="297" text-anchor="middle">momentum along edge</text>
  <path class="w4" d="M558 46L560.8 46L563.6 46L566.5 46L569.3 46L572.1 46L575 46L577.8 46L580.6 46L583.4 46L586.2 46.3L589.1 47.8L591.9 49.4L594.7 51.1L597.5 53L600.4 55L603.2 57.1L606 59.3L608.9 61.6L611.7 64L614.5 66.4L617.3 69L620.1 71.6L623 74.2L625.8 76.9L628.6 79.6L631.5 82.4L634.3 85.1L637.1 87.9L639.9 90.6L642.8 93.2L645.6 95.7L648.4 98.1L651.2 100.4L654 102.5L656.9 104.4L659.7 106L662.5 107.3L665.4 108.2L668.2 108.8L671 109L673.8 108.8L676.6 108.2L679.5 107.3L682.3 106L685.1 104.4L688 102.5L690.8 100.4L693.6 98.1L696.4 95.7L699.2 93.2L702.1 90.6L704.9 87.9L707.7 85.1L710.5 82.4L713.4 79.6L716.2 76.9L719 74.2L721.9 71.6L724.7 69L727.5 66.4L730.3 64L733.1 61.6L736 59.3L738.8 57.1L741.6 55L744.5 53L747.3 51.1L750.1 49.4L752.9 47.8L755.8 46.3L758.6 46L761.4 46L764.2 46L767 46L769.9 46L772.7 46L775.5 46L778.4 46L781.2 46L784 46L784 109L781.2 109L778.4 109.1L775.5 109.2L772.7 109.3L769.9 109.4L767 109.6L764.2 109.9L761.4 110.1L758.6 110.4L755.8 110.7L752.9 111.1L750.1 111.5L747.3 111.9L744.5 112.3L741.6 112.8L738.8 113.2L736 113.7L733.1 114.2L730.3 114.8L727.5 115.3L724.7 115.8L721.9 116.4L719 116.9L716.2 117.5L713.4 118L710.5 118.6L707.7 119.1L704.9 119.6L702.1 120.1L699.2 120.5L696.4 121L693.6 121.4L690.8 121.7L688 122.1L685.1 122.3L682.3 122.6L679.5 122.8L676.6 122.9L673.8 123L671 123L668.2 123L665.4 122.9L662.5 122.8L659.7 122.6L656.9 122.3L654 122.1L651.2 121.7L648.4 121.4L645.6 121L642.8 120.5L639.9 120.1L637.1 119.6L634.3 119.1L631.5 118.6L628.6 118L625.8 117.5L623 116.9L620.1 116.4L617.3 115.8L614.5 115.3L611.7 114.8L608.9 114.2L606 113.7L603.2 113.2L600.4 112.8L597.5 112.3L594.7 111.9L591.9 111.5L589.1 111.1L586.2 110.7L583.4 110.4L580.6 110.1L577.8 109.9L575 109.6L572.1 109.4L569.3 109.3L566.5 109.2L563.6 109.1L560.8 109L558 109Z"/>
  <path class="w4" d="M558 256L560.8 256L563.6 256L566.5 256L569.3 256L572.1 256L575 256L577.8 256L580.6 256L583.4 256L586.2 255.7L589.1 254.2L591.9 252.6L594.7 250.9L597.5 249L600.4 247L603.2 244.9L606 242.7L608.9 240.4L611.7 238L614.5 235.6L617.3 233L620.1 230.4L623 227.8L625.8 225.1L628.6 222.4L631.5 219.6L634.3 216.9L637.1 214.1L639.9 211.4L642.8 208.8L645.6 206.3L648.4 203.9L651.2 201.6L654 199.5L656.9 197.6L659.7 196L662.5 194.7L665.4 193.8L668.2 193.2L671 193L673.8 193.2L676.6 193.8L679.5 194.7L682.3 196L685.1 197.6L688 199.5L690.8 201.6L693.6 203.9L696.4 206.3L699.2 208.8L702.1 211.4L704.9 214.1L707.7 216.9L710.5 219.6L713.4 222.4L716.2 225.1L719 227.8L721.9 230.4L724.7 233L727.5 235.6L730.3 238L733.1 240.4L736 242.7L738.8 244.9L741.6 247L744.5 249L747.3 250.9L750.1 252.6L752.9 254.2L755.8 255.7L758.6 256L761.4 256L764.2 256L767 256L769.9 256L772.7 256L775.5 256L778.4 256L781.2 256L784 256L784 193L781.2 193L778.4 192.9L775.5 192.8L772.7 192.7L769.9 192.6L767 192.4L764.2 192.1L761.4 191.9L758.6 191.6L755.8 191.3L752.9 190.9L750.1 190.5L747.3 190.1L744.5 189.7L741.6 189.2L738.8 188.8L736 188.3L733.1 187.8L730.3 187.2L727.5 186.7L724.7 186.2L721.9 185.6L719 185.1L716.2 184.5L713.4 184L710.5 183.4L707.7 182.9L704.9 182.4L702.1 181.9L699.2 181.5L696.4 181L693.6 180.6L690.8 180.3L688 179.9L685.1 179.7L682.3 179.4L679.5 179.2L676.6 179.1L673.8 179L671 179L668.2 179L665.4 179.1L662.5 179.2L659.7 179.4L656.9 179.7L654 179.9L651.2 180.3L648.4 180.6L645.6 181L642.8 181.5L639.9 181.9L637.1 182.4L634.3 182.9L631.5 183.4L628.6 184L625.8 184.5L623 185.1L620.1 185.6L617.3 186.2L614.5 186.7L611.7 187.2L608.9 187.8L606 188.3L603.2 188.8L600.4 189.2L597.5 189.7L594.7 190.1L591.9 190.5L589.1 190.9L586.2 191.3L583.4 191.6L580.6 191.9L577.8 192.1L575 192.4L572.1 192.6L569.3 192.7L566.5 192.8L563.6 192.9L560.8 193L558 193Z"/>
  <path class="s1" d="M623 185L625.8 184.3L628.6 183.3L631.5 182.2L634.3 180.8L637.1 179.3L639.9 177.6L642.8 175.7L645.6 173.7L648.4 171.6L651.2 169.3L654 166.9L656.9 164.4L659.7 161.8L665.4 156.5L676.6 145.5L682.3 140.2L685.1 137.6L688 135.1L690.8 132.7L693.6 130.4L696.4 128.3L699.2 126.3L702.1 124.4L704.9 122.7L707.7 121.2L710.5 119.8L713.4 118.7L716.2 117.7L719 117"/>
  <path class="s1 dash" d="M623 117L625.8 117.7L628.6 118.7L631.5 119.8L634.3 121.2L637.1 122.7L639.9 124.4L642.8 126.3L645.6 128.3L648.4 130.4L651.2 132.7L654 135.1L656.9 137.6L659.7 140.2L665.4 145.5L676.6 156.5L682.3 161.8L685.1 164.4L688 166.9L690.8 169.3L693.6 171.6L696.4 173.7L699.2 175.7L702.1 177.6L704.9 179.3L707.7 180.8L710.5 182.2L713.4 183.3L716.2 184.3L719 185"/>
  <path class="s2 dash" d="M623 185L625.8 184.3L628.6 183.3L631.5 182.2L634.3 180.8L637.1 179.3L639.9 177.6L642.8 175.7L645.6 173.7L648.4 171.6L651.2 169.3L654 166.9L656.9 164.4L659.7 161.8L665.4 156.5L676.6 145.5L682.3 140.2L685.1 137.6L688 135.1L690.8 132.7L693.6 130.4L696.4 128.3L699.2 126.3L702.1 124.4L704.9 122.7L707.7 121.2L710.5 119.8L713.4 118.7L716.2 117.7L719 117"/>
  <path class="edge dash" d="M558 151L784 151"/>
  <text class="th" x="671" y="22" text-anchor="middle">Quantum spin Hall</text>
  <text class="t2" x="671" y="39"></text>
  <text class="t2" x="671" y="318" text-anchor="middle">helical pair on each edge</text>
  <text class="t2" x="6" y="24">energy</text>
</svg>
<figcaption>Bulk bands (shaded) and edge modes for a strip, from the Qi-Wu-Zhang lattice model. In the middle panel the solid and dashed modes live on opposite edges and move in opposite directions, so an electron cannot turn round without crossing the sample. The right panel is two time-reversed copies: each edge now carries both directions, with opposite spins. No smooth change of parameters removes the crossing unless the shaded regions touch.</figcaption>
</figure>

**Two dimensions: the quantum spin Hall effect.** Kane and Mele (2005) and
Bernevig, Hughes, and Zhang (2006) predicted insulators with a pair of
counter-propagating, spin-polarized edge channels (helical edge states). The
effect was observed in HgTe/CdTe quantum wells above a critical thickness of
6.3 nm (2007), and later in InAs/GaSb wells and monolayer WTe₂ (up to ~100 K).
Time reversal forbids elastic backscattering between the two partners of a
Kramers pair, so each edge contributes $e^2/h$ to the conductance.

**Three dimensions.** A 3D topological insulator (Bi₁₋ₓSbₓ, then
Bi₂Se₃, Bi₂Te₃, and related compounds, identified by ARPES from 2008)
is a bulk insulator whose surface hosts an odd number of Dirac cones. Near the
$\Gamma$ point the surface Hamiltonian is

$$H_{\text{surf}}(\mathbf{k}) = \hbar v_F\left(\sigma_x k_y - \sigma_y k_x\right),$$

with $\sigma$ the electron spin. The surface states have:

- a linear (Dirac) dispersion with a crossing at a time-reversal-invariant momentum, protected by Kramers' theorem;
- **spin-momentum locking**: the spin lies in-plane and perpendicular to $\mathbf{k}$;
- a Berry phase $\pi$ around the Fermi surface, so direct backscattering $\mathbf{k}\to-\mathbf{k}$ is forbidden and the surface is immune to localization by non-magnetic disorder (it shows weak antilocalization).

The $\mathbb{Z}_2$ invariant is computed from the Fu-Kane formula or, with
inversion symmetry, from the parities of occupied states at the eight
time-reversal-invariant momenta (see
[Graduate-Level Formalism](advanced-formalism.html#topological-band-theory)).

### Topological semimetals

Band touchings in 3D can themselves be topological.

- **Weyl semimetals** have isolated, twofold band crossings that act as monopoles of Berry curvature with chirality $\pm 1$. They come in pairs of opposite chirality, require broken inversion or time-reversal symmetry, and are connected on the surface by open **Fermi arcs**. First observed in TaAs (2015).
- **Dirac semimetals** (Na₃Bi, Cd₃As₂, 2014) have fourfold crossings protected by crystal symmetry; breaking time reversal splits each into two Weyl points.
- Signatures include the chiral anomaly (negative longitudinal magnetoresistance for $\mathbf{E}\parallel\mathbf{B}$), large linear magnetoresistance, and quantized circular photogalvanic effects in chiral crystals.

### Topological superconductors and Majorana modes

A superconductor's BdG Hamiltonian has a built-in particle-hole symmetry, so
superconductors fall into their own topological classes. The minimal example is
Kitaev's 1D chain of spinless fermions with p-wave pairing (2001), whose
topological phase hosts an unpaired **Majorana zero mode** at each end, with
$\gamma = \gamma^\dagger$. A pair of separated Majoranas stores one fermion
parity bit nonlocally, and braiding Majoranas in 2D networks implements
non-abelian exchange, the basis of proposed topologically protected qubits.

Practical proposals (2010) engineer effective p-wave pairing from s-wave
superconductors proximity-coupled to spin-orbit-coupled nanowires (InAs, InSb) in
a magnetic field, to topological-insulator surfaces, or to magnetic atom chains.
Zero-bias conductance peaks consistent with Majoranas have been reported many
times since 2012, but ordinary Andreev bound states produce the same peaks, and
several prominent papers were retracted.

> **Status of the topological qubit, December 2026.** Not demonstrated. Microsoft's 2025 *Nature* paper on InAs-Al devices reported single-shot readout of a wire's fermion parity, and its published peer-review file states that the results are not evidence for Majorana zero modes. In June 2026 the company announced a lead-based successor ("Majorana 2") with a parity lifetime of about 20 s, up from milliseconds. A long parity lifetime is necessary for a qubit but does not show that the state is topological: the preprint reports one of the two kinds of parity measurement a qubit needs, on one wire, and no gates. A critique by Henry Legg in *Nature* the same month argued that the protocol used to certify the topological phase also passes trivial, disordered devices; Microsoft disputes this. The decisive test, non-abelian braiding of Majorana modes, has not been done by any group.
{: .warning }

### Bulk-boundary correspondence

| Bulk phase | Invariant | Boundary signature | Key materials |
|---|---|---|---|
| Integer quantum Hall / Chern insulator | Chern number $C \in \mathbb{Z}$ | $\lvert C\rvert$ chiral edge channels | GaAs 2DEGs, graphene, Cr-(Bi,Sb)₂Te₃, MnBi₂Te₄ |
| Quantum spin Hall (2D TI) | $\mathbb{Z}_2$ | Helical edge pair | HgTe/CdTe, InAs/GaSb, WTe₂ |
| 3D strong TI | $\mathbb{Z}_2$ ($\nu_0 = 1$) | Odd number of surface Dirac cones | Bi₂Se₃, Bi₂Te₃ |
| Topological crystalline insulator | Mirror Chern number | Even number of surface cones on mirror-symmetric faces | SnTe, Pb₁₋ₓSnₓSe |
| Higher-order TI | Crystalline indices | Hinge or corner states | Bismuth (proposed), photonic and phononic metamaterials |
| Weyl semimetal | Monopole charge of each node | Fermi arcs | TaAs, NbAs, Co₃Sn₂S₂ |
| 1D topological superconductor | $\mathbb{Z}_2$ | Majorana end modes | No accepted material realization |
| Fractional QH / FQAH | Topological order (K matrix) | Chiral edges carrying fractional charge | GaAs, graphene, twisted MoTe₂ |

## Topological spin textures

The topological reasoning that protects quantum Hall plateaus also organizes the
*real-space* arrangement of spins in magnets. In materials lacking inversion
symmetry, or in thin films where an interface breaks it, competing interactions
wind the magnetization into textures that cannot be unwound smoothly into a
uniform state. These textures carry an integer charge, behave as stable
particle-like objects, and can be moved by small currents.

### Skyrmion number

Treat the magnetization direction as a unit vector field $\mathbf{m}(\mathbf{r})$.
A 2D texture that is uniform far away maps the plane (compactified to a sphere)
onto the unit sphere of directions, and such maps fall into classes labeled by an
integer winding number, the **skyrmion number**:

$$N_{sk} = \frac{1}{4\pi}\int d^2r\;\mathbf{m}\cdot\left(\frac{\partial\mathbf{m}}{\partial x}\times\frac{\partial\mathbf{m}}{\partial y}\right).$$

The integrand is the solid angle swept by $\mathbf{m}$, so $N_{sk}$ counts how many
times the texture wraps the sphere. No continuous deformation can change it, so a
skyrmion ($N_{sk} = \pm 1$) is **topologically protected** against decay into the
ferromagnet ($N_{sk} = 0$) in the continuum; on a lattice the protection becomes a
finite energy barrier. $N_{sk}$ is the real-space analogue of the Chern number.

### Skyrmions and the interactions that stabilize them

A **magnetic skyrmion** has its core spin antiparallel to the background, with
the magnetization rotating through the plane in between. Writing the in-plane
angle as $\phi = w\varphi + \gamma$ (winding $w$, helicity $\gamma$) and the core
polarity as $p = \pm 1$, the charge is $N_{sk} = p\,w$ up to a sign convention.
Two helicities are common:

<figure class="fig">
<svg viewBox="0 0 760 350" role="img" aria-label="Spin textures of a Bloch skyrmion and a Neel skyrmion seen from above, with the spin at the centre pointing down and at the rim pointing up">
  <circle class="f1" cx="91" cy="107.5" r="3"/>
  <circle class="f1" cx="80" cy="127" r="3"/>
  <path class="s1" d="M90.4 149.6L90.8 147.5"/>
  <path class="f1" d="M91.6 143.4L92.9 149.3L88.1 148.3Z"/>
  <path class="s1" d="M80 168.1L80 168.1"/>
  <path class="f1" d="M80 163.9L82.4 169.4L77.6 169.4Z"/>
  <path class="s1" d="M91.6 188.6L91.2 186.5"/>
  <path class="f1" d="M90.4 182.4L93.9 187.3L89.1 188.3Z"/>
  <circle class="f1" cx="80" cy="205" r="3"/>
  <circle class="f1" cx="91" cy="224.5" r="3"/>
  <circle class="f1" cx="102" cy="88" r="3"/>
  <path class="s1" d="M110.7 110.5L112.7 107.9"/>
  <path class="f1" d="M115.3 104.5L113.9 110.4L110 107.4Z"/>
  <path class="s1" d="M100.5 130.5L101.8 127.3"/>
  <path class="f1" d="M103.5 123.5L103.6 129.5L99.1 127.5Z"/>
  <path class="s1" d="M111.3 153.4L113.7 143.7"/>
  <path class="f1" d="M114.7 139.6L115.8 145.5L111 144.3Z"/>
  <path class="s1" d="M102 171.3L102 164.9"/>
  <path class="f1" d="M102 160.7L104.4 166.2L99.6 166.2Z"/>
  <path class="s1" d="M114.7 192.4L112.3 182.7"/>
  <path class="f1" d="M111.3 178.6L115 183.3L110.2 184.5Z"/>
  <path class="s1" d="M103.5 208.5L102.2 205.3"/>
  <path class="f1" d="M100.5 201.5L104.9 205.5L100.4 207.5Z"/>
  <path class="s1" d="M115.3 227.5L113.3 224.9"/>
  <path class="f1" d="M110.7 221.5L116 224.4L112.1 227.4Z"/>
  <circle class="f1" cx="102" cy="244" r="3"/>
  <circle class="f1" cx="135" cy="68.5" r="3"/>
  <path class="s1" d="M121.7 89.9L123.1 88.8"/>
  <path class="f1" d="M126.3 86.1L123.7 91.5L120.5 87.8Z"/>
  <path class="s1" d="M129.9 112.3L137 105.6"/>
  <path class="f1" d="M140.1 102.7L137.7 108.3L134.4 104.7Z"/>
  <path class="s1" d="M120.1 133.6L125.8 124"/>
  <path class="f1" d="M127.9 120.4L127.2 126.3L123 123.8Z"/>
  <path class="s2" d="M131.9 155.3L136.7 141.6"/>
  <path class="f2" d="M138.1 137.7L138.6 143.7L134 142Z"/>
  <path class="s1" d="M124 175.3L124 160.9"/>
  <path class="f1" d="M124 156.7L126.4 162.1L121.6 162.1Z"/>
  <path class="s2" d="M138.1 194.3L133.3 180.6"/>
  <path class="f2" d="M131.9 176.7L136 181L131.4 182.7Z"/>
  <path class="s1" d="M127.9 211.6L122.2 202"/>
  <path class="f1" d="M120.1 198.4L125 201.8L120.8 204.3Z"/>
  <path class="s1" d="M140.1 229.3L133 222.6"/>
  <path class="f1" d="M129.9 219.7L135.6 221.7L132.3 225.3Z"/>
  <path class="s1" d="M126.3 245.9L124.9 244.8"/>
  <path class="f1" d="M121.7 242.1L127.5 243.8L124.3 247.5Z"/>
  <circle class="f1" cx="135" cy="263.5" r="3"/>
  <path class="s1" d="M154.3 69.4L155.7 68.9"/>
  <path class="f1" d="M159.7 67.6L155.3 71.7L153.8 67Z"/>
  <path class="s1" d="M141.6 90.5L146.7 87.6"/>
  <path class="f1" d="M150.4 85.5L146.8 90.4L144.4 86.1Z"/>
  <path class="s1" d="M149 112L161.4 105"/>
  <path class="f1" d="M165 103L161.5 107.8L159.1 103.5Z"/>
  <path class="s2" d="M139.8 134L149.4 123.1"/>
  <path class="f2" d="M152.2 120L150.4 125.7L146.8 122.4Z"/>
  <path class="s2" d="M154.1 151.4L157.8 145.2"/>
  <path class="f2" d="M159.9 141.6L159.2 147.6L155 145.1Z"/>
  <path class="s2" d="M146 172.9L146 163.3"/>
  <path class="f2" d="M146 159.1L148.4 164.5L143.6 164.5Z"/>
  <path class="s2" d="M159.9 190.4L156.2 184.2"/>
  <path class="f2" d="M154.1 180.6L159 184.1L154.8 186.6Z"/>
  <path class="s2" d="M152.2 212L142.6 201.1"/>
  <path class="f2" d="M139.8 198L145.2 200.4L141.6 203.7Z"/>
  <path class="s1" d="M165 229L152.6 222"/>
  <path class="f1" d="M149 220L154.9 220.5L152.5 224.8Z"/>
  <path class="s1" d="M150.4 246.5L145.3 243.6"/>
  <path class="f1" d="M141.6 241.5L147.6 242.1L145.2 246.4Z"/>
  <path class="s1" d="M159.7 264.4L158.3 263.9"/>
  <path class="f1" d="M154.3 262.6L160.2 262L158.7 266.7Z"/>
  <circle class="f1" cx="168" cy="49" r="3"/>
  <path class="s1" d="M175.5 68.9L178.3 68.6"/>
  <path class="f1" d="M182.5 68.1L177.3 71.1L176.8 66.3Z"/>
  <path class="s1" d="M161.5 89.8L170.5 87.3"/>
  <path class="f1" d="M174.5 86.2L169.9 90L168.6 85.3Z"/>
  <path class="s2" d="M169.7 109.2L184.1 106.5"/>
  <path class="f2" d="M188.3 105.8L183.3 109.2L182.4 104.4Z"/>
  <path class="s2" d="M161.8 130.5L170.5 125.6"/>
  <path class="f2" d="M174.2 123.5L170.6 128.3L168.2 124.1Z"/>
  <path class="s2" d="M176.7 147.8L177.7 147.2"/>
  <path class="f2" d="M181.3 145.2L177.8 150L175.4 145.7Z"/>
  <path class="s2" d="M168 168.6L168 167.6"/>
  <path class="f2" d="M168 163.4L170.4 168.9L165.6 168.9Z"/>
  <path class="s2" d="M181.3 186.8L180.3 186.2"/>
  <path class="f2" d="M176.7 184.2L182.6 184.7L180.2 189Z"/>
  <path class="s2" d="M174.2 208.5L165.5 203.6"/>
  <path class="f2" d="M161.8 201.5L167.8 202.1L165.4 206.3Z"/>
  <path class="s2" d="M188.3 226.2L173.9 223.5"/>
  <path class="f2" d="M169.7 222.8L175.6 221.4L174.7 226.2Z"/>
  <path class="s1" d="M174.5 245.8L165.5 243.3"/>
  <path class="f1" d="M161.5 242.2L167.4 241.3L166.1 246Z"/>
  <path class="s1" d="M182.5 263.9L179.7 263.6"/>
  <path class="f1" d="M175.5 263.1L181.2 261.3L180.7 266.1Z"/>
  <circle class="f1" cx="168" cy="283" r="3"/>
  <circle class="f1" cx="190" cy="49" r="3"/>
  <path class="s1" d="M197.5 68.1L200.3 68.4"/>
  <path class="f1" d="M204.5 68.9L198.8 70.7L199.3 65.9Z"/>
  <path class="s1" d="M182.6 88L193.2 88"/>
  <path class="f1" d="M197.4 88L192 90.4L192 85.6Z"/>
  <path class="s2" d="M191.7 105.8L206.1 108.5"/>
  <path class="f2" d="M210.3 109.2L204.4 110.6L205.3 105.8Z"/>
  <path class="s2" d="M184.2 127L191.6 127"/>
  <path class="f2" d="M195.8 127L190.3 129.4L190.3 124.6Z"/>
  <path class="s2" d="M198.7 145.2L199.7 145.8"/>
  <path class="f2" d="M203.3 147.8L197.4 147.3L199.8 143Z"/>
  <circle class="f2" cx="190" cy="166" r="3"/>
  <path class="s2" d="M203.3 184.2L202.3 184.8"/>
  <path class="f2" d="M198.7 186.8L202.2 182L204.6 186.3Z"/>
  <path class="s2" d="M195.8 205L188.4 205"/>
  <path class="f2" d="M184.2 205L189.7 202.6L189.7 207.4Z"/>
  <path class="s2" d="M210.3 222.8L195.9 225.5"/>
  <path class="f2" d="M191.7 226.2L196.7 222.8L197.6 227.6Z"/>
  <path class="s1" d="M197.4 244L186.8 244"/>
  <path class="f1" d="M182.6 244L188 241.6L188 246.4Z"/>
  <path class="s1" d="M204.5 263.1L201.7 263.4"/>
  <path class="f1" d="M197.5 263.9L202.7 260.9L203.2 265.7Z"/>
  <circle class="f1" cx="190" cy="283" r="3"/>
  <circle class="f1" cx="212" cy="49" r="3"/>
  <path class="s1" d="M220.3 67.6L221.7 68.1"/>
  <path class="f1" d="M225.7 69.4L219.8 70L221.3 65.3Z"/>
  <path class="s1" d="M205.5 86.2L214.5 88.7"/>
  <path class="f1" d="M218.5 89.8L212.6 90.7L213.9 86Z"/>
  <path class="s1" d="M215 103L227.4 110"/>
  <path class="f1" d="M231 112L225.1 111.5L227.5 107.2Z"/>
  <path class="s2" d="M205.8 123.5L214.5 128.4"/>
  <path class="f2" d="M218.2 130.5L212.2 129.9L214.6 125.7Z"/>
  <path class="s2" d="M220.1 141.6L223.8 147.8"/>
  <path class="f2" d="M225.9 151.4L221 147.9L225.2 145.4Z"/>
  <path class="s2" d="M212 163.4L212 164.4"/>
  <path class="f2" d="M212 168.6L209.6 163.1L214.4 163.1Z"/>
  <path class="s2" d="M225.9 180.6L222.2 186.8"/>
  <path class="f2" d="M220.1 190.4L220.8 184.4L225 186.9Z"/>
  <path class="s2" d="M218.2 201.5L209.5 206.4"/>
  <path class="f2" d="M205.8 208.5L209.4 203.7L211.8 207.9Z"/>
  <path class="s1" d="M231 220L218.6 227"/>
  <path class="f1" d="M215 229L218.5 224.2L220.9 228.5Z"/>
  <path class="s1" d="M218.5 242.2L209.5 244.7"/>
  <path class="f1" d="M205.5 245.8L210.1 242L211.4 246.7Z"/>
  <path class="s1" d="M225.7 262.6L224.3 263.1"/>
  <path class="f1" d="M220.3 264.4L224.7 260.3L226.2 265Z"/>
  <circle class="f1" cx="212" cy="283" r="3"/>
  <circle class="f1" cx="245" cy="68.5" r="3"/>
  <path class="s1" d="M229.6 85.5L234.7 88.4"/>
  <path class="f1" d="M238.4 90.5L232.4 89.9L234.8 85.6Z"/>
  <path class="s1" d="M239.9 102.7L247 109.4"/>
  <path class="f1" d="M250.1 112.3L244.4 110.3L247.7 106.7Z"/>
  <path class="s2" d="M227.8 120L237.4 130.9"/>
  <path class="f2" d="M240.2 134L234.8 131.6L238.4 128.3Z"/>
  <path class="s2" d="M241.9 137.7L246.7 151.4"/>
  <path class="f2" d="M248.1 155.3L244 151L248.6 149.3Z"/>
  <path class="s2" d="M234 159.1L234 168.7"/>
  <path class="f2" d="M234 172.9L231.6 167.5L236.4 167.5Z"/>
  <path class="s2" d="M248.1 176.7L243.3 190.4"/>
  <path class="f2" d="M241.9 194.3L241.4 188.3L246 190Z"/>
  <path class="s2" d="M240.2 198L230.6 208.9"/>
  <path class="f2" d="M227.8 212L229.6 206.3L233.2 209.6Z"/>
  <path class="s1" d="M250.1 219.7L243 226.4"/>
  <path class="f1" d="M239.9 229.3L242.3 223.7L245.6 227.3Z"/>
  <path class="s1" d="M238.4 241.5L233.3 244.4"/>
  <path class="f1" d="M229.6 246.5L233.2 241.6L235.6 245.9Z"/>
  <circle class="f1" cx="245" cy="263.5" r="3"/>
  <path class="s1" d="M253.7 86.1L255.1 87.2"/>
  <path class="f1" d="M258.3 89.9L252.5 88.2L255.7 84.5Z"/>
  <path class="s1" d="M264.7 104.5L266.7 107.1"/>
  <path class="f1" d="M269.3 110.5L264 107.6L267.9 104.6Z"/>
  <path class="s1" d="M252.1 120.4L257.8 130"/>
  <path class="f1" d="M259.9 133.6L255 130.2L259.2 127.7Z"/>
  <path class="s1" d="M265.3 139.6L267.7 149.3"/>
  <path class="f1" d="M268.7 153.4L265 148.7L269.8 147.5Z"/>
  <path class="s1" d="M256 156.7L256 171.1"/>
  <path class="f1" d="M256 175.3L253.6 169.9L258.4 169.9Z"/>
  <path class="s1" d="M268.7 178.6L266.3 188.3"/>
  <path class="f1" d="M265.3 192.4L264.2 186.5L269 187.7Z"/>
  <path class="s1" d="M259.9 198.4L254.2 208"/>
  <path class="f1" d="M252.1 211.6L252.8 205.7L257 208.2Z"/>
  <path class="s1" d="M269.3 221.5L267.3 224.1"/>
  <path class="f1" d="M264.7 227.5L266.1 221.6L270 224.6Z"/>
  <path class="s1" d="M258.3 242.1L256.9 243.2"/>
  <path class="f1" d="M253.7 245.9L256.3 240.5L259.5 244.2Z"/>
  <circle class="f1" cx="278" cy="88" r="3"/>
  <circle class="f1" cx="289" cy="107.5" r="3"/>
  <path class="s1" d="M276.5 123.5L277.8 126.7"/>
  <path class="f1" d="M279.5 130.5L275.1 126.5L279.6 124.5Z"/>
  <path class="s1" d="M288.4 143.4L288.8 145.5"/>
  <path class="f1" d="M289.6 149.6L286.1 144.7L290.9 143.7Z"/>
  <path class="s1" d="M278 160.7L278 167.1"/>
  <path class="f1" d="M278 171.3L275.6 165.8L280.4 165.8Z"/>
  <path class="s1" d="M289.6 182.4L289.2 184.5"/>
  <path class="f1" d="M288.4 188.6L287.1 182.7L291.9 183.7Z"/>
  <path class="s1" d="M279.5 201.5L278.2 204.7"/>
  <path class="f1" d="M276.5 208.5L276.4 202.5L280.9 204.5Z"/>
  <circle class="f1" cx="289" cy="224.5" r="3"/>
  <circle class="f1" cx="278" cy="244" r="3"/>
  <circle class="f1" cx="300" cy="127" r="3"/>
  <path class="s1" d="M300 163.9L300 163.9"/>
  <path class="f1" d="M300 168.1L297.6 162.6L302.4 162.6Z"/>
  <circle class="f1" cx="300" cy="205" r="3"/>
  <text class="th" x="190" y="22" text-anchor="middle">Bloch skyrmion</text>
  <text class="t2" x="190" y="316" text-anchor="middle">spins turn around the radius</text>
  <circle class="f1" cx="471" cy="107.5" r="3"/>
  <circle class="f1" cx="460" cy="127" r="3"/>
  <path class="s1" d="M474.1 147.1L472 146.7"/>
  <path class="f1" d="M467.9 145.9L473.8 144.6L472.8 149.4Z"/>
  <path class="s1" d="M462.1 166L462.1 166"/>
  <path class="f1" d="M457.9 166L463.4 163.6L463.4 168.4Z"/>
  <path class="s1" d="M474.1 184.9L472 185.3"/>
  <path class="f1" d="M467.9 186.1L472.8 182.6L473.8 187.4Z"/>
  <circle class="f1" cx="460" cy="205" r="3"/>
  <circle class="f1" cx="471" cy="224.5" r="3"/>
  <circle class="f1" cx="482" cy="88" r="3"/>
  <path class="s1" d="M496 109.8L493.4 107.8"/>
  <path class="f1" d="M490 105.2L495.9 106.6L492.9 110.5Z"/>
  <path class="s1" d="M485.5 128.5L482.3 127.2"/>
  <path class="f1" d="M478.5 125.5L484.5 125.4L482.5 129.9Z"/>
  <path class="s1" d="M499.9 148.2L490.2 145.8"/>
  <path class="f1" d="M486.1 144.8L492 143.7L490.8 148.5Z"/>
  <path class="s1" d="M487.3 166L480.9 166"/>
  <path class="f1" d="M476.7 166L482.2 163.6L482.2 168.4Z"/>
  <path class="s1" d="M499.9 183.8L490.2 186.2"/>
  <path class="f1" d="M486.1 187.2L490.8 183.5L492 188.3Z"/>
  <path class="s1" d="M485.5 203.5L482.3 204.8"/>
  <path class="f1" d="M478.5 206.5L482.5 202.1L484.5 206.6Z"/>
  <path class="s1" d="M496 222.2L493.4 224.2"/>
  <path class="f1" d="M490 226.8L492.9 221.5L495.9 225.4Z"/>
  <circle class="f1" cx="482" cy="244" r="3"/>
  <circle class="f1" cx="515" cy="68.5" r="3"/>
  <path class="s1" d="M505.9 90.3L504.8 88.9"/>
  <path class="f1" d="M502.1 85.7L507.5 88.3L503.8 91.5Z"/>
  <path class="s1" d="M519.8 112.6L513.1 105.5"/>
  <path class="f1" d="M510.2 102.4L515.8 104.8L512.2 108.1Z"/>
  <path class="s1" d="M510.6 130.9L501 125.2"/>
  <path class="f1" d="M497.4 123.1L503.3 123.8L500.8 128Z"/>
  <path class="s2" d="M523.8 149.6L510.1 144.8"/>
  <path class="f2" d="M506.2 143.4L512.2 142.9L510.5 147.5Z"/>
  <path class="s1" d="M513.3 166L498.9 166"/>
  <path class="f1" d="M494.7 166L500.1 163.6L500.1 168.4Z"/>
  <path class="s2" d="M523.8 182.4L510.1 187.2"/>
  <path class="f2" d="M506.2 188.6L510.5 184.5L512.2 189.1Z"/>
  <path class="s1" d="M510.6 201.1L501 206.8"/>
  <path class="f1" d="M497.4 208.9L500.8 204L503.3 208.2Z"/>
  <path class="s1" d="M519.8 219.4L513.1 226.5"/>
  <path class="f1" d="M510.2 229.6L512.2 223.9L515.8 227.2Z"/>
  <path class="s1" d="M505.9 241.7L504.8 243.1"/>
  <path class="f1" d="M502.1 246.3L503.8 240.5L507.5 243.7Z"/>
  <circle class="f1" cx="515" cy="263.5" r="3"/>
  <path class="s1" d="M537.9 71.2L537.4 69.8"/>
  <path class="f1" d="M536.1 65.8L540.2 70.2L535.5 71.7Z"/>
  <path class="s1" d="M528.5 92.4L525.6 87.3"/>
  <path class="f1" d="M523.5 83.6L528.4 87.2L524.1 89.6Z"/>
  <path class="s1" d="M541.5 115.5L534.5 103.1"/>
  <path class="f1" d="M532.5 99.5L537.3 103L533 105.4Z"/>
  <path class="s2" d="M533 133.2L522.1 123.6"/>
  <path class="f2" d="M519 120.8L524.7 122.6L521.4 126.2Z"/>
  <path class="s2" d="M541.9 149.4L535.7 145.7"/>
  <path class="f2" d="M532.1 143.6L538.1 144.3L535.6 148.5Z"/>
  <path class="s2" d="M532.9 166L523.3 166"/>
  <path class="f2" d="M519.1 166L524.5 163.6L524.5 168.4Z"/>
  <path class="s2" d="M541.9 182.6L535.7 186.3"/>
  <path class="f2" d="M532.1 188.4L535.6 183.5L538.1 187.7Z"/>
  <path class="s2" d="M533 198.8L522.1 208.4"/>
  <path class="f2" d="M519 211.2L521.4 205.8L524.7 209.4Z"/>
  <path class="s1" d="M541.5 216.5L534.5 228.9"/>
  <path class="f1" d="M532.5 232.5L533 226.6L537.3 229Z"/>
  <path class="s1" d="M528.5 239.6L525.6 244.7"/>
  <path class="f1" d="M523.5 248.4L524.1 242.4L528.4 244.8Z"/>
  <path class="s1" d="M537.9 260.8L537.4 262.2"/>
  <path class="f1" d="M536.1 266.2L535.5 260.3L540.2 261.8Z"/>
  <circle class="f1" cx="548" cy="49" r="3"/>
  <path class="s1" d="M559.4 72L559.1 69.2"/>
  <path class="f1" d="M558.6 65L561.6 70.2L556.8 70.7Z"/>
  <path class="s1" d="M549.8 94.5L547.3 85.5"/>
  <path class="f1" d="M546.2 81.5L550 86.1L545.3 87.4Z"/>
  <path class="s2" d="M560.7 116.8L558 102.4"/>
  <path class="f2" d="M557.3 98.2L560.7 103.2L555.9 104.1Z"/>
  <path class="s2" d="M551.5 133.2L546.6 124.5"/>
  <path class="f2" d="M544.5 120.8L549.3 124.4L545.1 126.8Z"/>
  <path class="s2" d="M560.3 148.8L559.7 147.8"/>
  <path class="f2" d="M557.7 144.2L562.5 147.7L558.2 150.1Z"/>
  <path class="s2" d="M550.6 166L549.6 166"/>
  <path class="f2" d="M545.4 166L550.9 163.6L550.9 168.4Z"/>
  <path class="s2" d="M560.3 183.2L559.7 184.2"/>
  <path class="f2" d="M557.7 187.8L558.2 181.9L562.5 184.3Z"/>
  <path class="s2" d="M551.5 198.8L546.6 207.5"/>
  <path class="f2" d="M544.5 211.2L545.1 205.2L549.3 207.6Z"/>
  <path class="s2" d="M560.7 215.2L558 229.6"/>
  <path class="f2" d="M557.3 233.8L555.9 227.9L560.7 228.8Z"/>
  <path class="s1" d="M549.8 237.5L547.3 246.5"/>
  <path class="f1" d="M546.2 250.5L545.3 244.6L550 245.9Z"/>
  <path class="s1" d="M559.4 260L559.1 262.8"/>
  <path class="f1" d="M558.6 267L556.8 261.3L561.6 261.8Z"/>
  <circle class="f1" cx="548" cy="283" r="3"/>
  <circle class="f1" cx="570" cy="49" r="3"/>
  <path class="s1" d="M580.6 72L580.9 69.2"/>
  <path class="f1" d="M581.4 65L583.2 70.7L578.4 70.2Z"/>
  <path class="s1" d="M570 95.4L570 84.8"/>
  <path class="f1" d="M570 80.6L572.4 86L567.6 86Z"/>
  <path class="s2" d="M579.3 116.8L582 102.4"/>
  <path class="f2" d="M582.7 98.2L584.1 104.1L579.3 103.2Z"/>
  <path class="s2" d="M570 132.8L570 125.4"/>
  <path class="f2" d="M570 121.2L572.4 126.7L567.6 126.7Z"/>
  <path class="s2" d="M579.7 148.8L580.3 147.8"/>
  <path class="f2" d="M582.3 144.2L581.8 150.1L577.5 147.7Z"/>
  <circle class="f2" cx="570" cy="166" r="3"/>
  <path class="s2" d="M579.7 183.2L580.3 184.2"/>
  <path class="f2" d="M582.3 187.8L577.5 184.3L581.8 181.9Z"/>
  <path class="s2" d="M570 199.2L570 206.6"/>
  <path class="f2" d="M570 210.8L567.6 205.3L572.4 205.3Z"/>
  <path class="s2" d="M579.3 215.2L582 229.6"/>
  <path class="f2" d="M582.7 233.8L579.3 228.8L584.1 227.9Z"/>
  <path class="s1" d="M570 236.6L570 247.2"/>
  <path class="f1" d="M570 251.4L567.6 246L572.4 246Z"/>
  <path class="s1" d="M580.6 260L580.9 262.8"/>
  <path class="f1" d="M581.4 267L578.4 261.8L583.2 261.3Z"/>
  <circle class="f1" cx="570" cy="283" r="3"/>
  <circle class="f1" cx="592" cy="49" r="3"/>
  <path class="s1" d="M602.1 71.2L602.6 69.8"/>
  <path class="f1" d="M603.9 65.8L604.5 71.7L599.8 70.2Z"/>
  <path class="s1" d="M590.2 94.5L592.7 85.5"/>
  <path class="f1" d="M593.8 81.5L594.7 87.4L590 86.1Z"/>
  <path class="s1" d="M598.5 115.5L605.5 103.1"/>
  <path class="f1" d="M607.5 99.5L607 105.4L602.7 103Z"/>
  <path class="s2" d="M588.5 133.2L593.4 124.5"/>
  <path class="f2" d="M595.5 120.8L594.9 126.8L590.7 124.4Z"/>
  <path class="s2" d="M598.1 149.4L604.3 145.7"/>
  <path class="f2" d="M607.9 143.6L604.4 148.5L601.9 144.3Z"/>
  <path class="s2" d="M589.4 166L590.4 166"/>
  <path class="f2" d="M594.6 166L589.1 168.4L589.1 163.6Z"/>
  <path class="s2" d="M598.1 182.6L604.3 186.3"/>
  <path class="f2" d="M607.9 188.4L601.9 187.7L604.4 183.5Z"/>
  <path class="s2" d="M588.5 198.8L593.4 207.5"/>
  <path class="f2" d="M595.5 211.2L590.7 207.6L594.9 205.2Z"/>
  <path class="s1" d="M598.5 216.5L605.5 228.9"/>
  <path class="f1" d="M607.5 232.5L602.7 229L607 226.6Z"/>
  <path class="s1" d="M590.2 237.5L592.7 246.5"/>
  <path class="f1" d="M593.8 250.5L590 245.9L594.7 244.6Z"/>
  <path class="s1" d="M602.1 260.8L602.6 262.2"/>
  <path class="f1" d="M603.9 266.2L599.8 261.8L604.5 260.3Z"/>
  <circle class="f1" cx="592" cy="283" r="3"/>
  <circle class="f1" cx="625" cy="68.5" r="3"/>
  <path class="s1" d="M611.5 92.4L614.4 87.3"/>
  <path class="f1" d="M616.5 83.6L615.9 89.6L611.6 87.2Z"/>
  <path class="s1" d="M620.2 112.6L626.9 105.5"/>
  <path class="f1" d="M629.8 102.4L627.8 108.1L624.2 104.8Z"/>
  <path class="s2" d="M607 133.2L617.9 123.6"/>
  <path class="f2" d="M621 120.8L618.6 126.2L615.3 122.6Z"/>
  <path class="s2" d="M616.2 149.6L629.9 144.8"/>
  <path class="f2" d="M633.8 143.4L629.5 147.5L627.8 142.9Z"/>
  <path class="s2" d="M607.1 166L616.7 166"/>
  <path class="f2" d="M620.9 166L615.5 168.4L615.5 163.6Z"/>
  <path class="s2" d="M616.2 182.4L629.9 187.2"/>
  <path class="f2" d="M633.8 188.6L627.8 189.1L629.5 184.5Z"/>
  <path class="s2" d="M607 198.8L617.9 208.4"/>
  <path class="f2" d="M621 211.2L615.3 209.4L618.6 205.8Z"/>
  <path class="s1" d="M620.2 219.4L626.9 226.5"/>
  <path class="f1" d="M629.8 229.6L624.2 227.2L627.8 223.9Z"/>
  <path class="s1" d="M611.5 239.6L614.4 244.7"/>
  <path class="f1" d="M616.5 248.4L611.6 244.8L615.9 242.4Z"/>
  <circle class="f1" cx="625" cy="263.5" r="3"/>
  <path class="s1" d="M634.1 90.3L635.2 88.9"/>
  <path class="f1" d="M637.9 85.7L636.2 91.5L632.5 88.3Z"/>
  <path class="s1" d="M644 109.8L646.6 107.8"/>
  <path class="f1" d="M650 105.2L647.1 110.5L644.1 106.6Z"/>
  <path class="s1" d="M629.4 130.9L639 125.2"/>
  <path class="f1" d="M642.6 123.1L639.2 128L636.7 123.8Z"/>
  <path class="s1" d="M640.1 148.2L649.8 145.8"/>
  <path class="f1" d="M653.9 144.8L649.2 148.5L648 143.7Z"/>
  <path class="s1" d="M626.7 166L641.1 166"/>
  <path class="f1" d="M645.3 166L639.9 168.4L639.9 163.6Z"/>
  <path class="s1" d="M640.1 183.8L649.8 186.2"/>
  <path class="f1" d="M653.9 187.2L648 188.3L649.2 183.5Z"/>
  <path class="s1" d="M629.4 201.1L639 206.8"/>
  <path class="f1" d="M642.6 208.9L636.7 208.2L639.2 204Z"/>
  <path class="s1" d="M644 222.2L646.6 224.2"/>
  <path class="f1" d="M650 226.8L644.1 225.4L647.1 221.5Z"/>
  <path class="s1" d="M634.1 241.7L635.2 243.1"/>
  <path class="f1" d="M637.9 246.3L632.5 243.7L636.2 240.5Z"/>
  <circle class="f1" cx="658" cy="88" r="3"/>
  <circle class="f1" cx="669" cy="107.5" r="3"/>
  <path class="s1" d="M654.5 128.5L657.7 127.2"/>
  <path class="f1" d="M661.5 125.5L657.5 129.9L655.5 125.4Z"/>
  <path class="s1" d="M665.9 147.1L668 146.7"/>
  <path class="f1" d="M672.1 145.9L667.2 149.4L666.2 144.6Z"/>
  <path class="s1" d="M652.7 166L659.1 166"/>
  <path class="f1" d="M663.3 166L657.8 168.4L657.8 163.6Z"/>
  <path class="s1" d="M665.9 184.9L668 185.3"/>
  <path class="f1" d="M672.1 186.1L666.2 187.4L667.2 182.6Z"/>
  <path class="s1" d="M654.5 203.5L657.7 204.8"/>
  <path class="f1" d="M661.5 206.5L655.5 206.6L657.5 202.1Z"/>
  <circle class="f1" cx="669" cy="224.5" r="3"/>
  <circle class="f1" cx="658" cy="244" r="3"/>
  <circle class="f1" cx="680" cy="127" r="3"/>
  <path class="s1" d="M677.9 166L677.9 166"/>
  <path class="f1" d="M682.1 166L676.6 168.4L676.6 163.6Z"/>
  <circle class="f1" cx="680" cy="205" r="3"/>
  <text class="th" x="570" y="22" text-anchor="middle">Néel skyrmion</text>
  <text class="t2" x="570" y="316" text-anchor="middle">spins turn through the radius</text>
  <circle class="f2" cx="262" cy="338" r="4"/>
  <text class="t2" x="272" y="342.5">spin down</text>
  <circle class="f1" cx="404" cy="338" r="4"/>
  <text class="t2" x="414" y="342.5">spin up (background)</text>
</svg>
<figcaption>The in-plane part of the spin, seen from above. Arrows shorten where the spin points out of the page (rim) or into it (core). Both textures wrap the sphere of directions once, so they share the same topological charge; they differ in helicity, which the type of spin-orbit coupling selects.</figcaption>
</figure>

| | Bloch skyrmion | Néel skyrmion |
|---|---|---|
| Rotation | Spins rotate in planes perpendicular to the radius (vortex-like) | Spins rotate in planes containing the radius (hedgehog-like) |
| Stabilized by | Bulk Dzyaloshinskii-Moriya interaction in chiral cubic (B20) magnets | Interfacial DMI at heavy-metal/ferromagnet interfaces |
| Examples | MnSi, FeGe, Fe₁₋ₓCoₓSi, Cu₂OSeO₃ | Ir/Co/Pt and Pt/Co/Ta multilayers, polar magnets such as GaV₄S₈ |
| Typical size | 3-100 nm | 10 nm to about 1 μm, at room temperature in multilayers |

The Dzyaloshinskii-Moriya interaction (DMI) is an antisymmetric exchange arising
from spin-orbit coupling without inversion symmetry. It favours a fixed sense of
spin rotation. A standard lattice model is

$$\mathcal{H} = -J\sum_{\langle ij\rangle}\mathbf{S}_i\cdot\mathbf{S}_j + \sum_{\langle ij\rangle}\mathbf{D}_{ij}\cdot(\mathbf{S}_i\times\mathbf{S}_j) - \mathbf{B}\cdot\sum_i\mathbf{S}_i - K\sum_i(S_i^z)^2,$$

with exchange, DMI, Zeeman, and uniaxial-anisotropy terms. The competition between
$J$ and $D$ sets a length $\ell \sim Ja/D$ that fixes the helix period and skyrmion
size. At zero field the ground state is a helix; in a window of field and
temperature skyrmions condense into a triangular **skyrmion lattice**, first seen
by small-angle neutron scattering in MnSi (2009) and imaged in real space by
Lorentz transmission electron microscopy in Fe<sub>0.5</sub>Co<sub>0.5</sub>Si (2010).
Frustrated centrosymmetric magnets (for example Gd₂PdSi₃) host much smaller
skyrmions, a few nanometres across, stabilized without DMI.

### Merons and antiskyrmions

A **meron** covers only half the sphere: its core points out of plane while its
boundary lies in the plane, giving $N_{sk} = p\,w/2 = \pm 1/2$. A meron has
logarithmically divergent energy on its own and occurs in pairs or lattices;
a meron and an antimeron can combine into a bimeron with $|N_{sk}| = 1$, the
natural skyrmion analogue in in-plane magnets. **Antiskyrmions** ($w = -1$) are
stabilized by anisotropic DMI in Heusler compounds with $D_{2d}$ symmetry.

### Emergent electrodynamics: topological and skyrmion Hall effects

An electron moving through a smooth texture adiabatically aligns its spin with
$\mathbf{m}$. The resulting Berry phase acts like a fictitious magnetic field, the
**emergent field** $b_z = \frac{\hbar}{2e}\,\mathbf{m}\cdot(\partial_x\mathbf{m}\times\partial_y\mathbf{m})$,
which carries one flux quantum $h/e$ per skyrmion (in magnitude). Two
consequences follow.

- **Topological Hall effect.** The emergent field deflects carriers and adds a term to the Hall resistivity beyond the ordinary and anomalous contributions, $\rho_{xy} = \rho^{O}_{xy} + \rho^{A}_{xy} + \rho^{T}_{xy}$, with $\rho^{T}_{xy} \propto P\,R_0\,n_{sk}\,\Phi_0$ for spin polarization $P$, ordinary Hall coefficient $R_0$, and skyrmion density $n_{sk}$. A Hall anomaly confined to the skyrmion field window is a standard transport fingerprint, though it can be mimicked by two-component anomalous Hall signals and needs corroboration by imaging.
- **Skyrmion Hall effect.** Conversely, a current-driven skyrmion does not move parallel to the drive. Thiele's equation for a rigid texture,

$$\mathbf{G}\times\mathbf{v} - \alpha\,\mathcal{D}\,\mathbf{v} + \mathbf{F} = 0, \qquad \mathbf{G} \propto 4\pi N_{sk}\,\hat{\mathbf{z}},$$

balances the gyrotropic (Magnus-like) force against Gilbert damping $\alpha$ and the
driving force $\mathbf{F}$ (dissipation tensor $\mathcal{D}$). The skyrmion moves at
a Hall angle set by $|\mathbf{G}|/(\alpha\mathcal{D})$, which can reach tens of
degrees and was imaged directly in 2016-17.

### Applications

- **Racetrack memory.** Parkin's racetrack concept (2008) moves magnetic domain walls along a nanowire; Fert and co-workers proposed skyrmions as bits in 2013 because they can be driven by spin-orbit torques at low current densities and are less sensitive to pinning. The skyrmion Hall effect pushes bits toward the track edge, motivating textures with zero net gyrocoupling: **antiferromagnetic** and **synthetic-antiferromagnet** skyrmions and bimerons, whose sublattice contributions cancel.
- **Unconventional computing.** Thermally driven skyrmion diffusion and stochastic nucleation have been used for reservoir computing, probabilistic bits, and signal reshuffling.
- **2D magnets.** Intrinsic magnetism in van der Waals monolayers (CrI₃, Cr₂Ge₂Te₆, Fe₃GeTe₂, 2017 onward) provides atomically thin hosts in which DMI, anisotropy, and texture stability can be tuned by gating, stacking, and twist. Néel skyrmions have been imaged in Fe₃GeTe₂-based heterostructures.

## Strongly correlated systems

Band theory assumes electrons move independently in an average potential. That
fails when the Coulomb repulsion between electrons is comparable to their kinetic
energy (narrow d and f bands, flat moiré bands). Band theory can then be
qualitatively wrong, predicting a metal where experiment finds an insulator, and
the resulting phenomena include high-temperature superconductivity, heavy
fermions, strange metals, and quantum spin liquids.

### Hubbard model and the Mott transition

The minimal model keeps nearest-neighbour hopping $t$ and an on-site repulsion $U$:

$$H = -t\sum_{\langle ij\rangle,\sigma}\left(c_{i\sigma}^\dagger c_{j\sigma} + \text{h.c.}\right) + U\sum_i n_{i\uparrow}n_{i\downarrow}.$$

For $U \ll t$ the system is a metal. For $U \gg t$ at half filling (one electron per
site) the electrons localize one per site to avoid the penalty: a **Mott
insulator**, insulating because of interactions and not band filling (NiO, V₂O₃,
undoped cuprates). Virtual hopping then generates an antiferromagnetic exchange
$J = 4t^2/U$ between the localized spins. The Mott metal-insulator transition at
$U \sim W$ (the bandwidth) is described quantitatively by dynamical mean-field
theory (DMFT). Despite its simplicity, the 2D Hubbard model has no exact solution,
and large-scale numerical studies since the late 2010s have shown that its ground
state near 1/8 hole doping is a delicate competition between d-wave
superconductivity and stripe order that depends on details such as next-nearest
hopping $t'$.

### Heavy fermions and the Kondo effect

A single magnetic impurity in a metal is screened by conduction electrons below
the Kondo temperature $T_K$, forming a many-body singlet (the Kondo effect, which
explains the resistance minimum in dilute magnetic alloys). In rare-earth and
actinide compounds (CeCu₆, CeCoIn₅, YbRh₂Si₂, UPt₃) a lattice of
f-moments hybridizes with the conduction band, producing quasiparticles with
effective masses up to several hundred times $m_e$. Doniach's phase diagram
describes the competition between Kondo screening, which favours a heavy Fermi
liquid, and the RKKY interaction, which favours magnetic order; the quantum
critical point between them shows non-Fermi-liquid behaviour and often
unconventional superconductivity.

### Cuprates and strange metals

<figure class="fig">
<svg viewBox="0 0 720 370" role="img" aria-label="Temperature-doping phase diagram of hole-doped cuprates, schematic">
  <path class="grid" d="M60 310L690 310"/>
  <text class="t2" x="52" y="314.5" text-anchor="end">0</text>
  <path class="grid" d="M60 227.6L690 227.6"/>
  <text class="t2" x="52" y="232.1" text-anchor="end">100</text>
  <path class="grid" d="M60 145.3L690 145.3"/>
  <text class="t2" x="52" y="149.8" text-anchor="end">200</text>
  <path class="grid" d="M60 62.9L690 62.9"/>
  <text class="t2" x="52" y="67.4" text-anchor="end">300</text>
  <path class="grid" d="M60 30L60 310"/>
  <text class="t2" x="60" y="329" text-anchor="middle">0</text>
  <path class="grid" d="M158.4 30L158.4 310"/>
  <text class="t2" x="158.4" y="329" text-anchor="middle">0.05</text>
  <path class="grid" d="M256.9 30L256.9 310"/>
  <text class="t2" x="256.9" y="329" text-anchor="middle">0.1</text>
  <path class="grid" d="M355.3 30L355.3 310"/>
  <text class="t2" x="355.3" y="329" text-anchor="middle">0.15</text>
  <path class="grid" d="M453.8 30L453.8 310"/>
  <text class="t2" x="453.8" y="329" text-anchor="middle">0.2</text>
  <path class="grid" d="M552.2 30L552.2 310"/>
  <text class="t2" x="552.2" y="329" text-anchor="middle">0.25</text>
  <path class="grid" d="M650.6 30L650.6 310"/>
  <text class="t2" x="650.6" y="329" text-anchor="middle">0.3</text>
  <path class="axis" d="M60 310L690 310"/>
  <path class="axis" d="M60 30L60 310"/>
  <text class="t2" x="375" y="351" text-anchor="middle">holes per copper atom, p</text>
  <text class="t2" x="16" y="18">temperature (K)</text>
  <path class="w2" d="M60 46.5L61.4 46.8L62.7 47.7L64.1 49.3L65.4 51.5L66.8 54.3L68.1 57.8L69.5 61.8L70.9 66.5L72.2 71.9L73.6 77.8L74.9 84.4L76.3 91.6L77.7 99.4L79 107.9L80.4 117L81.7 126.7L83.1 137L84.4 148L85.8 159.6L87.2 171.8L88.5 184.7L89.9 198.1L91.2 212.2L92.6 227L93.9 242.3L95.3 258.3L96.7 274.9L98 292.1L99.4 310L99.4 310L60 310Z"/>
  <path class="w1" d="M158.4 310L165.7 304.8L173.1 299.8L180.4 294.9L187.8 290.2L195.1 285.7L202.4 281.4L209.8 277.3L217.1 273.3L224.5 269.5L231.8 265.9L239.2 262.5L246.5 259.3L253.8 256.2L261.2 253.4L268.5 250.7L275.9 248.1L283.2 245.8L290.6 243.7L297.9 241.7L305.2 239.9L312.6 238.3L319.9 236.8L327.3 235.6L334.6 234.5L342 233.6L349.3 232.9L356.6 232.3L364 232L371.3 231.8L378.7 231.8L386 232L393.4 232.3L400.7 232.9L408 233.6L415.4 234.5L422.7 235.6L430.1 236.8L437.4 238.3L444.8 239.9L452.1 241.7L459.4 243.7L466.8 245.8L474.1 248.1L481.5 250.7L488.8 253.4L496.2 256.2L503.5 259.3L510.8 262.5L518.2 265.9L525.5 269.5L532.9 273.3L540.2 277.3L547.6 281.4L554.9 285.7L562.2 290.2L569.6 294.9L576.9 299.8L584.3 304.8L591.6 310L591.6 310L158.4 310Z"/>
  <path class="edge dash" d="M109.2 89.3L133.5 102.6L157.8 116.2L182.1 129.9L206.5 144L225.9 155.4L245.3 167.1L259.9 176L274.5 185L289.1 194.3L303.7 203.7L313.4 210.1L323.1 216.6L332.9 223.2L342.6 229.9L347.4 233.3"/>
  <text class="th" x="375" y="281.2" text-anchor="middle">d-wave superconductor</text>
  <text x="111.2" y="58">antiferromagnetic</text>
  <text x="111.2" y="76">Mott insulator</text>
  <text class="th" x="193.9" y="217.8" text-anchor="middle">pseudogap</text>
  <text class="th" x="428.2" y="132.9" text-anchor="middle">strange metal</text>
  <text class="t2" x="428.2" y="151.9" text-anchor="middle">resistivity ∝ T</text>
  <text class="th" x="634.9" y="194.7" text-anchor="middle">Fermi liquid</text>
  <text class="ti" x="223.4" y="130.5">T*</text>
</svg>
<figcaption>Hole-doped cuprates, schematic. The dome uses the empirical parabola T<sub>c</sub> = 95 K × [1 − 82.6 (p − 0.16)²]; the antiferromagnetic boundary and the pseudogap line T* are drawn at typical values. T* is a crossover seen at slightly different temperatures by different probes, and whether it ends at a critical point under the dome is disputed, so the line stops at the dome.</figcaption>
</figure>

The cuprates consist of CuO₂ planes separated by charge-reservoir layers. The
undoped parent is an antiferromagnetic Mott insulator; hole doping of a few
percent destroys the antiferromagnetism and produces a superconducting dome
peaking near 16% doping, with $d_{x^2-y^2}$ pairing. Around it lie the
**pseudogap** regime (a partial gap above $T_c$ in underdoped samples, with
intertwined charge-density-wave and other orders) and, above optimal doping, a
**strange metal** with resistivity linear in $T$ down to the lowest temperatures
and a scattering rate close to the "Planckian" value $\hbar/\tau \sim k_BT$.
Similar $T$-linear resistivity appears in heavy fermions, pnictides, and twisted
bilayer graphene, which suggests a common mechanism near quantum critical points.
Explaining the pseudogap and the strange metal remains one of the central open
problems of condensed matter physics.

### Quantum spin liquids and flat bands

Frustrated magnets can avoid ordering down to $T = 0$ and form **quantum spin
liquids** with fractionalized spinon excitations and emergent gauge fields.
Kitaev's exactly solvable honeycomb model (2006) motivated work on $\alpha$-RuCl₃;
a half-quantized thermal Hall effect reported in 2018 has not been consistently
reproduced, and no material is yet accepted as a spin liquid beyond reasonable
doubt. **Moiré materials** (twisted graphene, twisted transition-metal
dichalcogenides) create flat bands whose kinetic energy can be tuned by twist
angle, displacement field, and gating, providing Hubbard-model physics, correlated
insulators, superconductivity, and fractional Chern insulators in a single
tunable device.

## Soft condensed matter

Soft matter (liquid crystals, polymers, colloids, membranes, foams) has
characteristic energies comparable to $k_BT$ at room temperature, so thermal
fluctuations, entropy, and mesoscale structure dominate.

### Liquid crystals

Liquid crystals are fluids of anisotropic molecules with partial order:

| Phase | Order | Example |
|---|---|---|
| Nematic | Orientational order along a director $\mathbf{n}$; no positional order | 5CB (display mixtures) |
| Smectic A / C | Orientational order plus 1D layering; director along / tilted from the layer normal | 8CB |
| Cholesteric (chiral nematic) | Director twists helically with pitch comparable to optical wavelengths | Cholesteryl esters |

The elastic energy of a slowly varying director is the Frank free energy,

$$F = \frac{1}{2}\int d^3r\left[K_1(\nabla\cdot\mathbf{n})^2 + K_2\left(\mathbf{n}\cdot\nabla\times\mathbf{n}\right)^2 + K_3\left|\mathbf{n}\times(\nabla\times\mathbf{n})\right|^2\right],$$

with splay, twist, and bend constants $K_i$ of order $10^{-11}$ N. Liquid-crystal
displays switch pixels by using an electric field to reorient a twisted nematic
against these elastic forces (the Fréedericksz transition). Topological defects
(disclinations) in the director field are classified by homotopy theory, like the
spin textures above.

### Polymers

A flexible polymer of $N$ segments of length $l$ is modelled as a random walk. An
ideal chain has mean-square end-to-end distance

$$\langle R^2\rangle = Nl^2, \qquad R \sim N^{1/2}.$$

In a good solvent, excluded volume swells the coil. Flory's argument gives
$R_F \sim N^{\nu}$ with $\nu = 3/(d+2) = 3/5$ in three dimensions, remarkably close
to the renormalization-group value $\nu \approx 0.588$ (de Gennes showed the
problem maps onto the $N \to 0$ limit of the O(N) model). In melts and at the
theta temperature chains are again ideal. Entanglement between long chains
produces viscoelasticity, described by the reptation model.

### Colloids

Colloids are particles of roughly 1 nm to 1 μm suspended in a fluid. The
**DLVO theory** (Derjaguin, Landau, Verwey, Overbeek) treats their stability as a
competition between van der Waals attraction and screened electrostatic
repulsion between charged double layers. The repulsion is screened over the
**Debye length**

$$\lambda_D = \sqrt{\frac{\varepsilon k_BT}{2e^2 n_0}}$$

for a 1:1 electrolyte of number density $n_0$; in water at room temperature
$\lambda_D \approx 0.304\ \text{nm}/\sqrt{I}$ with ionic strength $I$ in mol/L, so
about 1 nm at 0.1 M. Adding salt collapses the barrier and causes aggregation.
Hard-sphere colloids crystallize by entropy alone above a volume fraction of about
0.494, and colloids serve as model systems for studying crystallization, glass
formation, and phase separation directly under a microscope.

## References

1. M. Tinkham, *Introduction to Superconductivity*, 2nd ed. (1996).
2. J. F. Annett, *Superconductivity, Superfluids and Condensates* (2004).
3. S. M. Girvin and K. Yang, *Modern Condensed Matter Physics* (2019).
4. M. Z. Hasan and C. L. Kane, "Colloquium: Topological insulators," *Rev. Mod. Phys.* 82, 3045 (2010).
5. N. P. Armitage, E. J. Mele, A. Vishwanath, "Weyl and Dirac semimetals in three-dimensional solids," *Rev. Mod. Phys.* 90, 015001 (2018).
6. N. Nagaosa and Y. Tokura, "Topological properties and dynamics of magnetic skyrmions," *Nat. Nanotechnol.* 8, 899 (2013).
7. B. Keimer et al., "From quantum matter to high-temperature superconductivity in copper oxides," *Nature* 518, 179 (2015).
8. P. M. Chaikin and T. C. Lubensky, *Principles of Condensed Matter Physics* (1995).
9. Y. Song et al., X. Wu et al., and F. Du et al., three papers on superconductivity in pressurized La-Sc-H, *Nature* (16 December 2026), doi:[10.1038/s41586-026-11438-y](https://doi.org/10.1038/s41586-026-11438-y), [10.1038/s41586-026-11437-z](https://doi.org/10.1038/s41586-026-11437-z), [10.1038/s41586-026-11367-w](https://doi.org/10.1038/s41586-026-11367-w).
10. "Ambient-pressure 151-K superconductivity in HgBa₂Ca₂Cu₃O<sub>8+δ</sub> via pressure quench," [arXiv:2603.12437](https://arxiv.org/abs/2603.12437) (2026).

## See also

- [Graduate-Level Formalism](advanced-formalism.html): BdG theory, K matrices, topological order, and the tenfold way.
- [Disorder & Localization](disorder-and-localization.html): why quantum Hall plateaus need localized states.
- [Metals & Magnetism](metals-and-magnetism.html): Fermi liquids, exchange, and magnetic order.
- [Experimental Techniques](experimental-techniques.html): ARPES, STM, neutron scattering, and transport.
- [Condensed Matter Physics (Hub)](./): crystal structure, band theory, and semiconductors.
