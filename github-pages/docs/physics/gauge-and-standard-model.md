---
layout: docs
title: "QFT: Gauge Theories & the Standard Model"
description: "How local symmetry generates the electromagnetic, weak and strong forces, how the Higgs field gives them their masses, and where the Standard Model stands."
permalink: /docs/physics/gauge-and-standard-model.html
---

The **Standard Model** is a quantum field theory with gauge group $SU(3)_C \times SU(2)_L \times U(1)_Y$, three generations of quarks and leptons, and one scalar doublet, the Higgs field. Its forces follow from one requirement: the theory must be unchanged by symmetry transformations chosen *independently at each spacetime point* (**local gauge invariance**). That forces vector fields into the theory, and those fields are the photon, the $W$ and $Z$ bosons, and the gluons.

This page builds the argument from electromagnetism through non-abelian gauge theory to QCD and the electroweak theory, then shows how the Higgs mechanism gives mass to the $W$, $Z$ and fermions. It assumes the free fields of [Canonical Quantization](qft-quantization.html). Loops and running couplings are developed in [Renormalization](renormalization.html). The measured properties of the particles are on [Particle Physics & Detectors](nuclear-and-particle/particle.html).

**Conventions.** Natural units $\hbar = c = 1$, metric signature $(+,-,-,-)$, covariant derivative $D_\mu = \partial_\mu + igA_\mu$. Many textbooks (e.g. Peskin & Schroeder) use $D_\mu = \partial_\mu - igA_\mu$; this flips the sign of $g$ in the interaction vertex and in the non-abelian term of the field strength, and has no physical consequence.

## The Gauge Principle

### Global versus local symmetry

The free Dirac Lagrangian

$$\mathcal{L}_0 = \bar{\psi}(i\gamma^\mu\partial_\mu - m)\psi$$

is invariant under the **global** $U(1)$ phase rotation $\psi \to e^{i\alpha}\psi$ with constant $\alpha$. By Noether's theorem the symmetry implies a conserved current $j^\mu = \bar\psi\gamma^\mu\psi$, which is conservation of charge.

Now let the phase depend on position, $\psi \to e^{i\alpha(x)}\psi$. The mass term is still invariant, but the derivative picks up an extra piece:

$$\partial_\mu\psi \to e^{i\alpha(x)}\bigl(\partial_\mu\psi + i(\partial_\mu\alpha)\,\psi\bigr).$$

A derivative compares the field at neighbouring points. If each point has its own phase convention, that comparison is not meaningful without extra structure.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 300" role="img" aria-label="Rows of phase dials at neighbouring points: original, rotated by the same angle everywhere, and rotated by different angles with a connection between neighbours">
  <text class="th" x="14" y="53">original</text>
  <text class="t2" x="14" y="71">neighbours differ by 10°</text>
  <path class="grid" d="M254 55L294 55"/>
  <circle class="box" cx="230" cy="55" r="24"/>
  <path class="s1" d="M218.5 58.5L242.4 51.2"/>
  <path class="f1" d="M248.2 49.4L238.9 56L236.8 49.1Z"/>
  <path class="grid" d="M342 55L382 55"/>
  <circle class="box" cx="318" cy="55" r="24"/>
  <path class="s1" d="M307.4 60.5L329.5 49"/>
  <path class="f1" d="M334.9 46.2L326.9 54.4L323.6 48Z"/>
  <path class="grid" d="M430 55L470 55"/>
  <circle class="box" cx="406" cy="55" r="24"/>
  <path class="s1" d="M396.5 62.4L416.3 47"/>
  <path class="f1" d="M421 43.4L414.7 52.8L410.3 47.1Z"/>
  <path class="grid" d="M518 55L558 55"/>
  <circle class="box" cx="494" cy="55" r="24"/>
  <path class="s1" d="M486 63.9L502.7 45.3"/>
  <path class="f1" d="M506.7 40.9L502.1 51.3L496.8 46.5Z"/>
  <path class="grid" d="M606 55L646 55"/>
  <circle class="box" cx="582" cy="55" r="24"/>
  <path class="s1" d="M575.7 65.2L588.8 43.9"/>
  <path class="f1" d="M591.9 38.8L589.3 49.9L583.2 46.1Z"/>
  <circle class="box" cx="670" cy="55" r="24"/>
  <path class="s1" d="M665.7 66.2L674.7 42.9"/>
  <path class="f1" d="M676.9 37.3L676.3 48.7L669.6 46.1Z"/>
  <text class="th" x="14" y="141">global rotation</text>
  <text class="t2" x="14" y="159">still 10° everywhere</text>
  <path class="grid" d="M254 143L294 143"/>
  <circle class="box" cx="230" cy="143" r="24"/>
  <path class="s1" d="M229.2 155L230.9 130"/>
  <path class="f1" d="M231.3 124L234.2 135.1L227 134.6Z"/>
  <path class="grid" d="M342 143L382 143"/>
  <circle class="box" cx="318" cy="143" r="24"/>
  <path class="s1" d="M319.3 154.9L316.6 130.1"/>
  <path class="f1" d="M315.9 124.1L320.7 134.5L313.5 135.2Z"/>
  <path class="grid" d="M430 143L470 143"/>
  <circle class="box" cx="406" cy="143" r="24"/>
  <path class="s1" d="M409.4 154.5L402.3 130.5"/>
  <path class="f1" d="M400.6 124.8L407.1 134.1L400.2 136.2Z"/>
  <path class="grid" d="M518 143L558 143"/>
  <circle class="box" cx="494" cy="143" r="24"/>
  <path class="s1" d="M499.4 153.7L488.1 131.4"/>
  <path class="f1" d="M485.4 126.1L493.5 134.1L487.1 137.3Z"/>
  <path class="grid" d="M606 143L646 143"/>
  <circle class="box" cx="582" cy="143" r="24"/>
  <path class="s1" d="M589.3 152.6L574.1 132.6"/>
  <path class="f1" d="M570.5 127.9L579.9 134.3L574.2 138.6Z"/>
  <circle class="box" cx="670" cy="143" r="24"/>
  <path class="s1" d="M678.8 151.1L660.4 134.2"/>
  <path class="f1" d="M656 130.2L666.4 134.8L661.5 140.1Z"/>
  <text class="th" x="14" y="229">local rotation</text>
  <text class="t2" x="14" y="247">differences scrambled</text>
  <path class="sa" d="M254 231L294 231"/>
  <circle class="hot" cx="230" cy="231" r="24"/>
  <path class="s1" d="M225.7 242.2L234.7 218.9"/>
  <path class="f1" d="M236.9 213.3L236.3 224.7L229.6 222.1Z"/>
  <path class="sa" d="M342 231L382 231"/>
  <circle class="hot" cx="318" cy="231" r="24"/>
  <path class="s1" d="M308.2 224L328.6 238.6"/>
  <path class="f1" d="M333.5 242L322.6 238.7L326.8 232.8Z"/>
  <path class="sa" d="M430 231L470 231"/>
  <circle class="hot" cx="406" cy="231" r="24"/>
  <path class="s1" d="M417.8 233.2L393.2 228.7"/>
  <path class="f1" d="M387.3 227.6L398.6 226L397.3 233.1Z"/>
  <path class="sa" d="M518 231L558 231"/>
  <circle class="hot" cx="494" cy="231" r="24"/>
  <path class="s1" d="M487.9 241.3L500.6 219.8"/>
  <path class="f1" d="M503.6 214.6L501.2 225.8L495.1 222.1Z"/>
  <path class="sa" d="M606 231L646 231"/>
  <circle class="hot" cx="582" cy="231" r="24"/>
  <path class="s1" d="M575.3 221L589.2 241.8"/>
  <path class="f1" d="M592.6 246.8L583.6 239.8L589.5 235.8Z"/>
  <circle class="hot" cx="670" cy="231" r="24"/>
  <path class="s1" d="M680.3 237.2L658.9 224.3"/>
  <path class="f1" d="M653.7 221.2L664.8 223.7L661.1 229.9Z"/>
  <text class="t2" x="450" y="284" text-anchor="middle">gauge field A on each link: the correction between neighbouring phase conventions</text>
</svg>
<figcaption>Each dial is the phase of $\psi$ at one point. A global rotation leaves every difference between neighbours unchanged. A local rotation scrambles the differences, so a derivative on its own means nothing. The gauge field lives on the links and records the angle to subtract before comparing, and it changes under the rotation by exactly the amount that was added.</figcaption>
</figure>

### The covariant derivative

The extra structure is a **connection**: a vector field $A_\mu$ that specifies how to compare phases between neighbouring points. Replace $\partial_\mu$ with the **covariant derivative**

$$D_\mu = \partial_\mu + igA_\mu,$$

and require $D_\mu\psi \to e^{i\alpha(x)}D_\mu\psi$. This fixes the transformation of the gauge field,

$$A_\mu \to A_\mu - \frac{1}{g}\partial_\mu\alpha,$$

which cancels the unwanted term. The gauge-invariant Lagrangian is

$$\mathcal{L} = \bar\psi(i\gamma^\mu D_\mu - m)\psi = \bar\psi(i\gamma^\mu\partial_\mu - m)\psi \;-\; g\,\bar\psi\gamma^\mu\psi\,A_\mu.$$

The interaction $-g\,j^\mu A_\mu$, coupling the conserved current to the gauge field, is not an independent assumption: it is required by local invariance.

### Field strength and the ban on gauge-boson mass

The gauge-invariant combination of derivatives of $A_\mu$ is the **field strength**

$$F_{\mu\nu} = \partial_\mu A_\nu - \partial_\nu A_\mu = \frac{1}{ig}\,[D_\mu, D_\nu],$$

and the unique Lorentz- and gauge-invariant kinetic term of mass dimension four (with parity conserved) is $-\tfrac{1}{4}F_{\mu\nu}F^{\mu\nu}$, which reproduces Maxwell's equations. A mass term $\tfrac{1}{2}m_A^2 A_\mu A^\mu$ is **not** gauge invariant. Perturbatively, an unbroken gauge symmetry therefore keeps its gauge boson massless. The photon is massless for this reason, and the $W$ and $Z$ need the Higgs mechanism because an explicit mass term is not allowed.

In geometric language, $A_\mu$ is a connection on a principal bundle with structure group $G$, $F_{\mu\nu}$ is its curvature, and gauge transformations are changes of local frame. The Aharonov-Bohm effect shows that the gauge-invariant holonomy $\exp\left(-ig\oint A_\mu\,dx^\mu\right)$ is physical even where $F_{\mu\nu} = 0$.

## Quantum Electrodynamics (QED)

QED is the $U(1)$ gauge theory of charged fermions and the photon:

$$\mathcal{L}_{\text{QED}} = \bar{\psi}(i\gamma^\mu D_\mu - m)\psi - \frac{1}{4}F_{\mu\nu}F^{\mu\nu}, \qquad D_\mu = \partial_\mu + ieQA_\mu,$$

where $Q$ is the charge in units of $e > 0$ ($Q = -1$ for the electron). The fine-structure constant $\alpha = e^2/4\pi \approx 1/137.036$ sets the coupling strength.

### Feynman rules

| Element | Momentum-space factor |
|---------|----------------------|
| Vertex (fermion of charge $Q$) | $-ieQ\gamma^\mu$ |
| Fermion propagator | $\dfrac{i(\not{p} + m)}{p^2 - m^2 + i\varepsilon}$ |
| Photon propagator, $R_\xi$ gauge | $\dfrac{-i}{k^2 + i\varepsilon}\left[g^{\mu\nu} - (1-\xi)\dfrac{k^\mu k^\nu}{k^2}\right]$ |

$\xi = 1$ is Feynman gauge and $\xi = 0$ Landau gauge. The $\xi$-dependence cancels in every physical amplitude because the photon couples to a conserved current (the **Ward identity** $k_\mu \mathcal{M}^\mu = 0$).

Tree-level processes include Compton scattering ($\gamma e^- \to \gamma e^-$), Møller ($e^-e^- \to e^-e^-$) and Bhabha ($e^+e^- \to e^+e^-$) scattering, pair annihilation ($e^+e^- \to \gamma\gamma$), and pair production in the field of a nucleus.

### Running coupling

Vacuum polarization screens charge, so the effective coupling grows at short distances, from $1/137.036$ at low energy to about $1/128$ at the $Z$ mass. The calculation is under [QED at one loop](renormalization.html#qed-at-one-loop).

### Precision tests

QED is tested most sharply by the magnetic moments of the electron (0.13 parts per trillion) and muon (124 parts per billion), and both agree with theory; the numbers, and the caveat about the muon's hadronic contribution, are in the [precision table](renormalization.html#precision-status-2026). The $2S_{1/2}$-$2P_{1/2}$ **Lamb shift** in hydrogen, about 1058 MHz, is another direct test: the Dirac equation gives exactly zero, so the whole splitting comes from self-energy and vacuum-polarization loops.

## Non-Abelian Gauge Theory (Yang-Mills)

Yang and Mills (1954) gauged a symmetry whose transformations do not commute. This construction underlies both the strong and weak interactions.

### Matter fields and generators

Let $\psi$ be a multiplet transforming under $SU(N)$:

$$\psi \to U(x)\,\psi, \qquad U(x) = \exp\bigl(i\,\alpha^a(x)\,T^a\bigr), \qquad [T^a, T^b] = if^{abc}T^c,$$

with $a = 1,\dots,N^2-1$ and totally antisymmetric **structure constants** $f^{abc}$. For $SU(2)$, $T^a = \sigma^a/2$ and $f^{abc} = \epsilon^{abc}$; for $SU(3)$, $T^a = \lambda^a/2$ with the Gell-Mann matrices $\lambda^a$. Generators are normalized by $\operatorname{Tr}(T^aT^b) = \tfrac{1}{2}\delta^{ab}$.

### Covariant derivative and field strength

Local invariance requires one gauge field per generator, $A_\mu = A^a_\mu T^a$, with

$$D_\mu = \partial_\mu + igA^a_\mu T^a, \qquad A_\mu \to UA_\mu U^{-1} + \frac{i}{g}(\partial_\mu U)U^{-1}.$$

The field strength follows from the commutator of covariant derivatives, $F_{\mu\nu} = (ig)^{-1}[D_\mu, D_\nu]$:

$$F^a_{\mu\nu} = \partial_\mu A^a_\nu - \partial_\nu A^a_\mu - g f^{abc}A^b_\mu A^c_\nu.$$

Unlike the abelian case, $F_{\mu\nu}$ is not gauge invariant but **covariant**, $F_{\mu\nu} \to UF_{\mu\nu}U^{-1}$, so the invariant kinetic term uses a trace:

$$\mathcal{L}_{\text{YM}} = -\frac{1}{2}\operatorname{Tr}\left(F_{\mu\nu}F^{\mu\nu}\right) = -\frac{1}{4}F^a_{\mu\nu}F^{a\mu\nu}.$$

### Self-interaction

The quadratic term in $F^a_{\mu\nu}$ makes $\mathcal{L}_{\text{YM}}$ contain **cubic and quartic gauge-boson self-couplings**. Physically, the gauge bosons carry the charge they mediate: gluons carry colour, and $W$ bosons carry weak isospin. The photon is neutral and has no tree-level self-coupling. Gluon self-interaction is the origin of asymptotic freedom and, non-perturbatively, of confinement.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 380" role="img" aria-label="Eight interaction vertices of the Standard Model: fermion-photon, quark-gluon, three-gluon, four-gluon, W with a lepton pair, Z with a fermion pair, W pair with photon or Z, and Higgs with a fermion pair">
  <text class="th" x="92" y="24" text-anchor="middle">photon</text>
  <text x="92" y="168" text-anchor="middle">−ieQγ<tspan dy="-5" font-size="12">μ</tspan></text>
  <path class="s1" d="M37 134L92 97"/>
  <path class="f1" d="M73.1 109.7L64.9 120.3L60.3 113.3Z"/>
  <path class="s1" d="M92 97L147 134"/>
  <path class="f1" d="M128.1 121.3L115.3 117.7L119.9 110.7Z"/>
  <path class="s2" d="M92 97L94.9 95.6L96.8 94.2L96.8 92.7L94.9 91.3L92 89.9L89.1 88.5L87.2 87L87.2 85.6L89.1 84.2L92 82.8L94.9 81.3L96.8 79.9L96.8 78.5L94.9 77L92 75.6L89.1 74.2L87.2 72.8L87.2 71.3L89.1 69.9L92 68.5L94.9 67.1L96.8 65.7L96.8 64.2L94.9 62.8L92 61.4L89.1 59.9L87.2 58.5L87.2 57.1L89.1 55.7L92 54.2L94.9 52.8L96.8 51.4L96.8 50L94.9 48.6L92 47.1L89.1 45.7L87.2 44.3L87.2 42.9L89.1 41.4L92 40"/>
  <text class="ti" x="32" y="128" text-anchor="end">f</text>
  <text class="ti" x="152" y="128">f</text>
  <text class="ti" x="104" y="52">γ</text>
  <circle class="head" cx="92" cy="97" r="4"/>
  <text class="th" x="271" y="24" text-anchor="middle">quark and gluon</text>
  <text x="271" y="168" text-anchor="middle">−ig<tspan dy="4" font-size="12">s</tspan><tspan dy="-4">γ</tspan><tspan dy="-5" font-size="12">μ</tspan><tspan dy="5">T</tspan><tspan dy="-5" font-size="12">a</tspan></text>
  <path class="s1" d="M216 134L271 97"/>
  <path class="f1" d="M252.1 109.7L243.9 120.3L239.3 113.3Z"/>
  <path class="s1" d="M271 97L326 134"/>
  <path class="f1" d="M307.1 121.3L294.3 117.7L298.9 110.7Z"/>
  <path class="s3" d="M271 97L271.1 96.6L271.4 96.6L272.2 96.7L273.5 96.6L275.1 95.9L276.8 94.5L278.1 92.2L278.7 89.5L278.3 86.8L276.5 85.2L274.5 84.5L272.7 84.8L271.4 85.9L271 87.5L271.4 89.1L272.7 90.2L274.5 90.5L276.5 89.8L278.3 88.2L279.6 85.7L280 82.8L279.6 79.8L278.3 77.3L276.5 75.7L274.5 75L272.7 75.3L271.4 76.4L271 78L271.4 79.6L272.7 80.7L274.5 81L276.5 80.3L278.3 78.7L279.6 76.2L280 73.2L279.6 70.3L278.3 67.8L276.5 66.2L274.5 65.5L272.7 65.8L271.4 66.9L271 68.5L271.4 70.1L272.7 71.2L274.5 71.5L276.5 70.8L278.3 69.2L279.6 66.7L280 63.8L279.6 60.8L278.3 58.3L276.5 56.7L274.5 56L272.7 56.3L271.4 57.4L271 59L271.4 60.6L272.7 61.7L274.5 62L276.5 61.3L278.3 59.7L279.6 57.2L280 54.2L279.6 51.3L278.3 48.8L276.5 47.2L274.5 46.5L272.7 46.8L271.4 47.9L271 49.5L271.4 51.1L272.7 52.2L274.5 52.5L276.5 51.8L278.3 50.2L278.7 47.5L278.1 44.7L276.8 42.5L275.1 41.1L273.5 40.4L272.2 40.3L271.4 40.4L271.1 40.4L271 40"/>
  <text class="ti" x="211" y="128" text-anchor="end">q</text>
  <text class="ti" x="331" y="128">q</text>
  <text class="ti" x="283" y="52">g</text>
  <circle class="head" cx="271" cy="97" r="4"/>
  <text class="th" x="450" y="24" text-anchor="middle">three gluons</text>
  <text x="450" y="168" text-anchor="middle">∝ g<tspan dy="4" font-size="12">s</tspan><tspan dy="-4"> f</tspan><tspan dy="-5" font-size="12">abc</tspan></text>
  <path class="s3" d="M450 92L450 91.6L450.3 91.6L451.1 91.7L452.3 91.6L453.8 91L455.3 89.7L456.5 87.7L457.1 85.2L456.8 82.7L455.5 80.8L453.5 80.1L451.7 80.5L450.4 81.7L450 83.3L450.4 85L451.7 86.1L453.5 86.5L455.5 85.9L457.3 84.3L458.6 81.9L459 79L458.6 76.1L457.3 73.7L455.5 72.1L453.5 71.5L451.7 71.9L450.4 73L450 74.7L450.4 76.3L451.7 77.5L453.5 77.9L455.5 77.2L457.3 75.6L458.6 73.2L459 70.3L458.6 67.5L457.3 65L455.5 63.4L453.5 62.8L451.7 63.2L450.4 64.4L450 66L450.4 67.6L451.7 68.8L453.5 69.2L455.5 68.6L457.3 67L458.6 64.5L459 61.7L458.6 58.8L457.3 56.4L455.5 54.8L453.5 54.1L451.7 54.5L450.4 55.7L450 57.3L450.4 59L451.7 60.1L453.5 60.5L455.5 59.9L457.3 58.3L458.6 55.9L459 53L458.6 50.1L457.3 47.7L455.5 46.1L453.5 45.5L451.7 45.9L450.4 47L450 48.7L450.4 50.3L451.7 51.5L453.5 51.9L455.5 51.2L456.8 49.3L457.1 46.8L456.5 44.3L455.3 42.3L453.8 41L452.3 40.4L451.1 40.3L450.3 40.4L450 40.4L450 40"/>
  <path class="s3" d="M450 92L450.3 92.2L450.2 92.5L449.7 93.1L449.2 94.3L449 96L449.5 98L450.7 100.1L452.7 101.9L455.2 102.9L457.5 102.3L459 100.9L459.5 99.1L459.1 97.5L457.9 96.3L456.3 96L454.7 96.5L453.5 97.9L453.1 100L453.7 102.4L455.3 104.6L457.6 106.4L460.3 107.4L463.1 107.5L465.4 106.7L466.9 105.2L467.5 103.5L467.1 101.8L465.9 100.7L464.3 100.3L462.6 100.8L461.5 102.2L461.1 104.3L461.7 106.7L463.2 109L465.5 110.7L468.3 111.7L471 111.8L473.3 111L474.9 109.6L475.4 107.8L475 106.2L473.8 105L472.2 104.6L470.6 105.2L469.4 106.6L469 108.6L469.6 111L471.1 113.3L473.5 115.1L476.2 116.1L479 116.1L481.3 115.3L482.8 113.9L483.4 112.1L482.9 110.5L481.8 109.3L480.1 109L478.5 109.5L477.4 110.9L477 113L477.5 115.4L479.1 117.6L481.4 119.4L484.2 120.4L486.9 120.5L489.2 119.7L490.7 118.2L491.3 116.5L490.9 114.8L489.7 113.7L488.1 113.3L486.5 113.8L485.3 115.2L484.9 117.3L485.7 119.5L487.9 121.1L490.4 121.8L492.9 121.7L494.8 120.9L496.1 119.9L496.8 118.8L497.1 118.1L497.3 117.8L497.6 118"/>
  <path class="s3" d="M450 92L449.6 92.2L449.5 91.9L449.2 91.2L448.5 90.1L447.2 89.1L445.2 88.3L442.8 88.2L440.2 88.9L438.1 90.5L437.3 92.7L437.7 94.8L438.8 96.2L440.4 96.7L442.1 96.3L443.3 95.2L443.7 93.5L443.1 91.8L441.6 90.3L439.3 89.5L436.5 89.6L433.8 90.6L431.5 92.4L429.9 94.6L429.3 97L429.7 99.1L430.9 100.5L432.5 101L434.1 100.7L435.3 99.5L435.7 97.9L435.2 96.1L433.6 94.7L431.3 93.9L428.6 93.9L425.8 94.9L423.5 96.7L422 99L421.4 101.4L421.8 103.4L423 104.8L424.6 105.4L426.2 105L427.4 103.8L427.8 102.2L427.2 100.4L425.7 99L423.4 98.2L420.7 98.3L417.9 99.3L415.6 101L414 103.3L413.4 105.7L413.8 107.8L415 109.2L416.6 109.7L418.2 109.3L419.4 108.2L419.9 106.5L419.3 104.8L417.8 103.3L415.5 102.5L412.7 102.6L410 103.6L407.6 105.4L406.1 107.6L405.5 110L405.9 112.1L407.1 113.5L408.7 114L410.3 113.7L411.5 112.5L411.9 110.9L411.4 109.1L409.8 107.7L407.5 107.1L405.1 108.1L403.1 109.9L401.8 112L401.4 114L401.6 115.7L402.1 116.9L402.6 117.5L402.7 117.8L402.4 118"/>
  <circle class="head" cx="450" cy="92" r="4"/>
  <text class="th" x="629" y="24" text-anchor="middle">four gluons</text>
  <text x="629" y="168" text-anchor="middle">∝ g<tspan dy="4" font-size="12">s</tspan><tspan dy="-4">² f f</tspan></text>
  <path class="s3" d="M629 92L628.7 91.7L628.9 91.5L629.5 91L630.3 90L630.9 88.5L630.9 86.5L630.3 84.2L628.8 82.1L626.8 80.5L624.5 80.3L622.6 81.3L621.7 82.9L621.7 84.6L622.6 86L624.1 86.8L625.8 86.7L627.3 85.6L628.2 83.7L628.2 81.3L627.3 78.7L625.5 76.4L623.1 74.8L620.5 74L618 74.3L616.2 75.3L615.3 76.9L615.3 78.6L616.1 80L617.6 80.8L619.3 80.7L620.8 79.6L621.7 77.7L621.8 75.3L620.9 72.7L619.1 70.4L616.7 68.8L614 68L611.6 68.3L609.8 69.3L608.8 70.9L608.8 72.6L609.7 74L611.2 74.8L612.9 74.7L614.4 73.6L615.3 71.7L615.4 69.3L614.4 66.7L612.6 64.4L610.2 62.8L607.6 62L605.2 62.3L603.4 63.3L602.4 64.9L602.4 66.6L603.3 68L604.8 68.8L606.5 68.7L608 67.6L608.9 65.7L608.9 63.3L608 60.7L606.2 58.4L603.8 56.8L601.2 56L598.8 56.3L596.9 57.3L596 58.9L596 60.6L596.9 62L598.3 62.8L600.1 62.7L601.6 61.6L602.5 59.7L602.5 57.3L601.6 54.7L599.8 52.4L597.4 50.8L594.8 50L592.3 50.3L590.5 51.3L589.5 52.9L589.6 54.6L590.4 56L591.9 56.8L593.6 56.7L595.1 55.6L596 53.7L595.6 51.4L593.9 49.5L591.7 48.2L589.4 47.7L587.4 47.9L585.9 48.6L585 49.4L584.5 50L584.3 50.2L584 50"/>
  <path class="s3" d="M629 92L628.7 92.2L628.5 92L628 91.4L627.1 90.6L625.6 89.9L623.6 89.7L621.3 90.2L619.1 91.5L617.4 93.4L617 95.7L617.9 97.6L619.4 98.7L621.1 98.8L622.6 98L623.4 96.6L623.5 94.9L622.5 93.3L620.7 92.3L618.2 92L615.6 92.8L613.2 94.4L611.4 96.7L610.5 99.3L610.5 101.7L611.4 103.6L612.9 104.7L614.7 104.8L616.1 104L617 102.6L617 100.9L616.1 99.3L614.2 98.3L611.8 98L609.2 98.8L606.8 100.4L605 102.7L604.1 105.3L604.1 107.7L605 109.6L606.5 110.7L608.2 110.8L609.7 110L610.6 108.6L610.6 106.9L609.6 105.3L607.8 104.3L605.4 104L602.8 104.8L600.4 106.4L598.6 108.7L597.6 111.3L597.7 113.7L598.6 115.6L600.1 116.7L601.8 116.8L603.3 116L604.2 114.6L604.2 112.9L603.2 111.3L601.4 110.3L599 110L596.3 110.8L593.9 112.4L592.1 114.7L591.2 117.3L591.3 119.7L592.2 121.6L593.7 122.7L595.4 122.8L596.9 122L597.7 120.6L597.7 118.9L596.8 117.3L595 116.3L592.5 116L589.9 116.8L587.5 118.4L585.7 120.7L584.8 123.3L584.8 125.7L585.7 127.6L587.2 128.7L588.9 128.8L590.4 128L591.3 126.6L591.3 124.9L590.4 123.3L588.5 122.3L586.2 122.5L584.2 124.1L582.7 126.2L582.1 128.5L582.1 130.5L582.7 132L583.5 133L584.1 133.5L584.3 133.7L584 134"/>
  <path class="s3" d="M629 92L629.3 91.8L629.5 92L630 92.6L630.9 93.4L632.4 94.1L634.4 94.3L636.7 93.8L638.9 92.5L640.6 90.6L641 88.3L640.1 86.4L638.6 85.3L636.9 85.2L635.4 86L634.6 87.4L634.5 89.1L635.5 90.7L637.3 91.7L639.8 92L642.4 91.2L644.8 89.6L646.6 87.3L647.5 84.7L647.5 82.3L646.6 80.4L645.1 79.3L643.3 79.2L641.9 80L641 81.4L641 83.1L641.9 84.7L643.8 85.7L646.2 86L648.8 85.2L651.2 83.6L653 81.3L653.9 78.7L653.9 76.3L653 74.4L651.5 73.3L649.8 73.2L648.3 74L647.4 75.4L647.4 77.1L648.4 78.7L650.2 79.7L652.6 80L655.2 79.2L657.6 77.6L659.4 75.3L660.4 72.7L660.3 70.3L659.4 68.4L657.9 67.3L656.2 67.2L654.7 68L653.8 69.4L653.8 71.1L654.8 72.7L656.6 73.7L659 74L661.7 73.2L664.1 71.6L665.9 69.3L666.8 66.7L666.7 64.3L665.8 62.4L664.3 61.3L662.6 61.2L661.1 62L660.3 63.4L660.3 65.1L661.2 66.7L663 67.7L665.5 68L668.1 67.2L670.5 65.6L672.3 63.3L673.2 60.7L673.2 58.3L672.3 56.4L670.8 55.3L669.1 55.2L667.6 56L666.7 57.4L666.7 59.1L667.6 60.7L669.5 61.7L671.8 61.5L673.8 59.9L675.3 57.8L675.9 55.5L675.9 53.5L675.3 52L674.5 51L673.9 50.5L673.7 50.3L674 50"/>
  <path class="s3" d="M629 92L629.3 92.3L629.1 92.5L628.5 93L627.7 94L627.1 95.5L627.1 97.5L627.7 99.8L629.2 101.9L631.2 103.5L633.5 103.7L635.4 102.7L636.3 101.1L636.3 99.4L635.4 98L633.9 97.2L632.2 97.3L630.7 98.4L629.8 100.3L629.8 102.7L630.7 105.3L632.5 107.6L634.9 109.2L637.5 110L640 109.7L641.8 108.7L642.7 107.1L642.7 105.4L641.9 104L640.4 103.2L638.7 103.3L637.2 104.4L636.3 106.3L636.2 108.7L637.1 111.3L638.9 113.6L641.3 115.2L644 116L646.4 115.7L648.2 114.7L649.2 113.1L649.2 111.4L648.3 110L646.8 109.2L645.1 109.3L643.6 110.4L642.7 112.3L642.6 114.7L643.6 117.3L645.4 119.6L647.8 121.2L650.4 122L652.8 121.7L654.6 120.7L655.6 119.1L655.6 117.4L654.7 116L653.2 115.2L651.5 115.3L650 116.4L649.1 118.3L649.1 120.7L650 123.3L651.8 125.6L654.2 127.2L656.8 128L659.2 127.7L661.1 126.7L662 125.1L662 123.4L661.1 122L659.7 121.2L657.9 121.3L656.4 122.4L655.5 124.3L655.5 126.7L656.4 129.3L658.2 131.6L660.6 133.2L663.2 134L665.7 133.7L667.5 132.7L668.5 131.1L668.4 129.4L667.6 128L666.1 127.2L664.4 127.3L662.9 128.4L662 130.3L662.4 132.6L664.1 134.5L666.3 135.8L668.6 136.3L670.6 136.1L672.1 135.4L673 134.6L673.5 134L673.7 133.8L674 134"/>
  <circle class="head" cx="629" cy="92" r="4"/>
  <text class="th" x="92" y="214" text-anchor="middle">W boson</text>
  <text x="92" y="358" text-anchor="middle">g/√2, left-handed only</text>
  <path class="s1" d="M37 324L92 287"/>
  <path class="f1" d="M73.1 299.7L64.9 310.3L60.3 303.3Z"/>
  <path class="s1" d="M92 287L147 324"/>
  <path class="f1" d="M128.1 311.3L115.3 307.7L119.9 300.7Z"/>
  <path class="s2" d="M92 287L94.9 285.6L96.8 284.1L96.8 282.7L94.9 281.3L92 279.9L89.1 278.4L87.2 277L87.2 275.6L89.1 274.2L92 272.8L94.9 271.3L96.8 269.9L96.8 268.5L94.9 267.1L92 265.6L89.1 264.2L87.2 262.8L87.2 261.4L89.1 259.9L92 258.5L94.9 257.1L96.8 255.7L96.8 254.2L94.9 252.8L92 251.4L89.1 249.9L87.2 248.5L87.2 247.1L89.1 245.7L92 244.2L94.9 242.8L96.8 241.4L96.8 240L94.9 238.6L92 237.1L89.1 235.7L87.2 234.3L87.2 232.8L89.1 231.4L92 230"/>
  <text class="ti" x="32" y="318" text-anchor="end">e⁻</text>
  <text class="ti" x="152" y="318">ν</text>
  <text class="ti" x="104" y="242">W⁻</text>
  <circle class="head" cx="92" cy="287" r="4"/>
  <text class="th" x="271" y="214" text-anchor="middle">Z boson</text>
  <text x="271" y="358" text-anchor="middle">g/cos θ, unequal L and R</text>
  <path class="s1" d="M216 324L271 287"/>
  <path class="f1" d="M252.1 299.7L243.9 310.3L239.3 303.3Z"/>
  <path class="s1" d="M271 287L326 324"/>
  <path class="f1" d="M307.1 311.3L294.3 307.7L298.9 300.7Z"/>
  <path class="s2" d="M271 287L273.9 285.6L275.8 284.1L275.8 282.7L273.9 281.3L271 279.9L268.1 278.4L266.2 277L266.2 275.6L268.1 274.2L271 272.8L273.9 271.3L275.8 269.9L275.8 268.5L273.9 267.1L271 265.6L268.1 264.2L266.2 262.8L266.2 261.4L268.1 259.9L271 258.5L273.9 257.1L275.8 255.7L275.8 254.2L273.9 252.8L271 251.4L268.1 249.9L266.2 248.5L266.2 247.1L268.1 245.7L271 244.2L273.9 242.8L275.8 241.4L275.8 240L273.9 238.6L271 237.1L268.1 235.7L266.2 234.3L266.2 232.8L268.1 231.4L271 230"/>
  <text class="ti" x="211" y="318" text-anchor="end">f</text>
  <text class="ti" x="331" y="318">f</text>
  <text class="ti" x="283" y="242">Z</text>
  <circle class="head" cx="271" cy="287" r="4"/>
  <text class="th" x="450" y="214" text-anchor="middle">W pair</text>
  <text x="450" y="358" text-anchor="middle">e for γ, g cos θ for Z</text>
  <path class="s2" d="M450 282L452.9 280.7L454.8 279.4L454.8 278.1L452.9 276.8L450 275.5L447.1 274.2L445.2 272.9L445.2 271.6L447.1 270.3L450 269L452.9 267.7L454.8 266.4L454.8 265.1L452.9 263.8L450 262.5L447.1 261.2L445.2 259.9L445.2 258.6L447.1 257.3L450 256L452.9 254.7L454.8 253.4L454.8 252.1L452.9 250.8L450 249.5L447.1 248.2L445.2 246.9L445.2 245.6L447.1 244.3L450 243L452.9 241.7L454.8 240.4L454.8 239.1L452.9 237.8L450 236.5L447.1 235.2L445.2 233.9L445.2 232.6L447.1 231.3L450 230"/>
  <path class="s2" d="M450 282L449.8 285.2L450.1 287.5L451.3 288.1L453.4 287.2L456 285.2L458.6 283.3L460.6 282.4L461.8 283L462.1 285.3L461.9 288.5L461.7 291.7L462 294L463.2 294.6L465.3 293.7L467.9 291.7L470.5 289.8L472.5 288.9L473.7 289.5L474 291.8L473.8 295L473.6 298.2L473.9 300.5L475.1 301.1L477.2 300.2L479.8 298.2L482.4 296.3L484.4 295.4L485.6 296L485.9 298.3L485.7 301.5L485.5 304.7L485.8 307L487 307.6L489.1 306.7L491.7 304.7L494.3 302.8L496.3 301.9L497.5 302.5L497.8 304.8L497.6 308"/>
  <path class="s2" d="M450 282L447.4 280.1L445.3 279.1L444.1 279.8L443.8 282L444 285.2L444.3 288.5L443.9 290.7L442.8 291.4L440.7 290.4L438.1 288.5L435.5 286.6L433.4 285.6L432.2 286.3L431.9 288.5L432.1 291.7L432.4 295L432 297.2L430.8 297.9L428.8 296.9L426.2 295L423.6 293.1L421.5 292.1L420.3 292.8L420 295L420.2 298.2L420.4 301.5L420.1 303.7L418.9 304.4L416.9 303.4L414.3 301.5L411.7 299.6L409.6 298.6L408.4 299.3L408.1 301.5L408.3 304.7L408.5 308L408.2 310.2L407 310.9L405 309.9L402.4 308"/>
  <text class="ti" x="462" y="242">γ, Z</text>
  <text class="ti" x="398" y="326" text-anchor="end">W⁺</text>
  <text class="ti" x="502" y="326">W⁻</text>
  <circle class="head" cx="450" cy="282" r="4"/>
  <text class="th" x="629" y="214" text-anchor="middle">Higgs</text>
  <text x="629" y="358" text-anchor="middle">m / v</text>
  <path class="s1" d="M574 324L629 287"/>
  <path class="f1" d="M610.1 299.7L601.9 310.3L597.3 303.3Z"/>
  <path class="s1" d="M629 287L684 324"/>
  <path class="f1" d="M665.1 311.3L652.3 307.7L656.9 300.7Z"/>
  <path class="s5 dash" d="M629 287L629 230"/>
  <text class="ti" x="569" y="318" text-anchor="end">f</text>
  <text class="ti" x="689" y="318">f</text>
  <text class="ti" x="641" y="242">h</text>
  <circle class="head" cx="629" cy="287" r="4"/>
</svg>
<figcaption>The main vertices. The top row is unbroken gauge theory: the photon has only the first, while gluons also couple to each other because they carry colour. The bottom row is the electroweak sector after symmetry breaking. The Higgs couples in proportion to mass, which is why the measured couplings line up with $m_f/v$.</figcaption>
</figure>

| Property | Abelian ($U(1)$) | Non-abelian ($SU(N)$) |
|----------|------------------|----------------------|
| Number of gauge bosons | 1 | $N^2 - 1$ |
| Gauge bosons charged? | No | Yes (adjoint representation) |
| Field strength | Invariant | Covariant: $F \to UFU^{-1}$ |
| Self-couplings | None | Cubic and quartic |
| Faddeev-Popov ghosts | Decouple | Required in covariant gauges |
| One-loop running (pure gauge) | None | Coupling decreases at high energy |

Quantizing Yang-Mills in a covariant gauge requires **Faddeev-Popov ghosts**, anticommuting scalar fields that cancel unphysical gauge-boson polarizations in loops; the residual **BRST symmetry** of the gauge-fixed action ensures that physical amplitudes are gauge independent and unitary. 't Hooft and Veltman proved in 1971-72 that Yang-Mills theories, including those with spontaneous breaking, are renormalizable (Nobel Prize 1999).

## Quantum Chromodynamics (QCD)

QCD is the $SU(3)_C$ Yang-Mills theory of quarks and gluons.

### Lagrangian

Each quark flavour $q$ is a colour triplet $q_i$, $i = 1,2,3$. With eight gluon fields $G^a_\mu$,

$$\mathcal{L}_{\text{QCD}} = \sum_{q} \bar{q}_i\bigl(i\gamma^\mu (D_\mu)_{ij} - m_q\delta_{ij}\bigr)q_j - \frac{1}{4}G^a_{\mu\nu}G^{a\mu\nu} + \frac{\theta g_s^2}{32\pi^2}G^a_{\mu\nu}\tilde{G}^{a\mu\nu},$$

$$(D_\mu)_{ij} = \delta_{ij}\partial_\mu + ig_s(T^a)_{ij}G^a_\mu, \qquad G^a_{\mu\nu} = \partial_\mu G^a_\nu - \partial_\nu G^a_\mu - g_s f^{abc}G^b_\mu G^c_\nu.$$

The last term, with $\tilde{G}^{a\mu\nu} = \tfrac{1}{2}\epsilon^{\mu\nu\rho\sigma}G^a_{\rho\sigma}$, is a total derivative that nevertheless affects physics through topologically nontrivial field configurations (instantons). It violates CP; see the strong CP problem below.

### Asymptotic freedom

The one-loop coefficient of the strong coupling's running is

$$\beta_0 = 11 - \frac{2}{3}n_f,$$

where $n_f$ is the number of quark flavours lighter than the scale. The 11 comes from gluon loops, which **anti-screen** colour charge, and $-\tfrac23n_f$ is ordinary screening by quark loops. With at most six flavours the gluons win, and $\alpha_s \to 0$ at high energy. This is **asymptotic freedom** (Gross, Wilczek, Politzer, 1973; Nobel Prize 2004), and it is why quarks behave as nearly free partons in deep-inelastic scattering. The measured value is $\alpha_s(M_Z) = 0.1180 \pm 0.0009$. Going down in energy the coupling grows until perturbation theory fails at a scale $\Lambda_{\text{QCD}}$ of a few hundred MeV. The running and its solution are plotted under [running couplings in practice](renormalization.html#qcd).

### Confinement and the origin of hadron mass

At distances beyond about $1/\Lambda_{\text{QCD}} \sim 1$ fm, lattice QCD shows the static quark-antiquark potential rising linearly (the Cornell form):

$$V(r) \approx -\frac{4}{3}\frac{\alpha_s}{r} + \sigma r, \qquad \sigma \approx 0.9\ \text{GeV/fm}.$$

In everyday units that is a constant force of about $1.4\times10^5$ N, the weight of 15 tonnes, however far apart the quarks are, until the flux tube breaks.

Chromoelectric flux is squeezed into a tube, and pulling quarks apart eventually makes it energetically favourable to create a new $q\bar q$ pair. Only colour singlets appear as free particles: mesons ($q\bar q$), baryons ($qqq$), and exotic multiquark states such as the tetraquarks and pentaquarks seen at LHCb. A proof that pure Yang-Mills theory has a mass gap is a Clay Millennium Prize Problem.

Confinement also explains where visible mass comes from. The up and down quarks have masses of only a few MeV, yet the proton weighs $938$ MeV. Lattice QCD computes the light-hadron spectrum from first principles to percent-level accuracy; nearly all of the nucleon mass is gluon field energy and quark kinetic energy, not Higgs-generated quark mass. Spontaneous breaking of approximate chiral symmetry by the quark condensate $\langle\bar q q\rangle \neq 0$ makes the pions light pseudo-Goldstone bosons.

## Electroweak Unification

The Glashow-Weinberg-Salam theory is an $SU(2)_L \times U(1)_Y$ gauge theory. $SU(2)_L$ acts only on **left-handed** fermions, which is why the charged weak interaction violates parity maximally. The $U(1)$ charge is **weak hypercharge** $Y$, related to electric charge by

$$Q = T_3 + Y.$$

There are four gauge fields: $W^{1,2,3}_\mu$ with coupling $g$ and $B_\mu$ with coupling $g'$.

### Quantum numbers of one generation

| Field | $SU(3)_C$ | $SU(2)_L$ | $Y$ | Electric charges |
|-------|-----------|-----------|-----|------------------|
| $Q_L = (u_L, d_L)$ | 3 | 2 | $+\tfrac{1}{6}$ | $+\tfrac{2}{3}, -\tfrac{1}{3}$ |
| $u_R$ | 3 | 1 | $+\tfrac{2}{3}$ | $+\tfrac{2}{3}$ |
| $d_R$ | 3 | 1 | $-\tfrac{1}{3}$ | $-\tfrac{1}{3}$ |
| $L_L = (\nu_L, e_L)$ | 1 | 2 | $-\tfrac{1}{2}$ | $0, -1$ |
| $e_R$ | 1 | 1 | $-1$ | $-1$ |
| Higgs $\phi$ | 1 | 2 | $+\tfrac{1}{2}$ | $+1, 0$ |

The other two generations repeat this pattern with heavier masses. No right-handed neutrino appears in the minimal model.

### Mixing into physical bosons

After symmetry breaking the mass eigenstates are

$$W^\pm_\mu = \frac{1}{\sqrt{2}}\left(W^1_\mu \mp iW^2_\mu\right), \qquad \begin{pmatrix} Z_\mu \\ A_\mu \end{pmatrix} = \begin{pmatrix} \cos\theta_W & -\sin\theta_W \\ \sin\theta_W & \cos\theta_W \end{pmatrix}\begin{pmatrix} W^3_\mu \\ B_\mu \end{pmatrix},$$

with the **weak mixing angle** $\tan\theta_W = g'/g$. The photon $A_\mu$ couples to $Q$ with strength

$$e = g\sin\theta_W = g'\cos\theta_W,$$

so the electromagnetic coupling is fixed by the two electroweak couplings. Experimentally $\sin^2\theta_W = 0.23122 \pm 0.00006$ (in the $\overline{\text{MS}}$ scheme at the $Z$ mass). The $W^\pm$ mediate charged-current processes such as beta decay; the $Z$ mediates the **neutral currents** discovered at CERN's Gargamelle bubble chamber in 1973, the first confirmation of the theory.

At energies far below $m_W$, $W$ exchange reduces to Fermi's four-fermion contact interaction with

$$\frac{G_F}{\sqrt{2}} = \frac{g^2}{8m_W^2}, \qquad G_F \approx 1.166\times 10^{-5}\ \text{GeV}^{-2},$$

which explains why the weak interaction is weak: not a small coupling ($g \approx 0.65$ is larger than $e \approx 0.31$), but a heavy mediator.

## The Higgs Mechanism

Gauge invariance forbids explicit masses for the $W$ and $Z$, and also for the fermions, since $m\bar\psi\psi = m(\bar\psi_L\psi_R + \bar\psi_R\psi_L)$ couples an $SU(2)_L$ doublet to a singlet. Both problems are solved by **spontaneous symmetry breaking**: the Lagrangian keeps the full symmetry, but the vacuum does not.

### The Higgs potential

The Higgs field is an $SU(2)_L$ doublet $\phi$ with hypercharge $\tfrac{1}{2}$ and potential

$$V(\phi) = -\mu^2\,\phi^\dagger\phi + \lambda\left(\phi^\dagger\phi\right)^2, \qquad \mu^2 > 0,\ \lambda > 0.$$

<figure class="fig fig--wide">
<svg viewBox="0 0 720 330" role="img" aria-label="Computed Higgs potential against field value: maximum at zero, minima at plus and minus 246 GeV of depth 104 GeV to the fourth power">
  <path class="grid" d="M56 218.5L700 218.5"/>
  <text class="t2" x="49" y="222.5" text-anchor="end">−1</text>
  <path class="grid" d="M56 143.1L700 143.1"/>
  <text class="t2" x="49" y="147.1" text-anchor="end">0</text>
  <path class="grid" d="M56 67.7L700 67.7"/>
  <text class="t2" x="49" y="71.7" text-anchor="end">1</text>
  <path class="grid" d="M102 275L102 30"/>
  <text class="t2" x="102" y="292" text-anchor="middle">−300</text>
  <path class="grid" d="M194 275L194 30"/>
  <text class="t2" x="194" y="292" text-anchor="middle">−200</text>
  <path class="grid" d="M286 275L286 30"/>
  <text class="t2" x="286" y="292" text-anchor="middle">−100</text>
  <path class="grid" d="M378 275L378 30"/>
  <text class="t2" x="378" y="292" text-anchor="middle">0</text>
  <path class="grid" d="M470 275L470 30"/>
  <text class="t2" x="470" y="292" text-anchor="middle">100</text>
  <path class="grid" d="M562 275L562 30"/>
  <text class="t2" x="562" y="292" text-anchor="middle">200</text>
  <path class="grid" d="M654 275L654 30"/>
  <text class="t2" x="654" y="292" text-anchor="middle">300</text>
  <path class="axis" d="M56 30L56 275L700 275"/>
  <path class="s1" d="M56 139.3L59.2 146.5L62.4 153.4L65.7 159.9L68.9 166L72.1 171.8L75.3 177.3L78.5 182.5L81.8 187.4L85 192L88.2 196.3L91.4 200.3L94.6 204L97.9 207.5L101.1 210.7L104.3 213.6L107.5 216.3L110.7 218.8L114 221L117.2 223L120.4 224.8L123.6 226.4L126.8 227.8L130.1 229L133.3 230L136.5 230.9L139.7 231.5L142.9 232L146.2 232.3L149.4 232.5L152.6 232.5L155.8 232.4L159 232.1L162.3 231.8L165.5 231.2L168.7 230.6L171.9 229.9L175.1 229L178.4 228.1L181.6 227L184.8 225.9L188 224.7L191.2 223.3L194.5 222L197.7 220.5L200.9 219L204.1 217.4L207.3 215.8L210.6 214.1L213.8 212.4L217 210.6L220.2 208.8L223.4 207L226.7 205.1L229.9 203.2L233.1 201.3L236.3 199.4L239.5 197.4L242.8 195.5L246 193.5L249.2 191.6L252.4 189.6L255.6 187.7L258.9 185.7L262.1 183.8L265.3 181.9L268.5 180L271.7 178.1L275 176.3L278.2 174.4L281.4 172.7L284.6 170.9L287.8 169.2L291.1 167.5L294.3 165.8L297.5 164.2L300.7 162.7L303.9 161.2L307.2 159.7L310.4 158.3L313.6 157L316.8 155.7L320 154.4L323.3 153.2L326.5 152.1L329.7 151L332.9 150L336.1 149.1L339.4 148.2L342.6 147.4L345.8 146.7L349 146L352.2 145.4L355.5 144.8L358.7 144.4L361.9 144L365.1 143.7L368.3 143.4L371.6 143.2L374.8 143.1L378 143.1L381.2 143.1L384.4 143.2L387.7 143.4L390.9 143.7L394.1 144L397.3 144.4L400.5 144.8L403.8 145.4L407 146L410.2 146.7L413.4 147.4L416.6 148.2L419.9 149.1L423.1 150L426.3 151L429.5 152.1L432.7 153.2L436 154.4L439.2 155.7L442.4 157L445.6 158.3L448.8 159.7L452.1 161.2L455.3 162.7L458.5 164.2L461.7 165.8L464.9 167.5L468.2 169.2L471.4 170.9L474.6 172.7L477.8 174.4L481 176.3L484.3 178.1L487.5 180L490.7 181.9L493.9 183.8L497.1 185.7L500.4 187.7L503.6 189.6L506.8 191.6L510 193.5L513.2 195.5L516.5 197.4L519.7 199.4L522.9 201.3L526.1 203.2L529.3 205.1L532.6 207L535.8 208.8L539 210.6L542.2 212.4L545.4 214.1L548.7 215.8L551.9 217.4L555.1 219L558.3 220.5L561.5 222L564.8 223.3L568 224.7L571.2 225.9L574.4 227L577.6 228.1L580.9 229L584.1 229.9L587.3 230.6L590.5 231.2L593.7 231.8L597 232.1L600.2 232.4L603.4 232.5L606.6 232.5L609.8 232.3L613.1 232L616.3 231.5L619.5 230.9L622.7 230L625.9 229L629.2 227.8L632.4 226.4L635.6 224.8L638.8 223L642 221L645.3 218.8L648.5 216.3L651.7 213.6L654.9 210.7L658.1 207.5L661.4 204L664.6 200.3L667.8 196.3L671 192L674.2 187.4L677.5 182.5L680.7 177.3L683.9 171.8L687.1 166L690.3 159.9L693.6 153.4L696.8 146.5L700 139.3"/>
  <path class="axis" d="M56 143.1L700 143.1"/>
  <circle class="box" cx="378" cy="143.1" r="5.5"/>
  <circle class="fa" cx="604.5" cy="232.5" r="6.5"/>
  <text x="378" y="129.1" text-anchor="middle">symmetric point (unstable)</text>
  <text class="th" x="604.5" y="254.5" text-anchor="middle">vacuum, φ = v</text>
  <path class="edge" d="M600.5 210.5L567.5 210.5"/>
  <path class="head" d="M561.5 210.5L572.3 206.9L572.3 214.1Z"/>
  <path class="edge" d="M608.5 210.5L641.5 210.5"/>
  <path class="head" d="M647.5 210.5L636.7 214.1L636.7 206.9Z"/>
  <text class="t2" x="604.5" y="180.5" text-anchor="middle">h: radial motion</text>
  <text class="t2" x="604.5" y="196.5" text-anchor="middle">is the Higgs boson</text>
  <text class="t2" x="378" y="316" text-anchor="middle">field value √2|φ| along one direction (GeV)</text>
  <text class="t2" x="12" y="20">V (10⁸ GeV⁴)</text>
</svg>
<figcaption>The potential along one field direction, computed with $v = 246$ GeV and $m_h = 125.13$ GeV. The curvature at the minimum is $m_h^2$, which has been measured. The rest of the curve is the Standard Model's assumption, and only the self-coupling tests it. In the full four-dimensional field space the minima form a three-sphere, and motion along it gives the three modes absorbed by $W^\pm$ and $Z$.</figcaption>
</figure>

The origin is a local maximum. The minima lie at $\phi^\dagger\phi = \mu^2/2\lambda \equiv v^2/2$, and in unitary gauge the vacuum and its fluctuations can be written

$$\langle\phi\rangle = \frac{1}{\sqrt{2}}\begin{pmatrix} 0 \\ v \end{pmatrix}, \qquad \phi(x) = \frac{1}{\sqrt{2}}\begin{pmatrix} 0 \\ v + h(x) \end{pmatrix}, \qquad v = \frac{\mu}{\sqrt{\lambda}} = \left(\sqrt{2}\,G_F\right)^{-1/2} \approx 246\ \text{GeV}.$$

The vacuum is invariant only under the combination $Q = T_3 + Y$, so $SU(2)_L \times U(1)_Y \to U(1)_{\text{EM}}$.

### Goldstone bosons are eaten

**Goldstone's theorem**: spontaneously breaking a continuous *global* symmetry produces one massless scalar per broken generator. Here three of the four generators are broken, but the symmetry is *gauged*, and the three would-be Goldstone modes can be removed by a gauge transformation. They reappear as the **longitudinal polarizations** of three gauge bosons, which become massive (a massive vector has three polarizations, a massless one two). Degrees of freedom are conserved:

| Before breaking | After breaking |
|-----------------|----------------|
| 4 massless gauge bosons $\times$ 2 = 8 | $W^+, W^-, Z$: 3 $\times$ 3 = 9 |
| Complex doublet: 4 real scalars | Photon: 2 |
| **Total 12** | Higgs boson $h$: 1. **Total 12** |

```mermaid
graph LR
    subgraph Before["Unbroken SU(2)_L x U(1)_Y"]
        W12["W1, W2"]
        W3["W3"]
        B["B"]
        G["3 Goldstone modes"]
        HR["radial mode"]
    end
    subgraph After["Broken to U(1)_EM"]
        WPM["W+ and W- (massive)"]
        Z["Z (massive)"]
        A["photon (massless)"]
        H["Higgs boson h"]
    end
    W12 --> WPM
    W3 --> Z
    B --> Z
    W3 --> A
    B --> A
    G -- "eaten: longitudinal modes" --> WPM
    G -- "eaten" --> Z
    HR --> H
```

### Masses

Substituting $\langle\phi\rangle$ into the kinetic term $|D_\mu\phi|^2$ gives

$$m_W = \frac{gv}{2}, \qquad m_Z = \frac{\sqrt{g^2 + g'^2}\,v}{2} = \frac{m_W}{\cos\theta_W}, \qquad m_\gamma = 0, \qquad m_h = \sqrt{2\lambda}\,v.$$

The tree-level relation $\rho \equiv m_W^2/(m_Z^2\cos^2\theta_W) = 1$ is a consequence of the Higgs being a doublet (a "custodial" symmetry of the potential); measured deviations are small and accounted for by loops of the top quark and Higgs. With $m_h = 125.13$ GeV the quartic coupling is $\lambda = m_h^2/2v^2 \approx 0.13$.

**Check the numbers.** With $v = 246.2$ GeV and $g \approx 0.652$, $m_W = gv/2 \approx 80.26$ GeV. With $\sin^2\theta_W = 0.2312$, $m_Z = 80.26/\sqrt{0.7688} \approx 91.5$ GeV. The measured masses are 80.36 and 91.19 GeV. The 0.4% miss in $m_Z$ is real: it comes from the loop corrections that the tree-level formula leaves out, dominated by the top quark.

**Fermion masses** come from gauge-invariant **Yukawa couplings**. For one generation,

$$\mathcal{L}_{\text{Yuk}} = -y_d\,\bar{Q}_L\phi\,d_R - y_u\,\bar{Q}_L\tilde\phi\,u_R - y_e\,\bar{L}_L\phi\,e_R + \text{h.c.}, \qquad \tilde\phi = i\sigma^2\phi^*,$$

which yield $m_f = y_f v/\sqrt{2}$. The Yukawa couplings span from $y_e \approx 3\times 10^{-6}$ to $y_t \approx 1$.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 350" role="img" aria-label="Fermion masses on a logarithmic scale from the electron at half a MeV to the top quark at 172.6 GeV, with Yukawa couplings on the upper axis">
  <path class="grid" d="M211.9 290L211.9 50"/>
  <text class="t2" x="211.9" y="307" text-anchor="middle">1 MeV</text>
  <path class="grid" d="M293.2 290L293.2 50"/>
  <text class="t2" x="293.2" y="307" text-anchor="middle">10</text>
  <path class="grid" d="M374.6 290L374.6 50"/>
  <text class="t2" x="374.6" y="307" text-anchor="middle">100</text>
  <path class="grid" d="M455.9 290L455.9 50"/>
  <text class="t2" x="455.9" y="307" text-anchor="middle">1 GeV</text>
  <path class="grid" d="M537.3 290L537.3 50"/>
  <text class="t2" x="537.3" y="307" text-anchor="middle">10</text>
  <path class="grid" d="M618.6 290L618.6 50"/>
  <text class="t2" x="618.6" y="307" text-anchor="middle">100</text>
  <path class="grid" d="M700 290L700 50"/>
  <text class="t2" x="700" y="307" text-anchor="middle">1 TeV</text>
  <path class="axis" d="M155 50L155 290L700 290"/>
  <path class="axis" d="M231.5 50L231.5 56"/>
  <text class="t2" x="231.5" y="42" text-anchor="middle">10⁻⁵</text>
  <path class="axis" d="M312.8 50L312.8 56"/>
  <text class="t2" x="312.8" y="42" text-anchor="middle">10⁻⁴</text>
  <path class="axis" d="M394.2 50L394.2 56"/>
  <text class="t2" x="394.2" y="42" text-anchor="middle">10⁻³</text>
  <path class="axis" d="M475.5 50L475.5 56"/>
  <text class="t2" x="475.5" y="42" text-anchor="middle">10⁻²</text>
  <path class="axis" d="M556.9 50L556.9 56"/>
  <text class="t2" x="556.9" y="42" text-anchor="middle">10⁻¹</text>
  <path class="axis" d="M638.2 50L638.2 56"/>
  <text class="t2" x="638.2" y="42" text-anchor="middle">1</text>
  <path class="axis" d="M155 50L700 50"/>
  <text class="t2" x="410" y="20" text-anchor="middle">Yukawa coupling</text>
  <text class="t2" x="410" y="330" text-anchor="middle">mass</text>
  <text class="th" x="12" y="104">up-type quarks</text>
  <path class="grid" d="M239.1 100L637.9 100"/>
  <circle class="f1" cx="239.1" cy="100" r="7"/>
  <text class="ti" x="239.1" y="86" text-anchor="middle">u</text>
  <text class="t2" x="239.1" y="124" text-anchor="middle">2.16 MeV</text>
  <circle class="f1" cx="464.5" cy="100" r="7"/>
  <text class="ti" x="464.5" y="86" text-anchor="middle">c</text>
  <text class="t2" x="464.5" y="124" text-anchor="middle">1.273 GeV</text>
  <circle class="f1" cx="637.9" cy="100" r="7"/>
  <text class="ti" x="637.9" y="86" text-anchor="middle">t</text>
  <text class="t2" x="637.9" y="124" text-anchor="middle">172.6 GeV</text>
  <text class="th" x="12" y="176">down-type quarks</text>
  <path class="grid" d="M266.5 172L506.5 172"/>
  <circle class="f2" cx="266.5" cy="172" r="7"/>
  <text class="ti" x="266.5" y="158" text-anchor="middle">d</text>
  <text class="t2" x="266.5" y="196" text-anchor="middle">4.7 MeV</text>
  <circle class="f2" cx="372" cy="172" r="7"/>
  <text class="ti" x="372" y="158" text-anchor="middle">s</text>
  <text class="t2" x="372" y="196" text-anchor="middle">92.9 MeV</text>
  <circle class="f2" cx="506.5" cy="172" r="7"/>
  <text class="ti" x="506.5" y="158" text-anchor="middle">b</text>
  <text class="t2" x="506.5" y="196" text-anchor="middle">4.186 GeV</text>
  <text class="th" x="12" y="248">charged leptons</text>
  <path class="grid" d="M188.1 244L476.2 244"/>
  <circle class="f3" cx="188.1" cy="244" r="7"/>
  <text class="ti" x="188.1" y="230" text-anchor="middle">e</text>
  <text class="t2" x="188.1" y="268" text-anchor="middle">0.511 MeV</text>
  <circle class="f3" cx="376.5" cy="244" r="7"/>
  <text class="ti" x="376.5" y="230" text-anchor="middle">μ</text>
  <text class="t2" x="376.5" y="268" text-anchor="middle">105.66 MeV</text>
  <circle class="f3" cx="476.2" cy="244" r="7"/>
  <text class="ti" x="476.2" y="230" text-anchor="middle">τ</text>
  <text class="t2" x="476.2" y="268" text-anchor="middle">1.777 GeV</text>
</svg>
<figcaption>Masses on a logarithmic scale (PDG 2026; light quarks at 2 GeV, charm and bottom at their own mass, top from direct measurement). The upper axis converts each mass to its Yukawa coupling $y = \sqrt2\,m/v$. Only the top has a coupling near 1, and nothing in the Standard Model explains the spread of five and a half orders of magnitude. Neutrinos would lie at least six decades further left.</figcaption>
</figure>

With three generations the Yukawa couplings are $3\times 3$ matrices. Diagonalizing them misaligns the up- and down-type mass bases, producing the **CKM matrix**: three mixing angles and one CP-violating phase (Kobayashi-Maskawa, Nobel Prize 2008), which is the only confirmed source of CP violation in the quark sector.

## The Standard Model

### Gauge structure and breaking pattern

$$SU(3)_C \times SU(2)_L \times U(1)_Y \;\xrightarrow{\;\langle\phi\rangle\;}\; SU(3)_C \times U(1)_{\text{EM}}$$

| Force | Gauge group | Carriers | Mass | Coupling at $m_Z$ | Range |
|-------|-------------|----------|------|-------------------|-------|
| Strong | $SU(3)_C$ | 8 gluons | 0 | $\alpha_s \approx 0.118$ | $\sim 1$ fm (confinement) |
| Electromagnetic | $U(1)_{\text{EM}}$ | photon | 0 | $\alpha \approx 1/128$ | Infinite |
| Weak | $SU(2)_L \times U(1)_Y$ (broken) | $W^\pm$, $Z$ | 80.4, 91.2 GeV | $\alpha_W = g^2/4\pi \approx 1/30$ | $\sim 10^{-3}$ fm |

Gravity is not part of the Standard Model; at accessible energies it is negligible for individual particles (the gravitational attraction between two protons is about $10^{-36}$ of their electric repulsion).

### Particle content and masses

The fermions are the three generations of the [quantum-number table](#quantum-numbers-of-one-generation), with the masses plotted above. The bosons are the massless photon and eight gluons, the $W^\pm$ at $80.3625 \pm 0.0077$ GeV, the $Z$ at $91.1879 \pm 0.0020$ GeV, and the Higgs at $125.13 \pm 0.11$ GeV (PDG 2026). Charges, lifetimes and discovery history are on [Particle Physics & Detectors](nuclear-and-particle/particle.html#the-particles).

### The Lagrangian

$$\mathcal{L}_{\text{SM}} = -\frac{1}{4}\sum_{\text{gauge}} F^a_{\mu\nu}F^{a\mu\nu} + \sum_{\psi}\bar\psi\,i\gamma^\mu D_\mu\psi + \left(D_\mu\phi\right)^\dagger\left(D^\mu\phi\right) - V(\phi) + \mathcal{L}_{\text{Yuk}} + \mathcal{L}_{\theta}.$$

Each $D_\mu$ contains exactly the gauge fields under which that field is charged. Given the gauge group and the representations in the table above, renormalizability fixes the form of every term. What is not fixed are the numerical parameters:

| Sector | Parameters | Count |
|--------|-----------|-------|
| Gauge couplings | $g_s$, $g$, $g'$ | 3 |
| Higgs potential | $\mu^2$, $\lambda$ | 2 |
| Quark masses | 6 Yukawa eigenvalues | 6 |
| Charged-lepton masses | 3 Yukawa eigenvalues | 3 |
| Quark mixing (CKM) | 3 angles + 1 phase | 4 |
| QCD vacuum angle | $\bar\theta$ | 1 |
| **Total (massless neutrinos)** | | **19** |

Adding neutrino masses brings three masses and the four-parameter PMNS lepton mixing matrix (26 total), plus two further phases if neutrinos are Majorana particles.

### Anomaly cancellation

A chiral gauge theory is consistent only if its gauge anomalies cancel. These are triangle diagrams that would break gauge invariance at the quantum level. Writing every fermion as a left-handed Weyl field (so $u_R$ contributes as a left-handed antiquark with $Y = -\tfrac{2}{3}$, and so on), the conditions for one generation are:

| Anomaly | Condition | Check |
|---------|-----------|-------|
| $U(1)_Y^3$ | $\sum Y^3 = 0$ | $6\left(\tfrac{1}{6}\right)^3 + 3\left(-\tfrac{2}{3}\right)^3 + 3\left(\tfrac{1}{3}\right)^3 + 2\left(-\tfrac{1}{2}\right)^3 + 1^3 = 0$ |
| $SU(2)_L^2\,U(1)_Y$ | $\sum_{\text{doublets}} Y = 0$ | $3\cdot\tfrac{1}{6} - \tfrac{1}{2} = 0$ |
| $SU(3)_C^2\,U(1)_Y$ | $\sum_{\text{triplets}} Y = 0$ | $2\cdot\tfrac{1}{6} - \tfrac{2}{3} + \tfrac{1}{3} = 0$ |
| Gravitational $U(1)_Y$ | $\sum Y = 0$ | $6\cdot\tfrac{1}{6} - 3\cdot\tfrac{2}{3} + 3\cdot\tfrac{1}{3} - 2\cdot\tfrac{1}{2} + 1 = 0$ |

Every condition requires quarks and leptons together, with the colour factor 3; neither sector is consistent alone. Given the field content, these conditions (with a Yukawa coupling to the Higgs) fix the hypercharges up to normalization, which in turn explains why the proton and electron charges are exactly opposite. The general theory of anomalies is on [Modern Frontiers](qft-frontiers.html#anomalies).

### Experimental milestones

| Year | Result | Where |
|------|--------|-------|
| 1973 | Weak neutral currents | CERN (Gargamelle) |
| 1974 | Charm quark ($J/\psi$) | SLAC, Brookhaven |
| 1979 | Gluon (three-jet events) | DESY (PETRA) |
| 1983 | $W$ and $Z$ bosons | CERN ($Sp\bar pS$: UA1, UA2) |
| 1989-2000 | Three light neutrino species; per-mille electroweak precision tests | CERN (LEP), SLAC (SLC) |
| 1995 | Top quark | Fermilab (CDF, D0) |
| 1998 | Neutrino oscillations (neutrino mass) | Super-Kamiokande |
| 2000 | Tau neutrino directly observed | Fermilab (DONUT) |
| 2012 | Higgs boson | CERN (ATLAS, CMS) |

### Current status (2026)

**$W$ mass.** The mass of the $W$ can be predicted from the other parameters, so measuring it tests the loop corrections. The values below are from the [2026 PDG review](https://pdg.lbl.gov/2026/reviews/rpp2026-rev-w-mass.pdf).

<figure class="fig fig--wide">
<svg viewBox="0 0 720 340" role="img" aria-label="W boson mass measurements: LEP 80.376, D0 80.383, LHCb 80.354, ATLAS 80.3665, CMS 80.3602 all agree with the average 80.3625 and the prediction 80.357, while CDF 2022 at 80.4335 lies far to the right">
  <path class="grid" d="M224 290L224 20"/>
  <text class="t2" x="224" y="307" text-anchor="middle">80.32</text>
  <path class="grid" d="M292 290L292 20"/>
  <text class="t2" x="292" y="307" text-anchor="middle">80.34</text>
  <path class="grid" d="M360 290L360 20"/>
  <text class="t2" x="360" y="307" text-anchor="middle">80.36</text>
  <path class="grid" d="M428 290L428 20"/>
  <text class="t2" x="428" y="307" text-anchor="middle">80.38</text>
  <path class="grid" d="M496 290L496 20"/>
  <text class="t2" x="496" y="307" text-anchor="middle">80.40</text>
  <path class="grid" d="M564 290L564 20"/>
  <text class="t2" x="564" y="307" text-anchor="middle">80.42</text>
  <path class="grid" d="M632 290L632 20"/>
  <text class="t2" x="632" y="307" text-anchor="middle">80.44</text>
  <path class="axis" d="M190 20L190 290L700 290"/>
  <rect class="w2" stroke-opacity="0" x="329.4" y="20" width="40.8" height="270"/>
  <text x="14" y="45">LEP</text>
  <path class="s1" d="M302.2 40L526.6 40"/>
  <circle class="f1" cx="414.4" cy="40" r="5.5"/>
  <text x="14" y="78">D0</text>
  <path class="s1" d="M360 73L516.4 73"/>
  <circle class="f1" cx="438.2" cy="73" r="5.5"/>
  <text x="14" y="111">LHCb</text>
  <path class="s1" d="M230.8 106L448.4 106"/>
  <circle class="f1" cx="339.6" cy="106" r="5.5"/>
  <text x="14" y="144">ATLAS</text>
  <path class="s1" d="M328 139L436.2 139"/>
  <circle class="f1" cx="382.1" cy="139" r="5.5"/>
  <text x="14" y="177">CMS</text>
  <path class="s1" d="M327 172L394.3 172"/>
  <circle class="f1" cx="360.7" cy="172" r="5.5"/>
  <text x="14" y="210">CDF (2022)</text>
  <path class="s5" d="M577.9 205L641.9 205"/>
  <circle class="f5" cx="609.9" cy="205" r="5.5"/>
  <text class="th" x="14" y="243">Average without CDF</text>
  <path class="s3" d="M342.3 238L394.7 238"/>
  <circle class="f3" cx="368.5" cy="238" r="5.5"/>
  <text class="th" x="14" y="276">Electroweak fit</text>
  <path class="s2" d="M329.4 271L370.2 271"/>
  <circle class="f2" cx="349.8" cy="271" r="5.5"/>
  <text class="t2" x="609.9" y="192" text-anchor="middle">80.4335 ± 0.0094</text>
  <text class="t2" x="406.5" y="243">80.3625 ± 0.0077</text>
  <text class="t2" x="445" y="326" text-anchor="middle">W mass (GeV)</text>
</svg>
<figcaption>$W$ mass measurements in the May 2026 combination of the LHC-TeV working group, which the 2026 PDG review adopts. Including CDF drops the compatibility of the set to 0.06%. Without it the rest agree at 97%, so the average leaves CDF out. The disagreement itself has not been explained.</figcaption>
</figure>

**Higgs properties.** Couplings to $W$ and $Z$ are measured to 5-6% and those to the third generation to 6-21%, all consistent with the Standard Model. There is evidence, short of a discovery, for the decay to muons. The self-coupling, which determines the shape of the potential, is still nearly unconstrained: the joint ATLAS and CMS Run 2 analysis allows $-0.71 < \kappa_\lambda < 6.1$ at 95% confidence, where 1 is the Standard Model. The LHC ended Run 3 and entered Long Shutdown 3 on 29 June 2026. The High-Luminosity LHC, due to start in June 2030, is projected to measure it to about 30%.

**Flavour.** The lepton-universality anomalies in $R_K$ and $R_{K^*}$ disappeared in LHCb's 2022 reanalysis. In $b\to c\tau\nu$ decays, the August 2026 average of $R(D)$ and $R(D^*)$ is still $3.7\sigma$ from the prediction, or about $2\sigma$ if a preliminary BaBar result is included. The first row of the CKM matrix sums to $0.9984 \pm 0.0007$, a $2.3\sigma$ shortfall from unitarity.

**Neutrino mass.** KATRIN bounds the effective electron-neutrino mass below 0.45 eV (90% CL, 2025); it finished taking data in October 2025 and the full data set is still being analysed. Cosmology gives a stronger but model-dependent limit: DESI with the CMB finds $\sum m_\nu < 0.064$ eV (95%) if dark energy is a cosmological constant, just above the oscillation minimum of about 0.059 eV, and 0.16 eV if dark energy may evolve. JUNO, running since August 2025, has already improved the solar oscillation parameters and is aimed at the mass ordering.

### What the Standard Model leaves out

| Problem | Description | Proposed directions |
|---------|-------------|---------------------|
| Neutrino masses | Oscillations require masses the minimal model lacks | Right-handed neutrinos, seesaw mechanism |
| Dark matter | About 85% of matter is non-baryonic and not an SM particle | WIMPs, axions, sterile neutrinos, hidden sectors |
| Baryon asymmetry | CKM CP violation is far too small to explain the matter excess | Leptogenesis, new CP phases, first-order electroweak transition |
| Hierarchy problem | Why $m_h \ll M_{\text{Pl}}$ despite quadratic sensitivity to high scales | Supersymmetry, compositeness, anthropic/landscape arguments |
| Strong CP problem | Neutron EDM limits imply $\lvert\bar\theta\rvert \lesssim 10^{-10}$ with no reason within the SM | Peccei-Quinn symmetry and the axion |
| Flavour puzzle | Unexplained Yukawa hierarchies and mixing patterns | Flavour symmetries, extra dimensions |
| Gravity and dark energy | No quantum theory of gravity; cosmological constant unexplained | [String theory](string-theory/), [other approaches](relativity/quantum-gravity.html) |

Grand unified theories embed the three gauge factors in a single group such as $SU(5)$ or $SO(10)$, where one generation fits a single representation (the $SO(10)$ spinor $\mathbf{16}$, including a right-handed neutrino) and anomaly cancellation becomes automatic. Their generic prediction, proton decay, has not been observed: Super-Kamiokande bounds the $p \to e^+\pi^0$ lifetime above $2.4\times 10^{34}$ years (90% CL), ruling out minimal non-supersymmetric $SU(5)$. Whether the three couplings meet at a single scale can be tested in the [unification lab](renormalization.html#lab-running-couplings).

## See also

- [Renormalization & the RG](renormalization.html): beta functions, running couplings and effective field theory.
- [Path Integrals & Methods](qft-methods.html): Feynman rules, gauge fixing and ghosts.
- [Particle Physics & Detectors](nuclear-and-particle/particle.html): how these particles are produced and measured.
- [Modern Frontiers](qft-frontiers.html): anomalies, amplitudes and holography.
- [Emergent Phases](condensed-matter/emergent-phases.html): the Anderson-Higgs mechanism in superconductors.
