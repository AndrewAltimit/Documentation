---
layout: docs
title: "QFT: Renormalization & the Renormalization Group"
permalink: /docs/physics/renormalization.html
description: "Why loop integrals diverge, how measured quantities absorb the infinities, how couplings change with energy, and why low-energy physics looks renormalizable."
---

An electron is never seen without the cloud of virtual particles around it, so the charge an experiment measures is not the number written in the Lagrangian, and it depends on how closely the experiment looks. **Renormalization** rewrites a theory in terms of measured quantities. When that is done, the divergent loop integrals of quantum field theory give finite predictions. What remains is the **renormalization group** (RG), the dependence of couplings on scale. It explains why quarks are nearly free at high energy, why $\alpha$ is $1/137$ in atoms and about $1/128$ at the $Z$ mass, and why a fluid and a magnet share the same critical exponents.

{% include lab.html id="running-couplings" title="Do the forces unify?" caption="Inverse couplings of the three gauge forces, run upward from their measured values at one loop. In the Standard Model the lines miss each other by a wide margin. Switch to the supersymmetric spectrum with its threshold near 2 TeV and they nearly meet. Then try alternatives: seven extra Higgs doublets come just as close without supersymmetry, at a scale proton decay appears to exclude, while extra complete generations tilt all three lines together and never change the mismatch." %}

The slopes of those lines come from loop diagrams. The rest of the page derives one such slope, and then explains what running means. It assumes the Feynman-diagram machinery of [Path Integrals & Methods](qft-methods.html).

## Where the Divergences Come From

A loop in a Feynman diagram integrates over the momentum of a virtual particle, and nothing in the theory bounds that momentum. The simplest case is the one-loop "tadpole" correction to the scalar propagator in $\phi^4$ theory with $\mathcal{L}_{\text{int}} = -\tfrac{\lambda}{4!}\phi^4$:

$$-iM^2_{\text{1-loop}} = \frac{-i\lambda}{2}\int\frac{d^4k}{(2\pi)^4}\,\frac{i}{k^2 - m^2 + i\varepsilon} \quad\xrightarrow{\text{Wick rotate}}\quad M^2_{\text{1-loop}} = \frac{\lambda}{2}\int\frac{d^4k_E}{(2\pi)^4}\,\frac{1}{k_E^2 + m^2}.$$

At large $k_E$ the integrand falls as $1/k_E^2$ while the measure grows as $k_E^3\,dk_E$. With a cutoff $\Lambda$ on $k_E$, the integral grows as $\Lambda^2$: the correction to the mass is **quadratically divergent**. The integral trusts the theory at arbitrarily high momentum, where it has never been tested, and the divergence is the penalty for that.

**UV and IR divergences are different problems.** Ultraviolet divergences come from large loop momenta and are dealt with by renormalization. **Infrared** divergences arise in theories with massless particles, from soft (low-energy) or collinear emissions. They are not removed by renormalization. They cancel in any physically measurable quantity once real emission of unresolved soft photons or gluons is included together with the virtual corrections (the Bloch-Nordsieck and Kinoshita-Lee-Nauenberg theorems). The rest of this page is about UV divergences.

### Power counting

The **superficial degree of divergence** $D$ of a diagram is the number of powers of loop momentum in the numerator minus the number in the denominator. The integral goes as $\Lambda^D$ for $D > 0$, as $\ln\Lambda$ for $D = 0$, and converges superficially for $D < 0$. Dimensional analysis gives $D$ without drawing the diagram. In $d$ spacetime dimensions, a diagram with external fields of mass dimensions $[\phi_e]$ and vertices with couplings $g_v$ has

$$D = d - \sum_{\text{external}}[\phi_e] - \sum_{\text{vertices}}[g_v].$$

For $\phi^4$ theory in four dimensions ($[\phi] = 1$, $[\lambda] = 0$) this gives $D = 4 - E$. Only the 2-point function (quadratic) and the 4-point function (logarithmic) diverge. For QED ($[\psi] = 3/2$, $[A] = 1$, $[e] = 0$), $D = 4 - \tfrac{3}{2}E_\psi - E_\gamma$. Symmetries reduce the actual divergence below the superficial one:

| QED amplitude | External legs | $D$ | Actual behaviour | Reason |
|---------------|---------------|-----|------------------|--------|
| Electron self-energy | $2\psi$ | 1 | logarithmic | chiral symmetry: $\delta m \propto m$ |
| Photon self-energy (vacuum polarization) | $2\gamma$ | 2 | logarithmic | Ward identity forces $\Pi^{\mu\nu} \propto q^2g^{\mu\nu} - q^\mu q^\nu$ |
| Electron-photon vertex | $2\psi + 1\gamma$ | 0 | logarithmic | none |
| Three-photon amplitude | $3\gamma$ | 1 | vanishes | Furry's theorem (charge conjugation) |
| Light-by-light scattering | $4\gamma$ | 0 | finite | gauge invariance |

So QED has three independent divergent quantities. They are absorbed into three renormalization constants, fixing the mass, the charge and the field normalization.

### Renormalizability and the dimension of couplings

Power counting also classifies theories. If every coupling has mass dimension $[g] \ge 0$, only finitely many amplitudes diverge, and a finite set of counterterms absorbs all divergences to all orders: the theory is **renormalizable**. A coupling with $[g] < 0$ makes $D$ grow with the number of vertices. New divergent amplitudes then appear at every order, and each needs a new parameter, which in the old terminology makes the theory **non-renormalizable**. The Wilsonian terms for the same classification are:

| Class | Coupling dimension in $d = 4$ | Operator dimension | Low-energy behaviour | Examples |
|-------|-------------------------------|--------------------|----------------------|----------|
| Relevant | $[g] > 0$ | $< 4$ | grows toward the IR | mass terms $m^2\phi^2$, the cosmological constant |
| Marginal | $[g] = 0$ | $= 4$ | runs logarithmically | gauge couplings, Yukawa couplings, $\lambda\phi^4$ |
| Irrelevant | $[g] < 0$ | $> 4$ | suppressed by $(E/\Lambda)^{\dim - 4}$ | Fermi's $G_F$, Newton's $G_N$, the Weinberg operator |

Every coupling in the Standard Model Lagrangian is relevant or marginal. The [Wilsonian section](#the-wilsonian-renormalization-group) below explains why this is to be expected and is not a coincidence.

## Regularization

Before a divergence can be subtracted it has to be made finite in a controlled way. A **regulator** introduces a parameter that makes every integral finite. Physical predictions must not depend on it once renormalization is complete.

| Scheme | Prescription | Preserves | Breaks or obscures | Typical use |
|--------|--------------|-----------|--------------------|-------------|
| Momentum cutoff | restrict $\lvert k_E\rvert < \Lambda$ | intuition: $\Lambda$ is where the theory stops being trusted | Lorentz and gauge invariance | Wilsonian RG, condensed matter |
| Pauli-Villars | $\dfrac{1}{k^2 - m^2} \to \dfrac{1}{k^2 - m^2} - \dfrac{1}{k^2 - M^2}$, then $M \to \infty$ | Lorentz invariance; gauge invariance in QED | non-abelian gauge invariance | QED, anomaly calculations |
| Dimensional regularization | continue to $d = 4 - \epsilon$ dimensions | Lorentz and gauge invariance | power divergences are invisible; $\gamma^5$ is ambiguous | essentially all Standard Model loop calculations |
| Lattice | discretize spacetime with spacing $a$, so $\Lambda \sim \pi/a$ | gauge invariance (Wilson's formulation), non-perturbative | Lorentz invariance (recovered as $a \to 0$); chiral fermions need special care | lattice QCD |

### Dimensional regularization

Loop integrals converge in low enough dimension. Evaluate them for general $d$ and continue analytically to $d = 4 - \epsilon$. The basic one-loop integral in Minkowski signature is

$$\int\frac{d^d\ell}{(2\pi)^d}\,\frac{1}{(\ell^2 - \Delta + i\varepsilon)^n} = \frac{(-1)^n\,i}{(4\pi)^{d/2}}\,\frac{\Gamma\!\left(n - \frac{d}{2}\right)}{\Gamma(n)}\left(\frac{1}{\Delta}\right)^{n - d/2}.$$

For $n = 2$, which is the log-divergent case in four dimensions, the divergence shows up as a pole of the Gamma function:

$$\Gamma\!\left(\frac{\epsilon}{2}\right)\left(\frac{4\pi}{\Delta}\right)^{\epsilon/2} = \frac{2}{\epsilon} - \gamma_E + \ln 4\pi - \ln\Delta + O(\epsilon).$$

In $d$ dimensions a four-dimensional coupling acquires a mass dimension. To keep it dimensionless one writes $\lambda \to \lambda\,\mu^{\epsilon}$, which introduces an arbitrary **renormalization scale** $\mu$. Physical results cannot depend on $\mu$, and that requirement is the origin of the renormalization group. Dimensional regularization sets scaleless integrals such as $\int d^d\ell/\ell^2$ to zero, so power divergences never appear. This is technically convenient. It also hides the sensitivity of scalar masses to heavy scales that underlies the [hierarchy problem](#open-problems).

## Renormalized Perturbation Theory

The *bare* parameters in the Lagrangian are never measured directly. Rewrite them as *renormalized* (finite, measured) parameters plus **counterterms**, and fix the counterterms order by order so that divergences cancel.

### Counterterms

For $\phi^4$ theory, rescale the bare field and parameters (subscript 0) by renormalization constants:

$$\phi_0 = \sqrt{Z_\phi}\,\phi, \qquad Z_\phi m_0^2 = m^2 + \delta_m, \qquad Z_\phi^2\lambda_0 = \lambda\mu^{\epsilon} + \delta_\lambda\mu^{\epsilon}, \qquad Z_\phi = 1 + \delta_Z.$$

The bare Lagrangian then splits into the original form with renormalized parameters plus a counterterm Lagrangian:

$$\mathcal{L} = \frac{1}{2}(\partial_\mu\phi)^2 - \frac{1}{2}m^2\phi^2 - \frac{\lambda\mu^{\epsilon}}{4!}\phi^4 + \frac{1}{2}\delta_Z(\partial_\mu\phi)^2 - \frac{1}{2}\delta_m\phi^2 - \frac{\delta_\lambda\mu^{\epsilon}}{4!}\phi^4.$$

The counterterms are treated as additional vertices. For example, $\delta_\lambda$ gives a vertex $-i\delta_\lambda$. A theory is renormalizable when a finite set of such terms (three in this case) is enough at every order.

### Worked example: the one-loop beta function of $\phi^4$

At one loop the four-point amplitude receives the "fish" diagram in the $s$, $t$ and $u$ channels, each with symmetry factor $\tfrac12$.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 190" role="img" aria-label="Tree-level four-point vertex plus the three one-loop fish diagrams in the s, t and u channels">
  <text class="th" x="70" y="26" text-anchor="middle">tree</text>
  <path class="s1" d="M35 135L105 65"/>
  <path class="s1" d="M35 65L105 135"/>
  <circle class="head" cx="70" cy="100" r="4"/>
  <text x="70" y="168" text-anchor="middle">−iλ</text>
  <text x="148" y="105" text-anchor="middle">+</text>
  <circle class="head" cx="213" cy="100" r="4"/>
  <path class="s1" d="M213 100L180 65"/>
  <path class="s1" d="M213 100L180 135"/>
  <circle class="head" cx="277" cy="100" r="4"/>
  <path class="s1" d="M277 100L310 65"/>
  <path class="s1" d="M277 100L310 135"/>
  <ellipse class="s1" cx="245" cy="100" rx="32" ry="22"/>
  <text class="th" x="245" y="26" text-anchor="middle">s channel</text>
  <text class="t2" x="245" y="168" text-anchor="middle">p² = s = (p₁+p₂)²</text>
  <text x="337" y="105" text-anchor="middle">+</text>
  <ellipse class="s1" cx="425" cy="100" rx="20" ry="30"/>
  <circle class="head" cx="425" cy="70" r="4"/>
  <circle class="head" cx="425" cy="130" r="4"/>
  <path class="s1" d="M365 58L425 70L485 58"/>
  <path class="s1" d="M365 142L425 130L485 142"/>
  <text class="th" x="425" y="26" text-anchor="middle">t channel</text>
  <text class="t2" x="425" y="168" text-anchor="middle">p² = t = (p₁−p₃)²</text>
  <text x="517" y="105" text-anchor="middle">+</text>
  <ellipse class="s1" cx="605" cy="100" rx="20" ry="30"/>
  <circle class="head" cx="605" cy="70" r="4"/>
  <circle class="head" cx="605" cy="130" r="4"/>
  <path class="s1" d="M545 58L605 70L667 142"/>
  <path class="s1" d="M545 142L605 130L667 58"/>
  <text class="th" x="605" y="26" text-anchor="middle">u channel</text>
  <text class="t2" x="605" y="168" text-anchor="middle">p² = u = (p₁−p₄)²</text>
</svg>
<figcaption>The four-point amplitude of $\phi^4$ theory to one loop. The three loops differ only in which pair of external momenta flows through them, so they give the same function evaluated at $s$, $t$ and $u$.</figcaption>
</figure>

With Feynman parameters and the master integral above,

$$\frac{(-i\lambda)^2}{2}\int\frac{d^d\ell}{(2\pi)^d}\,\frac{i}{\ell^2 - m^2}\,\frac{i}{(\ell + p)^2 - m^2} = \frac{i\lambda^2}{32\pi^2}\int_0^1 dx\left[\frac{2}{\epsilon} - \gamma_E + \ln 4\pi - \ln\frac{m^2 - x(1-x)p^2}{\mu^2}\right].$$

The full amplitude at this order is $i\mathcal{M} = -i\lambda - i\delta_\lambda + (\text{fish})_s + (\text{fish})_t + (\text{fish})_u$. In the $\overline{\text{MS}}$ scheme the counterterm removes exactly the pole together with its $-\gamma_E + \ln 4\pi$ companion:

$$\delta_\lambda = \frac{3\lambda^2}{32\pi^2}\left(\frac{2}{\epsilon} - \gamma_E + \ln 4\pi\right), \qquad \mathcal{M} = -\lambda - \frac{\lambda^2}{32\pi^2}\sum_{p^2 = s,t,u}\int_0^1 dx\,\ln\frac{m^2 - x(1-x)p^2}{\mu^2}.$$

$\mathcal{M}$ is finite and is a physical amplitude, so it cannot depend on the arbitrary $\mu$. Its explicit $\ln\mu^2$ dependence must be cancelled by $\mu$-dependence of $\lambda$. Setting $\mu\,d\mathcal{M}/d\mu = 0$ at this order gives

$$\beta(\lambda) \equiv \mu\frac{d\lambda}{d\mu} = \frac{3\lambda^2}{16\pi^2} + O(\lambda^3).$$

The factor 3 is the number of channels. The coupling grows at high energy: starting from $\lambda = 1$, raising the scale by a factor of $10^3$ gives $1/\lambda = 1 - \tfrac{3}{16\pi^2}\ln 10^3$, or $\lambda \approx 1.15$. At one loop the tadpole does not depend on momentum, so $\delta_Z = 0$ at this order and wavefunction renormalization first appears at two loops.

### Renormalization schemes

The divergent part of each counterterm is fixed, but its finite part is a convention. The choice of convention is the **scheme**. Different schemes give different values for "the mass" or "the coupling", but relations between physical observables are the same in all of them (up to higher-order terms not yet computed).

| Scheme | Definition | Pros | Cons |
|--------|------------|------|------|
| On-shell (physical) | pole of the propagator at the physical mass with unit residue; coupling fixed by an amplitude at a physical point (e.g. Thomson scattering, $q^2 = 0$, for $\alpha$) | parameters are directly measurable | awkward for quarks (no physical pole mass for confined particles) and at high energy (large logarithms) |
| MS | subtract only the $1/\epsilon$ poles | simplest algebra | leaves $\ln 4\pi - \gamma_E$ everywhere |
| $\overline{\text{MS}}$ | subtract $\frac{2}{\epsilon} - \gamma_E + \ln 4\pi$ | standard for QCD and electroweak; mass-independent RG | parameters such as $\alpha_s(\mu)$ and $\overline{m}_t(\mu)$ depend on $\mu$ and are not directly observable |
| Momentum subtraction (MOM) | conditions imposed at a Euclidean point $p^2 = -\mu^2$ | natural for the lattice and Wilsonian intuition | gauge dependent |

Top-quark mass determinations illustrate the point: the $\overline{\text{MS}}$ mass $\overline{m}_t(\overline{m}_t)$ and the pole mass differ by roughly 10 GeV, so a quoted top mass is only meaningful together with its scheme.

## QED at One Loop

<figure class="fig fig--wide">
<svg viewBox="0 0 720 230" role="img" aria-label="The three one-loop QED diagrams: electron self-energy, vacuum polarization and vertex correction">
  <text class="th" x="120" y="26" text-anchor="middle">electron self-energy</text>
  <text class="th" x="360" y="26" text-anchor="middle">vacuum polarization</text>
  <text class="th" x="600" y="26" text-anchor="middle">vertex correction</text>
  <path class="s1" d="M20 140L70 140"/>
  <path class="f1" d="M54.5 140L41.9 144.2L41.9 135.8Z"/>
  <path class="s1" d="M70 140L170 140"/>
  <path class="f1" d="M132 140L119.4 144.2L119.4 135.8Z"/>
  <path class="s1" d="M170 140L220 140"/>
  <path class="f1" d="M204.5 140L191.9 144.2L191.9 135.8Z"/>
  <path class="s2" d="M70 140L73 138.7L74.8 137.4L74.9 136.1L73.2 134.6L70.5 132.9L67.8 131L66.3 129.1L66.7 127.6L68.8 126.5L72 125.9L75.2 125.5L77.4 124.8L77.8 123.6L76.7 121.7L74.5 119.2L72.5 116.6L71.6 114.5L72.3 113.1L74.7 112.7L77.9 113L81.2 113.4L83.4 113.4L84.2 112.4L83.6 110.2L82.2 107.3L81 104.2L80.7 101.8L81.8 100.7L84.2 101L87.3 102.2L90.2 103.6L92.4 104.2L93.4 103.4L93.4 101.2L93 97.9L92.7 94.7L93.1 92.3L94.5 91.6L96.6 92.5L99.2 94.5L101.7 96.7L103.6 97.8L104.8 97.4L105.4 95.2L105.9 92L106.5 88.8L107.6 86.7L109.1 86.3L111 87.8L112.9 90.5L114.6 93.2L116.1 94.9L117.4 94.8L118.7 93L120 90L121.5 87.1L123.1 85.3L124.7 85.4L126 87.4L127.1 90.5L128 93.6L129 95.7L130.2 95.9L132 94.5L134.1 92L136.4 89.7L138.4 88.4L139.9 89L140.6 91.2L140.8 94.5L140.8 97.8L141.1 100L142.2 100.6L144.3 99.7L147 97.9L149.9 96.3L152.2 95.7L153.4 96.6L153.5 99L152.7 102.2L151.8 105.3L151.5 107.5L152.5 108.5L154.7 108.2L157.8 107.3L161 106.5L163.4 106.6L164.3 107.8L163.7 110.1L162.1 113L160.3 115.7L159.4 117.8L160 118.9L162.2 119.2L165.5 119.2L168.8 119.4L171 120.1L171.6 121.6L170.4 123.7L168 125.9L165.5 128L164.1 129.8L164.3 131L166.4 132L169.5 132.9L172.6 134L174.6 135.3L174.7 136.9L172.9 138.5L170 140"/>
  <circle class="head" cx="70" cy="140" r="4"/>
  <circle class="head" cx="170" cy="140" r="4"/>
  <path class="s2" d="M255 140L256.3 142.9L257.6 144.8L258.9 144.8L260.2 142.9L261.5 140L262.8 137.1L264.1 135.2L265.4 135.2L266.7 137.1L268 140L269.3 142.9L270.6 144.8L271.9 144.8L273.2 142.9L274.5 140L275.8 137.1L277.1 135.2L278.4 135.2L279.7 137.1L281 140L282.3 142.9L283.6 144.8L284.9 144.8L286.2 142.9L287.5 140L288.8 137.1L290.1 135.2L291.4 135.2L292.7 137.1L294 140L295.3 142.9L296.6 144.8L297.9 144.8L299.2 142.9L300.5 140L301.8 137.1L303.1 135.2L304.4 135.2L305.7 137.1L307 140L308.3 142.9L309.6 144.8L310.9 144.8L312.2 142.9L313.5 140L314.8 137.1L316.1 135.2L317.4 135.2L318.7 137.1L320 140"/>
  <path class="s2" d="M400 140L401.3 142.9L402.6 144.8L403.9 144.8L405.2 142.9L406.5 140L407.8 137.1L409.1 135.2L410.4 135.2L411.7 137.1L413 140L414.3 142.9L415.6 144.8L416.9 144.8L418.2 142.9L419.5 140L420.8 137.1L422.1 135.2L423.4 135.2L424.7 137.1L426 140L427.3 142.9L428.6 144.8L429.9 144.8L431.2 142.9L432.5 140L433.8 137.1L435.1 135.2L436.4 135.2L437.7 137.1L439 140L440.3 142.9L441.6 144.8L442.9 144.8L444.2 142.9L445.5 140L446.8 137.1L448.1 135.2L449.4 135.2L450.7 137.1L452 140L453.3 142.9L454.6 144.8L455.9 144.8L457.2 142.9L458.5 140L459.8 137.1L461.1 135.2L462.4 135.2L463.7 137.1L465 140"/>
  <circle class="s1" cx="360" cy="140" r="40"/>
  <path class="f1" d="M369 100L356.4 104.2L356.4 95.8Z"/>
  <path class="f1" d="M351 180L363.6 175.8L363.6 184.2Z"/>
  <circle class="head" cx="320" cy="140" r="4"/>
  <circle class="head" cx="400" cy="140" r="4"/>
  <path class="s2" d="M600 50L597.1 51.5L595.2 53L595.2 54.5L597.1 56L600 57.5L602.9 59L604.8 60.5L604.8 62L602.9 63.5L600 65L597.1 66.5L595.2 68L595.2 69.5L597.1 71L600 72.5L602.9 74L604.8 75.5L604.8 77L602.9 78.5L600 80L597.1 81.5L595.2 83L595.2 84.5L597.1 86L600 87.5L602.9 89L604.8 90.5L604.8 92L602.9 93.5L600 95"/>
  <path class="s1" d="M520 190L560 142.5"/>
  <path class="f1" d="M546.5 158.5L541.6 170.9L535.2 165.5Z"/>
  <path class="s1" d="M560 142.5L600 95"/>
  <path class="f1" d="M586.5 111L581.6 123.4L575.2 118Z"/>
  <path class="s1" d="M600 95L640 142.5"/>
  <path class="f1" d="M626.5 126.5L615.2 119.5L621.6 114.1Z"/>
  <path class="s1" d="M640 142.5L680 190"/>
  <path class="f1" d="M666.5 174L655.2 167L661.6 161.6Z"/>
  <path class="s2" d="M560 142.5L561.3 145.4L562.7 147.3L564 147.3L565.3 145.4L566.7 142.5L568 139.6L569.3 137.7L570.7 137.7L572 139.6L573.3 142.5L574.7 145.4L576 147.3L577.3 147.3L578.7 145.4L580 142.5L581.3 139.6L582.7 137.7L584 137.7L585.3 139.6L586.7 142.5L588 145.4L589.3 147.3L590.7 147.3L592 145.4L593.3 142.5L594.7 139.6L596 137.7L597.3 137.7L598.7 139.6L600 142.5L601.3 145.4L602.7 147.3L604 147.3L605.3 145.4L606.7 142.5L608 139.6L609.3 137.7L610.7 137.7L612 139.6L613.3 142.5L614.7 145.4L616 147.3L617.3 147.3L618.7 145.4L620 142.5L621.3 139.6L622.7 137.7L624 137.7L625.3 139.6L626.7 142.5L628 145.4L629.3 147.3L630.7 147.3L632 145.4L633.3 142.5L634.7 139.6L636 137.7L637.3 137.7L638.7 139.6L640 142.5"/>
  <circle class="head" cx="600" cy="95" r="4"/>
  <circle class="head" cx="560" cy="142.5" r="4"/>
  <circle class="head" cx="640" cy="142.5" r="4"/>
  <text x="120" y="185" text-anchor="middle">mass and field:</text>
  <text class="ti" x="120" y="205" text-anchor="middle">δm, Z₂</text>
  <text class="ti" x="360" y="205" text-anchor="middle">charge:  Z₃</text>
  <text class="t2" x="600" y="216" text-anchor="middle">Z₁ = Z₂;  finite part gives g − 2</text>
</svg>
<figcaption>The three divergent one-loop diagrams of QED (electrons blue, photons orange). Every ultraviolet divergence of the theory is one of these, nested or repeated.</figcaption>
</figure>

The counterterms $\delta_2$ (electron field), $\delta_m$ (mass), $\delta_3$ (photon field) and $\delta_1$ (vertex) absorb their divergences.

**Electron self-energy.**

$$-i\Sigma_2(p) = (-ie)^2\int\frac{d^4k}{(2\pi)^4}\,\gamma^\mu\,\frac{i(\not{p} - \not{k} + m)}{(p - k)^2 - m^2 + i\varepsilon}\,\gamma_\mu\,\frac{-i}{k^2 + i\varepsilon}.$$

The resulting mass shift is proportional to $m$ itself, $\delta m \approx \frac{3\alpha}{4\pi}\,m\ln(\Lambda^2/m^2)$. A massless electron would have an extra chiral symmetry that forbids a mass from being generated, so fermion masses are *technically natural*. Scalar masses have no such protection.

**Vacuum polarization.** The Ward identity forces $\Pi^{\mu\nu}(q) = (q^2g^{\mu\nu} - q^\mu q^\nu)\,\Pi(q^2)$, so the photon remains massless. In dimensional regularization,

$$\Pi_2(q^2) = -\frac{2\alpha}{\pi}\int_0^1 dx\;x(1-x)\left[\frac{2}{\epsilon} - \gamma_E + \ln 4\pi - \ln\frac{m^2 - x(1-x)q^2}{\mu^2}\right].$$

After on-shell subtraction ($\hat\Pi_2(q^2) = \Pi_2(q^2) - \Pi_2(0)$) the effective coupling is $\alpha_{\text{eff}}(q^2) = \alpha/[1 - \hat\Pi_2(q^2)]$. At large spacelike momentum transfer this becomes

$$\alpha_{\text{eff}}(q^2) \approx \frac{\alpha}{1 - \dfrac{\alpha}{3\pi}\ln\dfrac{-q^2}{A\,m^2}}, \qquad A = e^{5/3}, \qquad -q^2 \gg m^2.$$

Virtual pairs screen the bare charge, so the effective charge increases as the probe gets closer. At atomic distances the same effect gives the Uehling potential, which contributes about $-27$ MHz to the hydrogen $2S_{1/2}$-$2P_{1/2}$ Lamb shift of about 1058 MHz.

**Vertex correction and $g-2$.** The one-loop vertex gives a finite correction to the magnetic form factor, $F_2(0) = \alpha/2\pi$ (Schwinger, 1948). This is the leading term of the anomalous magnetic moment $a = (g-2)/2$. The Ward-Takahashi identity implies $\delta_1 = \delta_2$, so charge renormalization comes only from $\delta_3$ (vacuum polarization). That is why electrons, muons and protons, despite very different interactions, carry exactly the same renormalized charge.

### Precision status (2026)

| Quantity | Experiment | Theory | Status |
|----------|------------|--------|--------|
| Electron $a_e$ | $g/2 = 1.001\,159\,652\,180\,59(13)$, 0.13 ppt (Northwestern, 2023) | QED through five loops (12,672 five-loop diagrams), plus small hadronic and electroweak terms | Agreement, limited by the input value of $\alpha$. The Cs (2018) and Rb (2020) atom-recoil measurements of $\alpha$ disagree by $5.5\sigma$. |
| Fine-structure constant | $\alpha^{-1} = 137.035\,999\,163(15)$ inferred from $a_e$ | QED assumed correct | Comparable in precision to the Rb value, $137.035\,999\,2052(97)$. The CODATA 2022 value combining all inputs is $137.035\,999\,177(21)$. |
| Muon $a_\mu$ | $116\,592\,071.5(14.5)\times 10^{-11}$, 124 ppb (world average, dominated by Fermilab's 2025 final result) | $116\,592\,033(62)\times 10^{-11}$ (Theory Initiative, 2025) | Difference $38(63)\times 10^{-11}$: no significant tension. |

<figure class="fig fig--wide">
<svg viewBox="0 0 720 220" role="img" aria-label="Muon anomaly: experiment 1071.5 plus or minus 14.5, the 2020 prediction 810 plus or minus 43 from electron-positron data and the 2025 prediction 1033 plus or minus 62 from lattice QCD">
  <path class="grid" d="M250 165L250 30"/>
  <text class="t2" x="250" y="182" text-anchor="middle">700</text>
  <path class="grid" d="M347.8 165L347.8 30"/>
  <text class="t2" x="347.8" y="182" text-anchor="middle">800</text>
  <path class="grid" d="M445.7 165L445.7 30"/>
  <text class="t2" x="445.7" y="182" text-anchor="middle">900</text>
  <path class="grid" d="M543.5 165L543.5 30"/>
  <text class="t2" x="543.5" y="182" text-anchor="middle">1000</text>
  <path class="grid" d="M641.3 165L641.3 30"/>
  <text class="t2" x="641.3" y="182" text-anchor="middle">1100</text>
  <path class="axis" d="M250 30L250 165L700 165"/>
  <rect class="w1" stroke-opacity="0" x="599.2" y="30" width="28.4" height="135"/>
  <path class="s1" d="M599.2 55L627.6 55"/>
  <path class="s1" d="M599.2 50L599.2 60"/>
  <path class="s1" d="M627.6 50L627.6 60"/>
  <circle class="f1" cx="613.4" cy="55" r="5"/>
  <text class="th" x="14" y="54">Experiment, 2025</text>
  <text class="t2" x="14" y="70">world average, 124 ppb</text>
  <path class="s2" d="M315.5 98L399.7 98"/>
  <path class="s2" d="M315.5 93L315.5 103"/>
  <path class="s2" d="M399.7 93L399.7 103"/>
  <circle class="f2" cx="357.6" cy="98" r="5"/>
  <text class="th" x="14" y="97">Prediction, 2020</text>
  <text class="t2" x="14" y="113">hadronic part from e⁺e⁻ data</text>
  <path class="s3" d="M515.1 141L636.4 141"/>
  <path class="s3" d="M515.1 136L515.1 146"/>
  <path class="s3" d="M636.4 136L636.4 146"/>
  <circle class="f3" cx="575.8" cy="141" r="5"/>
  <text class="th" x="14" y="140">Prediction, 2025</text>
  <text class="t2" x="14" y="156">hadronic part from lattice QCD</text>
  <text class="t2" x="475" y="206" text-anchor="middle">a<tspan dy="4" font-size="12">μ</tspan><tspan dy="-4"> × 10¹¹ −</tspan> 116 591 000   (bars: one standard deviation)</text>
</svg>
<figcaption>The muon anomaly with the first digits removed. The experimental value barely moved between 2021 and 2025. What moved was the prediction, when its hadronic input changed from the pre-2020 $e^+e^-$ data to lattice QCD. The 2025 prediction is four times less precise than the measurement, so the test is now limited by theory. Values from the 2026 PDG review and the Theory Initiative.</figcaption>
</figure>

The muon result is a consistency check with an unresolved question inside it. The leading hadronic vacuum polarization can be taken from lattice QCD or from measured $e^+e^-\to$ hadrons cross-sections. The electron-positron data sets disagree with one another: the CMD-3 measurement (2023) lies well above the earlier BaBar and KLOE results, and close to the lattice. The Theory Initiative therefore used only the lattice for this term. As the [2026 PDG review](https://pdg.lbl.gov/2026/reviews/rpp2026-rev-g-2-muon-anom-mag-moment.pdf) states it, the data-driven evaluation is inconclusive until the origin of the discrepancy is understood. New analyses from BaBar, KLOE, Belle II, BESIII and SND are expected, and the prediction must improve about fourfold to match the experiment.

## The Renormalization Group Equation

Because bare quantities do not know about $\mu$, renormalized Green's functions must change with $\mu$ in a compensating way. For $G^{(n)} = \langle\phi\cdots\phi\rangle$ with $n$ renormalized fields, this is expressed by the **renormalization group equation** (the Callan-Symanzik equation in its modern, mass-independent form):

$$\left[\mu\frac{\partial}{\partial\mu} + \beta(g)\frac{\partial}{\partial g} + \gamma_m\,m\frac{\partial}{\partial m} + n\,\gamma_\phi\right]G^{(n)}(x_i;\,g, m, \mu) = 0,$$

with

$$\beta(g) = \mu\frac{dg}{d\mu}, \qquad \gamma_m = \frac{\mu}{m}\frac{dm}{d\mu}, \qquad \gamma_\phi = \frac{1}{2}\,\mu\frac{d\ln Z_\phi}{d\mu},$$

where all derivatives are taken at fixed bare parameters. The **beta function** gives the running of the coupling. The **anomalous dimension** $\gamma_\phi$ shifts the scaling dimension of the field away from its classical value, so that at a fixed point $\langle\phi(x)\phi(0)\rangle \propto 1/\lvert x\rvert^{2(\Delta_0 + \gamma_\phi)}$. (Sign conventions for $\gamma_\phi$ and $\gamma_m$ differ between textbooks.)

Solving the equation replaces $g$ by the **running coupling** $\bar g(\mu)$, defined by $d\bar g/d\ln\mu = \beta(\bar g)$. In practice this means choosing $\mu$ close to the physical scale $Q$ of the process, which prevents large logarithms $\ln(Q/\mu_0)$ from spoiling perturbation theory. For a gauge coupling at one loop, $\mu\,d\alpha/d\mu = -\frac{b_0}{2\pi}\alpha^2$, and the solution resums all leading logarithms:

$$\alpha(\mu) = \frac{\alpha(\mu_0)}{1 + \dfrac{b_0}{2\pi}\,\alpha(\mu_0)\ln\dfrac{\mu}{\mu_0}}, \qquad b_0 = \frac{11}{3}C_A - \frac{4}{3}\sum_{\text{Dirac}}T_F - \frac{1}{3}\sum_{\text{complex scalars}}T_S.$$

Here $C_A$ is the adjoint Casimir ($N$ for $SU(N)$, 0 for $U(1)$) and $T$ is the index of each matter representation ($\tfrac{1}{2}$ for the fundamental of $SU(N)$, $Q^2$ for a $U(1)$ charge $Q$). The $\tfrac{11}{3}C_A$ term comes from gauge-boson self-interactions and is anti-screening. Matter fields screen.

### One-loop beta functions

| Theory | $\beta$ at one loop | Sign | Consequence |
|--------|---------------------|------|-------------|
| $\phi^4$ in $d = 4$ | $\dfrac{3\lambda^2}{16\pi^2}$ | $+$ | Landau pole; "trivial" as a continuum theory |
| QED (one Dirac fermion) | $\beta(e) = \dfrac{e^3}{12\pi^2}$, i.e. $b_0 = -\tfrac{4}{3}$ | $+$ | screening; Landau pole near $10^{277}$ GeV |
| $SU(N)$ Yang-Mills with $n_f$ fundamental Dirac fermions | $b_0 = \tfrac{11}{3}N - \tfrac{2}{3}n_f$ | $-$ for $n_f < \tfrac{11}{2}N$ | asymptotic freedom |
| QCD ($N = 3$) | $b_0 = 11 - \tfrac{2}{3}n_f$ | $-$ for $n_f \le 16$ | asymptotic freedom, confinement in the IR |
| $\mathcal{N} = 4$ super-Yang-Mills | $\beta = 0$ to all orders | none | exactly conformal |

### Fixed points and flows

Zeros of the beta function, $\beta(g_\ast) = 0$, are **fixed points**, where the theory is scale invariant (and in practice conformally invariant). The sign of $\beta$ nearby determines the direction of the flow:

- **Asymptotic freedom.** $g_\ast = 0$ is approached in the UV ($\beta < 0$ near zero). This is the behaviour of QCD and of non-abelian theories with few enough fermions.
- **IR freedom, or triviality.** $\beta > 0$ near zero. The coupling vanishes in the IR and grows in the UV toward a Landau pole. This is the behaviour of QED and $\phi^4$ in four dimensions.
- **Interacting fixed points.** $g_\ast \ne 0$. In the IR, these are the critical points of statistical mechanics, such as the Wilson-Fisher point below, and the conformal window of gauge theories with many flavours (Banks-Zaks). In the UV, a non-trivial fixed point gives **asymptotic safety**, proposed as a UV completion of [gravity](qft-frontiers.html#candidate-completions-and-constraints).

## Running Couplings in Practice

### QED

From $1/\alpha(Q) = 1/\alpha(\mu) - \frac{2}{3\pi}\sum_f Q_f^2 N_c^f\ln(Q/\mu)$, including every charged fermion lighter than $Q$, the fine-structure constant rises from $\alpha(0) \approx 1/137.036$ to $\alpha(M_Z) \approx 1/128$. The increase has been observed in $e^+e^-$ scattering, at LEP among other places. The hadronic part of the running cannot be computed perturbatively. It is taken from $e^+e^- \to$ hadrons data, the same input that enters the muon $g-2$. For a single electron the one-loop Landau pole lies at $m_e\,e^{3\pi/2\alpha} \sim 10^{277}$ GeV. That is far beyond the Planck scale, so in practice QED is part of the electroweak theory long before the pole matters.

### QCD

<figure class="fig fig--wide">
<svg viewBox="0 0 720 340" role="img" aria-label="The strong coupling falling from about 0.4 at 1.4 GeV to 0.09 at 1 TeV, with the uncertainty band widening at low energy">
  <path class="grid" d="M56 249.2L700 249.2"/>
  <text class="t2" x="49" y="253.2" text-anchor="end">0.1</text>
  <path class="grid" d="M56 187.8L700 187.8"/>
  <text class="t2" x="49" y="191.8" text-anchor="end">0.2</text>
  <path class="grid" d="M56 126.2L700 126.2"/>
  <text class="t2" x="49" y="130.2" text-anchor="end">0.3</text>
  <path class="grid" d="M56 64.8L700 64.8"/>
  <text class="t2" x="49" y="68.8" text-anchor="end">0.4</text>
  <path class="grid" d="M98 280L98 34"/>
  <text class="t2" x="98" y="297" text-anchor="middle">2</text>
  <path class="grid" d="M173.5 280L173.5 34"/>
  <text class="t2" x="173.5" y="297" text-anchor="middle">5</text>
  <path class="grid" d="M230.5 280L230.5 34"/>
  <text class="t2" x="230.5" y="297" text-anchor="middle">10</text>
  <path class="grid" d="M420 280L420 34"/>
  <text class="t2" x="420" y="297" text-anchor="middle">100</text>
  <path class="grid" d="M609.6 280L609.6 34"/>
  <text class="t2" x="609.6" y="297" text-anchor="middle">1000</text>
  <path class="axis" d="M56 34L56 280L700 280"/>
  <path class="w1" stroke-opacity="0" d="M65.7 75.4L72.8 87.7L79.9 98.5L87.1 108.3L94.2 117.2L101.3 125.1L108.5 132.5L115.6 139.2L122.7 145.4L129.8 151.1L137 156.4L144.1 161.3L151.2 165.9L158.3 170.3L165.5 173.9L172.6 177.4L179.7 180.6L186.9 183.7L194 186.7L201.1 189.5L208.2 192.2L215.4 194.8L222.5 197.2L229.6 199.5L236.7 201.8L243.9 203.9L251 206L258.1 208L265.3 209.9L272.4 211.7L279.5 213.5L286.6 215.2L293.8 216.9L300.9 218.4L308 220L315.1 221.5L322.3 222.9L329.4 224.3L336.5 225.6L343.6 226.9L350.8 228.2L357.9 229.4L365 230.6L372.2 231.7L379.3 232.8L386.4 233.9L393.5 235L400.7 236L407.8 237L414.9 238L422 238.9L429.2 239.8L436.3 240.7L443.4 241.6L450.6 242.4L457.7 243.3L464.8 244L471.9 244.7L479.1 245.4L486.2 246.1L493.3 246.8L500.4 247.4L507.6 248.1L514.7 248.7L521.8 249.3L529 249.9L536.1 250.5L543.2 251.1L550.3 251.7L557.5 252.2L564.6 252.8L571.7 253.3L578.8 253.8L586 254.4L593.1 254.9L600.2 255.4L607.3 255.8L614.5 256.3L621.6 256.8L628.7 257.3L635.9 257.7L643 258.2L650.1 258.6L657.2 259L664.4 259.5L671.5 259.9L678.6 260.3L685.7 260.7L692.9 261.1L700 261.5L700 262L692.9 261.6L685.7 261.2L678.6 260.8L671.5 260.4L664.4 260L657.2 259.6L650.1 259.2L643 258.7L635.9 258.3L628.7 257.9L621.6 257.4L614.5 256.9L607.3 256.5L600.2 256L593.1 255.5L586 255L578.8 254.5L571.7 254L564.6 253.5L557.5 252.9L550.3 252.4L543.2 251.8L536.1 251.3L529 250.7L521.8 250.1L514.7 249.5L507.6 248.9L500.4 248.3L493.3 247.6L486.2 247L479.1 246.3L471.9 245.6L464.8 244.9L457.7 244.2L450.6 243.4L443.4 242.6L436.3 241.7L429.2 240.9L422 240L414.9 239.1L407.8 238.1L400.7 237.2L393.5 236.2L386.4 235.1L379.3 234.1L372.2 233L365 231.9L357.9 230.8L350.8 229.6L343.6 228.4L336.5 227.1L329.4 225.8L322.3 224.5L315.1 223.1L308 221.7L300.9 220.2L293.8 218.7L286.6 217.1L279.5 215.5L272.4 213.8L265.3 212L258.1 210.2L251 208.3L243.9 206.3L236.7 204.3L229.6 202.2L222.5 199.9L215.4 197.6L208.2 195.2L201.1 192.6L194 190L186.9 187.2L179.7 184.2L172.6 181.2L165.5 177.9L158.3 174.5L151.2 170.4L144.1 166.1L137 161.5L129.8 156.6L122.7 151.3L115.6 145.6L108.5 139.5L101.3 132.8L94.2 125.5L87.1 117.5L79.9 108.7L72.8 99L65.7 88.2Z"/>
  <path class="s1" d="M65.7 82L72.8 93.5L79.9 103.7L87.1 113L94.2 121.4L101.3 129L108.5 136L115.6 142.5L122.7 148.4L129.8 153.9L137 159L144.1 163.8L151.2 168.2L158.3 172.4L165.5 175.9L172.6 179.3L179.7 182.5L186.9 185.5L194 188.3L201.1 191.1L208.2 193.7L215.4 196.2L222.5 198.6L229.6 200.9L236.7 203L243.9 205.1L251 207.2L258.1 209.1L265.3 211L272.4 212.8L279.5 214.5L286.6 216.2L293.8 217.8L300.9 219.3L308 220.8L315.1 222.3L322.3 223.7L329.4 225L336.5 226.4L343.6 227.6L350.8 228.9L357.9 230.1L365 231.2L372.2 232.4L379.3 233.5L386.4 234.5L393.5 235.6L400.7 236.6L407.8 237.6L414.9 238.5L422 239.4L429.2 240.3L436.3 241.2L443.4 242.1L450.6 242.9L457.7 243.7L464.8 244.5L471.9 245.2L479.1 245.9L486.2 246.5L493.3 247.2L500.4 247.9L507.6 248.5L514.7 249.1L521.8 249.7L529 250.3L536.1 250.9L543.2 251.5L550.3 252L557.5 252.6L564.6 253.1L571.7 253.6L578.8 254.2L586 254.7L593.1 255.2L600.2 255.7L607.3 256.2L614.5 256.6L621.6 257.1L628.7 257.6L635.9 258L643 258.5L650.1 258.9L657.2 259.3L664.4 259.7L671.5 260.2L678.6 260.6L685.7 261L692.9 261.4L700 261.7"/>
  <circle class="fa" cx="88.3" cy="114.5" r="4.5"/>
  <text x="96.3" y="105.5">τ mass: 0.319</text>
  <circle class="fa" cx="158.8" cy="172.7" r="4.5"/>
  <text x="166.8" y="163.7">b mass: 0.225</text>
  <circle class="fa" cx="412.5" cy="238.2" r="4.5"/>
  <text x="420.5" y="229.2">Z mass: 0.118</text>
  <circle class="fa" cx="609.6" cy="256.3" r="4.5"/>
  <text x="609.6" y="244.3" text-anchor="middle">1 TeV: 0.089</text>
  <text class="t2" x="378" y="322" text-anchor="middle">energy scale Q (GeV)</text>
  <text x="12" y="22">α<tspan dy="4" font-size="12">s</tspan><tspan dy="-4">(Q)</tspan></text>
  <text class="t2" x="620" y="107.8" text-anchor="middle">asymptotic freedom →</text>
  <text class="t2" x="620" y="124.8" text-anchor="middle">quarks and gluons nearly free</text>
</svg>
<figcaption>The strong coupling computed from the world average $\alpha_s(M_Z) = 0.1180\pm0.0009$ with the four-loop beta function, changing $n_f$ at each quark mass. The thin band is the propagated uncertainty, which grows from 0.8% at the $Z$ to 2.3% at the $\tau$. Below about 1 GeV the coupling is too large for perturbation theory to be trusted.</figcaption>
</figure>

$$\alpha_s(Q^2) = \frac{\alpha_s(\mu^2)}{1 + \dfrac{b_0}{4\pi}\,\alpha_s(\mu^2)\ln\dfrac{Q^2}{\mu^2}} = \frac{4\pi}{b_0\ln\left(Q^2/\Lambda_{\text{QCD}}^2\right)}, \qquad b_0 = 11 - \frac{2}{3}n_f.$$

The second form shows **dimensional transmutation**. Classical massless QCD has no scale, but the quantum theory generates one, $\Lambda_{\text{QCD}}$, which is a few hundred MeV (about 0.2 GeV for five flavours in $\overline{\text{MS}}$). Almost all of the mass of ordinary matter (proton and neutron masses) comes from this scale and not from the Higgs mechanism. At short distances $\alpha_s \to 0$. This **asymptotic freedom** (Gross, Wilczek and Politzer, 1973; Nobel Prize 2004) explains the nearly free quarks seen in deep inelastic scattering. At long distances the coupling becomes strong and quarks are confined. Confinement shows up as a linear potential $V(r) \approx \sigma r$, with string tension $\sigma \approx (0.44\ \text{GeV})^2$ from lattice QCD. It has not been derived analytically; proving a mass gap in Yang-Mills theory is one of the Clay Millennium Prize problems.

The QCD beta function is known to five loops (2016-2017). The world average in the 2026 PDG review is $\alpha_s(M_Z) = 0.1180 \pm 0.0009$, with lattice QCD the most precise input. (In the figure, the value at the $\tau$ mass is for four active flavours; quoted $\tau$-decay values use three and are slightly lower.)

### Coupling unification

The [lab at the top of the page](#lab-running-couplings) uses the one-loop solution with

$$\frac{1}{\alpha_i(\mu)} = \frac{1}{\alpha_i(M_Z)} - \frac{b_i}{2\pi}\ln\frac{\mu}{M_Z}, \qquad b^{\text{SM}} = \left(\tfrac{41}{10},\,-\tfrac{19}{6},\,-7\right), \qquad b^{\text{MSSM}} = \left(\tfrac{33}{5},\,1,\,-3\right),$$

for $U(1)_Y$ (in the normalization $\alpha_1 = \tfrac53\alpha_Y$ that a unified group requires), $SU(2)_L$ and $SU(3)_C$. Here a positive $b_i$ means a growing coupling, the opposite sign from $b_0$ above. The inputs at $M_Z$ are $1/\alpha_i = (59.0,\ 29.6,\ 8.5)$.

**Worked example.** In the Standard Model, $\alpha_1 = \alpha_2$ when $\ln(\mu/M_Z) = 2\pi(59.0 - 29.6)/(\tfrac{41}{10} + \tfrac{19}{6}) = 25.4$, which is $\mu \approx 10^{13}$ GeV, where both inverse couplings are 42.4. The strong coupling there has $1/\alpha_3 = 36.8$. The three do not meet, and no measurement error is large enough to close the gap: unification would need $\alpha_s(M_Z) = 0.071$.

In the minimal supersymmetric model with superpartners near the TeV scale, the lines come close to a common point near $10^{16}$ GeV, and at two loops with threshold corrections they can be made to meet there. This is a hint, not evidence. As the lab shows, three lines can be made to cross by adjusting one or two unknown contributions. The LHC has not found superpartners, and Super-Kamiokande's limit on $p\to e^+\pi^0$, a partial lifetime above $2.4\times 10^{34}$ years, excludes the simplest unified models.

## The Wilsonian Renormalization Group

Wilson (Nobel Prize 1982) gave renormalization a physical interpretation that does not rely on infinities. Suppose the theory is defined with a cutoff $\Lambda$. To describe physics at lower energies:

1. **Coarse-grain.** Split the field into slow and fast modes, $\phi = \phi_< + \phi_>$, where $\phi_>$ contains the momenta $\Lambda/b < \lvert k\rvert < \Lambda$. Integrate out $\phi_>$ in the path integral. The result is a new action for $\phi_<$ that contains every interaction allowed by symmetry.
2. **Rescale.** Rescale momenta by $k \to bk$ and the fields to restore the original cutoff and kinetic term.
3. **Repeat.** Each step maps the couplings to new values, $\{g_i\} \to \{g_i'\}$. Repeating the step generates a flow in the space of all possible theories.

Near a fixed point, an operator with scaling dimension $\Delta_i$ has a coupling that scales as $g_i \to b^{\,d - \Delta_i}\,g_i$. **Relevant** operators ($\Delta_i < d$) grow under the flow, and a finite number of them must be tuned to reach the critical point. **Irrelevant** operators ($\Delta_i > d$) shrink and are forgotten. Many different microscopic theories therefore flow to the same long-distance theory. This is **universality**: a fluid at its liquid-gas critical point and a uniaxial magnet have the same critical exponents because they flow to the same fixed point.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 400" role="img" aria-label="Renormalization group flow in the plane of mass parameter and coupling. Trajectories leave the Gaussian point, are drawn toward the Wilson-Fisher point along the critical line, then turn away toward large positive or negative mass parameter">
  <path class="grid" d="M56 316.9L700 316.9"/>
  <text class="t2" x="49" y="320.9" text-anchor="end">0</text>
  <path class="grid" d="M56 254.6L700 254.6"/>
  <text class="t2" x="49" y="258.6" text-anchor="end">0.2</text>
  <path class="grid" d="M56 192.2L700 192.2"/>
  <text class="t2" x="49" y="196.2" text-anchor="end">0.4</text>
  <path class="grid" d="M56 129.8L700 129.8"/>
  <text class="t2" x="49" y="133.8" text-anchor="end">0.6</text>
  <path class="grid" d="M56 67.4L700 67.4"/>
  <text class="t2" x="49" y="71.4" text-anchor="end">0.8</text>
  <path class="grid" d="M56 345L56 30"/>
  <text class="t2" x="56" y="362" text-anchor="middle">−0.6</text>
  <path class="grid" d="M163.3 345L163.3 30"/>
  <text class="t2" x="163.3" y="362" text-anchor="middle">−0.4</text>
  <path class="grid" d="M270.7 345L270.7 30"/>
  <text class="t2" x="270.7" y="362" text-anchor="middle">−0.2</text>
  <path class="grid" d="M378 345L378 30"/>
  <text class="t2" x="378" y="362" text-anchor="middle">0</text>
  <path class="grid" d="M485.3 345L485.3 30"/>
  <text class="t2" x="485.3" y="362" text-anchor="middle">0.2</text>
  <path class="grid" d="M592.7 345L592.7 30"/>
  <text class="t2" x="592.7" y="362" text-anchor="middle">0.4</text>
  <path class="grid" d="M700 345L700 30"/>
  <text class="t2" x="700" y="362" text-anchor="middle">0.6</text>
  <path class="axis" d="M56 30L56 345L700 345"/>
  <path class="s1" d="M375.1 310.7L375.9 306.7L378.3 303.4L381.4 300.8L384.9 298.6L388.6 296.7L392.4 294.9L396.6 293.3L400.9 291.8L405.1 290.4L409.2 289.2L413.6 288L417.6 286.9L421.9 285.9L426.6 284.8L431.7 283.6L435.9 282.8L440.3 281.9L444.9 280.9L449.9 280L455.3 279L460.9 278L464.9 277.4L469.1 276.7L473.4 276L477.9 275.3L482.6 274.6L487.5 273.8L492.6 273.1L497.9 272.3L503.4 271.6L509.2 270.8L515.2 270L521.5 269.2L528 268.3L534.8 267.5L541.8 266.6L549.2 265.8L556.9 264.9L564.9 264L569 263.5L573.2 263.1L577.5 262.6L581.8 262.1L586.3 261.7L590.9 261.2L595.5 260.7L600.2 260.2L605.1 259.7L610 259.2L615.1 258.7L620.2 258.2L625.4 257.7L630.8 257.2L636.3 256.7L641.8 256.1L647.5 255.6L653.3 255.1L659.2 254.5L665.3 254L671.4 253.4L677.7 252.9L684.1 252.3L690.7 251.7L697.3 251.2"/>
  <path class="f1" d="M489.5 273.5L477.7 279.5L476.4 271.2Z"/>
  <path class="f1" d="M643.2 256L631.1 261.3L630.3 253Z"/>
  <path class="s1" d="M370.8 310.7L367.3 308.5L363.7 306.6L360 304.8L356 303.1L352.2 301.6L348.1 300.1L344.3 298.8L339.9 297.5L335.6 296.3L331.5 295.1L326.9 294L322.7 293L318.1 291.9L314.2 291.1L309.9 290.2L305.4 289.3L300.5 288.4L295.3 287.4L291.1 286.7L286.7 286L282.1 285.3L277.2 284.5L272 283.8L266.6 283L260.8 282.3L256.8 281.8L252.7 281.3L248.4 280.7L244 280.2L239.4 279.7L234.6 279.2L229.7 278.7L224.6 278.2L219.3 277.8L213.8 277.3L208.1 276.8L202.2 276.3L196.1 275.9L189.8 275.4L183.3 275L176.5 274.6L169.5 274.2L162.2 273.8L154.7 273.5L146.9 273.2L138.8 272.9L134.7 272.7L130.5 272.6L126.2 272.5L121.9 272.4L117.4 272.3L112.9 272.2L108.4 272.2L103.7 272.1L99 272.1L94.1 272L89.2 272L84.3 272.1L79.2 272.1L74.1 272.1L68.8 272.2L63.5 272.3L58.1 272.4"/>
  <path class="f1" d="M255.8 281.6L268.9 279.1L267.8 287.4Z"/>
  <path class="f1" d="M110.4 272.2L123.1 268.2L123 276.6Z"/>
  <path class="s1" d="M389.1 310.7L393.2 309.9L397.2 309.1L401.7 308.4L405.8 307.8L409.8 307.3L414.4 306.7L418.6 306.2L423.4 305.7L427.5 305.3L432.1 304.8L437 304.3L442.3 303.9L446.6 303.5L451.1 303.1L456 302.7L461.1 302.3L466.6 301.9L472.4 301.4L476.5 301.1L480.8 300.8L485.2 300.5L489.8 300.2L494.6 299.9L499.6 299.6L504.9 299.2L510.3 298.9L515.9 298.6L521.8 298.2L528 297.8L534.3 297.5L541 297.1L547.9 296.7L555.1 296.4L562.6 296L570.4 295.6L574.4 295.4L578.5 295.2L582.7 294.9L587 294.7L591.4 294.5L595.8 294.3L600.4 294.1L605 293.9L609.7 293.7L614.5 293.4L619.5 293.2L624.5 293L629.6 292.8L634.8 292.5L640.2 292.3L645.6 292.1L651.1 291.8L656.8 291.6L662.6 291.4L668.5 291.1L674.5 290.9L680.6 290.6L686.9 290.4L693.3 290.1L699.8 289.9"/>
  <path class="f1" d="M506.6 299.1L494.3 304.1L493.8 295.7Z"/>
  <path class="f1" d="M647.1 292L634.7 296.7L634.4 288.4Z"/>
  <path class="s1" d="M356.9 310.7L352.8 310.1L348.5 309.4L344 308.8L339.5 308.3L335.1 307.8L331.1 307.3L326.6 306.9L321.7 306.4L317.5 306L312.9 305.6L308 305.1L302.6 304.7L298.3 304.4L293.8 304L289 303.6L284 303.3L278.6 302.9L272.9 302.5L266.9 302.1L262.7 301.9L258.3 301.6L253.8 301.3L249.1 301.1L244.2 300.8L239.1 300.5L233.9 300.2L228.4 299.9L222.7 299.6L216.8 299.4L210.7 299.1L204.3 298.8L197.7 298.5L190.8 298.2L183.7 297.9L176.3 297.6L168.6 297.3L160.7 297L156.6 296.9L152.4 296.7L148.1 296.6L143.8 296.4L139.4 296.3L134.9 296.2L130.3 296L125.7 295.9L120.9 295.7L116.1 295.6L111.1 295.5L106.1 295.4L101 295.2L95.8 295.1L90.5 295L85.1 294.9L79.7 294.8L74.1 294.7L68.4 294.6L62.6 294.5L56.7 294.4"/>
  <path class="f1" d="M244.5 300.8L257.3 297.3L256.8 305.7Z"/>
  <path class="f1" d="M109.1 295.4L121.8 291.6L121.6 299.9Z"/>
  <path class="s1" d="M275.3 36.2L277.1 42L278.8 47.3L280.5 52.3L282.2 56.9L283.8 61.1L285.3 65.2L286.8 68.9L289 74.1L291.2 78.8L293.3 83.1L295.4 87L297.4 90.6L300.1 95L302.8 98.8L305.5 102.3L308.3 105.4L311.8 108.8L315.5 111.7L319.3 114.2L323.4 116.3L327.6 118.1L332.2 119.6L337.1 120.8L341.2 121.5L345.6 122.1L350.3 122.5L355.3 122.7L360.6 122.8L364.9 122.7L369.4 122.6L374.1 122.3L379 122L384.2 121.5L389.7 121L395.5 120.4L399.6 119.9L403.8 119.4L408.1 118.9L412.7 118.3L417.3 117.6L422.2 116.9L427.2 116.2L432.5 115.4L437.9 114.6L443.5 113.7L449.4 112.7L455.4 111.8L461.7 110.7L468.3 109.6L475.1 108.5L482.1 107.3L489.4 106L497 104.7L504.9 103.3L509 102.6L513.1 101.9L517.4 101.2L521.7 100.4L526.1 99.6L530.5 98.9L535.1 98.1L539.7 97.2L544.5 96.4L549.3 95.6L554.2 94.7L559.2 93.8L564.3 92.9L569.5 92L574.8 91L580.2 90.1L585.7 89.1L591.4 88.1L597.1 87.1L602.9 86.1L608.9 85.1L615 84L621.2 82.9L627.5 81.8L633.9 80.7L640.4 79.5L647.1 78.4L653.9 77.2L660.9 76L668 74.8L675.2 73.5L682.6 72.3L690.1 71L697.7 69.7"/>
  <path class="f1" d="M400.5 119.8L388.5 125.4L387.5 117.1Z"/>
  <path class="f1" d="M615.8 83.8L604.1 90.1L602.6 81.9Z"/>
  <path class="s1" d="M253.8 36.2L255 43.2L256.2 49.6L257.2 55.5L258.1 61L259 66.2L259.7 71L260.3 75.5L260.9 79.7L261.4 83.7L262 89.3L262.5 94.4L262.8 99.1L263 103.5L263 107.6L262.9 112.7L262.5 117.3L261.9 121.6L261.1 125.6L259.8 130.2L258.1 134.5L256 138.6L253.5 142.4L250.6 146L247.3 149.4L244.3 152.1L241 154.8L237.4 157.4L233.4 160L229 162.6L225.5 164.6L221.7 166.5L217.7 168.5L213.4 170.6L208.8 172.6L204 174.7L198.8 176.9L193.3 179.1L189.4 180.6L185.4 182.1L181.3 183.7L176.9 185.3L172.4 187L167.7 188.7L162.9 190.4L157.8 192.2L152.5 194L147.1 195.9L141.4 197.9L135.5 199.9L129.3 201.9L122.9 204.1L116.3 206.3L109.4 208.6L102.3 211L94.9 213.5L91 214.8L87.2 216.1L83.2 217.5L79.2 218.8L75.1 220.2L70.9 221.6L66.6 223.1L62.3 224.6L57.8 226.1"/>
  <path class="f1" d="M245.9 151.1L251.3 139L257.5 144.7Z"/>
  <path class="f1" d="M109.7 208.6L120.3 200.6L123 208.5Z"/>
  <path class="s1" d="M328.9 36.2L332.3 39.7L335.7 42.8L339.1 45.7L342.7 48.4L346.2 50.9L349.8 53.2L353.5 55.3L357.3 57.2L361.2 58.9L365.1 60.5L369.2 61.9L373.4 63.2L377.6 64.4L382 65.4L386.6 66.3L391.2 67.1L396 67.8L401 68.3L406.1 68.8L411.3 69.1L416.8 69.3L422.4 69.4L428.2 69.5L434.2 69.4L440.4 69.2L446.8 69L453.4 68.6L460.3 68.2L467.5 67.6L474.8 67L482.5 66.2L490.4 65.4L494.5 65L498.7 64.5L502.9 64L507.2 63.5L511.6 62.9L516 62.4L520.6 61.8L525.2 61.2L529.9 60.6L534.7 59.9L539.6 59.2L544.6 58.5L549.7 57.8L554.8 57L560.1 56.3L565.5 55.5L570.9 54.7L576.5 53.8L582.2 52.9L588 52L593.8 51.1L599.8 50.2L606 49.2L612.2 48.2L618.6 47.2L625 46.2L631.6 45.1L638.3 44L645.2 42.9L652.2 41.8L659.3 40.6L666.6 39.4L673.9 38.2L681.5 36.9L689.2 35.6L697 34.3"/>
  <path class="f1" d="M460.4 68.1L448.1 73.2L447.6 64.8Z"/>
  <path class="f1" d="M631.9 45.1L620.2 51.2L618.8 42.9Z"/>
  <path class="s1" d="M200.1 36.2L200.1 41.8L200.1 47L200 52L199.8 56.8L199.5 61.4L199.2 65.8L198.9 70L198.4 74.1L197.4 81.8L196.2 88.9L194.8 95.5L193.1 101.8L191.3 107.7L189.2 113.2L187 118.5L184.5 123.6L181.9 128.4L179.1 133L176.1 137.5L172.8 141.8L169.4 145.9L165.8 150L161.9 153.9L157.9 157.8L153.6 161.6L149.1 165.3L144.4 169L139.4 172.6L134.2 176.2L128.8 179.8L123.1 183.3L117.2 186.9L111 190.4L104.5 194L97.7 197.6L90.6 201.2L87 203.1L83.3 204.9L79.5 206.8L75.6 208.6L71.7 210.5L67.6 212.4L63.5 214.3L59.3 216.3"/>
  <path class="f1" d="M181.1 129.7L183.6 116.6L190.9 120.7Z"/>
  <path class="f1" d="M94.9 199L104.2 189.5L108 196.9Z"/>
  <path class="s1" d="M425.5 36.2L432 36.9L438.6 37.5L445.4 37.9L452.5 38.2L459.8 38.3L467.4 38.3L475.2 38.1L479.2 38L483.3 37.8L487.5 37.6L491.7 37.4L496 37.2L500.3 36.9L504.8 36.6L509.3 36.2L513.9 35.8L518.6 35.4L523.4 35L528.2 34.5L533.2 34L538.2 33.5L543.4 32.9L548.6 32.4L553.9 31.7L559.3 31.1L564.8 30.4L570.4 29.7L576.2 29L582 28.2L587.9 27.4"/>
  <path class="f1" d="M490.3 37.5L477.9 42.3L477.5 33.9Z"/>
  <path class="f1" d="M566.3 30.2L554.3 36L553.2 27.6Z"/>
  <path class="s1" d="M378.8 316.9L382.9 316.9L386.9 316.9L391 316.9L395.2 316.9L399.4 316.9L403.6 316.9L408 316.9L412.6 316.9L417 316.9L421.1 316.9L425.6 316.9L430.6 316.9L435 316.9L439.7 316.9L444.9 316.9L449 316.9L453.4 316.9L458.1 316.9L463 316.9L468.3 316.9L473.8 316.9L479.8 316.9L483.9 316.9L488.3 316.9L492.8 316.9L497.4 316.9L502.3 316.9L507.4 316.9L512.7 316.9L518.2 316.9L523.9 316.9L529.8 316.9L536 316.9L542.5 316.9L549.2 316.9L556.2 316.9L563.4 316.9L571 316.9L578.9 316.9L582.9 316.9L587.1 316.9L591.3 316.9L595.6 316.9L600 316.9L604.5 316.9L609.1 316.9L613.7 316.9L618.5 316.9L623.4 316.9L628.3 316.9L633.4 316.9L638.5 316.9L643.8 316.9L649.2 316.9L654.6 316.9L660.2 316.9L665.9 316.9L671.7 316.9L677.7 316.9L683.7 316.9L689.9 316.9L696.2 316.9"/>
  <path class="f1" d="M578 316.9L565.4 321.1L565.4 312.7Z"/>
  <path class="s1" d="M377.2 316.9L373.1 316.9L369.1 316.9L365 316.9L360.8 316.9L356.6 316.9L352.4 316.9L348 316.9L343.4 316.9L339 316.9L334.9 316.9L330.4 316.9L325.4 316.9L321 316.9L316.3 316.9L311.1 316.9L307 316.9L302.6 316.9L297.9 316.9L293 316.9L287.7 316.9L282.2 316.9L276.2 316.9L272.1 316.9L267.7 316.9L263.2 316.9L258.6 316.9L253.7 316.9L248.6 316.9L243.3 316.9L237.8 316.9L232.1 316.9L226.2 316.9L220 316.9L213.5 316.9L206.8 316.9L199.8 316.9L192.6 316.9L185 316.9L177.1 316.9L173.1 316.9L168.9 316.9L164.7 316.9L160.4 316.9L156 316.9L151.5 316.9L146.9 316.9L142.3 316.9L137.5 316.9L132.6 316.9L127.7 316.9L122.6 316.9L117.5 316.9L112.2 316.9L106.8 316.9L101.4 316.9L95.8 316.9L90.1 316.9L84.3 316.9L78.3 316.9L72.3 316.9L66.1 316.9L59.8 316.9"/>
  <path class="f1" d="M178 316.9L190.6 312.7L190.6 321.1Z"/>
  <path class="sa" d="M262.9 29.6L264.6 36.4L266.1 42.7L267.5 48.6L268.9 54L270.2 59L271.4 63.7L272.5 68.1L273.6 72.2L275.1 77.9L276.5 83.1L277.8 87.9L279 92.3L280.2 96.3L281.6 101.2L282.8 105.7L284 109.7L285.4 114.3L286.6 118.3L287.9 122.7L289.1 126.5L290.3 130.4L291.5 134.4L292.8 138.5L294.1 142.6L295.4 146.5L296.7 150.4L297.9 154.2L299.2 158L300.5 161.8"/>
  <path class="fa" d="M284.5 111.3L277 100.4L285 98.1Z"/>
  <path class="sa" d="M378 316.9L375.4 313.8L373 310.7L370.6 307.5L368.1 304.1L365.8 300.8L363.5 297.4L361.3 294L359.1 290.6L356.8 287L354.7 283.5L352.5 279.8L350.4 276.1L348.3 272.5L346.2 268.7L344.3 265.1L342.3 261.3L340.2 257.3L338.4 253.7L336.5 250L334.7 246.2L332.9 242.4L331.1 238.5L329.3 234.7L327.5 230.8L325.8 227L324.2 223.2L322.6 219.5L320.9 215.5L319.3 211.7L317.7 207.9L316.2 204L314.6 200L313.1 196.3L311.7 192.5L310.2 188.6L308.7 184.7L307.3 180.8L305.9 177L304.5 173.2L303.2 169.4L301.8 165.6"/>
  <path class="fa" d="M327 229.6L336 239.3L328.4 242.8Z"/>
  <circle class="head" cx="378" cy="316.9" r="6"/>
  <circle class="fa" cx="301.3" cy="164.2" r="7"/>
  <text class="th" x="388" y="334.9">Gaussian</text>
  <text class="th" x="317.3" y="169.2">Wilson-Fisher</text>
  <text class="t2" x="603.4" y="161" text-anchor="middle">disordered phase</text>
  <text class="t2" x="136.5" y="242.1" text-anchor="middle">ordered phase</text>
  <text class="t2" x="262.9" y="22" text-anchor="middle">critical line</text>
  <text class="t2" x="378" y="384" text-anchor="middle">mass parameter r = m²/Λ²</text>
  <text class="t2" x="12" y="18">coupling λ/8π²</text>
</svg>
<figcaption>One-loop momentum-shell flow of $\phi^4$ theory in $d = 4-\epsilon$ at $\epsilon = 1$, with couplings in units of the cutoff and arrows pointing to longer distances. Starting on the critical line, every coupling ends at the Wilson-Fisher point (at $\lambda/8\pi^2 = 0.49$ here; the leading-order formula below gives 0.67). Starting slightly off it, the flow lingers there and then departs in the one relevant direction. That is why a single tuning (the temperature) reaches criticality, and why the behaviour near it is universal.</figcaption>
</figure>

**The Wilson-Fisher fixed point.** Below four dimensions $\lambda$ has positive mass dimension, and the dimensionless coupling obeys $\beta = -\epsilon\lambda + 3\lambda^2/16\pi^2$. The beta function is negative for small $\lambda$ and positive for large $\lambda$, so in the infrared the coupling is driven from both sides to the fixed point $\lambda_\ast = 16\pi^2\epsilon/3$. Expanding around it gives critical exponents as series in $\epsilon$, for example $\nu = \tfrac12 + \tfrac{\epsilon}{12} + O(\epsilon^2)$ for the Ising class. The $\epsilon$-expansion is now known to high order. Setting $\epsilon = 1$ and resumming gives $\nu \approx 0.630$ for the 3D Ising model, which agrees with Monte Carlo and with the numerical conformal bootstrap. The bootstrap gives the most precise values ($\nu = 0.62997$, $\eta = 0.0363$).

**Exact (functional) RG.** Polchinski's equation (1984) and Wetterich's equation (1993) turn Wilson's step into a differential equation for the full effective action. Wetterich's version for the scale-dependent effective action $\Gamma_k$, with infrared regulator $R_k$, is

$$\partial_t\Gamma_k = \frac{1}{2}\,\mathrm{Tr}\left[\left(\Gamma_k^{(2)} + R_k\right)^{-1}\partial_t R_k\right], \qquad t = \ln k.$$

It is exact but has to be truncated in practice. It is the main tool of the asymptotic-safety program and is widely used in condensed matter.

In this language, the continuum limit of a QFT is a flow that starts arbitrarily close to a UV fixed point, and "renormalizable" means the flow is controlled by a fixed point with finitely many relevant directions. The same mathematics governs [phase transitions and critical phenomena](statistical-mechanics/phase-transitions-and-advanced.html) and [condensed-matter systems](condensed-matter/), where Wilson first developed it.

## Effective Field Theory: The Modern Viewpoint

The Wilsonian flow shows that a quantum field theory never has to be valid at arbitrarily high energy. It only has to describe physics below some scale $\Lambda$ where new degrees of freedom appear. Integrating out everything above $\Lambda$ leaves

$$\mathcal{L}_{\text{eff}} = \mathcal{L}_{d \le 4} + \sum_i\frac{c_i}{\Lambda^{d_i - 4}}\,\mathcal{O}_i,$$

an infinite set of operators $\mathcal{O}_i$ of dimension $d_i$ with dimensionless Wilson coefficients $c_i$.

**Why nature looks renormalizable.** At energy $E \ll \Lambda$, an operator of dimension $d_i > 4$ contributes at relative order $(E/\Lambda)^{d_i - 4}$. At low energies only the relevant and marginal interactions are visible, and these are exactly the renormalizable ones. Renormalizability is therefore not a law of nature. It is what any theory looks like when observed far below the scale of its UV completion. The **decoupling theorem** (Appelquist-Carazzone, 1975) makes this precise for heavy particles: their effects are either absorbed into renormalized low-energy couplings or suppressed by powers of $1/M$.

**Non-renormalizable interactions point to new scales.** Fermi's $G_F \approx 1.17\times 10^{-5}\ \text{GeV}^{-2}$ pointed to $m_W$. Newton's $G_N = 1/M_{\text{Pl}}^2$ points to quantum gravity near $10^{19}$ GeV. The Weinberg operator $(LH)(LH)/\Lambda$, the leading dimension-5 correction to the Standard Model, gives neutrino masses $m_\nu \sim v^2/\Lambda$. Observed masses below about 0.1 eV correspond to $\Lambda \sim 10^{14}$-$10^{15}$ GeV, a hint of a seesaw scale. Dimension-6 operators mediate proton decay and are probed in SMEFT fits at the LHC.

**Non-renormalizable theories are predictive at low energy.** General relativity quantized as an EFT gives a calculable, finite one-loop quantum correction to the Newtonian potential. It is a genuine prediction, although far too small to measure. The practical steps (matching, running and power counting), the worked Fermi-theory example, and a catalogue of the effective theories in use are on the [methods page](qft-methods.html#effective-field-theory-in-practice).

## Open Problems

- **Hierarchy problem.** Scalar masses are not protected by any symmetry, so the Higgs mass parameter receives corrections of order the heaviest scale it couples to. With a cutoff, the top-quark loop alone gives $\delta m_H^2 \approx -\frac{3y_t^2}{8\pi^2}\Lambda^2$. If $\Lambda$ is near the Planck or GUT scale, a Higgs at 125 GeV requires tuning to many decimal places. Proposed solutions include supersymmetry, compositeness, extra dimensions, and cosmological relaxation of the Higgs mass. Anthropic selection is also invoked. None has been confirmed, and LHC null results have pushed natural solutions into increasingly tuned corners.
- **Cosmological constant problem.** Vacuum energy is the most relevant operator of all, of dimension 0. Naive estimates of its size exceed the observed dark-energy density by roughly 60 to 120 orders of magnitude, depending on the cutoff assumed.
- **Triviality.** $\phi^4$ theory in four dimensions has no interacting continuum limit. Aizenman and Duminil-Copin proved this rigorously for the Ising-type lattice scalar field in 2021. QED is expected to behave the same way. Both make sense only as effective theories with a finite cutoff. The Higgs sector inherits this, which gives upper bounds on the Higgs mass as a function of the cutoff.
- **Asymptotic safety of gravity.** Functional RG truncations consistently find a non-trivial UV fixed point for gravity, but control of the truncations and unitarity in Lorentzian signature are still open questions.
- **Mathematical foundations.** No interacting QFT in four dimensions has been constructed rigorously. The Yang-Mills existence and mass-gap problem remains open.

## See also

- [Path Integrals & Methods](qft-methods.html): Feynman rules, loop techniques and EFT matching in practice.
- [Gauge Theories & the Standard Model](gauge-and-standard-model.html): the theories whose couplings run, including asymptotic freedom in QCD.
- [QFT: Modern Frontiers](qft-frontiers.html): anomalies, asymptotic safety and gravity as an EFT.
- [Statistical Mechanics: Phase Transitions](statistical-mechanics/phase-transitions-and-advanced.html): critical phenomena and universality, where Wilson's RG began.
