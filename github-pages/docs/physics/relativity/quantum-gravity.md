---
layout: docs
title: "Relativity: Toward Quantum Gravity"
description: "Why general relativity and quantum theory conflict, what each candidate theory proposes instead, and what experiments can say so far."
permalink: /docs/physics/relativity/quantum-gravity.html
---

Try to measure a position ever more precisely. Quantum mechanics says you need a probe of ever higher energy. General relativity says that enough energy in a small enough space makes a black hole, which hides the very thing you wanted to see. The two statements meet at about $10^{-35}$ m, and no theory we have confirmed describes what happens there.

This page explains why the frameworks conflict, what quantum gravity predicts anyway at low energies, why the straightforward theory breaks down at high ones, what the main candidate completions propose, and what holography and experiment have added. It assumes [General Relativity](general-relativity.html) and the basics of [Quantum Field Theory](../quantum-field-theory.html).

<figure class="fig">
<svg viewBox="0 0 720 432" role="img" aria-label="Log-log chart of mass against size. The line where size equals the Schwarzschild radius and the line where size equals the Compton wavelength cross at the Planck scale">
  <path class="grid" d="M139.7 36L139.7 380"/>
  <text class="t2" x="139.7" y="398" text-anchor="middle">10⁻³⁰</text>
  <path class="grid" d="M233.5 36L233.5 380"/>
  <text class="t2" x="233.5" y="398" text-anchor="middle">10⁻²⁰</text>
  <path class="grid" d="M327.4 36L327.4 380"/>
  <text class="t2" x="327.4" y="398" text-anchor="middle">10⁻¹⁰</text>
  <path class="grid" d="M421.2 36L421.2 380"/>
  <text class="t2" x="421.2" y="398" text-anchor="middle">1</text>
  <path class="grid" d="M515.1 36L515.1 380"/>
  <text class="t2" x="515.1" y="398" text-anchor="middle">10¹⁰</text>
  <path class="grid" d="M608.9 36L608.9 380"/>
  <text class="t2" x="608.9" y="398" text-anchor="middle">10²⁰</text>
  <path class="axis" d="M74 380L684 380"/>
  <text class="t2" x="67" y="384" text-anchor="end">10⁻⁴⁰</text>
  <path class="grid" d="M74 345.6L684 345.6"/>
  <text class="t2" x="67" y="349.6" text-anchor="end">10⁻³⁰</text>
  <path class="grid" d="M74 311.2L684 311.2"/>
  <text class="t2" x="67" y="315.2" text-anchor="end">10⁻²⁰</text>
  <path class="grid" d="M74 276.8L684 276.8"/>
  <text class="t2" x="67" y="280.8" text-anchor="end">10⁻¹⁰</text>
  <path class="grid" d="M74 242.4L684 242.4"/>
  <text class="t2" x="67" y="246.4" text-anchor="end">1</text>
  <path class="grid" d="M74 208L684 208"/>
  <text class="t2" x="67" y="212" text-anchor="end">10¹⁰</text>
  <path class="grid" d="M74 173.6L684 173.6"/>
  <text class="t2" x="67" y="177.6" text-anchor="end">10²⁰</text>
  <path class="grid" d="M74 139.2L684 139.2"/>
  <text class="t2" x="67" y="143.2" text-anchor="end">10³⁰</text>
  <path class="grid" d="M74 104.8L684 104.8"/>
  <text class="t2" x="67" y="108.8" text-anchor="end">10⁴⁰</text>
  <path class="grid" d="M74 70.4L684 70.4"/>
  <text class="t2" x="67" y="74.4" text-anchor="end">10⁵⁰</text>
  <path class="w8" d="M74 36H684V53.8L96.1 269.3H74Z"/>
  <path class="w1" d="M74 380V269.3H96.1L398.2 380Z"/>
  <path class="s8" d="M684 53.8L96.1 269.3"/>
  <path class="s1" d="M398.2 380L96.1 269.3"/>
  <circle class="fa" cx="96.1" cy="269.3" r="7"/>
  <text class="th" x="110.1" y="274.3">Planck scale: 10⁻³⁵ m, 10⁻⁸ kg</text>
  <text x="102.2" y="104.8">inside its own horizon</text>
  <text class="t2" x="102.2" y="121.8">(gravity)</text>
  <text x="83.4" y="335.3">smaller than its</text>
  <text x="83.4" y="352.3">quantum wavelength</text>
  <circle class="f2" cx="279.7" cy="334.5" r="4.5"/>
  <text class="t2" x="287.7" y="338.5">proton</text>
  <circle class="f2" cx="304.8" cy="345.7" r="4.5"/>
  <text class="t2" x="314.8" y="349.7">electron</text>
  <circle class="f2" cx="355.5" cy="304.3" r="4.5"/>
  <text class="t2" x="364.5" y="308.3">virus</text>
  <circle class="f2" cx="421.2" cy="236" r="4.5"/>
  <text class="t2" x="430.2" y="240">person</text>
  <circle class="f2" cx="485" cy="157.2" r="4.5"/>
  <text class="t2" x="494" y="161.2">Earth</text>
  <circle class="f2" cx="504.2" cy="138.2" r="4.5"/>
  <text class="t2" x="513.2" y="142.2">Sun</text>
  <circle class="f2" cx="459.5" cy="137.7" r="4.5"/>
  <text class="t2" x="450.5" y="131.7" text-anchor="end">neutron star</text>
  <circle class="f2" cx="516" cy="115.4" r="4.5"/>
  <text class="t2" x="507" y="112.4" text-anchor="end">Sgr A*</text>
  <circle class="f2" cx="671.2" cy="59.5" r="4.5"/>
  <text class="t2" x="661.2" y="53.5" text-anchor="end">observable universe</text>
  <text x="379" y="422" text-anchor="middle">size (m)</text>
  <text class="t2" x="74" y="26">mass (kg)</text>
</svg>
<figcaption>Everything we know lies in the unshaded wedge or on its edges. An object above the red line would be inside its own Schwarzschild radius $2GM/c^2$; one below the blue line is smaller than its Compton wavelength $\hbar/Mc$, so its position is blurred by quantum mechanics. The two lines meet at the Planck scale (to within a factor of $\sqrt2$), where neither theory can be used without the other. The electron and proton are drawn at their Compton wavelengths; both are about 20 decades from the crossing.</figcaption>
</figure>

**Conventions.** Natural units $\hbar = c = 1$ unless constants are shown. The Planck scale is set by Newton's constant:

| Quantity | Definition | Value |
|---|---|---|
| Planck mass / energy | $M_P = \sqrt{\hbar c/G}$ | $1.22 \times 10^{19}$ GeV $\;(2.18 \times 10^{-8}$ kg$)$ |
| Reduced Planck mass | $\bar M_P = M_P/\sqrt{8\pi}$ | $2.44 \times 10^{18}$ GeV |
| Planck length | $\ell_P = \sqrt{\hbar G/c^3}$ | $1.62 \times 10^{-35}$ m |
| Planck time | $t_P = \ell_P / c$ | $5.39 \times 10^{-44}$ s |

These are the scales at which quantum fluctuations of geometry are expected to become order one. For comparison, the LHC collides protons at $1.36 \times 10^{4}$ GeV, about $10^{15}$ times below $M_P$.

## Why General Relativity and Quantum Mechanics Conflict

The conflict is not a single equation that fails; it is a clash between the structural assumptions of the two frameworks.

| | General relativity | Quantum field theory |
|---|---|---|
| Spacetime | Dynamical: the metric $g_{\mu\nu}$ is itself a field | Fixed background (usually Minkowski) on which fields propagate |
| Time | No preferred time; any foliation is allowed | A time parameter generates unitary evolution |
| Causal structure | Determined by the solution | Given in advance; defines microcausality $[\phi(x),\phi(y)]=0$ for spacelike $x-y$ |
| Energy of the field | No local, covariant gravitational energy density | Local stress tensor $T_{\mu\nu}$ |
| Basic object | Geometry (curvature) | Operators on a Hilbert space |

A quantum theory of gravity must allow the geometry itself to be in superposition. But the machinery of QFT (the vacuum state, the particle concept, time-ordering, microcausality) presupposes a definite causal structure. If the metric is a superposition of two geometries, whether two events are spacelike or timelike separated is itself indefinite. Two long-standing expressions of this are the **problem of time** (the Hamiltonian of canonical gravity is a constraint, $\hat H \Psi = 0$, as in the Wheeler–DeWitt equation, so there is no external time to evolve in) and the **problem of background independence**.

### Semiclassical gravity and its limits

The natural first step keeps gravity classical and lets it respond to the expectation value of quantum matter. This is the **semiclassical Einstein equation**:

$$G_{\mu\nu} = 8\pi G\, \langle \hat{T}_{\mu\nu} \rangle$$

It is the framework in which Hawking radiation and the quantum origin of inflationary density perturbations are computed, and it is reliable when fluctuations of $\hat T_{\mu\nu}$ are small compared with its mean. It cannot be fundamental. Put a massive body in a superposition of two locations: the single classical geometry on the left must respond to the averaged source, which sits between the two branches where no mass is. Page and Geilker (1981) tested exactly this with a torsion balance whose source masses were positioned by a quantum random event; the field followed the actual outcome, not the average, ruling out the naive semiclassical picture. Semiclassical gravity is also non-linear in the state, which generically clashes with the Born rule and with no-signalling.

Whether gravity must therefore be *quantized* is now an experimental question. Two routes are active:

- **Gravitationally induced entanglement (GIE).** Bose et al. and Marletto and Vedral (both 2017) showed that if two masses, each in a spatial superposition, become entangled solely through their gravitational interaction, then gravity cannot be a local classical channel (a classical mediator cannot create entanglement under local operations). Aziz and Howl (*Nature*, 2025) argued that classical gravity acting on quantum *fields* could also entangle the masses. Several groups have replied that the effect in that calculation comes from the matter itself or vanishes when redone, and the debate continues; for now the experiment is still widely regarded as a valid test. Required masses are roughly $10^{-14}$ kg held in micrometre-scale superpositions for about a second, well beyond current capability. Laboratory gravity measurements are moving down in mass: the attraction between 90 mg gold spheres was measured in 2021 (Westphal et al.), and in 2024 the gravitational pull on a levitated 0.43 mg superconducting particle was detected (Fuchs et al.).
- **Classical-quantum hybrid models.** Oppenheim's "postquantum" theory of classical gravity (2023) keeps the metric classical but couples it stochastically to quantum matter, consistently. It predicts a trade-off: the less decoherence gravity induces on quantum matter, the more random diffusion the gravitational field must show. Precision torsion-balance and mass-measurement data already bound the parameter space from both sides.

### Where the regimes overlap

The dimensionless gravitational coupling between two particles of mass $m$ is $Gm^2/\hbar c = (m/M_P)^2$, about $10^{-45}$ for electrons. Quantum gravity is therefore negligible for particle physics and quantum mechanics negligible for planets. The two meet only where curvature radii approach $\ell_P$:

- the **singularities** predicted by classical GR inside black holes and at the Big Bang, where the Penrose–Hawking theorems show classical geodesics end;
- the earliest epoch of the universe, $t \lesssim t_P$;
- the fate of information in **black-hole evaporation** (see [The Information Paradox](black-holes.html#the-information-paradox)), which involves only low curvature at the horizon yet appears to require quantum-gravitational input.

**Worked example: why no collider will do.** The coupling at collision energy $E$ is $(E/M_P)^2$. At the LHC that is $(1.36\times10^4/1.22\times10^{19})^2 \approx 10^{-30}$. Reaching the Planck energy with LHC magnets, whose energy scales with the radius of the ring, would need a circumference of $27\ \text{km}\times 9\times10^{14}$, about 2600 light-years.

## Perturbative Quantum Gravity

### Gravity as an effective field theory

Expand the metric around flat space and treat the fluctuation as a quantum field, the **graviton**:

$$g_{\mu\nu} = \eta_{\mu\nu} + \kappa\, h_{\mu\nu}, \qquad \kappa = \sqrt{32\pi G}$$

Expanding the Einstein–Hilbert action $S = \frac{1}{16\pi G}\int d^4x\,\sqrt{-g}\,R$ in powers of $\kappa h$ gives a massless spin-2 propagator with two helicity states and an infinite series of self-interaction vertices. Weinberg and Deser showed that this structure is essentially forced: any consistent Lorentz-invariant theory of an interacting massless spin-2 particle reproduces general relativity at low energies.

Treated as an **effective field theory** (EFT), with all terms allowed by symmetry included and organized by powers of energy over $M_P$, the theory is predictive at energies well below $M_P$. The standard example is the long-distance correction to the Newtonian potential between two masses (Bjerrum-Bohr, Donoghue and Holstein, 2003):

$$V(r) = -\frac{G m_1 m_2}{r}\left[1 + 3\,\frac{G(m_1+m_2)}{r c^2} + \frac{41}{10\pi}\,\frac{G\hbar}{r^2 c^3} + \cdots \right]$$

The second term is a classical post-Newtonian correction; the third is a genuine, parameter-free quantum-gravity prediction. It arises from non-analytic $\log(-q^2)$ terms in the one-loop amplitude that are independent of the unknown short-distance couplings. At $r = 1$ m it is a relative correction of order $10^{-70}$, so it is unmeasurable, but it shows that quantum gravity can be calculated with at low energy. What is missing is the theory at high energy. The same amplitude-based methods are now used routinely to compute classical post-Minkowskian dynamics of black-hole binaries for gravitational-wave template banks.

### Why the ultraviolet fails

Newton's constant is dimensionful, $[G] = (\text{mass})^{-2}$, so the effective coupling $G E^2 = (E/M_P)^2$ grows without bound. By power counting each extra graviton loop brings another factor of $G$ and two more powers of loop momentum, so divergences require counterterms of ever higher curvature order:

$$\Delta\mathcal{L} = \sqrt{-g}\,\bigl(c_1 R^2 + c_2 R_{\mu\nu}R^{\mu\nu} + c_3 R_{\mu\nu\rho\sigma}R^{\mu\nu\rho\sigma}\bigr) + \mathcal{O}(\partial^6)$$

A renormalizable theory needs finitely many counterterms, fixed by finitely many measurements. Gravity needs infinitely many, each with a free coefficient, so the perturbative theory loses predictive power as $E \to M_P$.

| Result | Content |
|---|---|
| One loop, pure gravity ('t Hooft and Veltman, 1974) | Divergences are proportional to $R^2$ and $R_{\mu\nu}R^{\mu\nu}$, which vanish on-shell ($R_{\mu\nu}=0$), plus the topological Gauss–Bonnet term. Pure gravity is finite on-shell at one loop. |
| One loop, gravity plus matter | Generically divergent on-shell: non-renormalizable. |
| Two loops, pure gravity (Goroff and Sagnotti, 1986; van de Ven, 1992) | A non-vanishing on-shell counterterm cubic in the Riemann tensor (below). Einstein gravity is non-renormalizable. |
| $\mathcal{N}=8$ supergravity | Unexpected cancellations make it finite through at least five loops (Bern et al.); whether it is finite to all orders is open. |

The Goroff–Sagnotti counterterm, in dimensional regularization near $d = 4$ and with the gravitational coupling scaled out, is

$$\Delta\Gamma = \frac{209}{2880\,(4\pi)^4}\,\frac{1}{\varepsilon}\int d^4x\,\sqrt{-g}\; R^{\alpha\beta}{}_{\gamma\delta}\,R^{\gamma\delta}{}_{\rho\sigma}\,R^{\rho\sigma}{}_{\alpha\beta}$$

The conclusion is that Einstein gravity is an effective description valid below $M_P$, like the Fermi theory of weak interactions below the $W$ mass. Something must replace it at the Planck scale, and each program below is a proposal for what. For the general theory of counterterms and running couplings see [Renormalization](../renormalization.html).

## Approaches to Quantum Gravity

No approach is complete or experimentally confirmed. They differ in what established structure they keep and what they give up.

| Approach | Keeps | Changes | Main result | Main open problem |
|---|---|---|---|---|
| String theory | Quantum mechanics, QFT methods, Lorentz invariance | Strings instead of points; extra dimensions; supersymmetry | Graviton is predicted; UV-finite perturbation theory; microstate counting; AdS/CFT | Vacuum selection; non-perturbative definition outside AdS; de Sitter |
| Loop quantum gravity | Background independence; 4D; GR plus matter | Continuum geometry replaced by spin networks | Discrete area and volume spectra; cosmological bounce | Semiclassical limit and dynamics |
| Asymptotic safety | QFT framework; 4D; metric as the field | Requires a non-perturbative UV fixed point | Fixed point in many truncations; Higgs-mass prediction | Truncation control; Lorentzian signature; unitarity |
| Causal sets | Lorentzian causal structure; Lorentz invariance | Continuum replaced by a discrete partial order | Correct order of magnitude for $\Lambda$ | Quantum dynamics; continuum embedding |
| CDT | GR path integral; 4D | Sum over causal triangulations | Emergent de Sitter-like 4D universe | Continuum limit |

### String theory

Point particles are replaced by one-dimensional strings of length scale $\ell_s = \sqrt{\alpha'}$ whose vibrational modes are the particle spectrum. The closed-string spectrum always contains a massless spin-2 state that couples exactly like the graviton, so string theory *predicts* gravity rather than adding it.

- **Ultraviolet behavior.** Interactions are smeared over the string scale rather than occurring at points, and string perturbation theory is ultraviolet-finite order by order. T-duality ($R \leftrightarrow \alpha'/R$ for a compact circle) shows that distances below $\ell_s$ are not physically distinct from distances above it.
- **Critical dimension.** Cancellation of the worldsheet conformal anomaly requires $D = 26$ for the bosonic string and $D = 10$ for superstrings. The extra six dimensions are compactified, often on Calabi–Yau manifolds, and the compact geometry determines low-energy particle content and couplings. The number of consistent vacua (the **landscape**, with estimates such as $10^{500}$) is both a strength and the main obstacle to unique predictions.
- **Unification.** The five ten-dimensional superstring theories and eleven-dimensional supergravity are limits of one framework, **M-theory**, related by T-duality, S-duality (strong $\leftrightarrow$ weak coupling), and gauge/gravity duality.
- **Black-hole microstates.** Strominger and Vafa (1996) counted D-brane microstates of certain extremal black holes and reproduced $S = A/4G\hbar$ exactly, the first statistical derivation of Bekenstein–Hawking entropy.
- **Swampland program.** Since the mid-2000s much effort has gone into identifying which low-energy EFTs *cannot* arise from any consistent quantum gravity theory, for example the **weak gravity conjecture** (some particle must have charge-to-mass ratio exceeding that of an extremal black hole) and the absence of global symmetries. These criteria are conjectural but turn quantum gravity into constraints on low-energy physics, including dark energy model building.

Details are developed in [String Theory](../string-theory/) and [Dualities and Branes](../string-theory/dualities-and-branes.html).

### Loop quantum gravity

Loop quantum gravity (LQG) quantizes general relativity directly in four dimensions, without new fields or supersymmetry, keeping **background independence** as the central principle.

- **Variables.** GR is rewritten in terms of the Ashtekar–Barbero connection $A^i_a$ and a densitized triad $E^a_i$, making it resemble an $SU(2)$ gauge theory. The quantum states are **spin networks**: graphs whose edges carry $SU(2)$ spins $j$ and whose nodes carry intertwiners. A spin network is a quantum state of 3-geometry; its evolution is described by **spin foams** (the EPRL model is the standard covariant formulation).
- **Discrete geometry.** Area and volume operators have discrete spectra. For a surface pierced by spin-network edges with spins $j_i$,

$$A = 8\pi\gamma\,\ell_P^2 \sum_i \sqrt{j_i(j_i+1)}$$

  where $\gamma$ is the Barbero–Immirzi parameter. The smallest non-zero area is one puncture with $j = \tfrac12$: for $\gamma = 0.24$ it is $8\pi \times 0.24 \times 0.866\,\ell_P^2 \approx 5.2\,\ell_P^2$, or $1.4\times10^{-69}\ \text{m}^2$. Counting horizon states reproduces the area law for black-hole entropy when $\gamma$ is fixed to a value near $0.24$ (the exact value depends on the counting scheme).
- **Loop quantum cosmology.** Applied to homogeneous cosmologies, LQG-inspired quantization replaces the Big Bang singularity by a **bounce** at Planckian density.
- **Open problems.** Demonstrating that smooth spacetime and the Einstein equations emerge in a semiclassical continuum limit, controlling the dynamics (the Hamiltonian constraint), and coupling to the full Standard Model.

### Asymptotic safety

Weinberg (1979) proposed that gravity may be renormalizable non-perturbatively: the renormalization-group flow of the dimensionless couplings $\tilde g_i(k) = g_i(k)\,k^{-d_i}$ (with $d_i$ the mass dimension of $g_i$) could approach a **non-Gaussian ultraviolet fixed point** $\tilde g_i^*$ as $k \to \infty$. Only trajectories that reach the fixed point are physical. They form the **UV critical surface**, and if it is finite-dimensional, only finitely many parameters (the relevant directions) must be measured. The theory would then be predictive at all scales even though it is perturbatively non-renormalizable.

- **Evidence.** Functional renormalization group calculations based on the Wetterich equation, in increasingly large truncations of the effective action (Einstein–Hilbert, $f(R)$ up to high powers, Weyl-squared terms, matter couplings), repeatedly find such a fixed point with about three relevant directions.
- **Predictions.** Assuming the fixed point persists when Standard Model fields are included, Shaposhnikov and Wetterich (2009) predicted a Higgs mass near 126 GeV before the 2012 discovery at 125 GeV. At the fixed point the effective spectral dimension of spacetime drops to about 2.
- **Open problems.** Truncation errors are hard to bound, most computations are in Euclidean signature, and unitarity with higher-derivative terms is unresolved.

### Causal set theory

Causal set theory (Bombelli, Lee, Meyer, Sorkin, 1987) takes spacetime to be fundamentally a **locally finite partial order**: a set of elements with a relation $x \prec y$ ("$x$ is in the causal past of $y$") that is transitive, acyclic, and such that only finitely many elements lie between any two.

- **"Order plus number equals geometry."** By theorems of Hawking, King and McCarthy and of Malament, the causal structure of a (distinguishing) Lorentzian manifold determines its metric up to a conformal factor. The missing volume information is supplied by counting: the number of elements in a region is proportional to its spacetime volume in Planck units.
- **Lorentz invariance.** Causal sets are obtained from continuum spacetimes by Poisson sprinkling, which is statistically Lorentz-invariant. Unlike lattice discretizations, the discreteness does not pick a rest frame, avoiding the tight observational limits on Lorentz violation below.

<figure class="fig">
<svg viewBox="0 0 720 274" role="img" aria-label="Left: a causal set of 70 points with links. Middle: a square lattice after a Lorentz boost, squeezed into lines. Right: a random sprinkling after the same boost, still uniform">
  <path class="box" d="M130 245L240 140L130 35L20 140Z"/>
  <path class="edge" stroke-opacity="0.35" stroke-width="1" d="M97.2 150.9L77.5 129.2M97.2 150.9L102.8 144.8M114.3 118.9L132.5 92.2M114.3 118.9L95.2 94.6M114.3 118.9L115.6 108M128.2 202.7L67.4 142.8M128.2 202.7L134.2 187.6M128.2 202.7L155.7 174M128.2 202.7L126.7 194.2M91.1 201.5L149.2 142.8M91.1 201.5L89.1 189.2M91.1 201.5L71.1 176.4M91.1 201.5L99.8 179.6M91.1 201.5L151.4 142.7M196.2 166.7L231.5 132.4M196.2 166.7L210.2 143.1M196.2 166.7L135.3 107.3M196.2 166.7L184.3 133.7M196.2 166.7L227 129.6M196.2 166.7L174.7 131.4M55.5 160.5L67.4 142.8M55.5 160.5L93.2 119.2M116.6 128L114.3 118.9M116.6 128L135.3 107.3M116.6 128L99.2 109.3M205.7 129.9L163.6 88.4M205.7 129.9L175.2 96M210.7 153.5L231.5 132.4M210.7 153.5L117.4 63M210.7 153.5L125 68.5M210.7 153.5L189.6 125.4M210.7 153.5L210.2 143.1M210.7 153.5L227 129.6M116.9 226.8L128.2 202.7M116.9 226.8L91.1 201.5M116.9 226.8L185.9 160M116.9 226.8L113.4 211M116.9 226.8L125.6 200.5M116.9 226.8L137.2 200.2M116.9 226.8L98 204M132.5 92.2L119.7 79.3M132.5 92.2L157.9 67M125 68.5L135 57.6M125 68.5L127.3 58.9M119.7 79.3L117.4 63M119.7 79.3L125 68.5M119.7 79.3L111.8 64.1M163.3 205.6L196.2 166.7M163.3 205.6L210.7 153.5M163.3 205.6L185.9 160M163.3 205.6L158.8 175.4M163.3 205.6L102.8 144.8M163.3 205.6L120.4 153.2M163.3 205.6L155.7 174M163.3 205.6L187.8 161.2M185.9 160L205.7 129.9M185.9 160L135.3 107.3M185.9 160L184.3 133.7M185.9 160L174.7 131.4M120.8 173.3L77.5 129.2M120.8 173.3L102.8 144.8M120.8 173.3L149.2 142.8M120.8 173.3L120.4 153.2M120.8 173.3L151.4 142.7M77.5 129.2L119.7 79.3M77.5 129.2L95.2 94.6M77.5 129.2L83.1 103.2M95.2 94.6L109.3 80.9M158.8 175.4L116.6 128M158.8 175.4L205.7 129.9M158.8 175.4L145.6 153M158.8 175.4L162.8 155.4M158.8 175.4L83.1 103.2M112.5 141.1L116.6 128M112.5 141.1L122.7 127.8M112.5 141.1L93.2 119.2M189.6 125.4L163.6 88.4M189.6 125.4L175.2 96M189.6 125.4L127.3 58.9M102.8 144.8L116.6 128M102.8 144.8L131.5 116.7M102.8 144.8L93.2 119.2M102.8 144.8L84.8 125.4M115.6 108L119.7 79.3M115.6 108L109.3 80.9M115.6 108L157.9 67M149.2 142.8L115.6 108M149.2 142.8L131.5 116.7M149.2 142.8L163.6 88.4M149.2 142.8L175.2 96M113.4 211L134.2 187.6M113.4 211L99.8 179.6M113.4 211L126.7 194.2M122.7 127.8L114.3 118.9M122.7 127.8L131.5 116.7M122.7 127.8L163.6 88.4M112.4 166.3L97.2 150.9M112.4 166.3L120.4 153.2M89.1 189.2L112.4 166.3M89.1 189.2L67.4 142.8M67.4 142.8L77.5 129.2M67.4 142.8L84.8 125.4M67.4 142.8L66.2 134.6M210.2 143.1L205.7 129.9M210.2 143.1L127.3 58.9M131.5 116.7L135.3 107.3M54.8 121L111.8 64.1M120.4 153.2L118.9 151.6M135.3 107.3L132.5 92.2M135.3 107.3L109.3 80.9M125.6 200.5L67.4 142.8M125.6 200.5L134.2 187.6M125.6 200.5L126.7 194.2M62.1 180.1L27.3 134.6M62.1 180.1L55.5 160.5M62.1 180.1L116.6 128M184.3 133.7L117.4 63M184.3 133.7L125 68.5M184.3 133.7L189.6 125.4M184.3 133.7L111.8 64.1M93.2 119.2L99.2 109.3M93.2 119.2L83.1 103.2M145.6 153L149.2 142.8M145.6 153L122.7 127.8M145.6 153L151.4 142.7M134.2 187.6L120.8 173.3M134.2 187.6L112.4 166.3M134.2 187.6L145.6 153M134.2 187.6L162.8 155.4M68.3 126.7L125 68.5M68.3 126.7L95.2 94.6M68.3 126.7L83.1 103.2M71.1 176.4L97.2 150.9M71.1 176.4L27.3 134.6M71.1 176.4L55.5 160.5M109.3 80.9L117.4 63M109.3 80.9L111.8 64.1M109.3 80.9L127.3 58.9M99.8 179.6L112.4 166.3M99.8 179.6L67.4 142.8M70.7 127.9L119.7 79.3M70.7 127.9L95.2 94.6M70.7 127.9L83.1 103.2M155.7 174L116.6 128M155.7 174L145.6 153M155.7 174L162.8 155.4M155.7 174L83.1 103.2M84.8 125.4L99.2 109.3M84.8 125.4L83.1 103.2M176.2 200.7L196.2 166.7M176.2 200.7L210.7 153.5M176.2 200.7L185.9 160M176.2 200.7L158.8 175.4M176.2 200.7L93.2 119.2M176.2 200.7L155.7 174M176.2 200.7L187.8 161.2M162.8 155.4L184.3 133.7M162.8 155.4L151.4 142.7M162.8 155.4L174.7 131.4M163.6 88.4L135 57.6M163.6 88.4L157.9 67M126.7 194.2L120.8 173.3M126.7 194.2L112.4 166.3M126.7 194.2L145.6 153M126.7 194.2L162.8 155.4M126.7 194.2L66.2 134.6M118.9 151.6L112.5 141.1M118.9 151.6L175.2 96M99.2 109.3L119.7 79.3M99.2 109.3L95.2 94.6M175.2 96L178.9 84.4M175.2 96L135 57.6M175.2 96L157.9 67M151.4 142.7L115.6 108M151.4 142.7L131.5 116.7M151.4 142.7L163.6 88.4M151.4 142.7L175.2 96M83.1 103.2L117.4 63M83.1 103.2L111.8 64.1M83.1 103.2L127.3 58.9M174.7 131.4L117.4 63M174.7 131.4L125 68.5M174.7 131.4L163.6 88.4M174.7 131.4L111.8 64.1M174.7 131.4L175.2 96M137.2 200.2L158.8 175.4M137.2 200.2L54.8 121M137.2 200.2L134.2 187.6M137.2 200.2L68.3 126.7M137.2 200.2L70.7 127.9M137.2 200.2L155.7 174M98 204L120.8 173.3M98 204L89.1 189.2M98 204L145.6 153M98 204L71.1 176.4M98 204L99.8 179.6M187.8 161.2L205.7 129.9M187.8 161.2L135.3 107.3M187.8 161.2L184.3 133.7M187.8 161.2L174.7 131.4M66.2 134.6L54.8 121M66.2 134.6L68.3 126.7M66.2 134.6L70.7 127.9"/>
  <circle class="f2" cx="97.2" cy="150.9" r="3.6"/>
  <circle class="f2" cx="178.9" cy="84.4" r="3.6"/>
  <circle class="f2" cx="114.3" cy="118.9" r="3.6"/>
  <circle class="f2" cx="135" cy="57.6" r="3.6"/>
  <circle class="f1" cx="231.5" cy="132.4" r="3.6"/>
  <circle class="f1" cx="128.2" cy="202.7" r="3.6"/>
  <circle class="f1" cx="27.3" cy="134.6" r="3.6"/>
  <circle class="f1" cx="91.1" cy="201.5" r="3.6"/>
  <circle class="f1" cx="196.2" cy="166.7" r="3.6"/>
  <circle class="f2" cx="117.4" cy="63" r="3.6"/>
  <circle class="f1" cx="55.5" cy="160.5" r="3.6"/>
  <circle class="f2" cx="116.6" cy="128" r="3.6"/>
  <circle class="f1" cx="205.7" cy="129.9" r="3.6"/>
  <circle class="f1" cx="210.7" cy="153.5" r="3.6"/>
  <circle class="f1" cx="116.9" cy="226.8" r="3.6"/>
  <circle class="f2" cx="132.5" cy="92.2" r="3.6"/>
  <circle class="f2" cx="125" cy="68.5" r="3.6"/>
  <circle class="f2" cx="119.7" cy="79.3" r="3.6"/>
  <circle class="f1" cx="163.3" cy="205.6" r="3.6"/>
  <circle class="f1" cx="185.9" cy="160" r="3.6"/>
  <circle class="f2" cx="120.8" cy="173.3" r="3.6"/>
  <circle class="f2" cx="77.5" cy="129.2" r="3.6"/>
  <circle class="f2" cx="95.2" cy="94.6" r="3.6"/>
  <circle class="f1" cx="158.8" cy="175.4" r="3.6"/>
  <circle class="f2" cx="112.5" cy="141.1" r="3.6"/>
  <circle class="f2" cx="189.6" cy="125.4" r="3.6"/>
  <circle class="f2" cx="102.8" cy="144.8" r="3.6"/>
  <circle class="f2" cx="115.6" cy="108" r="3.6"/>
  <circle class="f2" cx="149.2" cy="142.8" r="3.6"/>
  <circle class="f1" cx="113.4" cy="211" r="3.6"/>
  <circle class="f2" cx="122.7" cy="127.8" r="3.6"/>
  <circle class="f2" cx="112.4" cy="166.3" r="3.6"/>
  <circle class="f1" cx="89.1" cy="189.2" r="3.6"/>
  <circle class="f1" cx="67.4" cy="142.8" r="3.6"/>
  <circle class="f1" cx="210.2" cy="143.1" r="3.6"/>
  <circle class="f2" cx="131.5" cy="116.7" r="3.6"/>
  <circle class="f1" cx="54.8" cy="121" r="3.6"/>
  <circle class="f2" cx="120.4" cy="153.2" r="3.6"/>
  <circle class="f2" cx="135.3" cy="107.3" r="3.6"/>
  <circle class="f1" cx="125.6" cy="200.5" r="3.6"/>
  <circle class="f1" cx="62.1" cy="180.1" r="3.6"/>
  <circle class="f2" cx="184.3" cy="133.7" r="3.6"/>
  <circle class="f2" cx="93.2" cy="119.2" r="3.6"/>
  <circle class="f2" cx="145.6" cy="153" r="3.6"/>
  <circle class="fa" cx="134.2" cy="187.6" r="6"/>
  <circle class="f1" cx="68.3" cy="126.7" r="3.6"/>
  <circle class="f1" cx="71.1" cy="176.4" r="3.6"/>
  <circle class="f2" cx="109.3" cy="80.9" r="3.6"/>
  <circle class="f1" cx="99.8" cy="179.6" r="3.6"/>
  <circle class="f1" cx="70.7" cy="127.9" r="3.6"/>
  <circle class="f1" cx="155.7" cy="174" r="3.6"/>
  <circle class="f2" cx="84.8" cy="125.4" r="3.6"/>
  <circle class="f1" cx="176.2" cy="200.7" r="3.6"/>
  <circle class="f1" cx="227" cy="129.6" r="3.6"/>
  <circle class="f2" cx="162.8" cy="155.4" r="3.6"/>
  <circle class="f2" cx="163.6" cy="88.4" r="3.6"/>
  <circle class="f2" cx="157.9" cy="67" r="3.6"/>
  <circle class="f1" cx="126.7" cy="194.2" r="3.6"/>
  <circle class="f2" cx="118.9" cy="151.6" r="3.6"/>
  <circle class="f2" cx="99.2" cy="109.3" r="3.6"/>
  <circle class="f2" cx="111.8" cy="64.1" r="3.6"/>
  <circle class="f2" cx="175.2" cy="96" r="3.6"/>
  <circle class="f2" cx="151.4" cy="142.7" r="3.6"/>
  <circle class="f2" cx="83.1" cy="103.2" r="3.6"/>
  <circle class="f2" cx="174.7" cy="131.4" r="3.6"/>
  <circle class="f2" cx="127.3" cy="58.9" r="3.6"/>
  <circle class="f1" cx="137.2" cy="200.2" r="3.6"/>
  <circle class="f1" cx="98" cy="204" r="3.6"/>
  <circle class="f1" cx="187.8" cy="161.2" r="3.6"/>
  <circle class="f1" cx="66.2" cy="134.6" r="3.6"/>
  <text class="th" x="130" y="20" text-anchor="middle">a causal set</text>
  <rect class="box" x="270" y="40" width="200" height="200"/>
  <text class="th" x="370" y="20" text-anchor="middle">boosted lattice</text>
  <circle class="f1" cx="272" cy="42" r="2.8"/>
  <circle class="f1" cx="276.7" cy="46.7" r="2.8"/>
  <circle class="f1" cx="281.3" cy="51.3" r="2.8"/>
  <circle class="f1" cx="286" cy="56" r="2.8"/>
  <circle class="f1" cx="272" cy="84" r="2.8"/>
  <circle class="f1" cx="290.7" cy="60.7" r="2.8"/>
  <circle class="f1" cx="276.7" cy="88.7" r="2.8"/>
  <circle class="f1" cx="295.3" cy="65.3" r="2.8"/>
  <circle class="f1" cx="314" cy="42" r="2.8"/>
  <circle class="f1" cx="281.3" cy="93.3" r="2.8"/>
  <circle class="f1" cx="300" cy="70" r="2.8"/>
  <circle class="f1" cx="318.7" cy="46.7" r="2.8"/>
  <circle class="f1" cx="286" cy="98" r="2.8"/>
  <circle class="f1" cx="304.7" cy="74.7" r="2.8"/>
  <circle class="f1" cx="323.3" cy="51.3" r="2.8"/>
  <circle class="f1" cx="290.7" cy="102.7" r="2.8"/>
  <circle class="f1" cx="309.3" cy="79.3" r="2.8"/>
  <circle class="f1" cx="328" cy="56" r="2.8"/>
  <circle class="f1" cx="276.7" cy="130.7" r="2.8"/>
  <circle class="f1" cx="295.3" cy="107.3" r="2.8"/>
  <circle class="f1" cx="314" cy="84" r="2.8"/>
  <circle class="f1" cx="332.7" cy="60.7" r="2.8"/>
  <circle class="f1" cx="281.3" cy="135.3" r="2.8"/>
  <circle class="f1" cx="300" cy="112" r="2.8"/>
  <circle class="f1" cx="318.7" cy="88.7" r="2.8"/>
  <circle class="f1" cx="337.3" cy="65.3" r="2.8"/>
  <circle class="f1" cx="286" cy="140" r="2.8"/>
  <circle class="f1" cx="304.7" cy="116.7" r="2.8"/>
  <circle class="f1" cx="323.3" cy="93.3" r="2.8"/>
  <circle class="f1" cx="342" cy="70" r="2.8"/>
  <circle class="f1" cx="360.7" cy="46.7" r="2.8"/>
  <circle class="f1" cx="290.7" cy="144.7" r="2.8"/>
  <circle class="f1" cx="309.3" cy="121.3" r="2.8"/>
  <circle class="f1" cx="328" cy="98" r="2.8"/>
  <circle class="f1" cx="346.7" cy="74.7" r="2.8"/>
  <circle class="f1" cx="365.3" cy="51.3" r="2.8"/>
  <circle class="f1" cx="276.7" cy="172.7" r="2.8"/>
  <circle class="f1" cx="295.3" cy="149.3" r="2.8"/>
  <circle class="f1" cx="314" cy="126" r="2.8"/>
  <circle class="f1" cx="332.7" cy="102.7" r="2.8"/>
  <circle class="f1" cx="351.3" cy="79.3" r="2.8"/>
  <circle class="f1" cx="370" cy="56" r="2.8"/>
  <circle class="f1" cx="281.3" cy="177.3" r="2.8"/>
  <circle class="f1" cx="300" cy="154" r="2.8"/>
  <circle class="f1" cx="318.7" cy="130.7" r="2.8"/>
  <circle class="f1" cx="337.3" cy="107.3" r="2.8"/>
  <circle class="f1" cx="356" cy="84" r="2.8"/>
  <circle class="f1" cx="374.7" cy="60.7" r="2.8"/>
  <circle class="f1" cx="286" cy="182" r="2.8"/>
  <circle class="f1" cx="304.7" cy="158.7" r="2.8"/>
  <circle class="f1" cx="323.3" cy="135.3" r="2.8"/>
  <circle class="f1" cx="342" cy="112" r="2.8"/>
  <circle class="f1" cx="360.7" cy="88.7" r="2.8"/>
  <circle class="f1" cx="379.3" cy="65.3" r="2.8"/>
  <circle class="f1" cx="290.7" cy="186.7" r="2.8"/>
  <circle class="f1" cx="309.3" cy="163.3" r="2.8"/>
  <circle class="f1" cx="328" cy="140" r="2.8"/>
  <circle class="f1" cx="346.7" cy="116.7" r="2.8"/>
  <circle class="f1" cx="365.3" cy="93.3" r="2.8"/>
  <circle class="f1" cx="384" cy="70" r="2.8"/>
  <circle class="f1" cx="402.7" cy="46.7" r="2.8"/>
  <circle class="f1" cx="276.7" cy="214.7" r="2.8"/>
  <circle class="f1" cx="295.3" cy="191.3" r="2.8"/>
  <circle class="f1" cx="314" cy="168" r="2.8"/>
  <circle class="f1" cx="332.7" cy="144.7" r="2.8"/>
  <circle class="f1" cx="351.3" cy="121.3" r="2.8"/>
  <circle class="f1" cx="370" cy="98" r="2.8"/>
  <circle class="f1" cx="388.7" cy="74.7" r="2.8"/>
  <circle class="f1" cx="407.3" cy="51.3" r="2.8"/>
  <circle class="f1" cx="281.3" cy="219.3" r="2.8"/>
  <circle class="f1" cx="300" cy="196" r="2.8"/>
  <circle class="f1" cx="318.7" cy="172.7" r="2.8"/>
  <circle class="f1" cx="337.3" cy="149.3" r="2.8"/>
  <circle class="f1" cx="356" cy="126" r="2.8"/>
  <circle class="f1" cx="374.7" cy="102.7" r="2.8"/>
  <circle class="f1" cx="393.3" cy="79.3" r="2.8"/>
  <circle class="f1" cx="412" cy="56" r="2.8"/>
  <circle class="f1" cx="286" cy="224" r="2.8"/>
  <circle class="f1" cx="304.7" cy="200.7" r="2.8"/>
  <circle class="f1" cx="323.3" cy="177.3" r="2.8"/>
  <circle class="f1" cx="342" cy="154" r="2.8"/>
  <circle class="f1" cx="360.7" cy="130.7" r="2.8"/>
  <circle class="f1" cx="379.3" cy="107.3" r="2.8"/>
  <circle class="f1" cx="398" cy="84" r="2.8"/>
  <circle class="f1" cx="416.7" cy="60.7" r="2.8"/>
  <circle class="f1" cx="290.7" cy="228.7" r="2.8"/>
  <circle class="f1" cx="309.3" cy="205.3" r="2.8"/>
  <circle class="f1" cx="328" cy="182" r="2.8"/>
  <circle class="f1" cx="346.7" cy="158.7" r="2.8"/>
  <circle class="f1" cx="365.3" cy="135.3" r="2.8"/>
  <circle class="f1" cx="384" cy="112" r="2.8"/>
  <circle class="f1" cx="402.7" cy="88.7" r="2.8"/>
  <circle class="f1" cx="421.3" cy="65.3" r="2.8"/>
  <circle class="f1" cx="295.3" cy="233.3" r="2.8"/>
  <circle class="f1" cx="314" cy="210" r="2.8"/>
  <circle class="f1" cx="332.7" cy="186.7" r="2.8"/>
  <circle class="f1" cx="351.3" cy="163.3" r="2.8"/>
  <circle class="f1" cx="370" cy="140" r="2.8"/>
  <circle class="f1" cx="388.7" cy="116.7" r="2.8"/>
  <circle class="f1" cx="407.3" cy="93.3" r="2.8"/>
  <circle class="f1" cx="426" cy="70" r="2.8"/>
  <circle class="f1" cx="444.7" cy="46.7" r="2.8"/>
  <circle class="f1" cx="318.7" cy="214.7" r="2.8"/>
  <circle class="f1" cx="337.3" cy="191.3" r="2.8"/>
  <circle class="f1" cx="356" cy="168" r="2.8"/>
  <circle class="f1" cx="374.7" cy="144.7" r="2.8"/>
  <circle class="f1" cx="393.3" cy="121.3" r="2.8"/>
  <circle class="f1" cx="412" cy="98" r="2.8"/>
  <circle class="f1" cx="430.7" cy="74.7" r="2.8"/>
  <circle class="f1" cx="449.3" cy="51.3" r="2.8"/>
  <circle class="f1" cx="323.3" cy="219.3" r="2.8"/>
  <circle class="f1" cx="342" cy="196" r="2.8"/>
  <circle class="f1" cx="360.7" cy="172.7" r="2.8"/>
  <circle class="f1" cx="379.3" cy="149.3" r="2.8"/>
  <circle class="f1" cx="398" cy="126" r="2.8"/>
  <circle class="f1" cx="416.7" cy="102.7" r="2.8"/>
  <circle class="f1" cx="435.3" cy="79.3" r="2.8"/>
  <circle class="f1" cx="454" cy="56" r="2.8"/>
  <circle class="f1" cx="328" cy="224" r="2.8"/>
  <circle class="f1" cx="346.7" cy="200.7" r="2.8"/>
  <circle class="f1" cx="365.3" cy="177.3" r="2.8"/>
  <circle class="f1" cx="384" cy="154" r="2.8"/>
  <circle class="f1" cx="402.7" cy="130.7" r="2.8"/>
  <circle class="f1" cx="421.3" cy="107.3" r="2.8"/>
  <circle class="f1" cx="440" cy="84" r="2.8"/>
  <circle class="f1" cx="458.7" cy="60.7" r="2.8"/>
  <circle class="f1" cx="332.7" cy="228.7" r="2.8"/>
  <circle class="f1" cx="351.3" cy="205.3" r="2.8"/>
  <circle class="f1" cx="370" cy="182" r="2.8"/>
  <circle class="f1" cx="388.7" cy="158.7" r="2.8"/>
  <circle class="f1" cx="407.3" cy="135.3" r="2.8"/>
  <circle class="f1" cx="426" cy="112" r="2.8"/>
  <circle class="f1" cx="444.7" cy="88.7" r="2.8"/>
  <circle class="f1" cx="463.3" cy="65.3" r="2.8"/>
  <circle class="f1" cx="337.3" cy="233.3" r="2.8"/>
  <circle class="f1" cx="356" cy="210" r="2.8"/>
  <circle class="f1" cx="374.7" cy="186.7" r="2.8"/>
  <circle class="f1" cx="393.3" cy="163.3" r="2.8"/>
  <circle class="f1" cx="412" cy="140" r="2.8"/>
  <circle class="f1" cx="430.7" cy="116.7" r="2.8"/>
  <circle class="f1" cx="449.3" cy="93.3" r="2.8"/>
  <circle class="f1" cx="360.7" cy="214.7" r="2.8"/>
  <circle class="f1" cx="379.3" cy="191.3" r="2.8"/>
  <circle class="f1" cx="398" cy="168" r="2.8"/>
  <circle class="f1" cx="416.7" cy="144.7" r="2.8"/>
  <circle class="f1" cx="435.3" cy="121.3" r="2.8"/>
  <circle class="f1" cx="454" cy="98" r="2.8"/>
  <circle class="f1" cx="365.3" cy="219.3" r="2.8"/>
  <circle class="f1" cx="384" cy="196" r="2.8"/>
  <circle class="f1" cx="402.7" cy="172.7" r="2.8"/>
  <circle class="f1" cx="421.3" cy="149.3" r="2.8"/>
  <circle class="f1" cx="440" cy="126" r="2.8"/>
  <circle class="f1" cx="458.7" cy="102.7" r="2.8"/>
  <circle class="f1" cx="370" cy="224" r="2.8"/>
  <circle class="f1" cx="388.7" cy="200.7" r="2.8"/>
  <circle class="f1" cx="407.3" cy="177.3" r="2.8"/>
  <circle class="f1" cx="426" cy="154" r="2.8"/>
  <circle class="f1" cx="444.7" cy="130.7" r="2.8"/>
  <circle class="f1" cx="463.3" cy="107.3" r="2.8"/>
  <circle class="f1" cx="374.7" cy="228.7" r="2.8"/>
  <circle class="f1" cx="393.3" cy="205.3" r="2.8"/>
  <circle class="f1" cx="412" cy="182" r="2.8"/>
  <circle class="f1" cx="430.7" cy="158.7" r="2.8"/>
  <circle class="f1" cx="449.3" cy="135.3" r="2.8"/>
  <circle class="f1" cx="379.3" cy="233.3" r="2.8"/>
  <circle class="f1" cx="398" cy="210" r="2.8"/>
  <circle class="f1" cx="416.7" cy="186.7" r="2.8"/>
  <circle class="f1" cx="435.3" cy="163.3" r="2.8"/>
  <circle class="f1" cx="454" cy="140" r="2.8"/>
  <circle class="f1" cx="402.7" cy="214.7" r="2.8"/>
  <circle class="f1" cx="421.3" cy="191.3" r="2.8"/>
  <circle class="f1" cx="440" cy="168" r="2.8"/>
  <circle class="f1" cx="458.7" cy="144.7" r="2.8"/>
  <circle class="f1" cx="407.3" cy="219.3" r="2.8"/>
  <circle class="f1" cx="426" cy="196" r="2.8"/>
  <circle class="f1" cx="444.7" cy="172.7" r="2.8"/>
  <circle class="f1" cx="463.3" cy="149.3" r="2.8"/>
  <circle class="f1" cx="412" cy="224" r="2.8"/>
  <circle class="f1" cx="430.7" cy="200.7" r="2.8"/>
  <circle class="f1" cx="449.3" cy="177.3" r="2.8"/>
  <circle class="f1" cx="416.7" cy="228.7" r="2.8"/>
  <circle class="f1" cx="435.3" cy="205.3" r="2.8"/>
  <circle class="f1" cx="454" cy="182" r="2.8"/>
  <circle class="f1" cx="421.3" cy="233.3" r="2.8"/>
  <circle class="f1" cx="440" cy="210" r="2.8"/>
  <circle class="f1" cx="458.7" cy="186.7" r="2.8"/>
  <circle class="f1" cx="426" cy="238" r="2.8"/>
  <circle class="f1" cx="444.7" cy="214.7" r="2.8"/>
  <circle class="f1" cx="463.3" cy="191.3" r="2.8"/>
  <circle class="f1" cx="449.3" cy="219.3" r="2.8"/>
  <circle class="f1" cx="468" cy="196" r="2.8"/>
  <circle class="f1" cx="454" cy="224" r="2.8"/>
  <circle class="f1" cx="458.7" cy="228.7" r="2.8"/>
  <circle class="f1" cx="463.3" cy="233.3" r="2.8"/>
  <circle class="f1" cx="468" cy="238" r="2.8"/>
  <rect class="box" x="495" y="40" width="200" height="200"/>
  <text class="th" x="595" y="20" text-anchor="middle">boosted random sprinkling</text>
  <circle class="f3" cx="528.2" cy="54.2" r="2.8"/>
  <circle class="f3" cx="550.6" cy="166" r="2.8"/>
  <circle class="f3" cx="667.2" cy="61.2" r="2.8"/>
  <circle class="f3" cx="655.6" cy="223.4" r="2.8"/>
  <circle class="f3" cx="518.6" cy="117.7" r="2.8"/>
  <circle class="f3" cx="586.2" cy="154" r="2.8"/>
  <circle class="f3" cx="565.7" cy="111.4" r="2.8"/>
  <circle class="f3" cx="597.5" cy="120.8" r="2.8"/>
  <circle class="f3" cx="534.3" cy="209.3" r="2.8"/>
  <circle class="f3" cx="581.7" cy="159.2" r="2.8"/>
  <circle class="f3" cx="631.7" cy="75" r="2.8"/>
  <circle class="f3" cx="633.2" cy="228.7" r="2.8"/>
  <circle class="f3" cx="598.9" cy="46" r="2.8"/>
  <circle class="f3" cx="546.2" cy="203.3" r="2.8"/>
  <circle class="f3" cx="525.3" cy="58.6" r="2.8"/>
  <circle class="f3" cx="508.7" cy="50.9" r="2.8"/>
  <circle class="f3" cx="586.4" cy="175.1" r="2.8"/>
  <circle class="f3" cx="532.3" cy="118" r="2.8"/>
  <circle class="f3" cx="663.9" cy="94.7" r="2.8"/>
  <circle class="f3" cx="576" cy="138.6" r="2.8"/>
  <circle class="f3" cx="669.3" cy="114.1" r="2.8"/>
  <circle class="f3" cx="692.5" cy="109.9" r="2.8"/>
  <circle class="f3" cx="497.6" cy="72" r="2.8"/>
  <circle class="f3" cx="567.2" cy="223.1" r="2.8"/>
  <circle class="f3" cx="512.1" cy="84.8" r="2.8"/>
  <circle class="f3" cx="687.1" cy="199" r="2.8"/>
  <circle class="f3" cx="648.7" cy="72.6" r="2.8"/>
  <circle class="f3" cx="546.8" cy="90.1" r="2.8"/>
  <circle class="f3" cx="643.1" cy="95.1" r="2.8"/>
  <circle class="f3" cx="662.3" cy="93.7" r="2.8"/>
  <circle class="f3" cx="622.2" cy="229.9" r="2.8"/>
  <circle class="f3" cx="523.8" cy="233.4" r="2.8"/>
  <circle class="f3" cx="540.8" cy="192.3" r="2.8"/>
  <circle class="f3" cx="509.5" cy="175" r="2.8"/>
  <circle class="f3" cx="564.6" cy="213.8" r="2.8"/>
  <circle class="f3" cx="614.5" cy="237" r="2.8"/>
  <circle class="f3" cx="627.5" cy="136.4" r="2.8"/>
  <circle class="f3" cx="645.9" cy="210.5" r="2.8"/>
  <circle class="f3" cx="610.3" cy="144" r="2.8"/>
  <circle class="f3" cx="543" cy="156.1" r="2.8"/>
  <circle class="f3" cx="641.6" cy="92.6" r="2.8"/>
  <circle class="f3" cx="521.7" cy="97.8" r="2.8"/>
  <circle class="f3" cx="674.1" cy="110" r="2.8"/>
  <circle class="f3" cx="505.5" cy="178.1" r="2.8"/>
  <circle class="f3" cx="677.5" cy="203.3" r="2.8"/>
  <circle class="f3" cx="527.4" cy="95.2" r="2.8"/>
  <circle class="f3" cx="595.5" cy="231.8" r="2.8"/>
  <circle class="f3" cx="552.9" cy="220.5" r="2.8"/>
  <circle class="f3" cx="667.3" cy="138.9" r="2.8"/>
  <circle class="f3" cx="601.3" cy="93.8" r="2.8"/>
  <circle class="f3" cx="616.5" cy="132.4" r="2.8"/>
  <circle class="f3" cx="601.2" cy="205.6" r="2.8"/>
  <circle class="f3" cx="614.8" cy="204" r="2.8"/>
  <circle class="f3" cx="660.6" cy="54.2" r="2.8"/>
  <circle class="f3" cx="621.8" cy="75.8" r="2.8"/>
  <circle class="f3" cx="505.1" cy="68.6" r="2.8"/>
  <circle class="f3" cx="573.9" cy="74.3" r="2.8"/>
  <circle class="f3" cx="625.3" cy="53.1" r="2.8"/>
  <circle class="f3" cx="654.8" cy="68.7" r="2.8"/>
  <circle class="f3" cx="610.3" cy="188.9" r="2.8"/>
  <circle class="f3" cx="607.3" cy="203.6" r="2.8"/>
  <circle class="f3" cx="519.7" cy="117.9" r="2.8"/>
  <circle class="f3" cx="508.9" cy="108.9" r="2.8"/>
  <circle class="f3" cx="627.6" cy="55.7" r="2.8"/>
  <circle class="f3" cx="620.2" cy="49.9" r="2.8"/>
  <circle class="f3" cx="541.7" cy="96.8" r="2.8"/>
  <circle class="f3" cx="590.6" cy="90.7" r="2.8"/>
  <circle class="f3" cx="627" cy="195.4" r="2.8"/>
  <circle class="f3" cx="641.4" cy="69.5" r="2.8"/>
  <circle class="f3" cx="638.6" cy="46.2" r="2.8"/>
  <circle class="f3" cx="582.1" cy="43" r="2.8"/>
  <circle class="f3" cx="584.8" cy="185.4" r="2.8"/>
  <circle class="f3" cx="585.1" cy="140.8" r="2.8"/>
  <circle class="f3" cx="656" cy="111.1" r="2.8"/>
  <circle class="f3" cx="524.5" cy="201.1" r="2.8"/>
  <circle class="f3" cx="641.1" cy="82.2" r="2.8"/>
  <circle class="f3" cx="608.4" cy="112.7" r="2.8"/>
  <circle class="f3" cx="572.4" cy="193.1" r="2.8"/>
  <circle class="f3" cx="606.9" cy="191.6" r="2.8"/>
  <circle class="f3" cx="545.3" cy="76.9" r="2.8"/>
  <circle class="f3" cx="570.6" cy="44.4" r="2.8"/>
  <circle class="f3" cx="534.9" cy="130.2" r="2.8"/>
  <circle class="f3" cx="503.3" cy="58.4" r="2.8"/>
  <circle class="f3" cx="544.5" cy="158.9" r="2.8"/>
  <circle class="f3" cx="685.4" cy="44.2" r="2.8"/>
  <circle class="f3" cx="542.1" cy="84.6" r="2.8"/>
  <circle class="f3" cx="656" cy="84.6" r="2.8"/>
  <circle class="f3" cx="632.8" cy="116.5" r="2.8"/>
  <circle class="f3" cx="557.9" cy="237.6" r="2.8"/>
  <circle class="f3" cx="616.5" cy="144.7" r="2.8"/>
  <circle class="f3" cx="660.4" cy="49.9" r="2.8"/>
  <circle class="f3" cx="603.8" cy="130.2" r="2.8"/>
  <circle class="f3" cx="682.4" cy="187.3" r="2.8"/>
  <circle class="f3" cx="506.4" cy="80.3" r="2.8"/>
  <circle class="f3" cx="534.3" cy="221.2" r="2.8"/>
  <circle class="f3" cx="571.2" cy="151.2" r="2.8"/>
  <circle class="f3" cx="614.5" cy="186.3" r="2.8"/>
  <circle class="f3" cx="630" cy="162.7" r="2.8"/>
  <circle class="f3" cx="547.9" cy="236.7" r="2.8"/>
  <circle class="f3" cx="681.9" cy="178.2" r="2.8"/>
  <circle class="f3" cx="537.9" cy="114.3" r="2.8"/>
  <circle class="f3" cx="662.8" cy="52.4" r="2.8"/>
  <circle class="f3" cx="671.4" cy="125.8" r="2.8"/>
  <circle class="f3" cx="655.2" cy="54.2" r="2.8"/>
  <circle class="f3" cx="661" cy="223.7" r="2.8"/>
  <circle class="f3" cx="560" cy="192.5" r="2.8"/>
  <circle class="f3" cx="524.6" cy="92.6" r="2.8"/>
  <circle class="f3" cx="565.9" cy="89.5" r="2.8"/>
  <circle class="f3" cx="503.7" cy="74.6" r="2.8"/>
  <circle class="f3" cx="636.9" cy="223.3" r="2.8"/>
  <circle class="f3" cx="601.1" cy="86.9" r="2.8"/>
  <circle class="f3" cx="687.5" cy="88.8" r="2.8"/>
  <circle class="f3" cx="647.5" cy="191.5" r="2.8"/>
  <circle class="f3" cx="567" cy="98.9" r="2.8"/>
  <circle class="f3" cx="667.8" cy="73.7" r="2.8"/>
  <circle class="f3" cx="579.3" cy="127.2" r="2.8"/>
  <circle class="f3" cx="520.3" cy="182.4" r="2.8"/>
  <circle class="f3" cx="552" cy="165.1" r="2.8"/>
  <circle class="f3" cx="658.7" cy="83" r="2.8"/>
  <circle class="f3" cx="689.2" cy="125.5" r="2.8"/>
  <circle class="f3" cx="681.1" cy="177.2" r="2.8"/>
  <circle class="f3" cx="536.6" cy="219.9" r="2.8"/>
  <circle class="f3" cx="651.8" cy="217.7" r="2.8"/>
  <circle class="f3" cx="621.8" cy="193.6" r="2.8"/>
  <circle class="f3" cx="527.4" cy="77.2" r="2.8"/>
  <circle class="f3" cx="658.7" cy="147.8" r="2.8"/>
  <circle class="f3" cx="618.6" cy="164.5" r="2.8"/>
  <circle class="f3" cx="683.1" cy="119.1" r="2.8"/>
  <circle class="f3" cx="536.6" cy="95.5" r="2.8"/>
  <circle class="f3" cx="577.3" cy="189.9" r="2.8"/>
  <circle class="f3" cx="508.2" cy="42.4" r="2.8"/>
  <circle class="f3" cx="658.5" cy="189.7" r="2.8"/>
  <circle class="f3" cx="507.7" cy="230.7" r="2.8"/>
  <circle class="f3" cx="508.2" cy="134.2" r="2.8"/>
  <circle class="f3" cx="570.1" cy="164.5" r="2.8"/>
  <circle class="f3" cx="643.7" cy="167.7" r="2.8"/>
  <circle class="f3" cx="578.9" cy="174.7" r="2.8"/>
  <circle class="f3" cx="525.5" cy="212.2" r="2.8"/>
  <circle class="f3" cx="533.8" cy="174.3" r="2.8"/>
  <circle class="f3" cx="572.8" cy="207.4" r="2.8"/>
  <circle class="f3" cx="505.8" cy="76.9" r="2.8"/>
  <circle class="f3" cx="609.6" cy="152.5" r="2.8"/>
  <circle class="f3" cx="514.9" cy="57.4" r="2.8"/>
  <circle class="f3" cx="587.2" cy="136" r="2.8"/>
  <circle class="f3" cx="651.2" cy="51.5" r="2.8"/>
  <circle class="f3" cx="550.5" cy="199.4" r="2.8"/>
  <circle class="f3" cx="644.2" cy="139.3" r="2.8"/>
  <circle class="f3" cx="688.7" cy="214.5" r="2.8"/>
  <circle class="f3" cx="607.6" cy="94.9" r="2.8"/>
  <circle class="f3" cx="498.6" cy="119.7" r="2.8"/>
  <circle class="f3" cx="661.5" cy="53.3" r="2.8"/>
  <circle class="f3" cx="503.4" cy="164.7" r="2.8"/>
  <circle class="f3" cx="620.9" cy="61.1" r="2.8"/>
  <circle class="f3" cx="508.5" cy="212.9" r="2.8"/>
  <circle class="f3" cx="567.6" cy="130.4" r="2.8"/>
  <circle class="f3" cx="574" cy="143.8" r="2.8"/>
  <circle class="f3" cx="584.4" cy="233.3" r="2.8"/>
  <circle class="f3" cx="552" cy="192" r="2.8"/>
  <circle class="f3" cx="551.3" cy="127.4" r="2.8"/>
  <circle class="f3" cx="652.1" cy="103" r="2.8"/>
  <circle class="f3" cx="578.8" cy="153.9" r="2.8"/>
  <circle class="f3" cx="632.2" cy="191.3" r="2.8"/>
  <circle class="f3" cx="539.2" cy="219.8" r="2.8"/>
  <circle class="f3" cx="557.9" cy="198.8" r="2.8"/>
  <circle class="f3" cx="680.3" cy="73.8" r="2.8"/>
  <circle class="f3" cx="511.7" cy="77.4" r="2.8"/>
  <circle class="f3" cx="625.8" cy="47.4" r="2.8"/>
  <circle class="f3" cx="558.1" cy="51.4" r="2.8"/>
  <circle class="f3" cx="659.9" cy="84.2" r="2.8"/>
  <circle class="f3" cx="543.5" cy="121.6" r="2.8"/>
  <circle class="f3" cx="633.4" cy="76.7" r="2.8"/>
  <circle class="f3" cx="515.4" cy="224.8" r="2.8"/>
  <circle class="f3" cx="565.7" cy="78.8" r="2.8"/>
  <circle class="f3" cx="653.8" cy="63.3" r="2.8"/>
  <circle class="f3" cx="597.5" cy="57.7" r="2.8"/>
  <circle class="f3" cx="692.1" cy="173.4" r="2.8"/>
  <circle class="f3" cx="611.6" cy="88.2" r="2.8"/>
  <circle class="f3" cx="505.5" cy="178.1" r="2.8"/>
  <circle class="f3" cx="677.5" cy="203.3" r="2.8"/>
  <circle class="f3" cx="527.4" cy="95.2" r="2.8"/>
  <circle class="f3" cx="595.5" cy="231.8" r="2.8"/>
  <circle class="f3" cx="552.9" cy="220.5" r="2.8"/>
  <circle class="f3" cx="667.3" cy="138.9" r="2.8"/>
  <text class="t2" x="130" y="264" text-anchor="middle">time runs upward</text>
  <text class="t2" x="370" y="264" text-anchor="middle">v = 0.8c: stretched into lines</text>
  <text class="t2" x="595" y="264" text-anchor="middle">v = 0.8c: still looks random</text>
</svg>
<figcaption>Left: 70 elements sprinkled at random into a causal diamond, with a line for every nearest causal relation. The orange elements lie in the future of the marked one. Middle and right: why the points are random. A regular lattice picks out a rest frame, and a moving observer sees it squeezed into lines. A Poisson sprinkling with the same density has no preferred frame.</figcaption>
</figure>

- **Cosmological constant.** If $\Lambda$ is conjugate to spacetime volume $V$ and $V$ fluctuates like a Poisson count, $\delta V \sim \sqrt{V}$ (in Planck units), then $\Lambda \sim \delta V^{-1} \sim V^{-1/2}$. With $V \sim H^{-4}$ for the observable universe this gives $\Lambda \sim H^2$, the observed order of magnitude. Sorkin made this argument before the 1998 discovery of cosmic acceleration; it also predicts that $\Lambda$ fluctuates over cosmic time.
- **Open problems.** A quantum dynamics (beyond classical sequential-growth models) and a proof of the **Hauptvermutung**, that a causal set faithfully embeds in at most one continuum spacetime up to approximate isometry.

### Causal dynamical triangulations

Causal dynamical triangulations (CDT; Ambjørn, Jurkiewicz, Loll) define the gravitational path integral as a sum over piecewise-flat simplicial geometries with an imposed causal (time-foliated) structure, evaluated by Monte Carlo simulation. Unlike earlier Euclidean dynamical triangulations, CDT has a phase in which an extended four-dimensional universe with the large-scale shape of de Sitter space emerges dynamically. Its spectral dimension runs from 4 at large scales to about 2 at short scales, the same "dimensional reduction" found in asymptotic safety, which is one reason the two programs are thought to be related.

## The Holographic Principle

The most robust structural clue about quantum gravity is that the maximum information content of a region scales with the area of its boundary, not its volume.

### The area law

A black hole of horizon area $A$ carries the **Bekenstein–Hawking entropy**

$$S_{BH} = \frac{k_B\, c^3 A}{4 G \hbar} = \frac{k_B A}{4 \ell_P^2}$$

one quarter of the horizon area in Planck units. (Derivations and the four laws of black-hole mechanics are on the [Black Holes](black-holes.html#black-hole-thermodynamics) page.) Combined with the generalized second law, this implies that the entropy inside any region cannot exceed $A/4\ell_P^2$ in units of $k_B$: trying to exceed it forces gravitational collapse to a black hole, which saturates the bound. Bousso's **covariant entropy bound** (1999) makes this precise using light-sheets, so that it holds in cosmological and dynamical settings.

A classical consequence, Hawking's **area theorem** (the total horizon area cannot decrease), has now been checked directly. The binary black-hole merger GW250114, detected by LIGO on 14 January 2025 with a signal-to-noise ratio near 80, showed the final horizon area exceeding the initial total at high confidence (LIGO–Virgo–KAGRA, *Phys. Rev. Lett.* 135, 2025; [worked through here](black-holes.html#the-four-laws)).

### From a bound to a principle

't Hooft (1993) and Susskind (1995) promoted the bound to the **holographic principle**: a gravitating region is fully described by degrees of freedom on its boundary, at most one per Planck area (up to the factor of 4). The number of fundamental degrees of freedom in a room would then scale with the area of its walls. Local QFT, whose degrees of freedom scale with volume, must therefore overcount enormously at high energies.

**Worked example.** A sphere of radius 1 m has area $12.6\ \text{m}^2$ and a bound of $A/4\ell_P^2 = 1.2\times10^{70}$ in units of $k_B$, or $1.7\times10^{70}$ bits. Water filling the same sphere at room temperature has an entropy of about $10^{30}\,k_B$. Ordinary matter is nowhere near the bound; only a black hole reaches it.

### AdS/CFT: holography made exact

Maldacena's **AdS/CFT correspondence** (1997) is the only fully precise realization. It asserts an exact equivalence:

$$\text{quantum gravity (string theory) on } \mathrm{AdS}_{d+1} \times X \quad\Longleftrightarrow\quad \text{conformal field theory on the } d\text{-dimensional boundary}$$

The canonical example is type IIB string theory on $\mathrm{AdS}_5 \times S^5$, dual to $\mathcal{N}=4$ supersymmetric Yang–Mills theory in four dimensions. Bulk fields correspond to boundary operators, the bulk radial direction to the boundary renormalization scale, and strongly coupled boundary physics to weakly curved classical gravity. Because the boundary theory is manifestly unitary, black-hole formation and evaporation in AdS must be unitary too.

| Bulk: gravity in $d+1$ dimensions | Boundary: quantum field theory in $d$ dimensions |
|---|---|
| Black hole | Thermal state at the Hawking temperature |
| Field $\phi$ of mass $m$ | Operator $O$ of dimension $\Delta$, with $\Delta(\Delta - d) = m^2L^2$ for a scalar |
| Radial position | Energy scale |
| Area of a minimal surface | Entanglement entropy of a region |

### Entanglement and geometry

The **Ryu–Takayanagi formula** (2006) states that the entanglement entropy of a boundary region $A$ equals the area of the minimal bulk surface $\gamma_A$ anchored on its edge:

$$S(A) = \frac{\text{Area}(\gamma_A)}{4 G \hbar}$$

<figure class="fig">
<svg viewBox="0 0 720 302" role="img" aria-label="Slices of anti-de Sitter space drawn as disks. A minimal curve hangs from a boundary region; for two regions the minimal curves jump from separate to connected as the regions grow">
  <circle class="box" cx="125" cy="160" r="105"/>
  <circle class="box" cx="360" cy="160" r="105"/>
  <circle class="box" cx="595" cy="160" r="105"/>
  <path class="w1" d="M205.4 92.5A105 105 0 0 0 44.6 92.5A125.1 125.1 0 0 0 205.4 92.5Z"/>
  <path class="s1" d="M205.4 92.5A125.1 125.1 0 0 1 44.6 92.5"/>
  <path class="s2" stroke-width="5" d="M205.4 92.5A105 105 0 0 0 44.6 92.5"/>
  <text class="th" x="125" y="44" text-anchor="middle">A</text>
  <text class="ti" x="125" y="145" text-anchor="middle">γ</text>
  <text class="t2" x="125" y="210" text-anchor="middle">bulk (gravity)</text>
  <text class="t2" x="125" y="290" text-anchor="middle">boundary (no gravity)</text>
  <path class="w1" d="M415.6 71A105 105 0 0 0 304.4 71A65.6 65.6 0 0 0 415.6 71Z"/>
  <path class="w1" d="M304.4 249A105 105 0 0 0 415.6 249A65.6 65.6 0 0 0 304.4 249Z"/>
  <path class="s1" d="M415.6 71A65.6 65.6 0 0 1 304.4 71"/>
  <path class="s1" d="M304.4 249A65.6 65.6 0 0 1 415.6 249"/>
  <path class="s2" stroke-width="5" d="M415.6 71A105 105 0 0 0 304.4 71"/>
  <path class="s2" stroke-width="5" d="M304.4 249A105 105 0 0 0 415.6 249"/>
  <text class="th" x="360" y="44" text-anchor="middle">A</text>
  <text class="th" x="360" y="290" text-anchor="middle">B</text>
  <path class="w1" d="M682 101.3A105 105 0 0 0 508 101.3A70.8 70.8 0 0 1 508 218.7A105 105 0 0 0 682 218.7A70.8 70.8 0 0 1 682 101.3Z"/>
  <path class="s1" d="M508 101.3A70.8 70.8 0 0 1 508 218.7M682 218.7A70.8 70.8 0 0 1 682 101.3"/>
  <path class="s2" stroke-width="5" d="M682 101.3A105 105 0 0 0 508 101.3"/>
  <path class="s2" stroke-width="5" d="M508 218.7A105 105 0 0 0 682 218.7"/>
  <text class="th" x="595" y="44" text-anchor="middle">A</text>
  <text class="th" x="595" y="290" text-anchor="middle">B</text>
  <text x="125" y="20" text-anchor="middle">one region</text>
  <text x="360" y="20" text-anchor="middle">two small regions</text>
  <text x="595" y="20" text-anchor="middle">two large regions</text>
</svg>
<figcaption>A constant-time slice of $\mathrm{AdS}_3$ drawn as a Poincaré disk, where shortest curves are arcs meeting the edge at right angles. Left: the entropy of boundary region $A$ (orange) is the length of $\gamma$ (blue) over $4G\hbar$. Middle and right: with two regions there are two candidate surfaces, and the shorter one wins. As the regions grow the answer jumps, and the region the pair can reconstruct (shaded) suddenly includes the centre. The same kind of jump puts an island inside an evaporating black hole after the Page time.</figcaption>
</figure>

Its quantum-corrected form (the **quantum extremal surface** prescription of Engelhardt and Wall) adds the entropy of bulk fields and extremizes the total. Applied to evaporating black holes in 2019 (Penington; Almheiri, Engelhardt, Marolf and Maxfield), the prescription reproduces the **Page curve**: the entropy of the Hawking radiation rises and then falls, as unitarity requires, because after the Page time the quantum extremal surface jumps and the radiation's entanglement wedge includes an **island** inside the black hole. Replica-wormhole saddles in the gravitational path integral provide the derivation. This settles, within semiclassical gravity and holography, that the fine-grained entropy follows the Page curve, though how information is encoded in the radiation in a realistic, non-AdS spacetime is still debated.

The broader lesson, sometimes summarized as "entanglement builds geometry," is that connectivity of the bulk spacetime is tied to entanglement between boundary degrees of freedom, with quantum error-correcting codes as a working model of how bulk locality emerges.

## Experimental Situation

Direct access to the Planck scale is out of reach, so tests look for small cumulative effects or probe the quantum nature of gravity at low energy.

| Probe | What it constrains | Status (2026) |
|---|---|---|
| Energy-dependent photon speed from gamma-ray bursts | Linear Lorentz-invariance violation, $\Delta v/c \sim E/E_{\mathrm{QG}}$ | LHAASO observations of GRB 221009A give $E_{\mathrm{QG},1} > 10\,E_{\mathrm{Pl}}$ for linear subluminal dispersion (PRL 2024), excluding naive Planck-suppressed linear effects |
| Gravitational-wave propagation | Graviton mass, dispersion, speed | GW170817 with its gamma-ray counterpart fixes the speed of gravity to within about $10^{-15}$ of $c$; LIGO–Virgo–KAGRA bound the graviton mass at the $10^{-23}$ eV level |
| Black-hole ringdown and horizon area | Kerr geometry, area theorem, possible horizon-scale structure | Consistent with GR (GW250114, and 168 events in the GWTC-5.0 tests); searches for echoes find none |
| Gravitationally induced entanglement | Whether gravity can mediate entanglement | Proposed; gravity now measured on a sub-milligram test mass; interpretation of a positive result under debate since 2025 |
| CMB B-mode polarization | Tensor (graviton) fluctuations from inflation | Not yet detected; $r < 0.036$ (BICEP/Keck 2021), about $0.033$ with later CMB data |
| Precision atom interferometry and clocks | Decoherence and diffusion predicted by hybrid classical-quantum models | Constrains parameter space of classical-gravity models |

The result so far is that every observed effect is consistent with classical GR coupled to quantum matter, and that some once-plausible signatures (linear Lorentz violation at the Planck scale) are ruled out.

## Open Problems

- **Non-perturbative definition.** A complete, background-independent formulation valid in realistic (asymptotically flat or de Sitter) spacetimes. AdS/CFT defines quantum gravity only with AdS boundary conditions.
- **Emergence of classical spacetime.** LQG, causal sets and CDT must show that smooth spacetime obeying the Einstein equations emerges at large scales.
- **Singularities.** What replaces the Big Bang and black-hole interiors.
- **The cosmological constant.** Why the vacuum energy is about $10^{-122}$ in Planck units, and whether de Sitter space admits a consistent quantum description.
- **Vacuum selection.** How (or whether) string theory's landscape yields the observed Standard Model and cosmology.
- **Observational access.** Identifying signatures that are both within reach and specific to one approach.

Some things are widely agreed: the graviton structure of low-energy gravity, the effective-field-theory predictions below $M_P$, and the area law for black-hole entropy, which any serious approach is expected to reproduce. Beyond that there is no experimentally confirmed theory.

## See also

- [Black Holes](black-holes.html): Hawking radiation, thermodynamics and the information paradox.
- [String Theory](../string-theory/): the most developed candidate, in full.
- [Renormalization](../renormalization.html): the criterion that gravity fails.
- [Quantum Field Theory](../quantum-field-theory.html): the framework being stretched here.
- [Cosmology](cosmology.html): inflation, dark energy and the cosmological constant problem.
