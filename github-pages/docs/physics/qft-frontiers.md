---
layout: docs
title: "QFT: Modern Frontiers"
description: "Current research directions in quantum field theory: on-shell amplitudes, the conformal bootstrap, holography, black-hole information, anomalies and generalized symmetries."
permalink: /docs/physics/qft-frontiers.html
---

The textbook route through quantum field theory (write a Lagrangian, draw Feynman diagrams, renormalize) can compute almost anything measured at colliders. Much of the research of the past three decades has come from **routes around it**. Scattering amplitudes are far simpler than the diagrams that compute them. Conformal field theories can be solved from consistency conditions alone. Some strongly coupled gauge theories are equivalent to gravity in one more dimension. The notion of symmetry itself has been widened.

This page explains the idea behind each, with one concrete calculation apiece. It assumes the [main QFT pages](quantum-field-theory.html): gauge theory, the path integral, renormalization and symmetry breaking. The programs keep meeting: the double copy ties gauge amplitudes to gravity, holography ties conformal field theory to black holes, and anomalies constrain every strongly coupled system the others study.

```mermaid
graph TD
    QFT["Lagrangian QFT"] --> AMP["On-shell amplitudes"]
    QFT --> CFT["Conformal field theory"]
    QFT --> ANOM["Anomalies and<br/>generalized symmetries"]
    AMP --> DC["Double copy:<br/>gravity = gauge x gauge"]
    CFT --> BOOT["Conformal bootstrap"]
    CFT --> ADS["AdS/CFT"]
    ADS --> RT["Entanglement and geometry<br/>(Ryu-Takayanagi)"]
    RT --> ISL["Black-hole information:<br/>islands, Page curve"]
    DC --> GW["Gravitational-wave<br/>two-body dynamics"]
    ANOM --> STRONG["Constraints on strongly<br/>coupled phases"]
    ADS --> QG["Quantum gravity"]
    DC --> QG
    ISL --> QG
```

## The Modern Amplitudes Program

The Feynman-diagram expansion is correct but inefficient. The number of diagrams grows factorially with the number of external particles, individual diagrams depend on the gauge and contain unphysical polarizations, and yet the gauge-invariant sum is often a short expression. The amplitudes program computes that sum directly from the properties any amplitude must have: Lorentz invariance, **locality** (poles only where an internal particle goes on shell) and **unitarity** (residues factorize into lower-point amplitudes).

<figure class="fig">
<svg viewBox="0 0 720 310" role="img" aria-label="Bar chart on a log scale: the number of tree-level gluon Feynman diagrams rises from 4 at four points to more than ten million at ten points, while the Parke-Taylor formula always has one term.">
  <path class="axis" d="M80 255L670 255"/>
  <text x="72" y="259" class="t2" text-anchor="end">1</text>
  <path class="grid" d="M80 226L670 226"/>
  <text x="72" y="230" class="t2" text-anchor="end">10</text>
  <path class="grid" d="M80 197L670 197"/>
  <text x="72" y="201" class="t2" text-anchor="end">10²</text>
  <path class="grid" d="M80 168L670 168"/>
  <text x="72" y="172" class="t2" text-anchor="end">10³</text>
  <path class="grid" d="M80 139L670 139"/>
  <text x="72" y="143" class="t2" text-anchor="end">10⁴</text>
  <path class="grid" d="M80 110L670 110"/>
  <text x="72" y="114" class="t2" text-anchor="end">10⁵</text>
  <path class="grid" d="M80 81L670 81"/>
  <text x="72" y="85" class="t2" text-anchor="end">10⁶</text>
  <path class="grid" d="M80 52L670 52"/>
  <text x="72" y="56" class="t2" text-anchor="end">10⁷</text>
  <rect class="w1" x="100" y="237.5" width="50" height="17.5"/>
  <text x="125" y="230.5" class="t2" text-anchor="middle">4</text>
  <text x="125" y="275" class="t2" text-anchor="middle">4</text>
  <circle class="f2" cx="125" cy="255" r="5"/>
  <rect class="w1" x="182" y="214.5" width="50" height="40.5"/>
  <text x="207" y="207.5" class="t2" text-anchor="middle">25</text>
  <text x="207" y="275" class="t2" text-anchor="middle">5</text>
  <circle class="f2" cx="207" cy="255" r="5"/>
  <rect class="w1" x="264" y="187.1" width="50" height="67.9"/>
  <text x="289" y="180.1" class="t2" text-anchor="middle">220</text>
  <text x="289" y="275" class="t2" text-anchor="middle">6</text>
  <circle class="f2" cx="289" cy="255" r="5"/>
  <rect class="w1" x="346" y="156.5" width="50" height="98.5"/>
  <text x="371" y="149.5" class="t2" text-anchor="middle">2,485</text>
  <text x="371" y="275" class="t2" text-anchor="middle">7</text>
  <circle class="f2" cx="371" cy="255" r="5"/>
  <rect class="w1" x="428" y="123.5" width="50" height="131.5"/>
  <text x="453" y="116.5" class="t2" text-anchor="middle">34,300</text>
  <text x="453" y="275" class="t2" text-anchor="middle">8</text>
  <circle class="f2" cx="453" cy="255" r="5"/>
  <rect class="w1" x="510" y="88.3" width="50" height="166.7"/>
  <text x="535" y="81.3" class="t2" text-anchor="middle">559,405</text>
  <text x="535" y="275" class="t2" text-anchor="middle">9</text>
  <circle class="f2" cx="535" cy="255" r="5"/>
  <rect class="w1" x="592" y="51.4" width="50" height="203.6"/>
  <text x="617" y="44.4" class="t2" text-anchor="middle">10,525,900</text>
  <text x="617" y="275" class="t2" text-anchor="middle">10</text>
  <circle class="f2" cx="617" cy="255" r="5"/>
  <text x="375" y="298" text-anchor="middle">number of gluons n</text>
  <text x="80" y="20" class="t2">Feynman diagrams at tree level</text>
  <text x="130" y="96.2">orange dots: terms in the Parke–Taylor formula (one)</text>
</svg>
<figcaption>Diagrams needed for an n-gluon tree amplitude, counted from the cubic and quartic vertices. The answer for two negative-helicity gluons is one term for every n. Nearly all the work in the diagrams goes into cancelling gauge-dependent pieces against each other.</figcaption>
</figure>

The motivating example is gluon scattering. With six gluons there are 220 tree diagrams. Yet for two negative-helicity gluons and any number of positive-helicity ones, the **maximally helicity-violating (MHV)** configuration, Parke and Taylor (1986) found that the result is a single term.

### Spinor-helicity variables

A massless momentum factorizes into two-component Weyl spinors:

$$p_{\alpha\dot\alpha} = p_\mu\,\sigma^\mu_{\alpha\dot\alpha} = \lambda_\alpha\,\tilde\lambda_{\dot\alpha}.$$

The little group acts as $\lambda \to t\lambda$, $\tilde\lambda \to t^{-1}\tilde\lambda$, and an amplitude for a particle of helicity $h$ scales as $t^{-2h}$. The Lorentz-invariant brackets

$$\langle i\,j\rangle = \epsilon_{\alpha\beta}\,\lambda_i^\alpha\lambda_j^\beta, \qquad [i\,j] = \epsilon_{\dot\alpha\dot\beta}\,\tilde\lambda_i^{\dot\alpha}\tilde\lambda_j^{\dot\beta}$$

satisfy $s_{ij} = (p_i + p_j)^2 = \langle i\,j\rangle[j\,i]$ (up to sign conventions). In these variables the color-ordered **Parke-Taylor** amplitude for $n$ gluons, with $i$ and $j$ of negative helicity, is

$$A_n^{\text{MHV}}(1^+,\dots,i^-,\dots,j^-,\dots,n^+) = \frac{\langle i\,j\rangle^4}{\langle 1\,2\rangle\langle 2\,3\rangle\cdots\langle n\,1\rangle}.$$

The numerator is fixed by little-group scaling and the denominator by the cyclic ordering. **Worked example: four gluons.** For $A_4(1^-,2^-,3^+,4^+)$ the formula gives $\langle12\rangle^4/(\langle12\rangle\langle23\rangle\langle34\rangle\langle41\rangle)$. Since $\lvert\langle ij\rangle\rvert^2 = \lvert s_{ij}\rvert$ for real momenta, with $s = s_{12}$ and $t = s_{23}$,

$$\left|A_4(1^-,2^-,3^+,4^+)\right|^2 = \frac{s^4}{s\,t\,s\,t} = \frac{s^2}{t^2}.$$

The famous $1/\sin^4(\theta/2)$ rise of forward scattering, the same as Rutherford's, is visible at once. Summing over helicities and color orderings gives the textbook $gg \to gg$ cross section.

Three-particle amplitudes are fixed entirely by little-group scaling and dimensional analysis, which is why on-shell methods can dispense with a Lagrangian.

For four or more gluons, amplitudes with all helicities equal, or with only one different, vanish at tree level for real momenta in Minkowski signature. In February 2026 Guevara, Lupsasca, Skinner, Strominger and Weil showed (in a preprint) that the single-minus tree amplitudes are nonzero on a special "half-collinear" region of kinematics available in split (Klein) signature or for complex momenta, and gave a closed-form expression consistent with soft theorems. Even at tree level there is structure left to find.

### BCFW recursion

Britto, Cachazo, Feng and Witten (2005) showed that tree amplitudes are fixed by their poles. Deform two external momenta by a complex parameter $z$, keeping them on shell and preserving momentum conservation:

$$\hat{\tilde\lambda}_i = \tilde\lambda_i - z\,\tilde\lambda_j, \qquad \hat\lambda_j = \lambda_j + z\,\lambda_i.$$

The deformed amplitude $A_n(z)$ is rational in $z$ with simple poles where an internal momentum $\hat P_I(z)$ goes on shell. If $A_n(z) \to 0$ as $z \to \infty$, which holds for gluons and gravitons with appropriate helicity choices, Cauchy's theorem applied to $A_n(z)/z$ gives

$$A_n = \sum_{I}\sum_{h} A_L^{h}\!\left(z_I\right)\,\frac{1}{P_I^2}\,A_R^{-h}\!\left(z_I\right).$$

Each term glues two on-shell lower-point amplitudes with one propagator, summed over factorization channels $I$ and internal helicity $h$. No off-shell vertex, gauge choice, or ghost appears.

### Generalized unitarity and loops

At one loop, any amplitude in four dimensions can be decomposed onto a fixed basis of scalar integrals:

$$A_n^{\text{1-loop}} = \sum_i c_i\,I_4^{(i)} + \sum_j d_j\,I_3^{(j)} + \sum_k e_k\,I_2^{(k)} + R_n.$$

Putting several propagators on shell ("cutting" them) isolates individual coefficients. A quadruple cut freezes the loop momentum completely, so each box coefficient $c_i$ is a product of four tree amplitudes: algebra, not integration. Triangle and bubble coefficients follow from triple and double cuts, and the rational term $R_n$ from $D$-dimensional cuts. Automated versions of this method (together with integration-by-parts reduction and differential equations for master integrals) produced the next-to-leading-order revolution in LHC predictions and now deliver two-loop amplitudes for five-particle processes.

### Positive geometry and the amplituhedron

In planar $\mathcal{N}=4$ super-Yang-Mills theory, amplitudes have a hidden symmetry (dual superconformal invariance, which combines with ordinary superconformal symmetry into an infinite-dimensional Yangian) and a geometric description. The **amplituhedron** (Arkani-Hamed and Trnka, 2013) is a region in a Grassmannian whose canonical differential form, one with logarithmic singularities on its boundaries, equals the amplitude's integrand. Locality and unitarity are not inputs; they appear as properties of the boundaries.

Related "positive geometries" have since been found for other theories and observables: the associahedron for bi-adjoint scalar amplitudes, and a "surfaceology" formalism (2023 onward) that computes all-loop amplitudes in simple colored theories from curves on surfaces and relates scalar, pion, and gluon amplitudes. Amplitudes in these theories exhibit **hidden zeros**, kinematic loci where they vanish, and factorize near them in a new way. A parallel program applies the same ideas to **cosmological correlators**, the boundary correlations of fields in an expanding universe that seed large-scale structure.

| Approach | Core idea | Removes |
|----------|-----------|---------|
| Spinor-helicity | Null momenta as spinor products | Polarization vectors, dot-product clutter |
| BCFW recursion | Complex shift + Cauchy's theorem | Off-shell vertices, gauge artifacts |
| Generalized unitarity | Multi-line cuts onto an integral basis | Brute-force loop integration |
| Amplituhedron / positive geometry | Amplitude as canonical form of a geometry | Locality and unitarity as inputs |
| Double copy | Gravity numerators = (gauge numerators)$^2$ | Direct perturbative gravity calculations |

### The double copy

Bern, Carrasco and Johansson (2008) found that gauge-theory amplitudes can be written so that kinematic numerators $n_i$ obey the same Jacobi identities as the color factors $c_i$ (**color-kinematics duality**). Replacing each color factor by a second copy of the numerators then produces a gravity amplitude:

$$A_n^{\text{gauge}} = g^{n-2}\sum_i \frac{c_i\,n_i}{D_i} \qquad\longrightarrow\qquad M_n^{\text{gravity}} = \left(\frac{\kappa}{2}\right)^{n-2}\sum_i \frac{n_i\,\tilde n_i}{D_i}.$$

At tree level this is the field-theory version of the Kawai-Lewellen-Tye relations between closed and open strings. The double copy extends to loops, where it is the most efficient way to compute supergravity amplitudes, and to classical solutions (the Schwarzschild metric as a double copy of a Coulomb field).

Its most practical output is **gravitational-wave physics**. Treating two black holes as massive particles and computing their scattering amplitude in the post-Minkowskian (weak-field, arbitrary-velocity) expansion yields the conservative and radiative dynamics used to build waveform models. Dissipative observables reached fifth post-Minkowskian order at first order in the mass ratio in 2024–2025 (Driesse et al.), where periods of Calabi-Yau manifolds unexpectedly appear in the radiated energy. In 2026 the same group completed the conservative dynamics at that order by adding the second-order mass-ratio terms. Scattering-amplitude and worldline methods run in parallel and cross-check each other.

## Conformal Field Theory and the Bootstrap

A **conformal field theory** is a QFT invariant under angle-preserving transformations. CFTs describe the endpoints of renormalization-group flows and hence every continuous phase transition: the liquid-gas critical point, the Curie point of a uniaxial magnet, and the 3D Ising model are all the same CFT.

A CFT is specified by its **CFT data**: the scaling dimensions $\Delta_i$ and spins of its local operators, and the coefficients $\lambda_{ijk}$ of the operator product expansion (OPE)

$$\mathcal{O}_i(x)\,\mathcal{O}_j(0) = \sum_k \lambda_{ijk}\,|x|^{\Delta_k - \Delta_i - \Delta_j}\left[\mathcal{O}_k(0) + \text{descendants}\right].$$

Every correlation function follows from this data. The **conformal bootstrap** asks which data are consistent. Evaluating a four-point function by OPE in two different channels must give the same answer (**crossing symmetry**); combined with **unitarity** (real OPE coefficients and dimensions above unitarity bounds) this becomes a positivity problem that can be solved numerically by semidefinite programming.

<figure class="fig">
<svg viewBox="0 0 720 228" role="img" aria-label="The same four-point function expanded in two ways: fusing operators 1 and 2 first, or 1 and 4 first.">
  <text x="75" y="122" class="ti" text-anchor="middle">Σ</text>
  <text x="75" y="140" class="t2" text-anchor="middle">𝒪</text>
  <path class="s1" d="M120 60L170 115"/>
  <path class="s1" d="M120 170L170 115"/>
  <path class="s2" d="M170 115L260 115"/>
  <path class="s1" d="M260 115L310 60"/>
  <path class="s1" d="M260 115L310 170"/>
  <circle class="f1" cx="170" cy="115" r="6"/>
  <circle class="f1" cx="260" cy="115" r="6"/>
  <text x="215" y="105" class="ti" text-anchor="middle">𝒪</text>
  <text x="110" y="55" class="ti" text-anchor="middle">1</text>
  <text x="110" y="182" class="ti" text-anchor="middle">2</text>
  <text x="320" y="55" class="ti" text-anchor="middle">4</text>
  <text x="320" y="182" class="ti" text-anchor="middle">3</text>
  <text x="362" y="122" class="th" text-anchor="middle">=</text>
  <text x="425" y="122" class="ti" text-anchor="middle">Σ</text>
  <text x="425" y="140" class="t2" text-anchor="middle">𝒪</text>
  <path class="s1" d="M485 50L560 75"/>
  <path class="s1" d="M635 50L560 75"/>
  <path class="s2" d="M560 75L560 155"/>
  <path class="s1" d="M560 155L485 180"/>
  <path class="s1" d="M560 155L635 180"/>
  <circle class="f1" cx="560" cy="75" r="6"/>
  <circle class="f1" cx="560" cy="155" r="6"/>
  <text x="576" y="119" class="ti" text-anchor="middle">𝒪</text>
  <text x="475" y="52" class="ti" text-anchor="middle">1</text>
  <text x="645" y="52" class="ti" text-anchor="middle">4</text>
  <text x="475" y="188" class="ti" text-anchor="middle">2</text>
  <text x="645" y="188" class="ti" text-anchor="middle">3</text>
  <text x="215" y="215" class="t2" text-anchor="middle">1 and 2 fused first</text>
  <text x="560" y="215" class="t2" text-anchor="middle">1 and 4 fused first</text>
</svg>
<figcaption>Crossing symmetry. Both sums compute the same four-point function, with the squared OPE coefficients λ² ≥ 0 as weights and dimensions Δ fixing each term. Most guesses for the spectrum of exchanged operators 𝒪 cannot satisfy the equation with positive weights, and are ruled out.</figcaption>
</figure>

For four copies of a scalar $\phi$, write $u$ and $v$ for the two cross-ratios of the points and $G_{\Delta,\ell}$ for the known contribution of one exchanged operator with all its descendants. The crossing equation is

$$\sum_{\mathcal{O}} \lambda_{\phi\phi\mathcal{O}}^2 \left[v^{\Delta_\phi}G_{\Delta,\ell}(u,v) - u^{\Delta_\phi}G_{\Delta,\ell}(v,u)\right] = 0, \qquad \lambda_{\phi\phi\mathcal{O}}^2 \ge 0.$$

It says that vectors with positive weights must sum to zero. If, for an assumed spectrum, some linear functional is positive on every bracket, no solution exists and that spectrum is excluded *rigorously*. This is the whole method: assume a gap, search for the functional, shrink the allowed region. Rattazzi, Rychkov, Tonni and Vichi (2008) introduced the modern numerical method.

The flagship result is the 3D Ising model. The only inputs are that the theory has a $\mathbb{Z}_2$ symmetry with one relevant odd and one relevant even scalar; the output is an island in parameter space containing the critical point. The 2024 stress-tensor bootstrap (Chang et al.) gives

$$\Delta_\sigma = 0.518148806(24), \qquad \Delta_\epsilon = 1.41262528(29),$$

from which the critical exponents follow as $\eta = 2\Delta_\sigma - 1 \approx 0.0362976$ and $\nu = 1/(3 - \Delta_\epsilon) \approx 0.629971$. These agree with, and are more precise than, the other methods:

| 3D Ising | $\nu$ | $\eta$ |
|---|---|---|
| Six-loop $\epsilon$ expansion (Kompaniets and Panzer, 2017) | 0.6292(5) | 0.0362(6) |
| Monte Carlo (Hasenbusch, 2021) | 0.62998(5) | 0.036284(40) |
| Conformal bootstrap (Chang et al., 2024) | 0.62997097(12) | 0.036297612(48) |

Similar methods have determined exponents of the $O(N)$ models (for the $O(2)$ class, bootstrap and Monte Carlo agree with each other but not with the space-shuttle superfluid-helium measurement of $\nu$, a long-standing discrepancy), and "analytic bootstrap" methods derive large-spin behavior from the lightcone limit of crossing.

## AdS/CFT and Holography

The **AdS/CFT correspondence** (Maldacena, 1997) is a conjectured exact equivalence between quantum gravity in $(d+1)$-dimensional anti-de Sitter space and a conformal field theory on its $d$-dimensional boundary. It is the best-understood realization of the **holographic principle** (’t Hooft, Susskind): black-hole entropy scales with horizon area, $S_{\text{BH}} = A/4G_N$, which suggests that the number of degrees of freedom in a gravitating region is bounded by its boundary area rather than its volume.

### The canonical example

Type IIB string theory on $AdS_5 \times S^5$ is dual to $\mathcal{N}=4$ super-Yang-Mills theory with gauge group $SU(N)$ in four dimensions. The parameters are related by

$$\frac{L^4}{\ell_s^4} = g_{\text{YM}}^2 N \equiv \lambda, \qquad \frac{L^3}{G_5} \propto N^2, \qquad g_{\text{YM}}^2 = 4\pi g_s$$

(numerical factors in the last relation are convention dependent). Classical supergravity is valid when the curvature radius $L$ is large in string units and Planck units. That means large $N$ and large ’t Hooft coupling $\lambda$, where the gauge theory is strongly coupled. The duality is therefore a **strong/weak duality**: hard strong-coupling questions in the field theory become classical gravity calculations, and quantum-gravity questions become questions about a well-defined field theory.

### The dictionary

The Gubser-Klebanov-Polyakov-Witten prescription equates the bulk partition function, with boundary values $\phi_0$ of bulk fields, to the CFT generating functional with $\phi_0$ as sources:

$$Z_{\text{bulk}}\left[\phi \to \phi_0\right] = \left\langle \exp\left(\int d^dx\;\phi_0(x)\,\mathcal{O}(x)\right)\right\rangle_{\text{CFT}}, \qquad Z_{\text{bulk}} \approx e^{-S_{\text{on-shell}}[\phi_0]}.$$

In the classical limit, CFT correlators are obtained by solving bulk field equations. A scalar of mass $m$ in $AdS_{d+1}$ is dual to an operator of dimension

$$\Delta(\Delta - d) = m^2L^2,$$

and stability requires only $m^2L^2 \ge -d^2/4$ (the Breitenlohner-Freedman bound), so moderately tachyonic masses are allowed in AdS. The brane argument for why the duality should hold is on [D-Branes, Dualities & M-Theory](string-theory/dualities-and-branes.html#maldacenas-argument).

| Boundary CFT, $d$ dimensions | Bulk gravity in AdS, $d+1$ dimensions |
|---|---|
| Conserved current $J^\mu$ | Gauge field $A_M$ |
| Stress tensor $T^{\mu\nu}$ | Metric (graviton) |
| Scalar operator of dimension $\Delta$ | Scalar field of mass $m$ |
| Thermal state | Black hole or black brane |
| Entropy of a region $A$ | Area of the minimal surface anchored on $\partial A$ |
| Energy (RG) scale | Radial coordinate |

A global symmetry of the boundary theory is a gauge symmetry in the bulk; this is one route to the expectation that quantum gravity has no exact global symmetries.

### Applications

- **Quark-gluon plasma.** Black-brane calculations give the shear viscosity to entropy density ratio $\eta/s = 1/4\pi$ (Kovtun-Son-Starinets) for any gauge theory with a two-derivative Einstein gravity dual. Values extracted from heavy-ion collisions at RHIC and the LHC are of the same order, making the QGP a nearly perfect fluid. The KSS value is not a strict lower bound, since higher-derivative bulk corrections can lower it, but it anchors the idea that strongly coupled matter has no quasiparticles.
- **Condensed matter.** Holographic models of strange metals, non-Fermi liquids, and superconductors capture transport in systems with no quasiparticle description, though no known material is literally holographic.
- **Quantum information.** Bulk locality emerges from boundary entanglement in a way formally identical to a quantum error-correcting code (Almheiri-Dong-Harlow, 2015).

The correspondence is unproven, but it has passed a very large number of quantitative checks. In $\mathcal{N}=4$ SYM, integrability computes the spectrum of operator dimensions at every value of $\lambda$ and interpolates exactly between the perturbative gauge theory and the string regime.

## Entanglement, Black Holes, and Islands

### Ryu-Takayanagi

The **Ryu-Takayanagi formula** (2006) computes the entanglement entropy of a boundary region $A$ from the area of the minimal bulk surface $\gamma_A$ anchored on $\partial A$:

$$S_A = \frac{\text{Area}(\gamma_A)}{4G_N} + \mathcal{O}(G_N^0).$$

<figure class="fig">
<svg viewBox="0 0 720 290" role="img" aria-label="Half-plane picture of AdS3. Semicircular geodesics hang into the bulk from the ends of two boundary intervals; the larger interval has the deeper geodesic.">
<defs><marker id="qf-a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="w1" x="40" y="30" width="640" height="200"/>
  <path class="s1" d="M40 230L680 230"/>
  <path class="edge dash" d="M40 212L680 212"/>
  <path class="s2" d="M190 230A170 170 0 0 1 530 230"/>
  <path class="s3" d="M300 230A60 60 0 0 1 420 230"/>
  <circle class="f2" cx="190" cy="230" r="5"/>
  <circle class="f2" cx="530" cy="230" r="5"/>
  <circle class="f3" cx="300" cy="230" r="5"/>
  <circle class="f3" cx="420" cy="230" r="5"/>
  <text x="360" y="52" text-anchor="middle">γ for the large region</text>
  <text x="360" y="162" text-anchor="middle">γ for the small region</text>
  <text x="48" y="50" class="th">bulk AdS₃</text>
  <text x="48" y="250" class="th">boundary CFT₂</text>
  <text x="672" y="206" class="t2" text-anchor="end">cutoff z = ε</text>
  <path class="edge" marker-start="url(#qf-a1)" marker-end="url(#qf-a1)" d="M194 262H526"/>
  <text x="360" y="280" class="t2" text-anchor="middle">region A, length ℓ</text>
  <path class="edge" marker-end="url(#qf-a1)" d="M620 170V60"/>
  <text x="612" y="110" class="t2" text-anchor="end">depth z</text>
  <text x="612" y="126" class="t2" text-anchor="end">(low energy)</text>
</svg>
<figcaption>Ryu–Takayanagi in AdS₃. The minimal surface for an interval is a semicircular geodesic; its regulated length gives the entropy. A larger region reaches deeper into the bulk: the radial direction records entanglement at longer wavelengths.</figcaption>
</figure>

**Worked example: one interval in a two-dimensional CFT.** In $AdS_3$, with metric $L^2(dz^2 + dx^2 - dt^2)/z^2$, the geodesic joining two boundary points a distance $\ell$ apart is the semicircle $x = \tfrac{\ell}{2}\cos\theta$, $z = \tfrac{\ell}{2}\sin\theta$. Its length, cut off at $z = \epsilon$, is

$$\text{Length} = 2L\int_{2\epsilon/\ell}^{\pi/2}\frac{d\theta}{\sin\theta} \simeq 2L\ln\frac{\ell}{\epsilon}.$$

Dividing by $4G_N$ and using the Brown-Henneaux relation $c = 3L/2G_N$ gives

$$S_A = \frac{c}{3}\ln\frac{\ell}{\epsilon},$$

which is exactly the known entanglement entropy of an interval in a CFT vacuum (Holzhey, Larsen and Wilczek, 1994; Calabrese and Cardy, 2004). A quantum calculation that needs replicas and twist operators has become the length of a semicircle.

The formula generalizes the Bekenstein-Hawking formula and implies that bulk geometry is encoded in boundary entanglement ("entanglement builds spacetime"). Quantum corrections replace the minimal surface by a **quantum extremal surface** (Engelhardt-Wall, 2014), which extremizes area plus the entropy of bulk quantum fields.

### The Page curve

Hawking's 1975 calculation implies that radiation from an evaporating black hole is thermal, so its entropy grows until the hole is gone, and a pure initial state would end as a mixed one, violating unitarity. If evaporation is unitary, the radiation entropy can never exceed the entropy of what is left of the hole. It must follow the **Page curve**: up at first, over at the Page time, then down to zero.

<figure class="fig">
<svg viewBox="0 0 720 330" role="img" aria-label="Entropy against time for an evaporating black hole. The radiation entropy in Hawking’s calculation keeps rising to 1.48 times the initial black-hole entropy; the Page curve follows it only until 54 percent of the lifetime and then follows the falling horizon entropy to zero.">
  <path class="axis" d="M80 275L640 275"/>
  <text x="72" y="279" class="t2" text-anchor="end">0</text>
  <path class="grid" d="M80 197.5L640 197.5"/>
  <text x="72" y="201.5" class="t2" text-anchor="end">0.5</text>
  <path class="grid" d="M80 120L640 120"/>
  <text x="72" y="124" class="t2" text-anchor="end">1</text>
  <path class="grid" d="M80 42.5L640 42.5"/>
  <text x="72" y="46.5" class="t2" text-anchor="end">1.5</text>
  <text x="80" y="294" class="t2" text-anchor="middle">0</text>
  <text x="220" y="294" class="t2" text-anchor="middle">0.25</text>
  <text x="360" y="294" class="t2" text-anchor="middle">0.5</text>
  <text x="500" y="294" class="t2" text-anchor="middle">0.75</text>
  <text x="640" y="294" class="t2" text-anchor="middle">1</text>
  <path class="s2 dash" d="M80 275L85.6 273.5L91.2 271.9L96.8 270.4L102.4 268.8L108 267.3L113.6 265.7L119.2 264.1L124.8 262.6L130.4 261L136 259.4L141.6 257.8L147.2 256.2L152.8 254.6L158.4 253L164 251.4L169.6 249.7L175.2 248.1L180.8 246.5L186.4 244.8L192 243.2L197.6 241.5L203.2 239.9L208.8 238.2L214.4 236.5L220 234.8L225.6 233.1L231.2 231.4L236.8 229.7L242.4 228L248 226.3L253.6 224.6L259.2 222.8L264.8 221.1L270.4 219.3L276 217.6L281.6 215.8L287.2 214L292.8 212.2L298.4 210.4L304 208.6L309.6 206.8L315.2 204.9L320.8 203.1L326.4 201.2L332 199.4L337.6 197.5L343.2 195.6L348.8 193.7L354.4 191.8L360 189.8L365.6 187.9L371.2 186L376.8 184L382.4 182L388 180L393.6 178L399.2 176L404.8 173.9L410.4 171.9L416 169.8L421.6 167.7L427.2 165.6L432.8 163.5L438.4 161.3L444 159.2L449.6 157L455.2 154.8L460.8 152.5L466.4 150.3L472 148L477.6 145.7L483.2 143.4L488.8 141L494.4 138.6L500 136.2L505.6 133.7L511.2 131.3L516.8 128.7L522.4 126.2L528 123.6L533.6 120.9L539.2 118.2L544.8 115.5L550.4 112.7L556 109.8L561.6 106.9L567.2 103.9L572.8 100.9L578.4 97.7L584 94.5L589.6 91.1L595.2 87.6L600.8 84L606.4 80.1L612 76.1L617.6 71.8L623.2 67.1L628.8 61.8L630 60.5L632.3 58.1L634.1 56L635.4 54.2L636.5 52.8L637.3 51.5L637.9 50.5L638.4 49.6L638.7 48.8L639 48.2L639.2 47.7L639.4 47.2L639.5 46.9L639.7 46.5L639.7 46.3L639.8 46.1L639.8 45.9L639.9 45.7L639.9 45.6L639.9 45.5L639.9 45.4L640 45.3L640 45.2L640 45.2L640 45.1L640 45.1L640 45.1L640 45L640 45L640 45"/>
  <path class="s3 dash" d="M80 120L85.6 121L91.2 122.1L96.8 123.1L102.4 124.2L108 125.2L113.6 126.3L119.2 127.3L124.8 128.4L130.4 129.4L136 130.5L141.6 131.6L147.2 132.7L152.8 133.7L158.4 134.8L164 135.9L169.6 137L175.2 138.1L180.8 139.2L186.4 140.3L192 141.4L197.6 142.5L203.2 143.7L208.8 144.8L214.4 145.9L220 147.1L225.6 148.2L231.2 149.3L236.8 150.5L242.4 151.6L248 152.8L253.6 154L259.2 155.1L264.8 156.3L270.4 157.5L276 158.7L281.6 159.9L287.2 161.1L292.8 162.3L298.4 163.5L304 164.7L309.6 166L315.2 167.2L320.8 168.4L326.4 169.7L332 171L337.6 172.2L343.2 173.5L348.8 174.8L354.4 176.1L360 177.4L365.6 178.7L371.2 180L376.8 181.3L382.4 182.6L388 184L393.6 185.3L399.2 186.7L404.8 188.1L410.4 189.5L416 190.9L421.6 192.3L427.2 193.7L432.8 195.1L438.4 196.6L444 198L449.6 199.5L455.2 201L460.8 202.5L466.4 204L472 205.5L477.6 207.1L483.2 208.7L488.8 210.2L494.4 211.9L500 213.5L505.6 215.1L511.2 216.8L516.8 218.5L522.4 220.2L528 222L533.6 223.8L539.2 225.6L544.8 227.4L550.4 229.3L556 231.2L561.6 233.2L567.2 235.2L572.8 237.3L578.4 239.4L584 241.6L589.6 243.9L595.2 246.2L600.8 248.7L606.4 251.2L612 254L617.6 256.9L623.2 260L628.8 263.6L630 264.4L632.3 266.1L634.1 267.5L635.4 268.7L636.5 269.7L637.3 270.5L637.9 271.2L638.4 271.8L638.7 272.3L639 272.8L639.2 273.1L639.4 273.4L639.5 273.7L639.7 273.9L639.7 274.1L639.8 274.2L639.8 274.3L639.9 274.4L639.9 274.5L639.9 274.6L639.9 274.7L640 274.7L640 274.8L640 274.8L640 274.8L640 274.9L640 274.9L640 274.9L640 274.9L640 274.9"/>
  <path class="s1" d="M80 275L85.6 273.5L91.2 271.9L96.8 270.4L102.4 268.8L108 267.3L113.6 265.7L119.2 264.1L124.8 262.6L130.4 261L136 259.4L141.6 257.8L147.2 256.2L152.8 254.6L158.4 253L164 251.4L169.6 249.7L175.2 248.1L180.8 246.5L186.4 244.8L192 243.2L197.6 241.5L203.2 239.9L208.8 238.2L214.4 236.5L220 234.8L225.6 233.1L231.2 231.4L236.8 229.7L242.4 228L248 226.3L253.6 224.6L259.2 222.8L264.8 221.1L270.4 219.3L276 217.6L281.6 215.8L287.2 214L292.8 212.2L298.4 210.4L304 208.6L309.6 206.8L315.2 204.9L320.8 203.1L326.4 201.2L332 199.4L337.6 197.5L343.2 195.6L348.8 193.7L354.4 191.8L360 189.8L365.6 187.9L371.2 186L376.8 184L381.3 182.4L382.4 182.6L388 184L393.6 185.3L399.2 186.7L404.8 188.1L410.4 189.5L416 190.9L421.6 192.3L427.2 193.7L432.8 195.1L438.4 196.6L444 198L449.6 199.5L455.2 201L460.8 202.5L466.4 204L472 205.5L477.6 207.1L483.2 208.7L488.8 210.2L494.4 211.9L500 213.5L505.6 215.1L511.2 216.8L516.8 218.5L522.4 220.2L528 222L533.6 223.8L539.2 225.6L544.8 227.4L550.4 229.3L556 231.2L561.6 233.2L567.2 235.2L572.8 237.3L578.4 239.4L584 241.6L589.6 243.9L595.2 246.2L600.8 248.7L606.4 251.2L612 254L617.6 256.9L623.2 260L628.8 263.6L630 264.4L632.3 266.1L634.1 267.5L635.4 268.7L636.5 269.7L637.3 270.5L637.9 271.2L638.4 271.8L638.7 272.3L639 272.8L639.2 273.1L639.4 273.4L639.5 273.7L639.7 273.9L639.7 274.1L639.8 274.2L639.8 274.3L639.9 274.4L639.9 274.5L639.9 274.6L639.9 274.7L640 274.7L640 274.8L640 274.8L640 274.8L640 274.9L640 274.9L640 274.9L640 274.9L640 274.9"/>
  <path class="edge dash" d="M381.3 182.4L381.3 275"/>
  <circle class="f1" cx="381.3" cy="182.4" r="5"/>
  <text x="389.3" y="262.6" class="t2">Page time, 0.54</text>
  <text x="472" y="101.4" text-anchor="end">Hawking: thermal radiation</text>
  <text x="91.2" y="107.6">black-hole entropy A/4G</text>
  <text x="427.2" y="231.6" class="th">Page curve</text>
  <text x="360" y="316" text-anchor="middle">time / evaporation time</text>
  <text x="80" y="20" class="t2">entropy / initial black-hole entropy</text>
</svg>
<figcaption>Computed for a Schwarzschild black hole emitting photons and gravitons, whose radiation carries 1.48 units of entropy for each unit the horizon loses (Page, 2013). The curves cross at 54% of the lifetime, when 60% of the horizon entropy remains. Unitarity requires the lower of the two.</figcaption>
</figure>

The conflict therefore starts at the Page time, when the hole is still large and curvature at the horizon is still weak, and not only in the last Planckian moments where unknown physics could be blamed.

In 2019 Penington and, independently, Almheiri, Engelhardt, Marolf and Maxfield derived the Page curve within semiclassical gravity. The entropy of radiation $R$ is computed by the **island formula**

$$S(R) = \min_I\,\operatorname{ext}_I\left[\frac{\text{Area}(\partial I)}{4G_N} + S_{\text{matter}}(R \cup I)\right],$$

where after the Page time the extremum includes an **island** $I$ inside the black hole that is counted as part of the radiation. The formula follows from the gravitational path integral via **replica wormholes**, saddle points connecting copies of the geometry. The result shows how semiclassical gravity "knows" about unitarity, although the detailed microscopic mechanism of information transfer, and the extension beyond AdS and to realistic black holes, remain open.

## Anomalies

A **quantum anomaly** is a classical symmetry broken by quantization. In the path integral, the action is invariant but the fermion measure is not. The physical mechanism is easiest to see in one space dimension.

<figure class="fig">
<svg viewBox="0 0 720 285" role="img" aria-label="Energy levels of right- and left-moving massless fermions in one space dimension before and after an electric pulse. Two right-moving levels above zero become filled and two left-moving levels below zero become empty.">
<defs><marker id="qf-a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <path class="axis" d="M60 140L320 140"/>
  <path class="axis" d="M190 40L190 245"/>
  <path class="s1" d="M100 230L280 50"/>
  <path class="s2" d="M100 50L280 230"/>
  <circle class="f1" cx="109" cy="221" r="5"/>
  <circle class="box" cx="109" cy="59" r="5"/>
  <circle class="f1" cx="127" cy="203" r="5"/>
  <circle class="box" cx="127" cy="77" r="5"/>
  <circle class="f1" cx="145" cy="185" r="5"/>
  <circle class="box" cx="145" cy="95" r="5"/>
  <circle class="f1" cx="163" cy="167" r="5"/>
  <circle class="box" cx="163" cy="113" r="5"/>
  <circle class="f1" cx="181" cy="149" r="5"/>
  <circle class="box" cx="181" cy="131" r="5"/>
  <circle class="box" cx="199" cy="131" r="5"/>
  <circle class="f2" cx="199" cy="149" r="5"/>
  <circle class="box" cx="217" cy="113" r="5"/>
  <circle class="f2" cx="217" cy="167" r="5"/>
  <circle class="box" cx="235" cy="95" r="5"/>
  <circle class="f2" cx="235" cy="185" r="5"/>
  <circle class="box" cx="253" cy="77" r="5"/>
  <circle class="f2" cx="253" cy="203" r="5"/>
  <circle class="box" cx="271" cy="59" r="5"/>
  <circle class="f2" cx="271" cy="221" r="5"/>
  <text x="190" y="30" class="t2" text-anchor="middle">energy</text>
  <text x="324" y="132" class="ti" text-anchor="middle">p</text>
  <text x="190" y="272" class="th" text-anchor="middle">vacuum</text>
  <path class="axis" d="M400 140L660 140"/>
  <path class="axis" d="M530 40L530 245"/>
  <path class="s1" d="M440 230L620 50"/>
  <path class="s2" d="M440 50L620 230"/>
  <circle class="f1" cx="449" cy="221" r="5"/>
  <circle class="box" cx="449" cy="59" r="5"/>
  <circle class="f1" cx="467" cy="203" r="5"/>
  <circle class="box" cx="467" cy="77" r="5"/>
  <circle class="f1" cx="485" cy="185" r="5"/>
  <circle class="box" cx="485" cy="95" r="5"/>
  <circle class="f1" cx="503" cy="167" r="5"/>
  <circle class="box" cx="503" cy="113" r="5"/>
  <circle class="f1" cx="521" cy="149" r="5"/>
  <circle class="box" cx="521" cy="131" r="5"/>
  <circle class="f1" cx="539" cy="131" r="5"/>
  <circle class="box" cx="539" cy="149" r="5"/>
  <circle class="f1" cx="557" cy="113" r="5"/>
  <circle class="box" cx="557" cy="167" r="5"/>
  <circle class="box" cx="575" cy="95" r="5"/>
  <circle class="f2" cx="575" cy="185" r="5"/>
  <circle class="box" cx="593" cy="77" r="5"/>
  <circle class="f2" cx="593" cy="203" r="5"/>
  <circle class="box" cx="611" cy="59" r="5"/>
  <circle class="f2" cx="611" cy="221" r="5"/>
  <text x="530" y="30" class="t2" text-anchor="middle">energy</text>
  <text x="664" y="132" class="ti" text-anchor="middle">p</text>
  <text x="530" y="272" class="th" text-anchor="middle">after a pulse of electric field</text>
  <path class="edge" marker-end="url(#qf-a2)" d="M335 140H385"/>
  <text x="360" y="128" class="ti" text-anchor="middle">eE</text>
  <text x="620" y="88" class="t2">2 extra</text>
  <text x="620" y="103" class="t2">right-movers</text>
  <text x="592" y="170" class="t2">2 empty</text>
  <text x="592" y="185" class="t2">left-moving levels</text>
</svg>
<figcaption>The chiral anomaly in 1+1 dimensions. An electric field pushes every momentum the same way, along each branch. Filled levels of the right-moving branch (blue) emerge from the sea while left-moving levels (orange) sink into it. Total charge is unchanged, but right minus left has grown by four: no level was created, the bottomless sea supplied them.</figcaption>
</figure>

On a circle of length $\mathcal{L}$ the momentum levels are $2\pi/\mathcal{L}$ apart and each moves at rate $dp/dt = eE$, so right-movers appear at rate $eE\mathcal{L}/2\pi$ and left-movers vanish at the same rate. The axial charge density therefore grows as $\partial_\mu j^\mu_5 = eE/\pi$. In 3+1 dimensions, a magnetic field $B$ provides $eB/2\pi$ such one-dimensional channels per unit area (the lowest Landau level), which gives $\partial_\mu j_5^\mu = e^2 \mathbf{E}\cdot\mathbf{B}/2\pi^2$: the full chiral anomaly. Whether an anomaly is harmless or fatal depends on whether the symmetry is global or gauged.

| Type | Symmetry | Consequence |
|------|----------|-------------|
| Chiral (ABJ) anomaly | Global axial $U(1)$ | Physical: fixes $\pi^0 \to \gamma\gamma$; explains why $\eta'$ is heavy (via QCD instantons) |
| Gauge anomaly | Local gauge symmetry | Fatal: must cancel, constraining the fermion content |
| Mixed gauge-gravitational | Gauge $\times$ diffeomorphisms | Requires $\sum Y = 0$ in the Standard Model |
| Global (Witten) $SU(2)$ anomaly | Large gauge transformations | Requires an even number of $SU(2)$ doublets |
| ’t Hooft anomaly | Global symmetry, obstruction to gauging | Matched between UV and IR; constrains phases |
| Trace (conformal) anomaly | Scale invariance | Running couplings; $a$- and $c$-theorems |

### The chiral anomaly

For a massless Dirac fermion of charge $e$, the axial current $j^\mu_5 = \bar\psi\gamma^\mu\gamma^5\psi$ is conserved classically but not quantum mechanically. The triangle diagram with one axial and two vector vertices gives

$$\partial_\mu j^\mu_5 = \frac{e^2}{16\pi^2}\,\epsilon^{\mu\nu\rho\sigma}F_{\mu\nu}F_{\rho\sigma}$$

(the overall sign depends on the convention for $\epsilon^{0123}$; in magnitude this is the $e^2\,\mathbf{E}\cdot\mathbf{B}/2\pi^2$ found above). The **Adler-Bardeen theorem** states that this one-loop coefficient receives no higher-order corrections. Fujikawa showed that the anomaly is the Jacobian of the path-integral measure under a chiral rotation, and the Atiyah-Singer index theorem identifies the integrated anomaly with the difference of left- and right-handed zero modes.

The anomaly predicts the neutral-pion decay rate:

$$\Gamma(\pi^0 \to \gamma\gamma) = \left(\frac{N_c}{3}\right)^2\frac{\alpha^2 m_\pi^3}{64\pi^3 f_\pi^2} \approx 7.75\ \text{eV},$$

with $f_\pi \approx 92.3$ MeV, in agreement with the PrimEx measurement (about 7.8 eV). The factor $N_c^2$ makes this one of the classic confirmations that quarks come in three colors.

### Gauge anomaly cancellation

If an anomalous current is coupled to a gauge field, gauge invariance fails, and with it the decoupling of unphysical polarizations: the theory loses unitarity. The condition for cancellation is

$$\sum_{\text{left-handed Weyl fermions}} \operatorname{Tr}\left[T^a\left\{T^b, T^c\right\}\right] = 0$$

for every combination of gauge generators. In the Standard Model the cancellation works generation by generation and only when quarks and leptons are combined, with the color factor 3 (see the [explicit check](gauge-and-standard-model.html#anomaly-cancellation)). In string theory, the Green-Schwarz mechanism, in which the variation of a two-form field cancels part of the fermion anomaly, singled out the gauge groups $SO(32)$ and $E_8 \times E_8$ in 1984 and started the first superstring revolution.

### ’t Hooft anomaly matching and anomaly inflow

A global symmetry whose anomaly would obstruct coupling it to a background gauge field has a **’t Hooft anomaly**. Because the anomaly is invariant under renormalization-group flow, it must be reproduced by the low-energy degrees of freedom:

$$\mathcal{A}_{\text{UV}} = \mathcal{A}_{\text{IR}}.$$

An anomalous symmetry therefore cannot flow to a trivially gapped phase; the IR must contain massless particles, a spontaneously broken symmetry, or a topological order. In QCD, matching the anomalies of the chiral flavor symmetry is satisfied by massless pions (spontaneous chiral symmetry breaking) and rules out massless composite baryons in many cases.

The modern understanding is **anomaly inflow**: a $d$-dimensional anomaly is the boundary of a $(d+1)$-dimensional invertible topological field theory, whose gauge variation cancels the boundary's. The surface states of topological insulators and the chiral edge modes of the quantum Hall effect are condensed-matter realizations; the classification of such bulk theories (by cobordism) is now a systematic tool for classifying anomalies.

## Generalized Symmetries

Since Gaiotto, Kapustin, Seiberg and Willett (2014), the notion of global symmetry has been broadened in two directions, and the resulting framework has become one of the most active areas of the field.

**Higher-form symmetries.** An ordinary symmetry acts on local operators and is implemented by a topological operator on a codimension-1 surface. A **$p$-form symmetry** acts on $p$-dimensional extended operators (lines, surfaces) and is implemented on codimension-$(p+1)$ surfaces. Pure $SU(N)$ Yang-Mills theory has a $\mathbb{Z}_N$ 1-form "center" symmetry acting on Wilson lines. Confinement, the area law for Wilson loops, is precisely the statement that this 1-form symmetry is unbroken, turning a notoriously hard dynamical question into a symmetry-breaking question with an order parameter. Free Maxwell theory has electric and magnetic $U(1)$ 1-form symmetries, and the photon is a Goldstone boson of their spontaneous breaking.

**Non-invertible symmetries.** Topological operators need not have inverses; their fusion can produce a sum of operators rather than a single one. The Kramers-Wannier duality defect of the critical Ising model is the classic 2D example. In 2022, Choi, Lam and Shao and, independently, Córdova and Ohmori showed that the ABJ-anomalous axial symmetry of QED is not simply broken but survives, for rational rotation angles, as a non-invertible symmetry. The $\pi^0 \to \gamma\gamma$ coupling can then be derived as a consequence of a symmetry rather than of its absence.

These symmetries also have anomalies and can be organized by a **symmetry TFT** in one higher dimension, the same structure that underlies anomaly inflow. Applications range from constraining QCD-like phase diagrams to classifying gapped phases of lattice models.

## Connections to Quantum Gravity

### Gravity as an effective field theory

General relativity is non-renormalizable, but as an **effective field theory** it is predictive below the Planck scale $M_{\text{Pl}} \approx 1.2\times 10^{19}$ GeV. The action is an expansion in curvature,

$$S = \int d^4x\,\sqrt{-g}\left(\frac{R}{16\pi G} + c_1R^2 + c_2R_{\mu\nu}R^{\mu\nu} + \cdots\right),$$

with higher terms suppressed by powers of $E/M_{\text{Pl}}$. Long-distance quantum effects come from massless loops and are independent of the unknown coefficients. The one-loop correction to the potential between two masses (Bjerrum-Bohr, Donoghue and Holstein, 2003) is

$$V(r) = -\frac{Gm_1m_2}{r}\left[1 + 3\,\frac{G(m_1 + m_2)}{rc^2} + \frac{41}{10\pi}\,\frac{G\hbar}{r^2c^3} + \cdots\right],$$

where the second term is a classical post-Newtonian correction and the third is a genuine quantum prediction, unobservably small: at $r = 1$ fm it is a correction of order $10^{-40}$ (the numerical coefficients depend on how the potential is defined). The EFT framing locates the real problem: gravity needs a **UV completion** near $M_{\text{Pl}}$.

### Candidate completions and constraints

| Approach | Idea | Status |
|----------|------|--------|
| [String theory](string-theory/) | Gravity from closed strings; finite perturbation theory | The most developed; realizes AdS/CFT; landscape of vacua |
| Asymptotic safety (Weinberg, 1979) | Couplings flow to an interacting UV fixed point with finitely many relevant directions | Functional-RG evidence for a fixed point; not established in the full theory |
| Holography | Quantum gravity defined by a dual non-gravitational theory | Precise in AdS; de Sitter and flat-space versions under construction |
| [Loop quantum gravity and others](relativity/quantum-gravity.html) | Non-perturbative quantization of geometry | Separate program; see the relativity pages |

The **swampland program** asks the converse question: which low-energy EFTs can be coupled consistently to quantum gravity? Conjectured criteria include the absence of exact global symmetries and the **weak gravity conjecture** (Arkani-Hamed, Motl, Nicolis and Vafa, 2006), which requires a state with charge-to-mass ratio at least that of an extremal black hole: gravity must be the weakest force. The [Swampland section](string-theory/frontiers-and-formalism.html#the-swampland-program) of the string pages compares the conjectures and their evidence. Some criteria are well supported by black-hole arguments and holography; others, especially those about de Sitter vacua, remain contested. Positivity bounds from unitarity and causality of amplitudes (the "EFT-hedron") give rigorous constraints on the coefficients $c_i$ above.

### Flat-space and celestial holography

Since our universe is not anti-de Sitter, holography for asymptotically flat spacetime is a major goal. Soft theorems for gravitons and photons, gravitational and electromagnetic **memory effects**, and infinite-dimensional **asymptotic symmetries** at null infinity (BMS symmetry) are three faces of one structure, Strominger's "infrared triangle". **Celestial holography** rewrites four-dimensional scattering amplitudes as correlators of a two-dimensional theory on the celestial sphere, where these symmetries act as conformal currents. Whether this yields a complete dual description is an open question.

## See also

- [Gauge Theories & the Standard Model](gauge-and-standard-model.html): the gauge theories whose amplitudes and anomalies are studied here.
- [Renormalization & the RG](renormalization.html): fixed points, effective field theory and running couplings.
- [D-Branes, Dualities & M-Theory](string-theory/dualities-and-branes.html): the brane construction behind AdS/CFT.
- [Black Holes](relativity/black-holes.html): Hawking radiation and horizon thermodynamics.
- [Phase Transitions](statistical-mechanics/phase-transitions-and-advanced.html): the critical phenomena that conformal field theory describes.
