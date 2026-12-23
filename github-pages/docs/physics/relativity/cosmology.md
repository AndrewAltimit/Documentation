---
layout: docs
title: "Relativity: Relativistic Cosmology"
description: "How general relativity turns the contents of the universe into its expansion history, and where the standard model stands in December 2026."
permalink: /docs/physics/relativity/cosmology.html
---

Tell general relativity what the universe contains and it tells you how the universe expands. That works because, on scales above roughly 100 Mpc, matter is spread evenly in every direction. The ten field equations then collapse to two ordinary differential equations for one function of time, the **scale factor** $a(t)$.

The lab below solves them for any mixture of matter and cosmological constant. The rest of the page derives the equations, builds distances and horizons from them, follows the thermal history, and sets out the standard **$\Lambda$CDM** model with its two open disputes: the Hubble tension and the hints of evolving dark energy. It assumes [General Relativity](general-relativity.html) and, for the derivations, [Tensor Formalism](tensor-formalism.html).

{% include lab.html id="cosmology" title="Build a universe" caption="Left: size of the universe against time, from integrating the Friedmann equation both ways from today. Right: drag anywhere in the plane of matter density and cosmological constant. Every curve has the same slope today, because $H_0$ is what we measure; the contents decide what came before and what comes after. Matter only gives an age of 9.7 billion years, less than the oldest stars, which is why a cosmological constant was suspected before 1998. The solid diagonal is flat space. On the dashed line the expansion is neither speeding up nor slowing down today." %}

**Conventions.** $c = 1$ unless restored for clarity; $G$ is kept explicit. Signature $(-,+,+,+)$. The scale factor is normalized to $a(t_0) = 1$ today, and a subscript $0$ denotes a present-day value. The **Hubble parameter** is $H \equiv \dot a/a$; density parameters are $\Omega_i \equiv \rho_i/\rho_{\rm crit}$ with $\rho_{\rm crit} = 3H^2/8\pi G$. Overdots are derivatives with respect to cosmic time $t$. It is common to write $H_0 = 100\,h\ \text{km s}^{-1}\text{Mpc}^{-1}$.

## The Cosmological Principle

Two lines of evidence support large-scale homogeneity and isotropy:

- **Isotropy.** After removing the dipole caused by our own motion ($\approx 370$ km/s), the cosmic microwave background (CMB) has the same temperature, $2.7255$ K, in every direction to about one part in $10^5$. Radio-source and galaxy counts are likewise isotropic on large scales.
- **Homogeneity.** Isotropy about *every* point (the Copernican assumption that we are not specially placed) implies homogeneity. Galaxy redshift surveys (2dF, SDSS, DESI) show directly that counts in spheres approach uniformity above about 100 Mpc.

Mathematically, the spatial slices of constant cosmic time are **maximally symmetric** three-spaces. Such spaces have constant curvature, and up to scale there are exactly three: the 3-sphere (positive curvature), Euclidean space (zero), and hyperbolic space (negative).

## The FLRW Metric

The **Friedmann–Lemaître–Robertson–Walker** (FLRW) metric is the most general homogeneous, isotropic spacetime:

$$ds^2 = -dt^2 + a(t)^2\left[\frac{dr^2}{1-kr^2} + r^2\left(d\theta^2 + \sin^2\theta\, d\phi^2\right)\right]$$

- $t$ is **cosmic time**, the proper time of **comoving** observers (those at fixed $r,\theta,\phi$, who see an isotropic CMB).
- $a(t)$ is the dimensionless **scale factor**: all proper distances between comoving points scale in proportion to $a$.
- $k \in \{-1, 0, +1\}$ sets the spatial geometry (in this form $r$ is dimensionless and $a$ carries the curvature radius; with $a(t_0) = 1$, as on the rest of this page, $r$ is a length and $k$ stands for $k/R_0^2$, where $R_0$ is today's curvature radius):

| $k$ | Geometry | Spatial volume | Triangle angles sum to | Fate if matter-only |
|-----|----------|----------------|------------------------|---------------------|
| $+1$ | Closed (3-sphere) | finite | $> 180^\circ$ | recollapse |
| $0$ | Flat | infinite | $180^\circ$ | expands forever, $\dot a \to 0$ |
| $-1$ | Open (hyperbolic) | infinite | $< 180^\circ$ | expands forever |

With $\Lambda > 0$ the link between geometry and fate is broken: even a closed universe can expand forever.

Substituting $d\chi = dr/\sqrt{1-kr^2}$ gives the equivalent form

$$ds^2 = -dt^2 + a(t)^2\left[d\chi^2 + S_k(\chi)^2\, d\Omega^2\right], \qquad S_k(\chi) = \begin{cases} \sin\chi & k=+1 \\ \chi & k=0 \\ \sinh\chi & k=-1 \end{cases}$$

where $\chi$ is the **comoving radial distance** and $d\Omega^2 = d\theta^2 + \sin^2\theta\,d\phi^2$.

### Hubble's law

A comoving galaxy at coordinate $\chi$ has **proper distance** $d(t) = a(t)\chi$. Differentiating,

$$\dot d = \dot a\,\chi = H(t)\,d$$

which is **Hubble's law** (Lemaître 1927, Hubble 1929). Comoving galaxies are at rest with respect to the CMB; what grows is the proper distance between them. That growth is not limited by $c$. Galaxies beyond the **Hubble radius** $c/H$ recede faster than light without violating relativity, since no signal is carried.

### Cosmological redshift

Following a radial null geodesic, successive wave crests emitted at $t_e$ arrive stretched by the ratio of scale factors:

$$1 + z \equiv \frac{\lambda_0}{\lambda_e} = \frac{a(t_0)}{a(t_e)} = \frac{1}{a(t_e)}$$

Redshift is therefore a direct, model-independent measure of the size of the universe at emission: light from $z = 6$ left when distances were $1/7$ of today's. Only the *conversion* of redshift into time or distance requires a model for $a(t)$. Supernova light curves at $z = 1$ also run half as fast as nearby ones, as the same stretching requires.

## The Friedmann Equations

Homogeneity and isotropy force the stress–energy tensor to be that of a **perfect fluid** at rest in comoving coordinates, $T^\mu{}_\nu = \mathrm{diag}(-\rho, p, p, p)$. Substituting the FLRW metric into $G_{\mu\nu} + \Lambda g_{\mu\nu} = 8\pi G\,T_{\mu\nu}$, the $tt$ and $ii$ components give the two **Friedmann equations**:

$$H^2 = \left(\frac{\dot{a}}{a}\right)^2 = \frac{8\pi G}{3}\rho - \frac{k}{a^2} + \frac{\Lambda}{3}$$

$$\frac{\ddot{a}}{a} = -\frac{4\pi G}{3}\left(\rho + 3p\right) + \frac{\Lambda}{3}$$

The first is a constraint relating the expansion rate to the energy content and curvature; the second is the **acceleration equation**. Pressure appears in the source: any component with $\rho + 3p > 0$ decelerates the expansion, so acceleration requires either $\Lambda > 0$ or a component with $p < -\rho/3$.

The first equation has a Newtonian reading. A shell of radius $R = a\chi$ around a uniform sphere of density $\rho$ has energy per unit mass $\tfrac{1}{2}\dot R^2 - \tfrac{4\pi G}{3}\rho R^2 = \text{const}$; dividing by $R^2/2$ reproduces the Friedmann equation with $-k$ playing the role of the total energy. GR is needed for the pressure term, for the meaning of $k$ as spatial curvature, and to justify the argument in an infinite universe.

### The continuity equation and equations of state

Energy–momentum conservation, $\nabla_\mu T^{\mu\nu} = 0$ (which also follows from combining the two Friedmann equations), gives

$$\dot{\rho} + 3H\left(\rho + p\right) = 0$$

the first law of thermodynamics $d(\rho V) = -p\,dV$ for a comoving volume $V \propto a^3$. For an equation of state $p = w\rho$ with constant $w$,

$$\rho \propto a^{-3(1+w)}$$

| Component | $w$ | $\rho(a)$ | Reason |
|-----------|-----|-----------|--------|
| **Radiation** (photons, relativistic neutrinos) | $1/3$ | $\propto a^{-4}$ | Number density dilutes as $a^{-3}$; each quantum's energy redshifts as $a^{-1}$ |
| **Matter** (cold dark matter, baryons) | $0$ | $\propto a^{-3}$ | Pressureless; dilutes with volume |
| **Curvature** (effective) | $-1/3$ | $\propto a^{-2}$ | The $-k/a^2$ term |
| **Cosmological constant** | $-1$ | constant | Vacuum energy density does not dilute |

For a flat universe dominated by one component with $w > -1$, the Friedmann equation integrates to a power law:

$$a(t) \propto t^{\frac{2}{3(1+w)}} \quad\Longrightarrow\quad a \propto t^{1/2} \ \text{(radiation)}, \qquad a \propto t^{2/3} \ \text{(matter)}$$

while $w = -1$ gives $a \propto e^{Ht}$ with constant $H$.

### Critical density and the cosmic sum rule

For $k = \Lambda = 0$ the density that makes space exactly flat is the **critical density**

$$\rho_{\rm crit} = \frac{3H^2}{8\pi G}, \qquad \rho_{\rm crit,0} \approx 1.88\times10^{-26}\,h^2\ \text{kg m}^{-3} \approx 8.5\times10^{-27}\ \text{kg m}^{-3}$$

for $h \approx 0.67$, about five hydrogen atoms per cubic metre. Dividing the first Friedmann equation by $H^2$ and defining $\Omega_k \equiv -k/(aH)^2$ and $\Omega_\Lambda \equiv \Lambda/(3H^2)$ gives the **sum rule**

$$\Omega_m + \Omega_r + \Omega_\Lambda + \Omega_k = 1$$

The **deceleration parameter** $q \equiv -\ddot a a/\dot a^2$ follows from the acceleration equation; for matter plus $\Lambda$, $q_0 = \tfrac{1}{2}\Omega_{m,0} - \Omega_{\Lambda,0} \approx -0.53$, so the expansion is accelerating today.

## The Cosmological Constant and de Sitter Space

Einstein introduced $\Lambda$ in 1917 to allow a static universe (which turned out to be unstable) and abandoned it after the discovery of expansion. It returned in 1998, when two teams using type Ia supernovae as standard candles (Riess et al.; Perlmutter et al.) found that the expansion is accelerating (2011 Nobel Prize).

### $\Lambda$ as vacuum energy

A cosmological constant is equivalent to a perfect fluid with

$$\rho_\Lambda = \frac{\Lambda}{8\pi G}, \qquad p_\Lambda = -\rho_\Lambda \quad (w = -1)$$

Because it does not dilute, it inevitably dominates at late times. Then $H \to \sqrt{\Lambda/3}$ and $a \propto e^{Ht}$: an exponentially expanding, increasingly empty **de Sitter** universe is the late-time limit of $\Lambda$CDM.

### de Sitter and anti-de Sitter space

The maximally symmetric vacuum solutions with $\Lambda \neq 0$ are de Sitter ($\Lambda > 0$) and anti-de Sitter ($\Lambda < 0$). In static coordinates, with curvature radius $\alpha = \sqrt{3/\lvert\Lambda\rvert}$:

$$ds^2 = -\left(1-\frac{r^2}{\alpha^2}\right)dt^2 + \left(1-\frac{r^2}{\alpha^2}\right)^{-1}dr^2 + r^2\, d\Omega^2 \qquad \text{(de Sitter)}$$

$$ds^2 = -\left(1+\frac{r^2}{\alpha^2}\right)dt^2 + \left(1+\frac{r^2}{\alpha^2}\right)^{-1}dr^2 + r^2\, d\Omega^2 \qquad \text{(anti-de Sitter)}$$

In de Sitter space $r = \alpha$ is a **cosmological horizon** for an observer at $r = 0$. It radiates at the Gibbons–Hawking temperature $T = \hbar H/2\pi k_B$, the cosmological analogue of [Hawking radiation](black-holes.html#hawking-temperature); for our universe's asymptotic $H$ this is about $10^{-30}$ K. Anti-de Sitter space has no cosmological horizon and a timelike conformal boundary; it is the arena of the AdS/CFT correspondence (see [Quantum Gravity](quantum-gravity.html#adscft-holography-made-exact) and [String Theory](../string-theory/)).

### The cosmological constant problem

Quantum field theory predicts a vacuum energy from zero-point fluctuations. Cut off at the Planck scale, the estimate exceeds the observed $\rho_\Lambda \approx 6\times10^{-27}\ \text{kg m}^{-3}$ by about 120 orders of magnitude; even a cutoff at the electroweak scale overshoots by about 55. Why the observed value is small but nonzero, and why it becomes dominant just as observers appear (the *coincidence problem*), is unexplained. Proposed directions include dynamical dark energy (quintessence), anthropic selection in a landscape of vacua, and modified gravity.

## Expansion History

Using $\rho_i \propto a^{-3(1+w_i)}$ and $a = 1/(1+z)$, the first Friedmann equation becomes

$$H(z)^2 = H_0^2\left[\Omega_{r,0}(1+z)^4 + \Omega_{m,0}(1+z)^3 + \Omega_{k,0}(1+z)^2 + \Omega_{\Lambda,0}\right] \equiv H_0^2\,E(z)^2$$

Each term scales differently with $z$, so the universe passes through successive epochs dominated by one component.

<figure class="fig">
<svg viewBox="0 0 720 338" role="img" aria-label="Log-log plot of energy density against scale factor for radiation, matter and the cosmological constant">
  <path class="grid" d="M70 40L70 290"/>
  <text class="t2" x="70" y="308" text-anchor="middle">10⁻⁶</text>
  <path class="grid" d="M154.3 40L154.3 290"/>
  <text class="t2" x="154.3" y="308" text-anchor="middle">10⁻⁵</text>
  <path class="grid" d="M238.6 40L238.6 290"/>
  <text class="t2" x="238.6" y="308" text-anchor="middle">10⁻⁴</text>
  <path class="grid" d="M322.9 40L322.9 290"/>
  <text class="t2" x="322.9" y="308" text-anchor="middle">10⁻³</text>
  <path class="grid" d="M407.1 40L407.1 290"/>
  <text class="t2" x="407.1" y="308" text-anchor="middle">10⁻²</text>
  <path class="grid" d="M491.4 40L491.4 290"/>
  <text class="t2" x="491.4" y="308" text-anchor="middle">10⁻¹</text>
  <path class="grid" d="M575.7 40L575.7 290"/>
  <text class="t2" x="575.7" y="308" text-anchor="middle">1</text>
  <path class="grid" d="M660 40L660 290"/>
  <text class="t2" x="660" y="308" text-anchor="middle">10</text>
  <path class="grid" d="M70 263.2L660 263.2"/>
  <text class="t2" x="63" y="267.2" text-anchor="end">1</text>
  <path class="grid" d="M70 209.6L660 209.6"/>
  <text class="t2" x="63" y="213.6" text-anchor="end">10⁶</text>
  <path class="grid" d="M70 156.1L660 156.1"/>
  <text class="t2" x="63" y="160.1" text-anchor="end">10¹²</text>
  <path class="grid" d="M70 102.5L660 102.5"/>
  <text class="t2" x="63" y="106.5" text-anchor="end">10¹⁸</text>
  <path class="grid" d="M70 48.9L660 48.9"/>
  <text class="t2" x="63" y="52.9" text-anchor="end">10²⁴</text>
  <path class="axis" d="M70 40V290H660"/>
  <path class="s2" d="M70 85.1L553.7 290"/>
  <path class="s1" d="M70 107L645.9 290"/>
  <path class="s8" d="M70 264.7L660 264.7"/>
  <path class="edge dash" d="M277 40L277 290"/>
  <path class="edge dash" d="M566.2 40L566.2 290"/>
  <path class="edge dash" d="M319.7 169.5L319.7 290"/>
  <text class="t2" x="277" y="34" text-anchor="middle">z ≈ 3500</text>
  <text class="t2" x="566.2" y="34" text-anchor="middle">z ≈ 0.3</text>
  <text class="t2" x="325.7" y="165">CMB released, z ≈ 1090</text>
  <path class="edge" d="M575.7 236.4L575.7 290"/>
  <text class="t2" x="580.7" y="232.9">today</text>
  <text x="103.7" y="79.3">radiation ∝ a⁻⁴</text>
  <text x="86.9" y="150.7">matter ∝ a⁻³</text>
  <text x="86.9" y="255.2">cosmological constant</text>
  <text x="365" y="328" text-anchor="middle">scale factor a</text>
  <text class="t2" x="70" y="16">density (units of today’s critical density)</text>
</svg>
<figcaption>Energy densities for $\Omega_{r,0} = 9\times10^{-5}$, $\Omega_{m,0} = 0.315$, $\Omega_{\Lambda,0} = 0.685$. Because the slopes are $-4$, $-3$ and $0$, each component gets one turn at being the largest. We live close to the second crossing on a scale that spans 27 decades in density.</figcaption>
</figure>

| Epoch | Redshift range | $a(t)$ | Notes |
|-------|----------------|--------|-------|
| Radiation-dominated | $z \gtrsim 3400$ ($t \lesssim 50{,}000$ yr) | $\propto t^{1/2}$ | Nucleosynthesis at $t \sim 1$–$20$ min |
| Matter-dominated | $3400 \gtrsim z \gtrsim 0.3$ | $\propto t^{2/3}$ | CMB released at $z \approx 1090$; structure grows |
| $\Lambda$-dominated | $z \lesssim 0.3$ (last $\sim 3.5$ Gyr) | $\to e^{Ht}$ | Structure growth stalls |

The expansion began **accelerating** somewhat earlier than $\Lambda$ became dominant: $\ddot a > 0$ once $\rho_\Lambda > \tfrac{1}{2}\rho_m$, which happened at $z \approx 0.63$, about 6 Gyr ago.

### The age of the universe

Integrating $dt = da/(aH)$:

$$t_0 = \int_0^1 \frac{da}{a\,H(a)} = \frac{1}{H_0}\int_0^\infty \frac{dz}{(1+z)\,E(z)}$$

For matter alone the integral is $\tfrac{2}{3}H_0^{-1} = 9.7$ Gyr. For flat matter plus $\Lambda$ it is

$$t_0 = \frac{2}{3H_0\sqrt{\Omega_\Lambda}}\,\sinh^{-1}\sqrt{\frac{\Omega_\Lambda}{\Omega_m}} = \frac{2 \times 14.51\ \text{Gyr}}{3 \times 0.828}\,\sinh^{-1}(1.475) = 13.8\ \text{Gyr}$$

with $\Omega_m = 0.315$ and $H_0 = 67.4$. For the full Planck $\Lambda$CDM fit, $t_0 = 13.80 \pm 0.02$ Gyr. The **Hubble time** $1/H_0 \approx 14.5$ Gyr is similar only by coincidence of the present epoch, when past deceleration and recent acceleration roughly cancel in the integral. The oldest stars and globular clusters (about 12–13.5 Gyr) are consistent with this age.

## Distances

In an expanding, possibly curved universe "distance" has several operational definitions, and at high redshift they disagree by large factors. All derive from the comoving distance along the line of sight,

$$\chi(z) = \int_0^z \frac{dz'}{H(z')}$$

<figure class="fig">
<svg viewBox="0 0 720 338" role="img" aria-label="Four cosmological distances against redshift; luminosity distance climbs steeply, comoving distance flattens, and angular-diameter distance peaks near z = 1.6 and then falls">
  <path class="axis" d="M70 290L640 290"/>
  <text class="t2" x="62" y="294" text-anchor="end">0</text>
  <path class="grid" d="M70 248.3L640 248.3"/>
  <text class="t2" x="62" y="252.3" text-anchor="end">10</text>
  <path class="grid" d="M70 206.7L640 206.7"/>
  <text class="t2" x="62" y="210.7" text-anchor="end">20</text>
  <path class="grid" d="M70 165L640 165"/>
  <text class="t2" x="62" y="169" text-anchor="end">30</text>
  <path class="grid" d="M70 123.3L640 123.3"/>
  <text class="t2" x="62" y="127.3" text-anchor="end">40</text>
  <path class="grid" d="M70 81.7L640 81.7"/>
  <text class="t2" x="62" y="85.7" text-anchor="end">50</text>
  <path class="grid" d="M70 40L640 40"/>
  <text class="t2" x="62" y="44" text-anchor="end">60</text>
  <text class="t2" x="70" y="308" text-anchor="middle">0</text>
  <text class="t2" x="141.3" y="308" text-anchor="middle">1</text>
  <text class="t2" x="212.5" y="308" text-anchor="middle">2</text>
  <text class="t2" x="283.8" y="308" text-anchor="middle">3</text>
  <text class="t2" x="355" y="308" text-anchor="middle">4</text>
  <text class="t2" x="426.3" y="308" text-anchor="middle">5</text>
  <text class="t2" x="497.5" y="308" text-anchor="middle">6</text>
  <text class="t2" x="568.8" y="308" text-anchor="middle">7</text>
  <text class="t2" x="640" y="308" text-anchor="middle">8</text>
  <path class="s2" d="M70 290L73.6 286.9L77.1 283.5L80.7 280L84.3 276.2L87.8 272.3L91.4 268.2L94.9 263.9L98.5 259.5L102.1 254.9L105.6 250.2L109.2 245.4L112.8 240.5L116.3 235.4L119.9 230.3L123.4 225L127 219.7L130.6 214.3L134.1 208.8L137.7 203.2L141.3 197.6L144.8 191.8L148.4 186.1L151.9 180.2L155.5 174.3L159.1 168.3L162.6 162.3L166.2 156.2L169.8 150.1L173.3 144L176.9 137.7L180.4 131.5L184 125.2L187.6 118.8L191.1 112.5L194.7 106.1L198.3 99.6L201.8 93.1L205.4 86.6L208.9 80L212.5 73.5L216.1 66.9L219.6 60.2L223.2 53.5L226.8 46.8L230.3 40.1"/>
  <path class="s1" d="M70 290L73.6 287L77.1 284.1L80.7 281.3L84.3 278.5L87.8 275.8L91.4 273.2L94.9 270.7L98.5 268.2L102.1 265.8L105.6 263.5L109.2 261.2L112.8 259L116.3 256.9L119.9 254.9L123.4 252.9L127 251L130.6 249.1L134.1 247.3L137.7 245.5L141.3 243.8L144.8 242.1L148.4 240.5L151.9 238.9L155.5 237.4L159.1 235.9L162.6 234.5L166.2 233.1L169.8 231.7L173.3 230.4L176.9 229.1L180.4 227.8L184 226.6L187.6 225.4L191.1 224.2L194.7 223.1L198.3 222L201.8 220.9L205.4 219.9L208.9 218.8L212.5 217.8L216.1 216.8L219.6 215.9L223.2 214.9L226.8 214L230.3 213.1L233.9 212.2L237.4 211.4L241 210.5L244.6 209.7L248.1 208.9L251.7 208.1L255.3 207.3L258.8 206.6L262.4 205.8L265.9 205.1L269.5 204.3L273.1 203.6L276.6 203L280.2 202.3L283.8 201.6L287.3 200.9L290.9 200.3L294.4 199.7L298 199L301.6 198.4L305.1 197.8L308.7 197.2L312.3 196.7L315.8 196.1L319.4 195.5L322.9 195L326.5 194.4L330.1 193.9L333.6 193.4L337.2 192.9L340.8 192.3L344.3 191.8L347.9 191.3L351.4 190.9L355 190.4L358.6 189.9L362.1 189.4L365.7 189L369.3 188.5L372.8 188.1L376.4 187.6L379.9 187.2L383.5 186.8L387.1 186.4L390.6 185.9L394.2 185.5L397.8 185.1L401.3 184.7L404.9 184.3L408.4 183.9L412 183.5L415.6 183.2L419.1 182.8L422.7 182.4L426.3 182L429.8 181.7L433.4 181.3L436.9 181L440.5 180.6L444.1 180.3L447.6 179.9L451.2 179.6L454.8 179.3L458.3 178.9L461.9 178.6L465.4 178.3L469 178L472.6 177.7L476.1 177.4L479.7 177L483.3 176.7L486.8 176.4L490.4 176.1L493.9 175.8L497.5 175.6L501.1 175.3L504.6 175L508.2 174.7L511.8 174.4L515.3 174.1L518.9 173.9L522.4 173.6L526 173.3L529.6 173.1L533.1 172.8L536.7 172.5L540.3 172.3L543.8 172L547.4 171.8L550.9 171.5L554.5 171.3L558.1 171L561.6 170.8L565.2 170.6L568.8 170.3L572.3 170.1L575.9 169.8L579.4 169.6L583 169.4L586.6 169.2L590.1 168.9L593.7 168.7L597.3 168.5L600.8 168.3L604.4 168.1L607.9 167.8L611.5 167.6L615.1 167.4L618.6 167.2L622.2 167L625.8 166.8L629.3 166.6L632.9 166.4L636.4 166.2L640 166"/>
  <path class="s3" d="M70 290L73.6 287.2L77.1 284.6L80.7 282.4L84.3 280.4L87.8 278.6L91.4 277.1L94.9 275.7L98.5 274.4L102.1 273.3L105.6 272.3L109.2 271.4L112.8 270.7L116.3 270L119.9 269.3L123.4 268.8L127 268.3L130.6 267.9L134.1 267.5L137.7 267.2L141.3 266.9L144.8 266.6L148.4 266.4L151.9 266.2L155.5 266.1L159.1 266L162.6 265.9L166.2 265.8L169.8 265.7L173.3 265.7L176.9 265.6L180.4 265.6L184 265.6L187.6 265.6L191.1 265.6L194.7 265.7L198.3 265.7L201.8 265.8L205.4 265.8L208.9 265.9L212.5 265.9L216.1 266L219.6 266.1L223.2 266.2L226.8 266.3L230.3 266.3L233.9 266.4L237.4 266.5L241 266.6L244.6 266.7L248.1 266.8L251.7 266.9L255.3 267L258.8 267.1L262.4 267.2L265.9 267.4L269.5 267.5L273.1 267.6L276.6 267.7L280.2 267.8L283.8 267.9L287.3 268L290.9 268.1L294.4 268.2L298 268.3L301.6 268.5L305.1 268.6L308.7 268.7L312.3 268.8L315.8 268.9L319.4 269L322.9 269.1L326.5 269.2L330.1 269.3L333.6 269.4L337.2 269.5L340.8 269.7L344.3 269.8L347.9 269.9L351.4 270L355 270.1L358.6 270.2L362.1 270.3L365.7 270.4L369.3 270.5L372.8 270.6L376.4 270.7L379.9 270.8L383.5 270.9L387.1 271L390.6 271.1L394.2 271.2L397.8 271.3L401.3 271.4L404.9 271.5L408.4 271.6L412 271.6L415.6 271.7L419.1 271.8L422.7 271.9L426.3 272L429.8 272.1L433.4 272.2L436.9 272.3L440.5 272.4L444.1 272.4L447.6 272.5L451.2 272.6L454.8 272.7L458.3 272.8L461.9 272.9L465.4 272.9L469 273L472.6 273.1L476.1 273.2L479.7 273.3L483.3 273.3L486.8 273.4L490.4 273.5L493.9 273.6L497.5 273.7L501.1 273.7L504.6 273.8L508.2 273.9L511.8 273.9L515.3 274L518.9 274.1L522.4 274.2L526 274.2L529.6 274.3L533.1 274.4L536.7 274.4L540.3 274.5L543.8 274.6L547.4 274.6L550.9 274.7L554.5 274.8L558.1 274.8L561.6 274.9L565.2 275L568.8 275L572.3 275.1L575.9 275.2L579.4 275.2L583 275.3L586.6 275.4L590.1 275.4L593.7 275.5L597.3 275.5L600.8 275.6L604.4 275.7L607.9 275.7L611.5 275.8L615.1 275.8L618.6 275.9L622.2 275.9L625.8 276L629.3 276.1L632.9 276.1L636.4 276.2L640 276.2"/>
  <path class="s8 dash" d="M70 290L73.6 287.1L77.1 284.4L80.7 281.9L84.3 279.5L87.8 277.3L91.4 275.3L94.9 273.3L98.5 271.5L102.1 269.9L105.6 268.3L109.2 266.8L112.8 265.4L116.3 264.1L119.9 262.9L123.4 261.7L127 260.7L130.6 259.6L134.1 258.7L137.7 257.7L141.3 256.9L144.8 256.1L148.4 255.3L151.9 254.5L155.5 253.8L159.1 253.2L162.6 252.5L166.2 251.9L169.8 251.4L173.3 250.8L176.9 250.3L180.4 249.8L184 249.3L187.6 248.9L191.1 248.4L194.7 248L198.3 247.6L201.8 247.2L205.4 246.9L208.9 246.5L212.5 246.2L216.1 245.8L219.6 245.5L223.2 245.2L226.8 244.9L230.3 244.7L233.9 244.4L237.4 244.1L241 243.9L244.6 243.6L248.1 243.4L251.7 243.2L255.3 243L258.8 242.7L262.4 242.5L265.9 242.3L269.5 242.2L273.1 242L276.6 241.8L280.2 241.6L283.8 241.4L287.3 241.3L290.9 241.1L294.4 241L298 240.8L301.6 240.7L305.1 240.5L308.7 240.4L312.3 240.3L315.8 240.1L319.4 240L322.9 239.9L326.5 239.8L330.1 239.7L333.6 239.5L337.2 239.4L340.8 239.3L344.3 239.2L347.9 239.1L351.4 239L355 238.9L358.6 238.8L362.1 238.7L365.7 238.7L369.3 238.6L372.8 238.5L376.4 238.4L379.9 238.3L383.5 238.2L387.1 238.2L390.6 238.1L394.2 238L397.8 237.9L401.3 237.9L404.9 237.8L408.4 237.7L412 237.7L415.6 237.6L419.1 237.5L422.7 237.5L426.3 237.4L429.8 237.3L433.4 237.3L436.9 237.2L440.5 237.2L444.1 237.1L447.6 237.1L451.2 237L454.8 237L458.3 236.9L461.9 236.9L465.4 236.8L469 236.8L472.6 236.7L476.1 236.7L479.7 236.6L483.3 236.6L486.8 236.5L490.4 236.5L493.9 236.4L497.5 236.4L501.1 236.4L504.6 236.3L508.2 236.3L511.8 236.2L515.3 236.2L518.9 236.2L522.4 236.1L526 236.1L529.6 236.1L533.1 236L536.7 236L540.3 236L543.8 235.9L547.4 235.9L550.9 235.9L554.5 235.8L558.1 235.8L561.6 235.8L565.2 235.7L568.8 235.7L572.3 235.7L575.9 235.6L579.4 235.6L583 235.6L586.6 235.6L590.1 235.5L593.7 235.5L597.3 235.5L600.8 235.4L604.4 235.4L607.9 235.4L611.5 235.4L615.1 235.3L618.6 235.3L622.2 235.3L625.8 235.3L629.3 235.3L632.9 235.2L636.4 235.2L640 235.2"/>
  <circle class="f3" cx="183.3" cy="265.6" r="4.5"/>
  <text x="248.1" y="56.7">luminosity distance</text>
  <text x="497.5" y="159.6">comoving distance</text>
  <text class="t2" x="433.4" y="226.7">light-travel time × c</text>
  <text x="433.4" y="262.5">angular-diameter distance</text>
  <text x="355" y="328" text-anchor="middle">redshift z</text>
  <text class="t2" x="70" y="26">distance (billion light-years)</text>
</svg>
<figcaption>The same object has several "distances" once the universe expands (flat $\Lambda$CDM, $H_0 = 67.4$, $\Omega_m = 0.315$). They agree only for $z \ll 1$. The dot marks the largest angular-diameter distance, 5.9 billion light-years at $z = 1.6$: beyond it, a galaxy of fixed size looks bigger the farther away it is.</figcaption>
</figure>

| Distance | Definition | Used for |
|----------|------------|----------|
| Comoving, $\chi$ | Proper distance today to an object at redshift $z$ | Galaxy clustering, BAO scale |
| Transverse comoving, $D_M$ | $S_k(\chi)$ with curvature restored; equals $\chi$ if flat | Angular sizes of comoving rulers |
| Luminosity, $d_L$ | $(1+z)\,D_M$, so that flux $F = L/4\pi d_L^2$ | Standard candles (Type Ia supernovae), standard sirens |
| Angular-diameter, $d_A$ | $D_M/(1+z)$, so that angle $\theta = \ell/d_A$ | Standard rulers (CMB acoustic scale, BAO) |

The two factors of $(1+z)$ in $d_L$ come from photon energy loss and time dilation of arrival rate. Because $d_A$ reaches a maximum (near $z \approx 1.6$ in $\Lambda$CDM) and then decreases, very distant galaxies of fixed size look *larger* on the sky. The ratio $d_L/d_A = (1+z)^2$ holds in any metric theory where photons are conserved (Etherington's reciprocity relation), and is itself tested observationally.

## Horizons

What we can see, what we can ever reach, and where galaxies recede at the speed of light are three different boundaries. They are easiest to tell apart on one diagram.

<figure class="fig">
<svg viewBox="0 0 720 348" role="img" aria-label="Conformal spacetime diagram of the universe with the particle horizon, event horizon, Hubble sphere and our past light cone">
  <path class="w4" d="M360 106.2L553.8 300H166.2Z"/>
  <path class="grid" d="M108 300L108 36.2"/>
  <text class="t2" x="108" y="318" text-anchor="middle">60</text>
  <path class="grid" d="M192 300L192 36.2"/>
  <text class="t2" x="192" y="318" text-anchor="middle">40</text>
  <path class="grid" d="M276 300L276 36.2"/>
  <text class="t2" x="276" y="318" text-anchor="middle">20</text>
  <path class="grid" d="M360 300L360 36.2"/>
  <text class="t2" x="360" y="318" text-anchor="middle">0</text>
  <path class="grid" d="M444 300L444 36.2"/>
  <text class="t2" x="444" y="318" text-anchor="middle">20</text>
  <path class="grid" d="M528 300L528 36.2"/>
  <text class="t2" x="528" y="318" text-anchor="middle">40</text>
  <path class="grid" d="M612 300L612 36.2"/>
  <text class="t2" x="612" y="318" text-anchor="middle">60</text>
  <path class="axis" d="M91.2 300L628.8 300"/>
  <path class="edge dash" d="M91.2 36.2L628.8 36.2"/>
  <path class="edge" d="M91.2 106.2L628.8 106.2"/>
  <path class="s1" d="M360 300L623.8 36.2"/>
  <path class="s2" d="M360 36.2L623.8 300"/>
  <path class="s3 dash" d="M361.7 297.9L364.4 293.5L366.8 289.2L369.1 284.8L371.3 280.5L373.5 276.1L375.8 271.7L378 267.4L380.2 263L382.3 258.7L384.5 254.3L386.7 250L388.9 245.6L391.1 241.2L393.3 236.9L395.4 232.5L397.6 228.2L399.8 223.8L401.9 219.4L404 215.1L406.1 210.7L408.2 206.4L410.3 202L412.3 197.6L414.3 193.3L416.2 188.9L418 184.6L419.8 180.2L421.5 175.9L423 171.5L424.5 167.1L425.7 162.8L426.9 158.4L427.8 154.1L428.6 149.7L429.1 145.3L429.3 141L429.3 136.6L429.1 132.3L428.5 127.9L427.6 123.5L426.4 119.2L424.9 114.8L423 110.5L420.9 106.1L418.4 101.7L415.7 97.4L412.7 93L409.4 88.7L405.9 84.3L402.3 80L398.4 75.6L394.4 71.2L390.3 66.9L386.2 62.5L381.9 58.2L377.6 53.8L373.3 49.4L368.9 45.1L364.6 40.7L360.2 36.4"/>
  <path class="s1" d="M360 300L96.2 36.2"/>
  <path class="s2" d="M360 36.2L96.2 300"/>
  <path class="s3 dash" d="M358.3 297.9L355.6 293.5L353.2 289.2L350.9 284.8L348.7 280.5L346.5 276.1L344.2 271.7L342 267.4L339.8 263L337.7 258.7L335.5 254.3L333.3 250L331.1 245.6L328.9 241.2L326.7 236.9L324.6 232.5L322.4 228.2L320.2 223.8L318.1 219.4L316 215.1L313.9 210.7L311.8 206.4L309.7 202L307.7 197.6L305.7 193.3L303.8 188.9L302 184.6L300.2 180.2L298.5 175.9L297 171.5L295.5 167.1L294.3 162.8L293.1 158.4L292.2 154.1L291.4 149.7L290.9 145.3L290.7 141L290.7 136.6L290.9 132.3L291.5 127.9L292.4 123.5L293.6 119.2L295.1 114.8L297 110.5L299.1 106.1L301.6 101.7L304.3 97.4L307.3 93L310.6 88.7L314.1 84.3L317.7 80L321.6 75.6L325.6 71.2L329.7 66.9L333.8 62.5L338.1 58.2L342.4 53.8L346.7 49.4L351.1 45.1L355.4 40.7L359.8 36.4"/>
  <circle class="fa" cx="360" cy="106.2" r="5"/>
  <text class="th" x="351" y="99.2" text-anchor="end">now</text>
  <text class="t2" x="87" y="223.5" text-anchor="end">1 Gyr</text>
  <text class="t2" x="87" y="164.2" text-anchor="end">5 Gyr</text>
  <text class="t2" x="87" y="110.2" text-anchor="end">13.8 Gyr</text>
  <text class="t2" x="87" y="67.5" text-anchor="end">30 Gyr</text>
  <text class="t2" x="87" y="40.2" text-anchor="end">∞</text>
  <text class="t2" x="87" y="304" text-anchor="end">Big Bang</text>
  <text class="t2" x="360" y="203.4" text-anchor="middle">everything we</text>
  <text class="t2" x="360" y="219.4" text-anchor="middle">can see today</text>
  <text x="584.7" y="119.4">particle</text>
  <text x="584.7" y="136.4">horizon</text>
  <text x="584.7" y="224.4">event</text>
  <text x="584.7" y="241.4">horizon</text>
  <text class="t2" x="410.4" y="64.8">Hubble sphere</text>
  <text x="360" y="338" text-anchor="middle">comoving distance (billion light-years)</text>
</svg>
<figcaption>The history of a flat $\Lambda$CDM universe in comoving distance and conformal time, which makes light travel at $45^\circ$ and galaxies stand still on vertical lines. The shaded triangle is everything we can see today. The particle horizon (blue) grows for ever but conformal time ends at a finite height, so light sent from outside the event horizon (orange) never arrives. The Hubble sphere (green) is neither: much of the light in our past cone set out from beyond it.</figcaption>
</figure>

### The particle horizon

The **particle horizon** is the comoving distance light could have travelled since $t = 0$:

$$\chi_{\rm ph}(t) = \int_0^{t} \frac{dt'}{a(t')} = \int_0^{a} \frac{da'}{a'^2 H(a')}$$

Its present proper radius is about 46 billion light-years, larger than $c\,t_0 \approx 13.8$ billion light-years because space expanded while the light travelled. It bounds the **observable universe**; regions outside it have never been in causal contact with us.

### The event horizon

The **cosmological event horizon** is the comoving distance light emitted now can ever cover:

$$\chi_{\rm eh}(t) = \int_{t}^{\infty} \frac{dt'}{a(t')}$$

For decelerating universes the integral diverges and there is no event horizon. With $\Lambda$ it converges: today the event horizon is at a proper distance of about 16.7 billion light-years, approaching $c/H_\infty = c/(H_0\sqrt{\Omega_\Lambda}) \approx 17.5$ billion light-years in the far future. Events happening now beyond it will never be seen by us. Galaxies now beyond it, at $z \gtrsim 1.8$, are still visible by light they emitted long ago, but will appear to freeze and redshift away. Over the next $\sim 100$ Gyr everything outside the gravitationally bound Local Group will fade from view.

### The Hubble sphere

The **Hubble sphere**, at proper distance $c/H$ (about 14.5 billion light-years today), is where recession speed equals $c$. It is not a horizon: in $\Lambda$CDM we routinely receive light from galaxies that were outside the Hubble sphere when they emitted it, because the Hubble sphere has grown to overtake those photons.

| Horizon | Looks | Bounds | Exists in $\Lambda$CDM? |
|---------|-------|--------|---------------------------|
| Particle horizon | Backward | What we can see (in principle) | Yes, about 46 Gly |
| Event horizon | Forward | What we can ever reach or be reached by | Yes, about 16.7 Gly |
| Hubble sphere | Now | Where recession speed equals $c$ | Yes, about 14.5 Gly (not a causal horizon) |

## Thermal History

The universe cools as $T \propto 1/a$ for radiation. Running the expansion backward gives a sequence of events at which particle reactions froze out, each leaving a measurable relic.

<figure class="fig">
<svg viewBox="0 0 720 380" role="img" aria-label="Temperature of the universe against time on logarithmic axes with events from the electroweak transition to today">
  <path class="grid" d="M70 50L70 330"/>
  <text class="t2" x="70" y="348" text-anchor="middle">10⁻¹²</text>
  <path class="grid" d="M129 50L129 330"/>
  <text class="t2" x="129" y="348" text-anchor="middle">10⁻⁹</text>
  <path class="grid" d="M188 50L188 330"/>
  <text class="t2" x="188" y="348" text-anchor="middle">10⁻⁶</text>
  <path class="grid" d="M247 50L247 330"/>
  <text class="t2" x="247" y="348" text-anchor="middle">10⁻³</text>
  <path class="grid" d="M306 50L306 330"/>
  <text class="t2" x="306" y="348" text-anchor="middle">1</text>
  <path class="grid" d="M365 50L365 330"/>
  <text class="t2" x="365" y="348" text-anchor="middle">10³</text>
  <path class="grid" d="M424 50L424 330"/>
  <text class="t2" x="424" y="348" text-anchor="middle">10⁶</text>
  <path class="grid" d="M483 50L483 330"/>
  <text class="t2" x="483" y="348" text-anchor="middle">10⁹</text>
  <path class="grid" d="M542 50L542 330"/>
  <text class="t2" x="542" y="348" text-anchor="middle">10¹²</text>
  <path class="grid" d="M601 50L601 330"/>
  <text class="t2" x="601" y="348" text-anchor="middle">10¹⁵</text>
  <path class="grid" d="M660 50L660 330"/>
  <text class="t2" x="660" y="348" text-anchor="middle">10¹⁸</text>
  <path class="grid" d="M70 330L660 330"/>
  <text class="t2" x="63" y="334" text-anchor="end">1</text>
  <path class="grid" d="M70 260L660 260"/>
  <text class="t2" x="63" y="264" text-anchor="end">10⁴</text>
  <path class="grid" d="M70 190L660 190"/>
  <text class="t2" x="63" y="194" text-anchor="end">10⁸</text>
  <path class="grid" d="M70 120L660 120"/>
  <text class="t2" x="63" y="124" text-anchor="end">10¹²</text>
  <path class="grid" d="M70 50L660 50"/>
  <text class="t2" x="63" y="54" text-anchor="end">10¹⁶</text>
  <path class="axis" d="M70 50V330H660"/>
  <path class="sa" d="M72 55.3L75.9 57L79.9 58.8L83.9 60.5L87.9 62.3L91.8 64L95.9 65.8L99.9 67.5L104 69.2L108 71L112.1 72.7L116.3 74.5L120.4 76.2L124.5 78L128.6 79.7L132.6 81.5L136.7 83.2L140.7 85L144.7 86.7L148.7 88.5L152.6 90.2L156.6 92L160.5 93.7L164.5 95.5L168.4 97.2L172.4 99L176.3 100.7L180.3 102.5L184.2 104.2L188.1 106L192.1 107.7L196.1 109.5L200.2 111.2L204.6 113L209.6 114.7L215.4 116.5L221.3 118.2L226.4 120L230.9 121.7L235.1 123.5L239.1 125.2L243 127L246.9 128.7L250.9 130.5L254.8 132.2L258.7 134L262.7 135.7L266.6 137.5L270.5 139.2L274.5 141L278.4 142.7L282.3 144.5L286.3 146.2L290.2 148L294.2 149.7L298.1 151.5L302.1 153.2L306 155L310 156.7L314.1 158.5L318.3 160.2L322.6 162L327.1 163.7L331.9 165.5L336.6 167.2L341.2 169L345.7 170.7L349.9 172.5L354 174.2L358 176L362 177.7L366 179.5L369.9 181.2L372.5 182.4L376.5 184.1L380.4 185.9L384.3 187.6L388.3 189.4L392.2 191.1L396.1 192.9L400.1 194.6L404 196.4L407.9 198.1L411.9 199.9L415.8 201.6L419.7 203.4L423.7 205.1L427.6 206.9L431.5 208.6L435.5 210.4L439.4 212.1L443.3 213.9L447.2 215.6L451.2 217.4L455.1 219.1L459 220.9L463 222.6L466.9 224.4L470.8 226.1L474.8 227.9L478.7 229.6L482.6 231.4L486.5 233.1L490.4 234.9L494.3 236.6L498.2 238.4L502.1 240.1L506 241.9L509.9 243.6L513.7 245.4L517.6 247.1L521.4 248.9L525.2 250.6L529 252.4L532.7 254.1L536.4 255.9L540.1 257.6L543.7 259.4L547.2 261.1L550.8 262.9L554.2 264.6L557.6 266.4L561 268.1L564.3 269.9L567.6 271.6L570.8 273.4L574 275.1L577.1 276.9L580.2 278.6L583.3 280.4L586.4 282.1L589.5 283.9L592.5 285.6L595.5 287.4L598.5 289.1L601.5 290.9L604.5 292.6L607.5 294.4L610.4 296.1L613.4 297.9L616.4 299.6L619.3 301.4L622.3 303.1L625.3 304.9L628.2 306.6L631.2 308.4L634.1 310.1L637 311.9L639.9 313.6L642.8 315.4L645.6 317.1L648.2 318.9L650.7 320.6L652.9 322.4L652.9 322.4"/>
  <circle class="f2" cx="89.1" cy="62.8" r="5"/>
  <text x="100.1" y="59.8">particles acquire mass (electroweak)</text>
  <circle class="f2" cx="212.2" cy="115.5" r="5"/>
  <text x="223.2" y="112.5">quarks bind into protons and neutrons</text>
  <circle class="f2" cx="306" cy="155" r="5"/>
  <text x="317" y="152">neutrinos decouple</text>
  <circle class="f2" cx="353.9" cy="174.2" r="5"/>
  <text x="364.9" y="171.2">helium forms</text>
  <circle class="f2" cx="545.7" cy="260.4" r="5"/>
  <text x="556.7" y="257.4">matter overtakes radiation</text>
  <circle class="f2" cx="563.1" cy="269.2" r="5"/>
  <text x="552.1" y="278.2" text-anchor="end">atoms form, CMB released</text>
  <circle class="f2" cx="619.7" cy="301.6" r="5"/>
  <text x="608.7" y="306" text-anchor="end">earliest galaxies seen</text>
  <circle class="fa" cx="652.9" cy="322.4" r="5"/>
  <text class="th" x="641.9" y="326.4" text-anchor="end">today, 2.7 K</text>
  <text x="365" y="370" text-anchor="middle">time since the Big Bang (s)</text>
  <text class="t2" x="70" y="36">temperature of radiation (K)</text>
</svg>
<figcaption>Photon temperature against time, computed from the Friedmann equation with the changing number of relativistic species. Most events mark the moment the radiation became too cool to undo a bond or keep a reaction going. The temperature falls as $T \propto t^{-1/2}$ while radiation dominates, then $t^{-2/3}$.</figcaption>
</figure>

- **Big Bang nucleosynthesis (BBN).** At $T \sim 0.1$ MeV neutrons are locked into helium-4, giving a primordial helium mass fraction $Y_p \approx 0.245$ and deuterium abundance $D/H \approx 2.5\times10^{-5}$, both matching the baryon density inferred independently from the CMB. The predicted lithium-7 abundance exceeds observations by a factor of about 3 (the *lithium problem*), unresolved.
- **Recombination and the CMB.** At $T \approx 3000$ K electrons and protons combine into neutral hydrogen, the universe becomes transparent, and the photons free-stream to us as the CMB, now at $2.7255$ K with a near-perfect blackbody spectrum (COBE/FIRAS). Its temperature anisotropies, dominated by acoustic oscillations of the photon–baryon fluid, are the most precise cosmological data set.
- **Baryon acoustic oscillations (BAO).** The same sound waves imprint a preferred comoving separation of about 147 Mpc (the sound horizon at the drag epoch) on the galaxy distribution, a standard ruler measured by galaxy surveys.
- **Reionization and the first galaxies.** Starlight reionized intergalactic hydrogen by $z \approx 6$. JWST has spectroscopically confirmed galaxies to $z = 14.44$ (MoM-z14, 280 Myr after the Big Bang; published January 2026) and finds more luminous early galaxies than most pre-launch models predicted. So far that is a problem for models of galaxy formation rather than for $\Lambda$CDM.

## The $\Lambda$CDM Model and Its Parameters

Six parameters fit the CMB and most other data: the baryon and cold-dark-matter densities, the acoustic angular scale (equivalently $H_0$), the optical depth to reionization, and the amplitude and tilt of primordial fluctuations. Representative values (Planck 2018, TT,TE,EE+lowE+lensing):

| Quantity | Value |
|----------|-------|
| $H_0$ | $67.4 \pm 0.5\ \text{km s}^{-1}\text{Mpc}^{-1}$ |
| $\Omega_m$ | $0.315 \pm 0.007$ |
| $\Omega_\Lambda$ | $0.685 \pm 0.007$ |
| $\Omega_b h^2$ | $0.0224 \pm 0.0001$ (baryons about 5% of the total) |
| $\Omega_c h^2$ | $0.120 \pm 0.001$ (cold dark matter about 26%) |
| $\Omega_k$ | $0.001 \pm 0.002$ (with BAO), consistent with flat |
| $n_s$ | $0.965 \pm 0.004$ |
| $\sigma_8$ | $0.811 \pm 0.006$ |
| $t_0$ | $13.80 \pm 0.02$ Gyr |

Later CMB data from the Atacama Cosmology Telescope (ACT DR6, 2025) and the South Pole Telescope (SPT-3G) confirm these values within $\Lambda$CDM. All three combined give $H_0 = 67.2 \pm 0.4$.

### The Hubble tension

Measurements of $H_0$ fall into two groups that disagree.

<figure class="fig">
<svg viewBox="0 0 720 312" role="img" aria-label="Seven measurements of the Hubble constant with error bars: early-universe values cluster near 67 to 68, local distance ladder values near 73, red giants near 70">
  <path class="grid" d="M312 30L312 262"/>
  <text class="t2" x="312" y="280" text-anchor="middle">64</text>
  <path class="grid" d="M354 30L354 262"/>
  <path class="grid" d="M396 30L396 262"/>
  <text class="t2" x="396" y="280" text-anchor="middle">68</text>
  <path class="grid" d="M438 30L438 262"/>
  <path class="grid" d="M480 30L480 262"/>
  <text class="t2" x="480" y="280" text-anchor="middle">72</text>
  <path class="grid" d="M522 30L522 262"/>
  <path class="grid" d="M564 30L564 262"/>
  <text class="t2" x="564" y="280" text-anchor="middle">76</text>
  <path class="grid" d="M606 30L606 262"/>
  <path class="grid" d="M648 30L648 262"/>
  <text class="t2" x="648" y="280" text-anchor="middle">80</text>
  <path class="grid" d="M690 30L690 262"/>
  <rect class="w1" x="372.9" y="30" width="21" height="232"/>
  <rect class="w2" x="494.5" y="30" width="34" height="232"/>
  <text class="t2" x="256" y="53" text-anchor="end">CMB, Planck 2018</text>
  <path class="s1" d="M372.9 48L393.9 48"/>
  <circle class="f1" cx="383.4" cy="48" r="5.5"/>
  <text class="t2" x="256" y="85" text-anchor="end">CMB, Planck + ACT + SPT (2025)</text>
  <path class="s1" d="M371 80L387 80"/>
  <circle class="f1" cx="379" cy="80" r="5.5"/>
  <text class="t2" x="256" y="117" text-anchor="end">BAO + nucleosynthesis, DESI DR2</text>
  <path class="s1" d="M393.9 112L419.1 112"/>
  <circle class="f1" cx="406.5" cy="112" r="5.5"/>
  <text class="t2" x="256" y="149" text-anchor="end">Red giants and JAGB, CCHP (2025)</text>
  <path class="s2" d="M406.5 144L486.3 144"/>
  <circle class="f2" cx="446.4" cy="144" r="5.5"/>
  <text class="t2" x="256" y="181" text-anchor="end">Cepheids + supernovae, SH0ES (2022)</text>
  <path class="s2" d="M480 176L523.7 176"/>
  <circle class="f2" cx="501.8" cy="176" r="5.5"/>
  <text class="t2" x="256" y="213" text-anchor="end">Local Distance Network (2026)</text>
  <path class="s2" d="M494.5 208L528.5 208"/>
  <circle class="f2" cx="511.5" cy="208" r="5.5"/>
  <text class="t2" x="256" y="245" text-anchor="end">Gravitational waves, GWTC-5.0 (2026)</text>
  <path class="s3" d="M316.2 240L671.1 240"/>
  <circle class="f3" cx="473.7" cy="240" r="5.5"/>
  <text class="t2" x="383.4" y="20" text-anchor="middle">assumes ΛCDM</text>
  <text class="t2" x="511.5" y="20" text-anchor="middle">measured locally</text>
  <text x="480" y="302" text-anchor="middle">H₀ (km/s per Mpc)</text>
</svg>
<figcaption>Published values with $1\sigma$ errors. The top three (blue) infer today's rate from the early universe through $\Lambda$CDM. The next three (orange) are distance ladders and share some data, so they are not independent. The gravitational-wave value (green) needs no ladder but is not yet precise enough to choose.</figcaption>
</figure>

A community report by the Local Distance Network (published April 2026) combined parallaxes, masers, eclipsing binaries, Cepheids, red giants, supernovae and other indicators with their covariances, and found $73.50 \pm 0.81$. That is $7.1\sigma$ above the $\Lambda$CDM value from the combined CMB data and $5.0\sigma$ above the value from BAO and nucleosynthesis. Dropping Cepheids or red giants from the network hardly changes the result. The Chicago–Carnegie (CCHP) group, using red giants and carbon stars with JWST, finds a value near 70 with larger errors, and argues that the case for new physics has not been made.

Two kinds of explanation remain:

- **Something in the ladder.** It would have to affect several independent indicators by the same 9% or so, which has become harder to argue.
- **New physics.** The CMB measures the *angle* of the sound horizon, $\theta_* = r_s/D_M$. Shrinking the physical size $r_s$ by a similar fraction, for example with a brief episode of extra energy before recombination (early dark energy), raises the inferred $H_0$. No proposal fits all data comfortably. Changing dark energy at late times does not help, since BAO and supernovae pin down the shape of $H(z)$.

Standard sirens need no ladder. The value from GWTC-5.0 is still ten times less precise than either camp; see [the chirp mass](gravitational-waves.html#the-chirp-mass).

### Dark energy: constant or evolving?

A common extension parameterizes the dark-energy equation of state as $w(a) = w_0 + w_a(1 - a)$, with $\Lambda$ corresponding to $w_0 = -1$, $w_a = 0$. The Dark Energy Spectroscopic Instrument (DESI) measures the BAO ruler at redshifts from 0.1 to 4 and finds it slightly out of line with $\Lambda$CDM as fixed by the CMB. Letting $w$ vary relieves this, with a preferred solution at $w_0 > -1$, $w_a < 0$: a dark energy whose density is falling today.

| Data | Preference for evolving $w$ over $\Lambda$ |
|------|------------------------------------|
| DESI DR2 BAO + CMB (March 2025) | $3.1\sigma$ |
| the same, plus one of three supernova samples | $2.8$–$4.2\sigma$ |
| the $4.2\sigma$ case after the DES supernovae were recalibrated (November 2025) | $3.2\sigma$ |
| DESI DR2 with Lyman-$\alpha$ Alcock–Paczyński data + CMB (July 2026) | $2.7\sigma$ |
| the same, plus supernovae | $3.2\sigma$ |

The recalibrated fit has $w_0 = -0.80 \pm 0.05$, $w_a = -0.72 \pm 0.21$. The signal has shrunk a little as the data improved but has not gone away. Taken at face value the fits have $w < -1$ in the past, which a simple scalar field cannot do, and this is one reason for caution. The official DESI DR2 full-shape clustering analysis and the first cosmology results from Euclid (whose first data release began in November 2026) are the next tests, followed by the Vera C. Rubin Observatory and the Nancy Grace Roman Space Telescope.

The same DESI data with the CMB bound the sum of neutrino masses to $\sum m_\nu < 0.064$ eV (95%, assuming $\Lambda$CDM), close to the minimum of about 0.06 eV allowed by neutrino oscillations. The bound relaxes to 0.16 eV if dark energy is allowed to evolve.

### Dark matter

Cold dark matter is required by galaxy rotation curves, cluster dynamics and lensing (for example the Bullet Cluster), the CMB acoustic peaks, and the growth of structure. It has been detected only gravitationally; direct-detection experiments (LZ, XENONnT, PandaX-4T) have pushed WIMP–nucleon cross-section limits toward the irreducible neutrino background, and axions and other light candidates are being searched for. A milder disagreement concerns $S_8 = \sigma_8\sqrt{\Omega_m/0.3}$, the clumpiness of matter today. The final Dark Energy Survey analysis (January 2026) finds $0.789 \pm 0.012$, $2.6\sigma$ below the CMB prediction for that one number and $1.8\sigma$ when all parameters are compared, while KiDS-Legacy (2025) agrees with the CMB.

## Inflation

The hot Big Bang leaves several initial conditions unexplained:

- **Horizon problem.** CMB regions more than about $2^\circ$ apart were outside each other's particle horizon at recombination, yet have the same temperature to $10^{-5}$.
- **Flatness problem.** $\lvert\Omega - 1\rvert$ grows during radiation and matter domination, so to be $\lesssim 10^{-3}$ today it had to be fine-tuned to roughly $10^{-60}$ at the Planck time.
- **Relic problem.** Grand unified theories predict magnetic monopoles that are not observed.
- **Origin of perturbations.** The seeds of structure need a source.

**Cosmic inflation** (Guth 1981; Linde, Albrecht and Steinhardt 1982; with precursors by Starobinsky) posits a brief early epoch of accelerated, nearly exponential expansion, driven by a scalar field $\phi$ (the **inflaton**) slowly rolling down a flat potential $V(\phi)$. With $\dot\phi^2 \ll V$, $w \approx -1$ and

$$H^2 \approx \frac{8\pi G}{3}\,V(\phi)$$

At least about 50–60 **e-folds** of expansion ($a$ grows by $e^{60}$) place the whole observable universe inside one causally connected patch, drive $\Omega_k$ toward zero, and dilute any relics.

Quantum fluctuations of the inflaton, stretched beyond the horizon, become classical density perturbations; fluctuations of the metric itself become **primordial gravitational waves**. In terms of the slow-roll parameters (with reduced Planck mass $M_{\rm Pl}^2 = 1/8\pi G$)

$$\epsilon = \frac{M_{\rm Pl}^2}{2}\left(\frac{V'}{V}\right)^2, \qquad \eta = M_{\rm Pl}^2\,\frac{V''}{V}$$

the scalar spectral index and the tensor-to-scalar ratio are

$$n_s - 1 \approx 2\eta - 6\epsilon, \qquad r \approx 16\,\epsilon$$

Observations match the generic predictions: nearly scale-invariant, Gaussian, adiabatic perturbations with a slight red tilt. Planck gives $n_s = 0.965 \pm 0.004$; adding ACT DR6 and DESI BAO (2025) shifts this to about $0.974 \pm 0.003$, which would disfavour some popular plateau models. Much of that shift comes from the DESI–CMB disagreement described above, so it should not be read as a measurement of inflation alone. Primordial gravitational waves have not been detected: BICEP/Keck with Planck bound $r < 0.036$ (95%, 2021), and later combinations with South Pole Telescope and ACT data reach about $0.033$. That already excludes the simplest monomial potentials such as $V \propto \phi^2$. The Simons Observatory, now observing, and later LiteBIRD aim at $r$ of a few $\times 10^{-3}$ and below through the B-mode polarization of the CMB.

## See also

- [General Relativity](general-relativity.html): the field equations and their physical content.
- [Black Holes](black-holes.html): the other place horizons and horizon temperatures appear.
- [Gravitational Waves](gravitational-waves.html): standard sirens and the stochastic backgrounds.
- [Toward Quantum Gravity](quantum-gravity.html): the cosmological constant problem, holography and de Sitter space.
- [Thermodynamics](../thermodynamics.html): adiabatic expansion and black-body radiation.
