---
layout: docs
title: "Classical Mechanics: Geometric Formalism"
description: "Hamiltonian mechanics as geometry: symplectic forms, Liouville's theorem, integrable systems, momentum maps, reduction and geometric phases."
permalink: /docs/physics/classical-mechanics/geometric-mechanics.html
---

**Geometric mechanics** treats phase space as a manifold that comes with a way of measuring oriented area, the symplectic form. Everything Hamiltonian follows from that one object: it turns an energy function into motion, forces phase-space volume to be conserved, and converts symmetries into conserved quantities. This page develops the language and shows what each idea buys in physics and computation. It assumes the coordinate treatment in [Lagrangian &amp; Hamiltonian Mechanics](lagrangian-hamiltonian.html) and basic familiarity with manifolds and differential forms.

{% include lab.html id="liouville-flow" title="Phase flow of a pendulum preserves area" caption="The orange region is a set of initial conditions; the dashed outline is where it began. Drag it anywhere. The flow shears it into a filament, violently near the separatrix, but its area does not change. Add friction and the area decays exactly as exp(-γt): the system is no longer Hamiltonian." %}

## Why geometry

Newton's equations are simplest in Cartesian coordinates, while Lagrange's and Hamilton's keep their form in *any* coordinates. That suggests the physics lives in structures that do not depend on coordinates at all. Identifying them pays off in several ways:

- **Conservation laws** become invariance of geometric objects under a flow.
- **Constraints** become submanifolds, and **symmetries** become group actions that can be quotiented out.
- The qualitative theory of dynamics (invariant tori, area-preserving maps, KAM theory, chaos) is a study of how a flow deforms geometric structure.
- **Numerical methods** that preserve the geometry ([symplectic integrators](computational-classical-mechanics.html)) outperform those that do not over long times.
- The same structures carry over to **quantum mechanics** (Poisson bracket to commutator, Berry phase) and **field theory** (gauge connections, multisymplectic geometry).

```mermaid
flowchart TD
    Q["Configuration manifold Q<br/>points q"]
    Q --> TQ["Tangent bundle TQ<br/>states (q, q-dot)<br/>Lagrangian L : TQ to R"]
    Q --> TsQ["Cotangent bundle T*Q<br/>states (q, p)<br/>Hamiltonian H : T*Q to R"]
    TQ -- "Legendre transform<br/>p = dL/d(q-dot)" --> TsQ
    TsQ --> S["Symplectic manifold (M, omega)<br/>omega = -d theta"]
    S --> F["Hamiltonian flow<br/>preserves omega and volume"]
    S --> G["Lie group symmetry G<br/>momentum map J : M to g*"]
    G --> R["Reduced space J^-1(mu) / G_mu<br/>fewer degrees of freedom"]
    S -. "drop non-degeneracy" .-> P["Poisson manifold<br/>(rigid body, fluids, Lie-Poisson)"]
    R -. "often lands in" .-> P
```

## Symplectic manifolds

### The symplectic form

A **symplectic manifold** is a pair $(M, \omega)$, where $\omega$ is a 2-form that is

- **closed**, $d\omega = 0$, and
- **non-degenerate**: if $\omega(v, w) = 0$ for all $w$, then $v = 0$.

Non-degeneracy forces $\dim M = 2n$ to be even, matching $n$ coordinates and $n$ momenta. The basic example is the phase space $M = T^*Q$ of a configuration manifold $Q$. It carries a canonical **tautological (Liouville) 1-form** $\theta$, which in any cotangent coordinates $(q^i, p_i)$ reads $\theta = \sum_i p_i\, dq^i$, and the canonical symplectic form

$$
\omega = -d\theta = \sum_{i=1}^{n} dq^i \wedge dp_i .
$$

Because $\omega$ is exact, it is automatically closed.

**What it measures.** Given two small displacements in phase space, $\omega(v, w)$ projects the parallelogram they span onto each conjugate plane $(q^i, p_i)$ and adds up the signed areas. With one degree of freedom, $v = (1, 0)$ (move $q$) and $w = (0, 1)$ (move $p$) give $\omega(v, w) = 1$, one unit of action. With two, a displacement of $q^1$ paired with one of $p_2$ gives zero: only conjugate pairs count.

**Sign conventions.** Authors differ. Marsden–Ratiu and Abraham–Marsden use $\omega = dq \wedge dp$ together with $\iota_{X_H}\omega = dH$, as this page does. Arnold uses $\omega = dp \wedge dq$ together with $\iota_{X_H}\omega = -dH$. Both give the same Hamilton's equations. Mixing the two conventions flips the sign of the equations of motion, a common source of errors.

### Darboux's theorem

**Darboux's theorem** states that every symplectic manifold is locally standard: around every point there are coordinates in which $\omega = \sum_i dq^i \wedge dp_i$. Riemannian geometry has a local invariant, curvature, that distinguishes one metric from another; symplectic geometry has none beyond the dimension. All interesting symplectic structure is global: topology, the cohomology class of $\omega$ on a closed manifold, and rigidity phenomena such as non-squeezing (below). For mechanics this means that once canonical coordinates are chosen, all the physics is contained in the Hamiltonian function.

### Hamiltonian vector fields

Non-degeneracy makes $\omega$ an isomorphism between tangent vectors and 1-forms, $v \mapsto \iota_v \omega = \omega(v, \cdot)$. A function $H : M \to \mathbb{R}$ therefore determines a unique **Hamiltonian vector field** $X_H$ through

$$
\iota_{X_H}\, \omega = dH .
$$

Writing $X_H = a^i \partial_{q^i} + b_i \partial_{p_i}$ gives $\iota_{X_H}\omega = a^i\, dp_i - b_i\, dq^i$. Matching this with $dH = \frac{\partial H}{\partial q^i} dq^i + \frac{\partial H}{\partial p_i} dp_i$ yields Hamilton's equations:

$$
X_H = \sum_{i=1}^{n} \left( \frac{\partial H}{\partial p_i}\, \frac{\partial}{\partial q^i} - \frac{\partial H}{\partial q^i}\, \frac{\partial}{\partial p_i} \right), \qquad \dot{q}^i = \frac{\partial H}{\partial p_i}, \quad \dot{p}_i = -\frac{\partial H}{\partial q^i} .
$$

### Poisson brackets

The symplectic form induces the **Poisson bracket** of functions,

$$
\{f, g\} = \omega(X_f, X_g) = \sum_{i=1}^{n} \left( \frac{\partial f}{\partial q^i}\, \frac{\partial g}{\partial p_i} - \frac{\partial f}{\partial p_i}\, \frac{\partial g}{\partial q^i} \right) .
$$

It is bilinear, antisymmetric, and a derivation in each argument (Leibniz rule). Because $d\omega = 0$, it also satisfies the **Jacobi identity** $\{f, \{g, h\}\} + \{g, \{h, f\}\} + \{h, \{f, g\}\} = 0$. The evolution of any observable is

$$
\frac{df}{dt} = \{f, H\} + \frac{\partial f}{\partial t} ,
$$

so a time-independent $f$ is conserved exactly when $\{f, H\} = 0$. By the Jacobi identity, the bracket of two conserved quantities is also conserved (Poisson's theorem). Dirac's correspondence $\{f, g\} \to \frac{1}{i\hbar}[\hat f, \hat g]$ is the starting point of canonical quantization. Groenewold–van Hove shows it cannot hold exactly for all observables, which is why deformation and geometric quantization exist.

### Poisson manifolds

Many important systems have a Poisson bracket but no symplectic form. A **Poisson manifold** is a manifold with a bracket obeying all the properties above, which may be *degenerate*. Degenerate brackets have **Casimir functions** $C$ with $\{C, f\} = 0$ for every $f$. Casimirs are conserved by every Hamiltonian flow, and their level sets foliate the manifold into **symplectic leaves**, on each of which the dynamics is ordinary symplectic mechanics.

The standard example is the free rigid body in body-frame angular momentum $\Pi \in \mathbb{R}^3 \cong \mathfrak{so}(3)^*$, with the **Lie–Poisson bracket**

$$
\{F, G\}(\Pi) = -\,\Pi \cdot \left(\nabla F \times \nabla G\right), \qquad H = \frac{1}{2}\left(\frac{\Pi_1^2}{I_1} + \frac{\Pi_2^2}{I_2} + \frac{\Pi_3^2}{I_3}\right) .
$$

The equation $\dot F = \{F, H\}$ reproduces **Euler's equations** $\dot\Pi = \Pi \times \Omega$ with $\Omega_i = \Pi_i/I_i$. The Casimir $|\Pi|^2$ confines motion to spheres, which are the symplectic leaves. Intersecting these spheres with energy ellipsoids gives the familiar rigid-body orbits and explains the instability of rotation about the intermediate axis ([Rigid Body Dynamics](rigid-body-dynamics.html)). Ideal fluids, plasmas, and many reduced models have the same Lie–Poisson structure.

## Phase-space flow

### The flow is symplectic

The flow $\varphi_t$ of $X_H$ preserves $\omega$:

$$
\varphi_t^{*}\, \omega = \omega .
$$

The proof is one line using **Cartan's formula** $\mathcal{L}_X = d\,\iota_X + \iota_X\, d$:

$$
\mathcal{L}_{X_H}\, \omega = d(\iota_{X_H}\, \omega) + \iota_{X_H}(d\omega) = d(dH) + 0 = 0 .
$$

The first term vanishes because $d^2 = 0$ and the second because $\omega$ is closed. A Hamiltonian flow is therefore a one-parameter family of **symplectomorphisms**, which is the coordinate-free meaning of "canonical transformation." The converse holds locally: any vector field whose flow preserves $\omega$ is locally Hamiltonian, because $\mathcal{L}_X \omega = d(\iota_X \omega) = 0$ means $\iota_X\omega$ is closed, and closed forms are locally exact.

The pendulum at the top of the page is the simplest nonlinear example. Its curves are level sets of $H$, and the flow runs clockwise along them. Inner oscillations have shorter periods than outer ones, so a region that spans several level sets shears into a spiral without changing its area.

### Liouville's theorem

Because the flow preserves $\omega$, it also preserves the top exterior power, the **Liouville volume form**

$$
\Omega = \frac{(-1)^{n(n-1)/2}}{n!}\, \omega^{\wedge n} = dq^1 \wedge \cdots \wedge dq^n \wedge dp_1 \wedge \cdots \wedge dp_n .
$$

Hence $\varphi_t^{*}\Omega = \Omega$: **phase-space volume is conserved** (Liouville's theorem). An ensemble of initial conditions moves like an incompressible fluid. It may stretch and filament, drastically so in chaotic systems, but its volume never changes. The density $\rho$ obeys the **Liouville equation**

$$
\frac{\partial \rho}{\partial t} + \{\rho, H\} = 0 ,
$$

so $\rho$ is constant along trajectories. This is the foundation of classical statistical mechanics: any function of $H$ (and of other conserved quantities) is a stationary density, which leads to the microcanonical and canonical ensembles ([Statistical Mechanics](../statistical-mechanics/)).

### Poincaré integral invariants

The flow also preserves a hierarchy of lower-dimensional invariants. For each $k = 1, \ldots, n$, the integral of $\omega^{\wedge k}$ over any $2k$-dimensional surface carried along by the flow is constant. For $k = 1$, Stokes' theorem turns this into a loop integral,

$$
\oint_{\gamma_t} \sum_i p_i\, dq^i = \text{const}
$$

for any closed loop $\gamma_t$ transported by the flow. This is **Poincaré's integral invariant**. (The Poincaré–Cartan form $p\,dq - H\,dt$ extends it to loops whose points are taken at different times.) It is the origin of action variables $I = \frac{1}{2\pi}\oint p\, dq$ and of adiabatic invariance.

### Symplectic rigidity: non-squeezing

Symplectic maps preserve more than volume. **Gromov's non-squeezing theorem** (1985) states that a ball of radius $r$ in $\mathbb{R}^{2n}$ can be symplectically embedded in a cylinder $\{q_1^2 + p_1^2 < R^2\}$ only if $r \leq R$. A volume-preserving map could squeeze the ball into the cylinder by stretching it along the other directions; a symplectic map cannot. Physically, no Hamiltonian evolution can shrink the spread of an ensemble in any single conjugate pair $(q_i, p_i)$ below its initial projected area. This is a classical analogue of the uncertainty principle. Non-squeezing started modern **symplectic topology**. It also shows that "symplectic" is strictly stronger than "volume-preserving" when $n \geq 2$.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 336" role="img" aria-label="Projections of a four-dimensional ball onto its two conjugate planes under a symplectic and a merely volume-preserving map">
<text class="th" x="130" y="20" text-anchor="middle">Start: ball of radius 1</text><path class="grid" d="M62 100H198M130 36V164"/><ellipse class="w1" cx="130" cy="100" rx="30" ry="30"/><circle class="edge dash" cx="130" cy="100" r="30"/><text class="ti" x="202" y="105">q₁</text><text class="ti" x="182" y="50">p₁</text><text class="t2" x="32" y="58">area π</text><path class="grid" d="M62 240H198M130 176V304"/><ellipse class="w1" cx="130" cy="240" rx="30" ry="30"/><circle class="edge dash" cx="130" cy="240" r="30"/><text class="ti" x="202" y="245">q₂</text><text class="ti" x="182" y="190">p₂</text><text class="t2" x="32" y="198">area π</text><text class="th" x="365" y="20" text-anchor="middle">Symplectic squeeze</text><path class="grid" d="M297 100H433M365 36V164"/><ellipse class="w3" cx="365" cy="100" rx="15.0" ry="60"/><circle class="edge dash" cx="365" cy="100" r="30"/><text class="ti" x="437" y="105">q₁</text><text class="ti" x="417" y="50">p₁</text><text class="t2" x="267" y="58">area π</text><path class="grid" d="M297 240H433M365 176V304"/><ellipse class="w3" cx="365" cy="240" rx="30" ry="30"/><circle class="edge dash" cx="365" cy="240" r="30"/><text class="ti" x="437" y="245">q₂</text><text class="ti" x="417" y="190">p₂</text><text class="t2" x="267" y="198">area π</text><text class="th" x="600" y="20" text-anchor="middle">Volume-preserving only</text><path class="grid" d="M532 100H668M600 36V164"/><ellipse class="w2" cx="600" cy="100" rx="15.0" ry="15.0"/><circle class="edge dash" cx="600" cy="100" r="30"/><text class="ti" x="672" y="105">q₁</text><text class="ti" x="652" y="50">p₁</text><text class="t2" x="502" y="58">area π/4</text><path class="grid" d="M532 240H668M600 176V304"/><ellipse class="w2" cx="600" cy="240" rx="60" ry="60"/><circle class="edge dash" cx="600" cy="240" r="30"/><text class="ti" x="672" y="245">q₂</text><text class="ti" x="652" y="190">p₂</text><text class="t2" x="502" y="198">area 4π</text><text x="365" y="326" text-anchor="middle">allowed</text><text x="600" y="326" text-anchor="middle">forbidden to Hamiltonian flow</text>
</svg>
<figcaption>Shadows of a four-dimensional ball on the planes $(q_1, p_1)$ and $(q_2, p_2)$; dashed circles mark the start. Both maps keep the total volume. The middle one trades spread in $q_1$ for spread in $p_1$. The right-hand one shrinks a whole conjugate plane, which no Hamiltonian flow can do.</figcaption>
</figure>

## Lagrangian submanifolds and generating functions

A submanifold $L \subset M$ of dimension $n$ (half the phase-space dimension) is **Lagrangian** if $\omega$ vanishes on it, $\omega|_L = 0$. Examples:

- The **zero section** $\{p = 0\}$ and each **fiber** $\{q = q_0\}$ of $T^*Q$.
- The **graph of an exact 1-form**, $L = \{(q, \nabla S(q))\}$. Here $\theta|_L = dS$, so $\omega|_L = -d(dS) = 0$. Locally, every Lagrangian submanifold that projects nicely onto $Q$ has this form for some **generating function** $S$.
- The **graph of a symplectomorphism** $\phi : M \to M$, viewed as a Lagrangian submanifold of $M \times M$ with the form $\omega \ominus \omega$. This is why every canonical transformation has a generating function (of types $F_1$ to $F_4$) locally.

**Hamilton–Jacobi theory** is the study of Lagrangian submanifolds that are invariant under the flow. If $L = \operatorname{graph}(\nabla S)$ lies in an energy surface $H = E$, then

$$
H\!\left(q, \frac{\partial S}{\partial q}\right) = E ,
$$

and trajectories on $L$ are the characteristics of this PDE. Where the projection of $L$ to $Q$ folds over, $S$ becomes multivalued and the projected trajectories focus on **caustics**. In the semiclassical wavefunction $\psi \approx A\, e^{iS/\hbar}$, these folds produce the Maslov phase corrections that turn Bohr–Sommerfeld quantization into $\oint p\, dq = 2\pi\hbar\,(n + \tfrac{1}{2})$.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 300" role="img" aria-label="A curve of initial conditions shearing until it folds over, and the caustic its trajectories form in configuration space">
<path class="grid" d="M185.0 40V270M40 155.0H330"/><path class="axis" d="M40 40V270H330"/><text class="th" x="185" y="20" text-anchor="middle">Phase space (q, p)</text><text class="ti" x="185" y="290" text-anchor="middle">q</text><text class="ti" x="24" y="155" text-anchor="middle">p</text><path class="s1" d="M40.0 155.0L40.7 153.6L41.5 152.2L42.2 150.8L42.9 149.4L43.6 148.0L44.4 146.7L45.1 145.3L45.8 143.9L46.5 142.5L47.3 141.1L48.0 139.8L48.7 138.4L49.4 137.0L50.2 135.7L50.9 134.3L51.6 132.9L52.4 131.6L53.1 130.3L53.8 128.9L54.5 127.6L55.3 126.3L56.0 125.0L56.7 123.7L57.4 122.4L58.2 121.1L58.9 119.8L59.6 118.5L60.4 117.2L61.1 116.0L61.8 114.7L62.5 113.5L63.3 112.3L64.0 111.1L64.7 109.9L65.4 108.7L66.2 107.5L66.9 106.3L67.6 105.2L68.3 104.0L69.1 102.9L69.8 101.8L70.5 100.7L71.3 99.6L72.0 98.5L72.7 97.4L73.4 96.4L74.2 95.3L74.9 94.3L75.6 93.3L76.3 92.3L77.1 91.3L77.8 90.4L78.5 89.4L79.2 88.5L80.0 87.6L80.7 86.7L81.4 85.8L82.2 85.0L82.9 84.1L83.6 83.3L84.3 82.5L85.1 81.7L85.8 80.9L86.5 80.2L87.2 79.5L88.0 78.7L88.7 78.0L89.4 77.4L90.2 76.7L90.9 76.1L91.6 75.5L92.3 74.9L93.1 74.3L93.8 73.7L94.5 73.2L95.2 72.7L96.0 72.2L96.7 71.7L97.4 71.2L98.1 70.8L98.9 70.4L99.6 70.0L100.3 69.6L101.1 69.2L101.8 68.9L102.5 68.6L103.2 68.3L104.0 68.0L104.7 67.8L105.4 67.6L106.1 67.4L106.9 67.2L107.6 67.0L108.3 66.9L109.0 66.8L109.8 66.7L110.5 66.6L111.2 66.6L112.0 66.5L112.7 66.5L113.4 66.6L114.1 66.6L114.9 66.7L115.6 66.7L116.3 66.8L117.0 67.0L117.8 67.1L118.5 67.3L119.2 67.5L119.9 67.7L120.7 67.9L121.4 68.2L122.1 68.5L122.9 68.8L123.6 69.1L124.3 69.4L125.0 69.8L125.8 70.2L126.5 70.6L127.2 71.0L127.9 71.4L128.7 71.9L129.4 72.4L130.1 72.9L130.9 73.4L131.6 74.0L132.3 74.6L133.0 75.1L133.8 75.8L134.5 76.4L135.2 77.0L135.9 77.7L136.7 78.4L137.4 79.1L138.1 79.8L138.8 80.6L139.6 81.3L140.3 82.1L141.0 82.9L141.8 83.7L142.5 84.6L143.2 85.4L143.9 86.3L144.7 87.2L145.4 88.1L146.1 89.0L146.8 89.9L147.6 90.9L148.3 91.8L149.0 92.8L149.7 93.8L150.5 94.8L151.2 95.9L151.9 96.9L152.7 98.0L153.4 99.0L154.1 100.1L154.8 101.2L155.6 102.3L156.3 103.5L157.0 104.6L157.7 105.7L158.5 106.9L159.2 108.1L159.9 109.3L160.7 110.5L161.4 111.7L162.1 112.9L162.8 114.1L163.6 115.4L164.3 116.6L165.0 117.9L165.7 119.1L166.5 120.4L167.2 121.7L167.9 123.0L168.6 124.3L169.4 125.6L170.1 126.9L170.8 128.3L171.6 129.6L172.3 130.9L173.0 132.3L173.7 133.6L174.5 135.0L175.2 136.3L175.9 137.7L176.6 139.1L177.4 140.4L178.1 141.8L178.8 143.2L179.5 144.6L180.3 146.0L181.0 147.3L181.7 148.7L182.5 150.1L183.2 151.5L183.9 152.9L184.6 154.3L185.4 155.7L186.1 157.1L186.8 158.5L187.5 159.9L188.3 161.3L189.0 162.7L189.7 164.0L190.5 165.4L191.2 166.8L191.9 168.2L192.6 169.6L193.4 170.9L194.1 172.3L194.8 173.7L195.5 175.0L196.3 176.4L197.0 177.7L197.7 179.1L198.4 180.4L199.2 181.7L199.9 183.1L200.6 184.4L201.4 185.7L202.1 187.0L202.8 188.3L203.5 189.6L204.3 190.9L205.0 192.1L205.7 193.4L206.4 194.6L207.2 195.9L207.9 197.1L208.6 198.3L209.3 199.5L210.1 200.7L210.8 201.9L211.5 203.1L212.3 204.3L213.0 205.4L213.7 206.5L214.4 207.7L215.2 208.8L215.9 209.9L216.6 211.0L217.3 212.0L218.1 213.1L218.8 214.1L219.5 215.2L220.3 216.2L221.0 217.2L221.7 218.2L222.4 219.1L223.2 220.1L223.9 221.0L224.6 221.9L225.3 222.8L226.1 223.7L226.8 224.6L227.5 225.4L228.2 226.3L229.0 227.1L229.7 227.9L230.4 228.7L231.2 229.4L231.9 230.2L232.6 230.9L233.3 231.6L234.1 232.3L234.8 233.0L235.5 233.6L236.2 234.2L237.0 234.9L237.7 235.4L238.4 236.0L239.1 236.6L239.9 237.1L240.6 237.6L241.3 238.1L242.1 238.6L242.8 239.0L243.5 239.4L244.2 239.8L245.0 240.2L245.7 240.6L246.4 240.9L247.1 241.2L247.9 241.5L248.6 241.8L249.3 242.1L250.1 242.3L250.8 242.5L251.5 242.7L252.2 242.9L253.0 243.0L253.7 243.2L254.4 243.3L255.1 243.3L255.9 243.4L256.6 243.4L257.3 243.5L258.0 243.5L258.8 243.4L259.5 243.4L260.2 243.3L261.0 243.2L261.7 243.1L262.4 243.0L263.1 242.8L263.9 242.6L264.6 242.4L265.3 242.2L266.0 242.0L266.8 241.7L267.5 241.4L268.2 241.1L268.9 240.8L269.7 240.4L270.4 240.0L271.1 239.6L271.9 239.2L272.6 238.8L273.3 238.3L274.0 237.8L274.8 237.3L275.5 236.8L276.2 236.3L276.9 235.7L277.7 235.1L278.4 234.5L279.1 233.9L279.8 233.3L280.6 232.6L281.3 232.0L282.0 231.3L282.8 230.5L283.5 229.8L284.2 229.1L284.9 228.3L285.7 227.5L286.4 226.7L287.1 225.9L287.8 225.0L288.6 224.2L289.3 223.3L290.0 222.4L290.8 221.5L291.5 220.6L292.2 219.6L292.9 218.7L293.7 217.7L294.4 216.7L295.1 215.7L295.8 214.7L296.6 213.6L297.3 212.6L298.0 211.5L298.7 210.4L299.5 209.3L300.2 208.2L300.9 207.1L301.7 206.0L302.4 204.8L303.1 203.7L303.8 202.5L304.6 201.3L305.3 200.1L306.0 198.9L306.7 197.7L307.5 196.5L308.2 195.3L308.9 194.0L309.6 192.8L310.4 191.5L311.1 190.2L311.8 188.9L312.6 187.6L313.3 186.3L314.0 185.0L314.7 183.7L315.5 182.4L316.2 181.1L316.9 179.7L317.6 178.4L318.4 177.1L319.1 175.7L319.8 174.3L320.6 173.0L321.3 171.6L322.0 170.2L322.7 168.9L323.5 167.5L324.2 166.1L324.9 164.7L325.6 163.3L326.4 162.0L327.1 160.6L327.8 159.2L328.5 157.8L329.3 156.4L330.0 155.0"/><path class="s2" d="M40.0 155.0L41.5 153.6L42.9 152.2L44.4 150.8L45.8 149.4L47.3 148.0L48.7 146.7L50.2 145.3L51.6 143.9L53.1 142.5L54.5 141.1L56.0 139.8L57.4 138.4L58.8 137.0L60.3 135.7L61.7 134.3L63.1 132.9L64.6 131.6L66.0 130.3L67.4 128.9L68.8 127.6L70.2 126.3L71.7 125.0L73.1 123.7L74.5 122.4L75.9 121.1L77.3 119.8L78.7 118.5L80.0 117.2L81.4 116.0L82.8 114.7L84.2 113.5L85.5 112.3L86.9 111.1L88.3 109.9L89.6 108.7L91.0 107.5L92.3 106.3L93.6 105.2L94.9 104.0L96.3 102.9L97.6 101.8L98.9 100.7L100.2 99.6L101.5 98.5L102.7 97.4L104.0 96.4L105.3 95.3L106.5 94.3L107.8 93.3L109.0 92.3L110.3 91.3L111.5 90.4L112.7 89.4L113.9 88.5L115.1 87.6L116.3 86.7L117.5 85.8L118.7 85.0L119.9 84.1L121.0 83.3L122.2 82.5L123.3 81.7L124.4 80.9L125.5 80.2L126.7 79.5L127.8 78.7L128.8 78.0L129.9 77.4L131.0 76.7L132.1 76.1L133.1 75.5L134.1 74.9L135.2 74.3L136.2 73.7L137.2 73.2L138.2 72.7L139.2 72.2L140.2 71.7L141.1 71.2L142.1 70.8L143.0 70.4L144.0 70.0L144.9 69.6L145.8 69.2L146.7 68.9L147.6 68.6L148.5 68.3L149.3 68.0L150.2 67.8L151.0 67.6L151.9 67.4L152.7 67.2L153.5 67.0L154.3 66.9L155.1 66.8L155.8 66.7L156.6 66.6L157.4 66.6L158.1 66.5L158.8 66.5L159.6 66.6L160.3 66.6L161.0 66.7L161.6 66.7L162.3 66.8L163.0 67.0L163.6 67.1L164.3 67.3L164.9 67.5L165.5 67.7L166.1 67.9L166.7 68.2L167.3 68.5L167.9 68.8L168.4 69.1L169.0 69.4L169.5 69.8L170.0 70.2L170.5 70.6L171.0 71.0L171.5 71.4L172.0 71.9L172.5 72.4L173.0 72.9L173.4 73.4L173.8 74.0L174.3 74.6L174.7 75.1L175.1 75.8L175.5 76.4L175.9 77.0L176.3 77.7L176.6 78.4L177.0 79.1L177.3 79.8L177.7 80.6L178.0 81.3L178.3 82.1L178.6 82.9L178.9 83.7L179.2 84.6L179.5 85.4L179.8 86.3L180.1 87.2L180.3 88.1L180.6 89.0L180.8 89.9L181.0 90.9L181.3 91.8L181.5 92.8L181.7 93.8L181.9 94.8L182.1 95.9L182.2 96.9L182.4 98.0L182.6 99.0L182.7 100.1L182.9 101.2L183.0 102.3L183.2 103.5L183.3 104.6L183.4 105.7L183.6 106.9L183.7 108.1L183.8 109.3L183.9 110.5L184.0 111.7L184.1 112.9L184.2 114.1L184.2 115.4L184.3 116.6L184.4 117.9L184.4 119.1L184.5 120.4L184.6 121.7L184.6 123.0L184.7 124.3L184.7 125.6L184.7 126.9L184.8 128.3L184.8 129.6L184.8 130.9L184.9 132.3L184.9 133.6L184.9 135.0L184.9 136.3L184.9 137.7L185.0 139.1L185.0 140.4L185.0 141.8L185.0 143.2L185.0 144.6L185.0 146.0L185.0 147.3L185.0 148.7L185.0 150.1L185.0 151.5L185.0 152.9L185.0 154.3L185.0 155.7L185.0 157.1L185.0 158.5L185.0 159.9L185.0 161.3L185.0 162.7L185.0 164.0L185.0 165.4L185.0 166.8L185.0 168.2L185.0 169.6L185.0 170.9L185.1 172.3L185.1 173.7L185.1 175.0L185.1 176.4L185.1 177.7L185.2 179.1L185.2 180.4L185.2 181.7L185.3 183.1L185.3 184.4L185.3 185.7L185.4 187.0L185.4 188.3L185.5 189.6L185.6 190.9L185.6 192.1L185.7 193.4L185.8 194.6L185.8 195.9L185.9 197.1L186.0 198.3L186.1 199.5L186.2 200.7L186.3 201.9L186.4 203.1L186.6 204.3L186.7 205.4L186.8 206.5L187.0 207.7L187.1 208.8L187.3 209.9L187.4 211.0L187.6 212.0L187.8 213.1L187.9 214.1L188.1 215.2L188.3 216.2L188.5 217.2L188.7 218.2L189.0 219.1L189.2 220.1L189.4 221.0L189.7 221.9L189.9 222.8L190.2 223.7L190.5 224.6L190.8 225.4L191.1 226.3L191.4 227.1L191.7 227.9L192.0 228.7L192.3 229.4L192.7 230.2L193.0 230.9L193.4 231.6L193.7 232.3L194.1 233.0L194.5 233.6L194.9 234.2L195.3 234.9L195.7 235.4L196.2 236.0L196.6 236.6L197.0 237.1L197.5 237.6L198.0 238.1L198.5 238.6L199.0 239.0L199.5 239.4L200.0 239.8L200.5 240.2L201.0 240.6L201.6 240.9L202.1 241.2L202.7 241.5L203.3 241.8L203.9 242.1L204.5 242.3L205.1 242.5L205.7 242.7L206.4 242.9L207.0 243.0L207.7 243.2L208.4 243.3L209.0 243.3L209.7 243.4L210.4 243.4L211.2 243.5L211.9 243.5L212.6 243.4L213.4 243.4L214.2 243.3L214.9 243.2L215.7 243.1L216.5 243.0L217.3 242.8L218.1 242.6L219.0 242.4L219.8 242.2L220.7 242.0L221.5 241.7L222.4 241.4L223.3 241.1L224.2 240.8L225.1 240.4L226.0 240.0L227.0 239.6L227.9 239.2L228.9 238.8L229.8 238.3L230.8 237.8L231.8 237.3L232.8 236.8L233.8 236.3L234.8 235.7L235.9 235.1L236.9 234.5L237.9 233.9L239.0 233.3L240.1 232.6L241.2 232.0L242.2 231.3L243.3 230.5L244.5 229.8L245.6 229.1L246.7 228.3L247.8 227.5L249.0 226.7L250.1 225.9L251.3 225.0L252.5 224.2L253.7 223.3L254.9 222.4L256.1 221.5L257.3 220.6L258.5 219.6L259.7 218.7L261.0 217.7L262.2 216.7L263.5 215.7L264.7 214.7L266.0 213.6L267.3 212.6L268.5 211.5L269.8 210.4L271.1 209.3L272.4 208.2L273.7 207.1L275.1 206.0L276.4 204.8L277.7 203.7L279.0 202.5L280.4 201.3L281.7 200.1L283.1 198.9L284.5 197.7L285.8 196.5L287.2 195.3L288.6 194.0L290.0 192.8L291.3 191.5L292.7 190.2L294.1 188.9L295.5 187.6L296.9 186.3L298.3 185.0L299.8 183.7L301.2 182.4L302.6 181.1L304.0 179.7L305.4 178.4L306.9 177.1L308.3 175.7L309.7 174.3L311.2 173.0L312.6 171.6L314.0 170.2L315.5 168.9L316.9 167.5L318.4 166.1L319.8 164.7L321.3 163.3L322.7 162.0L324.2 160.6L325.6 159.2L327.1 157.8L328.5 156.4L330.0 155.0"/><path class="s3" d="M40.0 155.0L42.3 153.6L44.7 152.2L47.0 150.8L49.3 149.4L51.6 148.0L53.9 146.7L56.3 145.3L58.6 143.9L60.9 142.5L63.2 141.1L65.5 139.8L67.8 138.4L70.1 137.0L72.4 135.7L74.7 134.3L76.9 132.9L79.2 131.6L81.5 130.3L83.7 128.9L86.0 127.6L88.2 126.3L90.5 125.0L92.7 123.7L94.9 122.4L97.1 121.1L99.3 119.8L101.5 118.5L103.7 117.2L105.9 116.0L108.0 114.7L110.2 113.5L112.3 112.3L114.4 111.1L116.5 109.9L118.6 108.7L120.7 107.5L122.8 106.3L124.8 105.2L126.9 104.0L128.9 102.9L130.9 101.8L132.9 100.7L134.9 99.6L136.8 98.5L138.8 97.4L140.7 96.4L142.6 95.3L144.5 94.3L146.4 93.3L148.3 92.3L150.1 91.3L152.0 90.4L153.8 89.4L155.6 88.5L157.3 87.6L159.1 86.7L160.8 85.8L162.5 85.0L164.2 84.1L165.9 83.3L167.6 82.5L169.2 81.7L170.8 80.9L172.4 80.2L174.0 79.5L175.5 78.7L177.0 78.0L178.5 77.4L180.0 76.7L181.5 76.1L182.9 75.5L184.3 74.9L185.7 74.3L187.1 73.7L188.4 73.2L189.8 72.7L191.1 72.2L192.3 71.7L193.6 71.2L194.8 70.8L196.0 70.4L197.2 70.0L198.4 69.6L199.5 69.2L200.6 68.9L201.7 68.6L202.7 68.3L203.8 68.0L204.8 67.8L205.8 67.6L206.7 67.4L207.7 67.2L208.6 67.0L209.4 66.9L210.3 66.8L211.1 66.7L211.9 66.6L212.7 66.6L213.5 66.5L214.2 66.5L214.9 66.6L215.6 66.6L216.3 66.7L216.9 66.7L217.5 66.8L218.1 67.0L218.6 67.1L219.2 67.3L219.7 67.5L220.2 67.7L220.6 67.9L221.1 68.2L221.5 68.5L221.9 68.8L222.2 69.1L222.5 69.4L222.9 69.8L223.1 70.2L223.4 70.6L223.6 71.0L223.9 71.4L224.0 71.9L224.2 72.4L224.4 72.9L224.5 73.4L224.6 74.0L224.6 74.6L224.7 75.1L224.7 75.8L224.7 76.4L224.7 77.0L224.7 77.7L224.6 78.4L224.5 79.1L224.4 79.8L224.3 80.6L224.1 81.3L224.0 82.1L223.8 82.9L223.6 83.7L223.3 84.6L223.1 85.4L222.8 86.3L222.5 87.2L222.2 88.1L221.9 89.0L221.5 89.9L221.2 90.9L220.8 91.8L220.4 92.8L220.0 93.8L219.5 94.8L219.1 95.9L218.6 96.9L218.1 98.0L217.6 99.0L217.1 100.1L216.6 101.2L216.0 102.3L215.5 103.5L214.9 104.6L214.3 105.7L213.7 106.9L213.1 108.1L212.4 109.3L211.8 110.5L211.1 111.7L210.4 112.9L209.7 114.1L209.1 115.4L208.3 116.6L207.6 117.9L206.9 119.1L206.2 120.4L205.4 121.7L204.6 123.0L203.9 124.3L203.1 125.6L202.3 126.9L201.5 128.3L200.7 129.6L199.9 130.9L199.1 132.3L198.3 133.6L197.4 135.0L196.6 136.3L195.8 137.7L194.9 139.1L194.1 140.4L193.2 141.8L192.4 143.2L191.5 144.6L190.7 146.0L189.8 147.3L188.9 148.7L188.0 150.1L187.2 151.5L186.3 152.9L185.4 154.3L184.6 155.7L183.7 157.1L182.8 158.5L182.0 159.9L181.1 161.3L180.2 162.7L179.3 164.0L178.5 165.4L177.6 166.8L176.8 168.2L175.9 169.6L175.1 170.9L174.2 172.3L173.4 173.7L172.6 175.0L171.7 176.4L170.9 177.7L170.1 179.1L169.3 180.4L168.5 181.7L167.7 183.1L166.9 184.4L166.1 185.7L165.4 187.0L164.6 188.3L163.8 189.6L163.1 190.9L162.4 192.1L161.7 193.4L160.9 194.6L160.3 195.9L159.6 197.1L158.9 198.3L158.2 199.5L157.6 200.7L156.9 201.9L156.3 203.1L155.7 204.3L155.1 205.4L154.5 206.5L154.0 207.7L153.4 208.8L152.9 209.9L152.4 211.0L151.9 212.0L151.4 213.1L150.9 214.1L150.5 215.2L150.0 216.2L149.6 217.2L149.2 218.2L148.8 219.1L148.5 220.1L148.1 221.0L147.8 221.9L147.5 222.8L147.2 223.7L146.9 224.6L146.7 225.4L146.4 226.3L146.2 227.1L146.0 227.9L145.9 228.7L145.7 229.4L145.6 230.2L145.5 230.9L145.4 231.6L145.3 232.3L145.3 233.0L145.3 233.6L145.3 234.2L145.3 234.9L145.4 235.4L145.4 236.0L145.5 236.6L145.6 237.1L145.8 237.6L146.0 238.1L146.1 238.6L146.4 239.0L146.6 239.4L146.9 239.8L147.1 240.2L147.5 240.6L147.8 240.9L148.1 241.2L148.5 241.5L148.9 241.8L149.4 242.1L149.8 242.3L150.3 242.5L150.8 242.7L151.4 242.9L151.9 243.0L152.5 243.2L153.1 243.3L153.7 243.3L154.4 243.4L155.1 243.4L155.8 243.5L156.5 243.5L157.3 243.4L158.1 243.4L158.9 243.3L159.7 243.2L160.6 243.1L161.4 243.0L162.3 242.8L163.3 242.6L164.2 242.4L165.2 242.2L166.2 242.0L167.3 241.7L168.3 241.4L169.4 241.1L170.5 240.8L171.6 240.4L172.8 240.0L174.0 239.6L175.2 239.2L176.4 238.8L177.7 238.3L178.9 237.8L180.2 237.3L181.6 236.8L182.9 236.3L184.3 235.7L185.7 235.1L187.1 234.5L188.5 233.9L190.0 233.3L191.5 232.6L193.0 232.0L194.5 231.3L196.0 230.5L197.6 229.8L199.2 229.1L200.8 228.3L202.4 227.5L204.1 226.7L205.8 225.9L207.5 225.0L209.2 224.2L210.9 223.3L212.7 222.4L214.4 221.5L216.2 220.6L218.0 219.6L219.9 218.7L221.7 217.7L223.6 216.7L225.5 215.7L227.4 214.7L229.3 213.6L231.2 212.6L233.2 211.5L235.1 210.4L237.1 209.3L239.1 208.2L241.1 207.1L243.1 206.0L245.2 204.8L247.2 203.7L249.3 202.5L251.4 201.3L253.5 200.1L255.6 198.9L257.7 197.7L259.8 196.5L262.0 195.3L264.1 194.0L266.3 192.8L268.5 191.5L270.7 190.2L272.9 188.9L275.1 187.6L277.3 186.3L279.5 185.0L281.8 183.7L284.0 182.4L286.3 181.1L288.5 179.7L290.8 178.4L293.1 177.1L295.3 175.7L297.6 174.3L299.9 173.0L302.2 171.6L304.5 170.2L306.8 168.9L309.1 167.5L311.4 166.1L313.7 164.7L316.1 163.3L318.4 162.0L320.7 160.6L323.0 159.2L325.3 157.8L327.7 156.4L330.0 155.0"/><circle class="f3" cx="145.3" cy="233.8" r="5"/><path class="edge dash" d="M145.3 233.8L145.3 270.0"/><circle class="f3" cx="224.7" cy="76.2" r="5"/><path class="edge dash" d="M224.7 76.2L224.7 270.0"/><text x="110" y="59" text-anchor="middle">t = 0</text><text x="179" y="59" text-anchor="middle">t = 1</text><text x="254" y="59" text-anchor="middle">t = 2.2</text><path class="axis" d="M400 40V270H700"/><text class="th" x="550" y="20" text-anchor="middle">Trajectories in configuration space</text><text class="ti" x="550" y="290" text-anchor="middle">q</text><text class="ti" x="386" y="155" text-anchor="middle">t</text><path class="grid" d="M406.8 270.0L427.0 40.0"/><path class="grid" d="M413.9 270.0L455.1 40.0"/><path class="grid" d="M421.1 270.0L482.3 40.0"/><path class="grid" d="M428.2 270.0L508.1 40.0"/><path class="grid" d="M435.4 270.0L532.2 40.0"/><path class="grid" d="M442.6 270.0L554.0 40.0"/><path class="grid" d="M449.7 270.0L573.4 40.0"/><path class="grid" d="M456.9 270.0L590.0 40.0"/><path class="grid" d="M464.1 270.0L603.5 40.0"/><path class="grid" d="M471.2 270.0L614.0 40.0"/><path class="grid" d="M478.4 270.0L621.3 40.0"/><path class="grid" d="M485.5 270.0L625.3 40.0"/><path class="grid" d="M492.7 270.0L626.2 40.0"/><path class="grid" d="M499.9 270.0L624.1 40.0"/><path class="grid" d="M507.0 270.0L619.2 40.0"/><path class="grid" d="M514.2 270.0L611.8 40.0"/><path class="grid" d="M521.4 270.0L602.2 40.0"/><path class="grid" d="M528.5 270.0L590.8 40.0"/><path class="grid" d="M535.7 270.0L578.0 40.0"/><path class="grid" d="M542.8 270.0L564.2 40.0"/><path class="grid" d="M550.0 270.0L550.0 40.0"/><path class="grid" d="M557.2 270.0L535.8 40.0"/><path class="grid" d="M564.3 270.0L522.0 40.0"/><path class="grid" d="M571.5 270.0L509.2 40.0"/><path class="grid" d="M578.6 270.0L497.8 40.0"/><path class="grid" d="M585.8 270.0L488.2 40.0"/><path class="grid" d="M593.0 270.0L480.8 40.0"/><path class="grid" d="M600.1 270.0L475.9 40.0"/><path class="grid" d="M607.3 270.0L473.8 40.0"/><path class="grid" d="M614.5 270.0L474.7 40.0"/><path class="grid" d="M621.6 270.0L478.7 40.0"/><path class="grid" d="M628.8 270.0L486.0 40.0"/><path class="grid" d="M635.9 270.0L496.5 40.0"/><path class="grid" d="M643.1 270.0L510.0 40.0"/><path class="grid" d="M650.3 270.0L526.6 40.0"/><path class="grid" d="M657.4 270.0L546.0 40.0"/><path class="grid" d="M664.6 270.0L567.8 40.0"/><path class="grid" d="M671.8 270.0L591.9 40.0"/><path class="grid" d="M678.9 270.0L617.7 40.0"/><path class="grid" d="M686.1 270.0L644.9 40.0"/><path class="grid" d="M693.2 270.0L673.0 40.0"/><path class="s2" d="M473.7 40.0L475.3 42.6L476.8 45.2L478.3 47.8L479.8 50.4L481.3 53.0L482.8 55.6L484.4 58.2L485.9 60.8L487.4 63.4L488.9 66.0L490.4 68.6L491.9 71.2L493.3 73.8L494.8 76.4L496.3 79.0L497.8 81.6L499.3 84.2L500.8 86.8L502.2 89.4L503.7 92.0L505.1 94.6L506.6 97.2L508.0 99.8L509.5 102.4L510.9 105.0L512.3 107.6L513.8 110.2L515.2 112.8L516.6 115.4L518.0 118.0L519.4 120.6L520.8 123.2L522.2 125.8L523.5 128.4L524.9 131.0L526.2 133.6L527.6 136.2L528.9 138.8L530.2 141.4L531.5 144.0L532.7 146.6L534.0 149.2L535.3 151.8L536.5 154.4L537.7 156.9L538.9 159.5L540.0 162.1L541.1 164.7L542.2 167.3L543.3 169.9L544.3 172.5L545.3 175.1L546.2 177.7L547.1 180.3L547.9 182.9L548.6 185.5L549.2 188.1L549.7 190.7L550.0 193.3L550.0 193.3L550.3 190.7L550.8 188.1L551.4 185.5L552.1 182.9L552.9 180.3L553.8 177.7L554.7 175.1L555.7 172.5L556.7 169.9L557.8 167.3L558.9 164.7L560.0 162.1L561.1 159.5L562.3 156.9L563.5 154.4L564.7 151.8L566.0 149.2L567.3 146.6L568.5 144.0L569.8 141.4L571.1 138.8L572.4 136.2L573.8 133.6L575.1 131.0L576.5 128.4L577.8 125.8L579.2 123.2L580.6 120.6L582.0 118.0L583.4 115.4L584.8 112.8L586.2 110.2L587.7 107.6L589.1 105.0L590.5 102.4L592.0 99.8L593.4 97.2L594.9 94.6L596.3 92.0L597.8 89.4L599.2 86.8L600.7 84.2L602.2 81.6L603.7 79.0L605.2 76.4L606.7 73.8L608.1 71.2L609.6 68.6L611.1 66.0L612.6 63.4L614.1 60.8L615.6 58.2L617.2 55.6L618.7 53.0L620.2 50.4L621.7 47.8L623.2 45.2L624.7 42.6L626.3 40.0"/><path class="s3 dash" d="M400.0 101.3L700.0 101.3"/><text class="t2" x="404" y="95">t = 2.2</text><circle class="f2" cx="550.0" cy="193.3" r="5"/><text class="t2" x="562" y="209">first focus, t = 1</text><text x="638" y="61">caustic</text>
</svg>
<figcaption>Free particles of unit mass released with $p = -\sin q$. The Lagrangian curve only shears, but once it folds over $q$ (dots), three branches of $S$ coexist at one point and neighbouring trajectories cross along a caustic.</figcaption>
</figure>

## Integrable systems

A Hamiltonian system on a $2n$-dimensional symplectic manifold is **Liouville integrable** if it has $n$ conserved quantities $F_1 = H, F_2, \ldots, F_n$ that are functionally independent and **in involution**, $\{F_i, F_j\} = 0$.

**Arnold–Liouville theorem.** If a level set $M_f = \{F_i = f_i\}$ of an integrable system is compact and connected, then:

1. $M_f$ is diffeomorphic to an $n$-torus $T^n$, and it is a Lagrangian submanifold;
2. a neighborhood of it has **action–angle coordinates** $(I, \theta)$, with $\omega = \sum_i d\theta^i \wedge dI_i$, in which $H = H(I)$;
3. the motion is linear on each torus, $\theta(t) = \theta(0) + \omega(I)\, t$ with $\omega(I) = \partial H/\partial I$.

The actions are computed as loop integrals of the tautological form over a basis of cycles $\gamma_i$ on the torus:

$$
I_i = \frac{1}{2\pi} \oint_{\gamma_i} \sum_j p_j\, dq^j .
$$

Examples include the harmonic oscillator, the Kepler problem, the Euler and Lagrange tops, geodesic flow on an ellipsoid, and infinite-dimensional systems such as the KdV equation. Integrability is exceptional: a generic perturbation destroys it. What survives is described by **KAM theory**, and what breaks becomes chaos; see [Chaos &amp; Nonlinear Dynamics](chaos-and-computational.html#hamiltonian-chaos-and-kam-theory).

## Symmetry, momentum maps, and reduction

### Momentum maps

Let a Lie group $G$ act on $(M, \omega)$ by symplectomorphisms. Each element $\xi$ of the Lie algebra $\mathfrak{g}$ generates a vector field $\xi_M$. The action has a **momentum map** $J : M \to \mathfrak{g}^*$ if each $\xi_M$ is Hamiltonian, with Hamiltonian function $\langle J, \xi \rangle$:

$$
\iota_{\xi_M}\, \omega = d\langle J, \xi \rangle .
$$

**Noether's theorem** in this language: if $H$ is $G$-invariant, then $\{ \langle J, \xi\rangle, H\} = -\,dH(\xi_M) = 0$, so $J$ is conserved by the flow. The momentum map collects all of the symmetry's conserved charges into one object.

| Symmetry group acting on $T^*\mathbb{R}^3$ (or $T^*\mathbb{R}^{3N}$) | Momentum map $J$ | Conserved quantity |
|---|---|---|
| Translations $\mathbb{R}^3$ | $\sum_a \mathbf{p}_a$ | Linear momentum |
| Rotations $SO(3)$ | $\sum_a \mathbf{q}_a \times \mathbf{p}_a$ | Angular momentum |
| Galilean boosts (with time) | $\sum_a (m_a \mathbf{q}_a - t\,\mathbf{p}_a)$ | Center-of-mass motion |
| Phase rotation $U(1)$ of an oscillator | $\tfrac{1}{2}(q^2 + p^2)$ | Action (particle number after quantization) |
| Time translation (extended phase space) | $H$ | Energy |

### Reduction

Conserved momenta allow the symmetric degrees of freedom to be eliminated. **Marsden–Weinstein (symplectic) reduction** fixes the momentum at a value $\mu$ and quotients by the subgroup $G_\mu$ that preserves it:

$$
M_\mu = J^{-1}(\mu) / G_\mu .
$$

Under regularity conditions $M_\mu$ is a symplectic manifold of dimension $\dim M - \dim G - \dim G_\mu$, and the dynamics of $H$ descends to it.

```mermaid
flowchart LR
    A["Phase space M<br/>dim 2n, symmetry G"] -->|"fix momentum<br/>J = mu"| B["Level set J^-1(mu)<br/>invariant under the flow"]
    B -->|"quotient by the<br/>isotropy group G_mu"| C["Reduced space M_mu<br/>symplectic, smaller"]
    C -->|"solve the reduced dynamics,<br/>then reconstruct"| D["Full motion =<br/>reduced motion + drift along G<br/>(dynamic + geometric phase)"]
```

Reduction is the geometric form of the textbook practice of using conserved quantities to lower the order of the equations:

- **Central-force motion.** Reducing by rotations at fixed angular momentum $\ell$ leaves one-dimensional radial motion in the effective potential $V(r) + \ell^2/2mr^2$.
- **Rigid body.** Reducing $T^*SO(3)$ by $SO(3)$ leaves $\mathfrak{so}(3)^*$ with its Lie–Poisson bracket. The reduced symplectic spaces are the **coadjoint orbits**, spheres $|\Pi| = \text{const}$, which carry the Kirillov–Kostant–Souriau symplectic form.
- **Restricted three-body problem.** Moving to the rotating frame removes the uniform rotation and leaves the Jacobi integral.
- **Gauge theories.** Gauss's law is the momentum-map constraint $J = 0$ of the gauge group, and the physical phase space is the reduced space.

When a reduced solution is lifted back to the full space, the motion along the group orbit contains a *dynamic* part and a *geometric* part. The geometric part depends only on the path in the reduced space. This is the mechanical origin of geometric phases, discussed next.

## Connections and mechanical gauge theory

When the configuration space is a bundle over a **shape space**, for example the orientation of a deformable body over its internal shape, mechanics acquires a gauge structure. A **connection 1-form** $A$ splits every motion into a *vertical* part (a rigid motion along the fiber) and a *horizontal* part (a change of shape). For a free body with zero angular momentum, conservation of momentum is exactly the statement that the motion is horizontal, and $A$ is the **mechanical connection** determined by the inertia tensor. Its **curvature**

$$
F = dA + A \wedge A
$$

measures the failure of horizontal loops to close. A closed loop in shape space generally produces a net displacement along the fiber, the **holonomy**, equal to the integral of the curvature over the enclosed region of shape space (to leading order for small loops).

This is how a falling cat rights itself with zero angular momentum: it executes a cyclic change of shape, and the curvature of the mechanical connection converts that loop into a net rotation. Astronauts and divers use the same mechanism to reorient in flight. Microorganisms swimming at low Reynolds number exploit the analogous connection defined by viscous drag (Shapere and Wilczek, 1989): only the geometry of the stroke matters, not its speed. The mathematics is that of Yang–Mills gauge theory, with the shape-space loop playing the role of a Wilson loop.

## Geometric phases

### Berry phase

A quantum eigenstate $|n(R)\rangle$ of a Hamiltonian that depends on slowly varying parameters $R$, carried adiabatically around a closed loop $C$ in parameter space, returns to itself up to a phase. Besides the dynamical phase $-\frac{1}{\hbar}\int E_n\, dt$, it acquires the **Berry phase**

$$
\gamma_n = \oint_C \mathbf{A}_n \cdot d\mathbf{R}, \qquad \mathbf{A}_n(\mathbf{R}) = i\,\langle n(\mathbf{R}) | \nabla_{\mathbf{R}}\, n(\mathbf{R}) \rangle ,
$$

where $\mathbf{A}_n$ is the (real) **Berry connection**. By Stokes' theorem the phase is the flux of the **Berry curvature** $\mathbf{F}_n = \nabla_{\mathbf{R}} \times \mathbf{A}_n$ through any surface $S$ bounded by $C$:

$$
\gamma_n = \iint_S \mathbf{F}_n \cdot d\mathbf{S} .
$$

The phase depends only on the geometry of the loop, not on how fast it is traversed, provided the traversal is adiabatic. A spin-$s$ particle in a magnetic field whose direction traces a loop gets $\gamma = -m_s\, \Omega_C$, where $\Omega_C$ is the solid angle the loop subtends and $m_s$ is the spin component along the field. Berry curvature is central in modern condensed matter physics: it underlies the anomalous and quantum Hall effects and the topological invariants (Chern numbers) of band structures ([Condensed Matter](../condensed-matter/)).

### Hannay angle

The classical counterpart, found by Hannay (1985), concerns integrable systems with slowly varying parameters. The actions $I$ are adiabatic invariants. After a closed loop in parameter space, the angle variables have advanced by the dynamical amount $\int \omega(I, R)\, dt$ plus an extra geometric shift, the **Hannay angle**:

$$
\Delta\theta_{\text{H}} = -\frac{\partial}{\partial I} \oint_C \mathbf{A}^{\text{cl}}(I, \mathbf{R}) \cdot d\mathbf{R}, \qquad \mathbf{A}^{\text{cl}} = \left\langle p\, \nabla_{\mathbf{R}}\, q \right\rangle_{\theta} ,
$$

where $\langle \cdot \rangle_\theta$ denotes the average over the torus with fixed $I$. Berry showed that the two are related semiclassically, $\Delta\theta_{\text{H}} = -\partial \gamma_n / \partial n$ with $I = (n + \tfrac12)\hbar$: the classical angle shift is the rate of change of the quantum phase with quantum number.

### Foucault pendulum

The best-known classical geometric phase is the **Foucault pendulum**. As the Earth rotates, the pendulum's swing plane is parallel-transported around the circle of latitude $\phi$. Relative to the ground, the swing plane rotates clockwise in the Northern Hemisphere by

$$
\Delta\theta = 2\pi \sin\phi
$$

per sidereal day. In Paris ($\phi = 48.85°$) that is 271° per day, or a full turn in 31.8 hours, which is what Foucault's 1851 demonstration showed.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 325" role="img" aria-label="Parallel transport of a pendulum swing direction around a latitude circle, and the resulting rotation against latitude">
<circle class="box" cx="165" cy="165" r="125"/><path class="grid" d="M141.6 287.8L143.6 288.2L145.7 288.5L147.8 288.8L149.9 289.1L152.0 289.3L154.1 289.5L156.3 289.6L158.5 289.8L160.6 289.9L162.8 289.9L165.0 289.9L167.2 289.9L169.4 289.9L171.5 289.8L173.7 289.6L175.9 289.5L178.0 289.3L180.1 289.1L182.2 288.8L184.3 288.5L186.4 288.2L188.4 287.8"/><path class="grid" d="M62.0 235.9L63.3 237.6L64.6 239.2L66.1 240.9L67.7 242.5L69.4 244.0L71.2 245.6L73.2 247.1L75.3 248.6L77.4 250.1L79.7 251.5L82.1 252.9L84.6 254.2L87.1 255.5L89.8 256.7L92.6 258.0L95.4 259.1L98.4 260.2L101.4 261.3L104.5 262.3L107.6 263.3L110.9 264.2L114.2 265.1L117.5 265.9L121.0 266.6L124.4 267.3L128.0 267.9L131.5 268.5L135.2 269.0L138.8 269.5L142.5 269.9L146.2 270.2L149.9 270.5L153.7 270.7L157.4 270.9L161.2 271.0L165.0 271.0L168.8 271.0L172.6 270.9L176.3 270.7L180.1 270.5L183.8 270.2L187.5 269.9L191.2 269.5L194.8 269.0L198.5 268.5L202.0 267.9L205.6 267.3L209.0 266.6L212.5 265.9L215.8 265.1L219.1 264.2L222.4 263.3L225.5 262.3L228.6 261.3L231.6 260.2L234.6 259.1L237.4 258.0L240.2 256.7L242.9 255.5L245.4 254.2L247.9 252.9L250.3 251.5L252.6 250.1L254.7 248.6L256.8 247.1L258.8 245.6L260.6 244.0L262.3 242.5L263.9 240.9L265.4 239.2L266.7 237.6L268.0 235.9"/><path class="grid" d="M40.0 165.0L40.1 167.0L40.3 169.1L40.7 171.1L41.2 173.2L41.9 175.2L42.7 177.2L43.7 179.2L44.8 181.2L46.1 183.1L47.5 185.1L49.1 187.0L50.8 188.9L52.7 190.7L54.6 192.6L56.7 194.3L59.0 196.1L61.4 197.8L63.9 199.5L66.5 201.1L69.2 202.7L72.1 204.3L75.1 205.8L78.2 207.2L81.4 208.6L84.7 210.0L88.0 211.2L91.5 212.5L95.1 213.7L98.8 214.8L102.5 215.8L106.3 216.8L110.2 217.7L114.2 218.6L118.2 219.4L122.2 220.1L126.4 220.8L130.5 221.4L134.8 221.9L139.0 222.4L143.3 222.8L147.6 223.1L151.9 223.4L156.3 223.5L160.6 223.6L165.0 223.7L169.4 223.6L173.7 223.5L178.1 223.4L182.4 223.1L186.7 222.8L191.0 222.4L195.2 221.9L199.5 221.4L203.6 220.8L207.8 220.1L211.8 219.4L215.8 218.6L219.8 217.7L223.7 216.8L227.5 215.8L231.2 214.8L234.9 213.7L238.5 212.5L242.0 211.2L245.3 210.0L248.6 208.6L251.8 207.2L254.9 205.8L257.9 204.3L260.8 202.7L263.5 201.1L266.1 199.5L268.6 197.8L271.0 196.1L273.3 194.3L275.4 192.6L277.3 190.7L279.2 188.9L280.9 187.0L282.5 185.1L283.9 183.1L285.2 181.2L286.3 179.2L287.3 177.2L288.1 175.2L288.8 173.2L289.3 171.1L289.7 169.1L289.9 167.0L290.0 165.0"/><path class="grid" d="M60.9 95.8L60.0 97.5L59.1 99.2L58.4 101.0L57.8 102.7L57.3 104.5L57.0 106.3L56.8 108.0L56.7 109.8L56.8 111.6L57.0 113.4L57.3 115.1L57.8 116.9L58.4 118.6L59.1 120.4L60.0 122.1L60.9 123.8L62.0 125.5L63.3 127.2L64.6 128.9L66.1 130.5L67.7 132.1L69.4 133.7L71.2 135.2L73.2 136.7L75.3 138.2L77.4 139.7L79.7 141.1L82.1 142.5L84.6 143.8L87.1 145.1L89.8 146.4L92.6 147.6L95.4 148.7L98.4 149.9L101.4 150.9L104.5 151.9L107.6 152.9L110.9 153.8L114.2 154.7L117.5 155.5L121.0 156.2L124.4 156.9L128.0 157.6L131.5 158.2L135.2 158.7L138.8 159.1L142.5 159.5L146.2 159.9L149.9 160.1L153.7 160.4L157.4 160.5L161.2 160.6L165.0 160.6L168.8 160.6L172.6 160.5L176.3 160.4L180.1 160.1L183.8 159.9L187.5 159.5L191.2 159.1L194.8 158.7L198.5 158.2L202.0 157.6L205.6 156.9L209.0 156.2L212.5 155.5L215.8 154.7L219.1 153.8L222.4 152.9L225.5 151.9L228.6 150.9L231.6 149.9L234.6 148.7L237.4 147.6L240.2 146.4L242.9 145.1L245.4 143.8L247.9 142.5L250.3 141.1L252.6 139.7L254.7 138.2L256.8 136.7L258.8 135.2L260.6 133.7L262.3 132.1L263.9 130.5L265.4 128.9L266.7 127.2L268.0 125.5L269.1 123.8L270.0 122.1L270.9 120.4L271.6 118.6L272.2 116.9L272.7 115.1L273.0 113.4L273.2 111.6L273.3 109.8L273.2 108.0L273.0 106.3L272.7 104.5L272.2 102.7L271.6 101.0L270.9 99.2L270.0 97.5L269.1 95.8"/><path class="grid" d="M139.6 42.6L137.6 43.0L135.7 43.5L133.8 44.0L131.9 44.5L130.1 45.1L128.3 45.7L126.5 46.3L124.8 46.9L123.2 47.6L121.6 48.3L120.0 49.0L118.6 49.8L117.1 50.6L115.7 51.4L114.4 52.2L113.2 53.0L112.0 53.9L110.9 54.7L109.8 55.6L108.8 56.6L107.9 57.5L107.1 58.4L106.3 59.4L105.6 60.4L104.9 61.3L104.4 62.3L103.9 63.3L103.4 64.3L103.1 65.3L102.8 66.4L102.7 67.4L102.5 68.4L102.5 69.4L102.5 70.4L102.7 71.5L102.8 72.5L103.1 73.5L103.4 74.5L103.9 75.5L104.4 76.5L104.9 77.5L105.6 78.5L106.3 79.5L107.1 80.4L107.9 81.4L108.8 82.3L109.8 83.2L110.9 84.1L112.0 85.0L113.2 85.8L114.4 86.7L115.7 87.5L117.1 88.3L118.6 89.1L120.0 89.8L121.6 90.5L123.2 91.2L124.8 91.9L126.5 92.5L128.3 93.2L130.1 93.7L131.9 94.3L133.8 94.8L135.7 95.3L137.6 95.8L139.6 96.2L141.6 96.6L143.6 97.0L145.7 97.3L147.8 97.6L149.9 97.9L152.0 98.1L154.1 98.3L156.3 98.5L158.5 98.6L160.6 98.7L162.8 98.7L165.0 98.8L167.2 98.7L169.4 98.7L171.5 98.6L173.7 98.5L175.9 98.3L178.0 98.1L180.1 97.9L182.2 97.6L184.3 97.3L186.4 97.0L188.4 96.6L190.4 96.2L192.4 95.8L194.3 95.3L196.3 94.8L198.1 94.3L199.9 93.7L201.7 93.2L203.5 92.5L205.2 91.9L206.8 91.2L208.4 90.5L210.0 89.8L211.4 89.1L212.9 88.3L214.3 87.5L215.6 86.7L216.8 85.8L218.0 85.0L219.1 84.1L220.2 83.2L221.2 82.3L222.1 81.4L222.9 80.4L223.7 79.5L224.4 78.5L225.1 77.5L225.6 76.5L226.1 75.5L226.6 74.5L226.9 73.5L227.2 72.5L227.3 71.5L227.5 70.4L227.5 69.4L227.5 68.4L227.3 67.4L227.2 66.4L226.9 65.3L226.6 64.3L226.1 63.3L225.6 62.3L225.1 61.3L224.4 60.4L223.7 59.4L222.9 58.4L222.1 57.5L221.2 56.6L220.2 55.6L219.1 54.7L218.0 53.9L216.8 53.0L215.6 52.2L214.3 51.4L212.9 50.6L211.4 49.8L210.0 49.0L208.4 48.3L206.8 47.6L205.2 46.9L203.5 46.3L201.7 45.7L199.9 45.1L198.1 44.5L196.3 44.0L194.3 43.5L192.4 43.0L190.4 42.6"/><path class="grid" d="M165.0 290.0L165.0 289.9L165.0 289.7L165.0 289.3L165.0 288.8L165.0 288.1L165.0 287.3L165.0 286.3L165.0 285.2L165.0 283.9L165.0 282.5L165.0 280.9L165.0 279.2L165.0 277.3L165.0 275.4L165.0 273.3L165.0 271.0L165.0 268.6L165.0 266.1L165.0 263.5L165.0 260.8L165.0 257.9L165.0 254.9L165.0 251.8L165.0 248.6L165.0 245.3L165.0 242.0L165.0 238.5L165.0 234.9L165.0 231.2L165.0 227.5L165.0 223.7L165.0 219.8L165.0 215.8L165.0 211.8L165.0 207.8L165.0 203.6L165.0 199.5L165.0 195.2L165.0 191.0L165.0 186.7L165.0 182.4L165.0 178.1L165.0 173.7L165.0 169.4L165.0 165.0L165.0 160.6L165.0 156.3L165.0 151.9L165.0 147.6L165.0 143.3L165.0 139.0L165.0 134.8L165.0 130.5L165.0 126.4L165.0 122.2L165.0 118.2L165.0 114.2L165.0 110.2L165.0 106.3L165.0 102.5L165.0 98.8L165.0 95.1L165.0 91.5L165.0 88.0L165.0 84.7L165.0 81.4L165.0 78.2L165.0 75.1L165.0 72.1L165.0 69.2L165.0 66.5L165.0 63.9L165.0 61.4L165.0 59.0L165.0 56.7L165.0 54.6"/><path class="grid" d="M198.1 285.5L199.9 284.9L201.7 284.2L203.5 283.3L205.2 282.2L206.8 281.0L208.4 279.7L210.0 278.2L211.4 276.6L212.9 274.9L214.3 273.0L215.6 271.0L216.8 268.9L218.0 266.6L219.1 264.2L220.2 261.7L221.2 259.1L222.1 256.3L222.9 253.5L223.7 250.5L224.4 247.4L225.1 244.3L225.6 241.0L226.1 237.7L226.6 234.2L226.9 230.7L227.2 227.1L227.3 223.4L227.5 219.6L227.5 215.8L227.5 211.9L227.3 208.0L227.2 204.0L226.9 200.0L226.6 195.9L226.1 191.8L225.6 187.6L225.1 183.4L224.4 179.2L223.7 175.0L222.9 170.8L222.1 166.5L221.2 162.3L220.2 158.1L219.1 153.8L218.0 149.6L216.8 145.4L215.6 141.2L214.3 137.1L212.9 133.0L211.4 128.9L210.0 124.9L208.4 120.9L206.8 117.0L205.2 113.1L203.5 109.3L201.7 105.6L199.9 101.9L198.1 98.3L196.2 94.8L194.3 91.4L192.4 88.1L190.4 84.8L188.4 81.7L186.4 78.7L184.3 75.7L182.2 72.9L180.1 70.2L178.0 67.6L175.9 65.1L173.7 62.8L171.5 60.5L169.4 58.4L167.2 56.5L165.0 54.6"/><path class="grid" d="M245.4 260.7L247.9 258.4L250.3 256.1L252.6 253.6L254.7 251.0L256.8 248.4L258.8 245.6L260.6 242.7L262.3 239.8L263.9 236.7L265.4 233.6L266.7 230.3L268.0 227.0L269.1 223.6L270.0 220.2L270.9 216.6L271.6 213.1L272.2 209.4L272.7 205.7L273.0 202.0L273.2 198.2L273.3 194.3L273.2 190.5L273.0 186.6L272.7 182.6L272.2 178.7L271.6 174.7L270.9 170.8L270.0 166.8L269.1 162.8L268.0 158.8L266.7 154.8L265.4 150.9L263.9 146.9L262.3 143.0L260.6 139.1L258.8 135.2L256.8 131.4L254.7 127.6L252.6 123.9L250.3 120.2L247.9 116.5L245.4 113.0L242.9 109.4L240.2 106.0L237.4 102.6L234.6 99.3L231.6 96.1L228.6 93.0L225.5 89.9L222.4 87.0L219.1 84.1L215.8 81.3L212.5 78.7L209.0 76.1L205.6 73.7L202.0 71.3L198.5 69.1L194.8 67.0L191.2 65.0L187.5 63.1L183.8 61.4L180.1 59.8L176.3 58.3L172.6 56.9L168.8 55.7L165.0 54.6"/><path class="grid" d="M290.0 165.0L289.9 161.1L289.7 157.3L289.3 153.5L288.8 149.6L288.1 145.8L287.3 142.1L286.3 138.3L285.2 134.6L283.9 130.9L282.5 127.3L280.9 123.7L279.2 120.1L277.3 116.6L275.4 113.2L273.3 109.8L271.0 106.5L268.6 103.3L266.1 100.1L263.5 97.1L260.8 94.1L257.9 91.1L254.9 88.3L251.8 85.6L248.6 83.0L245.3 80.5L242.0 78.0L238.5 75.7L234.9 73.5L231.2 71.4L227.5 69.4L223.7 67.6L219.8 65.8L215.8 64.2L211.8 62.7L207.8 61.3L203.6 60.0L199.5 58.9L195.2 57.9L191.0 57.0L186.7 56.3L182.4 55.7L178.1 55.2L173.7 54.9L169.4 54.7L165.0 54.6"/><path class="grid" d="M242.9 67.2L240.2 65.2L237.4 63.3L234.6 61.6L231.6 60.0L228.6 58.5L225.5 57.1L222.4 55.9L219.1 54.7L215.8 53.8L212.5 52.9L209.0 52.2L205.6 51.7L202.0 51.3L198.5 51.0L194.8 50.8L191.2 50.8L187.5 50.9L183.8 51.2L180.1 51.6L176.3 52.2L172.6 52.9L168.8 53.7L165.0 54.6"/><path class="grid" d="M196.2 44.0L194.3 43.7L192.4 43.5L190.4 43.5L188.4 43.6L186.4 43.9L184.3 44.3L182.2 44.9L180.1 45.6L178.0 46.5L175.9 47.5L173.7 48.6L171.5 49.9L169.4 51.4L167.2 52.9L165.0 54.6"/><path class="grid" d="M165.0 40.0L165.0 40.1L165.0 40.3L165.0 40.7L165.0 41.2L165.0 41.9L165.0 42.7L165.0 43.7L165.0 44.8L165.0 46.1L165.0 47.5L165.0 49.1L165.0 50.8L165.0 52.7L165.0 54.6"/><path class="grid" d="M133.8 44.0L135.7 43.7L137.6 43.5L139.6 43.5L141.6 43.6L143.6 43.9L145.7 44.3L147.8 44.9L149.9 45.6L152.0 46.5L154.1 47.5L156.3 48.6L158.5 49.9L160.6 51.4L162.8 52.9L165.0 54.6"/><path class="grid" d="M87.1 67.2L89.8 65.2L92.6 63.3L95.4 61.6L98.4 60.0L101.4 58.5L104.5 57.1L107.6 55.9L110.9 54.7L114.2 53.8L117.5 52.9L121.0 52.2L124.4 51.7L128.0 51.3L131.5 51.0L135.2 50.8L138.8 50.8L142.5 50.9L146.2 51.2L149.9 51.6L153.7 52.2L157.4 52.9L161.2 53.7L165.0 54.6"/><path class="grid" d="M40.1 161.1L40.3 157.3L40.7 153.5L41.2 149.6L41.9 145.8L42.7 142.1L43.7 138.3L44.8 134.6L46.1 130.9L47.5 127.3L49.1 123.7L50.8 120.1L52.7 116.6L54.6 113.2L56.7 109.8L59.0 106.5L61.4 103.3L63.9 100.1L66.5 97.1L69.2 94.1L72.1 91.1L75.1 88.3L78.2 85.6L81.4 83.0L84.7 80.5L88.0 78.0L91.5 75.7L95.1 73.5L98.8 71.4L102.5 69.4L106.3 67.6L110.2 65.8L114.2 64.2L118.2 62.7L122.2 61.3L126.4 60.0L130.5 58.9L134.8 57.9L139.0 57.0L143.3 56.3L147.6 55.7L151.9 55.2L156.3 54.9L160.6 54.7L165.0 54.6"/><path class="grid" d="M84.6 260.7L82.1 258.4L79.7 256.1L77.4 253.6L75.3 251.0L73.2 248.4L71.3 245.6L69.4 242.7L67.7 239.8L66.1 236.7L64.6 233.6L63.3 230.3L62.0 227.0L60.9 223.6L60.0 220.2L59.1 216.6L58.4 213.1L57.8 209.4L57.3 205.7L57.0 202.0L56.8 198.2L56.7 194.3L56.8 190.5L57.0 186.6L57.3 182.6L57.8 178.7L58.4 174.7L59.1 170.8L60.0 166.8L60.9 162.8L62.0 158.8L63.3 154.8L64.6 150.9L66.1 146.9L67.7 143.0L69.4 139.1L71.2 135.2L73.2 131.4L75.3 127.6L77.4 123.9L79.7 120.2L82.1 116.5L84.6 113.0L87.1 109.4L89.8 106.0L92.6 102.6L95.4 99.3L98.4 96.1L101.4 93.0L104.5 89.9L107.6 87.0L110.9 84.1L114.2 81.3L117.5 78.7L121.0 76.1L124.4 73.7L128.0 71.3L131.5 69.1L135.2 67.0L138.8 65.0L142.5 63.1L146.2 61.4L149.9 59.8L153.7 58.3L157.4 56.9L161.2 55.7L165.0 54.6"/><path class="grid" d="M131.9 285.5L130.1 284.9L128.3 284.2L126.5 283.3L124.8 282.2L123.2 281.0L121.6 279.7L120.0 278.2L118.6 276.6L117.1 274.9L115.7 273.0L114.4 271.0L113.2 268.9L112.0 266.6L110.9 264.2L109.8 261.7L108.8 259.1L107.9 256.3L107.1 253.5L106.3 250.5L105.6 247.4L104.9 244.3L104.4 241.0L103.9 237.7L103.4 234.2L103.1 230.7L102.8 227.1L102.7 223.4L102.5 219.6L102.5 215.8L102.5 211.9L102.7 208.0L102.8 204.0L103.1 200.0L103.4 195.9L103.9 191.8L104.4 187.6L104.9 183.4L105.6 179.2L106.3 175.0L107.1 170.8L107.9 166.5L108.8 162.3L109.8 158.1L110.9 153.8L112.0 149.6L113.2 145.4L114.4 141.2L115.7 137.1L117.1 133.0L118.6 128.9L120.0 124.9L121.6 120.9L123.2 117.0L124.8 113.1L126.5 109.3L128.3 105.6L130.1 101.9L131.9 98.3L133.7 94.8L135.7 91.4L137.6 88.1L139.6 84.8L141.6 81.7L143.6 78.7L145.7 75.7L147.8 72.9L149.9 70.2L152.0 67.6L154.1 65.1L156.3 62.8L158.5 60.5L160.6 58.4L162.8 56.5L165.0 54.6"/><path class="edge" d="M165.0 120.5L167.9 120.5L170.7 120.4L173.6 120.3L176.4 120.1L179.3 119.9L182.1 119.7L184.9 119.4L187.7 119.0L190.4 118.6L193.1 118.2L195.8 117.7L198.5 117.2L201.1 116.6L203.6 116.0L206.1 115.3L208.6 114.6L211.0 113.9L213.3 113.1L215.6 112.3L217.9 111.5L220.0 110.6L222.1 109.7L224.2 108.7L226.1 107.7L228.0 106.7L229.8 105.7L231.5 104.6L233.2 103.5L234.8 102.4L236.2 101.2L237.6 100.0L238.9 98.8L240.1 97.6L241.3 96.4L242.3 95.1L243.2 93.8L244.1 92.5L244.8 91.2L245.5 89.9L246.0 88.6L246.5 87.3L246.8 85.9L247.1 84.6L247.2 83.2L247.3 81.9L247.2 80.5L247.1 79.2L246.8 77.9L246.5 76.5L246.0 75.2L245.5 73.9L244.8 72.6L244.1 71.2L243.2 70.0L242.3 68.7L241.3 67.4L240.1 66.2L238.9 65.0L237.6 63.8L236.2 62.6L234.8 61.4L233.2 60.3L231.5 59.2"/><path class="edge" d="M98.5 59.2L96.8 60.3L95.2 61.4L93.8 62.6L92.4 63.8L91.1 65.0L89.9 66.2L88.7 67.4L87.7 68.7L86.8 70.0L85.9 71.2L85.2 72.6L84.5 73.9L84.0 75.2L83.5 76.5L83.2 77.9L82.9 79.2L82.8 80.5L82.7 81.9L82.8 83.2L82.9 84.6L83.2 85.9L83.5 87.3L84.0 88.6L84.5 89.9L85.2 91.2L85.9 92.5L86.8 93.8L87.7 95.1L88.7 96.4L89.9 97.6L91.1 98.8L92.4 100.0L93.8 101.2L95.2 102.4L96.8 103.5L98.5 104.6L100.2 105.7L102.0 106.7L103.9 107.7L105.8 108.7L107.9 109.7L110.0 110.6L112.1 111.5L114.4 112.3L116.7 113.1L119.0 113.9L121.4 114.6L123.9 115.3L126.4 116.0L128.9 116.6L131.5 117.2L134.2 117.7L136.9 118.2L139.6 118.6L142.3 119.0L145.1 119.4L147.9 119.7L150.7 119.9L153.6 120.1L156.4 120.3L159.3 120.4L162.1 120.5L165.0 120.5"/><path class="s2" d="M165.0 135.7L165.0 110.3"/><path class="f2" d="M165.0 105.3L162.1 111.7L167.9 111.7Z"/><circle class="f1" cx="165.0" cy="120.5" r="4"/><path class="s2" d="M206.4 130.1L206.0 105.6"/><path class="f2" d="M205.9 100.6L203.1 107.0L208.8 106.9Z"/><path class="s2" d="M237.9 114.6L235.2 92.8"/><path class="f2" d="M234.5 87.8L232.5 94.5L238.2 93.8Z"/><path class="s2" d="M251.9 92.5L244.6 75.8"/><path class="f2" d="M242.6 71.3L242.6 78.3L247.8 76.0Z"/><path class="s2" d="M244.3 69.2L232.1 59.2"/><path class="f2" d="M228.2 56.0L231.3 62.3L234.9 57.8Z"/><path class="s2" d="M104.3 56.1L87.5 66.4"/><path class="f2" d="M83.3 69.1L90.2 68.1L87.2 63.3Z"/><path class="s2" d="M94.0 76.2L76.0 85.3"/><path class="f2" d="M71.5 87.5L78.5 87.2L75.9 82.1Z"/><path class="s2" d="M107.0 97.4L85.4 103.6"/><path class="f2" d="M80.6 105.0L87.5 106.0L85.9 100.5Z"/><path class="s2" d="M139.2 113.6L113.5 116.5"/><path class="f2" d="M108.5 117.1L115.2 119.2L114.6 113.5Z"/><text class="t2" x="165" y="316" text-anchor="middle">swing direction, every 30° of rotation</text><text class="th" x="165" y="24" text-anchor="middle">Latitude 48.85° (Paris)</text><path class="grid" d="M400.0 44.0L400.0 260.0"/><text class="t2" x="400" y="278" text-anchor="middle">0°</text><path class="grid" d="M500.0 44.0L500.0 260.0"/><text class="t2" x="500" y="278" text-anchor="middle">30°</text><path class="grid" d="M600.0 44.0L600.0 260.0"/><text class="t2" x="600" y="278" text-anchor="middle">60°</text><path class="grid" d="M700.0 44.0L700.0 260.0"/><text class="t2" x="700" y="278" text-anchor="middle">90°</text><path class="grid" d="M400.0 260.0L700.0 260.0"/><text class="t2" x="393" y="264" text-anchor="end">0°</text><path class="grid" d="M400.0 206.0L700.0 206.0"/><text class="t2" x="393" y="210" text-anchor="end">90°</text><path class="grid" d="M400.0 152.0L700.0 152.0"/><text class="t2" x="393" y="156" text-anchor="end">180°</text><path class="grid" d="M400.0 98.0L700.0 98.0"/><text class="t2" x="393" y="102" text-anchor="end">270°</text><path class="grid" d="M400.0 44.0L700.0 44.0"/><text class="t2" x="393" y="48" text-anchor="end">360°</text><path class="axis" d="M400 44V260H700"/><text class="t2" x="550" y="298" text-anchor="middle">latitude</text><text class="t2" x="396" y="34">rotation of the swing plane per sidereal day</text><path class="s1" d="M400.0 260.0L405.1 254.2L410.2 248.5L415.3 242.8L420.3 237.0L425.4 231.3L430.5 225.6L435.6 220.0L440.7 214.3L445.8 208.7L450.8 203.2L455.9 197.6L461.0 192.2L466.1 186.7L471.2 181.3L476.3 176.0L481.4 170.7L486.4 165.5L491.5 160.4L496.6 155.3L501.7 150.3L506.8 145.4L511.9 140.6L516.9 135.8L522.0 131.2L527.1 126.6L532.2 122.1L537.3 117.8L542.4 113.5L547.5 109.3L552.5 105.2L557.6 101.3L562.7 97.4L567.8 93.7L572.9 90.1L578.0 86.6L583.1 83.2L588.1 80.0L593.2 76.9L598.3 73.9L603.4 71.1L608.5 68.3L613.6 65.7L618.6 63.3L623.7 61.0L628.8 58.8L633.9 56.8L639.0 54.9L644.1 53.2L649.2 51.6L654.2 50.2L659.3 48.9L664.4 47.7L669.5 46.8L674.6 45.9L679.7 45.2L684.7 44.7L689.8 44.3L694.9 44.1L700.0 44.0"/><circle class="f2" cx="562.8" cy="97.4" r="6"/><text x="573" y="117">Paris: 271° per day</text>
</svg>
<figcaption>Left: a swing direction starting due north (blue dot) and parallel-transported eastward with the turning Earth. Relative to the local meridian it turns clockwise. Right: the total turn after one rotation, $360° \times \sin\phi$. At the pole the plane stays fixed in space, and at the equator it does not turn at all.</figcaption>
</figure>

Equivalently, parallel transport around the latitude circle rotates a tangent vector by the solid angle enclosed by the circle, $2\pi(1 - \sin\phi)$, which differs from the rotation above by exactly $2\pi$. No force pushes the swing plane sideways; the rotation is pure holonomy of the sphere's curvature. The same geometry explains the rotation of light's polarization along a helically coiled optical fiber (Tomita–Chiao) and the spin precession of particles in slowly rotating fields.

## Beyond symplectic mechanics

Several extensions handle systems that ordinary symplectic mechanics does not:

| Structure | Handles | Key idea |
|---|---|---|
| Poisson and Lie–Poisson manifolds | Rigid bodies, ideal fluids, plasmas, reduced systems | Degenerate brackets with Casimirs; dynamics on symplectic leaves |
| Contact geometry | Time-dependent Hamiltonians, certain dissipative systems, equilibrium thermodynamics | Odd-dimensional manifolds with a maximally non-integrable 1-form, e.g. $dS - p\, dq$ |
| Nonholonomic mechanics | Rolling without slipping, skates, wheeled robots | Velocity constraints imposed by the Lagrange–d'Alembert principle; the flow is generally not symplectic and not variational |
| Port-Hamiltonian and Dirac structures | Interconnected, controlled, and dissipative engineering systems | Energy flow through ports; widely used in control theory and robotics |
| Multisymplectic geometry | Classical field theories | A form of degree $n+1$ on a jet bundle; covariant Hamiltonian field theory and multisymplectic integrators |
| Presymplectic geometry (Dirac–Bergmann) | Gauge theories and singular Lagrangians | Degenerate $\omega$; constraint algorithm and reduction by gauge orbits |

## Summary of objects

| Object | Local expression | Role |
|---|---|---|
| Configuration manifold $Q$ | coordinates $q^i$ | Possible positions |
| Tangent bundle $TQ$ | $(q^i, \dot q^i)$ | Domain of the Lagrangian |
| Cotangent bundle $T^*Q$ | $(q^i, p_i)$ | Hamiltonian phase space |
| Tautological 1-form $\theta$ | $\sum_i p_i\, dq^i$ | Action integrand; Poincaré's integral invariant |
| Symplectic form $\omega$ | $-d\theta = \sum_i dq^i \wedge dp_i$ | Turns $dH$ into $X_H$; defines Poisson brackets and area |
| Hamiltonian vector field $X_H$ | $\iota_{X_H}\omega = dH$ | The dynamics |
| Poisson bracket | $\{f, g\} = \omega(X_f, X_g)$ | Evolution $\dot f = \{f, H\}$; classical limit of commutators |
| Liouville volume $\Omega$ | $dq^1 \wedge \cdots \wedge dp_n$ | Conserved phase-space measure |
| Lie derivative $\mathcal{L}_X$ | $d\,\iota_X + \iota_X\, d$ on forms | Rate of change along a flow |
| Momentum map $J$ | $\iota_{\xi_M}\omega = d\langle J, \xi\rangle$ | Noether charges |
| Connection $A$, curvature $F$ | $F = dA + A \wedge A$ | Holonomy, geometric phases |

## See also

- [Lagrangian &amp; Hamiltonian Mechanics](lagrangian-hamiltonian.html): phase space, canonical transformations, and Hamilton–Jacobi theory in coordinates.
- [Chaos &amp; Nonlinear Dynamics](chaos-and-computational.html): KAM theory, area-preserving maps, and the breakdown of integrability.
- [Computational Methods](computational-classical-mechanics.html): symplectic and variational integrators that preserve the structures on this page.
- [Rigid Body Dynamics](rigid-body-dynamics.html): Euler's equations, which are the Lie–Poisson dynamics on $\mathfrak{so}(3)^*$.
- [Quantum Mechanics](../quantum-mechanics/): where Poisson brackets become commutators and Berry phases appear.
- [Statistical Mechanics](../statistical-mechanics/): what Liouville's theorem is for.
