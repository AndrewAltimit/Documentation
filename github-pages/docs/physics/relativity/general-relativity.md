---
layout: docs
title: "Relativity: General Relativity"
description: "Gravity as the curvature of spacetime: the equivalence principle, geodesics, the field equations, the Schwarzschild solution, satellite clocks, and how well it has all been tested."
permalink: /docs/physics/relativity/general-relativity.html
---

General relativity (GR), completed by Einstein in November 1915, is our theory of gravity. It has no gravitational force. Mass and energy curve four-dimensional spacetime, and freely falling bodies follow the straightest available paths, **geodesics**, through the curved geometry. In John Wheeler's words, spacetime tells matter how to move; matter tells spacetime how to curve.

This page gives the physical ideas, the equations that express them, the solution for a spherical mass, and the experimental record. It assumes [Special Relativity](special-relativity.html). The mathematics is stated and interpreted here, and derived on [Tensor Formalism](tensor-formalism.html).

**Conventions.** Metric signature $(-,+,+,+)$; Greek indices run over $0$–$3$, Latin indices over spatial $1$–$3$; repeated indices are summed. Factors of $G$ and $c$ are kept on this page. The Schwarzschild radius is $r_s = 2GM/c^2$.

## Physical Foundations

### The equivalence principle

Galileo's observation that all bodies fall with the same acceleration means gravitational mass equals inertial mass. Einstein turned this coincidence into a principle. It comes in three strengths:

| Version | Statement | Status |
|---------|-----------|--------|
| **Weak (WEP)** | The trajectory of a freely falling test body is independent of its composition and internal structure. | Verified to about $10^{-15}$ (MICROSCOPE satellite, final result 2022). |
| **Einstein (EEP)** | WEP holds, *and* the outcome of any local non-gravitational experiment in a freely falling frame is independent of the frame's velocity and location. | Tested by clock-comparison, redshift, and Lorentz-invariance experiments. |
| **Strong (SEP)** | EEP extended to gravitational experiments and to self-gravitating bodies. | Tested by lunar laser ranging and by a pulsar in a triple system (to $2\times10^{-6}$). GR satisfies SEP; most alternative theories do not. |

In practice this means that a small, freely falling laboratory cannot be told from an inertial frame in empty space, and a laboratory resting on a planet cannot be told from one accelerating in a rocket.

<figure class="fig">
<svg viewBox="0 0 690 264" role="img" aria-label="A room in an accelerating rocket and a room at rest on Earth. In both, a released ball falls and a light ray bends down.">
  <text class="th" x="160.0" y="20.0" text-anchor="middle">In a rocket far from everything</text>
  <path class="box" d="M60 72L160 32L260 72Z"/>
  <rect class="box" x="60" y="72" width="200" height="140"/>
  <path class="s2" d="M110 214L104 232M160 214V236M210 214L216 232"/>
  <circle class="box" cx="100" cy="152" r="8"/><path class="edge" d="M100 160V188M87 179L100 167L113 179M91 212L100 188L109 212"/>
  <circle class="w1" cx="148" cy="110.0" r="6"/>
  <circle class="w1" cx="148" cy="115.6" r="6"/>
  <circle class="w1" cx="148" cy="132.4" r="6"/>
  <circle class="w1" cx="148" cy="160.4" r="6"/>
  <circle class="f1" cx="148" cy="199.6" r="6"/>
  <path class="s4" d="M60.0 86.0L66.9 86.0L73.8 86.1L80.7 86.3L87.6 86.6L94.5 86.9L101.4 87.3L108.3 87.7L115.2 88.3L122.1 88.9L129.0 89.6L135.9 90.3L142.8 91.1L149.7 92.0L156.6 93.0L163.4 94.0L170.3 95.1L177.2 96.3L184.1 97.6L191.0 98.9L197.9 100.3L204.8 101.7L211.7 103.3L218.6 104.9L225.5 106.5L232.4 108.3L239.3 110.1L246.2 112.0L253.1 114.0L260.0 116.0"/>
  <path class="f4" d="M260.0 116.0L252.5 109.6L250.2 117.3Z"/>
  <path class="edge" d="M36.0 190.0L36.0 100.0"/><path class="head" d="M36.0 100.0L32.0 109.0L40.0 109.0Z"/>
  <text class="ti" x="47.0" y="150.0" text-anchor="middle">a</text>
  <text class="t2" x="160.0" y="254.0" text-anchor="middle">floor accelerates up at g</text>
  <text class="th" x="515.0" y="20.0" text-anchor="middle">In a room on Earth</text>
  <rect class="box" x="415" y="72" width="200" height="140"/>
  <path class="axis" d="M385 212H645"/><path class="edge" d="M405 212L395 222"/><path class="edge" d="M425 212L415 222"/><path class="edge" d="M445 212L435 222"/><path class="edge" d="M465 212L455 222"/><path class="edge" d="M485 212L475 222"/><path class="edge" d="M505 212L495 222"/><path class="edge" d="M525 212L515 222"/><path class="edge" d="M545 212L535 222"/><path class="edge" d="M565 212L555 222"/><path class="edge" d="M585 212L575 222"/><path class="edge" d="M605 212L595 222"/><path class="edge" d="M625 212L615 222"/><path class="edge" d="M645 212L635 222"/>
  <circle class="box" cx="455" cy="152" r="8"/><path class="edge" d="M455 160V188M442 179L455 167L468 179M446 212L455 188L464 212"/>
  <circle class="w1" cx="503" cy="110.0" r="6"/>
  <circle class="w1" cx="503" cy="115.6" r="6"/>
  <circle class="w1" cx="503" cy="132.4" r="6"/>
  <circle class="w1" cx="503" cy="160.4" r="6"/>
  <circle class="f1" cx="503" cy="199.6" r="6"/>
  <path class="s4" d="M415.0 86.0L421.9 86.0L428.8 86.1L435.7 86.3L442.6 86.6L449.5 86.9L456.4 87.3L463.3 87.7L470.2 88.3L477.1 88.9L484.0 89.6L490.9 90.3L497.8 91.1L504.7 92.0L511.6 93.0L518.4 94.0L525.3 95.1L532.2 96.3L539.1 97.6L546.0 98.9L552.9 100.3L559.8 101.7L566.7 103.3L573.6 104.9L580.5 106.5L587.4 108.3L594.3 110.1L601.2 112.0L608.1 114.0L615.0 116.0"/>
  <path class="f4" d="M615.0 116.0L607.5 109.6L605.2 117.3Z"/>
  <path class="edge" d="M639.0 100.0L639.0 190.0"/><path class="head" d="M639.0 190.0L643.0 181.0L635.0 181.0Z"/>
  <text class="ti" x="629.0" y="150.0" text-anchor="middle">g</text>
  <text class="t2" x="515.0" y="254.0" text-anchor="middle">held up by the ground</text>
  <text class="th" x="345.0" y="160.0" text-anchor="middle">=</text>
  <text class="t2" x="550.0" y="170.0" text-anchor="middle">ball</text>
  <text class="t2" x="443.0" y="106.0" text-anchor="middle">light</text>
</svg>
<figcaption>A released ball (shown at equal time steps) and a light ray crossing the room behave the same way in both. In the rocket the reason is obvious: the floor and walls accelerate past them. The equivalence principle says the second room is no different. Light bending is exaggerated: across a 5 m room on Earth the ray drops $1.4\times10^{-15}$ m, about the size of a proton.</figcaption>
</figure>

Two consequences follow before any field equations are written down:

- **Light bends.** A light ray crossing an accelerating cabin traces a curved path in the cabin frame, so by equivalence it must also bend in a gravitational field.
- **Clocks run slow deeper in a potential.** A photon climbing from floor to ceiling of an accelerating cabin is Doppler-redshifted; by equivalence, light climbing out of a gravitational well is redshifted by $\Delta\nu/\nu \approx -\Delta\Phi/c^2$.

The equivalence is strictly *local*. Two bodies falling on opposite sides of the Earth accelerate towards each other, and no single choice of falling frame removes that. What survives in free fall is **tidal acceleration**, and GR identifies it with the curvature of spacetime.

### Why falling looks like a curve

If a tossed ball and a bullet both follow "straight" paths in the same curved spacetime, why is one path so much more bent than the other? Because the picture to draw is in spacetime, not in space, and there the time axis is enormously long. A ball in the air for 2 s travels $6\times10^8$ m along $ct$ and rises 4.9 m. A bullet fired level and falling the same 4.9 m does so in 1 s of $ct = 3\times10^8$ m, half of the same arc. Both arcs have radius

$$\frac{c^2}{g} = \frac{(3.00\times10^8\ \text{m/s})^2}{9.81\ \text{m/s}^2} = 9.2\times10^{15}\ \text{m} \approx 1\ \text{light-year}$$

So both paths bend equally, and very slightly, relative to the ground. They look different in space only because they cover different distances. (Strictly, the falling paths are the straight ones and the ground is what accelerates. The curvature of spacetime itself shows up in how neighbouring falling paths converge.)

### General covariance

The laws of physics are written as tensor equations, which take the same form in every coordinate system. Coordinates in GR are labels with no intrinsic meaning; only invariants (proper times, proper distances, curvature scalars, the outcomes of measurements) are physical. Combined with the equivalence principle this gives a working recipe. Take a law valid in special relativity, replace $\eta_{\mu\nu}$ with $g_{\mu\nu}$ and partial derivatives with covariant derivatives ("comma goes to semicolon"), and the result holds in curved spacetime.

## Mathematical Structure

### The metric

All geometric information is encoded in the **metric tensor** $g_{\mu\nu}(x)$, a symmetric $4\times 4$ field that turns coordinate displacements into invariant intervals:

$$ds^2 = g_{\mu\nu}\,dx^\mu\,dx^\nu$$

In flat spacetime with Cartesian coordinates it reduces to the Minkowski metric, $ds^2 = -c^2dt^2 + dx^2 + dy^2 + dz^2$. For a timelike worldline the elapsed **proper time**, which is what a clock carried along it reads, is $d\tau^2 = -ds^2/c^2$. At any single event one can always choose coordinates in which $g_{\mu\nu} = \eta_{\mu\nu}$ and its first derivatives vanish (locally inertial or Riemann normal coordinates); this is the mathematical form of the equivalence principle. The *second* derivatives cannot all be removed, and they are the curvature.

### Geodesics: how matter moves

A freely falling particle follows a **geodesic**, the worldline that makes proper time stationary (for nearby events, a maximum):

$$\frac{d^2x^\mu}{d\tau^2} + \Gamma^\mu_{\alpha\beta}\,\frac{dx^\alpha}{d\tau}\frac{dx^\beta}{d\tau} = 0$$

The **Christoffel symbols** of the Levi-Civita connection are built from first derivatives of the metric:

$$\Gamma^\mu_{\alpha\beta} = \frac{1}{2}g^{\mu\nu}\left(\partial_\alpha g_{\nu\beta} + \partial_\beta g_{\nu\alpha} - \partial_\nu g_{\alpha\beta}\right)$$

The $\Gamma$ terms play the role of the Newtonian gravitational force, but they are not tensors: they vanish in a freely falling frame, which is why a falling observer feels no force. Light follows **null geodesics** ($ds^2 = 0$), parameterized by an affine parameter rather than proper time.

**Newtonian limit.** For slow motion ($dx^i/d\tau \ll c$) in a weak, static field, the geodesic equation reduces to $\ddot{x}^i = -\partial_i \Phi$ provided

$$g_{00} \approx -\left(1 + \frac{2\Phi}{c^2}\right)$$

where $\Phi$ is the Newtonian potential. So everyday gravity is almost entirely the curvature of *time*: apples fall because clocks run slower lower down. A ball thrown upwards gains proper time by going where clocks run fast, and loses it by moving; the parabola is the best compromise. (Derivation: [The Newtonian Limit](tensor-formalism.html#the-newtonian-limit).)

### Curvature: tidal forces

Curvature is measured by the **Riemann tensor**, which records how a vector changes when parallel-transported around a small closed loop:

$$R^\rho{}_{\sigma\mu\nu} = \partial_\mu\Gamma^\rho_{\nu\sigma} - \partial_\nu\Gamma^\rho_{\mu\sigma} + \Gamma^\rho_{\mu\lambda}\Gamma^\lambda_{\nu\sigma} - \Gamma^\rho_{\nu\lambda}\Gamma^\lambda_{\mu\sigma}$$

Its physical meaning is **geodesic deviation**: two neighbouring free-fall worldlines with tangent $u^\mu$ and separation $\xi^\mu$ accelerate relative to one another as

$$\frac{D^2\xi^\mu}{d\tau^2} = R^\mu{}_{\nu\rho\sigma}\,u^\nu u^\rho \xi^\sigma$$

which in the Newtonian limit is the tidal equation $\ddot\xi^i = -(\partial_i\partial_j\Phi)\,\xi^j$. The Riemann tensor is the relativistic tidal tensor. Its contractions are the **Ricci tensor** $R_{\mu\nu} = R^\rho{}_{\mu\rho\nu}$ and the **Ricci scalar** $R = g^{\mu\nu}R_{\mu\nu}$. In four dimensions the Riemann tensor has 20 independent components: 10 are in the Ricci tensor (fixed locally by matter) and 10 in the trace-free **Weyl tensor**, which describes curvature that can exist in vacuum: tidal fields and gravitational waves.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 296" role="img" aria-label="Left: a ball of free particles falling towards a mass is stretched vertically and squeezed sideways. Right: a ball of free particles inside uniform matter shrinks equally in all directions.">
  <text class="th" x="190.0" y="20.0" text-anchor="middle">Above a mass, in vacuum</text>
  <text class="th" x="540.0" y="20.0" text-anchor="middle">Inside uniform matter</text>
  <ellipse class="w1" cx="105.0" cy="90.0" rx="44.0" ry="44.0"/><circle class="f1" cx="149.0" cy="90.0" r="3.2"/><circle class="f1" cx="145.7" cy="106.8" r="3.2"/><circle class="f1" cx="136.1" cy="121.1" r="3.2"/><circle class="f1" cx="121.8" cy="130.7" r="3.2"/><circle class="f1" cx="105.0" cy="134.0" r="3.2"/><circle class="f1" cx="88.2" cy="130.7" r="3.2"/><circle class="f1" cx="73.9" cy="121.1" r="3.2"/><circle class="f1" cx="64.3" cy="106.8" r="3.2"/><circle class="f1" cx="61.0" cy="90.0" r="3.2"/><circle class="f1" cx="64.3" cy="73.2" r="3.2"/><circle class="f1" cx="73.9" cy="58.9" r="3.2"/><circle class="f1" cx="88.2" cy="49.3" r="3.2"/><circle class="f1" cx="105.0" cy="46.0" r="3.2"/><circle class="f1" cx="121.8" cy="49.3" r="3.2"/><circle class="f1" cx="136.1" cy="58.9" r="3.2"/><circle class="f1" cx="145.7" cy="73.2" r="3.2"/>
  <ellipse class="w1" cx="250.0" cy="117.0" rx="37.4" ry="58.3"/><circle class="f1" cx="287.4" cy="117.0" r="3.2"/><circle class="f1" cx="284.6" cy="139.3" r="3.2"/><circle class="f1" cx="276.4" cy="158.2" r="3.2"/><circle class="f1" cx="264.3" cy="170.9" r="3.2"/><circle class="f1" cx="250.0" cy="175.3" r="3.2"/><circle class="f1" cx="235.7" cy="170.9" r="3.2"/><circle class="f1" cx="223.6" cy="158.2" r="3.2"/><circle class="f1" cx="215.4" cy="139.3" r="3.2"/><circle class="f1" cx="212.6" cy="117.0" r="3.2"/><circle class="f1" cx="215.4" cy="94.7" r="3.2"/><circle class="f1" cx="223.6" cy="75.8" r="3.2"/><circle class="f1" cx="235.7" cy="63.1" r="3.2"/><circle class="f1" cx="250.0" cy="58.7" r="3.2"/><circle class="f1" cx="264.3" cy="63.1" r="3.2"/><circle class="f1" cx="276.4" cy="75.8" r="3.2"/><circle class="f1" cx="284.6" cy="94.7" r="3.2"/>
  <path class="edge" d="M155.0 92.0L205.0 107.0"/><path class="head" d="M205.0 107.0L197.5 100.6L195.2 108.2Z"/>
  <text class="t2" x="105.0" y="154.0" text-anchor="middle">released at rest</text>
  <text class="t2" x="300.0" y="122.0">later</text>
  <path class="box" d="M50 240Q178 160 306 240Z"/>
  <text class="t2" x="178.0" y="225.0" text-anchor="middle">mass</text>
  <text x="178.0" y="284.0" text-anchor="middle">shape changes, volume does not (to first order)</text>
  <rect class="w4" fill-opacity=".35" x="395" y="40" width="290" height="190" rx="4"/>
  <ellipse class="w2" cx="465.0" cy="135.0" rx="44.0" ry="44.0"/><circle class="f2" cx="509.0" cy="135.0" r="3.2"/><circle class="f2" cx="505.7" cy="151.8" r="3.2"/><circle class="f2" cx="496.1" cy="166.1" r="3.2"/><circle class="f2" cx="481.8" cy="175.7" r="3.2"/><circle class="f2" cx="465.0" cy="179.0" r="3.2"/><circle class="f2" cx="448.2" cy="175.7" r="3.2"/><circle class="f2" cx="433.9" cy="166.1" r="3.2"/><circle class="f2" cx="424.3" cy="151.8" r="3.2"/><circle class="f2" cx="421.0" cy="135.0" r="3.2"/><circle class="f2" cx="424.3" cy="118.2" r="3.2"/><circle class="f2" cx="433.9" cy="103.9" r="3.2"/><circle class="f2" cx="448.2" cy="94.3" r="3.2"/><circle class="f2" cx="465.0" cy="91.0" r="3.2"/><circle class="f2" cx="481.8" cy="94.3" r="3.2"/><circle class="f2" cx="496.1" cy="103.9" r="3.2"/><circle class="f2" cx="505.7" cy="118.2" r="3.2"/>
  <ellipse class="w2" cx="615.0" cy="135.0" rx="37.4" ry="37.4"/><circle class="f2" cx="652.4" cy="135.0" r="3.2"/><circle class="f2" cx="649.6" cy="149.3" r="3.2"/><circle class="f2" cx="641.4" cy="161.4" r="3.2"/><circle class="f2" cx="629.3" cy="169.6" r="3.2"/><circle class="f2" cx="615.0" cy="172.4" r="3.2"/><circle class="f2" cx="600.7" cy="169.6" r="3.2"/><circle class="f2" cx="588.6" cy="161.4" r="3.2"/><circle class="f2" cx="580.4" cy="149.3" r="3.2"/><circle class="f2" cx="577.6" cy="135.0" r="3.2"/><circle class="f2" cx="580.4" cy="120.7" r="3.2"/><circle class="f2" cx="588.6" cy="108.6" r="3.2"/><circle class="f2" cx="600.7" cy="100.4" r="3.2"/><circle class="f2" cx="615.0" cy="97.6" r="3.2"/><circle class="f2" cx="629.3" cy="100.4" r="3.2"/><circle class="f2" cx="641.4" cy="108.6" r="3.2"/><circle class="f2" cx="649.6" cy="120.7" r="3.2"/>
  <path class="edge" d="M518.0 135.0L567.0 135.0"/><path class="head" d="M567.0 135.0L558.0 131.0L558.0 139.0Z"/>
  <text x="540.0" y="284.0" text-anchor="middle">shape is kept, volume shrinks</text>
  <text class="th" x="178.0" y="264.0" text-anchor="middle">Weyl curvature</text>
  <text class="th" x="540.0" y="264.0" text-anchor="middle">Ricci curvature</text>
</svg>
<figcaption>What curvature does to a small ball of freely falling dust, computed for a fall through 15% of the distance to the mass. Left: stretched by 1.33 along the fall and squeezed to 0.85 in the two directions across it; the volume has changed by only 4%. Right: the same time spent inside matter of the same mean density shrinks the ball to 0.85 in every direction, 61% of its volume.</figcaption>
</figure>

This picture is the field equations in words. For a small ball of particles initially at rest relative to each other, the volume $V$ obeys $\ddot V/V = -4\pi G(\rho + 3P/c^2)$, where $\rho$ and $P$ are the density and pressure inside the ball. That one statement, required for every ball in every state of motion, is equivalent to the full Einstein equations with $\Lambda=0$. Pressure gravitates too, which matters in neutron stars and in cosmology.

### The Einstein field equations

The field equations relate curvature to the stress–energy tensor $T_{\mu\nu}$:

$$G_{\mu\nu} + \Lambda g_{\mu\nu} = \frac{8\pi G}{c^4}\,T_{\mu\nu}, \qquad G_{\mu\nu} \equiv R_{\mu\nu} - \frac{1}{2}R\,g_{\mu\nu}$$

| Symbol | Name | Meaning |
|--------|------|---------|
| $g_{\mu\nu}$ | Metric | The geometry; the unknown being solved for |
| $R_{\mu\nu}$, $R$ | Ricci tensor, Ricci scalar | Contractions of the Riemann curvature |
| $G_{\mu\nu}$ | Einstein tensor | The unique divergence-free combination of $R_{\mu\nu}$, $R$, $g_{\mu\nu}$ |
| $\Lambda$ | Cosmological constant | Curvature of empty space; observed $\Lambda \approx 1.1\times10^{-52}\ \text{m}^{-2}$ |
| $T_{\mu\nu}$ | Stress–energy tensor | Energy density, momentum density, pressure, and stress |
| $8\pi G/c^4$ | Coupling | $\approx 2.1\times10^{-43}\ \text{N}^{-1}$: spacetime is extremely stiff |

Key structural facts:

- **Conservation is built in.** The contracted Bianchi identity $\nabla_\mu G^{\mu\nu} = 0$ holds identically, so the equations force $\nabla_\mu T^{\mu\nu} = 0$. Local energy–momentum conservation, and with it the geodesic motion of small bodies, is a consequence of the field equations rather than an extra assumption.
- **Counting.** There are 10 equations for the 10 components of $g_{\mu\nu}$, but the Bianchi identity leaves only 6 independent evolution equations; the remaining 4 degrees of freedom are the coordinate (gauge) choice. The 4 equations $G^{0\mu} = (8\pi G/c^4)T^{0\mu}$ contain no second time derivatives and act as **constraints** on initial data, as Gauss's law does in electromagnetism.
- **Vacuum is not flat.** Where $T_{\mu\nu}=0$ and $\Lambda = 0$ the equations reduce to $R_{\mu\nu} = 0$. The Weyl part of the curvature is still free, which is why the Moon feels the Earth.
- **Nonlinearity.** Unlike Maxwell's equations, the field equations are nonlinear in $g_{\mu\nu}$, so solutions cannot be superposed. Exact solutions exist only with high symmetry; general problems such as black-hole mergers require [numerical relativity](../computational-physics/).

**Action principle.** The same equations follow from varying the Einstein–Hilbert action with respect to $g^{\mu\nu}$:

$$S = \frac{c^4}{16\pi G}\int \left(R - 2\Lambda\right)\sqrt{-g}\,d^4x \;+\; S_{\rm matter}, \qquad T_{\mu\nu} = -\frac{2}{\sqrt{-g}}\frac{\delta S_{\rm matter}}{\delta g^{\mu\nu}}$$

Lovelock's theorem (1971) shows that in four dimensions $G_{\mu\nu}$ and $\Lambda g_{\mu\nu}$ are the only divergence-free, second-order tensors built from the metric, which is why the field equations are essentially unique. The full variation is under [The Einstein–Hilbert Action](tensor-formalism.html#route-2-the-einsteinhilbert-action).

## The Schwarzschild Solution

Karl Schwarzschild found the first exact solution in 1916: the vacuum field outside any static, spherically symmetric mass $M$.

$$ds^2 = -\left(1 - \frac{r_s}{r}\right)c^2dt^2 + \left(1 - \frac{r_s}{r}\right)^{-1}dr^2 + r^2\left(d\theta^2 + \sin^2\theta\,d\phi^2\right), \qquad r_s = \frac{2GM}{c^2}$$

**Birkhoff's theorem** guarantees that this is the *unique* spherically symmetric vacuum solution, even if the source is pulsating or collapsing. So a spherical star cannot emit gravitational waves, and the exterior of the Sun, a neutron star, and a non-rotating black hole are described by the same metric.

**Reading the metric.**

- The coordinate $r$ is defined so that a sphere at $r$ has area $4\pi r^2$; it is not the proper radial distance.
- The factor $(1 - r_s/r)$ on $dt^2$ is gravitational time dilation: a static clock at $r$ ticks at rate $d\tau/dt = \sqrt{1 - r_s/r}$ relative to one at infinity.
- The inverse factor on $dr^2$ stretches radial distances: the proper distance between two spheres exceeds the difference of their $r$ values.
- For $r \gg r_s$ the metric approaches Minkowski with $g_{00} \approx -(1 + 2\Phi/c^2)$, $\Phi = -GM/r$, recovering Newton.
- At $r = r_s$ the $g_{rr}$ component diverges, but this is a **coordinate singularity**: curvature invariants are finite there, and other coordinates (Eddington–Finkelstein, Kruskal–Szekeres) pass smoothly through. The surface $r = r_s$ is the **event horizon**. The genuine curvature singularity is at $r = 0$. See [Black Holes](black-holes.html).

For the Sun $r_s \approx 2.95$ km, for Earth $\approx 8.9$ mm, which is why relativistic corrections in the Solar System are of order $r_s/r \sim 10^{-6}$ to $10^{-9}$.

### Characteristic radii

Far away, orbits are Kepler's. Close in, gravity is stronger than the inverse-square law: the effective potential has an extra attractive term $\propto -r_s L^2/r^3$ that angular momentum cannot hold off. Three radii result, shown here with the clock rates that go with them.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 330" role="img" aria-label="Clock rate against radius outside a black hole for a static clock and for a clock in circular orbit, with the horizon, photon sphere and innermost stable orbit marked">
  <path class="grid" d="M60.0 18V264"/>
  <text class="t2" x="60" y="282" text-anchor="middle">0</text>
  <path class="grid" d="M140.5 18V264"/>
  <text class="t2" x="140" y="282" text-anchor="middle">1</text>
  <path class="grid" d="M221.0 18V264"/>
  <text class="t2" x="221" y="282" text-anchor="middle">2</text>
  <path class="grid" d="M301.5 18V264"/>
  <text class="t2" x="302" y="282" text-anchor="middle">3</text>
  <path class="grid" d="M382.0 18V264"/>
  <text class="t2" x="382" y="282" text-anchor="middle">4</text>
  <path class="grid" d="M462.5 18V264"/>
  <text class="t2" x="462" y="282" text-anchor="middle">5</text>
  <path class="grid" d="M543.0 18V264"/>
  <text class="t2" x="543" y="282" text-anchor="middle">6</text>
  <path class="grid" d="M623.5 18V264"/>
  <text class="t2" x="624" y="282" text-anchor="middle">7</text>
  <path class="grid" d="M704.0 18V264"/>
  <text class="t2" x="704" y="282" text-anchor="middle">8</text>
  <path class="grid" d="M60 264.0H704"/>
  <text class="t2" x="52" y="268" text-anchor="end">0</text>
  <path class="grid" d="M60 202.5H704"/>
  <text class="t2" x="52" y="206" text-anchor="end">0.25</text>
  <path class="grid" d="M60 141.0H704"/>
  <text class="t2" x="52" y="145" text-anchor="end">0.5</text>
  <path class="grid" d="M60 79.5H704"/>
  <text class="t2" x="52" y="84" text-anchor="end">0.75</text>
  <path class="grid" d="M60 18.0H704"/>
  <text class="t2" x="52" y="22" text-anchor="end">1</text>
  <path class="axis" d="M60 18V264H704"/>
  <text transform="translate(16 141) rotate(-90)" text-anchor="middle">rate of a clock, compared with far away</text>
  <rect class="box" x="60.0" y="18" width="80.5" height="246"/>
  <path class="s1" d="M140.5 264.0L141.0 243.8L141.6 235.5L142.1 229.3L142.7 224.0L143.2 219.5L143.8 215.4L144.9 208.2L146.0 202.0L147.0 196.5L148.1 191.6L149.2 187.0L150.3 182.9L151.4 179.0L153.1 173.6L154.7 168.8L156.3 164.3L158.0 160.1L159.6 156.3L161.8 151.5L164.0 147.1L166.2 143.1L168.3 139.3L170.5 135.8L181.7 120.9L190.7 111.5L199.7 103.8L208.7 97.4L217.7 91.9L226.7 87.1L235.7 82.9L244.7 79.2L253.7 75.9L262.8 73.0L271.8 70.3L280.8 67.9L289.8 65.7L298.8 63.7L307.8 61.9L316.8 60.2L325.8 58.6L334.8 57.1L343.8 55.8L352.8 54.5L361.8 53.3L370.8 52.2L379.8 51.2L388.8 50.2L397.8 49.3L406.8 48.4L415.8 47.6L424.8 46.8L433.8 46.1L442.9 45.4L451.9 44.7L460.9 44.1L469.9 43.5L478.9 42.9L487.9 42.3L496.9 41.8L505.9 41.3L514.9 40.8L523.9 40.4L532.9 39.9L541.9 39.5L550.9 39.1L559.9 38.7L568.9 38.3L577.9 37.9L586.9 37.6L595.9 37.2L604.9 36.9L613.9 36.6L623.0 36.3L632.0 36.0L641.0 35.7L650.0 35.4L659.0 35.1L668.0 34.9L677.0 34.6L686.0 34.4L695.0 34.1L704.0 33.9"/>
  <path class="s2 dash" d="M180.8 264.0L181.4 245.9L182.1 238.5L182.7 232.8L183.4 228.1L184.0 224.0L185.4 216.9L186.7 210.8L188.0 205.5L189.3 200.8L190.6 196.4L191.9 192.4L193.9 186.9L195.9 182.0L197.8 177.4L199.8 173.2L201.8 169.3L203.8 165.6L206.4 161.1L209.0 156.9L211.6 153.0L216.0 147.1L219.1 143.3L222.1 139.7L225.2 136.4L228.2 133.3L231.3 130.4L234.3 127.6L237.4 125.0L243.5 120.2L249.6 115.8L255.7 111.8L261.8 108.1L267.9 104.7L274.0 101.6L280.1 98.7L286.2 96.0L292.3 93.5L298.4 91.2"/>
  <path class="s2" d="M301.5 90.1L309.7 87.2L317.9 84.6L326.1 82.2L334.4 79.9L342.6 77.8L350.8 75.9L359.0 74.1L367.2 72.3L375.4 70.7L383.6 69.2L391.9 67.8L400.1 66.4L408.3 65.2L416.5 64.0L424.7 62.8L432.9 61.7L441.1 60.7L449.4 59.7L457.6 58.7L465.8 57.8L474.0 57.0L482.2 56.1L490.4 55.3L498.6 54.6L506.9 53.8L515.1 53.1L523.3 52.5L531.5 51.8L539.7 51.2L547.9 50.6L556.1 50.0L564.4 49.5L572.6 48.9L580.8 48.4L589.0 47.9L597.2 47.4L605.4 46.9L613.6 46.5L621.9 46.0L630.1 45.6L638.3 45.2L646.5 44.8L654.7 44.4L662.9 44.0L671.1 43.6L679.4 43.3L687.6 42.9L695.8 42.6L704.0 42.3"/>
  <path class="axis dash" d="M140.5 18V264"/>
  <path class="axis dash" d="M180.8 18V264"/>
  <path class="axis dash" d="M301.5 18V264"/>
  <text class="t2" x="136" y="254" text-anchor="end">horizon</text>
  <text class="t2" x="186" y="238">photon sphere, 1.5</text>
  <text class="t2" x="308" y="254">last stable orbit (ISCO), 3</text>
  <text class="t2" x="100" y="137" text-anchor="middle">no static</text>
  <text class="t2" x="100" y="153" text-anchor="middle">clocks</text>
  <text x="430" y="32">held at rest: √(1 − rₛ/r)</text>
  <text x="430" y="88">in circular orbit: √(1 − 3rₛ/2r)</text>
  <text class="t2" x="237" y="170">unstable</text>
  <text x="382" y="314" text-anchor="middle">radius r, in units of the Schwarzschild radius rₛ</text>
</svg>
<figcaption>Clock rates outside a non-rotating mass. A hovering clock stops at the horizon, seen from far away. An orbiting clock is slower still, because it also moves; its rate reaches zero at the photon sphere, where only light can orbit. Circular orbits inside $3r_s$ (dashed) are unstable. For ordinary stars and planets the surface lies far off the right-hand edge.</figcaption>
</figure>

| Radius | Value | Significance |
|--------|-------|--------------|
| Event horizon | $r_s = 2GM/c^2$ | Boundary from which no signal escapes to infinity |
| Photon sphere | $\tfrac{3}{2}r_s = 3GM/c^2$ | Unstable circular light orbits; sets the size of a black-hole "shadow" ($\approx 2.6\,r_s$ in radius as seen from afar) |
| Innermost stable circular orbit (ISCO) | $3r_s = 6GM/c^2$ | Inner edge of a thin accretion disk; matter inside plunges. Radiative efficiency of a disk ending here is about 5.7% of $mc^2$ |

For a rotating (Kerr) black hole the ISCO moves inward for prograde orbits, down to $GM/c^2$ for maximal spin, raising the efficiency to about 42%. Orbits and the photon sphere are treated in detail, with a light-ray lab, on [Black Holes](black-holes.html#orbits-the-photon-sphere-and-the-isco).

### Precession of orbits

The extra attraction also means that a bound orbit does not close. Each closest approach comes a little later than one full turn after the last, by

$$\Delta\phi = \frac{6\pi GM}{c^2 a(1-e^2)}$$

to leading order.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 265" role="img" aria-label="Computed orbit around a black hole: an ellipse whose point of closest approach rotates each orbit, tracing a rosette.">
  <path class="s1" d="M242.5 112.0L242.5 110.1L242.4 108.3L242.2 106.4L242.0 104.5L241.7 102.6L241.3 100.8L240.9 98.9L240.4 97.0L239.8 95.2L239.2 93.3L238.5 91.5L237.7 89.6L236.9 87.8L235.9 85.9L234.9 84.1L233.9 82.3L232.7 80.5L231.4 78.7L230.1 76.9L228.7 75.1L227.2 73.4L225.5 71.6L223.8 69.9L222.0 68.2L220.1 66.5L218.1 64.9L215.9 63.3L213.7 61.7L211.3 60.2L208.8 58.7L206.1 57.2L203.4 55.8L200.4 54.5L197.4 53.3L194.1 52.1L190.8 51.0L187.2 50.0L183.5 49.1L179.6 48.3L175.6 47.7L171.3 47.2L166.9 46.9L162.3 46.7L157.5 46.8L152.6 47.1L147.4 47.6L142.2 48.4L136.7 49.4L131.1 50.8L125.4 52.6L119.7 54.7L113.8 57.1L108.0 60.0L102.1 63.4L96.4 67.2L90.8 71.4L85.4 76.1L80.2 81.3L75.4 86.9L71.1 92.9L67.2 99.3L63.9 106.1L61.3 113.2L59.4 120.5L58.3 128.0L58.0 135.5L58.6 143.0L60.0 150.3L62.2 157.5L65.3 164.3L69.1 170.8L73.7 176.8L78.8 182.3L84.5 187.3L90.6 191.7L97.1 195.4L103.9 198.6L110.8 201.2L117.9 203.2L124.9 204.7L132.0 205.6L138.9 206.1L145.7 206.2L152.2 205.8L158.6 205.1L164.7 204.0L170.6 202.7L176.2 201.2L181.5 199.4L186.6 197.4L191.4 195.3L195.9 193.1L200.1 190.7L204.1 188.3L207.8 185.8L211.3 183.2L214.5 180.6L217.5 178.0L220.3 175.3L222.9 172.7L225.4 170.0L227.6 167.3L229.7 164.7L231.5 162.1L233.3 159.4L234.9 156.8L236.3 154.3L237.6 151.7L238.8 149.2L239.9 146.7L240.8 144.3L241.7 141.8L242.4 139.4L243.0 137.1L243.6 134.8L244.0 132.5L244.4 130.2L244.6 128.0L244.8 125.8L244.9 123.6L245.0 121.5L244.9 119.4L244.8 117.3L244.6 115.3L244.4 113.3L244.1 111.3L243.7 109.4L243.3 107.5L242.8 105.6L242.2 103.8L241.6 102.0L240.9 100.2L240.2 98.5L239.4 96.8L238.5 95.1L237.6 93.5L236.6 91.9L235.6 90.3L234.5 88.7L233.4 87.2L232.2 85.8L231.0 84.3L229.7 82.9L228.3 81.6L226.9 80.2L225.5 78.9L223.9 77.7L222.3 76.5L220.7 75.3L219.0 74.2L217.2 73.1L215.4 72.1L213.5 71.1L211.5 70.2L209.5 69.3L207.4 68.5L205.2 67.7L202.9 67.0L200.6 66.4L198.2 65.8L195.7 65.3L193.2 64.9L190.5 64.6L187.8 64.3L185.0 64.2L182.1 64.2L179.1 64.2L176.1 64.4L172.9 64.7L169.7 65.1L166.3 65.7L162.9 66.4L159.3 67.3L155.7 68.4L152.0 69.6L148.2 71.1L144.4 72.7L140.4 74.6L136.4 76.7L132.3 79.1L128.2 81.8L124.1 84.7L119.9 88.0L115.8 91.6L111.7 95.5L107.6 99.8L103.7 104.4L99.8 109.4L96.2 114.7L92.8 120.5L89.6 126.5L86.8 132.9L84.4 139.6L82.5 146.6L81.0 153.8L80.1 161.2L79.8 168.7L80.2 176.2L81.4 183.7L83.2 191.0L85.8 198.1L89.1 204.8L93.2 211.1L97.9 216.9L103.3 222.2L109.2 226.7L115.7 230.6L122.5 233.7L129.7 236.1L137.0 237.7L144.5 238.6L152.1 238.8L159.5 238.3L166.9 237.2L174.0 235.5L181.0 233.3L187.6 230.7L193.9 227.7L199.9 224.4L205.5 220.8L210.7 217.0L215.6 213.1L220.1 209.0L224.2 204.8L228.0 200.6L231.5 196.3L234.6 192.1L237.5 187.9L240.0 183.7L242.3 179.5L244.3 175.5L246.1 171.5L247.6 167.5L248.9 163.7L250.1 160.0L251.0 156.3L251.8 152.8L252.4 149.3L252.9 145.9L253.2 142.7L253.4 139.5L253.5 136.4L253.5 133.4L253.4 130.6L253.1 127.8L252.8 125.0L252.4 122.4L251.9 119.9L251.4 117.4L250.7 115.0L250.0 112.7L249.3 110.5L248.4 108.4L247.6 106.3L246.6 104.3L245.6 102.3L244.6 100.5L243.5 98.7L242.4 96.9L241.2 95.2L240.0 93.6L238.7 92.1L237.4 90.6L236.1 89.1L234.7 87.8L233.3 86.5L231.9 85.2L230.4 84.0L228.9 82.9L227.4 81.8L225.8 80.7L224.2 79.8L222.6 78.9L220.9 78.0L219.2 77.2L217.5 76.5L215.7 75.8L213.9 75.1L212.1 74.6L210.2 74.1L208.4 73.6L206.4 73.2L204.5 72.9L202.5 72.7L200.5 72.5L198.5 72.4L196.4 72.3L194.3 72.3L192.2 72.4L190.0 72.6L187.9 72.9L185.6 73.2L183.4 73.6L181.1 74.1L178.8 74.7L176.5 75.4L174.1 76.2L171.7 77.1L169.3 78.2L166.8 79.3L164.3 80.6L161.8 81.9L159.3 83.5L156.7 85.1L154.2 86.9L151.6 88.9L149.0 91.1L146.4 93.4L143.8 95.9L141.2 98.5L138.7 101.4L136.1 104.5L133.6 107.9L131.2 111.4L128.8 115.2L126.5 119.2L124.2 123.5L122.1 128.1L120.2 132.9L118.3 138.0L116.7 143.4L115.3 149.1L114.2 155.0L113.3 161.1L112.8 167.5L112.6 174.1L112.9 180.9L113.6 187.8L114.7 194.8L116.4 201.8L118.6 208.8L121.4 215.6L124.8 222.3L128.8 228.7L133.3 234.7L138.5 240.2L144.1 245.2L150.3 249.5L156.8 253.2L163.8 256.0L171.0 258.1L178.4 259.3L185.9 259.6L193.4 259.1L200.8 257.8L208.1 255.7L215.1 252.8L221.7 249.4L228.1 245.3L234.0 240.8L239.4 235.8L244.4 230.5L249.0 225.0L253.0 219.2L256.7 213.4L259.8 207.4L262.5 201.5L264.8 195.6L266.8 189.8L268.3 184.0L269.6 178.4L270.5 172.9L271.1 167.6L271.5 162.5L271.6 157.5L271.5 152.7L271.2 148.1L270.8 143.7L270.2 139.5L269.4 135.5L268.5 131.6L267.5 127.9L266.4 124.4L265.2 121.1L263.9 117.9L262.6 114.9L261.2 112.0L259.7 109.2L258.2 106.6L256.6 104.2L255.0 101.8L253.4 99.6L251.7 97.5L250.0 95.6L248.3 93.7L246.5 91.9L244.7 90.3L243.0 88.7L241.2 87.2L239.3 85.9L237.5 84.6L235.7 83.4L233.8 82.3L232.0 81.3L230.1 80.3L228.3 79.4L226.4 78.6L224.5 77.9L222.7 77.3L220.8 76.7L218.9 76.2L217.0 75.7L215.2 75.4L213.3 75.1L211.4 74.8L209.5 74.6L207.6 74.5L205.8 74.5L203.9 74.5L202.0 74.6L200.1 74.8L198.3 75.0L196.4 75.3L194.5 75.6L192.7 76.0L190.8 76.5L189.0 77.1L187.1 77.7L185.3 78.4L183.5 79.1L181.7 80.0L179.8 80.9L178.0 81.8L176.2 82.9L174.5 84.0L172.7 85.3L170.9 86.6L169.2 88.0L167.4 89.4L165.7 91.0L164.0 92.7L162.4 94.4L160.7 96.3L159.1 98.3L157.5 100.3L156.0 102.5L154.5 104.8L153.0 107.2L151.6 109.8L150.2 112.5L148.9 115.3L147.7 118.3L146.5 121.4L145.4 124.6L144.4 128.0L143.5 131.6L142.8 135.3L142.1 139.3L141.6 143.3L141.2 147.6L141.0 152.0L141.0 156.6L141.2 161.4L141.6 166.3L142.3 171.4L143.3 176.7L144.5 182.1L146.1 187.6L148.0 193.3L150.2 199.0L152.9 204.8L155.9 210.5L159.4 216.3L163.4 221.9L167.8 227.4L172.7 232.7L178.0 237.6L183.7 242.3L189.9 246.5L196.4 250.1L203.3 253.2L210.5 255.6L217.8 257.3L225.3 258.2L232.8 258.2L240.3 257.4L247.6 255.8L254.7 253.3L261.4 250.1L267.8 246.1L273.7 241.4L279.0 236.0L283.8 230.2L288.0 223.9L291.6 217.3L294.6 210.5L297.0 203.5L298.8 196.4L300.0 189.3L300.8 182.2L301.0 175.3L300.9 168.5L300.3 162.0L299.4 155.6L298.2 149.5L296.7 143.7L295.0 138.1L293.0 132.9L290.9 127.9L288.7 123.2L286.3 118.7L283.8 114.6L281.3 110.7L278.7 107.0L276.0 103.6L273.3 100.5L270.6 97.5L267.8 94.8L265.1 92.3L262.4 89.9L259.7 87.8L256.9 85.8L254.3 84.0L251.6 82.3L248.9 80.8L246.3 79.4L243.7 78.2L241.2 77.1L238.7 76.1L236.2 75.2L233.7 74.5L231.3 73.8L228.9 73.2L226.6 72.8L224.3 72.4L222.0 72.1L219.8 71.9L217.6 71.8L215.4 71.7L213.3 71.8L211.2 71.9L209.2 72.0L207.1 72.3L205.1 72.6L203.2 73.0L201.3 73.4L199.4 73.9L197.5 74.5L195.7 75.1L193.9 75.7L192.2 76.5L190.5 77.3L188.8 78.1L187.1 79.0L185.5 80.0L183.9 81.0L182.4 82.0L180.9 83.2L179.4 84.3L178.0 85.6L176.6 86.8L175.2 88.2L173.9 89.6L172.6 91.0L171.3 92.5L170.1 94.1L169.0 95.7L167.9 97.4L166.8 99.2L165.8 101.0L164.8 102.8L163.9 104.8L163.0 106.8L162.2 108.8L161.4 110.9L160.7 113.1L160.1 115.4L159.5 117.7L159.0 120.2L158.6 122.6L158.3 125.2L158.0 127.9L157.9 130.6L157.8 133.4L157.9 136.3L158.0 139.3L158.3 142.3L158.7 145.5L159.2 148.7L159.9 152.0L160.7 155.5L161.7 159.0L162.8 162.5L164.2 166.2L165.8 170.0L167.5 173.8L169.5 177.7L171.8 181.6L174.3 185.6L177.1 189.7L180.2 193.7L183.5 197.8L187.3 201.8L191.3 205.8L195.7 209.7L200.4 213.5L205.5 217.2L211.0 220.7L216.8 223.9L222.9 226.9L229.4 229.5L236.2 231.7L243.2 233.5L250.5 234.7L257.9 235.4L265.4 235.4L272.9 234.8L280.3 233.5L287.6 231.4L294.6 228.6L301.2 225.1L307.4 220.9L313.1 215.9L318.1 210.4L322.5 204.3L326.2 197.8L329.1 190.8L331.3 183.6L332.7 176.2L333.3 168.7L333.3 161.2L332.6 153.7L331.3 146.4L329.4 139.3L327.0 132.4L324.2 125.9L321.0 119.7L317.5 113.8L313.8 108.3L309.8 103.2L305.7 98.4L301.5 94.0L297.2 90.0L292.9 86.3L288.5 83.0L284.2 80.0L279.9 77.3L275.6 74.9L271.4 72.7L267.3 70.8L263.2 69.2L259.2 67.8L255.4 66.6L251.6 65.5L247.9 64.7L244.3 64.0L240.9 63.5L237.5 63.1L234.2 62.9L231.1 62.8L228.0 62.8L225.0 62.9L222.1 63.1L219.3 63.4L216.6 63.8L214.0 64.3L211.5 64.9L209.0 65.5L206.7 66.2L204.4 67.0L202.2 67.8L200.1 68.7L198.0 69.6L196.0 70.6L194.1 71.7L192.3 72.8L190.5 73.9L188.8 75.1L187.2 76.3L185.6 77.6L184.1 78.9L182.6 80.2L181.2 81.6L179.9 83.0L178.6 84.4L177.4 85.9L176.3 87.4L175.2 89.0L174.1 90.5L173.1 92.1L172.2 93.8L171.4 95.4L170.5 97.1L169.8 98.8L169.1 100.6L168.5 102.4L167.9 104.2L167.4 106.0L166.9 107.9L166.5 109.8L166.2 111.7L166.0 113.7L165.8 115.6L165.6 117.6L165.6 119.7L165.6 121.7L165.7 123.8L165.8 126.0L166.1 128.1L166.4 130.3L166.8 132.5L167.3 134.7L167.9 137.0"/>
  <circle class="f8" cx="205" cy="112" r="3.0"/>
  <circle class="f2" cx="242.5" cy="112.0" r="4.5"/>
  <circle class="f2" cx="237.3" cy="92.9" r="4.5"/>
  <circle class="f2" cx="223.1" cy="79.2" r="4.5"/>
  <circle class="f2" cx="203.9" cy="74.5" r="4.5"/>
  <circle class="f2" cx="185.0" cy="80.3" r="4.5"/>
  <text class="th" x="250.5" y="130.0">1</text>
  <text class="th" x="248.9" y="90.1" text-anchor="middle">2</text>
  <text class="th" x="229.6" y="71.3" text-anchor="middle">3</text>
  <text class="th" x="420.0" y="80.0">Semi-latus rectum 20 rₛ, eccentricity 0.6</text>
  <text x="420.0" y="104.0">closest approach advances 31° per orbit</text>
  <text class="th" x="420.0" y="152.0">Mercury: semi-latus rectum 1.9 × 10⁷ rₛ</text>
  <text x="420.0" y="176.0">advance 0.104″ per orbit</text>
  <text x="420.0" y="200.0">415 orbits a century: 43″</text>
</svg>
<figcaption>A bound orbit around a black hole, integrated from the Schwarzschild geodesic equation. The dot at the centre is the horizon to scale; numbers mark successive closest approaches. Mercury does the same thing, a million times more gently.</figcaption>
</figure>

### Gravitational time dilation and redshift

Light emitted at radius $r_e$ and received by a static observer at $r_o$ is shifted by

$$1 + z = \frac{\nu_e}{\nu_o} = \sqrt{\frac{1 - r_s/r_o}{1 - r_s/r_e}}$$

which is a redshift ($z > 0$) when the emitter is deeper in the well. In the weak-field limit $z \approx (\Phi_o - \Phi_e)/c^2$. At Earth's surface a height difference of $1$ m changes clock rates by about $1.1\times10^{-16}$ , which optical clocks now measure. In 2022 a group at JILA resolved the redshift across a single millimetre-tall cloud of strontium atoms.

### Worked example: GPS {#gps}

A satellite clock differs from one on the ground in two ways: it is higher, so gravity slows it less, and it moves. For a circular orbit of radius $r$, and a ground clock at sea level with potential $W_0/c^2 = 6.969\times10^{-10}$ (which includes the Earth's rotation), the fractional rate difference is

$$\frac{\Delta f}{f} = \underbrace{\frac{W_0}{c^2} - \frac{GM}{rc^2}}_{\text{higher potential}} \;-\; \underbrace{\frac{GM}{2rc^2}}_{v^2/2c^2}$$

With $GM/c^2 = 4.435$ mm for the Earth and $r = 26\,562$ km for GPS, the first part is $+5.30\times10^{-10}$, or $+45.8$ µs per day, and the second is $-0.83\times10^{-10}$, or $-7.2$ µs per day. The net gain is $4.46\times10^{-10}$, or **38.6 µs per day**.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 330" role="img" aria-label="Clock gain per day against orbit radius for circular Earth orbits, with the gravitational and velocity contributions and the net effect">
  <path class="grid" d="M120.5 18V284"/>
  <text class="t2" x="121" y="302" text-anchor="middle">10 000</text>
  <path class="grid" d="M287.2 18V284"/>
  <text class="t2" x="287" y="302" text-anchor="middle">20 000</text>
  <path class="grid" d="M453.9 18V284"/>
  <text class="t2" x="454" y="302" text-anchor="middle">30 000</text>
  <path class="grid" d="M620.6 18V284"/>
  <text class="t2" x="621" y="302" text-anchor="middle">40 000</text>
  <path class="grid" d="M60 284.0H704"/>
  <text class="t2" x="52" y="288" text-anchor="end">-40</text>
  <path class="grid" d="M60 233.3H704"/>
  <text class="t2" x="52" y="237" text-anchor="end">-20</text>
  <path class="grid" d="M60 182.7H704"/>
  <text class="t2" x="52" y="187" text-anchor="end">0</text>
  <path class="grid" d="M60 132.0H704"/>
  <text class="t2" x="52" y="136" text-anchor="end">20</text>
  <path class="grid" d="M60 81.3H704"/>
  <text class="t2" x="52" y="85" text-anchor="end">40</text>
  <path class="grid" d="M60 30.7H704"/>
  <text class="t2" x="52" y="35" text-anchor="end">60</text>
  <path class="axis" d="M60 18V284H704"/>
  <text x="382" y="322" text-anchor="middle">orbit radius (km)</text>
  <text transform="translate(16 151) rotate(-90)" text-anchor="middle">gain per day (µs)</text>
  <path class="axis" d="M60.0 182.7L704.0 182.7"/>
  <path class="s1" d="M62.2 179.5L65.3 175.3L68.4 171.4L71.5 167.6L74.6 164.1L77.7 160.7L80.8 157.5L83.9 154.5L87.0 151.6L90.1 148.8L93.2 146.2L96.3 143.6L101.0 140.1L105.7 136.7L110.3 133.5L115.0 130.5L119.7 127.7L124.3 125.0L129.0 122.5L133.6 120.1L138.3 117.8L143.0 115.7L147.6 113.6L152.3 111.7L163.2 107.4L172.5 104.1L181.8 101.1L191.1 98.3L200.5 95.7L209.8 93.3L219.1 91.1L228.4 89.0L237.8 87.1L247.1 85.3L256.4 83.6L265.7 82.0L275.1 80.5L284.4 79.1L293.7 77.7L303.0 76.5L312.4 75.3L321.7 74.1L331.0 73.0L340.3 72.0L349.7 71.0L359.0 70.1L368.3 69.2L377.6 68.3L387.0 67.5L396.3 66.7L405.6 65.9L414.9 65.2L424.3 64.5L433.6 63.9L442.9 63.2L452.2 62.6L461.6 62.0L470.9 61.4L480.2 60.9L489.5 60.3L498.9 59.8L508.2 59.3L517.5 58.8L526.8 58.4L536.2 57.9L545.5 57.5L554.8 57.0L564.1 56.6L573.5 56.2L582.8 55.9L592.1 55.5L601.4 55.1L610.8 54.8L620.1 54.4L629.4 54.1L638.7 53.8L648.1 53.4L657.4 53.1L666.7 52.8L676.0 52.5L685.4 52.2L694.7 52.0L704.0 51.7"/>
  <path class="s2" d="M62.2 257.3L66.8 254.3L71.5 251.4L76.1 248.8L80.8 246.4L85.5 244.1L90.1 242.0L94.8 240.1L99.4 238.2L104.1 236.5L108.8 234.9L113.4 233.4L118.1 231.9L122.8 230.6L127.4 229.3L132.1 228.0L136.7 226.9L141.4 225.8L146.1 224.7L150.7 223.8L163.2 221.3L172.5 219.7L181.8 218.2L191.1 216.8L200.5 215.5L209.8 214.3L219.1 213.2L228.4 212.1L237.8 211.2L247.1 210.3L256.4 209.4L265.7 208.6L275.1 207.9L284.4 207.1L293.7 206.5L303.0 205.8L312.4 205.2L321.7 204.7L331.0 204.1L340.3 203.6L349.7 203.1L359.0 202.6L368.3 202.2L377.6 201.8L387.0 201.3L396.3 201.0L405.6 200.6L414.9 200.2L424.3 199.9L433.6 199.5L442.9 199.2L452.2 198.9L461.6 198.6L470.9 198.3L480.2 198.0L489.5 197.8L498.9 197.5L508.2 197.3L517.5 197.0L526.8 196.8L536.2 196.6L545.5 196.3L554.8 196.1L564.1 195.9L573.5 195.7L582.8 195.5L592.1 195.3L601.4 195.2L610.8 195.0L620.1 194.8L629.4 194.6L638.7 194.5L648.1 194.3L657.4 194.2L666.7 194.0L676.0 193.9L685.4 193.7L694.7 193.6L704.0 193.5"/>
  <path class="sa" d="M62.2 254.1L65.3 247.9L68.4 242.0L71.5 236.4L74.6 231.1L77.7 226.0L80.8 221.2L83.9 216.7L87.0 212.3L90.1 208.2L93.2 204.2L96.3 200.4L99.4 196.8L102.6 193.3L105.7 190.0L108.8 186.8L111.9 183.7L115.0 180.7L118.1 177.9L121.2 175.1L124.3 172.5L127.4 169.9L132.1 166.3L136.7 162.8L141.4 159.5L146.1 156.4L150.7 153.4L163.2 146.1L172.5 141.1L181.8 136.6L191.1 132.4L200.5 128.5L209.8 124.9L219.1 121.6L228.4 118.5L237.8 115.6L247.1 112.9L256.4 110.3L265.7 107.9L275.1 105.7L284.4 103.6L293.7 101.5L303.0 99.6L312.4 97.8L321.7 96.1L331.0 94.5L340.3 92.9L349.7 91.4L359.0 90.0L368.3 88.7L377.6 87.4L387.0 86.2L396.3 85.0L405.6 83.9L414.9 82.8L424.3 81.7L433.6 80.7L442.9 79.8L452.2 78.8L461.6 77.9L470.9 77.1L480.2 76.2L489.5 75.4L498.9 74.7L508.2 73.9L517.5 73.2L526.8 72.5L536.2 71.8L545.5 71.1L554.8 70.5L564.1 69.9L573.5 69.3L582.8 68.7L592.1 68.2L601.4 67.6L610.8 67.1L620.1 66.6L629.4 66.1L638.7 65.6L648.1 65.1L657.4 64.6L666.7 64.2L676.0 63.7L685.4 63.3L694.7 62.9L704.0 62.5"/>
  <circle class="fa" cx="67.0" cy="244.5" r="5"/>
  <text x="75" y="271">Space Station −24</text>
  <circle class="fa" cx="396.6" cy="84.9" r="5"/>
  <text x="407" y="105">GPS +38.6</text>
  <circle class="fa" cx="656.7" cy="64.7" r="5"/>
  <text x="661" y="87" text-anchor="end">geostationary +46.6</text>
  <text class="t2" x="231" y="77" text-anchor="end">higher potential: fast</text>
  <text class="t2" x="454" y="218">orbital speed: slow</text>
  <text class="t2" x="123" y="199">zero at 9 545 km</text>
</svg>
<figcaption>Gain of an orbiting clock over one at sea level. Low satellites are dominated by speed and lose time; high ones are dominated by the gravitational potential and gain it. The two cancel at an altitude of about 3170 km.</figcaption>
</figure>

Light travels 11.6 km in 38.6 µs, so uncorrected clocks would spoil ranging within minutes. The satellites' 10.23 MHz clocks are therefore set to 10.22999999543 MHz before launch, a fractional offset of $-4.46\times10^{-10}$, and receivers correct for the remaining periodic part caused by slightly elliptical orbits.

The [twin paradox](special-relativity.html#the-twin-paradox) is the same idea without gravity: elapsed time belongs to a path through spacetime, not to a pair of dates.

## Experimental Tests

GR has passed every experimental test to date. Solar System tests are usually quoted in the **parameterized post-Newtonian (PPN)** framework, in which any metric theory is described by numbers such as $\gamma$ (space curvature produced per unit mass) and $\beta$ (nonlinearity), both equal to 1 in GR.

<figure class="fig fig--wide">
<svg viewBox="0 0 760 396" role="img" aria-label="Dot chart on a log scale of how large a deviation from general relativity each of twelve experiments still allows, from 10 to the minus 15 to about 0.2.">
  <path class="grid" d="M330.0 14V338"/>
  <text class="t2" x="330.0" y="356.0" text-anchor="middle">10⁻¹⁶</text>
  <path class="grid" d="M430.0 14V338"/>
  <text class="t2" x="430.0" y="356.0" text-anchor="middle">10⁻¹²</text>
  <path class="grid" d="M530.0 14V338"/>
  <text class="t2" x="530.0" y="356.0" text-anchor="middle">10⁻⁸</text>
  <path class="grid" d="M630.0 14V338"/>
  <text class="t2" x="630.0" y="356.0" text-anchor="middle">10⁻⁴</text>
  <path class="grid" d="M730.0 14V338"/>
  <text class="t2" x="730.0" y="356.0" text-anchor="middle">1</text>
  <text class="t2" x="318.0" y="34.0" text-anchor="end">Free fall independent of composition (MICROSCOPE)</text>
  <path class="axis" d="M365.8 30H730"/>
  <circle class="f1" cx="365.8" cy="30" r="6"/>
  <text class="t2" x="318.0" y="60.0" text-anchor="end">Speed of gravitational waves = c (GW170817)</text>
  <path class="axis" d="M366.9 56H730"/>
  <circle class="f3" cx="366.9" cy="56" r="6"/>
  <text class="t2" x="318.0" y="86.0" text-anchor="end">Earth and Moon fall alike towards the Sun</text>
  <path class="axis" d="M389.5 82H730"/>
  <circle class="f1" cx="389.5" cy="82" r="6"/>
  <text class="t2" x="318.0" y="112.0" text-anchor="end">Neutron star falls like a white dwarf</text>
  <path class="axis" d="M587.8 108H730"/>
  <circle class="f2" cx="587.8" cy="108" r="6"/>
  <text class="t2" x="318.0" y="138.0" text-anchor="end">Space curvature γ (Cassini)</text>
  <path class="axis" d="M614.0 134H730"/>
  <circle class="f1" cx="614.0" cy="134" r="6"/>
  <text class="t2" x="318.0" y="164.0" text-anchor="end">Redshift (Galileo satellites)</text>
  <path class="axis" d="M614.9 160H730"/>
  <circle class="f1" cx="614.9" cy="160" r="6"/>
  <text class="t2" x="318.0" y="190.0" text-anchor="end">Nonlinearity β (planetary ephemerides)</text>
  <path class="axis" d="M626.1 186H730"/>
  <circle class="f1" cx="626.1" cy="186" r="6"/>
  <text class="t2" x="318.0" y="216.0" text-anchor="end">Orbital decay of the Double Pulsar</text>
  <path class="axis" d="M632.8 212H730"/>
  <circle class="f2" cx="632.8" cy="212" r="6"/>
  <text class="t2" x="318.0" y="242.0" text-anchor="end">Frame dragging (LARES 2)</text>
  <path class="axis" d="M655.0 238H730"/>
  <circle class="f1" cx="655.0" cy="238" r="6"/>
  <text class="t2" x="318.0" y="268.0" text-anchor="end">Ringdown tone of GW250114</text>
  <path class="axis" d="M687.5 264H730"/>
  <circle class="f3" cx="687.5" cy="264" r="6"/>
  <text class="t2" x="318.0" y="294.0" text-anchor="end">Size of the M87* and Sgr A* rings</text>
  <path class="axis" d="M709.4 290H730"/>
  <circle class="f2" cx="709.4" cy="290" r="6"/>
  <text class="t2" x="318.0" y="320.0" text-anchor="end">Precession of the star S2</text>
  <path class="axis" d="M712.0 316H730"/>
  <circle class="f2" cx="712.0" cy="316" r="6"/>
  <text x="530.0" y="382.0" text-anchor="middle">largest fractional deviation from GR still allowed</text>
  <circle class="f1" cx="14" cy="378" r="5"/>
  <text class="t2" x="24.0" y="382.0">Solar System</text>
  <circle class="f2" cx="118" cy="378" r="5"/>
  <text class="t2" x="128.0" y="382.0">compact objects</text>
  <circle class="f3" cx="14" cy="358" r="5"/>
  <text class="t2" x="24.0" y="362.0">gravitational waves</text>
</svg>
<figcaption>Each dot is the uncertainty (one standard deviation or the published bound) of a test that agrees with GR; everything to its right is excluded. The quantities differ, so compare orders of magnitude only. Strong-field tests are newer and still a thousand or more times looser than the best Solar System ones. Values from the Particle Data Group review of June 2026 and the papers named in the text.</figcaption>
</figure>

### The classical tests

| Effect | GR prediction | Measured |
|--------|---------------|----------|
| **Perihelion precession** | $\Delta\phi = \dfrac{6\pi GM}{c^2 a(1-e^2)}$ per orbit; $42.98''$ per century for Mercury | Agrees to better than $10^{-3}$; the anomaly was known since Le Verrier (1859) and was GR's first success in 1915 |
| **Light deflection** | $\delta = \dfrac{4GM}{c^2 b}$, twice the Newtonian corpuscular value; $1.75''$ at the solar limb | Eddington's 1919 eclipse expedition (roughly 20% precision); VLBI of quasars now gives $\gamma$ to $\sim 10^{-4}$ |
| **Gravitational redshift** | $z \approx \Delta\Phi/c^2$ | Pound–Rebka tower (1959); Gravity Probe A hydrogen maser (1976, $7\times10^{-5}$); Galileo satellites in eccentric orbits (2018, $\sim 2\times10^{-5}$) |
| **Shapiro time delay** | Round-trip radar delay $\approx \dfrac{4GM}{c^3}\ln\dfrac{4r_1r_2}{b^2}$ | Cassini (2003): $\gamma - 1 = (2.1 \pm 2.3)\times10^{-5}$ |

The factor of 2 in light deflection is instructive: half comes from the time part of the metric (the Newtonian-like part), half from the spatial curvature, so light bending tests space curvature directly.

### Modern tests

- **Frame dragging and geodetic precession.** Gravity Probe B (2011) measured gyroscope precession in Earth orbit: geodetic $6601.8 \pm 18.3$ mas/yr (GR: $6606.1$) and frame dragging $37.2 \pm 7.2$ mas/yr (GR: $39.2$). In 2026 laser ranging to the LARES 2 and LAGEOS satellites reached a relative uncertainty of about one part in a thousand on frame dragging, ten times better than before.
- **Binary pulsars.** The orbit of the Hulse–Taylor pulsar, discovered in 1974, shrinks at the rate expected from gravitational-wave emission (Nobel Prize 1993). The Double Pulsar PSR J0737−3039 now confirms that rate to about $10^{-4}$ and measures several independent relativistic effects in one system (Kramer et al., 2021).
- **Stars around Sagittarius A\*.** The GRAVITY collaboration measured the gravitational redshift of the star S2 at closest approach (2018) and its Schwarzschild precession (2020), around a black hole of $4.3\times10^6\,M_\odot$.
- **Black-hole imaging.** The Event Horizon Telescope imaged the rings of M87\* (2019) and Sgr A\* (2022). Their diameters match the Kerr prediction to within about 10–20%.
- **Gravitational waves.** Detections since 2015 test GR where fields are strong and changing fast. GW170817 showed that gravity travels at $c$ to a few parts in $10^{15}$. The exceptionally loud GW250114 confirmed Hawking's area theorem and showed at least two of the tones with which a Kerr black hole should ring, the main one at the predicted frequency to about 2% (papers of September 2025 and January 2026). See [Gravitational Waves](gravitational-waves.html).
- **Cosmology.** The expansion history, the CMB, and structure growth are all modelled with GR; see [Relativistic Cosmology](cosmology.html). This is the regime where GR's predictions depend most on the unknown dark sector.

## Beyond Schwarzschild

The field equations support a small number of important exact solutions and a much larger set of approximation schemes:

| Solution or method | Describes | Where covered |
|--------------------|-----------|---------------|
| Kerr (1963) | Rotating black holes; frame dragging, ergosphere | [Black Holes](black-holes.html#the-kerr-solution) |
| Reissner–Nordström, Kerr–Newman | Charged (and rotating) black holes | [Black Holes](black-holes.html) |
| FLRW | Homogeneous, isotropic expanding universe | [Cosmology](cosmology.html) |
| de Sitter / anti-de Sitter | Maximally symmetric spacetimes with $\Lambda \neq 0$ | [Cosmology](cosmology.html#de-sitter-and-anti-de-sitter-space) |
| Linearized gravity | Weak fields and gravitational waves | [Gravitational Waves](gravitational-waves.html) |
| Post-Newtonian expansion | Slow-motion, weak-field systems (Solar System, early binary inspiral) | [Gravitational Waves](gravitational-waves.html#the-three-phases-inspiral-merger-ringdown) |
| Numerical relativity | Fully nonlinear dynamics: mergers, collapse | [Computational Physics](../computational-physics/) |

## Limitations and Open Problems

GR is a classical field theory, and it predicts its own limits:

- **Singularities.** The Penrose–Hawking singularity theorems show that, under reasonable energy conditions, gravitational collapse and the Big Bang produce geodesics that end in finite proper time. GR cannot describe what happens there.
- **Quantum gravity.** Quantizing the metric perturbatively gives a non-renormalizable theory; GR is best understood as a low-energy effective field theory valid far below the Planck scale ($\sim 10^{19}$ GeV). See [Quantum Gravity](quantum-gravity.html).
- **Black-hole information.** Hawking radiation appears to destroy information, in conflict with quantum unitarity. See [The Information Paradox](black-holes.html#the-information-paradox).
- **The dark sector.** About 95% of the cosmic energy budget is attributed to dark matter and dark energy, detected only gravitationally. Whether these reflect new matter or a failure of GR on large scales is open; galaxy-clustering data from DESI (2025), combined with other surveys, hint at dark energy that changes with time, but the significance depends on which supernova sample is used and has weakened with recalibration. See [Dark energy](cosmology.html#dark-energy-constant-or-evolving).
- **The cosmological constant problem.** Naive quantum-field-theory estimates of vacuum energy exceed the observed $\Lambda$ by up to about 120 orders of magnitude.

## See also

- [Tensor Formalism](tensor-formalism.html): manifolds, curvature and two derivations of the field equations.
- [Black Holes](black-holes.html): the Schwarzschild and Kerr geometries in full.
- [Cosmology](cosmology.html): GR applied to the universe as a whole.
- [Gravitational Waves](gravitational-waves.html): linearized gravity, sources and detectors.
- [Toward Quantum Gravity](quantum-gravity.html): where GR and quantum theory conflict.
