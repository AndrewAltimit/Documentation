---
layout: docs
title: "Classical Mechanics: Lagrangian & Hamiltonian Mechanics"
description: "Mechanics from energies instead of forces: stationary action, constraints, symmetry and conservation, phase space, and the route to quantum mechanics."
permalink: /docs/physics/classical-mechanics/lagrangian-hamiltonian.html
---

**Analytical mechanics** replaces vector forces with a single scalar function of energy. In the **Lagrangian** form you write down $T - V$ in whatever coordinates suit the problem, and the equations of motion follow mechanically, with no constraint forces to eliminate. In the **Hamiltonian** form the same motion becomes a flow in phase space, where conservation, stability and chaos can be read from the geometry. The payoff reaches beyond mechanics: symmetries produce conservation laws, and both formulations lead directly to quantum theory.

## Three Formulations of One Theory

Newtonian, Lagrangian, and Hamiltonian mechanics make identical predictions for classical systems; they differ in what they take as fundamental and in which problems they make easy. The coordinate-free version is in [Geometric Formalism](geometric-mechanics.html).

```mermaid
flowchart LR
    N["Newton<br/>F = dp/dt<br/>vectors in 3D space"] -->|"d'Alembert's principle<br/>(virtual work)"| La["Lagrange<br/>L(q, q̇, t)<br/>configuration space"]
    La -->|"Legendre transform<br/>p = ∂L/∂q̇"| Ha["Hamilton<br/>H(q, p, t)<br/>phase space"]
    Ha -->|"generating function<br/>that makes H = 0"| HJ["Hamilton-Jacobi<br/>PDE for S(q, t)"]
    Ha -->|"Poisson bracket → commutator/iħ"| QM["Quantum mechanics<br/>(canonical quantization)"]
    HJ -->|"ψ ≈ A e^(iS/ħ)<br/>(WKB limit)"| QM
    La -->|"sum over paths<br/>weighted by e^(iS/ħ)"| QM
```

| Aspect | Newtonian | Lagrangian | Hamiltonian |
|--------|-----------|------------|-------------|
| Fundamental object | Force $\vec{F}$ | Lagrangian $L(q, \dot{q}, t)$ | Hamiltonian $H(q, p, t)$ |
| State variables | $\vec{r}, \vec{v}$ | $q_i, \dot{q}_i$ | $q_i, p_i$ |
| Equations of motion | $3N$ second-order ODEs | $n$ second-order ODEs | $2n$ first-order ODEs |
| Constraints | Explicit constraint forces | Eliminated by choice of coordinates | Eliminated by choice of coordinates |
| Symmetries | Found by inspection | Noether's theorem; cyclic coordinates | Poisson brackets; canonical transformations |
| Arena | Physical space $\mathbb{R}^3$ | Configuration space $Q$ (velocity phase space $TQ$) | Phase space $T^*Q$ |
| Best for | Direct force problems, dissipation | Constrained systems, field theory | Phase-space geometry, chaos, perturbation theory, quantization |

Here $n$ is the number of **degrees of freedom**: the number of independent coordinates needed to specify the configuration after constraints are imposed. $N$ free particles have $3N$; a rigid body has 6; a double pendulum in a plane has 2.

## Lagrangian Mechanics

### Hamilton's Principle

The Lagrangian of a system with kinetic energy $T$ and potential energy $V$ is

$$
L(q, \dot{q}, t) = T - V,
$$

and the **action** of a path $q(t)$ between fixed times $t_1$ and $t_2$ is

$$
S[q] = \int_{t_1}^{t_2} L(q, \dot{q}, t)\, dt.
$$

**Hamilton's principle** states that the physical path makes the action *stationary*: $\delta S = 0$ for every variation $\delta q(t)$ that vanishes at the endpoints. The traditional name "principle of least action" is slightly inaccurate. The action is a minimum only for sufficiently short paths; in general the true path can be a saddle point of $S$ (for example, a harmonic oscillator followed for longer than half a period).

<figure class="fig">
<svg viewBox="0 0 720 345" role="img" aria-label="Left: the parabolic path of a thrown ball and four varied paths sharing its endpoints. Right: the action of each path, a parabola with its minimum at the true path">
  <text x="50" y="20" class="th">paths between the same two events</text>
  <path class="grid" d="M50 56L50 296"/>
  <text x="50" y="314" class="t2" text-anchor="middle">0</text>
  <path class="grid" d="M125 56L125 296"/>
  <text x="125" y="314" class="t2" text-anchor="middle">0.5</text>
  <path class="grid" d="M200 56L200 296"/>
  <text x="200" y="314" class="t2" text-anchor="middle">1</text>
  <path class="grid" d="M275 56L275 296"/>
  <text x="275" y="314" class="t2" text-anchor="middle">1.5</text>
  <path class="grid" d="M350 56L350 296"/>
  <text x="350" y="314" class="t2" text-anchor="middle">2</text>
  <path class="grid" d="M50 296L350 296"/>
  <text x="43" y="300" class="t2" text-anchor="end">0</text>
  <path class="grid" d="M50 241.5L350 241.5"/>
  <text x="43" y="245.5" class="t2" text-anchor="end">2</text>
  <path class="grid" d="M50 186.9L350 186.9"/>
  <text x="43" y="190.9" class="t2" text-anchor="end">4</text>
  <path class="grid" d="M50 132.4L350 132.4"/>
  <text x="43" y="136.4" class="t2" text-anchor="end">6</text>
  <path class="grid" d="M50 77.8L350 77.8"/>
  <text x="43" y="81.8" class="t2" text-anchor="end">8</text>
  <path class="axis" d="M50 296L350 296"/>
  <path class="axis" d="M50 56L50 296"/>
  <text x="200" y="333" class="t2" text-anchor="middle">time (s)</text>
  <text x="46" y="47" class="t2">height (m)</text>
  <path class="edge dash" d="M50 296L57.5 289.4L65 283.4L72.5 278L80 273.1L87.5 268.8L96.5 264.2L105.5 260.2L114.5 256.8L123.5 254L132.5 251.5L143 249.2L153.5 247.4L164 246L176 244.9L188 244.3L200 244L212 244.3L224 244.9L236 246L246.5 247.4L257 249.2L267.5 251.5L276.5 254L285.5 256.8L294.5 260.2L303.5 264.2L312.5 268.8L320 273.1L327.5 278L335 283.4L342.5 289.4L350 296"/>
  <path class="edge dash" d="M50 296L57.5 286.2L66.5 275.2L75.5 265.2L84.5 256L93.5 247.7L102.5 240.1L111.5 233.4L122 226.4L131 221.2L141.5 216L150.5 212.3L161 208.8L170 206.5L180.5 204.5L189.5 203.5L200 203.1L210.5 203.5L219.5 204.5L230 206.5L239 208.8L249.5 212.3L258.5 216L269 221.2L278 226.4L288.5 233.4L297.5 240.1L306.5 247.7L315.5 256L324.5 265.2L333.5 275.2L342.5 286.2L350 296"/>
  <path class="edge dash" d="M50 296L60.5 273.4L69.5 255.2L80 235.2L89 219.2L99.5 202L108.5 188.5L117.5 176.1L126.5 165L132.5 158.2L137 153.5L146 145L150.5 141.3L155 137.8L159.5 134.7L164 131.9L168.5 129.4L173 127.3L177.5 125.5L182 124L186.5 122.8L191 122L195.5 121.5L200 121.3L204.5 121.5L209 122L213.5 122.8L218 124L222.5 125.5L227 127.3L231.5 129.4L236 131.9L240.5 134.7L245 137.8L249.5 141.3L254 145L263 153.5L267.5 158.2L273.5 165L282.5 176.1L291.5 188.5L300.5 202L311 219.2L320 235.2L330.5 255.2L339.5 273.4L350 296"/>
  <path class="edge dash" d="M50 296L60.5 268.9L71 243.3L81.5 219.2L90.5 199.8L101 178.8L110 162.3L119 147.1L128 133.4L137 121.2L141.5 115.6L146 110.5L150.5 105.7L155 101.4L159.5 97.4L164 93.9L168.5 90.7L173 88L177.5 85.7L182 83.8L186.5 82.3L191 81.3L195.5 80.6L200 80.4L204.5 80.6L209 81.3L213.5 82.3L218 83.8L222.5 85.7L227 88L231.5 90.7L236 93.9L240.5 97.4L245 101.4L249.5 105.7L254 110.5L258.5 115.6L263 121.2L272 133.4L281 147.1L290 162.3L299 178.8L309.5 199.8L318.5 219.2L329 243.3L339.5 268.9L350 296"/>
  <path class="s1" d="M50 296L59 280.4L68 265.8L78.5 250L87.5 237.5L96.5 225.9L107 213.6L116 204.2L125 195.7L131 190.5L135.5 187L144.5 180.5L153.5 175.1L162.5 170.6L168.5 168.1L173 166.6L182 164.2L191 162.7L195.5 162.3L200 162.2L204.5 162.3L210.5 162.9L219.5 164.5L228.5 167.1L237.5 170.6L246.5 175.1L255.5 180.5L264.5 187L270.5 191.8L275 195.7L284 204.2L293 213.6L303.5 225.9L312.5 237.5L321.5 250L330.5 263.5L339.5 277.9L350 296"/>
  <circle class="f1" cx="50" cy="296" r="5"/>
  <circle class="f1" cx="350" cy="296" r="5"/>
  <text x="200" y="75.1" class="t2" text-anchor="middle">ε = +3 m</text>
  <text x="200" y="261.2" class="t2" text-anchor="middle">ε = −3 m</text>
  <text x="430" y="20" class="th">action of each path</text>
  <path class="grid" d="M452.5 56L452.5 296"/>
  <text x="452.5" y="314" class="t2" text-anchor="middle">−3</text>
  <path class="grid" d="M508.8 56L508.8 296"/>
  <text x="508.8" y="314" class="t2" text-anchor="middle">−1.5</text>
  <path class="grid" d="M565 56L565 296"/>
  <text x="565" y="314" class="t2" text-anchor="middle">0</text>
  <path class="grid" d="M621.2 56L621.2 296"/>
  <text x="621.2" y="314" class="t2" text-anchor="middle">1.5</text>
  <path class="grid" d="M677.5 56L677.5 296"/>
  <text x="677.5" y="314" class="t2" text-anchor="middle">3</text>
  <path class="grid" d="M430 248L700 248"/>
  <text x="423" y="252" class="t2" text-anchor="end">−30</text>
  <path class="grid" d="M430 188L700 188"/>
  <text x="423" y="192" class="t2" text-anchor="end">−25</text>
  <path class="grid" d="M430 128L700 128"/>
  <text x="423" y="132" class="t2" text-anchor="end">−20</text>
  <path class="grid" d="M430 68L700 68"/>
  <text x="423" y="72" class="t2" text-anchor="end">−15</text>
  <path class="axis" d="M430 296L700 296"/>
  <path class="axis" d="M430 56L430 296"/>
  <text x="565" y="333" class="t2" text-anchor="middle">size ε of the detour (m)</text>
  <text x="426" y="47" class="t2">S (J·s)</text>
  <path class="edge" d="M430 81.1L438.2 103.6L446.4 124.8L454.5 144.5L462.7 162.8L470.9 179.7L479.1 195.2L487.3 209.3L495.5 222L503.6 233.3L509.1 240L514.5 246.1L522.7 254.1L525.5 256.5L530.9 260.7L536.4 264.3L539.1 265.9L544.5 268.5L547.3 269.6L550 270.6L555.5 272L558.2 272.5L563.6 272.9L569.1 272.8L571.8 272.5L577.3 271.4L580 270.6L585.5 268.5L588.2 267.3L593.6 264.3L596.4 262.6L601.8 258.7L607.3 254.1L615.5 246.1L623.6 236.7L631.8 225.9L640 213.7L648.2 200.1L656.4 185.1L664.5 168.6L672.7 150.8L680.9 131.5L691.8 103.6L700 81.1"/>
  <circle class="head" cx="452.5" cy="139.7" r="5"/>
  <circle class="head" cx="508.8" cy="239.6" r="5"/>
  <circle class="f1" cx="565" cy="272.9" r="5"/>
  <circle class="head" cx="621.2" cy="239.6" r="5"/>
  <circle class="head" cx="677.5" cy="139.7" r="5"/>
  <text x="565" y="224" text-anchor="middle">true path: −32.1</text>
</svg>
<figcaption>A 1 kg ball thrown up and caught 2 s later. Each dashed path adds a detour ε sin(π<i>t</i>/2) to the true one. The action has zero slope at ε = 0: a small detour costs nothing to first order, and that is what the Euler-Lagrange equation expresses.</figcaption>
</figure>

### The Euler-Lagrange Equations

Varying the path and integrating the $\delta\dot{q}$ term by parts gives

$$
\delta S = \int_{t_1}^{t_2} \sum_i \left[\frac{\partial L}{\partial q_i} - \frac{d}{dt}\frac{\partial L}{\partial \dot{q}_i}\right]\delta q_i\, dt + \left[\sum_i \frac{\partial L}{\partial \dot{q}_i}\,\delta q_i\right]_{t_1}^{t_2}.
$$

The boundary term vanishes because $\delta q_i(t_1) = \delta q_i(t_2) = 0$. For $\delta S = 0$ to hold for arbitrary independent $\delta q_i$, each bracket must vanish separately. This gives the **Euler-Lagrange equations**:

$$
\frac{d}{dt}\left(\frac{\partial L}{\partial \dot{q}_i}\right) - \frac{\partial L}{\partial q_i} = 0, \qquad i = 1, \ldots, n.
$$

Three terms appear often enough to have names:

| Term | Definition | Notes |
|----------|------------|-------|
| Generalized (canonical) momentum | $p_i = \partial L / \partial \dot{q}_i$ | Equals $m\dot{x}$ only in Cartesian coordinates with velocity-independent $V$. For an angle it is an angular momentum. |
| Generalized force | $\partial L / \partial q_i$ | With it, the Euler-Lagrange equation reads $\dot{p}_i = \partial L/\partial q_i$. |
| Cyclic (ignorable) coordinate | $q_k$ absent from $L$ | Then $\dot{p}_k = 0$: its conjugate momentum is conserved. |

The Lagrangian is not unique. Adding a total time derivative, $L \to L + \frac{d}{dt}F(q, t)$, changes $S$ only by boundary terms and leaves the equations of motion unchanged.

### Worked Example: The Simple Pendulum

A mass $m$ on a rigid, massless rod of length $\ell$ has one degree of freedom, the angle $\theta$ from the vertical. Measuring height from the lowest point,

$$
L = \tfrac{1}{2}m\ell^2\dot{\theta}^2 - mg\ell(1 - \cos\theta).
$$

The two partial derivatives are $\partial L/\partial\dot\theta = m\ell^2\dot\theta$ and $\partial L/\partial\theta = -mg\ell\sin\theta$, so the Euler-Lagrange equation is

$$
\ddot{\theta} + \frac{g}{\ell}\sin\theta = 0.
$$

The rod tension never appears: choosing $\theta$ as the coordinate builds the constraint in. For small swings, $\sin\theta \approx \theta$ gives simple harmonic motion at $\omega_0 = \sqrt{g/\ell}$ (see [Oscillations & Waves](waves.html)).

### Worked Example: A Bead on a Spinning Hoop

A bead of mass $m$ slides without friction on a vertical hoop of radius $R$ that a motor turns at a constant rate $\Omega$ about its vertical diameter. The bead's position is one angle $\theta$, measured from the bottom. Its velocity has a part along the hoop, $R\dot\theta$, and a part around the axis, $\Omega R\sin\theta$:

$$
L = \tfrac{1}{2}mR^2\left(\dot\theta^2 + \Omega^2\sin^2\theta\right) - mgR(1 - \cos\theta).
$$

The Euler-Lagrange equation is

$$
\ddot\theta = \sin\theta\left(\Omega^2\cos\theta - \frac{g}{R}\right),
$$

with no mention of the force the hoop exerts. Reading off the equilibria: $\theta = 0$ always, and $\cos\theta_0 = g/(R\Omega^2)$ once $\Omega^2 > g/R$. For $R = 10\ \text{cm}$ the critical rate is $9.9\ \text{rad/s}$, about 1.6 turns per second.

<figure class="fig">
<svg viewBox="0 0 720 350" role="img" aria-label="A bead on a spinning vertical hoop and its effective potential at three rotation rates">
  <text x="140" y="30" class="th" text-anchor="middle">bead on a spinning hoop</text>
  <path class="axis dash" d="M140 48L140 300"/>
  <circle class="edge" cx="140" cy="170" r="95"/>
  <path class="axis" d="M140 170L222.3 217.5"/>
  <circle class="f1" cx="222.3" cy="217.5" r="8"/>
  <circle class="head" cx="140" cy="170" r="2.5"/>
  <text x="150" y="208" class="ti">θ</text>
  <text x="182" y="184" class="ti">R</text>
  <text x="236.3" y="223.5" class="ti">m</text>
  <path class="edge" d="M123.8 55.7L119.8 57L117.6 57.9L116 59L114.8 60.1L114.1 61.2L114 62.4L114.5 63.5L115.5 64.7L117 65.7L119 66.7L121.4 67.6L127.5 69L132.7 69.7L138.3 70L145.8 69.8L152.9 69L157.5 67.9L160.1 67.1L162.3 66.1L164 65.1L165.2 64L165.9 62.8L166 61.7L165.6 60.5L165.1 60"/>
  <text x="174" y="66" class="ti">Ω</text>
  <path class="grid" d="M380.5 40L380.5 290"/>
  <text x="380.5" y="308" class="t2" text-anchor="middle">−120°</text>
  <path class="grid" d="M451.5 40L451.5 290"/>
  <text x="451.5" y="308" class="t2" text-anchor="middle">−60°</text>
  <path class="grid" d="M522.5 40L522.5 290"/>
  <text x="522.5" y="308" class="t2" text-anchor="middle">0°</text>
  <path class="grid" d="M593.5 40L593.5 290"/>
  <text x="593.5" y="308" class="t2" text-anchor="middle">60°</text>
  <path class="grid" d="M664.5 40L664.5 290"/>
  <text x="664.5" y="308" class="t2" text-anchor="middle">120°</text>
  <path class="grid" d="M345 230.5L700 230.5"/>
  <text x="338" y="234.5" class="t2" text-anchor="end">0</text>
  <path class="grid" d="M345 171L700 171"/>
  <text x="338" y="175" class="t2" text-anchor="end">0.5</text>
  <path class="grid" d="M345 111.4L700 111.4"/>
  <text x="338" y="115.4" class="t2" text-anchor="end">1</text>
  <path class="grid" d="M345 51.9L700 51.9"/>
  <text x="338" y="55.9" class="t2" text-anchor="end">1.5</text>
  <path class="axis" d="M345 290L700 290"/>
  <path class="axis" d="M345 40L345 290"/>
  <text x="522.5" y="327" class="t2" text-anchor="middle">angle θ</text>
  <text x="341" y="31" class="t2">effective potential ÷ mgR</text>
  <path class="edge dash" d="M372.6 40.3L382.4 54.8L393.9 73.4L404.6 91.5L430.4 136.5L443.8 158.8L450 168.6L456.2 178L462.4 186.7L467.8 193.8L474.9 202.3L482 209.9L489.1 216.4L495.4 221.1L498.9 223.4L502.5 225.3L508.7 228L512.3 229.1L515.8 229.9L519.4 230.4L522.1 230.5L524.7 230.4L528.3 230L531.8 229.3L535.4 228.3L541.6 225.8L545.2 223.9L548.7 221.7L555.9 216.4L563 209.9L570.1 202.3L577.2 193.8L582.6 186.7L588.8 178L595 168.6L601.2 158.8L614.6 136.5L640.4 91.5L651.1 73.4L662.6 54.8L672.4 40.3"/>
  <path class="s3" d="M354.8 40.8L361 53.4L367.2 66.7L395.7 130.7L401.9 143.9L408.2 156.4L416.2 171.3L423.3 183.1L427.7 189.7L431.3 194.6L438.4 203.3L442 207.1L446.4 211.4L450 214.4L454.4 217.7L458 220L462.4 222.4L466.9 224.5L471.3 226.1L475.8 227.4L480.2 228.4L485.6 229.2L490.9 229.8L502.5 230.4L522.1 230.5L542.5 230.4L554.1 229.8L559.4 229.2L564.8 228.4L569.2 227.4L573.7 226.1L578.1 224.5L582.6 222.4L587 220L590.6 217.7L595 214.4L598.6 211.4L603 207.1L606.6 203.3L613.7 194.6L617.3 189.7L621.7 183.1L628.8 171.3L636.8 156.4L643.1 143.9L649.3 130.7L677.8 66.7L684 53.4L690.2 40.8"/>
  <path class="s1" d="M345.9 40.2L352.1 56.3L359.2 76.4L383.3 149.5L392.2 175.3L396.6 187.4L401.1 198.7L405.5 209.3L409.9 218.9L415.3 229.2L420.6 238L425.1 244.2L427.7 247.5L430.4 250.3L433.1 252.8L435.8 254.8L438.4 256.6L441.1 258L443.8 259L446.4 259.7L449.1 260.1L451.8 260.2L455.3 260L459.8 259L463.3 257.8L467.8 255.9L475.8 251.4L494.5 239.7L499.8 236.7L504.3 234.6L508.7 232.9L512.3 231.8L516.7 230.9L520.3 230.5L524.7 230.5L530.1 231.2L535.4 232.6L540.7 234.6L545.2 236.7L550.5 239.7L568.3 250.9L574.5 254.5L580.8 257.5L584.3 258.7L587 259.5L590.6 260.1L594.1 260.2L597.7 259.9L600.4 259.3L603.9 258L606.6 256.6L610.1 254.2L612.8 252L617.3 247.5L620.8 243.1L624.4 238L627.9 232.3L631.5 225.9L635.9 217.1L639.5 209.3L643.9 198.7L650.2 182.7L656.4 165.2L663.5 144.2L685.8 76.4L692.9 56.3L699.1 40.2"/>
  <circle class="f1" cx="451.5" cy="260.2" r="5"/>
  <circle class="f1" cx="593.5" cy="260.2" r="5"/>
  <circle class="s1" cx="522.5" cy="230.5" r="5"/>
  <text x="522.5" y="73.3" class="t2" text-anchor="middle">Ω = 0</text>
  <path class="grid" d="M498.8 69.8L404.2 90.8"/>
  <text x="522.5" y="156.7" class="t2" text-anchor="middle">critical: flat at the bottom</text>
  <path class="grid" d="M522.5 161.4L477.5 225.8"/>
  <text x="522.5" y="278.1" text-anchor="middle">twice the critical Ω²: rests at ±60°</text>
</svg>
<figcaption>Left: a bead slides without friction on a hoop turned at a fixed rate Ω. Right: below the critical rate the bottom is the only stable point. Above it the bottom becomes a hilltop and two new minima appear at ±θ₀, where cos θ₀ = <i>g</i>/<i>R</i>Ω².</figcaption>
</figure>

The bead behaves like a particle in the effective potential $V_{\text{eff}} = mgR(1 - \cos\theta) - \tfrac{1}{2}mR^2\Omega^2\sin^2\theta$. The conserved quantity is $h = \tfrac{1}{2}mR^2\dot\theta^2 + V_{\text{eff}}$. It is *not* the energy $T + V$, because the motor does work on the bead. The sudden appearance of two new equilibria as $\Omega$ grows is a pitchfork [bifurcation](chaos-and-computational.html#bifurcations-and-routes-to-chaos).

### Constraints and Lagrange Multipliers

Constraints are classified by whether they can be written as relations among coordinates:

| Type | Form | Example | Treatment |
|------|------|---------|-----------|
| Holonomic | $f(q_1, \ldots, q_n, t) = 0$ | Pendulum rod: $x^2 + y^2 - \ell^2 = 0$ | Eliminate a coordinate, or use a multiplier |
| Nonholonomic (velocity) | $\sum_i a_i(q)\,\dot{q}_i + a_0(q) = 0$, not integrable | Rolling ball or ice skate that can steer | Multipliers required |
| Scleronomic / rheonomic | Constraint without / with explicit $t$ | Fixed wire / wire moved by a motor | Rheonomic constraints generally break energy conservation |

When it is inconvenient to eliminate coordinates, or when the constraint force itself is wanted, keep all coordinates and add one multiplier $\lambda_k$ per holonomic constraint $f_k(q, t) = 0$:

$$
\frac{d}{dt}\left(\frac{\partial L}{\partial \dot{q}_i}\right) - \frac{\partial L}{\partial q_i} = \sum_k \lambda_k \frac{\partial f_k}{\partial q_i}.
$$

These $n$ equations plus the constraint equations determine both the motion and the $\lambda_k$. The right-hand side is the **generalized constraint force**. For the pendulum in Cartesian coordinates with $f = x^2 + y^2 - \ell^2$, it works out to $\lambda = -T/(2\ell)$, where $T$ is the rod tension, so the tension that the angle coordinate hid is recovered.

For nonholonomic constraints the same right-hand side is used with $\partial f_k/\partial q_i$ replaced by the coefficients $a_{ki}$ (the Lagrange-d'Alembert principle). Nonholonomic dynamics does *not* follow from a stationary-action principle with the constraint imposed on the varied paths; that "vakonomic" approach gives different and physically incorrect equations for rolling bodies.

### Non-Conservative and Velocity-Dependent Forces

Forces that are not derived from a potential enter as **generalized forces** $Q_i = \sum_j \vec{F}_j \cdot \partial\vec{r}_j/\partial q_i$ on the right-hand side:

$$
\frac{d}{dt}\left(\frac{\partial L}{\partial \dot{q}_i}\right) - \frac{\partial L}{\partial q_i} = Q_i.
$$

Linear viscous drag can be packaged in the **Rayleigh dissipation function** $\mathcal{F} = \tfrac{1}{2}\sum_i b_i \dot{q}_i^2$, with $Q_i = -\partial\mathcal{F}/\partial\dot{q}_i$.

Some forces are velocity dependent yet still fit into a Lagrangian. The most important is the Lorentz force on a charge $q$ in electromagnetic potentials $\phi$ and $\vec{A}$:

$$
L = \tfrac{1}{2}m\dot{\vec{r}}^{\,2} - q\phi(\vec{r}, t) + q\,\dot{\vec{r}}\cdot\vec{A}(\vec{r}, t).
$$

The Euler-Lagrange equations reproduce $m\ddot{\vec{r}} = q(\vec{E} + \dot{\vec{r}}\times\vec{B})$, while the canonical momentum becomes $\vec{p} = m\dot{\vec{r}} + q\vec{A}$, which is not the mechanical momentum. This distinction is the starting point for minimal coupling in quantum mechanics and gauge theory.

### Noether's Theorem

Emmy Noether's first theorem (1918) states that every continuous symmetry of the action yields a conserved quantity. In its simplest form: if $L$ is unchanged, to first order, under $q_i \to q_i + \varepsilon\,\xi_i(q)$, then

$$
Q = \sum_i \frac{\partial L}{\partial \dot{q}_i}\,\xi_i(q)
$$

is constant along every solution. If $L$ changes by a total derivative, $\delta L = \varepsilon\, dF/dt$, the conserved charge is $Q - F$ instead; this case covers Galilean boosts, whose conserved quantity is the center-of-mass motion. For time translation, when $\partial L/\partial t = 0$, the conserved quantity is the **energy function**

$$
h = \sum_i \dot{q}_i \frac{\partial L}{\partial \dot{q}_i} - L,
$$

which equals $T + V$ when the constraints are time-independent and $V$ does not depend on velocity.

| Symmetry of the action | Conserved quantity |
|------------------------|--------------------|
| Time translation ($\partial L/\partial t = 0$) | Energy $h$ |
| Spatial translation | Linear momentum |
| Rotation | Angular momentum |
| Galilean boost | Center-of-mass motion ($M\vec{R} - \vec{P}t$) |
| Global phase rotation of a complex field | Electric charge (particle number) |

A cyclic coordinate is the simplest case: shifting $q_k$ is a symmetry, and the Noether charge is $p_k$. *Local* (gauge) symmetries fall under Noether's second theorem, which gives identities among the equations of motion rather than new conserved quantities; charge conservation follows from the global part of the gauge group.

### Worked Example: The Double Pendulum

For a planar double pendulum (two point masses on rigid rods), a Newtonian treatment requires both rod tensions, which change direction continuously. A Lagrangian treatment needs only the two angles. The derivation can be automated with SymPy:

```python
import sympy as sp
from sympy.calculus.euler import euler_equations
from scipy.integrate import solve_ivp

t = sp.symbols("t")
m1, m2, l1, l2, g = sp.symbols("m1 m2 l1 l2 g", positive=True)
th1, th2 = sp.Function("theta1")(t), sp.Function("theta2")(t)

# Cartesian positions written in terms of the two generalized coordinates
x1, y1 = l1 * sp.sin(th1), -l1 * sp.cos(th1)
x2, y2 = x1 + l2 * sp.sin(th2), y1 - l2 * sp.cos(th2)

T = m1 * (x1.diff(t)**2 + y1.diff(t)**2) / 2 + m2 * (x2.diff(t)**2 + y2.diff(t)**2) / 2
V = m1 * g * y1 + m2 * g * y2
L = sp.simplify(T - V)

# Euler-Lagrange equations: no rod tensions anywhere
eqs = euler_equations(L, [th1, th2], t)
acc = sp.solve([e.lhs for e in eqs], [th1.diff(t, 2), th2.diff(t, 2)], dict=True)[0]

# Convert the symbolic accelerations into a numerical right-hand side
w1, w2 = sp.symbols("w1 w2")
subs = {th1.diff(t): w1, th2.diff(t): w2}
state, params = (th1, th2, w1, w2), (m1, m2, l1, l2, g)
a1 = sp.lambdify(state + params, acc[th1.diff(t, 2)].subs(subs))
a2 = sp.lambdify(state + params, acc[th2.diff(t, 2)].subs(subs))

p = (1.0, 1.0, 1.0, 1.0, 9.81)
def rhs(_, y):
    return [y[2], y[3], a1(*y, *p), a2(*y, *p)]

sol = solve_ivp(rhs, (0, 20), [2.0, 2.5, 0.0, 0.0], rtol=1e-10, atol=1e-10)
```

At large amplitudes the double pendulum is chaotic; the [chaos page](chaos-and-computational.html#worked-example-the-double-pendulum) has one you can release. For long integrations, prefer a symplectic integrator over a general-purpose one (see [Computational Methods](computational-classical-mechanics.html)).

### Small Oscillations

Expanding $L$ to second order about a stable equilibrium $q_0$ gives $L \approx \tfrac{1}{2}\dot{\eta}^{\mathsf{T}}\mathbf{M}\,\dot{\eta} - \tfrac{1}{2}\eta^{\mathsf{T}}\mathbf{K}\,\eta$ with $\eta = q - q_0$. The Euler-Lagrange equations are then linear, and the normal-mode frequencies solve $\det(\mathbf{K} - \omega^2\mathbf{M}) = 0$. This is how coupled oscillators, molecular vibrations, and lattice phonons are analyzed; see [Coupled Oscillators and Normal Modes](waves.html#coupled-oscillators-and-normal-modes).

## Hamiltonian Mechanics

### The Legendre Transform

Hamilton's formulation replaces the velocities $\dot{q}_i$ by the momenta $p_i = \partial L/\partial\dot{q}_i$ as independent variables. The gain is symmetry: $q$ and $p$ become equal partners, and the equations become first order. The function that accomplishes this change of variables is the **Legendre transform** of $L$ with respect to the velocities:

$$
H(q, p, t) = \sum_i p_i\,\dot{q}_i - L(q, \dot{q}, t), \qquad \text{with } \dot{q} \text{ expressed in terms of } (q, p).
$$

The transform is well defined when the Hessian $\partial^2 L/\partial\dot{q}_i\partial\dot{q}_j$ is invertible, which holds for ordinary mechanical systems. (Gauge theories violate this condition and require Dirac's theory of constrained Hamiltonian systems.)

When $T$ is quadratic in the velocities and $V$ is velocity-independent, $H = T + V$ is the total energy. In general $H$ is conserved exactly when it has no explicit time dependence, since $dH/dt = \partial H/\partial t = -\partial L/\partial t$. For a charged particle, $H = (\vec{p} - q\vec{A})^2/2m + q\phi$.

### Hamilton's Equations

Taking the differential of $H$ and using the Euler-Lagrange equations gives **Hamilton's canonical equations**:

$$
\dot{q}_i = \frac{\partial H}{\partial p_i}, \qquad \dot{p}_i = -\frac{\partial H}{\partial q_i}.
$$

These are $2n$ first-order equations in place of $n$ second-order ones. They also follow from a phase-space action principle, $\delta\int\left(\sum_i p_i\dot{q}_i - H\right)dt = 0$, with $q$ and $p$ varied independently.

For the pendulum, $p_\theta = m\ell^2\dot\theta$ and $H = p_\theta^2/(2m\ell^2) + mg\ell(1 - \cos\theta)$, so $\dot\theta = p_\theta/(m\ell^2)$ and $\dot{p}_\theta = -mg\ell\sin\theta$.

### Phase Space and Liouville's Theorem

The state of the system is a single point $(q, p)$ in the $2n$-dimensional **phase space**, and Hamilton's equations define a velocity field on it. Solutions are the flow lines of that field. Because the system is deterministic, flow lines of a time-independent Hamiltonian never cross, and each lies on a surface of constant $H$.

<figure class="fig">
<svg viewBox="0 0 720 390" role="img" aria-label="Phase portrait of the pendulum with a disc of initial conditions carried by the flow and stretched into a filament of equal area">
  <text x="100.6" y="348" class="t2" text-anchor="middle">−π</text>
  <text x="318.9" y="348" class="t2" text-anchor="middle">0</text>
  <text x="537.2" y="348" class="t2" text-anchor="middle">π</text>
  <text x="39" y="284" class="t2" text-anchor="end">−2</text>
  <text x="39" y="184" class="t2" text-anchor="end">0</text>
  <text x="39" y="84" class="t2" text-anchor="end">2</text>
  <path class="axis" d="M46 330L701 330"/>
  <path class="axis" d="M46 30L46 330"/>
  <text x="373.5" y="367" class="t2" text-anchor="middle">angle θ</text>
  <text x="42" y="21" class="t2">momentum p  (units of mℓ²ω₀)</text>
  <path class="grid" d="M46 180L701 180"/>
  <path class="grid" d="M357.5 180L357.4 177.9L356.8 175.1L355.9 172.3L354.5 169.6L352.8 167L350.6 164.6L348.2 162.3L346.1 160.7L343.1 158.8L339.8 157.1L336.3 155.6L333.5 154.7L329.7 153.7L325.7 153.1L318.7 152.6L311.6 153.1L304.8 154.6L302 155.4L298.5 156.9L295.2 158.5L292.1 160.4L290 162L287.5 164.3L285.3 166.7L283.5 169.3L282.1 171.9L281.1 174.7L280.5 177.5L280.4 179.6L280.4 181.8L280.9 184.6L281.8 187.4L283.1 190.1L284.8 192.7L286.9 195.1L289.3 197.4L291.4 199L294.4 201L297.6 202.7L301.1 204.2L303.9 205.2L307.7 206.2L311.6 206.9L318.7 207.4L325.7 206.9L329.7 206.3L333.5 205.3L336.3 204.4L339.8 202.9L343.1 201.2L346.1 199.3L348.2 197.7L350.6 195.4L352.8 193L354.5 190.4L355.9 187.7L356.8 184.9L357.4 182.1L357.5 180Z"/>
  <path class="grid" d="M399.5 180L399.2 175.9L398.1 170.5L396.1 165.2L393.3 160L389.6 155L385.2 150.1L380 145.5L374.2 141.3L367.7 137.4L360.7 133.9L353.3 131L347.4 129.2L339.3 127.2L333.1 126.2L324.7 125.4L318.4 125.2L312 125.5L303.7 126.3L297.5 127.4L289.4 129.4L283.6 131.3L276.2 134.3L269.3 137.8L262.9 141.8L258.5 145L253.2 149.5L248.7 154.3L244.9 159.4L242 164.6L239.9 169.9L238.7 175.3L238.4 179.3L238.5 183.4L239.5 188.8L241.4 194.1L244.1 199.3L247.7 204.4L252 209.3L257.1 213.9L262.9 218.2L269.3 222.2L276.2 225.7L283.6 228.7L289.4 230.6L297.5 232.6L303.7 233.7L312 234.5L318.4 234.8L324.7 234.6L333.1 233.8L339.3 232.8L347.4 230.8L353.3 229L360.7 226.1L367.7 222.6L374.2 218.7L380 214.5L385.2 209.9L389.6 205L393.3 200L396.1 194.8L398.1 189.5L399.2 184.1L399.5 180Z"/>
  <path class="grid" d="M699.6 141.8L695.2 145L689.9 149.5L685.4 154.3L681.6 159.4L678.7 164.6L676.6 169.9L675.4 175.3L675 179.3L675.2 183.4L676.2 188.8L678.1 194.1L680.8 199.3L684.4 204.4L688.7 209.3L693.8 213.9L699.6 218.2"/>
  <path class="grid" d="M442.1 180L441.9 176.5L441.4 173.1L440.5 169.6L439.4 166.1L437.8 162.7L436 159.2L433.8 155.8L431.3 152.3L428.5 148.9L425.4 145.5L418.4 138.8L410.2 132.3L401 126.2L390.9 120.4L380 115.3L368.5 110.8L359.4 108.1L353.3 106.5L347 105.2L337.5 103.7L327.8 102.8L318.1 102.5L308.4 102.9L298.8 103.9L289.3 105.5L283 106.9L276.9 108.5L267.9 111.4L256.4 115.9L245.6 121.1L235.6 126.9L226.6 133.1L218.5 139.6L211.6 146.4L208.6 149.8L205.8 153.2L203.4 156.6L201.3 160.1L199.6 163.5L198.1 167L197 170.5L196.3 173.9L195.8 179.1L195.9 182.6L196.3 186.1L197 189.5L198.1 193L199.6 196.5L201.3 199.9L203.4 203.4L205.8 206.8L208.6 210.2L211.6 213.6L218.5 220.4L226.6 226.9L235.6 233.1L245.6 238.9L256.4 244.1L267.9 248.6L276.9 251.5L283 253.1L289.3 254.5L298.8 256.1L308.4 257.1L318.1 257.5L327.8 257.2L337.5 256.3L347 254.8L353.3 253.5L359.4 251.9L368.5 249.2L380 244.7L390.9 239.6L401 233.8L410.2 227.7L418.4 221.2L425.4 214.5L428.5 211.1L431.3 207.7L433.8 204.2L436 200.8L437.8 197.3L439.4 193.9L440.5 190.4L441.4 186.9L441.9 183.5L442.1 180Z"/>
  <path class="grid" d="M698.7 113.5L693.1 115.9L684.9 119.8L679.7 122.5L672.3 126.9L667.6 130L661.1 134.7L657.1 138L651.6 143L646.7 148.1L642.5 153.2L639 158.4L637.1 161.8L634.8 167L633.7 170.5L632.7 175.7L632.4 179.1L632.5 182.6L633.3 187.8L634.2 191.3L636.2 196.5L638 199.9L641.3 205.1L645.2 210.2L649.9 215.3L655.2 220.4L661.1 225.3L667.6 230L672.3 233.1L679.7 237.5L684.9 240.2L693.1 244.1L698.7 246.5"/>
  <path class="grid" d="M487 180L486.8 176.7L486.1 173.3L484.9 170L483.3 166.5L481.2 163L478.7 159.5L475.8 155.9L470.5 150.3L466.5 146.4L459.7 140.6L449.3 132.6L440.5 126.5L434.2 122.5L420.7 114.6L413.6 110.8L406.1 107.2L394.5 102.1L382.5 97.5L370 93.6L357.2 90.5L344.2 88.2L331.1 86.9L317.8 86.5L304.6 87L291.4 88.5L278.4 91L265.7 94.2L253.3 98.3L241.3 102.9L229.8 108.1L222.4 111.7L215.3 115.6L202 123.5L190 131.6L179.4 139.6L172.4 145.5L168.3 149.3L162.9 154.9L159.8 158.6L157.2 162.2L155 165.7L153.3 169.1L152 172.5L151.2 175.8L150.8 179.2L150.9 182.5L151.5 185.8L152.6 189.2L154.1 192.6L156 196.1L158.4 199.6L161.3 203.2L166.4 208.8L170.3 212.6L177 218.4L187.2 226.4L195.8 232.5L202 236.5L215.3 244.4L222.4 248.3L229.8 251.9L241.3 257.1L253.3 261.7L265.7 265.8L278.4 269L291.4 271.5L304.6 273L317.8 273.5L331.1 273.1L344.2 271.8L357.2 269.5L370 266.4L382.5 262.5L394.5 257.9L406.1 252.8L413.6 249.2L420.7 245.4L434.2 237.5L440.5 233.5L449.3 227.4L459.7 219.4L466.5 213.6L470.5 209.7L475.8 204.1L478.7 200.5L481.2 197L483.3 193.5L484.9 190L486.1 186.7L486.8 183.3L487 180Z"/>
  <path class="grid" d="M698.2 95.5L690 98.3L678 102.9L670.3 106.3L659.1 111.7L648.6 117.5L638.7 123.5L629.5 129.5L621.2 135.6L613.6 141.6L607 147.4L601.2 153.1L596.5 158.6L592.7 163.9L589.9 169.1L588.2 174.2L587.5 179.2L587.8 184.2L589.2 189.2L591.7 194.3L595.1 199.6L599.5 205.1L605 210.7L611.3 216.5L618.6 222.4L626.6 228.4L635.5 234.5L645.2 240.5L655.5 246.4L666.5 251.9L678 257.1L690 261.7L698.2 264.5"/>
  <path class="grid" d="M46 113.2L57 117.1L67.9 120.5L76.7 122.6L85.4 124.2L94.2 125L100.8 125.2L109.5 124.9L118.3 123.8L124.9 122.5L133.6 120.4L140.2 118.4L149 115.5L164.3 109.6L201.5 93.9L219.1 86.9L236.6 80.6L251.9 75.8L262.9 72.9L271.6 71L280.4 69.3L289.2 68L297.9 67L306.7 66.3L315.4 66L324.2 66L337.4 66.8L343.9 67.4L352.7 68.5L365.8 70.9L381.2 74.5L389.9 77L398.7 79.7L416.2 85.9L433.7 92.9L475.4 110.3L486.3 114.6L497.3 118.3L503.8 120.3L510.4 122L521.4 124.1L527.9 124.8L532.3 125.1L536.7 125.2L543.3 125.1L552 124.2L560.8 122.7L569.6 120.6L580.5 117.2L589.3 114.1L600.2 109.9L641.9 92.4L661.6 84.7L672.5 80.8L681.3 78L692.2 74.8L701 72.6"/>
  <path class="grid" d="M46 246.8L57 242.9L67.9 239.5L76.7 237.4L85.4 235.8L94.2 235L100.8 234.8L109.5 235.1L118.3 236.2L124.9 237.5L133.6 239.6L140.2 241.6L149 244.5L164.3 250.4L201.5 266.1L219.1 273.1L236.6 279.4L251.9 284.2L262.9 287.1L271.6 289L280.4 290.7L289.2 292L297.9 293L306.7 293.7L315.4 294L324.2 294L337.4 293.2L343.9 292.6L352.7 291.5L365.8 289.1L381.2 285.5L389.9 283L398.7 280.3L416.2 274.1L433.7 267.1L475.4 249.7L486.3 245.4L497.3 241.7L503.8 239.7L510.4 238L521.4 235.9L527.9 235.2L532.3 234.9L536.7 234.8L543.3 234.9L552 235.8L560.8 237.3L569.6 239.4L580.5 242.8L589.3 245.9L600.2 250.1L641.9 267.6L661.6 275.3L672.5 279.2L681.3 282L692.2 285.2L701 287.4"/>
  <path class="grid" d="M46 88L57 90.8L67.9 93.2L78.9 94.9L87.6 95.8L96.4 96.3L105.1 96.3L113.9 95.8L124.9 94.5L131.4 93.5L140.2 91.7L149 89.6L157.7 87.3L175.2 81.9L210.3 70.3L225.6 65.4L241 61L256.3 57.1L265.1 55.2L273.8 53.6L289.2 51.4L297.9 50.5L306.7 49.9L322 49.6L337.4 50.3L352.7 51.9L368 54.3L385.5 58L398.7 61.5L414 66L429.4 70.9L460 81.1L475.4 85.9L488.5 89.6L499.5 92.1L512.6 94.5L523.6 95.8L534.5 96.3L545.5 96.1L554.2 95.5L565.2 94L576.1 91.9L587.1 89.3L598 86.2L609 82.9L648.4 69.8L665.9 64.3L683.5 59.4L701 55.4"/>
  <path class="grid" d="M46 272L57 269.2L67.9 266.8L78.9 265.1L87.6 264.2L96.4 263.7L105.1 263.7L113.9 264.2L124.9 265.5L131.4 266.5L140.2 268.3L149 270.4L157.7 272.7L175.2 278.1L210.3 289.7L225.6 294.6L241 299L256.3 302.9L265.1 304.8L273.8 306.4L289.2 308.6L297.9 309.5L306.7 310.1L322 310.4L337.4 309.7L352.7 308.1L368 305.7L385.5 302L398.7 298.5L414 294L429.4 289.1L460 278.9L475.4 274.1L488.5 270.4L499.5 267.9L512.6 265.5L523.6 264.2L534.5 263.7L545.5 263.9L554.2 264.5L565.2 266L576.1 268.1L587.1 270.7L598 273.8L609 277.1L648.4 290.2L665.9 295.7L683.5 300.6L701 304.6"/>
  <path class="grid" d="M46 66.1L57 68.4L67.9 70.3L78.9 71.6L87.6 72.4L98.6 72.8L107.3 72.7L116.1 72.2L127.1 71.1L135.8 69.9L144.6 68.3L162.1 64.5L179.6 60L227.8 46.6L243.2 42.8L258.5 39.5L276 36.6L291.4 34.7L306.7 33.6L322 33.4L337.4 34L352.7 35.4L368 37.5L383.4 40.4L396.5 43.3L411.8 47.1L455.6 59.3L471 63.4L484.1 66.5L497.3 69.1L510.4 71.1L521.4 72.2L534.5 72.7L545.5 72.6L556.4 71.9L567.4 70.6L578.3 68.9L591.5 66.2L602.4 63.6L613.4 60.8L652.8 49.8L668.1 45.7L685.7 41.5L701 38.5"/>
  <path class="grid" d="M46 293.9L57 291.6L67.9 289.7L78.9 288.4L87.6 287.6L98.6 287.2L107.3 287.3L116.1 287.8L127.1 288.9L135.8 290.1L144.6 291.7L162.1 295.5L179.6 300L227.8 313.4L243.2 317.2L258.5 320.5L276 323.4L291.4 325.3L306.7 326.4L322 326.6L337.4 326L352.7 324.6L368 322.5L383.4 319.6L396.5 316.7L411.8 312.9L455.6 300.7L471 296.6L484.1 293.5L497.3 290.9L510.4 288.9L521.4 287.8L534.5 287.3L545.5 287.4L556.4 288.1L567.4 289.4L578.3 291.1L591.5 293.8L602.4 296.4L613.4 299.2L652.8 310.2L668.1 314.3L685.7 318.5L701 321.5"/>
  <path class="edge dash" d="M46 141.7L65.7 155.2L98.6 178.6L100.8 179.9L127.1 161.1L144.6 148.9L159.9 138.6L175.2 128.8L190.6 119.7L203.7 112.4L216.9 105.8L230 99.8L243.2 94.5L256.3 90L269.4 86.3L282.6 83.4L295.7 81.4L308.9 80.3L319.8 80L333 80.5L343.9 81.6L354.9 83.3L365.8 85.6L376.8 88.5L387.7 92L398.7 96L409.6 100.6L422.8 106.6L433.7 112.2L446.9 119.5L457.8 125.9L471 134.1L484.1 142.7L499.5 153.1L536.7 179.6L538.9 178.8L571.8 155.4L595.8 139.1L613.4 127.9L630.9 117.6L641.9 111.6L650.6 107.2L659.4 103L668.1 99.1L676.9 95.6L685.7 92.4L694.4 89.5L701 87.6"/>
  <path class="edge dash" d="M46 218.3L65.7 204.8L98.6 181.4L100.8 180.1L127.1 198.9L144.6 211.1L159.9 221.4L175.2 231.2L190.6 240.3L203.7 247.6L216.9 254.2L230 260.2L243.2 265.5L256.3 270L269.4 273.7L282.6 276.6L295.7 278.6L308.9 279.7L319.8 280L333 279.5L343.9 278.4L354.9 276.7L365.8 274.4L376.8 271.5L387.7 268L398.7 264L409.6 259.4L422.8 253.4L433.7 247.8L446.9 240.5L457.8 234.1L471 225.9L484.1 217.3L499.5 206.9L536.7 180.4L538.9 181.2L571.8 204.6L595.8 220.9L613.4 232.1L630.9 242.4L641.9 248.4L650.6 252.8L659.4 257L668.1 260.9L676.9 264.4L685.7 267.6L694.4 270.5L701 272.4"/>
  <path class="w1" d="M254.3 130L253.7 125.9L252 121.9L249.4 118.4L245.8 115.2L241.3 112.5L236.3 110.6L230.8 109.4L225.1 109L219.4 109.4L214 110.6L208.9 112.5L204.5 115.1L200.8 118.3L198.1 122L196.5 125.8L195.9 130L196.5 134.1L198.1 138L200.8 141.7L204.5 144.9L208.8 147.4L213.9 149.4L219.4 150.6L225.1 151L230.8 150.6L236.3 149.4L241.2 147.5L245.7 144.9L249.3 141.7L252 138.1L253.7 134.1L254.3 130Z"/>
  <path class="w1" d="M382.1 129.2L389.3 127.6L395.7 124.9L401.1 121.2L403.2 119L404.9 116.7L406.1 114.4L406.7 112.2L406.9 109.9L406.6 107.7L405.7 105.5L404.4 103.5L400.3 99.8L394.1 96.6L386.3 94.1L377.3 92.6L367.8 92.3L358.9 93L351.1 94.8L347.8 96.1L345.1 97.6L342.9 99.2L341.3 101.1L340.2 103.2L339.8 105.5L340.1 108L341.1 110.6L342.7 113.3L345.1 116.1L347.9 118.8L351.3 121.4L358.4 125.4L366.2 128.2L374.2 129.4L382.1 129.2Z"/>
  <path class="w1" d="M407.8 210.8L411.7 211.1L416.3 210.9L421.6 210.1L427.4 208.8L440.3 204.4L454.2 198.2L471 189L487.1 178.5L493.9 173.4L498.8 169.2L501.4 166.1L501.9 165L501.9 164.2L501.2 163.6L499.6 163.4L493.9 164L479.7 166.9L462.4 171L453.4 173.5L445.5 176.1L437.9 179.1L430.4 182.5L422 187.1L414.6 191.8L408.7 196.3L404.6 200.5L402.4 204.1L402.1 205.7L402.3 207.1L402.9 208.4L404.1 209.4L407.8 210.8Z"/>
  <path class="w1" d="M250.9 228L250.3 229.4L250.1 231.1L250.8 235L252.9 239.2L256.4 243.7L261.1 248L266.5 252L273.1 255.9L280.3 259.3L287.7 262.3L295.1 264.6L302.8 266.5L311.2 268L319.6 269L327.9 269.6L336.6 269.6L345.8 269.2L361.7 267.2L378.3 263.6L395.1 258.4L411.7 252L429.3 243.9L448.2 233.9L468.8 221.6L487.4 209.2L465.7 222.3L449.3 231.6L433.4 239.7L418.3 246.4L403.2 252.1L389 256.3L375 259.3L361.2 261.1L349.5 261.5L338.2 260.9L327.2 259.3L316.3 256.6L304.8 252.5L293.8 247.2L284.2 241.3L267.9 229.9L262.1 226.7L258.4 225.5L255.2 225.3L252.7 226.1L250.9 228Z"/>
  <text x="225.1" y="135" class="th" text-anchor="middle">1</text>
  <text x="372.8" y="115.2" class="th" text-anchor="middle">2</text>
  <text x="450.3" y="190" class="th" text-anchor="middle">3</text>
  <text x="338.6" y="246.8" class="th" text-anchor="middle">4</text>
  <circle class="f2" cx="318.9" cy="180" r="4"/>
  <circle class="s2" cx="100.6" cy="180" r="4"/>
  <circle class="s2" cx="537.2" cy="180" r="4"/>
  <text x="537.2" y="227.5" class="t2" text-anchor="middle">balanced upright</text>
  <text x="318.9" y="200" class="t2" text-anchor="middle">at rest</text>
  <text x="56.9" y="45" class="t2">going over the top</text>
  <text x="631.7" y="215" class="t2">separatrix</text>
</svg>
<figcaption>Phase portrait of the pendulum. Closed curves are swinging, open curves are full rotation, and the dashed separatrix between them takes infinitely long to traverse. The shaded disc is a set of starting states carried along by the flow, shown at four times. It shears into a thin filament, yet its area never changes.</figcaption>
</figure>

The Hamiltonian flow has zero divergence in phase space:

$$
\sum_i\left(\frac{\partial \dot{q}_i}{\partial q_i} + \frac{\partial \dot{p}_i}{\partial p_i}\right) = \sum_i\left(\frac{\partial^2 H}{\partial q_i\,\partial p_i} - \frac{\partial^2 H}{\partial p_i\,\partial q_i}\right) = 0.
$$

This is **Liouville's theorem**: phase-space volume is preserved by the flow. A region of initial conditions may stretch and fold, but its volume never changes. A cloud of uncertainty can therefore be squeezed in one direction only by growing in another. Equivalently, a phase-space density $\rho(q, p, t)$ is constant along trajectories:

$$
\frac{d\rho}{dt} = \frac{\partial \rho}{\partial t} + \{\rho, H\} = 0.
$$

Liouville's theorem underlies equilibrium statistical mechanics (it is why the microcanonical ensemble is stationary) and rules out attractors in Hamiltonian systems, which is why dissipative and Hamiltonian chaos look so different.

### Poisson Brackets

For two phase-space functions $f$ and $g$, the **Poisson bracket** is

$$
\{f, g\} = \sum_i \left(\frac{\partial f}{\partial q_i}\frac{\partial g}{\partial p_i} - \frac{\partial f}{\partial p_i}\frac{\partial g}{\partial q_i}\right).
$$

It is antisymmetric, bilinear, obeys the Leibniz rule $\{f, gh\} = \{f, g\}h + g\{f, h\}$, and satisfies the Jacobi identity $\{f, \{g, h\}\} + \{g, \{h, f\}\} + \{h, \{f, g\}\} = 0$. The canonical coordinates satisfy

$$
\{q_i, q_j\} = 0, \qquad \{p_i, p_j\} = 0, \qquad \{q_i, p_j\} = \delta_{ij}.
$$

The time evolution of *any* observable is

$$
\frac{df}{dt} = \{f, H\} + \frac{\partial f}{\partial t},
$$

so $f$ is conserved if and only if $\{f, H\} = 0$ (for $f$ without explicit time dependence). By the Jacobi identity, the bracket of two conserved quantities is also conserved (Poisson's theorem). For angular momentum, $\{L_x, L_y\} = L_z$ and cyclic permutations, which is the classical form of the rotation algebra.

The bracket structure carries over to quantum mechanics almost unchanged, which Dirac recognized in 1925:

| Concept | Classical | Quantum |
|---------|-----------|---------|
| Canonical relation | $\{q, p\} = 1$ | $[\hat{q}, \hat{p}] = i\hbar$ |
| Time evolution | $\dfrac{df}{dt} = \{f, H\}$ | $\dfrac{d\hat{A}}{dt} = \dfrac{i}{\hbar}[\hat{H}, \hat{A}]$ (Heisenberg picture) |
| Conserved quantity | $\{f, H\} = 0$ | $[\hat{f}, \hat{H}] = 0$ |
| Correspondence | $\{f, g\}$ | $\dfrac{1}{i\hbar}[\hat{f}, \hat{g}]$ |

The correspondence is exact for $q$, $p$, and quadratic functions of them, but it cannot be extended consistently to all phase-space functions (the Groenewold-van Hove theorem). Quantization therefore involves ordering choices; deformation quantization makes the $\hbar$ corrections systematic.

### Canonical Transformations

A change of phase-space variables $(q, p) \to (Q, P)$ is **canonical** if it preserves the form of Hamilton's equations, with some new Hamiltonian $K(Q, P, t)$. Equivalently, it preserves the fundamental brackets, $\{Q_i, P_j\} = \delta_{ij}$, or the symplectic form $\omega = \sum_i dp_i \wedge dq_i$. In matrix form, the Jacobian $\mathbf{M} = \partial(Q, P)/\partial(q, p)$ satisfies $\mathbf{M}^{\mathsf{T}}\mathbf{J}\mathbf{M} = \mathbf{J}$, where $\mathbf{J} = \begin{pmatrix} 0 & \mathbf{1} \\ -\mathbf{1} & 0 \end{pmatrix}$.

Canonical transformations are conveniently produced by a **generating function** of one old and one new variable. In every case $K = H + \partial F/\partial t$.

| Type | Generating function | Transformation equations |
|------|---------------------|--------------------------|
| 1 | $F_1(q, Q, t)$ | $p_i = \partial F_1/\partial q_i$, $\quad P_i = -\partial F_1/\partial Q_i$ |
| 2 | $F_2(q, P, t)$ | $p_i = \partial F_2/\partial q_i$, $\quad Q_i = \partial F_2/\partial P_i$ |
| 3 | $F_3(p, Q, t)$ | $q_i = -\partial F_3/\partial p_i$, $\quad P_i = -\partial F_3/\partial Q_i$ |
| 4 | $F_4(p, P, t)$ | $q_i = -\partial F_4/\partial p_i$, $\quad Q_i = \partial F_4/\partial P_i$ |

Examples: $F_2 = \sum_i q_i P_i$ is the identity; $F_1 = \sum_i q_i Q_i$ exchanges coordinates and momenta ($Q = p$, $P = -q$), showing that the labels "coordinate" and "momentum" have no intrinsic meaning in Hamiltonian mechanics. The time evolution of a Hamiltonian system is itself a one-parameter family of canonical transformations, which is why [symplectic integrators](computational-classical-mechanics.html) that preserve this property have superior long-time behavior.

### Action-Angle Variables

For an **integrable** system (one with $n$ independent conserved quantities in involution, $\{F_i, F_j\} = 0$), the Liouville-Arnold theorem guarantees that bounded motion lies on $n$-dimensional invariant tori and that there are canonical **action-angle variables** $(I, \theta)$ in which $H = H(I)$ alone:

$$
I_i = \frac{1}{2\pi}\oint_{\gamma_i} \sum_j p_j\, dq_j, \qquad \dot{I}_i = 0, \qquad \dot{\theta}_i = \omega_i(I) = \frac{\partial H}{\partial I_i}.
$$

Each $\theta_i$ increases uniformly with $2\pi$ period, and the frequencies of the motion follow from $H(I)$ without solving for the trajectory. For the harmonic oscillator the phase-space orbit is an ellipse of area $2\pi E/\omega$, so $I = E/\omega$ and $H = \omega I$.

Actions are **adiabatic invariants**: if a parameter of the system (a pendulum's length, a magnetic field strength) changes slowly compared with the orbital period, $I$ stays nearly constant even though the energy does not. For a slowly shortened pendulum, $E/\omega$ is preserved. For small swings the amplitude then grows as $\theta_{\max} \propto \ell^{-3/4}$, so halving the length slowly raises the swing by a factor of 1.68.

<figure class="fig">
<svg viewBox="0 0 720 335" role="img" aria-label="Energy, frequency and action of an oscillator whose frequency doubles slowly on the left and abruptly on the right">
  <text x="50" y="20" class="th">spring stiffened over 20 periods</text>
  <path class="grid" d="M50 40L50 270"/>
  <text x="50" y="288" class="t2" text-anchor="middle">0</text>
  <path class="grid" d="M143.1 40L143.1 270"/>
  <text x="143.1" y="288" class="t2" text-anchor="middle">10</text>
  <path class="grid" d="M236.2 40L236.2 270"/>
  <text x="236.2" y="288" class="t2" text-anchor="middle">20</text>
  <path class="grid" d="M329.4 40L329.4 270"/>
  <text x="329.4" y="288" class="t2" text-anchor="middle">30</text>
  <path class="grid" d="M50 270L348 270"/>
  <text x="43" y="274" class="t2" text-anchor="end">0</text>
  <path class="grid" d="M50 217.7L348 217.7"/>
  <text x="43" y="221.7" class="t2" text-anchor="end">1</text>
  <path class="grid" d="M50 165.5L348 165.5"/>
  <text x="43" y="169.5" class="t2" text-anchor="end">2</text>
  <path class="grid" d="M50 113.2L348 113.2"/>
  <text x="43" y="117.2" class="t2" text-anchor="end">3</text>
  <path class="grid" d="M50 60.9L348 60.9"/>
  <text x="43" y="64.9" class="t2" text-anchor="end">4</text>
  <path class="axis" d="M50 270L348 270"/>
  <path class="axis" d="M50 40L50 270"/>
  <text x="199" y="307" class="t2" text-anchor="middle">time  (initial periods)</text>
  <path class="edge dash" d="M50 217.7L105.9 217.7L292.1 165.5L348 165.5"/>
  <path class="s1" d="M50 217.7L105.9 217.7L107.2 217.1L109.3 217L111.7 215.9L113.9 215.7L116.2 214.6L118.2 214.5L120.4 213.4L122.5 213.2L124.7 212.2L126.8 212L128.8 211.1L130.9 210.9L132.9 210L135 209.7L137 208.8L139.1 208.6L140.9 207.7L143 207.5L144.9 206.6L146.7 206.4L148.8 205.5L150.6 205.3L152.5 204.5L154.4 204.3L156 203.5L157.9 203.3L159.8 202.4L161.6 202.2L163.3 201.4L165.2 201.2L166.9 200.5L168.7 200.2L170.4 199.5L172.1 199.3L173.7 198.5L175.4 198.4L177.3 197.5L179 197.4L180.5 196.6L182.1 196.5L183.8 195.7L185.5 195.5L187.2 194.8L188.7 194.6L190.3 193.9L192 193.7L193.5 193L195.2 192.8L196.7 192.1L198.2 192L199.8 191.2L201.3 191.1L202.8 190.4L204.3 190.2L206 189.5L207.5 189.3L209 188.7L210.5 188.5L212 187.8L213.4 187.7L214.9 187L216.2 186.9L217.7 186.2L219.2 186L220.7 185.4L222 185.3L223.5 184.6L225 184.4L226.3 183.8L227.8 183.6L229.1 183L230.6 182.8L231.9 182.2L233.4 182.1L234.7 181.4L236.2 181.3L237.5 180.7L238.8 180.5L240.3 179.9L241.6 179.8L242.9 179.1L244.2 179L245.5 178.4L246.8 178.3L248.3 177.6L249.6 177.5L250.9 176.9L252.2 176.8L253.5 176.2L254.8 176L256.1 175.4L257.2 175.4L258.5 174.8L259.8 174.6L261.2 174L262.5 173.9L263.8 173.3L264.9 173.2L266.2 172.6L267.5 172.5L268.6 171.9L269.9 171.8L271.2 171.2L272.3 171.1L273.6 170.5L274.8 170.4L276.1 169.8L277.2 169.7L278.5 169.2L279.6 169.1L280.9 168.5L282 168.4L283.3 167.8L284.4 167.7L285.6 167.2L286.9 167L288 166.5L289.1 166.4L290.4 165.8L291.5 165.7L292.1 165.5L348 165.5"/>
  <path class="s2" d="M50 217.7L105.7 217.7L107 217.5L109.3 217.9L111.7 217.5L113.9 217.9L116.2 217.5L118.2 217.9L120.4 217.5L122.5 217.9L124.7 217.6L126.8 217.9L128.8 217.6L130.9 217.9L132.9 217.6L135 217.9L137 217.6L139.1 217.9L140.9 217.6L143 217.9L144.9 217.6L146.7 217.9L148.8 217.6L150.6 217.9L152.5 217.6L154.4 217.9L156 217.6L157.9 217.9L159.8 217.6L161.6 217.8L163.3 217.6L165.2 217.8L166.9 217.6L168.7 217.8L170.4 217.6L172.1 217.8L173.7 217.6L175.4 217.8L177.3 217.6L179 217.8L180.5 217.6L182.1 217.8L183.8 217.6L185.5 217.8L187.2 217.6L188.7 217.8L190.3 217.6L192 217.8L193.5 217.6L195.2 217.8L196.7 217.6L198.2 217.8L199.8 217.6L201.3 217.8L202.8 217.6L204.3 217.8L206 217.6L207.5 217.8L209 217.6L210.5 217.8L212 217.6L213.4 217.8L214.9 217.6L216.2 217.8L217.7 217.6L219.2 217.8L220.7 217.6L222 217.8L223.5 217.6L225 217.8L226.3 217.6L227.8 217.8L229.1 217.7L230.6 217.8L231.9 217.7L233.4 217.8L234.7 217.7L236.2 217.8L237.5 217.7L238.8 217.8L240.3 217.7L241.6 217.8L242.9 217.7L244.2 217.8L245.5 217.7L246.8 217.8L248.3 217.7L249.6 217.8L250.9 217.7L252.2 217.8L253.5 217.7L254.8 217.8L256.1 217.7L257.2 217.8L258.5 217.7L259.8 217.8L261.2 217.7L262.5 217.8L263.8 217.7L264.9 217.8L266.2 217.7L267.5 217.8L268.6 217.7L269.9 217.8L271.2 217.7L272.3 217.8L273.6 217.7L274.8 217.8L276.1 217.7L277.4 217.8L278.5 217.7L279.6 217.8L280.9 217.7L282 217.8L283.3 217.7L284.4 217.8L285.8 217.7L286.9 217.8L288 217.7L289.3 217.8L290.4 217.7L291.5 217.8L348 217.7"/>
  <text x="161.8" y="147.2">energy E, ω (dashed)</text>
  <text x="217.6" y="235.7">action E/ω</text>
  <text x="406" y="20" class="th">stiffened almost at once</text>
  <path class="grid" d="M406 40L406 270"/>
  <text x="406" y="288" class="t2" text-anchor="middle">0</text>
  <path class="grid" d="M499.1 40L499.1 270"/>
  <text x="499.1" y="288" class="t2" text-anchor="middle">10</text>
  <path class="grid" d="M592.2 40L592.2 270"/>
  <text x="592.2" y="288" class="t2" text-anchor="middle">20</text>
  <path class="grid" d="M685.4 40L685.4 270"/>
  <text x="685.4" y="288" class="t2" text-anchor="middle">30</text>
  <path class="grid" d="M406 270L704 270"/>
  <text x="399" y="274" class="t2" text-anchor="end">0</text>
  <path class="grid" d="M406 217.7L704 217.7"/>
  <text x="399" y="221.7" class="t2" text-anchor="end">1</text>
  <path class="grid" d="M406 165.5L704 165.5"/>
  <text x="399" y="169.5" class="t2" text-anchor="end">2</text>
  <path class="grid" d="M406 113.2L704 113.2"/>
  <text x="399" y="117.2" class="t2" text-anchor="end">3</text>
  <path class="grid" d="M406 60.9L704 60.9"/>
  <text x="399" y="64.9" class="t2" text-anchor="end">4</text>
  <path class="axis" d="M406 270L704 270"/>
  <path class="axis" d="M406 40L406 270"/>
  <text x="555" y="307" class="t2" text-anchor="middle">time  (initial periods)</text>
  <path class="edge dash" d="M406 217.7L461.7 217.7L461.9 213.8L462.5 165.5L704 165.5"/>
  <path class="s1" d="M406 217.7L461.7 217.7L461.9 209.6L462.5 70.3L704 70.3"/>
  <path class="s2" d="M406 217.7L461.7 217.7L461.9 213.8L462.3 175L462.5 170.1L704 170.1"/>
  <text x="517.8" y="62.3">E × 3.8</text>
  <text x="517.8" y="188.1">E/ω</text>
</svg>
<figcaption>An oscillator whose natural frequency doubles. Done slowly, the energy (blue) follows the frequency (dashed) so closely that the lines overlap, and the action <i>E</i>/ω (orange) stays put. Done abruptly, both jump, by amounts that depend on where in its swing the oscillator was caught; here it was at full stretch, the worst case.</figcaption>
</figure>

Adiabatic invariance underlies magnetic-mirror confinement of plasmas. It also explains why the old quantum theory quantized the action, $I = n\hbar$, and not the energy: a quantum number cannot drift, so it had to be attached to something that stays fixed under slow changes.

What happens to the invariant tori under a small non-integrable perturbation is the subject of KAM theory; see [KAM theory](chaos-and-computational.html#hamiltonian-chaos-and-kam-theory).

## Hamilton-Jacobi Theory

### The Hamilton-Jacobi Equation

The most radical simplification is a canonical transformation to variables in which the new Hamiltonian vanishes, $K = 0$, so that all new coordinates and momenta are constant. With a type-2 generating function $S(q, P, t)$, this requires $H + \partial S/\partial t = 0$ with $p_i = \partial S/\partial q_i$, which gives the **Hamilton-Jacobi equation**:

$$
\frac{\partial S}{\partial t} + H\left(q_1, \ldots, q_n, \frac{\partial S}{\partial q_1}, \ldots, \frac{\partial S}{\partial q_n}, t\right) = 0.
$$

A **complete integral** $S(q, \alpha, t)$ contains $n$ independent constants $\alpha_i$, which serve as the new momenta $P_i = \alpha_i$. The new coordinates are also constant:

$$
Q_i = \frac{\partial S}{\partial \alpha_i} = \beta_i.
$$

Solving these $n$ algebraic equations for $q_i(t; \alpha, \beta)$ gives the full motion. The solution $S$ is **Hamilton's principal function**; along a physical trajectory $dS/dt = \sum_i p_i\dot{q}_i - H = L$, so $S$ is the action accumulated along the path.

**Example: free particle.** For $H = p^2/2m$, try $S = \alpha x - \alpha^2 t/(2m)$, which satisfies the equation. Then $\beta = \partial S/\partial\alpha = x - \alpha t/m$, so $x(t) = \beta + (\alpha/m)\,t$: uniform motion with momentum $p = \partial S/\partial x = \alpha$.

### Separation of Variables

When $H$ does not depend explicitly on time, the substitution $S(q, \alpha, t) = W(q, \alpha) - Et$ gives the time-independent equation

$$
H\left(q, \frac{\partial W}{\partial q}\right) = E,
$$

where $W$ is **Hamilton's characteristic function**. If $W$ further splits into a sum $W = \sum_i W_i(q_i)$, the problem reduces to $n$ one-dimensional quadratures. Separability in some coordinate system is closely tied to integrability; the Kepler problem, for example, separates in spherical and in parabolic coordinates, reflecting its hidden (Laplace-Runge-Lenz) symmetry.

### The Route to Quantum Mechanics

Surfaces of constant $S$ in configuration space move like wavefronts, and particle trajectories are their normals ($\vec{p} = \nabla S$), just as light rays are normals to wavefronts in geometrical optics. 

<figure class="fig">
<svg viewBox="0 0 720 300" role="img" aria-label="Projectile paths leaving one point at equal speed, crossed at right angles by curves of constant action">
  <path class="edge" d="M360 188.7L376.4 189.2L389.5 190.3L402.6 192.1L415.8 194.5L428.9 197.5L445.3 202.1L458.4 206.6L471.5 211.6L484.7 217.3L497.8 223.7L510.9 230.6L527.3 240.2L540.4 248.6L556.8 260L573.2 272.4L586.3 283"/>
  <path class="edge" d="M360 188.7L369.5 186.4L379 184.4L388.5 182.7L398 181.4L407.5 180.5L417 179.9L426.5 179.6L436 179.8L451.9 180.8L461.4 181.8L470.9 183.3L480.4 185L489.9 187.2L499.4 189.7L508.9 192.5L518.4 195.7L527.9 199.3L537.4 203.2L546.9 207.5L556.5 212.2L566 217.1L575.5 222.5L585 228.2L594.5 234.3L604 240.7L613.5 247.5L623 254.6L638.8 267.3L648.3 275.3L657.9 283.8"/>
  <path class="edge" d="M360 188.7L371.4 182.5L382.7 176.9L391.3 173.1L402.6 168.6L414 164.7L425.3 161.5L436.7 158.9L445.2 157.3L453.8 156.1L465.1 155.1L476.5 154.7L487.8 155L499.2 155.8L510.6 157.4L519.1 158.9L530.5 161.5L541.8 164.8L550.3 167.6L561.7 172L573.1 177L581.6 181.2L593 187.3L604.3 194L615.7 201.4L624.2 207.3L635.6 215.8L646.9 224.9L658.3 234.6L666.8 242.4L678.2 253.2L686.7 261.8L698.1 273.7"/>
  <path class="edge" d="M360 188.7L369.3 179.8L376.2 173.5L385.5 165.6L394.8 158.4L404.1 151.8L411 147.3L418 143.1L427.3 138.1L436.5 133.7L445.8 130L455.1 126.9L462.1 124.9L471.3 122.9L478.3 121.9L487.6 121L494.5 120.7L501.5 120.8L510.8 121.5L520.1 122.8L529.3 124.8L536.3 126.7L545.6 129.7L554.8 133.4L564.1 137.8L571.1 141.4L580.4 146.9L589.6 153L598.9 159.7L605.9 165.1L615.2 172.9L622.1 179.2L631.4 188.1"/>
  <path class="edge" d="M360 188.7L369.8 172.4L379.7 157.5L389.5 144L399.4 131.9L407.6 123L412.5 118L417.4 113.5L422.3 109.3L427.2 105.5L432.2 102L437.1 98.9L442 96.1L446.9 93.7L451.9 91.6L456.8 89.9L461.7 88.6L466.6 87.6L471.5 87L476.5 86.7L481.4 86.8L486.3 87.2L491.2 88L496.1 89.2L501.1 90.7L506 92.5L510.9 94.8L515.8 97.3"/>
  <path class="edge" d="M360 188.7L364.2 173.4L368.5 159L373.6 143.1L377.8 130.9L382.1 119.7L386.3 109.5L391.4 98.5L395.7 90.5L399.9 83.5L404.1 77.4L409.2 71.4L413.5 67.6L417.7 64.7L420.3 63.4L422.8 62.5L425.4 62L427.9 61.8L432.2 62.3"/>
  <path class="edge" d="M360 188.7L360 52.7"/>
  <path class="edge" d="M360 188.7L355.8 173.4L351.5 159L346.4 143.1L342.2 130.9L337.9 119.7L332.8 107.6L328.6 98.5L324.3 90.5L319.2 82.2L315 76.3L310.8 71.4L308.2 69L305.7 66.9L301.4 64.2L297.2 62.5L294.6 62L292.1 61.8L287.8 62.3"/>
  <path class="edge" d="M360 188.7L350.2 172.4L340.3 157.5L330.5 144L320.6 131.9L312.4 123L307.5 118L302.6 113.5L297.7 109.3L292.8 105.5L287.8 102L282.9 98.9L278 96.1L273.1 93.7L268.1 91.6L263.2 89.9L258.3 88.6L253.4 87.6L248.5 87L243.5 86.7L238.6 86.8L233.7 87.2L228.8 88L223.9 89.2L218.9 90.7L214 92.5L209.1 94.8L204.2 97.3"/>
  <path class="edge" d="M360 188.7L350.7 179.8L341.4 171.4L334.5 165.6L325.2 158.4L318.2 153.4L309 147.3L302 143.1L292.7 138.1L283.5 133.7L276.5 130.8L267.2 127.6L260.3 125.5L253.3 123.9L244 122.2L234.7 121.1L225.5 120.7L218.5 120.8L209.2 121.5L199.9 122.8L190.7 124.8L183.7 126.7L174.4 129.7L165.2 133.4L155.9 137.8L146.6 142.7L139.6 146.9L130.4 153L123.4 157.9L114.1 165.1L104.8 172.9L95.6 181.4L88.6 188.1"/>
  <path class="edge" d="M360 188.7L348.6 182.5L337.3 176.9L328.7 173.1L317.4 168.6L306 164.7L294.7 161.5L283.3 158.9L274.8 157.3L266.2 156.1L254.9 155.1L243.5 154.7L232.2 155L220.8 155.8L209.4 157.4L200.9 158.9L189.5 161.5L178.2 164.8L169.7 167.6L158.3 172L146.9 177L135.6 182.6L127 187.3L118.5 192.2L107.2 199.5L95.8 207.3L87.3 213.6L75.9 222.6L64.5 232.1L53.2 242.4L44.7 250.4L33.3 261.8L21.9 273.7"/>
  <path class="edge" d="M360 188.7L350.5 186.4L341 184.4L331.5 182.7L322 181.4L312.5 180.5L303 179.9L287.1 179.7L277.6 180L268.1 180.8L258.6 181.8L249.1 183.3L239.6 185L230.1 187.2L220.6 189.7L211.1 192.5L201.6 195.7L192.1 199.3L182.6 203.2L173.1 207.5L163.5 212.2L154 217.1L144.5 222.5L135 228.2L125.5 234.3L116 240.7L100.2 252.2L90.7 259.5L81.2 267.3L71.7 275.3L62.1 283.8"/>
  <path class="edge" d="M360 188.7L343.6 189.2L330.5 190.3L317.4 192.1L304.2 194.5L291.1 197.5L274.7 202.1L258.3 207.8L245.2 213L232.1 218.8L218.9 225.3L202.5 234.3L189.4 242.3L176.3 250.8L159.9 262.4L146.8 272.4L133.7 283"/>
  <path class="axis dash" d="M20 265.3L31.4 251.2L42.9 237.7L54.3 224.6L65.7 212L77.1 199.8L88.6 188.2L105.7 171.6L122.9 156.1L134.3 146.4L145.7 137.1L162.9 124.1L174.3 116.1L185.7 108.5L197.1 101.4L208.6 94.8L220 88.7L231.4 83.1L248.6 75.5L260 71.1L271.4 67.1L282.9 63.6L294.3 60.6L305.7 58.1L317.1 56L334.3 53.9L345.7 53L357.1 52.7L368.6 52.8L380 53.4L397.1 55.2L408.6 57L420 59.3L431.4 62L442.9 65.3L460 71.1L471.4 75.5L482.9 80.4L494.3 85.8L505.7 91.7L517.1 98.1L528.6 104.9L540 112.3L551.4 120.1L568.6 132.7L580 141.7L591.4 151.2L602.9 161.1L614.3 171.6L631.4 188.2L642.9 199.8L654.3 212L665.7 224.6L677.1 237.7L688.6 251.2L700 265.3"/>
  <path class="s1" d="M387.1 205.3L388.4 203.1L389.4 201.2L391 197.2L392.1 192.9L392.7 188.5L392.6 184L392 179.8L391.4 177.6L390.7 175.3L389 171.4L386.7 167.7L383.9 164.2L380.7 161.1L376.9 158.5L374.7 157.3L372.9 156.4L369 155L366.5 154.4L364.4 154L360.3 153.7L356.1 154L354.1 154.3L351.5 154.9L347.6 156.2L345.7 157L343.5 158.2L339.7 160.8L336.4 163.9L333.6 167.3L331.3 171L329.5 174.9L328.7 177.1L328.1 179.4L327.7 181.7L327.4 184L327.3 188.5L327.9 192.9L329 197.2L330.6 201.2L331.6 203.1L332.9 205.3"/>
  <path class="s1" d="M411.2 223L414.1 219.1L416.7 215L419 210.7L421 206.1L422.7 201.3L423.9 197.2L424.9 192.1L425.6 187.7L425.9 182.4L425.9 177.8L425.6 173.2L425 168.5L424 163.7L422.7 159L421.1 154.2L419.5 150.5L417.1 145.8L414.9 142.1L411.8 137.7L409.1 134.2L406 130.8L402.7 127.6L399.1 124.6L395.2 121.8L391.1 119.2L386.7 116.9L382.1 115L378.5 113.7L373.5 112.4L369.7 111.7L364.6 111.1L360.7 110.9L356.7 111L351.6 111.5L347.7 112.1L342.8 113.4L339.1 114.5L334.4 116.4L330 118.6L325.8 121.1L321.8 123.9L318.2 126.9L314.8 130L310.9 134.2L308.2 137.7L305.1 142.1L302.9 145.8L300.5 150.5L298.9 154.2L297.3 159L296 163.7L295 168.5L294.4 173.2L294.1 177.8L294.1 182.4L294.4 187.7L295.1 192.1L296.1 197.2L297.3 201.3L299 206.1L301 210.7L303.3 215L305.9 219.1L308.8 223"/>
  <path class="s1" d="M433 241.3L436.6 237L440 232.5L443.3 227.7L445.7 223.7L448.5 218.5L450.5 214.2L452.9 208.6L454.5 204L456.3 198L457.6 193.1L458.6 188.1L459.4 182.9L460.1 176.3L460.4 170.8L460.5 165.3L460.3 159.7L459.9 153.9L459.4 149.5L458.4 143.6L457.6 139.1L456.1 132.9L454.8 128.3L452.8 122L451.1 117.2L449.1 112.4L447 107.5L444.7 102.6L442.1 97.5L437.4 89L427.8 72.9L424.7 67.2L423.1 63.6L422.6 61.9L422.4 60.5L422.4 59.8"/>
  <path class="s1" d="M297.6 59.8L297.6 60.5L297.4 61.9L296.9 63.6L295.3 67.2L292.2 72.9L282.6 89L277.9 97.5L275.3 102.6L273 107.5L270.9 112.4L268.9 117.2L267.2 122L265.2 128.3L263.9 132.9L262.4 139.1L261.6 143.6L260.6 149.5L260.1 153.9L259.7 159.7L259.5 165.3L259.6 170.8L259.9 176.3L260.6 182.9L261.4 188.1L262.4 193.1L263.7 198L265.5 204L267.1 208.6L269.5 214.2L271.5 218.5L274.3 223.7L276.7 227.7L280 232.5L283.4 237L287 241.3"/>
  <path class="s1" d="M452.7 259.9L456.6 255.8L459.4 252.6L464.8 245.9L468.2 241.2L470.7 237.6L475.3 229.9L478.2 224.7L480.3 220.6L484.1 212.1L487.5 203.3L490.4 194.1L492.6 186.1L494.4 177.9L495.9 169.5L497.1 160.8L497.9 151.9L498.6 142.8L499 133.5L499.5 112.9L500 103.9L500.6 99L501 96L501.8 92.5L502.7 90.2"/>
  <path class="s1" d="M217.3 90.2L218.2 92.5L219 96L219.4 99L220 103.9L220.5 112.9L221 133.5L221.4 142.8L222.1 151.9L222.9 160.8L224.1 169.5L225.6 177.9L227.4 186.1L229.6 194.1L232.5 203.3L235.9 212.1L239.7 220.6L241.8 224.7L244.7 229.9L249.3 237.6L251.8 241.2L255.2 245.9L260.6 252.6L263.4 255.8L267.3 259.9"/>
  <path class="s1" d="M470.7 278.5L477.8 271.5L483.5 265.3L489 258.7L494.2 251.9L499.2 244.7L503.9 237.2L508.4 229.4L513.4 219.7L516.5 213L519.5 206.2L522.2 199.2L525.5 190.2L528.5 181L531.3 171.7L539 143.7L542.1 133.4L543.6 128.7L545.2 124.6L547 120.4L548.4 118"/>
  <path class="s1" d="M171.6 118L173 120.4L174.8 124.6L176.4 128.7L177.9 133.4L181 143.7L188.7 171.7L191.5 181L194.5 190.2L197.8 199.2L200.5 206.2L203.5 213L206.6 219.7L211.6 229.4L216.1 237.2L220.8 244.7L225.8 251.9L231 258.7L236.5 265.3L242.2 271.5L249.3 278.5"/>
  <circle class="f2" cx="360" cy="188.7" r="5"/>
  <text x="372" y="44.5" class="t2">envelope: no path goes beyond it</text>
</svg>
<figcaption>Projectiles thrown from one point at the same speed in every direction (grey) and the curves on which the characteristic function <i>W</i> is constant (blue). The curves behave like wavefronts and the paths like rays: they meet at right angles everywhere. The dashed envelope is a caustic, where the wavefronts develop cusps.</figcaption>
</figure>

Hamilton developed this optical-mechanical analogy in the 1830s; Schrödinger used it in 1926 to guess a wave equation whose short-wavelength limit is classical mechanics.

The connection is precise. Writing the wavefunction in polar form, $\psi = A\,e^{iS/\hbar}$, and substituting into the Schrödinger equation gives, at leading order in $\hbar$, exactly the Hamilton-Jacobi equation for $S$, plus a continuity equation for the probability density $A^2$. The first correction is the WKB approximation; the exact equation adds a "quantum potential" term proportional to $\hbar^2$.

Feynman's path-integral formulation (1948) closes the loop with Hamilton's principle. The quantum amplitude to go from $q_1$ to $q_2$ is a sum over *all* paths, each weighted by $e^{iS[q]/\hbar}$. When $S \gg \hbar$, contributions from neighboring paths cancel by rapid phase oscillation except near paths where $S$ is stationary. The classical path is selected because $\delta S = 0$ there: the principle of stationary action is the classical limit of quantum interference.

## See also

- [Geometric Formalism](geometric-mechanics.html): symplectic forms, Hamiltonian vector fields, and geometric phases.
- [Rigid Body Dynamics](rigid-body-dynamics.html): Euler angles and cyclic coordinates applied to the heavy symmetric top.
- [Computational Methods](computational-classical-mechanics.html): symplectic and variational integrators built on these structures.
- [Path Integrals](../qft-methods.html): stationary action as the classical limit of a sum over histories.
- [Quantum Mechanics](../quantum-mechanics/): where Poisson brackets become commutators.
