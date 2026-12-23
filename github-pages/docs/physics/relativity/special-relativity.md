---
layout: docs
title: "Relativity: Special Relativity"
description: "How two postulates replace absolute time with spacetime: simultaneity, the Lorentz transformation, moving clocks and rods, four-vectors, energy, and the evidence."
permalink: /docs/physics/relativity/special-relativity.html
---

Special relativity (Einstein, 1905) is the theory of space and time in the absence of gravity. It replaces Newton's universal time with a four-dimensional **spacetime** whose geometry is the same for every inertial (unaccelerated) observer. After this page you should be able to draw a spacetime diagram, use it to settle any of the standard paradoxes, and calculate with four-momentum.

If you remember one thing, make it this: moving clocks run slow, moving rods are short, and both follow from a third fact that people usually forget, that observers in relative motion disagree about which distant events happen *at the same time*.

**Conventions.** Coordinates are $x^\mu = (ct, x, y, z)$ with $\mu = 0,1,2,3$. The metric signature is **(−,+,+,+)** ("mostly plus"), matching the [tensor formalism](tensor-formalism.html) and general-relativity pages. Particle-physics texts often use (+,−,−,−); the two differ only by an overall sign of every inner product. We write $\beta = v/c$ and $\gamma = 1/\sqrt{1-\beta^2}$. "Mass" $m$ always means the invariant (rest) mass.

## Historical Background

Maxwell's equations (1865) predict electromagnetic waves travelling at $c = 1/\sqrt{\mu_0\varepsilon_0}$, but do not say relative to what. The natural assumption was a medium, the **aether**, through which the Earth must move. Michelson and Morley (1887) looked for the resulting difference in light speed between directions and found none. Lorentz and FitzGerald proposed that bodies physically contract when moving through the aether, and Lorentz and Poincaré found the transformation that leaves Maxwell's equations unchanged. Einstein dropped the aether and took the invariance of $c$ as a fact about space and time, not about electromagnetism. Minkowski (1908) recast the result as four-dimensional geometry. Since 1983 the metre has been defined by fixing $c = 299\,792\,458$ m/s exactly.

## The Postulates

1. **Principle of relativity.** The laws of physics take the same form in every inertial frame. No experiment done inside a closed laboratory can detect its uniform motion.
2. **Invariance of the speed of light.** Light in vacuum travels at the same speed $c$ in every inertial frame, independent of the motion of the source or the observer.

Each postulate looks harmless. Together they conflict with common sense, because the second contradicts Galilean velocity addition, $u = v + w$. Keeping both forces a new relation between the time and space coordinates of different frames: the Lorentz transformation.

## Relativity of Simultaneity

The key conceptual change is that **simultaneity is frame-dependent**: two spatially separated events that happen at the same time in one inertial frame generally happen at different times in another. Time dilation and length contraction are consequences of this.

**Train thought experiment.** A railway car moves at speed $v$ along a platform. A lamp at the car's midpoint flashes once.

- *Car frame.* The car is at rest and the walls are equidistant from the lamp. Light travels at $c$ in both directions, so it reaches the front and rear walls at the same moment.
- *Platform frame.* Light also travels at $c$ here, but during the flight the rear wall moves toward the emission point and the front wall moves away from it. The rear wall is struck first.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 310" role="img" aria-label="Two spacetime diagrams of a flash at the middle of a railway car. In the car frame the light reaches both walls at the same time; in the platform frame it reaches the rear wall first.">
  <text class="th" x="180.0" y="22.0" text-anchor="middle">Car frame</text>
  <path class="axis" d="M22.5 270.0L348.8 270.0"/><path class="head" d="M348.8 270.0L339.8 266.0L339.8 274.0Z"/>
  <path class="axis" d="M180.0 279.0L180.0 41.2"/><path class="head" d="M180.0 41.2L176.0 50.2L184.0 50.2Z"/>
  <text class="ti" x="346.5" y="288.0">x</text>
  <text class="ti" x="160.0" y="48.8">ct</text>
  <path class="s1" d="M105.0 270.0L105.0 86.2"/>
  <path class="s1" d="M255.0 270.0L255.0 86.2"/>
  <path class="s4" d="M180.0 270.0L105.0 195.0"/>
  <path class="s4" d="M180.0 270.0L255.0 195.0"/>
  <circle class="f2" cx="105.0" cy="195.0" r="5.5"/>
  <text class="th" x="93.0" y="211.0" text-anchor="middle">R</text>
  <circle class="f2" cx="255.0" cy="195.0" r="5.5"/>
  <text class="th" x="267.0" y="211.0" text-anchor="middle">F</text>
  <path class="edge dash" d="M105.0 195.0L180.0 195.0"/>
  <path class="edge dash" d="M255.0 195.0L180.0 195.0"/>
  <text class="th" x="520.0" y="22.0" text-anchor="middle">Platform frame</text>
  <path class="axis" d="M362.5 270.0L688.8 270.0"/><path class="head" d="M688.8 270.0L679.8 266.0L679.8 274.0Z"/>
  <path class="axis" d="M520.0 279.0L520.0 41.2"/><path class="head" d="M520.0 41.2L516.0 50.2L524.0 50.2Z"/>
  <text class="ti" x="686.5" y="288.0">x</text>
  <text class="ti" x="500.0" y="48.8">ct</text>
  <path class="s1" d="M455.0 270.0L546.9 86.2"/>
  <path class="s1" d="M585.0 270.0L676.8 86.2"/>
  <path class="s4" d="M520.0 270.0L476.7 226.7"/>
  <path class="s4" d="M520.0 270.0L649.9 140.1"/>
  <circle class="f2" cx="476.7" cy="226.7" r="5.5"/>
  <text class="th" x="464.7" y="240.7" text-anchor="middle">R</text>
  <circle class="f2" cx="649.9" cy="140.1" r="5.5"/>
  <text class="th" x="661.9" y="154.1" text-anchor="middle">F</text>
  <path class="edge dash" d="M476.7 226.7L520.0 226.7"/>
  <path class="edge dash" d="M649.9 140.1L520.0 140.1"/>
  <text class="t2" x="105.0" y="75.0" text-anchor="middle">rear wall</text>
  <text class="t2" x="255.0" y="75.0" text-anchor="middle">front wall</text>
  <text class="t2" x="186.0" y="186.0">both at once</text>
  <text class="t2" x="513.0" y="144.1" text-anchor="end">front later</text>
  <text class="t2" x="452.7" y="228.7" text-anchor="end">rear first</text>
</svg>
<figcaption>The same three events in two frames, computed for a car moving at $0.5c$. Light (45° lines) leaves the lamp and meets the rear wall at R and the front wall at F. In the car frame R and F are at the same height. In the platform frame the walls themselves are moving, so R comes first, after a third of the time that F takes.</figcaption>
</figure>

Both analyses are correct. The two wall strikes are **spacelike separated** (no signal could travel between them), and for such pairs the time order depends on the frame. Events that are **timelike** or **lightlike** separated, and so could be causally connected, have the same time order in every frame, so causes still precede their effects.

### Leading clocks lag

Suppose clocks are synchronized along the car in its rest frame. From the time component of the Lorentz transformation (derived below), $t' = \gamma(t - vx/c^2)$, the readings of two car clocks at a single platform instant ($\Delta t = 0$) differ by

$$\Delta t' = -\frac{\gamma v\, \Delta x}{c^2} = -\frac{v L_0}{c^2}$$

where $\Delta x = L_0/\gamma$ is their separation measured on the platform and $L_0$ is their proper (car-frame) separation. The clock further forward in the direction of motion reads *behind* by $vL_0/c^2$. This rule resolves most textbook paradoxes. Each frame regards the other's clocks as wrongly synchronized, which is how each can find the other's clocks running slow without contradiction.

**Example.** A car of proper length $L_0 = 100$ m passes at $v = 0.6c$. At any platform instant the front clock reads behind the rear clock by

$$\frac{v L_0}{c^2} = \frac{0.6 \times 100\ \text{m}}{3.00 \times 10^{8}\ \text{m/s}} = 2.0 \times 10^{-7}\ \text{s}$$

Over astronomical distances the same offset becomes large: two people walking past each other in the street at a relative 1.4 m/s disagree about which day it is "now" in the Andromeda galaxy, 2.5 million light-years away, by about four days.

## Spacetime and the Invariant Interval

An **event** is a point in spacetime, labelled by $(ct, x, y, z)$ in some inertial frame. For two events the **interval**

$$\Delta s^2 = -c^2 \Delta t^2 + \Delta x^2 + \Delta y^2 + \Delta z^2 = \eta_{\mu\nu}\, \Delta x^\mu \Delta x^\nu$$

has the same value in every inertial frame, where the Minkowski metric is

$$\eta_{\mu\nu} = \begin{pmatrix} -1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{pmatrix}$$

The interval plays the role that distance plays in Euclidean geometry, but it is not positive-definite, and its sign classifies every pair of events:

| Separation | Sign of $\Delta s^2$ (−,+,+,+) | Meaning | Frame-invariant quantity |
|---|---|---|---|
| Timelike | $\Delta s^2 < 0$ | A massive body can be present at both; time order is absolute | Proper time $\Delta\tau = \sqrt{-\Delta s^2}/c$ |
| Lightlike (null) | $\Delta s^2 = 0$ | Connected by a light signal | Both events lie on each other's light cone |
| Spacelike | $\Delta s^2 > 0$ | No causal connection; time order is frame-dependent | Proper distance $\sqrt{\Delta s^2}$ |

For a particle's worldline the **proper time**, the time shown by a clock carried along, is

$$d\tau^2 = -\frac{ds^2}{c^2} = dt^2\left(1 - \frac{v^2}{c^2}\right) \quad\Longrightarrow\quad d\tau = \frac{dt}{\gamma}$$

### Spacetime diagrams

A **Minkowski diagram** plots $ct$ vertically against $x$. Light rays are lines at 45°, forming the **light cone** of an event. The worldline of an inertial observer moving at velocity $v$ is a straight line of slope $c/v$ (steeper than 45°), and it serves as that observer's time axis $ct'$. That observer's space axis $x'$ (the set of events simultaneous with the origin in the moving frame) is tilted by the same angle toward the light cone. Lines parallel to $x'$ are lines of constant $t'$.

{% include lab.html id="spacetime" title="Spacetime diagram in two frames" caption="Both panels show the same events, with A at the origin and one grid square per light-year. Time is read along the dashed lines. As it opens, C happens after A in S and before A in S′: drag C, or move the slider through β = 1/3, and watch the order flip. Then drag C inside the shaded light cone, where no velocity can reverse the order. Changing β slides each event along its dotted hyperbola, the set of points with the same interval from A. The other two scenes show why each frame finds the other's clocks slow, and why a rod has two lengths." %}

Three things to take from it. The boost is a change of axes, not a change of events. The light cone does not move. And the hyperbolas play the part of circles: just as rotating the axes slides a point around a circle of fixed distance, a boost slides it along a curve of fixed interval.

## The Lorentz Transformation

Consider a frame S' moving at velocity $v$ along the $x$ axis of frame S, with origins coinciding at $t = t' = 0$ ("standard configuration").

### Derivation

Homogeneity of space and time requires the transformation to be linear. Transverse coordinates are unchanged ($y' = y$, $z' = z$), since a length perpendicular to the motion can be compared directly by both frames and any change would single out a direction. The S' origin $x' = 0$ moves along $x = vt$, so

$$x' = \gamma\,(x - vt)$$

for some factor $\gamma(v)$. By the principle of relativity, S moves at $-v$ as seen from S', and the inverse must have the same form with the same factor:

$$x = \gamma\,(x' + vt')$$

Now apply the second postulate. A light pulse leaving the origin obeys $x = ct$ in S and $x' = ct'$ in S'. Substituting into both equations gives

$$ct' = \gamma\,(c - v)\,t, \qquad ct = \gamma\,(c + v)\,t'$$

Multiplying the two, $c^2 t t' = \gamma^2 (c^2 - v^2)\, t t'$, so

$$\gamma = \frac{1}{\sqrt{1 - v^2/c^2}}$$

Eliminating $x'$ between the two equations for $x'$ and $x$ gives the time transformation. The result is the **Lorentz boost**:

$$ct' = \gamma\left(ct - \beta x\right), \qquad x' = \gamma\left(x - \beta\, ct\right), \qquad y' = y, \qquad z' = z$$

The inverse is obtained by $v \to -v$. In matrix form, $x'^\mu = \Lambda^\mu{}_\nu x^\nu$ with

$$\Lambda^\mu{}_\nu = \begin{pmatrix} \gamma & -\beta\gamma & 0 & 0 \\ -\beta\gamma & \gamma & 0 & 0 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{pmatrix}$$

Any matrix satisfying $\Lambda^T \eta\, \Lambda = \eta$ preserves the interval. These form the **Lorentz group** $O(1,3)$; combined with spacetime translations they form the **Poincaré group**, the symmetry group of special relativity. For $v \ll c$, $\gamma \to 1$ and the boost reduces to the Galilean transformation $x' = x - vt$, $t' = t$.

### Rapidity

Writing $\beta = \tanh\phi$ gives $\gamma = \cosh\phi$ and $\beta\gamma = \sinh\phi$, so a boost is a hyperbolic rotation:

$$\begin{pmatrix} ct' \\ x' \end{pmatrix} = \begin{pmatrix} \cosh\phi & -\sinh\phi \\ -\sinh\phi & \cosh\phi \end{pmatrix} \begin{pmatrix} ct \\ x \end{pmatrix}$$

The **rapidity** $\phi$ is additive for collinear boosts, $\phi_{\text{total}} = \phi_1 + \phi_2$, which is the cleanest way to derive the velocity-addition law. Collider physics uses the closely related longitudinal rapidity $y = \tfrac{1}{2}\ln\bigl[(E + p_z c)/(E - p_z c)\bigr]$ because rapidity differences are invariant under boosts along the beam.

## Time Dilation

A clock at rest in S' ticks at fixed $x'$. Its proper time interval $\Delta\tau$ corresponds to a coordinate interval in S of

$$\Delta t = \gamma\, \Delta\tau$$

A moving clock is measured to run slow, by the factor $\gamma$, by observers who see it move. The effect is symmetric: each of two inertial observers measures the other's clock as slow, and the relativity of simultaneity keeps this consistent.

<figure class="fig fig--wide">
<svg viewBox="0 0 780 252" role="img" aria-label="A light clock: light bounces between two mirrors. When the clock moves, the light path is the hypotenuse of a right triangle.">
  <text class="th" x="95.0" y="24.0" text-anchor="middle">Clock at rest</text>
  <rect class="box" x="60" y="200" width="70" height="8"/>
  <rect class="box" x="60" y="62" width="70" height="8"/>
  <path class="s4" d="M95.0 200.0L95.0 72.0"/><path class="f4" d="M95.0 72.0L91.0 81.0L99.0 81.0Z"/>
  <text class="ti" x="105.0" y="135.0">c Δτ</text>
  <text class="th" x="387.5" y="24.0" text-anchor="middle">The same clock moving at 0.6c</text>
  <rect class="box" x="258.0" y="200" width="64" height="8"/>
  <rect class="box" x="258.0" y="62" width="64" height="8"/>
  <rect class="box" x="355.5" y="200" width="64" height="8"/>
  <rect class="box" x="355.5" y="62" width="64" height="8"/>
  <rect class="box" x="453.0" y="200" width="64" height="8"/>
  <rect class="box" x="453.0" y="62" width="64" height="8"/>
  <path class="s4" d="M290.0 200.0L387.5 72.0"/><path class="f4" d="M387.5 72.0L378.9 76.7L385.2 81.6Z"/>
  <path class="s4" d="M387.5 70.0L485.0 199.0"/><path class="f4" d="M485.0 199.0L482.8 189.4L476.4 194.2Z"/>
  <path class="edge dash" d="M387.5 73.0L387.5 200.0"/>
  <text class="ti" x="308.0" y="129.0" text-anchor="end">c Δt</text>
  <text class="ti" x="393.5" y="169.0">c Δτ</text>
  <path class="edge" d="M290.0 222.0L387.5 222.0"/><path class="head" d="M387.5 222.0L378.5 218.0L378.5 226.0Z"/>
  <text class="ti" x="338.8" y="240.0" text-anchor="middle">v Δt</text>
  <text class="tm" x="548.0" y="90.0">(c Δt)² = (c Δτ)² + (v Δt)²</text>
  <text class="tm" x="548.0" y="122.0">5² = 4² + 3²</text>
  <text class="tm" x="548.0" y="154.0">Δt / Δτ = 5/4 = γ</text>
</svg>
<figcaption>A light clock ticks each time light crosses between its mirrors. If the clock moves, light must cover the longer diagonal, and since its speed is still $c$ the tick takes longer. Drawn to scale for $0.6c$, where the triangle is 3-4-5.</figcaption>
</figure>

In the light clock the factor is just Pythagoras: $(c\,\Delta t)^2 = (c\,\Delta\tau)^2 + (v\,\Delta t)^2$, and solving for $\Delta t$ gives $\gamma$. The argument applies to every clock, including atoms and hearts. If some other clock moving alongside kept different time, the two together would reveal their absolute motion and break the first postulate.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 300" role="img" aria-label="Lorentz factor against speed: close to 1 for low speeds, diverging as the speed approaches c">
  <path class="grid" d="M56.0 18V254"/>
  <text class="t2" x="56" y="272" text-anchor="middle">0</text>
  <path class="grid" d="M185.6 18V254"/>
  <text class="t2" x="186" y="272" text-anchor="middle">0.2</text>
  <path class="grid" d="M315.2 18V254"/>
  <text class="t2" x="315" y="272" text-anchor="middle">0.4</text>
  <path class="grid" d="M444.8 18V254"/>
  <text class="t2" x="445" y="272" text-anchor="middle">0.6</text>
  <path class="grid" d="M574.4 18V254"/>
  <text class="t2" x="574" y="272" text-anchor="middle">0.8</text>
  <path class="grid" d="M704.0 18V254"/>
  <text class="t2" x="704" y="272" text-anchor="middle">1</text>
  <path class="grid" d="M56 254.0H704"/>
  <text class="t2" x="48" y="258" text-anchor="end">0</text>
  <path class="grid" d="M56 224.5H704"/>
  <text class="t2" x="48" y="228" text-anchor="end">1</text>
  <path class="grid" d="M56 195.0H704"/>
  <text class="t2" x="48" y="199" text-anchor="end">2</text>
  <path class="grid" d="M56 165.5H704"/>
  <text class="t2" x="48" y="170" text-anchor="end">3</text>
  <path class="grid" d="M56 136.0H704"/>
  <text class="t2" x="48" y="140" text-anchor="end">4</text>
  <path class="grid" d="M56 106.5H704"/>
  <text class="t2" x="48" y="110" text-anchor="end">5</text>
  <path class="grid" d="M56 77.0H704"/>
  <text class="t2" x="48" y="81" text-anchor="end">6</text>
  <path class="grid" d="M56 47.5H704"/>
  <text class="t2" x="48" y="52" text-anchor="end">7</text>
  <path class="grid" d="M56 18.0H704"/>
  <text class="t2" x="48" y="22" text-anchor="end">8</text>
  <path class="axis" d="M56 18V254H704"/>
  <text x="380" y="292" text-anchor="middle">speed v/c</text>
  <text transform="translate(16 136) rotate(-90)" text-anchor="middle">Lorentz factor γ</text>
  <path class="s1" d="M56.0 224.5L65.9 224.5L75.8 224.5L85.7 224.5L95.5 224.4L105.4 224.4L115.3 224.4L125.2 224.3L135.1 224.3L145.0 224.2L154.8 224.2L164.7 224.1L174.6 224.0L184.5 223.9L194.4 223.8L204.3 223.7L214.2 223.6L224.0 223.5L233.9 223.3L243.8 223.2L253.7 223.0L263.6 222.9L273.5 222.7L283.3 222.5L293.2 222.3L303.1 222.1L313.0 221.9L322.9 221.6L332.8 221.4L342.7 221.1L352.5 220.8L362.4 220.5L372.3 220.2L382.2 219.9L392.1 219.5L402.0 219.1L411.9 218.7L421.7 218.3L431.6 217.8L441.5 217.3L451.4 216.8L461.3 216.2L471.2 215.6L481.0 214.9L490.9 214.2L500.8 213.4L510.7 212.6L520.6 211.7L530.5 210.7L540.4 209.6L550.2 208.4L560.1 207.0L570.0 205.6L579.9 203.9L589.8 202.0L599.7 199.8L609.5 197.3L619.4 194.3L629.3 190.7L639.2 186.3L643.0 184.4L646.8 182.2L650.5 179.8L654.3 177.2L658.1 174.2L661.1 171.5L664.2 168.6L667.2 165.2L670.2 161.4L673.2 157.1L675.5 153.4L677.8 149.3L680.0 144.5L682.3 139.0L683.8 134.9L685.3 130.2L686.8 124.9L688.4 118.9L689.9 112.0L691.4 103.8L692.1 99.1L692.9 94.0L693.7 88.3L694.4 81.9L695.2 74.8L695.9 66.6L696.7 57.2L697.4 46.3L698.2 33.2"/>
  <path class="s2 dash" d="M56.0 224.5L72.6 224.5L89.2 224.5L105.8 224.4L122.5 224.3L139.1 224.3L155.7 224.2L172.3 224.0L188.9 223.9L205.5 223.7L222.2 223.5L238.8 223.3L255.4 223.1L272.0 222.9L288.6 222.6L305.2 222.3L321.8 222.0L338.5 221.7L355.1 221.4L371.7 221.0L388.3 220.6L404.9 220.2L421.5 219.8L438.2 219.4L454.8 218.9L471.4 218.4L488.0 217.9L504.6 217.4L521.2 216.9L537.8 216.3L554.5 215.8L571.1 215.2L587.7 214.6L604.3 213.9L620.9 213.3L637.5 212.6L654.2 211.9L670.8 211.2L687.4 210.5L704.0 209.8"/>
  <text class="t2" x="681" y="230" text-anchor="end">1 + v²/2c²</text>
  <circle class="f1" cx="444.8" cy="217.1" r="5"/>
  <text class="t2" x="435" y="209" text-anchor="end">0.6c: γ = 1.25</text>
  <circle class="f1" cx="574.4" cy="204.8" r="5"/>
  <text class="t2" x="564" y="197" text-anchor="end">0.8c: γ = 1.67</text>
  <circle class="f1" cx="639.2" cy="186.3" r="5"/>
  <text class="t2" x="629" y="178" text-anchor="end">0.9c: γ = 2.29</text>
  <circle class="f1" cx="697.5" cy="44.9" r="5"/>
  <text class="t2" x="688" y="49" text-anchor="end">0.99c: γ = 7.09</text>
</svg>
<figcaption>The Lorentz factor. Below about $0.14c$ it stays within 1% of unity, and the first correction $v^2/2c^2$ (dashed) describes it well. At $0.99c$ that estimate is wrong by a factor of 4.8.</figcaption>
</figure>

**Worked example: cosmic-ray muons.** Muons are made about 15 km up and live $2.2\ \mu\text{s}$ on average, enough to cover only $c\tau = 660$ m. A 4 GeV muon has $\gamma = E/mc^2 = 4000/105.7 = 38$. In the ground frame its life is stretched to 83 µs and its mean range to 25 km, so ignoring energy loss $e^{-15/25} \approx 55\%$ of such muons arrive. Without time dilation the fraction would be $e^{-22.8}$, about one in ten billion. In the muon's own frame nothing odd happens to its clock; instead the 15 km of atmosphere is contracted to 400 m. Same conclusion, different account.

### The twin paradox

One twin stays on Earth. The other travels at $0.8c$ ($\gamma = 5/3$) to a star 4 light-years away and comes straight back. Earth time elapsed: $2 \times 4/0.8 = 10$ years. Traveller's time: $10/\gamma = 6$ years. If motion is relative, why is it not the Earth twin who is younger?

Because the two worldlines have different shapes. One is straight; the other has a corner, where the traveller changes inertial frame. The time a clock records is a property of its path,

$$\tau = \int \sqrt{1 - \frac{v(t)^2}{c^2}}\; dt$$

and between two given events it is **largest** along the straight, inertial worldline. This is the triangle inequality of spacetime with its sign reversed: a detour takes less time, not more. The acceleration at the corner matters only because it makes the path bent. It can be made as brief as you like without changing the 4-year difference.

<figure class="fig fig--wide">
<svg viewBox="0 0 760 372" role="img" aria-label="Spacetime diagrams of the twin paradox at 0.8 c with yearly light signals in both directions. The home twin ages 10 years and the traveller 6.">
  <text class="th" x="160.0" y="22.0" text-anchor="middle">Signals sent from home</text>
  <path class="s1" d="M90.0 335.0L90.0 35.0"/>
  <path class="s2" d="M90.0 335.0L210.0 185.0"/>
  <path class="s2" d="M210.0 185.0L90.0 35.0"/>
  <path class="s4" d="M90.0 305.0L210.0 185.0"/>
  <path class="s4" d="M90.0 275.0L196.7 168.3"/>
  <path class="s4" d="M90.0 245.0L183.3 151.7"/>
  <path class="s4" d="M90.0 215.0L170.0 135.0"/>
  <path class="s4" d="M90.0 185.0L156.7 118.3"/>
  <path class="s4" d="M90.0 155.0L143.3 101.7"/>
  <path class="s4" d="M90.0 125.0L130.0 85.0"/>
  <path class="s4" d="M90.0 95.0L116.7 68.3"/>
  <path class="s4" d="M90.0 65.0L103.3 51.7"/>
  <circle class="f1" cx="90.0" cy="335.0" r="3.6"/>
  <circle class="f1" cx="90.0" cy="305.0" r="3.6"/>
  <circle class="f1" cx="90.0" cy="275.0" r="3.6"/>
  <circle class="f1" cx="90.0" cy="245.0" r="3.6"/>
  <circle class="f1" cx="90.0" cy="215.0" r="3.6"/>
  <circle class="f1" cx="90.0" cy="185.0" r="3.6"/>
  <circle class="f1" cx="90.0" cy="155.0" r="3.6"/>
  <circle class="f1" cx="90.0" cy="125.0" r="3.6"/>
  <circle class="f1" cx="90.0" cy="95.0" r="3.6"/>
  <circle class="f1" cx="90.0" cy="65.0" r="3.6"/>
  <circle class="f1" cx="90.0" cy="35.0" r="3.6"/>
  <text class="t2" x="80.0" y="339.0" text-anchor="end">0</text>
  <text class="t2" x="80.0" y="279.0" text-anchor="end">2</text>
  <text class="t2" x="80.0" y="219.0" text-anchor="end">4</text>
  <text class="t2" x="80.0" y="159.0" text-anchor="end">6</text>
  <text class="t2" x="80.0" y="99.0" text-anchor="end">8</text>
  <text class="t2" x="80.0" y="39.0" text-anchor="end">10</text>
  <circle class="f2" cx="130.0" cy="285.0" r="3"/>
  <circle class="f2" cx="170.0" cy="235.0" r="3"/>
  <circle class="f2" cx="210.0" cy="185.0" r="3"/>
  <circle class="f2" cx="170.0" cy="135.0" r="3"/>
  <circle class="f2" cx="130.0" cy="85.0" r="3"/>
  <text class="th" x="400.0" y="22.0" text-anchor="middle">Signals sent by the traveller</text>
  <path class="s1" d="M330.0 335.0L330.0 35.0"/>
  <path class="s2" d="M330.0 335.0L450.0 185.0"/>
  <path class="s2" d="M450.0 185.0L330.0 35.0"/>
  <path class="s4" d="M370.0 285.0L330.0 245.0"/>
  <path class="s4" d="M410.0 235.0L330.0 155.0"/>
  <path class="s4" d="M450.0 185.0L330.0 65.0"/>
  <path class="s4" d="M410.0 135.0L330.0 55.0"/>
  <path class="s4" d="M370.0 85.0L330.0 45.0"/>
  <circle class="f2" cx="330.0" cy="335.0" r="3.6"/>
  <text class="t2" x="340.0" y="347.0">0</text>
  <circle class="f2" cx="370.0" cy="285.0" r="3.6"/>
  <text class="t2" x="380.0" y="297.0">1</text>
  <circle class="f2" cx="410.0" cy="235.0" r="3.6"/>
  <text class="t2" x="420.0" y="247.0">2</text>
  <circle class="f2" cx="450.0" cy="185.0" r="3.6"/>
  <text class="t2" x="460.0" y="197.0">3</text>
  <circle class="f2" cx="410.0" cy="135.0" r="3.6"/>
  <text class="t2" x="420.0" y="131.0">4</text>
  <circle class="f2" cx="370.0" cy="85.0" r="3.6"/>
  <text class="t2" x="380.0" y="81.0">5</text>
  <circle class="f2" cx="330.0" cy="35.0" r="3.6"/>
  <circle class="f1" cx="330.0" cy="305.0" r="3"/>
  <circle class="f1" cx="330.0" cy="275.0" r="3"/>
  <circle class="f1" cx="330.0" cy="245.0" r="3"/>
  <circle class="f1" cx="330.0" cy="215.0" r="3"/>
  <circle class="f1" cx="330.0" cy="185.0" r="3"/>
  <circle class="f1" cx="330.0" cy="155.0" r="3"/>
  <circle class="f1" cx="330.0" cy="125.0" r="3"/>
  <circle class="f1" cx="330.0" cy="95.0" r="3"/>
  <circle class="f1" cx="330.0" cy="65.0" r="3"/>
  <circle class="f1" cx="330.0" cy="35.0" r="3"/>
  <text class="t2" x="340.0" y="37.0">6</text>
  <text class="t2" x="90.0" y="360.0" text-anchor="middle">home: 10 years</text>
  <text class="t2" x="222.0" y="190.0">star</text>
  <text class="t2" x="330.0" y="360.0" text-anchor="middle">traveller: 6 years</text>
  <text class="th" x="505.0" y="92.0">Traveller hears from home</text>
  <text x="505.0" y="115.0">out, 3 yr of own time: 1 signal</text>
  <text x="505.0" y="138.0">back, 3 yr: 9 signals</text>
  <text x="505.0" y="161.0">total 10</text>
  <text class="th" x="505.0" y="207.0">Home hears from traveller</text>
  <text x="505.0" y="230.0">first 9 yr: 3 signals</text>
  <text x="505.0" y="253.0">last 1 yr: 3 signals</text>
  <text x="505.0" y="276.0">total 6</text>
</svg>
<figcaption>Each twin sends a light signal on every birthday. Both see the same pattern, signals slowed by a factor 3 while separating and sped up by 3 while approaching (the Doppler factor at $0.8c$), but not for the same length of time. The traveller switches from slow to fast halfway. Home does not see the turnaround until year 9.</figcaption>
</figure>

The same principle, that free fall maximizes proper time, becomes the geodesic principle of [general relativity](tensor-formalism.html#geodesics-as-extremal-proper-time).

### GPS: special and general relativity together

A GPS satellite moves at 3.87 km/s, so $\gamma - 1 = 8.3\times10^{-11}$ and its clock loses 7.2 µs per day by time dilation. That is not the whole story, because gravity makes high clocks run fast, by a larger amount. The combined budget is worked out on the [General Relativity](general-relativity.html#gps) page.

## Length Contraction

An object has its greatest length, the **proper length** $L_0$, in its rest frame. Measured in a frame where it moves along its length at speed $v$, with both ends located at the same time in that frame,

$$L = \frac{L_0}{\gamma}$$

Dimensions perpendicular to the motion are unchanged. Contraction is a consequence of the relativity of simultaneity: the two frames disagree about which pair of end-events are simultaneous, so they measure different spatial separations.

Two points often misunderstood:

- **Visual appearance.** A photograph of a fast-moving object does not simply show it contracted. Light from different parts leaves at different times, and a sphere still appears circular, rotated rather than flattened (Terrell–Penrose effect, 1959).
- **Ladder (pole-in-barn) paradox.** A ladder that fits inside a barn in the barn's frame does not fit in the ladder's frame. "The ladder is entirely inside at one instant" compares two distant events, so it depends on the frame.

<figure class="fig fig--wide">
<svg viewBox="0 0 760 360" role="img" aria-label="Spacetime diagram in the barn frame: a barn 6 metres long and a ladder contracted from 10 to 5 metres. The rear enters before the front reaches the exit in the barn frame, but not in the ladder frame.">
  <rect class="w3" x="210.0" y="30" width="198.0" height="300"/>
  <path class="w2" fill-opacity=".5" d="M45.0 330.0L302.2 33.0L467.2 33.0L210.0 330.0Z"/>
  <path class="axis" d="M31.8 330.0L606.0 330.0"/><path class="head" d="M606.0 330.0L597.0 326.0L597.0 334.0Z"/>
  <path class="axis" d="M210.0 330.0L210.0 26.4"/><path class="head" d="M210.0 26.4L206.0 35.4L214.0 35.4Z"/>
  <text class="ti" x="190.0" y="38.0">ct</text>
  <text class="ti" x="602.0" y="350.0">x</text>
  <circle class="f8" cx="210.0" cy="139.5" r="6"/>
  <text x="198.0" y="143.5" text-anchor="end">B: rear passes the entrance</text>
  <circle class="f8" cx="408.0" cy="101.4" r="6"/>
  <text x="422.0" y="105.4">F: front reaches the exit</text>
  <path class="axis" d="M210.0 120.4L408.0 120.4"/>
  <path class="s1 dash" d="M170.4 307.1L480.6 38.5"/>
  <text class="t2" x="484.6" y="40.5">one instant for the ladder</text>
  <text class="t2" x="309.0" y="113.4" text-anchor="middle">one instant for the barn</text>
  <text class="t2" x="309.0" y="322.0" text-anchor="middle">barn</text>
  <text class="t2" x="120.9" y="322.0" text-anchor="middle">ladder</text>
</svg>
<figcaption>A 10 m ladder at $0.866c$ ($\gamma=2$) crosses a 6 m barn. Barn frame: the ladder is 5 m long, and B happens 1.15 m of light travel before F, so for a moment it is wholly inside. Ladder frame: simultaneous events lie along the dashed line, F comes 8.1 m of light travel before B, and the ladder is never inside. Nothing physical is in dispute, only which events count as "at the same time".</figcaption>
</figure>

A follow-up question is what happens if the exit door is shut. The front hits it and stops, but the rear cannot learn of this faster than light can carry the news, so it keeps going and the ladder is crushed until it fits. No object is perfectly rigid in relativity.

## Velocity Addition

If an object moves at velocity $w$ along $x'$ in S', and S' moves at $v$ relative to S, its velocity in S is

$$u = \frac{v + w}{1 + vw/c^2}$$

Equivalently, rapidities add: $\tanh^{-1}(u/c) = \tanh^{-1}(v/c) + \tanh^{-1}(w/c)$.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 290" role="img" aria-label="Speed after repeated boosts of half the speed of light: Newtonian sum rises without limit, relativistic result approaches c">
  <path class="grid" d="M56.0 18V244"/>
  <text class="t2" x="56" y="262" text-anchor="middle">0</text>
  <path class="grid" d="M137.0 18V244"/>
  <text class="t2" x="137" y="262" text-anchor="middle">1</text>
  <path class="grid" d="M218.0 18V244"/>
  <text class="t2" x="218" y="262" text-anchor="middle">2</text>
  <path class="grid" d="M299.0 18V244"/>
  <text class="t2" x="299" y="262" text-anchor="middle">3</text>
  <path class="grid" d="M380.0 18V244"/>
  <text class="t2" x="380" y="262" text-anchor="middle">4</text>
  <path class="grid" d="M461.0 18V244"/>
  <text class="t2" x="461" y="262" text-anchor="middle">5</text>
  <path class="grid" d="M542.0 18V244"/>
  <text class="t2" x="542" y="262" text-anchor="middle">6</text>
  <path class="grid" d="M623.0 18V244"/>
  <text class="t2" x="623" y="262" text-anchor="middle">7</text>
  <path class="grid" d="M704.0 18V244"/>
  <text class="t2" x="704" y="262" text-anchor="middle">8</text>
  <path class="grid" d="M56 244.0H704"/>
  <text class="t2" x="48" y="248" text-anchor="end">0</text>
  <path class="grid" d="M56 187.5H704"/>
  <text class="t2" x="48" y="192" text-anchor="end">0.5</text>
  <path class="grid" d="M56 131.0H704"/>
  <text class="t2" x="48" y="135" text-anchor="end">1</text>
  <path class="grid" d="M56 74.5H704"/>
  <text class="t2" x="48" y="78" text-anchor="end">1.5</text>
  <path class="grid" d="M56 18.0H704"/>
  <text class="t2" x="48" y="22" text-anchor="end">2</text>
  <path class="axis" d="M56 18V244H704"/>
  <text x="380" y="282" text-anchor="middle">number of boosts of 0.5c, each measured in the frame of the last</text>
  <text transform="translate(16 131) rotate(-90)" text-anchor="middle">speed v/c</text>
  <path class="s2 dash" d="M56.0 244.0L380.0 18.0"/>
  <path class="axis dash" d="M56.0 131.0L704.0 131.0"/>
  <path class="s1" d="M56.0 244.0L64.2 237.7L72.4 231.5L80.6 225.3L88.8 219.3L97.0 213.4L105.2 207.6L113.4 202.1L121.6 196.8L129.8 191.7L138.0 186.9L146.2 182.4L154.4 178.1L162.6 174.1L170.8 170.3L179.0 166.8L187.2 163.6L195.4 160.6L203.6 157.9L211.8 155.4L220.1 153.0L228.3 150.9L236.5 149.0L244.7 147.2L252.9 145.6L261.1 144.2L269.3 142.9L277.5 141.7L285.7 140.6L293.9 139.6L302.1 138.8L310.3 138.0L318.5 137.2L326.7 136.6L334.9 136.0L343.1 135.5L351.3 135.0L359.5 134.6L367.7 134.2L375.9 133.9L384.1 133.6L392.3 133.3L400.5 133.1L408.7 132.9L416.9 132.7L425.1 132.5L433.3 132.3L441.5 132.2L449.7 132.1L457.9 132.0L466.1 131.9L474.3 131.8L482.5 131.7L490.7 131.6L498.9 131.6L507.1 131.5L515.3 131.4L523.5 131.4L531.7 131.4L539.9 131.3L548.2 131.3L556.4 131.3L564.6 131.2L572.8 131.2L581.0 131.2L589.2 131.2L597.4 131.1L605.6 131.1L613.8 131.1L622.0 131.1L630.2 131.1L638.4 131.1L646.6 131.1L654.8 131.1L663.0 131.1L671.2 131.1L679.4 131.0L687.6 131.0L695.8 131.0L704.0 131.0"/>
  <circle class="f1" cx="56.0" cy="244.0" r="5"/>
  <circle class="f1" cx="137.0" cy="187.5" r="5"/>
  <circle class="f1" cx="218.0" cy="153.6" r="5"/>
  <circle class="f1" cx="299.0" cy="139.1" r="5"/>
  <circle class="f1" cx="380.0" cy="133.8" r="5"/>
  <circle class="f1" cx="461.0" cy="131.9" r="5"/>
  <circle class="f1" cx="542.0" cy="131.3" r="5"/>
  <circle class="f1" cx="623.0" cy="131.1" r="5"/>
  <circle class="f1" cx="704.0" cy="131.0" r="5"/>
  <text x="317" y="67">Newton: speeds add</text>
  <text class="t2" x="226" y="170">0.80c</text>
  <text class="t2" x="303" y="157">0.93c</text>
  <text class="t2" x="384" y="152">0.976c</text>
  <text x="542" y="160">Einstein: rapidities add</text>
</svg>
<figcaption>A rocket that adds $0.5c$ in its own frame, again and again. The rapidity grows by $\tanh^{-1}0.5=0.549$ each time; the speed is its hyperbolic tangent and never reaches $c$.</figcaption>
</figure>

For $w = c$, $u = c$ for every $v$, recovering the second postulate. For $v, w < c$, $u < c$.

**Example.** A spacecraft at $0.9c$ launches a probe forward at $0.9c$ relative to itself. The probe's speed relative to Earth is

$$u = \frac{0.9c + 0.9c}{1 + 0.81} = \frac{1.8c}{1.81} \approx 0.994c$$

For velocities with components perpendicular to the boost, $u_\perp = w_\perp / \bigl[\gamma\,(1 + v w_x/c^2)\bigr]$. Two non-collinear boosts do not compose to a pure boost; the extra rotation is the **Thomas–Wigner rotation**, responsible for the Thomas precession factor of 1/2 in atomic spin–orbit coupling.

## The Relativistic Doppler Effect

A source emitting frequency $f_s$ in its rest frame, moving directly toward an observer at speed $v$, is received at

$$f_{\text{obs}} = f_s \sqrt{\frac{1 + \beta}{1 - \beta}}$$

and at $f_s\sqrt{(1-\beta)/(1+\beta)}$ when receding. For motion at angle $\theta$ to the line of sight (measured in the observer's frame), $f_{\text{obs}} = f_s / \bigl[\gamma\,(1 - \beta\cos\theta)\bigr]$. At $\theta = 90°$ there is a pure **transverse Doppler shift** $f_{\text{obs}} = f_s/\gamma$, with no classical counterpart; it is time dilation seen directly. At $\beta = 0.8$ the head-on factor is $\sqrt{1.8/0.2} = 3$, the number that governs the birthday signals in the twin paradox figure.

## Four-Vectors

A **four-vector** is a set of four components that transforms like $x^\mu$ under Lorentz transformations, $A'^\mu = \Lambda^\mu{}_\nu A^\nu$. The inner product $A \cdot B = \eta_{\mu\nu} A^\mu B^\nu = -A^0 B^0 + \mathbf{A}\cdot\mathbf{B}$ is invariant. Indices are raised and lowered with $\eta$: $A_\mu = \eta_{\mu\nu} A^\nu = (-A^0, \mathbf{A})$. Repeated upper and lower indices are summed.

| Four-vector | Components | Invariant square |
|---|---|---|
| Position | $x^\mu = (ct, \mathbf{x})$ | $x \cdot x = -c^2t^2 + \lvert\mathbf{x}\rvert^2$ |
| Four-velocity | $u^\mu = dx^\mu/d\tau = \gamma\,(c, \mathbf{v})$ | $u \cdot u = -c^2$ |
| Four-momentum | $p^\mu = m u^\mu = (E/c, \mathbf{p})$ | $p \cdot p = -m^2c^2$ |
| Four-acceleration | $a^\mu = du^\mu/d\tau$ | $a \cdot a = \alpha^2$ (proper acceleration squared); $a \cdot u = 0$ |
| Wave four-vector | $k^\mu = (\omega/c, \mathbf{k})$ | $k \cdot k = 0$ for light |
| Four-current | $J^\mu = (c\rho, \mathbf{J})$ | $\partial_\mu J^\mu = 0$ expresses charge conservation |

Because inner products are invariant, many problems are fastest in whichever frame makes them simplest. For example, a source with four-velocity $u$ emits light of frequency $\omega = -k\cdot u$. Evaluating that one invariant in the source's frame and in the observer's frame gives the Doppler formula in two lines.

## Relativistic Dynamics

### Momentum and energy

The spatial and time components of $p^\mu = m u^\mu$ are

$$\mathbf{p} = \gamma m \mathbf{v}, \qquad E = \gamma m c^2$$

The invariant $p \cdot p = -m^2c^2$ gives the **energy–momentum relation**

$$E^2 = (pc)^2 + (mc^2)^2$$

Special cases:

- **At rest** ($\mathbf{p} = 0$): $E = mc^2$, the rest energy.
- **Slow motion**: $E = \gamma mc^2 = mc^2 + \tfrac{1}{2}mv^2 + \tfrac{3}{8}mv^4/c^2 + \cdots$, so Newtonian kinetic energy is the first correction to rest energy.
- **Kinetic energy**: $K = (\gamma - 1)\,mc^2$.
- **Massless particles** ($m = 0$): $E = pc$ and $v = c$. Photons carry momentum $p = E/c = h/\lambda$.
- **Ultra-relativistic** ($E \gg mc^2$): $E \approx pc$; the velocity is $v/c = pc/E$.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 310" role="img" aria-label="Speed squared against kinetic energy: Newtonian line passes the speed of light, relativistic curve saturates">
  <path class="grid" d="M60.0 18V264"/>
  <text class="t2" x="60" y="282" text-anchor="middle">0</text>
  <path class="grid" d="M188.8 18V264"/>
  <text class="t2" x="189" y="282" text-anchor="middle">1</text>
  <path class="grid" d="M317.6 18V264"/>
  <text class="t2" x="318" y="282" text-anchor="middle">2</text>
  <path class="grid" d="M446.4 18V264"/>
  <text class="t2" x="446" y="282" text-anchor="middle">3</text>
  <path class="grid" d="M575.2 18V264"/>
  <text class="t2" x="575" y="282" text-anchor="middle">4</text>
  <path class="grid" d="M704.0 18V264"/>
  <text class="t2" x="704" y="282" text-anchor="middle">5</text>
  <path class="grid" d="M60 264.0H704"/>
  <text class="t2" x="52" y="268" text-anchor="end">0</text>
  <path class="grid" d="M60 182.0H704"/>
  <text class="t2" x="52" y="186" text-anchor="end">0.5</text>
  <path class="grid" d="M60 100.0H704"/>
  <text class="t2" x="52" y="104" text-anchor="end">1</text>
  <path class="grid" d="M60 18.0H704"/>
  <text class="t2" x="52" y="22" text-anchor="end">1.5</text>
  <path class="axis" d="M60 18V264H704"/>
  <text x="382" y="302" text-anchor="middle">kinetic energy K / mc²</text>
  <text transform="translate(16 141) rotate(-90)" text-anchor="middle">(v/c)²</text>
  <path class="s1" d="M60.0 264.0L65.4 251.0L70.8 239.6L76.2 229.3L81.6 220.2L87.1 212.0L92.5 204.6L97.9 197.9L103.3 191.9L108.7 186.3L114.1 181.3L119.5 176.7L124.9 172.5L130.4 168.6L135.8 165.0L141.2 161.7L146.6 158.6L152.0 155.8L157.4 153.2L162.8 150.7L168.2 148.4L173.6 146.3L179.1 144.3L184.5 142.4L189.9 140.7L195.3 139.0L200.7 137.5L206.1 136.0L211.5 134.6L216.9 133.3L222.4 132.1L227.8 130.9L233.2 129.8L238.6 128.8L244.0 127.8L249.4 126.9L254.8 126.0L260.2 125.1L265.6 124.3L271.1 123.6L276.5 122.8L281.9 122.1L287.3 121.5L292.7 120.8L298.1 120.2L303.5 119.6L308.9 119.1L314.4 118.5L319.8 118.0L325.2 117.5L330.6 117.1L336.0 116.6L341.4 116.2L346.8 115.7L352.2 115.3L357.6 115.0L363.1 114.6L368.5 114.2L373.9 113.9L379.3 113.5L384.7 113.2L390.1 112.9L395.5 112.6L400.9 112.3L406.4 112.1L411.8 111.8L417.2 111.5L422.6 111.3L428.0 111.0L433.4 110.8L438.8 110.6L444.2 110.3L449.6 110.1L455.1 109.9L460.5 109.7L465.9 109.5L471.3 109.3L476.7 109.1L482.1 109.0L487.5 108.8L492.9 108.6L498.4 108.5L503.8 108.3L509.2 108.1L514.6 108.0L520.0 107.8L525.4 107.7L530.8 107.6L536.2 107.4L541.6 107.3L547.1 107.2L552.5 107.0L557.9 106.9L563.3 106.8L568.7 106.7L574.1 106.6L579.5 106.5L584.9 106.4L590.4 106.3L595.8 106.2L601.2 106.1L606.6 106.0L612.0 105.9L617.4 105.8L622.8 105.7L628.2 105.6L633.6 105.5L639.1 105.4L644.5 105.3L649.9 105.3L655.3 105.2L660.7 105.1L666.1 105.0L671.5 105.0L676.9 104.9L682.4 104.8L687.8 104.8L693.2 104.7L698.6 104.6L704.0 104.6"/>
  <path class="s2 dash" d="M60.0 264.0L156.6 18.0"/>
  <path class="axis dash" d="M60.0 100.0L704.0 100.0"/>
  <text x="150" y="55">Newton: v² = 2K/m</text>
  <text class="t2" x="700" y="92" text-anchor="end">speed of light</text>
  <circle class="f1" cx="66.3" cy="249.1" r="5"/>
  <text class="t2" x="78" y="257">25 keV (old television tube): 0.30c</text>
  <circle class="f1" cx="188.8" cy="141.0" r="5"/>
  <text class="t2" x="201" y="155">511 keV: 0.87c</text>
  <circle class="f1" cx="575.2" cy="106.6" r="5"/>
  <text class="t2" x="587" y="121">2.04 MeV: 0.98c</text>
</svg>
<figcaption>Kinetic energy against speed, with three electron energies marked. Newton and Einstein agree near the origin and part company well before $K=mc^2$. Beyond that, extra work goes into energy and momentum and almost none into speed.</figcaption>
</figure>

Observers disagree on $E$ and $\mathbf{p}$ separately but agree on $m$, the invariant length of $p^\mu$. Modern usage reserves "mass" for this invariant; the older "relativistic mass" $\gamma m$ is just $E/c^2$ and is avoided because it does not correspond to the inertial response to force in all directions.

### Force

Newton's second law generalizes as $\mathbf{F} = d\mathbf{p}/dt$, or covariantly $f^\mu = dp^\mu/d\tau$ (the **four-force**). Because $\gamma$ depends on speed, force and acceleration are not parallel in general:

$$\mathbf{F}_\parallel = \gamma^3 m\, \mathbf{a}_\parallel, \qquad \mathbf{F}_\perp = \gamma\, m\, \mathbf{a}_\perp$$

It takes ever more force to increase speed near $c$, which is why particle accelerators add energy while the speed barely changes. A body with constant proper acceleration $\alpha$ follows **hyperbolic motion**, $x^2 - c^2t^2 = c^4/\alpha^2$, asymptotically approaching a light ray; its proper time grows only logarithmically with coordinate time.

### Mass–energy equivalence

The rest energy $mc^2$ is real energy. The mass of a composite system is the invariant mass of its total four-momentum and includes internal kinetic and binding energy:

$$M c^2 = \sqrt{E_{\text{tot}}^2 - (p_{\text{tot}}c)^2}$$

A hydrogen atom is lighter than a free proton plus electron by 13.6 eV/$c^2$; a helium-4 nucleus is lighter than two protons and two neutrons by about 28.3 MeV/$c^2$ (0.75% of its mass), which is the energy released in fusion. Most of the mass of ordinary matter is the energy of quarks and gluons confined in nucleons, not the rest mass of the quarks themselves.

**Example.** One gram of matter has rest energy

$$E = (10^{-3}\ \text{kg})\,(3.00 \times 10^{8}\ \text{m/s})^2 = 9.0 \times 10^{13}\ \text{J}$$

about 21 kilotons of TNT. Chemical reactions convert roughly $10^{-10}$ of the rest energy of the reactants, fission about $10^{-3}$, and hydrogen fusion about $7 \times 10^{-3}$.

### Collisions and thresholds

Four-momentum is conserved in every collision. The invariant $s = -(p_1 + p_2)^2 c^2$ (the squared centre-of-mass energy) determines what can be produced. A beam of energy $E$ striking a stationary target of mass $m$ has $\sqrt{s} \approx \sqrt{2 E\, mc^2}$ for $E \gg mc^2$, growing only as the square root of beam energy, whereas two colliding beams of energy $E$ give $\sqrt{s} = 2E$. This is why high-energy physics moved to colliders.

**Worked example: making antiprotons.** The cheapest way to make an antiproton from two protons is $p + p \to p + p + p + \bar p$, so $\sqrt{s}$ must reach $4mc^2$. For a proton of total energy $E$ on one at rest, $s = 2(mc^2)^2 + 2E\,mc^2$. Setting this to $16(mc^2)^2$ gives $E = 7mc^2$, or a kinetic energy of $6mc^2 = 5.6$ GeV, three times the $2mc^2$ of new mass. The rest is carried off as motion, because momentum must be conserved. Berkeley's Bevatron was designed for 6 GeV for this reason and found the antiproton in 1955.

## Electromagnetism

Maxwell's equations are already Lorentz-covariant; special relativity reveals their structure. The electric and magnetic fields are components of a single antisymmetric **field-strength tensor** $F^{\mu\nu} = \partial^\mu A^\nu - \partial^\nu A^\mu$ built from the four-potential $A^\mu = (\phi/c, \mathbf{A})$, and Maxwell's equations become

$$\partial_\mu F^{\mu\nu} = -\mu_0 J^\nu, \qquad \partial_{[\lambda} F_{\mu\nu]} = 0$$

(the sign of the first depends on the index convention for $F^{0i}$). Under a boost with velocity $\mathbf{v}$ the field components parallel to $\mathbf{v}$ are unchanged, and the perpendicular components mix:

$$\mathbf{E}'_\perp = \gamma\,(\mathbf{E} + \mathbf{v} \times \mathbf{B})_\perp, \qquad \mathbf{B}'_\perp = \gamma\left(\mathbf{B} - \frac{\mathbf{v} \times \mathbf{E}}{c^2}\right)_\perp$$

A purely electric field in one frame has a magnetic part in another; magnetism is, in this sense, the relativistic companion of electrostatics. The combinations $\lvert\mathbf{E}\rvert^2 - c^2\lvert\mathbf{B}\rvert^2$ and $\mathbf{E}\cdot\mathbf{B}$ are Lorentz invariants.

## Experimental Tests

Special relativity is among the most precisely tested theories in physics, and every particle accelerator is designed with it.

| Test | What it checks | Result |
|---|---|---|
| Michelson–Morley (1887) and modern cavity versions | Isotropy of $c$ | Modern optical-resonator experiments find no anisotropy at the $\sim 10^{-18}$ level |
| Kennedy–Thorndike (1932) and successors | Independence of $c$ from the lab's velocity | Null; improved by many orders of magnitude in modern cryogenic-resonator versions |
| Ives–Stilwell (1938); storage-ring spectroscopy (GSI, 2014) | Time-dilation factor via Doppler shifts | Agrees with $\gamma$ to 2.3 parts in $10^9$ for lithium ions at $0.338c$ |
| Cosmic-ray muons (Rossi–Hall, 1941) | Time dilation | Muons from ~15 km altitude reach the ground despite a 2.2 µs lifetime |
| CERN muon storage ring (1977) | Time dilation at $\gamma \approx 29.3$ | Lifetime dilated from 2.2 µs to about 64 µs, as predicted, to ~0.1% |
| Hafele–Keating (1971) | Combined kinematic and gravitational clock shifts | Agreement with predictions for flights east and west |
| Optical atomic clocks (NIST, 2010) | Time dilation at everyday speeds | Detected at relative speeds below 10 m/s |
| Particle accelerators | $E^2 = (pc)^2 + (mc^2)^2$, speed limit $c$ | Electrons at LEP reached $\gamma \sim 2 \times 10^5$ without exceeding $c$ |
| Gamma-ray bursts, GW170817 | Energy-independence of $c$; speed of gravity | No dispersion found at Planck-scale sensitivity; gravitational waves travel at $c$ to $\sim 10^{-15}$ |

Searches for small violations of Lorentz invariance, parametrized in the Standard-Model Extension, continue across atomic, nuclear, particle, and astrophysical systems; all results to date are null. Why such violations are expected in some quantum-gravity models is discussed in [Toward Quantum Gravity](quantum-gravity.html#experimental-situation).

## Summary of Key Formulas

| Quantity | Formula |
|---|---|
| Lorentz factor | $\gamma = 1/\sqrt{1 - v^2/c^2}$ |
| Interval | $\Delta s^2 = -c^2\Delta t^2 + \Delta x^2 + \Delta y^2 + \Delta z^2$ |
| Boost | $ct' = \gamma(ct - \beta x)$, $x' = \gamma(x - \beta ct)$ |
| Time dilation | $\Delta t = \gamma\,\Delta\tau$ |
| Length contraction | $L = L_0/\gamma$ |
| Simultaneity offset | $\Delta t' = vL_0/c^2$ |
| Velocity addition | $u = (v + w)/(1 + vw/c^2)$ |
| Longitudinal Doppler | $f_{\text{obs}} = f_s\sqrt{(1+\beta)/(1-\beta)}$ (approaching) |
| Energy, momentum | $E = \gamma mc^2$, $\mathbf{p} = \gamma m\mathbf{v}$, $E^2 = (pc)^2 + (mc^2)^2$ |
| Kinetic energy | $K = (\gamma - 1)mc^2$ |

## See also

- [General Relativity](general-relativity.html): what changes when gravity is included.
- [Tensor Formalism](tensor-formalism.html): the index notation used here, extended to curved spacetime.
- [Radiation & Relativity](../electromagnetism/radiation.html): moving charges, synchrotron light and the covariant Maxwell equations.
- [Quantum Field Theory](../quantum-field-theory.html): special relativity combined with quantum mechanics.
- [Nuclear & Particle Physics](../nuclear-and-particle/): where relativistic kinematics is used every day.
