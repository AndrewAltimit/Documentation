---
layout: docs
title: "Classical Mechanics: Newtonian Mechanics & Conservation Laws"
description: "Forces, energy, momentum and angular momentum, and how together they solve projectiles, collisions, rockets and orbits."
permalink: /docs/physics/classical-mechanics/newtonian.html
---

**Newtonian mechanics** says that forces change momentum, and that everything else follows by integration. In practice the integration is often avoidable. Energy, momentum and angular momentum stay fixed in well-defined circumstances, and knowing which one is fixed usually answers the question. This page sets out the laws, then the conservation laws, and ends with the problem that needs all of them: the orbit of two bodies under gravity.

## Newton's Laws of Motion

Newton published the three laws in the [*Principia*](https://www.gutenberg.org/ebooks/28233) (1687). In modern notation, with $\vec{p} = m\vec{v}$ the linear momentum:

| Law | Statement | Equation |
|-----|-----------|----------|
| First (inertia) | A body not acted on by a net force moves with constant velocity. | $\sum\vec{F} = 0 \;\Rightarrow\; \vec{v} = \text{const}$ |
| Second | The rate of change of momentum equals the net force. | $\vec{F} = \dfrac{d\vec{p}}{dt} = m\vec{a}$ (constant $m$) |
| Third (action-reaction) | Forces between two bodies are equal in magnitude and opposite in direction. | $\vec{F}_{12} = -\vec{F}_{21}$ |

**First law.** The first law is not merely the special case $\vec{F} = 0$ of the second. It asserts that **inertial reference frames** exist: frames in which free bodies move uniformly. The second law holds only in such frames. Any frame moving at constant velocity relative to an inertial frame is also inertial (Galilean relativity), so there is no experiment that detects absolute uniform motion.

**Second law.** Newton's own formulation says the "change of motion" is proportional to the impressed force, where "motion" means what is now called momentum. The momentum form $\vec{F} = d\vec{p}/dt$ is the general one. The form $m\vec{a}$ assumes constant mass. For variable-mass systems such as rockets, the law must be applied to a closed system that includes the expelled mass (see [the rocket equation](#rocket-propulsion)).

**Third law.** The *weak* form (equal and opposite) is what makes total linear momentum conserved. The *strong* form additionally requires the forces to act along the line joining the two bodies, which is needed for conservation of angular momentum. Contact forces and gravity satisfy both. Magnetic forces between moving charges violate the third law as stated; momentum is still conserved once the momentum carried by the electromagnetic field is included.

### Non-Inertial Frames and Fictitious Forces

In a frame that rotates with angular velocity $\vec{\omega}$ and whose origin accelerates at $\vec{A}_0$, Newton's second law acquires extra terms. For position $\vec{r}$ and velocity $\vec{v}$ measured in the rotating frame:

$$
m\vec{a} = \vec{F} - m\vec{A}_0 - 2m\,\vec{\omega}\times\vec{v} - m\,\vec{\omega}\times(\vec{\omega}\times\vec{r}) - m\,\dot{\vec{\omega}}\times\vec{r}.
$$

| Term | Name | Examples |
|------|------|----------|
| $-m\vec{A}_0$ | Translational (inertial) force | Being pushed back into a seat when a car accelerates |
| $-2m\,\vec{\omega}\times\vec{v}$ | Coriolis force | Rotation of cyclones; deflection of long-range projectiles; Foucault pendulum |
| $-m\,\vec{\omega}\times(\vec{\omega}\times\vec{r})$ | Centrifugal force | Earth's equatorial bulge; apparent gravity is smaller at the equator |
| $-m\,\dot{\vec{\omega}}\times\vec{r}$ | Euler force | Felt on a merry-go-round that is speeding up |

These are not interactions. They have no source and no reaction partner, and they vanish when the same motion is described from an inertial frame.

<figure class="fig">
<svg viewBox="0 0 720 310" role="img" aria-label="A puck crossing a rotating disc moves in a straight line seen from the ground and along a curve seen from the disc">
  <circle class="box" cx="180" cy="170" r="120"/>
  <text x="180" y="28" class="th" text-anchor="middle">Seen from the ground</text>
  <path class="s1" d="M60 170L300 170"/>
  <circle class="f1" cx="60" cy="170" r="5"/>
  <circle class="f1" cx="120" cy="170" r="5"/>
  <circle class="f1" cx="180" cy="170" r="5"/>
  <circle class="f1" cx="240" cy="170" r="5"/>
  <circle class="f1" cx="300" cy="170" r="5"/>
  <circle class="head" cx="180" cy="170" r="2.5"/>
  <path class="edge" d="M305.9 215.9L308.5 208.1L310.6 200L312.2 191.9L313.3 183.6L313.9 175.3L314 167L313.8 162.8L313.1 154.6L311.9 146.3L311.1 142.2L309.1 134.2L306.6 126.2L305.2 122.3L302 114.6L298.4 107.2L294.2 100"/>
  <path class="head" d="M288.2 92L301.2 103L289.2 104Z"/>
  <text x="322" y="174" class="ti">Ω</text>
  <text x="128" y="158" class="t2" text-anchor="middle">straight, no force</text>
  <circle class="box" cx="540" cy="170" r="120"/>
  <text x="540" y="28" class="th" text-anchor="middle">Seen by someone riding the disc</text>
  <path class="s1" d="M420 170L427.4 163.2L435.2 157.4L443.2 152.4L451.4 148.3L459.8 145.2L468.1 142.9L476.4 141.6L484.7 141.2L492.7 141.6L500.4 142.9L507.8 145L512.5 146.8L517 149L523.3 152.8L529 157.3L534.2 162.4L537.2 166.1L540 170L542.4 174.1L544.5 178.5L547 185.3L548.7 192.4L549.5 199.7L549.6 204.7L549.3 209.7L548.2 217.3L546.1 224.9L543.2 232.3L539.4 239.6L534.7 246.6L529.2 253.3L522.8 259.6L515.7 265.4L507.9 270.6L499.3 275.2L490.1 279.1"/>
  <circle class="f1" cx="420" cy="170" r="5"/>
  <circle class="f1" cx="487.3" cy="141.2" r="5"/>
  <circle class="f1" cx="540" cy="170" r="5"/>
  <circle class="f1" cx="544.2" cy="229.8" r="5"/>
  <circle class="f1" cx="490.1" cy="279.1" r="5"/>
  <circle class="head" cx="540" cy="170" r="2.5"/>
  <path class="edge" d="M544.2 229.8L528.9 266.8"/>
  <path class="head" d="M525.9 274.2L533 267.2L525.8 264.2Z"/>
  <path class="s2" d="M544.2 229.8L509.1 215.3"/>
  <path class="f2" d="M501.7 212.2L508.8 219.4L511.7 212.2Z"/>
  <text x="495.7" y="215.2" class="t2" text-anchor="end">Coriolis</text>
  <text x="517.9" y="276.2" class="ti" text-anchor="end">v</text>
</svg>
<figcaption>A frictionless puck crosses a disc that turns one radian while the puck covers one radius. Dots mark equal times. Nothing pushes the puck. To explain the curve, the rider must add two fictitious forces: the centrifugal force outward and the Coriolis force at right angles to the measured velocity.</figcaption>
</figure>

**How big is it on Earth?** With $\Omega = 7.29\times10^{-5}\ \text{rad/s}$, a train at $50\ \text{m/s}$ at latitude $45^\circ$ feels a sideways acceleration of $2\Omega v\sin\lambda \approx 5\times10^{-3}\ \text{m/s}^2$, about $g/1900$. That is negligible for the train. Air moving for days instead of minutes has time to respond, so the same term steers cyclones. A Foucault pendulum accumulates the effect: its plane of swing turns at $\Omega\sin\lambda$, once per sidereal day at the poles, once in about 32 hours in Paris, and not at all at the equator.

## Kinematics

Kinematics describes motion without reference to its causes. For a particle at position $\vec{r}(t)$:

$$
\vec{v} = \frac{d\vec{r}}{dt}, \qquad \vec{a} = \frac{d\vec{v}}{dt} = \frac{d^2\vec{r}}{dt^2}.
$$

### Constant Acceleration

Integrating $\vec{a} = \text{const}$ gives the standard results (written here in one dimension):

| Equation | Missing variable |
|----------|------------------|
| $v = v_0 + at$ | $x$ |
| $x = x_0 + v_0 t + \tfrac{1}{2}at^2$ | $v$ |
| $v^2 = v_0^2 + 2a(x - x_0)$ | $t$ |
| $x = x_0 + \tfrac{1}{2}(v_0 + v)\,t$ | $a$ |

### Projectile Motion

Without air resistance, a projectile launched at speed $v_0$ and angle $\theta$ above the horizontal moves uniformly in $x$ and with constant acceleration $-g$ in $y$:

$$
x = v_0\cos\theta\; t, \qquad y = v_0\sin\theta\; t - \tfrac{1}{2}gt^2.
$$

Eliminating $t$ shows the trajectory is a parabola. Over level ground the range and maximum height are

$$
R = \frac{v_0^2\sin 2\theta}{g}, \qquad H = \frac{v_0^2\sin^2\theta}{2g}.
$$

The range is greatest at $\theta = 45^\circ$, and complementary angles give equal ranges.

### Air Resistance

Real projectiles experience drag opposing their velocity. Two limiting forms apply depending on the Reynolds number $Re = \rho v D/\eta$ (with $\eta$ the fluid's viscosity):

| Regime | Drag force | Terminal speed | Applies to |
|--------|------------|----------------|------------|
| Linear (Stokes), $Re \lesssim 1$ | $\vec{F} = -b\vec{v}$, with $b = 6\pi\eta R$ for a sphere | $v_t = mg/b$ | Dust, droplets, microorganisms |
| Quadratic, $10^3 \lesssim Re \lesssim 10^5$ | $\vec{F} = -\tfrac{1}{2}\rho C_d A\,v\,\vec{v}$ | $v_t = \sqrt{2mg/(\rho C_d A)}$ | Balls, skydivers, vehicles |

Linear drag gives an exponential approach to terminal velocity and an analytic trajectory. Quadratic drag couples the $x$ and $y$ motion and generally requires numerical integration. [Fluid Mechanics](../fluid-mechanics.html) explains where drag comes from.

<figure class="fig">
<svg viewBox="0 0 720 360" role="img" aria-label="Computed trajectories of a baseball at 45 metres per second with quadratic drag at three launch angles, compared with the vacuum parabola">
  <path class="grid" d="M52 34L52 308"/>
  <text x="52" y="326" class="t2" text-anchor="middle">0</text>
  <path class="grid" d="M200.8 34L200.8 308"/>
  <text x="200.8" y="326" class="t2" text-anchor="middle">50</text>
  <path class="grid" d="M349.7 34L349.7 308"/>
  <text x="349.7" y="326" class="t2" text-anchor="middle">100</text>
  <path class="grid" d="M498.5 34L498.5 308"/>
  <text x="498.5" y="326" class="t2" text-anchor="middle">150</text>
  <path class="grid" d="M647.3 34L647.3 308"/>
  <text x="647.3" y="326" class="t2" text-anchor="middle">200</text>
  <path class="grid" d="M52 308L692 308"/>
  <text x="45" y="312" class="t2" text-anchor="end">0</text>
  <path class="grid" d="M52 248.4L692 248.4"/>
  <text x="45" y="252.4" class="t2" text-anchor="end">20</text>
  <path class="grid" d="M52 188.9L692 188.9"/>
  <text x="45" y="192.9" class="t2" text-anchor="end">40</text>
  <path class="grid" d="M52 129.3L692 129.3"/>
  <text x="45" y="133.3" class="t2" text-anchor="end">60</text>
  <path class="grid" d="M52 69.7L692 69.7"/>
  <text x="45" y="73.7" class="t2" text-anchor="end">80</text>
  <path class="axis" d="M52 308L692 308"/>
  <path class="axis" d="M52 34L52 308"/>
  <text x="372" y="345" class="t2" text-anchor="middle">distance (m)</text>
  <text x="48" y="25" class="t2">height (m)</text>
  <path class="edge dash" d="M52 308L70.6 289.9L89.2 273L107.9 257.2L126.5 242.5L145.1 229L163.7 216.5L182.3 205.3L201 195.1L219.6 186.1L238.2 178.2L256.8 171.4L269.2 167.5L275.4 165.7L287.9 162.6L294.1 161.2L306.5 158.8L312.7 157.8L325.1 156.2L331.3 155.6L343.7 154.7L356.1 154.3L368.5 154.4L374.7 154.7L381 155.1L393.4 156.2L399.6 157L412 158.8L424.4 161.2L430.6 162.6L443 165.7L449.2 167.5L467.9 173.5L486.5 180.7L498.9 186.1L511.3 192L529.9 201.7L548.5 212.7L567.2 224.7L585.8 237.9L604.4 252.2L623 267.6L641.6 284.2L654.1 295.8L666.5 308"/>
  <text x="498.5" y="165">45°, vacuum</text>
  <path class="s2" d="M52 308L62.6 290L72.7 273.5L82.5 258.4L93.8 242L102.8 229.6L113.4 216.2L123.5 204.3L133.4 193.9L142.9 184.9L152.3 177.1L161.4 170.7L170.3 165.5L174.6 163.3L179 161.4L183.3 159.9L187.5 158.6L191.7 157.6L195.9 156.8L200.1 156.4L204.2 156.2L208.2 156.4L212.3 156.7L216.3 157.4L221.6 158.7L225.5 160L229.4 161.5L233.3 163.3L238.3 166.1L245.9 171.1L249.6 174L254.5 178.3L261.7 185.4L269.9 195L276.7 204.1L284.5 215.9L292.1 228.7L299.4 242.7L306.5 257.6L313.4 273.6L320 290.4L326.3 308"/>
  <text x="204.2" y="148.2" text-anchor="middle">60° with drag</text>
  <path class="s1" d="M52 308L64.4 297.8L78.9 286.5L90.5 277.9L104 268.5L114.9 261.4L127.6 253.6L139.9 246.8L151.9 240.7L163.6 235.5L175 231L186 227.3L196.9 224.2L207.5 221.9L217.8 220.3L227.9 219.3L237.9 219L247.6 219.3L257.1 220.3L266.5 221.9L277.1 224.5L286.1 227.3L296.3 231.4L304.9 235.5L314.7 241L322.9 246.3L332.3 253.1L341.5 260.6L350.4 268.9L359.1 277.7L367.6 287.2L375.8 297.3L383.9 308"/>
  <text x="237.9" y="211" text-anchor="middle">40°</text>
  <path class="s3" d="M52 308L71 301.4L90.9 295.3L108.4 290.7L126.8 286.5L144.4 283.4L161.5 281.2L178 279.8L186 279.5L195.2 279.3L210.5 279.8L218.1 280.3L226.7 281.1L242.2 283.4L257.3 286.5L272 290.6L286.1 295.4L299.9 301L307.1 304.4L314.2 308"/>
  <text x="195.2" y="271.3" text-anchor="middle">20°</text>
</svg>
<figcaption>A baseball launched at 45 m/s. Quadratic drag (<i>C<sub>d</sub></i> = 0.35, terminal speed 40 m/s) cuts the range from 206 m to about 111 m, moves the best angle down to about 40°, and makes the descent steeper than the climb.</figcaption>
</figure>

## Work and Energy

### Work and the Work-Energy Theorem

The work done by a force along a path $C$ is

$$
W = \int_C \vec{F}\cdot d\vec{r},
$$

which reduces to $W = Fd\cos\theta$ for a constant force and straight displacement. Integrating Newton's second law along the path gives the **work-energy theorem**: the net work on a particle equals its change in kinetic energy,

$$
W_{\text{net}} = \Delta K = \tfrac{1}{2}mv_f^2 - \tfrac{1}{2}mv_i^2.
$$

**Power** is the rate of doing work, $P = dW/dt = \vec{F}\cdot\vec{v}$.

### Conservative Forces and Potential Energy

A force is **conservative** if the work it does between two points is independent of the path. The following are equivalent (on a simply connected region):

- the work around every closed path is zero;
- $\nabla\times\vec{F} = 0$;
- $\vec{F} = -\nabla U$ for some potential energy $U(\vec{r})$.

| Force | Potential energy $U$ |
|-------|----------------------|
| Uniform gravity near the surface | $mgh$ |
| Ideal spring (Hooke's law) | $\tfrac{1}{2}kx^2$ |
| Newtonian gravity between point masses | $-Gm_1m_2/r$ |
| Coulomb force between charges | $q_1q_2/(4\pi\varepsilon_0 r)$ |

Friction and drag are non-conservative: the work they do depends on the path and is converted into heat.

For one-dimensional motion in a potential $U(x)$, energy conservation alone determines where motion is possible. The particle moves only where $U(x) \le E$; points where $U(x) = E$ are **turning points**. Minima of $U$ are stable equilibria and maxima are unstable. This energy diagram turns a differential equation into a picture, and it returns for the Kepler problem [below](#the-effective-potential).

## Conservation Laws

Conservation laws give quantities that stay fixed throughout the motion, so they answer many questions without solving the equations of motion. Each corresponds to a symmetry of the laws of physics, a correspondence made precise by [Noether's theorem](lagrangian-hamiltonian.html#noethers-theorem).

| Conserved quantity | Condition | Underlying symmetry |
|--------------------|-----------|---------------------|
| Mechanical energy $K + U$ | Only conservative forces do work | Time translation |
| Linear momentum $\vec{P} = \sum_i m_i\vec{v}_i$ | Zero net external force | Spatial translation |
| Angular momentum $\vec{L} = \sum_i \vec{r}_i\times\vec{p}_i$ | Zero net external torque | Rotation |

### Energy

When only conservative forces do work, $E = K + U$ is constant:

$$
K_i + U_i = K_f + U_f.
$$

When non-conservative forces act, $\Delta(K + U) = W_{\text{nc}}$. Total energy, including thermal energy, is still conserved; mechanical energy is not.

### Linear Momentum and the Center of Mass

For a system of particles, internal forces cancel in pairs by the third law, so

$$
\frac{d\vec{P}}{dt} = \vec{F}_{\text{ext}}, \qquad M\ddot{\vec{R}}_{\text{cm}} = \vec{F}_{\text{ext}}, \qquad \vec{R}_{\text{cm}} = \frac{1}{M}\sum_i m_i\vec{r}_i.
$$

The center of mass moves as if all the mass were concentrated there and all external forces acted on it. With no external force, $\vec{P}$ is conserved.

### Collisions

Momentum is conserved in every collision between isolated bodies; kinetic energy may or may not be. The **coefficient of restitution** $e = -(v_2' - v_1')/(v_2 - v_1)$ measures the ratio of separation to approach speed.

| Type | Kinetic energy | $e$ |
|------|----------------|-----|
| Elastic | Conserved | 1 |
| Inelastic | Partly converted to heat, sound, deformation | $0 < e < 1$ |
| Perfectly inelastic (bodies stick) | Maximum loss consistent with momentum conservation | 0 |

For a one-dimensional elastic collision, solving the momentum and energy equations together gives

$$
v_1' = \frac{(m_1 - m_2)\,v_1 + 2m_2 v_2}{m_1 + m_2}, \qquad v_2' = \frac{(m_2 - m_1)\,v_2 + 2m_1 v_1}{m_1 + m_2}.
$$

Equal masses exchange velocities. A light body bouncing off a heavy stationary one reverses its velocity. In the center-of-mass frame, an elastic collision only rotates the velocities, which is why particle physicists analyze collisions in that frame.

**Example: what a moderator does.** A neutron ($m_1 = 1$) hits a nucleus of mass $A$ at rest, head on and elastically. The formula gives it a fraction $\left(\frac{A-1}{A+1}\right)^2$ of its original kinetic energy. For hydrogen ($A = 1$) that is zero, for carbon ($A = 12$) it is 72%, and for uranium ($A = 238$) it is 98%. Reactors therefore slow neutrons with light nuclei such as water or graphite. Heavy nuclei barely slow them at all.

### Rocket Propulsion

A rocket ejecting exhaust at speed $v_e$ relative to itself, with no external force, gains velocity according to the **Tsiolkovsky rocket equation**:

$$
\Delta v = v_e \ln\frac{m_0}{m_f},
$$

where $m_0$ and $m_f$ are the initial and final masses. The logarithm is unforgiving.

**Example: why rockets have stages.** Reaching low orbit takes about $9.4\ \text{km/s}$ of $\Delta v$, including losses to gravity and drag. Take $v_e = 3.5\ \text{km/s}$ and suppose tanks and engines make up 8% of each stage.

- *One stage.* The mass ratio is $e^{9.4/3.5} = 14.7$, so propellant is 93.2% of the launch mass. The structure to hold it is $0.932\times\frac{0.08}{0.92} = 8.1\%$. The total is 101.3%, so it cannot be built.
- *Two stages, $4.7\ \text{km/s}$ each.* The ratio per stage is 3.83: 73.9% propellant, 6.4% structure, and 19.7% left over. The second stage is what the first carries, so the payload is $0.197^2 = 3.9\%$ of launch mass.

### Angular Momentum

The angular momentum of a particle about an origin is $\vec{L} = \vec{r}\times\vec{p}$, and the torque is $\vec{\tau} = \vec{r}\times\vec{F}$. Differentiating gives the rotational form of the second law:

$$
\frac{d\vec{L}}{dt} = \vec{\tau}.
$$

For a system of particles whose internal forces obey the strong third law, internal torques cancel and $d\vec{L}_{\text{total}}/dt = \vec{\tau}_{\text{ext}}$. A **central force**, directed along $\vec{r}$, exerts no torque about the force center, so $\vec{L}$ is conserved. The motion is therefore confined to a plane, and the radius vector sweeps equal areas in equal times (Kepler's second law), since $dA/dt = L/2m$.

A figure skater pulling in her arms feels almost no external torque about the spin axis, so $L = I\omega$ is constant and decreasing $I$ raises $\omega$. Her kinetic energy $L^2/2I$ rises too. The extra energy comes from the work her muscles do pulling her arms inward.

## Rotation About a Fixed Axis

Rotation about a fixed axis follows the same mathematical pattern as one-dimensional translation:

| Translation | Rotation about a fixed axis | Relation |
|-------------|-----------------------------|----------|
| Position $x$ | Angle $\theta$ | $s = r\theta$ (arc length) |
| Velocity $v = \dot{x}$ | Angular velocity $\omega = \dot\theta$ | $v = r\omega$ |
| Acceleration $a = \dot{v}$ | Angular acceleration $\alpha = \dot\omega$ | $a_t = r\alpha$ |
| Mass $m$ | Moment of inertia $I = \sum_i m_i r_{\perp,i}^2$ | |
| Force $F$ | Torque $\tau = rF\sin\phi$ | |
| $F = ma$ | $\tau = I\alpha$ | |
| Momentum $p = mv$ | Angular momentum $L = I\omega$ | |
| Kinetic energy $\tfrac{1}{2}mv^2$ | Rotational kinetic energy $\tfrac{1}{2}I\omega^2$ | |
| Power $Fv$ | Power $\tau\omega$ | |

Moments of inertia of common uniform bodies of mass $M$, about an axis through the center of mass:

| Body | Axis | $I$ |
|------|------|-----|
| Thin ring or hoop, radius $R$ | Symmetry axis | $MR^2$ |
| Solid cylinder or disk, radius $R$ | Symmetry axis | $\tfrac{1}{2}MR^2$ |
| Solid sphere, radius $R$ | Any diameter | $\tfrac{2}{5}MR^2$ |
| Thin spherical shell, radius $R$ | Any diameter | $\tfrac{2}{3}MR^2$ |
| Thin rod, length $\ell$ | Perpendicular, through center | $\tfrac{1}{12}M\ell^2$ |

The **parallel-axis theorem** gives the moment about any parallel axis a distance $d$ away: $I = I_{\text{cm}} + Md^2$. A thin rod about one end therefore has $I = \tfrac{1}{12}M\ell^2 + M(\ell/2)^2 = \tfrac{1}{3}M\ell^2$.

The scalar relation $L = I\omega$ holds only for rotation about a fixed axis, or about a principal axis of a free body. In general $\vec{L}$ and $\vec{\omega}$ are not parallel and $I$ becomes a tensor; see [Rigid Body Dynamics](rigid-body-dynamics.html).

## Gravitation and the Kepler Problem

### Universal Gravitation

Newton's law of universal gravitation states that every pair of point masses attracts along the line joining them with a force

$$
\vec{F}_{12} = -\frac{Gm_1m_2}{r^2}\,\hat{r}_{12},
$$

where $\hat{r}_{12}$ points from body 2 to body 1. The CODATA 2022 recommended value of the gravitational constant is $G = 6.674\,30(15)\times10^{-11}\ \text{m}^3\,\text{kg}^{-1}\,\text{s}^{-2}$, a relative uncertainty of $2.2\times10^{-5}$. $G$ is among the least precisely known fundamental constants. Gravity between laboratory masses is extremely weak, and careful measurements disagree by more than their stated uncertainties. In 2026 NIST published a [ten-year repeat](https://www.nist.gov/publications/redetermination-gravitational-constant-bipm-torsion-balance-nist) of an earlier BIPM experiment with the same torsion balance; the result came out about 0.03% lower than the original, and the discrepancy is unexplained. Orbital mechanics avoids the problem by using products such as Earth's $GM$, which spacecraft tracking gives to about two parts in $10^9$.

**Shell theorem.** A spherically symmetric body attracts external masses as if all its mass were at its center, and a spherical shell exerts no net force on a mass inside it. This justifies treating planets and stars as point masses.

### Circular Orbits

For a small mass in a circular orbit of radius $r$ around a mass $M$, gravity supplies the centripetal force $mv^2/r = GMm/r^2$:

$$
v = \sqrt{\frac{GM}{r}}, \qquad T = 2\pi\sqrt{\frac{r^3}{GM}}.
$$

The escape speed from radius $r$ is $\sqrt{2}$ times the circular speed, $v_{\text{esc}} = \sqrt{2GM/r}$, about $11.2\ \text{km/s}$ from Earth's surface.

### The Effective Potential

A two-body problem with masses $m_1$ and $m_2$ reduces to the motion of a single particle of **reduced mass** $\mu = m_1m_2/(m_1 + m_2)$ in the potential $U(r) = -k/r$, where $k = Gm_1m_2$ and $r$ is the separation. Because the force is central, the angular momentum $L = \mu r^2\dot{\phi}$ is conserved. Substituting $\dot\phi = L/(\mu r^2)$ into the energy reduces the problem to one radial dimension:

$$
E = \tfrac{1}{2}\mu\dot{r}^2 + V_{\text{eff}}(r), \qquad V_{\text{eff}}(r) = -\frac{k}{r} + \frac{L^2}{2\mu r^2}.
$$

The second term is the **centrifugal barrier**. It dominates at small $r$ and prevents a body with nonzero angular momentum from reaching the center.

<figure class="fig">
<svg viewBox="0 0 720 390" role="img" aria-label="Effective potential for the Kepler problem with energy levels for circular, elliptical, parabolic and hyperbolic orbits">
  <text x="56" y="352" class="t2" text-anchor="middle">0</text>
  <text x="136" y="352" class="t2" text-anchor="middle">1</text>
  <text x="216" y="352" class="t2" text-anchor="middle">2</text>
  <text x="376" y="352" class="t2" text-anchor="middle">4</text>
  <text x="536" y="352" class="t2" text-anchor="middle">6</text>
  <text x="696" y="352" class="t2" text-anchor="middle">8</text>
  <text x="49" y="305.9" class="t2" text-anchor="end">−0.5</text>
  <text x="49" y="171.9" class="t2" text-anchor="end">0</text>
  <text x="49" y="38" class="t2" text-anchor="end">0.5</text>
  <path class="axis" d="M56 334L696 334"/>
  <path class="axis" d="M56 34L56 334"/>
  <text x="376" y="371" class="t2" text-anchor="middle">separation r  (units of L²/μk)</text>
  <text x="52" y="25" class="t2">energy  (units of μk²/L²)</text>
  <path class="grid" d="M56 167.9L696 167.9"/>
  <path class="edge dash" d="M136.8 36.6L139.6 45.3L142.4 53.2L145.2 60.3L148 66.7L153.7 78.1L159.3 87.6L164.9 95.7L170.5 102.6L173.3 105.7L179 111.2L184.6 116.1L193 122.3L201.4 127.4L209.9 131.7L218.3 135.4L229.5 139.5L240.8 142.8L252 145.6L266.1 148.5L280.1 150.9L294.2 152.8L311 154.7L327.9 156.3L347.6 157.8L370 159.2L392.5 160.4L445.9 162.3L513.3 163.8L594.8 165L696 165.8"/>
  <path class="edge dash" d="M185.6 333.3L190.7 327L198.4 318.4L206.1 310.7L213.8 303.7L221.5 297.4L231.8 289.8L239.5 284.7L249.7 278.5L260 273L270.2 268L280.5 263.4L293.3 258.2L306.1 253.6L319 249.4L331.8 245.6L344.6 242.2L360 238.4L375.4 235L390.8 231.9L408.7 228.7L426.7 225.7L444.6 223.1L465.2 220.3L485.7 217.8L508.8 215.3L531.9 213L580.6 208.8L634.4 205L696 201.4"/>
  <path class="s1" d="M89.9 54.2L93 120.3L96 168.3L98.1 192.9L100.1 213.2L102.1 229.8L104.2 243.5L106.2 254.8L109.3 268.2L112.3 278.3L115.4 285.8L118.5 291.3L120.5 294.1L122.6 296.4L124.6 298.2L126.6 299.5L128.7 300.5L131.7 301.4L135.8 301.9L140.9 301.4L146 300.2L152.1 298.1L162.3 293.6L193 278.7L212.3 269.9L222.5 265.7L233.8 261.3L244 257.7L255.2 253.9L276.6 247.4L299.1 241.6L323.6 236L349.1 231.1L380.7 225.8L415.4 220.9L452.1 216.6L492.9 212.5L537.8 208.7L585.8 205.3L638.9 202.2L696 199.3"/>
  <text x="168" y="66.1" class="t2">centrifugal barrier  L²/2μr²</text>
  <text x="216" y="313.9" class="t2">gravity  −k/r</text>
  <circle class="f2" cx="136" cy="301.9" r="5"/>
  <text x="136" y="319.9" text-anchor="middle">circle</text>
  <path class="s2" d="M102.9 234.9L329.1 234.9"/>
  <circle class="f2" cx="102.9" cy="234.9" r="4"/>
  <circle class="f2" cx="329.1" cy="234.9" r="4"/>
  <text x="336" y="268.4">ellipse: bounces between perihelion and aphelion</text>
  <path class="s2" d="M92.6 114.4L696 114.4"/>
  <circle class="f2" cx="92.6" cy="114.4" r="4"/>
  <text x="328" y="105.4">hyperbola: one turning point, then escape</text>
  <text x="692" y="160.9" class="t2" text-anchor="end">E = 0: parabola</text>
</svg>
<figcaption>The effective potential (solid) is gravity plus the centrifugal barrier (dashed). A horizontal line at the total energy shows the range of separations the bodies can reach, and so the kind of orbit.</figcaption>
</figure>

| Energy | Radial motion | Orbit | Eccentricity |
|--------|---------------|-------|--------------|
| $E = V_{\text{eff,min}} = -\mu k^2/(2L^2)$ | $r$ constant | Circle | $e = 0$ |
| $V_{\text{eff,min}} < E < 0$ | Between two turning points | Ellipse | $0 < e < 1$ |
| $E = 0$ | One turning point; reaches infinity with zero speed | Parabola | $e = 1$ |
| $E > 0$ | One turning point; escapes | Hyperbola | $e > 1$ |

{% include lab.html id="orbits" title="Two-body orbits" caption="Drag the arrow to change the launch velocity. The plot on the right shows the same motion as a ball sliding along the effective potential at fixed energy. Launch at 1.41 times the circular speed and the orbit no longer closes. Launch radially and the barrier disappears. Then add a small inverse-cube force: energy and angular momentum are still conserved, but the ellipse precesses." %}

### Orbit Equation and Kepler's Laws

Solving the radial equation for $r(\phi)$ (most easily with the substitution $u = 1/r$) gives a conic section with the force center at one focus:

$$
r(\phi) = \frac{p}{1 + e\cos\phi}, \qquad p = \frac{L^2}{\mu k}, \qquad e = \sqrt{1 + \frac{2EL^2}{\mu k^2}}.
$$

This reproduces all three of Kepler's empirical laws:

1. Bound orbits are ellipses with the Sun at one focus.
2. The line from the Sun to a planet sweeps equal areas in equal times (angular momentum conservation).
3. The square of the period is proportional to the cube of the semi-major axis $a$: $T^2 = 4\pi^2 a^3 / [G(m_1 + m_2)]$.

For a small body orbiting a large mass $M$, energy conservation gives the speed at any point on the orbit, the **vis-viva equation**:

$$
v^2 = GM\left(\frac{2}{r} - \frac{1}{a}\right).
$$

### Worked Example: Transfer to Geostationary Orbit

The cheapest two-burn route between two well-separated circular orbits is usually the **Hohmann transfer**: half an ellipse that touches both. Take a low orbit at $r_1 = 6778\ \text{km}$ and a geostationary one at $r_2 = 42\,164\ \text{km}$, with Earth's $GM = 398\,600\ \text{km}^3/\text{s}^2$. The transfer ellipse has $a = (r_1 + r_2)/2 = 24\,471\ \text{km}$, and vis-viva supplies every speed in the figure.

<figure class="fig">
<svg viewBox="0 0 720 410" role="img" aria-label="Hohmann transfer from a 400 kilometre orbit to geostationary orbit drawn to scale with the two burns">
  <circle class="axis" cx="330" cy="205" r="175"/>
  <circle class="axis" cx="330" cy="205" r="28.1"/>
  <circle class="w1" cx="330" cy="205" r="26.4"/>
  <path class="s2" d="M358.1 205L358 201.4L357.6 197.9L356.2 191.2L354.9 187.5L353.7 184.4L350.3 177.9L346.1 171.9L343.3 168.4L340.6 165.6L335.2 160.6L328.4 155.4L321.4 151L312.9 146.6L304.6 143.2L294.9 140L286 137.9L276.1 136.1L265.1 135.1L256 134.8L246.4 135.2L236.2 136.3L225.6 138.2L218.3 140L207.3 143.6L200 146.7L192.9 150.3L186 154.5L179.6 159.3L173.6 164.6L168.2 170.4L163.6 176.7L161.7 180L159.9 183.4L158.5 186.8L157.2 190.4L156.3 194L155.6 197.6L155.1 201.3L155 205"/>
  <path class="s1" d="M358.1 205L358.1 161"/>
  <path class="f1" d="M358.1 153L354.2 162.2L362 162.2Z"/>
  <path class="s1" d="M155 205L155 239"/>
  <path class="f1" d="M155 247L158.9 237.8L151.1 237.8Z"/>
  <circle class="f2" cx="358.1" cy="205" r="4"/>
  <circle class="f2" cx="155" cy="205" r="4"/>
  <text x="368.1" y="164">burn 1:</text>
  <text x="368.1" y="182">7.67 → 10.07 km/s</text>
  <text x="368.1" y="199" class="t2">Δv = 2.40 km/s</text>
  <text x="145" y="223" text-anchor="end">burn 2:</text>
  <text x="145" y="241" text-anchor="end">1.62 → 3.07 km/s</text>
  <text x="145" y="258" class="t2" text-anchor="end">Δv = 1.46 km/s</text>
  <text x="460" y="347">geostationary orbit</text>
  <text x="460" y="363" class="t2">radius 42 164 km</text>
  <text x="348" y="255" class="t2">low orbit, 400 km up</text>
  <text x="284" y="105" text-anchor="middle">transfer ellipse</text>
</svg>
<figcaption>A Hohmann transfer to geostationary orbit, to scale. Both burns speed the craft up, yet it ends slower than it began: it has traded kinetic energy for height. The coast takes 5.3 hours.</figcaption>
</figure>

The total is $3.85\ \text{km/s}$ when the two orbits share a plane. A launch from Cape Canaveral must also remove $28.5^\circ$ of inclination. Doing that during the second burn, where the craft is slowest, raises that burn from $1.46$ to $1.82\ \text{km/s}$.

### Why the Ellipse Closes

Nothing in energy or angular momentum conservation requires a bound orbit to return to where it started. In general it does not: the radial and angular motions have different periods. Kepler orbits close because the inverse-square force has an extra conserved quantity, the **Laplace-Runge-Lenz vector** $\vec{A} = \vec{p}\times\vec{L} - \mu k\,\hat{r}$, which points to the perihelion and fixes its direction. By **Bertrand's theorem**, the inverse-square force and the linear (harmonic) force are the only central forces for which every bound orbit is closed. Perturbations from other planets, a non-spherical Sun, or general relativity generally make the perihelion precess.

An inverse-cube addition to the force shows this exactly. It changes only the coefficient of the $1/r^2$ term in $V_{\text{eff}}$, so the orbit is still a conic in the stretched angle $\kappa\phi$ and its axis turns by $2\pi(1/\kappa - 1)$ per revolution. The lab above includes this force. Newton worked out the result in the *Principia*. General relativity's leading correction is an inverse-fourth-power force, and it accounts for the 43 arcseconds per century of Mercury's precession that other planets could not explain. This was the first success of [general relativity](../relativity/general-relativity.html).

## See also

- [Oscillations & Waves](waves.html): harmonic motion, resonance, normal modes, and the wave equation.
- [Lagrangian & Hamiltonian Mechanics](lagrangian-hamiltonian.html): the energy-based reformulation, constraints, and Noether's theorem.
- [Rigid Body Dynamics](rigid-body-dynamics.html): the inertia tensor, Euler's equations, and gyroscopic motion.
- [Chaos & Nonlinear Dynamics](chaos-and-computational.html): where deterministic Newtonian systems become unpredictable.
- [Computational Methods](computational-classical-mechanics.html): numerical integration of Newton's equations, including N-body simulation.
