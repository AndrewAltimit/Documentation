---
layout: docs
title: "Classical Mechanics: Rigid Body Dynamics"
description: "Why spinning bodies wobble, precess and flip: the inertia tensor, Euler's equations, tops, and the tennis-racket theorem."
permalink: /docs/physics/classical-mechanics/rigid-body-dynamics.html
---

A **rigid body** has six degrees of freedom: three for the position of its center of mass, which moves as in [Newtonian mechanics](newtonian.html#linear-momentum-and-the-center-of-mass), and three for its orientation. This page is about the orientation.

One fact is behind nearly everything that is strange about rotation. The angular velocity $\vec{\omega}$ and the angular momentum $\vec{L}$ of a body generally point in **different directions**. A free body keeps $\vec{L}$ fixed, so $\vec{\omega}$ usually moves. That is why a badly thrown frisbee wobbles, and why a phone tossed in the air turns over by itself. When a torque does act, it is $\vec{L}$ that responds, sideways if the torque is sideways, and that is why a gyroscope precesses instead of falling.

{% include lab.html id="tennis-racket" title="The intermediate-axis flip" caption="A free box spun almost exactly about one of its principal axes. About the long axis or the thin axis it spins steadily. About the intermediate axis it keeps turning over. The sphere shows why: in the body's own frame the tip of L must follow a line of constant energy, and the lines cross at the intermediate axis instead of circling it. Switch on internal friction to see every spin end up about the axis of largest moment." %}

## Space and Body Frames

Every rigid-body problem juggles two reference frames sharing the same origin (taken at the center of mass or a fixed pivot):

- The **space frame** (inertial, lab fixed): where Newton's laws hold and where $d\vec{L}/dt = \vec{\tau}$ is true.
- The **body frame** (rotating, fixed to the object): where the mass distribution, and therefore the inertia tensor, is constant in time.

A vector $\vec{A}$ has time derivatives in the two frames related by the transport equation:

$$
\left(\frac{d\vec{A}}{dt}\right)_{\text{space}} = \left(\frac{d\vec{A}}{dt}\right)_{\text{body}} + \vec{\omega} \times \vec{A}
$$

The strategy throughout is to write the physics (torque is the rate of change of $\vec{L}$) in the space frame, evaluate the inertia in the body frame where it is constant, and use this equation to connect the two.

## The Moment-of-Inertia Tensor

### Why a Single Number Is Not Enough

For rotation about a *fixed axis*, the component of $\vec{L}$ along the axis is $I\omega$, and one number suffices: $I = \sum_i m_i r_{\perp i}^2$ is a single scalar. A tumbling body has no fixed axis. The angular momentum of a collection of particles is

$$
\vec{L} = \sum_i m_i\, \vec{r}_i \times \vec{v}_i = \sum_i m_i\, \vec{r}_i \times (\vec{\omega} \times \vec{r}_i).
$$

Expanding the double cross product with $\vec{a}\times(\vec{b}\times\vec{c}) = \vec{b}(\vec{a}\cdot\vec{c}) - \vec{c}(\vec{a}\cdot\vec{b})$ gives $\vec{L} = \sum_i m_i\left[ r_i^2\,\vec{\omega} - \vec{r}_i(\vec{r}_i\cdot\vec{\omega})\right]$. This is **linear** in $\vec{\omega}$, but the second term mixes the components: $L_x$ depends not only on $\omega_x$ but on $\omega_y$ and $\omega_z$ too. The constant of proportionality is therefore a $3\times 3$ matrix, the **inertia tensor** $\mathbf{I}$:

$$
\vec{L} = \mathbf{I}\,\vec{\omega}, \qquad \mathbf{I} = \begin{pmatrix} I_{xx} & I_{xy} & I_{xz} \\ I_{yx} & I_{yy} & I_{yz} \\ I_{zx} & I_{zy} & I_{zz} \end{pmatrix}.
$$

### Components of the Tensor

For a continuous body of density $\rho(\vec{r})$, the diagonal **moments of inertia** and off-diagonal **products of inertia** are

$$
I_{xx} = \int \rho\,(y^2 + z^2)\,dV, \qquad I_{xy} = I_{yx} = -\int \rho\,xy\,dV,
$$

with the other components following by cyclic permutation. Compactly, with $\delta_{jk}$ the Kronecker delta and indices running over $x, y, z$,

$$
I_{jk} = \int \rho\,\bigl(r^2\delta_{jk} - x_j x_k\bigr)\,dV.
$$

The tensor is **real and symmetric** ($I_{jk} = I_{kj}$), so it can be diagonalized by a rotation and its eigenvalues are real. It is also positive semi-definite, and its eigenvalues satisfy the triangle inequalities $I_1 + I_2 \ge I_3$ (and permutations), with equality only for a flat lamina.

### Rotational Kinetic Energy

The same tensor governs energy. Summing $\tfrac{1}{2}m_i v_i^2$ with $\vec{v}_i = \vec{\omega}\times\vec{r}_i$ yields a quadratic form:

$$
T_{\text{rot}} = \tfrac{1}{2}\,\vec{\omega}^{\mathsf{T}}\,\mathbf{I}\,\vec{\omega} = \tfrac{1}{2}\,\vec{\omega}\cdot\vec{L}.
$$

**Example: a plate spun about its diagonal.** Take a thin plate of mass $M$ with sides $2b$ and $b$, the long side along $x$. Then $I_{xx} = \tfrac{1}{12}Mb^2$ and $I_{yy} = \tfrac{1}{12}M(2b)^2$, four times as large. Spin it about the diagonal, $\vec{\omega} = \omega(2, 1, 0)/\sqrt{5}$. The angular momentum is proportional to $(1\cdot2,\ 4\cdot1) = (2, 4)$: it lies at $63.4^\circ$ to the long side, while $\vec{\omega}$ lies at $26.6^\circ$. Holding the axis fixed requires a torque $\vec{\omega}\times\vec{L}$ of size $\tfrac{1}{10}Mb^2\omega^2$ that rotates with the plate. This is the shaking of an unbalanced tire, and it grows as the square of the speed.

<figure class="fig">
<svg viewBox="0 0 720 300" role="img" aria-label="A flat two to one plate spun about its symmetry axis has angular momentum along the axis; spun about its diagonal the angular momentum points 37 degrees away">
  <text x="180" y="26" class="th" text-anchor="middle">spun about a symmetry axis</text>
  <rect class="w1" x="90" y="137" width="180" height="90"/>
  <path class="axis dash" d="M22.5 182L337.5 182"/>
  <path class="s2" d="M180 182L302 182"/>
  <path class="f2" d="M310 182L300.8 178.1L300.8 185.9Z"/>
  <path class="s1" d="M180 182L246 182"/>
  <path class="f1" d="M254 182L244.8 178.1L244.8 185.9Z"/>
  <text x="302" y="170" class="ti">ω</text>
  <text x="240" y="170" class="ti">L</text>
  <circle class="head" cx="180" cy="182" r="3"/>
  <text x="545" y="26" class="th" text-anchor="middle">spun about its diagonal</text>
  <rect class="w1" x="455" y="137" width="180" height="90"/>
  <path class="axis dash" d="M404.1 252.4L685.9 111.6"/>
  <path class="s2" d="M545 182L655.9 126.5"/>
  <path class="f2" d="M663.1 123L653.1 123.6L656.6 130.6Z"/>
  <path class="s1" d="M545 182L599.7 72.5"/>
  <path class="f1" d="M603.3 65.4L595.7 71.9L602.7 75.4Z"/>
  <text x="669.1" y="137" class="ti">ω</text>
  <text x="599.3" y="55.4" class="ti" text-anchor="end">L</text>
  <path class="axis" d="M575.4 166.8L572.7 162.3L570.8 159.9L568.8 157.7L564.7 154.3L560.2 151.6"/>
  <text x="576" y="152" class="t2">37°</text>
  <circle class="head" cx="545" cy="182" r="3"/>
</svg>
<figcaption>A flat 2:1 plate. About a principal axis, <b>L</b> lies along <b>ω</b>. About the diagonal it points 37° away, toward the axis with the larger moment. As the plate turns, <b>L</b> sweeps round a cone, and the bearings must supply the torque that keeps turning it.</figcaption>
</figure>

### Two Useful Theorems

**Parallel-axis (Steiner) theorem.** The inertia tensor about any point $P$ displaced by $\vec{d}$ from the center of mass is

$$
I^{(P)}_{jk} = I^{(\text{cm})}_{jk} + M\bigl(d^2\delta_{jk} - d_j d_k\bigr).
$$

With it, inertia tabulated once about the center of mass can be shifted to any pivot.

**Perpendicular-axis theorem (for flat laminae in the $xy$-plane):** $I_{zz} = I_{xx} + I_{yy}$, because every mass element has $z = 0$.

Principal moments of some uniform bodies of mass $M$ about their centers of mass:

| Body | Principal moments | Classification |
|------|-------------------|----------------|
| Solid sphere, radius $R$ | $I_1 = I_2 = I_3 = \tfrac{2}{5}MR^2$ | Spherical top |
| Solid cube, side $a$ | $I_1 = I_2 = I_3 = \tfrac{1}{6}Ma^2$ | Spherical top |
| Solid cylinder, radius $R$, length $h$ | $I_3 = \tfrac{1}{2}MR^2$ (axis); $I_1 = I_2 = \tfrac{1}{4}MR^2 + \tfrac{1}{12}Mh^2$ | Symmetric top |
| Thin disk, radius $R$ | $I_3 = \tfrac{1}{2}MR^2$; $I_1 = I_2 = \tfrac{1}{4}MR^2$ | Symmetric top (oblate) |
| Rectangular box, sides $a, b, c$ | $\tfrac{1}{12}M(b^2 + c^2)$, $\tfrac{1}{12}M(a^2 + c^2)$, $\tfrac{1}{12}M(a^2 + b^2)$ | Asymmetric top if $a, b, c$ distinct |

## Principal Axes

### Diagonalizing the Tensor

Because $\mathbf{I}$ is real and symmetric, there exists an orthonormal set of body-fixed axes, the **principal axes** $\hat{e}_1, \hat{e}_2, \hat{e}_3$, in which the tensor is diagonal:

$$
\mathbf{I} = \begin{pmatrix} I_1 & 0 & 0 \\ 0 & I_2 & 0 \\ 0 & 0 & I_3 \end{pmatrix}.
$$

The eigenvalues $I_1, I_2, I_3$ are the **principal moments of inertia**, and the eigenvectors are the principal axes. In this frame the vector relation separates into three scalar ones:

$$
L_1 = I_1\omega_1, \qquad L_2 = I_2\omega_2, \qquad L_3 = I_3\omega_3.
$$

So **$\vec{L}$ is parallel to $\vec{\omega}$ if and only if the body spins about a principal axis.**

### Symmetry Finds the Axes for You

The matrix rarely needs diagonalizing by hand. Any axis of rotational symmetry is automatically a principal axis, and any mirror plane contains two of them, with the third perpendicular to it. A cube about its center has $I_1 = I_2 = I_3$ (a "spherical top"); a cylinder or any body of revolution has $I_1 = I_2 \neq I_3$ (a "symmetric top"); a generic brick has all three distinct (an "asymmetric top").

**The inertia ellipsoid.** Plotting $\vec{\omega}^{\mathsf{T}}\mathbf{I}\,\vec{\omega} = 1$ traces an ellipsoid whose semi-axes lie along the principal axes with lengths $1/\sqrt{I_k}$. Poinsot showed that torque-free motion is exactly this ellipsoid rolling without slipping on a fixed plane (the "invariable plane" perpendicular to the conserved $\vec{L}$).

## Euler's Equations of Motion

### Torque in the Rotating Frame

The physical law is $\vec{\tau} = (d\vec{L}/dt)_{\text{space}}$. But $\mathbf{I}$ is only constant in the body frame, so apply the transport equation to $\vec{L}$:

$$
\vec{\tau} = \left(\frac{d\vec{L}}{dt}\right)_{\text{body}} + \vec{\omega}\times\vec{L}.
$$

Resolving along the principal axes (where $L_k = I_k\omega_k$ and the $I_k$ are constants) gives **Euler's equations**, the rotational analogue of $\vec{F}=m\vec{a}$ for a rigid body:

$$
\begin{aligned}
I_1\dot{\omega}_1 + (I_3 - I_2)\,\omega_2\omega_3 &= \tau_1, \\
I_2\dot{\omega}_2 + (I_1 - I_3)\,\omega_3\omega_1 &= \tau_2, \\
I_3\dot{\omega}_3 + (I_2 - I_1)\,\omega_1\omega_2 &= \tau_3.
\end{aligned}
$$

The products of angular velocities are present even with zero torque, and they are what makes a free body's motion interesting. All three vanish for spin about a single principal axis. If two moments are equal, one of the three vanishes, and the equations become linear.

### The Two Conserved Quantities of Free Motion

For torque-free motion ($\vec{\tau}=0$) two scalars are conserved:

$$
L^2 = I_1^2\omega_1^2 + I_2^2\omega_2^2 + I_3^2\omega_3^2 = \text{const}, \qquad 2T = I_1\omega_1^2 + I_2\omega_2^2 + I_3\omega_3^2 = \text{const}.
$$

Viewed in body coordinates, the angular-momentum vector $\vec{L} = (I_1\omega_1, I_2\omega_2, I_3\omega_3)$ must therefore lie on both a sphere of radius $L$ and the energy ellipsoid $L_1^2/I_1 + L_2^2/I_2 + L_3^2/I_3 = 2T$. Its tip moves along their intersection curves. (The corresponding curves traced by $\vec{\omega}$ on the inertia ellipsoid are Poinsot's **polhodes**.) These are the curves drawn on the sphere in the lab above. Their shape near each principal axis decides which rotations are stable.

## Euler Angles: Parametrizing Orientation

### Three Angles, Three Rotations

Orientation needs three independent numbers. The classical choice in physics is the **Euler angles** $(\phi, \theta, \psi)$ in the $z$-$x$-$z$ convention, built from three successive rotations:

<figure class="fig">
<svg viewBox="0 0 740 460" role="img" aria-label="Euler angles: the horizontal plane and the tilted body plane meet along the line of nodes, with precession, tilt and spin angles marked">
  <path class="w5" d="M243.6 308.1L251.8 309.2L268.7 310.9L286 311.9L303.4 312.1L312.1 311.9L329.4 311L346.3 309.4L362.8 307.1L370.7 305.6L386 302.3L393.3 300.3L407.2 296L413.6 293.7L419.8 291.2L425.6 288.5L431.1 285.8L436.2 282.9L440.9 279.9L445.3 276.8L449.2 273.7L452.7 270.4L455.8 267.1L458.4 263.7L460.6 260.3L462.4 256.8L463.7 253.3L464.6 249.8L465 246.3L464.9 242.7L464.4 239.2L463.4 235.7L462 232.2L460.1 228.7L457.7 225.3L455 222L451.8 218.7L448.1 215.4L444.1 212.3L439.6 209.3L434.8 206.3L429.6 203.5L424 200.7L418.1 198.1L405.3 193.3L398.5 191.1L384 187.2L376.3 185.5L360.5 182.6L352.3 181.4L335.5 179.5L318.4 178.3L301 177.9L292.3 178L274.9 178.7L266.4 179.3L249.5 181.1L233.2 183.6L225.4 185.1L210.3 188.7L196.2 192.8L183.2 197.6L177.3 200.2L171.6 202.8L166.3 205.7L161.4 208.6L156.9 211.6L152.7 214.7L149 217.9L145.7 221.2L142.8 224.6L140.4 228L138.4 231.4L136.9 234.9L135.8 238.4L135.2 241.9L135 245.5L135.3 249L136.1 252.6L137.3 256.1L138.9 259.5L141 263L143.6 266.4L146.6 269.7L150 273L153.8 276.1L158.1 279.2L162.7 282.2L167.7 285.1L173.1 287.9L178.9 290.6L185 293.1L198.1 297.8L205.1 299.9L212.3 301.9L227.5 305.3L243.6 308.1Z" fill-opacity="0.45"/>
  <path class="w1" d="M382.5 303.1L388 296.4L393.2 289.5L398.2 282.5L402.9 275.5L407.4 268.3L411.5 261L415.3 253.8L418.8 246.4L421.9 239.1L424.8 231.8L427.2 224.6L429.4 217.4L431.1 210.2L432.5 203.2L433.5 196.3L434.2 189.5L434.5 182.9L434.4 176.4L433.9 170.2L433 164.1L431.8 158.3L430.2 152.7L428.3 147.4L426 142.3L423.3 137.6L420.3 133.1L417 128.9L413.4 125.1L409.4 121.6L405.1 118.4L400.5 115.6L395.7 113.2L390.5 111.1L385.2 109.4L379.6 108.1L373.7 107.2L367.7 106.6L361.5 106.4L355.1 106.6L348.5 107.2L341.8 108.2L335 109.6L328.1 111.3L321.1 113.4L314.1 115.9L307 118.8L299.9 122L292.8 125.5L285.8 129.4L278.7 133.6L271.7 138.1L264.8 142.9L258 147.9L251.4 153.3L244.8 158.9L238.4 164.8L232.2 170.8L226.2 177.1L220.3 183.6L214.7 190.2L209.4 197L204.2 203.9L199.4 211L194.8 218.1L190.5 225.3L186.6 232.6L182.9 239.9L179.6 247.2L176.6 254.5L174 261.8L171.7 269L169.7 276.2L168.1 283.3L166.9 290.3L166.1 297.1L165.6 303.8L165.5 310.4L165.8 316.7L166.5 322.9L167.5 328.8L168.9 334.5L170.7 340L172.8 345.2L175.3 350.1L178.1 354.7L181.3 359L184.8 363L188.6 366.7L192.7 370L197.2 373L201.9 375.6L206.9 377.9L212.1 379.8L217.6 381.3L223.3 382.4L229.3 383.2L235.4 383.5L241.7 383.5L248.2 383.1L254.8 382.3L261.6 381.1L268.4 379.6L275.4 377.7L282.4 375.4L289.4 372.7L296.5 369.7L303.6 366.3L310.7 362.6L317.8 358.6L324.8 354.2L331.7 349.6L338.6 344.6L345.3 339.4L351.9 333.9L358.4 328.2L364.7 322.2L370.8 316.1L376.8 309.7L382.5 303.1Z" fill-opacity="0.55"/>
  <path class="edge" d="M300 245L233.1 319.8"/>
  <path class="head" d="M227.8 325.7L236.8 321.5L231 316.3Z"/>
  <text x="219.8" y="329.7" class="ti" text-anchor="end">x</text>
  <path class="edge" d="M300 245L490.5 273.2"/>
  <path class="head" d="M498.5 274.4L489.9 269.2L488.8 276.9Z"/>
  <text x="506.5" y="278.4" class="ti">y</text>
  <path class="edge" d="M300 245L300 60.1"/>
  <path class="head" d="M300 52.1L296.1 61.3L303.9 61.3Z"/>
  <text x="308" y="52.1" class="ti">z</text>
  <path class="s1" d="M300 245L444.2 235.9"/>
  <path class="f1" d="M452.1 235.4L442.7 232.1L443.2 239.9Z"/>
  <text x="460.1" y="239.4" class="ti">e₁</text>
  <path class="s1" d="M300 245L365.3 80.9"/>
  <path class="f1" d="M368.2 73.4L361.2 80.6L368.5 83.4Z"/>
  <text x="376.2" y="77.4" class="ti">e₂</text>
  <path class="s1" d="M300 245L187.3 139.4"/>
  <path class="f1" d="M181.4 133.9L185.5 143.1L190.8 137.4Z"/>
  <text x="189.4" y="129.9" class="ti">e₃</text>
  <path class="s2" d="M217.5 186.9L407.2 320.6" stroke-dasharray="6 5"/>
  <text x="413.2" y="338.6">line of nodes</text>
  <path class="s3" d="M269 279.7L278.7 280.9L288.7 281.6L298.8 281.9L308.9 281.7L318.9 281.1L328.7 280L336.3 278.8L345.4 277"/>
  <path class="s3" d="M345.4 277L352.3 268.1L357.9 259.7L363.2 250.3L367.5 240.7"/>
  <path class="s3" d="M300 154.6L292 156.8L285.6 159.2L277.7 162.9L270 167.3L262.6 172.4L255.5 178.1L248.9 184.4L242.6 191.3"/>
  <text x="309.8" y="295.5" class="ti" text-anchor="middle">φ</text>
  <text x="373" y="267.9" class="ti" text-anchor="middle">ψ</text>
  <text x="263.1" y="157.3" class="ti" text-anchor="middle">θ</text>
  <text x="560" y="150">1. turn by φ about z</text>
  <text x="560" y="172">2. tilt by θ about the</text>
  <text x="578" y="190">line of nodes</text>
  <text x="560" y="212">3. spin by ψ about e₃</text>
</svg>
<figcaption>The <i>z-x-z</i> Euler angles. The space axes (grey) span the horizontal disc, the body axes (blue) the tilted one, and the two planes cut along the line of nodes. For a top, φ is precession, θ the tilt and ψ the spin.</figcaption>
</figure>

1. Rotate by $\phi$ about the space $z$-axis (**precession**).
2. Rotate by $\theta$ about the new $x$-axis, the *line of nodes* (**nutation**).
3. Rotate by $\psi$ about the new $z$-axis, the body symmetry axis (**spin**).

There are twelve possible axis sequences. Aerospace and robotics usually use the $z$-$y$-$x$ sequence of **yaw, pitch, and roll** (Tait-Bryan angles), so always check which convention a formula or library assumes.

### Angular Velocity in Euler Angles

The three angular rates $\dot\phi, \dot\theta, \dot\psi$ are about axes that are not mutually orthogonal. Resolving $\vec{\omega}$ onto the body axes gives, for any rigid body,

$$
\begin{aligned}
\omega_1 &= \dot\phi\sin\theta\sin\psi + \dot\theta\cos\psi, \\
\omega_2 &= \dot\phi\sin\theta\cos\psi - \dot\theta\sin\psi, \\
\omega_3 &= \dot\phi\cos\theta + \dot\psi.
\end{aligned}
$$

Substituted into the [Lagrangian](lagrangian-hamiltonian.html) $L = T_{\text{rot}} - V$, these make the heavy top solvable: $\phi$ and $\psi$ are cyclic, which gives two conserved momenta at once.

**Gimbal lock.** When $\theta = 0$ or $\pi$, the precession and spin axes line up and only the combination $\phi \pm \psi$ is defined, so the parametrization is singular. Every three-parameter description of orientation has such a singularity somewhere, because the rotation group $SO(3)$ cannot be covered by a single chart of three coordinates. Euler angles remain the best choice for analytic work on tops.

### Quaternions and Rotation Matrices

Numerical code in aerospace, robotics, and graphics represents orientation without singularities, either as a $3\times3$ rotation matrix $\mathbf{R}$ (nine numbers with six orthonormality constraints) or as a **unit quaternion** $q = (\cos\tfrac{\alpha}{2},\ \hat{n}\sin\tfrac{\alpha}{2})$ for a rotation by angle $\alpha$ about axis $\hat{n}$. Quaternions use four numbers with one constraint, compose by quaternion multiplication, and interpolate smoothly (spherical linear interpolation, "slerp"). Both $q$ and $-q$ represent the same rotation. With $\vec{\omega}$ expressed in the body frame, the orientation evolves as

$$
\dot{\mathbf{R}} = \mathbf{R}\,[\vec{\omega}]_\times, \qquad \dot{q} = \tfrac{1}{2}\,q \otimes (0, \vec{\omega}),
$$

where $[\vec{\omega}]_\times$ is the antisymmetric matrix with $[\vec{\omega}]_\times\vec{v} = \vec{\omega}\times\vec{v}$. Numerical integrators renormalize $q$ (or re-orthogonalize $\mathbf{R}$) periodically to remove drift, or use Lie-group integrators that stay on the rotation group exactly. SciPy's `scipy.spatial.transform.Rotation` converts between all of these representations.

## The Symmetric Top

### Free Symmetric Top: Steady Precession

Take a torque-free symmetric body, $I_1 = I_2 \equiv I_\perp$ and $I_3$ the symmetry axis. The third Euler equation gives $I_3\dot\omega_3 = 0$, so the spin component $\omega_3$ along the symmetry axis is constant. The remaining two equations are linear:

$$
\dot\omega_1 = -\Omega\,\omega_2, \qquad \dot\omega_2 = +\Omega\,\omega_1, \qquad \Omega \equiv \frac{(I_3 - I_\perp)}{I_\perp}\,\omega_3.
$$

So $(\omega_1, \omega_2)$ rotates in a circle at angular rate $\Omega$: **in the body frame, $\vec\omega$ traces a cone about the symmetry axis** (the *body cone*). Viewed from space, the symmetry axis and $\vec\omega$ both precess around the fixed $\vec{L}$ (the *space cone*) at rate $L/I_\perp$. This **free precession** is the wobble of a badly thrown frisbee or American football.

<figure class="fig">
<svg viewBox="0 0 720 312" role="img" aria-label="Space cone and body cone for a long body and a flat body in free precession">
  <text x="180" y="26" class="th" text-anchor="middle">long body (I₃ &lt; I⊥): a thrown football</text>
  <path class="w1" d="M270.6 181.5L180 284L214.4 151.6" fill-opacity="0.5"/>
  <path class="w1" d="M270.6 181.5L270.7 180.9L270.5 179.6L269.6 177.9L267 174.9L264.5 172.6L259.7 168.9L255.9 166.3L249.6 162.5L245.2 160L236.2 155.7L229.9 153.2L226 151.9L222.6 151L218.4 150.4L216.3 150.5L215.6 150.7L214.5 151.3L214.2 152.4L214.5 153.9L215 154.7L217.4 157.6L219.7 159.9L224.4 163.6L228.1 166.1L234.2 170L238.6 172.4L243.1 174.7L249.8 177.8L254 179.5L259.8 181.4L264.6 182.5L267.1 182.7L269 182.5L269.7 182.3L270.6 181.5Z" fill-opacity="0.5"/>
  <path class="w3" d="M214.4 151.6L180 284L145.6 151.6" fill-opacity="0.5"/>
  <path class="w3" d="M214.4 151.6L213.9 150.4L213.4 149.8L211.7 148.7L207.6 147.1L204 146.2L199.9 145.4L192.7 144.6L184.8 144.1L179.3 144L171.2 144.3L166.1 144.7L159 145.6L155 146.4L151.6 147.3L148.9 148.4L147.8 148.9L146.3 150.1L145.7 151.3L145.7 151.9L146.3 153.1L147.8 154.2L151.6 155.8L155 156.8L159 157.6L166.1 158.5L171.2 158.9L179.3 159.1L184.8 159.1L192.7 158.6L199.9 157.8L204 157L209.2 155.6L211.7 154.5L213.4 153.4L213.9 152.8L214.4 151.6Z" fill-opacity="0.5"/>
  <path class="edge" d="M180 284L180 67"/>
  <path class="head" d="M180 59L176.1 68.2L183.9 68.2Z"/>
  <text x="172" y="61" class="ti" text-anchor="end">L (fixed)</text>
  <path class="s2" d="M180 284L228.2 98.2"/>
  <path class="f2" d="M230.2 90.4L224.1 98.3L231.7 100.3Z"/>
  <text x="236.2" y="92.4" class="ti">ω</text>
  <path class="s1" d="M180 284L281.9 92.4"/>
  <path class="f1" d="M285.6 85.3L277.9 91.6L284.7 95.3Z"/>
  <text x="291.6" y="87.3" class="ti">e₃</text>
  <text x="545" y="26" class="th" text-anchor="middle">flat body (I₃ &gt; I⊥): a frisbee</text>
  <path class="w1" d="M664.8 217.9L545 284L513.9 150.8" fill-opacity="0.5"/>
  <path class="w1" d="M664.8 217.9L665.1 216.5L665 214.9L664.4 213.1L663.3 211.1L661.8 208.9L657.3 204.1L651.1 198.8L647.4 196L639 190.2L629.3 184.3L618.6 178.4L612.9 175.4L601.2 169.8L589.2 164.5L571.3 157.6L559.9 153.8L549.2 150.7L544.2 149.5L535.2 147.8L531.1 147.2L524.2 146.9L521.3 147.1L518.9 147.5L516.9 148.2L515.4 149L514.3 150.1L513.7 151.5L513.6 153L514 154.7L514.8 156.6L516.1 158.7L517.9 161L522.8 165.9L529.4 171.3L533.3 174.1L542.1 180L552 185.9L562.9 191.8L580.5 200.3L598.5 207.8L610.3 212.2L616 214.1L626.9 217.3L636.9 219.7L645.6 221.2L653 221.8L656 221.7L658.7 221.4L660.9 220.9L662.7 220.1L664 219.1L664.8 217.9Z" fill-opacity="0.5"/>
  <path class="w3" d="M576.1 150.8L545 284L513.9 150.8" fill-opacity="0.5"/>
  <path class="w3" d="M576.1 150.8L576 150.2L575.2 149.2L573.6 148.1L571.4 147.2L566.7 145.9L560.9 144.9L556.5 144.4L549.3 144L544.4 143.9L539.5 144L532.4 144.5L528.1 145L522.4 146.1L518 147.4L515.9 148.4L514.6 149.4L514 150.5L514.2 151.6L514.6 152.1L515.9 153.2L518 154.1L522.4 155.5L528.1 156.5L532.4 157L539.5 157.5L544.4 157.6L551.7 157.4L556.5 157.1L560.9 156.6L566.7 155.7L571.4 154.4L573.6 153.4L575.2 152.4L576 151.3L576.1 150.8Z" fill-opacity="0.5"/>
  <path class="edge" d="M545 284L545 67"/>
  <path class="head" d="M545 59L541.1 68.2L548.9 68.2Z"/>
  <text x="551" y="61" class="ti">L (fixed)</text>
  <path class="s2" d="M545 284L501.4 97"/>
  <path class="f2" d="M499.6 89.2L497.9 99.1L505.5 97.3Z"/>
  <text x="491.6" y="91.2" class="ti" text-anchor="end">ω</text>
  <path class="s1" d="M545 284L633.3 85.8"/>
  <path class="f1" d="M636.5 78.5L629.2 85.3L636.3 88.5Z"/>
  <text x="642.5" y="80.5" class="ti">e₃</text>
  <text x="60" y="215" class="t2" text-anchor="middle">space cone</text>
  <text x="300" y="235" class="t2">body cone</text>
  <text x="640" y="272" class="t2">body cone</text>
  <text x="452" y="215" class="t2" text-anchor="middle">space cone</text>
</svg>
<figcaption>Free precession as two cones rolling on each other without slipping. The body cone (blue, fixed in the body, about the symmetry axis <b>e</b>₃) rolls on the space cone (green, fixed in space, about <b>L</b>), and ω is the line of contact. For a long body it rolls round the outside; for a flat one it encloses the space cone and rolls round it.</figcaption>
</figure>

**Example: the wobbling plate.** For a thin disk $I_3 = 2I_\perp$. If the tilt is small, $L \approx I_3\omega_3$ and the wobble rate is $L/I_\perp \approx 2\omega_3$: a dinner plate thrown with a slight tilt wobbles twice for each turn of the design painted on it. Watching a plate do this in the Cornell cafeteria set Richard Feynman working on the problem. For a football-shaped body with $I_3 \approx 0.5\,I_\perp$, the wobble is slower than the spin, at about half its rate.

For Earth, which is slightly oblate with $(I_3 - I_\perp)/I_\perp \approx 1/305$, the rigid-body formula predicts a free wobble of the rotation axis with a period of about 305 days (the Euler period). The observed wobble, discovered by S. C. Chandler in 1891, has a period of about 433 days; the difference comes from the elasticity of the Earth and the response of its oceans and fluid core. The **Chandler wobble** moves the pole by several meters at the surface and needs continual excitation by atmospheric and oceanic fluctuations to persist. It nearly vanished around 2015, for the first time in the observational record ([Yamaguchi and Furuya, 2024](https://doi.org/10.1186/s40623-023-01944-y)), and has since been re-excited. [Shi and colleagues (2025)](https://doi.org/10.1007/s00190-025-02021-w) attribute the return partly to changes in water and ice on land, but the full explanation is still debated.

### Heavy Symmetric Top: Precession and Nutation

Now stand the top on a fixed pivot under gravity, with its center of mass a distance $\ell$ from the pivot and $I_\perp$ measured about the pivot. Gravity exerts torque $\vec\tau = \vec{r}_{\text{cm}}\times M\vec{g}$, perpendicular to both the symmetry axis and the vertical. Using the Lagrangian in Euler angles, $\phi$ and $\psi$ are cyclic, yielding two conserved momenta $p_\phi$ and $p_\psi$ plus energy. The tilt angle $\theta$ then obeys a one-dimensional effective-potential problem, just as the separation did in the [Kepler problem](newtonian.html#the-effective-potential):

$$
E' = \tfrac{1}{2}I_\perp\dot\theta^2 + V_{\text{eff}}(\theta), \qquad V_{\text{eff}}(\theta) = \frac{(p_\phi - p_\psi\cos\theta)^2}{2 I_\perp\sin^2\theta} + Mg\ell\cos\theta.
$$

The motion splits into two pieces:

- **Precession**: the slow circling of the symmetry axis about the vertical at rate $\dot\phi$. For a *fast* top, the steady precession rate is approximately $\dot\phi \approx Mg\ell/(I_3\omega_3)$, so the faster the spin, the slower the precession.
- **Nutation**: a nodding of $\theta$ between two turning points, superimposed on the precession, at a rate close to $I_3\omega_3/I_\perp$ for a fast top.

<figure class="fig">
<svg viewBox="0 0 720 300" role="img" aria-label="Three traces of the tip of a spinning top on a sphere: a smooth wave, a row of cusps and a row of loops">
  <text x="125" y="26" class="th" text-anchor="middle">released with a forward push</text>
  <circle class="box" cx="125" cy="165" r="112"/>
  <path class="axis dash" d="M194 95.5L193.9 93.5L193.3 89.7L192.2 85.9L190.5 82.2L188.3 78.7L185.6 75.2L182.4 71.9L178.7 68.8L174.6 65.9L170 63.3L165.2 60.9L159.9 58.8L154.4 57.1L148.7 55.6L142.7 54.4L133.5 53.3L127.3 53L121.1 53.1L114.9 53.5L108.8 54.2L102.8 55.3L94.2 57.5L88.7 59.3L83.6 61.5L78.8 63.9L74.4 66.6L68.5 71.1L65.2 74.4L62.3 77.8L60 81.3L58.2 85L56.9 88.8L56.5 90.7L56.1 94.5L56.2 98.3L56.9 102.1L58.2 105.9L60 109.6L61.1 111.4L63.7 114.9L66.8 118.2L70.3 121.3L74.4 124.3L81.1 128.2L86.1 130.5L91.4 132.5L97 134.2L102.8 135.6L111.8 137.1L118 137.7L124.2 137.9L130.4 137.8L136.6 137.3L142.7 136.5L148.7 135.3L157.2 133L162.6 131L167.6 128.8L172.4 126.3L176.7 123.5L180.6 120.6L184.1 117.4L185.6 115.7L188.3 112.3L190.5 108.7L192.2 105L193.3 101.2L193.9 97.4L194 95.5"/>
  <path class="axis dash" d="M78.4 63.2L70.4 67.4L65.7 70.6L61.4 74L57.6 77.6L54.4 81.5L51.8 85.5L50.7 87.5L49 91.7L47.9 96L47.6 98.1L47.4 102.5L47.9 106.8L49 111L49.8 113.1L51.8 117.3L54.4 121.3L57.6 125.1L59.4 127L63.5 130.5L65.7 132.2L70.4 135.4L78.4 139.6L84.2 142L90.3 144.1L100 146.6L106.8 147.8L113.6 148.6L124.1 149.2L134.6 148.8L141.5 148.1L148.3 147L154.9 145.5L161.2 143.6L170.2 140.2L175.7 137.6L180.8 134.6L185.4 131.3L187.6 129.6L189.6 127.9L193.2 124.2L196.3 120.3L198.8 116.2L200.6 112.1L201.4 110L202.3 105.7L202.6 101.4L202.3 97.1L201.4 92.8L200.6 90.7L198.8 86.5L197.6 84.5L194.8 80.5L191.5 76.7L189.6 74.9L185.4 71.4L183.2 69.7L178.3 66.6L173 63.8"/>
  <path class="s1" d="M194 95.5L194.2 93.2L195.6 88.3L195.7 86.7L195.6 85.2L195.1 83.1L194.2 81L192.9 78.8L191.2 76.7L188.8 74.3L186 71.9L183.1 69.7L179.5 67.3L175.6 65.2L171.5 63.1L166.9 61.2L162.4 59.4"/>
  <path class="s1" d="M147.9 55.4L140.3 54.1L132.7 53.3"/>
  <path class="s1" d="M79.8 62.5L75.1 64.8L70.8 67.3L67.5 69.8L64.7 72.4L63.6 73.8L62.5 75.4L59.5 82.1L55.3 89L53.6 92L52 95.3L50.8 98.6L50 101.7L49.6 104.7L49.5 107.8L49.8 110.9L50.5 113.9L51.5 116.5L52.5 118.4L53.6 120L55 121.8L56.5 123.4L58.3 124.9L60.1 126.2L62.1 127.4L64.2 128.4L66.3 129.3L68.8 130.1L73.8 131.2L78.9 131.7L88.8 132.2L91.2 132.6L93.1 133.1L95 133.8L97 134.8L104.9 139.8L109 142.2L113.6 144.3L118 145.9L123.2 147.3L128.4 148.1L133.8 148.5L138.9 148.3L143.9 147.7L149.1 146.5L154.1 144.8L158.6 142.7L161.4 141.1L164.2 139.2L166.7 137.2L168.9 135.1L170.8 133.1L172.8 130.7L178.1 123L179.2 121.8L180.4 120.8L181.8 119.8L183.5 118.9L189.9 116.4L192.7 115.1L195.3 113.5L197.5 111.7L199.5 109.6L201 107L202.1 104.2L202.5 101.3"/>
  <circle class="head" cx="125" cy="76.7" r="2.5"/>
  <text x="360" y="26" class="th" text-anchor="middle">released from rest</text>
  <circle class="box" cx="360" cy="165" r="112"/>
  <path class="axis dash" d="M429 95.5L428.7 91.6L427.8 87.8L426.4 84.1L424.5 80.4L422 76.9L420.6 75.2L417.4 71.9L413.7 68.8L409.6 65.9L405 63.3L400.2 60.9L394.9 58.8L389.4 57.1L383.7 55.6L377.7 54.4L368.5 53.3L362.3 53L356.1 53.1L349.9 53.5L343.8 54.2L337.8 55.3L329.2 57.5L323.7 59.3L318.6 61.5L313.8 63.9L309.4 66.6L305.3 69.6L300.2 74.4L297.3 77.8L295 81.3L294 83.2L292.5 86.9L291.5 90.7L291.1 94.5L291.2 98.3L291.9 102.1L293.2 105.9L294 107.7L296.1 111.4L298.7 114.9L301.8 118.2L305.3 121.3L309.4 124.3L316.1 128.2L321.1 130.5L326.4 132.5L332 134.2L337.8 135.6L343.8 136.7L353 137.7L359.2 137.9L365.4 137.8L371.6 137.3L377.7 136.5L383.7 135.3L389.4 133.8L394.9 132.1L400.2 130L407.4 126.3L411.7 123.5L415.6 120.6L420.6 115.7L423.3 112.3L425.5 108.7L427.2 105L428.3 101.2L428.7 99.3L429 95.5"/>
  <path class="axis dash" d="M286.4 80.6L282.1 84.8L280.1 87L278.4 89.2L275.3 93.8L273 98.6L272.1 101.1L270.8 106L270.4 108.5L270.2 111L270.4 116L270.8 118.5L272.1 123.4L273 125.8L275.3 130.6L278.4 135.2L280.1 137.5L282.1 139.7L286.4 143.9L288.8 145.9L294.1 149.7L296.9 151.5L302.9 154.9L309.4 157.9L312.8 159.2L316.3 160.5L323.5 162.7L335 165.3L346.9 166.9L359 167.5L371.1 167.1L383.1 165.6L394.6 163.2L401.9 161.1L405.5 159.9L412.3 157.2L415.5 155.7L418.6 154.1L424.5 150.6L427.3 148.8L432.4 144.9L436.9 140.8L438.9 138.6L440.8 136.4L444 131.8L446.5 127L447.5 124.6L448.3 122.2L449.4 117.2L449.8 112.2L449.7 109.7L449.4 107.2L448.3 102.3L446.5 97.4L445.3 95L444 92.7L440.8 88.1L436.9 83.7L434.7 81.6"/>
  <path class="s1" d="M429 95.5L430.8 96.3L433.1 96.9L435.2 97.2L437.2 97.2L438.9 96.8L440.1 96.3L441.1 95.4L441.8 94.1L441.9 92.8L441.7 91.3L441 89.5L440.1 87.8L438.8 86.1L437.3 84.2L435.3 82.2L433.1 80.2"/>
  <path class="s1" d="M378.3 54.5L377.6 54.4"/>
  <path class="s1" d="M298.8 71.2L297.5 72.1L296.7 72.9L296.2 73.6L296.1 74.3L296.6 74.7L297.4 74.9L298.7 74.8L300 74.5L296.8 76.2L293 78.7L289.4 81.6L285.7 84.9L282.3 88.6L279.3 92.3L276.9 95.9L274.7 99.7L273.1 103.1L272.1 106.1L271.1 109.6L270.7 112.5L270.6 115.4L270.8 118.2L271.3 120.8L272.2 123.3L273.4 125.5L274.8 127.5L276.6 129.2L278.9 131L281.1 132.1L283.9 133.2L286.4 133.8L289.3 134.1L292.3 134.1L295.6 133.8L298.8 133.1L302.1 132.1L304.9 130.9L307.8 129.3L310.1 127.5L311.8 125.8L310.9 128.1L310.4 130.9L310.3 134.2L310.6 137.4L311.4 140.5L312.6 143.8L314.2 146.8L316.1 149.8L318.5 152.8L320.9 155.3L323.7 157.6L326.7 159.7L330.1 161.7L333.6 163.4L337.4 164.8L340.7 165.7L345.5 166.7L350.4 167.2L355.4 167.2L361 166.7L365.7 165.7L370.9 164.2L375.1 162.4L379.5 160L383.4 157.2L387.2 153.9L390.2 150.4L392.5 146.9L393.5 145L394.4 142.8L395.1 140.8L395.6 138.9L395.8 137L395.9 135.1L395.7 133.3L395.4 131.9L396.5 133.5L398.3 135.4L400.5 137.1L402.8 138.6L405.5 140.1L408.2 141.2L411.1 142.2L413.8 142.9L416.7 143.3L419.6 143.6L422.6 143.6L425.1 143.4L428 142.9L430.4 142.2L433.2 141.2L435.4 140.1L437.5 138.8L439 137.6L440.8 136L442 134.5L443.5 132.6L444.4 130.9L445.3 129.2L446.1 126.9L446.6 125L447 122.5L447.2 120.5L447.2 117.9L447 115.4L446.6 112.8L446 110.3L445.2 107.8"/>
  <circle class="head" cx="360" cy="76.7" r="2.5"/>
  <text x="595" y="26" class="th" text-anchor="middle">released with a backward push</text>
  <circle class="box" cx="595" cy="165" r="112"/>
  <path class="axis dash" d="M664 95.5L663.7 91.6L663.3 89.7L662.2 85.9L660.5 82.2L658.3 78.7L655.6 75.2L652.4 71.9L648.7 68.8L644.6 65.9L640 63.3L635.2 60.9L629.9 58.8L624.4 57.1L618.7 55.6L612.7 54.4L603.5 53.3L597.3 53L591.1 53.1L584.9 53.5L575.8 54.7L569.9 55.9L564.2 57.5L556.1 60.4L551.1 62.7L546.5 65.3L540.3 69.6L536.8 72.7L533.7 76.1L531.1 79.5L529 83.2L527.5 86.9L526.5 90.7L526.1 94.5L526.2 98.3L526.9 102.1L528.2 105.9L529 107.7L531.1 111.4L533.7 114.9L536.8 118.2L540.3 121.3L544.4 124.3L551.1 128.2L556.1 130.5L561.4 132.5L567 134.2L572.8 135.6L578.8 136.7L588 137.7L594.2 137.9L603.5 137.6L609.7 136.9L615.7 135.9L621.6 134.6L627.2 133L635.2 130L640 127.6L644.6 125L648.7 122.1L652.4 119L655.6 115.7L658.3 112.3L660.5 108.7L662.2 105L663.3 101.2L663.7 99.3L664 95.5"/>
  <path class="axis dash" d="M494.5 115.5L492.2 121.2L491.3 124.1L490.3 129.9L490 132.8L490.3 138.6L491.3 144.4L492.2 147.3L494.5 153L497.7 158.5L501.6 163.8L503.9 166.4L509 171.3L514.7 175.9L517.9 178.1L524.6 182.2L528.2 184.1L535.8 187.6L543.9 190.7L552.4 193.3L556.8 194.4L565.7 196.3L575 197.7L579.6 198.2L589.1 198.8L593.8 198.9L603.3 198.7L612.7 198L617.4 197.4L622 196.7L631 195L639.8 192.7L644 191.4L652.2 188.4L659.9 185L663.6 183.2L670.5 179.2L676.8 174.8L682.4 170.1L684.9 167.6L689.4 162.5L691.4 159.8L694.8 154.4L696.1 151.6L698.3 145.9L699 143L699.9 137.2L699.9 131.3L699 125.5L698.3 122.6L696.1 116.9"/>
  <path class="s1" d="M664 95.5L664.1 96.6L664.3 97.5L665.5 100L667.3 102.8L669.3 105.3L672.2 108.3L675.5 111.1L679 113.6L682 115.5L685.5 117.2L688.6 118.3L691.3 118.7L693.1 118.5L693.8 118.2L694.3 117.7L694.7 117.1L694.8 116.4L694.8 115.5L694.6 114.4L693.6 112"/>
  <path class="s1" d="M621.3 56.1L632.1 59.5L639.5 62.2"/>
  <path class="s1" d="M538.9 68.1L542.8 66.1L554.9 60.9L559.6 58.7"/>
  <path class="s1" d="M494.8 115L493.3 118.5L492.9 120L492.7 121.5L492.7 122.7L492.8 123.9L493.2 124.9L493.9 125.9L494.6 126.5L495.8 127.1L496.9 127.4L498.5 127.5L499.8 127.4L501.7 127L505.3 125.8L509.1 124L513.4 121.2L517.4 117.9L521 114.3L523.8 110.7L524.9 108.9L525.8 107.2L526.4 105.6L526.8 104.2L526.9 102.8L526.7 101.4L526.4 100.8L526 100.2L525.4 99.8L524.8 99.5L524 99.4L523 99.4L520.9 99.9L518.5 101.1L516.2 102.6L513.9 104.6L511.4 107.1L509.1 110.1L507.2 112.8L505.4 115.8L503.8 119L502.3 122.4L501.1 126L500 129.8L499.4 132.7L499 135.7L498.7 138.8L498.6 141.8L498.7 144.9L498.9 148L499.4 151L500.1 154L500.9 156.9L502 159.8L503.3 162.5L504.8 165.1L506.4 167.6L508.3 170L510.3 172.2L512.5 174.2L514.1 175.4L516.5 177.1L519.1 178.6L521.8 179.9L524.7 181L527.5 181.8L530.5 182.4L533.5 182.8L537.6 183L540.6 182.9L543.7 182.6L546.7 182L550.6 181L553.5 180L557.2 178.4L559.9 177L563.2 175L566.3 172.7L569.1 170.2L571.7 167.6L573.9 164.9L575.8 162.1L577.4 159.3L578.6 156.5L579.7 153L580.2 150.4L580.4 147.2L580.1 144.4L579.4 141.8L578.4 139.7L577 137.9L575.3 136.6L574.2 136.1L573 135.7L571 135.5L568.8 135.8L566.7 136.6L564.7 137.9L562.8 139.7L561.5 141.5L560.1 144.2L559.2 146.6L558.5 149.3L558.1 152.1L558.1 155.2L558.3 158.4L558.9 161.7L559.9 165.1L561.2 168.5L562.5 171.1L563.9 173.6L565.6 176.1L567.5 178.6L569.6 181L571.9 183.3L574.4 185.4L577.1 187.5L579.9 189.4L582.9 191.1L586.1 192.7L589.4 194.1L592.8 195.2L596.3 196.2L599.9 197L606 197.7L610.9 197.9L614.6 197.7L618.3 197.3L621.9 196.6L625.5 195.8L628.9 194.7L632.3 193.3L636.6 191.3L639.7 189.5L642.6 187.5L645.4 185.4L648.8 182.3L651.1 179.9L653.8 176.5L655.6 173.8L657.7 170.1L659.4 166.3L660.8 162.5L661.7 158.7L662.4 154.1L662.5 150.5L662.2 146.1L661.7 142.9L660.6 139.1L659.2 135.7L657.1 132.2L655.2 129.8L652.7 127.5L650.1 126L648.8 125.5L647.2 125.2L646 125.1L644.9 125.2L643.9 125.5L642.6 126.2L641.5 127.1L640.8 128L640.3 129L639.9 130.2L639.6 131.5L639.5 132.9L639.7 135.9L640.5 139.3L641.7 142.2L643.7 145.9L645.9 148.9L648.4 151.8L651.4 154.5L654.6 157.1L658.2 159.3L662 161.2L665.9 162.6L669.9 163.6L673.1 164L676.3 164.1L679.4 163.9L682.4 163.2L684.5 162.5L687.2 161.3L689.7 159.6L691.9 157.7L693.4 156L695.1 153.4L696.6 150.6L697.4 148.3L698.3 145L698.7 142.4L698.9 138.8L698.9 135L698.4 131.2"/>
  <circle class="head" cx="595" cy="76.7" r="2.5"/>
</svg>
<figcaption>Path of the tip of the same fast top seen from above, on the sphere it is confined to, over one turn of precession. Dashed circles are the turning points of the tilt; the dot is the vertical. Only the initial push differs. A top simply let go starts from a cusp: it must first fall a little to acquire the angular momentum of precession.</figcaption>
</figure>

**Example: a bicycle wheel on a string.** A wheel of radius 0.33 m with its mass in the rim has $I_3 = MR^2$. Hang it by one end of its axle, $\ell = 0.15\ \text{m}$ from the center, spinning at 3 turns per second ($\omega_3 = 18.8\ \text{rad/s}$). It precesses at $g\ell/(R^2\omega_3) = 0.72\ \text{rad/s}$, one circuit in about 9 seconds, whatever its mass.

**Sleeping tops.** A top can also spin upright. Expanding $V_{\text{eff}}$ about $\theta = 0$ shows that this is stable only if $\omega_3^2 > 4I_\perp Mg\ell/I_3^2$. A fast toy top stands still ("sleeps") until friction brings it below this rate, and then begins to wobble.

### The Intuition Behind Gyroscopic Precession

A gyroscope circles instead of toppling because $\vec\tau = d\vec{L}/dt$ is a vector equation. Gravity's torque is horizontal and perpendicular to $\vec{L}$, so it changes the direction of $\vec{L}$ and not its length. The tip of $\vec L$ follows the torque around a circle. A body that is not spinning has no $\vec{L}$ to turn, so the same torque simply tips it over. The larger $\vec L$ is, the smaller the angle a given torque turns it through each second, hence the slower precession.

Earth does the same. The Sun and Moon pull on its equatorial bulge, and the equinoxes precess with a period of about 26,000 years. Bicycles are often given as another example, but gyroscopic effects are not essential there: Kooijman and colleagues [built a riderless bicycle](https://doi.org/10.1126/science.1201959) in 2011 with its gyroscopic effect canceled that still balanced itself.

## The Asymmetric Top and the Tennis-Racket Theorem

### Stability of Free Rotation

When all three moments differ ($I_1 < I_2 < I_3$), Euler's equations are fully nonlinear. Spin such a body about a principal axis and nudge it slightly. Whether it keeps spinning or tumbles depends on the axis:

| Spin axis | Moment | Stability |
|-----------|--------|-----------|
| Smallest moment $I_1$ | minimum | **Stable** (oscillatory) |
| Largest moment $I_3$ | maximum | **Stable** (oscillatory) |
| Intermediate moment $I_2$ | middle | **Unstable** (exponential growth) |

### The Tennis-Racket (Intermediate Axis) Theorem

A tennis racket, book, or phone tossed with spin about its intermediate axis makes a half-turn flip about another axis on each cycle. The result was known to Poinsot (1834) and appears in standard textbooks. It is also called the **Dzhanibekov effect** after the cosmonaut who noticed a wing nut flipping periodically in orbit in 1985.

The geometric reason is in the lab at the top of the page. With $|\vec L|$ fixed, the kinetic energy is lowest at the axis of largest moment, highest at the axis of smallest moment, and has a *saddle* at the intermediate axis. Lines of constant energy circle a peak or a valley but cross at a saddle. Start near a peak or valley and the tip of $\vec{L}$ stays close. Start near the saddle and it is carried along the ridge line to the opposite end of the axis, which is the flip, and then back.

**The algebra.** Spin the body mainly about axis 1, with a small wobble: $\omega_1 \approx \omega_0$ (large, nearly constant) and $\omega_2, \omega_3$ tiny. Drop the products of the small quantities and use $\dot\omega_1 \approx 0$:

$$
I_2\dot\omega_2 = (I_3 - I_1)\,\omega_3\omega_0, \qquad I_3\dot\omega_3 = (I_1 - I_2)\,\omega_2\omega_0.
$$

Differentiate the first and substitute the second to decouple them:

$$
\ddot\omega_2 = \frac{(I_3 - I_1)(I_1 - I_2)}{I_2 I_3}\,\omega_0^2\,\omega_2 \equiv -\lambda\,\omega_2.
$$

With $I_1$ the *smallest* moment, $(I_3 - I_1) > 0$ and $(I_1 - I_2) < 0$, so $\lambda > 0$ and the wobble oscillates without growing. Axis 3 gives the same sign. For spin about axis 2 the factors are $(I_2 - I_3)$ and $(I_1 - I_2)$, both negative. Their product is positive, and the wobble grows as $e^{\sigma t}$ with

$$
\sigma = \omega_0\sqrt{\frac{(I_3 - I_2)(I_2 - I_1)}{I_1 I_3}}.
$$

**Example: a phone.** Treat a phone as a uniform slab of $150\times70\times8\ \text{mm}$. Its moments are in the ratio $I_1 : I_2 : I_3 = 1 : 4.55 : 5.52$, so $\sigma = 0.79\,\omega_0$ and an error in the throw grows by $e^{2\pi\times0.79} \approx 140$ in a single turn. Even a careful toss, tilted by one degree, flips before you catch it.

### Energy Dissipation and the Major-Axis Rule

Spin about the axis of smallest moment is stable only for a perfectly rigid body. Real bodies flex and contain fluids, which dissipate energy while conserving angular momentum. For fixed $L$, the kinetic energy $T = L^2/(2I)$ is lowest for rotation about the axis of **maximum** moment, so dissipation drives any spinning body toward rotation about its major axis. Rotation about the minor axis is only marginally stable, and slowly turns into a tumble.

| Axis | Rigid body | With internal dissipation |
|------|------------|---------------------------|
| Largest moment $I_3$ | Stable | Stable (energy minimum for given $L$) |
| Intermediate moment $I_2$ | Unstable | Unstable |
| Smallest moment $I_1$ | Stable | Unstable (energy maximum for given $L$) |

The first U.S. satellite, **Explorer 1** (1958), demonstrated this. It was designed to spin about its long axis, the axis of minimum moment, but energy dissipation in its flexible wire antennas turned the spin into a precession that grew until the satellite was rotating end over end about its axis of maximum moment. Spin-stabilized spacecraft have since been designed to spin about the major axis, or to use active nutation damping. Some asteroids are still observed tumbling (non-principal-axis rotation), because for small, slowly rotating bodies the damping time can be longer than the time since their spin was last disturbed.

## Rolling Constraints

### Rolling Without Slipping

A wheel, a ball on a table and a coin settling to rest all have a **constraint** linking translation and rotation at the contact point. Rolling without slipping requires that the contact point have zero instantaneous velocity:

$$
\vec{v}_{\text{contact}} = \vec{v}_{\text{cm}} + \vec\omega\times\vec{r}_{\text{contact}} = 0.
$$

For a wheel of radius $R$ this reduces to $v_{\text{cm}} = R\omega$, with acceleration $a_{\text{cm}} = R\alpha$. The contact point is momentarily at rest, so static friction does no work and energy is conserved.

### Holonomic vs Nonholonomic Constraints

The distinction decides which [Lagrangian method](lagrangian-hamiltonian.html#constraints-and-lagrange-multipliers) applies:

- A wheel rolling in a **straight line** has a holonomic constraint: $\dot{x} = R\dot\phi$ integrates to $x = R\phi$, and a coordinate can be eliminated.
- A ball or a coin **free to steer** has a *nonholonomic* constraint: the rolling condition links velocities in a way that cannot be integrated to a relation among coordinates. The body can reach more configurations than its instantaneous freedom suggests. A ball can be rolled to any position in any orientation, just as a car can be parallel-parked although it cannot move sideways. Such systems need Lagrange multipliers; no coordinate can be eliminated.

**Example: a race down a ramp.** A solid sphere ($I = \tfrac{2}{5}MR^2$) and a hoop ($I = MR^2$) roll without slipping from rest down a ramp of height $h$. Energy conservation with $v = R\omega$ gives

$$
Mgh = \tfrac{1}{2}Mv^2 + \tfrac{1}{2}I\omega^2 = \tfrac{1}{2}Mv^2\!\left(1 + \frac{I}{MR^2}\right).
$$

Solving for the bottom speed, $v = \sqrt{\dfrac{2gh}{1 + I/MR^2}}$. The factor $I/MR^2$ is $\tfrac{2}{5}$ for the sphere and $1$ for the hoop, so the sphere arrives at $v = \sqrt{10gh/7} = 1.20\sqrt{gh}$ and the hoop at $\sqrt{gh}$. Mass and radius cancel. Only the shape matters: the hoop puts half its energy into rotation, the sphere two sevenths.

## Numerical Example: The Free Asymmetric Top

Integrating Euler's equations shows the flips directly, and the two conserved quantities check the integration.

```python
import numpy as np
from scipy.integrate import solve_ivp

# Principal moments: I1 < I2 < I3  (axis 2 is the unstable intermediate axis)
I1, I2, I3 = 1.0, 2.0, 3.0

def euler_eqs(t, w):
    """Torque-free Euler equations in the principal-axis (body) frame."""
    w1, w2, w3 = w
    dw1 = (I2 - I3) * w2 * w3 / I1
    dw2 = (I3 - I1) * w3 * w1 / I2
    dw3 = (I1 - I2) * w1 * w2 / I3
    return [dw1, dw2, dw3]

# Spin almost purely about the INTERMEDIATE axis, with a tiny perturbation
w0 = [0.01, 1.0, 0.01]
sol = solve_ivp(euler_eqs, [0, 60], w0, rtol=1e-9, atol=1e-12)

w = sol.y
flips = sol.t[1:][np.diff(np.sign(w[1])) != 0]     # w2 changes sign at each flip
print("flip times:", flips.round(1))

# Conserved quantities (should stay constant to integrator tolerance)
L2 = (I1*w[0])**2 + (I2*w[1])**2 + (I3*w[2])**2   # |L|^2
E  = I1*w[0]**2 + I2*w[1]**2 + I3*w[2]**2           # 2T
print("spread in |L|^2:", f"{np.ptp(L2):.0e}")
print("spread in 2T:   ", f"{np.ptp(E):.0e}")
# flip times: [10.9 30.5 50. ]
# spread in |L|^2: 1e-08
# spread in 2T:    5e-09
```

The linear theory gives $\sigma = 1/\sqrt{3}$ here, so a 0.01 error takes several time units to grow to order one; after that the flips repeat at equal intervals. A general-purpose integrator conserves these quantities only approximately; over very long runs, a structure-preserving (Lie-Poisson) integrator keeps $|\vec{L}|^2$ exact up to roundoff and the energy error bounded.

## Summary of Results

| Topic | Central result |
|-------|----------------|
| Inertia | $\vec{L} = \mathbf{I}\vec{\omega}$; $\vec{L} \parallel \vec{\omega}$ only about a principal axis |
| Dynamics | Euler's equations $I_1\dot\omega_1 + (I_3 - I_2)\omega_2\omega_3 = \tau_1$ (and cyclic) |
| Free symmetric top | Body-frame precession of $\vec{\omega}$ at $\Omega = (I_3 - I_\perp)\omega_3/I_\perp$ |
| Heavy fast top | Precession rate $\dot\phi \approx Mg\ell/(I_3\omega_3)$, plus nutation |
| Free asymmetric top | Intermediate axis unstable; with dissipation only the major axis is stable |
| Rolling | $\vec{v}_{\text{contact}} = 0$; often nonholonomic |

## See also

- [Lagrangian & Hamiltonian Mechanics](lagrangian-hamiltonian.html): cyclic coordinates for the heavy top, and multipliers for rolling.
- [Chaos & Nonlinear Dynamics](chaos-and-computational.html): what gravity does to an irregular tumbler, such as Saturn's moon Hyperion.
- [Geometric Formalism](geometric-mechanics.html): the free rigid body as a flow on the angular-momentum sphere.
- [Computational Methods](computational-classical-mechanics.html): integrators that keep $|\vec{L}|$ exact over long runs.
