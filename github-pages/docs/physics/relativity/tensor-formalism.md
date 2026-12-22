---
layout: docs
title: "Relativity: Tensor Formalism & the Field Equations"
description: "The geometry behind general relativity: tensors, the metric, parallel transport, geodesics and curvature, worked through on a sphere, and two derivations of the field equations."
permalink: /docs/physics/relativity/tensor-formalism.html
---

Curvature can be measured from the inside. An ant on a sphere, with no view of the third dimension, can discover that its world is curved by walking around a triangle and adding the angles, or by carrying a stick around a loop without turning it and finding that it comes back pointing elsewhere. General relativity applies the same idea to four-dimensional spacetime, and tensors are the bookkeeping that keeps the answer independent of how the ant labels its map.

This page develops that machinery and uses it to derive the **Einstein field equations** twice. One example, the ordinary sphere, runs through every step, so each abstract object can be checked by hand. It assumes [Special Relativity](special-relativity.html); [General Relativity](general-relativity.html) covers the physical ideas.

**Conventions.** Signature **(−,+,+,+)**, with $c = 1$ and $G$ kept explicit in the field equations. Greek indices $\mu, \nu, \ldots$ run over $0,1,2,3$; Latin indices $i, j, \ldots$ over spatial components. Repeated indices, one up and one down, are summed. Symmetrization and antisymmetrization carry a factor of $1/n!$: $A_{(\mu\nu)} = \tfrac{1}{2}(A_{\mu\nu} + A_{\nu\mu})$, $A_{[\mu\nu]} = \tfrac{1}{2}(A_{\mu\nu} - A_{\nu\mu})$. Curvature sign conventions follow Misner–Thorne–Wheeler and Carroll ("+ + +" in MTW's classification), so a sphere has positive Ricci scalar.

## Why Tensors

The laws of physics cannot depend on the coordinates used to write them. On a curved spacetime there is no preferred global inertial frame and no privileged coordinate system, so a physical law must be an equation whose validity survives every smooth change of coordinates. Tensors are defined by how their components transform, in such a way that an equation $A^\mu{}_\nu = B^\mu{}_\nu$ between tensors of the same type, true in one coordinate system, is true in all. This is **general covariance**, and the formalism below exists to make it manifest.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 280" role="img" aria-label="The same arrow V drawn over a square coordinate grid and a sheared one: its components change from 3.5 and 3.2 to 1.5 and 4.0.">
  <text class="th" x="170.0" y="20.0" text-anchor="middle">Coordinates x, y</text>
  <path class="grid" d="M60.0 245.0L60.0 77.0"/>
  <path class="grid" d="M60.0 245.0L270.0 245.0"/>
  <path class="grid" d="M102.0 245.0L102.0 77.0"/>
  <path class="grid" d="M60.0 203.0L270.0 203.0"/>
  <path class="grid" d="M144.0 245.0L144.0 77.0"/>
  <path class="grid" d="M60.0 161.0L270.0 161.0"/>
  <path class="grid" d="M186.0 245.0L186.0 77.0"/>
  <path class="grid" d="M60.0 119.0L270.0 119.0"/>
  <path class="grid" d="M228.0 245.0L228.0 77.0"/>
  <path class="grid" d="M60.0 77.0L270.0 77.0"/>
  <path class="grid" d="M270.0 245.0L270.0 77.0"/>
  <path class="edge dash" d="M207.0 245.0L207.0 110.6"/>
  <path class="edge dash" d="M60.0 110.6L207.0 110.6"/>
  <path class="s2" d="M60.0 245.0L101.2 245.0"/><path class="f2" d="M102.0 245.0L91.0 240.0L91.0 250.0Z"/>
  <path class="s3" d="M60.0 245.0L60.0 203.8"/><path class="f3" d="M60.0 203.0L55.0 214.0L65.0 214.0Z"/>
  <path class="s1" d="M60.0 245.0L204.1 113.3"/><path class="f1" d="M207.0 110.6L195.5 114.3L202.3 121.7Z"/>
  <text x="207.0" y="265.0" text-anchor="middle">3.5</text>
  <text x="51.0" y="114.6" text-anchor="end">3.2</text>
  <text class="ti" x="215.0" y="106.6">V</text>
  <text class="th" x="530.0" y="20.0" text-anchor="middle">Coordinates x′, y′</text>
  <path class="grid" d="M420.0 245.0L516.6 90.4"/>
  <path class="grid" d="M420.0 245.0L630.0 245.0"/>
  <path class="grid" d="M462.0 245.0L558.6 90.4"/>
  <path class="grid" d="M441.0 211.4L651.0 211.4"/>
  <path class="grid" d="M504.0 245.0L600.6 90.4"/>
  <path class="grid" d="M462.0 177.8L672.0 177.8"/>
  <path class="grid" d="M546.0 245.0L642.6 90.4"/>
  <path class="grid" d="M483.0 144.2L693.0 144.2"/>
  <path class="grid" d="M588.0 245.0L684.6 90.4"/>
  <path class="grid" d="M504.0 110.6L714.0 110.6"/>
  <path class="grid" d="M630.0 245.0L726.6 90.4"/>
  <path class="edge dash" d="M483.0 245.0L567.0 110.6"/>
  <path class="edge dash" d="M504.0 110.6L567.0 110.6"/>
  <path class="s2" d="M420.0 245.0L461.2 245.0"/><path class="f2" d="M462.0 245.0L451.0 240.0L451.0 250.0Z"/>
  <path class="s3" d="M420.0 245.0L440.6 212.1"/><path class="f3" d="M441.0 211.4L430.9 218.1L439.4 223.4Z"/>
  <path class="s1" d="M420.0 245.0L564.1 113.3"/><path class="f1" d="M567.0 110.6L555.5 114.3L562.3 121.7Z"/>
  <text x="483.0" y="265.0" text-anchor="middle">1.5</text>
  <text x="495.0" y="114.6" text-anchor="end">4.0</text>
  <text class="ti" x="575.0" y="106.6">V</text>
</svg>
<figcaption>One vector, two coordinate systems. The arrow $V$ is the same object; its components, counted along the grid lines, are $(3.5,\,3.2)$ on the left and $(1.5,\,4.0)$ on the right. The basis vectors (orange, green) change one way, the components change the opposite way, and $V=V^\mu\partial_\mu$ does not change.</figcaption>
</figure>

The rest of the page builds one object from another in this order:

```mermaid
graph LR
    MET["Metric<br/>distances"] --> CHR["Connection<br/>comparing directions"]
    CHR --> GEO["Geodesics<br/>free fall"]
    CHR --> RIE["Riemann tensor<br/>curvature, tides"]
    RIE --> RIC["Ricci and<br/>Einstein tensors"]
    RIC --> EFE["Field equations"]
    MAT["Stress-energy<br/>of matter"] --> EFE
```

## Manifolds and Tangent Spaces

A **smooth manifold** $M$ of dimension $n$ is a space covered by overlapping coordinate charts $x^\mu: U \to \mathbb{R}^n$ with smooth transition functions on the overlaps. Spacetime is a four-dimensional manifold. A bare manifold has no notion of distance, straightness, or parallelism; the metric and the connection supply them.

### Vectors

At each point $p$ there is a **tangent space** $T_pM$. A tangent vector is identified with a directional derivative: a curve $x^\mu(\lambda)$ through $p$ defines the operator

$$V[f] = \left.\frac{d}{d\lambda} f\bigl(x(\lambda)\bigr)\right|_p = \frac{dx^\mu}{d\lambda}\,\partial_\mu f$$

so the coordinate derivatives $\partial_\mu \equiv \partial/\partial x^\mu$ form a basis and $V = V^\mu \partial_\mu$. The components $V^\mu$ carry an upper (contravariant) index.

### Covectors

The dual space $T^*_pM$ consists of linear maps from vectors to numbers. Its elements are **covectors** or one-forms, $\omega = \omega_\mu\, dx^\mu$, where the basis $dx^\mu$ is defined by $dx^\mu(\partial_\nu) = \delta^\mu_\nu$. The pairing $\omega(V) = \omega_\mu V^\mu$ is a coordinate-independent number. The gradient of a function, $df = \partial_\mu f\, dx^\mu$, is the prototypical covector.

### Transformation laws

Under a change of coordinates $x^\mu \to x'^\mu$ the chain rule gives

$$V'^\mu = \frac{\partial x'^\mu}{\partial x^\nu}\, V^\nu, \qquad \omega'_\mu = \frac{\partial x^\nu}{\partial x'^\mu}\, \omega_\nu$$

A **$(k,l)$ tensor** has $k$ upper and $l$ lower indices and transforms with one such factor per index:

$$T'^{\mu_1 \cdots \mu_k}{}_{\nu_1 \cdots \nu_l} = \frac{\partial x'^{\mu_1}}{\partial x^{\alpha_1}} \cdots \frac{\partial x'^{\mu_k}}{\partial x^{\alpha_k}}\, \frac{\partial x^{\beta_1}}{\partial x'^{\nu_1}} \cdots \frac{\partial x^{\beta_l}}{\partial x'^{\nu_l}}\, T^{\alpha_1 \cdots \alpha_k}{}_{\beta_1 \cdots \beta_l}$$

Equivalently, a $(k,l)$ tensor is a multilinear map taking $k$ covectors and $l$ vectors to a number. Its components depend on the coordinates; the object does not.

| Type | Examples | Meaning |
|---|---|---|
| $(0,0)$ | Scalar field $\phi$, Ricci scalar $R$ | A number at each point, the same in all coordinates |
| $(1,0)$ | Four-velocity $u^\mu$, Killing vector $K^\mu$ | Direction and rate of change along a curve |
| $(0,1)$ | Gradient $\partial_\mu \phi$, four-momentum $p_\mu$ | Linear function of vectors |
| $(0,2)$ | Metric $g_{\mu\nu}$, stress–energy $T_{\mu\nu}$, Ricci $R_{\mu\nu}$ | Bilinear function of two vectors |
| $(1,1)$ | Kronecker delta $\delta^\mu_\nu$, a linear map on vectors | Maps vectors to vectors |
| $(1,3)$ | Riemann tensor $R^\rho{}_{\sigma\mu\nu}$ | Change of a vector transported around an infinitesimal loop |

### Tensor operations

All of the following produce tensors from tensors, so equations built from them are automatically covariant:

- **Linear combination** of tensors of the same type at the same point.
- **Outer product**: $(A \otimes B)^{\mu}{}_{\nu\rho} = A^\mu{}_\nu B_\rho$.
- **Contraction** of one upper with one lower index: $T^\mu{}_{\mu\nu}$ is a $(0,1)$ tensor.
- **Symmetrization and antisymmetrization** over indices of the same position.
- **Raising and lowering** with the metric (below).

Partial derivatives of tensor components are *not* tensors except for scalars; this is what the covariant derivative repairs.

## The Metric

The **metric** $g_{\mu\nu}$ is a symmetric, non-degenerate $(0,2)$ tensor. It defines the invariant line element

$$ds^2 = g_{\mu\nu}\, dx^\mu dx^\nu$$

which gives proper time along timelike curves ($d\tau^2 = -ds^2$) and proper distance along spacelike ones. Non-degeneracy ($\det g \neq 0$) guarantees an inverse $g^{\mu\nu}$ with $g^{\mu\lambda} g_{\lambda\nu} = \delta^\mu_\nu$. A Lorentzian metric has signature $(-,+,+,+)$.

At any point one can choose coordinates (Riemann normal coordinates, or a local inertial frame) in which

$$g_{\mu\nu}(p) = \eta_{\mu\nu}, \qquad \partial_\lambda g_{\mu\nu}(p) = 0$$

The second derivatives cannot all be removed. There are $10\times10 = 100$ of them, and the third-order terms of a coordinate change offer only $4\times20 = 80$ free numbers to cancel them with. The 20 combinations that survive are the components of the Riemann tensor. This is the mathematical content of the equivalence principle: spacetime is locally Minkowskian, and gravity shows up only in second derivatives of the metric as tidal effects.

### Raising and lowering indices

The metric identifies vectors with covectors:

$$V_\mu = g_{\mu\nu} V^\nu, \qquad V^\mu = g^{\mu\nu} V_\nu$$

Inner products $U \cdot V = g_{\mu\nu} U^\mu V^\nu = U_\mu V^\mu$ are scalars. A vector is **timelike** if $V \cdot V < 0$, **null** if $V \cdot V = 0$, and **spacelike** if $V \cdot V > 0$. The invariant volume element is $\sqrt{-g}\, d^4x$ with $g = \det g_{\mu\nu}$, because $\sqrt{-g}$ transforms with the inverse of the Jacobian of $d^4x$.

### Example: the 2-sphere

The sphere of radius $a$ in coordinates $(\theta, \phi)$ has $ds^2 = a^2 d\theta^2 + a^2 \sin^2\theta\, d\phi^2$:

$$g_{\mu\nu} = \begin{pmatrix} a^2 & 0 \\ 0 & a^2 \sin^2\theta \end{pmatrix}, \qquad g^{\mu\nu} = \begin{pmatrix} a^{-2} & 0 \\ 0 & a^{-2}\sin^{-2}\theta \end{pmatrix}$$

It is the simplest curved space, and every quantity below can be computed for it by hand.

## The Connection and Covariant Derivative

Under a coordinate change, $\partial_\mu V^\nu$ picks up a term involving second derivatives of the coordinate transformation, so it is not a tensor. Geometrically, differentiating requires comparing vectors at neighboring points, which live in different tangent spaces; one needs a rule, the **connection**, for carrying a vector from one to the other.

### Definition

The **covariant derivative** adds correction terms linear in the connection coefficients $\Gamma^\lambda_{\mu\nu}$:

$$\nabla_\mu V^\nu = \partial_\mu V^\nu + \Gamma^\nu_{\mu\lambda} V^\lambda, \qquad \nabla_\mu \omega_\nu = \partial_\mu \omega_\nu - \Gamma^\lambda_{\mu\nu}\, \omega_\lambda$$

Each upper index gets a $+\Gamma$ term and each lower index a $-\Gamma$ term; on scalars $\nabla_\mu f = \partial_\mu f$. For example,

$$\nabla_\lambda T^\mu{}_\nu = \partial_\lambda T^\mu{}_\nu + \Gamma^\mu_{\lambda\sigma} T^\sigma{}_\nu - \Gamma^\sigma_{\lambda\nu} T^\mu{}_\sigma$$

The $\Gamma$ are not tensor components; their inhomogeneous transformation cancels that of the partial derivative. They can be set to zero at any single point by choice of coordinates, but not in a neighborhood if the space is curved.

### The Levi-Civita connection

General relativity uses the unique connection that is

- **metric-compatible**, $\nabla_\lambda g_{\mu\nu} = 0$, so that parallel transport preserves lengths and angles, and
- **torsion-free**, $\Gamma^\lambda_{\mu\nu} = \Gamma^\lambda_{\nu\mu}$.

Writing out $\nabla_\lambda g_{\mu\nu} = 0$ for the three cyclic permutations of the indices, adding two and subtracting the third, gives the **Christoffel symbols**

$$\Gamma^\lambda_{\mu\nu} = \frac{1}{2} g^{\lambda\sigma}\left(\partial_\mu g_{\sigma\nu} + \partial_\nu g_{\mu\sigma} - \partial_\sigma g_{\mu\nu}\right)$$

Metric compatibility also means $\nabla$ commutes with raising and lowering indices. Alternative theories (Einstein–Cartan theory, teleparallel gravity) relax torsion-freeness or use a different connection, but they are not needed for standard GR.

**Sphere example.** The only non-zero metric derivative is $\partial_\theta g_{\phi\phi} = 2a^2 \sin\theta\cos\theta$, giving

$$\Gamma^\theta_{\phi\phi} = -\sin\theta\cos\theta, \qquad \Gamma^\phi_{\theta\phi} = \Gamma^\phi_{\phi\theta} = \cot\theta$$

with all others zero.

### Parallel transport

A vector $V^\mu$ is **parallel transported** along a curve $x^\mu(\lambda)$ with tangent $u^\mu = dx^\mu/d\lambda$ if

$$\frac{DV^\mu}{d\lambda} \equiv u^\nu \nabla_\nu V^\mu = \frac{dV^\mu}{d\lambda} + \Gamma^\mu_{\nu\lambda}\, u^\nu V^\lambda = 0$$

In words: at each small step, move the vector without turning it relative to the surface. On a curved space the result of carrying a vector between two points depends on the path, and around a closed loop the vector returns rotated. This is **holonomy**. For a small loop the rotation is proportional to the enclosed area times the curvature; on any 2-surface the total rotation equals the integral of the Gaussian curvature over the enclosed region.

{% include lab.html id="curvature" title="Parallel transport on a sphere" caption="Press Play. The blue arrow is carried around the loop and never turned relative to the surface, yet it comes back pointing in a new direction (orange). Drag P, Q and R to reshape the triangle, drag elsewhere to turn the sphere. Every loop you try lands on the same straight line, whose slope is the curvature: rotation = area × 1/a². Make the loop small and both go to zero, which is why a small enough patch looks flat. On a circle of latitude, try 90°, a great circle: it is a geodesic, and the arrow keeps a constant angle to the path." %}

A clean case to remember is the triangle from the north pole to the equator, a quarter of the way around, and back. It has three right angles, encloses one eighth of the sphere, $\pi a^2/2$, and rotates the vector by exactly $90°$.

### Lie derivative and Killing vectors

A second, connection-independent derivative compares tensors along the flow of a vector field $K^\mu$. This **Lie derivative** acts on the metric as

$$\mathcal{L}_K\, g_{\mu\nu} = \nabla_\mu K_\nu + \nabla_\nu K_\mu$$

The metric is invariant under the flow (a symmetry, or **isometry**) exactly when $K$ satisfies **Killing's equation**

$$\nabla_{(\mu} K_{\nu)} = 0$$

Killing vectors produce conserved quantities: along any geodesic with tangent $u^\mu$, $K_\mu u^\mu$ is constant. In a static, spherically symmetric spacetime such as Schwarzschild, the time-translation Killing vector $\partial_t$ gives the conserved energy per unit mass $E = -u_t$, and the rotational Killing vector $\partial_\phi$ gives the conserved angular momentum $L = u_\phi$. These two constants reduce orbit problems to one-dimensional effective-potential problems. A maximally symmetric space in $n$ dimensions has $n(n+1)/2$ Killing vectors: 10 for Minkowski space (the Poincaré group), 3 for the 2-sphere.

## Geodesics

A **geodesic** is a curve that parallel transports its own tangent, $u^\nu \nabla_\nu u^\mu = 0$. In coordinates this is the **geodesic equation**

$$\frac{d^2 x^\mu}{d\lambda^2} + \Gamma^\mu_{\alpha\beta}\, \frac{dx^\alpha}{d\lambda}\frac{dx^\beta}{d\lambda} = 0$$

where $\lambda$ is an **affine parameter**, unique up to $\lambda \to a\lambda + b$. For massive particles one takes proper time $\tau$, so $u^\mu$ is the four-velocity and $u \cdot u = -1$; for light, $u \cdot u = 0$. Freely falling bodies follow timelike geodesics and light follows null geodesics. There is no gravitational force term: the apparent force is the Christoffel term.

**Newtonian limit.** For slow motion ($dx^i/d\tau \ll dt/d\tau$) in a weak static field with $g_{00} = -(1 + 2\Phi)$, the only significant Christoffel symbol is $\Gamma^i_{00} = -\tfrac{1}{2}\partial_i h_{00} = \partial_i\Phi$ (using $h_{00} = -2\Phi$), and with $dt/d\tau \approx 1$ the geodesic equation becomes

$$\frac{d^2 x^i}{dt^2} = -\partial_i \Phi$$

which is Newton's law of gravitation.

### Geodesics as extremal proper time

Timelike geodesics extremize (locally maximize) the proper time

$$\tau = \int \sqrt{-g_{\mu\nu}\,\frac{dx^\mu}{d\lambda}\frac{dx^\nu}{d\lambda}}\; d\lambda$$

between two events, which is the geometric content of the twin paradox in [special relativity](special-relativity.html#the-twin-paradox). In practice it is easier to use the Lagrangian $L = \tfrac{1}{2} g_{\mu\nu}\dot x^\mu \dot x^\nu$, which gives the same equations with an affine parameter. Its Euler–Lagrange equations reproduce the geodesic equation, so the Christoffel symbols can be read off without evaluating the formula.

**Sphere example.** With $L = \tfrac{1}{2}a^2(\dot\theta^2 + \sin^2\theta\,\dot\phi^2)$ the Euler–Lagrange equations are

$$\ddot\theta - \sin\theta\cos\theta\,\dot\phi^2 = 0, \qquad \ddot\phi + 2\cot\theta\,\dot\theta\,\dot\phi = 0$$

Comparison with the geodesic equation gives $\Gamma^\theta_{\phi\phi} = -\sin\theta\cos\theta$ and $\Gamma^\phi_{\theta\phi} = \cot\theta$ (the factor 2 counts both orderings of the symmetric lower indices). The solutions are great circles; $\phi$ has no explicit appearance, so $\sin^2\theta\,\dot\phi$ is conserved, the Killing constant associated with $\partial_\phi$.

### Geodesic deviation

Initially parallel lines stay parallel only in flat space. How they converge or spread is the second way to measure curvature from inside.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 310" role="img" aria-label="Separation of two geodesics leaving a point at a small angle, on surfaces of positive, zero and negative curvature">
  <path class="grid" d="M60.0 18V264"/>
  <text class="t2" x="60" y="282" text-anchor="middle">0</text>
  <path class="grid" d="M221.0 18V264"/>
  <text class="t2" x="221" y="282" text-anchor="middle">π/4</text>
  <path class="grid" d="M382.0 18V264"/>
  <text class="t2" x="382" y="282" text-anchor="middle">π/2</text>
  <path class="grid" d="M543.0 18V264"/>
  <text class="t2" x="543" y="282" text-anchor="middle">3π/4</text>
  <path class="grid" d="M704.0 18V264"/>
  <text class="t2" x="704" y="282" text-anchor="middle">π</text>
  <path class="grid" d="M60 264.0H704"/>
  <text class="t2" x="52" y="268" text-anchor="end">0</text>
  <path class="grid" d="M60 202.5H704"/>
  <text class="t2" x="52" y="206" text-anchor="end">1</text>
  <path class="grid" d="M60 141.0H704"/>
  <text class="t2" x="52" y="145" text-anchor="end">2</text>
  <path class="grid" d="M60 79.5H704"/>
  <text class="t2" x="52" y="84" text-anchor="end">3</text>
  <path class="grid" d="M60 18.0H704"/>
  <text class="t2" x="52" y="22" text-anchor="end">4</text>
  <path class="axis" d="M60 18V264H704"/>
  <text x="382" y="302" text-anchor="middle">distance travelled s / a</text>
  <text transform="translate(16 141) rotate(-90)" text-anchor="middle">separation (units of a δ)</text>
  <path class="s1" d="M60.0 264.0L67.2 261.8L74.5 259.7L81.7 257.5L88.9 255.3L96.2 253.2L103.4 251.1L110.7 249.0L117.9 246.9L125.1 244.8L132.4 242.7L139.6 240.7L146.8 238.7L154.1 236.8L161.3 234.8L168.5 232.9L175.8 231.1L183.0 229.3L190.2 227.5L197.5 225.8L204.7 224.1L212.0 222.5L219.2 220.9L226.4 219.4L233.7 217.9L240.9 216.5L248.1 215.2L255.4 213.9L262.6 212.6L269.8 211.5L277.1 210.4L284.3 209.4L291.6 208.4L298.8 207.5L306.0 206.7L313.3 205.9L320.5 205.2L327.7 204.6L335.0 204.1L342.2 203.7L349.4 203.3L356.7 203.0L363.9 202.7L371.1 202.6L378.4 202.5L385.6 202.5L392.9 202.6L400.1 202.7L407.3 203.0L414.6 203.3L421.8 203.7L429.0 204.1L436.3 204.6L443.5 205.2L450.7 205.9L458.0 206.7L465.2 207.5L472.4 208.4L479.7 209.4L486.9 210.4L494.2 211.5L501.4 212.6L508.6 213.9L515.9 215.2L523.1 216.5L530.3 217.9L537.6 219.4L544.8 220.9L552.0 222.5L559.3 224.1L566.5 225.8L573.8 227.5L581.0 229.3L588.2 231.1L595.5 232.9L602.7 234.8L609.9 236.8L617.2 238.7L624.4 240.7L631.6 242.7L638.9 244.8L646.1 246.9L653.3 249.0L660.6 251.1L667.8 253.2L675.1 255.3L682.3 257.5L689.5 259.7L696.8 261.8L704.0 264.0"/>
  <path class="s3" d="M60.0 264.0L67.2 261.8L74.5 259.7L81.7 257.5L88.9 255.3L96.2 253.1L103.4 251.0L110.7 248.8L117.9 246.6L125.1 244.5L132.4 242.3L139.6 240.1L146.8 237.9L154.1 235.8L161.3 233.6L168.5 231.4L175.8 229.3L183.0 227.1L190.2 224.9L197.5 222.8L204.7 220.6L212.0 218.4L219.2 216.2L226.4 214.1L233.7 211.9L240.9 209.7L248.1 207.6L255.4 205.4L262.6 203.2L269.8 201.0L277.1 198.9L284.3 196.7L291.6 194.5L298.8 192.4L306.0 190.2L313.3 188.0L320.5 185.8L327.7 183.7L335.0 181.5L342.2 179.3L349.4 177.2L356.7 175.0L363.9 172.8L371.1 170.7L378.4 168.5L385.6 166.3L392.9 164.1L400.1 162.0L407.3 159.8L414.6 157.6L421.8 155.5L429.0 153.3L436.3 151.1L443.5 148.9L450.7 146.8L458.0 144.6L465.2 142.4L472.4 140.3L479.7 138.1L486.9 135.9L494.2 133.7L501.4 131.6L508.6 129.4L515.9 127.2L523.1 125.1L530.3 122.9L537.6 120.7L544.8 118.6L552.0 116.4L559.3 114.2L566.5 112.0L573.8 109.9L581.0 107.7L588.2 105.5L595.5 103.4L602.7 101.2L609.9 99.0L617.2 96.8L624.4 94.7L631.6 92.5L638.9 90.3L646.1 88.2L653.3 86.0L660.6 83.8L667.8 81.6L675.1 79.5L682.3 77.3L689.5 75.1L696.8 73.0L704.0 70.8"/>
  <path class="s2" d="M60.0 264.0L67.2 261.8L74.5 259.7L81.7 257.5L88.9 255.3L96.2 253.1L103.4 250.9L110.7 248.6L117.9 246.4L125.1 244.1L132.4 241.8L139.6 239.5L146.8 237.2L154.1 234.8L161.3 232.4L168.5 229.9L175.8 227.4L183.0 224.8L190.2 222.2L197.5 219.6L204.7 216.9L212.0 214.1L219.2 211.3L226.4 208.4L233.7 205.4L240.9 202.4L248.1 199.3L255.4 196.1L262.6 192.8L269.8 189.5L277.1 186.0L284.3 182.4L291.6 178.8L298.8 175.0L306.0 171.2L313.3 167.2L320.5 163.0L327.7 158.8L335.0 154.4L342.2 149.9L349.4 145.3L356.7 140.5L363.9 135.6L371.1 130.4L378.4 125.2L385.6 119.7L392.9 114.1L400.1 108.3L407.3 102.3L414.6 96.1L421.8 89.6L429.0 83.0L436.3 76.1L443.5 69.1L450.7 61.7L458.0 54.1L465.2 46.3L472.4 38.1L479.7 29.7L486.9 21.0"/>
  <text x="554" y="217">sphere, K = 1/a²: sin s</text>
  <text x="574" y="123">flat, K = 0: s</text>
  <text x="413" y="92" text-anchor="end">saddle, K = −1/a²: sinh s</text>
</svg>
<figcaption>Two geodesics leave a point with a small angle $\delta$ between them. Their separation $\xi$ obeys $\ddot\xi=-K\xi$, the two-dimensional form of the equation below. On a sphere they re-converge at the antipode, as meridians do at the pole. Measuring $\xi(s)$ measures the curvature without leaving the surface.</figcaption>
</figure>

Let $S^\mu$ be the separation vector between two neighbouring geodesics with tangent $u^\mu$. Its second covariant derivative along the curves is

$$\frac{D^2 S^\mu}{d\tau^2} = R^\mu{}_{\nu\rho\sigma}\, u^\nu u^\rho S^\sigma$$

In flat spacetime nearby free-fallers keep a constant relative velocity. In a gravitational field they accelerate relative to each other: this is **tidal gravity**, and the Riemann tensor is its complete description. The [falling dust ball](general-relativity.html#curvature-tidal-forces) shows it in three dimensions, and gravitational-wave detectors measure exactly this quantity.

## Curvature

### The Riemann tensor

Curvature is the failure of covariant derivatives to commute. For the Levi-Civita connection,

$$[\nabla_\mu, \nabla_\nu]\, V^\rho = R^\rho{}_{\sigma\mu\nu}\, V^\sigma$$

which defines the **Riemann tensor**. In terms of the connection,

$$R^\rho{}_{\sigma\mu\nu} = \partial_\mu \Gamma^\rho_{\nu\sigma} - \partial_\nu \Gamma^\rho_{\mu\sigma} + \Gamma^\rho_{\mu\lambda}\Gamma^\lambda_{\nu\sigma} - \Gamma^\rho_{\nu\lambda}\Gamma^\lambda_{\mu\sigma}$$

The Riemann tensor vanishes everywhere if and only if the spacetime is flat, meaning that coordinates exist in which $g_{\mu\nu} = \eta_{\mu\nu}$ throughout a region. It captures three equivalent signatures of curvature: non-commuting derivatives, holonomy around loops, and geodesic deviation.

Whether a singularity is physical or a coordinate artifact is decided by scalar invariants built from curvature, since individual components depend on the coordinates. For the Schwarzschild metric the metric component $g_{rr}$ diverges at $r = 2GM$, but the **Kretschmann scalar** $R_{\mu\nu\rho\sigma}R^{\mu\nu\rho\sigma} = 48G^2M^2/r^6$ is finite there, so the horizon is a coordinate singularity. The same scalar diverges at $r = 0$, a genuine curvature singularity. See [Black Holes](black-holes.html#the-schwarzschild-solution).

### Symmetries and the Bianchi identities

With the first index lowered, the Riemann tensor satisfies

$$R_{\rho\sigma\mu\nu} = -R_{\sigma\rho\mu\nu} = -R_{\rho\sigma\nu\mu} = R_{\mu\nu\rho\sigma}, \qquad R_{\rho[\sigma\mu\nu]} = 0$$

The last is the **first (algebraic) Bianchi identity**. Together these leave $n^2(n^2 - 1)/12$ independent components: 1 in two dimensions, 6 in three, **20** in four. There is also a differential identity, the **second Bianchi identity**,

$$\nabla_{[\lambda} R_{\rho\sigma]\mu\nu} = 0$$

which is the structural key to the field equations.

### Ricci tensor, scalar, and Weyl tensor

Contracting the Riemann tensor gives the symmetric **Ricci tensor** and the **Ricci scalar**:

$$R_{\mu\nu} = R^\lambda{}_{\mu\lambda\nu}, \qquad R = g^{\mu\nu} R_{\mu\nu}$$

The trace-free remainder is the **Weyl tensor** $C_{\rho\sigma\mu\nu}$. In four dimensions

$$R_{\rho\sigma\mu\nu} = C_{\rho\sigma\mu\nu} + \left(g_{\rho[\mu} R_{\nu]\sigma} - g_{\sigma[\mu} R_{\nu]\rho}\right) - \frac{1}{3} R\, g_{\rho[\mu} g_{\nu]\sigma}$$

| Object | Independent components (4D) | Physical role |
|---|---|---|
| Riemann $R_{\rho\sigma\mu\nu}$ | 20 | Complete tidal field |
| Ricci $R_{\mu\nu}$ | 10 | Volume change of a ball of free-falling particles; fixed locally by matter through the field equations |
| Weyl $C_{\rho\sigma\mu\nu}$ | 10 | Shape distortion at fixed volume; the part of curvature that exists in vacuum and propagates as gravitational waves |
| Ricci scalar $R$ | 1 | Trace; in vacuum GR without $\Lambda$, $R = 0$ |

The Weyl tensor is invariant under conformal rescalings $g \to \Omega^2 g$ and vanishes identically in three or fewer dimensions, which is why 3D general relativity has no local propagating degrees of freedom.

**Sphere example.** From the Christoffel symbols,

$$R^\theta{}_{\phi\theta\phi} = \partial_\theta \Gamma^\theta_{\phi\phi} - \Gamma^\theta_{\phi\phi}\Gamma^\phi_{\theta\phi} = (\sin^2\theta - \cos^2\theta) + \cos^2\theta = \sin^2\theta$$

This is the one independent component in two dimensions. Contracting gives $R_{\theta\theta} = 1$ and $R_{\phi\phi} = \sin^2\theta$, that is $R_{\mu\nu} = g_{\mu\nu}/a^2$, and

$$R = g^{\theta\theta} R_{\theta\theta} + g^{\phi\phi} R_{\phi\phi} = \frac{1}{a^2} + \frac{1}{a^2} = \frac{2}{a^2}$$

In two dimensions $R = 2K$, where $K = 1/a^2$ is the Gaussian curvature, consistent with the slope of the line in the lab above.

### The Einstein tensor

Contracting the second Bianchi identity twice gives the **contracted Bianchi identity**:

$$\nabla^\mu G_{\mu\nu} = 0, \qquad G_{\mu\nu} \equiv R_{\mu\nu} - \frac{1}{2} g_{\mu\nu} R$$

The **Einstein tensor** $G_{\mu\nu}$ is divergence-free for every metric, as a geometric identity. This is exactly the property required of anything set equal to a conserved stress–energy tensor.

## The Einstein Field Equations

### Route 1: The Requirement-Driven Argument

Einstein looked for an equation $\mathcal{G}_{\mu\nu} = \kappa\, T_{\mu\nu}$, where $T_{\mu\nu}$ is the **stress–energy tensor** of matter. The left side must be

1. a symmetric $(0,2)$ tensor, like $T_{\mu\nu}$;
2. built from the metric and its first and second derivatives only, so that the equations are second-order like other field equations;
3. divergence-free, because local energy–momentum conservation in curved spacetime is $\nabla^\mu T_{\mu\nu} = 0$;
4. such that the Newtonian limit $\nabla^2\Phi = 4\pi G\rho$ is recovered.

**Lovelock's theorem** (1971) states that in four dimensions the only tensor satisfying 1–3 is a combination $a\,G_{\mu\nu} + b\,g_{\mu\nu}$. Setting $b = \Lambda$ (the cosmological constant) and fixing $a$ and $\kappa$ by requirement 4 gives the **Einstein field equations**

$$G_{\mu\nu} + \Lambda g_{\mu\nu} = 8\pi G\, T_{\mu\nu}$$

or, restoring $c$, $G_{\mu\nu} + \Lambda g_{\mu\nu} = (8\pi G/c^4)\, T_{\mu\nu}$.

Taking the trace ($g^{\mu\nu}g_{\mu\nu} = 4$) gives $-R + 4\Lambda = 8\pi G\, T$, which lets the equations be written in **trace-reversed** form:

$$R_{\mu\nu} = 8\pi G\left(T_{\mu\nu} - \frac{1}{2} T g_{\mu\nu}\right) + \Lambda g_{\mu\nu}$$

In vacuum with $\Lambda = 0$ this reduces to $R_{\mu\nu} = 0$: the Ricci tensor vanishes, but the Weyl tensor, and so tidal gravity, need not.

### Counting equations and degrees of freedom

The field equations are ten coupled, non-linear, second-order PDEs for the ten components of $g_{\mu\nu}$. They are not independent: the contracted Bianchi identity imposes four differential relations. Correspondingly, four of the ten metric components are coordinate (gauge) freedom. Four of the ten equations contain no second time derivatives and are **constraints** on initial data (the Hamiltonian and momentum constraints of the 3+1 split). Each set removes four, so $10 - 4 - 4$ leaves **two** physical degrees of freedom per point, the two polarizations of gravitational waves (see [Counting the Polarizations](gravitational-waves.html#two-polarizations)).

### The Newtonian Limit

Take a weak, static field $g_{\mu\nu} = \eta_{\mu\nu} + h_{\mu\nu}$ with $h_{00} = -2\Phi$, and non-relativistic matter (dust) with $T_{00} = \rho$ and $T = g^{\mu\nu}T_{\mu\nu} \approx -\rho$. The time–time component of the trace-reversed equations (with $\Lambda = 0$) is

$$R_{00} = 8\pi G\left(\rho - \frac{1}{2}\rho\right) = 4\pi G\rho$$

For a static weak field, $R_{00} \approx \partial_i \Gamma^i_{00} = \nabla^2\Phi$ to first order. So

$$\nabla^2 \Phi = 4\pi G\, \rho$$

the Poisson equation of Newtonian gravity. This fixes the coupling $\kappa = 8\pi G$.

### Route 2: The Einstein–Hilbert Action

The same equations follow from the action

$$S = \frac{1}{16\pi G}\int d^4x\, \sqrt{-g}\,\left(R - 2\Lambda\right) + S_m$$

where $S_m$ is the matter action. Varying with respect to the inverse metric requires

$$\delta\sqrt{-g} = -\frac{1}{2}\sqrt{-g}\, g_{\mu\nu}\, \delta g^{\mu\nu}, \qquad \delta R = R_{\mu\nu}\,\delta g^{\mu\nu} + g_{\mu\nu}\,\Box\,\delta g^{\mu\nu} - \nabla_\mu\nabla_\nu\,\delta g^{\mu\nu}$$

with $\Box = \nabla^\lambda\nabla_\lambda$. The last two terms of $\delta R$ are total divergences (from the Palatini identity) and integrate to a boundary term. For a well-posed variational principle with the metric fixed on the boundary, that term is cancelled by adding the **Gibbons–Hawking–York** boundary term to the action. The gravitational variation is then

$$\delta S_{EH} = \frac{1}{16\pi G}\int d^4x\, \sqrt{-g}\,\left(R_{\mu\nu} - \frac{1}{2} g_{\mu\nu} R + \Lambda g_{\mu\nu}\right)\delta g^{\mu\nu}$$

Defining the stress–energy tensor by

$$T_{\mu\nu} = -\frac{2}{\sqrt{-g}}\,\frac{\delta S_m}{\delta g^{\mu\nu}}$$

and requiring $\delta S = 0$ for all $\delta g^{\mu\nu}$ gives $G_{\mu\nu} + \Lambda g_{\mu\nu} = 8\pi G\, T_{\mu\nu}$.

The action route makes three things explicit:

- $G_{\mu\nu}$ appears because it is the metric variation of $\sqrt{-g}\,R$.
- $\nabla^\mu T_{\mu\nu} = 0$ follows from the diffeomorphism invariance of $S_m$ whenever the matter fields obey their equations of motion; it is a Noether identity, not an extra assumption.
- The cosmological constant is a constant term in the Lagrangian, equivalent to a vacuum energy density $\rho_\Lambda = \Lambda/8\pi G$.

It is also the starting point for coupling other fields, for higher-curvature corrections, and for [quantization](quantum-gravity.html#perturbative-quantum-gravity).

### Interpreting the equations

The field equations relate the part of curvature that is locally determined by matter (Ricci) to the energy, momentum, pressure and stress of that matter. The Weyl part is not fixed locally; it is determined by boundary conditions and by distant sources, and it carries gravitational waves. Because the equations are non-linear, gravitational fields themselves act as sources, which leads to black holes, gravitational-wave emission and the dynamics of an expanding universe.

## Worked Example: the Schwarzschild Solution

The static, spherically symmetric vacuum solution illustrates the whole chain. The most general static, spherically symmetric metric can be written

$$ds^2 = -e^{2\alpha(r)}\,dt^2 + e^{2\beta(r)}\,dr^2 + r^2\left(d\theta^2 + \sin^2\theta\,d\phi^2\right)$$

Computing the Christoffel symbols and the Ricci tensor, the vacuum equations $R_{\mu\nu} = 0$ reduce to ordinary differential equations. The combination $R_{tt}e^{-2\alpha} + R_{rr}e^{-2\beta} = 0$ gives $\alpha' + \beta' = 0$, so $\alpha = -\beta$ after rescaling $t$, and $R_{\theta\theta} = 0$ then gives $\bigl(r e^{2\alpha}\bigr)' = 1$, that is $e^{2\alpha} = 1 - r_s/r$. Matching the Newtonian limit $g_{00} \approx -(1 + 2\Phi)$ with $\Phi = -GM/r$ fixes $r_s = 2GM$:

$$ds^2 = -\left(1 - \frac{2GM}{r}\right)dt^2 + \left(1 - \frac{2GM}{r}\right)^{-1}dr^2 + r^2\left(d\theta^2 + \sin^2\theta\,d\phi^2\right)$$

By **Birkhoff's theorem** this is the unique spherically symmetric vacuum solution, so it describes the exterior of any spherical body, static or not. The horizon, orbits and light bending are developed on the [Black Holes](black-holes.html) and [General Relativity](general-relativity.html) pages.

## Computing Curvature in Practice

Hand computation of curvature is error-prone beyond simple metrics, and symbolic algebra is standard. Widely used tools include xAct (xTensor, xCoba) for Mathematica, SageManifolds (part of SageMath), Cadabra, Maxima's ctensor package, and SymPy in Python. The following SymPy script computes the Christoffel symbols, Riemann tensor, Ricci tensor and Ricci scalar of the 2-sphere directly from the formulas above; changing `coords` and `g` handles any metric.

```python
import sympy as sp

theta, phi, a = sp.symbols("theta phi a", positive=True)
coords = [theta, phi]
g = sp.Matrix([[a**2, 0], [0, a**2 * sp.sin(theta)**2]])
ginv = g.inv()
n = len(coords)

# Gamma[l][m][k] = Gamma^l_{mk} = 1/2 g^{ls} (d_m g_{sk} + d_k g_{ms} - d_s g_{mk})
Gamma = [[[sp.simplify(sum(ginv[l, s] * (sp.diff(g[s, k], coords[m])
                                        + sp.diff(g[m, s], coords[k])
                                        - sp.diff(g[m, k], coords[s]))
                           for s in range(n)) / 2)
           for k in range(n)] for m in range(n)] for l in range(n)]

def riemann(r, s, m, v):
    """R^r_{s m v} = d_m Gamma^r_{vs} - d_v Gamma^r_{ms}
                     + Gamma^r_{ml} Gamma^l_{vs} - Gamma^r_{vl} Gamma^l_{ms}"""
    expr = sp.diff(Gamma[r][v][s], coords[m]) - sp.diff(Gamma[r][m][s], coords[v])
    expr += sum(Gamma[r][m][l] * Gamma[l][v][s] - Gamma[r][v][l] * Gamma[l][m][s]
                for l in range(n))
    return sp.simplify(expr)

# Ricci tensor R_{sv} = R^r_{s r v}, Ricci scalar R = g^{sv} R_{sv}
ricci = sp.Matrix(n, n, lambda s, v: sp.simplify(sum(riemann(r, s, r, v) for r in range(n))))
R = sp.simplify(sum(ginv[i, j] * ricci[i, j] for i in range(n) for j in range(n)))

print(Gamma[0][1][1], Gamma[1][0][1])  # -sin(2*theta)/2, 1/tan(theta)
print(sp.trigsimp(ricci[1, 1]))        # an expression equal to sin(theta)**2
print(R)                               # 2/a**2
```

SymPy may print trigonometric results in equivalent forms (for example $-\sin 2\theta/2$ for $-\sin\theta\cos\theta$). For four-dimensional metrics the nested-list approach is still practical, but dedicated packages exploit the Riemann symmetries and are much faster. Numerical relativity codes (such as the Einstein Toolkit) solve the field equations in 3+1 form rather than working with the covariant tensors directly; see [Computational Physics](../computational-physics/).

## See also

- [General Relativity](general-relativity.html): the equivalence principle and the physical content of the field equations.
- [Black Holes](black-holes.html): the exact solutions this machinery is most used for.
- [Gravitational Waves](gravitational-waves.html): the field equations linearized.
- [Toward Quantum Gravity](quantum-gravity.html): what happens when the Einstein–Hilbert action is quantized.
- [Lagrangian and Hamiltonian Mechanics](../classical-mechanics/lagrangian-hamiltonian.html): variational principles in a simpler setting.
