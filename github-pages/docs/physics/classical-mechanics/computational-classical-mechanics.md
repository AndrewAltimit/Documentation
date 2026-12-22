---
layout: docs
title: "Classical Mechanics: Computational Methods"
description: "Integrating the equations of motion so that orbits, energies and constraints stay right for millions of steps: symplectic and variational methods, molecular dynamics and N-body codes."
permalink: /docs/physics/classical-mechanics/computational-classical-mechanics.html
---

**Geometric numerical integration** is the design of time-stepping methods that keep the qualitative structure of the equations of motion: the symplectic form, time-reversibility, conservation laws and constraints. This page explains why a second-order method can beat a fourth-order one over a long run, how to choose an integrator, and how the same ideas run molecular dynamics and planetary simulations. The underlying geometry is developed in [Geometric Formalism](geometric-mechanics.html), and general-purpose ODE, PDE and Monte Carlo methods in [Computational Physics](../computational-physics/).

{% include lab.html id="integrators" title="Three integrators on a Kepler orbit" caption="Euler spirals outward at once. RK4 begins far more accurate than leapfrog, but its energy error climbs steadily while leapfrog stays level. Speed up the run to see the lines cross, or tick the equal-cost box to charge RK4 for its four force evaluations per step. Leapfrog is not exact either: its ellipse slowly turns, which is a phase error." %}

## Why structure matters

A numerical integrator advances the state by a discrete step $h$ and makes a small local error at each step. In a generic mechanical simulation these errors are not random. They consistently push the solution in one direction, violating the conservation laws that define the dynamics: energy drifts, orbits spiral inward or outward, and after enough steps the simulated system no longer resembles the physical one.

Hamilton's equations are a special class of ODE. Their flow preserves the symplectic 2-form, and hence phase-space volume. Integrators that preserve the same structure, called **symplectic integrators**, are often *less* accurate per step than a high-order Runge–Kutta method. Over long runs they are far more faithful, because their energy error stays bounded instead of growing. For a more eccentric orbit and a thousand revolutions the bookkeeping looks like this:

<figure class="fig fig--wide">
<svg viewBox="0 0 720 318" role="img" aria-label="Relative energy error against number of orbits for four integrators">
<path class="grid" d="M70.0 36.0L70.0 270.0"/><text class="t2" x="70" y="288" text-anchor="middle">1</text><path class="grid" d="M280.0 36.0L280.0 270.0"/><text class="t2" x="280" y="288" text-anchor="middle">10</text><path class="grid" d="M490.0 36.0L490.0 270.0"/><text class="t2" x="490" y="288" text-anchor="middle">100</text><path class="grid" d="M700.0 36.0L700.0 270.0"/><text class="t2" x="700" y="288" text-anchor="middle">1000</text><path class="grid" d="M70.0 270.0L700.0 270.0"/><text class="t2" x="63" y="274" text-anchor="end">10⁻⁵</text><path class="grid" d="M70.0 227.3L700.0 227.3"/><text class="t2" x="63" y="231" text-anchor="end">10⁻⁴</text><path class="grid" d="M70.0 184.6L700.0 184.6"/><text class="t2" x="63" y="189" text-anchor="end">10⁻³</text><path class="grid" d="M70.0 141.8L700.0 141.8"/><text class="t2" x="63" y="146" text-anchor="end">10⁻²</text><path class="grid" d="M70.0 99.1L700.0 99.1"/><text class="t2" x="63" y="103" text-anchor="end">10⁻¹</text><path class="grid" d="M70.0 56.4L700.0 56.4"/><text class="t2" x="63" y="60" text-anchor="end">10⁰</text><path class="axis" d="M70 36V270H700"/><text class="t2" x="385" y="308" text-anchor="middle">orbits completed</text><text class="t2" x="66" y="26">largest relative energy error</text><path class="s1" d="M70.0 140.4L700.0 140.4"/><path class="s2" d="M70.0 247.5L133.2 235.8L170.2 228.7L216.8 219.6L247.5 213.5L280.0 207.0L343.2 194.2L380.2 186.6L426.8 177.0L457.5 170.9L490.0 164.3L553.2 151.6L590.2 144.1L616.4 138.6L636.8 134.6L667.5 128.2L700.0 121.5"/><path class="s3" d="M70.0 206.1L700.0 206.1"/><path class="s4 dash" d="M70.0 62.0L247.5 62.0L280.0 54.0L700.0 54.0"/><text x="80" y="131">Leapfrog, 1 force evaluation per step</text><text x="690" y="226" text-anchor="end">Yoshida 4th order, 3 per step</text><text x="297" y="168">RK4, 4 per step</text><text x="80" y="82">Forward Euler: over 70% wrong within the first orbit</text><circle class="f2" cx="607.3" cy="140.4" r="5"/><text class="t2" x="609" y="162">cross near 360</text>
</svg>
<figcaption>Kepler orbit with eccentricity 0.5 and a fixed step of 1/100 of the period. RK4 starts three hundred times more accurate than leapfrog, then drifts linearly and falls behind. The two symplectic methods stay in a fixed band.</figcaption>
</figure>

The choice of method follows from the problem's structure:

```mermaid
flowchart TD
    A["Mechanical system to simulate"] --> B{"Conservative<br/>(Hamiltonian)?"}
    B -->|"no: dissipative, stiff,<br/>or short run"| RK["Adaptive RK / BDF / implicit solvers<br/>(e.g. SciPy solve_ivp, SUNDIALS)"]
    B -->|yes| C{"H = T(p) + V(q)<br/>separable?"}
    C -->|yes| D{"Dominant exactly<br/>solvable part?"}
    D -->|"no"| LF["Leapfrog / velocity Verlet<br/>or higher-order composition"]
    D -->|"yes, e.g. Kepler motion"| WH["Wisdom-Holman<br/>splitting (WHFast, SABA)"]
    C -->|no| IM["Implicit symplectic:<br/>implicit midpoint, Gauss-Legendre RK"]
    LF --> K{"Holonomic<br/>constraints?"}
    K -->|yes| RT["RATTLE / SHAKE, LINCS"]
    B -->|"yes, but close encounters<br/>need adaptive steps"| HY["Hybrid or adaptive high-order:<br/>IAS15, MERCURIUS, TRACE"]
```

## Symplectic integrators

### What is preserved

For a system with coordinates $q$ and conjugate momenta $p$,

$$
\dot{q} = \frac{\partial H}{\partial p}, \qquad \dot{p} = -\frac{\partial H}{\partial q} .
$$

The exact time-$t$ flow $\varphi_t$ is a **symplectic map**: it preserves the canonical 2-form $\omega = \sum_i dq^i \wedge dp_i$. A one-step numerical map $\Phi_h : (q_n, p_n) \mapsto (q_{n+1}, p_{n+1})$ is called symplectic if it does the same, $\Phi_h^{*}\omega = \omega$. Equivalently, its Jacobian $M = \partial(q_{n+1}, p_{n+1})/\partial(q_n, p_n)$ satisfies

$$
M^{\top} J M = J, \qquad J = \begin{pmatrix} 0 & I \\ -I & 0 \end{pmatrix} .
$$

Symplectic maps preserve phase-space volume ($\det M = 1$), so they cannot create the spurious sinks and sources that non-symplectic schemes produce. For a single degree of freedom, symplectic and area-preserving are the same condition. In higher dimensions symplecticity is strictly stronger than volume preservation.

### Splitting: kick and drift

Most practical symplectic methods come from **splitting**. For a separable Hamiltonian $H = T(p) + V(q)$, each piece on its own generates a flow that can be solved exactly:

- the **drift** generated by $T$: $q \leftarrow q + h\, \nabla T(p)$, with $p$ fixed;
- the **kick** generated by $V$: $p \leftarrow p - h\, \nabla V(q)$, with $q$ fixed.

Each is the exact flow of a Hamiltonian, hence symplectic, and any composition of symplectic maps is symplectic. The approximation lies only in the order in which the pieces are applied, since $e^{h(A+B)} \neq e^{hA} e^{hB}$ when the flows do not commute. Composing one kick and one drift gives **symplectic Euler**:

$$
p_{n+1} = p_n - h\, \nabla V(q_n), \qquad q_{n+1} = q_n + h\, \nabla T(p_{n+1}) .
$$

The symmetric **Strang splitting** (half kick, full drift, half kick) gives the second-order, time-reversible **Störmer–Verlet** or **leapfrog** method:

$$
\begin{aligned}
p_{n+1/2} &= p_n - \tfrac{h}{2}\, \nabla V(q_n), \\
q_{n+1} &= q_n + h\, \nabla T(p_{n+1/2}), \\
p_{n+1} &= p_{n+1/2} - \tfrac{h}{2}\, \nabla V(q_{n+1}) .
\end{aligned}
$$

For $T = p^2/2m$ this is exactly **velocity Verlet**, the workhorse of molecular dynamics. It needs one force evaluation per step, because the closing half-kick's force is reused for the next step's opening half-kick.

```python
import numpy as np

def symplectic_euler(q, p, h, force, mass=1.0):
    p = p + h * force(q)            # kick with the old position
    q = q + h * p / mass            # drift with the new momentum
    return q, p

def leapfrog(q, p, h, force, mass=1.0):
    """Kick-drift-kick Stormer-Verlet: 2nd order, symplectic, time-reversible."""
    p = p + 0.5 * h * force(q)
    q = q + h * p / mass
    p = p + 0.5 * h * force(q)      # in a loop, cache this force for the next step
    return q, p
```

### Backward error analysis: the shadow Hamiltonian

A symplectic integrator does not conserve $H$ exactly. **Backward error analysis** shows that a symplectic method of order $r$ is, to all orders in $h$, the exact time-$h$ flow of a nearby **modified (shadow) Hamiltonian**

$$
\tilde{H} = H + h^{r} H_{r+1} + h^{r+1} H_{r+2} + \cdots
$$

where the corrections $H_k$ are built from iterated Poisson brackets of $T$ and $V$. For the symmetric leapfrog only even powers of $h$ appear. The series generally diverges, but truncating it optimally leaves an error of order $e^{-c/h}$. The consequences, established rigorously by Benettin–Giorgilli and Hairer–Lubich, are:

- $\tilde H$ is conserved to within exponentially small error for exponentially long times, $t \lesssim e^{c/h}$;
- since $\tilde H - H = O(h^r)$, the true energy oscillates in a band of width $O(h^r)$ with **no secular drift**;
- for integrable and near-integrable systems, errors in angles grow only linearly with time, compared with quadratically for a generic method.

This is why leapfrog, with modest step size, can follow a planetary system for billions of orbits without its energy wandering off. A non-symplectic method has no shadow Hamiltonian; its energy error typically grows linearly in time, as RK4 does above.

For the harmonic oscillator the shadow Hamiltonian can be written down exactly. With $\omega = 1$, symplectic Euler (kick, then drift) conserves

$$
\tilde H = \tfrac{1}{2}\left(p^2 + q^2\right) - \tfrac{h}{2}\, q p
$$

to the last digit for any $h < 2$. Its orbits are ellipses tilted slightly away from the true circle.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 360" role="img" aria-label="Phase plane of a harmonic oscillator: symplectic Euler points lie on an ellipse, forward Euler spirals out">
<path class="grid" d="M20 185H330M175 30V340"/><path class="edge dash" d="M245.5 185.0L245.4 182.5L245.3 180.1L245.1 177.6L244.8 175.2L244.4 172.8L243.9 170.4L243.4 168.0L242.7 165.6L242.0 163.2L241.2 160.9L240.3 158.6L239.4 156.3L238.3 154.1L237.2 151.9L236.0 149.8L234.7 147.7L233.4 145.6L232.0 143.6L230.5 141.6L229.0 139.7L227.4 137.9L225.7 136.1L223.9 134.3L222.1 132.6L220.3 131.0L218.4 129.5L216.4 128.0L214.4 126.6L212.3 125.3L210.2 124.0L208.1 122.8L205.9 121.7L203.7 120.6L201.4 119.7L199.1 118.8L196.8 118.0L194.4 117.3L192.0 116.6L189.6 116.1L187.2 115.6L184.8 115.2L182.4 114.9L179.9 114.7L177.5 114.6L175.0 114.5L172.5 114.6L170.1 114.7L167.6 114.9L165.2 115.2L162.8 115.6L160.4 116.1L158.0 116.6L155.6 117.3L153.2 118.0L150.9 118.8L148.6 119.7L146.3 120.6L144.1 121.7L141.9 122.8L139.8 124.0L137.7 125.3L135.6 126.6L133.6 128.0L131.6 129.5L129.7 131.0L127.9 132.6L126.1 134.3L124.3 136.1L122.6 137.9L121.0 139.7L119.5 141.6L118.0 143.6L116.6 145.6L115.3 147.7L114.0 149.8L112.8 151.9L111.7 154.1L110.6 156.3L109.7 158.6L108.8 160.9L108.0 163.2L107.3 165.6L106.6 168.0L106.1 170.4L105.6 172.8L105.2 175.2L104.9 177.6L104.7 180.1L104.6 182.5L104.5 185.0L104.6 187.5L104.7 189.9L104.9 192.4L105.2 194.8L105.6 197.2L106.1 199.6L106.6 202.0L107.3 204.4L108.0 206.8L108.8 209.1L109.7 211.4L110.6 213.7L111.7 215.9L112.8 218.1L114.0 220.2L115.3 222.3L116.6 224.4L118.0 226.4L119.5 228.4L121.0 230.3L122.6 232.1L124.3 233.9L126.1 235.7L127.9 237.4L129.7 239.0L131.6 240.5L133.6 242.0L135.6 243.4L137.7 244.7L139.8 246.0L141.9 247.2L144.1 248.3L146.3 249.4L148.6 250.3L150.9 251.2L153.2 252.0L155.6 252.7L158.0 253.4L160.4 253.9L162.8 254.4L165.2 254.8L167.6 255.1L170.1 255.3L172.5 255.4L175.0 255.5L177.5 255.4L179.9 255.3L182.4 255.1L184.8 254.8L187.2 254.4L189.6 253.9L192.0 253.4L194.4 252.7L196.8 252.0L199.1 251.2L201.4 250.3L203.7 249.4L205.9 248.3L208.1 247.2L210.2 246.0L212.3 244.7L214.4 243.4L216.4 242.0L218.4 240.5L220.3 239.0L222.1 237.4L223.9 235.7L225.7 233.9L227.4 232.1L229.0 230.3L230.5 228.4L232.0 226.4L233.4 224.4L234.7 222.3L236.0 220.2L237.2 218.1L238.3 215.9L239.4 213.7L240.3 211.4L241.2 209.1L242.0 206.8L242.7 204.4L243.4 202.0L243.9 199.6L244.4 197.2L244.8 194.8L245.1 192.4L245.3 189.9L245.4 187.5L245.5 185.0"/><path class="s1" d="M245.5 185.0L246.2 182.5L246.8 180.0L247.4 177.4L247.8 174.8L248.2 172.1L248.5 169.4L248.8 166.6L248.8 163.8L248.8 161.0L248.7 158.2L248.4 155.3L248.0 152.5L247.5 149.7L246.8 146.8L245.9 144.1L244.9 141.3L243.7 138.6L242.4 136.0L240.9 133.5L239.3 131.0L237.5 128.7L235.6 126.5L233.5 124.4L231.3 122.5L229.0 120.7L226.5 119.1L224.0 117.6L221.4 116.3L218.7 115.1L215.9 114.1L213.2 113.2L210.3 112.5L207.5 112.0L204.7 111.6L201.8 111.3L199.0 111.2L196.2 111.2L193.4 111.2L190.6 111.5L187.9 111.8L185.2 112.2L182.6 112.6L180.0 113.2L177.5 113.8L175.0 114.5L172.6 115.3L170.2 116.1L167.9 117.0L165.6 117.9L163.3 118.9L161.2 119.9L159.0 121.0L157.0 122.1L154.9 123.2L152.9 124.4L151.0 125.6L149.1 126.8L147.2 128.1L145.4 129.3L143.6 130.6L141.9 132.0L140.2 133.3L138.5 134.7L136.8 136.1L135.2 137.6L133.6 139.1L132.1 140.5L130.5 142.1L129.1 143.6L127.6 145.2L126.1 146.8L124.7 148.5L123.3 150.2L122.0 151.9L120.6 153.6L119.3 155.4L118.1 157.2L116.8 159.1L115.6 161.0L114.4 162.9L113.2 164.9L112.1 167.0L111.0 169.0L109.9 171.2L108.9 173.3L107.9 175.6L107.0 177.9L106.1 180.2L105.3 182.6L104.5 185.0L103.8 187.5L103.2 190.0L102.6 192.6L102.2 195.2L101.8 197.9L101.5 200.6L101.2 203.4L101.2 206.2L101.2 209.0L101.3 211.8L101.6 214.7L102.0 217.5L102.5 220.3L103.2 223.2L104.1 225.9L105.1 228.7L106.3 231.4L107.6 234.0L109.1 236.5L110.7 239.0L112.5 241.3L114.4 243.5L116.5 245.6L118.7 247.5L121.0 249.3L123.5 250.9L126.0 252.4L128.6 253.7L131.3 254.9L134.1 255.9L136.8 256.8L139.7 257.5L142.5 258.0L145.3 258.4L148.2 258.7L151.0 258.8L153.8 258.8L156.6 258.8L159.4 258.5L162.1 258.2L164.8 257.8L167.4 257.4L170.0 256.8L172.5 256.2L175.0 255.5L177.4 254.7L179.8 253.9L182.1 253.0L184.4 252.1L186.7 251.1L188.8 250.1L191.0 249.0L193.0 247.9L195.1 246.8L197.1 245.6L199.0 244.4L200.9 243.2L202.8 241.9L204.6 240.7L206.4 239.4L208.1 238.0L209.8 236.7L211.5 235.3L213.2 233.9L214.8 232.4L216.4 230.9L217.9 229.5L219.5 227.9L220.9 226.4L222.4 224.8L223.9 223.2L225.3 221.5L226.7 219.8L228.0 218.1L229.4 216.4L230.7 214.6L231.9 212.8L233.2 210.9L234.4 209.0L235.6 207.1L236.8 205.1L237.9 203.0L239.0 201.0L240.1 198.8L241.1 196.7L242.1 194.4L243.0 192.1L243.9 189.8L244.7 187.4L245.5 185.0"/><path class="s2" d="M245.5 185.0L245.5 227.3L220.1 269.5L169.4 296.6L102.4 293.2L37.5 249.7"/><circle class="f1" cx="245.5" cy="185.0" r="4"/><circle class="f1" cx="220.1" cy="227.3" r="4"/><circle class="f1" cx="178.5" cy="254.3" r="4"/><circle class="f1" cx="135.6" cy="256.4" r="4"/><circle class="f1" cx="107.0" cy="232.8" r="4"/><circle class="f1" cx="102.8" cy="192.0" r="4"/><circle class="f1" cx="124.6" cy="148.6" r="4"/><circle class="f1" cx="164.5" cy="118.4" r="4"/><circle class="f1" cx="208.3" cy="112.1" r="4"/><circle class="f1" cx="240.0" cy="132.1" r="4"/><circle class="f1" cx="248.4" cy="171.1" r="4"/><circle class="f1" cx="230.3" cy="215.1" r="4"/><circle class="f1" cx="192.3" cy="248.3" r="4"/><circle class="f1" cx="148.1" cy="258.7" r="4"/><circle class="f1" cx="113.6" cy="242.5" r="4"/><circle class="f1" cx="101.2" cy="205.7" r="4"/><circle class="f1" cx="115.3" cy="161.4" r="4"/><circle class="f1" cx="151.0" cy="125.6" r="4"/><circle class="f1" cx="195.3" cy="111.2" r="4"/><circle class="f1" cx="232.3" cy="123.3" r="4"/><circle class="f1" cx="248.7" cy="157.7" r="4"/><circle class="f1" cx="238.5" cy="201.9" r="4"/><circle class="f1" cx="205.5" cy="240.0" r="4"/><circle class="f1" cx="161.5" cy="258.3" r="4"/><circle class="f1" cx="122.4" cy="250.2" r="4"/><circle class="f1" cx="102.2" cy="218.7" r="4"/><circle class="f1" cx="108.2" cy="175.0" r="4"/><circle class="f1" cx="138.3" cy="134.9" r="4"/><circle class="f1" cx="181.5" cy="112.9" r="4"/><circle class="f1" cx="222.5" cy="116.8" r="4"/><circle class="f1" cx="246.3" cy="145.3" r="4"/><circle class="f1" cx="244.5" cy="188.1" r="4"/><circle class="f2" cx="245.5" cy="185.0" r="4"/><circle class="f2" cx="245.5" cy="227.3" r="4"/><circle class="f2" cx="220.1" cy="269.5" r="4"/><circle class="f2" cx="169.4" cy="296.6" r="4"/><circle class="f2" cx="102.4" cy="293.2" r="4"/><circle class="f2" cx="37.5" cy="249.7" r="4"/><text class="ti" x="322" y="177" text-anchor="end">q</text><text class="ti" x="183" y="42">p</text><circle class="f1" cx="372.0" cy="82.0" r="5"/><text class="th" x="388" y="87">Symplectic Euler, 32 steps</text><text class="t2" x="388" y="107">Every point lies on the ellipse H̃ = const.</text><path class="edge dash" d="M358 152h28"/><text class="th" x="396" y="157">Exact orbit, H = const.</text><circle class="f2" cx="372.0" cy="202.0" r="5"/><text class="th" x="388" y="207">Forward Euler, 5 steps</text><text class="t2" x="388" y="227">Radius grows by √(1 + h²) = 1.166 per step.</text><text class="t2" x="358" y="280">Oscillator with ω = 1 and a step of h = 0.6,</text><text class="t2" x="358" y="299">about ten steps per period.</text>
</svg>
<figcaption>A deliberately coarse step shows what symplectic Euler gets right. It misses the true orbit, but solves a neighbouring problem exactly and so can never spiral away.</figcaption>
</figure>

Two caveats matter in practice. The guarantee holds only for a **fixed** step size, since a naively adaptive $h$ changes the shadow Hamiltonian at every step and destroys it. It also holds only in exact arithmetic; floating-point roundoff adds a separate random-walk error, discussed below.

### Higher-order composition

Higher order comes from composing a symmetric second-order method $\Phi_h$ with carefully chosen sub-steps. The Forest–Ruth / **Yoshida** fourth-order triple jump is

$$
\Psi_h = \Phi_{w_1 h} \circ \Phi_{w_0 h} \circ \Phi_{w_1 h}, \qquad
w_1 = \frac{1}{2 - 2^{1/3}}, \quad w_0 = -\frac{2^{1/3}}{2 - 2^{1/3}} .
$$

The middle step runs backward in time ($w_0 \approx -1.70$). This is unavoidable: splitting methods of order greater than two with real coefficients must include negative steps (Sheng 1989, Suzuki 1991). Applying the construction recursively gives orders 6, 8, and higher. The triple jump has relatively large error constants, and optimized schemes with more stages, such as those of Blanes and Moan (2002), are usually more efficient at the same order.

```python
CBRT2 = 2.0 ** (1.0 / 3.0)
YOSHIDA4 = (1.0 / (2.0 - CBRT2), -CBRT2 / (2.0 - CBRT2), 1.0 / (2.0 - CBRT2))

def yoshida4(q, p, h, force, mass=1.0):
    """4th-order symplectic step: three leapfrog sub-steps with weights w1, w0, w1."""
    for w in YOSHIDA4:
        q, p = leapfrog(q, p, w * h, force, mass)
    return q, p
```

### Non-separable Hamiltonians and constraints

When $H(q, p)$ does not split into solvable pieces, as in charged particles in magnetic fields or rigid bodies in some coordinates, explicit splitting may not be available. The options are:

- **Implicit midpoint rule**, $z_{n+1} = z_n + h\, J\nabla H\big((z_n + z_{n+1})/2\big)$ with $z = (q, p)$. It is symplectic, second-order, and preserves all quadratic invariants such as angular momentum.
- **Gauss–Legendre Runge–Kutta** methods, which are symplectic implicit RK methods of order $2s$ with $s$ stages.
- For magnetized charged particles, the explicit, volume-preserving **Boris pusher** is the standard in plasma codes. It is not symplectic, but it has excellent long-time behavior.

Holonomic constraints $g(q) = 0$, such as fixed bond lengths, are handled by adding Lagrange multipliers to leapfrog and solving for them each step. **SHAKE** enforces the position constraints. **RATTLE** also enforces the velocity constraints $\nabla g \cdot \dot q = 0$ and is symplectic on the constraint manifold. LINCS is a faster, parallel alternative used in GROMACS.

## Variational integrators

Instead of discretizing the equations of motion, **variational integrators** discretize the action principle itself (Marsden and West, 2001). The action over one step is replaced by a **discrete Lagrangian**

$$
L_d(q_k, q_{k+1}) \approx \int_{t_k}^{t_{k+1}} L\big(q(t), \dot q(t)\big)\, dt ,
$$

and the discrete action $S_d = \sum_k L_d(q_k, q_{k+1})$ is made stationary with respect to the interior points. This gives the **discrete Euler–Lagrange equations**

$$
D_2 L_d(q_{k-1}, q_k) + D_1 L_d(q_k, q_{k+1}) = 0 ,
$$

where $D_1$ and $D_2$ are derivatives with respect to the first and second arguments. Given $(q_{k-1}, q_k)$, this equation determines $q_{k+1}$. Defining discrete momenta

$$
p_k = -D_1 L_d(q_k, q_{k+1}) = D_2 L_d(q_{k-1}, q_k)
$$

turns it into a one-step map $(q_k, p_k) \mapsto (q_{k+1}, p_{k+1})$ with two structural guarantees:

- **Symplecticity.** The map is symplectic for *any* choice of $L_d$, because it is generated by $L_d$ acting as a type-1 generating function.
- **Discrete Noether theorem.** Each symmetry of $L_d$ yields an exactly conserved discrete momentum. A rotation-invariant $L_d$ conserves discrete angular momentum to machine precision.

Different quadratures give familiar schemes:

| Discrete Lagrangian | Resulting method |
|---|---|
| $h\, L\!\left(\frac{q_k + q_{k+1}}{2}, \frac{q_{k+1} - q_k}{h}\right)$ (midpoint) | Implicit midpoint rule |
| $\frac{h}{2}\left[L\!\left(q_k, \frac{q_{k+1} - q_k}{h}\right) + L\!\left(q_{k+1}, \frac{q_{k+1} - q_k}{h}\right)\right]$ (trapezoidal) | Störmer–Verlet, for $L = \tfrac12 \dot q^{\top} M \dot q - V(q)$ |
| Gauss quadrature on polynomial trajectories | Symplectic partitioned Runge–Kutta methods of high order |

The framework extends naturally to holonomic constraints (discrete Lagrange multipliers), forcing and dissipation (a discrete Lagrange–d'Alembert principle), and asynchronous time steps in different parts of a system (AVIs). It is widely used in robotics, structural dynamics, and computer graphics, where discrete Noether conservation keeps simulations stable at large step sizes.

## Molecular dynamics

**Molecular dynamics (MD)** integrates Newton's equations for thousands to billions of interacting atoms and computes thermodynamic and transport properties from the trajectories. Almost every production code uses velocity Verlet or its equivalent leapfrog form. The reason is the backward-error argument above: symplecticity bounds energy drift over the $10^6$ to $10^{9}$ steps a simulation needs.

```mermaid
flowchart LR
    F0["Forces F(t)"] --> K1["Half kick<br/>v += (h/2) F/m"]
    K1 --> D["Drift<br/>x += h v<br/>(apply PBC)"]
    D --> NL{"Neighbor list<br/>stale?"}
    NL -->|yes| RB["Rebuild list"] --> F1
    NL -->|no| F1["New forces F(t+h)<br/>short-range + PME"]
    F1 --> K2["Half kick<br/>v += (h/2) F/m"]
    K2 --> C["Constraints<br/>(RATTLE / LINCS)"]
    C --> TB["Thermostat /<br/>barostat step"]
    TB --> OUT["Output, analysis"] --> K1
```

### Interaction potentials

The physics lives in the force calculation. The canonical pairwise model is the **Lennard-Jones** potential, with a steep repulsive core (Pauli exclusion) and an attractive dispersion tail:

$$
U(r) = 4\varepsilon\left[\left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^{6}\right],
\qquad
\mathbf{F}_{ij} = \frac{24\varepsilon}{r}\left[2\left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^{6}\right]\hat{\mathbf{r}}_{ij} ,
$$

where $\hat{\mathbf{r}}_{ij}$ points from $j$ to $i$ and $\mathbf{F}_{ij}$ is the force on $i$. Biomolecular **force fields** (AMBER, CHARMM, OPLS) add bonded terms for bonds, angles, and dihedrals, and partial-charge electrostatics. The long-range Coulomb sum is evaluated with **particle-mesh Ewald (PME)**, which splits it into a short-range real-space part and a smooth long-range part solved on a grid with FFTs.

```python
import numpy as np

def lj_forces(pos, box, eps=1.0, sigma=1.0, r_cut=2.5):
    """Lennard-Jones forces with minimum-image periodic boundaries (O(N^2), vectorized)."""
    d = pos[:, None, :] - pos[None, :, :]            # d[i, j] = r_i - r_j
    d -= box * np.round(d / box)                     # minimum-image convention
    r2 = np.sum(d**2, axis=-1)
    np.fill_diagonal(r2, np.inf)
    mask = r2 < r_cut**2
    inv_r2 = np.where(mask, 1.0 / r2, 0.0)
    sr6 = (sigma**2 * inv_r2) ** 3
    f_over_r = 24.0 * eps * (2.0 * sr6**2 - sr6) * inv_r2   # |F| / r
    return np.sum(f_over_r[..., None] * d, axis=1)
```

**Periodic boundary conditions** with the **minimum-image convention** model bulk matter without surfaces. The all-pairs form above costs $O(N^2)$. Production codes reach $O(N)$ with **cell lists**, which bin atoms into cells of side at least $r_{\text{cut}}$, and **Verlet neighbor lists**, which cache all pairs within $r_{\text{cut}} + r_{\text{skin}}$ and rebuild when any atom has moved more than half the skin.

### Time step and constraints

Leapfrog is stable only if $h\omega_{\max} < 2$ (derived below), and accuracy needs a margin well inside that. The fastest motions in biomolecules are bond vibrations involving hydrogen, with periods near 10 fs, which sets the characteristic time steps:

| Setup | Typical $h$ |
|---|---|
| All-atom, fully flexible bonds | 0.5 to 1 fs |
| Bonds to hydrogen constrained (SHAKE, RATTLE, LINCS) | 2 fs |
| Constraints plus hydrogen mass repartitioning (heavy-atom mass shifted onto H) | 4 fs |
| Coarse-grained models (e.g. Martini) | 20 to 30 fs |

**Multiple-time-stepping** schemes such as r-RESPA go further: they evaluate cheap, fast-varying forces every small step and expensive, slowly varying forces (such as long-range electrostatics) every few steps, and remain symplectic because they are still splittings. Their step ratio is limited by resonance instabilities.

### Thermostats and barostats

Plain velocity Verlet samples the **microcanonical (NVE)** ensemble. Simulations at fixed temperature (NVT) or pressure (NPT) couple the system to a bath. The instantaneous temperature comes from equipartition, $\tfrac{1}{2} N_{\text{dof}} k_B T_{\text{inst}} = \sum_i \tfrac{1}{2} m_i |\mathbf{v}_i|^2$, where $N_{\text{dof}}$ is the number of unconstrained degrees of freedom.

| Method | Ensemble | Remarks |
|---|---|---|
| Berendsen weak coupling | Not canonical | Rescales velocities by $\lambda = \sqrt{1 + \frac{\Delta t}{\tau}\left(\frac{T_0}{T_{\text{inst}}} - 1\right)}$. Suppresses kinetic-energy fluctuations and can cause the "flying ice cube" artifact. The GROMACS manual strongly recommends against it for new simulations |
| Stochastic velocity rescaling (Bussi–Donadio–Parrinello, `v-rescale`) | Canonical | Berendsen plus a correctly chosen stochastic term; fast first-order relaxation. A good default |
| Nosé–Hoover (chains) | Canonical, if ergodic | Deterministic extended Lagrangian. A single thermostat is not ergodic for small or stiff systems; chains fix this. Oscillatory relaxation |
| Langevin (e.g. BAOAB splitting) | Canonical | Friction plus noise obeying fluctuation–dissipation. BAOAB (Leimkuhler–Matthews) gives very accurate configurational sampling. Strong friction slows diffusion |
| Barostats: Parrinello–Rahman, MTTK, stochastic cell rescaling (C-rescale) | NPT | Berendsen pressure coupling has the same ensemble defect as its thermostat; C-rescale is its correct stochastic counterpart |

Thermostat choice affects results. A tightly coupled thermostat reproduces the average temperature but distorts dynamical properties such as diffusion coefficients and viscosities. Transport properties are best computed from NVE segments or with weak coupling.

### Machine-learned interatomic potentials

The largest recent change in MD is in how forces are computed, not how they are integrated. **Machine-learned interatomic potentials (MLIPs)** are trained on density-functional-theory energies and forces and reach near-DFT accuracy at a small fraction of the cost. Examples include Behler–Parrinello networks and equivariant message-passing models such as NequIP, Allegro, and MACE. Since 2023, **universal** or foundation MLIPs trained on large multi-element datasets cover most of the periodic table out of the box. Examples are MACE-MP-0 and Meta's UMA family (2025), trained on its Open Molecules 2025 and Open Materials datasets. These models are usually fine-tuned for production work. They plug into the same velocity-Verlet loop through interfaces such as ASE, LAMMPS, and OpenMM. Their forces are gradients of a learned energy, so they remain conservative and the symplectic machinery applies unchanged. Models that predict forces directly, without an energy, lose this guarantee and can drift. See [Computational Physics: Monte Carlo &amp; MD](../computational-physics/monte-carlo-and-md.html) and [Machine Learning for Physics](../computational-physics/ml-for-physics.html) for more.

## Gravitational N-body methods

The gravitational N-body problem,

$$
\ddot{\mathbf{r}}_i = G \sum_{j \neq i} m_j \frac{\mathbf{r}_j - \mathbf{r}_i}{|\mathbf{r}_j - \mathbf{r}_i|^{3}} ,
$$

has no general closed-form solution for $N \geq 3$. Numerical methods split into two regimes. **Collisional** systems (planetary systems, star clusters) need individual close encounters resolved accurately. **Collisionless** systems (galaxies, cosmological dark matter) treat the particles as samples of a smooth distribution.

### Wisdom–Holman mapping

In a planetary system the Sun dominates. Wisdom and Holman (1991) split the Hamiltonian as

$$
H = H_{\text{Kepler}} + H_{\text{interaction}}, \qquad |H_{\text{interaction}}| \sim \varepsilon\, |H_{\text{Kepler}}|, \quad \varepsilon \sim 10^{-3} ,
$$

using Jacobi or democratic heliocentric coordinates. The Kepler part is solved *exactly*, with a universal-variable Kepler solver, and the planet–planet interactions are applied as kicks. The energy error then scales as $\varepsilon h^2$ rather than $h^2$, allowing steps of about 1/20 of the shortest orbital period. This made gigayear integrations of the Solar System practical, including the long-term stability studies described on the [chaos page](chaos-and-computational.html#consequences-in-physical-systems). Higher-order variants (SABA, symplectic correctors) push the error to $O(\varepsilon h^4 + \varepsilon^2 h^2)$ or better.

### Close encounters

Fixed-step symplectic methods lose accuracy when two bodies approach closely and the relevant timescale collapses. The options are:

- **Softening** (collisionless systems): replace $r^2$ by $r^2 + \epsilon^2$ (Plummer softening), bounding the force at small separations. This is appropriate when the particles are samples of a smooth distribution and real two-body encounters are not physical.
- **High-order adaptive integration**: IAS15, a 15th-order Gauss–Radau integrator with adaptive step control, keeps the energy error at machine precision. Its roundoff error grows as a random walk ($\propto \sqrt{t}$, **Brouwer's law**), which is the best achievable in floating point. It is not symplectic, but it is accurate enough that this does not matter.
- **Hybrid integrators**: MERCURIUS uses Wisdom–Holman far from encounters and switches smoothly to an adaptive integrator inside a critical radius. TRACE (2024) is a time-reversible hybrid that handles arbitrary close encounters.
- **Regularization**: the Kustaanheimo–Stiefel transformation and algorithmic regularization change variables and time to remove the $1/r$ singularity. They are standard in star-cluster codes.

The open-source [REBOUND](https://rebound.hanno-rein.de/) package implements all of these (WHFast, WHFast512 with AVX-512, SABA, IAS15, MERCURIUS, TRACE, Bulirsch–Stoer) behind a common Python interface and is a standard tool in planetary dynamics.

### Fast force evaluation

Direct summation costs $O(N^2)$ per step, which is practical up to roughly $10^5$ to $10^6$ bodies with GPU acceleration. Larger simulations approximate the far field:

| Method | Cost | Idea | Typical use |
|---|---|---|---|
| Direct summation | $O(N^2)$ | Exact pairwise sum | Star clusters, planetary systems, GPU codes |
| Barnes–Hut tree | $O(N \log N)$ | Octree; distant cells replaced by multipoles when their angular size is below $\theta$ | Galaxy simulations |
| Fast multipole method (FMM) | $O(N)$ | Multipole expansions plus local (Taylor) expansions for groups of targets; rigorous error bounds | Gravity and electrostatics |
| Particle–mesh (PM) | $O(N + N_g \log N_g)$ | Deposit mass on a grid, solve Poisson's equation with FFTs | Cosmology (long-range part) |
| TreePM, P³M | between | Mesh for long range plus tree or direct sum for short range | Cosmological codes (e.g. GADGET-4); PME is the MD analogue |

<figure class="fig fig--wide">
<svg viewBox="0 0 720 354" role="img" aria-label="Quadtree over 120 bodies, with distant cells merged as seen from one body">
<rect class="w1" x="12.0" y="259.5" width="82.5" height="82.5"/><rect class="w1" x="12.0" y="177.0" width="82.5" height="82.5"/><rect class="w1" x="94.5" y="259.5" width="82.5" height="82.5"/><rect class="w1" x="94.5" y="177.0" width="82.5" height="82.5"/><rect class="grid" x="53.2" y="135.8" width="41.2" height="41.2"/><rect class="grid" x="53.2" y="94.5" width="41.2" height="41.2"/><rect class="grid" x="12.0" y="12.0" width="82.5" height="82.5"/><rect class="grid" x="135.8" y="135.8" width="41.2" height="41.2"/><rect class="w1" x="135.8" y="94.5" width="41.2" height="41.2"/><rect class="grid" x="94.5" y="53.2" width="41.2" height="41.2"/><rect class="w1" x="135.8" y="53.2" width="41.2" height="41.2"/><rect class="w1" x="177.0" y="259.5" width="82.5" height="82.5"/><rect class="w1" x="177.0" y="177.0" width="82.5" height="82.5"/><rect class="w1" x="259.5" y="259.5" width="82.5" height="82.5"/><rect class="w1" x="259.5" y="177.0" width="82.5" height="82.5"/><rect class="w1" x="177.0" y="94.5" width="82.5" height="82.5"/><rect class="w1" x="177.0" y="12.0" width="82.5" height="82.5"/><rect class="w1" x="259.5" y="94.5" width="82.5" height="82.5"/><rect class="grid" x="259.5" y="12.0" width="82.5" height="82.5"/><path class="edge" stroke-linecap="round" d="M237.2 90.5h0M266.7 136.8h0M229.0 137.3h0M250.5 125.6h0M254.9 169.9h0M275.2 126.6h0M253.2 127.6h0M227.0 112.7h0M256.8 129.2h0M232.6 107.2h0M214.9 161.7h0M246.2 140.8h0M188.9 144.3h0M224.8 153.7h0M199.5 123.3h0M258.6 130.0h0M218.0 114.7h0M254.2 131.6h0M249.9 98.4h0M231.3 144.3h0M245.0 118.1h0M263.6 156.0h0M220.0 144.9h0M193.5 121.1h0M249.5 142.5h0M270.7 103.9h0M251.9 114.3h0M260.1 157.2h0M251.6 109.3h0M192.6 115.6h0M230.2 104.9h0M225.5 124.7h0M244.9 145.9h0M251.2 126.8h0M248.6 137.1h0M263.3 109.2h0M232.0 108.6h0M267.6 79.9h0M197.5 102.3h0M247.9 126.5h0M211.5 93.1h0M205.2 110.2h0M268.6 163.8h0M228.9 156.6h0M242.4 86.7h0M286.5 168.2h0M222.2 106.8h0M275.5 113.8h0M217.9 116.8h0M236.0 129.2h0M218.2 114.6h0M244.0 126.5h0M230.9 156.0h0M224.4 94.3h0M231.7 159.8h0M123.1 234.3h0M135.9 242.0h0M93.5 266.9h0M122.9 200.6h0M87.6 253.7h0M110.9 256.7h0M96.6 248.8h0M104.3 224.9h0M101.5 227.8h0M94.2 237.6h0M65.8 266.9h0M114.2 252.7h0M110.7 234.1h0M122.9 229.6h0M117.9 244.8h0M89.6 255.1h0M93.0 261.6h0M92.1 244.5h0M105.3 248.6h0M69.4 244.2h0M104.8 225.1h0M110.6 253.6h0M89.2 209.8h0M113.6 212.8h0M136.2 256.5h0M107.5 235.4h0M110.3 234.1h0M104.4 240.1h0M76.3 245.7h0M88.8 240.9h0M93.4 232.8h0M114.6 237.9h0M106.3 241.5h0M93.7 245.7h0M92.9 236.6h0M296.3 116.7h0M254.5 158.1h0M266.6 193.5h0M197.8 315.6h0M194.4 77.3h0M242.1 81.0h0M175.8 56.2h0M52.9 58.0h0M136.2 306.6h0M214.8 191.3h0M154.3 65.5h0M62.3 140.0h0M149.7 168.0h0M176.8 292.9h0M180.8 62.3h0M72.8 331.8h0M40.0 189.7h0M327.3 321.4h0M332.5 165.6h0M56.7 202.8h0M84.3 109.2h0M190.2 244.2h0M99.5 60.7h0M261.3 197.2h0M147.1 101.8h0M326.1 310.2h0M69.0 220.6h0M179.4 312.8h0M35.5 265.9h0M140.9 101.2h0"/><circle class="f1" cx="72.1" cy="278.6" r="3.5"/><circle class="f1" cx="80.9" cy="232.8" r="3.5"/><circle class="f1" cx="156.5" cy="299.7" r="3.5"/><circle class="f1" cx="113.1" cy="237.2" r="3.5"/><circle class="f1" cx="144.0" cy="101.5" r="3.5"/><circle class="f1" cx="165.0" cy="60.8" r="3.5"/><circle class="f1" cx="188.6" cy="314.2" r="3.5"/><circle class="f1" cx="202.5" cy="217.7" r="3.5"/><circle class="f1" cx="326.7" cy="315.8" r="3.5"/><circle class="f1" cx="264.0" cy="195.4" r="3.5"/><circle class="f1" cx="232.4" cy="129.3" r="3.5"/><circle class="f1" cx="219.0" cy="83.6" r="3.5"/><circle class="f1" cx="278.1" cy="138.0" r="3.5"/><circle class="f3" cx="62.3" cy="140.0" r="3.5"/><circle class="f3" cx="52.9" cy="58.0" r="3.5"/><circle class="f3" cx="149.7" cy="168.0" r="3.5"/><circle class="f3" cx="99.5" cy="60.7" r="3.5"/><circle class="f3" cx="267.6" cy="79.9" r="3.5"/><circle class="f2" cx="84.3" cy="109.2" r="7"/><rect class="box" x="12" y="12" width="330" height="330" fill-opacity="0"/><circle class="f2" cx="382.0" cy="62.0" r="7"/><text class="th" x="400" y="67">Body whose force is wanted</text><circle class="f1" cx="382.0" cy="112.0" r="3.5"/><text class="th" x="400" y="117">13 cells replaced by their centre of mass</text><text class="t2" x="400" y="137">cell size / distance below θ = 0.7</text><circle class="f3" cx="382.0" cy="182.0" r="3.5"/><text class="th" x="400" y="187">5 single bodies summed directly</text><text x="372" y="247">Total: 18 interactions instead of 119.</text><text class="t2" x="372" y="270">The saving grows with N: the count per</text><text class="t2" x="372" y="288">body rises like log N instead of N.</text>
</svg>
<figcaption>A Barnes–Hut tree in two dimensions, computed for 120 bodies and one target. Shaded cells pass the opening test and act as single masses; near the target the tree is opened down to individual bodies.</figcaption>
</figure>

The following vectorized direct-summation code evolves a Sun–planet–moon system with leapfrog and checks energy conservation:

```python
import numpy as np

def accelerations(pos, masses, G=1.0, eps=0.0):
    """Direct O(N^2) gravitational accelerations, vectorized; eps = Plummer softening."""
    d = pos[None, :, :] - pos[:, None, :]            # d[i, j] = r_j - r_i
    r2 = np.sum(d**2, axis=-1) + eps**2
    np.fill_diagonal(r2, np.inf)                     # no self-force
    return G * np.sum(masses[None, :, None] * d / r2[..., None]**1.5, axis=1)

def energy(pos, vel, masses, G=1.0, eps=0.0):
    ke = 0.5 * np.sum(masses * np.sum(vel**2, axis=1))
    i, j = np.triu_indices(len(masses), k=1)
    r = np.sqrt(np.sum((pos[i] - pos[j])**2, axis=1) + eps**2)
    return ke - G * np.sum(masses[i] * masses[j] / r)

def leapfrog(pos, vel, masses, h, n_steps, **kw):
    """Kick-drift-kick leapfrog; returns final state and the energy history."""
    acc = accelerations(pos, masses, **kw)
    E = [energy(pos, vel, masses, **kw)]
    for _ in range(n_steps):
        vel = vel + 0.5 * h * acc
        pos = pos + h * vel
        acc = accelerations(pos, masses, **kw)
        vel = vel + 0.5 * h * acc
        E.append(energy(pos, vel, masses, **kw))
    return pos, vel, np.array(E)

# Sun - planet - moon, G = 1. The moon orbits the planet at distance 0.01,
# well inside the planet's Hill radius (1e-3/3)**(1/3) ~ 0.07.
masses = np.array([1.0, 1e-3, 1e-6])
pos = np.array([[0.0, 0.0], [1.0, 0.0], [1.01, 0.0]])
v_moon = np.sqrt(1e-3 / 0.01)                        # circular speed about the planet
vel = np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 1.0 + v_moon]])
vel -= np.sum(masses[:, None] * vel, axis=0) / masses.sum()   # zero total momentum

h = 2 * np.pi * 0.01 / v_moon / 200                  # 200 steps per lunar orbit
pos, vel, E = leapfrog(pos, vel, masses, h, n_steps=40_000)
r_moon = np.linalg.norm(pos[2] - pos[1])
print(f"{len(E) - 1} steps, max |dE/E| = {np.max(np.abs(E / E[0] - 1)):.1e}, "
      f"final moon-planet distance = {r_moon:.4f}")
```

This prints `40000 steps, max |dE/E| = 6.8e-10, final moon-planet distance = 0.0100`. The step size is set by the fastest orbit (the moon's), which is exactly the multi-scale problem that Wisdom–Holman splitting and hybrid integrators address.

### The restricted three-body problem

A tractable special case fixes two massive *primaries* on circular orbits and follows a massless test particle. In the co-rotating frame the **Jacobi integral** $C_J = 2\Phi_{\text{eff}} - v^2$ is conserved, and its zero-velocity surfaces bound the regions the particle can reach. There are five equilibria, the **Lagrange points**. $L_1$, $L_2$ and $L_3$ are collinear saddles. $L_4$ and $L_5$ form equilateral triangles with the primaries and are linearly stable when the mass ratio $\mu = m_2/(m_1 + m_2)$ is below the Routh value $\mu_c = \tfrac{1}{2}\left(1 - \sqrt{23/27}\right) \approx 0.0385$. Sun–Jupiter ($\mu \approx 10^{-3}$) therefore holds thousands of Trojan asteroids at $L_4$ and $L_5$. JWST and Euclid fly on halo-type orbits around the unstable Sun–Earth $L_2$ point, as Gaia did until its retirement in March 2025, and need small periodic station-keeping burns.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 350" role="img" aria-label="Zero-velocity curves and the five Lagrange points for mass ratio 0.1">
<path class="w2" d="M178.1 326.2L179.6 326.3L181.3 326.4L183.0 326.5L184.6 326.6L186.3 326.7L188.0 326.7L189.7 326.7L191.4 326.7L193.0 326.7L194.7 326.7L196.4 326.6L198.1 326.5L199.8 326.4L201.4 326.3L203.1 326.2L204.2 326.1L205.9 325.9L207.6 325.7L208.7 325.6L210.4 325.4L212.1 325.1L213.2 325.0L214.9 324.7L216.0 324.5L217.7 324.2L218.8 324.0L220.5 323.6L221.6 323.4L223.3 323.0L224.4 322.7L226.1 322.3L227.2 322.0L228.3 321.7L230.0 321.2L231.1 320.9L232.2 320.6L233.9 320.1L235.0 319.7L236.2 319.3L237.4 318.9L238.9 318.4L240.1 317.9L241.2 317.5L242.3 317.1L243.4 316.7L244.8 316.1L246.1 315.6L247.4 315.0L248.5 314.5L249.6 314.0L250.7 313.5L251.8 313.0L253.0 312.4L254.1 311.9L255.2 311.3L256.3 310.8L257.4 310.2L258.6 309.6L259.7 308.9L260.8 308.3L261.8 307.7L262.8 307.2L263.7 306.6L264.7 306.0L265.8 305.3L267.0 304.6L268.1 303.9L269.0 303.2L269.8 302.7L270.9 302.0L272.0 301.2L273.0 300.4L273.8 299.9L274.8 299.1L275.9 298.3L276.8 297.6L277.6 297.0L278.7 296.1L279.6 295.4L280.4 294.7L281.5 293.8L282.2 293.2L283.2 292.3L284.1 291.5L284.9 290.8L285.9 289.8L286.6 289.2L287.7 288.1L288.3 287.6L289.4 286.5L289.9 285.9L291.0 284.8L291.6 284.1L292.6 283.1L293.3 282.3L294.1 281.4L295.0 280.4L295.6 279.7L296.5 278.6L297.2 277.7L297.9 276.9L298.7 275.8L299.4 274.9L300.0 274.1L300.9 273.0L301.7 271.9L302.2 271.1L302.9 270.2L303.6 269.1L304.4 268.0L305.0 266.9L305.6 266.0L306.2 265.1L306.8 264.0L307.5 262.9L308.1 261.8L308.7 260.7L309.3 259.6L309.9 258.4L310.5 257.3L311.0 256.2L311.5 255.1L312.0 254.0L312.5 252.8L313.0 251.7L313.5 250.6L314.0 249.3L314.5 247.8L314.9 246.7L315.3 245.6L315.7 244.4L316.2 242.8L316.5 241.6L316.8 240.4L317.2 238.8L317.4 237.7L317.7 236.0L317.9 234.9L318.2 233.2L318.3 231.6L318.5 229.9L318.5 228.8L318.5 227.1L318.5 225.8L318.4 224.3L318.1 222.6L317.9 221.5L317.5 219.8L317.1 218.7L316.6 217.6L316.0 216.4L315.3 215.3L314.6 214.5L313.7 213.6L312.9 213.0L311.8 212.3L310.6 211.8L309.5 211.3L307.8 210.8L306.7 210.6L305.0 210.3L303.9 210.2L302.2 210.0L300.6 209.9L298.9 209.8L297.7 209.7L296.1 209.6L294.4 209.5L292.7 209.4L291.0 209.2L289.9 209.1L288.2 209.0L286.6 208.7L285.4 208.6L283.8 208.4L282.1 208.1L281.0 207.9L279.3 207.6L278.2 207.4L276.5 207.1L275.4 206.9L273.7 206.6L272.5 206.4L270.9 206.1L269.2 205.9L268.1 205.8L266.4 205.7L264.7 205.7L263.5 205.8L261.9 206.0L260.5 206.4L259.1 206.8L258.0 207.3L256.9 207.8L255.8 208.4L254.6 209.1L253.7 209.7L252.9 210.3L251.8 211.1L250.8 212.0L250.1 212.5L249.0 213.5L248.2 214.2L247.4 215.0L246.4 215.9L245.7 216.5L244.6 217.6L244.0 218.1L242.9 219.2L242.3 219.8L241.2 220.8L240.5 221.5L239.5 222.4L238.7 223.2L237.8 223.9L236.8 224.8L236.2 225.4L235.0 226.4L234.3 227.1L233.4 227.9L232.3 228.8L231.6 229.3L230.6 230.2L229.5 231.0L228.8 231.6L227.8 232.4L226.6 233.2L225.8 233.8L225.0 234.4L223.8 235.2L222.7 236.0L221.7 236.6L220.9 237.2L219.9 237.8L218.8 238.4L217.7 239.1L216.6 239.8L215.4 240.4L214.3 241.0L213.2 241.6L212.1 242.2L211.0 242.7L209.8 243.2L208.7 243.7L207.6 244.2L206.5 244.7L205.4 245.2L204.2 245.6L202.9 246.1L201.4 246.6L200.3 247.0L199.2 247.4L197.8 247.8L196.4 248.2L195.3 248.5L193.6 248.9L192.5 249.2L191.2 249.5L189.7 249.8L188.3 250.0L186.9 250.3L185.2 250.5L184.1 250.7L182.4 250.9L180.7 251.0L179.0 251.1L177.9 251.2L176.2 251.3L174.6 251.3L172.9 251.3L171.2 251.2L169.7 251.2L168.4 251.1L166.7 250.9L165.0 250.8L163.6 250.6L162.2 250.4L160.6 250.1L159.4 249.9L157.8 249.6L156.6 249.4L155.0 249.0L153.8 248.7L152.5 248.4L151.0 247.9L149.9 247.6L148.8 247.2L147.2 246.7L146.0 246.2L144.9 245.8L143.8 245.4L142.6 244.9L141.5 244.4L140.4 243.9L139.2 243.3L138.0 242.8L137.0 242.2L135.9 241.6L134.8 241.0L133.7 240.4L132.6 239.7L131.4 239.0L130.3 238.3L129.5 237.7L128.6 237.2L127.5 236.4L126.4 235.5L125.6 234.9L124.7 234.2L123.6 233.3L122.8 232.7L121.9 231.9L120.9 231.0L120.2 230.4L119.1 229.4L118.5 228.8L117.4 227.7L116.9 227.1L115.8 226.0L115.2 225.3L114.3 224.3L113.5 223.4L112.9 222.6L112.0 221.5L111.3 220.6L110.7 219.8L109.9 218.7L109.1 217.6L108.5 216.6L107.9 215.8L107.3 214.8L106.6 213.6L105.9 212.5L105.3 211.4L104.7 210.3L104.1 209.2L103.5 208.0L103.0 206.9L102.5 205.8L102.0 204.7L101.5 203.6L101.1 202.4L100.6 201.3L100.1 199.8L99.6 198.5L99.3 197.4L98.9 196.3L98.4 194.6L98.2 193.5L97.8 192.2L97.5 190.7L97.3 189.6L96.9 187.9L96.7 186.5L96.5 185.1L96.3 183.4L96.2 182.0L96.0 180.6L95.9 178.9L95.9 177.2L95.8 175.6L95.8 173.9L95.9 172.2L96.0 170.5L96.1 168.8L96.2 167.7L96.4 166.0L96.6 164.4L96.8 163.2L97.0 161.6L97.3 160.4L97.6 158.8L97.9 157.6L98.3 156.0L98.6 154.8L99.0 153.6L99.4 152.0L99.8 150.9L100.2 149.8L100.6 148.6L101.2 147.2L101.7 145.9L102.2 144.8L102.7 143.6L103.3 142.5L103.8 141.4L104.4 140.3L105.0 139.2L105.6 138.0L106.2 136.9L106.8 136.0L107.4 135.1L108.0 134.1L108.7 133.0L109.5 131.9L110.2 130.9L110.7 130.2L111.6 129.1L112.4 128.0L113.0 127.3L113.8 126.3L114.6 125.3L115.3 124.6L116.3 123.5L116.9 122.9L117.9 121.8L118.6 121.2L119.7 120.1L120.3 119.6L121.4 118.6L122.1 117.9L123.0 117.1L124.2 116.2L124.9 115.6L125.8 114.9L127.0 114.0L127.8 113.4L128.6 112.8L129.8 112.1L130.9 111.3L132.0 110.6L133.0 110.0L133.9 109.5L134.9 108.9L135.9 108.4L137.0 107.8L138.2 107.2L139.3 106.6L140.4 106.1L141.6 105.6L142.9 105.0L144.2 104.4L145.4 104.0L146.6 103.6L147.7 103.2L148.9 102.8L150.5 102.2L151.6 101.9L152.7 101.6L154.4 101.1L155.5 100.9L157.1 100.5L158.3 100.3L159.9 100.0L161.1 99.8L162.8 99.5L163.9 99.4L165.6 99.2L167.3 99.0L169.0 98.9L170.1 98.8L171.8 98.8L173.4 98.7L175.1 98.7L176.8 98.8L178.5 98.8L179.6 98.9L181.3 99.0L183.0 99.2L184.6 99.4L185.8 99.6L187.4 99.8L188.6 100.0L190.2 100.3L191.4 100.6L193.0 100.9L194.2 101.2L195.8 101.6L197.0 102.0L198.1 102.3L199.6 102.8L200.9 103.2L202.0 103.6L203.1 104.0L204.4 104.4L205.8 105.0L207.0 105.5L208.2 106.0L209.3 106.5L210.4 107.0L211.5 107.6L212.6 108.1L213.8 108.7L214.9 109.3L216.0 109.9L217.1 110.6L218.1 111.2L219.1 111.7L220.0 112.3L221.0 112.9L222.2 113.7L223.3 114.4L224.2 115.1L225.0 115.6L226.1 116.4L227.2 117.2L228.1 117.9L228.9 118.5L230.0 119.4L230.9 120.1L231.7 120.7L232.8 121.7L233.6 122.4L234.5 123.1L235.6 124.0L236.2 124.6L237.3 125.6L238.1 126.3L239.0 127.1L239.9 128.0L240.6 128.7L241.7 129.6L242.3 130.3L243.4 131.3L244.0 131.9L245.1 132.9L245.8 133.6L246.8 134.5L247.6 135.2L248.5 136.0L249.5 136.9L250.2 137.5L251.3 138.4L252.2 139.2L253.0 139.7L254.1 140.5L255.2 141.3L256.3 141.9L257.4 142.5L258.6 143.0L259.7 143.4L260.8 143.7L262.5 144.1L263.6 144.2L265.3 144.3L267.0 144.3L268.2 144.2L269.8 144.0L271.4 143.8L272.6 143.6L274.2 143.3L275.6 143.1L277.0 142.8L278.6 142.5L279.8 142.3L281.5 142.0L282.6 141.8L284.3 141.6L285.5 141.4L287.1 141.2L288.8 141.0L290.2 140.8L291.6 140.7L293.3 140.6L295.0 140.5L296.6 140.3L297.8 140.3L299.4 140.2L301.1 140.1L302.8 139.9L304.5 139.7L305.6 139.6L307.3 139.3L308.4 139.0L309.7 138.6L311.1 138.0L312.1 137.5L313.0 136.9L314.0 136.1L314.8 135.2L315.7 134.1L316.2 133.2L316.8 132.0L317.3 130.8L317.6 129.6L317.9 128.5L318.2 126.8L318.4 125.2L318.5 124.0L318.5 122.4L318.5 120.7L318.4 119.6L318.3 117.9L318.1 116.2L317.9 115.0L317.6 113.4L317.4 112.0L317.1 110.6L316.8 109.5L316.3 107.8L316.0 106.7L315.7 105.6L315.1 103.9L314.7 102.8L314.3 101.6L313.9 100.5L313.4 99.3L312.9 98.0L312.3 96.7L311.8 95.5L311.3 94.4L310.7 93.2L310.2 92.1L309.6 91.0L309.0 89.9L308.4 88.8L307.8 87.8L307.3 86.8L306.7 85.8L306.1 84.8L305.4 83.7L304.7 82.6L304.0 81.5L303.4 80.5L302.8 79.7L302.1 78.7L301.3 77.6L300.6 76.6L300.0 75.8L299.2 74.8L298.3 73.7L297.8 73.0L297.0 72.0L296.1 70.9L295.5 70.2L294.6 69.2L293.8 68.3L293.1 67.5L292.2 66.5L291.5 65.8L290.5 64.7L289.9 64.1L288.8 63.0L288.2 62.4L287.1 61.3L286.5 60.8L285.4 59.7L284.7 59.1L283.8 58.2L282.9 57.4L282.1 56.7L281.0 55.8L280.2 55.2L279.3 54.4L278.2 53.5L277.5 52.9L276.5 52.1L275.4 51.3L274.6 50.7L273.7 50.0L272.6 49.2L271.5 48.4L270.7 47.9L269.8 47.3L268.6 46.5L267.5 45.8L266.4 45.1L265.5 44.5L264.6 44.0L263.6 43.3L262.5 42.7L261.4 42.0L260.2 41.4L259.1 40.7L258.0 40.1L256.9 39.5L255.8 39.0L254.6 38.4L253.5 37.8L252.4 37.3L251.3 36.7L250.2 36.2L249.0 35.7L247.9 35.2L246.8 34.7L245.7 34.3L244.6 33.8L243.4 33.3L242.0 32.8L240.6 32.3L239.5 31.8L238.4 31.4L237.3 31.1L235.7 30.5L234.5 30.1L233.4 29.8L232.2 29.4L230.6 28.9L229.4 28.6L228.3 28.3L226.6 27.8L225.5 27.6L223.9 27.2L222.7 26.9L221.4 26.6L219.9 26.3L218.8 26.0L217.1 25.7L215.8 25.5L214.3 25.2L212.6 25.0L211.5 24.8L209.8 24.5L208.4 24.4L207.0 24.2L205.4 24.0L203.7 23.9L202.6 23.8L200.9 23.6L199.2 23.5L197.5 23.4L195.8 23.4L194.2 23.3L192.5 23.3L190.8 23.3L189.1 23.3L187.4 23.3L185.8 23.3L184.1 23.4L182.4 23.5L180.7 23.6L179.0 23.7L177.9 23.8L176.2 24.0L174.6 24.2L172.9 24.3L171.8 24.5L170.1 24.7L168.7 24.9L167.3 25.1L165.6 25.4L164.5 25.6L162.8 25.9L161.7 26.2L160.0 26.5L158.9 26.8L157.2 27.2L156.1 27.4L154.9 27.7L153.3 28.1L152.2 28.4L150.7 28.8L149.4 29.2L148.2 29.6L147.0 30.0L145.4 30.4L144.3 30.8L143.2 31.2L141.9 31.6L140.4 32.2L139.3 32.6L138.2 33.0L137.0 33.5L135.9 33.9L134.6 34.4L133.3 35.0L132.0 35.6L130.9 36.1L129.8 36.6L128.6 37.1L127.5 37.6L126.4 38.2L125.3 38.7L124.2 39.3L123.0 39.9L121.9 40.5L120.8 41.1L119.7 41.7L118.6 42.3L117.6 42.8L116.6 43.4L115.7 44.0L114.6 44.6L113.5 45.3L112.4 46.0L111.3 46.7L110.3 47.3L109.5 47.9L108.5 48.6L107.4 49.3L106.2 50.1L105.4 50.7L104.6 51.3L103.4 52.1L102.4 52.9L101.6 53.5L100.6 54.2L99.5 55.1L98.8 55.7L97.8 56.5L96.7 57.4L96.1 58.0L95.0 58.8L94.1 59.6L93.4 60.3L92.2 61.3L91.6 61.9L90.6 62.8L89.8 63.6L88.9 64.4L88.0 65.2L87.2 66.1L86.3 66.9L85.5 67.7L84.7 68.6L83.8 69.5L83.1 70.3L82.2 71.3L81.6 72.0L80.6 73.1L79.9 73.8L79.1 74.8L78.2 75.8L77.7 76.4L76.7 77.6L76.0 78.5L75.4 79.2L74.5 80.4L73.8 81.3L73.2 82.1L72.4 83.2L71.6 84.3L71.0 85.1L70.3 86.0L69.6 87.1L68.8 88.2L68.2 89.1L67.6 90.0L66.9 91.0L66.2 92.1L65.5 93.2L64.8 94.4L64.2 95.3L63.7 96.2L63.1 97.2L62.5 98.3L61.9 99.4L61.2 100.5L60.6 101.6L60.0 102.8L59.4 103.9L58.9 105.0L58.3 106.1L57.8 107.2L57.2 108.4L56.7 109.5L56.2 110.6L55.7 111.7L55.2 112.8L54.7 114.0L54.2 115.2L53.6 116.6L53.1 117.9L52.6 119.0L52.2 120.1L51.8 121.2L51.4 122.4L50.8 124.0L50.4 125.2L50.0 126.3L49.7 127.4L49.1 129.1L48.8 130.2L48.5 131.3L48.0 132.9L47.7 134.1L47.4 135.2L46.9 136.9L46.7 138.0L46.3 139.4L46.0 140.8L45.8 142.0L45.4 143.6L45.2 144.8L44.8 146.4L44.6 147.6L44.4 149.2L44.1 150.9L43.9 152.0L43.7 153.7L43.5 154.8L43.3 156.5L43.1 158.2L43.0 159.7L42.8 161.0L42.7 162.7L42.6 164.4L42.5 166.0L42.4 167.3L42.3 168.8L42.3 170.5L42.2 172.2L42.2 173.9L42.2 175.6L42.2 177.2L42.3 178.9L42.3 180.6L42.4 182.3L42.4 183.4L42.5 185.1L42.7 186.8L42.8 188.4L42.9 190.1L43.1 191.2L43.2 192.9L43.4 194.6L43.6 195.7L43.8 197.4L44.1 199.1L44.3 200.2L44.5 201.9L44.7 203.0L45.1 204.7L45.3 205.8L45.6 207.5L45.9 208.6L46.3 210.3L46.5 211.4L46.9 212.9L47.2 214.2L47.5 215.3L48.0 217.0L48.3 218.1L48.6 219.2L49.1 220.9L49.5 222.0L49.8 223.2L50.2 224.4L50.8 226.0L51.2 227.1L51.6 228.2L52.0 229.3L52.5 230.6L53.0 232.0L53.5 233.2L54.0 234.4L54.4 235.5L54.9 236.6L55.4 237.7L55.9 238.8L56.4 240.0L57.0 241.1L57.5 242.3L58.1 243.4L58.6 244.5L59.2 245.6L59.8 246.7L60.3 247.8L60.9 248.9L61.5 250.0L62.2 251.2L62.8 252.3L63.5 253.4L64.1 254.5L64.8 255.6L65.4 256.5L65.9 257.4L66.6 258.4L67.3 259.6L68.0 260.7L68.7 261.7L69.3 262.5L70.0 263.5L70.7 264.6L71.5 265.7L72.1 266.4L72.8 267.4L73.6 268.5L74.3 269.4L74.9 270.2L75.8 271.3L76.6 272.2L77.2 273.0L78.1 274.1L78.8 274.9L79.6 275.8L80.5 276.8L81.1 277.5L82.1 278.6L82.7 279.3L83.6 280.3L84.4 281.1L85.2 282.0L86.1 282.8L86.9 283.6L87.8 284.5L88.6 285.3L89.4 286.1L90.4 287.0L91.1 287.7L92.2 288.7L92.8 289.2L93.9 290.2L94.7 290.9L95.6 291.7L96.7 292.6L97.4 293.2L98.4 294.0L99.5 294.8L100.2 295.4L101.2 296.2L102.3 297.0L103.1 297.6L104.0 298.3L105.1 299.1L106.2 299.9L107.0 300.4L107.9 301.1L109.0 301.8L110.2 302.6L111.2 303.2L112.1 303.8L113.0 304.4L114.1 305.1L115.2 305.7L116.3 306.4L117.4 307.1L118.6 307.7L119.6 308.3L120.6 308.8L121.6 309.4L122.7 310.0L123.8 310.5L124.9 311.1L126.0 311.6L127.2 312.2L128.3 312.8L129.5 313.3L130.8 313.9L132.0 314.4L133.1 314.9L134.2 315.4L135.4 315.9L136.5 316.3L137.6 316.7L138.9 317.2L140.4 317.8L141.5 318.2L142.6 318.6L143.8 319.0L145.2 319.5L146.6 319.9L147.7 320.3L148.8 320.6L150.5 321.1L151.6 321.4L152.7 321.7L154.4 322.2L155.5 322.4L157.2 322.8L158.3 323.1L159.6 323.4L161.1 323.7L162.3 324.0L163.9 324.3L165.3 324.5L166.7 324.8L168.4 325.0L169.5 325.2L171.2 325.4L172.8 325.6L174.0 325.8L175.7 326.0L177.4 326.1Z" fill-rule="evenodd"/><path class="s1" d="M183.0 344.7L178.5 344.5L174.0 344.1L169.0 343.6L164.9 343.0L160.6 342.3L156.1 341.4L152.2 340.6L148.2 339.6L144.1 338.5L140.3 337.4L136.5 336.2L132.6 334.8L129.0 333.5L125.3 332.0L121.9 330.5L118.6 329.0L115.1 327.3L111.8 325.6L108.5 323.8L105.1 321.9L102.0 320.0L99.0 318.1L95.9 316.1L92.8 314.0L90.0 312.0L87.2 309.8L84.4 307.6L81.6 305.3L78.8 302.9L76.1 300.4L73.7 298.2L71.0 295.5L68.6 293.2L66.0 290.4L63.7 287.8L61.4 285.2L59.2 282.5L57.0 279.6L54.7 276.7L52.5 273.6L50.5 270.8L48.6 267.8L46.6 264.6L44.6 261.4L42.9 258.4L41.1 255.1L39.4 251.7L37.7 248.4L36.2 245.0L34.6 241.3L33.1 237.7L31.8 234.2L30.4 230.4L29.2 226.5L28.0 222.6L26.9 218.7L25.9 214.8L25.0 210.8L24.1 206.4L23.4 202.0L22.8 198.0L22.2 193.5L21.7 188.4L21.5 184.0L21.3 178.9L21.2 173.9L21.3 168.8L21.6 163.8L21.9 159.3L22.4 154.8L23.0 150.4L23.7 145.9L24.5 141.7L25.4 137.5L26.3 133.6L27.3 129.6L28.5 125.7L29.7 121.8L31.0 117.9L32.3 114.3L33.8 110.6L35.2 107.2L36.8 103.6L38.5 100.1L40.2 96.7L41.8 93.5L43.6 90.4L45.5 87.1L47.4 84.0L49.4 80.9L51.4 78.0L53.6 74.9L55.7 72.0L57.9 69.2L60.2 66.4L62.5 63.6L64.8 61.0L67.0 58.5L69.7 55.7L72.1 53.4L74.9 50.7L77.3 48.4L79.9 46.1L82.7 43.8L85.5 41.5L88.3 39.3L91.1 37.2L94.3 35.0L97.3 33.0L100.2 31.1L103.4 29.1L106.7 27.2L109.7 25.5L113.0 23.8L116.3 22.1L119.8 20.4L123.6 18.8L127.0 17.3L130.5 16.0L134.2 14.6L138.2 13.3L142.1 12.1L146.0 10.9L149.9 9.9L153.8 9.0L158.3 8.1L162.2 7.4L166.7 6.7L171.2 6.2L175.7 5.7L180.7 5.4L185.2 5.2L190.2 5.2L195.3 5.3L199.8 5.5L204.6 5.9L209.3 6.4L213.8 7.0L217.7 7.6L222.2 8.5L226.1 9.3L230.4 10.4L234.5 11.5L238.3 12.6L241.8 13.7L245.7 15.1L249.5 16.5L253.0 17.9L256.3 19.4L259.8 21.0L263.2 22.7L266.5 24.4L269.8 26.2L273.1 28.1L276.1 30.0L279.3 32.0L282.1 33.9L285.3 36.1L288.2 38.3L291.0 40.5L293.8 42.8L296.5 45.1L299.0 47.3L301.7 49.9L304.2 52.4L306.7 54.9L309.0 57.4L311.5 60.2L313.9 63.0L316.1 65.8L318.3 68.6L320.3 71.4L322.4 74.4L324.5 77.6L326.3 80.5L328.2 83.7L330.1 87.1L331.8 90.4L333.5 93.8L335.0 97.2L336.5 100.5L338.0 104.4L339.2 107.8L340.6 111.7L341.7 115.6L342.8 119.6L343.8 123.5L344.7 128.0L345.4 131.9L346.1 136.4L346.7 140.8L347.1 145.3L347.5 150.4L347.7 154.8L347.9 159.9L348.0 164.9L348.0 170.0L348.0 175.0L348.0 180.0L348.0 185.1L347.9 190.1L347.7 195.2L347.5 199.6L347.1 204.7L346.7 209.2L346.1 213.6L345.4 218.1L344.7 222.0L343.8 226.5L342.8 230.4L341.7 234.4L340.6 238.3L339.2 242.2L338.0 245.6L336.5 249.5L335.0 252.8L333.5 256.2L331.8 259.6L330.1 262.9L328.2 266.3L326.3 269.5L324.5 272.4L322.4 275.6L320.3 278.6L318.3 281.4L316.1 284.2L313.9 287.0L311.5 289.8L309.0 292.6L306.7 295.1L304.2 297.6L301.7 300.1L299.0 302.7L296.5 304.9L293.8 307.2L291.0 309.5L288.2 311.7L285.3 313.9L282.1 316.1L279.3 318.0L276.1 320.0L273.1 321.9L269.8 323.8L266.5 325.6L263.2 327.3L259.8 329.0L256.3 330.6L253.0 332.1L249.5 333.5L245.7 334.9L241.8 336.3L238.3 337.4L234.5 338.5L230.4 339.6L226.1 340.7L222.2 341.5L217.7 342.4L213.8 343.0L209.3 343.6L204.6 344.1L199.8 344.5L195.3 344.7L190.2 344.8L185.2 344.8L183.0 344.7M171.2 240.5L174.0 240.6L176.8 240.7L179.6 240.5L181.8 240.4L184.6 240.1L186.9 239.7L189.1 239.3L191.4 238.8L193.6 238.3L195.8 237.6L198.1 236.9L200.3 236.1L202.0 235.4L204.2 234.5L205.9 233.7L208.0 232.7L209.8 231.7L211.5 230.7L213.2 229.7L214.9 228.6L216.6 227.5L218.2 226.3L219.9 225.0L221.5 223.7L222.8 222.6L224.4 221.2L225.9 219.8L227.2 218.6L228.7 217.0L230.0 215.6L231.3 214.2L232.7 212.5L233.9 211.1L235.0 209.7L236.3 208.0L237.5 206.4L238.7 204.7L239.8 203.0L240.9 201.3L242.0 199.6L243.0 198.0L244.0 196.3L245.1 194.4L246.2 192.5L247.3 190.7L248.2 189.0L249.1 187.3L250.2 185.4L251.3 183.4L252.2 181.7L253.2 180.0L254.2 178.4L255.2 176.6L256.5 175.6L257.6 177.2L258.8 178.9L260.0 180.6L261.3 182.3L262.5 183.7L263.7 185.1L265.2 186.8L266.4 187.9L268.1 189.4L269.6 190.7L271.2 191.8L272.9 192.9L274.8 194.0L276.5 194.9L278.5 195.7L280.4 196.4L282.6 197.0L284.9 197.5L287.7 197.8L290.5 197.8L293.3 197.6L295.5 197.2L297.8 196.6L300.0 195.8L301.7 195.0L303.5 194.0L305.2 192.9L306.7 191.8L308.4 190.3L309.6 189.0L311.0 187.3L312.1 185.6L313.0 184.0L313.9 181.7L314.6 179.6L315.0 177.2L315.1 174.4L314.8 171.6L314.3 169.4L313.5 167.2L312.7 165.5L311.7 163.8L310.6 162.1L309.1 160.4L307.8 159.2L306.2 157.8L304.5 156.6L302.8 155.6L301.1 154.7L298.9 153.8L296.9 153.2L294.4 152.6L292.2 152.3L289.4 152.2L286.6 152.3L284.3 152.6L281.9 153.2L279.8 153.8L277.6 154.6L275.9 155.4L273.8 156.5L272.0 157.6L270.4 158.8L268.9 159.9L267.5 161.1L265.8 162.6L264.7 163.8L263.2 165.5L261.9 167.0L260.8 168.4L259.6 170.0L258.4 171.6L257.3 173.3L256.0 174.4L254.9 172.8L253.9 171.1L252.9 169.4L251.8 167.6L250.7 165.6L249.7 163.8L248.8 162.1L247.9 160.4L246.8 158.5L245.7 156.5L244.7 154.8L243.7 153.2L242.7 151.5L241.6 149.8L240.6 148.1L239.4 146.4L238.3 144.8L237.1 143.1L235.9 141.4L234.6 139.7L233.4 138.2L232.2 136.9L230.8 135.2L229.4 133.8L228.2 132.4L226.6 130.9L225.3 129.6L223.8 128.3L222.2 126.8L220.8 125.7L219.4 124.6L217.7 123.3L216.0 122.1L214.3 121.0L212.6 119.9L211.0 118.9L209.1 117.9L207.0 116.8L205.4 116.0L203.3 115.1L201.4 114.3L199.2 113.5L197.3 112.8L195.3 112.2L193.0 111.6L190.8 111.0L188.6 110.6L185.8 110.1L183.5 109.8L180.7 109.5L178.5 109.4L175.7 109.3L172.9 109.4L170.6 109.5L167.8 109.8L165.6 110.1L162.8 110.6L160.6 111.0L158.3 111.6L156.1 112.2L154.1 112.8L152.2 113.5L149.9 114.4L148.2 115.1L146.0 116.2L144.3 117.0L142.6 117.9L140.8 119.0L139.0 120.1L137.3 121.2L135.7 122.4L134.2 123.5L132.6 124.9L130.9 126.3L129.7 127.4L128.1 129.0L126.9 130.2L125.4 131.9L124.2 133.3L123.0 134.7L121.7 136.4L120.6 138.0L119.4 139.7L118.4 141.4L117.4 143.1L116.3 145.1L115.4 147.0L114.6 148.7L113.7 150.9L113.0 152.8L112.2 154.8L111.6 157.1L111.0 159.3L110.4 161.6L110.0 163.8L109.6 166.5L109.3 168.8L109.1 171.6L109.0 174.4L109.1 177.2L109.2 180.0L109.5 182.8L109.8 185.1L110.2 187.3L110.7 189.7L111.3 191.9L111.9 194.0L112.6 196.3L113.4 198.5L114.1 200.2L115.1 202.4L115.9 204.1L116.9 206.0L118.0 207.9L119.1 209.7L120.2 211.4L121.3 213.1L122.5 214.6L123.6 216.0L124.9 217.6L126.4 219.2L127.5 220.5L129.1 222.0L130.3 223.2L132.0 224.7L133.6 226.0L135.0 227.1L136.5 228.2L138.2 229.3L139.9 230.4L141.7 231.6L143.7 232.7L145.4 233.6L147.1 234.4L149.4 235.4L151.0 236.1L153.3 236.9L155.5 237.6L157.8 238.3L160.0 238.8L162.2 239.3L164.5 239.7L166.7 240.1L169.5 240.4L171.2 240.5"/><path class="s3" d="M177.4 337.4L170.6 336.7L163.6 335.7L157.2 334.5L150.5 332.9L144.3 331.2L138.7 329.5L132.8 327.3L127.3 325.1L121.9 322.7L116.6 320.0L111.4 317.2L106.7 314.4L101.8 311.3L97.3 308.2L92.8 304.9L88.3 301.4L83.9 297.6L79.9 294.0L76.0 290.1L72.1 286.0L68.5 282.0L64.8 277.5L61.4 273.2L58.1 268.5L55.1 264.0L52.0 259.0L49.1 254.0L46.4 248.9L44.0 243.9L41.6 238.3L39.4 232.7L37.4 227.0L35.5 220.9L33.8 214.8L32.3 208.3L31.1 201.9L30.1 194.6L29.4 187.9L29.0 180.0L28.9 172.8L29.2 165.5L29.8 158.2L30.6 151.3L31.8 144.6L33.1 138.0L34.7 131.9L36.5 125.7L38.5 119.7L40.7 114.0L43.0 108.5L45.3 103.3L48.0 98.1L50.8 93.0L53.7 88.2L56.9 83.2L60.1 78.7L63.4 74.2L67.0 69.7L70.4 65.8L74.3 61.6L78.2 57.6L82.2 54.0L86.5 50.1L90.6 46.8L95.0 43.4L99.7 40.0L104.6 36.9L109.5 33.9L114.5 31.1L119.7 28.4L124.7 26.0L130.3 23.7L135.9 21.5L142.1 19.4L148.2 17.6L154.4 16.1L160.6 14.8L167.3 13.7L174.6 12.8L181.8 12.3L189.7 12.1L197.5 12.3L204.8 12.8L212.1 13.7L218.8 14.8L225.0 16.1L231.1 17.7L237.3 19.5L243.4 21.6L249.0 23.8L254.3 26.0L259.7 28.6L264.7 31.2L269.8 34.1L274.7 37.2L279.3 40.4L283.8 43.7L288.2 47.2L292.2 50.7L296.5 54.6L300.4 58.5L304.0 62.4L307.8 66.9L311.2 71.2L314.6 75.9L317.5 80.4L320.6 85.4L323.3 90.4L325.8 95.5L328.2 101.1L330.3 106.7L332.3 112.8L333.9 119.0L335.2 125.7L336.0 132.4L336.4 139.7L336.3 147.0L335.5 154.3L334.2 161.0L332.5 166.8L330.2 172.6L327.4 172.0L324.4 167.2L320.7 162.7L316.8 158.8L312.3 155.4L307.5 152.6L301.9 150.4L295.5 148.9L288.2 148.6L281.5 149.6L275.4 151.4L269.8 153.7L264.4 156.0L257.4 156.8L252.4 153.9L248.5 149.8L245.1 145.7L241.6 141.4L237.9 136.9L234.4 133.0L230.5 129.1L226.2 125.2L222.1 121.8L217.3 118.4L212.6 115.6L207.4 112.8L202.0 110.5L195.8 108.5L189.7 107.0L183.0 105.9L175.7 105.5L168.4 105.8L161.7 106.8L155.1 108.4L149.4 110.3L143.8 112.7L138.7 115.4L134.1 118.4L129.7 121.8L125.3 125.7L121.6 129.6L118.0 134.1L115.0 138.6L112.1 143.6L109.6 149.1L107.6 154.8L106.0 161.0L104.9 167.7L104.5 175.0L104.9 182.3L106.0 189.0L107.6 195.2L109.6 200.9L112.1 206.4L115.0 211.4L118.0 215.9L121.6 220.4L125.3 224.3L129.7 228.2L134.1 231.6L138.7 234.6L143.8 237.3L149.4 239.7L155.1 241.6L161.7 243.2L168.4 244.2L175.7 244.5L183.0 244.1L189.7 243.0L195.8 241.5L202.0 239.5L207.4 237.2L212.6 234.4L217.3 231.6L222.1 228.2L226.2 224.8L230.5 220.9L234.4 217.0L237.9 213.1L241.6 208.6L245.1 204.3L248.5 200.2L252.4 196.1L257.4 193.2L264.4 194.0L269.8 196.3L275.4 198.6L281.5 200.4L288.2 201.4L295.5 201.1L301.9 199.6L307.5 197.4L312.3 194.6L316.8 191.2L320.7 187.3L324.4 182.8L327.4 178.0L330.2 177.4L332.5 183.2L334.2 189.0L335.5 195.7L336.3 203.0L336.4 210.3L336.0 217.6L335.2 224.3L333.9 231.0L332.3 237.2L330.3 243.3L328.2 248.9L325.8 254.5L323.3 259.6L320.6 264.6L317.5 269.6L314.6 274.1L311.2 278.8L307.8 283.1L304.0 287.6L300.4 291.5L296.5 295.4L292.2 299.3L288.2 302.8L283.8 306.3L279.3 309.6L274.7 312.8L269.8 315.9L264.7 318.8L259.7 321.4L254.3 324.0L249.0 326.2L243.4 328.4L237.3 330.5L231.1 332.3L225.0 333.9L218.8 335.2L212.1 336.3L204.8 337.2L197.5 337.7L189.7 337.9L181.8 337.7L177.4 337.4"/><circle class="f4" cx="176.8" cy="175.0" r="11"/><circle class="f4" cx="288.8" cy="175.0" r="6"/><circle class="fa" cx="256.2" cy="175.0" r="4"/><text class="th" x="232" y="180">L₁</text><circle class="fa" cx="329.1" cy="175.0" r="4"/><text class="th" x="355" y="180">L₂</text><circle class="fa" cx="71.3" cy="175.0" r="4"/><text class="th" x="79" y="180">L₃</text><circle class="fa" cx="232.8" cy="78.0" r="4"/><text class="th" x="241" y="70">L₄</text><circle class="fa" cx="232.8" cy="272.0" r="4"/><text class="th" x="241" y="290">L₅</text><rect class="w2" x="410" y="50" width="30" height="18"/><text class="th" x="452" y="64">Forbidden at C = 3.28</text><text class="t2" x="452" y="84">open at L₂, still closed at L₃</text><path class="s1" d="M410 124h30"/><text class="th" x="452" y="129">C = 3.60, neck opens at L₁</text><text class="t2" x="452" y="149">particle can cross between primaries</text><path class="s3" d="M410 189h30"/><text class="th" x="452" y="194">C = 3.47, neck opens at L₂</text><text class="t2" x="452" y="214">particle can escape outward</text><circle class="f4" cx="425.0" cy="254.0" r="8"/><text class="th" x="452" y="259">Primaries, masses 0.9 and 0.1</text>
</svg>
<figcaption>Rotating frame with mass ratio $\mu = 0.1$ (larger than any planet, for legibility). Lowering $C_J$, which means raising the energy, opens the forbidden region first at $L_1$, then $L_2$, then $L_3$; it vanishes last at $L_4$ and $L_5$.</figcaption>
</figure>

## Stability and error analysis

### Order is not the whole story

A method of **order $r$** has local error $O(h^{r+1})$ and global error $O(h^{r})$ over a *fixed* time interval. Long mechanical runs raise a different question: how the error grows as the interval lengthens.

| Method | Order | Force evaluations per step | Symplectic | Time-reversible | Long-run energy error |
|---|:-:|:-:|:-:|:-:|---|
| Forward Euler | 1 | 1 | No | No | Grows without bound; orbits spiral outward |
| Symplectic Euler | 1 | 1 | Yes | No | Bounded, $O(h)$ |
| Leapfrog / velocity Verlet | 2 | 1 | Yes | Yes | Bounded, $O(h^2)$ |
| Implicit midpoint | 2 | implicit solve | Yes | Yes | Bounded; quadratic invariants exact |
| Classical RK4 | 4 | 4 | No | No | Small at first, grows linearly |
| Yoshida composition | 4, 6, 8 | 3, 7, 15 | Yes | Yes | Bounded, $O(h^{r})$ |
| Wisdom–Holman | 2 (in $h$) | 1 + Kepler solve | Yes | Yes | Bounded, $O(\varepsilon h^2)$ |
| IAS15 | 15 | adaptive | No | No | Machine precision, then $\sqrt{t}$ roundoff |

### Linear stability on the harmonic oscillator

Stability is analyzed on the harmonic oscillator $H = \tfrac12\left(p^2 + \omega^2 q^2\right)$, whose exact flow is a rotation in phase space. Every linear integrator becomes a matrix map $(q, p) \mapsto M (q, p)$. For kick–drift–kick leapfrog,

$$
M = \begin{pmatrix} 1 - \tfrac{1}{2}h^2\omega^2 & h \\ -h\omega^2\left(1 - \tfrac{1}{4}h^2\omega^2\right) & 1 - \tfrac{1}{2}h^2\omega^2 \end{pmatrix},
\qquad \det M = 1, \qquad \operatorname{tr} M = 2 - h^2\omega^2 .
$$

Because $\det M = 1$, the eigenvalues are $e^{\pm i\theta}$ (stable, on the unit circle) when $|\operatorname{tr} M| < 2$, and real and reciprocal (unstable) otherwise. Stability therefore requires

$$
h\,\omega < 2 .
$$

Leapfrog is *conditionally stable*: the step must resolve the fastest oscillation in the system. Within the stable range it rotates phase space at a slightly wrong frequency, a phase error that is the price of exact area preservation. Forward Euler, by contrast, has $\det M = 1 + h^2\omega^2 > 1$ for every $h$. Its map expands phase space at every step, which is the geometric origin of its energy growth.

### Roundoff

Beyond truncation error, each floating-point operation adds a rounding error. With careful implementation these errors behave like a random walk, so the energy error grows as $\sqrt{t}$ (Brouwer's law). Careless implementations show linear growth. Remedies include compensated (Kahan) summation of positions, writing updates in increment form so small displacements are not lost against large coordinates, and exploiting time-reversibility, which prevents first-order systematic drift.

### Demonstration: area and energy

The script below evolves a small loop of initial conditions for a pendulum under three methods and measures how the enclosed phase-space area and the energy change. The loop stretches into a filament, so its area is measured with many points.

```python
import numpy as np

G_OVER_L = 9.81          # pendulum with m = l = 1: H = p^2/2 + g(1 - cos q)

def force(q):            # -dV/dq
    return -G_OVER_L * np.sin(q)

def energy(q, p):
    return 0.5 * p**2 + G_OVER_L * (1 - np.cos(q))

def explicit_euler(q, p, h):
    return q + h * p, p + h * force(q)

def symplectic_euler(q, p, h):
    p = p + h * force(q)
    return q + h * p, p

def leapfrog(q, p, h):
    p = p + 0.5 * h * force(q)
    q = q + h * p
    p = p + 0.5 * h * force(q)
    return q, p

def polygon_area(q, p):
    """Shoelace formula for the area enclosed by an ordered loop of points."""
    return 0.5 * abs(np.dot(q, np.roll(p, -1)) - np.dot(p, np.roll(q, -1)))

# A small loop of initial conditions around (q, p) = (1, 0)
phi = np.linspace(0, 2 * np.pi, 2000, endpoint=False)
q0, p0 = 1.0 + 0.1 * np.cos(phi), 0.1 * np.sin(phi)
h, n_steps = 0.05, 2000

for name, step in [("explicit Euler", explicit_euler),
                   ("symplectic Euler", symplectic_euler),
                   ("leapfrog", leapfrog)]:
    q, p = q0.copy(), p0.copy()
    E_start = energy(q[0], p[0])
    for _ in range(n_steps):
        q, p = step(q, p, h)
    area_ratio = polygon_area(q, p) / polygon_area(q0, p0)
    rel_dE = (energy(q[0], p[0]) - E_start) / E_start
    print(f"{name:17s} area ratio = {area_ratio:10.4g}   relative energy change = {rel_dE:+.2e}")
```

It prints:

```text
explicit Euler    area ratio =  1.242e+04   relative energy change = +4.21e+01
symplectic Euler  area ratio =     0.9999   relative energy change = -6.80e-02
leapfrog          area ratio =     0.9999   relative energy change = -2.39e-03
```

After 2,000 steps, explicit Euler has inflated the phase-space area by four orders of magnitude and multiplied the energy by about 40. Both symplectic methods preserve the area; the remaining 0.01% is the error in measuring the area of a stretched polygon. Their energy errors are bounded, and leapfrog's is smaller because it is second-order.

## Structure-preserving machine learning

Neural networks trained to predict the next state of a mechanical system generally conserve nothing, and their rollouts drift. Building the mechanical structure into the architecture fixes this:

| Model | Learns | Guarantee |
|---|---|---|
| Hamiltonian neural network (Greydanus et al., 2019) | Scalar $H_\theta(q, p)$; dynamics from Hamilton's equations via automatic differentiation | The continuous-time model conserves $H_\theta$ exactly; integrate it with a symplectic method to keep that in discrete time |
| Lagrangian neural network (Cranmer et al., 2020) | Scalar $L_\theta(q, \dot q)$; accelerations from the Euler–Lagrange equations | Works in arbitrary coordinates, no canonical momenta needed |
| SympNets, symplectic recurrent networks | The one-step map itself, as a composition of symplectic layers | Each learned step is exactly symplectic |
| Equivariant graph networks | Forces or energies invariant under rotations and translations | Momentum and angular-momentum conservation; the basis of modern MLIPs |

For an LNN the accelerations follow from expanding $\frac{d}{dt}\nabla_{\dot q} L = \nabla_q L$:

$$
\ddot q = \left(\nabla_{\dot q}\nabla_{\dot q}^{\top} L\right)^{-1}\left[\nabla_q L - \left(\nabla_{\dot q}\nabla_{q}^{\top} L\right)\dot q\right] ,
$$

where the second term's matrix has entries $\partial^2 L / \partial \dot q_i\, \partial q_j$. It requires the learned Hessian with respect to velocity (the mass matrix) to be invertible. A minimal PyTorch implementation of both models using `torch.func`:

```python
import torch
import torch.nn as nn
from torch.func import grad, hessian, jacrev, vmap

class HamiltonianNN(nn.Module):
    """H_theta(q, p); dynamics from Hamilton's equations, so H_theta is conserved exactly."""
    def __init__(self, dim, width=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * dim, width), nn.Tanh(),
                                 nn.Linear(width, width), nn.Tanh(),
                                 nn.Linear(width, 1))

    def H(self, q, p):                                   # single sample -> scalar
        return self.net(torch.cat([q, p], dim=-1)).squeeze(-1)

    def vector_field(self, q, p):                        # batched (B, dim) inputs
        dHdq, dHdp = vmap(grad(self.H, argnums=(0, 1)))(q, p)
        return dHdp, -dHdq                               # (dq/dt, dp/dt)

class LagrangianNN(nn.Module):
    """L_theta(q, qdot); accelerations from the Euler-Lagrange equations."""
    def __init__(self, dim, width=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * dim, width), nn.Softplus(),
                                 nn.Linear(width, width), nn.Softplus(),
                                 nn.Linear(width, 1))

    def L(self, q, qd):                                  # single sample -> scalar
        return self.net(torch.cat([q, qd], dim=-1)).squeeze(-1)

    def _accel(self, q, qd):
        # d/dt (dL/dqd) = dL/dq  expands to  M qdd = dL/dq - (d2L/dqd dq) qd,
        # with mass matrix M = d2L/dqd2 (must be invertible).
        M = hessian(self.L, argnums=1)(q, qd)
        dLdq = grad(self.L, argnums=0)(q, qd)
        mixed = jacrev(grad(self.L, argnums=1), argnums=0)(q, qd)
        return torch.linalg.solve(M, dLdq - mixed @ qd)

    def acceleration(self, q, qd):                       # batched (B, dim) inputs
        return vmap(self._accel)(q, qd)
```

Both are trained by regressing the predicted time derivatives (or short integrated rollouts) against observed trajectories. Replacing the network in `LagrangianNN.L` with the analytic $L = \tfrac12\dot q^2 - \tfrac12 q^2$ returns $\ddot q = -q$ exactly, which is a useful unit test.

## Practical guidance

- **Default to symplectic for conservative dynamics.** Use velocity Verlet for MD-like problems, a Wisdom–Holman variant for planetary systems, and higher-order compositions when you need accuracy at a fixed step. Reserve adaptive non-symplectic solvers for dissipative, stiff, or short runs, or use one accurate enough (IAS15) that structure preservation stops mattering.
- **Keep the step fixed, or change it carefully.** A symplectic method with a naively adaptive step loses its shadow Hamiltonian. Use time-transformation (Sundman) techniques or hybrid schemes instead.
- **Set $h$ from the fastest mode.** Stability requires $h\,\omega_{\max} < 2$, and accuracy typically needs $h\,\omega_{\max} \lesssim 0.3$ or smaller. Remove or slow the fastest modes (constraints, mass repartitioning, multiple time stepping) rather than shrinking the step for the entire system.
- **Monitor conserved quantities.** Track energy, and momentum and angular momentum where applicable. A bounded oscillation is healthy. A steady trend means a bug, too large a step, non-conservative forces (cutoffs without smoothing, direct-force ML models), or a thermostat artifact.
- **Match the force solver to the regime.** Use direct sums for small collisional systems, tree or FMM for large ones, and PM, TreePM, or PME for periodic long-range forces. Soften only when particles represent a smooth distribution.

## See also

- [Geometric Formalism](geometric-mechanics.html): symplectic forms, Liouville's theorem, and generating functions, the structure these integrators preserve.
- [Lagrangian &amp; Hamiltonian Mechanics](lagrangian-hamiltonian.html): the action principle and Hamilton's equations being discretized.
- [Chaos &amp; Nonlinear Dynamics](chaos-and-computational.html): the long-time behavior that makes structure preservation necessary.
- [Computational Physics](../computational-physics/): ODE and PDE solvers, Monte Carlo, and HPC across physics.
- [Statistical Mechanics](../statistical-mechanics/): the ensemble theory behind thermostats and barostats.
