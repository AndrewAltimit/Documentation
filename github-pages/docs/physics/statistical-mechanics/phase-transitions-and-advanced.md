---
layout: docs
title: "Statistical Mechanics: Phase Transitions & Graduate Formalism"
description: "Why matter changes state abruptly, why different systems share the same critical exponents, and how to handle fluctuations out of equilibrium."
permalink: /docs/physics/statistical-mechanics/phase-transitions-and-advanced.html
---

Heat a magnet and it loses its magnetization at a sharp temperature. Nothing in the force between two neighbouring spins hints at that number, or that the change should be sharp at all. Phase transitions are properties of the crowd. This page explains where they come from, why a boiling fluid and a magnet obey the same power laws near their critical points, and how to compute those laws. Its later sections cover fluctuations, systems out of equilibrium and simulation, and it ends with a compact [reference block](#graduate-level-reference) of field-theory methods. It assumes the [ensembles](./) and [mean-field theory](classical-and-quantum.html#mean-field-theory).

The quickest introduction is to operate one. In the **Ising model** each site of a lattice carries a spin $s_i = \pm1$, and neighbours lower their energy by $J$ when they agree:

$$H = -J \sum_{\langle ij \rangle} s_i s_j - h \sum_i s_i .$$

{% include lab.html id="ising" title="The Ising model at its critical point" caption="A 128 × 128 lattice sampled with the real update rule. At 2.27 there are clusters of every size and the magnetization wanders slowly. Cool to 1.8 and press Randomize: domains grow and one side wins, or a stripe gets stuck. Heat to 3 and order vanishes within a few sweeps. Below the critical temperature, bring the field slowly through zero to see the magnetization hang on and then jump. Near the critical point, compare Metropolis with Wolff in the lower trace." %}

At low temperature agreement wins, at high temperature entropy wins, and at $k_BT_c = 2.269\,J$ neither does. The rest of this page is largely about that one point.

## Phase transitions

### Singularities need the thermodynamic limit

A **phase transition** is a point where the free energy is non-analytic as a function of its control parameters. For any finite system the partition function is a finite sum of positive analytic terms, so $F = -k_B T \ln Z$ is analytic. Singularities appear only in the limit $N \to \infty$. Lee and Yang (1952) made this precise. The zeros of $Z$ in the complex plane of the magnetic field (or fugacity) never lie on the physical real axis for finite $N$. As $N \to \infty$ they accumulate and pinch the real axis at the transition point. For the Ising ferromagnet the zeros lie exactly on the unit circle in the complex fugacity $e^{-2\beta h}$ (the Lee–Yang circle theorem). Lee–Yang zeros were observed experimentally in 2015, through the coherence of a probe spin coupled to an Ising-type spin bath.

### Classification

The modern classification distinguishes transitions by whether a latent heat is present and whether the correlation length diverges. Ehrenfest's older scheme, based on which derivative of $F$ is discontinuous, fails for transitions such as the λ point of helium, where $C_P$ diverges instead of jumping.

| | First-order (discontinuous) | Continuous (critical) |
|---|---|---|
| Order parameter | Jumps at the transition | Goes to zero continuously |
| Latent heat | Yes, $L = T \Delta S$ | No |
| Correlation length $\xi$ | Finite | Diverges, $\xi \sim \lvert t\rvert^{-\nu}$ |
| Coexistence, metastability, hysteresis | Yes (supercooling, superheating, nucleation) | No |
| Behaviour near $T_c$ | Non-universal | Universal power laws |
| Examples | Melting, boiling below $T_c$, most structural transitions | Liquid–gas critical point, Curie point of a ferromagnet, superfluid λ transition, superconducting transition |

A third type, the **infinite-order** Berezinskii–Kosterlitz–Thouless transition, has an essential singularity in which every derivative of $F$ is continuous (see [below](#low-dimensional-systems)).

**Quantum phase transitions** occur at $T = 0$ as pressure, field or doping passes a critical value, driven by quantum rather than thermal fluctuations. Imaginary time then acts like extra dimensions, $z$ of them, where $z$ relates time and length scales by $\xi_\tau \sim \xi^z$. A $d$-dimensional quantum critical point therefore often behaves like a classical one in $d + z$ dimensions. See [Condensed Matter: Advanced Formalism](../condensed-matter/advanced-formalism.html).

### Phase diagrams and coexistence

<figure class="fig">
<svg viewBox="0 0 720 320" role="img" aria-label="Left: van der Waals vapour-pressure line ending at the critical point. Right: magnet field-temperature diagram with a first-order line at zero field ending at the Curie point">
  <defs><marker id="pd-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <path class="grid" d="M54.0 262.0L344.0 262.0"/>
  <text class="t2" x="46" y="266" text-anchor="end">0</text>
  <path class="grid" d="M54.0 148.0L344.0 148.0"/>
  <text class="t2" x="46" y="152" text-anchor="end">1</text>
  <path class="grid" d="M54.0 34.0L344.0 34.0"/>
  <text class="t2" x="46" y="38" text-anchor="end">2</text>
  <path class="grid" d="M54.0 34.0L54.0 262.0"/>
  <text class="t2" x="54" y="280" text-anchor="middle">0.6</text>
  <path class="grid" d="M136.9 34.0L136.9 262.0"/>
  <text class="t2" x="136.9" y="280" text-anchor="middle">0.8</text>
  <path class="grid" d="M219.7 34.0L219.7 262.0"/>
  <text class="t2" x="219.7" y="280" text-anchor="middle">1</text>
  <path class="grid" d="M302.6 34.0L302.6 262.0"/>
  <text class="t2" x="302.6" y="280" text-anchor="middle">1.2</text>
  <path class="axis" d="M54 34V262H344"/>
  <text class="t2" x="199" y="300" text-anchor="middle">T / T<tspan dy="4" font-size="11">c</tspan></text>
  <text class="t2" x="20" y="24">P / P<tspan dy="4" font-size="11">c</tspan></text>
  <path class="s1" d="M54.0 252.1L58.1 251.1L62.3 250.1L66.4 248.9L70.6 247.8L74.7 246.5L78.9 245.2L83.0 243.8L87.1 242.3L91.3 240.8L95.4 239.1L99.6 237.4L103.7 235.7L107.9 233.8L112.0 231.8L116.1 229.8L120.3 227.7L124.4 225.5L128.6 223.2L132.7 220.8L136.9 218.3L141.0 215.7L145.1 213.1L149.3 210.3L153.4 207.4L157.6 204.5L161.7 201.4L165.9 198.3L170.0 195.0L174.1 191.7L178.3 188.2L182.4 184.7L186.6 181.0L190.7 177.3L194.9 173.4L199.0 169.4L203.1 165.4L207.3 161.2L211.4 156.9L215.6 152.5L218.9 148.9L219.7 148.0"/>
  <circle class="fa" cx="219.7" cy="148.0" r="5"/>
  <text x="112" y="113.8" text-anchor="middle">liquid</text>
  <text x="228" y="227.8" text-anchor="middle">gas</text>
  <path class="edge dash" d="M137 137C199 23 344 68 261 216" marker-end="url(#pd-arrow)"/>
  <path class="grid" d="M414.0 262.0L704.0 262.0"/>
  <text class="t2" x="406" y="266" text-anchor="end">−</text>
  <path class="grid" d="M414.0 148.0L704.0 148.0"/>
  <text class="t2" x="406" y="152" text-anchor="end">0</text>
  <path class="grid" d="M414.0 34.0L704.0 34.0"/>
  <text class="t2" x="406" y="38" text-anchor="end">+</text>
  <path class="grid" d="M414.0 34.0L414.0 262.0"/>
  <text class="t2" x="414" y="280" text-anchor="middle">0</text>
  <path class="grid" d="M496.9 34.0L496.9 262.0"/>
  <text class="t2" x="496.9" y="280" text-anchor="middle">0.5</text>
  <path class="grid" d="M579.7 34.0L579.7 262.0"/>
  <text class="t2" x="579.7" y="280" text-anchor="middle">1</text>
  <path class="grid" d="M662.6 34.0L662.6 262.0"/>
  <text class="t2" x="662.6" y="280" text-anchor="middle">1.5</text>
  <path class="axis" d="M414 34V262H704"/>
  <text class="t2" x="559" y="300" text-anchor="middle">T / T<tspan dy="4" font-size="11">c</tspan></text>
  <text class="t2" x="380" y="24">Field h</text>
  <path class="s1" d="M414.0 148.0L579.7 148.0"/>
  <circle class="fa" cx="579.7" cy="148.0" r="5"/>
  <text x="496.9" y="102.4" text-anchor="middle">mostly up</text>
  <text x="496.9" y="205" text-anchor="middle">mostly down</text>
  <path class="edge dash" d="M538 114C596 34 696 91 638 159S588 216 555 199" marker-end="url(#pd-arrow)"/>
</svg>
<figcaption>The same diagram twice. Left: vapour pressure of a van der Waals fluid. Right: an Ising magnet in a field. Crossing the solid line is a first-order transition with a jump in density or magnetization. The jump shrinks along the line and vanishes at its end, the critical point. Going around the end (dashed) turns liquid into gas, or up into down, without any transition.</figcaption>
</figure>

Coexistence lines follow the Clausius–Clapeyron relation, treated together with the phase diagram of water on the [Thermodynamics](../thermodynamics.html#phase-equilibrium) page. The end of the line is what concerns us here.

## Landau theory

Landau (1937) proposed that near a continuous transition the free-energy density can be expanded in powers of a small **order parameter** $m$: magnetization, density difference, superfluid amplitude, and so on. Only terms allowed by the symmetry of the disordered phase appear. For an Ising-like ($m \to -m$) symmetry:

$$f(m) = f_0 + a\, t\, m^2 + b\, m^4 - h\, m, \qquad t = \frac{T - T_c}{T_c}, \quad a, b > 0 .$$

<figure class="fig">
<svg viewBox="0 0 720 260" role="img" aria-label="Landau free energy above, at and below the critical temperature: single well, flat quartic well, double well">
  <path class="axis" d="M20.0 173.7L230.0 173.7"/>
  <path class="grid" d="M125.0 40.0L125.0 220.0"/>
  <path class="s1" d="M59.0 48.3L60.5 56.6L62.0 64.4L63.5 71.9L65.0 78.9L66.5 85.6L68.0 91.9L69.5 97.8L71.0 103.4L72.5 108.7L74.0 113.7L75.5 118.4L77.0 122.8L78.5 126.9L80.0 130.8L81.5 134.4L83.0 137.8L84.5 141.0L86.0 143.9L87.5 146.7L89.0 149.3L90.5 151.7L92.0 153.9L93.5 156.0L95.0 157.9L96.5 159.7L98.0 161.3L99.5 162.8L101.0 164.2L102.5 165.5L104.0 166.6L105.5 167.7L107.0 168.6L108.5 169.5L110.0 170.3L111.5 170.9L113.0 171.5L114.5 172.1L116.0 172.5L117.5 172.9L119.0 173.2L120.5 173.4L122.0 173.6L123.5 173.7L125.0 173.7L126.5 173.7L128.0 173.6L129.5 173.4L131.0 173.2L132.5 172.9L134.0 172.5L135.5 172.1L137.0 171.5L138.5 170.9L140.0 170.3L141.5 169.5L143.0 168.6L144.5 167.7L146.0 166.6L147.5 165.5L149.0 164.2L150.5 162.8L152.0 161.3L153.5 159.7L155.0 157.9L156.5 156.0L158.0 153.9L159.5 151.7L161.0 149.3L162.5 146.7L164.0 143.9L165.5 141.0L167.0 137.8L168.5 134.4L170.0 130.8L171.5 126.9L173.0 122.8L174.5 118.4L176.0 113.7L177.5 108.7L179.0 103.4L180.5 97.8L182.0 91.9L183.5 85.6L185.0 78.9L186.5 71.9L188.0 64.4L189.5 56.6L191.0 48.3"/>
  <text class="th" x="125" y="26" text-anchor="middle">T &gt; T<tspan dy="4" font-size="11">c</tspan></text>
  <text class="ti" x="226" y="191.7" text-anchor="end">m</text>
  <circle class="fa" cx="125.0" cy="173.7" r="5"/>
  <path class="axis" d="M255.0 173.7L465.0 173.7"/>
  <path class="grid" d="M360.0 40.0L360.0 220.0"/>
  <path class="s1" d="M280.5 43.9L282.0 53.4L283.5 62.4L285.0 70.9L286.5 78.8L288.0 86.4L289.5 93.4L291.0 100.0L292.5 106.2L294.0 112.0L295.5 117.5L297.0 122.5L298.5 127.2L300.0 131.6L301.5 135.6L303.0 139.4L304.5 142.9L306.0 146.1L307.5 149.0L309.0 151.7L310.5 154.2L312.0 156.5L313.5 158.5L315.0 160.4L316.5 162.1L318.0 163.6L319.5 165.0L321.0 166.2L322.5 167.3L324.0 168.3L325.5 169.1L327.0 169.9L328.5 170.5L330.0 171.1L331.5 171.6L333.0 172.0L334.5 172.3L336.0 172.6L337.5 172.9L339.0 173.1L340.5 173.2L342.0 173.4L343.5 173.5L345.0 173.5L346.5 173.6L348.0 173.6L349.5 173.7L351.0 173.7L352.5 173.7L354.0 173.7L355.5 173.7L357.0 173.7L358.5 173.7L360.0 173.7L361.5 173.7L363.0 173.7L364.5 173.7L366.0 173.7L367.5 173.7L369.0 173.7L370.5 173.7L372.0 173.6L373.5 173.6L375.0 173.5L376.5 173.5L378.0 173.4L379.5 173.2L381.0 173.1L382.5 172.9L384.0 172.6L385.5 172.3L387.0 172.0L388.5 171.6L390.0 171.1L391.5 170.5L393.0 169.9L394.5 169.1L396.0 168.3L397.5 167.3L399.0 166.2L400.5 165.0L402.0 163.6L403.5 162.1L405.0 160.4L406.5 158.5L408.0 156.5L409.5 154.2L411.0 151.7L412.5 149.0L414.0 146.1L415.5 142.9L417.0 139.4L418.5 135.6L420.0 131.6L421.5 127.2L423.0 122.5L424.5 117.5L426.0 112.0L427.5 106.2L429.0 100.0L430.5 93.4L432.0 86.4L433.5 78.8L435.0 70.9L436.5 62.4L438.0 53.4L439.5 43.9"/>
  <text class="th" x="360" y="26" text-anchor="middle">T = T<tspan dy="4" font-size="11">c</tspan></text>
  <text class="ti" x="461" y="191.7" text-anchor="end">m</text>
  <circle class="fa" cx="360.0" cy="173.7" r="5"/>
  <path class="axis" d="M490.0 173.7L700.0 173.7"/>
  <path class="grid" d="M595.0 40.0L595.0 220.0"/>
  <path class="s1" d="M493.0 50.1L494.5 63.7L496.0 76.5L497.5 88.5L499.0 99.8L500.5 110.4L502.0 120.3L503.5 129.6L505.0 138.2L506.5 146.2L508.0 153.6L509.5 160.4L511.0 166.7L512.5 172.5L514.0 177.7L515.5 182.5L517.0 186.9L518.5 190.8L520.0 194.3L521.5 197.4L523.0 200.1L524.5 202.5L526.0 204.5L527.5 206.2L529.0 207.6L530.5 208.7L532.0 209.6L533.5 210.2L535.0 210.6L536.5 210.7L538.0 210.7L539.5 210.5L541.0 210.1L542.5 209.5L544.0 208.8L545.5 208.0L547.0 207.0L548.5 206.0L550.0 204.8L551.5 203.6L553.0 202.3L554.5 201.0L556.0 199.6L557.5 198.1L559.0 196.7L560.5 195.2L562.0 193.8L563.5 192.3L565.0 190.8L566.5 189.4L568.0 188.0L569.5 186.6L571.0 185.3L572.5 184.0L574.0 182.8L575.5 181.6L577.0 180.5L578.5 179.4L580.0 178.5L581.5 177.6L583.0 176.8L584.5 176.1L586.0 175.5L587.5 174.9L589.0 174.5L590.5 174.2L592.0 173.9L593.5 173.8L595.0 173.7L596.5 173.8L598.0 173.9L599.5 174.2L601.0 174.5L602.5 174.9L604.0 175.5L605.5 176.1L607.0 176.8L608.5 177.6L610.0 178.5L611.5 179.4L613.0 180.5L614.5 181.6L616.0 182.8L617.5 184.0L619.0 185.3L620.5 186.6L622.0 188.0L623.5 189.4L625.0 190.8L626.5 192.3L628.0 193.8L629.5 195.2L631.0 196.7L632.5 198.1L634.0 199.6L635.5 201.0L637.0 202.3L638.5 203.6L640.0 204.8L641.5 206.0L643.0 207.0L644.5 208.0L646.0 208.8L647.5 209.5L649.0 210.1L650.5 210.5L652.0 210.7L653.5 210.7L655.0 210.6L656.5 210.2L658.0 209.6L659.5 208.7L661.0 207.6L662.5 206.2L664.0 204.5L665.5 202.5L667.0 200.1L668.5 197.4L670.0 194.3L671.5 190.8L673.0 186.9L674.5 182.5L676.0 177.7L677.5 172.5L679.0 166.7L680.5 160.4L682.0 153.6L683.5 146.2L685.0 138.2L686.5 129.6L688.0 120.3L689.5 110.4L691.0 99.8L692.5 88.5L694.0 76.5L695.5 63.7L697.0 50.1"/>
  <text class="th" x="595" y="26" text-anchor="middle">T &lt; T<tspan dy="4" font-size="11">c</tspan></text>
  <text class="ti" x="696" y="191.7" text-anchor="end">m</text>
  <circle class="fa" cx="653.1" cy="210.7" r="5"/>
  <text x="653.1" y="232.7" text-anchor="middle">+m<tspan dy="4" font-size="11">0</tspan></text>
  <circle class="fa" cx="536.9" cy="210.7" r="5"/>
  <text x="536.9" y="232.7" text-anchor="middle">−m<tspan dy="4" font-size="11">0</tspan></text>
</svg>
<figcaption>Landau free energy at $h = 0$, plotted from $f = a t m^2 + b m^4$. Above $T_c$ the only minimum is $m = 0$. At $T_c$ the curvature vanishes, so restoring forces are weak and fluctuations grow. Below $T_c$ the symmetric point is a maximum and the system must choose one of two equivalent minima, breaking the $m \to -m$ symmetry.</figcaption>
</figure>

Minimizing $f$ gives the **mean-field (Landau) exponents**. These are the same as those of Weiss mean-field theory:

| Quantity | Landau result | Exponent |
|---|---|---|
| Order parameter, $t < 0$ | $m_0 = \sqrt{a\lvert t\rvert / 2b}$ | $\beta = 1/2$ |
| Susceptibility | $\chi = \partial m / \partial h \propto \lvert t\rvert^{-1}$ | $\gamma = 1$ |
| Critical isotherm, $t = 0$ | $m = (h/4b)^{1/3}$ | $\delta = 3$ |
| Specific heat | Finite jump $\Delta C = a^2 / (2b\,T_c)$ per unit volume | $\alpha = 0$ (discontinuity) |

**First-order transitions** in Landau theory arise in two ways:

- **A cubic invariant.** Symmetry may allow a term $c\,m^3$, as for the three-state Potts model in 3D, the nematic–isotropic transition of liquid crystals, or crystallization. The minimum then jumps discontinuously.
- **A negative quartic coefficient.** If $b < 0$, a stabilizing $m^6$ term is required and the transition is first order. The point where $b$ changes sign is a **tricritical point**. An example is the $^3$He–$^4$He mixture.

**Ginzburg–Landau theory** makes $m$ a field $m(\mathbf{r})$ and adds a gradient term $\tfrac{\kappa}{2}(\nabla m)^2$. This gives the Ornstein–Zernike correlations and a correlation length $\xi \propto \lvert t\rvert^{-1/2}$, so $\nu = 1/2$ and $\eta = 0$.

### When mean-field theory fails: the Ginzburg criterion

Landau theory neglects fluctuations. It is self-consistent only if fluctuations of $m$ within a correlation volume are small compared with $m$ itself. Comparing $\langle \delta m^2 \rangle$ over a volume $\xi^d$ with $m_0^2$ gives the **Ginzburg criterion**. Mean-field theory holds for

$$\lvert t \rvert \gg \text{Gi}, \qquad \text{Gi} \sim \left(\frac{k_B}{\Delta C\, \xi_0^d}\right)^{2/(4-d)}$$

where $\xi_0$ is the microscopic correlation length. Two conclusions follow:

- **Upper critical dimension.** Above $d_c = 4$ (for $\phi^4$-type theories), fluctuations are irrelevant close to $T_c$ and mean-field exponents are exact. Exactly at $d = 4$ there are logarithmic corrections.
- **Width of the critical region.** In $d = 3$ the critical region has width $\text{Gi}$. For conventional superconductors $\xi_0$ is very large (hundreds of nanometres), so $\text{Gi} \sim (T_c/T_F)^4$ is typically below $10^{-12}$ and BCS mean-field theory is essentially exact. For liquid–gas critical points and magnets $\xi_0$ is atomic, $\text{Gi}$ is of order 0.01–1, and non-classical exponents are observed.

## Critical phenomena and universality

### Critical exponents

Near a continuous transition, observables follow power laws in $t = (T - T_c)/T_c$ and in the conjugate field $h$:

| Exponent | Definition | Condition |
|---|---|---|
| $\alpha$ | $C \sim \lvert t\rvert^{-\alpha}$ | $h = 0$ |
| $\beta$ | $m \sim (-t)^{\beta}$ | $h = 0$, $t < 0$ |
| $\gamma$ | $\chi \sim \lvert t\rvert^{-\gamma}$ | $h = 0$ |
| $\delta$ | $m \sim h^{1/\delta}$ | $t = 0$ |
| $\nu$ | $\xi \sim \lvert t\rvert^{-\nu}$ | $h = 0$ |
| $\eta$ | $G(r) \sim r^{-(d-2+\eta)}$ | $t = 0$ |
| $z$ | relaxation time $\tau \sim \xi^{z}$ | dynamics |

<figure class="fig">
<svg viewBox="0 0 720 340" role="img" aria-label="Spontaneous magnetization against reduced temperature for mean field, 3D Ising and 2D Ising; the 2D curve is flattest and drops most abruptly">
  <path class="grid" d="M54.0 280.0L384.0 280.0"/>
  <text class="t2" x="46" y="284" text-anchor="end">0</text>
  <path class="grid" d="M54.0 157.0L384.0 157.0"/>
  <text class="t2" x="46" y="161" text-anchor="end">0.5</text>
  <path class="grid" d="M54.0 34.0L384.0 34.0"/>
  <text class="t2" x="46" y="38" text-anchor="end">1</text>
  <path class="grid" d="M54.0 34.0L54.0 280.0"/>
  <text class="t2" x="54" y="298" text-anchor="middle">0.75</text>
  <path class="grid" d="M115.1 34.0L115.1 280.0"/>
  <text class="t2" x="115.1" y="298" text-anchor="middle">0.8</text>
  <path class="grid" d="M176.2 34.0L176.2 280.0"/>
  <text class="t2" x="176.2" y="298" text-anchor="middle">0.85</text>
  <path class="grid" d="M237.3 34.0L237.3 280.0"/>
  <text class="t2" x="237.3" y="298" text-anchor="middle">0.9</text>
  <path class="grid" d="M298.4 34.0L298.4 280.0"/>
  <text class="t2" x="298.4" y="298" text-anchor="middle">0.95</text>
  <path class="grid" d="M359.6 34.0L359.6 280.0"/>
  <text class="t2" x="359.6" y="298" text-anchor="middle">1</text>
  <path class="axis" d="M54 34V280H384"/>
  <text class="t2" x="219" y="318" text-anchor="middle">T / T<tspan dy="4" font-size="11">c</tspan></text>
  <text class="t2" x="20" y="24">Magnetization</text>
  <path class="s1" d="M54.0 41.4L58.4 41.6L62.7 41.9L67.0 42.1L71.3 42.4L75.6 42.6L79.8 42.8L84.0 43.1L88.2 43.4L92.3 43.6L96.4 43.9L100.4 44.2L104.5 44.4L108.5 44.7L112.5 45.0L116.4 45.3L120.3 45.6L124.2 45.9L128.0 46.2L131.8 46.5L135.6 46.9L139.4 47.2L143.1 47.5L146.8 47.8L150.4 48.2L154.0 48.5L157.6 48.9L161.2 49.2L164.7 49.6L168.2 50.0L171.7 50.3L175.1 50.7L178.5 51.1L181.9 51.5L185.2 51.9L188.5 52.3L191.8 52.7L195.0 53.1L198.2 53.5L201.4 53.9L204.6 54.4L207.7 54.8L210.8 55.3L213.8 55.7L216.8 56.2L219.8 56.6L222.8 57.1L225.7 57.6L228.6 58.1L231.5 58.5L234.3 59.0L237.1 59.6L239.9 60.1L242.6 60.6L245.3 61.1L248.0 61.7L250.6 62.2L253.2 62.7L255.8 63.3L258.3 63.9L260.9 64.5L263.3 65.0L265.8 65.6L268.2 66.2L270.6 66.8L273.0 67.5L275.3 68.1L277.6 68.7L279.8 69.4L282.1 70.0L284.3 70.7L286.4 71.4L288.6 72.1L290.7 72.8L292.7 73.5L294.8 74.2L296.8 74.9L298.8 75.7L300.7 76.4L302.6 77.2L304.5 78.0L306.4 78.8L308.2 79.6L310.0 80.4L311.7 81.2L313.4 82.1L315.1 82.9L316.8 83.8L318.4 84.7L320.0 85.6L321.6 86.5L323.1 87.5L324.6 88.4L326.1 89.4L327.5 90.4L328.9 91.4L330.3 92.4L331.7 93.5L333.0 94.6L334.3 95.7L335.5 96.8L336.7 97.9L337.9 99.1L339.1 100.3L340.2 101.5L341.3 102.8L342.3 104.1L343.4 105.4L344.4 106.7L345.3 108.1L346.3 109.5L347.2 111.0L348.0 112.5L348.9 114.0L349.7 115.6L350.4 117.3L351.2 119.0L351.9 120.7L352.6 122.6L353.2 124.4L353.8 126.4L354.4 128.5L355.0 130.6L355.5 132.8L356.0 135.2L356.5 137.6L356.9 140.2L357.3 143.0L357.6 145.9L358.0 149.1L358.3 152.5L358.5 156.2L358.8 160.2L359.0 164.8L359.2 169.9L359.3 175.9L359.4 183.1L359.5 192.4L359.5 206.4L359.6 280.0L359.6 280.0L384.0 280.0"/>
  <path class="s2" d="M54.0 58.7L58.4 59.3L62.7 59.9L67.0 60.5L71.3 61.2L75.6 61.8L79.8 62.5L84.0 63.1L88.2 63.8L92.3 64.5L96.4 65.2L100.4 65.9L104.5 66.6L108.5 67.3L112.5 68.0L116.4 68.7L120.3 69.5L124.2 70.2L128.0 71.0L131.8 71.7L135.6 72.5L139.4 73.3L143.1 74.1L146.8 74.9L150.4 75.7L154.0 76.5L157.6 77.4L161.2 78.2L164.7 79.0L168.2 79.9L171.7 80.8L175.1 81.6L178.5 82.5L181.9 83.4L185.2 84.3L188.5 85.2L191.8 86.2L195.0 87.1L198.2 88.0L201.4 89.0L204.6 89.9L207.7 90.9L210.8 91.9L213.8 92.9L216.8 93.9L219.8 94.9L222.8 95.9L225.7 96.9L228.6 98.0L231.5 99.0L234.3 100.1L237.1 101.1L239.9 102.2L242.6 103.3L245.3 104.4L248.0 105.5L250.6 106.6L253.2 107.8L255.8 108.9L258.3 110.1L260.9 111.2L263.3 112.4L265.8 113.6L268.2 114.8L270.6 116.0L273.0 117.2L275.3 118.4L277.6 119.7L279.8 120.9L282.1 122.2L284.3 123.5L286.4 124.8L288.6 126.1L290.7 127.4L292.7 128.7L294.8 130.1L296.8 131.4L298.8 132.8L300.7 134.2L302.6 135.6L304.5 137.0L306.4 138.4L308.2 139.9L310.0 141.3L311.7 142.8L313.4 144.3L315.1 145.8L316.8 147.3L318.4 148.8L320.0 150.4L321.6 151.9L323.1 153.5L324.6 155.1L326.1 156.7L327.5 158.3L328.9 160.0L330.3 161.7L331.7 163.3L333.0 165.0L334.3 166.8L335.5 168.5L336.7 170.3L337.9 172.1L339.1 173.9L340.2 175.7L341.3 177.6L342.3 179.5L343.4 181.4L344.4 183.3L345.3 185.3L346.3 187.3L347.2 189.3L348.0 191.3L348.9 193.4L349.7 195.5L350.4 197.7L351.2 199.9L351.9 202.1L352.6 204.4L353.2 206.7L353.8 209.0L354.4 211.4L355.0 213.9L355.5 216.4L356.0 219.0L356.5 221.6L356.9 224.4L357.3 227.2L357.6 230.0L358.0 233.0L358.3 236.1L358.5 239.3L358.8 242.7L359.0 246.3L359.2 250.0L359.3 254.1L359.4 258.5L359.5 263.5L359.5 269.5L359.6 280.0L359.6 280.0L384.0 280.0"/>
  <path class="s3" d="M54.0 89.2L58.4 90.3L62.7 91.3L67.0 92.4L71.3 93.4L75.6 94.5L79.8 95.6L84.0 96.7L88.2 97.8L92.3 98.9L96.4 100.0L100.4 101.1L104.5 102.2L108.5 103.3L112.5 104.5L116.4 105.6L120.3 106.8L124.2 107.9L128.0 109.1L131.8 110.2L135.6 111.4L139.4 112.6L143.1 113.8L146.8 115.0L150.4 116.2L154.0 117.4L157.6 118.6L161.2 119.8L164.7 121.0L168.2 122.3L171.7 123.5L175.1 124.7L178.5 126.0L181.9 127.2L185.2 128.5L188.5 129.7L191.8 131.0L195.0 132.3L198.2 133.6L201.4 134.8L204.6 136.1L207.7 137.4L210.8 138.7L213.8 140.0L216.8 141.3L219.8 142.6L222.8 144.0L225.7 145.3L228.6 146.6L231.5 147.9L234.3 149.3L237.1 150.6L239.9 152.0L242.6 153.3L245.3 154.7L248.0 156.0L250.6 157.4L253.2 158.8L255.8 160.1L258.3 161.5L260.9 162.9L263.3 164.3L265.8 165.7L268.2 167.0L270.6 168.4L273.0 169.8L275.3 171.2L277.6 172.6L279.8 174.1L282.1 175.5L284.3 176.9L286.4 178.3L288.6 179.7L290.7 181.1L292.7 182.6L294.8 184.0L296.8 185.4L298.8 186.9L300.7 188.3L302.6 189.8L304.5 191.2L306.4 192.7L308.2 194.1L310.0 195.6L311.7 197.0L313.4 198.5L315.1 200.0L316.8 201.4L318.4 202.9L320.0 204.4L321.6 205.8L323.1 207.3L324.6 208.8L326.1 210.3L327.5 211.8L328.9 213.2L330.3 214.7L331.7 216.2L333.0 217.7L334.3 219.2L335.5 220.7L336.7 222.2L337.9 223.7L339.1 225.2L340.2 226.7L341.3 228.2L342.3 229.7L343.4 231.2L344.4 232.7L345.3 234.2L346.3 235.7L347.2 237.3L348.0 238.8L348.9 240.3L349.7 241.8L350.4 243.3L351.2 244.8L351.9 246.4L352.6 247.9L353.2 249.4L353.8 250.9L354.4 252.5L355.0 254.0L355.5 255.5L356.0 257.0L356.5 258.6L356.9 260.1L357.3 261.6L357.6 263.2L358.0 264.7L358.3 266.2L358.5 267.7L358.8 269.3L359.0 270.8L359.2 272.3L359.3 273.9L359.4 275.4L359.5 276.9L359.5 278.5L359.6 280.0L359.6 280.0L384.0 280.0"/>
  <text class="t2" x="115.1" y="30"></text>
  <text x="335.2" y="68.44" text-anchor="end">2D</text>
  <text x="304.6" y="157" text-anchor="end">3D</text>
  <text x="190.9" y="166.8" text-anchor="middle">mean field</text>
  <path class="grid" d="M452.0 280.0L646.0 280.0"/>
  <text class="t2" x="444" y="284" text-anchor="end">0.01</text>
  <path class="grid" d="M452.0 157.0L646.0 157.0"/>
  <text class="t2" x="444" y="161" text-anchor="end">0.1</text>
  <path class="grid" d="M452.0 34.0L646.0 34.0"/>
  <text class="t2" x="444" y="38" text-anchor="end">1</text>
  <path class="grid" d="M452.0 34.0L452.0 280.0"/>
  <text class="t2" x="452" y="298" text-anchor="middle">10⁻⁴</text>
  <path class="grid" d="M516.7 34.0L516.7 280.0"/>
  <text class="t2" x="516.7" y="298" text-anchor="middle">10⁻³</text>
  <path class="grid" d="M581.3 34.0L581.3 280.0"/>
  <text class="t2" x="581.3" y="298" text-anchor="middle">0.01</text>
  <path class="grid" d="M646.0 34.0L646.0 280.0"/>
  <text class="t2" x="646" y="298" text-anchor="middle">0.1</text>
  <path class="axis" d="M452 34V280H646"/>
  <text class="t2" x="549" y="318" text-anchor="middle">1 − T / T<tspan dy="4" font-size="11">c</tspan></text>
  <text class="t2" x="418" y="24">Magnetization</text>
  <path class="s1" d="M452.0 84.8L455.3 84.0L458.6 83.2L461.9 82.4L465.2 81.6L468.4 80.9L471.7 80.1L475.0 79.3L478.3 78.5L481.6 77.7L484.9 77.0L488.2 76.2L491.5 75.4L494.7 74.6L498.0 73.8L501.3 73.1L504.6 72.3L507.9 71.5L511.2 70.7L514.5 69.9L517.8 69.1L521.1 68.4L524.3 67.6L527.6 66.8L530.9 66.0L534.2 65.3L537.5 64.5L540.8 63.7L544.1 62.9L547.4 62.1L550.6 61.4L553.9 60.6L557.2 59.8L560.5 59.0L563.8 58.3L567.1 57.5L570.4 56.7L573.7 55.9L576.9 55.2L580.2 54.4L583.5 53.6L586.8 52.9L590.1 52.1L593.4 51.3L596.7 50.6L600.0 49.8L603.3 49.1L606.5 48.3L609.8 47.6L613.1 46.8L616.4 46.1L619.7 45.4L623.0 44.7L626.3 43.9L629.6 43.2L632.8 42.5L636.1 41.8L639.4 41.2L642.7 40.5L646.0 39.9"/>
  <path class="s2" d="M452.0 166.9L455.3 164.8L458.6 162.8L461.9 160.8L465.2 158.7L468.4 156.7L471.7 154.6L475.0 152.6L478.3 150.6L481.6 148.5L484.9 146.5L488.2 144.5L491.5 142.4L494.7 140.4L498.0 138.4L501.3 136.3L504.6 134.3L507.9 132.3L511.2 130.3L514.5 128.2L517.8 126.2L521.1 124.2L524.3 122.2L527.6 120.2L530.9 118.1L534.2 116.1L537.5 114.1L540.8 112.1L544.1 110.1L547.4 108.1L550.6 106.1L553.9 104.1L557.2 102.1L560.5 100.1L563.8 98.1L567.1 96.1L570.4 94.1L573.7 92.1L576.9 90.2L580.2 88.2L583.5 86.2L586.8 84.3L590.1 82.3L593.4 80.4L596.7 78.4L600.0 76.5L603.3 74.6L606.5 72.7L609.8 70.8L613.1 68.9L616.4 67.0L619.7 65.2L623.0 63.3L626.3 61.5L629.6 59.7L632.8 57.9L636.1 56.2L639.4 54.4L642.7 52.7L646.0 51.1"/>
  <path class="s3" d="M452.0 250.7L455.3 247.5L458.6 244.4L461.9 241.3L465.2 238.2L468.4 235.0L471.7 231.9L475.0 228.8L478.3 225.6L481.6 222.5L484.9 219.4L488.2 216.3L491.5 213.1L494.7 210.0L498.0 206.9L501.3 203.8L504.6 200.6L507.9 197.5L511.2 194.4L514.5 191.3L517.8 188.1L521.1 185.0L524.3 181.9L527.6 178.8L530.9 175.6L534.2 172.5L537.5 169.4L540.8 166.3L544.1 163.2L547.4 160.0L550.6 156.9L553.9 153.8L557.2 150.7L560.5 147.6L563.8 144.4L567.1 141.3L570.4 138.2L573.7 135.1L576.9 132.0L580.2 128.9L583.5 125.8L586.8 122.7L590.1 119.6L593.4 116.5L596.7 113.4L600.0 110.4L603.3 107.3L606.5 104.2L609.8 101.2L613.1 98.1L616.4 95.1L619.7 92.0L623.0 89.0L626.3 86.0L629.6 83.0L632.8 80.0L636.1 77.1L639.4 74.2L642.7 71.3L646.0 68.4"/>
  <text x="482.9" y="58.34">1/8</text>
  <text x="490.9" y="133" text-anchor="end">0.326</text>
  <text x="502.3" y="221.3">1/2</text>
</svg>
<figcaption>Spontaneous magnetization near $T_c$: mean field (solved numerically), the 3D simple-cubic Ising model (the Talapov–Blöte fit to Monte Carlo data) and the 2D square lattice (Yang’s exact result). Fewer dimensions mean stronger fluctuations, a smaller $\beta$ and a more abrupt fall. Right: on logarithmic axes each curve becomes a line of slope $\beta$.</figcaption>
</figure>

### Values for the main universality classes

| Class | $\alpha$ | $\beta$ | $\gamma$ | $\delta$ | $\nu$ | $\eta$ |
|---|---|---|---|---|---|---|
| Mean field ($d \geq 4$) | 0 (jump) | 1/2 | 1 | 3 | 1/2 | 0 |
| 2D Ising (exact) | 0 (log) | 1/8 | 7/4 | 15 | 1 | 1/4 |
| 3D Ising | 0.11009 | 0.32642 | 1.23708 | 4.78984 | 0.62997 | 0.03630 |
| 3D XY, $n = 2$ | −0.0153 | 0.3487 | 1.3179 | 4.779 | 0.6718 | 0.0382 |

The 3D values come from the **conformal bootstrap**. For 3D Ising they follow from the scaling dimensions $\Delta_\sigma = 0.518148806(24)$ and $\Delta_\epsilon = 1.41262528(29)$ (Chang *et al.*, 2025), via $\nu = 1/(3 - \Delta_\epsilon)$ and $\eta = 2\Delta_\sigma - 1$. The 3D XY values are from Chester *et al.* (2019), and agree with the best Monte Carlo simulations.

**The λ-point puzzle.** The superfluid transition of $^4$He is the best experimental realization of the 3D XY class. A 1992 microgravity measurement aboard the Space Shuttle (Lipa *et al.*, reanalysed in 2003) found $\alpha = -0.0127(3)$. Bootstrap and Monte Carlo agree on $\alpha \approx -0.0153$. The resulting roughly 8σ discrepancy between theory and experiment remains unresolved.

### Scaling relations

The six static exponents are not independent. The **scaling hypothesis** below implies that only two are, subject to these relations:

| Relation | Name |
|---|---|
| $\alpha + 2\beta + \gamma = 2$ | Rushbrooke |
| $\gamma = \beta(\delta - 1)$ | Widom |
| $\gamma = \nu(2 - \eta)$ | Fisher |
| $d\nu = 2 - \alpha$ | Josephson (hyperscaling) |

Hyperscaling, the only relation involving $d$, fails above the upper critical dimension, where mean-field exponents hold for every $d$.

### Universality

Critical exponents do not depend on microscopic details. They depend only on:

1. the spatial dimension $d$;
2. the symmetry of the order parameter, for example the number of components $n$ of an $O(n)$ vector;
3. whether the interactions are short- or long-range.

| Universality class | Order parameter | Physical realizations |
|---|---|---|
| Ising, $n = 1$ | Scalar, $\mathbb{Z}_2$ | Uniaxial magnets, liquid–gas critical points, binary-liquid demixing |
| XY, $n = 2$ | Planar vector, $O(2)$ | Superfluid $^4$He, easy-plane magnets, (with caveats) superconductors |
| Heisenberg, $n = 3$ | 3-vector, $O(3)$ | Isotropic ferromagnets such as EuO and Ni |
| Percolation | Connectivity (geometric) | Conductor–insulator networks, porous media, epidemic thresholds |
| Directed percolation | Absorbing-state density | Non-equilibrium absorbing-state transitions, turbulent spots in liquid crystals |

That a boiling fluid near its critical point has the same exponents as a uniaxial magnet is the central empirical fact that the renormalization group explains.

### Low-dimensional systems

The **Mermin–Wagner theorem** (1966) states that a continuous symmetry cannot be spontaneously broken at $T > 0$ in $d \leq 2$ with short-range interactions: long-wavelength Goldstone fluctuations destroy long-range order. Discrete symmetries can still break in 2D, as the 2D Ising model shows. The **lower critical dimension** is therefore 1 for discrete symmetries and 2 for continuous ones.

The 2D XY model nevertheless has a transition. The **Berezinskii–Kosterlitz–Thouless** transition separates a low-temperature phase with algebraic ("quasi-long-range") order, in which vortex–antivortex pairs are bound, from a high-temperature phase with free vortices. It has three distinctive features:

- the correlation length diverges as $\xi \sim \exp\left(b/\sqrt{T - T_{\text{BKT}}}\right)$;
- the free energy has an essential singularity;
- the superfluid stiffness jumps universally, $\rho_s(T_{\text{BKT}}^-) = 2 m^2 k_B T_{\text{BKT}} / (\pi \hbar^2)$ (Nelson–Kosterlitz).

The BKT transition has been observed in helium films, Josephson-junction arrays and 2D atomic gases. It was recognized by the 2016 Nobel Prize (Kosterlitz, Thouless and Haldane).

## The renormalization group

### Kadanoff's scaling picture

Near $T_c$ the only relevant length is $\xi$. Kadanoff (1966) argued that grouping spins into blocks of size $b$ produces a similar model with a rescaled reduced temperature $t' = b^{y_t} t$ and field $h' = b^{y_h} h$. The singular part of the free energy per unit volume must therefore satisfy the **homogeneity relation**

$$f_s(t, h) = b^{-d} f_s\!\left(b^{y_t} t,\; b^{y_h} h\right) .$$

Choosing $b = \lvert t\rvert^{-1/y_t}$ gives $f_s = \lvert t\rvert^{d/y_t}\, \Phi\!\left(h / \lvert t\rvert^{y_h/y_t}\right)$. All exponents then follow from the two eigenvalues $y_t$ and $y_h$:

$$\nu = \frac{1}{y_t}, \quad \alpha = 2 - \frac{d}{y_t}, \quad \beta = \frac{d - y_h}{y_t}, \quad \gamma = \frac{2y_h - d}{y_t}, \quad \delta = \frac{y_h}{d - y_h}, \quad \eta = d + 2 - 2y_h .$$

These relations imply all four scaling laws above. Experimentally, the homogeneity relation shows up as **data collapse**: plotting $m / \lvert t\rvert^{\beta}$ against $h / \lvert t\rvert^{\beta\delta}$ puts measurements at different temperatures onto a single curve on each side of $T_c$.

### Wilson's renormalization group

Wilson (1971) turned Kadanoff's picture into a calculational method. One RG step maps the set of couplings $K = (K_1, K_2, \dots)$ of a Hamiltonian to new couplings $K' = R_b(K)$:

1. **Coarse-grain**: integrate out the shortest-wavelength modes, $\Lambda/b \leq k \leq \Lambda$. This is like viewing the lattice through slightly blurred glasses.
2. **Rescale** lengths by $x \to x/b$, so that the cutoff returns to $\Lambda$.
3. **Renormalize** the fields to restore the size of the gradient term.

Under repeated steps the couplings flow. The correlation length shrinks, $\xi' = \xi / b$, so a **fixed point** $K^\ast = R_b(K^\ast)$ has $\xi = 0$ or $\xi = \infty$. Critical points correspond to the second case. Linearizing the flow about $K^\ast$ gives scaling eigenvalues $y_i$. The corresponding scaling fields fall into three classes:

| Eigenvalue | Classification | Meaning |
|---|---|---|
| $y_i > 0$ | Relevant | Grows under RG; must be tuned to zero to reach the critical point (e.g. $t$, $h$) |
| $y_i < 0$ | Irrelevant | Shrinks; produces only corrections to scaling. This is why microscopic details do not matter |
| $y_i = 0$ | Marginal | Gives logarithmic corrections (e.g. $\phi^4$ at $d = 4$) |

Universality follows directly. All Hamiltonians in the basin of attraction of the same fixed point share its relevant eigenvalues, and hence its exponents.

### The epsilon expansion {#the-varepsilon-expansion}

For the $O(n)$ Landau–Ginzburg–Wilson action

$$S[\boldsymbol\phi] = \int d^d x \left[\frac12 (\nabla\boldsymbol\phi)^2 + \frac{r}{2}\boldsymbol\phi^2 + \frac{u}{4!}(\boldsymbol\phi^2)^2\right],$$

a momentum-shell RG in $d = 4 - \varepsilon$ gives, at one loop and in units where the cutoff is 1 and $u$ has absorbed a geometric factor,

$$\frac{dr}{d\ell} = 2r + \frac{n+2}{6}\,\frac{u}{1+r}, \qquad \frac{du}{d\ell} = \varepsilon u - \frac{n+8}{6}\,\frac{u^2}{(1+r)^2} .$$

There are two fixed points:

- the **Gaussian** fixed point $(r^\ast, u^\ast) = (0, 0)$, stable for $d > 4$;
- the **Wilson–Fisher** fixed point $u^\ast = 6\varepsilon/(n+8)$, $r^\ast = -\tfrac{n+2}{2(n+8)}\varepsilon$, stable for $d < 4$.

<figure class="fig">
<svg viewBox="0 0 720 390" role="img" aria-label="Renormalization-group flow in the plane of mass parameter r and quartic coupling u, with Gaussian and Wilson-Fisher fixed points and the critical line between them">
  <defs><marker id="rg-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="f1" d="M0 0L10 5L0 10z"/></marker></defs>
  <defs><marker id="rg-crit" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="f2" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="t2" x="46" y="334" text-anchor="end">0</text>
  <text class="t2" x="46" y="220.2" text-anchor="end">0.5</text>
  <text class="t2" x="46" y="106.3" text-anchor="end">1</text>
  <text class="t2" x="54" y="348" text-anchor="middle">−1</text>
  <text class="t2" x="230.7" y="348" text-anchor="middle">−0.5</text>
  <text class="t2" x="407.3" y="348" text-anchor="middle">0</text>
  <text class="t2" x="584" y="348" text-anchor="middle">0.5</text>
  <path class="axis" d="M54 34V330H690"/>
  <text class="t2" x="372" y="368" text-anchor="middle">Mass parameter r (temperature)</text>
  <text class="t2" x="20" y="24">Coupling u</text>
  <path class="s1" d="M398.0 318.6L394.6 315.0L390.9 311.5L387.1 308.1L383.1 304.9L379.0 302.0L374.8 299.2L370.4 296.6L366.0 294.1L361.3 291.8L356.6 289.5L351.9 287.5L347.1 285.5L342.4 283.7L337.6 282.0L332.5 280.3L327.4 278.7L322.3 277.2L317.4 275.8L312.1 274.4L307.1 273.1L301.8 271.8L296.7 270.7L291.5 269.5L285.9 268.4L280.8 267.3L275.4 266.3L269.8 265.3L264.8 264.4L259.5 263.5L254.1 262.6L248.4 261.7L242.5 260.8L237.4 260.0L232.1 259.3L226.7 258.5L221.0 257.8L215.2 257.0L209.2 256.2L204.2 255.6L199.1 255.0L193.8 254.4L188.4 253.8L182.9 253.2L177.2 252.6" marker-end="url(#rg-arrow)"/>
  <path class="s1" d="M177.2 252.6L171.3 252.0L165.3 251.4L159.1 250.8L152.7 250.2L146.2 249.6L141.2 249.1L136.1 248.7L130.9 248.2L125.5 247.8L120.1 247.3L114.5 246.9L108.9 246.4L103.1 245.9L97.2 245.5L91.1 245.0L85.0 244.6L78.7 244.2L72.3 243.7L65.7 243.3L59.1 242.8"/>
  <path class="s1" d="M400.9 318.6L399.5 313.8L399.0 308.8L399.6 303.7L401.4 299.0L404.1 294.8L407.5 291.1L411.4 287.7L415.6 284.9L420.1 282.3L424.6 280.0L429.2 278.0L434.1 276.1L439.1 274.3L444.3 272.6L449.6 271.0L454.8 269.5L459.8 268.2L465.3 266.9L470.5 265.7L476.0 264.5L481.1 263.5L486.6 262.4L492.3 261.4L497.5 260.5L502.9 259.6L508.5 258.7L514.5 257.8L519.6 257.0L525.0 256.2L530.6 255.5L536.4 254.7L542.4 254.0L547.4 253.4L552.5 252.7L557.8 252.1L563.3 251.5L568.9 250.9L574.7 250.3L580.6 249.7" marker-end="url(#rg-arrow)"/>
  <path class="s1" d="M580.6 249.7L586.8 249.1L593.1 248.5L599.6 247.9L604.6 247.5L609.8 247.0L615.0 246.5L620.4 246.1L625.9 245.6L631.5 245.2L637.2 244.8L643.1 244.3L649.0 243.9L655.2 243.4L661.4 243.0L667.8 242.5L674.4 242.1L681.0 241.6L687.9 241.2"/>
  <path class="s1" d="M487.8 318.6L493.3 318.3L498.5 318.0L503.9 317.7L509.7 317.3L514.9 317.1L520.4 316.8L526.1 316.5L532.1 316.2L537.3 315.9L542.8 315.7L548.4 315.4L554.3 315.1L560.5 314.9L565.6 314.6L570.8 314.4" marker-end="url(#rg-arrow)"/>
  <path class="s1" d="M570.8 314.4L576.2 314.2L581.8 314.0L587.6 313.7L593.6 313.5L599.7 313.3L606.1 313.0L612.6 312.8L617.7 312.6L622.8 312.4L628.1 312.2L633.6 312.0L639.1 311.8L644.8 311.7L650.6 311.5L656.6 311.3L662.7 311.1L669.0 310.9L675.4 310.7L681.9 310.5L688.6 310.3"/>
  <path class="s1" d="M311.1 318.6L305.9 318.3L300.4 318.0L294.6 317.7L289.4 317.4L283.9 317.1L278.2 316.9L272.2 316.6L266.9 316.3L261.5 316.1L255.9 315.8L250.0 315.6L243.9 315.3L238.9 315.1L233.7 314.9L228.4 314.6L222.8 314.4L217.1 314.2L211.3 314.0L205.2 313.7" marker-end="url(#rg-arrow)"/>
  <path class="s1" d="M205.2 313.7L199.0 313.5L192.5 313.3L185.9 313.0L180.8 312.8L175.5 312.7L170.2 312.5L164.7 312.3L159.1 312.1L153.3 311.9L147.5 311.7L141.4 311.5L135.3 311.3L129.0 311.1L122.6 310.9L116.0 310.7L109.2 310.5L102.3 310.3L95.3 310.1L88.0 309.9L80.7 309.7L75.6 309.6L70.5 309.4L65.3 309.3L60.1 309.1L54.8 309.0"/>
  <path class="s1" d="M293.4 40.8L294.7 45.9L296.2 51.7L297.7 57.1L299.0 62.1L300.5 67.7L301.9 72.8L303.2 77.7L304.6 82.8L306.1 88.2L307.4 93.2L308.8 98.3L310.2 103.4L311.5 108.5L312.8 113.6L314.1 118.5L315.3 123.5L316.5 128.5L317.6 133.5L318.5 138.4L319.2 143.4L319.5 148.4L319.1 153.4L317.4 158.2L314.2 162.1L309.9 164.8L305.1 166.5L300.2 167.8L295.2 168.8L290.0 169.6L285.1 170.2L279.8 170.7L274.7 171.1L269.5 171.5L264.2 171.8L259.0 172.1L254.0 172.3L248.5 172.6L243.3 172.8L237.8 173.0L232.5 173.2L227.0 173.3L221.9 173.5L216.6 173.6L211.0 173.7L205.2 173.9L200.0 174.0L194.5 174.1L188.8 174.2L182.9 174.3" marker-end="url(#rg-arrow)"/>
  <path class="s1" d="M182.9 174.3L177.8 174.3L172.5 174.4L167.1 174.5L161.4 174.6L155.6 174.6L149.5 174.7L143.3 174.8L138.1 174.8L132.8 174.9L127.4 175.0L121.8 175.0L116.1 175.1L110.2 175.1L104.2 175.2L97.9 175.2L91.6 175.3L85.0 175.3L80.0 175.3L74.8 175.4L69.6 175.4L64.3 175.4L58.8 175.5"/>
  <path class="s1" d="M296.2 40.8L297.6 45.9L299.0 50.7L300.5 56.2L302.0 61.3L303.4 66.1L305.0 71.4L306.4 76.3L308.0 81.6L309.5 86.5L311.1 91.6L312.8 96.8L314.3 101.6L316.0 106.4L317.6 111.3L319.3 116.1L321.1 121.0L322.9 125.8L324.8 130.6L326.8 135.3L329.0 140.0L331.4 144.5L334.0 148.9L337.0 153.0L340.4 156.6L344.3 159.8L348.7 162.4L353.3 164.4L358.1 166.0L363.1 167.2L368.1 168.2L373.3 169.0L378.5 169.7L383.7 170.3L389.1 170.7L394.1 171.1L399.2 171.5L404.2 171.8L409.6 172.1L414.8 172.3L420.3 172.6L425.7 172.8L430.7 172.9L435.9 173.1L441.5 173.3L446.6 173.4L451.9 173.6L457.5 173.7L462.5 173.8L467.7 173.9L473.2 174.0L478.8 174.1L484.7 174.2L489.7 174.3L495.0 174.4L500.4 174.5L506.0 174.5L511.7 174.6L517.7 174.7L523.9 174.7L529.0 174.8" marker-end="url(#rg-arrow)"/>
  <path class="s1" d="M529.0 174.8L534.2 174.9L539.6 174.9L545.1 175.0L550.7 175.0L556.5 175.1L562.5 175.1L568.6 175.2L574.9 175.2L581.4 175.3L588.0 175.3L593.1 175.4L598.3 175.4L603.6 175.4L609.0 175.5L614.5 175.5L620.1 175.5L625.9 175.6L631.7 175.6L637.7 175.6L643.8 175.6L650.0 175.7L656.3 175.7L662.8 175.7L669.4 175.8L676.1 175.8L683.0 175.8L690.0 175.9"/>
  <path class="s1" d="M277.1 40.8L278.0 45.9L279.0 51.7L279.8 57.1L280.6 62.1L281.3 67.7L281.9 72.8L282.4 78.3L282.8 83.5L283.1 88.8L283.2 94.2L283.0 99.2L282.6 104.3L281.8 109.3L280.7 114.3L279.0 119.1L276.7 123.8L273.9 128.0L270.6 131.8L266.7 135.3L262.5 138.2L258.1 140.8L253.6 142.9L248.6 144.9L243.5 146.7L238.6 148.2" marker-end="url(#rg-arrow)"/>
  <path class="s1" d="M238.6 148.2L233.2 149.6L228.0 150.8L223.1 151.8L217.9 152.7L212.4 153.7L207.3 154.5L201.9 155.2L196.2 155.9L191.2 156.5L185.9 157.1L180.4 157.7L174.7 158.2L168.7 158.8L163.5 159.2L158.1 159.6L152.6 160.0L146.8 160.4L140.9 160.8L134.7 161.2L129.6 161.5L124.4 161.8L119.0 162.1L113.5 162.4L107.9 162.7L102.0 162.9L96.0 163.2L89.9 163.5L83.6 163.7L77.1 164.0L70.4 164.2L65.3 164.4L60.1 164.6L54.7 164.8"/>
  <path class="s1" d="M312.4 40.8L314.3 45.9L316.1 50.7L318.3 56.2L320.4 61.3L322.4 66.1L324.7 71.4L327.0 76.3L329.3 80.9L331.8 85.9L334.3 90.5L337.1 95.3L339.9 99.7L342.7 103.8L345.9 108.1L349.1 112.1L352.7 116.1L356.3 119.8L360.1 123.2L364.0 126.4L368.1 129.3L372.4 132.1L376.8 134.6L381.5 137.0L386.4 139.2L391.1 141.1L396.1 142.9L401.3 144.6L406.3 146.1L411.5 147.4L417.0 148.7L422.1 149.8L427.4 150.9L433.1 151.9L438.2 152.7" marker-end="url(#rg-arrow)"/>
  <path class="s1" d="M438.2 152.7L443.5 153.6L449.1 154.3L454.1 155.0L459.3 155.6L464.6 156.2L470.2 156.8L476.0 157.4L481.0 157.9L486.1 158.3L491.4 158.8L496.9 159.2L502.5 159.6L508.4 160.0L514.4 160.4L520.6 160.8L525.7 161.1L531.0 161.4L536.3 161.7L541.9 162.0L547.5 162.3L553.3 162.6L559.3 162.9L565.4 163.1L571.7 163.4L578.2 163.7L584.8 163.9L589.9 164.1L595.0 164.3L600.3 164.5L605.7 164.6L611.2 164.8L616.8 165.0L622.5 165.2L628.3 165.3L634.3 165.5L640.3 165.7L646.5 165.8L652.8 166.0L659.2 166.1L665.8 166.3L672.4 166.4L679.2 166.6L686.2 166.7"/>
  <path class="s1" d="M365.4 40.8L368.8 45.9L372.1 50.7L375.5 55.3L378.9 59.6L382.3 63.8L385.7 67.7L389.2 71.4L393.4 75.6L397.7 79.7L402.1 83.5L406.5 87.1L411.1 90.5L415.7 93.7L420.5 96.8L425.4 99.7L430.4 102.5L435.5 105.2L440.8 107.7L446.2 110.1L450.9 112.1L455.6 113.9L460.5 115.7L465.5 117.4L470.7 119.1L476.0 120.7L481.4 122.3" marker-end="url(#rg-arrow)"/>
  <path class="s1" d="M481.4 122.3L487.0 123.8L492.7 125.2L498.6 126.7L504.7 128.0L509.7 129.1L514.8 130.1L520.0 131.1L525.4 132.1L530.9 133.0L536.5 133.9L542.2 134.8L548.1 135.7L554.1 136.6L560.3 137.4L566.6 138.2L573.1 139.0L578.1 139.6L583.2 140.2L588.3 140.8L593.6 141.3L598.9 141.9L604.4 142.4L609.9 142.9L615.6 143.4L621.3 144.0L627.2 144.5L633.2 144.9L639.3 145.4L645.5 145.9L651.9 146.4L658.3 146.8L664.9 147.3L671.6 147.7L678.4 148.2L685.4 148.6"/>
  <path class="s1" d="M224.1 40.8L223.5 45.9L222.7 51.7L221.6 57.1L220.3 62.1L218.6 67.7L216.7 72.8L214.5 77.7L212.0 82.2L209.3 86.5L205.9 91.0L202.2 95.3L198.1 99.2L194.2 102.5L190.1 105.6L185.6 108.5L180.9 111.3L175.8 113.9" marker-end="url(#rg-arrow)"/>
  <path class="s1" d="M175.8 113.9L171.3 116.1L166.5 118.1L161.4 120.1L156.1 122.0L150.6 123.8L145.7 125.2L140.7 126.7L135.5 128.0L130.0 129.3L124.4 130.6L118.5 131.8L112.5 133.0L107.4 133.9L102.3 134.8L96.9 135.7L91.5 136.6L85.8 137.4L80.0 138.2L74.0 139.0L67.9 139.8L61.6 140.6L55.1 141.3"/>
  <path class="s2" d="M293.1 34.5L294.5 40.0L295.9 45.1L297.3 50.0L298.8 55.5L300.2 60.6L301.6 65.5L303.1 70.8L304.5 75.8L306.0 81.1L307.4 86.0L308.9 91.1L310.5 96.4L311.9 101.2" marker-end="url(#rg-crit)"/>
  <path class="s2" d="M311.9 101.2L313.4 106.1L314.8 111.0L316.3 115.8L317.8 120.8L319.3 125.6L320.8 130.4L322.4 135.3L324.0 140.2L325.5 145.1L327.1 150.0L328.7 154.8L330.3 159.6L331.9 164.3L333.5 169.1L335.2 173.8"/>
  <path class="s2" d="M407.2 329.9L404.3 325.8L401.5 321.7L398.7 317.5L396.1 313.3L393.5 308.9L391.0 304.5L388.5 300.1L386.1 295.6L383.7 291.2L381.4 286.6L379.1 282.0L376.9 277.4L374.7 272.8L372.5 268.2L370.4 263.6L368.3 258.9" marker-end="url(#rg-crit)"/>
  <path class="s2" d="M368.3 258.9L366.2 254.2L364.2 249.5L362.2 244.9L360.2 240.1L358.3 235.5L356.3 230.7L354.4 226.0L352.6 221.3L350.7 216.6L348.9 211.8L347.1 207.1L345.4 202.4L343.6 197.6L341.9 192.9L340.2 188.1L338.5 183.4L336.8 178.7"/>
  <circle class="f2" cx="407.3" cy="330.0" r="6"/>
  <circle class="f2" cx="336.7" cy="178.2" r="6"/>
  <text class="th" x="419.3" y="323">Gaussian</text>
  <text class="th" x="352.7" y="200.2">Wilson–Fisher</text>
  <text x="124.7" y="56.77" text-anchor="middle">ordered</text>
  <text x="626.4" y="56.77" text-anchor="middle">disordered</text>
</svg>
<figcaption>One-loop flow for the Ising case at $\varepsilon = 1$, from the equations above expanded to first order in $r$. Every starting point on the critical line (orange) runs into the Wilson–Fisher point, whatever its $u$: that is universality. A system slightly off the line approaches the fixed point, lingers, and is then swept away along the one relevant direction, to the disordered phase on the right or the ordered phase on the left.</figcaption>
</figure>

Linearizing about Wilson–Fisher gives

$$\nu = \frac12 + \frac{n+2}{4(n+8)}\,\varepsilon + O(\varepsilon^2), \qquad \eta = \frac{n+2}{2(n+8)^2}\,\varepsilon^2 + O(\varepsilon^3) .$$

For the Ising case ($n = 1$) these are $\nu = \tfrac12 + \tfrac{\varepsilon}{12}$ and $\eta = \tfrac{\varepsilon^2}{54}$. The series is asymptotic. Resummed expansions to five and six loops, combined with the fixed-dimension $d = 3$ perturbation series, agree with the bootstrap values to about three significant figures. The **functional renormalization group** (the Wetterich equation) is a non-perturbative alternative widely used for systems without a small parameter. The RG in quantum field theory is covered on the [Renormalization](../renormalization.html) page.

### Conformal field theory and the bootstrap

At a critical point, scale invariance together with locality and rotation invariance generally enhances to **conformal invariance**. In 2D the conformal algebra is infinite-dimensional. Its central extension is the Virasoro algebra

$$[L_m, L_n] = (m - n) L_{m+n} + \frac{c}{12}\, m(m^2 - 1)\, \delta_{m+n,0} .$$

The unitary **minimal models** have central charge $c = 1 - \frac{6}{m(m+1)}$, $m = 3, 4, \dots$ Their operator content is finite and exactly solvable.

| 2D critical point | Central charge $c$ | Notes |
|---|---|---|
| Ising | 1/2 | $m = 3$; $\Delta_\sigma = 1/8$ and $\Delta_\epsilon = 1$ give $\eta = 1/4$ and $\nu = 1$ |
| Tricritical Ising | 7/10 | $m = 4$ |
| 3-state Potts | 4/5 | $m = 5$ (non-diagonal modular invariant) |
| XY (BKT line), free boson | 1 | Continuously varying exponents |

In higher dimensions the conformal algebra is finite, but the **conformal bootstrap** still constrains critical points strongly. Crossing symmetry of four-point functions, combined with unitarity, carves out allowed regions of scaling dimensions and OPE coefficients. Numerical bootstrap studies using semidefinite programming (the SDPB solver) have produced the most precise 3D Ising and $O(n)$ exponents known, quoted in the table above. The central charge also controls entanglement: for a 1D critical chain, a block of length $\ell$ has entanglement entropy $S = \frac{c}{3}\ln(\ell/a)$ (Calabrese–Cardy).

## Exactly solved models

### 1D Ising model and the transfer matrix

For $H = -J\sum_i s_i s_{i+1} - h\sum_i s_i$ with periodic boundary conditions, $Z = \mathrm{Tr}\, T^N$ with the transfer matrix

$$T = \begin{pmatrix} e^{\beta(J + h)} & e^{-\beta J} \\ e^{-\beta J} & e^{\beta(J - h)} \end{pmatrix}, \qquad \lambda_\pm = e^{\beta J}\cosh\beta h \pm \sqrt{e^{2\beta J}\sinh^2\beta h + e^{-2\beta J}} .$$

In the thermodynamic limit $f = -k_B T \ln \lambda_+$, which is analytic for all $T > 0$, so there is no transition. The correlation length at $h = 0$ is $\xi^{-1} = \ln(\lambda_+ / \lambda_-) = \ln\coth\beta J$, which diverges only as $T \to 0$. The same technique maps any $d$-dimensional classical model to a $(d-1)$-dimensional quantum problem.

### 2D Ising model (Onsager)

Onsager (1944) diagonalized the transfer matrix of the square-lattice Ising model. The critical point is fixed by Kramers–Wannier duality:

$$\sinh\left(\frac{2J}{k_B T_c}\right) = 1 \quad\Longrightarrow\quad \frac{k_B T_c}{J} = \frac{2}{\ln\left(1 + \sqrt 2\right)} \approx 2.269 .$$

The free energy per site is

$$-\beta f = \ln\left(2\cosh 2\beta J\right) + \frac{1}{2\pi}\int_0^\pi d\theta\, \ln\left[\frac{1 + \sqrt{1 - \kappa^2 \sin^2\theta}}{2}\right], \qquad \kappa = \frac{2\sinh 2\beta J}{\cosh^2 2\beta J},$$

and the spontaneous magnetization, announced by Onsager and first derived by Yang (1952), is

$$m = \left[1 - \sinh^{-4}(2\beta J)\right]^{1/8} \qquad (T < T_c) .$$

The specific heat diverges logarithmically ($\alpha = 0$) and $\beta = 1/8$. Both disagree sharply with mean-field theory. Historically, this was the first proof that mean-field exponents can be wrong. The 3D Ising model has no known exact solution.

### Bethe ansatz

The spin-½ Heisenberg chain $H = J\sum_i \mathbf{S}_i \cdot \mathbf{S}_{i+1}$ is solved by Bethe's ansatz (1931). Eigenstates with $M$ flipped spins are superpositions of plane waves with quasi-momenta $k_j$, fixed on a ring of $N$ sites by the **Bethe equations**

$$N k_j = 2\pi I_j + \sum_{l \neq j} \theta_{jl}, \qquad 2\cot\frac{\theta_{jl}}{2} = \cot\frac{k_j}{2} - \cot\frac{k_l}{2},$$

with integer or half-integer quantum numbers $I_j$. For the antiferromagnet ($J > 0$), Hulthén (1938) obtained the ground-state energy per site

$$\frac{E_0}{N} = J\left(\frac14 - \ln 2\right) \approx -0.4431\, J .$$

The elementary excitations are spin-½ **spinons**, not spin-1 magnons, as confirmed by neutron scattering on quasi-1D magnets such as KCuF₃. Integrable models of this kind do not thermalize to a Gibbs state. They relax instead to a **generalized Gibbs ensemble** (see [Quantum thermalization](#quantum-thermalization)), whose large-scale dynamics is described by *generalized hydrodynamics* (2016 onward).

## Fluctuations and linear response

### Equilibrium fluctuations

Second derivatives of the thermodynamic potentials are variances of the fluctuating quantities:

$$\langle (\Delta E)^2 \rangle = k_B T^2 C_V, \qquad \langle (\Delta N)^2 \rangle = k_B T \left(\frac{\partial N}{\partial \mu}\right)_{T,V} = \frac{\langle N \rangle^2 k_B T}{V}\,\kappa_T, \qquad \langle (\Delta M)^2 \rangle = k_B T\, \chi .$$

Response functions are therefore non-negative, which is thermodynamic stability. They diverge at a critical point exactly where fluctuations become macroscopic.

### Linear response and the fluctuation–dissipation theorem

Perturb a system by $H \to H - F(t)\, B$. To first order the response of an observable $A$ is

$$\delta\langle A(t) \rangle = \int_{-\infty}^{t} \chi_{AB}(t - t')\, F(t')\, dt', \qquad \chi_{AB}(t) = \frac{i}{\hbar}\,\theta(t)\,\langle [A(t), B(0)] \rangle_0 ,$$

which is the **Kubo formula**. Causality ($\chi(t) = 0$ for $t < 0$) makes $\chi(\omega)$ analytic in the upper half-plane and links its real and imaginary parts through the Kramers–Kronig relations.

The **fluctuation–dissipation theorem** (Callen and Welton, 1951) relates the dissipative part $\chi''(\omega)$ to the equilibrium fluctuation spectrum $S_{AA}(\omega) = \int dt\, e^{i\omega t}\langle A(t) A(0) \rangle$:

$$S_{AA}(\omega) = \frac{2\hbar}{1 - e^{-\beta\hbar\omega}}\, \chi''_{AA}(\omega) \;\xrightarrow{\;\hbar\omega \ll k_B T\;}\; \frac{2 k_B T}{\omega}\, \chi''_{AA}(\omega) .$$

The classical limit contains **Johnson–Nyquist noise**: the voltage noise of a resistor is $S_V = 4 k_B T R$ per unit bandwidth in the one-sided convention. The same relation underlies Einstein's analysis of Brownian motion.

### Transport coefficients: Green–Kubo and Einstein relations

Transport coefficients are time integrals of equilibrium current autocorrelation functions:

$$D = \frac{1}{3}\int_0^\infty \langle \mathbf{v}(t) \cdot \mathbf{v}(0) \rangle\, dt, \qquad \sigma = \frac{1}{3 V k_B T}\int_0^\infty \langle \mathbf{J}(t) \cdot \mathbf{J}(0) \rangle\, dt ,$$

where $\mathbf{J}$ is the total electric current. These are the classical DC limits; shear viscosity and thermal conductivity have analogous forms. Comparing diffusion with drift in a force field gives the **Einstein relation** $D = \mu_m k_B T$, where $\mu_m$ is the mobility (velocity per unit force). For a sphere in a viscous fluid, $\mu_m = 1/(6\pi\eta_s a)$, giving the Stokes–Einstein relation. **Onsager's reciprocal relations** state that the matrix of transport coefficients $L_{ij}$ coupling fluxes to thermodynamic forces is symmetric, $L_{ij} = L_{ji}$ (in the absence of magnetic fields). This follows from microscopic time-reversal symmetry.

## Non-equilibrium statistical mechanics

### Kinetic theory and the Boltzmann equation

For a dilute gas the one-particle distribution $f(\mathbf{r}, \mathbf{v}, t)$ obeys

$$\frac{\partial f}{\partial t} + \mathbf{v}\cdot\nabla_{\mathbf{r}} f + \frac{\mathbf{F}}{m}\cdot\nabla_{\mathbf{v}} f = \left(\frac{\partial f}{\partial t}\right)_{\text{coll}} .$$

The collision integral assumes **molecular chaos**: the velocities of colliding particles are uncorrelated before they collide. That assumption is where time asymmetry enters. From it Boltzmann's **H-theorem** follows:

$$H(t) = \int f \ln f \, d^3 v, \qquad \frac{dH}{dt} \leq 0,$$

with equality only for the Maxwell–Boltzmann distribution. In practice the collision term is often replaced by the **relaxation-time approximation**, $-(f - f_0)/\tau$. This yields the Drude conductivity $\sigma = n e^2 \tau / m$ and the kinetic-theory transport coefficients. The Chapman–Enskog expansion derives the Navier–Stokes equations from the Boltzmann equation. The quantum version for electrons and phonons is the basis of semiclassical transport theory.

### Langevin and Fokker–Planck descriptions

A mesoscopic degree of freedom coupled to a heat bath obeys a **Langevin equation**, with a friction term and a random force whose strength is fixed by fluctuation–dissipation:

$$m\ddot{x} = -\gamma \dot{x} - U'(x) + \xi(t), \qquad \langle \xi(t)\,\xi(t') \rangle = 2\gamma k_B T\, \delta(t - t') .$$

The probability density evolves by the equivalent **Fokker–Planck equation**. In the overdamped limit it reads

$$\partial_t P = \frac{1}{\gamma}\,\partial_x\!\left[U'(x)\, P\right] + D\, \partial_x^2 P, \qquad D = \frac{k_B T}{\gamma},$$

and its stationary solution is the Boltzmann distribution $P \propto e^{-\beta U}$. Escape over a barrier $\Delta U$ occurs at the **Kramers rate** $\propto e^{-\beta\Delta U}$. The same structure, applied to a field $\phi(\mathbf{r}, t)$ with $\partial_t\phi = -\Gamma\, \delta F/\delta\phi + \eta$, defines the Hohenberg–Halperin models of critical dynamics (model A for a non-conserved order parameter, model B for a conserved one).

### Stochastic thermodynamics and fluctuation theorems

In systems as small as a molecular motor or a trapped colloid, work and entropy production fluctuate from one run to the next. Exact fluctuation theorems govern those fluctuations arbitrarily far from equilibrium. The best known are Jarzynski's equality, $\langle e^{-\beta W}\rangle = e^{-\beta\Delta F}$, and Crooks's relation, $P_F(W)/P_R(-W) = e^{\beta(W - \Delta F)}$. They are treated with an interactive experiment, together with the thermodynamic uncertainty relation and Landauer's bound, under [stochastic thermodynamics](../thermodynamics-advanced.html#stochastic-thermodynamics).

### Active matter

**Active matter** consists of self-propelled units that consume energy locally: bacteria, bird flocks, cytoskeletal filaments, Janus colloids. Because detailed balance is broken at the microscopic scale, equilibrium theorems such as Mermin–Wagner need not apply.

The **Toner–Tu** hydrodynamic theory of flocking couples a density $\rho$ to a velocity field $\mathbf{v}$:

$$\partial_t \rho + \nabla\cdot(\rho\mathbf{v}) = 0, \qquad \partial_t\mathbf{v} + \lambda(\mathbf{v}\cdot\nabla)\mathbf{v} = \alpha\mathbf{v} - \beta\lvert\mathbf{v}\rvert^2\mathbf{v} - \nabla P(\rho) + \nu\nabla^2\mathbf{v} + \mathbf{f} .$$

It predicts true long-range orientational order in 2D, which is forbidden for equilibrium systems with a continuous symmetry.

**Motility-induced phase separation** (MIPS) occurs in self-propelled particles whose speed $v(\rho)$ falls with density. Particles slow down where they accumulate, which makes them accumulate further. Coarse-grained, the density obeys an effective diffusion equation that becomes unstable (negative effective diffusivity) when $d\ln v / d\ln\rho < -1$. The system then separates into dense and dilute phases without any attractive interaction (Cates and Tailleur).

## Quantum statistical mechanics out of equilibrium

### Quantum thermalization

An isolated quantum system evolves unitarily and remains in a pure state. How, then, does it come to look thermal? The answer is that small subsystems become entangled with the rest, which acts as their bath. The **eigenstate thermalization hypothesis** (ETH; Deutsch 1991, Srednicki 1994) says that for chaotic systems, matrix elements of local observables in the energy eigenbasis take the form

$$\langle E_n \vert \hat O \vert E_m \rangle = O(\bar E)\, \delta_{nm} + e^{-S(\bar E)/2} f_O(\bar E, \omega)\, R_{nm}, \qquad \bar E = \frac{E_n + E_m}{2}, \quad \omega = E_n - E_m ,$$

where $O(\bar E)$ is the microcanonical value, $S$ the thermodynamic entropy and $R_{nm}$ an erratic variable of unit variance. Each individual eigenstate then already looks thermal to local measurements. Systems that escape ETH include:

- **Integrable systems.** Extensively many conserved quantities $\hat Q_k$ constrain the dynamics, and the system relaxes to a **generalized Gibbs ensemble** $\hat\rho \propto \exp\left(-\sum_k \lambda_k \hat Q_k\right)$. Absence of thermalization in nearly integrable 1D Bose gases was seen in the "quantum Newton's cradle" experiment (2006), and a GGE was observed directly in 2015.
- **Many-body localization (MBL).** Strong disorder can produce emergent local integrals of motion (l-bits), area-law eigenstates and logarithmic entanglement growth. Whether MBL survives as a true phase in the thermodynamic limit remains unsettled as of 2026. Numerical work since 2019–2020 suggests that the critical disorder drifts upward with system size, and "avalanche" instabilities, seeded by rare thermal regions, are expected to destabilize MBL in $d > 1$. What experiments on trapped ions and cold atoms observe is at least long-lived, finite-size or prethermal localization.
- **Quantum many-body scars.** Special non-thermal eigenstates embedded in an otherwise thermal spectrum. They were discovered through persistent revivals in a 51-atom Rydberg-array quantum simulator (Bernien *et al.*, 2017).
- **Hilbert-space fragmentation.** Kinetic constraints, such as dipole conservation, split the Hilbert space into exponentially many disconnected sectors.

Periodically driven (**Floquet**) systems generically heat to infinite temperature. At high drive frequency, however, heating is exponentially slow, giving a long **prethermal** regime. This regime, often stabilized by disorder, has hosted **discrete time crystals**: states that respond at a multiple of the drive period. They were observed in trapped ions and NV centres (2017) and on superconducting-qubit processors (2021 onward).

### Entanglement scaling

The entanglement entropy of a region $A$ of linear size $L$ distinguishes kinds of states:

| State | Scaling of $S_A$ |
|---|---|
| Thermal or typical excited state | Volume law, $S \propto L^d$ (equal to the thermodynamic entropy) |
| Gapped ground state | Area law, $S \propto L^{d-1}$ (proved for 1D gapped systems by Hastings, 2007) |
| 1D critical ground state | $S = \frac{c}{3}\ln L$ |
| Topologically ordered ground state | $S = \alpha L - \gamma$, where the topological entanglement entropy $\gamma$ identifies the anyon content |

The area law is why tensor networks (below) work so well for ground states.

## Computational methods

| Method | Samples or solves | Typical use | Key limitation |
|---|---|---|---|
| Metropolis Monte Carlo | Canonical distribution via a Markov chain | Lattice models, classical fluids | Critical slowing down, $\tau \sim \xi^{z}$ with $z \approx 2$ |
| Cluster algorithms (Swendsen–Wang, Wolff) | Same, with non-local cluster flips | Ising, Potts and $O(n)$ models near $T_c$ | Model-specific; greatly reduced $z$ |
| Parallel tempering, Wang–Landau | Rugged landscapes, density of states | Spin glasses, proteins, first-order transitions | Cost grows with system size and barrier height |
| Molecular dynamics with thermostats (Nosé–Hoover, Langevin, stochastic velocity rescaling) and barostats (Parrinello–Rahman) | Canonical or isothermal–isobaric trajectories | Liquids, biomolecules, materials | Time-step and force-field accuracy |
| Quantum Monte Carlo (path-integral, stochastic series expansion, worm, determinant QMC) | Quantum partition functions | Bosons, unfrustrated magnets, Hubbard model at half filling | **Sign problem** for fermions and frustrated magnets; NP-hard in general (Troyer and Wiese, 2005) |
| Tensor networks (DMRG/MPS, PEPS, MERA, TRG) | Ground states and thermal states with bounded entanglement | 1D and quasi-2D quantum systems; classical 2D partition functions | Entanglement growth in time; cost in 2D |
| Neural quantum states and generative models | Variational wavefunctions; direct sampling | Frustrated magnets, molecules; Boltzmann generators and normalizing flows for rare-event sampling | Optimization stability; lack of guarantees |

### Example: Metropolis sampling of the 2D Ising model

The Metropolis algorithm builds a Markov chain whose stationary distribution is $e^{-\beta E}/Z$. It enforces detailed balance by accepting a proposed flip with probability $\min(1, e^{-\beta\Delta E})$. On a bipartite lattice, all spins of one checkerboard colour can be updated at once, because they do not interact with each other:

```python
import numpy as np

def ising_metropolis(L=64, T=2.269, sweeps=2000, J=1.0, seed=None):
    """Checkerboard Metropolis for the 2D Ising model (k_B = 1, periodic, L even)."""
    rng = np.random.default_rng(seed)
    s = np.ones((L, L), dtype=int)   # ordered: a random start can freeze into stripes below T_c
    ii, jj = np.indices((L, L))
    sublattices = [(ii + jj) % 2 == 0, (ii + jj) % 2 == 1]
    mag = np.empty(sweeps)
    for n in range(sweeps):
        for mask in sublattices:
            nn = (np.roll(s, 1, 0) + np.roll(s, -1, 0)
                  + np.roll(s, 1, 1) + np.roll(s, -1, 1))
            dE = 2.0 * J * s * nn                     # energy cost of flipping each spin
            accept = rng.random((L, L)) < np.exp(-dE / T)
            s = np.where(mask & accept, -s, s)
        mag[n] = abs(s.mean())
    return s, mag

spins, m = ising_metropolis(T=2.0)
print(f"<|m|> = {m[500:].mean():.3f}")   # Onsager: m = 0.911 at T = 2.0
```

The [Ising lab](#lab-ising) at the top of the page runs this rule. Near $T_c$, successive configurations become strongly correlated. Error bars must account for the integrated autocorrelation time, and the Wolff cluster algorithm is far more efficient there. Finite-size scaling of quantities such as the Binder cumulant $U_4 = 1 - \langle m^4 \rangle / (3\langle m^2 \rangle^2)$ locates $T_c$ and the exponents. For more on simulation practice, see [Monte Carlo and Molecular Dynamics](../computational-physics/monte-carlo-and-md.html) and [Machine Learning for Physics](../computational-physics/ml-for-physics.html).

## Graduate-level reference

The sections below collect standard field-theoretic and many-body machinery in a terse reference format. Units with $\hbar = k_B = 1$ are used where noted.

### Maximum entropy (Jaynes)

Maximize the Gibbs–Shannon entropy $S = -\sum_i p_i \ln p_i$ subject to normalization and constraints $\sum_i p_i A_k(i) = \langle A_k \rangle$. The method of Lagrange multipliers gives

$$p_i = \frac{1}{Z}\exp\left(-\sum_k \lambda_k A_k(i)\right) .$$

With energy as the only constraint, this is the canonical ensemble with $\lambda = \beta$. On this view statistical mechanics is inference from incomplete information. The relative entropy $D_{\mathrm{KL}}(p \Vert q) = \sum_i p_i \ln(p_i / q_i) \geq 0$ measures distinguishability from equilibrium, and the free-energy excess of a non-equilibrium state is $F[p] - F_{\text{eq}} = k_B T\, D_{\mathrm{KL}}(p \Vert p_{\text{eq}})$. Non-extensive generalizations such as Tsallis entropy $S_q = (1 - \sum_i p_i^q)/(q - 1)$ are used phenomenologically, but they lack the additivity that underlies standard thermodynamics.

### Imaginary-time path integral

For a particle with $H = p^2/2m + V(q)$, the thermal density matrix is a path integral over imaginary time $\tau \in [0, \beta\hbar]$:

$$\langle q_f \vert e^{-\beta H} \vert q_i \rangle = \int_{q(0) = q_i}^{q(\beta\hbar) = q_f} \mathcal{D}[q]\; e^{-S_E[q]/\hbar}, \qquad S_E[q] = \int_0^{\beta\hbar} d\tau \left[\frac{m}{2}\left(\frac{dq}{d\tau}\right)^2 + V(q)\right] .$$

Taking the trace imposes periodic paths, $q(\beta\hbar) = q(0)$. For many-body systems, bosonic fields are periodic and fermionic fields antiperiodic in $\tau$, which gives the Matsubara frequencies $\omega_n = 2\pi n/\beta\hbar$ and $(2n+1)\pi/\beta\hbar$. A quantum system in $d$ dimensions at temperature $T$ thus maps to a classical system in $d + 1$ dimensions with finite extent $\beta\hbar$. Path-integral Monte Carlo and the theory of quantum phase transitions both rest on this mapping.

### Coherent-state functional integral

For interacting bosons ($\hbar = 1$), the grand partition function is

$$\mathcal{Z} = \int \mathcal{D}[\bar\psi, \psi]\, e^{-S[\bar\psi, \psi]}, \qquad S = \int_0^\beta d\tau \int d^d r \left[\bar\psi\left(\partial_\tau - \frac{\nabla^2}{2m} - \mu\right)\psi + \frac{g}{2}(\bar\psi\psi)^2\right] .$$

The saddle point gives the Gross–Pitaevskii equation, and Gaussian fluctuations give the Bogoliubov spectrum. For fermions the fields are Grassmann-valued.

### Hubbard–Stratonovich transformation

For a positive-definite coupling matrix $J$, a pairwise interaction is decoupled by an auxiliary field:

$$\exp\left(\frac{\beta}{2}\sum_{ij} J_{ij} s_i s_j\right) = \mathcal{N}\int \prod_i d\phi_i\, \exp\left(-\frac{\beta}{2}\sum_{ij} \phi_i (J^{-1})_{ij} \phi_j + \beta \sum_i \phi_i s_i\right) .$$

The spins are then summed independently in the field $\phi$. The saddle point reproduces mean-field theory, and fluctuations of $\phi$ lead to the $\phi^4$ field theory. The same trick decouples fermion interactions into pairing (BCS) or magnetic channels. It is the starting point of determinant quantum Monte Carlo.

### Replica method

For quenched disorder the physical free energy is the disorder average of $\ln Z$, computed with the identity

$$\overline{\ln Z} = \lim_{n \to 0} \frac{\overline{Z^n} - 1}{n} .$$

Averaging $n$ coupled replicas introduces an overlap matrix $q_{ab}$. For the Sherrington–Kirkpatrick spin glass, Parisi's **replica-symmetry-breaking** solution (1979), proved rigorous by Guerra and Talagrand in the 2000s, describes a hierarchically organized landscape of states. The same ideas now underpin analyses of constraint-satisfaction problems, neural-network learning and inference. They were recognized in Parisi's 2021 Nobel Prize.

### Keldysh formalism

Non-equilibrium quantum dynamics uses a closed time contour: forward ($+$) and backward ($-$) branches. Defining the greater and lesser functions for bosons as $G^{>}(t, t') = -i\langle \phi(t)\phi(t') \rangle$ and $G^{<}(t, t') = -i\langle \phi(t')\phi(t) \rangle$, the contour-ordered components are

$$G^{++} = \theta(t - t')\,G^{>} + \theta(t' - t)\,G^{<}, \qquad G^{--} = \theta(t' - t)\,G^{>} + \theta(t - t')\,G^{<}, \qquad G^{+-} = G^{<}, \qquad G^{-+} = G^{>} .$$

Only three combinations are independent, because $G^{++} + G^{--} = G^{+-} + G^{-+}$. After the Keldysh rotation, the physical combinations are

$$G^{R} = \theta(t - t')\left(G^{>} - G^{<}\right), \qquad G^{A} = -\theta(t' - t)\left(G^{>} - G^{<}\right), \qquad G^{K} = G^{>} + G^{<} .$$

In equilibrium, $G^K(\omega) = \coth(\beta\omega/2)\,\left[G^R(\omega) - G^A(\omega)\right]$ for bosons, with $\tanh$ in place of $\coth$ for fermions. This is the fluctuation–dissipation theorem in Keldysh language.

### Response-field formalisms: MSR and Doi–Peliti

A Langevin equation $\partial_t\phi = -\Gamma\,\delta F/\delta\phi + \eta$ with $\langle\eta\eta\rangle = 2\Gamma T\,\delta\delta$ can be written as a path integral by introducing a response field $\tilde\phi$ (Martin–Siggia–Rose, Janssen, De Dominicis):

$$\mathcal{Z} = \int \mathcal{D}[\phi, \tilde\phi]\, e^{-S}, \qquad S = \int d^d x\, dt \left[\tilde\phi\left(\partial_t\phi + \Gamma\frac{\delta F}{\delta\phi}\right) - \Gamma T\, \tilde\phi^2\right] .$$

Here $\tilde\phi$ is integrated along the imaginary axis. The **Doi–Peliti** formalism does the same for reaction–diffusion master equations. Occupation numbers are represented with bosonic ladder operators ($a^\dagger\vert n\rangle = \vert n+1\rangle$, $a\vert n\rangle = n\vert n-1\rangle$), and the master equation becomes $\partial_t\vert\Psi\rangle = -\hat L\vert\Psi\rangle$, which has a coherent-state path integral. It is the standard route to the field theory of directed percolation and other absorbing-state transitions.

### Landau Fermi-liquid theory

Low-energy excitations of an interacting Fermi system are long-lived **quasiparticles**, adiabatically connected to free fermions. Their interactions are parametrized by the dimensionless Landau parameters $F_\ell^{s,a}$. In 3D:

$$\frac{m^{\ast}}{m} = 1 + \frac{F_1^s}{3}, \qquad \frac{\kappa}{\kappa_0} = \frac{m^{\ast}/m}{1 + F_0^s}, \qquad \frac{\chi}{\chi_0} = \frac{m^{\ast}/m}{1 + F_0^a} .$$

The quasiparticle decay rate scales as $(\varepsilon - E_F)^2$, which gives the $T^2$ resistivity of clean metals. Collisionless **zero sound**, a collective oscillation of the Fermi surface, was observed in $^3$He. Pomeranchuk instabilities occur when $F_\ell^{s,a} < -(2\ell + 1)$.

### BCS theory

For an attraction $g$ acting within a shell of width $\hbar\omega_D$ about the Fermi surface, the reduced Hamiltonian

$$H = \sum_{\mathbf{k}\sigma} \varepsilon_{\mathbf{k}}\, c^\dagger_{\mathbf{k}\sigma} c_{\mathbf{k}\sigma} - g\sum_{\mathbf{k}\mathbf{k}'} c^\dagger_{\mathbf{k}\uparrow} c^\dagger_{-\mathbf{k}\downarrow} c_{-\mathbf{k}'\downarrow} c_{\mathbf{k}'\uparrow}$$

has the gap equation

$$1 = g\sum_{\mathbf{k}} \frac{\tanh(\beta E_{\mathbf{k}}/2)}{2E_{\mathbf{k}}}, \qquad E_{\mathbf{k}} = \sqrt{\varepsilon_{\mathbf{k}}^2 + \lvert\Delta\rvert^2} .$$

At weak coupling, with $N(0)$ the density of states per spin at the Fermi level:

$$k_B T_c \approx 1.13\,\hbar\omega_D\, e^{-1/N(0)g}, \qquad \Delta(0) \approx 2\hbar\omega_D\, e^{-1/N(0)g}, \qquad \frac{2\Delta(0)}{k_B T_c} \approx 3.53 .$$

The small Ginzburg number of conventional superconductors makes this mean-field result essentially exact. See [Condensed Matter: Emergent Phases](../condensed-matter/emergent-phases.html) for unconventional pairing.

### Luttinger liquids

In one dimension, Fermi-liquid theory breaks down. The low-energy theory of interacting spinless fermions is a free boson (bosonization):

$$H = \frac{\hbar u}{2\pi}\int dx \left[K\, (\partial_x\theta)^2 + \frac{1}{K}(\partial_x\phi)^2\right],$$

with velocity $u$ and **Luttinger parameter** $K$. $K < 1$ for repulsive interactions, $K > 1$ for attractive ones and $K = 1$ for free fermions. Correlations decay as power laws with interaction-dependent exponents:

$$\langle \psi^\dagger(x)\psi(0) \rangle \sim \frac{\sin(k_F \lvert x\rvert)}{\lvert x\rvert^{(K + K^{-1})/2}}, \qquad \langle \rho(x)\rho(0) \rangle_{2k_F} \sim \frac{\cos(2k_F x)}{\lvert x\rvert^{2K}} .$$

There is no quasiparticle pole and no jump in the momentum distribution at $k_F$. With spin included, spin and charge propagate at different velocities (**spin–charge separation**). Luttinger-liquid behaviour has been observed in carbon nanotubes, quantum wires, edge states and 1D cold-atom gases.

### Tensor networks and neural quantum states

A **matrix product state** writes a 1D many-body wavefunction as

$$\lvert\psi\rangle = \sum_{s_1 \dots s_N} \mathrm{Tr}\left(A^{s_1} A^{s_2} \cdots A^{s_N}\right) \lvert s_1 s_2 \dots s_N\rangle ,$$

with bond dimension $D$. An MPS can carry at most $\ln D$ of entanglement across any cut, which matches the area law of gapped 1D ground states. DMRG is variational optimization within this class. PEPS generalize it to 2D, and MERA captures the logarithmic entanglement of critical states.

**Neural quantum states** (Carleo and Troyer, 2017) use a neural network as a variational ansatz. The original restricted-Boltzmann-machine form, after summing out the hidden units, is

$$\psi(\mathbf{s}) = e^{\sum_i a_i s_i} \prod_{j} 2\cosh\left(b_j + \sum_i W_{ji} s_i\right) ,$$

optimized by variational Monte Carlo. Current practice uses deeper architectures, including convolutional networks and transformers, which are now competitive with the best tensor-network and quantum Monte Carlo results on benchmark frustrated 2D magnets.

## References and further reading

**Textbooks**

- R. K. Pathria and P. D. Beale, *Statistical Mechanics*, 4th ed. (Academic Press, 2021).
- M. Kardar, *Statistical Physics of Particles* and *Statistical Physics of Fields* (Cambridge, 2007).
- J. P. Sethna, *Statistical Mechanics: Entropy, Order Parameters, and Complexity*, 2nd ed. (Oxford, 2021).
- L. D. Landau and E. M. Lifshitz, *Statistical Physics*, Parts 1 and 2.
- N. Goldenfeld, *Lectures on Phase Transitions and the Renormalization Group* (Addison-Wesley, 1992).

**Advanced monographs**

- A. Altland and B. Simons, *Condensed Matter Field Theory* (Cambridge).
- S. Sachdev, *Quantum Phase Transitions*, 2nd ed. (Cambridge, 2011).
- A. Kamenev, *Field Theory of Non-Equilibrium Systems* (Cambridge, 2011).
- U. C. Täuber, *Critical Dynamics* (Cambridge, 2014).
- T. Giamarchi, *Quantum Physics in One Dimension* (Oxford, 2003).

**Reviews**

- U. Seifert, "Stochastic thermodynamics, fluctuation theorems and molecular machines," *Rep. Prog. Phys.* **75**, 126001 (2012).
- L. D'Alessio, Y. Kafri, A. Polkovnikov and M. Rigol, "From quantum chaos and eigenstate thermalization to statistical mechanics and thermodynamics," *Adv. Phys.* **65**, 239 (2016).
- D. Poland, S. Rychkov and A. Vichi, "The conformal bootstrap: Theory, numerical techniques, and applications," *Rev. Mod. Phys.* **91**, 015002 (2019).
- D. A. Abanin, E. Altman, I. Bloch and M. Serbyn, "Colloquium: Many-body localization, thermalization, and entanglement," *Rev. Mod. Phys.* **91**, 021001 (2019).
- G. Carleo *et al.*, "Machine learning and the physical sciences," *Rev. Mod. Phys.* **91**, 045002 (2019).
- U. Schollwöck, "The density-matrix renormalization group in the age of matrix product states," *Ann. Phys.* **326**, 96 (2011).

**Key results cited**

- C.-H. Chang *et al.*, "Bootstrapping the 3d Ising stress tensor," *JHEP* 03 (2025) 136.
- S. M. Chester *et al.*, "Carving out OPE space and precise O(2) model critical exponents," *JHEP* 06 (2020) 142.

## See also

- [Classical and Quantum Statistics](classical-and-quantum.html): ideal gases and the mean-field starting point.
- [Advanced Thermodynamics](../thermodynamics-advanced.html): stability, stochastic thermodynamics and free-energy methods.
- [Renormalization](../renormalization.html): the renormalization group in quantum field theory.
- [Metals & Magnetism](../condensed-matter/metals-and-magnetism.html): magnetic order in real materials.
- [Monte Carlo and Molecular Dynamics](../computational-physics/monte-carlo-and-md.html): simulation in practice.
