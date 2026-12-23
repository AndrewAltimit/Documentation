---
layout: docs
title: "Electromagnetism: Electrostatics & Magnetostatics"
description: "Fields of charges at rest and of steady currents: Coulomb, Gauss, potential, conductors, multipoles, dielectrics, Biot-Savart, Ampère and magnetic materials, with worked numbers."
permalink: /docs/physics/electromagnetism/statics.html
---

When charges sit still and currents are steady, electricity and magnetism separate into two independent theories. Each asks for a field, given its sources. The skill is in choosing the shortest route: direct summation always works, symmetry often reduces the problem to one line, and the potential turns it into a boundary-value problem. This page develops the electric case first, then the magnetic one by comparison.

## Coulomb's law and the electric field

Two point charges a distance $r$ apart exert on each other the force

$$
\mathbf{F} = \frac{1}{4\pi\varepsilon_0}\,\frac{q_1 q_2}{r^2}\,\hat{\mathbf{r}},
\qquad \frac{1}{4\pi\varepsilon_0} = 8.988\times10^{9}\ \text{N m}^2/\text{C}^2
$$

repulsive for like signs. Between a proton and an electron the electric attraction exceeds the gravitational one by a factor of $2.3\times10^{39}$, whatever the distance. Gravity dominates astronomy only because bulk matter is neutral to extraordinary precision.

Rather than track pairs of charges, assign to each point the force per unit charge that a small test charge would feel there. This is the **electric field**, and fields of separate charges add as vectors:

$$
\mathbf{E}(\mathbf{r}) = \frac{1}{4\pi\varepsilon_0}\int \rho(\mathbf{r}')\,\frac{\mathbf{r}-\mathbf{r}'}{|\mathbf{r}-\mathbf{r}'|^3}\,d^3r'
$$

{% include lab.html id="electric-field" title="Field of point charges" caption="Drag the charges and the red probe. Arrowed lines follow the field; green lines join points of equal potential, 50 V apart (levels beyond 500 V are left out). They cross at right angles, and where the equipotentials crowd together the field is strong. Try the unequal pair: some lines from the larger charge escape, and beyond the smaller charge there is a point where the field is zero. This is a slice through three-dimensional fields, so judge strength from the probe or the equipotentials, not from the spacing of field lines." %}

**Worked example: a charged ring.** A ring of radius $a$ carries charge $Q$. At a point on the axis, a distance $z$ from the centre, every element of the ring is at the same distance $\sqrt{a^2+z^2}$ and the sideways components cancel in pairs. Only the fraction $z/\sqrt{a^2+z^2}$ of each contribution survives:

$$
E_z = \frac{1}{4\pi\varepsilon_0}\,\frac{Q z}{(a^2+z^2)^{3/2}}
$$

Two checks apply to any such result. At $z=0$ it vanishes, as symmetry requires. For $z\gg a$ it becomes $Q/4\pi\varepsilon_0 z^2$, a point charge.

The exponent 2 is among the best-tested numbers in physics. Concentric-shell experiments (Williams, Faller and Hill, 1971) found any deviation to be consistent with zero at the level of $10^{-16}$. Equivalently, the photon is massless to within about $10^{-14}$ eV on laboratory scales.

## Gauss's law

The flux of $\mathbf{E}$ out of any closed surface equals the enclosed charge divided by $\varepsilon_0$:

$$
\oint_S \mathbf{E}\cdot d\mathbf{A} = \frac{Q_{\text{enc}}}{\varepsilon_0},
\qquad
\nabla\cdot\mathbf{E} = \frac{\rho}{\varepsilon_0}
$$

It is always true but only sometimes useful for finding $\mathbf{E}$. You need enough symmetry to know the direction of the field and to choose a surface on which its magnitude is constant. Three symmetries qualify:

| Symmetry | Surface | Field | Falls as |
|---|---|---|---|
| Sphere, total charge $Q$ | sphere | $Q/4\pi\varepsilon_0 r^2$ outside | $1/r^2$ |
| Long line, $\lambda$ per metre | cylinder | $\lambda/2\pi\varepsilon_0 r$ | $1/r$ |
| Large sheet, $\sigma$ per square metre | pillbox | $\sigma/2\varepsilon_0$ on each side | constant |

The pattern is geometric. Field lines from a point spread over an area growing as $r^2$, from a line over one growing as $r$, and from a sheet they do not spread at all.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 300" role="img" aria-label="Field and potential against radius for a charged shell and a uniformly charged ball of the same charge. Outside both agree with a point charge. Inside, the shell has zero field and the ball has a field growing linearly.">
  <path class="grid" d="M50.0 30V240M145.0 30V240M240.0 30V240M335.0 30V240M50 240.0H335M50 156.0H335M50 72.0H335"/>
  <path class="axis" d="M50 30V240H335"/>
  <text class="t2" x="50" y="257" text-anchor="middle">0</text>
  <text class="t2" x="145" y="257" text-anchor="middle">1</text>
  <text class="t2" x="240" y="257" text-anchor="middle">2</text>
  <text class="t2" x="335" y="257" text-anchor="middle">3</text>
  <text class="t2" x="43" y="244" text-anchor="end">0</text>
  <text class="t2" x="43" y="160" text-anchor="end">0.5</text>
  <text class="t2" x="43" y="76" text-anchor="end">1</text>
  <text class="t2" x="192.5" y="276" text-anchor="middle">r / R</text>
  <text class="t2" x="50" y="21">E, in units of kQ/R²</text>
  <path class="s1" d="M145.1 72.2L150.8 90.7L157.2 108.1L163.6 122.6L170.8 136L178.6 148.4L187.2 159.4L196.5 169.3L207.2 178.6L218.6 186.7L230.7 193.6L244.3 199.8L258.6 205.2L275 210.1L292.9 214.3L312.9 218.1L335 221.3"/>
  <path class="s2" d="M50 240L145 72"/>
  <path class="s1" d="M50 240L145 240L145 72"/>
  <text x="81.35" y="161.04" text-anchor="end">ball</text>
  <text class="t2" x="97.5" y="231.6" text-anchor="middle">shell: 0</text>
  <text x="197.25" y="147.6">both: kQ/r²</text>
  <path class="grid" d="M420.0 30V240M515.0 30V240M610.0 30V240M705.0 30V240M420 240.0H705M420 180.0H705M420 120.0H705M420 60.0H705"/>
  <path class="axis" d="M420 30V240H705"/>
  <text class="t2" x="420" y="257" text-anchor="middle">0</text>
  <text class="t2" x="515" y="257" text-anchor="middle">1</text>
  <text class="t2" x="610" y="257" text-anchor="middle">2</text>
  <text class="t2" x="705" y="257" text-anchor="middle">3</text>
  <text class="t2" x="413" y="244" text-anchor="end">0</text>
  <text class="t2" x="413" y="184" text-anchor="end">0.5</text>
  <text class="t2" x="413" y="124" text-anchor="end">1</text>
  <text class="t2" x="413" y="64" text-anchor="end">1.5</text>
  <text class="t2" x="562.5" y="276" text-anchor="middle">r / R</text>
  <text class="t2" x="420" y="21">V, in units of kQ/R</text>
  <path class="s2" d="M420.1 60L432.2 61L443.7 63.7L455.8 68.5L467.2 74.8L478.6 82.9L490.8 93.3L502.2 104.9L514.3 119.2"/>
  <path class="s1" d="M420 120L515 120"/>
  <path class="s1" d="M515.1 120.1L522.2 128.5L529.3 135.7L537.2 142.7L545.1 148.8L554.3 155.1L563.6 160.6L573.6 165.8L584.3 170.6L595.8 175.1L608.6 179.6L622.2 183.6L636.5 187.3L668.6 194.1L705 200"/>
  <text x="478.9" y="69.6">ball: (3 − r²/R²)/2</text>
  <text class="t2" x="462.75" y="134.4" text-anchor="middle">shell: flat</text>
  <text x="586.25" y="160.8">both: kQ/r</text>
</svg>
<figcaption>Same total charge, two arrangements. The field jumps by σ/ε₀ across the shell but is continuous for the ball; the potential is continuous in both. Inside the shell the potential is constant, not zero.</figcaption>
</figure>

**Worked example: inside a uniform ball.** At radius $r<R$ the enclosed charge is $Q r^3/R^3$. Gauss's law gives $E\cdot4\pi r^2 = Qr^3/\varepsilon_0R^3$, so $E = Qr/4\pi\varepsilon_0R^3$, linear in $r$. A charge of opposite sign that can move freely through the ball therefore oscillates harmonically. J. J. Thomson's atom worked this way, and its failure to deflect alpha particles strongly enough is how Rutherford excluded it: the peak field, at $r=R$, is far too small if $R$ is the size of an atom.

**Earnshaw's theorem** also follows. For stable equilibrium of a positive charge the field would have to point inward from all sides, giving a net inward flux where there is no charge. Gauss's law forbids it. No arrangement of static charges can hold another charge in stable equilibrium in empty space, so ion traps use oscillating or magnetic fields.

## Electric potential

A static electric field has no curl: the work done in moving a charge depends only on the end points. It can therefore be written as the slope of a scalar, the potential $V$:

$$
\mathbf{E} = -\nabla V,
\qquad
V(\mathbf{r}) = \frac{1}{4\pi\varepsilon_0}\int\frac{\rho(\mathbf{r}')}{|\mathbf{r}-\mathbf{r}'|}\,d^3r'
$$

$V$ is potential energy per unit charge. Only differences matter, and the zero is usually placed at infinity or at ground. Summing one scalar is easier than summing three components, so it is usually best to find $V$ first and differentiate.

Combining $\mathbf{E}=-\nabla V$ with Gauss's law gives **Poisson's equation**, and **Laplace's equation** where there is no charge:

$$
\nabla^2 V = -\frac{\rho}{\varepsilon_0},
\qquad
\nabla^2 V = 0
$$

Laplace's equation says that $V$ at a point equals its average over any sphere centred there with no charge inside. It follows that $V$ has no maximum or minimum in empty space (Earnshaw again), and that a simple numerical method works: replace each grid value by the mean of its neighbours until nothing changes. See [finite elements and CFD](../computational-physics/fem-and-cfd.html) for better solvers.

> **Uniqueness.** Once $V$ is fixed on the boundary of a region and the charge inside is known, there is exactly one solution. Any method that satisfies the equation and the boundary values, including a guess, has found the answer.
{: .key }

### Energy

Assembling a charge distribution takes work, which can be counted per charge or per volume of field:

$$
U = \frac12\int \rho V\,d^3r = \frac{\varepsilon_0}{2}\int E^2\,d^3r
$$

The second form attributes energy to the field itself, at $\tfrac12\varepsilon_0E^2$ per unit volume. At the breakdown field of air, 3 MV/m, that is only 40 J/m³. (The two forms agree for smooth charge densities. For point charges the second includes an infinite self-energy.)

## Conductors

In a conductor some charge is free to move, and in equilibrium it has moved until nothing pushes it any more. Everything else follows from that:

- $\mathbf{E}=0$ inside, and any net charge sits on the surface.
- The whole conductor is at one potential.
- Just outside, the field is perpendicular to the surface with magnitude $\sigma/\varepsilon_0$.
- An empty cavity has no field in it, whatever happens outside. This is the Faraday cage.

On a sharply curved part of the surface the charge density is higher. Two spheres joined by a long wire share a potential $Q/4\pi\varepsilon_0R$, so their charges are proportional to $R$ while their surface fields go as $V/R$: the smaller sphere has the stronger field. Hence lightning rods, corona discharge, and the rounded fittings on high-voltage equipment. An isolated sphere of radius 15 cm in dry air can reach at most about $3\ \text{MV/m}\times0.15\ \text{m}=450$ kV.

### Image charges

Put a charge $q$ at height $d$ above a grounded plane. The induced charge arranges itself in some unknown way, so direct summation is stuck. Uniqueness offers a way around: find any set of charges *outside* the region of interest that gives $V=0$ on the plane. A charge $-q$ at the mirror position does it.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 350" role="img" aria-label="A positive charge above a grounded conducting plane. Field lines bend to meet the plane at right angles. Below, the dashed image charge and a graph of the induced surface charge density, largest directly beneath the charge.">
  <rect class="box" x="20.0" y="205.0" width="680.0" height="12.0"/>
  <path class="s3 dash" d="M173.4 11.4L171.6 20.2L169.9 31.2L169.2 40L169 48.8L169.4 59.8L170.3 68.6L171.7 77.4L173.8 86.2L176.4 95L179.7 103.8L182.6 110.4L187.1 119.2L192.5 128L197.2 134.6L202.5 141.2L208.6 147.8L220.6 158.8L229.5 165.4L236.2 169.8L243.8 174.2L252.6 178.6L263 183L272 186.2L291.8 191.6L311.6 195.2L335.8 197.7L360 198.4L384.2 197.7L408.4 195.2L428.2 191.6L448 186.2L457 183L467.4 178.6L476.2 174.2L483.8 169.8L490.5 165.4L499.4 158.8L511.4 147.8L517.5 141.2L522.8 134.6L527.5 128L532.9 119.2L537.4 110.4L540.3 103.8L543.6 95L546.2 86.2L548.3 77.4L549.7 68.6L550.6 59.8L551 48.8L550.8 40L550.1 31.2L548.4 20.2L546.6 11.4"/>
  <path class="s3 dash" d="M275 11.4L268.8 18L263.4 24.6L258.9 31.2L254.9 37.8L251.6 44.4L247.9 53.2L245.2 62L243.6 68.6L242.5 75.2L241.7 84L241.6 92.8L242.1 99.4L243 106L245 114.8L247 121.4L250.6 130.2L254 136.8L258.1 143.4L266.9 154.4L273.6 161L278.9 165.4L285.1 169.8L292.4 174.2L300.6 178.3L307.2 181L316 184L324.8 186.2L333.6 187.9L342.4 189.1L360 190L377.6 189.1L386.4 187.9L395.2 186.2L404 184L412.8 181L419.4 178.3L427.6 174.2L434.9 169.8L441.1 165.4L446.4 161L453.1 154.4L461.9 143.4L466 136.8L469.4 130.2L473 121.4L475 114.8L477 106L477.9 99.4L478.4 92.8L478.3 84L477.5 75.2L476.4 68.6L474.8 62L472.1 53.2L468.4 44.4L465.1 37.8L461.1 31.2L456.6 24.6L451.2 18L445 11.4"/>
  <path class="s3 dash" d="M349 176.6L340.2 175L333.6 173.2L327 170.8L320.4 167.6L313.8 163.6L309.4 160.4L302.8 154.4L298.8 150L294 143.4L290.3 136.8L287.5 130.2L285.4 123.6L284.1 117L283.4 110.4L283.4 101.6L284.2 95L286.2 86.2L288.5 79.6L291.6 73L295.5 66.4L300.4 59.8L305 54.8L309.4 50.7L316 45.7L322.6 41.7L329.2 38.4L335.8 36L342.4 34.1L351.2 32.6L357.8 32.2L366.6 32.4L373.2 33.3L379.8 34.7L386.4 36.7L393 39.4L399.6 42.9L406.2 47.2L410.9 51L417.2 57.1L421.6 62.3L425.9 68.6L429.5 75.2L432.3 81.8L434.4 88.4L435.8 95L436.6 101.6L436.6 110.4L435.9 117L434.6 123.6L432.5 130.2L429.7 136.8L426 143.4L421.2 150L417.2 154.4L412.5 158.8L406.8 163.2L399.6 167.6L393 170.8L386.4 173.2L379.8 175L373.2 176.3L364.4 177.2L355.6 177.2L349 176.6"/>
  <path class="s3 dash" d="M351.2 158.9L342.4 156.4L338 154.4L333.6 151.8L329.2 148.6L326 145.6L320.7 139L318.1 134.6L316.2 130.2L314.7 125.8L313.8 121.4L313.2 112.6L314.3 103.8L317.3 95L319.7 90.6L322.6 86.3L328.8 79.6L335.8 74.5L340.2 72.2L344.6 70.4L353.4 68.3L362.2 67.9L371 69.1L379.8 72.2L386.4 75.9L393.5 81.8L399.6 89.5L403.6 97.2L406.1 106L406.8 114.8L405.8 123.6L403 132.4L399.3 139L394 145.6L390.8 148.6L386.4 151.8L382 154.4L377.6 156.4L368.8 158.9L360 159.7L351.2 158.9"/>
  <path class="s3 dash" d="M357.8 141.5L353.4 140.7L349 139.1L344.6 136.4L340.5 132.4L337.6 128L335.8 123.6L334.9 119.2L334.8 114.8L335.6 110.4L337.1 106L339.7 101.6L343.9 97.2L349 93.9L353.4 92.2L357.8 91.4L362.2 91.4L366.6 92.2L371 93.9L375.4 96.6L379.8 101L382.9 106L384.4 110.4L385.2 114.8L385.1 119.2L384.2 123.6L382.4 128L379.5 132.4L375.4 136.4L371 139.1L366.6 140.7L362.2 141.5L357.8 141.5"/>
  <path class="s2" d="M361.6 112.9L383.1 61.2L393.6 38.2L404.4 15.6"/>
  <path class="f2" d="M376.6 76.4L376.7 84.4L370.7 81.9Z"/>
  <path class="s2" d="M358.4 112.9L336.9 61.2L326.4 38.2L315.6 15.6"/>
  <path class="f2" d="M343.4 76.4L349.3 81.9L343.3 84.4Z"/>
  <path class="s2" d="M362.7 113.5L386.7 84L408.1 59.8L430.6 37L454.1 15.7"/>
  <path class="f2" d="M387.6 82.9L385.3 90.6L380.4 86.4Z"/>
  <path class="s2" d="M357.3 113.5L333.3 84L311.9 59.8L289.4 37L265.9 15.7"/>
  <path class="f2" d="M332.4 82.9L339.6 86.4L334.7 90.6Z"/>
  <path class="s2" d="M363.4 114.2L389 93.3L411.4 76.8L434.2 62.1L456.9 49.4L480.8 38.1L505.1 28.8L529.7 21.3L554.4 15.8"/>
  <path class="f2" d="M394.1 89.4L390.2 96.4L386.3 91.2Z"/>
  <path class="s2" d="M356.6 114.2L331 93.3L308.6 76.8L285.8 62.1L263.1 49.4L239.2 38.1L214.9 28.8L190.3 21.3L165.6 15.8"/>
  <path class="f2" d="M325.9 89.4L333.7 91.2L329.8 96.4Z"/>
  <path class="s2" d="M363.8 114.8L394 98.1L406.9 91.7L419.8 85.9L432.5 80.8L445.1 76.3L457.9 72.4L470.5 69.2L483.3 66.6L496.2 64.6L509.1 63.3L521.8 62.6L534.4 62.7L546.7 63.4L559 64.7L571.1 66.8L583.1 69.6L594.9 73.1L606.5 77.4L617.4 82.3L628 87.9L637.8 94L647.3 100.8L655.9 108L664 115.9L671.4 124.3L678 133L683.8 142.2L688.9 151.9L693 161.6L696.4 172L698.8 182.3"/>
  <path class="f2" d="M398.4 95.9L393.3 102.1L390.4 96.2Z"/>
  <path class="s2" d="M356.2 114.8L326 98.1L313.1 91.7L300.2 85.9L287.5 80.8L274.9 76.3L262.1 72.4L249.5 69.2L236.7 66.6L223.8 64.6L210.9 63.3L198.2 62.6L185.6 62.7L173.3 63.4L161 64.7L148.9 66.8L136.9 69.6L125.1 73.1L113.5 77.4L102.6 82.3L92 87.9L82.2 94L72.7 100.8L64.1 108L56 115.9L48.6 124.3L42 133L36.2 142.2L31.1 151.9L27 161.6L23.6 172L21.2 182.3"/>
  <path class="f2" d="M321.6 95.9L329.6 96.2L326.7 102.1Z"/>
  <path class="s2" d="M364.1 115.4L391.6 105.5L414.1 98.7L435.8 93.9L456.7 91L467.3 90.3L477.5 90.2L487.7 90.5L497.8 91.3L507.6 92.7L517.3 94.6L526.8 97L535.9 99.9L545.1 103.5L553.7 107.5L562 112L570 117.1L577.4 122.6L584.3 128.5L590.8 135L596.6 141.6L601.8 148.7L606.4 156.2L610.4 164.1L613.6 171.9L616.1 179.9L617.9 188.2L619 196.6L619.4 205"/>
  <path class="f2" d="M401.3 102.3L395.3 107.6L393.3 101.3Z"/>
  <path class="s2" d="M355.9 115.4L328.4 105.5L305.9 98.7L284.2 93.9L263.3 91L252.7 90.3L242.5 90.2L232.3 90.5L222.2 91.3L212.4 92.7L202.7 94.6L193.2 97L184.1 99.9L174.9 103.5L166.3 107.5L158 112L150 117.1L142.6 122.6L135.7 128.5L129.2 135L123.4 141.6L118.2 148.7L113.6 156.2L109.6 164.1L106.4 171.9L103.9 179.9L102.1 188.2L101 196.6L100.6 205"/>
  <path class="f2" d="M318.7 102.3L326.7 101.3L324.7 107.6Z"/>
  <path class="s2" d="M364.3 116.1L388.1 111.2L407.2 108.2L425.1 106.5L442 106.2L458.5 107.3L474.5 109.8L489.4 113.7L503.6 119L517.4 126.1L529.6 134.5L540.3 144.1L545 149.3L549.4 154.9L553.3 160.7L556.6 166.5L559.6 172.9L561.9 179.2L563.7 185.6L565.1 192.2L565.8 198.8L566.1 205.1"/>
  <path class="f2" d="M403 108.7L396.2 113L395.3 106.5Z"/>
  <path class="s2" d="M355.7 116.1L331.9 111.2L312.8 108.2L294.9 106.5L278 106.2L261.5 107.3L245.5 109.8L230.6 113.7L216.4 119L202.6 126.1L190.4 134.5L179.7 144.1L175 149.3L170.6 154.9L166.7 160.7L163.4 166.5L160.4 172.9L158.1 179.2L156.3 185.6L154.9 192.2L154.2 198.8L153.9 205.1"/>
  <path class="f2" d="M317 108.7L324.7 106.5L323.8 113Z"/>
  <path class="s2" d="M364.4 116.7L385.1 115.4L401.3 115.1L416.4 115.6L430.4 117L444 119.3L456.9 122.7L468.8 127.1L479.9 132.3L490.4 138.8L499.8 146.2L508 154.4L515.1 163.6L520.7 173.4L524.7 183.5L527.1 194.1L527.9 205"/>
  <path class="f2" d="M403.8 115.1L396.4 118.3L396.5 111.8Z"/>
  <path class="s2" d="M355.6 116.7L334.9 115.4L318.7 115.1L303.6 115.6L289.6 117L276 119.3L263.1 122.7L251.2 127.1L240.1 132.3L229.6 138.8L220.2 146.2L212 154.4L204.9 163.6L199.3 173.4L195.3 183.5L192.9 194.1L192.1 205"/>
  <path class="f2" d="M316.2 115.1L323.5 111.8L323.6 118.3Z"/>
  <path class="s2" d="M364.4 117.3L382.6 118.8L396.6 120.4L409.5 122.5L421.2 125.1L432.3 128.4L442.8 132.4L452.4 136.9L461.2 142.1L469.7 148.3L477.2 155.1L483.7 162.6L489.1 170.4L493.4 178.9L496.4 187.5L498.2 196.5L498.8 205.3"/>
  <path class="f2" d="M403.6 121.5L395.8 123.5L396.9 117Z"/>
  <path class="s2" d="M355.6 117.3L337.4 118.8L323.4 120.4L310.5 122.5L298.8 125.1L287.7 128.4L277.2 132.4L267.6 136.9L258.8 142.1L250.3 148.3L242.8 155.1L236.3 162.6L230.9 170.4L226.6 178.9L223.6 187.5L221.8 196.5L221.2 205.3"/>
  <path class="f2" d="M316.4 121.5L323.1 117L324.2 123.5Z"/>
  <path class="s2" d="M364.3 117.9L392 124.6L402.8 127.9L412.7 131.4L422.1 135.4L430.6 139.7L438.5 144.4L445.6 149.5L452.3 155.3L458.3 161.6L463.5 168.3L467.7 175.3L471 182.6L473.3 190L474.8 197.6L475.2 205.3"/>
  <path class="f2" d="M402.5 127.8L394.5 128.6L396.5 122.4Z"/>
  <path class="s2" d="M355.7 117.9L328 124.6L317.2 127.9L307.3 131.4L297.9 135.4L289.4 139.7L281.5 144.4L274.4 149.5L267.7 155.3L261.7 161.6L256.5 168.3L252.3 175.3L249 182.6L246.7 190L245.2 197.6L244.8 205.3"/>
  <path class="f2" d="M317.5 127.8L323.5 122.4L325.5 128.6Z"/>
  <path class="s2" d="M364.1 118.6L387.9 128.2L405.4 136.6L413 141L420 145.7L426.2 150.3L432 155.4L437.4 161L442.1 166.7L446 172.6L449.3 178.8L451.9 185.3L453.8 191.7L454.9 198.3L455.3 205"/>
  <path class="f2" d="M400.4 134L392.4 133.6L395.3 127.8Z"/>
  <path class="s2" d="M355.9 118.6L332.1 128.2L314.6 136.6L307 141L300 145.7L293.8 150.3L288 155.4L282.6 161L277.9 166.7L274 172.6L270.7 178.8L268.1 185.3L266.2 191.7L265.1 198.3L264.7 205"/>
  <path class="f2" d="M319.6 134L324.7 127.8L327.6 133.6Z"/>
  <path class="s2" d="M363.8 119.2L383.8 131.1L398 140.8L409.8 150.3L419.4 160.1L423.6 165.3L427.4 170.8L430.5 176.3L433 181.8L435 187.4L436.5 193.2L437.3 199.1L437.6 205.1"/>
  <path class="f2" d="M397.2 140.1L389.4 138.5L393.2 133.2Z"/>
  <path class="s2" d="M356.2 119.2L336.2 131.1L322 140.8L310.2 150.3L300.6 160.1L296.4 165.3L292.6 170.8L289.5 176.3L287 181.8L285 187.4L283.5 193.2L282.7 199.1L282.4 205.1"/>
  <path class="f2" d="M322.8 140.1L326.8 133.2L330.6 138.5Z"/>
  <path class="s2" d="M363.4 119.8L379.7 133.8L390.9 144.4L400.2 154.5L407.5 164.1L413.4 174.1L417.7 184.4L420.3 194.7L421.1 205.2"/>
  <path class="f2" d="M392.7 146.2L385.2 143.2L389.9 138.7Z"/>
  <path class="s2" d="M356.6 119.8L340.3 133.8L329.1 144.4L319.8 154.5L312.5 164.1L306.6 174.1L302.3 184.4L299.7 194.7L298.9 205.2"/>
  <path class="f2" d="M327.3 146.2L330.1 138.7L334.8 143.2Z"/>
  <path class="s2" d="M362.7 120.5L374.8 136L383 147.5L389.7 157.8L394.9 167.4L399.1 177.1L402.1 186.5L403.8 195.8L404.4 205.3"/>
  <path class="f2" d="M386.1 152.2L379.4 147.8L384.9 144.2Z"/>
  <path class="s2" d="M357.3 120.5L345.2 136L337 147.5L330.3 157.8L325.1 167.4L320.9 177.1L317.9 186.5L316.2 195.8L315.6 205.3"/>
  <path class="f2" d="M333.9 152.2L335.1 144.2L340.6 147.8Z"/>
  <path class="s2" d="M361.6 121.1L372.9 150.3L379.3 170.4L381.5 179.7L383 188.4L383.9 196.8L384.2 205.2"/>
  <path class="f2" d="M375.5 158L370.2 152L376.4 150Z"/>
  <path class="s2" d="M358.4 121.1L347.1 150.3L340.7 170.4L338.5 179.7L337 188.4L336.1 196.8L335.8 205.2"/>
  <path class="f2" d="M344.5 158L343.6 150L349.8 152Z"/>
  <circle class="f2" cx="360.0" cy="117.0" r="11"/>
  <text class="inv th" x="360" y="122" text-anchor="middle">+</text>
  <circle class="s1 dash" cx="360" cy="293" r="11"/>
  <text class="th" x="360" y="298" text-anchor="middle">−</text>
  <text class="t2" x="378" y="298">image charge −q (fictitious)</text>
  <text class="ti" x="340" y="122" text-anchor="end">q</text>
  <path class="edge dash" d="M210 203V117"/>
  <text class="ti" x="203" y="165" text-anchor="end">d</text>
  <path class="s1" d="M21.2 227.7L102.9 228.5L157.4 229.8L198.3 231.8L232.3 235L256.1 238.9L276.6 243.8L297 250.7L327.7 263.4L337.9 267.1L348.1 269.8L358.3 271L368.5 270.4L375.3 269.1L382.1 267.1L392.3 263.4L423 250.7L436.6 245.9L446.8 242.9L467.3 238.2L487.7 235L521.7 231.8L562.6 229.8L617.1 228.5L698.8 227.7"/>
  <path class="grid" d="M20 227L700 227"/>
  <text class="t2" x="30" y="249">induced σ(ρ), negative</text>
  <text class="t2" x="690" y="249" text-anchor="end">half the total lies within ρ = 1.73 d</text>
</svg>
<figcaption>The conductor is replaced by a mirror charge. Solid lines are the field, dashed lines are equipotentials, and the plane itself is the V = 0 equipotential. The lower curve is the induced charge density, which integrates to exactly −q.</figcaption>
</figure>

From the image the rest is immediate. The force on $q$ is $q^2/4\pi\varepsilon_0(2d)^2$ toward the plane. The surface charge follows from $\sigma=\varepsilon_0E_\perp$:

$$
\sigma(\rho) = -\frac{q}{2\pi d^2}\left(1+\frac{\rho^2}{d^2}\right)^{-3/2}
$$

The energy is a trap. It is $-q^2/16\pi\varepsilon_0d$, half that of a real pair of charges, because the field exists only in the upper half-space. This image attraction is part of the energy needed to pull an electron out of a metal.

## Capacitance

The charge on a pair of conductors is proportional to the voltage between them, $Q=CV$, with $C$ depending only on geometry and filling:

| Geometry | Capacitance |
|---|---|
| Parallel plates, area $A$, gap $d\ll\sqrt A$ | $\varepsilon_0 A/d$ |
| Coaxial cylinders, radii $a<b$, length $L$ | $2\pi\varepsilon_0L/\ln(b/a)$ |
| Concentric spheres, radii $a<b$ | $4\pi\varepsilon_0\,ab/(b-a)$ |
| Isolated sphere, radius $R$ | $4\pi\varepsilon_0R$ |

The stored energy is $U=\tfrac12CV^2=Q^2/2C$. Parallel capacitors add; series capacitors add as reciprocals.

**Worked example.** Plates of 100 cm² separated by 0.10 mm of air: $C = 8.85\times10^{-12}\times10^{-2}/10^{-4} = 0.89$ nF. At 300 V (a field of 3 MV/m) it stores 40 µJ. Gaps this narrow survive somewhat higher fields than wide ones, but the limit is still under a millijoule. A farad is a large unit, and practical capacitors reach high values through thin insulators, high permittivity and rolled or etched area.

## Multipoles

Seen from far away, any localised charge distribution simplifies. Expanding $1/|\mathbf{r}-\mathbf{r}'|$ in powers of $r'/r$:

$$
V(\mathbf{r}) = \frac{1}{4\pi\varepsilon_0}\left[\frac{Q}{r} + \frac{\mathbf{p}\cdot\hat{\mathbf{r}}}{r^2} + \frac{1}{2r^3}\sum_{ij}Q_{ij}\hat r_i\hat r_j + \cdots\right]
$$

with total charge $Q$, **dipole moment** $\mathbf{p}=\int\rho\,\mathbf{r}\,d^3r$ and quadrupole tensor $Q_{ij}=\int\rho\,(3r_ir_j-r^2\delta_{ij})\,d^3r$. The first term that does not vanish dominates at large distance, and its value does not depend on where you put the origin.

<figure class="fig fig--wide">
<svg viewBox="0 0 760 270" role="img" aria-label="Field lines of a point charge, a dipole and a linear quadrupole, and a log-log graph showing their fields falling as the second, third and fourth power of distance.">
  <path class="s2" d="M108 118L178.4 118"/>
  <path class="f2" d="M184 118L176.7 121.3L176.7 114.7Z"/>
  <path class="s2" d="M106.7 123L167.6 158.2"/>
  <path class="f2" d="M172.5 161L164.5 160.2L167.8 154.5Z"/>
  <path class="s2" d="M103 126.7L138.2 187.6"/>
  <path class="f2" d="M141 192.5L134.5 187.8L140.2 184.5Z"/>
  <path class="s2" d="M98 128L98 198.4"/>
  <path class="f2" d="M98 204L94.7 196.7L101.3 196.7Z"/>
  <path class="s2" d="M93 126.7L57.8 187.6"/>
  <path class="f2" d="M55 192.5L55.8 184.5L61.5 187.8Z"/>
  <path class="s2" d="M89.3 123L28.4 158.2"/>
  <path class="f2" d="M23.5 161L28.2 154.5L31.5 160.2Z"/>
  <path class="s2" d="M88 118L17.6 118"/>
  <path class="f2" d="M12 118L19.3 114.7L19.3 121.3Z"/>
  <path class="s2" d="M89.3 113L28.4 77.8"/>
  <path class="f2" d="M23.5 75L31.5 75.8L28.2 81.5Z"/>
  <path class="s2" d="M93 109.3L57.8 48.4"/>
  <path class="f2" d="M55 43.5L61.5 48.2L55.8 51.5Z"/>
  <path class="s2" d="M98 108L98 37.6"/>
  <path class="f2" d="M98 32L101.3 39.3L94.7 39.3Z"/>
  <path class="s2" d="M103 109.3L138.2 48.4"/>
  <path class="f2" d="M141 43.5L140.2 51.5L134.5 48.2Z"/>
  <path class="s2" d="M106.7 113L167.6 77.8"/>
  <path class="f2" d="M172.5 75L167.8 81.5L164.5 75.8Z"/>
  <circle class="f2" cx="98.0" cy="118.0" r="9"/>
  <text class="inv th" x="98" y="123" text-anchor="middle">+</text>
  <path class="s2" d="M292.3 111L295.9 108.6L300 107L304.3 106.5L308.5 107L312.4 108.6L315.4 111.2L317.4 114.5L318 117.8L317.5 121.2L315.6 124.6L312.7 127.2L308.9 128.9L304.6 129.5L300 129L295.9 127.4L292.3 125"/>
  <path class="f2" d="M318 122L314.7 114.7L321.3 114.7Z"/>
  <path class="s2" d="M283.7 111L280.1 108.6L276 107L271.7 106.5L267.5 107L263.6 108.6L260.6 111.2L258.6 114.5L258 117.8L258.5 121.2L260.4 124.6L263.3 127.2L267.1 128.9L271.4 129.5L276 129L280.1 127.4L283.7 125"/>
  <path class="f2" d="M258 122L254.7 114.7L261.3 114.7Z"/>
  <path class="s2" d="M291.2 110.6L293.6 107.6L297 104.6L300.6 102.2L304.3 100.4L308.3 99.1L312.5 98.2L316.8 98L320.5 98.3L324.7 99.2L328.1 100.6L331.7 102.7L334.4 104.9L336.9 108L338.5 110.9L339.6 114.5L340 117.7L339.7 121L338.7 124.6L337.2 127.6L334.8 130.7L332.2 133L328.7 135.2L324.7 136.8L320.5 137.7L316.8 138L312.5 137.8L308.3 136.9L304.3 135.6L300.6 133.8L297 131.4L293.6 128.4L291.2 125.4"/>
  <path class="f2" d="M340 122L336.7 114.7L343.3 114.7Z"/>
  <path class="s2" d="M284.8 110.6L282.4 107.6L279 104.6L275.4 102.2L271.7 100.4L267.7 99.1L263.5 98.2L259.2 98L255.5 98.3L251.3 99.2L247.9 100.6L244.3 102.7L241.6 104.9L239.1 108L237.5 110.9L236.4 114.5L236 117.7L236.3 121L237.3 124.6L238.8 127.6L241.2 130.7L243.8 133L247.3 135.2L251.3 136.8L255.5 137.7L259.2 138L263.5 137.8L267.7 136.9L271.7 135.6L275.4 133.8L279 131.4L282.4 128.4L284.8 125.4"/>
  <path class="f2" d="M236 122L232.7 114.7L239.3 114.7Z"/>
  <path class="s2" d="M290.6 110L293.9 104.7L298.3 99.4L303.5 94.8L309 91.1L315.2 87.9L321 85.8L328.2 84.1L334.7 83.4L342.2 83.6L348.5 84.7L354.6 86.6L360.2 89.3L365.3 92.7L369.6 96.8L373.1 101.5L375.8 106.6"/>
  <path class="s2" d="M375.8 129.4L373.1 134.5L369.6 139.2L365.3 143.3L360.2 146.7L354.6 149.4L348.5 151.3L342.2 152.4L334.7 152.6L328.2 151.9L321 150.2L315.2 148.1L309 144.9L303.5 141.2L298.3 136.6L293.9 131.3L290.6 126"/>
  <path class="s2" d="M285.4 110L282.1 104.7L277.7 99.4L272.5 94.8L267 91.1L260.8 87.9L255 85.8L247.8 84.1L241.3 83.4L233.8 83.6L227.5 84.7L221.4 86.6L215.8 89.3L210.7 92.7L206.4 96.8L202.9 101.5L200.2 106.6"/>
  <path class="s2" d="M200.2 129.4L202.9 134.5L206.4 139.2L210.7 143.3L215.8 146.7L221.4 149.4L227.5 151.3L233.8 152.4L241.3 152.6L247.8 151.9L255 150.2L260.8 148.1L267 144.9L272.5 141.2L277.7 136.6L282.1 131.3L285.4 126"/>
  <path class="s2" d="M289.9 109.6L292 104.7L295 99L298.3 93.9L302.5 88.4L307.5 82.9L312.2 78.5L323.1 70.1L334.2 63.7L346.6 58.4L360.1 54.7L374.1 52.8"/>
  <path class="s2" d="M374.1 183.2L360.1 181.3L346.6 177.6L334.2 172.3L323.1 165.9L312.2 157.5L307.5 153.1L302.5 147.6L298.3 142.1L295 137L292 131.3L289.9 126.4"/>
  <path class="s2" d="M286.1 109.6L284 104.7L281 99L277.7 93.9L273.5 88.4L268.5 82.9L263.8 78.5L252.9 70.1L241.8 63.7L229.4 58.4L215.9 54.7L201.9 52.8"/>
  <path class="s2" d="M201.9 183.2L215.9 181.3L229.4 177.6L241.8 172.3L252.9 165.9L263.8 157.5L268.5 153.1L273.5 147.6L277.7 142.1L281 137L284 131.3L286.1 126.4"/>
  <path class="s2" d="M289.3 109.4L291.6 100.7L295 91.4L300 80.7L305.2 71.1L311.7 61L319.4 50.4L328.5 39.5L336.2 31.3"/>
  <path class="s2" d="M336.2 204.7L328.5 196.5L319.4 185.6L311.7 175L305.2 164.9L300 155.3L295 144.6L291.6 135.3L289.3 126.6"/>
  <path class="s2" d="M286.7 109.4L284.4 100.7L281 91.4L276 80.7L270.8 71.1L264.3 61L256.6 50.4L247.5 39.5L239.8 31.3"/>
  <path class="s2" d="M239.8 204.7L247.5 196.5L256.6 185.6L264.3 175L270.8 164.9L276 155.3L281 144.6L284.4 135.3L286.7 126.6"/>
  <path class="s1" d="M288 130L288 112.7"/>
  <path class="f1" d="M288 105L292.5 115L283.5 115Z"/>
  <text class="ti" x="297" y="104">p</text>
  <path class="s2" d="M479.2 110L481.1 105.6L483.7 101.7L486.9 98.6L490.4 96.3L494.1 95L498.1 94.8L501.6 95.6L504.4 97.6L506.3 100.3L506.9 103.7L506.2 107.2L504 110.7L501 113.4L497 115.6L492.6 116.9L487 117.8"/>
  <path class="f2" d="M505.4 98.7L498.5 94.6L503.9 90.9Z"/>
  <path class="s2" d="M479.2 126L481.1 130.4L483.7 134.3L486.9 137.4L490.4 139.7L494.1 141L498.1 141.2L501.6 140.4L504.4 138.4L506.3 135.7L506.9 132.3L506.2 128.8L504 125.3L501 122.6L497 120.4L492.6 119.1L487 118.2"/>
  <path class="f2" d="M505.4 137.3L503.9 145.1L498.5 141.4Z"/>
  <path class="s2" d="M476.8 110L474.9 105.6L472.3 101.7L469.1 98.6L465.6 96.3L461.9 95L457.9 94.8L454.4 95.6L451.6 97.6L449.7 100.3L449.1 103.7L449.8 107.2L452 110.7L455 113.4L459 115.6L463.4 116.9L469 117.8"/>
  <path class="f2" d="M450.6 98.7L452.1 90.9L457.5 94.6Z"/>
  <path class="s2" d="M476.8 126L474.9 130.4L472.3 134.3L469.1 137.4L465.6 139.7L461.9 141L457.9 141.2L454.4 140.4L451.6 138.4L449.7 135.7L449.1 132.3L449.8 128.8L452 125.3L455 122.6L459 120.4L463.4 119.1L469 118.2"/>
  <path class="f2" d="M450.6 137.3L457.5 141.4L452.1 145.1Z"/>
  <path class="s2" d="M478.7 109.7L481 100.8L484.9 92.6L490.1 85.6L496.4 80.1L503.2 76.2L506.7 75L510.8 74.2L514.2 74L518.1 74.4L521.1 75.2L524.4 76.7L527.6 79L529.8 81.6L531.6 85.1L532.4 88.5L532.5 92.1L531.8 95.9L530.2 99.8L528 103.1L525.1 106.3L522.1 108.9L518.3 111.2L513.8 113.4L504.1 116.3L492.4 117.7"/>
  <path class="f2" d="M529.8 81.6L522.9 77.5L528.3 73.8Z"/>
  <path class="s2" d="M478.7 126.3L481 135.2L484.9 143.4L490.1 150.4L496.4 155.9L503.2 159.8L506.7 161L510.8 161.8L514.2 162L518.1 161.6L521.1 160.8L524.4 159.3L527.6 157L529.8 154.4L531.6 150.9L532.4 147.5L532.5 143.9L531.8 140.1L530.2 136.2L528 132.9L525.1 129.7L522.1 127.1L518.3 124.8L513.8 122.6L504.1 119.7L492.4 118.3"/>
  <path class="f2" d="M529.8 154.4L528.3 162.2L522.9 158.5Z"/>
  <path class="s2" d="M477.3 109.7L475 100.8L471.1 92.6L465.9 85.6L459.6 80.1L452.8 76.2L449.3 75L445.2 74.2L441.8 74L437.9 74.4L434.9 75.2L431.6 76.7L428.4 79L426.2 81.6L424.4 85.1L423.6 88.5L423.5 92.1L424.2 95.9L425.8 99.8L428 103.1L430.9 106.3L433.9 108.9L437.7 111.2L442.2 113.4L451.9 116.3L463.6 117.7"/>
  <path class="f2" d="M426.2 81.6L427.7 73.8L433.1 77.5Z"/>
  <path class="s2" d="M477.3 126.3L475 135.2L471.1 143.4L465.9 150.4L459.6 155.9L452.8 159.8L449.3 161L445.2 161.8L441.8 162L437.9 161.6L434.9 160.8L431.6 159.3L428.4 157L426.2 154.4L424.4 150.9L423.6 147.5L423.5 143.9L424.2 140.1L425.8 136.2L428 132.9L430.9 129.7L433.9 127.1L437.7 124.8L442.2 122.6L451.9 119.7L463.6 118.3"/>
  <path class="f2" d="M426.2 154.4L433.1 158.5L427.7 162.2Z"/>
  <path class="s2" d="M478.5 108.9L479.7 100.7L482 91.4L484.8 83.8L488.9 75.4L493.1 68.8L498.6 61.7L504.7 55.5L511.4 50.4L518.4 46.2L525.6 43.1L532.8 41.2L541 40.4L547.8 40.9L554.1 42.5L560.6 45.5L565.5 49.3"/>
  <path class="s2" d="M565.6 92.7L560.2 98.3L554.6 102.7L547.7 106.9L541.2 109.9L533.5 112.6L524.1 114.9L515.3 116.4L503.4 117.5"/>
  <path class="s2" d="M478.5 127.1L479.7 135.3L482 144.6L484.8 152.2L488.9 160.6L493.1 167.2L498.6 174.3L504.7 180.5L511.4 185.6L518.4 189.8L525.6 192.9L532.8 194.8L541 195.6L547.8 195.1L554.1 193.5L560.6 190.5L565.5 186.7"/>
  <path class="s2" d="M565.6 143.3L560.2 137.7L554.6 133.3L547.7 129.1L541.2 126.1L533.5 123.4L524.1 121.1L515.3 119.6L503.4 118.5"/>
  <path class="s2" d="M477.5 108.9L476.3 100.7L474 91.4L471.2 83.8L467.1 75.4L462.9 68.8L457.4 61.7L451.3 55.5L444.6 50.4L437.6 46.2L430.4 43.1L423.2 41.2L415 40.4L408.2 40.9L401.9 42.5L395.4 45.5L390.5 49.3"/>
  <path class="s2" d="M390.4 92.7L395.8 98.3L401.4 102.7L408.3 106.9L414.8 109.9L422.5 112.6L431.9 114.9L440.7 116.4L452.6 117.5"/>
  <path class="s2" d="M477.5 127.1L476.3 135.3L474 144.6L471.2 152.2L467.1 160.6L462.9 167.2L457.4 174.3L451.3 180.5L444.6 185.6L437.6 189.8L430.4 192.9L423.2 194.8L415 195.6L408.2 195.1L401.9 193.5L395.4 190.5L390.5 186.7"/>
  <path class="s2" d="M390.4 143.3L395.8 137.7L401.4 133.3L408.3 129.1L414.8 126.1L422.5 123.4L431.9 121.1L440.7 119.6L452.6 118.5"/>
  <path class="s2" d="M478.3 108L478.9 99.8L480.4 88.8L482.5 78L485.3 67.5L487.8 59.7L491.6 49.6L496.1 39.9L501.1 30.5"/>
  <path class="s2" d="M564.7 112.9L545.6 115.6L528.9 117"/>
  <path class="s2" d="M478.3 128L478.9 136.2L480.4 147.2L482.5 158L485.3 168.5L487.8 176.3L491.6 186.4L496.1 196.1L501.1 205.5"/>
  <path class="s2" d="M564.7 123.1L545.6 120.4L528.9 119"/>
  <path class="s2" d="M477.7 108L477.1 99.8L475.6 88.8L473.5 78L470.7 67.5L468.2 59.7L464.4 49.6L459.9 39.9L454.9 30.5"/>
  <path class="s2" d="M391.3 112.9L410.4 115.6L427.1 117"/>
  <path class="s2" d="M477.7 128L477.1 136.2L475.6 147.2L473.5 158L470.7 168.5L468.2 176.3L464.4 186.4L459.9 196.1L454.9 205.5"/>
  <path class="s2" d="M391.3 123.1L410.4 120.4L427.1 119"/>
  <path class="s2" d="M478.3 101.2L479.1 88.3L480.9 69L483.6 49.9L487.1 31"/>
  <path class="s2" d="M478.3 134.8L479.1 147.7L480.9 167L483.6 186.1L487.1 205"/>
  <path class="s2" d="M477.7 101.2L476.9 88.3L475.1 69L472.4 49.9L468.9 31"/>
  <path class="s2" d="M477.7 134.8L476.9 147.7L475.1 167L472.4 186.1L468.9 205"/>
  <circle class="f2" cx="478.0" cy="109.0" r="5"/>
  <circle class="f2" cx="478.0" cy="127.0" r="5"/>
  <circle class="f1" cx="478.0" cy="118.0" r="5"/>
  <text class="th" x="98" y="232" text-anchor="middle">monopole</text>
  <text class="t2" x="98" y="252" text-anchor="middle">total charge ≠ 0</text>
  <text class="th" x="288" y="232" text-anchor="middle">dipole</text>
  <text class="t2" x="288" y="252" text-anchor="middle">charge 0</text>
  <text class="th" x="478" y="232" text-anchor="middle">quadrupole</text>
  <text class="t2" x="478" y="252" text-anchor="middle">charge 0, dipole 0</text>
  <path class="grid" d="M620.0 30V206M745.0 30V206M620 206.0H745M620 162.0H745M620 118.0H745M620 74.0H745M620 30.0H745"/>
  <path class="axis" d="M620 30V206H745"/>
  <text class="t2" x="620" y="223" text-anchor="middle">1</text>
  <text class="t2" x="745" y="223" text-anchor="middle">10</text>
  <text class="t2" x="613" y="210" text-anchor="end">10⁻⁴</text>
  <text class="t2" x="613" y="166" text-anchor="end">10⁻³</text>
  <text class="t2" x="613" y="122" text-anchor="end">0.01</text>
  <text class="t2" x="613" y="78" text-anchor="end">0.1</text>
  <text class="t2" x="613" y="34" text-anchor="end">1</text>
  <text class="t2" x="682.5" y="242" text-anchor="middle">distance r</text>
  <text class="t2" x="620" y="21">|E|</text>
  <path class="s2" d="M620 30L745 118"/>
  <path class="s1" d="M620 30L745 162"/>
  <path class="s3" d="M620 30L745 206"/>
  <text x="719.049" y="87.2453">r⁻²</text>
  <text x="704.012" y="112.265">r⁻³</text>
  <text x="667.526" y="135.509">r⁻⁴</text>
</svg>
<figcaption>Each time the leading moment cancels, the far field loses one more power of distance. Panels show ideal point multipoles; the graph sets all three equal at r = 1.</figcaption>
</figure>

The dipole matters most, because neutral things often have one. Its field is

$$
\mathbf{E}_{\text{dip}} = \frac{1}{4\pi\varepsilon_0}\,\frac{3(\mathbf{p}\cdot\hat{\mathbf{r}})\hat{\mathbf{r}}-\mathbf{p}}{r^3}
$$

twice as strong on the axis as at the same distance on the equator. In an external field a dipole feels a torque $\mathbf{p}\times\mathbf{E}$ and has energy $-\mathbf{p}\cdot\mathbf{E}$. A net force needs a non-uniform field, $\mathbf{F}=(\mathbf{p}\cdot\nabla)\mathbf{E}$. That is why a charged comb picks up neutral scraps of paper: it polarises them, then pulls the nearer end harder.

**Worked example: water.** A water molecule has $p=6.2\times10^{-30}$ C m. With a sodium ion 0.28 nm away, a typical contact distance, the interaction energy is $-pe/4\pi\varepsilon_0r^2\approx-0.7$ eV, almost thirty times the thermal energy at room temperature. This attraction is why salt dissolves.

## Dielectrics

An insulator has no free charge, but a field still pulls each molecule's positive and negative charge slightly apart, or turns dipoles that already exist. The dipole moment per unit volume is the **polarisation** $\mathbf{P}$. Inside a uniform material neighbouring ends cancel, leaving charge only where $\mathbf{P}$ begins, ends or varies:

$$
\sigma_b = \mathbf{P}\cdot\hat{\mathbf{n}},
\qquad
\rho_b = -\nabla\cdot\mathbf{P}
$$

<figure class="fig fig--wide">
<svg viewBox="0 0 720 270" role="img" aria-label="A charged capacitor in vacuum with eight field lines, and the same charge with a dielectric of constant two inserted: bound charges on the slab faces terminate half the lines so the field inside is halved.">
  <rect class="f2" x="40.0" y="40.0" width="280.0" height="10.0"/>
  <rect class="f1" x="40.0" y="200.0" width="280.0" height="10.0"/>
  <text class="th" x="58" y="34" text-anchor="middle">+</text>
  <text class="th" x="58" y="228" text-anchor="middle">−</text>
  <path class="s2" d="M58 52L58 191"/>
  <path class="f2" d="M58 198L53.9 188.9L62.1 188.9Z"/>
  <text class="th" x="93" y="34" text-anchor="middle">+</text>
  <text class="th" x="93" y="228" text-anchor="middle">−</text>
  <path class="s2" d="M93 52L93 191"/>
  <path class="f2" d="M93 198L88.9 188.9L97.1 188.9Z"/>
  <text class="th" x="128" y="34" text-anchor="middle">+</text>
  <text class="th" x="128" y="228" text-anchor="middle">−</text>
  <path class="s2" d="M128 52L128 191"/>
  <path class="f2" d="M128 198L123.9 188.9L132.1 188.9Z"/>
  <text class="th" x="163" y="34" text-anchor="middle">+</text>
  <text class="th" x="163" y="228" text-anchor="middle">−</text>
  <path class="s2" d="M163 52L163 191"/>
  <path class="f2" d="M163 198L158.9 188.9L167.1 188.9Z"/>
  <text class="th" x="198" y="34" text-anchor="middle">+</text>
  <text class="th" x="198" y="228" text-anchor="middle">−</text>
  <path class="s2" d="M198 52L198 191"/>
  <path class="f2" d="M198 198L193.9 188.9L202.1 188.9Z"/>
  <text class="th" x="233" y="34" text-anchor="middle">+</text>
  <text class="th" x="233" y="228" text-anchor="middle">−</text>
  <path class="s2" d="M233 52L233 191"/>
  <path class="f2" d="M233 198L228.9 188.9L237.1 188.9Z"/>
  <text class="th" x="268" y="34" text-anchor="middle">+</text>
  <text class="th" x="268" y="228" text-anchor="middle">−</text>
  <path class="s2" d="M268 52L268 191"/>
  <path class="f2" d="M268 198L263.9 188.9L272.1 188.9Z"/>
  <text class="th" x="303" y="34" text-anchor="middle">+</text>
  <text class="th" x="303" y="228" text-anchor="middle">−</text>
  <path class="s2" d="M303 52L303 191"/>
  <path class="f2" d="M303 198L298.9 188.9L307.1 188.9Z"/>
  <rect class="f2" x="400.0" y="40.0" width="280.0" height="10.0"/>
  <rect class="f1" x="400.0" y="200.0" width="280.0" height="10.0"/>
  <rect class="w3" x="400.0" y="66.0" width="280.0" height="118.0"/>
  <text class="th" x="418" y="34" text-anchor="middle">+</text>
  <text class="th" x="418" y="228" text-anchor="middle">−</text>
  <path class="s2" d="M418 52L418 191"/>
  <path class="f2" d="M418 198L413.9 188.9L422.1 188.9Z"/>
  <text class="th" x="453" y="34" text-anchor="middle">+</text>
  <text class="th" x="453" y="228" text-anchor="middle">−</text>
  <path class="s2" d="M453 52L453 58.4"/>
  <path class="f2" d="M453 64L449.7 56.7L456.3 56.7Z"/>
  <path class="s2" d="M453 186L453 192.4"/>
  <path class="f2" d="M453 198L449.7 190.7L456.3 190.7Z"/>
  <text class="th" x="453" y="79" text-anchor="middle">−</text>
  <text class="th" x="453" y="180" text-anchor="middle">+</text>
  <text class="th" x="488" y="34" text-anchor="middle">+</text>
  <text class="th" x="488" y="228" text-anchor="middle">−</text>
  <path class="s2" d="M488 52L488 191"/>
  <path class="f2" d="M488 198L483.9 188.9L492.1 188.9Z"/>
  <text class="th" x="523" y="34" text-anchor="middle">+</text>
  <text class="th" x="523" y="228" text-anchor="middle">−</text>
  <path class="s2" d="M523 52L523 58.4"/>
  <path class="f2" d="M523 64L519.7 56.7L526.3 56.7Z"/>
  <path class="s2" d="M523 186L523 192.4"/>
  <path class="f2" d="M523 198L519.7 190.7L526.3 190.7Z"/>
  <text class="th" x="523" y="79" text-anchor="middle">−</text>
  <text class="th" x="523" y="180" text-anchor="middle">+</text>
  <text class="th" x="558" y="34" text-anchor="middle">+</text>
  <text class="th" x="558" y="228" text-anchor="middle">−</text>
  <path class="s2" d="M558 52L558 191"/>
  <path class="f2" d="M558 198L553.9 188.9L562.1 188.9Z"/>
  <text class="th" x="593" y="34" text-anchor="middle">+</text>
  <text class="th" x="593" y="228" text-anchor="middle">−</text>
  <path class="s2" d="M593 52L593 58.4"/>
  <path class="f2" d="M593 64L589.7 56.7L596.3 56.7Z"/>
  <path class="s2" d="M593 186L593 192.4"/>
  <path class="f2" d="M593 198L589.7 190.7L596.3 190.7Z"/>
  <text class="th" x="593" y="79" text-anchor="middle">−</text>
  <text class="th" x="593" y="180" text-anchor="middle">+</text>
  <text class="th" x="628" y="34" text-anchor="middle">+</text>
  <text class="th" x="628" y="228" text-anchor="middle">−</text>
  <path class="s2" d="M628 52L628 191"/>
  <path class="f2" d="M628 198L623.9 188.9L632.1 188.9Z"/>
  <text class="th" x="663" y="34" text-anchor="middle">+</text>
  <text class="th" x="663" y="228" text-anchor="middle">−</text>
  <path class="s2" d="M663 52L663 58.4"/>
  <path class="f2" d="M663 64L659.7 56.7L666.3 56.7Z"/>
  <path class="s2" d="M663 186L663 192.4"/>
  <path class="f2" d="M663 198L659.7 190.7L666.3 190.7Z"/>
  <text class="th" x="663" y="79" text-anchor="middle">−</text>
  <text class="th" x="663" y="180" text-anchor="middle">+</text>
  <ellipse class="box" cx="453.0" cy="99.0" rx="7.5" ry="13"/>
  <text class="t2" x="453" y="97.5" text-anchor="middle">−</text>
  <text class="t2" x="453" y="109" text-anchor="middle">+</text>
  <ellipse class="box" cx="453.0" cy="127.0" rx="7.5" ry="13"/>
  <text class="t2" x="453" y="125.5" text-anchor="middle">−</text>
  <text class="t2" x="453" y="137" text-anchor="middle">+</text>
  <ellipse class="box" cx="453.0" cy="155.0" rx="7.5" ry="13"/>
  <text class="t2" x="453" y="153.5" text-anchor="middle">−</text>
  <text class="t2" x="453" y="165" text-anchor="middle">+</text>
  <ellipse class="box" cx="523.0" cy="99.0" rx="7.5" ry="13"/>
  <text class="t2" x="523" y="97.5" text-anchor="middle">−</text>
  <text class="t2" x="523" y="109" text-anchor="middle">+</text>
  <ellipse class="box" cx="523.0" cy="127.0" rx="7.5" ry="13"/>
  <text class="t2" x="523" y="125.5" text-anchor="middle">−</text>
  <text class="t2" x="523" y="137" text-anchor="middle">+</text>
  <ellipse class="box" cx="523.0" cy="155.0" rx="7.5" ry="13"/>
  <text class="t2" x="523" y="153.5" text-anchor="middle">−</text>
  <text class="t2" x="523" y="165" text-anchor="middle">+</text>
  <ellipse class="box" cx="593.0" cy="99.0" rx="7.5" ry="13"/>
  <text class="t2" x="593" y="97.5" text-anchor="middle">−</text>
  <text class="t2" x="593" y="109" text-anchor="middle">+</text>
  <ellipse class="box" cx="593.0" cy="127.0" rx="7.5" ry="13"/>
  <text class="t2" x="593" y="125.5" text-anchor="middle">−</text>
  <text class="t2" x="593" y="137" text-anchor="middle">+</text>
  <ellipse class="box" cx="593.0" cy="155.0" rx="7.5" ry="13"/>
  <text class="t2" x="593" y="153.5" text-anchor="middle">−</text>
  <text class="t2" x="593" y="165" text-anchor="middle">+</text>
  <ellipse class="box" cx="663.0" cy="99.0" rx="7.5" ry="13"/>
  <text class="t2" x="663" y="97.5" text-anchor="middle">−</text>
  <text class="t2" x="663" y="109" text-anchor="middle">+</text>
  <ellipse class="box" cx="663.0" cy="127.0" rx="7.5" ry="13"/>
  <text class="t2" x="663" y="125.5" text-anchor="middle">−</text>
  <text class="t2" x="663" y="137" text-anchor="middle">+</text>
  <ellipse class="box" cx="663.0" cy="155.0" rx="7.5" ry="13"/>
  <text class="t2" x="663" y="153.5" text-anchor="middle">−</text>
  <text class="t2" x="663" y="165" text-anchor="middle">+</text>
  <text x="180" y="257" text-anchor="middle">vacuum: E = σ/ε₀</text>
  <text x="540" y="257" text-anchor="middle">κ = 2, same free charge: E = σ/(2ε₀)</text>
</svg>
<figcaption>The induced dipoles leave a layer of bound charge on each face of the slab. Here it cancels half of the free charge, so half of the lines stop at the surface and the field inside halves.</figcaption>
</figure>

Bound charge is real charge and produces field like any other. To avoid having to know it in advance, define $\mathbf{D}=\varepsilon_0\mathbf{E}+\mathbf{P}$, whose divergence is the *free* charge alone, $\nabla\cdot\mathbf{D}=\rho_f$. In a linear material $\mathbf{P}=\varepsilon_0\chi_e\mathbf{E}$, so

$$
\mathbf{D} = \varepsilon\,\mathbf{E},
\qquad
\varepsilon = \kappa\varepsilon_0,
\qquad
\kappa = 1+\chi_e
$$

| Material (room temperature, low frequency) | $\kappa$, approximate |
|---|---|
| Vacuum | 1 exactly |
| Dry air, 1 atm | 1.0005 |
| PTFE | 2.1 |
| Fused silica | 3.8 |
| Silicon | 11.7 |
| Water, 25 °C | 78 |
| Barium titanate ceramics | 1000 and above |

> **What is held fixed?** Slide a slab of constant $\kappa$ into a capacitor. If the plates are isolated, $Q$ is fixed: $E$, $V$ and the stored energy all fall by $\kappa$, and the slab is pulled in. If a battery holds $V$ fixed, $E$ is unchanged and $Q$ and the stored energy rise by $\kappa$. The slab is still pulled in, with the battery supplying both the work and the extra energy.
{: .warning }

$\mathbf{D}$ is a convenience, not a replacement for $\mathbf{E}$. Its curl need not vanish, so it is not fixed by the free charge alone unless symmetry helps. $\mathbf{E}$ is what acts on charges.

## Magnetic force

Steady currents are the sources of static magnetic fields, and moving charges are what feel them:

$$
\mathbf{F} = q\,\mathbf{v}\times\mathbf{B},
\qquad
d\mathbf{F} = I\,d\boldsymbol{\ell}\times\mathbf{B}
$$

The force is perpendicular to the velocity, so it does no work. In a uniform field a charge circles with radius and angular frequency

$$
r = \frac{p_\perp}{|q|B},
\qquad
\omega_c = \frac{|q|B}{m}
$$

while drifting freely along $\mathbf{B}$. The frequency does not depend on speed until relativity matters, which is what makes the cyclotron work. The radius measures momentum, which is how particle detectors use it.

## The Biot–Savart law

The magnetic counterpart of Coulomb's law gives the field of a current element:

$$
\mathbf{B}(\mathbf{r}) = \frac{\mu_0}{4\pi}\int \frac{I\,d\boldsymbol{\ell}'\times(\mathbf{r}-\mathbf{r}')}{|\mathbf{r}-\mathbf{r}'|^3}
$$

It is also inverse-square, but the cross product makes the field circulate around the current instead of pointing away from it. Point the right thumb along $I$ and the fingers curl along $\mathbf{B}$.

**Worked example: a loop.** For a circular loop of radius $a$, the geometry is that of the charged ring with the axial component surviving instead:

$$
B_z = \frac{\mu_0 I a^2}{2(a^2+z^2)^{3/2}}
$$

A loop of radius 5 cm carrying 1 A gives 12.6 µT at its centre, less than the Earth's field. Useful fields need many turns, iron, or superconductors. Far away the result becomes $\mu_0m/2\pi z^3$ with $m=I\pi a^2$, the axial field of a dipole.

## Ampère's law

For steady currents the circulation of $\mathbf{B}$ counts the current through the loop:

$$
\oint_C\mathbf{B}\cdot d\boldsymbol{\ell} = \mu_0I_{\text{enc}},
\qquad
\nabla\times\mathbf{B} = \mu_0\mathbf{J}
$$

As with Gauss's law, it gives the field directly only when symmetry makes the integral trivial:

| Current | Field |
|---|---|
| Long straight wire | $\mu_0I/2\pi r$ outside; $\mu_0Ir/2\pi R^2$ inside a uniform wire of radius $R$ |
| Long solenoid, $n$ turns per metre | $\mu_0nI$ inside, zero outside |
| Toroid, $N$ turns | $\mu_0NI/2\pi r$ inside the core, zero outside |
| Sheet, $K$ amperes per metre of width | $\mu_0K/2$ on each side, in opposite directions |

A wire carrying 1 A produces 20 µT at a distance of 1 cm. Two parallel wires carrying $I_1$ and $I_2$ a distance $d$ apart feel a force per metre $\mu_0I_1I_2/2\pi d$, attractive when the currents run the same way. At 100 A and 5 cm that is 0.04 N/m; in a short circuit at 10 kA it is ten thousand times larger, enough to bend busbars.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 400" role="img" aria-label="Computed field lines of a finite solenoid, dense and parallel inside and spread out outside, above a graph of the axial field, which is nearly flat inside and falls to half its central value at the ends of a long coil.">
  <rect class="w4" x="200.0" y="85.0" width="320.0" height="80.0"/>
  <path class="s1" d="M48 98.5L94.8 106.6L137.1 113.3L168.3 117.6L192.9 120L210.7 121L233 121.5L360 121.8L487 121.5L509.3 121L527.1 120L551.7 117.6L582.9 113.3L625.2 106.6L672 98.5"/>
  <path class="f1" d="M364 121.8L355.8 125.5L355.8 118.1Z"/>
  <path class="s1" d="M48 151.5L94.8 143.4L137.1 136.7L168.3 132.4L192.9 130L210.7 129L233 128.5L360 128.2L487 128.5L509.3 129L527.1 130L551.7 132.4L582.9 136.7L625.2 143.4L672 151.5"/>
  <path class="f1" d="M364 128.2L355.8 131.9L355.8 124.5Z"/>
  <path class="s1" d="M48 54.8L93.3 76.1L132.2 92.7L164.9 105L177.3 108.8L190.6 112.1L210.7 115.1L235.2 116.3L275.3 116.9L360 117L444.7 116.9L484.8 116.3L509.3 115.1L529.4 112.1L542.7 108.8L555.1 105L587.8 92.7L626.7 76.1L672 54.8"/>
  <path class="f1" d="M364 117L355.8 120.7L355.8 113.3Z"/>
  <path class="s1" d="M48 195.2L93.3 173.9L132.2 157.3L164.9 145L177.3 141.2L190.6 137.9L210.7 134.9L235.2 133.7L275.3 133.1L360 133L444.7 133.1L484.8 133.7L509.3 134.9L529.4 137.9L542.7 141.2L555.1 145L587.8 157.3L626.7 173.9L672 195.2"/>
  <path class="f1" d="M364 133L355.8 136.7L355.8 129.3Z"/>
  <path class="s1" d="M80.5 5L97.9 23.9L114.2 40.5L131.6 57.2L147.7 71.6L162.7 83.9L173.4 91.6L184.3 98.3L195.1 103.2L204 105.9L212.9 107.6L224.1 108.8L237.4 109.6L277.5 110.4L360 110.6L442.5 110.4L482.6 109.6L495.9 108.8L507.1 107.6L516 105.9L524.9 103.2L535.7 98.3L546.6 91.6L557.3 83.9L572.3 71.6L588.4 57.2L605.8 40.5L622.1 23.9L639.5 5"/>
  <path class="f1" d="M364 110.6L355.8 114.3L355.8 106.9Z"/>
  <path class="s1" d="M80.5 245L97.9 226.1L114.2 209.5L131.6 192.8L147.7 178.4L162.7 166.1L173.4 158.4L184.3 151.7L195.1 146.8L204 144.1L212.9 142.4L224.1 141.2L237.4 140.4L277.5 139.6L360 139.4L442.5 139.6L482.6 140.4L495.9 141.2L507.1 142.4L516 144.1L524.9 146.8L535.7 151.7L546.6 158.4L557.3 166.1L572.3 178.4L588.4 192.8L605.8 209.5L622.1 226.1L639.5 245"/>
  <path class="f1" d="M364 139.4L355.8 143.1L355.8 135.7Z"/>
  <path class="s1" d="M155.1 5L160.5 21.7L167.1 39.4L174.1 56.1L180.5 69.4L185.5 78.3L191 86.1L196.4 91.6L201.8 95.1L208.5 97.7L217.4 99.5L239.7 101.6L275.3 102.6L353.3 103L433.5 102.7L478.1 101.7L491.5 100.9L502.6 99.5L511.5 97.7L518.2 95.1L523.6 91.6L529 86.1L534.5 78.3L539.5 69.4L545.9 56.1L552.9 39.4L559.5 21.7L564.9 5"/>
  <path class="f1" d="M364 103L355.8 106.7L355.8 99.3Z"/>
  <path class="s1" d="M155.1 245L160.5 228.3L167.1 210.6L174.1 193.9L180.5 180.6L185.5 171.7L191 163.9L196.4 158.4L201.8 154.9L208.5 152.3L217.4 150.5L239.7 148.4L275.3 147.4L353.3 147L433.5 147.3L478.1 148.3L491.5 149.1L502.6 150.5L511.5 152.3L518.2 154.9L523.6 158.4L529 163.9L534.5 171.7L539.5 180.6L545.9 193.9L552.9 210.6L559.5 228.3L564.9 245"/>
  <path class="f1" d="M364 147L355.8 150.7L355.8 143.3Z"/>
  <path class="s1" d="M218.4 5L214.3 19.4L210.7 34.7L203 77.2L202.8 83.9L204.4 87.2L206.2 88.6L208.5 89.4L215.1 90L224.1 92.1L239.7 93.5L255.3 94.2L304.3 95L368.9 95.1L446.9 94.6L480.3 93.5L495.9 92.1L504.9 90L511.5 89.4L514.2 88.3L516.3 86.1L517.2 83.9L517 77.2L509.3 34.7L505.7 19.4L501.6 5"/>
  <path class="f1" d="M364 95L355.8 98.7L355.8 91.3Z"/>
  <path class="s1" d="M218.4 245L214.3 230.6L210.7 215.3L203 172.8L202.8 166.1L203.7 163.9L205.8 161.7L208.5 160.6L215.1 160L224.1 157.9L239.7 156.5L273.1 155.4L351.1 154.9L415.7 155L464.7 155.8L480.3 156.5L495.9 157.9L504.9 160L511.5 160.6L513.8 161.4L515.6 162.8L517.2 166.1L517 172.8L509.3 215.3L505.7 230.6L501.6 245"/>
  <path class="f1" d="M364 155L355.8 158.7L355.8 151.3Z"/>
  <circle class="box" cx="208.0" cy="85.0" r="5.5"/>
  <circle class="f4" cx="208.0" cy="85.0" r="1.8"/>
  <circle class="box" cx="208.0" cy="165.0" r="5.5"/>
  <path class="edge" d="M205.0 162.0l6 6m0 -6l-6 6"/>
  <circle class="box" cx="224.0" cy="85.0" r="5.5"/>
  <circle class="f4" cx="224.0" cy="85.0" r="1.8"/>
  <circle class="box" cx="224.0" cy="165.0" r="5.5"/>
  <path class="edge" d="M221.0 162.0l6 6m0 -6l-6 6"/>
  <circle class="box" cx="240.0" cy="85.0" r="5.5"/>
  <circle class="f4" cx="240.0" cy="85.0" r="1.8"/>
  <circle class="box" cx="240.0" cy="165.0" r="5.5"/>
  <path class="edge" d="M237.0 162.0l6 6m0 -6l-6 6"/>
  <circle class="box" cx="256.0" cy="85.0" r="5.5"/>
  <circle class="f4" cx="256.0" cy="85.0" r="1.8"/>
  <circle class="box" cx="256.0" cy="165.0" r="5.5"/>
  <path class="edge" d="M253.0 162.0l6 6m0 -6l-6 6"/>
  <circle class="box" cx="272.0" cy="85.0" r="5.5"/>
  <circle class="f4" cx="272.0" cy="85.0" r="1.8"/>
  <circle class="box" cx="272.0" cy="165.0" r="5.5"/>
  <path class="edge" d="M269.0 162.0l6 6m0 -6l-6 6"/>
  <circle class="box" cx="288.0" cy="85.0" r="5.5"/>
  <circle class="f4" cx="288.0" cy="85.0" r="1.8"/>
  <circle class="box" cx="288.0" cy="165.0" r="5.5"/>
  <path class="edge" d="M285.0 162.0l6 6m0 -6l-6 6"/>
  <circle class="box" cx="304.0" cy="85.0" r="5.5"/>
  <circle class="f4" cx="304.0" cy="85.0" r="1.8"/>
  <circle class="box" cx="304.0" cy="165.0" r="5.5"/>
  <path class="edge" d="M301.0 162.0l6 6m0 -6l-6 6"/>
  <circle class="box" cx="320.0" cy="85.0" r="5.5"/>
  <circle class="f4" cx="320.0" cy="85.0" r="1.8"/>
  <circle class="box" cx="320.0" cy="165.0" r="5.5"/>
  <path class="edge" d="M317.0 162.0l6 6m0 -6l-6 6"/>
  <circle class="box" cx="336.0" cy="85.0" r="5.5"/>
  <circle class="f4" cx="336.0" cy="85.0" r="1.8"/>
  <circle class="box" cx="336.0" cy="165.0" r="5.5"/>
  <path class="edge" d="M333.0 162.0l6 6m0 -6l-6 6"/>
  <circle class="box" cx="352.0" cy="85.0" r="5.5"/>
  <circle class="f4" cx="352.0" cy="85.0" r="1.8"/>
  <circle class="box" cx="352.0" cy="165.0" r="5.5"/>
  <path class="edge" d="M349.0 162.0l6 6m0 -6l-6 6"/>
  <circle class="box" cx="368.0" cy="85.0" r="5.5"/>
  <circle class="f4" cx="368.0" cy="85.0" r="1.8"/>
  <circle class="box" cx="368.0" cy="165.0" r="5.5"/>
  <path class="edge" d="M365.0 162.0l6 6m0 -6l-6 6"/>
  <circle class="box" cx="384.0" cy="85.0" r="5.5"/>
  <circle class="f4" cx="384.0" cy="85.0" r="1.8"/>
  <circle class="box" cx="384.0" cy="165.0" r="5.5"/>
  <path class="edge" d="M381.0 162.0l6 6m0 -6l-6 6"/>
  <circle class="box" cx="400.0" cy="85.0" r="5.5"/>
  <circle class="f4" cx="400.0" cy="85.0" r="1.8"/>
  <circle class="box" cx="400.0" cy="165.0" r="5.5"/>
  <path class="edge" d="M397.0 162.0l6 6m0 -6l-6 6"/>
  <circle class="box" cx="416.0" cy="85.0" r="5.5"/>
  <circle class="f4" cx="416.0" cy="85.0" r="1.8"/>
  <circle class="box" cx="416.0" cy="165.0" r="5.5"/>
  <path class="edge" d="M413.0 162.0l6 6m0 -6l-6 6"/>
  <circle class="box" cx="432.0" cy="85.0" r="5.5"/>
  <circle class="f4" cx="432.0" cy="85.0" r="1.8"/>
  <circle class="box" cx="432.0" cy="165.0" r="5.5"/>
  <path class="edge" d="M429.0 162.0l6 6m0 -6l-6 6"/>
  <circle class="box" cx="448.0" cy="85.0" r="5.5"/>
  <circle class="f4" cx="448.0" cy="85.0" r="1.8"/>
  <circle class="box" cx="448.0" cy="165.0" r="5.5"/>
  <path class="edge" d="M445.0 162.0l6 6m0 -6l-6 6"/>
  <circle class="box" cx="464.0" cy="85.0" r="5.5"/>
  <circle class="f4" cx="464.0" cy="85.0" r="1.8"/>
  <circle class="box" cx="464.0" cy="165.0" r="5.5"/>
  <path class="edge" d="M461.0 162.0l6 6m0 -6l-6 6"/>
  <circle class="box" cx="480.0" cy="85.0" r="5.5"/>
  <circle class="f4" cx="480.0" cy="85.0" r="1.8"/>
  <circle class="box" cx="480.0" cy="165.0" r="5.5"/>
  <path class="edge" d="M477.0 162.0l6 6m0 -6l-6 6"/>
  <circle class="box" cx="496.0" cy="85.0" r="5.5"/>
  <circle class="f4" cx="496.0" cy="85.0" r="1.8"/>
  <circle class="box" cx="496.0" cy="165.0" r="5.5"/>
  <path class="edge" d="M493.0 162.0l6 6m0 -6l-6 6"/>
  <circle class="box" cx="512.0" cy="85.0" r="5.5"/>
  <circle class="f4" cx="512.0" cy="85.0" r="1.8"/>
  <circle class="box" cx="512.0" cy="165.0" r="5.5"/>
  <path class="edge" d="M509.0 162.0l6 6m0 -6l-6 6"/>
  <path class="grid" d="M200.0 275V360M360.0 275V360M520.0 275V360M48.0 360.0H672.0M48.0 321.4H672.0M48.0 282.7H672.0"/>
  <path class="axis" d="M48.0 275V360H672.0"/>
  <text class="t2" x="200" y="377" text-anchor="middle">end</text>
  <text class="t2" x="360" y="377" text-anchor="middle">centre</text>
  <text class="t2" x="520" y="377" text-anchor="middle">end</text>
  <text class="t2" x="41" y="364" text-anchor="end">0</text>
  <text class="t2" x="41" y="325.4" text-anchor="end">0.5</text>
  <text class="t2" x="41" y="286.7" text-anchor="end">1</text>
  <text class="t2" x="48" y="266">axial field B(z) / μ₀nI</text>
  <path class="s1" d="M48 358.9L91.8 357.8L121 356L141.9 353.4L150.3 351.7L158.6 349.4L164.9 347.1L171.1 344.2L181.6 337.8L192 329.2L210.8 311.6L217 306.6L223.3 302.3L229.6 298.8L235.8 296L242.1 293.8L250.4 291.5L267.1 288.6L290.1 286.6L319.3 285.5L359 285L398.6 285.4L429.9 286.6L452.9 288.6L469.6 291.5L477.9 293.8L484.2 296L490.4 298.8L496.7 302.3L503 306.6L509.2 311.6L528 329.2L538.4 337.8L548.9 344.2L555.1 347.1L561.4 349.4L569.7 351.7L578.1 353.4L599 356L628.2 357.8L672 358.9"/>
</svg>
<figcaption>Dots: current toward you; crosses: away. Computed for a coil four times as long as it is wide. The field is nearly uniform inside, and at each open end it has already dropped to one half because half of the coil is missing.</figcaption>
</figure>

With $n=1000$ turns per metre and 5 A the central field is 6.3 mT. The exact on-axis result, from summing loops, is

$$
B = \frac{\mu_0nI}{2}\left(\cos\theta_1+\cos\theta_2\right)
$$

where $\theta_1$ and $\theta_2$ are the angles between the axis and the lines from the observation point to the rim at each end. At one end of a long coil one cosine is zero, which gives the factor of one half.

## The vector potential

Since $\nabla\cdot\mathbf{B}=0$, the magnetic field can always be written as a curl:

$$
\mathbf{B} = \nabla\times\mathbf{A},
\qquad
\mathbf{A}(\mathbf{r}) = \frac{\mu_0}{4\pi}\int\frac{\mathbf{J}(\mathbf{r}')}{|\mathbf{r}-\mathbf{r}'|}\,d^3r'
$$

The integral has the same form as the one for $V$, one component at a time, and assumes the choice $\nabla\cdot\mathbf{A}=0$. That choice is allowed because adding any gradient to $\mathbf{A}$ leaves $\mathbf{B}$ unchanged; see [gauge freedom](maxwell-and-waves.html#gauge-freedom).

The circulation of $\mathbf{A}$ around a loop equals the magnetic flux through it. Outside a long solenoid of radius $R$ this gives $A_\phi=\mu_0nIR^2/2r$ even though $\mathbf{B}=0$ there. Classically nothing can detect it. In quantum mechanics an electron passing around the solenoid picks up a phase proportional to the enclosed flux, the Aharonov–Bohm effect, so $\mathbf{A}$ is more than a calculating device.

## Magnetic dipoles and materials

A small current loop has **magnetic moment** $\mathbf{m}=I\mathbf{A}_{\text{loop}}$ (current times area, along the normal). Its far field has exactly the form of the electric dipole field, with $\mathbf{p}/\varepsilon_0$ replaced by $\mu_0\mathbf{m}$. Its torque is $\mathbf{m}\times\mathbf{B}$ and its energy of orientation $-\mathbf{m}\cdot\mathbf{B}$.

In matter the moments come from electron spin and orbital motion. The moment per unit volume is the **magnetisation** $\mathbf{M}$, equivalent to bound currents $\mathbf{J}_b=\nabla\times\mathbf{M}$ in the bulk and $\mathbf{K}_b=\mathbf{M}\times\hat{\mathbf{n}}$ on the surface. A uniformly magnetised rod is therefore, field for field, a solenoid. Defining $\mathbf{H}=\mathbf{B}/\mu_0-\mathbf{M}$ leaves only the free current, $\nabla\times\mathbf{H}=\mathbf{J}_f$, and in linear materials $\mathbf{B}=\mu_0(1+\chi_m)\mathbf{H}=\mu_0\mu_r\mathbf{H}$.

| Class | $\chi_m$ | Mechanism | Examples |
|---|---|---|---|
| Diamagnetic | about $-10^{-5}$ | induced moments oppose the field; present in everything | water, copper, graphite (stronger) |
| Paramagnetic | $10^{-5}$ to $10^{-2}$ | existing moments partly align; weakens with temperature | aluminium, liquid oxygen |
| Ferromagnetic | up to $10^{5}$, not constant | exchange interaction aligns neighbouring spins into domains | iron, nickel, cobalt |
| Superconductor | $-1$ | surface currents expel the field (Meissner effect) | niobium, lead when cold |

The alignment in a ferromagnet is not caused by magnetic forces between the moments, which are about a thousand times too weak. It is an electrostatic effect combined with the Pauli principle.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 330" role="img" aria-label="Magnetic hysteresis loops: a wide loop for a hard magnet with remanence and coercivity marked, and a narrow loop for a soft magnetic material.">
  <path class="grid" d="M60.0 30V280M160.0 30V280M260.0 30V280M360.0 30V280M460.0 30V280M560.0 30V280M660.0 30V280M60 274.0H660M60 214.5H660M60 155.0H660M60 95.5H660M60 36.0H660"/>
  <path class="axis" d="M60 30V280H660"/>
  <text class="t2" x="60" y="297" text-anchor="middle">-300</text>
  <text class="t2" x="160" y="297" text-anchor="middle">-200</text>
  <text class="t2" x="260" y="297" text-anchor="middle">-100</text>
  <text class="t2" x="360" y="297" text-anchor="middle">0</text>
  <text class="t2" x="460" y="297" text-anchor="middle">100</text>
  <text class="t2" x="560" y="297" text-anchor="middle">200</text>
  <text class="t2" x="660" y="297" text-anchor="middle">300</text>
  <text class="t2" x="53" y="278" text-anchor="end">-2</text>
  <text class="t2" x="53" y="218.5" text-anchor="end">-1</text>
  <text class="t2" x="53" y="159" text-anchor="end">0</text>
  <text class="t2" x="53" y="99.5" text-anchor="end">1</text>
  <text class="t2" x="53" y="40" text-anchor="end">2</text>
  <text class="t2" x="360" y="316" text-anchor="middle">applied field H (kA/m)</text>
  <text class="t2" x="60" y="21">flux density B (T)</text>
  <path class="axis" d="M360.0 30V280M60 155.0H660"/>
  <path class="s2" d="M660 33.5L537 43.9L460.8 51.6L435.1 55L415.1 58.3L399.7 61.8L387.8 65.7L378.7 70.3L375 73L371.8 76L369.1 79.3L366.8 83L364.8 87.3L363.2 92.2L360.8 103.2L359.1 117.9L358.2 135.5L356.6 185.3L355.6 198.3L354.1 209.2L351.5 219.8L347.9 228.2L345.6 231.6L343 234.8L336.5 240L331.8 242.7L326.3 245.1L312.5 249.4L293.9 253.2L269.2 256.9L236.4 260.8L193 265.1L60 276.5L183 266.1L259.2 258.4L284.9 255L304.9 251.7L320.3 248.2L332.2 244.3L341.3 239.7L345 237L348.2 234L350.9 230.7L353.2 227L355.2 222.7L356.8 217.8L359.2 206.8L360.9 192.1L361.8 174.5L363.4 124.7L364.4 111.7L365.9 100.8L368.5 90.2L372.1 81.8L374.4 78.4L377 75.2L383.5 70L388.2 67.3L393.7 64.9L407.5 60.6L426.1 56.8L450.8 53.1L483.6 49.2L527 44.9L660 33.5"/>
  <path class="s1" d="M660 37.9L552.3 46.4L512.2 50.4L476.2 54.6L446.1 58.8L421.9 63.1L402.7 67.6L387.4 72.5L377.6 77L369.2 82.1L361.9 88L355.3 95.2L349.7 102.8L344.2 112L338.7 122.7L320.1 161.7L313 174.4L305.7 185.6L296.4 197.4L286.3 208L275.2 217.3L263 225.7L247.9 233.8L230.9 241L211.6 247.3L189.7 252.9L164.8 258L135.7 262.7L101.4 267.3L60 272L169 263.4L208.3 259.5L243.7 255.4L273.8 251.2L298.1 246.9L317.3 242.4L332.6 237.5L342.4 233L350.8 227.9L358.1 222L364.7 214.8L370.3 207.2L375.8 198L381.3 187.3L399.9 148.3L407 135.6L414.3 124.4L423.6 112.6L433.7 102L444.8 92.7L457 84.3L472.1 76.2L489.1 69L508.4 62.7L530.3 57.1L555.2 52L584.3 47.3L618.6 42.7L660 38"/>
  <path class="s1 dash" d="M360 155L363.8 153.6L367.6 151.6L375.6 145.6L382.7 138.7L407.3 113L416.6 104.6L426 97.1L436.2 90.1L447 83.7L458.6 77.9L471.1 72.6L486.5 67.1L503.5 62.2L522.3 57.6L543.2 53.4L566.7 49.5L593.4 45.6L660 37.9"/>
  <circle class="f1" cx="360.0" cy="89.9" r="4.5"/>
  <circle class="f1" cx="323.5" cy="155.0" r="4.5"/>
  <text x="350" y="79.8731" text-anchor="end">remanence</text>
  <text x="313.522" y="146" text-anchor="end">coercivity</text>
  <text x="435" y="130">first magnetisation</text>
  <text x="490" y="190.714">hard: wide loop</text>
  <text x="490" y="211.548">soft: narrow loop</text>
  <path class="edge" d="M487 188.3L381 188.3"/>
  <path class="edge" d="M487 209.2L364 209.2"/>
</svg>
<figcaption>Loops from the Jiles-Atherton model with illustrative parameters. The state depends on history: at H = 0 the hard material holds most of its magnetisation. The enclosed area is energy lost as heat per unit volume per cycle, so transformers want the narrow loop and permanent magnets the wide one.</figcaption>
</figure>

**Worked example: an electromagnet with a gap.** An iron core with mean path 40 cm and $\mu_r=4000$ has a gap $g=2$ mm and is wound with 500 turns carrying 2 A. $B$ is the same in iron and gap, since its flux is continuous and we neglect fringing, so Ampère's law for $\mathbf{H}$ around the core gives

$$
NI = \frac{B}{\mu_0}\left(\frac{\ell}{\mu_r}+g\right)
\quad\Rightarrow\quad
B = \frac{\mu_0\times1000\ \text{A}}{0.1\ \text{mm}+2\ \text{mm}} = 0.60\ \text{T}
$$

Forty centimetres of iron count for as much as 0.1 mm of air. Almost all the current is spent on the gap, which is why motors have small ones. The pull on the pole faces is $B^2/2\mu_0=1.4\times10^5$ Pa, more than one atmosphere. Above about 2 T iron saturates and stops helping.

## Boundary conditions

At a surface the divergence equations fix the normal components and the curl equations the tangential ones ($\hat{\mathbf{n}}$ points from medium 1 to medium 2):

| Electric | Magnetic |
|---|---|
| $D_{2\perp}-D_{1\perp}=\sigma_f$ | $B_{2\perp}=B_{1\perp}$ |
| $\mathbf{E}_{2\parallel}=\mathbf{E}_{1\parallel}$ | $\hat{\mathbf{n}}\times(\mathbf{H}_2-\mathbf{H}_1)=\mathbf{K}_f$ |

These still hold when the fields vary in time, and they are what determines [reflection and refraction](maxwell-and-waves.html#reflection).

## The two theories side by side

| | Electrostatics | Magnetostatics |
|---|---|---|
| Source | charge $\rho$ | steady current $\mathbf{J}$, with $\nabla\cdot\mathbf{J}=0$ |
| Field equations | $\nabla\cdot\mathbf{E}=\rho/\varepsilon_0$, $\nabla\times\mathbf{E}=0$ | $\nabla\cdot\mathbf{B}=0$, $\nabla\times\mathbf{B}=\mu_0\mathbf{J}$ |
| Potential | $\nabla^2V=-\rho/\varepsilon_0$ | $\nabla^2\mathbf{A}=-\mu_0\mathbf{J}$ (with $\nabla\cdot\mathbf{A}=0$) |
| Lines | start and end on charge | never start or end |
| Lowest multipole | charge, $1/r^2$ | dipole, $1/r^3$ |
| Energy density | $\varepsilon_0E^2/2$ | $B^2/2\mu_0$ |
| In matter | field usually reduced, by $\kappa$ | reduced or enhanced, by $\mu_r$ |

The separation is an artefact of standing still. A charge at rest for one observer is a current for another, so $\mathbf{E}$ and $\mathbf{B}$ mix under a change of frame; see [radiation and relativity](radiation.html).

## See also

- [Maxwell's equations and waves](maxwell-and-waves.html): what happens when the sources change with time.
- [Finite elements and fluid dynamics](../computational-physics/fem-and-cfd.html): solving Laplace's equation for real geometries.
- [Phase transitions](../statistical-mechanics/phase-transitions-and-advanced.html): why ferromagnetism appears abruptly below a critical temperature.
