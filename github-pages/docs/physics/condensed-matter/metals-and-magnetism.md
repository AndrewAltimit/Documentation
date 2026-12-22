---
layout: docs
title: "Condensed Matter: Metals & Magnetism"
description: "Why metals conduct, how the Fermi surface controls their properties, and how electron repulsion and the Pauli principle together align spins into magnetic order."
permalink: /docs/physics/condensed-matter/metals-and-magnetism.html
---

Electrons obey the Pauli principle, and that one rule shapes both halves of this page. It stacks the conduction electrons of a **metal** into states up to several electronvolts, so that only a thin shell at the top, the **Fermi surface**, can respond to anything. It also ties the spins of neighbouring electrons to how far apart they stay, which makes their electrostatic repulsion depend on spin. That is the **exchange interaction**, the origin of **magnetic order**.

```mermaid
flowchart LR
    PP["Pauli principle"] --> FS["Fermi sea:<br/>only the surface is active"]
    PP --> EX["Exchange"]
    FS --> TR["Transport, heat capacity,<br/>screening"]
    FS --> IT["Itinerant magnetism"]
    EX --> IT
    EX --> LM["Local moments:<br/>Heisenberg, Ising"]
    IT --> ORD["Ordered states<br/>and magnons"]
    LM --> ORD
```

## The Metallic State

The theory came in three steps: a classical gas (Drude, 1900), a quantum gas (Sommerfeld, 1927), and an interacting quantum liquid (Landau, 1956). Each kept what worked in the last.

### Drude model

Treat the electrons as classical particles of charge $-e$ whose momentum is randomized on average every time $\tau$:

$$\frac{d\mathbf{p}}{dt} = -e\left(\mathbf{E} + \frac{\mathbf{p}}{m}\times\mathbf{B}\right) - \frac{\mathbf{p}}{\tau}.$$

The steady state gives Ohm's law and the Hall coefficient,

$$\sigma_0 = \frac{ne^2\tau}{m}, \qquad R_H = -\frac{1}{ne}.$$

> **Worked example: copper.** With $n = 8.47\times10^{28}\ \text{m}^{-3}$ and $\rho = 1.68\times10^{-8}\ \Omega\,$m, $\tau = m/ne^2\rho = 2.5\times10^{-14}$ s. A current density of 1 A/mm² needs a drift speed of only $j/ne = 0.07$ mm/s. The electrons themselves move at the Fermi velocity, $1.57\times10^6$ m/s, so the mean free path is $v_F\tau = 39$ nm, over a hundred atoms. A classical gas of electrons bouncing off every ion could not do that; Bloch waves in a perfect lattice can.

In an oscillating field $\sigma(\omega) = \sigma_0/(1 - i\omega\tau)$. Below the **plasma frequency** $\omega_p = \sqrt{ne^2/\epsilon_0 m}$ the electrons follow the field and reflect the light. For most metals $\hbar\omega_p$ is 4 to 16 eV, in the ultraviolet, which is why they are shiny. The colours of copper and gold come from transitions between bands, which Drude leaves out.

| Drude prediction | Verdict | Why |
|---|---|---|
| $\sigma_0 = ne^2\tau/m$ | right form | survives in later theories, with $m \to m^*$ |
| $R_H = -1/ne$ | right for alkali metals | wrong sign for Be and Zn, whose carriers include holes |
| Heat capacity $\tfrac{3}{2}k_B$ per electron | about 100 times too large | electrons are a degenerate quantum gas |
| $\kappa/\sigma T$ is a universal constant | right law, and nearly the right number | luck: the heat capacity is far too large and $v^2$ far too small |
| No magnetoresistance | wrong for most metals | several carrier types, non-spherical Fermi surfaces |

### Sommerfeld model

At $T = 0$, electrons fill a sphere in $\mathbf{k}$-space of radius $k_F$, up to the **Fermi energy**:

$$k_F = (3\pi^2 n)^{1/3}, \qquad E_F = \frac{\hbar^2 k_F^2}{2m}.$$

| Metal | $n$ ($10^{22}$ cm⁻³) | $E_F$ (eV) | $T_F = E_F/k_B$ ($10^4$ K) | $v_F$ ($10^6$ m/s) |
|---|---|---|---|---|
| Na | 2.65 | 3.24 | 3.77 | 1.07 |
| Cu | 8.47 | 7.00 | 8.16 | 1.57 |
| Al | 18.1 | 11.7 | 13.6 | 2.03 |

Free-electron values from Ashcroft and Mermin. Room temperature is under 1% of $T_F$, so the gas is **degenerate**: the occupation $f(E) = 1/(e^{(E-\mu)/k_BT} + 1)$ is a step blurred over a few $k_BT$. An electron deep in the sea cannot absorb thermal energy because every state within reach is taken.

That fixes the heat capacity. A fraction of about $k_BT/E_F$ of the electrons each gain about $k_BT$, so the energy grows as $T^2$ and

$$C_{el} = \gamma T, \qquad \gamma = \frac{\pi^2}{3}k_B^2\, g(E_F),$$

with $g(E_F)$ the density of states for both spins. For copper this gives 0.50 mJ mol⁻¹ K⁻² against a measured 0.69. The ratio, 1.4, is an effective mass from bands, phonons and interactions. The term is separated from the lattice's $T^3$ by a low-temperature fit, as on [Lattice Dynamics](lattice-dynamics.html#debye-model).

Because heat and charge are carried by the same electrons with the same $\tau$ when scattering is elastic, their ratio contains only constants. This is the **Wiedemann-Franz law** with the Sommerfeld value of the Lorenz number:

$$L_0 = \frac{\kappa}{\sigma T} = \frac{\pi^2}{3}\left(\frac{k_B}{e}\right)^2 \approx 2.44 \times 10^{-8}\ \mathrm{W\,\Omega\,K^{-2}}.$$

It holds at low temperature (impurities) and at high temperature (phonons). In between, phonons deflect electrons through small angles, which degrades a heat current more than a charge current. Large violations elsewhere point to unusual transport, such as viscous electron flow.

### The Fermi surface

In a crystal the surface separating filled from empty states is no longer a sphere. In copper it bulges until it touches the zone boundary at eight necks. In other metals it breaks into separate pockets of electrons and holes.

<figure class="fig">
<svg viewBox="0 0 760 296" role="img" aria-label="Fermi surface of a square lattice for three fillings, and the shift of a Fermi circle in an electric field">
  <rect class="box" x="16" y="40" width="180" height="180"/>
  <path class="w1" d="M146.3 130L146.1 126.8L145.6 123.7L144.7 120.7L143.6 117.8L142.3 115L140.8 112.3L139.1 109.7L137.2 107.3L135.3 105L133.2 102.8L131 100.7L128.7 98.8L126.3 96.9L123.7 95.2L121 93.7L118.2 92.4L115.3 91.3L112.3 90.4L109.2 89.9L106 89.7L102.8 89.9L99.7 90.4L96.7 91.3L93.8 92.4L91 93.7L88.3 95.2L85.7 96.9L83.3 98.8L81 100.7L78.8 102.8L76.7 105L74.8 107.3L72.9 109.7L71.2 112.3L69.7 115L68.4 117.8L67.3 120.7L66.4 123.7L65.9 126.8L65.7 130L65.9 133.2L66.4 136.3L67.3 139.3L68.4 142.2L69.7 145L71.2 147.7L72.9 150.3L74.8 152.7L76.7 155L78.8 157.2L81 159.3L83.3 161.2L85.7 163.1L88.3 164.8L91 166.3L93.8 167.6L96.7 168.7L99.7 169.6L102.8 170.1L106 170.3L109.2 170.1L112.3 169.6L115.3 168.7L118.2 167.6L121 166.3L123.7 164.8L126.3 163.1L128.7 161.2L131 159.3L133.2 157.2L135.3 155L137.2 152.7L139.1 150.3L140.8 147.7L142.3 145L143.6 142.2L144.7 139.3L145.6 136.3L146.1 133.2Z"/>
  <text class="th" x="106" y="26" text-anchor="middle">closed electron pocket</text>
  <text class="t2" x="106" y="242" text-anchor="middle">0.3 electrons per site</text>
  <rect class="box" x="210" y="40" width="180" height="180"/>
  <path class="w1" d="M390 130L300 40L210 130L300 220Z"/>
  <text class="th" x="300" y="26" text-anchor="middle">nested diamond</text>
  <text class="t2" x="300" y="242" text-anchor="middle">1 per site (half filled)</text>
  <rect class="w1" x="404" y="40" width="180" height="180"/>
  <path class="box" d="M537 40L537.1 41.8L537.3 43.7L537.6 45.5L538 47.3L538.5 49.1L539 50.8L539.7 52.5L540.5 54.1L541.3 55.8L542.1 57.3L543 58.9L544 60.4L545 61.8L546 63.3L547.1 64.7L548.2 66L549.3 67.3L550.5 68.6L551.7 69.9L552.9 71.1L554.1 72.3L555.4 73.5L556.7 74.7L558 75.8L559.3 76.9L560.7 78L562.2 79L563.6 80L565.1 81L566.7 81.9L568.2 82.7L569.9 83.5L571.5 84.3L573.2 85L574.9 85.5L576.7 86L578.5 86.4L580.3 86.7L582.2 86.9L584 87L584 40Z"/>
  <path class="s1" d="M537 40L537.1 41.8L537.3 43.7L537.6 45.5L538 47.3L538.5 49.1L539 50.8L539.7 52.5L540.5 54.1L541.3 55.8L542.1 57.3L543 58.9L544 60.4L545 61.8L546 63.3L547.1 64.7L548.2 66L549.3 67.3L550.5 68.6L551.7 69.9L552.9 71.1L554.1 72.3L555.4 73.5L556.7 74.7L558 75.8L559.3 76.9L560.7 78L562.2 79L563.6 80L565.1 81L566.7 81.9L568.2 82.7L569.9 83.5L571.5 84.3L573.2 85L574.9 85.5L576.7 86L578.5 86.4L580.3 86.7L582.2 86.9L584 87"/>
  <path class="box" d="M537 220L537.1 218.2L537.3 216.3L537.6 214.5L538 212.7L538.5 210.9L539 209.2L539.7 207.5L540.5 205.9L541.3 204.2L542.1 202.7L543 201.1L544 199.6L545 198.2L546 196.7L547.1 195.3L548.2 194L549.3 192.7L550.5 191.4L551.7 190.1L552.9 188.9L554.1 187.7L555.4 186.5L556.7 185.3L558 184.2L559.3 183.1L560.7 182L562.2 181L563.6 180L565.1 179L566.7 178.1L568.2 177.3L569.9 176.5L571.5 175.7L573.2 175L574.9 174.5L576.7 174L578.5 173.6L580.3 173.3L582.2 173.1L584 173L584 220Z"/>
  <path class="s1" d="M537 220L537.1 218.2L537.3 216.3L537.6 214.5L538 212.7L538.5 210.9L539 209.2L539.7 207.5L540.5 205.9L541.3 204.2L542.1 202.7L543 201.1L544 199.6L545 198.2L546 196.7L547.1 195.3L548.2 194L549.3 192.7L550.5 191.4L551.7 190.1L552.9 188.9L554.1 187.7L555.4 186.5L556.7 185.3L558 184.2L559.3 183.1L560.7 182L562.2 181L563.6 180L565.1 179L566.7 178.1L568.2 177.3L569.9 176.5L571.5 175.7L573.2 175L574.9 174.5L576.7 174L578.5 173.6L580.3 173.3L582.2 173.1L584 173"/>
  <path class="box" d="M451 40L450.9 41.8L450.7 43.7L450.4 45.5L450 47.3L449.5 49.1L449 50.8L448.3 52.5L447.5 54.1L446.7 55.8L445.9 57.3L445 58.9L444 60.4L443 61.8L442 63.3L440.9 64.7L439.8 66L438.7 67.3L437.5 68.6L436.3 69.9L435.1 71.1L433.9 72.3L432.6 73.5L431.3 74.7L430 75.8L428.7 76.9L427.3 78L425.8 79L424.4 80L422.9 81L421.3 81.9L419.8 82.7L418.1 83.5L416.5 84.3L414.8 85L413.1 85.5L411.3 86L409.5 86.4L407.7 86.7L405.8 86.9L404 87L404 40Z"/>
  <path class="s1" d="M451 40L450.9 41.8L450.7 43.7L450.4 45.5L450 47.3L449.5 49.1L449 50.8L448.3 52.5L447.5 54.1L446.7 55.8L445.9 57.3L445 58.9L444 60.4L443 61.8L442 63.3L440.9 64.7L439.8 66L438.7 67.3L437.5 68.6L436.3 69.9L435.1 71.1L433.9 72.3L432.6 73.5L431.3 74.7L430 75.8L428.7 76.9L427.3 78L425.8 79L424.4 80L422.9 81L421.3 81.9L419.8 82.7L418.1 83.5L416.5 84.3L414.8 85L413.1 85.5L411.3 86L409.5 86.4L407.7 86.7L405.8 86.9L404 87"/>
  <path class="box" d="M451 220L450.9 218.2L450.7 216.3L450.4 214.5L450 212.7L449.5 210.9L449 209.2L448.3 207.5L447.5 205.9L446.7 204.2L445.9 202.7L445 201.1L444 199.6L443 198.2L442 196.7L440.9 195.3L439.8 194L438.7 192.7L437.5 191.4L436.3 190.1L435.1 188.9L433.9 187.7L432.6 186.5L431.3 185.3L430 184.2L428.7 183.1L427.3 182L425.8 181L424.4 180L422.9 179L421.3 178.1L419.8 177.3L418.1 176.5L416.5 175.7L414.8 175L413.1 174.5L411.3 174L409.5 173.6L407.7 173.3L405.8 173.1L404 173L404 220Z"/>
  <path class="s1" d="M451 220L450.9 218.2L450.7 216.3L450.4 214.5L450 212.7L449.5 210.9L449 209.2L448.3 207.5L447.5 205.9L446.7 204.2L445.9 202.7L445 201.1L444 199.6L443 198.2L442 196.7L440.9 195.3L439.8 194L438.7 192.7L437.5 191.4L436.3 190.1L435.1 188.9L433.9 187.7L432.6 186.5L431.3 185.3L430 184.2L428.7 183.1L427.3 182L425.8 181L424.4 180L422.9 179L421.3 178.1L419.8 177.3L418.1 176.5L416.5 175.7L414.8 175L413.1 174.5L411.3 174L409.5 173.6L407.7 173.3L405.8 173.1L404 173"/>
  <text class="th" x="494" y="26" text-anchor="middle">hole pockets at M</text>
  <text class="t2" x="494" y="242" text-anchor="middle">1.6 per site</text>
  <circle class="edge dash" cx="668" cy="130" r="58" fill="none"/>
  <circle class="w2" cx="654" cy="130" r="58"/>
  <circle class="head" cx="668" cy="130" r="2.5"/>
  <path class="s3" d="M638 216L692.4 216"/>
  <path class="f3" d="M698 216L690.7 219.3L690.7 212.7Z"/>
  <text class="t2" x="668" y="240" text-anchor="middle">field E</text>
  <text class="th" x="664" y="26" text-anchor="middle">in a field</text>
  <text class="t2" x="654" y="118" text-anchor="middle">shift</text>
  <path class="edge" d="M670 130L657.6 130"/>
  <path class="head" d="M652 130L659.3 126.7L659.3 133.3Z"/>
  <text class="t2" x="664" y="262" text-anchor="middle">(not to scale)</text>
</svg>
<figcaption>Left three: occupied states (tinted) of the square-lattice band in its Brillouin zone. Low filling gives a nearly free circle, half filling a diamond whose flat sides are parallel, and high filling leaves small empty pockets that behave as positive carriers. Right: a field moves the whole occupied region by −eEτ/ħ. Only the crescents at the edge change occupation, so only the Fermi surface carries current.</figcaption>
</figure>

The Fermi surface can be measured directly. In a magnetic field, closed orbits around it are quantized, and the magnetization (**de Haas-van Alphen effect**) and resistance (**Shubnikov-de Haas effect**) oscillate periodically in $1/B$. The period gives the extremal cross-section $A$ perpendicular to the field, by the **Onsager relation**

$$\Delta\!\left(\frac{1}{B}\right) = \frac{2\pi e}{\hbar A}.$$

For a copper sphere with $k_F = 1.36\times10^{10}\ \text{m}^{-1}$ this predicts a frequency $\hbar A/2\pi e = 61$ kT, so near 10 T the oscillations repeat every 1.6 mT. Rotating the sample maps the whole surface, and the way the amplitude fades with temperature gives $m^*$. Photoemission images the surface in momentum space. Both are on [Experimental Techniques](experimental-techniques.html).

### Transport and Matthiessen's rule

Independent scattering mechanisms add their rates, so resistivities approximately add (**Matthiessen's rule**):

$$\rho(T) = \rho_0 + \rho_{\text{e-e}}(T) + \rho_{\text{ph}}(T).$$

<figure class="fig">
<svg viewBox="0 0 720 340" role="img" aria-label="Resistivity of copper against temperature for three purities, showing a residual plateau, a T to the fifth rise and a linear region">
  <path class="grid" d="M76 288L692 288"/>
  <text class="t2" x="68" y="292.5" text-anchor="end">10⁻⁴</text>
  <path class="grid" d="M76 237.2L692 237.2"/>
  <text class="t2" x="68" y="241.7" text-anchor="end">10⁻³</text>
  <path class="grid" d="M76 186.4L692 186.4"/>
  <text class="t2" x="68" y="190.9" text-anchor="end">10⁻²</text>
  <path class="grid" d="M76 135.6L692 135.6"/>
  <text class="t2" x="68" y="140.1" text-anchor="end">10⁻¹</text>
  <path class="grid" d="M76 84.8L692 84.8"/>
  <text class="t2" x="68" y="89.3" text-anchor="end">1</text>
  <path class="grid" d="M76 34L692 34"/>
  <text class="t2" x="68" y="38.5" text-anchor="end">10</text>
  <path class="grid" d="M76 34L76 288"/>
  <text class="t2" x="76" y="307" text-anchor="middle">1</text>
  <path class="grid" d="M181.8 34L181.8 288"/>
  <text class="t2" x="181.8" y="307" text-anchor="middle">3</text>
  <path class="grid" d="M297.7 34L297.7 288"/>
  <text class="t2" x="297.7" y="307" text-anchor="middle">10</text>
  <path class="grid" d="M403.5 34L403.5 288"/>
  <text class="t2" x="403.5" y="307" text-anchor="middle">30</text>
  <path class="grid" d="M519.5 34L519.5 288"/>
  <text class="t2" x="519.5" y="307" text-anchor="middle">100</text>
  <path class="grid" d="M625.3 34L625.3 288"/>
  <text class="t2" x="625.3" y="307" text-anchor="middle">300</text>
  <path class="axis" d="M76 288L692 288"/>
  <path class="axis" d="M76 34L76 288"/>
  <text class="t2" x="384" y="329" text-anchor="middle">temperature (K)</text>
  <text class="t2" x="10" y="22">resistivity (µΩ cm)</text>
  <path class="edge dash" d="M324.2 285L341.9 264.7L359.6 244.4L377.4 224.2L395.1 204.4L412.8 185.3L426.1 171.8L435 163.4L443.8 155.5L452.7 148L461.6 141.1L470.4 134.7L479.3 128.7L488.1 123.3L497 118.2L505.9 113.6L519.2 107.3L532.5 101.6L550.2 95L572.3 87.6L598.9 79.8L625.5 72.8L652.1 66.1L678.7 59.7L692 56.5"/>
  <path class="s1" d="M76 147.1L102.6 147.1L129.2 147.1L155.8 147.1L182.4 147.1L208.9 147.1L235.5 147.1L262.1 147.1L288.7 147.1L315.3 147.1L341.9 147L368.5 146.7L390.6 145.8L403.9 144.7L412.8 143.5L421.7 141.9L430.5 139.8L439.4 137.1L448.3 134L461.6 128.6L488.1 116.8L510.3 107.4L532.5 99L554.6 91.6L581.2 83.7L607.8 76.5L634.4 69.8L661 63.4L687.6 57.2L692 56.2"/>
  <text x="89.5" y="139.1">RRR = 30</text>
  <path class="s2" d="M76 198.6L102.6 198.6L129.2 198.6L155.8 198.6L182.4 198.6L208.9 198.6L235.5 198.6L262.1 198.6L288.7 198.5L315.3 198.3L337.5 197.7L350.8 196.9L359.6 196L368.5 194.6L372.9 193.7L377.4 192.6L381.8 191.3L386.2 189.8L390.6 188L395.1 186L399.5 183.8L403.9 181.3L408.4 178.6L417.2 172.6L439.4 155.9L457.1 142.7L470.4 133.5L479.3 127.8L488.1 122.6L501.4 115.4L514.7 108.9L528 103.2L545.8 96.3L567.9 88.9L594.5 81L621.1 73.8L647.7 67.1L674.3 60.7L692 56.5"/>
  <text x="89.5" y="190.6">RRR = 300</text>
  <path class="s3" d="M76 249.5L102.6 249.5L129.2 249.5L155.8 249.5L182.4 249.5L208.9 249.5L235.5 249.4L262.1 249.3L288.7 248.8L302 248.1L310.9 247.4L319.7 246.2L328.6 244.5L333 243.4L337.5 242.1L341.9 240.5L346.3 238.7L350.8 236.6L355.2 234.2L359.6 231.5L364.1 228.6L368.5 225.3L372.9 221.8L381.8 214.2L395.1 201.7L417.2 179.7L430.5 167L439.4 159L448.3 151.4L457.1 144.3L466 137.7L474.8 131.5L483.7 125.9L492.6 120.6L501.4 115.8L514.7 109.3L528 103.4L545.8 96.5L567.9 89L594.5 81.1L621.1 73.9L647.7 67.2L674.3 60.7L692 56.5"/>
  <text x="89.5" y="241.5">RRR = 3000</text>
  <text class="th" x="581.3" y="60.6" text-anchor="end">∝ T</text>
  <text class="th" x="369.2" y="269.6">phonons alone, ∝ T⁵</text>
</svg>
<figcaption>Resistivity of copper from the Bloch-Grüneisen formula (Debye temperature 320 K, scaled to 1.72 µΩ cm at 300 K) plus a constant impurity term. Room-temperature values barely depend on purity; the low-temperature plateau is nothing but impurities, which is why the residual resistance ratio (RRR) is the standard purity test.</figcaption>
</figure>

| Contribution | Origin | Temperature dependence |
|---|---|---|
| $\rho_0$ | impurities and defects | constant |
| $\rho_{\text{ph}}$ | phonons | $T^5$ when cold, $T$ when warm ([Bloch-Grüneisen](lattice-dynamics.html#normal-state-consequences)) |
| $\rho_{\text{e-e}}$ | electron-electron Umklapp | $AT^2$; visible in transition metals, large in heavy-fermion compounds |
| Kondo | spin flips on dilute magnetic impurities | $-\ln T$, giving a resistance minimum on cooling |

### Screening

Put a test charge in a metal and electrons gather around it until its field is gone a short distance away. In the **Thomas-Fermi** approximation, for a potential that varies slowly, the result is

$$\phi(r) = \frac{Q}{4\pi\epsilon_0 r}\, e^{-r/\lambda_{TF}}, \qquad \frac{1}{\lambda_{TF}^2} = \frac{e^2 g(E_F)}{\epsilon_0}.$$

In copper $\lambda_{TF} \approx 0.55$ Å, less than the distance between atoms. Electrons in a good metal therefore hardly feel each other's long-range Coulomb force.

The full response, the **Lindhard function** $\epsilon(\mathbf{q},\omega)$, has a singularity at $q = 2k_F$, the largest wavevector that connects two points on the Fermi sphere. In real space it leaves a ripple around any impurity, the **Friedel oscillations**:

$$\delta n(r) \propto \frac{\cos(2k_F r)}{r^3} \qquad (r \gg 1/k_F).$$

They are visible in scanning tunnelling images of metal surfaces. The same singularity produces Kohn anomalies in phonons and the oscillating RKKY coupling between magnetic moments. The zero of $\epsilon$ at finite frequency is the **plasmon**, the collective oscillation at $\omega_p$.

### Fermi-liquid theory

The Coulomb repulsion between electrons in a metal is as large as their kinetic energy, so it is odd that a model of free electrons works. **Landau's Fermi-liquid theory** explains it. Imagine turning the interaction on slowly. Each free-electron state evolves into a **quasiparticle**: an electron dressed by the disturbance it causes, with the same charge, spin and momentum but a different mass $m^*$.

Quasiparticles survive because there is almost nowhere to scatter to. An electron with energy $\varepsilon$ above $E_F$ must give energy to one from the sea, and both must land in empty states. Each condition limits the choice to a shell of width $\varepsilon$, so

$$\frac{1}{\tau} \propto (E - E_F)^2 + (\pi k_BT)^2 .$$

Close enough to $E_F$, the decay rate is always small compared with the energy itself. The same argument gives $\rho_{\text{e-e}} \propto T^2$.

What remains of the interaction is an energy shift that depends on which other quasiparticles are present, summarized by a few dimensionless **Landau parameters**: $F^s_\ell$ for charge and $F^a_\ell$ for spin.

| Quantity | Fermi liquid / free gas |
|---|---|
| Effective mass and $\gamma$ | $m^*/m = 1 + F_1^s/3$ |
| Compressibility | $\dfrac{m^*/m}{1 + F_0^s}$ |
| Spin susceptibility | $\dfrac{m^*/m}{1 + F_0^a}$ |
| Wilson ratio $\chi/\gamma$ | $1/(1 + F_0^a)$ |

Liquid ³He is the cleanest example, with $m^*/m$ from about 3 to 6 depending on pressure. In **heavy-fermion** compounds, where conduction electrons mix with localized $f$ electrons, the ratio reaches 100 to 1000. A denominator reaching zero signals an instability: $F_0^a \to -1$ is ferromagnetism, met again as the [Stoner criterion](#itinerant-magnetism-and-the-stoner-criterion).

### Beyond the Fermi liquid

- **One dimension.** Electrons on a line cannot pass without colliding, and any interaction destroys the quasiparticles. In the resulting **Luttinger liquid** spin and charge move as separate waves at different speeds.
- **Strange metals.** Near quantum critical points in cuprates, heavy-fermion compounds and twisted graphene, the resistivity is linear in $T$ far below the temperatures at which phonons could explain it. The inferred scattering rate is often close to $k_BT/\hbar$, the **Planckian** rate. In YbRh₂Si₂ nanowires (2023) the current noise was far below the value expected if charge arrived as discrete quasiparticles. There is no accepted theory.
- **Mott insulators.** If the repulsion $U$ between two electrons on one site exceeds the bandwidth, a half-filled band insulates. See the [Hubbard model](emergent-phases.html#hubbard-model-and-the-mott-transition).
- **Disorder.** Enough randomness traps electron waves altogether; see [Disorder & Localization](disorder-and-localization.html).

## Magnetism

Classical physics allows no magnetism in equilibrium. A magnetic field does no work, and it enters the classical partition function only as a shift of momentum that integrates away (the **Bohr-van Leeuwen theorem**). Everything below is quantum mechanical.

### Response of independent moments

Without order, $M = \chi H$. The contributions are:

| Response | Origin | Typical $\chi$ (SI) | $T$ dependence |
|---|---|---|---|
| Core (Larmor) diamagnetism | filled shells | $-10^{-5}$ | none |
| Landau diamagnetism | orbits of conduction electrons | $-\tfrac{1}{3}\chi_P$ for free electrons | weak |
| Pauli paramagnetism | spins of electrons at $E_F$ | $+10^{-5}$ | weak |
| Curie paramagnetism | local moments in partly filled shells | up to $+10^{-3}$ at room temperature | $1/T$ |
| Superconductor | Meissner effect | $-1$ | below $T_c$ |

For free moments of angular momentum $J$ at density $n$, the **Curie law** is

$$\chi = \frac{C}{T}, \qquad C = \frac{n\mu_0 g^2\mu_B^2 J(J+1)}{3k_B}.$$

Measuring $C$ gives the effective moment $p_{\text{eff}} = g\sqrt{J(J+1)}$, which identifies the state of the ion. In 3d ions the crystal field quenches the orbital part, leaving $p_{\text{eff}} \approx 2\sqrt{S(S+1)}$.

In a metal only electrons near $E_F$ have an empty state in which to flip, so the **Pauli susceptibility** is small and nearly constant:

$$\chi_P = \mu_0\mu_B^2\, g(E_F).$$

### The exchange interaction

The magnetic dipole energy of two neighbouring atoms is below about 0.1 meV, enough to order them at around 1 K. Iron stays ferromagnetic to 1043 K, so something about a thousand times stronger is at work.

It is the Coulomb repulsion, made spin-dependent by antisymmetry. Two electrons with parallel spins must have an antisymmetric spatial wavefunction, which vanishes when they meet. They avoid each other and repel less. Antiparallel spins have no such protection. The energy difference can be written as though the spins themselves interacted:

$$\hat{H}_{12} = -J\,\hat{\mathbf{S}}_1 \cdot \hat{\mathbf{S}}_2, \qquad J = E_{\text{singlet}} - E_{\text{triplet}}.$$

On this page $J > 0$ favours parallel spins and each pair is counted once.

> **Check the convention.** Many texts, including Kittel, write $-2J\,\hat{\mathbf{S}}_i\cdot\hat{\mathbf{S}}_j$, and others reverse the sign. A quoted $J$ is meaningless without its Hamiltonian.
{: .warning }

Keeping electrons apart is not the only consideration. If they can lower their kinetic energy by hopping onto a neighbour, antiparallel spins win, because Pauli forbids the hop when spins are parallel. Which effect dominates depends on the bond:

| Mechanism | Where | Sign | Key feature |
|---|---|---|---|
| Direct exchange | overlapping orbitals | either | short range |
| Superexchange | metal-oxygen-metal bonds (MnO, NiO, cuprates) | usually antiferromagnetic at 180° | virtual hopping, $J \sim -4t^2/U$ |
| Double exchange | mixed-valence manganites | ferromagnetic | carriers hop freely only between parallel spins; colossal magnetoresistance |
| RKKY | local moments in a metal (rare earths) | oscillates with distance | carried by conduction electrons, $\cos(2k_Fr)/r^3$ |
| Itinerant exchange | Fe, Co, Ni | ferromagnetic | shifts whole bands |
| Dzyaloshinskii-Moriya | bonds without inversion symmetry | $\mathbf{D}\cdot(\mathbf{S}_i\times\mathbf{S}_j)$ | cants spins; stabilizes [skyrmions](emergent-phases.html#topological-spin-textures) |

### Heisenberg, XY, and Ising models

Summing over nearest-neighbour bonds gives the **Heisenberg model**:

$$\hat{H} = -J\sum_{\langle ij\rangle} \hat{\mathbf{S}}_i \cdot \hat{\mathbf{S}}_j - g\mu_B \mu_0 H \sum_i \hat{S}_i^z.$$

Spin-orbit coupling adds preferred directions. If spins are confined to a plane the model becomes **XY**; if they can point only up or down it becomes **Ising**, $H = -J\sum_{\langle ij\rangle} s_i s_j - h\sum_i s_i$ with $s_i = \pm1$. Whether order survives at finite temperature depends on the number of spin components and the dimension:

| Dimension | Ising (1 component) | XY (2) | Heisenberg (3) |
|---|---|---|---|
| 1 | no order for $T > 0$ | no order | no order |
| 2 | order below $k_BT_c = 2J/\ln(1+\sqrt{2})$ | quasi-long-range order below a Berezinskii-Kosterlitz-Thouless transition | no order (Mermin-Wagner) |
| 3 | order | order | order |

In one dimension a single domain wall costs a fixed energy $2J$ but can sit anywhere on the chain, so entropy always wins. For continuous spins in two dimensions, slow twists cost so little energy that thermal ones destroy the order (the **Mermin-Wagner theorem**). Real two-dimensional magnets escape through anisotropy: monolayer CrI₃, found ferromagnetic in 2017, has an easy axis and behaves like an Ising magnet. You can watch the two-dimensional Ising transition in the [lab on Phase Transitions](../statistical-mechanics/phase-transitions-and-advanced.html).

### Mean-field theory

Replace the neighbours of each spin by their average. A magnetization then creates an effective field that sustains it, and self-consistency gives

$$\langle S^z\rangle = S\,B_S\!\left(\frac{S\left(g\mu_B\mu_0 H + zJ\langle S^z\rangle\right)}{k_BT}\right), \qquad k_B T_C = \frac{zJ\,S(S+1)}{3},$$

where $B_S$ is the Brillouin function and $z$ the number of neighbours. Above the **Curie temperature** the susceptibility follows the **Curie-Weiss law**, $\chi = C/(T - \theta)$. Plotting $1/\chi$ against $T$ is the standard first look at a new magnetic material: the slope gives the size of the moment and the intercept $\theta$ the sign and strength of the exchange.

<figure class="fig">
<svg viewBox="0 0 760 330" role="img" aria-label="Magnetization against temperature in mean-field theory and the exact 2D Ising model; and inverse susceptibility against temperature for three kinds of exchange">
  <path class="grid" d="M56 278L366 278"/>
  <text class="t2" x="48" y="282.5" text-anchor="end">0</text>
  <path class="grid" d="M56 222.4L366 222.4"/>
  <text class="t2" x="48" y="226.9" text-anchor="end">0.25</text>
  <path class="grid" d="M56 166.9L366 166.9"/>
  <text class="t2" x="48" y="171.4" text-anchor="end">0.5</text>
  <path class="grid" d="M56 111.3L366 111.3"/>
  <text class="t2" x="48" y="115.8" text-anchor="end">0.75</text>
  <path class="grid" d="M56 55.8L366 55.8"/>
  <text class="t2" x="48" y="60.3" text-anchor="end">1</text>
  <path class="grid" d="M56 38L56 278"/>
  <text class="t2" x="56" y="297" text-anchor="middle">0</text>
  <path class="grid" d="M120.6 38L120.6 278"/>
  <text class="t2" x="120.6" y="297" text-anchor="middle">0.25</text>
  <path class="grid" d="M185.2 38L185.2 278"/>
  <text class="t2" x="185.2" y="297" text-anchor="middle">0.5</text>
  <path class="grid" d="M249.8 38L249.8 278"/>
  <text class="t2" x="249.8" y="297" text-anchor="middle">0.75</text>
  <path class="grid" d="M314.3 38L314.3 278"/>
  <text class="t2" x="314.3" y="297" text-anchor="middle">1</text>
  <path class="axis" d="M56 278L366 278"/>
  <path class="axis" d="M56 38L56 278"/>
  <text class="t2" x="211" y="319" text-anchor="middle">T / T<tspan class="t2" dy="4">c</tspan></text>
  <text class="t2" x="12" y="26">M(T) / M(0)</text>
  <path class="s1" d="M56 55.8L86.7 55.8L133.1 56.3L141.9 56.9L152.7 58L163.4 59.7L175.8 62.5L191.6 67.5L212 76.9L233.1 90.9L252.2 108.1L268.4 127.6L282 148.8L293.2 171.6L302 195.6L308.4 220.1L312.4 245.1L314.2 270.2L314.3 278"/>
  <path class="s2" d="M61.2 55.8L86.3 55.8L111.4 55.8L136.5 55.8L161.6 55.9L186.7 56.3L211.9 57.4L230.7 59.2L243.2 61.2L252.7 63.1L262.1 65.7L268.4 67.9L274.6 70.5L280.9 73.8L284.1 75.7L287.2 77.9L290.3 80.4L293.5 83.3L296.6 86.7L299.7 90.8L302.9 95.8L306 102.5L309.2 112.2L311.8 125.6L312.5 131.6L313.4 143.1L314.1 168.1L314.3 195.6L314.3 221.1L314.3 247.3L314.3 278"/>
  <text class="th" x="68.9" y="100.2">mean field</text>
  <text class="t2" x="68.9" y="118">β = 1/2</text>
  <text class="th" x="322.1" y="86.9">2D Ising</text>
  <text class="t2" x="322.1" y="104.7">β = 1/8</text>
  <path class="grid" d="M444.3 38L444.3 278"/>
  <text class="t2" x="444.3" y="297" text-anchor="middle">−1</text>
  <path class="grid" d="M515.7 38L515.7 278"/>
  <text class="t2" x="515.7" y="297" text-anchor="middle">0</text>
  <path class="grid" d="M587.1 38L587.1 278"/>
  <text class="t2" x="587.1" y="297" text-anchor="middle">1</text>
  <path class="grid" d="M658.6 38L658.6 278"/>
  <text class="t2" x="658.6" y="297" text-anchor="middle">2</text>
  <path class="grid" d="M730 38L730 278"/>
  <text class="t2" x="730" y="297" text-anchor="middle">3</text>
  <path class="axis" d="M430 278L730 278"/>
  <path class="axis" d="M430 38L430 278"/>
  <text class="t2" x="580" y="319" text-anchor="middle">T / T<tspan class="t2" dy="4">order</tspan></text>
  <text class="t2" x="386" y="26">1/χ</text>
  <path class="axis" d="M515.7 38L515.7 278"/>
  <path class="s1" d="M587.1 278L730 128"/>
  <path class="edge" d="M515.7 278L730 53"/>
  <path class="s2" d="M587.1 128L672.9 38"/>
  <path class="s2 dash" d="M444.3 278L587.1 128"/>
  <text class="th" x="662.1" y="218">θ &gt; 0: ferro</text>
  <text class="th" x="647.9" y="165.5">θ = 0</text>
  <text class="th" x="521.4" y="56.8">θ &lt; 0: antiferro</text>
  <circle class="f2" cx="587.1" cy="128" r="4.5"/>
  <text class="t2" x="596.1" y="136">T<tspan class="t2" dy="4">N</tspan></text>
</svg>
<figcaption>Left: spontaneous magnetization of a spin-½ mean-field magnet and of the exact two-dimensional Ising model, each scaled to its own transition temperature. Fluctuations make the real transition far more abrupt. Right: the Curie-Weiss plot. The straight high-temperature line extrapolates to θ, whose sign is the sign of the dominant exchange.</figcaption>
</figure>

Mean-field theory overestimates $T_C$, and even predicts order in one dimension, because it ignores fluctuations. It also gives the same **critical exponents** for everything. The true exponents depend only on dimension and spin symmetry (the **universality class**), with $t = (T - T_c)/T_c$:

| Exponent | Definition | Mean field | 2D Ising (exact) | 3D Ising | 3D Heisenberg |
|---|---|---|---|---|---|
| $\alpha$ | $C \sim \lvert t\rvert^{-\alpha}$ | 0 (jump) | 0 (log) | 0.110 | $-0.13$ |
| $\beta$ | $M \sim (-t)^{\beta}$ | 1/2 | 1/8 | 0.326 | 0.37 |
| $\gamma$ | $\chi \sim \lvert t\rvert^{-\gamma}$ | 1 | 7/4 | 1.237 | 1.40 |
| $\nu$ | $\xi \sim \lvert t\rvert^{-\nu}$ | 1/2 | 1 | 0.630 | 0.71 |
| $\delta$ | $M \sim H^{1/\delta}$ at $T_c$ | 3 | 15 | 4.79 | 4.8 |

The 3D Ising numbers also describe the liquid-gas critical point. The scaling theory behind them is on [Graduate Formalism](advanced-formalism.html#scaling-hypothesis-and-exponents).

### Ordered states

<figure class="fig fig--wide">
<svg viewBox="0 0 760 372" role="img" aria-label="Spin arrangements and electron bands of a ferromagnet, antiferromagnet, ferrimagnet and altermagnet">
  <text class="th" x="98" y="20" text-anchor="middle">Ferromagnet</text>
  <rect class="box" x="14" y="32" width="168" height="160" rx="6"/>
  <path class="s1" d="M46 77L46 53.3"/>
  <path class="f1" d="M46 47L49.7 55.2L42.3 55.2Z"/>
  <path class="s1" d="M98 77L98 53.3"/>
  <path class="f1" d="M98 47L101.7 55.2L94.3 55.2Z"/>
  <path class="s1" d="M150 77L150 53.3"/>
  <path class="f1" d="M150 47L153.7 55.2L146.3 55.2Z"/>
  <path class="s1" d="M46 127L46 103.3"/>
  <path class="f1" d="M46 97L49.7 105.2L42.3 105.2Z"/>
  <path class="s1" d="M98 127L98 103.3"/>
  <path class="f1" d="M98 97L101.7 105.2L94.3 105.2Z"/>
  <path class="s1" d="M150 127L150 103.3"/>
  <path class="f1" d="M150 97L153.7 105.2L146.3 105.2Z"/>
  <path class="s1" d="M46 177L46 153.3"/>
  <path class="f1" d="M46 147L49.7 155.2L42.3 155.2Z"/>
  <path class="s1" d="M98 177L98 153.3"/>
  <path class="f1" d="M98 147L101.7 155.2L94.3 155.2Z"/>
  <path class="s1" d="M150 177L150 153.3"/>
  <path class="f1" d="M150 147L153.7 155.2L146.3 155.2Z"/>
  <path class="axis" d="M24 322L172 322"/>
  <path class="grid" d="M98 222L98 322"/>
  <path class="s1" d="M24 251.4L27.7 257.5L31.4 263.2L35.1 268.7L38.8 273.9L42.5 278.7L46.2 283.2L49.9 287.5L53.6 291.4L57.3 295L61 298.2L64.7 301.2L68.4 303.9L72.1 306.2L75.8 308.2L79.5 310L83.2 311.4L86.9 312.5L90.6 313.2L94.3 313.7L98 313.9L101.7 313.7L105.4 313.2L109.1 312.5L112.8 311.4L116.5 310L120.2 308.2L123.9 306.2L127.6 303.9L131.3 301.2L135 298.2L138.7 295L142.4 291.4L146.1 287.5L149.8 283.2L153.5 278.7L157.2 273.9L160.9 268.7L164.6 263.2L168.3 257.5L172 251.4"/>
  <path class="s2" d="M24 223.9L27.7 230L31.4 235.8L35.1 241.2L38.8 246.4L42.5 251.2L46.2 255.8L49.9 260L53.6 263.9L57.3 267.5L61 270.8L64.7 273.7L68.4 276.4L72.1 278.7L75.8 280.8L79.5 282.5L83.2 283.9L86.9 285L90.6 285.8L94.3 286.2L98 286.4L101.7 286.2L105.4 285.8L109.1 285L112.8 283.9L116.5 282.5L120.2 280.8L123.9 278.7L127.6 276.4L131.3 273.7L135 270.8L138.7 267.5L142.4 263.9L146.1 260L149.8 255.8L153.5 251.2L157.2 246.4L160.9 241.2L164.6 235.7L168.3 230L172 223.9"/>
  <text class="t2" x="98" y="342" text-anchor="middle">−k to +k</text>
  <text class="t2" x="98" y="364" text-anchor="middle">large moment</text>
  <text class="th" x="286" y="20" text-anchor="middle">Antiferromagnet</text>
  <rect class="box" x="202" y="32" width="168" height="160" rx="6"/>
  <path class="s1" d="M234 76L234 54.3"/>
  <path class="f1" d="M234 48L237.7 56.2L230.3 56.2Z"/>
  <path class="s2" d="M286 48L286 69.7"/>
  <path class="f2" d="M286 76L282.3 67.8L289.7 67.8Z"/>
  <path class="s1" d="M338 76L338 54.3"/>
  <path class="f1" d="M338 48L341.7 56.2L334.3 56.2Z"/>
  <path class="s2" d="M234 98L234 119.7"/>
  <path class="f2" d="M234 126L230.3 117.8L237.7 117.8Z"/>
  <path class="s1" d="M286 126L286 104.3"/>
  <path class="f1" d="M286 98L289.7 106.2L282.3 106.2Z"/>
  <path class="s2" d="M338 98L338 119.7"/>
  <path class="f2" d="M338 126L334.3 117.8L341.7 117.8Z"/>
  <path class="s1" d="M234 176L234 154.3"/>
  <path class="f1" d="M234 148L237.7 156.2L230.3 156.2Z"/>
  <path class="s2" d="M286 148L286 169.7"/>
  <path class="f2" d="M286 176L282.3 167.8L289.7 167.8Z"/>
  <path class="s1" d="M338 176L338 154.3"/>
  <path class="f1" d="M338 148L341.7 156.2L334.3 156.2Z"/>
  <path class="axis" d="M212 322L360 322"/>
  <path class="grid" d="M286 222L286 322"/>
  <path class="s1" d="M212 243.9L215.7 250L219.4 255.8L223.1 261.2L226.8 266.4L230.5 271.2L234.2 275.8L237.9 280L241.6 283.9L245.3 287.5L249 290.8L252.7 293.7L256.4 296.4L260.1 298.7L263.8 300.8L267.5 302.5L271.2 303.9L274.9 305L278.6 305.8L282.3 306.2L286 306.4L289.7 306.2L293.4 305.8L297.1 305L300.8 303.9L304.5 302.5L308.2 300.8L311.9 298.7L315.6 296.4L319.3 293.7L323 290.8L326.7 287.5L330.4 283.9L334.1 280L337.8 275.8L341.5 271.2L345.2 266.4L348.9 261.2L352.6 255.8L356.3 250L360 243.9"/>
  <path class="s2 dash" d="M212 243.9L215.7 250L219.4 255.8L223.1 261.2L226.8 266.4L230.5 271.2L234.2 275.8L237.9 280L241.6 283.9L245.3 287.5L249 290.8L252.7 293.7L256.4 296.4L260.1 298.7L263.8 300.8L267.5 302.5L271.2 303.9L274.9 305L278.6 305.8L282.3 306.2L286 306.4L289.7 306.2L293.4 305.8L297.1 305L300.8 303.9L304.5 302.5L308.2 300.8L311.9 298.7L315.6 296.4L319.3 293.7L323 290.8L326.7 287.5L330.4 283.9L334.1 280L337.8 275.8L341.5 271.2L345.2 266.4L348.9 261.2L352.6 255.8L356.3 250L360 243.9"/>
  <text class="t2" x="286" y="342" text-anchor="middle">−k to +k</text>
  <text class="t2" x="286" y="364" text-anchor="middle">zero moment</text>
  <text class="th" x="474" y="20" text-anchor="middle">Ferrimagnet</text>
  <rect class="box" x="390" y="32" width="168" height="160" rx="6"/>
  <path class="s1" d="M422 79L422 51.3"/>
  <path class="f1" d="M422 45L425.7 53.2L418.3 53.2Z"/>
  <path class="s2" d="M474 53L474 64.7"/>
  <path class="f2" d="M474 71L470.3 62.8L477.7 62.8Z"/>
  <path class="s1" d="M526 79L526 51.3"/>
  <path class="f1" d="M526 45L529.7 53.2L522.3 53.2Z"/>
  <path class="s2" d="M422 103L422 114.7"/>
  <path class="f2" d="M422 121L418.3 112.8L425.7 112.8Z"/>
  <path class="s1" d="M474 129L474 101.3"/>
  <path class="f1" d="M474 95L477.7 103.2L470.3 103.2Z"/>
  <path class="s2" d="M526 103L526 114.7"/>
  <path class="f2" d="M526 121L522.3 112.8L529.7 112.8Z"/>
  <path class="s1" d="M422 179L422 151.3"/>
  <path class="f1" d="M422 145L425.7 153.2L418.3 153.2Z"/>
  <path class="s2" d="M474 153L474 164.7"/>
  <path class="f2" d="M474 171L470.3 162.8L477.7 162.8Z"/>
  <path class="s1" d="M526 179L526 151.3"/>
  <path class="f1" d="M526 145L529.7 153.2L522.3 153.2Z"/>
  <path class="axis" d="M400 322L548 322"/>
  <path class="grid" d="M474 222L474 322"/>
  <path class="s1" d="M400 245.8L403.7 251.8L407.4 257.6L411.1 263.1L414.8 268.2L418.5 273.1L422.2 277.6L425.9 281.8L429.6 285.8L433.3 289.3L437 292.6L440.7 295.6L444.4 298.2L448.1 300.6L451.8 302.6L455.5 304.3L459.2 305.8L462.9 306.8L466.6 307.6L470.3 308.1L474 308.2L477.7 308.1L481.4 307.6L485.1 306.8L488.8 305.8L492.5 304.3L496.2 302.6L499.9 300.6L503.6 298.2L507.3 295.6L511 292.6L514.7 289.3L518.4 285.8L522.1 281.8L525.8 277.6L529.5 273.1L533.2 268.2L536.9 263.1L540.6 257.6L544.3 251.8L548 245.8"/>
  <path class="s2" d="M400 229.5L403.7 235.6L407.4 241.4L411.1 246.8L414.8 252L418.5 256.8L422.2 261.4L425.9 265.6L429.6 269.5L433.3 273.1L437 276.4L440.7 279.3L444.4 282L448.1 284.3L451.8 286.4L455.5 288.1L459.2 289.5L462.9 290.6L466.6 291.4L470.3 291.8L474 292L477.7 291.8L481.4 291.4L485.1 290.6L488.8 289.5L492.5 288.1L496.2 286.4L499.9 284.3L503.6 282L507.3 279.3L511 276.4L514.7 273.1L518.4 269.5L522.1 265.6L525.8 261.4L529.5 256.8L533.2 252L536.9 246.8L540.6 241.4L544.3 235.6L548 229.5"/>
  <text class="t2" x="474" y="342" text-anchor="middle">−k to +k</text>
  <text class="t2" x="474" y="364" text-anchor="middle">partial moment</text>
  <text class="th" x="662" y="20" text-anchor="middle">Altermagnet</text>
  <rect class="box" x="578" y="32" width="168" height="160" rx="6"/>
  <path class="axis" d="M631 62L630.5 64L628.9 65.9L626.4 67.6L623.1 69L619.1 70.1L614.7 70.8L610 71L605.3 70.8L600.9 70.1L596.9 69L593.6 67.6L591.1 65.9L589.5 64L589 62L589.5 60L591.1 58.1L593.6 56.4L596.9 55L600.9 53.9L605.3 53.2L610 53L614.7 53.2L619.1 53.9L623.1 55L626.4 56.4L628.9 58.1L630.5 60Z" opacity="0.6"/>
  <path class="s1" d="M610 76L610 54.3"/>
  <path class="f1" d="M610 48L613.7 56.2L606.3 56.2Z"/>
  <path class="axis" d="M671 62L670.8 66.7L670.1 71.1L669 75.1L667.6 78.4L665.9 80.9L664 82.5L662 83L660 82.5L658.1 80.9L656.4 78.4L655 75.1L653.9 71.1L653.2 66.7L653 62L653.2 57.3L653.9 52.9L655 48.9L656.4 45.6L658.1 43.1L660 41.5L662 41L664 41.5L665.9 43.1L667.6 45.6L669 48.9L670.1 52.9L670.8 57.3Z" opacity="0.6"/>
  <path class="s2" d="M662 48L662 69.7"/>
  <path class="f2" d="M662 76L658.3 67.8L665.7 67.8Z"/>
  <path class="axis" d="M735 62L734.5 64L732.9 65.9L730.4 67.6L727.1 69L723.1 70.1L718.7 70.8L714 71L709.3 70.8L704.9 70.1L700.9 69L697.6 67.6L695.1 65.9L693.5 64L693 62L693.5 60L695.1 58.1L697.6 56.4L700.9 55L704.9 53.9L709.3 53.2L714 53L718.7 53.2L723.1 53.9L727.1 55L730.4 56.4L732.9 58.1L734.5 60Z" opacity="0.6"/>
  <path class="s1" d="M714 76L714 54.3"/>
  <path class="f1" d="M714 48L717.7 56.2L710.3 56.2Z"/>
  <path class="axis" d="M619 112L618.8 116.7L618.1 121.1L617 125.1L615.6 128.4L613.9 130.9L612 132.5L610 133L608 132.5L606.1 130.9L604.4 128.4L603 125.1L601.9 121.1L601.2 116.7L601 112L601.2 107.3L601.9 102.9L603 98.9L604.4 95.6L606.1 93.1L608 91.5L610 91L612 91.5L613.9 93.1L615.6 95.6L617 98.9L618.1 102.9L618.8 107.3Z" opacity="0.6"/>
  <path class="s2" d="M610 98L610 119.7"/>
  <path class="f2" d="M610 126L606.3 117.8L613.7 117.8Z"/>
  <path class="axis" d="M683 112L682.5 114L680.9 115.9L678.4 117.6L675.1 119L671.1 120.1L666.7 120.8L662 121L657.3 120.8L652.9 120.1L648.9 119L645.6 117.6L643.1 115.9L641.5 114L641 112L641.5 110L643.1 108.1L645.6 106.4L648.9 105L652.9 103.9L657.3 103.2L662 103L666.7 103.2L671.1 103.9L675.1 105L678.4 106.4L680.9 108.1L682.5 110Z" opacity="0.6"/>
  <path class="s1" d="M662 126L662 104.3"/>
  <path class="f1" d="M662 98L665.7 106.2L658.3 106.2Z"/>
  <path class="axis" d="M723 112L722.8 116.7L722.1 121.1L721 125.1L719.6 128.4L717.9 130.9L716 132.5L714 133L712 132.5L710.1 130.9L708.4 128.4L707 125.1L705.9 121.1L705.2 116.7L705 112L705.2 107.3L705.9 102.9L707 98.9L708.4 95.6L710.1 93.1L712 91.5L714 91L716 91.5L717.9 93.1L719.6 95.6L721 98.9L722.1 102.9L722.8 107.3Z" opacity="0.6"/>
  <path class="s2" d="M714 98L714 119.7"/>
  <path class="f2" d="M714 126L710.3 117.8L717.7 117.8Z"/>
  <path class="axis" d="M631 162L630.5 164L628.9 165.9L626.4 167.6L623.1 169L619.1 170.1L614.7 170.8L610 171L605.3 170.8L600.9 170.1L596.9 169L593.6 167.6L591.1 165.9L589.5 164L589 162L589.5 160L591.1 158.1L593.6 156.4L596.9 155L600.9 153.9L605.3 153.2L610 153L614.7 153.2L619.1 153.9L623.1 155L626.4 156.4L628.9 158.1L630.5 160Z" opacity="0.6"/>
  <path class="s1" d="M610 176L610 154.3"/>
  <path class="f1" d="M610 148L613.7 156.2L606.3 156.2Z"/>
  <path class="axis" d="M671 162L670.8 166.7L670.1 171.1L669 175.1L667.6 178.4L665.9 180.9L664 182.5L662 183L660 182.5L658.1 180.9L656.4 178.4L655 175.1L653.9 171.1L653.2 166.7L653 162L653.2 157.3L653.9 152.9L655 148.9L656.4 145.6L658.1 143.1L660 141.5L662 141L664 141.5L665.9 143.1L667.6 145.6L669 148.9L670.1 152.9L670.8 157.3Z" opacity="0.6"/>
  <path class="s2" d="M662 148L662 169.7"/>
  <path class="f2" d="M662 176L658.3 167.8L665.7 167.8Z"/>
  <path class="axis" d="M735 162L734.5 164L732.9 165.9L730.4 167.6L727.1 169L723.1 170.1L718.7 170.8L714 171L709.3 170.8L704.9 170.1L700.9 169L697.6 167.6L695.1 165.9L693.5 164L693 162L693.5 160L695.1 158.1L697.6 156.4L700.9 155L704.9 153.9L709.3 153.2L714 153L718.7 153.2L723.1 153.9L727.1 155L730.4 156.4L732.9 158.1L734.5 160Z" opacity="0.6"/>
  <path class="s1" d="M714 176L714 154.3"/>
  <path class="f1" d="M714 148L717.7 156.2L710.3 156.2Z"/>
  <path class="axis" d="M588 322L736 322"/>
  <path class="grid" d="M662 222L662 322"/>
  <path class="s1" d="M588 265.8L595.4 273.5L602.8 280.4L610.2 286.5L613.9 289.2L617.6 291.8L621.3 294.1L625 296.2L628.7 298.1L632.4 299.9L636.1 301.4L639.8 302.7L643.5 303.8L647.2 304.8L650.9 305.5L654.6 306L658.3 306.3L662 306.4L665.7 306.2L669.4 305.5L673.1 304.5L676.8 303L680.5 301.1L684.2 298.8L687.9 296L691.6 292.9L695.3 289.3L699 285.3L702.7 280.9L706.4 276L710.1 270.7L713.8 265L717.5 258.9L721.2 252.4L724.9 245.4L728.6 238L732.3 230.2L736 222"/>
  <path class="s2" d="M588 222L591.7 230.2L595.4 238L599.1 245.4L602.8 252.4L606.5 258.9L610.2 265L613.9 270.7L617.6 276L621.3 280.9L625 285.3L628.7 289.3L632.4 292.9L636.1 296L639.8 298.8L643.5 301.1L647.2 303L650.9 304.5L654.6 305.5L658.3 306.2L662 306.4L665.7 306.3L669.4 306L673.1 305.5L676.8 304.8L680.5 303.8L684.2 302.7L687.9 301.4L691.6 299.9L695.3 298.1L699 296.2L702.7 294.1L706.4 291.8L710.1 289.2L713.8 286.5L721.2 280.4L728.6 273.5L736 265.8"/>
  <text class="t2" x="662" y="342" text-anchor="middle">along y ← Γ → along x</text>
  <text class="t2" x="662" y="364" text-anchor="middle">zero moment</text>
  <text class="t2" x="14" y="212">energy</text>
</svg>
<figcaption>Four collinear orders, with spin-up and spin-down bands beneath (schematic). The antiferromagnet has equal and opposite sublattices related by a translation, which forces the two bands to coincide. In the altermagnet the ovals stand for the crystal environment, turned by 90° from one sublattice to the other. The moments still cancel, but the bands split, with opposite sign along the two perpendicular directions plotted here (each band still satisfies E(k) = E(−k)).</figcaption>
</figure>

| Order | Sublattices | Band spin splitting without spin-orbit coupling | Examples |
|---|---|---|---|
| Ferromagnet | all parallel | same sign everywhere | Fe, Co, Ni, CrI₃ |
| Antiferromagnet | equal and opposite, related by translation or inversion | none | MnO, NiO, La₂CuO₄ |
| Ferrimagnet | opposite, unequal | same sign everywhere | Fe₃O₄, yttrium iron garnet |
| Altermagnet | equal and opposite, related only by rotation | alternates around the zone | MnTe, CrSb |

**Antiferromagnets** order when $J < 0$, below the **Néel temperature**, which in two-sublattice mean-field theory is $k_BT_N = z\lvert J\rvert S(S+1)/3$. A magnetometer sees almost nothing, but neutrons carry a spin and show extra Bragg peaks; Shull and Smart used them to confirm the order in MnO in 1949. MnO orders at 116 K although its Curie-Weiss $\lvert\theta\rvert$ is about 610 K. A large ratio $\lvert\theta\rvert/T_N$ signals **frustration**: the bonds cannot all be satisfied at once. In extreme cases no order forms, and the ground state may be a **quantum spin liquid**.

**Ferrimagnets** include magnetite, Fe₃O₄, the original lodestone ($T_C \approx 858$ K). Its Fe³⁺ ions sit in equal numbers on two opposing sublattices and cancel; the Fe²⁺ ions remain and give about $4\,\mu_B$ per formula unit. If the two sublattices weaken at different rates on heating, the net moment can pass through zero at a **compensation temperature**.

**Altermagnets** were identified as a separate class in 2022 by Šmejkal, Sinova and Jungwirth. The two sublattices are equal and opposite, but because of their surroundings only a rotation maps one onto the other. The symmetry that forces spin-up and spin-down bands to coincide in an antiferromagnet is missing. The bands split by up to about an electronvolt, with a sign that alternates around the Brillouin zone in a d-, g- or i-wave pattern. Photoemission confirmed this in MnTe and CrSb in 2024. The attraction for spintronics is a spin-polarized current from a magnet without stray field. RuO₂, an early candidate, now looks nonmagnetic in bulk: muon and neutron experiments find no static order, while reports on thin films remain in dispute ([2025 study](https://arxiv.org/abs/2509.19932)).

### Itinerant magnetism and the Stoner criterion

In Fe, Co and Ni the magnetic electrons are also conduction electrons, and the moments are not whole numbers: 2.22, 1.72 and 0.61 $\mu_B$ per atom. In the **Stoner model**, moving electrons from the spin-down band to the spin-up band costs kinetic energy but gains exchange energy, measured by a parameter $I$. The susceptibility is enhanced to

$$\chi = \frac{\chi_P}{1 - I\,N(E_F)},$$

with $N(E_F)$ the density of states per spin per atom. When $I\,N(E_F) > 1$, the **Stoner criterion**, the gain exceeds the cost and the bands split by themselves. Narrow 3d bands have a high enough $N(E_F)$ in Fe, Co and Ni. Palladium falls just short, and its susceptibility is strongly enhanced.

Stoner theory describes the ground state well but overestimates $T_C$ several times over. Heating iron does not close the band splitting; it disorders the directions of moments that persist well above $T_C$.

### Spin waves and magnons

Flipping one spin in a ferromagnet breaks every bond around it. Spreading the flip over the whole crystal as a slow twist costs far less. These are **spin waves**, and their quanta are **magnons**. For a Heisenberg ferromagnet,

$$\hbar\omega_{\mathbf{k}} = JS\sum_{\boldsymbol{\delta}}\left(1 - \cos\mathbf{k}\cdot\boldsymbol{\delta}\right) \;\xrightarrow{\text{chain}}\; 2JS\,(1 - \cos ka) \approx JSa^2k^2,$$

summed over nearest-neighbour vectors $\boldsymbol{\delta}$. For an antiferromagnetic chain, linear spin-wave theory gives $2\lvert J\rvert S\lvert\sin ka\rvert$, linear at small $k$ like sound.

<figure class="fig fig--small">
<svg viewBox="0 0 720 320" role="img" aria-label="One-dimensional dispersion of ferromagnetic magnons, quadratic at small k, and antiferromagnetic magnons, linear at small k">
  <path class="grid" d="M64 268L514 268"/>
  <text class="t2" x="56" y="272.5" text-anchor="end">0</text>
  <path class="grid" d="M64 214L514 214"/>
  <text class="t2" x="56" y="218.5" text-anchor="end">1</text>
  <path class="grid" d="M64 160.1L514 160.1"/>
  <text class="t2" x="56" y="164.6" text-anchor="end">2</text>
  <path class="grid" d="M64 106.1L514 106.1"/>
  <text class="t2" x="56" y="110.6" text-anchor="end">3</text>
  <path class="grid" d="M64 52.2L514 52.2"/>
  <text class="t2" x="56" y="56.7" text-anchor="end">4</text>
  <path class="grid" d="M64 36L64 268"/>
  <text class="t2" x="64" y="287" text-anchor="middle">0</text>
  <path class="grid" d="M289 36L289 268"/>
  <text class="t2" x="289" y="287" text-anchor="middle">π/2</text>
  <path class="grid" d="M514 36L514 268"/>
  <text class="t2" x="514" y="287" text-anchor="middle">π</text>
  <path class="axis" d="M64 268L514 268"/>
  <path class="axis" d="M64 36L64 268"/>
  <text class="t2" x="289" y="309" text-anchor="middle">ka</text>
  <text class="t2" x="20" y="24">energy (|J|S)</text>
  <path class="s1" d="M64 268L75.3 267.7L86.7 266.6L98 265L109.4 262.6L120.7 259.6L132.1 256L143.4 251.8L154.8 247.1L169.9 239.8L185 231.7L203.9 220.5L226.6 205.6L249.3 189.6L272 172.9L294.7 155.8L317.4 138.9L340.1 122.4L362.7 107L381.6 95.1L396.8 86.4L411.9 78.5L423.2 73.1L434.6 68.3L445.9 64.1L457.3 60.5L468.6 57.6L480 55.2L491.3 53.5L502.7 52.5L514 52.2"/>
  <path class="s2" d="M64 268L86.7 251L109.4 234.4L132.1 218.6L151 206.4L166.1 197.4L181.2 189.2L196.4 181.9L207.7 177L219 172.7L230.4 169L241.7 165.9L253.1 163.5L264.4 161.7L275.8 160.6L287.1 160.1L298.5 160.3L309.8 161.2L321.1 162.8L332.5 165L343.8 167.9L355.2 171.4L366.5 175.5L377.9 180.2L393 187.3L408.1 195.3L427 206.4L449.7 221.2L472.4 237.1L495.1 253.8L514 268"/>
  <path class="s1 dash" d="M64 268L75.3 267.7L86.7 266.6L98 265L109.4 262.6L120.7 259.5L132.1 255.8L143.4 251.4L154.8 246.3L166.1 240.6L177.4 234.2L188.8 227.1L200.1 219.3L211.5 210.8L222.8 201.7L234.2 191.9L245.5 181.4L260.6 166.3L275.8 150.1L290.9 132.6L306 114L321.1 94.1L336.3 73.1L351.4 50.8L359 39.2"/>
  <path class="s2 dash" d="M64 268L86.7 250.9L109.4 233.8L132.1 216.7L154.8 199.6L177.4 182.5L200.1 165.4L222.8 148.4L245.5 131.3L268.2 114.2L290.9 97.1L313.6 80L336.3 62.9L359 45.8"/>
  <text class="th" x="400.6" y="106.1">ferromagnet</text>
  <text class="th" x="364.8" y="200.6" text-anchor="end">antiferro-</text>
  <text class="th" x="364.8" y="219.4" text-anchor="end">magnet</text>
  <text class="t2" x="526" y="56.2">dashed: k²</text>
  <text class="t2" x="526" y="74.2">(slow start,</text>
  <text class="t2" x="526" y="92.2">many thermal magnons)</text>
  <text class="t2" x="526" y="187.1">dashed: linear</text>
  <text class="t2" x="526" y="205.1">(sound-like)</text>
</svg>
<figcaption>Magnons of a spin chain in linear spin-wave theory. At long wavelength the ferromagnet has far more low-energy states than a sound-like branch would, which is why its magnetization falls as T to the power 3/2.</figcaption>
</figure>

| In three dimensions | Ferromagnetic magnons | Antiferromagnetic magnons | Acoustic phonons |
|---|---|---|---|
| Energy at small $k$ | $Dk^2$ | $\hbar c k$ | $\hbar v_s k$ |
| Heat capacity | $T^{3/2}$ | $T^3$ | $T^3$ |
| Loss of order on warming | $T^{3/2}$ (Bloch law) | $T^2$ | n/a |
| Polarizations | 1 | 2 | 3 |

Each magnon removes one unit of spin, so the magnetization falls as $M(T) = M(0)\,[1 - (T/T_0)^{3/2}]$. This is a far faster start than the exponential predicted by mean-field theory, which has no low-energy excitations. In antiferromagnets even the ground state contains zero-point spin waves: for spin ½ on a square lattice they reduce the ordered moment to about 60% of its classical value. Magnon dispersions are measured with inelastic neutron and resonant X-ray scattering.

### Anisotropy, domains, and hysteresis

A piece of iron is usually not a magnet, though each region of it is fully magnetized. It splits into **domains** pointing different ways, which removes the energy stored in an external field. The walls between them are not sharp. Exchange (stiffness $A$) wants a gradual rotation, while **magnetocrystalline anisotropy** (energy density $K$) wants every spin along a favoured axis. The compromise has width and energy per area

$$\delta_w \approx \pi\sqrt{\frac{A}{K}}, \qquad \sigma_w \approx 4\sqrt{AK}.$$

For iron, $A \approx 2\times10^{-11}$ J/m and $K \approx 4.8\times10^4$ J/m³ give $\delta_w \approx 64$ nm, a few hundred atoms.

A field grows favourable domains by moving walls. Defects pin the walls, so the magnetization lags behind the field: **hysteresis**. Engineering uses both extremes.

- **Soft magnets** have low $K$ and few pinning sites, so walls move easily and little energy is lost per cycle. Silicon steel and permalloy serve in transformers and motors.
- **Hard magnets** have high $K$ and resist reversal. Nd₂Fe₁₄B and SmCo₅ are the strong permanent magnets, rated by the energy product $(BH)_{\max}$.
- **Very small particles** hold a single domain. Below a certain size, heat alone can flip them (**superparamagnetism**), which limits the grain size in magnetic recording.

## See also

- [Condensed Matter Physics](./): band theory and the density of states.
- [Lattice Dynamics & Phonons](lattice-dynamics.html): the vibrations that dominate resistance and heat capacity.
- [Superconductivity & Topology](emergent-phases.html): what else interacting electrons do.
- [Phase Transitions](../statistical-mechanics/phase-transitions-and-advanced.html): critical behaviour, with an interactive Ising model.
- [Experimental Techniques](experimental-techniques.html): quantum oscillations, photoemission and neutron scattering.
