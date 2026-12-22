---
layout: docs
title: "Astrophysics: Compact Objects & High Energy"
description: "White dwarfs, neutron stars and accreting black holes: the limits on their mass, how they shine, and the bursts and jets they produce."
permalink: /docs/physics/astrophysics/compact-objects.html
---

When fusion ends, gravity is left facing quantum mechanics. This page derives the mass at which quantum pressure loses, then follows what the winners and losers do: spin, accrete, launch jets and collide. How stars reach this point is covered in [Stellar Structure & Evolution](stars.html); the spacetime of [black holes](../relativity/black-holes.html) has its own page.

| | White dwarf | Neutron star | Stellar black hole |
|---|---|---|---|
| Typical mass | $0.6\,M_\odot$ | $1.4\,M_\odot$ | 5 to $40\,M_\odot$ |
| Radius | 9,000 km | 12 km | $2.95\ \text{km}\times M/M_\odot$ |
| Central density | $10^6$ to $10^9\ \text{g/cm}^3$ | near $10^{15}\ \text{g/cm}^3$ | not defined |
| Support | Electron degeneracy | Nuclear repulsion and neutron degeneracy | None |
| $GM/Rc^2$ | $10^{-4}$ | 0.2 | 0.5 |

The last row is roughly the energy released per unit rest mass when matter falls onto the object. (A black hole has no surface to hit, so there the release comes from the accretion disc: 6% without spin, up to 42% at maximal spin.) It explains why these are the brightest engines known: hydrogen fusion yields 0.007.

## Degeneracy pressure

Electrons are fermions, so packing $n$ of them into unit volume forces them into states of high momentum even at zero temperature. Each has room $\Delta x \sim n^{-1/3}$ and hence momentum $p \sim \hbar n^{1/3}$. Pressure is momentum flux, $P \sim n\,p\,v$:

$$
P \sim \frac{\hbar^2 n^{5/3}}{m_e} \quad (v = p/m_e), \qquad
P \sim \hbar c\, n^{4/3} \quad (v \to c).
$$

Exact coefficients come from [filling a Fermi sphere](../statistical-mechanics/classical-and-quantum.html#the-degenerate-fermi-gas). Light particles press hardest in the first regime, so electrons support a white dwarf while the ions supply the mass.

Balance the first form against gravity, $P \sim GM^2/R^4$, with $n \propto M/R^3$:

$$
\frac{M^{5/3}}{R^5} \propto \frac{M^2}{R^4} \quad\Longrightarrow\quad R \propto M^{-1/3} .
$$

A heavier white dwarf is *smaller*. Added mass squeezes the electrons to higher momentum until they become relativistic, and then the argument changes.

## The Chandrasekhar limit

Use energies, following Landau. Take a star of $N$ nucleons with about as many electrons and radius $R$. In the relativistic regime each electron has energy $\hbar c N^{1/3}/R$, and each nucleon has gravitational energy $-GNm_p^2/R$:

$$
E(R) \sim \frac{\hbar c N^{1/3} - G N m_p^2}{R} .
$$

Both terms scale as $1/R$, so size cannot settle the contest. If the numerator is positive, the star expands until its electrons are non-relativistic and finds equilibrium. If it is negative, shrinking always lowers the energy and nothing stops the collapse. The boundary is

$$
N_{\max} \sim \left(\frac{\hbar c}{G m_p^2}\right)^{3/2} \approx 2\times10^{57},
\qquad M \sim N_{\max} m_p \approx 1.9\,M_\odot .
$$

A stellar mass has emerged from $\hbar$, $c$, $G$ and the mass of the proton, with no astronomical input. Solving the structure equation exactly for a $\rho^{4/3}$ gas gives

$$
M_{\text{Ch}} = \frac{\omega_3\sqrt{3\pi}}{2}\left(\frac{\hbar c}{G}\right)^{3/2}\frac{1}{(\mu_e m_u)^2}
= \frac{5.83}{\mu_e^2}\,M_\odot = 1.46\,M_\odot ,
$$

with $\omega_3 = 2.018$ from the Lane–Emden equation and $\mu_e = 2$ nucleons per electron for helium, carbon or oxygen. Coulomb corrections and general relativity lower it to about $1.4\,M_\odot$.

<figure class="fig">
<svg viewBox="0 0 720 380" role="img" aria-label="White dwarf mass-radius relation computed from the relativistic electron gas, compared with the non-relativistic result and three observed stars">
  <path class="grid" d="M64.0 18V332"/>
  <text class="t2" x="64" y="350" text-anchor="middle">0</text>
  <path class="grid" d="M170.7 18V332"/>
  <text class="t2" x="171" y="350" text-anchor="middle">0.25</text>
  <path class="grid" d="M277.3 18V332"/>
  <text class="t2" x="277" y="350" text-anchor="middle">0.5</text>
  <path class="grid" d="M384.0 18V332"/>
  <text class="t2" x="384" y="350" text-anchor="middle">0.75</text>
  <path class="grid" d="M490.7 18V332"/>
  <text class="t2" x="491" y="350" text-anchor="middle">1</text>
  <path class="grid" d="M597.3 18V332"/>
  <text class="t2" x="597" y="350" text-anchor="middle">1.25</text>
  <path class="grid" d="M704.0 18V332"/>
  <text class="t2" x="704" y="350" text-anchor="middle">1.5</text>
  <path class="grid" d="M64 332.0H704"/>
  <text class="t2" x="56" y="336" text-anchor="end">0</text>
  <path class="grid" d="M64 269.2H704"/>
  <text class="t2" x="56" y="273" text-anchor="end">0.5</text>
  <path class="grid" d="M64 206.4H704"/>
  <text class="t2" x="56" y="210" text-anchor="end">1</text>
  <path class="grid" d="M64 143.6H704"/>
  <text class="t2" x="56" y="148" text-anchor="end">1.5</text>
  <path class="grid" d="M64 80.8H704"/>
  <text class="t2" x="56" y="85" text-anchor="end">2</text>
  <path class="grid" d="M64 18.0H704"/>
  <text class="t2" x="56" y="22" text-anchor="end">2.5</text>
  <path class="axis" d="M64 18V332H704"/>
  <text x="384" y="372" text-anchor="middle">mass (solar masses)</text>
  <text transform="translate(16 175) rotate(-90)" text-anchor="middle">radius (hundredths of R☉)</text>
  <path class="s2 dash" d="M123.7 23.2L140.5 47.7L162.0 70.2L189.5 91.0L224.8 110.1L270.0 127.7L328.0 143.9L402.2 158.8L497.3 172.5L619.1 185.2"/>
  <path class="s1" d="M122.4 27.4L134.6 47.8L149.0 66.9L165.8 84.9L185.3 101.8L207.5 117.8L232.5 132.8L260.0 146.9L289.7 160.3L321.2 172.9L353.9 184.8L386.9 196.0L419.7 206.6L451.4 216.6L481.6 226.0L509.8 234.8L535.5 243.1L558.8 250.8L579.4 258.0L597.4 264.7L612.9 271.0L626.2 276.8L637.4 282.1L646.7 287.0L654.4 291.6L660.7 295.7L665.9 299.5L670.0 303.0L673.3 306.1L678.0 311.5L680.9 315.9L683.3 320.9L684.7 325.3"/>
  <path class="edge dash" d="M685.2 18V332"/>
  <text class="t2" x="678" y="36" text-anchor="end">Chandrasekhar mass</text>
  <path class="edge" d="M493.7 230.3H503.0M498.3 230.9V229.7"/>
  <circle class="f3" cx="498.3" cy="230.3" r="4.5"/>
  <text x="508" y="222">Sirius B</text>
  <path class="edge" d="M300.8 167.7H316.2M308.5 170.2V165.2"/>
  <circle class="f3" cx="308.5" cy="167.7" r="4.5"/>
  <text x="295" y="176" text-anchor="end">40 Eridani B</text>
  <path class="edge" d="M314.0 177.3H319.1M316.6 181.3V173.2"/>
  <circle class="f3" cx="316.6" cy="177.3" r="4.5"/>
  <text x="308" y="195" text-anchor="end">Procyon B</text>
  <text class="t2" x="525" y="153" text-anchor="middle">non-relativistic: R ∝ M⁻¹ᐟ³</text>
  <text class="t2" x="405" y="232" text-anchor="end">relativistic electron gas</text>
</svg>
<figcaption>White dwarf structure integrated numerically with the zero-temperature electron equation of state for two nucleons per electron. Special relativity turns a gentle decline into a cliff. Three stars with measured masses and radii fall close to it. Real stars depart by a few percent because they are warm, carry thin outer layers and differ in composition.</figcaption>
</figure>

White dwarfs have no fuel. They radiate stored heat for billions of years, and since cooling is calculable, the faintest ones date the Galactic disc. As they cool, their ions crystallise and release latent heat, which Gaia detected in 2019 as a pile-up of stars on the cooling sequence.

## Neutron stars

Above the Chandrasekhar mass, electrons are forced into protons and the collapse continues until nucleons touch. Repeat the energy argument with neutrons: the limiting mass is similar, since it contains only the nucleon mass, but the radius shrinks by $m_e/m_n$, from thousands of kilometres to a few.

The estimate is not enough here. Gravity is relativistic, so pressure itself gravitates, as in the Tolman–Oppenheimer–Volkoff equation:

$$
\frac{dP}{dr} = -\frac{G\,(\rho + P/c^2)\,(m + 4\pi r^3 P/c^2)}{r^2\,(1 - 2Gm/rc^2)} .
$$

Each added factor strengthens gravity as pressure rises, so there is a maximum mass whatever the material. In 1939 Oppenheimer and Volkoff found $0.7\,M_\odot$ for free neutrons, *below* the mass of real neutron stars. The repulsion between nucleons at short range therefore does most of the work, and measuring masses and radii measures nuclear physics at densities no laboratory can reach.

<figure class="fig">
<svg viewBox="0 0 720 440" role="img" aria-label="Neutron star mass-radius curves for several equations of state with NICER measurements and heavy pulsar masses">
  <path class="grid" d="M135.1 18V392"/>
  <text class="t2" x="135" y="410" text-anchor="middle">8</text>
  <path class="grid" d="M277.3 18V392"/>
  <text class="t2" x="277" y="410" text-anchor="middle">10</text>
  <path class="grid" d="M419.6 18V392"/>
  <text class="t2" x="420" y="410" text-anchor="middle">12</text>
  <path class="grid" d="M561.8 18V392"/>
  <text class="t2" x="562" y="410" text-anchor="middle">14</text>
  <path class="grid" d="M704.0 18V392"/>
  <text class="t2" x="704" y="410" text-anchor="middle">16</text>
  <path class="grid" d="M64 392.0H704"/>
  <text class="t2" x="56" y="396" text-anchor="end">0</text>
  <path class="grid" d="M64 322.7H704"/>
  <text class="t2" x="56" y="327" text-anchor="end">0.5</text>
  <path class="grid" d="M64 253.5H704"/>
  <text class="t2" x="56" y="257" text-anchor="end">1</text>
  <path class="grid" d="M64 184.2H704"/>
  <text class="t2" x="56" y="188" text-anchor="end">1.5</text>
  <path class="grid" d="M64 115.0H704"/>
  <text class="t2" x="56" y="119" text-anchor="end">2</text>
  <path class="grid" d="M64 45.7H704"/>
  <text class="t2" x="56" y="50" text-anchor="end">2.5</text>
  <path class="axis" d="M64 18V392H704"/>
  <text x="384" y="432" text-anchor="middle">radius (km)</text>
  <text transform="translate(16 205) rotate(-90)" text-anchor="middle">mass (solar masses)</text>
  <rect class="w4" x="64" y="94.2" width="640" height="19.4"/>
  <text class="t2" x="697" y="87" text-anchor="end">PSR J0740+6620: 2.08 ± 0.07 M☉</text>
  <path class="box" d="M64 18V63.7L133.2 18Z"/>
  <text class="t2" x="70" y="38">black</text>
  <text class="t2" x="70" y="53">hole</text>
  <path class="s8" d="M698.4 324.5L667.1 321.8L636.1 319.1L605.6 316.4L575.5 313.8L545.8 311.3L516.6 308.9L487.8 306.5L459.5 304.3L431.6 302.3L404.2 300.5L377.4 298.8L351.0 297.4L325.3 296.1L300.1 295.1L275.5 294.4L251.5 293.9L228.2 293.7L205.5 293.7"/>
  <path class="s1" d="M684.5 365.5L604.1 362.1L544.9 358.2L500.6 353.8L467.1 348.9L441.5 343.4L421.9 337.4L406.4 330.5L392.7 321.2L383.3 310.4L377.4 298.2L374.1 284.6L372.6 269.7L372.2 253.6L372.0 236.6L371.7 219.0L370.7 201.2L368.6 183.6L365.3 166.9L360.6 151.4L354.4 137.4L346.7 124.9L337.6 114.2L327.3 105.5L315.8 98.7L303.4 93.7L290.3 90.6L276.7 89.1L262.9 89.1L249.0 90.3"/>
  <path class="s3" d="M668.5 363.3L594.6 359.1L541.7 354.2L503.5 348.7L475.7 342.4L455.6 335.4L441.0 327.6L430.7 318.9L423.5 309.3L418.5 299.0L415.0 287.8L412.5 275.9L410.5 263.3L408.6 250.2L406.6 236.6L404.1 222.7L400.9 208.8L396.8 195.1L391.8 181.7L385.9 169.2L379.1 157.9L371.2 147.5L362.3 138.3L352.3 130.3L341.5 123.6L329.9 118.1L317.6 113.8L304.8 110.8L291.5 109.0L278.0 108.3L264.4 108.5"/>
  <path class="s7" d="M643.4 363.4L562.2 358.0L509.6 351.5L475.6 344.0L454.2 335.1L441.6 324.9L435.1 313.3L432.9 300.1L433.6 285.3L436.3 268.5L440.1 250.0L444.2 230.3L447.9 209.5L450.7 188.2L452.0 166.8L451.6 145.9L449.2 126.1L444.7 107.7L438.1 91.3L430.4 78.5L422.1 69.2L412.4 62.1L401.5 56.9L389.5 53.7L376.7 52.0L363.3 51.8L349.5 52.9"/>
  <path class="s2" d="M619.1 328.2L603.3 319.8L591.8 310.5L583.4 300.3L577.5 289.2L573.3 277.3L570.2 264.4L567.7 250.8L565.5 236.5L563.3 222.1L561.1 210.8L558.0 200.0L554.0 189.6L548.9 179.8L542.8 170.5L535.6 161.9L527.4 153.8L518.4 146.4L508.4 139.7L497.6 133.7L486.3 128.6L474.8 124.2L462.7 120.7L450.1 117.8L437.1 115.6L423.7 114.1L410.0 113.3L396.2 113.0L382.2 113.4"/>
  <text class="t2" x="172" y="281" text-anchor="end">free neutrons (1939)</text>
  <text x="259" y="83" text-anchor="end">APR4</text>
  <text x="269" y="124" text-anchor="end">SLy</text>
  <text x="363" y="43" text-anchor="middle">MPA1</text>
  <text x="404" y="131">H4</text>
  <path class="edge" d="M391.8 104.9H545.4M454.4 114.4V95.3"/>
  <circle class="f5" cx="454.4" cy="104.9" r="4.5"/>
  <path class="edge" d="M236.8 192.5H369.8M298.0 202.2V182.8"/>
  <circle class="f5" cx="298.0" cy="192.5" r="4.5"/>
  <text class="t2" x="288" y="211" text-anchor="end">J0614−3329</text>
  <path class="edge" d="M329.2 195.6H441.6M374.0 200.7V190.5"/>
  <circle class="f5" cx="374.0" cy="195.6" r="4.5"/>
  <text class="t2" x="384" y="214">J0437−4715</text>
</svg>
<figcaption>Mass–radius curves obtained by integrating the equation above for free neutrons and for four published equations of state (piecewise-polytrope fits of Read et al. 2009). Any viable curve must reach the shaded band. Points with 68% error bars are NICER X-ray results: PSR J0740+6620 (Salmi et al. 2024), J0437−4715 (Choudhury et al. 2024) and J0614−3329 (Mauviard et al. 2025).</figcaption>
</figure>

What the data say as of December 2026:

- **Maximum mass.** PSR J0740+6620 is secure at $2.08 \pm 0.07\,M_\odot$ from the Shapiro delay of its signal past its companion. PSR J0952−0607 may be heavier, $2.35 \pm 0.11\,M_\odot$, but that relies on modelling the light of an irradiated companion.
- **Radius.** NICER follows hot spots as they rotate and reads the radius from the bending of their light. Most results lie between 11 and 13 km. They are model dependent: an independent analysis of J0437−4715 gives a 68% range of about 11.8 to 15.1 km, against $11.4^{+0.95}_{-0.63}$ km in the figure.
- **Deformability.** The tides in GW170817 were small, which rules out the largest radii and gives about $11.9 \pm 1.4$ km.

From the outside in, a neutron star has an atmosphere centimetres thick, a crystalline crust of increasingly neutron-rich nuclei about 1 km deep, and a fluid core of superfluid neutrons with a few percent protons and electrons. Whether the centre holds deconfined quarks is unknown. Surface gravity is $10^{11}$ times the Earth's, and light leaving the surface is redshifted by about 24%.

## Pulsars

Collapse conserves angular momentum and magnetic flux. Shrinking a core by a factor of several hundred spins it up by the square of that factor, to periods of milliseconds, and amplifies its field to around $10^{12}$ G ($10^8$ T). If the magnetic axis is tilted, radio beams from the poles sweep the sky.

{% include lab.html id="pulsar" title="Pulsar beam geometry" caption="A pulse is seen only when a beam crosses the line of sight. Both angles are measured from the spin axis. Move the observer away from the magnetic tilt and the pulse narrows, then disappears. Set both angles near 90° to see a second pulse from the opposite pole. The lower plot shows the swing of the polarization angle, which is how the tilt is actually measured; the marked points are where there is a signal to measure. Beam brightness across the cone is illustrative." %}

Most neutron stars are never seen as pulsars, because their beams miss us. For a narrow beam, the fraction of directions swept is $2\sin\alpha\sin\rho$, for tilt $\alpha$ and half-width $\rho$. A beam of 10° half-width tilted at 45° covers only 25% of the sky.

### Spin-down

A rotating magnet radiates. Equating the loss of rotational energy with the power of a magnetic dipole gives three estimates from two timing numbers, the period $P$ and its derivative $\dot P$:

$$
\dot E = \frac{4\pi^2 I \dot P}{P^3}, \qquad
\tau = \frac{P}{2\dot P}, \qquad
B \approx 3.2\times10^{19}\ \text{G}\,\sqrt{P\dot P} \quad (P \text{ in seconds}).
$$

**The Crab pulsar.** $P = 33.4$ ms and $\dot P = 4.2\times10^{-13}$. With $I = 10^{38}\ \text{kg m}^2$, $\dot E = 4.5\times10^{31}$ W, or 116,000 Suns, which matches the power needed to light the Crab Nebula. The field is $3.8\times10^{12}$ G. The characteristic age is 1,260 years; the supernova was recorded in 1054, so the true age is 972. The estimate assumes the star was born spinning much faster than now, and it was not.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 560" role="img" aria-label="Pulsar period against period derivative for the ATNF catalogue with lines of constant magnetic field and age">
  <path class="grid" d="M70.0 18V512"/>
  <text class="t2" x="70" y="530" text-anchor="middle">1 ms</text>
  <path class="grid" d="M214.1 18V512"/>
  <text class="t2" x="214" y="530" text-anchor="middle">10 ms</text>
  <path class="grid" d="M358.2 18V512"/>
  <text class="t2" x="358" y="530" text-anchor="middle">100 ms</text>
  <path class="grid" d="M502.3 18V512"/>
  <text class="t2" x="502" y="530" text-anchor="middle">1 s</text>
  <path class="grid" d="M646.4 18V512"/>
  <text class="t2" x="646" y="530" text-anchor="middle">10 s</text>
  <path class="grid" d="M70 492.6H704"/>
  <text class="t2" x="62" y="497" text-anchor="end">10⁻²¹</text>
  <path class="grid" d="M70 414.8H704"/>
  <text class="t2" x="62" y="419" text-anchor="end">10⁻¹⁹</text>
  <path class="grid" d="M70 337.0H704"/>
  <text class="t2" x="62" y="341" text-anchor="end">10⁻¹⁷</text>
  <path class="grid" d="M70 259.2H704"/>
  <text class="t2" x="62" y="263" text-anchor="end">10⁻¹⁵</text>
  <path class="grid" d="M70 181.4H704"/>
  <text class="t2" x="62" y="185" text-anchor="end">10⁻¹³</text>
  <path class="grid" d="M70 103.6H704"/>
  <text class="t2" x="62" y="108" text-anchor="end">10⁻¹¹</text>
  <path class="grid" d="M70 25.8H704"/>
  <text class="t2" x="62" y="30" text-anchor="end">10⁻⁹</text>
  <path class="axis" d="M70 18V512H704"/>
  <text x="387" y="552" text-anchor="middle">spin period P</text>
  <text transform="translate(16 265) rotate(-90)" text-anchor="middle">period derivative (s/s)</text>
  <path class="edge dash" d="M70.0 454.1L76.4 455.8L82.7 457.5L89.1 459.2L95.5 460.9L101.9 462.7L108.2 464.4L114.6 466.1L121.0 467.8L127.3 469.5L133.7 471.3L140.1 473.0L146.5 474.7L152.8 476.4L159.2 478.1L165.6 479.9L171.9 481.6L178.3 483.3L184.7 485.0L191.1 486.7L197.4 488.5L203.8 490.2L210.2 491.9L216.6 493.6L222.9 495.3L229.3 497.1L235.7 498.8L242.0 500.5L248.4 502.2L254.8 503.9L261.2 505.7L267.5 507.4L273.9 509.1L280.3 510.8"/>
  <path class="edge dash" d="M70.0 298.5L76.4 300.2L82.7 301.9L89.1 303.6L95.5 305.3L101.9 307.1L108.2 308.8L114.6 310.5L121.0 312.2L127.3 313.9L133.7 315.7L140.1 317.4L146.5 319.1L152.8 320.8L159.2 322.5L165.6 324.3L171.9 326.0L178.3 327.7L184.7 329.4L191.1 331.1L197.4 332.9L203.8 334.6L210.2 336.3L216.6 338.0L222.9 339.7L229.3 341.5L235.7 343.2L242.0 344.9L248.4 346.6L254.8 348.3L261.2 350.1L267.5 351.8L273.9 353.5L280.3 355.2L286.6 356.9L293.0 358.7L299.4 360.4L305.8 362.1L312.1 363.8L318.5 365.5L324.9 367.3L331.2 369.0L337.6 370.7L344.0 372.4L350.4 374.1L356.7 375.9L363.1 377.6L369.5 379.3L375.8 381.0L382.2 382.7L388.6 384.5L395.0 386.2L401.3 387.9L407.7 389.6L414.1 391.3L420.5 393.1L426.8 394.8L433.2 396.5L439.6 398.2L445.9 399.9L452.3 401.7L458.7 403.4L465.1 405.1L471.4 406.8L477.8 408.5L484.2 410.3L490.5 412.0L496.9 413.7L503.3 415.4L509.7 417.2L516.0 418.9L522.4 420.6L528.8 422.3L535.1 424.0L541.5 425.8L547.9 427.5L554.3 429.2L560.6 430.9L567.0 432.6L573.4 434.4L579.7 436.1L586.1 437.8L592.5 439.5L598.9 441.2L605.2 443.0L611.6 444.7L618.0 446.4L624.4 448.1L630.7 449.8L637.1 451.6L643.5 453.3L649.8 455.0L656.2 456.7L662.6 458.4L669.0 460.2L675.3 461.9L681.7 463.6L688.1 465.3L694.4 467.0L700.8 468.8"/>
  <path class="edge dash" d="M70.0 142.9L76.4 144.6L82.7 146.3L89.1 148.0L95.5 149.8L101.9 151.5L108.2 153.2L114.6 154.9L121.0 156.6L127.3 158.4L133.7 160.1L140.1 161.8L146.5 163.5L152.8 165.2L159.2 167.0L165.6 168.7L171.9 170.4L178.3 172.1L184.7 173.8L191.1 175.6L197.4 177.3L203.8 179.0L210.2 180.7L216.6 182.4L222.9 184.2L229.3 185.9L235.7 187.6L242.0 189.3L248.4 191.0L254.8 192.8L261.2 194.5L267.5 196.2L273.9 197.9L280.3 199.6L286.6 201.4L293.0 203.1L299.4 204.8L305.8 206.5L312.1 208.2L318.5 210.0L324.9 211.7L331.2 213.4L337.6 215.1L344.0 216.8L350.4 218.6L356.7 220.3L363.1 222.0L369.5 223.7L375.8 225.4L382.2 227.2L388.6 228.9L395.0 230.6L401.3 232.3L407.7 234.0L414.1 235.8L420.5 237.5L426.8 239.2L433.2 240.9L439.6 242.6L445.9 244.4L452.3 246.1L458.7 247.8L465.1 249.5L471.4 251.2L477.8 253.0L484.2 254.7L490.5 256.4L496.9 258.1L503.3 259.8L509.7 261.6L516.0 263.3L522.4 265.0L528.8 266.7L535.1 268.4L541.5 270.2L547.9 271.9L554.3 273.6L560.6 275.3L567.0 277.0L573.4 278.8L579.7 280.5L586.1 282.2L592.5 283.9L598.9 285.6L605.2 287.4L611.6 289.1L618.0 290.8L624.4 292.5L630.7 294.2L637.1 296.0L643.5 297.7L649.8 299.4L656.2 301.1L662.6 302.8L669.0 304.6L675.3 306.3L681.7 308.0L688.1 309.7L694.4 311.4L700.8 313.2"/>
  <path class="edge dash" d="M184.7 18.2L191.1 20.0L197.4 21.7L203.8 23.4L210.2 25.1L216.6 26.8L222.9 28.6L229.3 30.3L235.7 32.0L242.0 33.7L248.4 35.4L254.8 37.2L261.2 38.9L267.5 40.6L273.9 42.3L280.3 44.0L286.6 45.8L293.0 47.5L299.4 49.2L305.8 50.9L312.1 52.6L318.5 54.4L324.9 56.1L331.2 57.8L337.6 59.5L344.0 61.2L350.4 63.0L356.7 64.7L363.1 66.4L369.5 68.1L375.8 69.8L382.2 71.6L388.6 73.3L395.0 75.0L401.3 76.7L407.7 78.4L414.1 80.2L420.5 81.9L426.8 83.6L433.2 85.3L439.6 87.0L445.9 88.8L452.3 90.5L458.7 92.2L465.1 93.9L471.4 95.6L477.8 97.4L484.2 99.1L490.5 100.8L496.9 102.5L503.3 104.2L509.7 106.0L516.0 107.7L522.4 109.4L528.8 111.1L535.1 112.8L541.5 114.6L547.9 116.3L554.3 118.0L560.6 119.7L567.0 121.5L573.4 123.2L579.7 124.9L586.1 126.6L592.5 128.3L598.9 130.1L605.2 131.8L611.6 133.5L618.0 135.2L624.4 136.9L630.7 138.7L637.1 140.4L643.5 142.1L649.8 143.8L656.2 145.5L662.6 147.3L669.0 149.0L675.3 150.7L681.7 152.4L688.1 154.1L694.4 155.9L700.8 157.6"/>
  <path class="grid" d="M70.0 212.5L76.4 210.8L82.7 209.1L89.1 207.3L95.5 205.6L101.9 203.9L108.2 202.2L114.6 200.5L121.0 198.7L127.3 197.0L133.7 195.3L140.1 193.6L146.5 191.9L152.8 190.1L159.2 188.4L165.6 186.7L171.9 185.0L178.3 183.3L184.7 181.5L191.1 179.8L197.4 178.1L203.8 176.4L210.2 174.7L216.6 172.9L222.9 171.2L229.3 169.5L235.7 167.8L242.0 166.1L248.4 164.3L254.8 162.6L261.2 160.9L267.5 159.2L273.9 157.5L280.3 155.7L286.6 154.0L293.0 152.3L299.4 150.6L305.8 148.8L312.1 147.1L318.5 145.4L324.9 143.7L331.2 142.0L337.6 140.2L344.0 138.5L350.4 136.8L356.7 135.1L363.1 133.4L369.5 131.6L375.8 129.9L382.2 128.2L388.6 126.5L395.0 124.8L401.3 123.0L407.7 121.3L414.1 119.6L420.5 117.9L426.8 116.2L433.2 114.4L439.6 112.7L445.9 111.0L452.3 109.3L458.7 107.6L465.1 105.8L471.4 104.1L477.8 102.4L484.2 100.7L490.5 99.0L496.9 97.2L503.3 95.5L509.7 93.8L516.0 92.1L522.4 90.4L528.8 88.6L535.1 86.9L541.5 85.2L547.9 83.5L554.3 81.8L560.6 80.0L567.0 78.3L573.4 76.6L579.7 74.9L586.1 73.2L592.5 71.4L598.9 69.7L605.2 68.0L611.6 66.3L618.0 64.6L624.4 62.8L630.7 61.1L637.1 59.4L643.5 57.7L649.8 56.0L656.2 54.2L662.6 52.5L669.0 50.8L675.3 49.1L681.7 47.4L688.1 45.6L694.4 43.9L700.8 42.2"/>
  <path class="grid" d="M70.0 329.2L76.4 327.5L82.7 325.7L89.1 324.0L95.5 322.3L101.9 320.6L108.2 318.9L114.6 317.1L121.0 315.4L127.3 313.7L133.7 312.0L140.1 310.3L146.5 308.5L152.8 306.8L159.2 305.1L165.6 303.4L171.9 301.7L178.3 299.9L184.7 298.2L191.1 296.5L197.4 294.8L203.8 293.1L210.2 291.3L216.6 289.6L222.9 287.9L229.3 286.2L235.7 284.5L242.0 282.7L248.4 281.0L254.8 279.3L261.2 277.6L267.5 275.9L273.9 274.1L280.3 272.4L286.6 270.7L293.0 269.0L299.4 267.3L305.8 265.5L312.1 263.8L318.5 262.1L324.9 260.4L331.2 258.7L337.6 256.9L344.0 255.2L350.4 253.5L356.7 251.8L363.1 250.1L369.5 248.3L375.8 246.6L382.2 244.9L388.6 243.2L395.0 241.5L401.3 239.7L407.7 238.0L414.1 236.3L420.5 234.6L426.8 232.9L433.2 231.1L439.6 229.4L445.9 227.7L452.3 226.0L458.7 224.3L465.1 222.5L471.4 220.8L477.8 219.1L484.2 217.4L490.5 215.7L496.9 213.9L503.3 212.2L509.7 210.5L516.0 208.8L522.4 207.1L528.8 205.3L535.1 203.6L541.5 201.9L547.9 200.2L554.3 198.5L560.6 196.7L567.0 195.0L573.4 193.3L579.7 191.6L586.1 189.9L592.5 188.1L598.9 186.4L605.2 184.7L611.6 183.0L618.0 181.3L624.4 179.5L630.7 177.8L637.1 176.1L643.5 174.4L649.8 172.7L656.2 170.9L662.6 169.2L669.0 167.5L675.3 165.8L681.7 164.1L688.1 162.3L694.4 160.6L700.8 158.9"/>
  <path class="grid" d="M70.0 445.9L76.4 444.2L82.7 442.4L89.1 440.7L95.5 439.0L101.9 437.3L108.2 435.6L114.6 433.8L121.0 432.1L127.3 430.4L133.7 428.7L140.1 427.0L146.5 425.2L152.8 423.5L159.2 421.8L165.6 420.1L171.9 418.4L178.3 416.6L184.7 414.9L191.1 413.2L197.4 411.5L203.8 409.8L210.2 408.0L216.6 406.3L222.9 404.6L229.3 402.9L235.7 401.2L242.0 399.4L248.4 397.7L254.8 396.0L261.2 394.3L267.5 392.6L273.9 390.8L280.3 389.1L286.6 387.4L293.0 385.7L299.4 384.0L305.8 382.2L312.1 380.5L318.5 378.8L324.9 377.1L331.2 375.4L337.6 373.6L344.0 371.9L350.4 370.2L356.7 368.5L363.1 366.8L369.5 365.0L375.8 363.3L382.2 361.6L388.6 359.9L395.0 358.2L401.3 356.4L407.7 354.7L414.1 353.0L420.5 351.3L426.8 349.6L433.2 347.8L439.6 346.1L445.9 344.4L452.3 342.7L458.7 341.0L465.1 339.2L471.4 337.5L477.8 335.8L484.2 334.1L490.5 332.4L496.9 330.6L503.3 328.9L509.7 327.2L516.0 325.5L522.4 323.8L528.8 322.0L535.1 320.3L541.5 318.6L547.9 316.9L554.3 315.2L560.6 313.4L567.0 311.7L573.4 310.0L579.7 308.3L586.1 306.6L592.5 304.8L598.9 303.1L605.2 301.4L611.6 299.7L618.0 298.0L624.4 296.2L630.7 294.5L637.1 292.8L643.5 291.1L649.8 289.4L656.2 287.6L662.6 285.9L669.0 284.2L675.3 282.5L681.7 280.7L688.1 279.0L694.4 277.3L700.8 275.6"/>
  <path class="s1" stroke-linecap="round" d="M98 414h0m3 35h0m7 5h0m2-37h0m8 25h0m3 10h0m2-53h0m1 75h0m1-23h0m1 1h0m0 23h0m4-53h0m0 23h0m3 12h0m1-25h0m2-4h0m0 30h0m1-10h0m1-39h0m1 48h0m1-89h0m2 85h0m1-9h0m1 6h0m1 10h0m1 11h0m1-22h0m1-22h0m0 37h0m1 18h0m1-23h0m1 5h0m0 19h0m1-29h0m0 10h0m0 25h0m1-35h0m0 12h0m2 15h0m2-44h0m1 0h0m0 19h0m2-11h0m0 4h0m0 9h0m1-48h0m0 43h0m2-3h0m3-46h0m0 41h0m0 26h0m1-27h0m0 10h0m1-28h0m0 28h0m1-1h0m0 2h0m0 7h0m1-21h0m2-53h0m1 55h0m0 1h0m0 22h0m1 14h0m1-92h0m0 53h0m0 14h0m1-100h0m0 107h0m1-32h0m0 17h0m1-14h0m2-51h0m0 69h0m0 11h0m1-5h0m1-3h0m1 9h0m1-9h0m1-11h0m4-2h0m2 13h0m2-24h0m3-19h0m3 35h0m0 1h0m2-5h0m3-61h0m0 69h0m2 16h0m2-90h0m3 3h0m7 47h0m7-23h0m3 23h0m13-107h0m3-127h0m1 204h0m8 39h0m10-233h0m7 170h0m0 5h0m9 37h0m1 8h0m5-225h0m0 220h0m5-260h0m0 279h0m4-197h0m3 129h0m1-154h0m2 15h0m2 182h0m1-1h0m1-24h0m2 34h0m2-243h0m3 190h0m1-156h0m1-27h0m2 17h0m1-46h0m0 32h0m1-13h0m0 12h0m0 228h0m5-76h0m0 62h0m1 12h0m1-173h0m2-39h0m0 207h0m1-166h0m1-72h0m0 54h0m1-11h0m0 11h0m0 141h0m1 42h0m1-211h0m0 6h0m0 25h0m1-56h0m0 25h0m0 211h0m1-183h0m1-39h0m1-8h0m0 40h0m1-23h0m2 21h0m2 2h0m1 3h0m2-22h0m0 2h0m1-9h0m0 10h0m0 12h0m1-23h0m1 15h0m1 11h0m0 59h0m1-52h0m0 13h0m2-35h0m0 65h0m1-87h0m0 44h0m2-14h0m0 4h0m0 48h0m0 76h0m3-141h0m0 60h0m1-65h0m1 12h0m0 13h0m0 23h0m1-52h0m0 9h0m0 25h0m0 9h0m0 1h0m1-48h0m0 1h0m0 18h0m0 4h0m1 34h0m0 37h0m0 63h0m1-169h0m0 14h0m0 25h0m0 4h0m1-28h0m0 139h0m1-152h0m0 6h0m0 25h0m1-44h0m0 40h0m0 38h0m1-63h0m0 164h0m1-153h0m0 16h0m0 17h0m0 11h0m1-12h0m0 34h0m1-60h0m0 44h0m0 5h0m0 157h0m1-162h0m0 1h0m2-59h0m0 5h0m0 62h0m0 1h0m1-32h0m0 15h0m0 36h0m0 3h0m1-40h0m1 64h0m1-115h0m0 83h0m1-112h0m0 86h0m1-86h0m0 75h0m0 80h0m0 86h0m1-204h0m0 7h0m0 1h0m0 9h0m0 12h0m0 14h0m0 68h0m0 110h0m1-155h0m0 44h0m1-103h0m0 46h0m0 18h0m0 5h0m1-104h0m0 43h0m0 7h0m0 25h0m0 3h0m0 178h0m1-204h0m0 3h0m0 30h0m0 22h0m1-128h0m1 55h0m0 17h0m0 60h0m0 32h0m0 10h0m1-92h0m0 17h0m0 15h0m0 4h0m1-78h0m0 43h0m0 25h0m0 27h0m0 11h0m1 48h0m0 50h0m1-197h0m0 23h0m0 4h0m0 2h0m0 108h0m1-159h0m0 36h0m0 1h0m0 9h0m0 2h0m0 3h0m0 3h0m0 40h0m1-21h0m0 4h0m0 8h0m1-26h0m1 18h0m0 15h0m0 53h0m0 25h0m0 27h0m1-180h0m0 55h0m0 31h0m0 44h0m1-98h0m0 10h0m0 23h0m0 10h0m0 7h0m0 67h0m1-134h0m0 10h0m0 29h0m0 86h0m1-152h0m0 63h0m0 16h0m0 19h0m0 4h0m0 72h0m1-108h0m0 20h0m0 36h0m1-121h0m0 49h0m0 2h0m0 2h0m0 13h0m0 14h0m0 12h0m0 5h0m0 4h0m0 38h0m1-102h0m0 4h0m0 15h0m0 4h0m0 20h0m0 6h0m0 30h0m1-96h0m0 25h0m0 4h0m0 12h0m0 2h0m0 21h0m0 20h0m0 2h0m0 51h0m1-105h0m0 6h0m0 4h0m0 11h0m0 28h0m0 4h0m0 10h0m1-90h0m0 56h0m0 1h0m0 67h0m1-172h0m0 40h0m0 11h0m0 28h0m0 52h0m0 3h0m0 12h0m0 6h0m1-64h0m0 31h0m0 32h0m1-102h0m0 29h0m0 25h0m0 15h0m0 29h0m0 23h0m1-122h0m0 37h0m0 4h0m0 6h0m0 8h0m0 13h0m0 17h0m0 11h0m0 35h0m0 43h0m1-166h0m0 74h0m0 3h0m0 28h0m0 30h0m1-152h0m0 38h0m0 9h0m0 24h0m0 4h0m0 10h0m0 13h0m0 12h0m0 9h0m0 12h0m0 6h0m0 22h0m1-135h0m0 7h0m0 9h0m0 6h0m0 58h0m0 24h0m0 25h0m1-181h0m0 25h0m0 1h0m0 36h0m0 2h0m0 24h0m0 21h0m0 14h0m0 14h0m0 68h0m1-185h0m0 26h0m0 1h0m0 14h0m0 4h0m0 28h0m0 28h0m0 4h0m0 55h0m1-166h0m0 1h0m0 47h0m0 8h0m0 22h0m0 27h0m0 45h0m0 16h0m1-112h0m0 10h0m0 27h0m0 9h0m0 5h0m0 10h0m0 22h0m1-102h0m0 5h0m0 5h0m0 58h0m0 34h0m1-126h0m0 62h0m0 8h0m0 20h0m0 8h0m0 7h0m0 55h0m1-118h0m0 22h0m0 4h0m0 8h0m0 3h0m0 1h0m0 1h0m0 12h0m0 15h0m0 12h0m0 81h0m1-164h0m0 10h0m0 6h0m0 32h0m0 11h0m0 23h0m0 17h0m0 17h0m0 14h0m1-154h0m0 19h0m0 32h0m0 22h0m0 14h0m0 19h0m1-129h0m0 66h0m0 1h0m0 8h0m0 2h0m0 6h0m0 1h0m0 13h0m0 34h0m0 4h0m0 38h0m1-123h0m0 12h0m0 11h0m0 4h0m0 3h0m0 5h0m0 40h0m0 33h0m1-156h0m0 22h0m0 5h0m0 8h0m0 1h0m0 26h0m0 20h0m0 6h0m0 25h0m0 2h0m0 5h0m0 15h0m0 27h0m0 10h0m0 14h0m1-156h0m0 4h0m0 17h0m0 6h0m0 9h0m0 6h0m0 5h0m0 1h0m0 2h0m0 14h0m0 4h0m0 27h0m0 2h0m0 32h0m0 15h0m1-184h0m0 20h0m0 8h0m0 15h0m0 10h0m0 15h0m0 12h0m0 4h0m0 6h0m0 1h0m0 1h0m0 5h0m0 9h0m0 31h0m0 48h0m1-177h0m0 51h0m0 1h0m0 21h0m0 1h0m0 3h0m0 1h0m0 5h0m0 20h0m0 3h0m0 25h0m0 4h0m0 2h0m0 2h0m1-123h0m0 1h0m0 25h0m0 16h0m0 8h0m0 29h0m0 5h0m0 22h0m0 19h0m0 21h0m0 37h0m1-184h0m0 45h0m0 6h0m0 3h0m0 8h0m0 2h0m0 6h0m0 12h0m0 11h0m0 13h0m0 5h0m0 12h0m0 9h0m0 6h0m0 19h0m1-144h0m0 9h0m0 12h0m0 12h0m0 2h0m0 8h0m0 2h0m0 5h0m0 2h0m0 12h0m0 2h0m0 4h0m0 17h0m0 7h0m0 37h0m0 9h0m1-98h0m0 1h0m0 1h0m0 14h0m0 9h0m0 19h0m0 2h0m0 4h0m0 10h0m0 14h0m0 1h0m0 3h0m0 8h0m0 3h0m1-168h0m0 22h0m0 50h0m0 36h0m0 12h0m0 8h0m0 3h0m0 10h0m0 2h0m1-113h0m0 13h0m0 17h0m0 10h0m0 3h0m0 1h0m0 1h0m0 4h0m0 8h0m0 28h0m0 1h0m0 10h0m0 1h0m0 4h0m1-182h0m0 47h0m0 53h0m0 14h0m0 1h0m0 8h0m0 6h0m0 21h0m0 4h0m0 3h0m0 4h0m0 6h0m0 8h0m0 9h0m0 1h0m0 26h0m0 20h0m1-124h0m0 4h0m0 13h0m0 2h0m0 38h0m0 2h0m0 3h0m0 3h0m0 25h0m0 5h0m0 8h0m1-129h0m0 8h0m0 1h0m0 6h0m0 8h0m0 38h0m0 2h0m0 7h0m0 2h0m0 13h0m0 3h0m0 4h0m0 18h0m0 6h0m0 3h0m0 15h0m1-142h0m0 49h0m0 3h0m0 9h0m0 2h0m0 1h0m0 2h0m0 2h0m0 2h0m0 18h0m0 15h0m0 1h0m0 1h0m0 14h0m0 18h0m0 6h0m1-136h0m0 16h0m0 14h0m0 16h0m0 15h0m0 2h0m0 31h0m0 1h0m0 12h0m0 6h0m0 84h0m1-182h0m0 22h0m0 1h0m0 10h0m0 3h0m0 4h0m0 6h0m0 1h0m0 4h0m0 2h0m0 7h0m0 6h0m0 20h0m0 13h0m0 14h0m0 3h0m0 4h0m0 15h0m0 1h0m0 1h0m0 23h0m0 10h0m1-176h0m0 7h0m0 22h0m0 2h0m0 16h0m0 5h0m0 7h0m0 18h0m0 14h0m0 1h0m0 9h0m0 9h0m0 3h0m1-101h0m0 14h0m0 2h0m0 5h0m0 20h0m0 8h0m0 10h0m0 9h0m0 2h0m0 27h0m1-108h0m0 20h0m0 4h0m0 7h0m0 6h0m0 7h0m0 1h0m0 7h0m0 6h0m0 6h0m0 1h0m1-72h0m0 13h0m0 4h0m0 2h0m0 1h0m0 14h0m0 1h0m0 3h0m0 2h0m0 13h0m0 4h0m0 5h0m0 19h0m0 5h0m0 40h0m0 10h0m1-149h0m0 33h0m0 46h0m0 3h0m0 6h0m0 1h0m0 7h0m0 14h0m0 23h0m1-121h0m0 2h0m0 24h0m0 15h0m0 2h0m0 13h0m0 2h0m0 8h0m0 19h0m0 10h0m0 6h0m0 11h0m1-78h0m0 13h0m0 5h0m0 4h0m0 3h0m0 5h0m0 1h0m0 3h0m0 4h0m0 5h0m0 9h0m0 5h0m0 2h0m0 3h0m0 8h0m0 18h0m1-113h0m0 17h0m0 12h0m0 1h0m0 1h0m0 3h0m0 2h0m0 24h0m0 6h0m0 19h0m0 1h0m0 15h0m0 26h0m0 7h0m1-215h0m0 71h0m0 2h0m0 21h0m0 10h0m0 11h0m0 1h0m0 8h0m0 23h0m0 1h0m0 4h0m0 13h0m0 6h0m0 4h0m0 4h0m0 5h0m0 12h0m1-136h0m0 18h0m0 14h0m0 19h0m0 1h0m0 11h0m0 16h0m0 6h0m0 9h0m0 7h0m0 19h0m0 2h0m0 1h0m0 13h0m0 19h0m0 11h0m1-157h0m0 16h0m0 14h0m0 18h0m0 2h0m0 14h0m0 4h0m0 4h0m0 19h0m0 17h0m0 19h0m0 8h0m0 7h0m1-129h0m0 30h0m0 10h0m0 2h0m0 4h0m0 13h0m0 12h0m0 27h0m0 16h0m0 8h0m0 42h0m0 2h0m1-169h0m0 9h0m0 8h0m0 2h0m0 1h0m0 6h0m0 2h0m0 2h0m0 7h0m0 3h0m0 1h0m0 3h0m0 10h0m0 29h0m0 1h0m0 9h0m0 5h0m0 38h0m0 19h0m1-231h0m0 62h0m0 1h0m0 31h0m0 25h0m0 4h0m0 12h0m0 11h0m0 1h0m0 9h0m0 2h0m0 5h0m0 6h0m0 5h0m0 2h0m0 7h0m0 5h0m0 12h0m0 8h0m0 22h0m1-185h0m0 9h0m0 59h0m0 2h0m0 8h0m0 7h0m0 12h0m0 1h0m0 3h0m0 4h0m0 19h0m0 12h0m0 15h0m0 29h0m1-177h0m0 38h0m0 1h0m0 19h0m0 4h0m0 14h0m0 2h0m0 2h0m0 5h0m0 4h0m0 1h0m0 9h0m0 3h0m0 46h0m0 69h0m1-212h0m0 37h0m0 7h0m0 4h0m0 2h0m0 6h0m0 11h0m0 7h0m0 8h0m0 4h0m0 17h0m0 5h0m0 11h0m0 1h0m0 6h0m0 31h0m0 14h0m1-151h0m0 33h0m0 1h0m0 1h0m0 9h0m0 13h0m0 33h0m0 17h0m0 11h0m0 2h0m0 33h0m1-146h0m0 13h0m0 3h0m0 21h0m0 8h0m0 4h0m0 15h0m0 1h0m0 11h0m0 8h0m0 3h0m0 11h0m0 1h0m0 2h0m0 56h0m1-180h0m0 38h0m0 1h0m0 19h0m0 12h0m0 8h0m0 29h0m0 2h0m0 5h0m0 1h0m0 2h0m0 11h0m0 5h0m0 2h0m0 37h0m1-181h0m0 24h0m0 17h0m0 9h0m0 20h0m0 2h0m0 33h0m0 20h0m0 35h0m1-135h0m0 21h0m0 17h0m0 7h0m0 6h0m0 2h0m0 4h0m0 8h0m0 12h0m0 8h0m0 4h0m0 14h0m0 10h0m0 3h0m0 15h0m0 5h0m1-122h0m0 3h0m0 4h0m0 4h0m0 3h0m0 3h0m0 10h0m0 7h0m0 5h0m0 2h0m0 1h0m0 7h0m0 7h0m0 12h0m0 1h0m0 3h0m0 10h0m0 22h0m1-122h0m0 5h0m0 28h0m0 1h0m0 5h0m0 3h0m0 2h0m0 1h0m0 18h0m0 1h0m0 6h0m0 8h0m0 19h0m0 18h0m0 29h0m1-128h0m0 3h0m0 4h0m0 1h0m0 1h0m0 4h0m0 10h0m0 2h0m0 8h0m0 2h0m0 6h0m0 3h0m0 2h0m0 1h0m0 8h0m0 1h0m0 10h0m0 2h0m0 1h0m1-111h0m0 45h0m0 1h0m0 29h0m0 2h0m0 5h0m0 2h0m0 1h0m0 1h0m0 1h0m0 2h0m0 5h0m0 6h0m0 35h0m0 2h0m0 4h0m0 33h0m1-153h0m0 17h0m0 16h0m0 2h0m0 10h0m0 6h0m0 5h0m0 1h0m0 4h0m0 5h0m0 4h0m0 3h0m0 10h0m0 17h0m0 8h0m0 5h0m0 13h0m0 3h0m0 10h0m0 4h0m0 2h0m1-115h0m0 5h0m0 1h0m0 8h0m0 2h0m0 8h0m0 7h0m0 19h0m0 6h0m0 8h0m0 9h0m0 21h0m0 2h0m0 13h0m0 1h0m0 13h0m1-148h0m0 2h0m0 21h0m0 3h0m0 4h0m0 1h0m0 2h0m0 4h0m0 9h0m0 10h0m0 6h0m0 1h0m0 2h0m0 6h0m0 6h0m0 9h0m0 8h0m0 6h0m0 2h0m0 9h0m0 2h0m0 10h0m0 7h0m0 3h0m0 8h0m0 17h0m1-137h0m0 2h0m0 9h0m0 3h0m0 5h0m0 5h0m0 1h0m0 10h0m0 10h0m0 5h0m0 5h0m0 13h0m0 1h0m0 11h0m0 8h0m0 1h0m0 9h0m0 1h0m0 8h0m1-112h0m0 3h0m0 5h0m0 2h0m0 16h0m0 6h0m0 6h0m0 3h0m0 10h0m0 3h0m0 5h0m0 2h0m0 9h0m0 18h0m0 10h0m0 6h0m1-103h0m0 16h0m0 1h0m0 1h0m0 5h0m0 7h0m0 1h0m0 2h0m0 22h0m0 3h0m0 1h0m0 6h0m0 20h0m0 3h0m0 34h0m1-137h0m0 19h0m0 16h0m0 1h0m0 1h0m0 6h0m0 7h0m0 11h0m0 10h0m0 1h0m0 1h0m0 30h0m0 9h0m0 14h0m1-164h0m0 58h0m0 1h0m0 9h0m0 1h0m0 12h0m0 40h0m0 67h0m1-162h0m0 20h0m0 20h0m0 1h0m0 6h0m0 2h0m0 3h0m0 1h0m0 3h0m0 2h0m0 11h0m0 6h0m0 2h0m0 2h0m0 4h0m0 2h0m0 8h0m0 2h0m0 3h0m0 2h0m0 4h0m0 1h0m0 14h0m0 4h0m1-144h0m0 49h0m0 1h0m0 5h0m0 1h0m0 17h0m0 16h0m0 7h0m0 4h0m0 1h0m0 19h0m0 4h0m0 24h0m0 8h0m1-95h0m0 7h0m0 1h0m0 1h0m0 1h0m0 7h0m0 2h0m0 4h0m0 5h0m0 8h0m0 10h0m0 3h0m0 8h0m0 19h0m1-108h0m0 21h0m0 10h0m0 1h0m0 10h0m0 1h0m0 8h0m0 2h0m0 3h0m0 4h0m0 20h0m0 2h0m0 2h0m0 5h0m0 7h0m0 8h0m0 28h0m1-100h0m0 4h0m0 2h0m0 1h0m0 3h0m0 5h0m0 11h0m0 2h0m0 6h0m0 2h0m0 19h0m0 6h0m0 17h0m0 47h0m1-155h0m0 7h0m0 8h0m0 1h0m0 3h0m0 1h0m0 7h0m0 4h0m0 14h0m0 8h0m0 6h0m0 12h0m0 6h0m0 1h0m0 1h0m0 10h0m0 21h0m0 7h0m0 1h0m0 12h0m1-110h0m0 10h0m0 4h0m0 6h0m0 6h0m0 14h0m0 7h0m0 2h0m0 5h0m0 3h0m0 5h0m0 15h0m0 29h0m1-121h0m0 10h0m0 5h0m0 12h0m0 3h0m0 9h0m0 3h0m0 9h0m0 17h0m0 5h0m0 2h0m0 44h0m0 21h0m0 1h0m1-156h0m0 41h0m0 15h0m0 7h0m0 54h0m0 4h0m1-116h0m0 33h0m0 7h0m0 10h0m0 9h0m0 2h0m0 14h0m0 3h0m0 33h0m1-101h0m0 6h0m0 9h0m0 25h0m0 2h0m0 8h0m0 5h0m0 5h0m0 4h0m0 32h0m0 13h0m0 24h0m1-97h0m0 4h0m0 4h0m0 3h0m0 11h0m0 1h0m0 11h0m0 11h0m0 1h0m0 18h0m0 2h0m0 2h0m1-102h0m0 1h0m0 12h0m0 5h0m0 17h0m0 1h0m0 4h0m0 1h0m0 6h0m0 5h0m0 1h0m0 4h0m0 9h0m0 1h0m0 3h0m0 2h0m0 3h0m1-77h0m0 11h0m0 1h0m0 28h0m0 1h0m0 3h0m0 10h0m0 4h0m0 2h0m0 1h0m0 5h0m0 6h0m0 11h0m0 5h0m0 12h0m0 14h0m0 4h0m1-122h0m0 6h0m0 24h0m0 15h0m0 6h0m0 5h0m0 9h0m0 5h0m0 1h0m0 5h0m0 20h0m0 7h0m0 4h0m0 4h0m0 11h0m1-114h0m0 18h0m0 7h0m0 1h0m0 7h0m0 8h0m0 1h0m0 1h0m0 1h0m0 8h0m0 9h0m0 6h0m0 16h0m0 6h0m0 3h0m0 10h0m0 14h0m1-118h0m0 21h0m0 4h0m0 15h0m0 2h0m0 3h0m0 4h0m0 15h0m0 6h0m0 6h0m0 8h0m0 7h0m0 5h0m0 1h0m0 8h0m0 3h0m1-156h0m0 47h0m0 22h0m0 5h0m0 26h0m0 3h0m0 1h0m0 7h0m0 6h0m0 1h0m0 8h0m0 20h0m0 6h0m0 5h0m0 5h0m1-101h0m0 1h0m0 5h0m0 11h0m0 1h0m0 6h0m0 7h0m0 3h0m0 3h0m0 5h0m0 8h0m0 3h0m0 5h0m0 27h0m1-123h0m0 20h0m0 19h0m0 10h0m0 6h0m0 1h0m0 19h0m0 7h0m0 2h0m0 2h0m0 6h0m0 4h0m0 5h0m0 12h0m0 10h0m0 5h0m0 26h0m1-126h0m0 7h0m0 1h0m0 1h0m0 1h0m0 15h0m0 4h0m0 3h0m0 7h0m0 1h0m0 1h0m0 3h0m0 9h0m0 2h0m0 4h0m0 4h0m0 7h0m0 2h0m0 19h0m1-104h0m0 11h0m0 8h0m0 14h0m0 4h0m0 6h0m0 6h0m0 1h0m0 3h0m0 4h0m0 10h0m0 3h0m0 1h0m0 9h0m0 5h0m0 2h0m0 4h0m0 5h0m0 3h0m0 8h0m0 3h0m0 10h0m1-114h0m0 19h0m0 12h0m0 14h0m0 5h0m0 4h0m0 8h0m0 12h0m0 5h0m0 14h0m0 19h0m0 5h0m0 1h0m0 4h0m0 12h0m1-122h0m0 22h0m0 2h0m0 1h0m0 6h0m0 2h0m0 8h0m0 7h0m0 9h0m0 16h0m0 3h0m0 3h0m0 6h0m0 30h0m1-145h0m0 37h0m0 30h0m0 7h0m0 5h0m0 4h0m0 3h0m0 2h0m0 3h0m0 15h0m0 3h0m0 2h0m0 20h0m0 2h0m1-112h0m0 2h0m0 12h0m0 11h0m0 1h0m0 11h0m0 5h0m0 12h0m0 1h0m0 14h0m0 1h0m0 10h0m0 10h0m0 4h0m0 6h0m1-107h0m0 17h0m0 14h0m0 5h0m0 2h0m0 1h0m0 5h0m0 1h0m0 1h0m0 1h0m0 6h0m0 6h0m0 1h0m0 7h0m0 1h0m0 3h0m0 3h0m0 12h0m0 2h0m0 6h0m0 3h0m0 15h0m1-121h0m0 1h0m0 1h0m0 9h0m0 20h0m0 3h0m0 1h0m0 8h0m0 2h0m0 18h0m0 1h0m0 20h0m0 3h0m0 6h0m0 51h0m1-148h0m0 32h0m0 6h0m0 4h0m0 9h0m0 8h0m0 3h0m0 10h0m0 1h0m0 2h0m0 7h0m0 4h0m0 13h0m0 14h0m1-87h0m0 10h0m0 13h0m0 3h0m0 7h0m0 4h0m0 7h0m0 2h0m0 2h0m0 26h0m0 13h0m0 34h0m1-148h0m0 44h0m0 10h0m0 6h0m0 20h0m0 7h0m0 9h0m0 13h0m0 6h0m1-90h0m0 11h0m0 18h0m0 3h0m0 13h0m0 1h0m0 1h0m0 13h0m0 4h0m0 4h0m0 2h0m0 2h0m0 2h0m0 2h0m0 7h0m0 2h0m0 15h0m1-99h0m0 11h0m0 28h0m0 15h0m0 16h0m0 5h0m0 5h0m0 1h0m1-79h0m0 10h0m0 4h0m0 5h0m0 10h0m0 19h0m0 7h0m0 3h0m0 5h0m0 3h0m0 5h0m0 1h0m0 24h0m1-92h0m0 7h0m0 12h0m0 28h0m0 3h0m0 9h0m0 2h0m0 1h0m0 2h0m0 4h0m0 7h0m0 2h0m1-148h0m0 74h0m0 2h0m0 3h0m0 1h0m0 7h0m0 13h0m0 2h0m0 5h0m0 9h0m0 5h0m0 5h0m0 14h0m0 14h0m0 19h0m0 7h0m0 2h0m1-126h0m0 22h0m0 13h0m0 10h0m0 6h0m0 16h0m0 1h0m0 2h0m0 9h0m0 2h0m0 1h0m0 4h0m0 21h0m0 13h0m1-174h0m0 21h0m0 11h0m0 59h0m0 11h0m0 10h0m0 2h0m0 12h0m0 1h0m0 55h0m1-102h0m0 19h0m0 2h0m0 14h0m0 9h0m0 25h0m1-53h0m0 28h0m0 15h0m0 5h0m0 1h0m0 8h0m0 13h0m1-176h0m0 54h0m0 13h0m0 7h0m0 5h0m0 14h0m0 5h0m0 7h0m0 7h0m0 5h0m0 20h0m0 4h0m0 6h0m0 2h0m0 1h0m0 22h0m1-132h0m0 66h0m0 2h0m0 10h0m0 2h0m0 1h0m0 4h0m0 27h0m0 3h0m0 27h0m0 9h0m1-134h0m0 22h0m0 1h0m0 9h0m0 6h0m0 5h0m0 2h0m0 6h0m0 6h0m0 2h0m0 2h0m0 15h0m0 4h0m0 9h0m0 26h0m0 1h0m1-99h0m0 3h0m0 2h0m0 1h0m0 8h0m0 6h0m0 5h0m0 10h0m0 2h0m0 4h0m0 1h0m0 3h0m0 11h0m0 12h0m0 4h0m0 4h0m0 9h0m0 32h0m0 10h0m0 7h0m1-140h0m0 1h0m0 17h0m0 11h0m0 3h0m0 6h0m0 4h0m0 2h0m0 6h0m0 8h0m0 6h0m0 3h0m0 4h0m0 1h0m0 1h0m0 2h0m0 1h0m1-48h0m0 2h0m0 1h0m0 5h0m0 4h0m0 5h0m0 6h0m0 2h0m0 5h0m0 7h0m0 5h0m0 7h0m0 1h0m0 4h0m0 8h0m0 7h0m0 5h0m1-95h0m0 12h0m0 27h0m0 2h0m0 2h0m0 2h0m0 9h0m0 5h0m0 9h0m0 14h0m0 3h0m0 2h0m1-74h0m0 13h0m0 8h0m0 5h0m0 5h0m0 5h0m0 3h0m0 3h0m0 13h0m0 44h0m0 16h0m1-148h0m0 50h0m0 9h0m0 3h0m0 3h0m0 1h0m0 4h0m0 7h0m0 2h0m0 4h0m0 18h0m0 10h0m0 3h0m1-75h0m0 7h0m0 3h0m0 14h0m0 6h0m0 1h0m0 13h0m0 18h0m0 8h0m0 2h0m0 1h0m0 8h0m1-80h0m0 7h0m0 4h0m0 14h0m0 1h0m0 2h0m0 1h0m0 8h0m0 7h0m0 10h0m0 2h0m0 8h0m0 28h0m1-151h0m0 65h0m0 1h0m0 1h0m0 5h0m0 2h0m0 7h0m0 9h0m0 3h0m0 2h0m0 4h0m0 3h0m0 1h0m0 7h0m0 17h0m0 18h0m1-137h0m0 65h0m0 21h0m0 1h0m0 2h0m0 8h0m0 14h0m1-91h0m0 31h0m0 9h0m0 4h0m0 5h0m0 2h0m0 1h0m0 8h0m0 5h0m0 6h0m1-70h0m0 46h0m0 2h0m0 6h0m0 3h0m0 22h0m1-57h0m0 18h0m0 34h0m0 4h0m0 5h0m1-40h0m0 13h0m0 10h0m0 6h0m0 2h0m0 9h0m0 19h0m1-74h0m0 3h0m0 5h0m0 5h0m0 3h0m0 1h0m0 1h0m0 1h0m0 6h0m0 3h0m0 5h0m1-55h0m0 26h0m0 3h0m0 8h0m0 16h0m0 18h0m1-66h0m0 9h0m0 21h0m0 3h0m0 3h0m0 9h0m0 23h0m1-109h0m0 8h0m0 52h0m0 37h0m0 3h0m0 2h0m0 2h0m0 5h0m0 1h0m0 1h0m1-100h0m0 47h0m0 4h0m0 7h0m0 1h0m0 14h0m0 4h0m0 29h0m0 5h0m1-142h0m0 75h0m0 14h0m0 5h0m0 4h0m0 2h0m0 8h0m0 1h0m0 9h0m0 16h0m0 3h0m1-52h0m0 14h0m0 6h0m0 11h0m0 2h0m0 39h0m1-115h0m0 22h0m0 32h0m0 23h0m1-49h0m0 15h0m0 2h0m0 7h0m0 2h0m0 14h0m0 9h0m0 26h0m1-115h0m0 11h0m0 40h0m0 3h0m0 4h0m0 1h0m0 12h0m0 6h0m0 1h0m0 16h0m1-94h0m0 56h0m0 9h0m0 4h0m0 2h0m0 5h0m0 5h0m0 2h0m0 12h0m0 22h0m1-134h0m0 44h0m0 10h0m0 26h0m0 3h0m0 9h0m0 22h0m0 6h0m0 6h0m0 11h0m1-96h0m0 56h0m0 5h0m0 22h0m1-143h0m0 60h0m0 8h0m0 16h0m0 22h0m0 10h0m0 2h0m0 10h0m0 4h0m0 11h0m0 50h0m1-165h0m0 52h0m0 8h0m0 5h0m0 1h0m0 11h0m0 1h0m0 4h0m0 4h0m0 4h0m0 8h0m0 19h0m1-68h0m0 4h0m0 9h0m0 2h0m0 24h0m0 6h0m0 2h0m0 41h0m1-80h0m0 17h0m0 49h0m1-65h0m0 40h0m0 20h0m1-70h0m0 15h0m0 6h0m0 10h0m0 3h0m0 7h0m0 10h0m0 11h0m0 17h0m1-109h0m0 22h0m0 26h0m0 8h0m0 7h0m0 3h0m0 12h0m0 26h0m1-102h0m0 35h0m0 18h0m0 7h0m0 4h0m0 2h0m1-54h0m0 8h0m0 5h0m0 12h0m1-41h0m0 7h0m0 27h0m0 18h0m0 1h0m0 5h0m0 1h0m0 2h0m0 12h0m0 2h0m0 7h0m1-41h0m0 5h0m0 6h0m0 3h0m1-24h0m0 7h0m0 6h0m0 16h0m0 8h0m1-46h0m0 15h0m0 18h0m0 7h0m0 27h0m1-98h0m0 58h0m0 3h0m0 12h0m0 13h0m1-88h0m0 71h0m0 1h0m0 30h0m1-95h0m0 32h0m0 42h0m1-43h0m0 9h0m0 40h0m0 8h0m1-78h0m0 63h0m0 3h0m0 6h0m1-47h0m0 23h0m0 25h0m0 14h0m0 11h0m1-31h0m0 6h0m0 4h0m0 23h0m1-53h0m0 79h0m1-98h0m0 5h0m0 17h0m0 16h0m0 9h0m0 3h0m1-89h0m0 56h0m1-7h0m0 3h0m0 1h0m0 1h0m0 14h0m0 11h0m1-81h0m0 44h0m0 5h0m0 8h0m0 13h0m0 5h0m1-38h0m1-2h0m0 3h0m0 12h0m0 5h0m1-22h0m0 12h0m1-60h0m0 54h0m0 4h0m1 3h0m0 5h0m1 4h0m0 8h0m0 29h0m0 27h0m1-96h0m0 4h0m2 35h0m1-30h0m0 30h0m0 5h0m0 23h0m1 27h0m1-158h0m1 67h0m0 9h0m0 43h0m0 6h0m1-96h0m0 40h0m0 22h0m0 2h0m0 5h0m0 2h0m1-3h0m1-12h0m0 13h0m1-2h0m1-11h0m1-22h0m0 52h0m3-65h0m0 17h0m0 11h0m0 20h0m0 7h0m1-92h0m1 79h0m1-15h0m2-59h0m0 121h0m1-67h0m0 16h0m0 1h0m0 42h0m1-42h0m1-50h0m0 34h0m1-32h0m1 30h0m0 23h0m1-23h0m1 5h0m0 27h0m1-63h0m0 24h0m0 22h0m0 9h0m1-15h0m1-6h0m0 13h0m1 19h0m3-34h0m4 18h0m1-6h0m2-40h0m2 48h0m1-32h0m1 59h0m1-51h0m1 26h0m1-90h0m1 66h0m3-2h0m5-12h0m0 31h0m5-34h0m1 84h0m7-75h0m3 67h0m2-84h0m6 12h0m4 25h0m42-13h0"/>
  <path class="s2" stroke-linecap="round" d="M92 466h0m8-21h0m2 16h0m0 6h0m1-15h0m0 8h0m2-5h0m1-27h0m1 26h0m1-25h0m0 24h0m1-17h0m0 8h0m0 14h0m0 7h0m0 15h0m2-16h0m1 14h0m1-62h0m0 32h0m0 12h0m1-29h0m0 17h0m0 6h0m1-8h0m1 26h0m0 2h0m0 19h0m1-53h0m0 1h0m0 2h0m0 15h0m0 44h0m1-59h0m0 29h0m0 3h0m1-21h0m0 6h0m0 4h0m1 12h0m1-59h0m1-16h0m0 51h0m1-33h0m0 13h0m0 6h0m0 39h0m0 2h0m1-38h0m0 24h0m0 4h0m0 1h0m1-28h0m0 1h0m0 12h0m0 7h0m2-25h0m0 6h0m0 1h0m0 27h0m1-34h0m0 21h0m0 15h0m0 10h0m1-42h0m0 7h0m0 11h0m0 6h0m1-45h0m0 13h0m0 24h0m0 8h0m1-34h0m0 4h0m0 5h0m0 8h0m0 14h0m0 8h0m0 6h0m0 21h0m1-14h0m1-45h0m0 6h0m0 6h0m0 16h0m1-2h0m0 8h0m1-31h0m0 17h0m1-54h0m0 44h0m0 2h0m0 20h0m0 2h0m1-15h0m0 7h0m0 10h0m1-34h0m0 8h0m0 1h0m0 2h0m0 34h0m1-40h0m0 3h0m1-7h0m0 10h0m0 3h0m0 5h0m1-36h0m0 24h0m0 14h0m0 5h0m1-43h0m0 21h0m0 10h0m0 3h0m0 3h0m0 13h0m0 2h0m1-79h0m0 33h0m0 11h0m0 11h0m0 4h0m0 41h0m1-39h0m1-4h0m1-46h0m0 71h0m1-68h0m0 68h0m1-70h0m0 50h0m0 44h0m1-87h0m0 37h0m0 5h0m0 9h0m0 4h0m0 15h0m1-59h0m0 17h0m0 1h0m0 7h0m0 1h0m0 1h0m0 2h0m1-72h0m0 23h0m0 27h0m0 9h0m0 1h0m0 5h0m0 18h0m1-35h0m0 9h0m0 1h0m0 1h0m0 16h0m0 15h0m1-77h0m0 39h0m0 26h0m1-10h0m1-1h0m0 2h0m1-15h0m0 4h0m0 8h0m0 10h0m0 1h0m1-27h0m1 23h0m0 4h0m0 1h0m0 1h0m0 2h0m0 3h0m1-15h0m0 6h0m0 8h0m1-48h0m0 1h0m0 25h0m0 8h0m0 8h0m1-24h0m0 5h0m0 2h0m0 16h0m1-43h0m0 7h0m0 37h0m1-26h0m0 6h0m0 10h0m1-43h0m0 43h0m0 1h0m1-3h0m0 8h0m0 4h0m0 19h0m1-44h0m0 8h0m0 23h0m0 5h0m1-45h0m1-19h0m0 4h0m0 24h0m0 6h0m0 2h0m0 23h0m1-39h0m1 23h0m0 13h0m1-9h0m0 1h0m0 44h0m1-62h0m0 10h0m0 9h0m0 4h0m0 23h0m1-35h0m0 8h0m1-11h0m1-1h0m0 4h0m0 1h0m1-13h0m1 58h0m1-33h0m1-44h0m1 7h0m0 32h0m0 1h0m1-18h0m0 10h0m0 24h0m1-27h0m0 6h0m1-17h0m0 5h0m0 3h0m1-31h0m2-50h0m0 88h0m0 6h0m4-8h0m1-2h0m0 8h0m2-12h0m3 2h0m1-49h0m0 2h0m0 39h0m0 2h0m2-10h0m1 11h0m2 0h0m2-2h0m2-4h0m1 4h0m3-7h0m0 8h0m0 1h0m2 5h0m1-36h0m2-2h0m3 40h0m2-63h0m1 44h0m0 15h0m1-32h0m3 15h0m3-19h0m1 14h0m0 15h0m2-103h0m0 84h0m2-31h0m0 53h0m3-45h0m3 53h0m1-15h0m2-2h0m2 6h0m1-6h0m2-55h0m4 28h0m4 14h0m5-65h0m2 9h0m0 67h0m2 15h0m1-76h0m1 23h0m1-13h0m1 48h0m1-5h0m1-23h0m2 40h0m1-17h0m0 3h0m0 56h0m2-55h0m1-28h0m0 5h0m1-6h0m0 13h0m0 22h0m2-33h0m1-20h0m0 33h0m0 18h0m0 8h0m1-72h0m0 64h0m0 3h0m0 5h0m1-95h0m2 9h0m2 36h0m0 7h0m2-7h0m0 23h0m1 4h0m0 11h0m1 3h0m1-34h0m0 29h0m1-17h0m1 23h0m1-11h0m3-55h0m1 44h0m1-5h0m3 26h0m0 11h0m2-47h0m2 19h0m3-30h0m0 25h0m3-159h0m6 147h0m7-53h0m2 60h0m2 16h0m2-24h0m6 22h0m4-72h0m0 61h0m2-21h0m1-5h0m3 37h0m1-3h0m2-31h0m0 19h0m4-21h0m1-1h0m4 43h0m1-99h0m1 58h0m4-31h0m4 17h0m12-156h0m0 10h0m1 133h0m6 27h0m4-10h0m2 32h0m3-73h0m3 55h0m23-128h0m7-10h0m4 84h0m10-94h0m17 102h0m6-132h0m1 30h0m7 125h0m1-5h0m9-121h0m6 60h0m2 4h0m4-63h0m1 21h0m5-4h0m3 18h0m2 26h0m33-23h0m25-11h0"/>
  <path class="s8" stroke-linecap="round" d="M522 79h0m26 10h0m11 18h0m17-9h0m9-4h0m1-20h0m8 51h0m11-59h0m4 59h0m3-12h0m7-32h0m5 74h0m5-119h0m0 86h0m4-50h0m0 21h0m3 114h0m2-76h0m2 104h0m10-89h0m2-54h0m5-12h0"/>
  <text class="t2" x="225" y="489">10⁸ G</text>
  <text class="t2" x="81" y="294">10¹⁰ G</text>
  <text class="t2" x="81" y="139">10¹² G</text>
  <text class="t2" x="362" y="63">10¹⁴ G</text>
  <text class="t2" x="106" y="197">10³ yr</text>
  <text class="t2" x="164" y="298">10⁶ yr</text>
  <text class="t2" x="701" y="270" text-anchor="end">10⁹ yr</text>
  <circle class="edge" cx="289.5" cy="157.1" r="6"/>
  <text class="th" x="281" y="151" text-anchor="end">Crab</text>
  <circle class="edge" cx="351.1" cy="177.6" r="6"/>
  <text class="th" x="342" y="172" text-anchor="end">Vela</text>
  <circle class="edge" cx="97.7" cy="413.9" r="6"/>
  <text class="th" x="107" y="408">B1937+21</text>
  <circle class="edge" cx="325.2" cy="339.5" r="6"/>
  <text class="th" x="335" y="351">Hulse–Taylor</text>
  <text x="606" y="49" text-anchor="end">magnetars</text>
  <text x="236" y="450">recycled millisecond pulsars</text>
</svg>
<figcaption>About 2,900 pulsars with measured spin-down from the ATNF Pulsar Catalogue, version 2.9.0. Blue: isolated. Orange: in binaries. Red: magnetars. Dashed lines have constant magnetic field, faint rising lines constant characteristic age. Pulsars are born at upper left, drift right and down, and fade out at lower right. Those with companions can be spun up into the group at lower left.</figcaption>
</figure>

The diagram separates three populations.

- **Ordinary pulsars** live for some $10^7$ years as radio sources.
- **Millisecond pulsars** were spun up by accreting from a companion, which also reduced their fields to about $10^8$ G. The fastest known turns 716 times a second. The best are so stable that arrays of them serve as [detectors of nanohertz gravitational waves](../relativity/gravitational-waves.html#pulsar-timing-evidence-for-a-nanohertz-background).
- **Magnetars**, at $10^{14}$ to $10^{15}$ G, are powered by magnetic decay, not rotation. Starquakes and field rearrangements produce X-ray bursts and rare giant flares.

A newer class does not fit. **Long-period radio transients** repeat every few minutes to several hours, far too slowly for the dipole mechanism. Thirteen had been published by early 2026. At least two are white dwarfs orbiting red dwarfs; whether all are is unsettled.

## Accretion

Gas falling toward a compact object almost always has too much angular momentum to fall straight in. It settles into a disc, where turbulence driven by magnetic fields (the magnetorotational instability) carries angular momentum outward and lets matter drift in. Half the gravitational energy is radiated on the way and the rest is released near the inner edge or on the surface.

The disc's local temperature comes from equating that heating with blackbody emission:

$$
\sigma T^4 \approx \frac{3GM\dot M}{8\pi r^3}
\quad\Longrightarrow\quad T_{\max} \propto \left(\frac{\dot m}{M}\right)^{1/4},
$$

where $\dot m$ is the accretion rate as a fraction of the Eddington rate defined below. **Bigger black holes have cooler discs.** At a tenth of the Eddington rate the inner disc reaches about $10^7$ K around $10\,M_\odot$, so X-ray binaries shine in X-rays. Around $10^8\,M_\odot$ it reaches about $10^5$ K, so quasars peak in the ultraviolet.

### The Eddington limit

Radiation pushes outward on electrons while gravity pulls inward on the protons bound to them by charge. Both fall as $1/r^2$, so the balance depends only on mass:

$$
\frac{L\,\sigma_T}{4\pi r^2 c} = \frac{GMm_p}{r^2}
\quad\Longrightarrow\quad
L_{\text{Edd}} = \frac{4\pi G M m_p c}{\sigma_T} = 3.3\times10^{4}\,\frac{M}{M_\odot}\,L_\odot .
$$

This converts brightness to mass at a glance. A quasar of $10^{13}\,L_\odot$ needs a black hole of at least $3\times10^8\,M_\odot$ if it obeys the limit.

It also sets a growth rate. If a fraction $\epsilon = 0.1$ of the accreted rest mass is radiated, mass at the Eddington limit grows exponentially with an e-folding time of

$$
t_{\text{e}} = \frac{\epsilon}{1-\epsilon}\,\frac{\sigma_T c}{4\pi G m_p} \approx 50\ \text{million years}.
$$

Growing from $100$ to $10^9\,M_\odot$ takes $\ln(10^7) = 16$ e-foldings, or 800 million years without a pause. Quasars of that mass exist when the Universe was about 700 million years old. Either the seeds were heavier, or accretion exceeded the limit for long periods.

The limit assumes spherical symmetry, steady flow and ionised hydrogen. Several ultraluminous X-ray sources turned out to be pulsars, therefore neutron stars, at up to hundreds of times their limit.

### Active galaxies and unification

<figure class="fig fig--wide">
<svg viewBox="0 0 720 350" role="img" aria-label="Structure of an active galactic nucleus on a logarithmic radius axis from the horizon to a hundred million gravitational radii">
  <path class="w4" d="M122 212L396 195V235L122 218Z"/>
  <path class="w2" d="M460 181Q516 119 572 135V295Q516 311 460 249Z"/>
  <ellipse class="w1" cx="136" cy="191" rx="26" ry="12"/>
  <circle class="w3" cx="357" cy="165" r="4"/>
  <circle class="w3" cx="382" cy="183" r="4"/>
  <circle class="w3" cx="374" cy="267" r="4"/>
  <circle class="w3" cx="412" cy="170" r="4"/>
  <circle class="w3" cx="369" cy="162" r="4"/>
  <circle class="w3" cx="359" cy="162" r="4"/>
  <circle class="w3" cx="416" cy="250" r="4"/>
  <circle class="w3" cx="364" cy="247" r="4"/>
  <circle class="w3" cx="395" cy="259" r="4"/>
  <circle class="w3" cx="350" cy="253" r="4"/>
  <circle class="w3" cx="430" cy="245" r="4"/>
  <circle class="w3" cx="362" cy="269" r="4"/>
  <circle class="w3" cx="385" cy="257" r="4"/>
  <circle class="w3" cx="362" cy="250" r="4"/>
  <circle class="w3" cx="364" cy="183" r="4"/>
  <circle class="w3" cx="380" cy="260" r="4"/>
  <path class="w7" d="M84 175Q300 110 700 62V34Q300 87 84 169Z"/>
  <path class="box" d="M60 189H84V241H60Z"/><text class="t2" x="66" y="259">horizon</text>
  <text x="268" y="220" text-anchor="middle">accretion disc</text><text class="t2" x="168" y="195">X-ray corona</text><text x="384" y="297" text-anchor="middle">broad-line clouds</text><text x="520" y="220" text-anchor="middle">dusty torus</text><text x="268" y="74" text-anchor="middle">relativistic jet, launched along the spin axis</text>
  <path class="axis" d="M60 305H700"/>
  <path class="axis" d="M60 305v5"/><text class="t2" x="60" y="324" text-anchor="middle">1</text>
  <path class="axis" d="M140 305v5"/><text class="t2" x="140" y="324" text-anchor="middle">10</text>
  <path class="axis" d="M220 305v5"/><text class="t2" x="220" y="324" text-anchor="middle">10²</text>
  <path class="axis" d="M300 305v5"/><text class="t2" x="300" y="324" text-anchor="middle">10³</text>
  <path class="axis" d="M380 305v5"/><text class="t2" x="380" y="324" text-anchor="middle">10⁴</text>
  <path class="axis" d="M460 305v5"/><text class="t2" x="460" y="324" text-anchor="middle">10⁵</text>
  <path class="axis" d="M540 305v5"/><text class="t2" x="540" y="324" text-anchor="middle">10⁶</text>
  <path class="axis" d="M620 305v5"/><text class="t2" x="620" y="324" text-anchor="middle">10⁷</text>
  <path class="axis" d="M700 305v5"/><text class="t2" x="700" y="324" text-anchor="middle">10⁸</text>
  <text x="380" y="345" text-anchor="middle">distance from the black hole (units of GM/c²)</text>
</svg>
<figcaption>An active galactic nucleus on a logarithmic radius axis. For a black hole of 100 million solar masses one unit is 1 au, so the whole picture spans from the Earth's orbit to 500 parsecs. Seen from the side, the torus hides the disc and broad-line clouds; seen down the jet, the same object is a blazar.</figcaption>
</figure>

The engine is no larger than the Solar System yet can outshine its galaxy. Efficiency explains how: up to 6% of rest mass is released for a non-spinning black hole and 42% at maximal spin, as derived under [Kerr orbits](../relativity/black-holes.html#kerr-orbits-and-radiative-efficiency).

## Jets

Many accreting objects fire narrow jets. In the leading (Blandford–Znajek) picture the jet draws on the *spin* of the black hole: magnetic field threading the horizon is wound up by the rotating spacetime, and energy flows out along it as electromagnetic power, scaling roughly as $B^2 a^2 M^2$.

Jets commonly appear to move across the sky faster than light. This is a projection effect. A blob moving at speed $\beta c$ at angle $\theta$ to the line of sight nearly keeps up with its own light, so its later signals arrive bunched up:

$$
\beta_{\text{app}} = \frac{\beta\sin\theta}{1 - \beta\cos\theta}, \qquad \beta_{\text{app,max}} = \gamma\beta \ \text{ at } \cos\theta = \beta .
$$

<figure class="fig">
<svg viewBox="0 0 720 330" role="img" aria-label="Apparent transverse speed against viewing angle for jets of Lorentz factor 2, 5 and 10">
  <path class="grid" d="M64.0 18V282"/>
  <text class="t2" x="64" y="300" text-anchor="middle">0°</text>
  <path class="grid" d="M170.7 18V282"/>
  <text class="t2" x="171" y="300" text-anchor="middle">10°</text>
  <path class="grid" d="M277.3 18V282"/>
  <text class="t2" x="277" y="300" text-anchor="middle">20°</text>
  <path class="grid" d="M384.0 18V282"/>
  <text class="t2" x="384" y="300" text-anchor="middle">30°</text>
  <path class="grid" d="M490.7 18V282"/>
  <text class="t2" x="491" y="300" text-anchor="middle">40°</text>
  <path class="grid" d="M597.3 18V282"/>
  <text class="t2" x="597" y="300" text-anchor="middle">50°</text>
  <path class="grid" d="M704.0 18V282"/>
  <text class="t2" x="704" y="300" text-anchor="middle">60°</text>
  <path class="grid" d="M64 282.0H704"/>
  <text class="t2" x="56" y="286" text-anchor="end">0</text>
  <path class="grid" d="M64 231.7H704"/>
  <text class="t2" x="56" y="236" text-anchor="end">2</text>
  <path class="grid" d="M64 181.4H704"/>
  <text class="t2" x="56" y="185" text-anchor="end">4</text>
  <path class="grid" d="M64 131.1H704"/>
  <text class="t2" x="56" y="135" text-anchor="end">6</text>
  <path class="grid" d="M64 80.9H704"/>
  <text class="t2" x="56" y="85" text-anchor="end">8</text>
  <path class="grid" d="M64 30.6H704"/>
  <text class="t2" x="56" y="35" text-anchor="end">10</text>
  <path class="axis" d="M64 18V282H704"/>
  <text x="384" y="322" text-anchor="middle">angle between jet and line of sight (degrees)</text>
  <text transform="translate(16 150) rotate(-90)" text-anchor="middle">apparent speed / c</text>
  <path class="s1" d="M64.0 282.0L65.3 271.5L66.6 261.1L67.8 250.7L69.1 240.4L70.4 230.2L71.7 220.1L73.0 210.2L74.3 200.5L75.5 191.0L76.8 181.7L78.1 172.6L79.4 163.8L80.7 155.2L82.0 147.0L83.2 139.0L84.5 131.3L85.8 123.9L87.1 116.9L88.4 110.2L89.7 103.7L90.9 97.7L92.2 91.9L93.5 86.4L94.8 81.3L96.1 76.4L97.3 71.9L98.6 67.6L99.9 63.7L102.5 56.6L105.0 50.6L107.6 45.6L110.2 41.5L112.7 38.2L116.6 34.7L120.4 32.7L125.6 31.8L130.7 32.8L134.5 34.3L138.4 36.5L142.2 39.2L146.1 42.3L149.9 45.6L153.8 49.2L157.6 52.9L161.5 56.8L165.3 60.7L169.2 64.6L173.0 68.6L176.9 72.5L180.7 76.4L184.6 80.3L188.4 84.1L192.3 87.8L196.1 91.5L200.0 95.1L203.8 98.6L207.6 102.0L211.5 105.4L215.3 108.6L219.2 111.8L223.0 114.9L226.9 117.9L230.7 120.8L234.6 123.6L238.4 126.4L242.3 129.1L246.1 131.7L250.0 134.2L253.8 136.7L257.7 139.1L261.5 141.4L265.4 143.7L269.2 145.9L273.1 148.1L276.9 150.2L280.8 152.2L284.6 154.2L288.4 156.1L292.3 158.0L296.1 159.8L300.0 161.6L303.8 163.4L307.7 165.1L311.5 166.7L315.4 168.3L319.2 169.9L323.1 171.5L326.9 173.0L330.8 174.4L334.6 175.8L338.5 177.2L342.3 178.6L346.2 179.9L350.0 181.2L353.9 182.5L357.7 183.8L361.6 185.0L365.4 186.2L369.3 187.3L373.1 188.5L376.9 189.6L382.1 191.0L387.2 192.4L392.3 193.8L397.5 195.2L402.6 196.5L407.7 197.7L412.9 198.9L418.0 200.2L423.1 201.3L428.2 202.5L433.4 203.6L438.5 204.7L443.6 205.7L448.8 206.8L453.9 207.8L459.0 208.8L464.2 209.7L469.3 210.7L474.4 211.6L479.6 212.5L484.7 213.4L489.8 214.2L494.9 215.1L500.1 215.9L505.2 216.7L510.3 217.5L515.5 218.3L520.6 219.0L525.7 219.8L530.9 220.5L536.0 221.2L541.1 221.9L546.2 222.6L551.4 223.3L556.5 224.0L561.6 224.6L566.8 225.3L571.9 225.9L577.0 226.5L582.2 227.1L587.3 227.7L592.4 228.3L597.5 228.9L602.7 229.4L607.8 230.0L612.9 230.5L618.1 231.1L623.2 231.6L628.3 232.1L633.5 232.6L638.6 233.1L643.7 233.6L648.8 234.1L654.0 234.6L659.1 235.0L664.2 235.5L669.4 236.0L674.5 236.4L679.6 236.9L684.8 237.3L689.9 237.7L695.0 238.2L700.2 238.6"/>
  <text x="138" y="30">Lorentz factor 10</text>
  <path class="s2" d="M64.0 282.0L66.6 276.9L69.1 271.8L71.7 266.7L74.3 261.7L76.8 256.7L79.4 251.8L82.0 246.9L84.5 242.2L87.1 237.5L89.7 232.9L92.2 228.5L94.8 224.2L97.3 220.0L99.9 215.9L102.5 212.0L105.0 208.2L107.6 204.6L110.2 201.2L112.7 197.8L115.3 194.7L119.2 190.2L123.0 186.1L126.8 182.4L130.7 178.9L134.5 175.8L138.4 173.0L142.2 170.6L146.1 168.4L149.9 166.4L153.8 164.8L157.6 163.3L161.5 162.1L166.6 160.9L171.7 159.9L176.9 159.3L182.0 158.9L187.1 158.8L192.3 158.9L197.4 159.2L202.5 159.7L207.6 160.3L212.8 161.0L217.9 161.9L223.0 162.8L228.2 163.9L233.3 164.9L238.4 166.1L243.6 167.3L248.7 168.5L253.8 169.8L258.9 171.0L264.1 172.3L269.2 173.7L274.3 175.0L279.5 176.3L284.6 177.6L289.7 178.9L294.9 180.2L300.0 181.5L305.1 182.8L310.3 184.1L315.4 185.4L320.5 186.6L325.6 187.9L330.8 189.1L335.9 190.3L341.0 191.5L346.2 192.6L351.3 193.8L356.4 194.9L361.6 196.0L366.7 197.1L371.8 198.2L376.9 199.3L382.1 200.3L387.2 201.3L392.3 202.3L397.5 203.3L402.6 204.3L407.7 205.2L412.9 206.2L418.0 207.1L423.1 208.0L428.2 208.9L433.4 209.8L438.5 210.6L443.6 211.5L448.8 212.3L453.9 213.1L459.0 213.9L464.2 214.7L469.3 215.4L474.4 216.2L479.6 216.9L484.7 217.7L489.8 218.4L494.9 219.1L500.1 219.8L505.2 220.5L510.3 221.2L515.5 221.8L520.6 222.5L525.7 223.1L530.9 223.7L536.0 224.3L541.1 225.0L546.2 225.6L551.4 226.1L556.5 226.7L561.6 227.3L566.8 227.9L571.9 228.4L577.0 228.9L582.2 229.5L587.3 230.0L592.4 230.5L597.5 231.0L602.7 231.5L607.8 232.0L612.9 232.5L618.1 233.0L623.2 233.5L628.3 234.0L633.5 234.4L638.6 234.9L643.7 235.3L648.8 235.8L654.0 236.2L659.1 236.6L664.2 237.1L669.4 237.5L674.5 237.9L679.6 238.3L684.8 238.7L689.9 239.1L695.0 239.5L700.2 239.9"/>
  <text x="187" y="195" text-anchor="middle">Lorentz factor 5</text>
  <path class="s3" d="M64.0 282.0L69.1 280.6L74.3 279.3L79.4 277.9L84.5 276.6L89.7 275.2L94.8 273.9L99.9 272.6L105.0 271.3L110.2 270.0L115.3 268.7L120.4 267.4L125.6 266.2L130.7 265.0L135.8 263.8L141.0 262.6L146.1 261.4L151.2 260.3L156.3 259.2L161.5 258.1L166.6 257.1L171.7 256.1L176.9 255.1L182.0 254.2L187.1 253.2L192.3 252.3L197.4 251.5L202.5 250.7L207.6 249.9L212.8 249.1L217.9 248.4L223.0 247.7L228.2 247.0L233.3 246.3L238.4 245.7L243.6 245.1L248.7 244.6L253.8 244.1L258.9 243.6L264.1 243.1L269.2 242.7L274.3 242.2L279.5 241.8L284.6 241.5L289.7 241.1L294.9 240.8L300.0 240.5L305.1 240.3L310.3 240.0L315.4 239.8L320.5 239.6L325.6 239.4L330.8 239.2L335.9 239.1L341.0 238.9L346.2 238.8L351.3 238.7L356.4 238.6L361.6 238.6L366.7 238.5L371.8 238.5L376.9 238.5L382.1 238.5L387.2 238.5L392.3 238.5L397.5 238.5L402.6 238.5L407.7 238.6L412.9 238.6L418.0 238.7L423.1 238.8L428.2 238.9L433.4 238.9L438.5 239.0L443.6 239.2L448.8 239.3L453.9 239.4L459.0 239.5L464.2 239.6L469.3 239.8L474.4 239.9L479.6 240.1L484.7 240.2L489.8 240.4L494.9 240.6L500.1 240.7L505.2 240.9L510.3 241.1L515.5 241.2L520.6 241.4L525.7 241.6L530.9 241.8L536.0 242.0L541.1 242.2L546.2 242.4L551.4 242.6L556.5 242.8L561.6 243.0L566.8 243.2L571.9 243.4L577.0 243.6L582.2 243.8L587.3 244.0L592.4 244.2L597.5 244.4L602.7 244.6L607.8 244.8L612.9 245.0L618.1 245.2L623.2 245.4L628.3 245.6L633.5 245.9L638.6 246.1L643.7 246.3L648.8 246.5L654.0 246.7L659.1 246.9L664.2 247.1L669.4 247.3L674.5 247.5L679.6 247.7L684.8 248.0L689.9 248.2L695.0 248.4L700.2 248.6"/>
  <text x="385" y="230" text-anchor="middle">Lorentz factor 2</text>
  <path class="edge dash" d="M64.0 256.9L704.0 256.9"/>
  <text class="t2" x="704" y="271" text-anchor="end">speed of light</text>
</svg>
<figcaption>Apparent transverse speed against viewing angle. An observed apparent speed of 8<em>c</em> needs a Lorentz factor above 8 and a jet pointed within about 14° of us.</figcaption>
</figure>

The same motion brightens the approaching jet by a factor of several powers of $1/\gamma(1 - \beta\cos\theta)$ and dims the receding one, which is why most jets look one-sided.

## Gamma-ray bursts

For seconds, a gamma-ray burst can be the brightest object in the gamma-ray sky, from billions of light-years away. Two arguments pin down what is happening.

**The source must be moving toward us at nearly light speed.** Brightness that varies in 10 ms suggests a region at most 3,000 km across. That much gamma radiation in that volume would turn into electron–positron pairs and never escape. If the source moves with Lorentz factor $\gamma$, the emitting region is larger by $\gamma^2$ and the photons are softer in its own frame. Escape needs $\gamma$ of at least about 100.

**The energy must be beamed.** Assuming equal emission in all directions, the brightest burst recorded, GRB 221009A, released about $10^{48}$ J, more than the rest energy of five Suns. Confined to a jet a few degrees wide it is hundreds to a thousand times less, within reach of stellar collapse.

| | Long bursts | Short bursts |
|---|---|---|
| Duration | Usually over 2 s | Usually under 2 s |
| Origin | Collapse of a rapidly spinning, stripped massive star | Merger of two neutron stars, or a neutron star and a black hole |
| Companion signal | Broad-lined Type Ic supernova | Kilonova; gravitational waves |
| Surroundings | Star-forming regions | Often outskirts of galaxies |

The two-second line is only statistical. GRB 211211A and GRB 230307A lasted far longer yet showed kilonovae. GRB 250702B, at redshift 1.036, emitted gamma rays for about 25,000 s, longer than a collapsing star is expected to feed a jet. Proposals include a white dwarf torn apart by an intermediate-mass black hole and a black hole spiralling into a companion star.

## Fast radio bursts

A fast radio burst releases about as much energy in a millisecond as the Sun does in days, at radio wavelengths alone. Its duration limits the source to some 300 km, and the implied brightness temperature of about $10^{35}$ K rules out any thermal process. The electrons must radiate in phase, as in pulsars.

Electrons along the path delay low frequencies, by an amount proportional to their column density, the **dispersion measure** (DM):

$$
\Delta t = 4.15\ \text{ms}\,\left(\frac{\text{DM}}{\text{pc cm}^{-3}}\right)\left(\frac{\nu}{\text{GHz}}\right)^{-2} .
$$

<figure class="fig">
<svg viewBox="0 0 720 320" role="img" aria-label="Arrival time against frequency for bursts with dispersion measure 100, 350 and 900">
  <path class="grid" d="M64.0 18V272"/>
  <text class="t2" x="64" y="290" text-anchor="middle">0</text>
  <path class="grid" d="M192.0 18V272"/>
  <text class="t2" x="192" y="290" text-anchor="middle">2</text>
  <path class="grid" d="M320.0 18V272"/>
  <text class="t2" x="320" y="290" text-anchor="middle">4</text>
  <path class="grid" d="M448.0 18V272"/>
  <text class="t2" x="448" y="290" text-anchor="middle">6</text>
  <path class="grid" d="M576.0 18V272"/>
  <text class="t2" x="576" y="290" text-anchor="middle">8</text>
  <path class="grid" d="M704.0 18V272"/>
  <text class="t2" x="704" y="290" text-anchor="middle">10</text>
  <path class="grid" d="M64 272.0H704"/>
  <text class="t2" x="56" y="276" text-anchor="end">400</text>
  <path class="grid" d="M64 208.5H704"/>
  <text class="t2" x="56" y="212" text-anchor="end">500</text>
  <path class="grid" d="M64 145.0H704"/>
  <text class="t2" x="56" y="149" text-anchor="end">600</text>
  <path class="grid" d="M64 81.5H704"/>
  <text class="t2" x="56" y="86" text-anchor="end">700</text>
  <path class="grid" d="M64 18.0H704"/>
  <text class="t2" x="56" y="22" text-anchor="end">800</text>
  <path class="axis" d="M64 18V272H704"/>
  <text x="384" y="312" text-anchor="middle">arrival time relative to infinite frequency (s)</text>
  <text transform="translate(16 145) rotate(-90)" text-anchor="middle">radio frequency (MHz)</text>
  <path class="s3" d="M230.0 272.0L226.7 269.4L223.5 266.9L220.4 264.3L215.9 260.5L211.6 256.7L207.5 252.9L203.6 249.0L199.8 245.2L196.2 241.4L192.7 237.5L189.3 233.7L186.1 229.9L183.0 226.1L180.0 222.2L177.2 218.4L174.4 214.6L171.7 210.7L169.1 206.9L166.7 203.1L164.3 199.2L162.0 195.4L159.7 191.6L157.6 187.8L155.5 183.9L153.5 180.1L151.5 176.3L149.7 172.4L147.8 168.6L146.1 164.8L144.3 161.0L142.7 157.1L141.1 153.3L139.5 149.5L138.0 145.6L136.5 141.8L135.1 138.0L133.7 134.2L132.4 130.3L131.1 126.5L129.8 122.7L128.6 118.8L127.4 115.0L126.2 111.2L124.7 106.1L123.3 101.0L121.9 95.9L120.5 90.8L119.2 85.6L118.0 80.5L116.7 75.4L115.6 70.3L114.4 65.2L113.3 60.1L112.3 55.0L111.2 49.9L110.2 44.8L109.3 39.7L108.3 34.6L107.4 29.5L106.6 24.4L105.7 19.3"/>
  <path class="s1" d="M644.8 272.0L639.0 270.7L633.3 269.4L627.7 268.2L622.2 266.9L616.7 265.6L611.3 264.3L606.0 263.1L600.8 261.8L595.7 260.5L590.6 259.2L585.6 258.0L580.6 256.7L575.8 255.4L571.0 254.1L566.3 252.9L561.6 251.6L557.0 250.3L552.5 249.0L548.0 247.7L543.6 246.5L539.2 245.2L534.9 243.9L530.7 242.6L526.5 241.4L522.4 240.1L518.4 238.8L514.3 237.5L510.4 236.3L506.5 235.0L502.6 233.7L498.8 232.4L491.3 229.9L484.1 227.3L477.0 224.8L470.1 222.2L463.3 219.7L456.8 217.1L450.3 214.6L444.1 212.0L438.0 209.5L432.0 206.9L426.2 204.4L420.5 201.8L415.0 199.2L409.6 196.7L404.3 194.1L399.1 191.6L394.0 189.0L389.1 186.5L384.2 183.9L379.5 181.4L374.9 178.8L370.4 176.3L366.0 173.7L361.6 171.2L357.4 168.6L353.2 166.1L349.2 163.5L345.2 161.0L341.3 158.4L337.5 155.8L333.8 153.3L330.1 150.7L326.5 148.2L323.0 145.6L319.6 143.1L316.2 140.5L312.9 138.0L309.6 135.4L306.5 132.9L303.3 130.3L298.8 126.5L294.3 122.7L290.0 118.8L285.8 115.0L281.8 111.2L277.8 107.3L273.9 103.5L270.2 99.7L266.5 95.9L263.0 92.0L259.5 88.2L256.1 84.4L252.8 80.5L249.6 76.7L246.5 72.9L243.5 69.1L240.5 65.2L237.6 61.4L234.8 57.6L232.0 53.7L229.3 49.9L226.7 46.1L224.1 42.3L221.6 38.4L219.2 34.6L216.8 30.8L214.5 26.9L212.2 23.1L209.9 19.3"/>
  <path class="s2" d="M699.8 136.7L695.7 135.4L691.6 134.2L687.5 132.9L683.5 131.6L679.5 130.3L675.5 129.0L671.6 127.8L667.7 126.5L663.9 125.2L660.1 123.9L652.6 121.4L645.2 118.8L638.0 116.3L630.9 113.7L624.0 111.2L617.1 108.6L610.4 106.1L603.9 103.5L597.4 101.0L591.0 98.4L584.8 95.9L578.7 93.3L572.7 90.8L566.7 88.2L560.9 85.6L555.2 83.1L549.6 80.5L544.1 78.0L538.7 75.4L533.3 72.9L528.1 70.3L522.9 67.8L517.9 65.2L512.9 62.7L508.0 60.1L503.1 57.6L498.4 55.0L493.7 52.5L489.1 49.9L484.6 47.4L480.1 44.8L475.8 42.3L471.5 39.7L467.2 37.1L463.0 34.6L458.9 32.0L454.9 29.5L450.9 26.9L447.0 24.4L443.1 21.8L439.3 19.3"/>
  <text x="205" y="244">DM 100</text>
  <text x="418" y="198">DM 350</text>
  <text x="591" y="94">DM 900 pc cm⁻³</text>
</svg>
<figcaption>Arrival time across the CHIME telescope's band, 400 to 800 MHz. A burst that lasts a millisecond is smeared over seconds. Software undoes the sweep for thousands of trial values of DM at once.</figcaption>
</figure>

A DM of 500 separates 800 from 400 MHz by 9.7 s. The Milky Way accounts for only a fraction of such a value, which first showed that the bursts are extragalactic. The excess counts the electrons in intergalactic space, so localised bursts have been used to find the ordinary matter missing from galaxy surveys.

As of December 2026:

- The second CHIME/FRB catalogue (January 2026) lists 4,539 bursts from 3,641 sources. Only 83 of the sources are known to repeat.
- The strongest clue to the origin is a burst from the Galactic magnetar SGR 1935+2154 in April 2020. Magnetars can make them. Bursts found in old stellar populations suggest that some magnetars form by merger or accretion-induced collapse, or that there is a second source.
- The most distant localised burst reported by 2025, FRB 20240304B, is at redshift 2.148.

## Multi-messenger astronomy

On 17 August 2017 two neutron stars merged 40 Mpc away. Gravitational waves gave the masses and distance, and about 70 observatories followed the rest.

<figure class="fig">
<svg viewBox="0 0 720 300" role="img" aria-label="Timeline of the detections of GW170817 across the spectrum on a logarithmic time axis">
  <path class="grid" d="M120 31H700"/><text x="112" y="36" text-anchor="end">Grav. waves</text>
  <rect class="w1" x="120" y="20" width="37" height="22" rx="3"/><text class="t2" x="165" y="36">100 s chirp ends at merger</text>
  <path class="grid" d="M120 63H700"/><text x="112" y="68" text-anchor="end">Gamma rays</text>
  <rect class="w8" x="255" y="52" width="18" height="22" rx="3"/>
  <path class="grid" d="M120 95H700"/><text x="112" y="100" text-anchor="end">UV</text>
  <rect class="w7" x="493" y="84" width="28" height="22" rx="3"/>
  <path class="grid" d="M120 127H700"/><text x="112" y="132" text-anchor="end">Optical</text>
  <rect class="w3" x="487" y="116" width="76" height="22" rx="3"/>
  <path class="grid" d="M120 159H700"/><text x="112" y="164" text-anchor="end">Infrared</text>
  <rect class="w4" x="488" y="148" width="116" height="22" rx="3"/>
  <path class="grid" d="M120 191H700"/><text x="112" y="196" text-anchor="end">X-rays</text>
  <rect class="w5" x="556" y="180" width="114" height="22" rx="3"/>
  <path class="grid" d="M120 223H700"/><text x="112" y="228" text-anchor="end">Radio</text>
  <rect class="w2" x="569" y="212" width="94" height="22" rx="3"/>
  <path class="axis" d="M120 246H700"/>
  <path class="axis" d="M242 246v5"/><text class="t2" x="242" y="266" text-anchor="middle">1 s</text>
  <path class="axis" d="M337 246v5"/><text class="t2" x="337" y="266" text-anchor="middle">1 min</text>
  <path class="axis" d="M432 246v5"/><text class="t2" x="432" y="266" text-anchor="middle">1 h</text>
  <path class="axis" d="M505 246v5"/><text class="t2" x="505" y="266" text-anchor="middle">1 day</text>
  <path class="axis" d="M558 246v5"/><text class="t2" x="558" y="266" text-anchor="middle">10 d</text>
  <path class="axis" d="M611 246v5"/><text class="t2" x="611" y="266" text-anchor="middle">100 d</text>
  <path class="axis" d="M665 246v5"/><text class="t2" x="665" y="266" text-anchor="middle">1000 d</text>
  <text class="t2" x="282" y="68">delay 1.7 s</text><text x="410" y="290" text-anchor="middle">time after merger (logarithmic)</text>
</svg>
<figcaption>When each signal from GW170817 was detected. The colour change from ultraviolet to infrared over days is the mark of freshly made heavy elements, whose complex atoms block blue light. X-rays and radio came late because the jet pointed about 20° away and became visible only as it slowed and widened.</figcaption>
</figure>

One event showed that mergers make short gamma-ray bursts, that they make *r*-process elements (about $0.05\,M_\odot$ of ejecta), and that gravitational waves travel at the speed of light to about one part in $10^{15}$. No later merger has been seen as clearly in both channels. A weak candidate on 18 August 2025, S250818k, was linked to the transient AT 2025ulz, but follow-up mostly favours an unrelated Type IIb supernova.

Other results, as of December 2026:

| Messenger | Result |
|---|---|
| Gravitational waves | GWTC-5.0 (May 2026) lists 390 events through January 2025, nearly all black-hole pairs. The black-hole mass distribution has features near 10 and $35\,M_\odot$. |
| Neutrinos from active galaxies | IceCube linked a neutrino to the flaring blazar TXS 0506+056 in 2017 and found an excess from the nearby galaxy NGC 1068 (4.2σ, 2022). Samples of X-ray-bright active galaxies now show excesses near 3σ. The matching gamma rays are absent, so they are probably absorbed close to the black hole. |
| Extreme neutrinos | KM3NeT recorded an event of about 220 PeV in February 2023, the most energetic neutrino known. Its source is unidentified; blazars and cosmic rays striking the microwave background are the main proposals. |
| Astrometry | Gaia DR4 raised the number of black holes found through the motion of a visible companion from 3 to 26, which suggests more than $10^5$ such pairs in the Galaxy. |

Three questions connect these results: the maximum mass of a neutron star, whether anything populates the gap between it and $5\,M_\odot$, and which events make the heaviest elements. Each needs more mergers with a light signal.

## See also

- [Black Holes](../relativity/black-holes.html): horizons, orbits and spin.
- [Gravitational Waves](../relativity/gravitational-waves.html): how merger signals are generated and read.
- [Stellar Structure & Evolution](stars.html): how these objects form.
- [Classical and Quantum Statistics](../statistical-mechanics/classical-and-quantum.html): the Fermi gas in full.
- [Particle Physics & Detectors](../nuclear-and-particle/particle.html): how neutrinos and gamma rays are detected.
