---
layout: docs
title: "Electromagnetism: Maxwell's Equations & Waves"
description: "Time-varying fields: induction, displacement current, energy flow, and electromagnetic waves in vacuum, matter, cables and waveguides, with worked numbers."
permalink: /docs/physics/electromagnetism/maxwell-and-waves.html
---

Once sources change with time, the electric and magnetic fields can no longer be solved separately. A changing $\mathbf{B}$ produces $\mathbf{E}$, a changing $\mathbf{E}$ produces $\mathbf{B}$, and the pair can leave its sources behind and travel. This page starts from the two coupling terms, follows the energy, and then works through waves: in vacuum, in glass and metal, at surfaces, and confined to cables and pipes.

The equations themselves are illustrated one by one in the [overview](./#maxwells-equations). In local form:

$$
\begin{aligned}
\nabla\cdot\mathbf{E} &= \rho/\varepsilon_0, &
\nabla\times\mathbf{E} &= -\partial_t\mathbf{B},\\
\nabla\cdot\mathbf{B} &= 0, &
\nabla\times\mathbf{B} &= \mu_0\mathbf{J}+\mu_0\varepsilon_0\,\partial_t\mathbf{E}
\end{aligned}
$$

## Induction

The electromotive force around a circuit equals the rate at which magnetic flux through it changes:

$$
\mathcal{E} = -\frac{d\Phi}{dt},
\qquad
\Phi = \int_S\mathbf{B}\cdot d\mathbf{A}
$$

<figure class="fig fig--wide">
<svg viewBox="0 0 720 330" role="img" aria-label="Flux through a coil and the voltage across it as a magnet falls through. Flux rises and falls in one bump; voltage has a negative peak then a taller, narrower positive peak, crossing zero when flux is largest.">
  <path class="grid" d="M60 133.0H690M60 88.0H690M60 43.0H690"/>
  <path class="axis" d="M60 28V133H690"/>
  <text class="t2" x="53" y="137" text-anchor="end">0</text>
  <text class="t2" x="53" y="92" text-anchor="end">15</text>
  <text class="t2" x="53" y="47" text-anchor="end">30</text>
  <text class="t2" x="60" y="19">flux per turn Φ (µWb)</text>
  <path class="s1" d="M60.1 130.3L131.8 128.3L159.9 126.9L183.9 125.2L205.1 123L223.5 120.4L239.5 117.3L254.4 113.6L265.9 109.9L276.8 105.5L286.5 100.8L296.3 95.2L306 88.6L315.8 81L324.9 73.1L345 54.5L354.8 46.6L359.9 43.3L365.1 40.8L370.2 39.2L374.8 38.8L380 39.3L385.1 40.9L390.3 43.6L396 47.6L405.8 56.3L424.7 75.6L433.9 84.4L443.6 92.8L452.8 99.5L461.9 105.1L471.1 109.8L480.9 113.9L491.8 117.6L506.1 121.2L521.6 124.1L539.3 126.4L560 128.3L583.5 129.7L612.1 130.7L689.5 132.1"/>
  <path class="grid" d="M145.9 172V287M260.5 172V287M375.0 172V287M489.5 172V287M604.1 172V287M60 275.5H690M60 229.5H690M60 183.5H690"/>
  <path class="axis" d="M60 172V287H690"/>
  <text class="t2" x="145.9" y="304" text-anchor="middle">-40</text>
  <text class="t2" x="260.5" y="304" text-anchor="middle">-20</text>
  <text class="t2" x="375" y="304" text-anchor="middle">0</text>
  <text class="t2" x="489.5" y="304" text-anchor="middle">20</text>
  <text class="t2" x="604.1" y="304" text-anchor="middle">40</text>
  <text class="t2" x="53" y="279.5" text-anchor="end">-0.8</text>
  <text class="t2" x="53" y="233.5" text-anchor="end">0</text>
  <text class="t2" x="53" y="187.5" text-anchor="end">0.8</text>
  <text class="t2" x="375" y="323" text-anchor="middle">time from passing the centre (ms)</text>
  <text class="t2" x="60" y="163">emf across 500 turns (V)</text>
  <path class="axis" d="M60 229.5L690 229.5"/>
  <path class="s2" d="M60.1 230.5L122.6 231.5L167.9 233.2L202.9 235.9L217.2 237.6L230.4 239.7L249.9 244.1L267.6 249.9L276.8 253.7L286.5 258.4L313.5 273.8L321.5 277.9L326.1 279.6L330.1 280.7L334.1 281.1L337.6 280.8L343.3 279L348.4 275.5L353.6 270.1L358.8 262.7L363.4 254.7L367.9 245.4L387.4 201.7L392.6 192L397.2 184.9L401.8 179.4L406.3 175.5L410.9 173.3L416.1 172.5L419.5 172.8L423 173.7L430.4 177.2L437.3 181.5L460.8 197.9L469.4 203.1L478 207.5L486.6 211.3L495.8 214.6L504.9 217.3L515.3 219.7L527.9 222L542.2 223.8L576 226.5L621.9 228.1L689.5 229"/>
  <path class="edge dash" d="M375.0 28V287"/>
  <text class="t2" x="386.455" y="34">magnet at the centre</text>
  <text x="392.182" y="279.5">−0.90 V</text>
  <text x="357.818" y="187.5" text-anchor="end">+0.99 V</text>
</svg>
<figcaption>Computed for a 1 A·m² magnet dropped from 10 cm above a 500-turn coil of radius 2 cm. The voltage follows the slope of the flux, not the flux. The second peak is taller and narrower because the magnet is moving faster, but both lobes have the same area, NΦ<sub>max</sub>.</figcaption>
</figure>

One formula covers two mechanisms. If the circuit moves, the magnetic force $q\mathbf{v}\times\mathbf{B}$ pushes the charges. If the field changes while the circuit sits still, there is no magnetic force on a charge at rest, and an electric field with circulation does the pushing. That both give the same answer, depending only on relative motion, is the observation with which Einstein opened his 1905 paper on [special relativity](../relativity/special-relativity.html).

The induced $\mathbf{E}$ is not the gradient of any potential. In a changing magnetic field, "the voltage between two points" depends on the path taken by the meter leads.

**Worked example: a generator.** A coil of $N=100$ turns and area $0.02$ m² turns at 50 revolutions per second in a field of 0.5 T. The flux linkage is $NBA\cos\omega t$, so the peak emf is $NBA\omega=100\times0.5\times0.02\times314=314$ V, about 220 V rms.

### Inductance

A circuit's own field also threads it, with flux proportional to its current: $\Phi=LI$, giving a back-emf $-L\,dI/dt$. For a solenoid of length $\ell$ and cross-section $A$, $L=\mu_0N^2A/\ell$. Building the current up against the back-emf stores energy

$$
U = \tfrac12LI^2 = \frac{1}{2\mu_0}\int B^2\,d^3r
$$

At 1 T that is 400 kJ/m³, ten thousand times the most that an electric field in air can hold. Interrupting an inductive current forces the voltage up until something conducts. Ignition coils use this; relay drivers need a diode to survive it.

## Displacement current

Take the divergence of the static Ampère law. The left side, $\nabla\cdot(\nabla\times\mathbf{B})$, is identically zero, so the law requires $\nabla\cdot\mathbf{J}=0$. But charge conservation says

$$
\nabla\cdot\mathbf{J} = -\frac{\partial\rho}{\partial t}
$$

so the static law is inconsistent wherever charge is building up, as on the plates of a charging capacitor. Substituting Gauss's law for $\rho$ shows what is missing: $\mathbf{J}+\varepsilon_0\,\partial_t\mathbf{E}$ always has zero divergence, and that is the combination that must appear.

**Worked example.** Circular plates of radius $R=5$ cm are charged by 1 A. The field between them grows at $I/\varepsilon_0\pi R^2=1.4\times10^{13}$ V/m per second. The magnetic field at the rim is $\mu_0I/2\pi R=4$ µT, the same as beside the wire at that distance. Inside, at $r<R$, only part of the flux is enclosed and $B=\mu_0Ir/2\pi R^2$.

For slow changes the extra term is negligible outside capacitors. In a conductor the ratio of displacement to conduction current is $\varepsilon\omega/\sigma$, about $10^{-9}$ in copper at 1 GHz. That is why it was found by argument and not by experiment.

## Energy flow: the Poynting vector

How does energy get from a battery to a lamp? Taking the rate of work done by the fields, $\mathbf{J}\cdot\mathbf{E}$, and using Maxwell's equations to eliminate $\mathbf{J}$ gives a conservation law:

$$
\frac{\partial u}{\partial t} + \nabla\cdot\mathbf{S} = -\mathbf{J}\cdot\mathbf{E},
\qquad
u = \frac{\varepsilon_0E^2}{2}+\frac{B^2}{2\mu_0},
\qquad
\mathbf{S} = \frac{1}{\mu_0}\mathbf{E}\times\mathbf{B}
$$

$u$ is the energy per unit volume and $\mathbf{S}$ the power crossing unit area. Energy leaves the field only where it does work on charges.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 300" role="img" aria-label="Lengthwise section through a coaxial cable. Between inner and outer conductor the electric field is radial and the magnetic field circles the axis, so energy flows along the cable, most densely next to the inner conductor.">
  <rect class="w4" x="40.0" y="31.0" width="640.0" height="14.0"/>
  <rect class="w4" x="40.0" y="255.0" width="640.0" height="14.0"/>
  <rect class="w4" x="40.0" y="128.0" width="640.0" height="44.0"/>
  <path class="s4" d="M60 150L191.6 150"/>
  <path class="f4" d="M200 150L189 154.9L189 145.1Z"/>
  <text x="210" y="155">current I</text>
  <path class="s4" d="M200 38L67 38"/>
  <path class="f4" d="M60 38L69.1 33.9L69.1 42.1Z"/>
  <path class="s4" d="M200 262L67 262"/>
  <path class="f4" d="M60 262L69.1 257.9L69.1 266.1Z"/>
  <path class="s2" d="M75 128L75 52.3"/>
  <path class="f2" d="M75 46L78.7 54.2L71.3 54.2Z"/>
  <path class="s2" d="M75 172L75 247.7"/>
  <path class="f2" d="M75 254L71.3 245.8L78.7 245.8Z"/>
  <path class="s2" d="M135 128L135 52.3"/>
  <path class="f2" d="M135 46L138.7 54.2L131.3 54.2Z"/>
  <path class="s2" d="M135 172L135 247.7"/>
  <path class="f2" d="M135 254L131.3 245.8L138.7 245.8Z"/>
  <path class="s2" d="M195 128L195 52.3"/>
  <path class="f2" d="M195 46L198.7 54.2L191.3 54.2Z"/>
  <path class="s2" d="M195 172L195 247.7"/>
  <path class="f2" d="M195 254L191.3 245.8L198.7 245.8Z"/>
  <text class="ti" x="84" y="70">E</text>
  <circle class="box" cx="265.0" cy="118.0" r="5.5"/>
  <circle class="f1" cx="265.0" cy="118.0" r="1.8"/>
  <circle class="box" cx="265.0" cy="182.0" r="5.5"/>
  <path class="s1" d="M262 179l6 6m0 -6l-6 6"/>
  <circle class="box" cx="295.0" cy="118.0" r="5.5"/>
  <circle class="f1" cx="295.0" cy="118.0" r="1.8"/>
  <circle class="box" cx="295.0" cy="182.0" r="5.5"/>
  <path class="s1" d="M292 179l6 6m0 -6l-6 6"/>
  <circle class="box" cx="325.0" cy="118.0" r="5.5"/>
  <circle class="f1" cx="325.0" cy="118.0" r="1.8"/>
  <circle class="box" cx="325.0" cy="182.0" r="5.5"/>
  <path class="s1" d="M322 179l6 6m0 -6l-6 6"/>
  <circle class="box" cx="265.0" cy="104.0" r="5.5"/>
  <circle class="f1" cx="265.0" cy="104.0" r="1.8"/>
  <circle class="box" cx="265.0" cy="196.0" r="5.5"/>
  <path class="s1" d="M262 193l6 6m0 -6l-6 6"/>
  <circle class="box" cx="295.0" cy="104.0" r="5.5"/>
  <circle class="f1" cx="295.0" cy="104.0" r="1.8"/>
  <circle class="box" cx="295.0" cy="196.0" r="5.5"/>
  <path class="s1" d="M292 193l6 6m0 -6l-6 6"/>
  <circle class="box" cx="325.0" cy="104.0" r="5.5"/>
  <circle class="f1" cx="325.0" cy="104.0" r="1.8"/>
  <circle class="box" cx="325.0" cy="196.0" r="5.5"/>
  <path class="s1" d="M322 193l6 6m0 -6l-6 6"/>
  <circle class="box" cx="280.0" cy="86.0" r="5.5"/>
  <circle class="f1" cx="280.0" cy="86.0" r="1.8"/>
  <circle class="box" cx="280.0" cy="214.0" r="5.5"/>
  <path class="s1" d="M277 211l6 6m0 -6l-6 6"/>
  <circle class="box" cx="310.0" cy="86.0" r="5.5"/>
  <circle class="f1" cx="310.0" cy="86.0" r="1.8"/>
  <circle class="box" cx="310.0" cy="214.0" r="5.5"/>
  <path class="s1" d="M307 211l6 6m0 -6l-6 6"/>
  <circle class="box" cx="280.0" cy="62.0" r="5.5"/>
  <circle class="f1" cx="280.0" cy="62.0" r="1.8"/>
  <circle class="box" cx="280.0" cy="238.0" r="5.5"/>
  <path class="s1" d="M277 235l6 6m0 -6l-6 6"/>
  <circle class="box" cx="310.0" cy="62.0" r="5.5"/>
  <circle class="f1" cx="310.0" cy="62.0" r="1.8"/>
  <circle class="box" cx="310.0" cy="238.0" r="5.5"/>
  <path class="s1" d="M307 235l6 6m0 -6l-6 6"/>
  <text class="ti" x="340" y="70">B</text>
  <path class="w3" d="M420 128L650 128L623.2 126.6L581.9 123.8L540.1 119.6L520.7 116.7L505.6 113.9L493.6 111.1L479.9 106.9L469.7 102.7L461.9 98.5L455.8 94.2L449.5 88.6L445.9 84.4L442.8 80.2L437.5 70.3L433.5 59.1L430.1 45L420 45Z"/>
  <path class="s3" d="M420 120L538.8 120"/>
  <path class="f3" d="M543.7 120L537.3 122.9L537.3 117.1Z"/>
  <path class="s3" d="M420 108L478.2 108"/>
  <path class="f3" d="M483.1 108L476.7 110.9L476.7 105.1Z"/>
  <path class="s3" d="M420 92L448.2 92"/>
  <path class="f3" d="M453.1 92L446.7 94.9L446.7 89.1Z"/>
  <path class="s3" d="M420 70L432.5 70"/>
  <path class="f3" d="M437.4 70L431 72.9L431 67.1Z"/>
  <path class="s3" d="M420 52L426.7 52"/>
  <path class="f3" d="M431.6 52L425.2 54.9L425.2 49.1Z"/>
  <path class="w3" d="M420 172L650 172L623.2 173.4L581.9 176.2L540.1 180.4L520.7 183.3L505.6 186.1L493.6 188.9L479.9 193.1L469.7 197.3L461.9 201.5L455.8 205.8L449.5 211.4L445.9 215.6L442.8 219.8L437.5 229.7L433.5 240.9L430.1 255L420 255Z"/>
  <path class="s3" d="M420 180L538.8 180"/>
  <path class="f3" d="M543.7 180L537.3 182.9L537.3 177.1Z"/>
  <path class="s3" d="M420 192L478.2 192"/>
  <path class="f3" d="M483.1 192L476.7 194.9L476.7 189.1Z"/>
  <path class="s3" d="M420 208L448.2 208"/>
  <path class="f3" d="M453.1 208L446.7 210.9L446.7 205.1Z"/>
  <path class="s3" d="M420 230L432.5 230"/>
  <path class="f3" d="M437.4 230L431 232.9L431 227.1Z"/>
  <path class="s3" d="M420 248L426.7 248"/>
  <path class="f3" d="M431.6 248L425.2 250.9L425.2 245.1Z"/>
  <text x="560" y="78">S = E × B/μ₀</text>
  <text class="t2" x="560" y="96">falls as 1/r²</text>
</svg>
<figcaption>Dots point out of the page, crosses into it. The energy travels in the space between the conductors, in the direction of E × B. The wires guide it; they do not carry it.</figcaption>
</figure>

**Worked example: a coaxial cable.** With voltage $V$ between conductors of radii $a$ and $b$ and current $I$, the fields are $E=V/[r\ln(b/a)]$ and $B=\mu_0I/2\pi r$. Integrating over the gap:

$$
P = \int_a^b\frac{EB}{\mu_0}\,2\pi r\,dr = \frac{VI}{\ln(b/a)}\int_a^b\frac{dr}{r} = VI
$$

The circuit formula comes out, but the power flows entirely through the insulator. The electrons, meanwhile, drift at a fraction of a millimetre per second. If the wire has resistance there is also a small $\mathbf{E}$ along it, so $\mathbf{S}$ tilts slightly inward. The inward part delivers exactly $I^2R$, which is how a wire gets its heat.

Fields also carry momentum, with density $\mathbf{S}/c^2$. Light absorbed at normal incidence exerts pressure $S/c$, and light reflected exerts twice that. Sunlight at the Earth's distance, 1361 W/m², pushes with 4.5 µPa. This is negligible for a planet but enough to propel a solar sail, and to disturb satellite orbits measurably.

## Potentials and gauge freedom {#gauge-freedom}

Because $\nabla\cdot\mathbf{B}=0$ still holds, $\mathbf{B}=\nabla\times\mathbf{A}$. Faraday's law then says $\mathbf{E}+\partial_t\mathbf{A}$ has no curl, so it is a gradient:

$$
\mathbf{B} = \nabla\times\mathbf{A},
\qquad
\mathbf{E} = -\nabla V-\frac{\partial\mathbf{A}}{\partial t}
$$

Two of the four equations are now satisfied automatically, and six field components are replaced by four potentials. The potentials are not unique. For any function $\chi(\mathbf{r},t)$,

$$
\mathbf{A}\to\mathbf{A}+\nabla\chi,
\qquad
V\to V-\frac{\partial\chi}{\partial t}
$$

changes neither field. Choosing a condition that removes this freedom is called fixing the gauge:

| Gauge | Condition | Good for | Note |
|---|---|---|---|
| Coulomb | $\nabla\cdot\mathbf{A}=0$ | atoms, quantum optics | $V$ responds instantly everywhere; $\mathbf{E}$ still does not |
| Lorenz | $\nabla\cdot\mathbf{A}+\frac{1}{c^2}\partial_tV=0$ | [radiation](radiation.html), relativity | $V$ and $\mathbf{A}$ obey the same wave equation, driven by $\rho$ and $\mathbf{J}$ |

In the Lorenz gauge every component propagates at $c$ from its source, which is the starting point for antennas and accelerating charges. The gauge freedom itself turns out to be the deeper fact: demanding it locally of a charged quantum field forces the electromagnetic field to exist. See [gauge theory](../gauge-and-standard-model.html).

## Waves in vacuum

With no charge or current, take the curl of Faraday's law and substitute the Ampère–Maxwell law:

$$
\nabla\times(\nabla\times\mathbf{E}) = -\nabla^2\mathbf{E} = -\mu_0\varepsilon_0\frac{\partial^2\mathbf{E}}{\partial t^2}
\quad\Rightarrow\quad
\nabla^2\mathbf{E} = \frac{1}{c^2}\frac{\partial^2\mathbf{E}}{\partial t^2},
\qquad
c = \frac{1}{\sqrt{\mu_0\varepsilon_0}}
$$

$\mathbf{B}$ obeys the same equation. Any shape travels at $c$ without distortion; sinusoidal plane waves, $\mathbf{E}=\mathbf{E}_0\cos(\mathbf{k}\cdot\mathbf{r}-\omega t)$ with $\omega=ck$, are the convenient building blocks. Putting one back into the first-order equations gives its structure:

- $\mathbf{E}$ and $\mathbf{B}$ are both perpendicular to $\mathbf{k}$ (the wave is transverse).
- $\mathbf{B}=\hat{\mathbf{k}}\times\mathbf{E}/c$, so they are perpendicular to each other and in phase.
- Their energy densities are equal, and the average intensity is $\langle S\rangle=\tfrac12\varepsilon_0cE_0^2=E_0^2/2Z_0$ with $Z_0=\mu_0c=377$ Ω.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 300" role="img" aria-label="A plane electromagnetic wave travelling to the right. Electric field arrows are vertical, magnetic field arrows point toward and away from the viewer, both in phase and perpendicular to the direction of travel.">
  <path class="w1" d="M50 150L45.8 163L44.1 170.3L43.5 176.9L44.3 182.5L46.8 186.9L49.5 189.1L51.2 190L57.8 191.7L63.4 192L70 191.6L81.7 189.8L95.5 186.6L111.2 182.1L147.5 169.7L236 136.3L274.4 122.6L291.5 117.1L307 112.8L320.4 109.8L331.8 108.2L340.9 108.2L347.8 109.6L349.7 110.4L352.6 112.5L354.7 115.1L356 118.4L356.5 124.1L355.7 130.8L353 140.8L345.5 164.3L343.9 171.5L343.5 177.9L344.6 183.3L346.2 186.3L347.4 187.5L350.3 189.6L352.2 190.4L356.5 191.5L364.9 192L375.5 190.9L388.3 188.4L408.5 182.9L425.6 177.4L450.7 168.6L539.4 135.1L571.3 123.6L588.8 117.9L604.5 113.4L618.3 110.2L626.4 108.8L636.6 108L644.6 108.7L650.5 110.9L652 111.9L654.3 114.4L656.2 119.3L656.5 123.1L656.2 127.4L654.2 137L650 150Z"/>
  <path class="s1" d="M65 150L49.9 160.2"/>
  <path class="f1" d="M45.8 163L49.5 157L52.7 161.8Z"/>
  <path class="s1" d="M80 150L47.6 171.9"/>
  <path class="f1" d="M43.6 174.7L47.2 168.7L50.4 173.5Z"/>
  <path class="s1" d="M95 150L48.9 181.2"/>
  <path class="f1" d="M44.8 184L48.5 178L51.7 182.8Z"/>
  <path class="s1" d="M110 150L55.1 187.2"/>
  <path class="f1" d="M51 189.9L54.7 184L57.9 188.7Z"/>
  <path class="s1" d="M125 150L67.1 189.3"/>
  <path class="f1" d="M63 192L66.7 186.1L69.9 190.8Z"/>
  <path class="s1" d="M140 150L85.1 187.2"/>
  <path class="f1" d="M81 189.9L84.7 184L87.9 188.7Z"/>
  <path class="s1" d="M155 150L108.9 181.2"/>
  <path class="f1" d="M104.8 184L108.5 178L111.7 182.8Z"/>
  <path class="s1" d="M170 150L137.6 171.9"/>
  <path class="f1" d="M133.6 174.7L137.2 168.7L140.4 173.5Z"/>
  <path class="s1" d="M185 150L169.9 160.2"/>
  <path class="f1" d="M165.8 163L169.5 157L172.7 161.8Z"/>
  <path class="s1" d="M215 150L230.1 139.8"/>
  <path class="f1" d="M234.2 137L230.5 143L227.3 138.2Z"/>
  <path class="s1" d="M230 150L262.4 128.1"/>
  <path class="f1" d="M266.4 125.3L262.8 131.3L259.6 126.5Z"/>
  <path class="s1" d="M245 150L291.1 118.8"/>
  <path class="f1" d="M295.2 116L291.5 122L288.3 117.2Z"/>
  <path class="s1" d="M260 150L314.9 112.8"/>
  <path class="f1" d="M319 110.1L315.3 116L312.1 111.3Z"/>
  <path class="s1" d="M275 150L332.9 110.7"/>
  <path class="f1" d="M337 108L333.3 113.9L330.1 109.2Z"/>
  <path class="s1" d="M290 150L344.9 112.8"/>
  <path class="f1" d="M349 110.1L345.3 116L342.1 111.3Z"/>
  <path class="s1" d="M305 150L351.1 118.8"/>
  <path class="f1" d="M355.2 116L351.5 122L348.3 117.2Z"/>
  <path class="s1" d="M320 150L352.4 128.1"/>
  <path class="f1" d="M356.4 125.3L352.8 131.3L349.6 126.5Z"/>
  <path class="s1" d="M335 150L350.1 139.8"/>
  <path class="f1" d="M354.2 137L350.5 143L347.3 138.2Z"/>
  <path class="s1" d="M365 150L349.9 160.2"/>
  <path class="f1" d="M345.8 163L349.5 157L352.7 161.8Z"/>
  <path class="s1" d="M380 150L347.6 171.9"/>
  <path class="f1" d="M343.6 174.7L347.2 168.7L350.4 173.5Z"/>
  <path class="s1" d="M395 150L348.9 181.2"/>
  <path class="f1" d="M344.8 184L348.5 178L351.7 182.8Z"/>
  <path class="s1" d="M410 150L355.1 187.2"/>
  <path class="f1" d="M351 189.9L354.7 184L357.9 188.7Z"/>
  <path class="s1" d="M425 150L367.1 189.3"/>
  <path class="f1" d="M363 192L366.7 186.1L369.9 190.8Z"/>
  <path class="s1" d="M440 150L385.1 187.2"/>
  <path class="f1" d="M381 189.9L384.7 184L387.9 188.7Z"/>
  <path class="s1" d="M455 150L408.9 181.2"/>
  <path class="f1" d="M404.8 184L408.5 178L411.7 182.8Z"/>
  <path class="s1" d="M470 150L437.6 171.9"/>
  <path class="f1" d="M433.6 174.7L437.2 168.7L440.4 173.5Z"/>
  <path class="s1" d="M485 150L469.9 160.2"/>
  <path class="f1" d="M465.8 163L469.5 157L472.7 161.8Z"/>
  <path class="s1" d="M515 150L530.1 139.8"/>
  <path class="f1" d="M534.2 137L530.5 143L527.3 138.2Z"/>
  <path class="s1" d="M530 150L562.4 128.1"/>
  <path class="f1" d="M566.4 125.3L562.8 131.3L559.6 126.5Z"/>
  <path class="s1" d="M545 150L591.1 118.8"/>
  <path class="f1" d="M595.2 116L591.5 122L588.3 117.2Z"/>
  <path class="s1" d="M560 150L614.9 112.8"/>
  <path class="f1" d="M619 110.1L615.3 116L612.1 111.3Z"/>
  <path class="s1" d="M575 150L632.9 110.7"/>
  <path class="f1" d="M637 108L633.3 113.9L630.1 109.2Z"/>
  <path class="s1" d="M590 150L644.9 112.8"/>
  <path class="f1" d="M649 110.1L645.3 116L642.1 111.3Z"/>
  <path class="s1" d="M605 150L651.1 118.8"/>
  <path class="f1" d="M655.2 116L651.5 122L648.3 117.2Z"/>
  <path class="s1" d="M620 150L652.4 128.1"/>
  <path class="f1" d="M656.4 125.3L652.8 131.3L649.6 126.5Z"/>
  <path class="s1" d="M635 150L650.1 139.8"/>
  <path class="f1" d="M654.2 137L650.5 143L647.3 138.2Z"/>
  <path class="s2" d="M65 150L65 124"/>
  <path class="f2" d="M65 119.1L67.9 125.5L62.1 125.5Z"/>
  <path class="s2" d="M80 150L80 96.1"/>
  <path class="f2" d="M80 91.2L82.9 97.6L77.1 97.6Z"/>
  <path class="s2" d="M95 150L95 74"/>
  <path class="f2" d="M95 69.1L97.9 75.5L92.1 75.5Z"/>
  <path class="s2" d="M110 150L110 59.8"/>
  <path class="f2" d="M110 54.9L112.9 61.3L107.1 61.3Z"/>
  <path class="s2" d="M125 150L125 54.9"/>
  <path class="f2" d="M125 50L127.9 56.4L122.1 56.4Z"/>
  <path class="s2" d="M140 150L140 59.8"/>
  <path class="f2" d="M140 54.9L142.9 61.3L137.1 61.3Z"/>
  <path class="s2" d="M155 150L155 74"/>
  <path class="f2" d="M155 69.1L157.9 75.5L152.1 75.5Z"/>
  <path class="s2" d="M170 150L170 96.1"/>
  <path class="f2" d="M170 91.2L172.9 97.6L167.1 97.6Z"/>
  <path class="s2" d="M185 150L185 124"/>
  <path class="f2" d="M185 119.1L187.9 125.5L182.1 125.5Z"/>
  <path class="s2" d="M215 150L215 176"/>
  <path class="f2" d="M215 180.9L212.1 174.5L217.9 174.5Z"/>
  <path class="s2" d="M230 150L230 203.9"/>
  <path class="f2" d="M230 208.8L227.1 202.4L232.9 202.4Z"/>
  <path class="s2" d="M245 150L245 226"/>
  <path class="f2" d="M245 230.9L242.1 224.5L247.9 224.5Z"/>
  <path class="s2" d="M260 150L260 240.2"/>
  <path class="f2" d="M260 245.1L257.1 238.7L262.9 238.7Z"/>
  <path class="s2" d="M275 150L275 245.1"/>
  <path class="f2" d="M275 250L272.1 243.6L277.9 243.6Z"/>
  <path class="s2" d="M290 150L290 240.2"/>
  <path class="f2" d="M290 245.1L287.1 238.7L292.9 238.7Z"/>
  <path class="s2" d="M305 150L305 226"/>
  <path class="f2" d="M305 230.9L302.1 224.5L307.9 224.5Z"/>
  <path class="s2" d="M320 150L320 203.9"/>
  <path class="f2" d="M320 208.8L317.1 202.4L322.9 202.4Z"/>
  <path class="s2" d="M335 150L335 176"/>
  <path class="f2" d="M335 180.9L332.1 174.5L337.9 174.5Z"/>
  <path class="s2" d="M365 150L365 124"/>
  <path class="f2" d="M365 119.1L367.9 125.5L362.1 125.5Z"/>
  <path class="s2" d="M380 150L380 96.1"/>
  <path class="f2" d="M380 91.2L382.9 97.6L377.1 97.6Z"/>
  <path class="s2" d="M395 150L395 74"/>
  <path class="f2" d="M395 69.1L397.9 75.5L392.1 75.5Z"/>
  <path class="s2" d="M410 150L410 59.8"/>
  <path class="f2" d="M410 54.9L412.9 61.3L407.1 61.3Z"/>
  <path class="s2" d="M425 150L425 54.9"/>
  <path class="f2" d="M425 50L427.9 56.4L422.1 56.4Z"/>
  <path class="s2" d="M440 150L440 59.8"/>
  <path class="f2" d="M440 54.9L442.9 61.3L437.1 61.3Z"/>
  <path class="s2" d="M455 150L455 74"/>
  <path class="f2" d="M455 69.1L457.9 75.5L452.1 75.5Z"/>
  <path class="s2" d="M470 150L470 96.1"/>
  <path class="f2" d="M470 91.2L472.9 97.6L467.1 97.6Z"/>
  <path class="s2" d="M485 150L485 124"/>
  <path class="f2" d="M485 119.1L487.9 125.5L482.1 125.5Z"/>
  <path class="s2" d="M515 150L515 176"/>
  <path class="f2" d="M515 180.9L512.1 174.5L517.9 174.5Z"/>
  <path class="s2" d="M530 150L530 203.9"/>
  <path class="f2" d="M530 208.8L527.1 202.4L532.9 202.4Z"/>
  <path class="s2" d="M545 150L545 226"/>
  <path class="f2" d="M545 230.9L542.1 224.5L547.9 224.5Z"/>
  <path class="s2" d="M560 150L560 240.2"/>
  <path class="f2" d="M560 245.1L557.1 238.7L562.9 238.7Z"/>
  <path class="s2" d="M575 150L575 245.1"/>
  <path class="f2" d="M575 250L572.1 243.6L577.9 243.6Z"/>
  <path class="s2" d="M590 150L590 240.2"/>
  <path class="f2" d="M590 245.1L587.1 238.7L592.9 238.7Z"/>
  <path class="s2" d="M605 150L605 226"/>
  <path class="f2" d="M605 230.9L602.1 224.5L607.9 224.5Z"/>
  <path class="s2" d="M620 150L620 203.9"/>
  <path class="f2" d="M620 208.8L617.1 202.4L622.9 202.4Z"/>
  <path class="s2" d="M635 150L635 176"/>
  <path class="f2" d="M635 180.9L632.1 174.5L637.9 174.5Z"/>
  <path class="s2" d="M50 150L65.1 118.9L74.1 101.6L83.2 86L92.2 72.7L101.3 62.1L107.3 56.8L110.3 54.7L116.3 51.6L119.3 50.7L125.4 50L131.4 50.9L134.4 51.9L140.5 55.2L143.5 57.4L149.5 62.9L158.5 73.7L167.6 87.2L176.6 103L188.7 126.5L215.8 182.5L224.9 199.8L233.9 215.2L243 228.3L252 238.6L258 243.8L261.1 245.8L267.1 248.6L270.1 249.5L276.1 250L279.1 249.6L282.2 248.9L288.2 246.2L291.2 244.3L297.2 239.4L303.3 233L309.3 225.3L318.3 211.6L327.4 195.6L339.4 171.9L366.6 116L375.6 98.9L384.7 83.6L393.7 70.7L402.8 60.6L408.8 55.7L411.8 53.8L417.8 51.1L423.9 50L426.9 50.1L429.9 50.5L435.9 52.6L438.9 54.2L445 58.6L451 64.5L457 71.7L466.1 84.8L478.1 105.8L487.2 123.5L517.3 185.5L526.4 202.5L532.4 212.8L541.5 226.3L550.5 237.1L556.5 242.6L559.5 244.8L565.6 248.1L571.6 249.7L574.6 250L577.6 249.8L583.7 248.4L586.7 247L592.7 243.2L595.7 240.7L601.8 234.7L610.8 223.2L616.8 214L622.9 203.8L634.9 181.1L650 150"/>
  <path class="edge" d="M20 150L686.6 150"/>
  <path class="head" d="M695 150L684 154.9L684 145.1Z"/>
  <text class="ti" x="700" y="140" text-anchor="middle">k</text>
  <text class="ti" x="125" y="38" text-anchor="middle">E</text>
  <text class="ti" x="49" y="206" text-anchor="middle">B = E/c</text>
  <path class="edge" d="M125 272L425 272"/>
  <path class="head" d="M125 272L133.2 268.3L133.2 275.7Z"/>
  <path class="head" d="M425 272L416.8 275.7L416.8 268.3Z"/>
  <text class="t2" x="275" y="292" text-anchor="middle">wavelength λ</text>
</svg>
<figcaption>A snapshot of a linearly polarised plane wave. E, B and the direction of travel form a right-handed set, and E and B peak together. The arrows show field values at points on the axis; the field is the same everywhere on each transverse plane, so nothing is moving up and down.</figcaption>
</figure>

**Worked example: sunlight.** If 1361 W/m² were a single plane wave, $E_0=\sqrt{2Z_0S}=1.0$ kV/m and $B_0=E_0/c=3.4$ µT, about a tenth of the Earth's field.

> **In phase, not taking turns.** A common description has the electric field "turning into" the magnetic one and back, as if the energy sloshed between them. In a travelling wave both are largest at the same place and time. The equations link the *space* variation of one to the *time* variation of the other, and in a travelling wave these peak together. In a standing wave, by contrast, $\mathbf{E}$ and $\mathbf{B}$ really are a quarter cycle apart.
{: .warning }

## Polarisation

A plane wave has two independent transverse components with the same frequency. Their relative amplitude and phase decide the path traced by the tip of $\mathbf{E}$:

$$
\mathbf{E} = E_0\,\mathrm{Re}\left[\begin{pmatrix}\cos\psi\\ \sin\psi\,e^{i\delta}\end{pmatrix}e^{i(kz-\omega t)}\right]
$$

The column is the **Jones vector**. In phase or opposite ($\delta=0$ or $180^\circ$) gives a line. Equal amplitudes a quarter cycle apart ($\psi=45^\circ$, $\delta=\pm90^\circ$) give a circle. Anything else is an ellipse.

{% include lab.html id="polarization" title="Two components, one polarisation" caption="Start from circular light and move the phase to zero: the helix flattens into a plane. With circular light the analyser angle makes no difference; with linear light the transmission follows Malus's law and reaches zero at 90 degrees to the polarisation. At a fixed plane, the tip of E moves around the curve on the right." %}

**Handedness.** With $\delta=+90^\circ$ the field turns counterclockwise as seen by someone facing the source. Optics texts traditionally call this *left* circular, while the IEEE convention for antennas calls it *right*-hand. Both agree that it has positive helicity: its photons carry spin $+\hbar$ along the direction of travel. State the convention whenever it matters.

Three operations cover most of practice:

- **Polariser.** Transmits the component along its axis. For linear light at angle $\theta$ to it, $I=I_0\cos^2\theta$ (Malus). Unpolarised light, whose phase $\delta$ fluctuates randomly, loses half.
- **Quarter-wave plate.** A birefringent slab that shifts $\delta$ by $90^\circ$, turning linear light at $45^\circ$ into circular light and back.
- **Three-polariser test.** Crossed polarisers block everything. Insert a third at $45^\circ$ between them and $\cos^2 45^\circ\times\cos^2 45^\circ=\tfrac14$ of the light leaving the first gets through. A polariser projects onto its axis; it does not just remove light.

## Waves in transparent matter

In a uniform linear medium replace $\varepsilon_0\mu_0$ by $\varepsilon\mu$. The speed becomes $c/n$ and the impedance $Z=\sqrt{\mu/\varepsilon}$, with refractive index

$$
n = \sqrt{\varepsilon_r\mu_r}\approx\sqrt{\varepsilon_r}
$$

The frequency is unchanged and the wavelength shrinks by $n$. The permittivity must be taken at the frequency of the wave. Water has $\varepsilon_r=78$ for static fields but $n=1.33$ for light, since its molecules cannot turn at $5\times10^{14}$ Hz.

### Why the index depends on frequency

Model each bound electron as a damped oscillator with natural frequency $\omega_0$ driven by the wave. With $N$ of them per unit volume (the Lorentz model),

$$
\varepsilon_r(\omega) = 1+\frac{\omega_p^2}{\omega_0^2-\omega^2-i\gamma\omega},
\qquad
\omega_p^2 = \frac{Ne^2}{\varepsilon_0m}
$$

The square root is complex, $n+i\kappa$. The real part sets the wavelength, and the imaginary part gives absorption, with intensity falling as $e^{-2\kappa\omega z/c}$.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 320" role="img" aria-label="Refractive index and absorption against frequency for a single resonance: index rises slowly, spikes, plunges through the absorption band, and approaches one from below.">
  <path class="grid" d="M50.0 30V265M178.0 30V265M306.0 30V265M434.0 30V265M562.0 30V265M690.0 30V265M50 265.0H690M50 167.1H690M50 69.2H690"/>
  <path class="axis" d="M50 30V265H690"/>
  <text class="t2" x="50" y="282" text-anchor="middle">0</text>
  <text class="t2" x="178" y="282" text-anchor="middle">0.5</text>
  <text class="t2" x="306" y="282" text-anchor="middle">1</text>
  <text class="t2" x="434" y="282" text-anchor="middle">1.5</text>
  <text class="t2" x="562" y="282" text-anchor="middle">2</text>
  <text class="t2" x="690" y="282" text-anchor="middle">2.5</text>
  <text class="t2" x="43" y="269" text-anchor="end">0</text>
  <text class="t2" x="43" y="171.1" text-anchor="end">1</text>
  <text class="t2" x="43" y="73.2" text-anchor="end">2</text>
  <text class="t2" x="370" y="301" text-anchor="middle">frequency ω / ω₀</text>
  <rect class="w2" x="288.1" y="30.0" width="48.6" height="235.0"/>
  <path class="edge dash" d="M50 167.1L690 167.1"/>
  <path class="s1" d="M50 151.2L111.2 150.3L138.3 149.3L161.8 147.8L182.4 146L200.9 143.8L216.6 141.1L230.1 138L240.8 134.7L250.8 130.6L259.3 126.1L267.1 120.7L272.8 115.6L278.5 109.4L284.2 101.8L293.5 87.5L295.6 85.1L297.7 84L299.2 84.5L299.9 85.2L301.3 87.9L304.1 98.8L306.3 111.9L314.1 169.8L317 185.7L319.8 197.8L323.4 208.8L327.6 217.6L329.8 220.6L332.6 223.5L334.8 225L337.6 226.2L339.7 226.4L341.9 226.1L346.2 224L349.7 220.9L359.7 210.7L365.4 205.7L373.2 200.2L381.7 195.5L391.7 191.4L402.4 188.1L415.2 185L429.4 182.4L447.2 180L468.6 177.8L492.8 176L521.3 174.5L592.5 172.1L690 170.4"/>
  <path class="s2" d="M50 265L161.8 264.1L217.3 262.6L235.8 261.3L250 259.4L260.7 256.9L269.3 253.5L276.4 248.8L282.1 242.7L286.4 235.8L290.6 225.5L294.2 212.9L297 199.4L306.3 143.4L308.4 136L309.1 134.6L310.6 133.2L311.3 133.2L312.7 134.4L315.5 140.3L328.4 182.2L334 199.6L341.9 221L347.6 234L352.6 242.5L357.5 248.3L363.9 253L371.1 256.2L381.7 259.1L395.3 261L413.8 262.4L438.7 263.4L519.1 264.5L690 264.9"/>
  <text x="70.48" y="140.646">refractive index n</text>
  <text x="367.44" y="123.021">absorption κ</text>
  <path class="edge" d="M364.9 127.9L339.3 152.4"/>
  <text class="t2" x="157.52" y="93.6458" text-anchor="middle">normal dispersion: blue bends more</text>
  <text class="t2" x="536.4" y="159.25" text-anchor="middle">n = 1: vacuum</text>
  <text class="t2" x="549.2" y="198.417" text-anchor="middle">above resonance n &lt; 1, crests outrun c</text>
</svg>
<figcaption>Computed from the Lorentz model with ω<sub>p</sub>² = 0.35 ω₀² and γ = 0.09 ω₀. Glass has its resonances in the ultraviolet, so visible light sits on the slowly rising part at the left. In the shaded band the index falls with frequency and the wave is absorbed.</figcaption>
</figure>

Where $n<1$ the crests move faster than $c$. No signal does. A pulse travels at the **group velocity** $d\omega/dk$ where dispersion is gentle, and the front of any signal travels at exactly $c$ in every medium. The mechanical analogue is worked through in [oscillations and waves](../classical-mechanics/waves.html#dispersion-phase-velocity-and-group-velocity).

### Plasmas

Free electrons are the case $\omega_0=0$. Without collisions $\varepsilon_r=1-\omega_p^2/\omega^2$ and

$$
\omega^2 = \omega_p^2+c^2k^2
$$

Below $\omega_p$ there is no propagating solution and the wave is reflected. The daytime ionosphere, with roughly $10^{12}$ electrons per cubic metre, has $f_p\approx9$ MHz. Short-wave radio below this bounces back to Earth, and waves at a slant bounce at several times this frequency; FM and satellite signals pass through. The same effect makes metals shiny. Their plasma frequencies are in the ultraviolet, so visible light is reflected.

## Waves in conductors: skin depth

In a good conductor ($\sigma\gg\varepsilon\omega$) the field drives a current that dissipates it. The wave equation becomes a diffusion equation, and the amplitude falls as $e^{-z/\delta}$ with

$$
\delta = \sqrt{\frac{2}{\omega\mu\sigma}}
$$

<figure class="fig fig--wide">
<svg viewBox="0 0 720 380" role="img" aria-label="Skin depth against frequency from 10 hertz to 10 gigahertz on log axes for seawater, copper, aluminium and iron. All lines fall by one decade for two decades of frequency.">
  <path class="grid" d="M70.0 30V320M207.8 30V320M345.6 30V320M483.3 30V320M621.1 30V320M70 303.2H690M70 270.9H690M70 238.7H690M70 206.5H690M70 174.3H690M70 142.0H690M70 109.8H690M70 77.6H690M70 45.4H690"/>
  <path class="axis" d="M70 30V320H690"/>
  <text class="t2" x="70" y="337" text-anchor="middle">10 Hz</text>
  <text class="t2" x="207.8" y="337" text-anchor="middle">1 kHz</text>
  <text class="t2" x="345.6" y="337" text-anchor="middle">100 kHz</text>
  <text class="t2" x="483.3" y="337" text-anchor="middle">10 MHz</text>
  <text class="t2" x="621.1" y="337" text-anchor="middle">1 GHz</text>
  <text class="t2" x="63" y="307.2" text-anchor="end">1 µm</text>
  <text class="t2" x="63" y="274.9" text-anchor="end">10 µm</text>
  <text class="t2" x="63" y="242.7" text-anchor="end">0.1 mm</text>
  <text class="t2" x="63" y="210.5" text-anchor="end">1 mm</text>
  <text class="t2" x="63" y="178.3" text-anchor="end">1 cm</text>
  <text class="t2" x="63" y="146" text-anchor="end">10 cm</text>
  <text class="t2" x="63" y="113.8" text-anchor="end">1 m</text>
  <text class="t2" x="63" y="81.6" text-anchor="end">10 m</text>
  <text class="t2" x="63" y="49.4" text-anchor="end">100 m</text>
  <text class="t2" x="380" y="356" text-anchor="middle">frequency</text>
  <text class="t2" x="70" y="21">skin depth δ</text>
  <path class="s1" d="M70 48.6L552.2 161.3"/>
  <path class="s2" d="M70 163.9L690 308.9"/>
  <path class="s4" d="M70 160.4L690 305.4"/>
  <path class="s3" d="M70 188.7L414.4 269.3"/>
  <text x="309.535" y="95.4099">seawater, 4 S/m</text>
  <text x="447.313" y="228.733">aluminium</text>
  <text x="435.182" y="272.404">copper</text>
  <text x="84.0616" y="232.13">iron, μᵣ = 200</text>
  <circle class="f2" cx="118.2" cy="175.2" r="4.5"/>
  <circle class="f2" cx="621.1" cy="292.8" r="4.5"/>
  <text class="t2" x="124.151" y="153.209">copper at 50 Hz: 9.3 mm</text>
  <text class="t2" x="617.111" y="312.837" text-anchor="end">copper at 1 GHz: 2.1 µm</text>
</svg>
<figcaption>From δ = (2/ωμσ)<sup>1/2</sup> with constant σ and μ. Seawater is cut at 100 MHz, beyond which displacement current starts to matter and the formula loses accuracy; iron is cut at 1 MHz, since its permeability falls at high frequency.</figcaption>
</figure>

One skin depth reduces the amplitude to 37% and the power to 14%; five leave 0.7% of the amplitude.

- **Mains cables.** At 50 Hz $\delta=9.3$ mm in copper, so conductors much thicker than 2 cm waste metal in the middle.
- **Radio.** At 1 GHz the current runs in the outer 2 µm. Resistance is set by surface area and roughness, and silver plating pays.
- **Submarines.** At 10 kHz sea water has $\delta=2.5$ m, so very-low-frequency signals reach a few tens of metres down. At 1 MHz it is 25 cm.
- **Shielding.** Foil a few micrometres thick stops gigahertz waves. It does almost nothing to a 50 Hz magnetic field, which needs thick high-permeability metal.

Inside the conductor $\mathbf{B}$ lags $\mathbf{E}$ by $45^\circ$ and the energy is almost all magnetic. The surface impedance $(1-i)/\sigma\delta$ (for $e^{-i\omega t}$) is tiny compared with 377 Ω, and the mismatch is why metals reflect. Copper at 10 GHz absorbs only about 0.03% of a wave arriving head-on.

## Reflection and refraction {#reflection}

At a boundary the tangential components of $\mathbf{E}$ and $\mathbf{H}$ must match at every point and every instant. Matching the *phases* gives the angles: reflection is symmetric, and $n_1\sin\theta_1=n_2\sin\theta_2$ (Snell). Matching the *amplitudes* gives how much goes each way. At normal incidence, for non-magnetic media,

$$
r = \frac{n_1-n_2}{n_1+n_2},
\qquad
R = r^2,
\qquad
T = 1-R
$$

Air to glass with $n=1.5$ gives $R=4\%$ per surface. The negative $r$ means that $\mathbf{E}$ flips sign on reflection from a denser medium, as a wave on a string does at a heavier string.

At other angles the two polarisations differ. With **s** meaning $\mathbf{E}$ perpendicular to the plane of incidence and **p** meaning parallel to it, the Fresnel coefficients are

$$
r_s = \frac{n_1\cos\theta_1-n_2\cos\theta_2}{n_1\cos\theta_1+n_2\cos\theta_2},
\qquad
r_p = \frac{n_2\cos\theta_1-n_1\cos\theta_2}{n_2\cos\theta_1+n_1\cos\theta_2}
$$

<figure class="fig fig--wide">
<svg viewBox="0 0 720 320" role="img" aria-label="Reflectance against angle of incidence for s and p polarisation. Air to glass: p falls to zero at 56.3 degrees. Glass to air: both reach one at the critical angle of 41.8 degrees.">
  <path class="grid" d="M50.0 40V260M146.7 40V260M243.3 40V260M340.0 40V260M50 260.0H340M50 150.0H340M50 40.0H340"/>
  <path class="axis" d="M50 40V260H340"/>
  <text class="t2" x="50" y="277" text-anchor="middle">0</text>
  <text class="t2" x="146.7" y="277" text-anchor="middle">30</text>
  <text class="t2" x="243.3" y="277" text-anchor="middle">60</text>
  <text class="t2" x="340" y="277" text-anchor="middle">90</text>
  <text class="t2" x="43" y="264" text-anchor="end">0</text>
  <text class="t2" x="43" y="154" text-anchor="end">0.5</text>
  <text class="t2" x="43" y="44" text-anchor="end">1</text>
  <text class="t2" x="195" y="296" text-anchor="middle">angle of incidence (degrees)</text>
  <text class="th" x="195" y="24" text-anchor="middle">air to glass (n = 1.5)</text>
  <path class="s1" d="M50 251.2L89.5 250.6L107.8 250L124.9 249L140.5 247.9L155 246.4L168.4 244.7L180.6 242.7L192 240.4L202.4 237.9L212.3 235L221.4 231.7L230.1 228.1L238.2 224L246 219.6L253.3 214.6L260.5 209L267.2 202.9L273.8 196.1L280 188.7L286 180.7L291.8 171.9L297.4 162.4L302.6 152.4L307.9 141.3L312.9 129.5L317.7 116.9L322.4 103.5L327 88.9L331.5 73.5L335.7 57.5L340 40.1"/>
  <path class="s2" d="M50 251.2L84.2 251.6L118.1 252.8L151.7 254.8L210.7 259.3L223.7 259.9L234.5 260L241.9 259.7L248.7 259.1L254.9 258.2L260.7 256.8L265.9 255.2L270.9 253.1L275.6 250.7L280 247.7L285.4 243.2L290.6 237.7L295.5 231.4L300.1 223.9L304.4 215.7L308.4 206.3L312.3 195.7L316 183.9L319.5 170.9L322.8 156.8L325.8 141.7L328.9 124.3L331.8 105.9L334.7 85.1L340 40.3"/>
  <text class="ti" x="243.333" y="202.8" text-anchor="end">s</text>
  <text class="ti" x="304.556" y="238">p</text>
  <circle class="f2" cx="231.4" cy="260.0" r="4.5"/>
  <text class="t2" x="191.778" y="194" text-anchor="end">Brewster 56.3°</text>
  <path class="edge" d="M193.4 196.2L227.2 253.4"/>
  <text class="t2" x="62.8889" y="234.7">4%</text>
  <path class="grid" d="M415.0 40V260M511.7 40V260M608.3 40V260M705.0 40V260M415 260.0H705M415 150.0H705M415 40.0H705"/>
  <path class="axis" d="M415 40V260H705"/>
  <text class="t2" x="415" y="277" text-anchor="middle">0</text>
  <text class="t2" x="511.7" y="277" text-anchor="middle">30</text>
  <text class="t2" x="608.3" y="277" text-anchor="middle">60</text>
  <text class="t2" x="705" y="277" text-anchor="middle">90</text>
  <text class="t2" x="408" y="264" text-anchor="end">0</text>
  <text class="t2" x="408" y="154" text-anchor="end">0.5</text>
  <text class="t2" x="408" y="44" text-anchor="end">1</text>
  <text class="t2" x="560" y="296" text-anchor="middle">angle of incidence (degrees)</text>
  <text class="th" x="560" y="24" text-anchor="middle">glass to air</text>
  <path class="s1" d="M415 251.2L439.6 250.7L461.2 249.3L470.5 248.3L479 247.1L486.8 245.6L493.7 243.9L499.9 242L505.5 239.8L510.6 237.3L515.2 234.5L519.5 231.3L523.1 227.9L526.6 223.9L529.7 219.5L532.6 214.4L535.1 209L537.4 202.8L539.4 196.4L541.1 189.3L542.7 181.6L544 173.2L545.4 162.5L547.3 140.3L548.7 113L549.4 81.4L549.8 40L705 40"/>
  <path class="s2" d="M415 251.2L439.8 251.7L463.7 253.1L484.8 255.3L515 259.4L522.9 260L528.4 259.7L532.6 258.4L534.4 257.4L536.1 256.1L538.8 252.8L540.5 249.5L541.9 245.9L543.3 241L544.4 235.1L545.4 228.6L546.3 219.6L547.7 199.4L548.7 172.4L549.2 140.9L549.8 40L705 40"/>
  <text class="ti" x="521.333" y="183" text-anchor="end">s</text>
  <text class="ti" x="531" y="252.6" text-anchor="end">p</text>
  <text class="t2" x="627.667" y="150" text-anchor="middle">total internal</text>
  <text class="t2" x="627.667" y="167.6" text-anchor="middle">reflection</text>
  <path class="edge dash" d="M549.7 260L549.7 40"/>
  <text class="t2" x="555.167" y="246.8">critical 41.8°</text>
</svg>
<figcaption>Left: at Brewster’s angle the p-polarised reflection vanishes, which is why polarised sunglasses cut glare from water and roads. Right: beyond the critical angle everything is reflected.</figcaption>
</figure>

- **Brewster's angle**, $\tan\theta_B=n_2/n_1$. The refracted and would-be reflected rays are perpendicular, so the dipoles driven in the glass would have to radiate along their own axis, which dipoles cannot do. The reflected light is purely s-polarised.
- **Total internal reflection**, for $\sin\theta_1>n_2/n_1$. The field beyond the surface does not vanish but decays over about a wavelength and carries no average power across. Bring a second piece of glass into this **evanescent** region and light leaks through, the optical counterpart of quantum tunnelling. Optical fibre depends on total internal reflection.

Thin films, interference and imaging are covered in [optics](optics.html).

## Transmission lines

When a cable is not short compared with the wavelength, voltage and current vary along it. A length $dx$ has inductance $L'dx$ in series and capacitance $C'dx$ across it, which gives the telegrapher's equations:

$$
\frac{\partial V}{\partial x} = -L'\frac{\partial I}{\partial t},
\qquad
\frac{\partial I}{\partial x} = -C'\frac{\partial V}{\partial t}
$$

These are the wave equation again, with

$$
v = \frac{1}{\sqrt{L'C'}},
\qquad
Z_0 = \sqrt{\frac{L'}{C'}}
$$

The **characteristic impedance** $Z_0$ (here a property of the line, not of free space) is the ratio of voltage to current in a wave travelling one way. It is not a resistance: a lossless 50 Ω cable dissipates nothing. For a coaxial line

$$
Z_0 = \frac{1}{2\pi}\sqrt{\frac{\mu}{\varepsilon}}\,\ln\frac{b}{a}
$$

With polyethylene ($\varepsilon_r=2.25$) and $b/a=3.6$ this gives 52 Ω, and signals travel at $c/1.5$, or 20 cm per nanosecond.

A load $Z_L$ demands its own ratio of voltage to current. If that differs from $Z_0$, a reflected wave must make up the difference:

$$
\Gamma = \frac{Z_L-Z_0}{Z_L+Z_0}
$$

{% include lab.html id="line-reflection" title="Reflection at the end of a cable" caption="A short circuit returns the voltage pulse upside down, an open circuit returns it upright and doubles it at the end, and 50 ohms absorbs it completely. Switch to the sine drive to see the reflected wave turn into a standing-wave pattern (dashed envelope). The current reflects with the opposite sign to the voltage." %}

This is the same formula as reflection from glass, with $Z\propto1/n$. Matching impedances is one idea with many names: terminating resistors on data buses, antireflection coatings, gel for ultrasound. A rule of thumb for digital design is to treat a trace as a transmission line once its round-trip delay is comparable to the signal's rise time. For a 1 ns edge on a circuit board, at about 15 cm/ns, that means traces longer than about 7 cm.

## Waveguides

A hollow metal pipe also carries waves, without a second conductor, but only above a **cutoff frequency**. The tangential $\mathbf{E}$ must vanish at the walls, so a whole number of half-waves must fit across the pipe. In a rectangular guide of width $a$ and height $b$:

$$
f_{mn} = \frac{c}{2}\sqrt{\left(\frac{m}{a}\right)^2+\left(\frac{n}{b}\right)^2},
\qquad
\omega^2 = \omega_{mn}^2+c^2\beta^2
$$

where $\beta$ is the wavenumber along the guide. The dispersion relation is the same as that of a plasma, and of a relativistic particle with mass. In each case some frequency is used up before anything propagates.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 330" role="img" aria-label="Left: frequency against propagation constant for a WR-90 waveguide, with the first mode starting at 6.56 gigahertz and the next at 13.1, both approaching the light line. Right: the electric field of the first mode in the cross-section, strongest at the centre and zero at the side walls.">
  <path class="grid" d="M50.0 30V270M130.0 30V270M210.0 30V270M290.0 30V270M370.0 30V270M50 270.0H370M50 210.0H370M50 150.0H370M50 90.0H370M50 30.0H370"/>
  <path class="axis" d="M50 30V270H370"/>
  <text class="t2" x="50" y="287" text-anchor="middle">0</text>
  <text class="t2" x="130" y="287" text-anchor="middle">100</text>
  <text class="t2" x="210" y="287" text-anchor="middle">200</text>
  <text class="t2" x="290" y="287" text-anchor="middle">300</text>
  <text class="t2" x="370" y="287" text-anchor="middle">400</text>
  <text class="t2" x="43" y="274" text-anchor="end">0</text>
  <text class="t2" x="43" y="214" text-anchor="end">5</text>
  <text class="t2" x="43" y="154" text-anchor="end">10</text>
  <text class="t2" x="43" y="94" text-anchor="end">15</text>
  <text class="t2" x="43" y="34" text-anchor="end">20</text>
  <text class="t2" x="210" y="306" text-anchor="middle">propagation constant β (rad/m)</text>
  <text class="t2" x="50" y="21">frequency (GHz)</text>
  <rect class="w3" x="50.0" y="121.2" width="320.0" height="50.4"/>
  <path class="edge dash" d="M50 270L370 41"/>
  <path class="s1" d="M50 191.3L62.9 190.8L75.7 189.2L88.6 186.6L101.5 183.1L115.9 178.3L130.4 172.5L146.5 165.3L162.6 157.4L180.3 148L201.2 136.2L246.2 109L302.5 72.9L370 27.8"/>
  <path class="s2" d="M50 112.6L62.9 112.4L77.3 111.4L90.2 110L104.7 107.8L119.1 105L133.6 101.6L162.6 93.2L193.1 82.2L226.9 68L262.3 51.3L302.5 30.4"/>
  <text x="56.4" y="208.8">TE₁₀: 6.56</text>
  <text x="56.4" y="75.6">TE₂₀: 13.1</text>
  <text x="250" y="150">X band</text>
  <text class="t2" x="366" y="103.2" text-anchor="end">light line</text>
  <rect class="box" x="424.0" y="74.0" width="272.0" height="127.6"/>
  <rect class="w1" x="430.0" y="80.0" width="260.0" height="115.6"/>
  <path class="s2" d="M451.7 151.5L451.7 130.3"/>
  <path class="f2" d="M451.7 124L455.3 132.2L448 132.2Z"/>
  <path class="s2" d="M473.3 164.4L473.3 117.5"/>
  <path class="f2" d="M473.3 111.2L477 119.4L469.7 119.4Z"/>
  <path class="s2" d="M495 175.4L495 106.5"/>
  <path class="f2" d="M495 100.2L498.7 108.4L491.3 108.4Z"/>
  <path class="s2" d="M516.7 183.8L516.7 98"/>
  <path class="f2" d="M516.7 91.7L520.3 100L513 100Z"/>
  <path class="s2" d="M538.3 189.1L538.3 92.7"/>
  <path class="f2" d="M538.3 86.4L542 94.7L534.7 94.7Z"/>
  <path class="s2" d="M560 190.9L560 90.9"/>
  <path class="f2" d="M560 84.6L563.7 92.8L556.3 92.8Z"/>
  <path class="s2" d="M581.7 189.1L581.7 92.7"/>
  <path class="f2" d="M581.7 86.4L585.3 94.7L578 94.7Z"/>
  <path class="s2" d="M603.3 183.8L603.3 98"/>
  <path class="f2" d="M603.3 91.7L607 100L599.7 100Z"/>
  <path class="s2" d="M625 175.4L625 106.5"/>
  <path class="f2" d="M625 100.2L628.7 108.4L621.3 108.4Z"/>
  <path class="s2" d="M646.7 164.4L646.7 117.5"/>
  <path class="f2" d="M646.7 111.2L650.3 119.4L643 119.4Z"/>
  <path class="s2" d="M668.3 151.5L668.3 130.3"/>
  <path class="f2" d="M668.3 124L672 132.2L664.7 132.2Z"/>
  <text class="th" x="560" y="62" text-anchor="middle">TE₁₀ electric field</text>
  <path class="edge" d="M560 221.6L436.3 221.6"/>
  <path class="head" d="M430 221.6L438.2 217.9L438.2 225.2Z"/>
  <path class="edge" d="M560 221.6L683.7 221.6"/>
  <path class="head" d="M690 221.6L681.8 225.2L681.8 217.9Z"/>
  <text class="t2" x="560" y="241.556" text-anchor="middle">a = 22.86 mm</text>
  <text class="t2" x="560" y="265.556" text-anchor="middle">arrow length shows strength</text>
</svg>
<figcaption>Below 6.56 GHz no wave propagates in this pipe. The usable X band (shaded) sits above the first cutoff and below the second, so exactly one mode travels. The slope of a curve is the group velocity, always below that of the light line.</figcaption>
</figure>

**Worked example: WR-90 at 10 GHz.** With $a=22.86$ mm, $f_{10}=c/2a=6.56$ GHz. The guide wavelength is

$$
\lambda_g = \frac{\lambda}{\sqrt{1-(f_{10}/f)^2}} = \frac{30.0\ \text{mm}}{0.755} = 39.7\ \text{mm}
$$

The phase velocity is $1.32c$ and the group velocity $0.755c$, and their product is $c^2$. One way to see this is as a plane wave zigzagging between the side walls: its energy advances only as fast as the forward part of its motion. Below cutoff the field decays instead. At 5 GHz it falls by 770 dB per metre, so a short metal tube blocks lower frequencies while leaving an open hole. The mesh in a microwave oven door works the same way: its holes are far below cutoff at 2.45 GHz but far above it for light.

Modes are labelled TE (no $\mathbf{E}$ along the guide) or TM (no $\mathbf{B}$ along it). A TEM wave, with neither, needs two separate conductors, which is why a coaxial cable works down to zero frequency and a pipe does not.

## See also

- [Electrostatics and magnetostatics](statics.html): the time-independent limit, materials and boundary conditions.
- [Radiation and relativity](radiation.html): where these waves come from.
- [Optics](optics.html): interference, diffraction and imaging.
- [Oscillations and waves](../classical-mechanics/waves.html): the same wave equation in strings and lattices.
