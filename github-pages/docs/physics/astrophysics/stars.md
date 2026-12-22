---
layout: docs
title: "Astrophysics: Stellar Structure & Evolution"
description: "Why stars are stable, what sets their brightness and lifetime, and how they evolve, build the elements and explode."
permalink: /docs/physics/astrophysics/stars.html
---

A star is a ball of gas in a slow argument with its own gravity. It leaks energy from its surface, and must replace it by fusion or by shrinking. From that single fact, plus the behaviour of gas and light, this page derives how bright a star of given mass must be, how long it lasts, and why the massive ones end in collapse. The measurements behind it are on the [astrophysics overview](index.html).

## Hydrostatic equilibrium

At each radius the pressure gradient carries the weight of the gas above. With $m(r)$ the mass inside radius $r$,

$$
\frac{dP}{dr} = -\frac{G\,m(r)\,\rho}{r^2}, \qquad \frac{dm}{dr} = 4\pi r^2 \rho .
$$

The balance is extremely good. If pressure vanished, the Sun would collapse on its free-fall time $\sqrt{R^3/GM} \approx 27$ minutes. It has held its size for 4.6 billion years.

Dimensional analysis already gives useful numbers. Replace derivatives by ratios: $P_c \sim GM^2/R^4$ and, for an ideal gas of mean molecular weight $\mu$,

$$
k_B T_c \sim \frac{G M \mu m_p}{R} .
$$

For the Sun, with $\mu \approx 0.6$, this is of order $10^7$ K, hot enough for fusion. The interior is hot because it must support the weight, whether or not anything is burning.

<figure class="fig">
<svg viewBox="0 0 720 340" role="img" aria-label="Temperature, density and enclosed mass against radius for an n = 3 polytrope">
  <path class="grid" d="M64.0 18V292"/>
  <text class="t2" x="64" y="310" text-anchor="middle">0</text>
  <path class="grid" d="M192.0 18V292"/>
  <text class="t2" x="192" y="310" text-anchor="middle">0.2</text>
  <path class="grid" d="M320.0 18V292"/>
  <text class="t2" x="320" y="310" text-anchor="middle">0.4</text>
  <path class="grid" d="M448.0 18V292"/>
  <text class="t2" x="448" y="310" text-anchor="middle">0.6</text>
  <path class="grid" d="M576.0 18V292"/>
  <text class="t2" x="576" y="310" text-anchor="middle">0.8</text>
  <path class="grid" d="M704.0 18V292"/>
  <text class="t2" x="704" y="310" text-anchor="middle">1</text>
  <path class="grid" d="M64 292.0H704"/>
  <text class="t2" x="56" y="296" text-anchor="end">0</text>
  <path class="grid" d="M64 231.9H704"/>
  <text class="t2" x="56" y="236" text-anchor="end">0.25</text>
  <path class="grid" d="M64 171.8H704"/>
  <text class="t2" x="56" y="176" text-anchor="end">0.5</text>
  <path class="grid" d="M64 111.7H704"/>
  <text class="t2" x="56" y="116" text-anchor="end">0.75</text>
  <path class="grid" d="M64 51.6H704"/>
  <text class="t2" x="56" y="56" text-anchor="end">1</text>
  <path class="axis" d="M64 18V292H704"/>
  <text x="384" y="332" text-anchor="middle">radius r / R</text>
  <text transform="translate(16 155) rotate(-90)" text-anchor="middle">fraction of maximum</text>
  <path class="s2" d="M64.0 51.6L68.1 51.7L72.2 52.0L76.2 52.3L80.1 52.9L84.1 53.5L88.1 54.3L92.0 55.3L95.9 56.3L99.8 57.5L103.6 58.8L107.4 60.1L111.2 61.6L114.9 63.2L118.7 64.9L122.3 66.6L125.9 68.4L129.5 70.2L133.0 72.1L136.6 74.1L140.1 76.1L143.6 78.2L147.1 80.3L150.5 82.4L153.9 84.6L157.4 86.9L160.7 89.1L164.0 91.3L167.4 93.6L170.7 95.9L174.1 98.2L177.4 100.5L180.7 102.9L184.1 105.3L187.4 107.7L190.7 110.0L193.9 112.3L197.2 114.7L200.4 117.0L203.7 119.4L206.9 121.8L210.2 124.1L213.4 126.5L216.6 128.8L220.0 131.2L223.3 133.6L226.7 136.0L230.0 138.3L233.3 140.7L236.7 143.0L240.0 145.4L243.4 147.7L246.7 150.0L250.1 152.2L253.4 154.5L256.7 156.7L260.1 158.9L263.5 161.2L266.9 163.4L270.4 165.6L273.8 167.8L277.2 169.9L280.7 172.0L284.1 174.1L287.5 176.2L291.1 178.3L294.6 180.4L298.1 182.4L301.6 184.4L305.2 186.4L308.7 188.4L312.2 190.3L315.8 192.2L319.4 194.1L323.0 196.0L326.6 197.9L330.2 199.7L333.8 201.5L337.5 203.3L341.1 205.0L344.7 206.8L348.4 208.5L352.1 210.2L355.8 211.9L359.5 213.5L363.3 215.2L367.0 216.8L370.7 218.3L374.4 219.9L378.1 221.4L381.9 222.9L385.7 224.4L389.5 225.9L393.3 227.3L397.1 228.8L400.9 230.2L404.7 231.5L408.5 232.9L412.3 234.2L416.2 235.5L420.0 236.8L423.8 238.1L427.6 239.3L431.5 240.5L435.4 241.8L439.3 243.0L443.2 244.1L447.1 245.3L451.0 246.4L454.8 247.6L458.7 248.7L462.6 249.7L466.5 250.8L470.4 251.8L474.3 252.9L478.2 253.9L482.1 254.9L486.0 255.8L489.9 256.8L493.8 257.7L497.7 258.7L501.6 259.6L505.6 260.5L509.6 261.4L513.6 262.3L517.6 263.2L521.6 264.0L525.6 264.9L529.5 265.7L533.5 266.5L537.5 267.3L541.5 268.1L545.5 268.9L549.5 269.6L553.5 270.4L557.5 271.1L561.5 271.9L565.5 272.6L569.4 273.3L573.4 274.0L577.4 274.7L581.4 275.3L585.4 276.0L589.4 276.7L593.4 277.3L597.4 277.9L601.4 278.6L605.4 279.2L609.4 279.8L613.3 280.4L617.3 281.0L621.3 281.6L625.3 282.1L629.3 282.7L633.3 283.3L637.3 283.8L641.3 284.4L645.3 284.9L649.3 285.4L653.2 285.9L657.2 286.5L661.2 287.0L665.2 287.5L669.2 288.0L673.2 288.4L677.2 288.9L681.2 289.4L685.2 289.9L689.2 290.3L693.1 290.8L697.1 291.2L701.1 291.7"/>
  <path class="s1" d="M64.0 51.6L68.1 51.9L72.1 52.6L76.0 53.6L79.8 55.1L83.4 56.8L86.9 58.8L90.4 61.1L93.6 63.5L96.8 66.1L99.8 68.7L102.8 71.5L105.7 74.4L108.4 77.3L111.2 80.4L113.9 83.5L116.5 86.5L119.1 89.7L121.6 92.9L124.1 96.1L126.6 99.3L129.0 102.6L131.5 105.8L133.9 109.1L136.3 112.5L138.7 115.9L141.0 119.1L143.3 122.4L145.7 125.8L148.0 129.1L150.3 132.4L152.6 135.8L154.9 139.1L157.3 142.4L159.6 145.7L161.9 149.0L164.2 152.3L166.5 155.6L169.0 158.9L171.4 162.3L173.8 165.6L176.2 168.9L178.6 172.1L181.0 175.3L183.5 178.6L186.0 181.8L188.5 185.0L191.0 188.1L193.6 191.3L196.2 194.4L198.8 197.5L201.5 200.6L204.2 203.6L206.9 206.6L209.7 209.6L212.5 212.5L215.3 215.5L218.2 218.3L221.1 221.1L224.1 223.9L227.0 226.6L230.1 229.3L233.2 231.9L236.3 234.5L239.5 237.0L242.7 239.5L246.0 241.9L249.3 244.2L252.7 246.5L256.1 248.7L259.5 250.9L263.0 253.0L266.6 255.0L270.1 256.9L273.7 258.8L277.3 260.5L281.0 262.3L284.8 263.9L288.5 265.5L292.3 267.0L296.1 268.5L299.9 269.8L303.7 271.1L307.6 272.4L311.5 273.6L315.4 274.7L319.3 275.7L323.2 276.7L327.1 277.7L331.1 278.6L335.1 279.4L339.0 280.2L343.0 281.0L347.0 281.7L351.0 282.3L355.0 283.0L359.0 283.6L363.0 284.1L367.0 284.6L371.0 285.1L375.0 285.6L378.9 286.0L382.9 286.4L386.9 286.8L390.9 287.1L394.9 287.4L398.9 287.8L402.9 288.0L407.0 288.3L411.0 288.6L415.1 288.8L419.2 289.0L423.3 289.3L427.4 289.5L431.5 289.6L435.5 289.8L439.6 290.0L443.7 290.1L447.8 290.3L451.9 290.4L456.0 290.5L460.0 290.6L464.1 290.7L468.2 290.8L472.3 290.9L476.4 291.0L480.5 291.1L484.5 291.2L488.6 291.2L492.7 291.3L496.8 291.3L500.9 291.4L505.0 291.5L509.0 291.5L513.1 291.5L517.2 291.6L521.3 291.6L525.4 291.7L529.5 291.7L533.5 291.7L537.6 291.7L541.7 291.8L545.8 291.8L549.9 291.8L554.0 291.8L558.0 291.8L562.1 291.9L566.2 291.9L570.3 291.9L574.4 291.9L578.4 291.9L582.5 291.9L586.6 291.9L590.7 291.9L594.8 291.9L598.9 292.0L602.9 292.0L607.0 292.0L611.1 292.0L615.2 292.0L619.3 292.0L623.4 292.0L627.4 292.0L631.5 292.0L635.6 292.0L639.7 292.0L643.8 292.0L647.9 292.0L651.9 292.0L656.0 292.0L660.1 292.0L664.2 292.0L668.3 292.0L672.4 292.0L676.4 292.0L680.5 292.0L684.6 292.0L688.7 292.0L692.8 292.0L696.9 292.0L700.9 292.0"/>
  <path class="s3" d="M64.0 292.0L68.1 292.0L72.2 292.0L76.2 291.9L80.3 291.8L84.4 291.6L88.4 291.3L92.4 290.9L96.4 290.4L100.4 289.7L104.4 288.9L108.3 288.0L112.2 286.9L116.1 285.6L119.9 284.2L123.6 282.7L127.3 281.0L130.9 279.2L134.4 277.3L138.0 275.2L141.4 273.1L144.7 270.9L148.1 268.6L151.3 266.2L154.6 263.7L157.7 261.2L160.9 258.6L163.9 256.0L167.0 253.3L170.0 250.6L172.9 247.9L175.9 245.0L178.8 242.3L181.7 239.4L184.5 236.5L187.4 233.6L190.3 230.6L193.1 227.7L195.9 224.8L198.6 221.9L201.4 218.9L204.2 215.9L207.0 212.9L209.8 209.9L212.6 206.9L215.3 203.8L218.1 200.8L220.9 197.8L223.7 194.8L226.5 191.8L229.3 188.8L232.0 185.8L234.8 182.8L237.6 179.9L240.4 176.9L243.2 174.0L246.0 171.1L248.8 168.2L251.7 165.3L254.6 162.4L257.5 159.5L260.4 156.7L263.3 153.9L266.3 151.0L269.3 148.3L272.2 145.5L275.2 142.8L278.3 140.1L281.3 137.4L284.4 134.8L287.4 132.2L290.6 129.6L293.8 127.1L296.9 124.6L300.2 122.1L303.4 119.6L306.7 117.2L310.0 114.8L313.3 112.5L316.7 110.2L320.0 108.0L323.5 105.8L326.9 103.6L330.3 101.6L333.8 99.5L337.4 97.5L340.9 95.5L344.5 93.6L348.1 91.7L351.8 89.9L355.4 88.2L359.1 86.5L362.8 84.8L366.5 83.2L370.2 81.7L374.0 80.2L377.8 78.7L381.6 77.3L385.4 76.0L389.2 74.7L393.1 73.4L397.0 72.2L400.9 71.1L404.8 70.0L408.7 68.9L412.6 67.9L416.5 67.0L420.4 66.1L424.4 65.2L428.4 64.4L432.4 63.6L436.4 62.8L440.4 62.1L444.4 61.4L448.4 60.8L452.3 60.1L456.3 59.6L460.3 59.0L464.3 58.5L468.3 58.0L472.3 57.6L476.3 57.1L480.3 56.7L484.3 56.3L488.3 56.0L492.2 55.6L496.2 55.3L500.2 55.0L504.3 54.7L508.4 54.5L512.5 54.2L516.6 54.0L520.6 53.8L524.7 53.6L528.8 53.4L532.9 53.2L537.0 53.1L541.1 52.9L545.1 52.8L549.2 52.7L553.3 52.6L557.4 52.5L561.5 52.4L565.6 52.3L569.6 52.2L573.7 52.2L577.8 52.1L581.9 52.0L586.0 52.0L590.0 51.9L594.1 51.9L598.2 51.9L602.3 51.8L606.4 51.8L610.5 51.8L614.5 51.8L618.6 51.7L622.7 51.7L626.8 51.7L630.9 51.7L635.0 51.7L639.0 51.7L643.1 51.7L647.2 51.7L651.3 51.7L655.4 51.7L659.5 51.7L663.5 51.7L667.6 51.7L671.7 51.7L675.8 51.7L679.9 51.6L684.0 51.6L688.0 51.6L692.1 51.6L696.2 51.6L700.3 51.6"/>
  <path class="s4" d="M64.0 292.0L68.1 292.0L72.2 291.8L76.2 291.3L80.1 290.3L83.9 288.9L87.4 287.0L90.7 284.6L93.8 282.0L96.7 279.0L99.4 275.9L101.9 272.7L104.2 269.3L106.4 265.9L108.5 262.4L110.6 258.8L112.5 255.2L114.4 251.6L116.2 247.9L118.0 244.2L119.8 240.4L121.4 236.8L123.1 233.0L124.8 229.2L126.4 225.5L127.9 221.8L129.5 218.0L131.1 214.2L132.7 210.3L134.2 206.5L135.8 202.6L137.4 198.7L139.0 194.7L140.6 190.8L142.1 186.9L143.7 183.0L145.3 179.1L146.9 175.3L148.4 171.5L150.0 167.7L151.6 163.9L153.2 160.2L154.8 156.4L156.5 152.6L158.2 148.8L159.9 145.1L161.6 141.3L163.4 137.6L165.1 134.0L167.0 130.3L168.9 126.6L170.8 122.9L172.8 119.4L174.8 115.7L176.8 112.2L179.0 108.7L181.2 105.2L183.4 101.9L185.7 98.6L188.2 95.3L190.7 92.1L193.3 88.9L196.0 85.9L198.7 83.0L201.6 80.1L204.6 77.5L207.7 74.8L211.0 72.4L214.3 70.1L217.8 68.0L221.3 66.0L224.9 64.2L228.6 62.6L232.4 61.1L236.2 59.8L240.1 58.7L244.0 57.6L248.0 56.8L252.0 56.0L256.0 55.3L260.0 54.8L264.0 54.3L268.0 53.9L272.0 53.5L275.9 53.2L280.0 53.0L284.1 52.7L288.2 52.6L292.3 52.4L296.4 52.3L300.4 52.2L304.5 52.1L308.6 52.0L312.7 51.9L316.8 51.9L320.9 51.8L324.9 51.8L329.0 51.8L333.1 51.8L337.2 51.7L341.3 51.7L345.4 51.7L349.4 51.7L353.5 51.7L357.6 51.7L361.7 51.7L365.8 51.7L369.8 51.7L373.9 51.7L378.0 51.7L382.1 51.7L386.2 51.7L390.3 51.7L394.3 51.7L398.4 51.7L402.5 51.7L406.6 51.7L410.7 51.7L414.8 51.7L418.8 51.7L422.9 51.7L427.0 51.6L431.1 51.6L435.2 51.6L439.3 51.6L443.3 51.6L447.4 51.6L451.5 51.6L455.6 51.6L459.7 51.6L463.8 51.6L467.8 51.6L471.9 51.6L476.0 51.6L480.1 51.6L484.2 51.6L488.3 51.6L492.3 51.6L496.4 51.6L500.5 51.6L504.6 51.6L508.7 51.6L512.8 51.6L516.8 51.6L520.9 51.6L525.0 51.6L529.1 51.6L533.2 51.6L537.2 51.6L541.3 51.6L545.4 51.6L549.5 51.6L553.6 51.6L557.7 51.6L561.7 51.6L565.8 51.6L569.9 51.6L574.0 51.6L578.1 51.6L582.2 51.6L586.2 51.6L590.3 51.6L594.4 51.6L598.5 51.6L602.6 51.6L606.7 51.6L610.7 51.6L614.8 51.6L618.9 51.6L623.0 51.6L627.1 51.6L631.2 51.6L635.2 51.6L639.3 51.6L643.4 51.6L647.5 51.6L651.6 51.6L655.7 51.6L659.7 51.6L663.8 51.6L667.9 51.6L672.0 51.6L676.1 51.6L680.2 51.6L684.2 51.6L688.3 51.6L692.4 51.6L696.5 51.6L700.6 51.6"/>
  <text x="362" y="197">temperature</text>
  <text x="266" y="251">density</text>
  <text x="398" y="108">enclosed mass</text>
  <text x="200" y="36">luminosity (pp chain, ε ∝ ρT⁴)</text>
</svg>
<figcaption>Structure of an <em>n</em> = 3 polytrope (pressure proportional to density to the power 4/3), Eddington's 1926 model of a star. Scaled to the Sun it predicts a centre at 12 million K and 76 g/cm³; the full solar model gives 15.7 million K and about 150 g/cm³. Half the mass lies inside 28% of the radius, and nearly all the power comes from the inner fifth.</figcaption>
</figure>

## The virial theorem and negative heat capacity

Multiply the hydrostatic equation by the enclosed volume and integrate over the star. For a non-relativistic gas the thermal energy $K$ and gravitational energy $U$ obey

$$
2K + U = 0, \qquad E = K + U = -K = \tfrac{1}{2}U .
$$

The total energy is minus the thermal energy. **When a star loses energy it gets hotter**: half the gravitational energy released by contraction is radiated and the other half heats the gas. Much of stellar evolution follows.

- **Fusion is a thermostat.** If the core burns too fast it gains energy, expands and *cools*, and the reaction slows. That is why stars do not detonate.
- **Exhausting a fuel ignites the next.** With no fusion the core keeps radiating, contracts and heats until something else burns.
- **Degeneracy switches the thermostat off.** When pressure no longer depends on temperature, heating does not cause expansion, and fusion runs away. This gives the helium flash and Type Ia supernovae.

The theorem also warns of a limit. For a relativistic gas, including one dominated by radiation, the relation becomes $K + U = 0$, so $E = 0$: the star can expand or contract at no cost. Stars near that condition are fragile, which sets the upper end of the mass range and returns as the [Chandrasekhar limit](compact-objects.html#the-chandrasekhar-limit).

### Three clocks

| Timescale | Formula | Sun | Governs |
|---|---|---|---|
| Dynamical | $\sqrt{R^3/GM}$ | 27 minutes | Pulsation, collapse |
| Thermal (Kelvin–Helmholtz) | $GM^2/RL$ | 31 million years | Contraction to the main sequence, response of the envelope |
| Nuclear | $0.007 \times 0.1\,Mc^2/L$ | 10 billion years | Main-sequence lifetime |

Because the clocks differ so much, a star passes through a series of equilibria. In the 1860s Kelvin took the second row for the age of the Sun, in conflict with geology. The missing factor of 300 was nuclear energy.

## Carrying the energy out

Photons do not stream from the core. At the Sun's mean density one travels about a centimetre or less before it is scattered or absorbed, and the energy takes of order $10^5$ years to random-walk out. A radiative flux therefore needs a temperature gradient:

$$
L(r) = -4\pi r^2\, \frac{4ac\,T^3}{3\kappa\rho}\, \frac{dT}{dr},
$$

where $a$ is the radiation constant and $\kappa$ the **opacity**, the cross-section per unit mass. Two regimes matter.

- **Electron scattering**, $\kappa \approx 0.02(1+X)\ \text{m}^2/\text{kg}$ for hydrogen mass fraction $X$. It is independent of temperature and dominates in hot, massive stars.
- **Bound–free and free–free absorption**, roughly $\kappa \propto \rho\,T^{-3.5}$ (Kramers' law). It dominates in stars like the Sun.

**Convection** takes over where radiation would need too steep a gradient. A rising blob cools adiabatically; if its surroundings cool faster with height, it stays buoyant and keeps rising. For a monatomic ideal gas the Schwarzschild criterion for instability is

$$
\frac{d\ln T}{d\ln P} > \frac{\gamma - 1}{\gamma} = 0.4 .
$$

High opacity near a cool surface makes the outer 29% of the Sun convective. Highly concentrated energy generation makes the *cores* of stars above about $1.2\,M_\odot$ convective, which mixes in fresh fuel. Stars below about $0.35\,M_\odot$ are convective throughout.

## Nuclear burning

Two protons at 15 million K have a typical thermal energy near 1 keV and face a Coulomb barrier of several hundred keV. They fuse only by [tunnelling](../quantum-mechanics/systems-and-phenomena.html#tunneling), and only from the tail of the thermal distribution. The product of the two exponentials is the narrow **Gamow peak**, near 6 keV for proton fusion in the Sun. The rate depends steeply on temperature, and more steeply for higher charge.

<figure class="fig">
<svg viewBox="0 0 720 360" role="img" aria-label="Energy generation rate against temperature for the pp chain, the CNO cycle and the triple-alpha process">
  <path class="grid" d="M193.7 18V312"/>
  <text class="t2" x="194" y="330" text-anchor="middle">10⁷</text>
  <path class="grid" d="M355.8 18V312"/>
  <text class="t2" x="356" y="330" text-anchor="middle">3.2 × 10⁷</text>
  <path class="grid" d="M517.9 18V312"/>
  <text class="t2" x="518" y="330" text-anchor="middle">10⁸</text>
  <path class="grid" d="M680.0 18V312"/>
  <text class="t2" x="680" y="330" text-anchor="middle">3.2 × 10⁸</text>
  <path class="grid" d="M64 312.0H680"/>
  <text class="t2" x="56" y="316" text-anchor="end">10⁻¹⁰</text>
  <path class="grid" d="M64 230.3H680"/>
  <text class="t2" x="56" y="234" text-anchor="end">10⁻⁵</text>
  <path class="grid" d="M64 148.7H680"/>
  <text class="t2" x="56" y="153" text-anchor="end">1</text>
  <path class="grid" d="M64 67.0H680"/>
  <text class="t2" x="56" y="71" text-anchor="end">10⁵</text>
  <path class="axis" d="M64 18V312H680"/>
  <text x="372" y="352" text-anchor="middle">temperature (K)</text>
  <text transform="translate(16 165) rotate(-90)" text-anchor="middle">energy rate (W/kg)</text>
  <path class="s1" d="M64.0 239.4L68.1 238.1L72.2 236.8L76.4 235.5L80.5 234.2L84.6 232.9L88.7 231.7L92.8 230.4L97.0 229.2L101.1 227.9L105.2 226.7L109.3 225.5L113.4 224.3L117.6 223.2L121.7 222.0L125.8 220.9L129.9 219.7L134.0 218.6L138.2 217.5L142.3 216.4L146.4 215.3L150.5 214.2L154.6 213.2L158.8 212.1L162.9 211.1L167.0 210.0L171.1 209.0L175.3 208.0L179.4 207.0L183.5 206.0L187.6 205.1L191.7 204.1L195.9 203.1L200.0 202.2L204.1 201.3L208.2 200.3L212.3 199.4L216.5 198.5L220.6 197.6L224.7 196.7L228.8 195.9L232.9 195.0L237.1 194.1L241.2 193.3L245.3 192.5L249.4 191.6L253.5 190.8L257.7 190.0L261.8 189.2L265.9 188.4L270.0 187.6L274.1 186.8L278.3 186.1L282.4 185.3L286.5 184.6L290.6 183.8L294.7 183.1L298.9 182.3L303.0 181.6L307.1 180.9L311.2 180.2L315.3 179.5L319.5 178.8L323.6 178.1L327.7 177.5L331.8 176.8L335.9 176.1L340.1 175.5L344.2 174.8L348.3 174.2L352.4 173.6L356.5 172.9L360.7 172.3L364.8 171.7L368.9 171.1L373.0 170.5L377.2 169.9L381.3 169.3L385.4 168.7L389.5 168.2L393.6 167.6L397.8 167.0L401.9 166.5L406.0 165.9L410.1 165.4L414.2 164.8L418.4 164.3"/>
  <path class="s2" d="M162.9 309.9L167.0 304.8L171.1 299.8L175.3 294.8L179.4 289.9L183.5 285.0L187.6 280.1L191.7 275.3L195.9 270.6L200.0 265.9L204.1 261.2L208.2 256.6L212.3 252.1L216.5 247.6L220.6 243.1L224.7 238.7L228.8 234.3L232.9 229.9L237.1 225.7L241.2 221.4L245.3 217.2L249.4 213.0L253.5 208.9L257.7 204.8L261.8 200.8L265.9 196.8L270.0 192.8L274.1 188.9L278.3 185.0L282.4 181.2L286.5 177.4L290.6 173.6L294.7 169.9L298.9 166.2L303.0 162.6L307.1 159.0L311.2 155.4L315.3 151.9L319.5 148.4L323.6 144.9L327.7 141.5L331.8 138.1L335.9 134.7L340.1 131.4L344.2 128.1L348.3 124.8L352.4 121.6L356.5 118.4L360.7 115.3L364.8 112.1L368.9 109.0L373.0 106.0L377.2 103.0L381.3 100.0L385.4 97.0L389.5 94.0L393.6 91.1L397.8 88.3L401.9 85.4L406.0 82.6L410.1 79.8L414.2 77.1L418.4 74.3"/>
  <path class="s3" d="M476.0 306.2L478.1 300.4L480.2 294.7L482.2 289.1L484.3 283.6L486.3 278.1L488.4 272.7L490.5 267.5L492.5 262.3L494.6 257.1L496.6 252.1L498.7 247.1L500.8 242.2L502.8 237.4L504.9 232.7L506.9 228.0L509.0 223.4L511.1 218.9L513.1 214.5L515.2 210.1L517.2 205.8L519.3 201.5L521.4 197.4L523.4 193.2L525.5 189.2L527.5 185.2L529.6 181.3L531.7 177.4L533.7 173.6L535.8 169.9L537.8 166.2L539.9 162.6L542.0 159.0L544.0 155.5L546.1 152.0L550.2 145.3L554.3 138.7L558.4 132.4L562.6 126.3L566.7 120.3L570.8 114.6L574.9 109.0L579.1 103.6L583.2 98.4L587.3 93.4L591.4 88.5L595.5 83.8L599.7 79.2L603.8 74.8L607.9 70.5L612.0 66.4L616.1 62.4L620.3 58.6L624.4 54.8L628.5 51.2L632.6 47.7L636.7 44.4L640.9 41.1L645.0 38.0L649.1 35.0L653.2 32.0L657.3 29.2L661.5 26.5L665.6 23.9L669.7 21.3L673.8 18.9"/>
  <path class="edge dash" d="M257.2 18V312"/>
  <text class="t2" x="251" y="35" text-anchor="end">Sun’s centre</text>
  <text x="427" y="170">pp chain</text>
  <text x="427" y="77">CNO cycle</text>
  <text x="569" y="143">triple alpha</text>
</svg>
<figcaption>Specific energy rates from standard analytic fits. Hydrogen curves: 100 g/cm³, 70% hydrogen, 1% carbon, nitrogen and oxygen. Triple alpha: pure helium at 10,000 g/cm³. The CNO cycle overtakes the pp chain near 18 million K.</figcaption>
</figure>

| Process | Net reaction | Rate near ignition | Where |
|---|---|---|---|
| pp chain | $4\,{}^1\text{H} \to {}^4\text{He}$ | $\propto T^4$ | Stars up to about $1.3\,M_\odot$ |
| CNO cycle | $4\,{}^1\text{H} \to {}^4\text{He}$, with C, N, O as catalysts | $\propto T^{18}$ | More massive stars |
| Triple alpha | $3\,{}^4\text{He} \to {}^{12}\text{C}$ | $\propto T^{40}$ | Helium cores above $10^8$ K |

The slow step of the pp chain is the first, $p + p \to d + e^+ + \nu_e$, because it needs a weak interaction during the brief encounter. An average proton in the Sun's core waits billions of years for it. The Sun's centre generates only about 0.002 W/kg, several hundred times less than a human body. The Sun is bright because it is large.

Hydrogen fusion converts 0.7% of the mass to energy. Helium to carbon releases a tenth of that, and everything from carbon to iron less than a fifth. Iron-group nuclei are the end of the line, because their [binding energy per nucleon](../nuclear-and-particle/nuclear.html) is the greatest.

**Neutrinos test this directly.** They leave the core in two seconds. The electron-neutrino deficit seen from the 1960s onward turned out to be flavour conversion, not a wrong Sun. In 2020 Borexino detected neutrinos from the CNO cycle, which supplies about 1% of the Sun's power. Its final flux, $6.7^{+1.2}_{-0.8}\times10^{8}\ \text{cm}^{-2}\,\text{s}^{-1}$, favours a Sun relatively rich in heavy elements.

## The main sequence from scaling

The luminosity of a star can be estimated without mentioning nuclear reactions. Insert $T \sim \mu G M m_p/k_B R$ and $\rho \sim M/R^3$ into the radiative flux equation:

$$
L \sim \frac{ac\,R\,T^4}{\kappa\rho}
\;\propto\; \frac{R}{\kappa}\,\frac{R^3}{M}\left(\frac{\mu M}{R}\right)^{4}
= \frac{\mu^4 M^3}{\kappa} .
$$

The radius cancels. A star's luminosity is set by how fast its mass lets heat leak out. Fusion adjusts to match: the star contracts until the core is hot enough to supply $L$, and the thermostat holds it there. With Kramers opacity the same steps give $L \propto \mu^{7.5} M^{5.5} R^{-0.5}$, close to $M^5$.

<figure class="fig">
<svg viewBox="0 0 720 380" role="img" aria-label="Zero-age main-sequence luminosity against mass from the MIST models compared with power laws of slope 3 and 5">
  <path class="grid" d="M84.4 18V332"/>
  <text class="t2" x="84" y="350" text-anchor="middle">0.3</text>
  <path class="grid" d="M222.7 18V332"/>
  <text class="t2" x="223" y="350" text-anchor="middle">1</text>
  <path class="grid" d="M348.9 18V332"/>
  <text class="t2" x="349" y="350" text-anchor="middle">3</text>
  <path class="grid" d="M487.1 18V332"/>
  <text class="t2" x="487" y="350" text-anchor="middle">10</text>
  <path class="grid" d="M613.3 18V332"/>
  <text class="t2" x="613" y="350" text-anchor="middle">30</text>
  <path class="grid" d="M64 320.9H704"/>
  <text class="t2" x="56" y="325" text-anchor="end">10⁻²</text>
  <path class="grid" d="M64 247.0H704"/>
  <text class="t2" x="56" y="251" text-anchor="end">1</text>
  <path class="grid" d="M64 173.2H704"/>
  <text class="t2" x="56" y="177" text-anchor="end">10²</text>
  <path class="grid" d="M64 99.3H704"/>
  <text class="t2" x="56" y="103" text-anchor="end">10⁴</text>
  <path class="grid" d="M64 25.4H704"/>
  <text class="t2" x="56" y="29" text-anchor="end">10⁶</text>
  <path class="axis" d="M64 18V332H704"/>
  <text x="384" y="372" text-anchor="middle">mass (solar masses)</text>
  <text transform="translate(16 175) rotate(-90)" text-anchor="middle">luminosity (Suns)</text>
  <path class="edge dash" d="M64.0 287.7L77.1 282.2L90.1 276.8L103.2 271.3L116.2 265.8L129.3 260.3L142.4 254.9L155.4 249.4L168.5 243.9L181.6 238.4L194.6 233.0L207.7 227.5L220.7 222.0L233.8 216.6L246.9 211.1L259.9 205.6L273.0 200.1L286.0 194.7L299.1 189.2L312.2 183.7L325.2 178.2L338.3 172.8L351.3 167.3L364.4 161.8L377.5 156.3L390.5 150.9L403.6 145.4L416.7 139.9L429.7 134.5L442.8 129.0L455.8 123.5L468.9 118.0L482.0 112.6L495.0 107.1L508.1 101.6L521.1 96.1L534.2 90.7L547.3 85.2L560.3 79.7L573.4 74.2L586.4 68.8L599.5 63.3L612.6 57.8L625.6 52.4L638.7 46.9L651.8 41.4L664.8 35.9L677.9 30.5L690.9 25.0L704.0 19.5"/>
  <path class="s2 dash" d="M116.2 325.1L129.3 315.9L142.4 306.8L155.4 297.7L168.5 288.6L181.6 279.5L194.6 270.3L207.7 261.2L220.7 252.1L233.8 243.0L246.9 233.8L259.9 224.7L273.0 215.6L286.0 206.5L299.1 197.4L312.2 188.2L325.2 179.1L338.3 170.0L351.3 160.9L364.4 151.7L377.5 142.6L390.5 133.5L403.6 124.4L416.7 115.3L429.7 106.1L442.8 97.0L455.8 87.9L468.9 78.8L482.0 69.6L495.0 60.5L508.1 51.4L521.1 42.3L534.2 33.2L547.3 24.0"/>
  <path class="s1" d="M84.4 320.3L143.1 298.9L164.0 288.8L197.0 268.1L222.7 251.7L243.6 238.9L269.2 223.5L302.3 200.4L327.9 187.1L348.9 175.9L381.9 158.7L407.5 145.9L446.2 127.1L461.5 120.0L487.1 108.5L508.1 99.4L533.7 88.7L566.8 75.9L613.3 59.6L646.4 49.2L692.9 36.0"/>
  <circle class="f1" cx="84.4" cy="320.3" r="3.5"/>
  <circle class="f1" cx="143.1" cy="298.9" r="3.5"/>
  <circle class="f1" cx="164.0" cy="288.8" r="3.5"/>
  <circle class="f1" cx="197.0" cy="268.1" r="3.5"/>
  <circle class="f1" cx="222.7" cy="251.7" r="3.5"/>
  <circle class="f1" cx="243.6" cy="238.9" r="3.5"/>
  <circle class="f1" cx="269.2" cy="223.5" r="3.5"/>
  <circle class="f1" cx="302.3" cy="200.4" r="3.5"/>
  <circle class="f1" cx="327.9" cy="187.1" r="3.5"/>
  <circle class="f1" cx="348.9" cy="175.9" r="3.5"/>
  <circle class="f1" cx="381.9" cy="158.7" r="3.5"/>
  <circle class="f1" cx="407.5" cy="145.9" r="3.5"/>
  <circle class="f1" cx="446.2" cy="127.1" r="3.5"/>
  <circle class="f1" cx="461.5" cy="120.0" r="3.5"/>
  <circle class="f1" cx="487.1" cy="108.5" r="3.5"/>
  <circle class="f1" cx="508.1" cy="99.4" r="3.5"/>
  <circle class="f1" cx="533.7" cy="88.7" r="3.5"/>
  <circle class="f1" cx="566.8" cy="75.9" r="3.5"/>
  <circle class="f1" cx="613.3" cy="59.6" r="3.5"/>
  <circle class="f1" cx="646.4" cy="49.2" r="3.5"/>
  <circle class="f1" cx="692.9" cy="36.0" r="3.5"/>
  <text x="529" y="119">L ∝ M³ (electron scattering)</text>
  <text x="371" y="114" text-anchor="end">L ∝ M⁵ (Kramers opacity)</text>
  <text x="169" y="324">MIST models</text>
</svg>
<figcaption>Luminosity on reaching the main sequence, from detailed models (MIST, solar composition). The slope is close to 5 just above the Sun's mass, falls through 3 near 12 solar masses, and tends to 1 for the most massive stars, where radiation pressure dominates. Below half a solar mass convection breaks the argument.</figcaption>
</figure>

Three consequences follow.

**Lifetime.** Fuel scales as $M$ and consumption as $L$, so $t \propto M/L \propto M^{-2}$ to $M^{-4}$. Massive stars burn out first.

**Radius and temperature.** Since $T_c$ barely changes, $R \propto M/T_c$, a little slower than linear. Then $T_{\text{eff}} \propto (L/R^2)^{1/4}$ rises with mass: the main sequence is a line on the temperature–luminosity diagram, ordered by mass.

**Limits.** Below about $0.075\,M_\odot$ electron degeneracy halts contraction before hydrogen can burn steadily, leaving a **brown dwarf**. At the top, $L \propto M^3$ approaches the [Eddington limit](compact-objects.html#the-eddington-limit), and radiation drives strong mass loss.

| Initial mass ($M_\odot$) | Surface (K) | Luminosity ($L_\odot$) | Main sequence | All later burning |
|---|---|---|---|---|
| 0.5 | 3,800 | 0.039 | 96 billion yr | none yet in the Universe |
| 0.8 | 4,900 | 0.27 | 22 billion yr | 2.3 billion yr |
| 1 | 5,700 | 0.75 | 9.9 billion yr | 1.5 billion yr |
| 2 | 9,600 | 18 | 1.1 billion yr | 280 million yr |
| 5 | 17,800 | 550 | 99 million yr | 16 million yr |
| 10 | 26,100 | 5,600 | 23 million yr | 2.7 million yr |
| 20 | 35,700 | 43,000 | 8.7 million yr | 0.91 million yr |
| 30 | 41,100 | 120,000 | 5.9 million yr | 0.63 million yr |

Values are from non-rotating MIST models at the start of the main sequence. A $0.8\,M_\odot$ star formed at the Big Bang would still be on the main sequence now.

## Evolution

{% include lab.html id="hr-diagram" title="A star's life on the Hertzsprung–Russell diagram" caption="Choose a mass, then press Play or drag the stage. The bar shows how much of the life each phase takes in real time: nearly everything interesting happens in a sliver at the end. The small dots are stars of many masses at the same age, as in a star cluster. Follow a 5-solar-mass star, then a 1-solar-mass star, and watch the cluster peel off the main sequence from the top. The turn-off point is how clusters are dated. Dots vanish once a star's track ends. Tracks: MIST models, solar composition, no rotation." %}

### Low mass: up to about 8 solar masses

1. **Main sequence.** Fusion turns four hydrogen nuclei and their electrons into one helium nucleus, so $\mu$ rises, and with it $L \propto \mu^4$. The Sun is about 40% brighter than when it formed and will grow too bright for liquid water on Earth in roughly a billion years.
2. **Red giant.** Hydrogen burns in a shell around an inert helium core. The core contracts and the envelope swells to more than 100 times its former size. In stars below about $2\,M_\odot$ the core becomes degenerate.
3. **Helium ignition.** At $10^8$ K helium starts to burn. In a degenerate core the thermostat is off and ignition is a runaway, the **helium flash**, whose energy goes into lifting the degeneracy. Because it always happens at a core mass near $0.47\,M_\odot$, the brightest red giants all have nearly the same luminosity. That is the "tip of the red giant branch" used in the [distance ladder](index.html#distance-the-ladder).
4. **Asymptotic giant.** Helium and hydrogen burn in two thin shells around a carbon–oxygen core. The helium shell burns in pulses, slow neutron capture builds heavy elements, and pulsation-driven winds strip the envelope.
5. **White dwarf.** The exposed core lights up the ejected gas as a planetary nebula for some $10^4$ years, then cools for good.

### High mass: above about 8 solar masses

The core never becomes strongly degenerate until the end, so each exhausted fuel gives way to the next. Homology explains the route: in an ideal-gas core $T_c \propto M_c^{2/3}\rho_c^{1/3}$, so contraction moves the centre up a line of slope 1/3. A more massive core runs along a hotter line, and stays clear of the degenerate region.

<figure class="fig">
<svg viewBox="0 0 720 430" role="img" aria-label="Central temperature against central density for stars of 1, 5 and 20 solar masses, with ignition temperatures and the degeneracy boundary">
  <path class="grid" d="M64.0 18V382"/>
  <text class="t2" x="64" y="400" text-anchor="middle">1</text>
  <path class="grid" d="M192.0 18V382"/>
  <text class="t2" x="192" y="400" text-anchor="middle">10²</text>
  <path class="grid" d="M320.0 18V382"/>
  <text class="t2" x="320" y="400" text-anchor="middle">10⁴</text>
  <path class="grid" d="M448.0 18V382"/>
  <text class="t2" x="448" y="400" text-anchor="middle">10⁶</text>
  <path class="grid" d="M576.0 18V382"/>
  <text class="t2" x="576" y="400" text-anchor="middle">10⁸</text>
  <path class="grid" d="M704.0 18V382"/>
  <text class="t2" x="704" y="400" text-anchor="middle">10¹⁰</text>
  <path class="grid" d="M64 370.3H704"/>
  <text class="t2" x="56" y="374" text-anchor="end">10⁷</text>
  <path class="grid" d="M64 252.8H704"/>
  <text class="t2" x="56" y="257" text-anchor="end">10⁸</text>
  <path class="grid" d="M64 135.4H704"/>
  <text class="t2" x="56" y="139" text-anchor="end">10⁹</text>
  <path class="grid" d="M64 18.0H704"/>
  <text class="t2" x="56" y="22" text-anchor="end">10¹⁰</text>
  <path class="axis" d="M64 18V382H704"/>
  <text x="384" y="422" text-anchor="middle">central density (g/cm³)</text>
  <text transform="translate(16 200) rotate(-90)" text-anchor="middle">central temperature (K)</text>
  <path class="box" d="M226.0 374.2L234.1 364.3L242.2 354.4L250.3 344.5L258.4 334.6L266.5 324.7L274.6 314.8L282.7 305.0L290.8 295.1L298.9 285.2L307.0 275.4L315.1 265.5L323.2 255.7L331.3 245.8L339.4 236.0L347.5 226.3L355.6 216.5L363.7 206.8L371.8 197.1L379.9 187.4L388.1 177.8L396.2 168.3L404.3 158.8L412.4 149.4L420.5 140.1L428.6 130.9L436.7 121.9L444.8 112.9L452.9 104.1L461.0 95.4L469.1 87.0L477.2 78.6L485.3 70.5L493.4 62.6L501.5 54.8L509.6 47.2L517.7 39.8L525.8 32.6L533.9 25.5L542.0 18.6H704V382H226.0Z"/>
  <path class="edge dash" d="M64.0 370.3L704.0 370.3"/>
  <text class="t2" x="72" y="365">hydrogen burns</text>
  <path class="edge dash" d="M64.0 243.5L704.0 243.5"/>
  <text class="t2" x="72" y="239">helium burns</text>
  <path class="edge dash" d="M64.0 146.8L704.0 146.8"/>
  <text class="t2" x="72" y="142">carbon burns</text>
  <path class="edge dash" d="M64.0 100.1L704.0 100.1"/>
  <text class="t2" x="72" y="95">oxygen burns</text>
  <path class="edge dash" d="M64.0 73.0L704.0 73.0"/>
  <text class="t2" x="72" y="68">silicon burns</text>
  <path class="s2" d="M111.6 302.9L112.2 298.9L115.5 296.6L119.3 294.3L123.4 291.8L127.4 289.5L131.6 287.0L135.7 284.5L139.6 282.2L143.9 279.7L147.6 277.7L151.7 275.4L156.3 272.9L161.3 270.4L164.9 268.6L168.8 266.8L173.0 265.1L177.1 263.5L181.9 261.8L186.3 260.0L190.3 258.5L194.2 256.8L198.0 255.1L202.0 253.4L206.0 251.5L210.4 249.4L214.9 247.2L219.1 245.2L222.9 243.3L227.3 241.1L231.2 239.1L234.7 237.2L238.6 235.0L242.0 233.0L245.5 230.7L248.9 228.2L250.8 224.7L252.3 221.0L255.4 217.2L258.7 214.4L262.9 211.2L268.0 207.7L273.5 204.2L279.3 200.7L285.2 197.2L291.1 193.7L295.4 191.2L299.6 188.8L303.6 186.6L307.2 184.6L311.8 182.0L316.5 179.5L320.4 177.6L324.7 175.6L329.0 173.7L333.2 171.8L337.6 169.9L341.6 168.1L345.4 166.5L349.4 164.9L353.3 163.4L357.8 161.8L361.7 160.6L365.7 159.4L369.9 158.3L374.3 157.1L378.6 155.9L383.0 154.7L387.4 153.3L391.8 151.6L395.8 148.1L397.7 144.2L401.4 140.4L405.8 138.5L410.2 137.3"/>
  <circle class="f2" cx="111.6" cy="302.9" r="4.5"/>
  <path class="s3" d="M152.3 317.0L151.1 313.2L154.3 310.6L157.7 308.4L161.6 306.0L165.4 303.7L169.0 301.6L172.9 299.3L177.0 297.2L181.0 295.5L184.9 294.2L190.4 293.1L194.9 293.2L199.1 294.2L203.8 295.9L208.1 296.9L212.2 297.3L216.3 297.4L221.2 297.4L226.4 297.3L231.3 296.9L236.1 296.3L240.6 295.5L244.9 294.6L248.9 293.5L253.7 291.8L258.0 290.2L261.9 288.5L266.3 286.5L270.1 284.6L274.1 282.4L278.0 280.2L281.8 277.9L285.3 275.8L288.7 273.6L292.2 271.3L295.8 268.9L299.1 266.7L302.7 264.3L306.4 261.8L310.3 259.2L314.3 256.7L318.5 254.0L322.7 251.3L326.8 248.3L329.9 244.0L324.8 240.1L320.6 240.3L316.5 239.8L311.4 238.6L307.3 237.2L304.3 234.4L304.4 230.4L306.6 226.9L309.4 224.0L314.6 220.5L320.9 216.7L327.9 213.0L331.6 211.1L335.7 209.5L341.1 208.3L345.3 207.4L350.2 207.2L354.6 208.5L359.6 208.9L365.0 209.1L369.1 209.0L373.2 208.8L377.8 208.4L382.9 207.9L388.3 207.2L393.6 206.3L398.5 205.1L403.1 203.7L407.6 202.3L411.9 200.7L416.3 199.2L420.7 197.8L425.2 196.4L429.9 195.3L434.7 194.4L439.7 193.9L444.9 193.8L450.4 194.3L456.3 195.5L460.7 196.9L464.7 198.5L468.7 200.6L472.2 202.7L475.8 205.2L480.1 208.5"/>
  <circle class="f3" cx="152.3" cy="317.0" r="4.5"/>
  <path class="s1" d="M185.4 354.3L189.3 353.4L193.1 351.7L196.9 350.0L200.7 348.3L204.7 346.6L208.4 345.0L212.3 343.3L216.5 341.7L220.4 339.9L224.4 337.8L228.7 336.1L233.3 335.9L237.4 335.8L242.1 335.7L246.2 335.6L250.9 335.3L256.1 335.0L260.4 334.7L265.1 334.3L270.5 334.1L276.5 333.8L280.7 333.5L285.0 333.1L289.4 332.6L293.9 332.0L298.3 331.4L302.7 330.6L307.0 329.7L311.3 328.8L315.4 327.7L319.5 326.6L323.6 325.5L327.7 324.4L331.7 323.3L335.6 322.3L343.1 320.7L349.4 319.7L354.5 319.0L358.7 318.6L363.9 318.0L368.3 317.4L373.3 316.5L377.5 315.5L382.0 314.0L386.1 312.3L389.7 310.6L393.9 308.2L399.1 304.9L403.1 303.3L407.1 302.0L410.9 299.6L414.1 297.0L417.4 294.2L420.6 291.1L423.9 287.8L426.8 284.8L429.9 281.8L433.1 278.6L436.5 275.4L439.6 272.6L442.9 269.8L409.4 309.0L401.4 318.1L395.2 325.4L398.4 321.7L401.4 318.2L390.5 330.8L394.2 326.5L384.3 338.0L387.9 333.9L379.2 343.9L373.2 350.6L360.5 365.5L360.4 360.5L360.2 355.6L360.0 350.6L359.8 345.7L359.6 340.8L359.4 335.8L359.1 330.9L358.7 326.0L358.4 321.1L358.0 316.2L357.5 311.3L356.9 306.4L356.3 301.6L355.6 296.8L354.9 292.1L353.8 286.3L352.8 281.7L351.7 277.1L350.5 272.6L349.3 268.3L347.9 263.9L346.5 259.7L345.0 255.6L343.5 251.5L341.9 247.5L339.7 244.0L336.5 241.4L336.2 236.8L340.2 233.4L343.6 230.8L347.5 228.4L351.1 226.5L355.5 224.4L360.0 222.5L363.8 221.2L368.3 220.6L373.2 221.1L378.1 220.7L382.5 220.5L385.8 223.2L389.0 225.9L394.6 230.1L400.2 232.3L404.2 234.4L408.3 235.8L412.5 236.2L416.9 236.3L421.2 236.7L425.5 237.4L430.0 238.6L434.4 240.1L438.2 241.8L441.8 243.6L445.3 245.7L448.8 248.3L451.8 251.0L455.0 254.1L454.2 258.1L458.3 257.7L462.2 258.7L465.3 261.4L467.3 265.0L468.9 268.9L470.1 272.8"/>
  <circle class="f1" cx="185.4" cy="354.3" r="4.5"/>
  <text class="th" x="421" y="132">20 M☉</text>
  <text class="th" x="494" y="217">5 M☉</text>
  <text class="th" x="484" y="284">1 M☉</text>
  <text class="t2" x="595" y="317" text-anchor="middle">electrons degenerate</text>
</svg>
<figcaption>Paths of the centre of three stars, from MIST models, beginning at the dots on the main sequence. The shaded region is where the electron Fermi energy exceeds the thermal energy. The 1 and 5 solar-mass cores turn aside into it before carbon can ignite and cool as white dwarfs. The sharp V in the 1 solar-mass path is the helium flash. The 20 solar-mass core skirts the boundary and burns carbon, where the model stops.</figcaption>
</figure>

Each stage is shorter than the last. The fuel yields less, and above about $10^9$ K most of the energy escapes as neutrinos from electron–positron annihilation, not as light. For a $25\,M_\odot$ star:

| Fuel | Central temperature (K) | Duration |
|---|---|---|
| Hydrogen | $3.8\times10^7$ | 6.7 million years |
| Helium | $2.0\times10^8$ | 840,000 years |
| Carbon | $8.4\times10^8$ | 520 years |
| Neon | $1.6\times10^9$ | 11 months |
| Oxygen | $2.1\times10^9$ | 5 months |
| Silicon | $3.7\times10^9$ | 18 hours |

(Woosley, Heger and Weaver, *Reviews of Modern Physics* 74, 1015, 2002. Durations depend on the treatment of mixing.)

<figure class="fig">
<svg viewBox="0 0 720 360" role="img" aria-label="Quarter section of a massive star before collapse, showing nested shells of hydrogen, helium, carbon and oxygen, neon, silicon and an iron core">
  <path class="w1" d="M60 330V30A300 300 0 0 1 360 330Z"/>
  <path class="w2" d="M60 330V80A250 250 0 0 1 310 330Z"/>
  <path class="w3" d="M60 330V125A205 205 0 0 1 265 330Z"/>
  <path class="w4" d="M60 330V170A160 160 0 0 1 220 330Z"/>
  <path class="w7" d="M60 330V215A115 115 0 0 1 175 330Z"/>
  <path class="w5" d="M60 330V255A75 75 0 0 1 135 330Z"/>
  <path class="w8" d="M60 330V292A38 38 0 0 1 98 330Z"/>
  <path class="edge" d="M180 82L385 48H400"/><circle class="head" cx="180" cy="82" r="3"/><text class="th" x="408" y="52">Hydrogen and helium</text><text class="t2" x="408" y="68">unburnt envelope</text>
  <path class="edge" d="M183 139L385 88H400"/><circle class="head" cx="183" cy="139" r="3"/><text class="th" x="408" y="92">Helium</text><text class="t2" x="408" y="108">hydrogen burns at its base</text>
  <path class="edge" d="M176 189L385 128H400"/><circle class="head" cx="176" cy="189" r="3"/><text class="th" x="408" y="132">Carbon, oxygen</text><text class="t2" x="408" y="148">helium burns at its base</text>
  <path class="edge" d="M160 235L385 168H400"/><circle class="head" cx="160" cy="235" r="3"/><text class="th" x="408" y="172">Oxygen, neon, magnesium</text><text class="t2" x="408" y="188">carbon burns at its base</text>
  <path class="edge" d="M134 270L385 208H400"/><circle class="head" cx="134" cy="270" r="3"/><text class="th" x="408" y="212">Oxygen, magnesium, silicon</text><text class="t2" x="408" y="228">neon burns at its base</text>
  <path class="edge" d="M106 297L385 248H400"/><circle class="head" cx="106" cy="297" r="3"/><text class="th" x="408" y="252">Silicon, sulfur</text><text class="t2" x="408" y="268">oxygen burns at its base</text>
  <path class="edge" d="M75 318L385 288H400"/><circle class="head" cx="75" cy="318" r="3"/><text class="th" x="408" y="292">Iron group, about 1.5 M☉</text><text class="t2" x="408" y="308">silicon burns at its edge; no energy left</text>
</svg>
<figcaption>A massive star just before collapse, as a quarter section. Not to scale: the iron core is a few thousand kilometres across, inside a supergiant several hundred times wider than the Sun. Each shell is the ash of the one outside it.</figcaption>
</figure>

## Supernovae

### Core collapse

The iron core is supported by degenerate electrons and grows until it approaches the Chandrasekhar mass. Two processes then remove its support: photons break iron nuclei apart, which absorbs energy, and electrons are captured by protons, which removes pressure. The core falls inward in under a second, at up to a quarter of the speed of light, until it reaches nuclear density and rebounds.

The energy budget is lopsided. Forming a neutron star of $1.4\,M_\odot$ and 12 km radius releases

$$
E \approx \frac{3}{5}\frac{GM^2}{R} \approx 3\times10^{46}\ \text{J}.
$$

About 99% leaves as neutrinos over some ten seconds, 1% is kinetic energy of the ejecta, and 0.01% is light. The rebound shock stalls after a few milliseconds. In the leading explanation, neutrinos deposit a few percent of their energy behind it and, helped by turbulence, revive it. Three-dimensional simulations now explode for many progenitors, but which stars succeed is not a simple function of mass.

SN 1987A in the Large Magellanic Cloud confirmed the outline: about two dozen neutrinos arrived within 13 seconds, a few hours before the light.

### Thermonuclear explosions

A **Type Ia** supernova is a carbon–oxygen white dwarf that ignites after taking mass from, or merging with, a companion. It is degenerate, so the burning runs away and unbinds the star, leaving no remnant. About $0.6\,M_\odot$ of nickel-56 powers the light, and the relation between peak brightness and fading rate makes these supernovae standard candles. Whether most explode near the Chandrasekhar mass or below it is still open.

### Why supernovae shine for months

Expanding gas cools in days. The later light is radioactive: ${}^{56}\text{Ni} \to {}^{56}\text{Co} \to {}^{56}\text{Fe}$, with half-lives of 6.1 and 77 days. Once nickel is gone, the power per solar mass of original nickel is

$$
L(t) \approx 1.45\times10^{36}\ \text{W}\; e^{-t/111\ \text{d}} .
$$

A tail fading by 0.98 magnitudes per 100 days is the signature of cobalt. SN 1987A followed it, and its brightness gave $0.07\,M_\odot$ of nickel. On day 200 the formula gives $0.07 \times 1.45\times10^{36} \times e^{-1.80} = 1.7\times10^{34}$ W, or 44 million Suns.

### What is left behind

<figure class="fig fig--wide">
<svg viewBox="0 0 720 250" role="img" aria-label="Bar of initial stellar mass on a logarithmic axis divided by final remnant: white dwarf, neutron star or black hole">
  <rect class="w5" x="30.0" y="90" width="151.3" height="66"/>
  <text class="th" x="106" y="118" text-anchor="middle">He white</text><text class="t2" x="106" y="138" text-anchor="middle">dwarf*</text>
  <rect class="w3" x="181.3" y="90" width="252.0" height="66"/>
  <text class="th" x="307" y="118" text-anchor="middle">C/O white dwarf</text><text class="t2" x="307" y="138" text-anchor="middle">via planetary nebula</text>
  <rect class="w4" x="433.3" y="90" width="19.5" height="66"/>
  <rect class="w7" x="452.8" y="90" width="69.0" height="66"/>
  <text class="th" x="487" y="118" text-anchor="middle">Neutron</text><text class="t2" x="487" y="138" text-anchor="middle">star</text>
  <rect class="w8" x="521.9" y="90" width="168.1" height="66"/>
  <text class="th" x="606" y="118" text-anchor="middle">Mostly black holes</text><text class="t2" x="606" y="138" text-anchor="middle">some explode, some not</text>
  <path class="edge" d="M443.1 88V62"/><text class="t2" x="443" y="38" text-anchor="middle">O/Ne white dwarf or</text><text class="t2" x="443" y="54" text-anchor="middle">electron-capture supernova</text>
  <path class="axis" d="M30 172H690"/>
  <path class="axis" d="M49.5 172v6"/><text class="t2" x="50" y="194" text-anchor="middle">0.1</text>
  <path class="axis" d="M145.8 172v6"/><text class="t2" x="146" y="194" text-anchor="middle">0.3</text>
  <path class="axis" d="M251.2 172v6"/><text class="t2" x="251" y="194" text-anchor="middle">1</text>
  <path class="axis" d="M347.4 172v6"/><text class="t2" x="347" y="194" text-anchor="middle">3</text>
  <path class="axis" d="M452.8 172v6"/><text class="t2" x="453" y="194" text-anchor="middle">10</text>
  <path class="axis" d="M549.1 172v6"/><text class="t2" x="549" y="194" text-anchor="middle">30</text>
  <path class="axis" d="M654.5 172v6"/><text class="t2" x="654" y="194" text-anchor="middle">100</text>
  <text x="360" y="218" text-anchor="middle">initial mass (solar masses, solar composition)</text>
  <path class="edge dash" d="M243.9 64V172"/><text class="t2" x="238" y="58" text-anchor="end">none has had time</text><text class="t2" x="238" y="74" text-anchor="end">to finish its life</text>
</svg>
<figcaption>Remnant against initial mass, for single stars of solar composition. Boundaries are approximate and move with composition, rotation and mass transfer in binaries. *No star below about 0.45 solar masses has had time to finish; helium white dwarfs seen today come from binaries that lost their envelopes.</figcaption>
</figure>

Above about $20\,M_\odot$, theory predicts alternating islands of explosion and direct collapse. Two stars that faded without a normal supernova, N6946-BH1 and M31-2014-DS1, are candidates for quiet black-hole formation, though both readings are contested. In very massive cores of low metallicity (helium cores of roughly 60 to $130\,M_\odot$), electron–positron pairs sap the pressure and the star is expected to blow itself apart, leaving nothing. Black-hole mergers with components in that range are discussed under [gravitational waves](../relativity/gravitational-waves.html#landmark-events).

## Where the elements come from

| Elements | Process | Main site |
|---|---|---|
| H, most He, some Li | Big Bang nucleosynthesis | The first [few minutes](../relativity/cosmology.html#thermal-history) |
| C, N, about half beyond iron | Helium burning, CNO cycle, slow neutron capture (*s*-process) | Asymptotic giants; massive stars for much of the carbon |
| O, Ne, Mg | Hydrostatic carbon, neon and helium burning | Massive stars, ejected by core collapse |
| Si, S, Ca | Oxygen and silicon burning | Both kinds of supernova |
| Fe, Ni, Mn | Explosive silicon burning | Type Ia (more than half of the iron) and core collapse |
| Gold, platinum, uranium | Rapid neutron capture (*r*-process) | Neutron star mergers; probably rare supernovae and magnetar flares |
| Li (part), Be, B | Cosmic-ray collisions with C, N, O | Interstellar space |

Neutron capture builds the heavy elements because neutrons feel no Coulomb barrier. In the *s*-process captures are slower than beta decay, so nuclei stay near stability and pile up at barium and lead. In the *r*-process many neutrons arrive within a second, driving nuclei far from stability before they decay back. The [GW170817 merger](compact-objects.html#multi-messenger-astronomy) proved that neutron star mergers do this. Reanalysis of the 2004 giant flare of the magnetar SGR 1806−20, published in 2025, found gamma rays matching about $10^{-6}\,M_\odot$ of fresh *r*-process nuclei, suggesting that flares contribute 1 to 10% of the total.

## See also

- [Compact Objects & High Energy](compact-objects.html): what the remnants are and what they do next.
- [Astrophysics overview](index.html): how luminosity, temperature and mass are measured.
- [Nuclear Physics](../nuclear-and-particle/nuclear.html): binding energy, decay and cross-sections.
- [Fluid Mechanics](../fluid-mechanics.html): the equations behind convection and shocks.
- [Classical and Quantum Statistics](../statistical-mechanics/classical-and-quantum.html): the degenerate gas.
