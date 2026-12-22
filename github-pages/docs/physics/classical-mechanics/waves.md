---
layout: docs
title: "Classical Mechanics: Oscillations & Waves"
description: "From one mass on a spring to resonance, normal modes, the wave equation, dispersion and solitons."
permalink: /docs/physics/classical-mechanics/waves.html
---

Pull a system slightly away from stable equilibrium and let go, and it oscillates. Join many such systems together and the disturbance travels: that is a **wave**. This page follows the idea from one mass on a spring, through damping, resonance and coupled masses, to the wave equation. It then looks at what waves do (stand, reflect, disperse, carry energy) and ends where the small-amplitude approximation fails, with shocks and solitons.

## Why Oscillations Are Universal

Expand any smooth potential $V(x)$ about a stable minimum $x_0$:

$$
V(x) \approx V(x_0) + \tfrac{1}{2}V''(x_0)\,(x - x_0)^2 + \cdots
$$

The linear term vanishes at a minimum, so to lowest order every system near stable equilibrium behaves like a spring with stiffness $k = V''(x_0)$. This is why the harmonic oscillator appears in mechanics, acoustics, electrical circuits, molecular vibrations and, once quantized, as the basic excitation of every free quantum field.

The size of $V''$ sets the frequency, and the first neglected term sets the amplitude at which the approximation fails. For a pendulum, $V = mg\ell(1 - \cos\theta)$ gives $V'' = mg\ell$ at the bottom and a first correction of relative size $\theta^2/12$: 0.25% at $10^\circ$, 6% at $50^\circ$.

## The Harmonic Oscillator

A mass $m$ on a spring obeying Hooke's law, $F = -kx$, satisfies

$$
m\ddot{x} + kx = 0 \qquad\Longleftrightarrow\qquad \ddot{x} + \omega_0^2 x = 0, \qquad \omega_0 = \sqrt{\frac{k}{m}}.
$$

The general solution is

$$
x(t) = A\cos(\omega_0 t + \varphi),
$$

where the amplitude $A$ and phase $\varphi$ are fixed by the initial position and velocity, and the angular frequency $\omega_0$ is fixed by the system. The period $T = 2\pi/\omega_0$ is independent of amplitude (**isochronism**), a direct consequence of the linear restoring force. A real pendulum is isochronous only for small swings: its period grows with amplitude, by about 0.2% at $10^\circ$ and 5% at $50^\circ$.

The energy is shared between kinetic and potential forms with a constant total,

$$
E = \tfrac{1}{2}m\dot{x}^2 + \tfrac{1}{2}kx^2 = \tfrac{1}{2}kA^2,
$$

and the time averages over a cycle are equal, $\langle K\rangle = \langle V\rangle = \tfrac{1}{4}kA^2$ (the virial theorem for a quadratic potential).

### Damped Oscillations

A velocity-proportional drag force $-b\dot{x}$ gives the **damped harmonic oscillator**:

$$
\ddot{x} + 2\gamma\dot{x} + \omega_0^2 x = 0, \qquad \gamma = \frac{b}{2m}.
$$

Substituting $x = e^{\lambda t}$ gives characteristic roots $\lambda = -\gamma \pm \sqrt{\gamma^2 - \omega_0^2}$, and three regimes:

| Regime | Condition | Solution | Behavior |
|--------|-----------|----------|----------|
| Underdamped | $\gamma < \omega_0$ | $x = Ae^{-\gamma t}\cos(\omega_d t + \varphi)$, $\omega_d = \sqrt{\omega_0^2 - \gamma^2}$ | Oscillates with exponentially decaying amplitude |
| Critically damped | $\gamma = \omega_0$ | $x = (C_1 + C_2 t)\,e^{-\omega_0 t}$ | Fastest decay without oscillation |
| Overdamped | $\gamma > \omega_0$ | Sum of two decaying exponentials | Slow, non-oscillatory return |

<figure class="fig">
<svg viewBox="0 0 720 360" role="img" aria-label="Displacement against time for an underdamped, a critically damped and an overdamped oscillator released from rest">
  <path class="grid" d="M52 30L52 300"/>
  <text x="52" y="318" class="t2" text-anchor="middle">0</text>
  <path class="grid" d="M214.5 30L214.5 300"/>
  <text x="214.5" y="318" class="t2" text-anchor="middle">1</text>
  <path class="grid" d="M377 30L377 300"/>
  <text x="377" y="318" class="t2" text-anchor="middle">2</text>
  <path class="grid" d="M539.5 30L539.5 300"/>
  <text x="539.5" y="318" class="t2" text-anchor="middle">3</text>
  <path class="grid" d="M702 30L702 300"/>
  <text x="702" y="318" class="t2" text-anchor="middle">4</text>
  <path class="grid" d="M52 287.7L702 287.7"/>
  <text x="45" y="291.7" class="t2" text-anchor="end">−1</text>
  <path class="grid" d="M52 226.4L702 226.4"/>
  <text x="45" y="230.4" class="t2" text-anchor="end">−0.5</text>
  <path class="grid" d="M52 165L702 165"/>
  <text x="45" y="169" class="t2" text-anchor="end">0</text>
  <path class="grid" d="M52 103.6L702 103.6"/>
  <text x="45" y="107.6" class="t2" text-anchor="end">0.5</text>
  <path class="grid" d="M52 42.3L702 42.3"/>
  <text x="45" y="46.3" class="t2" text-anchor="end">1</text>
  <path class="axis" d="M52 300L702 300"/>
  <path class="axis" d="M52 30L52 300"/>
  <path class="axis" d="M52 165L702 165"/>
  <text x="377" y="337" class="t2" text-anchor="middle">time  (undamped periods)</text>
  <text x="48" y="21" class="t2">displacement x/x₀</text>
  <path class="edge dash" d="M52 42.3L65.9 48.7L79.9 54.8L94.8 61L109.7 66.8L124.5 72.3L139.4 77.5L155.2 82.7L171 87.5L187.8 92.4L204.5 96.9L221.2 101.2L238.9 105.4L256.6 109.4L275.2 113.2L293.8 116.8L312.4 120.2L351.4 126.4L393.3 132.2L437 137.3L483.5 141.9L532.8 145.9L584.8 149.4L641.6 152.4L702 155.1"/>
  <path class="edge dash" d="M52 287.7L65.9 281.3L79.9 275.2L94.8 269L109.7 263.2L124.5 257.7L139.4 252.5L155.2 247.3L171 242.5L187.8 237.6L204.5 233.1L221.2 228.8L238.9 224.6L256.6 220.6L275.2 216.8L293.8 213.2L312.4 209.8L351.4 203.6L393.3 197.8L437 192.7L483.5 188.1L532.8 184.1L584.8 180.6L641.6 177.6L702 174.9"/>
  <path class="s1" d="M52 42.3L53.9 42.6L54.8 43L56.6 44.2L58.5 46.1L61.3 49.9L63.2 53.2L65.9 59.1L68.7 66.1L71.5 74L76.2 89.2L80.8 106.2L96.6 169.8L102.2 191.2L107.8 210.5L110.6 219.1L113.4 226.9L116.2 233.9L118 238L120.8 243.3L122.7 246.3L125.5 249.9L127.3 251.8L129.2 253.1L132 254.3L133.8 254.5L135.7 254.2L137.6 253.5L140.3 251.6L142.2 249.8L145 246.3L146.8 243.5L149.6 238.6L154.3 228.9L159.9 215L165.4 199.5L177.5 163.7L182.2 150.5L187.8 135.9L192.4 125.2L195.2 119.5L198 114.5L200.8 110.2L203.6 106.6L206.4 103.7L209.2 101.6L211 100.6L213.8 99.8L215.7 99.7L217.5 100L219.4 100.5L222.2 102L224 103.3L226.8 105.9L228.7 108L231.5 111.6L236.1 118.7L241.7 128.9L247.3 140.2L258.4 164.3L264 175.9L269.6 186.5L274.2 194.3L277 198.4L279.8 202L282.6 205.2L285.4 207.8L288.2 209.8L291 211.3L292.8 212L295.6 212.5L297.5 212.6L299.4 212.4L301.2 212L304 210.9L305.9 209.9L308.7 208L313.3 203.8L318 198.5L323.5 191.1L329.1 182.8L344.9 158.1L350.5 150.3L355.1 144.5L360.7 138.7L365.4 134.9L368.2 133.2L371 131.8L373.7 130.9L375.6 130.5L377.5 130.3L380.3 130.4L382.1 130.6L384.9 131.3L389.6 133.3L394.2 136.2L398.9 139.9L404.4 145.2L410 151.2L426.7 170.2L432.3 175.9L437 180.1L442.6 184.3L445.3 186L448.1 187.5L450.9 188.6L453.7 189.5L458.4 190.2L463 190.2L467.7 189.3L472.3 187.7L477 185.4L481.6 182.6L487.2 178.6L507.7 161.8L512.3 158.3L516.9 155L522.5 151.8L527.2 149.6L531.8 148L536.5 147L541.1 146.6L546.7 146.8L551.4 147.7L556.9 149.4L562.5 151.8L568.1 154.6L590.4 168L599.7 172.8L605.3 175.1L610.9 176.8L616.4 177.9L621.1 178.4L625.7 178.4L630.4 178L635 177.2L639.7 176L644.3 174.6L649.9 172.5L671.3 163.2L681.5 159.3L687.1 157.6L691.8 156.5L697.4 155.7L702 155.3"/>
  <path class="s2" d="M52 42.3L52.9 42.4L54.8 42.9L57.6 44.7L60.4 47.5L63.2 50.9L65.9 54.8L69.7 60.7L87.3 90.9L92 98.4L96.6 105.4L102.2 113.2L106.9 119.1L112.4 125.4L118 131.1L123.6 136L130.1 140.9L136.6 145.1L144.1 149.1L151.5 152.3L158.9 154.9L167.3 157.2L175.7 159.1L183.1 160.3L191.5 161.4L210.1 163.1L232.4 164.1L262.2 164.7L340.3 165L702 165"/>
  <path class="s3" d="M52 42.3L54.8 42.9L56.6 43.7L59.4 45.3L78 58.6L87.3 65L98.5 72.1L110.6 79.3L121.7 85.4L132.9 91.1L145 96.8L157.1 102L171 107.6L185 112.7L198.9 117.3L213.8 121.8L229.6 126.1L245.4 130L262.2 133.6L278.9 136.9L296.6 140L315.2 142.9L334.7 145.6L354.2 148L374.7 150.1L397 152.2L419.3 153.9L443.5 155.6L495.6 158.3L555.1 160.5L623 162.1L702 163.3"/>
  <text x="388.4" y="113.5">underdamped, γ = 0.1 ω₀  (Q = 5)</text>
  <text x="211.2" y="79.1">overdamped, γ = 3 ω₀</text>
  <path class="axis" d="M208 77.9L143 95.7"/>
  <text x="110.5" y="59.5">critical, γ = ω₀</text>
  <path class="axis" d="M108.9 64.4L81.1 81.5"/>
  <text x="169" y="263.2" class="t2">envelope ±e<tspan dy="-5" font-size="12">−γt</tspan></text>
</svg>
<figcaption>The same oscillator released from rest with three amounts of damping. Too much damping is as slow as too little: the overdamped curve creeps back because the slow root of the characteristic equation is only about ω₀²/2γ.</figcaption>
</figure>

Door closers and analog meter needles are set near critical damping. If a small overshoot is acceptable, slightly less damping settles sooner: with $\gamma = 0.7\,\omega_0$ the overshoot is under 5%, and the displacement stays within 5% of zero after 0.46 periods, against 0.75 periods at critical damping. Car suspensions are tuned below critical for a related reason.

The **quality factor** $Q = \omega_0/(2\gamma)$ measures how lightly damped an oscillator is. The stored energy decays as $e^{-2\gamma t}$, so $Q$ equals $2\pi$ times the energy stored divided by the energy lost per cycle. Typical values range from about 1 for a car suspension, through $10^3$ to $10^4$ for a tuning fork and $10^4$ to $10^6$ for a quartz crystal, to above $10^{10}$ for superconducting microwave cavities.

### Driven Oscillations and Resonance

A sinusoidal driving force $F_0\cos\omega t$ gives

$$
\ddot{x} + 2\gamma\dot{x} + \omega_0^2 x = \frac{F_0}{m}\cos\omega t.
$$

The general solution is a transient (the damped solution above, which dies away on a time scale $1/\gamma$) plus a steady state at the driving frequency, $x = A(\omega)\cos(\omega t - \delta)$, with

$$
A(\omega) = \frac{F_0/m}{\sqrt{(\omega_0^2 - \omega^2)^2 + 4\gamma^2\omega^2}}, \qquad \tan\delta = \frac{2\gamma\omega}{\omega_0^2 - \omega^2}.
$$

<figure class="fig">
<svg viewBox="0 0 720 370" role="img" aria-label="Steady-state amplitude and phase lag of a driven oscillator against drive frequency for quality factors 1, 3 and 10">
  <path class="grid" d="M52 34L52 304"/>
  <text x="52" y="322" class="t2" text-anchor="middle">0</text>
  <path class="grid" d="M110 34L110 304"/>
  <text x="110" y="322" class="t2" text-anchor="middle">0.5</text>
  <path class="grid" d="M168 34L168 304"/>
  <text x="168" y="322" class="t2" text-anchor="middle">1</text>
  <path class="grid" d="M226 34L226 304"/>
  <text x="226" y="322" class="t2" text-anchor="middle">1.5</text>
  <path class="grid" d="M284 34L284 304"/>
  <text x="284" y="322" class="t2" text-anchor="middle">2</text>
  <path class="grid" d="M342 34L342 304"/>
  <text x="342" y="322" class="t2" text-anchor="middle">2.5</text>
  <path class="grid" d="M52 304L342 304"/>
  <text x="45" y="308" class="t2" text-anchor="end">0</text>
  <path class="grid" d="M52 254.9L342 254.9"/>
  <text x="45" y="258.9" class="t2" text-anchor="end">2</text>
  <path class="grid" d="M52 205.8L342 205.8"/>
  <text x="45" y="209.8" class="t2" text-anchor="end">4</text>
  <path class="grid" d="M52 156.7L342 156.7"/>
  <text x="45" y="160.7" class="t2" text-anchor="end">6</text>
  <path class="grid" d="M52 107.6L342 107.6"/>
  <text x="45" y="111.6" class="t2" text-anchor="end">8</text>
  <path class="grid" d="M52 58.5L342 58.5"/>
  <text x="45" y="62.5" class="t2" text-anchor="end">10</text>
  <path class="axis" d="M52 304L342 304"/>
  <path class="axis" d="M52 34L52 304"/>
  <text x="197" y="341" class="t2" text-anchor="middle">drive frequency ω/ω₀</text>
  <text x="48" y="25" class="t2">amplitude ÷ static displacement</text>
  <path class="grid" d="M414 34L414 304"/>
  <text x="414" y="322" class="t2" text-anchor="middle">0</text>
  <path class="grid" d="M472 34L472 304"/>
  <text x="472" y="322" class="t2" text-anchor="middle">0.5</text>
  <path class="grid" d="M530 34L530 304"/>
  <text x="530" y="322" class="t2" text-anchor="middle">1</text>
  <path class="grid" d="M588 34L588 304"/>
  <text x="588" y="322" class="t2" text-anchor="middle">1.5</text>
  <path class="grid" d="M646 34L646 304"/>
  <text x="646" y="322" class="t2" text-anchor="middle">2</text>
  <path class="grid" d="M704 34L704 304"/>
  <text x="704" y="322" class="t2" text-anchor="middle">2.5</text>
  <path class="grid" d="M414 304L704 304"/>
  <text x="407" y="308" class="t2" text-anchor="end">0°</text>
  <path class="grid" d="M414 169L704 169"/>
  <text x="407" y="173" class="t2" text-anchor="end">90°</text>
  <path class="grid" d="M414 34L704 34"/>
  <text x="407" y="38" class="t2" text-anchor="end">180°</text>
  <path class="axis" d="M414 304L704 304"/>
  <path class="axis" d="M414 34L414 304"/>
  <text x="559" y="341" class="t2" text-anchor="middle">drive frequency ω/ω₀</text>
  <text x="410" y="25" class="t2">phase lag δ</text>
  <path class="s3" d="M52 279.5L65.9 279.3L80.1 278.7L93 278L116.8 276.3L126.2 275.8L135.9 275.7L144.9 276L154.3 277L163.9 278.6L172.6 280.5L197.2 286.1L212.3 289.2L225.9 291.4L240.1 293.3L250.1 294.4L260.7 295.5L283.9 297.2L310.7 298.6L342 299.8"/>
  <path class="s3" d="M414 304L425.6 295.3L434 288.9L441.7 282.6L448.5 276.9L455.3 270.7L461.4 264.8L467.2 258.8L473 252.3L478.2 246.1L483.4 239.6L488.5 232.7L493.7 225.3L503.4 210.7L520.1 184.1L526.9 173.6L534 163.2L540.8 153.9L544.6 148.9L548.5 144.2L552.4 139.7L556.6 135.2L560.5 131.2L564.6 127.2L568.8 123.5L573.4 119.7L579.2 115.3L585 111.3L591.1 107.4L597.5 103.7L604.3 100.2L611.1 97L618.5 93.9L626.3 90.9L634.3 88.1L642.7 85.5L651.7 83L661.1 80.6L671.1 78.3L681.4 76.2L692.4 74.1L704 72.2"/>
  <path class="s2" d="M52 279.5L62 279.3L72 278.7L81.4 277.9L90.1 276.7L98.1 275.2L105.5 273.4L112.3 271.3L118.8 268.7L123.3 266.5L127.8 264L132 261.1L135.9 258.1L140.1 254.3L144.3 249.8L148.1 245.2L155.2 236.3L158.5 232.7L160.4 231L162 230L163.6 229.4L165.2 229.3L166.8 229.8L168.5 230.7L170.1 232.1L172 234.2L174.9 238.3L182.6 250.8L186.8 257.1L191.4 262.9L193.6 265.5L196.2 268.2L198.8 270.6L201.7 273L204.6 275.2L207.5 277.1L210.7 279.1L213.9 280.8L217.5 282.5L221 283.9L225.5 285.6L230.1 287.1L234.9 288.4L240.4 289.8L252 292.1L265.2 294L280.4 295.7L298.1 297.1L318.5 298.3L342 299.4"/>
  <path class="s2" d="M414 304L434 298.9L441.4 296.8L448.2 294.8L454.3 292.7L460.1 290.6L465.6 288.3L470.5 286L475.3 283.4L479.5 280.8L483.4 278.2L487.2 275.1L490.8 271.8L494 268.5L497.2 264.6L500.1 260.7L502.4 257.2L504.6 253.3L506.9 249L508.8 244.9L510.8 240.3L512.7 235.3L514.6 229.8L516.6 223.7L519.5 213.6L522.7 200.9L532.4 158.5L535.9 144L538.2 135.6L540.1 129L542.1 122.9L544.3 116.5L546.6 110.8L549.2 105L551.7 100L554.6 95L557.5 90.7L560.8 86.6L564.3 82.7L567.9 79.3L572.1 75.9L576.6 72.8L581.4 69.9L586.9 67.2L592.7 64.8L599.2 62.5L606.3 60.3L613.7 58.4L621.7 56.7L630.8 55L640.5 53.6L651.1 52.2L662.7 50.9L675.3 49.7L689.2 48.5L704 47.5"/>
  <path class="s1" d="M52 279.5L60.7 279.3L69.4 278.9L77.8 278.2L85.5 277.2L92.6 276L99.4 274.6L105.5 272.9L111.4 270.8L116.5 268.6L121 266.2L125.2 263.4L129.1 260.3L132.6 256.9L135.9 253.1L138.8 249.1L141.7 244.1L143.9 239.4L145.9 234.8L147.8 229.3L149.7 222.7L151.4 216.3L153 208.7L154.6 199.7L155.9 191.1L158.1 172.7L160.4 148.3L162 126.6L164.9 82.2L165.9 69.5L166.8 60.9L167.2 59.3L167.5 58.4L167.8 58.3L168.1 58.9L168.8 62.3L169.7 72.3L170.7 86.3L173.9 138.8L176.2 168.6L178.5 191.2L180.7 208.3L182.3 217.9L184.3 227.5L186.2 235.3L188.1 241.9L190.4 248.2L193 254.1L195.9 259.6L199.1 264.5L202.6 268.9L206.5 272.8L211 276.4L215.9 279.6L221.4 282.5L227.5 285.1L234.3 287.4L241.7 289.4L250.1 291.2L259.1 292.8L269.4 294.3L281 295.6L293.9 296.7L308.1 297.7L324.3 298.6L342 299.3"/>
  <path class="s1" d="M414 304L441.7 301.8L460.5 299.9L468.2 298.9L475.3 297.7L481.4 296.5L486.9 295.1L491.7 293.6L496.3 291.8L500.1 289.9L503.7 287.7L506.9 285.1L509.5 282.5L511.7 279.7L514 276.2L515.6 273.1L517.2 269.3L518.8 264.6L520.1 260L521.4 254.5L522.4 249.5L524.3 236.7L525.9 222.3L527.2 207.8L531.7 144.1L533.4 124.5L535.3 106.4L537.2 93.4L538.5 86.8L540.1 80.2L541.7 75.1L543.4 70.9L545.3 66.9L547.2 63.7L549.8 60.3L552.4 57.6L555.6 55L559.2 52.7L563.4 50.6L567.9 48.9L573 47.3L579.2 45.8L585.9 44.6L593.4 43.5L602.1 42.5L611.7 41.7L622.7 40.9L635.3 40.2L665.6 39L704 38.1"/>
  <text x="176.1" y="68.4">Q = 10</text>
  <text x="193.5" y="242.6">Q = 3</text>
  <text x="110" y="294.7">Q = 1</text>
  <text x="613.5" y="79">Q = 3</text>
  <text x="518.4" y="79" text-anchor="end">Q = 10</text>
  <text x="601.9" y="127">Q = 1</text>
  <path class="axis" d="M520.7 80.5L538.7 85"/>
</svg>
<figcaption>Steady response of a driven oscillator. Halving the damping doubles the peak and halves its width. All the phase curves pass through 90° at exactly ω₀, which makes phase a better way to locate a resonance than the height of the peak.</figcaption>
</figure>

{% include lab.html id="driven-oscillator" title="Transient and steady state" caption="An oscillator starts at rest and the drive switches on at t = 0. Click the resonance curve, or use the slider, to set the drive frequency. Near resonance the amplitude climbs smoothly and takes about Q cycles to do it. Slightly off resonance with high Q, the transient beats against the steady state before it dies." %}

A sharp resonance is a slow one. The peak height is $Q$ and the transient decays as $e^{-\gamma t}$ with $1/\gamma = 2Q/\omega_0$, or $Q/\pi$ periods. An oscillator that discriminates finely between frequencies needs many cycles to do so.

The main features of **resonance**:

- The amplitude peaks at $\omega_r = \sqrt{\omega_0^2 - 2\gamma^2}$, slightly below $\omega_0$. For light damping the peak amplitude is about $Q$ times the static displacement $F_0/k$.
- The absorbed power peaks exactly at $\omega_0$. Its full width at half maximum is $\Delta\omega = 2\gamma$, so $Q = \omega_0/\Delta\omega$: a high-$Q$ oscillator is a sharp frequency filter. This is the operating principle of radio tuners and quartz clocks.
- The phase lag $\delta$ rises from 0 (response in step with the drive, far below resonance) through $\pi/2$ at $\omega_0$ to $\pi$ (response opposite to the drive, far above resonance).

Engineers keep structural natural frequencies away from excitation frequencies for this reason. London's Millennium Bridge showed a subtler case in 2000: walkers adjusted their balance to a slight sway, and in doing so acted as negative damping, so the sway grew once the crowd was large enough. **Parametric resonance** needs no direct push at all. Changing a *parameter*, such as a pendulum's length, at twice the natural frequency pumps energy into an oscillation that has already begun. This is how a child standing on a swing builds amplitude by crouching and rising.

## Coupled Oscillators and Normal Modes

### Two Coupled Masses

Two equal masses $m$ are each attached to a wall by a spring of stiffness $k$ and to each other by a coupling spring $k_c$. With displacements $x_1, x_2$:

$$
\begin{aligned}
m\ddot{x}_1 &= -kx_1 - k_c(x_1 - x_2),\\
m\ddot{x}_2 &= -kx_2 - k_c(x_2 - x_1).
\end{aligned}
$$

Adding and subtracting decouples the equations:

$$
\begin{aligned}
\eta_+ &= x_1 + x_2: \qquad m\ddot{\eta}_+ = -k\,\eta_+,\\
\eta_- &= x_1 - x_2: \qquad m\ddot{\eta}_- = -(k + 2k_c)\,\eta_-.
\end{aligned}
$$

These combinations are the **normal modes**, each an independent harmonic oscillator:

| Mode | Motion | Frequency | Coupling spring |
|------|--------|-----------|-----------------|
| Symmetric ($\eta_+$) | Masses move together | $\omega_+ = \sqrt{k/m}$ | Never stretched |
| Antisymmetric ($\eta_-$) | Masses move oppositely | $\omega_- = \sqrt{(k + 2k_c)/m}$ | Maximally stretched |

Any motion is a superposition of the two modes. Displace only one mass and both modes are excited equally. They start in step, drift apart because their frequencies differ, and once they are half a cycle apart the motion belongs entirely to the other mass. The energy passes back and forth at the difference frequency $\omega_- - \omega_+$. These are **beats**.

<figure class="fig">
<svg viewBox="0 0 720 350" role="img" aria-label="Two masses joined by a weak spring, and their displacements against time showing energy passing from one to the other and back">
  <path class="edge" d="M110 24L110 72"/>
  <path class="edge" d="M610 24L610 72"/>
  <path class="edge" d="M110 48L120 48L126.7 56L133.3 40L140 56L146.7 40L153.3 56L160 40L166.7 56L173.3 40L180 56L186.7 40L193.3 56L200 40L206.7 56L213.3 40L220 56L226.7 40L233.3 56L240 48L250 48"/>
  <path class="edge" d="M290 48L300 48L306.7 53L313.3 43L320 53L326.7 43L333.3 53L340 43L346.7 53L353.3 43L360 53L366.7 43L373.3 53L380 43L386.7 53L393.3 43L400 53L406.7 43L413.3 53L420 48L430 48"/>
  <path class="edge" d="M470 48L480 48L486.7 56L493.3 40L500 56L506.7 40L513.3 56L520 40L526.7 56L533.3 40L540 56L546.7 40L553.3 56L560 40L566.7 56L573.3 40L580 56L586.7 40L593.3 56L600 48L610 48"/>
  <rect class="w1" x="250" y="28" width="40" height="40" rx="4"/>
  <rect class="w2" x="430" y="28" width="40" height="40" rx="4"/>
  <text x="270" y="53" class="ti" text-anchor="middle">m</text>
  <text x="450" y="53" class="ti" text-anchor="middle">m</text>
  <text x="180" y="30" class="ti" text-anchor="middle">k</text>
  <text x="540" y="30" class="ti" text-anchor="middle">k</text>
  <text x="360" y="30" class="ti" text-anchor="middle">k<tspan dy="4" font-size="11">c</tspan> = k/10</text>
  <path class="grid" d="M52 147.5L702 147.5"/>
  <path class="s1" d="M52 104.3L52.5 104.7L53.3 106.5L54.8 114.4L56.3 127L59.8 163.9L61.3 177.5L62.8 186.6L63.5 189.2L64.3 190.2L64.8 190.1L65.5 188.5L67 181.2L68.8 166.7L73.5 119.5L75.3 109.1L76 106.8L76.8 106.1L77.3 106.4L78 108.1L79.5 115.7L81 127.6L85.8 173.1L87.5 183.5L88.3 185.8L89 186.8L89.5 186.6L90.3 185.2L91.8 178.5L93.3 167.5L96.8 135L98.3 123L100 113.8L100.8 111.8L101.5 111.2L102.3 111.8L103 113.8L104.5 121.1L106 131.9L109.5 161.6L111 171.7L112.5 178.2L113.3 179.7L113.8 180.1L114.5 179.7L115.3 178.1L117 170.5L121.8 136.2L123.5 125.8L125 120.6L125.8 119.4L126.3 119.2L127 119.8L127.8 121.3L129.3 127L134 156.1L135.8 165L137.3 169.6L138 170.6L138.5 170.8L139.3 170.5L140 169.3L141.5 164.7L146.3 141.4L148 134.3L149.5 130.6L150 130L150.8 129.6L151.5 129.8L152.3 130.7L153.8 134.1L158.3 150.5L160 155.9L161.5 158.7L162.3 159.4L163 159.7L164.3 159.1L165.8 157L170.3 146.6L171.8 143.7L173.3 141.9L174.5 141.2L175.5 141.3L176.8 141.9L181.5 146.9L182.8 147.9L184.1 148.4L185.1 148.5L186.3 148.3L191.1 146.4L192.3 146.3L193.3 146.6L195.3 148L200.1 153.3L201.6 154L202.8 153.9L204.3 152.7L205.8 150.3L210.3 139.6L211.8 136.7L213.3 135.2L214.1 135L214.6 135.2L215.3 135.9L216.1 137.1L217.6 140.7L222.3 158.3L223.8 162.8L225.3 165.3L226.1 165.7L226.6 165.6L227.3 164.8L228.1 163.3L229.6 158.6L234.3 135L235.8 128.7L237.3 124.8L238.1 124L238.6 124L239.3 124.6L240.1 126.1L241.8 132.7L246.6 162L248.3 170.9L249.8 175.2L250.6 175.9L251.1 175.9L251.8 174.9L252.6 172.8L254.1 166L258.8 131.6L260.3 122.3L261.8 116.3L262.6 115L263.1 114.7L263.8 115.3L264.6 117.1L266.3 125.4L267.8 136.4L271.3 166.2L272.8 176.3L274.3 182.5L275.1 183.8L275.6 183.9L276.3 183.1L277.1 180.9L278.8 171.2L283.6 128.5L285.1 117.2L286.6 110L287.3 108.4L287.8 108.1L288.6 108.8L289.3 111L291.1 121L295.8 166.3L297.6 180.3L299.1 187.4L299.8 188.8L300.3 189L301.1 188L301.8 185.5L303.6 174.5L308.3 127L309.8 114.6L311.3 106.8L312.1 105L312.6 104.7L313.1 105.1L313.9 106.9L315.4 114.8L316.9 127.4L320.4 164.3L321.9 177.9L323.4 187.1L324.1 189.6L324.9 190.7L325.4 190.5L326.1 188.9L327.6 181.4L329.4 166.7L334.1 118.5L335.9 107.8L336.6 105.6L337.4 104.8L337.9 105.2L338.6 106.9L340.1 114.8L341.6 127.2L346.4 174.5L348.1 185.4L348.9 187.8L349.6 188.8L350.1 188.7L350.9 187.2L352.4 180L353.9 168.4L358.9 121L360.6 111.1L361.4 109L362.1 108.3L362.6 108.7L363.4 110.3L364.9 117.4L366.4 128.7L371.1 171.1L372.9 180.6L373.6 182.8L374.4 183.6L375.1 183.2L375.9 181.5L377.6 173L382.4 134.4L384.1 122.7L385.6 116.6L386.4 115.3L386.9 115.1L387.6 115.7L388.4 117.4L389.9 124L394.6 157.9L396.4 168.4L397.9 173.9L398.6 175.2L399.1 175.5L399.9 175.1L400.6 173.8L402.1 168.3L403.6 160.2L407.1 138.2L408.6 130.7L410.1 125.9L410.9 124.7L411.6 124.4L412.4 124.9L413.1 126.2L414.6 131L419.1 153L420.9 160.2L422.4 164L423.1 164.9L423.9 165.2L424.4 165L425.1 164.2L426.6 161L431.4 144.1L432.9 139.6L434.4 136.7L435.1 135.9L435.9 135.6L437.1 136.1L438.6 138L443.2 148.2L444.7 151L446.2 152.8L447.7 153.5L448.7 153.4L449.9 152.7L454.4 148.2L456.7 146.8L457.7 146.7L458.9 146.8L463.9 148.8L465.2 148.8L466.2 148.5L468.2 147L473.2 141.4L474.7 140.7L475.9 140.9L477.2 142L478.7 144.4L483.2 155.3L484.7 158.4L486.2 160L486.9 160.2L487.4 160.1L488.2 159.5L488.9 158.4L490.4 154.8L495.2 136.9L496.7 132.3L498.2 129.5L498.9 129.1L499.4 129.1L500.2 129.8L500.9 131.2L502.7 136.8L507.4 160.8L508.9 167L510.4 170.6L511.2 171.3L511.7 171.2L512.4 170.4L513.2 168.7L514.9 161.8L519.7 132.1L521.2 124.4L522.4 120.3L523.2 119.1L523.7 118.8L524.2 119L524.9 120.2L526.4 125.6L528.2 136.1L532.9 170.8L534.7 178.5L535.4 180.1L536.2 180.5L536.9 179.7L537.7 177.7L539.4 168.8L544.2 129.7L545.7 119.2L547.2 112.7L547.9 111.2L548.4 110.9L549.2 111.6L549.9 113.6L551.7 122.9L556.7 167.7L558.2 178.8L559.7 185.5L560.4 186.8L560.9 187L561.7 186L562.4 183.6L564.2 173.1L568.9 127.4L570.4 115.4L571.9 107.9L572.7 106.2L573.2 105.9L573.7 106.3L574.5 108.1L576 115.8L577.5 128.2L581 164.4L582.5 177.8L584 186.8L584.7 189.3L585.5 190.3L586 190.1L586.7 188.5L588.2 181L590 166.3L594.7 118L596.2 108.4L597 105.7L597.7 104.4L598 104.3L598.5 104.7L599.2 106.5L600.7 114.5L602.2 127.2L607 175.5L608.7 186.6L609.5 189.1L610.2 190.1L610.7 190L611.5 188.4L613 181L614.7 166.5L619.5 119.5L621 110.2L621.7 107.5L622.5 106.3L623 106.3L623.7 107.6L625.2 114.3L627 127.9L631.7 173L633.5 183.3L634.2 185.6L635 186.5L635.5 186.3L636.2 184.9L637.7 178.2L639.2 167.2L642.7 135L644.2 123.1L645.7 114.9L646.5 112.6L647.2 111.6L647.7 111.6L648.5 112.7L650 118.5L651.7 130.2L656.5 168.6L658 176.2L658.7 178.5L659.5 179.6L660.2 179.6L661 178.4L662.5 172.8L664 163.8L668.7 130L670.2 123.1L671 121L671.7 119.8L672.5 119.8L673.2 120.7L674.7 125.2L676.2 132.7L681 161.4L682.5 167.3L683.2 169.1L684 170.2L684.7 170.3L685.5 169.7L687 166.1L688.5 160.1L693 138.2L694.2 133.8L695.5 131.1L696.2 130.3L697 130.1L697.7 130.6L698.5 131.6L700 135.3L702 142.2"/>
  <text x="40" y="152.5" class="ti" text-anchor="end">x₁</text>
  <path class="axis dash" d="M52 104.3L59.3 104.5L66.5 104.9L73.8 105.7L81.3 106.8L88.8 108.1L96.3 109.8L104 111.9L111.8 114.2L127.3 119.6L144 126.4L161.5 134.4L188.3 147.5L212.6 135.5L230.3 127.3L246.6 120.6L261.8 115.1L269.3 112.7L276.8 110.7L284.1 108.9L291.3 107.4L298.3 106.3L305.3 105.4L312.4 104.7L319.4 104.4L326.9 104.3L334.6 104.6L342.1 105.2L349.9 106.2L357.6 107.4L365.6 109.1L373.6 111.1L381.6 113.4L389.6 116L397.9 118.9L415.1 125.9L433.9 134.4L460.7 147.5L483.9 136L501.2 128L516.7 121.5L531.2 116.1L545.4 111.7L559.2 108.3L565.9 107L572.7 106L579.5 105.2L586 104.7L592.7 104.4L599.2 104.3L606 104.6L612.7 105L619.5 105.8L626.2 106.8L633.2 108.1L640.2 109.6L654.2 113.4L669 118.4L684.7 124.7L702 132.4"/>
  <path class="axis dash" d="M52 190.7L59.3 190.5L66.5 190.1L73.8 189.3L81.3 188.2L88.8 186.9L96.3 185.2L104 183.1L111.8 180.8L127.3 175.4L144 168.6L161.5 160.6L188.3 147.5L212.6 159.5L230.3 167.7L246.6 174.4L261.8 179.9L269.3 182.3L276.8 184.3L284.1 186.1L291.3 187.6L298.3 188.7L305.3 189.6L312.4 190.3L319.4 190.6L326.9 190.7L334.6 190.4L342.1 189.8L349.9 188.8L357.6 187.6L365.6 185.9L373.6 183.9L381.6 181.6L389.6 179L397.9 176.1L415.1 169.1L433.9 160.6L460.7 147.5L483.9 159L501.2 167L516.7 173.5L531.2 178.9L545.4 183.3L559.2 186.7L565.9 188L572.7 189L579.5 189.8L586 190.3L592.7 190.6L599.2 190.7L606 190.4L612.7 190L619.5 189.2L626.2 188.2L633.2 186.9L640.2 185.4L654.2 181.6L669 176.6L684.7 170.3L702 162.6"/>
  <path class="grid" d="M52 257.5L702 257.5"/>
  <path class="s2" d="M52 257.5L54.3 256.9L58.8 254.2L60 253.9L61.3 254.2L62.5 255.1L64 256.9L69.3 265.5L70.8 266.8L72 266.8L73.5 265.4L75 262.5L79.8 248.3L81.3 244.6L82.8 242.5L83.5 242.3L84 242.4L84.8 243.1L85.5 244.4L87 248.5L91.8 269L93.3 274.4L94.8 277.7L95.5 278.3L96 278.3L96.8 277.6L97.5 276.2L99.3 270.1L104 243.6L105.5 236.7L107 232.4L107.8 231.6L108.3 231.6L109 232.3L109.8 234L111.5 241.2L116.3 273.1L117.8 281.6L119.3 286.8L120 288L120.5 288.1L121.3 287.4L122 285.6L123.8 277.4L128.5 240.7L130.3 229.5L131.8 224L132.5 222.9L133 222.9L133.8 224L134.5 226.2L136 234.2L137.5 245.7L141 276.9L142.5 287.5L144 293.9L144.8 295.3L145.3 295.4L146 294.5L146.8 292.2L148.5 282.2L153.3 238L154.8 226.3L156.3 219L157 217.3L157.5 217L157.8 217.1L158.5 218.3L159.3 221L160.8 230.2L165.5 276.5L167.3 290.8L168.8 298L169.5 299.5L170 299.7L170.8 298.7L171.5 296.1L173 287L174.5 273.6L178 237L179.5 224.4L181 216.5L181.8 214.8L182.3 214.4L183.1 215.2L183.8 217.5L185.6 228.3L190.3 276.7L192.1 291.4L193.6 298.8L194.3 300.4L194.8 300.5L195.3 300L196.1 298L197.6 289.6L199.1 276.7L203.8 228.9L205.3 219.4L206.1 216.7L206.8 215.4L207.1 215.3L207.6 215.7L208.3 217.4L209.8 225.1L211.3 237.4L216.1 283.9L217.8 294.5L218.6 296.9L219.3 297.9L219.8 297.7L220.6 296.3L222.1 289.3L223.6 278L228.6 232L230.1 223.4L230.8 220.9L231.6 219.8L232.1 219.8L232.8 220.9L234.3 227L236.1 239.3L240.8 279.9L242.6 289.1L243.3 291.1L244.1 292L244.6 291.8L245.3 290.6L246.8 284.6L248.3 275.1L253.1 238.4L254.8 230L255.6 228L256.3 227.1L256.8 227.2L257.6 228.1L259.1 233L260.6 241.2L264.1 265.4L265.6 274.3L267.1 280.5L267.8 282.3L268.6 283.2L269.1 283.2L269.8 282.5L271.3 278.6L272.8 271.8L277.8 244.5L279.3 239.3L280.1 237.8L280.8 237L281.3 237L282.1 237.4L283.6 240.5L285.1 245.7L289.8 266L291.6 270.7L292.3 271.8L293.1 272.4L293.6 272.5L294.3 272.1L295.8 269.9L297.3 266.2L301.8 252.9L303.3 250L304.8 248.5L306.1 248.5L307.6 249.6L309.1 251.7L313.1 258.3L314.4 259.7L315.6 260.5L316.9 260.8L318.1 260.6L322.6 258L324.9 257.5L326.9 258.1L330.9 260.7L332.9 261.3L334.4 260.9L335.9 259.6L337.6 257.1L341.9 249.7L343.1 248.3L344.4 247.8L345.1 248L345.9 248.6L347.4 251L349.1 255.4L353.6 269.3L355.1 272.1L356.4 273L357.1 272.8L357.9 272L359.4 268.6L361.1 262.3L365.6 242.4L367.1 238.1L367.9 236.9L368.6 236.5L369.4 236.7L370.1 237.8L371.6 242.2L373.4 250.4L376.6 269.5L378.1 277L379.6 282L380.4 283.3L381.1 283.7L381.6 283.4L382.4 282.2L383.9 277L385.6 267.1L390.4 235.1L391.9 228.9L392.6 227.3L393.4 226.7L394.1 227.2L394.9 228.9L396.6 236.8L398.1 247.1L401.6 275.4L403.1 285L404.6 290.9L405.4 292.2L405.9 292.3L406.6 291.4L407.4 289.3L409.1 280L413.9 239L415.4 228.1L416.9 221.3L417.6 219.7L418.1 219.4L418.9 220.1L419.6 222.2L421.4 231.9L426.1 276L427.9 289.6L429.4 296.5L430.1 297.9L430.6 298.1L431.4 297.1L432.1 294.6L433.9 283.9L438.6 237.2L440.1 224.9L441.6 217.3L442.4 215.5L442.9 215.2L443.7 216L444.4 218.3L446.2 229L450.9 276.9L452.7 291.5L454.2 298.9L454.9 300.4L455.4 300.6L456.2 299.5L456.9 296.9L458.4 287.6L459.9 274L463.4 237.1L464.9 224.4L466.4 216.6L467.2 214.8L467.7 214.5L468.4 215.3L469.2 217.6L470.9 228.3L475.7 276.2L477.4 290.6L478.9 297.9L479.7 299.4L480.2 299.6L480.7 299.1L481.4 297L482.9 288.9L484.4 276.3L489.2 230.2L490.7 221.1L491.4 218.5L492.2 217.3L492.7 217.3L493.4 218.5L494.9 225L496.7 238.2L501.4 282.1L503.2 292.1L503.9 294.3L504.7 295.2L505.2 295L505.9 293.6L507.4 287.2L508.9 276.6L512.4 245.7L513.9 234.3L515.4 226.5L516.2 224.3L516.9 223.3L517.4 223.3L518.2 224.3L519.7 229.9L521.4 241L526.2 277.2L527.7 284.4L528.4 286.6L529.2 287.6L529.7 287.7L530.4 286.9L531.9 282.3L533.7 272.8L538.4 241.4L540.2 234.3L540.9 232.7L541.7 232L542.2 232.1L542.9 232.9L544.4 237.1L545.9 244L550.7 269.9L552.4 275.8L553.2 277.2L553.9 277.8L554.4 277.8L555.2 277.2L556.7 273.9L558.2 268.6L562.9 248.7L564.4 244.8L565.2 243.6L565.9 242.9L566.4 242.8L567.2 243.1L568.7 245.1L570.2 248.7L574.7 261.7L576.2 264.6L577.7 266.1L579 266.3L580.5 265.3L582 263.3L586 256.9L587.2 255.5L588.5 254.7L589.5 254.4L590.7 254.6L595.5 257.1L597.7 257.5L600 256.7L604.2 253.8L606 253.4L607.5 254L609 255.4L610.5 257.7L614.7 265.4L616 266.9L617.2 267.4L618 267.3L618.7 266.7L620.2 264.4L622 260L626.7 245.2L628.2 242.5L629 241.9L629.5 241.7L630.2 242.1L631 243L632.5 246.6L634 252.1L638.7 273.2L640.2 277.4L641 278.4L641.7 278.8L642.5 278.4L643.2 277.1L644.7 272.5L646.2 265.3L651 238.3L652.5 233L653.2 231.6L654 231.1L654.5 231.3L655.2 232.4L656.7 237.3L658.5 247L662 271.8L663.5 280.8L665 286.7L665.7 288.1L666.5 288.5L667.2 287.7L668 285.9L669.7 277.5L674.5 240.4L676 230.5L677.5 224.2L678.2 222.8L678.7 222.5L679.5 223.2L680.2 225.1L682 234.1L687 277.1L688.5 287.8L690 294.2L690.7 295.6L691.2 295.7L692 294.7L692.7 292.4L694.2 284L695.7 271.7L699.7 233.5L701 224.5L702 219.6"/>
  <text x="40" y="262.5" class="ti" text-anchor="end">x₂</text>
  <path class="axis dash" d="M52 257.5L75.3 246.1L92.5 238L108 231.5L122.5 226.1L136.8 221.7L150.5 218.3L157.3 217L164 216L170.8 215.2L177.3 214.7L185.3 214.3L193.3 214.4L201.3 214.8L209.3 215.6L217.3 216.7L225.6 218.3L233.8 220.2L242.3 222.5L250.8 225.1L259.3 228L268.3 231.5L277.6 235.3L297.3 244.2L324.4 257.5L347.4 246.2L362.9 239L377.4 232.7L390.9 227.5L404.4 223.1L417.1 219.6L429.6 217L441.9 215.3L450.4 214.6L458.9 214.3L467.4 214.5L475.9 215L484.4 215.9L493.2 217.3L501.9 219.1L510.7 221.3L519.4 223.9L528.4 226.9L537.9 230.4L547.7 234.3L557.7 238.7L568.4 243.6L596.7 257.4L619.2 246.5L632 240.5L644.7 234.8L656.7 230L668.5 225.7L680 222.1L691 219.3L702 217.1"/>
  <path class="axis dash" d="M52 257.5L75.3 268.9L92.5 277L108 283.5L122.5 288.9L136.8 293.3L150.5 296.7L157.3 298L164 299L170.8 299.8L177.3 300.3L185.3 300.7L193.3 300.6L201.3 300.2L209.3 299.4L217.3 298.3L225.6 296.7L233.8 294.8L242.3 292.5L250.8 289.9L259.3 287L268.3 283.5L277.6 279.7L297.3 270.8L324.4 257.5L347.4 268.8L362.9 276L377.4 282.3L390.9 287.5L404.4 291.9L417.1 295.4L429.6 298L441.9 299.7L450.4 300.4L458.9 300.7L467.4 300.5L475.9 300L484.4 299.1L493.2 297.7L501.9 295.9L510.7 293.7L519.4 291.1L528.4 288.1L537.9 284.6L547.7 280.7L557.7 276.3L568.4 271.4L596.7 257.6L619.2 268.5L632 274.5L644.7 280.2L656.7 285L668.5 289.3L680 292.9L691 295.7L702 297.9"/>
  <text x="52" y="323" class="t2" text-anchor="middle">0</text>
  <text x="182" y="323" class="t2" text-anchor="middle">5</text>
  <text x="312" y="323" class="t2" text-anchor="middle">10</text>
  <text x="442" y="323" class="t2" text-anchor="middle">15</text>
  <text x="572" y="323" class="t2" text-anchor="middle">20</text>
  <text x="702" y="323" class="t2" text-anchor="middle">25</text>
  <path class="axis" d="M52 305L702 305"/>
  <path class="axis" d="M52 210L52 305"/>
  <text x="377" y="342" class="t2" text-anchor="middle">time  (periods of one uncoupled mass)</text>
</svg>
<figcaption>Two equal masses joined by a weak spring (<i>k<sub>c</sub></i> = <i>k</i>/10). Only the first is displaced at the start. After 5.2 periods all the energy has moved to the second, and it then returns.</figcaption>
</figure>

The same mathematics with probability amplitudes in place of displacements describes a quantum two-level system, and it is the basis of [neutrino oscillation](../nuclear-and-particle/particle.html).

### The General Eigenvalue Problem

For $N$ coupled oscillators with mass matrix $\mathbf{M}$ and stiffness matrix $\mathbf{K}$ (obtained by expanding the Lagrangian to second order about equilibrium, see [Small Oscillations](lagrangian-hamiltonian.html#small-oscillations)):

$$
\mathbf{M}\ddot{\mathbf{x}} = -\mathbf{K}\mathbf{x}.
$$

The trial solution $\mathbf{x} = \mathbf{a}\,e^{i\omega t}$ turns this into the generalized eigenvalue problem

$$
\left(\mathbf{K} - \omega^2\mathbf{M}\right)\mathbf{a} = 0, \qquad \det\left(\mathbf{K} - \omega^2\mathbf{M}\right) = 0.
$$

Because $\mathbf{M}$ and $\mathbf{K}$ are real and symmetric with $\mathbf{M}$ positive definite, there are $N$ real values of $\omega_n^2$ and $N$ mode shapes $\mathbf{a}_n$, orthogonal with respect to $\mathbf{M}$. If $\mathbf{K}$ is also positive definite the equilibrium is stable and every $\omega_n$ is real. Every motion is a superposition of these $N$ independent oscillators, so solving the coupled problem reduces to diagonalizing a matrix. This procedure underlies molecular vibrational spectroscopy and structural finite-element modal analysis.

### From a Chain to a Continuum

Line up many identical masses $m$ at spacing $a$, connected by springs $k$. The $n$-th displacement $u_n$ obeys

$$
m\ddot{u}_n = k(u_{n+1} - u_n) - k(u_n - u_{n-1}) = k(u_{n+1} - 2u_n + u_{n-1}).
$$

Traveling-wave solutions $u_n = A\,e^{i(qna - \omega t)}$ exist when

$$
\omega(q) = 2\sqrt{\frac{k}{m}}\,\left|\sin\frac{qa}{2}\right|.
$$

<figure class="fig">
<svg viewBox="0 0 720 350" role="img" aria-label="Dispersion relation of a chain of masses and springs, bending away from the straight continuum line, with snapshots of three waves">
  <path class="grid" d="M60 34L60 294"/>
  <text x="60" y="312" class="t2" text-anchor="middle">−π/a</text>
  <path class="grid" d="M155 34L155 294"/>
  <text x="155" y="312" class="t2" text-anchor="middle">−π/2a</text>
  <path class="grid" d="M250 34L250 294"/>
  <text x="250" y="312" class="t2" text-anchor="middle">0</text>
  <path class="grid" d="M345 34L345 294"/>
  <text x="345" y="312" class="t2" text-anchor="middle">π/2a</text>
  <path class="grid" d="M440 34L440 294"/>
  <text x="440" y="312" class="t2" text-anchor="middle">π/a</text>
  <path class="grid" d="M60 294L440 294"/>
  <text x="53" y="298" class="t2" text-anchor="end">0</text>
  <path class="grid" d="M60 175.8L440 175.8"/>
  <text x="53" y="179.8" class="t2" text-anchor="end">1</text>
  <path class="grid" d="M60 57.6L440 57.6"/>
  <text x="53" y="61.6" class="t2" text-anchor="end">2</text>
  <path class="axis" d="M60 294L440 294"/>
  <path class="axis" d="M60 34L60 294"/>
  <text x="250" y="331" class="t2" text-anchor="middle">wavenumber q</text>
  <text x="56" y="25" class="t2">frequency ω  (units of √(k/m))</text>
  <path class="edge dash" d="M250 294L379.2 41.5"/>
  <path class="edge dash" d="M120.8 41.5L250 294"/>
  <path class="s1" d="M60 57.6L65.1 57.8L70.2 58.5L75.3 59.5L80.3 61L85.4 62.8L90.5 65.1L95.6 67.8L100.7 70.9L105.8 74.3L110.8 78.2L115.9 82.4L122.3 88.3L127.4 93.3L132.4 98.8L137.5 104.5L143.9 112.2L154 125.6L165.5 142L176.9 159.7L189.6 180.9L202.3 203.3L215.1 226.7L229 253.2L249.4 292.8L250.6 292.8L272.2 250.8L287.5 221.9L301.5 196.4L314.2 174.4L325.6 155.7L337.1 138.2L347.2 123.8L357.4 110.7L363.7 103.1L368.8 97.4L373.9 92L379 87.1L384.1 82.4L389.2 78.2L394.2 74.3L399.3 70.9L404.4 67.8L409.5 65.1L414.6 62.8L419.7 61L424.7 59.5L429.8 58.5L434.9 57.8L440 57.6"/>
  <text x="253.8" y="78.9" class="t2" text-anchor="middle">continuum:</text>
  <text x="253.8" y="94.9" class="t2" text-anchor="middle">ω = c|q|</text>
  <text x="480" y="48" class="t2">the masses at one instant</text>
  <path class="axis dash" d="M482 76L487.3 76.2L493.4 76.9L498.7 78L504.8 79.6L511.9 82L518.9 84.8L547 97.9L554.1 100.8L560.2 103.1L567.2 105.3L573.4 106.7L580.4 107.7L586.6 108L591.8 107.8L598 107.1L604.1 105.9L610.3 104.3L616.4 102.2L623.5 99.4L652.5 86L658.6 83.3L664.8 81L671.8 78.8L678.8 77.2L685.8 76.3L692 76"/>
  <path class="grid" d="M482 92L692 92"/>
  <circle class="f1" cx="482" cy="76" r="4"/>
  <circle class="f1" cx="499.5" cy="78.1" r="4"/>
  <circle class="f1" cx="517" cy="84" r="4"/>
  <circle class="f1" cx="534.5" cy="92" r="4"/>
  <circle class="f1" cx="552" cy="100" r="4"/>
  <circle class="f1" cx="569.5" cy="105.9" r="4"/>
  <circle class="f1" cx="587" cy="108" r="4"/>
  <circle class="f1" cx="604.5" cy="105.9" r="4"/>
  <circle class="f1" cx="622" cy="100" r="4"/>
  <circle class="f1" cx="639.5" cy="92" r="4"/>
  <circle class="f1" cx="657" cy="84" r="4"/>
  <circle class="f1" cx="674.5" cy="78.1" r="4"/>
  <circle class="f1" cx="692" cy="76" r="4"/>
  <text x="482" y="128">λ = 12a: sound</text>
  <path class="axis dash" d="M482 164L483.8 164.2L486.4 165.2L488.2 166.4L490.8 168.7L495.2 174L504.8 187.4L507.5 190.5L509.2 192.3L511.9 194.3L513.6 195.3L515.4 195.8L517.1 196L518.9 195.8L520.7 195.1L522.4 194.1L525.1 192L526.8 190.2L529.4 187L538.2 174.7L542.6 169.3L545.3 166.8L547 165.6L548.8 164.7L550.5 164.1L552.3 164L554.9 164.5L556.7 165.4L559.3 167.3L561.1 169L563.7 172.1L573.4 185.5L577.8 190.8L580.4 193.3L582.2 194.5L584.8 195.7L586.6 196L588.3 195.9L591 195L593.6 193.3L596.2 190.8L600.6 185.5L610.3 172.1L612.9 169L614.7 167.3L617.3 165.4L619.9 164.3L621.7 164L624.3 164.4L626.1 165.1L627.9 166.2L629.6 167.6L632.3 170.3L635.8 174.7L644.6 187L647.2 190.2L648.9 192L651.6 194.1L653.3 195.1L655.1 195.8L656.9 196L658.6 195.8L660.4 195.3L662.1 194.3L664.8 192.3L666.5 190.5L669.2 187.4L678.8 174L683.2 168.7L685.8 166.4L687.6 165.2L690.2 164.2L692 164"/>
  <path class="grid" d="M482 180L692 180"/>
  <circle class="f1" cx="482" cy="164" r="4"/>
  <circle class="f1" cx="499.5" cy="180" r="4"/>
  <circle class="f1" cx="517" cy="196" r="4"/>
  <circle class="f1" cx="534.5" cy="180" r="4"/>
  <circle class="f1" cx="552" cy="164" r="4"/>
  <circle class="f1" cx="569.5" cy="180" r="4"/>
  <circle class="f1" cx="587" cy="196" r="4"/>
  <circle class="f1" cx="604.5" cy="180" r="4"/>
  <circle class="f1" cx="622" cy="164" r="4"/>
  <circle class="f1" cx="639.5" cy="180" r="4"/>
  <circle class="f1" cx="657" cy="196" r="4"/>
  <circle class="f1" cx="674.5" cy="180" r="4"/>
  <circle class="f1" cx="692" cy="164" r="4"/>
  <text x="482" y="216">λ = 4a</text>
  <path class="axis dash" d="M482 252L482.9 252.2L483.8 252.8L484.6 253.8L486.4 256.7L488.2 260.8L493.4 275.4L496.1 281L497.8 283.3L498.7 283.8L499.6 284L500.5 283.8L501.3 283.1L502.2 282.1L504 279.1L505.7 275L511.9 258.3L513.6 254.8L514.5 253.6L515.4 252.7L516.3 252.1L517.1 252L518 252.3L518.9 252.9L520.7 255.3L523.3 261.2L527.7 273.5L530.3 279.7L532.1 282.5L533 283.4L533.8 283.9L534.7 284L535.6 283.7L536.5 283L537.4 281.9L539.1 278.8L540.9 274.6L546.1 260.1L547.9 256.1L548.8 254.6L550.5 252.5L551.4 252.1L552.3 252L553.2 252.4L554.1 253.1L554.9 254.2L556.7 257.3L558.4 261.6L563.7 276.1L565.5 280L567.2 282.7L568.1 283.5L569 283.9L569.9 284L570.7 283.6L571.6 282.9L572.5 281.7L574.3 278.5L576 274.2L580.4 262L583 255.9L584.8 253.2L585.7 252.4L586.6 252L587.4 252L588.3 252.4L589.2 253.2L590.1 254.4L591.8 257.7L593.6 262L598 274.2L600.6 280.3L602.4 282.9L603.3 283.6L604.1 284L605 283.9L605.9 283.5L606.8 282.7L608.5 280L611.2 273.9L616.4 259.3L618.2 255.6L619.9 253.1L620.8 252.4L621.7 252L622.6 252.1L623.5 252.5L624.3 253.4L625.2 254.6L627 258L628.7 262.3L633.1 274.6L635.8 280.5L637.5 283L638.4 283.7L639.3 284L640.2 283.9L641 283.4L641.9 282.5L643.7 279.7L646.3 273.5L650.7 261.2L653.3 255.3L655.1 252.9L656 252.3L656.9 252L657.7 252.1L658.6 252.7L659.5 253.6L660.4 254.8L662.1 258.3L668.3 275L670 279.1L671.8 282.1L672.7 283.1L673.5 283.8L674.4 284L675.3 283.8L676.2 283.3L677.9 281L680.6 275.4L685.8 260.8L687.6 256.7L689.4 253.8L690.2 252.8L691.1 252.2L692 252"/>
  <path class="grid" d="M482 268L692 268"/>
  <circle class="f1" cx="482" cy="252" r="4"/>
  <circle class="f1" cx="499.5" cy="284" r="4"/>
  <circle class="f1" cx="517" cy="252" r="4"/>
  <circle class="f1" cx="534.5" cy="284" r="4"/>
  <circle class="f1" cx="552" cy="252" r="4"/>
  <circle class="f1" cx="569.5" cy="284" r="4"/>
  <circle class="f1" cx="587" cy="252" r="4"/>
  <circle class="f1" cx="604.5" cy="284" r="4"/>
  <circle class="f1" cx="622" cy="252" r="4"/>
  <circle class="f1" cx="639.5" cy="284" r="4"/>
  <circle class="f1" cx="657" cy="252" r="4"/>
  <circle class="f1" cx="674.5" cy="284" r="4"/>
  <circle class="f1" cx="692" cy="252" r="4"/>
  <text x="482" y="304">λ = 2a: neighbors opposite</text>
  <circle class="f2" cx="281.7" cy="232.8" r="4.5"/>
  <circle class="f2" cx="345" cy="126.9" r="4.5"/>
  <circle class="f2" cx="440" cy="57.6" r="4.5"/>
</svg>
<figcaption>Dispersion of a mass-spring chain. Long waves follow the straight line of the continuous wave equation. As the wavelength approaches 2<i>a</i> the curve flattens, the group velocity (its slope) falls to zero, and the wave stands still. Orange dots mark the three waves drawn on the right.</figcaption>
</figure>

This **dispersion relation** has three notable features:

- **Long wavelengths** ($qa \ll 1$): $\omega \approx a\sqrt{k/m}\,|q|$, so all long waves travel at the same speed $c = a\sqrt{k/m}$. This is sound.
- **Short wavelengths**: the curve bends over and $\omega$ saturates at $2\sqrt{k/m}$. The group velocity $d\omega/dq = a\sqrt{k/m}\cos(qa/2)$ falls to zero at $q = \pi/a$, where the wave becomes a standing wave.
- **Periodicity**: $q$ and $q + 2\pi/a$ describe the same motion of the masses, so only $-\pi/a < q \le \pi/a$ (the first **Brillouin zone**) is physically distinct. There are no waves shorter than $2a$.

In the limit $a \to 0$ with the long-wavelength speed held fixed, $u_{n+1} - 2u_n + u_{n-1} \approx a^2\,\partial^2 u/\partial x^2$ and the chain becomes the continuous wave equation. The quantized normal modes of a crystal lattice are **phonons**; see [Lattice Dynamics & Phonons](../condensed-matter/lattice-dynamics.html).

## The Wave Equation

The continuum limit of the chain, and the small-amplitude motion of a stretched string, an air column, or an electromagnetic field in vacuum, is governed by the **wave equation**:

$$
\frac{\partial^2 y}{\partial t^2} = v^2\,\frac{\partial^2 y}{\partial x^2}.
$$

### Derivation for a String

Consider an element of a string with tension $\mathcal{T}$ and linear mass density $\mu$ between $x$ and $x + dx$. For small slopes, the vertical component of tension at each end is $\mathcal{T}\,\partial y/\partial x$, so the net vertical force is $\mathcal{T}\,(\partial^2 y/\partial x^2)\,dx$. Newton's second law for the element gives

$$
\mu\,dx\,\frac{\partial^2 y}{\partial t^2} = \mathcal{T}\,\frac{\partial^2 y}{\partial x^2}\,dx \qquad\Longrightarrow\qquad v = \sqrt{\frac{\mathcal{T}}{\mu}}.
$$

The same structure, inertia balanced against a restoring stiffness, fixes the speed in every medium:

| Wave | Speed | Stiffness | Inertia |
|------|-------|-----------|---------|
| Transverse wave on a string | $\sqrt{\mathcal{T}/\mu}$ | Tension | Linear density |
| Sound in a fluid | $\sqrt{B/\rho}$ | Bulk modulus | Density |
| Sound in an ideal gas | $\sqrt{\gamma_{\text{ad}} P/\rho}$ (about $343\ \text{m/s}$ in air at $20^\circ\text{C}$) | Adiabatic bulk modulus $\gamma_{\text{ad}} P$ | Density |
| Longitudinal wave in a thin rod | $\sqrt{Y/\rho}$ | Young's modulus | Density |
| Light in vacuum | $1/\sqrt{\mu_0\varepsilon_0} = c$ | $1/\varepsilon_0$ | $\mu_0$ |

### d'Alembert's Solution

The general solution of the one-dimensional wave equation is

$$
y(x, t) = f(x - vt) + g(x + vt),
$$

a profile $f$ moving right and a profile $g$ moving left, each without change of shape. For initial displacement $y_0(x)$ and velocity $\dot{y}_0(x)$ the solution is

$$
y(x, t) = \tfrac{1}{2}\big[y_0(x - vt) + y_0(x + vt)\big] + \frac{1}{2v}\int_{x - vt}^{x + vt}\dot{y}_0(s)\,ds.
$$

A string released from rest therefore splits its shape into two half-height copies that run apart. Undistorted propagation of arbitrary shapes is special to the non-dispersive wave equation; dispersion destroys it.

### Sinusoidal Waves

The sinusoidal traveling wave $y = A\cos(kx - \omega t + \phi)$ is the building block from which Fourier analysis assembles any solution.

| Symbol | Name | Relation |
|--------|------|----------|
| $\lambda$ | Wavelength | $\lambda = 2\pi/k$ |
| $k$ | Wavenumber | $k = 2\pi/\lambda$ |
| $f$ | Frequency | $f = \omega/2\pi = 1/T$ |
| $\omega$ | Angular frequency | $\omega = 2\pi f$ |
| $v_p$ | Phase speed | $v_p = f\lambda = \omega/k$ |

Substituting into the wave equation requires $\omega = vk$, a linear dispersion relation: every wavelength travels at the same speed.

## Standing Waves and Normal Modes of a String

Two equal-amplitude waves traveling in opposite directions superpose to a **standing wave**:

$$
A\cos(kx - \omega t) + A\cos(kx + \omega t) = 2A\cos(kx)\cos(\omega t).
$$

The spatial shape is fixed and the whole pattern oscillates in time. Points where $\cos kx = 0$ never move (**nodes**); points of maximum motion are **antinodes**. A standing wave transports no net energy.

A string of length $L$ fixed at both ends, $y(0, t) = y(L, t) = 0$, supports only standing waves with nodes at both ends:

$$
k_n = \frac{n\pi}{L}, \qquad \lambda_n = \frac{2L}{n}, \qquad f_n = \frac{n}{2L}\sqrt{\frac{\mathcal{T}}{\mu}}, \qquad n = 1, 2, 3, \ldots
$$

These are the normal modes of the string, the continuum counterparts of the chain's modes. The $n = 1$ mode is the **fundamental** and the rest are **harmonics** at integer multiples of it. The boundary conditions determine which harmonics exist:

| System | Boundary conditions | Allowed frequencies |
|--------|---------------------|---------------------|
| String fixed at both ends; pipe open at both ends | Same type at both ends | $f_n = nv/2L$, all harmonics |
| Pipe closed at one end | Node at one end, antinode at the other | $f_n = nv/4L$, odd $n$ only |

<figure class="fig">
<svg viewBox="0 0 720 290" role="img" aria-label="First three standing waves of a string fixed at both ends and of a pipe closed at one end">
  <text x="165" y="26" class="th" text-anchor="middle">fixed at both ends</text>
  <text x="530" y="26" class="th" text-anchor="middle">pipe closed at the left, open at the right</text>
  <path class="grid" d="M60 78L270 78"/>
  <path class="s1" d="M60 78L79.4 71.1L93.5 66.5L105.9 62.8L118.2 59.6L130.6 57.1L141.2 55.5L153.5 54.4L164.1 54L174.7 54.3L187.1 55.3L197.6 56.8L210 59.2L222.4 62.3L236.5 66.5L250.6 71.1L270 78"/>
  <path class="edge dash" d="M60 78L79.4 84.9L93.5 89.5L105.9 93.2L118.2 96.4L130.6 98.9L141.2 100.5L153.5 101.6L164.1 102L174.7 101.7L187.1 100.7L197.6 99.2L210 96.8L222.4 93.7L236.5 89.5L250.6 84.9L270 78"/>
  <circle class="f2" cx="60" cy="78" r="4"/>
  <circle class="f2" cx="270" cy="78" r="4"/>
  <text x="284" y="83">f₁</text>
  <path class="axis" d="M425 50L635 50"/>
  <path class="axis" d="M425 106L635 106"/>
  <path class="edge" d="M425 50L425 106"/>
  <path class="grid" d="M425 78L635 78"/>
  <path class="s1" d="M425 78L463.8 71.1L492.1 66.5L518.5 62.5L543.2 59.4L567.9 57L590.9 55.3L613.8 54.3L635 54"/>
  <path class="edge dash" d="M425 78L463.8 84.9L492.1 89.5L518.5 93.5L543.2 96.6L567.9 99L590.9 100.7L613.8 101.7L635 102"/>
  <circle class="f2" cx="425" cy="78" r="4"/>
  <text x="649" y="83">f₁</text>
  <path class="grid" d="M60 158L270 158"/>
  <path class="s1" d="M60 158L70.6 150.5L77.6 145.9L84.7 141.8L90 139.2L97.1 136.5L102.4 135.1L107.6 134.3L112.9 134L118.2 134.4L121.8 134.9L125.3 135.7L130.6 137.4L137.6 140.5L142.9 143.3L150 147.6L157.1 152.4L176.5 166.1L181.8 169.5L187.1 172.7L194.1 176.4L199.4 178.6L204.7 180.3L210 181.4L213.5 181.8L217.1 182L222.4 181.7L225.9 181.2L229.4 180.5L236.5 178.2L243.5 175.1L250.6 171.2L259.4 165.5L270 158"/>
  <path class="edge dash" d="M60 158L70.6 165.5L77.6 170.1L84.7 174.2L90 176.8L97.1 179.5L102.4 180.9L107.6 181.7L112.9 182L118.2 181.6L121.8 181.1L125.3 180.3L130.6 178.6L137.6 175.5L142.9 172.7L150 168.4L157.1 163.6L176.5 149.9L181.8 146.5L187.1 143.3L194.1 139.6L199.4 137.4L204.7 135.7L210 134.6L213.5 134.2L217.1 134L222.4 134.3L225.9 134.8L229.4 135.5L236.5 137.8L243.5 140.9L250.6 144.8L259.4 150.5L270 158"/>
  <circle class="f2" cx="60" cy="158" r="4"/>
  <circle class="f2" cx="165" cy="158" r="4"/>
  <circle class="f2" cx="270" cy="158" r="4"/>
  <text x="284" y="163">2 f₁</text>
  <path class="axis" d="M425 130L635 130"/>
  <path class="axis" d="M425 186L635 186"/>
  <path class="edge" d="M425 130L425 186"/>
  <path class="grid" d="M425 158L635 158"/>
  <path class="s1" d="M425 158L439.1 150.5L449.7 145.4L460.3 140.9L469.1 137.9L477.9 135.7L486.8 134.4L495.6 134L504.4 134.5L511.5 135.6L518.5 137.3L525.6 139.4L534.4 142.8L541.5 145.9L550.3 150.2L575 163.3L583.8 167.8L592.6 172L601.5 175.5L610.3 178.4L619.1 180.5L627.9 181.7L635 182"/>
  <path class="edge dash" d="M425 158L439.1 165.5L449.7 170.6L460.3 175.1L469.1 178.1L477.9 180.3L486.8 181.6L495.6 182L504.4 181.5L511.5 180.4L518.5 178.7L525.6 176.6L534.4 173.2L541.5 170.1L550.3 165.8L575 152.7L583.8 148.2L592.6 144L601.5 140.5L610.3 137.6L619.1 135.5L627.9 134.3L635 134"/>
  <circle class="f2" cx="425" cy="158" r="4"/>
  <circle class="f2" cx="565" cy="158" r="4"/>
  <text x="649" y="163">3 f₁</text>
  <path class="grid" d="M60 238L270 238"/>
  <path class="s1" d="M60 238L70.6 227L75.9 222.3L79.4 219.6L84.7 216.5L88.2 215.1L91.8 214.3L95.3 214L98.8 214.4L102.4 215.3L105.9 216.8L111.2 220.1L114.7 222.8L120 227.6L137.6 246.1L142.9 251.2L146.5 254.2L151.8 257.9L155.3 259.8L158.8 261.1L162.4 261.8L165.9 262L167.6 261.8L171.2 261.1L174.7 259.8L180 256.8L183.5 254.2L188.8 249.5L194.1 244.3L208.2 229.3L215.3 222.8L220.6 218.8L224.1 216.8L227.6 215.3L231.2 214.4L234.7 214L236.5 214.1L240 214.6L243.5 215.7L248.8 218.5L252.4 220.9L257.6 225.4L262.9 230.5L270 238"/>
  <path class="edge dash" d="M60 238L70.6 249L75.9 253.7L79.4 256.4L84.7 259.5L88.2 260.9L91.8 261.7L95.3 262L98.8 261.6L102.4 260.7L105.9 259.2L111.2 255.9L114.7 253.2L120 248.4L137.6 229.9L142.9 224.8L146.5 221.8L151.8 218.1L155.3 216.2L158.8 214.9L162.4 214.2L165.9 214L167.6 214.2L171.2 214.9L174.7 216.2L180 219.2L183.5 221.8L188.8 226.5L194.1 231.7L208.2 246.7L215.3 253.2L220.6 257.2L224.1 259.2L227.6 260.7L231.2 261.6L234.7 262L236.5 261.9L240 261.4L243.5 260.3L248.8 257.5L252.4 255.1L257.6 250.6L262.9 245.5L270 238"/>
  <circle class="f2" cx="60" cy="238" r="4"/>
  <circle class="f2" cx="130" cy="238" r="4"/>
  <circle class="f2" cx="200" cy="238" r="4"/>
  <circle class="f2" cx="270" cy="238" r="4"/>
  <text x="284" y="243">3 f₁</text>
  <path class="axis" d="M425 210L635 210"/>
  <path class="axis" d="M425 266L635 266"/>
  <path class="edge" d="M425 210L425 266"/>
  <path class="grid" d="M425 238L635 238"/>
  <path class="s1" d="M425 238L433.8 230.2L440.9 224.6L446.2 220.9L451.5 217.9L456.8 215.7L462.1 214.4L467.4 214L472.6 214.5L476.2 215.4L481.5 217.4L485 219.2L490.3 222.5L493.8 225.1L499.1 229.3L515 243.3L522.1 249.3L527.4 253.2L532.6 256.6L537.9 259.2L543.2 261L548.5 261.9L553.8 261.9L557.4 261.3L562.6 259.8L567.9 257.3L573.2 254.2L578.5 250.4L583.8 246.1L599.7 232L605 227.6L610.3 223.5L615.6 220.1L620.9 217.3L626.2 215.3L631.5 214.2L635 214"/>
  <path class="edge dash" d="M425 238L433.8 245.8L440.9 251.4L446.2 255.1L451.5 258.1L456.8 260.3L462.1 261.6L467.4 262L472.6 261.5L476.2 260.6L481.5 258.6L485 256.8L490.3 253.5L493.8 250.9L499.1 246.7L515 232.7L522.1 226.7L527.4 222.8L532.6 219.4L537.9 216.8L543.2 215L548.5 214.1L553.8 214.1L557.4 214.7L562.6 216.2L567.9 218.7L573.2 221.8L578.5 225.6L583.8 229.9L599.7 244L605 248.4L610.3 252.5L615.6 255.9L620.9 258.7L626.2 260.7L631.5 261.8L635 262"/>
  <circle class="f2" cx="425" cy="238" r="4"/>
  <circle class="f2" cx="509" cy="238" r="4"/>
  <circle class="f2" cx="593" cy="238" r="4"/>
  <text x="649" y="243">5 f₁</text>
</svg>
<figcaption>The first three modes under two sets of boundary conditions, at two instants half a cycle apart; dots are nodes. The pipe curves show air displacement. For the same length and wave speed, the half-closed pipe has a fundamental one octave lower and lacks the even harmonics.</figcaption>
</figure>

The integer frequency ratios are why strings and pipes produce musical pitches, and the odd-harmonic spectrum of a closed pipe gives it a distinctive timbre. Real strings have some bending stiffness, which raises the higher modes slightly above exact integer multiples; piano tuners compensate by "stretching" the octaves. Discrete frequencies arising from confinement are also the classical analog of energy quantization for a [particle in a box](../quantum-mechanics/systems-and-phenomena.html).

## Reflection, Transmission, and Impedance

When a wave meets a change of medium, part is reflected and part transmitted. For a string the relevant property is the **characteristic impedance** $Z = \sqrt{\mathcal{T}\mu} = \mu v$, the ratio of transverse driving force to transverse velocity for a traveling wave. For a wave passing from medium 1 to medium 2, continuity of displacement and of transverse force at the junction give the amplitude ratios

$$
r = \frac{Z_1 - Z_2}{Z_1 + Z_2}, \qquad t = \frac{2Z_1}{Z_1 + Z_2}.
$$

| Boundary | Reflected wave |
|----------|----------------|
| Fixed end ($Z_2 \to \infty$) | $r = -1$: fully reflected and inverted |
| Free end ($Z_2 \to 0$) | $r = +1$: fully reflected, not inverted |
| Matched ($Z_2 = Z_1$) | $r = 0$: no reflection |

The reflected and transmitted power fractions, $r^2$ and $(Z_2/Z_1)\,t^2$, add to one. Impedance matching to suppress reflections is the same idea as terminating a transmission line in its characteristic impedance, applying anti-reflection coatings to lenses, and using coupling gel in medical ultrasound. A lab on the electromagnetism pages shows [pulses reflecting from the end of a cable](../electromagnetism/maxwell-and-waves.html#transmission-lines).

**Example: why gel is needed.** Acoustic impedance is $Z = \rho v$: about $1.5\times10^6\ \text{kg}\,\text{m}^{-2}\text{s}^{-1}$ for soft tissue and $410$ for air. The transmitted power fraction across an air gap is $4Z_1Z_2/(Z_1 + Z_2)^2 \approx 4Z_2/Z_1 \approx 0.1\%$ at each surface, so without gel the probe hears almost nothing but its own echo.

## Waves in Three Dimensions and the Doppler Effect

In three dimensions the wave equation becomes $\partial^2\psi/\partial t^2 = v^2\nabla^2\psi$. Besides plane waves $e^{i(\vec{k}\cdot\vec{r} - \omega t)}$, it has outgoing **spherical waves** $\psi = f(r - vt)/r$. The $1/r$ amplitude factor keeps the energy flux through a sphere constant, so intensity falls as $1/r^2$.

When a source emitting frequency $f$ and an observer move along the line joining them through a medium in which sound travels at speed $v$, the observed frequency is

$$
f' = f\,\frac{v + v_o}{v - v_s},
$$

with $v_o$ the observer's speed toward the source and $v_s$ the source's speed toward the observer. The asymmetry between source and observer arises because the medium defines a preferred frame. A source moving faster than sound ($v_s > v$) produces a conical shock front, the **Mach cone**, with half-angle $\sin\theta = v/v_s$, heard as a sonic boom. For light there is no medium, and the [relativistic Doppler formula](../relativity/) depends only on the relative velocity.

## Dispersion, Phase Velocity, and Group Velocity

In most real media the dispersion relation $\omega(k)$ is nonlinear, because of bending stiffness, geometry, or an underlying lattice. Two velocities must then be distinguished.

The **phase velocity** is the speed of an individual crest:

$$
v_p = \frac{\omega}{k}.
$$

A physical signal is a **wave packet**, a superposition of nearby wavenumbers. Its envelope, which carries energy and information, moves at the **group velocity**:

$$
v_g = \frac{d\omega}{dk} = v_p + k\frac{dv_p}{dk}.
$$

Superposing two waves with wavenumbers $k \pm \Delta k$ and frequencies $\omega \pm \Delta\omega$ shows why:

$$
\cos\big((k + \Delta k)x - (\omega + \Delta\omega)t\big) + \cos\big((k - \Delta k)x - (\omega - \Delta\omega)t\big) = 2\cos(\Delta k\,x - \Delta\omega\,t)\cos(kx - \omega t).
$$

The carrier $\cos(kx - \omega t)$ moves at $\omega/k$, while the envelope moves at $\Delta\omega/\Delta k \to d\omega/dk$. In a non-dispersive medium the two speeds are equal and packets keep their shape. In a dispersive medium the component waves slip through the envelope and the packet spreads. This is why pulses broaden in optical fiber. Standard silica fiber has zero chromatic dispersion near $1.3\ \mu\text{m}$ but its lowest loss near $1.55\ \mu\text{m}$, so long-distance links run at the longer wavelength and undo the dispersion, usually with digital processing in the receiver.

When $v_g < v_p$ the medium has **normal dispersion**; when $v_g > v_p$ it has **anomalous dispersion**. Phase velocity can exceed $c$ without contradicting relativity, because no information travels at $v_p$. The group velocity can also exceed $c$ or become negative near an absorption line, where the simple packet picture fails; the front velocity of a signal never exceeds $c$.

| Medium | Dispersion relation | $v_p$ | $v_g$ |
|--------|---------------------|-------|-------|
| Ideal string, sound, light in vacuum | $\omega = vk$ | $v$ | $v$ |
| Deep-water gravity waves | $\omega = \sqrt{gk}$ | $\sqrt{g/k}$ | $\tfrac{1}{2}v_p$ |
| Capillary waves | $\omega = \sqrt{\sigma k^3/\rho}$ | $\sqrt{\sigma k/\rho}$ | $\tfrac{3}{2}v_p$ |
| Stiff beam (flexural waves) | $\omega \propto k^2$ | $\propto k$ | $2v_p$ |
| Free quantum particle | $\omega = \hbar k^2/2m$ | $\hbar k/2m$ | $\hbar k/m$ (the particle velocity) |

<figure class="fig">
<svg viewBox="0 0 720 300" role="img" aria-label="Three snapshots of a deep-water wave group. A marked crest starts behind the center of the group and has moved ahead of it eight periods later">
  <path class="grid" d="M30 60L700 60"/>
  <path class="axis dash" d="M30 59.9L66.2 59.5L93 58.7L116.3 57.2L136.8 55L155.2 52.2L173.5 48.5L190 44.6L226.7 35L244.5 31L254.4 29.3L263.3 28.2L272.3 27.5L281.2 27.3L289.2 27.5L297.7 28.1L306.2 29.1L314.7 30.4L323.7 32.2L333 34.3L376.4 45.5L387.6 48.2L398.3 50.5L410.8 52.8L423.3 54.7L435.8 56.2L449.3 57.4L463.1 58.3L477.9 59L514.5 59.8L562.8 60L700 60"/>
  <path class="axis dash" d="M30 60.1L66.2 60.5L93 61.3L116.3 62.8L136.8 65L155.2 67.8L173.5 71.5L190 75.4L226.7 85L244.5 89L254.4 90.7L263.3 91.8L272.3 92.5L281.2 92.7L289.2 92.5L297.7 91.9L306.2 90.9L314.7 89.6L323.7 87.8L333 85.7L376.4 74.5L387.6 71.8L398.3 69.5L410.8 67.2L423.3 65.3L435.8 63.8L449.3 62.6L463.1 61.7L477.9 61L514.5 60.2L562.8 60L700 60"/>
  <path class="s1" d="M30 59.9L39.8 59.9L55.5 60.3L72.9 59.4L77.4 59.7L86.3 61L89.9 61.2L94.8 60.6L103.7 58.2L107.3 57.9L109.6 58.2L112.2 59L121.2 63L123 63.4L124.8 63.5L127 63.1L129.7 61.8L136.4 56.6L138.6 55.2L140.4 54.6L142.2 54.4L144.4 55.1L146.7 56.7L148.9 59L153.8 65.1L156 67.2L157.8 68.2L159.6 68.4L160.5 68.2L161.9 67.4L164.1 65.1L166.3 61.6L170.8 53.5L173 50.2L175.3 48.2L176.2 47.9L177.1 47.9L177.9 48.2L179.3 49.3L181.5 52.7L183.8 57.5L188.2 68.7L190.5 73.2L192.2 75.6L193.1 76.2L194 76.4L194.9 76.2L195.8 75.6L196.7 74.5L198.1 72.1L200.3 66.4L205.2 50.4L207.4 44.1L208.8 41.3L209.7 40L210.6 39.2L211.5 39L212.4 39.2L213.3 40L214.1 41.4L215.5 44.4L217.7 51.5L222.6 71.5L224.4 77.9L226.7 83.5L228 85.2L228.9 85.5L229.8 85.2L230.7 84.2L231.6 82.6L232.9 79L235.2 70.6L240.1 47.1L241.9 39.6L244.1 33.1L245.4 31.1L246.3 30.7L247.2 31L248.1 32.1L249 34L250.4 38L252.6 47.6L257.1 71.5L259.3 82L261.5 89.2L262.9 91.4L263.8 91.8L264.7 91.5L265.6 90.3L266.4 88.3L267.8 84L270 73.8L274.5 48.5L276.7 37.5L279 30L280.3 27.7L281.2 27.3L282.1 27.6L283 28.8L283.9 30.8L285.2 35.2L287.5 45.5L291.9 70.8L294.2 81.8L296.4 89.1L297.7 91.4L298.6 91.8L299.5 91.5L300.4 90.3L301.3 88.4L302.6 84.2L304.9 74.4L309.4 50.4L311.6 40.1L313.8 33.2L315.2 31.1L316.1 30.7L317 31L318.3 32.8L319.2 34.9L320.5 39.2L322.8 48.6L327.2 70.1L329.5 78.7L330.8 82.4L331.7 84.1L332.6 85.1L333.5 85.5L334.4 85.3L335.7 83.7L338 78.2L339.7 71.9L344.7 51.9L346.9 44.7L348.2 41.6L349.1 40.2L350 39.3L350.9 39L351.8 39.2L353.2 40.5L355.4 44.9L357.2 50L362.1 66.1L364.3 71.9L365.7 74.3L366.6 75.4L367.5 76.1L368.4 76.4L369.2 76.3L370.1 75.7L371 74.7L372.4 72.7L374.6 67.9L379.5 55.7L381.8 51.3L384 48.6L385.8 47.9L387.6 48.4L389.8 50.6L392 54.1L397 62.9L399.2 66L401.4 67.9L403.2 68.5L405 68.1L407.2 66.6L409.5 64.2L413.9 58.6L416.6 56L418.9 54.8L420.6 54.4L422.4 54.6L424.7 55.6L431.4 60.8L433.6 62.2L435.8 63.2L438.1 63.5L439.9 63.4L442.1 62.7L451 58.7L453.3 58.1L455.5 57.9L459.5 58.4L468.5 60.7L472.9 61.2L477 60.9L485.9 59.6L490.4 59.4L507.8 60.3L525.2 59.9L542.7 60.1L700 60"/>
  <circle class="f2" cx="211.5" cy="39" r="5.5"/>
  <text x="34" y="38" class="t2">t = 0</text>
  <path class="s3" d="M281.2 14L281.2 102"/>
  <path class="grid" d="M30 152L700 152"/>
  <path class="axis dash" d="M30 152L101.1 151.9L139.5 151.4L155.6 151L169.9 150.3L182.9 149.5L194.9 148.4L206.1 147.1L216.8 145.6L227.6 143.8L238.7 141.6L258.4 137L298.2 126.7L307.6 124.5L316.1 122.8L325.4 121.2L334.4 120.1L342.9 119.5L351.4 119.3L359.9 119.5L368.4 120.1L377.3 121.2L386.2 122.6L395.2 124.4L404.6 126.6L445.2 137.2L465.3 141.8L477 144.1L488.1 145.9L499.8 147.5L511.4 148.7L523.9 149.8L537.8 150.6L552.9 151.2L569.9 151.6L611.9 151.9L700 152"/>
  <path class="axis dash" d="M30 152L101.1 152.1L139.5 152.6L155.6 153L169.9 153.7L182.9 154.5L194.9 155.6L206.1 156.9L216.8 158.4L227.6 160.2L238.7 162.4L258.4 167L298.2 177.3L307.6 179.5L316.1 181.2L325.4 182.8L334.4 183.9L342.9 184.5L351.4 184.7L359.9 184.5L368.4 183.9L377.3 182.8L386.2 181.4L395.2 179.6L404.6 177.4L445.2 166.8L465.3 162.2L477 159.9L488.1 158.1L499.8 156.5L511.4 155.3L523.9 154.2L537.8 153.4L552.9 152.8L569.9 152.4L611.9 152.1L700 152"/>
  <path class="s1" d="M30 152L91.7 152.1L108.7 151.8L126.1 152.3L143.1 151.4L147.1 151.6L156.5 153L160.5 153.2L164.5 152.8L173.5 150.4L177.5 149.9L179.7 150.1L182 150.7L190.9 154.8L193.1 155.4L194.9 155.5L196.7 155.3L199 154.5L201.6 152.8L208.3 147.6L210.6 146.6L212.4 146.4L214.6 147L217.3 148.9L219.5 151.3L224 156.9L226.2 159.1L228 160.2L229.8 160.5L230.7 160.3L232 159.6L234.3 157.3L236.5 153.8L241.4 144.9L243.6 141.8L245.4 140.3L246.3 139.9L247.2 139.9L249 140.8L251.2 143.7L253.5 148.3L258 159.5L260.2 164.4L262.4 167.6L263.3 168.2L264.2 168.4L265.1 168.2L266 167.6L266.9 166.5L268.2 164.1L270.5 158.4L275.4 142.4L277.6 136.1L279 133.3L279.9 132L280.7 131.2L281.6 131L282.5 131.3L283.4 132.1L284.3 133.5L285.7 136.5L287.9 143.7L292.8 163.6L294.6 170L296.8 175.5L298.2 177.2L299.1 177.5L300 177.1L300.9 176.1L301.8 174.4L303.1 170.8L305.3 162.2L309.8 140.8L312 131.3L314.3 124.9L315.6 123.1L316.5 122.7L317.4 123.2L318.3 124.3L319.2 126.2L320.5 130.4L322.8 140.1L327.2 164L329.5 174.4L330.8 179.1L331.7 181.4L333 183.4L333.9 183.8L334.8 183.3L336.2 181.1L338.4 173.8L340.6 162.8L345.1 137.5L347.3 127.2L348.7 122.9L349.6 120.9L350.5 119.7L351.4 119.3L352.3 119.8L353.6 122L355.8 129.5L358.1 140.5L362.5 165.8L364.8 176L366.1 180.3L367 182.3L367.9 183.5L368.8 183.9L369.7 183.4L371 181.3L373.3 174.1L375.5 163.6L380 139.6L382.2 130.1L383.5 126L384.4 124.2L385.3 123L386.2 122.7L387.1 123L388.5 125L390.7 131.5L392.5 138.9L397.4 162.4L399.6 170.9L401 174.6L401.9 176.2L402.8 177.2L403.7 177.6L404.6 177.3L405.9 175.6L408.1 170.1L409.9 163.7L414.8 143.8L417.1 136.6L418.4 133.5L419.3 132.1L420.2 131.2L421.1 130.9L422 131.1L423.3 132.5L425.6 136.9L427.4 142L432.3 158.1L434.5 163.9L435.8 166.3L436.7 167.4L437.6 168.2L438.5 168.4L439.4 168.3L440.8 167.3L443 163.9L444.8 160L449.7 147.8L451.9 143.4L454.2 140.7L456 139.9L457.7 140.4L460 142.5L462.2 145.9L467.1 154.7L469.4 157.9L471.6 159.8L473.4 160.4L475.2 160.1L477 159.1L479.2 156.9L485.9 149L488.6 147.1L490.8 146.4L492.6 146.6L494.8 147.5L502 152.9L504.2 154.3L506.5 155.2L508.7 155.5L510.5 155.3L512.7 154.7L521.7 150.7L523.9 150.2L526.1 150L530.2 150.4L539.1 152.7L543.6 153.1L547.6 152.9L556.5 151.7L561 151.4L578.4 152.3L595.9 151.9L613.7 152.1L700 152"/>
  <circle class="f2" cx="351.4" cy="119.3" r="5.5"/>
  <text x="34" y="130" class="t2">t = 4 periods</text>
  <path class="s3" d="M351.4 106L351.4 194"/>
  <path class="grid" d="M30 244L700 244"/>
  <path class="axis dash" d="M30 244L146.7 244L193.1 243.7L212.4 243.3L228.5 242.8L242.8 242.1L256.2 241.2L269.1 239.9L281.2 238.4L293.3 236.5L305.3 234.3L326.8 229.4L369.7 218.4L379.1 216.3L387.6 214.6L396.5 213.1L405.5 212.1L413.9 211.5L422 211.3L430.5 211.5L439.4 212.2L448.4 213.3L458.2 215L466.7 216.7L476.1 218.9L514.1 228.8L531.9 233L541.8 235.1L551.6 236.8L561.4 238.4L571.3 239.6L582.4 240.8L594.1 241.8L620 243.1L651.7 243.7L700 244"/>
  <path class="axis dash" d="M30 244L146.7 244L193.1 244.3L212.4 244.7L228.5 245.2L242.8 245.9L256.2 246.8L269.1 248.1L281.2 249.6L293.3 251.5L305.3 253.7L326.8 258.6L369.7 269.6L379.1 271.7L387.6 273.4L396.5 274.9L405.5 275.9L413.9 276.5L422 276.7L430.5 276.5L439.4 275.8L448.4 274.7L458.2 273L466.7 271.3L476.1 269.1L514.1 259.2L531.9 255L541.8 252.9L551.6 251.2L561.4 249.6L571.3 248.4L582.4 247.2L594.1 246.2L620 244.9L651.7 244.3L700 244"/>
  <path class="s1" d="M30 244L162.3 244.1L179.3 243.8L196.7 244.3L213.7 243.3L218.2 243.6L227.1 245L231.1 245.2L235.2 244.8L244.1 242.3L248.1 241.8L249.9 242L252.1 242.5L254.8 243.6L261.5 246.9L263.8 247.5L265.6 247.6L267.3 247.3L269.6 246.4L271.8 245L278.5 239.7L280.7 238.6L282.5 238.3L284.3 238.6L286.6 239.9L289.2 242.5L293.7 248.2L295.9 250.7L298.2 252.2L300 252.6L300.9 252.4L302.2 251.7L303.5 250.5L304.9 248.9L307.1 245.3L311.6 237.1L313.8 233.8L315.6 232.3L316.5 231.9L317.4 231.8L319.2 232.7L321.4 235.6L323.7 240.1L328.1 251.4L330.4 256.3L332.6 259.5L333.5 260.2L334.4 260.4L335.3 260.2L336.2 259.6L337.1 258.5L338.4 256.2L340.6 250.5L345.6 234.4L347.8 228.1L349.1 225.3L350 224L350.9 223.2L351.8 223L352.7 223.3L353.6 224.1L354.5 225.5L355.8 228.6L358.1 235.8L363 255.8L364.8 262.1L367 267.6L368.4 269.2L369.2 269.4L370.1 269L371.5 267.2L373.7 261L376 251.9L380.9 228.4L383.1 220.1L384.9 216.1L385.8 215.1L386.7 214.8L387.6 215.3L388.9 217.5L391.1 224.5L393.4 234.8L397.9 258.8L400.1 268.5L401.4 272.6L402.3 274.4L403.2 275.5L404.1 275.7L405 275.2L406.3 272.8L408.6 265.3L410.8 254.2L415.3 229L417.5 218.9L418.9 214.6L419.8 212.7L420.6 211.6L421.5 211.3L422.4 211.9L423.3 213.3L425.1 218.4L427.4 228.3L432.3 256L434.1 264.8L436.3 272.6L437.6 275.1L438.5 275.8L439.4 275.7L440.3 274.7L441.2 273L442.5 269.1L444.8 259.6L449.3 235.7L451.5 225.1L453.7 217.8L455.1 215.4L456 214.7L456.9 214.8L457.7 215.6L458.6 217.1L460 220.7L462.2 229.2L467.1 252.8L469.4 261.7L470.7 265.7L471.6 267.6L472.9 269.3L473.8 269.6L474.7 269.3L476.1 267.6L478.3 261.9L480.1 255.6L485 235.6L487.2 228.4L488.6 225.4L489.5 224L490.4 223.2L491.3 222.9L492.2 223.1L493.5 224.4L495.7 228.9L497.5 234L502.4 250.1L504.7 255.9L506 258.3L506.9 259.5L507.8 260.2L508.7 260.5L509.6 260.3L510.5 259.8L512.3 257.6L514.5 253.2L519.4 241L521.7 236.3L523.9 233.1L525.2 232.1L526.1 231.9L527.9 232.3L529.7 233.8L531.9 237L536.9 245.8L539.1 249.1L541.3 251.5L542.7 252.2L543.6 252.4L545.4 252.2L547.1 251.2L549.4 249.1L554.3 243.1L556.5 240.8L559.2 239L561.4 238.4L563.2 238.7L565.5 239.6L572.2 244.7L574.8 246.3L577.1 247.2L578.9 247.4L580.7 247.3L582.4 246.9L591.4 243L594.1 242.3L596.3 242L599.9 242.2L609.3 244.6L614.2 245.1L617.8 245L626.7 243.7L631.6 243.4L649 244.3L666.5 243.9L700 244"/>
  <circle class="f2" cx="491.3" cy="222.9" r="5.5"/>
  <text x="34" y="222" class="t2">t = 8 periods</text>
  <path class="s3" d="M422 198L422 286"/>
  <text x="289.2" y="20" class="t2">center of the group</text>
  <text x="700" y="290" class="t2" text-anchor="end">distance →</text>
</svg>
<figcaption>A group of deep-water waves at three times, computed from ω = √(<i>gk</i>). The marked crest (orange) travels two wavelengths for each one covered by the group (green line), so it enters from behind, passes through and dies out at the front. The group also slowly spreads.</figcaption>
</figure>

**Example: dating a distant storm.** In deep water a swell of period $T$ travels at the group velocity $v_g = gT/4\pi$. Swell of 15 s period moves at $11.7\ \text{m/s}$ and swell of 10 s at $7.8\ \text{m/s}$. From a storm 3000 km away, the first arrives after 71 hours and the second after 107. An observer who sees the period shorten can run the argument backwards and find how far away the storm was and when it blew.

## Energy Transport

A wave on a string carries energy per unit length

$$
u = \tfrac{1}{2}\mu\left(\frac{\partial y}{\partial t}\right)^2 + \tfrac{1}{2}\mathcal{T}\left(\frac{\partial y}{\partial x}\right)^2,
$$

kinetic plus potential (stretching) energy. The energy flux (power) past a point is $S = -\mathcal{T}\,(\partial y/\partial x)(\partial y/\partial t)$, and the two obey a local conservation law:

$$
\frac{\partial u}{\partial t} + \frac{\partial S}{\partial x} = 0.
$$

For a sinusoidal traveling wave $y = A\cos(kx - \omega t)$ the kinetic and potential densities are equal at every point, and the time-averaged power is

$$
\langle P\rangle = \tfrac{1}{2}\mu v\,\omega^2 A^2 = \tfrac{1}{2}Z\,\omega^2A^2.
$$

Power scales with the square of the amplitude and the square of the frequency. The amplitude-squared law is why intensity, rather than amplitude, is what detectors in optics and acoustics measure. In a dispersive medium energy travels at the group velocity.

## Fourier Decomposition

The wave equation is linear, so any solution is a sum of sinusoids, and each sinusoid evolves on its own by a phase factor:

$$
y(x, t) = \frac{1}{2\pi}\int_{-\infty}^{\infty}\tilde{y}(k)\,e^{i(kx - \omega(k)t)}\,dk, \qquad \tilde{y}(k) = \int_{-\infty}^{\infty} y(x, 0)\,e^{-ikx}\,dx.
$$

This holds for a wave with a single branch $\omega(k)$. The full wave equation has two branches, $\pm vk$, one for each direction of travel. The recipe solves every linear, uniform wave problem: transform, advance the phases, transform back. The physics enters only through $\omega(k)$. [Fourier Analysis & Signals](../../math/fourier-and-signals.html) develops the transform itself, its convergence and sampling.

```python
import numpy as np

def propagate(y0, dx, t, omega):
    """Advance a right-going wave packet by time t for any dispersion relation omega(k)."""
    k = 2 * np.pi * np.fft.fftfreq(len(y0), dx)
    return np.fft.ifft(np.fft.fft(y0) * np.exp(-1j * omega(k) * t))

x = np.arange(-500, 1500, 0.25)
packet = np.exp(-(x / 40) ** 2 / 2) * np.exp(1j * x)     # carrier wavenumber k0 = 1
mean_x = lambda y: np.sum(x * abs(y) ** 2) / np.sum(abs(y) ** 2)
width = lambda y: np.sqrt(np.sum((x - mean_x(y)) ** 2 * abs(y) ** 2) / np.sum(abs(y) ** 2))

for name, omega in {
    "string    w = k       ": lambda k: k,
    "deep water w = sqrt(k)": lambda k: np.sqrt(abs(k)),
    "beam      w = k^2     ": lambda k: k ** 2,
}.items():
    y = propagate(packet, x[1] - x[0], 400.0, omega)
    print(f"{name}  group speed {mean_x(y) / 400:.3f}  width {width(packet):.1f} -> {width(y):.1f}")
# string    w = k         group speed 1.000  width 28.3 -> 28.3
# deep water w = sqrt(k)  group speed 0.500  width 28.3 -> 28.3
# beam      w = k^2       group speed 2.000  width 28.3 -> 31.6
```

A packet of width $\Delta x$ needs wavenumbers spread over $\Delta k$ with $\sigma_x\sigma_k \ge \tfrac{1}{2}$, the minimum being reached by a Gaussian. A short pulse therefore has a wide spectrum, and in a dispersive medium the short pulse spreads fastest. With $p = \hbar k$ this becomes the Heisenberg uncertainty relation.

## Nonlinear Waves

Everything above assumes small amplitudes, so that the restoring force is linear. At larger amplitudes new behavior appears.

<figure class="fig">
<svg viewBox="0 0 720 334" role="img" aria-label="Left: a smooth pulse steepening until its front is vertical. Right: a stack of snapshots in which a tall fast soliton overtakes a short slow one and both emerge unchanged">
  <text x="40" y="22" class="th">steepening (Burgers)</text>
  <path class="axis" d="M40 290L330 290"/>
  <path class="axis" d="M40 40L40 290"/>
  <text x="185" y="327" class="t2" text-anchor="middle">position</text>
  <path class="edge" d="M40 289.7L50.1 289.1L57.7 288L60.8 287.2L64 286.1L67.2 284.7L69.7 283.2L72.2 281.5L74.7 279.4L77.3 276.8L79.2 274.6L81.7 271.2L83.6 268.3L88 260L91.8 251.3L95 242.7L98.8 230.9L102.5 217.4L105.7 204.9L109.5 188.8L124 123L127.8 107.7L131 96.5L134.8 85.5L137.9 78.7L139.8 75.8L141.7 73.8L143.6 72.8L144.9 72.6L146.1 72.9L148 74.1L149.9 76.2L151.8 79.3L153.7 83.2L155.6 88L159.4 99.7L162.6 111.4L166.4 127.1L178.4 181.8L183.4 203.6L188.5 223.2L192.9 238L197.3 250.5L201.7 260.7L206.2 268.8L208.7 272.6L211.2 275.8L213.7 278.5L216.9 281.2L219.4 283L222.6 284.8L225.8 286.2L229.5 287.4L233.3 288.3L237.8 289L246 289.6L258 289.9L330 290"/>
  <path class="s3" d="M40 289.7L50.2 289.1L57.9 288L61.2 287.2L64.4 286.1L67.7 284.7L70.4 283.2L73.1 281.5L75.9 279.4L80.8 274.6L85.9 268.3L91.3 260L96 251.3L100.1 242.7L105.1 230.9L110.4 217.4L114.9 204.9L120.4 188.8L142.1 123L147.5 107.7L151.9 96.5L156.9 85.5L160.8 78.7L163 75.8L165.1 73.8L167.1 72.8L168.4 72.6L169.6 72.9L171.4 74.1L173 76.2L174.6 79.3L176.1 83.2L177.4 88L180 99.7L181.9 111.4L184 127.1L190.1 181.8L192.7 203.6L195.7 223.2L198.5 238L201.6 250.5L204.9 260.7L206.4 264.4L208.5 268.8L210.6 272.6L212.8 275.8L215 278.5L217.9 281.2L220.2 283L223.2 284.8L226.2 286.2L229.8 287.4L233.5 288.3L237.9 289L246 289.6L258 289.9L329.4 290"/>
  <path class="s1" d="M40.1 289.7L50.3 289.1L58.1 288L61.5 287.2L64.9 286.1L68.3 284.7L71.2 283.2L74.1 281.5L77 279.4L82.5 274.6L88.3 268.3L94.5 260L100.2 251.3L105.2 242.7L111.5 230.9L118.2 217.4L131.4 188.8L160.1 123L167.2 107.7L172.8 96.5L178.9 85.5L183.6 78.7L186.1 75.8L188.4 73.8L190.5 72.8L191.8 72.6L193 72.9L194.7 74.1L196.1 76.2L197.3 79.3L198.4 83.2L199.3 88L200.5 99.7L201.2 111.4L201.5 127.1L201.7 181.8L202.1 203.6L202.9 223.2L204.1 238L205.9 250.5L208.1 260.7L209.2 264.4L210.7 268.8L212.5 272.6L214.3 275.8L216.2 278.5L218.8 281.2L220.9 283L223.7 284.8L226.6 286.2L230.1 287.4L233.7 288.3L238 289L246.1 289.6L258 289.9L329.4 290"/>
  <path class="axis dash" d="M40.1 289.7L50.5 289.1L58.6 288L65.7 286.1L69.5 284.7L72.6 283.2L79.3 279.4L85.8 274.6L93 268.3L101 260L108.5 251.3L115.4 242.7L124.3 230.9L133.9 217.4L153.2 188.8L196.2 123L206.6 107.7L214.6 96.5L223.1 85.5L229.2 78.7L232.4 75.8L235.1 73.8L237.5 72.8L238.8 72.6L239.9 72.9L241.3 74.1L242.3 76.2L242.9 79.3L243.1 83.2L242.9 88L241.6 99.7L239.7 111.4L236.7 127.1L225.1 181.8L220.7 203.6L217.3 223.2L215.4 238L214.4 250.5L214.4 260.7L214.7 264.4L215.3 268.8L216.2 272.6L217.4 275.8L218.7 278.5L220.7 281.2L222.4 283L224.8 284.8L227.4 286.2L230.7 287.4L234.1 288.3L238.2 289L246.1 289.6L258 289.9L329.4 290"/>
  <text x="102.4" y="170.4" text-anchor="end">t = 0</text>
  <path class="axis" d="M104.4 168.3L113.3 170.4"/>
  <text x="197.1" y="61.7" class="t2" text-anchor="middle">breaking time</text>
  <text x="247.4" y="170.4" class="t2">would fold</text>
  <text x="247.4" y="186.4" class="t2">over: a shock</text>
  <text x="28" y="52" class="ti" text-anchor="end">u</text>
  <text x="390" y="22" class="th">two solitons (KdV)</text>
  <path class="s1" d="M390 278L398.4 277.7L403.3 277.1L405.4 276.5L407.2 275.7L410 273.8L412.1 271.4L414.2 267.9L416.3 263.2L421.2 250.3L422.6 247.9L423.3 247.3L424 247L424.7 247.2L425.4 247.8L426.8 250L432.7 265.4L434.5 269L436.6 272.1L438.7 274.3L441.2 275.8L444 276.9L447.8 277.5L456.2 277.9L473 277.9L482.5 277.5L489.2 276.8L493.4 276L497.2 274.7L501.4 272.8L509.8 268L512.3 267.1L514.7 266.8L516.8 267.1L519.3 268L528.4 273.1L533.7 275.3L539.6 276.8L547.3 277.6L555.7 277.9L569.4 278L705 278"/>
  <path class="s1" d="M390 263.6L408.2 263.5L415.9 263.3L421.2 262.5L423.3 261.8L425 260.9L426.8 259.6L428.2 258.1L430.6 254.5L433.1 249.3L437 238.9L438.4 235.6L439.8 233.3L440.5 232.8L441.2 232.6L441.9 232.9L442.6 233.5L444 235.9L449.9 251.3L451.7 254.8L453.4 257.5L455.5 259.7L458 261.3L460.8 262.4L464.3 263.1L471.3 263.5L482.9 263.4L490.9 262.9L496.9 262.1L500.4 261.3L503.9 260.1L507.7 258.3L515.8 253.7L518.2 252.8L520.7 252.4L522.8 252.7L525.3 253.5L534.7 258.8L539.6 260.9L545.6 262.3L553.3 263.2L561.7 263.5L575 263.6L705 263.6"/>
  <path class="s1" d="M390 249.2L430.3 249L436.6 248.4L438.7 247.9L440.8 247.1L442.6 246.1L444.3 244.7L446.1 242.7L447.5 240.5L449.9 235.4L455.2 221.6L456.6 219.2L457.3 218.5L458 218.2L458.7 218.3L459.4 218.9L460.8 221.1L462.2 224.3L466.7 236.4L468.5 240L470.2 242.8L472.3 245.1L474.8 246.8L477.6 247.9L480.8 248.5L486.4 248.9L493.4 248.8L499.7 248.3L504.6 247.4L508.1 246.4L511.6 245L522.4 239L524.9 238.2L527 238L529.1 238.3L531.6 239.2L540.7 244.3L545.9 246.6L551.9 248L559.2 248.7L567.6 249.1L581 249.2L705 249.2"/>
  <path class="s1" d="M390 234.8L444.7 234.7L452 234.3L454.5 233.8L456.6 233.2L458.7 232.3L460.8 230.8L462.5 229L463.9 227L465.3 224.5L466.7 221.5L472.3 206.9L473.7 204.7L474.4 204.1L475.1 203.9L475.8 204.1L476.5 204.7L477.9 207L483.6 221.5L485.3 225.2L487.1 228L489.2 230.4L491.3 232L493.7 233.1L496.9 233.8L500.4 234L504.6 233.9L508.8 233.4L512.6 232.5L515.8 231.4L518.6 230.2L528.4 224.7L530.9 223.9L533 223.6L535.1 223.9L537.5 224.7L547 230L551.9 232.1L557.8 233.5L565.2 234.3L573.6 234.7L586.6 234.8L705 234.8"/>
  <path class="s1" d="M390 220.4L459.7 220.3L467.8 220L472.7 219.1L475.1 218.1L477.2 216.8L479 215.1L480.8 212.8L482.2 210.4L483.9 206.7L488.1 195.6L489.5 192.4L490.9 190.3L491.6 189.8L492.3 189.6L493 189.9L493.7 190.6L495.1 193L500.4 206.5L502.1 210.2L503.5 212.6L505.3 214.8L507.4 216.5L509.5 217.6L511.9 218.2L514 218.4L516.1 218.3L518.6 217.9L521 217.2L525.6 215.3L534.7 210.2L537.2 209.4L539.3 209.2L541.4 209.5L543.8 210.4L552.9 215.5L557.8 217.6L563.4 219L570.8 219.9L578.9 220.2L591.8 220.4L705 220.4"/>
  <path class="s1" d="M390 206L474.1 205.9L482.9 205.6L488.5 204.8L491.3 203.9L493.4 202.7L495.5 201L497.2 198.8L499 196L500.4 193.2L504.9 181.9L506.3 178.9L507.7 176.8L508.4 176.2L509.1 176.1L509.8 176.3L510.5 176.8L511.9 178.9L517.2 191.1L518.6 194L520 196.2L521.4 198L522.8 199.3L524.5 200.3L526.3 200.9L528.8 200.9L531.2 200.3L533.7 199.3L541 195.6L543.1 194.9L545.2 194.7L547.3 195L549.8 195.9L558.9 201L563.8 203.2L569.4 204.6L576.8 205.5L584.8 205.8L597.4 206L705 206"/>
  <path class="s1" d="M390 191.6L485 191.5L495.8 191.2L502.5 190.4L505.6 189.6L508.1 188.5L510.2 187.2L512.3 185.3L514.4 182.7L516.1 179.9L521 170.3L522.8 167.3L524.5 165.4L526 164.9L527 165.1L528.4 166.3L529.8 168.1L534.7 175.6L536.5 177.6L538.6 179.1L540 179.7L541.7 179.9L543.5 179.8L549.1 179L551.2 179.1L552.9 179.5L556.4 181.1L563.4 185.6L567.3 187.6L571.9 189.3L577.1 190.5L585.2 191.2L597.8 191.5L705 191.6"/>
  <path class="s1" d="M390 177.2L490.2 177.1L502.5 176.9L510.2 176.3L513.7 175.7L516.8 174.9L519.6 173.8L522.4 172.4L526.7 169.3L534.7 161.7L536.5 160.4L538.2 159.4L541 158.6L547.7 157.7L553.3 156L555.4 155.7L556.8 155.9L557.8 156.3L560.3 158L562.4 160.2L569 168.2L571.2 170.3L573.3 172L575.7 173.5L578.5 174.7L581.3 175.5L584.8 176.2L592.5 176.9L604.4 177.1L705 177.2"/>
  <path class="s1" d="M390 162.8L497.6 162.7L510.2 162.4L518.2 161.7L523.1 160.6L527.4 159.2L531.2 157.2L538.9 152.6L542.4 151.2L544.5 151L546.6 151.1L552.9 153L555 153.4L557.1 153.3L558.9 152.6L561 151L563.1 148.4L564.8 145.5L568.3 138.8L569.7 136.5L571.2 135.1L572.2 134.8L572.9 134.9L573.6 135.3L575.4 137.5L576.8 140.2L581.7 150.8L583.4 153.8L585.2 156.2L587.3 158.3L589.4 159.7L591.8 160.9L594.6 161.7L600.9 162.4L611.4 162.7L705 162.8"/>
  <path class="s1" d="M390 148.4L497.9 148.4L510.5 148.2L518.6 147.9L525.6 147.1L528.8 146.4L531.6 145.5L536.5 143.4L545.2 138.4L547.7 137.5L549.8 137.2L551.9 137.4L554.3 138.1L562.4 142.4L565.5 143.7L568.3 144.4L571.2 144.4L573.3 143.8L575 142.8L576.8 141.1L578.2 139.3L579.6 136.9L581 134L586.2 121.2L587.6 119L588.3 118.4L589 118.1L589.7 118.2L590.4 118.7L591.8 120.8L593.2 123.9L597.8 135.5L599.2 138.4L600.9 141.2L602.7 143.4L604.8 145.2L606.9 146.3L609.3 147.2L614.6 148L623.4 148.3L705 148.4"/>
  <path class="s1" d="M390 134L503.2 134L516.1 133.8L524.2 133.5L531.6 132.7L537.2 131.3L542.4 129.1L551.5 124L554 123.1L556.1 122.8L558.2 123.1L560.6 123.9L570.1 129.1L575 131.2L577.8 131.9L580.6 132.3L583.4 132.5L585.9 132.3L588.3 131.7L590.8 130.4L592.9 128.7L594.6 126.5L596.4 123.5L597.8 120.5L603.4 106.1L604.8 103.9L605.5 103.3L606.2 103.2L606.9 103.4L607.6 104L609 106.4L614.6 120.8L616 123.8L617.4 126.3L619.2 128.6L620.9 130.3L623 131.7L625.5 132.7L627.6 133.2L630.4 133.6L638.1 133.9L705 134"/>
  <path class="s1" d="M390 119.6L508.8 119.6L521.7 119.5L530.2 119.1L537.5 118.3L540.7 117.7L543.5 116.9L548.4 114.8L557.8 109.5L560.3 108.7L562.4 108.4L564.5 108.7L566.9 109.5L576.8 115L579.9 116.4L583.1 117.4L587.3 118.3L591.8 118.8L596.7 119L600.9 118.7L604.1 118.1L606.9 116.9L609 115.4L611.1 113L612.8 110.3L614.6 106.7L619.2 94.6L620.6 91.3L622 89.2L623 88.6L623.7 88.8L624.4 89.3L625.8 91.5L627.2 94.7L631.4 106L632.8 109.1L634.2 111.6L635.6 113.6L637.4 115.5L639.5 117L641.6 118L643.7 118.6L646.1 119L653.1 119.5L705 119.6"/>
  <path class="s1" d="M390 105.2L514.4 105.2L527.7 105.1L536.1 104.7L543.5 104L549.4 102.5L554.7 100.3L563.8 95.2L566.2 94.3L568.3 94L570.5 94.3L572.6 94.9L575 96.1L580.6 99.4L583.8 101.1L587.3 102.5L591.1 103.5L596.4 104.4L603 104.8L611.1 105L617.1 104.6L620.6 104L623.4 102.9L625.8 101.2L627.9 99L629.7 96.3L631.4 92.7L637.4 77.3L638.8 75L639.5 74.4L640.2 74.2L640.9 74.4L641.6 75L643 77.3L648.2 91.1L651 96.9L652.4 99L653.8 100.6L655.6 102.1L657.3 103.1L659.4 103.9L661.6 104.4L667.9 105L705 105.2"/>
  <path class="s1" d="M390 90.8L520.3 90.8L533.7 90.7L542.1 90.4L549.4 89.6L555.4 88.2L560.6 86L570.1 80.7L572.6 79.9L574.7 79.6L576.8 79.9L579.2 80.8L587.6 85.5L591.5 87.3L595 88.5L598.8 89.4L605.1 90.2L613.5 90.6L626.5 90.7L633.9 90.3L637.4 89.6L640.2 88.6L642.6 87L644.7 84.8L646.8 81.6L648.6 78L653.1 65.9L654.5 62.6L655.9 60.5L656.6 59.9L657.3 59.8L658 60.1L658.7 60.8L660.2 63.2L665.1 76.2L667.5 81.5L670 85.2L671.4 86.6L673.1 88L674.9 88.9L677 89.6L681.9 90.4L689.2 90.7L705 90.8"/>
  <text x="547" y="317" class="t2" text-anchor="middle">position</text>
  <path class="edge" d="M378 270L378 98"/>
  <path class="head" d="M378 90L374.1 99.2L381.9 99.2Z"/>
  <text x="372" y="82" class="ti" text-anchor="end">t</text>
</svg>
<figcaption>Left: with speed proportional to height, the crest catches up with the foot of the wave. Right: with dispersion added, exact KdV snapshots (later times higher) show a tall soliton overtaking a short one. Both keep their shape; the only trace of the encounter is a shift in position.</figcaption>
</figure>

### Steepening and Shocks

If the wave speed depends on amplitude, taller parts of a wave travel faster and the front steepens. The simplest model is the inviscid **Burgers equation**,

$$
\frac{\partial u}{\partial t} + u\,\frac{\partial u}{\partial x} = 0,
$$

in which each value of $u$ travels at speed $u$. A smooth initial profile $u_0(x)$ steepens until its slope becomes infinite at the time $t_b = -1/\min u_0'(x)$, and a **shock** forms. With a small viscosity added, the shock becomes a thin but smooth transition layer. Sonic booms, hydraulic jumps, and traffic jams are physical examples.

### Solitons

Dispersion spreads a pulse; nonlinear steepening sharpens it. When the two balance, a localized wave can travel without changing shape. The **Korteweg-de Vries (KdV) equation** for long, shallow-water waves,

$$
\frac{\partial u}{\partial t} + 6u\,\frac{\partial u}{\partial x} + \frac{\partial^3 u}{\partial x^3} = 0,
$$

combines a steepening term $6u\,\partial_x u$ with a dispersive term $\partial_x^3 u$. It has the solitary-wave solution

$$
u(x, t) = \frac{c}{2}\,\operatorname{sech}^2\!\left[\frac{\sqrt{c}}{2}\,(x - ct)\right],
$$

whose speed $c$ is proportional to its amplitude, so taller solitary waves travel faster. John Scott Russell first observed such a wave in a Scottish canal in 1834.

The modern theory began with a numerical experiment. In 1953-1955 Fermi, Pasta, Ulam, and Tsingou simulated a chain of masses with weakly nonlinear springs at Los Alamos, expecting the energy to spread evenly among all normal modes. Instead it returned almost entirely to the initial mode (the **FPUT recurrence**). Studying the continuum limit of this chain in 1965, Zabusky and Kruskal found that KdV pulses pass through each other and emerge with their shapes intact, and named them **solitons**. KdV turned out to be exactly solvable by the inverse scattering transform, and it is one of a family of integrable nonlinear wave equations, including the nonlinear Schrödinger and sine-Gordon equations.

Optical solitons in fiber balance the Kerr nonlinearity against dispersion, and dissipative solitons circulating in microresonators generate optical frequency combs on a chip. The question FPUT asked, when does weak nonlinearity let energy leak between normal modes, leads on to [KAM theory and chaos](chaos-and-computational.html#hamiltonian-chaos-and-kam-theory).

## See also

- [Lagrangian & Hamiltonian Mechanics](lagrangian-hamiltonian.html): small oscillations from the Lagrangian, and action-angle variables.
- [Lattice Dynamics & Phonons](../condensed-matter/lattice-dynamics.html): the quantized normal modes of a crystal.
- [Differential Equations](../../math/differential-equations.html): phase portraits of the damped oscillator, and the wave equation among its relatives.
- [Fluid Mechanics](../fluid-mechanics.html): sound, water waves, and shocks in a continuous medium.
- [Chaos & Nonlinear Dynamics](chaos-and-computational.html): what happens when nonlinearity dominates.
