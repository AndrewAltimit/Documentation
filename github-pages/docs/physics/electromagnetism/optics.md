---
layout: docs
title: "Electromagnetism: Optics"
description: "Rays, lenses, interference, diffraction, coherence, thin films, polarisation, lasers and Fourier optics, with computed figures and worked numbers."
permalink: /docs/physics/electromagnetism/optics.html
---

Optics is electromagnetism in the case where wavelengths are small, sources are messy, and detectors respond only to average power. This page builds it in two layers. Rays are enough to design a lens. Waves are needed to say how sharp its image can be. The last section joins the two: a lens is a device that computes a Fourier transform, and an image is what survives of it.

Reflection and transmission at a surface, Brewster's angle, total internal reflection and the origin of the refractive index are on the [previous page](maxwell-and-waves.html#reflection).

## Rays from waves: Fermat's principle

A ray is the direction in which a wave carries its energy, and the idea is useful when nothing in the way has detail as small as a wavelength. The rule for rays is due to Fermat: the path taken from $A$ to $B$ makes the **optical path length** stationary,

$$
\delta\int_A^B n\,ds = 0
$$

that is, the travel time $\frac1c\int n\,ds$ does not change to first order when the path is altered slightly.

<figure class="fig">
<svg viewBox="0 0 720 310" role="img" aria-label="Left: several candidate paths from a point in air to a point in glass. Right: travel time against crossing point, with a flat minimum at the path that obeys Snell law">
  <rect class="w1" x="20" y="155" width="320" height="130"/>
  <path class="axis" d="M20 155L340 155"/>
  <path class="edge dash" d="M60,40L124.9 155L300,270"/>
  <path class="edge dash" d="M60,40L174.9 155L300,270"/>
  <path class="edge dash" d="M60,40L274.9 155L300,270"/>
  <path class="s2" d="M60,40L224.9 155L300,270"/>
  <circle class="f1" cx="60" cy="40" r="6"/>
  <circle class="f1" cx="300" cy="270" r="6"/>
  <text class="th" x="44" y="45" text-anchor="middle">A</text>
  <text class="th" x="316" y="275" text-anchor="middle">B</text>
  <text class="t2" x="28" y="145">air, n = 1</text>
  <text class="t2" x="28" y="177">glass, n = 1.5</text>
  <path class="grid" d="M224.9 95L224.9 215"/>
  <text class="t2" x="230.9" y="103">θ₁ = 55.1°</text>
  <text class="t2" x="216.9" y="229" text-anchor="end">θ₂ = 33.1°</text>
  <path class="grid" d="M440 250L700 250"/>
  <text class="t2" x="433" y="254" text-anchor="end">0</text>
  <path class="grid" d="M440 208L700 208"/>
  <text class="t2" x="433" y="212" text-anchor="end">+5%</text>
  <path class="grid" d="M440 166L700 166"/>
  <text class="t2" x="433" y="170" text-anchor="end">+10%</text>
  <path class="grid" d="M440 124L700 124"/>
  <text class="t2" x="433" y="128" text-anchor="end">+15%</text>
  <path class="grid" d="M440 82L700 82"/>
  <text class="t2" x="433" y="86" text-anchor="end">+20%</text>
  <path class="grid" d="M440 40L700 40"/>
  <text class="t2" x="433" y="44" text-anchor="end">+25%</text>
  <path class="grid" d="M440 250L440 40"/>
  <text class="t2" x="440" y="267" text-anchor="middle">0.0</text>
  <path class="grid" d="M505 250L505 40"/>
  <text class="t2" x="505" y="267" text-anchor="middle">0.25</text>
  <path class="grid" d="M570 250L570 40"/>
  <text class="t2" x="570" y="267" text-anchor="middle">0.5</text>
  <path class="grid" d="M635 250L635 40"/>
  <text class="t2" x="635" y="267" text-anchor="middle">0.75</text>
  <path class="grid" d="M700 250L700 40"/>
  <text class="t2" x="700" y="267" text-anchor="middle">1.0</text>
  <path class="axis" d="M440 40V250H700"/>
  <text class="t2" x="570" y="286" text-anchor="middle">crossing point along the surface (fraction of the way)</text>
  <text class="t2" x="410" y="28">travel time above the minimum</text>
  <path class="s1" d="M444.3 39.9L450.8 55.8L459.5 75.9L468.2 94.7L476.8 112.3L483.3 124.6L492 140.1L500.7 154.4L509.3 167.7L518 179.8L526.7 191L535.3 201.2L544 210.4L552.7 218.8L561.3 226.1L570 232.6L578.7 238L587.3 242.5L596 246L600.3 247.4L604.7 248.5L609 249.3L613.3 249.8L617.7 250L622 249.9L628.5 249.2L632.8 248.3L637.2 247.1L643.7 244.6L648 242.4L652.3 239.9L658.8 235.5L665.3 230.1L671.8 223.7L676.2 219L680.5 213.8L687 205.2L693.5 195.5L700 184.9"/>
  <circle class="head" cx="510.3" cy="169.1" r="4.5"/>
  <circle class="head" cx="564.5" cy="228.6" r="4.5"/>
  <circle class="head" cx="672.8" cy="222.7" r="4.5"/>
  <circle class="f2" cx="618.6" cy="250" r="6"/>
  <text class="th" x="618.6" y="236" text-anchor="middle">Snell’s law</text>
</svg>
<figcaption>The orange path obeys Snell’s law and sits where the time curve is flat. A path crossing slightly to either side takes the same time to first order, so waves along all of them arrive in step. Away from the minimum neighbouring paths differ in phase and cancel.</figcaption>
</figure>

This is not foresight on the part of light. A wave goes everywhere. Where the travel time is stationary, contributions from neighbouring paths arrive in phase and add; everywhere else they cancel. "Stationary" is also more accurate than "least": for some curved mirrors the actual path is longer than its neighbours. The same reasoning turns quantum amplitudes into [classical trajectories](../classical-mechanics/) of least action.

Three results follow at once:

- **Reflection** at equal angles, and **refraction** with $n_1\sin\theta_1=n_2\sin\theta_2$.
- **Bending in a graded medium.** Rays curve towards higher index. Hot air over a road has a lower index, so light from the sky bends back up and looks like water.
- **Imaging.** A perfect lens is one for which *every* path from an object point to its image point takes the same time. The middle of a converging lens is thick to delay the short, straight path until it matches the long ones round the edge.

## Lenses

For a thin lens with surface radii $R_1$ and $R_2$ (positive when the centre of curvature is on the far side), and for rays close to the axis,

$$
\frac1f = (n-1)\left(\frac{1}{R_1}-\frac{1}{R_2}\right),
\qquad
\frac{1}{s_o}+\frac{1}{s_i} = \frac1f,
\qquad
m = -\frac{s_i}{s_o}
$$

Here $s_o$ is the object distance, $s_i$ the image distance (positive on the far side) and $m$ the magnification (negative means inverted). A spherical mirror obeys the same equation with $f=R/2$ and the image on the near side.

{% include lab.html id="thin-lens" title="Object and image for a thin lens" caption="Drag the object. Outside the focal length the image is real and inverted; at twice the focal length it is the same size. Bring the object to F and the image runs off to infinity, then reappears on the same side: upright, enlarged and virtual, which is how a magnifying glass works. A diverging lens never forms a real image of a real object. Switch to the fan to see that every ray from the tip passes through the image, not only the three that are easy to draw." %}

**Worked example.** A 50 mm camera lens photographs a person 1.8 m tall at 3 m. Then $1/s_i=1/50-1/3000$ gives $s_i=50.8$ mm: focusing from infinity moved the lens by 0.8 mm. The image is $1800\times50.8/3000=30$ mm tall, which just fits the long side of a 36 mm frame.

### Ray matrices

Following rays through many elements is easier in matrix form. Near the axis a ray is a height $y$ and an angle $\theta$, and each element acts linearly on the pair:

| Element | Matrix acting on $(y,\theta)$ |
|---|---|
| Free space, length $d$ | $\begin{pmatrix}1&d\\0&1\end{pmatrix}$ |
| Thin lens or mirror, focal length $f$ | $\begin{pmatrix}1&0\\-1/f&1\end{pmatrix}$ |
| Curved surface, $n_1\to n_2$, radius $R$ | $\begin{pmatrix}1&0\\-\frac{n_2-n_1}{n_2R}&\frac{n_1}{n_2}\end{pmatrix}$ |

Multiply them with the first element on the right. In the product $\begin{pmatrix}A&B\\C&D\end{pmatrix}$, $C=-1/f$ gives the focal length of the whole system, and $B=0$ means that input and output planes are object and image, with magnification $A$.

**Worked example: a telephoto lens.** Put a 100 mm lens 60 mm in front of a $-50$ mm lens. The product gives

$$
\frac1f = \frac{1}{f_1}+\frac{1}{f_2}-\frac{d}{f_1f_2} = 0.010-0.020+0.012 = \frac{1}{500\ \text{mm}}
$$

The focus lies $f(1-d/f_1)=200$ mm behind the second lens. A lens of 500 mm focal length therefore fits in 260 mm.

The same matrices decide whether light can bounce for ever between two mirrors of radii $R_1$, $R_2$ a distance $L$ apart. The round trip stays bounded if

$$
0 \le \left(1-\frac{L}{R_1}\right)\left(1-\frac{L}{R_2}\right) \le 1
$$

which is the stability condition for a laser cavity.

### Aberrations

The lens formulas replace $\sin\theta$ by $\theta$. The next term, $\theta^3/6$, produces errors that no choice of focus removes.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 430" role="img" aria-label="Exact ray traces through a plano-convex lens in both orientations. With the flat side towards the parallel beam the rays cross over a long stretch of the axis; with the curved side first they nearly meet at a point">
  <text class="th" x="210" y="20" text-anchor="middle">The lens and the beam, to scale</text>
  <text class="th" x="592" y="20" text-anchor="middle">Around the focus</text>
  <text class="t2" x="592" y="37" text-anchor="middle">length ×3, height ×20 of the left view</text>
  <text x="14" y="47">Flat side first</text>
  <path class="w1" d="M114.8 189.1L116.6 184.8L118.3 180.5L119.8 176.2L121.2 172L122.5 167.7L123.6 163.4L124.6 159.2L125.5 154.9L126.3 150.6L126.9 146.3L127.5 142.1L127.9 137.8L128.2 133.5L128.3 129.3L128.4 125L128.3 120.7L128.2 116.5L127.9 112.2L127.5 107.9L126.9 103.7L126.3 99.4L125.5 95.1L124.6 90.8L123.6 86.6L122.5 82.3L121.2 78L119.8 73.8L118.3 69.5L116.6 65.2L114.8 61L110 61L110 189.1Z"/>
  <path class="grid" d="M14 125L420 125"/>
  <rect class="box" x="484" y="53" width="220" height="144" rx="4"/>
  <path class="grid" d="M484 125L704 125"/>
  <path class="edge dash" d="M640 53L640 197"/>
  <path class="s2" d="M18.5 179.9L118.5 179.9L445.6 113.3"/>
  <path class="s2" d="M484 152.7L557.4 53"/>
  <path class="s2" d="M18.5 161.6L124.1 161.6L445.6 121"/>
  <path class="s2" d="M496.3 197L667.4 53"/>
  <path class="s2" d="M18.5 143.3L127.3 143.3L445.6 124"/>
  <path class="s2" d="M484 182.4L704 93.3"/>
  <path class="s2" d="M18.5 106.7L127.3 106.7L445.6 126"/>
  <path class="s2" d="M484 67.6L704 156.7"/>
  <path class="s2" d="M18.5 88.4L124.1 88.4L445.6 129"/>
  <path class="s2" d="M496.3 53L667.4 197"/>
  <path class="s2" d="M18.5 70.1L118.5 70.1L445.6 136.7"/>
  <path class="s2" d="M484 97.3L557.4 197"/>
  <text class="t2" x="634" y="212" text-anchor="middle">paraxial focus</text>
  <text class="t2" x="594" y="228" text-anchor="middle">edge rays focus 14.8 mm short</text>
  <text x="14" y="242">Curved side first</text>
  <path class="w1" d="M123.6 384.1L121.8 379.8L120.1 375.5L118.6 371.2L117.2 367L115.9 362.7L114.8 358.4L113.7 354.2L112.9 349.9L112.1 345.6L111.5 341.4L110.9 337.1L110.5 332.8L110.2 328.5L110.1 324.3L110 320L110.1 315.7L110.2 311.5L110.5 307.2L110.9 302.9L111.5 298.6L112.1 294.4L112.9 290.1L113.7 285.8L114.8 281.6L115.9 277.3L117.2 273L118.6 268.8L120.1 264.5L121.8 260.2L123.6 255.9L128.4 255.9L128.4 384.1Z"/>
  <path class="grid" d="M14 320L420 320"/>
  <rect class="box" x="484" y="248" width="220" height="144" rx="4"/>
  <path class="grid" d="M484 320L704 320"/>
  <path class="edge dash" d="M640 248L640 392"/>
  <path class="s2" d="M18.5 374.9L119.9 374.9L128.4 373.8L433.5 315.5"/>
  <path class="s2" d="M550.1 392L663.1 248"/>
  <path class="s2" d="M18.5 356.6L114.3 356.6L128.4 355.5L433.5 317.9"/>
  <path class="s2" d="M537.7 392L704 255.5"/>
  <path class="s2" d="M18.5 338.3L111.1 338.3L128.4 337.6L433.5 319.2"/>
  <path class="s2" d="M484 381.3L704 292.8"/>
  <path class="s2" d="M18.5 301.7L111.1 301.7L128.4 302.4L433.5 320.8"/>
  <path class="s2" d="M484 258.7L704 347.2"/>
  <path class="s2" d="M18.5 283.4L114.3 283.4L128.4 284.5L433.5 322.1"/>
  <path class="s2" d="M537.7 248L704 384.5"/>
  <path class="s2" d="M18.5 265.1L119.9 265.1L128.4 266.2L433.5 324.5"/>
  <path class="s2" d="M550.1 248L663.1 392"/>
  <text class="t2" x="634" y="407" text-anchor="middle">paraxial focus</text>
  <text class="t2" x="594" y="423" text-anchor="middle">edge rays focus 3.7 mm short</text>
</svg>
<figcaption>Exact Snell’s-law traces for the same glass lens (f = 100 mm, n = 1.517) turned both ways round. In the lower case both surfaces share the bending and the focal error is about a quarter as large. The rule of thumb: put the more curved side towards the more nearly parallel light.</figcaption>
</figure>

| Aberration | What it does | Usual remedy |
|---|---|---|
| Spherical | Edge and centre rays focus at different depths | Share the bending; aspheric surface; stop down |
| Coma | Off-axis points grow comet tails | Symmetrical design; place the stop well |
| Astigmatism | Off-axis points focus to two separate lines | Separated elements |
| Field curvature | The sharp image lies on a bowl | Combine positive and negative elements apart |
| Distortion | Straight lines bow, though focus stays sharp | Symmetry about the stop; correct in software |
| Chromatic | Colours focus at different depths or sizes | Two or more glasses; mirrors |

**Worked example: an achromat.** Dispersion is summarised by the Abbe number $V=(n_d-1)/(n_F-n_C)$, large for weak dispersion. A thin lens has a focal shift of about $f/V$ between blue and red: 1.6 mm for 100 mm of N-BK7 crown ($V=64.17$). Two lenses in contact cancel it if

$$
\frac{1}{f_1V_1}+\frac{1}{f_2V_2} = 0
$$

Pairing N-BK7 with N-F2 flint ($V=36.43$) for a total of 100 mm needs a $+43.2$ mm crown and a $-76.1$ mm flint. The flint undoes all of the colour spread but only part of the focusing.

## Interference

Detectors cannot follow $10^{14}$ oscillations per second. They measure the average of $E^2$, and the square of a sum contains a cross term. For two waves with phase difference $\delta$,

$$
I = I_1+I_2+2\sqrt{I_1I_2}\,\cos\delta
$$

For equal beams this runs between 0 and $4I_1$. Energy is not created or lost: the average is still $2I_1$, and what is missing from the dark fringes is in the bright ones.

In Young's experiment the phase comes from the path difference between two slits a distance $d$ apart: $\delta=2\pi d\sin\theta/\lambda$. Bright fringes lie at $d\sin\theta=m\lambda$, a distance $\lambda L/d$ apart on a screen at distance $L$. Slits 50 µm apart in red light at 633 nm give fringes 12.7 mm apart at one metre, a pattern 20,000 times larger than the wavelength.

## Diffraction

Diffraction is interference among the many parts of one wavefront. By the **Huygens–Fresnel principle**, each point of an opening acts as a source of secondary waves, and the field beyond is their sum, with each phase set by the distance travelled.

How the pattern looks depends on the **Fresnel number**, the size of the opening squared over wavelength times distance.

<figure class="fig">
<svg viewBox="0 0 720 250" role="img" aria-label="Intensity behind a single slit at four distances, from a sharp shadow with edge ripples to the broad sinc-squared pattern">
  <text class="th" x="94" y="20" text-anchor="middle">N = 25</text>
  <rect class="w4" x="75.8" y="50" width="36.4" height="150"/>
  <path class="axis" d="M14 200L174 200"/>
  <path class="s1" d="M14 200L55.5 200L66.4 199.8L69.3 199.6L71.1 199.1L72.2 198.5L73.3 197.1L74.4 193.9L75.1 189.4L76.2 174.3L76.9 154.9L78.4 97.6L78.7 88.7L79.1 87.8L79.5 96.2L80.5 139.9L80.9 136L81.6 103.9L82 102.4L82.7 133.8L83.1 130.8L83.5 112.3L83.8 105L84.5 133.3L85.3 106.2L86 131.7L86.4 113.7L86.7 110.8L87.1 130.3L87.8 109.1L88.2 128.9L88.9 110.8L89.3 130.4L89.6 113.6L90.4 127.2L90.7 109.3L91.1 129.5L91.5 112.6L91.8 123.1L92.5 116.7L92.9 124.7L93.3 113.4L93.6 126.7L94 112.4L94.4 126.7L94.7 113.4L95.1 124.7L95.5 116.7L96.2 123.1L96.5 112.6L96.9 129.5L97.3 109.3L97.6 127.2L98.4 113.6L98.7 130.4L99.1 110.8L99.8 128.9L100.2 109.1L100.9 130.3L101.3 110.8L101.6 113.7L102 131.7L102.7 106.2L103.5 133.3L104.2 105L104.5 112.3L104.9 130.8L105.3 133.8L106 102.4L106.4 103.9L107.1 136L107.5 139.9L108.5 96.2L108.9 87.8L109.3 88.7L109.6 97.6L111.1 154.9L112.2 180.9L112.9 189.4L113.6 193.9L114.4 196.4L115.5 198.1L116.5 198.9L118 199.4L122.7 199.9L174 200"/>
  <path class="edge dash" d="M14 120L174 120"/>
  <text class="t2" x="94" y="222" text-anchor="middle">sharp shadow, fringed edges</text>
  <text class="th" x="272" y="20" text-anchor="middle">N = 4</text>
  <rect class="w4" x="253.8" y="50" width="36.4" height="150"/>
  <path class="axis" d="M192 200L352 200"/>
  <path class="s1" d="M192 200L198.2 199.9L199.3 200L200.4 199.9L201.5 200L202.5 199.8L204 200L205.1 199.8L206.2 200L207.3 199.8L208.4 200L209.5 199.8L210.5 200L211.6 199.8L213.1 200L214.2 199.8L215.3 200L216.4 199.7L217.5 200L218.5 199.7L219.6 200L220.7 199.7L222.2 199.9L223.3 199.6L224.4 199.9L225.5 199.6L226.5 199.9L227.6 199.5L228.7 199.9L229.8 199.5L231.3 199.8L232.4 199.3L233.5 199.8L234.5 199.2L235.6 199.8L236.7 199L237.8 199.7L238.2 199.6L238.9 198.8L239.3 198.8L240 199.5L240.4 199.5L241.1 198.5L241.5 198.3L242.2 199.1L242.5 199.3L243.6 197.7L244.7 198.8L245.1 198.4L245.8 196.7L246.2 196.7L246.9 197.9L247.3 197.6L248 195.1L248.4 194.6L249.1 195.9L249.5 195.9L250.5 190.7L250.9 190.5L251.3 191.4L251.6 191.7L252 190.2L252.7 183.3L253.1 181.4L253.5 181.6L253.8 182.1L254.2 180.8L255.3 164.4L255.6 161.7L256 161.5L256.4 161L256.7 156.8L257.8 129.6L258.2 125.9L258.5 125.7L258.9 125L259.3 119.8L260.4 89.1L260.7 87.3L261.5 97.1L261.8 99.8L262.2 97.9L262.9 91.1L263.3 94.3L264.4 128.3L264.7 136.8L265.1 140.3L265.5 139.3L266.9 121L267.3 119.3L268 119.3L268.4 117.8L269.5 104L269.8 102.9L270.2 106.3L271.3 129.8L271.6 134.9L272 136.6L272.4 134.9L272.7 129.8L273.8 106.3L274.2 102.9L274.5 104L275.6 117.8L276 119.3L276.7 119.3L277.1 121L278.5 139.3L278.9 140.3L279.3 136.8L279.6 128.3L280.7 94.3L281.1 91.1L281.8 97.9L282.2 99.8L282.5 97.1L283.3 87.3L283.6 89.1L284.7 119.8L285.1 125L285.5 125.7L285.8 125.9L286.2 129.6L287.3 156.8L287.6 161L288 161.5L288.4 161.7L288.7 164.4L289.8 180.8L290.2 182.1L290.5 181.6L290.9 181.4L291.3 183.3L292 190.2L292.4 191.7L292.7 191.4L293.1 190.5L293.5 190.7L294.5 195.9L294.9 195.9L295.6 194.6L296 195.1L296.7 197.6L297.1 197.9L297.8 196.7L298.2 196.7L298.9 198.4L299.3 198.8L300.4 197.7L301.5 199.3L301.8 199.1L302.5 198.3L302.9 198.5L303.6 199.5L304 199.5L304.7 198.8L305.1 198.8L305.8 199.6L306.2 199.7L307.3 199L308.4 199.8L309.5 199.2L310.5 199.8L311.6 199.3L312.7 199.8L314.2 199.5L315.3 199.9L316.4 199.5L317.5 199.9L318.5 199.6L319.6 199.9L320.7 199.6L321.8 199.9L323.3 199.7L324.4 200L325.5 199.7L326.5 200L327.6 199.7L328.7 200L329.8 199.8L330.9 200L332.4 199.8L333.5 200L334.5 199.8L335.6 200L336.7 199.8L337.8 200L338.9 199.8L340 200L341.5 199.8L342.5 200L343.6 199.9L344.7 200L345.8 199.9L352 200"/>
  <text class="t2" x="272" y="222" text-anchor="middle">ripples reach the middle</text>
  <text class="th" x="450" y="20" text-anchor="middle">N = 1</text>
  <rect class="w4" x="431.8" y="50" width="36.4" height="150"/>
  <path class="axis" d="M370 200L530 200"/>
  <path class="s1" d="M370 199.8L372.9 199.5L377.6 200L382 199.3L386.7 199.9L391.1 199.1L395.5 199.9L396.5 199.7L399.1 198.8L400.2 198.6L401.3 198.7L403.5 199.5L404.5 199.7L405.6 199.5L408.5 197.8L409.6 197.5L410.7 197.8L412.5 198.9L413.6 199.2L414.4 199L415.1 198.5L417.6 195.4L418.4 194.8L419.1 194.6L420.2 195.1L422 196.7L422.7 196.9L423.1 196.8L423.8 196.2L424.5 194.8L427.5 185.5L428.5 183.2L428.9 182.9L429.6 182.7L431.5 184.1L432.2 184L432.5 183.6L433.3 181.7L433.6 180.1L434.7 172.6L438 137.1L439.1 128.4L439.8 125.1L440.5 123.6L440.9 123.5L441.3 123.6L442.4 124.6L442.7 124.8L443.1 124.7L443.8 123.4L444.2 122.1L444.9 117.8L445.6 111.5L448.5 79.9L449.3 75.3L449.6 74.1L450 73.7L450.4 74.1L450.7 75.3L451.5 79.9L454.4 111.5L455.1 117.8L455.8 122.1L456.2 123.4L456.9 124.7L457.3 124.8L457.6 124.6L458.7 123.6L459.1 123.5L459.5 123.6L460.2 125.1L460.9 128.4L462 137.1L465.3 172.6L466.4 180.1L466.7 181.7L467.5 183.6L467.8 184L468.5 184.1L470.4 182.7L471.1 182.9L471.5 183.2L472.5 185.5L475.5 194.8L476.2 196.2L476.9 196.8L477.3 196.9L478 196.7L479.8 195.1L480.9 194.6L481.6 194.8L482.4 195.4L484.9 198.5L485.6 199L486.4 199.2L487.5 198.9L489.3 197.8L490.4 197.5L491.5 197.8L494.4 199.5L495.5 199.7L496.5 199.5L498.7 198.7L499.8 198.6L500.9 198.8L503.5 199.7L504.5 199.9L508.9 199.1L513.3 199.9L518 199.3L522.4 200L527.1 199.5L530 199.8"/>
  <text class="t2" x="450" y="222" text-anchor="middle">one bright peak</text>
  <text class="th" x="628" y="20" text-anchor="middle">N = 0.1</text>
  <rect class="w4" x="609.8" y="50" width="36.4" height="150"/>
  <path class="axis" d="M548 200L708 200"/>
  <path class="s1" d="M548 198.1L550.9 197L553.8 195.7L556.7 194L559.3 192.2L564.7 187.5L570.5 181.1L575.3 174.9L580.4 167.5L596.4 141.8L601.8 133.5L606.9 126.5L611.3 121.4L615.6 117.2L617.8 115.6L620 114.2L622.2 113.2L624 112.6L626.2 112.1L628 112L629.8 112.1L632 112.6L633.8 113.2L636 114.2L638.2 115.6L640.4 117.2L644.7 121.4L649.1 126.5L654.2 133.5L659.6 141.8L675.6 167.5L680.7 174.9L685.5 181.1L691.3 187.5L696.7 192.2L699.3 194L702.2 195.7L705.1 197L708 198.1"/>
  <text class="t2" x="628" y="222" text-anchor="middle">far-field pattern</text>
  <text class="t2" x="628" y="240" text-anchor="middle">(drawn ×3)</text>
</svg>
<figcaption>Computed intensity behind a slit (shaded band: the geometric shadow of the opening) as the screen moves away. <em>N</em> = (<em>a</em>/2)²/λ<em>z</em> is the Fresnel number. The dashed line is the level without the slit. For a 0.2 mm slit in 500 nm light, <em>N</em> = 1 is 2 cm away and <em>N</em> = 0.1 is 20 cm.</figcaption>
</figure>

At a large Fresnel number (Fresnel or near-field diffraction) the curvature of the secondary waves matters. One result persuaded sceptics of the wave theory in 1818: there is a bright spot at the centre of the shadow of a disc, where all paths round the edge are equal. At a small Fresnel number (Fraunhofer or far field) only the *direction* matters, and the sum becomes a Fourier transform of the opening:

$$
E(\theta) \propto \int_\text{opening} e^{-ikx\sin\theta}\,dx
$$

A lens brings this far-field pattern from infinity to its focal plane, so every focused image contains it. For a slit of width $a$, and for $N$ such slits with spacing $d$,

$$
\frac{I}{I_0} = \left(\frac{\sin\alpha}{\alpha}\right)^2\left(\frac{\sin N\beta}{N\sin\beta}\right)^2,
\qquad
\alpha=\frac{\pi a\sin\theta}{\lambda},\quad
\beta=\frac{\pi d\sin\theta}{\lambda}
$$

The rule to remember is reciprocity: small features make wide patterns. The slit width controls the broad envelope, the spacing controls the fringes within it, and the number of slits controls how sharp each fringe is.

{% include lab.html id="diffraction" title="Diffraction from one slit to twelve" caption="Start by narrowing the slits: the envelope widens, but the fringes stay where they are. Then widen the spacing: the fringes close up under a fixed envelope. Raise the number of slits and each bright line sharpens, with faint side peaks between, while its position does not move. When the spacing is a whole multiple of the width, that order is missing. In white light the centre stays white and each higher order becomes a spectrum. Colours are computed from the CIE response of the eye, within the limits of your screen." %}

### Gratings

A grating is the case of large $N$. Its principal maxima sit at $d\sin\theta=m\lambda$, so it separates colours by angle. Each line has a half-width set by the total width $Nd$ of the illuminated area, and two wavelengths can be told apart if they differ by $\Delta\lambda$ with

$$
\frac{\lambda}{\Delta\lambda} = mN
$$

**Worked example.** A grating with 600 lines per millimetre sends the 589 nm sodium light to $20.7^\circ$ in first order. A beam 25 mm wide covers 15 000 lines and resolves 0.04 nm. Splitting the sodium pair, 0.6 nm apart, needs only 1000 lines.

Crystals act as three-dimensional gratings for X-rays, with atomic planes in place of lines; see [structure determination](../condensed-matter/experimental-techniques.html).

### Circular apertures and resolution

A round opening of diameter $D$ gives the **Airy pattern**, a central disc with faint rings:

$$
\frac{I(\theta)}{I_0} = \left[\frac{2J_1(x)}{x}\right]^2,
\qquad
x = \frac{\pi D\sin\theta}{\lambda},
\qquad
\sin\theta_1 = 1.22\,\frac{\lambda}{D}
$$

The first dark ring, at $\theta_1$, encloses 84% of the light. This is the smallest spot that a perfect telescope or camera can make of a star. **Rayleigh's criterion** calls two points resolved when the centre of one falls on the first dark ring of the other.

<figure class="fig">
<svg viewBox="0 0 720 270" role="img" aria-label="Images of two equal point sources at three separations: unresolved, just resolved at the Rayleigh criterion, and clearly resolved">
  <text class="th" x="122" y="20" text-anchor="middle">0.7 × Rayleigh: one blob</text>
  <path class="w1" d="M16 211.5L24.8 211.9L30.1 211.9L34.5 211.5L44.3 210.1L48.7 209.8L53.1 210.1L61 211.6L62.8 211.8L64.6 211.7L67.2 211.1L69 210.1L70.8 208.6L72.5 206.5L75.2 202.3L77 198.6L79.6 191.7L82.3 183.5L86.7 167L94.6 133.4L98.2 119.3L101.7 106.8L105.2 96.4L107 92.1L108.8 88.4L110.5 85.3L113.2 81.6L114.9 79.8L117.6 77.9L119.3 77.1L122 76.7L124.7 77.1L126.4 77.9L129.1 79.8L130.8 81.6L133.5 85.3L135.3 88.4L137 92.1L138.8 96.4L142.3 106.8L145.8 119.3L149.4 133.4L157.3 167L161.8 183.5L164.4 191.7L167.1 198.6L168.8 202.3L171.5 206.5L173.2 208.6L175 210.1L176.8 211.1L179.4 211.7L181.2 211.8L182.9 211.6L190.9 210.1L195.3 209.8L199.7 210.1L209.4 211.5L213.9 211.9L219.2 211.9L228 211.5V212H16Z"/>
  <path class="s2 dash" d="M16 211.9L26.6 212L43.4 211.6L61 212L66.3 211.6L76.1 210.3L79.6 210.1L84 210.4L92 211.8L94.6 212L96.4 211.8L98.2 211.2L100.8 209.5L103.5 206.5L106.1 202L108.8 195.8L111.4 187.9L115.8 171.4L125.5 129.4L128.2 119.7L129.9 114.2L131.7 109.8L133.5 106.6L135.3 104.6L136.1 104.1L137 104L137.9 104.2L138.8 104.7L140.6 106.8L142.3 110.1L145 117.2L148.5 129.8L157.3 168.1L161.8 185.2L164.4 193.6L166.2 198.3L168.8 203.9L171.5 207.8L173.2 209.6L175 210.9L176.8 211.6L178.5 211.9L181.2 211.9L190 210.4L194.4 210.1L198 210.3L207.7 211.6L212.1 211.9L217.4 212L228 211.6"/>
  <path class="s3 dash" d="M16 211.6L26.6 212L31.9 211.9L36.3 211.6L46 210.3L49.6 210.1L54 210.4L62.8 211.9L65.5 211.9L67.2 211.6L69 210.9L70.8 209.6L72.5 207.8L75.2 203.9L77.8 198.3L79.6 193.6L82.3 185.2L86.7 168.1L95.5 129.8L99 117.2L101.7 110.1L103.5 106.8L105.2 104.7L106.1 104.2L107 104L107.9 104.1L108.8 104.6L110.5 106.6L112.3 109.8L114 114.2L115.8 119.7L118.5 129.4L128.2 171.4L132.6 187.9L135.3 195.8L137.9 202L140.6 206.5L143.2 209.5L145.8 211.2L147.6 211.8L149.4 212L152 211.8L160 210.4L164.4 210.1L167.9 210.3L177.7 211.6L182.9 212L200.6 211.6L217.4 212L228 211.9"/>
  <path class="axis" d="M16 212L228 212"/>
  <text class="th" x="360" y="20" text-anchor="middle">1.0 × Rayleigh: 26% dip</text>
  <path class="w1" d="M254 211.7L261.1 211.9L265.5 211.8L269.9 211.3L277.9 210.1L282.3 209.8L286.7 210.1L294.6 211.7L297.3 211.8L299.1 211.4L300.8 210.7L302.6 209.4L304.4 207.5L306.1 204.9L307 203.4L308.8 199.6L310.5 195L313.2 186.7L314.9 180.3L317.6 169.5L326.4 130.7L328.2 123.9L330 117.9L332.6 110.7L334.4 107.3L336.1 105.1L337 104.5L337.9 104.1L338.8 104L339.7 104.2L340.6 104.7L341.4 105.4L342.3 106.3L344.1 108.7L346.8 113.5L352.1 124.3L354.7 128.7L356.5 130.8L357.4 131.6L359.1 132.5L360 132.6L360.9 132.5L362.7 131.6L363.5 130.8L365.3 128.7L367.9 124.3L375 110.2L377.7 106.3L379.4 104.7L380.3 104.2L381.2 104L382.1 104.1L383 104.5L383.9 105.1L384.7 106.1L386.5 108.9L388.3 112.9L390 117.9L391.8 123.9L395.3 138.1L403.3 173.2L405.9 183.6L407.7 189.7L410.4 197.4L412.1 201.6L414.8 206.3L415.6 207.5L417.4 209.4L418.3 210.1L420.1 211.1L422.7 211.8L425.4 211.7L433.3 210.1L437.7 209.8L442.1 210.1L450.1 211.3L454.5 211.8L458.9 211.9L466 211.7V212H254Z"/>
  <path class="s2 dash" d="M254 211.8L269.9 212L287.6 211.6L305.2 212L309.6 211.7L319.4 210.4L323.8 210.1L328.2 210.4L336.1 211.8L338.8 212L340.6 211.8L342.3 211.3L345 209.7L347.6 206.9L349.4 204.1L352.1 198.6L353.8 194L356.5 185.7L359.1 175.9L368.8 133.9L372.4 120.5L375 112.5L376.8 108.5L378.6 105.7L379.4 104.8L380.3 104.2L381.2 104L382.1 104.1L383 104.5L384.7 106.4L386.5 109.6L389.1 116.5L390.9 122.3L393.6 132.5L401.5 167.1L405.9 184.4L408.6 193L410.4 197.7L413 203.5L415.6 207.5L417.4 209.4L419.2 210.7L420.9 211.5L422.7 211.9L426.3 211.9L434.2 210.4L438.6 210.1L443 210.4L455.4 211.9L459.8 212L466 211.8"/>
  <path class="s3 dash" d="M254 211.8L260.2 212L264.6 211.9L277 210.4L281.4 210.1L285.8 210.4L293.8 211.9L297.3 211.9L299.1 211.5L300.8 210.7L302.6 209.4L304.4 207.5L307 203.5L309.6 197.7L311.4 193L314.1 184.4L318.5 167.1L326.4 132.5L329.1 122.3L330.9 116.5L333.5 109.6L335.3 106.4L337 104.5L337.9 104.1L338.8 104L339.7 104.2L340.6 104.8L341.4 105.7L343.2 108.5L345 112.5L347.6 120.5L351.2 133.9L360.9 175.9L363.5 185.7L366.2 194L367.9 198.6L370.6 204.1L372.4 206.9L375 209.7L377.7 211.3L379.4 211.8L381.2 212L383.9 211.8L391.8 210.4L396.2 210.1L400.6 210.4L410.4 211.7L414.8 212L432.4 211.6L450.1 212L466 211.8"/>
  <path class="axis" d="M254 212L466 212"/>
  <path class="edge" d="M338.6 230L375.1 230"/>
  <path class="head" d="M381.4 230L373.2 226.3L373.2 233.7Z"/>
  <path class="edge" d="M381.4 230L344.9 230"/>
  <path class="head" d="M338.6 230L346.8 233.7L346.8 226.3Z"/>
  <text class="t2" x="360" y="250" text-anchor="middle">1.22 λ/D</text>
  <text class="th" x="598" y="20" text-anchor="middle">1.6 × Rayleigh: separate</text>
  <path class="w1" d="M492 211.6L501.7 210.2L506.1 210L510.6 210.3L519.4 211.9L521.1 212L522.9 211.8L524.7 211.3L525.6 210.9L527.3 209.6L529.1 207.8L530.9 205.4L533.5 200.4L535.3 196.2L537 191.2L539.7 182.4L543.2 168.6L552.1 130.6L555.6 117.8L558.3 110.4L560 106.8L561.8 104.4L562.7 103.7L563.5 103.3L564.4 103.3L565.3 103.6L566.2 104.2L567.1 105.1L568 106.4L569.7 109.9L572.4 117.2L574.1 123.4L576.8 134L583.9 166.1L586.5 177.4L589.2 187.2L590.9 192.7L592.7 197.1L593.6 198.8L595.4 201.4L596.2 202.3L597.1 202.8L598 202.9L598.9 202.8L599.8 202.3L600.6 201.4L601.5 200.3L603.3 197.1L605.1 192.7L607.7 184.1L611.3 170L619.2 134L621.9 123.4L623.6 117.2L626.3 109.9L628 106.4L628.9 105.1L629.8 104.2L630.7 103.6L631.6 103.3L632.5 103.3L633.3 103.7L634.2 104.4L635.1 105.4L636.9 108.4L637.8 110.4L639.5 115L641.3 120.7L643.9 130.6L652.8 168.6L656.3 182.4L659 191.2L660.7 196.2L662.5 200.4L665.1 205.4L666.9 207.8L668.7 209.6L670.4 210.9L671.3 211.3L673.1 211.8L674.9 212L676.6 211.9L685.5 210.3L689.9 210L694.3 210.2L704 211.6V212H492Z"/>
  <path class="s2 dash" d="M492 211.9L503.5 211.8L520.3 212L538.8 211.6L555.6 212L560.9 211.6L571.5 210.3L575 210.1L578.6 210.3L586.5 211.7L590 212L592.7 211.5L595.4 210.1L598 207.5L600.6 203.3L603.3 197.6L606 190.1L608.6 181L611.3 170.6L621 128.7L623.6 119L625.4 113.7L627.1 109.4L628.9 106.3L630.7 104.5L631.6 104.1L632.5 104L633.3 104.3L634.2 104.9L636 107.1L637.8 110.5L640.4 117.8L643.9 130.6L652.8 168.9L656.3 182.8L659 191.6L660.7 196.6L662.5 200.8L665.1 205.7L666.9 208.1L668.7 209.8L670.4 211L673.1 211.8L674.9 212L676.6 211.9L684.6 210.5L689 210.1L693.4 210.3L704 211.7"/>
  <path class="s3 dash" d="M492 211.7L502.6 210.3L507 210.1L511.4 210.5L519.4 211.9L521.1 212L522.9 211.8L525.6 211L527.3 209.8L529.1 208.1L530.9 205.7L533.5 200.8L535.3 196.6L537 191.6L539.7 182.8L543.2 168.9L552.1 130.6L555.6 117.8L558.3 110.5L560 107.1L561.8 104.9L562.7 104.3L563.5 104L564.4 104.1L565.3 104.5L567.1 106.3L568.9 109.4L570.6 113.7L572.4 119L575 128.7L584.8 170.6L587.4 181L590 190.1L592.7 197.6L595.4 203.3L598 207.5L600.6 210.1L603.3 211.5L606 212L609.5 211.7L617.4 210.3L621 210.1L624.5 210.3L635.1 211.6L640.4 212L657.2 211.6L675.7 212L692.5 211.8L704 211.9"/>
  <path class="axis" d="M492 212L704 212"/>
  <text class="t2" x="22" y="56">sum (shaded)</text>
  <text class="t2" x="480" y="250">each source alone (dashed)</text>
</svg>
<figcaption>Cross-sections of overlapping Airy patterns from two equal, mutually incoherent points. Diffraction blurs detail smoothly; the Rayleigh criterion marks a convenient place on a sliding scale, not a wall. A clean enough signal can be fitted for separations below it.</figcaption>
</figure>

| Instrument | Aperture, wavelength | Limit $1.22\lambda/D$ |
|---|---|---|
| Eye in daylight | 3 mm, 550 nm | 46″, or 0.06 mm at 25 cm |
| Hubble | 2.4 m, 550 nm | 0.058″ |
| Webb | 6.5 m, 2.0 µm | 0.077″ |
| Event Horizon Telescope | about 10 700 km, 1.3 mm | about 25 µas (quoted as $\lambda/D$) |

The Airy disc in a camera has diameter $2.44\lambda N$, where $N=f/D$ is the f-number. At f/8 in green light that is 11 µm, larger than most camera pixels. Stopping down reduces aberrations and increases diffraction, which is why many lenses are sharpest at a middle aperture. Large ground-based telescopes are limited by air turbulence to about 0.5″ unless adaptive optics corrects the wavefront.

## Coherence

Two lamps do not make fringes. The phase of ordinary light wanders at random, and fringes wash out unless the two beams share the same wandering. **Coherence** measures how far apart, in time or across the beam, the phase is still predictable.

**Along the beam.** A source of spectral width $\Delta\lambda$ keeps its phase over the coherence length

$$
\ell_c \approx \frac{\lambda^2}{\Delta\lambda} = \frac{c}{\Delta\nu}
$$

Each wavelength makes its own fringes, and after a path difference of $\ell_c$ they have drifted out of step. The numerical factor depends on the shape of the spectrum.

| Source | Width | Coherence length |
|---|---|---|
| White light | 300 nm | 1 µm |
| Red LED | 20 nm | 20 µm |
| Single-mode helium–neon laser | 1 MHz | 300 m |
| Narrow-line fibre laser | 1 kHz | 300 km |

A short coherence length can be useful. Optical coherence tomography interferes broadband light reflected from the eye with a reference beam. Fringes appear only when the two paths match, so scanning the reference picks out depth to within a few micrometres. At the other extreme, [gravitational-wave detectors](../relativity/gravitational-waves.html) use a very stable laser to compare kilometre-long arms.

**Across the beam.** An extended source of angular size $\Theta$ produces overlapping, shifted fringe patterns. Light is coherent over a width of about $\lambda/\Theta$. For the Sun ($0.53^\circ$) that is 60 µm, and for a star it can be metres. In 1920 Michelson and Pease used this in reverse. They saw the fringes from Betelgeuse vanish with mirrors 3.07 m apart, and from $1.22\lambda/\Theta$ obtained a diameter of 0.047″. Radio interferometers use the general form (the van Cittert–Zernike theorem): the fringe visibility measured at many separations is the Fourier transform of the image on the sky.

## Thin films

Light reflected from the front and back of a thin film interferes. At normal incidence the path difference is $2nt$ for a film of index $n$ and thickness $t$. In addition, a reflection from a *higher* index flips the sign of $\mathbf{E}$, and one from a lower index does not.

- **Soap film in air:** one flip. Bright when $2nt=(m+\tfrac12)\lambda$, and *black* when the film is much thinner than a wavelength, just before it bursts.
- **Coating of intermediate index on glass:** two flips, which cancel. Dark when $2nt=(m+\tfrac12)\lambda$, first at a quarter-wave thickness.

For the cancellation to be complete the two reflections must also be equally strong, which needs $n=\sqrt{n_\text{glass}}\approx1.23$. No durable solid has so low an index. Magnesium fluoride (1.38) is the usual compromise.

<figure class="fig">
<svg viewBox="0 0 720 320" role="img" aria-label="Left: reflectance of bare glass, a single magnesium fluoride layer and a three-layer coating across the visible. Right: reflectance of quarter-wave stacks with 1, 3 and 8 pairs of layers">
  <text class="th" x="198" y="20" text-anchor="middle">Suppressing reflection</text>
  <path class="grid" d="M56 266L340 266"/>
  <text class="t2" x="49" y="270" text-anchor="end">0%</text>
  <path class="grid" d="M56 222.8L340 222.8"/>
  <text class="t2" x="49" y="226.8" text-anchor="end">1%</text>
  <path class="grid" d="M56 179.6L340 179.6"/>
  <text class="t2" x="49" y="183.6" text-anchor="end">2%</text>
  <path class="grid" d="M56 136.4L340 136.4"/>
  <text class="t2" x="49" y="140.4" text-anchor="end">3%</text>
  <path class="grid" d="M56 93.2L340 93.2"/>
  <text class="t2" x="49" y="97.2" text-anchor="end">4%</text>
  <path class="grid" d="M56 50L340 50"/>
  <text class="t2" x="49" y="54" text-anchor="end">5%</text>
  <path class="grid" d="M56 266L56 50"/>
  <text class="t2" x="56" y="283" text-anchor="middle">400</text>
  <path class="grid" d="M150.7 266L150.7 50"/>
  <text class="t2" x="150.7" y="283" text-anchor="middle">500</text>
  <path class="grid" d="M245.3 266L245.3 50"/>
  <text class="t2" x="245.3" y="283" text-anchor="middle">600</text>
  <path class="grid" d="M340 266L340 50"/>
  <text class="t2" x="340" y="283" text-anchor="middle">700</text>
  <path class="axis" d="M56 50V266H340"/>
  <text class="t2" x="198" y="302" text-anchor="middle">wavelength (nm)</text>
  <path class="s2" d="M56 83.7L340 83.7"/>
  <path class="s1" d="M56 170.6L61.7 174.4L67.4 177.9L73 181.2L80.6 185.3L86.3 188.1L93.9 191.5L99.5 193.9L107.1 196.8L112.8 198.7L120.4 201L127.9 203L135.5 204.7L143.1 206.2L150.7 207.4L158.2 208.4L165.8 209.2L173.4 209.8L181 210.2L188.5 210.5L198 210.6L207.5 210.5L216.9 210.2L235.9 209.1L256.7 207.3L281.3 204.6L307.8 201.1L340 196.4"/>
  <path class="s3" d="M56 121.2L59.8 144.1L61.7 154.4L65.5 172.7L67.4 180.8L69.3 188.2L71.1 195L73 201.2L74.9 206.9L76.8 212L78.7 216.7L80.6 220.9L82.5 224.7L84.4 228.1L86.3 231.2L88.2 234L90.1 236.4L93.9 240.6L97.7 244L101.4 246.6L103.3 247.7L107.1 249.7L110.9 251.2L114.7 252.5L118.5 253.6L124.2 255.1L141.2 258.8L158.2 262.2L169.6 264L179.1 265.1L188.5 265.8L198 266L205.6 265.9L215 265.4L224.5 264.6L235.9 263.3L313.5 253.5L328.6 251.3L340 249.2"/>
  <text x="198" y="75.6" text-anchor="middle">bare glass</text>
  <text x="198" y="201.6" text-anchor="middle">one layer, MgF₂</text>
  <text x="198" y="253.7" text-anchor="middle">three layers</text>
  <text class="th" x="568" y="20" text-anchor="middle">Building a mirror from glass</text>
  <path class="grid" d="M430 266L706 266"/>
  <text class="t2" x="423" y="270" text-anchor="end">0%</text>
  <path class="grid" d="M430 212L706 212"/>
  <text class="t2" x="423" y="216" text-anchor="end">25%</text>
  <path class="grid" d="M430 158L706 158"/>
  <text class="t2" x="423" y="162" text-anchor="end">50%</text>
  <path class="grid" d="M430 104L706 104"/>
  <text class="t2" x="423" y="108" text-anchor="end">75%</text>
  <path class="grid" d="M430 50L706 50"/>
  <text class="t2" x="423" y="54" text-anchor="end">100%</text>
  <path class="grid" d="M430 266L430 50"/>
  <text class="t2" x="430" y="283" text-anchor="middle">400</text>
  <path class="grid" d="M499 266L499 50"/>
  <text class="t2" x="499" y="283" text-anchor="middle">500</text>
  <path class="grid" d="M568 266L568 50"/>
  <text class="t2" x="568" y="283" text-anchor="middle">600</text>
  <path class="grid" d="M637 266L637 50"/>
  <text class="t2" x="637" y="283" text-anchor="middle">700</text>
  <path class="grid" d="M706 266L706 50"/>
  <text class="t2" x="706" y="283" text-anchor="middle">800</text>
  <path class="axis" d="M430 50V266H706"/>
  <text class="t2" x="568" y="302" text-anchor="middle">wavelength (nm)</text>
  <path class="s2" d="M430 209.1L439.9 204.7L450.4 200.9L461.5 197.6L472.5 195L484.1 193L496.8 191.4L510 190.3L524.4 189.8L538.7 189.7L554.2 190.1L571.3 190.9L590.1 192.2L633.1 195.9L706 203.4"/>
  <path class="s3" d="M430 251.8L432.2 256.4L433.9 259L435.5 260.8L436.6 261.4L438.3 261.3L439.9 259.9L441 258.1L442.7 254.3L444.9 247.2L447.7 235.5L458.7 177.7L462 162.1L465.3 148.6L468.6 137L472.5 125.8L476.4 116.6L480.8 108.3L485.8 101.1L490.7 95.5L496.2 90.9L502.3 87.1L508.9 84.3L516.7 82.1L524.9 80.8L533.8 80.4L544.8 81L555.9 82.8L566.3 85.6L576.8 89.5L586.8 94.4L596.2 100.3L605 107L613.8 115.2L621 122.9L627.6 131L634.2 140.1L640.9 150.1L646.9 160L653 170.6L677.3 214.9L682.8 224.2L687.8 232L692.8 239L697.2 244.4L701.6 249.2L706 253.1"/>
  <path class="s1" d="M430 247.5L433.3 221L435.5 207L436.6 202.4L437.7 199.6L438.3 198.9L438.8 198.6L439.4 198.9L440.5 200.9L441 202.6L442.7 210.8L444.4 223L448.2 256.5L449.3 261.6L449.9 262.4L450.4 261.9L451.5 256.8L452.6 246.9L456.5 197.3L458.7 174.7L459.8 166.8L460.9 161.1L462 157.7L462.6 156.8L463.1 156.5L463.7 156.9L464.2 157.9L465.3 162L466.4 169.3L467.5 180.5L469.2 206.4L471.4 252.2L472 260.4L472.5 263.9L473.1 261L473.6 251L476.4 150.9L477.5 119.7L478.6 98.4L480.2 79L481.3 71.2L482.4 65.8L484.1 60.7L485.8 57.5L488 54.9L490.7 53.1L494 52L498.4 51.2L504 50.7L512.2 50.4L542.1 50.3L566.3 50.7L580.1 51.6L587.9 52.9L590.6 53.7L593.4 54.9L595.6 56.2L597.8 57.9L600 60.3L601.7 62.7L604.4 68.4L606.1 73.3L607.2 77.4L609.4 88.6L611.6 105.3L613.3 122.8L614.9 145.7L620.4 243.7L622.1 260.5L622.6 263L623.2 263.9L623.8 263.5L624.3 261.8L625.4 255.3L630.9 205.1L632.6 192.7L634.8 179.6L636.4 172.2L638.7 164.9L640.9 160.2L642 158.6L643.6 157.1L644.7 156.6L646.4 156.7L648 157.5L649.7 159.2L651.4 161.5L653 164.6L656.3 172.8L659.1 181.6L662.4 194.3L671.2 234L674 245.2L675.6 250.9L677.3 255.6L679 259.1L680.6 261.4L682.3 262.4L683.4 262.4L684.5 261.9L686.1 260.2L688.3 256.6L691.6 249.1L701 224.4L706 213.7"/>
  <text class="t2" x="565.2" y="43.5" text-anchor="middle">8 pairs</text>
  <text x="544.5" y="102.2" text-anchor="middle">3 pairs</text>
  <text x="544.5" y="180.8" text-anchor="middle">1 pair</text>
</svg>
<figcaption>Computed at normal incidence on glass of index 1.517, with layers designed for 550 nm (λ/4 of index 1.38; then λ/4, λ/2, λ/4 of 1.38, 2.10, 1.70; mirror layers of 2.35 and 1.46). The same interference that hides a surface can make transparent materials reflect almost everything over a chosen band.</figcaption>
</figure>

**Worked example.** A lens with ten uncoated elements has 20 surfaces losing 4.2% each and transmits $0.958^{20}=42\%$. The lost light is worse than wasted, since some returns as flare. One MgF₂ layer cuts the loss to 1.3%, and transmission rises to 77%.

A quarter-wave stack does the opposite. Alternate high and low index, and every reflection returns in phase. Eight pairs reflect 99.87% with almost no absorption, which metal cannot match. A photonic crystal applies the same idea in more dimensions, and the reflection band is the optical version of an [electronic band gap](../condensed-matter/).

### Fabry–Pérot cavities

Place two good mirrors of reflectivity $R$ a distance $L$ apart. Light bounces many times, and the transmitted waves add up only near resonance:

$$
T = \frac{1}{1+\mathcal{F}'\sin^2(kL)},
\qquad
\mathcal{F}' = \frac{4R}{(1-R)^2}
$$

The peaks are $c/2L$ apart in frequency. Their spacing divided by their width is the **finesse**, $\pi\sqrt R/(1-R)$, about 310 for $R=0.99$. On resonance two lossless mirrors that each pass 1% together pass everything, because the light leaking out of the cavity in the backward direction cancels the direct reflection. Laser cavities, wavelength filters and gravitational-wave detector arms are all built on this.

## Polarisation optics

The [Jones vector](maxwell-and-waves.html#polarisation) lists the $x$ and $y$ amplitudes of a fully polarised wave, and optical elements are $2\times2$ matrices acting on it:

| Element | Jones matrix | Effect |
|---|---|---|
| Polariser along $x$ | $\begin{pmatrix}1&0\\0&0\end{pmatrix}$ | Projects |
| Quarter-wave plate | $\begin{pmatrix}1&0\\0&i\end{pmatrix}$ | Linear at 45° to circular, and back |
| Half-wave plate | $\begin{pmatrix}1&0\\0&-1\end{pmatrix}$ | Mirrors linear light about the axis: turning the plate by $\phi$ turns the light by $2\phi$ |
| Rotator by $\phi$ | $\begin{pmatrix}\cos\phi&-\sin\phi\\ \sin\phi&\cos\phi\end{pmatrix}$ | Sugar solution, or glass in a magnetic field |

An element turned by $\phi$ becomes $\mathcal{R}(\phi)\,M\,\mathcal{R}(-\phi)$, with $\mathcal{R}$ the rotator above.

Wave plates rely on **birefringence**: in a crystal whose structure picks out an axis, the index depends on the direction of $\mathbf{E}$. Two components travelling a thickness $t$ separate in phase by $2\pi\Delta n\,t/\lambda$. Quartz has $\Delta n=0.0091$, so a quarter-wave plate for 589 nm is only 16 µm thick. Practical plates are thicker by whole waves, or use two crossed pieces that differ by 16 µm.

**Between crossed polarisers** a birefringent sheet at 45° transmits

$$
\frac{I}{I_0} = \sin^2\!\left(\frac{\pi\,\Delta n\,t}{\lambda}\right)
$$

where $I_0$ is the intensity leaving the first polariser. The result depends on wavelength, so stressed plastic shows coloured fringes that map the stress. A liquid-crystal display is the same device with an adjustable $\Delta n$: a few volts turn the molecules, and each pixel goes from bright to dark.

Partially polarised light needs intensities and not amplitudes: four **Stokes parameters**, with $4\times4$ Mueller matrices in place of Jones matrices.

## Lasers

An atom in an excited level can emit in two ways. **Spontaneous** emission is random in time, direction and phase. **Stimulated** emission is triggered by a passing photon and adds to the wave that caused it, with the same frequency, direction, phase and polarisation. Absorption is the same process run backwards, with the same strength.

A beam therefore grows only if more atoms are in the upper level than in the lower one (for levels of equal degeneracy), a **population inversion**. Heat cannot do this: in thermal equilibrium the lower level always holds more. For visible light at room temperature the ratio of upper to lower is $e^{-h\nu/kT}\sim10^{-38}$. Inversion needs a pump and at least one extra level.

<figure class="fig">
<svg viewBox="0 0 720 330" role="img" aria-label="Left: energy levels of a four-level laser. Right: a Gaussian beam near its waist, with radius, Rayleigh range and divergence marked">
  <text class="th" x="150" y="20" text-anchor="middle">Four-level scheme</text>
  <path class="axis" d="M60 290L250 290"/>
  <text class="t2" x="254" y="284" text-anchor="end">ground, 0</text>
  <path class="axis" d="M60 235L250 235"/>
  <text class="t2" x="254" y="229" text-anchor="end">lower laser level, 1</text>
  <path class="axis" d="M60 110L250 110"/>
  <text class="t2" x="254" y="104" text-anchor="end">upper laser level, 2</text>
  <path class="axis" d="M60 60L250 60"/>
  <text class="t2" x="254" y="54" text-anchor="end">pump band, 3</text>
  <path class="s4" d="M80 290L80 71"/>
  <path class="f4" d="M80 64L75.9 73.1L84.1 73.1Z"/>
  <text class="t2" x="72" y="180" text-anchor="end">pump</text>
  <path class="edge dash" d="M110 60L110 99.7"/>
  <path class="head" d="M110 106L113.7 97.8L106.3 97.8Z"/>
  <path class="edge dash" d="M110 235L110 279.7"/>
  <path class="head" d="M110 286L113.7 277.8L106.3 277.8Z"/>
  <text class="t2" x="118" y="88">fast</text>
  <text class="t2" x="118" y="264">fast</text>
  <path class="s2" d="M150 110L150 224"/>
  <path class="f2" d="M150 231L154.1 221.9L145.9 221.9Z"/>
  <text x="160" y="166">stimulated</text>
  <text x="160" y="184">emission, hν</text>
  <circle class="f1" cx="75" cy="110" r="4.5"/>
  <circle class="f1" cx="88" cy="110" r="4.5"/>
  <circle class="f1" cx="101" cy="110" r="4.5"/>
  <circle class="f1" cx="114" cy="110" r="4.5"/>
  <circle class="f1" cx="127" cy="110" r="4.5"/>
  <circle class="f1" cx="140" cy="110" r="4.5"/>
  <circle class="f1" cx="153" cy="110" r="4.5"/>
  <circle class="f1" cx="140" cy="235" r="4.5"/>
  <text class="th" x="525" y="20" text-anchor="middle">Beam leaving the cavity</text>
  <path class="w2" d="M345 101L378 110.6L393 114.8L408 118.9L423 122.9L435 125.9L447 128.7L456 130.7L465 132.5L474 134.2L483 135.6L492 136.9L501 137.9L510 138.5L519 138.9L525 139L531 138.9L540 138.5L549 137.9L558 136.9L567 135.6L576 134.2L585 132.5L594 130.7L603 128.7L615 125.9L627 122.9L642 118.9L657 114.8L672 110.6L705 101L705 229L672 219.4L657 215.2L642 211.1L627 207.1L615 204.1L603 201.3L594 199.3L585 197.5L576 195.8L567 194.4L558 193.1L549 192.1L540 191.5L531 191.1L525 191L519 191.1L510 191.5L501 192.1L492 193.1L483 194.4L474 195.8L465 197.5L456 199.3L447 201.3L435 204.1L423 207.1L408 211.1L393 215.2L378 219.4L345 229Z"/>
  <path class="grid" d="M339 165L711 165"/>
  <path class="edge dash" d="M525 165L709 105.2M525 165L709 224.8"/>
  <path class="s1" d="M383.1 109.8L381.5 115.3L380.1 120.8L378.9 126.3L377.9 131.8L377 137.4L376.3 142.9L375.7 148.4L375.3 153.9L375.1 159.5L375 165L375.1 170.5L375.3 176.1L375.7 181.6L376.3 187.1L377 192.6L377.9 198.2L378.9 203.7L380.1 209.2L381.5 214.7L383.1 220.3"/>
  <path class="s1" d="M449.3 128.2L447.7 135.6L447.1 139.3L446.1 146.6L445.4 154L445.2 157.6L445 165L445.2 172.4L445.4 176L446.1 183.4L447.1 190.7L447.7 194.4L449.3 201.8"/>
  <path class="s1" d="M600.7 128.2L602.3 135.6L602.9 139.3L603.9 146.6L604.6 154L604.8 157.6L605 165L604.8 172.4L604.6 176L603.9 183.4L602.9 190.7L602.3 194.4L600.7 201.8"/>
  <path class="s1" d="M666.9 109.8L668.5 115.3L669.9 120.8L671.1 126.3L672.1 131.8L673 137.4L673.7 142.9L674.3 148.4L674.7 153.9L674.9 159.5L675 165L674.9 170.5L674.7 176.1L674.3 181.6L673.7 187.1L673 192.6L672.1 198.2L671.1 203.7L669.9 209.2L668.5 214.7L666.9 220.3"/>
  <path class="s1" d="M525 139L525 191"/>
  <path class="edge" d="M532 165L532 143.9"/>
  <path class="head" d="M532 139L529.1 145.4L534.9 145.4Z"/>
  <text class="ti" x="509" y="157" text-anchor="middle">w₀</text>
  <path class="edge" d="M525 270L598.7 270"/>
  <path class="head" d="M605 270L596.8 266.3L596.8 273.7Z"/>
  <path class="edge" d="M605 270L531.3 270"/>
  <path class="head" d="M525 270L533.2 273.7L533.2 266.3Z"/>
  <text class="ti" x="565" y="290" text-anchor="middle">z<tspan dy="3" font-size="12">R</tspan></text>
  <path class="grid" d="M605 201.8L605 276"/>
  <path class="grid" d="M525 191L525 276"/>
  <text class="t2" x="613" y="262">radius √2 w₀ here</text>
  <text class="ti" x="617" y="155" text-anchor="middle">θ</text>
  <text class="t2" x="643" y="72" text-anchor="middle">far-field cone</text>
  <text class="t2" x="405" y="72" text-anchor="middle">wavefronts</text>
</svg>
<figcaption>Left: because level 1 empties faster than it fills, even a modest population in level 2 is an inversion. Right: a Gaussian beam (transverse scale exaggerated). It stays narrow for about the Rayleigh range, then spreads at a fixed angle. A smaller waist means a wider cone.</figcaption>
</figure>

**Threshold.** Mirrors return the beam through the gain medium. The light builds up if the gain in one round trip exceeds the losses:

$$
R_1R_2\,e^{2(g-\alpha)\ell} > 1
$$

for gain $g$ and loss $\alpha$ per unit length over a medium of length $\ell$. Above threshold the growing light drains the inversion until gain equals loss, and the laser settles at a steady power.

**Modes.** Only frequencies that fit the cavity survive, $c/2L$ apart. In a 30 cm helium–neon tube that is 500 MHz, and the gas amplifies over about 1.5 GHz, so roughly three lines compete. Shorten the cavity or add a filter, and one remains. Lock the phases of many modes together, and they add into a short pulse once per round trip. The shortest pulse from a bandwidth $\Delta\nu$ lasts about $0.44/\Delta\nu$ (for a Gaussian), so 10 fs at 800 nm needs 94 nm of spectrum.

**Gaussian beams.** The output of a good laser is not a cylinder. Diffraction applies to it as to everything else:

$$
w(z) = w_0\sqrt{1+\left(\frac{z}{z_R}\right)^2},
\qquad
z_R = \frac{\pi w_0^2}{\lambda},
\qquad
\theta = \frac{\lambda}{\pi w_0}
$$

where $w$ is the radius at which intensity has fallen to $1/e^2$.

**Worked example.** A helium–neon beam with $w_0=0.5$ mm has $z_R=1.24$ m and $\theta=0.40$ mrad. After 100 m its radius is 4 cm. Focused by a 50 mm lens, it makes a spot of radius $\lambda f/\pi w=20$ µm. To focus more tightly, first make the beam *wider*.

| Laser | Wavelength | Typical use |
|---|---|---|
| Argon fluoride excimer | 193 nm | Lithography, eye surgery |
| Helium–neon | 632.8 nm | Alignment, metrology |
| Diode | about 375 nm to 2 µm and beyond | Communications, storage, pumping other lasers |
| Titanium–sapphire | about 650–1100 nm, tunable | Femtosecond pulses |
| Nd:YAG; ytterbium fibre | 1064 nm; about 1030–1090 nm | Cutting, welding, marking |
| Carbon dioxide | 10.6 µm | Cutting, surgery |

## Fourier optics

The far field of an opening is its Fourier transform, and a lens brings the far field to its focal plane. So if an object with transmission $t(x,y)$ is lit by a plane wave and placed one focal length in front of a lens, the field one focal length behind is

$$
U(x_f,y_f) \propto \iint t(x,y)\,\exp\!\left[-\frac{2\pi i}{\lambda f}(x\,x_f+y\,y_f)\right]dx\,dy
$$

Each point of that plane collects one spatial frequency of the object: slowly varying features near the axis, fine detail far out. A second lens transforms back and forms the image. A mask placed between them edits the picture's spectrum directly.

<figure class="fig">
<svg viewBox="0 0 720 436" role="img" aria-label="A 4f optical system above three examples: the diffraction orders admitted by the aperture and the resulting image of a grating">
  <path class="grid" d="M20 62L700 62"/>
  <path class="w1" d="M200 20Q214 62 200 104Q186 62 200 20Z"/>
  <path class="w1" d="M520 20Q534 62 520 104Q506 62 520 20Z"/>
  <text class="t2" x="60" y="128" text-anchor="middle">object</text>
  <text class="t2" x="200" y="128" text-anchor="middle">lens</text>
  <text class="t2" x="360" y="128" text-anchor="middle">Fourier plane: mask here</text>
  <text class="t2" x="520" y="128" text-anchor="middle">lens</text>
  <text class="t2" x="660" y="128" text-anchor="middle">image</text>
  <path class="axis" d="M60 38L60 86"/>
  <path class="axis" d="M660 38L660 86"/>
  <path class="axis" d="M360 20L360 42"/>
  <path class="axis" d="M360 104L360 82"/>
  <path class="s1" d="M60 76L200 76L360 62L520 48L660 48"/>
  <path class="s1" d="M60 48L200 48L360 62L520 76L660 76"/>
  <path class="s2" d="M60 76L200 63L360 49L520 35L660 48"/>
  <path class="s2" d="M60 48L200 35L360 49L520 63L660 76"/>
  <path class="s2" d="M60 76L200 89L360 75L520 61L660 48"/>
  <path class="s2" d="M60 48L200 61L360 75L520 89L660 76"/>
  <text class="th" x="180" y="162" text-anchor="middle">Admitted orders</text>
  <text class="th" x="535" y="162" text-anchor="middle">Image intensity</text>
  <text x="14" y="214">Orders 0, ±1</text>
  <path class="axis" d="M155 236L335 236"/>
  <path class="s1 dash" d="M161 236L161 231"/>
  <path class="s1 dash" d="M185 236L185 229"/>
  <path class="s1 dash" d="M209 236L209 224.3"/>
  <path class="s1" d="M233 236L233 201"/>
  <circle class="f1" cx="233" cy="201" r="3.5"/>
  <path class="s1" d="M245 236L245 181"/>
  <circle class="f1" cx="245" cy="181" r="3.5"/>
  <path class="s1" d="M257 236L257 201"/>
  <circle class="f1" cx="257" cy="201" r="3.5"/>
  <path class="s1 dash" d="M281 236L281 224.3"/>
  <path class="s1 dash" d="M305 236L305 229"/>
  <path class="s1 dash" d="M329 236L329 231"/>
  <path class="axis" d="M400 236L690 236"/>
  <path class="edge dash" d="M400 236H431.7V188H477V236H522.3V188H567.7V236H613V188H658.3V236H690"/>
  <path class="s2" d="M400 236L408.7 235.1L411.6 235.2L417.4 235.9L420.3 235.9L422.5 235.3L423.9 234.6L425.4 233.5L426.8 232L428.3 230.1L429.7 227.8L431.2 225.1L433.4 220.3L437 210.6L443.5 191.4L447.1 182.3L449.3 178.2L450.8 176.2L452.2 174.8L452.9 174.3L454.4 174L455.8 174.3L456.6 174.8L458 176.2L459.4 178.2L461.6 182.3L465.3 191.4L473.9 216.6L476.1 222L478.3 226.5L480.5 230.1L482.6 232.8L484.8 234.6L487 235.6L488.4 235.9L490.6 236L497.1 235.2L500.1 235.1L508 235.9L510.2 236L512.4 235.6L513.8 235L515.3 234.1L516.7 232.8L518.9 230.1L520.4 227.8L521.8 225.1L524 220.3L527.6 210.6L534.1 191.4L537.8 182.3L539.9 178.2L541.4 176.2L542.8 174.8L543.5 174.3L545 174L546.5 174.3L547.2 174.8L548.6 176.2L550.1 178.2L552.3 182.3L555.9 191.4L562.4 210.6L566 220.3L568.2 225.1L569.6 227.8L571.1 230.1L573.3 232.8L574.7 234.1L576.2 235L577.6 235.6L579.8 236L582 235.9L590 235.1L592.9 235.2L599.4 236L601.5 235.9L603.7 235.3L605.9 234.1L608.1 232L610.3 229L611.7 226.5L613.9 222L616 216.6L624.8 191.4L628.4 182.3L630.5 178.2L632 176.2L633.5 174.8L634.2 174.3L635.6 174L637.1 174.3L637.8 174.8L639.3 176.2L640.7 178.2L642.9 182.3L646.5 191.4L653 210.6L656.6 220.3L658.8 225.1L660.3 227.8L661.7 230.1L663.2 232L664.6 233.5L666.1 234.6L667.5 235.3L669.7 235.9L672.6 235.9L678.4 235.2L681.3 235.1L690 236"/>
  <text x="14" y="306">Orders up to ±5</text>
  <path class="axis" d="M155 328L335 328"/>
  <path class="s1 dash" d="M161 328L161 323"/>
  <path class="s1" d="M185 328L185 321"/>
  <circle class="f1" cx="185" cy="321" r="3.5"/>
  <path class="s1" d="M209 328L209 316.3"/>
  <circle class="f1" cx="209" cy="316.3" r="3.5"/>
  <path class="s1" d="M233 328L233 293"/>
  <circle class="f1" cx="233" cy="293" r="3.5"/>
  <path class="s1" d="M245 328L245 273"/>
  <circle class="f1" cx="245" cy="273" r="3.5"/>
  <path class="s1" d="M257 328L257 293"/>
  <circle class="f1" cx="257" cy="293" r="3.5"/>
  <path class="s1" d="M281 328L281 316.3"/>
  <circle class="f1" cx="281" cy="316.3" r="3.5"/>
  <path class="s1" d="M305 328L305 321"/>
  <circle class="f1" cx="305" cy="321" r="3.5"/>
  <path class="s1 dash" d="M329 328L329 323"/>
  <path class="axis" d="M400 328L690 328"/>
  <path class="edge dash" d="M400 328H431.7V280H477V328H522.3V280H567.7V328H613V280H658.3V328H690"/>
  <path class="s2" d="M400 327.9L413.1 328L416.7 327.8L420.3 328L423.9 327.6L427.6 328L428.3 327.6L429 326.7L429.7 325.1L430.4 322.6L431.9 314.8L435.5 285.6L437 276.2L437.7 273.1L438.4 271.3L439.1 270.5L439.9 270.9L440.6 272L444.2 282.3L445.7 284.8L446.4 285.4L447.1 285.4L447.9 285L448.6 284.1L452.2 276.9L452.9 275.8L453.6 275.1L454.4 274.9L455.1 275.1L455.8 275.8L456.6 276.9L460.2 284.1L460.9 285L461.6 285.4L462.4 285.4L463.1 284.8L463.8 283.8L465.3 280.4L468.1 272L468.9 270.9L469.6 270.5L470.3 271.3L471.1 273.1L472.5 280.4L476.1 309.6L477.6 319.2L479 325.1L479.8 326.7L480.5 327.6L481.2 328L484.8 327.6L488.4 328L492.1 327.8L495.7 328L507.3 327.8L510.9 328L514.5 327.6L517.5 328L518.2 328L518.9 327.6L519.6 326.7L520.4 325.1L521.8 319.2L523.3 309.6L526.9 280.4L528.3 273.1L529 271.3L529.8 270.5L530.5 270.9L531.2 272L534.1 280.4L535.6 283.8L536.3 284.8L537 285.4L537.8 285.4L538.5 285L539.2 284.1L542.8 276.9L543.5 275.8L544.3 275.1L545 274.9L545.7 275.1L546.5 275.8L547.2 276.9L550.8 284.1L551.5 285L552.3 285.4L553 285.4L553.7 284.8L555.1 282.3L558.8 272L559.5 270.9L560.2 270.5L561 271.3L561.7 273.1L563.1 280.4L567.5 314.8L568.9 322.6L569.6 325.1L570.4 326.7L571.1 327.6L571.8 328L575.5 327.6L579.1 328L582.7 327.8L586.3 328L597.9 327.8L601.5 328L605.2 327.6L608.8 328L609.5 327.6L610.3 326.7L611 325.1L611.7 322.6L613.2 314.8L616.8 285.6L618.2 276.2L619 273.1L619.7 271.3L620.4 270.5L621.1 270.9L621.8 272L624.8 280.4L626.2 283.8L626.9 284.8L627.6 285.4L628.4 285.4L629.1 285L629.8 284.1L633.5 276.9L634.2 275.8L634.9 275.1L635.6 274.9L636.4 275.1L637.1 275.8L637.8 276.9L641.4 284.1L642.1 285L642.9 285.4L643.6 285.4L644.3 284.8L645.8 282.3L649.4 272L650.1 270.9L650.9 270.5L651.6 271.3L652.3 273.1L653 276.2L654.5 285.6L658.1 314.8L659.5 322.6L660.3 325.1L661 326.7L661.7 327.6L662.5 328L666.1 327.6L669.7 328L673.3 327.8L677 328L690 327.9"/>
  <text x="14" y="398">±1 only, 0 blocked</text>
  <path class="axis" d="M155 420L335 420"/>
  <path class="s1 dash" d="M161 420L161 415"/>
  <path class="s1 dash" d="M185 420L185 413"/>
  <path class="s1 dash" d="M209 420L209 408.3"/>
  <path class="s1" d="M233 420L233 385"/>
  <circle class="f1" cx="233" cy="385" r="3.5"/>
  <path class="s1 dash" d="M245 420L245 365"/>
  <path class="s1" d="M257 420L257 385"/>
  <circle class="f1" cx="257" cy="385" r="3.5"/>
  <path class="s1 dash" d="M281 420L281 408.3"/>
  <path class="s1 dash" d="M305 420L305 413"/>
  <path class="s1 dash" d="M329 420L329 415"/>
  <path class="axis" d="M400 420L690 420"/>
  <path class="edge dash" d="M400 420H431.7V372H477V420H522.3V372H567.7V420H613V372H658.3V420H690"/>
  <path class="s2" d="M400 407.3L402.9 403.9L404.4 402.6L405.8 401.5L407.3 400.9L408.7 400.6L410.9 400.9L413.1 402L415.9 404.7L423.2 414L426.1 417.2L427.6 418.4L429 419.3L430.4 419.8L431.9 420L433.4 419.8L434.8 419.1L436.3 418.1L437.7 416.8L440.6 413.5L446.4 405.9L449.3 402.9L450.8 401.7L452.2 401L454.4 400.5L456.6 401L458 401.7L459.4 402.9L462.4 405.9L468.1 413.5L471.1 416.8L472.5 418.1L473.9 419.1L475.4 419.8L476.9 420L479 419.6L480.5 418.9L481.9 417.8L484.8 414.9L490.6 407.3L493.5 403.9L495 402.6L496.4 401.5L497.9 400.9L499.3 400.6L501.5 400.9L503 401.5L504.4 402.6L507.3 405.5L513.8 414L516 416.5L518.9 418.9L520.4 419.6L521.8 420L523.3 419.9L524.7 419.5L526.1 418.7L527.6 417.5L530.5 414.4L536.3 406.8L539.2 403.5L540.6 402.3L542.1 401.3L544.3 400.6L545.7 400.6L547.2 401L548.6 401.7L550.1 402.9L553 405.9L558.8 413.5L561.7 416.8L563.1 418.1L564.6 419.1L566 419.8L567.5 420L569.6 419.6L571.1 418.9L572.5 417.8L575.5 414.9L581.3 407.3L584.1 403.9L585.6 402.6L587 401.5L588.5 400.9L590 400.6L592.1 400.9L593.6 401.5L595 402.6L597.9 405.5L604.5 414L606.6 416.5L609.5 418.9L611 419.6L612.4 420L613.9 419.9L615.3 419.5L616.8 418.7L618.2 417.5L621.1 414.4L626.9 406.8L629.8 403.5L631.3 402.3L632.7 401.3L634.9 400.6L636.4 400.6L637.8 401L639.3 401.7L640.7 402.9L643.6 405.9L649.4 413.5L652.3 416.8L653.8 418.1L655.2 419.1L657.4 419.9L658.8 420L660.3 419.6L661.7 418.9L663.2 417.8L666.1 414.9L674 404.7L677 402L679.1 400.9L681.3 400.6L682.8 400.9L684.2 401.5L685.7 402.6L687.1 403.9L690 407.3"/>
</svg>
<figcaption>Top: a 4f system. The first lens spreads the object’s spatial frequencies out in its focal plane; the second recombines them. Below: a grating seen through three masks (dashed: the object). Orders 0 and ±1 give the right period but soft edges. More orders sharpen it. Blocking order 0 leaves an image with <em>twice</em> the true number of lines.</figcaption>
</figure>

Two useful masks act on order 0, the undeviated light. **Dark-field** microscopy blocks it, so that only structure shines. **Phase contrast** (Zernike) delays it by a quarter wave instead. A transparent cell alters only the phase of light and is invisible in an ordinary microscope; the delay converts these phase differences into brightness.

### The limit of a microscope

A lens accepts only a cone of half-angle $\theta$, described by its **numerical aperture** $\text{NA}=n\sin\theta$. Detail too fine to send a diffraction order into this cone cannot appear in the image. With the best illumination, the finest period that can be seen is (Abbe)

$$
d_\text{min} = \frac{\lambda}{2\,\text{NA}}
$$

An oil-immersion objective with NA 1.4 in 550 nm light reaches 200 nm. There are three ways past this:

- **Use shorter waves.** Electron microscopes do, and so do chip factories. Lithography prints features of size $k_1\lambda/\text{NA}$, with $k_1\ge0.25$ for dense lines. Extreme-ultraviolet scanners use 13.5 nm; raising the NA from 0.33 to 0.55 takes the half-pitch from about 13 nm to 8 nm ($k_1\approx0.33$). As of December 2026 the 0.55 NA tools are in use at Intel and being installed by other manufacturers.
- **Use the near field.** A probe closer than a wavelength picks up evanescent waves, which carry the finer detail.
- **Use prior knowledge.** The limit applies to separating points that shine together. If fluorescent molecules are switched on a few at a time, the centre of each blur can be located to a few nanometres. This is the basis of PALM and STORM; STED instead switches off the rim of the spot. The work earned the 2014 Nobel Prize in Chemistry.

### Contrast against detail

Resolution is not a cliff. The **modulation transfer function** (MTF) gives the contrast with which each spatial frequency reaches the image. For a perfect round lens in incoherent light,

$$
\text{MTF}(s) = \frac{2}{\pi}\left(\arccos s-s\sqrt{1-s^2}\right),
\qquad
s = \lambda N\nu
$$

with $\nu$ in cycles per unit length on the sensor. It falls almost linearly to zero at $\nu=1/\lambda N$. At f/8 in green light the cutoff is 227 cycles per mm, and at 125 cycles per mm, the finest pattern that 4 µm pixels can sample, a perfect lens already delivers only 34% contrast.

## See also

- [Maxwell's equations and waves](maxwell-and-waves.html): Fresnel coefficients, refractive index and polarisation states.
- [Radiation and relativity](radiation.html): antenna arrays, the radio version of a grating.
- [Oscillations and waves](../classical-mechanics/waves.html): Fourier decomposition and wave packets.
- [Quantum mechanics](../quantum-mechanics/): what the double slit does with one particle at a time.
