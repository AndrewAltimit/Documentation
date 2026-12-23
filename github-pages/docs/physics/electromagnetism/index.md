---
layout: docs
title: "Electromagnetism"
description: "Maxwell's equations and the Lorentz force, each with a picture, and a guide to which approximation to use when."
permalink: /docs/physics/electromagnetism/
---

Electromagnetism is the theory of electric charge and of the two fields, $\mathbf{E}$ and $\mathbf{B}$, through which charges act on each other. Four field equations and one force law account for static cling, motors, power grids, chemical bonds (once quantum mechanics is added), radio and light. This page states those five laws, shows what each one means, and points to where each regime is worked out.

## The force law

The fields are defined by what they do to a charge $q$ moving with velocity $\mathbf{v}$:

$$
\mathbf{F} = q\,(\mathbf{E} + \mathbf{v}\times\mathbf{B})
$$

The electric part acts on any charge and can change its energy. The magnetic part acts only on moving charge, always sideways, so it bends a path without doing work. Everything else in the subject answers one question: given the charges and currents, what are $\mathbf{E}$ and $\mathbf{B}$?

## Maxwell's equations

A vector field is fixed by its sources (**divergence**, how much it spreads out from a point) and its swirl (**curl**, how much it circulates around a point), given its behaviour at infinity. Two fields, two properties each: four equations. Each has an integral form, about a finite surface or loop, and an equivalent local form.

### Gauss's law: charge is the source of E {#gauss-electric}

$$
\oint_S \mathbf{E}\cdot d\mathbf{A} = \frac{Q_{\text{enc}}}{\varepsilon_0}
\qquad\Longleftrightarrow\qquad
\nabla\cdot\mathbf{E} = \frac{\rho}{\varepsilon_0}
$$

<figure class="fig fig--wide">
<svg viewBox="0 0 720 250" role="img" aria-label="Two panels. Left: a positive charge inside a closed surface, with every field line leaving through it. Right: a charge outside the surface, whose field lines enter and leave again.">
  <path class="w3" d="M275.5 122L275.3 126.1L273.7 134.1L270.2 141.7L265.4 148.8L259.4 155.2L252.7 161L245.5 166.2L238.1 170.9L226.7 177.4L214.9 183.3L202.3 188.6L193.2 191.6L183.7 193.9L173.7 195.3L163.5 195.5L153.4 194.6L143.5 192.3L138.9 190.7L134.4 188.7L126.3 184L122.6 181.3L116.3 175.4L113.6 172.2L109.1 165.6L105.5 158.9L102.7 152.3L88.5 113.2L86.1 101.7L85.7 93.4L86.1 89.2L88.2 80.9L89.9 76.8L92.1 72.8L94.8 69L98 65.4L101.7 62.1L105.8 59.1L110.3 56.4L120.2 52.3L131 49.7L142.3 48.8L147.8 49L158.7 50.2L169 52.5L182.8 57.2L209.7 68.7L236.6 79L244.7 82.8L252.6 87.4L260 92.8L263.3 95.8L268.9 102.6L272.9 110L274.3 113.9L275.5 122Z"/>
  <path class="s2" d="M185.8 124.1L279.4 142.8"/>
  <path class="f2" d="M284.8 143.9L277 145.6L278.3 139.2Z"/>
  <path class="s2" d="M184.1 128.1L263.5 181.1"/>
  <path class="f2" d="M268.1 184.2L260.2 182.9L263.9 177.5Z"/>
  <path class="s2" d="M181.1 131.1L234.1 210.5"/>
  <path class="f2" d="M237.2 215.1L230.5 210.9L235.9 207.2Z"/>
  <path class="s2" d="M177.1 132.8L195.8 226.4"/>
  <path class="f2" d="M196.9 231.8L192.2 225.3L198.6 224Z"/>
  <path class="s2" d="M172.9 132.8L154.2 226.4"/>
  <path class="f2" d="M153.1 231.8L151.4 224L157.8 225.3Z"/>
  <path class="s2" d="M168.9 131.1L115.9 210.5"/>
  <path class="f2" d="M112.8 215.1L114.1 207.2L119.5 210.9Z"/>
  <path class="s2" d="M165.9 128.1L86.5 181.1"/>
  <path class="f2" d="M81.9 184.2L86.1 177.5L89.8 182.9Z"/>
  <path class="s2" d="M164.2 124.1L70.6 142.8"/>
  <path class="f2" d="M65.2 143.9L71.7 139.2L73 145.6Z"/>
  <path class="s2" d="M164.2 119.9L70.6 101.2"/>
  <path class="f2" d="M65.2 100.1L73 98.4L71.7 104.8Z"/>
  <path class="s2" d="M165.9 115.9L86.5 62.9"/>
  <path class="f2" d="M81.9 59.8L89.8 61.1L86.1 66.5Z"/>
  <path class="s2" d="M168.9 112.9L115.9 33.5"/>
  <path class="f2" d="M112.8 28.9L119.5 33.1L114.1 36.8Z"/>
  <path class="s2" d="M172.9 111.2L154.2 17.6"/>
  <path class="f2" d="M153.1 12.2L157.8 18.7L151.4 20Z"/>
  <path class="s2" d="M177.1 111.2L195.8 17.6"/>
  <path class="f2" d="M196.9 12.2L198.6 20L192.2 18.7Z"/>
  <path class="s2" d="M181.1 112.9L234.1 33.5"/>
  <path class="f2" d="M237.2 28.9L235.9 36.8L230.5 33.1Z"/>
  <path class="s2" d="M184.1 115.9L263.5 62.9"/>
  <path class="f2" d="M268.1 59.8L263.9 66.5L260.2 61.1Z"/>
  <path class="s2" d="M185.8 119.9L279.4 101.2"/>
  <path class="f2" d="M284.8 100.1L278.3 104.8L277 98.4Z"/>
  <circle class="f2" cx="175.0" cy="122.0" r="11"/>
  <text class="inv th" x="175" y="127" text-anchor="middle">+</text>
  <text x="175" y="247" text-anchor="middle">charge inside: net flux q/ε₀</text>
  <path class="w3" d="M650.4 122L650.3 125.7L648.8 132.9L645.7 139.7L641.3 146.1L636 151.9L629.9 157.1L616.8 166L606.5 171.8L595.9 177.2L584.5 181.9L576.4 184.6L567.8 186.7L558.9 187.9L549.7 188.2L540.5 187.3L531.7 185.3L527.5 183.8L523.5 182.1L516.1 177.8L512.9 175.4L507.2 170L504.7 167.2L500.7 161.3L497.5 155.2L494.9 149.3L482.2 114.1L480 103.7L479.7 96.3L480 92.5L481.9 85L483.4 81.3L487.9 74.3L494 68.1L501.8 63L510.7 59.2L520.4 57L530.5 56.2L535.6 56.3L545.4 57.4L554.6 59.5L567.1 63.7L591.2 74L615.4 83.3L622.7 86.7L629.9 90.8L636.5 95.7L639.4 98.5L644.5 104.5L648.1 111.2L649.3 114.8L650.4 122Z"/>
  <path class="s2" d="M435.8 124.1L674.5 171.6"/>
  <path class="f2" d="M680 172.7L672.2 174.5L673.5 168.1Z"/>
  <path class="s2" d="M434.1 128.1L588 230.9"/>
  <path class="f2" d="M592.6 234L584.7 232.7L588.4 227.2Z"/>
  <path class="s2" d="M431.1 131.1L496.7 229.3"/>
  <path class="f2" d="M499.8 234L493.1 229.7L498.5 226.1Z"/>
  <path class="s2" d="M427.1 132.8L446.2 228.5"/>
  <path class="f2" d="M447.3 234L442.7 227.5L449.1 226.2Z"/>
  <path class="s2" d="M422.9 132.8L412.4 185.2"/>
  <path class="f2" d="M411.3 190.7L409.6 182.9L416 184.1Z"/>
  <path class="s2" d="M418.9 131.1L389.2 175.5"/>
  <path class="f2" d="M386.1 180.2L387.5 172.3L392.9 175.9Z"/>
  <path class="s2" d="M415.9 128.1L371.5 157.8"/>
  <path class="f2" d="M366.8 160.9L371.1 154.1L374.7 159.5Z"/>
  <path class="s2" d="M414.2 124.1L361.8 134.6"/>
  <path class="f2" d="M356.3 135.7L362.9 131L364.1 137.4Z"/>
  <path class="s2" d="M414.2 119.9L361.8 109.4"/>
  <path class="f2" d="M356.3 108.3L364.1 106.6L362.9 113Z"/>
  <path class="s2" d="M415.9 115.9L371.5 86.2"/>
  <path class="f2" d="M366.8 83.1L374.7 84.5L371.1 89.9Z"/>
  <path class="s2" d="M418.9 112.9L389.2 68.5"/>
  <path class="f2" d="M386.1 63.8L392.9 68.1L387.5 71.7Z"/>
  <path class="s2" d="M422.9 111.2L412.4 58.8"/>
  <path class="f2" d="M411.3 53.3L416 59.9L409.6 61.1Z"/>
  <path class="s2" d="M427.1 111.2L446.2 15.5"/>
  <path class="f2" d="M447.3 10L449.1 17.8L442.7 16.5Z"/>
  <path class="s2" d="M431.1 112.9L496.7 14.7"/>
  <path class="f2" d="M499.8 10L498.5 17.9L493.1 14.3Z"/>
  <path class="s2" d="M434.1 115.9L588 13.1"/>
  <path class="f2" d="M592.6 10L588.4 16.8L584.7 11.3Z"/>
  <path class="s2" d="M435.8 119.9L674.5 72.4"/>
  <path class="f2" d="M680 71.3L673.5 75.9L672.2 69.5Z"/>
  <circle class="f2" cx="425.0" cy="122.0" r="11"/>
  <text class="inv th" x="425" y="127" text-anchor="middle">+</text>
  <text x="560" y="247" text-anchor="middle">charge outside: what enters also leaves, net flux 0</text>
</svg>
<figcaption>Flux counts lines out minus lines in. Only enclosed charge contributes, whatever the shape of the surface.</figcaption>
</figure>

For a point charge this is the inverse-square law restated: the area of a sphere grows as $r^2$, so a field that falls as $1/r^2$ has the same flux through every sphere.

### Gauss's law for magnetism: no magnetic charge {#gauss-magnetic}

$$
\oint_S \mathbf{B}\cdot d\mathbf{A} = 0
\qquad\Longleftrightarrow\qquad
\nabla\cdot\mathbf{B} = 0
$$

<figure class="fig fig--wide">
<svg viewBox="0 0 720 292" role="img" aria-label="Field lines of a bar magnet, computed, forming closed loops that run from S to N inside the magnet; and the same magnet cut in half, giving two complete magnets each with both poles.">
  <rect class="w1" x="118.0" y="128.0" width="62.0" height="40.0"/>
  <rect class="w2" x="180.0" y="128.0" width="62.0" height="40.0"/>
  <text class="th" x="149" y="153" text-anchor="middle">S</text>
  <text class="th" x="211" y="153" text-anchor="middle">N</text>
  <path class="s1" d="M37.3 30.2L43.1 43.9L49.8 57.7L58.1 72.4L66.2 85.2L76 98.9L85.5 110.7L95.4 121.5L105 130.3L110.2 133.9L114.4 136L120 137.8L125.6 138.8L142.3 139.8L180 140.1L217.7 139.8L234.4 138.8L240 137.8L245.6 136L249.8 133.9L255 130.3L264.6 121.5L274.5 110.7L284 98.9L293.8 85.2L301.9 72.4L310.2 57.7L316.9 43.9L322.7 30.2"/>
  <path class="s1" d="M37.3 265.8L43.1 252.1L49.8 238.3L58.1 223.6L66.2 210.8L76 197.1L85.5 185.3L95.4 174.5L105 165.7L110.2 162.1L114.4 160L120 158.2L125.6 157.2L142.3 156.2L180 155.9L217.7 156.2L234.4 157.2L240 158.2L245.6 160L249.8 162.1L255 165.7L264.6 174.5L274.5 185.3L284 197.1L293.8 210.8L301.9 223.6L310.2 238.3L316.9 252.1L322.7 265.8"/>
  <path class="s1" d="M97 30.2L95.3 42L94.6 54.7L95 67.5L96.5 80.3L99.2 94L102.8 106.7L108.1 120.5L112.5 128.3L115.3 131.3L118.6 133.2L128.4 135.5L145.1 136.5L180 136.8L214.9 136.5L231.6 135.5L241.4 133.2L244.7 131.3L247.5 128.3L251.9 120.5L257.2 106.7L260.8 94L263.5 80.3L265 67.5L265.4 54.7L264.7 42L263 30.2"/>
  <path class="s1" d="M97 265.8L95.3 254L94.6 241.3L95 228.5L96.5 215.7L99.2 202L102.8 189.3L108.1 175.5L112.5 167.7L115.3 164.7L118.6 162.8L128.4 160.5L145.1 159.5L180 159.2L214.9 159.5L231.6 160.5L241.4 162.8L244.7 164.7L247.5 167.7L251.9 175.5L257.2 189.3L260.8 202L263.5 215.7L265 228.5L265.4 241.3L264.7 254L263 265.8"/>
  <path class="s1" d="M138.2 133.3L125.6 132L118.6 129.8L116.9 128.3L116.6 127.4L116.5 120.5L117.9 99.9L119.6 90.1L122 81.2L124.8 73.4L128.4 65.5L132.6 58.6L138.2 51.3L146.5 43.2L154.9 37.6L164.7 33.4L175.8 31.1L187 31.5L196.7 33.8L206.5 38.3L214.9 44.3L221.9 51.3L228.1 59.6L233 68.5L237.4 79.3L240.6 91L242.6 103.8L243.5 119.5L243.4 127.4L242.8 128.8L240 130.5L234.4 132L219.1 133.5L175.8 134L138.2 133.3"/>
  <path class="s1" d="M138.2 162.7L125.6 164L118.6 166.2L116.9 167.7L116.6 168.6L116.5 175.5L117.9 196.1L119.6 205.9L122 214.8L124.8 222.6L128.4 230.5L132.6 237.4L138.2 244.7L146.5 252.8L154.9 258.4L164.7 262.6L175.8 264.9L187 264.5L196.7 262.2L206.5 257.7L214.9 251.7L221.9 244.7L228.1 236.4L233 227.5L237.4 216.7L240.6 205L242.6 192.2L243.5 176.5L243.4 168.6L242.8 167.2L240 165.5L234.4 164L219.1 162.5L175.8 162L138.2 162.7"/>
  <path class="s1" d="M159.1 131.3L131.2 130.1L124.2 129.1L122 128.3L121.7 127.4L135.4 104L140.9 96.8L146.5 90.9L153.5 85.3L161.9 80.6L168.8 78.1L177.2 76.8L185.6 77L194 79L202.3 82.7L210.7 88.5L217.7 95.2L223.2 102.1L228.8 110.6L238.3 127.4L238 128.3L235.8 129.1L220.5 130.8L195.3 131.4L159.1 131.3"/>
  <path class="f1" d="M176 76.7L183.3 73.4L183.3 79.9Z"/>
  <path class="s1" d="M159.1 164.7L131.2 165.9L124.2 166.9L122 167.7L121.7 168.6L135.4 192L140.9 199.2L146.5 205.1L153.5 210.7L161.9 215.4L168.8 217.9L177.2 219.2L185.6 219L194 217L202.3 213.3L210.7 207.5L217.7 200.8L223.2 193.9L228.8 185.4L238.3 168.6L238 167.7L235.8 166.9L220.5 165.2L195.3 164.6L159.1 164.7"/>
  <path class="f1" d="M176 219.3L183.3 216.1L183.3 222.6Z"/>
  <path class="s3 dash" d="M196 93H276V203H196Z"/>
  <text class="t2" x="236" y="16" text-anchor="middle">closed surface: net flux 0</text>
  <path class="edge dash" d="M236 22L236 91"/>
  <rect class="w1" x="462.5" y="128.0" width="31.0" height="40.0"/>
  <rect class="w2" x="493.5" y="128.0" width="31.0" height="40.0"/>
  <text class="th" x="478" y="153" text-anchor="middle">S</text>
  <text class="th" x="509" y="153" text-anchor="middle">N</text>
  <rect class="w1" x="555.5" y="128.0" width="31.0" height="40.0"/>
  <rect class="w2" x="586.5" y="128.0" width="31.0" height="40.0"/>
  <text class="th" x="571" y="153" text-anchor="middle">S</text>
  <text class="th" x="602" y="153" text-anchor="middle">N</text>
  <path class="s1" d="M384.1 30.2L395.7 56.7L409.8 82.2L418.2 95L426.1 105.8L433.3 114.6L441.5 123.4L451.7 132.3L456.6 135.2L461.9 137.3L474.4 139.4L495.4 139.9L519.1 139L534.4 135.7L540 135.1L545.6 135.7L558.1 138.6L565.1 139.4L580.5 139.9L600 139.7L613.9 138.3L619.5 136.9L623.7 135.1L632.1 129.3L641.4 120.5L652.3 107.7L662.5 94L672 79.3L681.4 62.6L689 46.9L695.9 30.2"/>
  <path class="s1" d="M384.1 265.8L395.7 239.3L409.8 213.8L418.2 201L426.1 190.2L433.3 181.4L441.5 172.6L451.7 163.7L456.6 160.8L461.9 158.7L474.4 156.6L495.4 156.1L519.1 157L534.4 160.3L540 160.9L545.6 160.3L558.1 157.4L565.1 156.6L580.5 156.1L600 156.3L613.9 157.7L619.5 159.1L623.7 160.9L632.1 166.7L641.4 175.5L652.3 188.3L662.5 202L672 216.7L681.4 233.4L689 249.1L695.9 265.8"/>
  <path class="s1" d="M445.7 30.2L443.5 42L442.1 53.8L441.7 65.5L442.2 77.3L443.5 89.1L445.8 100.9L448.8 111.7L452.6 121.5L455.2 126.4L458.2 130.3L460.7 132.3L464.7 134.1L475.8 136L495.4 136.6L510.7 136.2L520.5 135L526 133.4L535.8 128.7L540 128.1L545.6 129.3L553.6 133.2L558.1 134.7L565.1 135.9L573.5 136.4L593 136.5L607 135.7L615.3 134.1L620.7 131.3L625.4 125.4L630.2 114.6L634.2 100.9L636.9 86.1L638.1 72.4L638.1 57.7L636.8 43.9L634.3 30.2"/>
  <path class="s1" d="M445.7 265.8L443.5 254L442.1 242.2L441.7 230.5L442.2 218.7L443.5 206.9L445.8 195.1L448.8 184.3L452.6 174.5L455.2 169.6L458.2 165.7L460.7 163.7L464.7 161.9L475.8 160L495.4 159.4L510.7 159.8L520.5 161L526 162.6L535.8 167.3L540 167.9L545.6 166.7L553.6 162.8L558.1 161.3L565.1 160.1L573.5 159.6L593 159.5L607 160.3L615.3 161.9L620.7 164.7L625.4 170.6L630.2 181.4L634.2 195.1L636.9 209.9L638.1 223.6L638.1 238.3L636.8 252.1L634.3 265.8"/>
  <path class="s1" d="M478.6 133.3L471.6 132.6L466.1 131.4L461.9 129.3L460.8 127.4L460.5 117.5L461.7 105.8L464.3 95L468.4 84.2L472.6 76.3L477.2 69.4L482.8 62.7L489.8 56L496.8 50.7L505.1 45.7L513.5 42L521.9 39.5L528.8 38.1L537.2 37.3L545.6 37.5L552.6 38.3L560.9 40.2L567.9 42.6L574.9 45.7L581.9 49.7L588.8 54.8L594.4 59.8L604.2 71.3L608.4 77.9L612 85.2L614.7 92L617 99.9L619.3 113.6L619.2 127.4L618.1 129.3L612.5 131.8L602.8 133.2L588.8 133.8L572.1 133.5L560.9 132.3L555 130.3L552.8 128.3L549.8 123.7L547 120.7L544.2 118.9L540 117.9L537.2 118.3L534.4 119.7L531.6 122.1L526.3 129.3L524.7 130.5L520.5 132L513.5 133.1L503.7 133.7L478.6 133.3"/>
  <path class="f1" d="M536 37.3L543.3 34L543.3 40.5Z"/>
  <path class="s1" d="M478.6 162.7L471.6 163.4L466.1 164.6L461.9 166.7L460.8 168.6L460.5 178.5L461.7 190.2L464.3 201L468.4 211.8L472.6 219.7L477.2 226.6L482.8 233.3L489.8 240L496.8 245.3L505.1 250.3L513.5 254L521.9 256.5L528.8 257.9L537.2 258.7L545.6 258.5L552.6 257.7L560.9 255.8L567.9 253.4L574.9 250.3L581.9 246.3L588.8 241.2L594.4 236.2L604.2 224.7L608.4 218.1L612 210.8L614.7 204L617 196.1L619.3 182.4L619.2 168.6L618.1 166.7L612.5 164.2L602.8 162.8L588.8 162.2L572.1 162.5L560.9 163.7L555 165.7L552.8 167.7L549.8 172.3L547 175.3L544.2 177.1L540 178.1L537.2 177.7L534.4 176.3L531.6 173.9L526.3 166.7L524.7 165.5L520.5 164L513.5 162.9L503.7 162.3L478.6 162.7"/>
  <path class="f1" d="M536 258.7L543.3 255.5L543.3 262Z"/>
  <path class="s1" d="M474.4 130.3L464.4 128.3L471.6 116.3L475.8 110.6L481.4 104.9L487 100.9L492.6 98.4L496.8 97.3L500.9 96.9L505.1 97.3L509.3 98.6L512.1 100.2L515.1 102.8L517.7 106.5L520.5 114.2L523.5 127.4L523.1 128.3L516.3 130.2L505.1 131.1L488.4 131.2L474.4 130.3"/>
  <path class="f1" d="M496.9 96.9L504.2 93.6L504.2 100.2Z"/>
  <path class="s1" d="M474.4 165.7L464.4 167.7L471.6 179.7L475.8 185.4L481.4 191.1L487 195.1L492.6 197.6L496.8 198.7L500.9 199.1L505.1 198.7L509.3 197.4L512.1 195.8L515.1 193.2L517.7 189.5L520.5 181.8L523.5 168.6L523.1 167.7L516.3 165.8L505.1 164.9L488.4 164.8L474.4 165.7"/>
  <path class="f1" d="M496.9 199.1L504.2 195.8L504.2 202.4Z"/>
  <path class="s1" d="M565.1 130.3L558.1 128.9L556.9 128.3L556.5 127.4L560.9 109.6L563.7 104.3L567 100.9L572.1 98.1L577.7 96.9L583.2 97.3L588.8 98.9L594.4 101.8L598.6 104.9L602.8 109L607 114.2L615.6 128.3L607 130.1L595.8 131L577.7 131.2L565.1 130.3"/>
  <path class="f1" d="M575.1 96.9L582.4 93.6L582.4 100.2Z"/>
  <path class="s1" d="M565.1 165.7L558.1 167.1L556.9 167.7L556.5 168.6L560.9 186.4L563.7 191.7L567 195.1L572.1 197.9L577.7 199.1L583.2 198.7L588.8 197.1L594.4 194.2L598.6 191.1L602.8 187L607 181.8L615.6 167.7L607 165.9L595.8 165L577.7 164.8L565.1 165.7"/>
  <path class="f1" d="M575.1 199.1L582.4 195.8L582.4 202.4Z"/>
  <text x="180" y="288" text-anchor="middle">one magnet: every line closes on itself</text>
  <text x="540" y="288" text-anchor="middle">cut in half: two magnets, no lone pole</text>
</svg>
<figcaption>Lines computed for uniformly magnetised rods. They leave at N and return at S outside, then continue from S to N <em>inside</em>, so a surface drawn around one pole still has zero net flux.</figcaption>
</figure>

This is an observation, not a necessity. Isolated magnetic poles would be easy to add to the equations, and many unified theories predict them, but no search has found one.

### Faraday's law: a changing B makes E circulate {#faraday}

$$
\oint_C \mathbf{E}\cdot d\boldsymbol{\ell} = -\frac{d}{dt}\int_S \mathbf{B}\cdot d\mathbf{A}
\qquad\Longleftrightarrow\qquad
\nabla\times\mathbf{E} = -\frac{\partial\mathbf{B}}{\partial t}
$$

<figure class="fig fig--wide">
<svg viewBox="0 0 720 250" role="img" aria-label="Left: a magnet moves toward a loop and drives a current that opposes the change. Right: a region of growing magnetic field out of the page surrounded by clockwise circles of electric field.">
  <rect class="w1" x="35.0" y="100.0" width="60.0" height="40.0"/>
  <rect class="w2" x="95.0" y="100.0" width="60.0" height="40.0"/>
  <text class="th" x="65" y="125" text-anchor="middle">S</text>
  <text class="th" x="125" y="125" text-anchor="middle">N</text>
  <path class="s4" d="M60 165L128.7 165"/>
  <path class="f4" d="M135 165L126.8 168.7L126.8 161.3Z"/>
  <text class="t2" x="97" y="186" text-anchor="middle">motion</text>
  <path class="s1" d="M158 103.9L162.9 101.9L172.7 99L207 91.1L251 82.6L300 74"/>
  <path class="f1" d="M302 72L295.3 76.4L294.3 69.9Z"/>
  <path class="s1" d="M158 113.7L172.7 111.8L207 108.7L300 102"/>
  <path class="f1" d="M302 100L294.9 103.7L294.5 97.2Z"/>
  <path class="s1" d="M158 126.3L172.7 128.2L207 131.3L300 138"/>
  <path class="f1" d="M302 140L294.5 142.8L294.9 136.3Z"/>
  <path class="s1" d="M158 136.1L162.9 138.1L172.7 141L207 148.9L251 157.4L300 166"/>
  <path class="f1" d="M302 168L294.3 170.1L295.3 163.6Z"/>
  <path class="s6 dash" d="M245 48L242.4 48.4L239.8 49.7L237.3 51.8L234.9 54.7L232.6 58.3L228.5 67.7L225.1 79.6L222.7 93.4L221.9 100.7L221 116.1L221.3 131.6L222.7 146.6L225.1 160.4L226.7 166.6L230.5 177.3L234.9 185.3L237.3 188.2L239.8 190.3L242.4 191.6L245 192"/>
  <path class="s6" d="M245 48L247.6 48.4L250.2 49.7L252.7 51.8L255.1 54.7L257.4 58.3L261.5 67.7L264.9 79.6L267.3 93.4L268.7 108.4L269 116.1L268.7 131.6L268.1 139.3L266.2 153.7L263.3 166.6L259.5 177.3L255.1 185.3L252.7 188.2L250.2 190.3L247.6 191.6L245 192"/>
  <path class="f6" d="M269 110L274.7 122.8L263.3 122.8Z"/>
  <path class="f6" d="M221 130L216.5 120L225.5 120Z"/>
  <text class="t2" x="282" y="60">induced current</text>
  <text class="t2" x="318" y="124">B grows</text>
  <text x="180" y="244" text-anchor="middle">approaching N pole: the loop pushes back</text>
  <circle class="w1" cx="560.0" cy="120.0" r="44"/>
  <circle class="f1" cx="526.0" cy="103.0" r="2.6"/>
  <circle class="f1" cx="526.0" cy="120.0" r="2.6"/>
  <circle class="f1" cx="526.0" cy="137.0" r="2.6"/>
  <circle class="f1" cx="543.0" cy="86.0" r="2.6"/>
  <circle class="f1" cx="543.0" cy="103.0" r="2.6"/>
  <circle class="f1" cx="543.0" cy="120.0" r="2.6"/>
  <circle class="f1" cx="543.0" cy="137.0" r="2.6"/>
  <circle class="f1" cx="543.0" cy="154.0" r="2.6"/>
  <circle class="f1" cx="560.0" cy="86.0" r="2.6"/>
  <circle class="f1" cx="560.0" cy="103.0" r="2.6"/>
  <circle class="f1" cx="560.0" cy="120.0" r="2.6"/>
  <circle class="f1" cx="560.0" cy="137.0" r="2.6"/>
  <circle class="f1" cx="560.0" cy="154.0" r="2.6"/>
  <circle class="f1" cx="577.0" cy="86.0" r="2.6"/>
  <circle class="f1" cx="577.0" cy="103.0" r="2.6"/>
  <circle class="f1" cx="577.0" cy="120.0" r="2.6"/>
  <circle class="f1" cx="577.0" cy="137.0" r="2.6"/>
  <circle class="f1" cx="577.0" cy="154.0" r="2.6"/>
  <circle class="f1" cx="594.0" cy="103.0" r="2.6"/>
  <circle class="f1" cx="594.0" cy="120.0" r="2.6"/>
  <circle class="f1" cx="594.0" cy="137.0" r="2.6"/>
  <circle class="s2" cx="560.0" cy="120.0" r="62"/>
  <path class="f2" d="M602.1 165.6L606 155.3L612.3 161.6Z"/>
  <path class="f2" d="M517.9 74.4L514 84.7L507.7 78.4Z"/>
  <circle class="s2" cx="560.0" cy="120.0" r="82"/>
  <path class="f2" d="M615.6 180.3L619.5 170L625.9 176.3Z"/>
  <path class="f2" d="M504.4 59.7L500.5 70L494.1 63.7Z"/>
  <circle class="s2" cx="560.0" cy="120.0" r="102"/>
  <path class="f2" d="M629.2 195L633.1 184.7L639.5 191Z"/>
  <path class="f2" d="M490.8 45L486.9 55.3L480.5 49Z"/>
  <text class="ti" x="652" y="42">E</text>
  <text x="560" y="244" text-anchor="middle">B out of the page and growing: E circulates clockwise</text>
</svg>
<figcaption>Left: the force the loop feels when flux through it changes. Right: the same statement without the loop. The electric field circulates in empty space, and here it has no charge to start or end on.</figcaption>
</figure>

The minus sign is Lenz's law: the induced current opposes the change that caused it. If it helped instead, a nudge to the magnet would grow without limit and energy would not be conserved. Generators, transformers and induction hobs all run on this equation.

### The Ampère–Maxwell law: currents and a changing E make B circulate {#ampere-maxwell}

$$
\oint_C \mathbf{B}\cdot d\boldsymbol{\ell} = \mu_0 I_{\text{enc}} + \mu_0\varepsilon_0\frac{d}{dt}\int_S \mathbf{E}\cdot d\mathbf{A}
\qquad\Longleftrightarrow\qquad
\nabla\times\mathbf{B} = \mu_0\mathbf{J} + \mu_0\varepsilon_0\frac{\partial\mathbf{E}}{\partial t}
$$

<figure class="fig fig--wide">
<svg viewBox="0 0 720 250" role="img" aria-label="Left: circles of magnetic field around a wire carrying current toward the viewer, weaker farther out. Right: a wire interrupted by a charging capacitor, with the same magnetic circulation around the wire and around the gap.">
  <circle class="w4" cx="170.0" cy="115.0" r="11"/>
  <circle class="f4" cx="170.0" cy="115.0" r="3.5"/>
  <circle class="s1" cx="170" cy="115" r="28"/>
  <path class="f1" d="M192.7 131.5L190.6 141.2L184 136.4Z"/>
  <path class="f1" d="M147.3 98.5L149.4 88.8L156 93.6Z"/>
  <circle class="s1" cx="170" cy="115" r="48"/>
  <path class="f1" d="M208.8 143.2L206.8 153L200.2 148.2Z"/>
  <path class="f1" d="M131.2 86.8L133.2 77L139.8 81.8Z"/>
  <circle class="s1" cx="170" cy="115" r="74"/>
  <path class="f1" d="M229.9 158.5L227.8 168.3L221.2 163.5Z"/>
  <path class="f1" d="M110.1 71.5L112.2 61.7L118.8 66.5Z"/>
  <circle class="s1" cx="170" cy="115" r="104"/>
  <path class="f1" d="M254.1 176.1L252.1 185.9L245.5 181.1Z"/>
  <path class="f1" d="M85.9 53.9L87.9 44.1L94.5 48.9Z"/>
  <text x="170" y="247" text-anchor="middle">current toward you: B circulates counterclockwise</text>
  <text class="ti" x="185" y="120">I</text>
  <path class="s4" d="M395 115L520 115"/>
  <path class="s4" d="M610 115L705 115"/>
  <path class="f4" d="M452 115L441 119.9L441 110.1Z"/>
  <path class="f4" d="M676 115L665 119.9L665 110.1Z"/>
  <rect class="f4" x="516.0" y="58.0" width="7.0" height="114.0"/>
  <rect class="f4" x="607.0" y="58.0" width="7.0" height="114.0"/>
  <path class="s2" d="M527 72L597.4 72"/>
  <path class="f2" d="M603 72L595.7 75.3L595.7 68.7Z"/>
  <path class="s2" d="M527 93L597.4 93"/>
  <path class="f2" d="M603 93L595.7 96.3L595.7 89.7Z"/>
  <path class="s2" d="M527 115L597.4 115"/>
  <path class="f2" d="M603 115L595.7 118.3L595.7 111.7Z"/>
  <path class="s2" d="M527 137L597.4 137"/>
  <path class="f2" d="M603 137L595.7 140.3L595.7 133.7Z"/>
  <path class="s2" d="M527 158L597.4 158"/>
  <path class="f2" d="M603 158L595.7 161.3L595.7 154.7Z"/>
  <path class="s1 dash" d="M425 33L423.2 33.5L421.3 34.9L419.6 37.3L417.9 40.6L416.2 44.7L413.3 55.5L410 76.6L408.6 93.1L408 110.6L408.2 128.3L409.2 145.4L410.9 161L413.3 174.5L416.2 185.3L419.6 192.7L421.3 195.1L423.2 196.5L425 197"/>
  <path class="s1" d="M425 33L426.8 33.5L428.7 34.9L430.4 37.3L432.1 40.6L433.8 44.7L436.7 55.5L440 76.6L441.4 93.1L442 110.6L441.8 128.3L440.8 145.4L439.1 161L436.7 174.5L433.8 185.3L430.4 192.7L428.7 195.1L426.8 196.5L425 197"/>
  <path class="f1" d="M442 121L437.5 111L446.5 111Z"/>
  <path class="s1 dash" d="M565 33L563.2 33.5L561.3 34.9L559.6 37.3L557.9 40.6L556.2 44.7L553.3 55.5L550 76.6L548.6 93.1L548 110.6L548.2 128.3L549.2 145.4L550.9 161L553.3 174.5L556.2 185.3L559.6 192.7L561.3 195.1L563.2 196.5L565 197"/>
  <path class="s1" d="M565 33L566.8 33.5L568.7 34.9L570.4 37.3L572.1 40.6L573.8 44.7L576.7 55.5L580 76.6L581.4 93.1L582 110.6L581.8 128.3L580.8 145.4L579.1 161L576.7 174.5L573.8 185.3L570.4 192.7L568.7 195.1L566.8 196.5L565 197"/>
  <path class="f1" d="M582 121L577.5 111L586.5 111Z"/>
  <path class="s1 dash" d="M650 33L648.2 33.5L646.3 34.9L644.6 37.3L642.9 40.6L641.2 44.7L638.3 55.5L635 76.6L633.6 93.1L633 110.6L633.2 128.3L634.2 145.4L635.9 161L638.3 174.5L641.2 185.3L644.6 192.7L646.3 195.1L648.2 196.5L650 197"/>
  <path class="s1" d="M650 33L651.8 33.5L653.7 34.9L655.4 37.3L657.1 40.6L658.8 44.7L661.7 55.5L665 76.6L666.4 93.1L667 110.6L666.8 128.3L665.8 145.4L664.1 161L661.7 174.5L658.8 185.3L655.4 192.7L653.7 195.1L651.8 196.5L650 197"/>
  <path class="f1" d="M667 121L662.5 111L671.5 111Z"/>
  <text class="t2" x="405" y="18">around I</text>
  <text class="t2" x="565" y="18" text-anchor="middle">around ε₀ ∂E/∂t</text>
  <text class="t2" x="650" y="18" text-anchor="middle">around I</text>
  <text x="560" y="247" text-anchor="middle">charging capacitor: a growing E acts as a current</text>
</svg>
<figcaption>No charge crosses the gap, yet the magnetic field there is the one the current would have produced. Maxwell added this term; it is what lets fields propagate without matter.</figcaption>
</figure>

> **Why the last term matters.** In empty space the two curl equations feed each other: a changing $\mathbf{E}$ makes $\mathbf{B}$, a changing $\mathbf{B}$ makes $\mathbf{E}$. Combining them gives a wave of speed $1/\sqrt{\mu_0\varepsilon_0}$. Maxwell calculated this number from bench measurements of capacitors and coils, found the measured speed of light, and concluded that light is an electromagnetic wave.
{: .key }

## One theory, twenty decades

<figure class="fig fig--wide">
<svg viewBox="0 0 760 282" role="img" aria-label="The electromagnetic spectrum on a logarithmic frequency axis from 10 hertz to 10 to the 21 hertz, with wavelength and photon energy scales and typical sources.">
  <rect class="w1" x="20.0" y="110.0" width="269.2" height="46.0"/>
  <text x="154.588" y="138" text-anchor="middle">Radio</text>
  <rect class="w3" x="289.2" y="110.0" width="108.0" height="46.0"/>
  <text x="343.176" y="138" text-anchor="middle">Microwave</text>
  <rect class="w2" x="397.2" y="110.0" width="112.5" height="46.0"/>
  <text x="453.424" y="138" text-anchor="middle">Infrared</text>
  <rect class="w7" x="519.7" y="110.0" width="57.5" height="46.0"/>
  <text x="548.428" y="138" text-anchor="middle">UV</text>
  <rect class="w5" x="577.2" y="110.0" width="108.0" height="46.0"/>
  <text x="631.176" y="138" text-anchor="middle">X-ray</text>
  <rect class="w8" x="685.2" y="110.0" width="54.8" height="46.0"/>
  <text x="712.588" y="138" text-anchor="middle">Gamma</text>
  <rect class="f4" x="509.7" y="102.0" width="10.0" height="62.0"/>
  <text class="th" x="503" y="94">visible: 0.28 of a decade</text>
  <path class="axis" d="M56 156L56 166"/>
  <text class="t2" x="56" y="181" text-anchor="middle">10²</text>
  <text class="t2" x="56" y="203" text-anchor="middle">3000 km</text>
  <text class="t2" x="56" y="225" text-anchor="middle">0.4 peV</text>
  <path class="axis" d="M164 156L164 166"/>
  <text class="t2" x="164" y="181" text-anchor="middle">10⁵</text>
  <text class="t2" x="164" y="203" text-anchor="middle">3 km</text>
  <text class="t2" x="164" y="225" text-anchor="middle">0.4 neV</text>
  <path class="axis" d="M272 156L272 166"/>
  <text class="t2" x="272" y="181" text-anchor="middle">10⁸</text>
  <text class="t2" x="272" y="203" text-anchor="middle">3 m</text>
  <text class="t2" x="272" y="225" text-anchor="middle">0.4 µeV</text>
  <path class="axis" d="M380 156L380 166"/>
  <text class="t2" x="380" y="181" text-anchor="middle">10¹¹</text>
  <text class="t2" x="380" y="203" text-anchor="middle">3 mm</text>
  <text class="t2" x="380" y="225" text-anchor="middle">0.4 meV</text>
  <path class="axis" d="M488 156L488 166"/>
  <text class="t2" x="488" y="181" text-anchor="middle">10¹⁴</text>
  <text class="t2" x="488" y="203" text-anchor="middle">3 µm</text>
  <text class="t2" x="488" y="225" text-anchor="middle">0.4 eV</text>
  <path class="axis" d="M596 156L596 166"/>
  <text class="t2" x="596" y="181" text-anchor="middle">10¹⁷</text>
  <text class="t2" x="596" y="203" text-anchor="middle">3 nm</text>
  <text class="t2" x="596" y="225" text-anchor="middle">0.4 keV</text>
  <path class="axis" d="M704 156L704 166"/>
  <text class="t2" x="704" y="181" text-anchor="middle">10²⁰</text>
  <text class="t2" x="704" y="203" text-anchor="middle">3 pm</text>
  <text class="t2" x="704" y="225" text-anchor="middle">0.4 MeV</text>
  <text class="t2" x="20" y="247">Rows: frequency (Hz), wavelength in vacuum, photon energy</text>
  <path class="edge dash" d="M45.2 37L45.2 108"/>
  <text class="t2" x="56" y="30" text-anchor="middle">mains 50 Hz</text>
  <path class="edge dash" d="M200 37L200 108"/>
  <text class="t2" x="200" y="30" text-anchor="middle">AM radio</text>
  <path class="edge dash" d="M272 65L272 108"/>
  <text class="t2" x="272" y="58" text-anchor="middle">FM radio</text>
  <path class="edge dash" d="M322 37L322 108"/>
  <text class="t2" x="322.01" y="30" text-anchor="middle">Wi-Fi, oven</text>
  <path class="edge dash" d="M387.3 65L387.3 108"/>
  <text class="t2" x="387.348" y="58" text-anchor="middle">cosmic background</text>
  <path class="edge dash" d="M469.2 65L469.2 108"/>
  <text class="t2" x="469.176" y="58" text-anchor="middle">body heat</text>
  <path class="edge dash" d="M668 37L668 108"/>
  <text class="t2" x="668" y="30" text-anchor="middle">medical X-ray</text>
  <path class="edge dash" d="M707.3 65L707.3 108"/>
  <text class="t2" x="707.313" y="58" text-anchor="middle">PET scan</text>
  <text class="t2" x="20" y="270">Band edges are conventions; X-rays and gamma rays overlap and are often told apart by origin.</text>
</svg>
<figcaption>One theory covers twenty decades of frequency. What changes is the ratio of wavelength to the size of the objects involved, and whether the photon energy (bottom row) is enough to excite or ionise an atom, a few eV.</figcaption>
</figure>

## Which approximation to use

The full equations are rarely needed at once. The deciding quantity is the size $L$ of the system compared with the distance light travels during one characteristic time $T$ of the change, $cT$ (the wavelength, for an oscillation).

| Regime | Condition | What simplifies | Typical problems |
|---|---|---|---|
| Statics | nothing changes | $\mathbf{E}$ and $\mathbf{B}$ decouple | capacitors, magnets, molecules |
| Quasi-statics | $L \ll cT$ | drop retardation; keep induction | circuits, motors, 50 Hz power |
| Waves | $L \sim cT$ or larger | nothing | antennas, waveguides, radar |
| Ray optics | $L \gg \lambda$ | waves become rays | lenses, mirrors |
| Quantum | few photons, or atomic scale | replace the classical field | photoelectric effect, lasers, spectra |

At 50 Hz, $cT = 6000$ km, so a house is a circuit. At 5 GHz it is 6 cm, so a phone's circuit board is a wave problem.

The classical theory fails where the photon number is small, and for the self-force of a point charge, where it gives infinite energy. Both are handled by [quantum electrodynamics](../quantum-field-theory.html). In the other direction there is no conflict to repair: Maxwell's equations already obey [special relativity](../relativity/special-relativity.html), and were the reason for it.

## Sizes worth knowing

| Electric field | V/m | Magnetic field | T |
|---|---|---|---|
| Fair-weather atmosphere | about 100 | Earth's surface | 2.5 to $6.5\times10^{-5}$ |
| Peak field of full sunlight | $1.0\times10^{3}$ | Peak field of full sunlight | $3.4\times10^{-6}$ |
| Breakdown of dry air | $3\times10^{6}$ | Surface of a strong neodymium magnet | about 0.5 |
| Across a cell membrane | about $10^{7}$ | Hospital MRI | 1.5 to 3 |
| At the first Bohr radius in hydrogen | $5.1\times10^{11}$ | Strongest steady-field user magnet (Hefei hybrid, 2022) | 45.2 |

The pairs are not directly comparable. In a wave $E = cB$, so 1 T corresponds to $3\times10^8$ V/m in its effect on a charge moving near light speed. That is why motors are magnetic: 1 T is routine in iron, while air breaks down at 3 MV/m, and the stored energy densities differ by a factor of $10^4$.

## Units and constants

These pages use SI units. The constants are linked by $\mu_0\varepsilon_0 c^2 = 1$.

| Constant | Value (CODATA 2022) |
|---|---|
| $c$ | 299 792 458 m/s, exact |
| $e$ | $1.602\,176\,634\times10^{-19}$ C, exact |
| $\varepsilon_0$ | $8.854\,187\,8188(14)\times10^{-12}$ F/m |
| $\mu_0$ | $1.256\,637\,061\,27(20)\times10^{-6}$ N/A² |
| $k = 1/4\pi\varepsilon_0$ | $8.988\times10^{9}$ N m²/C² |
| $Z_0 = \mu_0 c$ | 376.73 Ω, the impedance of free space |

Since the 2019 revision of the SI, $e$ is fixed and $\mu_0$ is measured. It is no longer exactly $4\pi\times10^{-7}$, though it agrees to better than one part in $10^9$.

Many theory texts use Gaussian units, in which $\mathbf{E}$ and $\mathbf{B}$ have the same dimensions, $\varepsilon_0$ and $\mu_0$ disappear, and factors of $4\pi$ and $c$ appear in their place. The Gaussian force law is $\mathbf{F} = q(\mathbf{E} + \mathbf{v}\times\mathbf{B}/c)$, a quick way to tell which system a book uses.

## Where to go

1. [Electrostatics and magnetostatics](statics.html): fields of charges and steady currents, conductors, dielectrics, magnets. Start here.
2. [Maxwell's equations and waves](maxwell-and-waves.html): induction, energy flow, light, polarisation, cables and waveguides.
3. [Radiation and relativity](radiation.html): how accelerating charges radiate, and $\mathbf{E}$ and $\mathbf{B}$ as one relativistic object.
4. [Optics](optics.html): lenses, interference and diffraction.

You need vector calculus (gradient, divergence, curl and their integral theorems) and [Newtonian mechanics](../classical-mechanics/newtonian.html).

## See also

- [Oscillations and waves](../classical-mechanics/waves.html): the wave equation, impedance and dispersion in mechanical systems.
- [Gauge theory and the Standard Model](../gauge-and-standard-model.html): electromagnetism as the simplest gauge theory.
- [Tensor formalism](../relativity/tensor-formalism.html): the notation in which Maxwell's equations become two lines.
