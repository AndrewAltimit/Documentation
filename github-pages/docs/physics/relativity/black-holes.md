---
layout: docs
title: "Relativity: Black Holes"
description: "Horizons, orbits, spin, Penrose diagrams, Hawking radiation, the information paradox, and what observations have confirmed as of December 2026."
permalink: /docs/physics/relativity/black-holes.html
---

A black hole is a region of spacetime that light cannot leave. Its boundary, the **event horizon**, is not a surface made of anything: it is the place where the outgoing side of every light cone stops moving outward. Almost everything on this page follows from that one picture. Matter that crosses must keep falling because the inside of the light cone points inward, the area of the horizon can only grow, and once quantum mechanics is added that area behaves as an entropy.

This page covers the stationary solutions (Schwarzschild, Reissner–Nordström, Kerr), their orbits and causal structure, black-hole thermodynamics, the information paradox and the observations. It assumes [General Relativity](general-relativity.html) and uses the language of [Tensor Formalism](tensor-formalism.html). How black holes form from stars, and how accretion and jets work, are on [Compact Objects & High Energy](../astrophysics/compact-objects.html).

**Conventions.** Geometric units $G = c = 1$ throughout unless SI factors are shown explicitly, so mass, length and time share a dimension ($M_\odot \approx 1.48\ \text{km} \approx 4.93\ \mu\text{s}$). Signature $(-,+,+,+)$; $d\Omega^2 = d\theta^2 + \sin^2\theta\, d\phi^2$ is the unit 2-sphere metric. Charge $Q$ is in geometrized Gaussian units and spin enters through $a = J/M$. To restore SI units substitute $M \to GM/c^2$, $Q^2 \to GQ^2/(4\pi\varepsilon_0 c^4)$ and $a \to J/(Mc)$.

### The stationary family at a glance

| Solution | Parameters | Horizons | Singularity | Found |
|----------|-----------|----------|-------------|-------|
| Schwarzschild | $M$ | $r = 2M$ | Spacelike, $r = 0$ | 1916 |
| Reissner–Nordström | $M, Q$ | $r_\pm = M \pm \sqrt{M^2 - Q^2}$ | Timelike, $r = 0$ | 1916–1918 |
| Kerr | $M, J$ | $r_\pm = M \pm \sqrt{M^2 - a^2}$ | Timelike ring, $r = 0,\ \theta = \pi/2$ | 1963 |
| Kerr–Newman | $M, J, Q$ | $r_\pm = M \pm \sqrt{M^2 - a^2 - Q^2}$ | Timelike ring | 1965 |

Astrophysical black holes are described, to excellent approximation, by the Kerr metric: any net charge is rapidly neutralized by surrounding plasma, while angular momentum is inherited from the collapsing matter and is hard to shed.

## The Schwarzschild Solution

Karl Schwarzschild found the static, spherically symmetric vacuum solution in 1916, weeks after Einstein published the field equations:

$$ds^2 = -\left(1-\frac{2M}{r}\right)dt^2 + \left(1-\frac{2M}{r}\right)^{-1}dr^2 + r^2\,d\Omega^2 .$$

By **Birkhoff's theorem** this is the *unique* spherically symmetric vacuum solution, and its exterior is automatically static. It therefore describes the space outside any non-rotating spherical body (a star, a planet or a black hole), even one that is pulsating or collapsing radially, since spherically symmetric motion cannot radiate gravitational waves. For $r \gg 2M$ the metric approaches Minkowski space and $g_{tt} = -(1 + 2\Phi)$ with Newtonian potential $\Phi = -M/r$.

### Schwarzschild radius and event horizon

The metric factor $1 - 2M/r$ vanishes at the **Schwarzschild radius**

$$r_s = 2M = \frac{2GM}{c^2} \approx 2.95\ \text{km}\times\frac{M}{M_\odot}.$$

For the Earth $r_s \approx 9\ \text{mm}$. A body compressed inside its Schwarzschild radius must collapse, and the sphere $r = r_s$ becomes its **event horizon**: the boundary of the set of events that can send signals to future null infinity.

The horizon is a **coordinate singularity**, not a physical one. The curvature invariant (Kretschmann scalar)

$$K = R_{\mu\nu\rho\sigma}R^{\mu\nu\rho\sigma} = \frac{48M^2}{r^6}$$

is finite at $r = 2M$, and an infalling observer crosses the horizon in finite proper time with nothing locally remarkable happening. The divergence of $g_{rr}$ reflects only the failure of the static coordinates, much as longitude fails at the poles.

**Tidal forces at the horizon.** The radial tidal acceleration across a body of length $L$ is $\Delta a \approx 2GML/r^3$. Evaluated at $r = r_s$ it scales as $1/M^2$:

| Black hole | Mass | Tidal stretch across 2 m at the horizon |
|------------|------|-----------------------------------------|
| Stellar | $10\,M_\odot$ | $\sim 2\times10^{8}\ \text{m/s}^2$ (lethal long before the horizon) |
| Sagittarius A* | $4.3\times10^{6}\,M_\odot$ | $\sim 10^{-3}\ \text{m/s}^2$ (imperceptible) |
| M87* | $6.5\times10^{9}\,M_\odot$ | $\sim 5\times10^{-10}\ \text{m/s}^2$ |

Large black holes can therefore be entered intact; small ones "spaghettify" infalling matter well outside the horizon.

### Light cones across the horizon

The clearest way to see what the horizon does is to follow light. Define the **tortoise coordinate** and the ingoing null coordinate

$$r_* = r + 2M \ln\left|\frac{r}{2M} - 1\right|, \qquad v = t + r_* .$$

In **ingoing Eddington–Finkelstein coordinates** $(v, r, \theta, \phi)$ the metric is

$$ds^2 = -\left(1-\frac{2M}{r}\right)dv^2 + 2\,dv\,dr + r^2\,d\Omega^2 ,$$

which is regular at $r = 2M$ ($\det g = -r^4\sin^2\theta$). Ingoing radial light rays are the lines $v = \text{const}$. The outgoing rays obey $dr/dv = \tfrac{1}{2}(1 - 2M/r)$, which is positive outside, zero at the horizon and negative inside.

<figure class="fig">
<svg viewBox="0 0 720 350" role="img" aria-label="Spacetime diagram of light cones near a Schwarzschild black hole in ingoing Eddington-Finkelstein coordinates; cones tilt inward and at the horizon the outgoing edge is vertical">
  <rect class="w8" x="70" y="36" width="176" height="264"/>
  <path class="s3" d="M70 234L72.9 235.5L75.8 236.9L78.7 238.4L81.6 239.8L84.5 241.3L87.4 242.7L90.3 244.2L93.2 245.6L96.1 247.1L99 248.5L101.9 250L104.8 251.4L107.8 252.9L110.7 254.3L113.6 255.8L116.5 257.2L119.4 258.7L122.3 260.1L125.2 261.6L128.1 263L131 264.5L133.9 265.9L136.8 267.4L139.7 268.8L142.6 270.3L145.5 271.8L148.4 273.2L151.3 274.7L154.2 276.1L157.1 277.6L160 279L162.9 280.5L165.8 281.9L168.7 283.4L171.6 284.8L174.5 286.3L177.4 287.7L180.4 289.2L183.3 290.6L186.2 292.1L189.1 293.5L192 295L194.9 296.4L197.8 297.9L200.7 299.3"/>
  <path class="s3" d="M70 168L72.9 169.5L75.8 170.9L78.7 172.4L81.6 173.8L84.5 175.3L87.4 176.7L90.3 178.2L93.2 179.6L96.1 181.1L99 182.5L101.9 184L104.8 185.4L107.8 186.9L110.7 188.3L113.6 189.8L116.5 191.2L119.4 192.7L122.3 194.1L125.2 195.6L128.1 197L131 198.5L133.9 199.9L136.8 201.4L139.7 202.8L142.6 204.3L145.5 205.8L148.4 207.2L151.3 208.7L154.2 210.1L157.1 211.6L160 213L162.9 214.5L165.8 215.9L168.7 217.4L171.6 218.8L174.5 220.3L177.4 221.7L180.4 223.2L183.3 224.6L186.2 226.1L189.1 227.5L192 229L194.9 230.4L197.8 231.9L200.7 233.3L203.6 234.8L206.5 236.2L209.4 237.7L212.3 239.1L215.2 240.6L218.1 242.1L221 243.5L223.9 245L226.8 246.4L229.7 247.9L232.6 249.3L235.5 250.8L238.4 252.2L241.3 253.7L244.2 255.1L247.1 256.6L250 258L253 259.5L255.9 260.9L258.8 262.4L261.7 263.8L264.6 265.3L267.5 266.7L270.4 268.2L273.3 269.6L276.2 271.1L279.1 272.5L282 274L284.9 275.4L287.8 276.9L290.7 278.4L293.6 279.8L296.5 281.3L299.4 282.7L302.3 284.2L305.2 285.6L308.1 287.1L311 288.5L313.9 290L316.8 291.4L319.7 292.9L322.6 294.3L325.6 295.8L328.5 297.2L331.4 298.7"/>
  <path class="s3" d="M70 102L72.9 103.5L75.8 104.9L78.7 106.4L81.6 107.8L84.5 109.3L87.4 110.7L90.3 112.2L93.2 113.6L96.1 115.1L99 116.5L101.9 118L104.8 119.4L107.8 120.9L110.7 122.3L113.6 123.8L116.5 125.2L119.4 126.7L122.3 128.1L125.2 129.6L128.1 131L131 132.5L133.9 133.9L136.8 135.4L139.7 136.8L142.6 138.3L145.5 139.8L148.4 141.2L151.3 142.7L154.2 144.1L157.1 145.6L160 147L162.9 148.5L165.8 149.9L168.7 151.4L171.6 152.8L174.5 154.3L177.4 155.7L180.4 157.2L183.3 158.6L186.2 160.1L189.1 161.5L192 163L194.9 164.4L197.8 165.9L200.7 167.3L203.6 168.8L206.5 170.2L209.4 171.7L212.3 173.1L215.2 174.6L218.1 176.1L221 177.5L223.9 179L226.8 180.4L229.7 181.9L232.6 183.3L235.5 184.8L238.4 186.2L241.3 187.7L244.2 189.1L247.1 190.6L250 192L253 193.5L255.9 194.9L258.8 196.4L261.7 197.8L264.6 199.3L267.5 200.7L270.4 202.2L273.3 203.6L276.2 205.1L279.1 206.5L282 208L284.9 209.4L287.8 210.9L290.7 212.4L293.6 213.8L296.5 215.3L299.4 216.7L302.3 218.2L305.2 219.6L308.1 221.1L311 222.5L313.9 224L316.8 225.4L319.7 226.9L322.6 228.3L325.6 229.8L328.5 231.2L331.4 232.7L334.3 234.1L337.2 235.6L340.1 237L343 238.5L345.9 239.9L348.8 241.4L351.7 242.8L354.6 244.3L357.5 245.7L360.4 247.2L363.3 248.7L366.2 250.1L369.1 251.6L372 253L374.9 254.5L377.8 255.9L380.7 257.4L383.6 258.8L386.5 260.3L389.4 261.7L392.3 263.2L395.2 264.6L398.2 266.1L401.1 267.5L404 269L406.9 270.4L409.8 271.9L412.7 273.3L415.6 274.8L418.5 276.2L421.4 277.7L424.3 279.1L427.2 280.6L430.1 282L433 283.5L435.9 285L438.8 286.4L441.7 287.9L444.6 289.3L447.5 290.8L450.4 292.2L453.3 293.7L456.2 295.1L459.1 296.6L462 298L464.9 299.5"/>
  <path class="s3" d="M70 36L72.9 37.5L75.8 38.9L78.7 40.4L81.6 41.8L84.5 43.3L87.4 44.7L90.3 46.2L93.2 47.6L96.1 49.1L99 50.5L101.9 52L104.8 53.4L107.8 54.9L110.7 56.3L113.6 57.8L116.5 59.2L119.4 60.7L122.3 62.1L125.2 63.6L128.1 65L131 66.5L133.9 67.9L136.8 69.4L139.7 70.8L142.6 72.3L145.5 73.8L148.4 75.2L151.3 76.7L154.2 78.1L157.1 79.6L160 81L162.9 82.5L165.8 83.9L168.7 85.4L171.6 86.8L174.5 88.3L177.4 89.7L180.4 91.2L183.3 92.6L186.2 94.1L189.1 95.5L192 97L194.9 98.4L197.8 99.9L200.7 101.3L203.6 102.8L206.5 104.2L209.4 105.7L212.3 107.1L215.2 108.6L218.1 110.1L221 111.5L223.9 113L226.8 114.4L229.7 115.9L232.6 117.3L235.5 118.8L238.4 120.2L241.3 121.7L244.2 123.1L247.1 124.6L250 126L253 127.5L255.9 128.9L258.8 130.4L261.7 131.8L264.6 133.3L267.5 134.7L270.4 136.2L273.3 137.6L276.2 139.1L279.1 140.5L282 142L284.9 143.4L287.8 144.9L290.7 146.4L293.6 147.8L296.5 149.3L299.4 150.7L302.3 152.2L305.2 153.6L308.1 155.1L311 156.5L313.9 158L316.8 159.4L319.7 160.9L322.6 162.3L325.6 163.8L328.5 165.2L331.4 166.7L334.3 168.1L337.2 169.6L340.1 171L343 172.5L345.9 173.9L348.8 175.4L351.7 176.8L354.6 178.3L357.5 179.7L360.4 181.2L363.3 182.7L366.2 184.1L369.1 185.6L372 187L374.9 188.5L377.8 189.9L380.7 191.4L383.6 192.8L386.5 194.3L389.4 195.7L392.3 197.2L395.2 198.6L398.2 200.1L401.1 201.5L404 203L406.9 204.4L409.8 205.9L412.7 207.3L415.6 208.8L418.5 210.2L421.4 211.7L424.3 213.1L427.2 214.6L430.1 216L433 217.5L435.9 219L438.8 220.4L441.7 221.9L444.6 223.3L447.5 224.8L450.4 226.2L453.3 227.7L456.2 229.1L459.1 230.6L462 232L464.9 233.5L467.8 234.9L470.8 236.4L473.7 237.8L476.6 239.3L479.5 240.7L482.4 242.2L485.3 243.6L488.2 245.1L491.1 246.5L494 248L496.9 249.4L499.8 250.9L502.7 252.3L505.6 253.8L508.5 255.3L511.4 256.7L514.3 258.2L517.2 259.6L520.1 261.1L523 262.5L525.9 264L528.8 265.4L531.7 266.9L534.6 268.3L537.5 269.8L540.4 271.2L543.4 272.7L546.3 274.1L549.2 275.6L552.1 277L555 278.5L557.9 279.9L560.8 281.4L563.7 282.8L566.6 284.3L569.5 285.7L572.4 287.2L575.3 288.6L578.2 290.1L581.1 291.6L584 293L586.9 294.5L589.8 295.9L592.7 297.4L595.6 298.8"/>
  <path class="s3" d="M203.6 36.8L206.5 38.2L209.4 39.7L212.3 41.1L215.2 42.6L218.1 44.1L221 45.5L223.9 47L226.8 48.4L229.7 49.9L232.6 51.3L235.5 52.8L238.4 54.2L241.3 55.7L244.2 57.1L247.1 58.6L250 60L253 61.5L255.9 62.9L258.8 64.4L261.7 65.8L264.6 67.3L267.5 68.7L270.4 70.2L273.3 71.6L276.2 73.1L279.1 74.5L282 76L284.9 77.4L287.8 78.9L290.7 80.4L293.6 81.8L296.5 83.3L299.4 84.7L302.3 86.2L305.2 87.6L308.1 89.1L311 90.5L313.9 92L316.8 93.4L319.7 94.9L322.6 96.3L325.6 97.8L328.5 99.2L331.4 100.7L334.3 102.1L337.2 103.6L340.1 105L343 106.5L345.9 107.9L348.8 109.4L351.7 110.8L354.6 112.3L357.5 113.7L360.4 115.2L363.3 116.7L366.2 118.1L369.1 119.6L372 121L374.9 122.5L377.8 123.9L380.7 125.4L383.6 126.8L386.5 128.3L389.4 129.7L392.3 131.2L395.2 132.6L398.2 134.1L401.1 135.5L404 137L406.9 138.4L409.8 139.9L412.7 141.3L415.6 142.8L418.5 144.2L421.4 145.7L424.3 147.1L427.2 148.6L430.1 150L433 151.5L435.9 153L438.8 154.4L441.7 155.9L444.6 157.3L447.5 158.8L450.4 160.2L453.3 161.7L456.2 163.1L459.1 164.6L462 166L464.9 167.5L467.8 168.9L470.8 170.4L473.7 171.8L476.6 173.3L479.5 174.7L482.4 176.2L485.3 177.6L488.2 179.1L491.1 180.5L494 182L496.9 183.4L499.8 184.9L502.7 186.3L505.6 187.8L508.5 189.3L511.4 190.7L514.3 192.2L517.2 193.6L520.1 195.1L523 196.5L525.9 198L528.8 199.4L531.7 200.9L534.6 202.3L537.5 203.8L540.4 205.2L543.4 206.7L546.3 208.1L549.2 209.6L552.1 211L555 212.5L557.9 213.9L560.8 215.4L563.7 216.8L566.6 218.3L569.5 219.7L572.4 221.2L575.3 222.6L578.2 224.1L581.1 225.6L584 227L586.9 228.5L589.8 229.9L592.7 231.4L595.6 232.8L598.5 234.3L601.4 235.7L604.3 237.2L607.2 238.6L610.1 240.1L613 241.5L616 243L618.9 244.4L621.8 245.9L624.7 247.3L627.6 248.8L630.5 250.2L633.4 251.7L636.3 253.1L639.2 254.6L642.1 256L645 257.5L647.9 258.9"/>
  <path class="s3" d="M334.3 36.1L337.2 37.6L340.1 39L343 40.5L345.9 41.9L348.8 43.4L351.7 44.8L354.6 46.3L357.5 47.7L360.4 49.2L363.3 50.7L366.2 52.1L369.1 53.6L372 55L374.9 56.5L377.8 57.9L380.7 59.4L383.6 60.8L386.5 62.3L389.4 63.7L392.3 65.2L395.2 66.6L398.2 68.1L401.1 69.5L404 71L406.9 72.4L409.8 73.9L412.7 75.3L415.6 76.8L418.5 78.2L421.4 79.7L424.3 81.1L427.2 82.6L430.1 84L433 85.5L435.9 87L438.8 88.4L441.7 89.9L444.6 91.3L447.5 92.8L450.4 94.2L453.3 95.7L456.2 97.1L459.1 98.6L462 100L464.9 101.5L467.8 102.9L470.8 104.4L473.7 105.8L476.6 107.3L479.5 108.7L482.4 110.2L485.3 111.6L488.2 113.1L491.1 114.5L494 116L496.9 117.4L499.8 118.9L502.7 120.3L505.6 121.8L508.5 123.3L511.4 124.7L514.3 126.2L517.2 127.6L520.1 129.1L523 130.5L525.9 132L528.8 133.4L531.7 134.9L534.6 136.3L537.5 137.8L540.4 139.2L543.4 140.7L546.3 142.1L549.2 143.6L552.1 145L555 146.5L557.9 147.9L560.8 149.4L563.7 150.8L566.6 152.3L569.5 153.7L572.4 155.2L575.3 156.6L578.2 158.1L581.1 159.6L584 161L586.9 162.5L589.8 163.9L592.7 165.4L595.6 166.8L598.5 168.3L601.4 169.7L604.3 171.2L607.2 172.6L610.1 174.1L613 175.5L616 177L618.9 178.4L621.8 179.9L624.7 181.3L627.6 182.8L630.5 184.2L633.4 185.7L636.3 187.1L639.2 188.6L642.1 190L645 191.5L647.9 192.9"/>
  <path class="s3" d="M467.8 36.9L470.8 38.4L473.7 39.8L476.6 41.3L479.5 42.7L482.4 44.2L485.3 45.6L488.2 47.1L491.1 48.5L494 50L496.9 51.4L499.8 52.9L502.7 54.3L505.6 55.8L508.5 57.3L511.4 58.7L514.3 60.2L517.2 61.6L520.1 63.1L523 64.5L525.9 66L528.8 67.4L531.7 68.9L534.6 70.3L537.5 71.8L540.4 73.2L543.4 74.7L546.3 76.1L549.2 77.6L552.1 79L555 80.5L557.9 81.9L560.8 83.4L563.7 84.8L566.6 86.3L569.5 87.7L572.4 89.2L575.3 90.6L578.2 92.1L581.1 93.6L584 95L586.9 96.5L589.8 97.9L592.7 99.4L595.6 100.8L598.5 102.3L601.4 103.7L604.3 105.2L607.2 106.6L610.1 108.1L613 109.5L616 111L618.9 112.4L621.8 113.9L624.7 115.3L627.6 116.8L630.5 118.2L633.4 119.7L636.3 121.1L639.2 122.6L642.1 124L645 125.5L647.9 126.9"/>
  <path class="s1" d="M608.2 299.9L611.4 296.7L614.6 293.6L617.9 290.4L621.1 287.3L624.4 284.1L627.6 281L630.8 277.9L634.1 274.8L637.3 271.7L640.5 268.7L643.8 265.6L647 262.5L650 259.8"/>
  <path class="s1" d="M505.6 299.8L508.9 296L512.1 292.2L515.3 288.4L518.6 284.7L521.8 281L525.1 277.3L528.3 273.7L531.5 270.1L534.8 266.5L538 262.9L541.2 259.3L544.5 255.8L547.7 252.3L551 248.8L554.2 245.3L557.4 241.8L560.7 238.4L563.9 235L567.2 231.6L570.4 228.2L573.6 224.8L576.9 221.5L580.1 218.1L583.3 214.8L586.6 211.5L589.8 208.2L593.1 205L596.3 201.7L599.5 198.5L602.8 195.3L606 192L609.2 188.8L612.5 185.7L615.7 182.5L619 179.3L622.2 176.2L625.4 173.1L628.7 170L631.9 166.9L635.1 163.8L638.4 160.7L641.6 157.6L644.9 154.6L648.1 151.5L650 149.8"/>
  <path class="s1" d="M422.2 299.6L425.5 294.8L428.7 290L432 285.3L435.2 280.7L438.4 276.1L441.7 271.5L444.9 267L448.2 262.5L451.4 258.1L454.6 253.8L457.9 249.4L461.1 245.1L464.3 240.9L467.6 236.7L470.8 232.5L474.1 228.4L477.3 224.3L480.5 220.2L483.8 216.2L487 212.2L490.2 208.2L493.5 204.3L496.7 200.4L500 196.5L503.2 192.6L506.4 188.8L509.7 185L512.9 181.3L516.2 177.5L519.4 173.8L522.6 170.1L525.9 166.4L529.1 162.8L532.3 159.2L535.6 155.6L538.8 152L542.1 148.4L545.3 144.9L548.5 141.4L551.8 137.9L555 134.4L558.2 131L561.5 127.5L564.7 124.1L568 120.7L571.2 117.3L574.4 114L577.7 110.6L580.9 107.3L584.2 104L587.4 100.7L590.6 97.4L593.9 94.2L597.1 90.9L600.3 87.7L603.6 84.4L606.8 81.2L610.1 78.1L613.3 74.9L616.5 71.7L619.8 68.6L623 65.4L626.2 62.3L629.5 59.2L632.7 56.1L636 53L639.2 49.9L642.4 46.9L645.7 43.8L648.9 40.8L650 39.8"/>
  <path class="s1" d="M358.8 299.8L362.1 293.2L365.3 286.8L368.6 280.4L371.8 274.2L375 268.1L378.3 262.1L381.5 256.3L384.7 250.5L388 244.8L391.2 239.2L394.5 233.7L397.7 228.3L400.9 223L404.2 217.7L407.4 212.5L410.6 207.4L413.9 202.4L417.1 197.4L420.4 192.5L423.6 187.6L426.8 182.8L430.1 178.1L433.3 173.4L436.5 168.7L439.8 164.2L443 159.6L446.3 155.1L449.5 150.7L452.7 146.3L456 141.9L459.2 137.6L462.5 133.4L465.7 129.1L468.9 124.9L472.2 120.8L475.4 116.7L478.6 112.6L481.9 108.5L485.1 104.5L488.4 100.5L491.6 96.6L494.8 92.6L498.1 88.7L501.3 84.9L504.5 81L507.8 77.2L511 73.4L514.3 69.7L517.5 66L520.7 62.3L524 58.6L527.2 54.9L530.5 51.3L533.7 47.7L536.9 44.1L540.2 40.5L543.4 37L544.2 36.1"/>
  <path class="s1" d="M314.6 299.6L317.8 289.8L321.1 280.5L324.3 271.4L327.5 262.7L330.8 254.2L334 246L337.2 238L340.5 230.2L343.7 222.7L347 215.3L350.2 208.2L353.4 201.1L356.7 194.3L359.9 187.6L363.2 181.1L366.4 174.6L369.6 168.3L372.9 162.2L376.1 156.1L379.3 150.2L382.6 144.3L385.8 138.6L389.1 132.9L392.3 127.4L395.5 121.9L398.8 116.5L402 111.2L405.2 106L408.5 100.8L411.7 95.7L415 90.7L418.2 85.7L421.4 80.8L424.7 76L427.9 71.2L431.2 66.5L434.4 61.8L437.6 57.2L440.9 52.6L444.1 48.1L447.3 43.7L450.6 39.2L452.7 36.3"/>
  <path class="s1" d="M286 298.9L289.2 283.5L292.5 269.2L295.7 255.7L298.9 243L302.2 230.9L305.4 219.4L308.6 208.5L311.9 198L315.1 187.9L318.4 178.3L321.6 168.9L324.8 159.9L328.1 151.2L331.3 142.8L334.6 134.6L337.8 126.7L341 119L344.3 111.4L347.5 104.1L350.7 97L354 90L357.2 83.2L360.5 76.5L363.7 70L366.9 63.6L370.2 57.3L373.4 51.2L376.6 45.1L379.9 39.2L381.5 36.3"/>
  <path class="s1" d="M268.4 299.3L271.7 273.9L274.9 251.4L278.2 231.1L281.4 212.6L284.6 195.6L287.9 179.8L291.1 165.1L294.3 151.2L297.6 138.2L300.8 125.9L304.1 114.2L307.3 103L310.5 92.3L313.8 82.1L317 72.2L320.2 62.8L323.5 53.6L326.7 44.8L330 36.3"/>
  <path class="s1" d="M70.1 256L72.4 257.2L74.8 258.5L77.1 259.7L79.5 261L81.8 262.3L84.2 263.7L86.5 265.1L88.8 266.5L91.2 268L93.5 269.5L95.9 271.1L98.2 272.7L100.6 274.3L102.9 276L105.3 277.7L107.6 279.5L110 281.3L112.3 283.2L114.6 285.2L117 287.2L119.3 289.2L121.7 291.3L124 293.5L126.4 295.8L128.7 298.1L130.5 299.9"/>
  <path class="s1" d="M70.1 168L72.4 169.2L74.8 170.5L77.1 171.7L79.5 173L81.8 174.3L84.2 175.7L86.5 177.1L88.8 178.5L91.2 180L93.5 181.5L95.9 183.1L98.2 184.7L100.6 186.3L102.9 188L105.3 189.7L107.6 191.5L110 193.3L112.3 195.2L114.6 197.2L117 199.2L119.3 201.2L121.7 203.3L124 205.5L126.4 207.8L128.7 210.1L131.1 212.5L133.4 214.9L135.7 217.4L138.1 220.1L140.4 222.7L142.8 225.5L145.1 228.4L147.5 231.4L149.8 234.4L152.2 237.6L154.5 240.9L156.8 244.3L159.2 247.8L161.5 251.4L163.9 255.2L166.2 259.2L168.6 263.2L170.9 267.5L173.3 271.9L175.6 276.5L178 281.3L180.3 286.3L182.6 291.5L185 297L186.2 299.8"/>
  <path class="s1" d="M70.1 80L72.4 81.2L74.8 82.5L77.1 83.7L79.5 85L81.8 86.3L84.2 87.7L86.5 89.1L88.8 90.5L91.2 92L93.5 93.5L95.9 95.1L98.2 96.7L100.6 98.3L102.9 100L105.3 101.7L107.6 103.5L110 105.3L112.3 107.2L114.6 109.2L117 111.2L119.3 113.2L121.7 115.3L124 117.5L126.4 119.8L128.7 122.1L131.1 124.5L133.4 126.9L135.7 129.4L138.1 132.1L140.4 134.7L142.8 137.5L145.1 140.4L147.5 143.4L149.8 146.4L152.2 149.6L154.5 152.9L156.8 156.3L159.2 159.8L161.5 163.4L163.9 167.2L166.2 171.2L168.6 175.2L170.9 179.5L173.3 183.9L175.6 188.5L178 193.3L180.3 198.3L182.6 203.5L185 209L187.3 214.7L189.7 220.7L192 227L194.4 233.7L196.7 240.7L199.1 248.1L201.4 255.9L203.7 264.2L206.1 273.1L208.4 282.6L210.8 292.8L212.3 300"/>
  <path class="s1" d="M130.7 36.1L133 38.5L135.4 41L137.7 43.6L140 46.3L142.4 49.1L144.7 51.9L147.1 54.9L149.4 57.9L151.8 61.1L154.1 64.3L156.5 67.7L158.8 71.2L161.1 74.8L163.5 78.6L165.8 82.5L168.2 86.5L170.5 90.8L172.9 95.1L175.2 99.7L177.6 104.5L179.9 109.4L182.3 114.6L184.6 120L186.9 125.7L189.3 131.7L191.6 137.9L194 144.5L196.3 151.5L198.7 158.8L201 166.6L203.4 174.8L205.7 183.6L208 193L210.4 203L212.7 213.9L215.1 225.5L217.4 238.3L219.8 252.2L222.1 267.5L224.5 284.5L226.2 298.6"/>
  <path class="s1" d="M186.4 36.3L188.7 42.2L191 48.3L193.4 54.8L195.7 61.7L198.1 68.9L200.4 76.6L202.8 84.7L205.1 93.4L207.5 102.6L209.8 112.5L212.2 123.1L214.5 134.5L216.8 147L219.2 160.6L221.5 175.5L223.9 192L226.2 210.6L228.6 231.6L230.9 255.9L233.3 284.4L234.2 298"/>
  <path class="s1" d="M212.5 36.9L214.9 48.5L217.2 61.2L219.6 74.9L221.9 90.1L224.3 107L226.6 125.9L229 147.4L231.3 172.3L233.6 201.7L236 237.6L238.3 283.4L238.9 297.1"/>
  <path class="sa" d="M246 300L246 36"/>
  <path class="hot" d="M527.6 194.4L452.8 157L560.8 157Z"/>
  <path class="hot" d="M351.6 194.4L276.8 157L368.9 157Z"/>
  <path class="hot" d="M246 194.4L171.2 157L246 157Z"/>
  <path class="hot" d="M158 194.4L83.2 157L133.1 157Z"/>
  <path class="s2" d="M496.4 300L492.2 295.8L487.9 291.7L483.6 287.5L479.3 283.4L474.9 279.2L470.6 275.1L466.2 270.9L461.8 266.7L457.3 262.5L452.9 258.3L448.4 254.1L443.9 249.9L439.3 245.7L434.8 241.4L430.2 237.2L425.5 232.9L420.9 228.7L416.2 224.4L411.5 220.1L406.7 215.8L401.9 211.5L397.1 207.2L392.3 202.8L387.4 198.5L382.4 194.1L377.5 189.8L372.4 185.4L367.4 181L362.3 176.6L357.1 172.2L352 167.7L346.7 163.3L341.4 158.8L336.1 154.3L330.7 149.8L325.2 145.2L319.7 140.7L314.2 136.1L308.5 131.5L302.8 126.9L297.1 122.3L291.2 117.6L285.3 112.9L279.3 108.1L273.2 103.4L267 98.6L260.7 93.8L254.3 88.9L247.8 84L241.2 79L234.4 74L227.5 68.9L220.5 63.8L213.3 58.6L205.8 53.4L198.2 48L190.4 42.6L182.3 37.1"/>
  <path class="axis" d="M70 300H650M70 300L76 288L64 276L76 264L64 252L76 240L64 228L76 216L64 204L76 192L64 180L76 168L64 156L76 144L64 132L76 120L64 108L76 96L64 84L76 72L64 60L76 48L64 36"/>
  <text class="t2" x="70" y="318" text-anchor="middle">0</text>
  <text class="t2" x="158" y="318" text-anchor="middle">1M</text>
  <text class="t2" x="246" y="318" text-anchor="middle">2M</text>
  <text class="t2" x="334" y="318" text-anchor="middle">3M</text>
  <text class="t2" x="422" y="318" text-anchor="middle">4M</text>
  <text class="t2" x="510" y="318" text-anchor="middle">5M</text>
  <text class="t2" x="598" y="318" text-anchor="middle">6M</text>
  <text x="360" y="340" text-anchor="middle">radius r</text>
  <text class="th" x="246" y="26" text-anchor="middle">horizon r = 2M</text>
  <text class="t2" x="8" y="26">singularity</text>
  <text class="t2" x="655" y="300"></text>
  <path class="edge" d="M36 200V120" marker-end="url(#ef-a)"/>
  <text class="t2" x="26" y="166" text-anchor="middle" transform="rotate(-90 26 166)">time v − r</text>
  <defs><marker id="ef-a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
</svg>
<figcaption>Radial light rays in ingoing Eddington–Finkelstein coordinates, computed from the metric. Ingoing rays (green) are straight. Outgoing rays (blue) peel away from the horizon: outside they climb slowly to infinity, inside even the "outgoing" ray moves to smaller $r$. The shaded cones show every direction a signal can take. At $r = 2M$ the outer edge of the cone is vertical, so light aimed outward stays put. The orange curve is a body falling from rest at infinity; nothing special happens to it at the horizon.</figcaption>
</figure>

### Orbits, the photon sphere and the ISCO

Geodesics in Schwarzschild conserve energy $E = (1 - 2M/r)\,dt/d\tau$ and angular momentum $L = r^2\,d\phi/d\tau$ per unit mass. Radial motion then reduces to a one-dimensional problem,

$$\left(\frac{dr}{d\tau}\right)^2 = E^2 - V_{\text{eff}}(r), \qquad V_{\text{eff}}(r) = \left(1 - \frac{2M}{r}\right)\left(\epsilon + \frac{L^2}{r^2}\right),$$

with $\epsilon = 1$ for massive particles and $\epsilon = 0$ for light. The orbit is a ball rolling in the landscape $V_{\text{eff}}$: it turns back where $E^2 = V_{\text{eff}}$. Multiplying out for a massive particle,

$$V_{\text{eff}} = 1 - \frac{2M}{r} + \frac{L^2}{r^2} - \frac{2ML^2}{r^3} .$$

The first three terms are Newtonian gravity plus the centrifugal barrier. The last is new. It is negligible far away, where its only effect is a slow rotation of the ellipse by $6\pi M^2/L^2$ per orbit (43 arcseconds per century for Mercury). Close in it wins, so the centrifugal barrier has a finite height, and a particle with enough energy goes over the top and falls in. In Newtonian gravity nothing with $L \ne 0$ ever reaches a point mass.

{% include lab.html id="schwarzschild-orbits" title="Orbits around a black hole" caption="Left: the effective potential, with the energy of the orbit as a horizontal line. Drag there to choose where the particle is released with no radial velocity. Right: the resulting orbit; the black disk is the horizon and the dotted circle is the innermost stable orbit. Compare the Newtonian ellipse, which closes. Then try Zoom-whirl, where the energy is just below the top of the barrier, and move the release radius up a little more until the particle goes over. Below $L = \sqrt{12}\,M \approx 3.46M$ the barrier is gone and everything plunges." %}

Two radii stand out:

- **Photon sphere**, $r = 3M$: the unstable circular orbit of light. Photons with impact parameter $b < b_c = 3\sqrt{3}\,M$ are captured, so a black hole backlit by a luminous source casts a **shadow** of angular radius $3\sqrt{3}\,M/D$, about $2.6$ times larger than $2M/D$.
- **Innermost stable circular orbit (ISCO)**, $r = 6M$. Circular orbits sit at $V_{\text{eff}}' = 0$, or $L^2 = Mr^2/(r - 3M)$. This has a minimum of $L^2 = 12M^2$ at $r = 6M$, where the stable and unstable branches merge. Circular orbits exist down to $r = 3M$ but are unstable inside $6M$. The ISCO sets the inner edge of a thin accretion disk and hence the **radiative efficiency** $\eta = 1 - E_{\text{ISCO}} = 1 - \sqrt{8/9} \approx 5.7\%$, the fraction of rest-mass energy radiated by gas spiralling in to it. Hydrogen fusion releases $0.7\%$.

Rotation shifts these radii substantially (see [Kerr orbits](#kerr-orbits-and-radiative-efficiency) below).

{% include lab.html id="light-bending" title="Light bending around a black hole" caption="Parallel rays arrive from the left and follow null geodesics of the Schwarzschild metric. Drag the hole or change its mass. Rays with impact parameter below $\sqrt{27}\,M$ cross the horizon; rays just outside it can circle the photon sphere before escaping." %}

### Kruskal–Szekeres coordinates {#eddingtonfinkelstein-and-kruskalszekeres-coordinates}

**Kruskal–Szekeres coordinates** $(T, X)$ cover the entire **maximal analytic extension**. In the exterior region ($r > 2M$):

$$T = \sqrt{\frac{r}{2M}-1}\; e^{r/4M}\sinh\frac{t}{4M}, \qquad X = \sqrt{\frac{r}{2M}-1}\; e^{r/4M}\cosh\frac{t}{4M},$$

$$ds^2 = \frac{32M^3}{r}\,e^{-r/2M}\left(-dT^2 + dX^2\right) + r^2\,d\Omega^2, \qquad X^2 - T^2 = \left(\frac{r}{2M} - 1\right)e^{r/2M}.$$

Radial light rays travel at $45^\circ$, the horizon is the pair of null lines $X = \pm T$, and the singularity $r = 0$ is the hyperbola $T^2 - X^2 = 1$. The extension has four regions: our exterior (I), the black-hole interior (II), a time-reversed **white hole** (IV), and a second exterior (III) joined to ours through the **Einstein–Rosen bridge**, a non-traversable wormhole. Regions III and IV belong only to an *eternal* black hole; a hole formed by collapse has only regions I and II (see [Penrose diagrams](#penrose-diagrams)).

### Formation and the singularity theorems

Oppenheimer and Snyder (1939) showed that a homogeneous pressureless ball collapses through its horizon to $r = 0$ in finite proper time. Whether this depended on the idealized symmetry was settled by **Penrose's singularity theorem** (1965): if spacetime contains a **trapped surface** (a closed 2-surface from which both ingoing and outgoing light converge), the null energy condition holds, and space has a non-compact Cauchy surface, then spacetime is **null-geodesically incomplete**: some light ray ends after finite affine parameter. Hawking and Penrose extended the argument in 1970. The theorems predict *that* singularities form, not what they are like; this work earned Penrose half of the 2020 Nobel Prize in Physics.

### The central singularity

At $r = 0$ the Kretschmann scalar diverges: this is a genuine curvature singularity where tidal forces become infinite and classical general relativity stops making predictions. Inside the horizon $g_{tt}$ and $g_{rr}$ change sign, so $r$ is a *time* coordinate: decreasing $r$ is as unavoidable as the passage of time, and the singularity is a moment in every interior observer's future, not a place that can be avoided.

**Worked example: time to the singularity.** For radial free fall from rest at infinity ($E = 1$), $dr/d\tau = -\sqrt{2M/r}$, so the proper time from horizon to singularity is

$$\Delta\tau = \int_0^{2M}\sqrt{\frac{r}{2M}}\,dr = \frac{4M}{3} = \frac{4GM}{3c^3}.$$

The longest possible proper time inside is $\pi M$, achieved by falling freely from rest *at* the horizon; firing rockets in any direction only shortens it. In SI units $\pi GM/c^3 \approx 1.5\times10^{-4}\ \text{s}$ for $M = 10\,M_\odot$ and about $66\ \text{s}$ for Sagittarius A* ($4.3\times10^6\,M_\odot$).

## The Reissner–Nordström Solution

Adding electric charge gives the **Reissner–Nordström** (RN) solution, the unique static, spherically symmetric solution of the Einstein–Maxwell equations:

$$ds^2 = -f(r)\,dt^2 + f(r)^{-1}dr^2 + r^2\,d\Omega^2, \qquad f(r) = 1-\frac{2M}{r}+\frac{Q^2}{r^2},$$

with potential $A_\mu\,dx^\mu = -(Q/r)\,dt$. The roots of $f(r) = 0$ are

$$r_\pm = M \pm \sqrt{M^2 - Q^2}.$$

- **Outer (event) horizon** $r_+$: the surface of no return.
- **Inner (Cauchy) horizon** $r_-$: beyond it the future is no longer determined by initial data, because the singularity is **timelike** and can inject arbitrary information. Radiation falling in behind an observer is infinitely blueshifted at $r_-$, driving **mass inflation** (Poisson–Israel, 1990); the smooth RN interior is not expected to survive in realistic collapse. Whether the resulting singularity is strong enough to enforce *strong cosmic censorship* is still debated, and the answer is known to depend on the matter content and on a positive cosmological constant.

| Regime | Condition | Structure |
|--------|-----------|-----------|
| Sub-extremal | $\lvert Q\rvert < M$ | Two horizons $r_- < r_+$; timelike singularity at $r=0$ |
| Extremal | $\lvert Q\rvert = M$ | One degenerate horizon at $r = M$; zero surface gravity and temperature |
| Super-extremal | $\lvert Q\rvert > M$ | No horizon: a **naked singularity** |

**Cosmic censorship.** Penrose's *weak* cosmic censorship conjecture asserts that generic gravitational collapse of reasonable matter never produces a singularity visible from infinity. It is unproven; fine-tuned counterexamples exist (critical collapse at the threshold of black-hole formation), but attempts to push a black hole *past* extremality by throwing in charged or spinning particles fail once self-force and back-reaction are included. Reaching extremality exactly is a different question, and there the old expectation turned out to be wrong; see [the third law](#the-four-laws) below.

## The Kerr Solution

Roy Kerr found the rotating vacuum solution in 1963. In **Boyer–Lindquist coordinates**,

$$ds^2 = -\left(1-\frac{2Mr}{\rho^2}\right)dt^2 - \frac{4Mar\sin^2\theta}{\rho^2}\,dt\,d\phi + \frac{\rho^2}{\Delta}\,dr^2 + \rho^2\,d\theta^2 + \left(r^2+a^2+\frac{2Ma^2r\sin^2\theta}{\rho^2}\right)\sin^2\theta\,d\phi^2,$$

$$\rho^2 = r^2 + a^2\cos^2\theta, \qquad \Delta = r^2 - 2Mr + a^2, \qquad a = \frac{J}{M}.$$

The off-diagonal $dt\,d\phi$ term encodes **frame dragging**: zero-angular-momentum observers rotate with angular velocity $\omega = -g_{t\phi}/g_{\phi\phi}$ relative to infinity. Setting $a = 0$ recovers Schwarzschild; setting $M = 0$ gives flat space in oblate spheroidal coordinates. Unlike Schwarzschild, Kerr is **not** the unique exterior of a rotating star (real stars carry other multipole moments), but it is the unique end state of collapse (see [No-hair theorem](#the-no-hair-theorem)).

### Horizons and the ergosphere

The horizons are the roots of $\Delta = 0$,

$$r_\pm = M \pm \sqrt{M^2 - a^2},$$

which exist only for $a \le M$ (the **Kerr bound**, $J \le M^2$ in geometric units or $J \le GM^2/c$ in SI). The **static limit** or ergosurface is where $g_{tt} = 0$:

$$r_{\text{E}}(\theta) = M + \sqrt{M^2 - a^2\cos^2\theta}.$$

It touches the horizon at the poles and bulges out to $r = 2M$ at the equator. The region between it and $r_+$ is the **ergosphere**. There $\partial_t$ is spacelike, so *no observer can remain at rest* relative to distant stars (every worldline must co-rotate), yet escape to infinity is still possible, because the event horizon has not been crossed.

<figure class="fig">
<svg viewBox="0 0 720 340" role="img" aria-label="Meridional cross-section of a Kerr black hole with a = 0.9M showing the ergosphere, outer and inner horizons, and ring singularity">
  <path class="w1" d="M230 43.6L235.9 43.6L241.7 43.5L247.6 43.4L253.6 43.3L259.6 43.1L265.7 43L271.8 43L278 43L284.2 43.2L290.5 43.5L296.9 44L303.3 44.7L309.7 45.7L316.1 46.9L322.5 48.3L328.8 50L335.2 52L341.4 54.3L347.6 56.9L353.6 59.8L359.6 63L365.3 66.5L371 70.3L376.4 74.4L381.6 78.8L386.6 83.4L391.3 88.4L395.7 93.6L399.9 99L403.8 104.7L407.3 110.6L410.5 116.7L413.4 123L415.9 129.4L418.1 135.9L419.8 142.6L421.2 149.4L422.2 156.2L422.8 163.1L423 170L422.8 176.9L422.2 183.8L421.2 190.6L419.8 197.4L418.1 204.1L415.9 210.6L413.4 217L410.5 223.3L407.3 229.4L403.8 235.3L399.9 241L395.7 246.4L391.3 251.6L386.6 256.6L381.6 261.2L376.4 265.6L371 269.7L365.3 273.5L359.6 277L353.6 280.2L347.6 283.1L341.4 285.7L335.2 288L328.8 290L322.5 291.7L316.1 293.1L309.7 294.3L303.3 295.3L296.9 296L290.5 296.5L284.2 296.8L278 297L271.8 297L265.7 297L259.6 296.9L253.6 296.7L247.6 296.6L241.7 296.5L235.9 296.4L230 296.4L224.1 296.4L218.3 296.5L212.4 296.6L206.4 296.7L200.4 296.9L194.3 297L188.2 297L182 297L175.8 296.8L169.5 296.5L163.1 296L156.7 295.3L150.3 294.3L143.9 293.1L137.5 291.7L131.2 290L124.8 288L118.6 285.7L112.4 283.1L106.4 280.2L100.4 277L94.7 273.5L89 269.7L83.6 265.6L78.4 261.2L73.4 256.6L68.7 251.6L64.3 246.4L60.1 241L56.2 235.3L52.7 229.4L49.5 223.3L46.6 217L44.1 210.6L41.9 204.1L40.2 197.4L38.8 190.6L37.8 183.8L37.2 176.9L37 170L37.2 163.1L37.8 156.2L38.8 149.4L40.2 142.6L41.9 135.9L44.1 129.4L46.6 123L49.5 116.7L52.7 110.6L56.2 104.7L60.1 99L64.3 93.6L68.7 88.4L73.4 83.4L78.4 78.8L83.6 74.4L89 70.3L94.7 66.5L100.4 63L106.4 59.8L112.4 56.9L118.6 54.3L124.8 52L131.2 50L137.5 48.3L143.9 46.9L150.3 45.7L156.7 44.7L163.1 44L169.5 43.5L175.8 43.2L182 43L188.2 43L194.3 43L200.4 43.1L206.4 43.3L212.4 43.4L218.3 43.5L224.1 43.6L230 43.6Z"/>
  <ellipse class="w2" cx="230" cy="170" rx="149.1" ry="126.4"/>
  <ellipse class="w4" cx="230" cy="170" rx="93.5" ry="49.6"/>
  <path class="edge dash" d="M230 18L230 322"/>
  <text class="t2" x="238" y="26">spin axis</text>
  <path class="edge dash" d="M150.8 170L309.2 170"/>
  <circle class="f8" cx="150.8" cy="170" r="5"/>
  <circle class="f8" cx="309.2" cy="170" r="5"/>
  <path class="edge" d="M383.9 80.9L452 56"/>
  <text class="th" x="458" y="60">static limit</text>
  <text class="t2" x="458" y="77">g_tt = 0, reaches 2M at the equator</text>
  <text class="t2" x="458" y="97">ergosphere: from here to the horizon</text>
  <path class="edge" d="M375.5 142.3L452 138"/>
  <text class="th" x="458" y="142">event horizon</text>
  <text class="t2" x="458" y="159">r₊ = 1.44M</text>
  <path class="edge" d="M318.5 186L452 210"/>
  <text class="th" x="458" y="214">inner (Cauchy) horizon</text>
  <text class="t2" x="458" y="231">r₋ = 0.56M</text>
  <path class="edge" d="M313.2 174L452 280"/>
  <text class="th" x="458" y="284">ring singularity</text>
  <text class="t2" x="458" y="301">radius a, seen edge-on</text>
</svg>
<figcaption>Cross-section through the spin axis of a Kerr black hole with $a = 0.9M$, in Kerr–Schild-like coordinates where surfaces of constant $r$ are oblate spheroids. The static limit touches the horizon only at the poles.</figcaption>
</figure>

### The Penrose process and superradiance

Because the Killing vector $\xi_{(t)} = \partial_t$ is spacelike in the ergosphere, a particle there can have **negative conserved energy** $E = -\xi_{(t)}\cdot p < 0$ as measured from infinity. In the **Penrose process** (1969) a particle entering the ergosphere splits in two; one fragment falls through the horizon on a negative-energy orbit and the other escapes with *more* energy than the original. The difference comes from the hole's rotational energy, and the hole spins down.

The wave analogue is **superradiance**: a mode $e^{-i\omega t + im\phi}$ scattering off the hole is amplified when

$$0 < \omega < m\,\Omega_H, \qquad \Omega_H = \frac{a}{r_+^2 + a^2},$$

where $\Omega_H$ is the angular velocity of the horizon. If a massive bosonic field has a Compton wavelength comparable to the hole's size, superradiant modes can be trapped and grow exponentially into a **boson cloud**, spinning the hole down. The observed spins of stellar and supermassive black holes are therefore used to exclude ranges of ultralight axion-like particle masses.

### Irreducible mass

Energy extraction cannot reduce the horizon area (see the [area theorem](#the-four-laws)). Christodoulou (1970) showed that this leaves an **irreducible mass**

$$M_{\text{irr}}^2 = \frac{A}{16\pi} = \frac{1}{2}\left(M^2 + \sqrt{M^4 - J^2}\right), \qquad M^2 = M_{\text{irr}}^2 + \frac{J^2}{4M_{\text{irr}}^2}.$$

For a maximally rotating hole ($J = M^2$), $M_{\text{irr}} = M/\sqrt{2}$, so up to $1 - 1/\sqrt{2} \approx 29\%$ of the mass-energy is extractable rotational energy. **Worked example.** A hole of $10\,M_\odot$ with $a = 0.9M$ has $M_{\text{irr}}^2 = \tfrac{1}{2}M^2(1 + \sqrt{1 - 0.81}) = 0.718\,M^2$, so $M_{\text{irr}} = 8.47\,M_\odot$. The remaining $1.53\,M_\odot$, about $2.7\times10^{47}\ \text{J}$, is rotational. That is over a thousand times what the Sun radiates in its lifetime. Magnetic fields are thought to tap this store in nature: in the **Blandford–Znajek mechanism** (1977) field lines threading the horizon are wound up by frame dragging. It is the leading explanation for the [relativistic jets](../astrophysics/compact-objects.html#jets) of active galaxies.

### Kerr orbits and radiative efficiency

Rotation pulls prograde orbits inward and pushes retrograde orbits outward:

<figure class="fig">
<svg viewBox="0 0 720 344" role="img" aria-label="Left: radii of the ISCO, photon orbit and horizon against spin from retrograde to prograde. Right: accretion efficiency rising from 5.7 percent at zero spin to 42 percent at maximal spin">
  <path class="axis" d="M60 280L380 280"/>
  <text class="t2" x="52" y="284" text-anchor="end">0</text>
  <path class="grid" d="M60 230L380 230"/>
  <text class="t2" x="52" y="234" text-anchor="end">2</text>
  <path class="grid" d="M60 180L380 180"/>
  <text class="t2" x="52" y="184" text-anchor="end">4</text>
  <path class="grid" d="M60 130L380 130"/>
  <text class="t2" x="52" y="134" text-anchor="end">6</text>
  <path class="grid" d="M60 80L380 80"/>
  <text class="t2" x="52" y="84" text-anchor="end">8</text>
  <path class="grid" d="M60 280L60 48"/>
  <text class="t2" x="60" y="298" text-anchor="middle">-1</text>
  <path class="grid" d="M140 280L140 48"/>
  <text class="t2" x="140" y="298" text-anchor="middle">-0.5</text>
  <path class="grid" d="M220 280L220 48"/>
  <text class="t2" x="220" y="298" text-anchor="middle">0</text>
  <path class="grid" d="M300 280L300 48"/>
  <text class="t2" x="300" y="298" text-anchor="middle">0.5</text>
  <path class="grid" d="M380 280L380 48"/>
  <text class="t2" x="380" y="298" text-anchor="middle">1</text>
  <path class="w8" d="M60 280L60 255L63.2 250L66.4 248L69.6 246.5L72.8 245.2L76 244.1L79.2 243.1L82.4 242.2L85.6 241.4L88.8 240.7L92 240L95.2 239.4L98.4 238.8L101.6 238.2L104.8 237.7L108 237.1L111.2 236.7L114.4 236.2L117.6 235.8L120.8 235.4L124 235L127.2 234.6L130.4 234.3L133.6 234L136.8 233.6L140 233.3L143.2 233.1L146.4 232.8L149.6 232.6L152.8 232.3L156 232.1L159.2 231.9L162.4 231.7L165.6 231.5L168.8 231.3L172 231.2L175.2 231L178.4 230.9L181.6 230.7L184.8 230.6L188 230.5L191.2 230.4L194.4 230.3L197.6 230.2L200.8 230.2L204 230.1L207.2 230.1L210.4 230L213.6 230L216.8 230L220 230L223.2 230L226.4 230L229.6 230L232.8 230.1L236 230.1L239.2 230.2L242.4 230.2L245.6 230.3L248.8 230.4L252 230.5L255.2 230.6L258.4 230.7L261.6 230.9L264.8 231L268 231.2L271.2 231.3L274.4 231.5L277.6 231.7L280.8 231.9L284 232.1L287.2 232.3L290.4 232.6L293.6 232.8L296.8 233.1L300 233.3L303.2 233.6L306.4 234L309.6 234.3L312.8 234.6L316 235L319.2 235.4L322.4 235.8L325.6 236.2L328.8 236.7L332 237.1L335.2 237.7L338.4 238.2L341.6 238.8L344.8 239.4L348 240L351.2 240.7L354.4 241.4L357.6 242.2L360.8 243.1L364 244.1L367.2 245.2L370.4 246.5L373.6 248L376.8 250L377.6 250.7L378.4 251.5L379.2 252.5L379.7 253.4L379.9 254.2L380 255L380 280Z"/>
  <path class="s1" d="M60 55L63.2 56.4L66.4 57.8L69.6 59.2L72.8 60.6L76 62.1L79.2 63.5L82.4 64.9L85.6 66.3L88.8 67.8L92 69.2L95.2 70.6L98.4 72.1L101.6 73.5L104.8 75L108 76.4L111.2 77.9L114.4 79.3L117.6 80.8L120.8 82.3L124 83.7L127.2 85.2L130.4 86.7L133.6 88.2L136.8 89.6L140 91.1L143.2 92.6L146.4 94.1L149.6 95.6L152.8 97.1L156 98.6L159.2 100.2L162.4 101.7L165.6 103.2L168.8 104.7L172 106.3L175.2 107.8L178.4 109.4L181.6 110.9L184.8 112.5L188 114L191.2 115.6L194.4 117.2L197.6 118.7L200.8 120.3L204 121.9L207.2 123.5L210.4 125.1L213.6 126.7L216.8 128.4L220 130L223.2 131.6L226.4 133.3L229.6 134.9L232.8 136.6L236 138.3L239.2 139.9L242.4 141.6L245.6 143.3L248.8 145L252 146.8L255.2 148.5L258.4 150.2L261.6 152L264.8 153.8L268 155.5L271.2 157.3L274.4 159.1L277.6 161L280.8 162.8L284 164.6L287.2 166.5L290.4 168.4L293.6 170.3L296.8 172.2L300 174.2L303.2 176.1L306.4 178.1L309.6 180.2L312.8 182.2L316 184.3L319.2 186.4L322.4 188.5L325.6 190.7L328.8 192.9L332 195.2L335.2 197.5L338.4 199.8L341.6 202.3L344.8 204.8L348 207.3L351.2 210L354.4 212.8L357.6 215.7L360.8 218.7L364 222L367.2 225.5L370.4 229.4L373.6 233.9L376.8 239.6L377.6 241.5L378.4 243.6L379.2 246.5L379.7 249.1L379.9 251.5L380 255"/>
  <path class="s2" d="M60 180L63.2 180.4L66.4 180.9L69.6 181.3L72.8 181.8L76 182.2L79.2 182.7L82.4 183.2L85.6 183.6L88.8 184.1L92 184.5L95.2 185L98.4 185.5L101.6 185.9L104.8 186.4L108 186.9L111.2 187.3L114.4 187.8L117.6 188.3L120.8 188.8L124 189.3L127.2 189.7L130.4 190.2L133.6 190.7L136.8 191.2L140 191.7L143.2 192.2L146.4 192.7L149.6 193.2L152.8 193.7L156 194.2L159.2 194.7L162.4 195.2L165.6 195.7L168.8 196.3L172 196.8L175.2 197.3L178.4 197.8L181.6 198.4L184.8 198.9L188 199.4L191.2 200L194.4 200.5L197.6 201.1L200.8 201.6L204 202.2L207.2 202.7L210.4 203.3L213.6 203.9L216.8 204.4L220 205L223.2 205.6L226.4 206.2L229.6 206.8L232.8 207.3L236 207.9L239.2 208.5L242.4 209.2L245.6 209.8L248.8 210.4L252 211L255.2 211.7L258.4 212.3L261.6 212.9L264.8 213.6L268 214.2L271.2 214.9L274.4 215.6L277.6 216.3L280.8 217L284 217.7L287.2 218.4L290.4 219.1L293.6 219.8L296.8 220.6L300 221.3L303.2 222.1L306.4 222.9L309.6 223.7L312.8 224.5L316 225.3L319.2 226.1L322.4 227L325.6 227.8L328.8 228.7L332 229.7L335.2 230.6L338.4 231.6L341.6 232.6L344.8 233.6L348 234.7L351.2 235.9L354.4 237L357.6 238.3L360.8 239.6L364 241.1L367.2 242.6L370.4 244.4L373.6 246.4L376.8 249L377.6 249.8L378.4 250.8L379.2 252.1L379.7 253.2L379.9 254.1L380 255"/>
  <path class="s8" d="M60 255L63.2 250L66.4 248L69.6 246.5L72.8 245.2L76 244.1L79.2 243.1L82.4 242.2L85.6 241.4L88.8 240.7L92 240L95.2 239.4L98.4 238.8L101.6 238.2L104.8 237.7L108 237.1L111.2 236.7L114.4 236.2L117.6 235.8L120.8 235.4L124 235L127.2 234.6L130.4 234.3L133.6 234L136.8 233.6L140 233.3L143.2 233.1L146.4 232.8L149.6 232.6L152.8 232.3L156 232.1L159.2 231.9L162.4 231.7L165.6 231.5L168.8 231.3L172 231.2L175.2 231L178.4 230.9L181.6 230.7L184.8 230.6L188 230.5L191.2 230.4L194.4 230.3L197.6 230.2L200.8 230.2L204 230.1L207.2 230.1L210.4 230L213.6 230L216.8 230L220 230L223.2 230L226.4 230L229.6 230L232.8 230.1L236 230.1L239.2 230.2L242.4 230.2L245.6 230.3L248.8 230.4L252 230.5L255.2 230.6L258.4 230.7L261.6 230.9L264.8 231L268 231.2L271.2 231.3L274.4 231.5L277.6 231.7L280.8 231.9L284 232.1L287.2 232.3L290.4 232.6L293.6 232.8L296.8 233.1L300 233.3L303.2 233.6L306.4 234L309.6 234.3L312.8 234.6L316 235L319.2 235.4L322.4 235.8L325.6 236.2L328.8 236.7L332 237.1L335.2 237.7L338.4 238.2L341.6 238.8L344.8 239.4L348 240L351.2 240.7L354.4 241.4L357.6 242.2L360.8 243.1L364 244.1L367.2 245.2L370.4 246.5L373.6 248L376.8 250L377.6 250.7L378.4 251.5L379.2 252.5L379.7 253.4L379.9 254.2L380 255"/>
  <text x="168.8" y="86.3">ISCO</text>
  <text x="71.2" y="173.8">photon orbit</text>
  <text class="t2" x="220" y="260" text-anchor="middle">inside the horizon</text>
  <text class="th" x="60" y="30">radius (units of M)</text>
  <text class="t2" x="140" y="318" text-anchor="middle">retrograde</text>
  <text class="t2" x="300" y="318" text-anchor="middle">prograde</text>
  <text x="220" y="334" text-anchor="middle">spin a/M</text>
  <path class="axis" d="M460 280L690 280"/>
  <text class="t2" x="452" y="284" text-anchor="end">0%</text>
  <path class="grid" d="M460 228L690 228"/>
  <text class="t2" x="452" y="232" text-anchor="end">10%</text>
  <path class="grid" d="M460 176L690 176"/>
  <text class="t2" x="452" y="180" text-anchor="end">20%</text>
  <path class="grid" d="M460 124L690 124"/>
  <text class="t2" x="452" y="128" text-anchor="end">30%</text>
  <path class="grid" d="M460 72L690 72"/>
  <text class="t2" x="452" y="76" text-anchor="end">40%</text>
  <text class="t2" x="460" y="298" text-anchor="middle">0</text>
  <text class="t2" x="517.5" y="298" text-anchor="middle">0.25</text>
  <text class="t2" x="575" y="298" text-anchor="middle">0.5</text>
  <text class="t2" x="632.5" y="298" text-anchor="middle">0.75</text>
  <text class="t2" x="690" y="298" text-anchor="middle">1</text>
  <path class="sa" d="M460 250.3L460 250.3L464.6 249.9L469.2 249.6L473.8 249.2L478.4 248.8L483 248.5L487.6 248.1L492.2 247.7L496.8 247.3L501.4 246.8L506 246.4L510.6 245.9L515.2 245.5L519.8 245L524.4 244.5L529 243.9L533.6 243.4L538.2 242.8L542.8 242.2L547.4 241.6L552 241L556.6 240.3L561.2 239.6L565.8 238.9L570.4 238.1L575 237.3L579.6 236.5L584.2 235.6L588.8 234.6L593.4 233.6L598 232.6L602.6 231.4L607.2 230.3L611.8 229L616.4 227.6L621 226.1L625.6 224.5L630.2 222.8L634.8 220.9L639.4 218.8L644 216.5L648.6 213.9L653.2 211L657.8 207.6L662.4 203.7L667 199L671.6 193.2L676.2 185.8L680.8 175.4L685.4 158.4L686.5 151.7L687.7 142.7L688.9 128.7L689.5 113.1L689.9 95.1L690 60.2"/>
  <path class="s3 dash" d="M460 276.4L690 276.4"/>
  <text class="t2" x="466" y="270.4">hydrogen fusion 0.7%</text>
  <circle class="fa" cx="689.5" cy="113.1" r="4.5"/>
  <text class="t2" x="681.5" y="111.1" text-anchor="end">a = 0.998: 32%</text>
  <text class="th" x="460" y="30">rest mass radiated before the ISCO</text>
  <text x="575" y="334" text-anchor="middle">spin a/M (prograde disk)</text>
</svg>
<figcaption>Equatorial orbits of the Kerr metric (Bardeen, Press and Teukolsky 1972). Left: at $a = 0$ the three radii are $6M$, $3M$ and $2M$; prograde orbits shrink with spin and retrograde orbits grow. Right: the binding energy at the ISCO sets how much rest mass a thin disk can radiate. Most of the gain comes in the last few percent of spin.</figcaption>
</figure>

| Spin | Horizon $r_+$ | Prograde photon orbit | Prograde ISCO | Efficiency $\eta$ | Retrograde ISCO |
|------|---------------|-----------------------|---------------|-------------------|-----------------|
| $a = 0$ | $2M$ | $3M$ | $6M$ | $5.7\%$ | $6M$ |
| $a = M$ | $M$ | $M$ | $M$ | $1 - 1/\sqrt{3} \approx 42\%$ | $9M$ ($\eta \approx 3.8\%$) |

(For $a \to M$ the Boyer–Lindquist radii coincide, but the proper distances between horizon, photon orbit and ISCO remain finite and distinct.) Because the ISCO depends so strongly on spin, X-ray **continuum fitting** and relativistically broadened **iron-line** spectroscopy of the inner disk are the main electromagnetic spin measurements. Thorne (1974) showed that photon capture limits disk-fed spin-up to about $a \approx 0.998\,M$.

### The ring singularity

The curvature singularity sits where $\rho^2 = 0$: $r = 0$ **and** $\theta = \pi/2$. In Kerr–Schild coordinates this is a **ring** of radius $a$ in the equatorial plane. The analytic extension continues through the disk bounded by the ring into a region of negative $r$ that contains closed timelike curves. As with the RN inner horizon, this interior structure is believed to be destroyed by mass inflation in any realistic collapse.

### The no-hair theorem

The uniqueness theorems of Israel (1967), Carter (1971), Hawking (1972) and Robinson (1975) establish that a stationary, asymptotically flat, non-singular-outside-the-horizon black hole in Einstein–Maxwell theory is a member of the **Kerr–Newman** family, fixed by three numbers:

$$M, \qquad J, \qquad Q .$$

Everything else about the collapsed matter is either radiated away as the hole settles (the **ringdown**) or hidden behind the horizon. A concrete, testable consequence: every multipole moment of a Kerr hole is fixed by $M$ and $a$, e.g. the mass quadrupole is $Q_2 = -Ma^2$, and every ringdown **quasinormal-mode** frequency is a function of $(M, a)$ alone. Measuring two or more modes and checking that they imply the same $(M, a)$, called **black-hole spectroscopy**, is a direct test of the Kerr hypothesis. The theorem assumes four-dimensional Einstein–Maxwell theory; with other matter fields (Yang–Mills, some scalar couplings) "hairy" black holes exist.

## Penrose Diagrams

A **Penrose (conformal) diagram** compactifies spacetime by a conformal rescaling $\tilde g_{\mu\nu} = \Omega^2 g_{\mu\nu}$ that brings infinity to a finite distance while preserving null geodesics. With spherical symmetry suppressed (each point is a 2-sphere), radial light rays run at $45^\circ$ and the whole causal structure can be read off by eye. The boundary of an asymptotically flat spacetime consists of:

| Symbol | Name | What reaches it |
|--------|------|-----------------|
| $i^+$ / $i^-$ | future / past timelike infinity | Endpoints / origins of massive worldlines |
| $i^0$ | spatial infinity | Ends of spacelike slices |
| $\mathscr{I}^+$ / $\mathscr{I}^-$ | future / past null infinity ("scri") | Outgoing / incoming light rays |

<figure class="fig fig--wide">
<svg viewBox="0 0 720 345" role="img" aria-label="Penrose diagrams of flat spacetime, the maximally extended Schwarzschild solution, and a black hole formed by the collapse of a star">
  <path class="box" d="M50 70L170 190L50 310Z"/>
  <path class="s1" d="M50 309.2L50.1 307.7L50.2 306.2L50.4 304.7L50.6 303.2L50.9 301.7L51.2 300.1L51.7 298.6L52.1 297L52.7 295.3L53.3 293.7L54 292L54.7 290.2L55.5 288.5L56.4 286.7L57.4 284.8L58.4 282.9L59.5 280.9L60.6 278.9L61.8 276.9L63.1 274.8L64.5 272.7L65.9 270.5L67.3 268.3L68.8 266L70.4 263.8L72 261.5L73.5 259.2L75.1 256.9L76.8 254.6L78.4 252.3L80 250.1L81.5 247.9L83.1 245.7L84.6 243.5L86 241.4L87.4 239.4L88.8 237.4L90.1 235.5L91.4 233.6L92.6 231.8L93.7 230.1L94.8 228.4L95.9 226.8L96.9 225.2L97.8 223.7L98.7 222.2L99.5 220.8L100.3 219.5L101 218.2L101.7 216.9L102.4 215.7L103 214.5L103.6 213.3L104.1 212.2L104.7 211.1L105.1 210.1L105.6 209L106 208L106.4 207.1L106.8 206.1L107.1 205.2L107.4 204.3L107.7 203.4L108 202.5L108.3 201.7L108.5 200.8L108.7 200L108.9 199.2L109.1 198.4L109.3 197.6L109.4 196.8L109.5 196L109.6 195.3L109.7 194.5L109.8 193.7L109.9 193L109.9 192.2L110 191.5L110 190.7L110 190L110 189.3L110 188.5L109.9 187.8L109.9 187L109.8 186.3L109.7 185.5L109.6 184.7L109.5 184L109.4 183.2L109.3 182.4L109.1 181.6L108.9 180.8L108.7 180L108.5 179.2L108.3 178.3L108 177.5L107.7 176.6L107.4 175.7L107.1 174.8L106.8 173.9L106.4 172.9L106 172L105.6 171L105.1 169.9L104.7 168.9L104.1 167.8L103.6 166.7L103 165.5L102.4 164.3L101.7 163.1L101 161.8L100.3 160.5L99.5 159.2L98.7 157.8L97.8 156.3L96.9 154.8L95.9 153.2L94.8 151.6L93.7 149.9L92.6 148.2L91.4 146.4L90.1 144.5L88.8 142.6L87.4 140.6L86 138.6L84.6 136.5L83.1 134.3L81.5 132.1L80 129.9L78.4 127.7L76.8 125.4L75.1 123.1L73.5 120.8L72 118.5L70.4 116.2L68.8 114L67.3 111.7L65.9 109.5L64.5 107.3L63.1 105.2L61.8 103.1L60.6 101.1L59.5 99.1L58.4 97.1L57.4 95.2L56.4 93.3L55.5 91.5L54.7 89.8L54 88L53.3 86.3L52.7 84.7L52.1 83L51.7 81.4L51.2 79.9L50.9 78.3L50.6 76.8L50.4 75.3L50.2 73.8L50.1 72.3L50 70.8"/>
  <path class="s3 dash" d="M135 225L50 140L85 105"/>
  <text class="th" x="100" y="30" text-anchor="middle">Flat space</text>
  <text class="ti" x="50" y="60" text-anchor="middle">i⁺</text>
  <text class="ti" x="50" y="330" text-anchor="middle">i⁻</text>
  <text class="ti" x="176" y="195">i⁰</text>
  <text class="ti" x="118" y="122">ℐ⁺</text>
  <text class="ti" x="118" y="272">ℐ⁻</text>
  <text class="t2" x="40" y="190" text-anchor="middle" transform="rotate(-90 40 190)">r = 0</text>
  <path class="box" d="M352 190L430 112L508 190L430 268Z"/>
  <path class="box" d="M352 190L274 112L196 190L274 268Z"/>
  <path class="w8" d="M352 190L274 112H430Z"/>
  <path class="box" d="M352 190L274 268H430Z"/>
  <path class="sa" d="M274 268L430 112"/>
  <path class="sa" d="M274 112L430 268"/>
  <path class="s8" d="M274 112L283.8 107L293.5 112L303.3 107L313 112L322.8 107L332.5 112L342.3 107L352 112L361.8 107L371.5 112L381.3 107L391 112L400.8 107L410.5 112L420.3 107L430 112"/>
  <path class="s8" d="M274 268L283.8 273L293.5 268L303.3 273L313 268L322.8 273L332.5 268L342.3 273L352 268L361.8 273L371.5 268L381.3 273L391 268L400.8 273L410.5 268L420.3 273L430 268"/>
  <path class="s1" d="M430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430 268L430.1 267.9L430.1 267.9L430.1 267.9L430.1 267.9L430.1 267.9L430.1 267.9L430.2 267.8L430.2 267.8L430.2 267.8L430.3 267.7L430.3 267.7L430.4 267.6L430.4 267.6L430.5 267.5L430.6 267.4L430.7 267.3L430.8 267.2L431 267L431.2 266.8L431.4 266.6L431.6 266.4L431.9 266.1L432.3 265.7L432.6 265.3L433.1 264.9L433.7 264.3L434.3 263.7L435 263L435.9 262.1L436.9 261.1L438 259.9L439.4 258.6L440.9 257L442.6 255.3L444.6 253.3L446.8 251L449.2 248.4L451.8 245.6L454.5 242.4L457.2 238.9L459.8 234.8L461.6 230L461.6 223.3L456 211.3L430.4 179.5L390.4 134.6L377.2 118.5L374 113.7L373.3 112.3L373.2 112L373.2 112L373.2 112"/>
  <text class="th" x="352" y="30" text-anchor="middle">Eternal black hole</text>
  <text class="t2" x="352" y="100" text-anchor="middle">singularity r = 0</text>
  <text class="t2" x="352" y="290" text-anchor="middle">singularity r = 0</text>
  <text class="t2" x="352" y="146" text-anchor="middle">II: black hole</text>
  <text class="t2" x="352" y="246" text-anchor="middle">IV: white hole</text>
  <text class="th" x="464" y="195" text-anchor="middle">I</text>
  <text class="th" x="274" y="195" text-anchor="middle">III</text>
  <text class="ti" x="475" y="147">ℐ⁺</text>
  <text class="ti" x="475" y="243">ℐ⁻</text>
  <path class="box" d="M560 330L690 200L630 140H560Z"/>
  <path class="w8" d="M560 140H630L560 210Z"/>
  <path class="sa" d="M560 210L630 140"/>
  <path class="s8" d="M560 140L570 135L580 140L590 135L600 140L610 135L620 140L630 135"/>
  <path class="w4" d="M560 330C604 270 602 205 590 140H560Z"/>
  <path class="sa" d="M560 210L630 140"/>
  <text class="th" x="620" y="30" text-anchor="middle">Collapsing star</text>
  <text class="t2" x="580" y="262" text-anchor="middle">star</text>
  <text class="t2" x="595" y="128" text-anchor="middle">singularity</text>
  <text class="ti" x="662" y="164">ℐ⁺</text>
  <text class="ti" x="636" y="272">ℐ⁻</text>
  <text class="ti" x="696" y="205">i⁰</text>
  <text class="ti" x="636" y="138">i⁺</text>
  <text class="t2" x="550" y="235" text-anchor="middle" transform="rotate(-90 550 235)">r = 0</text>
</svg>
<figcaption>Light travels at $45^\circ$ in all three diagrams. Left: a stationary observer (solid) and a light ray passing through the origin (dashed). Middle: the eternal Schwarzschild solution, with the computed path of a body falling from rest; the straight diagonals are the horizons. Right: a hole formed by collapse. The star's interior replaces the white hole and the second exterior, and the horizon starts at the centre of the star before the surface has crossed it.</figcaption>
</figure>

The diagrams make four facts visible:

- The **event horizon** is the boundary of the causal past of $\mathscr{I}^+$. Once inside region II, every future-directed ($\le 45^\circ$ from vertical) path ends on the singularity.
- The **singularity is spacelike** (horizontal): it is a moment of time, not a location.
- The eternal solution contains a white hole (IV) and a second exterior (III). A black hole formed by collapse has neither.
- In the collapse diagram the **horizon starts at the centre**, inside the star, and grows outward to meet the surface. Its position depends on what will fall in later, so no local measurement can tell you that you are crossing it.

For **Reissner–Nordström** and **Kerr** the singularity is timelike (vertical) and the maximally extended diagram is an infinite tower of alternating exterior, between-horizon and inner regions. An observer could in principle avoid the singularity and pass through the Cauchy horizon into another universe. This is the structure that mass inflation is expected to destroy.

## Black-Hole Thermodynamics

In the early 1970s Bardeen, Carter and Hawking proved four laws of black-hole mechanics with the same structure as thermodynamics. Bekenstein (1972) argued that the analogy must be literal, since otherwise dropping entropy into a black hole would violate the second law, and Hawking's discovery of black-hole radiation (1974) fixed the constants.

### The four laws

| Law | Thermodynamics | Black holes |
|-----|----------------|-------------|
| Zeroth | $T$ uniform in equilibrium | Surface gravity $\kappa$ constant over a stationary horizon |
| First | $dE = T\,dS + \text{work terms}$ | $dM = \dfrac{\kappa}{8\pi}\,dA + \Omega_H\,dJ + \Phi_H\,dQ$ |
| Second | $dS \ge 0$ | $dA \ge 0$ (Hawking area theorem, classical) |
| Third | $T = 0$ unreachable in finitely many steps | $\kappa = 0$ (extremality) unreachable by a finite process: **false as stated** |

> **The third law fails.** Israel published a proof in 1986, but Kehle and Unger (2022) found a gap in it and constructed smooth collapse of charged matter that forms an exactly extremal Reissner–Nordström hole in finite time. Crump, Gadioux, Reall and Santos (2026) found the same in vacuum gravity in five dimensions, where a Schwarzschild hole absorbs gravitational waves until it is extremal, and an October 2026 preprint by Czimek claims a proof for Kerr in four dimensions. The other laws are unaffected. These are classical results; quantum corrections are large near extremality and may change the conclusion.
{: .warning }

Here $\kappa$ is the **surface gravity** (the force per unit mass, measured at infinity, needed to hold a particle static just outside the horizon), $A$ the horizon area, $\Omega_H$ the horizon angular velocity and $\Phi_H$ the horizon electric potential. For Kerr–Newman

$$\kappa = \frac{r_+ - r_-}{2\left(r_+^2 + a^2\right)}, \qquad A = 4\pi\left(r_+^2 + a^2\right),$$

reducing to $\kappa = 1/4M$ and $A = 16\pi M^2$ for Schwarzschild, where one checks directly that $dM = (\kappa/8\pi)\,dA$. Integrating the first law with Euler's theorem for homogeneous functions gives the **Smarr formula**

$$M = \frac{\kappa A}{4\pi} + 2\,\Omega_H J + \Phi_H Q .$$

The area theorem was tested directly in 2025: in the gravitational-wave event **GW250114** the final horizon area inferred from the ringdown exceeded the summed areas of the two initial black holes, as required. The significance depends on how much of the merger is left out; the main analyses give about $4\sigma$ or more.

**Worked example.** GW250114 merged black holes of about $33.6$ and $32.2\,M_\odot$ with small spins into a hole of about $63\,M_\odot$ with $a \approx 0.68M$. In units of $16\pi M_\odot^2$ the initial areas sum to at most $33.6^2 + 32.2^2 = 2166$. The final area is $\tfrac{1}{2}(63^2)(1 + \sqrt{1 - 0.68^2}) \approx 3440$. The horizon area grew by nearly 60%, even though about $3\,M_\odot$ was radiated away.

### Hawking temperature

Quantizing matter fields on a collapsing black-hole background, Hawking (1974) found that the horizon emits a thermal flux at the **Hawking temperature**

$$T_H = \frac{\hbar\,\kappa}{2\pi\,c\,k_B}, \qquad T_H^{\text{Schw}} = \frac{\hbar c^3}{8\pi G M k_B} \approx 6.2 \times 10^{-8}\ \text{K} \times \frac{M_\odot}{M}.$$

The temperature is inversely proportional to mass. Every astrophysical black hole is far colder than the $2.7\ \text{K}$ cosmic microwave background and today absorbs more than it emits. The spectrum at infinity is a black body modified by **greybody factors**, the frequency-dependent transmission through the curvature potential around the hole.

**Origin of the radiation.** The picture of virtual pairs split at the horizon is a heuristic. The precise statement is that the notion of particle is observer-dependent: the quantum state that is regular (vacuum-like) for freely falling observers at the horizon is thermally populated for static observers far away. The same effect in flat space is the **Unruh effect**, in which a uniformly accelerated observer in the Minkowski vacuum sees a thermal bath at $T_U = \hbar a/(2\pi c k_B)$, and $\kappa$ plays the role of the acceleration. Hawking radiation has not been observed from any astrophysical black hole, but its kinematics have been reproduced in analogue systems; in Bose–Einstein-condensate "sonic black holes" Steinhauer's group reported spontaneous Hawking phonons with a thermal spectrum at the predicted temperature (2016, 2019).

### Bekenstein–Hawking entropy

With $T_H$ fixed, the first law determines the **Bekenstein–Hawking entropy**

$$S_{BH} = \frac{k_B\,c^3\,A}{4\,G\,\hbar} = \frac{k_B\,A}{4\,\ell_P^2}, \qquad \ell_P = \sqrt{\frac{G\hbar}{c^3}} \approx 1.6\times10^{-35}\ \text{m}.$$

The entropy is one quarter of the horizon area in Planck units. Ordinary thermodynamic entropy is extensive, scaling with volume; black-hole entropy scales with area. This is the basis of the **holographic principle**, that the information content of a region is bounded by its boundary area. It is made precise in AdS/CFT (see [Toward Quantum Gravity](quantum-gravity.html#the-holographic-principle)). For certain supersymmetric extremal black holes in string theory, Strominger and Vafa (1996) counted the microstates and reproduced $A/4$ exactly.

**Worked example: a stellar black hole.** For $M = 10\,M_\odot$, $r_s \approx 2.95\times10^4\ \text{m}$, $A = 4\pi r_s^2 \approx 1.1\times10^{10}\ \text{m}^2$, and $\ell_P^2 \approx 2.6\times10^{-70}\ \text{m}^2$:

$$S_{BH} \approx \frac{1.1\times10^{10}}{4 \times 2.6\times10^{-70}}\,k_B \approx 10^{79}\,k_B .$$

The progenitor star had an entropy of order $10^{58}\,k_B$; collapse increased it by some twenty orders of magnitude. The supermassive black holes dominate the entropy budget of the observable universe.

### Evaporation and lifetime

Losing energy raises $T_H$, so black holes have **negative heat capacity** and evaporation runs away. Treating the hole as a perfect black body with the area of its horizon gives $dM/dt \propto -M^2 \cdot M^{-4} = -M^{-2}$ and a finite lifetime,

$$t_{\text{evap}} = \frac{5120\,\pi\,G^2 M^3}{\hbar\,c^4} \approx 2.1\times10^{67}\ \text{yr}\times\left(\frac{M}{M_\odot}\right)^3 ,$$

which greybody factors and the number of particle species light enough to be emitted change by a factor of order one or more. Primordial black holes with initial mass near $5\times10^{11}\ \text{kg}$ would be completing their evaporation today, ending in a burst of gamma rays; searches by Fermi-LAT and ground-based Cherenkov and water-Cherenkov observatories have not found such bursts and bound their local rate. The final Planck-scale stage lies outside known physics.

## The Information Paradox

If a black hole formed from matter in a pure quantum state evaporates completely into **exactly thermal** radiation, the final state is mixed. Unitary quantum evolution never maps a pure state to a mixed one, so either information is lost, which would modify quantum mechanics, or Hawking's semiclassical calculation fails somewhere it was expected to be reliable. This is the **black-hole information paradox** (Hawking, 1976).

The sharpest form is an entanglement argument:

1. **No drama.** By the equivalence principle, an infalling observer sees vacuum at a large horizon, which requires each outgoing Hawking mode to be entangled with a partner mode just inside.
2. **Unitarity.** For the final radiation to be pure, late Hawking quanta must be entangled with the *earlier* radiation.
3. **Monogamy of entanglement.** A system cannot be maximally entangled with two others at once.

Page (1993) showed that unitarity requires the entanglement entropy of the radiation to follow the [**Page curve**](../qft-frontiers.html#the-page-curve): rising while the hole is young, peaking at the **Page time** (roughly when the hole has lost half its initial Bekenstein–Hawking entropy), then falling to zero. Hawking's calculation instead gives a monotonically increasing entropy.

<figure class="fig">
<svg viewBox="0 0 720 330" role="img" aria-label="Page curve: entropy of the radiation rises, peaks at the Page time, then falls to zero, following the smaller of the Hawking result and the black hole entropy">
  <path class="axis" d="M70 40V280H640"/>
  <path class="s2 dash" d="M70 280L72.8 279.3L75.6 278.5L78.4 277.8L81.2 277.1L84 276.3L86.8 275.6L89.6 274.8L92.4 274.1L95.2 273.3L98 272.6L100.8 271.9L103.6 271.1L106.4 270.4L109.2 269.6L112 268.9L114.8 268.1L117.6 267.3L120.4 266.6L123.2 265.8L126 265.1L128.8 264.3L131.6 263.6L134.4 262.8L137.2 262L140 261.3L142.8 260.5L145.6 259.7L148.4 259L151.2 258.2L154 257.4L156.8 256.6L159.6 255.9L162.4 255.1L165.2 254.3L168 253.5L170.8 252.7L173.6 252L176.4 251.2L179.2 250.4L182 249.6L184.8 248.8L187.6 248L190.4 247.2L193.2 246.4L196 245.6L198.8 244.8L201.6 244L204.4 243.2L207.2 242.4L210 241.6L212.8 240.8L215.6 240L218.4 239.2L221.2 238.4L224 237.5L226.8 236.7L229.6 235.9L232.4 235.1L235.2 234.3L238 233.4L240.8 232.6L243.6 231.8L246.4 231L249.2 230.1L252 229.3L254.8 228.5L257.6 227.6L260.4 226.8L263.2 225.9L266 225.1L268.8 224.2L271.6 223.4L274.4 222.5L277.2 221.7L280 220.8L282.8 220L285.6 219.1L288.4 218.2L291.2 217.4L294 216.5L296.8 215.6L299.6 214.8L302.4 213.9L305.2 213L308 212.1L310.8 211.2L313.6 210.4L316.4 209.5L319.2 208.6L322 207.7L324.8 206.8L327.6 205.9L330.4 205L333.2 204.1L336 203.2L338.8 202.3L341.6 201.3L344.4 200.4L347.2 199.5L350 198.6L352.8 197.7L355.6 196.7L358.4 195.8L361.2 194.9L364 193.9L366.8 193L369.6 192L372.4 191.1L375.2 190.1L378 189.2L380.8 188.2L383.6 187.3L386.4 186.3L389.2 185.3L392 184.4L394.8 183.4L397.6 182.4L400.4 181.4L403.2 180.4L406 179.4L408.8 178.4L411.6 177.4L414.4 176.4L417.2 175.4L420 174.4L422.8 173.4L425.6 172.4L428.4 171.3L431.2 170.3L434 169.3L436.8 168.2L439.6 167.2L442.4 166.1L445.2 165.1L448 164L450.8 162.9L453.6 161.9L456.4 160.8L459.2 159.7L462 158.6L464.8 157.5L467.6 156.4L470.4 155.3L473.2 154.2L476 153L478.8 151.9L481.6 150.8L484.4 149.6L487.2 148.5L490 147.3L492.8 146.1L495.6 145L498.4 143.8L501.2 142.6L504 141.4L506.8 140.2L509.6 139L512.4 137.7L515.2 136.5L518 135.2L520.8 134L523.6 132.7L526.4 131.4L529.2 130.1L532 128.8L534.8 127.5L537.6 126.2L540.4 124.8L543.2 123.5L546 122.1L548.8 120.7L551.6 119.3L554.4 117.9L557.2 116.5L560 115L562.8 113.5L565.6 112L568.4 110.5L571.2 109L574 107.4L576.8 105.8L579.6 104.2L582.4 102.5L585.2 100.8L588 99.1L590.8 97.4L593.6 95.6L596.4 93.7L599.2 91.8L602 89.9L604.8 87.8L607.6 85.7L610.4 83.5L613.2 81.2L616 78.8L618.8 76.2L621.6 73.4L624.4 70.2L627.2 66.4L630 60"/>
  <path class="s8 dash" d="M70 60L72.8 60.7L75.6 61.5L78.4 62.2L81.2 62.9L84 63.7L86.8 64.4L89.6 65.2L92.4 65.9L95.2 66.7L98 67.4L100.8 68.1L103.6 68.9L106.4 69.6L109.2 70.4L112 71.1L114.8 71.9L117.6 72.7L120.4 73.4L123.2 74.2L126 74.9L128.8 75.7L131.6 76.4L134.4 77.2L137.2 78L140 78.7L142.8 79.5L145.6 80.3L148.4 81L151.2 81.8L154 82.6L156.8 83.4L159.6 84.1L162.4 84.9L165.2 85.7L168 86.5L170.8 87.3L173.6 88L176.4 88.8L179.2 89.6L182 90.4L184.8 91.2L187.6 92L190.4 92.8L193.2 93.6L196 94.4L198.8 95.2L201.6 96L204.4 96.8L207.2 97.6L210 98.4L212.8 99.2L215.6 100L218.4 100.8L221.2 101.6L224 102.5L226.8 103.3L229.6 104.1L232.4 104.9L235.2 105.7L238 106.6L240.8 107.4L243.6 108.2L246.4 109L249.2 109.9L252 110.7L254.8 111.5L257.6 112.4L260.4 113.2L263.2 114.1L266 114.9L268.8 115.8L271.6 116.6L274.4 117.5L277.2 118.3L280 119.2L282.8 120L285.6 120.9L288.4 121.8L291.2 122.6L294 123.5L296.8 124.4L299.6 125.2L302.4 126.1L305.2 127L308 127.9L310.8 128.8L313.6 129.6L316.4 130.5L319.2 131.4L322 132.3L324.8 133.2L327.6 134.1L330.4 135L333.2 135.9L336 136.8L338.8 137.7L341.6 138.7L344.4 139.6L347.2 140.5L350 141.4L352.8 142.3L355.6 143.3L358.4 144.2L361.2 145.1L364 146.1L366.8 147L369.6 148L372.4 148.9L375.2 149.9L378 150.8L380.8 151.8L383.6 152.7L386.4 153.7L389.2 154.7L392 155.6L394.8 156.6L397.6 157.6L400.4 158.6L403.2 159.6L406 160.6L408.8 161.6L411.6 162.6L414.4 163.6L417.2 164.6L420 165.6L422.8 166.6L425.6 167.6L428.4 168.7L431.2 169.7L434 170.7L436.8 171.8L439.6 172.8L442.4 173.9L445.2 174.9L448 176L450.8 177.1L453.6 178.1L456.4 179.2L459.2 180.3L462 181.4L464.8 182.5L467.6 183.6L470.4 184.7L473.2 185.8L476 187L478.8 188.1L481.6 189.2L484.4 190.4L487.2 191.5L490 192.7L492.8 193.9L495.6 195L498.4 196.2L501.2 197.4L504 198.6L506.8 199.8L509.6 201L512.4 202.3L515.2 203.5L518 204.8L520.8 206L523.6 207.3L526.4 208.6L529.2 209.9L532 211.2L534.8 212.5L537.6 213.8L540.4 215.2L543.2 216.5L546 217.9L548.8 219.3L551.6 220.7L554.4 222.1L557.2 223.5L560 225L562.8 226.5L565.6 228L568.4 229.5L571.2 231L574 232.6L576.8 234.2L579.6 235.8L582.4 237.5L585.2 239.2L588 240.9L590.8 242.6L593.6 244.4L596.4 246.3L599.2 248.2L602 250.1L604.8 252.2L607.6 254.3L610.4 256.5L613.2 258.8L616 261.2L618.8 263.8L621.6 266.6L624.4 269.8L627.2 273.6L630 280"/>
  <path class="s1" stroke-width="4" d="M70 280L72.8 279.3L75.6 278.5L78.4 277.8L81.2 277.1L84 276.3L86.8 275.6L89.6 274.8L92.4 274.1L95.2 273.3L98 272.6L100.8 271.9L103.6 271.1L106.4 270.4L109.2 269.6L112 268.9L114.8 268.1L117.6 267.3L120.4 266.6L123.2 265.8L126 265.1L128.8 264.3L131.6 263.6L134.4 262.8L137.2 262L140 261.3L142.8 260.5L145.6 259.7L148.4 259L151.2 258.2L154 257.4L156.8 256.6L159.6 255.9L162.4 255.1L165.2 254.3L168 253.5L170.8 252.7L173.6 252L176.4 251.2L179.2 250.4L182 249.6L184.8 248.8L187.6 248L190.4 247.2L193.2 246.4L196 245.6L198.8 244.8L201.6 244L204.4 243.2L207.2 242.4L210 241.6L212.8 240.8L215.6 240L218.4 239.2L221.2 238.4L224 237.5L226.8 236.7L229.6 235.9L232.4 235.1L235.2 234.3L238 233.4L240.8 232.6L243.6 231.8L246.4 231L249.2 230.1L252 229.3L254.8 228.5L257.6 227.6L260.4 226.8L263.2 225.9L266 225.1L268.8 224.2L271.6 223.4L274.4 222.5L277.2 221.7L280 220.8L282.8 220L285.6 219.1L288.4 218.2L291.2 217.4L294 216.5L296.8 215.6L299.6 214.8L302.4 213.9L305.2 213L308 212.1L310.8 211.2L313.6 210.4L316.4 209.5L319.2 208.6L322 207.7L324.8 206.8L327.6 205.9L330.4 205L333.2 204.1L336 203.2L338.8 202.3L341.6 201.3L344.4 200.4L347.2 199.5L350 198.6L352.8 197.7L355.6 196.7L358.4 195.8L361.2 194.9L364 193.9L366.8 193L369.6 192L372.4 191.1L375.2 190.1L378 189.2L380.8 188.2L383.6 187.3L386.4 186.3L389.2 185.3L392 184.4L394.8 183.4L397.6 182.4L400.4 181.4L403.2 180.4L406 179.4L408.8 178.4L411.6 177.4L414.4 176.4L417.2 175.4L420 174.4L422.8 173.4L425.6 172.4L428.4 171.3L431.2 170.3L432 170L434 170.7L436.8 171.8L439.6 172.8L442.4 173.9L445.2 174.9L448 176L450.8 177.1L453.6 178.1L456.4 179.2L459.2 180.3L462 181.4L464.8 182.5L467.6 183.6L470.4 184.7L473.2 185.8L476 187L478.8 188.1L481.6 189.2L484.4 190.4L487.2 191.5L490 192.7L492.8 193.9L495.6 195L498.4 196.2L501.2 197.4L504 198.6L506.8 199.8L509.6 201L512.4 202.3L515.2 203.5L518 204.8L520.8 206L523.6 207.3L526.4 208.6L529.2 209.9L532 211.2L534.8 212.5L537.6 213.8L540.4 215.2L543.2 216.5L546 217.9L548.8 219.3L551.6 220.7L554.4 222.1L557.2 223.5L560 225L562.8 226.5L565.6 228L568.4 229.5L571.2 231L574 232.6L576.8 234.2L579.6 235.8L582.4 237.5L585.2 239.2L588 240.9L590.8 242.6L593.6 244.4L596.4 246.3L599.2 248.2L602 250.1L604.8 252.2L607.6 254.3L610.4 256.5L613.2 258.8L616 261.2L618.8 263.8L621.6 266.6L624.4 269.8L627.2 273.6L630 280"/>
  <path class="edge dash" d="M432 280L432 170"/>
  <text x="432" y="298" text-anchor="middle">Page time</text>
  <text class="t2" x="630" y="298" text-anchor="middle">evaporated</text>
  <text class="t2" x="70" y="298" text-anchor="middle">formation</text>
  <text x="350" y="322" text-anchor="middle">time</text>
  <text x="620" y="48" text-anchor="end">Hawking 1976: keeps rising</text>
  <text x="84" y="48">entropy of the hole, A/4</text>
  <text class="th" x="271.6" y="251.4" text-anchor="middle">Page curve</text>
  <text class="t2" x="34" y="160" text-anchor="middle" transform="rotate(-90 34 160)">entropy</text>
</svg>
<figcaption>Entanglement entropy of the Hawking radiation, for a mass that shrinks as $(1 - t/t_{\rm evap})^{1/3}$. The semiclassical result rises for ever. A pure final state requires the radiation entropy never to exceed the entropy left in the hole, so the curve must turn over. The gap between the two curves after the Page time is the paradox. (Radiation is taken to carry off exactly the entropy the hole loses; real emission produces somewhat more, which moves the crossing slightly earlier.)</figcaption>
</figure>

| Proposal | Year | Idea | Status |
|----------|------|------|--------|
| Black-hole complementarity (Susskind, Thorlacius, Uglum; 't Hooft) | 1993 | Information is both reflected at the horizon and carried inside, but no single observer can compare the two copies | Challenged by AMPS |
| AdS/CFT (Maldacena) | 1997 | Black-hole evaporation in anti-de Sitter space is dual to unitary evolution of a boundary quantum field theory | Strong evidence information is preserved, but no bulk mechanism |
| Firewalls (Almheiri, Marolf, Polchinski, Sully) | 2012 | Preserving unitarity and monogamy after the Page time requires a high-energy barrier at the horizon | Abandons no-drama; widely considered a sign of a missing ingredient |
| ER = EPR (Maldacena, Susskind) | 2013 | Entangled systems are connected by non-traversable wormholes; interior partners are built from the radiation | Conjectural framework |
| Soft hair (Hawking, Perry, Strominger) | 2016 | Horizons carry infinitely many soft charges from asymptotic symmetries | Probably cannot store all the information |
| Islands and replica wormholes (Penington; Almheiri, Engelhardt, Marolf, Maxfield; and others) | 2019 | The fine-grained radiation entropy must include "island" regions inside the horizon, found as quantum extremal surfaces; replica-wormhole saddles in the gravitational path integral justify the rule | Reproduces the Page curve in controlled models |

The island computations show that the semiclassical gravitational path integral, evaluated correctly, already knows about unitarity. What they do not provide is a detailed account of *how* information is encoded in individual Hawking quanta, nor a derivation for realistic four-dimensional, asymptotically flat black holes. The problem remains a principal testing ground for quantum gravity; see [Toward Quantum Gravity](quantum-gravity.html) and [String Theory](../string-theory/).

## Observational Status

Status as of December 2026. The gravitational-wave record is covered in more detail on [Gravitational Waves](gravitational-waves.html#observational-record).

| Evidence | Key results |
|----------|-------------|
| X-ray binaries | Dynamical masses above the neutron-star limit since Cygnus X-1 (early 1970s); modern mass $\approx 21\,M_\odot$. Spins from continuum fitting and iron lines, several near the Kerr bound. |
| Stellar orbits at the Galactic Centre | Two decades of orbit tracking (Keck, VLT/GRAVITY) give Sagittarius A* a mass of $4.3\times10^6\,M_\odot$ at 8.2 kpc; the star S2 shows gravitational redshift and Schwarzschild precession. Nobel Prize 2020 (Genzel, Ghez). |
| Gravitational waves | GW150914 (2015) showed that black-hole binaries exist and merge. The LIGO–Virgo–KAGRA catalogue GWTC-5.0 (May 2026) lists 390 candidates up to January 2025, nearly all of them binary black holes. **GW231123** left a remnant of about $225\,M_\odot$. **GW250114**, the loudest signal so far, confirmed the area theorem and showed two ringdown modes consistent with one Kerr hole. |
| Horizon-scale imaging | Event Horizon Telescope ring diameters are $\approx 43\ \mu\text{as}$ for M87* (2017, 2018 and 2021 data) and $51.8 \pm 2.3\ \mu\text{as}$ for Sagittarius A*, matching the Kerr shadow within about 10%. The M87* ring keeps its size while its polarization pattern changes between years, and even reverses direction between 2017 and 2021. Analysis of the 2021 data (January 2026) found faint extra emission about 5500 AU in projection from the ring, a candidate for the base of the jet. |
| Early universe | JWST and Chandra found an X-ray-luminous black hole in the galaxy UHZ1 at redshift $z \approx 10$, less than 500 Myr after the Big Bang, which is hard to reach by accretion onto a stellar-mass seed. |

**Worked example: the shadow of M87*.** With $M = 6.5\times10^9\,M_\odot$, $GM/c^2 = 9.6\times10^{12}\ \text{m}$. At $D = 16.8\ \text{Mpc} = 5.18\times10^{23}\ \text{m}$ the shadow diameter $2\sqrt{27}\,GM/(c^2D)$ is $1.93\times10^{-10}\ \text{rad} = 39.7\ \mu\text{as}$. The observed ring is slightly larger because the emission comes from just outside the shadow edge.

**Next steps.** The LIGO and Virgo detectors plan a six-month run from 13 January 2027 before upgrades for O5. ESA's **LISA** mission, adopted in 2024 for launch in the mid-2030s, will observe mergers of $10^5$–$10^7\,M_\odot$ black holes and extreme-mass-ratio inspirals that map the Kerr geometry orbit by orbit. Next-generation ground detectors and longer interferometry baselines aim at precision spectroscopy and movies of horizon-scale plasma.

## See also

- [Gravitational Waves](gravitational-waves.html): inspiral, merger and ringdown, and how they are measured.
- [Tensor Formalism](tensor-formalism.html): the curvature machinery these solutions satisfy.
- [Compact Objects & High Energy](../astrophysics/compact-objects.html): formation, accretion and jets.
- [Cosmology](cosmology.html): horizons in expanding spacetimes.
- [Toward Quantum Gravity](quantum-gravity.html): holography and proposals for what replaces the singularity.
- [String Theory](../string-theory/): microscopic state counting that reproduces the entropy.
