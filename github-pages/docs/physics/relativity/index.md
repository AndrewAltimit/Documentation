---
layout: docs
title: Relativity
description: "Space, time and gravity according to Einstein: what the two theories say, when you need them, and where to start."
permalink: /docs/physics/relativity/
---

Relativity is two theories. **Special relativity** (1905) says that space and time are parts of one spacetime, on which all unaccelerated observers agree even though they slice it differently. **General relativity** (1915) says that this spacetime is curved by mass and energy, and that the curvature is what we call gravity. Newton's physics is what remains when speeds are far below that of light and gravity is weak.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 470" role="img" aria-label="Log-log map of physical systems by speed and by gravitational potential. Newtonian physics occupies the lower left, special relativity the right, general relativity the top.">
  <path class="grid" d="M122.8 16V420"/>
  <text class="t2" x="123" y="438" text-anchor="middle">10⁻⁶</text>
  <path class="grid" d="M228.5 16V420"/>
  <text class="t2" x="228" y="438" text-anchor="middle">10⁻⁴</text>
  <path class="grid" d="M334.2 16V420"/>
  <text class="t2" x="334" y="438" text-anchor="middle">10⁻²</text>
  <path class="grid" d="M439.8 16V420"/>
  <text class="t2" x="440" y="438" text-anchor="middle">1</text>
  <path class="grid" d="M545.5 16V420"/>
  <text class="t2" x="546" y="438" text-anchor="middle">10²</text>
  <path class="grid" d="M651.2 16V420"/>
  <text class="t2" x="651" y="438" text-anchor="middle">10⁴</text>
  <path class="grid" d="M70 383.9H704"/>
  <text class="t2" x="62" y="388" text-anchor="end">10⁻¹⁰</text>
  <path class="grid" d="M70 311.8H704"/>
  <text class="t2" x="62" y="316" text-anchor="end">10⁻⁸</text>
  <path class="grid" d="M70 239.6H704"/>
  <text class="t2" x="62" y="244" text-anchor="end">10⁻⁶</text>
  <path class="grid" d="M70 167.5H704"/>
  <text class="t2" x="62" y="172" text-anchor="end">10⁻⁴</text>
  <path class="grid" d="M70 95.4H704"/>
  <text class="t2" x="62" y="99" text-anchor="end">10⁻²</text>
  <path class="grid" d="M70 23.2H704"/>
  <text class="t2" x="62" y="27" text-anchor="end">1</text>
  <path class="axis" d="M70 16V420H704"/>
  <text x="387" y="462" text-anchor="middle">momentum p / mc  (equal to v/c at low speed)</text>
  <text transform="translate(16 218) rotate(-90)" text-anchor="middle">gravitational potential GM/rc²</text>
  <rect class="w1" x="387.0" y="95.4" width="317.0" height="324.6"/>
  <rect class="w2" x="70.0" y="16" width="634.0" height="79.4"/>
  <path class="edge dash" d="M149.2 420.0L445.1 16.0"/>
  <text class="t2" transform="translate(183 360) rotate(-54)">v² ≈ GM/r</text>
  <text class="th" x="81" y="67">General relativity essential</text>
  <text class="th" x="693" y="143" text-anchor="end">Special relativity essential</text>
  <text class="th" x="81" y="168">Newton, with</text>
  <text class="th" x="81" y="186">small corrections</text>
  <circle class="f3" cx="118.6" cy="353.5" r="5"/>
  <text class="t2" x="115" y="346">airliner</text>
  <circle class="f3" cx="181.5" cy="375.9" r="5"/>
  <text class="t2" x="172" y="390" text-anchor="end">GPS satellite</text>
  <circle class="f3" cx="239.0" cy="297.1" r="5"/>
  <text class="t2" x="249" y="305">Mercury</text>
  <circle class="f3" cx="306.5" cy="212.7" r="5"/>
  <text class="t2" x="297" y="209" text-anchor="end">Hulse–Taylor pulsar</text>
  <circle class="f3" cx="355.6" cy="147.7" r="5"/>
  <text class="t2" x="346" y="144" text-anchor="end">star S2 at Sgr A*</text>
  <circle class="f3" cx="427.2" cy="51.3" r="5"/>
  <text class="t2" x="439" y="56">last stable orbit</text>
  <circle class="f3" cx="431.6" cy="353.5" r="5"/>
  <text class="t2" x="432" y="342" text-anchor="middle">gold 1s electron</text>
  <circle class="f3" cx="517.3" cy="353.5" r="5"/>
  <text class="t2" x="517" y="374" text-anchor="middle">CERN muons</text>
  <circle class="f3" cx="643.8" cy="353.5" r="5"/>
  <text class="t2" x="644" y="342" text-anchor="middle">LHC proton</text>
</svg>
<figcaption>Which theory do you need? Horizontal: how fast. Vertical: how deep in a gravitational field. Both corrections are always present, of relative size about $v^2/2c^2$ and $GM/rc^2$; the shaded regions are where they stop being small. Anything held in orbit by gravity lies near the dashed line, so for orbits the two become important together. A GPS clock needs both corrections because it has to be right to parts in $10^{14}$.</figcaption>
</figure>

## Three claims and what follows

1. **Light has the same speed for every inertial observer.** Then observers in relative motion cannot agree on which distant events are simultaneous, and so not on lengths or durations either. They do agree on the interval, $ds^2 = -c^2dt^2 + dx^2 + dy^2 + dz^2$. Energy and momentum combine in the same way, $E^2 = (pc)^2 + (mc^2)^2$, which at rest is $E = mc^2$.
2. **Free fall is indistinguishable from floating in empty space.** So gravity is not a force acting on a body; a falling body moves as straight as it can. What cannot be hidden by falling is the difference in gravity from place to place, and that is curvature.
3. **Mass and energy produce the curvature.** The rule is Einstein's equation, $G_{\mu\nu} + \Lambda g_{\mu\nu} = (8\pi G/c^4)\,T_{\mu\nu}$. Its solutions include black holes, gravitational waves and the expanding universe.

```mermaid
graph LR
    C["Invariant<br/>speed of light"] --> SR["Flat spacetime<br/>(special relativity)"]
    SR --> GR["Curved spacetime<br/>(general relativity)"]
    EP["Equivalence<br/>principle"] --> GR
    GR --> BH["Black holes"]
    GR --> GW["Gravitational waves"]
    GR --> COS["Cosmology"]
    BH --> QG["Singularities:<br/>quantum gravity needed"]
    COS --> QG
```

## Where to go

| If you want to | Read | You need |
|---|---|---|
| Understand moving clocks, simultaneity and $E=mc^2$ | [Special Relativity](special-relativity.html) | Algebra, a little calculus |
| Know what "gravity is geometry" means and how it is tested | [General Relativity](general-relativity.html) | Special relativity, calculus |
| Derive the field equations and compute curvature | [Tensor Formalism](tensor-formalism.html) | Linear algebra, multivariable calculus |
| Get the conventions, key equations and current state of the field on one page | [Graduate Topics](advanced.html) | As above |
| Study horizons, rotation and Hawking radiation | [Black Holes](black-holes.html) | Tensor formalism |
| Follow a signal from merging black holes to a detector | [Gravitational Waves](gravitational-waves.html) | Tensor formalism |
| Work with redshift, distances and dark energy | [Cosmology](cosmology.html) | Friedmann equation; tensors optional |
| See why gravity resists quantization | [Toward Quantum Gravity](quantum-gravity.html) | Some quantum field theory |

No confirmed experiment disagrees with either theory. General relativity is nevertheless incomplete: it predicts singularities where it stops making sense, it has no accepted quantum version, and on the largest scales it matches observations only if most of the universe is dark matter and dark energy of unknown nature.

## See also

- [Classical Mechanics](../classical-mechanics/): the low-speed, weak-gravity limit.
- [Radiation & Relativity](../electromagnetism/radiation.html): electromagnetism, the theory relativity came from.
- [Quantum Field Theory](../quantum-field-theory.html): special relativity joined to quantum mechanics.
- [Astrophysics](../astrophysics/): the stars and compact objects where these effects are large.
