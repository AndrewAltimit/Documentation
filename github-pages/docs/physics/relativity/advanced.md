---
layout: docs
title: "Relativity: Graduate Topics"
description: "A map of the graduate relativity pages: reading order, conventions and units, the key equations, and the state of the field in December 2026."
permalink: /docs/physics/relativity/advanced.html
---

This page is the entry point to the mathematical treatment of relativity. It gives the reading order, the sign and unit conventions the other pages share, the equations worth knowing by heart, and a summary of where observation stands. If the ideas themselves are new, start with [Special Relativity](special-relativity.html) and [General Relativity](general-relativity.html).

## Where gravity has been tested

<figure class="fig fig--wide">
<svg viewBox="0 0 720 480" role="img" aria-label="Log-log map of tests of general relativity by potential and curvature, from Earth laboratories to merging black holes and the cosmological constant">
  <path class="grid" d="M70.0 16V430"/>
  <text class="t2" x="70" y="448" text-anchor="middle">10⁻¹⁰</text>
  <path class="grid" d="M194.3 16V430"/>
  <text class="t2" x="194" y="448" text-anchor="middle">10⁻⁸</text>
  <path class="grid" d="M318.6 16V430"/>
  <text class="t2" x="319" y="448" text-anchor="middle">10⁻⁶</text>
  <path class="grid" d="M442.9 16V430"/>
  <text class="t2" x="443" y="448" text-anchor="middle">10⁻⁴</text>
  <path class="grid" d="M567.3 16V430"/>
  <text class="t2" x="567" y="448" text-anchor="middle">10⁻²</text>
  <path class="grid" d="M691.6 16V430"/>
  <text class="t2" x="692" y="448" text-anchor="middle">1</text>
  <path class="grid" d="M70 394.0H704"/>
  <text class="t2" x="62" y="398" text-anchor="end">10⁻⁵⁰</text>
  <path class="grid" d="M70 304.0H704"/>
  <text class="t2" x="62" y="308" text-anchor="end">10⁻⁴⁰</text>
  <path class="grid" d="M70 214.0H704"/>
  <text class="t2" x="62" y="218" text-anchor="end">10⁻³⁰</text>
  <path class="grid" d="M70 124.0H704"/>
  <text class="t2" x="62" y="128" text-anchor="end">10⁻²⁰</text>
  <path class="grid" d="M70 34.0H704"/>
  <text class="t2" x="62" y="38" text-anchor="end">10⁻¹⁰</text>
  <path class="axis" d="M70 16V430H704"/>
  <text x="387" y="472" text-anchor="middle">gravitational potential GM/rc²</text>
  <text transform="translate(16 223) rotate(-90)" text-anchor="middle">curvature √48 GM/r³c² (m⁻²)</text>
  <rect class="box" x="672.9" y="16" width="31.1" height="414"/>
  <path class="edge dash" d="M70.0 263.5L82.3 258.1L94.6 252.8L106.9 247.4L119.2 242.1L131.5 236.8L143.8 231.4L156.1 226.1L168.4 220.7L180.7 215.4L193.0 210.0L205.3 204.7L217.6 199.3L229.9 194.0L242.2 188.7L254.5 183.3L266.9 178.0L279.2 172.6L291.5 167.3L303.8 161.9L316.1 156.6L328.4 151.3L340.7 145.9L353.0 140.6L365.3 135.2L377.6 129.9L389.9 124.5L402.2 119.2L414.5 113.8L426.8 108.5L439.1 103.2L451.4 97.8L463.7 92.5L476.0 87.1L488.3 81.8L500.6 76.4L512.9 71.1L525.2 65.7L537.5 60.4L549.8 55.1L562.1 49.7L574.4 44.4L586.7 39.0L599.0 33.7L611.3 28.3L623.6 23.0L635.9 17.6"/>
  <text class="t2" transform="translate(188 205) rotate(-23)">1 M☉</text>
  <path class="edge dash" d="M70.0 371.5L82.3 366.1L94.6 360.8L106.9 355.4L119.2 350.1L131.5 344.8L143.8 339.4L156.1 334.1L168.4 328.7L180.7 323.4L193.0 318.0L205.3 312.7L217.6 307.3L229.9 302.0L242.2 296.7L254.5 291.3L266.9 286.0L279.2 280.6L291.5 275.3L303.8 269.9L316.1 264.6L328.4 259.3L340.7 253.9L353.0 248.6L365.3 243.2L377.6 237.9L389.9 232.5L402.2 227.2L414.5 221.8L426.8 216.5L439.1 211.2L451.4 205.8L463.7 200.5L476.0 195.1L488.3 189.8L500.6 184.4L512.9 179.1L525.2 173.7L537.5 168.4L549.8 163.1L562.1 157.7L574.4 152.4L586.7 147.0L599.0 141.7L611.3 136.3L623.6 131.0L635.9 125.6L648.3 120.3L660.6 115.0L672.9 109.6"/>
  <text class="t2" transform="translate(350 243) rotate(-23)">10⁶ M☉</text>
  <path class="edge dash" d="M193.0 426.0L205.3 420.7L217.6 415.3L229.9 410.0L242.2 404.7L254.5 399.3L266.9 394.0L279.2 388.6L291.5 383.3L303.8 377.9L316.1 372.6L328.4 367.3L340.7 361.9L353.0 356.6L365.3 351.2L377.6 345.9L389.9 340.5L402.2 335.2L414.5 329.8L426.8 324.5L439.1 319.2L451.4 313.8L463.7 308.5L476.0 303.1L488.3 297.8L500.6 292.4L512.9 287.1L525.2 281.7L537.5 276.4L549.8 271.1L562.1 265.7L574.4 260.4L586.7 255.0L599.0 249.7L611.3 244.3L623.6 239.0L635.9 233.6L648.3 228.3L660.6 223.0L672.9 217.6"/>
  <text class="t2" transform="translate(406 327) rotate(-23)">10¹² M☉</text>
  <path class="s4" d="M70.0 411.6L704.0 411.6"/>
  <text class="t2" x="82" y="405">cosmological constant</text>
  <circle class="f1" cx="122.4" cy="141.3" r="5"/>
  <text class="t2" x="132" y="135">clocks on Earth</text>
  <circle class="f1" cx="219.6" cy="198.5" r="5"/>
  <text class="t2" x="230" y="211">Mercury</text>
  <circle class="f1" cx="338.9" cy="146.7" r="5"/>
  <text class="t2" x="349" y="161">Sun’s limb (light bending)</text>
  <circle class="f2" cx="358.3" cy="145.7" r="5"/>
  <text class="t2" x="356" y="132" text-anchor="end">Double Pulsar</text>
  <circle class="f2" cx="477.0" cy="206.1" r="5"/>
  <text class="t2" x="487" y="222">S2 at Sgr A*</text>
  <circle class="f2" cx="661.9" cy="125.8" r="5"/>
  <text class="t2" x="654" y="103" text-anchor="end">Sgr A* ring</text>
  <circle class="f2" cx="661.9" cy="183.0" r="5"/>
  <text class="t2" x="650" y="187" text-anchor="end">M87* ring</text>
  <circle class="f3" cx="661.9" cy="38.7" r="5"/>
  <text class="t2" x="654" y="58" text-anchor="end">GW250114</text>
  <circle class="f4" cx="304.1" cy="359.8" r="5"/>
  <text class="t2" x="292" y="364" text-anchor="end">Milky Way at the Sun</text>
  <text class="t2" transform="translate(690 223) rotate(-90)" text-anchor="middle">inside the horizon</text>
</svg>
<figcaption>Where gravity has been tested, by the depth of the potential and by the curvature (square root of the Kretschmann scalar). Dashed lines join systems of equal mass. Solar System tests (blue) are precise but weak on both axes. Black-hole imaging (orange) reaches strong potentials at tiny curvature, because the holes are huge; gravitational waves (green) reach both. Galaxies and cosmology (yellow) sit at curvatures far below anything tested locally, which is where dark matter and dark energy are inferred. The Planck curvature, about $10^{70}\ \text{m}^{-2}$, is some 80 decades above the top.</figcaption>
</figure>

## The Five Deep Dives

| Page | What it covers | Assumes |
|------|----------------|---------|
| [Tensor Formalism & the Field Equations](tensor-formalism.html) | Manifolds, metric, connection and covariant derivative, Riemann/Ricci tensors, geodesic deviation, Einstein–Hilbert action | [General Relativity](general-relativity.html) |
| [Black Holes](black-holes.html) | Schwarzschild, Reissner–Nordström and Kerr; horizons, ISCO and photon sphere, Penrose diagrams, thermodynamics, Hawking radiation, information paradox, observational status | Tensor Formalism |
| [Gravitational Waves](gravitational-waves.html) | Linearized gravity, TT gauge, quadrupole formula, binary inspiral and ringdown, interferometric detection | Tensor Formalism |
| [Relativistic Cosmology](cosmology.html) | FLRW metric, Friedmann equations, $\Lambda$CDM, cosmological horizons, de Sitter and anti-de Sitter, inflation | Tensor Formalism |
| [Toward Quantum Gravity](quantum-gravity.html) | Planck scale, non-renormalizability, string theory, loop quantum gravity, asymptotic safety, causal sets, holography | [Quantum Field Theory](../quantum-field-theory.html) |

```mermaid
graph TD
    GR["General Relativity<br/>(conceptual)"] --> TF["Tensor Formalism<br/>metric, curvature, field equations"]
    TF --> BH["Black Holes<br/>strong-field exact solutions"]
    TF --> GW["Gravitational Waves<br/>weak-field radiation"]
    TF --> COS["Cosmology<br/>homogeneous exact solutions"]
    BH -. "ringdown" .-> GW
    BH --> QG["Toward Quantum Gravity<br/>where the classical theory ends"]
    COS --> QG
    QFT["Quantum Field Theory"] --> QG
```

After Tensor Formalism the pages can be read in any order. Black Holes and Cosmology treat the two main families of exact solutions, isolated objects and the homogeneous universe. Gravitational Waves covers weak, changing fields. Toward Quantum Gravity takes up the places where the classical theory predicts its own breakdown.

## Conventions

Many formulas here use **geometric units** $G = c = 1$, in which mass, length and time share one dimension: $1\,M_\odot = 1.477\ \text{km} = 4.925\ \mu\text{s}$. The Schwarzschild factor is then $1 - 2M/r$ and not $1 - 2GM/rc^2$. To restore units, multiply each mass by $G/c^2$ to get a length or $G/c^3$ to get a time.

**Example.** A Schwarzschild black hole rings at $\omega = 0.3737/M$. For $M = 62.7\,M_\odot$, $M = 62.7\times4.925\ \mu\text{s} = 309\ \mu\text{s}$, so $f = 0.3737/(2\pi\times309\ \mu\text{s}) = 193$ Hz. Those are the mass of the GW250114 remnant and the tone it would have if it did not rotate. Its spin, 0.68 of the maximum, raises the frequency to about 270 Hz, received here at about 250 Hz after the cosmological redshift.

Signs follow Misner, Thorne & Wheeler (MTW), which is also the convention of Wald, Carroll, Hartle and Schutz.

| Choice | Used here (MTW) | Common alternative |
|--------|-----------------|--------------------|
| Metric signature | $(-,+,+,+)$, "mostly plus" | $(+,-,-,-)$, e.g. Landau–Lifshitz and most particle-physics texts |
| Index ranges | Greek $\mu,\nu = 0..3$; Latin $i,j = 1..3$ | Some texts put time last ($\mu = 1..4$) |
| Riemann tensor | $R^\rho{}_{\sigma\mu\nu} = \partial_\mu\Gamma^\rho_{\nu\sigma} - \partial_\nu\Gamma^\rho_{\mu\sigma} + \Gamma^\rho_{\mu\lambda}\Gamma^\lambda_{\nu\sigma} - \Gamma^\rho_{\nu\lambda}\Gamma^\lambda_{\mu\sigma}$ | Overall sign flipped in some older texts |
| Ricci tensor | $R_{\mu\nu} = R^\rho{}_{\mu\rho\nu}$ | Contraction on other index pairs (changes sign) |
| Field equations | $G_{\mu\nu} + \Lambda g_{\mu\nu} = 8\pi T_{\mu\nu}$ | $-8\pi$ with opposite Ricci sign |

Changing signature flips the sign of $g_{\mu\nu}$ and of every expression with an odd number of explicit metrics, but not the physics. When comparing formulas across references, check all three sign choices before suspecting an error.

## Key Equations

| Topic | Equation | Details |
|-------|----------|---------|
| Field equations | $G_{\mu\nu} + \Lambda g_{\mu\nu} = 8\pi T_{\mu\nu}$ | [Tensor Formalism](tensor-formalism.html) |
| Geodesic equation | $\ddot x^\mu + \Gamma^\mu_{\alpha\beta}\dot x^\alpha \dot x^\beta = 0$ | [Tensor Formalism](tensor-formalism.html) |
| Schwarzschild horizon | $r_s = 2M$; photon sphere $3M$; ISCO $6M$ | [Black Holes](black-holes.html) |
| Kerr horizons | $r_\pm = M \pm \sqrt{M^2 - a^2}$, $a = J/M \le M$ | [Black Holes](black-holes.html#the-kerr-solution) |
| Hawking temperature, entropy | $T_H = \hbar\kappa/2\pi$, $S = A/4\ell_P^2$ | [Black Holes](black-holes.html#black-hole-thermodynamics) |
| Quadrupole formula | $\bar h_{ij} = \dfrac{2}{r}\,\ddot I_{ij}(t - r)$ | [Gravitational Waves](gravitational-waves.html) |
| Friedmann equation | $H^2 = \dfrac{8\pi}{3}\rho - \dfrac{k}{a^2} + \dfrac{\Lambda}{3}$ | [Relativistic Cosmology](cosmology.html) |
| Planck length | $\ell_P = \sqrt{G\hbar/c^3} \approx 1.6\times10^{-35}\ \text{m}$ | [Toward Quantum Gravity](quantum-gravity.html) |

## Where the Field Stands (2026)

General relativity has passed every precision test to date. The open questions concern strong fields, cosmology and the quantum theory.

| Area | State of play, December 2026 |
|------|-----------------|
| Gravitational-wave astronomy | LIGO, Virgo and KAGRA ended their fourth observing run (O4) in November 2025. The catalogue released in May 2026 (GWTC-5.0, data to January 2025) lists 390 signals. GW250114, the loudest published event, confirmed the area theorem and at least two ringdown tones. Pulsar-timing arrays report 2–4σ evidence for a nanohertz background, probably from supermassive black-hole pairs. LISA, adopted by ESA in 2024, is planned for launch in 2035. |
| Weak-field tests | The LARES 2 satellite measured the Earth's frame dragging to about one part in a thousand (2026). |
| Black-hole imaging | The Event Horizon Telescope has imaged M87\* and Sagittarius A\*, including polarization, which in M87\* changed direction between 2017 and 2021. |
| Cosmology | Local measurements of the Hubble constant (73.5 ± 0.8 km/s/Mpc in a 2026 combination) disagree with the value inferred from the microwave background (67.4 ± 0.5) by more than 6σ. DESI's 2025 galaxy maps, combined with other data, preferred evolving dark energy at 2.8–4.2σ depending on the supernova sample; a recalibrated supernova sample published since lowers the top value to 3.2σ, which its authors call a weak preference. |
| Quantum gravity | No experimental signature. Theory centres on holography and the black-hole information problem; tabletop experiments to test whether gravity can entangle two masses are proposed but not yet done. |

## See also

- [General Relativity](general-relativity.html): the physical ideas and the classic tests.
- [Quantum Field Theory](../quantum-field-theory.html): needed for Hawking radiation and quantum gravity.
- [String Theory](../string-theory/): the most developed approach to quantum gravity.
- [Computational Physics](../computational-physics/): numerical methods, including those behind waveform models.
