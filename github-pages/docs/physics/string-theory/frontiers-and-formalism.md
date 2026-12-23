---
layout: docs
title: "String Theory: Criticisms & Research Frontiers"
description: "What string theory has not achieved, what current research is trying to do about it, and what experiments could see, as of December 2026."
permalink: /docs/physics/string-theory/frontiers-and-formalism.html
---

String theory is unfinished, contested, and influential out of proportion to its experimental support. This page sets out the criticisms and how well they hold up, the **landscape** of vacua and the **Swampland** program that tries to bound it, current work on quantum information and amplitudes, and what experiments have excluded or could still find. The physics being argued about is in [D-Branes, Dualities & M-Theory](dualities-and-branes.html).

## Criticisms and Challenges

### Lack of uniqueness

String theory was once hoped to be **unique**: a single consistent quantum gravity with no free parameters, from which the Standard Model would follow. Compactification ended that hope. The choice of internal manifold, of quantized fluxes through its cycles, and of wrapped branes produces an enormous number of consistent vacua. The often-quoted figure $\sim 10^{500}$ comes from early Type IIB flux counts; Taylor and Wang (2015) estimated that a single F-theory geometry supports on the order of $10^{272{,}000}$ flux vacua. No known dynamical principle selects the vacuum describing our universe.

### Predictivity and falsifiability

With so many vacua, critics argue that the framework can accommodate almost any low-energy observation after the fact. The sharpest version, associated with Lee Smolin and Peter Woit, is that a theory able to fit any data is not making risky predictions in Popper's sense. Appeals to **anthropic selection** (we observe a small cosmological constant because only such vacua contain observers) are to critics an admission that the parameters of nature cannot be predicted. Defenders reply that a multiverse makes statistical predictions, that the Swampland supplies falsifiable constraints, and that the framework has already been predictive in the sense of producing correct, checkable results in black-hole physics and quantum field theory. Philosophers of science (notably Richard Dawid) have framed the dispute as one over "non-empirical theory assessment". It remains unresolved and is as much about what counts as evidence as about physics.

### No non-perturbative definition

String theory is mostly defined **perturbatively**, as an asymptotic expansion in $g_s$ over worldsheet topologies around a fixed background. There is no complete **background-independent, non-perturbative** definition. M-theory, matrix models (BFSS, IKKT), string field theory, and AdS/CFT each provide non-perturbative definitions in special settings. AdS/CFT in fact defines quantum gravity with AdS asymptotics through a boundary field theory. None covers cosmological spacetimes like ours. This is a foundational gap, not merely unfinished computation.

### Distance from experiment

The conventional string scale is $10^{16}$–$10^{18}$ GeV, some $10^{12}$ to $10^{14}$ times beyond LHC energies, and characteristic stringy effects are suppressed by powers of $E/M_s$. There are loopholes (lowered string scales, cosmic strings, primordial gravitational waves, light axions), described [below](#experimental-signatures-and-phenomenology), but no string-specific signal has been observed.

<figure class="fig">
<svg viewBox="0 0 720 232" role="img" aria-label="Logarithmic ruler of lengths from the Planck length to a millimetre, marking the usual string scale, the reach of the LHC, the proton, the proposed dark dimension and the range over which Newtonian gravity has been tested.">
<defs><marker id="st-r1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <path class="axis" d="M50 150L680 150"/>
  <path class="axis" d="M68.8 146L68.8 154"/>
  <text x="68.8" y="173" class="t2" text-anchor="middle">10⁻³⁵ m</text>
  <path class="axis" d="M162.7 146L162.7 154"/>
  <text x="162.7" y="173" class="t2" text-anchor="middle">10⁻³⁰ m</text>
  <path class="axis" d="M256.7 146L256.7 154"/>
  <text x="256.7" y="173" class="t2" text-anchor="middle">10⁻²⁵ m</text>
  <path class="axis" d="M350.6 146L350.6 154"/>
  <text x="350.6" y="173" class="t2" text-anchor="middle">10⁻²⁰ m</text>
  <path class="axis" d="M444.5 146L444.5 154"/>
  <text x="444.5" y="173" class="t2" text-anchor="middle">10⁻¹⁵ m</text>
  <path class="axis" d="M538.5 146L538.5 154"/>
  <text x="538.5" y="173" class="t2" text-anchor="middle">10⁻¹⁰ m</text>
  <path class="axis" d="M632.4 146L632.4 154"/>
  <text x="632.4" y="173" class="t2" text-anchor="middle">10⁻⁵ m</text>
  <rect class="w1" x="87.6" y="128" width="37.6" height="22"/>
  <rect class="w3" x="594.8" y="128" width="37.6" height="22"/>
  <rect class="w2" x="643.4" y="128" width="26.6" height="22"/>
  <circle class="f1" cx="72.6" cy="150" r="5"/>
  <circle class="f2" cx="353.6" cy="150" r="5"/>
  <circle class="f4" cx="443.1" cy="150" r="5"/>
  <text x="52" y="60" class="th">Planck length</text>
  <path class="edge" d="M72.5 145L72.5 70"/>
  <text x="130" y="100" class="th">usual string scale</text>
  <path class="edge" d="M106.4 128L106.4 104"/>
  <text x="353.6" y="104" class="th" text-anchor="middle">LHC reach</text>
  <path class="edge" d="M353.6 144L353.6 110"/>
  <text x="443" y="128" class="t2" text-anchor="middle">proton</text>
  <text x="613.6" y="50" class="th" text-anchor="middle">“dark dimension”</text>
  <text x="613.6" y="67" class="t2" text-anchor="middle">0.1–10 µm</text>
  <path class="edge" d="M613.6 128L613.6 74"/>
  <text x="700" y="200" class="th" text-anchor="end">Newton’s law tested</text>
  <text x="700" y="217" class="t2" text-anchor="end">above 39 µm</text>
  <path class="edge" d="M656.8 154L656.8 186"/>
  <path class="edge" marker-start="url(#st-r1)" marker-end="url(#st-r1)" d="M131.2 200H347.6"/>
  <text x="239.4" y="220" class="t2" text-anchor="middle">12 to 14 orders of magnitude with no data</text>
</svg>
<figcaption>Where string theory could show up, by length. Colliders fall short of the usual string scale by a factor of about 10¹² or more. Gravity-only extra dimensions are a different matter: gravity has been measured only down to tens of micrometres, so a dimension of micron size is still allowed.</figcaption>
</figure>

### Common misconceptions

| Claim | Status |
|---|---|
| "String theory has been proven." | False. It has no confirmed experimental prediction. It is a mathematically consistent framework, not an established theory of nature. |
| "String theory has been ruled out." | Also false. Non-observation of supersymmetry at the LHC disfavours specific low-energy models but not the framework, whose supersymmetry-breaking scale is model-dependent. |
| "The extra dimensions are a mathematical trick." | They are physical but compact, and their geometry determines the observed particle physics. |
| "$10^{500}$ vacua means it predicts nothing." | The landscape is a genuine problem, but the Swampland program shows that many low-energy theories cannot arise, which yields constraints. |
| "Strings are made of something." | Strings are fundamental in the framework; different vibrational states of one string *are* different particles. At strong coupling, strings are not even the fundamental degrees of freedom (branes and M-theory are). |
| "It has had no impact." | AdS/CFT is standard in quantum field theory and quantum-information approaches to gravity; microstate counting gave the first statistical derivation of a black-hole entropy with the correct coefficient; mirror symmetry and related ideas reshaped parts of geometry. |

## The Landscape and the Swampland

The structural question of modern string theory is: *which low-energy effective field theories (EFTs) coupled to gravity can come from a consistent quantum gravity?*

```mermaid
flowchart LR
    EFT["Any EFT coupled to gravity<br/>(field content, couplings, potential)"] --> Q{"Has a consistent<br/>UV completion in<br/>quantum gravity?"}
    Q -->|"yes"| L["Landscape<br/>(string vacua)"]
    Q -->|"no"| S["Swampland<br/>(inconsistent despite looking fine at low energy)"]
    C["Swampland conjectures<br/>(no global symmetries, WGC, distance, dS, ...)"] -.->|"criteria"| Q
```

### The landscape

Distinct compactifications and flux choices produce distinct four-dimensional EFTs, each with its own gauge group, spectrum, and couplings. The **flux compactification** program (GKP 2002, KKLT 2003, the Large Volume Scenario 2005, and successors; see [Flux compactification](dualities-and-branes.html#flux-compactification)) shows how fluxes and non-perturbative effects stabilize moduli and, in some constructions, lift the vacuum energy to a small positive value. Whether such de Sitter vacua are under full control has been disputed since the first constructions, and sharply so since 2018. The most concrete examples to date are the explicit Type IIB orientifolds of McAllister, Moritz, Nally and Schachner (2024), which have KKLT-type de Sitter vacua in the leading-order effective theory. The authors themselves stop short of claiming solutions of string theory, because corrections in $\alpha'$ and $g_s$ are not all known.

### The Swampland program

The Swampland program (Vafa, 2005, and a large literature since) asks which EFTs can *never* be completed into quantum gravity. Its conjectures vary widely in how well they are supported:

| Conjecture | Statement (schematic) | Support / status |
|---|---|---|
| No global symmetries | Every exact symmetry in quantum gravity is gauged or broken | Strong: black-hole arguments; proved in AdS/CFT (Harlow–Ooguri, 2018) |
| Completeness | Every gauge charge allowed by the theory is carried by some state | Strong; closely tied to the above |
| Weak Gravity Conjecture | A $U(1)$ with coupling $g$ has a state with $q/m \geq$ that of an extremal black hole; in Planck units $m \lesssim g \, q \, M_{\text{Pl}}$ | Well supported in string examples; lattice and tower refinements |
| Distance Conjecture | A proper distance $d$ in moduli space brings down a tower with $m \sim m_0 \, e^{-\alpha d}$ | Holds in all known string examples; limits EFT validity at large field excursions |
| Emergent String Conjecture | Every infinite-distance limit is either a decompactification or a weakly coupled string limit | Supported by extensive checks in string compactifications |
| de Sitter Conjecture | $\lvert \nabla V \rvert / V \geq c / M_{\text{Pl}}$, $c = \mathcal{O}(1)$; refined versions allow unstable maxima | Speculative; in tension with KKLT-type constructions |
| Trans-Planckian Censorship | Modes that started below the Planck length never cross the Hubble horizon | Speculative; would forbid long-lived dS and strongly constrain inflation |

Two related statements appear often in current work. The **species scale** says that gravity becomes strongly coupled at $\Lambda_{\text{sp}} \sim M_{\text{Pl}}/\sqrt{N_{\text{sp}}}$ when there are $N_{\text{sp}}$ light species, so a light tower lowers the cutoff of the whole theory. The **AdS distance conjecture** ties a small cosmological constant to a light tower, $m \sim \lvert\Lambda\rvert^{\alpha}$.

**Example: the Distance Conjecture on a circle.** Compactify $D = d+1$ dimensions on a circle of radius $R$. The canonically normalized modulus is $\phi = \sqrt{(d-1)/(d-2)}\,\ln R$, and the Kaluza–Klein masses in $d$-dimensional Planck units scale as $R^{-(d-1)/(d-2)}$. Together these give $m \sim e^{-\alpha\phi}$ with $\alpha = \sqrt{(d-1)/(d-2)}$, or $\sqrt{3/2} \approx 1.22$ in four dimensions. An exponentially light tower at large field distance is therefore ordinary geometry; the conjecture is that *every* infinite direction behaves this way.

In display form, the de Sitter conjecture reads

$$\frac{\lvert \nabla V \rvert}{V} \geq \frac{c}{M_{\text{Pl}}} \qquad \text{or} \qquad \min \nabla_i \nabla_j V \leq -\frac{c'}{M_{\text{Pl}}^2} V.$$

If correct, the observed dark energy cannot be a cosmological constant in a stable vacuum and must instead be a slowly rolling field (quintessence) whose energy density decreases over time.

### Observational pressure

The Swampland program is the field's strongest bid to be falsifiable, and two recent developments give it contact with data:

- **Evolving dark energy.** DESI's second data release (DR2, March 2025), combined with CMB and supernova data, prefers dark energy with $w_0 > -1$ and $w_a < 0$ over a cosmological constant. The preference was 2.8, 3.8 or $4.2\sigma$ with the Pantheon+, Union3 or DESY5 supernovae. A recalibration of the last sample ("DES-Dovekie", published in 2026) lowered 4.2 to $3.2\sigma$; the authors call that a weak preference. Dark energy that dilutes with time is qualitatively what the de Sitter conjecture asks for, but the best fits cross into $w < -1$ at earlier times, which simple quintessence cannot do. The evidence is suggestive, depends on the data set, and is not a detection.
- **The dark dimension.** Montero, Vafa and Valenzuela (2022) combined the Distance Conjecture with the observed dark-energy scale to argue for a single extra dimension of size $\ell \sim \lambda\,\Lambda^{-1/4}$ with $\lambda$ estimated at $10^{-3}$ to $10^{-1}$. Since $\Lambda^{1/4} \approx 2.3$ meV corresponds to a length of about 90 μm, that means roughly 0.1 to 10 μm, with a higher-dimensional gravity scale around $10^9$–$10^{10}$ GeV. It predicts departures from Newton's law just below present reach: torsion-balance experiments exclude gravitational-strength Yukawa forces with range above 38.6 μm (Lee et al., 2020). Its tower of Kaluza–Klein gravitons is also a dark-matter candidate.

<figure class="fig">
<svg viewBox="0 0 720 310" role="img" aria-label="Best-fit dark energy equation of state against redshift for three supernova samples combined with DESI and CMB data. All three start above minus one today and cross below it at redshift about 0.35 to 0.45.">
  <path class="grid" d="M80 35L620 35"/>
  <text x="72" y="39" class="t2" text-anchor="end">−0.6</text>
  <path class="grid" d="M80 79L620 79"/>
  <text x="72" y="83" class="t2" text-anchor="end">−0.8</text>
  <path class="axis" d="M80 123L620 123"/>
  <text x="72" y="127" class="t2" text-anchor="end">−1.0</text>
  <path class="grid" d="M80 167L620 167"/>
  <text x="72" y="171" class="t2" text-anchor="end">−1.2</text>
  <path class="grid" d="M80 211L620 211"/>
  <text x="72" y="215" class="t2" text-anchor="end">−1.4</text>
  <path class="grid" d="M80 255L620 255"/>
  <text x="72" y="259" class="t2" text-anchor="end">−1.6</text>
  <text x="80" y="275" class="t2" text-anchor="middle">0</text>
  <text x="215" y="275" class="t2" text-anchor="middle">0.5</text>
  <text x="350" y="275" class="t2" text-anchor="middle">1</text>
  <text x="485" y="275" class="t2" text-anchor="middle">1.5</text>
  <text x="620" y="275" class="t2" text-anchor="middle">2</text>
  <path class="s1" d="M80 87.4L93.5 93.9L107 99.8L120.5 105.2L134 110.1L147.5 114.6L161 118.8L174.5 122.7L188 126.3L201.5 129.7L215 132.8L228.5 135.8L242 138.5L255.5 141.1L269 143.5L282.5 145.8L296 148L309.5 150L323 152L336.5 153.8L350 155.6L363.5 157.2L377 158.8L390.5 160.3L404 161.8L417.5 163.1L431 164.5L444.5 165.7L458 166.9L471.5 168.1L485 169.2L498.5 170.3L512 171.3L525.5 172.3L539 173.2L552.5 174.2L566 175L579.5 175.9L593 176.7L606.5 177.5L620 178.3"/>
  <text x="628" y="174">Pantheon+</text>
  <path class="s2" d="M80 49.7L93.5 61.2L107 71.5L120.5 81L134 89.7L147.5 97.7L161 105.1L174.5 111.9L188 118.3L201.5 124.2L215 129.7L228.5 134.8L242 139.7L255.5 144.2L269 148.5L282.5 152.5L296 156.3L309.5 159.9L323 163.3L336.5 166.6L350 169.6L363.5 172.6L377 175.3L390.5 178L404 180.5L417.5 183L431 185.3L444.5 187.5L458 189.6L471.5 191.7L485 193.6L498.5 195.5L512 197.3L525.5 199L539 200.7L552.5 202.3L566 203.9L579.5 205.4L593 206.9L606.5 208.3L620 209.6"/>
  <text x="628" y="219.6">Union3</text>
  <path class="s3" d="M80 79.7L93.5 87.2L107 94.1L120.5 100.3L134 106.1L147.5 111.3L161 116.2L174.5 120.7L188 124.9L201.5 128.8L215 132.5L228.5 135.9L242 139.1L255.5 142.1L269 144.9L282.5 147.5L296 150.1L309.5 152.4L323 154.7L336.5 156.8L350 158.9L363.5 160.8L377 162.6L390.5 164.4L404 166.1L417.5 167.7L431 169.2L444.5 170.7L458 172.1L471.5 173.4L485 174.7L498.5 175.9L512 177.1L525.5 178.3L539 179.4L552.5 180.5L566 181.5L579.5 182.5L593 183.4L606.5 184.4L620 185.3"/>
  <text x="628" y="193">DES-Dovekie</text>
  <text x="610" y="116" class="t2" text-anchor="end">cosmological constant, w = −1</text>
  <text x="350" y="297" text-anchor="middle">redshift z</text>
  <text x="80" y="20" class="t2">equation of state w(z)</text>
  <text x="336.5" y="83.4" class="t2">quintessence allowed above the line</text>
  <text x="93.5" y="215.4" class="t2">below: phantom,</text>
  <text x="93.5" y="231.4" class="t2">no single canonical scalar</text>
</svg>
<figcaption>Central values of the fit w(z) = w₀ + wₐ z/(1 + z) to DESI DR2 and CMB data with each of three supernova samples (errors not drawn; they are large at high z). All prefer w &gt; −1 today, as a rolling field would give, but all cross into w &lt; −1 near z ≈ 0.4, which the simplest rolling field cannot do.</figcaption>
</figure>

## Holography and Quantum Information

The most productive frontier grows out of the [AdS/CFT correspondence](dualities-and-branes.html#adscft-correspondence) (precise dictionary: [Graduate Formalism](string-theory-formalism.html#adscft-correspondence)). Its main lesson is that bulk geometry is encoded in the entanglement of the boundary theory.

### Spacetime from entanglement

The **Ryu–Takayanagi formula** equates the entropy of a boundary region with the area of a bulk surface, $S_A = \text{Area}(\gamma_A)/4G_N$. Its quantum-corrected version, applied to an evaporating black hole, yields **islands** and a radiation entropy that obeys the unitary **Page curve**. Both are worked through on [QFT Frontiers](../qft-frontiers.html#entanglement-black-holes-and-islands).

Two consequences matter here. Van Raamsdonk (2010) observed that lowering the entanglement between two halves of the boundary shrinks the surface dividing the bulk, until the bulk pinches off: without entanglement there is no connected space. Maldacena and Susskind's **ER = EPR** (2013) reads the same fact in the other direction, with entangled black holes joined by a non-traversable wormhole.

### Operator algebras

Since 2022, work by Witten, Chandrasekaran, Longo, Penington and others has recast these results in the language of **von Neumann algebras**. In quantum field theory the algebra of observables in a region is of Type III, which has no well-defined entropy; including gravitational dressing turns it into a Type II algebra that does. Chandrasekaran, Penington, and Witten (2022) showed that the entropy of semiclassical states in this algebra equals the **generalized entropy** of the horizon, giving a derivation of the QES prescription and the generalized second law without replica tricks; later work extended this to general Killing horizons including de Sitter space.

### Error correction, tensor networks, and complexity

- **Holographic quantum error correction.** Bulk operators in the interior can be reconstructed from several different boundary regions, exactly as a logical qubit is protected in an error-correcting code (Almheiri, Dong, Harlow, 2015). Toy models such as the HaPPY code realize this with tensor networks.
- **Tensor networks.** MERA and related networks give discrete models of bulk geometry emerging from boundary entanglement.
- **Complexity.** The growth of the black-hole interior long after thermalization is proposed to be dual to the growth of the quantum computational complexity of the boundary state ("complexity = volume", "complexity = action"); the "complexity = anything" proposals (2021–22) showed that a broad class of bulk observables share this behaviour.
- **Low-dimensional models.** The SYK model and Jackiw–Teitelboim gravity provide solvable settings where many of these ideas can be checked exactly.

### Beyond AdS

Our universe is not asymptotically anti-de Sitter, so extending holography is a major program:

- **dS/CFT** proposes a dual for de Sitter space as a non-unitary Euclidean CFT at future infinity; it is far less developed than AdS/CFT.
- **Flat-space and celestial holography** recast four-dimensional scattering amplitudes as correlators of a two-dimensional **celestial CFT** on the celestial sphere, organized by the infinite-dimensional BMS asymptotic symmetries of flat spacetime; Carrollian holography is a related approach at null infinity.

## The Amplitudes Program

String theory began as a formula for a scattering amplitude (Veneziano, 1968), and the modern **amplitudes program** has made the computation of amplitudes a frontier in its own right. Its central discovery is that gauge-theory and gravity amplitudes have structure invisible in Feynman-diagram expansions. The field-theory side is covered on [QFT Frontiers](../qft-frontiers.html#the-modern-amplitudes-program); the string-related threads are:

- **Closed strings are open strings squared.** The KLT relations factorize tree-level closed-string amplitudes into sums of products of open-string ones. Their low-energy limit is the statement that gravity amplitudes are gauge amplitudes squared, the origin of the **double copy**.
- **Scattering equations and ambitwistor strings.** The CHY formulas express tree amplitudes as integrals localized on solutions of the scattering equations in any dimension; ambitwistor strings give these a worldsheet origin.
- **Rigidity of string amplitudes.** Bootstrap studies ask whether string amplitudes are the unique consistent deformation of field theory with an infinite tower of higher-spin states. Cheung, Hillman and Remmen (2024) derived the Veneziano and Virasoro–Shapiro amplitudes, spectrum included, from very soft high-energy behaviour plus conditions on the zeros of the amplitude. Arkani-Hamed, Cheung, Figueiredo and Remmen (2024) showed that consistent factorization with many external particles excludes several proposed deformations.
- **Calabi–Yau periods in black-hole scattering.** Amplitude and worldline methods now reach fifth post-Minkowskian order for two black holes in general relativity. Driesse and collaborators (*Nature*, 2025) found that periods of Calabi–Yau threefolds, the geometry of string compactification, appear in the radiated energy, although no string theory went in.

## Experimental Signatures and Phenomenology

Direct production of strings or their excited states requires energies near $M_s$, which is expected to be far beyond any accelerator. **String phenomenology** looks instead for low-energy traces of specific constructions and for scenarios in which the relevant scale is lowered.

| Channel | What would be seen | Requires | Status (December 2026) |
|---|---|---|---|
| Collider resonances | Kaluza–Klein gravitons, string Regge excitations, microscopic black holes | String or higher-dimensional Planck scale near a TeV | Not seen at the LHC; TeV-scale scenarios pushed to several TeV |
| Supersymmetry | Superpartners with missing-energy signatures | Low-scale SUSY breaking | Not seen; natural weak-scale SUSY strongly constrained |
| Cosmic superstrings | Gravitational-wave bursts and background, lensing | Brane inflation or similar | Bounded by CMB, LIGO–Virgo–KAGRA, pulsar timing |
| Primordial gravitational waves | CMB B-mode polarization, tensor-to-scalar ratio $r$ | High-scale / large-field inflation | $r_{0.05} < 0.036$ (95%, BICEP/Keck 2021) |
| Non-Gaussianity | Equilateral bispectrum | DBI-type inflation | Constrained by Planck; no detection |
| Axions and moduli | Axion-like particles, fifth forces, dark matter | Light fields from compactification | Active searches; no detection |
| Short-range gravity | Deviations from inverse-square law | Large or "dark" extra dimension | No new gravitational-strength force above 38.6 μm |
| Dark energy evolution | $w(z) \neq -1$ | Quintessence-like vacuum (Swampland) | $2.8\text{–}3.8\sigma$ hint, depending on supernova sample |

### Collider signatures

Direct collider tests rely on lowering the fundamental scale:

- **Large extra dimensions (ADD)** and **warped extra dimensions (Randall–Sundrum)** can bring the higher-dimensional gravity scale toward the TeV range. The LHC could then produce **Kaluza–Klein resonances**, massive copies of the graviton and other fields. In a flat extra dimension they are evenly spaced by the inverse radius; in the warped case their masses follow the zeros of a Bessel function. A KK graviton would appear as a spin-2 resonance in dilepton or diphoton spectra.
- **String Regge excitations** would appear as resonances with

  $$M_n^2 = \frac{n}{\alpha'} = n \, M_s^2, \qquad n = 1, 2, 3, \dots,$$

  observable only if $M_s$ is near the TeV scale.
- **Microscopic black holes** could form if the true Planck scale were at TeV energies, decaying into high-multiplicity final states.

ATLAS and CMS have seen none of these. For string resonances decaying to jet pairs, CMS excludes masses below 7.9 TeV with the full Run 2 data. This constrains low-string-scale scenarios but says nothing about Planck-scale string physics. Run 3 ended in mid-2026 and Long Shutdown 3 has begun; the High-Luminosity LHC is scheduled to start in June 2030 and will extend the mass reach modestly.

### Supersymmetry

Realistic string compactifications usually contain supersymmetry at some scale, and low-scale supersymmetry was long regarded as the most likely link to experiment. Its classic signature is missing transverse momentum carried away by a stable lightest superpartner (also a dark-matter candidate), together with jets or leptons. In simplified models, LHC limits on gluinos now reach about 2 TeV, strongly constraining "natural" weak-scale supersymmetry. Split or high-scale supersymmetry remains viable, and string theory does not predict the breaking scale, so the null results neither support nor falsify the framework.

### Cosmic superstrings

Fundamental strings and D-strings stretched to cosmological size at the end of brane inflation could survive as a network of **cosmic superstrings**. Their gravitational effects are set by the dimensionless tension $G\mu$, typically in the range

$$G\mu \sim 10^{-12} - 10^{-6}$$

in brane-inflation models (Copeland, Myers, Polchinski, 2004). They differ from field-theory cosmic strings by a **reconnection probability** $p < 1$ and by $(p,q)$ junctions, which increase the density of the network. Signatures include lensing, CMB discontinuities, and gravitational waves from cusps and kinks on loops, seen as a stochastic background plus bursts. (The [string lab](./) shows how unequal left- and right-moving modes produce cusps.) CMB data bound $G\mu \lesssim 10^{-7}$, and LIGO–Virgo–KAGRA and pulsar-timing searches constrain large parts of the remaining range, with limits that depend on the loop-distribution model. In 2023, pulsar-timing arrays (NANOGrav 15-year data, with EPTA, PPTA, and CPTA) reported evidence at roughly $3\text{–}4\sigma$ for a nanohertz gravitational-wave background. It is consistent with a population of supermassive black-hole binaries, the leading interpretation; cosmic-string networks (notably metastable strings) can also fit the spectrum, so future pulsar-timing and space-based detectors (LISA) are a realistic, if uncertain, discovery channel.

### Primordial gravitational waves and inflation

Inflation is the natural meeting point of string theory and cosmology. A string inflation model must stabilize the moduli while supporting a long slow-roll phase, a stringent requirement that the Swampland conjectures sharpen. Leading constructions:

- **Brane inflation**: the inflaton is the distance between a brane and an antibrane, and inflation ends in their annihilation (often producing cosmic superstrings).
- **DBI inflation**: a non-canonical kinetic term inherited from brane dynamics produces large **equilateral non-Gaussianity**, which CMB data constrain.
- **Axion monodromy**: a mechanism for large-field inflation that predicts an observable tensor-to-scalar ratio $r$ and possibly oscillations in the primordial spectrum.
- **Kähler-moduli (fibre) inflation**: inflation along a stabilized volume direction in the Large Volume Scenario, typically with small to intermediate $r$.

The cleanest observable is $r$, the amplitude of primordial gravitational waves imprinted as B-mode polarization of the CMB. The **Lyth bound** ties an observable $r$ to a super-Planckian inflaton excursion,

$$\frac{\Delta\phi}{M_{\text{Pl}}} \gtrsim \left( \frac{r}{0.01} \right)^{1/2},$$

the regime restricted by the Distance Conjecture. A detection of $r \gtrsim 0.01$ would therefore put pressure on the Swampland program while being compatible with axion monodromy.

The strongest single result remains the BICEP/Keck 2018-season analysis (published 2021), $r_{0.05} < 0.036$ at 95% confidence; combinations with Planck, ACT and SPT data give similar numbers. The Simons Observatory is observing now. Its 2025 forecast for six small telescopes, all due by 2027, is $\sigma(r) \approx 1.2 \times 10^{-3}$. Beyond that, plans have contracted: DOE and NSF withdrew support for CMB-S4 in July 2025, and the Japanese-led LiteBIRD satellite was redesigned and its launch target moved to fiscal year 2036.

### Indirect and low-energy predictions

String constructions also make qualitative claims that low-energy experiments can probe:

- **Gauge-coupling unification** from embedding the Standard Model in a larger structure, shared with (and sharpened by) supersymmetric GUTs.
- **Patterns of Yukawa couplings** determined by the geometry of the internal manifold and brane intersections.
- **The axiverse**: compactifications generically contain many axion-like particles over a wide mass range (Arvanitaki et al., 2010), targets for haloscopes, black-hole superradiance, and CMB birefringence searches.
- **Light moduli** that could mediate fifth forces or violate the equivalence principle, constrained by torsion-balance and satellite tests.

None is uniquely stringy, but together they form the realistic interface between the framework and experiment.

## Open Problems

| Problem | Why it matters | Current approaches |
|---|---|---|
| Non-perturbative, background-independent definition | Needed to answer "what is string theory?" outside special backgrounds | Matrix models, string field theory, holography |
| Microscopic mechanism of information release | Islands reproduce the Page curve but do not explain the dynamics | Replica wormholes, operator algebras, fuzzballs, SYK and JT models |
| de Sitter space and dark energy | Our universe is accelerating; controlled dS vacua are contested | Explicit KKLT/LVS constructions, Swampland conjectures, dS holography, DESI and Euclid data |
| Holography for our universe | AdS/CFT does not apply to cosmology | dS/CFT, celestial and Carrollian holography |
| Realistic, fully stabilized vacua reproducing the Standard Model | The link between the framework and observed physics | F-theory GUTs, heterotic and intersecting-brane models, machine-learning searches of the landscape |
| Mathematical structure | String theory repeatedly predicts deep results in mathematics | Topological modular forms and anomalies, derived categories and D-brane stability, moonshine |

## Further Reading

### Criticisms and philosophy
1. Smolin, *The Trouble with Physics* (2006)
2. Woit, *Not Even Wrong* (2006)
3. Dawid, *String Theory and the Scientific Method* (2013)
4. Conlon, *Why String Theory?* (2015)

### Landscape and Swampland
1. Susskind, *The Anthropic Landscape of String Theory* (2003)
2. Vafa, *The String Landscape and the Swampland* (2005)
3. Taylor & Wang, *The F-theory Geometry with Most Flux Vacua* (2015)
4. Palti, *The Swampland: Introduction and Review* (2019)
5. Montero, Vafa & Valenzuela, *The Dark Dimension and the Swampland* (2022)
6. McAllister, Moritz, Nally & Schachner, *Candidate de Sitter Vacua* (2024)

### Holography and quantum information
1. Ryu & Takayanagi, *Holographic Derivation of Entanglement Entropy from AdS/CFT* (2006)
2. Van Raamsdonk, *Building up Spacetime with Quantum Entanglement* (2010)
3. Harlow, *TASI Lectures on the Emergence of Bulk Physics in AdS/CFT* (2018)
4. Almheiri, Hartman, Maldacena, Shaghoulian & Tajdini, *The Entropy of Hawking Radiation* (review, 2020)
5. Chandrasekaran, Penington & Witten, *Large N Algebras and Generalized Entropy* (2022)

### Amplitudes
1. Elvang & Huang, *Scattering Amplitudes in Gauge Theory and Gravity* (2015)
2. Arkani-Hamed & Trnka, *The Amplituhedron* (2013)
3. Bern, Carrasco, Chiodaroli, Johansson & Roiban, *The Duality Between Color and Kinematics and its Applications* (review, 2019)
4. Arkani-Hamed, Cheung, Figueiredo & Remmen, *Multiparticle Factorization and the Rigidity of String Theory* (2024)
5. Cheung, Hillman & Remmen, *Bootstrap Principle for the Spectrum and Scattering of Strings* (2024)
6. Driesse et al., *Emergence of Calabi–Yau Manifolds in High-Precision Black-Hole Scattering* (2025)

### Phenomenology and cosmology
1. Ibáñez & Uranga, *String Theory and Particle Physics* (2012)
2. Baumann & McAllister, *Inflation and String Theory* (2015)
3. Copeland, Myers & Polchinski, *Cosmic F- and D-strings* (2004)
4. Arvanitaki et al., *String Axiverse* (2010)
5. DESI Collaboration, *DESI DR2 Results II: Measurements of Baryon Acoustic Oscillations and Cosmological Constraints* (2025)
6. DES Collaboration, reanalysis with the Dovekie supernova calibration, arXiv:2511.07517 (2025)
7. Lee et al., *New Test of the Gravitational 1/r² Law at Separations down to 52 μm* (2020)

## See also

- [D-Branes, Dualities & M-Theory](dualities-and-branes.html): branes, dualities, compactification and holography.
- [QFT Frontiers](../qft-frontiers.html): amplitudes, the conformal bootstrap and the Page curve.
- [Toward Quantum Gravity](../relativity/quantum-gravity.html): string theory alongside other approaches.
- [Cosmology](../relativity/cosmology.html): inflation, dark energy and the CMB.
