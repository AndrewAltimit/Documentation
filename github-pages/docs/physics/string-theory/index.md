---
layout: docs
title: String Theory
description: "Why replacing particles with vibrating strings leads to gravity, extra dimensions and exactly five supersymmetric theories in ten dimensions."
permalink: /docs/physics/string-theory/
---

**String theory** replaces the point particles of quantum field theory with one-dimensional objects, **strings**. There is one kind of string; its different vibrations look, from far away, like different particles. One vibration of a closed loop is always a massless spin-2 particle, and a massless spin-2 particle is a **graviton**, so a quantum theory of strings is automatically a quantum theory of gravity. Quantum consistency then fixes the number of spacetime dimensions (26 for the bosonic string, 10 for the superstring) and leaves five supersymmetric theories in ten dimensions, now understood as limits of a single framework called **M-theory**.

No experiment has tested a prediction specific to string theory. Its established impact so far is on mathematics, black-hole physics and, through holography, quantum field theory.

This page takes you from the classical string to the five theories. Try the string first: everything below is about what happens when these motions are quantized.

{% include lab.html id="string-modes" title="A vibrating relativistic string" caption="Exact motions of a free string in its rest frame, drawn with colour for speed. Pick a closed string with modes 1 and 1: opposite senses give a circle that collapses and re-expands with no spin, the same sense gives a spinning folded rod with the largest spin its mass allows. Unequal modes make cusps, points that reach the speed of light. The right panel places the same motion in the quantum spectrum; the lightest non-tachyonic closed state, with spin 2 and zero mass, is the graviton. (A massless state has no rest frame, so for level 1 the picture shows the mode shape only.)" %}

## Reading Order

| Page | Covers |
|---|---|
| This page | One string, classical then quantum; the superstring; the five theories |
| [D-Branes, Dualities & M-Theory](dualities-and-branes.html) | D-branes, T- and S-duality, M-theory, compactification, AdS/CFT, black-hole entropy |
| [Graduate Formalism](string-theory-formalism.html) | Worldsheet conformal field theory, BRST, the RNS and Green–Schwarz strings, topological strings |
| [Criticisms & Research Frontiers](frontiers-and-formalism.html) | Landscape and Swampland, experimental status, the debate over scientific status |

## Motivation

General relativity and quantum field theory are each extremely well tested, but they do not combine naively. Quantizing the metric as a field around flat space gives a theory whose coupling, Newton's constant $G$, has mass dimension $-2$ in four dimensions; each additional loop brings more powers of energy, and the divergences cannot be absorbed into finitely many parameters. Perturbative quantum gravity is therefore **non-renormalizable**: it works as an effective field theory below the Planck scale $M_{\text{Pl}} \approx 1.2 \times 10^{19}$ GeV but says nothing about what happens above it.

String theory addresses this by changing the objects that interact. A point particle traces a **worldline**; a string traces a two-dimensional **worldsheet**. In a Feynman diagram, particles meet at a vertex, a sharp point where the short-distance divergences originate. A string interaction is a smooth surface (the "pair of pants" below) with no such point. High-energy string scattering is correspondingly soft: fixed-angle amplitudes fall off exponentially with energy squared, and the ultraviolet divergences of point-particle gravity are absent from the perturbation series.

<figure class="fig">
<svg viewBox="0 0 720 255" role="img" aria-label="Left: three particle worldlines meeting at one vertex. Right: two closed-string tubes merging smoothly into one, with two different time slices drawn across the junction.">
<defs><marker id="st-t1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <path class="edge" marker-end="url(#st-t1)" d="M60 205L60 50"/>
  <text x="60" y="40" class="t2" text-anchor="middle">time</text>
  <path class="s1" d="M110 205L190 125M270 205L190 125M190 125V40"/>
  <circle class="f2" cx="190" cy="125" r="6"/>
  <text x="206" y="129" class="t2">interaction point</text>
  <text x="190" y="240" class="th" text-anchor="middle">Particles: worldlines meet at a point</text>
  <path class="w1" d="M420 205C420 130 478 110 478 45L548 45C548 110 640 130 640 205L572 205C572 140 488 140 488 205Z"/>
  <ellipse class="w1" cx="513" cy="45" rx="35" ry="8"/>
  <ellipse class="w1" cx="454" cy="205" rx="34" ry="8"/>
  <ellipse class="w1" cx="606" cy="205" rx="34" ry="8"/>
  <path class="s2 dash" d="M450 157Q530 172 610 157"/>
  <path class="s3 dash" d="M442 180Q530 130 625 143"/>
  <text x="655" y="160" class="t2">slice A</text>
  <text x="655" y="138" class="t2">slice B</text>
  <text x="530" y="240" class="th" text-anchor="middle">Strings: one smooth surface</text>
</svg>
<figcaption>Two objects joining into one. For particles every observer agrees on the interaction event. For strings, observers in relative motion slice the surface differently (A and B) and disagree about where and when the strings joined, so there is no special point where a coupling could sit and diverge.</figcaption>
</figure>

The second reason string theory is taken seriously is that gravity is not put in by hand. The closed string always contains a massless symmetric spin-2 state, and consistency of the string propagating in a curved background requires, at leading order in $\alpha'$, that the background obey Einstein's equations. Gauge fields, chiral fermions, and supersymmetry arise from the same structure.

### Historical development

| Year | Development |
|---|---|
| 1968 | Veneziano writes a scattering amplitude with the Regge behaviour seen in hadron physics |
| 1970 | Nambu, Nielsen, and Susskind interpret it as the scattering of relativistic strings |
| 1971 | Ramond, Neveu, and Schwarz add worldsheet fermions, the precursor of the superstring |
| 1974 | Scherk–Schwarz and Yoneya identify the massless spin-2 state as the graviton; strings are recast as a theory of gravity. QCD displaces string models of hadrons |
| 1984 | Green and Schwarz show anomaly cancellation for gauge group $SO(32)$ ("first superstring revolution") |
| 1985 | Heterotic string (Gross, Harvey, Martinec, Rohm); Calabi–Yau compactification (Candelas, Horowitz, Strominger, Witten) |
| 1995 | Witten proposes M-theory; Polchinski identifies D-branes as carriers of Ramond–Ramond charge ("second revolution") |
| 1996 | Strominger and Vafa count black-hole microstates with D-branes |
| 1997 | Maldacena proposes the AdS/CFT correspondence |
| 2003 | KKLT construction of de Sitter vacua; the "landscape" enters the debate |
| 2006 | Ryu–Takayanagi formula ties entanglement entropy to bulk geometry |
| 2019 | Island / quantum-extremal-surface computations reproduce the Page curve of an evaporating black hole |

## Strings and Scales

A string is characterized by a single dimensionful parameter, the **Regge slope** $\alpha'$, equivalently the **string tension** $T$ or the **string length** $\ell_s$ (natural units, $\hbar = c = 1$):

$$T = \frac{1}{2\pi\alpha'}, \qquad \ell_s = \sqrt{\alpha'}, \qquad M_s = \frac{1}{\sqrt{\alpha'}}.$$

A second parameter, the **string coupling** $g_s$, controls interactions. It is not a free input: it is the expectation value of a dynamical scalar, the dilaton, $g_s = e^{\langle \phi \rangle}$.

Strings come in two topologies:

- **Closed strings** are loops. Their spectrum always contains the graviton.
- **Open strings** have two endpoints. Their massless states include gauge bosons, and the endpoints may be confined to hypersurfaces called **D-branes**.

Every consistent string theory contains closed strings, because two open-string endpoints can join.

### How large is a string?

The string scale is often quoted as "about the Planck length, $10^{-35}$ m", but the two are related through the coupling and the volume of any extra dimensions. For a ten-dimensional theory compactified on a six-dimensional space of volume $V_6$, the four-dimensional Planck mass satisfies, up to numerical factors,

$$M_{\text{Pl}}^2 \sim \frac{M_s^8 \, V_6}{g_s^2}.$$

With $g_s \lesssim 1$ and $V_6 \sim \ell_s^6$ this gives $M_s$ within one or two orders of magnitude of $M_{\text{Pl}}$, the conventional expectation. Large volumes, strongly warped geometries, or very small $g_s$ can lower $M_s$ substantially, in principle as far as the TeV scale; collider and gravity experiments constrain those scenarios (see [experimental signatures](frontiers-and-formalism.html#experimental-signatures-and-phenomenology)).

| Scale | Length | Energy |
|---|---|---|
| Planck length $\ell_P = \sqrt{\hbar G / c^3}$ | $1.6 \times 10^{-35}$ m | $1.2 \times 10^{19}$ GeV |
| String length $\ell_s$ (conventional) | $\sim 10^{-34}$ – $10^{-32}$ m | $\sim 10^{16}$ – $10^{18}$ GeV |
| LHC resolution | $\sim 10^{-20}$ m | $\sim 10^{4}$ GeV |
| Proton radius | $0.84 \times 10^{-15}$ m | $\sim 0.2$ GeV |

## Classical String Theory

### Worldsheets

As it moves, a string sweeps out a worldsheet parametrized by a time-like coordinate $\tau$ and a space-like coordinate $\sigma$. The embedding functions $X^\mu(\tau, \sigma)$ describe where each point of the string sits in $D$-dimensional spacetime.

<figure class="fig">
<svg viewBox="0 0 720 262" role="img" aria-label="A point particle traces a worldline, an open string traces a strip, a closed string traces a tube.">
<defs><marker id="st-t2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <path class="edge" marker-end="url(#st-t2)" d="M40 200L40 45"/>
  <text x="40" y="35" class="t2" text-anchor="middle">time</text>
  <path class="s1" d="M130 205C108 160 156 115 130 75S142 48 136 40"/>
  <circle class="f1" cx="130" cy="205" r="4"/>
  <path class="w1" d="M285 205C268 150 308 100 296 40L410 40C427 100 387 150 422 205Q354 185 285 205Z"/>
  <path class="s2 dash" d="M289 145Q350 124 399 145M300 92Q360 72 415 92"/>
  <path class="s1" d="M285 205C268 150 308 100 296 40M422 205C387 150 427 100 410 40"/>
  <path class="w1" d="M536 200C524 150 572 100 560 45L642 45C654 100 676 150 652 200A58 11 0 0 1 536 200Z"/>
  <ellipse class="w1" cx="601" cy="45" rx="41" ry="8"/>
  <ellipse class="s2 dash" cx="605" cy="122" rx="55" ry="10"/>
  <text x="130" y="232" class="th" text-anchor="middle">Point particle</text>
  <text x="130" y="250" class="t2" text-anchor="middle">worldline</text>
  <text x="354" y="232" class="th" text-anchor="middle">Open string</text>
  <text x="354" y="250" class="t2" text-anchor="middle">strip; edges are the endpoints</text>
  <text x="596" y="232" class="th" text-anchor="middle">Closed string</text>
  <text x="596" y="250" class="t2" text-anchor="middle">tube</text>
</svg>
<figcaption>The history of an object with one more dimension than a point. Dashed curves are slices of constant τ: the string at one instant.</figcaption>
</figure>

### Nambu–Goto and Polyakov actions

The natural action for a relativistic string is proportional to the area of its worldsheet, the direct analogue of a point particle's action being proportional to proper time. This is the **Nambu–Goto action**:

$$S_{\text{NG}} = -T \int d\tau \, d\sigma \, \sqrt{-\det h_{ab}}, \qquad h_{ab} = \partial_a X^\mu \, \partial_b X^\nu \, \eta_{\mu\nu},$$

where $h_{ab}$ is the metric induced on the worldsheet. Classical strings therefore sweep out surfaces of extremal area.

The square root makes quantization awkward. The **Polyakov action** introduces an independent worldsheet metric $\gamma_{ab}$ and is classically equivalent (eliminating $\gamma_{ab}$ by its equation of motion returns $S_{\text{NG}}$):

$$S_{\text{P}} = -\frac{T}{2} \int d^2\sigma \, \sqrt{-\gamma} \, \gamma^{ab} \, \partial_a X^\mu \, \partial_b X^\nu \, \eta_{\mu\nu}.$$

$S_{\text{P}}$ is a two-dimensional field theory of $D$ free scalars $X^\mu$ coupled to 2D gravity. It has three symmetries:

| Symmetry | Acts on | Role |
|---|---|---|
| Spacetime Poincaré | $X^\mu$ | Global symmetry of the target space |
| Worldsheet diffeomorphisms | $\sigma^a$ | Reparametrization gauge redundancy |
| Weyl rescaling $\gamma_{ab} \to e^{2\omega} \gamma_{ab}$ | $\gamma_{ab}$ | Special to strings; makes the worldsheet theory conformal |

Diffeomorphisms and Weyl invariance together allow the **conformal gauge** $\gamma_{ab} = \eta_{ab}$. The equations of motion then become the free wave equation, supplemented by constraints from the $\gamma_{ab}$ equation of motion (the vanishing of the worldsheet stress tensor):

$$\left(\partial_\tau^2 - \partial_\sigma^2\right) X^\mu = 0, \qquad \left(\partial_\tau X \pm \partial_\sigma X\right)^2 = 0.$$

The general solution splits into left- and right-moving waves, $X^\mu = X_L^\mu(\tau + \sigma) + X_R^\mu(\tau - \sigma)$. That the two sectors are independent is what later allows the heterotic string to treat them differently.

### Boundary conditions

| String | Condition | Meaning |
|---|---|---|
| Closed | $X^\mu(\tau, \sigma + 2\pi) = X^\mu(\tau, \sigma)$ | Periodic; left- and right-movers independent |
| Open, Neumann | $\partial_\sigma X^\mu = 0$ at the ends | No momentum flows off the end; endpoints move freely at the speed of light |
| Open, Dirichlet | $X^\mu = \text{const}$ at the ends | Endpoint fixed in direction $\mu$; momentum is absorbed by a **D-brane** |

A string with Neumann conditions in $p+1$ directions (including time) and Dirichlet conditions in the rest ends on a **$\mathrm{D}p$-brane**. For many years Dirichlet conditions were treated as a curiosity because they break translation invariance; in 1995 Polchinski showed that D-branes are dynamical objects of the theory itself (see [D-branes](dualities-and-branes.html#d-branes)).

### Mode expansion

For the closed string, with $\sigma \in [0, 2\pi)$,

$$X^\mu(\tau,\sigma) = x^\mu + \alpha' p^\mu \tau + i\sqrt{\frac{\alpha'}{2}} \sum_{n \neq 0} \frac{1}{n} \left( \alpha_n^\mu \, e^{-in(\tau - \sigma)} + \tilde{\alpha}_n^\mu \, e^{-in(\tau + \sigma)} \right).$$

The zero modes $x^\mu, p^\mu$ describe the centre-of-mass motion; the oscillators $\alpha_n^\mu$ (right-moving) and $\tilde{\alpha}_n^\mu$ (left-moving) describe vibrations. The open string has a single set of oscillators, because the boundary conditions reflect left-movers into right-movers.

## Quantum String Theory

### Oscillators and the Virasoro algebra

Quantization promotes the modes to operators obeying

$$[\alpha_m^\mu, \alpha_n^\nu] = m \, \delta_{m+n,0} \, \eta^{\mu\nu},$$

so each $\alpha_{-n}^\mu$ ($n > 0$) is a creation operator for a vibration with frequency $n$. The Fourier modes $L_n$ of the worldsheet stress tensor generate the **Virasoro algebra**:

$$[L_m, L_n] = (m-n) L_{m+n} + \frac{c}{12} \, m(m^2 - 1) \, \delta_{m+n,0}.$$

The classical constraints become conditions on physical states, $L_n |\text{phys}\rangle = 0$ for $n > 0$ and $(L_0 - a)|\text{phys}\rangle = 0$, where $a$ is a normal-ordering constant.

### The critical dimension

The number of spacetime dimensions is an *output* of the quantum theory. In the covariant (BRST) treatment, each free boson $X^\mu$ contributes $c = 1$ to the central charge and the Faddeev–Popov ghosts from gauge-fixing contribute $c = -26$. The Weyl symmetry survives quantization only if the total vanishes:

$$c_{\text{total}} = D - 26 = 0 \quad \Longrightarrow \quad D = 26.$$

In light-cone gauge the same number has a more physical derivation, and it takes four lines:

1. Only the $D-2$ directions transverse to the string's motion carry independent vibrations. Each vibration of frequency $n$ has zero-point energy $\tfrac{1}{2}n$, so the vacuum contributes $-a = \tfrac{D-2}{2}\sum_{n\ge1} n$ to the level.
2. The sum needs a cutoff: $\sum n\,e^{-\epsilon n} = \epsilon^{-2} - \tfrac{1}{12} + O(\epsilon^2)$. The divergent piece is a constant energy per unit length, cancelled by a local counterterm; the finite piece is a genuine Casimir energy. So $a = (D-2)/24$.
3. The first excited open-string states $\alpha^i_{-1}\lvert 0\rangle$ have $\alpha' M^2 = 1 - a$. There are $D-2$ of them.
4. A massive vector in $D$ dimensions has $D-1$ polarizations; only a *massless* one has $D-2$. So Lorentz invariance demands $1 - a = 0$, which gives $D = 26$.

In other dimensions the quantized string in flat space loses either Lorentz symmetry or the decoupling of negative-norm states. For the superstring, worldsheet fermions add $c = D/2$ and superconformal ghosts contribute $+11$ (for a total ghost contribution of $-15$), giving $\tfrac{3}{2}D = 15$, i.e. **$D = 10$**.

The mismatch with four observed dimensions is the origin of **compactification**: the extra dimensions must be small, curved, or otherwise hidden, and their geometry determines the four-dimensional physics (see [Compactification](dualities-and-branes.html#compactification)).

### Bosonic string spectrum

With $N = \sum_{n>0} \alpha_{-n} \cdot \alpha_n$ the oscillator level, the mass-shell conditions are

$$\text{open:} \quad \alpha' M^2 = N - 1, \qquad \text{closed:} \quad \frac{\alpha'}{4} M^2 = N - 1 = \tilde{N} - 1.$$

The closed-string condition $N = \tilde{N}$ is **level matching**.

| Level | Open string | Closed string |
|---|---|---|
| $N = 0$ | Tachyon, $\alpha' M^2 = -1$ | Tachyon, $\alpha' M^2 = -4$ |
| $N = 1$ | Massless vector $\alpha_{-1}^i \lvert 0 \rangle$: a gauge boson | Massless $\alpha_{-1}^i \tilde{\alpha}_{-1}^j \lvert 0 \rangle$: graviton $G_{\mu\nu}$, antisymmetric tensor $B_{\mu\nu}$, dilaton $\phi$ |
| $N \geq 2$ | Massive tower, $M^2 \propto N/\alpha'$, increasing maximum spin | Massive tower |

<figure class="fig">
<svg viewBox="0 0 720 325" role="img" aria-label="Spin against mass squared for the open bosonic string. Allowed states fill the region on and under a straight line; the number of states per level grows from 1 to 176,256.">
  <path class="axis" d="M70 265L570 265"/>
  <path class="axis" d="M178 278L178 30"/>
  <path class="grid" d="M70 223L560 223"/>
  <path class="grid" d="M70 181L560 181"/>
  <path class="grid" d="M70 139L560 139"/>
  <path class="grid" d="M70 97L560 97"/>
  <path class="grid" d="M70 55L560 55"/>
  <path class="s1" d="M90 265L530 55"/>
  <text x="90" y="290" class="t2" text-anchor="middle">−1</text>
  <circle class="f1" cx="90" cy="265" r="7"/>
  <text x="178" y="290" class="t2" text-anchor="middle">0</text>
  <circle class="f3" cx="178" cy="265" r="5"/>
  <circle class="f1" cx="178" cy="223" r="7"/>
  <text x="266" y="290" class="t2" text-anchor="middle">1</text>
  <circle class="f3" cx="266" cy="265" r="5"/>
  <circle class="f3" cx="266" cy="223" r="5"/>
  <circle class="f1" cx="266" cy="181" r="7"/>
  <text x="354" y="290" class="t2" text-anchor="middle">2</text>
  <circle class="f3" cx="354" cy="265" r="5"/>
  <circle class="f3" cx="354" cy="223" r="5"/>
  <circle class="f3" cx="354" cy="181" r="5"/>
  <circle class="f1" cx="354" cy="139" r="7"/>
  <text x="442" y="290" class="t2" text-anchor="middle">3</text>
  <circle class="f3" cx="442" cy="265" r="5"/>
  <circle class="f3" cx="442" cy="223" r="5"/>
  <circle class="f3" cx="442" cy="181" r="5"/>
  <circle class="f3" cx="442" cy="139" r="5"/>
  <circle class="f1" cx="442" cy="97" r="7"/>
  <text x="530" y="290" class="t2" text-anchor="middle">4</text>
  <circle class="f3" cx="530" cy="265" r="5"/>
  <circle class="f3" cx="530" cy="223" r="5"/>
  <circle class="f3" cx="530" cy="181" r="5"/>
  <circle class="f3" cx="530" cy="139" r="5"/>
  <circle class="f3" cx="530" cy="97" r="5"/>
  <circle class="f1" cx="530" cy="55" r="7"/>
  <text x="62" y="227" class="t2" text-anchor="end">1</text>
  <text x="62" y="185" class="t2" text-anchor="end">2</text>
  <text x="62" y="143" class="t2" text-anchor="end">3</text>
  <text x="62" y="101" class="t2" text-anchor="end">4</text>
  <text x="62" y="59" class="t2" text-anchor="end">5</text>
  <text x="62" y="269" class="t2" text-anchor="end">0</text>
  <text x="320" y="312" class="ti" text-anchor="middle">α′M²</text>
  <text x="28" y="150" class="t2" text-anchor="middle">spin</text>
  <text x="28" y="166" class="ti" text-anchor="middle">J</text>
  <text x="92" y="251" class="t2" text-anchor="middle">tachyon</text>
  <text x="188" y="213" class="t2" text-anchor="middle"></text>
  <text x="412" y="83" class="ti" text-anchor="end">J = α′M² + 1</text>
  <text x="168" y="211" class="t2" text-anchor="end">massless photon</text>
  <text x="645" y="28" class="th" text-anchor="middle">states per level</text>
  <text x="645" y="269" class="tm" text-anchor="middle">N = 0:  1</text>
  <text x="645" y="227" class="tm" text-anchor="middle">N = 1:  24</text>
  <text x="645" y="185" class="tm" text-anchor="middle">N = 2:  324</text>
  <text x="645" y="143" class="tm" text-anchor="middle">N = 3:  3,200</text>
  <text x="645" y="101" class="tm" text-anchor="middle">N = 4:  25,650</text>
  <text x="645" y="59" class="tm" text-anchor="middle">N = 5:  176,256</text>
</svg>
<figcaption>The open bosonic string: the largest spin at each level lies on a straight line, the leading Regge trajectory. Dots mark the allowed values of one spin component. On the right, the number of physical states per level, read off from ∏(1 − qⁿ)⁻²⁴; it grows exponentially in √N, which is what lets strings carry black-hole-sized entropies.</figcaption>
</figure>

The massive states lie on linear **Regge trajectories**, $J_{\max} = \alpha' M^2 + 1$ for the open string. The slope is easy to see classically. A rod of tension $T$ and length $2R$ whose ends move at the speed of light has energy $E = \pi T R$ and angular momentum $J = \tfrac{1}{2}\pi T R^2$, so $J = E^2/(2\pi T) = \alpha' E^2$; quantum mechanics adds only the intercept 1. Hadrons really do line up this way, with $\alpha' \approx 0.9\ \text{GeV}^{-2}$, because a quark and an antiquark are joined by a tube of colour flux. That is how strings entered physics.

 The tachyon signals that the bosonic string's flat vacuum is unstable, and the theory has no fermions; it is a laboratory, not a candidate description of nature.

### The superstring

Adding worldsheet fermions $\psi^\mu$, superpartners of $X^\mu$ under two-dimensional supersymmetry, gives the **RNS superstring**. Fermions on the closed string can be periodic or antiperiodic, giving two sectors:

| Sector | Fermion periodicity | Ground state | Spacetime statistics |
|---|---|---|---|
| Neveu–Schwarz (NS) | Antiperiodic | Tachyon (removed by GSO) | Bosons |
| Ramond (R) | Periodic | Massless spinor | Fermions |

The **GSO projection** keeps states of definite worldsheet fermion parity. It removes the tachyon, makes the numbers of bosonic and fermionic states match at every level, and yields **spacetime supersymmetry**. The open superstring's lightest states are a massless vector and a massless Majorana–Weyl spinor (the ten-dimensional super-Yang–Mills multiplet), followed by a massive tower with $\alpha' M^2 = N$ for positive integer $N$. The alternative **Green–Schwarz formalism** makes spacetime supersymmetry manifest instead. Details of both are on the [Graduate Formalism](string-theory-formalism.html) page.

## The Five Superstring Theories

Three requirements (cancellation of gravitational and gauge anomalies, modular invariance, and tadpole cancellation) leave exactly five string theories with spacetime supersymmetry in ten flat dimensions. Non-supersymmetric ones also exist, such as the tachyon-free heterotic $SO(16)\times SO(16)$ string, but their vacua are not stable as they stand.

| Theory | Strings | 10D supersymmetry (supercharges) | Chiral? | Gauge group (perturbative) | BPS D-branes |
|---|---|---|---|---|---|
| Type I | Open + closed, unoriented | $\mathcal{N} = (1,0)$ (16) | Yes | $SO(32)$ | D1, D5, D9 |
| Type IIA | Closed, oriented | $\mathcal{N} = (1,1)$ (32) | No | $U(1)$ from RR sector only | D0, D2, D4, D6, D8 |
| Type IIB | Closed, oriented | $\mathcal{N} = (2,0)$ (32) | Yes | None from perturbative strings | D(−1), D1, D3, D5, D7, D9 |
| Heterotic $SO(32)$ | Closed, oriented | $\mathcal{N} = (1,0)$ (16) | Yes | $\mathrm{Spin}(32)/\mathbb{Z}_2$ | None |
| Heterotic $E_8 \times E_8$ | Closed, oriented | $\mathcal{N} = (1,0)$ (16) | Yes | $E_8 \times E_8$ | None |

A few structural points explain the table:

- **Type II** theories apply the GSO projection to left- and right-movers independently. Choosing opposite chiralities on the two sides gives the non-chiral IIA; the same chirality gives the chiral IIB, whose Ramond–Ramond sector includes a four-form with self-dual field strength.
- **Type I** is obtained from IIB by gauging worldsheet orientation reversal (an orientifold). Consistency then requires 32 D9-branes, which supply the $SO(32)$ gauge group; Green and Schwarz's 1984 anomaly-cancellation argument singled out exactly this group.
- **Heterotic** strings combine a ten-dimensional superstring in one chiral sector with a 26-dimensional bosonic string in the other. The 16 surplus bosonic dimensions are compactified on an even self-dual lattice; the only two such lattices in 16 dimensions give $\mathrm{Spin}(32)/\mathbb{Z}_2$ and $E_8 \times E_8$.

The low-energy limit of each theory is the corresponding ten-dimensional supergravity. Their perturbative spectra differ, but in the mid-1990s it became clear that all five, together with eleven-dimensional supergravity, are **limits of one theory**, connected by dualities:

```mermaid
flowchart TB
    M["M-theory<br/>(11D; low energy: 11D supergravity)"]
    IIA["Type IIA"]
    IIB["Type IIB"]
    I["Type I"]
    HO["Heterotic SO(32)"]
    HE["Heterotic E8 x E8"]
    M -->|"compactify on circle S¹"| IIA
    M -->|"compactify on interval S¹/Z₂"| HE
    IIA <-->|"T-duality"| IIB
    HO <-->|"T-duality"| HE
    I <-->|"S-duality"| HO
    IIB -->|"orientifold"| I
```

**T-duality** relates a theory on a circle of radius $R$ to another on radius $\alpha'/R$; **S-duality** relates coupling $g_s$ to coupling $1/g_s$, and maps Type IIB to itself; and the strong-coupling limits of Type IIA and heterotic $E_8 \times E_8$ each grow an eleventh dimension. These dualities, the D-branes that make them possible, and the compactifications and holographic dualities built on them are developed in [D-Branes, Dualities & M-Theory](dualities-and-branes.html).

## Current Status

As of December 2026, string theory is a mathematically consistent framework for perturbative quantum gravity with a rich but incompletely understood non-perturbative structure.

- **Established, on paper:** finite graviton scattering order by order in the coupling, a microscopic count of the entropy of supersymmetric black holes, and the AdS/CFT correspondence, now a standard tool in quantum field theory.
- **Open:** a complete non-perturbative definition, whether any of the enormous number of candidate vacua describes our accelerating universe, and any experimental signature at accessible energies.

[Criticisms & Research Frontiers](frontiers-and-formalism.html) discusses both.

## See also

- [D-Branes, Dualities & M-Theory](dualities-and-branes.html): the non-perturbative structure connecting the five theories.
- [Graduate Formalism](string-theory-formalism.html): worldsheet conformal field theory and the full mathematical treatment.
- [Quantum Field Theory](../quantum-field-theory.html): the point-particle framework that string theory extends.
- [Toward Quantum Gravity](../relativity/quantum-gravity.html): string theory beside the other approaches.
