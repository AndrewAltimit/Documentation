---
layout: docs
title: "String Theory: D-Branes, Dualities & M-Theory"
description: "How D-branes, T-duality and S-duality tie the five string theories into one, and what that gives: M-theory, compactification to four dimensions, AdS/CFT and a count of black-hole entropy."
permalink: /docs/physics/string-theory/dualities-and-branes.html
---

The [five superstring theories](./#the-five-superstring-theories) are defined perturbatively, as expansions in the string coupling $g_s$ around a fixed background. From 1995 it became clear that they are five expansions of one theory. The argument has a simple shape: ask what the *lightest* objects are when a parameter is pushed to an extreme, and recognize them as the ordinary particles or strings of a different description. Shrink a circle and winding strings become light: that is **T-duality**. Raise the coupling and **D-branes** become light: that is **S-duality** and **M-theory**.

This page builds that picture and its main applications: compactification to four dimensions, the AdS/CFT correspondence, and the counting of black-hole entropy. Results are stated with the physical argument behind them; derivations are in the [Graduate Formalism](string-theory-formalism.html).

## D-Branes

### Definition

A **$\mathrm{D}p$-brane** ("D" for Dirichlet) is a $p$-dimensional extended object, a hypersurface with $p$ spatial dimensions plus time, on which open strings can end. An open string ending on it obeys Neumann boundary conditions in the $p+1$ directions along the brane and Dirichlet conditions in the $9-p$ transverse directions. A D0-brane is a particle, a D1-brane a string, a D2-brane a membrane, a D3-brane fills a three-dimensional space, and so on.

Polchinski's 1995 insight was that D-branes are not fixed backgrounds but **dynamical, charged objects** of the theory:

- A $\mathrm{D}p$-brane is the source of a Ramond–Ramond $(p+1)$-form gauge field $C_{p+1}$, just as a charged particle sources a one-form (the electromagnetic potential). Type IIA has RR forms of odd degree and therefore stable D-branes with even $p$; Type IIB has even-degree forms and odd $p$.
- D-branes are **BPS states**: they preserve half of the supersymmetry, their tension equals their RR charge in natural units, and parallel D-branes of the same type exert no net force on each other (gravitational attraction cancels RR repulsion).
- Their tension is

$$\tau_p = \frac{1}{g_s \, (2\pi)^p \, \alpha'^{(p+1)/2}}.$$

The factor $1/g_s$ is the key point. Fundamental strings have tension independent of $g_s$, and ordinary solitons of a field theory have mass $\propto 1/g^2$. D-branes sit in between: invisible in string perturbation theory, heavy but not infinitely so at weak coupling, and light at strong coupling. That is why they drive the dualities below.

### Open strings and gauge theory on branes

The massless states of open strings with both ends on a single $\mathrm{D}p$-brane form a $U(1)$ gauge field living on the brane's $(p+1)$-dimensional worldvolume, plus $9-p$ scalars describing the brane's transverse position, plus their superpartners.

<figure class="fig">
<svg viewBox="0 0 720 262" role="img" aria-label="Two parallel D-branes with short open strings attached to each and one string stretched between them.">
<defs><marker id="st-d1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <path class="w1" d="M170 35L240 65V225L170 195Z"/>
  <path class="w1" d="M470 35L540 65V225L470 195Z"/>
  <path class="s3" d="M212 85C110 72 110 140 212 128"/>
  <path class="s3" d="M508 105C620 92 620 162 508 150"/>
  <path class="s2" d="M214 172C290 148 390 196 505 172"/>
  <circle class="f3" cx="212" cy="85" r="4"/>
  <circle class="f3" cx="212" cy="128" r="4"/>
  <circle class="f3" cx="508" cy="105" r="4"/>
  <circle class="f3" cx="508" cy="150" r="4"/>
  <circle class="f2" cx="214" cy="172" r="4"/>
  <circle class="f2" cx="505" cy="172" r="4"/>
  <text x="118" y="68" class="t2" text-anchor="middle">A–A: massless</text>
  <text x="608" y="88" class="t2" text-anchor="middle">B–B: massless</text>
  <text x="355" y="150" class="t2" text-anchor="middle">A–B: mass d / 2πα′</text>
  <path class="edge" marker-start="url(#st-d1)" marker-end="url(#st-d1)" d="M244 215H466"/>
  <text x="355" y="207" class="t2" text-anchor="middle">separation d</text>
  <text x="205" y="250" class="th" text-anchor="middle">brane A</text>
  <text x="505" y="250" class="th" text-anchor="middle">brane B</text>
</svg>
<figcaption>Open strings between branes. A stretched string has mass equal to tension times length. When the branes meet, the A–B and B–A strings become massless and join the two photons: the gauge group grows from U(1) × U(1) to U(2).</figcaption>
</figure>

With $N$ branes, a string can start on brane $i$ and end on brane $j$, giving $N^2$ gauge fields: the Chan–Paton labels $(i,j)$ fill out the adjoint of $U(N)$. Moving branes apart is the **Higgs mechanism**: the transverse-position scalars acquire expectation values and the off-diagonal gauge bosons become massive. At low energy, $N$ coincident $\mathrm{D}p$-branes carry maximally supersymmetric $U(N)$ Yang–Mills theory in $p+1$ dimensions. This geometric realization of gauge theory is the basis of brane-world model building, of the AdS/CFT correspondence, and of brane constructions of supersymmetric field theories.

### Worldvolume action

The low-energy dynamics of a single D-brane is governed by the **Dirac–Born–Infeld** (DBI) action plus a **Wess–Zumino** (Chern–Simons) coupling to the RR fields:

$$S = -T_p \int d^{p+1}\xi \; e^{-\phi} \sqrt{-\det\left(G_{ab} + B_{ab} + 2\pi\alpha' F_{ab}\right)} \; + \; \mu_p \int C \wedge e^{B + 2\pi\alpha' F},$$

where $T_p = (2\pi)^{-p} \alpha'^{-(p+1)/2}$ (so that $T_p e^{-\phi} = \tau_p$), $G_{ab}$ and $B_{ab}$ are the pullbacks of the spacetime metric and Kalb–Ramond field to the worldvolume, $F_{ab}$ is the worldvolume gauge field strength, $C = \sum_q C_q$ is the formal sum of RR potentials, and the Wess–Zumino integral picks out the $(p+1)$-form part. Expanding the DBI term to quadratic order in $F$ reproduces Maxwell (or, for $N$ branes, Yang–Mills) theory; the Wess–Zumino term shows that worldvolume flux carries the charge of lower-dimensional branes.

## T-Duality

### Closed strings on a circle

Compactify one direction on a circle of radius $R$. A closed string then has two quantum numbers in that direction: quantized **momentum** $n/R$ and **winding number** $w$, the number of times it wraps the circle (winding costs energy $wR/\alpha'$ because the string has tension). The mass spectrum is

$$M^2 = \frac{n^2}{R^2} + \frac{w^2 R^2}{\alpha'^2} + \frac{2}{\alpha'}\left(N + \tilde{N} - 2\right), \qquad N - \tilde{N} = n w.$$

This spectrum is invariant under

$$R \;\longleftrightarrow\; \frac{\alpha'}{R}, \qquad n \;\longleftrightarrow\; w.$$

A string cannot distinguish a circle of radius $R$ from one of radius $\alpha'/R$: momentum modes on one are winding modes on the other. The transformation extends to interactions, making it an exact equivalence of the full perturbative theory. One consequence is a **minimum length**: shrinking a circle below the self-dual radius $R = \sqrt{\alpha'}$ is physically the same as growing it, so strings cannot probe distances much shorter than $\ell_s$.

{% include lab.html id="t-duality" title="T-duality: momentum against winding" caption="Lightest closed-string states with momentum n and winding w (the opposite signs give equal copies). Drag the radius: momentum states get heavy on a small circle, winding states on a large one, and the level lists at R and α′/R always agree with the colours exchanged (a split line marks states that happen to coincide). Now switch off winding, which leaves an ordinary particle on a circle: the two lists differ, so a particle can measure the size and a string cannot. For the bosonic string, watch the (1, 1) state touch zero mass at the self-dual radius." %}

**Worked example.** Take the bosonic string at $R = 2\sqrt{\alpha'}$ with no oscillators beyond those level matching requires. The state $(n, w) = (1, 0)$ has $\alpha' M^2 = \tfrac{1}{4} - 4 = -3.75$, and $(0, 1)$ has $4 - 4 = 0$. At $R = \tfrac{1}{2}\sqrt{\alpha'}$ the same two numbers appear with the labels swapped. The mixed state $(1,1)$ needs $N + \tilde N = 1$, so

$$\alpha' M^2 = \frac{\alpha'}{R^2} + \frac{R^2}{\alpha'} - 2 = \left(\frac{\sqrt{\alpha'}}{R} - \frac{R}{\sqrt{\alpha'}}\right)^2,$$

which is $2.25$ at both radii and vanishes exactly at $R = \sqrt{\alpha'}$. The four states $(\pm1, \pm1)$, each with one oscillator excited, are then extra massless vectors, and together with the two that the circle always provides they enlarge the gauge symmetry from $U(1) \times U(1)$ to $SU(2) \times SU(2)$. A symmetry that no field theory on a circle would show appears only because strings wind.

### Action on the five theories and on branes

T-duality acts on the right-movers only, as a reflection $X_R \to -X_R$. For superstrings this flips the chirality of the right-moving Ramond ground state, so:

| Theory on radius $R$ | T-dual theory on radius $\alpha'/R$ |
|---|---|
| Type IIA | Type IIB |
| Type IIB | Type IIA |
| Heterotic $SO(32)$ (with Wilson line) | Heterotic $E_8 \times E_8$ (with Wilson line) |
| Type I | Type I′: Type IIA on an interval with two O8-planes and 16 D8-branes |

For open strings, T-duality exchanges Neumann and Dirichlet conditions in the dualized direction. A $\mathrm{D}p$-brane **wrapping** the circle becomes a $\mathrm{D}(p-1)$-brane localized on the dual circle; a $\mathrm{D}p$-brane **transverse** to the circle becomes a $\mathrm{D}(p+1)$-brane. Wilson lines of the worldvolume gauge field on the original circle become the positions of the branes on the dual circle. This is how the even-$p$ branes of IIA and odd-$p$ branes of IIB map into each other.

More generally, compactification on a $d$-torus has the T-duality group $O(d,d;\mathbb{Z})$, which mixes the metric and $B$-field on the torus. **Mirror symmetry** of Calabi–Yau manifolds can be understood as T-duality applied fibrewise to a torus fibration (the Strominger–Yau–Zaslow picture).

## S-Duality

S-duality relates a theory at coupling $g_s$ to a theory at coupling $1/g_s$: the electric and magnetic objects exchange roles, and whichever is light defines the useful description. Unlike T-duality, it cannot be checked in perturbation theory; the evidence comes from matching BPS spectra, supergravity solutions, and protected quantities such as anomalies and certain effective couplings.

### Type IIB self-duality

Type IIB combines the RR scalar $C_0$ and the dilaton into the complex **axion–dilaton**

$$\tau = C_0 + i e^{-\phi}, \qquad g_s = e^{\phi}.$$

The low-energy supergravity is invariant under $SL(2,\mathbb{R})$; in the full string theory this is broken to the discrete **$SL(2,\mathbb{Z})$ duality group**:

$$\tau \;\to\; \frac{a\tau + b}{c\tau + d}, \qquad a, b, c, d \in \mathbb{Z}, \quad ad - bc = 1.$$

At $C_0 = 0$, the element $\tau \to -1/\tau$ maps $g_s \to 1/g_s$. The transformation acts on the extended objects of the theory:

| Object | S-dual image |
|---|---|
| Fundamental string (F1) | D1-brane (D-string) |
| NS5-brane | D5-brane |
| D3-brane | D3-brane (self-dual) |
| $(p,q)$ string: bound state of $p$ F1 and $q$ D1 | $(-q,p)$ string (sign convention-dependent); general $SL(2,\mathbb{Z})$ elements act linearly on $(p,q)$ |

On the worldvolume of $N$ D3-branes, this self-duality becomes the **Montonen–Olive** electric–magnetic duality of $\mathcal{N} = 4$ super-Yang–Mills, $g_{\text{YM}} \to 4\pi/g_{\text{YM}}$ (at zero theta angle).

### Type I and heterotic SO(32)

Type I and heterotic $SO(32)$ string theory have the same low-energy supergravity, related by $g_s^{\text{I}} = 1/g_s^{\text{het}}$. The D1-brane of Type I, whose worldvolume carries the right fermions, is identified with the heterotic fundamental string at strong Type I coupling.

## M-Theory

### The eleventh dimension

What is the strong-coupling limit of Type IIA? Type IIA contains D0-branes with mass $1/(g_s \ell_s)$, and $n$ of them form bound states with mass $n/(g_s \ell_s)$. As $g_s \to \infty$ this becomes an evenly spaced tower of arbitrarily light particles, exactly the signature of **Kaluza–Klein momentum on a circle** that is growing large. Witten (1995) proposed that strongly coupled IIA is an eleven-dimensional theory, **M-theory**, compactified on a circle of radius

$$R_{11} = g_s \, \ell_s, \qquad \ell_{11} = g_s^{1/3} \, \ell_s,$$

where $\ell_{11}$ is the eleven-dimensional Planck length. Perturbative IIA is M-theory on a circle much smaller than $\ell_{11}$; at large $g_s$ the circle decompactifies. The low-energy limit of M-theory is **eleven-dimensional supergravity** (Cremmer, Julia, Scherk, 1978), the maximal dimension in which a supergravity theory exists; its fields are the metric, a gravitino, and a three-form potential $C_3$. M-theory contains no strings and no dilaton, hence no dimensionless coupling at all.

<figure class="fig">
<svg viewBox="0 0 720 330" role="img" aria-label="Log-log plot of the mass scales of the type IIA extended objects against the string coupling. The fundamental string is lightest at weak coupling, the D0-brane at strong coupling.">
  <path class="grid" d="M80 35L80 265"/>
  <text x="80" y="283" class="t2" text-anchor="middle">10⁻²</text>
  <path class="grid" d="M177 35L177 265"/>
  <text x="177" y="283" class="t2" text-anchor="middle">10⁻¹</text>
  <path class="grid" d="M274 35L274 265"/>
  <text x="274" y="283" class="t2" text-anchor="middle">1</text>
  <path class="grid" d="M371 35L371 265"/>
  <text x="371" y="283" class="t2" text-anchor="middle">10</text>
  <path class="grid" d="M468 35L468 265"/>
  <text x="468" y="283" class="t2" text-anchor="middle">10²</text>
  <path class="grid" d="M565 35L565 265"/>
  <text x="565" y="283" class="t2" text-anchor="middle">10³</text>
  <path class="grid" d="M80 265L565 265"/>
  <text x="72" y="269" class="t2" text-anchor="end">10⁻³</text>
  <path class="grid" d="M80 219L565 219"/>
  <text x="72" y="223" class="t2" text-anchor="end">10⁻²</text>
  <path class="grid" d="M80 173L565 173"/>
  <text x="72" y="177" class="t2" text-anchor="end">10⁻¹</text>
  <path class="grid" d="M80 127L565 127"/>
  <text x="72" y="131" class="t2" text-anchor="end">1</text>
  <path class="grid" d="M80 81L565 81"/>
  <text x="72" y="85" class="t2" text-anchor="end">10</text>
  <path class="grid" d="M80 35L565 35"/>
  <text x="72" y="39" class="t2" text-anchor="end">10²</text>
  <path class="s1" d="M80 35L565 265"/>
  <text x="573" y="269">D0-branes</text>
  <path class="s2" d="M80 145.4L565 145.4"/>
  <text x="573" y="149.4">F1 string</text>
  <path class="s3" d="M80 120.8L565 197.5"/>
  <text x="573" y="204.5">D2</text>
  <path class="s4" d="M80 138L565 184"/>
  <text x="573" y="181">D4</text>
  <path class="s5" d="M80 126.9L565 203.6"/>
  <text x="573" y="223.6">NS5</text>
  <text x="322" y="305" text-anchor="middle">string coupling gₛ</text>
  <text x="80" y="20" class="t2">mass scale (tension)^(1/(p+1)), in units of 1/ℓₛ</text>
  <text x="84.9" y="237.4" class="th">strings lightest</text>
  <text x="351.6" y="237.4" class="th">D0-branes lightest</text>
</svg>
<figcaption>What is light in type IIA, computed from the brane tensions with the string scale held fixed. At weak coupling the fundamental string sets the lowest scale. Around gₛ = 1 several branes are comparable and no expansion is good. At strong coupling the D0-brane falls fastest, and the light spectrum becomes its tower n/(gₛℓₛ).</figcaption>
</figure>

### M-branes and the IIA dictionary

$C_3$ couples electrically to the **M2-brane** and magnetically to the **M5-brane**. Reducing on the M-theory circle reproduces every object of Type IIA:

| M-theory object | Wrapped on the circle? | Type IIA object |
|---|---|---|
| Momentum (KK mode) | Moves along it | D0-brane |
| M2-brane | Yes | Fundamental string F1 |
| M2-brane | No | D2-brane |
| M5-brane | Yes | D4-brane |
| M5-brane | No | NS5-brane |
| KK monopole | Circle is its fibre | D6-brane |

Tension relations such as $T_{\text{F1}} = 2\pi R_{11} \, T_{\text{M2}}$ follow from the formulas above. With $T_{\text{M2}} = 1/\big((2\pi)^2 \ell_{11}^3\big)$,

$$2\pi R_{11} T_{\text{M2}} = \frac{2\pi\, g_s \ell_s}{(2\pi)^2\, g_s\, \ell_s^3} = \frac{1}{2\pi \ell_s^2} = T_{\text{F1}}:$$

the coupling cancels, as it must for a fundamental string, and the string is a membrane wrapped on a circle too small to see.

### Hořava–Witten and the heterotic string

Compactifying M-theory on an **interval** $S^1/\mathbb{Z}_2$ rather than a circle gives two ten-dimensional boundary walls. Anomaly cancellation requires one $E_8$ gauge multiplet on each wall. The result (Hořava and Witten, 1996) is the strong-coupling limit of heterotic $E_8 \times E_8$ string theory, whose coupling again sets the interval length. The picture is attractive phenomenologically: the Standard Model can live on one wall and a hidden sector on the other, and choosing the interval somewhat larger than the eleven-dimensional Planck length lets the gravitational and gauge couplings unify at a common scale, which weakly coupled heterotic models fail to do.

### The duality web

<figure class="fig">
<svg viewBox="0 0 720 300" role="img" aria-label="Star-shaped region whose six points are M-theory, type IIA, type IIB, type I, heterotic SO(32) and heterotic E8 x E8, with the duality joining each neighbouring pair.">
  <path class="w1" d="M360 57Q384 125.6 473.7 109.5Q408 162 473.7 214.5Q384 198.4 360 267Q336 198.4 246.3 214.5Q312 162 246.3 109.5Q336 125.6 360 57Z"/>
  <circle class="f1" cx="360" cy="57" r="5"/>
  <circle class="f1" cx="473.7" cy="109.5" r="5"/>
  <circle class="f1" cx="473.7" cy="214.5" r="5"/>
  <circle class="f1" cx="360" cy="267" r="5"/>
  <circle class="f1" cx="246.3" cy="214.5" r="5"/>
  <circle class="f1" cx="246.3" cy="109.5" r="5"/>
  <text x="360" y="45" class="th" text-anchor="middle">M-theory (11D)</text>
  <text x="487.7" y="113.5" class="th">Type IIA</text>
  <text x="487.7" y="218.5" class="th">Type IIB</text>
  <text x="360" y="289" class="th" text-anchor="middle">Type I</text>
  <text x="232.3" y="218.5" class="th" text-anchor="end">Heterotic SO(32)</text>
  <text x="232.3" y="113.5" class="th" text-anchor="end">Heterotic E₈ × E₈</text>
  <text x="360" y="160" class="t2" text-anchor="middle">no weakly coupled</text>
  <text x="360" y="177" class="t2" text-anchor="middle">description known</text>
  <text x="438" y="70" class="t2">circle, R = gₛℓₛ</text>
  <text x="500" y="166" class="t2">T-duality</text>
  <text x="438" y="262" class="t2">orientifold</text>
  <text x="282" y="262" class="t2" text-anchor="end">S-duality</text>
  <text x="220" y="166" class="t2" text-anchor="end">T-duality</text>
  <text x="282" y="70" class="t2" text-anchor="end">interval</text>
</svg>
<figcaption>Cartoon of the space of vacua with 16 or more supercharges. Each point of the star is a limit with a small expansion parameter; the label between two points is the relation that connects them. In addition, type IIB maps to itself under S-duality.</figcaption>
</figure>

Combining T- and S-dualities on tori generates larger discrete **U-duality** groups (Hull and Townsend, 1995), which mix perturbative and non-perturbative states. For Type II string theory on $T^6$, equivalently M-theory on $T^7$, the U-duality group is $E_{7(7)}(\mathbb{Z})$.

M-theory is known through its limits: 11D supergravity at low energy, the string theories in various corners, and a handful of non-perturbative formulations valid in special backgrounds: the **BFSS matrix model** (M-theory in light-cone frame as quantum mechanics of $N \to \infty$ D0-branes) and holographic duals such as ABJM theory for M2-branes. A complete definition valid in all backgrounds is not known.

## F-Theory

Type IIB's $SL(2,\mathbb{Z})$ acts on $\tau$ exactly as the modular group acts on the shape parameter of a two-torus. **F-theory** (Vafa, 1996) takes this literally: a Type IIB background in which $\tau$ varies over spacetime is described as a compactification on an **elliptically fibred** manifold, where a torus with modular parameter $\tau$ sits over each point. Places where the torus degenerates mark the positions of **7-branes**, around which $\tau$ undergoes $SL(2,\mathbb{Z})$ monodromy. Because both D-branes and their S-duals appear, F-theory captures strongly coupled IIB configurations and non-perturbative gauge groups, including exceptional groups ($E_6$, $E_7$, $E_8$) that perturbative IIB cannot produce.

F-theory is defined through M-theory: M-theory on a torus $T^2$, in the limit where the torus area shrinks to zero, is Type IIB on a circle that decompactifies. F-theory on elliptically fibred Calabi–Yau fourfolds is one of the main arenas for four-dimensional model building, including GUT models on 7-branes, and it holds the largest known collections of flux vacua.

## Compactification

A ten-dimensional theory must hide six dimensions to describe a four-dimensional world. The standard approach is **compactification** on a small compact six-manifold $X$: spacetime is locally $\mathbb{R}^{1,3} \times X$. The geometry and topology of $X$ are not cosmetic. They determine the gauge group, the number of particle generations, the Yukawa couplings, and the amount of supersymmetry of the four-dimensional theory. The massless four-dimensional fields are zero modes of ten-dimensional fields on $X$, counted by its cohomology.

### Calabi–Yau manifolds

Requiring that some supersymmetry survive in four dimensions (at the compactification scale, to keep quantum corrections controlled) requires a covariantly constant spinor on $X$. For a six-manifold this means **$SU(3)$ holonomy**, i.e. a **Calabi–Yau threefold**: a compact Kähler manifold with vanishing first Chern class, which by Yau's theorem admits a Ricci-flat metric, $R_{mn} = 0$.

A Calabi–Yau threefold preserves one quarter of the ten-dimensional supersymmetry:

| Theory | 10D supercharges | 4D supersymmetry on a Calabi–Yau |
|---|---|---|
| Heterotic, Type I | 16 | $\mathcal{N} = 1$ (chiral; phenomenologically viable) |
| Type IIA, IIB | 32 | $\mathcal{N} = 2$; reduced to $\mathcal{N} = 1$ by orientifolds and D-branes |

The topology is summarized by the Hodge numbers $h^{1,1}$ and $h^{2,1}$, with Euler characteristic $\chi = 2(h^{1,1} - h^{2,1})$. In the simplest heterotic construction (the "standard embedding" of the gauge connection in the spin connection), the number of chiral generations is $|\chi|/2$. The quintic hypersurface in $\mathbb{CP}^4$, the textbook example, has $h^{1,1} = 1$, $h^{2,1} = 101$, $\chi = -200$. The number of distinct Calabi–Yau threefolds is unknown and possibly infinite; the Kreuzer–Skarke list of 473,800,776 reflexive four-dimensional polytopes alone yields an enormous number of them as toric hypersurfaces.

**Mirror symmetry** pairs Calabi–Yau manifolds $X$ and $\tilde{X}$ with $h^{1,1}$ and $h^{2,1}$ exchanged, such that Type IIA on $X$ is equivalent to Type IIB on $\tilde{X}$. Its prediction of the number of rational curves on the quintic (Candelas, de la Ossa, Green, Parkes, 1991) launched a large body of work in enumerative geometry.

### Moduli

A Calabi–Yau solution comes in continuous families. The parameters of the family appear in four dimensions as massless scalar fields, **moduli**:

| Moduli | Count | Controls |
|---|---|---|
| Kähler moduli (complexified with $B$ or $C_4$) | $h^{1,1}$ | Sizes of 2- and 4-cycles, overall volume |
| Complex-structure moduli | $h^{2,1}$ | Shape of the manifold |
| Axion–dilaton / dilaton | 1 | String coupling |

Massless scalars coupled with gravitational strength would mediate unobserved long-range forces, and their values set the couplings of the low-energy theory. Giving them masses, **moduli stabilization**, is a prerequisite for any realistic vacuum.

### Flux compactification

In Type IIB, turning on quantized RR and NS–NS three-form fluxes through the three-cycles of $X$,

$$\frac{1}{(2\pi)^2 \alpha'} \int_{\Sigma_3} F_3 \in \mathbb{Z}, \qquad \frac{1}{(2\pi)^2 \alpha'} \int_{\Sigma_3} H_3 \in \mathbb{Z},$$

generates the Gukov–Vafa–Witten superpotential

$$W = \int_X G_3 \wedge \Omega, \qquad G_3 = F_3 - \tau H_3,$$

where $\Omega$ is the holomorphic three-form. This fixes the complex-structure moduli and the axion–dilaton (Giddings, Kachru, Polchinski, 2002). Flux also warps the geometry, producing long **throats** in which energies are redshifted. Fluxes carry D3-brane charge, and the total must cancel against orientifold planes and curvature on a compact space (the **tadpole condition**), which bounds how much flux can be turned on. The Kähler moduli are not fixed by flux and require two further steps:

1. Non-perturbative effects (Euclidean D3-branes or gaugino condensation on D7-branes) add an exponentially small term $A e^{-aT}$ to $W$. If the flux contribution $W_0$ is also tiny, the two balance and fix the volume, in a *supersymmetric anti-de Sitter* vacuum.
2. An anti-D3-brane at the bottom of a warped throat adds a small positive energy. Tuned by the warping, it lifts the minimum just above zero: a *metastable de Sitter* vacuum.

<figure class="fig">
<svg viewBox="0 0 720 325" role="img" aria-label="The KKLT potential against the volume modulus, without and with the anti-brane uplift.">
  <path class="grid" d="M80 274L680 274"/>
  <text x="72" y="278" class="t2" text-anchor="end">−2</text>
  <path class="grid" d="M80 212L680 212"/>
  <text x="72" y="216" class="t2" text-anchor="end">−1</text>
  <path class="axis" d="M80 150L680 150"/>
  <text x="72" y="154" class="t2" text-anchor="end">0</text>
  <path class="grid" d="M80 88L680 88"/>
  <text x="72" y="92" class="t2" text-anchor="end">1</text>
  <path class="grid" d="M80 26L680 26"/>
  <text x="72" y="30" class="t2" text-anchor="end">2</text>
  <text x="89.8" y="294" class="t2" text-anchor="middle">100</text>
  <text x="188.2" y="294" class="t2" text-anchor="middle">150</text>
  <text x="286.6" y="294" class="t2" text-anchor="middle">200</text>
  <text x="384.9" y="294" class="t2" text-anchor="middle">250</text>
  <text x="483.3" y="294" class="t2" text-anchor="middle">300</text>
  <text x="581.6" y="294" class="t2" text-anchor="middle">350</text>
  <text x="680" y="294" class="t2" text-anchor="middle">400</text>
  <path class="s1" d="M101.6 59.5L103.4 125.6L105.2 175L107 211.1L108.8 236.7L110.6 254.1L112.4 265.2L114.2 271.3L116 273.7L117.8 273.2L119.6 270.7L121.4 266.7L123.2 261.7L125 256L126.8 249.9L128.6 243.6L130.4 237.3L132.2 231.1L134 225.1L135.8 219.3L137.6 213.8L139.4 208.6L141.2 203.7L143 199.1L144.8 194.9L146.6 190.9L148.4 187.3L150.2 184L152 180.9L153.8 178.1L155.6 175.5L157.4 173.1L159.2 171L161 169L162.8 167.2L164.6 165.6L166.4 164.1L168.2 162.8L170 161.5L171.8 160.4L173.6 159.4L175.4 158.5L177.2 157.7L179 157L180.8 156.3L182.6 155.7L184.4 155.1L186.2 154.6L188 154.2L189.8 153.8L191.6 153.4L193.4 153.1L195.2 152.8L197 152.5L198.8 152.3L200.6 152L202.4 151.8L204.2 151.7L206 151.5L207.8 151.4L209.6 151.2L211.4 151.1L213.2 151L215 150.9L216.8 150.8L218.6 150.7L220.4 150.7L222.2 150.6L224 150.5L225.8 150.5L227.6 150.4L229.4 150.4L231.2 150.4L233 150.3L234.8 150.3L236.6 150.3L238.4 150.2L240.2 150.2L242 150.2L243.8 150.2L245.6 150.2L247.4 150.1L249.2 150.1L251 150.1L252.8 150.1L254.6 150.1L256.4 150.1L258.2 150.1L260 150.1L261.8 150.1L263.6 150.1L265.4 150.1L267.2 150L269 150L270.8 150L272.6 150L274.4 150L276.2 150L278 150L279.8 150L281.6 150L283.4 150L285.2 150L287 150L288.8 150L290.6 150L292.4 150L294.2 150L296 150L297.8 150L299.6 150L301.4 150L303.2 150L305 150L306.8 150L308.6 150L310.4 150L312.2 150L314 150L315.8 150L317.6 150L319.4 150L321.2 150L323 150L324.8 150L326.6 150L328.4 150L330.2 150L332 150L333.8 150L335.6 150L337.4 150L339.2 150L341 150L342.8 150L344.6 150L346.4 150L348.2 150L350 150L351.8 150L353.6 150L355.4 150L357.2 150L359 150L360.8 150L362.6 150L364.4 150L366.2 150L368 150L369.8 150L371.6 150L373.4 150L375.2 150L377 150L378.8 150L380.7 150L382.5 150L384.3 150L386.1 150L387.9 150L389.7 150L391.5 150L393.3 150L395.1 150L396.9 150L398.7 150L400.5 150L402.3 150L404.1 150L405.9 150L407.7 150L409.5 150L411.3 150L413.1 150L414.9 150L416.7 150L418.5 150L420.3 150L422.1 150L423.9 150L425.7 150L427.5 150L429.3 150L431.1 150L432.9 150L434.7 150L436.5 150L438.3 150L440.1 150L441.9 150L443.7 150L445.5 150L447.3 150L449.1 150L450.9 150L452.7 150L454.5 150L456.3 150L458.1 150L459.9 150L461.7 150L463.5 150L465.3 150L467.1 150L468.9 150L470.7 150L472.5 150L474.3 150L476.1 150L477.9 150L479.7 150L481.5 150L483.3 150L485.1 150L486.9 150L488.7 150L490.5 150L492.3 150L494.1 150L495.9 150L497.7 150L499.5 150L501.3 150L503.1 150L504.9 150L506.7 150L508.5 150L510.3 150L512.1 150L513.9 150L515.7 150L517.5 150L519.3 150L521.1 150L522.9 150L524.7 150L526.5 150L528.3 150L530.1 150L531.9 150L533.7 150L535.5 150L537.3 150L539.1 150L540.9 150L542.7 150L544.5 150L546.3 150L548.1 150L549.9 150L551.7 150L553.5 150L555.3 150L557.1 150L558.9 150L560.7 150L562.5 150L564.3 150L566.1 150L567.9 150L569.7 150L571.5 150L573.3 150L575.1 150L576.9 150L578.7 150L580.5 150L582.3 150L584.1 150L585.9 150L587.7 150L589.5 150L591.3 150L593.1 150L594.9 150L596.7 150L598.5 150L600.3 150L602.1 150L603.9 150L605.7 150L607.5 150L609.3 150L611.1 150L612.9 150L614.7 150L616.5 150L618.3 150L620.1 150L621.9 150L623.7 150L625.5 150L627.3 150L629.1 150L630.9 150L632.7 150L634.5 150L636.3 150L638.1 150L639.9 150L641.7 150L643.5 150L645.3 150L647.1 150L648.9 150L650.7 150L652.5 150L654.3 150L656.1 150L657.9 150L659.7 150L661.5 150L663.3 150L665.1 150L666.9 150L668.7 150L670.5 150L672.3 150L674.1 150L675.9 150L677.7 150L679.5 150"/>
  <path class="s2" d="M105.2 26.6L107 66.4L108.8 95.6L110.6 116.5L112.4 130.9L114.2 140.3L116 145.8L117.8 148.4L119.6 148.8L121.4 147.7L123.2 145.5L125 142.5L126.8 139L128.6 135.2L130.4 131.4L132.2 127.5L134 123.8L135.8 120.3L137.6 116.9L139.4 113.8L141.2 111L143 108.4L144.8 106.1L146.6 104L148.4 102.2L150.2 100.6L152 99.3L153.8 98.1L155.6 97.2L157.4 96.4L159.2 95.8L161 95.3L162.8 95L164.6 94.8L166.4 94.7L168.2 94.7L170 94.8L171.8 95L173.6 95.3L175.4 95.6L177.2 95.9L179 96.4L180.8 96.8L182.6 97.3L184.4 97.8L186.2 98.4L188 99L189.8 99.6L191.6 100.2L193.4 100.8L195.2 101.4L197 102.1L198.8 102.7L200.6 103.3L202.4 104L204.2 104.6L206 105.3L207.8 105.9L209.6 106.6L211.4 107.2L213.2 107.8L215 108.5L216.8 109.1L218.6 109.7L220.4 110.3L222.2 110.9L224 111.5L225.8 112L227.6 112.6L229.4 113.2L231.2 113.7L233 114.3L234.8 114.8L236.6 115.3L238.4 115.8L240.2 116.4L242 116.9L243.8 117.4L245.6 117.8L247.4 118.3L249.2 118.8L251 119.2L252.8 119.7L254.6 120.1L256.4 120.6L258.2 121L260 121.4L261.8 121.8L263.6 122.2L265.4 122.6L267.2 123L269 123.4L270.8 123.8L272.6 124.1L274.4 124.5L276.2 124.8L278 125.2L279.8 125.5L281.6 125.9L283.4 126.2L285.2 126.5L287 126.8L288.8 127.2L290.6 127.5L292.4 127.8L294.2 128.1L296 128.4L297.8 128.6L299.6 128.9L301.4 129.2L303.2 129.5L305 129.7L306.8 130L308.6 130.3L310.4 130.5L312.2 130.8L314 131L315.8 131.3L317.6 131.5L319.4 131.7L321.2 132L323 132.2L324.8 132.4L326.6 132.6L328.4 132.8L330.2 133L332 133.3L333.8 133.5L335.6 133.7L337.4 133.9L339.2 134.1L341 134.2L342.8 134.4L344.6 134.6L346.4 134.8L348.2 135L350 135.2L351.8 135.3L353.6 135.5L355.4 135.7L357.2 135.8L359 136L360.8 136.2L362.6 136.3L364.4 136.5L366.2 136.6L368 136.8L369.8 136.9L371.6 137.1L373.4 137.2L375.2 137.4L377 137.5L378.8 137.6L380.7 137.8L382.5 137.9L384.3 138L386.1 138.2L387.9 138.3L389.7 138.4L391.5 138.6L393.3 138.7L395.1 138.8L396.9 138.9L398.7 139L400.5 139.2L402.3 139.3L404.1 139.4L405.9 139.5L407.7 139.6L409.5 139.7L411.3 139.8L413.1 139.9L414.9 140L416.7 140.1L418.5 140.2L420.3 140.3L422.1 140.4L423.9 140.5L425.7 140.6L427.5 140.7L429.3 140.8L431.1 140.9L432.9 141L434.7 141.1L436.5 141.2L438.3 141.3L440.1 141.3L441.9 141.4L443.7 141.5L445.5 141.6L447.3 141.7L449.1 141.8L450.9 141.8L452.7 141.9L454.5 142L456.3 142.1L458.1 142.1L459.9 142.2L461.7 142.3L463.5 142.4L465.3 142.4L467.1 142.5L468.9 142.6L470.7 142.6L472.5 142.7L474.3 142.8L476.1 142.9L477.9 142.9L479.7 143L481.5 143L483.3 143.1L485.1 143.2L486.9 143.2L488.7 143.3L490.5 143.4L492.3 143.4L494.1 143.5L495.9 143.5L497.7 143.6L499.5 143.6L501.3 143.7L503.1 143.8L504.9 143.8L506.7 143.9L508.5 143.9L510.3 144L512.1 144L513.9 144.1L515.7 144.1L517.5 144.2L519.3 144.2L521.1 144.3L522.9 144.3L524.7 144.4L526.5 144.4L528.3 144.5L530.1 144.5L531.9 144.6L533.7 144.6L535.5 144.7L537.3 144.7L539.1 144.7L540.9 144.8L542.7 144.8L544.5 144.9L546.3 144.9L548.1 145L549.9 145L551.7 145L553.5 145.1L555.3 145.1L557.1 145.2L558.9 145.2L560.7 145.2L562.5 145.3L564.3 145.3L566.1 145.4L567.9 145.4L569.7 145.4L571.5 145.5L573.3 145.5L575.1 145.5L576.9 145.6L578.7 145.6L580.5 145.6L582.3 145.7L584.1 145.7L585.9 145.7L587.7 145.8L589.5 145.8L591.3 145.8L593.1 145.9L594.9 145.9L596.7 145.9L598.5 146L600.3 146L602.1 146L603.9 146.1L605.7 146.1L607.5 146.1L609.3 146.1L611.1 146.2L612.9 146.2L614.7 146.2L616.5 146.3L618.3 146.3L620.1 146.3L621.9 146.3L623.7 146.4L625.5 146.4L627.3 146.4L629.1 146.4L630.9 146.5L632.7 146.5L634.5 146.5L636.3 146.6L638.1 146.6L639.9 146.6L641.7 146.6L643.5 146.6L645.3 146.7L647.1 146.7L648.9 146.7L650.7 146.7L652.5 146.8L654.3 146.8L656.1 146.8L657.9 146.8L659.7 146.9L661.5 146.9L663.3 146.9L665.1 146.9L666.9 146.9L668.7 147L670.5 147L672.3 147L674.1 147L675.9 147L677.7 147.1L679.5 147.1"/>
  <circle class="f1" cx="116.6" cy="273.8" r="5"/>
  <circle class="f2" cx="119.1" cy="148.9" r="5"/>
  <text x="191.6" y="249.2">without uplift: supersymmetric AdS minimum</text>
  <text x="257" y="78.7">with uplift D/σ³: metastable de Sitter minimum</text>
  <text x="380" y="316" text-anchor="middle">volume modulus σ</text>
  <text x="80" y="14" class="t2">V × 10¹⁵ (Planck units)</text>
  <text x="676" y="168" class="t2" text-anchor="end">V → 0 as σ → ∞: ten flat dimensions</text>
</svg>
<figcaption>The KKLT potential with the original paper’s illustrative parameters (W₀ = −10⁻⁴, A = 1, a = 0.1, D = 3 × 10⁻⁹). The uplift turns a negative minimum into a very slightly positive one behind a finite barrier. The vacuum can tunnel away to large volume, but its lifetime is enormous.</figcaption>
</figure>

This is the **KKLT** scenario (Kachru, Kallosh, Linde, Trivedi, 2003). The **Large Volume Scenario** (Balasubramanian, Berglund, Conlon, Quevedo, 2005) instead uses perturbative $\alpha'$ corrections to fix the volume at exponentially large values. Whether each step is under control, particularly the anti-brane uplift, has been disputed at length. In 2024 McAllister, Moritz, Nally and Schachner presented explicit Calabi–Yau orientifolds whose leading-order effective theory has KKLT de Sitter vacua with all moduli stabilized. They call them *candidates*, because uncomputed $\alpha'$ and $g_s$ corrections could still destroy them. The large number of flux choices is the origin of the **landscape** of vacua; see [The Landscape and the Swampland](frontiers-and-formalism.html#the-landscape-and-the-swampland).

## AdS/CFT Correspondence

**Holography** is the proposal that a quantum theory of gravity in a region of spacetime is exactly equivalent to a non-gravitational quantum field theory on its boundary, with one fewer dimension. Maldacena's 1997 **AdS/CFT correspondence** is the precise and best-tested example, and it is now one of the most widely used tools in theoretical physics.

### Maldacena's argument

Consider $N$ coincident D3-branes in Type IIB string theory and take the low-energy limit $\alpha' \to 0$ in two ways:

```mermaid
flowchart TD
    S["N coincident D3-branes in 10D Type IIB"]
    S --> O["View 1: branes as open-string endpoints<br/>(valid for small g_s N)"]
    S --> C["View 2: branes as a curved black 3-brane geometry<br/>(valid for large g_s N)"]
    O --> O2["Low energy: 4D N=4 U(N) super-Yang–Mills<br/>+ decoupled free supergravity far away"]
    C --> C2["Low energy: strings in the near-horizon region AdS5 x S5<br/>+ decoupled free supergravity far away"]
    O2 --> E["Cancel the common decoupled piece:<br/>N=4 SYM = Type IIB string theory on AdS5 x S5"]
    C2 --> E
```

<figure class="fig">
<svg viewBox="0 0 720 262" role="img" aria-label="Computed profile of the D3-brane geometry: a funnel opening into flat space on the right and an infinitely long throat of constant radius on the left.">
<defs><marker id="st-d2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <path class="w1" d="M40 114L45.4 114L50.7 114L56.1 114L61.5 114L66.9 114L72.2 114L77.6 114L83 114L88.3 114L93.7 114L99.1 114L104.5 114L109.8 114L115.2 114L120.6 114L125.9 114L131.3 114L136.7 114L142 114L147.4 114L152.8 114L158.2 114L163.5 114L168.9 114L174.3 114L179.6 114L185 114L190.4 114L195.8 114L201.1 114L206.5 114L211.9 114L217.2 114L222.6 114L228 114L233.4 114L238.7 114L244.1 114L249.5 114L254.8 114L260.2 114L265.6 114L270.9 114L276.3 114L281.7 114L287.1 114L292.4 114L297.8 114L303.2 114L308.5 114L313.9 114L319.3 114L324.7 114L330 114L335.4 114L340.8 114L346.1 114L351.5 114L356.9 114L362.3 114L367.6 114L373 114L378.4 114L383.7 114L389.1 114L394.5 114L399.9 114L405.2 114L410.6 114L416 113.9L421.4 113.9L426.8 113.9L432.2 113.8L437.6 113.8L443 113.7L448.4 113.6L453.9 113.4L459.4 113.1L465 112.8L470.7 112.4L476.4 111.7L482.4 110.9L488.5 109.9L494.8 108.6L501.5 106.9L508.5 104.9L516 102.6L524 99.9L532.6 96.8L541.9 93.3L551.9 89.3L562.8 84.9L574.7 80.1L587.6 74.8L601.7 68.9L617 62.4L633.8 55.4L652.1 47.6L672 39.2L690 31.5L690 248.5L672 240.8L652.1 232.4L633.8 224.6L617 217.6L601.7 211.1L587.6 205.2L574.7 199.9L562.8 195.1L551.9 190.7L541.9 186.7L532.6 183.2L524 180.1L516 177.4L508.5 175.1L501.5 173.1L494.8 171.4L488.5 170.1L482.4 169.1L476.4 168.3L470.7 167.6L465 167.2L459.4 166.9L453.9 166.6L448.4 166.4L443 166.3L437.6 166.2L432.2 166.2L426.8 166.1L421.4 166.1L416 166.1L410.6 166L405.2 166L399.9 166L394.5 166L389.1 166L383.7 166L378.4 166L373 166L367.6 166L362.3 166L356.9 166L351.5 166L346.1 166L340.8 166L335.4 166L330 166L324.7 166L319.3 166L313.9 166L308.5 166L303.2 166L297.8 166L292.4 166L287.1 166L281.7 166L276.3 166L270.9 166L265.6 166L260.2 166L254.8 166L249.5 166L244.1 166L238.7 166L233.4 166L228 166L222.6 166L217.2 166L211.9 166L206.5 166L201.1 166L195.8 166L190.4 166L185 166L179.6 166L174.3 166L168.9 166L163.5 166L158.2 166L152.8 166L147.4 166L142 166L136.7 166L131.3 166L125.9 166L120.6 166L115.2 166L109.8 166L104.5 166L99.1 166L93.7 166L88.3 166L83 166L77.6 166L72.2 166L66.9 166L61.5 166L56.1 166L50.7 166L45.4 166L40 166Z"/>
  <ellipse class="edge dash" cx="67.7" cy="140" rx="6" ry="26"/>
  <ellipse class="edge dash" cx="134.9" cy="140" rx="6" ry="26"/>
  <ellipse class="edge dash" cx="208.3" cy="140" rx="6" ry="26"/>
  <ellipse class="edge dash" cx="275.4" cy="140" rx="6" ry="26"/>
  <ellipse class="edge dash" cx="348.8" cy="140" rx="6" ry="26"/>
  <ellipse class="edge dash" cx="416" cy="140" rx="6" ry="26.1"/>
  <ellipse class="s2" cx="492.7" cy="140" rx="6.8" ry="31"/>
  <ellipse class="edge dash" cx="545.1" cy="140" rx="9.2" ry="48"/>
  <text x="492.7" y="92.8" text-anchor="middle">r = R</text>
  <text x="210" y="90" class="th" text-anchor="middle">throat: AdS₅ × S⁵, S⁵ radius fixed at R</text>
  <text x="210" y="200" class="t2" text-anchor="middle">depth is infinite; energies redshift to zero</text>
  <text x="640" y="145" class="th" text-anchor="middle">flat 10D</text>
  <path class="edge" marker-end="url(#st-d2)" d="M360 240H50"/>
  <text x="375" y="244" class="t2">towards the branes, r → 0</text>
</svg>
<figcaption>The geometry of N D3-branes, computed from the metric: horizontal distance is proper radial distance, height is the radius (r⁴ + R⁴)^¼ of the surrounding five-sphere. Far away the sphere grows as in flat space. Inside r = R it stops shrinking and the space becomes an endless throat, which is AdS₅ × S⁵.</figcaption>
</figure>

The conjecture is that the two descriptions agree for all values of the parameters, not just where both are computable.

### Dictionary

The parameters on the two sides are related by (in the most common convention)

$$g_{\text{YM}}^2 = 4\pi g_s, \qquad \lambda \equiv g_{\text{YM}}^2 N = \frac{R^4}{\alpha'^2},$$

where $R$ is the common radius of $AdS_5$ and $S^5$ and $\lambda$ is the ’t Hooft coupling. The $SO(4,2)$ isometry of $AdS_5$ is the conformal group of four-dimensional Minkowski space, and the $SO(6)$ isometry of $S^5$ is the R-symmetry of $\mathcal{N} = 4$ SYM. Each bulk field $\phi$ is dual to a boundary operator $\mathcal{O}$; the boundary value $\phi_0$ of the field acts as a source (Gubser–Klebanov–Polyakov, Witten):

$$Z_{\text{string}}\left[\phi \to \phi_0\right] = \left\langle \exp\left( \int d^4x \, \phi_0 \, \mathcal{O} \right) \right\rangle_{\text{CFT}}, \qquad \Delta(\Delta - 4) = m^2 R^2,$$

where the second relation fixes the scaling dimension $\Delta$ of $\mathcal{O}$ in terms of the mass $m$ of a bulk scalar. The massless dilaton, for example, gives $\Delta = 4$: its dual is the Lagrangian density $\sim \operatorname{Tr} F^2$, and shifting the boundary value of the dilaton changes the gauge coupling. A bulk scalar with $m^2R^2 = -4$, the lowest value AdS tolerates, has $\Delta = 2$.

The power of the correspondence is that it is a **strong–weak duality**:

| Regime | Boundary gauge theory | Bulk string theory |
|---|---|---|
| $\lambda \ll 1$ | Weakly coupled; perturbation theory works | Highly curved, stringy; hard |
| $\lambda \gg 1$, $N \to \infty$ | Strongly coupled; hard | Classical supergravity; tractable |
| $1/N$ corrections | Non-planar diagrams | String loops, quantum gravity ($G_N \propto 1/N^2$) |

Integrability of planar $\mathcal{N} = 4$ SYM allows some quantities, such as the spectrum of operator dimensions, to be computed at all $\lambda$, interpolating between the two regimes and providing the most detailed checks of the conjecture.

### Other examples and generalizations

| Branes | Bulk geometry | Boundary theory |
|---|---|---|
| $N$ D3-branes | $AdS_5 \times S^5$ | $\mathcal{N} = 4$ $SU(N)$ SYM in 4D |
| $N$ M2-branes | $AdS_4 \times S^7/\mathbb{Z}_k$ | ABJM Chern–Simons-matter theory in 3D |
| $N$ M5-branes | $AdS_7 \times S^4$ | 6D $\mathcal{N} = (2,0)$ superconformal theory |
| D1–D5 system | $AdS_3 \times S^3 \times T^4$ | 2D CFT related to the symmetric orbifold $\mathrm{Sym}^N(T^4)$ |

For the $AdS_3$ case with one unit of NS–NS flux, Eberhardt, Gaberdiel, and Gopakumar (2018–2019) showed that the worldsheet theory is exactly dual to the free symmetric-product CFT, one of the few settings in which the correspondence has been derived rather than conjectured. Non-conformal and non-supersymmetric generalizations (holographic QCD models, black-brane plasma) and non-AdS proposals (dS/CFT, flat-space and celestial holography) are covered on [Criticisms & Research Frontiers](frontiers-and-formalism.html#holography-and-quantum-information).

### Applications

- **Strongly coupled plasmas.** The ratio of shear viscosity to entropy density is $\eta/s = 1/(4\pi)$ for any gauge theory with a classical Einstein-gravity dual (Kovtun, Son, Starinets, 2005), close to values inferred for the quark–gluon plasma at RHIC and the LHC.
- **Condensed matter.** Holographic models of non-Fermi liquids, strange metals, and superconductors ("AdS/CMT") give qualitative insight into strongly coupled systems without quasiparticles.
- **Quantum gravity.** Black holes in AdS are dual to thermal states of an ordinary unitary quantum system, so black-hole evaporation must preserve information. How gravity manages this is the subject of the [Page-curve results](../qft-frontiers.html#entanglement-black-holes-and-islands).
- **Quantum information.** Entanglement entropy, error correction, and complexity have precise bulk duals (see [Holography and Quantum Information](frontiers-and-formalism.html#holography-and-quantum-information)).

## Black Holes in String Theory

### Microscopic entropy

A black hole has **Bekenstein–Hawking entropy** proportional to its horizon area,

$$S_{\text{BH}} = \frac{A}{4 G_N} \quad \left(\text{with } \hbar = c = k_B = 1\right).$$

Statistical mechanics says entropy counts microstates, but classical general relativity offers no microstates to count. In 1996 **Strominger and Vafa** computed this entropy microscopically for a class of supersymmetric, extremal five-dimensional black holes. The black hole is built from $Q_1$ D1-branes and $Q_5$ D5-branes wrapped on a compact space, carrying $N$ units of momentum along the D1 direction. At weak coupling the bound states are described by a two-dimensional CFT, whose asymptotic density of states (Cardy's formula) gives

$$S_{\text{micro}} = 2\pi \sqrt{Q_1 Q_5 N}.$$

For $Q_1 = Q_5 = N = 10$ this is $S \approx 199$, or about $e^{199}$ states. At strong coupling the same charges form a black hole whose horizon area yields exactly the same result, including the factor $1/4$. Supersymmetry protects the count as the coupling is varied. The agreement has since been extended to near-extremal, rotating, and four-dimensional black holes, and to subleading corrections in the charges, the most quantitatively precise evidence that string theory captures correct quantum-gravity degrees of freedom. The exact degeneracies are compared with the area law on the [formalism page](string-theory-formalism.html#the-strominger-vafa-calculation). Extending the count to realistic, non-supersymmetric black holes such as Schwarzschild or Kerr remains open.

### Fuzzballs and microstate geometries

The **fuzzball proposal** (Mathur and collaborators) holds that individual microstates of a black hole are horizonless, smooth geometries that differ from the classical solution out to the horizon scale; the classical black hole is a coarse-grained average. Large families of such supergravity solutions ("microstate geometries", including superstrata) have been constructed for supersymmetric black holes, though they account for only part of the entropy. The proposal would resolve the information paradox by removing the horizon, and it competes with the island/QES picture, in which semiclassical geometry is retained but the entropy of radiation is computed differently.

### Correspondence principle

As a Schwarzschild black hole shrinks, its horizon eventually reaches the string length. At that point, the black hole's entropy matches, up to factors of order one, the entropy of a highly excited string state of the same mass (Horowitz and Polchinski, 1996). This suggests that black holes and long string states are two ends of a single continuum, with no discontinuity at the transition.

## Cosmological Applications

String theory enters cosmology mainly through inflation, dark energy, and relics:

- **Brane worlds.** If Standard Model fields live on D-branes, gravity alone propagates in the extra dimensions. This allows millimetre-scale (ADD, 1998) or strongly warped (Randall–Sundrum, 1999) extra dimensions and motivates the low-string-scale scenarios tested at colliders.
- **String inflation.** Brane–antibrane inflation (KKLMMT, 2003), DBI inflation, axion monodromy, and inflation driven by Kähler moduli are the principal constructions. All require stabilized moduli, which is the main technical obstacle.
- **Dark energy.** Whether string theory has long-lived de Sitter vacua, or instead requires dynamical dark energy, is one of the field's central open questions, and one that [survey data](frontiers-and-formalism.html#observational-pressure) now bear on.
- **Relics.** Cosmic superstrings, light axions, and moduli are generic outputs of compactifications.

Their observational status is discussed on [Criticisms & Research Frontiers](frontiers-and-formalism.html#experimental-signatures-and-phenomenology).

## See also

- [Criticisms & Research Frontiers](frontiers-and-formalism.html): the landscape, the Swampland and experimental prospects.
- [Graduate Formalism](string-theory-formalism.html): derivations of the D-brane action and the AdS/CFT dictionary.
- [QFT Frontiers](../qft-frontiers.html): AdS/CFT, the conformal bootstrap and the Page curve from the field-theory side.
- [Black Holes](../relativity/black-holes.html): the classical geometry whose entropy string theory counts.
