---
layout: docs
title: "String Theory: Graduate Formalism"
description: "Graduate reference for the machinery of string theory: worldsheet conformal field theory, BRST, the superstring, D-brane actions, compactification, holography, microstate counting and topological strings."
permalink: /docs/physics/string-theory/string-theory-formalism.html
---

This page collects the formal machinery of string theory with conventions fixed and results stated precisely. It assumes quantum field theory, Lie groups and basic differential geometry. Conventions follow Polchinski: mostly-plus metric, $\alpha' = \ell_s^2$, closed-string oscillators $\alpha_n, \tilde\alpha_n$. For the physical picture read the [overview](./) and [D-Branes, Dualities & M-Theory](dualities-and-branes.html) first; this page does not repeat it.

One idea organizes everything: **a consistent string background is a two-dimensional conformal field theory**, and every spacetime statement (dimension, field equations, supersymmetry, duality) is a statement about that theory.

The logical dependencies of the sections below:

```mermaid
flowchart TD
    P[Polyakov action] --> CFT[Worldsheet CFT<br/>Virasoro, central charge]
    CFT --> Crit[Weyl anomaly<br/>D = 26 / D = 10]
    CFT --> BRST[BRST cohomology<br/>physical states]
    BRST --> Amp[Vertex operators<br/>genus expansion]
    CFT --> RNS[RNS superstring<br/>GSO projection]
    RNS --> Five[Five 10D superstrings]
    GS[Green-Schwarz /<br/>pure spinor] --> Five
    Five --> Dbr[D-branes<br/>DBI + CS actions]
    Five --> Comp[Compactification<br/>CY, fluxes, moduli]
    Five --> Web[Duality web<br/>M-theory]
    Dbr --> Holo[AdS/CFT]
    Dbr --> BH[Black-hole<br/>microstates]
    Comp --> Top[Topological strings<br/>mirror symmetry]
    Comp --> Swamp[Landscape and<br/>swampland]
    Holo --> RT[Holographic<br/>entanglement]
```

## Worldsheet Conformal Field Theory

A string sweeps out a two-dimensional **worldsheet** $\Sigma$, embedded in $D$-dimensional spacetime by the maps $X^{\mu}(\sigma^0,\sigma^1)$. After gauge fixing, quantizing the string is exactly the problem of a two-dimensional **conformal field theory** on $\Sigma$: the spectrum, interactions, and consistency conditions of the string are all properties of this CFT.

### Polyakov Action and Its Symmetries

The **Polyakov action** introduces an independent worldsheet metric $h_{ab}$:

$$S_P = -\frac{1}{4\pi\alpha'} \int d^2\sigma \, \sqrt{-h} \, h^{ab} \partial_a X^{\mu} \partial_b X^{\nu} G_{\mu\nu}(X)$$

Here $\alpha' = \ell_s^2$ is the **Regge slope**, related to the string tension by $T = 1/(2\pi\alpha')$, and $G_{\mu\nu}$ is the spacetime metric. Eliminating $h_{ab}$ through its equation of motion, $T_{ab}=0$, recovers the Nambu-Goto area action. The action has three symmetries:

| Symmetry | Transformation | Type |
|---|---|---|
| Spacetime Poincaré (flat $G_{\mu\nu}=\eta_{\mu\nu}$) | $X^\mu \to \Lambda^\mu{}_\nu X^\nu + a^\mu$ | Global (worldsheet view) |
| Worldsheet diffeomorphisms | $\sigma^a \to \sigma'^a(\sigma)$ | Local |
| Weyl rescaling | $h_{ab}\to e^{2\omega(\sigma)}h_{ab}$ | Local |

Diffeomorphisms and Weyl rescalings together have three gauge parameters, matching the three components of the symmetric $h_{ab}$, so the metric is locally pure gauge. **Conformal gauge** sets $h_{ab} = e^{2\omega}\eta_{ab}$. After a Wick rotation, and in complex coordinates $z = e^{\tau_E - i\sigma^1}$ that map the Euclidean cylinder to the plane, the action for flat target space becomes

$$S = \frac{1}{2\pi\alpha'} \int d^2z \, \partial X^{\mu}\,\bar{\partial}X_{\mu}, \qquad d^2z = 2\,d\sigma^1 d\sigma^2,$$

with $\partial \equiv \partial_z$ and $\bar{\partial} \equiv \partial_{\bar z}$. The equation of motion $\partial\bar{\partial}X^{\mu}=0$ splits each field into independent **holomorphic** (left-moving) and **antiholomorphic** (right-moving) parts. Conformal gauge leaves a residual symmetry, the infinite-dimensional group of conformal transformations $z \to f(z)$. That symmetry is what makes the worldsheet theory a CFT.

### Mode Expansion and the OPE

For the closed string,

$$X^{\mu}(z,\bar{z}) = x^{\mu} - \frac{i\alpha'}{2} p^{\mu} \ln|z|^2 + i\sqrt{\frac{\alpha'}{2}} \sum_{n\neq 0} \frac{1}{n}\left(\alpha^{\mu}_n z^{-n} + \tilde{\alpha}^{\mu}_n \bar{z}^{-n}\right),$$

and canonical quantization gives

$$[\alpha^{\mu}_m, \alpha^{\nu}_n] = m\,\delta_{m+n,0}\,\eta^{\mu\nu}, \qquad [\tilde{\alpha}^{\mu}_m, \tilde{\alpha}^{\nu}_n] = m\,\delta_{m+n,0}\,\eta^{\mu\nu}, \qquad [x^{\mu},p^{\nu}]=i\eta^{\mu\nu}.$$

Because $\eta^{00}=-1$, timelike oscillators $\alpha^0_{-n}$ create **negative-norm states**. Removing them is the job of the gauge constraints, imposed in one of the three ways described below. The basic **operator product expansion** of the free boson is

$$X^{\mu}(z,\bar{z})\,X^{\nu}(0,0) \sim -\frac{\alpha'}{2}\eta^{\mu\nu}\ln|z|^2,$$

and every free-field correlator follows from it by Wick contraction.

### Stress Tensor and the Virasoro Algebra

The holomorphic **stress tensor** and its modes are

$$T(z) = -\frac{1}{\alpha'}:\partial X^{\mu}\partial X_{\mu}:, \qquad T(z) = \sum_n \frac{L_n}{z^{n+2}}, \qquad L_n = \frac{1}{2}\sum_m :\alpha_{n-m}\cdot\alpha_m:,$$

with $\alpha^\mu_0 = \sqrt{\alpha'/2}\,p^\mu$. The $TT$ OPE defines the **central charge** $c$:

$$T(z)\,T(w) \sim \frac{c/2}{(z-w)^4} + \frac{2T(w)}{(z-w)^2} + \frac{\partial T(w)}{z-w},$$

which is equivalent to the **Virasoro algebra**

$$[L_m, L_n] = (m-n)L_{m+n} + \frac{c}{12} m(m^2-1)\delta_{m+n,0}.$$

Each free boson contributes $c=1$, so $D$ bosons give $c = D$. A **primary field** of weight $(h,\tilde h)$ satisfies

$$T(z)\,\mathcal{O}(w,\bar w) \sim \frac{h\,\mathcal{O}(w,\bar w)}{(z-w)^2} + \frac{\partial\mathcal{O}(w,\bar w)}{z-w}.$$

$L_0 + \tilde L_0$ generates dilations, which play the role of the worldsheet Hamiltonian in radial quantization, and $L_0 - \tilde L_0$ generates rotations. Invariance under $\sigma^1\to\sigma^1+2\pi$ imposes **level matching**, $L_0 = \tilde L_0$, on physical closed-string states.

### Critical Dimension and the Weyl Anomaly

Weyl invariance is a gauge symmetry, so it has to survive quantization. If it does not, the conformal factor $\omega$ becomes dynamical and the theory is inconsistent. In a curved worldsheet metric the quantum trace of the stress tensor is

$$T^a{}_a = -\frac{c_{\text{tot}}}{12}R^{(2)},$$

where $R^{(2)}$ is the worldsheet Ricci scalar and $c_{\text{tot}} = c_{\text{matter}} + c_{\text{gh}}$. The reparametrization ghosts contribute $c_{\text{gh}}=-26$ (see [BRST Quantization](#brst-quantization)), so the anomaly cancels only when

$$c_{\text{matter}} = 26 \quad\Longrightarrow\quad D = 26 \quad(\text{bosonic string}).$$

**Light-cone gauge** gives the same answer another way ([worked through on the overview page](./#the-critical-dimension)). Only the $D-2$ transverse oscillators remain, and the normal-ordering constant is a zeta-regularized zero-point energy:

$$a = -\frac{D-2}{2}\sum_{n=1}^{\infty} n = -\frac{D-2}{2}\,\zeta(-1) = \frac{D-2}{24}.$$

Closure of the Lorentz algebra, specifically $[J^{i-},J^{j-}]=0$, requires $a=1$ and hence $D=26$. The resulting mass formulas are

$$\text{open:}\quad \alpha' M^2 = N - 1, \qquad \text{closed:}\quad \alpha' M^2 = 2\left(N + \tilde N - 2\right) = 4(N-1), \quad N = \tilde N,$$

with $N = \sum_{n>0}\alpha_{-n}\cdot\alpha_n$. The ground state has $M^2<0$: this is the bosonic-string **tachyon**, a sign that the perturbative vacuum is unstable. At the first excited level the open string gives a massless vector with $D-2 = 24$ transverse polarizations, and the closed string gives the massless $g_{\mu\nu}$, $B_{\mu\nu}$, and $\Phi$.

More generally, in a curved background the Weyl anomaly becomes a set of **beta functions** for the spacetime fields. At leading order in $\alpha'$,

$$\beta^G_{\mu\nu} = \alpha' R_{\mu\nu} + 2\alpha'\nabla_\mu\nabla_\nu\Phi - \frac{\alpha'}{4}H_{\mu\lambda\omega}H_\nu{}^{\lambda\omega} + O(\alpha'^2),$$

together with analogous equations for $B$ and $\Phi$. Setting all of them to zero reproduces the equations of motion of $D$-dimensional supergravity: **Einstein's equations follow from worldsheet conformal invariance**.

### Vertex Operators and the Genus Expansion

The **state-operator correspondence** of radial quantization maps each asymptotic string state to a local operator on $\Sigma$. Emitting or absorbing a string corresponds to integrating a **vertex operator** of weight $(1,1)$, which makes the integral Weyl-invariant.

The **tachyon** vertex operator is

$$V_T = g_s \int d^2z \, :e^{ik\cdot X}:, \qquad \alpha' k^2 = 4,$$

and $e^{ik\cdot X}$ has weight $(\alpha'k^2/4,\ \alpha'k^2/4)$. The massless closed-string states come from

$$V = \frac{2 g_s}{\alpha'}\,\zeta_{\mu\nu} \int d^2z \, :\partial X^{\mu}\,\bar{\partial}X^{\nu}\,e^{ik\cdot X}:, \qquad k^2 = 0, \quad k^{\mu}\zeta_{\mu\nu}=k^{\nu}\zeta_{\mu\nu}=0.$$

The symmetric traceless part of $\zeta_{\mu\nu}$ is the graviton, the antisymmetric part is the Kalb-Ramond field $B_{\mu\nu}$, and the trace is the dilaton $\Phi$. In the superstring, the zero-picture vertex operator adds fermion bilinears, schematically

$$V^{(0,0)} \propto \zeta_{\mu\nu} \int d^2z \, :\left(i\partial X^{\mu} + \frac{\alpha'}{2}\,k\cdot\psi\,\psi^{\mu}\right)\left(i\bar\partial X^{\nu} + \frac{\alpha'}{2}\,k\cdot\tilde\psi\,\tilde\psi^{\nu}\right)e^{ik\cdot X}:.$$

On the sphere, three vertex operators are fixed to absorb the volume of the conformal Killing group $SL(2,\mathbb{C})$, and the remaining $n-3$ are integrated:

$$A_n \sim g_s^{n-2}\int \prod_{i=4}^{n} d^2z_i \, \big\langle\, c\tilde c V_1(z_1)\;c\tilde c V_2(z_2)\;c\tilde c V_3(z_3)\prod_{i\ge 4} V_i(z_i)\,\big\rangle_{S^2}.$$

Because the Euler characteristic of a genus-$g$ surface is $\chi = 2-2g$, the full perturbative S-matrix is a sum over topologies weighted by $g_s^{-\chi}$:

<figure class="fig">
<svg viewBox="0 0 720 236" role="img" aria-label="A sphere, a torus and a genus-two surface, each with four marked points for the external strings, weighted by increasing powers of the string coupling.">
  <ellipse class="w1" cx="110" cy="95" rx="62" ry="58"/>
  <path class="s1 dash" d="M48 95A62 16 0 0 0 172 95"/>
  <ellipse class="w1" cx="335" cy="95" rx="92" ry="58"/>
  <path class="s1" d="M297 90Q335 118 373 90M306 95Q335 76 364 95"/>
  <path class="w1" d="M480 95C480 28 560 32 590 52C620 32 700 28 700 95C700 162 620 158 590 138C560 158 480 162 480 95Z"/>
  <path class="s1" d="M510 90Q538 114 566 90M517 95Q538 78 559 95M614 90Q642 114 670 90M621 95Q642 78 663 95"/>
  <circle class="f2" cx="75" cy="65" r="4"/>
  <circle class="f2" cx="145" cy="65" r="4"/>
  <circle class="f2" cx="75" cy="128" r="4"/>
  <circle class="f2" cx="145" cy="128" r="4"/>
  <circle class="f2" cx="262" cy="75" r="4"/>
  <circle class="f2" cx="408" cy="75" r="4"/>
  <circle class="f2" cx="262" cy="118" r="4"/>
  <circle class="f2" cx="408" cy="118" r="4"/>
  <circle class="f2" cx="500" cy="65" r="4"/>
  <circle class="f2" cx="680" cy="65" r="4"/>
  <circle class="f2" cx="500" cy="128" r="4"/>
  <circle class="f2" cx="680" cy="128" r="4"/>
  <text x="215" y="100" class="th" text-anchor="middle">+</text>
  <text x="453" y="100" class="th" text-anchor="middle">+</text>
  <text x="110" y="182" class="th" text-anchor="middle">sphere, χ = 2</text>
  <text x="110" y="204" text-anchor="middle">gₛⁿ⁻²</text>
  <text x="110" y="224" class="t2" text-anchor="middle">tree level</text>
  <text x="335" y="182" class="th" text-anchor="middle">torus, χ = 0</text>
  <text x="335" y="204" text-anchor="middle">gₛⁿ</text>
  <text x="335" y="224" class="t2" text-anchor="middle">one loop</text>
  <text x="590" y="182" class="th" text-anchor="middle">genus 2, χ = −2</text>
  <text x="590" y="204" text-anchor="middle">gₛⁿ⁺²</text>
  <text x="590" y="224" class="t2" text-anchor="middle">two loops</text>
</svg>
<figcaption>The whole perturbation series for four external strings (orange dots, inserted as vertex operators), one closed oriented surface per loop order. Field theory needs a growing list of diagrams at each order; the integral over the shapes of a single surface contains all of them.</figcaption>
</figure>

Each topology contributes exactly one term, with no separate diagrams to sum. The ultraviolet region of field-theory loop integrals is excluded by **modular invariance**. On the torus, the modular parameter $\tau$ is integrated over the fundamental domain $\mathcal{F}$ of $SL(2,\mathbb{Z})$ instead of the full upper half-plane:

$$Z_{T^2} \propto V_{26}\int_{\mathcal{F}} \frac{d^2\tau}{\tau_2^{2}}\;\tau_2^{-12}\,\big|\eta(\tau)\big|^{-48},$$

where $\eta$ is the Dedekind eta function. 

<figure class="fig">
<svg viewBox="0 0 720 318" role="img" aria-label="The fundamental domain of the modular group in the upper half-plane, a vertical strip of width one above the unit circle, which excludes the region near the real axis.">
<defs><marker id="st-f1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <path class="w1" d="M255 20L255 160.1L258.5 158.1L262.1 156.3L265.7 154.5L269.4 152.8L273.1 151.2L276.8 149.7L280.6 148.4L284.4 147.1L288.3 145.9L292.2 144.9L296.1 143.9L300 143L304 142.3L307.9 141.6L311.9 141.1L315.9 140.7L319.9 140.3L324 140.1L328 140L332 140L336 140.1L340.1 140.3L344.1 140.7L348.1 141.1L352.1 141.6L356 142.3L360 143L363.9 143.9L367.8 144.9L371.7 145.9L375.6 147.1L379.4 148.4L383.2 149.7L386.9 151.2L390.6 152.8L394.3 154.5L397.9 156.3L401.5 158.1L405 160.1L405 20Z"/>
  <path class="axis" d="M60 290L610 290"/>
  <path class="edge dash" d="M330 290L329.9 284L329.5 278.1L328.9 272.1L328.1 266.2L327 260.4L325.8 254.5L324.2 248.8L322.5 243.1L320.5 237.5L318.3 231.9L315.9 226.5L313.2 221.1L310.4 215.9L307.3 210.7L304.1 205.7L300.6 200.9L297 196.1L293.2 191.6L289.2 187.1L285 182.9L280.7 178.8L276.2 174.9L271.5 171.1L266.7 167.6L261.8 164.3L256.7 161.1L251.5 158.2L246.2 155.4L240.8 152.9L235.3 150.6L229.7 148.5L224.1 146.6L218.3 145L212.5 143.6L206.7 142.4L200.8 141.5L194.9 140.7L188.9 140.3L183 140L177 140L171.1 140.3L165.1 140.7L159.2 141.5L153.3 142.4L147.5 143.6L141.7 145L135.9 146.6L130.3 148.5L124.7 150.6L119.2 152.9L113.8 155.4L108.5 158.2L103.3 161.1L98.2 164.3L93.3 167.6L88.5 171.1L83.8 174.9L79.3 178.8L75 182.9L70.8 187.1L66.8 191.6L63 196.1"/>
  <path class="edge dash" d="M480 290L479.9 284L479.5 278.1L478.9 272.1L478.1 266.2L477 260.4L475.8 254.5L474.2 248.8L472.5 243.1L470.5 237.5L468.3 231.9L465.9 226.5L463.2 221.1L460.4 215.9L457.3 210.7L454.1 205.7L450.6 200.9L447 196.1L443.2 191.6L439.2 187.1L435 182.9L430.7 178.8L426.2 174.9L421.5 171.1L416.7 167.6L411.8 164.3L406.7 161.1L401.5 158.2L396.2 155.4L390.8 152.9L385.3 150.6L379.7 148.5L374.1 146.6L368.3 145L362.5 143.6L356.7 142.4L350.8 141.5L344.9 140.7L338.9 140.3L333 140L327 140L321.1 140.3L315.1 140.7L309.2 141.5L303.3 142.4L297.5 143.6L291.7 145L285.9 146.6L280.3 148.5L274.7 150.6L269.2 152.9L263.8 155.4L258.5 158.2L253.3 161.1L248.2 164.3L243.3 167.6L238.5 171.1L233.8 174.9L229.3 178.8L225 182.9L220.8 187.1L216.8 191.6L213 196.1L209.4 200.9L205.9 205.7L202.7 210.7L199.6 215.9L196.8 221.1L194.1 226.5L191.7 231.9L189.5 237.5L187.5 243.1L185.8 248.8L184.2 254.5L183 260.4L181.9 266.2L181.1 272.1L180.5 278.1L180.1 284L180 290"/>
  <path class="edge dash" d="M607.3 210.7L604.1 205.7L600.6 200.9L597 196.1L593.2 191.6L589.2 187.1L585 182.9L580.7 178.8L576.2 174.9L571.5 171.1L566.7 167.6L561.8 164.3L556.7 161.1L551.5 158.2L546.2 155.4L540.8 152.9L535.3 150.6L529.7 148.5L524.1 146.6L518.3 145L512.5 143.6L506.7 142.4L500.8 141.5L494.9 140.7L488.9 140.3L483 140L477 140L471.1 140.3L465.1 140.7L459.2 141.5L453.3 142.4L447.5 143.6L441.7 145L435.9 146.6L430.3 148.5L424.7 150.6L419.2 152.9L413.8 155.4L408.5 158.2L403.3 161.1L398.2 164.3L393.3 167.6L388.5 171.1L383.8 174.9L379.3 178.8L375 182.9L370.8 187.1L366.8 191.6L363 196.1L359.4 200.9L355.9 205.7L352.7 210.7L349.6 215.9L346.8 221.1L344.1 226.5L341.7 231.9L339.5 237.5L337.5 243.1L335.8 248.8L334.2 254.5L333 260.4L331.9 266.2L331.1 272.1L330.5 278.1L330.1 284L330 290"/>
  <path class="edge dash" d="M255 20L255 290"/>
  <path class="edge dash" d="M405 20L405 290"/>
  <path class="s1" d="M255 160.1L258.5 158.1L262.1 156.3L265.7 154.5L269.4 152.8L273.1 151.2L276.8 149.7L280.6 148.4L284.4 147.1L288.3 145.9L292.2 144.9L296.1 143.9L300 143L304 142.3L307.9 141.6L311.9 141.1L315.9 140.7L319.9 140.3L324 140.1L328 140L332 140L336 140.1L340.1 140.3L344.1 140.7L348.1 141.1L352.1 141.6L356 142.3L360 143L363.9 143.9L367.8 144.9L371.7 145.9L375.6 147.1L379.4 148.4L383.2 149.7L386.9 151.2L390.6 152.8L394.3 154.5L397.9 156.3L401.5 158.1L405 160.1"/>
  <path class="s1" d="M255 20L255 160.1"/>
  <path class="s1" d="M405 20L405 160.1"/>
  <circle class="f2" cx="330" cy="140" r="4"/>
  <text x="330" y="160" class="ti" text-anchor="middle">τ = i</text>
  <circle class="f2" cx="405" cy="160.1" r="4"/>
  <circle class="f2" cx="255" cy="160.1" r="4"/>
  <text x="330" y="72.5" class="th" text-anchor="middle">fundamental domain</text>
  <text x="330" y="90.5" class="t2" text-anchor="middle">integrate here once</text>
  <rect class="box" x="225" y="226" width="210" height="46" rx="5"/>
  <text x="330" y="245" text-anchor="middle">τ₂ → 0: the ultraviolet region</text>
  <text x="330" y="263" class="t2" text-anchor="middle">only copies of the strip above</text>
  <path class="edge" marker-end="url(#st-f1)" d="M423 60V25"/>
  <text x="432" y="44" class="t2">τ₂ → ∞: long thin tube, infrared</text>
  <text x="180" y="308" class="t2" text-anchor="middle">−1</text>
  <text x="255" y="308" class="t2" text-anchor="middle">−½</text>
  <text x="330" y="308" class="t2" text-anchor="middle">0</text>
  <text x="405" y="308" class="t2" text-anchor="middle">½</text>
  <text x="480" y="308" class="t2" text-anchor="middle">1</text>
  <text x="596" y="308" class="ti" text-anchor="end">Re τ</text>
</svg>
<figcaption>Every torus shape appears once in the shaded region. A particle loop would integrate the strip |Re τ| ≤ ½ all the way down to τ₂ = 0, where its ultraviolet divergence lives. For the string that region is a repeat of shapes already counted, so it is left out.</figcaption>
</figure>

For the bosonic string this integral still diverges, but in the *infrared* region $\tau_2 \to \infty$, because of the tachyon: $|\eta|^{-48} \sim e^{4\pi\tau_2}$. For the type-II superstring it vanishes identically, as described in [Spectrum and Spacetime Supersymmetry](#spectrum-and-spacetime-supersymmetry).

### BRST Quantization

Covariant quantization with manifest Lorentz invariance uses the **Faddeev-Popov** procedure, which introduces anticommuting **ghosts** $(b,c)$ of weights $(2,-1)$:

$$b(z)\,c(w) \sim \frac{1}{z-w}, \qquad T_{\text{gh}} = -2\,b\,\partial c - (\partial b)\,c, \qquad c_{\text{gh}} = -26.$$

The **BRST current** and charge are

$$j_B = c\,T_{\text{m}} + \,:b\,c\,\partial c: + \frac{3}{2}\partial^2 c, \qquad Q_B = \oint \frac{dz}{2\pi i}\,j_B,$$

with an antiholomorphic copy for the closed string. **Nilpotency** $Q_B^2=0$ holds if and only if $c_{\text{m}}=26$, which is the critical-dimension condition in cohomological form. Physical states are the **BRST cohomology**:

$$Q_B\lvert\psi\rangle = 0, \qquad \lvert\psi\rangle \sim \lvert\psi\rangle + Q_B\lvert\chi\rangle.$$

For the closed string one also imposes $b_0^- \lvert\psi\rangle = L_0^-\lvert\psi\rangle = 0$, where $b_0^- = b_0-\tilde b_0$ and $L_0^- = L_0 - \tilde L_0$; this is where level matching enters. The **no-ghost theorem** states that the cohomology at the appropriate ghost number has a positive-definite inner product and is isomorphic to the light-cone Hilbert space. Unintegrated vertex operators have the form $c\tilde c\,V$ with $V$ a weight-$(1,1)$ matter primary. At higher genus, $b$-ghost insertions contracted with Beltrami differentials supply the measure on moduli space. The same structure extended off-shell underlies **string field theory**, whose Batalin-Vilkovisky formulation (Zwiebach; Sen and Zwiebach) has been used since the late 2010s to settle subtle issues in the D-instanton and unitarity analysis of perturbative string amplitudes.

The three quantization schemes compared:

| Scheme | Manifest Lorentz? | Ghosts? | How negative norms are removed | Best for |
|---|---|---|---|---|
| Old covariant (OCQ) | Yes | No | Virasoro constraints $L_{n>0}\lvert\psi\rangle=0$, $(L_0-1)\lvert\psi\rangle=0$ | Historical; quick spectrum checks |
| Light-cone gauge | No | No | Solve constraints; keep only $D-2$ transverse oscillators | Spectrum, critical dimension, GS superstring |
| BRST | Yes | $b,c$ (and $\beta,\gamma$) | $Q_B$ cohomology | Amplitudes, string field theory, curved backgrounds |

## Superstring Theory: RNS Formalism

The bosonic string has a tachyon and no spacetime fermions. Both problems are fixed by **worldsheet supersymmetry**, which pairs each $X^{\mu}$ with a Majorana fermion $\psi^{\mu}$. The **Ramond-Neveu-Schwarz (RNS)** formalism makes worldsheet supersymmetry manifest. Spacetime supersymmetry only appears after the **GSO projection**.

### Worldsheet Supersymmetry

In superconformal gauge the RNS action is

$$S = -\frac{1}{4\pi\alpha'} \int d^2\sigma \left(\partial_{\alpha}X^{\mu}\partial^{\alpha}X_{\mu} + \bar\psi^{\mu}\rho^{\alpha}\partial_{\alpha}\psi_{\mu}\right),$$

with two-dimensional Dirac matrices $\{\rho^{\alpha},\rho^{\beta}\}=2\eta^{\alpha\beta}$. It is invariant under

$$\delta X^{\mu} = \bar\epsilon\,\psi^{\mu}, \qquad \delta\psi^{\mu} = \rho^{\alpha}\partial_{\alpha}X^{\mu}\,\epsilon.$$

Besides $T(z)$, the theory has a fermionic **supercurrent**, written here with $\psi^\mu$ rescaled to be dimensionless, $\psi^\mu(z)\psi^\nu(0) \sim \eta^{\mu\nu}/z$:

$$G(z) = i\sqrt{\frac{2}{\alpha'}}\,\psi^{\mu}\partial X_{\mu} = \sum_r \frac{G_r}{z^{r+3/2}},$$

and together they generate the $\mathcal{N}=1$ **superconformal algebra**:

$$[L_m, G_r] = \left(\frac{m}{2} - r\right)G_{m+r}, \qquad \{G_r, G_s\} = 2L_{r+s} + \frac{c}{12}\left(4r^2 - 1\right)\delta_{r+s,0},$$

plus the Virasoro algebra for the $L_m$. Each $(X,\psi)$ pair contributes $c = 1 + \tfrac{1}{2} = \tfrac{3}{2}$, so $c_{\text{m}} = \tfrac{3D}{2}$. The superconformal ghosts $(b,c)$ and $(\beta,\gamma)$ contribute $c_{\text{gh}} = -26 + 11 = -15$, and anomaly cancellation, $\tfrac{3D}{2}=15$, gives the **superstring critical dimension**

$$D = 10.$$

### NS and R Sectors

The worldsheet fermions can be periodic or antiperiodic around the closed string. This gives two **sectors**:

| Sector | Boundary condition | Modes | Ground state | Normal-ordering constant (open string) |
|---|---|---|---|---|
| Neveu-Schwarz (NS) | $\psi^{\mu}(\sigma+2\pi)=-\psi^{\mu}(\sigma)$ | $\psi_r,\ r\in\mathbb{Z}+\tfrac{1}{2}$ | Spacetime scalar (tachyonic) | $a_{\text{NS}} = \tfrac{1}{2}$ |
| Ramond (R) | $\psi^{\mu}(\sigma+2\pi)=+\psi^{\mu}(\sigma)$ | $\psi_n,\ n\in\mathbb{Z}$ | Spacetime spinor | $a_{\text{R}} = 0$ |

In the R sector the zero modes satisfy $\{\psi^{\mu}_0,\psi^{\nu}_0\}=\eta^{\mu\nu}$. This is a $D$-dimensional **Clifford algebra**, so the ground state must be a spacetime spinor, and this is where spacetime fermions come from. The open-string mass formula is $\alpha' M^2 = N - a$. In the NS sector the ground state is a tachyon, and the first excited state $\psi^{\mu}_{-1/2}\lvert 0\rangle_{\text{NS}}$ is a massless vector.

### GSO Projection

Consistency (modular invariance of the one-loop amplitude, mutual locality of vertex operators, and absence of the tachyon) requires the **Gliozzi-Scherk-Olive projection** onto definite worldsheet fermion parity $(-1)^F$. In the NS sector,

$$F = \sum_{r>0} \psi_{-r}\cdot\psi_r,$$

and $(-1)^F$ is defined to be $-1$ on the NS ground state. Keeping the states with $(-1)^F = +1$ removes the tachyon and keeps $\psi^{\mu}_{-1/2}\lvert 0\rangle$. In the R sector $(-1)^F$ acts on the zero modes as the chirality operator $\Gamma_{11}=\Gamma^0\Gamma^1\cdots\Gamma^9$, so the projection picks one ten-dimensional chirality, $\mathbf{8_s}$ or $\mathbf{8_c}$ of the little group $SO(8)$. For the closed string, the left and right GSO projections can be chosen independently. Opposite R-sector chiralities give **type IIA** (non-chiral), and the same chirality gives **type IIB** (chiral). The massless sectors are:

| Sector | IIA content | IIB content |
|---|---|---|
| NS-NS | $g_{\mu\nu}$, $B_{\mu\nu}$, $\Phi$ | $g_{\mu\nu}$, $B_{\mu\nu}$, $\Phi$ |
| R-R | $C_1$, $C_3$ | $C_0$, $C_2$, $C_4$ (self-dual $F_5$) |
| NS-R, R-NS | Two gravitini and dilatini, opposite chirality | Two gravitini and dilatini, same chirality |

### Spectrum and Spacetime Supersymmetry

After the GSO projection, the NS and R sectors contain equal numbers of bosonic and fermionic states at every mass level, so the spectrum is spacetime supersymmetric. In partition-function language this is Jacobi's *abstruse identity*,

$$\vartheta_3(0|\tau)^4 - \vartheta_4(0|\tau)^4 - \vartheta_2(0|\tau)^4 = 0,$$

which makes the one-loop vacuum amplitude and cosmological constant of the type-II strings vanish.

### The Five Superstring Theories

Type IIA and IIB are the two GSO choices above. Type I is the orientifold of IIB with 32 D9-branes, required by tadpole cancellation. The two heterotic strings complete the list; the [overview page](./#the-five-superstring-theories) tabulates all five.

The heterotic strings are not projections of type II. They glue a left-moving bosonic string, with its extra 16 dimensions compactified on an even self-dual lattice, to a right-moving superstring. The two allowed lattices, $\Gamma_{16}$ and $\Gamma_8\oplus\Gamma_8$, give the two gauge groups. Green and Schwarz (1984) showed that the gravitational and gauge anomalies of the chiral $\mathcal{N}=1$ theories cancel only for $SO(32)$ or $E_8\times E_8$.

## Green-Schwarz and Pure-Spinor Formalisms

In the RNS formalism spacetime supersymmetry only appears after the GSO projection, and Ramond-sector amplitudes need spin fields and picture-changing. The **Green-Schwarz (GS)** formalism makes spacetime supersymmetry manifest from the start by promoting the superspace Grassmann coordinates $\theta^A$ ($A=1,2$) to worldsheet fields.

The GS action is

$$S = -\frac{1}{4\pi\alpha'} \int d^2\sigma \left[\sqrt{-h}\, h^{ab}\,\Pi_a\cdot\Pi_{b} - 2i\,\varepsilon^{ab}\,\partial_a X^{\mu}\left(\bar\theta^1\Gamma_{\mu}\partial_b\theta^1 - \bar\theta^2\Gamma_{\mu}\partial_b\theta^2\right) + \cdots\right], \qquad \Pi_a^{\mu} = \partial_a X^{\mu} - i\,\bar\theta^A\Gamma^{\mu}\partial_a\theta^A.$$

The Wess-Zumino term is supersymmetric only if a Fierz identity holds, which restricts the classical theory to $D\in\{3,4,6,10\}$. Only $D=10$ survives quantization. A local fermionic **kappa symmetry** removes half the components of $\theta^A$. In light-cone gauge the theory becomes free, with 8 transverse bosons $X^i$ in the $\mathbf{8_v}$ of $SO(8)$ and 8 transverse spinors $S^a$ in the $\mathbf{8_s}$, so both spacetime supersymmetry and the absence of a tachyon are manifest. The cost is that covariant quantization of kappa symmetry is not possible in any straightforward way.

Berkovits's **pure-spinor formalism** (2000) addresses this. It replaces kappa symmetry with the BRST operator

$$Q = \oint \lambda^{\alpha} d_{\alpha}, \qquad \lambda\,\Gamma^{\mu}\lambda = 0,$$

where $\lambda^\alpha$ is a bosonic ghost constrained to be a pure spinor. The formalism keeps both super-Poincaré covariance and a free-field worldsheet, and it has produced multi-loop amplitudes, including low-energy terms at three loops, that are much harder to obtain in RNS.

## D-Brane Physics

A **Dp-brane** is a $(p+1)$-dimensional hypersurface on which open strings can end. It is two things at once: a solitonic supergravity solution carrying **Ramond-Ramond charge**, and a dynamical object with a gauge theory on its worldvolume.

### Boundary Conditions and T-Duality

Open-string endpoints obey **Neumann** conditions along the brane and **Dirichlet** conditions transverse to it:

$$\text{Neumann:}\quad \partial_n X^{\mu}\big|_{\partial\Sigma} = 0 \ \ (\mu \parallel \text{brane}), \qquad \text{Dirichlet:}\quad \partial_t X^{\mu}\big|_{\partial\Sigma} = 0 \ \ (\mu \perp \text{brane}).$$

**T-duality** on a circle acts as $X = X_L + X_R \to X' = X_L - X_R$, which swaps Neumann and Dirichlet conditions. T-dualizing along a direction the brane wraps turns a Dp-brane into a $\mathrm{D}(p-1)$-brane, and T-dualizing along a transverse direction turns it into a $\mathrm{D}(p+1)$-brane. D-branes are therefore unavoidable once T-duality is taken seriously. Since type IIA has stable D-branes with even $p$ and type IIB has them with odd $p$, T-duality maps the two theories into each other.

### Effective Actions

At low energy the dynamics of a single Dp-brane is governed by the **Dirac-Born-Infeld** action plus a topological **Chern-Simons** (Wess-Zumino) coupling:

$$S_{\text{DBI}} = -\mu_p \int d^{p+1}\xi \, e^{-\Phi}\sqrt{-\det\left(g_{ab} + B_{ab} + 2\pi\alpha' F_{ab}\right)},$$

$$S_{\text{CS}} = \mu_p \int_{\text{worldvolume}} \sum_q C_q \wedge e^{\,B + 2\pi\alpha' F} \wedge \sqrt{\frac{\hat{A}(R_T)}{\hat{A}(R_N)}}.$$

Here $g_{ab}$ and $B_{ab}$ are pullbacks of the spacetime fields, $F_{ab}$ is the worldvolume $U(1)$ field strength, and $\hat A$ is the A-roof genus of the tangent ($T$) and normal ($N$) bundles. The CS term is a formal sum; only the $(p+1)$-form part is integrated. Its leading piece, $\mu_p\int C_{p+1}$, shows that the brane is an electric source for $C_{p+1}$. Expanding the DBI action gives Maxwell theory plus higher-order corrections:

$$S_{\text{DBI}} = -\frac{\mu_p}{g_s}\int d^{p+1}\xi \left[1 + \frac{(2\pi\alpha')^2}{4} F_{ab}F^{ab} + O(F^4)\right].$$

The same $\mu_p$ appears in both terms, which is the **BPS** condition that tension equals charge. With the dilaton vacuum value $e^{\Phi_0}=g_s$ pulled out, the physical tension is

$$T_p = \frac{\mu_p}{g_s}, \qquad \mu_p = \frac{1}{(2\pi)^p\,\alpha'^{(p+1)/2}}.$$

The $1/g_s$ in $T_p$ is the signature of a non-perturbative object. D-branes are heavier than fundamental strings, whose tension carries no power of $g_s$, and lighter than NS5-branes and ordinary solitons, which scale as $1/g_s^2$.

### Gauge Theory on Branes and Tachyon Condensation

On a stack of $N$ coincident Dp-branes, **Chan-Paton** labels at the open-string endpoints organize the massless vectors into the adjoint of $U(N)$. The worldvolume theory is $(p+1)$-dimensional **maximally supersymmetric $U(N)$ Yang-Mills**, the dimensional reduction of 10D $\mathcal{N}=1$ SYM. The transverse positions become adjoint scalars $\Phi^i$. Separating the branes gives these scalars vacuum values and Higgses $U(N)\to U(1)^N$; the W-bosons are strings stretched between branes, with mass equal to tension times length. Non-commuting $[\Phi^i,\Phi^j]\neq 0$ describes bound states and Myers's dielectric effect.

A coincident **brane-antibrane** pair carries an open-string **tachyon** $T$. **Sen's conjectures** say that at the minimum of the tachyon potential, the energy of the minimum exactly cancels the pair's tension, and that topological defects of $T$ are lower-dimensional stable branes. Numerical and analytic open string field theory work confirmed the conjectures; Schnabl's 2005 analytic solution is the landmark result. As a consequence, D-brane charges are classified by **K-theory** $K(X)$ of spacetime rather than by ordinary cohomology.

## Compactification

Connecting the ten-dimensional superstring to four-dimensional physics requires compactifying six dimensions on a small internal manifold $M_6$. The geometry and topology of $M_6$, along with any fluxes and branes, set the 4D gauge group, matter content, and couplings. String **phenomenology** is the search for choices of $M_6$ that reproduce the Standard Model and cosmology.

### Calabi-Yau Manifolds

Preserving 4D $\mathcal{N}=1$ supersymmetry in the heterotic string, or $\mathcal{N}=2$ in type II, requires a covariantly constant spinor on $M_6$. That forces **$SU(3)$ holonomy**, which defines a **Calabi-Yau threefold**. Equivalently, $M_6$ is a compact Kähler manifold with vanishing first Chern class. By Yau's theorem such a manifold admits a unique Ricci-flat Kähler metric in each Kähler class:

$$c_1(M) = 0 \quad\Longleftrightarrow\quad \exists\ \text{Ricci-flat Kahler metric},\quad R_{i\bar j} = 0.$$

It also carries a nowhere-vanishing holomorphic $(3,0)$-form $\Omega$. Its topology is fixed by the **Hodge diamond**. For a CY threefold the only independent Hodge numbers are

$$h^{1,1} = \text{number of Kahler moduli}, \qquad h^{2,1} = \text{number of complex-structure moduli}, \qquad \chi = 2\left(h^{1,1}-h^{2,1}\right).$$

In the simplest heterotic compactification (the standard embedding), the net number of chiral generations is $\tfrac{1}{2}|\chi|$. **Mirror symmetry** pairs CY manifolds $X$ and $Y$ with $h^{1,1}(X)=h^{2,1}(Y)$ and $h^{2,1}(X)=h^{1,1}(Y)$, and type IIA on $X$ is equivalent to type IIB on $Y$. The Kreuzer-Skarke list of 473,800,776 four-dimensional reflexive polytopes, whose toric hypersurfaces give CY threefolds, is the standard dataset for systematic scans.

### Flux Compactification and Moduli Stabilization

The massless moduli are the Kähler moduli $T^i$, the complex-structure moduli $U^a$, and the axio-dilaton $\tau$. They are flat directions of the potential. If left unfixed they would mediate unobserved fifth forces and leave couplings undetermined. **Flux compactifications** of type IIB, and their F-theory generalization, lift many of them. Quantized three-form fluxes $F_3$ and $H_3$ produce the **Gukov-Vafa-Witten superpotential**

$$W = \int_M G_3 \wedge \Omega, \qquad G_3 = F_3 - \tau H_3, \qquad \tau = C_0 + i e^{-\Phi},$$

and the F-term conditions $D_a W = \partial_a W + (\partial_a K)\,W = 0$ fix the complex-structure moduli and the dilaton. The fluxes contribute D3-brane charge, which the tadpole condition must balance against O-planes and D7-branes. Two approaches then stabilize the Kähler moduli:

| Scenario | Ingredients | Resulting vacuum |
|---|---|---|
| **KKLT** (2003) | Small flux superpotential $W_0$ plus non-perturbative term, $W = W_0 + A e^{-aT}$, then an anti-D3 uplift | Supersymmetric AdS, uplifted to metastable de Sitter |
| **Large Volume Scenario** (2005) | $\alpha'^3$ correction to $K$ balanced against non-perturbative terms | Non-supersymmetric AdS at exponentially large volume, then uplift |

Each consistent choice of flux gives a vacuum, and the number of choices is enormous: $\sim 10^{500}$ is the classic type-IIB estimate, and F-theory counts reach far higher. This collection of vacua is the string **landscape**. Whether controlled metastable de Sitter vacua exist at all is one of the central open questions. Explicit supersymmetric AdS vacua with exponentially small $W_0$ were built from Kreuzer-Skarke Calabi-Yaus by Demirtas, Kim, McAllister, Moritz, and Rios-Tascon (2020-2021), and candidate KKLT de Sitter vacua with all ingredients computed explicitly were presented by McAllister, Moritz, Nally, and Schachner (2024). The robustness of these constructions against $\alpha'$ and $g_s$ corrections is still being debated.

## M-Theory and the Duality Web

The five ten-dimensional superstring theories are different limits of a single underlying theory. Dualities connect them, and eleven-dimensional **M-theory** unifies them; the [duality web](dualities-and-branes.html#the-duality-web) is drawn on the previous page.

### M-Theory and 11D Supergravity

As the type IIA coupling grows, an **eleventh dimension** opens up with radius $R_{11} = g_s\ell_s$. At low energies the dynamics is the unique **eleven-dimensional supergravity**:

$$S_{11} = \frac{1}{2\kappa_{11}^2}\int d^{11}x\,\sqrt{-g}\left(R - \frac{1}{2}|F_4|^2\right) - \frac{1}{12\kappa_{11}^2}\int C_3\wedge F_4\wedge F_4, \qquad F_4 = dC_3.$$

The charged objects are the **M2-brane**, an electric source for $C_3$, and the **M5-brane**, a magnetic source whose worldvolume carries a self-dual three-form. Reducing on the M-theory circle gives every brane of type IIA ([table](dualities-and-branes.html#m-branes-and-the-iia-dictionary)). The two scales are related by $2\kappa_{11}^2 = (2\pi)^8 \ell_{11}^9$ and $2\kappa_{10}^2 = 2\kappa_{11}^2/(2\pi R_{11}) = (2\pi)^7 g_s^2 \ell_s^8$.

### S-, T-, and U-Duality

- **T-duality** is perturbative. It relates compactification on a circle of radius $R$ to one of radius $\alpha'/R$ by exchanging momentum $n/R$ with winding $wR/\alpha'$. It maps IIA to IIB and the two heterotic strings to each other. On $T^d$ it extends to $O(d,d;\mathbb{Z})$.
- **S-duality** is non-perturbative and inverts the coupling, $g_s \to 1/g_s$. **Type IIB is self-dual**: the axio-dilaton transforms under $SL(2,\mathbb{Z})$ as $\tau\to(a\tau+b)/(c\tau+d)$, and the doublet $(F1, D1)$ rotates into $(p,q)$-strings. Type I is S-dual to heterotic $SO(32)$.
- **U-duality** is the discrete group generated by S and T together. For example, it is $E_{7(7)}(\mathbb{Z})$ for type II on $T^6$ and $E_{d(d)}(\mathbb{Z})$ for M-theory on $T^d$.

Geometrizing the IIB $SL(2,\mathbb{Z})$ as the modular group of an auxiliary torus leads to **F-theory**, in which the axio-dilaton varies over the base of an elliptically fibered Calabi-Yau. F-theory is the most flexible framework for non-perturbative model building.

## AdS/CFT Correspondence

The **anti-de Sitter / conformal field theory** correspondence is a precise, non-perturbative equivalence between quantum gravity in asymptotically AdS spacetime and an ordinary quantum field theory without gravity on its conformal boundary. It is the sharpest realization of **holography**.

### The Canonical Duality and Dictionary

Maldacena's original example (1997) comes from the near-horizon limit of $N$ D3-branes:

$$\text{Type IIB on } AdS_5\times S^5 \;\;\longleftrightarrow\;\; \mathcal{N}=4 \ SU(N) \text{ super Yang-Mills in 4D}.$$

The parameters match as

$$g_{\text{YM}}^2 = 4\pi g_s, \qquad \lambda \equiv g_{\text{YM}}^2 N = \frac{L^4}{\alpha'^2}, \qquad \frac{L^4}{\ell_{P}^4} \propto N,$$

where $L$ is the common radius of $AdS_5$ and $S^5$. Classical supergravity is valid when $N\to\infty$ (so $g_s\to0$ at fixed $\lambda$) and $\lambda\gg1$ (so $L\gg\ell_s$). Perturbative gauge theory needs $\lambda\ll1$. The duality is therefore **strong-weak**: each side is computable where the other is not.

| Bulk (gravity) | Boundary (CFT) |
|---|---|
| Field $\phi$ with mass $m$ | Operator $\mathcal{O}$ with dimension $\Delta$, where $\Delta(\Delta-d) = m^2L^2$ |
| Boundary value $\phi_0$ of $\phi$ | Source for $\mathcal{O}$ |
| Gauge field $A_\mu$ | Conserved global current $J^\mu$ |
| Metric $g_{\mu\nu}$ | Stress tensor $T^{\mu\nu}$ |
| Radial direction | Renormalization-group scale |
| Black hole | Thermal state |
| IR divergences near the boundary | UV divergences (holographic renormalization) |
| $1/N$ corrections | String loops $g_s$ |
| $1/\sqrt\lambda$ corrections | $\alpha'$ corrections |

The **GKP-Witten prescription** identifies the bulk partition function, with boundary condition $\phi\to\phi_0$, with the CFT generating functional:

$$Z_{\text{bulk}}\big[\phi\to\phi_0\big] = \left\langle\, \exp\int_{\partial} d^dx\,\phi_0\,\mathcal{O}\,\right\rangle_{\text{CFT}}.$$

In the classical limit $Z_{\text{bulk}}\approx e^{-S_{\text{on-shell}}}$ (Euclidean), so connected correlators are functional derivatives of the renormalized on-shell action:

$$\langle \mathcal{O}(x_1)\cdots\mathcal{O}(x_n)\rangle_{\text{conn}} = -\frac{\delta^n S^{\text{ren}}_{\text{on-shell}}[\phi_0]}{\delta\phi_0(x_1)\cdots\delta\phi_0(x_n)}\bigg|_{\phi_0=0}.$$

Planar $\mathcal{N}=4$ SYM is **integrable**. Anomalous dimensions at any $\lambda$ follow from the quantum spectral curve, and they interpolate smoothly between weak-coupling perturbation theory and the strong-coupling string spectrum. This is one of the strongest quantitative checks of the correspondence.

### Generalizations

- **$AdS_4/CFT_3$:** M-theory on $AdS_4\times S^7/\mathbb{Z}_k$ is dual to the $\mathcal{N}=6$ $U(N)_k\times U(N)_{-k}$ Chern-Simons-matter theory **ABJM**. Its free energy scales as $N^{3/2}$, matching the M2-brane count.
- **$AdS_3/CFT_2$:** Type IIB on $AdS_3\times S^3\times M_4$ with $M_4 = T^4$ or $K3$ is dual to the D1-D5 CFT. The Brown-Henneaux central charge $c = 3L/(2G_3)$ and the Cardy formula reproduce black-hole entropy.
- **$AdS_2/CFT_1$:** Describes the near-horizon throats of extremal black holes. It connects to the **SYK** model and **JT gravity**, where the Schwarzian mode governs the low-temperature dynamics.
- **Non-conformal and applied holography:** Dp-branes with $p\neq3$, confining backgrounds (Klebanov-Strassler, Witten's thermal $AdS_5$), and holographic models of the quark-gluon plasma (for example $\eta/s = 1/4\pi$, universal for two-derivative gravity duals but not a lower bound in general), superconductors, and strange metals.
- **Flat-space and de Sitter holography:** Celestial and Carrollian holography for asymptotically flat spacetimes, and dS/CFT proposals, are active areas without an established top-down example.

## Black Holes and Microstate Counting

One of the main successes of the formalism is a **statistical** derivation of black-hole entropy. Counting the quantum microstates of a D-brane bound state reproduces the Bekenstein-Hawking area law exactly.

### The Strominger-Vafa Calculation

Strominger and Vafa (1996) studied type IIB on $K3\times S^1$. Callan and Maldacena gave the $T^4\times S^1$ version soon after. The setup has $Q_1$ D1-branes wrapping $S^1$, $Q_5$ D5-branes wrapping $K3\times S^1$ (or $T^4\times S^1$), and $n$ units of momentum along $S^1$. At large $g_s$ this configuration is a five-dimensional extremal **BPS black hole** with three charges. At small $g_s$ it is a bound state whose low-energy excitations form a 2D CFT with central charge $c = 6Q_1Q_5$. BPS states carry left-moving momentum $L_0 = n$, and Cardy's formula gives the degeneracy

$$S_{\text{micro}} = 2\pi\sqrt{\frac{c\,n}{6}} = 2\pi\sqrt{Q_1 Q_5 n}.$$

The black-hole horizon area gives

$$S_{\text{BH}} = \frac{A}{4G_5} = 2\pi\sqrt{Q_1 Q_5 n}.$$

The two agree exactly, including the factor of $1/4$. The count is valid at weak coupling and the geometry at strong coupling, and supersymmetric protection of the BPS index justifies comparing them. For 4D $\mathcal{N}=4$ and $\mathcal{N}=8$ black holes, exact degeneracy formulas built from Siegel modular forms also reproduce the subleading corrections, including the Wald-entropy corrections and the logarithmic terms computed by Sen.

The comparison can be made sharper than Cardy's asymptotic formula. For $T^4$, the momentum is carried by a single effective string wound $Q_1Q_5$ times, with 4 bosonic and 4 fermionic oscillators, so for coprime charges the leading degeneracy is generated by

$$\sum_{n\ge0} d(n)\,q^n \propto \prod_{m=1}^{\infty}\left(\frac{1+q^m}{1-q^m}\right)^4 = 1 + 8q + 40q^2 + 160q^3 + \cdots, \qquad n = Q_1Q_5N,$$

where $N$ is the momentum. This is an exact integer count that can be set against a horizon area.

<figure class="fig">
<svg viewBox="0 0 720 330" role="img" aria-label="Logarithm of the exact number of D1-D5 microstates compared with the horizon-area formula. The two curves approach each other in relative terms as the charge grows.">
  <path class="axis" d="M80 275L660 275"/>
  <text x="72" y="279" class="t2" text-anchor="end">0</text>
  <path class="grid" d="M80 216L660 216"/>
  <text x="72" y="220" class="t2" text-anchor="end">50</text>
  <path class="grid" d="M80 157L660 157"/>
  <text x="72" y="161" class="t2" text-anchor="end">100</text>
  <path class="grid" d="M80 98L660 98"/>
  <text x="72" y="102" class="t2" text-anchor="end">150</text>
  <path class="grid" d="M80 39L660 39"/>
  <text x="72" y="43" class="t2" text-anchor="end">200</text>
  <text x="80" y="295" class="t2" text-anchor="middle">0</text>
  <text x="196" y="295" class="t2" text-anchor="middle">200</text>
  <text x="312" y="295" class="t2" text-anchor="middle">400</text>
  <text x="428" y="295" class="t2" text-anchor="middle">600</text>
  <text x="544" y="295" class="t2" text-anchor="middle">800</text>
  <text x="660" y="295" class="t2" text-anchor="middle">1000</text>
  <path class="s1" d="M80 275L80.6 267.6L81.2 264.5L81.7 262.2L82.3 260.2L82.9 258.4L83.5 256.8L84.1 255.4L84.6 254L85.2 252.8L85.8 251.6L86.4 250.4L87 249.3L87.5 248.3L88.1 247.3L88.7 246.3L89.3 245.3L89.9 244.4L90.4 243.5L91 242.7L91.6 241.8L103.2 228.1L114.8 217.6L126.4 208.7L138 200.9L149.6 193.8L161.2 187.3L172.8 181.2L184.4 175.5L196 170.1L207.6 165L219.2 160.1L230.8 155.5L242.4 150.9L254 146.6L265.6 142.4L277.2 138.3L288.8 134.3L300.4 130.5L312 126.7L323.6 123.1L335.2 119.5L346.8 116L358.4 112.6L370 109.2L381.6 105.9L393.2 102.7L404.8 99.5L416.4 96.4L428 93.4L439.6 90.4L451.2 87.4L462.8 84.5L474.4 81.7L486 78.8L497.6 76.1L509.2 73.3L520.8 70.6L532.4 67.9L544 65.3L555.6 62.7L567.2 60.1L578.8 57.6L590.4 55.1L602 52.6L613.6 50.1L625.2 47.7L636.8 45.3L648.4 42.9L660 40.5"/>
  <path class="s2" d="M80 275L80.6 272.5L81.2 270.6L81.7 269L82.3 267.6L82.9 266.2L83.5 265L84.1 263.8L84.6 262.7L85.2 261.7L85.8 260.7L86.4 259.7L87 258.8L87.5 257.9L88.1 257L88.7 256.2L89.3 255.4L89.9 254.6L90.4 253.8L91 253L91.6 252.3L103.2 239.9L114.8 230.2L126.4 221.9L138 214.5L149.6 207.8L161.2 201.6L172.8 195.9L184.4 190.4L196 185.2L207.6 180.3L219.2 175.6L230.8 171.1L242.4 166.7L254 162.5L265.6 158.4L277.2 154.5L288.8 150.6L300.4 146.9L312 143.2L323.6 139.7L335.2 136.2L346.8 132.8L358.4 129.4L370 126.2L381.6 123L393.2 119.8L404.8 116.7L416.4 113.7L428 110.7L439.6 107.8L451.2 104.9L462.8 102.1L474.4 99.3L486 96.5L497.6 93.8L509.2 91.1L520.8 88.4L532.4 85.8L544 83.2L555.6 80.7L567.2 78.1L578.8 75.6L590.4 73.2L602 70.7L613.6 68.3L625.2 65.9L636.8 63.6L648.4 61.2L660 58.9"/>
  <text x="404.8" y="72" text-anchor="end">horizon area: 2π√n</text>
  <text x="428" y="145.2">microstates: ln d(n)</text>
  <text x="370" y="318" text-anchor="middle">charge product n = Q₁Q₅N</text>
  <text x="80" y="18" class="t2">entropy S</text>
</svg>
<figcaption>Exact degeneracies of the D1–D5 effective string, from the generating function in the text, against the leading area law. The ratio is 0.61 at n = 10, 0.82 at 100 and 0.92 at 1000. The gap is a logarithm, −(7/4) ln n plus a constant.</figcaption>
</figure>

### Attractor Mechanism

In extremal black holes of 4D $\mathcal{N}=2$ supergravity, the scalar moduli $z^i$ flow radially inward to fixed values at the horizon that depend only on the charges $(p,q)$, not on their asymptotic values. The near-horizon geometry is $AdS_2\times S^2$, and the attractor values extremize the black-hole potential

$$V_{\text{BH}} = |Z|^2 + g^{i\bar j}\,D_i Z\,\overline{D_j Z}, \qquad \partial_i V_{\text{BH}}\big|_{\text{horizon}} = 0,$$

where $Z(p,q;z)$ is the central charge. The entropy is $S = \pi\,|Z_*|^2/G_4$ evaluated at the attractor point. This explains why the entropy depends only on quantized charges, as a microstate count requires. The Ooguri-Strominger-Vafa conjecture, $Z_{\text{BH}} = |Z_{\text{top}}|^2$, connects the attractor mechanism to topological strings.

## Topological String Theory

**Topological strings** twist the worldsheet $\mathcal{N}=(2,2)$ superconformal algebra so that the path integral localizes on holomorphic or constant maps. They compute protected, BPS-type quantities exactly.

### A-Model and B-Model

| | A-model | B-model |
|---|---|---|
| Depends on | Kähler moduli $t$ | Complex-structure moduli |
| Localizes on | Holomorphic curves | Constant maps |
| Computes | Gromov-Witten invariants | Periods of $\Omega$ (variations of Hodge structure) |
| Target-space theory | Kähler gravity; Chern-Simons on branes | Kodaira-Spencer gravity; holomorphic CS |

The A-model free energy generates **Gromov-Witten invariants** $N_{g,\beta}$, which count holomorphic curves of genus $g$ in class $\beta$:

$$F_A(t) = \sum_{g\ge0}\sum_{\beta} N_{g,\beta}\,g_s^{2g-2}\,e^{-\beta\cdot t}.$$

**Mirror symmetry** equates the A-model on $X$ with the B-model on its mirror $Y$, $F_A(X) = F_B(Y)$. Hard curve counts on $X$ become period integrals on $Y$; this is how Candelas, de la Ossa, Green, and Parkes predicted the number of rational curves on the quintic threefold in 1991 (computed [below](#computational-tools)). Higher-genus free energies obey the **BCOV holomorphic anomaly equation**:

$$\bar\partial_{\bar i} F^{(g)} = \frac{1}{2}\,\bar{C}_{\bar i}^{\,jk}\left(D_j D_k F^{(g-1)} + \sum_{h=1}^{g-1} D_j F^{(h)}\,D_k F^{(g-h)}\right), \qquad g\ge2.$$

This fixes $F^{(g)}$ recursively up to a holomorphic ambiguity, which is determined by boundary conditions (gap conditions at conifold points, regularity at orbifold points). Physically, $F^{(g)}$ computes F-terms such as $R^2 F^{2g-2}$ in the 4D type-II effective action. The Gopakumar-Vafa formula rewrites $F_A$ in terms of integer **BPS invariants**. Large-$N$ Chern-Simons theory on $S^3$ is dual to the A-model on the resolved conifold, a result known as geometric transition.

## Amplitudes and Modern Methods

Modern reformulations reorganize both string and field-theory amplitudes into compact forms that go well beyond the direct evaluation of worldsheet correlators genus by genus.

### Scattering Equations and CHY

The **Cachazo-He-Yuan (CHY)** formalism writes tree-level $n$-point massless amplitudes as integrals over the moduli space of $n$ punctures on the sphere. The integrals localize on solutions of the **scattering equations**:

$$E_i \equiv \sum_{j\neq i} \frac{k_i\cdot k_j}{\sigma_i - \sigma_j} = 0, \qquad i = 1,\dots,n.$$

These have $(n-3)!$ solutions. The amplitude is a measure times two half-integrands,

$$A_n = \int d\mu_n \; I_L(\sigma)\,I_R(\sigma), \qquad d\mu_n = \frac{\prod_i d\sigma_i}{\text{vol}\,SL(2,\mathbb{C})}\prod_{i}{}'\,\delta\!\left(E_i\right),$$

and the choice of half-integrands selects the theory:

| $I_L$ | $I_R$ | Theory |
|---|---|---|
| Parke-Taylor (color) | Parke-Taylor (color) | Bi-adjoint scalar |
| Parke-Taylor | Reduced Pfaffian $\text{Pf}'\Psi$ | Yang-Mills |
| $\text{Pf}'\Psi$ | $\text{Pf}'\Psi$ | Einstein gravity (plus $B$, dilaton) |

The last row is the **double copy**, gravity $=$ (gauge theory)$^2$, which here appears as the tree-level form of Bern-Carrasco-Johansson color-kinematics duality. In string theory, the low-energy limit of the KLT relations gives the same statement.

### Ambitwistor Strings and Positive Geometry

The CHY formulas come from an actual worldsheet model, the **ambitwistor string** of Mason and Skinner:

$$S = \frac{1}{2\pi}\int_{\Sigma} \left(P_{\mu}\,\bar\partial X^{\mu} - \frac{e}{2}P^2\right).$$

This is a chiral theory, effectively at infinite tension, and its path integral localizes exactly on the scattering equations. Like ordinary strings it has anomalies. The type-II ambitwistor string is critical in $D=10$ and the bosonic one in $D=26$, even though the tree-level CHY formulas it produces hold in any dimension. Its loop extensions produce field-theory loop integrands supported on nodal Riemann spheres. Related constructions include Witten's **twistor string** for $\mathcal{N}=4$ SYM. The field-theory side, including positive geometry and the loop-level double copy, is on [QFT Frontiers](../qft-frontiers.html#the-modern-amplitudes-program).

## Holographic Entanglement and Complexity

Entropies and volumes in the bulk compute quantum-information quantities of the boundary state. [QFT Frontiers](../qft-frontiers.html#entanglement-black-holes-and-islands) develops the entropy side, with a worked $AdS_3$ example and the Page curve; the precise statements are collected here.

### Ryu-Takayanagi and Quantum Extremal Surfaces

The entanglement entropy of a boundary region $A$ equals the area of the minimal bulk surface $\gamma_A$ homologous to $A$ (Ryu-Takayanagi, 2006). The quantum-corrected version (FLM; Engelhardt-Wall) extremizes the **generalized entropy**:

$$S_A = \min\,\underset{\gamma_A}{\text{ext}}\left[\frac{\text{Area}(\gamma_A)}{4 G_N} + S_{\text{bulk}}(\Sigma_A)\right],$$

where $\gamma_A$ is the **quantum extremal surface** and $\Sigma_A$ the bulk region between it and $A$. The homology condition matters: for a thermal state, $S_A \ne S_{A^c}$, because the surface for the larger region must also include the horizon. Operators inside $\Sigma_A$'s domain of dependence, the **entanglement wedge**, can be reconstructed from $A$ alone.

### Holographic Complexity

Two conjectures relate the **computational complexity** of the boundary state to bulk quantities:

$$\text{Complexity = Volume:}\quad \mathcal{C}_V = \frac{V(\Sigma_{\max})}{G_N\,\ell}, \qquad \text{Complexity = Action:}\quad \mathcal{C}_A = \frac{S_{\text{WdW}}}{\pi\hbar}.$$

Here $\Sigma_{\max}$ is a maximal-volume bulk slice, $\ell$ a length scale (typically $L$), and $S_{\text{WdW}}$ the action of the Wheeler-DeWitt patch. Both reproduce the linear growth of the Einstein-Rosen bridge at late times. The "complexity = anything" proposals (2021-2022) showed that a large class of geometric functionals share these properties, so the precise boundary dual is still open.

## The Swampland Program

The **swampland** is the set of effective field theories that look consistent at low energy but cannot be completed in quantum gravity. The conjectures, their support and their contact with cosmological data are on [Criticisms & Research Frontiers](frontiers-and-formalism.html#the-swampland-program). The quantity that enters most formal work is the **species scale**. With $N_{\text{sp}}$ light species, gravity becomes strongly coupled not at $M_P$ but at

$$\Lambda_{\text{sp}} \sim \frac{M_P}{N_{\text{sp}}^{1/(d-2)}}.$$

For a tower of Kaluza–Klein modes on a large circle this reproduces the higher-dimensional Planck scale, and for the tower of a weakly coupled string it gives the string scale up to logarithms, which is the pattern the emergent string conjecture generalizes. In type II on a Calabi–Yau threefold a moduli-dependent species scale can be read off from the genus-one topological free energy $F^{(1)}$.

## Computational Tools

The most famous computation in the subject fits on a page. The number of degree-$d$ rational curves on the quintic threefold is a hard question in enumerative geometry. Mirror symmetry converts it into power series: the periods of the mirror are hypergeometric, the ratio of two of them gives the mirror map $q(z)$, and re-expanding the B-model Yukawa coupling in $q$ gives

$$K(q) = 5 + \sum_{d\ge1} n_d\,\frac{d^3 q^d}{1-q^d}.$$

The script needs only exact rational arithmetic from the standard library.

```python
from fractions import Fraction as F
from math import factorial

N = 5                                   # work modulo z**(N+1)
def mul(a, b):
    return [sum(a[i] * b[n - i] for i in range(n + 1)) for n in range(N + 1)]
def inv(a):
    out = [1 / F(a[0])]
    for n in range(1, N + 1):
        out.append(-sum(a[i] * out[n - i] for i in range(1, n + 1)) / a[0])
    return out
def exp(a):                             # requires a[0] == 0
    out = [F(1)]
    for n in range(1, N + 1):
        out.append(sum(i * a[i] * out[n - i] for i in range(1, n + 1)) / n)
    return out

H = lambda n: sum(F(1, k) for k in range(1, n + 1))
c = [F(factorial(5 * n), factorial(n) ** 5) for n in range(N + 1)]

# Periods of the mirror quintic: w0, and w1 = w0 log z + s. Mirror map: q = z exp(s / w0).
s = [5 * c[n] * (H(5 * n) - H(n)) for n in range(N + 1)]
g = mul(s, inv(c))
u = exp(g)                              # q = z u(z)
theta = [F(n == 0) + n * g[n] for n in range(N + 1)]      # dlog q / dlog z

# B-model Yukawa coupling, divided by (dlog q / dlog z)^3.
conifold = [F(5) ** (5 * n) for n in range(N + 1)]        # 1 / (1 - 5^5 z)
K = [5 * x for x in mul(conifold, inv(mul(mul(c, c), mul(theta, mul(theta, theta)))))]

# Re-expand in q, then read off K = 5 + sum_d n_d d^3 q^d / (1 - q^d).
Kq, rest, power = [], K[:], [F(1)] + [F(0)] * N            # power = u^d
for d in range(N + 1):
    Kq.append(rest[d] / power[0])
    shifted = [F(0)] * d + power[: N + 1 - d]              # (z u)^d
    rest = [r - Kq[d] * x for r, x in zip(rest, shifted)]
    power = mul(power, u)
curves = {}
for d in range(1, N + 1):
    lower = sum(curves[k] * k**3 for k in curves if d % k == 0)
    curves[d] = (Kq[d] - lower) / d**3
print([int(curves[d]) for d in curves])
# [2875, 609250, 317206375, 242467530000, 229305888887625]
```

The first two numbers, 2875 lines and 609,250 conics, were known to geometers. The third settled a disagreement: a contemporary computer calculation gave a different value for twisted cubics, and the error turned out to be in the program, not in the physics.

Research-grade tools include **CYTools**, which triangulates Kreuzer-Skarke polytopes and computes Calabi-Yau topology and intersection numbers and was used in the explicit flux-vacuum constructions above. Numerical Ricci-flat CY metrics are computed with Donaldson's balanced-metric algorithm or with neural-network approaches such as the **cymetric** package. Symbolic computation of periods and mirror maps uses Picard-Fuchs equations and GKZ systems. For more on the numerical side, see [Computational Physics](../computational-physics/).

## References and Further Reading

### Textbooks
1. **Polchinski**: *String Theory*, Vols. I-II (1998), the standard graduate reference, whose conventions this page follows.
2. **Green, Schwarz & Witten**: *Superstring Theory*, Vols. 1-2 (1987; 25th-anniversary edition 2012).
3. **Becker, Becker & Schwarz**: *String Theory and M-Theory: A Modern Introduction* (2007).
4. **Kiritsis**: *String Theory in a Nutshell* (2nd ed., 2019).
5. **Blumenhagen, Lüst & Theisen**: *Basic Concepts of String Theory* (2013).
6. **Tong**: *Lectures on String Theory* (arXiv:0908.0333), a free and concise introduction.

### Monographs
1. **Hori et al.**: *Mirror Symmetry* (Clay Mathematics Monographs, 2003).
2. **Ammon & Erdmenger**: *Gauge/Gravity Duality* (2015).
3. **Ibáñez & Uranga**: *String Theory and Particle Physics* (2012), on compactification and phenomenology.
4. **Nakahara**: *Geometry, Topology and Physics*, for the differential geometry.

### Reviews
1. **Aharony, Gubser, Maldacena, Ooguri & Oz**: *Large N field theories, string theory and gravity* (1999).
2. **Douglas & Kachru**: *Flux compactification* (2007).
3. **Harlow**: *TASI lectures on the emergence of bulk physics in AdS/CFT* (2018).
4. **Almheiri, Hartman, Maldacena, Shaghoulian & Tajdini**: *The entropy of Hawking radiation* (2021).
5. **Palti**: *The Swampland: Introduction and Review* (2019); **Agmon, Bedroya, Kang & Vafa**: *Lectures on the string landscape and the Swampland* (2022).
6. **Mizera**: *Aspects of scattering amplitudes and moduli space localization* (2019), on CHY and intersection theory.
7. **Berkovits**: *ICTP lectures on covariant quantization of the superstring* (2002), on the pure-spinor formalism.

## See also

- [D-Branes, Dualities & M-Theory](dualities-and-branes.html): the physical arguments behind the results here.
- [Criticisms & Research Frontiers](frontiers-and-formalism.html): the Swampland, experimental prospects and open problems.
- [QFT Frontiers](../qft-frontiers.html): amplitudes, holography and entanglement from the field-theory side.
- [Path Integrals & Methods](../qft-methods.html): gauge fixing, ghosts and BRST in four-dimensional gauge theory.
