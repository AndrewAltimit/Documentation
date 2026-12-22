---
layout: docs
title: "Condensed Matter: Graduate-Level Formalism"
description: "The graduate toolkit: Green's functions, topological band theory, BdG and Chern-Simons theory, dynamical mean-field theory, quantum criticality, effective field theory, and numerical methods."
permalink: /docs/physics/condensed-matter/advanced-formalism.html
---

This page is a working reference for the many-body theory that the other condensed-matter pages use informally. Each section gives definitions, the key results in standard notation, and a figure or example where one helps; long derivations are left to the references. The phenomena themselves are on [Superconductivity, Quantum Hall & Topological Phases](emergent-phases.html) and [Disorder & Localization](disorder-and-localization.html).

**Conventions.** $\hbar = k_B = 1$ in the Green's-function, correlated-electron,
and field-theory sections unless a formula is written out in full; $\beta = 1/T$;
$\xi_{\mathbf{k}} = \epsilon_{\mathbf{k}} - \mu$ is the band energy measured from
the chemical potential; $0^+$ is a positive infinitesimal.

## How the pieces fit together

Most of the formalism below computes one of a small number of objects: a
single-particle Green's function (and hence the spectral function measured by
photoemission and tunneling), a two-particle response function (measured by
scattering and transport), or a topological invariant (measured by quantized
responses). The diagram shows the dependencies.

```mermaid
flowchart TD
    SQ["Second quantization<br/>field operators, H in Fock space"] --> GF["Many-body Green's functions<br/>G, self-energy, Matsubara"]
    SQ --> BAND["Band theory<br/>k·p, Wannier functions"]
    BAND --> TOPO["Topological band theory<br/>Berry curvature, Chern, Z2, tenfold way"]
    GF --> SC["Superconductivity<br/>BdG, Ginzburg-Landau"]
    GF --> CORR["Strong correlation<br/>t-J, Anderson impurity, DMFT, slave particles"]
    TOPO --> QH["Quantum Hall field theory<br/>LLL projection, composite fermions, Chern-Simons"]
    QH --> TO["Topological order and SPT phases"]
    SC --> TOPO
    GF --> RG["Quantum criticality<br/>scaling, RG, effective field theory"]
    CORR --> RG
    GF --> NUM["Numerical methods<br/>DFT, QMC, tensor networks"]
    CORR --> NUM
    GF --> EXP["Observables<br/>A(k,ω), χ(q,ω), σ_xy"]
    TOPO --> EXP
```

## Second quantization

Second quantization describes a many-fermion system in Fock space, with
antisymmetry built into the operator algebra instead of into Slater determinants.
Given a complete single-particle basis $\phi_\alpha(\mathbf{r})$ with fermion
operators $c_\alpha$, the field operators are

$$\psi_\sigma(\mathbf{r}) = \sum_\alpha \phi_\alpha(\mathbf{r})\, c_{\alpha\sigma}, \qquad
\psi_\sigma^\dagger(\mathbf{r}) = \sum_\alpha \phi_\alpha^*(\mathbf{r})\, c_{\alpha\sigma}^\dagger,$$

obeying canonical anticommutation relations

$$\{\psi_\sigma(\mathbf{r}), \psi_{\sigma'}^\dagger(\mathbf{r}')\} = \delta_{\sigma\sigma'}\,\delta(\mathbf{r} - \mathbf{r}'), \qquad
\{\psi_\sigma(\mathbf{r}), \psi_{\sigma'}(\mathbf{r}')\} = 0 .$$

A system of particles in an external potential $V(\mathbf{r})$ interacting through
a two-body potential $U(\mathbf{r} - \mathbf{r}')$ has the Hamiltonian

$$H = \sum_\sigma \int d\mathbf{r}\, \psi_\sigma^\dagger(\mathbf{r})\left[-\frac{\hbar^2\nabla^2}{2m} + V(\mathbf{r})\right]\psi_\sigma(\mathbf{r})
+ \frac{1}{2}\sum_{\sigma\sigma'}\int d\mathbf{r}\, d\mathbf{r}'\, \psi_\sigma^\dagger(\mathbf{r})\psi_{\sigma'}^\dagger(\mathbf{r}')\,U(\mathbf{r}-\mathbf{r}')\,\psi_{\sigma'}(\mathbf{r}')\psi_\sigma(\mathbf{r}).$$

Note the operator ordering in the interaction term: annihilating in the reverse
order of creation removes the self-interaction. In a discrete basis (plane waves,
Wannier orbitals) the same Hamiltonian reads

$$H = \sum_{\alpha\beta} t_{\alpha\beta}\, c_\alpha^\dagger c_\beta + \frac{1}{2}\sum_{\alpha\beta\gamma\delta} V_{\alpha\beta\gamma\delta}\, c_\alpha^\dagger c_\beta^\dagger c_\delta c_\gamma ,$$

and every lattice model on this page (Hubbard, t-J, Anderson, Kitaev) is a
truncation of it to a few orbitals and short-range matrix elements.

## Many-body Green's functions

### Definitions

The time-ordered, retarded, and imaginary-time single-particle Green's functions
are

$$G(\mathbf{r}t;\mathbf{r}'t') = -i\langle T\,\psi(\mathbf{r},t)\psi^\dagger(\mathbf{r}',t')\rangle, \qquad
G^R(\mathbf{r}t;\mathbf{r}'t') = -i\,\theta(t-t')\langle\{\psi(\mathbf{r},t),\psi^\dagger(\mathbf{r}',t')\}\rangle,$$

$$\mathcal{G}(\mathbf{r}\tau;\mathbf{r}'\tau') = -\langle T_\tau\,\psi(\mathbf{r},\tau)\psi^\dagger(\mathbf{r}',\tau')\rangle .$$

$G^R$ is the causal response (analytic in the upper half $\omega$-plane) and is
what experiments measure; the time-ordered $G$ is what zero-temperature
perturbation theory produces; $\mathcal{G}$ is what finite-temperature
perturbation theory and quantum Monte Carlo produce.

### Spectral representation

Inserting a complete set of many-body eigenstates gives the Lehmann
representation. At $T = 0$, with energies measured from $\mu$,

$$G^R(\mathbf{k},\omega) = \sum_n\left[\frac{|\langle n|c_{\mathbf{k}}^\dagger|0\rangle|^2}{\omega - (E_n - E_0) + i0^+} + \frac{|\langle n|c_{\mathbf{k}}|0\rangle|^2}{\omega + (E_n - E_0) + i0^+}\right].$$

The **spectral function**

$$A(\mathbf{k},\omega) = -2\,\text{Im}\,G^R(\mathbf{k},\omega), \qquad \int\frac{d\omega}{2\pi}A(\mathbf{k},\omega) = 1,$$

is the probability density for adding ($\omega > 0$) or removing ($\omega < 0$) an
electron of momentum $\mathbf{k}$ with energy $\omega$. Its occupied part,
$f(\omega)A(\mathbf{k},\omega)$, is what ARPES measures; its momentum integral is
the density of states seen by STM.

### Self-energy and quasiparticles

All interaction effects in $G$ are collected in the self-energy $\Sigma$ through
the **Dyson equation**

$$G = G_0 + G_0\,\Sigma\,G \quad\Longleftrightarrow\quad G^{-1}(\mathbf{k},\omega) = \omega - \xi_{\mathbf{k}} - \Sigma(\mathbf{k},\omega).$$

If $\Sigma$ is small and smooth near the Fermi level, $G$ has a pole close to the
real axis and can be written as a coherent quasiparticle part plus an incoherent
background:

$$G^R(\mathbf{k},\omega) \approx \frac{Z_{\mathbf{k}}}{\omega - \tilde\xi_{\mathbf{k}} + i\Gamma_{\mathbf{k}}} + G_{\text{inc}}, \qquad
Z_{\mathbf{k}} = \left[1 - \frac{\partial\,\text{Re}\,\Sigma(\mathbf{k},\omega)}{\partial\omega}\right]^{-1}_{\omega = \tilde\xi_{\mathbf{k}}} .$$

The quasiparticle residue $0 < Z \le 1$ is the weight of the coherent peak and
equals the jump in the momentum distribution $n_{\mathbf{k}}$ at $k_F$; the mass
is renormalized as $m^\ast/m = 1/Z$ for a momentum-independent self-energy; and the
lifetime is $1/(2\Gamma)$, with $\Gamma \propto \omega^2 + \pi^2 T^2$ in a Fermi
liquid. A **non-Fermi liquid** is a metal in which this structure fails: $Z \to 0$
at the Fermi surface, as in the marginal Fermi liquid
$\text{Im}\,\Sigma \propto \max(|\omega|, T)$ used to describe the strange-metal
phase of cuprates. The Fermi-liquid side is developed on
[Metals & Magnetism](metals-and-magnetism.html).

### Matsubara formalism

At finite temperature $\mathcal{G}(\tau)$ is (anti)periodic on $\tau \in [0,\beta)$,
so it has a Fourier series over discrete **Matsubara frequencies**

$$\mathcal{G}(i\omega_n) = \int_0^\beta d\tau\, e^{i\omega_n\tau}\,\mathcal{G}(\tau), \qquad
\omega_n = \begin{cases}(2n+1)\pi/\beta & \text{fermions}\\ 2n\pi/\beta & \text{bosons}\end{cases}$$

The free fermion propagator is $\mathcal{G}_0(\mathbf{k}, i\omega_n) = 1/(i\omega_n - \xi_{\mathbf{k}})$,
and the Feynman rules are identical to $T = 0$ except that frequency integrals
become sums $T\sum_n$. Real-frequency quantities follow by **analytic
continuation** $i\omega_n \to \omega + i0^+$, which is exact for analytic
expressions but ill-conditioned for numerical data (it is usually done with
maximum-entropy or related regularized inversions).

### Linear response

Two-particle correlation functions describe the response to weak external fields.
The Kubo formula gives the retarded response of an observable $A$ to a
perturbation $-B\,F(t)$:

$$\chi_{AB}(t) = \frac{i}{\hbar}\,\theta(t)\,\langle[A(t), B(0)]\rangle ,$$

so that $\delta\langle A(t)\rangle = \int dt'\,\chi_{AB}(t-t')F(t')$ and a static susceptibility is
positive. (Texts that write the perturbation as $+BF$ have $-i$ instead.)
Conductivity (current-current), magnetic susceptibility (spin-spin), and the
dynamic structure factor measured by neutron and X-ray scattering are all of this
form. The fluctuation-dissipation theorem relates the absorptive part
$\chi''(\mathbf{q},\omega)$ to the scattering cross-section,
$S(\mathbf{q},\omega) = 2\,[1 + n_B(\omega)]\,\chi''(\mathbf{q},\omega)$, when $S$ is defined with $\int dt\,e^{i\omega t}$
and no factor $1/2\pi$.

## Band theory beyond free electrons

### The k·p method

Writing a Bloch state as $\psi_{n\mathbf{k}} = e^{i\mathbf{k}\cdot\mathbf{r}}u_{n\mathbf{k}}$
turns the crystal Hamiltonian into one for the periodic part,

$$H_{\mathbf{k}} = \frac{p^2}{2m_0} + V(\mathbf{r}) + \frac{\hbar}{m_0}\,\mathbf{k}\cdot\mathbf{p} + \frac{\hbar^2k^2}{2m_0},$$

and $\frac{\hbar}{m_0}\mathbf{k}\cdot\mathbf{p}$ can be treated as a perturbation
about a band extremum (taken at $\mathbf{k} = 0$). Second-order perturbation
theory gives the effective-mass tensor of band $n$:

$$\frac{m_0}{m^*_{ij}} = \delta_{ij} + \frac{2}{m_0}\sum_{m \neq n}\frac{\langle u_{n0}|p_i|u_{m0}\rangle\langle u_{m0}|p_j|u_{n0}\rangle}{E_n(0) - E_m(0)} .$$

Nearby bands with large momentum matrix elements therefore make masses light. The
**Kane model** keeps the coupled conduction and valence bands exactly. In its
simplest two-band form, with interband matrix element $P$ (units of energy times
length) and gap $E_g = E_c - E_v$,

$$H(\mathbf{k}) = \begin{pmatrix} E_c + \dfrac{\hbar^2k^2}{2m_0} & P k \\ P k & E_v + \dfrac{\hbar^2k^2}{2m_0}\end{pmatrix}, \qquad
E_\pm(\mathbf{k}) \approx \frac{E_c + E_v}{2} \pm \sqrt{\frac{E_g^2}{4} + P^2k^2},$$

so $m^\ast \approx \hbar^2E_g/(2P^2)$ near the band edge: narrow-gap semiconductors
(InSb, HgCdTe) have very light carriers and strongly non-parabolic bands. The
full 8-band Kane model adds spin-orbit coupling and underlies the band-inversion
mechanism of HgTe quantum wells.

### Wannier functions

Wannier functions are the lattice Fourier transforms of Bloch states,

$$w_n(\mathbf{r} - \mathbf{R}) = \frac{V_{\text{cell}}}{(2\pi)^3}\int_{\text{BZ}} d\mathbf{k}\; e^{-i\mathbf{k}\cdot\mathbf{R}}\,\psi_{n\mathbf{k}}(\mathbf{r}),$$

and give a localized orbital basis in which tight-binding and Hubbard models are
defined. They are not unique: any $\mathbf{k}$-dependent unitary mixing
$|u_{n\mathbf{k}}\rangle \to \sum_m U_{mn}(\mathbf{k})|u_{m\mathbf{k}}\rangle$
of a group of bands gives valid Wannier functions. **Maximally localized Wannier
functions** (Marzari and Vanderbilt) fix this gauge freedom by minimizing the
total spread

$$\Omega = \sum_n\left[\langle w_n|r^2|w_n\rangle - |\langle w_n|\mathbf{r}|w_n\rangle|^2\right].$$

Wannier-function centres are the modern theory of electric polarization (their
sum is the Berry phase of the occupied bands), and **exponentially localized
Wannier functions exist if and only if the bands are topologically trivial**: a
nonzero Chern number is an obstruction to Wannierization. This is the link between
band theory and topology developed next. In practice Wannier functions are
produced from DFT calculations by codes such as Wannier90 and used to build
downfolded models for DMFT and transport.

### Topological band theory

For a set of occupied bands, the **Berry connection** and **Berry curvature** are

$$\mathbf{A}_n(\mathbf{k}) = i\langle u_{n\mathbf{k}}|\nabla_{\mathbf{k}}u_{n\mathbf{k}}\rangle, \qquad
\boldsymbol{\Omega}_n(\mathbf{k}) = \nabla_{\mathbf{k}}\times\mathbf{A}_n = i\sum_{m\neq n}\frac{\langle u_{n\mathbf{k}}|\nabla_{\mathbf{k}}H|u_{m\mathbf{k}}\rangle\times\langle u_{m\mathbf{k}}|\nabla_{\mathbf{k}}H|u_{n\mathbf{k}}\rangle}{(E_n - E_m)^2}.$$

The second form shows that curvature concentrates where bands nearly touch. Berry
curvature enters semiclassical dynamics as an anomalous velocity,
$\dot{\mathbf{r}} = \hbar^{-1}\nabla_{\mathbf{k}}E_n - \dot{\mathbf{k}}\times\boldsymbol{\Omega}_n$,
which produces the intrinsic anomalous Hall effect.

<figure class="fig">
<svg viewBox="0 0 780 330" role="img" aria-label="Left: Berry curvature along a line through the Brillouin zone on either side of a band inversion. Right: Chern number against mass parameter">
  <path class="grid" d="M56 251.3L386 251.3"/>
  <text class="t2" x="48" y="255.8" text-anchor="end">−6</text>
  <path class="grid" d="M56 199.2L386 199.2"/>
  <text class="t2" x="48" y="203.7" text-anchor="end">−3</text>
  <path class="grid" d="M56 147L386 147"/>
  <text class="t2" x="48" y="151.5" text-anchor="end">0</text>
  <path class="grid" d="M56 94.8L386 94.8"/>
  <text class="t2" x="48" y="99.3" text-anchor="end">3</text>
  <path class="grid" d="M56 42.7L386 42.7"/>
  <text class="t2" x="48" y="47.2" text-anchor="end">6</text>
  <path class="grid" d="M56 34L56 260"/>
  <text class="t2" x="56" y="279" text-anchor="middle">−π</text>
  <path class="grid" d="M221 34L221 260"/>
  <text class="t2" x="221" y="279" text-anchor="middle">0</text>
  <path class="grid" d="M386 34L386 260"/>
  <text class="t2" x="386" y="279" text-anchor="middle">π</text>
  <path class="axis" d="M56 260L386 260"/>
  <path class="axis" d="M56 34L56 260"/>
  <text class="t2" x="221" y="301" text-anchor="middle">k<tspan dy="3">x</tspan><tspan dy="-3"> (at k</tspan><tspan dy="3">y</tspan><tspan dy="-3"> = 0)</tspan></text>
  <text class="t2" x="12" y="22">Berry curvature</text>
  <path class="s2" d="M56 145.4L81.6 145.3L107.1 145.2L132.7 145.1L158.3 145L170.7 145.3L176.5 145.7L180.6 146.2L183.1 146.7L185.5 147.2L187.2 147.7L188.8 148.3L190.5 149L192.1 149.9L193 150.4L193.8 151L194.6 151.6L195.4 152.3L196.3 153L197.1 153.9L197.9 154.8L198.7 155.9L199.6 157L200.4 158.3L201.2 159.7L202 161.3L202.8 163.1L203.7 165.1L204.5 167.3L205.3 169.7L206.2 172.4L207 175.4L207.8 178.7L208.6 182.3L209.5 186.2L210.3 190.4L211.1 195L211.9 199.8L216 226L216.9 230.8L217.7 235.1L218.5 238.7L219.4 241.4L220.2 243L221 243.6L221.8 243L222.7 241.4L223.5 238.7L224.3 235.1L225.1 230.8L226 226L229.2 204.9L230.1 199.8L230.9 195L231.7 190.4L232.6 186.2L233.4 182.3L234.2 178.7L235 175.4L235.9 172.4L236.7 169.7L237.5 167.3L238.3 165.1L239.2 163.1L240 161.3L240.8 159.7L241.6 158.3L242.5 157L243.3 155.9L244.1 154.8L244.9 153.9L245.8 153L246.6 152.3L247.4 151.6L248.2 151L249.1 150.4L249.9 149.9L251.5 149L253.2 148.3L254.8 147.7L256.5 147.2L259 146.7L262.2 146.1L267.2 145.6L280.4 145.1L306 145L331.6 145.2L357.1 145.3L382.7 145.4L386 145.4"/>
  <path class="s1" d="M56 144L81.6 143.9L107.1 143.5L132.7 142.6L149.2 141.4L158.3 140.3L164.1 139.3L169 138.3L172.3 137.4L175.6 136.3L178.1 135.3L180.6 134.2L182.2 133.3L183.9 132.3L185.5 131.3L187.2 130L188.8 128.6L190.5 127.1L192.1 125.3L193 124.3L193.8 123.2L194.6 122.1L195.4 120.9L196.3 119.6L197.1 118.3L197.9 116.8L198.7 115.2L199.6 113.5L200.4 111.8L201.2 109.9L202 107.8L202.8 105.7L203.7 103.4L204.5 101L205.3 98.4L207 92.9L208.6 86.9L213.6 67.4L214.4 64.3L215.2 61.4L216 58.7L216.9 56.3L217.7 54.3L218.5 52.6L219.4 51.4L220.2 50.7L221 50.4L221.8 50.7L222.7 51.4L223.5 52.6L224.3 54.3L225.1 56.3L226 58.7L226.8 61.4L227.6 64.3L229.2 70.6L232.6 83.7L234.2 89.9L235.9 95.7L236.7 98.4L237.5 101L238.3 103.4L239.2 105.7L240 107.8L240.8 109.9L241.6 111.8L242.5 113.5L243.3 115.2L244.1 116.8L244.9 118.3L245.8 119.6L246.6 120.9L247.4 122.1L248.2 123.2L249.1 124.3L249.9 125.3L251.5 127.1L253.2 128.6L254.8 130L256.5 131.3L258.1 132.3L259.8 133.3L261.4 134.2L263.9 135.3L266.4 136.3L269.7 137.4L273.8 138.5L278.8 139.5L287 140.7L302.7 142.2L328.3 143.3L353.8 143.8L379.4 144L386 144"/>
  <text x="247.3" y="67" text-anchor="start">m = −1.7</text>
  <text x="247.3" y="227" text-anchor="start">m = −2.3</text>
  <path class="grid" d="M450 233.9L750 233.9"/>
  <text class="t2" x="442" y="238.4" text-anchor="end">−1</text>
  <path class="grid" d="M450 147L750 147"/>
  <text class="t2" x="442" y="151.5" text-anchor="end">0</text>
  <path class="grid" d="M450 60.1L750 60.1"/>
  <text class="t2" x="442" y="64.6" text-anchor="end">1</text>
  <path class="grid" d="M450 34L450 260"/>
  <text class="t2" x="450" y="279" text-anchor="middle">−3</text>
  <path class="grid" d="M500 34L500 260"/>
  <text class="t2" x="500" y="279" text-anchor="middle">−2</text>
  <path class="grid" d="M550 34L550 260"/>
  <text class="t2" x="550" y="279" text-anchor="middle">−1</text>
  <path class="grid" d="M600 34L600 260"/>
  <text class="t2" x="600" y="279" text-anchor="middle">0</text>
  <path class="grid" d="M650 34L650 260"/>
  <text class="t2" x="650" y="279" text-anchor="middle">1</text>
  <path class="grid" d="M700 34L700 260"/>
  <text class="t2" x="700" y="279" text-anchor="middle">2</text>
  <path class="grid" d="M750 34L750 260"/>
  <text class="t2" x="750" y="279" text-anchor="middle">3</text>
  <path class="axis" d="M450 260L750 260"/>
  <path class="axis" d="M450 34L450 260"/>
  <text class="t2" x="600" y="301" text-anchor="middle">mass parameter m</text>
  <text class="t2" x="406" y="22">Chern number, lower band</text>
  <path class="s1" d="M450 147L500 147"/>
  <path class="s1" d="M500 60.1L600 60.1"/>
  <path class="s1" d="M600 233.9L700 233.9"/>
  <path class="s1" d="M700 147L750 147"/>
  <path class="edge dash" d="M500 233.9L500 60.1"/>
  <path class="edge dash" d="M600 233.9L600 60.1"/>
  <path class="edge dash" d="M700 233.9L700 60.1"/>
  <circle class="f1" cx="465" cy="147" r="4"/>
  <circle class="f1" cx="485" cy="147" r="4"/>
  <circle class="f1" cx="515" cy="60.1" r="4"/>
  <circle class="f1" cx="540" cy="60.1" r="4"/>
  <circle class="f1" cx="570" cy="60.1" r="4"/>
  <circle class="f1" cx="585" cy="60.1" r="4"/>
  <circle class="f1" cx="615" cy="233.9" r="4"/>
  <circle class="f1" cx="630" cy="233.9" r="4"/>
  <circle class="f1" cx="660" cy="233.9" r="4"/>
  <circle class="f1" cx="685" cy="233.9" r="4"/>
  <circle class="f1" cx="715" cy="147" r="4"/>
  <circle class="f1" cx="735" cy="147" r="4"/>
  <text class="t2" x="500" y="49.6" text-anchor="middle">gap closes</text>
</svg>
<figcaption>Two-band Qi-Wu-Zhang model. Left: just either side of m = −2 the curvature is concentrated at the momentum where the bands nearly touch, and it reverses sign through the transition. Right: its integral over the zone, divided by 2π (dots, numerical), stays on an integer until the gap closes.</figcaption>
</figure>

**Chern number and the TKNN formula.** In two dimensions the integral of the
curvature over the closed Brillouin zone is an integer, the Chern number, and the
Kubo formula for the Hall conductance of a band insulator reduces to

$$C_n = \frac{1}{2\pi}\int_{\text{BZ}} d^2k\;\Omega_n^z(\mathbf{k}) \in \mathbb{Z}, \qquad
\sigma_{xy} = \frac{e^2}{h}\sum_{n\,\in\,\text{occ}} C_n .$$

This is the TKNN result (Thouless, Kohmoto, Nightingale, den Nijs, 1982), which
explains the integer quantum Hall effect and, with Haldane's 1988 lattice model,
shows that quantized Hall conductance does not require a net magnetic field
(Chern insulators).

**The Z2 invariant.** With time-reversal symmetry ($\Theta^2 = -1$ for spin-1/2)
the total Chern number vanishes, but a $\mathbb{Z}_2$ invariant survives. Fu and
Kane expressed it through the sewing matrix
$w_{mn}(\mathbf{k}) = \langle u_{m,-\mathbf{k}}|\Theta|u_{n\mathbf{k}}\rangle$,
which is antisymmetric at the time-reversal-invariant momenta $\Gamma_i$:

$$(-1)^{\nu} = \prod_{i}\frac{\text{Pf}\,[w(\Gamma_i)]}{\sqrt{\det[w(\Gamma_i)]}},$$

with the product over the 4 TRIM in 2D or the 8 TRIM in 3D (the latter gives the
strong index $\nu_0$; products over TRIM in a plane give the three weak indices).
If the crystal also has inversion symmetry the formula simplifies to a product of
parity eigenvalues $\xi_{2m}(\Gamma_i) = \pm 1$ of the occupied Kramers pairs,

$$(-1)^{\nu_0} = \prod_{i=1}^{8}\prod_{m=1}^{N}\xi_{2m}(\Gamma_i),$$

which is how Bi₁₋ₓSbₓ and Bi₂Se₃ were first identified as
topological insulators.

**The tenfold way.** For non-interacting gapped fermions the possible
invariants are fixed by the dimension and by the presence or absence of three
antiunitary or chiral symmetries: time reversal $T$, particle-hole $C$, and their
product, chiral (sublattice) symmetry $S$. The Altland-Zirnbauer classes and
their invariants (the "periodic table" of Kitaev and Schnyder-Ryu-Furusaki-Ludwig)
are:

| Class | $T$ | $C$ | $S$ | $d=1$ | $d=2$ | $d=3$ | Example |
|---|---|---|---|---|---|---|---|
| A | 0 | 0 | 0 | 0 | $\mathbb{Z}$ | 0 | Quantum Hall, Chern insulator |
| AIII | 0 | 0 | 1 | $\mathbb{Z}$ | 0 | $\mathbb{Z}$ | Chiral-symmetric chains |
| AI | +1 | 0 | 0 | 0 | 0 | 0 | Spinless, time-reversal symmetric |
| BDI | +1 | +1 | 1 | $\mathbb{Z}$ | 0 | 0 | SSH chain, Kitaev chain with $T$ |
| D | 0 | +1 | 0 | $\mathbb{Z}_2$ | $\mathbb{Z}$ | 0 | Kitaev chain, $p+ip$ superconductor |
| DIII | $-1$ | +1 | 1 | $\mathbb{Z}_2$ | $\mathbb{Z}_2$ | $\mathbb{Z}$ | $^3$He-B |
| AII | $-1$ | 0 | 0 | 0 | $\mathbb{Z}_2$ | $\mathbb{Z}_2$ | 2D and 3D topological insulators |
| CII | $-1$ | $-1$ | 1 | $2\mathbb{Z}$ | 0 | $\mathbb{Z}_2$ | |
| C | 0 | $-1$ | 0 | 0 | $2\mathbb{Z}$ | 0 | $d+id$ superconductor |
| CI | +1 | $-1$ | 1 | 0 | 0 | $2\mathbb{Z}$ | |

($\pm 1$ gives the square of the antiunitary operator; 0 means the symmetry is
absent.) The table covers only internal symmetries. Crystalline symmetries
(mirrors, rotations, glides) add many more **topological crystalline** phases,
including higher-order phases with protected corner or hinge states. **Topological
quantum chemistry** and the related **symmetry-indicator** method (2017 onward)
diagnose band topology from the symmetry labels of Bloch states at high-symmetry
momenta alone, which made high-throughput searches of materials databases
possible; those surveys found that topological bands are common rather than
exotic.

## Superconductivity formalism

### Bogoliubov-de Gennes formalism

Mean-field pairing theory is written in the doubled (Nambu) space of particles and
holes. With $\Psi_{\mathbf{k}} = (c_{\mathbf{k}\uparrow}, c_{\mathbf{k}\downarrow}, c_{-\mathbf{k}\uparrow}^\dagger, c_{-\mathbf{k}\downarrow}^\dagger)^T$,

$$H = \frac{1}{2}\sum_{\mathbf{k}}\Psi_{\mathbf{k}}^\dagger H_{\text{BdG}}(\mathbf{k})\Psi_{\mathbf{k}}, \qquad
H_{\text{BdG}}(\mathbf{k}) = \begin{pmatrix} h(\mathbf{k}) & \Delta(\mathbf{k}) \\ \Delta^\dagger(\mathbf{k}) & -h^T(-\mathbf{k})\end{pmatrix},$$

where $h$ is the normal-state Bloch Hamiltonian and the $2\times 2$ gap matrix
satisfies $\Delta^T(\mathbf{k}) = -\Delta(-\mathbf{k})$ by Fermi statistics. The
doubling builds in a particle-hole symmetry,

$$\tau_x H_{\text{BdG}}^*(\mathbf{k})\,\tau_x = -H_{\text{BdG}}(-\mathbf{k}),$$

so eigenvalues come in $\pm E$ pairs. This is the symmetry $C$ of the tenfold way,
and the reason a zero-energy BdG state can be its own antiparticle (a Majorana
mode). For spin-singlet pairing in a single band the problem reduces to the
reduced Nambu spinor $(c_{\mathbf{k}\uparrow}, c_{-\mathbf{k}\downarrow}^\dagger)$:

$$H_{\mathbf{k}} = \begin{pmatrix}\xi_{\mathbf{k}} & \Delta_{\mathbf{k}}\\ \Delta_{\mathbf{k}}^* & -\xi_{\mathbf{k}}\end{pmatrix}, \qquad
E_{\mathbf{k}} = \pm\sqrt{\xi_{\mathbf{k}}^2 + |\Delta_{\mathbf{k}}|^2},$$

with $\Delta_{\mathbf{k}}$ determined self-consistently by the BCS gap equation
(see [Emergent Phases](emergent-phases.html#bcs-theory)). In real space the same
structure, the BdG equations, handles vortices, interfaces, and Andreev bound
states.

### Ginzburg-Landau theory

Near $T_c$ the free energy is expanded in a complex order parameter $\psi(\mathbf{r})$
coupled minimally to the vector potential, with pair charge $e^\ast = 2e$ and mass
$m^\ast$ (conventionally $2m$):

$$F = \int d^3r\left[\alpha|\psi|^2 + \frac{\beta}{2}|\psi|^4 + \frac{1}{2m^*}\left|(-i\hbar\nabla - e^*\mathbf{A})\psi\right|^2 + \frac{(\nabla\times\mathbf{A})^2}{2\mu_0}\right], \qquad \alpha \propto (T - T_c).$$

Varying with respect to $\psi^\ast$ and $\mathbf{A}$ gives the two GL equations:

$$\alpha\psi + \beta|\psi|^2\psi + \frac{1}{2m^*}\left(-i\hbar\nabla - e^*\mathbf{A}\right)^2\psi = 0,$$

$$\mathbf{j} = \frac{e^*\hbar}{2m^* i}\left(\psi^*\nabla\psi - \psi\nabla\psi^*\right) - \frac{e^{*2}}{m^*}|\psi|^2\mathbf{A}.$$

The two length scales are the **coherence length** and the **penetration depth**,

$$\xi = \frac{\hbar}{\sqrt{2m^*|\alpha|}}, \qquad \lambda = \sqrt{\frac{m^*}{\mu_0 e^{*2}|\psi_0|^2}}, \qquad |\psi_0|^2 = \frac{|\alpha|}{\beta},$$

both diverging as $(T_c - T)^{-1/2}$, so their ratio $\kappa = \lambda/\xi$ is
nearly temperature independent. $\kappa < 1/\sqrt{2}$ gives a type I
superconductor (positive normal-superconductor surface energy); $\kappa > 1/\sqrt{2}$
gives type II, which admits Abrikosov vortices each carrying one flux quantum
$\Phi_0 = h/2e$ between $H_{c1}$ and $H_{c2} = \Phi_0/(2\pi\mu_0\xi^2)$.

### Josephson effects

The two Josephson relations, $I = I_c\sin\varphi$ and $d\varphi/dt = 2eV/\hbar$, are introduced on
[Emergent Phases](emergent-phases.html#josephson-effects-and-superconducting-circuits).
A real junction is modelled by the **resistively and capacitively shunted
junction** (RCSJ): a Josephson element in parallel with a resistance $R$ and
capacitance $C$. Current conservation gives

$$\frac{\hbar C}{2e}\frac{d^2\varphi}{dt^2} + \frac{\hbar}{2eR}\frac{d\varphi}{dt} + I_c\sin\varphi = I,$$

the equation of a damped particle in the tilted-washboard potential
$U(\varphi) = -E_J\cos\varphi - (\hbar I/2e)\varphi$ with Josephson energy
$E_J = \hbar I_c/2e$. The Stewart-McCumber parameter
$\beta_c = 2eI_cR^2C/\hbar$ decides whether the $I$-$V$ curve is hysteretic
($\beta_c \gg 1$). Under microwave irradiation at frequency $\omega$ the phase
locks and the $I$-$V$ curve develops **Shapiro steps** at

$$V_n = n\,\frac{\hbar\omega}{2e},$$

which, because $K_J = 2e/h$ is exact in the 2019 SI, realize the volt. Quantizing
$\varphi$ and its conjugate charge turns the same circuit into a superconducting
qubit: the transmon is the $E_J \gg E_C$ limit of the Cooper-pair box.

## Quantum Hall field theory

### Landau levels and the lowest Landau level

In a field $B$ the kinetic energy of a 2D electron is quantized into Landau levels
$E_n = \hbar\omega_c(n + \frac12)$, each with degeneracy $B/\Phi_0$ per unit area
($\Phi_0 = h/e$). The magnetic length is $\ell_B = \sqrt{\hbar/eB}$ and the filling
factor is $\nu = 2\pi\ell_B^2 n$. In the symmetric gauge the lowest-Landau-level
(LLL) states are

$$\phi_m(z) = \frac{1}{\sqrt{2\pi\, 2^m m!}\;\ell_B}\;\left(\frac{z}{\ell_B}\right)^m e^{-|z|^2/4\ell_B^2}, \qquad m = 0, 1, 2, \ldots$$

with $z = x - iy$ (or $x + iy$, depending on the sign of the field). State $m$ is a
ring of radius $\sqrt{2m}\,\ell_B$. Any LLL wavefunction is therefore an analytic
function of the $z_i$ times a Gaussian, which is why trial states such as
Laughlin's are written as polynomials.

### Projected density algebra

Once the Landau-level spacing is the largest energy, the physics is that of the
interaction projected onto a single level. The projected density operators
$\bar\rho(\mathbf{q})$ no longer commute; they obey the
Girvin-MacDonald-Platzman (GMP) algebra

$$[\bar\rho(\mathbf{q}), \bar\rho(\mathbf{q}')] = 2i\,e^{\ell_B^2\,\mathbf{q}\cdot\mathbf{q}'/2}\,\sin\!\left(\frac{\ell_B^2}{2}\,\mathbf{q}\times\mathbf{q}'\right)\bar\rho(\mathbf{q} + \mathbf{q}'),$$

(sign of the cross product depending on field orientation). The same algebra,
approximately realized in flat Chern bands with near-uniform Berry curvature, is
why fractional Chern and fractional quantum anomalous Hall states can form in
moiré materials without a magnetic field.

### Composite fermions

Jain's construction attaches two flux quanta to each electron. The composite
fermions see a reduced effective field

$$B^* = B - 2\Phi_0\, n,$$

and fill an integer number $p$ of their own Landau levels (Lambda levels). The
electron trial state is

$$\Psi_{\nu} = P_{\text{LLL}}\prod_{i<j}(z_i - z_j)^2\;\Phi_{\pm p}, \qquad \nu = \frac{p}{2p \pm 1},$$

which reproduces the principal FQH sequence $1/3, 2/5, 3/7, \ldots$ and
$2/3, 3/5, \ldots$.

<figure class="fig">
<svg viewBox="0 0 760 300" role="img" aria-label="Fractional quantum Hall states of the Jain sequences placed by filling factor, with height proportional to the effective field of composite fermions">
  <path class="grid" d="M60 234L720 234"/>
  <text class="t2" x="52" y="238.5" text-anchor="end">0</text>
  <path class="grid" d="M60 186.4L720 186.4"/>
  <text class="t2" x="52" y="190.9" text-anchor="end">0.1</text>
  <path class="grid" d="M60 138.8L720 138.8"/>
  <text class="t2" x="52" y="143.3" text-anchor="end">0.2</text>
  <path class="grid" d="M60 91.1L720 91.1"/>
  <text class="t2" x="52" y="95.6" text-anchor="end">0.3</text>
  <path class="grid" d="M60 43.5L720 43.5"/>
  <text class="t2" x="52" y="48" text-anchor="end">0.4</text>
  <path class="grid" d="M90 34L90 234"/>
  <text class="t2" x="90" y="253" text-anchor="middle">0.3</text>
  <path class="grid" d="M240 34L240 234"/>
  <text class="t2" x="240" y="253" text-anchor="middle">0.4</text>
  <path class="grid" d="M390 34L390 234"/>
  <text class="t2" x="390" y="253" text-anchor="middle">0.5</text>
  <path class="grid" d="M540 34L540 234"/>
  <text class="t2" x="540" y="253" text-anchor="middle">0.6</text>
  <path class="grid" d="M690 34L690 234"/>
  <text class="t2" x="690" y="253" text-anchor="middle">0.7</text>
  <path class="axis" d="M60 234L720 234"/>
  <path class="axis" d="M60 34L60 234"/>
  <text class="t2" x="390" y="275" text-anchor="middle">filling factor ν</text>
  <text class="t2" x="16" y="22">|B*| / B</text>
  <path class="edge dash" d="M76.6 35L99.8 49.7L123 64.5L146.2 79.2L169.4 94L192.7 108.7L215.9 123.4L239.1 138.2L262.3 152.9L285.5 167.7L308.7 182.4L332 197.1L355.2 211.9L378.4 226.6L388.3 232.9L391.7 232.9L414.9 218.2L438.1 203.5L461.3 188.7L484.5 174L507.7 159.2L531 144.5L554.2 129.8L577.4 115L600.6 100.3L623.8 85.5L647 70.8L670.3 56.1L693.5 41.3L703.4 35"/>
  <path class="s1" d="M140 234L140 75.3" stroke-width="3"/>
  <text x="140" y="66.3" text-anchor="middle">1/3</text>
  <path class="s1" d="M240 234L240 138.8" stroke-width="3"/>
  <text x="240" y="129.8" text-anchor="middle">2/5</text>
  <path class="s1" d="M282.9 234L282.9 166" stroke-width="3"/>
  <text x="282.9" y="157" text-anchor="middle">3/7</text>
  <path class="s1" d="M306.7 234L306.7 181.1" stroke-width="3"/>
  <path class="s1" d="M321.8 234L321.8 190.7" stroke-width="3"/>
  <path class="s1" d="M332.3 234L332.3 197.4" stroke-width="3"/>
  <path class="s1" d="M340 234L340 202.3" stroke-width="3"/>
  <path class="s2" d="M640 234L640 75.3" stroke-width="3"/>
  <text x="640" y="66.3" text-anchor="middle">2/3</text>
  <path class="s2" d="M540 234L540 138.8" stroke-width="3"/>
  <text x="540" y="129.8" text-anchor="middle">3/5</text>
  <path class="s2" d="M497.1 234L497.1 166" stroke-width="3"/>
  <text x="497.1" y="157" text-anchor="middle">4/7</text>
  <path class="s2" d="M473.3 234L473.3 181.1" stroke-width="3"/>
  <path class="s2" d="M458.2 234L458.2 190.7" stroke-width="3"/>
  <path class="s2" d="M447.7 234L447.7 197.4" stroke-width="3"/>
  <text class="t2" x="390" y="138.8" text-anchor="middle">Fermi sea of</text>
  <text class="t2" x="390" y="155.8" text-anchor="middle">composite fermions</text>
  <path class="edge" d="M390 162.8L390 222.7"/>
  <path class="head" d="M390 228.3L386.7 221L393.3 221Z"/>
</svg>
<figcaption>Each fraction is an integer quantum Hall state of composite fermions in the residual field B* = B(1 − 2ν). The bars shorten toward ν = 1/2, where B* vanishes. Measured gaps shrink in the same order, which is why high-order fractions need cleaner samples and lower temperatures.</figcaption>
</figure>

At $\nu = 1/2$, $B^\ast = 0$ and the composite fermions form a
Fermi sea (the Halperin-Lee-Read state), observed through commensurability
oscillations and surface acoustic waves. Dirac composite-fermion theory (Son, 2015)
reformulated this state in a particle-hole symmetric way.

### Chern-Simons and K-matrix theory

The low-energy theory of an abelian quantum Hall fluid is a Chern-Simons theory of
emergent gauge fields $a^I_\mu$ that encode the conserved current
$j^\mu = \frac{1}{2\pi}\epsilon^{\mu\nu\lambda}\partial_\nu a_\lambda$:

$$\mathcal{L} = -\frac{K_{IJ}}{4\pi}\,\epsilon^{\mu\nu\lambda}a^I_\mu\partial_\nu a^J_\lambda + \frac{e}{2\pi}\,t_I\,\epsilon^{\mu\nu\lambda}A_\mu\partial_\nu a^I_\lambda + \ell_I\, a^I_\mu\, j^\mu_{\text{qp}} .$$

The integer symmetric **K matrix** and charge vector $t$ determine all universal
data:

| Quantity | K-matrix expression | Laughlin $\nu = 1/m$ ($K = m$) |
|---|---|---|
| Hall conductance | $\sigma_{xy} = \frac{e^2}{h}\,t^TK^{-1}t$ | $\frac{1}{m}\frac{e^2}{h}$ |
| Quasiparticle charge | $Q_\ell = e\,t^TK^{-1}\ell$ | $e/m$ |
| Exchange statistics | $\theta_\ell = \pi\,\ell^TK^{-1}\ell$ | $\pi/m$ |
| Torus ground-state degeneracy | $\lvert\det K\rvert$ | $m$ |
| Edge modes | signature of $K$ (chiral count) | one chiral boson |

A single level-$k$ Chern-Simons term also implements **flux attachment**
(statistical transmutation): binding $k$ flux quanta to a particle changes its
exchange phase by $k\pi$, so fermions plus an odd number of flux quanta behave as
bosons and vice versa. Non-abelian states such as the Moore-Read Pfaffian proposed
for $\nu = 5/2$ require non-abelian Chern-Simons theories (e.g. $SU(2)_2$).

## Strongly correlated electrons

### t-J and Anderson impurity models

At large on-site repulsion $U \gg t$ and near half filling, second-order
perturbation theory in $t/U$ reduces the Hubbard model to the **t-J model**,

$$H_{tJ} = -t\sum_{\langle ij\rangle\sigma}P\left(c_{i\sigma}^\dagger c_{j\sigma} + \text{h.c.}\right)P + J\sum_{\langle ij\rangle}\left(\mathbf{S}_i\cdot\mathbf{S}_j - \frac{n_in_j}{4}\right), \qquad J = \frac{4t^2}{U},$$

where $P$ projects out doubly occupied sites (a three-site hopping term of the
same order is usually dropped). At half filling it is the Heisenberg
antiferromagnet; doped, it is the standard minimal model for cuprates.

The **single-impurity Anderson model** describes one correlated orbital
hybridized with a conduction band:

$$H = \sum_{\mathbf{k}\sigma}\epsilon_{\mathbf{k}}c_{\mathbf{k}\sigma}^\dagger c_{\mathbf{k}\sigma} + \epsilon_d\sum_\sigma n_{d\sigma} + U n_{d\uparrow}n_{d\downarrow} + \sum_{\mathbf{k}\sigma}\left(V_{\mathbf{k}}c_{\mathbf{k}\sigma}^\dagger d_\sigma + \text{h.c.}\right).$$

The bath enters only through the hybridization function
$\Delta(\omega) = \sum_{\mathbf{k}}|V_{\mathbf{k}}|^2/(\omega - \epsilon_{\mathbf{k}})$.
In the local-moment regime the Schrieffer-Wolff transformation maps it to the
Kondo model, whose low-temperature screening of the moment below
$T_K \sim D\,e^{-1/(\rho J_K)}$ is solved exactly by Wilson's numerical
renormalization group and the Bethe ansatz.

### Dynamical mean-field theory

DMFT (Georges, Kotliar, and collaborators, 1989-1996) maps a lattice model onto
an Anderson impurity embedded in a self-consistently determined bath. The
approximation is that the self-energy is local, $\Sigma(\mathbf{k},\omega) \to \Sigma(\omega)$,
which becomes exact in infinite dimensions. The self-consistency loop is:

$$G_{\text{loc}}(\omega) = \frac{1}{N}\sum_{\mathbf{k}}\frac{1}{\omega + \mu - \epsilon_{\mathbf{k}} - \Sigma(\omega)}, \qquad
\mathcal{G}_0^{-1}(\omega) = G_{\text{loc}}^{-1}(\omega) + \Sigma(\omega) = \omega + \mu - \Delta(\omega),$$

$$\Sigma(\omega) = \mathcal{G}_0^{-1}(\omega) - G_{\text{imp}}^{-1}(\omega), \qquad \text{converged when } G_{\text{imp}} = G_{\text{loc}} .$$

```mermaid
flowchart LR
    S0["Initial guess<br/>Σ(ω)"] --> L["Lattice Dyson equation<br/>G_loc = (1/N) Σ_k [ω + μ − ε_k − Σ]⁻¹"]
    L --> W["Weiss field<br/>𝒢₀⁻¹ = G_loc⁻¹ + Σ"]
    W --> I["Solve impurity problem<br/>CT-QMC, ED, NRG → G_imp"]
    I --> N["Update self-energy<br/>Σ = 𝒢₀⁻¹ − G_imp⁻¹"]
    N --> C{"G_imp = G_loc?"}
    C -- no --> L
    C -- yes --> D["Converged local Σ(ω)<br/>→ A(k,ω), Mott transition"]
```

<figure class="fig">
<svg viewBox="0 0 740 380" role="img" aria-label="Local density of states from dynamical mean-field theory for four interaction strengths, showing a quasiparticle peak that narrows and vanishes">
  <path class="w1" d="M150 96L151.8 96L153.6 96L155.4 96L157.2 96L159 96L160.7 96L162.5 96L164.3 96L166.1 96L167.9 96L169.7 96L171.4 96L173.2 96L175 96L176.8 96L178.6 96L180.4 95.9L182.2 95.9L183.9 95.9L185.7 95.9L187.5 95.9L189.3 95.9L191.1 95.9L192.9 95.9L194.6 95.9L196.4 95.9L198.2 95.9L200 95.9L201.8 95.9L203.6 95.9L205.4 95.9L207.1 95.9L208.9 95.9L210.7 95.9L212.5 95.9L214.3 95.9L216.1 95.9L217.9 95.9L219.6 95.9L221.4 95.9L223.2 95.9L225 95.9L226.8 95.9L228.6 95.9L230.3 95.9L232.1 95.9L233.9 95.9L235.7 95.9L237.5 95.9L239.3 95.9L241.1 95.9L242.8 95.9L244.6 95.9L246.4 95.9L248.2 95.9L250 95.9L251.8 95.9L253.6 95.9L255.3 95.9L257.1 95.9L258.9 95.8L260.7 95.8L262.5 95.8L264.3 95.8L266 95.8L267.8 95.8L269.6 95.8L271.4 95.8L273.2 95.8L275 95.8L276.8 95.8L278.5 95.8L280.3 95.7L282.1 95.7L283.9 95.7L285.7 95.7L287.5 95.7L289.3 95.7L291 95.6L292.8 95.6L294.6 95.6L296.4 95.6L298.2 95.5L300 95.5L301.7 95.4L303.5 95.4L305.3 95.3L307.1 95.2L308.9 95.1L310.7 95L312.5 94.8L314.2 94.6L316 94.1L317.8 93.2L319.6 89.9L321.4 82.8L323.2 77.3L324.9 73.1L326.7 69.6L328.5 66.5L330.3 63.9L332.1 61.5L333.9 59.3L335.7 57.3L337.4 55.5L339.2 53.8L341 52.2L342.8 50.8L344.6 49.4L346.4 48.1L348.2 47L349.9 45.9L351.7 44.9L353.5 43.9L355.3 43L357.1 42.2L358.9 41.5L360.6 40.8L362.4 40.1L364.2 39.6L366 39L367.8 38.6L369.6 38.1L371.4 37.8L373.1 37.4L374.9 37.1L376.7 36.9L378.5 36.7L380.3 36.6L382.1 36.5L383.9 36.4L385.6 36.4L387.4 36.5L389.2 36.5L391 36.7L392.8 36.9L394.6 37.1L396.3 37.3L398.1 37.7L399.9 38L401.7 38.4L403.5 38.9L405.3 39.4L407.1 40L408.8 40.6L410.6 41.3L412.4 42L414.2 42.8L416 43.7L417.8 44.6L419.6 45.6L421.3 46.7L423.1 47.8L424.9 49L426.7 50.4L428.5 51.8L430.3 53.3L432 55L433.8 56.7L435.6 58.7L437.4 60.8L439.2 63.1L441 65.7L442.8 68.7L444.5 72L446.3 76L448.1 81.1L449.9 87.9L451.7 92.7L453.5 93.9L455.3 94.5L457 94.8L458.8 95L460.6 95.1L462.4 95.2L464.2 95.3L466 95.4L467.7 95.4L469.5 95.5L471.3 95.5L473.1 95.6L474.9 95.6L476.7 95.6L478.5 95.6L480.2 95.7L482 95.7L483.8 95.7L485.6 95.7L487.4 95.7L489.2 95.7L490.9 95.8L492.7 95.8L494.5 95.8L496.3 95.8L498.1 95.8L499.9 95.8L501.7 95.8L503.4 95.8L505.2 95.8L507 95.8L508.8 95.8L510.6 95.8L512.4 95.9L514.2 95.9L515.9 95.9L517.7 95.9L519.5 95.9L521.3 95.9L523.1 95.9L524.9 95.9L526.6 95.9L528.4 95.9L530.2 95.9L532 95.9L533.8 95.9L535.6 95.9L537.4 95.9L539.1 95.9L540.9 95.9L542.7 95.9L544.5 95.9L546.3 95.9L548.1 95.9L549.9 95.9L551.6 95.9L553.4 95.9L555.2 95.9L557 95.9L558.8 95.9L560.6 95.9L562.3 95.9L564.1 95.9L565.9 95.9L567.7 95.9L569.5 95.9L571.3 95.9L573.1 95.9L574.8 95.9L576.6 95.9L578.4 95.9L580.2 95.9L582 95.9L583.8 95.9L585.6 95.9L587.3 95.9L589.1 95.9L590.9 96L592.7 96L594.5 96L596.3 96L598 96L599.8 96L601.6 96L603.4 96L605.2 96L607 96L608.8 96L610.5 96L612.3 96L614.1 96L615.9 96L617.7 96L619.5 96L619.5 96L150 96Z"/>
  <path class="axis" d="M150 96L620 96"/>
  <text class="th" x="20" y="62">U = 0 D</text>
  <text class="t2" x="20" y="81">free band</text>
  <path class="w1" d="M150 177.9L151.8 177.9L153.6 177.9L155.4 177.9L157.2 177.9L159 177.9L160.7 177.9L162.5 177.9L164.3 177.9L166.1 177.9L167.9 177.9L169.7 177.9L171.4 177.9L173.2 177.9L175 177.9L176.8 177.9L178.6 177.9L180.4 177.9L182.2 177.9L183.9 177.9L185.7 177.9L187.5 177.8L189.3 177.8L191.1 177.8L192.9 177.8L194.6 177.8L196.4 177.8L198.2 177.8L200 177.8L201.8 177.7L203.6 177.7L205.4 177.7L207.1 177.7L208.9 177.7L210.7 177.6L212.5 177.6L214.3 177.6L216.1 177.5L217.9 177.5L219.6 177.4L221.4 177.4L223.2 177.3L225 177.3L226.8 177.2L228.6 177.2L230.3 177.1L232.1 177L233.9 176.9L235.7 176.8L237.5 176.7L239.3 176.5L241.1 176.4L242.8 176.3L244.6 176.1L246.4 175.9L248.2 175.7L250 175.5L251.8 175.3L253.6 175L255.3 174.7L257.1 174.4L258.9 174.1L260.7 173.7L262.5 173.3L264.3 172.8L266 172.3L267.8 171.8L269.6 171.2L271.4 170.5L273.2 169.7L275 168.9L276.8 168L278.5 167L280.3 166L282.1 164.9L283.9 163.8L285.7 162.8L287.5 161.7L289.3 160.7L291 159.8L292.8 159.1L294.6 158.4L296.4 157.9L298.2 157.5L300 157.2L301.7 157.1L303.5 157L305.3 157L307.1 157.2L308.9 157.3L310.7 157.5L312.5 157.8L314.2 158L316 158.3L317.8 158.6L319.6 158.9L321.4 159.2L323.2 159.5L324.9 159.8L326.7 160L328.5 160.2L330.3 160.4L332.1 160.5L333.9 160.6L335.7 160.6L337.4 160.5L339.2 160.4L341 160.2L342.8 159.9L344.6 159.5L346.4 158.9L348.2 158.1L349.9 157L351.7 155.6L353.5 153.7L355.3 151.2L357.1 148.3L358.9 145.1L360.6 141.7L362.4 138.4L364.2 135.3L366 132.4L367.8 129.8L369.6 127.4L371.4 125.4L373.1 123.7L374.9 122.2L376.7 121L378.5 120L380.3 119.2L382.1 118.7L383.9 118.5L385.6 118.4L387.4 118.6L389.2 119.1L391 119.7L392.8 120.6L394.6 121.8L396.3 123.2L398.1 124.9L399.9 126.8L401.7 129.1L403.5 131.6L405.3 134.4L407.1 137.5L408.8 140.8L410.6 144.1L412.4 147.4L414.2 150.5L416 153L417.8 155.1L419.6 156.6L421.3 157.8L423.1 158.7L424.9 159.3L426.7 159.8L428.5 160.1L430.3 160.4L432 160.5L433.8 160.6L435.6 160.6L437.4 160.5L439.2 160.4L441 160.3L442.8 160.1L444.5 159.8L446.3 159.6L448.1 159.3L449.9 159L451.7 158.7L453.5 158.4L455.3 158.1L457 157.8L458.8 157.6L460.6 157.4L462.4 157.2L464.2 157.1L466 157L467.7 157L469.5 157.2L471.3 157.4L473.1 157.8L474.9 158.3L476.7 158.9L478.5 159.6L480.2 160.5L482 161.4L483.8 162.5L485.6 163.5L487.4 164.6L489.2 165.7L490.9 166.7L492.7 167.7L494.5 168.7L496.3 169.5L498.1 170.3L499.9 171L501.7 171.6L503.4 172.2L505.2 172.7L507 173.2L508.8 173.6L510.6 174L512.4 174.3L514.2 174.6L515.9 174.9L517.7 175.2L519.5 175.4L521.3 175.6L523.1 175.9L524.9 176L526.6 176.2L528.4 176.4L530.2 176.5L532 176.6L533.8 176.8L535.6 176.9L537.4 177L539.1 177L540.9 177.1L542.7 177.2L544.5 177.3L546.3 177.3L548.1 177.4L549.9 177.4L551.6 177.5L553.4 177.5L555.2 177.6L557 177.6L558.8 177.6L560.6 177.7L562.3 177.7L564.1 177.7L565.9 177.7L567.7 177.7L569.5 177.8L571.3 177.8L573.1 177.8L574.8 177.8L576.6 177.8L578.4 177.8L580.2 177.8L582 177.8L583.8 177.9L585.6 177.9L587.3 177.9L589.1 177.9L590.9 177.9L592.7 177.9L594.5 177.9L596.3 177.9L598 177.9L599.8 177.9L601.6 177.9L603.4 177.9L605.2 177.9L607 177.9L608.8 177.9L610.5 177.9L612.3 177.9L614.1 177.9L615.9 177.9L617.7 177.9L619.5 177.9L619.5 178L150 178Z"/>
  <path class="axis" d="M150 178L620 178"/>
  <text class="th" x="20" y="144">U = 1.5 D</text>
  <text class="t2" x="20" y="163">correlated metal</text>
  <text x="634" y="148">Z ≈ 0.54</text>
  <path class="w1" d="M150 259.8L151.8 259.8L153.6 259.8L155.4 259.8L157.2 259.8L159 259.8L160.7 259.8L162.5 259.8L164.3 259.8L166.1 259.7L167.9 259.7L169.7 259.7L171.4 259.7L173.2 259.7L175 259.7L176.8 259.6L178.6 259.6L180.4 259.6L182.2 259.6L183.9 259.5L185.7 259.5L187.5 259.5L189.3 259.4L191.1 259.4L192.9 259.3L194.6 259.3L196.4 259.2L198.2 259.1L200 259.1L201.8 259L203.6 258.9L205.4 258.8L207.1 258.7L208.9 258.6L210.7 258.4L212.5 258.3L214.3 258.1L216.1 257.9L217.9 257.7L219.6 257.4L221.4 257.2L223.2 256.9L225 256.5L226.8 256.2L228.6 255.8L230.3 255.4L232.1 254.9L233.9 254.4L235.7 253.8L237.5 253.2L239.3 252.6L241.1 251.9L242.8 251.1L244.6 250.3L246.4 249.4L248.2 248.4L250 247.4L251.8 246.3L253.6 245.2L255.3 244.1L257.1 243L258.9 242L260.7 241.2L262.5 240.4L264.3 239.8L266 239.3L267.8 238.9L269.6 238.6L271.4 238.4L273.2 238.3L275 238.1L276.8 238L278.5 237.8L280.3 237.5L282.1 237.2L283.9 236.7L285.7 236.2L287.5 235.5L289.3 234.6L291 233.6L292.8 232.4L294.6 231.1L296.4 229.8L298.2 228.4L300 227.1L301.7 226L303.5 225.2L305.3 224.8L307.1 224.8L308.9 225.4L310.7 226.5L312.5 228L314.2 229.8L316 231.9L317.8 234.3L319.6 236.8L321.4 239.3L323.2 241.8L324.9 244.1L326.7 246.1L328.5 247.8L330.3 249.1L332.1 250.3L333.9 251.2L335.7 252L337.4 252.5L339.2 252.6L341 252.3L342.8 252L344.6 251.9L346.4 252L348.2 252.3L349.9 252.6L351.7 253.1L353.5 253.5L355.3 253.8L357.1 253.7L358.9 253.4L360.6 253.3L362.4 253.3L364.2 253.3L366 253.4L367.8 253.4L369.6 252.8L371.4 249.3L373.1 237.1L374.9 224.1L376.7 215.1L378.5 209L380.3 204.8L382.1 202.1L383.9 200.7L385.6 200.5L387.4 201.6L389.2 203.8L391 207.6L392.8 213.1L394.6 221.2L396.3 232.9L398.1 246.9L399.9 252.3L401.7 253.4L403.5 253.4L405.3 253.3L407.1 253.3L408.8 253.3L410.6 253.4L412.4 253.6L414.2 253.8L416 253.6L417.8 253.2L419.6 252.8L421.3 252.4L423.1 252.1L424.9 251.9L426.7 251.9L428.5 252.2L430.3 252.5L432 252.5L433.8 252.1L435.6 251.4L437.4 250.6L439.2 249.5L441 248.2L442.8 246.6L444.5 244.7L446.3 242.5L448.1 240.1L449.9 237.5L451.7 235L453.5 232.6L455.3 230.4L457 228.5L458.8 226.9L460.6 225.6L462.4 224.9L464.2 224.7L466 225L467.7 225.7L469.5 226.8L471.3 228L473.1 229.4L474.9 230.7L476.7 232.1L478.5 233.3L480.2 234.4L482 235.3L483.8 236L485.6 236.6L487.4 237.1L489.2 237.4L490.9 237.7L492.7 237.9L494.5 238.1L496.3 238.2L498.1 238.4L499.9 238.6L501.7 238.8L503.4 239.2L505.2 239.6L507 240.2L508.8 240.9L510.6 241.8L512.4 242.7L514.2 243.8L515.9 244.9L517.7 246L519.5 247.1L521.3 248.1L523.1 249.1L524.9 250L526.6 250.9L528.4 251.7L530.2 252.4L532 253.1L533.8 253.7L535.6 254.2L537.4 254.7L539.1 255.2L540.9 255.7L542.7 256.1L544.5 256.4L546.3 256.8L548.1 257.1L549.9 257.4L551.6 257.6L553.4 257.8L555.2 258L557 258.2L558.8 258.4L560.6 258.5L562.3 258.7L564.1 258.8L565.9 258.9L567.7 259L569.5 259.1L571.3 259.1L573.1 259.2L574.8 259.3L576.6 259.3L578.4 259.4L580.2 259.4L582 259.4L583.8 259.5L585.6 259.5L587.3 259.5L589.1 259.6L590.9 259.6L592.7 259.6L594.5 259.6L596.3 259.7L598 259.7L599.8 259.7L601.6 259.7L603.4 259.7L605.2 259.8L607 259.8L608.8 259.8L610.5 259.8L612.3 259.8L614.1 259.8L615.9 259.8L617.7 259.8L619.5 259.8L619.5 260L150 260Z"/>
  <path class="axis" d="M150 260L620 260"/>
  <text class="th" x="20" y="226">U = 2.5 D</text>
  <text class="t2" x="20" y="245">near the transition</text>
  <text x="634" y="230">Z ≈ 0.22</text>
  <path class="w1" d="M150 341.5L151.8 341.4L153.6 341.4L155.4 341.4L157.2 341.3L159 341.3L160.7 341.3L162.5 341.2L164.3 341.2L166.1 341.1L167.9 341L169.7 341L171.4 340.9L173.2 340.8L175 340.6L176.8 340.5L178.6 340.3L180.4 340.1L182.2 339.8L183.9 339.5L185.7 339.1L187.5 338.6L189.3 337.9L191.1 337.2L192.9 336.3L194.6 335.3L196.4 334.1L198.2 332.8L200 331.5L201.8 330.1L203.6 328.7L205.4 327.3L207.1 325.9L208.9 324.6L210.7 323.4L212.5 322.3L214.3 321.2L216.1 320.2L217.9 319.3L219.6 318.4L221.4 317.7L223.2 316.9L225 316.3L226.8 315.7L228.6 315.1L230.3 314.6L232.1 314.2L233.9 313.8L235.7 313.4L237.5 313.1L239.3 312.8L241.1 312.6L242.8 312.4L244.6 312.2L246.4 312.1L248.2 312.1L250 312L251.8 312L253.6 312.1L255.3 312.1L257.1 312.2L258.9 312.3L260.7 312.5L262.5 312.7L264.3 312.9L266 313.1L267.8 313.4L269.6 313.7L271.4 314L273.2 314.3L275 314.7L276.8 315.1L278.5 315.5L280.3 316L282.1 316.4L283.9 316.7L285.7 317.1L287.5 317.5L289.3 318.1L291 319L292.8 320.1L294.6 321.2L296.4 322.1L298.2 322.5L300 322.2L301.7 321.1L303.5 319.6L305.3 318.5L307.1 319.1L308.9 322L310.7 326.5L312.5 330.8L314.2 333.8L316 335.8L317.8 337.2L319.6 338.1L321.4 338.7L323.2 339.2L324.9 339.5L326.7 339.8L328.5 340L330.3 340.2L332.1 340.4L333.9 340.5L335.7 340.6L337.4 340.7L339.2 340.7L341 340.8L342.8 340.9L344.6 340.9L346.4 340.9L348.2 341L349.9 341L351.7 341L353.5 341.1L355.3 341.1L357.1 341.1L358.9 341.1L360.6 341.1L362.4 341.2L364.2 341.2L366 341.2L367.8 341.2L369.6 341.2L371.4 341.2L373.1 341.3L374.9 341.3L376.7 341.4L378.5 341.6L380.3 341.8L382.1 341.8L383.9 341.8L385.6 341.5L387.4 341.8L389.2 341.8L391 341.6L392.8 341.5L394.6 341.4L396.3 341.3L398.1 341.3L399.9 341.2L401.7 341.2L403.5 341.2L405.3 341.2L407.1 341.2L408.8 341.1L410.6 341.1L412.4 341.1L414.2 341.1L416 341.1L417.8 341.1L419.6 341L421.3 341L423.1 341L424.9 340.9L426.7 340.9L428.5 340.8L430.3 340.8L432 340.7L433.8 340.6L435.6 340.5L437.4 340.4L439.2 340.3L441 340.1L442.8 339.9L444.5 339.6L446.3 339.3L448.1 338.9L449.9 338.3L451.7 337.5L453.5 336.3L455.3 334.5L457 331.8L458.8 327.8L460.6 323.2L462.4 319.7L464.2 318.5L466 319.2L467.7 320.7L469.5 322L471.3 322.5L473.1 322.3L474.9 321.5L476.7 320.4L478.5 319.3L480.2 318.3L482 317.7L483.8 317.2L485.6 316.8L487.4 316.5L489.2 316.1L490.9 315.7L492.7 315.2L494.5 314.8L496.3 314.4L498.1 314.1L499.9 313.8L501.7 313.5L503.4 313.2L505.2 313L507 312.7L508.8 312.5L510.6 312.4L512.4 312.2L514.2 312.1L515.9 312.1L517.7 312L519.5 312L521.3 312.1L523.1 312.1L524.9 312.2L526.6 312.3L528.4 312.5L530.2 312.7L532 313L533.8 313.3L535.6 313.7L537.4 314.1L539.1 314.5L540.9 315L542.7 315.5L544.5 316.1L546.3 316.8L548.1 317.5L549.9 318.2L551.6 319L553.4 319.9L555.2 320.9L557 322L558.8 323.1L560.6 324.3L562.3 325.6L564.1 326.9L565.9 328.3L567.7 329.7L569.5 331.1L571.3 332.5L573.1 333.8L574.8 335L576.6 336L578.4 337L580.2 337.7L582 338.4L583.8 338.9L585.6 339.4L587.3 339.7L589.1 340L590.9 340.2L592.7 340.4L594.5 340.6L596.3 340.7L598 340.8L599.8 340.9L601.6 341L603.4 341.1L605.2 341.1L607 341.2L608.8 341.3L610.5 341.3L612.3 341.3L614.1 341.4L615.9 341.4L617.7 341.4L619.5 341.5L619.5 342L150 342Z"/>
  <path class="axis" d="M150 342L620 342"/>
  <text class="th" x="20" y="308">U = 4 D</text>
  <text class="t2" x="20" y="327">Mott insulator</text>
  <path class="axis" d="M189.2 342L189.2 346"/>
  <text class="t2" x="189.2" y="360" text-anchor="middle">−3</text>
  <path class="axis" d="M254.4 342L254.4 346"/>
  <text class="t2" x="254.4" y="360" text-anchor="middle">−2</text>
  <path class="axis" d="M319.7 342L319.7 346"/>
  <text class="t2" x="319.7" y="360" text-anchor="middle">−1</text>
  <path class="axis" d="M385 342L385 346"/>
  <text class="t2" x="385" y="360" text-anchor="middle">0</text>
  <path class="axis" d="M450.3 342L450.3 346"/>
  <text class="t2" x="450.3" y="360" text-anchor="middle">1</text>
  <path class="axis" d="M515.6 342L515.6 346"/>
  <text class="t2" x="515.6" y="360" text-anchor="middle">2</text>
  <path class="axis" d="M580.8 342L580.8 346"/>
  <text class="t2" x="580.8" y="360" text-anchor="middle">3</text>
  <text class="t2" x="385" y="377" text-anchor="middle">energy / D, measured from the Fermi level</text>
  <path class="edge dash" d="M385 12L385 342"/>
  <text class="t2" x="469.9" y="218" text-anchor="middle">Hubbard band</text>
</svg>
<figcaption>Local spectra from DMFT on the Bethe lattice at half filling, solved with iterated perturbation theory (D is half the bare bandwidth). Spectral weight leaves the central peak for Hubbard bands near ±U/2 while the height at the Fermi level stays fixed; the peak’s shrinking width is Z. Beyond the critical U only the Hubbard bands remain.</figcaption>
</figure>

DMFT captures the Mott transition, including the coexistence of a quasiparticle
peak with Hubbard bands, which static mean-field theory cannot. Combined with DFT
(DFT+DMFT) it is the standard first-principles method for correlated d- and
f-electron materials; cluster and diagrammatic extensions (cellular DMFT, DCA,
dual fermions, $D\Gamma A$) restore momentum dependence needed for d-wave
superconductivity and pseudogap physics. Continuous-time quantum Monte Carlo is the
usual impurity solver.

### Slave-particle methods

Slave-particle representations enforce the no-double-occupancy constraint by
splitting the electron into auxiliary particles. In the $U \to \infty$ slave-boson
representation

$$c_{i\sigma}^\dagger = f_{i\sigma}^\dagger\, b_i, \qquad b_i^\dagger b_i + \sum_\sigma f_{i\sigma}^\dagger f_{i\sigma} = 1,$$

the holon $b$ carries charge and the spinon $f$ carries spin. The constraint is
imposed with a Lagrange multiplier, and fluctuations around mean-field theory
generate an emergent U(1) gauge field. Condensation $\langle b\rangle \neq 0$
gives a Fermi liquid with $Z \sim |\langle b\rangle|^2$; the uncondensed phase with
a spinon Fermi surface is a U(1) spin liquid. Kotliar-Ruckenstein slave bosons
(finite $U$), slave rotors, and the Schwinger-boson and Abrikosov-fermion
representations of spins follow the same logic and are the standard language for
parton constructions of fractionalized phases.

## Topological order and SPT phases

### Topological quantum field theory

Gapped phases with long-range entanglement are described at low energy by
topological field theories whose correlation functions do not depend on the
metric. Two families cover the common cases:

$$S_{\text{CS}} = \frac{k}{4\pi}\int d^3x\;\epsilon^{\mu\nu\lambda}a_\mu\partial_\nu a_\lambda, \qquad
S_{\text{BF}} = \frac{k}{2\pi}\int d^3x\;\epsilon^{\mu\nu\lambda}b_\mu\partial_\nu a_\lambda .$$

Level-$k$ Chern-Simons theory describes chiral states such as the Laughlin fluid;
level-$k$ BF theory describes the time-reversal-symmetric $\mathbb{Z}_k$ gauge
theory, with $k = 2$ the toric code and the $\mathbb{Z}_2$ spin liquid. BF theory
is the special case of the K-matrix theory with
$K = \begin{pmatrix}0 & k\\ k & 0\end{pmatrix}$.

### Universal data of topological order

A topologically ordered phase is characterized by its anyons $a$, their quantum
dimensions $d_a$, fusion rules $a \times b = \sum_c N^c_{ab}\,c$, and topological
spins $\theta_a = e^{2\pi i h_a}$. From these:

**Ground-state degeneracy.** On a torus it equals the number of anyon types; on a
genus-$g$ surface it is $\lvert\det K\rvert^g$ for abelian states.

**Modular matrices.** The $S$ matrix encodes mutual braiding and the $T$ matrix
the self-statistics:

$$S_{ab} = \frac{1}{\mathcal{D}}\sum_c N^c_{\bar a b}\,\frac{\theta_c}{\theta_a\theta_b}\,d_c, \qquad
T_{ab} = \delta_{ab}\,\theta_a\,e^{-2\pi i c_-/24}, \qquad
\mathcal{D} = \sqrt{\textstyle\sum_a d_a^2},$$

where $c_-$ is the chiral central charge. The fusion rules follow from $S$ by the
Verlinde formula $N^c_{ab} = \sum_x S_{ax}S_{bx}S^\ast_{cx}/S_{0x}$.

**Topological entanglement entropy.** For a region with smooth boundary of length
$L$,

$$S_A = \alpha L - \gamma, \qquad \gamma = \ln\mathcal{D},$$

so $\gamma = \ln 2$ for the toric code and $\gamma = \ln\sqrt{m}$ for the
$\nu = 1/m$ Laughlin state. The constant $\gamma$ is isolated numerically by the
Kitaev-Preskill or Levin-Wen constructions and is the standard diagnostic for spin
liquids in DMRG studies.

### Symmetry-protected topological phases

A symmetry-protected topological (SPT) phase has no intrinsic topological order
(unique ground state, no anyons) but cannot be connected to a product state
without breaking a symmetry $G$ or closing the gap. Bosonic SPT phases in $d$
spatial dimensions are classified, for most groups, by the group cohomology
$H^{d+1}(G, U(1))$ (Chen, Gu, Liu, Wen), with beyond-cohomology phases in
$d \ge 3$; fermionic and crystalline SPTs are classified by generalized
cohomology or cobordism.

In one dimension the classification can be seen directly in matrix product states

$$|\psi\rangle = \sum_{s_1\ldots s_N}\text{Tr}\left[A^{s_1}\cdots A^{s_N}\right]|s_1\ldots s_N\rangle .$$

An on-site symmetry acts on the physical index as a gauge transformation on the
virtual (bond) index,

$$\sum_{s'}u(g)_{ss'}A^{s'} = e^{i\theta_g}\,V_g^\dagger A^s V_g,$$

and the $V_g$ may form a **projective representation** of $G$. The classes of
projective representations are $H^2(G, U(1))$. The spin-1 Haldane chain is the
standard example: $V_g$ is a spin-1/2 representation of SO(3), so a chain with open
ends carries two free spin-1/2 edge states.

## Quantum phase transitions and scaling

A **quantum phase transition (QPT)** is a transition between distinct ground states
of a many-body system, driven not by temperature but by a non-thermal coupling $g$
(pressure, magnetic field, doping, chemical potential) at $T = 0$. At the critical
coupling $g_c$ the ground-state energy is non-analytic and a characteristic
energy scale, the gap $\Delta$, vanishes. Although the transition sits at $T=0$,
the quantum critical point (QCP) controls a wedge-shaped region of the finite-$T$
phase diagram, the **quantum critical fan**, where the only relevant scale is
temperature itself. This is why a $T=0$ singularity leaves fingerprints
($T$-linear resistivity, anomalous specific heat, $\omega/T$ scaling) at
experimentally accessible temperatures.

<figure class="fig fig--small">
<svg viewBox="0 0 720 350" role="img" aria-label="Phase diagram near a quantum critical point, temperature against tuning parameter">
  <path class="axis" d="M50 290L680 290"/>
  <path class="axis" d="M50 24L50 290"/>
  <text class="t2" x="365" y="330" text-anchor="middle">tuning parameter g (pressure, field, doping)</text>
  <text class="ti" x="26" y="38">T</text>
  <path class="w3" d="M109.8 24.3L113.8 27.1L117.8 29.9L121.8 32.8L125.8 35.6L129.7 38.4L133.7 41.3L137.7 44.2L141.7 47.1L145.7 50L149.7 52.9L153.7 55.9L157.7 58.9L161.6 61.8L165.6 64.8L169.6 67.9L173.6 70.9L177.6 74L181.6 77.1L185.6 80.2L189.6 83.3L193.5 86.5L197.5 89.7L201.5 92.9L205.5 96.1L209.5 99.4L213.5 102.7L217.5 106L221.5 109.3L225.4 112.7L229.4 116.1L233.4 119.6L237.4 123L241.4 126.6L245.4 130.1L249.4 133.7L253.4 137.3L257.3 141L261.3 144.7L265.3 148.5L269.3 152.3L273.3 156.2L277.3 160.1L281.3 164.1L285.3 168.1L289.2 172.3L293.2 176.4L297.2 180.7L301.2 185.1L305.2 189.5L309.2 194L313.2 198.7L317.2 203.5L321.1 208.4L325.1 213.4L329.1 218.6L333.1 224L337.1 229.7L341.1 235.6L345.1 241.9L349.1 248.5L353 255.8L357 263.9L361 273.6L365 290L365 290L369 273.6L373 263.9L377 255.8L380.9 248.5L384.9 241.9L388.9 235.6L392.9 229.7L396.9 224L400.9 218.6L404.9 213.4L408.9 208.4L412.8 203.5L416.8 198.7L420.8 194L424.8 189.5L428.8 185.1L432.8 180.7L436.8 176.4L440.8 172.3L444.7 168.1L448.7 164.1L452.7 160.1L456.7 156.2L460.7 152.3L464.7 148.5L468.7 144.7L472.7 141L476.6 137.3L480.6 133.7L484.6 130.1L488.6 126.6L492.6 123L496.6 119.6L500.6 116.1L504.6 112.7L508.5 109.3L512.5 106L516.5 102.7L520.5 99.4L524.5 96.1L528.5 92.9L532.5 89.7L536.5 86.5L540.4 83.3L544.4 80.2L548.4 77.1L552.4 74L556.4 70.9L560.4 67.9L564.4 64.8L568.4 61.8L572.3 58.9L576.3 55.9L580.3 52.9L584.3 50L588.3 47.1L592.3 44.2L596.3 41.3L600.3 38.4L604.2 35.6L608.2 32.8L612.2 29.9L616.2 27.1L620.2 24.3Z"/>
  <path class="w1" d="M365 290L361 281.2L357 276L353 271.6L349.1 267.7L345.1 264L341.1 260.7L337.1 257.5L333.1 254.4L329.1 251.5L325.1 248.7L321.1 246L317.2 243.3L313.2 240.8L309.2 238.3L305.2 235.8L301.2 233.4L297.2 231.1L293.2 228.8L289.2 226.5L285.3 224.3L281.3 222.1L277.3 220L273.3 217.9L269.3 215.8L265.3 213.7L261.3 211.7L257.3 209.7L253.4 207.7L249.4 205.7L245.4 203.8L241.4 201.9L237.4 200L233.4 198.1L229.4 196.3L225.4 194.4L221.5 192.6L217.5 190.8L213.5 189L209.5 187.2L205.5 185.5L201.5 183.7L197.5 182L193.5 180.3L189.6 178.6L185.6 176.9L181.6 175.2L177.6 173.5L173.6 171.9L169.6 170.2L165.6 168.6L161.6 167L157.7 165.4L153.7 163.8L149.7 162.2L145.7 160.6L141.7 159L137.7 157.5L133.7 155.9L129.7 154.4L125.8 152.8L121.8 151.3L117.8 149.8L113.8 148.3L109.8 146.8L105.8 145.3L101.8 143.8L97.8 142.3L93.9 140.8L89.9 139.4L85.9 137.9L81.9 136.5L77.9 135L73.9 133.6L69.9 132.1L65.9 130.7L62 129.3L58 127.9L54 126.5L50 125.1L50 290Z"/>
  <path class="s1" d="M365 290L361 281.2L357 276L353 271.6L349.1 267.7L345.1 264L341.1 260.7L337.1 257.5L333.1 254.4L329.1 251.5L325.1 248.7L321.1 246L317.2 243.3L313.2 240.8L309.2 238.3L305.2 235.8L301.2 233.4L297.2 231.1L293.2 228.8L289.2 226.5L285.3 224.3L281.3 222.1L277.3 220L273.3 217.9L269.3 215.8L265.3 213.7L261.3 211.7L257.3 209.7L253.4 207.7L249.4 205.7L245.4 203.8L241.4 201.9L237.4 200L233.4 198.1L229.4 196.3L225.4 194.4L221.5 192.6L217.5 190.8L213.5 189L209.5 187.2L205.5 185.5L201.5 183.7L197.5 182L193.5 180.3L189.6 178.6L185.6 176.9L181.6 175.2L177.6 173.5L173.6 171.9L169.6 170.2L165.6 168.6L161.6 167L157.7 165.4L153.7 163.8L149.7 162.2L145.7 160.6L141.7 159L137.7 157.5L133.7 155.9L129.7 154.4L125.8 152.8L121.8 151.3L117.8 149.8L113.8 148.3L109.8 146.8L105.8 145.3L101.8 143.8L97.8 142.3L93.9 140.8L89.9 139.4L85.9 137.9L81.9 136.5L77.9 135L73.9 133.6L69.9 132.1L65.9 130.7L62 129.3L58 127.9L54 126.5L50 125.1"/>
  <path class="edge dash" d="M109.8 24.3L113.8 27.1L117.8 29.9L121.8 32.8L125.8 35.6L129.7 38.4L133.7 41.3L137.7 44.2L141.7 47.1L145.7 50L149.7 52.9L153.7 55.9L157.7 58.9L161.6 61.8L165.6 64.8L169.6 67.9L173.6 70.9L177.6 74L181.6 77.1L185.6 80.2L189.6 83.3L193.5 86.5L197.5 89.7L201.5 92.9L205.5 96.1L209.5 99.4L213.5 102.7L217.5 106L221.5 109.3L225.4 112.7L229.4 116.1L233.4 119.6L237.4 123L241.4 126.6L245.4 130.1L249.4 133.7L253.4 137.3L257.3 141L261.3 144.7L265.3 148.5L269.3 152.3L273.3 156.2L277.3 160.1L281.3 164.1L285.3 168.1L289.2 172.3L293.2 176.4L297.2 180.7L301.2 185.1L305.2 189.5L309.2 194L313.2 198.7L317.2 203.5L321.1 208.4L325.1 213.4L329.1 218.6L333.1 224L337.1 229.7L341.1 235.6L345.1 241.9L349.1 248.5L353 255.8L357 263.9L361 273.6L365 290L365 290"/>
  <path class="edge dash" d="M365 290L369 273.6L373 263.9L377 255.8L380.9 248.5L384.9 241.9L388.9 235.6L392.9 229.7L396.9 224L400.9 218.6L404.9 213.4L408.9 208.4L412.8 203.5L416.8 198.7L420.8 194L424.8 189.5L428.8 185.1L432.8 180.7L436.8 176.4L440.8 172.3L444.7 168.1L448.7 164.1L452.7 160.1L456.7 156.2L460.7 152.3L464.7 148.5L468.7 144.7L472.7 141L476.6 137.3L480.6 133.7L484.6 130.1L488.6 126.6L492.6 123L496.6 119.6L500.6 116.1L504.6 112.7L508.5 109.3L512.5 106L516.5 102.7L520.5 99.4L524.5 96.1L528.5 92.9L532.5 89.7L536.5 86.5L540.4 83.3L544.4 80.2L548.4 77.1L552.4 74L556.4 70.9L560.4 67.9L564.4 64.8L568.4 61.8L572.3 58.9L576.3 55.9L580.3 52.9L584.3 50L588.3 47.1L592.3 44.2L596.3 41.3L600.3 38.4L604.2 35.6L608.2 32.8L612.2 29.9L616.2 27.1L620.2 24.3"/>
  <circle class="fa" cx="365" cy="290" r="6"/>
  <text x="365" y="310" text-anchor="middle">g<tspan class="t2" dy="4">c</tspan></text>
  <text class="th" x="365" y="98.5" text-anchor="middle">quantum critical</text>
  <text class="t2" x="365" y="117.5" text-anchor="middle">temperature is the only scale</text>
  <text class="th" x="150.8" y="242.1" text-anchor="middle">ordered</text>
  <text class="th" x="579.2" y="242.1" text-anchor="middle">quantum disordered</text>
  <text class="t2" x="579.2" y="261.1" text-anchor="middle">gap Δ ~ |g − g<tspan dy="3">c</tspan><tspan dy="-3">|</tspan><tspan dy="-5">νz</tspan></text>
  <text x="62.6" y="113.1" text-anchor="start">T<tspan class="t2" dy="4">c</tspan><tspan dy="-4">(g)</tspan></text>
</svg>
<figcaption>The zero-temperature critical point governs a fan that widens with temperature. The solid line is a true phase transition; the dashed lines, T ~ |g − g<sub>c</sub>|<sup>νz</sup> with νz = 0.67 here, are crossovers. Inside the fan the thermal length is shorter than the correlation length, so the system cannot tell which side it is on.</figcaption>
</figure>

### Diverging length and time

Approaching $g_c$ a correlation length and a correlation time both diverge:

$$\xi \sim |g - g_c|^{-\nu}, \qquad \xi_\tau \sim \xi^{z} \sim |g - g_c|^{-\nu z}.$$

The exponent $\nu$ is the correlation-length exponent, as in a classical
transition, but space and time scale differently, as encoded in the **dynamic
critical exponent** $z$. Equivalently the characteristic energy softens as

$$\Delta \sim |g - g_c|^{\nu z}, \qquad \omega \sim k^{z}.$$

For a Lorentz-invariant critical theory $z = 1$; for a metallic QCP with overdamped
order-parameter dynamics one typically finds $z = 2$ (antiferromagnet) or $z = 3$
(ferromagnet), reflecting Landau damping by the particle-hole continuum.

### Quantum-to-classical mapping

The path integral of a $d$-dimensional quantum system is a statistical-mechanics
problem in $d + z$ effective dimensions: imaginary time $\tau \in [0, \hbar\beta)$
acts as $z$ extra spatial directions. A $T=0$ quantum transition in $d$
dimensions therefore maps onto a classical transition in

$$d_{\text{eff}} = d + z$$

dimensions, provided the resulting classical weights are positive (Berry phases
and fermion signs can spoil the mapping). The transverse-field Ising chain maps
onto the 2D classical Ising model with $z=1$. Finite temperature acts as a finite
size $L_\tau = \hbar\beta$ in the imaginary-time direction, so

$$\xi_\tau \lesssim \hbar\beta \;\Longrightarrow\; T \gtrsim \frac{\hbar}{\xi_\tau}
\sim |g - g_c|^{\nu z},$$

and the curves $T \sim |g - g_c|^{\nu z}$ trace the edges of the quantum critical
fan.

### Scaling hypothesis and exponents

Near the QCP the singular part of the free-energy density obeys a scaling form.
With reduced coupling $t = (g - g_c)/g_c$ and a symmetry-breaking field $h$,

$$f_s(t, h, T) = b^{-(d+z)}\, f_s\!\left(b^{1/\nu}\,t,\; b^{y_h}\,h,\; b^{z}\,T\right)$$

for an arbitrary rescaling factor $b$. Choosing $b = |t|^{-\nu}$ gives the order
parameter, gap, and correlation functions; choosing $b = T^{-1/z}$ collapses
finite-temperature data. The critical exponents are:

| Exponent | Definition | Meaning |
|----------|-----------|---------|
| $\nu$ | $\xi \sim \lvert t\rvert^{-\nu}$ | correlation length |
| $z$ | $\xi_\tau \sim \xi^{z}$ | dynamic scaling |
| $\alpha$ | $f_s \sim \lvert t\rvert^{2-\alpha}$ | ground-state energy / specific heat |
| $\beta$ | $m \sim \lvert t\rvert^{\beta}$ | order parameter |
| $\gamma$ | $\chi \sim \lvert t\rvert^{-\gamma}$ | susceptibility |
| $\eta$ | $G(k) \sim k^{-2+\eta}$ at $g_c$ | anomalous dimension |
| $\delta$ | $m \sim h^{1/\delta}$ at $g_c$ | critical isotherm |

Given $z$, only two static exponents are independent; the rest follow from
hyperscaling, which for a QPT uses the effective dimension $d + z$:

$$2 - \alpha = \nu(d + z), \qquad \gamma = \nu(2 - \eta), \qquad
\beta = \tfrac{1}{2}\nu(d + z - 2 + \eta).$$

**Finite-size and finite-temperature scaling.** On a system of linear size $L$ the
order parameter obeys

$$M(t, h, L) = L^{-\beta/\nu}\, \mathcal{M}\!\left(t\,L^{1/\nu},\; h\,L^{y_h},\; L^z/L_\tau\right),$$

which is the practical route to extracting exponents from quantum Monte Carlo:
data from different $L$ collapse onto one curve when the exponents are right.

### Renormalization group and universality

The exponents follow from the RG flow near the QCP. Linearizing the RG
transformation about the fixed point, the eigenvalues $b^{y_i}$ of the relevant
couplings fix $\nu = 1/y_t$ and $y_h$. The **upper critical dimension** for
$\phi^4$-type theories is $d + z = 4$: above it ($d + z > 4$) the Gaussian fixed
point and mean-field exponents apply, at it there are logarithmic corrections, and
below it fluctuations produce non-trivial Wilson-Fisher exponents. For a 2D
insulating antiferromagnet ($d=2$, $z=1$), $d + z = 3 < 4$, and the Néel-paramagnet
transition is in the 3D classical O(3) universality class.

**Universality** is the payoff: $\nu$, $z$, and $\eta$ depend only on the
dimension, the order-parameter symmetry, and the range of interactions, not on
microscopic details.

| Quantum critical point | Critical theory | $z$ | Notes |
|---|---|---|---|
| Transverse-field Ising chain, $H = -J\sum\sigma^z_i\sigma^z_{i+1} - h\sum\sigma^x_i$ | 2D Ising | 1 | Exact by Jordan-Wigner; $h_c = J$, $\nu = 1$, $\eta = 1/4$ |
| Bose-Hubbard, superfluid-Mott at the lobe tip | $(d+1)$D XY | 1 | Particle-hole symmetric; realized in optical lattices |
| Bose-Hubbard, generic (density-driven) transition | dilute Bose gas | 2 | $\nu = 1/2$; mean-field for $d \ge 2$ (logarithms at $d = 2$) |
| Coupled-dimer antiferromagnet (TlCuCl₃ under pressure) | 3D O(3) | 1 | Amplitude (Higgs) mode seen by neutrons |
| Heavy-fermion AFM QCP (CeCu₆₋ₓAuₓ, YbRh₂Si₂) | Hertz-Millis SDW, or Kondo breakdown | 2 (SDW) | Kondo-breakdown ("local") criticality gives $\omega/T$ scaling and a Fermi-surface jump |

### Beyond Landau: deconfined quantum criticality

The Landau-Ginzburg-Wilson paradigm assumes a single order parameter, which makes
a direct continuous transition between two phases with unrelated broken symmetries
non-generic. The **Néel-VBS transition** of a 2D spin-1/2 antiferromagnet is the
proposed exception (Senthil, Vishwanath, Balents, Sachdev, Fisher, 2004): both
orders emerge from fractionalized **spinons** $z_\alpha$ (a $CP^{1}$ field) coupled
to an emergent U(1) gauge field $a_\mu$,

$$S = \int d^2x \, d\tau \left[|(\partial_\mu - i a_\mu)z|^2 + s\,|z|^2
+ u\,(|z|^2)^2 + \frac{1}{2e^2}\,(\epsilon_{\mu\nu\lambda}\partial_\nu a_\lambda)^2\right].$$

Spinons are confined on both sides (into magnons in the Néel phase, into valence
bonds in the VBS phase) and deconfined only at the critical point, where monopoles
of the gauge field, which carry the VBS order, become irrelevant. Large-scale
numerics on the J-Q model and related systems find drifting finite-size exponents
and conflicting estimates. Fuzzy-sphere, entanglement-entropy and spectral studies since 2023
mostly favour a weakly first-order or "pseudo-critical" transition for spin-1/2, controlled by
nearby complex fixed points. Whether a true critical point appears for larger symmetry groups
is still argued both ways as of 2026.

## Effective field theory in condensed matter

The renormalization group reframes condensed-matter problems as **effective field
theories (EFTs)**: rather than tracking every electron, one writes the most general
local action consistent with the symmetries for the relevant low-energy degrees of
freedom (an order parameter, a Goldstone mode, a gauge field, a Dirac cone), then
organizes the terms by their importance under coarse-graining. Ginzburg-Landau
theory is the prototype.

### Symmetries fix the action

One identifies the slow fields and the exact and emergent symmetries (translations,
rotations, time reversal, particle-hole, a global U(1) or O(N), gauge invariance)
and writes every local term compatible with them. Symmetry decides which terms may
appear; the RG decides which ones matter. Two consequences are immediate:

- **Goldstone modes.** A spontaneously broken continuous symmetry guarantees gapless modes whose action is fixed by the symmetry, for example the superfluid phase mode, $\mathcal{L} = \frac{\rho_s}{2}(\nabla\theta)^2 + \frac{\kappa}{2}(\partial_\tau\theta)^2$. Nonrelativistic systems can have fewer Goldstone modes than broken generators with quadratic dispersion (ferromagnetic magnons), as classified by Watanabe and Murayama.
- **Forbidden couplings.** Time reversal and parity forbid a Chern-Simons term; particle-hole symmetry constrains the BdG Hamiltonian; lattice symmetries protect band touchings (Dirac and Weyl points) against gapping.

### Scaling dimensions and relevance

Under a coarse-graining step $x \to b\,x$, $\tau \to b^{z}\tau$ each field $\phi$
acquires a **scaling dimension** $\Delta_\phi$, fixed by demanding that the
Gaussian part of the action be scale invariant. For a relativistic scalar in
$D = d + z$ effective dimensions,

$$\Delta_\phi = \frac{D - 2}{2}.$$

A coupling $g_n$ multiplying an operator $\mathcal{O}_n$ of dimension $\Delta_n$
has dimension $D - \Delta_n$ and flows as

$$g_n(b) = b^{D - \Delta_n}\, g_n .$$

Since $\Delta(\phi^{2k}) = k(D-2)$ at the Gaussian fixed point, this classifies
every term:

| Class | Condition | Behaviour under RG | Example at the Gaussian fixed point |
|---|-----------|-------------------|---------|
| Relevant | $\Delta_n < D$ | grows; drives the system off the fixed point | mass term $s\lvert\phi\rvert^2$ (always) |
| Marginal | $\Delta_n = D$ | logarithmic; decided at higher order | $\lvert\phi\rvert^4$ at $D=4$; $\lvert\phi\rvert^6$ at $D=3$ |
| Irrelevant | $\Delta_n > D$ | decays; drops out at low energy | $\lvert\phi\rvert^4$ for $D>4$; $\lvert\phi\rvert^6$ for $D>3$; higher gradients |

The few relevant and marginal couplings constitute the universal data; the
infinite tower of irrelevant operators only supplies corrections to scaling. This
is why universality holds.

### RG flow and fixed points

Adding loop corrections to the linear scaling gives **beta functions**
$\beta_n = dg_n/d\ell$ with $\ell = \ln b$. Their zeros are fixed points, where the
theory is scale invariant. For the O(N) model with interaction
$\frac{u}{4}(\phi_a\phi_a)^2$, in $D = 4 - \epsilon$,

$$\beta_u = \frac{du}{d\ell} = \epsilon\, u - \frac{N+8}{8\pi^2}\, u^2 + O(u^3),$$

with the Gaussian fixed point $u = 0$ (stable for $\epsilon < 0$) and the
infrared-stable **Wilson-Fisher fixed point** $u^{\ast} = 8\pi^2\epsilon/(N+8)$ for
$\epsilon > 0$. (High-energy texts flow toward short distances, which reverses the sign of $\beta_u$.)

<figure class="fig">
<svg viewBox="0 0 720 420" role="img" aria-label="Renormalization group flow in the plane of mass and interaction showing the Gaussian and Wilson-Fisher fixed points">
  <path class="grid" d="M70 354L670 354"/>
  <text class="t2" x="62" y="358.5" text-anchor="end">0</text>
  <path class="grid" d="M70 267.5L670 267.5"/>
  <text class="t2" x="62" y="272" text-anchor="end">0.05</text>
  <path class="grid" d="M70 181L670 181"/>
  <text class="t2" x="62" y="185.5" text-anchor="end">0.10</text>
  <path class="grid" d="M70 94.5L670 94.5"/>
  <text class="t2" x="62" y="99" text-anchor="end">0.15</text>
  <path class="grid" d="M135.2 34L135.2 354"/>
  <text class="t2" x="135.2" y="373" text-anchor="middle">−0.4</text>
  <path class="grid" d="M265.7 34L265.7 354"/>
  <text class="t2" x="265.7" y="373" text-anchor="middle">−0.2</text>
  <path class="grid" d="M396.1 34L396.1 354"/>
  <text class="t2" x="396.1" y="373" text-anchor="middle">0</text>
  <path class="grid" d="M526.5 34L526.5 354"/>
  <text class="t2" x="526.5" y="373" text-anchor="middle">0.2</text>
  <path class="grid" d="M657 34L657 354"/>
  <text class="t2" x="657" y="373" text-anchor="middle">0.4</text>
  <path class="axis" d="M70 354L670 354"/>
  <path class="axis" d="M70 34L70 354"/>
  <text class="t2" x="370" y="395" text-anchor="middle">mass parameter r</text>
  <text class="t2" x="26" y="22">coupling u / 8π²</text>
  <path class="s2" d="M207 34L216.9 57.4L227 80.4L237.3 103.2L247.9 125.9L258.9 148.4L265.6 161.6"/>
  <path class="s2" d="M225.8 77.7L226.3 78.9"/>
  <path class="f2" d="M229.5 85.9L221.3 78.6L229.5 74.9Z"/>
  <path class="s2" d="M394.6 352.7L377.1 334.8L361 315.7L345.8 295.7L331.4 275.2L317.7 254.2L304.7 232.9L292.1 211.3L280.1 189.3L268.4 167.2L265.7 162"/>
  <path class="s2" d="M327.7 269.8L327 268.7"/>
  <path class="f2" d="M322.8 262.2L332.1 268.2L324.5 273.1Z"/>
  <path class="s1" d="M383 347.1L358.9 340.4L334.2 335.8L309.3 332.2L284.2 329.1L259.1 326.4L233.8 324.1L208.8 321.9L183.6 319.9L158.2 318.1L132.5 316.4L107 314.8L81.2 313.3L70.9 312.7"/>
  <path class="s1" d="M251.5 325.7L250.2 325.6"/>
  <path class="f1" d="M242.6 324.9L253 321.3L252.1 330.2Z"/>
  <path class="s1" d="M187.4 42.6L192.2 67.4L193.1 82.9L191.7 93.7L188.8 101.9L184.3 108.7L177.9 114.9L168.3 120.8L153 126.8L128.5 132.6L103.5 136.4L78.4 139.1L70 139.9"/>
  <path class="s1" d="M179 114.9L177.9 115.5"/>
  <path class="f1" d="M171.2 119.3L177.7 110.5L182.1 118.3Z"/>
  <path class="s1" d="M265.7 42.6L278.6 56.8L291.6 68.8L305.5 79.3L320.8 88.7L338.4 97.2L359.7 105.2L384 112.1L408.9 117.5L433.9 121.7L459.2 125.1L484.2 127.9L509.1 130.2L534.6 132.2L560.3 133.9L585.9 135.4L611.2 136.7L637.1 137.8L663.4 138.9L668.8 139.1"/>
  <path class="s1" d="M427 120.7L428.3 120.9"/>
  <path class="f1" d="M435.9 122L425.3 125L426.6 116.1Z"/>
  <path class="s1" d="M225.2 42.6L237.7 64.5L251.9 85.3L267.7 102.8L283.5 115L302.3 124.6L326.3 132.2L351 137.2L376.1 140.5L401 143L426 144.8L451 146.3L476.5 147.5L502 148.4L527.6 149.3L552.9 150L578.4 150.6L603.7 151.1L629.8 151.6L655.2 152L669.9 152.2"/>
  <path class="s1" d="M395.1 142.5L396.4 142.6"/>
  <path class="f1" d="M404 143.2L393.7 146.9L394.4 137.9Z"/>
  <path class="s1" d="M236.3 42.6L250.5 63.6L265.3 81.4L279.8 94.8L295.4 105.5L313.7 114.7L337.6 122.8L362.2 128.6L387 132.7L411.8 135.8L436.8 138.2L461.8 140.1L486.9 141.7L512.2 143L537.2 144.1L562.6 145.1L588 146L613.1 146.7L638.8 147.4L664.9 148L669 148.1"/>
  <path class="s1" d="M405 135.1L406.3 135.2"/>
  <path class="f1" d="M414 136L403.5 139.4L404.5 130.5Z"/>
  <path class="s1" d="M363.5 42.6L377.1 50.7L391.9 58.4L408.7 66L427.1 73.1L449 80.2L473.3 86.8L497.8 92.4L523.2 97.2L548.5 101.4L573.4 104.9L598.8 108L624.7 110.8L650.9 113.3L668.8 114.9"/>
  <path class="s1" d="M489 90.5L490.2 90.8"/>
  <path class="f1" d="M497.8 92.4L487 94.7L488.9 85.9Z"/>
  <path class="s1" d="M474.3 42.6L491.5 49.3L510.3 55.8L532.1 62.4L557.4 69.1L581.8 74.6L606.3 79.5L632.3 84L658.3 88L669.7 89.7"/>
  <path class="s1" d="M553.2 68.1L554.4 68.4"/>
  <path class="f1" d="M561.9 70.2L551.1 72.2L553.2 63.5Z"/>
  <path class="s1" d="M330.9 302.1L308.5 290.7L285.2 281.3L261.3 273.6L236.9 267L212 261.5L187.3 256.8L162.2 252.7L137 249L111.6 245.8L86 242.9L70.8 241.3"/>
  <path class="s1" d="M225 264.2L223.7 263.9"/>
  <path class="f1" d="M216.2 262.4L226.9 260L225.1 268.8Z"/>
  <path class="s1" d="M428.7 319.4L453.2 313.6L478.1 309L502.9 305.3L527.9 302L553.4 299.1L578.9 296.5L604.3 294.1L629.6 291.9L655.3 289.9L669.2 288.9"/>
  <path class="s1" d="M528.6 301.9L529.9 301.8"/>
  <path class="f1" d="M537.5 300.9L528 306.5L527 297.6Z"/>
  <path class="s1" d="M265.7 161.8L290.8 161.8L315.9 161.8L341.1 161.8L366.1 161.8L391.3 161.8L416.6 161.8L441.6 161.8L466.6 161.8L492.3 161.8L517.8 161.8L543.4 161.8L568.5 161.8L593.7 161.8L619.9 161.8L645.6 161.8L669.1 161.8"/>
  <path class="s1" d="M459.7 161.8L461 161.8"/>
  <path class="f1" d="M468.7 161.8L458.6 166.3L458.6 157.3Z"/>
  <path class="s1" d="M265.6 161.8L240.5 161.8L215.4 161.8L190.2 161.8L165.2 161.8L140 161.8L114.8 161.8L89.7 161.8L70.6 161.8"/>
  <path class="s1" d="M176.5 161.8L175.2 161.8"/>
  <path class="f1" d="M167.5 161.8L177.5 157.3L177.5 166.3Z"/>
  <path class="s1" d="M396.1 354L670 354"/>
  <path class="s1" d="M396.1 354L70 354"/>
  <circle class="fa" cx="396.1" cy="354" r="6"/>
  <circle class="fa" cx="265.7" cy="161.8" r="6"/>
  <rect class="box" x="273.7" y="134.8" width="103.6" height="20" rx="4"/>
  <text class="th" x="279.7" y="149.8" text-anchor="start">Wilson-Fisher</text>
  <rect class="box" x="402.1" y="329" width="67.6" height="20" rx="4"/>
  <text class="th" x="408.1" y="344" text-anchor="start">Gaussian</text>
  <text x="663.5" y="56.5" text-anchor="end">disordered</text>
  <text x="76.5" y="56.5">ordered</text>
</svg>
<figcaption>One-loop flow for a single-component φ⁴ theory in 4 − ε dimensions, evaluated at ε = 1. Arrows point toward longer length scales. A system tuned to criticality starts on the line joining the two fixed points (or its continuation above) and is carried into the Wilson-Fisher point whatever its starting coupling, which is universality in one picture. Any other start runs away to the ordered or the disordered side.</figcaption>
</figure>

Linearizing about $u^\ast$ gives, to first order in $\epsilon$,

$$\nu = \frac{1}{2} + \frac{N+2}{4(N+8)}\,\epsilon, \qquad \eta = \frac{N+2}{2(N+8)^2}\,\epsilon^2,$$

connecting back to the [scaling exponents above](#scaling-hypothesis-and-exponents).
Modern precision values for the 3D Ising and O(N) classes come from the conformal
bootstrap and Monte Carlo rather than the $\epsilon$ expansion.

Emergent infrared symmetries are common: a lattice model with only discrete
rotation symmetry can flow to a Lorentz- and conformally invariant fixed point, and
gauge fields ($CP^1$, Chern-Simons, $\mathbb{Z}_2$) routinely emerge as the
low-energy description of fractionalized phases even though the microscopic
Hamiltonian has no gauge structure.

## Computational methods

No single numerical method covers condensed matter; each trades system size,
accuracy, dimensionality, and the fermion sign problem differently.

| Method | Computes | Strengths | Main limitation | Representative codes |
|---|---|---|---|---|
| DFT (LDA, GGA, meta-GGA, hybrids) | Ground-state density, band structures, forces | Scales to hundreds of atoms; routine for real materials | Approximate exchange-correlation; poor for strong correlation and band gaps (LDA/GGA) | VASP, Quantum ESPRESSO, ABINIT |
| GW and Bethe-Salpeter | Quasiparticle bands, optical spectra | Corrects DFT gaps | Cost; weakly correlated systems | BerkeleyGW, Yambo |
| DFT+DMFT | Local correlation, Mott physics, spectral functions | Handles d- and f-electron materials | Local self-energy; impurity-solver cost | TRIQS, w2dynamics |
| Exact diagonalization | All low-lying states of small clusters | Exact; any Hamiltonian | Exponential cost; roughly 40-50 spins-1/2 with symmetries | QuSpin, custom Lanczos |
| Quantum Monte Carlo (VMC, DMC, AFQMC, DQMC, SSE) | Ground-state and thermal properties | Unbiased for sign-free models; large sizes | Fermion/frustration sign problem (NP-hard in general) | QMCPACK, ALF |
| DMRG / MPS | 1D and quasi-1D ground states, dynamics | Near-exact in 1D; entanglement diagnostics | Cost grows exponentially with cylinder width | ITensor, TeNPy |
| PEPS and other 2D tensor networks | 2D ground states, including frustrated fermions | No sign problem; thermodynamic limit (iPEPS) | High cost in bond dimension; contraction is approximate | TeNPy, quimb, custom |
| Neural-network quantum states | Variational ground states and dynamics | Flexible ansatz; competitive on frustrated 2D models | Optimization is hard; limited error control | NetKet |

### Density functional theory

DFT replaces the interacting problem by non-interacting Kohn-Sham electrons moving
in an effective potential that reproduces the true ground-state density:

$$\left[-\frac{\hbar^2\nabla^2}{2m} + v_{\text{ext}}(\mathbf{r}) + v_{H}[n](\mathbf{r}) + v_{xc}[n](\mathbf{r})\right]\phi_i(\mathbf{r}) = \epsilon_i\,\phi_i(\mathbf{r}), \qquad n(\mathbf{r}) = \sum_{i\,\in\,\text{occ}}|\phi_i(\mathbf{r})|^2 .$$

All the many-body physics is in the exchange-correlation functional, arranged on
"Jacob's ladder": LDA uses $n$ only; GGA (PBE) adds $\nabla n$; meta-GGA (SCAN,
r²SCAN) adds the kinetic-energy density; hybrids (PBE0, HSE06) mix in a
fraction of exact exchange and substantially improve band gaps. DFT+U adds a
Hubbard correction on localized orbitals. Kohn-Sham eigenvalues are not formally
quasiparticle energies, which is why band gaps from LDA/GGA are typically too small.

### Quantum Monte Carlo

Variational Monte Carlo evaluates $E[\Psi_T] = \langle\Psi_T|H|\Psi_T\rangle/\langle\Psi_T|\Psi_T\rangle$
by sampling $|\Psi_T|^2$. Projector methods filter the ground state out of a trial
state,

$$|\Psi_0\rangle \propto \lim_{\tau\to\infty} e^{-\tau(H - E_0)}|\Psi_T\rangle,$$

in real space (diffusion Monte Carlo, with a fixed-node approximation for
fermions) or in a space of Slater determinants (auxiliary-field QMC). Determinant
QMC and stochastic series expansion work at finite temperature. For fermions and
frustrated magnets the sampled weights can be negative, and the average sign
decays exponentially with system size and inverse temperature; Troyer and Wiese
showed that a general solution of this **sign problem** would solve NP-hard
problems. Sign-free models (half-filled Hubbard on bipartite lattices, many
designer models) are therefore the testing ground for quantum criticality.

### Tensor networks

Matrix product states (MPS) represent 1D states with area-law entanglement
efficiently; DMRG optimizes them variationally, and time-evolving block decimation
(TEBD) evolves them in real or imaginary time using Trotterized two-site gates.
Projected entangled-pair states (PEPS, and iPEPS in the thermodynamic limit)
generalize the idea to 2D, with observables computed by approximate contraction
(corner transfer matrices or boundary MPS).

The code below is a complete, minimal TEBD for the transverse-field Ising chain.
It finds the ground state by imaginary-time evolution from a product state and
checks the energy against exact diagonalization. Tensors follow the convention
`A[left_bond, physical, right_bond]`.

```python
import numpy as np

X = np.array([[0., 1.], [1., 0.]])
Z = np.array([[1., 0.], [0., -1.]])
I2 = np.eye(2)

def bond_hamiltonians(L, J=1.0, g=1.0):
    """H = -J sum Z_i Z_{i+1} - g sum X_i, split into two-site terms.
    Each interior site field is shared between its two bonds."""
    hs = []
    for i in range(L - 1):
        gl = g if i == 0 else g / 2
        gr = g if i == L - 2 else g / 2
        h = -J * np.kron(Z, Z) - gl * np.kron(X, I2) - gr * np.kron(I2, X)
        hs.append(h.reshape(2, 2, 2, 2))            # indices (s1', s2', s1, s2)
    return hs

def apply_gate(A, B, U, chi_max, tol=1e-12):
    """Contract A[a,s,b] B[b,t,c] with gate U[s',t',s,t], then SVD-truncate."""
    chi_l, d, _ = A.shape
    chi_r = B.shape[2]
    theta = np.tensordot(A, B, axes=(2, 0))                  # (a, s, t, c)
    theta = np.tensordot(U, theta, axes=([2, 3], [1, 2]))    # (s', t', a, c)
    theta = theta.transpose(2, 0, 1, 3).reshape(chi_l * d, d * chi_r)
    u, s, vh = np.linalg.svd(theta, full_matrices=False)
    keep = min(chi_max, int(np.sum(s > tol)))
    u, s, vh = u[:, :keep], s[:keep], vh[:keep, :]
    s /= np.linalg.norm(s)                                   # renormalize after non-unitary step
    return u.reshape(chi_l, d, keep), (np.diag(s) @ vh).reshape(keep, d, chi_r)

def tebd(mps, hs, dt, steps, chi_max, imaginary=True):
    """First-order Trotter TEBD: update even bonds, then odd bonds."""
    f = -dt if imaginary else -1j * dt
    gates = []
    for h in hs:                                  # exp(f h) via eigendecomposition
        w, v = np.linalg.eigh(h.reshape(4, 4))
        gates.append((v @ np.diag(np.exp(f * w)) @ v.conj().T).reshape(2, 2, 2, 2))
    for _ in range(steps):
        for parity in (0, 1):
            for i in range(parity, len(mps) - 1, 2):
                mps[i], mps[i + 1] = apply_gate(mps[i], mps[i + 1], gates[i], chi_max)
    return mps

def full_hamiltonian(hs, L):
    return sum(np.kron(np.kron(np.eye(2**i), h.reshape(4, 4)), np.eye(2**(L - i - 2)))
               for i, h in enumerate(hs))

def energy(mps, H):
    """<H> by contracting the MPS to a dense vector (fine for short chains)."""
    psi = mps[0]
    for A in mps[1:]:
        psi = np.tensordot(psi, A, axes=(-1, 0))
    psi = psi.reshape(-1)
    psi /= np.linalg.norm(psi)
    return np.real(psi.conj() @ H @ psi)

L, chi = 10, 16
hs = bond_hamiltonians(L, J=1.0, g=1.0)                      # critical point g = J
H = full_hamiltonian(hs, L)
mps = [np.array([1., 0.]).reshape(1, 2, 1) for _ in range(L)]   # product state |up...up>
for dt in (0.1, 0.02, 0.005):                                # shrink the Trotter step
    mps = tebd(mps, hs, dt, steps=int(5 / dt), chi_max=chi)
print("TEBD  E0 =", energy(mps, H))                          # about -12.38139
print("exact E0 =", np.linalg.eigvalsh(H)[0])                # -12.38149
```

The residual error (about $10^{-5}$ relative) is Trotter error; a second-order
(Strang) splitting, a smaller final step, or DMRG would remove it. For production
work use a maintained library (ITensor, TeNPy, quimb), which provide DMRG, TEBD,
TDVP, conserved quantum numbers, and infinite-system algorithms.

## Where the formalism is being tested

The status of superconductors, moiré systems and Majorana devices is kept on [Emergent Phases](emergent-phases.html), and that of many-body localization on [Disorder & Localization](disorder-and-localization.html#many-body-localization). Other active fronts as of December 2026:

| Area | Established | Open |
|---|---|---|
| Altermagnetism | Collinear magnets with zero net moment but spin-split bands; seen by photoemission in MnTe and CrSb (2024) | Whether RuO₂, the early prototype, is magnetic at all |
| Kagome metals ($A$V₃Sb₅) | Charge order and superconductivity (2020) | Whether the charge order breaks time-reversal symmetry |
| Quantum spin liquids | $\mathbb{Z}_2$ topological order prepared in Rydberg arrays and superconducting processors (2021) | A material realization; $\alpha$-RuCl₃ and herbertsmithite remain contested |
| Driven matter | Floquet-Bloch bands seen by time-resolved ARPES (2013); light-induced anomalous Hall effect in graphene (2020) | Long-lived driven phases without heating |
| Machine learning | Interatomic potentials near DFT accuracy; neural quantum states competitive on frustrated 2D models | Experimental confirmation of large-scale crystal predictions |

What each experimental probe measures in terms of $G$, $\Sigma$ and $\chi$ is set out on [Experimental Techniques](experimental-techniques.html).

## References and further reading

**Textbooks**

1. N. W. Ashcroft and N. D. Mermin, *Solid State Physics* (1976).
2. G. D. Mahan, *Many-Particle Physics*, 3rd ed. (2000).
3. A. A. Abrikosov, L. P. Gorkov, I. E. Dzyaloshinski, *Methods of Quantum Field Theory in Statistical Physics* (1963).
4. A. Altland and B. Simons, *Condensed Matter Field Theory*, 3rd ed. (2023).
5. P. Coleman, *Introduction to Many-Body Physics* (2015).
6. X.-G. Wen, *Quantum Field Theory of Many-Body Systems* (2004).
7. S. M. Girvin and K. Yang, *Modern Condensed Matter Physics* (2019).
8. S. Sachdev, *Quantum Phase Transitions*, 2nd ed. (2011); *Quantum Phases of Matter* (2023).
9. B. A. Bernevig and T. L. Hughes, *Topological Insulators and Topological Superconductors* (2013).
10. D. Vanderbilt, *Berry Phases in Electronic Structure Theory* (2018).
11. M. Tinkham, *Introduction to Superconductivity*, 2nd ed. (1996).
12. T. Giamarchi, *Quantum Physics in One Dimension* (2004).

**Reviews**

1. A. Georges, G. Kotliar, W. Krauth, M. J. Rozenberg, "Dynamical mean-field theory of strongly correlated fermion systems," *Rev. Mod. Phys.* 68, 13 (1996).
2. M. Z. Hasan and C. L. Kane, "Colloquium: Topological insulators," *Rev. Mod. Phys.* 82, 3045 (2010).
3. C.-K. Chiu, J. C. Y. Teo, A. P. Schnyder, S. Ryu, "Classification of topological quantum matter with symmetries," *Rev. Mod. Phys.* 88, 035005 (2016).
4. N. Marzari et al., "Maximally localized Wannier functions: Theory and applications," *Rev. Mod. Phys.* 84, 1419 (2012).
5. B. Keimer et al., "From quantum matter to high-temperature superconductivity in copper oxides," *Nature* 518, 179 (2015).
6. N. P. Armitage, E. J. Mele, A. Vishwanath, "Weyl and Dirac semimetals in three-dimensional solids," *Rev. Mod. Phys.* 90, 015001 (2018).
7. L. Balents, C. R. Dean, D. K. Efetov, A. F. Young, "Superconductivity and strong correlations in moiré flat bands," *Nat. Phys.* 16, 725 (2020).
8. U. Schollwöck, "The density-matrix renormalization group in the age of matrix product states," *Ann. Phys.* 326, 96 (2011).

## See also

- [Superconductivity, Quantum Hall & Topological Phases](emergent-phases.html): the phenomena this formalism describes.
- [Disorder & Localization](disorder-and-localization.html): Anderson localization, scaling theory, and many-body localization.
- [Metals & Magnetism](metals-and-magnetism.html): Fermi-liquid theory and magnetic order.
- [Experimental Techniques](experimental-techniques.html): full methodology for the probes that test this formalism.
- [Condensed Matter Physics (Hub)](./): crystal structure, band theory, and semiconductors.
- [Renormalization](../renormalization.html): the renormalization group in field theory and statistical mechanics.
- [Computational Physics](../computational-physics/): DFT, Monte Carlo, and tensor-network simulations in more depth.
