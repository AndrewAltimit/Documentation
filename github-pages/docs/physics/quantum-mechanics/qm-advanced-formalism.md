---
layout: docs
title: "Quantum Mechanics: Advanced Formalism"
description: "What replaces the textbook formalism when states are mixed, detectors imperfect, systems open, light quantum, or particles relativistic."
permalink: /docs/physics/quantum-mechanics/qm-advanced-formalism.html
---

Textbook quantum mechanics describes an isolated system in a normalizable state, measured by a perfect detector. Real problems break each of those assumptions, and each has a standard repair. This page covers the repairs: the tools of quantum optics, quantum information and field theory. It assumes [States, Operators & Dynamics](formalism.html). The sections are independent, so start with the one you need.

## Overview

| Gap in the textbook formalism | Extension | Central object |
|---|---|---|
| Position and momentum eigenkets are not normalizable | [Rigged Hilbert space](#rigged-hilbert-spaces) | Gelfand triple $\Phi \subset \mathcal{H} \subset \Phi'$ |
| Mixtures and subsystems have no state vector | [Density operator](#density-matrices-and-mixed-states) | $\hat\rho \ge 0$, $\operatorname{Tr}\hat\rho = 1$ |
| Real detectors are not projective measurements | [POVMs](#generalized-measurements-povms) | Effects $\hat E_m \ge 0$, $\sum_m \hat E_m = \mathbb{1}$ |
| Real systems are not isolated | [Channels and Lindblad dynamics](#open-quantum-systems-and-the-lindblad-equation) | CPTP maps, GKSL generator |
| Operators obscure the classical limit and field theory | [Path integral](#the-path-integral-formulation) | $\int \mathcal{D}[x]\, e^{iS/\hbar}$ |
| Oscillators and light near the classical limit | [Coherent and squeezed states](#coherent-and-squeezed-states), [Wigner function](#phase-space-representation-the-wigner-function) | $\hat a\lvert\alpha\rangle = \alpha\lvert\alpha\rangle$, $W(x,p)$ |
| Schrödinger equation is not Lorentz invariant | [Relativistic wave equations](#relativistic-quantum-mechanics) | Klein–Gordon, Dirac |

## Rigged Hilbert Spaces

### The problem

A **Hilbert space** $\mathcal{H}$ is a complete inner-product space over $\mathbb{C}$; the spaces used in quantum mechanics are also **separable** (they have a countable orthonormal basis). For a particle on a line, $\mathcal{H} = L^2(\mathbb{R})$.

The most-used "states" in physics are not in $\mathcal{H}$. A position eigenket satisfies $\hat x\lvert x\rangle = x\lvert x\rangle$ and $\langle x'\vert x\rangle = \delta(x'-x)$, so its norm is $\delta(0) = \infty$. The momentum eigenfunction $\langle x\vert p\rangle = (2\pi\hbar)^{-1/2}e^{ipx/\hbar}$ is not square-integrable either. Correspondingly, $\hat x$ and $\hat p$ have purely continuous spectra and no eigenvectors in $L^2$ at all. Von Neumann's resolution was to avoid eigenkets and work with projection-valued spectral measures. The **rigged Hilbert space** keeps Dirac's notation and makes it rigorous.

### The Gelfand triple

A rigged Hilbert space is a triple

$$
\Phi \subset \mathcal{H} \subset \Phi'
$$

- $\Phi$ is a dense subspace of well-behaved test vectors with a finer (nuclear) topology. For a particle on a line it is typically the **Schwartz space** $\mathcal{S}(\mathbb{R})$ of smooth functions that decay faster than any power. The operators of interest, and all their powers, map $\Phi$ into itself, so quantities such as $\langle\psi\vert\hat p^n\vert\phi\rangle$ are finite.
- $\mathcal{H}$ is the usual space of normalizable states.
- $\Phi'$ is the space of continuous linear functionals on $\Phi$ (for $\mathcal{S}$, the tempered distributions). It is larger than $\mathcal{H}$ and contains the generalized eigenkets: $\langle x_0\rvert$ is the functional $\phi \mapsto \phi(x_0)$, that is, the Dirac delta.

<figure class="fig">
<svg viewBox="0 0 720 250" role="img" aria-label="Three nested sets: test functions inside normalizable states inside generalized states">
  <rect class="w1" x="15" y="15" width="690" height="220" rx="14"/>
  <rect class="box" x="200" y="50" width="490" height="170" rx="12"/>
  <rect class="hot" x="435" y="88" width="240" height="116" rx="10"/>
  <text class="th" x="35" y="44">Φ′ generalized states</text>
  <text class="t2" x="35" y="80">plane waves e^(ikx)</text>
  <text class="t2" x="35" y="100">delta functions δ(x − x₀)</text>
  <text class="t2" x="35" y="128">⟨x|, ⟨p| live here</text>
  <text class="th" x="220" y="78">ℋ = L² normalizable</text>
  <text class="t2" x="220" y="112">square-integrable, but</text>
  <text class="t2" x="220" y="130">rough or with infinite ⟨x²⟩:</text>
  <text class="t2" x="220" y="154">1/(1 + x²)</text>
  <text class="t2" x="220" y="174">box function</text>
  <text class="th" x="455" y="116">Φ test functions</text>
  <text class="t2" x="455" y="142">smooth, fast-decaying:</text>
  <text class="t2" x="455" y="162">Gaussian packets,</text>
  <text class="t2" x="455" y="182">oscillator eigenstates</text>
</svg>
<figcaption>The Gelfand triple with examples from each layer. The smaller the space of test functions, the larger the space of functionals that can act on it. Plane waves and delta functions belong to the outer layer only.</figcaption>
</figure>

The **nuclear spectral theorem** (Gelfand–Maurin) guarantees that a self-adjoint operator leaving $\Phi$ invariant has a complete set of generalized eigenvectors in $\Phi'$. This is what justifies expanding every state over $\lvert x\rangle$ or $\lvert p\rangle$.

### Spectral decomposition

For a self-adjoint $\hat A$ the spectral theorem gives $\hat A = \int \lambda\, d\hat E_\lambda$ with $\hat E_\lambda$ a projection-valued measure. In Dirac notation, a spectrum with both discrete and continuous parts gives

$$
\hat{A} = \sum_n a_n \lvert a_n\rangle\langle a_n\rvert + \int a \,\lvert a\rangle\langle a\rvert \, da,
\qquad
\mathbb{1} = \sum_n \lvert a_n\rangle\langle a_n\rvert + \int \lvert a\rangle\langle a\rvert \, da .
$$

The discrete eigenkets (bound states) are vectors in $\mathcal{H}$; the continuum kets (scattering states) live in $\Phi'$. The hydrogen Hamiltonian is the standard example with both.

### Self-adjointness and Stone's theorem

**Stone's theorem** states that every strongly continuous one-parameter unitary group has the form $U(t) = e^{-i\hat H t/\hbar}$ with $\hat H$ self-adjoint, and conversely. The group laws $U(0) = \mathbb{1}$, $U(t_1)U(t_2) = U(t_1+t_2)$ and $U(t)^\dagger = U(-t)$ express reversible, composable time evolution.

The theorem requires **self-adjointness**, which is stronger than symmetry ("Hermiticity" in the physics sense): the operator's domain must equal the domain of its adjoint. On unbounded operators this is a statement about boundary conditions. The momentum operator $-i\hbar\,d/dx$ on the half-line $[0,\infty)$, for example, is symmetric but has no self-adjoint extension, which is why there is no well-defined radial-momentum observable conjugate to $r$. On a finite interval it has a one-parameter family of self-adjoint extensions, one for each boundary phase $\psi(L) = e^{i\theta}\psi(0)$.

## Density Matrices and Mixed States

A state vector describes a **pure** state, one of maximal knowledge. Two common situations have no state vector:

- **Classical uncertainty**: a source emits $\lvert\psi_1\rangle$ with probability $p_1$ and $\lvert\psi_2\rangle$ with probability $p_2$ (a thermal source, an imperfect preparation). This is a statistical mixture, not a superposition.
- **Entanglement**: if $AB$ is in an entangled pure state, subsystem $A$ alone has no state vector.

The **density operator** handles both.

### Definition and properties

For an ensemble $\lbrace p_i, \lvert\psi_i\rangle\rbrace$,

$$
\hat{\rho} = \sum_i p_i \lvert\psi_i\rangle\langle\psi_i\rvert ,
\qquad
\langle \hat{A} \rangle = \operatorname{Tr}(\hat{\rho}\,\hat{A}) .
$$

An operator is a valid density operator if and only if it is

- **normalized**: $\operatorname{Tr}\hat\rho = 1$;
- **positive semidefinite**: $\hat\rho \ge 0$, which implies Hermiticity.

Its eigenvalues therefore form a probability distribution. Unitary evolution becomes the **von Neumann equation** $i\hbar\, d\hat\rho/dt = [\hat H, \hat\rho]$, and a thermal equilibrium state is the Gibbs state $\hat\rho = e^{-\beta\hat H}/Z$ with $Z = \operatorname{Tr} e^{-\beta \hat H}$.

**Ensembles are not unique.** Different ensembles can give the same $\hat\rho$, and no measurement can tell them apart. An equal mixture of $\lvert 0\rangle,\lvert 1\rangle$ and an equal mixture of $\lvert +\rangle,\lvert -\rangle$ both give $\hat\rho = \mathbb{1}/2$. The density operator, not the ensemble, is the physical state. (The Schrödinger–HJW theorem characterizes all ensembles that realize a given $\hat\rho$.)

### Purity and the Bloch ball

The **purity** $\operatorname{Tr}(\hat\rho^2)$ distinguishes pure from mixed states:

$$
\frac{1}{d} \le \operatorname{Tr}(\hat\rho^2) \le 1 ,
$$

with the upper bound attained exactly for pure states and the lower bound for the maximally mixed state $\mathbb{1}/d$ in dimension $d$.

For a qubit every density matrix can be written $\hat\rho = \tfrac12(\mathbb{1} + \mathbf{r}\cdot\boldsymbol{\sigma})$ with Bloch vector $\lvert\mathbf{r}\rvert \le 1$, and $\operatorname{Tr}\hat\rho^2 = \tfrac12(1 + \lvert\mathbf r\rvert^2)$. Pure states lie on the surface of the **Bloch ball**, mixed states inside, and $\mathbb{1}/2$ at the centre. Compare the equal superposition and the equal mixture:

$$
\hat\rho_{\text{pure}} = \lvert +\rangle\langle +\rvert = \frac{1}{2}\begin{pmatrix} 1 & 1 \\ 1 & 1 \end{pmatrix}, \qquad
\hat\rho_{\text{mixed}} = \frac{1}{2}\begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix} .
$$

Both give 50/50 outcomes in the $\lbrace \lvert 0\rangle, \lvert 1\rangle\rbrace$ basis. The off-diagonal **coherences** of $\hat\rho_{\text{pure}}$ carry the relative phase responsible for interference; a measurement in the $\lbrace \lvert\pm\rangle\rbrace$ basis gives $+$ with certainty for the first and 50/50 for the second. Decoherence is the process that suppresses these off-diagonal terms.

### Von Neumann entropy

$$
S(\hat{\rho}) = -\operatorname{Tr}(\hat{\rho} \ln \hat{\rho}) = -\sum_i \lambda_i \ln \lambda_i
$$

where $\lambda_i$ are the eigenvalues of $\hat\rho$. It is zero for pure states, maximal ($\ln d$) for $\mathbb{1}/d$, invariant under unitary evolution, and reduces to the Shannon entropy of the eigenvalue distribution. It is the basic quantity of quantum information theory (quantum data compression, entanglement measures, the thermodynamic entropy of a Gibbs state).

### Partial trace, Schmidt decomposition and purification

The state of subsystem $A$ of a composite system is the **reduced density matrix**

$$
\hat{\rho}_A = \operatorname{Tr}_B(\hat{\rho}_{AB}) = \sum_j \big(\mathbb{1}_A \otimes \langle j\rvert_B\big)\, \hat\rho_{AB}\, \big(\mathbb{1}_A \otimes \lvert j\rangle_B\big) ,
$$

the unique operator that reproduces $\langle \hat A\otimes\mathbb{1}\rangle$ for every observable on $A$.

Every pure bipartite state has a **Schmidt decomposition**, obtained from the singular value decomposition of its coefficient matrix:

$$
\lvert\Psi\rangle_{AB} = \sum_{k=1}^{r} \sqrt{\lambda_k}\, \lvert u_k\rangle_A \otimes \lvert v_k\rangle_B ,
\qquad \lambda_k > 0,\quad \sum_k \lambda_k = 1 .
$$

Both reduced states then have the same nonzero eigenvalues $\lambda_k$, so $S(\hat\rho_A) = S(\hat\rho_B)$. This common value is the **entanglement entropy**. The state is a product state if and only if the Schmidt rank $r$ is 1. For the Bell state $\lvert\Phi^+\rangle = (\lvert 00\rangle + \lvert 11\rangle)/\sqrt 2$, $\hat\rho_A = \mathbb{1}/2$ and $S = \ln 2$: a pure global state whose parts are maximally mixed.

Conversely, every mixed state $\hat\rho_A$ can be written as the reduced state of a pure state on a larger system (a **purification**): with $\hat\rho_A = \sum_k \lambda_k\lvert k\rangle\langle k\rvert$, take $\lvert\Psi\rangle = \sum_k \sqrt{\lambda_k}\lvert k\rangle_A\lvert k\rangle_R$. Purifications underlie the Stinespring picture of channels below.

## Generalized Measurements (POVMs)

Projective measurements are an idealization. Photodetectors with finite efficiency, unsharp measurements, and measurements performed through an ancilla are described by a **positive operator-valued measure** (POVM): a set of **effects** $\hat E_m$ with

$$
\hat E_m \ge 0, \qquad \sum_m \hat E_m = \mathbb{1}, \qquad p(m) = \operatorname{Tr}(\hat\rho\, \hat E_m) .
$$

When the post-measurement state matters, each outcome has **measurement operators** $\hat M_m$ with $\hat E_m = \hat M_m^\dagger \hat M_m$, and the state updates as $\hat\rho \to \hat M_m \hat\rho \hat M_m^\dagger / p(m)$. Projective measurements are the special case $\hat E_m = \hat P_m$ with $\hat P_m \hat P_n = \delta_{mn}\hat P_m$.

POVMs can have more outcomes than the Hilbert-space dimension and need not be orthogonal. The standard example is **unambiguous state discrimination** of two non-orthogonal states, which uses a three-outcome POVM ("state 1", "state 2", "don't know") and never errs when it answers. The price is unavoidable: for two equally likely pure states the "don't know" outcome must occur with probability at least $\lvert\langle\psi_1\vert\psi_2\rangle\rvert$. **Naimark's dilation theorem** shows that every POVM is a projective measurement on the system coupled to an ancilla, so POVMs add no new physics; they are the correct description of what an experiment accessing only the system actually does.

## Open Quantum Systems and the Lindblad Equation

A system $S$ coupled to an environment $E$ evolves unitarily only as part of the whole. Its own state is $\hat\rho_S = \operatorname{Tr}_E\,\hat\rho_{SE}$, and its dynamics are non-unitary: energy and phase information leak into $E$, and pure states become mixed.

### Quantum channels

Any physically allowed transformation of a density matrix over a fixed time interval is a **quantum channel**: a linear, **completely positive, trace-preserving (CPTP)** map $\mathcal{E}$. Complete positivity (positivity of $\mathcal{E}\otimes\mathrm{id}$ on any extension) is required because the system might be entangled with something else; the transpose map is positive but not completely positive, and is therefore not physical.

Every channel has two equivalent representations:

- **Kraus (operator-sum) form**:
  $$
  \mathcal{E}(\hat\rho) = \sum_i \hat{K}_i\, \hat\rho\, \hat{K}_i^\dagger, \qquad \sum_i \hat{K}_i^\dagger \hat{K}_i = \mathbb{1} .
  $$
  The completeness condition is trace preservation. The Kraus operators are not unique; any unitary mixing of them gives the same channel.
- **Stinespring dilation**: $\mathcal{E}(\hat\rho) = \operatorname{Tr}_E\big[\hat U (\hat\rho \otimes \lvert 0\rangle\langle 0\rvert_E)\hat U^\dagger\big]$. Every channel is unitary evolution on a larger system followed by discarding the environment.

The standard single-qubit noise channels, all used in error-correction analysis:

| Channel | Kraus operators | Effect on the Bloch vector |
|---|---|---|
| Amplitude damping ($\gamma$) | $$\begin{pmatrix}1&0\\0&\sqrt{1-\gamma}\end{pmatrix}$$, $$\begin{pmatrix}0&\sqrt\gamma\\0&0\end{pmatrix}$$ | Pulled toward $\lvert 0\rangle$ (north pole); models $T_1$ decay |
| Phase damping ($\lambda$) | $$\begin{pmatrix}1&0\\0&\sqrt{1-\lambda}\end{pmatrix}$$, $$\begin{pmatrix}0&0\\0&\sqrt\lambda\end{pmatrix}$$ | $x,y$ components shrink by $\sqrt{1-\lambda}$; models pure dephasing |
| Depolarizing ($p$) | $\sqrt{1-\tfrac{3p}{4}}\,\mathbb{1}$, $\sqrt{\tfrac{p}{4}}\,\hat\sigma_{x,y,z}$ | Whole vector shrinks by $1-p$ toward the centre |

<figure class="fig">
<svg viewBox="0 0 720 270" role="img" aria-label="Cross-sections of the Bloch ball after amplitude damping, phase damping and depolarizing">
  <circle class="edge dash" cx="125" cy="140" r="82"/>
  <path class="w1" d="M183 99L182.8 95.8L182.3 92.6L181.4 89.4L180.1 86.3L178.6 83.3L176.7 80.4L174.4 77.6L171.9 74.9L169.1 72.4L166 70L162.7 67.8L159.1 65.8L155.3 64L151.3 62.5L147.2 61.1L142.9 60L138.5 59.1L134.1 58.5L129.5 58.1L125 58L120.5 58.1L115.9 58.5L111.5 59.1L107.1 60L102.8 61.1L98.7 62.5L94.7 64L90.9 65.8L87.3 67.8L84 70L80.9 72.4L78.1 74.9L75.6 77.6L73.3 80.4L71.4 83.3L69.9 86.3L68.6 89.4L67.7 92.6L67.2 95.8L67 99L67.2 102.2L67.7 105.4L68.6 108.6L69.9 111.7L71.4 114.7L73.3 117.6L75.6 120.4L78.1 123.1L80.9 125.6L84 128L87.3 130.2L90.9 132.2L94.7 134L98.7 135.5L102.8 136.9L107.1 138L111.5 138.9L115.9 139.5L120.5 139.9L125 140L129.5 139.9L134.1 139.5L138.5 138.9L142.9 138L147.2 136.9L151.3 135.5L155.3 134L159.1 132.2L162.7 130.2L166 128L169.1 125.6L171.9 123.1L174.4 120.4L176.7 117.6L178.6 114.7L180.1 111.7L181.4 108.6L182.3 105.4L182.8 102.2L183 99Z"/>
  <path class="grid" d="M35 140L215 140"/>
  <path class="grid" d="M125 52L125 228"/>
  <circle class="head" cx="125" cy="99" r="3.5"/>
  <text class="th" x="125" y="24" text-anchor="middle">Amplitude damping, γ = 0.5</text>
  <text class="t2" x="125" y="46" text-anchor="middle">|0⟩</text>
  <text class="t2" x="125" y="242" text-anchor="middle">|1⟩</text>
  <text class="ti" x="211" y="134">x</text>
  <circle class="edge dash" cx="360" cy="140" r="82"/>
  <path class="w2" d="M401 140L400.9 133.6L400.5 127.2L399.9 120.9L399 114.7L397.9 108.6L396.5 102.8L395 97.2L393.2 91.8L391.2 86.7L389 82L386.6 77.6L384.1 73.7L381.4 70.1L378.6 66.9L375.7 64.2L372.7 62L369.6 60.3L366.4 59L363.2 58.3L360 58L356.8 58.3L353.6 59L350.4 60.3L347.3 62L344.3 64.2L341.4 66.9L338.6 70.1L335.9 73.7L333.4 77.6L331 82L328.8 86.7L326.8 91.8L325 97.2L323.5 102.8L322.1 108.6L321 114.7L320.1 120.9L319.5 127.2L319.1 133.6L319 140L319.1 146.4L319.5 152.8L320.1 159.1L321 165.3L322.1 171.4L323.5 177.2L325 182.8L326.8 188.2L328.8 193.3L331 198L333.4 202.4L335.9 206.3L338.6 209.9L341.4 213.1L344.3 215.8L347.3 218L350.4 219.7L353.6 221L356.8 221.7L360 222L363.2 221.7L366.4 221L369.6 219.7L372.7 218L375.7 215.8L378.6 213.1L381.4 209.9L384.1 206.3L386.6 202.4L389 198L391.2 193.3L393.2 188.2L395 182.8L396.5 177.2L397.9 171.4L399 165.3L399.9 159.1L400.5 152.8L400.9 146.4L401 140Z"/>
  <path class="grid" d="M270 140L450 140"/>
  <path class="grid" d="M360 52L360 228"/>
  <circle class="head" cx="360" cy="140" r="3.5"/>
  <text class="th" x="360" y="24" text-anchor="middle">Phase damping, λ = 0.75</text>
  <text class="t2" x="360" y="46" text-anchor="middle">|0⟩</text>
  <text class="t2" x="360" y="242" text-anchor="middle">|1⟩</text>
  <text class="ti" x="446" y="134">x</text>
  <circle class="edge dash" cx="595" cy="140" r="82"/>
  <path class="w3" d="M636 140L635.9 136.8L635.5 133.6L634.9 130.4L634 127.3L632.9 124.3L631.5 121.4L630 118.6L628.2 115.9L626.2 113.4L624 111L621.6 108.8L619.1 106.8L616.4 105L613.6 103.5L610.7 102.1L607.7 101L604.6 100.1L601.4 99.5L598.2 99.1L595 99L591.8 99.1L588.6 99.5L585.4 100.1L582.3 101L579.3 102.1L576.4 103.5L573.6 105L570.9 106.8L568.4 108.8L566 111L563.8 113.4L561.8 115.9L560 118.6L558.5 121.4L557.1 124.3L556 127.3L555.1 130.4L554.5 133.6L554.1 136.8L554 140L554.1 143.2L554.5 146.4L555.1 149.6L556 152.7L557.1 155.7L558.5 158.6L560 161.4L561.8 164.1L563.8 166.6L566 169L568.4 171.2L570.9 173.2L573.6 175L576.4 176.5L579.3 177.9L582.3 179L585.4 179.9L588.6 180.5L591.8 180.9L595 181L598.2 180.9L601.4 180.5L604.6 179.9L607.7 179L610.7 177.9L613.6 176.5L616.4 175L619.1 173.2L621.6 171.2L624 169L626.2 166.6L628.2 164.1L630 161.4L631.5 158.6L632.9 155.7L634 152.7L634.9 149.6L635.5 146.4L635.9 143.2L636 140Z"/>
  <path class="grid" d="M505 140L685 140"/>
  <path class="grid" d="M595 52L595 228"/>
  <circle class="head" cx="595" cy="140" r="3.5"/>
  <text class="th" x="595" y="24" text-anchor="middle">Depolarizing, p = 0.5</text>
  <text class="t2" x="595" y="46" text-anchor="middle">|0⟩</text>
  <text class="t2" x="595" y="242" text-anchor="middle">|1⟩</text>
  <text class="ti" x="681" y="134">x</text>
</svg>
<figcaption>What each channel does to the Bloch ball, seen in the $x$–$z$ plane. Dashed: all pure states before. Filled: their images after; the dot is the image of the maximally mixed state. Amplitude damping is the only one that moves the centre, because it has a preferred final state.</figcaption>
</figure>

### The Lindblad (GKSL) master equation

If the channels form a continuous, memoryless family, $\mathcal{E}_{t+s} = \mathcal{E}_t \circ \mathcal{E}_s$ (a **quantum dynamical semigroup**), the Gorini–Kossakowski–Sudarshan–Lindblad theorem (1976) fixes the most general form of the generator:

$$
\frac{d\hat{\rho}}{dt} = -\frac{i}{\hbar}[\hat{H},\hat{\rho}] + \sum_k \gamma_k\left(\hat{L}_k \hat{\rho}\, \hat{L}_k^\dagger - \frac{1}{2}\left\{\hat{L}_k^\dagger\hat{L}_k,\, \hat{\rho}\right\}\right), \qquad \gamma_k \ge 0 .
$$

The commutator is the unitary part (with $\hat H$ possibly renormalized by the environment, e.g. a Lamb shift). The **dissipator** contains a "jump" term $\hat L_k\hat\rho\hat L_k^\dagger$ and an anticommutator that compensates for it so that the trace is conserved; together they keep $\hat\rho$ a valid density matrix at all times. Spontaneous emission of a two-level atom at zero temperature is $\hat L = \hat\sigma_-$ with $\gamma$ the Einstein $A$ coefficient; pure dephasing is $\hat L = \hat\sigma_z$ with $\gamma = 1/(2T_\phi)$.

The same equation can be reached from a microscopic model:

```mermaid
flowchart LR
  A["System + environment<br/>closed, unitary"] --> B["Trace out environment<br/>ρ_S = Tr_E ρ_SE"]
  B --> C["Born: weak coupling<br/>Markov: short bath memory<br/>Secular: drop fast-rotating terms"]
  C --> D["Lindblad / GKSL<br/>master equation"]
  E["Axiomatic route:<br/>CPTP dynamical semigroup"] --> D
  D --> F["Unravelling into<br/>quantum trajectories"]
```

When the bath correlation time is not short compared with the system's dynamics (structured spectral densities, strong coupling, low temperature), the semigroup property fails and the dynamics are **non-Markovian**; information can flow back from the environment. Such cases need time-convolution master equations, the hierarchical equations of motion (HEOM), or tensor-network treatments of system plus bath.

### Relaxation and dephasing times

For a qubit, solving the Lindblad equation with these two processes gives exponential decay with two time constants. Populations relax at rate $1/T_1$, and the off-diagonal element $\rho_{01}$ decays at

$$
\frac{1}{T_2} = \frac{1}{2T_1} + \frac{1}{T_\phi} \quad \Longrightarrow \quad T_2 \le 2T_1 .
$$

The bound is a consequence of positivity, not of any particular hardware: if $\rho_{01}$ outlived the populations by more than this, $\hat\rho$ would acquire a negative eigenvalue. What sets these times in practice, and how echo sequences extend them, is on [The Physics of Qubits](qm-computing.html#decoherence-why-quantum-computers-are-hard).

## The Path-Integral Formulation

### Sum over histories

Feynman's formulation (1948) writes the **propagator** $K(x_f,t_f;x_i,t_i) = \langle x_f\vert e^{-i\hat H(t_f-t_i)/\hbar}\vert x_i\rangle$ as a sum over all paths between the endpoints, each weighted by a phase set by its classical action:

$$
K(x_f,t_f;x_i,t_i) = \int \mathcal{D}[x(t)] \, \exp\!\left(\frac{i}{\hbar}S[x]\right),
\qquad
S[x] = \int_{t_i}^{t_f} L(x,\dot{x},t) \, dt .
$$

Paths near the classical one, where $\delta S = 0$, have nearly equal phases and add constructively; elsewhere the phases vary rapidly and cancel. As $\hbar \to 0$ only the neighbourhood of the stationary path contributes, which is how the principle of least action emerges from quantum mechanics.

<figure class="fig">
<svg viewBox="0 0 720 320" role="img" aria-label="Left: a fan of paths between two points around the straight classical path. Right: the cosine of the action phase against path deviation for two values of h-bar">
  <path class="axis" d="M50 40V255H315"/>
  <text class="t2" x="182.5" y="275" text-anchor="middle">time</text>
  <text class="t2" x="14" y="28">position</text>
  <path class="edge dash" d="M70 220L73.8 220.3L77.5 220.6L81.2 220.9L85 221.1L88.8 221.4L92.5 221.6L96.2 221.7L100 221.8L103.8 221.9L107.5 221.9L111.2 221.8L115 221.6L118.8 221.4L122.5 221.1L126.2 220.6L130 220.1L133.8 219.5L137.5 218.8L141.2 217.9L145 217L148.8 215.9L152.5 214.7L156.2 213.4L160 211.9L163.8 210.3L167.5 208.6L171.2 206.8L175 204.8L178.8 202.7L182.5 200.4L186.2 198L190 195.5L193.8 192.8L197.5 190L201.2 187L205 183.9L208.8 180.7L212.5 177.4L216.2 173.9L220 170.3L223.8 166.6L227.5 162.8L231.2 158.8L235 154.8L238.8 150.6L242.5 146.4L246.2 142.1L250 137.6L253.8 133.1L257.5 128.5L261.2 123.9L265 119.2L268.8 114.4L272.5 109.6L276.2 104.7L280 99.8L283.8 94.9L287.5 89.9L291.2 85L295 80"/>
  <path class="edge dash" d="M70 220L73.8 219.4L77.5 218.8L81.2 218.3L85 217.7L88.8 217L92.5 216.4L96.2 215.7L100 215L103.8 214.3L107.5 213.5L111.2 212.6L115 211.7L118.8 210.8L122.5 209.8L126.2 208.8L130 207.6L133.8 206.4L137.5 205.2L141.2 203.8L145 202.4L148.8 200.9L152.5 199.4L156.2 197.7L160 196L163.8 194.1L167.5 192.2L171.2 190.2L175 188.1L178.8 185.9L182.5 183.6L186.2 181.2L190 178.7L193.8 176.2L197.5 173.5L201.2 170.8L205 168L208.8 165L212.5 162L216.2 158.9L220 155.8L223.8 152.5L227.5 149.2L231.2 145.8L235 142.3L238.8 138.8L242.5 135.1L246.2 131.5L250 127.7L253.8 124L257.5 120.1L261.2 116.3L265 112.3L268.8 108.4L272.5 104.4L276.2 100.4L280 96.3L283.8 92.3L287.5 88.2L291.2 84.1L295 80"/>
  <path class="edge dash" d="M70 220L73.8 218.5L77.5 217.1L81.2 215.6L85 214.2L88.8 212.7L92.5 211.2L96.2 209.7L100 208.2L103.8 206.6L107.5 205.1L111.2 203.5L115 201.9L118.8 200.2L122.5 198.6L126.2 196.9L130 195.2L133.8 193.4L137.5 191.6L141.2 189.8L145 187.9L148.8 186L152.5 184L156.2 182L160 180L163.8 177.9L167.5 175.8L171.2 173.6L175 171.4L178.8 169.1L182.5 166.8L186.2 164.4L190 162L193.8 159.6L197.5 157.1L201.2 154.6L205 152L208.8 149.4L212.5 146.7L216.2 144L220 141.2L223.8 138.4L227.5 135.6L231.2 132.7L235 129.8L238.8 126.9L242.5 123.9L246.2 120.9L250 117.9L253.8 114.8L257.5 111.7L261.2 108.6L265 105.5L268.8 102.4L272.5 99.2L276.2 96L280 92.8L283.8 89.6L287.5 86.4L291.2 83.2L295 80"/>
  <path class="edge dash" d="M70 220L73.8 216.8L77.5 213.6L81.2 210.4L85 207.2L88.8 204L92.5 200.8L96.2 197.6L100 194.5L103.8 191.4L107.5 188.3L111.2 185.2L115 182.1L118.8 179.1L122.5 176.1L126.2 173.1L130 170.2L133.8 167.3L137.5 164.4L141.2 161.6L145 158.8L148.8 156L152.5 153.3L156.2 150.6L160 148L163.8 145.4L167.5 142.9L171.2 140.4L175 138L178.8 135.6L182.5 133.2L186.2 130.9L190 128.6L193.8 126.4L197.5 124.2L201.2 122.1L205 120L208.8 118L212.5 116L216.2 114L220 112.1L223.8 110.2L227.5 108.4L231.2 106.6L235 104.8L238.8 103.1L242.5 101.4L246.2 99.8L250 98.1L253.8 96.5L257.5 94.9L261.2 93.4L265 91.8L268.8 90.3L272.5 88.8L276.2 87.3L280 85.8L283.8 84.4L287.5 82.9L291.2 81.5L295 80"/>
  <path class="edge dash" d="M70 220L73.8 215.9L77.5 211.8L81.2 207.7L85 203.7L88.8 199.6L92.5 195.6L96.2 191.6L100 187.7L103.8 183.7L107.5 179.9L111.2 176L115 172.3L118.8 168.5L122.5 164.9L126.2 161.2L130 157.7L133.8 154.2L137.5 150.8L141.2 147.5L145 144.2L148.8 141.1L152.5 138L156.2 135L160 132L163.8 129.2L167.5 126.5L171.2 123.8L175 121.3L178.8 118.8L182.5 116.4L186.2 114.1L190 111.9L193.8 109.8L197.5 107.8L201.2 105.9L205 104L208.8 102.3L212.5 100.6L216.2 99.1L220 97.6L223.8 96.2L227.5 94.8L231.2 93.6L235 92.4L238.8 91.2L242.5 90.2L246.2 89.2L250 88.3L253.8 87.4L257.5 86.5L261.2 85.7L265 85L268.8 84.3L272.5 83.6L276.2 83L280 82.3L283.8 81.7L287.5 81.2L291.2 80.6L295 80"/>
  <path class="edge dash" d="M70 220L73.8 215L77.5 210.1L81.2 205.1L85 200.2L88.8 195.3L92.5 190.4L96.2 185.6L100 180.8L103.8 176.1L107.5 171.5L111.2 166.9L115 162.4L118.8 157.9L122.5 153.6L126.2 149.4L130 145.2L133.8 141.2L137.5 137.2L141.2 133.4L145 129.7L148.8 126.1L152.5 122.6L156.2 119.3L160 116.1L163.8 113L167.5 110L171.2 107.2L175 104.5L178.8 102L182.5 99.6L186.2 97.3L190 95.2L193.8 93.2L197.5 91.4L201.2 89.7L205 88.1L208.8 86.6L212.5 85.3L216.2 84.1L220 83L223.8 82.1L227.5 81.2L231.2 80.5L235 79.9L238.8 79.4L242.5 78.9L246.2 78.6L250 78.4L253.8 78.2L257.5 78.1L261.2 78.1L265 78.2L268.8 78.3L272.5 78.4L276.2 78.6L280 78.9L283.8 79.1L287.5 79.4L291.2 79.7L295 80"/>
  <path class="s1" d="M70 220L295 80"/>
  <circle class="f1" cx="70" cy="220" r="5"/>
  <circle class="f1" cx="295" cy="80" r="5"/>
  <text class="t2" x="171.2" y="234">classical path: blue</text>
  <text class="t2" x="92.5" y="108">a > 0</text>
  <text class="t2" x="250" y="192">a < 0</text>
  <path class="grid" d="M395 245.2L695 245.2"/>
  <text class="t2" x="388" y="249.2" text-anchor="end">-1</text>
  <path class="grid" d="M395 147.5L695 147.5"/>
  <text class="t2" x="388" y="151.5" text-anchor="end">0</text>
  <path class="grid" d="M395 49.8L695 49.8"/>
  <text class="t2" x="388" y="53.8" text-anchor="end">1</text>
  <path class="axis" d="M445 255L445 259"/>
  <text class="t2" x="445" y="273" text-anchor="middle">-1</text>
  <path class="axis" d="M545 255L545 259"/>
  <text class="t2" x="545" y="273" text-anchor="middle">0</text>
  <path class="axis" d="M645 255L645 259"/>
  <text class="t2" x="645" y="273" text-anchor="middle">1</text>
  <path class="axis" d="M395 40V255H695"/>
  <text class="t2" x="545" y="292" text-anchor="middle">deviation a of the path</text>
  <text class="t2" x="361" y="28">Re exp(iS/ħ)</text>
  <path class="s2" d="M395 97.4L395.8 149L396.5 199.9L397.2 235.2L398 244.8L398.8 226.4L399.5 185.5L400.2 134.1L401 86.6L401.8 56.3L402.5 51L403.2 72L404 113.1L404.8 163.1L405.5 208.8L406.2 238.3L407 244.3L407.8 225.6L408.5 187.4L409.2 139.3L410 93.6L410.8 61.2L411.5 49.8L412.2 61.8L413 93.9L413.8 138.4L414.5 184.7L415.2 222.4L416 242.9L416.8 242L417.5 220.3L418.2 182.9L419 138L419.8 95.4L420.5 64L421.2 50.1L422 56.4L422.8 81.1L423.5 119L424.2 162.3L425 202.5L425.8 231.8L426.5 244.8L427.2 239.4L428 216.9L428.8 181.7L429.5 140.6L430.2 100.9L431 69.7L431.8 52.3L432.5 51.5L433.2 67L434 95.9L434.8 133.3L435.5 172.7L436.2 207.7L437 233L437.8 244.7L438.5 241.2L439.2 223.4L440 194.3L440.8 158.5L441.5 121.2L442.2 88.1L443 63.6L443.8 51.1L444.5 51.9L445.2 65.9L446 90.6L446.8 122.8L447.5 157.9L448.2 191.4L449 219.1L449.8 237.7L450.5 245.1L451.2 240.7L452 225.3L452.8 200.8L453.5 170.5L454.2 137.8L455 106.4L455.8 79.7L456.5 60.6L457.2 50.9L458 51.2L458.8 61.5L459.5 80.3L460.2 105.6L461 134.7L461.8 164.8L462.5 193.1L463.2 216.8L464 234.2L464.8 243.6L465.5 244.6L466.2 237.3L467 222.5L467.8 201.6L468.5 176.6L469.2 149.5L470 122.6L470.8 97.7L471.5 76.9L472.2 61.4L473 52.2L473.8 49.9L474.5 54.2L475.2 64.8L476 80.8L476.8 100.8L477.5 123.7L478.2 147.7L479 171.4L479.8 193.5L480.5 212.7L481.2 228L482 238.7L482.8 244.3L483.5 244.8L484.2 240.3L485 231.2L485.8 218.1L486.5 201.9L487.2 183.3L488 163.3L488.8 142.9L489.5 123L490.2 104.3L491 87.7L491.8 73.6L492.5 62.6L493.2 54.9L494 50.7L494.8 49.9L495.5 52.5L496.2 58.2L497 66.7L497.8 77.7L498.5 90.5L499.2 104.8L500 120.1L500.8 135.9L501.5 151.7L502.2 167.2L503 181.9L503.8 195.5L504.5 207.8L505.2 218.5L506 227.5L506.8 234.7L507.5 240L508.2 243.5L509 245.1L509.8 244.9L510.5 243.2L511.2 239.9L512 235.3L512.8 229.5L513.5 222.7L514.2 215L515 206.6L515.8 197.8L516.5 188.5L517.2 179.1L518 169.6L518.8 160.1L519.5 150.8L520.2 141.7L521 132.9L521.8 124.6L522.5 116.6L523.2 109.1L524 102.1L524.8 95.7L525.5 89.7L526.2 84.3L527 79.4L527.8 75L528.5 71L529.2 67.5L530 64.5L530.8 61.8L531.5 59.5L532.2 57.5L533 55.9L533.8 54.5L534.5 53.4L535.2 52.4L536 51.7L536.8 51.1L537.5 50.7L538.2 50.4L539 50.2L539.8 50L540.5 49.9L541.2 49.8L542 49.8L542.8 49.8L543.5 49.8L544.2 49.8L545 49.8L545.8 49.8L546.5 49.8L547.2 49.8L548 49.8L548.8 49.8L549.5 49.9L550.2 50L551 50.2L551.8 50.4L552.5 50.7L553.2 51.1L554 51.7L554.8 52.4L555.5 53.4L556.2 54.5L557 55.9L557.8 57.5L558.5 59.5L559.2 61.8L560 64.5L560.8 67.5L561.5 71L562.2 75L563 79.4L563.8 84.3L564.5 89.7L565.2 95.7L566 102.1L566.8 109.1L567.5 116.6L568.2 124.6L569 132.9L569.8 141.7L570.5 150.8L571.2 160.1L572 169.6L572.8 179.1L573.5 188.5L574.2 197.8L575 206.6L575.8 215L576.5 222.7L577.2 229.5L578 235.3L578.8 239.9L579.5 243.2L580.2 244.9L581 245.1L581.8 243.5L582.5 240L583.2 234.7L584 227.5L584.8 218.5L585.5 207.8L586.2 195.5L587 181.9L587.8 167.2L588.5 151.7L589.2 135.9L590 120.1L590.8 104.8L591.5 90.5L592.2 77.7L593 66.7L593.8 58.2L594.5 52.5L595.2 49.9L596 50.7L596.8 54.9L597.5 62.6L598.2 73.6L599 87.7L599.8 104.3L600.5 123L601.2 142.9L602 163.3L602.8 183.3L603.5 201.9L604.2 218.1L605 231.2L605.8 240.3L606.5 244.8L607.2 244.3L608 238.7L608.8 228L609.5 212.7L610.2 193.5L611 171.4L611.8 147.7L612.5 123.7L613.2 100.8L614 80.8L614.8 64.8L615.5 54.2L616.2 49.9L617 52.2L617.8 61.4L618.5 76.9L619.2 97.7L620 122.6L620.8 149.5L621.5 176.6L622.2 201.6L623 222.5L623.8 237.3L624.5 244.6L625.2 243.6L626 234.2L626.8 216.8L627.5 193.1L628.2 164.8L629 134.7L629.8 105.6L630.5 80.3L631.2 61.5L632 51.2L632.8 50.9L633.5 60.6L634.2 79.7L635 106.4L635.8 137.8L636.5 170.5L637.2 200.8L638 225.3L638.8 240.7L639.5 245.1L640.2 237.7L641 219.1L641.8 191.4L642.5 157.9L643.2 122.8L644 90.6L644.8 65.9L645.5 51.9L646.2 51.1L647 63.6L647.8 88.1L648.5 121.2L649.2 158.5L650 194.3L650.8 223.4L651.5 241.2L652.2 244.7L653 233L653.8 207.7L654.5 172.7L655.2 133.3L656 95.9L656.8 67L657.5 51.5L658.2 52.3L659 69.7L659.8 100.9L660.5 140.6L661.2 181.7L662 216.9L662.8 239.4L663.5 244.8L664.2 231.8L665 202.5L665.8 162.3L666.5 119L667.2 81.1L668 56.4L668.8 50.1L669.5 64L670.2 95.4L671 138L671.8 182.9L672.5 220.3L673.2 242L674 242.9L674.8 222.4L675.5 184.7L676.2 138.4L677 93.9L677.8 61.8L678.5 49.8L679.2 61.2L680 93.6L680.8 139.3L681.5 187.4L682.2 225.6L683 244.3L683.8 238.3L684.5 208.8L685.2 163.1L686 113.1L686.8 72L687.5 51L688.2 56.3L689 86.6L689.8 134.1L690.5 185.5L691.2 226.4L692 244.8L692.8 235.2L693.5 199.9L694.2 149L695 97.4"/>
  <path class="s1" d="M395 74.8L397.2 86.5L399.5 99.7L401.8 113.9L404 128.8L406.2 143.8L408.5 158.7L410.8 173.1L413 186.7L415.2 199.3L417.5 210.6L419.8 220.4L422 228.6L424.2 235.2L426.5 240.2L428.8 243.4L431 245L433.2 245L435.5 243.6L437.8 240.8L440 236.7L442.2 231.5L444.5 225.3L446.8 218.4L449 210.7L451.2 202.5L453.5 193.9L455.8 185.1L458 176.1L460.2 167.1L462.5 158.1L464.8 149.3L467 140.7L469.2 132.4L471.5 124.5L473.8 116.9L476 109.8L478.2 103.1L480.5 96.9L482.8 91.1L485 85.9L487.2 81L489.5 76.7L491.8 72.7L494 69.2L496.2 66.1L498.5 63.4L500.8 61L503 58.9L505.2 57.1L507.5 55.6L509.8 54.3L512 53.3L514.2 52.4L516.5 51.7L518.8 51.2L521 50.8L523.2 50.4L525.5 50.2L527.8 50L530 49.9L532.2 49.9L534.5 49.8L536.8 49.8L539 49.8L541.2 49.8L543.5 49.8L545.8 49.8L548 49.8L550.2 49.8L552.5 49.8L554.8 49.8L557 49.8L559.2 49.9L561.5 50L563.8 50.1L566 50.4L568.2 50.6L570.5 51L572.8 51.5L575 52.2L577.2 53L579.5 54L581.8 55.1L584 56.6L586.2 58.3L588.5 60.2L590.8 62.5L593 65.1L595.2 68.1L597.5 71.5L599.8 75.3L602 79.5L604.2 84.2L606.5 89.3L608.8 94.9L611 101L613.2 107.5L615.5 114.5L617.8 121.9L620 129.7L622.2 137.9L624.5 146.4L626.8 155.1L629 164.1L631.2 173.1L633.5 182.1L635.8 191L638 199.7L640.2 208L642.5 215.9L644.8 223.1L647 229.5L649.2 235.1L651.5 239.5L653.8 242.8L656 244.7L658.2 245.2L660.5 244.1L662.8 241.4L665 237.1L667.2 231L669.5 223.3L671.8 214L674 203.2L676.2 191.1L678.5 177.8L680.8 163.6L683 148.8L685.2 133.8L687.5 118.8L689.8 104.3L692 90.8L694.2 78.5"/>
  <path class="s1" d="M520 24H540"/>
  <text class="t2" x="546" y="28">ħ = 1</text>
  <path class="s2" d="M600 24H620"/>
  <text class="t2" x="626" y="28">ħ = 0.1</text>
</svg>
<figcaption>A one-parameter family of free-particle paths, $x(t) = x_{\text{cl}}(t) + a\sin(\pi t/T)$ with $m = T = 1$, whose action exceeds the classical value by $m\pi^2a^2/4T$. Near $a = 0$ the phase is stationary and neighbours add. Away from it the phase spins and neighbours cancel, and the surviving window shrinks as $\sqrt\hbar$ (blue 1, orange 0.1).</figcaption>
</figure>

For a sense of scale, take a 1 g ball thrown for 1 s. Moving the middle of its path by a nanometre changes the action by $m\pi^2a^2/4T \approx 2.5\times10^{-21}$ J s, about $2\times10^{13}\hbar$, so even that path has cancelled with its neighbours long before. For an electron over $10^{-13}$ s the same deviation costs only about $0.2\,\hbar$, and there is no meaningful single path.

### Time slicing

The measure $\mathcal{D}[x(t)]$ is defined by dividing $[t_i,t_f]$ into $N$ steps of length $\varepsilon = (t_f-t_i)/N$, inserting a resolution of the identity at each intermediate time, and taking $N\to\infty$:

$$
K = \lim_{N \to \infty} \left(\frac{m}{2\pi i\hbar\varepsilon}\right)^{N/2} \int \prod_{j=1}^{N-1} dx_j \; \exp\!\left(\frac{i}{\hbar}\sum_{j=1}^{N}\left[\frac{m(x_j-x_{j-1})^2}{2\varepsilon} - \varepsilon V(x_j)\right]\right),
$$

with $x_0 = x_i$ and $x_N = x_f$. Each factor $\sqrt{m/2\pi i\hbar\varepsilon}$ is the short-time free-particle normalization. The Trotter product formula $e^{-i(\hat T+\hat V)\varepsilon/\hbar} \approx e^{-i\hat T\varepsilon/\hbar}e^{-i\hat V\varepsilon/\hbar}$ is what makes this limit equal to the operator propagator.

### Exact propagators

Each slice is a Gaussian integral,

$$
\int_{-\infty}^{\infty} e^{-ax^2 + bx} \, dx = \sqrt{\frac{\pi}{a}} \, \exp\!\left(\frac{b^2}{4a}\right), \qquad \operatorname{Re} a \ge 0 ,
$$

and for $V = 0$ the chain of integrals collapses to the free propagator, with $T = t_f - t_i$:

$$
K_0(x_f,x_i;T) = \sqrt{\frac{m}{2\pi i\hbar T}} \, \exp\!\left(\frac{im(x_f-x_i)^2}{2\hbar T}\right) .
$$

For any action at most quadratic in $x$ and $\dot x$ the integral is Gaussian and $K = A(T)\,e^{iS_{\text{cl}}/\hbar}$, where $S_{\text{cl}}$ is the action of the classical path and the prefactor is given by the Van Vleck–Pauli–Morette determinant. For the harmonic oscillator this yields the Mehler kernel

$$
K_{\text{HO}}(x_f,x_i;T) = \sqrt{\frac{m\omega}{2\pi i\hbar \sin\omega T}}\,
\exp\!\left\{\frac{im\omega}{2\hbar\sin\omega T}\Big[(x_f^2 + x_i^2)\cos\omega T - 2x_f x_i\Big]\right\},
$$

which reduces to $K_0$ as $\omega\to 0$.

### Imaginary time and statistical mechanics

The substitution $t = -i\tau$ (a **Wick rotation**) turns the phase $e^{iS/\hbar}$ into a real weight $e^{-S_E/\hbar}$, with Euclidean action $S_E = \int_0^{\beta\hbar}\big[\tfrac{m}{2}\dot x^2 + V(x)\big]d\tau$. The trace of the imaginary-time propagator over periodic paths is the thermal partition function:

$$
Z = \operatorname{Tr}\, e^{-\beta \hat H} = \oint_{x(0)=x(\beta\hbar)} \mathcal{D}[x(\tau)]\; e^{-S_E[x]/\hbar} .
$$

A quantum particle at temperature $T$ maps to a classical closed polymer ("ring polymer") of length $\beta\hbar$. This isomorphism is the basis of path-integral Monte Carlo and ring-polymer molecular dynamics (see [Computational Methods](qm-computational-methods.html#quantum-monte-carlo)).

### Where the path integral is used

- **Semiclassics**: stationary-phase evaluation gives the WKB approximation, the Gutzwiller trace formula, and instanton expressions for tunnelling rates.
- **Field theory**: the formulation extends directly to fields, where it is the standard route to gauge-theory quantization, Feynman rules and the renormalization group (see [Quantum Field Theory](../quantum-field-theory.html)).
- **Numerics**: lattice QCD and path-integral Monte Carlo sample the Euclidean weight $e^{-S_E/\hbar}$ directly.

## Coherent and Squeezed States

Both families are built from the oscillator ladder operators $\hat a, \hat a^\dagger$ with $[\hat a,\hat a^\dagger] = 1$. It is convenient to use dimensionless **quadratures** $\hat X = (\hat a + \hat a^\dagger)/\sqrt 2$ and $\hat P = (\hat a - \hat a^\dagger)/(i\sqrt 2)$, so that $[\hat X,\hat P] = i$ and $\Delta X\,\Delta P \ge 1/2$; the physical position and momentum are $\hat x = \sqrt{\hbar/m\omega}\,\hat X$ and $\hat p = \sqrt{\hbar m\omega}\,\hat P$. For a mode of the electromagnetic field, $\hat X$ and $\hat P$ are the in-phase and out-of-phase field amplitudes.

### Coherent states

A **coherent state** $\lvert\alpha\rangle$, $\alpha\in\mathbb{C}$, is an eigenstate of the annihilation operator. It is the vacuum displaced in phase space:

$$
\hat{a}\lvert\alpha\rangle = \alpha\lvert\alpha\rangle, \qquad
\lvert\alpha\rangle = \hat D(\alpha)\lvert 0\rangle = e^{-\lvert\alpha\rvert^2/2} \sum_{n=0}^{\infty} \frac{\alpha^n}{\sqrt{n!}} \lvert n\rangle,
\qquad \hat D(\alpha) = e^{\alpha\hat a^\dagger - \alpha^*\hat a} .
$$

Properties:

- **Poissonian photon statistics**: $P(n) = e^{-\bar n}\,\bar n^{\,n}/n!$ with $\bar n = \lvert\alpha\rvert^2$ and variance $\Delta n^2 = \bar n$. This is the statistics of an ideal single-mode laser.
- **Minimum uncertainty with equal quadrature noise**: $\Delta X = \Delta P = 1/\sqrt 2$, the same as the vacuum. The mean values are $\langle\hat X\rangle = \sqrt2\,\operatorname{Re}\alpha$ and $\langle\hat P\rangle = \sqrt2\,\operatorname{Im}\alpha$.
- **Non-orthogonal and overcomplete**:
  $$
  \lvert\langle\alpha\vert\beta\rangle\rvert^2 = e^{-\lvert\alpha - \beta\rvert^2}, \qquad \frac{1}{\pi}\int \lvert\alpha\rangle\langle\alpha\rvert \, d^2\alpha = \mathbb{1} .
  $$
  The overcomplete resolution of the identity is the starting point of the Glauber–Sudarshan $P$ and Husimi $Q$ phase-space representations.
- **Classical motion without spreading**: under $\hat H = \hbar\omega(\hat a^\dagger\hat a + \tfrac12)$,
  $$
  \lvert\alpha(t)\rangle = e^{-i\omega t/2}\,\lvert\alpha e^{-i\omega t}\rangle ,
  $$
  so the state remains coherent and its centre follows the classical trajectory. A classical current driving the field mode produces exactly such a displacement, which is why coherent states describe classical light.

### Squeezed states

A **squeezed state** redistributes quantum noise between the quadratures, reducing one below the vacuum level at the cost of increasing the other. It is generated by the **squeeze operator**

$$
\hat{S}(\xi) = \exp\!\left[\frac{1}{2}\left(\xi^*\hat{a}^2 - \xi\,\hat{a}^{\dagger 2}\right)\right], \qquad \xi = r e^{i\theta} ,
$$

which is produced physically by a degenerate parametric process (a pump photon at $2\omega$ splitting into two photons at $\omega$). The squeezed vacuum is $\lvert\xi\rangle = \hat S(\xi)\lvert 0\rangle$; a displaced squeezed state is $\hat D(\alpha)\hat S(\xi)\lvert 0\rangle$. For real $\xi = r$,

$$
\Delta X = \frac{e^{-r}}{\sqrt 2}, \qquad \Delta P = \frac{e^{+r}}{\sqrt 2}, \qquad \Delta X\,\Delta P = \frac{1}{2} .
$$

Squeezing is usually quoted in decibels of noise-power reduction, $10\log_{10}e^{2r} \approx 8.7\,r$ dB. Because $\hat a^{\dagger 2}$ creates photons in pairs, squeezed vacuum contains only even photon numbers, with mean $\bar n = \sinh^2 r$.

**Applications.** A measurement of the squeezed quadrature has sub-vacuum noise, which beats the **standard quantum limit** set by vacuum fluctuations. Gravitational-wave detectors inject squeezed vacuum into the interferometer's output port. Since the fourth observing run (O4, 2023), both LIGO detectors use **frequency-dependent squeezing**: a 300 m filter cavity rotates the squeezing angle with frequency, reducing shot noise at high frequencies without adding radiation-pressure noise at low frequencies. The reported reductions were 4.0 dB (Hanford) and 5.8 dB (Livingston) near 1 kHz ([Ganapathy et al., *Phys. Rev. X* 13, 041021 (2023)](https://journals.aps.org/prx/abstract/10.1103/PhysRevX.13.041021)). Squeezed states are also the resource for continuous-variable quantum information and for Gaussian boson sampling.

<figure class="fig">
<svg viewBox="0 0 720 300" role="img" aria-label="Uncertainty contours in phase space: vacuum, coherent, squeezed">
  <path class="axis" d="M40 215L684.4 215"/>
  <path class="head" d="M690 215L682.7 218.3L682.7 211.7Z"/>
  <path class="axis" d="M170 285L170 23.6"/>
  <path class="head" d="M170 18L173.3 25.3L166.7 25.3Z"/>
  <text class="ti" x="694" y="235" text-anchor="end">X</text>
  <text class="ti" x="182" y="30">P</text>
  <circle class="w1" cx="170" cy="215" r="34"/>
  <text x="80" y="262">vacuum</text>
  <path class="edge dash" d="M170 215L367.1 109.6"/>
  <path class="head" d="M372 107L367.1 113.3L364 107.6Z"/>
  <circle class="w1" cx="395" cy="95" r="34"/>
  <text x="442" y="82">coherent |α⟩</text>
  <text class="ti" x="228" y="150">D(α)</text>
  <ellipse class="w2" cx="560" cy="180" rx="15.3" ry="75.6"/>
  <text x="586" y="160">squeezed, r = 0.8</text>
  <text class="t2" x="586" y="180">7 dB below vacuum in X</text>
</svg>
<figcaption>One-standard-deviation contours, to scale. Displacement moves the vacuum disc without changing it. Squeezing by $r = 0.8$ narrows one quadrature by $e^{-0.8} = 0.45$ and stretches the other by 2.2, at constant area.</figcaption>
</figure>

### Phase-space representation: the Wigner function

The **Wigner function** represents any state as a real quasi-probability distribution on phase space:

$$
W(x,p) = \frac{1}{\pi\hbar}\int_{-\infty}^{\infty} \langle x + y\vert\hat\rho\vert x - y\rangle\, e^{-2ipy/\hbar}\, dy .
$$

Its marginals are the true position and momentum distributions, $\int W\,dp = \langle x\vert\hat\rho\vert x\rangle$ and $\int W\,dx = \langle p\vert\hat\rho\vert p\rangle$, and expectation values of symmetrically ordered operators are phase-space averages. Unlike a probability density, $W$ can be negative.

- The vacuum, coherent states and squeezed states have **Gaussian** Wigner functions: a circle of radius set by the vacuum noise, the same circle displaced to $\alpha$, and an ellipse.
- Number states are not Gaussian: $W_{\lvert n\rangle}(0,0) = (-1)^n/(\pi\hbar)$, so every odd Fock state is negative at the origin.
- **Hudson's theorem**: a pure state has a non-negative Wigner function if and only if it is Gaussian.

Wigner negativity is used as a marker of non-classicality. Gaussian states and Gaussian operations alone can be simulated efficiently on a classical computer, so non-Gaussian resources (Fock states, cat states, GKP states, photon-number measurement) are required for a quantum advantage in continuous-variable systems.

{% include lab.html id="wigner" title="Wigner functions and loss" caption="The opening state is a superposition of two coherent states. The two blobs would also be there for a coin toss between them; the striped region in the middle, where W goes negative, is the superposition. Lose 10 percent of the photons and more than half the stripe contrast is gone, while the blobs have barely moved. Make the separation smaller and the fringes survive longer. The coherent state, by contrast, stays pure at any loss." %}

The lab shows decoherence in its sharpest form. A cat state with peaks at $\pm x_0$ keeps its fringes only by the factor $e^{-x_0^2(1-\eta)}$ when a fraction $1-\eta$ of the photons is lost. With $x_0 = 3$, losing a tenth of the light leaves 41% of the fringe contrast, and losing half leaves 1%. The exponent is twice the average number of lost photons, so once about one photon has been lost, the environment can tell the two branches apart.

## Relativistic Quantum Mechanics

The Schrödinger equation is first order in time and second order in space, so it cannot be Lorentz covariant. Relativistic single-particle wave equations were the historical bridge to quantum field theory. Their difficulties (negative-energy solutions, the absence of a consistent single-particle probability interpretation, and particle creation at energies of order $mc^2$) are resolved only by reinterpreting the wave function as a quantum field; see [Research Frontiers](qm-research-frontiers.html#second-quantization) and [Quantum Field Theory](../quantum-field-theory.html). The conventions below use the metric $g^{\mu\nu} = \operatorname{diag}(+1,-1,-1,-1)$ and $\partial_\mu = (\partial_t/c, \nabla)$.

### Klein–Gordon equation

Applying $E \to i\hbar\,\partial_t$ and $\mathbf{p} \to -i\hbar\nabla$ to $E^2 = (pc)^2 + (mc^2)^2$ gives

$$
\left(\Box + \frac{m^2 c^2}{\hbar^2}\right)\phi = 0, \qquad \Box \equiv \frac{1}{c^2}\frac{\partial^2}{\partial t^2} - \nabla^2 .
$$

It describes spin-0 particles (pions, the Higgs boson) once $\phi$ is treated as a field. As a single-particle equation it fails: being second order in time, its conserved density

$$
\rho = \frac{i\hbar}{2mc^2}\left(\phi^*\frac{\partial\phi}{\partial t} - \phi\frac{\partial\phi^*}{\partial t}\right)
$$

is not positive definite, and solutions with $E = -\sqrt{(pc)^2 + (mc^2)^2}$ are unavoidable. In field theory $\rho$ becomes a charge density, which is naturally allowed to take either sign (particles versus antiparticles).

### Dirac equation

Dirac (1928) sought an equation first order in both time and space. This requires a four-component **spinor** $\psi$ and four $4\times4$ matrices $\gamma^\mu$:

$$
\left(i\gamma^\mu \partial_\mu - \frac{mc}{\hbar}\right)\psi = 0,
\qquad
\{\gamma^\mu, \gamma^\nu\} = 2 g^{\mu\nu}\,\mathbb{1} .
$$

The **Clifford algebra** relation guarantees that applying the Dirac operator twice gives the Klein–Gordon equation for every component, so each solution satisfies the relativistic energy–momentum relation. The conserved density $\psi^\dagger\psi$ is positive definite. Written in Hamiltonian form, $i\hbar\,\partial_t\psi = \big(c\,\boldsymbol{\alpha}\cdot\hat{\mathbf p} + \beta mc^2\big)\psi$ with $\beta = \gamma^0$ and $\alpha^i = \gamma^0\gamma^i$.

### Consequences

- **Spin 1/2 is built in.** The four-component structure carries two spin states and, with minimal coupling $\hat{\mathbf p} \to \hat{\mathbf p} - q\mathbf A$, the non-relativistic limit is the Pauli equation with gyromagnetic ratio $g = 2$. The small measured deviation, $a_e = (g-2)/2 \approx 0.00116$, comes from QED radiative corrections; the electron value $g/2 = 1.001\,159\,652\,180\,59(13)$ was measured to 0.13 parts per trillion in 2023 (Fan et al., *Phys. Rev. Lett.* 130, 071801).
- **Hydrogen fine structure.** The Dirac equation with a Coulomb potential is exactly solvable. With $\alpha$ the fine-structure constant,
  $$
  E_{nj} = mc^2\left[1 + \left(\frac{\alpha}{n - \left(j+\frac{1}{2}\right) + \sqrt{\left(j+\frac{1}{2}\right)^2 - \alpha^2}}\right)^{2}\right]^{-1/2} .
  $$
  Levels depend only on $n$ and $j$, so $2S_{1/2}$ and $2P_{1/2}$ are degenerate. The measured splitting between them (the **Lamb shift**, 1947) is a QED effect beyond the Dirac equation.
- **Antiparticles.** Negative-energy solutions cannot be discarded, because interactions would drive transitions into them. Dirac's hole theory, and later the field-theoretic reinterpretation of negative-frequency modes, predicted the **positron**, observed by Anderson in 1932.
- **Relativistic single-particle anomalies.** Zitterbewegung (a trembling motion at frequency $2mc^2/\hbar$) and the Klein paradox (unexpected transmission through a potential step higher than $2mc^2$) are signs that the single-particle picture is incomplete; both are explained by pair creation in QFT. Low-energy Dirac equations reappear in condensed matter as effective descriptions of graphene and topological insulators.

## Further Reading

- R. de la Madrid, "The role of the rigged Hilbert space in quantum mechanics," *Eur. J. Phys.* 26, 287 (2005), [arXiv:quant-ph/0502053](https://arxiv.org/abs/quant-ph/0502053).
- M. A. Nielsen and I. L. Chuang, *Quantum Computation and Quantum Information* (Cambridge), chapters 2 and 8 for density operators, POVMs and channels.
- H.-P. Breuer and F. Petruccione, *The Theory of Open Quantum Systems* (Oxford).
- D. A. Lidar, "Lecture Notes on the Theory of Open Quantum Systems," [arXiv:1902.00967](https://arxiv.org/abs/1902.00967).
- R. P. Feynman and A. R. Hibbs, *Quantum Mechanics and Path Integrals* (emended edition, Dover).
- C. Gerry and P. Knight, *Introductory Quantum Optics* (Cambridge), for coherent, squeezed and Wigner-function material.
- J. J. Sakurai and J. Napolitano, *Modern Quantum Mechanics*, chapter 8, for relativistic quantum mechanics.

## See also

- [States, Operators & Dynamics](formalism.html): the working formalism these constructions extend.
- [The Physics of Qubits](qm-computing.html): density matrices and channels applied to real devices.
- [Computational Methods](qm-computational-methods.html): numerical Lindblad propagation and path-integral Monte Carlo.
- [Quantum Field Theory](../quantum-field-theory.html): second quantization and the path integral for fields.
- [Statistical Mechanics](../statistical-mechanics/): partition functions and the imaginary-time formalism.
