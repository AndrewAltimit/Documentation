---
layout: docs
title: "QFT: Canonical Quantization"
permalink: /docs/physics/qft-quantization.html
description: "How a classical field becomes a theory of particles: the scalar, Dirac and Maxwell fields, their propagators, and why causality requires antiparticles."
---

**Canonical quantization** treats the value of a field at each point of space as a coordinate, defines its conjugate momentum, and imposes the commutation relations of ordinary quantum mechanics. For a free field the result is one harmonic oscillator per momentum mode, and the quanta of those oscillators are the particles. This page does that for spin 0 (Klein-Gordon), spin 1/2 (Dirac) and spin 1 (Maxwell), and derives the propagator of each, which are the lines of every Feynman diagram.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 330" role="img" aria-label="A field profile, its decomposition into three Fourier modes, and the evenly spaced energy ladder of each mode with quanta occupying some of them">
  <text class="th" x="110" y="24" text-anchor="middle">field φ(x)</text>
  <text class="th" x="360" y="24" text-anchor="middle">modes</text>
  <text class="th" x="605" y="24" text-anchor="middle">energy ladders</text>
  <path class="axis" d="M20 170L200 170"/>
  <path class="grid" d="M25.6 170L25.6 131"/>
  <path class="grid" d="M36.9 170L36.9 145.1"/>
  <path class="grid" d="M48.1 170L48.1 144.2"/>
  <path class="grid" d="M59.4 170L59.4 142.4"/>
  <path class="grid" d="M70.6 170L70.6 162.1"/>
  <path class="grid" d="M81.9 170L81.9 178.3"/>
  <path class="grid" d="M93.1 170L93.1 163.9"/>
  <path class="grid" d="M104.4 170L104.4 147.6"/>
  <path class="grid" d="M115.6 170L115.6 165.6"/>
  <path class="grid" d="M126.9 170L126.9 196.6"/>
  <path class="grid" d="M138.1 170L138.1 204.7"/>
  <path class="grid" d="M149.4 170L149.4 202.7"/>
  <path class="grid" d="M160.6 170L160.6 213.1"/>
  <path class="grid" d="M171.9 170L171.9 212.2"/>
  <path class="grid" d="M183.1 170L183.1 175.4"/>
  <path class="grid" d="M194.4 170L194.4 135.1"/>
  <path class="sa" d="M20 128.3L22 128.3L24 129.5L26.1 131.5L28.1 134.1L30.1 137L32.1 139.8L34.2 142.4L36.2 144.5L38.2 146L40.2 146.8L42.2 146.9L44.3 146.3L46.3 145.3L48.3 144.1L50.3 142.8L52.4 141.7L54.4 141L56.4 141L58.4 141.8L60.4 143.4L62.5 145.8L64.5 149.1L66.5 153L68.5 157.4L70.6 162L72.6 166.4L74.6 170.5L76.6 174L78.7 176.5L80.7 178L82.7 178.3L84.7 177.4L86.7 175.4L88.8 172.4L90.8 168.7L92.8 164.5L94.8 160.2L96.9 156.1L98.9 152.5L100.9 149.7L102.9 148L104.9 147.6L107 148.5L109 150.7L111 154.1L113 158.6L115.1 164L117.1 169.9L119.1 176L121.1 182.1L123.1 187.8L125.2 192.9L127.2 197.2L129.2 200.5L131.2 202.9L133.3 204.3L135.3 204.9L137.3 204.9L139.3 204.4L141.3 203.6L143.4 202.9L145.4 202.4L147.4 202.3L149.4 202.7L151.5 203.8L153.5 205.3L155.5 207.3L157.5 209.6L159.6 211.9L161.6 214L163.6 215.7L165.6 216.5L167.6 216.4L169.7 215.1L171.7 212.5L173.7 208.5L175.7 203.2L177.8 196.7L179.8 189.2L181.8 181L183.8 172.5L185.8 163.9L187.9 155.7L189.9 148.1L191.9 141.5L193.9 136.1L196 132.1L198 129.5L200 128.3"/>
  <circle class="fa" cx="25.6" cy="131" r="3.4"/>
  <circle class="fa" cx="36.9" cy="145.1" r="3.4"/>
  <circle class="fa" cx="48.1" cy="144.2" r="3.4"/>
  <circle class="fa" cx="59.4" cy="142.4" r="3.4"/>
  <circle class="fa" cx="70.6" cy="162.1" r="3.4"/>
  <circle class="fa" cx="81.9" cy="178.3" r="3.4"/>
  <circle class="fa" cx="93.1" cy="163.9" r="3.4"/>
  <circle class="fa" cx="104.4" cy="147.6" r="3.4"/>
  <circle class="fa" cx="115.6" cy="165.6" r="3.4"/>
  <circle class="fa" cx="126.9" cy="196.6" r="3.4"/>
  <circle class="fa" cx="138.1" cy="204.7" r="3.4"/>
  <circle class="fa" cx="149.4" cy="202.7" r="3.4"/>
  <circle class="fa" cx="160.6" cy="213.1" r="3.4"/>
  <circle class="fa" cx="171.9" cy="212.2" r="3.4"/>
  <circle class="fa" cx="183.1" cy="175.4" r="3.4"/>
  <circle class="fa" cx="194.4" cy="135.1" r="3.4"/>
  <text class="t2" x="110" y="255" text-anchor="middle">one variable per point,</text>
  <text class="t2" x="110" y="272" text-anchor="middle">coupled to its neighbours</text>
  <path class="edge" d="M212 170L241 170"/>
  <path class="head" d="M247 170L236.2 173.6L236.2 166.4Z"/>
  <path class="grid" d="M262 75L442 75"/>
  <path class="s1" d="M262 64.1L263.5 62.8L265 61.4L266.5 60.2L268.1 58.9L269.6 57.7L271.1 56.6L272.6 55.5L274.1 54.5L275.6 53.5L277.1 52.6L278.6 51.7L280.2 50.9L281.7 50.2L283.2 49.6L284.7 49L286.2 48.5L287.7 48L289.2 47.7L290.7 47.4L292.3 47.2L293.8 47.1L295.3 47L296.8 47L298.3 47.1L299.8 47.3L301.3 47.6L302.8 47.9L304.4 48.3L305.9 48.8L307.4 49.4L308.9 50L310.4 50.7L311.9 51.5L313.4 52.3L314.9 53.2L316.5 54.1L318 55.1L319.5 56.2L321 57.3L322.5 58.5L324 59.7L325.5 61L327 62.3L328.6 63.6L330.1 65L331.6 66.4L333.1 67.8L334.6 69.2L336.1 70.7L337.6 72.2L339.1 73.6L340.7 75.1L342.2 76.6L343.7 78.1L345.2 79.5L346.7 81L348.2 82.4L349.7 83.8L351.2 85.2L352.8 86.6L354.3 87.9L355.8 89.2L357.3 90.5L358.8 91.7L360.3 92.8L361.8 93.9L363.3 95L364.9 96L366.4 97L367.9 97.8L369.4 98.7L370.9 99.4L372.4 100.1L373.9 100.7L375.4 101.3L377 101.8L378.5 102.2L380 102.5L381.5 102.7L383 102.9L384.5 103L386 103L387.5 102.9L389.1 102.8L390.6 102.6L392.1 102.3L393.6 101.9L395.1 101.5L396.6 100.9L398.1 100.3L399.6 99.7L401.2 98.9L402.7 98.1L404.2 97.3L405.7 96.4L407.2 95.4L408.7 94.3L410.2 93.2L411.7 92.1L413.3 90.9L414.8 89.6L416.3 88.4L417.8 87L419.3 85.7L420.8 84.3L422.3 82.9L423.8 81.5L425.4 80L426.9 78.6L428.4 77.1L429.9 75.6L431.4 74.1L432.9 72.7L434.4 71.2L435.9 69.7L437.5 68.3L439 66.9L440.5 65.5L442 64.1"/>
  <text class="ti" x="452" y="80">k<tspan dy="4" font-size="12">1</tspan></text>
  <path class="edge" d="M478 75L503 75"/>
  <path class="head" d="M509 75L498.2 78.6L498.2 71.4Z"/>
  <path class="axis" d="M530 109L610 109"/>
  <path class="axis" d="M530 95.8L610 95.8"/>
  <path class="axis" d="M530 82.7L610 82.7"/>
  <circle class="f1" cx="562" cy="82.7" r="5"/>
  <circle class="f1" cx="578" cy="82.7" r="5"/>
  <path class="axis" d="M530 69.5L610 69.5"/>
  <path class="axis" d="M530 56.4L610 56.4"/>
  <text class="t2" x="625" y="106.4">spacing ω<tspan dy="4" font-size="12">1</tspan></text>
  <text class="t2" x="625" y="124.4">n = 2</text>
  <path class="grid" d="M262 170L442 170"/>
  <path class="s2" d="M262 152.7L263.5 152.2L265 152L266.5 152L268.1 152.2L269.6 152.6L271.1 153.2L272.6 153.9L274.1 154.9L275.6 156L277.1 157.3L278.6 158.7L280.2 160.2L281.7 161.9L283.2 163.6L284.7 165.4L286.2 167.3L287.7 169.2L289.2 171.1L290.7 173L292.3 174.8L293.8 176.6L295.3 178.3L296.8 180L298.3 181.5L299.8 182.9L301.3 184.1L302.8 185.2L304.4 186.2L305.9 186.9L307.4 187.5L308.9 187.8L310.4 188L311.9 188L313.4 187.7L314.9 187.3L316.5 186.7L318 185.8L319.5 184.9L321 183.7L322.5 182.4L324 180.9L325.5 179.4L327 177.7L328.6 175.9L330.1 174.1L331.6 172.3L333.1 170.4L334.6 168.5L336.1 166.6L337.6 164.7L339.1 163L340.7 161.2L342.2 159.6L343.7 158.1L345.2 156.8L346.7 155.6L348.2 154.5L349.7 153.6L351.2 152.9L352.8 152.4L354.3 152.1L355.8 152L357.3 152.1L358.8 152.4L360.3 152.9L361.8 153.5L363.3 154.4L364.9 155.4L366.4 156.6L367.9 158L369.4 159.4L370.9 161L372.4 162.7L373.9 164.5L375.4 166.3L377 168.2L378.5 170.1L380 172L381.5 173.9L383 175.7L384.5 177.5L386 179.2L387.5 180.7L389.1 182.2L390.6 183.5L392.1 184.7L393.6 185.7L395.1 186.6L396.6 187.2L398.1 187.7L399.6 187.9L401.2 188L402.7 187.9L404.2 187.5L405.7 187L407.2 186.3L408.7 185.4L410.2 184.3L411.7 183.1L413.3 181.7L414.8 180.2L416.3 178.6L417.8 176.8L419.3 175L420.8 173.2L422.3 171.3L423.8 169.4L425.4 167.5L426.9 165.7L428.4 163.8L429.9 162.1L431.4 160.4L432.9 158.9L434.4 157.4L435.9 156.2L437.5 155L439 154.1L440.5 153.3L442 152.7"/>
  <text class="ti" x="452" y="175">k<tspan dy="4" font-size="12">2</tspan></text>
  <path class="edge" d="M478 170L503 170"/>
  <path class="head" d="M509 170L498.2 173.6L498.2 166.4Z"/>
  <path class="axis" d="M530 204L610 204"/>
  <path class="axis" d="M530 184.7L610 184.7"/>
  <circle class="f2" cx="570" cy="184.7" r="5"/>
  <path class="axis" d="M530 165.4L610 165.4"/>
  <path class="axis" d="M530 146.2L610 146.2"/>
  <text class="t2" x="625" y="198.4">spacing ω<tspan dy="4" font-size="12">2</tspan></text>
  <text class="t2" x="625" y="216.4">n = 1</text>
  <path class="grid" d="M262 265L442 265"/>
  <path class="s3" d="M262 255.3L263.5 257L265 259L266.5 261.4L268.1 263.8L269.6 266.4L271.1 268.8L272.6 271.1L274.1 273.2L275.6 274.8L277.1 276.1L278.6 276.8L280.2 277L281.7 276.7L283.2 275.8L284.7 274.5L286.2 272.8L287.7 270.7L289.2 268.3L290.7 265.8L292.3 263.3L293.8 260.9L295.3 258.6L296.8 256.6L298.3 255L299.8 253.8L301.3 253.2L302.8 253L304.4 253.4L305.9 254.3L307.4 255.7L308.9 257.5L310.4 259.6L311.9 262L313.4 264.5L314.9 267L316.5 269.4L318 271.7L319.5 273.6L321 275.2L322.5 276.3L324 276.9L325.5 277L327 276.5L328.6 275.5L330.1 274.1L331.6 272.3L333.1 270.1L334.6 267.7L336.1 265.2L337.6 262.7L339.1 260.3L340.7 258.1L342.2 256.2L343.7 254.7L345.2 253.6L346.7 253.1L348.2 253.1L349.7 253.6L351.2 254.6L352.8 256.1L354.3 258L355.8 260.2L357.3 262.6L358.8 265.1L360.3 267.6L361.8 270L363.3 272.2L364.9 274L366.4 275.5L367.9 276.5L369.4 277L370.9 276.9L372.4 276.3L373.9 275.2L375.4 273.7L377 271.8L378.5 269.5L380 267.1L381.5 264.6L383 262.1L384.5 259.7L386 257.6L387.5 255.8L389.1 254.4L390.6 253.4L392.1 253L393.6 253.1L395.1 253.8L396.6 254.9L398.1 256.5L399.6 258.5L401.2 260.8L402.7 263.2L404.2 265.7L405.7 268.2L407.2 270.6L408.7 272.7L410.2 274.4L411.7 275.8L413.3 276.7L414.8 277L416.3 276.8L417.8 276.1L419.3 274.9L420.8 273.2L422.3 271.2L423.8 268.9L425.4 266.5L426.9 263.9L428.4 261.5L429.9 259.1L431.4 257.1L432.9 255.4L434.4 254.1L435.9 253.3L437.5 253L439 253.3L440.5 254L442 255.3"/>
  <text class="ti" x="452" y="270">k<tspan dy="4" font-size="12">3</tspan></text>
  <path class="edge" d="M478 265L503 265"/>
  <path class="head" d="M509 265L498.2 268.6L498.2 261.4Z"/>
  <path class="axis" d="M530 299L610 299"/>
  <path class="axis" d="M530 264.9L610 264.9"/>
  <circle class="f3" cx="570" cy="264.9" r="5"/>
  <path class="axis" d="M530 230.7L610 230.7"/>
  <text class="t2" x="625" y="285.9">spacing ω<tspan dy="4" font-size="12">3</tspan></text>
  <text class="t2" x="625" y="303.9">n = 1</text>
  <text class="t2" x="360" y="318" text-anchor="middle">independent oscillators: ω² = k² + m²</text>
</svg>
<figcaption>Quantizing a free field in one step per column. A field has a value at every point (left). In Fourier space it is a set of independent oscillators, one per wavenumber (middle). Each oscillator has equally spaced levels (right), and being on the $n$-th level means there are $n$ particles with that momentum, each of energy $\omega_k$. The state drawn holds four particles.</figcaption>
</figure>

The [path integral](./qft-methods.html#the-path-integral-formulation) is an equivalent route to the same results.

**Conventions.** Natural units $\hbar = c = 1$. The metric is mostly-minus, $g_{\mu\nu} = \mathrm{diag}(+1,-1,-1,-1)$, so a particle on shell has $p^2 = E^2 - \mathbf{p}^2 = m^2$. These are the conventions of Peskin & Schroeder, Schwartz and most particle-physics texts. Srednicki and many GR-adjacent texts use the mostly-plus metric, which flips the sign of $p^2$ and of every propagator denominator.

## The Canonical Framework

Start from a local Lagrangian density $\mathcal{L}(\phi, \partial_\mu\phi)$ with action $S = \int d^4x\,\mathcal{L}$. The field $\phi(\mathbf{x})$ plays the role of a generalized coordinate $q_i$, with the continuous label $\mathbf{x}$ replacing the discrete index $i$. The conjugate momentum density and the Hamiltonian follow the usual Legendre construction:

$$\pi(\mathbf{x}) = \frac{\partial \mathcal{L}}{\partial \dot{\phi}(\mathbf{x})}, \qquad \mathcal{H} = \pi\dot{\phi} - \mathcal{L}, \qquad H = \int d^3x\, \mathcal{H}.$$

Quantization promotes $\phi$ and $\pi$ to operators and imposes the **equal-time canonical commutation relations**, the continuum version of $[q_i, p_j] = i\delta_{ij}$:

$$[\phi(\mathbf{x}, t), \pi(\mathbf{y}, t)] = i\,\delta^3(\mathbf{x} - \mathbf{y}), \qquad [\phi(\mathbf{x}, t), \phi(\mathbf{y}, t)] = [\pi(\mathbf{x}, t), \pi(\mathbf{y}, t)] = 0.$$

The operators are in the Heisenberg picture: they evolve by $\phi(x) = e^{iHt}\phi(\mathbf{x},0)e^{-iHt}$, so the field operator satisfies the classical equation of motion. Singling out a time coordinate makes the procedure look non-covariant. Lorentz invariance of the final theory has to be checked, and for the free fields below it holds.

## The Real Scalar Field

The simplest field describes a neutral spin-0 particle. It has no spinor or vector indices, so it shows the formalism without extra bookkeeping.

### Lagrangian and the Klein-Gordon equation

$$\mathcal{L} = \frac{1}{2}\partial_\mu\phi\,\partial^\mu\phi - \frac{1}{2}m^2\phi^2$$

The Euler-Lagrange equation is the **Klein-Gordon equation**

$$(\Box + m^2)\phi = 0, \qquad \Box = \partial_\mu\partial^\mu = \partial_t^2 - \nabla^2.$$

Plane waves $e^{\mp ik\cdot x}$ solve it when $k^2 = m^2$, that is, $k^0 = \pm\omega_k$ with $\omega_k = \sqrt{\mathbf{k}^2 + m^2}$. The conjugate momentum is $\pi = \dot\phi$ and the Hamiltonian density is $\mathcal{H} = \tfrac{1}{2}\pi^2 + \tfrac{1}{2}(\nabla\phi)^2 + \tfrac{1}{2}m^2\phi^2$.

As a single-particle wave equation, Klein-Gordon has negative-energy solutions and a conserved density $i(\phi^\ast\dot\phi - \dot\phi^\ast\phi)$ that is not positive, so it cannot be a probability density. Both problems go away once $\phi$ is read as a quantum field and not as a wavefunction. The negative-frequency solutions then multiply creation operators, and the conserved current becomes a charge density.

### Mode expansion and ladder operators

In momentum space the Klein-Gordon equation is $\ddot\phi_{\mathbf{k}} = -\omega_k^2\,\phi_{\mathbf{k}}$: every mode is a harmonic oscillator of frequency $\omega_k$, with no coupling to the others. The rest is the oscillator algebra of elementary quantum mechanics, done once per $\mathbf{k}$. Expanding the field in plane waves and imposing the canonical commutators gives

$$\phi(x) = \int \frac{d^3k}{(2\pi)^3}\,\frac{1}{\sqrt{2\omega_k}} \left(a_{\mathbf{k}}\, e^{-ik\cdot x} + a^\dagger_{\mathbf{k}}\, e^{ik\cdot x}\right)\bigg|_{k^0 = \omega_k},$$

with the ladder operators obeying

$$[a_{\mathbf{k}}, a^\dagger_{\mathbf{k}'}] = (2\pi)^3\,\delta^3(\mathbf{k} - \mathbf{k}'), \qquad [a_{\mathbf{k}}, a_{\mathbf{k}'}] = [a^\dagger_{\mathbf{k}}, a^\dagger_{\mathbf{k}'}] = 0.$$

Because $\phi$ is Hermitian, the same operator $a_{\mathbf{k}}$ appears in the positive-frequency part and its adjoint in the negative-frequency part. Different textbooks put the factors of $2\pi$ and $2\omega$ in different places. This normalization follows Peskin & Schroeder.

**Checking the commutator.** At $t = 0$ the momentum is $\pi(\mathbf{y}) = \int \frac{d^3k}{(2\pi)^3}(-i)\sqrt{\omega_k/2}\,\big(a_{\mathbf{k}} e^{i\mathbf{k}\cdot\mathbf{y}} - a^\dagger_{\mathbf{k}} e^{-i\mathbf{k}\cdot\mathbf{y}}\big)$. In $[\phi(\mathbf{x}), \pi(\mathbf{y})]$ only the $[a, a^\dagger]$ and $[a^\dagger, a]$ terms survive, and the frequency factors combine to $\tfrac{1}{\sqrt{2\omega}}\sqrt{\tfrac{\omega}{2}} = \tfrac{1}{2}$:

$$[\phi(\mathbf{x}), \pi(\mathbf{y})] = \int \frac{d^3k}{(2\pi)^3}\,\frac{i}{2}\left(e^{i\mathbf{k}\cdot(\mathbf{x}-\mathbf{y})} + e^{-i\mathbf{k}\cdot(\mathbf{x}-\mathbf{y})}\right) = i\,\delta^3(\mathbf{x}-\mathbf{y}).$$

Running this calculation backwards is how the ladder commutators are derived.

### Hamiltonian, momentum and Fock space

Substituting the expansion into $H$ and $\mathbf{P} = -\int d^3x\,\pi\nabla\phi$ gives a sum of independent oscillators:

$$H = \int \frac{d^3k}{(2\pi)^3}\,\omega_k\left(a^\dagger_{\mathbf{k}} a_{\mathbf{k}} + \tfrac{1}{2}[a_{\mathbf{k}}, a^\dagger_{\mathbf{k}}]\right), \qquad \mathbf{P} = \int \frac{d^3k}{(2\pi)^3}\,\mathbf{k}\,a^\dagger_{\mathbf{k}} a_{\mathbf{k}}.$$

So $a^\dagger_{\mathbf{k}}$ creates a quantum carrying energy $\omega_k$ and momentum $\mathbf{k}$, which is a relativistic particle of mass $m$. The Hilbert space is the **Fock space** spanned by products of creation operators acting on the vacuum:

$$|\mathbf{k}_1, \ldots, \mathbf{k}_n\rangle \propto a^\dagger_{\mathbf{k}_1}\cdots a^\dagger_{\mathbf{k}_n}|0\rangle.$$

Because the $a^\dagger$ commute, these states are automatically symmetric under exchange. Bose statistics follows from the field theory; it does not have to be postulated as in many-particle quantum mechanics. The number operator $N = \int \frac{d^3k}{(2\pi)^3} a^\dagger_{\mathbf{k}} a_{\mathbf{k}}$ commutes with the free $H$. Particle number is conserved only because the theory is free; interactions break it.

**Relativistic normalization.** One-particle states are usually normalized as $|\mathbf{p}\rangle = \sqrt{2E_p}\,a^\dagger_{\mathbf{p}}|0\rangle$, which gives

$$\langle \mathbf{p}|\mathbf{q}\rangle = 2E_p\,(2\pi)^3\,\delta^3(\mathbf{p}-\mathbf{q}), \qquad \mathbb{1}_{\text{1-particle}} = \int \frac{d^3p}{(2\pi)^3}\,\frac{1}{2E_p}\,|\mathbf{p}\rangle\langle\mathbf{p}|.$$

Both $2E_p\,\delta^3(\mathbf{p}-\mathbf{q})$ and the measure $d^3p/(2E_p)$ are Lorentz invariant, because $d^3p/(2E_p) = d^4p\,\delta(p^2 - m^2)\,\theta(p^0)$. The factors of $2E$ that appear in cross-section formulas come from this normalization.

### The vacuum and normal ordering

The vacuum $|0\rangle$ is defined by $a_{\mathbf{k}}|0\rangle = 0$ for every $\mathbf{k}$. Its energy is the sum of the zero-point energies of all the oscillators:

$$E_0 = \langle 0|H|0\rangle = \int d^3x \int \frac{d^3k}{(2\pi)^3}\,\frac{\omega_k}{2}.$$

This diverges twice over. The $\int d^3x$ is an infrared divergence (infinite volume, so the meaningful quantity is an energy density). The $\int d^3k$ is an ultraviolet divergence. Only energy differences are measurable in a theory without gravity, so the constant is removed by **normal ordering**: $:\!H\!:$ puts every annihilation operator to the right, and

$$:\!H\!: \; = \int \frac{d^3k}{(2\pi)^3}\,\omega_k\,a^\dagger_{\mathbf{k}} a_{\mathbf{k}}.$$

Zero-point fluctuations still have observable consequences. Changing the boundary conditions changes the mode spectrum, and the resulting energy difference is the **Casimir force** between conducting plates, $F/A = -\pi^2/(240\,a^4)$ in natural units for plate separation $a$. Restoring $\hbar c$, that is 1.3 mPa at $a = 1\ \mu\text{m}$ and about 13 Pa at 100 nm. Coupled to gravity, the vacuum energy density is the source of the cosmological constant problem: naive estimates exceed the observed dark-energy density by dozens of orders of magnitude. The vacuum of an interacting theory, $|\Omega\rangle$, is a different state from the free $|0\rangle$, and the interaction picture below is how the two are related.

### Microcausality

A relativistic theory must not let measurements at spacelike separation affect one another. The free field satisfies this condition. Define the vacuum two-point function

$$D(x - y) \equiv \langle 0|\phi(x)\phi(y)|0\rangle = \int \frac{d^3p}{(2\pi)^3}\,\frac{1}{2E_p}\,e^{-ip\cdot(x-y)}.$$

The commutator at arbitrary separation is then

$$[\phi(x), \phi(y)] = D(x-y) - D(y-x).$$

$D$ is Lorentz invariant. For spacelike $x - y$, a continuous Lorentz transformation takes $x - y$ to $-(x - y)$, so the two terms cancel and the commutator vanishes. $D(x-y)$ is not zero outside the light cone; it falls off as $e^{-m|\mathbf{r}|}$, over a distance of one Compton wavelength. The particle *amplitude* leaks outside the light cone, but the commutator, which is what controls whether measurements interfere, vanishes there. In the commutator, the particle propagating from $y$ to $x$ cancels the antiparticle propagating from $x$ to $y$. This cancellation is the physical reason antiparticles have to exist. (A real scalar particle is its own antiparticle; for a charged field the two terms come from distinct species.)

<figure class="fig fig--wide">
<svg viewBox="0 0 720 330" role="img" aria-label="Two curves against interval: at spacelike separation the amplitude D is nonzero and decays exponentially while the commutator is exactly zero; at timelike separation the commutator oscillates">
  <path class="grid" d="M60 261.8L700 261.8"/>
  <text class="t2" x="53" y="265.8" text-anchor="end">−0.01</text>
  <path class="grid" d="M60 220.7L700 220.7"/>
  <text class="t2" x="53" y="224.7" text-anchor="end">0</text>
  <path class="grid" d="M60 179.7L700 179.7"/>
  <text class="t2" x="53" y="183.7" text-anchor="end">0.01</text>
  <path class="grid" d="M60 138.6L700 138.6"/>
  <text class="t2" x="53" y="142.6" text-anchor="end">0.02</text>
  <path class="grid" d="M60 97.6L700 97.6"/>
  <text class="t2" x="53" y="101.6" text-anchor="end">0.03</text>
  <path class="grid" d="M60 56.5L700 56.5"/>
  <text class="t2" x="53" y="60.5" text-anchor="end">0.04</text>
  <path class="grid" d="M97.6 270L97.6 36"/>
  <text class="t2" x="97.6" y="287" text-anchor="middle">4</text>
  <path class="grid" d="M172.9 270L172.9 36"/>
  <text class="t2" x="172.9" y="287" text-anchor="middle">2</text>
  <path class="grid" d="M248.2 270L248.2 36"/>
  <text class="t2" x="248.2" y="287" text-anchor="middle">0</text>
  <path class="grid" d="M323.5 270L323.5 36"/>
  <text class="t2" x="323.5" y="287" text-anchor="middle">2</text>
  <path class="grid" d="M398.8 270L398.8 36"/>
  <text class="t2" x="398.8" y="287" text-anchor="middle">4</text>
  <path class="grid" d="M474.1 270L474.1 36"/>
  <text class="t2" x="474.1" y="287" text-anchor="middle">6</text>
  <path class="grid" d="M549.4 270L549.4 36"/>
  <text class="t2" x="549.4" y="287" text-anchor="middle">8</text>
  <path class="grid" d="M624.7 270L624.7 36"/>
  <text class="t2" x="624.7" y="287" text-anchor="middle">10</text>
  <path class="grid" d="M700 270L700 36"/>
  <text class="t2" x="700" y="287" text-anchor="middle">12</text>
  <path class="axis" d="M60 36L60 270L700 270"/>
  <path class="axis" d="M60 220.7L700 220.7"/>
  <path class="edge dash" d="M248.2 36L248.2 270"/>
  <path class="s1" d="M221.9 64.7L220 89.1L218.1 108.7L216.2 124.7L214.4 137.9L212.5 148.9L210.6 158.1L208.7 165.9L206.8 172.5L204.9 178.2L203.1 183.1L201.2 187.3L199.3 190.9L197.4 194.1L195.5 196.9L193.6 199.4L191.8 201.5L189.9 203.4L188 205.1L186.1 206.6L184.2 207.9L182.4 209.1L180.5 210.2L178.6 211.1L176.7 212L174.8 212.8L172.9 213.5L171.1 214.1L169.2 214.7L167.3 215.2L165.4 215.6L163.5 216.1L161.6 216.4L159.8 216.8L157.9 217.1L156 217.4L154.1 217.7L152.2 217.9L150.4 218.1L148.5 218.3L146.6 218.5L144.7 218.7L142.8 218.8L140.9 219L139.1 219.1L137.2 219.2L135.3 219.3L133.4 219.4L131.5 219.5L129.6 219.6L127.8 219.7L125.9 219.8L124 219.9L122.1 219.9L120.2 220L118.4 220L116.5 220.1L114.6 220.1L112.7 220.2L110.8 220.2L108.9 220.2L107.1 220.3L105.2 220.3L103.3 220.3L101.4 220.4L99.5 220.4L97.6 220.4L95.8 220.4L93.9 220.5L92 220.5L90.1 220.5L88.2 220.5L86.4 220.5L84.5 220.5L82.6 220.5L80.7 220.6L78.8 220.6L76.9 220.6L75.1 220.6L73.2 220.6L71.3 220.6L69.4 220.6L67.5 220.6L65.6 220.6L63.8 220.6L61.9 220.6L60 220.7"/>
  <path class="s2" d="M60 220.7L248.2 220.7"/>
  <path class="s2" d="M248.6 57.4L250.9 57.5L253.1 57.7L255.4 58.1L257.7 58.7L260 59.4L262.2 60.2L264.5 61.2L266.8 62.3L269 63.5L271.3 64.9L273.6 66.5L275.8 68.1L278.1 69.9L280.4 71.8L282.6 73.9L284.9 76L287.2 78.3L289.4 80.7L291.7 83.1L294 85.7L296.2 88.4L298.5 91.2L300.8 94.1L303.1 97L305.3 100L307.6 103.1L309.9 106.3L312.1 109.5L314.4 112.8L316.7 116.2L318.9 119.6L321.2 123L323.5 126.4L325.7 129.9L328 133.4L330.3 137L332.5 140.5L334.8 144L337.1 147.6L339.3 151.1L341.6 154.6L343.9 158.1L346.1 161.6L348.4 165.1L350.7 168.5L353 171.9L355.2 175.3L357.5 178.6L359.8 181.8L362 185L364.3 188.1L366.6 191.2L368.8 194.2L371.1 197.2L373.4 200L375.6 202.8L377.9 205.5L380.2 208.1L382.4 210.6L384.7 213.1L387 215.4L389.2 217.7L391.5 219.8L393.8 221.9L396.1 223.9L398.3 225.7L400.6 227.5L402.9 229.2L405.1 230.7L407.4 232.2L409.7 233.5L411.9 234.8L414.2 235.9L416.5 237L418.7 238L421 238.8L423.3 239.6L425.5 240.2L427.8 240.8L430.1 241.3L432.3 241.7L434.6 242L436.9 242.2L439.1 242.3L441.4 242.3L443.7 242.3L446 242.2L448.2 242L450.5 241.8L452.8 241.4L455 241.1L457.3 240.6L459.6 240.1L461.8 239.6L464.1 239L466.4 238.3L468.6 237.6L470.9 236.9L473.2 236.1L475.4 235.3L477.7 234.5L480 233.7L482.2 232.8L484.5 231.9L486.8 231L489 230.1L491.3 229.1L493.6 228.2L495.9 227.3L498.1 226.3L500.4 225.4L502.7 224.5L504.9 223.6L507.2 222.7L509.5 221.8L511.7 221L514 220.1L516.3 219.3L518.5 218.5L520.8 217.8L523.1 217L525.3 216.3L527.6 215.7L529.9 215L532.1 214.4L534.4 213.9L536.7 213.4L539 212.9L541.2 212.4L543.5 212L545.8 211.7L548 211.3L550.3 211.1L552.6 210.8L554.8 210.6L557.1 210.4L559.4 210.3L561.6 210.2L563.9 210.2L566.2 210.2L568.4 210.2L570.7 210.3L573 210.4L575.2 210.6L577.5 210.7L579.8 211L582 211.2L584.3 211.5L586.6 211.8L588.9 212.1L591.1 212.4L593.4 212.8L595.7 213.2L597.9 213.6L600.2 214L602.5 214.5L604.7 215L607 215.4L609.3 215.9L611.5 216.4L613.8 216.9L616.1 217.4L618.3 217.9L620.6 218.4L622.9 218.9L625.1 219.4L627.4 219.9L629.7 220.4L632 220.9L634.2 221.4L636.5 221.8L638.8 222.3L641 222.7L643.3 223.1L645.6 223.6L647.8 223.9L650.1 224.3L652.4 224.7L654.6 225L656.9 225.3L659.2 225.6L661.4 225.9L663.7 226.1L666 226.4L668.2 226.6L670.5 226.7L672.8 226.9L675 227L677.3 227.1L679.6 227.2L681.9 227.2L684.1 227.3L686.4 227.3L688.7 227.3L690.9 227.2L693.2 227.1L695.5 227.1L697.7 226.9L700 226.8"/>
  <text class="th" x="150" y="56" text-anchor="middle">spacelike: r</text>
  <text class="th" x="500" y="56" text-anchor="middle">timelike: τ</text>
  <text class="t2" x="248.2" y="28" text-anchor="middle">light cone</text>
  <text x="150" y="150.9" text-anchor="middle">amplitude D(r)</text>
  <text x="150" y="238.7" text-anchor="middle">commutator = 0</text>
  <text x="346.1" y="114">commutator / i</text>
  <text class="t2" x="380" y="308" text-anchor="middle">separation, in units of 1/m</text>
  <text class="t2" x="12" y="28">value / m²</text>
</svg>
<figcaption>Computed for a free field of mass $m$. At spacelike separation the amplitude $D = mK_1(mr)/4\pi^2 r$ leaks out about one Compton wavelength, yet the commutator is exactly zero there. Inside the light cone the commutator is non-zero and oscillates as $J_1(m\tau)/\tau$: measurements at timelike separation can influence one another. On the light cone itself both are singular.</figcaption>
</figure>

### The complex scalar field and antiparticles

A complex (non-Hermitian) field needs two independent sets of ladder operators:

$$\phi(x) = \int \frac{d^3k}{(2\pi)^3}\,\frac{1}{\sqrt{2\omega_k}} \left(a_{\mathbf{k}}\, e^{-ik\cdot x} + b^\dagger_{\mathbf{k}}\, e^{ik\cdot x}\right).$$

$a_{\mathbf{k}}$ annihilates a particle and $b^\dagger_{\mathbf{k}}$ creates an **antiparticle** of the same mass. The Lagrangian $\partial_\mu\phi^\ast\partial^\mu\phi - m^2\phi^\ast\phi$ is invariant under the global phase rotation $\phi \to e^{i\alpha}\phi$. The corresponding Noether charge is

$$Q = \int \frac{d^3k}{(2\pi)^3}\left(a^\dagger_{\mathbf{k}} a_{\mathbf{k}} - b^\dagger_{\mathbf{k}} b_{\mathbf{k}}\right),$$

so particles and antiparticles carry opposite charge. If this $U(1)$ is gauged, $Q$ becomes electric charge and the theory is scalar QED.

## The Feynman Propagator

Perturbation theory is built from the **Feynman propagator**, the vacuum expectation value of the time-ordered product of two fields:

$$D_F(x - y) \equiv \langle 0|T\,\phi(x)\phi(y)|0\rangle = \theta(x^0 - y^0)\,D(x-y) + \theta(y^0 - x^0)\,D(y-x).$$

The step functions can be written as a single covariant integral over $k^0$:

$$D_F(x - y) = \int \frac{d^4k}{(2\pi)^4}\,\frac{i}{k^2 - m^2 + i\varepsilon}\,e^{-ik\cdot(x-y)}, \qquad (\Box_x + m^2)\,D_F(x-y) = -i\,\delta^4(x-y).$$

$D_F$ is therefore a Green's function of the Klein-Gordon operator. The $+i\varepsilon$ picks out which Green's function. The integrand has poles at $k^0 = \pm(\omega_k - i\varepsilon')$: the positive-energy pole sits just below the real axis and the negative-energy pole just above.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 320" role="img" aria-label="Complex k-zero plane with one pole just above the negative real axis and one just below the positive real axis; the integration contour runs along the real axis and can be closed above or below">
  <path class="axis" d="M30 160L685 160"/>
  <path class="head" d="M691 160L680.2 163.6L680.2 156.4Z"/>
  <path class="axis" d="M360 305L360 19"/>
  <path class="head" d="M360 13L363.6 23.8L356.4 23.8Z"/>
  <path class="sa" d="M90 160L630 160"/>
  <path class="fa" d="M248 160L233.6 164.8L233.6 155.2Z"/>
  <path class="fa" d="M498 160L483.6 164.8L483.6 155.2Z"/>
  <path class="s1 dash" d="M630 160A270 118 0 0 0 90 160"/>
  <path class="s2 dash" d="M630 160A270 118 0 0 1 90 160"/>
  <path class="f1" d="M293 45.3L305.4 40.5L305.8 48.9Z"/>
  <path class="f2" d="M293 274.7L305.8 271.1L305.4 279.5Z"/>
  <path class="s1" d="M173 131L187 145"/>
  <path class="s1" d="M173 145L187 131"/>
  <path class="s2" d="M533 175L547 189"/>
  <path class="s2" d="M533 189L547 175"/>
  <text x="180" y="120" text-anchor="middle">−ω + iε</text>
  <text x="540" y="210" text-anchor="middle">+ω − iε</text>
  <text class="t2" x="684" y="148" text-anchor="end">Re k⁰</text>
  <text class="t2" x="370" y="26">Im k⁰</text>
  <text x="372" y="78">x⁰ &lt; y⁰: close above</text>
  <text class="t2" x="372" y="95">antiparticle term D(y − x)</text>
  <text x="372" y="240">x⁰ &gt; y⁰: close below</text>
  <text class="t2" x="372" y="257">particle term D(x − y)</text>
</svg>
<figcaption>The Feynman prescription in the complex $k^0$ plane. For $x^0 > y^0$ the factor $e^{-ik^0(x^0-y^0)}$ decays in the lower half-plane, so the contour closes below and picks up the pole at $+\omega_k$. For $x^0 < y^0$ it closes above and picks up the pole at $-\omega_k$.</figcaption>
</figure>

The first case is a particle created at $y$ and absorbed at $x$. The second reads as an antiparticle travelling the other way. Other placements of the poles give other Green's functions of the same operator:

| Green's function | Pole placement | Physical meaning | Where it is used |
|------------------|----------------|------------------|------------------|
| Retarded $D_R$ | both poles below the real axis | response vanishes for $x^0 < y^0$ | classical radiation, linear response |
| Advanced $D_A$ | both poles above the real axis | vanishes for $x^0 > y^0$ | time-reversed boundary problems |
| Feynman $D_F$ | $+\omega$ below, $-\omega$ above | time-ordered vacuum correlator | Feynman diagrams, S-matrix |
| Euclidean $D_E$ | after rotating $k^0 = ik_E^0$ | $1/(k_E^2 + m^2)$, no poles on the contour | lattice, finite temperature |

The Feynman prescription is also what makes the Wick rotation to Euclidean momenta possible: rotating the $k^0$ contour anticlockwise by $90^\circ$ passes through no poles.

## The Dirac Field

Leptons and quarks are spin-1/2 fermions described by the Dirac field. Compared with the scalar there are two new features. The field carries a four-component spinor index, and it has to be quantized with anticommutators.

### The Dirac equation and gamma matrices

$$(i\gamma^\mu\partial_\mu - m)\,\psi = 0, \qquad \{\gamma^\mu, \gamma^\nu\} = 2g^{\mu\nu}\,\mathbb{1}_4.$$

The Clifford algebra is what the equation needs to square to Klein-Gordon. Multiplying by $(i\gamma^\nu\partial_\nu + m)$ gives $(\Box + m^2)\psi = 0$ for each component. Two representations of the $\gamma$ matrices are in common use, both built from the Pauli matrices $\sigma^i$:

$$\text{Weyl (chiral):}\quad \gamma^0 = \begin{pmatrix} 0 & \mathbb{1} \\ \mathbb{1} & 0 \end{pmatrix},\quad \gamma^i = \begin{pmatrix} 0 & \sigma^i \\ -\sigma^i & 0 \end{pmatrix}; \qquad \text{Dirac:}\quad \gamma^0 = \begin{pmatrix} \mathbb{1} & 0 \\ 0 & -\mathbb{1} \end{pmatrix},\quad \gamma^i = \begin{pmatrix} 0 & \sigma^i \\ -\sigma^i & 0 \end{pmatrix}.$$

The Dirac representation is convenient for the non-relativistic limit, where the upper components dominate. The Weyl representation is the standard one in particle physics because it makes chirality diagonal.

### Chirality

The fifth gamma matrix anticommutes with all four $\gamma^\mu$:

$$\gamma^5 \equiv i\gamma^0\gamma^1\gamma^2\gamma^3 = \begin{pmatrix} -\mathbb{1} & 0 \\ 0 & \mathbb{1} \end{pmatrix}\ \text{(Weyl basis)}, \qquad P_{L,R} = \frac{1 \mp \gamma^5}{2}.$$

The projectors split a Dirac spinor into two-component **Weyl spinors**, $\psi = (\psi_L, \psi_R)^T$, which transform as separate irreducible representations of the Lorentz group. The kinetic term preserves chirality and the mass term mixes the two:

$$\bar\psi\,i\gamma^\mu\partial_\mu\,\psi = \psi_L^\dagger\,i\bar\sigma^\mu\partial_\mu\,\psi_L + \psi_R^\dagger\,i\sigma^\mu\partial_\mu\,\psi_R, \qquad m\,\bar\psi\psi = m\left(\psi_L^\dagger\psi_R + \psi_R^\dagger\psi_L\right),$$

where $\sigma^\mu = (\mathbb{1}, \sigma^i)$ and $\bar\sigma^\mu = (\mathbb{1}, -\sigma^i)$. The electroweak interaction couples only to left-handed fields, so a bare mass term is forbidden by gauge symmetry in the Standard Model. Fermion masses have to come from Yukawa couplings to the Higgs; see [the Higgs mechanism](./gauge-and-standard-model.html#the-higgs-mechanism). For a massless fermion, chirality coincides with helicity.

### Spinor solutions

Plane-wave solutions are $u^s(p)\,e^{-ip\cdot x}$ (positive frequency) and $v^s(p)\,e^{+ip\cdot x}$ (negative frequency), with $s = 1, 2$ labelling the spin. Using the slash notation $\not{p} \equiv \gamma^\mu p_\mu$ and the Dirac adjoint $\bar{u} \equiv u^\dagger\gamma^0$:

$$(\not{p} - m)\,u^s(p) = 0, \qquad (\not{p} + m)\,v^s(p) = 0, \qquad \bar{u}^r u^s = 2m\,\delta^{rs}, \qquad \bar{v}^r v^s = -2m\,\delta^{rs}.$$

The **spin sums** are the identities used in almost every cross-section calculation:

$$\sum_{s} u^s(p)\,\bar{u}^s(p) = \not{p} + m, \qquad \sum_{s} v^s(p)\,\bar{v}^s(p) = \not{p} - m.$$

They turn sums over unobserved spins into traces of gamma matrices. The [worked amplitude](./qft-methods.html#a-worked-amplitude) on the methods page uses them.

### Lagrangian and quantization

$$\mathcal{L} = \bar{\psi}\,(i\gamma^\mu\partial_\mu - m)\,\psi, \qquad \bar\psi \equiv \psi^\dagger\gamma^0.$$

The Dirac adjoint is the combination that makes $\bar\psi\psi$ a Lorentz scalar and $\bar\psi\gamma^\mu\psi$ a vector. The conjugate momentum is $\pi_\psi = i\psi^\dagger$. The mode expansion is

$$\psi(x) = \int \frac{d^3p}{(2\pi)^3}\,\frac{1}{\sqrt{2E_p}}\sum_{s}\left(b^s_{\mathbf{p}}\,u^s(p)\,e^{-ip\cdot x} + d^{s\dagger}_{\mathbf{p}}\,v^s(p)\,e^{ip\cdot x}\right),$$

where $b^s_{\mathbf{p}}$ annihilates a fermion (for example an electron) and $d^{s\dagger}_{\mathbf{p}}$ creates the antifermion (a positron). The operators must obey **anticommutation** relations:

$$\{b^r_{\mathbf{p}}, b^{s\dagger}_{\mathbf{q}}\} = \{d^r_{\mathbf{p}}, d^{s\dagger}_{\mathbf{q}}\} = (2\pi)^3\,\delta^3(\mathbf{p} - \mathbf{q})\,\delta^{rs}, \qquad \text{all others} = 0.$$

The reason is the Hamiltonian. Before any reordering it is $H = \int \frac{d^3p}{(2\pi)^3}\sum_s E_p\,(b^{s\dagger}_{\mathbf{p}} b^s_{\mathbf{p}} - d^s_{\mathbf{p}} d^{s\dagger}_{\mathbf{p}})$. With commutators, the second term would be $-d^\dagger d$ and every antiparticle would *lower* the energy, leaving no ground state. With anticommutators, $-d\,d^\dagger = +d^\dagger d - (\text{constant})$, and after normal ordering

$$:\!H\!: \; = \int \frac{d^3p}{(2\pi)^3}\sum_s E_p\left(b^{s\dagger}_{\mathbf{p}} b^s_{\mathbf{p}} + d^{s\dagger}_{\mathbf{p}} d^s_{\mathbf{p}}\right) \ge 0.$$

The same anticommutators give $(b^{s\dagger}_{\mathbf{p}})^2 = 0$, which is the **Pauli exclusion principle**: no two identical fermions can occupy the same mode. Multi-fermion states are automatically antisymmetric. The fermion vacuum energy has the opposite sign to the boson one. In supersymmetric theories the two contributions cancel.

### The spin-statistics connection

The Dirac case is one instance of a general theorem (Pauli 1940; later proved rigorously in axiomatic QFT by Lüders, Zumino, Burgoyne and others). In a local, Lorentz-invariant theory with a stable vacuum and positive-norm states, integer-spin fields must be quantized with commutators and half-integer-spin fields with anticommutators. Each wrong choice breaks a different requirement:

| Field | Quantized with | Outcome |
|-------|----------------|---------|
| Integer spin | commutators | consistent: bosons |
| Integer spin | anticommutators | observables fail to commute at spacelike separation (causality violated) |
| Half-integer spin | anticommutators | consistent: fermions, Pauli exclusion |
| Half-integer spin | commutators | Hamiltonian unbounded below (no stable vacuum) |

In two spatial dimensions the theorem's assumptions allow **anyons**, whose exchange phase is arbitrary. These have been observed in fractional quantum Hall systems.

### The Dirac propagator

$$S_F(x - y) \equiv \langle 0|T\,\psi(x)\bar\psi(y)|0\rangle = \int \frac{d^4p}{(2\pi)^4}\,\frac{i(\not{p} + m)}{p^2 - m^2 + i\varepsilon}\,e^{-ip\cdot(x-y)}.$$

For fermions the time-ordering symbol includes a minus sign when the operators are swapped: $T\,\psi(x)\bar\psi(y) = -\bar\psi(y)\psi(x)$ for $y^0 > x^0$. Since $(\not{p} - m)(\not{p} + m) = p^2 - m^2$, the momentum-space propagator is the inverse of the Dirac operator:

$$\tilde S_F(p) = \frac{i(\not{p} + m)}{p^2 - m^2 + i\varepsilon} = \frac{i}{\not{p} - m + i\varepsilon}.$$

## The Electromagnetic Field

Quantizing the Maxwell field is harder than quantizing a scalar because $A_\mu$ has four components but only two physical polarizations. The rest is **gauge redundancy**: $A_\mu$ and $A_\mu + \partial_\mu\alpha$ describe the same physics.

### Why naive quantization fails

For $\mathcal{L} = -\tfrac{1}{4}F_{\mu\nu}F^{\mu\nu}$ with $F_{\mu\nu} = \partial_\mu A_\nu - \partial_\nu A_\mu$, the momentum conjugate to $A_0$ vanishes identically, $\pi^0 = \partial\mathcal{L}/\partial\dot{A}_0 = 0$. The commutator $[A_0, \pi^0] = i\delta^3$ therefore cannot be imposed. Two standard ways around this are:

**Coulomb gauge** ($\nabla\cdot\mathbf{A} = 0$). Solve the constraint, keep only the two transverse components, and quantize them. Only physical states appear, but manifest Lorentz covariance is lost and an instantaneous Coulomb interaction has to be added by hand.

**Covariant (Gupta-Bleuler) quantization.** Add a gauge-fixing term that gives $A_0$ dynamics:

$$\mathcal{L} = -\frac{1}{4}F_{\mu\nu}F^{\mu\nu} - \frac{1}{2\xi}\left(\partial_\mu A^\mu\right)^2.$$

All four components are quantized, $[a^\lambda_{\mathbf{k}}, a^{\lambda'\dagger}_{\mathbf{k}'}] = -g^{\lambda\lambda'}(2\pi)^3\delta^3(\mathbf{k}-\mathbf{k}')$, so timelike photons have negative norm. Physical states are restricted by the **Gupta-Bleuler condition** $\partial_\mu A^{\mu(+)}|\psi_{\text{phys}}\rangle = 0$, where $A^{\mu(+)}$ is the positive-frequency (annihilation) part. Under this condition the timelike and longitudinal contributions cancel in every physical matrix element, and only the two transverse polarizations remain.

In non-abelian gauge theories this construction is replaced by Faddeev-Popov gauge fixing with ghost fields and BRST symmetry, which is most natural in the [path integral](./qft-methods.html#gauge-fixing-ghosts-and-brst).

### Mode expansion and propagator

$$A^\mu(x) = \int \frac{d^3k}{(2\pi)^3}\,\frac{1}{\sqrt{2\lvert\mathbf{k}\rvert}}\sum_{\lambda}\left(\epsilon^\mu_\lambda(k)\,a^\lambda_{\mathbf{k}}\,e^{-ik\cdot x} + \epsilon^{\mu*}_\lambda(k)\,a^{\lambda\dagger}_{\mathbf{k}}\,e^{ik\cdot x}\right)$$

The propagator in the general $R_\xi$ gauge is

$$\tilde D^{\mu\nu}_F(k) = \frac{-i}{k^2 + i\varepsilon}\left[g^{\mu\nu} - (1 - \xi)\,\frac{k^\mu k^\nu}{k^2}\right].$$

$\xi = 1$ (Feynman gauge) is the usual choice in calculations and $\xi = 0$ is Landau gauge. Physical amplitudes do not depend on $\xi$, and checking that the $\xi$-dependence cancels is a standard test of a calculation. Current conservation (the **Ward identity** $k_\mu\mathcal{M}^\mu = 0$) is also what allows the sum over physical photon polarizations to be replaced by $\sum_\lambda \epsilon^\mu_\lambda\epsilon^{\nu*}_\lambda \to -g^{\mu\nu}$.

A **massive** vector boson (the Proca field, or the $W$ and $Z$ in unitary gauge) has three polarizations and propagator $-i\,(g^{\mu\nu} - k^\mu k^\nu/m^2)/(k^2 - m^2 + i\varepsilon)$. The $k^\mu k^\nu/m^2$ term grows with energy. This bad high-energy behaviour is one way to see that massive vector bosons need a Higgs mechanism to keep the theory renormalizable.

## Summary of Free Fields

| Field | Spin | Field equation | Physical states per momentum | Momentum-space propagator |
|-------|------|----------------|------------------------------|---------------------------|
| Real scalar | 0 | $(\Box + m^2)\phi = 0$ | 1 | $\dfrac{i}{p^2 - m^2 + i\varepsilon}$ |
| Complex scalar | 0 | $(\Box + m^2)\phi = 0$ | 2 (particle, antiparticle) | $\dfrac{i}{p^2 - m^2 + i\varepsilon}$ |
| Dirac | 1/2 | $(i\not\partial - m)\psi = 0$ | 4 (2 spins, particle and antiparticle) | $\dfrac{i(\not{p} + m)}{p^2 - m^2 + i\varepsilon}$ |
| Photon | 1 | $\partial_\mu F^{\mu\nu} = 0$ | 2 (helicity $\pm 1$) | $\dfrac{-ig^{\mu\nu}}{k^2 + i\varepsilon}$ (Feynman gauge) |
| Massive vector | 1 | $\partial_\mu F^{\mu\nu} + m^2 A^\nu = 0$ | 3 | $\dfrac{-i(g^{\mu\nu} - k^\mu k^\nu/m^2)}{k^2 - m^2 + i\varepsilon}$ |

## Interacting Fields: the Interaction Picture

Free fields can be solved exactly. Interacting ones generally cannot. Canonical perturbation theory splits $H = H_0 + H_{\text{int}}$ and uses the **interaction picture**, in which operators evolve with $H_0$ (so they keep the free mode expansions above) and states evolve with $H_I(t) = e^{iH_0t}H_{\text{int}}e^{-iH_0t}$. The time-evolution operator is the **Dyson series**

$$U(t, t_0) = T\exp\left[-i\int_{t_0}^{t} dt'\,H_I(t')\right] = \sum_{n=0}^{\infty}\frac{(-i)^n}{n!}\int_{t_0}^{t} dt_1\cdots dt_n\;T\left[H_I(t_1)\cdots H_I(t_n)\right].$$

The **Gell-Mann-Low formula** writes correlators in the interacting vacuum $|\Omega\rangle$ in terms of free fields and the free vacuum $|0\rangle$:

$$\langle\Omega|T\,\phi(x_1)\cdots\phi(x_n)|\Omega\rangle = \lim_{T \to \infty(1 - i\epsilon)}\frac{\langle 0|T\left\{\phi_I(x_1)\cdots\phi_I(x_n)\exp\left[-i\int_{-T}^{T}dt\,H_I(t)\right]\right\}|0\rangle}{\langle 0|T\left\{\exp\left[-i\int_{-T}^{T}dt\,H_I(t)\right]\right\}|0\rangle}.$$

The slightly imaginary time direction projects the free vacuum onto the interacting one. The denominator removes vacuum bubbles. Expanding the exponential and applying **Wick's theorem** reduces every term to products of the Feynman propagators derived above, and those products are the Feynman diagrams. The [methods page](./qft-methods.html#perturbation-theory) continues from this point, using the path integral, which reaches the same diagrams by a shorter route.

One caveat: Haag's theorem shows that the interaction picture does not exist rigorously for an interacting relativistic QFT. The free and interacting fields cannot be unitarily related. The perturbative recipe above still works, because renormalized perturbation theory never uses that unitary equivalence directly. It is a known gap between the working formalism and its mathematical foundations.

## See also

- [Path Integrals & Methods](./qft-methods.html): the functional route to the same theory, Wick's theorem, Feynman rules and LSZ.
- [Gauge Theories & the Standard Model](./gauge-and-standard-model.html): coupling these fields through the gauge principle.
- [Renormalization & the RG](./renormalization.html): what happens when loops of these propagators diverge.
- [Lattice Dynamics & Phonons](condensed-matter/lattice-dynamics.html): the same construction for a crystal, where the quanta are phonons.
- [Quantum Mechanics: States, Operators & Dynamics](quantum-mechanics/formalism.html): the operator formalism used here.
