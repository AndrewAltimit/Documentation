---
layout: docs
title: "Condensed Matter: Lattice Dynamics & Phonons"
description: "How atoms in a crystal vibrate together, why the quanta of those vibrations set heat capacity and thermal conductivity, and how they scatter and pair electrons."
permalink: /docs/physics/condensed-matter/lattice-dynamics.html
---

Pluck one atom in a crystal and its neighbours feel it. Because the lattice is periodic, the resulting motion separates into collective waves, each with a wavevector $\mathbf{k}$ and a definite frequency. Quantum mechanics allows each wave to gain or lose energy only in units of $\hbar\omega$, and those units are **phonons**. They carry the heat in insulators, set the heat capacity, limit the conductivity of metals at room temperature, and bind electrons into pairs in conventional superconductors.

The theory runs in one direction: from the energy cost of displacing atoms, to a frequency for every wave, to everything measurable.

```mermaid
flowchart LR
    U["Crystal energy"] -->|"second derivatives"| FC["Force constants"]
    FC -->|"Fourier transform"| D["Dynamical matrix"]
    D -->|"diagonalize"| W["Dispersion"]
    W --> G["Density of states"]
    G --> TH["Heat capacity"]
    W -->|"+ cubic terms"| AN["Expansion, heat conduction"]
    W -->|"+ electrons"| EP["Resistance, superconductivity"]
```

The page assumes the lattice, reciprocal lattice and Brillouin zone from the [overview](./#reciprocal-lattice-and-brillouin-zone).

## Two chains that contain most of the physics

### Monatomic chain

Take atoms of mass $M$, spaced $a$ apart and joined by springs of constant $C$:

$$M\,\ddot{u}_n = C\,(u_{n+1} + u_{n-1} - 2u_n).$$

Trying a wave $u_n \propto e^{i(kna - \omega t)}$ gives

$$\omega(k) = 2\sqrt{\frac{C}{M}}\,\left|\sin\frac{ka}{2}\right|.$$

Three features carry over to real crystals:

- **Sound at small $k$.** $\omega \approx v_s|k|$ with speed $v_s = a\sqrt{C/M}$.
- **A standing wave at the zone boundary.** At $k = \pi/a$ neighbours move in opposite directions and the group velocity $d\omega/dk$ is zero.
- **No shorter waves.** Displacements exist only at the atoms, so $k$ and $k + 2\pi/a$ describe the same motion. The shortest distinct wavelength is $2a$.

> **How big are the numbers?** Take $M = 27$ u (aluminium), $a = 2.9$ Å and $C = 25$ N/m, a typical metallic value. Then $\sqrt{C/M} = 2.4\times10^{13}\ \text{s}^{-1}$, sound travels at 6.8 km/s, and the maximum frequency $\omega/2\pi$ is 7.5 THz, an energy of 31 meV. That is close to $k_BT$ at room temperature (26 meV), which is why quantum effects in the heat capacity show up on cooling below it.

### Diatomic chain: acoustic and optical branches

Now alternate two masses $M_1 < M_2$, with period $a$ and equal springs. Two atoms per cell give two branches:

$$\omega^2_\pm(k) = C\left(\frac{1}{M_1} + \frac{1}{M_2}\right) \pm C\sqrt{\left(\frac{1}{M_1} + \frac{1}{M_2}\right)^2 - \frac{4\sin^2(ka/2)}{M_1 M_2}}.$$

{% include lab.html id="phonons" title="Normal modes of a diatomic chain" caption="Click or drag on the dispersion to pick a mode. At small wavevector the acoustic atoms move together and the optical ones move against each other. Go to ka = π: in each branch one kind of atom stands still. Then set the masses equal and watch the gap close, because the chain now really has a period of a/2." %}

| | Acoustic branch | Optical branch |
|---|---|---|
| $k \to 0$ | $\omega \to v_s\lvert k\rvert$ | $\omega \to \sqrt{2C(1/M_1 + 1/M_2)}$ |
| $k = \pi/a$ | $\sqrt{2C/M_2}$, only heavy atoms move | $\sqrt{2C/M_1}$, only light atoms move |
| Motion in a cell at small $k$ | in phase, the cell translates | out of phase, centre of mass fixed |
| Couples to infrared light | no | yes, if the atoms carry opposite charge |

Between $\sqrt{2C/M_2}$ and $\sqrt{2C/M_1}$ there are no travelling waves. A disturbance at such a frequency decays exponentially into the crystal.

## The general theory

### Harmonic approximation

Let $\mathbf{u}_{\mathbf{R}s}$ be the displacement of atom $s$ (mass $M_s$) in the cell at $\mathbf{R}$. Expand the energy about equilibrium, where the linear term vanishes:

$$U = U_0 + \frac{1}{2}\sum_{\mathbf{R}s\alpha}\sum_{\mathbf{R}'s'\beta} \Phi_{\alpha\beta}^{ss'}(\mathbf{R}-\mathbf{R}')\, u_{\mathbf{R}s\alpha}\, u_{\mathbf{R}'s'\beta} + \mathcal{O}(u^3), \qquad \alpha,\beta \in \{x,y,z\}.$$

The **force constants** $\Phi$ are the second derivatives of $U$: a set of springs between every pair of atoms. Keeping only this term is the **harmonic approximation**. It gives normal modes that live forever and never interact, so it cannot describe thermal expansion or a finite thermal conductivity. Those need the cubic and higher terms, treated under [Anharmonic effects](#anharmonic-effects).

Moving the whole crystal rigidly costs no energy, which requires $\sum_{\mathbf{R}'s'}\Phi_{\alpha\beta}^{ss'}(\mathbf{R}-\mathbf{R}') = 0$. This **acoustic sum rule** is what guarantees three branches with $\omega \to 0$ as $k \to 0$. Computed force constants violate it slightly, and phonon codes restore it by hand.

### Normal Modes and the Dynamical Matrix

The plane-wave ansatz $u_{\mathbf{R}s\alpha} = M_s^{-1/2}\,\epsilon_{s\alpha}\,e^{i(\mathbf{k}\cdot\mathbf{R} - \omega t)}$ turns infinitely many coupled equations into one small Hermitian eigenvalue problem at each $\mathbf{k}$, of size $3p \times 3p$ for $p$ atoms per cell:

$$\omega^2\,\epsilon_{s\alpha} = \sum_{s'\beta} D_{\alpha\beta}^{ss'}(\mathbf{k})\,\epsilon_{s'\beta}, \qquad D_{\alpha\beta}^{ss'}(\mathbf{k}) = \frac{1}{\sqrt{M_s M_{s'}}}\sum_{\mathbf{R}} \Phi_{\alpha\beta}^{ss'}(\mathbf{R})\,e^{-i\mathbf{k}\cdot\mathbf{R}}.$$

The eigenvalues of the **dynamical matrix** $D$ are the squared frequencies and its eigenvectors are the patterns of motion. An eigenvalue $\omega^2 < 0$ (plotted as an imaginary frequency) means the assumed structure is not a minimum and would distort along that eigenvector.

### Branch counting in three dimensions

There are $3p$ branches: **3 acoustic** (one longitudinal, two transverse) and **$3p-3$ optical**. With $N$ cells each branch holds $N$ modes, so the total is $3pN$, one per degree of freedom.

| Crystal | Atoms per cell $p$ | Acoustic / optical |
|---|---|---|
| Cu, Al | 1 | 3 / 0 |
| Si, Ge, diamond | 2 | 3 / 3 |
| NaCl, GaAs | 2 | 3 / 3, with the optical branches split by [electric fields](#polar-crystals-loto-splitting) |
| Graphene | 2 | 3 / 3, including an out-of-plane acoustic branch with $\omega \propto k^2$ |
| SrTiO₃ | 5 | 3 / 12 |

A single spring constant already goes a long way for a simple metal. Neutron scattering found first-neighbour forces dominant in copper, with weaker forces reaching at least the sixth neighbours ([Physical Review, 1967](https://doi.org/10.1103/PhysRev.155.619)).

<figure class="fig">
<svg viewBox="0 0 760 330" role="img" aria-label="Phonon branches of an FCC crystal along symmetry lines, and the density of states compared with the Debye parabola">
  <path class="grid" d="M56 278L496 278"/>
  <text class="t2" x="48" y="282.5" text-anchor="end">0</text>
  <path class="grid" d="M56 218L496 218"/>
  <text class="t2" x="48" y="222.5" text-anchor="end">2</text>
  <path class="grid" d="M56 158L496 158"/>
  <text class="t2" x="48" y="162.5" text-anchor="end">4</text>
  <path class="grid" d="M56 98L496 98"/>
  <text class="t2" x="48" y="102.5" text-anchor="end">6</text>
  <path class="grid" d="M56 38L496 38"/>
  <text class="t2" x="48" y="42.5" text-anchor="end">8</text>
  <path class="grid" d="M56 38L56 278"/>
  <text class="t2" x="56" y="297" text-anchor="middle">Γ</text>
  <path class="grid" d="M190.1 38L190.1 278"/>
  <text class="t2" x="190.1" y="297" text-anchor="middle">X</text>
  <path class="grid" d="M237.6 38L237.6 278"/>
  <text class="t2" x="237.6" y="297" text-anchor="middle">K</text>
  <path class="grid" d="M379.8 38L379.8 278"/>
  <text class="t2" x="379.8" y="297" text-anchor="middle">Γ</text>
  <path class="grid" d="M496 38L496 278"/>
  <text class="t2" x="496" y="297" text-anchor="middle">L</text>
  <path class="axis" d="M56 278L496 278"/>
  <path class="axis" d="M56 38L56 278"/>
  <text class="t2" x="276" y="319" text-anchor="middle">wavevector</text>
  <text class="t2" x="12" y="26">frequency (THz)</text>
  <path class="s2" d="M56 278L69.4 254.1L82.8 230.8L96.2 208.7L109.7 188.2L120.8 172.9L129.8 161.9L136.5 154.4L143.2 147.8L149.9 141.9L156.6 136.9L161.1 134L165.5 131.6L170 129.5L174.5 127.8L179 126.6L183.4 125.7L187.9 125.3L190.1 125.3"/>
  <path class="s2" d="M190.1 125.3L196.5 125.5L202.8 126.1L209.1 127.1L215.4 128.6L221.8 130.5L228.1 132.7L234.4 135.4L240.7 138.5L247 141.9L256.5 147.8L266 154.4L275.5 161.9L285 170L297.6 181.9L310.3 194.8L326.1 212.2L345.1 234.6L360.9 254.1L376.7 274L379.8 278"/>
  <path class="s2" d="M379.8 278L395.3 255.5L410.8 234.1L424.4 216.8L436 203.7L445.7 194.1L453.4 187.4L461.2 181.8L467 178.2L472.8 175.3L478.6 173L484.4 171.3L490.2 170.3L496 170"/>
  <path class="s2" d="M56 278L69.4 254.1L82.8 230.8L96.2 208.7L109.7 188.2L120.8 172.9L129.8 161.9L136.5 154.4L143.2 147.8L149.9 141.9L156.6 136.9L161.1 134L165.5 131.6L170 129.5L174.5 127.8L179 126.6L183.4 125.7L187.9 125.3L190.1 125.3"/>
  <path class="s2" d="M190.1 125.3L193.3 125.1L196.5 124.6L199.6 123.9L202.8 122.8L205.9 121.5L209.1 119.9L215.4 116.2L224.9 109.6L237.6 100.3L243.9 96.1L250.2 92.5L253.4 90.9L259.7 96.8L266 103.3L275.5 113.8L285 125.3L294.5 137.7L307.1 155.7L319.8 174.9L335.6 200.6L351.4 227.6L364 249.8L376.7 272.3L379.8 278"/>
  <path class="s2" d="M379.8 278L395.3 255.5L410.8 234.1L424.4 216.8L436 203.7L445.7 194.1L453.4 187.4L461.2 181.8L467 178.2L472.8 175.3L478.6 173L484.4 171.3L490.2 170.3L496 170"/>
  <path class="s1" d="M56 278L67.2 249.8L78.4 222.1L89.5 195.3L100.7 170L111.9 146.5L120.8 129.3L127.5 117.5L134.2 106.6L141 96.8L147.7 88.2L152.1 83L156.6 78.4L161.1 74.4L165.5 70.9L170 68L174.5 65.6L179 63.8L183.4 62.7L187.9 62.1L190.1 62"/>
  <path class="s1" d="M190.1 62L196.5 62.3L202.8 63.2L209.1 64.7L215.4 66.7L221.8 69.4L228.1 72.6L234.4 76.3L240.7 80.7L247 85.5L253.4 90.9L256.5 89.6L259.7 88.6L262.9 87.8L266 87.3L269.2 87.1L272.3 87.2L275.5 87.6L278.7 88.4L281.8 89.5L285 90.9L288.1 92.7L291.3 94.9L294.5 97.5L297.6 100.4L300.8 103.6L304 107.2L307.1 111.2L310.3 115.6L313.4 120.2L316.6 125.3L319.8 130.6L326.1 142.3L332.4 155.2L338.7 169.2L345.1 184.2L354.5 208.2L364 233.7L373.5 260.1L379.8 278"/>
  <path class="s1" d="M379.8 278L389.5 249.8L399.2 222.1L408.9 195.3L418.6 170L428.2 146.5L436 129.3L443.7 113.8L449.5 103.3L455.3 93.8L461.2 85.5L465 80.7L468.9 76.3L472.8 72.6L476.6 69.4L480.5 66.7L484.4 64.7L488.3 63.2L492.1 62.3L496 62"/>
  <text class="th" x="112.3" y="92" text-anchor="end">LA</text>
  <text class="th" x="152.6" y="170">TA</text>
  <path class="grid" d="M540 278L740 278"/>
  <text class="t2" x="532" y="282.5" text-anchor="end"></text>
  <path class="grid" d="M540 218L740 218"/>
  <text class="t2" x="532" y="222.5" text-anchor="end"></text>
  <path class="grid" d="M540 158L740 158"/>
  <text class="t2" x="532" y="162.5" text-anchor="end"></text>
  <path class="grid" d="M540 98L740 98"/>
  <text class="t2" x="532" y="102.5" text-anchor="end"></text>
  <path class="grid" d="M540 38L740 38"/>
  <text class="t2" x="532" y="42.5" text-anchor="end"></text>
  <path class="axis" d="M540 278L740 278"/>
  <path class="axis" d="M540 38L540 278"/>
  <text class="t2" x="640" y="319" text-anchor="middle">density of states g(ω)</text>
  <path class="w1" d="M540 278L540 276.5L540.1 273.5L540.2 270.5L540.4 267.5L540.8 264.5L541.2 261.5L541.6 258.5L542.2 255.5L542.7 252.5L543.4 249.5L544.2 246.5L545.3 243.5L546.4 240.5L547.3 237.5L548.4 234.5L549.7 231.5L550.8 228.5L552.7 225.5L554.3 222.5L556.4 219.5L557.8 216.5L559.9 213.5L562.4 210.5L564.6 207.5L568.2 204.5L571.2 201.5L574.5 198.5L577.5 195.5L583.1 192.5L587.1 189.5L592 186.5L599 183.5L605.4 180.5L613.9 177.5L625.6 174.5L641.6 171.5L663.8 168.5L667.7 165.5L670.4 162.5L671.9 159.5L676 156.5L678.9 153.5L681.3 150.5L684.7 147.5L686.1 144.5L688.2 141.5L692.9 138.5L694.4 135.5L696.3 132.5L700.1 129.5L696.6 126.5L633.1 123.5L634.6 120.5L633.4 117.5L631.8 114.5L631.7 111.5L630.8 108.5L628.6 105.5L626.3 102.5L621.9 99.5L616.3 96.5L607.8 93.5L604.3 90.5L655.8 87.5L695.8 84.5L721.2 81.5L743.2 78.5L737.2 75.5L672.9 72.5L640.7 69.5L611.8 66.5L577.2 63.5L540 62Z"/>
  <path class="s2 dash" d="M540 278L540.2 270.3L541 262.6L542.1 255L543.8 247.3L546 239.6L548.6 231.9L551.7 224.2L555.2 216.6L559.3 208.9L563.8 201.2L568.8 193.5L574.3 185.8L580.2 178.2L586.7 170.5L593.6 162.8L601 155.1L608.8 147.4L617.2 139.8L630.6 128.2L645 116.7L660.6 105.2L677.2 93.7L694.9 82.1L713.6 70.6L726.7 62.9"/>
  <text class="t2" x="738" y="51.5" text-anchor="end">Debye ω²</text>
</svg>
<figcaption>Phonons of an FCC crystal with nothing but nearest-neighbour springs, scaled to a top frequency of 7.2 THz, close to that of copper. The model has one adjustable number. Right: the density of states of the same crystal. It follows the Debye parabola at low frequency and then departs from it, with sharp features wherever a branch flattens.</figcaption>
</figure>

### Phonons as quanta

Each mode $(\mathbf{k}, j)$ is an independent harmonic oscillator, so the Hamiltonian is

$$H = \sum_{\mathbf{k}j} \hbar\omega_j(\mathbf{k})\left(a^\dagger_{\mathbf{k}j}a_{\mathbf{k}j} + \frac{1}{2}\right), \qquad
u_{\mathbf{R}s\alpha} = \sum_{\mathbf{k}j} \sqrt{\frac{\hbar}{2NM_s\,\omega_j(\mathbf{k})}}\;\epsilon^{(j)}_{s\alpha}(\mathbf{k})\,e^{i\mathbf{k}\cdot\mathbf{R}}\left(a_{\mathbf{k}j} + a^\dagger_{-\mathbf{k}j}\right).$$

The integer $a^\dagger a$ is the number of phonons in the mode. They can be created and destroyed freely, so their chemical potential is zero and their mean number is the Planck form

$$\bar{n}_j(\mathbf{k}) = \frac{1}{e^{\hbar\omega_j(\mathbf{k})/k_BT} - 1}.$$

A phonon has crystal momentum $\hbar\mathbf{k}$, conserved only up to a reciprocal lattice vector. It is not ordinary momentum: a mode with $\mathbf{k} \neq 0$ carries none.

The $\tfrac12\hbar\omega$ of **zero-point energy** is measurable. It keeps atoms moving at $T = 0$, makes lattice constants depend slightly on isotope, and in helium and hydrogen-rich solids it can decide which structure is stable.

### Phonon Density of States

Harmonic thermodynamics needs only the number of modes per unit frequency,

$$g(\omega) = \sum_j \int_{\mathrm{BZ}} \frac{V\,d^3k}{(2\pi)^3}\,\delta\big(\omega - \omega_j(\mathbf{k})\big), \qquad \int_0^\infty g(\omega)\,d\omega = 3pN.$$

Linear acoustic branches give $g \propto \omega^2$ at low frequency in three dimensions. Wherever a branch is flat, $g$ has a [Van Hove singularity](./#density-of-states). The right panel above shows both.

## Heat Capacity

Classically, every mode holds $k_BT$, giving the **Dulong-Petit** value $C_V = 3k_B$ per atom at all temperatures. Quantum mechanically a mode with $\hbar\omega \gg k_BT$ cannot take even one quantum and drops out. Summing the oscillators,

$$C_V = k_B\int_0^\infty d\omega\, g(\omega)\,\left(\frac{\hbar\omega}{k_BT}\right)^2 \frac{e^{\hbar\omega/k_BT}}{\left(e^{\hbar\omega/k_BT}-1\right)^2}.$$

Two classic models are this integral with idealized densities of states, written here for one atom per cell.

### Einstein model

Einstein (1907) gave every mode the same frequency, $g = 3N\,\delta(\omega - \omega_E)$. With $\theta_E = \hbar\omega_E/k_B$,

$$C_V = 3Nk_B\left(\frac{\theta_E}{T}\right)^2 \frac{e^{\theta_E/T}}{\left(e^{\theta_E/T}-1\right)^2}.$$

This was the first explanation of why heat capacities fall on cooling. It falls too fast, as $e^{-\theta_E/T}$, because every mode has a gap. It remains a good description of flat optical branches.

### Debye model

Debye (1912) used sound waves instead: $\omega = v_s k$ for three branches, cut off so that the number of modes is right. That gives $g(\omega) = 9N\omega^2/\omega_D^3$ up to $\omega_D = v_s\,(6\pi^2 N/V)^{1/3}$, and with $\theta_D = \hbar\omega_D/k_B$

$$C_V = 9Nk_B\left(\frac{T}{\theta_D}\right)^3 \int_0^{\theta_D/T} \frac{x^4 e^x}{(e^x-1)^2}\,dx \;\xrightarrow{\;T \ll \theta_D\;}\; \frac{12\pi^4}{5}Nk_B\left(\frac{T}{\theta_D}\right)^3 .$$

The $T^3$ has a simple origin. At temperature $T$ only modes inside a sphere of radius $k \sim k_BT/\hbar v_s$ are active, their number grows as $T^3$, and each contributes about $k_B$.

<figure class="fig">
<svg viewBox="0 0 760 330" role="img" aria-label="Heat capacity of the Debye and Einstein models against temperature, on linear and logarithmic axes">
  <path class="grid" d="M56 278L356 278"/>
  <text class="t2" x="48" y="282.5" text-anchor="end">0</text>
  <path class="grid" d="M56 223.5L356 223.5"/>
  <text class="t2" x="48" y="228" text-anchor="end">0.25</text>
  <path class="grid" d="M56 168.9L356 168.9"/>
  <text class="t2" x="48" y="173.4" text-anchor="end">0.5</text>
  <path class="grid" d="M56 114.4L356 114.4"/>
  <text class="t2" x="48" y="118.9" text-anchor="end">0.75</text>
  <path class="grid" d="M56 59.8L356 59.8"/>
  <text class="t2" x="48" y="64.3" text-anchor="end">1</text>
  <path class="grid" d="M56 38L56 278"/>
  <text class="t2" x="56" y="297" text-anchor="middle">0</text>
  <path class="grid" d="M156 38L156 278"/>
  <text class="t2" x="156" y="297" text-anchor="middle">0.5</text>
  <path class="grid" d="M256 38L256 278"/>
  <text class="t2" x="256" y="297" text-anchor="middle">1</text>
  <path class="grid" d="M356 38L356 278"/>
  <text class="t2" x="356" y="297" text-anchor="middle">1.5</text>
  <path class="axis" d="M56 278L356 278"/>
  <path class="axis" d="M56 38L56 278"/>
  <text class="t2" x="206" y="319" text-anchor="middle">T / θ<tspan class="t2" dy="4">D</tspan></text>
  <text class="t2" x="12" y="26">C<tspan class="t2" dy="4">V</tspan><tspan dy="-4"> / 3Nk</tspan><tspan class="t2" dy="4">B</tspan></text>
  <path class="edge dash" d="M56 59.8L356 59.8"/>
  <path class="s1" d="M58 278L60 277.9L62 277.5L64 276.9L66 275.9L68 274.3L70 272.2L72 269.3L74 265.8L76 261.5L78 256.5L80 250.8L84 238.3L92 210.9L98 191.2L102 179.2L106 168.2L110 158.4L114 149.5L118 141.6L122 134.5L126 128.2L130 122.6L134 117.6L138 113.1L144 107.2L150 102.2L156 97.9L164 93.1L174 88.2L186 83.6L202 79L228 73.9L254 70.6L280 68.3L306 66.6L332 65.4L356 64.6"/>
  <path class="s2" d="M58 278L68 277.9L70 277.6L72 276.7L74 275L76 272.3L78 268.5L80 263.7L82 257.9L86 244.3L94 214.4L100 193.1L104 180.3L108 168.7L112 158.4L116 149.3L120 141.1L124 134L128 127.6L132 121.9L136 116.9L140 112.4L146 106.6L152 101.6L158 97.3L166 92.6L176 87.8L188 83.2L206 78.2L232 73.4L258 70.2L284 68L310 66.5L336 65.3L356 64.6"/>
  <text class="t2" x="350" y="52.8" text-anchor="end">Dulong-Petit</text>
  <text class="th" x="132" y="186.4">upper curve: Debye</text>
  <text class="th" x="132" y="206">lower curve: Einstein</text>
  <path class="grid" d="M440 278L740 278"/>
  <text class="t2" x="432" y="282.5" text-anchor="end">10⁻⁵</text>
  <path class="grid" d="M440 232.7L740 232.7"/>
  <text class="t2" x="432" y="237.2" text-anchor="end">10⁻⁴</text>
  <path class="grid" d="M440 187.5L740 187.5"/>
  <text class="t2" x="432" y="192" text-anchor="end">10⁻³</text>
  <path class="grid" d="M440 142.2L740 142.2"/>
  <text class="t2" x="432" y="146.7" text-anchor="end">10⁻²</text>
  <path class="grid" d="M440 96.9L740 96.9"/>
  <text class="t2" x="432" y="101.4" text-anchor="end">10⁻¹</text>
  <path class="grid" d="M440 51.6L740 51.6"/>
  <text class="t2" x="432" y="56.1" text-anchor="end">1</text>
  <path class="grid" d="M440 38L440 278"/>
  <text class="t2" x="440" y="297" text-anchor="middle">0.01</text>
  <path class="grid" d="M590 38L590 278"/>
  <text class="t2" x="590" y="297" text-anchor="middle">0.1</text>
  <path class="grid" d="M740 38L740 278"/>
  <text class="t2" x="740" y="297" text-anchor="middle">1</text>
  <path class="axis" d="M440 278L740 278"/>
  <path class="axis" d="M440 38L440 278"/>
  <text class="t2" x="590" y="319" text-anchor="middle">T / θ<tspan class="t2" dy="4">D</tspan></text>
  <path class="s1" d="M440 237.6L460.2 219.4L480.3 201.1L500.5 182.8L520.7 164.6L540.8 146.3L561 128.1L581.2 110L598.8 95L611.4 85.5L621.5 78.8L631.6 73L641.7 68.3L651.8 64.4L661.8 61.3L674.5 58.4L692.1 55.7L717.3 53.6L740 52.6"/>
  <path class="s2" d="M538.3 276.6L543.4 254.6L548.4 234.4L553.4 216L558.5 199.2L563.5 183.8L568.6 169.8L573.6 157.1L578.7 145.5L583.7 135.1L588.7 125.6L593.8 117.1L598.8 109.4L603.9 102.5L608.9 96.4L613.9 90.8L619 85.9L624 81.6L629.1 77.7L634.1 74.4L639.2 71.4L646.7 67.6L654.3 64.4L664.4 61.2L674.5 58.7L689.6 56.1L714.8 53.7L740 52.6"/>
  <text class="th" x="505.6" y="152.2" text-anchor="end">T³</text>
  <text class="th" x="586.7" y="229.1">exponential</text>
</svg>
<figcaption>Both models with the same mean square frequency, so they agree at high temperature. On linear axes they are hard to tell apart; on logarithmic axes the difference is decisive. A gapped spectrum freezes out exponentially, while the gapless sound waves of the Debye model leave a T³ tail.</figcaption>
</figure>

| Material | $\theta_D$ (K) | At room temperature |
|---|---|---|
| Pb | 105 | classical |
| Na | 158 | classical |
| Cu | 343 | nearly classical |
| Al | 428 | nearly classical |
| Fe | 470 | nearly classical |
| Si | 645 | partly frozen |
| Diamond | 2230 | mostly frozen |

Values are low-temperature fits from Kittel. Since $\theta_D \propto \sqrt{C/M}$, light atoms with stiff bonds have high Debye temperatures. The one-spring crystal in the figure above gives 362 K from its sound speeds, against 343 K for copper.

In a metal the electrons add a linear term: $C = \gamma T + \beta T^3$. Plotting $C/T$ against $T^2$ gives a straight line whose intercept is $\gamma$ and whose slope gives $\theta_D$.

> **Worked example: copper.** With $\theta_D = 343$ K, $\beta = \tfrac{12\pi^4}{5}R/\theta_D^3 = 0.048$ mJ mol⁻¹ K⁻⁴. The measured $\gamma$ is about 0.69 mJ mol⁻¹ K⁻². The two terms are equal at $T = \sqrt{\gamma/\beta} = 3.8$ K. Above that phonons win easily: at 300 K the electrons contribute under 1%.

The pure $T^3$ law holds only below about $\theta_D/50$. At higher temperature a real $g(\omega)$ matters, and people often quote a temperature-dependent $\theta_D(T)$ to display the departure. Glasses show an excess of low-frequency modes, the **boson peak**, as a bump in $C/T^3$.

## Polar Crystals: LO–TO Splitting

In NaCl or GaAs, an optical mode moves positive and negative ions in opposite directions and so creates an electric polarization. If the motion is along $\mathbf{k}$ (longitudinal, LO), planes of charge build up and their electric field adds a restoring force. If it is across $\mathbf{k}$ (transverse, TO), no charge builds up. The LO mode is therefore stiffer even as $\mathbf{k} \to 0$, by an amount fixed by the dielectric constants through the **Lyddane-Sachs-Teller relation**:

$$\frac{\omega_{LO}^2}{\omega_{TO}^2} = \frac{\varepsilon(0)}{\varepsilon(\infty)}, \qquad \varepsilon(\omega) = \varepsilon(\infty)\,\frac{\omega_{LO}^2 - \omega^2}{\omega_{TO}^2 - \omega^2}.$$

For NaCl, frequencies of 164 and 264 cm⁻¹ with $\varepsilon(\infty) = 2.34$ predict $\varepsilon(0) = 6.1$, close to the measured 5.9.

<figure class="fig fig--small">
<svg viewBox="0 0 720 330" role="img" aria-label="Infrared reflectivity of a polar crystal is close to one between the transverse and longitudinal optical frequencies">
  <rect class="hot" x="246" y="38" width="175" height="240" stroke="none"/>
  <path class="grid" d="M64 278L694 278"/>
  <text class="t2" x="56" y="282.5" text-anchor="end">0</text>
  <path class="grid" d="M64 220.9L694 220.9"/>
  <text class="t2" x="56" y="225.4" text-anchor="end">0.25</text>
  <path class="grid" d="M64 163.7L694 163.7"/>
  <text class="t2" x="56" y="168.2" text-anchor="end">0.5</text>
  <path class="grid" d="M64 106.6L694 106.6"/>
  <text class="t2" x="56" y="111.1" text-anchor="end">0.75</text>
  <path class="grid" d="M64 49.4L694 49.4"/>
  <text class="t2" x="56" y="53.9" text-anchor="end">1</text>
  <path class="grid" d="M134 38L134 278"/>
  <text class="t2" x="134" y="297" text-anchor="middle">100</text>
  <path class="grid" d="M221.5 38L221.5 278"/>
  <text class="t2" x="221.5" y="297" text-anchor="middle">150</text>
  <path class="grid" d="M309 38L309 278"/>
  <text class="t2" x="309" y="297" text-anchor="middle">200</text>
  <path class="grid" d="M396.5 38L396.5 278"/>
  <text class="t2" x="396.5" y="297" text-anchor="middle">250</text>
  <path class="grid" d="M484 38L484 278"/>
  <text class="t2" x="484" y="297" text-anchor="middle">300</text>
  <path class="grid" d="M571.5 38L571.5 278"/>
  <text class="t2" x="571.5" y="297" text-anchor="middle">350</text>
  <path class="grid" d="M659 38L659 278"/>
  <text class="t2" x="659" y="297" text-anchor="middle">400</text>
  <path class="axis" d="M64 278L694 278"/>
  <path class="axis" d="M64 38L64 278"/>
  <text class="t2" x="379" y="319" text-anchor="middle">wavenumber (cm⁻¹)</text>
  <text class="t2" x="20" y="26">reflectivity</text>
  <path class="s1" d="M64 233.6L89.4 231.2L114.8 227.9L140.1 223.2L164.6 216.4L186.5 207.1L200.5 198.4L210.1 190.2L217.1 182.6L223.2 174L228.5 164.8L232.9 155L236.4 145.2L239.9 133L246 105.7L247.8 98.6L249.5 92.9L251.2 88.6L253 85.3L254.8 82.8L257.4 79.9L260.9 77.2L266.1 74.7L278.4 71.6L303.8 70.3L329.1 71.8L354.5 76L372.9 81.6L384.2 87.1L391.2 92L396.5 96.8L400.9 102.1L404.4 107.4L407 112.4L409.6 118.5L412.2 126.5L414 133.1L415.8 141.3L417.5 151.4L421 177.7L424.5 205L426.2 216L428 225.1L429.8 232.5L432.4 241.2L435 247.9L437.6 253.1L441.1 258.4L444.6 262.4L449 266.2L455.1 269.9L465.6 273.8L491 277.4L516.4 278L541.8 277.7L567.1 277.2L592.5 276.5L617.9 275.9L643.2 275.3L668.6 274.8L694 274.3"/>
  <path class="edge dash" d="M246 38L246 278"/>
  <path class="edge dash" d="M421 38L421 278"/>
  <text x="239" y="56" text-anchor="end">ω<tspan class="t2" dy="4">TO</tspan></text>
  <text x="428" y="56">ω<tspan class="t2" dy="4">LO</tspan></text>
  <text class="th" x="333.5" y="190" text-anchor="middle">ε &lt; 0</text>
  <text class="t2" x="333.5" y="210" text-anchor="middle">no propagating light</text>
</svg>
<figcaption>Reflectivity computed from the one-oscillator dielectric function with values close to those of NaCl (164 and 264 per cm, ε(∞) = 2.34, light damping). The shaded Reststrahlen band is the LO-TO splitting made visible.</figcaption>
</figure>

Between the two frequencies $\varepsilon(\omega) < 0$, so light cannot propagate and is reflected: the **Reststrahlen band**. Near a surface, light and TO phonons mix into **phonon polaritons**. In thin hexagonal boron nitride these squeeze infrared light far below its free-space wavelength.

The relation also says that if $\omega_{TO}$ falls to zero, $\varepsilon(0)$ diverges. That is the soft-mode route to ferroelectricity, [below](#soft-modes-and-structural-transitions).

## Anharmonic Effects

Real interatomic potentials are steeper on compression than on extension. The cubic and quartic terms that describe this let phonons interact, with three main consequences.

### Thermal expansion and the Grüneisen parameter

If squeezing the crystal raises its phonon frequencies, a hot crystal lowers its free energy by expanding. The sensitivity of each mode is its **Grüneisen parameter**, and their heat-capacity-weighted average $\gamma$ gives the volume expansion coefficient ($B$ is the bulk modulus):

$$\gamma_j(\mathbf{k}) = -\frac{\partial \ln \omega_j(\mathbf{k})}{\partial \ln V}, \qquad \alpha_V = \frac{\gamma\, C_V}{B\,V}.$$

Typical values are 1 to 3. In open frameworks such as ZrW₂O₈, transverse "rocking" modes soften on compression, $\gamma$ is negative, and the material shrinks on heating.

### Phonon–phonon scattering and thermal conductivity

Treating phonons as a gas with heat capacity $c$, velocity $v$ and lifetime $\tau$ per mode, the lattice thermal conductivity is

$$\kappa = \frac{1}{3V}\sum_{\mathbf{k}j} c_{\mathbf{k}j}\, v_{\mathbf{k}j}^2\, \tau_{\mathbf{k}j} \approx \frac{1}{3}\,C\,\bar{v}\,\ell,$$

where in the last form $C$ is the heat capacity per volume and $\ell$ the mean free path. Cubic terms allow **three-phonon processes**, $\mathbf{k}_1 + \mathbf{k}_2 = \mathbf{k}_3 + \mathbf{G}$. If $\mathbf{G} = 0$ (**Normal** processes), the total crystal momentum survives and the flow of heat with it. Only **Umklapp** processes, with $\mathbf{G} \ne 0$, relax the current. They need phonons roughly halfway to the zone boundary, so they freeze out as $e^{-\theta_D/bT}$ with $b$ of about 2 or more.

<figure class="fig">
<svg viewBox="0 0 720 350" role="img" aria-label="Model thermal conductivity of silicon against temperature for a natural crystal, an isotopically pure crystal and a thin sample">
  <path class="grid" d="M76 300L692 300"/>
  <text class="t2" x="68" y="304.5" text-anchor="end">1</text>
  <path class="grid" d="M76 247.6L692 247.6"/>
  <text class="t2" x="68" y="252.1" text-anchor="end">10</text>
  <path class="grid" d="M76 195.2L692 195.2"/>
  <text class="t2" x="68" y="199.7" text-anchor="end">10²</text>
  <path class="grid" d="M76 142.8L692 142.8"/>
  <text class="t2" x="68" y="147.3" text-anchor="end">10³</text>
  <path class="grid" d="M76 90.4L692 90.4"/>
  <text class="t2" x="68" y="94.9" text-anchor="end">10⁴</text>
  <path class="grid" d="M76 38L692 38"/>
  <text class="t2" x="68" y="42.5" text-anchor="end">10⁵</text>
  <path class="grid" d="M76 38L76 300"/>
  <text class="t2" x="76" y="319" text-anchor="middle">2</text>
  <path class="grid" d="M166.8 38L166.8 300"/>
  <text class="t2" x="166.8" y="319" text-anchor="middle">5</text>
  <path class="grid" d="M235.5 38L235.5 300"/>
  <text class="t2" x="235.5" y="319" text-anchor="middle">10</text>
  <path class="grid" d="M304.2 38L304.2 300"/>
  <text class="t2" x="304.2" y="319" text-anchor="middle">20</text>
  <path class="grid" d="M395.1 38L395.1 300"/>
  <text class="t2" x="395.1" y="319" text-anchor="middle">50</text>
  <path class="grid" d="M463.8 38L463.8 300"/>
  <text class="t2" x="463.8" y="319" text-anchor="middle">100</text>
  <path class="grid" d="M572.7 38L572.7 300"/>
  <text class="t2" x="572.7" y="319" text-anchor="middle">300</text>
  <path class="grid" d="M692 38L692 300"/>
  <text class="t2" x="692" y="319" text-anchor="middle">1000</text>
  <path class="axis" d="M76 300L692 300"/>
  <path class="axis" d="M76 38L76 300"/>
  <text class="t2" x="384" y="341" text-anchor="middle">temperature (K)</text>
  <text class="t2" x="32" y="26">κ (W/m K)</text>
  <path class="s2 dash" d="M76 207.8L98.2 192.6L120.3 177.3L142.5 162.1L164.6 146.8L186.8 131.5L208.9 116.3L231.1 101L253.3 85.8L266.6 76.9L275.4 71.4L279.9 69L284.3 66.9L288.7 65.2L293.2 64L297.6 63.4L302 63.4L306.4 64L310.9 65.2L315.3 66.9L319.7 69.1L324.2 71.6L328.6 74.4L337.5 80.6L359.6 97.3L372.9 106.9L386.2 115.8L395.1 121.3L403.9 126.3L417.2 133.3L430.5 139.5L443.8 145L461.6 151.6L488.1 160.3L514.7 168.3L541.3 176.1L567.9 183.8L594.5 191.3L621.1 198.7L647.7 205.9L674.3 212.9L692 217.5"/>
  <path class="s1" d="M76 208.1L98.2 193.1L120.3 178.5L142.5 164.4L164.6 151.1L182.4 141.3L200.1 132.4L217.8 124.3L235.5 117.2L253.3 111L266.6 106.9L279.9 103.3L288.7 101.3L297.6 99.6L306.4 98.5L310.9 98.2L315.3 98L319.7 98.1L324.2 98.4L328.6 99L333 99.9L337.5 101L341.9 102.3L346.3 103.9L355.2 107.7L368.5 114.2L395.1 128L412.8 136.5L426.1 142.3L443.8 149.1L466 156.6L492.6 164.5L519.2 171.8L545.8 179L572.3 186.2L598.9 193.4L625.5 200.5L652.1 207.5L678.7 214.4L692 217.8"/>
  <path class="s3" d="M160.2 299.6L182.4 284.3L204.5 269.1L226.7 253.9L248.8 238.9L271 224L293.2 209.6L315.3 195.9L333 185.8L346.3 178.9L355.2 174.8L364.1 171.1L372.9 167.9L381.8 165.2L390.6 163.1L399.5 161.7L408.4 160.8L417.2 160.4L426.1 160.4L435 160.9L448.3 162.2L466 164.6L492.6 169.4L519.2 175L545.8 181.2L572.3 187.9L598.9 194.7L625.5 201.6L652.1 208.4L678.7 215.1L692 218.4"/>
  <text class="th" x="134.3" y="136.8" text-anchor="end">T³</text>
  <text x="261.5" y="145.2">natural, 7 mm</text>
  <text x="344.4" y="63.9">no isotope scattering</text>
  <text x="330.2" y="239.9">10 µm sample</text>
  <text class="th" x="582.1" y="159.5">Umklapp</text>
</svg>
<figcaption>Thermal conductivity of silicon from a Debye-Callaway relaxation-time model, with the Umklapp strength set to give 148 W/m K at 300 K. A model, not data, but it shows which scatterer rules where: sample boundaries when cold (compare 7 mm with 10 µm), isotopes and point defects near the peak, Umklapp when warm, where the curves merge.</figcaption>
</figure>

| Regime | What limits $\ell$ | $\kappa(T)$ |
|---|---|---|
| Lowest $T$ | the sample's own size | $\propto T^3$, following $C$ |
| Peak | isotopes and point defects | sensitive to purity |
| $T \gtrsim \theta_D$ | Umklapp, with rate $\propto T$ | $\propto 1/T$ |

Light atoms, stiff bonds and weak anharmonicity make the best conductors: diamond reaches about 2000 W m⁻¹ K⁻¹ at room temperature. Cubic boron arsenide was measured above 1000 in 2018, because a wide gap between its acoustic and optical branches forbids most three-phonon processes; a 2025 preprint reports [more than 2000](https://arxiv.org/abs/2505.18294). At the other extreme, strongly anharmonic SnSe is studied as a thermoelectric because it conducts heat so badly.

When Normal processes are frequent and Umklapp rare, heat no longer diffuses but travels as a temperature wave, **second sound**. Long known only in helium and a few pure crystals at low temperature, it has been observed in [graphite above 200 K](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8755757/) (2022).

### Soft modes and structural transitions

Some crystal structures are stable only when warm, held up by the average over large anharmonic motion. On cooling, one mode softens as $\omega^2 \propto (T - T_c)$, and at $T_c$ the crystal distorts along that mode's eigenvector. If the mode is polar and at the zone centre the result is a ferroelectric, as in PbTiO₃. If it is at the zone boundary the unit cell multiplies, as when the oxygen octahedra of SrTiO₃ rotate near 105 K. The polar mode of SrTiO₃ also softens but never reaches zero, because quantum zero-point motion prevents it: SrTiO₃ is a **quantum paraelectric**.

## Electron–Phonon Coupling

A phonon displaces ions and so perturbs the potential the electrons see. To first order in displacement,

$$H_{\text{el-ph}} = \frac{1}{\sqrt{N}}\sum_{\mathbf{k},\mathbf{q},j} g_{j}(\mathbf{k},\mathbf{q})\,c^\dagger_{\mathbf{k}+\mathbf{q}}\,c_{\mathbf{k}}\left(a_{\mathbf{q}j} + a^\dagger_{-\mathbf{q}j}\right):$$

an electron scatters from $\mathbf{k}$ to $\mathbf{k}+\mathbf{q}$ by absorbing a phonon $\mathbf{q}$ or emitting one with $-\mathbf{q}$.

### Normal-state consequences

**Resistivity.** Phonons dominate the resistance of ordinary metals at room temperature. The **Bloch-Grüneisen formula**, with $\Theta_R$ close to $\theta_D$, is

$$\rho_{\text{ph}}(T) = A\left(\frac{T}{\Theta_R}\right)^5 \int_0^{\Theta_R/T} \frac{x^5}{(e^x - 1)(1 - e^{-x})}\,dx .$$

When warm it is linear in $T$, like the number of phonons. When cold it falls as $T^5$: the phonon number gives $T^3$, and each remaining phonon has a small $\mathbf{q}$ and barely deflects the electron, which adds $T^2$. The curve is plotted for copper on [Metals & Magnetism](metals-and-magnetism.html#transport-and-matthiessens-rule).

**Kohn anomalies.** Electrons screen the ions' motion, and that screening changes abruptly at $q = 2k_F$ (see [screening](metals-and-magnetism.html#screening)). Phonon branches show a dip there. In quasi-one-dimensional metals the dip can reach zero frequency, and the lattice distorts into a **charge-density wave** (the Peierls transition).

**Mass enhancement and polarons.** Electrons near $E_F$ drag a lattice distortion and become heavier by a factor $1 + \lambda$, seen as a kink in ARPES dispersions at phonon energies. A strongly bound electron-plus-distortion is a **polaron**. The same coupling makes band gaps depend on temperature, and enables the phonon-assisted optical transitions of [indirect-gap](./#band-edges-and-common-materials) silicon.

### Phonon-mediated superconductivity

An electron pulls nearby positive ions toward its path. The ions are slow, with a response time of about $10^{-13}$ s, so the region stays positively charged after the electron has left and attracts another. This delay lets two electrons attract each other while staying far enough apart to avoid most of their Coulomb repulsion. The pairing theory is on [Superconductivity & Topology](emergent-phases.html); here is what the phonons contribute.

In weak-coupling BCS theory, with $N(0)$ the density of states per spin and $V$ the attraction,

$$k_B T_c \approx 1.13\,\hbar\omega_D\,e^{-1/N(0)V}.$$

The prefactor explains the **isotope effect**: $T_c \propto M^{-1/2}$, found in mercury in 1950, was the evidence that the lattice is involved.

Quantitative work uses **Eliashberg theory**, where the coupling enters through a phonon density of states weighted by coupling strength, $\alpha^2F(\omega)$. Two moments of it,

$$\lambda = 2\int_0^\infty \frac{\alpha^2F(\omega)}{\omega}\,d\omega, \qquad \ln\omega_{\log} = \frac{2}{\lambda}\int_0^\infty \frac{\alpha^2F(\omega)}{\omega}\ln\omega\,d\omega,$$

give a good estimate of $T_c$ through the **Allen-Dynes formula**, where $\mu^* \approx 0.1$ to $0.15$ represents the reduced Coulomb repulsion:

$$T_c = \frac{\omega_{\log}}{1.2}\exp\!\left[-\frac{1.04\,(1+\lambda)}{\lambda - \mu^*(1 + 0.62\lambda)}\right].$$

For lead, $\lambda = 1.55$, $\omega_{\log} = 56$ K and $\mu^* = 0.1$ give 6.6 K, against a measured 7.2 K.

High $T_c$ therefore needs strong coupling and high frequencies, which points to light atoms. MgB₂ reaches 39 K through stiff in-plane boron vibrations. Compressed hydrides go much further:

| Compound | $T_c$ | Pressure | Status |
|---|---|---|---|
| H₃S | 203 K | about 150 GPa | 2015, reproduced |
| LaH₁₀ | about 250 K | 150 to 170 GPa | 2019, reproduced |
| La-Sc-H | onset near 270 K | about 190 to 270 GPa | December 2026, three groups; no Meissner measurement yet, and [one earlier attempt](https://arxiv.org/abs/2605.29985) failed ([evidence](emergent-phases.html#room-temperature-claims)) |

Caution is warranted. Two earlier room-temperature claims, for carbonaceous sulfur hydride (2020) and nitrogen-doped lutetium hydride (2023), were retracted.

## Measuring and Computing Phonons

| Method | What it gives |
|---|---|
| Inelastic neutron scattering | $\omega_j(\mathbf{q})$ across the whole zone and linewidths; needs large crystals |
| Inelastic X-ray scattering | the same from small samples, including under pressure; needs a synchrotron |
| Raman scattering | zone-centre modes allowed by symmetry; fast and table-top |
| Infrared and THz spectroscopy | polar zone-centre modes, $\omega_{TO}$ and $\omega_{LO}$ |
| Pump-probe methods | coherent phonons and electron-phonon energy transfer in real time |

Raman and infrared light see only the zone centre because a photon's wavevector is tiny on the scale of the zone. Details are on [Experimental Techniques](experimental-techniques.html).

First-principles force constants come from density-functional perturbation theory (Quantum ESPRESSO, ABINIT) or from finite displacements in a supercell (Phonopy with any DFT code). Third-order constants, obtained the same way, give lifetimes and $\kappa$. Machine-learned interatomic potentials trained on DFT now do this at a small fraction of the cost.

A recent theme is that phonons can carry **angular momentum**. In crystals without mirror symmetry, atoms can move on circles in a definite sense. Such **chiral phonons** were observed in quartz with circularly polarized X-rays in 2023.

## See also

- [Condensed Matter Physics](./): crystal structure, reciprocal space and band theory.
- [Metals & Magnetism](metals-and-magnetism.html): electronic heat capacity, resistivity, and magnons.
- [Superconductivity & Topology](emergent-phases.html): what phonon-mediated attraction leads to.
- [Classical and Quantum Statistics](../statistical-mechanics/classical-and-quantum.html): Bose-Einstein statistics.
