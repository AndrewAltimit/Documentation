---
layout: docs
title: "Quantum Computing: The Physics of Qubits"
description: "What a qubit physically is, how a control pulse becomes a gate, where noise comes from, and why measuring errors does not destroy the data."
permalink: /docs/physics/quantum-mechanics/qm-computing.html
---

A qubit is a real object: an atom, an electron spin, a superconducting circuit. This page explains how such a thing is made to behave as an ideal two-level system, how a pulse of microwaves or light becomes a gate, what noise does to it, and what physical fact makes error correction possible. Circuits, algorithms, codes and the state of the hardware are on [Qubits to Hardware](../../technology/quantumcomputing.html).

## Qubits and the Bloch Sphere

Any pure state of a two-level system is $\lvert\psi\rangle = \alpha\lvert 0\rangle + \beta\lvert 1\rangle$ with $\lvert\alpha\rvert^2 + \lvert\beta\rvert^2 = 1$. Normalization removes one of its four real parameters and the unobservable global phase another. The remaining two are angles on a sphere:

$$
\lvert\psi\rangle = \cos\frac{\theta}{2}\,\lvert 0\rangle + e^{i\varphi}\sin\frac{\theta}{2}\,\lvert 1\rangle ,
\qquad
\mathbf r = (\sin\theta\cos\varphi,\ \sin\theta\sin\varphi,\ \cos\theta).
$$

The components of the **Bloch vector** $\mathbf r$ are the averages $\langle\hat\sigma_x\rangle$, $\langle\hat\sigma_y\rangle$, $\langle\hat\sigma_z\rangle$, so the arrow can be measured by preparing the state many times. With noise the state is a density operator, and the same picture still works with a shorter arrow:

$$
\hat\rho = \frac{1}{2}\left(\mathbb{1} + \mathbf{r}\cdot\boldsymbol{\sigma}\right), \qquad \lvert\mathbf r\rvert \le 1 .
$$

The [interactive Bloch sphere](../../technology/quantumcomputing.html#the-bloch-sphere) shows how the standard gates move it. Two points are easy to misread. Antipodal points such as $\lvert 0\rangle$ and $\lvert 1\rangle$ are *orthogonal* states, not negatives of each other. And the half-angle means that a full $2\pi$ rotation multiplies the state by $-1$. That sign is unobservable for an isolated qubit but shows up in interference with a reference, as neutron experiments demonstrated in 1975.

### From a physical system to two levels

Nature rarely supplies exactly two levels. What a qubit needs is one pair of levels that can be addressed without disturbing the others. Atoms provide this for free, because every transition has its own frequency. An electrical circuit does not: an LC oscillator has evenly spaced levels, and a pulse that drives $0\to1$ drives $1\to2$ just as well. Replacing the inductor with a Josephson junction, whose energy is a cosine of the phase rather than a parabola, fixes that.

<figure class="fig">
<svg viewBox="0 0 720 330" role="img" aria-label="Energy levels in a cosine Josephson potential next to those of a harmonic oscillator: the transmon levels get closer together">
  <path class="s1" d="M103.2 57.2L105.6 68.3L108 79L110.4 89.5L112.8 99.7L115.2 109.5L117.7 119.1L120.1 128.4L122.5 137.4L124.9 146.1L127.3 154.5L129.8 162.6L132.2 170.4L134.6 177.9L137 185.1L139.4 192L141.8 198.7L144.2 205L146.7 211.1L149.1 216.8L151.5 222.3L153.9 227.4L156.3 232.3L158.8 236.8L161.2 241.1L163.6 245.1L166 248.8L168.4 252.2L170.8 255.3L173.2 258.1L175.7 260.6L178.1 262.8L180.5 264.7L182.9 266.3L185.3 267.6L187.8 268.7L190.2 269.4L192.6 269.9L195 270L197.4 269.9L199.8 269.4L202.2 268.7L204.7 267.6L207.1 266.3L209.5 264.7L211.9 262.8L214.3 260.6L216.8 258.1L219.2 255.3L221.6 252.2L224 248.8L226.4 245.1L228.8 241.1L231.2 236.8L233.7 232.3L236.1 227.4L238.5 222.3L240.9 216.8L243.3 211.1L245.8 205L248.2 198.7L250.6 192L253 185.1L255.4 177.9L257.8 170.4L260.2 162.6L262.7 154.5L265.1 146.1L267.5 137.4L269.9 128.4L272.3 119.1L274.8 109.5L277.2 99.7L279.6 89.5L282 79L284.4 68.3L286.8 57.2"/>
  <text class="th" x="195" y="24" text-anchor="middle">Harmonic LC oscillator</text>
  <path class="s2" d="M165.8 248.5L224.2 248.5"/>
  <text class="ti" x="232.2" y="252.5">|0⟩</text>
  <path class="s2" d="M144.4 205.5L245.6 205.5"/>
  <text class="ti" x="253.6" y="209.5">|1⟩</text>
  <path class="edge" d="M129.7 162.5L260.3 162.5"/>
  <text class="ti" x="268.3" y="166.5">|2⟩</text>
  <path class="edge" d="M117.8 119.5L272.2 119.5"/>
  <text class="ti" x="280.2" y="123.5">|3⟩</text>
  <path class="edge" d="M183.5 248.5L183.5 211.1"/>
  <path class="head" d="M183.5 205.5L186.7 212.8L180.2 212.8Z"/>
  <path class="edge" d="M199.6 205.5L199.6 168.1"/>
  <path class="head" d="M199.6 162.5L202.9 169.8L196.4 169.8Z"/>
  <text class="t2" x="128.1" y="232" text-anchor="end">5.00 GHz</text>
  <text class="t2" x="114.2" y="189" text-anchor="end">5.00 GHz</text>
  <path class="axis" d="M50 275H340"/>
  <text class="t2" x="50" y="293" text-anchor="middle">−π</text>
  <text class="t2" x="195" y="293" text-anchor="middle">0</text>
  <text class="t2" x="340" y="293" text-anchor="middle">π</text>
  <text class="t2" x="195" y="315" text-anchor="middle">flux through the inductor</text>
  <path class="s1" d="M400 55L402.4 55.1L404.8 55.6L407.2 56.3L409.7 57.3L412.1 58.7L414.5 60.3L416.9 62.1L419.3 64.3L421.8 66.7L424.2 69.4L426.6 72.3L429 75.5L431.4 79L433.8 82.6L436.2 86.5L438.7 90.6L441.1 94.8L443.5 99.3L445.9 104L448.3 108.7L450.8 113.7L453.2 118.8L455.6 124L458 129.3L460.4 134.7L462.8 140.1L465.2 145.7L467.7 151.3L470.1 156.9L472.5 162.5L474.9 168.1L477.3 173.7L479.8 179.3L482.2 184.9L484.6 190.3L487 195.7L489.4 201L491.8 206.2L494.2 211.3L496.7 216.2L499.1 221L501.5 225.7L503.9 230.2L506.3 234.4L508.8 238.5L511.2 242.4L513.6 246L516 249.5L518.4 252.7L520.8 255.6L523.2 258.3L525.7 260.7L528.1 262.9L530.5 264.7L532.9 266.3L535.3 267.7L537.8 268.7L540.2 269.4L542.6 269.9L545 270L547.4 269.9L549.8 269.4L552.2 268.7L554.7 267.7L557.1 266.3L559.5 264.7L561.9 262.9L564.3 260.7L566.8 258.3L569.2 255.6L571.6 252.7L574 249.5L576.4 246L578.8 242.4L581.2 238.5L583.7 234.4L586.1 230.2L588.5 225.7L590.9 221L593.3 216.3L595.8 211.3L598.2 206.2L600.6 201L603 195.7L605.4 190.3L607.8 184.9L610.2 179.3L612.7 173.7L615.1 168.1L617.5 162.5L619.9 156.9L622.3 151.3L624.8 145.7L627.2 140.1L629.6 134.7L632 129.3L634.4 124L636.8 118.8L639.2 113.7L641.7 108.8L644.1 104L646.5 99.3L648.9 94.8L651.3 90.6L653.8 86.5L656.2 82.6L658.6 79L661 75.5L663.4 72.3L665.8 69.4L668.2 66.7L670.7 64.3L673.1 62.1L675.5 60.3L677.9 58.7L680.3 57.3L682.8 56.3L685.2 55.6L687.6 55.1L690 55"/>
  <text class="th" x="545" y="24" text-anchor="middle">Transmon (Josephson junction)</text>
  <path class="s2" d="M515.7 249.1L574.3 249.1"/>
  <text class="ti" x="582.3" y="253.1">|0⟩</text>
  <path class="s2" d="M492.8 208.3L597.2 208.3"/>
  <text class="ti" x="605.2" y="212.3">|1⟩</text>
  <path class="edge" d="M475.8 170.1L614.2 170.1"/>
  <text class="ti" x="622.2" y="174.1">|2⟩</text>
  <path class="edge" d="M460.4 134.6L629.6 134.6"/>
  <text class="ti" x="637.6" y="138.6">|3⟩</text>
  <path class="edge" d="M533.5 249.1L533.5 213.9"/>
  <path class="head" d="M533.5 208.3L536.7 215.6L530.2 215.6Z"/>
  <path class="edge" d="M549.6 208.3L549.6 175.7"/>
  <path class="head" d="M549.6 170.1L552.9 177.4L546.4 177.4Z"/>
  <text class="t2" x="478.1" y="233.7" text-anchor="end">4.74 GHz</text>
  <text class="t2" x="464.2" y="194.2" text-anchor="end">4.45 GHz</text>
  <path class="axis" d="M400 275H690"/>
  <text class="t2" x="400" y="293" text-anchor="middle">−π</text>
  <text class="t2" x="545" y="293" text-anchor="middle">0</text>
  <text class="t2" x="690" y="293" text-anchor="middle">π</text>
  <text class="t2" x="545" y="315" text-anchor="middle">phase difference across the junction</text>
</svg>
<figcaption>Why a Josephson junction makes a qubit. Computed levels for <em>E</em><sub>J</sub>/<em>h</em> = 12.5 GHz and <em>E</em><sub>C</sub>/<em>h</em> = 0.25 GHz. In a linear circuit every step costs the same, so a pulse that drives 0 to 1 also drives 1 to 2. The cosine potential lowers the second step by 287 MHz, enough to address the lowest pair alone.</figcaption>
</figure>

For a transmon with Josephson energy $E_J \gg E_C$ (the charging energy),

$$
\hbar\omega_{01} \approx \sqrt{8E_JE_C} - E_C, \qquad \hbar(\omega_{12}-\omega_{01}) \approx -E_C .
$$

With the figure's values the first formula gives $5.00 - 0.25 = 4.75$ GHz, against 4.74 GHz from the exact spectrum. The **anharmonicity** of roughly $-290$ MHz sets a speed limit. A pulse of duration $\tau$ has a frequency spread of about $1/\tau$, so pulses much shorter than 10 ns begin to excite the third level. Population that ends up there is called **leakage**, and it is harder to correct than an ordinary error because the qubit has left the code space altogether.

## Quantum Gates

Closed-system evolution is unitary, so a gate is a unitary operator, and up to a global phase every single-qubit gate is a rotation by an angle $\gamma$ about some axis $\hat{\mathbf n}$:

$$
\hat R_{\hat{\mathbf n}}(\gamma) = e^{-i\gamma\, \hat{\mathbf{n}}\cdot\boldsymbol{\sigma}/2}
= \cos\frac{\gamma}{2}\,\mathbb{1} - i\sin\frac{\gamma}{2}\,\hat{\mathbf{n}}\cdot\boldsymbol{\sigma} .
$$

### Single-qubit gates

The hardware does not know about matrices. It knows about pulses. Apply an oscillating field of frequency $\omega_d$, phase $\phi$ and strength $\Omega$ (the **Rabi frequency**) to a qubit of frequency $\omega_{01}$. In the frame rotating with the drive, after dropping terms that oscillate at $2\omega_d$ (the rotating-wave approximation), the Hamiltonian is constant:

$$
\hat H = \frac{\hbar}{2}\Big[\Delta\,\hat\sigma_z + \Omega\left(\cos\phi\,\hat\sigma_x + \sin\phi\,\hat\sigma_y\right)\Big] ,
$$

where $\Delta$ is the **detuning**, the difference between drive and qubit frequencies (its sign depends on convention). This generates a rotation at rate $\sqrt{\Omega^2+\Delta^2}$ about the axis $(\Omega\cos\phi, \Omega\sin\phi, \Delta)$. Three knobs give every gate:

- pulse **area** $\Omega\tau$ sets the rotation angle: $\Omega\tau = \pi$ is an $X$, half that is $\sqrt X$;
- pulse **phase** $\phi$ sets the axis within the equator;
- $z$ rotations need no pulse at all. Shifting the phase reference of every later pulse does the same thing exactly, which is why $R_z$, $S$ and $T$ are free on physical qubits.

{% include lab.html id="qubit-control" title="Driving a qubit" caption="The starting pulse is half a Rabi period on resonance: a perfect X. Detune the drive and the rotation axis tilts, so the arrow circles faster but never reaches |1⟩. Then restore Δ = 0 and lower the coherence time: the path spirals inward, and a longer pulse means a worse gate." %}

Starting from $\lvert 0\rangle$, the excited-state probability is **Rabi's formula**,

$$
P_1(\tau) = \frac{\Omega^2}{\Omega^2+\Delta^2}\,\sin^2\!\left(\frac{\sqrt{\Omega^2+\Delta^2}\;\tau}{2}\right).
$$

At $\Delta = \Omega$ the best any pulse can do is $P_1 = 1/2$. The same formula describes nuclear magnetic resonance, atomic clocks and [neutrino oscillations](../nuclear-and-particle/particle.html).

### Two-qubit gates and universality

Pulses on separate qubits can never entangle them: a product state stays a product state. That takes an interaction, and each platform has its own.

| Platform | Interaction | Native gate |
|---|---|---|
| Superconducting | Capacitive coupling, switched by tuning a coupler or bringing two levels into resonance | CZ, iSWAP, cross-resonance |
| Trapped ion | Shared vibration of the ion crystal, excited by lasers and returned to rest at the end | Mølmer–Sørensen $XX(\theta)$ |
| Neutral atom | Rydberg blockade: one atom's excitation shifts its neighbour's level out of reach | CZ, multi-qubit $C_kZ$ |
| Electron spin | Exchange coupling, switched by a gate voltage | $\sqrt{\text{SWAP}}$, CZ |

CZ and a maximal $XX$ gate equal a CNOT up to single-qubit gates, while iSWAP needs two applications. Any one entangling gate together with all single-qubit rotations generates every unitary on $n$ qubits. The restriction to a finite set such as $\lbrace H, T, \text{CNOT}\rbrace$ comes from [error correction](../../technology/quantumcomputing.html#universality), not from the physics.

## Entanglement as a Resource

The four **Bell states** form an orthonormal basis of two qubits:

$$
\lvert\Phi^{\pm}\rangle = \frac{\lvert 00\rangle \pm \lvert 11\rangle}{\sqrt2}, \qquad
\lvert\Psi^{\pm}\rangle = \frac{\lvert 01\rangle \pm \lvert 10\rangle}{\sqrt2}.
$$

A pure state is **entangled** if it is not a product $\lvert\psi_A\rangle\otimes\lvert\psi_B\rangle$. Equivalently, its reduced state is mixed:

$$
\hat\rho_A = \operatorname{Tr}_B\,\lvert\Phi^+\rangle\langle\Phi^+\rvert = \frac{1}{2}\mathbb{1} .
$$

The information is in the correlations, not in either qubit. The **entanglement entropy** $S(\hat\rho_A) = -\operatorname{Tr}\hat\rho_A\ln\hat\rho_A$ is zero for product states and $\ln 2$ (one **ebit**) for a Bell pair.

**No signalling.** Measuring one half of a Bell pair fixes the correlated outcome on the other, but nothing done on one side changes the statistics on the other. The correlation appears only when the two records are compared over an ordinary channel. The correlations do violate Bell inequalities, so they are not the result of shared instructions; see [Bell's Theorem](bell-inequalities-and-tests.html).

Within those limits, entanglement can be spent like a currency:

| Protocol | Consumes | Achieves |
|---|---|---|
| Teleportation | 1 ebit + 2 classical bits | Transfers 1 unknown qubit |
| Superdense coding | 1 ebit + 1 qubit sent | Transfers 2 classical bits |
| Entanglement swapping | 2 ebits (A–B, B–C) + Bell measurement at B | 1 ebit between A and C (basis of quantum repeaters) |

<figure class="fig">
<svg viewBox="0 0 720 250" role="img" aria-label="Teleportation circuit: Alice applies CNOT and Hadamard, measures two qubits, sends two bits, Bob applies X and Z">
  <path class="edge" d="M110 55L430 55"/>
  <path class="edge" d="M110 115L430 115"/>
  <path class="edge" d="M110 175L660 175"/>
  <text class="ti" x="98" y="60" text-anchor="end">|ψ⟩</text>
  <text class="ti" x="98" y="120" text-anchor="end">|0⟩</text>
  <text class="ti" x="98" y="180" text-anchor="end">|0⟩</text>
  <rect class="box" x="131.0" y="96" width="38" height="38" rx="4"/>
  <text class="th" x="150" y="120" text-anchor="middle">H</text>
  <path class="edge" d="M205 115L205 186"/>
  <circle class="head" cx="205" cy="115" r="5"/>
  <circle class="edge" cx="205" cy="175" r="11"/>
  <path class="edge" d="M194 175L216 175"/>
  <path class="edge" d="M290 55L290 126"/>
  <circle class="head" cx="290" cy="55" r="5"/>
  <circle class="edge" cx="290" cy="115" r="11"/>
  <path class="edge" d="M279 115L301 115"/>
  <rect class="box" x="331.0" y="36" width="38" height="38" rx="4"/>
  <text class="th" x="350" y="60" text-anchor="middle">H</text>
  <rect class="box" x="411.0" y="36" width="38" height="38" rx="4"/>
  <text class="th" x="430" y="60" text-anchor="middle">M</text>
  <rect class="box" x="411.0" y="96" width="38" height="38" rx="4"/>
  <text class="th" x="430" y="120" text-anchor="middle">M</text>
  <path class="edge" d="M449 113L528 113"/>
  <path class="edge" d="M528 113L528 156"/>
  <path class="edge" d="M449 53L598 53"/>
  <path class="edge" d="M598 53L598 156"/>
  <path class="edge" d="M449 117L532 117"/>
  <path class="edge" d="M532 117L532 156"/>
  <path class="edge" d="M449 57L602 57"/>
  <path class="edge" d="M602 57L602 156"/>
  <rect class="hot" x="511.0" y="156" width="38" height="38" rx="4"/>
  <text class="th" x="530" y="180" text-anchor="middle">X</text>
  <rect class="hot" x="581.0" y="156" width="38" height="38" rx="4"/>
  <text class="th" x="600" y="180" text-anchor="middle">Z</text>
  <text class="ti" x="668" y="180">|ψ⟩</text>
  <text class="t2" x="178" y="222" text-anchor="middle">share a Bell pair</text>
  <text class="t2" x="360" y="222" text-anchor="middle">Bell measurement</text>
  <text class="t2" x="565" y="222" text-anchor="middle">correct with 2 classical bits</text>
  <text class="th" x="20" y="30">Alice</text>
  <text class="th" x="20" y="205">Bob</text>
</svg>
<figcaption>Teleportation. The top two wires are Alice’s, the bottom one is Bob’s, and double lines carry classical bits. The state leaves Alice’s side (her qubits end in a definite 0 or 1) and is usable on Bob’s only after the two bits arrive, so nothing is copied and nothing outruns light.</figcaption>
</figure>

Teleportation is a working tool, not a curiosity. It moves qubits between modules of a distributed machine, and it is how error-corrected computers apply the gates they cannot do directly ([magic states](../../technology/quantumcomputing.html#fault-tolerant-gates-and-magic-states)).

### Where the speedup comes from

Entanglement is necessary for a quantum speedup on pure states. If it stays small, a classical computer can follow the state with [matrix product states](qm-computational-methods.html#matrix-product-states). It is not sufficient: circuits of $H$, $S$ and CNOT produce highly entangled states and are still easy to simulate (the Gottesman–Knill theorem). The remaining ingredient is **interference** that depends on structure in the problem, such as the periodicity behind Shor's algorithm. The [algorithms](../../technology/quantumcomputing.html#classical-quantum-algorithms-the-foundations) are covered with interactive examples on the companion page.

## Decoherence: Why Quantum Computers Are Hard

Real qubits are [open quantum systems](qm-advanced-formalism.html#open-quantum-systems-and-the-lindblad-equation). Two processes matter most:

- **Energy relaxation**, time $T_1$. The state $\lvert 1\rangle$ decays to $\lvert 0\rangle$, giving its energy to the surroundings. The arrow drifts to the north pole.
- **Pure dephasing**, time $T_\phi$. The qubit's frequency fluctuates, so its phase wanders without any energy exchange. The arrow shrinks toward the $z$ axis.

Relaxation destroys phase too, at half its own rate, which gives the total coherence time

$$
\frac{1}{T_2} = \frac{1}{2T_1} + \frac{1}{T_\phi} \qquad\Longrightarrow\qquad T_2 \le 2T_1 .
$$

A qubit prepared in $\lvert +\rangle$ with $T_1\to\infty$ evolves as

$$
\hat\rho(t) = \frac{1}{2}\begin{pmatrix} 1 & e^{-t/T_2} \\ e^{-t/T_2} & 1 \end{pmatrix}
\;\longrightarrow\; \frac{1}{2}\begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix} .
$$

The superposition becomes a fair coin. The environment has learned which state the qubit is in, and that is enough, whether or not anyone reads the record ([more on the mechanism](formalism.html#decoherence)).

### Measuring coherence, and undoing part of it

Not all dephasing is equal. If the frequency is merely *different* from one run to the next, each run is perfectly coherent and only the average decays. A $\pi$ pulse halfway through swaps the fast and slow halves of the evolution and cancels the error, a **spin echo**. Repeating the trick with many pulses is **dynamical decoupling**, used on idle qubits in every platform.

<figure class="fig">
<svg viewBox="0 0 720 300" role="img" aria-label="Coherence against time for free induction, spin echo and energy relaxation">
  <path class="grid" d="M56 239L616 239"/>
  <text class="t2" x="49" y="243" text-anchor="end">0</text>
  <path class="grid" d="M56 136.5L616 136.5"/>
  <text class="t2" x="49" y="140.5" text-anchor="end">0.5</text>
  <path class="grid" d="M56 34L616 34"/>
  <text class="t2" x="49" y="38" text-anchor="end">1</text>
  <path class="axis" d="M56 239L56 243"/>
  <text class="t2" x="56" y="257" text-anchor="middle">0</text>
  <path class="axis" d="M168 239L168 243"/>
  <text class="t2" x="168" y="257" text-anchor="middle">20</text>
  <path class="axis" d="M280 239L280 243"/>
  <text class="t2" x="280" y="257" text-anchor="middle">40</text>
  <path class="axis" d="M392 239L392 243"/>
  <text class="t2" x="392" y="257" text-anchor="middle">60</text>
  <path class="axis" d="M504 239L504 243"/>
  <text class="t2" x="504" y="257" text-anchor="middle">80</text>
  <path class="axis" d="M616 239L616 243"/>
  <text class="t2" x="616" y="257" text-anchor="middle">100</text>
  <path class="axis" d="M56 34V239H616"/>
  <text class="t2" x="336" y="276" text-anchor="middle">time (μs)</text>
  <text class="t2" x="22" y="22">signal</text>
  <path class="s3" d="M56 34L60 36.4L64 38.8L68 41.2L72 43.5L76 45.8L80 48.1L84 50.4L88 52.6L92 54.8L96 57L100 59.2L104 61.3L108 63.4L112 65.5L116 67.5L120 69.6L124 71.6L128 73.5L132 75.5L136 77.4L140 79.3L144 81.2L148 83.1L152 84.9L156 86.8L160 88.6L164 90.4L168 92.1L172 93.8L176 95.6L180 97.3L184 98.9L188 100.6L192 102.2L196 103.9L200 105.5L204 107L208 108.6L212 110.1L216 111.7L220 113.2L224 114.7L228 116.1L232 117.6L236 119L240 120.4L244 121.8L248 123.2L252 124.6L256 126L260 127.3L264 128.6L268 129.9L272 131.2L276 132.5L280 133.7L284 135L288 136.2L292 137.4L296 138.6L300 139.8L304 141L308 142.2L312 143.3L316 144.4L320 145.6L324 146.7L328 147.8L332 148.8L336 149.9L340 151L344 152L348 153L352 154.1L356 155.1L360 156L364 157L368 158L372 159L376 159.9L380 160.8L384 161.8L388 162.7L392 163.6L396 164.5L400 165.4L404 166.2L408 167.1L412 167.9L416 168.8L420 169.6L424 170.4L428 171.2L432 172L436 172.8L440 173.6L444 174.4L448 175.2L452 175.9L456 176.7L460 177.4L464 178.1L468 178.9L472 179.6L476 180.3L480 181L484 181.6L488 182.3L492 183L496 183.7L500 184.3L504 185L508 185.6L512 186.2L516 186.9L520 187.5L524 188.1L528 188.7L532 189.3L536 189.9L540 190.5L544 191L548 191.6L552 192.2L556 192.7L560 193.3L564 193.8L568 194.3L572 194.9L576 195.4L580 195.9L584 196.4L588 196.9L592 197.4L596 197.9L600 198.4L604 198.9L608 199.3L612 199.8L616 200.3"/>
  <path class="s1" d="M56 34L60 36.2L64 38.3L68 40.5L72 42.6L76 44.7L80 46.8L84 48.8L88 50.8L92 52.8L96 54.8L100 56.8L104 58.7L108 60.7L112 62.6L116 64.4L120 66.3L124 68.1L128 70L132 71.8L136 73.5L140 75.3L144 77L148 78.8L152 80.5L156 82.2L160 83.8L164 85.5L168 87.1L172 88.8L176 90.4L180 91.9L184 93.5L188 95.1L192 96.6L196 98.1L200 99.6L204 101.1L208 102.6L212 104L216 105.5L220 106.9L224 108.3L228 109.7L232 111.1L236 112.4L240 113.8L244 115.1L248 116.4L252 117.7L256 119L260 120.3L264 121.6L268 122.8L272 124.1L276 125.3L280 126.5L284 127.7L288 128.9L292 130.1L296 131.2L300 132.4L304 133.5L308 134.6L312 135.7L316 136.8L320 137.9L324 139L328 140.1L332 141.1L336 142.2L340 143.2L344 144.2L348 145.2L352 146.2L356 147.2L360 148.2L364 149.2L368 150.1L372 151.1L376 152L380 152.9L384 153.8L388 154.8L392 155.7L396 156.5L400 157.4L404 158.3L408 159.1L412 160L416 160.8L420 161.7L424 162.5L428 163.3L432 164.1L436 164.9L440 165.7L444 166.5L448 167.3L452 168L456 168.8L460 169.5L464 170.3L468 171L472 171.7L476 172.4L480 173.2L484 173.9L488 174.6L492 175.2L496 175.9L500 176.6L504 177.3L508 177.9L512 178.6L516 179.2L520 179.8L524 180.5L528 181.1L532 181.7L536 182.3L540 182.9L544 183.5L548 184.1L552 184.7L556 185.3L560 185.9L564 186.4L568 187L572 187.5L576 188.1L580 188.6L584 189.2L588 189.7L592 190.2L596 190.7L600 191.3L604 191.8L608 192.3L612 192.8L616 193.3"/>
  <path class="s2" d="M56 34L60 36.4L64 39.3L68 42.5L72 46.1L76 50.1L80 54.5L84 59.1L88 64L92 69.2L96 74.6L100 80.1L104 85.9L108 91.8L112 97.7L116 103.7L120 109.8L124 115.9L128 121.9L132 127.9L136 133.9L140 139.7L144 145.4L148 151L152 156.5L156 161.8L160 166.9L164 171.8L168 176.6L172 181.1L176 185.4L180 189.5L184 193.4L188 197.1L192 200.6L196 203.9L200 206.9L204 209.8L208 212.5L212 214.9L216 217.2L220 219.4L224 221.3L228 223.1L232 224.8L236 226.3L240 227.6L244 228.9L248 230L252 231L256 232L260 232.8L264 233.5L268 234.2L272 234.8L276 235.3L280 235.8L284 236.2L288 236.6L292 236.9L296 237.2L300 237.4L304 237.6L308 237.8L312 238L316 238.2L320 238.3L324 238.4L328 238.5L332 238.6L336 238.6L340 238.7L344 238.7L348 238.8L352 238.8L356 238.8L360 238.9L364 238.9L368 238.9L372 238.9L376 238.9L380 238.9L384 239L388 239L392 239L396 239L400 239L404 239L408 239L412 239L416 239L420 239L424 239L428 239L432 239L436 239L440 239L444 239L448 239L452 239L456 239L460 239L464 239L468 239L472 239L476 239L480 239L484 239L488 239L492 239L496 239L500 239L504 239L508 239L512 239L516 239L520 239L524 239L528 239L532 239L536 239L540 239L544 239L548 239L552 239L556 239L560 239L564 239L568 239L572 239L576 239L580 239L584 239L588 239L592 239L596 239L600 239L604 239L608 239L612 239L616 239"/>
  <path class="edge dash" d="M56 163.6L616 163.6"/>
  <text class="t2" x="620" y="167.6">1/e</text>
  <text x="224" y="79.1">spin echo, T₂ = 67 μs</text>
  <text x="459.2" y="151.9"></text>
  <text x="224" y="204.2">Ramsey, T₂* ≈ 18 μs</text>
  <text x="620" y="216.3">T₁ = 60 μs</text>
</svg>
<figcaption>Three clocks for one qubit, computed for <em>T</em><sub>1</sub> = 60 μs, pure dephasing time 150 μs, and slow Gaussian frequency drift of 11 kHz rms between shots. A Ramsey experiment sees the drift as decay. An echo pulse halfway through reverses the phase it caused, leaving only the noise that changes within a shot.</figcaption>
</figure>

Drift of this kind is why quoted coherence times come in three flavours, $T_2^{\ast} \le T_2^{\text{echo}} \le 2T_1$, and why a data sheet that says only "$T_2$" is incomplete.

### From coherence time to error rate

A gate of duration $\tau$ cannot be better than its decoherence allows. Averaged over input states, relaxation and dephasing cost a single qubit

$$
\epsilon \approx \frac{\tau}{3}\left(\frac{1}{2T_1} + \frac{1}{T_2}\right)
$$

for $\tau \ll T_1, T_2$. For a 25 ns gate with $T_1 = T_2 = 100$ μs this is $1.3\times10^{-4}$. A 40 ns two-qubit gate exposes two qubits for longer and loses about $5\times10^{-4}$, which is why 99.9% two-qubit fidelity is already close to the ceiling at that coherence. Beyond this floor come miscalibrated pulses, crosstalk between neighbours, leakage, readout error (often the largest single number, near 1%), and in atomic platforms the loss of the atom itself.

### Physical platforms

<figure class="fig">
<svg viewBox="0 0 720 400" role="img" aria-label="Coherence time against two-qubit gate time for four platforms on log axes, with diagonals of constant operation count">
  <text class="t2" x="55" y="343" text-anchor="end">10 μs</text>
  <text class="t2" x="55" y="266.8" text-anchor="end">1 ms</text>
  <text class="t2" x="55" y="190.5" text-anchor="end">100 ms</text>
  <text class="t2" x="55" y="114.2" text-anchor="end">10 s</text>
  <text class="t2" x="55" y="38" text-anchor="end">1000 s</text>
  <path class="axis" d="M62 339L62 343"/>
  <text class="t2" x="62" y="357" text-anchor="middle">10 ns</text>
  <path class="axis" d="M182 339L182 343"/>
  <text class="t2" x="182" y="357" text-anchor="middle">100 ns</text>
  <path class="axis" d="M302 339L302 343"/>
  <text class="t2" x="302" y="357" text-anchor="middle">1 μs</text>
  <path class="axis" d="M422 339L422 343"/>
  <text class="t2" x="422" y="357" text-anchor="middle">10 μs</text>
  <path class="axis" d="M542 339L542 343"/>
  <text class="t2" x="542" y="357" text-anchor="middle">100 μs</text>
  <path class="axis" d="M662 339L662 343"/>
  <text class="t2" x="662" y="357" text-anchor="middle">1 ms</text>
  <path class="axis" d="M62 34V339H662"/>
  <text class="t2" x="362" y="376" text-anchor="middle">two-qubit gate time</text>
  <text class="t2" x="28" y="22">coherence time</text>
  <path class="edge dash" stroke-opacity="0.5" d="M62 339L662 148.4"/>
  <text class="t2" x="343.1" y="240.7" text-anchor="end">10³ gates</text>
  <path class="edge dash" stroke-opacity="0.5" d="M62 262.8L662 72.1"/>
  <text class="t2" x="343.1" y="164.4" text-anchor="end">10⁵ gates</text>
  <path class="edge dash" stroke-opacity="0.5" d="M62 186.5L541.6 34.1"/>
  <text class="t2" x="343.1" y="88.2" text-anchor="end">10⁷ gates</text>
  <path class="edge dash" stroke-opacity="0.5" d="M62 110.2L300.8 34.4"/>
  <text class="t2" x="155.4" y="71.6" text-anchor="end">10⁹ gates</text>
  <rect class="w1" x="98.1" y="254" width="83.9" height="58.4" rx="5"/>
  <text x="190" y="270.2">Superconducting</text>
  <rect class="w2" x="422" y="53.9" width="203.9" height="94.4" rx="5"/>
  <text x="633.9" y="106.2">Trapped ion</text>
  <rect class="w3" x="218.1" y="106.4" width="83.9" height="42" rx="5"/>
  <text x="310" y="132.4">Neutral atom</text>
  <rect class="w4" x="71.5" y="213.1" width="120" height="28.9" rx="5"/>
  <text x="199.5" y="232.6">Silicon spin</text>
</svg>
<figcaption>Ranges of published two-qubit gate time and qubit coherence time. Each diagonal is a fixed number of gates per coherence time. On coherence alone, atoms and ions should win by orders of magnitude. Their best measured gate errors are nonetheless within a factor of about ten of superconducting ones, because imperfect control dominates long before coherence runs out. What they pay is time: each trapped-ion gate takes hundreds to thousands of times longer.</figcaption>
</figure>

| Platform | What the qubit is | How it is read out | Main physical difficulty |
|---|---|---|---|
| Superconducting circuits | Two lowest levels of a transmon | Shift of a coupled microwave resonator | Material defects limit $T_1$; must run at about 10 mK |
| Trapped ions | Two hyperfine or optical levels | Fluorescence: one state glows, the other stays dark | Slow gates; heating of the ions' motion |
| Neutral atoms | Two hyperfine levels, with Rydberg states used during gates | Fluorescence imaging | Atom loss; slow imaging and reloading |
| Silicon spins | Electron or nuclear spin in a quantum dot | Spin converted to charge, then sensed | Device-to-device variation; charge noise |
| Photons | Path, polarization, time bin or squeezed light | Photon counting or homodyne detection | Photons do not interact; loss replaces decoherence |
| Topological (proposed) | Shared parity of distant Majorana modes | Interferometric parity measurement | Existence of the modes is still disputed |

Fidelities, system sizes and roadmaps change by the month and are kept in one place, the [hardware comparison](../../technology/quantumcomputing.html#building-quantum-computers-from-theory-to-hardware).

## Quantum Error Correction

Two facts seem to forbid it. An unknown state cannot be copied, and looking at a qubit collapses it. Both obstacles disappear once one asks a more careful question: not "what is the state?" but "do these two qubits agree?".

### The three-qubit example

The bit-flip code uses $\lvert 0\rangle_L = \lvert 000\rangle$ and $\lvert 1\rangle_L = \lvert 111\rangle$, so a logical state is $\alpha\lvert 000\rangle + \beta\lvert 111\rangle$ (an entangled state, not three copies). The parities $Z_1Z_2$ and $Z_2Z_3$ are $+1$ on both codewords, so measuring them reveals nothing about $\alpha$ or $\beta$. A single bit flip changes the parities in a pattern that identifies the flipped qubit:

| Error | $Z_1Z_2$ | $Z_2Z_3$ | Correction |
|---|---|---|---|
| None | $+1$ | $+1$ | None |
| $X_1$ | $-1$ | $+1$ | $X_1$ |
| $X_2$ | $-1$ | $-1$ | $X_2$ |
| $X_3$ | $+1$ | $-1$ | $X_3$ |

### Why continuous errors are not a problem

An analogue computer fails because small errors accumulate and cannot be told apart from the signal. A qubit also has continuous parameters, so why does it not suffer the same fate?

Suppose qubit 1 is over-rotated by a small angle, $e^{-i\epsilon X_1/2} = \cos\frac{\epsilon}{2} - i\sin\frac{\epsilon}{2}\,X_1$. The encoded state becomes a superposition of "nothing happened" and "$X_1$ happened". The parity measurement distinguishes exactly those two cases, so it *projects* onto one of them:

- with probability $\cos^2(\epsilon/2)$ the syndrome is $(+1,+1)$ and the state is now exactly the original;
- with probability $\sin^2(\epsilon/2)$ it is $(-1,+1)$ and the state has a complete bit flip, which is then corrected exactly.

For $\epsilon = 0.1$ the second case occurs once in 400 rounds. Measurement, the process that makes quantum states fragile, is what digitizes the noise. By linearity, a code that corrects $X$, $Z$ and $Y = iXZ$ on a qubit corrects *any* error on it, including entanglement with the environment. Shor's nine-qubit code (1995) was the first to do so, and Steane's seven-qubit code followed.

The example also shows the limit. **Coherent** errors (the same small rotation in every round) are digitized only as fast as they are measured. Between measurements their amplitudes add rather than their probabilities, so a systematic miscalibration is worse than random noise of the same size.

### Surface codes, qLDPC codes and the threshold

Scaling this idea up needs codes that protect against both error types, checks that touch only nearby qubits, and a physical error rate below a threshold near 1%. That story, with the measured results from 2023 to 2026, is told under [Quantum Error Correction](../../technology/quantumcomputing.html#quantum-error-correction-protecting-quantum-information) on the companion page.

## See also

- [Qubits to Hardware](../../technology/quantumcomputing.html): circuits, algorithms, codes and today's machines.
- [Advanced Formalism](qm-advanced-formalism.html): density matrices, channels and the Lindblad equation behind the noise models here.
- [Bell's Theorem](bell-inequalities-and-tests.html): the experimental case for entanglement.
- [Computational Methods](qm-computational-methods.html#worked-example-a-damped-driven-qubit-in-qutip): simulating a driven, damped qubit.
- [Superconductivity](../condensed-matter/): the state of matter behind the Josephson junction.
