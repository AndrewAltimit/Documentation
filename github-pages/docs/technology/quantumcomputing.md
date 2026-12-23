---
layout: docs
title: "Quantum Computing: Qubits to Hardware"
description: "Qubits, gates and circuits, the algorithms and their real speedups, error correction, the machines that exist in December 2026, and how to program them."
permalink: /docs/technology/quantumcomputing.html
---

After this page you should be able to follow a quantum circuit amplitude by amplitude, say which problems get a real speedup and why, and judge a hardware announcement. It moves from one qubit to algorithms, then to error correction and the machines. How qubits are built and controlled is on [The Physics of Qubits](../physics/quantum-mechanics/qm-computing.html); proofs are on [Quantum Algorithms Research](../advanced/quantum-algorithms-research/).

## Overview

A classical computer with $n$ bits is in one of $2^n$ configurations. An $n$-qubit register is described by $2^n$ complex **amplitudes**, one per configuration, and a gate can change all of them at once. The popular summary, "it tries every answer in parallel", leaves out the catch: measuring the register returns only $n$ bits, sampled with probabilities set by the amplitudes. A useful algorithm has to make the amplitudes of wrong answers cancel and those of right answers add up *before* the measurement.

| Concept | What it means | Role in algorithms |
|---------|---------------|--------------------|
| **Superposition** | A state is a weighted combination of basis states, with complex weights | Lets one circuit act on exponentially many basis states |
| **Entanglement** | A multi-qubit state that is not a product of single-qubit states | Without a lot of it, a classical computer can simulate the circuit |
| **Interference** | Amplitudes add like waves and can cancel | Concentrates probability on the answer before measurement |

## Qubits {#building-blocks-from-bits-to-qubits}

### State and measurement

A single qubit's state is a unit vector in $\mathbb{C}^2$, written in Dirac (bra-ket) notation over the computational basis $\{|0\rangle, |1\rangle\}$:

$$|\psi\rangle = \alpha|0\rangle + \beta|1\rangle, \qquad \alpha, \beta \in \mathbb{C}, \qquad |\alpha|^2 + |\beta|^2 = 1$$

Measuring in the computational basis gives 0 with probability $|\alpha|^2$ and 1 with probability $|\beta|^2$ (the **Born rule**). The state then becomes the observed basis state. A measurement cannot recover $\alpha$ and $\beta$ themselves. Estimating them takes many identically prepared copies, and the **no-cloning theorem** rules out copying an unknown state to make those copies.

### The Bloch sphere

A global phase has no observable effect, so any pure single-qubit state can be written with two real angles:

$$|\psi\rangle = \cos\frac{\theta}{2}\,|0\rangle + e^{i\varphi}\sin\frac{\theta}{2}\,|1\rangle, \qquad 0 \le \theta \le \pi, \quad 0 \le \varphi < 2\pi$$

This maps every pure state to a point on the unit sphere, with $|0\rangle$ at the north pole and $|1\rangle$ at the south. The polar angle sets the measurement probabilities, $\cos^2(\theta/2)$ and $\sin^2(\theta/2)$. The azimuth $\varphi$ is a relative phase: a computational-basis measurement cannot see it, but the next gate can. Single-qubit gates are rotations of the sphere.

{% include lab.html id="qubit" title="One qubit" caption="Each button applies a gate; the dashed line is its rotation axis. Drag the sphere to turn it. Start from |0⟩ and compare H, H with H, Z, H: the Z in the middle changes no probability when it acts, yet it flips the final answer with certainty. Then try H, T, H, where a smaller phase gives an 85/15 split. X on |+⟩ does nothing at all, because |+⟩ lies on the axis." %}

The sequence H, Z, H is the smallest quantum algorithm. The first $H$ spreads the amplitude over two branches, $Z$ flips the sign of one, and the second $H$ makes the branches interfere, turning a phase nobody could observe into an outcome of 1 every time. Every algorithm on this page is an elaboration of that pattern.

### Multiple qubits and entanglement {#from-one-qubit-to-many-the-magic-of-entanglement}

The joint state of several qubits lives in the **tensor product** of their spaces, so $n$ qubits need $2^n$ amplitudes:

$$|\psi\rangle = \sum_{x \in \{0,1\}^n} c_x\,|x\rangle, \qquad \sum_x |c_x|^2 = 1$$

Storing that vector classically takes $2^n$ complex numbers. At 16 bytes each, 50 qubits already need about 18 petabytes. This is why brute-force classical simulation stops being feasible at around 50 generic qubits. Simulators that exploit structure (tensor networks, stabilizer methods, belief propagation) can go much further on circuits that have little entanglement or a special form.

A state is **entangled** if it cannot be factored as $|a\rangle \otimes |b\rangle$. The four maximally entangled two-qubit **Bell states** are

$$|\Phi^{\pm}\rangle = \frac{|00\rangle \pm |11\rangle}{\sqrt{2}}, \qquad |\Psi^{\pm}\rangle = \frac{|01\rangle \pm |10\rangle}{\sqrt{2}}$$

Measuring either qubit of $|\Phi^+\rangle$ gives a uniformly random bit, and the other qubit then always matches it. Two shared classical coins can do that much. The difference is that the correlation is also perfect in the $X$ basis (equal) and the $Y$ basis (opposite), and at angles in between it is stronger than any shared classical data allows, which is what [Bell tests](../physics/quantum-mechanics/bell-inequalities-and-tests.html) measure. Entanglement cannot transmit information faster than light, because each party's local outcomes are uniformly random.

Two limits keep the exponential state space in perspective:

- **Holevo bound.** $n$ qubits can carry at most $n$ bits of classical information that can be read out, despite needing $2^n$ amplitudes to describe.
- **Entanglement is necessary but not sufficient.** Circuits built only from Clifford gates ($H$, $S$, CNOT) can create highly entangled states, yet the **Gottesman–Knill theorem** shows they can be simulated efficiently on a classical computer.

### Mixed states and noise {#the-mathematical-foundations-why-it-all-works}

A real qubit leaks information into its surroundings, and its state is then a **density matrix** $\rho$ rather than a vector. On the Bloch sphere, noise pulls the arrow inside the ball. Two time constants summarize it: relaxation ($T_1$) drags the arrow toward $|0\rangle$, and dephasing shrinks its equatorial part, with coherence time $T_2 \le 2T_1$. Where these come from and how they are measured is covered on [The Physics of Qubits](../physics/quantum-mechanics/qm-computing.html#decoherence-why-quantum-computers-are-hard).

## Gates and Circuits {#quantum-gates-programming-the-quantum-world}

Quantum gates are unitary matrices, so every gate is reversible, and a gate is fixed by what it does to the basis states. Measurement is the only irreversible step in the model. A circuit is drawn as one horizontal wire per qubit, with time running left to right.

### Common gates

| Gate | Matrix | Action |
|------|--------|--------|
| Pauli-$X$ | $\begin{pmatrix}0&1\\1&0\end{pmatrix}$ | Bit flip, $\lvert 0\rangle \leftrightarrow \lvert 1\rangle$ (quantum NOT); a $\pi$ rotation about $x$ |
| Pauli-$Y$ | $\begin{pmatrix}0&-i\\i&0\end{pmatrix}$ | Bit and phase flip; a $\pi$ rotation about $y$ |
| Pauli-$Z$ | $\begin{pmatrix}1&0\\0&-1\end{pmatrix}$ | Phase flip; $\lvert 1\rangle \mapsto -\lvert 1\rangle$ |
| Hadamard $H$ | $\tfrac{1}{\sqrt{2}}\begin{pmatrix}1&1\\1&-1\end{pmatrix}$ | $\lvert 0\rangle \mapsto \lvert +\rangle$, $\lvert 1\rangle \mapsto \lvert -\rangle$; swaps the $Z$ and $X$ bases |
| Phase $S$ | $\begin{pmatrix}1&0\\0&i\end{pmatrix}$ | Quarter turn about $z$; $S^2 = Z$ |
| $T$ | $\begin{pmatrix}1&0\\0&e^{i\pi/4}\end{pmatrix}$ | Eighth turn about $z$; $T^2 = S$. The non-Clifford gate in the standard universal set |
| $R_z(\lambda)$ | $\begin{pmatrix}e^{-i\lambda/2}&0\\0&e^{i\lambda/2}\end{pmatrix}$ | Arbitrary rotation about $z$ (similarly $R_x$, $R_y$) |
| CNOT (CX) | $4\times 4$, below | Flips the target when the control is $\lvert 1\rangle$ |
| CZ | $\operatorname{diag}(1,1,1,-1)$ | Phase flip on $\lvert 11\rangle$; symmetric in its two qubits. Native on many superconducting chips |

With the control as the first (left) qubit, in the basis ordering $|00\rangle, |01\rangle, |10\rangle, |11\rangle$:

$$\text{CNOT} = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 0 & 1 \\ 0 & 0 & 1 & 0 \end{pmatrix}$$

Qiskit orders qubits little-endian (qubit 0 is the rightmost bit), so its printed matrices show CNOT with rows and columns permuted. Check the convention before comparing matrices across tools.

### Universality

A gate set is **universal** if it can approximate any unitary to arbitrary precision. $\{H, T, \text{CNOT}\}$ (Clifford + $T$) is the standard choice. By the **Solovay–Kitaev theorem**, accuracy $\epsilon$ costs only $O(\log^c(1/\epsilon))$ gates for a small constant $c$. For single-qubit rotations, number-theoretic Clifford + $T$ synthesis reaches the optimal $O(\log(1/\epsilon))$. Hardware uses native gate sets instead, for example $\{\sqrt{X}, R_z, \text{CZ}\}$ on IBM devices, or Mølmer–Sørensen/ZZ gates on trapped ions. A **transpiler** rewrites circuits into the native set and routes two-qubit gates onto the chip's connectivity graph. Routing inserts SWAP gates where the graph lacks a direct link.

Clifford gates alone are not universal and can be simulated classically. The $T$ gate supplies the missing "quantumness". On error-corrected hardware, $T$ gates are the expensive part (see [magic states](#fault-tolerant-gates-and-magic-states)).

### A first circuit: the Bell pair

<figure class="fig">
<svg viewBox="0 0 720 190" role="img" aria-label="Bell circuit: Hadamard then CNOT then measurement of both qubits">
  <path class="edge" d="M90 55L570 55"/>
  <text class="t2" x="80" y="60" text-anchor="end">q0: |0⟩</text>
  <path class="edge" d="M90 125L570 125"/>
  <text class="t2" x="80" y="130" text-anchor="end">q1: |0⟩</text>
  <rect class="box" x="171.0" y="36" width="38" height="38" rx="4"/>
  <text class="th" x="190" y="60" text-anchor="middle">H</text>
  <path class="edge" d="M350 55L350 136"/>
  <circle class="head" cx="350" cy="55" r="5"/>
  <circle class="edge" cx="350" cy="125" r="11"/>
  <path class="edge" d="M339 125L361 125"/>
  <rect class="box" x="551.0" y="36" width="38" height="38" rx="4"/>
  <text class="th" x="570" y="60" text-anchor="middle">M</text>
  <rect class="box" x="551.0" y="106" width="38" height="38" rx="4"/>
  <text class="th" x="570" y="130" text-anchor="middle">M</text>
  <path class="edge" d="M589 53L650 53"/>
  <path class="edge" d="M589 57L650 57"/>
  <path class="edge" d="M589 123L650 123"/>
  <path class="edge" d="M589 127L650 127"/>
  <path class="edge dash" d="M270 30L270 145"/>
  <text class="t2" x="270" y="168" text-anchor="middle">(|00⟩ + |10⟩)/√2</text>
  <path class="edge dash" d="M460 30L460 145"/>
  <text class="t2" x="460" y="168" text-anchor="middle">(|00⟩ + |11⟩)/√2</text>
</svg>
<figcaption>Preparing $\lvert\Phi^+\rangle$, with the state written underneath at each stage ($q_0$ first). Measurement gives 00 or 11, each half the time, and never 01 or 10.</figcaption>
</figure>

### Build your own

The simulator below holds all eight amplitudes of three qubits and applies each column exactly. A column with a control dot acts only on the branches where that qubit is 1, so a dot above an X is a CNOT.

{% include lab.html id="quantum-circuit" title="Three-qubit circuit" caption="Choose a gate, then tap a cell to place it; tap again to remove it. Step moves the point at which the state is shown. In the Bell pair and GHZ circuits, watch the entanglement readouts jump to 1 bit when the CNOT acts. In Bernstein–Vazirani, a hidden string (10) written into phases by one oracle call is read out with certainty." %}

The Bernstein–Vazirani preset is worth stepping through. The bottom qubit is prepared in $|-\rangle$, an eigenstate of X with eigenvalue $-1$. A CNOT onto it therefore leaves it alone and multiplies the *control's* $|1\rangle$ branch by $-1$ instead. This is **phase kickback**, the mechanism by which oracles write their answers into phases.

## Foundational Algorithms {#classical-quantum-algorithms-the-foundations}

Most quantum algorithms follow the same template:

1. **Prepare** a uniform superposition with Hadamards.
2. **Query** a function in superposition through an **oracle** $U_f$. Written as a phase oracle, $|x\rangle \mapsto (-1)^{f(x)}|x\rangle$, it encodes $f$ into relative phases. This is [phase kickback](#build-your-own).
3. **Interfere** the branches with a transform (Hadamard layer, quantum Fourier transform, or reflection) so that a global property of $f$ shows up as a basis state.
4. **Measure**, and post-process classically if needed.

### Deutsch–Jozsa and the query model

$f:\{0,1\}^n \to \{0,1\}$ is promised to be either **constant** or **balanced** (equal numbers of 0 and 1 outputs). A deterministic classical algorithm needs $2^{n-1}+1$ queries in the worst case. Deutsch–Jozsa needs one. After $H^{\otimes n}$, a phase-oracle query, and $H^{\otimes n}$ again, the amplitude of $|0^n\rangle$ is

$$\frac{1}{2^n}\sum_{x}(-1)^{f(x)}$$

That amplitude has magnitude 1 if $f$ is constant and 0 if $f$ is balanced. The separation shrinks against a *randomized* classical algorithm, which answers correctly with high probability after a few queries. Deutsch–Jozsa therefore mainly illustrates the method. **Bernstein–Vazirani** (recovering a hidden string $s$ from $f(x) = s\cdot x$) and **Simon's algorithm** (finding a hidden XOR period) follow the same pattern. Simon's algorithm gives an exponential separation even against randomized algorithms, and it directly inspired Shor.

### Grover's algorithm {#grovers-algorithm-searching-the-unsearchable}

Given an oracle that recognizes $M$ marked items among $N$, a classical search needs about $N/M$ calls. Grover's algorithm needs

$$k \approx \frac{\pi}{4}\sqrt{\frac{N}{M}}$$

Each iteration has two steps. The **oracle** flips the sign of the marked amplitudes, which changes no probability. The **diffusion** step $2|s\rangle\langle s| - I$, with $|s\rangle$ the uniform superposition, reflects every amplitude about the average. The marked amplitude is now far below the average, so the reflection throws it far above.

{% include lab.html id="grover" title="Grover's algorithm, one step at a time" caption="Keep pressing Next. The oracle turns the marked bar over; diffusion reflects every bar about the dashed mean. The success probability climbs to nearly 1 and then falls again if you continue: the algorithm overshoots. Raise M and the peak comes sooner." %}

**Why it overshoots.** Two reflections make a rotation. In the plane spanned by the marked and unmarked superpositions, each iteration turns the state by $2\theta$ with $\sin\theta = \sqrt{M/N}$, so after $k$ iterations the success probability is $\sin^2\big((2k+1)\theta\big)$. For $N = 1024$ and $M = 1$, 25 iterations give 0.9995. When $M$ is unknown, use quantum counting (below) or a sequence of growing guesses.

**It cannot be improved.** The Bennett–Bernstein–Brassard–Vazirani bound shows that any quantum algorithm needs $\Omega(\sqrt N)$ calls for unstructured search. Brute force therefore does not put NP-complete problems within reach.

**In practice the gain is hard to collect.** A quadratic speedup counts oracle calls, but an error-corrected oracle call is slow. Suppose the oracle takes 10,000 sequential Toffoli gates at 10 μs each:

<figure class="fig">
<svg viewBox="0 0 720 370" role="img" aria-label="Log-log plot of time against search space size for one classical core, a million classical cores and Grover search with a 0.1 second oracle; the quantum line crosses the single core at two times ten to the sixteen items after 143 days">
  <path class="grid" d="M64 314L664 314"/>
  <text class="t2" x="57" y="318" text-anchor="end">10⁰</text>
  <path class="grid" d="M64 244L664 244"/>
  <text class="t2" x="57" y="248" text-anchor="end">10⁴</text>
  <path class="grid" d="M64 174L664 174"/>
  <text class="t2" x="57" y="178" text-anchor="end">10⁸</text>
  <path class="grid" d="M64 104L664 104"/>
  <text class="t2" x="57" y="108" text-anchor="end">10¹²</text>
  <path class="grid" d="M64 34L664 34"/>
  <text class="t2" x="57" y="38" text-anchor="end">10¹⁶</text>
  <path class="axis" d="M64 314L64 318"/>
  <text class="t2" x="64" y="332" text-anchor="middle">10¹⁰</text>
  <path class="axis" d="M173.1 314L173.1 318"/>
  <text class="t2" x="173.1" y="332" text-anchor="middle">10¹⁴</text>
  <path class="axis" d="M282.2 314L282.2 318"/>
  <text class="t2" x="282.2" y="332" text-anchor="middle">10¹⁸</text>
  <path class="axis" d="M391.3 314L391.3 318"/>
  <text class="t2" x="391.3" y="332" text-anchor="middle">10²²</text>
  <path class="axis" d="M500.4 314L500.4 318"/>
  <text class="t2" x="500.4" y="332" text-anchor="middle">10²⁶</text>
  <path class="axis" d="M609.5 314L609.5 318"/>
  <text class="t2" x="609.5" y="332" text-anchor="middle">10³⁰</text>
  <path class="axis" d="M64 34V314H664"/>
  <text class="t2" x="364" y="351" text-anchor="middle">items searched, N</text>
  <text class="t2" x="30" y="22">expected time (s)</text>
  <path class="s1" d="M64 301.8L480.5 34.5"/>
  <path class="s3" d="M209.9 313.2L644.5 34.3"/>
  <path class="s2" d="M64 245.8L664 53.3"/>
  <path class="edge dash" d="M64 182.8L664 182.8"/>
  <text class="t2" x="70" y="176.8">1 year</text>
  <circle class="f2" cx="238.3" cy="189.9" r="5"/>
  <circle class="f2" cx="565.6" cy="84.9" r="5"/>
  <text x="431.6" y="53.2" text-anchor="end">1 core</text>
  <text x="438.8" y="204">10⁶ cores</text>
  <text x="361.4" y="128.2" text-anchor="start" transform="rotate(-19 361.4 128.2)">Grover, 0.1 s per oracle call</text>
  <text class="t2" x="248.6" y="210.1">143 days</text>
  <text class="t2" x="555.8" y="105.1">390,000 years</text>
</svg>
<figcaption>A quadratic speedup against real clock speeds. Classical: 10⁹ checks per second per core. Quantum: one fault-tolerant oracle call of 10,000 sequential Toffoli gates at 10 μs each, or 0.1 s. Grover overtakes one core only after 143 days of computing, and overtakes a million cores only after 390,000 years.</figcaption>
</figure>

### Shor's algorithm {#shors-algorithm-the-killer-app}

Shor's algorithm (1994) factors an $n$-bit integer $N$ in polynomial time: $O(n^3)$ gates with schoolbook arithmetic, and less with faster multiplication. The best known classical method, the general number field sieve, runs in sub-exponential time $\exp\!\big(O(n^{1/3}(\log n)^{2/3})\big)$. The algorithm reduces factoring to **order finding**:

```mermaid
flowchart LR
    A["Pick a < N with<br/>gcd(a, N) = 1"] --> C["Quantum:<br/>find order r<br/>of a mod N"]
    C --> E{"r even, and<br/>a^(r/2) not -1<br/>mod N?"}
    E -- yes --> G["gcd(a^(r/2) ± 1, N)<br/>gives factors"]
    E -- no --> A
```

Shor's insight is that a period is a global property, and interference is good at those. Prepare a superposition of all exponents $x$, compute $a^x \bmod N$ into a second register, and the first register is left in an even comb of values spaced by the unknown order $r$, with an unknown offset. The Fourier transform discards the offset and turns the spacing $r$ into a spacing $2^n/r$ that a measurement can read.

<figure class="fig">
<svg viewBox="0 0 720 300" role="img" aria-label="Probability of each measured value from 0 to 511 in Shor order finding for a equals 2, N equals 21: six sharp peaks at multiples of 512 over 6">
  <path class="grid" d="M52 239L692 239"/>
  <text class="t2" x="45" y="243" text-anchor="end">0</text>
  <path class="grid" d="M52 187.8L692 187.8"/>
  <text class="t2" x="45" y="191.8" text-anchor="end">0.05</text>
  <path class="grid" d="M52 136.5L692 136.5"/>
  <text class="t2" x="45" y="140.5" text-anchor="end">0.1</text>
  <path class="grid" d="M52 85.2L692 85.2"/>
  <text class="t2" x="45" y="89.2" text-anchor="end">0.15</text>
  <path class="axis" d="M59.4 239L59.4 243"/>
  <text class="t2" x="59.4" y="257" text-anchor="middle">0</text>
  <path class="axis" d="M163.6 239L163.6 243"/>
  <text class="t2" x="163.6" y="257" text-anchor="middle">85</text>
  <path class="axis" d="M269 239L269 243"/>
  <text class="t2" x="269" y="257" text-anchor="middle">171</text>
  <path class="axis" d="M373.2 239L373.2 243"/>
  <text class="t2" x="373.2" y="257" text-anchor="middle">256</text>
  <path class="axis" d="M477.4 239L477.4 243"/>
  <text class="t2" x="477.4" y="257" text-anchor="middle">341</text>
  <path class="axis" d="M582.9 239L582.9 243"/>
  <text class="t2" x="582.9" y="257" text-anchor="middle">427</text>
  <path class="axis" d="M687.1 239L687.1 243"/>
  <text class="t2" x="687.1" y="257" text-anchor="middle">512</text>
  <path class="axis" d="M52 34V239H692"/>
  <text class="t2" x="372" y="276" text-anchor="middle">measured value k of the 9-qubit counting register</text>
  <text class="t2" x="18" y="22">probability</text>
  <path class="s1" d="M59.4 239V68.2M158.7 239V238.3M159.9 239V237.8M161.1 239V236.6M162.3 239V231.7M163.6 239V122.2M164.8 239V209.8M166 239V234.3M167.2 239V237.2M168.5 239V238M264.1 239V238M265.3 239V237.2M266.6 239V234.3M267.8 239V209.8M269 239V122.2M270.2 239V231.7M271.5 239V236.6M272.7 239V237.8M273.9 239V238.3M373.2 239V68.2M472.5 239V238.3M473.8 239V237.8M475 239V236.6M476.2 239V231.7M477.4 239V122.2M478.7 239V209.8M479.9 239V234.3M481.1 239V237.2M482.3 239V238M578 239V238M579.2 239V237.2M580.4 239V234.3M581.7 239V209.8M582.9 239V122.2M584.1 239V231.7M585.3 239V236.6M586.6 239V237.8M587.8 239V238.3"/>
  <text class="t2" x="59.4" y="60.2" text-anchor="middle">0</text>
  <text class="t2" x="163.6" y="114.2" text-anchor="middle">1/6</text>
  <text class="t2" x="269" y="114.2" text-anchor="middle">2/6</text>
  <text class="t2" x="373.2" y="60.2" text-anchor="middle">3/6</text>
  <text class="t2" x="477.4" y="114.2" text-anchor="middle">4/6</text>
  <text class="t2" x="582.9" y="114.2" text-anchor="middle">5/6</text>
</svg>
<figcaption>Order finding for <em>a</em> = 2, <em>N</em> = 21, computed exactly. The powers of 2 modulo 21 repeat with period <em>r</em> = 6, so the Fourier transform piles the probability onto multiples of 512/6 ≈ 85.3. A measured 427 gives 427/512 ≈ 0.834, whose best fraction with denominator below 21 is 5/6: the period is 6, and gcd(2³ − 1, 21) = 7 is a factor.</figcaption>
</figure>

In the language of the next section, the quantum part estimates the eigenphases $s/r$ of the modular-multiplication unitary $U_a|y\rangle = |ay \bmod N\rangle$ using [phase estimation](#quantum-phase-estimation). The same approach solves discrete logarithms, including over elliptic curves. Shor's algorithm therefore breaks RSA, Diffie–Hellman, and elliptic-curve cryptography alike. It is an instance of the **hidden subgroup problem** over abelian groups. No efficient algorithm is known for the non-abelian cases that would cover graph isomorphism or lattice problems.

**What it would take.** All of these assume a 0.1% gate error rate:

| Estimate | Target | Physical qubits | Time | Key assumption |
|---|---|---|---|---|
| Gidney and Ekerå, 2019 | RSA-2048 | 20 million | 8 hours | Surface code, nearest-neighbor grid, 1 μs cycle |
| Gidney, May 2025 | RSA-2048 | Under 1 million | Under a week | Same hardware; better arithmetic, denser storage, magic-state cultivation |
| Pinnacle architecture, February 2026 | RSA-2048 | Under 100,000 | About a month | qLDPC codes, which need long-range connections |
| Google Quantum AI and collaborators, March 2026 | 256-bit elliptic curve | Under 500,000 | Minutes | Surface code, planar grid; circuit details withheld |
| Cain et al., March 2026 | 256-bit elliptic curve | 10,000–26,000 | Days at the upper end | Movable neutral atoms, high-rate codes |

The 2026 entries are preprints. Elliptic-curve keys fall first because they are shorter. See [Cryptography](#cryptography) for what this means for deployed systems.

### Speedup summary

| Algorithm | Problem | Classical cost | Quantum cost | Speedup |
|-----------|---------|----------------|--------------|---------|
| Deutsch–Jozsa | Constant vs balanced (promise) | $2^{n-1}+1$ deterministic | 1 query | Exponential vs deterministic only |
| Simon | Hidden XOR period | $\Omega(2^{n/2})$ | $O(n)$ queries | Exponential |
| Shor | Factoring, discrete log | Sub-exponential (GNFS) | Polynomial | Super-polynomial |
| Grover | Unstructured search | $\Theta(N)$ | $\Theta(\sqrt{N})$ | Quadratic, provably optimal |
| Hamiltonian simulation | Time evolution of quantum systems | Exponential in general | Polynomial | Exponential (believed) |
| Sorting (comparison) | Sort $n$ items | $\Theta(n\log n)$ | $\Omega(n\log n)$ | None |

## Algorithmic Primitives {#modern-quantum-algorithms-beyond-the-classics}

Fault-tolerant algorithms are mostly built from a small set of reusable subroutines.

### Quantum Fourier transform

The QFT maps $|x\rangle \mapsto \frac{1}{\sqrt{2^n}}\sum_{y} e^{2\pi i xy/2^n}|y\rangle$ using $O(n^2)$ gates, or fewer if the tiny rotations are dropped. The classical FFT needs $O(n2^n)$ operations on the same vector. The QFT cannot be used to compute Fourier coefficients directly, though, because they are stored in amplitudes that measurement cannot read. It is useful only inside algorithms such as phase estimation, where the output is a single basis state.

### Quantum phase estimation

Given a unitary $U$ and an eigenstate $|u\rangle$ with $U|u\rangle = e^{2\pi i\phi}|u\rangle$, **quantum phase estimation (QPE)** writes $\phi$ to $t$ bits of precision into an ancilla register. It does this with controlled-$U^{2^j}$ operations followed by an inverse QFT. QPE underlies Shor's algorithm (eigenphases of modular multiplication) and quantum chemistry (energies as eigenphases of $e^{-iHt}$). Precision $\epsilon$ costs $O(1/\epsilon)$ applications of $U$, the **Heisenberg limit**. Sampling a classical estimator would need $O(1/\epsilon^2)$. Modern variants use a single ancilla with classical post-processing (iterative, Bayesian, or robust phase estimation), which suits early fault-tolerant hardware.

### Amplitude amplification and estimation

**Amplitude amplification** generalizes Grover's algorithm. If an algorithm $A$ succeeds with probability $p$, then about $\frac{\pi}{4\sqrt{p}}$ rounds of $Q = -A S_0 A^{-1} S_f$ raise the success probability close to 1. $S_f$ flips the phase of good states and $S_0$ flips the phase of $|0\rangle$. A classical approach that simply repeats $A$ needs about $1/p$ runs.

**Amplitude estimation** runs phase estimation on $Q$ to estimate $p$ to additive error $\epsilon$ with $O(1/\epsilon)$ calls to $A$, against $O(1/\epsilon^2)$ for Monte Carlo sampling. **Quantum counting** is the special case where $A$ is the uniform superposition, so it estimates the number of marked items $M$. This quadratic Monte Carlo speedup is behind most proposed quantum finance applications, such as derivative pricing. Resource estimates put those applications firmly in the fault-tolerant era.

### Hamiltonian simulation

Simulating $e^{-iHt}$ for a local or sparse Hamiltonian $H$ was Feynman's original motivation. It remains the application with the strongest case for exponential advantage. The main methods:

| Method | Idea | Cost scaling (simplified) |
|--------|------|---------------------------|
| Product formulas (Trotter–Suzuki) | Split $H = \sum_j H_j$ and alternate short evolutions under each term | Polynomial in $t$ and $1/\epsilon$; simple, with small constants in practice |
| Linear combination of unitaries / Taylor series | Implement a truncated series of $e^{-iHt}$ with ancilla-controlled Pauli terms | $\tilde O(t \log(1/\epsilon))$ |
| Qubitization / quantum signal processing | Block-encode $H$, then apply polynomial transformations to it | $O(\alpha t + \log(1/\epsilon))$, optimal in query complexity |

**Quantum singular value transformation (QSVT)** generalizes qubitization. It applies a polynomial function to the singular values of a block-encoded matrix, and Hamiltonian simulation, amplitude amplification, phase estimation, and linear-system solving all turn out to be special cases of it.

### Linear systems (HHL) and its fine print

The Harrow–Hassidim–Lloyd algorithm (2009) prepares a state proportional to $A^{-1}|b\rangle$ in time polylogarithmic in the dimension $N$, for a sparse, well-conditioned $A$. The exponential speedup comes with conditions:

- The input $|b\rangle$ has to be loaded efficiently. For arbitrary data that requires quantum random-access memory, which does not exist at scale.
- The output is a quantum state, not a vector. Reading all $N$ entries would cancel the speedup, so HHL is useful only when a few summary quantities such as $\langle x|M|x\rangle$ are needed.
- The cost grows with the condition number $\kappa$ (polynomially, and linearly in optimal variants).

Starting with Ewin Tang's 2018 recommendation-systems result, **dequantization** work has shown that many proposed quantum machine-learning speedups based on HHL-style linear algebra disappear if the classical algorithm gets comparable sampling access to its input. The remaining exponential speedups come from problems whose input is itself quantum or implicitly defined, such as simulating physics.

### Quantum walks

Quantum walks are the quantum analog of random walks. On a line, a quantum walk spreads a distance proportional to $t$ (ballistically), whereas a classical random walk spreads as $\sqrt{t}$. Walk-based algorithms give a quadratic speedup for spatial search on suitable graphs and solve element distinctness in $O(N^{2/3})$ queries, which is optimal. On specially constructed graphs, such as glued trees, they give exponential speedups.

## Near-Term Algorithms {#algorithms-for-todays-quantum-computers}

Without error correction, useful circuits have to stay shallow. **Variational quantum algorithms** hand the outer optimization loop to a classical computer and use the quantum processor only to estimate expectation values of short parameterized circuits.

```mermaid
flowchart LR
    P["Parameters θ"] --> Q["Quantum: run circuit<br/>U(θ), measure"]
    Q --> E["Average shots<br/>to get cost C(θ)"]
    E --> O["Classical:<br/>propose new θ"]
    O --> P
```

| Algorithm | Goal | Cost function | Main obstacles |
|-----------|------|---------------|----------------|
| **VQE** (variational quantum eigensolver) | Ground-state energy of a molecule or material | $\langle\psi(\theta)\rvert H\lvert\psi(\theta)\rangle$ | Measurement cost (many Pauli terms), ansatz expressivity, noise |
| **QAOA** (quantum approximate optimization) | Approximate solutions to combinatorial problems (MaxCut, scheduling) | Expected cost of sampled bitstrings | No demonstrated advantage over good classical heuristics at useful sizes |
| **Variational classifiers / quantum kernels** | Machine learning on classical data | Classification loss | Data loading, trainability, dequantization |

**Barren plateaus** limit how far all of these scale. For expressive or deep random ansätze, and for global cost functions, gradients vanish exponentially in the number of qubits, so optimization needs exponentially many measurement shots. Recent theory suggests a trade-off: ansätze that provably avoid barren plateaus often have enough structure to be simulated classically. This has shifted near-term research toward problem-inspired circuits and away from generic "quantum neural networks".

### Error mitigation

Error *mitigation* reduces the bias in measured expectation values without the qubit overhead of error *correction*. It pays for this with extra circuit runs, and the number of runs usually grows exponentially with circuit size.

| Technique | How it works |
|-----------|--------------|
| Zero-noise extrapolation (ZNE) | Run at deliberately amplified noise levels and extrapolate the results to zero noise |
| Probabilistic error cancellation (PEC) | Learn the noise model and sample "inverse-noise" circuits. Unbiased, but the sampling overhead is exponential |
| Probabilistic error amplification (PEA) | Learn the noise, then amplify it in a controlled way for ZNE. Used in IBM's 2023 "utility" experiment |
| Measurement error mitigation | Calibrate and invert the readout confusion matrix |
| Dynamical decoupling | Insert pulse sequences on idle qubits to cancel slow dephasing |

A related approach is **sample-based quantum diagonalization** (SQD). The quantum computer only proposes important electronic configurations, and a classical supercomputer diagonalizes the Hamiltonian in the subspace they span. This avoids VQE's measurement bottleneck and has been run with 50 to 100+ qubits in IBM–RIKEN "quantum-centric supercomputing" work, though so far without any accuracy advantage over the best classical methods.

## Complexity and Limits {#the-deeper-theory-quantum-complexity-and-fundamental-limits}

**BQP** (bounded-error quantum polynomial time) is the class of decision problems a quantum computer solves in polynomial time with error probability at most 1/3. Its known relationships to classical classes:

```mermaid
flowchart BT
    P["P"] --> BPP["BPP"]
    BPP --> BQP["BQP<br/>(factoring, discrete log,<br/>quantum simulation)"]
    BQP --> PP["PP"]
    PP --> PSPACE["PSPACE"]
    P --> NP["NP<br/>(SAT, TSP decision)"]
    NP --> PP
    NP -.-|"relationship unknown;<br/>NP-complete believed outside BQP"| BQP
    BQP --> QMA["QMA<br/>(local Hamiltonian problem)"]
    NP --> QMA
    QMA --> PP
```

- $\text{BPP} \subseteq \text{BQP} \subseteq \text{PP} \subseteq \text{PSPACE}$. None of these inclusions has been proven strict, since that would settle open questions about classical complexity too.
- Factoring is in BQP and is not known to be in BPP. It is also not believed to be NP-complete. Quantum computers are therefore not expected to solve NP-complete problems efficiently, and Grover's bound rules out a brute-force route.
- **QMA** is the quantum analog of NP: a quantum proof that a quantum verifier checks. Its canonical complete problem, estimating the ground-state energy of a local Hamiltonian, is QMA-complete. Even quantum computers therefore cannot find ground states efficiently in general. Chemistry algorithms depend on preparing a good initial state.
- Raz and Tal (2018) built an oracle relative to which BQP is not contained in the polynomial hierarchy. This is evidence, not proof, that quantum computers can do things that classical computers cannot even with layers of nondeterminism.

### Quantum advantage experiments {#quantum-supremacy-crossing-the-classical-frontier}

"Quantum supremacy" (Preskill, 2012), now usually called **quantum advantage**, is a demonstration that a quantum device performs *some* well-defined task beyond practical reach of classical computers. Better classical simulation methods have repeatedly narrowed early claims. The field now puts more weight on tasks whose answers can be *verified* and on tasks that are useful in their own right.

| Year | Group / device | Task | Claim | Later developments |
|------|----------------|------|-------|--------------------|
| 2019 | Google Sycamore (53 qubits) | Random circuit sampling (RCS) | 200 s vs. an estimated 10,000 years | Tensor-network simulations (2021–2022) produced comparable samples in hours to days |
| 2020–21 | USTC Jiuzhang (photonic) and Zuchongzhi (superconducting) | Gaussian boson sampling; RCS | Classical cost of $10^{9}$ years or more | Partially challenged by approximate classical samplers |
| 2023 | IBM Eagle (127 qubits) | Kicked-Ising dynamics with error mitigation ("utility") | Accurate expectation values beyond brute-force simulation | Reproduced within weeks by tensor-network and belief-propagation methods |
| 2024 | Google Willow (105 qubits) | RCS | Under 5 min vs. about $10^{25}$ years on Frontier | Still standing; the task has no application |
| 2025 | D-Wave Advantage2 prototype | Quench dynamics of spin glasses (annealing) | Beyond-classical simulation of a materials problem | Classical groups disputed it with tensor-network and neural-network simulations |
| 2025 | Google Willow, "Quantum Echoes" | Out-of-time-order correlators (OTOCs) | About 13,000× faster than the best classical algorithm on Frontier, and **verifiable** by repeating the experiment | A companion preprint applied the method to NMR molecular-structure problems as a proof of principle |
| 2025 | Quantinuum Helios (98 ions) | RCS at high fidelity | Beyond classical simulation | Same caveat: no application |
| 2026 | IBM Heron with partners (three preprints, July) | Sampling encoded circuits; Floquet dynamics on up to 74 qubits; operator Loschmidt echo on 56 qubits | Leading classical methods failed to converge or disagreed with one another | No classical reproduction found as of December 2026; not yet peer reviewed. With no reference value, trust rests on internal consistency checks |

## Quantum Error Correction {#quantum-error-correction-protecting-quantum-information}

Physical qubits fail at rates around $10^{-3}$ per operation. Shor's algorithm or a serious chemistry calculation needs more than $10^{9}$ operations with a good chance that none of them fails, so errors have to be corrected rather than just made rarer. Three features of quantum mechanics make this harder than classical error correction:

- **No cloning.** An unknown state cannot be copied for majority voting.
- **Continuous errors.** Small over-rotations are possible, not just discrete flips. Measuring a syndrome projects them onto discrete Pauli errors ($X$, $Z$, or $Y = iXZ$), so correcting Paulis is enough ([worked example](../physics/quantum-mechanics/qm-computing.html#quantum-error-correction)).
- **Measurement destroys superposition.** The code has to reveal *which error* occurred without revealing *the encoded data*.

### From the repetition code to stabilizer codes

The three-qubit bit-flip code encodes $|0\rangle_L = |000\rangle$ and $|1\rangle_L = |111\rangle$, which is entanglement, not copying. Measuring the **parities** $Z_1Z_2$ and $Z_2Z_3$ with ancilla qubits locates a single bit flip without measuring any individual qubit. The logical superposition $\alpha|000\rangle + \beta|111\rangle$ survives. Phase flips need the same construction in the Hadamard basis. Codes that combine both types of protection are described compactly by their **stabilizers**: a commuting group of Pauli operators that leave every codeword unchanged. Any error that anticommutes with some stabilizer shows up in the measured syndrome. (See the [stabilizer formalism](../advanced/quantum-algorithms-research/#stabilizer-codes) for the algebra.)

A code is labeled $[[n, k, d]]$: $n$ physical qubits encode $k$ logical qubits with distance $d$, and it corrects up to $\lfloor (d-1)/2 \rfloor$ arbitrary errors.

| Code | Parameters | Notes |
|------|------------|-------|
| Shor code | $[[9,1,3]]$ | First QEC code (1995); a bit-flip code nested inside a phase-flip code |
| Steane code | $[[7,1,3]]$ | CSS code built from the classical Hamming code; transversal Clifford gates |
| Five-qubit code | $[[5,1,3]]$ | The smallest code that corrects an arbitrary single-qubit error |
| Rotated surface code | $[[d^2, 1, d]]$ plus $d^2-1$ ancillas | 2D nearest-neighbor checks and a threshold near 1%. The workhorse of superconducting roadmaps |
| Color codes | $[[n,1,d]]$ on 2D lattices | Transversal Clifford gates; demonstrated on trapped ions and superconducting qubits |
| Bivariate bicycle ("gross") code | $[[144,12,12]]$ | A quantum LDPC code: 12 logical qubits in 288 physical qubits (including checks), versus several thousand for surface codes of the same distance. Needs long-range couplers; IBM's chosen architecture |

The surface code generalizes the idea to two dimensions. Each check measures the parity of two or four neighbors and nothing else:

<figure class="fig">
<svg viewBox="0 0 720 330" role="img" aria-label="Distance-5 rotated surface code: 25 data qubits on a grid with alternating X and Z checks, one X error chain and its two flagged checks">
  <path class="w4" d="M70 55A23.0 23.0 0 0 1 116 55Z"/>
  <path class="w4" d="M162 55A23.0 23.0 0 0 1 208 55Z"/>
  <rect class="w1" x="70" y="55" width="46" height="46"/>
  <rect class="w4" x="116" y="55" width="46" height="46"/>
  <rect class="w1" x="162" y="55" width="46" height="46"/>
  <rect class="w4" x="208" y="55" width="46" height="46"/>
  <path class="w1" d="M254 55A23.0 23.0 0 0 1 254 101Z"/>
  <path class="w1" d="M70 101A23.0 23.0 0 0 0 70 147Z"/>
  <rect class="w4" x="70" y="101" width="46" height="46"/>
  <rect class="w1" x="116" y="101" width="46" height="46"/>
  <rect class="w4" x="162" y="101" width="46" height="46"/>
  <rect class="w1" x="208" y="101" width="46" height="46"/>
  <rect class="w1" x="70" y="147" width="46" height="46"/>
  <rect class="w4" x="116" y="147" width="46" height="46"/>
  <rect class="w1" x="162" y="147" width="46" height="46"/>
  <rect class="w4" x="208" y="147" width="46" height="46"/>
  <path class="w1" d="M254 147A23.0 23.0 0 0 1 254 193Z"/>
  <path class="w1" d="M70 193A23.0 23.0 0 0 0 70 239Z"/>
  <rect class="w4" x="70" y="193" width="46" height="46"/>
  <rect class="w1" x="116" y="193" width="46" height="46"/>
  <rect class="w4" x="162" y="193" width="46" height="46"/>
  <rect class="w1" x="208" y="193" width="46" height="46"/>
  <path class="w4" d="M116 239A23.0 23.0 0 0 0 162 239Z"/>
  <path class="w4" d="M208 239A23.0 23.0 0 0 0 254 239Z"/>
  <circle class="head" cx="70" cy="55" r="6"/>
  <circle class="head" cx="116" cy="55" r="6"/>
  <circle class="head" cx="162" cy="55" r="6"/>
  <circle class="head" cx="208" cy="55" r="6"/>
  <circle class="head" cx="254" cy="55" r="6"/>
  <circle class="head" cx="70" cy="101" r="6"/>
  <circle class="head" cx="116" cy="101" r="6"/>
  <circle class="head" cx="162" cy="101" r="6"/>
  <circle class="head" cx="208" cy="101" r="6"/>
  <circle class="head" cx="254" cy="101" r="6"/>
  <circle class="head" cx="70" cy="147" r="6"/>
  <circle class="head" cx="116" cy="147" r="6"/>
  <circle class="f2" cx="162" cy="147" r="9"/>
  <text class="inv th" x="162" y="151.5" text-anchor="middle">X</text>
  <circle class="f2" cx="208" cy="147" r="9"/>
  <text class="inv th" x="208" y="151.5" text-anchor="middle">X</text>
  <circle class="head" cx="254" cy="147" r="6"/>
  <circle class="head" cx="70" cy="193" r="6"/>
  <circle class="head" cx="116" cy="193" r="6"/>
  <circle class="head" cx="162" cy="193" r="6"/>
  <circle class="head" cx="208" cy="193" r="6"/>
  <circle class="head" cx="254" cy="193" r="6"/>
  <circle class="head" cx="70" cy="239" r="6"/>
  <circle class="head" cx="116" cy="239" r="6"/>
  <circle class="head" cx="162" cy="239" r="6"/>
  <circle class="head" cx="208" cy="239" r="6"/>
  <circle class="head" cx="254" cy="239" r="6"/>
  <circle class="s2" cx="139.0" cy="124.0" r="11"/>
  <text class="th" x="139" y="129" text-anchor="middle">!</text>
  <circle class="s2" cx="231.0" cy="124.0" r="11"/>
  <text class="th" x="231" y="129" text-anchor="middle">!</text>
  <circle class="head" cx="360" cy="62" r="6"/>
  <text x="382" y="67">data qubit (25)</text>
  <rect class="w1" x="349" y="88" width="22" height="22"/>
  <text x="382" y="104">Z check: parity of its corners, detects X errors</text>
  <rect class="w4" x="349" y="126" width="22" height="22"/>
  <text x="382" y="142">X check, detects Z errors</text>
  <circle class="f2" cx="360" cy="175" r="9"/>
  <text class="inv th" x="360" y="179.5" text-anchor="middle">X</text>
  <text x="382" y="180">bit-flip error</text>
  <circle class="s2" cx="360" cy="213" r="11"/>
  <text class="th" x="360" y="218" text-anchor="middle">!</text>
  <text x="382" y="218">check that reports −1</text>
  <text class="t2" x="349" y="256">Only the ends of an error chain are visible.</text>
  <text class="t2" x="349" y="275">The decoder infers the likeliest chain between them.</text>
</svg>
<figcaption>A distance-5 rotated surface code: 25 data qubits and 24 checks. Two neighbouring bit flips cancel on the check they share and light up only the checks at each end. A logical error needs a chain of at least five flips across the patch, or three that fool the decoder into completing it the wrong way.</figcaption>
</figure>

### The error-correction cycle

```mermaid
flowchart LR
    D["Entangle ancillas<br/>with data qubits"] --> M["Measure<br/>ancillas"]
    M --> DEC["Classical decoder,<br/>about 1 μs per round"]
    DEC --> F["Update record<br/>of errors"]
    F --> D
```

The decoder is a real-time classical computation that is easy to overlook. A superconducting surface code produces a syndrome round about every microsecond. If decoding falls behind, a backlog builds up and the computation stalls. Real-time decoding on FPGAs, ASICs, and GPUs, for example with NVIDIA CUDA-Q QEC, is now a research area in its own right.

### Threshold theorem and scaling

More qubits mean more protection but also more places for errors to occur. The **threshold theorem** says which effect wins: if the physical error rate $p$ is below a threshold $p_{\text{th}}$, logical errors can be suppressed as far as needed at polylogarithmic overhead. For the surface code $p_{\text{th}} \approx 1\%$, and the logical error rate per round scales roughly as

$$p_L \approx A\left(\frac{p}{p_{\text{th}}}\right)^{(d+1)/2}$$

for odd $d$. Raising the distance by 2 divides $p_L$ by the **suppression factor** $\Lambda \approx p_{\text{th}}/p$. Because $\Lambda$ is compounded, small improvements in physical error rate pay off enormously:

<figure class="fig">
<svg viewBox="0 0 720 390" role="img" aria-label="Logical error per cycle against code distance on a log axis: Willow surface code falls by 2.14 per step and Helios color code by 12 per step">
  <path class="grid" d="M58 34L658 34"/>
  <text class="t2" x="51" y="38" text-anchor="end">10⁻²</text>
  <path class="grid" d="M58 87.6L658 87.6"/>
  <text class="t2" x="51" y="91.6" text-anchor="end">10⁻⁴</text>
  <path class="grid" d="M58 141.3L658 141.3"/>
  <text class="t2" x="51" y="145.3" text-anchor="end">10⁻⁶</text>
  <path class="grid" d="M58 194.9L658 194.9"/>
  <text class="t2" x="51" y="198.9" text-anchor="end">10⁻⁸</text>
  <path class="grid" d="M58 248.5L658 248.5"/>
  <text class="t2" x="51" y="252.5" text-anchor="end">10⁻¹⁰</text>
  <path class="grid" d="M58 302.2L658 302.2"/>
  <text class="t2" x="51" y="306.2" text-anchor="end">10⁻¹²</text>
  <path class="axis" d="M70 329L70 333"/>
  <text class="t2" x="70" y="347" text-anchor="middle">3</text>
  <path class="axis" d="M118 329L118 333"/>
  <text class="t2" x="118" y="347" text-anchor="middle">7</text>
  <path class="axis" d="M166 329L166 333"/>
  <text class="t2" x="166" y="347" text-anchor="middle">11</text>
  <path class="axis" d="M214 329L214 333"/>
  <text class="t2" x="214" y="347" text-anchor="middle">15</text>
  <path class="axis" d="M286 329L286 333"/>
  <text class="t2" x="286" y="347" text-anchor="middle">21</text>
  <path class="axis" d="M406 329L406 333"/>
  <text class="t2" x="406" y="347" text-anchor="middle">31</text>
  <path class="axis" d="M526 329L526 333"/>
  <text class="t2" x="526" y="347" text-anchor="middle">41</text>
  <path class="axis" d="M646 329L646 333"/>
  <text class="t2" x="646" y="347" text-anchor="middle">51</text>
  <path class="axis" d="M58 34V329H658"/>
  <text class="t2" x="358" y="366" text-anchor="middle">code distance d</text>
  <text class="t2" x="24" y="22">logical error per cycle</text>
  <path class="s1" d="M70 38.9L118 56.7"/>
  <path class="s1 dash" d="M118 56.7L646 251.6"/>
  <path class="s2" d="M70 67.8L94 98.9L118 122.5"/>
  <path class="s2 dash" d="M118 122.5L262 296.2"/>
  <path class="s4 dash" d="M70 60.8L286 302.2"/>
  <circle class="f1" cx="70" cy="38.9" r="4.5"/>
  <circle class="f1" cx="94" cy="47.8" r="4.5"/>
  <circle class="f1" cx="118" cy="56.7" r="4.5"/>
  <circle class="f2" cx="70" cy="67.8" r="4.5"/>
  <circle class="f2" cx="94" cy="98.9" r="4.5"/>
  <circle class="f2" cx="118" cy="122.5" r="4.5"/>
  <path class="edge dash" d="M58 248.5L658 248.5"/>
  <text class="t2" x="304" y="265.5">10⁻¹⁰: enough for billions of logical gates</text>
  <text x="322" y="122">Willow, surface code: Λ = 2.14</text>
  <text x="298" y="310.2">Helios, color code: Λ ≈ 12</text>
  <text x="298" y="323.9"></text>
  <text class="t2" x="245.2" y="217.8">rule of thumb, p = 10⁻³: Λ = 10</text>
</svg>
<figcaption>Error suppression as measured (dots, solid) and extrapolated (dashed). Willow figures are the reported distance-7 rate and Λ; Helios figures are the reported rates at distances 3, 5 and 7. At constant Λ, a 10⁻¹⁰ error rate would take distance 51 (5,201 physical qubits) in the first case and distance 17 (217 data qubits plus checks) in the second. Extrapolation assumes no error floor, which no experiment has tested that far.</figcaption>
</figure>

**Worked example.** With $p = 10^{-3}$, $\Lambda = 10$ and $A = 0.1$, a target of $p_L = 10^{-12}$ needs $(d+1)/2 = 11$, so $d = 21$. A rotated surface-code patch uses $2d^2 - 1 = 881$ physical qubits. That is the origin of the "about 1,000 physical per logical" rule of thumb. qLDPC codes, better decoders and lower physical error rates are the ways to beat it.

### Fault-tolerant gates and magic states

Clifford gates can be applied to surface-code qubits cheaply, through lattice surgery or by tracking them in software. Non-Clifford gates such as $T$ cannot be applied qubit by qubit in this code, and the Eastin–Knill theorem says no code gets a universal set that way. They are implemented by consuming **magic states** $|T\rangle = T|+\rangle$. Magic states are prepared noisily and then purified by **magic-state distillation**, which traditionally takes up most of the machine. **Magic-state cultivation** (Gidney, Shutty and Jones, 2024) grows high-fidelity $T$ states in place at a fraction of the cost, and it is one reason resource estimates fell sharply. Google demonstrated it on Willow ([arXiv:2512.13908](https://arxiv.org/abs/2512.13908), published in *Science* in October 2026), cutting the error 40-fold to a state fidelity of 0.9999(1) while keeping 8% of attempts.

### Experimental milestones

| Year | Result |
|------|--------|
| 2023 | Google: a distance-5 surface code slightly outperforms distance 3, the first sign of scaling |
| 2023 | Harvard, MIT and QuEra: circuits on up to 48 logical qubits on reconfigurable neutral atoms, mostly with error detection |
| 2024 | Google Willow: surface-code memory **below threshold** at $d = 3, 5, 7$, with $\Lambda = 2.14(2)$ and 0.143% error per cycle on 101 qubits. The $d=7$ logical qubit outlives the best physical qubit by a factor of 2.4 ([*Nature* 638, 920](https://arxiv.org/abs/2408.13687)) |
| 2025 | Quantinuum Helios: 48 error-corrected logical qubits at a 2:1 encoding ratio, and 94 logical qubits in an error-detected GHZ state |
| 2025 | Harvard, MIT and collaborators: all the ingredients of a universal fault-tolerant architecture on up to 448 neutral atoms, including 2.14(13)× below-threshold surface codes and hundreds of logical teleportations ([arXiv:2506.20661](https://arxiv.org/abs/2506.20661), *Nature* 649, 39) |
| 2026 (Oct) | Quantinuum Helios: color codes at $d = 3, 5, 7$ with $\Lambda \approx 12$ and error rates down to $5\times10^{-6}$ per cycle; logical two-qubit Cliffords at $7\times10^{-5}$ for $d = 5$. Company paper, not yet peer reviewed |
| 2026 (Dec) | Quantinuum and NVIDIA: universal computation in the high-rate $[[30,8,3]]$ qLDPC code, with a GPU decoding in real time ([arXiv:2612.02257](https://arxiv.org/abs/2612.02257)) |

What has not been shown by anyone: a logical error rate near $10^{-10}$, or a long algorithm on many logical qubits at once.

## Hardware Platforms {#building-quantum-computers-from-theory-to-hardware}

DiVincenzo's criteria (2000) still frame the engineering problem. A quantum computer needs well-defined, scalable qubits; reliable initialization; coherence times much longer than gate times; a universal gate set; and qubit-specific measurement. No platform leads on every criterion.

| Platform | Qubit | Best two-qubit fidelity | Two-qubit gate time | Connectivity | Representative systems | Main players |
|----------|-------|----------------------------|--------------|--------------|---------------------------|--------------|
| **Superconducting** | Transmon circuit at about 10 mK | About 99.7–99.9% | 20–100 ns | Fixed nearest-neighbor; long-range couplers emerging | About 100–150 qubits per current chip | Google, IBM, Rigetti, IQM, USTC, AWS |
| **Trapped ion** | Hyperfine or optical levels of Yb⁺, Ba⁺, Ca⁺ | 99.92% across all pairs of a 98-qubit machine; above 99.99% in a two-qubit laboratory test (IonQ, 2025) | 10–500 µs | All-to-all, by moving ions | Up to 98 qubits | Quantinuum, IonQ, AQT |
| **Neutral atom** | Rb, Cs, Sr or Yb atoms in optical tweezers, coupled through Rydberg states | 99.85%, or 99.94% discarding runs with atom loss (2026) | ~0.2–1 µs | Atoms moved mid-circuit | Up to 448 atoms in error-correction experiments; 6,100 trapped | QuEra, Pasqal, Atom Computing, Infleqtion |
| **Photonic** | Polarization, path, time bins, squeezed light | Gates are probabilistic or measurement-based | — | Set by optical routing | Special-purpose samplers | PsiQuantum, Xanadu, Quandela |
| **Silicon spin** | Electron or hole spins in quantum dots | ~99% and above | ~100 ns | Nearest-neighbor | Tens of qubits at most | Intel, Diraq, Quantum Motion |
| **Topological** | Majorana zero modes in nanowires | Not demonstrated | — | — | Test devices; interpretation disputed | Microsoft |

Figures are representative of published results to December 2026. Best-device numbers and whole-machine averages are not comparable with each other, which is why the source matters.

### Superconducting circuits

A transmon is an anharmonic LC oscillator whose inductor is a Josephson junction. Its lowest two levels serve as the qubit, controlled by microwave pulses inside a dilution refrigerator. The 2025 Nobel Prize in Physics (Clarke, Devoret, Martinis) recognized the 1980s experiments showing macroscopic quantum tunnelling and energy quantization in such circuits, the physical foundation of the platform. Gates are fast and fabrication borrows from the chip industry. The limits are coherence times of roughly 100 µs in large processors (a tantalum-on-silicon transmon reached 1.68 ms in 2025), fixed wiring, and the cryogenic I/O needed for thousands of control lines. Google's 105-qubit **Willow** (2024) set the superconducting error-correction milestones above. IBM moved away from ever-larger chips (Condor, 1,121 qubits, 2023) toward quality and modularity: **Heron** (133–156 qubits), **Nighthawk** (120 qubits on a square lattice; revision 2 in August 2026 runs circuits of more than 7,500 gates), and **Loon** (a test chip with the long-range couplers that qLDPC codes need).

### Trapped ions

Identical atomic ions held in radio-frequency traps have coherence times of seconds or more and the highest gate fidelities of any platform. They are also slow, with gates taking microseconds to hundreds of microseconds. Quantinuum's QCCD architecture shuttles ions between zones to give all-to-all connectivity. Its **Helios** system (November 2025; 98 barium ions; 99.92% two-qubit fidelity across all pairs) has the best whole-machine fidelity reported. IonQ, which bought Oxford Ionics in 2025, is pursuing electronically controlled traps built with standard chip fabrication.

### Neutral atoms

Optical tweezers hold arrays of single atoms. Entangling gates excite pairs into Rydberg states, whose strong interactions make the gates possible. Arrays can be rearranged during a computation, which gives nonlocal connectivity well suited to error-correcting codes, and they scale well: tweezer arrays of more than 6,000 atoms were demonstrated in 2025. The difficulties are atom loss, slower cycle times, and continuously reloading atoms during long computations. The same hardware also runs in **analog** mode as a programmable quantum simulator, for example QuEra's Aquila on Amazon Braket.

### Photonics, spins, and topological qubits

- **Photonic** systems operate at room temperature, apart from their detectors, and use existing fiber networks. Photons barely interact, so entangling gates are probabilistic. Fault-tolerant designs rely on **fusion-based** or measurement-based computation with very large numbers of components.
- **Silicon spin qubits** are tiny and compatible with CMOS manufacturing, and could in principle reach millions of qubits per chip. They are at an earlier stage, with device variability and wiring as the main problems.
- **Topological qubits** would store information non-locally in Majorana zero modes and be protected by the physics itself. Whether anyone has made one is disputed. Microsoft's "Majorana 1" (February 2025) came with a *Nature* paper whose editors noted that it was not evidence for Majorana zero modes. "Majorana 2" (June 2026) reported a state living 20 seconds, but critics point out that only one type of measurement was shown, which would fit a long-lived classical bit equally well. A related 2018 paper was retracted in 2021.

## Roadmaps and Outlook {#the-current-landscape-nisq-era-and-practical-progress}

John Preskill named the **NISQ** (noisy intermediate-scale quantum) era in 2018: devices of 50 to a few hundred qubits without error correction. The field is now leaving it. Current work targets **early fault-tolerant** machines with tens to hundreds of logical qubits, able to run about a million logical operations (Preskill's "megaquop" regime), before full-scale fault tolerance.

| Published target | Who | What |
|---|---|---|
| 2027 | IBM | Nighthawk r3: 520 qubits, 10,000-gate circuits; two linked for 1,040 qubits |
| 2027 | Quantinuum | Sol: 192 physical qubits |
| 2029 | IBM | Starling: 200 logical qubits, $10^8$ gates |
| 2029 | Quantinuum | Apollo: described as fully fault tolerant |
| 2033 and after | IBM | Blue Jay: 2,000 logical qubits, $10^9$ gates |

These are vendor goals, not results, and dates slip: IBM's Kookaburra processor, on the roadmap for 2026, had not been announced when this page was checked in December 2026. DARPA's **Quantum Benchmarking Initiative** is the main independent review of whether any design can be worth more than it costs by 2033. By October 2026 six companies had reached its final stage: Microsoft, PsiQuantum, Atom Computing, Diraq, IBM and IonQ.

The open engineering problems:

- **Overhead.** Reducing the physical-to-logical qubit ratio (qLDPC codes, better decoders, cheaper magic states).
- **Scale-out.** Wiring, cryogenics, and control electronics for $10^4$ to $10^6$ qubits; modular architectures linked by microwave or optical interconnects.
- **Real-time classical co-processing.** Decoding, feed-forward, and hybrid HPC integration.
- **Algorithms with verified value.** Problems where a fault-tolerant machine with a few hundred logical qubits beats the best classical methods. The strongest candidates are in chemistry and materials simulation.

## Applications {#real-world-applications-where-quantum-computing-will-make-a-difference}

| Area | Key algorithms | Nature of the speedup | Status, December 2026 |
|------|----------------|-----------------------|-----------------------|
| Condensed-matter physics | Hamiltonian simulation, analog simulation | Exponential (believed) | The most credible near-term use; first advantage claims are here |
| Chemistry and materials | Phase estimation, qubitization, sample-based diagonalization | Exponential for some strongly correlated systems (believed, debated) | Targets such as FeMoco or cytochrome P450 need hundreds to thousands of logical qubits; no advantage yet |
| Cryptanalysis | Shor | Super-polynomial | Far beyond current machines, but drives the migration now |
| Finance and Monte Carlo | Amplitude estimation | Quadratic | Overheads currently cancel the gain |
| Optimization | QAOA, annealing, Grover-type search, decoded quantum interferometry | Mostly quadratic or unproven | No demonstrated practical advantage over classical heuristics |
| Machine learning | Quantum kernels, singular-value methods | Often dequantized; exponential for quantum data | Research |

Press coverage often cites pilot projects in the lower rows. Running on quantum hardware is not the same as beating a laptop.

### Cryptography

Shor's algorithm breaks RSA, finite-field Diffie–Hellman, and elliptic-curve cryptography. Grover's algorithm only halves the effective key length of symmetric ciphers and hashes, so AES-256 and SHA-256/384 remain adequate. The threat is real today because of **harvest now, decrypt later**: traffic recorded now can be decrypted once a large enough machine exists.

- **NIST standards (August 2024):** FIPS 203 **ML-KEM** (Kyber) for key encapsulation, FIPS 204 **ML-DSA** (Dilithium) and FIPS 205 **SLH-DSA** (SPHINCS+) for signatures. **HQC** (selected in March 2025 as a backup KEM based on codes) and **FN-DSA** (Falcon, planned as FIPS 206) were still being standardized in late 2026.
- **Deadlines:** NIST IR 8547, final since October 2026, deprecates quantum-vulnerable public-key algorithms after 2030 and disallows them after 2035.
- **Deployment:** hybrid key exchange (X25519 combined with ML-KEM-768) is already the default in major browsers, Cloudflare, and OpenSSH.

See [Cryptography](cybersecurity/cryptography.html) for migration and [Cryptography: Foundations & Post-Quantum](../advanced/cryptography/) for the mathematics.

## Programming Quantum Computers {#getting-started-programming-quantum-computers}

Quantum programs are ordinary classical programs that build circuits, compile them for a specific device, submit them as jobs, and post-process the measurement statistics.

```mermaid
flowchart TD
    A["Algorithm / application<br/>(Python, Q#)"] --> B["SDK builds circuit<br/>Qiskit, Cirq, PennyLane, CUDA-Q, Braket SDK"]
    B --> C["Transpiler / compiler<br/>native gates, qubit layout, routing, optimization"]
    C --> D["Cloud runtime / job queue<br/>primitives: Sampler, Estimator"]
    D --> E["Control system<br/>pulse generation, real-time feedback, decoding"]
    E --> F["QPU"]
    F -->|"bitstrings / expectation values"| D
    B -. "local testing" .-> S["Simulators<br/>statevector, stabilizer, tensor-network, GPU"]
```

### Frameworks

| Framework | Maintainer | Strengths (versions as of December 2026) |
|-----------|------------|-----------|
| **Qiskit** 2.6 | IBM | The largest ecosystem, a strong transpiler, and the Runtime primitives. Tutorials written before 2024 use `execute` and `BackendV1`, which are gone |
| **Cirq** 1.8 | Google | Fine control of circuits and moments for Google hardware; pairs with `qsim` and `Stim` |
| **PennyLane** 0.45 | Xanadu | Differentiable programming with JAX, PyTorch, and TensorFlow; variational algorithms; runs on many backends |
| **CUDA-Q** | NVIDIA | C++/Python kernels, GPU-accelerated simulation, hybrid HPC workflows, QEC and decoder libraries |
| **Amazon Braket SDK** | AWS | One API across several hardware vendors, plus managed simulators |
| **QDK** (`qdk` on PyPI) | Microsoft | Q# and OpenQASM, plus fault-tolerant **resource estimation** |
| **Stim** | Google (open source) | Very fast stabilizer-circuit simulation, the standard tool for QEC research |

### Bell state in Qiskit

The Qiskit 2.x example below runs locally with the reference sampler, then on IBM hardware through Qiskit Runtime. All jobs now go through **primitives**: `SamplerV2` for bitstring counts and `EstimatorV2` for expectation values. Circuits have to be transpiled to the backend's instruction set architecture (ISA) before they are submitted.

```python
# pip install qiskit qiskit-ibm-runtime
from qiskit import QuantumCircuit
from qiskit.primitives import StatevectorSampler

qc = QuantumCircuit(2)
qc.h(0)
qc.cx(0, 1)
qc.measure_all()                     # adds a classical register named "meas"

# Local, noiseless reference run
result = StatevectorSampler().run([qc], shots=1000).result()
print(result[0].data.meas.get_counts())   # e.g. {'00': 503, '11': 497}
```

```python
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler

service = QiskitRuntimeService()     # uses credentials saved with save_account()
backend = service.least_busy(operational=True, simulator=False)

isa_circuit = generate_preset_pass_manager(backend=backend, optimization_level=1).run(qc)
job = Sampler(mode=backend).run([isa_circuit], shots=1000)
print(job.result()[0].data.meas.get_counts())   # mostly 00/11, plus a few noisy 01/10
```

The small counts of `01` and `10` on hardware come from gate and readout errors. Comparing them with the ideal result is a simple way to see device noise.

### Bell state on Amazon Braket

```python
# pip install amazon-braket-sdk
from braket.circuits import Circuit
from braket.devices import LocalSimulator
from braket.aws import AwsDevice

bell = Circuit().h(0).cnot(0, 1)

print(LocalSimulator().run(bell, shots=1000).result().measurement_counts)

# Real QPU (billed per task and per shot). Device ARNs are region- and case-specific.
device = AwsDevice("arn:aws:braket:us-east-1::device/qpu/ionq/Forte-1")
task = device.run(bell, shots=100)
print(task.result().measurement_counts)
```

### Cloud access

| Service | Hardware | Notes |
|---------|----------|-------|
| **IBM Quantum Platform** | IBM Heron and Nighthawk processors (120–156 qubits) | A free Open Plan gives a small monthly allowance of QPU time; paid plans add priority and dedicated access |
| **Amazon Braket** | IonQ (Forte), IQM (Garnet, Emerald), Rigetti (Cepheus), AQT (IBEX), QuEra Aquila (analog) | Pay per task and shot; managed simulators SV1 and DM1; hybrid jobs |
| **Azure Quantum** | Partner hardware (for example Quantinuum, IonQ, Pasqal, Rigetti) | Q#/QDK integration and the Azure Quantum Resource Estimator |
| **Google Quantum AI** | Willow-generation processors | Access through research collaborations rather than a public pay-as-you-go service |
| **Vendor clouds** | Quantinuum (Nexus), IonQ, D-Wave Leap (annealing), Pasqal | Direct access, often with extra features |

### A minimal statevector simulator

Writing a small simulator makes the linear algebra concrete. The version below applies gates to an $n$-qubit state by reshaping it into a tensor with one axis per qubit, the same method full-scale simulators use.

```python
import numpy as np

H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
X = np.array([[0, 1], [1, 0]])

class Statevector:
    def __init__(self, n):
        self.n = n
        self.psi = np.zeros(2**n, dtype=complex)
        self.psi[0] = 1.0                          # |00...0>

    def apply(self, gate, *qubits):
        """Apply a k-qubit gate to the given qubits (qubit 0 = most significant)."""
        k = len(qubits)
        t = self.psi.reshape([2] * self.n)
        t = np.moveaxis(t, qubits, range(k))       # bring target axes to the front
        t = (gate.reshape(2**k, 2**k) @ t.reshape(2**k, -1)).reshape([2] * self.n)
        self.psi = np.moveaxis(t, range(k), qubits).reshape(-1)

    def sample(self, shots, rng=np.random.default_rng()):
        probs = np.abs(self.psi) ** 2
        outcomes = rng.choice(2**self.n, size=shots, p=probs)
        return np.unique([format(o, f"0{self.n}b") for o in outcomes], return_counts=True)

CNOT = np.eye(4)[[0, 1, 3, 2]]                     # control = first listed qubit

sv = Statevector(2)
sv.apply(H, 0)
sv.apply(CNOT, 0, 1)
print(sv.psi.round(3))       # [0.707, 0, 0, 0.707]
print(sv.sample(1000))       # only '00' and '11'
```

Natural extensions are parameterized rotations, measurement with collapse, and noise. Longer modules in this repository go further. Each needs only NumPy (some also SciPy) and runs as a script:

- [`quantum_gates.py`](https://github.com/andrewaltimit/Documentation/blob/main/github-pages/code-examples/technology/quantum-computing/quantum_gates.py): the gate set, and circuits that can be run, inverted and combined
- [`quantum_state.py`](https://github.com/andrewaltimit/Documentation/blob/main/github-pages/code-examples/technology/quantum-computing/quantum_state.py): measurement, density matrices and entanglement entropy
- [`quantum_algorithms.py`](https://github.com/andrewaltimit/Documentation/blob/main/github-pages/code-examples/technology/quantum-computing/quantum_algorithms.py): Grover, phase estimation, the order-finding example above, HHL and quantum walks
- [`quantum_error_correction.py`](https://github.com/andrewaltimit/Documentation/blob/main/github-pages/code-examples/technology/quantum-computing/quantum_error_correction.py): the five-qubit, rotated surface and toric codes, with a lookup decoder
- [`nisq_algorithms.py`](https://github.com/andrewaltimit/Documentation/blob/main/github-pages/code-examples/technology/quantum-computing/nisq_algorithms.py): VQE and QAOA

## Further Reading

**Textbooks**

- Nielsen, M. A., & Chuang, I. L. (2010). *Quantum Computation and Quantum Information* (10th anniversary ed.). Cambridge University Press.
- Kitaev, A., Shen, A., & Vyalyi, M. (2002). *Classical and Quantum Computation*. AMS.
- Johnston, E. R., Harrigan, N., & Gimeno-Segovia, M. (2019). *Programming Quantum Computers*. O'Reilly.

**Key papers**

- Preskill, J. (2018). "Quantum Computing in the NISQ era and beyond." *Quantum* 2, 79.
- Cerezo, M., et al. (2021). "Variational quantum algorithms." *Nature Reviews Physics* 3, 625–644.
- Bravyi, S., et al. (2024). "High-threshold and low-overhead fault-tolerant quantum memory." *Nature* 627, 778–782.
- Google Quantum AI (2025). "Quantum error correction below the surface code threshold." *Nature* 638, 920–926.
- Gidney, C. (2025). "How to factor 2048 bit RSA integers with less than a million noisy qubits." [arXiv:2505.15917](https://arxiv.org/abs/2505.15917).
- Webster, P., et al. (2026). "The Pinnacle Architecture." [arXiv:2602.11457](https://arxiv.org/abs/2602.11457).
- Cain, M., et al. (2026). "Shor's algorithm is possible with as few as 10,000 reconfigurable atomic qubits." [arXiv:2603.28627](https://arxiv.org/abs/2603.28627).

**Online**

- [IBM Quantum Learning](https://quantum.cloud.ibm.com/learning): free courses built on Qiskit
- [Quantum Algorithm Zoo](https://quantumalgorithmzoo.org/): a catalogue of quantum algorithms and their speedups
- [Quirk](https://algassert.com/quirk): a drag-and-drop circuit simulator in the browser
- [PennyLane demos](https://pennylane.ai/qml/demonstrations): worked variational and QML examples
- [Quantum Computing Stack Exchange](https://quantumcomputing.stackexchange.com/)
- [arXiv quant-ph](https://arxiv.org/list/quant-ph/recent): new preprints

## See also

- [Quantum Computing](../quantum-computing/): the overview, and where the field stands
- [The Physics of Qubits](../physics/quantum-mechanics/qm-computing.html): control pulses, decoherence and platforms
- [Quantum Algorithms Research](../advanced/quantum-algorithms-research/): rigorous algorithms, complexity, and error-correction theory
- [Cryptography: Foundations & Post-Quantum](../advanced/cryptography/): what replaces RSA and elliptic curves
