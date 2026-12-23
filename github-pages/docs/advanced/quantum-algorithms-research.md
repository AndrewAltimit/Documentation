---
layout: docs
title: "Quantum Algorithms Research"
permalink: /docs/advanced/quantum-algorithms-research/
description: "Where quantum speedups come from, what limits them, and how error correction makes them physical, with results current to December 2026."
---

A quantum computer can prepare a superposition over exponentially many inputs, but a measurement returns only one outcome. Quantum speedups therefore come from **interference**: unitary operations are arranged so that the amplitudes of wrong answers cancel and the amplitude of the right answer grows. This page covers the algorithmic primitives that achieve this, the complexity theory that bounds them, the error correction that makes them physically realizable, and what has been demonstrated as of December 2026.

It is a graduate-level survey and assumes linear algebra, basic group theory, complexity classes and quantum mechanics. For a first encounter with qubits and circuits, start with [Qubits to Hardware](../../technology/quantumcomputing.html).

The size of the speedup depends on the structure of the problem:

- **Hidden algebraic structure** gives exponential speedups. Shor's algorithm finds the period of a function using the quantum Fourier transform.
- **No structure** gives at most a quadratic speedup. Grover's search is provably optimal.
- **Simulating quantum systems** is the most natural application, with exponential speedups for many physical dynamics problems.
- **Heuristic and variational methods** on noisy hardware have not yet shown a clear advantage on practically relevant problems.

## Map of the Field

```mermaid
flowchart TD
    M["Circuit model<br/>unitaries + measurement"] --> QFT["Quantum Fourier transform"]
    M --> AA["Amplitude amplification"]
    M --> HS["Hamiltonian simulation"]
    QFT --> QPE["Phase estimation"]
    HS --> QPE
    QPE --> SHOR["Shor: factoring,<br/>discrete log (exponential)"]
    QPE --> HHL["Linear systems (HHL)"]
    QPE --> CHEM["Ground-state energies<br/>(chemistry, materials)"]
    QFT --> HSP["Hidden subgroup problem"]
    HSP --> SHOR
    QFT --> DQI["Decoded quantum<br/>interferometry"]
    AA --> GROVER["Grover search<br/>(quadratic, optimal)"]
    AA --> QSVT["Quantum singular value<br/>transformation (unifying)"]
    HS --> QSVT
    HHL --> QSVT
    M --> VAR["Variational / NISQ<br/>VQE, QAOA"]
    SHOR --> FT["Requires fault tolerance"]
    CHEM --> FT
```

## Quantum Computation Model

### States, Operations, and Measurement

An $n$-qubit pure state is a unit vector in $\mathbb{C}^{2^n}$:

$$|\psi\rangle = \sum_{x \in \{0,1\}^n} \alpha_x |x\rangle, \qquad \sum_x |\alpha_x|^2 = 1.$$

The three primitive operations are:

1. **Unitary evolution.** $|\psi\rangle \mapsto U|\psi\rangle$ with $U^\dagger U = I$.
2. **Measurement.** Measuring in the computational basis gives outcome $x$ with probability $|\langle x|\psi\rangle|^2$ (the Born rule), and the state collapses to $|x\rangle$.
3. **Mixed states and noise.** An ensemble $\{p_i, |\psi_i\rangle\}$ is described by a density matrix $\rho = \sum_i p_i |\psi_i\rangle\langle\psi_i|$. General physical processes, including noise, are completely positive trace-preserving (CPTP) maps with a Kraus representation:

$$\mathcal{E}(\rho) = \sum_k K_k \rho K_k^\dagger, \qquad \sum_k K_k^\dagger K_k = I.$$

### Circuits and Universality

> **Theorem (Universality of Clifford + T).** The gate set $\{H, S, \text{CNOT}, T\}$ is universal. Any $n$-qubit unitary can be approximated to arbitrary precision by a finite circuit over it. Here $S = T^2$, so $\{H, T, \text{CNOT}\}$ is also universal.
{: .key }

$$H = \frac{1}{\sqrt{2}}\begin{pmatrix}1 & 1\\ 1 & -1\end{pmatrix}, \qquad S = \begin{pmatrix}1 & 0\\ 0 & i\end{pmatrix}, \qquad T = \begin{pmatrix}1 & 0\\ 0 & e^{i\pi/4}\end{pmatrix}, \qquad \text{CNOT}: |x, y\rangle \mapsto |x, y \oplus x\rangle.$$

Two results set the cost of this universality:

- **Gottesman–Knill theorem.** Circuits made only of Clifford gates ($H$, $S$, CNOT) acting on computational-basis states, followed by Pauli measurements, can be simulated efficiently on a classical computer. The **non-Clifford** $T$ gate is therefore the resource that carries quantum advantage. In fault-tolerant settings $T$ is also the expensive gate (see [magic states](#fault-tolerant-computation)), so algorithm costs are usually quoted in **T-count** or **Toffoli count**.
- **Solovay–Kitaev theorem.** Any single-qubit unitary can be approximated to precision $\epsilon$ with $O(\log^c(1/\epsilon))$ gates from any finite universal set that is closed under inverses. The textbook construction gives $c \approx 4$; Kuperberg (2023) brought the exponent down to about $1.44$. For Clifford+T specifically, number-theoretic synthesis (Ross–Selinger) achieves about $3\log_2(1/\epsilon)$ T gates, which is asymptotically optimal.

### The Oracle Model and Phase Kickback

Many algorithms are stated in the **query model**: the input is a black box $f$, and cost is counted in queries to it. A classical function is embedded reversibly as

$$U_f : |x\rangle|y\rangle \mapsto |x\rangle|y \oplus f(x)\rangle.$$

If the target register holds $|-\rangle = (|0\rangle - |1\rangle)/\sqrt{2}$, then $U_f|x\rangle|-\rangle = (-1)^{f(x)}|x\rangle|-\rangle$. The function value ends up in a **phase** on the input register. This *phase kickback* is how oracles interact with interference. Applying $U_f$ to a uniform superposition evaluates $f$ on every input at once. That alone is useless, because measurement returns one random $(x, f(x))$ pair. The algorithms below add a final interference step that converts a global property of $f$ into a measurable outcome.

## Core Algorithmic Primitives

The algorithms below build on one another. The QFT enables phase estimation. Phase estimation enables Shor's algorithm and HHL. Amplitude amplification generalizes Grover's search. The quantum singular value transformation unifies most of them.

### Quantum Fourier Transform

On $N = 2^n$ basis states,

$$\mathrm{QFT}: |x\rangle \mapsto \frac{1}{\sqrt{N}}\sum_{y=0}^{N-1} e^{2\pi i xy/N}|y\rangle.$$

It factorizes into a tensor product of single-qubit states. Write $x = x_1 x_2 \cdots x_n$ in binary and let $0.x_j \cdots x_n$ denote a binary fraction. Then

$$|x_1 x_2 \cdots x_n\rangle \mapsto \bigotimes_{j=1}^{n} \frac{1}{\sqrt{2}}\left(|0\rangle + e^{2\pi i\,(0.x_{n-j+1} \cdots x_n)}|1\rangle\right).$$

This factorization gives an exact circuit of $n$ Hadamards and $n(n-1)/2$ controlled phase rotations, which is $O(n^2)$ gates. The classical FFT on $2^n$ numbers costs $O(n2^n)$. Dropping rotations smaller than $\epsilon$ gives an approximate QFT with $O(n\log(n/\epsilon))$ gates. The QFT does not *output* Fourier coefficients. It produces a state whose measurement statistics reveal periodicity in the input amplitudes.

### Phase Estimation

**Problem.** You are given a unitary $U$ as controlled powers $C\text{-}U^{2^j}$ and an eigenstate $U|u\rangle = e^{2\pi i\varphi}|u\rangle$. Estimate $\varphi \in [0,1)$.

**Algorithm.** Prepare $t$ ancilla qubits in uniform superposition and apply $C\text{-}U^{2^j}$ controlled by ancilla $j$. Phase kickback leaves the ancilla register in the state

$$\frac{1}{\sqrt{2^t}}\sum_{k=0}^{2^t-1} e^{2\pi i \varphi k}|k\rangle,$$

which is the Fourier transform of $|2^t\varphi\rangle$. An inverse QFT followed by measurement returns a $t$-bit approximation of $\varphi$.

<figure class="fig">
<svg viewBox="0 0 730 240" role="img" aria-label="Phase estimation circuit: three readout qubits each pass a Hadamard, control U to the powers 4, 2 and 1 on the eigenstate register, then pass an inverse QFT and measurement">
  <text x="44" y="45" text-anchor="end">|0⟩</text>
  <path class="edge" d="M50 40L70 40"/>
  <path class="edge" d="M104 40L400 40"/>
  <path class="edge" d="M490 40L540 40"/>
  <rect class="box" x="70" y="24" width="34" height="32" rx="4"/>
  <text x="87" y="45" class="th" text-anchor="middle">H</text>
  <rect class="box" x="540" y="24" width="40" height="32" rx="4"/>
  <path class="edge" d="M548 47A12 12 0 0 1 572 47M560 47L569 31"/>
  <text x="44" y="89" text-anchor="end">|0⟩</text>
  <path class="edge" d="M50 84L70 84"/>
  <path class="edge" d="M104 84L400 84"/>
  <path class="edge" d="M490 84L540 84"/>
  <rect class="box" x="70" y="68" width="34" height="32" rx="4"/>
  <text x="87" y="89" class="th" text-anchor="middle">H</text>
  <rect class="box" x="540" y="68" width="40" height="32" rx="4"/>
  <path class="edge" d="M548 91A12 12 0 0 1 572 91M560 91L569 75"/>
  <text x="44" y="133" text-anchor="end">|0⟩</text>
  <path class="edge" d="M50 128L70 128"/>
  <path class="edge" d="M104 128L400 128"/>
  <path class="edge" d="M490 128L540 128"/>
  <rect class="box" x="70" y="112" width="34" height="32" rx="4"/>
  <text x="87" y="133" class="th" text-anchor="middle">H</text>
  <rect class="box" x="540" y="112" width="40" height="32" rx="4"/>
  <path class="edge" d="M548 135A12 12 0 0 1 572 135M560 135L569 119"/>
  <text x="44" y="205" text-anchor="end">|u⟩</text>
  <path class="edge" d="M50 200L660 200"/>
  <path class="edge" d="M150 128V178"/>
  <circle class="fa" cx="150" cy="128" r="6"/>
  <rect class="w1" x="122" y="178" width="56" height="44" rx="4"/>
  <text x="150" y="205" text-anchor="middle" class="th">U<tspan dy="-7" font-size="12">1</tspan></text>
  <path class="edge" d="M240 84V178"/>
  <circle class="fa" cx="240" cy="84" r="6"/>
  <rect class="w1" x="212" y="178" width="56" height="44" rx="4"/>
  <text x="240" y="205" text-anchor="middle" class="th">U<tspan dy="-7" font-size="12">2</tspan></text>
  <path class="edge" d="M330 40V178"/>
  <circle class="fa" cx="330" cy="40" r="6"/>
  <rect class="w1" x="302" y="178" width="56" height="44" rx="4"/>
  <text x="330" y="205" text-anchor="middle" class="th">U<tspan dy="-7" font-size="12">4</tspan></text>
  <rect class="w2" x="400" y="18" width="90" height="132" rx="6"/>
  <text x="445" y="80" class="th" text-anchor="middle">inverse</text>
  <text x="445" y="98" class="th" text-anchor="middle">QFT</text>
  <text x="592" y="45" class="ti">φ₁</text>
  <text x="592" y="89" class="ti">φ₂</text>
  <text x="592" y="133" class="ti">φ₃</text>
  <text x="640" y="89" class="t2">0.φ₁φ₂φ₃</text>
  <text x="666" y="205">|u⟩</text>
</svg>
<figcaption>Phase estimation with three readout qubits. The eigenstate register comes out unchanged; each control qubit picks up the phase of <em>U</em> to its own power, and the inverse QFT turns those phases into binary digits of φ.</figcaption>
</figure>

**Precision.** With $t = m + \lceil \log_2(2 + 1/(2\delta)) \rceil$ ancillas, the first $m$ bits are correct with probability at least $1 - \delta$. The cost is $O(2^m)$ applications of $U$, so precision $\epsilon$ costs $O(1/\epsilon)$ uses of $U$. This is the **Heisenberg limit**. Statistical sampling would need $O(1/\epsilon^2)$.

If the input is a superposition of eigenstates rather than one eigenstate, phase estimation *samples* an eigenphase with probability equal to that eigenstate's squared overlap with the input. This is the basis of fault-tolerant quantum chemistry: to estimate a ground-state energy you need an initial state with non-negligible overlap with the true ground state.

### Shor's Algorithm

> **Intuition.** Factoring $N$ reduces to finding the multiplicative *order* $r$ of a random $a$ modulo $N$. That is the period of $f(x) = a^x \bmod N$. Evaluating $f$ in superposition and applying the QFT makes every amplitude cancel except those near multiples of $2^t/r$. The peaks reveal $r$, and number theory turns $r$ into a factor.

**Classical reduction.** Pick $a$ uniformly at random with $\gcd(a, N) = 1$ and find its order $r$. If $r$ is even and $a^{r/2} \not\equiv -1 \pmod N$, then $\gcd(a^{r/2} - 1, N)$ is a nontrivial factor. For odd $N$ with at least two distinct prime factors, this happens with probability at least $1/2$.

**Order finding as phase estimation.** Define the unitary $U_a|y\rangle = |ay \bmod N\rangle$. Its eigenstates

$$|u_s\rangle = \frac{1}{\sqrt{r}}\sum_{k=0}^{r-1} e^{-2\pi i sk/r}|a^k \bmod N\rangle$$

have eigenvalues $e^{2\pi i s/r}$, and $\frac{1}{\sqrt r}\sum_s |u_s\rangle = |1\rangle$. Phase estimation on the easily prepared input $|1\rangle$ therefore returns $s/r$ for a uniformly random $s$. The powers $U_a^{2^j}$ are implemented by repeated squaring (modular exponentiation), and the **continued-fraction expansion** of the measured value recovers $r$ whenever $\gcd(s, r) = 1$. That happens with probability $\Omega(1/\log\log r)$.

**Success probability.** When $r$ does not divide $2^t$, each of the $r$ outcomes nearest to $k \cdot 2^t/r$ still occurs with probability at least $4/(\pi^2 r)$. So some good outcome is observed with probability at least $4/\pi^2 \approx 0.405$, and a constant number of repetitions suffices.

<figure class="fig">
<svg viewBox="0 0 720 274" role="img" aria-label="Probability of each measured value in order finding for N = 21, a = 2: six narrow peaks near multiples of 512/6">
  <path class="grid" d="M60 220L690 220"/>
  <text x="52" y="224" class="t2" text-anchor="end">0.00</text>
  <path class="grid" d="M60 170L690 170"/>
  <text x="52" y="174" class="t2" text-anchor="end">0.05</text>
  <path class="grid" d="M60 120L690 120"/>
  <text x="52" y="124" class="t2" text-anchor="end">0.10</text>
  <path class="grid" d="M60 70L690 70"/>
  <text x="52" y="74" class="t2" text-anchor="end">0.15</text>
  <path class="axis" d="M60 220L60 225"/>
  <text x="60" y="240" class="t2" text-anchor="middle">0</text>
  <path class="axis" d="M164.59 220L164.59 225"/>
  <text x="164.59" y="240" class="t2" text-anchor="middle">85</text>
  <path class="axis" d="M270.41 220L270.41 225"/>
  <text x="270.41" y="240" class="t2" text-anchor="middle">171</text>
  <path class="axis" d="M375 220L375 225"/>
  <text x="375" y="240" class="t2" text-anchor="middle">256</text>
  <path class="axis" d="M479.59 220L479.59 225"/>
  <text x="479.59" y="240" class="t2" text-anchor="middle">341</text>
  <path class="axis" d="M585.41 220L585.41 225"/>
  <text x="585.41" y="240" class="t2" text-anchor="middle">427</text>
  <path class="axis" d="M690 220L690 225"/>
  <text x="690" y="240" class="t2" text-anchor="middle">512</text>
  <path class="axis" d="M60 40V220H690"/>
  <text x="375" y="262" class="t2" text-anchor="middle">measured value y (9-bit register, 512 outcomes)</text>
  <text x="20" y="28" class="t2">probability</text>
  <path class="s1" d="M60.0 220V53.3"/>
  <path class="s1" d="M158.4 220V219.6"/>
  <path class="s1" d="M159.7 220V219.3"/>
  <path class="s1" d="M160.9 220V218.9"/>
  <path class="s1" d="M162.1 220V217.7"/>
  <path class="s1" d="M163.4 220V212.9"/>
  <path class="s1" d="M164.6 220V106.0"/>
  <path class="s1" d="M165.8 220V191.5"/>
  <path class="s1" d="M167.1 220V215.4"/>
  <path class="s1" d="M168.3 220V218.2"/>
  <path class="s1" d="M169.5 220V219.1"/>
  <path class="s1" d="M170.7 220V219.4"/>
  <path class="s1" d="M264.3 220V219.4"/>
  <path class="s1" d="M265.5 220V219.1"/>
  <path class="s1" d="M266.7 220V218.2"/>
  <path class="s1" d="M267.9 220V215.4"/>
  <path class="s1" d="M269.2 220V191.5"/>
  <path class="s1" d="M270.4 220V106.0"/>
  <path class="s1" d="M271.6 220V212.9"/>
  <path class="s1" d="M272.9 220V217.7"/>
  <path class="s1" d="M274.1 220V218.9"/>
  <path class="s1" d="M275.3 220V219.3"/>
  <path class="s1" d="M276.6 220V219.6"/>
  <path class="s1" d="M375.0 220V53.3"/>
  <path class="s1" d="M473.4 220V219.6"/>
  <path class="s1" d="M474.7 220V219.3"/>
  <path class="s1" d="M475.9 220V218.9"/>
  <path class="s1" d="M477.1 220V217.7"/>
  <path class="s1" d="M478.4 220V212.9"/>
  <path class="s1" d="M479.6 220V106.0"/>
  <path class="s1" d="M480.8 220V191.5"/>
  <path class="s1" d="M482.1 220V215.4"/>
  <path class="s1" d="M483.3 220V218.2"/>
  <path class="s1" d="M484.5 220V219.1"/>
  <path class="s1" d="M485.7 220V219.4"/>
  <path class="s1" d="M579.3 220V219.4"/>
  <path class="s1" d="M580.5 220V219.1"/>
  <path class="s1" d="M581.7 220V218.2"/>
  <path class="s1" d="M582.9 220V215.4"/>
  <path class="s1" d="M584.2 220V191.5"/>
  <path class="s1" d="M585.4 220V106.0"/>
  <path class="s1" d="M586.6 220V212.9"/>
  <path class="s1" d="M587.9 220V217.7"/>
  <path class="s1" d="M589.1 220V218.9"/>
  <path class="s1" d="M590.3 220V219.3"/>
  <path class="s1" d="M591.6 220V219.6"/>
  <text x="165" y="97.0105" class="th" text-anchor="middle">1/6</text>
  <text x="270" y="97.0105" class="th" text-anchor="middle">2/6</text>
  <text x="375" y="44.3282" class="th" text-anchor="middle">3/6</text>
  <text x="480" y="97.0105" class="th" text-anchor="middle">4/6</text>
  <text x="585" y="97.0105" class="th" text-anchor="middle">5/6</text>
</svg>
<figcaption>Exact output distribution of order finding for <em>N</em> = 21, <em>a</em> = 2, with order <em>r</em> = 6. All 512 outcomes were possible before the Fourier transform; interference leaves only those near multiples of 512/6. The peaks at 0 and 256 are exact because 6 and 512 share a factor of 2.</figcaption>
</figure>

**Worked example.** Suppose the measurement returns $y = 427$. The continued fraction of $427/512 = 0.834$ has the convergent $5/6$, the last with a denominator below $21$, so $r = 6$. Check: $2^6 = 64 \equiv 1 \pmod{21}$. Then $\gcd(2^3 - 1, 21) = 7$ and $\gcd(2^3 + 1, 21) = 3$. An outcome of $256$ gives $1/2$ and only a divisor of $r$, because $\gcd(3, 6) \neq 1$; the run is repeated.

**Complexity.** For an $n$-bit $N$, schoolbook arithmetic uses $O(n^3)$ gates. Fast multiplication brings this to $O(n^2 \log n \log\log n)$. The best known classical algorithm, the general number field sieve, runs in heuristic time

$$\exp\!\left(\left(\sqrt[3]{64/9} + o(1)\right)(\ln N)^{1/3}(\ln \ln N)^{2/3}\right).$$

The same machinery solves **discrete logarithms**, including over elliptic-curve groups.

**Beyond Shor.** Regev (2023) gave a multidimensional variant that uses about $O(n^{3/2})$ gates per run, compared with $O(n^2)$ for fast-arithmetic Shor. It needs about $\sqrt{n}$ independent runs combined by classical lattice reduction. Follow-up work reduced its qubit count. Whether it beats optimized Shor circuits in practice under fault-tolerance overheads is still being studied.

**Resource estimates** are the practical measure of the cryptographic threat. They have fallen by four orders of magnitude in fourteen years, almost entirely through better algorithms and codes.

<figure class="fig">
<svg viewBox="0 0 720 342" role="img" aria-label="Estimated physical qubits to factor RSA-2048 fell from about a billion in 2012 to under a hundred thousand in 2026; two 2026 estimates for ECC-256 are half a million and 26,000">
  <path class="grid" d="M80 269.167L690 269.167"/>
  <text x="72" y="273.167" class="t2" text-anchor="end">10<tspan dy="-5" font-size="10">4</tspan></text>
  <path class="grid" d="M80 227.5L690 227.5"/>
  <text x="72" y="231.5" class="t2" text-anchor="end">10<tspan dy="-5" font-size="10">5</tspan></text>
  <path class="grid" d="M80 185.833L690 185.833"/>
  <text x="72" y="189.833" class="t2" text-anchor="end">10<tspan dy="-5" font-size="10">6</tspan></text>
  <path class="grid" d="M80 144.167L690 144.167"/>
  <text x="72" y="148.167" class="t2" text-anchor="end">10<tspan dy="-5" font-size="10">7</tspan></text>
  <path class="grid" d="M80 102.5L690 102.5"/>
  <text x="72" y="106.5" class="t2" text-anchor="end">10<tspan dy="-5" font-size="10">8</tspan></text>
  <path class="grid" d="M80 60.8333L690 60.8333"/>
  <text x="72" y="64.8333" class="t2" text-anchor="end">10<tspan dy="-5" font-size="10">9</tspan></text>
  <path class="axis" d="M111.443 290L111.443 295"/>
  <text x="111.443" y="310" class="t2" text-anchor="middle">2012</text>
  <path class="axis" d="M205.773 290L205.773 295"/>
  <text x="205.773" y="310" class="t2" text-anchor="middle">2015</text>
  <path class="axis" d="M300.103 290L300.103 295"/>
  <text x="300.103" y="310" class="t2" text-anchor="middle">2018</text>
  <path class="axis" d="M394.433 290L394.433 295"/>
  <text x="394.433" y="310" class="t2" text-anchor="middle">2021</text>
  <path class="axis" d="M488.763 290L488.763 295"/>
  <text x="488.763" y="310" class="t2" text-anchor="middle">2024</text>
  <path class="axis" d="M583.093 290L583.093 295"/>
  <text x="583.093" y="310" class="t2" text-anchor="middle">2027</text>
  <path class="axis" d="M80 40V290H690"/>
  <text x="385" y="332" class="t2" text-anchor="middle">year of the estimate</text>
  <text x="40" y="28" class="t2">physical qubits needed (log scale)</text>
  <path class="s1" d="M130.3 60.8L344.1 131.6L532.8 185.8L554.8 227.5"/>
  <circle class="f1" cx="130.3" cy="60.8" r="6"/>
  <circle class="f1" cx="344.1" cy="131.6" r="6"/>
  <circle class="f1" cx="532.8" cy="185.8" r="6"/>
  <circle class="f1" cx="554.8" cy="227.5" r="6"/>
  <text x="142.309" y="51.8333">~1 billion (Fowler et al.)</text>
  <text x="354.124" y="123.624">20 million (Gidney, Ekerå)</text>
  <text x="520.784" y="190.833" text-anchor="end">under 1 million (Gidney)</text>
  <text x="542.794" y="232.5" text-anchor="end">under 100,000 (Pinnacle, qLDPC)</text>
  <path class="f2" d="M559.5 191.4l7 7l-7 7l-7 -7Z"/>
  <text x="570.51" y="203.376">ECC-256, 500,000</text>
  <path class="f2" d="M559.5 244.9l7 7l-7 7l-7 -7Z"/>
  <text x="547.51" y="256.876" text-anchor="end">ECC-256 on neutral atoms, 26,000</text>
  <path class="edge dash" d="M80 278.111L690 278.111"/>
  <text x="88" y="271.111" class="t2">largest trapped-atom array, 6,100 (not a computer)</text>
  <text x="212.062" y="104.407" class="th" text-anchor="end">RSA-2048</text>
</svg>
<figcaption>Algorithms and codes, not hardware, have closed most of the gap. Circles: RSA-2048. Diamonds: 256-bit elliptic curves. The hardware assumptions differ: the lowest two points need long-range connections, and the neutral-atom machine would take days. All assume physical error rates near 10<sup>−3</sup> sustained across the whole machine.</figcaption>
</figure>

| Target | Estimate | Assumptions | Source |
|--------|----------|-------------|--------|
| RSA-2048 | 20 million physical qubits, 8 hours | Surface code, $10^{-3}$ physical error, planar superconducting | Gidney & Ekerå (2019) |
| RSA-2048 | Under 1 million, under 1 week | Same hardware; approximate residue arithmetic, yoked surface codes, magic state cultivation | Gidney (2025) |
| RSA-2048 | Under 100,000 | qLDPC codes, $10^{-3}$ error, 1 μs cycle; needs non-local connections (preprint) | Webster et al., "Pinnacle" (Feb 2026) |
| ECC-256 | Under 500,000, minutes | Superconducting, $10^{-3}$ error; under 1,200 logical qubits with 90 million Toffolis, or 1,450 with 70 million | Babbush et al., Google (Mar 2026) |
| ECC-256 | About 26,000, a few days; about 10,000 at much longer runtimes | High-rate codes on reconfigurable neutral atoms (preprint) | Cain et al. (Mar 2026) |

Elliptic-curve cryptography is a smaller target than RSA at comparable classical security, because its keys are much shorter. The headline numbers trade against each other: fewer qubits means a slower attack, and slow-clock hardware such as neutral atoms cannot catch a signature that is only exposed for minutes. The estimates also assume that every one of those qubits performs at the quoted error rate for days, which no system approaches. Experimental demonstrations of Shor's algorithm remain tiny: numbers like 15 and 21, often with circuits simplified using prior knowledge of the answer. No quantum computer has factored a number that is hard classically. See [Cryptographic Implications](#cryptographic-implications).

### The Hidden Subgroup Problem

Simon's, Shor's, and several other exponential speedups are instances of one problem. Given $f: G \to S$ that is constant on the cosets of an unknown subgroup $H \le G$ and distinct between cosets, find $H$.

| Group $G$ | Instance | Quantum status |
|-----------|----------|----------------|
| $\mathbb{Z}_2^n$ | Simon's problem | Polynomial; exponential query separation vs. classical |
| $\mathbb{Z}_N$, $\mathbb{Z}_N \times \mathbb{Z}_N$ | Order finding, discrete log | Polynomial (Shor) |
| $\mathbb{R}$, number fields | Pell's equation, unit group, class group | Polynomial (Hallgren and successors) |
| Any finite abelian group | General abelian HSP | Polynomial (Fourier sampling) |
| Dihedral group $D_N$ | Related to unique-SVP lattice problems | Subexponential $2^{O(\sqrt{\log N})}$ (Kuperberg); no polynomial algorithm known |
| Symmetric group $S_n$ | Graph isomorphism | Standard Fourier sampling provably fails; open |

Efficient algorithms for non-abelian groups remain largely out of reach. This matters for cryptography: lattice-based schemes are believed quantum-safe partly because the HSP instances that would break them are exactly the hard non-abelian cases.

### Grover's Algorithm and Amplitude Amplification

**Problem.** Given oracle access to $f: \{0,\dots,N-1\} \to \{0,1\}$ with $M$ marked inputs, find one.

**Algorithm.** Start from $|s\rangle = \frac{1}{\sqrt N}\sum_x |x\rangle$ and repeat the **Grover iterate** $G = D \cdot O_f$, where $O_f|x\rangle = (-1)^{f(x)}|x\rangle$ and $D = 2|s\rangle\langle s| - I$ is the "inversion about the mean".

**Geometry.** Let $|\alpha\rangle$ and $|\beta\rangle$ be the normalized uniform superpositions of unmarked and marked items, and define $\sin\theta = \sqrt{M/N}$. Then $|s\rangle = \cos\theta|\alpha\rangle + \sin\theta|\beta\rangle$. $G$ is a product of two reflections, so it is a rotation by $2\theta$ in this plane:

$$G^k|s\rangle = \cos\big((2k+1)\theta\big)|\alpha\rangle + \sin\big((2k+1)\theta\big)|\beta\rangle.$$

Choosing $k \approx \frac{\pi}{4\theta} \approx \frac{\pi}{4}\sqrt{N/M}$ makes the success probability close to 1. Iterating further rotates *past* the target, so $M$ must be known or estimated. Quantum counting, which is phase estimation on $G$, provides the estimate. Exponentially growing random schedules (Boyer–Brassard–Høyer–Tapp) avoid the problem entirely.

<figure class="fig">
<svg viewBox="0 0 720 280" role="img" aria-label="The Grover state vector rotates by a fixed angle towards the marked axis with each iteration; the success probability peaks at three iterations and then falls">
  <path class="edge" d="M70.0 230.0L285.0 230.0"/><path class="head" d="M294.0 230.0L285.0 234.1L285.0 225.9Z"/>
  <path class="edge" d="M70.0 230.0L70.0 25.0"/><path class="head" d="M70.0 16.0L74.0 25.0L66.0 25.0Z"/>
  <text x="300" y="235">|α⟩ unmarked</text>
  <text x="82" y="26">|β⟩ marked</text>
  <path class="grid" d="M260 230A190 190 0 0 0 70 40"/>
  <path class="edge" d="M70.0 230.0L245.3 184.8"/><path class="head" d="M254.0 182.5L246.3 188.7L244.2 180.8Z"/>
  <text x="263.649" y="184" class="t2">|s⟩, start</text>
  <path class="s1" d="M70.0 230.0L201.4 105.6"/><path class="f1" d="M208.0 99.4L204.2 108.5L198.7 102.6Z"/>
  <text x="215.237" y="96.5" class="t2">k = 1</text>
  <path class="s1" d="M70.0 230.0L124.8 57.5"/><path class="f1" d="M127.5 48.9L128.6 58.7L120.9 56.3Z"/>
  <text x="130.515" y="43.375" class="t2">k = 2</text>
  <path class="s1" d="M70.0 230.0L34.4 52.5"/><path class="f1" d="M32.6 43.7L38.4 51.7L30.4 53.3Z"/>
  <text x="30.665" y="37.9062" class="t2">k = 3</text>
  <rect class="w1" x="430" y="219.4" width="20" height="10.6"/>
  <text x="440" y="248" class="t2" text-anchor="middle">0</text>
  <rect class="w1" x="458" y="149.6" width="20" height="80.4"/>
  <text x="468" y="248" class="t2" text-anchor="middle">1</text>
  <rect class="w1" x="486" y="75.6" width="20" height="154.4"/>
  <text x="496" y="248" class="t2" text-anchor="middle">2</text>
  <rect class="w2" x="514" y="66.6" width="20" height="163.4"/>
  <text x="524" y="248" class="t2" text-anchor="middle">3</text>
  <rect class="w1" x="542" y="131.1" width="20" height="98.9"/>
  <text x="552" y="248" class="t2" text-anchor="middle">4</text>
  <rect class="w1" x="570" y="208.7" width="20" height="21.3"/>
  <text x="580" y="248" class="t2" text-anchor="middle">5</text>
  <rect class="w1" x="598" y="226.5" width="20" height="3.5"/>
  <text x="608" y="248" class="t2" text-anchor="middle">6</text>
  <rect class="w1" x="626" y="168.0" width="20" height="62.0"/>
  <text x="636" y="248" class="t2" text-anchor="middle">7</text>
  <rect class="w1" x="654" y="87.9" width="20" height="142.1"/>
  <text x="664" y="248" class="t2" text-anchor="middle">8</text>
  <path class="axis" d="M422 230L682 230"/>
  <text x="552" y="268" class="t2" text-anchor="middle">iterations k</text>
  <text x="552" y="24" class="t2" text-anchor="middle">success probability, N = 16, one marked</text>
  <text x="524" y="54" class="th" text-anchor="middle">96%</text>
</svg>
<figcaption>Grover search as a rotation, for one marked item in 16. Each iteration turns the state by 2θ, about 29°. Three iterations give 96%; a fourth overshoots.</figcaption>
</figure>

The [Grover lab](../../technology/quantumcomputing.html) steps through the amplitudes themselves.

**Amplitude amplification** generalizes this. Suppose any algorithm $\mathcal{A}$ succeeds with probability $p$. Replacing $|s\rangle$ with $\mathcal{A}|0\rangle$ and $D$ with $\mathcal{A}(2|0\rangle\langle 0| - I)\mathcal{A}^\dagger$ boosts the success probability to near 1 in $O(1/\sqrt{p})$ calls, where classical repetition needs $O(1/p)$. **Amplitude estimation** similarly estimates $p$ to additive error $\epsilon$ in $O(1/\epsilon)$ calls instead of $O(1/\epsilon^2)$. This quadratic Monte Carlo speedup is the one usually cited for finance applications.

> **Theorem (Bennett–Bernstein–Brassard–Vazirani, 1997).** Any quantum algorithm that finds a marked item among $N$ with bounded error needs $\Omega(\sqrt{N})$ oracle queries. Grover's algorithm is therefore optimal, and quantum computers cannot solve unstructured NP search in polynomial time by black-box methods alone.
{: .key }

**Practical caveat.** A quadratic speedup is fragile. Error-corrected gates are orders of magnitude slower than classical operations, Grover iterations are inherently sequential, and parallelizing over $P$ machines only gains a factor of $\sqrt{P}$. Take a surface-code machine at $10^4$ logical Toffolis per second and a classical chip at $10^{10}$ operations per second, and suppose each oracle call costs $1{,}000$ operations on either. Grover's $\frac{\pi}{4}\sqrt{N}$ calls at 10 per second match $N/2$ classical calls at $10^7$ per second when $\sqrt{N} \approx 1.6 \times 10^6$: the break-even point is a day and a half of computing, against a *single* classical core. A thousand cores move it to about four years. Babbush et al. (2021) reach the same conclusion in detail and argue that quartic or higher speedups are needed.

### Hamiltonian Simulation

Simulating $e^{-iHt}$ for a physical Hamiltonian was Feynman's original motivation and is the most widely expected source of useful quantum advantage.

**Product formulas (Trotterization).** For $H = \sum_{j=1}^{L} H_j$ with each $e^{-iH_j t}$ easy to implement,

$$e^{-iHt} \approx \left(\prod_{j=1}^{L} e^{-iH_j t/r}\right)^{r}, \qquad \text{error } O\!\left(\frac{t^2}{r}\sum_{j<k}\big\|[H_j, H_k]\big\|\right).$$

Higher-order Suzuki formulas of order $2k$ reduce the error to $O\big((\Lambda t)^{2k+1}/r^{2k}\big)$. Commutator-scaling analyses (Childs et al., 2021) showed product formulas perform much better in practice than their older worst-case bounds suggested.

**Post-Trotter methods.** Linear combinations of unitaries (LCU), quantum signal processing, and **qubitization** (Low–Chuang) access $H$ through a *block encoding*. A block encoding is a unitary whose top-left block is $H/\alpha$. These methods reach query complexity

$$O\!\left(\alpha t + \frac{\log(1/\epsilon)}{\log\log(1/\epsilon)}\right),$$

which is optimal in both $t$ and $\epsilon$. Combined with phase estimation, qubitization is the method used in most fault-tolerant resource estimates for chemistry, such as the FeMoco nitrogenase cofactor.

### Linear Systems (HHL) and Its Fine Print

> **Intuition.** To apply $A^{-1}$ to $|b\rangle$, decompose $|b\rangle$ in the eigenbasis of $A$, use phase estimation to write each eigenvalue $\lambda_j$ into a register, and rotate an ancilla by an angle proportional to $1/\lambda_j$. After uncomputing and post-selecting on the ancilla, the state is $|x\rangle \propto A^{-1}|b\rangle$.

For $N \times N$ Hermitian $A$ with $|b\rangle = \sum_j \beta_j |u_j\rangle$:

1. Phase estimation: $\sum_j \beta_j |u_j\rangle|0\rangle \mapsto \sum_j \beta_j |u_j\rangle|\tilde\lambda_j\rangle$.
2. Controlled rotation: $|\tilde\lambda_j\rangle|0\rangle \mapsto |\tilde\lambda_j\rangle\left(\sqrt{1 - C^2/\tilde\lambda_j^2}\,|0\rangle + \frac{C}{\tilde\lambda_j}|1\rangle\right)$.
3. Uncompute phase estimation, then post-select the ancilla on $|1\rangle$. Amplitude amplification is used to boost this step.

| Algorithm | Query complexity |
|-----------|------------------|
| HHL (2009) | $\tilde O(\log N \cdot s^2\kappa^2/\epsilon)$ for $s$-sparse $A$ |
| Childs–Kothari–Somma (2017) | $\mathrm{poly}(\log(1/\epsilon))$ dependence on precision |
| Costa et al. (2022), discrete adiabatic | $O(\kappa\log(1/\epsilon))$, optimal |

The exponential speedup in $N$ holds only under conditions that Aaronson summarized as "read the fine print":

- $|b\rangle$ must be preparable efficiently.
- $A$ must be sparse or block-encodable and well-conditioned ($\kappa = \mathrm{polylog}\,N$).
- The output is a *quantum state*. Reading out all of $x$ costs $\Omega(N)$, so only global quantities such as $\langle x|M|x\rangle$ are cheap.

When classical algorithms get comparable sampling access to the input, many claimed exponential speedups disappear. Tang's 2018 **dequantization** of quantum recommendation systems is the canonical example, and it was later extended to low-rank linear algebra in general. HHL-type speedups survive mainly for sparse, high-rank, well-conditioned problems.

### Quantum Singular Value Transformation

Gilyén, Su, Low, and Wiebe (2019) showed that given a block encoding of $A = \sum_i \sigma_i |w_i\rangle\langle v_i|$, a sequence of single-qubit phase rotations interleaved with the block encoding implements

$$P^{(SV)}(A) = \sum_i P(\sigma_i)\,|w_i\rangle\langle v_i|$$

for any bounded polynomial $P$ of degree $d$, using $O(d)$ queries. Choosing $P$ appropriately recovers amplitude amplification, Hamiltonian simulation (with $P \approx e^{-i\lambda t}$), matrix inversion (with $P \approx 1/x$), phase estimation, and fixed-point search. The cost of an algorithm then reduces to the degree of the polynomial approximation. QSVT is the standard language of modern algorithm design ("grand unification of quantum algorithms", Martyn et al., 2021).

### Summary of Primitives

| Primitive | Speedup | Structure exploited | Hardware regime |
|-----------|---------|---------------------|-----------------|
| Shor / abelian HSP | Exponential (superpolynomial) | Periodicity in an abelian group | Fault-tolerant |
| Hamiltonian simulation + phase estimation | Exponential for many physical systems | Locality and sparsity of physical Hamiltonians | Fault-tolerant |
| HHL / QSVT linear algebra | Exponential only under strict input/output conditions | Sparsity, conditioning | Fault-tolerant |
| Grover / amplitude amplification / estimation | Quadratic (optimal) | None needed | Fault-tolerant; overheads often erase the gain |
| DQI | Superpolynomial vs. known classical for specific algebraic problems | Algebraic codes | Fault-tolerant |
| VQE / QAOA | Unproven (heuristic) | Problem Hamiltonian | NISQ / early fault-tolerant |

## Quantum Complexity Theory

### BQP

$L \in \mathrm{BQP}$ if a uniform family of polynomial-size quantum circuits decides it with bounded error:

$$x \in L \Rightarrow \Pr[\text{accept}] \geq \tfrac{2}{3}, \qquad x \notin L \Rightarrow \Pr[\text{accept}] \leq \tfrac{1}{3}.$$

**Known inclusions:**

$$\mathrm{BPP} \subseteq \mathrm{BQP} \subseteq \mathrm{PP} \subseteq \mathrm{PSPACE}.$$

The containment $\mathrm{BQP} \subseteq \mathrm{PP}$ is due to Adleman–DeMarrais–Huang (1997). None of these inclusions is known to be strict unconditionally, because proving $\mathrm{BPP} \neq \mathrm{BQP}$ would separate P from PSPACE. The evidence is relative and conditional:

- **Factoring** is in BQP and is not believed to be in BPP.
- **Oracle separations.** Simon's problem separates BQP from BPP relative to an oracle. Raz and Tal (2019) gave an oracle relative to which **BQP is not contained in PH**, the polynomial hierarchy. So quantum computation can escape all of PH in the black-box setting.
- **NP.** BQP is not believed to contain NP-complete problems. The BBBV bound rules out black-box approaches, and no structural approach is known.

```mermaid
flowchart BT
    P["P"] --> BPP["BPP"]
    BPP --> BQP["BQP"]
    P --> NP["NP"]
    NP --> MA["MA"]
    BPP --> MA
    MA --> QMA["QMA"]
    BQP --> QMA
    QMA --> PP["PP"]
    BQP --> PP
    PP --> PSPACE["PSPACE"]
```

*Arrows denote known inclusions (lower ⊆ upper). BQP and NP are believed incomparable.* (For the classical hierarchy see [Complexity Theory](../complexity-theory/).)

### QMA and the Local Hamiltonian Problem

**QMA** is the quantum analogue of NP (more precisely of MA). A quantum verifier checks a polynomial-size quantum witness. Kitaev showed that the **$k$-local Hamiltonian problem** is QMA-complete: deciding whether the ground energy of $H = \sum_i H_i$ is below $a$ or above $b$, with $b - a \geq 1/\mathrm{poly}(n)$. The result is the quantum Cook–Levin theorem, and it holds already for 2-local Hamiltonians. So even quantum computers are not expected to find ground states of arbitrary Hamiltonians efficiently. Quantum chemistry depends on physical instances being easier than the worst case, and in particular on good initial states.

### Query Complexity

The query model is where quantum speedups can be proved unconditionally. The two main lower-bound techniques are:

- **Polynomial method** (Beals et al.). A $T$-query algorithm's acceptance probability is a polynomial of degree at most $2T$ in the input bits, so approximate-degree lower bounds give query lower bounds. For example, OR has approximate degree $\Theta(\sqrt{N})$.
- **Adversary method** (Ambainis). The general (negative-weight) adversary bound of Høyer–Lee–Špalek is **tight** for bounded-error quantum query complexity, as Reichardt showed.

For *total* Boolean functions, quantum and classical query complexities are polynomially related: $D(f) = O(Q(f)^4)$ (Aaronson et al., 2021). Exponential separations therefore require promises or partial functions, which is exactly the structure Shor and Simon exploit.

### Communication Complexity

Alice holds $x$, Bob holds $y$, both $n$ bits, and they must compute $f(x, y)$.

| Problem | Classical (randomized) | Quantum | Notes |
|---------|------------------------|---------|-------|
| Equality, simultaneous-message model | $\Theta(\sqrt{n})$ | $O(\log n)$ | Quantum fingerprinting (Buhrman–Cleve–Watrous–de Wolf) |
| Disjointness | $\Theta(n)$ | $\Theta(\sqrt{n})$ | Upper bound via distributed Grover (Aaronson–Ambainis); lower bound Razborov |
| Inner product mod 2 | $\Theta(n)$ | $\Theta(n)$ | No quantum advantage, **even with shared entanglement** (Cleve–van Dam–Nielsen–Tapp) |
| Specific promise problems | $n^{\Omega(1)}$ | $O(\log n)$ | Exponential separations (Raz 1999; Gavinsky et al.) |

### Quantum Advantage Experiments

A **quantum advantage** (formerly "supremacy") experiment performs a well-defined task that no feasible classical computation can match. The complexity-theoretic basis is that exact, or multiplicatively approximate, classical sampling from these distributions would collapse PH (Aaronson–Arkhipov; Bremner–Jozsa–Shepherd). For the additive-error sampling that experiments actually do, hardness rests on additional conjectures.

| Year | Experiment | Task | Status |
|------|-----------|------|--------|
| 2019 | Google Sycamore, 53 qubits | Random circuit sampling (RCS) | Original "10,000 years" estimate later undercut by tensor-network simulations (2021–2022) |
| 2020–2022 | USTC Jiuzhang; Xanadu Borealis (216 modes) | Gaussian boson sampling | Classical spoofing attacks debated; advantage claims narrowed |
| 2023 | IBM Eagle, 127 qubits (Kim et al.) | Kicked-Ising dynamics with error mitigation ("utility") | Reproduced classically within weeks (belief-propagation tensor networks and others) |
| 2024 | Google Willow, 105 qubits | RCS | Estimated $10^{25}$ years on a classical supercomputer; cannot be verified directly at full scale |
| 2025 | D-Wave annealer | Quench dynamics of spin glasses | Two groups reported comparable classical simulations; disputed |
| 2025 | Google Willow, up to 65 qubits ("Quantum Echoes") | Out-of-time-order correlators (OTOCs) | Reported about 13,000 times faster than the best classical method. Challenged in December 2026: see below |

The complaint about sampling was that its output cannot be checked, so the field moved to **verifiable** advantage: expectation values that another quantum computer, or nature, can reproduce. Quantum Echoes was the leading example. In April 2026 a Google study found that belief-propagation tensor networks could not simulate it. On 10 December 2026 Bermejo and Cerezo posted a preprint that keeps full quantum coherence in a core of about 30 qubits and treats the rest as correlated stochastic fields. They report signal-to-noise ratios above Willow's on the 40-qubit circuits, and a ratio of 2.24 against the experimental data on the 65-qubit circuits, in minutes on four CPU threads. The result is new and not yet independently checked, but it follows the pattern of the table: a claim of advantage is a statement about the best *known* classical algorithm, and it starts a search for a better one. LaRose (2026) reviews every claim and its current status.

## Quantum Error Correction

Physical qubits decohere, and every gate has errors. Current hardware reaches two-qubit error rates of about $10^{-3}$, while useful algorithms need logical error rates of $10^{-10}$ or lower. Error correction closes that gap by encoding one logical qubit in many physical ones and repeatedly measuring **parity checks** (stabilizers). The checks reveal *which error occurred* without revealing, and so without disturbing, the encoded state. This gets around the no-cloning theorem and measurement collapse, which rule out classical repetition codes as-is.

### Error Model and Discretization

Any single-qubit error operator is a linear combination of Paulis $I, X, Y, Z$: $X$ is a bit flip, $Z$ a phase flip, and $Y = iXZ$ both. Syndrome measurement projects a continuous error onto one of these discrete Paulis. **Correcting a discrete set of Pauli errors therefore corrects all errors in their linear span.** This is why quantum codes are designed around Pauli errors, and why a continuum of small analog errors does not accumulate the way it does in an analog computer.

**Knill–Laflamme conditions.** A code with projector $P$ corrects the error set $\{E_a\}$ if and only if

$$P E_a^\dagger E_b P = c_{ab} P$$

for some Hermitian matrix $(c_{ab})$. In words: the environment, or a syndrome measurement, learns which error happened and nothing about which codeword it happened to.

### Stabilizer Codes

An $[[n, k, d]]$ **stabilizer code** is the joint $+1$ eigenspace of an abelian subgroup $\mathcal{S}$ of the $n$-qubit Pauli group, with $-I \notin \mathcal{S}$ and $n - k$ independent generators. It encodes $k$ logical qubits and has distance $d$, the minimum weight of a Pauli that commutes with $\mathcal{S}$ but is not in it. Such a code corrects $\lfloor (d-1)/2 \rfloor$ arbitrary errors. Measuring the generators gives an $(n-k)$-bit **syndrome**.

| Code | Parameters | Notes |
|------|-----------|-------|
| Shor code | [[9,1,3]] | First QEC code (1995); concatenates bit- and phase-flip repetition codes |
| Steane code | [[7,1,3]] | CSS code built from the classical Hamming code; transversal Clifford gates |
| Five-qubit code | [[5,1,3]] | Smallest code correcting any single-qubit error; saturates the quantum Hamming bound |
| Rotated surface code | [[$d^2$,1,$d$]] | Local weight-4 checks on a 2D grid; the workhorse of current experiments |
| Bivariate bicycle ("gross") code | [[144,12,12]] | qLDPC; about 10× fewer qubits than a surface code with comparable protection (Bravyi et al., 2024) |

The five-qubit code's generators are the cyclic shifts of $XZZXI$:

$$\mathcal{S} = \langle XZZXI,\; IXZZX,\; XIXZZ,\; ZXIXZ \rangle.$$

**CSS codes** (Calderbank–Shor–Steane) take two classical codes $C_2 \subset C_1$ and use $X$-type checks from one and $Z$-type checks from the other, so bit flips and phase flips are corrected separately. The surface code and most qLDPC codes are CSS codes.

**Quantum Singleton bound.** Every $[[n,k,d]]$ code satisfies $n - k \geq 2(d-1)$.

### Surface Codes

In the rotated surface code, $d^2$ data qubits sit on a $d \times d$ grid. $d^2 - 1$ measurement qubits read out alternating weight-4 $X$-type and $Z$-type checks in the bulk, with weight-2 checks on the boundary, for $2d^2 - 1$ qubits in total. Logical $\bar X$ and $\bar Z$ are strings of $X$ or $Z$ operators crossing the lattice between opposite boundaries.

{% include lab.html id="surface-code" title="Break a surface code" caption="Tap data qubits to flip them. Only the ends of a chain of errors light up a check, and the decoder guesses the shortest explanation. Any two errors on the d = 5 patch are always fixed; now put three in one column, starting from the top edge, and the decoder completes the column and flips the logical qubit. The right-hand plot is measured live: below about 10% a larger code is better, above it a larger code is worse." %}

The lab shows bit flips only and assumes perfect checks, which is why its threshold is near 10%. Real checks fail as often as gates do. Syndromes are then compared over $d$ rounds, matching happens in space and time, and the threshold drops to about 1%.

 The attractions of the surface code are:

- **Nearest-neighbor connectivity only.** This matches planar superconducting chips.
- **High threshold.** About 1% under circuit-level depolarizing noise.
- **Simple scaling.** Below threshold, the logical error per round falls exponentially with distance:

$$\epsilon_L(d) \approx A \left(\frac{p}{p_{\text{th}}}\right)^{(d+1)/2}, \qquad \Lambda \equiv \frac{\epsilon_L(d)}{\epsilon_L(d+2)}.$$

$\Lambda > 1$ is the experimental signature of below-threshold operation. The price is a low encoding rate: each patch holds one logical qubit. With $A = 0.1$ and $p = p_{\text{th}}/10$, a logical error rate of $10^{-12}$ per cycle needs $(d+1)/2 = 11$, so $d = 21$ and $881$ physical qubits per logical qubit. Current chips run much closer to threshold, where the bill is far higher.

<figure class="fig">
<svg viewBox="0 0 720 320" role="img" aria-label="Logical error per cycle against distance for suppression factors 2.14, 4 and 10, and the distance each needs to reach one in a trillion">
  <path class="grid" d="M80 63.5L600 63.5"/>
  <text x="72" y="67.5" class="t2" text-anchor="end">10<tspan dy="-5" font-size="10">−3</tspan></text>
  <path class="grid" d="M80 122.5L600 122.5"/>
  <text x="72" y="126.5" class="t2" text-anchor="end">10<tspan dy="-5" font-size="10">−6</tspan></text>
  <path class="grid" d="M80 181.5L600 181.5"/>
  <text x="72" y="185.5" class="t2" text-anchor="end">10<tspan dy="-5" font-size="10">−9</tspan></text>
  <path class="grid" d="M80 240.5L600 240.5"/>
  <text x="72" y="244.5" class="t2" text-anchor="end">10<tspan dy="-5" font-size="10">−12</tspan></text>
  <path class="axis" d="M80 270L80 275"/>
  <text x="80" y="290" class="t2" text-anchor="middle">3</text>
  <path class="axis" d="M113.548 270L113.548 275"/>
  <text x="113.548" y="290" class="t2" text-anchor="middle">7</text>
  <path class="axis" d="M180.645 270L180.645 275"/>
  <text x="180.645" y="290" class="t2" text-anchor="middle">15</text>
  <path class="axis" d="M264.516 270L264.516 275"/>
  <text x="264.516" y="290" class="t2" text-anchor="middle">25</text>
  <path class="axis" d="M348.387 270L348.387 275"/>
  <text x="348.387" y="290" class="t2" text-anchor="middle">35</text>
  <path class="axis" d="M432.258 270L432.258 275"/>
  <text x="432.258" y="290" class="t2" text-anchor="middle">45</text>
  <path class="axis" d="M516.129 270L516.129 275"/>
  <text x="516.129" y="290" class="t2" text-anchor="middle">55</text>
  <path class="axis" d="M600 270L600 275"/>
  <text x="600" y="290" class="t2" text-anchor="middle">65</text>
  <path class="axis" d="M80 34V270H600"/>
  <text x="340" y="312" class="t2" text-anchor="middle">code distance d</text>
  <text x="40" y="22" class="t2">logical error per cycle</text>
  <path class="edge dash" d="M80 240.5L600 240.5"/>
  <path class="s1" d="M80.0 47.4L84.2 49.1L88.4 50.7L92.6 52.3L96.8 53.9L101.0 55.6L105.2 57.2L109.4 58.8L113.5 60.4L117.7 62.1L121.9 63.7L126.1 65.3L130.3 66.9L134.5 68.6L138.7 70.2L142.9 71.8L147.1 73.4L151.3 75.1L155.5 76.7L159.7 78.3L163.9 79.9L168.1 81.6L172.3 83.2L176.5 84.8L180.6 86.4L184.8 88.1L189.0 89.7L193.2 91.3L197.4 92.9L201.6 94.6L205.8 96.2L210.0 97.8L214.2 99.4L218.4 101.1L222.6 102.7L226.8 104.3L231.0 105.9L235.2 107.6L239.4 109.2L243.5 110.8L247.7 112.4L251.9 114.1L256.1 115.7L260.3 117.3L264.5 118.9L268.7 120.6L272.9 122.2L277.1 123.8L281.3 125.4L285.5 127.0L289.7 128.7L293.9 130.3L298.1 131.9L302.3 133.5L306.5 135.2L310.6 136.8L314.8 138.4L319.0 140.0L323.2 141.7L327.4 143.3L331.6 144.9L335.8 146.5L340.0 148.2L344.2 149.8L348.4 151.4L352.6 153.0L356.8 154.7L361.0 156.3L365.2 157.9L369.4 159.5L373.5 161.2L377.7 162.8L381.9 164.4L386.1 166.0L390.3 167.7L394.5 169.3L398.7 170.9L402.9 172.5L407.1 174.2L411.3 175.8L415.5 177.4L419.7 179.0L423.9 180.7L428.1 182.3L432.3 183.9L436.5 185.5L440.6 187.2L444.8 188.8L449.0 190.4L453.2 192.0L457.4 193.7L461.6 195.3L465.8 196.9L470.0 198.5L474.2 200.2L478.4 201.8L482.6 203.4L486.8 205.0L491.0 206.7L495.2 208.3L499.4 209.9L503.5 211.5L507.7 213.1L511.9 214.8L516.1 216.4L520.3 218.0L524.5 219.6L528.7 221.3L532.9 222.9L537.1 224.5L541.3 226.1L545.5 227.8L549.7 229.4L553.9 231.0L558.1 232.6L562.3 234.3L566.5 235.9L570.6 237.5L574.8 239.1L579.0 240.8L583.2 242.4L587.4 244.0L591.6 245.6L595.8 247.3L600.0 248.9"/>
  <path class="s2" d="M80.0 58.1L84.2 61.1L88.4 64.1L92.6 67.0L96.8 70.0L101.0 72.9L105.2 75.9L109.4 78.9L113.5 81.8L117.7 84.8L121.9 87.7L126.1 90.7L130.3 93.7L134.5 96.6L138.7 99.6L142.9 102.5L147.1 105.5L151.3 108.5L155.5 111.4L159.7 114.4L163.9 117.3L168.1 120.3L172.3 123.3L176.5 126.2L180.6 129.2L184.8 132.1L189.0 135.1L193.2 138.1L197.4 141.0L201.6 144.0L205.8 146.9L210.0 149.9L214.2 152.9L218.4 155.8L222.6 158.8L226.8 161.7L231.0 164.7L235.2 167.7L239.4 170.6L243.5 173.6L247.7 176.5L251.9 179.5L256.1 182.5L260.3 185.4L264.5 188.4L268.7 191.3L272.9 194.3L277.1 197.3L281.3 200.2L285.5 203.2L289.7 206.1L293.9 209.1L298.1 212.1L302.3 215.0L306.5 218.0L310.6 220.9L314.8 223.9L319.0 226.9L323.2 229.8L327.4 232.8L331.6 235.7L335.8 238.7L340.0 241.7L344.2 244.6L348.4 247.6L352.6 250.5L356.8 253.5L361.0 256.5L365.2 259.4L369.4 262.4L373.5 265.3"/>
  <path class="s3" d="M80.0 73.8L84.2 78.7L88.4 83.6L92.6 88.5L96.8 93.4L101.0 98.4L105.2 103.3L109.4 108.2L113.5 113.1L117.7 118.0L121.9 122.9L126.1 127.9L130.3 132.8L134.5 137.7L138.7 142.6L142.9 147.5L147.1 152.4L151.3 157.4L155.5 162.3L159.7 167.2L163.9 172.1L168.1 177.0L172.3 181.9L176.5 186.9L180.6 191.8L184.8 196.7L189.0 201.6L193.2 206.5L197.4 211.4L201.6 216.4L205.8 221.3L210.0 226.2L214.2 231.1L218.4 236.0L222.6 240.9L226.8 245.9L231.0 250.8L235.2 255.7L239.4 260.6L243.5 265.5"/>
  <text x="566.452" y="206.5" class="th" text-anchor="middle">Λ = 2.14</text>
  <text x="357.806" y="204.833" class="th">Λ = 4</text>
  <text x="155.484" y="201.167" class="th" text-anchor="end">Λ = 10</text>
  <circle class="fa" cx="583.2" cy="240.5" r="5"/>
  <circle class="fa" cx="348.4" cy="240.5" r="5"/>
  <circle class="fa" cx="231.0" cy="240.5" r="5"/>
  <text x="218.968" y="259.5" class="t2" text-anchor="end">881 qubits</text>
  <text x="357.387" y="232.5" class="t2">2,449</text>
  <text x="591.226" y="232.5" class="t2">7,937</text>
  <circle class="f1" cx="80.0" cy="47.4" r="4.5"/>
  <circle class="f1" cx="96.8" cy="53.9" r="4.5"/>
  <circle class="f1" cx="113.5" cy="60.4" r="4.5"/>
  <text x="126.129" y="50.1166" class="t2">Willow, d = 3, 5, 7</text>
</svg>
<figcaption>What a better Λ buys. All lines use ε = 0.03 Λ<sup>−(<em>d</em>+1)/2</sup>, with the prefactor set by Willow’s measured 0.143% at distance 7. Reaching 10<sup>−12</sup> takes 7,937 physical qubits per logical qubit at Willow’s Λ and 881 at Λ = 10. Near threshold, halving the physical error rate roughly doubles Λ, which from Willow’s level would almost halve the distance required.</figcaption>
</figure>

**qLDPC codes** give up strict planarity, needing some long-range couplers, in exchange for far better encoding rates. IBM's roadmap is built on bivariate bicycle codes. The first small ones ran on superconducting chips in 2025 and reached the break-even regime in 2026. Neutral-atom and trapped-ion platforms can realize such codes natively, because they can move qubits. **Floquet codes** (Hastings–Haah, 2021) produce their logical qubits from a periodic sequence of two-qubit measurements, which suits hardware with native pair measurements.

```mermaid
flowchart LR
    D["Data qubits"] --> SM["Measure<br/>checks"]
    SM -->|"syndrome,<br/>each ~1 μs"| DEC["Decoder"]
    DEC --> PF["Update<br/>Pauli frame"]
    PF --> D
```

**Decoding** must keep up with syndrome generation in real time, typically one round per microsecond on superconducting hardware. Otherwise a backlog builds up exponentially. Standard decoders are minimum-weight perfect matching (PyMatching, with sparse blossom), union-find, belief propagation with ordered-statistics post-processing (BP-OSD) for qLDPC codes, and neural decoders. Google DeepMind's AlphaQubit (2024) was more accurate than matching on experimental data but too slow to use live; its successor (preprint, December 2025) decodes surface codes up to distance 11 in under 1 μs per cycle on commercial accelerators. Corrections are usually tracked in a classical **Pauli frame** rather than applied physically.

### Fault-Tolerant Computation

> **Threshold Theorem.** There is a constant $p_{\text{th}} > 0$ such that if every physical component fails with probability $p < p_{\text{th}}$, a circuit of size $T$ can be simulated to accuracy $\epsilon$ with only $O(\mathrm{polylog}(T/\epsilon))$ overhead per gate (Aharonov–Ben-Or; Kitaev; Knill–Laflamme–Zurek). With concatenated codes, each level of encoding squares the relative error, $p^{(\ell)} \approx p_{\text{th}}(p/p_{\text{th}})^{2^\ell}$, so the error falls doubly exponentially in the number of levels.
{: .key }

**No free universal gate set.** By the **Eastin–Knill theorem**, no code that can detect errors has a universal set of *transversal* gates, meaning gates applied qubit-by-qubit that therefore cannot spread errors within a block. Surface codes implement Clifford gates cheaply through lattice surgery. The non-Clifford $T$ gate is supplied by consuming a **magic state** $|T\rangle = T|+\rangle$:

- **Magic state distillation** (Bravyi–Kitaev, 2005) turns many noisy magic states into fewer, cleaner ones. The 15-to-1 protocol takes the error from $p$ to $35p^3$. Distillation "factories" have historically dominated the qubit budgets of fault-tolerant resource estimates.
- **Magic state cultivation** (Gidney–Shutty–Jones, 2024) grows a high-fidelity $T$ state inside a single surface-code patch, at a small fraction of distillation's cost. It is one reason the 2025 RSA-2048 estimate dropped below a million qubits. Google demonstrated it on Willow in October 2026 (*Science*): cultivation in a distance-3 color code, transfer to a distance-5 surface code, errors about 40 times lower than without it, and $T$ states of 99.99% fidelity.

### Experimental Milestones

| Year | Group / platform | Result |
|------|------------------|--------|
| 2023 | Google, superconducting (Sycamore) | Distance-5 surface code slightly beats distance-3, the first sign of scaling |
| 2023–24 | Harvard / QuEra / MIT, neutral atoms | Logical processor with up to 48 logical qubits; transversal gates on reconfigurable atom arrays (Bluvstein et al.) |
| 2024 | Quantinuum, trapped ions; Microsoft collaboration | Logical qubits with error rates well below physical, using high-fidelity ion gates |
| Dec 2024 | Google Willow, 105 qubits | Below threshold: $\Lambda = 2.14 \pm 0.02$; distance-7 memory at 0.143% error per cycle, 2.4 times the lifetime of the best physical qubit; real-time decoding at distance 5 |
| 2025 | Harvard / MIT / QuEra | 448-atom integrated fault-tolerant architecture operating below threshold; separately, a 3,000-qubit array run continuously for over two hours with atom reloading |
| Dec 2025 | USTC Zuchongzhi 3.2 | Second below-threshold superconducting surface code: $\Lambda = 1.40 \pm 0.06$ at distance 7 |
| Mar 2026 | Quantinuum Helios, 98 barium ions | High-rate codes: 94 error-detected or 48 error-corrected logical qubits; logical gate errors near $10^{-4}$ against $8 \times 10^{-4}$ physical |
| Oct 2026 | Google Willow | Magic state cultivation at 99.99% fidelity |
| Oct 2026 | Quantinuum Helios | Color codes at distance 3, 5 and 7 with $\Lambda \approx 12$ and logical error rates down to $5 \times 10^{-6}$; encoded Clifford gates at $7 \times 10^{-5}$ (preprint) |

The two October results mark where the field stands. Error suppression by a factor of twelve per step means that a trapped-ion machine could use much smaller blocks than the surface-code estimates above assume, at the price of cycles roughly a thousand times slower. And the non-Clifford resource, once the largest item in every budget, now works in hardware.

What has not been shown is scale: hundreds of logical qubits, all below threshold, running $10^8$ or more operations with live decoding and a steady supply of magic states. IBM's "Starling" (200 logical qubits, $10^8$ gates) is still scheduled for 2029 in the company's November 2026 update.

## Near-Term Algorithms

**NISQ** (Noisy Intermediate-Scale Quantum, Preskill 2018) describes machines with tens to hundreds of qubits and no full error correction. The standard NISQ approach is the **variational hybrid loop**:

```mermaid
flowchart LR
    Q["Quantum: prepare |ψ(θ)⟩<br/>measure ⟨H⟩"] --> C["Classical optimizer<br/>update θ"]
    C --> Q
```

### VQE and Variational Algorithms

The **variational quantum eigensolver** minimizes $E(\theta) = \langle\psi(\theta)|H|\psi(\theta)\rangle \geq E_0$ over a parameterized circuit $U(\theta) = \prod_i e^{-i\theta_i G_i}$. Gradients come from the **parameter-shift rule**: for generators with eigenvalues $\pm\frac{1}{2}$,

$$\frac{\partial E}{\partial \theta_i} = \frac{1}{2}\left[E\!\left(\theta + \tfrac{\pi}{2}e_i\right) - E\!\left(\theta - \tfrac{\pi}{2}e_i\right)\right].$$

Ansatz choices range from hardware-efficient layers to chemistry-inspired unitary coupled cluster (UCCSD) and adaptive constructions (ADAPT-VQE). VQE has several known obstacles:

- **Measurement cost.** Estimating $E$ to precision $\epsilon$ needs $O(1/\epsilon^2)$ shots per term. Chemical accuracy on realistic molecules requires an impractical number of shots.
- **Barren plateaus.** For sufficiently expressive random circuits (approximate 2-designs), gradient variance vanishes exponentially, $\mathrm{Var}[\partial_i E] \in O(2^{-n})$ (McClean et al., 2018). Global cost functions and noise cause the same effect.
- **Barren plateaus vs. simulability.** A 2023–2025 line of work (Cerezo et al. and others) argues that the architectures *provably* free of barren plateaus are, in most known cases, the ones whose loss landscapes can be simulated or estimated classically. Trainability and quantum advantage appear to be in tension.

### Error Mitigation

Error *mitigation* estimates noise-free **expectation values** from noisy runs without encoding logical qubits:

- **Zero-noise extrapolation (ZNE).** Deliberately amplify noise, by pulse stretching or gate folding, to levels $\lambda, 2\lambda, 3\lambda, \dots$, then extrapolate to $\lambda = 0$.
- **Probabilistic error cancellation (PEC).** Learn the noise channel, write its inverse as a quasi-probability mixture of implementable operations, and sample from it. The result is unbiased, but the variance is multiplied by $\gamma^2$ per layer.
- **Symmetry verification, virtual distillation, and Clifford data regression.** These exploit conserved quantities, multiple state copies, or classically simulable training circuits.

**Fundamental limit.** For generic noise, every mitigation method needs a sampling overhead exponential in circuit depth times error rate. That result is proven for broad classes of methods (Takagi et al.; Quek et al., 2022–2024). Mitigation extends the reach of today's devices and pairs well with partial error correction, but it cannot replace fault tolerance.

## Quantum Machine Learning

Quantum machine learning (QML) has two distinct settings with different outlooks:

- **Classical data, quantum model.** Examples are quantum kernels $K(x, x') = |\langle\phi(x)|\phi(x')\rangle|^2$ with feature maps $x \mapsto |\phi(x)\rangle$ (Havlíček et al., 2019), and parameterized circuits used as neural networks. A *provable* advantage exists for engineered data built on discrete-log hardness (Liu–Arunachalam–Temme, 2021), but not for natural datasets. Loading classical data into amplitudes can cancel any speedup, and dequantization removes many claimed advantages. Quantum kernels also suffer from **exponential concentration**: kernel values converge to a constant as $n$ grows, which parallels barren plateaus. (Classical kernel theory is covered in [AI Mathematics](../ai-mathematics/).)
- **Quantum data.** The data are quantum states or processes produced by experiments or sensors. Here the advantages are rigorous and large. Learners with quantum memory can predict properties of unknown states and processes with **exponentially fewer experiments** than conventional measure-and-analyze protocols (Huang et al., *Science* 2022). **Classical shadows** (Huang–Kueng–Preskill, 2020) predict $M$ observables from $O(\log M)$ randomized measurements and are now a standard tool.

## Optimization

### Adiabatic Quantum Computation

Evolve slowly from $H(0) = H_{\text{init}}$, whose ground state is easy to prepare, to $H(1) = H_{\text{problem}}$, whose ground state encodes the answer, along $H(s)$, $s = t/T$. By the adiabatic theorem the system stays near the instantaneous ground state if

$$T = O\!\left(\frac{\max_s \|\partial_s H\|}{g_{\min}^2}\right), \qquad g_{\min} = \min_{s \in [0,1]} \big(E_1(s) - E_0(s)\big),$$

up to refinements for the precise form of the bound. Adiabatic computation is polynomially equivalent to the circuit model (Aharonov et al., 2004). For hard optimization instances, however, $g_{\min}$ typically closes exponentially at first-order phase transitions, and no generic exponential speedup is known. Quantum annealers are the noisy, finite-temperature, non-universal version of this idea.

### QAOA

The **Quantum Approximate Optimization Algorithm** (Farhi–Goldstone–Gutmann, 2014) alternates a cost Hamiltonian $H_C$ and a mixer $H_B = \sum_i X_i$ for $p$ layers:

$$|\vec\gamma, \vec\beta\rangle = \prod_{\ell=1}^{p} e^{-i\beta_\ell H_B} e^{-i\gamma_\ell H_C}\,|+\rangle^{\otimes n}.$$

At $p = 1$ on 3-regular graphs, QAOA guarantees a MaxCut approximation ratio of at least $0.6924$. That is below the Goemans–Williamson SDP bound of $0.878$. As $p \to \infty$ it recovers adiabatic evolution. Locality arguments limit low-depth QAOA on sparse random graphs, and no advantage over the best classical heuristics has been shown for any practical problem class.

### Decoded Quantum Interferometry

**DQI** (Jordan et al., arXiv 2024, *Nature* 2025) uses the QFT to reduce an optimization problem to a *decoding* problem for a related classical code. When that code has algebraic structure that makes decoding efficient, as Reed–Solomon codes do, DQI satisfies a larger fraction of constraints than any known polynomial-time classical algorithm. The main example is **Optimal Polynomial Intersection**, where DQI gives a superpolynomial speedup over known classical methods. DQI is one of the few new candidates for exponential advantage on an optimization-type problem, and it needs fault-tolerant hardware. Work in 2026 has pulled in both directions. The quantum side of Optimal Polynomial Intersection has been reduced to nearly linear time (Rosmanis; Khattar et al.). Outside the algebraic cases, classical sampling comes close to matching DQI (Gil-Fuster et al.), and with classical decoders it faces an information-theoretic barrier on bounded-degree instances (Kramer, Schubert, Eisert).

## Topological Quantum Computing

Topological quantum computing stores information in global degrees of freedom of a topological phase, which local noise cannot access. Error protection would then be a property of the hardware instead of an expensive software layer.

### Anyons and Braiding

In two dimensions, exchanging particles can produce statistics other than bosonic or fermionic:

- **Abelian anyons.** An exchange multiplies the state by a phase $e^{i\theta}$. Examples are the excitations of the toric code and of Laughlin fractional quantum Hall states.
- **Non-abelian anyons.** A collection of anyons has a degenerate fusion space, and braiding acts on it by a **unitary matrix** $B \in U(D)$. Braids compose non-commutatively, and together they form a representation of the braid group.

Computational power depends on the anyon model:

| Anyon model | Fusion rule | Braiding gives | Realization |
|-------------|-------------|----------------|-------------|
| Ising (Majorana) | $\sigma \times \sigma = 1 + \psi$ | Only Clifford gates; needs magic states for universality | Candidate: Majorana zero modes, $\nu = 5/2$ FQH |
| Fibonacci | $\tau \times \tau = 1 + \tau$ | Dense in $SU(2)$, so **universal** from braiding alone | Candidate: $\nu = 12/5$ FQH; not yet realized |

### The Toric Code

Place qubits on the edges of an $L \times L$ lattice on a torus, with star and plaquette operators

$$A_s = \prod_{i \in \mathrm{star}(s)} X_i, \qquad B_p = \prod_{i \in \partial p} Z_i, \qquad H = -\sum_s A_s - \sum_p B_p.$$

The ground space is 4-fold degenerate, which encodes 2 logical qubits. The logical operators are non-contractible loops, so the code distance is $L$. A $Z$ error anticommutes with neighboring star operators and creates a pair of **$e$** (electric) excitations. An $X$ error creates **$m$** (magnetic) excitations on plaquettes. The fusion rules are $e \times e = m \times m = 1$ and $e \times m = \epsilon$, a fermion. Braiding $e$ around $m$ gives a phase of $-1$. These anyons are abelian. The planar version of this model is the surface code.

### The Kitaev Chain and Majorana Zero Modes

For spinless fermions with $p$-wave pairing on an $N$-site chain,

$$H = -\mu\sum_{j} c_j^\dagger c_j - \sum_{j}\left(t\, c_j^\dagger c_{j+1} - \Delta\, c_j c_{j+1} + \text{h.c.}\right).$$

Write each fermion as two Majorana operators, $c_j = \frac{1}{2}(a_j + i b_j)$, with $a_j^\dagger = a_j$ and $a_j^2 = 1$. At the special point $\mu = 0$, $t = \Delta$ the Hamiltonian becomes

$$H = i t \sum_{j=1}^{N-1} b_j a_{j+1},$$

up to sign convention. This pairs Majoranas on *neighboring* sites and leaves $a_1$ and $b_N$ unpaired at the two ends. Together they form one zero-energy fermionic mode whose occupation is a nonlocally stored qubit. The topological phase persists for $|\mu| < 2|t|$ with $\Delta \neq 0$, where the end modes are exponentially localized with splitting $\sim e^{-N/\xi}$.

**Experimental status.** Braiding of Majorana modes has not been demonstrated unambiguously. Microsoft's 2025 "Majorana 1" announcement and the accompanying Nature paper reported interferometric parity measurements in InAs–Al nanowires. The peer-review file published with the paper stated that it did not establish the presence of topological modes. In June 2026 *Nature* published a formal critique by Henry Legg of the gap-detection protocol behind the devices, with Microsoft's reply defending its conclusions, in the same month that the company announced a second chip, "Majorana 2". The claims remain disputed. Topological protection is still a long-term bet, and the leading fault-tolerance roadmaps rely on conventional codes.

## Cryptographic Implications

Shor's algorithm breaks RSA, finite-field Diffie–Hellman, and elliptic-curve cryptography once a large enough fault-tolerant machine exists. Grover's algorithm only halves the effective key length of symmetric primitives. Estimates for RSA-2048 fell by a factor of 20 in 2025 and by another factor of 10 in early 2026 ([details](#shors-algorithm)), so migration timelines have tightened. **"Harvest now, decrypt later"** makes the threat current for any data that must stay confidential for years.

**Standards status (December 2026):**

| Standard | Algorithm | Basis | Status |
|----------|-----------|-------|--------|
| FIPS 203 (ML-KEM) | CRYSTALS-Kyber | Module-LWE | Final, Aug 2024 |
| FIPS 204 (ML-DSA) | CRYSTALS-Dilithium | Module-LWE/SIS | Final, Aug 2024 |
| FIPS 205 (SLH-DSA) | SPHINCS+ | Hash-based | Final, Aug 2024 |
| FIPS 206 (FN-DSA) | Falcon | NTRU lattices | In development; draft submitted for approval Aug 2025, publication not confirmed |
| FIPS 207 (planned) | HQC | Quasi-cyclic codes | Selected Mar 2025 as backup KEM; draft pending |

The quantum hardness of lattice schemes rests on **Learning With Errors**: given $(A, As + e \bmod q)$ with small error $e$, recover $s$. Regev (2005) gave a *quantum* reduction from worst-case lattice problems (GapSVP, SIVP) to LWE. Solving LWE efficiently would therefore give a quantum algorithm for worst-case lattice problems, which are believed hard even for quantum computers. The isogeny scheme SIKE was broken *classically* in 2022, a reminder that "post-quantum" also requires classical cryptanalysis. For constructions, security proofs, and the full post-quantum landscape, see [Cryptography: Post-Quantum](../cryptography/#post-quantum-cryptography).

## Quantum Shannon Theory

**Holevo bound.** If classical messages are encoded into states $\rho_i$ with probabilities $p_i$, the accessible information is bounded by the Holevo quantity

$$\chi\big(\{p_i, \rho_i\}\big) = S\!\left(\sum_i p_i \rho_i\right) - \sum_i p_i S(\rho_i) \leq \log_2 d,$$

where $S$ is the von Neumann entropy and $d$ the dimension. So $n$ qubits carry at most $n$ bits of classical information without entanglement assistance.

**Classical capacity (Holevo–Schumacher–Westmoreland).** The capacity of a channel $\mathcal{N}$ is the *regularized* Holevo quantity

$$C(\mathcal{N}) = \lim_{n \to \infty} \frac{1}{n}\,\chi^*\!\left(\mathcal{N}^{\otimes n}\right), \qquad \chi^*(\mathcal{N}) = \max_{\{p_i, \rho_i\}} \chi\big(\{p_i, \mathcal{N}(\rho_i)\}\big).$$

Hastings (2009) showed that $\chi^*$ is **not additive** in general, so the regularization cannot be dropped, and computing the capacity is hard in general.

**Quantum capacity (Lloyd–Shor–Devetak).** The rate of reliable qubit transmission is the regularized **coherent information**:

$$Q(\mathcal{N}) = \lim_{n\to\infty}\frac{1}{n}\max_{\rho} I_c\big(\rho, \mathcal{N}^{\otimes n}\big), \qquad I_c = S(B) - S(AB).$$

Quantum capacity shows **superactivation**: two channels that each have zero quantum capacity can have positive capacity when used together (Smith–Yard, 2008). Entanglement-assisted classical capacity, by contrast, is given by a single-letter formula, the quantum mutual information (Bennett–Shor–Smolin–Thapliyal). See [Information & Coding Theory](../information-coding-theory/#quantum-information-measures) for the underlying entropy measures.

## References

**Textbooks and surveys**

1. Nielsen, M. A., & Chuang, I. L. (2010). *Quantum Computation and Quantum Information* (10th anniversary ed.). Cambridge University Press.
2. Kitaev, A., Shen, A., & Vyalyi, M. (2002). *Classical and Quantum Computation*. AMS.
3. Preskill, J. (2018). "Quantum Computing in the NISQ era and beyond." *Quantum* 2, 79.
4. Martyn, J. M., Rossi, Z. M., Tan, A. K., & Chuang, I. L. (2021). "Grand unification of quantum algorithms." *PRX Quantum* 2, 040203.
5. Gottesman, D. (1997). *Stabilizer Codes and Quantum Error Correction*. PhD thesis, Caltech.

**Algorithms and complexity**

6. Shor, P. W. (1997). "Polynomial-time algorithms for prime factorization and discrete logarithms on a quantum computer." *SIAM J. Comput.* 26(5).
7. Grover, L. K. (1996). "A fast quantum mechanical algorithm for database search." *STOC '96*.
8. Harrow, A. W., Hassidim, A., & Lloyd, S. (2009). "Quantum algorithm for linear systems of equations." *PRL* 103, 150502.
9. Gilyén, A., Su, Y., Low, G. H., & Wiebe, N. (2019). "Quantum singular value transformation and beyond." *STOC '19*.
10. Raz, R., & Tal, A. (2019). "Oracle separation of BQP and PH." *STOC '19*.
11. Regev, O. (2023). "An efficient quantum factoring algorithm." arXiv:2308.06572.
12. Jordan, S. P., et al. (2025). "Optimization by decoded quantum interferometry." *Nature*. arXiv:2408.08292.

**Resource estimates**

13. Gidney, C., & Ekerå, M. (2021). "How to factor 2048 bit RSA integers in 8 hours using 20 million noisy qubits." *Quantum* 5, 433.
14. Gidney, C. (2025). "How to factor 2048 bit RSA integers with less than a million noisy qubits." arXiv:2505.15917.
15. Babbush, R., et al. (2026). "Securing Elliptic Curve Cryptocurrencies against Quantum Vulnerabilities: Resource Estimates and Mitigations." arXiv:2603.28846.

**Error correction and experiments**

16. Arute, F., et al. (2019). "Quantum supremacy using a programmable superconducting processor." *Nature* 574, 505.
17. Google Quantum AI (2023). "Suppressing quantum errors by scaling a surface code logical qubit." *Nature* 614, 676.
18. Kim, Y., et al. (2023). "Evidence for the utility of quantum computing before fault tolerance." *Nature* 618, 500.
19. Bluvstein, D., et al. (2024). "Logical quantum processor based on reconfigurable atom arrays." *Nature* 626, 58.
20. Bravyi, S., et al. (2024). "High-threshold and low-overhead fault-tolerant quantum memory." *Nature* 627, 778.
21. Google Quantum AI and Collaborators (2025). "Quantum error correction below the surface code threshold." *Nature* 638, 920. arXiv:2408.13687.
22. Gidney, C., Shutty, N., & Jones, C. (2024). "Magic state cultivation: growing T states as cheap as CNOT gates." arXiv:2409.17595.
23. Google Quantum AI and Collaborators (2025). "Observation of constructive interference at the edge of quantum ergodicity" (Quantum Echoes). *Nature* 646. arXiv:2506.10191.

**Learning**

24. Huang, H.-Y., Kueng, R., & Preskill, J. (2020). "Predicting many properties of a quantum system from very few measurements." *Nature Physics* 16, 1050.
25. Huang, H.-Y., et al. (2022). "Quantum advantage in learning from experiments." *Science* 376, 1182.

**Results from 2026**

26. Webster, P., et al. (2026). "The Pinnacle Architecture: Reducing the cost of breaking RSA-2048 to 100 000 physical qubits using quantum LDPC codes." arXiv:2602.11457.
27. Cain, M., et al. (2026). "Shor's algorithm is possible with as few as 10,000 reconfigurable atomic qubits." arXiv:2603.28627.
28. LaRose, R. (2026). "A brief history of quantum vs classical computational advantage." *Quantum* 10, 2198. arXiv:2412.14703.
29. Lavasani, A., et al. (2026). "Quantum error correction well below the color code threshold." arXiv:2610.24077.
30. Bermejo, P., & Cerezo, M. (2026). "Coherent-core simulation of out-of-time-order correlators." arXiv:2612.17283.

## See also

- [Qubits to Hardware](../../technology/quantumcomputing.html): a practical introduction, with a circuit simulator and Grover's algorithm to step through.
- [Complexity Theory](../complexity-theory/): the classical hierarchy against which BQP is measured.
- [Cryptography](../cryptography/): lattice constructions and the post-quantum standards.
- [Information & Coding Theory](../information-coding-theory/): the classical codes behind CSS and qLDPC codes, and quantum entropy.
- [Quantum Mechanics](../../physics/quantum-mechanics/): states, operators and measurement.

