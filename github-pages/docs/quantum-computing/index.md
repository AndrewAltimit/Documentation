---
layout: docs
title: Quantum Computing
description: "What quantum computers can and cannot do, how far the hardware is from doing it as of December 2026, and which page to read for each part of the subject."
permalink: /docs/quantum-computing/
---

A quantum computer stores information in the joint state of $n$ two-level systems, described by $2^n$ complex amplitudes. Gates change the amplitudes, and a measurement returns just $n$ bits, drawn at random with probabilities given by the squared magnitudes. The skill is in arranging **interference**, so that amplitudes leading to wrong answers cancel before anyone looks. That works for a short list of problems with the right structure. For everything else a quantum computer is a slow, expensive classical one.

The short list matters because it contains two important things: the simulation of quantum matter, and the factoring and discrete-logarithm problems that protect most of today's encrypted traffic. Neither can yet be done at a useful scale. The figure shows the distance still to go for factoring, and why the estimate of that distance keeps changing.

<figure class="fig">
<svg viewBox="0 0 720 380" role="img" aria-label="Physical qubits against year on a log scale: published estimates for factoring RSA-2048 fall from one billion in 2012 to under one hundred thousand in 2026, while gate-model processors rise from 53 qubits in 2019 to about 100 to 1,100">
  <path class="grid" d="M58 324L618 324"/>
  <text class="t2" x="51" y="328" text-anchor="end">10¹</text>
  <path class="grid" d="M58 289.8L618 289.8"/>
  <text class="t2" x="51" y="293.8" text-anchor="end">10²</text>
  <path class="grid" d="M58 255.6L618 255.6"/>
  <text class="t2" x="51" y="259.6" text-anchor="end">10³</text>
  <path class="grid" d="M58 221.4L618 221.4"/>
  <text class="t2" x="51" y="225.4" text-anchor="end">10⁴</text>
  <path class="grid" d="M58 187.2L618 187.2"/>
  <text class="t2" x="51" y="191.2" text-anchor="end">10⁵</text>
  <path class="grid" d="M58 153L618 153"/>
  <text class="t2" x="51" y="157" text-anchor="end">10⁶</text>
  <path class="grid" d="M58 118.7L618 118.7"/>
  <text class="t2" x="51" y="122.7" text-anchor="end">10⁷</text>
  <path class="grid" d="M58 84.5L618 84.5"/>
  <text class="t2" x="51" y="88.5" text-anchor="end">10⁸</text>
  <path class="grid" d="M58 50.3L618 50.3"/>
  <text class="t2" x="51" y="54.3" text-anchor="end">10⁹</text>
  <path class="axis" d="M76.1 324L76.1 328"/>
  <text class="t2" x="76.1" y="342" text-anchor="middle">2012</text>
  <path class="axis" d="M184.5 324L184.5 328"/>
  <text class="t2" x="184.5" y="342" text-anchor="middle">2015</text>
  <path class="axis" d="M292.8 324L292.8 328"/>
  <text class="t2" x="292.8" y="342" text-anchor="middle">2018</text>
  <path class="axis" d="M401.2 324L401.2 328"/>
  <text class="t2" x="401.2" y="342" text-anchor="middle">2021</text>
  <path class="axis" d="M509.6 324L509.6 328"/>
  <text class="t2" x="509.6" y="342" text-anchor="middle">2024</text>
  <path class="axis" d="M618 324L618 328"/>
  <text class="t2" x="618" y="342" text-anchor="middle">2027</text>
  <path class="axis" d="M58 34V324H618"/>
  <text class="t2" x="24" y="22">physical qubits</text>
  <path class="s2" d="M97.7 50.3L267.5 50.3L267.5 72.2L336.2 72.2L336.2 76.6L345.2 76.6L345.2 108.4L560.2 108.4L560.2 153L585.5 153L585.5 187.2"/>
  <circle class="f2" cx="97.7" cy="50.3" r="4.5"/>
  <text class="t2" x="105.7" y="41.3" text-anchor="start">Fowler et al. 2012: 1 billion</text>
  <circle class="f2" cx="267.5" cy="72.2" r="4.5"/>
  <text class="t2" x="273.5" y="63.2" text-anchor="start">O’Gorman, Campbell 2017: 230 million</text>
  <circle class="f2" cx="336.2" cy="76.6" r="4.5"/>
  <circle class="f2" cx="345.2" cy="108.4" r="4.5"/>
  <text class="t2" x="336.2" y="113.4" text-anchor="end">Gidney, Ekerå 2019: 20 million</text>
  <circle class="f2" cx="560.2" cy="153" r="4.5"/>
  <text class="t2" x="551.2" y="158" text-anchor="end">Gidney 2025: under 1 million</text>
  <circle class="f2" cx="585.5" cy="187.2" r="4.5"/>
  <text class="t2" x="576.5" y="192.2" text-anchor="end">Pinnacle 2026: under 100,000</text>
  <circle class="f1" cx="357.9" cy="299.2" r="4.5"/>
  <text class="t2" x="357.9" y="317.2" text-anchor="middle">Sycamore 53</text>
  <circle class="f1" cx="432.7" cy="286.2" r="4.5"/>
  <text class="t2" x="424.7" y="279.2" text-anchor="end">Eagle 127</text>
  <circle class="f1" cx="506.7" cy="253.9" r="4.5"/>
  <text class="t2" x="498.7" y="246.9" text-anchor="end">Condor 1,121</text>
  <circle class="f1" cx="543.2" cy="289.1" r="4.5"/>
  <text class="t2" x="535.2" y="306.1" text-anchor="end">Willow 105</text>
  <circle class="f1" cx="576.5" cy="290.1" r="4.5"/>
  <text class="t2" x="578.5" y="322.1" text-anchor="middle">Helios 98</text>
  <circle class="f1" cx="605.7" cy="287.1" r="4.5"/>
  <text class="t2" x="613.7" y="291.1" text-anchor="start">Nighthawk r2 120</text>
  <text class="th" x="200" y="132.4" text-anchor="middle">needed to factor RSA-2048</text>
  <text class="th" x="150" y="273.5" text-anchor="middle">built (gate model)</text>
</svg>
<figcaption>Two trends closing a gap. The orange steps are published estimates of the noisy physical qubits needed to factor RSA-2048, all at a 0.1% gate error rate; they have fallen by four orders of magnitude through better codes and arithmetic, with the hardware assumptions unchanged except that the 2026 point needs long-range qLDPC connections. The blue dots are processors that exist. Qubit count is only one axis: every estimate also needs the machine to run error correction continuously, for hours to weeks.</figcaption>
</figure>

## What it is good for

| Problem | Speedup over the best classical method | How firmly established | What it needs |
|---|---|---|---|
| Simulating quantum dynamics (chemistry, materials, particle physics) | Exponential in general | Believed; the problem is as hard as anything a quantum computer can do | Hundreds of logical qubits for industrial chemistry; smaller physics problems are within reach first |
| Factoring and discrete logarithms (RSA, Diffie–Hellman, elliptic curves) | Super-polynomial | Quantum algorithm proven; classical hardness assumed | About 1,200–1,400 logical qubits, error-corrected for minutes to days |
| Unstructured search, Monte Carlo averages | Quadratic | Proven, and proven optimal for search | So many operations that the gain is [lost to slow clocks](../technology/quantumcomputing.html#grovers-algorithm-searching-the-unsearchable) for the foreseeable future |
| Optimization, machine learning on classical data | None demonstrated | Heuristic; several claimed speedups were later matched classically | Unknown |
| Sorting, databases, web serving, graphics | None | Lower bounds, or input too large to load | — |

Two misreadings cause most of the confusion. A superposition over all inputs is **not** a parallel search: measured directly, it returns one random input. And $2^n$ amplitudes are **not** $2^n$ bits of storage: at most $n$ classical bits can be read back from $n$ qubits (Holevo's bound).

## Where the field stands, December 2026

- **Error correction works, and gets better with size.** Google showed in 2024 that a surface code on its Willow chip halves its error rate with each step in code distance. In October 2026 Quantinuum reported a factor of about 12 per step for a color code on trapped ions, down to $5\times10^{-6}$ per cycle. Useful algorithms need $10^{-10}$ or lower.
- **Logic on protected qubits has begun, at small scale.** Neutral-atom and trapped-ion machines have run universal gate sets on encoded qubits, and in December 2026 Quantinuum reported such a computation steered by real-time decoding. These are demonstrations with tens of logical qubits at most.
- **Quantum advantage is claimed for narrow physics tasks, not for commercial ones.** Google's 2025 "Quantum Echoes" experiment and three IBM-partner preprints in July 2026 measure quantities that leading classical simulations could not reproduce. Earlier claims of this kind were often matched by better classical algorithms within months.
- **The cost of breaking encryption is falling on paper.** Published estimates for RSA-2048 went from 20 million physical qubits in 2019 to under 1 million in 2025 and under 100,000 in 2026. The standards bodies have responded with migration deadlines rather than predictions: NIST's final transition report deprecates today's public-key algorithms after 2030 and disallows them after 2035.

The evidence behind each point, with sources and the comparison of hardware platforms, is on [Qubits to Hardware](../technology/quantumcomputing.html#experimental-milestones).

### Reading a headline

When a press release reports a record, five questions separate progress from publicity:

1. **Physical or logical qubits?** A thousand physical qubits may hold one good logical qubit, or none.
2. **Corrected or detected?** Error *detection* throws away the runs in which something went wrong. The surviving results look clean, but the discarded fraction grows exponentially with circuit size.
3. **Memory or computation?** Keeping a logical qubit alive is easier than performing gates on it, and Clifford gates are easier than the non-Clifford gates that make the computation hard to simulate.
4. **Compared with which classical algorithm?** Brute-force simulation is the weakest opponent. Tensor networks and Pauli-path methods are the strong ones.
5. **Can the answer be checked?** By an efficient classical test, by repeating on a different machine, or not at all?

## Where to go next

```mermaid
flowchart LR
    A["Quantum mechanics:<br/>states and measurement"] --> B["Qubits to Hardware:<br/>gates, algorithms, codes, machines"]
    A --> C["The Physics of Qubits:<br/>control, noise, readout"]
    B --> D["Quantum Algorithms Research:<br/>proofs and complexity"]
    C --> D
    B --> E["Post-quantum<br/>cryptography"]
```

| If you want to | Read |
|---|---|
| Learn the subject from the beginning, with a Bloch sphere, a circuit simulator and Grover's algorithm to operate | [Qubits to Hardware](../technology/quantumcomputing.html) |
| Understand what a qubit physically is, how a pulse becomes a gate, and where errors come from | [The Physics of Qubits](../physics/quantum-mechanics/qm-computing.html) |
| Run a circuit today | [Programming quantum computers](../technology/quantumcomputing.html#getting-started-programming-quantum-computers) |
| See theorems and derivations: phase estimation, hidden subgroups, stabilizer codes, query bounds | [Quantum Algorithms Research](../advanced/quantum-algorithms-research/) |
| Place BQP among the complexity classes | [Computational Complexity Theory](../advanced/complexity-theory/) |
| Replace RSA and elliptic curves | [Cryptography: Foundations & Post-Quantum](../advanced/cryptography/) |
| Convince yourself that entanglement is not hidden classical information | [Bell's Theorem](../physics/quantum-mechanics/bell-inequalities-and-tests.html) |
| Know what classical simulation can do, the bar any quantum machine must clear | [Computational Methods](../physics/quantum-mechanics/qm-computational-methods.html) |

The only firm prerequisite is linear algebra over the complex numbers: vectors, unitary matrices, eigenvalues and tensor products. Physics helps for the hardware and is not needed for the algorithms.

## See also

- Nielsen and Chuang, *Quantum Computation and Quantum Information* (10th anniversary ed., 2010): the standard textbook.
- Preskill, [*Lecture Notes for Physics 219*](https://www.preskill.caltech.edu/ph229/): free, and especially good on error correction.
- [Quantum Algorithm Zoo](https://quantumalgorithmzoo.org/) and [Error Correction Zoo](https://errorcorrectionzoo.org/): maintained catalogues of algorithms and codes.
- [Information & Coding Theory](../advanced/information-coding-theory/): the classical and quantum theory of channels and codes.
