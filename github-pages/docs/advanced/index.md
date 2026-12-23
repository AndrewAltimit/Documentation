---
layout: docs
title: "Mathematics & Theory"
permalink: /docs/advanced/
description: "What can be computed, at what cost, how reliably information can be stored and sent, and the mathematics those answers rest on."
---

Most of this site describes how to build things. This section is about what can be built at all. Its results are unusual in being permanent: no faster machine will decide whether an arbitrary program halts, no code will send data reliably above the capacity of its channel, and no protocol will guarantee agreement in an asynchronous network where one node may crash.

The pages state definitions precisely and keep the proofs that explain something. They assume comfort with mathematical argument but build up from an example each time. The five [mathematical foundations](../math/) pages supply the linear algebra, probability, analysis and optimization that everything else uses.

<figure class="fig fig--wide">
<svg viewBox="0 0 800 464" role="img" aria-label="Nested classes from regular languages out to all languages, with an example in each and whether each is known to be smaller than the next">
<rect class="box" x="10" y="30" width="500" height="424" rx="10"/>
<text class="th" x="24" y="57">All languages</text>
<text class="t2" x="210" y="57">almost every set of strings</text>
<rect class="w6" x="19" y="76" width="482" height="371" rx="10"/>
<text class="th" x="33" y="103">Recognizable</text>
<text class="t2" x="210" y="103">does this program halt?</text>
<circle class="f3" cx="530" cy="77" r="5"/>
<text class="t2" x="544" y="82">Proved. More languages than programs.</text>
<rect class="w5" x="28" y="122" width="464" height="318" rx="10"/>
<text class="th" x="42" y="149">Decidable</text>
<text class="t2" x="210" y="149">equivalence of regexes with squaring</text>
<circle class="f3" cx="530" cy="123" r="5"/>
<text class="t2" x="544" y="128">Proved. The halting problem.</text>
<rect class="w4" x="37" y="168" width="446" height="265" rx="10"/>
<text class="th" x="51" y="195">PSPACE</text>
<text class="t2" x="210" y="195">who wins generalized Geography?</text>
<circle class="f3" cx="530" cy="169" r="5"/>
<text class="t2" x="544" y="174">Proved. The space hierarchy theorem.</text>
<rect class="w3" x="46" y="214" width="428" height="212" rx="10"/>
<text class="th" x="60" y="241">NP</text>
<text class="t2" x="210" y="241">satisfiability, the best tour</text>
<circle class="f2" cx="530" cy="215" r="5"/>
<text class="t2" x="544" y="220">Open. NP = PSPACE has not been ruled out.</text>
<rect class="w2" x="55" y="260" width="410" height="159" rx="10"/>
<text class="th" x="69" y="287">P</text>
<text class="t2" x="210" y="287">shortest paths, linear programming</text>
<circle class="f2" cx="530" cy="261" r="5"/>
<text class="t2" x="544" y="266">Open. P = NP has not been ruled out.</text>
<rect class="w1" x="64" y="306" width="392" height="106" rx="10"/>
<text class="th" x="78" y="333">Context-free</text>
<text class="t2" x="210" y="333">balanced brackets</text>
<circle class="f3" cx="530" cy="307" r="5"/>
<text class="t2" x="544" y="312">Proved. aⁿbⁿcⁿ is easy but not context-free.</text>
<rect class="hot" x="73" y="352" width="374" height="53" rx="10"/>
<text class="th" x="87" y="379">Regular</text>
<text class="t2" x="210" y="379">an even number of 1s</text>
<circle class="f3" cx="530" cy="353" r="5"/>
<text class="t2" x="544" y="358">Proved. aⁿbⁿ needs a counter.</text>
<text class="t2" x="24" y="20">Class of problems</text>
<text class="t2" x="210" y="20">A problem at this level</text>
<text class="t2" x="526" y="20">Is it really smaller than the ring outside it?</text>
</svg>
<figcaption>The territory of the first pages, drawn as nested classes. Each note on the right concerns the border at its height. The outer and inner borders are theorems. The two in the middle, where most practical optimization problems sit, are not: even P = PSPACE has never been ruled out.</figcaption>
</figure>

## The pages

{% include section-map.html id="theory" %}

## Which page answers which question

| Question | Page | The central result |
|---|---|---|
| Can a program decide this at all? | [Automata & formal languages](automata-and-formal-languages/) | The halting problem and Rice's theorem |
| How much time or memory must it take? | [Computational complexity](complexity-theory/) | NP-completeness, and what is and is not proved about it |
| If the exact answer is too expensive, how close can we get? | [Approximation algorithms](approximation-algorithms/) | Guarantees that match hardness bounds from the PCP theorem |
| How far can data be compressed, and how fast can it be sent? | [Information & coding theory](information-coding-theory/) | Shannon's source and channel coding theorems |
| What does "secure" mean, and what does it rest on? | [Cryptography](cryptography/) | Security by reduction to a hard problem |
| What do types and programs have to do with proofs? | [Category & type theory](category-and-type-theory/) | The Curry–Howard correspondence |
| What shape does data, or a distributed computation, have? | [Topology & geometry](topology-and-geometry-in-computation/) | Persistent homology; topological limits on agreement |
| What can machines agree on when some of them fail? | [Distributed systems theory](distributed-systems-theory/) | The FLP impossibility theorem |
| Why does learning from examples work? | [Mathematics of AI](ai-mathematics/) | Generalization bounds and their limits |
| What do quantum computers change? | [Quantum algorithms](quantum-algorithms-research/) | Shor, Grover and fault tolerance |

## Where to start

- **From programming.** Read [automata](automata-and-formal-languages/), then [complexity](complexity-theory/), then [approximation](approximation-algorithms/). Each uses the reductions introduced in the one before.
- **From communications, statistics or machine learning.** Start with [information and coding theory](information-coding-theory/). Entropy and divergence carry directly into the [mathematics of AI](ai-mathematics/).
- **From physics.** [Information theory](information-coding-theory/) meets [statistical mechanics](../physics/statistical-mechanics/) at entropy, and [quantum algorithms](quantum-algorithms-research/) starts from the [quantum mechanics](../physics/quantum-mechanics/) you know.
- **From building distributed systems.** [Distributed systems theory](distributed-systems-theory/) explains which of the [practical trade-offs](../distributed-systems/) are unavoidable.

> **A field in motion.** In autumn 2026 AI systems at OpenAI and Anthropic produced proofs of several long-open problems, among them the Unique Games Conjecture and the separation of VP from VNP, and refuted the Exponential Time Hypothesis. Many come with machine-checked Lean proofs, but few had been through peer review by December 2026. These pages say which claims are that recent. P versus NP is still open.
{: .warning }

## Tools of the trade

| Purpose | Tools |
|---|---|
| Proof assistants | Lean 4 with Mathlib, Rocq (formerly Coq), Isabelle/HOL, Agda |
| Specification and model checking | TLA+ (TLC, Apalache), Alloy, P |
| Automated reasoning | Z3 and cvc5 (SMT solvers), Vampire and E (first-order provers) |
| Computer algebra and numerics | SageMath, Mathematica, NumPy and SciPy |
| Quantum software | Qiskit, Cirq, PennyLane, Stim for stabilizer circuits |

New results appear first on [arXiv](https://arxiv.org/) (cs.CC, cs.DS, cs.IT, cs.LO, cs.DC, quant-ph), on [ECCC](https://eccc.weizmann.ac.il/) for complexity and on the [IACR ePrint archive](https://eprint.iacr.org/) for cryptography. The main conferences are STOC, FOCS, SODA and CCC for algorithms and complexity, CRYPTO and EUROCRYPT for cryptography, ISIT for information theory, LICS and POPL for logic and languages, COLT for learning theory, PODC and DISC for distributed computing, and QIP for quantum information.

## See also

- [Algorithms & data structures](../algorithms/): the constructive side, with working implementations
- [Quantum computing](../quantum-computing/): programming quantum computers
- [Cybersecurity](../technology/cybersecurity/): cryptography as deployed
- [Mathematical reference](../reference/): formulas, constants and notation
