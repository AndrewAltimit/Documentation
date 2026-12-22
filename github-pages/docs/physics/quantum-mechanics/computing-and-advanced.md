---
layout: docs
title: "Quantum Mechanics: Computing & Advanced Topics"
description: "A map of the graduate-level quantum mechanics pages, and one small system, a noisy driven qubit, seen from each of them."
permalink: /docs/physics/quantum-mechanics/computing-and-advanced.html
---

A first course treats closed systems of one or two particles in pure states. The four pages below remove those restrictions: systems that leak into their surroundings, systems of many particles, and systems controlled well enough to compute with. They can be read in any order once you know the material in [States, Operators & Dynamics](formalism.html).

## One Qubit, Four Points of View

The pages share their ideas more than their titles suggest. Take the smallest interesting example: a two-level system driven at resonance, which also decays by emitting photons.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 338" role="img" aria-label="Top: excited-state probability of one continuously monitored driven qubit, a Rabi oscillation interrupted by jumps to the ground state. Bottom: the average of 200 runs matches the damped oscillation from the master equation.">
<text x="60" y="22" class="th">One monitored qubit: smooth driving broken by quantum jumps</text>
<path class="grid" d="M60 136H700"/>
<text x="53" y="140" class="t2" text-anchor="end">0</text>
<path class="grid" d="M60 88H700"/>
<text x="53" y="92" class="t2" text-anchor="end">0.5</text>
<path class="grid" d="M60 40H700"/>
<text x="53" y="44" class="t2" text-anchor="end">1</text>
<path class="s2" d="M60.0 136.0L62.6 135.7L65.1 134.7L67.7 133.0L70.2 130.8L72.8 128.1L75.4 124.8L77.9 121.2L80.5 117.1L83.0 112.8L85.6 108.1L88.2 103.3L90.7 98.3L93.3 93.1L95.8 88.0L98.4 82.8L101.0 77.7L103.5 72.7L106.1 67.8L108.6 63.2L111.2 58.8L113.8 54.8L116.3 51.1L118.9 47.9L121.4 45.2L124.0 43.0L126.6 41.3L129.1 40.3L131.7 40.0L134.2 40.4L136.8 41.4L139.4 43.2L141.9 45.7L144.5 48.9L147.0 52.8L149.6 57.2L152.2 62.3L154.7 67.8L157.3 73.6L159.8 79.8L162.4 86.1L165.0 92.4L167.5 98.6L170.1 104.7L172.6 110.4L175.2 115.7L177.8 120.6L180.3 124.8L182.9 128.4L185.4 131.3L188.0 133.6L190.6 135.1L193.1 135.9L195.7 136.0L198.2 135.4L200.8 134.1L203.4 132.3L205.9 129.8L208.5 126.9L211.0 123.5L213.6 119.7L216.2 115.5L218.7 111.1L221.3 106.3L223.8 101.4L226.4 96.4L229.0 91.2L231.5 86.0L234.1 80.9L236.6 75.8L239.2 70.8L241.8 66.0L244.3 61.5L246.9 57.3L249.4 53.4L252.0 49.9L254.6 46.8L257.1 44.3L259.7 42.3L262.2 40.9L264.8 40.1L267.4 40.1L269.9 40.7L272.5 42.0L275.0 44.1L277.6 46.8L280.2 50.3L282.7 54.4L285.3 59.1L287.8 64.3L290.4 69.9L293.0 75.9L295.5 82.1L298.1 88.4L300.6 94.8L303.2 100.9L305.8 106.9L308.3 112.5L308.7 113.4"/>
<path class="edge dash" d="M308.7 113.4V136"/><path class="head" d="M303.7 145h10l-5 -9z"/>
<path class="s2" d="M309.0 136.0L311.5 135.7L314.1 134.7L316.6 133.0L319.2 130.8L321.8 128.1L324.3 124.8L326.9 121.2L329.4 117.1L332.0 112.8L334.6 108.1L337.1 103.3L339.7 98.3L342.2 93.1L344.8 88.0L347.4 82.8L349.9 77.7L352.5 72.7L355.0 67.8L357.6 63.2L360.2 58.8L362.7 54.8L365.3 51.1L367.8 47.9L370.4 45.2L373.0 43.0L375.5 41.3L378.1 40.3L380.6 40.0L383.2 40.4L385.8 41.4L388.3 43.2L390.9 45.7L393.4 48.9L396.0 52.8L398.6 57.2L401.1 62.3L403.7 67.8L406.2 73.6L408.8 79.8L411.4 86.1L413.9 92.4L416.5 98.6L419.0 104.7L421.6 110.4L424.2 115.7L426.7 120.6L429.3 124.8L431.8 128.4L434.4 131.3L437.0 133.6L439.5 135.1L442.1 135.9L444.6 136.0L447.2 135.4L449.8 134.1L452.3 132.3L454.9 129.8L457.4 126.9L460.0 123.5L462.6 119.7L465.1 115.5L467.7 111.1L470.2 106.3L472.8 101.4L475.4 96.4L477.9 91.2L480.5 86.0L483.0 80.9L485.6 75.8L488.2 70.8L490.7 66.0L493.3 61.5L495.8 57.3L498.4 53.4L501.0 49.9L503.5 46.8L506.1 44.3L508.6 42.3L511.2 40.9L513.8 40.1L516.3 40.1L518.9 40.7L521.4 42.0L524.0 44.1L526.6 46.8L529.1 50.3L531.7 54.4L534.2 59.1L536.8 64.3L539.4 69.9L541.9 75.9L544.5 82.1L547.0 88.4L549.2 93.7"/>
<path class="edge dash" d="M549.2 93.7V136"/><path class="head" d="M544.2 145h10l-5 -9z"/>
<path class="s2" d="M549.4 136.0L551.9 135.7L554.5 134.7L557.1 133.0L559.6 130.8L562.2 128.1L564.7 124.8L567.3 121.2L569.9 117.1L572.4 112.8L575.0 108.1L577.5 103.3L580.1 98.3L582.7 93.1L585.2 88.0L587.8 82.8L590.3 77.7L592.7 73.1"/>
<path class="edge dash" d="M592.7 73.1V136"/><path class="head" d="M587.7 145h10l-5 -9z"/>
<path class="s2" d="M592.9 136.0L595.5 135.7L598.0 134.7L600.6 133.0L603.1 130.8L605.7 128.1L608.3 124.8L610.8 121.2L613.4 117.1L615.9 112.8L618.5 108.1L621.1 103.3L623.6 98.3L626.2 93.1L628.7 88.0L631.3 82.8L633.9 77.7L636.4 72.7L639.0 67.8L641.5 63.2L644.1 58.8L646.7 54.8L649.2 51.1L651.8 47.9L654.3 45.2L656.9 43.0L659.5 41.3L662.0 40.3L662.9 40.1"/>
<path class="edge dash" d="M662.9 40.1V136"/><path class="head" d="M657.9 145h10l-5 -9z"/>
<path class="s2" d="M663.1 136.0L665.7 135.7L668.2 134.7L670.8 133.0L673.3 130.8L675.9 128.1L678.5 124.8L681.0 121.2L683.6 117.1L686.1 112.8L688.7 108.1L691.3 103.3L693.8 98.3L696.4 93.1L698.9 88.0L699.8 86.2"/>
<text x="60" y="176" class="th">Average of 200 such runs, and the master equation</text>
<path class="grid" d="M60 290H700"/>
<text x="53" y="294" class="t2" text-anchor="end">0</text>
<path class="grid" d="M60 242H700"/>
<text x="53" y="246" class="t2" text-anchor="end">0.5</text>
<path class="grid" d="M60 194H700"/>
<text x="53" y="198" class="t2" text-anchor="end">1</text>
<path class="s2" d="M60.0 290.0L63.2 289.5L66.4 287.9L69.6 285.4L72.8 282.1L76.0 278.3L79.2 273.6L82.4 268.5L85.6 263.0L88.8 257.3L92.0 251.2L95.2 245.5L98.4 240.0L101.6 233.8L104.8 228.8L108.0 223.4L111.2 219.5L114.4 215.4L117.6 213.5L120.8 209.7L124.0 209.4L127.2 208.9L130.4 209.1L133.6 210.2L136.8 212.9L140.0 217.0L143.2 219.0L146.4 222.5L149.6 226.1L152.8 230.3L156.0 233.3L159.2 236.8L162.4 241.5L165.6 246.1L168.8 250.1L172.0 254.3L175.2 257.4L178.4 259.5L181.6 261.3L184.8 263.8L188.0 264.3L191.2 265.1L194.4 264.6L197.6 264.3L200.8 263.0L204.0 261.8L207.2 260.4L210.4 257.7L213.6 255.0L216.8 252.2L220.0 250.2L223.2 247.0L226.4 243.9L229.6 241.8L232.8 238.5L236.0 235.8L239.2 233.7L242.4 232.6L245.6 231.6L248.8 230.2L252.0 229.6L255.2 229.3L258.4 229.5L261.6 230.0L264.8 230.0L268.0 230.5L271.2 231.4L274.4 232.9L277.6 233.8L280.8 235.8L284.0 236.6L287.2 237.8L290.4 239.7L293.6 241.7L296.8 243.4L300.0 244.4L303.2 246.2L306.4 248.9L309.6 250.8L312.8 252.1L316.0 252.6L319.2 253.1L322.4 253.4L325.6 253.5L328.8 253.0L332.0 252.5L335.2 251.6L338.4 252.1L341.6 250.6L344.8 249.0L348.0 247.4L351.2 245.5L354.4 244.6L357.6 242.8L360.8 240.8L364.0 240.1L367.2 238.3L370.4 237.3L373.6 237.1L376.8 237.0L380.0 237.2L383.2 235.9L386.4 235.4L389.6 234.9L392.8 236.0L396.0 235.7L399.2 237.3L402.4 238.2L405.6 238.2L408.8 239.4L412.0 241.1L415.2 242.6L418.4 242.7L421.6 242.5L424.8 243.0L428.0 242.5L431.2 242.7L434.4 243.2L437.6 243.5L440.8 243.3L444.0 243.8L447.2 243.6L450.4 243.5L453.6 243.1L456.8 242.9L460.0 242.6L463.2 243.0L466.4 243.1L469.6 243.2L472.8 244.2L476.0 245.4L479.2 245.5L482.4 244.7L485.6 243.8L488.8 243.9L492.0 244.5L495.2 244.0L498.4 244.1L501.6 244.0L504.8 244.4L508.0 244.1L511.2 243.8L514.4 244.2L517.6 244.3L520.8 244.6L524.0 246.2L527.2 245.6L530.4 245.5L533.6 244.4L536.8 245.3L540.0 244.4L543.2 243.7L546.4 242.7L549.6 242.7L552.8 242.1L556.0 241.3L559.2 240.3L562.4 239.4L565.6 238.5L568.8 237.7L572.0 239.8L575.2 239.7L578.4 240.3L581.6 240.9L584.8 242.3L588.0 243.3L591.2 243.8L594.4 245.2L597.6 245.6L600.8 245.2L604.0 244.8L607.2 244.8L610.4 245.1L613.6 246.1L616.8 246.2L620.0 245.6L623.2 244.8L626.4 244.4L629.6 245.5L632.8 244.6L636.0 243.7L639.2 243.1L642.4 242.5L645.6 241.6L648.8 241.0L652.0 240.9L655.2 241.0L658.4 240.8L661.6 240.5L664.8 241.5L668.0 242.0L671.2 242.2L674.4 243.0L677.6 242.4L680.8 244.8L684.0 244.6L687.2 245.2L690.4 244.9L693.6 244.8L696.8 244.7"/>
<path class="s1" d="M60.0 290.0L63.2 289.5L66.4 287.9L69.6 285.4L72.8 282.1L76.0 278.0L79.2 273.4L82.4 268.2L85.6 262.7L88.8 257.1L92.0 251.3L95.2 245.6L98.4 240.1L101.6 234.9L104.8 230.1L108.0 225.9L111.2 222.1L114.4 219.1L117.6 216.6L120.8 214.9L124.0 213.9L127.2 213.6L130.4 213.9L133.6 214.9L136.8 216.5L140.0 218.6L143.2 221.1L146.4 224.1L149.6 227.3L152.8 230.7L156.0 234.2L159.2 237.8L162.4 241.4L165.6 244.8L168.8 248.0L172.0 251.0L175.2 253.7L178.4 256.0L181.6 257.9L184.8 259.4L188.0 260.4L191.2 261.1L194.4 261.3L197.6 261.0L200.8 260.4L204.0 259.4L207.2 258.1L210.4 256.5L213.6 254.7L216.8 252.7L220.0 250.5L223.2 248.3L226.4 246.1L229.6 243.9L232.8 241.7L236.0 239.7L239.2 237.9L242.4 236.2L245.6 234.8L248.8 233.6L252.0 232.7L255.2 232.0L258.4 231.6L261.6 231.5L264.8 231.7L268.0 232.1L271.2 232.7L274.4 233.5L277.6 234.5L280.8 235.7L284.0 236.9L287.2 238.3L290.4 239.6L293.6 241.0L296.8 242.4L300.0 243.7L303.2 245.0L306.4 246.1L309.6 247.2L312.8 248.1L316.0 248.8L319.2 249.4L322.4 249.8L325.6 250.0L328.8 250.1L332.0 250.0L335.2 249.7L338.4 249.3L341.6 248.8L344.8 248.2L348.0 247.5L351.2 246.7L354.4 245.8L357.6 245.0L360.8 244.1L364.0 243.2L367.2 242.4L370.4 241.6L373.6 240.9L376.8 240.3L380.0 239.7L383.2 239.3L386.4 238.9L389.6 238.7L392.8 238.5L396.0 238.5L399.2 238.6L402.4 238.7L405.6 239.0L408.8 239.3L412.0 239.7L415.2 240.1L418.4 240.6L421.6 241.1L424.8 241.7L428.0 242.2L431.2 242.8L434.4 243.3L437.6 243.8L440.8 244.2L444.0 244.6L447.2 245.0L450.4 245.2L453.6 245.5L456.8 245.6L460.0 245.7L463.2 245.7L466.4 245.7L469.6 245.6L472.8 245.4L476.0 245.2L479.2 245.0L482.4 244.7L485.6 244.4L488.8 244.0L492.0 243.7L495.2 243.4L498.4 243.0L501.6 242.7L504.8 242.4L508.0 242.1L511.2 241.9L514.4 241.7L517.6 241.5L520.8 241.4L524.0 241.3L527.2 241.2L530.4 241.2L533.6 241.2L536.8 241.3L540.0 241.4L543.2 241.5L546.4 241.7L549.6 241.9L552.8 242.1L556.0 242.3L559.2 242.5L562.4 242.7L565.6 242.9L568.8 243.1L572.0 243.3L575.2 243.4L578.4 243.6L581.6 243.7L584.8 243.8L588.0 243.9L591.2 244.0L594.4 244.0L597.6 244.0L600.8 244.0L604.0 244.0L607.2 243.9L610.4 243.8L613.6 243.7L616.8 243.6L620.0 243.5L623.2 243.4L626.4 243.2L629.6 243.1L632.8 243.0L636.0 242.8L639.2 242.7L642.4 242.6L645.6 242.5L648.8 242.4L652.0 242.4L655.2 242.3L658.4 242.3L661.6 242.3L664.8 242.3L668.0 242.3L671.2 242.3L674.4 242.3L677.6 242.4L680.8 242.5L684.0 242.5L687.2 242.6L690.4 242.7L693.6 242.8L696.8 242.8"/>
<path class="axis" d="M60 290H700"/>
<text x="60" y="308" class="t2" text-anchor="middle">0</text>
<text x="167" y="308" class="t2" text-anchor="middle">1</text>
<text x="273" y="308" class="t2" text-anchor="middle">2</text>
<text x="380" y="308" class="t2" text-anchor="middle">3</text>
<text x="487" y="308" class="t2" text-anchor="middle">4</text>
<text x="593" y="308" class="t2" text-anchor="middle">5</text>
<text x="700" y="308" class="t2" text-anchor="middle">6</text>
<text x="380.0" y="328" class="t2" text-anchor="middle">time (units of the decay time)</text>
<path class="s1" d="M440 172h22"/>
<text x="468" y="176" class="t2">master equation</text>
<path class="s2" d="M580 172h22"/>
<text x="608" y="176" class="t2">average</text>
</svg>
<figcaption>A driven qubit that also decays (drive five times the decay rate), computed two ways; the vertical axes are the probability of being excited. Top: a single run, reset to the ground state each time a photon is detected (triangles). Bottom: averaging 200 random runs reproduces the smooth damped oscillation of the Lindblad equation.</figcaption>
</figure>

- To [quantum computing](qm-computing.html) this is a gate with an error. The drive swings the qubit from 0 to 1 and back, a half swing is a NOT gate, and the decay sets how many gates fit before the information is lost. With the drive only five times the decay rate, as here, the answer is about one.
- To the [advanced formalism](qm-advanced-formalism.html#open-quantum-systems-and-the-lindblad-equation) it is a density matrix $\rho$ obeying the Lindblad equation, $\dot\rho = -\tfrac{i}{\hbar}[\hat H,\rho] + \Gamma\big(\hat\sigma_-\rho\,\hat\sigma_+ - \tfrac12\{\hat\sigma_+\hat\sigma_-,\rho\}\big)$. No state vector can describe the lower curve, because the state is mixed.
- To [computational methods](qm-computational-methods.html#open-systems-and-lindblad-dynamics) the two panels are two algorithms. A density matrix for $n$ qubits has $4^n$ entries and a state vector $2^n$, so averaging random runs is often the only affordable route.
- To [research frontiers](qm-research-frontiers.html#measurement-induced-phenomena) the single run is the physical object. In many-qubit circuits, frequent monitoring can drive a sharp transition in the entanglement of individual runs that the averaged density matrix does not show at all.

The drive and decay settle to an excited-state probability of $\Omega^2/(\Gamma^2 + 2\Omega^2)$, which is $25/51 \approx 0.49$ here. A strongly driven, decaying qubit ends up close to an even mixture, whatever state it started in.

## The Pages

| Page | What it lets you do | Needs |
|------|-------|------------|
| [The Physics of Qubits](qm-computing.html) | Say what a qubit physically is, how a control pulse becomes a gate, where errors come from and why they can be corrected | Two-level systems, tensor products |
| [Advanced Formalism](qm-advanced-formalism.html) | Handle mixed states, noise channels, path integrals, coherent and squeezed states, the Dirac equation | Operators, harmonic oscillator |
| [Computational Methods](qm-computational-methods.html) | Choose between exact diagonalization, tensor networks and Monte Carlo for a given Hamiltonian | Linear algebra; density matrices for open systems |
| [Research Frontiers](qm-research-frontiers.html) | Follow current work on many-body entanglement, Berry phases, topological matter and foundations | Second half of Advanced Formalism |

## Where to Start

| If you want to... | Start with | Then read |
|-------------------|------------|-----------|
| Understand how quantum computers work | [The Physics of Qubits](qm-computing.html) | [Qubits to Hardware](../../technology/quantumcomputing.html) for circuits, algorithms and machines |
| Describe noise and open systems | [Density matrices](qm-advanced-formalism.html#density-matrices-and-mixed-states) | [Lindblad dynamics](qm-advanced-formalism.html#open-quantum-systems-and-the-lindblad-equation), then [its numerics](qm-computational-methods.html#open-systems-and-lindblad-dynamics) |
| Simulate a many-body Hamiltonian | [Choosing a method](qm-computational-methods.html#choosing-a-method) | [Tensor networks](qm-research-frontiers.html#tensor-networks) |
| Connect to relativistic physics | [Relativistic quantum mechanics](qm-advanced-formalism.html#relativistic-quantum-mechanics) | [Quantum Field Theory](../quantum-field-theory.html) |
| Explore foundations | [Bell's Theorem](bell-inequalities-and-tests.html) | [Open questions](qm-research-frontiers.html#foundations-and-open-questions) |

## Recent Milestones

As of December 2026, three results have changed what these pages can treat as established:

- **Error correction below threshold.** In 2024 Google's Willow processor ran a distance-7 surface-code memory on 101 qubits at about 0.143% logical error per cycle. Each increase of the code distance by two cut the error by a factor of 2.14, so adding qubits made the logical qubit better ([*Nature*, December 2024](https://arxiv.org/abs/2408.13687)). In 2025 a Harvard-led team reported the same factor, 2.14(13), with neutral atoms, in arrays of up to 448 of them, together with fault-tolerant logical operations ([Bluvstein et al.](https://arxiv.org/abs/2506.20661)).
- **Interference of heavier objects.** Sodium clusters of more than 7,000 atoms (above 170,000 Da) showed matter-wave interference in Vienna ([*Nature* 649, 866, 2026](https://arxiv.org/abs/2507.21211)), tightening the limits on theories in which large superpositions collapse by themselves.
- **Security from Bell violations over distance.** Device-independent key distribution, demonstrated in the laboratory in 2022, was extended in 2026 to two atoms linked by up to 100 km of fibre (see [device-independent protocols](bell-inequalities-and-tests.html#device-independent-protocols)).

## See also

- [Quantum Computing](../../quantum-computing/): algorithms and hardware treated as a computing discipline.
- [Quantum Field Theory](../quantum-field-theory.html): second quantization and relativistic wave equations in full.
- [Statistical Mechanics](../statistical-mechanics/): density matrices and partition functions at finite temperature.
- [Condensed Matter Physics](../condensed-matter/): the many-body systems these methods are applied to.
