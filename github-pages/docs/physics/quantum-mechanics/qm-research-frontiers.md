---
layout: docs
title: "Quantum Mechanics: Research Frontiers"
description: "Active research growing out of quantum mechanics: entangled matter, topology, monitored systems, thermalization and the foundations, with what is settled and what is disputed as of December 2026."
permalink: /docs/physics/quantum-mechanics/qm-research-frontiers.html
---

The rules of quantum mechanics have not changed since the 1920s. What has changed is what can be done with many particles at once, and that has opened questions the founders could not ask. This page surveys five of them, separating what is established from what is contested. It assumes Dirac notation, density matrices and some second quantization ([States, Operators & Dynamics](formalism.html), [Advanced Formalism](qm-advanced-formalism.html)).

| Frontier | Core question | Key concepts | Recent landmark |
|----------|---------------|--------------|-----------------|
| [Many-body physics](#many-body-quantum-physics) | How do $10^{23}$ interacting quanta organize themselves, and how can we compute it? | Entanglement area laws, tensor networks, sign problem, quantum simulators | Programmable Rydberg-atom simulators with hundreds of atoms |
| [Geometric & Berry phases](#geometric-and-berry-phases) | What does a state remember about the path it took? | Berry connection and curvature, holonomy | Berry curvature as a routine band-structure diagnostic |
| [Topological matter](#topological-quantum-matter) | Which properties survive every smooth deformation? | Chern and $\mathbb{Z}_2$ invariants, edge states, anyons | Fractional quantum anomalous Hall states at zero magnetic field (2023–2024) |
| [Measurement-induced phenomena](#measurement-induced-phenomena) | What does repeated monitoring do to many-body dynamics? | Quantum trajectories, entanglement transitions | Entanglement transitions observed on trapped-ion and superconducting processors (2022–2023) |
| [Foundations & open questions](#foundations-and-open-questions) | Is the formalism complete, and how does classical behaviour emerge? | Thermalization, measurement problem, collapse models | Interference of 170,000 Da nanoparticles (2026) |

## Many-Body Quantum Physics

The Hilbert space of $N$ spin-1/2 particles has dimension $2^N$; storing a generic state of 300 spins would need more amplitudes than there are atoms in the observable universe. Many-body quantum physics is the study of how physically relevant states occupy a tiny corner of this space, and of methods, classical and quantum, that can follow them there.

### Second quantization

For identical particles the natural arena is **Fock space**, the direct sum of fixed-particle-number sectors,

$$\mathcal{F} = \bigoplus_{n=0}^{\infty} \mathcal{H}^{(n)},$$

built by creation and annihilation operators with $[\hat a_i, \hat a_j^\dagger] = \delta_{ij}$ for bosons and $\{\hat a_i, \hat a_j^\dagger\} = \delta_{ij}$ for fermions. Field operators $\hat\psi(x) = \sum_k \phi_k(x)\,\hat a_k$ express a generic Hamiltonian with a two-body interaction $U$ as

$$\hat{H} = \int dx\; \hat{\psi}^\dagger(x)\left[-\frac{\hbar^2 \nabla^2}{2m} + V(x)\right]\hat{\psi}(x) + \frac{1}{2}\iint dx\, dy\; \hat{\psi}^\dagger(x)\hat{\psi}^\dagger(y)\, U(x-y)\, \hat{\psi}(y)\hat{\psi}(x).$$

The operator algebra builds in the statistics: fermionic anticommutation enforces Pauli exclusion, and bosonic commutation permits macroscopic occupation of one mode, the seed of Bose–Einstein condensation and superfluidity.

### Entanglement and the area law

The modern organizing principle is entanglement. For a region $A$ with reduced density matrix $\rho_A$, the entanglement entropy is $S(\rho_A) = -\text{Tr}\,\rho_A\ln\rho_A$. Ground states of local Hamiltonians with an energy gap obey an **area law**,

$$S(\rho_A) \sim |\partial A|,$$

scaling with the boundary rather than the volume, whereas typical random states, and highly excited eigenstates of chaotic systems, obey a **volume law** $S \sim |A|$, close to the maximal Page value. In one dimension the area law is a theorem for gapped Hamiltonians (Hastings, 2007); in higher dimensions a general proof is still missing. Gapless systems deviate in characteristic ways: one-dimensional critical ground states have $S = \tfrac{c}{3}\ln \ell$ (for a block of length $\ell$ in an infinite chain), with $c$ the central charge of the critical theory, and Fermi liquids carry a logarithmic correction $S \sim |\partial A|\ln|A|$.

The contrast can be checked directly with exact diagonalization. The script below compares the half-chain entropy of the gapped transverse-field Ising ground state with that of a random state on the same ten spins:

```python
import numpy as np

def tfim_hamiltonian(n, g):
    """Open-chain transverse-field Ising model H = -sum Z_i Z_{i+1} - g sum X_i."""
    dim = 2**n
    idx = np.arange(dim)
    bits = (idx[:, None] >> np.arange(n)[::-1]) & 1          # bit j of each basis state
    z = 1 - 2 * bits                                          # Z eigenvalues (+1/-1)
    H = np.diag(-np.sum(z[:, :-1] * z[:, 1:], axis=1)).astype(float)
    for j in range(n):                                        # X_j flips bit j
        H[idx, idx ^ (1 << (n - 1 - j))] -= g
    return H

def entanglement_entropy(psi, n, cut):
    """Von Neumann entropy (nats) of the first `cut` sites."""
    s = np.linalg.svd(psi.reshape(2**cut, 2**(n - cut)), compute_uv=False)
    p = s[s > 1e-12]**2
    return -np.sum(p * np.log(p))

n = 10
ground = np.linalg.eigh(tfim_hamiltonian(n, g=2.0))[1][:, 0]  # gapped paramagnet
rng = np.random.default_rng(0)
rand = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
rand /= np.linalg.norm(rand)

for cut in range(1, n // 2 + 1):
    print(f"cut={cut}:  ground S={entanglement_entropy(ground, n, cut):.3f}"
          f"   random S={entanglement_entropy(rand, n, cut):.3f}")
```

The ground-state entropy saturates at about $0.09$ regardless of the cut, while the random state's grows by roughly $\ln 2$ per site to $\approx 2.98$ at the midpoint, close to Page's prediction $\tfrac{n}{2}\ln 2 - \tfrac{1}{2}$. The same calculation at 14 spins, with the critical point added:

<figure class="fig">
<svg viewBox="0 0 720 320" role="img" aria-label="Entanglement entropy against cut position for a random, a critical and a gapped state of 14 spins">
  <path class="grid" d="M52 264L572 264"/>
  <text class="t2" x="45" y="268" text-anchor="end">0</text>
  <path class="grid" d="M52 218L572 218"/>
  <text class="t2" x="45" y="222" text-anchor="end">1</text>
  <path class="grid" d="M52 172L572 172"/>
  <text class="t2" x="45" y="176" text-anchor="end">2</text>
  <path class="grid" d="M52 126L572 126"/>
  <text class="t2" x="45" y="130" text-anchor="end">3</text>
  <path class="grid" d="M52 80L572 80"/>
  <text class="t2" x="45" y="84" text-anchor="end">4</text>
  <path class="grid" d="M52 34L572 34"/>
  <text class="t2" x="45" y="38" text-anchor="end">5</text>
  <path class="axis" d="M52 264L52 268"/>
  <text class="t2" x="52" y="282" text-anchor="middle">0</text>
  <path class="axis" d="M126.3 264L126.3 268"/>
  <text class="t2" x="126.3" y="282" text-anchor="middle">2</text>
  <path class="axis" d="M200.6 264L200.6 268"/>
  <text class="t2" x="200.6" y="282" text-anchor="middle">4</text>
  <path class="axis" d="M274.9 264L274.9 268"/>
  <text class="t2" x="274.9" y="282" text-anchor="middle">6</text>
  <path class="axis" d="M349.1 264L349.1 268"/>
  <text class="t2" x="349.1" y="282" text-anchor="middle">8</text>
  <path class="axis" d="M423.4 264L423.4 268"/>
  <text class="t2" x="423.4" y="282" text-anchor="middle">10</text>
  <path class="axis" d="M497.7 264L497.7 268"/>
  <text class="t2" x="497.7" y="282" text-anchor="middle">12</text>
  <path class="axis" d="M572 264L572 268"/>
  <text class="t2" x="572" y="282" text-anchor="middle">14</text>
  <path class="axis" d="M52 34V264H572"/>
  <text class="t2" x="312" y="301" text-anchor="middle">spins to the left of the cut (14 in total)</text>
  <text class="t2" x="18" y="22">entropy (nats)</text>
  <path class="edge dash" d="M52 264L89.1 232.1L126.3 200.2L163.4 168.3L200.6 136.5L237.7 104.6L274.9 72.7L312 40.8L349.1 72.7L386.3 104.6L423.4 136.5L460.6 168.3L497.7 200.2L534.9 232.1L572 264"/>
  <path class="s2" d="M52 264L89.1 232.1L126.3 200.2L163.4 168.4L200.6 136.8L237.7 106.1L274.9 78.6L312 63.9L349.1 78.5L386.3 106.1L423.4 136.8L460.6 168.4L497.7 200.2L534.9 232.1L572 264"/>
  <circle class="f2" cx="52" cy="264" r="3.5"/>
  <circle class="f2" cx="89.1" cy="232.1" r="3.5"/>
  <circle class="f2" cx="126.3" cy="200.2" r="3.5"/>
  <circle class="f2" cx="163.4" cy="168.4" r="3.5"/>
  <circle class="f2" cx="200.6" cy="136.8" r="3.5"/>
  <circle class="f2" cx="237.7" cy="106.1" r="3.5"/>
  <circle class="f2" cx="274.9" cy="78.6" r="3.5"/>
  <circle class="f2" cx="312" cy="63.9" r="3.5"/>
  <circle class="f2" cx="349.1" cy="78.5" r="3.5"/>
  <circle class="f2" cx="386.3" cy="106.1" r="3.5"/>
  <circle class="f2" cx="423.4" cy="136.8" r="3.5"/>
  <circle class="f2" cx="460.6" cy="168.4" r="3.5"/>
  <circle class="f2" cx="497.7" cy="200.2" r="3.5"/>
  <circle class="f2" cx="534.9" cy="232.1" r="3.5"/>
  <circle class="f2" cx="572" cy="264" r="3.5"/>
  <path class="s3" d="M52 264L89.1 251.8L126.3 248.7L163.4 247.1L200.6 246.1L237.7 245.5L274.9 245.2L312 245.1L349.1 245.2L386.3 245.5L423.4 246.1L460.6 247.1L497.7 248.7L534.9 251.8L572 264"/>
  <circle class="f3" cx="52" cy="264" r="3.5"/>
  <circle class="f3" cx="89.1" cy="251.8" r="3.5"/>
  <circle class="f3" cx="126.3" cy="248.7" r="3.5"/>
  <circle class="f3" cx="163.4" cy="247.1" r="3.5"/>
  <circle class="f3" cx="200.6" cy="246.1" r="3.5"/>
  <circle class="f3" cx="237.7" cy="245.5" r="3.5"/>
  <circle class="f3" cx="274.9" cy="245.2" r="3.5"/>
  <circle class="f3" cx="312" cy="245.1" r="3.5"/>
  <circle class="f3" cx="349.1" cy="245.2" r="3.5"/>
  <circle class="f3" cx="386.3" cy="245.5" r="3.5"/>
  <circle class="f3" cx="423.4" cy="246.1" r="3.5"/>
  <circle class="f3" cx="460.6" cy="247.1" r="3.5"/>
  <circle class="f3" cx="497.7" cy="248.7" r="3.5"/>
  <circle class="f3" cx="534.9" cy="251.8" r="3.5"/>
  <circle class="f3" cx="572" cy="264" r="3.5"/>
  <path class="s1" d="M52 264L89.1 260.2L126.3 260L163.4 259.9L200.6 259.9L237.7 259.9L274.9 259.9L312 259.9L349.1 259.9L386.3 259.9L423.4 259.9L460.6 259.9L497.7 260L534.9 260.2L572 264"/>
  <circle class="f1" cx="52" cy="264" r="3.5"/>
  <circle class="f1" cx="89.1" cy="260.2" r="3.5"/>
  <circle class="f1" cx="126.3" cy="260" r="3.5"/>
  <circle class="f1" cx="163.4" cy="259.9" r="3.5"/>
  <circle class="f1" cx="200.6" cy="259.9" r="3.5"/>
  <circle class="f1" cx="237.7" cy="259.9" r="3.5"/>
  <circle class="f1" cx="274.9" cy="259.9" r="3.5"/>
  <circle class="f1" cx="312" cy="259.9" r="3.5"/>
  <circle class="f1" cx="349.1" cy="259.9" r="3.5"/>
  <circle class="f1" cx="386.3" cy="259.9" r="3.5"/>
  <circle class="f1" cx="423.4" cy="259.9" r="3.5"/>
  <circle class="f1" cx="460.6" cy="259.9" r="3.5"/>
  <circle class="f1" cx="497.7" cy="260" r="3.5"/>
  <circle class="f1" cx="534.9" cy="260.2" r="3.5"/>
  <circle class="f1" cx="572" cy="264" r="3.5"/>
  <text class="t2" x="326.9" y="45.5">maximum possible</text>
  <text x="438.3" y="139.8">random state: volume law</text>
  <text x="312" y="229" text-anchor="middle">critical, g = 1: logarithm</text>
  <text class="t2" x="580" y="257.9">gapped, g = 2:</text>
  <text class="t2" x="580" y="273.9">area law</text>
</svg>
<figcaption>Entanglement across every cut of a 14-spin open chain, by exact diagonalization. A random state uses nearly all the entanglement available. The ground state of the gapped Ising chain is flat at 0.09 nats however large the blocks: this gap between typical and physical states is what tensor networks exploit.</figcaption>
</figure>

### Tensor networks

The area law explains why **tensor networks** work: they are variational wave functions whose entanglement is bounded by construction. A [matrix product state](qm-computational-methods.html#matrix-product-states) with bond dimension $\chi$ can carry at most $\ln\chi$ of entanglement across a cut, which is ample for a gapped chain. In two dimensions the bond dimension needed by a strip grows exponentially with its width, so different geometries take over: **PEPS** satisfy the 2D area law naturally but are expensive to contract, and **MERA** captures the logarithmic entanglement of critical states. Tensor networks also became the leading classical tool for *simulating quantum processors*, repeatedly narrowing claimed quantum-advantage margins since 2019.

### Quantum Monte Carlo and the sign problem

Where sampling weights are positive, quantum Monte Carlo is numerically exact for thousands of particles. For fermions and frustrated magnets the weights acquire signs, and the statistical error grows exponentially with size and inverse temperature ([details](qm-computational-methods.html#the-sign-problem)). Since a generic cure would solve NP-hard problems, progress comes from sign-free formulations of particular models and from methods that avoid the issue, such as neural-network wave functions, which sample the always-positive $|\psi|^2$. The open question is not whether these methods work but how to know when they have not: a variational energy is an upper bound with no built-in error bar.

### Quantum simulators

Feynman's 1982 proposal, to simulate quantum systems with controllable quantum systems, is now an experimental reality. **Ultracold atoms** in optical lattices realize Hubbard models with single-site imaging (quantum gas microscopes). **Rydberg-atom arrays** in optical tweezers reach hundreds of individually positioned atoms and have been used to prepare quantum spin liquids and to discover quantum many-body scars. **Trapped ions** and **superconducting processors** provide programmable gate-based simulation of dynamics. These platforms are most valuable exactly where classical methods fail: real-time dynamics after quenches, finite-temperature transport, and two-dimensional fermions. Verifying the output when no classical check is available is itself an open problem.

### Strong correlation and emergence

Many of the deepest problems concern **strongly correlated** matter, where no weakly interacting quasiparticle description exists. Examples include the high-temperature cuprate superconductors, whose pairing mechanism is still unsettled after four decades; the "strange metal" phase with resistivity linear in temperature; heavy-fermion quantum criticality; correlated insulators and superconductivity in **magic-angle twisted bilayer graphene** (2018), where a moiré superlattice produces nearly flat bands; and superconducting nickelates, first $\text{La}_3\text{Ni}_2\text{O}_7$ near $80\ \text{K}$ under pressure (2023) and then compressed thin films at ambient pressure, with an onset near $63\ \text{K}$ reported in late 2025. The theme is **emergence**: collective excitations (anyons, spinons, composite fermions) that have no counterpart among the underlying electrons. See [Condensed Matter Physics](../condensed-matter/) for the materials side.

## Geometric and Berry Phases

Transport a quantum system slowly around a closed loop in parameter space. Besides the dynamical phase $-\tfrac{1}{\hbar}\int E\,dt$, the state acquires a **geometric phase** that depends only on the loop, not on the speed. Berry (1984) showed this phase is observable and generic; it now underlies the modern theory of electric polarization, the anomalous Hall effect and topological band theory.

### Berry connection and Berry phase

For a Hamiltonian $\hat H(\mathbf{R})$ with a non-degenerate eigenstate $|n(\mathbf{R})\rangle$, the adiabatic theorem keeps the system in the instantaneous eigenstate. Around a closed loop $C$ it acquires

$$\gamma_n(C) = \oint_C \mathcal{A}_n \cdot d\mathbf{R}, \qquad \mathcal{A}_n(\mathbf{R}) = i\,\langle n(\mathbf{R})|\nabla_{\mathbf{R}}\,n(\mathbf{R})\rangle .$$

The **Berry connection** $\mathcal{A}_n$ behaves as a gauge potential: under $|n\rangle \to e^{i\chi(\mathbf{R})}|n\rangle$ it shifts by $-\nabla_{\mathbf{R}}\chi$, and the loop integral is invariant modulo $2\pi$. The canonical example is a spin-$s$ in a magnetic field whose direction traces a loop: the phase is $\gamma = -m_s\,\Omega(C)$, with $\Omega(C)$ the solid angle subtended by the loop; for spin-1/2 aligned with the field, minus half the solid angle.

### Berry curvature

By Stokes' theorem the phase is the flux of the **Berry curvature**,

$$\boldsymbol{\Omega}_n(\mathbf{R}) = \nabla_{\mathbf{R}} \times \mathcal{A}_n(\mathbf{R}), \qquad \gamma_n(C) = \int_S \boldsymbol{\Omega}_n \cdot d\mathbf{S},$$

a gauge-invariant "magnetic field in parameter space" whose sources (monopoles) sit at degeneracy points. For Bloch electrons the parameters are crystal momenta $\mathbf{k}$, and the curvature adds an **anomalous velocity** to the semiclassical equations,

$$\dot{\mathbf{r}} = \frac{1}{\hbar}\frac{\partial \varepsilon_n(\mathbf{k})}{\partial \mathbf{k}} - \dot{\mathbf{k}} \times \boldsymbol{\Omega}_n(\mathbf{k}),$$

which gives the intrinsic anomalous Hall effect and the valley Hall effect in two-dimensional materials. Integrating the curvature over the *closed* Brillouin zone gives an integer: the step from geometry to topology.

```mermaid
graph LR
    A["Berry connection A(R)"] --> B["Berry curvature<br/>Ω = ∇ × A"]
    B --> C["Loop integral:<br/>Berry phase (geometry)"]
    B --> D["Integral over closed<br/>Brillouin zone: Chern number (topology)"]
    D --> E["Quantized Hall<br/>conductance C e^2/h"]
    D --> F["Protected<br/>edge states"]
```

### The Aharonov–Bohm effect

A charge $q$ encircling a solenoid of flux $\Phi$ acquires a phase

$$\Delta\varphi = \frac{q}{\hbar}\oint \mathbf{A}\cdot d\mathbf{l} = \frac{q\,\Phi}{\hbar}$$

even though the magnetic field vanishes everywhere along its path. Predicted in 1959 and confirmed decisively by Tonomura's electron-holography experiments with shielded toroidal magnets (1986), it shows that in quantum mechanics the potentials, through their gauge-invariant loop integrals, carry physical information that the local fields do not. Its non-Abelian generalization, in which degenerate states are transported by a matrix-valued **holonomy**, is the principle behind holonomic quantum gates and the braiding of non-Abelian anyons.

## Topological Quantum Matter

Landau's paradigm classifies phases by the symmetries they break. The integer quantum Hall effect (von Klitzing, 1980) exposed phases with *identical* symmetries distinguished by a **topological invariant**, an integer that cannot change without closing the bulk energy gap. The 2016 Nobel Prize (Thouless, Haldane, Kosterlitz) recognized the theoretical foundations.

### Topological invariants

For a filled band of a two-dimensional insulator, the **Chern number** is

$$C = \frac{1}{2\pi}\int_{\text{BZ}} \Omega_n^{z}(\mathbf{k})\; d^2k \in \mathbb{Z}.$$

It is an integer because the Bloch states form a fibre bundle over the Brillouin-zone torus, and $C$ counts its twisting. Thouless, Kohmoto, Nightingale and den Nijs (TKNN, 1982) showed that the Hall conductance is $\sigma_{xy} = C\,e^2/h$, which is why it is quantized to parts in $10^{10}$ irrespective of disorder, and why the quantum Hall effect now realizes the ohm in the SI. With time-reversal symmetry the Chern number vanishes, but a $\mathbb{Z}_2$ invariant (Kane and Mele, 2005) distinguishes **topological insulators**, first observed in HgTe quantum wells (2007) and $\text{Bi}_2\text{Se}_3$-family crystals (2008–2009).

Free-fermion topological phases are systematically classified by the **tenfold way** (Altland–Zirnbauer symmetry classes; Schnyder, Ryu, Furusaki, Ludwig and Kitaev, 2008–2009), which predicts which invariant ($0$, $\mathbb{Z}$ or $\mathbb{Z}_2$) is possible in each dimension for each combination of time-reversal, particle–hole and chiral symmetry. Crystalline symmetries extend the table further ("topological quantum chemistry").

### Bulk–boundary correspondence

Where a region with invariant $C$ meets one with $C'$, the gap must close at the interface, and exactly $|C - C'|$ net chiral edge modes appear. These modes cannot backscatter, because there is no counter-propagating state on the same edge to scatter into, so they conduct without dissipation along the boundary of an insulating bulk. In topological insulators the surface hosts a single **helical** Dirac cone with spin locked to momentum, protected as long as time-reversal symmetry is preserved.

<figure class="fig">
<svg viewBox="0 0 720 360" role="img" aria-label="Band structure of a strip for a trivial and a Chern insulator: the second has two modes crossing the gap">
  <path class="grid" d="M52 265.6L352 265.6"/>
  <text class="t2" x="45" y="269.6" text-anchor="end">-4</text>
  <path class="grid" d="M52 167.5L352 167.5"/>
  <text class="t2" x="45" y="171.5" text-anchor="end">0</text>
  <path class="grid" d="M52 69.4L352 69.4"/>
  <text class="t2" x="45" y="73.4" text-anchor="end">4</text>
  <path class="axis" d="M52 295L52 299"/>
  <text class="t2" x="52" y="313" text-anchor="middle">−π</text>
  <path class="axis" d="M202 295L202 299"/>
  <text class="t2" x="202" y="313" text-anchor="middle">0</text>
  <path class="axis" d="M352 295L352 299"/>
  <text class="t2" x="352" y="313" text-anchor="middle">π</text>
  <path class="axis" d="M52 40V295H352"/>
  <text class="t2" x="202" y="332" text-anchor="middle">momentum along the strip</text>
  <text class="th" x="202" y="24" text-anchor="middle">C = 0: ordinary insulator</text>
  <text class="ti" x="22" y="30">E</text>
  <path class="edge" stroke-opacity="0.45" d="M52 289.7L64.5 289L77 287L89.5 283.8L102 279.4L114.5 274.2L127 268.2L139.5 261.8L152 255.5L164.5 249.7L177 244.9L189.5 241.8L202 240.7L214.5 241.8L227 244.9L239.5 249.7L252 255.5L264.5 261.8L277 268.2L289.5 274.2L302 279.4L314.5 283.8L327 287L339.5 289L352 289.7"/>
  <path class="edge" stroke-opacity="0.45" d="M52 288.3L64.5 287.7L77 285.7L89.5 282.5L102 278.2L114.5 272.9L127 267L139.5 260.7L152 254.4L164.5 248.6L177 243.8L189.5 240.7L202 239.6L214.5 240.7L227 243.8L239.5 248.6L252 254.4L264.5 260.7L277 267L289.5 272.9L302 278.2L314.5 282.5L327 285.7L339.5 287.7L352 288.3"/>
  <path class="edge" stroke-opacity="0.45" d="M52 286.2L64.5 285.5L77 283.6L89.5 280.4L102 276.1L114.5 270.9L127 265L139.5 258.7L152 252.5L164.5 246.7L177 242L189.5 238.8L202 237.7L214.5 238.8L227 242L239.5 246.7L252 252.5L264.5 258.7L277 265L289.5 270.9L302 276.1L314.5 280.4L327 283.6L339.5 285.5L352 286.2"/>
  <path class="edge" stroke-opacity="0.45" d="M52 283.3L64.5 282.6L77 280.7L89.5 277.5L102 273.3L114.5 268.2L127 262.3L139.5 256.1L152 249.9L164.5 244.1L177 239.4L189.5 236.3L202 235.2L214.5 236.3L227 239.4L239.5 244.1L252 249.9L264.5 256.1L277 262.3L289.5 268.2L302 273.3L314.5 277.5L327 280.7L339.5 282.6L352 283.3"/>
  <path class="edge" stroke-opacity="0.45" d="M52 279.6L64.5 279L77 277.1L89.5 274L102 269.8L114.5 264.7L127 259L139.5 252.8L152 246.6L164.5 240.9L177 236.2L189.5 233.1L202 232L214.5 233.1L227 236.2L239.5 240.9L252 246.6L264.5 252.8L277 259L289.5 264.7L302 269.8L314.5 274L327 277.1L339.5 279L352 279.6"/>
  <path class="edge" stroke-opacity="0.45" d="M52 275.4L64.5 274.8L77 272.9L89.5 269.8L102 265.7L114.5 260.7L127 255L139.5 248.9L152 242.8L164.5 237.2L177 232.5L189.5 229.3L202 228.2L214.5 229.3L227 232.5L239.5 237.2L252 242.8L264.5 248.9L277 255L289.5 260.7L302 265.7L314.5 269.8L327 272.9L339.5 274.8L352 275.4"/>
  <path class="edge" stroke-opacity="0.45" d="M52 270.7L64.5 270.1L77 268.2L89.5 265.2L102 261.2L114.5 256.3L127 250.7L139.5 244.6L152 238.6L164.5 232.9L177 228.2L189.5 225.1L202 223.9L214.5 225.1L227 228.2L239.5 232.9L252 238.6L264.5 244.6L277 250.7L289.5 256.3L302 261.2L314.5 265.2L327 268.2L339.5 270.1L352 270.7"/>
  <path class="edge" stroke-opacity="0.45" d="M52 265.7L64.5 265.1L77 263.3L89.5 260.3L102 256.4L114.5 251.5L127 246L139.5 240L152 234L164.5 228.3L177 223.6L189.5 220.4L202 219.2L214.5 220.4L227 223.6L239.5 228.3L252 234L264.5 240L277 246L289.5 251.5L302 256.4L314.5 260.3L327 263.3L339.5 265.1L352 265.7"/>
  <path class="edge" stroke-opacity="0.45" d="M52 260.5L64.5 260L77 258.2L89.5 255.3L102 251.4L114.5 246.6L127 241.1L139.5 235.2L152 229.2L164.5 223.5L177 218.7L189.5 215.4L202 214.2L214.5 215.4L227 218.7L239.5 223.5L252 229.2L264.5 235.2L277 241.1L289.5 246.6L302 251.4L314.5 255.3L327 258.2L339.5 260L352 260.5"/>
  <path class="edge" stroke-opacity="0.45" d="M52 255.5L64.5 254.9L77 253.2L89.5 250.4L102 246.5L114.5 241.8L127 236.4L139.5 230.4L152 224.4L164.5 218.6L177 213.7L189.5 210.3L202 209.1L214.5 210.3L227 213.7L239.5 218.6L252 224.4L264.5 230.4L277 236.4L289.5 241.8L302 246.5L314.5 250.4L327 253.2L339.5 254.9L352 255.5"/>
  <path class="edge" stroke-opacity="0.45" d="M52 250.9L64.5 250.3L77 248.6L89.5 245.8L102 242L114.5 237.3L127 231.9L139.5 226L152 219.9L164.5 214L177 208.9L189.5 205.4L202 204.1L214.5 205.4L227 208.9L239.5 214L252 219.9L264.5 226L277 231.9L289.5 237.3L302 242L314.5 245.8L327 248.6L339.5 250.3L352 250.9"/>
  <path class="edge" stroke-opacity="0.45" d="M52 246.8L64.5 246.3L77 244.6L89.5 241.8L102 238.1L114.5 233.4L127 228L139.5 222.1L152 215.9L164.5 209.8L177 204.6L189.5 200.8L202 199.4L214.5 200.8L227 204.6L239.5 209.8L252 215.9L264.5 222.1L277 228L289.5 233.4L302 238.1L314.5 241.8L327 244.6L339.5 246.3L352 246.8"/>
  <path class="edge" stroke-opacity="0.45" d="M52 243.7L64.5 243.2L77 241.5L89.5 238.7L102 235L114.5 230.3L127 224.9L139.5 219L152 212.7L164.5 206.5L177 201L189.5 197L202 195.6L214.5 197L227 201L239.5 206.5L252 212.7L264.5 219L277 224.9L289.5 230.3L302 235L314.5 238.7L327 241.5L339.5 243.2L352 243.7"/>
  <path class="edge" stroke-opacity="0.45" d="M52 241.7L64.5 241.2L77 239.5L89.5 236.8L102 233L114.5 228.4L127 223L139.5 217L152 210.7L164.5 204.4L177 198.7L189.5 194.5L202 192.9L214.5 194.5L227 198.7L239.5 204.4L252 210.7L264.5 217L277 223L289.5 228.4L302 233L314.5 236.8L327 239.5L339.5 241.2L352 241.7"/>
  <path class="edge" stroke-opacity="0.45" d="M52 93.3L64.5 93.8L77 95.5L89.5 98.2L102 102L114.5 106.6L127 112L139.5 118L152 124.3L164.5 130.6L177 136.3L189.5 140.5L202 142.1L214.5 140.5L227 136.3L239.5 130.6L252 124.3L264.5 118L277 112L289.5 106.6L302 102L314.5 98.2L327 95.5L339.5 93.8L352 93.3"/>
  <path class="edge" stroke-opacity="0.45" d="M52 91.3L64.5 91.8L77 93.5L89.5 96.3L102 100L114.5 104.7L127 110.1L139.5 116L152 122.3L164.5 128.5L177 134L189.5 138L202 139.4L214.5 138L227 134L239.5 128.5L252 122.3L264.5 116L277 110.1L289.5 104.7L302 100L314.5 96.3L327 93.5L339.5 91.8L352 91.3"/>
  <path class="edge" stroke-opacity="0.45" d="M52 88.2L64.5 88.7L77 90.4L89.5 93.2L102 96.9L114.5 101.6L127 107L139.5 112.9L152 119.1L164.5 125.2L177 130.4L189.5 134.2L202 135.6L214.5 134.2L227 130.4L239.5 125.2L252 119.1L264.5 112.9L277 107L289.5 101.6L302 96.9L314.5 93.2L327 90.4L339.5 88.7L352 88.2"/>
  <path class="edge" stroke-opacity="0.45" d="M52 84.1L64.5 84.7L77 86.4L89.5 89.2L102 93L114.5 97.7L127 103.1L139.5 109L152 115.1L164.5 121L177 126.1L189.5 129.6L202 130.9L214.5 129.6L227 126.1L239.5 121L252 115.1L264.5 109L277 103.1L289.5 97.7L302 93L314.5 89.2L327 86.4L339.5 84.7L352 84.1"/>
  <path class="edge" stroke-opacity="0.45" d="M52 79.5L64.5 80.1L77 81.8L89.5 84.6L102 88.5L114.5 93.2L127 98.6L139.5 104.6L152 110.6L164.5 116.4L177 121.3L189.5 124.7L202 125.9L214.5 124.7L227 121.3L239.5 116.4L252 110.6L264.5 104.6L277 98.6L289.5 93.2L302 88.5L314.5 84.6L327 81.8L339.5 80.1L352 79.5"/>
  <path class="edge" stroke-opacity="0.45" d="M52 74.5L64.5 75L77 76.8L89.5 79.7L102 83.6L114.5 88.4L127 93.9L139.5 99.8L152 105.8L164.5 111.5L177 116.3L189.5 119.6L202 120.8L214.5 119.6L227 116.3L239.5 111.5L252 105.8L264.5 99.8L277 93.9L289.5 88.4L302 83.6L314.5 79.7L327 76.8L339.5 75L352 74.5"/>
  <path class="edge" stroke-opacity="0.45" d="M52 69.3L64.5 69.9L77 71.7L89.5 74.7L102 78.6L114.5 83.5L127 89L139.5 95L152 101L164.5 106.7L177 111.4L189.5 114.6L202 115.8L214.5 114.6L227 111.4L239.5 106.7L252 101L264.5 95L277 89L289.5 83.5L302 78.6L314.5 74.7L327 71.7L339.5 69.9L352 69.3"/>
  <path class="edge" stroke-opacity="0.45" d="M52 64.3L64.5 64.9L77 66.8L89.5 69.8L102 73.8L114.5 78.7L127 84.3L139.5 90.4L152 96.4L164.5 102.1L177 106.8L189.5 109.9L202 111.1L214.5 109.9L227 106.8L239.5 102.1L252 96.4L264.5 90.4L277 84.3L289.5 78.7L302 73.8L314.5 69.8L327 66.8L339.5 64.9L352 64.3"/>
  <path class="edge" stroke-opacity="0.45" d="M52 59.6L64.5 60.2L77 62.1L89.5 65.2L102 69.3L114.5 74.3L127 80L139.5 86.1L152 92.2L164.5 97.8L177 102.5L189.5 105.7L202 106.8L214.5 105.7L227 102.5L239.5 97.8L252 92.2L264.5 86.1L277 80L289.5 74.3L302 69.3L314.5 65.2L327 62.1L339.5 60.2L352 59.6"/>
  <path class="edge" stroke-opacity="0.45" d="M52 55.4L64.5 56L77 57.9L89.5 61L102 65.2L114.5 70.3L127 76L139.5 82.2L152 88.4L164.5 94.1L177 98.8L189.5 101.9L202 103L214.5 101.9L227 98.8L239.5 94.1L252 88.4L264.5 82.2L277 76L289.5 70.3L302 65.2L314.5 61L327 57.9L339.5 56L352 55.4"/>
  <path class="edge" stroke-opacity="0.45" d="M52 51.7L64.5 52.4L77 54.3L89.5 57.5L102 61.7L114.5 66.8L127 72.7L139.5 78.9L152 85.1L164.5 90.9L177 95.6L189.5 98.7L202 99.8L214.5 98.7L227 95.6L239.5 90.9L252 85.1L264.5 78.9L277 72.7L289.5 66.8L302 61.7L314.5 57.5L327 54.3L339.5 52.4L352 51.7"/>
  <path class="edge" stroke-opacity="0.45" d="M52 48.8L64.5 49.5L77 51.4L89.5 54.6L102 58.9L114.5 64.1L127 70L139.5 76.3L152 82.5L164.5 88.3L177 93L189.5 96.2L202 97.3L214.5 96.2L227 93L239.5 88.3L252 82.5L264.5 76.3L277 70L289.5 64.1L302 58.9L314.5 54.6L327 51.4L339.5 49.5L352 48.8"/>
  <path class="edge" stroke-opacity="0.45" d="M52 46.7L64.5 47.3L77 49.3L89.5 52.5L102 56.8L114.5 62.1L127 68L139.5 74.3L152 80.6L164.5 86.4L177 91.2L189.5 94.3L202 95.4L214.5 94.3L227 91.2L239.5 86.4L252 80.6L264.5 74.3L277 68L289.5 62.1L302 56.8L314.5 52.5L327 49.3L339.5 47.3L352 46.7"/>
  <path class="edge" stroke-opacity="0.45" d="M52 45.3L64.5 46L77 48L89.5 51.2L102 55.6L114.5 60.8L127 66.8L139.5 73.2L152 79.5L164.5 85.3L177 90.1L189.5 93.2L202 94.3L214.5 93.2L227 90.1L239.5 85.3L252 79.5L264.5 73.2L277 66.8L289.5 60.8L302 55.6L314.5 51.2L327 48L339.5 46L352 45.3"/>
  <path class="grid" d="M397 247.2L697 247.2"/>
  <text class="t2" x="390" y="251.2" text-anchor="end">-2</text>
  <path class="grid" d="M397 167.5L697 167.5"/>
  <text class="t2" x="390" y="171.5" text-anchor="end">0</text>
  <path class="grid" d="M397 87.8L697 87.8"/>
  <text class="t2" x="390" y="91.8" text-anchor="end">2</text>
  <path class="axis" d="M397 295L397 299"/>
  <text class="t2" x="397" y="313" text-anchor="middle">−π</text>
  <path class="axis" d="M547 295L547 299"/>
  <text class="t2" x="547" y="313" text-anchor="middle">0</text>
  <path class="axis" d="M697 295L697 299"/>
  <text class="t2" x="697" y="313" text-anchor="middle">π</text>
  <path class="axis" d="M397 40V295H697"/>
  <text class="t2" x="547" y="332" text-anchor="middle">momentum along the strip</text>
  <text class="th" x="547" y="24" text-anchor="middle">|C| = 1: Chern insulator</text>
  <text class="ti" x="367" y="30">E</text>
  <path class="edge" stroke-opacity="0.45" d="M397 286.4L409.5 285.5L422 282.8L434.5 278.4L447 272.4L459.5 264.9L472 256.2L484.5 246.5L497 236.2L509.5 226L522 216.8L534.5 209.9L547 207.3L559.5 209.9L572 216.8L584.5 226L597 236.2L609.5 246.5L622 256.2L634.5 264.9L647 272.4L659.5 278.4L672 282.8L684.5 285.5L697 286.4"/>
  <path class="edge" stroke-opacity="0.45" d="M397 284.6L409.5 283.7L422 281.1L434.5 276.8L447 270.8L459.5 263.5L472 254.9L484.5 245.4L497 235.4L509.5 225.4L522 216.5L534.5 209.8L547 207.3L559.5 209.8L572 216.5L584.5 225.4L597 235.4L609.5 245.4L622 254.9L634.5 263.5L647 270.8L659.5 276.8L672 281.1L684.5 283.7L697 284.6"/>
  <path class="edge" stroke-opacity="0.45" d="M397 281.6L409.5 280.8L422 278.2L434.5 274L447 268.3L459.5 261.2L472 252.9L484.5 243.7L497 234.1L509.5 224.5L522 215.9L534.5 209.7L547 207.3L559.5 209.7L572 215.9L584.5 224.5L597 234.1L609.5 243.7L622 252.9L634.5 261.2L647 268.3L659.5 274L672 278.2L684.5 280.8L697 281.6"/>
  <path class="edge" stroke-opacity="0.45" d="M397 277.5L409.5 276.7L422 274.2L434.5 270.2L447 264.7L459.5 258L472 250.1L484.5 241.4L497 232.2L509.5 223.2L522 215.3L534.5 209.5L547 207.3L559.5 209.5L572 215.3L584.5 223.2L597 232.2L609.5 241.4L622 250.1L634.5 258L647 264.7L659.5 270.2L672 274.2L684.5 276.7L697 277.5"/>
  <path class="edge" stroke-opacity="0.45" d="M397 272.3L409.5 271.5L422 269.2L434.5 265.5L447 260.3L459.5 253.9L472 246.6L484.5 238.4L497 229.9L509.5 221.7L522 214.4L534.5 209.2L547 207.3L559.5 209.2L572 214.4L584.5 221.7L597 229.9L609.5 238.4L622 246.6L634.5 253.9L647 260.3L659.5 265.5L672 269.2L684.5 271.5L697 272.3"/>
  <path class="edge" stroke-opacity="0.45" d="M397 266.2L409.5 265.5L422 263.3L434.5 259.8L447 255.1L459.5 249.2L472 242.4L484.5 235L497 227.3L509.5 219.9L522 213.4L534.5 209L547 207.3L559.5 209L572 213.4L584.5 219.9L597 227.3L609.5 235L622 242.4L634.5 249.2L647 255.1L659.5 259.8L672 263.3L684.5 265.5L697 266.2"/>
  <path class="edge" stroke-opacity="0.45" d="M397 259.2L409.5 258.6L422 256.6L434.5 253.5L447 249.2L459.5 243.9L472 237.7L484.5 231.1L497 224.3L509.5 217.9L522 212.4L534.5 208.7L547 207.3L559.5 208.7L572 212.4L584.5 217.9L597 224.3L609.5 231.1L622 237.7L634.5 243.9L647 249.2L659.5 253.5L672 256.6L684.5 258.6L697 259.2"/>
  <path class="edge" stroke-opacity="0.45" d="M397 251.6L409.5 251L422 249.3L434.5 246.5L447 242.7L459.5 238L472 232.7L484.5 226.9L497 221.1L509.5 215.8L522 211.3L534.5 208.4L547 207.3L559.5 208.4L572 211.3L584.5 215.8L597 221.1L609.5 226.9L622 232.7L634.5 238L647 242.7L659.5 246.5L672 249.3L684.5 251L697 251.6"/>
  <path class="edge" stroke-opacity="0.45" d="M397 243.5L409.5 243L422 241.5L434.5 239.1L447 235.9L459.5 231.9L472 227.4L484.5 222.6L497 217.9L509.5 213.7L522 210.3L534.5 208.1L547 207.3L559.5 208.1L572 210.3L584.5 213.7L597 217.9L609.5 222.6L622 227.4L634.5 231.9L647 235.9L659.5 239.1L672 241.5L684.5 243L697 243.5"/>
  <path class="edge" stroke-opacity="0.45" d="M397 235.1L409.5 234.7L422 233.5L434.5 231.6L447 228.9L459.5 225.7L472 222.1L484.5 218.3L497 214.7L509.5 211.7L522 209.3L534.5 207.9L547 207.3L559.5 207.9L572 209.3L584.5 211.7L597 214.7L609.5 218.3L622 222.1L634.5 225.7L647 228.9L659.5 231.6L672 233.5L684.5 234.7L697 235.1"/>
  <path class="edge" stroke-opacity="0.45" d="M397 226.9L409.5 226.6L422 225.7L434.5 224.2L447 222.2L459.5 219.8L472 217.1L484.5 214.3L497 211.9L509.5 209.9L522 208.5L534.5 207.6L547 207.3L559.5 207.6L572 208.5L584.5 209.9L597 211.9L609.5 214.3L622 217.1L634.5 219.8L647 222.2L659.5 224.2L672 225.7L684.5 226.6L697 226.9"/>
  <path class="edge" stroke-opacity="0.45" d="M397 219.4L409.5 219.2L422 218.6L434.5 217.6L447 216.2L459.5 214.6L472 212.7L484.5 210.9L497 209.5L509.5 208.5L522 207.9L534.5 207.5L547 207.3L559.5 207.5L572 207.9L584.5 208.5L597 209.5L609.5 210.9L622 212.7L634.5 214.6L647 216.2L659.5 217.6L672 218.6L684.5 219.2L697 219.4"/>
  <path class="edge" stroke-opacity="0.45" d="M397 213.1L409.5 213L422 212.7L434.5 212.1L447 211.4L459.5 210.5L472 209.4L484.5 208.4L497 207.9L509.5 207.7L522 207.5L534.5 207.4L547 207.3L559.5 207.4L572 207.5L584.5 207.7L597 207.9L609.5 208.4L622 209.4L634.5 210.5L647 211.4L659.5 212.1L672 212.7L684.5 213L697 213.1"/>
  <path class="edge" stroke-opacity="0.45" d="M397 121.9L409.5 122L422 122.3L434.5 122.9L447 123.6L459.5 124.5L472 125.6L484.5 126.6L497 127.1L509.5 127.3L522 127.5L534.5 127.6L547 127.7L559.5 127.6L572 127.5L584.5 127.3L597 127.1L609.5 126.6L622 125.6L634.5 124.5L647 123.6L659.5 122.9L672 122.3L684.5 122L697 121.9"/>
  <path class="edge" stroke-opacity="0.45" d="M397 115.6L409.5 115.8L422 116.4L434.5 117.4L447 118.8L459.5 120.4L472 122.3L484.5 124.1L497 125.5L509.5 126.5L522 127.1L534.5 127.5L547 127.7L559.5 127.5L572 127.1L584.5 126.5L597 125.5L609.5 124.1L622 122.3L634.5 120.4L647 118.8L659.5 117.4L672 116.4L684.5 115.8L697 115.6"/>
  <path class="edge" stroke-opacity="0.45" d="M397 108.1L409.5 108.4L422 109.3L434.5 110.8L447 112.8L459.5 115.2L472 117.9L484.5 120.7L497 123.1L509.5 125.1L522 126.5L534.5 127.4L547 127.7L559.5 127.4L572 126.5L584.5 125.1L597 123.1L609.5 120.7L622 117.9L634.5 115.2L647 112.8L659.5 110.8L672 109.3L684.5 108.4L697 108.1"/>
  <path class="edge" stroke-opacity="0.45" d="M397 99.9L409.5 100.3L422 101.5L434.5 103.4L447 106.1L459.5 109.3L472 112.9L484.5 116.7L497 120.3L509.5 123.3L522 125.7L534.5 127.1L547 127.7L559.5 127.1L572 125.7L584.5 123.3L597 120.3L609.5 116.7L622 112.9L634.5 109.3L647 106.1L659.5 103.4L672 101.5L684.5 100.3L697 99.9"/>
  <path class="edge" stroke-opacity="0.45" d="M397 91.5L409.5 92L422 93.5L434.5 95.9L447 99.1L459.5 103.1L472 107.6L484.5 112.4L497 117.1L509.5 121.3L522 124.7L534.5 126.9L547 127.7L559.5 126.9L572 124.7L584.5 121.3L597 117.1L609.5 112.4L622 107.6L634.5 103.1L647 99.1L659.5 95.9L672 93.5L684.5 92L697 91.5"/>
  <path class="edge" stroke-opacity="0.45" d="M397 83.4L409.5 84L422 85.7L434.5 88.5L447 92.3L459.5 97L472 102.3L484.5 108.1L497 113.9L509.5 119.2L522 123.7L534.5 126.6L547 127.7L559.5 126.6L572 123.7L584.5 119.2L597 113.9L609.5 108.1L622 102.3L634.5 97L647 92.3L659.5 88.5L672 85.7L684.5 84L697 83.4"/>
  <path class="edge" stroke-opacity="0.45" d="M397 75.8L409.5 76.4L422 78.4L434.5 81.5L447 85.8L459.5 91.1L472 97.3L484.5 103.9L497 110.7L509.5 117.1L522 122.6L534.5 126.3L547 127.7L559.5 126.3L572 122.6L584.5 117.1L597 110.7L609.5 103.9L622 97.3L634.5 91.1L647 85.8L659.5 81.5L672 78.4L684.5 76.4L697 75.8"/>
  <path class="edge" stroke-opacity="0.45" d="M397 68.8L409.5 69.5L422 71.7L434.5 75.2L447 79.9L459.5 85.8L472 92.6L484.5 100L497 107.7L509.5 115.1L522 121.6L534.5 126L547 127.7L559.5 126L572 121.6L584.5 115.1L597 107.7L609.5 100L622 92.6L634.5 85.8L647 79.9L659.5 75.2L672 71.7L684.5 69.5L697 68.8"/>
  <path class="edge" stroke-opacity="0.45" d="M397 62.7L409.5 63.5L422 65.8L434.5 69.5L447 74.7L459.5 81.1L472 88.4L484.5 96.6L497 105.1L509.5 113.3L522 120.6L534.5 125.8L547 127.7L559.5 125.8L572 120.6L584.5 113.3L597 105.1L609.5 96.6L622 88.4L634.5 81.1L647 74.7L659.5 69.5L672 65.8L684.5 63.5L697 62.7"/>
  <path class="edge" stroke-opacity="0.45" d="M397 57.5L409.5 58.3L422 60.8L434.5 64.8L447 70.3L459.5 77L472 84.9L484.5 93.6L497 102.8L509.5 111.8L522 119.7L534.5 125.5L547 127.7L559.5 125.5L572 119.7L584.5 111.8L597 102.8L609.5 93.6L622 84.9L634.5 77L647 70.3L659.5 64.8L672 60.8L684.5 58.3L697 57.5"/>
  <path class="edge" stroke-opacity="0.45" d="M397 53.4L409.5 54.2L422 56.8L434.5 61L447 66.7L459.5 73.8L472 82.1L484.5 91.3L497 100.9L509.5 110.5L522 119.1L534.5 125.3L547 127.7L559.5 125.3L572 119.1L584.5 110.5L597 100.9L609.5 91.3L622 82.1L634.5 73.8L647 66.7L659.5 61L672 56.8L684.5 54.2L697 53.4"/>
  <path class="edge" stroke-opacity="0.45" d="M397 50.4L409.5 51.3L422 53.9L434.5 58.2L447 64.2L459.5 71.5L472 80.1L484.5 89.6L497 99.6L509.5 109.6L522 118.5L534.5 125.2L547 127.7L559.5 125.2L572 118.5L584.5 109.6L597 99.6L609.5 89.6L622 80.1L634.5 71.5L647 64.2L659.5 58.2L672 53.9L684.5 51.3L697 50.4"/>
  <path class="edge" stroke-opacity="0.45" d="M397 48.6L409.5 49.5L422 52.2L434.5 56.6L447 62.6L459.5 70.1L472 78.8L484.5 88.5L497 98.8L509.5 109L522 118.2L534.5 125.1L547 127.7L559.5 125.1L572 118.2L584.5 109L597 98.8L609.5 88.5L622 78.8L634.5 70.1L647 62.6L659.5 56.6L672 52.2L684.5 49.5L697 48.6"/>
  <path class="s1" d="M484.5 129L490.8 130.7L497 133L503.2 135.9L509.5 139.3L515.8 143.2L522 147.6L528.2 152.3L534.5 157.2L540.8 162.3L547 167.5L553.2 172.7L559.5 177.8L565.8 182.7L572 187.4L578.2 191.8L584.5 195.7L590.8 199.1L597 202L603.2 204.3L609.5 206"/>
  <path class="s2" d="M484.5 206L490.8 204.3L497 202L503.2 199.1L509.5 195.7L515.8 191.8L522 187.4L528.2 182.7L534.5 177.8L540.8 172.7L547 167.5L553.2 162.3L559.5 157.2L565.8 152.3L572 147.6L578.2 143.2L584.5 139.3L590.8 135.9L597 133L603.2 130.7L609.5 129"/>
  <path class="edge" stroke-opacity="0.45" d="M397 208.9L403.2 208.8L409.5 208.8L415.8 208.8L422 208.7L428.2 208.7L434.5 208.6L440.8 208.5L447 208.4L453.2 208.2L459.5 208.1L465.8 207.9L472 207.6L478.2 207"/>
  <path class="edge" stroke-opacity="0.45" d="M615.8 207L622 207.6L628.2 207.9L634.5 208.1L640.8 208.2L647 208.4L653.2 208.5L659.5 208.6L665.8 208.7L672 208.7L678.2 208.8L684.5 208.8L690.8 208.8L697 208.9"/>
  <path class="edge" stroke-opacity="0.45" d="M397 126.1L403.2 126.2L409.5 126.2L415.8 126.2L422 126.3L428.2 126.3L434.5 126.4L440.8 126.5L447 126.6L453.2 126.8L459.5 126.9L465.8 127.1L472 127.4L478.2 128"/>
  <path class="edge" stroke-opacity="0.45" d="M615.8 128L622 127.4L628.2 127.1L634.5 126.9L640.8 126.8L647 126.6L653.2 126.5L659.5 126.4L665.8 126.3L672 126.3L678.2 126.2L684.5 126.2L690.8 126.2L697 126.1"/>
</svg>
<figcaption>Computed energy bands of a strip 14 sites wide in a two-band lattice model, on the two sides of a topological transition. The bulk is gapped in both. When the Chern number is nonzero, two modes cross the gap: one bound to each edge (blue and orange), moving in opposite directions. No perturbation smaller than the gap can remove them, because an integer would have to change.</figcaption>
</figure>

### The topological zoo

| System | Invariant | Protected feature | Status (2026) |
|--------|-----------|-------------------|---------------|
| Integer quantum Hall | Chern number $C \in \mathbb{Z}$ | Chiral edge channels; $\sigma_{xy} = Ce^2/h$ | Metrological standard |
| Quantum anomalous Hall | Chern number, zero field | Chiral edges without a magnet | Observed in magnetic topological insulators (2013) and moiré materials |
| Topological insulator | $\mathbb{Z}_2$ | Helical surface Dirac cone | Many materials confirmed by ARPES |
| Fractional quantum Hall | Topological order | Anyons with fractional charge ($e/3$ at $\nu = 1/3$) and statistics | Fractional charge (1997) and anyonic braiding phases (2020) measured |
| Fractional quantum anomalous Hall | Topological order, zero field | Fractional Chern insulator without a magnetic field | Observed in twisted bilayer $\text{MoTe}_2$ (2023) and rhombohedral multilayer graphene (2024) |
| Topological superconductor | $\mathbb{Z}$ or $\mathbb{Z}_2$ | Majorana zero modes at ends and vortices | Contested; no unambiguous demonstration |

**Anyons and topological quantum computing.** In two dimensions exchange statistics need not be bosonic or fermionic. **Non-Abelian anyons** (Majorana zero modes, or the excitations expected in the $\nu = 5/2$ state) have a degenerate ground space in which braiding acts as a unitary matrix, so quantum information stored non-locally is protected from local noise. Experiments on quantum processors have *prepared* non-Abelian topological order and braided its defects (superconducting and trapped-ion devices, 2023–2024), but in these the protection is engineered rather than intrinsic to a material. The materials route remains unsettled: a 2018 report of quantized Majorana conductance was retracted in 2021, and Microsoft's 2025 interferometric parity measurements in InAs–Al nanowires, announced with the "Majorana 1" chip, were published with an editorial note that they are not evidence for Majorana zero modes. A 2026 follow-up ("Majorana 2", a preprint) reported parity lifetimes of about 20 seconds, but showed only one of the two kinds of measurement a qubit requires. The community has not accepted either as proof of a topological qubit.

## Measurement-Induced Phenomena

Textbook measurement is a single projective event. Modern experiments monitor quantum systems continuously and in real time, and measurement has become a dynamical ingredient whose competition with unitary evolution produces new phenomena.

### Continuous monitoring and quantum trajectories

Under weak continuous measurement a system's state does not jump but diffuses along a **quantum trajectory** conditioned on the measurement record. Averaging over all records recovers the **Lindblad master equation**,

$$\frac{d\hat{\rho}}{dt} = -\frac{i}{\hbar}[\hat H, \hat\rho] + \sum_k \gamma_k\left(\hat L_k \hat\rho\, \hat L_k^\dagger - \tfrac{1}{2}\{\hat L_k^\dagger \hat L_k, \hat\rho\}\right),$$

but individual trajectories retain more information: each is a pure state conditioned on what was observed. In circuit QED experiments it is now routine to track single trajectories, stabilize states by feedback, and catch and reverse a quantum jump mid-flight (Minev et al., 2019). The Lindblad equation itself is derived on [Advanced Formalism](qm-advanced-formalism.html#open-quantum-systems-and-the-lindblad-equation).

### Measurement-induced entanglement transitions

Consider many qubits evolving under random local unitaries interleaved with single-qubit measurements at rate $p$. Unitaries generate entanglement; measurements destroy it.

<figure class="fig">
<svg viewBox="0 0 720 320" role="img" aria-label="Brickwork circuit with random measurements">
  <path class="edge" d="M70 285L70 40"/>
  <path class="edge" d="M114 285L114 40"/>
  <path class="edge" d="M158 285L158 40"/>
  <path class="edge" d="M202 285L202 40"/>
  <path class="edge" d="M246 285L246 40"/>
  <path class="edge" d="M290 285L290 40"/>
  <path class="edge" d="M334 285L334 40"/>
  <path class="edge" d="M378 285L378 40"/>
  <rect class="w1" x="60" y="252" width="64" height="20" rx="4"/>
  <rect class="w1" x="148" y="252" width="64" height="20" rx="4"/>
  <rect class="w1" x="236" y="252" width="64" height="20" rx="4"/>
  <rect class="w1" x="324" y="252" width="64" height="20" rx="4"/>
  <circle class="f2" cx="70" cy="242" r="6"/>
  <circle class="f2" cx="246" cy="242" r="6"/>
  <circle class="f2" cx="378" cy="242" r="6"/>
  <rect class="w1" x="104" y="212" width="64" height="20" rx="4"/>
  <rect class="w1" x="192" y="212" width="64" height="20" rx="4"/>
  <rect class="w1" x="280" y="212" width="64" height="20" rx="4"/>
  <circle class="f2" cx="114" cy="202" r="6"/>
  <rect class="w1" x="60" y="172" width="64" height="20" rx="4"/>
  <rect class="w1" x="148" y="172" width="64" height="20" rx="4"/>
  <rect class="w1" x="236" y="172" width="64" height="20" rx="4"/>
  <rect class="w1" x="324" y="172" width="64" height="20" rx="4"/>
  <circle class="f2" cx="246" cy="162" r="6"/>
  <rect class="w1" x="104" y="132" width="64" height="20" rx="4"/>
  <rect class="w1" x="192" y="132" width="64" height="20" rx="4"/>
  <rect class="w1" x="280" y="132" width="64" height="20" rx="4"/>
  <circle class="f2" cx="246" cy="122" r="6"/>
  <circle class="f2" cx="378" cy="122" r="6"/>
  <rect class="w1" x="60" y="92" width="64" height="20" rx="4"/>
  <rect class="w1" x="148" y="92" width="64" height="20" rx="4"/>
  <rect class="w1" x="236" y="92" width="64" height="20" rx="4"/>
  <rect class="w1" x="324" y="92" width="64" height="20" rx="4"/>
  <rect class="w1" x="104" y="52" width="64" height="20" rx="4"/>
  <rect class="w1" x="192" y="52" width="64" height="20" rx="4"/>
  <rect class="w1" x="280" y="52" width="64" height="20" rx="4"/>
  <circle class="f2" cx="378" cy="42" r="6"/>
  <path class="edge" d="M38 280L38 50.6"/>
  <path class="head" d="M38 45L41.3 52.3L34.7 52.3Z"/>
  <text class="t2" x="30" y="165" text-anchor="middle" transform="rotate(-90 30 165)">time</text>
  <text class="t2" x="224" y="307" text-anchor="middle">qubits</text>
  <rect class="w1" x="440" y="52" width="36" height="18" rx="4"/>
  <text x="488" y="66">random two-qubit gate</text>
  <circle class="f2" cx="458" cy="96" r="6"/>
  <text x="488" y="101">measurement, probability p</text>
  <text class="th" x="440" y="150">p below critical</text>
  <text class="t2" x="440" y="170">volume law: S(A) grows with |A|</text>
  <text class="th" x="440" y="205">p above critical</text>
  <text class="t2" x="440" y="225">area law: S(A) stays bounded</text>
</svg>
<figcaption>A monitored circuit. Gates spread entanglement and measurements cut it. The competition has a sharp transition at a critical measurement rate, visible only in the state conditioned on the outcomes.</figcaption>
</figure>

As $p$ crosses a critical value $p_c$ the steady state changes from a **volume-law** phase, in which entanglement grows with subsystem size and information is scrambled and hidden from the measurements, to an **area-law** phase, in which frequent measurement keeps entanglement bounded (Li, Chen and Fisher; Skinner, Ruhman and Nahum, 2018–2019). The volume-law phase can be understood as a dynamically generated quantum error-correcting code that protects information from the measurements.

The transition is invisible in the trajectory-averaged density matrix, which simply heats to infinite temperature; it appears only in quantities nonlinear in the conditional state, such as entanglement entropy. Observing it therefore requires either repeating identical measurement records, which is exponentially costly (the **post-selection problem**), or using classical post-processing or reference qubits as decoders. Observations have been made on trapped ions (2022), on up to 70 qubits of a superconducting processor (Google Quantum AI, 2023), and since 2024 with cross-entropy and tree-circuit methods that avoid post-selection. Current work links these transitions to quantum error correction, to the classical simulability of noisy circuits, and to measurement-based state preparation of long-range entangled states.

### Decoherence

The unmonitored version of measurement is **decoherence**: the environment does the measuring and nobody keeps the record. It explains why superpositions of macroscopic objects are not seen, without a collapse postulate. It does not explain why one particular outcome occurs, which is the measurement problem below. See [States, Operators & Dynamics](formalism.html#decoherence) for the mechanism.

## Foundations and Open Questions

### Thermalization and its failure

An isolated quantum system evolves unitarily and never forgets its initial state, yet local observables typically relax to thermal values. The **eigenstate thermalization hypothesis** (ETH; Deutsch 1991, Srednicki 1994) explains this through the structure of matrix elements of local operators $\hat O$ in the energy eigenbasis,

$$\langle E_m|\hat O|E_n\rangle = O(\bar E)\,\delta_{mn} + e^{-S(\bar E)/2} f_O(\bar E, \omega)\,R_{mn},$$

where $\bar E = (E_m + E_n)/2$, $\omega = E_m - E_n$, $S$ is the thermodynamic entropy, $O(\bar E)$ and $f_O$ are smooth functions, and $R_{mn}$ are erratic numbers of order one. Each eigenstate is already thermal for local measurements, and off-diagonal elements are exponentially small, so the long-time state is indistinguishable locally from the microcanonical ensemble.

```mermaid
graph TD
    Q["Isolated many-body system<br/>after a quench"] --> I{"Extensive set of<br/>local conserved quantities?"}
    I -- "yes" --> INT["Integrable or many-body localized:<br/>relaxes to a generalized Gibbs ensemble"]
    I -- "no" --> ETH{"All eigenstates obey ETH?"}
    ETH -- "yes" --> TH["Thermalizes"]
    ETH -- "no: special subspace" --> SC["Weak ergodicity breaking:<br/>scars, Hilbert-space fragmentation"]
    TH -. "periodic drive" .-> FL["Heats to infinite temperature,<br/>unless prethermal or time-crystalline"]
```

The frontier is the systems that avoid thermalization:

- **Integrable systems** relax to a **generalized Gibbs ensemble** that remembers every conserved quantity (demonstrated with ultracold atoms in the "quantum Newton's cradle", 2006).
- **Many-body localization (MBL)**: strong disorder was predicted to produce an emergent set of local integrals of motion and a stable non-thermal phase. Numerical evidence since 2019 and the theory of **avalanches** (rare thermal regions that destabilize their surroundings) suggest MBL may not survive as a true phase in the thermodynamic limit, at least in dimensions above one, though very slow, "prethermal" localization is well established experimentally.
- **Quantum many-body scars**: a vanishing fraction of non-thermal eigenstates embedded in a chaotic spectrum, producing persistent revivals from special initial states. They were discovered in a 51-atom Rydberg array (2017) and explained through the PXP model.
- **Hilbert-space fragmentation**: kinetic constraints split the space into exponentially many disconnected sectors, so memory of the initial state persists without disorder.
- **Discrete time crystals**: periodically driven systems that respond at a multiple of the drive period, stable against perturbations when heating is suppressed; observed in trapped ions and NV centres (2017) and on a superconducting processor (2021–2022).

### Quantum thermodynamics

Quantum thermodynamics asks what work, heat and entropy mean for small, coherent systems far from equilibrium. Work is not an observable; it is defined through two energy measurements, and with that definition the **Jarzynski equality** and **Crooks relation** hold exactly:

$$\left\langle e^{-\beta W}\right\rangle = e^{-\beta\,\Delta F}.$$

Open questions include how coherence and entanglement act as thermodynamic resources (resource theories of athermality), how the second law applies to systems strongly coupled to their baths, and the thermodynamic cost of measurement, feedback and erasure (Landauer's bound $k_B T\ln 2$ per erased bit, verified experimentally in 2012). Single-ion and superconducting-circuit heat engines have been built.

### The measurement problem and interpretations

Unitary evolution of a system plus apparatus produces an entangled superposition of apparatus readings, while experiments record one outcome. Decoherence explains why the branches do not interfere, but not why one is realized. The main responses differ in what they add to or remove from the theory:

| Interpretation | What it changes | Empirically distinct? |
|----------------|-----------------|-----------------------|
| Copenhagen / textbook | Collapse is a primitive rule applied at measurement | No |
| Many-worlds (Everett) | No collapse; all branches are real | No |
| Pilot-wave (de Broglie–Bohm) | Adds definite particle positions guided nonlocally by the wave function | No (in the non-relativistic domain) |
| Objective collapse (GRW, CSL, Diósi–Penrose) | Adds spontaneous, stochastic localization to the dynamics | **Yes**: predicts heating, extra noise and loss of interference for large masses |
| QBism, relational QM | The quantum state is relative to an agent or a physical system | No |

Collapse models are under active experimental pressure. Searches for the spontaneous X-ray emission they predict, carried out deep underground at Gran Sasso, ruled out the parameter-free Diósi–Penrose model (2020) and constrain CSL; matter-wave interferometry, levitated nanoparticles and cantilever noise bound it from other directions. In January 2026 a Vienna group reported interference of sodium clusters of more than 7,000 atoms and 170,000 Da, the most macroscopic superposition measured so far ([Pedalino et al., *Nature* 649, 866](https://arxiv.org/abs/2507.21211)). Extended Wigner's-friend arguments (Frauchiger–Renner 2018; the "local friendliness" no-go tested on photons in 2020) sharpen which assumptions about observers and outcomes can hold together.

### Is gravity quantum?

No experiment has shown that gravity must be quantized, and as of December 2026 none has completed the test described here. A proposed test (Bose et al.; Marletto and Vedral, 2017) places two masses each in a spatial superposition and lets them interact only gravitationally; if they become **entangled**, the mediating field cannot be purely classical. The required masses (around $10^{-14}\ \text{kg}$) held in superposition over micrometres are far beyond current coherence capabilities, but progress in ground-state cooling of levitated particles and in measuring gravity between milligram-scale masses has made this an active experimental programme. See [Toward Quantum Gravity](../relativity/quantum-gravity.html) for the theory side.

### Quantum biology

Whether biological systems exploit quantum coherence in warm, wet environments is debated:

- **Photosynthetic energy transfer**: long-lived oscillations seen in 2D spectroscopy of light-harvesting complexes (2007) were first read as electronic coherence aiding transport. Later work (for example Duan et al., 2017) found that electronic coherence decays within tens of femtoseconds and that the long-lived signals are mostly vibrational, so a functional role is now considered unlikely.
- **Avian magnetoreception**: the **radical-pair mechanism**, in which the spin state of a photo-generated electron pair in a cryptochrome protein depends on the orientation of the Earth's field, is the leading model; cryptochrome 4 from European robins shows the predicted magnetic sensitivity in vitro (2021).
- **Enzyme catalysis**: hydrogen tunnelling in enzymes is established through kinetic isotope effects; its evolutionary significance is debated.

## Further reading

**Reviews**

- J. Eisert, M. Cramer and M. B. Plenio, "Area laws for the entanglement entropy," [arXiv:0808.3773](https://arxiv.org/abs/0808.3773).
- R. Orús, "A practical introduction to tensor networks," [arXiv:1306.2164](https://arxiv.org/abs/1306.2164).
- M. Z. Hasan and C. L. Kane, "Colloquium: Topological insulators," [arXiv:1002.3895](https://arxiv.org/abs/1002.3895).
- M. P. A. Fisher, V. Khemani, A. Nahum and S. Vijay, "Random quantum circuits," [arXiv:2207.14280](https://arxiv.org/abs/2207.14280).
- L. D'Alessio, Y. Kafri, A. Polkovnikov and M. Rigol, "From quantum chaos and eigenstate thermalization to statistical mechanics and thermodynamics," [arXiv:1509.06411](https://arxiv.org/abs/1509.06411).
- D. A. Abanin, E. Altman, I. Bloch and M. Serbyn, "Many-body localization, thermalization, and entanglement," [arXiv:1804.11065](https://arxiv.org/abs/1804.11065).
- J. Goold et al., "The role of quantum information in thermodynamics," [arXiv:1505.07835](https://arxiv.org/abs/1505.07835).

**Original papers and books**

- M. V. Berry, "Quantal phase factors accompanying adiabatic changes," *Proc. R. Soc. Lond. A* 392, 45 (1984).
- J. J. Sakurai and J. Napolitano, *Modern Quantum Mechanics*; A. Peres, *Quantum Theory: Concepts and Methods*.

## See also

- [Computational Methods](qm-computational-methods.html): exact diagonalization, DMRG, quantum Monte Carlo and time propagation in detail.
- [Condensed Matter Physics](../condensed-matter/): where topological matter and strong correlation meet experiment.
- [Quantum Field Theory](../quantum-field-theory.html): second quantization and the renormalization group developed in full.
- [Bell's Theorem](bell-inequalities-and-tests.html): the experiments behind the foundations debate.
- [Black Holes](../relativity/black-holes.html): entanglement entropy and Page curves in the information problem.
