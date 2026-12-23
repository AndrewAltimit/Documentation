---
layout: docs
title: "Quantum Mechanics: Computational Methods"
description: "How to solve quantum problems numerically: exact diagonalization, tensor networks, quantum Monte Carlo and time propagation, with short working programs and advice on which to choose."
permalink: /docs/physics/quantum-mechanics/qm-computational-methods.html
---

Most quantum problems of practical interest have no closed-form solution, and the obvious numerical approach, writing the state as a vector, runs out of memory at about 40 spins. This page explains the ways round that wall, what each one assumes, and how it fails. The programs are short, complete and tested. It assumes [States, Operators & Dynamics](formalism.html) and, for open systems, the density-matrix material on [Advanced Formalism](qm-advanced-formalism.html). Methods for molecules and solids (Hartree–Fock, DFT, coupled cluster) are under [Computational Physics](../computational-physics/electronic-structure-beyond-dft.html).

Code examples use Python with NumPy/SciPy and, where noted, QuTiP 5.4 and TeNPy 1.1. Units are $\hbar = m = 1$ unless stated otherwise.

## The Exponential Wall

The Hilbert space of $N$ subsystems, each of local dimension $d$, has dimension

$$
\dim \mathcal{H} = d^N .
$$

A generic state therefore needs $d^N$ complex amplitudes. For spin-1/2 ($d = 2$) stored in double-precision complex numbers (16 bytes each):

| Spins $N$ | Amplitudes | Memory for one state vector |
|---|---|---|
| 20 | $\approx 10^6$ | 16 MiB |
| 30 | $\approx 10^9$ | 16 GiB |
| 40 | $\approx 10^{12}$ | 16 TiB |
| 50 | $\approx 10^{15}$ | 16 PiB |

Every method below is a strategy for dealing with this growth:

- **Exact diagonalization** meets it head-on, using sparsity and symmetry to reach as large an $N$ as memory allows.
- **Tensor networks** exploit the fact that ground states of local Hamiltonians have limited entanglement, so they can be described by polynomially many parameters.
- **Quantum Monte Carlo** never stores the state; it samples it.
- **Variational and neural-network ansätze** restrict to a parameterized family and optimize within it.
- **Time propagation** applies $e^{-i\hat H t}$ to a vector without ever forming the exponential.

Which is appropriate depends on dimensionality, entanglement, whether the problem has a sign problem, and whether statics or dynamics are wanted. The [table at the end](#choosing-a-method) compares them side by side.

## Grid and Basis-Set Methods

For one to three particles in continuous space, the direct approach is to discretize the wavefunction on a grid or expand it in a finite basis and solve a matrix eigenvalue problem.

- **Finite differences** replace $d^2/dx^2$ by $(\psi_{j+1} - 2\psi_j + \psi_{j-1})/\Delta x^2$, giving a sparse, tridiagonal Hamiltonian with error $O(\Delta x^2)$.
- **Discrete variable representations (DVR)** and **Fourier grid** methods evaluate the kinetic energy exactly in a spectral basis. They converge exponentially for smooth potentials and need far fewer points.
- **Basis-set expansions** (harmonic-oscillator functions, Gaussians, B-splines) give small dense matrices and are the standard in atomic and molecular physics.
- The **shooting method** integrates the 1D equation outward from each boundary and adjusts $E$ until the solutions match; it is simple but does not generalize beyond 1D.

The finite-difference harmonic oscillator is a useful correctness check, since the exact eigenvalues are $n + \tfrac12$:

```python
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

def fd_hamiltonian(x, V, hbar=1.0, m=1.0):
    """Second-order finite-difference Hamiltonian on a uniform grid (Dirichlet walls)."""
    dx = x[1] - x[0]
    n = x.size
    lap = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(n, n)) / dx**2
    return (-(hbar**2) / (2 * m) * lap + sp.diags(V(x))).tocsr()

x = np.linspace(-10, 10, 2001)
H = fd_hamiltonian(x, lambda x: 0.5 * x**2)
E, psi = eigsh(H, k=5, which="SA")
psi /= np.sqrt(x[1] - x[0])       # normalize so that sum |psi|^2 dx = 1
print(np.round(E, 5))             # [0.5 1.49998 2.49996 3.49992 4.49987]
```

The same grid Hamiltonian is the starting point for the [time-propagation methods](#time-propagation) below. Grid methods scale as $n^{D}$ for $n$ points per dimension in $D$ dimensions, so they become impractical beyond three or four degrees of freedom; multi-configuration methods such as MCTDH extend them to tens of coupled modes.

## Exact Diagonalization

Exact diagonalization (ED) constructs the Hamiltonian in the full many-body basis and diagonalizes it numerically. It is exact up to finite-size effects and is the reference against which approximate methods are tested.

### Building a sparse Hamiltonian

For a spin chain the basis states are the $2^N$ strings $\lvert s_1 s_2\cdots s_N\rangle$. For the transverse-field Ising model (TFIM),

$$
\hat{H} = -J \sum_{i} \hat{\sigma}^z_i \hat{\sigma}^z_{i+1} - h \sum_i \hat{\sigma}^x_i ,
$$

the $\hat\sigma^z\hat\sigma^z$ terms are diagonal and each $\hat\sigma^x_i$ flips one spin. Every row has $O(N)$ nonzero entries out of $2^N$, so the matrix is extremely sparse.

```python
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

sx = sp.csr_matrix([[0.0, 1.0], [1.0, 0.0]])
sz = sp.csr_matrix([[1.0, 0.0], [0.0, -1.0]])

def op_at(op, site, N):
    """Embed a single-site operator: 1 x ... x op x ... x 1."""
    left = sp.identity(2**site, format="csr")
    right = sp.identity(2**(N - site - 1), format="csr")
    return sp.kron(sp.kron(left, op), right, format="csr")

def tfim_hamiltonian(N, J=1.0, h=1.0, periodic=True):
    H = sp.csr_matrix((2**N, 2**N))
    for i in range(N if periodic else N - 1):
        H -= J * op_at(sz, i, N) @ op_at(sz, (i + 1) % N, N)
    for i in range(N):
        H -= h * op_at(sx, i, N)
    return H

N = 12
H = tfim_hamiltonian(N, J=1.0, h=1.0)       # critical point h = J
evals, evecs = eigsh(H, k=4, which="SA")   # Lanczos for the lowest 4 states
print(evals[0] / N)                        # -1.2769; thermodynamic limit -4/pi = -1.2732
```

The TFIM is real and symmetric, so real arithmetic halves the memory compared with complex storage. Production codes do not build operators by Kronecker products; they act with $\hat H$ directly on bit-string representations of basis states ("matrix-free" ED).

### Lanczos and other Krylov solvers

Dense diagonalization costs $O(D^3)$ time and $O(D^2)$ memory for $D = d^N$, which limits it to roughly 14–16 spins. The **Lanczos algorithm** instead builds the Krylov subspace

$$
\mathcal{K}_m = \operatorname{span}\left\{ \lvert v\rangle, \hat{H}\lvert v\rangle, \hat{H}^2\lvert v\rangle, \ldots, \hat{H}^{m-1}\lvert v\rangle \right\},
$$

in which $\hat H$ is represented by an $m\times m$ tridiagonal matrix. Its extreme eigenvalues converge to those of $\hat H$ after $m$ of order 100 iterations, each needing one sparse matrix–vector product. SciPy's `eigsh` uses ARPACK's implicitly restarted Lanczos method. Lanczos gives a few extremal eigenpairs; for interior eigenvalues (needed, for example, in studies of many-body localization) shift-invert or polynomial-filtering methods are used. Lanczos with a continued-fraction expansion also yields dynamical correlation functions $S(\mathbf{q},\omega)$ directly.

### Symmetries

If $[\hat H, \hat Q] = 0$, the Hamiltonian is block diagonal in the eigenbasis of $\hat Q$, and each block can be diagonalized separately.

| Symmetry | Quantum number | Typical reduction |
|---|---|---|
| U(1), e.g. total $S^z$ or particle number | $S^z_{\text{tot}}$, $N_{\text{particles}}$ | Largest sector $\binom{N}{N/2} \approx 2^N\sqrt{2/(\pi N)}$ |
| Lattice translation | Crystal momentum $k$ | Factor $\approx N$ |
| Reflection, spin inversion | Parity $\pm 1$ | Factor 2 each |
| Point group of a 2D cluster | Irreducible representation | Factor up to the group order |

With all symmetries and distributed-memory, matrix-free implementations, ED has reached spin-1/2 clusters of about 48 sites. Beyond ground states, full diagonalization of symmetry sectors of 16–22 spins gives complete spectra for level-statistics and eigenstate-thermalization studies. Libraries include QuSpin (Python) and many research codes.

## Tensor Networks and DMRG

Ground states of local, gapped Hamiltonians are not generic vectors in Hilbert space. They satisfy an **area law**: the entanglement entropy of a region grows with the size of its boundary rather than its volume. In 1D the boundary is a point, so the entanglement across any cut is bounded, and the state can be compressed efficiently. Critical 1D systems violate the area law only logarithmically, $S \sim (c/6)\ln \ell$ for open chains, where $c$ is the central charge.

### Matrix product states

A **matrix product state** (MPS) writes each amplitude as a product of matrices, one per site:

$$
\lvert\psi\rangle = \sum_{s_1 \cdots s_N} A^{[1]s_1} A^{[2]s_2} \cdots A^{[N]s_N} \; \lvert s_1 s_2 \cdots s_N\rangle ,
$$

where $A^{[i]s_i}$ is a $\chi_{i-1}\times\chi_i$ matrix. The **bond dimension** $\chi$ (often written $D$) bounds the entanglement the state can carry, $S \le \ln\chi$ across any cut. The number of parameters is $O(N d \chi^2)$, linear in $N$. Any state can be written exactly with $\chi = d^{N/2}$; for gapped ground states, $\chi$ of a few hundred typically gives energies accurate to near machine precision.

<figure class="fig">
<svg viewBox="0 0 720 190" role="img" aria-label="A state tensor with five legs equals a chain of five tensors">
  <rect class="w1" x="30" y="50" width="200" height="40" rx="8"/>
  <text class="ti" x="130" y="76" text-anchor="middle">ψ</text>
  <path class="edge" d="M50 90L50 125"/>
  <text class="t2" x="50" y="145" text-anchor="middle">s₁</text>
  <path class="edge" d="M90 90L90 125"/>
  <text class="t2" x="90" y="145" text-anchor="middle">s₂</text>
  <path class="edge" d="M130 90L130 125"/>
  <text class="t2" x="130" y="145" text-anchor="middle">s₃</text>
  <path class="edge" d="M170 90L170 125"/>
  <text class="t2" x="170" y="145" text-anchor="middle">s₄</text>
  <path class="edge" d="M210 90L210 125"/>
  <text class="t2" x="210" y="145" text-anchor="middle">s₅</text>
  <text class="th" x="268" y="77" text-anchor="middle">=</text>
  <path class="edge" d="M320 70L680 70"/>
  <path class="edge" d="M320 88L320 125"/>
  <circle class="w2" cx="320" cy="70" r="20"/>
  <text x="320" y="75" text-anchor="middle">A¹</text>
  <text class="t2" x="320" y="145" text-anchor="middle">s₁</text>
  <text class="ti" x="365" y="60" text-anchor="middle">χ</text>
  <path class="edge" d="M410 88L410 125"/>
  <circle class="w2" cx="410" cy="70" r="20"/>
  <text x="410" y="75" text-anchor="middle">A²</text>
  <text class="t2" x="410" y="145" text-anchor="middle">s₂</text>
  <text class="ti" x="455" y="60" text-anchor="middle">χ</text>
  <path class="edge" d="M500 88L500 125"/>
  <circle class="w2" cx="500" cy="70" r="20"/>
  <text x="500" y="75" text-anchor="middle">A³</text>
  <text class="t2" x="500" y="145" text-anchor="middle">s₃</text>
  <text class="ti" x="545" y="60" text-anchor="middle">χ</text>
  <path class="edge" d="M590 88L590 125"/>
  <circle class="w2" cx="590" cy="70" r="20"/>
  <text x="590" y="75" text-anchor="middle">A⁴</text>
  <text class="t2" x="590" y="145" text-anchor="middle">s₄</text>
  <text class="ti" x="635" y="60" text-anchor="middle">χ</text>
  <path class="edge" d="M680 88L680 125"/>
  <circle class="w2" cx="680" cy="70" r="20"/>
  <text x="680" y="75" text-anchor="middle">A⁵</text>
  <text class="t2" x="680" y="145" text-anchor="middle">s₅</text>
  <text class="t2" x="130" y="176" text-anchor="middle">d⁵ numbers</text>
  <text class="t2" x="500" y="176" text-anchor="middle">at most 5dχ² numbers</text>
</svg>
<figcaption>Tensor-network notation: a shape is a tensor, a leg is an index, and a leg joining two shapes is summed over. The full state has one leg per spin. The MPS has the same open legs, but everything the two halves know about each other must pass through one bond of dimension χ.</figcaption>
</figure>

How small can $\chi$ be? Cutting the chain in two and performing a singular value decomposition gives the answer: the truncation error is the sum of the discarded weights $\lambda_k$.

<figure class="fig">
<svg viewBox="0 0 720 330" role="img" aria-label="Schmidt coefficients squared across the middle cut on a log axis for random, critical and gapped states">
  <path class="grid" d="M58 34L578 34"/>
  <text class="t2" x="51" y="38" text-anchor="end">1</text>
  <path class="grid" d="M58 102.6L578 102.6"/>
  <text class="t2" x="51" y="106.6" text-anchor="end">10⁻⁴</text>
  <path class="grid" d="M58 171.1L578 171.1"/>
  <text class="t2" x="51" y="175.1" text-anchor="end">10⁻⁸</text>
  <path class="grid" d="M58 239.7L578 239.7"/>
  <text class="t2" x="51" y="243.7" text-anchor="end">10⁻¹²</text>
  <path class="axis" d="M58 274L58 278"/>
  <text class="t2" x="58" y="292" text-anchor="middle">1</text>
  <path class="axis" d="M171.8 274L171.8 278"/>
  <text class="t2" x="171.8" y="292" text-anchor="middle">8</text>
  <path class="axis" d="M301.8 274L301.8 278"/>
  <text class="t2" x="301.8" y="292" text-anchor="middle">16</text>
  <path class="axis" d="M431.8 274L431.8 278"/>
  <text class="t2" x="431.8" y="292" text-anchor="middle">24</text>
  <path class="axis" d="M561.8 274L561.8 278"/>
  <text class="t2" x="561.8" y="292" text-anchor="middle">32</text>
  <path class="axis" d="M58 34V274H578"/>
  <text class="t2" x="318" y="311" text-anchor="middle">Schmidt index k</text>
  <text class="t2" x="24" y="22">weight</text>
  <path class="s2" d="M58 60L74.2 60.3L90.5 60.8L106.8 60.9L123 61.2L139.2 61.4L155.5 61.6L171.8 62L188 62.3L204.2 62.3L220.5 62.5L236.8 62.7L253 62.9L269.2 63.2L285.5 63.4L301.8 63.5L318 63.7L334.2 63.9L350.5 64.1L366.8 64.4L383 64.7L399.2 64.7L415.5 64.9L431.8 65.1L448 65.3L464.2 65.5L480.5 65.7L496.8 65.7L513 65.9L529.2 66.1L545.5 66.3L561.8 66.5"/>
  <path class="s3" d="M58 35.1L74.2 48.8L90.5 83.8L106.8 97.5L123 129.4L139.2 143.1L155.5 178.1L171.8 184.8L188 191.8L204.2 198.5L220.5 233.5L236.8 247.2L253 251L269.2 264.6"/>
  <path class="s1" d="M58 34.1L74.2 64.1L90.5 123.9L106.8 153.8L123 183.8L139.2 213.8L155.5 244.8L171.8 273.6"/>
  <text x="582" y="70.5">random</text>
  <text x="228.6" y="197.2">critical, g = 1</text>
  <text x="64.5" y="231.5">gapped</text>
  <text class="t2" x="64.5" y="249.5">g = 2</text>
</svg>
<figcaption>Why matrix product states compress. Weights $\lambda_k$ of the Schmidt decomposition across the middle of a 14-spin transverse-field Ising chain. For the ground states they fall off so fast that a handful of terms carries everything; for a random state all 128 matter.</figcaption>
</figure>

For a discarded weight of $10^{-10}$ in this example, the gapped ground state needs $\chi = 5$, the critical one $\chi = 10$ and the random state the full 128. The gap widens with system size: the gapped value stays put while the full rank doubles every two sites.

Any state vector can be converted to an MPS by repeated singular value decompositions. Truncating the smallest singular values at each cut gives the optimal approximation at that bond dimension, and the sum of the discarded squared singular values bounds the error:

```python
import numpy as np

def to_mps(psi, N, d=2, chi_max=None, tol=1e-12):
    """Left-canonical MPS of a state vector via successive SVDs.
    Returns the tensors (shape chi_left x d x chi_right) and the discarded weight."""
    tensors, discarded = [], 0.0
    rest = psi.reshape(1, -1)
    for _ in range(N - 1):
        chi_left = rest.shape[0]
        U, S, Vh = np.linalg.svd(rest.reshape(chi_left * d, -1), full_matrices=False)
        keep = S > tol * S[0]
        if chi_max is not None:
            keep[chi_max:] = False
        discarded += np.sum(S[~keep] ** 2)
        U, S, Vh = U[:, keep], S[keep], Vh[keep]
        tensors.append(U.reshape(chi_left, d, -1))
        rest = np.diag(S) @ Vh
    tensors.append(rest.reshape(-1, d, 1))
    return tensors, discarded

# Compress the 12-site TFIM ground state from the ED example above
mps, err = to_mps(evecs[:, 0], N=12, chi_max=8)
print([A.shape[2] for A in mps], err)   # bonds grow 2, 4, 8, ... ; discarded weight ~4e-5
```

This exact-then-compress route is only a demonstration, since it starts from the full vector. Practical algorithms work with the MPS throughout.

### Matrix product operators

Operators are written the same way as a **matrix product operator** (MPO), a chain of four-index tensors. Local Hamiltonians have small MPOs: the TFIM needs bond dimension 3, and any Hamiltonian with nearest-neighbour terms needs a bond dimension of 2 plus the number of distinct two-site terms. The MPO acts like a finite-state machine that, reading along the chain, is in one of a few states ("nothing placed yet", "first half of a bond placed", "term complete").

### DMRG

The **density-matrix renormalization group** (White, 1992) is, in modern language, a variational minimization of $\langle\psi\vert\hat H\vert\psi\rangle$ over MPS of fixed bond dimension. It optimizes one or two tensors at a time and sweeps back and forth along the chain:

```mermaid
flowchart LR
  B["Effective H for<br/>sites i, i+1"] --> C["Lanczos:<br/>lowest state"]
  C --> D["SVD, keep χ<br/>largest weights"]
  D --> E["Move one site,<br/>turn at the ends"]
  E --> B
```

The local problem has dimension $d^2\chi^2$, so a sweep costs $O(N d^3 \chi^3)$ with a two-site update. The energy decreases monotonically, and extrapolating it against the discarded weight gives an error estimate. For 1D gapped systems DMRG is effectively exact; it is also widely used in quantum chemistry for strongly correlated active spaces.

With TeNPy the full calculation is a few lines (the TFIM in TeNPy's convention is $-J\sum\sigma^x\sigma^x - g\sum\sigma^z$):

```python
from tenpy.algorithms import dmrg
from tenpy.models.tf_ising import TFIChain
from tenpy.networks.mps import MPS

M = TFIChain({"L": 32, "J": 1.0, "g": 1.0, "bc_MPS": "finite", "conserve": None})
psi = MPS.from_product_state(M.lat.mps_sites(), ["up"] * M.lat.N_sites, bc=M.lat.bc_MPS)
info = dmrg.run(psi, M, {
    "mixer": True,
    "max_E_err": 1e-10,
    "trunc_params": {"chi_max": 64, "svd_min": 1e-10},
})
print(info["E"], psi.chi)
print(psi.entanglement_entropy())   # grows logarithmically toward the chain centre at criticality
```

### Dynamics and higher dimensions

- **Real-time evolution**: TEBD applies Trotterized two-site gates and re-truncates after each; the **time-dependent variational principle** (TDVP) projects the Schrödinger equation onto the MPS manifold and handles long-range interactions. Both are limited by entanglement growth: after a quench the entanglement typically grows linearly in time, so the required $\chi$ grows exponentially.
- **Two dimensions**: an MPS wrapped on a cylinder of width $W$ needs $\chi \sim e^{W}$, so DMRG works up to moderate widths (about 6–12 sites depending on the model). **PEPS** (projected entangled pair states) obey the 2D area law by construction but are expensive to contract exactly; approximate contraction schemes (boundary MPS, corner transfer matrices, belief propagation) make them practical.
- **Simulating quantum processors**: tensor networks are the main classical competitor to near-term quantum experiments. IBM's 127-qubit "utility" experiment (Kim et al., *Nature* 618, 500 (2023)) was reproduced more accurately with a belief-propagation tensor network adapted to the heavy-hex lattice ([Tindall et al., *PRX Quantum* 5, 010308 (2024)](https://arxiv.org/abs/2306.14887)).

## Quantum Monte Carlo

Quantum Monte Carlo (QMC) samples configurations stochastically instead of storing the state. The statistical error scales as $1/\sqrt{N_{\text{samples}}}$ independently of system size, so QMC reaches thousands of particles in any dimension. Its limitation is the sign problem.

### Variational Monte Carlo

Variational Monte Carlo (VMC) estimates the energy of a trial wavefunction $\psi_T$. Writing the expectation value as an average over configurations $\mathbf{x}$,

$$
E[\psi_T] = \frac{\langle \psi_T \vert \hat{H} \vert \psi_T \rangle}{\langle \psi_T \vert \psi_T \rangle}
= \int p(\mathbf x)\, E_{\text{loc}}(\mathbf{x})\, d\mathbf x,
\qquad
p(\mathbf x) = \frac{\lvert\psi_T(\mathbf{x})\rvert^2}{\int \lvert\psi_T\rvert^2},
\qquad
E_{\text{loc}}(\mathbf{x}) = \frac{(\hat{H}\psi_T)(\mathbf{x})}{\psi_T(\mathbf{x})} .
$$

Configurations are drawn from $p(\mathbf x)$ by the Metropolis algorithm, which needs only ratios $\lvert\psi_T(\mathbf x')/\psi_T(\mathbf x)\rvert^2$, so the normalization is never computed. If $\psi_T$ is an exact eigenstate, $E_{\text{loc}}$ is constant and the variance vanishes (**zero-variance principle**); the variance is therefore a direct measure of trial-function quality.

For the harmonic oscillator with $\psi_T = e^{-a x^2}$, the local energy is $E_{\text{loc}} = a + x^2(\tfrac12 - 2a^2)$:

```python
import numpy as np

def vmc_harmonic(a, n_steps=200_000, step=1.0, burn_in=1_000, seed=0):
    """VMC energy and variance for psi_T = exp(-a x^2), H = -1/2 d^2/dx^2 + x^2/2."""
    rng = np.random.default_rng(seed)
    x, energies = 0.0, []
    for i in range(n_steps):
        x_new = x + step * rng.uniform(-1, 1)
        # Metropolis acceptance with probability |psi(x_new)/psi(x)|^2
        if rng.random() < np.exp(-2 * a * (x_new**2 - x**2)):
            x = x_new
        if i >= burn_in:
            energies.append(a + x**2 * (0.5 - 2 * a**2))
    e = np.asarray(energies)
    return e.mean(), e.var()

for a in (0.3, 0.5, 0.7):
    print(a, vmc_harmonic(a))   # a = 0.5 gives E = 0.5 with zero variance
```

Successive samples are correlated, so error bars must account for the autocorrelation time (for example by blocking/binning). The trial-function parameters are optimized by minimizing the energy or its variance; for many parameters the **stochastic reconfiguration** method (a natural-gradient scheme) is standard.

### Neural-network quantum states

Carleo and Troyer ([*Science* 355, 602 (2017)](https://arxiv.org/abs/1606.02318)) proposed using a neural network as the VMC ansatz: the network maps a configuration to an amplitude $\psi_\theta(\mathbf x)$, and $\theta$ is trained by stochastic reconfiguration. Architectures have since moved from restricted Boltzmann machines to convolutional networks and transformers. In continuous space, FermiNet and PauliNet represent many-electron wavefunctions with antisymmetric networks and reach high accuracy for small molecules. Neural-network states are not limited by the area law, which makes them attractive for 2D frustrated magnets, but optimization can be difficult and accuracy is not guaranteed. NetKet is a widely used library.

### Projector methods: diffusion and auxiliary-field QMC

Projector methods improve on the trial state by imaginary-time evolution:

$$
e^{-\tau \hat{H}} \lvert\psi_T\rangle = \sum_n e^{-\tau E_n} c_n \lvert n\rangle \;\longrightarrow\; c_0\, e^{-\tau E_0} \lvert 0\rangle \quad (\tau \to \infty),
$$

provided $c_0 = \langle 0\vert\psi_T\rangle \ne 0$. Excited-state components decay faster, leaving the ground state.

- **Diffusion Monte Carlo** (DMC) works in real space. The kinetic term becomes a diffusion of walkers and the potential term a birth–death (branching) process, with $\psi_T$ used for importance sampling. It is exact for bosonic ground states.
- **Auxiliary-field QMC** (AFQMC) decouples two-body interactions with a Hubbard–Stratonovich transformation and samples Slater determinants. It is used for lattice fermion models and increasingly for ab initio chemistry.
- **Finite-temperature methods**: path-integral Monte Carlo samples the ring-polymer representation of $e^{-\beta\hat H}$ (see [Advanced Formalism](qm-advanced-formalism.html#imaginary-time-and-statistical-mechanics)), and the stochastic series expansion (SSE) handles lattice spin models.

### The sign problem

For fermions and frustrated spins, the weights in these expansions are not all positive. Sampling $\lvert w\rvert$ and attaching the sign to the observable works in principle, but the average sign decays exponentially:

$$
\langle \operatorname{sign} \rangle \sim e^{-\beta N \Delta f}, \qquad
\frac{\sigma_{\langle O\rangle}}{\langle O\rangle} \sim \frac{e^{\beta N \Delta f}}{\sqrt{N_{\text{samples}}}},
$$

where $\Delta f > 0$ is the free-energy density difference between the true system and the one with weights $\lvert w\rvert$. Troyer and Wiese (2005) showed that a general solution would imply efficient algorithms for NP-hard problems. The practical workarounds are:

- models that are sign-free (**stoquastic**) in a suitable basis: bosons, unfrustrated antiferromagnets on bipartite lattices, the half-filled Hubbard model on bipartite lattices in AFQMC;
- controlled approximations: the **fixed-node** approximation in DMC (exact if the nodes of $\psi_T$ are exact) and the constrained-path or phaseless approximation in AFQMC;
- choosing a basis in which the sign problem is milder.

## Time Propagation

Static methods find eigenstates; dynamics requires applying the propagator. For a time-independent Hamiltonian,

$$
\lvert\psi(t)\rangle = e^{-i\hat{H}t/\hbar}\lvert\psi(0)\rangle ,
$$

and the numerical task is to apply this exponential to a vector without forming the matrix exponential, which would be dense.

| Method | Unitary? | Error per step | Best suited to |
|---|---|---|---|
| General ODE integrator (RK45) | No; norm drifts | Adaptive | Arbitrary time dependence, small systems |
| Crank–Nicolson | Yes | $O(\Delta t^3)$ | Grid problems; needs a sparse linear solve per step |
| Split-operator / Trotter | Yes | $O(\Delta t^3)$ (second order) | $\hat H = \hat T + \hat V$ on grids; local lattice terms |
| Krylov (Lanczos) propagation | To working precision | Controllable, exponential in $m$ | Large sparse $\hat H$, long steps |
| Chebyshev expansion | To working precision | Controllable | Time-independent $\hat H$ with known spectral bounds |

<figure class="fig">
<svg viewBox="0 0 720 340" role="img" aria-label="Final-state error against time step for four propagators on log axes">
  <path class="grid" d="M58 45.4L558 45.4"/>
  <text class="t2" x="51" y="49.4" text-anchor="end">1</text>
  <path class="grid" d="M58 93.1L558 93.1"/>
  <text class="t2" x="51" y="97.1" text-anchor="end">10⁻²</text>
  <path class="grid" d="M58 140.8L558 140.8"/>
  <text class="t2" x="51" y="144.8" text-anchor="end">10⁻⁴</text>
  <path class="grid" d="M58 188.6L558 188.6"/>
  <text class="t2" x="51" y="192.6" text-anchor="end">10⁻⁶</text>
  <path class="grid" d="M58 236.3L558 236.3"/>
  <text class="t2" x="51" y="240.3" text-anchor="end">10⁻⁸</text>
  <path class="grid" d="M58 284L558 284"/>
  <text class="t2" x="51" y="288" text-anchor="end">10⁻¹⁰</text>
  <path class="axis" d="M105.8 284L105.8 288"/>
  <text class="t2" x="105.8" y="302" text-anchor="middle">0.002</text>
  <path class="axis" d="M256.6 284L256.6 288"/>
  <text class="t2" x="256.6" y="302" text-anchor="middle">0.01</text>
  <path class="axis" d="M407.3 284L407.3 288"/>
  <text class="t2" x="407.3" y="302" text-anchor="middle">0.05</text>
  <path class="axis" d="M537.1 284L537.1 288"/>
  <text class="t2" x="537.1" y="302" text-anchor="middle">0.2</text>
  <path class="axis" d="M58 34V284H558"/>
  <text class="t2" x="308" y="321" text-anchor="middle">time step Δt</text>
  <text class="t2" x="24" y="22">error in ψ at t = 2</text>
  <path class="s4" d="M537.1 65L472.2 72.2L407.3 79.5L342.4 86.7L277.5 93.9L212.5 101.1L147.6 108.2L82.7 115.4"/>
  <circle class="f4" cx="537.1" cy="65" r="3.5"/>
  <circle class="f4" cx="472.2" cy="72.2" r="3.5"/>
  <circle class="f4" cx="407.3" cy="79.5" r="3.5"/>
  <circle class="f4" cx="342.4" cy="86.7" r="3.5"/>
  <circle class="f4" cx="277.5" cy="93.9" r="3.5"/>
  <circle class="f4" cx="212.5" cy="101.1" r="3.5"/>
  <circle class="f4" cx="147.6" cy="108.2" r="3.5"/>
  <circle class="f4" cx="82.7" cy="115.4" r="3.5"/>
  <path class="s3" d="M537.1 65.6L472.2 78.8L407.3 92.9L342.4 107.1L277.5 121.5L212.5 135.9L147.6 150.2L82.7 164.6"/>
  <circle class="f3" cx="537.1" cy="65.6" r="3.5"/>
  <circle class="f3" cx="472.2" cy="78.8" r="3.5"/>
  <circle class="f3" cx="407.3" cy="92.9" r="3.5"/>
  <circle class="f3" cx="342.4" cy="107.1" r="3.5"/>
  <circle class="f3" cx="277.5" cy="121.5" r="3.5"/>
  <circle class="f3" cx="212.5" cy="135.9" r="3.5"/>
  <circle class="f3" cx="147.6" cy="150.2" r="3.5"/>
  <circle class="f3" cx="82.7" cy="164.6" r="3.5"/>
  <path class="s1" d="M537.1 92.3L472.2 106.6L407.3 121L342.4 135.4L277.5 149.7L212.5 164.1L147.6 178.5L82.7 192.8"/>
  <circle class="f1" cx="537.1" cy="92.3" r="3.5"/>
  <circle class="f1" cx="472.2" cy="106.6" r="3.5"/>
  <circle class="f1" cx="407.3" cy="121" r="3.5"/>
  <circle class="f1" cx="342.4" cy="135.4" r="3.5"/>
  <circle class="f1" cx="277.5" cy="149.7" r="3.5"/>
  <circle class="f1" cx="212.5" cy="164.1" r="3.5"/>
  <circle class="f1" cx="147.6" cy="178.5" r="3.5"/>
  <circle class="f1" cx="82.7" cy="192.8" r="3.5"/>
  <path class="s2" d="M147.6 259L82.7 287.8"/>
  <circle class="f2" cx="147.6" cy="259" r="3.5"/>
  <circle class="f2" cx="82.7" cy="287.8" r="3.5"/>
  <text x="545.7" y="67.6">Crank–Nicolson</text>
  <text x="545.7" y="85">Trotter, 1st order</text>
  <text x="545.7" y="112.3">split-operator, 2nd</text>
  <text x="157.6" y="263">RK4: unstable for larger Δt</text>
</svg>
<figcaption>Error after propagating a displaced Gaussian in a harmonic well to $t = 2$ on a 256-point grid, against the exact propagator of the same grid Hamiltonian. Slopes give the order. RK4 is the most accurate where it works, but it diverges once $\Delta t$ exceeds $2.83/E_{\max}$; the unitary schemes degrade gracefully.</figcaption>
</figure>

The RK4 limit is worth remembering. An explicit method must resolve the fastest phase in the *Hamiltonian*, not in the state. The largest grid energy grows as $1/\Delta x^2$, so refining the grid by 2 forces the time step down by 4. The unitary methods have no such limit, only an accuracy requirement.

### Direct integration

Treating the Schrödinger equation as a system of ODEs and passing it to a general-purpose integrator handles arbitrary time dependence. Standard Runge–Kutta schemes are not unitary, so the norm and energy drift unless tolerances are tight; they are suitable for small systems and short times.

```python
import numpy as np
from scipy.integrate import solve_ivp

def propagate_ode(H, psi0, t_eval):
    """Integrate i d|psi>/dt = H |psi> (hbar = 1) with an adaptive Runge-Kutta method."""
    sol = solve_ivp(lambda t, y: -1j * (H @ y), (t_eval[0], t_eval[-1]),
                    psi0.astype(complex), t_eval=t_eval, rtol=1e-9, atol=1e-11)
    return sol.y   # column k is |psi(t_eval[k])>
```

### Split-operator and Trotter methods

For $\hat H = \hat T + \hat V$, the **split-operator** method applies $\hat V$ in position space and $\hat T$ in momentum space, switching between them with the FFT. The symmetric (Strang) splitting,

$$
e^{-i\hat{H}\Delta t/\hbar} = e^{-i\hat{V}\Delta t/2\hbar}\; e^{-i\hat{T}\Delta t/\hbar}\; e^{-i\hat{V}\Delta t/2\hbar} + O(\Delta t^3),
$$

is exactly unitary because each factor is. The local error is $O(\Delta t^3)$ and the global error $O(\Delta t^2)$; Suzuki's recursive construction gives fourth- and higher-order splittings at the cost of more exponentials per step. The same Trotter idea underlies TEBD for MPS and Trotterized Hamiltonian simulation on quantum computers.

```python
import numpy as np

n, L = 1024, 40.0
x = np.linspace(-L / 2, L / 2, n, endpoint=False)
k = 2 * np.pi * np.fft.fftfreq(n, d=L / n)      # angular wavenumbers matching np.fft ordering
V = 0.5 * x**2

def split_operator_step(psi, V, k, dt, hbar=1.0, m=1.0):
    """One Strang step for H = p^2/2m + V(x) on a periodic grid."""
    half_v = np.exp(-0.5j * V * dt / hbar)
    psi = half_v * psi
    psi = np.fft.ifft(np.exp(-0.5j * hbar * k**2 * dt / m) * np.fft.fft(psi))
    return half_v * psi

# A displaced Gaussian oscillates classically: after half a period <x> goes from 3 to -3
psi = np.exp(-(x - 3) ** 2 / 2) / np.pi**0.25
dt = 0.01
for _ in range(round(np.pi / dt)):
    psi = split_operator_step(psi, V, k, dt)
dx = L / n
print(np.sum(np.abs(psi) ** 2) * dx, np.sum(x * np.abs(psi) ** 2) * dx)   # 1.0, -3.0
```

Replacing $\Delta t$ by $-i\Delta\tau$ and renormalizing after each step gives **imaginary-time propagation**, a simple way to relax any initial state to the ground state.

### Krylov-subspace propagation

For a large sparse $\hat H$, the most accurate general approach is to build an $m$-dimensional Krylov space from the current state with the Lanczos recursion, exponentiate the small tridiagonal matrix exactly, and map back. With $m$ of 20–40 the error is typically at machine precision for a step, and it can be estimated a posteriori. Expokit and most tensor-network and ED codes use this approach.

```python
import numpy as np
from scipy.linalg import eigh_tridiagonal

def krylov_step(H, psi, dt, m=30):
    """Approximate exp(-i H dt) |psi> in an m-dimensional Krylov space (hbar = 1).
    No reorthogonalization: adequate for modest m and short steps."""
    beta0 = np.linalg.norm(psi)
    V = np.zeros((psi.size, m), dtype=complex)
    alpha, beta = np.zeros(m), np.zeros(m - 1)
    V[:, 0] = psi / beta0
    for j in range(m):
        w = H @ V[:, j]
        alpha[j] = np.vdot(V[:, j], w).real
        w = w - alpha[j] * V[:, j] - (beta[j - 1] * V[:, j - 1] if j > 0 else 0)
        if j == m - 1:
            break
        beta[j] = np.linalg.norm(w)
        if beta[j] < 1e-12:          # invariant subspace found: Krylov space is exact
            m = j + 1
            break
        V[:, j + 1] = w / beta[j]
    theta, S = eigh_tridiagonal(alpha[:m], beta[:m - 1])
    coeffs = S @ (np.exp(-1j * theta * dt) * S[0, :])   # exp(-i T dt) e_1
    return beta0 * (V[:, :m] @ coeffs)
```

SciPy's `scipy.sparse.linalg.expm_multiply` computes the same action of the exponential but with a different algorithm, a truncated Taylor series with scaling (Al-Mohy and Higham, 2011); it accepts `start`, `stop` and `num` arguments to return the state on a uniform time grid.

### Periodically driven systems: Floquet theory

If $\hat H(t+T) = \hat H(t)$, **Floquet's theorem** (the time-domain analogue of Bloch's theorem) gives solutions of the form $\lvert\psi_n(t)\rangle = e^{-i\varepsilon_n t/\hbar}\lvert\phi_n(t)\rangle$ with $\lvert\phi_n(t+T)\rangle = \lvert\phi_n(t)\rangle$. The **quasienergies** $\varepsilon_n$ are defined modulo $\hbar\omega = 2\pi\hbar/T$ and are obtained by diagonalizing the one-period propagator $\hat U(T)$, whose eigenvalues are $e^{-i\varepsilon_n T/\hbar}$. This captures the stroboscopic dynamics at all later times and is the basis of **Floquet engineering** (designing effective Hamiltonians by periodic driving). QuTiP 5 provides this through `FloquetBasis`:

```python
import numpy as np
import qutip as qt

delta, eps0, A, omega = 0.2 * 2 * np.pi, 1.0 * 2 * np.pi, 2.5 * 2 * np.pi, 1.0 * 2 * np.pi
T = 2 * np.pi / omega

H0 = -delta / 2 * qt.sigmax() - eps0 / 2 * qt.sigmaz()
H1 = A / 2 * qt.sigmaz()
H = [H0, [H1, "sin(w * t)"]]          # QuTiP list format: H0 + H1 sin(w t)

floquet = qt.FloquetBasis(H, T, args={"w": omega})
print(floquet.e_quasi)                # quasienergies, here approx [-2.831, 2.831]
```

### Open Systems and Lindblad Dynamics

A system coupled to a Markovian environment obeys the [Lindblad master equation](qm-advanced-formalism.html#open-quantum-systems-and-the-lindblad-equation):

$$
\frac{d\hat{\rho}}{dt} = -\frac{i}{\hbar}[\hat{H}, \hat{\rho}] + \sum_k \gamma_k \left( \hat{L}_k \hat{\rho}\hat{L}_k^\dagger - \frac{1}{2}\left\{ \hat{L}_k^\dagger \hat{L}_k, \hat{\rho} \right\} \right).
$$

There are two ways to solve it numerically:

- **Direct integration** of the vectorized density matrix, a vector of length $D^2$ acted on by a $D^2\times D^2$ Liouvillian superoperator. Steady states are the null vector of the Liouvillian.
- **Quantum trajectories** (Monte Carlo wavefunction method): evolve pure states of length $D$ under the non-Hermitian effective Hamiltonian $\hat H_{\text{eff}} = \hat H - \tfrac{i\hbar}{2}\sum_k \gamma_k \hat L_k^\dagger\hat L_k$, interrupted by random jumps $\lvert\psi\rangle \to \hat L_k\lvert\psi\rangle$. The average over trajectories reproduces $\hat\rho(t)$, with statistical error $\propto 1/\sqrt{N_{\text{traj}}}$.

For large open systems, both approaches combine with tensor networks (MPO representations of $\hat\rho$, or MPS trajectories), and non-Markovian baths are treated with the hierarchical equations of motion (HEOM) or process-tensor methods.

## Worked Example: A Damped, Driven Qubit in QuTiP

[QuTiP](https://qutip.org/) implements most of the propagators above. The example drives a two-level system resonantly (Rabi frequency $\Omega$) while it decays at rate $\gamma_1 = 1/T_1$ and dephases at rate $\gamma_\phi$, and compares the master-equation solution with a trajectory average.

```python
import numpy as np
import qutip as qt

g, e = qt.basis(2, 0), qt.basis(2, 1)        # ground and excited state
sm = g * e.dag()                             # lowering operator |g><e|
sz = e.proj() - g.proj()

Omega = 2 * np.pi * 1.0                      # Rabi frequency
gamma1, gamma_phi = 0.5, 0.2                 # decay and pure-dephasing rates

H = 0.5 * Omega * (sm + sm.dag())            # resonant drive, rotating frame
c_ops = [np.sqrt(gamma1) * sm,               # spontaneous emission (T1)
         np.sqrt(gamma_phi / 2) * sz]        # pure dephasing: coherences decay at gamma_phi
tlist = np.linspace(0, 10, 501)

me = qt.mesolve(H, g, tlist, c_ops=c_ops, e_ops=[e.proj()])
mc = qt.mcsolve(H, g, tlist, c_ops=c_ops, e_ops=[e.proj()], ntraj=500)

p_me, p_mc = me.expect[0], mc.expect[0]      # excited-state population vs time
print(p_me[-1], p_mc[-1])                    # both approach the steady state (about 0.49 here)
```

The trajectory average agrees with `mesolve` to within its sampling error, a few percent for 500 trajectories.

<figure class="fig">
<svg viewBox="0 0 720 430" role="img" aria-label="Upper: excited population along one quantum trajectory with jumps. Lower: average of 500 trajectories against the master equation">
  <path class="grid" d="M48 184L693 184"/>
  <text class="t2" x="41" y="188" text-anchor="end">0</text>
  <path class="grid" d="M48 109L693 109"/>
  <text class="t2" x="41" y="113" text-anchor="end">0.5</text>
  <path class="grid" d="M48 34L693 34"/>
  <text class="t2" x="41" y="38" text-anchor="end">1</text>
  <path class="axis" d="M48 184L48 188"/>
  <text class="t2" x="48" y="202" text-anchor="middle">0</text>
  <path class="axis" d="M177 184L177 188"/>
  <text class="t2" x="177" y="202" text-anchor="middle">2</text>
  <path class="axis" d="M306 184L306 188"/>
  <text class="t2" x="306" y="202" text-anchor="middle">4</text>
  <path class="axis" d="M435 184L435 188"/>
  <text class="t2" x="435" y="202" text-anchor="middle">6</text>
  <path class="axis" d="M564 184L564 188"/>
  <text class="t2" x="564" y="202" text-anchor="middle">8</text>
  <path class="axis" d="M693 184L693 188"/>
  <text class="t2" x="693" y="202" text-anchor="middle">10</text>
  <path class="axis" d="M48 34V184H693"/>
  <text class="t2" x="14" y="22">one trajectory: excited-state population</text>
  <path class="s2" d="M48 184L50.6 181.7L53.2 174.9L55.7 164.2L58.3 150.3L60.9 134.1L63.5 116.5L66.1 98.4L68.6 81L71.2 65.1L73.8 183.9L76.4 180.4L79 172.6L81.5 161L84.1 146.5L86.7 129.8L89.3 112L91.9 94L94.4 76.8L97 61.5L99.6 48.8L102.2 39.7L104.8 34.8L107.3 34.4L109.9 38.8L112.5 47.8L115.1 60.9L117.7 77.3L120.2 95.9L122.8 115.4L125.4 134.5L128 151.8L130.6 166.1L133.1 176.6L135.7 182.6L138.3 183.9L140.9 180.5L143.5 172.8L146 161.3L148.6 146.8L151.2 130.1L153.8 112.3L156.4 94.3L158.9 77.1L161.5 61.7L164.1 49L166.7 39.9L169.3 34.8L171.8 184L174.4 181.7L177 174.9L179.6 164.2L182.2 150.3L184.7 134.1L187.3 116.5L189.9 98.4L192.5 81L195.1 65.1L197.6 51.7L200.2 41.6L202.8 35.6L205.4 34.1L208 37.3L210.5 45.1L213.1 57.3L215.7 72.9L218.3 91.1L220.9 110.5L223.4 129.8L226 147.7L228.6 162.8L231.2 174.4L233.8 181.5L236.3 184L238.9 181.8L241.5 175.1L244.1 164.5L246.7 150.6L249.2 134.4L251.8 116.8L254.4 98.8L257 81.3L259.6 65.4L262.1 51.9L264.7 41.8L267.3 35.7L269.9 184L272.5 181.1L275 173.8L277.6 162.6L280.2 148.4L282.8 132L285.4 114.2L287.9 96.2L290.5 78.9L293.1 63.2L295.7 50.2L298.3 40.6L300.8 35.2L303.4 34.2L306 38L308.6 46.4L311.2 59L313.7 75.1L316.3 93.5L318.9 183.7L321.5 179.6L324.1 171.3L326.6 159.3L329.2 144.5L331.8 127.6L334.4 109.7L337 91.7L339.5 74.8L342.1 59.7L344.7 47.5L347.3 38.9L349.9 34.5L352.4 34.7L355 39.7L357.6 49.2L360.2 62.8L362.8 79.5L365.3 98.3L367.9 117.8L370.5 136.8L373.1 153.7L375.7 167.6L378.2 177.6L380.8 183L383.4 183.7L386 179.7L388.6 171.5L391.1 159.6L393.7 144.8L396.3 128L398.9 110.1L401.5 92.1L404 75.1L406.6 60L409.2 47.7L411.8 39L414.4 34.5L416.9 34.7L419.5 39.5L422.1 49L424.7 62.5L427.3 79.1L429.8 97.9L432.4 117.4L435 136.4L437.6 153.4L440.2 167.4L442.7 177.4L445.3 182.9L447.9 183.7L450.5 179.9L453.1 171.7L455.6 159.9L458.2 145.1L460.8 128.3L463.4 110.4L466 92.4L468.5 75.4L471.1 60.3L473.7 47.9L476.3 39.1L478.9 34.6L481.4 34.6L484 39.4L486.6 48.8L489.2 62.2L491.8 78.8L494.3 97.5L496.9 117.1L499.5 136L502.1 153.1L504.7 167.2L507.2 177.3L509.8 182.9L512.4 183.8L515 180L517.6 171.9L520.1 160.1L522.7 145.4L525.3 128.6L527.9 110.8L530.5 92.8L533 86.6L535.6 105.8L538.2 125.3L540.8 143.6L543.4 159.5L545.9 172L548.5 180.2L551.1 183.8L553.7 182.7L556.3 177.1L558.8 167.3L561.4 183.7L564 179.6L566.6 171.3L569.2 159.3L571.7 144.5L574.3 127.6L576.9 109.7L579.5 91.7L582.1 74.8L584.6 59.7L587.2 47.5L589.8 38.9L592.4 34.5L595 34.7L597.5 39.7L600.1 49.2L602.7 62.8L605.3 79.5L607.9 98.3L610.4 117.8L613 136.8L615.6 153.7L618.2 167.6L620.8 177.6L623.3 183L625.9 183.7L628.5 179.7L631.1 171.5L633.7 159.6L636.2 144.8L638.8 128L641.4 110.1L644 92.1L646.6 75.1L649.1 60L651.7 47.7L654.3 39L656.9 34.5L659.5 34.7L662 39.5L664.6 49L667.2 62.5L669.8 79.1L672.4 97.9L674.9 117.4L677.5 136.4L680.1 153.4L682.7 167.4L685.3 177.4L687.8 182.9L690.4 183.7L693 179.9"/>
  <path class="edge dash" d="M72.8 34L72.8 184"/>
  <path class="edge dash" d="M171.5 34L171.5 184"/>
  <path class="edge dash" d="M269.2 34L269.2 184"/>
  <path class="edge dash" d="M317.6 34L317.6 184"/>
  <path class="edge dash" d="M532.1 34L532.1 184"/>
  <path class="edge dash" d="M560.1 34L560.1 184"/>
  <path class="grid" d="M48 388L693 388"/>
  <text class="t2" x="41" y="392" text-anchor="end">0</text>
  <path class="grid" d="M48 313L693 313"/>
  <text class="t2" x="41" y="317" text-anchor="end">0.5</text>
  <path class="grid" d="M48 238L693 238"/>
  <text class="t2" x="41" y="242" text-anchor="end">1</text>
  <path class="axis" d="M48 388L48 392"/>
  <text class="t2" x="48" y="406" text-anchor="middle">0</text>
  <path class="axis" d="M177 388L177 392"/>
  <text class="t2" x="177" y="406" text-anchor="middle">2</text>
  <path class="axis" d="M306 388L306 392"/>
  <text class="t2" x="306" y="406" text-anchor="middle">4</text>
  <path class="axis" d="M435 388L435 392"/>
  <text class="t2" x="435" y="406" text-anchor="middle">6</text>
  <path class="axis" d="M564 388L564 392"/>
  <text class="t2" x="564" y="406" text-anchor="middle">8</text>
  <path class="axis" d="M693 388L693 392"/>
  <text class="t2" x="693" y="406" text-anchor="middle">10</text>
  <path class="axis" d="M48 238V388H693"/>
  <text class="t2" x="370.5" y="425" text-anchor="middle">time (Rabi periods)</text>
  <text class="t2" x="14" y="226">average of 500 trajectories (orange) and master equation (blue)</text>
  <path class="s2" d="M48 388L51.2 384.4L54.5 374.1L57.7 358.5L60.9 339.5L64.1 318.7L67.3 298.1L70.6 279.7L73.8 265.4L77 257.7L80.2 252.7L83.5 256.6L86.7 265L89.9 278.4L93.2 294.5L96.4 309.6L99.6 326L102.8 339.7L106 350.2L109.3 357.1L112.5 359.3L115.7 356.7L119 350.2L122.2 340.3L125.4 328.5L128.6 316L131.8 303.7L135.1 292.8L138.3 284.6L141.5 279.3L144.8 278.1L148 281.3L151.2 288L154.4 296L157.7 305L160.9 315.8L164.1 324.3L167.3 331.4L170.6 336.3L173.8 339.6L177 340.1L180.2 337.6L183.4 333.5L186.7 327L189.9 319.9L193.1 312.6L196.4 305.6L199.6 300.1L202.8 296L206 295L209.2 295.3L212.5 295.7L215.7 298L218.9 302.6L222.2 308.1L225.4 313.3L228.6 318.2L231.8 323.6L235.1 326.7L238.3 328.7L241.5 329.7L244.7 328.1L247.9 324.8L251.2 320.6L254.4 316.4L257.6 312.5L260.9 308.5L264.1 304.8L267.3 302.6L270.5 302.5L273.8 302L277 302.9L280.2 304.3L283.4 306.5L286.6 310.5L289.9 313.4L293.1 317L296.3 320L299.6 323.6L302.8 323.6L306 323.6L309.2 323.2L312.4 320.8L315.7 318.1L318.9 316L322.1 312.8L325.4 310.2L328.6 307.5L331.8 306L335 304.2L338.2 303.6L341.5 304.5L344.7 306.9L347.9 309.1L351.1 312.4L354.4 316.2L357.6 318.1L360.8 320.1L364.1 320.9L367.3 320.8L370.5 319.5L373.7 318.3L377 316.7L380.2 315L383.4 312.5L386.6 311L389.9 310.3L393.1 310L396.3 309.6L399.5 308.3L402.8 308.7L406 309.3L409.2 309.6L412.4 311L415.6 312.3L418.9 314.5L422.1 315.6L425.3 317.3L428.6 318.8L431.8 318.5L435 317.2L438.2 315.7L441.5 314.1L444.7 313.2L447.9 311.8L451.1 311.2L454.4 310.4L457.6 309.8L460.8 309.3L464 310.6L467.2 310.7L470.5 312L473.7 312.7L476.9 313.2L480.1 313.4L483.4 313.6L486.6 314L489.8 316L493.1 316.1L496.3 315.9L499.5 316L502.7 316.4L505.9 316.2L509.2 315.6L512.4 314.5L515.6 314.6L518.9 313.3L522.1 312.5L525.3 310.8L528.5 310.5L531.8 309.5L535 309.4L538.2 308.9L541.4 309L544.6 311.3L547.9 311.1L551.1 313.7L554.3 315L557.5 315.1L560.8 317.2L564 317.8L567.2 317.5L570.5 318L573.7 317.3L576.9 316.5L580.1 315L583.4 314L586.6 313.3L589.8 312.2L593 310.9L596.2 311L599.5 310.3L602.7 310.7L605.9 311.5L609.2 311.6L612.4 312.8L615.6 313.2L618.8 313.6L622 313.6L625.3 314.6L628.5 315.8L631.7 315.7L635 314.8L638.2 314.2L641.4 313.6L644.6 312.6L647.9 311.8L651.1 312.4L654.3 311.9L657.5 313.3L660.8 313.5L664 314.2L667.2 313.9L670.4 312.8L673.7 312L676.9 311.8L680.1 312.4L683.3 314.4L686.5 314.2L689.8 314.1L693 313.4"/>
  <path class="s1" d="M48 388L51.2 384.4L54.5 374.1L57.7 358.5L60.9 339.3L64.1 318.4L67.3 298.1L70.6 280.2L73.8 266.3L77 257.6L80.2 254.6L83.5 257.5L86.7 265.6L89.9 277.9L93.2 293.1L96.4 309.5L99.6 325.5L102.8 339.7L106 350.6L109.3 357.5L112.5 359.8L115.7 357.6L119 351.2L122.2 341.5L125.4 329.5L128.6 316.5L131.8 303.9L135.1 292.7L138.3 284.1L141.5 278.7L144.8 276.9L148 278.6L151.2 283.7L154.4 291.3L157.7 300.8L160.9 311L164.1 320.9L167.3 329.7L170.6 336.5L173.8 340.8L177 342.3L180.2 340.9L183.4 336.9L186.7 330.9L189.9 323.4L193.1 315.4L196.4 307.5L199.6 300.6L202.8 295.2L206 291.8L209.2 290.7L212.5 291.8L215.7 294.9L218.9 299.7L222.2 305.5L225.4 311.9L228.6 318.1L231.8 323.6L235.1 327.8L238.3 330.5L241.5 331.4L244.7 330.5L247.9 328L251.2 324.3L254.4 319.6L257.6 314.6L260.9 309.7L264.1 305.4L267.3 302.1L270.5 300L273.8 299.3L277 300L280.2 301.9L283.4 304.9L286.6 308.5L289.9 312.5L293.1 316.3L296.3 319.7L299.6 322.4L302.8 324L306 324.6L309.2 324L312.4 322.5L315.7 320.2L318.9 317.3L322.1 314.2L325.4 311.1L328.6 308.5L331.8 306.4L335 305.1L338.2 304.6L341.5 305.1L344.7 306.3L347.9 308.1L351.1 310.4L354.4 312.8L357.6 315.2L360.8 317.3L364.1 319L367.3 320L370.5 320.4L373.7 320L377 319.1L380.2 317.6L383.4 315.8L386.6 313.9L389.9 312L393.1 310.3L396.3 309L399.5 308.2L402.8 308L406 308.2L409.2 309L412.4 310.1L415.6 311.5L418.9 313.1L422.1 314.5L425.3 315.9L428.6 316.9L431.8 317.5L435 317.7L438.2 317.5L441.5 316.9L444.7 316L447.9 314.9L451.1 313.7L454.4 312.5L457.6 311.5L460.8 310.7L464 310.2L467.2 310L470.5 310.2L473.7 310.7L476.9 311.4L480.1 312.2L483.4 313.2L486.6 314.1L489.8 314.9L493.1 315.6L496.3 316L499.5 316.1L502.7 316L505.9 315.6L509.2 315L512.4 314.4L515.6 313.6L518.9 312.9L522.1 312.2L525.3 311.7L528.5 311.4L531.8 311.3L535 311.4L538.2 311.7L541.4 312.1L544.6 312.7L547.9 313.3L551.1 313.9L554.3 314.4L557.5 314.8L560.8 315L564 315.1L567.2 315L570.5 314.8L573.7 314.4L576.9 314L580.1 313.5L583.4 313.1L586.6 312.7L589.8 312.4L593 312.2L596.2 312.1L599.5 312.2L602.7 312.4L605.9 312.6L609.2 313L612.4 313.3L615.6 313.7L618.8 314L622 314.3L625.3 314.4L628.5 314.5L631.7 314.4L635 314.3L638.2 314.1L641.4 313.8L644.6 313.5L647.9 313.2L651.1 313L654.3 312.8L657.5 312.6L660.8 312.6L664 312.6L667.2 312.8L670.4 312.9L673.7 313.1L676.9 313.4L680.1 313.6L683.3 313.8L686.5 313.9L689.8 314L693 314.1"/>
</svg>
<figcaption>The driven, damped qubit of the worked example, simulated both ways. Along one trajectory the oscillation never damps; random jumps (dashed) reset the state or flip its phase. Averaging runs that have lost step with one another produces the decay that the master equation describes.</figcaption>
</figure>

Neither picture is more fundamental for predicting averages. The trajectory picture earns its keep twice: it needs vectors of length $D$ rather than matrices of size $D^2$, and it describes what an experimenter who watches the emitted photons actually sees in one run.

## Choosing a Method

| Method | Best for | Cost and limits | Approximation |
|---|---|---|---|
| Grid / basis set | 1–3 particles in continuous space | $n^D$ points; impractical beyond a few degrees of freedom | Discretization, controllable |
| Exact diagonalization | Small lattices; full spectra; benchmarks | Exponential in $N$; about 48 spin-1/2 sites at the frontier | None beyond finite size |
| DMRG / MPS | 1D and quasi-1D ground states and low-lying states; strongly correlated chemistry | Polynomial in $N$; exponential in cylinder width | Truncation, controlled by discarded weight |
| TEBD / TDVP | 1D real-time dynamics | Fails once entanglement has grown (typically linear in time after a quench) | Truncation per step |
| PEPS and 2D networks | 2D ground states | High polynomial cost in $\chi$; approximate contraction | Truncation and contraction error |
| QMC (SSE, PIMC, DMC) | Large sign-free systems in any dimension; finite temperature | Statistical error $\propto 1/\sqrt{N_{\text{samples}}}$; sign problem | Statistical; fixed-node bias for fermions |
| Neural-network VMC | Frustrated and 2D systems, continuum electrons | Optimization cost; no a-priori accuracy guarantee | Variational |
| Time propagation (split-operator, Krylov) | Real- and imaginary-time dynamics, driven and open systems | One sparse matrix–vector product per Krylov vector | Trotter or Krylov error, controllable |

## Software

| Package | Language | Focus |
|---|---|---|
| [QuTiP](https://qutip.org/) | Python | Closed and open system dynamics, master equations, trajectories, Floquet |
| [QuSpin](https://quspin.github.io/QuSpin/) | Python | Exact diagonalization and dynamics of spin, boson and fermion lattice models with symmetries |
| [ITensor](https://itensor.org/) | Julia | Tensor networks: DMRG, TDVP, general tensor algebra |
| [TeNPy](https://github.com/tenpy/tenpy) | Python | MPS algorithms: DMRG, TEBD, TDVP, infinite-system variants |
| [quimb](https://github.com/jcmgray/quimb) | Python | Tensor networks, including arbitrary-geometry contraction and quantum-circuit simulation |
| [NetKet](https://www.netket.org/) | Python (JAX) | Neural-network quantum states and VMC |

## Further Reading

- U. Schollwöck, "The density-matrix renormalization group in the age of matrix product states," *Ann. Phys.* 326, 96 (2011), [arXiv:1008.3477](https://arxiv.org/abs/1008.3477).
- J. Eisert, M. Cramer and M. B. Plenio, "Area laws for the entanglement entropy," *Rev. Mod. Phys.* 82, 277 (2010), [arXiv:0808.3773](https://arxiv.org/abs/0808.3773).
- J. I. Cirac, D. Pérez-García, N. Schuch and F. Verstraete, "Matrix product states and projected entangled pair states: concepts, symmetries, theorems," *Rev. Mod. Phys.* 93, 045003 (2021), [arXiv:2011.12127](https://arxiv.org/abs/2011.12127).
- F. Becca and S. Sorella, *Quantum Monte Carlo Approaches for Correlated Systems* (Cambridge, 2017).
- M. Troyer and U.-J. Wiese, "Computational complexity and fundamental limitations to fermionic quantum Monte Carlo simulations," *Phys. Rev. Lett.* 94, 170201 (2005).
- G. Carleo and M. Troyer, "Solving the quantum many-body problem with artificial neural networks," *Science* 355, 602 (2017).
- A. J. Daley, "Quantum trajectories and open many-body quantum systems," *Adv. Phys.* 63, 77 (2014).

## See also

- [Advanced Formalism](qm-advanced-formalism.html): density matrices, the Lindblad equation and the imaginary-time path integral used here.
- [Research Frontiers](qm-research-frontiers.html): what these methods are being used to find out.
- [Computational Physics: Quantum Methods](../computational-physics/quantum-methods.html): wave-packet propagation and density functional theory.
- [Qubits to Hardware](../../technology/quantumcomputing.html): the machines meant to take over where these methods stop.
