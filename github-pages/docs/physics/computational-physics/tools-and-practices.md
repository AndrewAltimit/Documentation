---
layout: docs
title: "Computational Physics: Visualization, Libraries & Best Practices"
description: "The software side of simulation: the Python stack, reproducible runs, storage and plots, and how to test a code until its output can be trusted."
permalink: /docs/physics/computational-physics/tools-and-practices.html
---

A simulation is a piece of software before it is a piece of physics. This page covers the parts that are the same whatever you simulate: choosing libraries, making runs repeatable, storing and plotting results, a few standard analysis routines, and testing a code until its output deserves belief. If you read one section, read [Verification and validation](#verification-and-validation).

## The scientific Python stack

Most computational physics is written in Python on top of compiled libraries. Python decides what to do, and optimized C, C++, Fortran and GPU kernels do the arithmetic.

<figure class="fig">
<svg viewBox="0 0 720 262" role="img" aria-label="Layers of the scientific Python stack from user scripts down to compiled libraries">
  <text class="th" x="112" y="37" text-anchor="end">Your model</text>
  <rect class="hot" x="124" y="14" width="590" height="36" rx="5"/>
  <text x="419" y="37" text-anchor="middle">simulation and analysis scripts</text>
  <text class="th" x="112" y="87" text-anchor="end">Domain libraries</text>
  <rect class="w1" x="124" y="64" width="73.2" height="36" rx="5"/>
  <text x="160.585" y="87" text-anchor="middle">QuTiP</text>
  <rect class="w1" x="203.2" y="64" width="62.7" height="36" rx="5"/>
  <text x="234.528" y="87" text-anchor="middle">ASE</text>
  <rect class="w1" x="271.9" y="64" width="73.2" height="36" rx="5"/>
  <text x="308.472" y="87" text-anchor="middle">PySCF</text>
  <rect class="w1" x="351.1" y="64" width="104.5" height="36" rx="5"/>
  <text x="403.321" y="87" text-anchor="middle">MDAnalysis</text>
  <rect class="w1" x="461.6" y="64" width="88.8" height="36" rx="5"/>
  <text x="506.009" y="87" text-anchor="middle">DOLFINx</text>
  <rect class="w1" x="556.4" y="64" width="73.2" height="36" rx="5"/>
  <text x="593.019" y="87" text-anchor="middle">NetKet</text>
  <rect class="w1" x="635.6" y="64" width="78.4" height="36" rx="5"/>
  <text x="674.802" y="87" text-anchor="middle">PyVista</text>
  <text class="th" x="112" y="137" text-anchor="end">Accelerators</text>
  <rect class="w2" x="124" y="114" width="186" height="36" rx="5"/>
  <text x="216.983" y="137" text-anchor="middle">Numba: compile loops</text>
  <rect class="w2" x="316" y="114" width="226.2" height="36" rx="5"/>
  <text x="429.052" y="137" text-anchor="middle">JAX, PyTorch: gradients, GPU</text>
  <rect class="w2" x="548.1" y="114" width="165.9" height="36" rx="5"/>
  <text x="631.07" y="137" text-anchor="middle">CuPy: NumPy on GPU</text>
  <text class="th" x="112" y="187" text-anchor="end">Core numerics</text>
  <rect class="w3" x="124" y="164" width="145.4" height="36" rx="5"/>
  <text x="196.712" y="187" text-anchor="middle">NumPy: arrays</text>
  <rect class="w3" x="275.4" y="164" width="150.3" height="36" rx="5"/>
  <text x="350.559" y="187" text-anchor="middle">SciPy: algorithms</text>
  <rect class="w3" x="431.7" y="164" width="140.6" height="36" rx="5"/>
  <text x="501.983" y="187" text-anchor="middle">Matplotlib: plots</text>
  <rect class="w3" x="578.3" y="164" width="135.7" height="36" rx="5"/>
  <text x="646.136" y="187" text-anchor="middle">h5py, Zarr: files</text>
  <text class="th" x="112" y="237" text-anchor="end">Compiled code</text>
  <rect class="box" x="124" y="214" width="128.2" height="36" rx="5"/>
  <text x="188.12" y="237" text-anchor="middle">BLAS, LAPACK</text>
  <rect class="box" x="258.2" y="214" width="61.6" height="36" rx="5"/>
  <text x="289.019" y="237" text-anchor="middle">FFT</text>
  <rect class="box" x="325.8" y="214" width="66.7" height="36" rx="5"/>
  <text x="359.139" y="237" text-anchor="middle">HDF5</text>
  <rect class="box" x="398.5" y="214" width="56.4" height="36" rx="5"/>
  <text x="426.694" y="237" text-anchor="middle">MPI</text>
  <rect class="box" x="460.9" y="214" width="71.8" height="36" rx="5"/>
  <text x="496.815" y="237" text-anchor="middle">PETSc</text>
  <rect class="box" x="538.7" y="214" width="112.9" height="36" rx="5"/>
  <text x="595.148" y="237" text-anchor="middle">CUDA, ROCm</text>
  <rect class="box" x="657.6" y="214" width="56.4" height="36" rx="5"/>
  <text x="685.787" y="237" text-anchor="middle">VTK</text>
</svg>
<figcaption>Each layer calls the ones below it. Python code at the top decides what to compute; almost all of the arithmetic happens in the bottom layer. NumPy’s array layout is the shared language that lets the middle layers exchange data without copying.</figcaption>
</figure>

| Library | Role | Notes |
|---|---|---|
| **NumPy** | N-dimensional arrays, vectorized math, FFT, random numbers | NumPy 2.x (since 2024) changed scalar type promotion (NEP 50) and removed old aliases such as `np.float_` and `np.Inf`. Use `np.random.default_rng()`, not the legacy `np.random.seed` API |
| **SciPy** | Integration (`solve_ivp`), optimization, sparse matrices and solvers, special functions, signal processing, `scipy.stats.qmc` | Sparse **arrays** (`csr_array`) are the recommended interface over the older `csr_matrix` |
| **SymPy** | Symbolic algebra, derivations, code generation | Useful for deriving Jacobians and checking series expansions |
| **Numba** | JIT-compiles numerical Python loops to machine code | Best for loop-heavy kernels that do not vectorize well |
| **JAX** | NumPy-like API with `jit`, `grad`, `vmap`, and GPU/TPU back ends | The basis of differentiable simulation (JAX-MD, NetKet) |
| **CuPy** | Near drop-in NumPy/SciPy replacement on NVIDIA and AMD GPUs | Custom kernels via `RawKernel` or `ElementwiseKernel` |
| **Matplotlib** | Publication-quality 2D plots and animation | The reference plotting library |

As of December 2026 the current releases are NumPy 2.5, SciPy 1.18, and Matplotlib 3.11. NumPy and SciPy now require Python 3.12 or newer.

## Environments and reproducibility

A result you cannot regenerate is not a result. Package versions, compiler flags, BLAS back ends, and random seeds all change numerical output, sometimes only in the last bits and sometimes a great deal.

- **Pin environments with a lockfile.** [uv](https://docs.astral.sh/uv/) (`uv lock`, `uv sync`) is fast and PyPI-native. [pixi](https://pixi.sh/) or conda/mamba with conda-forge handle compiled non-Python dependencies (MPI, HDF5, CUDA toolkits, Fortran codes). Commit the lockfile alongside the code.
- **Containerize for clusters.** Apptainer (formerly Singularity) is the standard container runtime on HPC systems, where Docker is usually not allowed. Build the image from the same lockfile.
- **Record provenance with every output.** Store the code version (git commit), parameters, library versions, and seeds in the output file's metadata. Workflow managers such as Snakemake, Nextflow, and signac automate this for parameter sweeps.
- **Seed deliberately, especially in parallel.** Give every worker an *independent* stream derived from one root seed. Reusing the same seed on every MPI rank silently correlates all the replicas.

```python
import numpy as np

root = np.random.SeedSequence(20261222)            # log this number with the results
streams = [np.random.default_rng(s) for s in root.spawn(64)]   # 64 independent workers
```

Bitwise reproducibility across hardware is generally not achievable. Floating-point reductions on GPUs and multithreaded BLAS change summation order. The realistic goal is **statistical reproducibility**: results that agree within the stated error bars.

## Performance

Profile before you optimize. Most programs spend nearly all of their time in a small fraction of the code.

| Tool | Measures |
|---|---|
| `cProfile` + snakeviz | Function-level time |
| `line_profiler` | Line-by-line time in chosen functions |
| py-spy | Sampling profiler; attaches to running processes with no code changes |
| Scalene | CPU, GPU, and memory, separating Python time from native time |
| NVIDIA Nsight Systems / Compute | GPU timelines and kernel-level metrics |

Improve in this order: a **better algorithm** first (a neighbour list instead of all pairs), then **vectorize** with NumPy, then **compile** hot loops with Numba or JAX, and only then **parallelize** or move to the GPU. Numba suits kernels with data-dependent loops, such as a pairwise potential with a cutoff:

```python
import numpy as np
from numba import njit, prange

@njit(parallel=True, fastmath=True)
def lj_energy(pos, box, rc=2.5):
    """Total Lennard-Jones energy with minimum image and cutoff (reduced units)."""
    n = pos.shape[0]
    rc2 = rc * rc
    energy = 0.0
    for i in prange(n):                     # outer loop split across threads
        for j in range(i + 1, n):
            r2 = 0.0
            for k in range(3):
                d = pos[i, k] - pos[j, k]
                d -= box * np.round(d / box)
                r2 += d * d
            if r2 < rc2:
                inv6 = 1.0 / (r2 * r2 * r2)
                energy += 4.0 * (inv6 * inv6 - inv6)   # Numba recognizes the reduction
    return energy
```

JAX takes a different approach. You write the *energy*, and automatic differentiation gives exact forces. The same function can be compiled for CPU, GPU, or TPU:

```python
import jax
import jax.numpy as jnp

def lj_energy(pos, box, rc=2.5):
    n = len(pos)
    d = pos[:, None, :] - pos[None, :, :]
    d = d - box * jnp.round(d / box)
    r2 = jnp.sum(d**2, axis=-1) + jnp.eye(n)       # avoid r = 0 on the diagonal: keeps grads finite
    inv6 = jnp.where((r2 < rc**2) & ~jnp.eye(n, dtype=bool), r2**-3, 0.0)
    return 0.5 * jnp.sum(4.0 * (inv6**2 - inv6))

forces = jax.jit(jax.grad(lambda p, box: -lj_energy(p, box)))   # F = -dE/dr
```

For MPI, CUDA kernels, the roofline model, and scaling analysis, see [Parallel & High-Performance Computing](hpc-and-ml.html).

## Data storage and I/O

Simulation output quickly outgrows text files. Use a self-describing binary format that stores metadata and units next to the arrays.

| Format | Python interface | Strengths |
|---|---|---|
| **HDF5** | h5py, PyTables | Hierarchical, chunked, compressed; parallel I/O via MPI-IO; the de facto standard for simulation output |
| **NetCDF-4** | netCDF4, xarray | HDF5 underneath plus conventions (CF) for labelled geophysical grids |
| **Zarr** (v3) | zarr, xarray | Chunked arrays as separate objects; well suited to cloud object storage and parallel writes |
| **ADIOS2** | adios2 | High-throughput I/O and in-situ streaming at extreme scale |
| **Parquet / Arrow** | pandas, polars, pyarrow | Columnar tables (event lists, parameter sweeps) |

[xarray](https://xarray.dev/) wraps these formats with *named* dimensions and coordinates (`temperature.sel(time=..., x=...)`), which removes a whole class of axis-order bugs. A minimal HDF5 layout with chunking and metadata:

```python
import h5py
import numpy as np

traj = np.zeros((1000, 256, 3), dtype=np.float32)          # (frames, atoms, xyz)
with h5py.File("run_0001.h5", "w") as f:
    pos = f.create_dataset("positions", data=traj, chunks=(1, 256, 3),
                           compression="gzip", compression_opts=4)
    pos.attrs["units"] = "sigma"
    f.attrs.update({"dt": 0.005, "temperature": 1.5, "git_commit": "abc1234"})

with h5py.File("run_0001.h5", "r") as f:
    frame = f["positions"][42]                               # reads one chunk only
```

Choose the chunk shape to match how the data will be read. The writer has to buffer a block of frames for the second layout below, and the reader gains a factor of 16.

<figure class="fig">
<svg viewBox="0 0 720 270" role="img" aria-label="Two chunk layouts of a trajectory and the chunks touched when reading one atom’s history">
  <text class="th" x="190" y="22" text-anchor="middle">one frame per chunk</text>
  <rect class="box" x="50" y="36" width="280" height="160"/>
  <rect class="w2" x="51" y="37" width="18" height="158"/>
  <rect class="w2" x="71" y="37" width="18" height="158"/>
  <rect class="w2" x="91" y="37" width="18" height="158"/>
  <rect class="w2" x="111" y="37" width="18" height="158"/>
  <rect class="w2" x="131" y="37" width="18" height="158"/>
  <rect class="w2" x="151" y="37" width="18" height="158"/>
  <rect class="w2" x="171" y="37" width="18" height="158"/>
  <rect class="w2" x="191" y="37" width="18" height="158"/>
  <rect class="w2" x="211" y="37" width="18" height="158"/>
  <rect class="w2" x="231" y="37" width="18" height="158"/>
  <rect class="w2" x="251" y="37" width="18" height="158"/>
  <rect class="w2" x="271" y="37" width="18" height="158"/>
  <rect class="w2" x="291" y="37" width="18" height="158"/>
  <rect class="w2" x="311" y="37" width="18" height="158"/>
  <rect class="f1" x="54" y="102" width="272" height="8" rx="4"/>
  <text class="t2" x="190" y="214" text-anchor="middle">time: 1,000 frames →</text>
  <text x="190" y="240" text-anchor="middle">reads all 1,000 chunks: 3.1 MB</text>
  <text class="t2" x="190" y="258" text-anchor="middle">for 12 kB of data</text>
  <text class="th" x="550" y="22" text-anchor="middle">100 frames × 16 atoms per chunk</text>
  <rect class="box" x="410" y="36" width="280" height="160"/>
  <rect class="box" x="411" y="37" width="138" height="38"/>
  <rect class="w2" x="411" y="77" width="138" height="38"/>
  <rect class="box" x="411" y="117" width="138" height="38"/>
  <rect class="box" x="411" y="157" width="138" height="38"/>
  <rect class="box" x="551" y="37" width="138" height="38"/>
  <rect class="w2" x="551" y="77" width="138" height="38"/>
  <rect class="box" x="551" y="117" width="138" height="38"/>
  <rect class="box" x="551" y="157" width="138" height="38"/>
  <rect class="f1" x="414" y="102" width="272" height="8" rx="4"/>
  <text class="t2" x="550" y="214" text-anchor="middle">time: 1,000 frames →</text>
  <text x="550" y="240" text-anchor="middle">reads 10 chunks: 192 kB</text>
  <text class="t2" x="550" y="258" text-anchor="middle">for the same 12 kB</text>
  <text class="t2" transform="translate(38 116) rotate(-90)" text-anchor="middle">atoms</text>
  <text class="t2" transform="translate(398 116) rotate(-90)" text-anchor="middle">atoms</text>
</svg>
<figcaption>Reading one atom’s path (blue bar) from the 1,000 × 256 × 3 array in the listing. HDF5 and Zarr read and decompress whole chunks (orange). With one frame per chunk, that means the entire file. With blocks of 100 frames by 16 atoms it is a sixteenth of it, and reading one full frame then costs 16 chunks instead of one. Drawn with fewer cells than the real array.</figcaption>
</figure>

## Visualization

### Principles

- **Use perceptually uniform colormaps.** `viridis`, `cividis`, `magma`, and `inferno` have monotonic lightness, so equal steps in data look like equal steps in colour. Rainbow maps such as `jet` create false boundaries and hide real ones.
- **Match the colormap to the data.** Sequential maps suit magnitudes. Diverging maps (`RdBu`, `coolwarm`) centred on zero suit signed quantities such as vorticity or magnetization. Cyclic maps (`twilight`) suit angles, including the phase of a wavefunction.
- **Use log scales for data spanning decades.** Use `semilogy` for spectra and convergence plots and `loglog` for power laws. The slope of a log–log convergence plot is the order of accuracy.
- **Label units and show uncertainty.** Every axis gets a quantity and a unit. Every Monte Carlo point gets an error bar.
- **Plot the conserved quantities.** An energy-versus-time panel next to every dynamics plot catches integrator and time-step problems immediately.

<figure class="fig fig--small">
<svg viewBox="0 0 620 298" role="img" aria-label="Lightness against data value for the viridis, jet and grey colormaps">
  <path class="grid" d="M60 250H560"/>
  <text class="t2" x="53" y="254" text-anchor="end">0</text>
  <path class="grid" d="M60 196H560"/>
  <text class="t2" x="53" y="200" text-anchor="end">25</text>
  <path class="grid" d="M60 142H560"/>
  <text class="t2" x="53" y="146" text-anchor="end">50</text>
  <path class="grid" d="M60 88H560"/>
  <text class="t2" x="53" y="92" text-anchor="end">75</text>
  <path class="grid" d="M60 34H560"/>
  <text class="t2" x="53" y="38" text-anchor="end">100</text>
  <path class="grid" d="M60 34V250"/>
  <text class="t2" x="60" y="267" text-anchor="middle">0</text>
  <path class="grid" d="M185 34V250"/>
  <text class="t2" x="185" y="267" text-anchor="middle">0.25</text>
  <path class="grid" d="M310 34V250"/>
  <text class="t2" x="310" y="267" text-anchor="middle">0.5</text>
  <path class="grid" d="M435 34V250"/>
  <text class="t2" x="435" y="267" text-anchor="middle">0.75</text>
  <path class="grid" d="M560 34V250"/>
  <text class="t2" x="560" y="267" text-anchor="middle">1</text>
  <path class="axis" d="M60 34V250H560"/>
  <text class="t2" x="310" y="286" text-anchor="middle">data value (scaled)</text>
  <text class="t2" x="60" y="24">lightness L*</text>
  <path class="s1" d="M60 217.7L130.6 191.7L199.2 168.4L426.7 95.5L560 53.7"/>
  <path class="s2" d="M60 222.1L85.5 202.1L114.9 180.3L122.7 180.2L130.6 178.4L136.5 176.3L140.4 174.3L146.3 170.7L156.1 163L167.8 151.5L181.6 136.2L199.2 114.7L230.6 74.9L246.3 56.2L248.2 54.8L265.9 55.7L281.6 55.9L299.2 55.4L314.9 54.3L330.6 52.5L346.3 50.1L362 47L379.6 42.9L389.4 50.3L414.9 76L432.5 92.6L444.3 102.8L456.1 111.9L469.8 121L481.6 127.1L493.3 131.4L505.1 134.1L514.9 145.3L542.4 175L560 195.1"/>
  <path class="s3 dash" d="M60 250L83.5 242.8L97.3 237.3L146.3 211.1L193.3 187.7L248.2 162L311 134.3L365.9 111L426.7 86.1L491.4 60.4L560 34"/>
  <text x="545" y="85.8" text-anchor="end">viridis</text>
  <text x="142" y="163.9" text-anchor="end">jet</text>
  <text x="172" y="218.8" text-anchor="start">grey</text>
</svg>
<figcaption>CIE lightness along three Matplotlib colormaps. Viridis brightens at a nearly constant rate, so equal data steps look equal. Jet rises, plateaus and falls again: its bright band in the middle looks like a ridge that is not in the data, and its two ends look alike when printed in grey.</figcaption>
</figure>

A typical diagnostic figure for an oscillator shows the phase portrait next to the relative energy error on a log scale:

```python
import numpy as np
import matplotlib.pyplot as plt

def leapfrog(x, v, dt, n):                                # symplectic, for H = (v^2 + x^2)/2
    xs, vs = np.empty(n), np.empty(n)
    for i in range(n):
        v -= 0.5 * dt * x
        x += dt * v
        v -= 0.5 * dt * x
        xs[i], vs[i] = x, v
    return xs, vs

def euler(x, v, dt, n):                                   # non-symplectic, for contrast
    xs, vs = np.empty(n), np.empty(n)
    for i in range(n):
        x, v = x + dt * v, v - dt * x
        xs[i], vs[i] = x, v
    return xs, vs

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
for name, method in [("leapfrog", leapfrog), ("explicit Euler", euler)]:
    x, v = method(1.0, 0.0, dt=0.05, n=2000)
    E = 0.5 * (x**2 + v**2)
    ax1.plot(x, v, lw=0.8, label=name)
    ax2.semilogy(np.arange(len(E)) * 0.05, np.abs(E - 0.5) / 0.5, label=name)
ax1.set(xlabel="position $x$", ylabel="velocity $v$", title="Phase portrait", aspect="equal")
ax2.set(xlabel="time", ylabel="relative energy error", title="Energy conservation")
ax1.legend()
fig.savefig("diagnostics.png", dpi=200)
```

Explicit Euler spirals outward and its energy error grows without bound. Leapfrog's error stays bounded below $10^{-3}$ and oscillates, which is the signature of a symplectic integrator.

For time-dependent fields, `matplotlib.animation.FuncAnimation` with `blit=True` updates only the changed artists, and `ani.save("field.mp4")` writes video through ffmpeg.

### Tools by task

| Task | Tools |
|---|---|
| 2D plots, publication figures | Matplotlib (with `layout="constrained"`), seaborn for statistical plots |
| Interactive exploration in notebooks | Plotly, Bokeh, HoloViews/hvPlot |
| 3D fields, meshes, isosurfaces | [PyVista](https://pyvista.org/) (Pythonic VTK), ParaView and VisIt (large and parallel data) |
| Particles and molecular trajectories | OVITO, VMD, nglview (in Jupyter) |
| Very large simulations | In-situ visualization (ParaView Catalyst, Ascent) so full data never has to be written to disk |

## Analysis toolkit

Two routines come up in almost every analysis. Written as plain loops they are far too slow; these forms use FFTs and array operations. A third, the largest Lyapunov exponent, is explained under [Lyapunov exponents](../classical-mechanics/chaos-and-computational.html#lyapunov-exponents), with code in the double-pendulum example on the same page.

### Autocorrelation and power spectrum

The autocorrelation function $C(t) = \langle A(0) A(t) \rangle$ describes memory in a time series. It gives transport coefficients through Green–Kubo relations and the statistical efficiency of Monte Carlo chains. By the Wiener–Khinchin theorem it is the inverse Fourier transform of the power spectrum, so an FFT computes it in $O(N \log N)$:

```python
import numpy as np
from scipy import signal

def autocorrelation(a):
    """Normalized autocorrelation via FFT, O(N log N)."""
    a = np.asarray(a, float) - np.mean(a)
    n = len(a)
    spec = np.fft.rfft(a, n=2 * n)                 # zero-pad to avoid circular wrap-around
    acf = np.fft.irfft(spec * np.conj(spec))[:n]
    return acf / acf[0]

def power_spectrum(a, dt):
    """Welch's method: averaged, windowed periodograms (lower variance than one FFT)."""
    return signal.welch(a, fs=1.0 / dt, nperseg=min(len(a), 4096))
```

Error bars on means of correlated data need the integrated autocorrelation time; see [error analysis for MCMC](monte-carlo-and-md.html#error-analysis-for-correlated-samples).

### Static structure factor

For $N$ particles, $S(\mathbf{k}) = \frac{1}{N} \left\lvert \sum_j e^{i \mathbf{k} \cdot \mathbf{r}_j} \right\rvert^2$ is what X-ray and neutron scattering measure. It is the Fourier-space partner of the radial distribution function $g(r)$. In a periodic box of side $L$, only wavevectors $\mathbf{k} = 2\pi \mathbf{n}/L$ with integer $\mathbf{n}$ are valid.

```python
def structure_factor(positions, k_vectors):
    """S(k) for each row of k_vectors; positions (N, 3), k_vectors (M, 3)."""
    rho_k = np.exp(1j * positions @ k_vectors.T).sum(axis=0)     # (M,)
    return np.abs(rho_k) ** 2 / len(positions)
```

## Domain libraries

| Domain | Library | What it provides |
|---|---|---|
| Open quantum systems | [QuTiP](https://qutip.org/) 5 | States, operators, master and stochastic equations, optimal control |
| Many-body quantum | NetKet, QuSpin, TeNPy, ITensor | Neural quantum states, exact diagonalization, tensor networks |
| Electronic structure | PySCF, GPAW, Quantum ESPRESSO, CP2K, VASP | DFT and wavefunction methods (see [Quantum Methods](quantum-methods.html#density-functional-theory-dft)) |
| Atomistic workflows | [ASE](https://ase-lib.org/), pymatgen | Structure building, calculators, optimizers, MD, and a common interface to ML potentials |
| Molecular dynamics | LAMMPS, GROMACS, OpenMM, JAX-MD | Production MD engines (see [MD software](monte-carlo-and-md.html#production-md-software)) |
| Trajectory analysis | MDAnalysis, MDTraj | Selections, RDFs, RMSD, hydrogen bonds, diffusion |
| PDEs | FEniCSx (DOLFINx), Firedrake, deal.II, Dedalus, PETSc/petsc4py | Finite elements, spectral methods, scalable solvers (see the [DOLFINx example](fem-and-cfd.html#fem-in-production-fenicsx)) |
| Differential equations in Julia | DifferentialEquations.jl | Very broad ODE/SDE/DAE solver suite; Julia is a strong alternative to Python for new numerical code |

### QuTiP: a damped harmonic oscillator

QuTiP 5 (2024) rewrote the internals around a pluggable data layer (dense, sparse CSR, and GPU back ends) and a unified solver interface. In current releases, `e_ops` and `options` are keyword-only arguments. A coherent state in a lossy cavity, with $\langle n \rangle(t) = \lvert\alpha\rvert^2 e^{-\kappa t}$:

```python
import numpy as np
import qutip as qt

N = 20                                           # Fock-space truncation
a = qt.destroy(N)
H = a.dag() * a                                  # harmonic oscillator, hbar*omega = 1
psi0 = qt.coherent(N, 2.0)                       # |alpha = 2>, <n> = 4
times = np.linspace(0, 10, 200)
kappa = 0.1                                      # photon-loss rate

result = qt.mesolve(H, psi0, times, c_ops=[np.sqrt(kappa) * a], e_ops=[a.dag() * a])
n_t = result.expect[0]                           # n_t[-1] ~ 4 exp(-1) = 1.47
```

### MDAnalysis: radial distribution function

```python
import MDAnalysis as mda
from MDAnalysis.analysis import rdf

u = mda.Universe("topology.pdb", "trajectory.dcd")
oxygen = u.select_atoms("name OW")
g = rdf.InterRDF(oxygen, oxygen, nbins=150, range=(0.0, 12.0), exclusion_block=(1, 1))
g.run()
r, g_r = g.results.bins, g.results.rdf           # results live under .results since 2.0
```

## Verification and validation

Trusting a simulation takes two separate questions, and they are often confused:

- **Verification**: *are we solving the equations right?* Does the code solve its mathematical model to the claimed accuracy?
- **Validation**: *are we solving the right equations?* Does the model describe reality well enough for the intended use?

For example, a flow solver that reproduces an exact pipe-flow solution at second order is verified. Whether its turbulence model predicts the drag of a real car is validation.

Verification must come first. Comparing an unverified code against experiment can hide a bug behind a cancelling modelling error.

```mermaid
flowchart LR
    M["Mathematical model"] --> C["Code"]
    C --> VE["Verification<br/>(convergence order, manufactured solutions,<br/>conservation, known limits)"]
    VE --> S["Simulation with error estimates"]
    S --> VA["Validation<br/>(compare with experiment or<br/>higher-level theory)"]
    VA --> P["Prediction with<br/>uncertainty quantification"]
    VA -.->|"model inadequate"| M
    VE -.->|"bug or wrong order"| C
```

### Verification checklist

The strongest single test is cheap: refine the grid and measure the slope.

<figure class="fig fig--small">
<svg viewBox="0 0 620 298" role="img" aria-label="Maximum error against grid spacing for a correct code and one with a first-order boundary condition">
  <path class="grid" d="M60 219.1H560"/>
  <text class="t2" x="53" y="223.1" text-anchor="end">10⁻⁶</text>
  <path class="grid" d="M60 157.4H560"/>
  <text class="t2" x="53" y="161.4" text-anchor="end">10⁻⁴</text>
  <path class="grid" d="M60 95.7H560"/>
  <text class="t2" x="53" y="99.7" text-anchor="end">10⁻²</text>
  <path class="grid" d="M60 34H560"/>
  <text class="t2" x="53" y="38" text-anchor="end">1</text>
  <path class="grid" d="M92.7 34V250"/>
  <text class="t2" x="92.7" y="267" text-anchor="middle">1/512</text>
  <path class="grid" d="M237.8 34V250"/>
  <text class="t2" x="237.8" y="267" text-anchor="middle">1/128</text>
  <path class="grid" d="M382.8 34V250"/>
  <text class="t2" x="382.8" y="267" text-anchor="middle">1/32</text>
  <path class="grid" d="M527.8 34V250"/>
  <text class="t2" x="527.8" y="267" text-anchor="middle">1/8</text>
  <path class="axis" d="M60 34V250H560"/>
  <text class="t2" x="310" y="286" text-anchor="middle">grid spacing h</text>
  <text class="t2" x="60" y="24">maximum error</text>
  <path class="s2" d="M527.8 61.4L455.3 71.2L382.8 80.7L310.3 90.2L237.8 99.5L165.2 108.8L92.7 118.1"/>
  <circle class="f2" cx="527.8" cy="61.4" r="3.5"/>
  <circle class="f2" cx="455.3" cy="71.2" r="3.5"/>
  <circle class="f2" cx="382.8" cy="80.7" r="3.5"/>
  <circle class="f2" cx="310.3" cy="90.2" r="3.5"/>
  <circle class="f2" cx="237.8" cy="99.5" r="3.5"/>
  <circle class="f2" cx="165.2" cy="108.8" r="3.5"/>
  <circle class="f2" cx="92.7" cy="118.1" r="3.5"/>
  <path class="s1" d="M527.8 96L455.3 114.6L382.8 133.2L310.3 151.8L237.8 170.3L165.2 188.9L92.7 207.5"/>
  <circle class="f1" cx="527.8" cy="96" r="3.5"/>
  <circle class="f1" cx="455.3" cy="114.6" r="3.5"/>
  <circle class="f1" cx="382.8" cy="133.2" r="3.5"/>
  <circle class="f1" cx="310.3" cy="151.8" r="3.5"/>
  <circle class="f1" cx="237.8" cy="170.3" r="3.5"/>
  <circle class="f1" cx="165.2" cy="188.9" r="3.5"/>
  <circle class="f1" cx="92.7" cy="207.5" r="3.5"/>
  <text x="277" y="60.2" text-anchor="middle">one-sided boundary derivative: slope 1</text>
  <text x="331" y="177.8" text-anchor="start">consistent boundary: slope 2</text>
</svg>
<figcaption>The same second-order solver for −<i>u</i>″ = <i>f</i> with a prescribed slope at the left end. In the upper curve one line, the boundary condition, is only first-order accurate. Every plot of the solution looks right and the error still shrinks on refinement. Only the slope gives the mistake away.</figcaption>
</figure>

| Check | What it catches |
|---|---|
| **Observed order of convergence**: halve $h$ or $\Delta t$ and confirm the error falls as $h^p$ with the method's design order $p$ | Bugs in stencils, boundary conditions, and time-stepping |
| **Method of manufactured solutions**: pick an analytic $u$, derive the source term that makes it exact, and check convergence to it | Any equation, including nonlinear ones with no known solution |
| **Conservation laws**: energy, momentum, mass, charge, norm | Integrator errors, wrong forces, leaking boundaries |
| **Known limits and exact solutions**: harmonic oscillator, Onsager's Ising solution, Poiseuille flow | Gross modelling or unit errors |
| **Symmetry tests**: rotate, translate, or permute the input; the output should transform accordingly | Indexing and sign errors, broken periodic images |
| **Dimensional analysis and units**: nondimensionalize, or use a units library such as `pint` | Mixed unit systems (Å vs bohr, eV vs Ha) |
| **Statistical checks** for stochastic codes: compare means within error bars across seeds, run lengths, and independent codes | Undersampling, correlated random streams |

Estimating the observed order takes a few lines, and it belongs in the test suite:

```python
import numpy as np

def observed_order(solve, exact, hs):
    """p from errors at successively refined step sizes: p = log(e1/e2) / log(h1/h2)."""
    errs = np.array([abs(solve(h) - exact) for h in hs])
    return np.log(errs[:-1] / errs[1:]) / np.log(np.asarray(hs[:-1]) / np.asarray(hs[1:]))

central = lambda h: (np.sin(1 + h) - np.sin(1 - h)) / (2 * h)       # d/dx sin at x = 1
print(observed_order(central, np.cos(1.0), [0.1, 0.05, 0.025, 0.0125]))   # [2.0 2.0 2.0]
```

A slope below the design order is a bug until proven otherwise. The usual innocent explanations are a solution that is not smooth, a grid too coarse to be in the asymptotic range, or errors already at round-off level.

Put these checks in an automated test suite (`pytest`, with `np.testing.assert_allclose` and explicit tolerances) and run it in continuous integration. Floating-point results should be compared with tolerances, never with `==`. Tolerances should reflect the method's truncation error, not machine epsilon.

## Further reading

**Books**

- M. Newman, *Computational Physics* (2013): an accessible Python-based introduction.
- J. M. Thijssen, *Computational Physics*, 2nd ed. (2007): methods for quantum and statistical physics.
- D. Frenkel and B. Smit, *Understanding Molecular Simulation*, 3rd ed. (2023): the standard MC and MD reference.
- M. P. Allen and D. J. Tildesley, *Computer Simulation of Liquids*, 2nd ed. (2017).
- D. P. Landau and K. Binder, *A Guide to Monte Carlo Simulations in Statistical Physics*.
- R. M. Martin, *Electronic Structure: Basic Theory and Practical Methods*, 2nd ed. (2020).
- W. H. Press et al., *Numerical Recipes*, 3rd ed. (2007): broad algorithm coverage; use library implementations in practice.

**Online**

- [Scientific Python lectures](https://lectures.scientific-python.org/): NumPy, SciPy, and Matplotlib in depth.
- [FEniCSx tutorial](https://jsdokken.com/dolfinx-tutorial/), [QuTiP documentation](https://qutip.org/documentation), and [PySCF user guide](https://pyscf.org/user/index.html).
- Software Carpentry and the [Better Scientific Software](https://bssw.io/) community for testing, version control, and reproducibility practices.

## See also

- [Computational Physics](./): discretization, stability and convergence, the ideas being tested here.
- [High-Performance Computing](hpc-and-ml.html): MPI, GPUs and the roofline model.
- [Monte Carlo & Molecular Dynamics](monte-carlo-and-md.html): the simulations whose output these tools analyse.
- [Statistical Mechanics](../statistical-mechanics/): the theory behind correlation functions and structure factors.
