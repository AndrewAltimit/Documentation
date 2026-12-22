---
layout: docs
title: "Computational Physics: Quantum Computational Methods"
description: "Putting a wavefunction on a grid, propagating it without losing probability, and solving the many-electron problem with density functional theory."
permalink: /docs/physics/computational-physics/quantum-methods.html
---

This page covers the numerical core of quantum simulation. It explains how to represent a wavefunction on a computer, how to find stationary states, how to propagate a state in time without losing unitarity, and how **density functional theory** (DFT) turns the many-electron problem into a self-consistent one-electron problem. Wavefunction-based electronic-structure methods (Hartree–Fock, coupled cluster) are on [Electronic Structure Beyond DFT](electronic-structure-beyond-dft.html). Stochastic approaches are under [Quantum Monte Carlo](monte-carlo-and-md.html#quantum-monte-carlo).

All equations use **atomic units** ($\hbar = m_e = e = 4\pi\varepsilon_0 = 1$). Energies are in hartree (1 Ha ≈ 27.211 eV) and lengths in bohr (≈ 0.529 Å).

## Representing the Wavefunction

Every method starts by choosing a finite representation of $\psi$. The Hamiltonian then becomes a matrix, and the Schrödinger equation becomes linear algebra.

| Representation | $\hat{H}$ becomes | Strengths | Typical use |
|---|---|---|---|
| **Finite-difference grid** | Sparse banded matrix | Simple; any potential; local operators | 1D/2D model problems, real-space DFT codes |
| **Fourier (plane-wave) grid** | $\hat{T}$ diagonal in $k$-space, $\hat{V}$ diagonal in $x$-space; switch with FFTs | Spectral accuracy for smooth $\psi$; natural for periodic systems | Split-operator dynamics, plane-wave DFT |
| **Localized basis** (Gaussians, atomic orbitals) | Small dense matrix plus overlap matrix $S$ | Compact for molecules; analytic integrals | Quantum chemistry |
| **Discrete variable representation** (DVR) | Diagonal $\hat{V}$, dense $\hat{T}$ | Spectral accuracy with grid-like simplicity | Molecular vibrations, reactive scattering |

On a uniform grid with spacing $\Delta x$, the three-point stencil gives

$$ \hat{H}\psi_j \approx -\frac{1}{2}\, \frac{\psi_{j+1} - 2\psi_j + \psi_{j-1}}{\Delta x^2} + V_j\, \psi_j, $$

a real symmetric tridiagonal matrix with $O(\Delta x^2)$ truncation error. Stationary states come from a sparse or banded eigensolver. You rarely need a dense `eigh`. For the harmonic oscillator, whose exact levels are $E_n = n + \tfrac{1}{2}$:

```python
import numpy as np
from scipy.linalg import eigh_tridiagonal

x = np.linspace(-10, 10, 2001)
dx = x[1] - x[0]
V = 0.5 * x**2
diag = 1.0 / dx**2 + V                         # -1/2 * (-2/dx^2) + V
off = np.full(len(x) - 1, -0.5 / dx**2)        # -1/2 * (1/dx^2)
E, phi = eigh_tridiagonal(diag, off, select="i", select_range=(0, 4))
print(E.round(5))        # [0.5  1.49998  2.49996  3.49992  4.49987] -- O(dx^2) error
phi /= np.sqrt(dx)       # normalize so that sum |phi|^2 dx = 1
```

The error grows with $n$ because higher states oscillate faster on the same grid. For 2D and 3D problems, build the Hamiltonian with `scipy.sparse` (Kronecker sums of 1D operators) and use `scipy.sparse.linalg.eigsh` with shift-invert (`sigma=`) for the lowest eigenpairs.

## Time-Dependent Schrödinger Equation

The equation $i\, \partial_t \psi = \hat{H} \psi$ has the formal solution $\psi(t + \Delta t) = e^{-i\hat{H}\Delta t}\, \psi(t)$ when $\hat{H}$ is time-independent. A good propagator approximates this exponential while keeping its key properties:

- **Unitarity.** The norm is conserved, so probability neither leaks nor grows.
- **Time reversibility.** Stepping forward then backward returns the initial state.
- **Stability.** Explicit methods such as forward Euler are unconditionally *unstable* for the Schrödinger equation, and RK4 is only conditionally stable and slowly loses norm.

### Split-operator Fourier method

The kinetic operator $\hat{T} = \hat{p}^2/2$ is diagonal in momentum space and $\hat{V}$ is diagonal in position space. **Strang splitting** factorizes the propagator into pieces that are each trivial to apply in their own basis:

$$ e^{-i(\hat{T} + \hat{V})\Delta t} = e^{-i\hat{V}\Delta t/2}\, e^{-i\hat{T}\Delta t}\, e^{-i\hat{V}\Delta t/2} + O(\Delta t^3). $$

The splitting error comes from the commutator $[\hat{T}, \hat{V}]$. It is $O(\Delta t^3)$ per step and $O(\Delta t^2)$ globally. Each factor is a pure phase, so the scheme is **exactly unitary** whatever the time step. Each step costs two FFTs, $O(N \log N)$. Fourth-order compositions (Yoshida, Suzuki) chain three such steps of lengths $1.35\,\Delta t$, $-1.70\,\Delta t$ and $1.35\,\Delta t$.

The example sends a Gaussian wavepacket with mean energy $E = k_0^2/2 = 0.72$ at a rectangular barrier of height $V_0 = 1$ and width $a = 1$. The energy is below the barrier top, so any transmission is tunnelling.

```python
import numpy as np

n, L = 2200, 200.0                                   # periodic box; barrier = 11 cells
x = (np.arange(n) - n // 2) * (L / n)
dx = x[1] - x[0]
k = 2 * np.pi * np.fft.fftfreq(n, d=dx)              # angular wavenumbers in FFT order

def wavepacket(x0, k0, sigma):
    psi = np.exp(-(x - x0) ** 2 / (4 * sigma**2) + 1j * k0 * x)
    return psi / np.sqrt(np.sum(abs(psi) ** 2) * dx)

def split_operator(psi, V, dt, n_steps):
    half_V = np.exp(-0.5j * V * dt)                  # exp(-i V dt/2)
    full_T = np.exp(-0.5j * k**2 * dt)               # exp(-i (k^2/2) dt)
    for _ in range(n_steps):
        psi = half_V * psi
        psi = np.fft.ifft(full_T * np.fft.fft(psi))
        psi = half_V * psi
    return psi

V0, a, k0 = 1.0, 1.0, 1.2
V = np.where(np.abs(x) < a / 2, V0, 0.0)
psi = split_operator(wavepacket(x0=-40.0, k0=k0, sigma=5.0), V, dt=0.02, n_steps=4000)

norm = np.sum(abs(psi) ** 2) * dx                    # 1.000000000000 (unitary)
T = np.sum(abs(psi[x > a / 2]) ** 2) * dx            # 0.543
print(f"norm = {norm:.12f}, transmission = {T:.3f}")
```

<figure class="fig">
<svg viewBox="0 0 720 366" role="img" aria-label="Three snapshots of a wavepacket hitting a barrier: approach, interference, and split into reflected and transmitted parts">
  <rect class="w2" x="368.1" y="18" width="3.9" height="84"/>
  <path class="s1" d="M40.0 102.0L41.1 102.0L42.1 102.0L43.2 102.0L44.2 102.0L45.3 102.0L46.4 102.0L47.4 102.0L48.5 102.0L49.5 102.0L50.6 102.0L51.6 102.0L52.7 102.0L53.8 102.0L54.8 102.0L55.9 102.0L56.9 102.0L58.0 102.0L59.1 102.0L60.1 102.0L61.2 102.0L62.2 102.0L63.3 102.0L64.4 102.0L65.4 102.0L66.5 102.0L67.5 102.0L68.6 102.0L69.6 102.0L70.7 102.0L71.8 102.0L72.8 102.0L73.9 102.0L74.9 102.0L76.0 102.0L77.1 102.0L78.1 102.0L79.2 102.0L80.2 102.0L81.3 102.0L82.4 102.0L83.4 102.0L84.5 102.0L85.5 102.0L86.6 102.0L87.6 102.0L88.7 102.0L89.8 102.0L90.8 102.0L91.9 102.0L92.9 102.0L94.0 102.0L95.1 102.0L96.1 102.0L97.2 102.0L98.2 102.0L99.3 102.0L100.4 102.0L101.4 102.0L102.5 102.0L103.5 102.0L104.6 102.0L105.6 102.0L106.7 102.0L107.8 102.0L108.8 102.0L109.9 102.0L110.9 102.0L112.0 102.0L113.1 102.0L114.1 102.0L115.2 102.0L116.2 102.0L117.3 102.0L118.4 102.0L119.4 102.0L120.5 102.0L121.5 102.0L122.6 102.0L123.6 102.0L124.7 102.0L125.8 102.0L126.8 102.0L127.9 102.0L128.9 102.0L130.0 102.0L131.1 102.0L132.1 102.0L133.2 102.0L134.2 102.0L135.3 102.0L136.4 102.0L137.4 102.0L138.5 102.0L139.5 102.0L140.6 102.0L141.6 102.0L142.7 102.0L143.8 102.0L144.8 101.9L145.9 101.9L146.9 101.9L148.0 101.9L149.1 101.9L150.1 101.9L151.2 101.8L152.2 101.8L153.3 101.8L154.4 101.7L155.4 101.7L156.5 101.6L157.5 101.5L158.6 101.5L159.6 101.4L160.7 101.3L161.8 101.1L162.8 101.0L163.9 100.9L164.9 100.7L166.0 100.5L167.1 100.3L168.1 100.0L169.2 99.7L170.2 99.4L171.3 99.1L172.4 98.7L173.4 98.3L174.5 97.9L175.5 97.4L176.6 96.9L177.6 96.3L178.7 95.7L179.8 95.0L180.8 94.3L181.9 93.6L182.9 92.8L184.0 91.9L185.1 91.0L186.1 90.1L187.2 89.1L188.2 88.1L189.3 87.0L190.4 85.9L191.4 84.8L192.5 83.7L193.5 82.5L194.6 81.4L195.6 80.2L196.7 79.1L197.8 77.9L198.8 76.8L199.9 75.6L200.9 74.6L202.0 73.5L203.1 72.5L204.1 71.6L205.2 70.7L206.2 69.9L207.3 69.2L208.4 68.6L209.4 68.0L210.5 67.6L211.5 67.2L212.6 66.9L213.6 66.8L214.7 66.7L215.8 66.8L216.8 66.9L217.9 67.2L218.9 67.6L220.0 68.0L221.1 68.6L222.1 69.2L223.2 69.9L224.2 70.7L225.3 71.6L226.4 72.5L227.4 73.5L228.5 74.6L229.5 75.6L230.6 76.8L231.6 77.9L232.7 79.1L233.8 80.2L234.8 81.4L235.9 82.5L236.9 83.7L238.0 84.8L239.1 85.9L240.1 87.0L241.2 88.1L242.2 89.1L243.3 90.1L244.4 91.0L245.4 91.9L246.5 92.8L247.5 93.6L248.6 94.3L249.6 95.0L250.7 95.7L251.8 96.3L252.8 96.9L253.9 97.4L254.9 97.9L256.0 98.3L257.1 98.7L258.1 99.1L259.2 99.4L260.2 99.7L261.3 100.0L262.4 100.3L263.4 100.5L264.5 100.7L265.5 100.9L266.6 101.0L267.6 101.1L268.7 101.3L269.8 101.4L270.8 101.5L271.9 101.5L272.9 101.6L274.0 101.7L275.1 101.7L276.1 101.8L277.2 101.8L278.2 101.8L279.3 101.9L280.4 101.9L281.4 101.9L282.5 101.9L283.5 101.9L284.6 101.9L285.6 102.0L286.7 102.0L287.8 102.0L288.8 102.0L289.9 102.0L290.9 102.0L292.0 102.0L293.1 102.0L294.1 102.0L295.2 102.0L296.2 102.0L297.3 102.0L298.4 102.0L299.4 102.0L300.5 102.0L301.5 102.0L302.6 102.0L303.6 102.0L304.7 102.0L305.8 102.0L306.8 102.0L307.9 102.0L308.9 102.0L310.0 102.0L311.1 102.0L312.1 102.0L313.2 102.0L314.2 102.0L315.3 102.0L316.4 102.0L317.4 102.0L318.5 102.0L319.5 102.0L320.6 102.0L321.6 102.0L322.7 102.0L323.8 102.0L324.8 102.0L325.9 102.0L326.9 102.0L328.0 102.0L329.1 102.0L330.1 102.0L331.2 102.0L332.2 102.0L333.3 102.0L334.4 102.0L335.4 102.0L336.5 102.0L337.5 102.0L338.6 102.0L339.6 102.0L340.7 102.0L341.8 102.0L342.8 102.0L343.9 102.0L344.9 102.0L346.0 102.0L347.1 102.0L348.1 102.0L349.2 102.0L350.2 102.0L351.3 102.0L352.4 102.0L353.4 102.0L354.5 102.0L355.5 102.0L356.6 102.0L357.6 102.0L358.7 102.0L359.8 102.0L360.8 102.0L361.9 102.0L362.9 102.0L364.0 102.0L365.1 102.0L366.1 102.0L367.2 102.0L368.2 102.0L369.3 102.0L370.4 102.0L371.4 102.0L372.5 102.0L373.5 102.0L374.6 102.0L375.6 102.0L376.7 102.0L377.8 102.0L378.8 102.0L379.9 102.0L380.9 102.0L382.0 102.0L383.1 102.0L384.1 102.0L385.2 102.0L386.2 102.0L387.3 102.0L388.4 102.0L389.4 102.0L390.5 102.0L391.5 102.0L392.6 102.0L393.6 102.0L394.7 102.0L395.8 102.0L396.8 102.0L397.9 102.0L398.9 102.0L400.0 102.0L401.1 102.0L402.1 102.0L403.2 102.0L404.2 102.0L405.3 102.0L406.4 102.0L407.4 102.0L408.5 102.0L409.5 102.0L410.6 102.0L411.6 102.0L412.7 102.0L413.8 102.0L414.8 102.0L415.9 102.0L416.9 102.0L418.0 102.0L419.1 102.0L420.1 102.0L421.2 102.0L422.2 102.0L423.3 102.0L424.4 102.0L425.4 102.0L426.5 102.0L427.5 102.0L428.6 102.0L429.6 102.0L430.7 102.0L431.8 102.0L432.8 102.0L433.9 102.0L434.9 102.0L436.0 102.0L437.1 102.0L438.1 102.0L439.2 102.0L440.2 102.0L441.3 102.0L442.4 102.0L443.4 102.0L444.5 102.0L445.5 102.0L446.6 102.0L447.6 102.0L448.7 102.0L449.8 102.0L450.8 102.0L451.9 102.0L452.9 102.0L454.0 102.0L455.1 102.0L456.1 102.0L457.2 102.0L458.2 102.0L459.3 102.0L460.4 102.0L461.4 102.0L462.5 102.0L463.5 102.0L464.6 102.0L465.6 102.0L466.7 102.0L467.8 102.0L468.8 102.0L469.9 102.0L470.9 102.0L472.0 102.0L473.1 102.0L474.1 102.0L475.2 102.0L476.2 102.0L477.3 102.0L478.4 102.0L479.4 102.0L480.5 102.0L481.5 102.0L482.6 102.0L483.6 102.0L484.7 102.0L485.8 102.0L486.8 102.0L487.9 102.0L488.9 102.0L490.0 102.0L491.1 102.0L492.1 102.0L493.2 102.0L494.2 102.0L495.3 102.0L496.4 102.0L497.4 102.0L498.5 102.0L499.5 102.0L500.6 102.0L501.6 102.0L502.7 102.0L503.8 102.0L504.8 102.0L505.9 102.0L506.9 102.0L508.0 102.0L509.1 102.0L510.1 102.0L511.2 102.0L512.2 102.0L513.3 102.0L514.4 102.0L515.4 102.0L516.5 102.0L517.5 102.0L518.6 102.0L519.6 102.0L520.7 102.0L521.8 102.0L522.8 102.0L523.9 102.0L524.9 102.0L526.0 102.0L527.1 102.0L528.1 102.0L529.2 102.0L530.2 102.0L531.3 102.0L532.4 102.0L533.4 102.0L534.5 102.0L535.5 102.0L536.6 102.0L537.6 102.0L538.7 102.0L539.8 102.0L540.8 102.0L541.9 102.0L542.9 102.0L544.0 102.0L545.1 102.0L546.1 102.0L547.2 102.0L548.2 102.0L549.3 102.0L550.4 102.0L551.4 102.0L552.5 102.0L553.5 102.0L554.6 102.0L555.6 102.0L556.7 102.0L557.8 102.0L558.8 102.0L559.9 102.0L560.9 102.0L562.0 102.0L563.1 102.0L564.1 102.0L565.2 102.0L566.2 102.0L567.3 102.0L568.4 102.0L569.4 102.0L570.5 102.0L571.5 102.0L572.6 102.0L573.6 102.0L574.7 102.0L575.8 102.0L576.8 102.0L577.9 102.0L578.9 102.0L580.0 102.0L581.1 102.0L582.1 102.0L583.2 102.0L584.2 102.0L585.3 102.0L586.4 102.0L587.4 102.0L588.5 102.0L589.5 102.0L590.6 102.0L591.6 102.0L592.7 102.0L593.8 102.0L594.8 102.0L595.9 102.0L596.9 102.0L598.0 102.0L599.1 102.0L600.1 102.0L601.2 102.0L602.2 102.0L603.3 102.0L604.4 102.0L605.4 102.0L606.5 102.0L607.5 102.0L608.6 102.0L609.6 102.0L610.7 102.0L611.8 102.0L612.8 102.0L613.9 102.0L614.9 102.0L616.0 102.0L617.1 102.0L618.1 102.0L619.2 102.0L620.2 102.0L621.3 102.0L622.4 102.0L623.4 102.0L624.5 102.0L625.5 102.0L626.6 102.0L627.6 102.0L628.7 102.0L629.8 102.0L630.8 102.0L631.9 102.0L632.9 102.0L634.0 102.0L635.1 102.0L636.1 102.0L637.2 102.0L638.2 102.0L639.3 102.0L640.4 102.0L641.4 102.0L642.5 102.0L643.5 102.0L644.6 102.0L645.6 102.0L646.7 102.0L647.8 102.0L648.8 102.0L649.9 102.0L650.9 102.0L652.0 102.0L653.1 102.0L654.1 102.0L655.2 102.0L656.2 102.0L657.3 102.0L658.4 102.0L659.4 102.0L660.5 102.0L661.5 102.0L662.6 102.0L663.6 102.0L664.7 102.0L665.8 102.0L666.8 102.0L667.9 102.0L668.9 102.0L670.0 102.0L671.1 102.0L672.1 102.0L673.2 102.0L674.2 102.0L675.3 102.0L676.4 102.0L677.4 102.0L678.5 102.0L679.5 102.0L680.6 102.0L681.6 102.0L682.7 102.0L683.8 102.0L684.8 102.0L685.9 102.0L686.9 102.0L688.0 102.0L689.1 102.0L690.1 102.0L691.2 102.0L692.2 102.0L693.3 102.0L694.4 102.0L695.4 102.0L696.5 102.0L697.5 102.0L698.6 102.0L699.6 102.0"/>
  <path class="axis" d="M40 102H700"/>
  <text class="th" x="44" y="32">t = 0</text><text class="t2" x="692" y="32" text-anchor="end">incoming packet, momentum 1.2</text>
  <rect class="w2" x="368.1" y="126" width="3.9" height="84"/>
  <path class="s1" d="M40.0 210.0L41.1 210.0L42.1 210.0L43.2 210.0L44.2 210.0L45.3 210.0L46.4 210.0L47.4 210.0L48.5 210.0L49.5 210.0L50.6 210.0L51.6 210.0L52.7 210.0L53.8 210.0L54.8 210.0L55.9 210.0L56.9 210.0L58.0 210.0L59.1 210.0L60.1 210.0L61.2 210.0L62.2 210.0L63.3 210.0L64.4 210.0L65.4 210.0L66.5 210.0L67.5 210.0L68.6 210.0L69.6 210.0L70.7 210.0L71.8 210.0L72.8 210.0L73.9 210.0L74.9 210.0L76.0 210.0L77.1 210.0L78.1 210.0L79.2 210.0L80.2 210.0L81.3 210.0L82.4 210.0L83.4 210.0L84.5 210.0L85.5 210.0L86.6 210.0L87.6 210.0L88.7 210.0L89.8 210.0L90.8 210.0L91.9 210.0L92.9 210.0L94.0 210.0L95.1 210.0L96.1 210.0L97.2 210.0L98.2 210.0L99.3 210.0L100.4 210.0L101.4 210.0L102.5 210.0L103.5 210.0L104.6 210.0L105.6 210.0L106.7 210.0L107.8 210.0L108.8 210.0L109.9 210.0L110.9 210.0L112.0 210.0L113.1 210.0L114.1 210.0L115.2 210.0L116.2 210.0L117.3 210.0L118.4 210.0L119.4 210.0L120.5 210.0L121.5 210.0L122.6 210.0L123.6 210.0L124.7 210.0L125.8 210.0L126.8 210.0L127.9 210.0L128.9 210.0L130.0 210.0L131.1 210.0L132.1 210.0L133.2 210.0L134.2 210.0L135.3 210.0L136.4 210.0L137.4 210.0L138.5 210.0L139.5 210.0L140.6 210.0L141.6 210.0L142.7 210.0L143.8 210.0L144.8 210.0L145.9 210.0L146.9 210.0L148.0 210.0L149.1 210.0L150.1 210.0L151.2 210.0L152.2 210.0L153.3 210.0L154.4 210.0L155.4 210.0L156.5 210.0L157.5 210.0L158.6 210.0L159.6 210.0L160.7 210.0L161.8 210.0L162.8 210.0L163.9 210.0L164.9 210.0L166.0 210.0L167.1 210.0L168.1 210.0L169.2 210.0L170.2 210.0L171.3 210.0L172.4 210.0L173.4 210.0L174.5 210.0L175.5 210.0L176.6 210.0L177.6 210.0L178.7 210.0L179.8 210.0L180.8 210.0L181.9 210.0L182.9 210.0L184.0 210.0L185.1 210.0L186.1 210.0L187.2 210.0L188.2 210.0L189.3 210.0L190.4 210.0L191.4 210.0L192.5 210.0L193.5 210.0L194.6 210.0L195.6 210.0L196.7 210.0L197.8 210.0L198.8 210.0L199.9 210.0L200.9 210.0L202.0 210.0L203.1 210.0L204.1 210.0L205.2 210.0L206.2 210.0L207.3 210.0L208.4 210.0L209.4 210.0L210.5 210.0L211.5 210.0L212.6 210.0L213.6 210.0L214.7 210.0L215.8 210.0L216.8 210.0L217.9 210.0L218.9 210.0L220.0 210.0L221.1 210.0L222.1 210.0L223.2 210.0L224.2 210.0L225.3 210.0L226.4 210.0L227.4 210.0L228.5 210.0L229.5 210.0L230.6 210.0L231.6 210.0L232.7 210.0L233.8 210.0L234.8 210.0L235.9 210.0L236.9 210.0L238.0 210.0L239.1 210.0L240.1 210.0L241.2 210.0L242.2 210.0L243.3 210.0L244.4 210.0L245.4 210.0L246.5 210.0L247.5 210.0L248.6 210.0L249.6 210.0L250.7 210.0L251.8 210.0L252.8 210.0L253.9 210.0L254.9 210.0L256.0 210.0L257.1 210.0L258.1 210.0L259.2 210.0L260.2 210.0L261.3 210.0L262.4 210.0L263.4 210.0L264.5 210.0L265.5 210.0L266.6 210.0L267.6 210.0L268.7 210.0L269.8 210.0L270.8 210.0L271.9 210.0L272.9 210.0L274.0 210.0L275.1 210.0L276.1 210.0L277.2 210.0L278.2 210.0L279.3 210.0L280.4 210.0L281.4 210.0L282.5 209.9L283.5 209.9L284.6 209.9L285.6 209.9L286.7 209.9L287.8 209.9L288.8 209.9L289.9 209.9L290.9 209.9L292.0 209.8L293.1 209.7L294.1 209.6L295.2 209.5L296.2 209.4L297.3 209.4L298.4 209.5L299.4 209.6L300.5 209.6L301.5 209.5L302.6 209.2L303.6 208.7L304.7 208.3L305.8 208.0L306.8 208.0L307.9 208.2L308.9 208.6L310.0 208.9L311.1 208.8L312.1 208.2L313.2 207.1L314.2 205.8L315.3 204.7L316.4 204.2L317.4 204.6L318.5 205.7L319.5 207.0L320.6 207.6L321.6 206.9L322.7 204.7L323.8 201.4L324.8 198.1L325.9 196.1L326.9 196.3L328.0 198.8L329.1 202.4L330.1 205.2L331.2 205.5L332.2 202.2L333.3 195.8L334.4 188.6L335.4 183.2L336.5 182.0L337.5 185.8L338.6 193.0L339.6 200.4L340.7 204.0L341.8 201.4L342.8 192.4L343.9 179.8L344.9 168.6L346.0 163.3L347.1 166.4L348.1 177.1L349.2 190.8L350.2 201.2L351.3 202.8L352.4 193.8L353.4 176.8L354.5 158.2L355.5 145.9L356.6 145.2L357.6 157.0L358.7 176.4L359.8 195.1L360.8 204.5L361.9 199.7L362.9 182.1L364.0 158.6L365.1 139.3L366.1 132.3L367.2 141.2L368.2 161.6L369.3 179.3L370.4 189.4L371.4 194.3L372.5 195.1L373.5 195.4L374.6 195.7L375.6 196.0L376.7 196.4L377.8 196.7L378.8 197.1L379.9 197.4L380.9 197.9L382.0 198.3L383.1 198.8L384.1 199.3L385.2 199.7L386.2 200.1L387.3 200.6L388.4 201.0L389.4 201.5L390.5 202.0L391.5 202.5L392.6 202.9L393.6 203.3L394.7 203.7L395.8 204.0L396.8 204.4L397.9 204.8L398.9 205.2L400.0 205.5L401.1 205.8L402.1 206.1L403.2 206.3L404.2 206.6L405.3 206.9L406.4 207.1L407.4 207.4L408.5 207.6L409.5 207.8L410.6 208.0L411.6 208.1L412.7 208.3L413.8 208.5L414.8 208.6L415.9 208.8L416.9 208.9L418.0 209.0L419.1 209.1L420.1 209.2L421.2 209.3L422.2 209.4L423.3 209.5L424.4 209.5L425.4 209.6L426.5 209.6L427.5 209.7L428.6 209.7L429.6 209.8L430.7 209.8L431.8 209.8L432.8 209.8L433.9 209.9L434.9 209.9L436.0 209.9L437.1 209.9L438.1 209.9L439.2 209.9L440.2 209.9L441.3 209.9L442.4 210.0L443.4 210.0L444.5 210.0L445.5 210.0L446.6 210.0L447.6 210.0L448.7 210.0L449.8 210.0L450.8 210.0L451.9 210.0L452.9 210.0L454.0 210.0L455.1 210.0L456.1 210.0L457.2 210.0L458.2 210.0L459.3 210.0L460.4 210.0L461.4 210.0L462.5 210.0L463.5 210.0L464.6 210.0L465.6 210.0L466.7 210.0L467.8 210.0L468.8 210.0L469.9 210.0L470.9 210.0L472.0 210.0L473.1 210.0L474.1 210.0L475.2 210.0L476.2 210.0L477.3 210.0L478.4 210.0L479.4 210.0L480.5 210.0L481.5 210.0L482.6 210.0L483.6 210.0L484.7 210.0L485.8 210.0L486.8 210.0L487.9 210.0L488.9 210.0L490.0 210.0L491.1 210.0L492.1 210.0L493.2 210.0L494.2 210.0L495.3 210.0L496.4 210.0L497.4 210.0L498.5 210.0L499.5 210.0L500.6 210.0L501.6 210.0L502.7 210.0L503.8 210.0L504.8 210.0L505.9 210.0L506.9 210.0L508.0 210.0L509.1 210.0L510.1 210.0L511.2 210.0L512.2 210.0L513.3 210.0L514.4 210.0L515.4 210.0L516.5 210.0L517.5 210.0L518.6 210.0L519.6 210.0L520.7 210.0L521.8 210.0L522.8 210.0L523.9 210.0L524.9 210.0L526.0 210.0L527.1 210.0L528.1 210.0L529.2 210.0L530.2 210.0L531.3 210.0L532.4 210.0L533.4 210.0L534.5 210.0L535.5 210.0L536.6 210.0L537.6 210.0L538.7 210.0L539.8 210.0L540.8 210.0L541.9 210.0L542.9 210.0L544.0 210.0L545.1 210.0L546.1 210.0L547.2 210.0L548.2 210.0L549.3 210.0L550.4 210.0L551.4 210.0L552.5 210.0L553.5 210.0L554.6 210.0L555.6 210.0L556.7 210.0L557.8 210.0L558.8 210.0L559.9 210.0L560.9 210.0L562.0 210.0L563.1 210.0L564.1 210.0L565.2 210.0L566.2 210.0L567.3 210.0L568.4 210.0L569.4 210.0L570.5 210.0L571.5 210.0L572.6 210.0L573.6 210.0L574.7 210.0L575.8 210.0L576.8 210.0L577.9 210.0L578.9 210.0L580.0 210.0L581.1 210.0L582.1 210.0L583.2 210.0L584.2 210.0L585.3 210.0L586.4 210.0L587.4 210.0L588.5 210.0L589.5 210.0L590.6 210.0L591.6 210.0L592.7 210.0L593.8 210.0L594.8 210.0L595.9 210.0L596.9 210.0L598.0 210.0L599.1 210.0L600.1 210.0L601.2 210.0L602.2 210.0L603.3 210.0L604.4 210.0L605.4 210.0L606.5 210.0L607.5 210.0L608.6 210.0L609.6 210.0L610.7 210.0L611.8 210.0L612.8 210.0L613.9 210.0L614.9 210.0L616.0 210.0L617.1 210.0L618.1 210.0L619.2 210.0L620.2 210.0L621.3 210.0L622.4 210.0L623.4 210.0L624.5 210.0L625.5 210.0L626.6 210.0L627.6 210.0L628.7 210.0L629.8 210.0L630.8 210.0L631.9 210.0L632.9 210.0L634.0 210.0L635.1 210.0L636.1 210.0L637.2 210.0L638.2 210.0L639.3 210.0L640.4 210.0L641.4 210.0L642.5 210.0L643.5 210.0L644.6 210.0L645.6 210.0L646.7 210.0L647.8 210.0L648.8 210.0L649.9 210.0L650.9 210.0L652.0 210.0L653.1 210.0L654.1 210.0L655.2 210.0L656.2 210.0L657.3 210.0L658.4 210.0L659.4 210.0L660.5 210.0L661.5 210.0L662.6 210.0L663.6 210.0L664.7 210.0L665.8 210.0L666.8 210.0L667.9 210.0L668.9 210.0L670.0 210.0L671.1 210.0L672.1 210.0L673.2 210.0L674.2 210.0L675.3 210.0L676.4 210.0L677.4 210.0L678.5 210.0L679.5 210.0L680.6 210.0L681.6 210.0L682.7 210.0L683.8 210.0L684.8 210.0L685.9 210.0L686.9 210.0L688.0 210.0L689.1 210.0L690.1 210.0L691.2 210.0L692.2 210.0L693.3 210.0L694.4 210.0L695.4 210.0L696.5 210.0L697.5 210.0L698.6 210.0L699.6 210.0"/>
  <path class="axis" d="M40 210H700"/>
  <text class="th" x="44" y="140">t = 32</text><text class="t2" x="692" y="140" text-anchor="end">incident and reflected parts interfere</text>
  <rect class="w2" x="368.1" y="234" width="3.9" height="84"/>
  <path class="s1" d="M40.0 318.0L41.1 318.0L42.1 318.0L43.2 318.0L44.2 318.0L45.3 318.0L46.4 318.0L47.4 318.0L48.5 318.0L49.5 318.0L50.6 318.0L51.6 318.0L52.7 318.0L53.8 318.0L54.8 318.0L55.9 318.0L56.9 318.0L58.0 318.0L59.1 318.0L60.1 318.0L61.2 318.0L62.2 318.0L63.3 318.0L64.4 318.0L65.4 318.0L66.5 318.0L67.5 318.0L68.6 318.0L69.6 318.0L70.7 318.0L71.8 318.0L72.8 318.0L73.9 318.0L74.9 318.0L76.0 318.0L77.1 318.0L78.1 318.0L79.2 318.0L80.2 318.0L81.3 318.0L82.4 318.0L83.4 318.0L84.5 318.0L85.5 318.0L86.6 318.0L87.6 318.0L88.7 318.0L89.8 318.0L90.8 318.0L91.9 318.0L92.9 318.0L94.0 318.0L95.1 318.0L96.1 318.0L97.2 318.0L98.2 318.0L99.3 318.0L100.4 318.0L101.4 318.0L102.5 318.0L103.5 318.0L104.6 318.0L105.6 318.0L106.7 318.0L107.8 318.0L108.8 318.0L109.9 318.0L110.9 318.0L112.0 318.0L113.1 318.0L114.1 318.0L115.2 318.0L116.2 318.0L117.3 318.0L118.4 318.0L119.4 318.0L120.5 318.0L121.5 318.0L122.6 318.0L123.6 318.0L124.7 318.0L125.8 318.0L126.8 318.0L127.9 318.0L128.9 318.0L130.0 317.9L131.1 317.9L132.1 317.9L133.2 317.9L134.2 317.9L135.3 317.9L136.4 317.9L137.4 317.9L138.5 317.9L139.5 317.9L140.6 317.8L141.6 317.8L142.7 317.8L143.8 317.8L144.8 317.8L145.9 317.8L146.9 317.7L148.0 317.7L149.1 317.7L150.1 317.7L151.2 317.7L152.2 317.6L153.3 317.6L154.4 317.5L155.4 317.5L156.5 317.5L157.5 317.4L158.6 317.4L159.6 317.3L160.7 317.2L161.8 317.2L162.8 317.1L163.9 317.1L164.9 317.0L166.0 316.9L167.1 316.8L168.1 316.7L169.2 316.6L170.2 316.5L171.3 316.5L172.4 316.4L173.4 316.2L174.5 316.1L175.5 316.0L176.6 315.9L177.6 315.8L178.7 315.7L179.8 315.6L180.8 315.4L181.9 315.2L182.9 315.1L184.0 315.0L185.1 314.8L186.1 314.7L187.2 314.5L188.2 314.3L189.3 314.1L190.4 313.9L191.4 313.7L192.5 313.6L193.5 313.4L194.6 313.2L195.6 312.9L196.7 312.6L197.8 312.4L198.8 312.3L199.9 312.1L200.9 312.0L202.0 311.7L203.1 311.5L204.1 311.2L205.2 311.1L206.2 310.9L207.3 310.8L208.4 310.7L209.4 310.4L210.5 310.2L211.5 310.0L212.6 309.8L213.6 309.8L214.7 309.7L215.8 309.5L216.8 309.3L217.9 309.1L218.9 308.9L220.0 308.8L221.1 308.7L222.1 308.7L223.2 308.6L224.2 308.4L225.3 308.2L226.4 308.1L227.4 308.1L228.5 308.1L229.5 308.1L230.6 308.1L231.6 308.1L232.7 308.0L233.8 308.0L234.8 308.0L235.9 308.1L236.9 308.3L238.0 308.4L239.1 308.4L240.1 308.4L241.2 308.5L242.2 308.6L243.3 308.7L244.4 308.9L245.4 309.1L246.5 309.1L247.5 309.2L248.6 309.3L249.6 309.4L250.7 309.6L251.8 309.8L252.8 310.0L253.9 310.2L254.9 310.3L256.0 310.4L257.1 310.6L258.1 310.8L259.2 311.1L260.2 311.3L261.3 311.5L262.4 311.7L263.4 311.9L264.5 312.1L265.5 312.3L266.6 312.6L267.6 312.8L268.7 313.0L269.8 313.2L270.8 313.3L271.9 313.5L272.9 313.7L274.0 313.9L275.1 314.1L276.1 314.3L277.2 314.4L278.2 314.5L279.3 314.6L280.4 314.8L281.4 315.0L282.5 315.2L283.5 315.4L284.6 315.5L285.6 315.6L286.7 315.7L287.8 315.8L288.8 316.0L289.9 316.2L290.9 316.3L292.0 316.4L293.1 316.5L294.1 316.6L295.2 316.6L296.2 316.7L297.3 316.8L298.4 316.9L299.4 317.0L300.5 317.1L301.5 317.1L302.6 317.1L303.6 317.2L304.7 317.3L305.8 317.3L306.8 317.4L307.9 317.4L308.9 317.5L310.0 317.5L311.1 317.5L312.1 317.6L313.2 317.6L314.2 317.7L315.3 317.7L316.4 317.7L317.4 317.8L318.5 317.8L319.5 317.8L320.6 317.8L321.6 317.8L322.7 317.8L323.8 317.9L324.8 317.9L325.9 317.9L326.9 317.9L328.0 317.9L329.1 317.9L330.1 317.9L331.2 317.9L332.2 317.9L333.3 317.9L334.4 317.9L335.4 317.9L336.5 318.0L337.5 318.0L338.6 318.0L339.6 318.0L340.7 318.0L341.8 318.0L342.8 318.0L343.9 318.0L344.9 318.0L346.0 318.0L347.1 318.0L348.1 318.0L349.2 318.0L350.2 318.0L351.3 318.0L352.4 318.0L353.4 318.0L354.5 318.0L355.5 318.0L356.6 318.0L357.6 318.0L358.7 318.0L359.8 318.0L360.8 318.0L361.9 318.0L362.9 318.0L364.0 318.0L365.1 318.0L366.1 318.0L367.2 318.0L368.2 318.0L369.3 318.0L370.4 318.0L371.4 318.0L372.5 318.0L373.5 318.0L374.6 318.0L375.6 318.0L376.7 318.0L377.8 318.0L378.8 318.0L379.9 318.0L380.9 318.0L382.0 318.0L383.1 318.0L384.1 318.0L385.2 318.0L386.2 318.0L387.3 318.0L388.4 318.0L389.4 318.0L390.5 318.0L391.5 318.0L392.6 318.0L393.6 318.0L394.7 318.0L395.8 318.0L396.8 318.0L397.9 318.0L398.9 318.0L400.0 318.0L401.1 318.0L402.1 318.0L403.2 318.0L404.2 318.0L405.3 318.0L406.4 318.0L407.4 318.0L408.5 317.9L409.5 317.9L410.6 317.9L411.6 317.9L412.7 317.9L413.8 317.9L414.8 317.9L415.9 317.9L416.9 317.9L418.0 317.9L419.1 317.9L420.1 317.9L421.2 317.9L422.2 317.8L423.3 317.8L424.4 317.8L425.4 317.8L426.5 317.7L427.5 317.7L428.6 317.7L429.6 317.7L430.7 317.6L431.8 317.6L432.8 317.5L433.9 317.5L434.9 317.4L436.0 317.4L437.1 317.4L438.1 317.3L439.2 317.3L440.2 317.2L441.3 317.1L442.4 317.1L443.4 317.0L444.5 317.0L445.5 316.9L446.6 316.8L447.6 316.7L448.7 316.6L449.8 316.5L450.8 316.4L451.9 316.3L452.9 316.2L454.0 316.1L455.1 315.9L456.1 315.7L457.2 315.6L458.2 315.4L459.3 315.3L460.4 315.2L461.4 315.0L462.5 314.8L463.5 314.6L464.6 314.4L465.6 314.3L466.7 314.1L467.8 314.0L468.8 313.8L469.9 313.6L470.9 313.3L472.0 313.1L473.1 312.9L474.1 312.7L475.2 312.5L476.2 312.3L477.3 312.0L478.4 311.7L479.4 311.4L480.5 311.1L481.5 310.9L482.6 310.7L483.6 310.5L484.7 310.3L485.8 310.0L486.8 309.7L487.9 309.4L488.9 309.2L490.0 309.1L491.1 308.9L492.1 308.7L493.2 308.5L494.2 308.2L495.3 308.0L496.4 307.9L497.4 307.8L498.5 307.7L499.5 307.5L500.6 307.3L501.6 307.1L502.7 306.9L503.8 306.8L504.8 306.7L505.9 306.6L506.9 306.6L508.0 306.4L509.1 306.2L510.1 306.1L511.2 306.1L512.2 306.1L513.3 306.2L514.4 306.2L515.4 306.2L516.5 306.1L517.5 306.1L518.6 306.2L519.6 306.4L520.7 306.6L521.8 306.7L522.8 306.8L523.9 306.8L524.9 306.9L526.0 307.1L527.1 307.3L528.1 307.5L529.2 307.7L530.2 307.8L531.3 307.9L532.4 308.1L533.4 308.3L534.5 308.5L535.5 308.8L536.6 309.0L537.6 309.1L538.7 309.3L539.8 309.5L540.8 309.7L541.9 310.0L542.9 310.3L544.0 310.6L545.1 310.7L546.1 310.9L547.2 311.2L548.2 311.4L549.3 311.7L550.4 312.0L551.4 312.3L552.5 312.5L553.5 312.7L554.6 312.9L555.6 313.1L556.7 313.4L557.8 313.7L558.8 313.9L559.9 314.0L560.9 314.2L562.0 314.3L563.1 314.6L564.1 314.8L565.2 315.0L566.2 315.1L567.3 315.2L568.4 315.3L569.4 315.5L570.5 315.6L571.5 315.8L572.6 315.9L573.6 316.0L574.7 316.1L575.8 316.2L576.8 316.3L577.9 316.5L578.9 316.6L580.0 316.7L581.1 316.8L582.1 316.8L583.2 316.9L584.2 317.0L585.3 317.1L586.4 317.2L587.4 317.3L588.5 317.3L589.5 317.3L590.6 317.4L591.6 317.5L592.7 317.5L593.8 317.6L594.8 317.6L595.9 317.6L596.9 317.6L598.0 317.7L599.1 317.7L600.1 317.7L601.2 317.8L602.2 317.8L603.3 317.8L604.4 317.8L605.4 317.8L606.5 317.8L607.5 317.9L608.6 317.9L609.6 317.9L610.7 317.9L611.8 317.9L612.8 317.9L613.9 317.9L614.9 317.9L616.0 317.9L617.1 317.9L618.1 317.9L619.2 317.9L620.2 318.0L621.3 318.0L622.4 318.0L623.4 318.0L624.5 318.0L625.5 318.0L626.6 318.0L627.6 318.0L628.7 318.0L629.8 318.0L630.8 318.0L631.9 318.0L632.9 318.0L634.0 318.0L635.1 318.0L636.1 318.0L637.2 318.0L638.2 318.0L639.3 318.0L640.4 318.0L641.4 318.0L642.5 318.0L643.5 318.0L644.6 318.0L645.6 318.0L646.7 318.0L647.8 318.0L648.8 318.0L649.9 318.0L650.9 318.0L652.0 318.0L653.1 318.0L654.1 318.0L655.2 318.0L656.2 318.0L657.3 318.0L658.4 318.0L659.4 318.0L660.5 318.0L661.5 318.0L662.6 318.0L663.6 318.0L664.7 318.0L665.8 318.0L666.8 318.0L667.9 318.0L668.9 318.0L670.0 318.0L671.1 318.0L672.1 318.0L673.2 318.0L674.2 318.0L675.3 318.0L676.4 318.0L677.4 318.0L678.5 318.0L679.5 318.0L680.6 318.0L681.6 318.0L682.7 318.0L683.8 318.0L684.8 318.0L685.9 318.0L686.9 318.0L688.0 318.0L689.1 318.0L690.1 318.0L691.2 318.0L692.2 318.0L693.3 318.0L694.4 318.0L695.4 318.0L696.5 318.0L697.5 318.0L698.6 318.0L699.6 318.0"/>
  <path class="axis" d="M40 318H700"/>
  <text class="th" x="44" y="248">t = 64</text><text class="t2" x="692" y="248" text-anchor="end">half reflected, half transmitted</text>
  <text class="t2" x="59.4" y="338" text-anchor="middle">-80</text>
  <text class="t2" x="137.1" y="338" text-anchor="middle">-60</text>
  <text class="t2" x="214.7" y="338" text-anchor="middle">-40</text>
  <text class="t2" x="292.4" y="338" text-anchor="middle">-20</text>
  <text class="t2" x="370.0" y="338" text-anchor="middle">0</text>
  <text class="t2" x="447.6" y="338" text-anchor="middle">20</text>
  <text class="t2" x="525.3" y="338" text-anchor="middle">40</text>
  <text class="t2" x="602.9" y="338" text-anchor="middle">60</text>
  <text class="t2" x="680.6" y="338" text-anchor="middle">80</text>
  <text class="t2" x="370" y="358" text-anchor="middle">position (bohr); orange: barrier, 1 bohr wide and 1 hartree high</text>
</svg>
<figcaption>Probability density from the code above. The packet carries 0.72 hartree against a 1 hartree barrier. In the middle frame the fringes are spaced π/k ≈ 2.6 bohr, the half wavelength of the electron.</figcaption>
</figure>

Compare the simulated transmission, 0.543, with the plane-wave value at $k_0$,

$$ T(E) = \left[ 1 + \frac{V_0^2 \sinh^2(\kappa a)}{4E(V_0 - E)} \right]^{-1}, \qquad \kappa = \sqrt{2(V_0 - E)}, $$

which gives 0.545. A packet is a superposition of momenta, and averaging $T(k)$ over this packet's momentum distribution gives 0.544.

> **Check the grid before blaming the physics.** With 2,048 points instead of 2,200 the same code returns 0.502. The spacing is then 0.098, the condition `abs(x) < a/2` selects 11 cells, and the barrier is really 1.07 wide. The formula with that width gives 0.502 too. A discontinuous potential is only as accurate as its edges, so align them with cell boundaries or smooth them over a cell.
{: .warning }

The FFT also imposes **periodic boundaries**: a packet leaving one side re-enters on the other. Make the box large enough, as here, or add a **complex absorbing potential** $-iW(x)$ near the edges. And the grid must resolve the largest momentum present, $k_{\max} = \pi/\Delta x$. To vary the packet and the barrier by hand, use the lab in [Systems and Phenomena](../quantum-mechanics/systems-and-phenomena.html).

### Crank–Nicolson

Crank–Nicolson uses the Cayley (Padé [1/1]) approximation of the exponential:

$$ \left(1 + \frac{i\Delta t}{2}\hat{H}\right) \psi^{n+1} = \left(1 - \frac{i\Delta t}{2}\hat{H}\right) \psi^{n}. $$

For Hermitian $\hat{H}$ the resulting map is exactly unitary and unconditionally stable, with second-order accuracy. It needs a linear solve every step. With a finite-difference $\hat{H}$ the matrix is sparse (tridiagonal in 1D), so factorize it **once** and reuse the factors. Never form a dense matrix or call `np.linalg.solve` in the loop.

```python
from scipy import sparse
from scipy.sparse.linalg import splu

def fd_hamiltonian(V, dx):
    off = np.full(len(V) - 1, -0.5 / dx**2)
    return sparse.diags([off, 1.0 / dx**2 + V, off], [-1, 0, 1], format="csc")

dt = 0.02
H = fd_hamiltonian(V, dx)
I = sparse.identity(len(V), format="csc")
lu = splu((I + 0.5j * dt * H).tocsc())       # factorize once: O(n) for tridiagonal
B = (I - 0.5j * dt * H).tocsc()

psi = wavepacket(x0=-40.0, k0=k0, sigma=5.0)
for _ in range(4000):
    psi = lu.solve(B @ psi)                  # each step is O(n)
```

The boundaries are now hard walls instead of periodic, and the transmission is again 0.543.

### Choosing a propagator

<figure class="fig">
<svg viewBox="0 0 720 392" role="img" aria-label="Log-log plot of wavefunction error against time step for four propagators">
  <path class="grid" d="M60 307.9H700"/><text class="t2" x="52" y="311.9" text-anchor="end">10⁻¹⁰</text>
  <path class="grid" d="M60 255.6H700"/><text class="t2" x="52" y="259.6" text-anchor="end">10⁻⁸</text>
  <path class="grid" d="M60 203.3H700"/><text class="t2" x="52" y="207.3" text-anchor="end">10⁻⁶</text>
  <path class="grid" d="M60 151.0H700"/><text class="t2" x="52" y="155.0" text-anchor="end">10⁻⁴</text>
  <path class="grid" d="M60 98.7H700"/><text class="t2" x="52" y="102.7" text-anchor="end">10⁻²</text>
  <path class="grid" d="M60 46.5H700"/><text class="t2" x="52" y="50.5" text-anchor="end">10⁰</text>
  <path class="grid" d="M60.0 34V334"/><text class="t2" x="60.0" y="352" text-anchor="middle">0.001</text>
  <path class="grid" d="M297.1 34V334"/><text class="t2" x="297.1" y="352" text-anchor="middle">0.01</text>
  <path class="grid" d="M534.3 34V334"/><text class="t2" x="534.3" y="352" text-anchor="middle">0.1</text>
  <path class="axis" d="M60 34V334H700"/>
  <text class="t2" x="380" y="372" text-anchor="middle">time step (atomic units)</text>
  <text class="t2" x="20" y="20">error after one period</text>
  <path class="s4" d="M675.1 42.6L633.4 42.8L603.7 43.3L562.0 45.0L532.4 47.4L490.6 52.8L461.0 58.0L419.2 66.4L389.6 72.7L347.8 81.8L318.2 88.3L276.5 97.5L246.8 104.0L205.1 113.2L175.4 119.8L133.7 129.0L104.1 135.5"/>
  <circle class="f4" cx="675.1" cy="42.6" r="3"/>
  <circle class="f4" cx="633.4" cy="42.8" r="3"/>
  <circle class="f4" cx="603.7" cy="43.3" r="3"/>
  <circle class="f4" cx="562.0" cy="45.0" r="3"/>
  <circle class="f4" cx="532.4" cy="47.4" r="3"/>
  <circle class="f4" cx="490.6" cy="52.8" r="3"/>
  <circle class="f4" cx="461.0" cy="58.0" r="3"/>
  <circle class="f4" cx="419.2" cy="66.4" r="3"/>
  <circle class="f4" cx="389.6" cy="72.7" r="3"/>
  <circle class="f4" cx="347.8" cy="81.8" r="3"/>
  <circle class="f4" cx="318.2" cy="88.3" r="3"/>
  <circle class="f4" cx="276.5" cy="97.5" r="3"/>
  <circle class="f4" cx="246.8" cy="104.0" r="3"/>
  <circle class="f4" cx="205.1" cy="113.2" r="3"/>
  <circle class="f4" cx="175.4" cy="119.8" r="3"/>
  <circle class="f4" cx="133.7" cy="129.0" r="3"/>
  <circle class="f4" cx="104.1" cy="135.5" r="3"/>
  <path class="s1" d="M675.1 63.7L633.4 72.9L603.7 79.4L562.0 88.6L532.4 95.2L490.6 104.4L461.0 110.9L419.2 120.1L389.6 126.6L347.8 135.9L318.2 142.4L276.5 151.6L246.8 158.1L205.1 167.3L175.4 173.9L133.7 183.1L104.1 189.6"/>
  <circle class="f1" cx="675.1" cy="63.7" r="3"/>
  <circle class="f1" cx="633.4" cy="72.9" r="3"/>
  <circle class="f1" cx="603.7" cy="79.4" r="3"/>
  <circle class="f1" cx="562.0" cy="88.6" r="3"/>
  <circle class="f1" cx="532.4" cy="95.2" r="3"/>
  <circle class="f1" cx="490.6" cy="104.4" r="3"/>
  <circle class="f1" cx="461.0" cy="110.9" r="3"/>
  <circle class="f1" cx="419.2" cy="120.1" r="3"/>
  <circle class="f1" cx="389.6" cy="126.6" r="3"/>
  <circle class="f1" cx="347.8" cy="135.9" r="3"/>
  <circle class="f1" cx="318.2" cy="142.4" r="3"/>
  <circle class="f1" cx="276.5" cy="151.6" r="3"/>
  <circle class="f1" cx="246.8" cy="158.1" r="3"/>
  <circle class="f1" cx="205.1" cy="167.3" r="3"/>
  <circle class="f1" cx="175.4" cy="173.9" r="3"/>
  <circle class="f1" cx="133.7" cy="183.1" r="3"/>
  <circle class="f1" cx="104.1" cy="189.6" r="3"/>
  <path class="s2" d="M276.5 180.2L246.8 193.3L205.1 211.7L175.4 224.8L133.7 243.2L104.1 256.3"/>
  <circle class="f2" cx="276.5" cy="180.2" r="3"/>
  <circle class="f2" cx="246.8" cy="193.3" r="3"/>
  <circle class="f2" cx="205.1" cy="211.7" r="3"/>
  <circle class="f2" cx="175.4" cy="224.8" r="3"/>
  <circle class="f2" cx="133.7" cy="243.2" r="3"/>
  <circle class="f2" cx="104.1" cy="256.3" r="3"/>
  <path class="s3" d="M675.1 79.4L633.4 98.0L603.7 111.1L562.0 129.5L532.4 142.6L490.6 161.0L461.0 174.1L419.2 192.5L389.6 205.6L347.8 224.0L318.2 237.0L276.5 255.5L246.8 268.5L205.1 286.9L175.4 300.0L133.7 318.4L104.1 331.6"/>
  <circle class="f3" cx="675.1" cy="79.4" r="3"/>
  <circle class="f3" cx="633.4" cy="98.0" r="3"/>
  <circle class="f3" cx="603.7" cy="111.1" r="3"/>
  <circle class="f3" cx="562.0" cy="129.5" r="3"/>
  <circle class="f3" cx="532.4" cy="142.6" r="3"/>
  <circle class="f3" cx="490.6" cy="161.0" r="3"/>
  <circle class="f3" cx="461.0" cy="174.1" r="3"/>
  <circle class="f3" cx="419.2" cy="192.5" r="3"/>
  <circle class="f3" cx="389.6" cy="205.6" r="3"/>
  <circle class="f3" cx="347.8" cy="224.0" r="3"/>
  <circle class="f3" cx="318.2" cy="237.0" r="3"/>
  <circle class="f3" cx="276.5" cy="255.5" r="3"/>
  <circle class="f3" cx="246.8" cy="268.5" r="3"/>
  <circle class="f3" cx="205.1" cy="286.9" r="3"/>
  <circle class="f3" cx="175.4" cy="300.0" r="3"/>
  <circle class="f3" cx="133.7" cy="318.4" r="3"/>
  <circle class="f3" cx="104.1" cy="331.6" r="3"/>
  <path class="s2 dash" d="M315.1 163.4L315.1 34.0"/>
  <text class="t2" x="323.1" y="166.4" text-anchor="start">RK4 diverges past here</text>
  <text class="th" x="240.2" y="94.0" text-anchor="end">Crank–Nicolson</text>
  <text class="th" x="201.3" y="155.2" text-anchor="end">Strang splitting</text>
  <text class="th" x="256.2" y="215.4" text-anchor="start">RK4</text>
  <text class="th" x="542.2" y="158.6" text-anchor="start">4th-order splitting</text>
</svg>
<figcaption>A displaced Gaussian in a harmonic trap, propagated for one classical period on a 128-point Fourier grid and compared with the exact state. Slopes 2 and 4 show the order of each method. RK4 is accurate where it is stable, but it has no gradual failure: past the limit set by the largest eigenvalue on the grid (238 hartree here) it diverges, however smooth the wavefunction is. Every other curve stays at norm 1 for any step.</figcaption>
</figure>

| Method | Order | Unitary | Cost per step | Best for |
|---|---|---|---|---|
| Split-operator (Strang) | 2 (higher with compositions) | Exactly | 2 FFTs | Smooth potentials, periodic or large boxes |
| Crank–Nicolson | 2 | Exactly | Sparse solve | Finite-difference and finite-element grids, hard walls |
| Chebyshev expansion | Spectral | To machine precision | Many $\hat{H}\psi$ products | Long steps with time-independent $\hat{H}$ |
| Short-iterative Lanczos / Krylov | Adaptive | To tolerance | $m$ products of $\hat{H}\psi$ | Large sparse $\hat{H}$, including many-body |
| RK4 | 4 | No (slow norm drift); stable only for $\Delta t < 2.83/E_{\max}$ | 4 products of $\hat{H}\psi$ | Prototypes, coarse grids |

For time-dependent Hamiltonians, such as a laser pulse coupling as $-\mathbf{E}(t)\cdot\mathbf{r}$, use midpoint-in-time evaluation or Magnus expansions to keep the method's order.

### Imaginary-time propagation

Substituting $t \to -i\tau$ turns the propagator into $e^{-\hat{H}\tau}$, which damps each eigencomponent as $e^{-E_n \tau}$. Propagating any starting state that overlaps the ground state and renormalizing each step converges to the **ground state**. Orthogonalizing against lower states gives the excited states one at a time. The split-operator code above does this with `dt` replaced by `-1j * dtau`. The same idea underlies diffusion Monte Carlo and imaginary-time TEBD for tensor networks.

## Density Functional Theory (DFT)

For $N$ interacting electrons the wavefunction depends on $3N$ coordinates, and storing it on any grid is impossible beyond a few electrons. **Density functional theory** reformulates the problem in terms of the electron density $\rho(\mathbf{r})$, which has three coordinates. Two theorems underpin it:

1. **Hohenberg–Kohn I.** The ground-state density determines the external potential up to a constant, and therefore every ground-state property.
2. **Hohenberg–Kohn II.** A universal functional $E[\rho]$ exists whose minimum over valid densities is the exact ground-state energy.

The theorems say nothing about what the functional looks like. The **Kohn–Sham** construction makes DFT practical by introducing a fictitious system of *non-interacting* electrons with the same density. Its kinetic energy $T_s$ is computed exactly from orbitals, and everything that is not known exactly goes into one term, the **exchange–correlation energy** $E_{xc}$:

$$ E[\rho] = T_s[\rho] + \int v_{\text{ext}}(\mathbf{r})\, \rho(\mathbf{r})\, d\mathbf{r} + \frac{1}{2} \iint \frac{\rho(\mathbf{r})\, \rho(\mathbf{r}')}{\lvert \mathbf{r} - \mathbf{r}' \rvert}\, d\mathbf{r}\, d\mathbf{r}' + E_{xc}[\rho]. $$

Minimizing with respect to the orbitals gives the **Kohn–Sham equations**:

$$ \left[ -\frac{1}{2} \nabla^2 + v_{\text{ext}}(\mathbf{r}) + v_H(\mathbf{r}) + v_{xc}(\mathbf{r}) \right] \phi_i(\mathbf{r}) = \varepsilon_i\, \phi_i(\mathbf{r}), \qquad \rho(\mathbf{r}) = \sum_{i}^{\text{occ}} f_i \lvert \phi_i(\mathbf{r}) \rvert^2, $$

$$ v_H(\mathbf{r}) = \int \frac{\rho(\mathbf{r}')}{\lvert \mathbf{r} - \mathbf{r}' \rvert}\, d\mathbf{r}', \qquad v_{xc}(\mathbf{r}) = \frac{\delta E_{xc}[\rho]}{\delta \rho(\mathbf{r})}. $$

Here $f_i$ are occupation numbers. The effective potential depends on the density, and the density depends on the orbitals, so the equations must be solved **self-consistently**.

### The self-consistent field loop

```mermaid
flowchart TD
    G["Initial density rho_in<br/>(superposed atomic densities)"] --> V["Build v_eff = v_ext + v_H[rho_in] + v_xc[rho_in]"]
    V --> S["Solve Kohn-Sham eigenproblem<br/>for occupied orbitals phi_i"]
    S --> R["New density rho_out = sum_i f_i abs(phi_i)^2"]
    R --> C{"Change in density<br/>below tolerance?"}
    C -->|"no"| M["Mix densities<br/>(linear, Pulay/DIIS, Broyden, Kerker)"]
    M --> V
    C -->|"yes"| E["Total energy, forces, stress,<br/>band structure, properties"]
```

Feeding $\rho_{\text{out}}$ straight back in usually oscillates or diverges ("charge sloshing", which is worst in large metallic systems). **Density mixing** is therefore essential. Simple linear mixing, $\rho_{\text{in}} \leftarrow (1-\alpha)\rho_{\text{in}} + \alpha\rho_{\text{out}}$, is robust but slow. Pulay/DIIS and Broyden methods extrapolate from the history of residuals. Kerker preconditioning damps long-wavelength charge oscillations in metals.

{% include lab.html id="scf-loop" title="Reaching self-consistency" caption="Six electrons in a one-dimensional trap, starting from a density pushed two bohr to the right. With linear mixing at α = 0.4 the loop settles in about 50 iterations. Raise α to 0.8: the charge now sloshes from side to side for ever, because each step overcorrects the last. Lower α to 0.1 and it is safe but slow. Then switch to Pulay, which uses the history of errors, and try both values again." %}

The Kohn–Sham solver below treats four electrons in a 1D harmonic trap. It uses a soft-Coulomb interaction $1/\sqrt{(x-x')^2 + 1}$, the standard regularization for 1D model systems, and a placeholder local exchange term.

```python
import numpy as np
from scipy.linalg import eigh_tridiagonal

n, L, N_el = 401, 20.0, 4                       # grid points, box length, electrons
x = np.linspace(-L / 2, L / 2, n)
dx = x[1] - x[0]
v_ext = 0.5 * x**2
w = 1.0 / np.sqrt((x[:, None] - x[None, :]) ** 2 + 1.0)   # soft-Coulomb kernel

def v_hartree(rho):
    return w @ rho * dx

def v_xc(rho):
    # Dirac/LDA exchange form -(3 rho / pi)^(1/3), used here as a model term;
    # quantitative 1D work uses a functional fitted to the 1D soft-Coulomb gas.
    return -(3.0 * rho / np.pi) ** (1.0 / 3.0)

def kohn_sham_orbitals(v_eff, n_occ):
    diag = 1.0 / dx**2 + v_eff                 # finite-difference -1/2 d^2/dx^2 + v_eff
    off = np.full(n - 1, -0.5 / dx**2)
    eps, phi = eigh_tridiagonal(diag, off, select="i", select_range=(0, n_occ - 1))
    return eps, phi / np.sqrt(dx)              # normalize: sum |phi|^2 dx = 1

rho = np.exp(-x**2)
rho *= N_el / (rho.sum() * dx)                 # initial guess with the right electron count
for it in range(1, 201):
    v_eff = v_ext + v_hartree(rho) + v_xc(rho)
    eps, phi = kohn_sham_orbitals(v_eff, N_el // 2)
    rho_out = 2.0 * np.sum(phi**2, axis=1)     # spin-paired: 2 electrons per orbital
    if np.max(np.abs(rho_out - rho)) < 1e-8:
        break
    rho = 0.7 * rho + 0.3 * rho_out            # linear mixing
print(f"converged in {it} iterations, eigenvalues {eps.round(4)}")   # ~60 iterations
```

In 3D production codes the same loop runs with plane waves or Gaussians, $k$-point sampling of the Brillouin zone, and pseudopotentials. A real molecule takes less code still, using [PySCF](https://pyscf.org/):

```python
from pyscf import gto, dft

mol = gto.M(atom="O 0 0 0.117; H 0 0.757 -0.469; H 0 -0.757 -0.469", basis="def2-svp")
mf = dft.RKS(mol)
mf.xc = "r2scan"               # any Libxc functional name: "pbe", "b3lyp", "wb97m-v", ...
energy = mf.kernel()           # runs the SCF loop above: -76.31729 Ha
```

### Exchange–correlation functionals

Everything about DFT's accuracy lies in $E_{xc}$. Perdew's "Jacob's ladder" orders approximations by the ingredients they use. Each rung adds accuracy and cost:

| Rung | Ingredients | Examples | Character |
|---|---|---|---|
| LDA | $\rho$ | SVWN, PW92 | Overbinds; good densities for nearly uniform systems |
| GGA | $\rho$, $\nabla\rho$ | PBE, PBEsol, BLYP | Solid-state workhorse; underestimates band gaps |
| meta-GGA | $+\ \tau$ (kinetic-energy density) | SCAN, r2SCAN | Better energetics at near-GGA cost; r2SCAN fixes SCAN's numerical instability |
| Hybrid | $+$ exact (Hartree–Fock) exchange | B3LYP, PBE0, HSE06, ωB97X-V | Better gaps and barriers; much costlier in plane waves |
| Double hybrid | $+$ MP2-like correlation | B2PLYP, DSD-PBEP86 | Near-chemical accuracy for molecules |

The systematic failures are well characterized:

- **Band gaps.** GGAs underestimate them by 30–50%. Range-separated hybrids such as HSE06, or GW, correct this.
- **Self-interaction error.** An electron partly repels itself, which over-delocalizes charge and biases barrier heights.
- **Dispersion.** Van der Waals attraction is missing from semilocal functionals. Add an empirical correction (Grimme D3/D4) or use a nonlocal functional (VV10, rVV10).
- **Strong correlation.** Transition-metal oxides and bond breaking need DFT+U, DMFT, or wavefunction methods (see [Electronic Structure Beyond DFT](electronic-structure-beyond-dft.html)).

### DFT in practice

| Choice | Options | Notes |
|---|---|---|
| Basis | Plane waves + pseudopotentials / PAW (VASP, Quantum ESPRESSO, ABINIT, CASTEP) | Periodic solids; converge the kinetic-energy cutoff |
| | Gaussians / numerical atomic orbitals (PySCF, ORCA, Gaussian, FHI-aims, SIESTA) | Molecules; converge the basis set (def2-, cc-pVXZ families) |
| | Real-space grids (GPAW, Octopus) | Finite systems and real-time TDDFT |
| | Mixed Gaussian and plane-wave (CP2K) | Large condensed-phase *ab initio* MD |
| Brillouin zone | Monkhorst–Pack $k$-point meshes | Metals need dense meshes and smearing |
| Scaling | Cubic in system size (orthogonalization and diagonalization) | Linear-scaling methods exist for insulators; GPU ports are now standard in the major codes |

DFT calculations also generate the training data for [machine-learned interatomic potentials](ml-for-physics.html#machine-learned-interatomic-potentials), which reuse DFT accuracy for MD at far lower cost. Large open DFT datasets, such as the Materials Project and Meta's OMat24 and OMol25, now serve as shared training sets.

## Many-Body Lattice Methods

For strongly correlated lattice models (Hubbard, Heisenberg, and related models), mean-field DFT is inadequate. Several methods work directly with the many-body Hilbert space:

| Method | Idea | Reach |
|---|---|---|
| **Exact diagonalization** | Build $\hat{H}$ in a symmetry-reduced basis and find the low eigenstates with Lanczos | About 40–50 spins on large machines; exact benchmarks (e.g. QuSpin) |
| **DMRG / matrix product states** | Variationally optimize a low-entanglement tensor-network ansatz | Near-exact for 1D and quasi-1D systems; ground states, TEBD/TDVP dynamics (ITensor, TeNPy, block2) |
| **PEPS and other 2D tensor networks** | Tensor networks with area-law entanglement in 2D | Active research; costly contractions |
| **Quantum Monte Carlo** | Stochastic sampling (SSE, AFQMC, determinant QMC) | Large systems where there is no sign problem; see [Quantum Monte Carlo](monte-carlo-and-md.html#quantum-monte-carlo) |
| **Neural quantum states** | Neural-network wavefunction optimized with VMC | Frustrated 2D models; see [Machine Learning for Physics](ml-for-physics.html#other-directions) |

Quantum computers are a potential long-term route to simulating strongly correlated quantum systems. The algorithms (Trotterized time evolution, phase estimation, variational methods) are covered in [Qubits to Hardware](../../technology/quantumcomputing.html#modern-quantum-algorithms-beyond-the-classics).

## See also

- [Quantum Mechanics](../quantum-mechanics/): the Schrödinger equation, operators, and analytic solutions these methods reproduce.
- [Quantum Mechanics: Computational Methods](../quantum-mechanics/qm-computational-methods.html): numerical techniques from the quantum-mechanics side.
- [Electronic Structure Beyond DFT](electronic-structure-beyond-dft.html): Hartree–Fock, MP2, coupled cluster, and TD-DFT excited states.
- [Condensed Matter Physics](../condensed-matter/): band structure and electronic properties of solids.
- [Monte Carlo &amp; Molecular Dynamics](monte-carlo-and-md.html): variational and diffusion Monte Carlo, and *ab initio* MD.
