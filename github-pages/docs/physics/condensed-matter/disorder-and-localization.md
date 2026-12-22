---
layout: docs
title: "Condensed Matter: Disorder & Localization"
description: "How disorder and quantum interference turn metals into insulators: Anderson and weak localization, the mobility edge, scaling theory, and many-body localization."
permalink: /docs/physics/condensed-matter/disorder-and-localization.html
---

Scatter a wave off enough random obstacles and it can stop spreading altogether. For electrons this means an insulator with no band gap and no interactions, produced by interference alone. This page follows **Anderson localization** from its faint precursor in good metals, through the metal-insulator transition in three dimensions and the scaling theory that ties it together, to **many-body localization**, the interacting version whose very existence as a phase is still disputed.

## Why disorder matters

In a perfect crystal Bloch's theorem guarantees extended eigenstates, so a
partially filled band is a perfect conductor at $T = 0$. Real metals have finite
resistance because electrons scatter from phonons and defects. In the
semiclassical (Drude-Boltzmann) picture an electron travels a **mean free path**
$\ell = v_F\tau$ between elastic collisions, and over many collisions its motion
becomes diffusive with diffusion constant $D = v_F^2\tau/d$ in $d$ dimensions. The
conductivity is

$$\sigma = \frac{ne^2\tau}{m} = e^2\,\nu(E_F)\,D,$$

the second form (the Einstein relation) using the density of states per unit
volume $\nu(E_F)$. In this picture disorder only *limits* the conductivity.

In 1958 P. W. Anderson showed that the picture is incomplete. When disorder is
strong enough, or in low enough dimension for *any* disorder, interference between
scattered partial waves makes eigenstates **exponentially localized**:

$$|\psi(\mathbf{r})| \sim \exp\left(-\frac{|\mathbf{r} - \mathbf{r}_0|}{\xi}\right),$$

with **localization length** $\xi$. A localized electron carries no dc current at
$T = 0$, so $\sigma \to 0$ even though the density of states at $E_F$ is finite.
The result is an insulator produced by disorder alone. Anderson shared the 1977
Nobel Prize partly for this work, and the effect has since been observed for
electrons, light, sound, and ultracold atoms.

Operate the simplest case first: one electron on a chain of sites with random energies.

{% include lab.html id="anderson-localization" title="Eigenstates of a disordered chain" caption="Raise the disorder and watch the state shrink. Turn on the logarithmic scale: straight slopes mean exponential decay. Below about W = 0.5 t the localization length exceeds the chain, and the states look extended although they are not. The dashed line in the right panel is Thouless's weak-disorder formula; the points are computed from a chain of 400,000 sites." %}

### Length scales and regimes

Localization physics is organized by comparing a few lengths with each other and
with the sample size $L$:

| Length | Definition | Physical meaning |
|---|---|---|
| Fermi wavelength $\lambda_F$ | $2\pi/k_F$ | Scale of quantum interference |
| Mean free path $\ell$ | $v_F\tau$ | Distance between elastic collisions |
| Phase-coherence length $L_\phi$ | $\sqrt{D\tau_\phi}$ | Distance over which phase memory survives inelastic scattering |
| Localization length $\xi$ | decay length of eigenstates | Size of a localized state |
| Thermal length $L_T$ | $\sqrt{\hbar D/k_BT}$ | Scale set by thermal energy smearing |

| Regime | Condition | Behaviour |
|---|---|---|
| Ballistic | $L < \ell$ | Conductance set by the number of channels (Landauer) |
| Diffusive, weakly disordered | $\ell < L$, $k_F\ell \gg 1$, $L < \xi$ | Ohmic, with small interference corrections (weak localization) |
| Strongly localized | $L > \xi$ | Conductance $\sim e^{-2L/\xi}$; insulating at $T = 0$ |
| Mesoscopic | $L \lesssim L_\phi$ | Sample-specific fluctuations of order $e^2/h$ (universal conductance fluctuations) |

The **Ioffe-Regel criterion** $k_F\ell \sim 1$ marks where the semiclassical
picture must fail: the mean free path cannot be shorter than a wavelength.

A useful dimensionless measure is the **Thouless conductance**
$g = E_{\text{Th}}/\delta$, the ratio of the Thouless energy $E_{\text{Th}} = \hbar D/L^2$
(the inverse time to diffuse across the sample) to the mean level spacing
$\delta = 1/(\nu L^d)$. It equals the conductance in units of $e^2/h$ up to a
numerical factor. Eigenstates are extended when $g \gg 1$ (levels hybridize across
the sample) and localized when $g \ll 1$. How $g$ changes with $L$ is the content
of the [scaling theory](#scaling-theory-of-localization).

## Anderson localization

### The Anderson model

The canonical model is a tight-binding lattice with random on-site energies,

$$H = \sum_i \varepsilon_i\, c_i^\dagger c_i - t\sum_{\langle ij\rangle}\left(c_i^\dagger c_j + \text{h.c.}\right),$$

where $t$ is the nearest-neighbour hopping and the $\varepsilon_i$ are independent
random variables, conventionally drawn from a box distribution of width $W$:

$$P(\varepsilon_i) = \frac{1}{W} \quad \text{for} \quad -\frac{W}{2} \le \varepsilon_i \le \frac{W}{2}.$$

The control parameter is the dimensionless disorder strength $W/t$. At $W = 0$ the
model is a clean band of width $2zt$ ($z$ the coordination number) with all states
extended.

### The localization transition

Hopping delocalizes; disorder localizes. An electron on a site of energy
$\varepsilon_i$ tunnels efficiently only to a neighbour whose energy lies within
about $t$ of its own. When the typical mismatch $W$ greatly exceeds $t$, such
resonances are rare and the electron is trapped. Anderson's analysis of the
convergence of the locator (strong-disorder) expansion showed that above a
critical disorder every eigenstate is localized:

$$\frac{W}{t} > \left(\frac{W}{t}\right)_c \;\Longrightarrow\; \text{all states localized} \;\Longrightarrow\; \text{insulator}.$$

The outcome depends on dimension:

| Dimension | Critical disorder | Localization length at weak disorder |
|---|---|---|
| $d = 1$ | $W_c = 0$: any disorder localizes all states | $\xi \approx 24(4t^2 - E^2)/W^2$ lattice spacings (Thouless); anomalous near $E = 0$, where $\xi \approx 105\,t^2/W^2$ |
| $d = 2$ (orthogonal class) | $W_c = 0$: marginal | $\xi \sim \ell\,\exp(\pi k_F\ell/2)$; for $k_F\ell = 10$ and $\ell = 100$ nm this is over half a metre |
| $d = 3$ (cubic, box distribution) | $W_c \approx 16.5\,t$ | States in the band centre stay extended for $W < W_c$ |

For $W < W_c$ in three dimensions, band-centre states are extended while the
band tails are localized, and the two are separated by a mobility edge
([below](#the-mobility-edge-and-the-metal-insulator-transition)). Precisely at the
transition, eigenstates are neither extended nor localized but **multifractal**:
their moments scale as $\sum_i |\psi(i)|^{2q} \sim L^{-\tau_q}$ with a nonlinear
spectrum $\tau_q$.

### Diagnostics: participation ratio and level statistics

The **inverse participation ratio** (IPR) of a normalized eigenstate on $N$ sites,

$$P_2 = \sum_i |\psi(i)|^4,$$

measures the number of sites it occupies, $1/P_2$. An extended state has
$P_2 \sim 1/N \to 0$; a localized state has $P_2 \to \text{const}$ independent of
$N$. The code below diagonalizes the 1D Anderson chain and compares the
disorder-averaged IPR of band-centre states with the clean chain.

```python
import numpy as np

def anderson_1d(N, W, t=1.0, rng=None):
    """1D Anderson Hamiltonian: box-distributed on-site energies + NN hopping."""
    eps = rng.uniform(-W / 2, W / 2, size=N)
    return np.diag(eps) - t * (np.eye(N, k=1) + np.eye(N, k=-1))

def mean_ipr(N, W, window=0.5, samples=20, seed=0):
    """Average IPR of eigenstates with |E| < window over disorder realizations."""
    rng = np.random.default_rng(seed)
    iprs = []
    for _ in range(samples):
        evals, evecs = np.linalg.eigh(anderson_1d(N, W, rng=rng))
        sel = np.abs(evals) < window
        iprs.extend(np.sum(np.abs(evecs[:, sel]) ** 4, axis=0))
    return np.mean(iprs)

for W in (0.0, 2.0):
    for N in (250, 500, 1000, 2000):
        p2 = mean_ipr(N, W, samples=1 if W == 0 else 20)
        print(f"W={W:3.1f}  N={N:5d}  <IPR>={p2:.3e}  N*<IPR>={N * p2:7.1f}")
```

Typical output:

```text
W=0.0  N=  250  <IPR>=5.976e-03  N*<IPR>=    1.5
W=0.0  N= 2000  <IPR>=7.496e-04  N*<IPR>=    1.5
W=2.0  N=  250  <IPR>=4.511e-02  N*<IPR>=   11.3
W=2.0  N= 2000  <IPR>=3.798e-02  N*<IPR>=   76.0
```

In the clean chain $N \cdot P_2$ is constant (it equals $3/2$ for standing
waves), so the IPR falls as $1/N$. With $W = 2t$ the IPR saturates at about
$0.04$: each state occupies a few tens of sites however long the chain. (For
localization lengths comparable to $N$ the IPR still drifts, which is why
numerical work uses finite-size scaling or the transfer-matrix method, where $\xi$
is the inverse of the smallest Lyapunov exponent of a product of random
$2\times 2$ transfer matrices.)

A second diagnostic uses the spectrum alone. Localized states at nearby energies
sit in different places and do not repel, so their level spacings follow Poisson
statistics; extended states mix and show random-matrix (Wigner-Dyson) level
repulsion. The mean ratio of consecutive spacings,
$\langle r\rangle = \langle\min(s_n, s_{n+1})/\max(s_n, s_{n+1})\rangle$, needs no
unfolding of the density of states and takes the values $2\ln 2 - 1 \approx 0.386$
(Poisson), $\approx 0.531$ (GOE), $\approx 0.600$ (GUE), and $\approx 0.674$ (GSE).

## Weak localization and antilocalization

Strong localization needs strong disorder, but interference leaves a measurable
fingerprint even in good metals with $k_F\ell \gg 1$: a small, temperature- and
field-dependent correction to the Drude conductivity called **weak
localization**. It is the perturbative precursor of Anderson localization.

### Coherent backscattering

<figure class="fig">
<svg viewBox="0 0 760 280" role="img" aria-label="An electron path around a closed loop of impurities, traversed in both directions">
  <path class="s1" d="M178.2 228.3L236 202.3"/>
  <path class="f1" d="M241.8 199.7L235.8 206.4L232.8 199.7Z"/>
  <path class="s1" d="M255.7 189L302.3 131.9"/>
  <path class="f1" d="M306.3 127L304 135.7L298.3 131Z"/>
  <path class="s1" d="M306.6 112.8L267.2 60.2"/>
  <path class="f1" d="M263.4 55.2L271.3 59.6L265.4 64Z"/>
  <path class="s1" d="M249 47.3L175.2 41.2"/>
  <path class="f1" d="M169 40.7L177.5 37.7L176.9 45.1Z"/>
  <path class="s1" d="M153.1 45.8L95.7 94.1"/>
  <path class="f1" d="M90.9 98.2L94.8 90.1L99.5 95.7Z"/>
  <path class="s1" d="M85.3 112.9L93.8 170.9"/>
  <path class="f1" d="M94.7 177.1L89.9 169.5L97.1 168.4Z"/>
  <path class="s1" d="M103.6 190.8L157 223.9"/>
  <path class="f1" d="M162.4 227.2L153.4 226L157.3 219.8Z"/>
  <path class="s2 dash" d="M562.4 227.2L509 194.1"/>
  <path class="f2" d="M503.6 190.8L512.6 192L508.7 198.2Z"/>
  <path class="s2 dash" d="M494.7 177.1L486.2 119.1"/>
  <path class="f2" d="M485.3 112.9L490.1 120.5L482.9 121.6Z"/>
  <path class="s2 dash" d="M490.9 98.2L548.3 49.9"/>
  <path class="f2" d="M553.1 45.8L549.2 53.9L544.5 48.3Z"/>
  <path class="s2 dash" d="M569 40.7L642.8 46.8"/>
  <path class="f2" d="M649 47.3L640.5 50.3L641.1 42.9Z"/>
  <path class="s2 dash" d="M663.4 55.2L702.8 107.8"/>
  <path class="f2" d="M706.6 112.8L698.7 108.4L704.6 104Z"/>
  <path class="s2 dash" d="M706.3 127L659.7 184.1"/>
  <path class="f2" d="M655.7 189L658 180.3L663.7 185Z"/>
  <path class="s2 dash" d="M641.8 199.7L584 225.7"/>
  <path class="f2" d="M578.2 228.3L584.2 221.6L587.2 228.3Z"/>
  <circle class="head" cx="250" cy="196" r="7"/>
  <circle class="head" cx="312" cy="120" r="7"/>
  <circle class="head" cx="258" cy="48" r="7"/>
  <circle class="head" cx="160" cy="40" r="7"/>
  <circle class="head" cx="84" cy="104" r="7"/>
  <circle class="head" cx="96" cy="186" r="7"/>
  <circle class="head" cx="125.2" cy="247.1" r="7" opacity="0.35"/>
  <circle class="head" cx="162.3" cy="108.2" r="7" opacity="0.35"/>
  <circle class="head" cx="77.7" cy="67.8" r="7" opacity="0.35"/>
  <circle class="head" cx="217.8" cy="170.2" r="7" opacity="0.35"/>
  <circle class="head" cx="320.4" cy="57.9" r="7" opacity="0.35"/>
  <circle class="head" cx="21.6" cy="65" r="7" opacity="0.35"/>
  <circle class="head" cx="218.8" cy="74.4" r="7" opacity="0.35"/>
  <circle class="head" cx="48.1" cy="106.7" r="7" opacity="0.35"/>
  <circle class="head" cx="169.7" cy="186.5" r="7" opacity="0.35"/>
  <circle class="head" cx="335.3" cy="186.7" r="7" opacity="0.35"/>
  <circle class="head" cx="46.1" cy="162.1" r="7" opacity="0.35"/>
  <circle class="head" cx="101.7" cy="38.7" r="7" opacity="0.35"/>
  <circle class="fa" cx="170" cy="232" r="6"/>
  <text class="t2" x="182" y="256">start = end</text>
  <circle class="head" cx="650" cy="196" r="7"/>
  <circle class="head" cx="712" cy="120" r="7"/>
  <circle class="head" cx="658" cy="48" r="7"/>
  <circle class="head" cx="560" cy="40" r="7"/>
  <circle class="head" cx="484" cy="104" r="7"/>
  <circle class="head" cx="496" cy="186" r="7"/>
  <circle class="head" cx="525.2" cy="247.1" r="7" opacity="0.35"/>
  <circle class="head" cx="562.3" cy="108.2" r="7" opacity="0.35"/>
  <circle class="head" cx="477.7" cy="67.8" r="7" opacity="0.35"/>
  <circle class="head" cx="617.8" cy="170.2" r="7" opacity="0.35"/>
  <circle class="head" cx="720.4" cy="57.9" r="7" opacity="0.35"/>
  <circle class="head" cx="421.6" cy="65" r="7" opacity="0.35"/>
  <circle class="head" cx="618.8" cy="74.4" r="7" opacity="0.35"/>
  <circle class="head" cx="448.1" cy="106.7" r="7" opacity="0.35"/>
  <circle class="head" cx="569.7" cy="186.5" r="7" opacity="0.35"/>
  <circle class="head" cx="735.3" cy="186.7" r="7" opacity="0.35"/>
  <circle class="head" cx="446.1" cy="162.1" r="7" opacity="0.35"/>
  <circle class="head" cx="501.7" cy="38.7" r="7" opacity="0.35"/>
  <circle class="fa" cx="570" cy="232" r="6"/>
  <text class="t2" x="582" y="256">start = end</text>
  <text x="200" y="136" text-anchor="middle">amplitude A<tspan class="t2" dy="4">+</tspan></text>
  <text x="600" y="136" text-anchor="middle">amplitude A<tspan class="t2" dy="4">−</tspan></text>
</svg>
<figcaption>A closed path through the impurities and its time-reversed partner. Both have exactly the same length, so without a magnetic field they arrive in phase for every loop and every arrangement of impurities. That is why this interference survives averaging when all others wash out.</figcaption>
</figure>

The probability for a diffusing electron to return to its starting point is a
sum over closed paths. Every closed path has a **time-reversed partner** that
visits the same impurities in the opposite order. With time-reversal symmetry the
two amplitudes are equal, $A_+ = A_-$, so

$$|A_+ + A_-|^2 = |A_+|^2 + |A_-|^2 + 2\,\text{Re}(A_+A_-^*) = 4|A_+|^2,$$

twice the classical value $2|A_+|^2$. Enhanced return probability means reduced
forward transport, so the conductivity falls below the Drude value. In
diagrammatic language this is the sum of maximally crossed diagrams (the
**Cooperon**). The same effect appears in optics as the coherent-backscattering
cone of light reflected from a random medium.

### Size of the correction

Loops contribute from the elastic time $\tau$ up to the **phase-coherence time**
$\tau_\phi$, beyond which inelastic scattering (electron-electron,
electron-phonon) randomizes the phase. In two dimensions the correction per
square is logarithmic:

$$\Delta\sigma_{2D} = -\frac{e^2}{2\pi^2\hbar}\ln\frac{\tau_\phi}{\tau} = -\frac{e^2}{\pi h}\ln\frac{\tau_\phi}{\tau} = -\frac{2e^2}{\pi h}\ln\frac{L_\phi}{L_e},$$

with $L_e = \sqrt{D\tau}$ (spin degeneracy included). In general dimension, up to
positive numerical prefactors,

$$\Delta\sigma \propto -\frac{e^2}{h}\times
\begin{cases}
L_\phi - L_e & d = 1 \;(\text{conductance times length}), \\
\ln(L_\phi/L_e) & d = 2, \\
1/L_e - 1/L_\phi & d = 3 .
\end{cases}$$

The correction is negative in every dimension. In $d = 3$ it stays finite as
$L_\phi \to \infty$, but in $d \le 2$ it diverges. Because $\tau_\phi$ grows on
cooling (typically $\tau_\phi \propto T^{-p}$ with $p$ between 1 and 3), the
conductivity of a 1D or 2D metal decreases without bound as $T \to 0$. This is the
perturbative signature of the scaling-theory result that non-interacting,
time-reversal-symmetric electrons have **no true metal in $d \le 2$**.

### Magnetoresistance as the fingerprint

A perpendicular magnetic field gives time-reversed loops opposite Aharonov-Bohm
phases, destroying the interference once the flux through a typical coherent loop
reaches about one flux quantum. The field therefore *restores* conductance, giving
a **negative magnetoresistance** of order $e^2/h$ per square at low field. For a
2D film, Hikami, Larkin, and Nagaoka (HLN) derived

$$\sigma(B) - \sigma(0) = \alpha\,\frac{e^2}{2\pi^2\hbar}\left[\psi\!\left(\frac{1}{2} + \frac{B_\phi}{B}\right) - \ln\frac{B_\phi}{B}\right], \qquad B_\phi = \frac{\hbar}{4eL_\phi^2},$$

where $\psi$ is the digamma function. The bracket is positive and grows with $B$.
<figure class="fig">
<svg viewBox="0 0 720 330" role="img" aria-label="Change in conductance against magnetic field for weak localization, which rises, and weak antilocalization, which falls">
  <path class="grid" d="M70 244L690 244"/>
  <text class="t2" x="62" y="248.5" text-anchor="end">−0.2</text>
  <path class="grid" d="M70 184L690 184"/>
  <text class="t2" x="62" y="188.5" text-anchor="end">0</text>
  <path class="grid" d="M70 124L690 124"/>
  <text class="t2" x="62" y="128.5" text-anchor="end">0.2</text>
  <path class="grid" d="M70 64L690 64"/>
  <text class="t2" x="62" y="68.5" text-anchor="end">0.4</text>
  <path class="grid" d="M70 34L70 274"/>
  <text class="t2" x="70" y="293" text-anchor="middle">−20</text>
  <path class="grid" d="M225 34L225 274"/>
  <text class="t2" x="225" y="293" text-anchor="middle">−10</text>
  <path class="grid" d="M380 34L380 274"/>
  <text class="t2" x="380" y="293" text-anchor="middle">0</text>
  <path class="grid" d="M535 34L535 274"/>
  <text class="t2" x="535" y="293" text-anchor="middle">10</text>
  <path class="grid" d="M690 34L690 274"/>
  <text class="t2" x="690" y="293" text-anchor="middle">20</text>
  <path class="axis" d="M70 274L690 274"/>
  <path class="axis" d="M70 34L70 274"/>
  <text class="t2" x="380" y="315" text-anchor="middle">magnetic field B / Bφ</text>
  <text class="t2" x="26" y="22">ΔG per square (e²/h)</text>
  <path class="s1" d="M70 63.7L94.8 69.9L119.6 76.6L144.4 83.7L169.2 91.4L194 99.8L215.7 107.7L234.3 114.9L251.4 122.1L266.9 129.1L282.4 136.5L297.9 144.4L314.9 153.6L338.1 166.8L349 172.9L355.2 176.2L358.3 177.8L361.4 179.2L364.5 180.5L366.1 181.1L367.6 181.7L369.2 182.2L370.7 182.6L372.2 183L373.8 183.4L375.4 183.6L376.9 183.8L378.5 184L380 184L381.6 184L383.1 183.8L384.7 183.6L386.2 183.4L387.8 183L389.3 182.6L390.9 182.2L392.4 181.7L394 181.1L397.1 179.9L400.1 178.5L403.2 177L407.9 174.6L431.2 161.5L451.3 150.2L466.8 141.9L482.3 134.2L497.8 126.9L514.9 119.5L533.5 111.8L555.1 103.6L578.4 95.5L603.2 87.5L628 80.1L652.8 73.2L677.6 66.8L690 63.7"/>
  <path class="s2" d="M70 244.1L96.3 240.8L121.2 237.5L145.9 233.9L170.8 230L195.6 225.9L220.4 221.3L245.2 216.3L270 210.7L294.8 204.6L319.6 197.9L344.4 190.8L355.2 187.9L361.4 186.4L366.1 185.4L369.2 184.9L372.2 184.5L375.4 184.2L378.5 184L381.6 184L384.7 184.2L387.8 184.5L390.9 184.9L394 185.4L398.6 186.4L404.8 187.9L429.6 194.8L454.4 201.8L479.2 208.1L504 213.9L528.8 219.2L553.6 223.9L578.4 228.3L603.2 232.3L628 236L652.8 239.4L677.6 242.6L690 244.1"/>
  <path class="edge dash" d="M70 184L690 184"/>
  <text x="525.7" y="85" text-anchor="end">weak localization, α = 1</text>
  <text x="449.8" y="235" text-anchor="end">antilocalization, α = −1/2</text>
</svg>
<figcaption>Low-field magnetoconductance from the Hikami-Larkin-Nagaoka formula. The field scale B<sub>φ</sub> = ħ/(4eL<sub>φ</sub>²) is 0.16 mT for a phase-coherence length of 1 μm, so the cusp at zero field is a direct measurement of L<sub>φ</sub>.</figcaption>
</figure>

In the simplest limits $\alpha = 1$ for weak localization (conductance rises with
field) and $\alpha = -1/2$ for weak antilocalization (conductance falls). Fitting
this form to low-field data is the standard way to extract $L_\phi(T)$ in thin
metal films, semiconductor heterostructures, graphene, and topological-insulator
surfaces.

### Symmetry classes and antilocalization

Strong spin-orbit scattering rotates the spin along a loop so that the
time-reversed amplitudes acquire a relative phase of $\pi$ (a Berry phase from
the $2\pi$ spin rotation), turning constructive interference into destructive.
This **weak antilocalization** *raises* the conductivity and produces a positive
low-field magnetoresistance. The three behaviours correspond to the Wigner-Dyson
symmetry classes:

| Class | Time reversal | Spin rotation | $\beta$ | Interference correction | 2D non-interacting ground state | Examples |
|---|---|---|---|---|---|---|
| Orthogonal | yes | yes | 1 | weak localization | insulator | ordinary metal films, Si MOSFETs |
| Unitary | broken | either | 2 | suppressed at leading order | insulator (except quantum Hall transitions) | samples in a field, magnetic impurities |
| Symplectic | yes ($\Theta^2 = -1$) | broken | 4 | weak antilocalization | metal-insulator transition possible | heavy-metal films, InAs/InSb, topological-insulator surfaces |

The index $\beta$ is the Dyson index of the corresponding random-matrix ensemble.
The Altland-Zirnbauer extension to ten classes (adding particle-hole and chiral
symmetries) underlies the classification of topological insulators and
superconductors: the surface of a topological phase is a system that disorder cannot
localize as long as it respects the protecting symmetry.

### Interaction corrections

Electron-electron interactions in a disordered metal add a separate correction,
the **Altshuler-Aronov** effect: diffusive motion makes the Coulomb interaction
more effective, producing a $\ln T$ correction to $\sigma$ in 2D and a zero-bias
anomaly (a dip in the tunneling density of states at $E_F$). It is distinguished
experimentally from weak localization because it is insensitive to weak
perpendicular fields. Interactions also supply the dephasing that sets
$\tau_\phi$.

## The mobility edge and the metal-insulator transition

### Mott's mobility edge

In three dimensions moderate disorder localizes only part of the spectrum. As N.
F. Mott emphasized, localized and extended states are separated in energy by a
sharp **mobility edge** $E_c$: states in the band tails, where the density of
states is low, are localized; states in the band centre are extended. The two
cannot coexist at the same energy, because a localized state degenerate with an
extended one would hybridize with it and delocalize.

<figure class="fig">
<svg viewBox="0 0 740 430" role="img" aria-label="Computed density of states and level-spacing ratio against energy for a disordered cubic lattice">
  <path class="grid" d="M66 184L706 184"/>
  <text class="t2" x="58" y="188.5" text-anchor="end">0</text>
  <path class="grid" d="M66 109L706 109"/>
  <text class="t2" x="58" y="113.5" text-anchor="end">0.05</text>
  <path class="grid" d="M66 34L706 34"/>
  <text class="t2" x="58" y="38.5" text-anchor="end">0.10</text>
  <path class="axis" d="M66 184L706 184"/>
  <path class="axis" d="M66 34L66 184"/>
  <text class="t2" x="22" y="22">density of states per site (1/t)</text>
  <path class="w4" d="M96.7 184L115.3 184L134 179.3L152.7 155.6L171.3 130.5L190 112.6L208.7 106.8L227.3 100.2L246 95.7L264.7 93.2L283.3 90.2L302 89.4L320.7 88.4L339.3 88L358 87.4L376.7 87.4L395.3 87.4L414 87.4L432.7 88L451.3 88.4L470 89.4L488.7 90.2L507.3 93.2L526 95.7L544.7 100.2L563.3 106.8L582 112.6L600.7 130.5L619.3 155.6L638 179.3L656.7 184L675.3 184L675.3 184L96.7 184Z"/>
  <path class="grid" d="M119.3 232L119.3 372"/>
  <text class="t2" x="119.3" y="391" text-anchor="middle">−10</text>
  <path class="grid" d="M252.7 232L252.7 372"/>
  <text class="t2" x="252.7" y="391" text-anchor="middle">−5</text>
  <path class="grid" d="M386 232L386 372"/>
  <text class="t2" x="386" y="391" text-anchor="middle">0</text>
  <path class="grid" d="M519.3 232L519.3 372"/>
  <text class="t2" x="519.3" y="391" text-anchor="middle">5</text>
  <path class="grid" d="M652.7 232L652.7 372"/>
  <text class="t2" x="652.7" y="391" text-anchor="middle">10</text>
  <path class="axis" d="M66 372L706 372"/>
  <path class="axis" d="M66 232L66 372"/>
  <text class="t2" x="386" y="413" text-anchor="middle">energy / t</text>
  <text class="t2" x="22" y="220">mean level-spacing ratio ⟨r⟩</text>
  <path class="edge dash" d="M66 247L706 247"/>
  <text class="t2" x="58" y="251.5" text-anchor="end">0.531</text>
  <path class="edge dash" d="M66 359.3L706 359.3"/>
  <text class="t2" x="58" y="363.8" text-anchor="end">0.386</text>
  <path class="s1" d="M134 324.2L152.7 302.2L171.3 260.3L190 255L208.7 251.1L227.3 252.8L246 247.3L264.7 247.1L283.3 248.9L302 245.6L320.7 247.4L339.3 249.2L358 246.9L376.7 249L395.3 249L414 246.9L432.7 249.2L451.3 247.4L470 245.6L488.7 248.9L507.3 247.1L526 247.3L544.7 252.8L563.3 251.1L582 255L600.7 260.3L619.3 302.2L638 324.2"/>
  <circle class="f1" cx="134" cy="324.2" r="3.2"/>
  <circle class="f1" cx="152.7" cy="302.2" r="3.2"/>
  <circle class="f1" cx="171.3" cy="260.3" r="3.2"/>
  <circle class="f1" cx="190" cy="255" r="3.2"/>
  <circle class="f1" cx="208.7" cy="251.1" r="3.2"/>
  <circle class="f1" cx="227.3" cy="252.8" r="3.2"/>
  <circle class="f1" cx="246" cy="247.3" r="3.2"/>
  <circle class="f1" cx="264.7" cy="247.1" r="3.2"/>
  <circle class="f1" cx="283.3" cy="248.9" r="3.2"/>
  <circle class="f1" cx="302" cy="245.6" r="3.2"/>
  <circle class="f1" cx="320.7" cy="247.4" r="3.2"/>
  <circle class="f1" cx="339.3" cy="249.2" r="3.2"/>
  <circle class="f1" cx="358" cy="246.9" r="3.2"/>
  <circle class="f1" cx="376.7" cy="249" r="3.2"/>
  <circle class="f1" cx="395.3" cy="249" r="3.2"/>
  <circle class="f1" cx="414" cy="246.9" r="3.2"/>
  <circle class="f1" cx="432.7" cy="249.2" r="3.2"/>
  <circle class="f1" cx="451.3" cy="247.4" r="3.2"/>
  <circle class="f1" cx="470" cy="245.6" r="3.2"/>
  <circle class="f1" cx="488.7" cy="248.9" r="3.2"/>
  <circle class="f1" cx="507.3" cy="247.1" r="3.2"/>
  <circle class="f1" cx="526" cy="247.3" r="3.2"/>
  <circle class="f1" cx="544.7" cy="252.8" r="3.2"/>
  <circle class="f1" cx="563.3" cy="251.1" r="3.2"/>
  <circle class="f1" cx="582" cy="255" r="3.2"/>
  <circle class="f1" cx="600.7" cy="260.3" r="3.2"/>
  <circle class="f1" cx="619.3" cy="302.2" r="3.2"/>
  <circle class="f1" cx="638" cy="324.2" r="3.2"/>
  <text class="t2" x="386" y="267" text-anchor="middle">levels repel: extended</text>
  <text class="t2" x="386" y="351.3" text-anchor="middle">levels ignore each other: localized</text>
  <path class="sa dash" d="M600.9 40L600.9 372"/>
  <path class="sa dash" d="M171.1 40L171.1 372"/>
  <text class="th" x="386" y="139" text-anchor="middle">extended</text>
  <text x="122" y="106" text-anchor="middle">localized</text>
  <text x="650" y="106" text-anchor="middle">localized</text>
</svg>
<figcaption>Mobility edges located by exact diagonalization: 50 samples of a 14 × 14 × 14 lattice with W = 14t. The density of states runs smoothly through the dashed lines, so nothing in the spectrum’s shape marks them. The level statistics do change: the lines mark where ⟨r⟩ passes its critical value, about 0.513. In a finite sample the switch is a crossover; it sharpens as the lattice grows.</figcaption>
</figure>

### Driving the transition

Whether a sample is a metal at $T = 0$ depends on where the Fermi level sits
relative to $E_c$. There are two ways to cross the transition:

1. **Tune the disorder.** Weak disorder first broadens the band; strong disorder then drives both mobility edges inward. At $W_c$ they meet at the band centre and all states localize.
2. **Tune the carrier density.** In doped semiconductors, the textbook case being phosphorus-doped silicon (Si:P), changing the dopant concentration sweeps $E_F$ through $E_c$. Below a critical density $n_c$ the material is insulating; above it, metallic. Mott's criterion $n_c^{1/3}a_B^\ast \approx 0.26$, with $a_B^\ast$ the effective Bohr radius, holds across many semiconductors.

This **Anderson transition** is a $T = 0$ quantum phase transition. It is distinct
from the **Mott transition**, driven by electron-electron repulsion ($U/t$ in the
Hubbard model) rather than disorder. Real doped semiconductors involve both, and
the combined Anderson-Mott problem remains incompletely understood.

### Critical behaviour

Near the transition the localization length on the insulating side and the dc
conductivity on the metallic side follow power laws:

$$\xi \sim |E - E_c|^{-\nu} \quad (\text{insulating side}), \qquad
\sigma \sim |E - E_c|^{s} \quad (\text{metallic side}).$$

Wegner's scaling relation ties the exponents together,

$$s = \nu\,(d - 2),$$

so $s = \nu$ in three dimensions and $s \to 0$ as $d \to 2$, another sign that
two is the lower critical dimension. Transfer-matrix and finite-size-scaling
numerics for the 3D orthogonal class give $\nu \approx 1.57$ (Slevin and
Ohtsuki), and the $2 + \epsilon$ expansion gives $\nu \approx 1/\epsilon$ near two
dimensions. Experiments on doped semiconductors have long reported smaller
conductivity exponents in some systems (early Si:P data gave $s \approx 1/2$), a
discrepancy usually attributed to Coulomb interactions placing real materials in
a different universality class.

### Transport in the localized phase

An Anderson insulator still conducts at $T > 0$, by phonon-assisted tunneling
("hopping") between localized states. Mott argued that at low temperature the
optimal hop balances distance against energy mismatch, giving **variable-range
hopping**:

$$\sigma(T) \propto \exp\left[-\left(\frac{T_0}{T}\right)^{1/(d+1)}\right].$$

Long-range Coulomb interactions open a soft **Coulomb gap** in the single-particle
density of states at $E_F$, $\nu(E) \propto |E - E_F|^{d-1}$, which changes the
law to the Efros-Shklovskii form

$$\sigma(T) \propto \exp\left[-\left(\frac{T_{\text{ES}}}{T}\right)^{1/2}\right]$$

in every dimension. A crossover from Mott to Efros-Shklovskii behaviour on cooling
is commonly observed.

## Scaling theory of localization

### Single-parameter scaling

The unifying framework is the scaling theory of Abrahams, Anderson, Licciardello,
and Ramakrishnan (the "Gang of Four", 1979). Its central hypothesis is that the
dimensionless conductance of a block of size $L$,

$$g(L) = \frac{G(L)}{e^2/h}, \qquad G(L) = \sigma L^{d-2} \text{ in the ohmic regime},$$

is the only parameter that matters: when blocks are combined into larger blocks,
the new conductance depends only on the old one. Its flow is captured by a single
**beta function**

$$\beta(g) = \frac{d\ln g}{d\ln L}.$$

If $\beta > 0$, $g$ grows with size and the system is a metal; if $\beta < 0$, $g$
shrinks toward zero and the system is an insulator.

### Limits fix the shape of the beta function

- **Good metal ($g \gg 1$).** Ohm's law gives $g \propto L^{d-2}$, so
  $\beta(g) = d - 2 - a/g + \ldots$ The $-a/g$ term ($a > 0$ in the orthogonal
  class) is exactly the weak-localization correction computed above.
- **Strong insulator ($g \ll 1$).** Conductance is set by tunneling through the
  sample, $g \sim e^{-2L/\xi}$, so $\beta(g) = \ln g + \text{const} \to -\infty$.

Assuming $\beta$ is continuous and monotonic between these limits gives the
standard scaling diagram:

<figure class="fig">
<svg viewBox="0 0 740 372" role="img" aria-label="Scaling function beta of g against ln g in one, two and three dimensions">
  <path class="grid" d="M62 301.6L622 301.6"/>
  <text class="t2" x="54" y="306.1" text-anchor="end">−3</text>
  <path class="grid" d="M62 239.3L622 239.3"/>
  <text class="t2" x="54" y="243.8" text-anchor="end">−2</text>
  <path class="grid" d="M62 177.1L622 177.1"/>
  <text class="t2" x="54" y="181.6" text-anchor="end">−1</text>
  <path class="grid" d="M62 114.9L622 114.9"/>
  <text class="t2" x="54" y="119.4" text-anchor="end">0</text>
  <path class="grid" d="M62 52.7L622 52.7"/>
  <text class="t2" x="54" y="57.2" text-anchor="end">1</text>
  <path class="grid" d="M62 34L62 314"/>
  <text class="t2" x="62" y="333" text-anchor="middle">−3</text>
  <path class="grid" d="M146.8 34L146.8 314"/>
  <text class="t2" x="146.8" y="333" text-anchor="middle">−2</text>
  <path class="grid" d="M231.7 34L231.7 314"/>
  <text class="t2" x="231.7" y="333" text-anchor="middle">−1</text>
  <path class="grid" d="M316.5 34L316.5 314"/>
  <text class="t2" x="316.5" y="333" text-anchor="middle">0</text>
  <path class="grid" d="M401.4 34L401.4 314"/>
  <text class="t2" x="401.4" y="333" text-anchor="middle">1</text>
  <path class="grid" d="M486.2 34L486.2 314"/>
  <text class="t2" x="486.2" y="333" text-anchor="middle">2</text>
  <path class="grid" d="M571.1 34L571.1 314"/>
  <text class="t2" x="571.1" y="333" text-anchor="middle">3</text>
  <path class="axis" d="M62 314L622 314"/>
  <path class="axis" d="M62 34L62 314"/>
  <text class="t2" x="342" y="355" text-anchor="middle">ln g</text>
  <text class="t2" x="18" y="22">β = d ln g / d ln L</text>
  <path class="s1" d="M62 189.6L84.5 175.8L106.9 162.6L127.6 151L146.3 141L163.1 132.4L178.1 125.1L193.1 118.2L208.1 111.7L221.2 106.3L234.3 101.2L247.4 96.5L260.5 92.1L273.6 88L286.7 84.2L299.9 80.7L313 77.5L328 74.2L342.9 71.3L359.8 68.4L378.5 65.7L399.1 63.2L423.5 60.8L449.7 58.7L475.9 57.2L502.1 56L528.4 55.2L554.6 54.5L580.8 54L607 53.7L622 53.5"/>
  <path class="s2" d="M62 251.8L84.5 238.1L106.9 224.8L127.6 213.3L146.3 203.2L163.1 194.6L178.1 187.3L193.1 180.4L208.1 173.9L221.2 168.5L234.3 163.5L247.4 158.7L260.5 154.3L273.6 150.2L286.7 146.4L299.9 142.9L313 139.7L328 136.5L342.9 133.5L359.8 130.7L378.5 127.9L399.1 125.4L423.5 123L449.7 121L475.9 119.4L502.1 118.3L528.4 117.4L554.6 116.7L580.8 116.3L607 115.9L622 115.7"/>
  <path class="s3" d="M62 314L84.5 300.3L106.9 287.1L127.6 275.5L146.3 265.4L163.1 256.8L178.1 249.6L193.1 242.6L208.1 236.1L221.2 230.7L234.3 225.7L247.4 220.9L260.5 216.5L273.6 212.4L286.7 208.6L299.9 205.1L313 202L328 198.7L342.9 195.8L359.8 192.9L378.5 190.1L399.1 187.6L423.5 185.2L449.7 183.2L475.9 181.6L502.1 180.5L528.4 179.6L554.6 179L580.8 178.5L607 178.1L622 178"/>
  <path class="edge" d="M62 114.9L622 114.9"/>
  <text x="630" y="58.5">3D: → +1</text>
  <text x="630" y="120.7">2D: → 0</text>
  <text x="630" y="183">1D: → −1</text>
  <circle class="fa" cx="200.6" cy="114.9" r="6"/>
  <path class="s1" d="M190.6 100.9L142.2 100.9"/>
  <path class="f1" d="M136.6 100.9L143.9 97.6L143.9 104.2Z"/>
  <path class="s1" d="M210.6 100.9L259 100.9"/>
  <path class="f1" d="M264.6 100.9L257.3 104.2L257.3 97.6Z"/>
  <text class="t2" x="186.6" y="88.9" text-anchor="end">to insulator</text>
  <text class="t2" x="214.6" y="88.9">to metal</text>
  <text x="210.6" y="134.9">g<tspan class="t2" dy="4">c</tspan></text>
</svg>
<figcaption>The flow of conductance with size. The curves use the Vollhardt-Wölfle form β = d − 1 − (1 + g) ln(1 + 1/g), which joins the two known limits. Positive β means that a larger sample conducts better. Only the 3D curve crosses zero, so only three dimensions has a metal-insulator transition in this symmetry class.</figcaption>
</figure>

### What the diagram says

- **$d = 1$.** $\beta < 0$ for all $g$: every state is localized for any disorder, confirming the numerics above.
- **$d = 2$.** The classical term $d - 2$ vanishes and the weak-localization correction makes $\beta$ slightly negative for all $g$. Conductance flows logarithmically slowly to zero, so two dimensions is the lower critical dimension and non-interacting 2D electrons with time-reversal and spin-rotation symmetry are always localized, though $\xi$ can be astronomically large. In the symplectic class $a < 0$, $\beta$ is positive at large $g$, and a genuine 2D metal-insulator transition exists.
- **$d = 3$.** $\beta$ crosses zero at an unstable fixed point $g_c$. Samples starting above $g_c$ flow to a metal, those below to an insulator; the fixed point is the mobility edge. Linearizing, $\beta(g) \approx (g - g_c)/(\nu g_c)$, so the slope at the crossing gives the localization-length exponent $\nu = 1/[g_c\,\beta'(g_c)]$.

One curve therefore explains why disorder always wins in low dimensions, why three
dimensions has a true metal-insulator transition, and how weak localization and
strong localization are two ends of the same flow. The field-theoretic
formulation is the nonlinear sigma model of Wegner and Efetov, in which $\beta(g)$
is the RG beta function of the coupling $1/g$.

### Where single-parameter scaling is modified

- **Quantum Hall systems.** In a strong field (unitary class) almost all states in a disordered Landau level are localized, which produces the plateaus of the [quantum Hall effect](emergent-phases.html#quantum-hall-effects), but one critical energy per level carries extended states. The plateau transition is a two-parameter flow in $(\sigma_{xx}, \sigma_{xy})$; numerical studies of the Chalker-Coddington network model give $\nu \approx 2.6$, and the critical theory is still not established.
- **Interacting 2D systems.** Clean, low-density silicon MOSFETs and other 2D carrier systems show an apparent metal-insulator transition (Kravchenko and co-workers, 1994 onward), contrary to the non-interacting prediction. Strong interactions ($r_s \gg 1$) are believed responsible; the nature of the metallic phase remains debated.
- **Topological protection.** Surface states of 3D topological insulators and edge states of quantum spin Hall insulators are not localized by time-reversal-symmetric disorder. The quantum spin Hall edge, for example, cannot backscatter without breaking time-reversal symmetry.

## Experimental realizations

Anderson localization is a wave phenomenon and has been observed well beyond
electrons in solids:

| System | Observation | Notes |
|---|---|---|
| Doped semiconductors (Si:P, Si:B, Ge:Sb) | Density-tuned metal-insulator transition; variable-range hopping | Coulomb interactions always present |
| Thin metal films, 2D electron gases, graphene | Weak localization and antilocalization magnetoresistance | Standard measurement of $L_\phi$ |
| Light in disordered photonic lattices | Transverse localization of a beam (2007) | Clean control of disorder; earlier 3D claims were contested because absorption mimics localization |
| Ultrasound in elastic networks | 3D localization of classical waves (2008) | No interactions, no dephasing |
| Ultracold atoms | 1D localization of Bose-Einstein condensates in speckle and quasi-periodic potentials (2008); 3D localization and mobility-edge measurements (2011-2015) | Direct imaging of exponential profiles; tunable interactions |

## Many-body localization

Everything above concerns non-interacting particles, with interactions entering
only as a source of dephasing. **Many-body localization (MBL)** asks whether
localization survives in an isolated, interacting system at nonzero energy
density. If it does, the system never reaches thermal equilibrium on its own.

### Thermalization and its failure

An isolated quantum many-body system is normally its own heat bath: under unitary
evolution, small subsystems approach a thermal state. The **eigenstate
thermalization hypothesis** (ETH) explains this by positing that individual highly
excited eigenstates already look thermal to local observables. MBL is the proposed
failure of ETH. Basko, Aleiner, and Altshuler (2006) argued perturbatively that
weakly interacting electrons with localized single-particle states remain
insulating up to a finite temperature, and numerical studies of spin chains such
as the random-field Heisenberg model

$$H = J\sum_i \mathbf{S}_i\cdot\mathbf{S}_{i+1} + \sum_i h_i S_i^z, \qquad h_i \in [-W, W],$$

found an apparent transition from ergodic to localized behaviour near
$W/J \approx 3.5$-$4$ in chains of about 20 spins.

<figure class="fig">
<svg viewBox="0 0 740 350" role="img" aria-label="Entanglement entropy of half a spin chain against time on a logarithmic axis">
  <path class="grid" d="M60 284L580 284"/>
  <text class="t2" x="52" y="288.5" text-anchor="end">0</text>
  <path class="grid" d="M60 214.6L580 214.6"/>
  <text class="t2" x="52" y="219.1" text-anchor="end">1</text>
  <path class="grid" d="M60 145.1L580 145.1"/>
  <text class="t2" x="52" y="149.6" text-anchor="end">2</text>
  <path class="grid" d="M60 75.7L580 75.7"/>
  <text class="t2" x="52" y="80.2" text-anchor="end">3</text>
  <path class="grid" d="M60 34L60 284"/>
  <text class="t2" x="60" y="303" text-anchor="middle">10<tspan class="t2" dy="-5">−1</tspan></text>
  <path class="grid" d="M134.3 34L134.3 284"/>
  <text class="t2" x="134.3" y="303" text-anchor="middle">1</text>
  <path class="grid" d="M208.6 34L208.6 284"/>
  <text class="t2" x="208.6" y="303" text-anchor="middle">10<tspan class="t2" dy="-5">1</tspan></text>
  <path class="grid" d="M282.9 34L282.9 284"/>
  <text class="t2" x="282.9" y="303" text-anchor="middle">10<tspan class="t2" dy="-5">2</tspan></text>
  <path class="grid" d="M357.1 34L357.1 284"/>
  <text class="t2" x="357.1" y="303" text-anchor="middle">10<tspan class="t2" dy="-5">3</tspan></text>
  <path class="grid" d="M431.4 34L431.4 284"/>
  <text class="t2" x="431.4" y="303" text-anchor="middle">10<tspan class="t2" dy="-5">4</tspan></text>
  <path class="grid" d="M505.7 34L505.7 284"/>
  <text class="t2" x="505.7" y="303" text-anchor="middle">10<tspan class="t2" dy="-5">5</tspan></text>
  <path class="grid" d="M580 34L580 284"/>
  <text class="t2" x="580" y="303" text-anchor="middle">10<tspan class="t2" dy="-5">6</tspan></text>
  <path class="axis" d="M60 284L580 284"/>
  <path class="axis" d="M60 34L60 284"/>
  <text class="t2" x="320" y="325" text-anchor="middle">time (ħ/J)</text>
  <text class="t2" x="16" y="22">half-chain entanglement entropy</text>
  <path class="s3" d="M60 282.8L70.6 281.9L81.2 280.4L91.8 277.9L102.4 273.9L113.1 267.9L123.7 259.5L134.3 248.6L144.9 234.6L155.5 216.2L166.1 193.7L176.7 164.6L187.3 129.9L198 113.2L208.6 106.3L219.2 101.8L229.8 97.9L240.4 97.8L251 96L261.6 96.2L272.2 95.4L282.9 96.1L293.5 95.8L304.1 96L314.7 96.1L325.3 95.9L335.9 96.4L346.5 95.7L357.1 96.1L367.8 95.4L378.4 96.2L389 96.6L399.6 95.5L410.2 95.6L420.8 95.7L431.4 96.3L442 94.8L452.7 95.8L463.3 96.1L473.9 95.8L484.5 95.5L495.1 96.4L505.7 95.8L516.3 96L526.9 95.1L537.6 96.2L548.2 95.9L558.8 95.3L569.4 95L580 95.4"/>
  <text x="588" y="100.4">thermal, W = 0.5J</text>
  <path class="s1" d="M60 282.8L70.6 281.9L81.2 280.6L91.8 278.4L102.4 275.5L113.1 272L123.7 268.6L134.3 265.5L144.9 262.7L155.5 262.6L166.1 263.1L176.7 263.6L187.3 262.9L198 262.5L208.6 261.6L219.2 260.5L229.8 260.2L240.4 259.4L251 257.4L261.6 256.4L272.2 255.7L282.9 254.2L293.5 251.9L304.1 251.5L314.7 250.5L325.3 249.8L335.9 249L346.5 246L357.1 246.7L367.8 245.5L378.4 244.6L389 244.2L399.6 242.8L410.2 242.4L420.8 242.4L431.4 242.5L442 242L452.7 240.6L463.3 239.8L473.9 239.7L484.5 238.8L495.1 239.4L505.7 238.3L516.3 238.1L526.9 238.3L537.6 237.1L548.2 237.4L558.8 237.7L569.4 236.1L580 236.7"/>
  <text x="588" y="241.7">interacting, W = 6J</text>
  <path class="s2" d="M60 282.8L70.6 281.9L81.2 280.6L91.8 278.4L102.4 275.5L113.1 272.1L123.7 269L134.3 266.3L144.9 265.1L155.5 265.4L166.1 268.8L176.7 268.3L187.3 268.5L198 267.3L208.6 268.7L219.2 266.8L229.8 268.2L240.4 267.7L251 266L261.6 267.2L272.2 268L282.9 267.6L293.5 267.4L304.1 266.8L314.7 267.4L325.3 268.6L335.9 268.1L346.5 267.3L357.1 266.6L367.8 267.7L378.4 267.8L389 266.5L399.6 267.7L410.2 266.3L420.8 267.1L431.4 267L442 268.1L452.7 266.7L463.3 266.4L473.9 267.8L484.5 267.4L495.1 266.6L505.7 268.2L516.3 266.1L526.9 267.4L537.6 267.1L548.2 267.9L558.8 268.8L569.4 266.5L580 268.6"/>
  <text x="588" y="273.6">no interactions, W = 6J</text>
</svg>
<figcaption>Growth of entanglement from a Néel state, by exact diagonalization of the Heisenberg chain below with 12 spins, averaged over disorder. Without interactions the localized chain stops entangling almost at once. Adding interactions at the same disorder gives the slow logarithmic creep that defines the many-body localized regime. The thermal chain saturates quickly at a much higher value set by its size.</figcaption>
</figure>

| Property | Thermal (ETH) | Anderson (non-interacting) | Many-body localized |
|---|---|---|---|
| Local memory of initial state | lost | retained | retained |
| dc transport at $T > 0$ | yes | none without a bath | none |
| Eigenstate entanglement | volume law | area law | area law |
| Entanglement growth after a quench | linear in $t$ | saturates quickly | logarithmic in $t$ |
| Level statistics | Wigner-Dyson | Poisson | Poisson |

### Phenomenology of the MBL regime

Deep in the localized regime the Hamiltonian can be written in terms of an
extensive set of quasi-local conserved quantities $\tau_i^z$, the **l-bits**,
which are dressed versions of the local degrees of freedom:

$$H = \sum_i h_i\,\tau_i^z + \sum_{ij}J_{ij}\,\tau_i^z\tau_j^z + \sum_{ijk}K_{ijk}\,\tau_i^z\tau_j^z\tau_k^z + \cdots,$$

with couplings decaying exponentially with distance. Because each $\tau_i^z$ is
conserved, nothing is transported, yet the exponentially small couplings
$J_{ij}$ dephase distant l-bits over times $t \sim e^{|i-j|/\xi}$. That is why
entanglement grows as $S(t) \sim \ln t$ even though energy and particles do not
move, the sharpest difference between MBL and Anderson localization.

### Experiments

Signatures of MBL have been reported in several quantum simulators: persistent
density imbalance of fermions in a 1D quasi-periodic optical lattice (Munich,
2015) and of bosons in 2D (2016), and localization with slow entanglement growth
in trapped-ion chains and superconducting-qubit processors. Related
disorder-free forms exist: **Stark MBL** in a linear potential, and
**quasi-periodic** localization (Aubry-André), which has a sharp transition even
in 1D. Many-body localization was also the first proposed mechanism for
stabilizing **discrete time crystals**, observed in trapped ions and NV-centre
ensembles in 2017 and on a superconducting processor in 2021-22.

### The stability debate

Whether MBL is a true phase of matter in the thermodynamic limit, rather than a
very long-lived transient, has been the central question since about 2020.

- **Finite-size drifts.** Šuntajs, Bonča, Prosen, and Vidmar (2020) pointed out that the apparent critical disorder in exact-diagonalization studies drifts upward with system size, so the thermodynamic-limit transition could lie at much stronger disorder, or not exist.
- **Avalanches.** De Roeck and Huveneers argued that rare, locally ergodic regions can act as baths that thermalize their surroundings, with the thermal region growing like an avalanche. This destabilizes MBL in $d > 1$ and with sufficiently slowly decaying interactions, and in 1D pushes the critical disorder well above the early estimates.
- **Prethermal MBL.** The emerging picture distinguishes a **prethermal MBL regime**, in which dynamics are frozen on all experimentally and numerically accessible time scales, from asymptotic MBL at infinite times. The existence of the latter in 1D at very strong disorder is still unresolved, and in two or more dimensions it is widely thought not to exist.

Numerical work since then, including a 2026 study of avalanches with power-law interactions (*Phys. Rev. B* 114, 134205), still relies on finite chains and has not settled the question.

For experiments and quantum devices, which always operate at finite times, the
prethermal regime already delivers the practical payoff: slow relaxation that
protects local quantum information and non-equilibrium order. Sierant, Lewenstein,
Scardicchio, Vidmar, and Zakrzewski, "Many-body localization in the age of
classical computing" (*Rep. Prog. Phys.*, 2025), review the current state of the
problem.

## References

1. P. W. Anderson, "Absence of diffusion in certain random lattices," *Phys. Rev.* 109, 1492 (1958).
2. E. Abrahams, P. W. Anderson, D. C. Licciardello, T. V. Ramakrishnan, "Scaling theory of localization," *Phys. Rev. Lett.* 42, 673 (1979).
3. P. A. Lee and T. V. Ramakrishnan, "Disordered electronic systems," *Rev. Mod. Phys.* 57, 287 (1985).
4. F. Evers and A. D. Mirlin, "Anderson transitions," *Rev. Mod. Phys.* 80, 1355 (2008).
5. E. Akkermans and G. Montambaux, *Mesoscopic Physics of Electrons and Photons* (2007).
6. B. I. Shklovskii and A. L. Efros, *Electronic Properties of Doped Semiconductors* (1984).
7. D. A. Abanin, E. Altman, I. Bloch, M. Serbyn, "Colloquium: Many-body localization, thermalization, and entanglement," *Rev. Mod. Phys.* 91, 021001 (2019).

## See also

- [Condensed Matter Physics (Hub)](./): crystal structure, band theory, and the Bloch states that disorder localizes.
- [Metals & Magnetism](metals-and-magnetism.html): Drude and Fermi-liquid theory of the clean metal.
- [Superconductivity, Quantum Hall & Topological Phases](emergent-phases.html): quantum Hall plateaus rely on localized states between extended ones.
- [Graduate-Level Formalism](advanced-formalism.html): Green's functions, the tenfold way, and scaling theory of quantum phase transitions.
- [Experimental Techniques](experimental-techniques.html): magnetotransport and the measurement of $L_\phi$.
- [Computational Physics](../computational-physics/): exact diagonalization and transfer-matrix methods used to map localization transitions.
