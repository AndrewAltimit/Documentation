---
layout: docs
title: Computational Physics
description: "How a physical law becomes numbers you can trust: discretization, round-off, stability and convergence, with the basic methods for integrals, derivatives, ODEs and PDEs."
permalink: /docs/physics/computational-physics/
---

**Computational physics** turns physical laws into algorithms. It is used whenever the equations have no closed solution, which is most of the time: nonlinear dynamics, many interacting particles, complicated geometry, long time evolution. The hard part is rarely getting numbers out. It is knowing how wrong they are.

This page covers what every simulation shares: where error comes from, how fast it shrinks, and when it explodes instead. The other pages in the section apply these ideas to particular methods. Examples use Python with NumPy and SciPy, and the printed results come from running them.

| To compute | Read |
|---|---|
| Averages over many-particle states; the motion of atoms | [Monte Carlo & Molecular Dynamics](monte-carlo-and-md.html) |
| Fields on complicated shapes; fluid flow | [Finite Elements & CFD](fem-and-cfd.html) |
| Wave packets, ground states, density functional theory | [Quantum Methods](quantum-methods.html) |
| Electron correlation and excited states | [Beyond DFT](electronic-structure-beyond-dft.html) |
| Any of these on thousands of cores or on GPUs | [High-Performance Computing](hpc-and-ml.html) |
| Learned potentials, solvers and surrogates | [Machine Learning for Physics](ml-for-physics.html) |
| Software, data formats, plots and testing | [Tools & Practices](tools-and-practices.html) |

## From physical law to trustworthy numbers

Every simulation passes through the same chain of approximations, and each link has its own error:

```mermaid
flowchart LR
    P["Physical system"] -- "modelling error" --> M["Mathematical model<br/>(PDEs, Hamiltonian)"]
    M -- "discretization error" --> D["Discrete equations"]
    D -- "solver and round-off error" --> C["Computed solution"]
    C -- "verification:<br/>solving the equations right?" --> D
    C -- "validation:<br/>solving the right equations?" --> P
```

- **Modelling error** is the physics left out: neglected friction, a classical treatment of a quantum system, an approximate turbulence model.
- **Discretization (truncation) error** comes from replacing derivatives by differences and integrals by sums. It shrinks as a power of the step size $h$, and that power is the method's **order**.
- **Round-off error** comes from finite-precision arithmetic. IEEE 754 double precision has machine epsilon $\epsilon \approx 2.2 \times 10^{-16}$, and round-off grows as steps shrink and operations multiply.
- **Solver and sampling error** comes from stopping an iteration, or a Monte Carlo run, after finite time.

The errors add, so the largest one decides. Halving a mesh spacing is wasted effort if the turbulence model is off by 10%. [Tools & Practices](tools-and-practices.html#verification-and-validation) turns verification and validation into a checklist.

## Numerical differentiation

Taylor expansion gives finite-difference formulas and their truncation errors:

| Formula | Expression | Truncation error |
|---|---|---|
| Forward difference | $\dfrac{f(x+h) - f(x)}{h}$ | $O(h)$ |
| Central difference | $\dfrac{f(x+h) - f(x-h)}{2h}$ | $O(h^2)$ |
| Five-point stencil | $\dfrac{-f(x+2h) + 8f(x+h) - 8f(x-h) + f(x-2h)}{12h}$ | $O(h^4)$ |
| Second derivative | $\dfrac{f(x+h) - 2f(x) + f(x-h)}{h^2}$ | $O(h^2)$ |

Making $h$ smaller does not always help. Subtracting two nearly equal function values loses digits to round-off, contributing an error of about $\epsilon |f| / h$. The total error of the central difference is therefore roughly

$$
E(h) \approx \frac{h^2}{6}\left|f'''(x)\right| + \frac{\epsilon\,|f(x)|}{h}
$$

which is minimized near $h \sim \epsilon^{1/3} \approx 10^{-5}$, giving an error of about $10^{-11}$, not $10^{-16}$. For the forward difference the optimum is $h \sim \epsilon^{1/2} \approx 10^{-8}$.

<figure class="fig">
<svg viewBox="0 0 720 345" role="img" aria-label="Log-log plot of the error of three finite-difference formulas against step size, each V-shaped">
  <path class="grid" d="M60 300H690"/>
  <text class="t2" x="53" y="304" text-anchor="end">10⁻¹⁴</text>
  <path class="grid" d="M60 262H690"/>
  <text class="t2" x="53" y="266" text-anchor="end">10⁻¹²</text>
  <path class="grid" d="M60 224H690"/>
  <text class="t2" x="53" y="228" text-anchor="end">10⁻¹⁰</text>
  <path class="grid" d="M60 186H690"/>
  <text class="t2" x="53" y="190" text-anchor="end">10⁻⁸</text>
  <path class="grid" d="M60 148H690"/>
  <text class="t2" x="53" y="152" text-anchor="end">10⁻⁶</text>
  <path class="grid" d="M60 110H690"/>
  <text class="t2" x="53" y="114" text-anchor="end">10⁻⁴</text>
  <path class="grid" d="M60 72H690"/>
  <text class="t2" x="53" y="76" text-anchor="end">10⁻²</text>
  <path class="grid" d="M60 34H690"/>
  <text class="t2" x="53" y="38" text-anchor="end">10⁰</text>
  <path class="grid" d="M108.5 34V300"/>
  <text class="t2" x="108.5" y="317" text-anchor="middle">10⁻¹²</text>
  <path class="grid" d="M205.4 34V300"/>
  <text class="t2" x="205.4" y="317" text-anchor="middle">10⁻¹⁰</text>
  <path class="grid" d="M302.3 34V300"/>
  <text class="t2" x="302.3" y="317" text-anchor="middle">10⁻⁸</text>
  <path class="grid" d="M399.2 34V300"/>
  <text class="t2" x="399.2" y="317" text-anchor="middle">10⁻⁶</text>
  <path class="grid" d="M496.2 34V300"/>
  <text class="t2" x="496.2" y="317" text-anchor="middle">10⁻⁴</text>
  <path class="grid" d="M593.1 34V300"/>
  <text class="t2" x="593.1" y="317" text-anchor="middle">10⁻²</text>
  <path class="grid" d="M690 34V300"/>
  <text class="t2" x="690" y="317" text-anchor="middle">10⁰</text>
  <path class="axis" d="M60 34V300H690"/>
  <text class="t2" x="375" y="336" text-anchor="middle">step size h</text>
  <text class="t2" x="60" y="24">error in the derivative of sin x at x = 1</text>
  <path class="s1" d="M60 95.2L64.2 97.2L66.3 99.1L68.4 100.4L70.5 101.1L72.6 102.6L74.7 102.6L76.8 105L78.9 104.9L83.1 107L85.2 106.9L87.3 107.9L89.4 109.7L102 112.8L104.1 115.2L106.2 115L108.3 115.5L110.4 119L114.6 120.8L118.8 121.2L127.3 123.3L131.5 124.9L133.6 126.8L137.8 127.8L139.9 127.4L144.1 128.8L148.3 131.4L154.6 134.2L156.7 134.3L160.9 133.8L163 135.5L165.1 136.1L167.2 137.7L169.3 138.4L171.4 139.8L175.6 144.1L186.1 147L188.2 146.5L190.3 147.7L194.5 148.6L196.6 150L198.7 150.4L200.8 151.5L202.9 153.9L205 153.6L209.2 154.5L211.3 155.9L213.4 156L217.6 158.5L223.9 160.5L226 162.7L228.1 164.1L232.3 165.8L234.4 165.8L236.5 167.3L245 168.6L249.2 169.7L251.3 170.8L253.4 171.1L255.5 173.6L257.6 174.4L263.9 179.7L270.2 180.8L272.3 181.7L274.4 181.7L278.6 183.6L280.7 185.3L282.8 185.6L287 187.7L293.3 188.4L295.4 190.3L297.5 191.1L299.6 190.4L301.7 190.6L310.1 189.4L312.2 188.4L318.5 186.5L320.6 185.5L324.8 184.3L337.4 179L621.2 67.8L684.2 42.3L688.4 41.1"/>
  <path class="s2" d="M60 104.4L64.2 104.3L68.4 104.9L74.7 108.8L76.8 110.8L78.9 111.1L85.2 110.7L87.3 111.3L93.6 113.9L99.9 118.5L108.3 120.3L110.4 121.6L112.5 124L118.8 125.8L125.2 126.6L129.4 128.2L133.6 129L135.7 130.1L139.9 130.2L144.1 132.2L148.3 134.8L150.4 135.3L152.5 137L156.7 137.3L158.8 138.4L160.9 138.5L163 139.1L167.2 141.4L169.3 143.5L173.5 145.6L175.6 147.4L177.7 147.9L179.8 149.1L181.9 148.7L184 149.1L186.1 151L190.3 151.4L192.4 152.6L194.5 153.1L196.6 154.8L198.7 154.7L202.9 157.6L205 157.7L207.1 158.7L209.2 158.6L211.3 160.6L213.4 160.6L215.5 161.6L219.7 162.3L221.8 163.8L223.9 164.1L226 165L230.2 168.7L234.4 170.3L238.6 171.3L240.8 171.6L242.9 171.2L247.1 173.4L253.4 175.9L255.5 177.8L257.6 181.3L261.8 182L263.9 181.6L268.1 182.5L270.2 182.3L272.3 184L274.4 184.1L276.5 186.2L280.7 186.8L284.9 189L287 191.4L291.2 192.4L295.4 196L297.5 197L299.6 197.1L301.7 198.5L305.9 199.3L308 201L310.1 200.4L316.4 203L318.5 204.2L320.6 203.8L324.8 205.8L326.9 206.1L331.1 206.1L339.5 210.1L341.6 212.3L345.8 213.3L350 215.7L352.1 216.1L354.2 215.8L356.3 216.2L362.7 219.1L364.8 220.7L371.1 223.8L373.2 223.6L379.5 224.3L381.6 226.2L385.8 226.6L390 229.5L392.1 232.6L394.2 232.7L398.4 234.2L400.5 236.8L402.6 237.4L406.8 237.4L408.9 238.8L411 238.8L417.3 240.8L421.5 243.4L423.6 243.5L425.7 245.8L434.1 247L436.2 249.6L438.3 248.3L440.4 248.6L442.5 247.1L667.4 70.6L684.2 57.7L688.4 55.7"/>
  <path class="s3" d="M60 96.6L64.2 98.9L66.3 101.2L68.4 102.5L74.7 105.1L76.8 107.1L78.9 107.7L83.1 107L85.2 107L91.5 109L93.6 110.2L95.7 112.2L99.9 114.3L104.1 114.4L106.2 115.4L108.3 115.4L110.4 116.4L112.5 119.7L114.6 121.9L116.7 122.5L121 122.5L125.2 123.1L127.3 124.6L133.6 125.6L135.7 128.4L137.8 129.4L139.9 129L144.1 128.9L146.2 130L150.4 130.8L152.5 132.2L156.7 134L158.8 136.2L160.9 136.2L163 136.8L165.1 137.9L173.5 140.8L179.8 146.3L184 146.4L188.2 149.2L190.3 149.3L196.6 152.9L198.7 152.2L200.8 153.1L202.9 154.8L207.1 155.5L209.2 155L211.3 156.4L213.4 156.1L215.5 157L217.6 157.2L221.8 159.4L226 161L230.2 165.4L232.3 165.4L234.4 166.5L236.5 166.4L240.8 167.6L242.9 167.7L245 169.7L253.4 173.6L257.6 177.8L259.7 177.5L266 178L268.1 179L270.2 179.2L272.3 181L274.4 181.1L278.6 184.2L280.7 183.8L282.8 185.1L284.9 185.2L287 186.4L289.1 186.9L291.2 187.9L293.3 190.8L297.5 194.3L299.6 194.1L301.7 194.5L303.8 195.5L305.9 195.6L308 197.6L310.1 197.3L312.2 198.3L316.4 198.8L318.5 200.2L320.6 200.1L324.8 202.3L331.1 203.9L335.3 206.1L337.4 206.5L339.5 206.3L341.6 208.4L343.7 209.1L347.9 209.6L352.1 212.2L354.2 211.9L356.3 212.1L360.6 213.4L364.8 216.2L369 218.2L371.1 220.8L375.3 221.8L379.5 221.8L381.6 223.4L383.7 224.1L385.8 224.1L387.9 225.2L392.1 228.5L394.2 228.5L398.4 229.9L400.5 231.9L406.8 233.9L413.1 237L415.2 236.9L417.3 237.5L419.4 238.9L421.5 239.1L423.6 239.9L427.8 243.8L429.9 244.6L436.2 246.3L440.4 246.1L442.5 247.3L446.7 247.3L448.8 249L450.9 251.4L453 251.6L455.1 253.1L457.2 253.1L461.4 255.8L463.5 255.9L465.6 257.9L467.7 258.6L469.8 260.1L471.9 260.6L474 260.2L478.2 261.5L482.5 262.2L484.6 262.2L486.7 262.8L488.8 265.2L490.9 266.3L495.1 267.4L499.3 269.4L501.4 269.8L503.5 270.8L505.6 272.8L509.8 274.1L516.1 274.9L520.3 276.7L526.6 281L530.8 281.9L537.1 287.6L539.2 286.8L541.3 286.5L543.4 285.2L545.5 285L547.6 284.3L549.7 281.6L551.8 279.9L675.8 86.1L684.2 73.6L686.3 71.6L688.4 70.4"/>
  <text x="437.7" y="128.2" text-anchor="end">forward</text>
  <text x="532.6" y="161.9" text-anchor="end">central</text>
  <text x="617.7" y="214.2" text-anchor="start">five-point</text>
  <text class="t2" x="108.5" y="75.9" text-anchor="start">round-off dominates</text>
  <text class="t2" x="571.6" y="41.3" text-anchor="middle">truncation dominates</text>
</svg>
<figcaption>Measured errors of three finite-difference formulas in double precision (root mean square over neighbouring steps). On the right the error falls with the slope of the formula’s order. On the left every formula follows the same rising round-off line. The best attainable error is where they cross, and a higher-order formula reaches it at a larger step.</figcaption>
</figure>

A few points of those curves:

```python
import numpy as np

f, df, x0 = np.sin, np.cos, 1.0
for h in 10.0 ** -np.arange(1, 13, 2):
    fwd = (f(x0 + h) - f(x0)) / h
    cen = (f(x0 + h) - f(x0 - h)) / (2 * h)
    print(f"h = {h:.0e}   forward {abs(fwd - df(x0)):.1e}   central {abs(cen - df(x0)):.1e}")
# h = 1e-01   forward 4.3e-02   central 9.0e-04
# h = 1e-03   forward 4.2e-04   central 9.0e-08
# h = 1e-05   forward 4.2e-06   central 1.1e-11   <- central optimum
# h = 1e-07   forward 4.2e-08   central 1.9e-10   <- round-off now dominates
# h = 1e-09   forward 5.3e-08   central 3.0e-09
# h = 1e-11   forward 1.2e-06   central 1.2e-06
```

When derivatives of a *program* are needed (gradients for optimization, Jacobians for implicit solvers, forces from a learned potential), **automatic differentiation** (JAX, PyTorch) computes them exactly to machine precision at a small constant multiple of the function's cost, avoiding the step-size dilemma entirely.

## Numerical integration

Numerical **quadrature** replaces an integral with a weighted sum of function values, $\int_a^b f(x)\,dx \approx \sum_i w_i f(x_i)$. Methods differ in how fast the error falls as points are added:

| Method | Idea | Error (smooth $f$, step $h$ or $n$ points) | Best for |
|---|---|---|---|
| Midpoint | Constant on each strip | $O(h^2)$ | Quick estimates, open intervals |
| Trapezoidal | Linear on each strip | $O(h^2)$; exponentially accurate for smooth periodic $f$ | Periodic integrands, tabulated data |
| Simpson's rule | Quadratic on each pair of strips | $O(h^4)$ | Smooth 1D integrands |
| Gauss-Legendre | Optimal nodes and weights | Exact for polynomials of degree $2n-1$; exponential convergence for analytic $f$ | Smooth integrands with expensive evaluations |
| Adaptive (Gauss-Kronrod) | Subdivide where the error estimate is large | Controlled by tolerance | General-purpose (`scipy.integrate.quad`) |
| Monte Carlo | Random samples | $O(N^{-1/2})$, independent of dimension | High-dimensional integrals |

<figure class="fig">
<svg viewBox="0 0 720 340" role="img" aria-label="Two log plots: quadrature error against points in one dimension, and error at a million points against dimension">
  <path class="grid" d="M60 290H340"/>
  <text class="t2" x="53" y="294" text-anchor="end">10⁻¹⁶</text>
  <path class="grid" d="M60 226H340"/>
  <text class="t2" x="53" y="230" text-anchor="end">10⁻¹²</text>
  <path class="grid" d="M60 162H340"/>
  <text class="t2" x="53" y="166" text-anchor="end">10⁻⁸</text>
  <path class="grid" d="M60 98H340"/>
  <text class="t2" x="53" y="102" text-anchor="end">10⁻⁴</text>
  <path class="grid" d="M60 34H340"/>
  <text class="t2" x="53" y="38" text-anchor="end">1</text>
  <path class="grid" d="M60 34V290"/>
  <text class="t2" x="60" y="307" text-anchor="middle">2</text>
  <path class="grid" d="M144 34V290"/>
  <text class="t2" x="144" y="307" text-anchor="middle">16</text>
  <path class="grid" d="M228 34V290"/>
  <text class="t2" x="228" y="307" text-anchor="middle">128</text>
  <path class="grid" d="M312 34V290"/>
  <text class="t2" x="312" y="307" text-anchor="middle">1024</text>
  <path class="axis" d="M60 34V290H340"/>
  <text class="t2" x="200" y="326" text-anchor="middle">function evaluations</text>
  <text class="t2" x="60" y="24">error, one dimension</text>
  <path class="s4" d="M60 41.3L340 65.4"/>
  <circle class="f4" cx="60" cy="41.3" r="3"/>
  <circle class="f4" cx="88" cy="43.7" r="3"/>
  <circle class="f4" cx="116" cy="46.2" r="3"/>
  <circle class="f4" cx="144" cy="48.6" r="3"/>
  <circle class="f4" cx="172" cy="51" r="3"/>
  <circle class="f4" cx="200" cy="53.4" r="3"/>
  <circle class="f4" cx="228" cy="55.8" r="3"/>
  <circle class="f4" cx="256" cy="58.2" r="3"/>
  <circle class="f4" cx="284" cy="60.6" r="3"/>
  <circle class="f4" cx="312" cy="63" r="3"/>
  <circle class="f4" cx="340" cy="65.4" r="3"/>
  <path class="s1" d="M60 57.2L340 153.5"/>
  <circle class="f1" cx="60" cy="57.2" r="3"/>
  <circle class="f1" cx="88" cy="66.8" r="3"/>
  <circle class="f1" cx="116" cy="76.4" r="3"/>
  <circle class="f1" cx="144" cy="86" r="3"/>
  <circle class="f1" cx="172" cy="95.7" r="3"/>
  <circle class="f1" cx="200" cy="105.3" r="3"/>
  <circle class="f1" cx="228" cy="114.9" r="3"/>
  <circle class="f1" cx="256" cy="124.6" r="3"/>
  <circle class="f1" cx="284" cy="134.2" r="3"/>
  <circle class="f1" cx="312" cy="143.8" r="3"/>
  <circle class="f1" cx="340" cy="153.5" r="3"/>
  <path class="s2" d="M60 85.8L312 259"/>
  <circle class="f2" cx="60" cy="85.8" r="3"/>
  <circle class="f2" cx="88" cy="104.9" r="3"/>
  <circle class="f2" cx="116" cy="124.1" r="3"/>
  <circle class="f2" cx="144" cy="143.4" r="3"/>
  <circle class="f2" cx="172" cy="162.7" r="3"/>
  <circle class="f2" cx="200" cy="181.9" r="3"/>
  <circle class="f2" cx="228" cy="201.2" r="3"/>
  <circle class="f2" cx="256" cy="220.5" r="3"/>
  <circle class="f2" cx="284" cy="239.7" r="3"/>
  <circle class="f2" cx="312" cy="259" r="3"/>
  <path class="s3" d="M60 88.6L76.4 131.3L88 178.5L97 229L104.4 288.2L110.6 284.5"/>
  <circle class="f3" cx="60" cy="88.6" r="3"/>
  <circle class="f3" cx="76.4" cy="131.3" r="3"/>
  <circle class="f3" cx="88" cy="178.5" r="3"/>
  <circle class="f3" cx="97" cy="229" r="3"/>
  <circle class="f3" cx="104.4" cy="288.2" r="3"/>
  <circle class="f3" cx="110.6" cy="284.5" r="3"/>
  <text x="262.4" y="48.7" text-anchor="middle">Monte Carlo</text>
  <text x="274.4" y="117.8" text-anchor="middle">trapezoid</text>
  <text x="233.9" y="191" text-anchor="start">Simpson</text>
  <text x="118.4" y="242" text-anchor="start">Gauss</text>
  <path class="grid" d="M430 255.9H700"/>
  <text class="t2" x="423" y="259.9" text-anchor="end">10⁻¹²</text>
  <path class="grid" d="M430 187.6H700"/>
  <text class="t2" x="423" y="191.6" text-anchor="end">10⁻⁸</text>
  <path class="grid" d="M430 119.3H700"/>
  <text class="t2" x="423" y="123.3" text-anchor="end">10⁻⁴</text>
  <path class="grid" d="M430 51.1H700"/>
  <text class="t2" x="423" y="55.1" text-anchor="end">1</text>
  <path class="grid" d="M430 34V290"/>
  <text class="t2" x="430" y="307" text-anchor="middle">1</text>
  <path class="grid" d="M479.1 34V290"/>
  <text class="t2" x="479.1" y="307" text-anchor="middle">3</text>
  <path class="grid" d="M552.7 34V290"/>
  <text class="t2" x="552.7" y="307" text-anchor="middle">6</text>
  <path class="grid" d="M626.4 34V290"/>
  <text class="t2" x="626.4" y="307" text-anchor="middle">9</text>
  <path class="grid" d="M700 34V290"/>
  <text class="t2" x="700" y="307" text-anchor="middle">12</text>
  <path class="axis" d="M430 34V290H700"/>
  <text class="t2" x="565" y="326" text-anchor="middle">dimension d</text>
  <text class="t2" x="430" y="24">error, one million points</text>
  <path class="s2" d="M430 260.4L454.5 255.2L479.1 183.4L503.6 146.2L528.2 121.9L552.7 103.8L577.3 94.1L601.8 80.7L626.4 56L650.9 55L675.5 54.1L700 53.3"/>
  <circle class="f2" cx="430" cy="260.4" r="3"/>
  <circle class="f2" cx="454.5" cy="255.2" r="3"/>
  <circle class="f2" cx="479.1" cy="183.4" r="3"/>
  <circle class="f2" cx="503.6" cy="146.2" r="3"/>
  <circle class="f2" cx="528.2" cy="121.9" r="3"/>
  <circle class="f2" cx="552.7" cy="103.8" r="3"/>
  <circle class="f2" cx="577.3" cy="94.1" r="3"/>
  <circle class="f2" cx="601.8" cy="80.7" r="3"/>
  <circle class="f2" cx="626.4" cy="56" r="3"/>
  <circle class="f2" cx="650.9" cy="55" r="3"/>
  <circle class="f2" cx="675.5" cy="54.1" r="3"/>
  <circle class="f2" cx="700" cy="53.3" r="3"/>
  <path class="s3" d="M430 288.1L454.5 288.1L479.1 288.1L503.6 288.1L528.2 288.1L552.7 288.1L577.3 242.3L601.8 159.5L626.4 121.9L650.9 87.9L675.5 87.2L700 86.5"/>
  <circle class="f3" cx="430" cy="288.1" r="3"/>
  <circle class="f3" cx="454.5" cy="288.1" r="3"/>
  <circle class="f3" cx="479.1" cy="288.1" r="3"/>
  <circle class="f3" cx="503.6" cy="288.1" r="3"/>
  <circle class="f3" cx="528.2" cy="288.1" r="3"/>
  <circle class="f3" cx="552.7" cy="288.1" r="3"/>
  <circle class="f3" cx="577.3" cy="242.3" r="3"/>
  <circle class="f3" cx="601.8" cy="159.5" r="3"/>
  <circle class="f3" cx="626.4" cy="121.9" r="3"/>
  <circle class="f3" cx="650.9" cy="87.9" r="3"/>
  <circle class="f3" cx="675.5" cy="87.2" r="3"/>
  <circle class="f3" cx="700" cy="86.5" r="3"/>
  <path class="s4" d="M430 107.7L454.5 104.7L479.1 102.8L503.6 101.2L528.2 100L552.7 98.8L577.3 97.8L601.8 96.8L626.4 95.9L650.9 95L675.5 94.1L700 93.2"/>
  <circle class="f4" cx="430" cy="107.7" r="3"/>
  <circle class="f4" cx="454.5" cy="104.7" r="3"/>
  <circle class="f4" cx="479.1" cy="102.8" r="3"/>
  <circle class="f4" cx="503.6" cy="101.2" r="3"/>
  <circle class="f4" cx="528.2" cy="100" r="3"/>
  <circle class="f4" cx="552.7" cy="98.8" r="3"/>
  <circle class="f4" cx="577.3" cy="97.8" r="3"/>
  <circle class="f4" cx="601.8" cy="96.8" r="3"/>
  <circle class="f4" cx="626.4" cy="95.9" r="3"/>
  <circle class="f4" cx="650.9" cy="95" r="3"/>
  <circle class="f4" cx="675.5" cy="94.1" r="3"/>
  <circle class="f4" cx="700" cy="93.2" r="3"/>
  <text x="477" y="95.7" text-anchor="middle">Monte Carlo</text>
  <text x="494" y="191.4" text-anchor="start">Simpson grid</text>
  <text x="611.8" y="173.5" text-anchor="start">Gauss grid</text>
</svg>
<figcaption>Left: the integral of e<sup>x</sup> over [0, 1]. Gauss quadrature reaches machine precision with 6 points; Monte Carlo (expected error) needs a hundred times the points for each digit. Right: the product of (π/2) sin πx over a unit cube in <i>d</i> dimensions, always with at most a million points. The grids run out of points per axis, three at <i>d</i> = 12, while the sampling error grows slowly and only through the variance of the integrand.</figcaption>
</figure>

A product grid with $N$ points in $d$ dimensions has spacing $h \sim N^{-1/d}$, so Simpson's error falls only as $N^{-4/d}$. For $d > 8$ that is slower than Monte Carlo's $N^{-1/2}$. This **curse of dimensionality** is why statistical and quantum many-body physics, whose integrals have thousands of dimensions, runs on [random sampling](monte-carlo-and-md.html). Quasi-Monte Carlo sequences (Sobol, Halton) improve the rate to nearly $N^{-1}$ for smooth integrands of moderate dimension.

Composite Simpson's rule in a few lines:

```python
import numpy as np

def simpson(f, a, b, n):
    """Composite Simpson's rule with n (even) subintervals."""
    if n % 2:
        n += 1
    x = np.linspace(a, b, n + 1)
    y = f(x)
    h = (b - a) / n
    return h / 3 * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum())

print(simpson(np.sin, 0.0, np.pi, 100) - 2.0)   # error ~ 1e-8: O(h^4)
```

In practice `scipy.integrate.quad` (adaptive Gauss-Kronrod, 1D), `scipy.integrate.cubature` (adaptive, multidimensional, SciPy 1.15 and later), and `scipy.integrate.qmc_quad` (quasi-Monte Carlo) cover most needs.

## Root finding and nonlinear equations

| Method | Requirements | Convergence | Notes |
|---|---|---|---|
| Bisection | Bracket $[a, b]$ with a sign change | Linear (one bit per step) | Guaranteed; slow |
| Newton-Raphson | $f'$ and a good initial guess | Quadratic | Fast near the root; can diverge far from it |
| Secant | Two initial points | Superlinear (order about 1.618) | Newton without derivatives |
| Brent's method | Bracket | Superlinear, never worse than bisection | The standard robust choice (`scipy.optimize.brentq`) |
| Newton-Krylov | Jacobian-vector products | Quadratic (inexact) | Large nonlinear systems from discretized PDEs |

Newton's method, $x_{k+1} = x_k - f(x_k)/f'(x_k)$, generalizes to systems as $J(\mathbf{x}_k)\,\Delta\mathbf{x} = -\mathbf{F}(\mathbf{x}_k)$. Each step requires a linear solve with the Jacobian $J$; for large PDE systems this is done iteratively (see [Krylov methods](hpc-and-ml.html#krylov-methods-conjugate-gradient)), and line searches or trust regions make the iteration robust far from the solution.

## Ordinary differential equations

An initial-value problem $\dot{\mathbf{y}} = \mathbf{f}(t, \mathbf{y})$ is solved by stepping the state forward in time. Three concerns govern the choice of scheme: **accuracy** (error per step), **stability** (whether errors grow over many steps), and **structure** (whether conserved quantities are respected).

### Runge-Kutta methods and adaptive stepping

The forward **Euler** method $\mathbf{y}_{n+1} = \mathbf{y}_n + h\,\mathbf{f}(t_n, \mathbf{y}_n)$ is first order: its global error is $O(h)$. The classical **fourth-order Runge-Kutta** method (RK4) samples $\mathbf{f}$ four times per step and combines the slopes so that errors cancel through fourth order:

$$
\begin{aligned}
\mathbf{k}_1 &= \mathbf{f}(t_n, \mathbf{y}_n), &
\mathbf{k}_2 &= \mathbf{f}\left(t_n + \tfrac{h}{2}, \mathbf{y}_n + \tfrac{h}{2}\mathbf{k}_1\right), \\
\mathbf{k}_3 &= \mathbf{f}\left(t_n + \tfrac{h}{2}, \mathbf{y}_n + \tfrac{h}{2}\mathbf{k}_2\right), &
\mathbf{k}_4 &= \mathbf{f}(t_n + h, \mathbf{y}_n + h\mathbf{k}_3), \\
\mathbf{y}_{n+1} &= \mathbf{y}_n + \tfrac{h}{6}\left(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4\right)
\end{aligned}
$$

The local error is $O(h^5)$ and the global error $O(h^4)$: halving $h$ reduces the error about sixteenfold.

A fixed step is wasteful when the solution changes pace. **Embedded Runge-Kutta pairs** compute two solutions of different order from the same function evaluations; their difference estimates the local error, and the step is enlarged or reduced to keep that estimate within a tolerance. The Dormand-Prince 5(4) pair is the default in SciPy's `solve_ivp` (`method="RK45"`) and in MATLAB's `ode45`; `DOP853` provides eighth order for tight tolerances. Solvers also support **event detection**, stopping the integration when a function of the state crosses zero:

```python
import numpy as np
from scipy.integrate import solve_ivp

def projectile(v0=50.0, angle_deg=45.0, drag=True):
    """Projectile with quadratic air drag (baseball-sized sphere)."""
    g, rho, cd, area, m = 9.81, 1.225, 0.47, 0.0042, 0.145
    k = 0.5 * rho * cd * area / m if drag else 0.0

    def rhs(t, s):
        x, y, vx, vy = s
        v = np.hypot(vx, vy)
        return [vx, vy, -k * v * vx, -g - k * v * vy]

    def hit_ground(t, s):          # event: height crosses zero going down
        return s[1]
    hit_ground.terminal, hit_ground.direction = True, -1

    th = np.radians(angle_deg)
    return solve_ivp(rhs, (0, 100), [0, 0, v0 * np.cos(th), v0 * np.sin(th)],
                     events=hit_ground, rtol=1e-9, atol=1e-9)

for drag in (False, True):
    sol = projectile(drag=drag)
    print(f"drag={drag}: range {sol.y_events[0][0][0]:.1f} m, time {sol.t_events[0][0]:.2f} s")
# drag=False: range 254.8 m, time 7.21 s   (analytic: v0^2/g = 254.8 m)
# drag=True:  range 107.2 m, time 5.46 s
```

The drag-free case reproduces the analytic range $v_0^2/g$, a basic verification before trusting the drag result.

### Stiff equations

A system is **stiff** when it mixes very different time scales: fast chemical reactions alongside slow ones, or the fine-grid modes of a discretized diffusion equation. An explicit method must keep its step below a limit set by the fastest scale for *stability*, even after that component has died away and no longer matters for *accuracy*. Implicit methods, which solve an equation for $\mathbf{y}_{n+1}$ at each step, stay stable with far larger steps. [Differential Equations](../../math/differential-equations.html#stiffness) shows the stability regions behind this.

Robertson's three-species chemical kinetics problem, integrated to $t = 100$ in SciPy, shows the size of the effect. At `rtol=1e-6, atol=1e-10`, `BDF` needs 431 function evaluations and `Radau` 726, while the explicit `RK45` needs about 730,000. At SciPy's default tolerances (`1e-3`, `1e-6`) `RK45` does worse than run slowly: it blows up at $t \approx 2.5$ and reports failure. Check `sol.success`.

| Solver (`solve_ivp`) | Type | Use |
|---|---|---|
| `RK45`, `DOP853` | Explicit Runge-Kutta | Non-stiff problems |
| `Radau` | Implicit Runge-Kutta, order 5 | Stiff problems, high accuracy |
| `BDF` | Backward differentiation formulas, variable order | Stiff problems, large systems |
| `LSODA` | Switches automatically between Adams and BDF | Unknown or changing stiffness |

A Jacobian (analytic, or with its sparsity pattern supplied through `jac_sparsity`) makes implicit solvers much faster for large systems. For demanding work, the SUNDIALS suite (CVODE, IDA, ARKODE) and Julia's DifferentialEquations.jl provide wider choices of methods.

### Symplectic integrators

For Hamiltonian systems (planetary orbits, molecular dynamics, particle accelerators) the long-term behaviour matters more than the error at any single time. General-purpose methods such as RK4 ignore the geometric structure of Hamiltonian flow, and their energy error accumulates. **Symplectic integrators** preserve phase-space volume exactly and very nearly conserve a slightly perturbed "shadow" Hamiltonian, so for a small enough step the energy error stays bounded for exponentially long times. The most widely used is second-order **velocity Verlet** (leapfrog), with one force evaluation per step:

$$
\mathbf{v}_{n+1/2} = \mathbf{v}_n + \tfrac{h}{2}\mathbf{a}(\mathbf{x}_n), \qquad
\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{v}_{n+1/2}, \qquad
\mathbf{v}_{n+1} = \mathbf{v}_{n+1/2} + \tfrac{h}{2}\mathbf{a}(\mathbf{x}_{n+1})
$$

For a Kepler orbit of eccentricity 0.44 ($GM = 1$, starting at $r = 1$ with $v = 1.2$, step $h = 0.1$):

| Integrator | Force evaluations per step | $\lvert\Delta E/E_0\rvert$ at $t = 10^2$ | at $t = 10^3$ | at $t = 10^4$ |
|---|---|---|---|---|
| RK4 | 4 | $1.1 \times 10^{-5}$ | $9.7 \times 10^{-5}$ | $9.6 \times 10^{-4}$ |
| Velocity Verlet | 1 | $2.8 \times 10^{-3}$ | $2.8 \times 10^{-3}$ | $2.8 \times 10^{-3}$ |

RK4 wins over short times, but its error grows in proportion to time. Verlet's is larger and stays put, at a quarter of the cost. [Computational Methods in classical mechanics](../classical-mechanics/computational-classical-mechanics.html) has this comparison as a live experiment, the theory behind the shadow Hamiltonian, and higher-order and Wisdom–Holman schemes.

## Partial differential equations

PDEs are classified by the character of their solutions, which determines the appropriate numerical method:

| Type | Prototype | Physics | Character | Typical numerics |
|---|---|---|---|---|
| Elliptic | Poisson $\nabla^2 u = f$ | Electrostatics, steady heat flow, pressure in incompressible flow | Boundary-value problem; every point depends on all others | Sparse linear solve (multigrid, preconditioned CG), FFT on periodic domains |
| Parabolic | Heat $u_t = \alpha \nabla^2 u$ | Diffusion, viscosity, the Schrödinger equation in imaginary time | Smoothing, infinite propagation speed | Implicit time stepping (Crank-Nicolson, BDF) |
| Hyperbolic | Wave $u_{tt} = c^2 \nabla^2 u$, advection $u_t + c\,u_x = 0$ | Sound, electromagnetism, gas dynamics | Finite propagation speed, can form shocks | Explicit time stepping under a CFL limit; upwind and shock-capturing schemes |

### Explicit finite differences and stability

The simplest scheme for the heat equation is **FTCS** (forward in time, centred in space). In one dimension each node moves towards the average of its two neighbours:

$$
u_j^{n+1} = u_j^n + r\left(u_{j+1}^n - 2u_j^n + u_{j-1}^n\right), \qquad r = \frac{\alpha\,\Delta t}{\Delta x^2}
$$

At $r = \tfrac12$ the node lands exactly on that average. Any larger and it overshoots, and a zigzag from node to node grows instead of shrinking.

{% include lab.html id="heat-equation" title="Crossing the stability limit" caption="At r = 0.52, just 4% over the limit, a zigzag grows on top of a solution that is otherwise accurate. Drop r to 0.45 and it heals; above 0.6 the run is destroyed in seconds. Then try the smooth hump at 0.52: nothing seems wrong until round-off, amplified about 8% per step, surfaces after some 450 steps. The right panel shows why: every wavelength whose growth factor lies in the shaded band is safe. Crank–Nicolson is never unstable, but at r = 2 its short waves flip sign and ring; backward Euler damps them." %}

**Von Neumann stability analysis** is the right-hand panel. Substitute a Fourier mode $u_j^n = G^n e^{\mathrm{i}kj\Delta x}$ and require $|G| \le 1$ for every wavenumber the grid can hold:

$$
G = 1 - 4r\sin^2\left(\frac{k\,\Delta x}{2}\right) \ \ge\ 1 - 4r \ \ge\ -1 \quad\Longrightarrow\quad r \le \tfrac12
$$

The worst mode is the shortest, which alternates in sign from node to node. In $d$ dimensions the zigzags add and the limit becomes $r \le 1/(2d)$. Halving $\Delta x$ forces a time step four times smaller, which is why implicit schemes are preferred on fine grids. The unconditionally stable **Crank–Nicolson** scheme averages the spatial operator between time levels, is second order in time, and costs one sparse linear solve per step.

In 2D the limit is $r = 1/4$:

```python
import numpy as np

def heat_ftcs(n=101, alpha=1.0, t_end=0.05, r=0.24):
    """2D heat equation on the unit square, u = 0 on the boundary, FTCS scheme."""
    dx = 1.0 / (n - 1)
    dt = r * dx**2 / alpha                          # r <= 1/4 for stability
    x = np.linspace(0, 1, n)
    u = np.outer(np.sin(np.pi * x), np.sin(np.pi * x))   # lowest Fourier mode
    steps = int(round(t_end / dt))
    for _ in range(steps):
        u[1:-1, 1:-1] += r * (u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:]
                              + u[1:-1, :-2] - 4 * u[1:-1, 1:-1])
    exact = np.exp(-2 * np.pi**2 * alpha * steps * dt)    # decay of the peak value
    return u.max(), exact

print(heat_ftcs())            # about (0.37271, 0.37277): stable and accurate
print(heat_ftcs(r=0.26))      # peak near 1e46: round-off in the grid-scale
                              # mode is amplified by |G| = 1.08 every step
```

For hyperbolic equations the analogous requirement is the **Courant-Friedrichs-Lewy (CFL) condition**: information in the scheme must be able to travel at least as fast as in the equation, $c\,\Delta t / \Delta x \le C_{\max}$ with $C_{\max}$ of order 1 for explicit schemes. The CFL condition is necessary for stability but not sufficient: FTCS applied to the advection equation is unstable for every time step, which is why advection is discretized with upwind or Lax-Wendroff-type schemes. The **Lax equivalence theorem** ties these ideas together: for a consistent scheme for a well-posed linear problem, stability is equivalent to convergence.

### Spectral methods

For smooth solutions on periodic domains, **spectral methods** expand the solution in Fourier modes, where derivatives become multiplications: $\partial_x \to \mathrm{i}k_x$ and $\nabla^2 \to -|\mathbf{k}|^2$. The error decreases faster than any power of $1/N$ for smooth solutions (spectral accuracy), and the FFT makes each transform $O(N \log N)$. Solving the periodic Poisson equation $\nabla^2 u = f$ becomes a division in Fourier space:

```python
import numpy as np

def poisson_periodic(f, L=2 * np.pi):
    """Solve lap(u) = f on a periodic [0, L)^2 grid; f must have zero mean."""
    n = f.shape[0]
    k = 2 * np.pi * np.fft.fftfreq(n, d=L / n)      # angular wavenumbers
    KX, KY = np.meshgrid(k, k, indexing="ij")
    K2 = KX**2 + KY**2
    K2[0, 0] = 1.0                                  # avoid division by zero
    u_hat = -np.fft.fft2(f) / K2
    u_hat[0, 0] = 0.0                               # fix the free constant: zero mean
    return np.fft.ifft2(u_hat).real

x = np.linspace(0, 2 * np.pi, 64, endpoint=False)
X, Y = np.meshgrid(x, x, indexing="ij")
u_exact = np.sin(X) * np.cos(3 * Y)
print(np.abs(poisson_periodic(-10 * u_exact) - u_exact).max())   # ~3e-15
```

Non-periodic problems use Chebyshev or Legendre polynomial expansions instead; the Dedalus framework and spectral-element codes (Nek5000/NekRS) apply these ideas to large problems.

## Practical guidelines

- **Use tested libraries for standard tasks.** SciPy's `solve_ivp`, `quad`, sparse solvers, and FFTs, or PETSc and SUNDIALS at scale, are faster and better tested than hand-written equivalents. Write your own to learn, or when the problem demands something special.
- **Always run a convergence study.** Halve the step size or mesh spacing and check that the error falls at the theoretical rate. Richardson extrapolation of two resolutions also gives an error estimate for the finer one.
- **Test against exact solutions** and monitor conserved quantities (energy, mass, momentum, norm) throughout a run.
- **Match the method to the problem's structure**: implicit solvers for stiff problems, symplectic integrators for long Hamiltonian runs, conservative finite volumes for shocks, Monte Carlo for high dimensions.
- **Profile before optimizing**, then address the real bottleneck; see [High-Performance Computing](hpc-and-ml.html#performance-in-practice).

## See also

- [Differential Equations](../../math/differential-equations.html): the equations themselves, stability regions, and separation of variables.
- [Computational Methods in classical mechanics](../classical-mechanics/computational-classical-mechanics.html): symplectic integrators and N-body codes.
- [Computational Methods in quantum mechanics](../quantum-mechanics/qm-computational-methods.html): numerical solution of the Schrödinger equation.
- [Statistical Mechanics](../statistical-mechanics/): the ensembles that Monte Carlo and molecular dynamics sample.
