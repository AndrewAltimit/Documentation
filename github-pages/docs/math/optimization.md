---
layout: docs
title: "Mathematics: Optimization"
description: "Finding the best point: convexity, gradient methods and their rates, Newton's method, constraints and duality, linear programming and stochastic methods."
permalink: /docs/math/optimization.html
---

An optimisation problem has three parts: variables $x$, an objective $f(x)$ to make small, and constraints that say which $x$ are allowed. Fitting a model, planning a route, pricing a contract and training a network all fit the mould. What decides whether a problem is easy is not its size but its shape. Convex problems with a million variables are routine, while small non-convex ones can be out of reach. This page explains how to recognise the good shapes, what each family of algorithms costs, and what the multipliers a solver returns are telling you.

## Convexity

A set is convex if it contains the segment between any two of its points. A function is convex if its graph never rises above its chords:

$$f(\theta x+(1-\theta)y)\le\theta f(x)+(1-\theta)f(y),\qquad 0\le\theta\le1.$$

<figure class="fig">
<svg viewBox="0 0 740 290" role="img" aria-label="A convex and a non-convex function">
  <path class="axis" d="M30 240L340 240"/>
  <path class="axis" d="M30 40L30 240"/>
  <text class="th" x="185" y="30" text-anchor="middle">Convex</text>
  <path class="s1" d="M30 83.3L40.4 96.5L50.7 108.7L61.1 120.1L71.5 130.6L81.8 140.2L92.2 148.8L102.6 156.6L112.9 163.4L123.3 169.3L133.7 174.2L144 178.2L153.4 180.9L163.7 183L173.1 184L183.4 184.1L192.8 183.3L202.1 181.5L211.4 178.8L220.8 175.1L230.1 170.4L239.4 164.5L247.7 158.4L257.1 150.4L265.4 142.2L273.6 132.9L281.9 122.4L290.2 110.7L297.5 99.4L304.7 87L312 73.4L319.3 58.6L326.5 42.4"/>
  <path class="s2" d="M62.3 121.4L307.7 81.6"/>
  <circle class="f2" cx="62.3" cy="121.4" r="4"/>
  <circle class="f2" cx="307.7" cy="81.6" r="4"/>
  <path class="s3" d="M136.6 240L333.5 95.7"/>
  <circle class="f3" cx="243.1" cy="161.9" r="4"/>
  <text x="133.3" y="93" text-anchor="middle">chord above</text>
  <text x="207.6" y="227.9">tangent below</text>
  <path class="axis" d="M400 240L710 240"/>
  <path class="axis" d="M400 40L400 240"/>
  <text class="th" x="555" y="30" text-anchor="middle">Not convex</text>
  <path class="s1" d="M406.2 44.4L411.7 82.4L417.9 118.5L424.1 147.7L427.2 159.9L431.1 173L434.2 182L438.1 191.5L441.2 197.7L445.1 203.9L448.9 208.6L452.8 211.7L456.7 213.6L459 214.2L461.4 214.3L465.3 213.7L469.9 211.9L474.6 208.9L479.2 205L484.7 199.5L490.1 193.3L515.8 160.4L522 153L528.2 146.3L535.2 139.8L541.4 135L548.4 130.8L554.6 128.4L560.8 127L567.8 126.8L574 127.8L581 130.1L587.2 133.1L593.5 136.7L614.4 151.3L620.7 155.4L626.1 158.3L631.5 160.4L637 161.5L641.6 161.4L646.3 160L651 157.4L654.1 154.7L657.2 151.3L660.3 147L662.6 143.2L668 132.2L672.7 120.1L677.4 105.3L682 87.5L686.7 66.4L691.4 41.8"/>
  <circle class="f3" cx="461.1" cy="214.3" r="5"/>
  <text x="461.1" y="234.3" text-anchor="middle">global minimum</text>
  <circle class="f2" cx="565.1" cy="126.7" r="5"/>
  <text x="565.1" y="114.7" text-anchor="middle">local maximum</text>
  <circle class="f2" cx="638.7" cy="161.6" r="5"/>
  <text x="638.7" y="181.6" text-anchor="middle">local minimum</text>
</svg>
<figcaption>Left: a convex function lies below every chord and above every tangent, so a flat tangent certifies a global minimum. Right: with convexity gone, a zero gradient may be a local minimum, a maximum or the global minimum, and no local test tells the two minima apart.</figcaption>
</figure>

There are three equivalent tests, each useful at a different moment:

| Test | Statement | Needs |
|---|---|---|
| Chord | The inequality above | Nothing |
| Tangent | $f(y)\ge f(x)+\nabla f(x)^{\mathsf T}(y-x)$ for all $x,y$ | $f$ differentiable |
| Curvature | $\nabla^2f(x)\succeq0$ everywhere | $f$ twice differentiable |

The tangent test contains the main theorem. If $\nabla f(x)=0$ then $f(y)\ge f(x)$ for every $y$: **a stationary point of a convex function is a global minimum**. Local information gives a global certificate.

In practice convexity is usually recognised from building blocks. Norms, $e^x$, $-\log x$, $x\log x$, and quadratics with positive semidefinite matrices are convex. Sums with non-negative weights, pointwise maxima, and composition with an affine map preserve convexity. Least squares, logistic regression, support vector machines and maximum entropy are convex for these reasons; neural networks, clustering and anything with integer variables are not.

### Two numbers that set the difficulty

- $f$ is **$L$-smooth** if its gradient changes at rate at most $L$ (largest Hessian eigenvalue at most $L$). The function lies under a parabola of curvature $L$, so it is safe to take a step.
- $f$ is **$\mu$-strongly convex** if the smallest Hessian eigenvalue is at least $\mu>0$. The function lies over a parabola of curvature $\mu$, so a small gradient means you are near the minimum.

Their ratio $\kappa=L/\mu$ is the **condition number**: how elongated the contours are. For $\kappa=1$ they are spheres and one gradient step solves the problem. For $\kappa=10^6$ the valley is a thousand times longer than it is wide.

## Gradient descent

$$x_{k+1} = x_k-\eta\,\nabla f(x_k)$$

With $\eta=1/L$, smoothness guarantees progress at every step, convex or not:

$$f(x_{k+1})\le f(x_k)-\frac1{2L}\lVert\nabla f(x_k)\rVert^2.$$

**Worked example.** Take $f = \tfrac12(x^2+25y^2)$, so $L=25$, $\mu=1$. A step multiplies $x$ by $1-\eta$ and $y$ by $1-25\eta$. For $\eta=0.04$ the $y$ error vanishes at once while $x$ keeps 96% of its value. For $\eta>0.08$ the factor $1-25\eta$ is below $-1$ and the iteration diverges, however small $x$ is. The steep direction limits the step, and the flat direction suffers for it. The best fixed step, $2/(L+\mu)=1/13$, shrinks both by $12/13$.

{% include lab.html id="gradient-descent" title="Gradient descent, momentum and Adam" caption="On the narrow valley, raise the step until step × curvature passes 2: gradient descent diverges, while momentum still converges. Set momentum to 0.95 and it overshoots and oscillates. On the four-minima surface, move the start a little and see each method change its mind. On the saddle, plain gradient descent lingers longest at the flat point. Crosses mark the minima." %}

### Rates

Rates are quoted for the gap $f(x_k)-f^\star$, with $R=\lVert x_0-x^\star\rVert$.

| Class of $f$ | Gradient descent | Accelerated | Best possible for first-order methods |
|---|---|---|---|
| Smooth, convex | $LR^2/2k$ | $2LR^2/(k+1)^2$ | $\Omega(LR^2/k^2)$ |
| Smooth, strongly convex | $(1-1/\kappa)^k$ | $(1-1/\sqrt\kappa)^k$ | $\sqrt\kappa$ dependence |
| Convex, not smooth (gradients at most $G$) | $GR/\sqrt k$, subgradient method | | $\Omega(GR/\sqrt k)$ |
| Smooth, not convex | $\min_i\lVert\nabla f(x_i)\rVert^2\le2L(f(x_0)-f^\star)/k$ | | Stationary points only |

The first and second rows are qualitatively different. $1/k$ is *sublinear*: each extra digit costs ten times as many steps. $(1-1/\kappa)^k$ is *linear*: each digit costs the same, about $2.3\kappa$ steps.

> **Recent result.** The $1/k$ rate belongs to the constant step size, not to gradient descent. Altschuler and Parrilo's *silver* schedule mixes short steps with occasional ones far above the usual limit $2/L$ and reaches $O(1/k^{1.2716})$ with no momentum, where the exponent is $\log_2(1+\sqrt2)$ (Mathematical Programming, 2025). Preprints from [September](https://arxiv.org/abs/2609.09152) and [November 2026](https://arxiv.org/abs/2611.30100) give matching lower bounds: no step schedule fixed in advance does better.

### Choosing the step without knowing L

**Backtracking line search** starts with a large $\eta$ and halves it until the decrease is a reasonable share of what the slope predicts (the Armijo condition):

$$f(x-\eta\nabla f)\le f(x)-c\,\eta\,\lVert\nabla f\rVert^2,\qquad c\approx10^{-4}\text{ to }0.3.$$

It adapts to the local curvature and costs a few extra function values. Rescaling the variables so that their curvatures are similar (*preconditioning*, or just standardising the features) attacks $\kappa$ itself and often helps more than a better algorithm.

## Momentum

Gradient descent forgets. In a narrow valley successive gradients cancel across the valley and agree along it, so an average of past gradients points where we want to go. **Heavy-ball** momentum (Polyak, 1964) keeps a velocity:

$$v_{k+1} = \beta v_k-\eta\nabla f(x_k),\qquad x_{k+1} = x_k+v_{k+1}.$$

It is a discretised damped oscillator, $\ddot x+\gamma\dot x = -\nabla f$, and the best $\beta$ is close to [critical damping](differential-equations.html#the-tracedeterminant-plane). Along a constant slope the velocity builds up to $1/(1-\beta)$ times a plain step: a factor of 10 at $\beta=0.9$.

**Nesterov's method** (1983) evaluates the gradient after the momentum move rather than before:

$$y_k = x_k+\beta_k(x_k-x_{k-1}),\qquad x_{k+1} = y_k-\eta\nabla f(y_k).$$

That small change gives the accelerated rates for every smooth convex function. Heavy ball achieves them on quadratics, but with the same tuning it can cycle for ever on some strongly convex functions.

<figure class="fig">
<svg viewBox="0 0 760 370" role="img" aria-label="Convergence of five first-order methods on a quadratic with condition number 100">
  <path class="grid" d="M60 56.8L600 56.8"/>
  <path class="grid" d="M60 119.1L600 119.1"/>
  <path class="grid" d="M60 181.4L600 181.4"/>
  <path class="grid" d="M60 243.7L600 243.7"/>
  <path class="grid" d="M60 306L600 306"/>
  <path class="grid" d="M60 36L60 306"/>
  <path class="grid" d="M150 36L150 306"/>
  <path class="grid" d="M240 36L240 306"/>
  <path class="grid" d="M330 36L330 306"/>
  <path class="grid" d="M420 36L420 306"/>
  <path class="grid" d="M510 36L510 306"/>
  <path class="grid" d="M600 36L600 306"/>
  <text class="t2" x="53" y="60.8" text-anchor="end">1</text>
  <text class="t2" x="53" y="123.1" text-anchor="end">10<tspan dy="-5">−3</tspan></text>
  <text class="t2" x="53" y="185.4" text-anchor="end">10<tspan dy="-5">−6</tspan></text>
  <text class="t2" x="53" y="247.7" text-anchor="end">10<tspan dy="-5">−9</tspan></text>
  <text class="t2" x="53" y="310" text-anchor="end">10<tspan dy="-5">−12</tspan></text>
  <text class="t2" x="60" y="323" text-anchor="middle">0</text>
  <text class="t2" x="150" y="323" text-anchor="middle">50</text>
  <text class="t2" x="240" y="323" text-anchor="middle">100</text>
  <text class="t2" x="330" y="323" text-anchor="middle">150</text>
  <text class="t2" x="420" y="323" text-anchor="middle">200</text>
  <text class="t2" x="510" y="323" text-anchor="middle">250</text>
  <text class="t2" x="600" y="323" text-anchor="middle">300</text>
  <path class="axis" d="M60 306L600 306"/>
  <path class="axis" d="M60 36L60 306"/>
  <text class="t2" x="330" y="342" text-anchor="middle">iteration</text>
  <text class="t2" x="30" y="26">relative gap</text>
  <path class="s1" d="M60 56.8L61.8 67.2L63.6 72L65.4 75.2L67.2 77.6L70.8 81.3L74.4 84.1L78 86.3L83.4 89.1L88.8 91.4L103.2 96.4L121.2 101.2L142.8 106L173.4 111.8L209.4 117.8L252.6 124.2L303 131.2L362.4 138.9L432.6 147.6L600 167.2"/>
  <path class="s2" d="M60 56.8L61.8 53.1L63.6 53.4L69 55.3L72.6 57.3L74.4 58.8L78 62.6L85.2 71.3L97.8 89.8L105 101.2L117.6 122.2L144.6 169.7L177 229.1L216.6 303.5"/>
  <path class="s3" d="M60 56.8L61.8 67.2L63.6 75.4L65.4 80.5L67.2 83.9L72.6 92.1L78 99.5L85.2 108.5L94.2 119.1L119.4 146.5L155.4 183.4L196.8 224.7L277.8 304.3"/>
  <path class="s4" d="M60 56.8L61.8 69.5L63.6 77.3L67.2 87.9L70.8 96.2L81.6 118.5L88.8 134.4L96 152.2L103.2 172.1L108.6 188.8L115.8 213.6L117.6 215.6L121.2 228.8L123 233.5L124.8 237.2L128.4 252.3L130.2 254.2L133.8 269.9L135.6 271.8L137.4 280.3L139.2 286.4L141 290.6L142.8 300.2L144.6 304.6"/>
  <text x="606" y="171.2">gradient descent</text>
  <text class="t2" x="67.2" y="268.6">conjugate</text>
  <text class="t2" x="67.2" y="283.2">gradients</text>
  <text x="236.4" y="256.2">Nesterov</text>
  <text x="81.6" y="49.5">heavy ball</text>
</svg>
<figcaption>Gap to the minimum on a 60-dimensional quadratic with condition number <i>κ</i> = 100. Plain gradient descent needs a number of steps proportional to <i>κ</i>; the accelerated methods need a number proportional to √<i>κ</i>. Conjugate gradients, which picks the best point in the whole Krylov space, is the limit of what first-order information allows on a quadratic.</figcaption>
</figure>

On this problem the steps needed to reduce the gap by a factor of a million were 371 for gradient descent with $\eta=1/L$, 282 with the best fixed step, 52 for Nesterov, 51 for tuned heavy ball and 26 for conjugate gradients. Newton's method would take one.

## Newton and quasi-Newton methods

Gradient descent models $f$ as a round bowl. Newton's method uses the actual curvature, and jumps to the minimum of the local quadratic model:

$$x_{k+1} = x_k-\bigl[\nabla^2f(x_k)\bigr]^{-1}\nabla f(x_k).$$

It is unaffected by linear changes of variables, so $\kappa$ drops out, and near a minimum with non-singular Hessian it converges *quadratically*: the number of correct digits doubles at each step.

**Worked example.** Minimise $f(x)=e^x-2x$, whose minimum is $\ln2 = 0.693147\ldots$, starting from $x=0$:

| Step | Newton, $x\leftarrow x-1+2e^{-x}$ | Error | Gradient descent ($\eta=0.3$), error |
|---|---|---|---|
| 1 | 1.000000000000 | 3.1e-1 | 3.9e-1 |
| 2 | 0.735758882343 | 4.3e-2 | 2.0e-1 |
| 3 | 0.694042299919 | 9.0e-4 | 9.0e-2 |
| 4 | 0.693147581060 | 4.0e-7 | 3.8e-2 |
| 5 | 0.693147180560 | 8.0e-14 | 1.6e-2 |

Two things can go wrong. Far from the solution the full step may overshoot or diverge, so practical codes use a line search or a *trust region*. Where the Hessian is not positive definite, Newton heads for saddles and maxima as readily as minima, so the Hessian must be modified.

The other obstacle is cost. With $n=10^6$ variables a dense Hessian takes 8 TB in double precision. Quasi-Newton methods build an estimate from successive gradient differences, using the secant condition $B_{k+1}(x_{k+1}-x_k)=\nabla f(x_{k+1})-\nabla f(x_k)$.

| Method | Work per step, beyond the gradient | Memory | Local convergence |
|---|---|---|---|
| Gradient, momentum | $O(n)$ | $O(n)$ | Linear |
| L-BFGS (last $m\approx10$ pairs) | $O(mn)$ | $O(mn)$ | Linear, usually much faster than gradient |
| BFGS | $O(n^2)$ | $O(n^2)$ | Superlinear |
| Newton | Hessian, plus $O(n^3)$ to factor it | $O(n^2)$ | Quadratic |
| Newton–CG | A few Hessian-vector products | $O(n)$ | Superlinear |
| Gauss–Newton, Levenberg–Marquardt | Least squares with the Jacobian | $O(mn)$ for $m$ residuals | Fast when residuals are small |

For a smooth problem without constraints, L-BFGS is a good default from a few dozen variables to millions. For nonlinear least squares use Levenberg–Marquardt.

## Constraints and the KKT conditions

Minimise $f(x)$ subject to $g_i(x)\le0$ and $h_j(x)=0$. Picture a ball rolling downhill inside a fence. It stops where the pull of the slope is balanced by the push of the fences it is touching. Fences it is not touching push with zero force, and a fence can only push inwards.

<figure class="fig">
<svg viewBox="0 0 740 390" role="img" aria-label="Contours of a quadratic with a constrained minimum on the boundary of the feasible set">
  <path class="grid" d="M60 330L480 330"/>
  <path class="grid" d="M60 244.3L480 244.3"/>
  <path class="grid" d="M60 158.6L480 158.6"/>
  <path class="grid" d="M60 72.9L480 72.9"/>
  <path class="grid" d="M60 30L60 330"/>
  <path class="grid" d="M145.7 30L145.7 330"/>
  <path class="grid" d="M231.4 30L231.4 330"/>
  <path class="grid" d="M317.1 30L317.1 330"/>
  <path class="grid" d="M402.9 30L402.9 330"/>
  <text class="t2" x="53" y="334" text-anchor="end">0</text>
  <text class="t2" x="53" y="248.3" text-anchor="end">1</text>
  <text class="t2" x="53" y="162.6" text-anchor="end">2</text>
  <text class="t2" x="53" y="76.9" text-anchor="end">3</text>
  <text class="t2" x="60" y="347" text-anchor="middle">0</text>
  <text class="t2" x="145.7" y="347" text-anchor="middle">1</text>
  <text class="t2" x="231.4" y="347" text-anchor="middle">2</text>
  <text class="t2" x="317.1" y="347" text-anchor="middle">3</text>
  <text class="t2" x="402.9" y="347" text-anchor="middle">4</text>
  <path class="axis" d="M60 330L480 330"/>
  <path class="axis" d="M60 30L60 330"/>
  <text class="t2" x="270" y="366" text-anchor="middle">x</text>
  <path class="w1" d="M60 330L317.1 330L317.1 244.3L102.9 30L60 30Z"/>
  <path class="edge" d="M347.1 158.6L346.5 152.3L344.9 147.1L342.3 142.2L338.4 137.4L334.1 133.8L328.6 130.9L323.4 129.2L317.1 128.6L310.9 129.2L305.7 130.9L300.8 133.4L295.9 137.4L292 142.2L289.4 147.1L287.8 152.3L287.1 158.6L287.8 164.8L289.4 170.1L292 174.9L295.9 179.8L300.2 183.3L305.7 186.3L310.9 187.9L317.1 188.6L322.6 188.1L328.6 186.3L334.1 183.3L338.4 179.8L342.3 174.9L344.9 170.1L346.5 164.8L347.1 158.6"/>
  <path class="sa" d="M377.8 158.6L377.4 152.2L376.4 146L375.3 141.4L373.1 135.4L370.4 129.7L367.1 124.2L363.2 119.2L360 115.7L355.3 111.5L350.2 107.7L344.7 104.6L340.3 102.6L334.4 100.5L328.2 99L323.5 98.3L317.1 98L310.8 98.3L306.1 99L299.9 100.5L293.9 102.6L288.2 105.3L284.1 107.7L279 111.5L274.3 115.7L270 120.4L266.3 125.6L263.9 129.7L261.1 135.4L259 141.4L257.5 147.5L256.9 152.2L256.5 158.6L256.7 163.3L257.5 169.6L259 175.8L261.1 181.8L263.9 187.5L266.3 191.6L270 196.7L274.3 201.4L279 205.7L282.8 208.5L288.2 211.8L293.9 214.6L299.9 216.7L306.1 218.2L310.8 218.8L317.1 219.2L321.9 219L328.2 218.2L334.4 216.7L340.3 214.6L346.1 211.8L351.5 208.5L355.3 205.7L360 201.4L363.2 197.9L367.1 192.9L370.4 187.5L373.1 181.8L375.3 175.8L376.4 171.2L377.4 164.9L377.8 158.6"/>
  <path class="edge" d="M420 158.6L419.4 147.8L417.8 137.2L415.8 129.4L412.2 119.2L407.5 109.5L401.9 100.3L397.1 93.8L389.9 85.8L381.9 78.6L375.4 73.8L366.2 68.2L356.5 63.5L348.9 60.7L338.5 58L327.9 56.3L317.1 55.7L306.4 56.3L295.8 58L287.9 59.9L277.8 63.5L268.1 68.2L258.9 73.8L252.4 78.6L244.4 85.8L238.9 91.8L232.4 100.3L226.8 109.5L222.1 119.2L218.5 129.4L216.5 137.2L214.8 147.8L214.3 158.6L214.6 166.6L216 177.3L218.5 187.8L222.1 197.9L226.8 207.7L230.9 214.6L237.2 223.3L244.4 231.3L252.4 238.5L261.1 244.8L268.1 249L277.8 253.6L287.9 257.2L295.8 259.2L306.4 260.9L317.1 261.4L327.9 260.9L335.9 259.7L346.4 257.2L356.5 253.6L366.2 249L373.2 244.8L381.9 238.5L389.9 231.3L397.1 223.3L403.4 214.6L408.8 205.3L412.2 197.9L415.8 187.8L417.8 180L419.4 169.3L420 158.6"/>
  <path class="edge" d="M471.4 158.6L471.2 150.5L470.6 142.4L468.8 130.5L467.2 122.6L465.1 114.8L461.2 103.3L458.1 95.8L452.7 85L448.7 78L442 67.9L437 61.5L431.8 55.3L423.3 46.7L417.3 41.3L411.1 36.2L404.5 31.4"/>
  <path class="edge" d="M229.8 31.4L223.2 36.2L213.9 43.9L208 49.5L199.8 58.4L192.3 67.9L187.7 74.5L181.6 85L177.9 92.1L173.1 103.3L170.4 110.9L167.1 122.6L165.4 130.5L164.2 138.4L163.1 150.5L162.9 158.6L163.1 166.6L164.2 178.7L165.4 186.7L168.1 198.5L170.4 206.2L174.6 217.6L177.9 225L183.5 235.7L187.7 242.6L192.3 249.3L199.8 258.8L208 267.7L213.9 273.2L220 278.5L229.8 285.7L240 292.2L247.1 296L258.1 301.1L265.6 304L277.2 307.6L285.1 309.5L293 311L305 312.4L317.1 312.9L325.2 312.6L337.3 311.5L345.3 310.3L353.2 308.6L361 306.5L372.4 302.6L379.9 299.5L390.8 294.2L397.8 290.1L407.8 283.4L414.2 278.5L420.4 273.2L426.2 267.7L434.5 258.8L439.5 252.5L446.5 242.6L450.8 235.7L456.4 225L459.7 217.6L463.9 206.2L466.2 198.5L468.8 186.7L470.1 178.7L471.2 166.6L471.4 158.6"/>
  <path class="s2" d="M102.9 30L402.9 330"/>
  <path class="s2 dash" d="M317.1 330L317.1 30"/>
  <circle class="f3" cx="317.1" cy="158.6" r="5"/>
  <circle class="fa" cx="274.3" cy="201.4" r="6"/>
  <text class="th" x="107.1" y="252.9">feasible set</text>
  <text x="324.1" y="47.1">x ≤ 3</text>
  <text x="68.6" y="77.1">x + y ≤ 4</text>
  <path class="sa" d="M274.3 201.4L301.6 174.1"/>
  <path class="fa" d="M305.1 170.6L302.3 178L297.7 173.4Z"/>
  <text x="510" y="70">Green dot: unconstrained</text>
  <text x="510" y="88">minimum (3, 2), infeasible</text>
  <text class="th" x="510" y="130">Solution x* = (2.5, 1.5)</text>
  <text x="510" y="150">−∇f(x*) = (1, 1)</text>
  <text x="510" y="170">= 1 · (1, 1) + 0 · (1, 0)</text>
  <text class="t2" x="510" y="204">Multipliers: 1 for x + y ≤ 4,</text>
  <text class="t2" x="510" y="221">0 for x ≤ 3</text>
  <text class="t2" x="510" y="255">Relaxing 4 to 4.1 lowers the</text>
  <text class="t2" x="510" y="272">optimum by about 1 × 0.1</text>
</svg>
<figcaption>Minimise (<i>x</i> − 3)² + (<i>y</i> − 2)² subject to <i>x</i> + <i>y</i> ≤ 4, <i>x</i> ≤ 3 and <i>x</i>, <i>y</i> ≥ 0. At the solution (2.5, 1.5) the objective contour is tangent to the active constraint, so −∇<i>f</i> (the direction we would like to go) is a positive multiple of the outward normal. The constraint <i>x</i> ≤ 3 is inactive and exerts no force.</figcaption>
</figure>

Written out, these are the **Karush–Kuhn–Tucker conditions**, with the *multipliers* $\lambda_i,\nu_j$ as the forces:

| Condition | Formula | In the picture |
|---|---|---|
| Stationarity | $\nabla f+\sum_i\lambda_i\nabla g_i+\sum_j\nu_j\nabla h_j = 0$ | Forces balance |
| Primal feasibility | $g_i\le0,\ h_j=0$ | Inside the fence |
| Dual feasibility | $\lambda_i\ge0$ | Fences only push |
| Complementary slackness | $\lambda_ig_i = 0$ | No contact, no force |

For a convex problem (convex $f$ and $g_i$, affine $h_j$) these conditions are *sufficient* for a global optimum. They are *necessary*, for any differentiable problem, provided the constraints are well behaved at the solution, for instance with linearly independent active gradients. The proviso matters: for "minimise $x$ subject to $x^2\le0$" the answer is $x=0$, but $\nabla g=0$ there and no multiplier exists.

**Multipliers are prices.** In the figure, relax the constraint to $x+y\le b$. The optimal value becomes $(5-b)^2/2$, whose derivative at $b=4$ is $-1=-\lambda$. In general $\lambda_i$ is the rate at which the optimum improves per unit of slack in constraint $i$, so the multipliers a solver returns tell you which limits are worth paying to loosen.

With equality constraints only, this is the method of Lagrange multipliers. Applied to maximum entropy with a fixed mean energy it gives the Boltzmann distribution, and the multiplier is the [inverse temperature](../physics/statistical-mechanics/classical-and-quantum.html).

## Duality

Replace each hard constraint by a price and form the **Lagrangian** $\mathcal L(x,\lambda,\nu) = f(x)+\sum_i\lambda_ig_i(x)+\sum_j\nu_jh_j(x)$. Minimising over $x$ alone gives the dual function

$$q(\lambda,\nu) = \min_x\mathcal L(x,\lambda,\nu).$$

For any $\lambda\ge0$ and any feasible $x$, the added terms are at most zero, so $q(\lambda,\nu)\le f(x)$. Every choice of prices gives a lower bound on the optimum: this is **weak duality**, and it holds for every problem. The *dual problem* looks for the best such bound. It is always convex, even when the original is not.

**Worked example.** For the figure's problem, keep only $x+y\le4$. Minimising $(x-3)^2+(y-2)^2+\lambda(x+y-4)$ gives $x=3-\lambda/2$, $y=2-\lambda/2$, and so $q(\lambda)=\lambda-\lambda^2/2$. Its maximum is $\tfrac12$ at $\lambda=1$, equal to the primal optimum $f(2.5,1.5)=\tfrac12$. The gap is zero: **strong duality**.

Strong duality holds for convex problems with a strictly feasible point (Slater's condition), and for every feasible linear program with a finite optimum. It has practical uses:

- **Stopping rules.** A feasible $x$ and any dual point bracket the optimum. If they are within 0.1%, you may stop, with proof.
- **Bounds for hard problems.** Dropping awkward constraints into the Lagrangian gives the bounds that drive branch-and-bound and many [approximation algorithms](../advanced/approximation-algorithms/).
- **A better formulation.** The dual of a support vector machine involves the data only through inner products, which is what makes kernels possible. Most of its multipliers are zero; the exceptions are the support vectors.
- **Theorems.** Max-flow equals min-cut, and the minimax theorem for zero-sum games, are both strong duality for linear programs.

## Linear programming

When the objective and all constraints are linear, the feasible set is a polyhedron, and if there is an optimum at all (and the polyhedron has a corner) one is at a vertex.

**Worked example.** A workshop earns 30 per chair and 50 per table. A chair uses 1 unit of wood and 2 hours; a table uses 3 units and 2 hours. There are 18 units of wood and 16 hours, and at most 7 chairs can be sold.

<figure class="fig">
<svg viewBox="0 0 740 390" role="img" aria-label="Feasible polygon of a linear program with the simplex path and the central path">
  <path class="grid" d="M60 330L490 330"/>
  <path class="grid" d="M60 240.4L490 240.4"/>
  <path class="grid" d="M60 150.9L490 150.9"/>
  <path class="grid" d="M60 61.3L490 61.3"/>
  <path class="grid" d="M60 30L60 330"/>
  <path class="grid" d="M155.6 30L155.6 330"/>
  <path class="grid" d="M251.1 30L251.1 330"/>
  <path class="grid" d="M346.7 30L346.7 330"/>
  <path class="grid" d="M442.2 30L442.2 330"/>
  <text class="t2" x="53" y="334" text-anchor="end">0</text>
  <text class="t2" x="53" y="244.4" text-anchor="end">2</text>
  <text class="t2" x="53" y="154.9" text-anchor="end">4</text>
  <text class="t2" x="53" y="65.3" text-anchor="end">6</text>
  <text class="t2" x="60" y="347" text-anchor="middle">0</text>
  <text class="t2" x="155.6" y="347" text-anchor="middle">2</text>
  <text class="t2" x="251.1" y="347" text-anchor="middle">4</text>
  <text class="t2" x="346.7" y="347" text-anchor="middle">6</text>
  <text class="t2" x="442.2" y="347" text-anchor="middle">8</text>
  <path class="axis" d="M60 330L490 330"/>
  <path class="axis" d="M60 30L60 330"/>
  <text class="t2" x="275" y="366" text-anchor="middle">chairs x</text>
  <text class="t2" x="30" y="20">tables y</text>
  <path class="w1" d="M60 330L394.4 330L394.4 285.2L203.3 106.1L60 61.3Z"/>
  <path class="axis dash" d="M60 195.7L298.2 329.6"/>
  <path class="axis dash" d="M60 61.3L490 303.1"/>
  <path class="axis dash" d="M68.6 30.4L490 267.3"/>
  <text class="t2" x="406.4" y="202.4">profit 340</text>
  <text class="t2" x="267.8" y="297.8">150</text>
  <path class="s3" d="M150.5 244.4L155.5 234.2L160.2 222.7L164.8 209.4L167.4 200.5L172.5 179.2L178.7 146.9L180.8 138.4L183.1 131.4L185.6 125.8L188.2 121.5L190.7 118.2L195 113.7L203.3 106.1"/>
  <circle class="f3" cx="150.5" cy="244.4" r="4"/>
  <path class="s2" d="M60 330L60 66.3"/>
  <path class="f2" d="M60 61.3L63.3 68.6L56.7 68.6Z"/>
  <path class="s2" d="M60 61.3L198.6 104.6"/>
  <path class="f2" d="M203.3 106.1L195.4 107.1L197.3 100.8Z"/>
  <circle class="fa" cx="203.3" cy="106.1" r="6"/>
  <text class="th" x="212.9" y="97.2">(3, 5)</text>
  <text x="520" y="70">Orange: simplex path</text>
  <text x="520" y="90">Green: central path</text>
  <text x="520" y="140">wood: x + 3y ≤ 18</text>
  <text x="520" y="160">labour: 2x + 2y ≤ 16</text>
  <text x="520" y="180">demand: x ≤ 7</text>
  <text class="t2" x="520" y="220">Shadow prices: 10 per unit</text>
  <text class="t2" x="520" y="237">of wood, 10 per hour of</text>
  <text class="t2" x="520" y="254">labour, 0 for demand</text>
</svg>
<figcaption>The feasible set of the workshop problem. Profit is constant along each dashed line, and pushing the line outwards last touches the polygon at a vertex. The simplex method walks along edges, 0 to 300 to 340; an interior-point method follows the central path through the inside to the same vertex.</figcaption>
</figure>

```python
from scipy.optimize import linprog

# linprog minimises, so negate the profit. Bounds default to x >= 0.
r = linprog(c=[-30, -50], A_ub=[[1, 3], [2, 2], [1, 0]], b_ub=[18, 16, 7])
print(r.x, -r.fun)            # [3. 5.] 340.0
print(-r.ineqlin.marginals)   # shadow prices: [10. 10.  0.]
```

The dual asks for the cheapest prices $(y_1,y_2,y_3)\ge0$ on the three resources such that no product earns more than its ingredients are worth: $y_1+2y_2+y_3\ge30$ and $3y_1+2y_2\ge50$. The answer, $(10,10,0)$, values the resources at $18\cdot10+16\cdot10=340$, exactly the profit. That equality *proves* the plan is optimal; anyone can check it without rerunning the solver. An extra hour of labour is worth 10, and extra demand for chairs is worth nothing.

| Method | Idea | Behaviour |
|---|---|---|
| Simplex (Dantzig, 1947) | Walk from vertex to better vertex | Exponential in the worst case (Klee–Minty, 1972), fast in practice. Restarts cheaply after a small change |
| Interior point (Karmarkar, 1984, and successors) | Follow the central path, replacing constraints by $-\mu\sum\log(\text{slack})$ and shrinking $\mu$ | Polynomial. Typically tens of Newton steps, almost regardless of size |
| First-order primal–dual (PDLP and relatives) | Matrix-vector products only, no factorisation | For very large problems; suits GPUs; lower accuracy |

Linear programs are the simplest of a chain of convex problem classes, LP ⊂ QP ⊂ SOCP ⊂ SDP, each more expressive and more expensive. Modelling tools such as CVXPY translate a problem to the right class and tell you if it is not recognisably convex.

> **Integers change everything.** Requiring whole numbers makes the problem NP-hard, and rounding the LP answer can be infeasible or far from optimal. Solvers use branch-and-bound: solve the relaxation, split on a fractional variable, and discard branches whose bound is worse than the best solution found. The exceptions are pleasant: shortest paths, assignment and network flow have LP relaxations whose vertices are already integral.
{: .warning }

## Non-smooth problems and sparsity

Many useful objectives have the form $f(x)+r(x)$, with $f$ smooth and $r$ simple but not differentiable, such as $r=\alpha\lVert x\rVert_1$ in the lasso. **Proximal gradient** takes a gradient step on $f$ and then lets $r$ correct it:

$$x_{k+1} = \operatorname{prox}_{\eta r}\bigl(x_k-\eta\nabla f(x_k)\bigr),\qquad \operatorname{prox}_{\eta r}(v) = \arg\min_x\Bigl\{r(x)+\tfrac1{2\eta}\lVert x-v\rVert^2\Bigr\}.$$

For $r=\alpha\lVert x\rVert_1$ the prox is **soft thresholding**, which moves every coordinate towards zero by $\eta\alpha$ and stops there: with $\eta\alpha=0.5$, $(2,\,0.3,\,-1)$ becomes $(1.5,\,0,\,-0.5)$. That is how an $\ell_1$ penalty produces exact zeros, where an $\ell_2$ penalty only shrinks. If $r$ is the indicator of a convex set, the prox is projection onto it, so projected gradient descent is a special case. Rates are the same as for smooth problems, and the accelerated version is called FISTA.

## Stochastic methods

When $f(x)=\frac1n\sum_if_i(x)$ is an average over $n$ data points, one exact gradient costs a pass through all of them. **Stochastic gradient descent** uses a random sample instead:

$$x_{k+1} = x_k-\eta_k\,g_k,\qquad \mathbb E[g_k] = \nabla f(x_k).$$

Each step is $n$ times cheaper and right on average. The price is noise that does not vanish at the solution, so a constant step ends up bouncing around the minimum in a cloud whose size is proportional to $\eta$.

<figure class="fig">
<svg viewBox="0 0 760 350" role="img" aria-label="Stochastic gradient descent with constant step, decaying step and averaging">
  <path class="grid" d="M60 62.1L580 62.1"/>
  <path class="grid" d="M60 99.4L580 99.4"/>
  <path class="grid" d="M60 136.7L580 136.7"/>
  <path class="grid" d="M60 174.1L580 174.1"/>
  <path class="grid" d="M60 211.4L580 211.4"/>
  <path class="grid" d="M60 248.7L580 248.7"/>
  <path class="grid" d="M60 286L580 286"/>
  <path class="grid" d="M60 36L60 286"/>
  <path class="grid" d="M176.1 36L176.1 286"/>
  <path class="grid" d="M292.3 36L292.3 286"/>
  <path class="grid" d="M408.4 36L408.4 286"/>
  <path class="grid" d="M524.6 36L524.6 286"/>
  <text class="t2" x="53" y="66.1" text-anchor="end">10<tspan dy="-5">1</tspan></text>
  <text class="t2" x="53" y="103.4" text-anchor="end">1</text>
  <text class="t2" x="53" y="140.7" text-anchor="end">10<tspan dy="-5">−1</tspan></text>
  <text class="t2" x="53" y="178.1" text-anchor="end">10<tspan dy="-5">−2</tspan></text>
  <text class="t2" x="53" y="215.4" text-anchor="end">10<tspan dy="-5">−3</tspan></text>
  <text class="t2" x="53" y="252.7" text-anchor="end">10<tspan dy="-5">−4</tspan></text>
  <text class="t2" x="53" y="290" text-anchor="end">10<tspan dy="-5">−5</tspan></text>
  <text class="t2" x="60" y="303" text-anchor="middle">1</text>
  <text class="t2" x="176.1" y="303" text-anchor="middle">10<tspan dy="-5">1</tspan></text>
  <text class="t2" x="292.3" y="303" text-anchor="middle">10<tspan dy="-5">2</tspan></text>
  <text class="t2" x="408.4" y="303" text-anchor="middle">10<tspan dy="-5">3</tspan></text>
  <text class="t2" x="524.6" y="303" text-anchor="middle">10<tspan dy="-5">4</tspan></text>
  <path class="axis" d="M60 286L580 286"/>
  <path class="axis" d="M60 36L60 286"/>
  <text class="t2" x="320" y="322" text-anchor="middle">iteration</text>
  <text class="t2" x="30" y="26">expected gap</text>
  <path class="s1" d="M60 62.3L95 73.1L115.4 81.9L129.9 89L158.2 103.7L176.1 112.7L193.1 120.4L199.9 122.5L205.8 124.8L220.3 127.9L224.3 128.2L231.6 129.2L234.8 129L239.3 129.7L249.7 129.9L254.2 130.1L257.3 130.6L261.2 130.5L269 131.1L272.8 130.9L276.4 130.3L280.4 130.4L284.1 130.9L291.8 130.6L295.2 131L299.3 130.5L306.7 130.5L314.1 131L321.7 130.9L325.5 131.4L329.2 131.2L333 130.3L336.7 131.1L340.5 130.9L344.2 131.6L348 130.7L351.7 130.8L355.5 130.5L363 131L366.7 130.5L370.5 131L374.2 130.3L381.7 130.9L385.5 131.5L389.2 130.4L404.1 130.7L407.9 129.9L411.6 130.5L415.4 130.1L419.1 130.9L422.9 130.3L426.6 130.3L430.3 130.9L434.1 130.5L441.6 130.4L445.3 130.7L449.1 130.4L452.8 131L456.5 130.2L464 130.5L467.8 131.1L471.5 130.6L475.2 131.3L479 131.3L482.7 129.8L486.5 130.7L493.9 130.4L497.7 130.8L501.4 130.2L505.2 130.8L508.9 130.4L512.7 131L516.4 130.6L523.9 130.6L527.6 131.1L531.4 130.4L535.1 131.3L538.8 130.7L546.3 130.4L553.8 130.7L557.6 131.1L561.3 130.7L568.8 131L572.5 131L576.3 130.6L580 130.9"/>
  <text x="590" y="134.9">constant 0.5</text>
  <path class="s2" d="M60 50.5L95 51.6L115.4 52.7L129.9 53.8L150.4 56L164.9 58.1L181 61.2L196.6 65.2L211.1 69.9L224.3 75.3L234.8 80.2L246.1 86.2L257.3 92.8L272.8 102.7L291.8 115.9L310.3 129.7L344.2 156.2L359.2 163.8L363 165.5L370.5 168L377.9 168.7L385.5 169.9L392.9 170.3L396.7 169.6L400.4 170.6L407.9 170L411.6 171.3L415.4 170.6L419.1 170.3L434.1 170.2L437.8 170.8L441.6 170L445.3 169.8L449.1 170.8L452.8 169.7L456.5 170.2L460.3 170L464 170.5L467.8 169.3L471.5 170.2L479 169.9L482.7 170.6L486.5 170.1L490.2 170.6L493.9 169.7L497.7 170.7L501.4 170.9L516.4 170L523.9 170.4L527.6 169.8L535.1 170.8L542.6 169.9L546.3 170.6L550.1 170.1L553.8 170.5L557.6 170.4L561.3 169.2L568.8 170.2L572.5 169.7L580 171.1"/>
  <text x="590" y="175.1">constant 0.05</text>
  <path class="s3" d="M60 61.6L95 71.4L115.4 79.4L129.9 85.9L189.4 114.1L205.8 121.5L215.9 125.4L242.1 136.4L249.7 139L261.2 143.5L269 146L272.8 147.8L280.4 150.3L284.1 152L310.3 160.7L317.9 163.7L321.7 164.6L336.7 169.9L359.2 177.3L366.7 180.3L370.5 180.9L374.2 182.4L377.9 183.4L389.2 187.5L400.4 190.9L404.1 192.4L407.9 192.9L411.6 194.5L415.4 195.5L419.1 197L422.9 197.9L430.3 201.2L434.1 202.4L437.8 203.2L445.3 205.2L452.8 207.8L460.3 209.9L464 211.8L467.8 212.9L471.5 213.6L475.2 214.8L479 216.8L486.5 218.8L493.9 221.3L497.7 222.2L505.2 225.2L516.4 228.4L520.1 229.9L523.9 230.7L531.4 233.7L535.1 234.6L550.1 239.9L553.8 241L565 244.8L572.5 246.7L576.3 248.5L580 249.3"/>
  <text x="590" y="246.3">decaying</text>
  <path class="s4" d="M60 62.3L95 69.4L115.4 75.4L129.9 80.6L150.4 89.3L170.8 99.3L185.3 107.1L246.1 143L265.7 154L272.8 157.6L284.1 162.4L288.1 163.9L295.2 165.7L306.7 169.6L314.1 171.6L325.5 175.5L336.7 178.5L355.5 184.4L363 186.3L370.5 189.4L377.9 191.7L381.7 193.3L389.2 195.5L392.9 197.1L396.7 197.7L411.6 202.1L419.1 205.3L426.6 207.3L434.1 210L441.6 213.3L449.1 215.6L456.5 217.1L460.3 218.8L471.5 222.6L482.7 225.1L486.5 226.6L493.9 228.7L497.7 230.2L508.9 233.1L516.4 236.1L523.9 238.6L531.4 241.6L542.6 244.7L550.1 247.3L553.8 248.1L561.3 250.6L565 251.4L580 257"/>
  <text x="590" y="269">0.5, averaged</text>
</svg>
<figcaption>SGD on a 20-dimensional quadratic (<i>μ</i> = 0.1, <i>L</i> = 1) with unit-variance gradient noise, averaged over 200 runs. A constant step falls fast and then stalls at a floor proportional to the step. A step decaying as 1/(<i>μt</i>) keeps improving at the 1/<i>t</i> rate. Averaging the iterates of the large constant step, with later ones weighted more, removes most of its noise.</figcaption>
</figure>

- **Decay the step**, or average the iterates (Polyak–Ruppert averaging). For strongly convex problems either gives an error of order $1/k$. For convex problems the rate is $1/\sqrt k$, and no algorithm that sees only noisy gradients improves the dependence on $k$ in general.
- **Batch size** $b$ divides the variance by $b$ but multiplies the cost by $b$. It pays as long as the hardware computes the batch in parallel, and until noise is no longer the limit.
- **Momentum does not remove noise.** It helps with conditioning. In the noise-limited regime, momentum with parameter $\beta$ acts much like a step size $\eta/(1-\beta)$.
- **Variance reduction** (SVRG, SAGA) uses the finite-sum structure to restore linear convergence, with roughly $(n+\kappa)\log(1/\varepsilon)$ gradient evaluations in place of $n\kappa\log(1/\varepsilon)$. This is excellent for logistic regression and has not displaced plain methods in deep learning.

At first sight SGD is a crude approximation. In machine learning it is often the sensible choice, because there is no point in minimising the training error far below the statistical error from having finite data.

### Adam

Adam divides each coordinate's averaged gradient by a running estimate of that gradient's size:

$$m\leftarrow\beta_1m+(1-\beta_1)g,\quad v\leftarrow\beta_2v+(1-\beta_2)g^2,\quad x\leftarrow x-\eta\,\frac{\hat m}{\sqrt{\hat v}+\epsilon},$$

where the hats denote division by $1-\beta_1^t$ and $1-\beta_2^t$ to correct for starting at zero. On the first step every coordinate moves by almost exactly $\eta$, whatever the size of the gradient. So $\eta$ is a distance per step, and rescaling the loss changes nothing. This makes Adam tolerant of badly scaled layers. It also means that with noisy gradients the steps do not shrink near a minimum by themselves, so $\eta$ has to be decreased. [Mathematics of AI](../advanced/ai-mathematics/) covers AdamW, Muon and the theory for neural networks.

## When the problem is not convex

Without convexity no efficient method can promise the global minimum in general. What to do depends on where the difficulty lies.

- **Saddle points** outnumber minima in high dimensions, since a minimum needs every curvature to be positive. They are less of a trap than they look: from almost every starting point gradient descent escapes a saddle that has a direction of negative curvature, though it can take a long time to leave. Noise speeds it up.
- **Hidden convexity.** Look for a change of variables. Maximising a product becomes convex after taking logs (geometric programming), and the best low-rank approximation of a matrix is non-convex but solved exactly by the [singular value decomposition](linear-algebra.html).
- **Several basins.** Run a local method from many starting points and keep the best. With 20 or fewer variables and no gradients, CMA-ES or differential evolution are reasonable; if each evaluation takes hours, use Bayesian optimisation.
- **Discrete choices.** Use an integer-programming solver, and read the gap it reports.

## Choosing a method

| Problem | Start with |
|---|---|
| Linear, or linear with integers | An LP/MIP solver (HiGHS is open source, and is what SciPy uses) |
| Convex, small or medium, with constraints | CVXPY and an interior-point solver |
| Smooth, no constraints or only bounds | L-BFGS or L-BFGS-B |
| Nonlinear least squares | Levenberg–Marquardt or a trust-region version |
| Smooth with nonlinear constraints | SQP or an interior-point NLP solver such as Ipopt |
| Smooth plus $\ell_1$ or a simple set | Proximal gradient with acceleration, or coordinate descent |
| Average over a large data set | Minibatch SGD with momentum, or AdamW |
| Expensive black box | Bayesian optimisation |

Whatever the method, check the gradient against finite differences before blaming the optimiser, scale the variables to similar sizes, and look at the KKT residual or duality gap instead of trusting that the iteration has "stopped changing".

## See also

- [Linear Algebra](linear-algebra.html): eigenvalues, conditioning and least squares.
- [Mathematics of AI](../advanced/ai-mathematics/): why non-convex training works, implicit bias, and modern optimisers.
- [Differential Equations](differential-equations.html): gradient flow, stability and stiffness, which is the same obstacle as a large condition number.
- [Approximation Algorithms](../advanced/approximation-algorithms/): using relaxations and duality on NP-hard problems.
- [Lagrangian & Hamiltonian Mechanics](../physics/classical-mechanics/lagrangian-hamiltonian.html): optimisation over paths instead of points.
