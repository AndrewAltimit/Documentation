---
layout: docs
title: "Advanced AI Mathematics"
description: "When learning from finite data generalizes, why gradient descent trains non-convex networks, and which phenomena of deep learning theory can and cannot yet explain."
permalink: /docs/advanced/ai-mathematics/
---

Fit a model with as many parameters as you have data points and it will usually be useless. Fit one with a hundred times more, and it may work very well. Classical learning theory explains the first fact and appeared to forbid the second. This page develops the classical theory (PAC learning, VC dimension, Rademacher complexity), the optimization theory of over-parameterized networks, the kernel and mean-field limits, and the results that reconcile the two halves: implicit bias, double descent and benign overfitting. The last part covers what is still open.

The treatment is graduate level and assumes probability, linear algebra, real analysis, and some functional analysis for the kernel sections. For the applied version start with [ML Foundations](../../technology/ai/ml-foundations.html) or [Deep Learning Theory](../../technology/ai/deep-learning-theory.html).

The classical results form a chain from concentration of measure to generalization bounds. The modern ones mostly explain why that chain's *pessimistic* capacity measures (parameter count, or the VC dimension of the whole network) are the wrong ones for over-parameterized models.

```mermaid
flowchart TD
    CI["Concentration inequalities<br/>Hoeffding, McDiarmid"] --> UC["Uniform convergence<br/>over a hypothesis class"]
    VC["VC dimension"] --> GF["Growth function<br/>(Sauer's lemma)"] --> UC
    RC["Rademacher complexity"] --> UC
    UC --> GB["Generalization bounds<br/>risk &le; empirical risk + complexity"]
    GB --> SRM["Structural risk minimization"]
    GB -. "vacuous for large nets" .-> MOD["Modern theory<br/>norm / margin bounds, PAC-Bayes,<br/>implicit bias, NTK, benign overfitting"]
```

## Notation

| Symbol | Meaning |
|---|---|
| $\mathcal{D}$ | Unknown data distribution over $\mathcal{X} \times \mathcal{Y}$ |
| $S = ((x_1,y_1),\dots,(x_m,y_m)) \sim \mathcal{D}^m$ | Training sample of size $m$ |
| $\mathcal{H}$ | Hypothesis class; $\mathcal{F}$ a class of real-valued functions |
| $\mathcal{L}_{\mathcal{D}}(h) = \mathbb{E}_{(x,y)\sim\mathcal{D}}\,\ell(h(x),y)$ | True (population) risk |
| $\hat{\mathcal{L}}_S(h) = \frac1m\sum_i \ell(h(x_i),y_i)$ | Empirical risk |
| $\epsilon,\ \delta$ | Accuracy and failure probability |
| $d = \mathrm{VC}(\mathcal{H})$ | VC dimension |

Unless stated otherwise, losses are bounded in $[0,1]$ (the 0-1 loss for classification).

## Computational Learning Theory

### PAC learning

"Probably Approximately Correct" learning (Valiant, 1984) makes the goal *learn a good rule from enough examples, most of the time* precise: "approximately correct" is an error tolerance $\epsilon$, "probably" a confidence $1-\delta$, and the guarantee must hold for **every** data distribution.

> **Definition (PAC and agnostic PAC learnability).** $\mathcal{H}$ is **agnostic PAC-learnable** if there is a function $m_{\mathcal{H}}(\epsilon,\delta)$ and an algorithm $A$ such that for every $\epsilon,\delta \in (0,1)$ and every distribution $\mathcal{D}$, given $m \geq m_{\mathcal{H}}(\epsilon,\delta)$ i.i.d. samples,
>
> $$\Pr_{S \sim \mathcal{D}^m}\left[\mathcal{L}_{\mathcal{D}}(A(S)) \leq \min_{h \in \mathcal{H}} \mathcal{L}_{\mathcal{D}}(h) + \epsilon\right] \geq 1 - \delta.$$
>
> The **realizable** case adds the assumption that some $h^{\star} \in \mathcal{H}$ has zero risk. Valiant's original definition also requires $A$ to run in time polynomial in $1/\epsilon$, $1/\delta$, and the instance size; the purely statistical version above drops that requirement.
{: .key }

The distinction matters: statistically learnable classes can still be computationally hard to learn. For example, properly learning 3-term DNF is NP-hard, and under standard cryptographic assumptions small-depth circuits and intersections of halfspaces are not efficiently PAC-learnable at all.

### VC dimension

> **Definition (shattering, VC dimension).** A set $C = \{x_1,\dots,x_k\} \subseteq \mathcal{X}$ is **shattered** by $\mathcal{H}$ if $\mathcal{H}$ realizes all $2^k$ labelings of $C$. The **VC dimension** is the size of the largest shattered set:
>
> $$\mathrm{VC}(\mathcal{H}) = \max\{\, \lvert C\rvert : C \subseteq \mathcal{X},\ \lvert \mathcal{H}_C\rvert = 2^{\lvert C\rvert} \,\}, \qquad \mathcal{H}_C = \{ h|_C : h \in \mathcal{H}\}.$$
{: .key }

| Class | VC dimension |
|---|---|
| Thresholds $x \mapsto \mathbb{1}[x \geq t]$ on $\mathbb{R}$ | 1 |
| Intervals $[a,b]$ on $\mathbb{R}$ | 2 |
| Axis-aligned rectangles in $\mathbb{R}^2$ | 4 |
| Halfspaces (affine) in $\mathbb{R}^n$ | $n+1$ |
| $\{x \mapsto \mathrm{sign}(\sin(\omega x))\}$ | $\infty$ (one parameter, infinite capacity) |
| ReLU networks with $W$ weights and $L$ layers | $O(WL\log W)$, nearly tight (Bartlett, Harvey, Liaw & Mehrabian, 2019) |

**Example (thresholds).** One point can be labeled either way, so $\mathrm{VC} \geq 1$. For two points $x_1 < x_2$ the labeling $(1,0)$ is impossible: any threshold that accepts $x_1$ accepts $x_2$. So $\mathrm{VC} = 1$. The last two rows make the key point: capacity is not the parameter count.

<figure class="fig">
<svg viewBox="0 0 720 280" role="img" aria-label="Eight panels show every labeling of three points separated by a line; a ninth shows the XOR labeling of four points, which no line separates">
  <rect class="box" x="22" y="36" width="80" height="84" rx="5"/>
  <circle class="box" cx="62" cy="54" r="7"/>
  <circle class="box" cx="36" cy="96" r="7"/>
  <circle class="box" cx="88" cy="96" r="7"/>
  <rect class="box" x="108" y="36" width="80" height="84" rx="5"/>
  <path class="sa" d="M134.908 112.722L175.891 53.524"/>
  <circle class="box" cx="148" cy="54" r="7"/>
  <circle class="box" cx="122" cy="96" r="7"/>
  <circle class="f1" cx="174" cy="96" r="7"/>
  <rect class="box" x="194" y="36" width="80" height="84" rx="5"/>
  <path class="sa" d="M206.109 53.524L247.092 112.722"/>
  <circle class="box" cx="234" cy="54" r="7"/>
  <circle class="f1" cx="208" cy="96" r="7"/>
  <circle class="box" cx="260" cy="96" r="7"/>
  <rect class="box" x="280" y="36" width="80" height="84" rx="5"/>
  <path class="sa" d="M356 69L284 69"/>
  <circle class="box" cx="320" cy="54" r="7"/>
  <circle class="f1" cx="294" cy="96" r="7"/>
  <circle class="f1" cx="346" cy="96" r="7"/>
  <rect class="box" x="22" y="140" width="80" height="84" rx="5"/>
  <path class="sa" d="M98 173L26 173"/>
  <circle class="f1" cx="62" cy="158" r="7"/>
  <circle class="box" cx="36" cy="200" r="7"/>
  <circle class="box" cx="88" cy="200" r="7"/>
  <rect class="box" x="108" y="140" width="80" height="84" rx="5"/>
  <path class="sa" d="M120.109 157.524L161.092 216.722"/>
  <circle class="f1" cx="148" cy="158" r="7"/>
  <circle class="box" cx="122" cy="200" r="7"/>
  <circle class="f1" cx="174" cy="200" r="7"/>
  <rect class="box" x="194" y="140" width="80" height="84" rx="5"/>
  <path class="sa" d="M220.908 216.722L261.891 157.524"/>
  <circle class="f1" cx="234" cy="158" r="7"/>
  <circle class="f1" cx="208" cy="200" r="7"/>
  <circle class="box" cx="260" cy="200" r="7"/>
  <rect class="box" x="280" y="140" width="80" height="84" rx="5"/>
  <circle class="f1" cx="320" cy="158" r="7"/>
  <circle class="f1" cx="294" cy="200" r="7"/>
  <circle class="f1" cx="346" cy="200" r="7"/>
  <text x="190" y="24" class="th" text-anchor="middle">three points: all 8 labelings are cut by a line</text>
  <text x="555" y="24" class="th" text-anchor="middle">four points: XOR is not</text>
  <rect class="box" x="465" y="50" width="180" height="180" rx="5"/>
  <path class="edge dash" d="M505 90L605 190M605 90L505 190"/>
  <circle class="f1" cx="505" cy="90" r="10"/>
  <circle class="f1" cx="605" cy="190" r="10"/>
  <circle class="box" cx="605" cy="90" r="10"/>
  <circle class="box" cx="505" cy="190" r="10"/>
  <text x="555" y="250" class="t2" text-anchor="middle">the diagonals cross, so any half-plane holding</text>
  <text x="555" y="267" class="t2" text-anchor="middle">both filled points holds the crossing point too</text>
</svg>
<figcaption>Halfspaces in the plane shatter three points in general position but no set of four, so their VC dimension is 3. (If one of the four lies inside the triangle of the others, labeling it against the other three fails instead.)</figcaption>
</figure>

**Sauer–Shelah lemma.** The *growth function* $\Pi_{\mathcal{H}}(m) = \max_{\lvert C\rvert = m} \lvert \mathcal{H}_C\rvert$ is either $2^m$ for all $m$ or, if $\mathrm{VC}(\mathcal{H}) = d < \infty$, bounded polynomially:

$$\Pi_{\mathcal{H}}(m) \leq \sum_{i=0}^{d}\binom{m}{i} \leq \left(\frac{em}{d}\right)^{d} \quad (m \geq d).$$

This polynomial-versus-exponential dichotomy is what makes finite VC dimension sufficient for uniform convergence.

### The fundamental theorem of statistical learning

> **Theorem (Fundamental theorem, binary classification with 0-1 loss).** The following are equivalent: (1) $\mathcal{H}$ has the uniform convergence property; (2) empirical risk minimization is an agnostic PAC learner for $\mathcal{H}$; (3) $\mathcal{H}$ is agnostic PAC-learnable; (4) $\mathcal{H}$ is PAC-learnable; (5) $\mathrm{VC}(\mathcal{H}) < \infty$. When $\mathrm{VC}(\mathcal{H}) = d$ the optimal sample complexities are
>
> $$m_{\text{realizable}}(\epsilon,\delta) = \Theta\!\left(\frac{d + \log(1/\delta)}{\epsilon}\right), \qquad m_{\text{agnostic}}(\epsilon,\delta) = \Theta\!\left(\frac{d + \log(1/\delta)}{\epsilon^{2}}\right).$$
{: .key }

The realizable rate is $1/\epsilon$ and the agnostic rate is $1/\epsilon^2$: with label noise, halving the excess error costs four times the data. ERM attains the agnostic rate and attains the realizable rate up to a $\log(1/\epsilon)$ factor; Hanneke (2016) gave an algorithm that removes that factor. The simplest optimal algorithm turned out to be very simple: split the sample in three, run ERM on each part, and take a majority vote. It was conjectured to be optimal in 2024 (Aden-Ali, Høgsgaard, Larsen, Zhivotovskiy), and a short proof appeared as a preprint in June 2026 (Rawal and Zhivotovskiy). The lower bounds come from no-free-lunch constructions on a shattered set; the upper bounds from symmetrization, Sauer's lemma, and a union bound over the (polynomially many) behaviours on a double sample.

The equivalence is specific to binary classification. For multiclass classification with unbounded label sets, finite Natarajan dimension is not sufficient; the right quantity is the **DS dimension** (Brukhim, Carmon, Dinur, Moran, Yehudayoff, 2022), and ERM can fail even for learnable classes.

### Rademacher complexity

VC dimension is distribution-free and purely combinatorial. Rademacher complexity measures how well a class can correlate with random noise *on the actual data*, and extends to real-valued losses.

$$\hat{\mathcal{R}}_S(\mathcal{F}) = \mathbb{E}_{\sigma}\left[\sup_{f \in \mathcal{F}} \frac{1}{m}\sum_{i=1}^{m} \sigma_i f(z_i)\right], \qquad \mathcal{R}_m(\mathcal{F}) = \mathbb{E}_{S\sim\mathcal{D}^m}\,\hat{\mathcal{R}}_S(\mathcal{F}),$$

where the $\sigma_i$ are i.i.d. uniform on $\{-1,+1\}$.

> **Theorem (Rademacher generalization bound).** Let $\mathcal{F}$ be a class of functions $\mathcal{Z} \to [0,1]$ (typically a loss composed with hypotheses). For any $\delta > 0$, with probability at least $1-\delta$ over $S \sim \mathcal{D}^m$, simultaneously for all $f \in \mathcal{F}$,
>
> $$\mathbb{E}[f(z)] \leq \frac{1}{m}\sum_{i=1}^{m} f(z_i) + 2\mathcal{R}_m(\mathcal{F}) + \sqrt{\frac{\log(1/\delta)}{2m}}.$$
>
> The same holds with $2\hat{\mathcal{R}}_S(\mathcal{F})$ in place of $2\mathcal{R}_m(\mathcal{F})$ if the last term is replaced by $3\sqrt{\log(2/\delta)/(2m)}$.
{: .key }

The proof is two steps: McDiarmid's inequality concentrates the supremum of the generalization gap around its mean, and symmetrization bounds that mean by $2\mathcal{R}_m$. For linear predictors $\{x \mapsto \langle w,x\rangle : \lVert w\rVert_2 \leq B\}$ on data with $\lVert x\rVert_2 \leq R$, $\hat{\mathcal{R}}_S \leq BR/\sqrt{m}$, independent of the ambient dimension. Combined with the Lipschitz contraction lemma this yields **margin bounds**, the classical explanation of why large-margin classifiers (SVMs, boosting) generalize.

## Statistical Learning Theory

### Empirical risk minimization and uniform convergence

ERM returns $\hat h = \arg\min_{h\in\mathcal{H}} \hat{\mathcal{L}}_S(h)$. If $\hat{\mathcal{L}}_S$ is uniformly close to $\mathcal{L}_{\mathcal{D}}$ over all of $\mathcal{H}$, ERM is near-optimal, because

$$\mathcal{L}_{\mathcal{D}}(\hat h) - \min_{h\in\mathcal{H}}\mathcal{L}_{\mathcal{D}}(h) \leq 2\sup_{h\in\mathcal{H}}\left\lvert \mathcal{L}_{\mathcal{D}}(h) - \hat{\mathcal{L}}_S(h)\right\rvert.$$

For a class with VC dimension $d$ and 0-1 loss, bounding the Rademacher complexity through Sauer's lemma gives, with probability at least $1-\delta$, for all $h \in \mathcal{H}$ (Mohri, Rostamizadeh & Talwalkar, Cor. 3.19):

$$\mathcal{L}_{\mathcal{D}}(h) \leq \hat{\mathcal{L}}_S(h) + \sqrt{\frac{2d\log(em/d)}{m}} + \sqrt{\frac{\log(1/\delta)}{2m}}.$$

**Worked example.** The complexity term depends only on the ratio $m/d$. At $m = 10d$ it is $0.81$; at $m = 100d$, $0.33$; reaching $0.1$ takes $m \approx 1700d$. Below $m \approx 5.4d$ it exceeds 1, so the bound says less than "the error rate is at most 100%". A linear classifier on 49 features ($d = 50$) with 85,000 examples is therefore certified to within 10 points. A network whose VC dimension is larger than its training set is not certified at all.

### Structural risk minimization

When $\mathcal{H}$ is too rich, stratify it as $\mathcal{H}_1 \subset \mathcal{H}_2 \subset \cdots$ with increasing complexity and choose the level by minimizing a bound rather than the empirical risk alone. Assigning confidence $\delta_k = \delta\, w_k$ with $\sum_k w_k \leq 1$ to level $k$ and taking a union bound gives, simultaneously for all $k$ and $h \in \mathcal{H}_k$,

$$\mathcal{L}_{\mathcal{D}}(h) \leq \hat{\mathcal{L}}_S(h) + \varepsilon_k\!\left(m, \delta w_k\right),$$

where $\varepsilon_k$ is the uniform-convergence bound for $\mathcal{H}_k$. SRM returns the $h$ minimizing the right-hand side. Regularized ERM, $\min_h \hat{\mathcal{L}}_S(h) + \lambda\,\Omega(h)$, is the practical surrogate, with the penalty $\Omega$ (a norm, a description length) standing in for the complexity index.

### Why parameter counting fails for deep networks

The VC dimension of a network scales with its number of weights, which for modern networks exceeds $m$ by orders of magnitude, so VC bounds are vacuous. Zhang et al. (2017) made this concrete: standard architectures fit CIFAR-10 with *random labels* to zero training error, so any bound depending only on the architecture must also allow memorization. Two lines of response:

- **Norm- and margin-based bounds** replace parameter count with data-dependent scale, e.g. spectrally normalized margin bounds (Bartlett, Foster & Telgarsky, 2017), whose complexity term is the product of layer spectral norms times a sum of (2,1)-norm ratios, divided by the margin. They correlate with generalization qualitatively but are still numerically loose.
- **Algorithm-dependent bounds** (PAC-Bayes, stability, compression) bound the particular solution SGD finds rather than the worst hypothesis in the class. These have produced the first *non-vacuous* bounds for real networks; see [PAC-Bayes](#pac-bayes-bounds).

## Optimization Theory for Deep Learning

Training minimizes $F(\theta) = \hat{\mathcal{L}}_S(\theta)$ over millions to trillions of parameters. Classical convex theory gives rates; the deep-learning questions are why non-convexity is benign in practice and which minimizer is reached.

### Classical rates

Assume $F$ is $L$-smooth ($\nabla F$ is $L$-Lipschitz). Stochastic gradients are unbiased with variance at most $\sigma^2$.

| Setting | Method | Rate on $F(\theta_T) - F^{\star}$ (or $\lVert\nabla F\rVert^2$) |
|---|---|---|
| Convex | GD, step $1/L$ | $O(L\lVert\theta_0-\theta^{\star}\rVert^2/T)$ |
| Convex | Nesterov acceleration | $O(L\lVert\theta_0-\theta^{\star}\rVert^2/T^2)$, optimal for first-order methods |
| Convex | GD with the "silver" step schedule (Altschuler & Parrilo, 2023) | $O(T^{-1.27})$: occasional steps far beyond $2/L$ beat any constant step, without momentum |
| $\mu$-strongly convex | GD, step $1/L$ | $(1-\mu/L)^T\,(F(\theta_0)-F^{\star})$ |
| Convex, stochastic | SGD, step $\propto 1/\sqrt{T}$ | $O(1/\sqrt{T})$ for the averaged iterate |
| Non-convex, stochastic | SGD | $\min_{t\le T}\mathbb{E}\lVert\nabla F(\theta_t)\rVert^2 = O(1/\sqrt{T})$ |
| Polyak–Łojasiewicz (PL) | GD, step $1/L$ | linear, $(1-\mu/L)^T$, without convexity |

For SGD with constant step $\eta \leq 1/L$ on a $\mu$-strongly convex objective (Bottou, Curtis & Nocedal, 2018):

$$\mathbb{E}[F(\theta_T) - F^{\star}] \leq (1-\eta\mu)^{T}\,\bigl(F(\theta_0) - F^{\star}\bigr) + \frac{\eta L\sigma^{2}}{2\mu}.$$

The first term decays geometrically; the second is a noise floor proportional to the step size. This is the reason for learning-rate decay: a large $\eta$ makes the first term vanish quickly, and shrinking it later lowers the floor.

### Non-convexity and over-parameterization

The **Polyak–Łojasiewicz condition** $\tfrac12\lVert\nabla F(\theta)\rVert^2 \geq \mu\,(F(\theta)-F^{\star})$ rules out spurious stationary points without requiring convexity. Liu, Zhu & Belkin (2022) showed that sufficiently wide networks satisfy a PL-type condition on a ball around initialization, which explains linear convergence of GD to zero training loss. In the infinite-width NTK regime (below) the dynamics become exactly linear and global convergence follows from positive-definiteness of the kernel (Du et al., 2019; Allen-Zhu, Li & Song, 2019).

### Implicit bias

With more parameters than constraints there are many global minimizers; the algorithm picks one. Two results are exact:

- **Least squares.** GD or SGD on $\lVert X\theta - y\rVert^2$ with $X$ of full row rank, initialized at $\theta_0$, converges to the interpolant closest to $\theta_0$: $\theta_\infty = \arg\min\{\lVert\theta-\theta_0\rVert_2 : X\theta = y\}$.
- **Separable classification.** GD on logistic (or exponential) loss for linearly separable data diverges in norm but converges **in direction** to the hard-margin SVM solution, at a rate $O(1/\log t)$ (Soudry et al., 2018). For homogeneous networks the limit direction is a KKT point of a margin-maximization problem (Lyu & Li, 2020).

Beyond these cases implicit bias is architecture- and algorithm-specific (e.g. GD on deep linear networks or matrix factorization favours low rank), and characterizing it for practical networks is open.

### Edge of stability

On a quadratic with curvature $\lambda$, a GD step multiplies the error by $1 - \eta\lambda$, which oscillates and grows once $\lambda > 2/\eta$. Classical theory therefore requires $\eta < 2/\lambda_{\max}(\nabla^2 F)$. Cohen et al. (2021) observed that full-batch GD on neural networks instead drives the sharpness $\lambda_{\max}$ *up* until it reaches $2/\eta$ and then hovers there while the loss keeps decreasing non-monotonically. This is the "edge of stability".

<figure class="fig">
<svg viewBox="0 0 720 440" role="img" aria-label="Sharpness and training loss during full-batch gradient descent at three step sizes. Sharpness rises and then sits at 2/eta while the loss keeps falling unevenly.">
  <path class="grid" d="M60 200L590 200"/>
  <text x="52" y="204" class="t2" text-anchor="end">0</text>
  <path class="grid" d="M60 163.111L590 163.111"/>
  <text x="52" y="167.111" class="t2" text-anchor="end">10</text>
  <path class="grid" d="M60 126.222L590 126.222"/>
  <text x="52" y="130.222" class="t2" text-anchor="end">20</text>
  <path class="grid" d="M60 89.3333L590 89.3333"/>
  <text x="52" y="93.3333" class="t2" text-anchor="end">30</text>
  <path class="grid" d="M60 52.4444L590 52.4444"/>
  <text x="52" y="56.4444" class="t2" text-anchor="end">40</text>
  <path class="axis" d="M60 200L60 205"/>
  <path class="axis" d="M148.333 200L148.333 205"/>
  <path class="axis" d="M236.667 200L236.667 205"/>
  <path class="axis" d="M325 200L325 205"/>
  <path class="axis" d="M413.333 200L413.333 205"/>
  <path class="axis" d="M501.667 200L501.667 205"/>
  <path class="axis" d="M590 200L590 205"/>
  <path class="axis" d="M60 34V200H590"/>
  <text x="20" y="22" class="t2">largest Hessian eigenvalue (sharpness)</text>
  <path class="s1" d="M60.0 155.5L67.1 154.5L74.1 149.4L81.2 141.9L88.3 133.7L95.3 126.7L102.4 121.5L109.5 118.0L116.5 115.8L123.6 114.4L130.7 113.4L137.7 112.8L144.8 112.3L151.9 111.8L158.9 111.5L166.0 111.3L173.1 111.0L180.1 110.9L187.2 110.7L194.3 110.6L201.3 110.6L208.4 110.5L215.5 110.5L222.5 110.4L229.6 110.4L236.7 110.4L243.7 110.4L250.8 110.4L257.9 110.4L264.9 110.4L272.0 110.4L279.1 110.3L286.1 110.3L293.2 110.3L300.3 110.3L307.3 110.3L314.4 110.2L321.5 110.2L328.5 110.1L335.6 110.1L342.7 110.0L349.7 110.0L356.8 109.9L363.9 109.8L370.9 109.7L378.0 109.6L385.1 109.5L392.1 109.4L399.2 109.3L406.3 109.2L413.3 109.1L420.4 109.0L427.5 108.8L434.5 108.7L441.6 108.6L448.7 108.4L455.7 108.3L462.8 108.1L469.9 108.0L476.9 107.8L484.0 107.7L491.1 107.5L498.1 107.3L505.2 107.2L512.3 107.0L519.3 106.9L526.4 106.7L533.5 106.5L540.5 106.4L547.6 106.2L554.7 106.1L561.7 105.9L568.8 105.8L575.9 105.6L582.9 105.5L590.0 105.3"/>
  <path class="edge dash" d="M60 52.4444L590 52.4444"/>
  <text x="598" y="56.4444" class="t2">2/η = 40</text>
  <path class="s2" d="M60.0 155.5L67.1 149.6L74.1 133.9L81.2 121.6L88.3 115.9L95.3 113.6L102.4 112.8L109.5 134.1L116.5 131.5L123.6 130.4L130.7 129.9L137.7 129.5L144.8 129.3L151.9 129.2L158.9 129.1L166.0 129.0L173.1 129.0L180.1 129.0L187.2 128.9L194.3 128.9L201.3 128.8L208.4 128.8L215.5 128.6L222.5 128.5L229.6 128.4L236.7 128.2L243.7 128.0L250.8 127.8L257.9 127.5L264.9 127.3L272.0 127.0L279.1 126.7L286.1 126.4L293.2 126.1L300.3 125.8L307.3 125.4L314.4 125.1L321.5 124.8L328.5 124.5L335.6 124.1L342.7 123.8L349.7 123.5L356.8 123.2L363.9 122.8L370.9 122.5L378.0 122.2L385.1 121.8L392.1 125.0L399.2 129.2L406.3 128.9L413.3 128.5L420.4 128.1L427.5 127.8L434.5 127.5L441.6 127.3L448.7 127.0L455.7 126.8L462.8 126.5L469.9 126.3L476.9 126.1L484.0 125.8L491.1 125.6L498.1 125.4L505.2 125.2L512.3 125.0L519.3 124.8L526.4 124.6L533.5 124.5L540.5 124.3L547.6 124.1L554.7 123.9L561.7 123.7L568.8 127.7L575.9 128.2L582.9 127.9L590.0 127.7"/>
  <path class="edge dash" d="M60 126.222L590 126.222"/>
  <text x="598" y="130.222" class="t2">2/η = 20</text>
  <path class="s3" d="M60.0 155.5L67.1 153.1L74.1 163.6L81.2 154.8L88.3 171.4L95.3 164.3L102.4 161.7L109.5 159.6L116.5 163.0L123.6 164.0L130.7 162.0L137.7 161.5L144.8 164.0L151.9 162.4L158.9 163.8L166.0 163.5L173.1 162.5L180.1 163.9L187.2 163.3L194.3 162.8L201.3 163.6L208.4 163.4L215.5 163.0L222.5 163.2L229.6 163.5L236.7 163.2L243.7 163.0L250.8 163.1L257.9 163.4L264.9 163.3L272.0 163.2L279.1 163.1L286.1 163.1L293.2 163.3L300.3 163.3L307.3 163.2L314.4 163.1L321.5 163.1L328.5 163.1L335.6 163.2L342.7 163.2L349.7 163.2L356.8 163.2L363.9 163.1L370.9 163.1L378.0 163.1L385.1 163.1L392.1 163.2L399.2 163.2L406.3 163.2L413.3 163.1L420.4 163.1L427.5 163.1L434.5 163.1L441.6 163.1L448.7 163.2L455.7 163.1L462.8 163.1L469.9 163.1L476.9 163.1L484.0 163.1L491.1 163.1L498.1 163.1L505.2 163.1L512.3 163.1L519.3 163.1L526.4 163.1L533.5 163.1L540.5 163.1L547.6 163.1L554.7 163.1L561.7 163.1L568.8 163.1L575.9 163.1L582.9 163.1L590.0 163.1"/>
  <path class="edge dash" d="M60 163.111L590 163.111"/>
  <text x="598" y="167.111" class="t2">2/η = 10</text>
  <text x="598" y="109.33">η = 0.05</text>
  <text x="598" y="146.222">η = 0.1</text>
  <text x="598" y="183.111">η = 0.2</text>
  <path class="grid" d="M60 250L590 250"/>
  <text x="52" y="254" class="t2" text-anchor="end">1</text>
  <path class="grid" d="M60 293.75L590 293.75"/>
  <text x="52" y="297.75" class="t2" text-anchor="end">10<tspan dy="-5" font-size="10">−1</tspan></text>
  <path class="grid" d="M60 337.5L590 337.5"/>
  <text x="52" y="341.5" class="t2" text-anchor="end">10<tspan dy="-5" font-size="10">−2</tspan></text>
  <path class="grid" d="M60 381.25L590 381.25"/>
  <text x="52" y="385.25" class="t2" text-anchor="end">10<tspan dy="-5" font-size="10">−3</tspan></text>
  <path class="axis" d="M60 390L60 395"/>
  <text x="60" y="410" class="t2" text-anchor="middle">0</text>
  <path class="axis" d="M148.333 390L148.333 395"/>
  <text x="148.333" y="410" class="t2" text-anchor="middle">500</text>
  <path class="axis" d="M236.667 390L236.667 395"/>
  <text x="236.667" y="410" class="t2" text-anchor="middle">1000</text>
  <path class="axis" d="M325 390L325 395"/>
  <text x="325" y="410" class="t2" text-anchor="middle">1500</text>
  <path class="axis" d="M413.333 390L413.333 395"/>
  <text x="413.333" y="410" class="t2" text-anchor="middle">2000</text>
  <path class="axis" d="M501.667 390L501.667 395"/>
  <text x="501.667" y="410" class="t2" text-anchor="middle">2500</text>
  <path class="axis" d="M590 390L590 395"/>
  <text x="590" y="410" class="t2" text-anchor="middle">3000</text>
  <path class="axis" d="M60 250V390H590"/>
  <text x="325" y="432" class="t2" text-anchor="middle">gradient-descent step</text>
  <text x="20" y="238" class="t2">training loss</text>
  <path class="s1" d="M60.0 273.4L67.1 281.9L74.1 287.7L81.2 294.8L88.3 302.2L95.3 308.1L102.4 311.5L109.5 313.3L116.5 314.2L123.6 314.8L130.7 315.3L137.7 315.8L144.8 316.2L151.9 316.7L158.9 317.1L166.0 317.6L173.1 318.0L180.1 318.4L187.2 318.9L194.3 319.3L201.3 319.8L208.4 320.2L215.5 320.7L222.5 321.2L229.6 321.6L236.7 322.1L243.7 322.6L250.8 323.1L257.9 323.6L264.9 324.1L272.0 324.6L279.1 325.1L286.1 325.6L293.2 326.1L300.3 326.6L307.3 327.2L314.4 327.7L321.5 328.2L328.5 328.8L335.6 329.3L342.7 329.8L349.7 330.4L356.8 330.9L363.9 331.5L370.9 332.0L378.0 332.6L385.1 333.1L392.1 333.7L399.2 334.2L406.3 334.7L413.3 335.3L420.4 335.8L427.5 336.3L434.5 336.9L441.6 337.4L448.7 337.9L455.7 338.4L462.8 338.9L469.9 339.4L476.9 339.9L484.0 340.4L491.1 340.8L498.1 341.3L505.2 341.7L512.3 342.2L519.3 342.6L526.4 343.1L533.5 343.5L540.5 343.9L547.6 344.3L554.7 344.7L561.7 345.1L568.8 345.5L575.9 345.9L582.9 346.3L590.0 346.6"/>
  <path class="s2" d="M60.0 273.4L67.1 287.7L74.1 302.2L81.2 311.5L88.3 314.2L95.3 315.3L102.4 315.3L109.5 316.4L116.5 317.8L123.6 318.9L130.7 319.8L137.7 320.8L144.8 321.8L151.9 322.7L158.9 323.7L166.0 324.7L173.1 325.7L180.1 326.7L187.2 327.7L194.3 328.7L201.3 329.8L208.4 330.8L215.5 331.8L222.5 332.8L229.6 333.8L236.7 334.8L243.7 335.8L250.8 336.8L257.9 337.7L264.9 338.6L272.0 339.5L279.1 340.4L286.1 341.2L293.2 342.0L300.3 342.8L307.3 343.5L314.4 344.3L321.5 345.0L328.5 345.6L335.6 346.3L342.7 346.9L349.7 347.5L356.8 348.1L363.9 348.6L370.9 349.2L378.0 349.7L385.1 350.0L392.1 303.6L399.2 350.5L406.3 351.2L413.3 351.7L420.4 352.1L427.5 352.6L434.5 353.0L441.6 353.4L448.7 353.8L455.7 354.2L462.8 354.6L469.9 354.9L476.9 355.3L484.0 355.6L491.1 356.0L498.1 356.3L505.2 356.7L512.3 357.0L519.3 357.3L526.4 357.6L533.5 358.0L540.5 358.3L547.6 358.6L554.7 358.8L561.7 348.1L568.8 333.2L575.9 358.9L582.9 359.8L590.0 360.1"/>
  <path class="s3" d="M60.0 273.4L67.1 298.0L74.1 310.1L81.2 315.8L88.3 313.6L95.3 319.2L102.4 321.6L109.5 323.7L116.5 289.1L123.6 326.7L130.7 328.7L137.7 318.0L144.8 331.3L151.9 333.2L158.9 316.1L166.0 335.3L173.1 334.5L180.1 327.6L187.2 338.6L194.3 336.5L201.3 332.2L208.4 341.2L215.5 341.6L222.5 336.4L229.6 341.3L236.7 345.5L243.7 345.3L250.8 342.4L257.9 344.2L264.9 348.3L272.0 349.8L279.1 349.4L286.1 347.9L293.2 348.5L300.3 351.1L307.3 353.1L314.4 353.8L321.5 353.7L328.5 352.9L335.6 352.8L342.7 354.0L349.7 355.7L356.8 356.9L363.9 357.4L370.9 357.3L378.0 356.8L385.1 356.7L392.1 357.4L399.2 358.7L406.3 359.9L413.3 360.5L420.4 360.6L427.5 360.3L434.5 360.0L441.6 360.4L448.7 361.5L455.7 362.7L462.8 363.5L469.9 363.8L476.9 363.6L484.0 363.4L491.1 363.7L498.1 364.5L505.2 365.7L512.3 366.6L519.3 367.2L526.4 367.3L533.5 367.3L540.5 367.4L547.6 368.0L554.7 369.0L561.7 370.1L568.8 371.0L575.9 371.5L582.9 371.7L590.0 371.8"/>
</svg>
<figcaption>Edge of stability in a real run: a two-hidden-layer tanh network (24 units per layer) fitted to 24 points by full-batch gradient descent, with the top Hessian eigenvalue measured every 40 steps. At η = 0.1 and 0.2 the sharpness locks on to 2/η, where the quadratic theory predicts divergence, and the loss still falls. At η = 0.05 the limit of 40 is out of reach, and sharpness is still climbing.</figcaption>
</figure>

The mechanism is a feedback loop. Once the sharpness passes $2/\eta$, the iterate oscillates along the sharpest direction. The third-order term of the loss turns that oscillation into a drift towards *lower* sharpness, which damps the oscillation again (Damian, Nichani & Lee, 2023). **Central flows** (Cohen, Damian, Talwalkar, Kolter & Lee, 2025) make this quantitative: they give a differential equation for the time-averaged trajectory that predicts long runs of real networks accurately, for GD and for adaptive methods, whose preconditioned sharpness settles at an analogous threshold. Work in 2026 extends the picture to non-Euclidean steps such as Muon's. The practical lesson is that the step size does not merely set the speed of training. It decides how sharp a region the optimizer can occupy.

### Adaptive and modern optimizers

**Adam** (Kingma & Ba, 2015) keeps exponential moving averages of the gradient and its elementwise square:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t, \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^{2},$$

$$\hat m_t = \frac{m_t}{1-\beta_1^{t}}, \qquad \hat v_t = \frac{v_t}{1-\beta_2^{t}}, \qquad \theta_t = \theta_{t-1} - \alpha\left(\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda\,\theta_{t-1}\right).$$

The $\lambda\theta$ term is **AdamW**'s *decoupled* weight decay (Loshchilov & Hutter, 2019), which differs from adding $\tfrac{\lambda}{2}\lVert\theta\rVert^2$ to the loss because the latter gets rescaled by $1/\sqrt{\hat v_t}$. AdamW is the default for transformer training. Adam is not convergent in general even for convex problems (Reddi, Kale & Kumar, 2018), which motivated AMSGrad; in practice the failure cases are rarely hit.

| Optimizer | Idea | Status (2026) |
|---|---|---|
| Lion (Chen et al., 2023) | Update is the *sign* of an interpolated momentum; found by symbolic program search | Memory-light; competitive on some vision and LM workloads |
| Shampoo / SOAP | Kronecker-factored full-matrix preconditioning per layer; SOAP runs Adam in Shampoo's eigenbasis | Distributed Shampoo won the external-tuning track of the 2024 MLCommons AlgoPerf benchmark |
| Schedule-Free AdamW (Defazio et al., 2024) | Replaces the LR schedule with an interpolation/averaging scheme | Won the AlgoPerf 2024 self-tuning track |
| Muon (Jordan et al., 2024) | For 2-D weight matrices, replaces the momentum matrix by its nearest semi-orthogonal matrix (via a few Newton–Schulz iterations), i.e. steepest descent under the spectral norm | Used with QK-clipping ("MuonClip") to pretrain Moonshot's Kimi K2 (2025); reported to need fewer tokens than AdamW for the same loss |

A unifying view is **steepest descent under a chosen norm**: SGD uses the Euclidean norm, sign-based methods (Lion, Adam without its EMA) the $\ell_\infty$ norm, and Muon/Shampoo the spectral norm of each weight matrix. Choosing the norm per layer to match how that layer acts on its inputs is also the motivation behind μP (see [below](#mup)).

## Information Theory in ML

These results reuse the entropy and mutual-information machinery of [Information & Coding Theory](../information-coding-theory/). The unifying idea is that a hypothesis generalizes to the extent that it can be described with few bits relative to the data it explains.

### Information bottleneck

The information bottleneck (Tishby, Pereira & Bialek, 1999) seeks a representation $T$ of $X$ that is maximally compressed while preserving information about $Y$:

$$\min_{p(t \mid x)}\ I(X;T) - \beta\, I(T;Y).$$

Shwartz-Ziv & Tishby (2017) proposed that deep networks pass through a "compression phase" in which $I(X;T)$ falls. Saxe et al. (2018) showed the effect depends on the activation function (it appears with saturating tanh units and not with ReLU) and on how mutual information is estimated; for deterministic networks with continuous inputs $I(X;T)$ is infinite or trivially constant, so the claim is ill-posed without added noise or binning. The bottleneck remains useful as an *objective* (the variational information bottleneck, Alemi et al., 2017) rather than as an explanation of SGD.

### PAC-Bayes bounds

Fix a prior $P$ over hypotheses before seeing $S$. For any posterior $Q$ (which may depend on $S$), with probability at least $1-\delta$, simultaneously for all $Q$ (McAllester 1999, in the form of Maurer 2004):

$$\mathbb{E}_{h \sim Q}\,\mathcal{L}_{\mathcal{D}}(h) \leq \mathbb{E}_{h \sim Q}\,\hat{\mathcal{L}}_S(h) + \sqrt{\frac{\mathrm{KL}(Q \,\Vert\, P) + \log\left(2\sqrt{m}/\delta\right)}{2m}}.$$

The $\mathrm{KL}$ term is the "description cost" of the posterior relative to the prior. Minimizing a linearized version of the right-hand side over $Q$ gives the Gibbs posterior $Q^{\star}(h) \propto P(h)\,e^{-\lambda \hat{\mathcal{L}}_S(h)}$, and the optimized objective is a free energy: empirical risk (energy) plus $1/\lambda$ times KL (an entropy term), the same structure as the Helmholtz free energy in [Statistical Mechanics](../../physics/statistical-mechanics/).

PAC-Bayes (often combined with compression) is the main source of non-vacuous bounds for realistic deep networks: Dziugaite & Roy (2017) optimized a Gaussian posterior around an SGD solution to certify test-error bounds of roughly 0.16 to 0.22 on binary MNIST, where earlier bounds exceeded 1, and later work (e.g. Lotfi et al., 2022, via compression priors) extended non-vacuous bounds to ImageNet-scale models and then, by treating tokens rather than documents as the samples, to language models as large as LLaMA2-70B (Lotfi et al., 2024).

### Minimum description length

MDL (Rissanen, 1978) selects the hypothesis minimizing the two-part code length

$$L(h) + L(S \mid h),$$

the bits to describe the model plus the bits to describe the data given the model. With a prefix code, $L(h)$ acts like $-\log P(h)$ in PAC-Bayes, and Occam's-razor bounds of the form $\mathcal{L}_{\mathcal{D}}(h) \leq \hat{\mathcal{L}}_S(h) + \sqrt{(L(h)\ln 2 + \ln(1/\delta))/(2m)}$ follow from a union bound weighted by $2^{-L(h)}$. The same view underlies the "compression is prediction" framing of language modelling: a model's cross-entropy on data *is* the code length an arithmetic coder driven by the model would achieve.

## Kernel Methods and RKHS

### Reproducing kernel Hilbert spaces

> **Definition (RKHS).** A Hilbert space $\mathcal{H}$ of functions $f : \mathcal{X} \to \mathbb{R}$ is a **reproducing kernel Hilbert space** if every evaluation functional $f \mapsto f(x)$ is continuous, i.e. $\lvert f(x)\rvert \leq C_x \lVert f\rVert_{\mathcal{H}}$. By the Riesz representation theorem there is then a unique $k_x \in \mathcal{H}$ with $f(x) = \langle f, k_x\rangle_{\mathcal{H}}$, and $k(x,x') = \langle k_x, k_{x'}\rangle_{\mathcal{H}}$ is a symmetric positive-semidefinite kernel. Conversely (Moore–Aronszajn), every PSD kernel defines a unique RKHS.
{: .key }

**Representer theorem.** For any loss $\ell$ and any strictly increasing $g$, every minimizer of

$$\min_{f \in \mathcal{H}}\ \sum_{i=1}^{m} \ell\bigl(y_i, f(x_i)\bigr) + g\bigl(\lVert f\rVert_{\mathcal{H}}\bigr)$$

has the form $f^{\star}(x) = \sum_{i=1}^{m} \alpha_i\, k(x_i, x)$. An infinite-dimensional problem reduces to $m$ coefficients. For squared loss and $g(r) = \lambda r^2$ this is kernel ridge regression with $\alpha = (K + \lambda I)^{-1} y$, where $K_{ij} = k(x_i,x_j)$.

**Capacity.** For the RKHS ball $\{f : \lVert f\rVert_{\mathcal{H}} \leq B\}$, $\hat{\mathcal{R}}_S \leq \frac{B}{m}\sqrt{\operatorname{tr} K}$, so bounded kernels give $O(B/\sqrt{m})$ generalization gaps, again independent of the (possibly infinite) feature dimension.

### Mercer's theorem and random features

**Mercer's theorem.** For a continuous PSD kernel on a compact domain with a finite measure, the integral operator $T_k f(x) = \int k(x,x') f(x')\,d\mu(x')$ has non-negative eigenvalues $\lambda_i$ and orthonormal eigenfunctions $\phi_i$ with

$$k(x, x') = \sum_{i=1}^{\infty} \lambda_i\, \phi_i(x)\, \phi_i(x'),$$

converging absolutely and uniformly. The eigenvalue decay of $T_k$ controls learning rates: faster decay means an effectively smaller hypothesis space.

**Random Fourier features** (Rahimi & Recht, 2007). By Bochner's theorem a continuous shift-invariant kernel $k(x-x')$ is the Fourier transform of a non-negative measure $p(\omega)$. Sampling $\omega_j \sim p$ and $b_j \sim \mathrm{Unif}[0,2\pi]$ gives an unbiased finite-dimensional approximation

$$k(x,x') \approx \frac{2}{D}\sum_{j=1}^{D} \cos(\omega_j^{\top}x + b_j)\cos(\omega_j^{\top}x' + b_j),$$

which turns an $O(m^3)$ kernel solve into an $O(mD^2)$ linear one. A two-layer network with frozen random first layer *is* a random-features model, which is one bridge between kernels and neural networks; the NTK is the other.

## Infinite-Width Neural Networks

Two limits make wide networks analytically tractable, and they differ in whether the network *learns features*. Which one applies is decided by how weights and learning rates are scaled with width $n$.

```mermaid
flowchart LR
    W["Width n to infinity"] --> NTK["NTK / lazy regime<br/>1/sqrt(n) output scaling<br/>features frozen, kernel constant"]
    W --> MF["Mean-field regime<br/>1/n output scaling<br/>features move, PDE over neurons"]
    W --> MUP["muP (maximal update)<br/>per-layer scaling so every layer<br/>learns at a width-independent rate"]
    NTK --> K["Kernel regression<br/>closed-form dynamics"]
    MF --> WG["Wasserstein gradient flow"]
    MUP --> HT["Hyperparameter transfer<br/>across model sizes"]
```

### Neural tangent kernel

For a network $f(x;\theta)$ define the (empirical) **neural tangent kernel**

$$\Theta_{\theta}(x,x') = \left\langle \nabla_{\theta} f(x;\theta),\ \nabla_{\theta} f(x';\theta)\right\rangle.$$

Under gradient flow on squared loss, the network outputs on the training inputs evolve as $\frac{d}{dt} f_t = -\eta\,\Theta_{\theta_t}\,(f_t - y)$ with learning rate $\eta$. Jacot, Gabriel & Hongler (2018) proved that in the NTK parameterization, as width $\to \infty$, $\Theta_{\theta_t}$ converges to a deterministic kernel $\Theta^{\infty}$ that stays constant during training. The dynamics then solve in closed form:

$$f_t = y + e^{-\eta\,\Theta^{\infty} t}\,(f_0 - y),$$

so training converges to zero loss at a rate set by $\lambda_{\min}(\Theta^{\infty})$, and the trained network equals kernel regression with the NTK (plus the random initial function). This gave the first global convergence proofs for over-parameterized networks.

The catch is that in this **lazy** regime the hidden-layer features barely move, so the network is no better than a fixed kernel, and finite-width networks empirically outperform their NTKs on most tasks. Explaining the gap requires leaving the kernel regime.

### Mean-field limit

For a two-layer network $f(x) = \frac{1}{n}\sum_{j=1}^{n} \sigma(x; w_j)$, the empirical distribution of neurons $\rho_t = \frac1n\sum_j \delta_{w_j(t)}$ converges as $n\to\infty$ to a solution of the continuity equation (Mei, Montanari & Nguyen, 2018; Chizat & Bach, 2018)

$$\partial_t \rho_t = \nabla_w \cdot \left(\rho_t\, \nabla_w \Psi(w;\rho_t)\right), \qquad \Psi(w;\rho) = \frac{\delta \mathcal{R}(\rho)}{\delta \rho}(w),$$

a Wasserstein gradient flow of the risk $\mathcal{R}$ over distributions of neurons. Features move by $O(1)$, so this regime captures feature learning; global convergence holds under conditions such as homogeneity and full support, but the analysis does not extend cleanly beyond two layers.

### Parameterizations and μP {#mup}

Yang & Hu's **Tensor Programs** framework (2020–2023) classifies all width scalings of initialization and learning rate per layer. Among those that remain stable as width grows, the **maximal update parameterization (μP)** is the unique one in which every layer's features change by $\Theta(1)$ per step. A practical consequence (Tensor Programs V, Yang et al., 2022) is **μTransfer**: tune learning rate, initialization, and similar hyperparameters on a small proxy model and reuse them unchanged at large width. μP and related depth-scaling rules (e.g. $1/\sqrt{L}$ residual-branch scaling) are now common in large-model training.

### Lottery tickets

Frankle & Carbin (2019) found that dense networks contain sparse subnetworks which, **reset to their original initialization** and trained in isolation, match the full network's accuracy. For a network $f(x;\theta)$ with initialization $\theta_0$ and a binary mask $\mathbf{m}$ with $\lVert\mathbf{m}\rVert_0 \ll \dim\theta$, the claim is that training $f(x; \mathbf{m}\odot\theta)$ from $\mathbf{m}\odot\theta_0$ reaches test accuracy comparable to training the dense network. For large networks the reset must be to an early-training checkpoint instead of $\theta_0$ ("rewinding"), which coincides with the point where SGD becomes stable to noise (linear mode connectivity; Frankle et al., 2020). A *strong* version is a theorem: a sufficiently over-parameterized random network contains a subnetwork that approximates any target network of smaller size **without any training** (Malach et al., 2020).

## Scaling Laws

Empirically, the pretraining loss of language models follows smooth power laws in parameters $N$, training tokens $D$, and compute $C \approx 6ND$ FLOPs (Kaplan et al., 2020). Hoffmann et al. (2022, "Chinchilla") fit the parametric form

$$L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}},$$

with an irreducible term $E$ and fitted exponents $\alpha \approx 0.34$, $\beta \approx 0.28$. Minimizing $L$ subject to $6ND = C$ gives $N_{\mathrm{opt}} \propto C^{a}$ and $D_{\mathrm{opt}} \propto C^{1-a}$ with $a = \beta/(\alpha+\beta)$, close to one half: parameters and data should grow together. This contradicted the earlier Kaplan recommendation to grow $N$ much faster than $D$, and set the rule of thumb of 20 tokens per parameter.

<figure class="fig">
<svg viewBox="0 0 720 320" role="img" aria-label="Predicted loss against tokens per parameter for five compute budgets, each with a shallow minimum near twenty">
  <path class="grid" d="M70 270L600 270"/>
  <text x="62" y="274" class="t2" text-anchor="end">1.8</text>
  <path class="grid" d="M70 230.667L600 230.667"/>
  <text x="62" y="234.667" class="t2" text-anchor="end">2.0</text>
  <path class="grid" d="M70 191.333L600 191.333"/>
  <text x="62" y="195.333" class="t2" text-anchor="end">2.2</text>
  <path class="grid" d="M70 152L600 152"/>
  <text x="62" y="156" class="t2" text-anchor="end">2.4</text>
  <path class="grid" d="M70 112.667L600 112.667"/>
  <text x="62" y="116.667" class="t2" text-anchor="end">2.6</text>
  <path class="grid" d="M70 73.3333L600 73.3333"/>
  <text x="62" y="77.3333" class="t2" text-anchor="end">2.8</text>
  <path class="grid" d="M70 34L600 34"/>
  <text x="62" y="38" class="t2" text-anchor="end">3.0</text>
  <path class="axis" d="M70 270L70 275"/>
  <text x="70" y="290" class="t2" text-anchor="middle">1</text>
  <path class="axis" d="M154.291 270L154.291 275"/>
  <text x="154.291" y="290" class="t2" text-anchor="middle">3</text>
  <path class="axis" d="M246.667 270L246.667 275"/>
  <text x="246.667" y="290" class="t2" text-anchor="middle">10</text>
  <path class="axis" d="M330.958 270L330.958 275"/>
  <text x="330.958" y="290" class="t2" text-anchor="middle">30</text>
  <path class="axis" d="M423.333 270L423.333 275"/>
  <text x="423.333" y="290" class="t2" text-anchor="middle">100</text>
  <path class="axis" d="M507.625 270L507.625 275"/>
  <text x="507.625" y="290" class="t2" text-anchor="middle">300</text>
  <path class="axis" d="M600 270L600 275"/>
  <text x="600" y="290" class="t2" text-anchor="middle">1000</text>
  <path class="axis" d="M70 34V270H600"/>
  <text x="335" y="312" class="t2" text-anchor="middle">training tokens per parameter, at fixed compute (log scale)</text>
  <text x="30" y="22" class="t2">predicted loss (nats per token)</text>
  <path class="edge dash" d="M70 266.617L600 266.617"/>
  <text x="608" y="270.617" class="t2">floor E = 1.82</text>
  <path class="s1" d="M70.0 98.5L74.4 99.3L78.8 100.2L83.2 101.0L87.7 101.9L92.1 102.7L96.5 103.4L100.9 104.2L105.3 105.0L109.8 105.7L114.2 106.4L118.6 107.1L123.0 107.8L127.4 108.5L131.8 109.1L136.2 109.8L140.7 110.4L145.1 111.0L149.5 111.6L153.9 112.1L158.3 112.7L162.8 113.2L167.2 113.7L171.6 114.2L176.0 114.7L180.4 115.2L184.8 115.6L189.2 116.0L193.7 116.5L198.1 116.9L202.5 117.3L206.9 117.6L211.3 118.0L215.8 118.3L220.2 118.6L224.6 118.9L229.0 119.2L233.4 119.5L237.8 119.8L242.2 120.0L246.7 120.2L251.1 120.5L255.5 120.7L259.9 120.8L264.3 121.0L268.8 121.2L273.2 121.3L277.6 121.4L282.0 121.5L286.4 121.6L290.8 121.7L295.2 121.7L299.7 121.8L304.1 121.8L308.5 121.8L312.9 121.8L317.3 121.8L321.8 121.8L326.2 121.7L330.6 121.7L335.0 121.6L339.4 121.5L343.8 121.4L348.2 121.3L352.7 121.1L357.1 121.0L361.5 120.8L365.9 120.6L370.3 120.4L374.8 120.2L379.2 120.0L383.6 119.7L388.0 119.5L392.4 119.2L396.8 118.9L401.2 118.6L405.7 118.3L410.1 117.9L414.5 117.6L418.9 117.2L423.3 116.8L427.8 116.4L432.2 116.0L436.6 115.6L441.0 115.1L445.4 114.7L449.8 114.2L454.2 113.7L458.7 113.2L463.1 112.6L467.5 112.1L471.9 111.5L476.3 111.0L480.8 110.4L485.2 109.8L489.6 109.1L494.0 108.5L498.4 107.9L502.8 107.2L507.2 106.5L511.7 105.8L516.1 105.1L520.5 104.3L524.9 103.6L529.3 102.8L533.8 102.0L538.2 101.2L542.6 100.4L547.0 99.5L551.4 98.7L555.8 97.8L560.2 96.9L564.7 96.0L569.1 95.1L573.5 94.1L577.9 93.2L582.3 92.2L586.8 91.2L591.2 90.2L595.6 89.2L600.0 88.1"/>
  <text x="608" y="92.099" class="t2">10<tspan dy="-5" font-size="10">20</tspan><tspan dy="5"> FLOP</tspan></text>
  <path class="s2" d="M70.0 155.7L74.4 156.2L78.8 156.8L83.2 157.3L87.7 157.9L92.1 158.4L96.5 158.9L100.9 159.4L105.3 159.9L109.8 160.4L114.2 160.8L118.6 161.3L123.0 161.7L127.4 162.2L131.8 162.6L136.2 163.0L140.7 163.4L145.1 163.8L149.5 164.1L153.9 164.5L158.3 164.9L162.8 165.2L167.2 165.5L171.6 165.8L176.0 166.2L180.4 166.5L184.8 166.7L189.2 167.0L193.7 167.3L198.1 167.5L202.5 167.8L206.9 168.0L211.3 168.3L215.8 168.5L220.2 168.7L224.6 168.9L229.0 169.0L233.4 169.2L237.8 169.4L242.2 169.5L246.7 169.7L251.1 169.8L255.5 169.9L259.9 170.0L264.3 170.1L268.8 170.2L273.2 170.3L277.6 170.4L282.0 170.4L286.4 170.5L290.8 170.5L295.2 170.6L299.7 170.6L304.1 170.6L308.5 170.6L312.9 170.6L317.3 170.5L321.8 170.5L326.2 170.5L330.6 170.4L335.0 170.4L339.4 170.3L343.8 170.2L348.2 170.1L352.7 170.0L357.1 169.9L361.5 169.8L365.9 169.6L370.3 169.5L374.8 169.3L379.2 169.2L383.6 169.0L388.0 168.8L392.4 168.6L396.8 168.4L401.2 168.2L405.7 168.0L410.1 167.8L414.5 167.5L418.9 167.3L423.3 167.0L427.8 166.7L432.2 166.4L436.6 166.1L441.0 165.8L445.4 165.5L449.8 165.2L454.2 164.8L458.7 164.5L463.1 164.1L467.5 163.8L471.9 163.4L476.3 163.0L480.8 162.6L485.2 162.2L489.6 161.7L494.0 161.3L498.4 160.9L502.8 160.4L507.2 159.9L511.7 159.5L516.1 159.0L520.5 158.5L524.9 158.0L529.3 157.4L533.8 156.9L538.2 156.3L542.6 155.8L547.0 155.2L551.4 154.6L555.8 154.0L560.2 153.4L564.7 152.8L569.1 152.2L573.5 151.6L577.9 150.9L582.3 150.3L586.8 149.6L591.2 148.9L595.6 148.2L600.0 147.5"/>
  <text x="608" y="151.489" class="t2">10<tspan dy="-5" font-size="10">21</tspan><tspan dy="5"> FLOP</tspan></text>
  <path class="s3" d="M70.0 193.4L74.4 193.8L78.8 194.1L83.2 194.5L87.7 194.8L92.1 195.2L96.5 195.5L100.9 195.8L105.3 196.1L109.8 196.4L114.2 196.8L118.6 197.0L123.0 197.3L127.4 197.6L131.8 197.9L136.2 198.1L140.7 198.4L145.1 198.6L149.5 198.9L153.9 199.1L158.3 199.3L162.8 199.6L167.2 199.8L171.6 200.0L176.0 200.2L180.4 200.4L184.8 200.6L189.2 200.7L193.7 200.9L198.1 201.1L202.5 201.2L206.9 201.4L211.3 201.5L215.8 201.6L220.2 201.8L224.6 201.9L229.0 202.0L233.4 202.1L237.8 202.2L242.2 202.3L246.7 202.4L251.1 202.5L255.5 202.6L259.9 202.6L264.3 202.7L268.8 202.7L273.2 202.8L277.6 202.8L282.0 202.9L286.4 202.9L290.8 202.9L295.2 202.9L299.7 202.9L304.1 202.9L308.5 202.9L312.9 202.9L317.3 202.9L321.8 202.8L326.2 202.8L330.6 202.8L335.0 202.7L339.4 202.7L343.8 202.6L348.2 202.5L352.7 202.5L357.1 202.4L361.5 202.3L365.9 202.2L370.3 202.1L374.8 202.0L379.2 201.9L383.6 201.7L388.0 201.6L392.4 201.5L396.8 201.3L401.2 201.2L405.7 201.0L410.1 200.9L414.5 200.7L418.9 200.5L423.3 200.3L427.8 200.2L432.2 200.0L436.6 199.8L441.0 199.5L445.4 199.3L449.8 199.1L454.2 198.9L458.7 198.6L463.1 198.4L467.5 198.1L471.9 197.9L476.3 197.6L480.8 197.3L485.2 197.0L489.6 196.8L494.0 196.5L498.4 196.2L502.8 195.8L507.2 195.5L511.7 195.2L516.1 194.9L520.5 194.5L524.9 194.2L529.3 193.8L533.8 193.5L538.2 193.1L542.6 192.7L547.0 192.3L551.4 191.9L555.8 191.5L560.2 191.1L564.7 190.7L569.1 190.3L573.5 189.9L577.9 189.4L582.3 189.0L586.8 188.5L591.2 188.1L595.6 187.6L600.0 187.1"/>
  <text x="608" y="191.116" class="t2">10<tspan dy="-5" font-size="10">22</tspan><tspan dy="5"> FLOP</tspan></text>
  <path class="s4" d="M70.0 218.3L74.4 218.5L78.8 218.8L83.2 219.0L87.7 219.2L92.1 219.4L96.5 219.7L100.9 219.9L105.3 220.1L109.8 220.3L114.2 220.5L118.6 220.7L123.0 220.8L127.4 221.0L131.8 221.2L136.2 221.4L140.7 221.5L145.1 221.7L149.5 221.8L153.9 222.0L158.3 222.1L162.8 222.3L167.2 222.4L171.6 222.6L176.0 222.7L180.4 222.8L184.8 222.9L189.2 223.0L193.7 223.1L198.1 223.2L202.5 223.3L206.9 223.4L211.3 223.5L215.8 223.6L220.2 223.7L224.6 223.8L229.0 223.8L233.4 223.9L237.8 224.0L242.2 224.0L246.7 224.1L251.1 224.1L255.5 224.2L259.9 224.2L264.3 224.2L268.8 224.3L273.2 224.3L277.6 224.3L282.0 224.3L286.4 224.4L290.8 224.4L295.2 224.4L299.7 224.4L304.1 224.4L308.5 224.3L312.9 224.3L317.3 224.3L321.8 224.3L326.2 224.3L330.6 224.2L335.0 224.2L339.4 224.2L343.8 224.1L348.2 224.1L352.7 224.0L357.1 223.9L361.5 223.9L365.9 223.8L370.3 223.7L374.8 223.7L379.2 223.6L383.6 223.5L388.0 223.4L392.4 223.3L396.8 223.2L401.2 223.1L405.7 223.0L410.1 222.9L414.5 222.8L418.9 222.7L423.3 222.5L427.8 222.4L432.2 222.3L436.6 222.1L441.0 222.0L445.4 221.8L449.8 221.7L454.2 221.5L458.7 221.4L463.1 221.2L467.5 221.0L471.9 220.8L476.3 220.7L480.8 220.5L485.2 220.3L489.6 220.1L494.0 219.9L498.4 219.7L502.8 219.5L507.2 219.2L511.7 219.0L516.1 218.8L520.5 218.6L524.9 218.3L529.3 218.1L533.8 217.9L538.2 217.6L542.6 217.3L547.0 217.1L551.4 216.8L555.8 216.5L560.2 216.3L564.7 216.0L569.1 215.7L573.5 215.4L577.9 215.1L582.3 214.8L586.8 214.5L591.2 214.2L595.6 213.9L600.0 213.6"/>
  <text x="608" y="217.557" class="t2">10<tspan dy="-5" font-size="10">23</tspan><tspan dy="5"> FLOP</tspan></text>
  <path class="s5" d="M70.0 234.7L74.4 234.9L78.8 235.0L83.2 235.2L87.7 235.3L92.1 235.5L96.5 235.6L100.9 235.7L105.3 235.9L109.8 236.0L114.2 236.1L118.6 236.3L123.0 236.4L127.4 236.5L131.8 236.6L136.2 236.7L140.7 236.8L145.1 236.9L149.5 237.0L153.9 237.1L158.3 237.2L162.8 237.3L167.2 237.4L171.6 237.5L176.0 237.6L180.4 237.6L184.8 237.7L189.2 237.8L193.7 237.8L198.1 237.9L202.5 238.0L206.9 238.0L211.3 238.1L215.8 238.1L220.2 238.2L224.6 238.2L229.0 238.3L233.4 238.3L237.8 238.4L242.2 238.4L246.7 238.4L251.1 238.5L255.5 238.5L259.9 238.5L264.3 238.5L268.8 238.5L273.2 238.6L277.6 238.6L282.0 238.6L286.4 238.6L290.8 238.6L295.2 238.6L299.7 238.6L304.1 238.6L308.5 238.6L312.9 238.6L317.3 238.5L321.8 238.5L326.2 238.5L330.6 238.5L335.0 238.5L339.4 238.4L343.8 238.4L348.2 238.4L352.7 238.3L357.1 238.3L361.5 238.2L365.9 238.2L370.3 238.1L374.8 238.1L379.2 238.0L383.6 238.0L388.0 237.9L392.4 237.8L396.8 237.8L401.2 237.7L405.7 237.6L410.1 237.5L414.5 237.5L418.9 237.4L423.3 237.3L427.8 237.2L432.2 237.1L436.6 237.0L441.0 236.9L445.4 236.8L449.8 236.7L454.2 236.6L458.7 236.5L463.1 236.4L467.5 236.3L471.9 236.1L476.3 236.0L480.8 235.9L485.2 235.7L489.6 235.6L494.0 235.5L498.4 235.3L502.8 235.2L507.2 235.0L511.7 234.9L516.1 234.7L520.5 234.6L524.9 234.4L529.3 234.3L533.8 234.1L538.2 233.9L542.6 233.8L547.0 233.6L551.4 233.4L555.8 233.2L560.2 233.0L564.7 232.8L569.1 232.7L573.5 232.5L577.9 232.3L582.3 232.1L586.8 231.8L591.2 231.6L595.6 231.4L600.0 231.2"/>
  <text x="608" y="235.203" class="t2">10<tspan dy="-5" font-size="10">24</tspan><tspan dy="5"> FLOP</tspan></text>
  <path class="edge" d="M308.5 121.8L304.1 170.6L299.7 202.9L295.2 224.4L290.8 238.6"/>
  <circle class="fa" cx="308.5" cy="121.8" r="5"/>
  <circle class="fa" cx="304.1" cy="170.6" r="5"/>
  <circle class="fa" cx="299.7" cy="202.9" r="5"/>
  <circle class="fa" cx="295.2" cy="224.4" r="5"/>
  <circle class="fa" cx="290.8" cy="238.6" r="5"/>
</svg>
<figcaption>Loss along lines of constant compute, from the refitted Chinchilla law of Besiroglu et al. (2024). The optimum (dots) stays near 20 tokens per parameter at every scale, and the valley is shallow: training a model at five times the optimal ratio costs little loss and buys a model 2.2 times smaller to serve.</figcaption>
</figure>

**Worked example.** Chinchilla itself had $N = 7 \times 10^{10}$ and $D = 1.4 \times 10^{12}$, so $C \approx 5.9 \times 10^{23}$ FLOPs and $D/N = 20$. Putting that $C$ into the *published* coefficients gives an optimum near 60 tokens per parameter, not 20. Besiroglu et al. (2024) traced the discrepancy to a flawed fit. Their refit ($\alpha = 0.348$, $\beta = 0.366$) puts the optimum at 73 billion parameters and 1.34 trillion tokens, almost exactly the model that was trained.

Practical caveats: compute-optimal is not deployment-optimal (models intended for heavy inference are deliberately "over-trained" far beyond 20 tokens/parameter), and data repetition and quality change the constants. Theory for *why* power laws arise is partial: models based on the power-law spectrum of the data covariance or kernel (e.g. Bahri et al., 2021; Maloney, Roberts & Sully, 2022) reproduce the exponents in solvable settings.

## Research Frontiers

The classical theory predicts that capacity beyond the interpolation point should hurt. Modern networks routinely interpolate noisy data and generalize anyway. The results below mark the current boundary of what is provable.

### Double descent and benign overfitting

Belkin et al. (2019) documented that test error, as capacity grows, first follows the classical U-curve, spikes near the **interpolation threshold** where the model can just fit the training set, then falls again. Nakkiran et al. (2020) showed the same shape in model size, training epochs and even dataset size for deep networks. Linear regression is enough to produce it.

{% include lab.html id="double-descent" title="Twenty points, one to three hundred features" caption="Drag along the right-hand plot. At p = 20 the model can just reach every point, and must swing wildly to do so. With more features there are many ways to reach the points, and the minimum-norm one is calm. Then add a little ridge penalty, or remove the label noise, and see what happens to the spike." %}

**Why the peak is there.** With $p$ features and $n$ samples the fit inverts the $n \times p$ design matrix $\Phi$. The noise contributes about $\sigma^2 \sum_i 1/s_i^2$ to the squared weight norm, where $s_i$ are the nonzero singular values. A square random matrix almost always has one very small singular value, and a clearly rectangular one, in either direction, does not. The peak is thus a conditioning effect, not a law about capacity: a tuned ridge penalty $\lambda$ replaces $1/s_i$ by $s_i/(s_i^2+\lambda)$ and removes it.

**Why the second descent happens.** Past the threshold, extra features never have to be used. For nested models the minimum-norm interpolant can only lose norm as $p$ grows, which the lab's last readout shows. More parameters then mean a *simpler* selected function. Whether the second minimum beats the first depends on the problem: for the smooth target in the lab the best small model still wins slightly, and nothing in the theory says otherwise.

**The exact formula.** For $n$ samples of isotropic Gaussian features, a true weight vector of norm $r$ and noise variance $\sigma^2$, the excess risk of the minimum-norm solution as $p/n \to \gamma$ is (Hastie, Montanari, Rosset & Tibshirani, 2022)

$$R(\gamma) = \begin{cases} \sigma^2\,\dfrac{\gamma}{1-\gamma} & \gamma < 1, \\[2ex] r^2\left(1 - \dfrac{1}{\gamma}\right) + \dfrac{\sigma^2}{\gamma - 1} & \gamma > 1. \end{cases}$$

Both noise terms diverge at $\gamma = 1$. For large $\gamma$ the variance vanishes but the bias tends to $r^2$, the error of predicting zero: in this isotropic model, over-parameterization cures variance by giving up on the signal. A good second descent needs *structure*, with signal concentrated in a few strong directions. **Benign overfitting** (Bartlett, Long, Lugosi & Tsigler, 2020) states the condition. The data covariance must have a few large eigenvalues that carry the signal and a long tail of many small ones, whose combined effective rank is much larger than $n$; the noise is absorbed by the tail, spread so thinly that it hardly affects predictions.

### Grokking

Power et al. (2022) trained small transformers on algorithmic tasks (e.g. modular addition) and found that test accuracy can jump from chance to near-perfect long after training accuracy saturates. Mechanistic analysis (Nanda et al., 2023) showed that on modular addition the network gradually builds a Fourier-based "clock" algorithm while weight decay slowly removes a memorizing solution; generalization appears when the cleanup completes. Later work ties grokking to the transition from lazy (kernel) to rich (feature-learning) dynamics and to the ratio of weight norm at initialization to the norm of a generalizing solution (Liu, Michaud & Tegmark, 2023). On this reading it is a slow implicit-bias effect: many solutions fit the data, and training keeps drifting among them towards the cheaper one.

### Expressivity of transformers and state-space models

Transformers with enough depth and width are universal approximators of continuous permutation-equivariant sequence-to-sequence functions on compact domains (Yun et al., 2020). Universality says little about what a *fixed-size* model computes on inputs of growing length, which is the regime that matters for reasoning, so recent theory uses **circuit complexity** and formal languages (see [Automata & Formal Languages](../automata-and-formal-languages/) and [Complexity Theory](../complexity-theory/)):

- Transformers with log-precision arithmetic and a constant number of layers can be simulated by uniform $\mathsf{TC}^0$ circuits (Merrill & Sabharwal, 2023). Assuming $\mathsf{TC}^0 \neq \mathsf{NC}^1$, they cannot solve $\mathsf{NC}^1$-complete problems such as composing permutations of 5 elements or, in general, evaluating Boolean formulas, in a single forward pass.
- **Chain of thought** lifts this ceiling: with a number of intermediate decoding steps linear in input length, transformers can recognize all regular languages, and with polynomially many steps they can simulate polynomial-time computation (Merrill & Sabharwal, 2024; Feng et al., 2023).
- Linear-time **state-space models** such as Mamba (Gu & Dao, 2023) are also in $\mathsf{TC}^0$ under standard assumptions, so they share the same state-tracking limitation despite being recurrent ("The Illusion of State in State-Space Models", Merrill, Petty & Sabharwal, 2024). Mamba-2 (Dao & Gu, 2024) showed that selective SSMs and a form of masked linear attention are the same computation ("state space duality").

### In-context learning

Transformers trained on sequences of $(x_i, y_i)$ pairs from random linear functions learn to predict $y$ for a new query about as well as least squares (Garg et al., 2022). Constructions show that a single linear self-attention layer can implement one step of gradient descent on an in-context regression loss, and trained linear-attention models converge to such solutions (von Oswald et al., 2023; Ahn et al., 2023). For softmax transformers on natural tasks the picture is less settled: other mechanisms, including induction heads (Olsson et al., 2022) and compact **task or function vectors** in the model's activations (Hendel et al., 2023; Todd et al., 2024), have been identified.

### Diffusion and flow-matching theory

Denoising diffusion (Ho et al., 2020) trains a network to predict the noise added to data:

$$\min_{\theta}\ \mathbb{E}_{t,\,x_0,\,\varepsilon}\left[\left\lVert \varepsilon - \varepsilon_{\theta}(x_t, t)\right\rVert^{2}\right], \qquad x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1-\bar{\alpha}_t}\,\varepsilon.$$

This is **denoising score matching** in disguise: the optimal predictor satisfies $\varepsilon^{\star}(x_t,t) = -\sqrt{1-\bar\alpha_t}\,\nabla_{x}\log p_t(x_t)$, so the network learns the score of the noised data distribution, and sampling integrates a reverse-time SDE or its deterministic probability-flow ODE (Song et al., 2021). Chen et al. (2023, "Sampling is as easy as learning the score") proved that with an $L^2$-accurate score estimate, the sampler converges in total variation with complexity polynomial in dimension and without log-concavity assumptions on the data.

**Flow matching** (Lipman et al., 2023) and **rectified flow** (Liu et al., 2023) regress a velocity field directly. With the linear interpolation $x_t = (1-t)\,x_0 + t\,x_1$ between noise $x_0$ and data $x_1$,

$$\min_{\theta}\ \mathbb{E}_{t,\,x_0,\,x_1}\left[\left\lVert v_{\theta}(x_t, t) - (x_1 - x_0)\right\rVert^{2}\right],$$

whose minimizer is the marginal velocity field transporting noise to data. Diffusion with a Gaussian path is a special case; the straighter paths allow fewer sampling steps, and this objective is used by current image models such as Stable Diffusion 3 and FLUX (see [Generative Models](../../technology/ai/generative-models.html)).

### Mechanistic interpretability

The **superposition hypothesis** (Elhage et al., 2022) holds that networks represent more sparse features than they have neurons by assigning features to nearly orthogonal directions, which explains polysemantic neurons; toy models exhibit phase transitions between superposed and dedicated representations governed by feature sparsity and importance. **Sparse autoencoders** trained on activations recover many interpretable, monosemantic features (Bricken et al., 2023), and this scaled to production LLMs in 2024 (Templeton et al.; Gao et al.). 2025 work moved from features to **circuits**: replacement models built from transcoders produce attribution graphs that trace how features compose on a specific prompt. Theoretical questions, such as when sparse dictionary learning is identifiable and whether learned features are canonical, remain largely open.

### Is there a unified theory?

Each result above explains one phenomenon in one limit. An April 2026 position paper by Simon, Kunin, Atanasov and coauthors argues that they are converging on a "learning mechanics": a theory that predicts coarse quantities of training (loss curves, sharpness, feature scales, optimal hyperparameters) from first principles, as statistical mechanics predicts pressure without tracking molecules. The strongest evidence is where theory already gives usable numbers, such as hyperparameter transfer under μP and central flows. The largest gap is the data. Nearly every theorem assumes Gaussian or otherwise structureless inputs, while the behaviour of real networks depends on the structure of images and text, for which no agreed model exists.

## References

**Textbooks**

1. Shalev-Shwartz, S., & Ben-David, S. (2014). *Understanding Machine Learning: From Theory to Algorithms*. Cambridge University Press.
2. Mohri, M., Rostamizadeh, A., & Talwalkar, A. (2018). *Foundations of Machine Learning*, 2nd ed. MIT Press.
3. Bach, F. (2024). *Learning Theory from First Principles*. MIT Press.

**Papers**

4. Bartlett, P., Foster, D., & Telgarsky, M. (2017). "Spectrally-normalized margin bounds for neural networks." *NeurIPS*.
5. Zhang, C., et al. (2017). "Understanding deep learning requires rethinking generalization." *ICLR*.
6. Dziugaite, G. K., & Roy, D. M. (2017). "Computing nonvacuous generalization bounds for deep (stochastic) neural networks with many more parameters than training data." *UAI*.
7. Jacot, A., Gabriel, F., & Hongler, C. (2018). "Neural Tangent Kernel: Convergence and Generalization in Neural Networks." *NeurIPS*.
8. Mei, S., Montanari, A., & Nguyen, P.-M. (2018). "A mean field view of the landscape of two-layer neural networks." *PNAS*.
9. Soudry, D., et al. (2018). "The implicit bias of gradient descent on separable data." *JMLR*.
10. Belkin, M., Hsu, D., Ma, S., & Mandal, S. (2019). "Reconciling modern machine-learning practice and the classical bias–variance trade-off." *PNAS*.
11. Bartlett, P., Long, P., Lugosi, G., & Tsigler, A. (2020). "Benign overfitting in linear regression." *PNAS*.
12. Hastie, T., Montanari, A., Rosset, S., & Tibshirani, R. (2022). "Surprises in high-dimensional ridgeless least squares interpolation." *Annals of Statistics* 50(2).
13. Cohen, J., et al. (2021). "Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability." *ICLR*.
14. Yang, G., et al. (2022). "Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer." arXiv:2203.03466.
15. Hoffmann, J., et al. (2022). "Training Compute-Optimal Large Language Models." *NeurIPS*.
16. Power, A., et al. (2022). "Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets." arXiv:2201.02177.
17. Nanda, N., et al. (2023). "Progress measures for grokking via mechanistic interpretability." *ICLR*.
18. Merrill, W., & Sabharwal, A. (2023). "The Parallelism Tradeoff: Limitations of Log-Precision Transformers." *TACL*.
19. Merrill, W., & Sabharwal, A. (2024). "The Expressive Power of Transformers with Chain of Thought." *ICLR*.
20. Gu, A., & Dao, T. (2023). "Mamba: Linear-Time Sequence Modeling with Selective State Spaces." arXiv:2312.00752.
21. Chen, S., et al. (2023). "Sampling is as easy as learning the score." *ICLR*.
22. Lipman, Y., et al. (2023). "Flow Matching for Generative Modeling." *ICLR*.
23. Elhage, N., et al. (2022). "Toy Models of Superposition." Transformer Circuits Thread.
24. Kasimbeg, P., et al. (2025). "Accelerating Neural Network Training: An Analysis of the AlgoPerf Competition." *ICLR*.
25. Cohen, J., Damian, A., Talwalkar, A., Kolter, J. Z., & Lee, J. (2025). "Understanding Optimization in Deep Learning with Central Flows." *ICLR*. arXiv:2410.24206.
26. Besiroglu, T., et al. (2024). "Chinchilla Scaling: A replication attempt." arXiv:2404.10102.
27. Lotfi, S., et al. (2024). "Unlocking Tokens as Data Points for Generalization Bounds on Larger Language Models." *NeurIPS*. arXiv:2407.18158.
28. Rawal, D., & Zhivotovskiy, N. (2026). "Majority-of-Three is Optimal." arXiv:2606.13614.
29. Simon, J., et al. (2026). "There Will Be a Scientific Theory of Deep Learning." arXiv:2604.21691.

## See also

- [Deep Learning Theory](../../technology/ai/deep-learning-theory.html): the same questions with less formalism and more practice.
- [ML Foundations](../../technology/ai/ml-foundations.html): bias, variance and regularization from the beginning.
- [Information & Coding Theory](../information-coding-theory/): entropy, mutual information and the compression view of generalization.
- [Complexity Theory](../complexity-theory/): the circuit classes used in transformer expressivity results.
- [Statistical Mechanics](../../physics/statistical-mechanics/): partition functions and free energy, the physics behind Gibbs posteriors.
