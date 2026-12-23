---
layout: docs
title: "Computational Physics: Monte Carlo & Molecular Dynamics"
description: "Two ways to compute the behaviour of many particles: sampling configurations at random and following the motion, with honest error bars for both."
permalink: /docs/physics/computational-physics/monte-carlo-and-md.html
---

Monte Carlo (MC) and molecular dynamics (MD) are the two main ways to compute the properties of many-particle systems. **Monte Carlo** draws configurations at random from a probability distribution, usually the Boltzmann distribution $e^{-\beta E}$, and averages over them. **Molecular dynamics** integrates Newton's equations and averages along the resulting trajectory. By ergodicity both give the same equilibrium averages. They differ in what else they provide: MD gives real dynamics (diffusion, transport, time correlations), while MC can make unphysical moves (cluster flips, particle insertions, swaps between temperatures) that equilibrate much faster. This page covers the algorithms, and how to tell what error bar the answer deserves.

| | Monte Carlo | Molecular dynamics |
|---|---|---|
| Generates | A Markov chain of configurations | A deterministic (or stochastic) trajectory in time |
| Needs | Energies only | Forces (energy gradients) |
| Natural ensemble | Any: NVT, NPT, grand canonical, ... | NVE; NVT/NPT with thermostats and barostats |
| Dynamics | None (MC "time" is not physical) | Physical time evolution |
| Moves | Can be non-local and unphysical | Local, continuous |
| Typical use | Lattice models, phase equilibria, quantum ground states | Liquids, biomolecules, materials, transport |

## Monte Carlo integration

To estimate $I = \mathbb{E}_p[f] = \int f(x)\, p(x)\, dx$, draw $x_1, \dots, x_N$ independently from $p$ and average:

$$ \hat{I}_N = \frac{1}{N} \sum_{i=1}^{N} f(x_i), \qquad \sigma_{\hat{I}} = \frac{\sigma_f}{\sqrt{N}}, \qquad \sigma_f^2 = \mathrm{Var}_p[f]. $$

The error falls as $N^{-1/2}$ **in any number of dimensions**. A product quadrature rule with $m$ points per axis needs $m^d$ evaluations, and its error in terms of the total point count $N$ degrades as the dimension $d$ grows. Beyond a handful of dimensions, Monte Carlo is usually the only practical way to integrate (the [hub page](./#numerical-integration) shows the crossover). The cost is slow convergence: halving the error needs four times as many samples. Improving the method therefore means shrinking $\sigma_f$, not only increasing $N$.

### Variance reduction

**Importance sampling** draws from a proposal density $q$ and reweights:

$$ I = \int \frac{f(x)\, p(x)}{q(x)}\, q(x)\, dx \approx \frac{1}{N} \sum_{i=1}^{N} f(x_i)\, w(x_i), \qquad w = \frac{p}{q}, \quad x_i \sim q. $$

The variance is smallest when $q \propto \lvert f \rvert\, p$ (and zero if $f$ never changes sign), so a good proposal concentrates samples where the integrand is large. A poor $q$ whose tails are lighter than $p$'s can make the variance *infinite*. Always monitor the weight distribution. The effective sample size $(\sum w)^2 / \sum w^2$ is a standard diagnostic.

| Technique | Idea |
|---|---|
| Importance sampling | Sample where $\lvert f\rvert p$ is large; reweight |
| Control variates | Subtract a correlated function with known mean |
| Antithetic variates | Pair samples $x$ and $-x$ (or $1-u$) with negatively correlated errors |
| Stratified sampling | Split the domain and sample each stratum in proportion to its size times its standard deviation |
| Quasi-Monte Carlo | Low-discrepancy sequences (Sobol, Halton) reach close to $O(N^{-1})$ for smooth, moderate-dimensional integrands (`scipy.stats.qmc`) |

The example estimates the tail probability $P(X > 4)$ for a standard normal, which is about $3.2 \times 10^{-5}$. Plain MC sees only a handful of hits in $10^5$ draws. Shifting the proposal onto the tail cuts the error by more than two orders of magnitude.

```python
import numpy as np
from scipy import stats

rng = np.random.default_rng(seed=42)   # modern Generator API; avoid np.random.seed
n = 100_000
f = lambda x: (x > 4.0).astype(float)

x = rng.standard_normal(n)                       # plain MC
plain = f(x).mean(), f(x).std(ddof=1) / np.sqrt(n)

q = stats.norm(loc=4.0)                          # proposal centred on the tail
y = q.rvs(size=n, random_state=rng)
g = f(y) * stats.norm.pdf(y) / q.pdf(y)          # f * p / q
importance = g.mean(), g.std(ddof=1) / np.sqrt(n)

print(f"exact      {stats.norm.sf(4.0):.3e}")                        # 3.167e-05
print(f"plain MC   {plain[0]:.3e} +/- {plain[1]:.1e}")               # ~9e-05 +/- 3e-05
print(f"importance {importance[0]:.3e} +/- {importance[1]:.1e}")     # ~3.17e-05 +/- 2e-07
```

## Markov chain Monte Carlo

In statistical physics you cannot sample the Boltzmann distribution $\pi(x) = e^{-\beta E(x)}/Z$ directly, because the partition function $Z$ is unknown and the space is vast. **Markov chain Monte Carlo** (MCMC) instead builds a random walk whose **stationary distribution** is $\pi$. A sufficient condition is **detailed balance**,

$$ \pi(x)\, P(x \to y) = \pi(y)\, P(y \to x), $$

together with ergodicity, meaning every state can be reached. The **Metropolis–Hastings** algorithm splits each transition into a proposal $q(y \mid x)$ and an acceptance step:

$$ A(x \to y) = \min\!\left(1,\ \frac{\pi(y)\, q(x \mid y)}{\pi(x)\, q(y \mid x)}\right). $$

Only ratios of $\pi$ appear, so $Z$ cancels. For a symmetric proposal the $q$ terms cancel too, and for the Boltzmann distribution the rule becomes $A = \min(1, e^{-\beta \Delta E})$: downhill moves are always accepted, and uphill moves are accepted with just the right probability.

```mermaid
flowchart LR
    X["Current state x"] --> P["Propose y ~ q(y | x)"]
    P --> A["Compute acceptance<br/>A = min(1, ratio)"]
    A --> U{"u below A ?<br/>u ~ U(0,1)"}
    U -->|"accept"| Y["x := y"]
    U -->|"reject"| K["keep x<br/>(count it again)"]
    Y --> R["Record x"]
    K --> R
    R --> X
```

A rejected move still adds the *current* state to the chain again. Dropping rejected steps biases the result. Work with log-probabilities, because ratios of $e^{-\beta E}$ overflow and underflow quickly:

```python
import numpy as np

def metropolis(log_p, x0, n_steps, step, rng):
    """Random-walk Metropolis for an unnormalized log-density log_p."""
    x = np.asarray(x0, dtype=float)
    lp = log_p(x)
    chain = np.empty((n_steps, x.size))
    accepted = 0
    for i in range(n_steps):
        y = x + step * rng.standard_normal(x.shape)     # symmetric proposal
        lp_y = log_p(y)
        if np.log(rng.random()) < lp_y - lp:            # accept with min(1, p(y)/p(x))
            x, lp = y, lp_y
            accepted += 1
        chain[i] = x                                    # record even if rejected
    return chain, accepted / n_steps

# Bimodal target: 0.3 N(2, 1) + 0.7 N(-2, 1); exact mean = -0.8
log_p = lambda x: np.logaddexp(np.log(0.3) - 0.5 * np.sum((x - 2) ** 2),
                               np.log(0.7) - 0.5 * np.sum((x + 2) ** 2))
rng = np.random.default_rng(0)
chain, acc = metropolis(log_p, x0=[0.0], n_steps=50_000, step=2.5, rng=rng)
chain = chain[5_000:]                                   # discard burn-in
```

<figure class="fig">
<svg viewBox="0 0 720 385" role="img" aria-label="Three Metropolis traces of the two-peaked target with small, medium and large proposal widths">
  <path class="grid" d="M60 89.1H560"/>
  <text class="t2" x="53" y="93.1" text-anchor="end">−2</text>
  <path class="grid" d="M60 62.9H560"/>
  <text class="t2" x="53" y="66.9" text-anchor="end">2</text>
  <path class="axis" d="M60 40V112H560"/>
  <path class="s1" d="M60 76L60.5 76L60.5 75.2L61.5 75.4L62 75L62 74.5L62.5 74.5L62.5 73.5L63 73.5L63 73L64 73.3L64 72.7L65 72.8L65 73.4L66 73.2L66 74.4L67 74.7L67 75.7L67.5 75.7L67.5 75.1L68.5 75.6L69 74.8L70.5 74.7L70.5 74L71.5 74.4L71.5 75.5L72.5 75.5L72.5 74.6L73.5 74.2L74 73.2L74.5 73.2L74.5 74.3L76 74.8L77.5 73.9L77.5 73.1L78.5 73.3L78.5 72.4L79 72.4L79 73.5L80 73.2L80.5 74.6L81 74.6L81 73.8L82.5 73.8L82.5 72.5L83.5 72.9L83.5 71.8L84 71.8L84 72.3L85 72.3L85 72.8L87.5 72.9L88 70.6L89 70.9L89 70.1L89.5 70.1L89.5 70.6L90 70.6L90 70.2L92 70.3L92.5 70.5L92.5 71.9L93 71.9L93 71.4L94 71L94.5 69.5L95 69.5L95 70L96 70.6L97 70.5L97 71.7L98 71.6L98 71.2L99 71.7L99 71.2L99.5 71.2L99.5 69.8L100.5 69.5L100.5 69.2L101.5 69L101.5 70L102 70L102 69.3L103 69.2L103.5 68.6L105 68.6L106 68L106 67.4L108 68.7L108 69.2L109.5 69.2L109.5 68L110 67.7L110.5 67.7L110.5 68.6L111 68.6L111 68L113 67.5L113.5 66.6L114.5 67.3L114.5 66.2L115.5 66.8L117 66.7L117 67.1L117.5 67.1L117.5 68.1L118 68.1L118 67.6L120.5 67.9L121 67.6L121 68.5L122 68.7L122 68L123 68.3L123 67.7L123.5 67.7L123.5 67L124.5 66.5L124.5 66L125 66L125 67.3L125.5 67.3L125.5 66.9L126.5 66.7L126.5 65.7L127 65.4L129 64.7L129 66L129.5 66L131 65.4L131 64.6L131.5 64.4L132.5 65.1L132.5 64.1L134.5 65.1L134.5 66.1L135 66.4L137 66.2L137 67.1L138 67.3L138 68.4L139 68.1L139 67.1L140 67L140 67.5L141 67.5L141 66.9L141.5 66.9L141.5 67.4L142 67.4L142 65.7L142.5 65.7L142.5 67.5L143 67.5L143 68.1L144 68.2L144 67.6L145.5 67.3L146 66.9L146 66.1L146.5 66.1L147.5 66.5L147.5 68.3L148 68.3L148.5 67.3L150 67.2L150.5 65.2L151 65.2L151 66.6L152.5 66.7L152.5 67.7L153.5 68L154.5 67.5L154.5 67L155.5 67.3L155.5 66.2L156 66.2L156 65.5L157 65.9L158 65.4L158 65.8L158.5 65.8L158.5 64.8L161.5 63.5L161.5 63.1L162 63.1L162 63.6L163.5 63.8L164 62L167 62.1L167 63L168 63L168 62.5L168.5 62.5L168.5 63.5L169.5 64.1L170 64.1L170 63.2L170.5 63.2L170.5 63.7L171 63.7L171 64.7L171.5 64.7L171.5 64.1L172.5 64.4L172.5 63.7L174.5 63.9L174.5 62.8L175.5 62.9L175.5 64.1L176.5 64.8L176.5 64.4L177.5 64.5L177.5 64L178.5 64.5L179 63.4L180 63.3L180 62.8L181 62.7L181 63.5L181.5 63.8L183 63.6L183 63L184 62.7L185 62.8L185 63.6L186.5 63L186.5 63.6L187.5 63.4L187.5 63.9L188 63.9L188.5 62.7L189 62.7L190 62.8L190 63.6L191 64.1L191 65.2L192.5 64.1L192.5 65.2L193 65.5L193.5 65.5L193.5 64.7L194.5 64.7L194.5 65.4L195.5 65.9L196 65.7L196 65L196.5 65L197 65.4L197 66.3L197.5 66.3L198 64.9L199.5 65.3L199.5 64.4L200.5 64.8L200.5 64.4L201.5 64.3L201.5 65.4L202.5 65.3L202.5 66.1L203.5 66.7L203.5 67.4L204 67.4L204 66.3L204.5 66.3L204.5 65.5L205 65.5L205 66.2L206 66.8L206 67.6L207 67.2L207 66.7L208 67.2L208 68.4L208.5 68.4L208.5 69.5L209 69.5L209 70.7L210 70.4L210 70.8L210.5 70.8L211.5 70.3L211.5 71.1L212 71.1L212.5 70.9L212.5 69.8L213 69.8L213 70.5L214 70.4L214 69.4L215 69.2L215 68.4L216 68.4L216 67.6L217.5 67.7L217.5 66.6L218.5 66.7L218.5 65.9L220 65.6L220.5 66.1L222 66.2L222 64.7L223 64.5L223 65.9L223.5 65.9L223.5 66.7L224 66.7L224 65.1L224.5 65.1L224.5 64.3L225 64.3L225 63.2L225.5 63.2L225.5 64.7L226 64.7L226.5 64.6L226.5 63.9L227 63.9L227 63.1L228 63.6L229 62L231 62.3L231 61.8L231.5 61.8L231.5 60.7L232.5 61.5L232.5 60.4L233 60.4L233 61L234 61.4L234 60.4L235.5 60.3L235.5 59.8L237 59.4L237 58.1L237.5 58.1L238 59.4L239 59.2L239 59.7L240.5 60.5L241 58.2L242.5 58L243 56.6L243.5 56.6L243.5 57.3L244.5 57.4L245 57.4L245 56.7L246.5 56.8L246.5 57.7L247 57.7L247.5 58.8L248.5 58.3L249 59L250.5 59.2L251 59L251 58L251.5 58L251.5 58.3L253.5 58.4L254 59.8L255.5 59L256 60.5L256.5 60.5L256.5 61.4L257.5 61.8L257.5 60.2L258 60.2L258 61L258.5 61L258.5 60.3L259 60.3L259 61.2L259.5 61.2L259.5 60.5L260.5 61L260.5 60.2L261.5 60.5L261.5 59L262 59L262 58.4L263 57.8L263.5 57.8L263.5 58.7L264 58.9L265 58.5L265 59.1L266 59.1L266 59.7L267 59.4L267 58L269.5 58L269.5 58.7L270 58.7L270 58.1L271 57.8L271 56.1L271.5 56.1L271.5 55.4L272.5 55.4L272.5 54.7L274 54.4L274 53.7L274.5 53.7L274.5 54.8L275 54.8L275 56L278.5 55.6L278.5 55L280 54.5L280 53L282 52.2L282 53.2L282.5 53.2L283 54.7L284 54.8L284 54.4L284.5 54.4L284.5 53.4L285 53.4L285 54.8L286 55L286 53.6L287 53.6L287 53L287.5 53L287.5 51.4L288.5 51.7L288.5 52.6L289.5 52.7L290 52.4L290.5 51L292 50.9L292 52.3L293 52.3L293 53.2L293.5 53.2L294 54.2L295.5 53.1L296 53.1L296 54L296.5 54L297 53.9L297 53L297.5 53L298 52L299.5 52.7L300 52.4L300 51.6L301.5 51.3L301.5 50.4L303 51.1L303 52.1L304 52.7L304 53.9L305.5 54L305.5 53.7L307 53.2L307.5 54.7L308.5 54.5L308.5 55.8L309 55.8L309.5 56.6L310.5 56.7L310.5 57.3L311.5 57.2L311.5 55.7L313 55.9L313.5 55.2L314 55.2L314 56.5L314.5 56.5L314.5 55L315 55L315.5 55L315.5 55.8L316 55.8L316 57.7L316.5 57.7L316.5 57.1L317.5 56.6L317.5 55L318 55L318 55.9L318.5 55.9L318.5 55L319.5 54.3L319.5 55.1L321 55.4L321 56.1L322 55.7L322 56.7L323.5 56.7L323.5 56.3L325 55.9L325 57.3L327 57.7L327.5 57.7L327.5 56.5L328.5 56.7L329.5 55.8L330 55.8L330 56.4L330.5 56.7L331.5 56.5L331.5 56.9L332 56.9L332 56.5L334 56.2L334 57.1L336 57.5L336 57.9L337 58.3L338 57.7L338 58.3L339 58.7L339 59.5L340 59L340 59.6L341 59.6L341 59L341.5 59L341.5 59.9L342 59.9L342.5 59.5L343.5 59.7L343.5 59L344 59L344 61L345.5 60.8L345.5 59.9L346 59.9L346.5 58.7L347.5 59.1L349.5 58.4L350.5 58.9L350.5 59.3L352 59.3L352.5 61L354 60.7L354 61.5L355 61.9L355.5 61.9L355.5 61L356 61L356 59.9L357.5 60.3L358 59.4L358.5 59.4L358.5 58.3L359 58.3L359 59.1L359.5 59.4L360.5 59.1L361.5 59.5L361.5 60.7L362 60.7L362 61.6L363 62.1L363 62.7L364 62.9L364 61.3L364.5 61.3L365 62.4L366 62.6L366.5 64.4L368 63.9L368 63.3L368.5 63.1L369.5 63.3L369.5 62.9L370 62.9L370 63.5L371 62.9L371 64.4L371.5 64.4L371.5 63.1L372.5 63.4L372.5 63.1L373.5 63.1L373.5 62.6L374 62.6L374 63.5L376 62.6L376 63.5L376.5 63.5L376.5 62.6L377.5 62.6L377.5 61.7L378.5 61.5L379 62.5L380 62.6L380 64L381.5 64.1L381.5 63.6L382 63.6L382 64.2L383 64.4L383 65.4L383.5 65.4L383.5 66L385 66.3L385.5 67.5L386.5 67.5L386.5 68.4L387 68.4L387 67.4L388 67.5L388 69.2L388.5 69.2L388.5 68.5L390 68.4L390 67.9L391 67.6L391.5 66.2L393.5 66.5L393.5 67.2L394.5 67.2L394.5 67.7L395.5 67.2L396.5 67.8L397 67.8L397 67.3L398.5 67.4L399 66.1L399.5 66.1L399.5 66.6L400.5 66.4L400.5 65.7L402 65.7L402.5 66.6L403.5 66.6L403.5 65.1L405 64.7L405 64L405.5 64L405.5 64.8L406 65.1L406.5 64.7L407.5 64.9L408 62.9L408.5 62.9L408.5 63.9L409.5 63.7L410 65.2L410.5 65.2L410.5 65.9L411.5 66.5L412 66.5L412 65.7L413 65.1L414 64.9L414 65.6L415 65.9L415 65.3L416.5 64.6L416.5 65.6L417.5 65.3L418 67.3L418.5 67.3L418.5 66.9L419.5 67.1L419.5 66.4L420 66.4L420 67.5L420.5 67.5L420.5 67.1L421 67.1L421 66.1L421.5 66.1L421.5 65L422.5 64.9L422.5 63.7L423 63.7L423 65.7L423.5 65.7L424 66.6L425 66.2L425 66.8L425.5 66.8L426.5 66.1L426.5 64.8L427.5 64.6L427.5 65.2L428.5 65L428.5 64.1L429.5 64.8L429.5 64.3L430.5 64.1L430.5 63.3L432 62.4L432.5 60.9L433.5 61.5L433.5 61L435 60.5L435 59.4L436 59.3L436.5 60.9L437 60.9L437 60.2L438 60.5L440 59.9L440 58.7L440.5 58.7L440.5 58.2L442.5 59.4L442.5 58.6L443 58.6L443.5 57.3L445.5 56.6L445.5 57.3L446.5 57L447.5 57.6L447.5 58.3L448.5 58.4L449 59.7L450 60L450 60.7L450.5 60.4L451.5 60.7L452 60.6L452 59.6L453.5 59.5L453.5 59.1L455.5 58.9L458 59.4L458 58.4L459 58.2L459 57.8L460 57.8L460 56.5L460.5 56.5L460.5 55.8L461 55.8L461 57L462 57L462.5 58.9L464 59.6L465 59.2L465 58.3L466 58.5L466 57.4L467.5 57.3L468 56.3L469 56.3L469 57.7L470 57.7L470 58.1L470.5 58.1L471 57L472 57.1L472 56.4L472.5 56.4L473 56.7L473 57.5L474.5 57.4L475 58.7L475.5 58.7L475.5 59.7L476 59.7L476 58.7L477 58.4L477 57.2L477.5 57.2L477.5 58.1L478 58.4L479.5 58.3L479.5 59.3L481 59.8L481 60.7L482 61.2L482 62.2L483.5 62.6L483.5 63L484.5 62.8L484.5 61.7L485.5 61.7L485.5 61.1L486 61.1L486 62.2L487 61.8L487 61L487.5 61L487.5 62L488 62L488 60.9L488.5 60.9L488.5 61.8L489 61.8L489 61L490.5 61.1L490.5 59.8L491 59.8L491 58.9L491.5 58.6L492 58.6L493 60.2L495.5 60.1L496 61.4L496.5 61.4L496.5 60.6L497 60.5L497.5 60.5L497.5 61.2L498.5 61L498.5 60.2L499.5 59.9L499.5 60.6L500.5 60.9L500.5 61.9L501.5 62.3L501.5 63L502 63L502 64.2L503.5 64.9L503.5 65.9L504.5 65.8L504.5 65.3L505.5 65.8L505.5 65.1L506.5 65.8L506.5 65.2L507 65.2L507 66.9L507.5 66.9L509.5 65.3L510.5 65.6L510.5 66.6L511 66.6L511 65.9L512 66.4L512 65.4L512.5 65.4L512.5 66L513.5 66L513.5 66.7L514.5 66.3L514.5 67.4L516.5 67.8L516.5 69.6L517 69.6L517 70.7L518.5 70.6L518.5 69.1L519.5 69.3L519.5 70.2L520.5 70L521 68.6L521.5 68.6L521.5 70.3L523 70.5L523 70.1L523.5 70.1L523.5 71.4L524 71.4L524 70.5L524.5 70.5L525 71.9L526.5 71.8L526.5 72.6L527 72.6L527 72L527.5 71.7L528.5 71.9L529.5 71.4L529.5 70.9L531 70.5L531 69.6L532 69.2L532 68.5L533 69L534 68.7L534 69.1L535 68.8L535 67.1L536 67.2L536 66.3L536.5 66.3L536.5 67.5L537.5 67.4L537.5 68.7L539 69L539.5 67.5L541 68.1L541 67.2L541.5 67.2L541.5 68.3L542 68.3L542 67.2L542.5 67.2L542.5 66.3L543 66.3L543 66.8L543.5 66.8L543.5 68.5L544.5 68.1L544.5 69.4L545.5 69.3L545.5 67.6L546 67.6L546 68.5L547 68.4L547 69.4L548 69.8L548.5 69.8L549 68.6L549.5 68.6L549.5 69.2L550.5 68.7L552 69.2L552.5 68.9L552.5 67.9L553.5 68.3L553.5 69.3L554 69.3L554 67.5L555 67.1L555.5 65.9L557 66.1L557 64.7L557.5 64.7L557.5 65.7L558.5 65.6L558.5 65.1L559 65.1L559 66.9L560 66.7"/>
  <text class="th" x="60" y="30" text-anchor="start">proposal width 0.1</text>
  <text x="578" y="66" text-anchor="start">97% accepted</text>
  <text class="t2" x="578" y="88" text-anchor="start">τ ≈ 2900 steps</text>
  <path class="grid" d="M60 197.1H560"/>
  <text class="t2" x="53" y="201.1" text-anchor="end">−2</text>
  <path class="grid" d="M60 170.9H560"/>
  <text class="t2" x="53" y="174.9" text-anchor="end">2</text>
  <path class="axis" d="M60 148V220H560"/>
  <path class="s1" d="M60 183.4L60.5 183.4L60.5 163.4L61 163.4L61 168.3L61.5 168.3L61.5 159L63.5 159L63.5 165.2L64.5 165.2L64.5 167.7L65 167.7L65 181.9L65.5 181.9L65.5 175.4L66 175.4L66 206.9L67.5 206.9L67.5 192.2L68.5 192.2L69 171.5L69.5 171.5L69.5 174.9L70 174.9L70 169.2L71.5 169.2L71.5 197.6L73 197.6L73 187.3L73.5 187.3L73.5 171.7L74 171.7L74 161.6L74.5 161.6L74.5 190.6L75 190.6L75 194.7L75.5 194.7L75.5 201.9L76 201.9L76 196.2L77.5 196.2L77.5 178.5L78 178.5L78 181.4L78.5 181.4L78.5 160.8L79 160.8L79 186.5L79.5 186.5L79.5 178.9L80 178.9L80 195.4L81.5 195.4L81.5 200.3L82 200.3L82 196.3L84 196.3L84 208.6L85.5 208.8L85.5 203.8L86 203.8L86 207.4L87 207.4L87 210.5L87.5 210.5L87.5 188.7L88.5 188.7L88.5 196.2L89.5 196.2L89.5 209.7L90 209.7L90 199.9L90.5 199.9L90.5 204.3L91 204.3L91 201.2L93.5 200.8L93.5 191.4L94.5 191.4L94.5 174.7L95 174.7L95.5 194.1L97.5 194.1L97.5 190.4L98.5 190.4L98.5 202.3L99 202.3L99 189.9L101 189.9L101 186.6L101.5 186.6L101.5 211.2L102 211.2L102 192.6L102.5 192.6L102.5 190.5L104 190.5L104 189L104.5 189L104.5 191.7L106.5 191.7L106.5 203.7L108.5 203.7L108.5 203L110 202.9L110 195L111.5 195L111.5 190.8L112 190.8L112 189.4L112.5 189.4L112.5 183.9L113 183.9L113.5 160.6L114 160.6L114 178.5L115 178.5L115.5 194.4L116 194.4L116 192.9L116.5 192.9L116.5 189.8L117 189.8L117 201.2L118 201.2L118 187.7L119 188.1L119 192.4L120 192.4L120 199.4L120.5 199.4L120.5 190L121.5 190L121.5 193.5L122.5 193.5L122.5 200.3L124 200.3L124 188.2L125.5 188.2L125.5 178.3L126 178.3L126 172.2L127 172.2L127 164L129 164L129 195.1L129.5 195.1L129.5 190.8L130 190.8L130 188.1L130.5 188.1L130.5 180.4L131 180.4L131 161.1L132 161.1L132 178.4L133 178.4L133 183.1L133.5 183.1L134 201.8L135.5 201.8L135.5 205.5L136 205.5L136 203L136.5 203L136.5 196.5L137.5 196.5L137.5 201.6L138.5 201.6L138.5 194.1L139.5 194.1L139.5 191.2L140 191.2L140 203.7L141 204.3L141 190.5L141.5 190.5L141.5 202.9L144.5 202.9L144.5 199.8L145 199.8L145 194.3L146.5 194.3L146.5 195.5L147 195.5L147 204.8L148 204.8L148 195.5L149 195.5L149 189.5L149.5 189.5L149.5 193.3L150.5 193.3L150.5 169.9L151 169.9L151 205.9L152 205.4L152 207.5L153.5 207.5L154 194.8L155 194.8L155 203.8L157 203.8L157 201.8L157.5 201.8L157.5 191.7L158 191.7L158 201.5L159 201.5L159 194.3L160 194.3L160 188.3L160.5 188.3L161 176.4L161.5 176.4L161.5 167.5L162.5 167.5L162.5 171.3L163 171.3L163 172L164.5 172L164.5 173.7L165 173.7L165 178.3L165.5 178.3L165.5 176.5L166.5 177.1L166.5 174.4L167 174.4L167 195.1L167.5 195.1L167.5 196.4L169.5 196.4L169.5 199.3L172 199.3L172 206.4L172.5 206.4L172.5 189.3L173 189.3L173 196.8L173.5 196.8L173.5 189.4L174 189.4L174 194.5L174.5 194.5L174.5 166.8L175 166.8L175 170L175.5 170L175.5 200.9L176.5 200.9L176.5 189.1L177 189.1L177 192.3L177.5 192.3L177.5 180.6L178 180.6L178 192.5L179.5 192.5L179.5 188.8L180.5 188.8L180.5 187.2L181 187.2L181 207.6L182.5 207.6L182.5 202.4L183 202.4L183 185.2L184 185.2L184 190.5L185.5 190.5L185.5 178.5L186 178.5L186 174.5L186.5 174.5L186.5 191.1L187.5 191.1L187.5 203.3L188 203.3L188.5 173.5L189 173.5L189 175.3L190 175.9L190 196.4L193 196.4L193 203.9L193.5 203.9L193.5 185.6L194 185.6L194 186L194.5 186L194.5 201.5L195.5 201.5L195.5 195.9L199 195.9L199 202L200.5 202L200.5 192.2L201 192.2L201 189.7L202.5 189.7L202.5 211.6L204 211.6L204.5 163L205 163L205.5 197.4L207 197.4L207 184.6L207.5 184.6L207.5 197.5L209.5 197.5L209.5 191L210 191L210 200.8L210.5 200.8L210.5 199L212 199L212 193.3L212.5 193.3L212.5 166.9L213 166.9L213 182.5L213.5 182.5L213.5 181.6L214.5 181.6L214.5 176.3L215.5 176.3L215.5 199.2L216.5 199.2L216.5 196.8L217 196.8L217 199.8L217.5 199.8L217.5 173.1L218 173.1L218 175.1L219 175.1L219 175.7L219.5 175.7L219.5 167L220 167L220 174.6L221 174.6L221 176.2L222.5 176.7L222.5 171.7L223 171.7L223 205.7L224 205.7L224 165.8L225.5 165.8L225.5 203.6L226 203.6L226 200.6L228 200.6L228.5 172.7L230 172.7L230 168.8L230.5 168.8L230.5 173.3L232 173.3L232 191.9L234 191.9L234 166.4L235 166.4L235 167.4L236 167.4L236 165.7L238 165.7L238 180.4L238.5 180.4L238.5 175L239 175L239.5 197.2L241.5 197.2L241.5 199.7L242 199.7L242 192.3L243.5 192.3L243.5 209.6L244 209.6L244 206.7L244.5 206.7L244.5 211.9L245 211.9L245 195.8L245.5 195.8L245.5 194.5L246 194.5L246 197.3L248 197.3L248 185.2L248.5 185.2L249 203.9L249.5 203.9L249.5 201.8L250.5 201.8L250.5 198.3L251 198.3L251 171.9L252 171.9L252 168.3L252.5 168.3L252.5 177.8L253 177.8L253 174.8L253.5 174.8L253.5 189.5L254.5 189.5L255 169.9L255.5 169.9L256 206.5L257.5 206.5L257.5 165.9L258 165.9L258 186.4L258.5 186.4L258.5 167.3L259 167.3L259 191.5L259.5 191.5L259.5 173L260 173L260 186.2L260.5 186.2L260.5 166.5L261 166.5L261 172.8L263 172.8L263 168.3L263.5 168.3L263.5 189.9L264 189.9L264 195.7L265.5 195.7L265.5 197.7L267 197.7L267 162.5L267.5 162.5L267.5 165.6L268.5 165.6L268.5 174L269 174L269 170.7L269.5 170.7L269.5 189.1L270 189.1L270 173.2L270.5 173.2L270.5 165.1L272 165.1L272 164.3L273.5 164.3L273.5 162.8L274.5 162.8L274.5 190.9L275.5 190.9L275.5 190.5L276.5 190.5L276.5 186.1L277.5 186.1L277.5 182.2L278 182.2L278 183L278.5 183L278.5 166L279.5 166L279.5 161.9L280.5 161.9L280.5 157.6L282 157.6L282.5 202L283.5 202L283.5 202.8L284 202.8L284 193.2L284.5 193.2L284.5 170L285 170L285 204L285.5 204L285.5 208.3L286 208.3L286 173.1L288.5 173.1L288.5 195.3L289 195.3L289 196.9L289.5 196.9L289.5 190.7L290 190.7L290 169L291.5 169L291.5 168L292 168L292 203.5L292.5 203.5L292.5 202.2L295 202.2L295 189.8L296.5 189.8L296.5 188.1L297 188.1L297 164.6L298.5 164.6L298.5 170.7L299.5 170.7L299.5 164L300.5 164L300.5 166.8L302.5 166.8L302.5 170.8L303 170.8L303 195.5L304.5 195.5L304.5 197.8L306 197.8L306 194.4L309.5 194.4L309.5 204.2L310 204.2L310 206.9L311 206.9L311 205.6L311.5 205.6L311.5 168.4L312.5 168.4L312.5 174.3L313 174.3L313 164.9L314 164.9L314 195.7L315 195.7L315 196.6L318.5 196.6L318.5 173.2L319.5 173.2L319.5 192.6L320.5 192.6L320.5 199.8L321.5 199.8L321.5 190.3L322 190.3L322 213.8L323 213.5L323 213.9L323.5 213.9L323.5 204.1L324 204.1L324 200.5L324.5 200.5L324.5 194L325.5 194L325.5 198.3L326 198.3L326 201L326.5 201L326.5 197.5L328 197.5L328 203.1L328.5 203.1L328.5 196.9L329.5 196.9L329.5 192L330 192L330 208.6L331 208.6L331 203.9L332 203.9L332 192L333.5 192L333.5 188.5L334 188.5L334 210.8L335.5 210.8L335.5 199.4L336 199.4L336 209.4L337.5 209.4L337.5 193.7L341 193.7L341 180L341.5 180L341.5 201.5L342 201.5L342.5 191.6L343 191.6L343 196.9L344.5 196.9L344.5 191.1L346.5 191.1L346.5 177.2L347 177.2L347 185.8L347.5 185.8L347.5 179L348 179L348 181L348.5 181L348.5 177.2L349 177.2L349 168.3L349.5 168.3L349.5 172.9L351 172.9L351.5 172.6L351.5 171.5L352 171.5L352 189.6L353 189.6L353.5 183.5L354 183.5L354 203.1L354.5 203.1L354.5 209.2L355 209.2L355 212.3L355.5 212.3L355.5 190.4L356.5 190.4L356.5 200.5L357.5 200.5L357.5 193.1L358 193.1L358 178.3L359 178.3L359 198.8L360 198.8L360 192.6L360.5 192.6L361 203L363.5 203L363.5 206.8L364 206.8L364 166.6L364.5 166.6L364.5 177.4L365 177.4L365 195.1L365.5 195.1L365.5 199.4L367 199.4L367 193.6L369 193.6L369 198.7L369.5 198.7L369.5 188.8L370 188.8L370 203.5L370.5 203.5L370.5 189.9L372 189.9L372 199.3L372.5 199.3L372.5 191.2L373 191.2L373 190.7L374.5 190.7L374.5 186.5L375.5 186.5L375.5 177.8L376 177.8L376 200.1L377 200.1L377 200.8L378 200.8L378 195.5L378.5 195.5L378.5 208.1L380.5 208.1L380.5 202.9L381.5 202.9L381.5 191.9L382 191.9L382 205.3L384 205.3L384 207.2L386 207.2L386 208.1L387 208.1L387 181.9L387.5 181.9L387.5 185.1L388.5 185.1L388.5 166.1L389 166.1L389 196.6L389.5 196.6L389.5 195.6L391 195.6L391 177.6L392.5 177.6L392.5 192.2L393 192.2L393 194.7L394 194.7L394 193.3L394.5 193.3L394.5 206.2L395 206.2L395 193.8L395.5 193.8L395.5 195.8L396 195.8L396 200.6L398 200.6L398 196.6L400 196.6L400 191.4L400.5 191.4L400.5 172.6L401 172.6L401 174.2L401.5 174.2L401.5 203.9L403.5 203.8L403.5 167.5L405.5 167.5L405.5 187.6L406 187.6L406 194L406.5 194L406.5 184.9L407 184.9L407 189.6L408 189.6L408 166.1L408.5 166.1L408.5 192.4L409 192.4L409 187L409.5 187L409.5 204.8L411.5 204.8L411.5 209.6L412 209.6L412 187.9L412.5 187.9L412.5 178.1L413 178.1L413 172.7L413.5 172.7L413.5 169.8L414.5 169.8L414.5 177.5L415 177.5L415 162.6L416.5 162.6L416.5 186.7L418 186.7L418 206.1L418.5 206.1L418.5 195.9L419 195.9L419 201.7L420.5 201.7L420.5 191.8L421 191.8L421 168.3L424 168.3L424 176L424.5 176L424.5 165.5L425 165.5L425 180.9L425.5 180.9L425.5 174.1L427 174.1L427 167.9L429 167.9L429 185.4L429.5 185.4L429.5 171.6L430 171.6L430 165.8L433 165.8L433 180.9L433.5 180.9L433.5 169.8L434 169.8L434 166.9L436 166.9L436.5 207.5L437 207.5L437 190.3L437.5 190.3L437.5 198.1L438 198.1L438 195.8L439 195.8L439 190.1L439.5 190.1L439.5 189.5L440.5 189.5L440.5 176.4L441.5 176.4L442 199.7L443.5 199.7L443.5 185.6L444.5 185.6L444.5 172.1L445 172.1L445 168.4L445.5 168.4L445.5 187.4L446.5 187.4L447 200.3L448 200.3L448 201.8L449.5 201.8L449.5 209.3L450.5 209.3L450.5 201.2L451.5 201.2L451.5 198.6L452.5 198.6L452.5 192.1L453 192.1L453 196.4L455 196.4L455 192.2L455.5 192.2L455.5 193.3L456 193.3L456 199.7L456.5 199.7L456.5 204.7L457 204.7L457 197L458.5 197L458.5 190L460.5 190L460.5 171L461 171L461 201L463.5 201L463.5 199.8L464.5 199.8L464.5 189.6L465 189.6L465 166.6L465.5 166.6L465.5 172.2L466.5 172.2L466.5 168.6L468.5 168.6L468.5 170.1L469 170.1L469 203.7L471 203.7L471 192.2L471.5 192.2L471.5 195.1L472 195.1L472 177.9L472.5 177.9L472.5 185L473 185L473 206L473.5 206L473.5 197.7L474 197.7L474 201.1L476 201.1L476 177.2L476.5 177.2L476.5 168.5L477.5 168.5L477.5 190L478 190L478 197.1L478.5 197.1L479 194.6L480 194.6L480 197.9L482.5 197.9L482.5 205L484 205L484 200.8L485 200.8L485 199.3L488 199.3L488 171.3L488.5 171.3L488.5 193.9L489.5 193.9L489.5 200.4L490 200.4L490 196.3L493 196.3L493 206.5L494 206.5L494 205.5L495 205.5L495 201.7L497 201.7L497 198.9L498 198.9L498 194.3L499 194.3L499 184.9L499.5 184.9L499.5 203.4L502.5 203.4L502.5 206.8L504 206.8L504 204.6L504.5 204.6L504.5 191.2L505 191.2L505 204.7L506.5 204.7L506.5 190.1L508.5 190.1L508.5 179.8L509 179.8L509 174.5L509.5 174.5L509.5 166.1L510 166.1L510 173L510.5 173L510.5 197.7L513 197.7L513 196.9L514 196.9L514 188.8L515 188.8L515 190.3L515.5 190.3L515.5 197.8L516 197.8L516 196.9L517.5 196.9L517.5 192.8L518 192.8L518 194.3L519 194.3L519 199.9L520 199.9L520 195L521 195L521 175.5L522 175.5L522 177.5L523 177.5L523 167.6L523.5 167.6L523.5 199.8L526 199.8L526 195.8L528 195.8L528 200.4L528.5 200.4L529 187L529.5 187L529.5 174.5L530 174.5L530 167.6L532.5 167.6L532.5 177.1L533 177.1L533 178.7L533.5 178.7L533.5 171.5L534.5 171.5L534.5 164L535.5 164L535.5 165.5L536.5 165.5L536.5 194.3L537 194.3L537 193.6L538 193.6L538 196.2L538.5 196.2L538.5 201L540 201L540 207.7L542 207.7L542.5 158L543 158L543 169.7L544 169.7L544 159.5L544.5 159.5L544.5 192.9L545 192.9L545 188.9L547.5 188.9L547.5 195.6L548 195.6L548 197.8L550.5 197.8L550.5 194.1L551 194.1L551 198L551.5 198L551.5 207.1L552 207.1L552 199.4L552.5 199.4L552.5 175.6L553.5 175.6L553.5 202L554.5 202L554.5 192.1L555 192.1L555 176.8L555.5 176.8L555.5 164.1L556 164.1L556 169.2L556.5 169.2L556.5 168.2L557.5 168.2L557.5 194L558 194L558 192.4L558.5 192.4L558.5 178.8L559.5 178.8L559.5 172.8L560 172.8"/>
  <text class="th" x="60" y="138" text-anchor="start">proposal width 2.5</text>
  <text x="578" y="174" text-anchor="start">55% accepted</text>
  <text class="t2" x="578" y="196" text-anchor="start">τ ≈ 8 steps</text>
  <path class="grid" d="M60 305.1H560"/>
  <text class="t2" x="53" y="309.1" text-anchor="end">−2</text>
  <path class="grid" d="M60 278.9H560"/>
  <text class="t2" x="53" y="282.9" text-anchor="end">2</text>
  <path class="grid" d="M60 256V328"/>
  <text class="t2" x="60" y="345" text-anchor="middle">0</text>
  <path class="grid" d="M310 256V328"/>
  <text class="t2" x="310" y="345" text-anchor="middle">500</text>
  <path class="grid" d="M560 256V328"/>
  <text class="t2" x="560" y="345" text-anchor="middle">1000</text>
  <path class="axis" d="M60 256V328H560"/>
  <text class="t2" x="310" y="364" text-anchor="middle">step</text>
  <path class="s1" d="M60 283L84.5 283L84.5 287.4L91.5 287.4L91.5 281.6L108.5 281.6L108.5 270L109 270L109 267.8L118.5 267.8L118.5 274.4L140.5 274.4L140.5 283.6L146.5 283.6L146.5 304L151.5 304L151.5 296.7L163 296.7L163 307.9L165.5 307.9L165.5 278.6L166 278.6L166 288.9L167.5 288.9L167.5 309.4L194 309.4L194 315.8L201 315.8L201 275L218 275L218 306.9L236 306.9L236 279.4L241.5 279.4L241.5 319.4L244 319.4L244 273.7L265.5 273.7L265.5 305.3L275.5 305.3L275.5 299.8L278 299.8L278 312.9L291.5 312.9L291.5 297.9L292.5 297.9L292.5 276L304.5 276L304.5 312.4L322.5 312.4L322.5 307.8L351 307.8L351 302.1L373 302.1L373 295.5L377 295.5L377 307.4L403 307.4L403 305L454 305L454 300.5L454.5 300.5L454.5 303.9L478.5 303.9L478.5 284L515 284L515 308.6L537 308.4L537 297.6L556.5 297.6L556.5 282.7L560 282.7"/>
  <text class="th" x="60" y="246" text-anchor="start">proposal width 40</text>
  <text x="578" y="282" text-anchor="start">6% accepted</text>
  <text class="t2" x="578" y="304" text-anchor="start">τ ≈ 35 steps</text>
</svg>
<figcaption>The sampler from the listing on the same two-peaked target, first 1,000 steps, with three proposal widths. Tiny steps are almost always accepted and get nowhere: in 1,000 steps this chain never reaches the larger peak at −2. Huge steps are almost always rejected and the chain sits still. τ is the integrated autocorrelation time, measured on long runs: the number of steps one independent sample costs.</figcaption>
</figure>

The proposal width is a trade-off, and the figure shows both ways to get it wrong. For random-walk proposals in high dimensions, the asymptotically optimal acceptance rate is about 23%; in one or two dimensions it is closer to 40–50%. Acceptance alone does not prove that a chain is healthy: the narrowest proposal has the best rate and the worst sampling.

### Example: the 2D Ising model

The Ising model $E = -J \sum_{\langle ij \rangle} s_i s_j$ with $s_i = \pm 1$ is the standard MCMC test case, and it has an exact solution for comparison: Onsager's $T_c = 2J / \ln(1+\sqrt{2}) \approx 2.269\,J/k_B$. Flipping spin $i$ costs $\Delta E = 2 J s_i \sum_{j \in \text{nn}(i)} s_j$. On a square lattice, spins of one checkerboard colour do not interact with each other, so all of them can be updated at once:

```python
import numpy as np

def ising_sweep(spins, beta, rng):
    """One checkerboard Metropolis sweep of the 2D Ising model (J = 1, periodic)."""
    L = spins.shape[0]
    parity = np.add.outer(np.arange(L), np.arange(L)) % 2
    for colour in (0, 1):
        nn_sum = (np.roll(spins, 1, 0) + np.roll(spins, -1, 0) +
                  np.roll(spins, 1, 1) + np.roll(spins, -1, 1))
        dE = 2.0 * spins * nn_sum                        # cost of flipping each spin
        accept = rng.random(spins.shape) < np.exp(-beta * dE)
        spins[accept & (parity == colour)] *= -1
    return spins

rng = np.random.default_rng(0)
L = 32
for T in (1.5, 2.269, 3.5):
    spins = rng.choice([-1, 1], size=(L, L))
    for _ in range(2000):                                # equilibrate
        ising_sweep(spins, 1.0 / T, rng)
    m = [abs(ising_sweep(spins, 1.0 / T, rng).mean()) for _ in range(4000)]
    print(f"T = {T:5.3f}   <|m|> = {np.mean(m):.3f}")
# T = 1.500 -> 0.986 (Onsager: 0.987); T = 3.500 -> ~0.06 (finite-size tail of m = 0)
```

The [Ising lab](../statistical-mechanics/phase-transitions-and-advanced.html) runs this update rule live, next to the Wolff cluster algorithm described below.

### Beating slow mixing

Local updates break down exactly where the physics is most interesting. Near a critical point, correlated domains grow to the size of the system, and the autocorrelation time grows as $\tau \sim L^{z}$. For local Metropolis on the 2D Ising model, $z \approx 2.17$. This is **critical slowing down**. At first-order transitions and in glassy systems, the chain gets stuck behind free-energy barriers instead.

| Method | Idea | Cures |
|---|---|---|
| **Cluster algorithms** (Swendsen–Wang, Wolff) | Build clusters of aligned spins with bond probability $1 - e^{-2\beta J}$ and flip whole clusters, always accepted | Critical slowing down ($z \approx 0.25$ in 2D) |
| **Parallel tempering** (replica exchange) | Run replicas at several temperatures; swap neighbours with probability $\min\!\big(1, e^{(\beta_i - \beta_j)(E_i - E_j)}\big)$ | Barriers and metastability |
| **Hamiltonian (hybrid) Monte Carlo** | Propose via a short MD trajectory with random momenta, then a Metropolis test on $\Delta H$ | Random-walk behaviour in high-dimensional continuous spaces; standard in lattice QCD and Bayesian inference (NUTS in Stan, PyMC, BlackJAX) |
| **Multicanonical / Wang–Landau** | Sample a flat energy histogram, then reweight | Rough landscapes; gives the density of states $g(E)$ directly |
| **Event-chain MC** | Rejection-free, irreversible chains of particle moves | Hard spheres and dense soft matter |

### Error analysis for correlated samples

Successive MCMC samples are correlated, so the naive error $\sigma/\sqrt{N}$ is **too optimistic**. With the normalized autocorrelation function $\rho(t)$ of an observable $A$, define

$$ \tau_{\text{int}} = 1 + 2 \sum_{t=1}^{\infty} \rho(t), \qquad N_{\text{eff}} = \frac{N}{\tau_{\text{int}}}, \qquad \sigma_{\bar{A}}^2 \approx \frac{\sigma_A^2}{N}\, \tau_{\text{int}}. $$

(Some texts define $\tau_{\text{int}}$ as half this and write $2\tau_{\text{int}}$.) The sum must be truncated. Sokal's automatic window cuts it off at the smallest $M$ with $M \ge c\,\tau_{\text{int}}(M)$ for $c \approx 5$. **Blocking analysis** (Flyvbjerg–Petersen) is a robust alternative: average the data into blocks of increasing size until the naive error of the block means reaches a plateau. Run several independent chains and compare them (the Gelman–Rubin $\hat{R}$ statistic) to detect chains that have not mixed.

<figure class="fig fig--small">
<svg viewBox="0 0 620 298" role="img" aria-label="Error estimate against block length rising from the naive value to a plateau">
  <path class="grid" d="M60 250H560"/>
  <text class="t2" x="53" y="254" text-anchor="end">0</text>
  <path class="grid" d="M60 199.4H560"/>
  <text class="t2" x="53" y="203.4" text-anchor="end">5</text>
  <path class="grid" d="M60 148.8H560"/>
  <text class="t2" x="53" y="152.8" text-anchor="end">10</text>
  <path class="grid" d="M60 98.2H560"/>
  <text class="t2" x="53" y="102.2" text-anchor="end">15</text>
  <path class="grid" d="M60 47.5H560"/>
  <text class="t2" x="53" y="51.5" text-anchor="end">20</text>
  <path class="grid" d="M60 34V250"/>
  <text class="t2" x="60" y="267" text-anchor="middle">1</text>
  <path class="grid" d="M150.9 34V250"/>
  <text class="t2" x="150.9" y="267" text-anchor="middle">4</text>
  <path class="grid" d="M241.8 34V250"/>
  <text class="t2" x="241.8" y="267" text-anchor="middle">16</text>
  <path class="grid" d="M332.7 34V250"/>
  <text class="t2" x="332.7" y="267" text-anchor="middle">64</text>
  <path class="grid" d="M423.6 34V250"/>
  <text class="t2" x="423.6" y="267" text-anchor="middle">256</text>
  <path class="grid" d="M514.5 34V250"/>
  <text class="t2" x="514.5" y="267" text-anchor="middle">1024</text>
  <path class="axis" d="M60 34V250H560"/>
  <text class="t2" x="310" y="286" text-anchor="middle">block length (steps)</text>
  <text class="t2" x="60" y="24">estimated error of the mean (× 10⁻³)</text>
  <path class="s2 dash" d="M60 92.4L560 92.4"/>
  <path class="s1" d="M60 191.7L105.5 172.4L196.4 125.8L241.8 108L287.3 98.3L332.7 94.2L378.2 95.6L423.6 93.6L469.1 84.4L514.5 77.2L560 95.7"/>
  <circle class="f1" cx="60" cy="191.7" r="3.5"/>
  <circle class="f1" cx="105.5" cy="172.4" r="3.5"/>
  <circle class="f1" cx="150.9" cy="149.3" r="3.5"/>
  <circle class="f1" cx="196.4" cy="125.8" r="3.5"/>
  <circle class="f1" cx="241.8" cy="108" r="3.5"/>
  <circle class="f1" cx="287.3" cy="98.3" r="3.5"/>
  <circle class="f1" cx="332.7" cy="94.2" r="3.5"/>
  <circle class="f1" cx="378.2" cy="95.6" r="3.5"/>
  <circle class="f1" cx="423.6" cy="93.6" r="3.5"/>
  <circle class="f1" cx="469.1" cy="84.4" r="3.5"/>
  <circle class="f1" cx="514.5" cy="77.2" r="3.5"/>
  <circle class="f1" cx="560" cy="95.7" r="3.5"/>
  <text x="66" y="84.4" text-anchor="start">true scatter between 200 runs</text>
  <text x="87.2" y="207.7" text-anchor="start">naive σ/√N</text>
</svg>
<figcaption>Blocking applied to one chain of 131,072 steps (width 2.5). Treating every step as independent underestimates the error by a factor of about 2.8, which is √τ. Once blocks are much longer than τ the estimate levels off at the true value.</figcaption>
</figure>

```python
def integrated_autocorr_time(a, c=5.0):
    """tau_int with Sokal's automatic windowing (FFT-based autocorrelation)."""
    a = np.asarray(a, float) - np.mean(a)
    n = len(a)
    spec = np.fft.rfft(a, n=2 * n)                       # zero-pad: no wrap-around
    acf = np.fft.irfft(spec * np.conj(spec))[:n]
    acf /= acf[0]
    tau = 2.0 * np.cumsum(acf) - 1.0                     # tau(M) = 1 + 2 sum_{t<=M} rho(t)
    below = np.arange(n) < c * tau
    window = np.argmin(below) if not below.all() else n - 1
    return tau[window]

tau = integrated_autocorr_time(chain[:, 0])
err = chain[:, 0].std(ddof=1) * np.sqrt(tau / len(chain))
print(f"mean = {chain.mean():.3f} +/- {err:.3f}  (tau_int = {tau:.1f})")
# mean = -0.810 +/- 0.028  (tau_int = 7.9); exact mean -0.8
```

Burn-in (discarding the start of the chain) removes bias from the initial state. It does nothing about correlation. A result is trustworthy only when the run is many $\tau_{\text{int}}$ long, and the slowest mode sets that length, not the observable you happen to measure.

## Quantum Monte Carlo

Quantum Monte Carlo (QMC) applies stochastic sampling to the many-electron Schrödinger equation. It is among the most accurate methods for correlated systems, and its cost scales as roughly $O(N^3)$ to $O(N^4)$ with electron number, against $O(N^7)$ for CCSD(T).

### Variational Monte Carlo

Given a trial wavefunction $\psi_\alpha(\mathbf{R})$ with parameters $\alpha$, the variational energy is an average of the **local energy** $E_L = \hat{H}\psi_\alpha / \psi_\alpha$ over $\lvert\psi_\alpha\rvert^2$:

$$ E(\alpha) = \frac{\int \lvert\psi_\alpha(\mathbf{R})\rvert^2\, E_L(\mathbf{R})\, d\mathbf{R}}{\int \lvert\psi_\alpha(\mathbf{R})\rvert^2\, d\mathbf{R}} \ \ge\ E_0. $$

The sampling uses Metropolis on $\lvert\psi_\alpha\rvert^2$, so the normalization is never needed. The **zero-variance principle** says that as $\psi_\alpha$ approaches an eigenstate, $E_L$ becomes constant and its variance goes to zero. The variance is therefore a second optimization target and a measure of wavefunction quality.

For hydrogen with $\psi_\alpha = e^{-\alpha r}$ (atomic units), $\nabla^2 \psi / \psi = \alpha^2 - 2\alpha/r$, so

$$ E_L(r) = -\frac{\alpha^2}{2} + \frac{\alpha - 1}{r}, \qquad E(\alpha) = \frac{\alpha^2}{2} - \alpha, $$

minimized at $\alpha = 1$ with $E = -\tfrac{1}{2}$ Ha and zero variance:

```python
import numpy as np

def vmc_hydrogen(alpha, n_walkers=2000, n_steps=2000, step=0.5, seed=0):
    """VMC for hydrogen with psi = exp(-alpha r), atomic units. Returns <E_L>, var(E_L)."""
    rng = np.random.default_rng(seed)
    r = rng.normal(size=(n_walkers, 3))                 # an ensemble of walkers in 3D
    log_psi2 = lambda r: -2.0 * alpha * np.linalg.norm(r, axis=1)
    lp = log_psi2(r)
    energies = []
    for i in range(n_steps):
        trial = r + step * rng.normal(size=r.shape)
        lp_trial = log_psi2(trial)
        accept = np.log(rng.random(n_walkers)) < lp_trial - lp
        r[accept], lp[accept] = trial[accept], lp_trial[accept]
        if i >= n_steps // 4:                           # discard burn-in
            d = np.linalg.norm(r, axis=1)
            energies.append(-0.5 * alpha**2 + (alpha - 1.0) / d)
    E = np.concatenate(energies)
    return E.mean(), E.var()

for alpha in (0.8, 0.9, 1.0, 1.1, 1.2):
    E, var = vmc_hydrogen(alpha)
    print(f"alpha = {alpha:.1f}   E = {E:+.4f} Ha   var(E_L) = {var:.4f}")
# alpha = 1.0 gives E = -0.5000 with var = 0 exactly; alpha = 0.8 gives -0.480 (exact -0.48)
```

For real molecules and solids, the standard trial function is a **Slater–Jastrow** wavefunction: a determinant (or several) of orbitals from DFT or Hartree–Fock, multiplied by an explicit correlation factor. Since about 2020, **neural-network wavefunctions** (FermiNet, PauliNet, Psiformer, and neural quantum states for lattice models) have given some of the most accurate variational energies for small molecules and lattice models; see [Machine Learning for Physics](ml-for-physics.html#other-directions).

### Projector methods and the sign problem

**Diffusion Monte Carlo** (DMC) projects the ground state out of a trial state by evolving in imaginary time:

$$ \lvert \phi_0 \rangle \propto \lim_{\tau \to \infty} e^{-\tau (\hat{H} - E_T)} \lvert \psi_T \rangle. $$

It does this with a population of walkers that diffuse (kinetic term) and branch or die (potential term). For bosons the projected state is positive everywhere and DMC is exact up to statistical and time-step error. For fermions, the antisymmetric wavefunction changes sign. Sampling it exactly suffers from the **fermion sign problem**: the signal-to-noise ratio decays exponentially with system size and inverse temperature. The standard workaround is the **fixed-node approximation**, which forces the nodes to match the trial function. It gives a variational upper bound that is usually far better than VMC.

Other members of the family include **path-integral Monte Carlo** (finite temperature, bosonic superfluids), **auxiliary-field QMC** (lattice models and ab initio, with a phaseless constraint), and **stochastic series expansion** (unfrustrated quantum spin models, which have no sign problem). QMCPACK and CASINO are the main production codes for continuum electronic structure.

## Molecular Dynamics

Molecular dynamics integrates Newton's equations $m_i \ddot{\mathbf{r}}_i = \mathbf{F}_i = -\nabla_{\mathbf{r}_i} U$ for $N$ interacting particles and computes observables as time averages. The rules below know nothing about solids or liquids. Put in one pair force and a temperature, and the phases appear.

{% include lab.html id="molecular-dynamics" title="Four hundred Lennard-Jones atoms" caption="Real velocity Verlet dynamics in a periodic box; atoms take on colour where their neighbours form a triangular crystal. Compare g(r) in the three states: sharp separate peaks out to large distance in the solid, a few fading ripples in the liquid, a single bump in the gas. From the solid, raise the temperature: between about 0.7 and 1.0 the crystal alignment falls away as the crystal melts. From the gas, cool to 0.35 and watch droplets condense. Then switch the heat bath off: kinetic and potential energy keep trading while the total stays flat, which is the first check on any integrator." %}

The **radial distribution function** $g(r)$ in the lab is the main structural observable: the density of atoms at distance $r$ from a given atom, divided by the average density. It is what [scattering experiments](tools-and-practices.html#static-structure-factor) measure in Fourier space, and with pair forces it fixes the energy and pressure.

Nearly all the cost is in the force evaluation. The rest of an MD code decides how to integrate stably, how to control temperature and pressure, and how to avoid computing all $N^2$ pair interactions.

### Interaction potentials

The Lennard-Jones potential is the standard model for neutral atoms:

$$ U_{\text{LJ}}(r) = 4\varepsilon \left[ \left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^{6} \right], \qquad \mathbf{F}_{ij} = \frac{24\varepsilon}{r_{ij}^2} \left[ 2\left(\frac{\sigma}{r_{ij}}\right)^{12} - \left(\frac{\sigma}{r_{ij}}\right)^{6} \right] \mathbf{r}_{ij}, $$

with $\mathbf{r}_{ij} = \mathbf{r}_i - \mathbf{r}_j$ and $\mathbf{F}_{ij}$ the force on $i$ due to $j$. Simulations use **reduced units** ($\varepsilon = \sigma = m = 1$), truncate the potential at $r_c \approx 2.5\sigma$, and shift it so it is continuous there. For argon, $\varepsilon/k_B \approx 120$ K and $\sigma \approx 0.34$ nm make the unit of time about 2.2 ps, so a step of 0.005 is about 11 fs.

<figure class="fig">
<svg viewBox="0 0 720 340" role="img" aria-label="Lennard-Jones potential and force against separation">
  <path class="grid" d="M60 259.3H690"/>
  <text class="t2" x="53" y="263.3" text-anchor="end">−2</text>
  <path class="grid" d="M60 208.1H690"/>
  <text class="t2" x="53" y="212.1" text-anchor="end">−1</text>
  <path class="grid" d="M60 156.9H690"/>
  <text class="t2" x="53" y="160.9" text-anchor="end">0</text>
  <path class="grid" d="M60 105.7H690"/>
  <text class="t2" x="53" y="109.7" text-anchor="end">1</text>
  <path class="grid" d="M60 54.5H690"/>
  <text class="t2" x="53" y="58.5" text-anchor="end">2</text>
  <path class="grid" d="M106.1 34V290"/>
  <text class="t2" x="106.1" y="307" text-anchor="middle">1</text>
  <path class="grid" d="M259.8 34V290"/>
  <text class="t2" x="259.8" y="307" text-anchor="middle">1.5</text>
  <path class="grid" d="M413.4 34V290"/>
  <text class="t2" x="413.4" y="307" text-anchor="middle">2</text>
  <path class="grid" d="M567.1 34V290"/>
  <text class="t2" x="567.1" y="307" text-anchor="middle">2.5</text>
  <path class="axis" d="M60 34V290H690"/>
  <text class="t2" x="375" y="326" text-anchor="middle">separation r (σ)</text>
  <text class="t2" x="60" y="24">energy (ε) and force (ε/σ)</text>
  <path class="s1" d="M88.9 37.4L93.4 80.9L97.9 114.6L102.8 142.5L108.6 166.1L111.4 175L114.7 183.4L118 190.1L121.3 195.4L125 200L129.1 203.5L133.6 206.1L138.1 207.5L142.6 208.1L147.1 207.9L152.5 207.1L158.2 205.6L168.4 202.2L195.5 191.6L210.7 186.1L227.5 180.9L244.3 176.6L261.1 173L279.2 170L298.4 167.4L319.7 165.1L345.6 163.1L374.3 161.5L445.2 159.2L542.4 157.9L690 157.2"/>
  <path class="s2" d="M134.4 38.4L138.5 98.5L142.6 145.8L147.1 186L152.5 220.8L157.8 245L160.7 254.6L163.9 263.2L167.2 269.6L170.9 274.6L174.6 277.7L178.7 279.3L182.8 279.5L186.9 278.5L191.8 276.1L197.1 272.5L206.6 264.4L231.6 240L245.5 227.5L260.7 215.5L276.3 205.1L292.3 196.3L309.5 188.7L327.9 182.2L348 176.7L371.8 171.8L398.5 167.9L428.8 164.7L464.1 162.3L504.7 160.5L553.5 159.1L613.3 158.2L690 157.6"/>
  <circle class="f1" cx="143.7" cy="208.1" r="3.5"/>
  <text x="235.2" y="156" text-anchor="start">potential U</text>
  <text x="265.8" y="236.2" text-anchor="start">force F = −dU/dr</text>
  <text class="t2" x="147" y="75" text-anchor="start">repulsion: F is positive for r below 1.122σ</text>
  <path class="edge dash" d="M567.1 34V290"/>
  <text x="575.1" y="59.6" text-anchor="start">cutoff 2.5σ:</text>
  <text class="t2" x="575.1" y="77.6" text-anchor="start">U = −0.016ε</text>
</svg>
<figcaption>The Lennard-Jones pair potential (blue) and force (orange) in reduced units. The force is zero at the energy minimum (dot: <i>r</i> = 1.122σ, <i>U</i> = −ε) and its strongest attraction, −2.4 ε/σ, comes at 1.24σ. At the usual cutoff the potential is only 1.6% of the well depth, but subtracting that small step matters: without the shift, energy jumps whenever a pair crosses the cutoff.</figcaption>
</figure>

Real systems use richer force fields: biomolecular force fields (AMBER, CHARMM, OPLS) with bonded terms and partial charges; many-body potentials for metals (EAM) and covalent solids (Tersoff, ReaxFF); and, more and more, [machine-learned potentials](ml-for-physics.html#machine-learned-interatomic-potentials) trained on DFT.

### The velocity Verlet integrator

The standard integrator is **velocity Verlet**:

$$ \mathbf{v}_{n+1/2} = \mathbf{v}_n + \frac{\Delta t}{2m} \mathbf{F}_n, \qquad \mathbf{r}_{n+1} = \mathbf{r}_n + \Delta t\, \mathbf{v}_{n+1/2}, \qquad \mathbf{v}_{n+1} = \mathbf{v}_{n+1/2} + \frac{\Delta t}{2m} \mathbf{F}_{n+1}. $$

It needs one force evaluation per step, is second-order accurate and time-reversible, and is **symplectic**: up to tiny corrections it conserves a "shadow Hamiltonian" that differs from the true one by $O(\Delta t^2)$. In practice the energy oscillates within a band and does not drift over very long runs, while a non-symplectic method such as RK4 is more accurate per step but drifts steadily ([why](../classical-mechanics/computational-classical-mechanics.html#backward-error-analysis-the-shadow-hamiltonian)). The time step is limited by the fastest motion in the system. Atomistic simulations use about 1–2 fs, or up to 4 fs with bond constraints (SHAKE, LINCS) and hydrogen mass repartitioning.

The vectorized example below simulates 256 Lennard-Jones atoms at liquid density. It starts from an FCC lattice, because random initial positions create overlaps whose huge forces blow up the integration.

```python
import numpy as np

def lj_forces(pos, box, rc=2.5):
    """LJ forces and potential energy (reduced units), minimum image, shifted cutoff. O(N^2)."""
    d = pos[:, None, :] - pos[None, :, :]               # r_i - r_j, shape (N, N, 3)
    d -= box * np.round(d / box)                        # minimum-image convention
    r2 = np.einsum("ijk,ijk->ij", d, d)
    np.fill_diagonal(r2, np.inf)
    mask = r2 < rc**2
    inv6 = np.where(mask, 1.0 / r2**3, 0.0)
    fmag = np.where(mask, 24.0 * (2.0 * inv6**2 - inv6) / r2, 0.0)
    forces = np.einsum("ij,ijk->ik", fmag, d)
    shift = 4.0 * (rc**-12 - rc**-6)
    pot = 0.5 * np.sum(np.where(mask, 4.0 * (inv6**2 - inv6) - shift, 0.0))
    return forces, pot

def fcc_lattice(n_cells, density):
    a = (4.0 / density) ** (1 / 3)                      # 4 atoms per cubic cell
    basis = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    cells = np.array(np.meshgrid(*[np.arange(n_cells)] * 3, indexing="ij")).reshape(3, -1).T
    return ((cells[:, None, :] + basis).reshape(-1, 3) * a), n_cells * a

def velocity_verlet(pos, vel, box, dt, n_steps):
    f, pot = lj_forces(pos, box)
    energy = []
    for _ in range(n_steps):
        vel += 0.5 * dt * f                             # half kick
        pos += dt * vel                                 # drift
        pos %= box                                      # wrap into the box
        f, pot = lj_forces(pos, box)                    # the only force call per step
        vel += 0.5 * dt * f                             # half kick
        energy.append(0.5 * np.sum(vel**2) + pot)
    return pos, vel, np.array(energy)

rng = np.random.default_rng(1)
pos, box = fcc_lattice(n_cells=4, density=0.8)          # 256 atoms
vel = rng.normal(size=pos.shape)                        # Maxwell-Boltzmann at T = 1
vel -= vel.mean(axis=0)                                 # zero total momentum
pos, vel, E = velocity_verlet(pos, vel, box, dt=0.005, n_steps=1000)
print(f"relative energy drift: {(E[-1] - E[0]) / abs(E[0]):.1e}")   # ~1e-5
```

Energy conservation in an NVE run is the first check on any MD setup, and halving the step is the way to read it. The *size* of the energy fluctuation should fall by a factor of four: in the 2D system of the lab, the largest excursion over 50 time units is $2.0 \times 10^{-3}$, $5.8 \times 10^{-4}$ and $1.3 \times 10^{-4}$ ε per atom for steps of 0.01, 0.005 and 0.0025. A steady *trend* in time is a different matter. It points to a bug, a potential that is not smooth at the cutoff, a stale neighbour list, or too large a step.

### Neighbour lists

The all-pairs loop above is $O(N^2)$. With a short-range cutoff, each atom interacts with only $O(1)$ neighbours, and two standard structures bring the cost down to $O(N)$:

- **Cell lists** divide the box into cells at least $r_c$ wide. Each atom only checks its own and adjacent cells.
- **Verlet lists** store, for each atom, the neighbours within $r_c + r_{\text{skin}}$. The list stays valid until some atom has moved more than $r_{\text{skin}}/2$, often tens of steps, and is rebuilt with cell lists.

### Thermostats and barostats

Plain Verlet samples the microcanonical (NVE) ensemble. To simulate at constant temperature or pressure, the equations of motion are modified. The choice matters: some popular thermostats **do not** generate the correct ensemble.

| Thermostat | Mechanism | Canonical ensemble? | Notes |
|---|---|---|---|
| Berendsen | Rescale velocities toward $T_0$ with time constant $\tau$ | **No** (suppresses fluctuations) | Use only for fast equilibration; can cause the "flying ice cube" artefact |
| Velocity rescaling (Bussi–Donadio–Parrinello, CSVR) | Rescale kinetic energy with a stochastic term | Yes | Robust default in GROMACS (`v-rescale`) |
| Nosé–Hoover (chains) | Extended system with a friction variable $\xi$ | Yes, if ergodic | Deterministic; use chains, because a single thermostat is non-ergodic for small or stiff systems |
| Langevin | Friction $-\gamma m \mathbf{v}$ plus random force | Yes | Perturbs dynamics (diffusion) when $\gamma$ is large; the BAOAB splitting gives very accurate configurational sampling |

For pressure control, Parrinello–Rahman and MTK (Martyna–Tobias–Klein) barostats generate the correct NPT ensemble. Berendsen pressure coupling does not. The stochastic cell-rescaling barostat (Bernetti and Bussi, 2020) is a correct first-order alternative.

A Langevin thermostat with the **BAOAB** splitting (Leimkuhler and Matthews) interleaves Verlet half-steps (B = kick, A = drift) with an exact Ornstein–Uhlenbeck velocity update (O):

```python
def baoab_step(pos, vel, f, box, dt, kT, gamma, rng):
    """One BAOAB Langevin step (unit masses): samples the canonical (NVT) ensemble."""
    c1 = np.exp(-gamma * dt)
    c2 = np.sqrt((1.0 - c1**2) * kT)
    vel += 0.5 * dt * f                                     # B
    pos += 0.5 * dt * vel                                   # A
    vel[:] = c1 * vel + c2 * rng.standard_normal(vel.shape) # O: exact OU update
    pos += 0.5 * dt * vel                                   # A
    pos %= box
    f, pot = lj_forces(pos, box)
    vel += 0.5 * dt * f                                     # B
    return pos, vel, f, pot
```

### Long-range electrostatics

The Coulomb interaction decays as $1/r$, so the lattice sum over periodic images is only conditionally convergent, and truncating it gives serious artefacts. **Ewald summation** splits the interaction with the identity

$$ \frac{1}{r} = \frac{\operatorname{erfc}(\alpha r)}{r} + \frac{\operatorname{erf}(\alpha r)}{r} $$

into a short-range part, summed in real space with a cutoff, and a smooth long-range part, summed in reciprocal space. For point charges $q_i$ in a cubic box of volume $V$ (Gaussian units, conducting boundary conditions):

$$ E = \frac{1}{2} \sum_{\mathbf{n}} \sum_{i,j}{}^{\prime}\, q_i q_j \frac{\operatorname{erfc}(\alpha \lvert \mathbf{r}_{ij} + \mathbf{n}L \rvert)}{\lvert \mathbf{r}_{ij} + \mathbf{n}L \rvert} + \frac{2\pi}{V} \sum_{\mathbf{k} \neq 0} \frac{e^{-k^2/4\alpha^2}}{k^2} \left\lvert \sum_{j} q_j e^{i \mathbf{k} \cdot \mathbf{r}_j} \right\rvert^2 - \frac{\alpha}{\sqrt{\pi}} \sum_i q_i^2, $$

where the prime omits $i = j$ in the $\mathbf{n} = 0$ image. The last term removes each charge's interaction with its own screening Gaussian.

<figure class="fig">
<svg viewBox="0 0 720 300" role="img" aria-label="The Coulomb potential split into a short-range part and a smooth part, in real space and Fourier space">
  <path class="grid" d="M60 250H350"/>
  <text class="t2" x="53" y="254" text-anchor="end">0</text>
  <path class="grid" d="M60 178H350"/>
  <text class="t2" x="53" y="182" text-anchor="end">1</text>
  <path class="grid" d="M60 106H350"/>
  <text class="t2" x="53" y="110" text-anchor="end">2</text>
  <path class="grid" d="M60 34H350"/>
  <text class="t2" x="53" y="38" text-anchor="end">3</text>
  <path class="grid" d="M60 34V250"/>
  <text class="t2" x="60" y="267" text-anchor="middle">0</text>
  <path class="grid" d="M132.5 34V250"/>
  <text class="t2" x="132.5" y="267" text-anchor="middle">1</text>
  <path class="grid" d="M205 34V250"/>
  <text class="t2" x="205" y="267" text-anchor="middle">2</text>
  <path class="grid" d="M277.5 34V250"/>
  <text class="t2" x="277.5" y="267" text-anchor="middle">3</text>
  <path class="grid" d="M350 34V250"/>
  <text class="t2" x="350" y="267" text-anchor="middle">4</text>
  <path class="axis" d="M60 34V250H350"/>
  <text class="t2" x="205" y="286" text-anchor="middle">distance r</text>
  <text class="t2" x="60" y="24">potential (α = 1)</text>
  <path class="axis" d="M84.4 36.4L88.7 68.4L93.6 94.5L99 116L105.4 135L109.2 143.8L112.9 151.4L117.2 158.8L121.5 165.2L126.4 171.3L131.7 177.2L137.7 182.8L144.1 187.9L151.1 192.7L158.1 196.8L166.1 200.8L174.8 204.5L194.1 211.1L216.1 216.6L241.9 221.3L272.6 225.4L308.1 229L350 232"/>
  <path class="s1" d="M81.8 88.9L85 119.1L89.3 148.7L94.1 172.6L99.5 191.7L102.7 200.5L105.9 207.9L109.2 214.2L112.9 220.2L117.2 225.9L121.5 230.5L126.4 234.6L131.2 237.9L140.3 242.4L150.6 245.5L162.9 247.7L178.5 249.1L216.7 249.9L350 250"/>
  <path class="s2" d="M60 168.8L68.1 169.1L76.3 170.1L85 171.9L94.3 174.4L110.6 180.2L148.3 195.9L167.5 203.2L189.6 210.2L212.3 215.8L239.6 220.9L271 225.3L307.6 228.9L350 232"/>
  <text x="100.5" y="77.2" text-anchor="start">1/r</text>
  <text x="234" y="206" text-anchor="start">smooth: erf(αr)/r</text>
  <text x="149.4" y="239.8" text-anchor="start">erfc(αr)/r</text>
  <path class="grid" d="M430 250H700"/>
  <text class="t2" x="423" y="254" text-anchor="end">10⁻⁶</text>
  <path class="grid" d="M430 196H700"/>
  <text class="t2" x="423" y="200" text-anchor="end">10⁻⁴</text>
  <path class="grid" d="M430 142H700"/>
  <text class="t2" x="423" y="146" text-anchor="end">10⁻²</text>
  <path class="grid" d="M430 88H700"/>
  <text class="t2" x="423" y="92" text-anchor="end">1</text>
  <path class="grid" d="M430 34H700"/>
  <text class="t2" x="423" y="38" text-anchor="end">100</text>
  <path class="grid" d="M430 34V250"/>
  <text class="t2" x="430" y="267" text-anchor="middle">0</text>
  <path class="grid" d="M520 34V250"/>
  <text class="t2" x="520" y="267" text-anchor="middle">2</text>
  <path class="grid" d="M610 34V250"/>
  <text class="t2" x="610" y="267" text-anchor="middle">4</text>
  <path class="grid" d="M700 34V250"/>
  <text class="t2" x="700" y="267" text-anchor="middle">6</text>
  <path class="axis" d="M430 34V250H700"/>
  <text class="t2" x="565" y="286" text-anchor="middle">wavenumber k</text>
  <text class="t2" x="430" y="24">Fourier transform</text>
  <path class="axis" d="M446.6 35L451.7 41.2L458.1 47.3L465.7 52.9L474 57.8L483.5 62.4L494.9 66.9L507 70.9L520.9 74.8L536.8 78.6L554 82.1L594.6 88.7L642.9 94.8L700 100.3"/>
  <path class="s2" d="M446.6 35.4L452.4 42.6L459.3 49.5L467.6 56.2L477.8 63L496.8 74.1L544.4 99.2L569.2 112.9L595.2 128.3L620 144.4L640.3 158.5L660.6 173.6L680.3 189.3L700 205.9"/>
  <text x="610" y="80.8" text-anchor="middle">1/r: falls as 1/k²</text>
  <text x="580" y="142.4" text-anchor="end">smooth part</text>
</svg>
<figcaption>Why Ewald summation works. Left: the short-range part (blue) dies off like a Gaussian, so a real-space cutoff is harmless; the remainder (orange) is smooth and finite at zero. Right: smoothness in space means rapid decay in Fourier space, so a few wavevectors suffice, where the bare 1/<i>r</i> (grey) would need far too many.</figcaption>
</figure>

With $\alpha$ tuned, plain Ewald costs $O(N^{3/2})$. **Particle-mesh Ewald** (PME) and **P3M** spread the charges onto a grid and do the reciprocal sum with FFTs, bringing the cost to $O(N \log N)$. PME is the default in every major biomolecular code. Fast multipole methods reach $O(N)$ and suit very large or non-periodic systems.

### Enhanced sampling and free energies

Biomolecular and materials processes such as folding, nucleation, and chemical reactions often happen on timescales far beyond what direct MD can reach. Enhanced-sampling methods bias the simulation along one or more **collective variables** (CVs) and then remove the bias by reweighting:

| Method | Idea |
|---|---|
| Umbrella sampling + WHAM/MBAR | Harmonic restraints at windows along a CV; combine windows by reweighting |
| Metadynamics (well-tempered, OPES) | Deposit Gaussians or build a bias on the fly that fills free-energy wells |
| Replica exchange MD | Parallel tempering in MD; also Hamiltonian replica exchange (REST2) |
| Alchemical free-energy perturbation / TI | Interpolate between Hamiltonians to get binding and solvation free energies |
| Steered MD + Jarzynski equality | Non-equilibrium pulling, $\langle e^{-\beta W} \rangle = e^{-\beta \Delta F}$ |

[PLUMED](https://www.plumed.org/) implements most of these as a plugin for all the major MD engines.

### Production MD software

| Code | Strengths |
|---|---|
| [LAMMPS](https://www.lammps.org/) | Materials, soft matter, many-body and ML potentials; highly extensible (as of December 2026 the stable release is 30 Sep 2026) |
| [GROMACS](https://www.gromacs.org/) | Very fast biomolecular MD on CPUs and GPUs; annual releases (2026 series current in December 2026) |
| [OpenMM](https://openmm.org/) | Python-scriptable, GPU-first, custom forces; common for free-energy and ML-potential work |
| AMBER, NAMD, CHARMM | Established biomolecular packages with their own force fields |
| HOOMD-blue | GPU-native soft matter and coarse-grained models |
| [ASE](https://ase-lib.org/) / JAX-MD | Python-level MD for prototyping, ML potentials, and differentiable simulation |

Analysis tools include MDAnalysis and MDTraj (Python trajectory analysis), and OVITO and VMD (visualization); see [Tools & Practices](tools-and-practices.html).

## See also

- [Statistical Mechanics](../statistical-mechanics/): ensembles, partition functions, and the physics that MC and MD sample.
- [Phase Transitions](../statistical-mechanics/phase-transitions-and-advanced.html): the Onsager solution and critical exponents used above as benchmarks.
- [Computational Methods in classical mechanics](../classical-mechanics/computational-classical-mechanics.html): why symplectic integrators work, and gravitational N-body codes.
- [Machine Learning for Physics](ml-for-physics.html): learned interatomic potentials and neural-network wavefunctions.
- [High-Performance Computing](hpc-and-ml.html): scaling MD and Monte Carlo across cores and GPUs.
