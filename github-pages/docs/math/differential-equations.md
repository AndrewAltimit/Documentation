---
layout: docs
title: "Mathematics: Differential Equations"
description: "How to read, solve, classify and simulate equations about change: first-order equations, linear systems, stability, numerical methods and the three classical PDEs."
permalink: /docs/math/differential-equations.html
---

A differential equation gives the rule for change and asks for the history. Newton's second law, radioactive decay, an RC circuit, an epidemic and the weather are all stated this way. Few of these equations can be solved with a formula, so the useful skills are different ones: recognise the handful of solvable types, predict the long-run behaviour of the rest from their equilibria, and choose a numerical method that will not lie to you. This page covers those three, then the three partial differential equations that most of physics is built from.

It assumes calculus and the [eigenvalues of a 2×2 matrix](linear-algebra.html).

## A differential equation is a field of slopes

The equation $y' = f(t, y)$ assigns a slope to every point of the $(t,y)$ plane. A solution is a curve that has the prescribed slope wherever it goes, and an initial condition $y(t_0) = y_0$ picks out one curve.

<figure class="fig">
<svg viewBox="0 0 720 330" role="img" aria-label="Slope field of the logistic equation with four solution curves">
  <path class="grid" d="M60 226L580 226"/>
  <path class="grid" d="M60 166L580 166"/>
  <path class="grid" d="M60 106L580 106"/>
  <path class="grid" d="M60 46L580 46"/>
  <path class="grid" d="M60 34L60 274"/>
  <path class="grid" d="M134.3 34L134.3 274"/>
  <path class="grid" d="M208.6 34L208.6 274"/>
  <path class="grid" d="M282.9 34L282.9 274"/>
  <path class="grid" d="M357.1 34L357.1 274"/>
  <path class="grid" d="M431.4 34L431.4 274"/>
  <path class="grid" d="M505.7 34L505.7 274"/>
  <path class="grid" d="M580 34L580 274"/>
  <text class="t2" x="53" y="230" text-anchor="end">0</text>
  <text class="t2" x="53" y="170" text-anchor="end">0.5</text>
  <text class="t2" x="53" y="110" text-anchor="end">1</text>
  <text class="t2" x="53" y="50" text-anchor="end">1.5</text>
  <text class="t2" x="60" y="291" text-anchor="middle">0</text>
  <text class="t2" x="134.3" y="291" text-anchor="middle">1</text>
  <text class="t2" x="208.6" y="291" text-anchor="middle">2</text>
  <text class="t2" x="282.9" y="291" text-anchor="middle">3</text>
  <text class="t2" x="357.1" y="291" text-anchor="middle">4</text>
  <text class="t2" x="431.4" y="291" text-anchor="middle">5</text>
  <text class="t2" x="505.7" y="291" text-anchor="middle">6</text>
  <text class="t2" x="580" y="291" text-anchor="middle">7</text>
  <path class="axis" d="M60 274L580 274"/>
  <path class="axis" d="M60 34L60 274"/>
  <text class="t2" x="320" y="310" text-anchor="middle">time t</text>
  <text class="t2" x="30" y="24">y</text>
  <path class="edge" d="M71.8 257.7L85.3 266.3"/>
  <path class="edge" d="M70.7 236.6L86.4 239.4"/>
  <path class="edge" d="M70.7 215.2L86.5 212.8"/>
  <path class="edge" d="M71 192.6L86.1 187.4"/>
  <path class="edge" d="M71.2 169L86 163"/>
  <path class="edge" d="M71 144.6L86.1 139.4"/>
  <path class="edge" d="M70.7 119.2L86.5 116.8"/>
  <path class="edge" d="M70.7 92.6L86.4 95.4"/>
  <path class="edge" d="M71.8 65.7L85.3 74.3"/>
  <path class="edge" d="M73.5 39.8L83.7 52.2"/>
  <path class="edge" d="M108.9 257.7L122.5 266.3"/>
  <path class="edge" d="M107.8 236.6L123.6 239.4"/>
  <path class="edge" d="M107.8 215.2L123.6 212.8"/>
  <path class="edge" d="M108.1 192.6L123.3 187.4"/>
  <path class="edge" d="M108.3 169L123.1 163"/>
  <path class="edge" d="M108.1 144.6L123.3 139.4"/>
  <path class="edge" d="M107.8 119.2L123.6 116.8"/>
  <path class="edge" d="M107.8 92.6L123.6 95.4"/>
  <path class="edge" d="M108.9 65.7L122.5 74.3"/>
  <path class="edge" d="M110.6 39.8L120.8 52.2"/>
  <path class="edge" d="M146.1 257.7L159.6 266.3"/>
  <path class="edge" d="M145 236.6L160.7 239.4"/>
  <path class="edge" d="M144.9 215.2L160.8 212.8"/>
  <path class="edge" d="M145.3 192.6L160.4 187.4"/>
  <path class="edge" d="M145.4 169L160.3 163"/>
  <path class="edge" d="M145.3 144.6L160.4 139.4"/>
  <path class="edge" d="M144.9 119.2L160.8 116.8"/>
  <path class="edge" d="M145 92.6L160.7 95.4"/>
  <path class="edge" d="M146.1 65.7L159.6 74.3"/>
  <path class="edge" d="M147.8 39.8L157.9 52.2"/>
  <path class="edge" d="M183.2 257.7L196.8 266.3"/>
  <path class="edge" d="M182.1 236.6L197.9 239.4"/>
  <path class="edge" d="M182.1 215.2L197.9 212.8"/>
  <path class="edge" d="M182.4 192.6L197.6 187.4"/>
  <path class="edge" d="M182.6 169L197.4 163"/>
  <path class="edge" d="M182.4 144.6L197.6 139.4"/>
  <path class="edge" d="M182.1 119.2L197.9 116.8"/>
  <path class="edge" d="M182.1 92.6L197.9 95.4"/>
  <path class="edge" d="M183.2 65.7L196.8 74.3"/>
  <path class="edge" d="M184.9 39.8L195.1 52.2"/>
  <path class="edge" d="M220.4 257.7L233.9 266.3"/>
  <path class="edge" d="M219.3 236.6L235 239.4"/>
  <path class="edge" d="M219.2 215.2L235.1 212.8"/>
  <path class="edge" d="M219.6 192.6L234.7 187.4"/>
  <path class="edge" d="M219.7 169L234.6 163"/>
  <path class="edge" d="M219.6 144.6L234.7 139.4"/>
  <path class="edge" d="M219.2 119.2L235.1 116.8"/>
  <path class="edge" d="M219.3 92.6L235 95.4"/>
  <path class="edge" d="M220.4 65.7L233.9 74.3"/>
  <path class="edge" d="M222.1 39.8L232.2 52.2"/>
  <path class="edge" d="M257.5 257.7L271.1 266.3"/>
  <path class="edge" d="M256.4 236.6L272.2 239.4"/>
  <path class="edge" d="M256.4 215.2L272.2 212.8"/>
  <path class="edge" d="M256.7 192.6L271.9 187.4"/>
  <path class="edge" d="M256.9 169L271.7 163"/>
  <path class="edge" d="M256.7 144.6L271.9 139.4"/>
  <path class="edge" d="M256.4 119.2L272.2 116.8"/>
  <path class="edge" d="M256.4 92.6L272.2 95.4"/>
  <path class="edge" d="M257.5 65.7L271.1 74.3"/>
  <path class="edge" d="M259.2 39.8L269.4 52.2"/>
  <path class="edge" d="M294.7 257.7L308.2 266.3"/>
  <path class="edge" d="M293.6 236.6L309.3 239.4"/>
  <path class="edge" d="M293.5 215.2L309.3 212.8"/>
  <path class="edge" d="M293.9 192.6L309 187.4"/>
  <path class="edge" d="M294 169L308.8 163"/>
  <path class="edge" d="M293.9 144.6L309 139.4"/>
  <path class="edge" d="M293.5 119.2L309.3 116.8"/>
  <path class="edge" d="M293.6 92.6L309.3 95.4"/>
  <path class="edge" d="M294.7 65.7L308.2 74.3"/>
  <path class="edge" d="M296.3 39.8L306.5 52.2"/>
  <path class="edge" d="M331.8 257.7L345.3 266.3"/>
  <path class="edge" d="M330.7 236.6L346.4 239.4"/>
  <path class="edge" d="M330.7 215.2L346.5 212.8"/>
  <path class="edge" d="M331 192.6L346.1 187.4"/>
  <path class="edge" d="M331.2 169L346 163"/>
  <path class="edge" d="M331 144.6L346.1 139.4"/>
  <path class="edge" d="M330.7 119.2L346.5 116.8"/>
  <path class="edge" d="M330.7 92.6L346.4 95.4"/>
  <path class="edge" d="M331.8 65.7L345.3 74.3"/>
  <path class="edge" d="M333.5 39.8L343.7 52.2"/>
  <path class="edge" d="M368.9 257.7L382.5 266.3"/>
  <path class="edge" d="M367.8 236.6L383.6 239.4"/>
  <path class="edge" d="M367.8 215.2L383.6 212.8"/>
  <path class="edge" d="M368.1 192.6L383.3 187.4"/>
  <path class="edge" d="M368.3 169L383.1 163"/>
  <path class="edge" d="M368.1 144.6L383.3 139.4"/>
  <path class="edge" d="M367.8 119.2L383.6 116.8"/>
  <path class="edge" d="M367.8 92.6L383.6 95.4"/>
  <path class="edge" d="M368.9 65.7L382.5 74.3"/>
  <path class="edge" d="M370.6 39.8L380.8 52.2"/>
  <path class="edge" d="M406.1 257.7L419.6 266.3"/>
  <path class="edge" d="M405 236.6L420.7 239.4"/>
  <path class="edge" d="M404.9 215.2L420.8 212.8"/>
  <path class="edge" d="M405.3 192.6L420.4 187.4"/>
  <path class="edge" d="M405.4 169L420.3 163"/>
  <path class="edge" d="M405.3 144.6L420.4 139.4"/>
  <path class="edge" d="M404.9 119.2L420.8 116.8"/>
  <path class="edge" d="M405 92.6L420.7 95.4"/>
  <path class="edge" d="M406.1 65.7L419.6 74.3"/>
  <path class="edge" d="M407.8 39.8L417.9 52.2"/>
  <path class="edge" d="M443.2 257.7L456.8 266.3"/>
  <path class="edge" d="M442.1 236.6L457.9 239.4"/>
  <path class="edge" d="M442.1 215.2L457.9 212.8"/>
  <path class="edge" d="M442.4 192.6L457.6 187.4"/>
  <path class="edge" d="M442.6 169L457.4 163"/>
  <path class="edge" d="M442.4 144.6L457.6 139.4"/>
  <path class="edge" d="M442.1 119.2L457.9 116.8"/>
  <path class="edge" d="M442.1 92.6L457.9 95.4"/>
  <path class="edge" d="M443.2 65.7L456.8 74.3"/>
  <path class="edge" d="M444.9 39.8L455.1 52.2"/>
  <path class="edge" d="M480.4 257.7L493.9 266.3"/>
  <path class="edge" d="M479.3 236.6L495 239.4"/>
  <path class="edge" d="M479.2 215.2L495.1 212.8"/>
  <path class="edge" d="M479.6 192.6L494.7 187.4"/>
  <path class="edge" d="M479.7 169L494.6 163"/>
  <path class="edge" d="M479.6 144.6L494.7 139.4"/>
  <path class="edge" d="M479.2 119.2L495.1 116.8"/>
  <path class="edge" d="M479.3 92.6L495 95.4"/>
  <path class="edge" d="M480.4 65.7L493.9 74.3"/>
  <path class="edge" d="M482.1 39.8L492.2 52.2"/>
  <path class="edge" d="M517.5 257.7L531.1 266.3"/>
  <path class="edge" d="M516.4 236.6L532.2 239.4"/>
  <path class="edge" d="M516.4 215.2L532.2 212.8"/>
  <path class="edge" d="M516.7 192.6L531.9 187.4"/>
  <path class="edge" d="M516.9 169L531.7 163"/>
  <path class="edge" d="M516.7 144.6L531.9 139.4"/>
  <path class="edge" d="M516.4 119.2L532.2 116.8"/>
  <path class="edge" d="M516.4 92.6L532.2 95.4"/>
  <path class="edge" d="M517.5 65.7L531.1 74.3"/>
  <path class="edge" d="M519.2 39.8L529.4 52.2"/>
  <path class="edge" d="M554.7 257.7L568.2 266.3"/>
  <path class="edge" d="M553.6 236.6L569.3 239.4"/>
  <path class="edge" d="M553.5 215.2L569.3 212.8"/>
  <path class="edge" d="M553.9 192.6L569 187.4"/>
  <path class="edge" d="M554 169L568.8 163"/>
  <path class="edge" d="M553.9 144.6L569 139.4"/>
  <path class="edge" d="M553.5 119.2L569.3 116.8"/>
  <path class="edge" d="M553.6 92.6L569.3 95.4"/>
  <path class="edge" d="M554.7 65.7L568.2 74.3"/>
  <path class="edge" d="M556.3 39.8L566.5 52.2"/>
  <path class="s1" d="M60 220L95.2 216.6L110.8 214.7L126.5 212.3L142.1 209.5L156.4 206.6L170.8 203.3L185.1 199.5L208.6 192.4L233.3 183.8L255.5 175.3L310.2 153.5L340.2 142.5L355.8 137.4L371.5 132.8L387.1 128.6L402.8 125L421 121.4L439.2 118.4L458.8 115.8L478.3 113.6L500.5 111.8L524 110.3L550 109L580 108"/>
  <path class="s1" d="M60 190L91.3 178.6L160.4 151.2L177.3 145L192.9 139.7L213.8 133.3L234.6 127.8L255.5 123.3L276.3 119.5L301.1 116L327.2 113.2L355.8 111L387.1 109.3L422.3 108.1L464 107.2L580 106.3"/>
  <path class="s1" d="M60 40L65.2 46.7L70.4 52.5L75.6 57.6L80.9 62.1L86.1 66L92.6 70.4L99.1 74.2L106.9 78.1L114.7 81.5L122.6 84.3L130.4 86.9L139.5 89.4L159 93.6L182.5 97.2L206 99.7L233.3 101.7L265.9 103.3L303.7 104.4L348 105.1L402.8 105.6L580 106"/>
  <path class="s2" d="M60 228.4L101.7 230.3L135.6 232.9L149.9 234.5L164.3 236.4L177.3 238.6L189 241L199.4 243.6L209.9 246.8L219 250L228.1 253.9L235.9 257.8L243.8 262.4L251.6 267.8L258.1 273.2"/>
  <path class="axis dash" d="M60 106L580 106"/>
  <path class="axis dash" d="M60 226L580 226"/>
  <text x="590" y="111">y = 1: stable</text>
  <text x="590" y="222">y = 0: unstable</text>
  <text class="t2" x="590" y="254.4">starts below 0:</text>
  <text class="t2" x="590" y="270.4">diverges</text>
</svg>
<figcaption>The slope field of <i>y</i>′ = <i>y</i>(1 − <i>y</i>) with four solutions. Every curve is tangent to the field everywhere, solutions never cross, and the whole long-run story is visible without solving anything: <i>y</i> = 1 attracts, <i>y</i> = 0 repels.</figcaption>
</figure>

If $f$ does not depend on $t$ (an *autonomous* equation), the picture reduces to a line: find the equilibria, where $f(y)=0$, and look at the sign of $f$ between them. An equilibrium $y^\star$ is stable if $f'(y^\star) < 0$ and unstable if $f'(y^\star) > 0$. For the logistic equation $f' = 1-2y$, which is $+1$ at $y=0$ and $-1$ at $y=1$.

### When is there exactly one solution?

**Picard–Lindelöf theorem.** If $f$ is continuous in $t$ and Lipschitz in $y$ near the starting point ($\lvert f(t,y)-f(t,z)\rvert \le K\lvert y-z\rvert$), there is exactly one solution on some interval around $t_0$. Two examples show that each part of that sentence matters:

- **Uniqueness can fail.** $y' = \sqrt{\lvert y\rvert}$ with $y(0)=0$ is solved by $y=0$ and by $y=t^2/4$ for $t \ge 0$. The slope of $\sqrt y$ is infinite at 0, so $f$ is not Lipschitz there. The equation describes a tank draining in reverse: an empty tank does not tell you when it became empty.
- **Solutions can end.** $y' = y^2$ with $y(0)=1$ gives $y = 1/(1-t)$, which reaches infinity at $t=1$. The theorem promises "some interval", not all time.

Uniqueness is also why trajectories of an autonomous system never cross. That fact does a great deal of work below.

## First-order equations you can solve

| Type | Form | Method |
|---|---|---|
| Separable | $y' = g(t)\,h(y)$ | $\displaystyle\int \frac{dy}{h(y)} = \int g(t)\,dt$ |
| Linear | $y' + p(t)\,y = q(t)$ | Multiply by $\mu = e^{\int p\,dt}$; the left side becomes $(\mu y)'$ |
| Exact | $M\,dt + N\,dy = 0$ with $M_y = N_t$ | Find $\Phi$ with $\Phi_t = M$, $\Phi_y = N$; solutions are $\Phi = \text{const}$ |
| Bernoulli | $y' + p\,y = q\,y^n$ | Substitute $u = y^{1-n}$ to make it linear |

**Worked example: cooling.** Coffee at 90 °C stands in a 20 °C room and loses heat in proportion to the temperature difference: $T' = -k(T-20)$ with $k = 0.05$ per minute. Separating gives

$$T(t) = 20 + 70\,e^{-0.05t}.$$

It reaches 60 °C when $e^{-0.05t} = 40/70$, so $t = \ln(1.75)/0.05 = 11.2$ minutes.

**Worked example: constant supply, proportional loss.** A drug infused at rate $r$ and cleared at rate $k$ obeys $y' + ky = r$. With $\mu = e^{kt}$ and $y(0)=0$,

$$y(t) = \frac{r}{k}\left(1 - e^{-kt}\right).$$

The level tends to $r/k$ whatever the start, and reaches 95% of it after $\ln 20/k = 3.0/k$, which is 4.3 half-lives. Doubling the infusion rate doubles the plateau but does not reach it any sooner. The same equation charges a capacitor (with $k=1/RC$) and brings a falling object to terminal velocity under linear drag.

## From one equation to a system

Any higher-order equation becomes a first-order system if you give the derivatives names. For the oscillator $\ddot x + 2\gamma\dot x + \omega_0^2 x = 0$, set $y = \dot x$:

$$\frac{d}{dt}\begin{pmatrix} x\\ y\end{pmatrix} = \begin{pmatrix} 0 & 1\\ -\omega_0^2 & -2\gamma\end{pmatrix}\begin{pmatrix} x\\ y\end{pmatrix}.$$

This is more than bookkeeping. The pair $(x, y)$ is the *state*: everything needed to determine the future. Numerical solvers accept only this form, and stability is a statement about it.

## Linear systems

For $\dot{\mathbf x} = A\mathbf x$, try $\mathbf x = e^{\lambda t}\mathbf v$. It works exactly when $A\mathbf v = \lambda\mathbf v$. If $A$ has a full set of eigenvectors, every solution is a combination of these modes:

$$\mathbf x(t) = c_1e^{\lambda_1t}\mathbf v_1 + \dots + c_ne^{\lambda_nt}\mathbf v_n, \qquad\text{or compactly}\qquad \mathbf x(t) = e^{At}\mathbf x(0),\quad e^{At} = \sum_{k=0}^\infty \frac{(At)^k}{k!}.$$

The real part of $\lambda$ sets growth or decay, and the imaginary part sets rotation. If an eigenvalue is repeated and short of eigenvectors, terms such as $t\,e^{\lambda t}$ appear.

**Worked example.** Take $\ddot x + 3\dot x + 2x = 0$, released from rest at $x=1$. The matrix has trace $-3$ and determinant $2$, so $\lambda^2 + 3\lambda + 2 = 0$ and $\lambda = -1, -2$. Matching $x(0)=1$ and $\dot x(0)=0$ gives $x = 2e^{-t} - e^{-2t}$. The fast mode dies first, so after a few time units every trajectory approaches the origin along the slow eigenvector $(1,-1)$.

### The trace–determinant plane

In two dimensions the eigenvalues depend on just two numbers, the trace $\tau$ and the determinant $\Delta$:

$$\lambda_{1,2} = \frac{\tau \pm \sqrt{\tau^2-4\Delta}}{2}.$$

So a plane holds every possible behaviour.

<figure class="fig">
<svg viewBox="0 0 760 470" role="img" aria-label="Trace-determinant plane with six miniature phase portraits">
  <path class="w2" d="M30 278L730 278L730 430L30 430Z"/>
  <path class="w1" d="M30 33L53.5 64.8L74.1 90.9L94.7 115.2L106.5 128.4L118.2 141L138.8 161.7L150.6 172.7L162.4 183.3L182.9 200.3L194.7 209.3L206.5 217.8L218.2 225.7L230 233L238.8 238.1L250.6 244.5L262.4 250.3L274.1 255.6L282.9 259.2L294.7 263.4L306.5 267.2L318.2 270.4L327.1 272.4L338.8 274.6L347.6 275.9L359.4 277.2L371.2 277.8L380 278L380 30L30 30Z"/>
  <path class="axis" d="M30 278L730 278"/>
  <path class="axis" d="M380 30L380 430"/>
  <path class="sa" d="M30 33L51.1 61.7L72.2 88.5L93.3 113.6L114.4 136.9L135.5 158.5L156.6 178.2L170.7 190.4L181.3 199L202.4 214.9L212.9 222.2L223.5 229L234 235.4L244.6 241.3L255.1 246.8L269.2 253.4L279.7 257.9L290.3 261.9L300.9 265.5L311.4 268.6L322 271.3L332.5 273.5L346.6 275.8L357.1 277L367.7 277.7L378.2 278L388.8 277.8L399.3 277.3L409.9 276.2L420.5 274.7L431 272.8L445.1 269.5L455.6 266.6L466.2 263.1L476.7 259.3L487.3 255L497.8 250.2L508.4 245L518.9 239.4L529.5 233.3L540.1 226.8L554.1 217.4L575.2 201.8L596.3 184.4L617.4 165.2L631.5 151.5L642.1 140.6L663.2 117.6L684.3 92.8L705.4 66.3L730 33"/>
  <text x="515" y="296" text-anchor="middle">trace τ = λ₁ + λ₂</text>
  <text x="388" y="40">determinant Δ = λ₁λ₂</text>
  <text x="700" y="55.6" text-anchor="end">τ² = 4Δ</text>
  <rect class="box" x="42" y="219" width="92" height="92" rx="6"/>
  <path class="s1" d="M130.9 280.9L123.7 272L118.3 266.2L113.2 261.8L110.7 260.1L108.3 259L104.7 258.2L101 258.6L96.9 260.2L89.1 264.4"/>
  <path class="f1" d="M108.3 258.5L116.2 259.7L112.7 265.2Z"/>
  <path class="s1" d="M45.1 249.1L52.3 258L57.7 263.8L62.8 268.2L65.3 269.9L67.7 271L71.3 271.8L75 271.4L79.1 269.8L86.9 265.6"/>
  <path class="f1" d="M67.7 271.5L59.8 270.3L63.3 264.8Z"/>
  <path class="s1" d="M84.9 221.3L90 233.4L93.2 241.6L95.5 248.8L96.5 254.1L96.5 257.5L95.4 260.1L93.4 261.9L89.1 264.4"/>
  <path class="f1" d="M93.7 242.9L88.1 237.2L94.2 235Z"/>
  <path class="s1" d="M91.1 308.7L86 296.6L82.8 288.4L80.5 281.2L79.5 275.9L79.5 272.5L80.6 269.9L82.6 268.1L86.9 265.6"/>
  <path class="f1" d="M82.3 287.1L87.9 292.8L81.8 295Z"/>
  <path class="s1" d="M53.2 223.8L68.3 248.5L73.8 256.7L77.6 261.8L80.5 265.1L82.6 266.5L84.4 266.7L86.9 265.6"/>
  <path class="f1" d="M68.6 249L62 244.6L67.5 241.1Z"/>
  <path class="s1" d="M122.8 306.2L107.7 281.5L102.2 273.3L98.4 268.2L95.5 264.9L93.4 263.5L91.6 263.3L89.1 264.4"/>
  <path class="f1" d="M107.4 281L114 285.4L108.5 288.9Z"/>
  <text class="th" x="88" y="328" text-anchor="middle">stable node</text>
  <path class="edge" d="M120 207.6L120 219"/>
  <circle class="fa" cx="120" cy="207.6" r="4.5"/>
  <rect class="box" x="626" y="219" width="92" height="92" rx="6"/>
  <path class="s1" d="M673.1 264.4L680.9 260.2L685 258.6L688.7 258.2L692.3 259L694.7 260.1L697.2 261.8L702.3 266.2L707.7 272L714.9 280.9"/>
  <path class="f1" d="M699 262.9L691.1 261.7L694.6 256.2Z"/>
  <path class="s1" d="M670.9 265.6L663.1 269.8L659 271.4L655.3 271.8L651.7 271L649.3 269.9L646.8 268.2L641.7 263.8L636.3 258L629.1 249.1"/>
  <path class="f1" d="M645 267.1L652.9 268.3L649.4 273.8Z"/>
  <path class="s1" d="M673.1 264.4L677.4 261.9L679.4 260.1L680.5 257.5L680.5 254.1L679.5 248.8L677.2 241.6L674 233.4L668.9 221.3"/>
  <path class="f1" d="M674.9 235.5L680.5 241.2L674.4 243.4Z"/>
  <path class="s1" d="M670.9 265.6L666.6 268.1L664.6 269.9L663.5 272.5L663.5 275.9L664.5 281.2L666.8 288.4L670 296.6L675.1 308.7"/>
  <path class="f1" d="M669.1 294.5L663.5 288.8L669.6 286.6Z"/>
  <path class="s1" d="M670.9 265.6L668.4 266.7L666.6 266.5L664.5 265.1L661.6 261.8L657.8 256.7L652.3 248.5L637.2 223.8"/>
  <path class="f1" d="M648.4 242.3L655 246.7L649.5 250.2Z"/>
  <path class="s1" d="M673.1 264.4L675.6 263.3L677.4 263.5L679.5 264.9L682.4 268.2L686.2 273.3L691.7 281.5L706.8 306.2"/>
  <path class="f1" d="M695.6 287.7L689 283.3L694.5 279.8Z"/>
  <text class="th" x="672" y="328" text-anchor="middle">unstable node</text>
  <path class="edge" d="M640 207.6L640 219"/>
  <circle class="fa" cx="640" cy="207.6" r="4.5"/>
  <rect class="box" x="184" y="46" width="92" height="92" rx="6"/>
  <path class="s1" d="M186.6 102.7L189.7 108.3L192.1 111.7L194.8 114.8L199.2 118.8L202.4 121.1L205.8 123L210.9 125.3L218 127L225 127.3L231.7 126.4L236.4 124.9L242.1 122L245.8 119.2L249.9 114.9L253 110.1L255.1 104.9L256.1 99.7L256.2 94.5L255.5 90.8L254 86.2L252.3 83.1L249.5 79.5L247.1 77.3L243.5 74.9L239.6 73.4L235.7 72.6L232.8 72.5L230 72.8L227.4 73.5L224.2 75L222 76.4L219.6 78.7L217.7 81.3L216.4 84.1L215.5 88.4L215.6 90.6L216.1 93.3L216.8 95.1L218 97.4L219.6 99.3L221.5 100.8L225.2 102.4L227.3 102.7L229.4 102.7L231.4 102.2L233.2 101.4L236 99L237.5 96.4L238 93.2L237.3 90.3L235.7 88L234.2 86.8L232.1 86.1L230.1 86.2L228.3 86.8L226.7 88.1L225.7 90L225.7 91.9L226.4 93.8L228.2 95.1L230.2 95.2L231.9 94.1L232.4 92.3L231.8 90.9L230.5 90.2L229.1 90.7L228.7 92.1"/>
  <path class="f1" d="M255.1 88.1L259.6 94.6L253.2 95.9Z"/>
  <path class="s1" d="M273.4 81.3L270.3 75.7L267.9 72.3L265.2 69.2L260.8 65.2L257.6 62.9L254.2 61L249.1 58.7L242 57L235 56.7L228.3 57.6L223.6 59.1L217.9 62L214.2 64.8L210.1 69.1L207 73.9L204.9 79.1L203.9 84.3L203.8 89.5L204.5 93.2L206 97.8L207.7 100.9L210.5 104.5L212.9 106.7L216.5 109.1L220.4 110.6L224.3 111.4L227.2 111.5L230 111.2L232.6 110.5L235.8 109L238 107.6L240.4 105.3L242.3 102.7L243.6 99.9L244.5 95.6L244.4 93.4L243.9 90.7L243.2 88.9L242 86.6L240.4 84.7L238.5 83.2L234.8 81.6L232.7 81.3L230.6 81.3L228.6 81.8L226.8 82.6L224 85L222.5 87.6L222 90.8L222.7 93.7L224.3 96L225.8 97.2L227.9 97.9L229.9 97.8L231.7 97.2L233.3 95.9L234.3 94L234.3 92.1L233.6 90.2L231.8 88.9L229.8 88.8L228.1 89.9L227.6 91.7L228.2 93.1L229.5 93.8L230.9 93.3L231.3 91.9"/>
  <path class="f1" d="M204.9 95.9L200.4 89.4L206.8 88.1Z"/>
  <text class="th" x="230" y="155" text-anchor="middle">stable spiral</text>
  <path class="edge" d="M320 70L276 70"/>
  <circle class="fa" cx="320" cy="70" r="4.5"/>
  <rect class="box" x="484" y="46" width="92" height="92" rx="6"/>
  <path class="s1" d="M528.7 91.9L529.1 93.3L530.5 93.8L531.8 93.1L532.4 91.7L531.9 89.9L530.2 88.8L528.2 88.9L526.4 90.2L525.7 92.1L525.7 94L526.7 95.9L528.3 97.2L530.1 97.8L532.1 97.9L534.2 97.2L535.7 96L537.3 93.7L538 90.8L537.5 87.6L536 85L533.2 82.6L531.4 81.8L529.4 81.3L527.3 81.3L525.2 81.6L521.5 83.2L519.6 84.7L518 86.6L516.8 88.9L516.1 90.7L515.6 93.4L515.5 95.6L516.4 99.9L517.7 102.7L519.6 105.3L522 107.6L524.2 109L527.4 110.5L530 111.2L532.8 111.5L535.7 111.4L539.6 110.6L543.5 109.1L547.1 106.7L549.5 104.5L552.3 100.9L554 97.8L555.5 93.2L556.2 89.5L556.1 84.3L555.1 79.1L553 73.9L549.9 69.1L545.8 64.8L542.1 62L536.4 59.1L531.7 57.6L525 56.7L518 57L510.9 58.7L505.8 61L502.4 62.9L499.2 65.2L494.8 69.2L492.1 72.3L489.7 75.7L486.6 81.3"/>
  <path class="f1" d="M556.5 88.1L558.4 95.9L552 94.6Z"/>
  <path class="s1" d="M531.3 92.1L530.9 90.7L529.5 90.2L528.2 90.9L527.6 92.3L528.1 94.1L529.8 95.2L531.8 95.1L533.6 93.8L534.3 91.9L534.3 90L533.3 88.1L531.7 86.8L529.9 86.2L527.9 86.1L525.8 86.8L524.3 88L522.7 90.3L522 93.2L522.5 96.4L524 99L526.8 101.4L528.6 102.2L530.6 102.7L532.7 102.7L534.8 102.4L538.5 100.8L540.4 99.3L542 97.4L543.2 95.1L543.9 93.3L544.4 90.6L544.5 88.4L543.6 84.1L542.3 81.3L540.4 78.7L538 76.4L535.8 75L532.6 73.5L530 72.8L527.2 72.5L524.3 72.6L520.4 73.4L516.5 74.9L512.9 77.3L510.5 79.5L507.7 83.1L506 86.2L504.5 90.8L503.8 94.5L503.9 99.7L504.9 104.9L507 110.1L510.1 114.9L514.2 119.2L517.9 122L523.6 124.9L528.3 126.4L535 127.3L542 127L549.1 125.3L554.2 123L557.6 121.1L560.8 118.8L565.2 114.8L567.9 111.7L570.3 108.3L573.4 102.7"/>
  <path class="f1" d="M503.5 95.9L501.6 88.1L508 89.4Z"/>
  <text class="th" x="530" y="155" text-anchor="middle">unstable spiral</text>
  <path class="edge" d="M440 70L484 70"/>
  <circle class="fa" cx="440" cy="70" r="4.5"/>
  <rect class="box" x="334" y="129" width="92" height="92" rx="6"/>
  <path class="s1" d="M376.6 189.7L380.7 190L384.2 189.4L388 187.8L391.1 185.1L393.4 181.8L394.7 178.4L395 174.8L394.4 170.7L393 167.4L390.5 164.2L387.2 161.8L383.8 160.4L379.8 160L375.7 160.6L372.4 162L369.2 164.5L367 167.4L365.4 171.2L365 175.3L365.4 178.8L367 182.6L369.6 185.8L372.4 188L376.2 189.6L379.8 190L383.9 189.5L387.2 188.2L390.5 185.8L393 182.5L394.4 179.2L395 175.2L394.7 171.6L393.2 167.8L391.1 164.8L388.4 162.5L384.7 160.7L381.1 160L377 160.2L373.6 161.4L370.6 163.3L367.8 166.2L366 169.4L365 173.4L365.1 177L366.2 180.9L368 184L370.5 186.6L373.5 188.6L377.4 189.8L381 190L384.5 189.4L388.2 187.6L391 185.3L393.1 182.4L394.6 178.6L395.1 175L394.6 171.4L393.1 167.6L391 164.7L388.2 162.4L384.5 160.6L381 160L377.4 160.2L373.5 161.4L370.5 163.4L368 166L366.2 169.1L365.1 173L365 176.6L366 180.6L367.8 183.8L370.6 186.7L373.6 188.6L377 189.8L381.1 190L384.7 189.3L388.4 187.5L391.1 185.2L393.2 182.2L394.7 178.4L395 174.8L394.4 170.8L393 167.5L390.5 164.2L387.2 161.8L383.9 160.5L379.8 160L376.2 160.4L372.4 162L369.6 164.2L367 167.4L365.4 171.2L365 174.7L365.4 178.8L367 182.6L369.2 185.5L372.4 188L375.7 189.4L379.8 190L383.8 189.6L387.2 188.2L390.5 185.8L393 182.6L394.4 179.3L395 175.2L394.7 171.6L393.4 168.2L391.1 164.9L388 162.2L384.2 160.6L380.7 160L376.6 160.3"/>
  <path class="f1" d="M395.1 171L398.3 178.3L391.8 178.3Z"/>
  <path class="s1" d="M373.9 201L377.5 201.5L381.2 201.6L384.8 201.2L388.3 200.3L391.7 198.9L394.9 197.1L397.8 194.9L399.7 193L402 190.1L403.8 187L405.2 183.6L406 181L406.6 177.4L406.6 173.7L406.4 171L405.6 167.5L404.3 164L402.6 160.8L401 158.6L398.6 155.9L396.5 154.1L393.5 152L390.3 150.4L386.8 149.2L383.2 148.5L379.6 148.3L376.9 148.5L373.3 149.2L369.8 150.4L366.6 152L363.5 154L361.5 155.8L359 158.5L357 161.5L355.4 164.8L354.2 168.3L353.5 171.8L353.3 175.5L353.7 179.1L354.2 181.8L355.1 184.4L356.6 187.7L358.5 190.8L360.9 193.6L363.6 196L366.6 198.1L369 199.3L372.5 200.6L376 201.4L379.6 201.7L382.4 201.6L386 201L389.5 199.9L392.8 198.4L395.8 196.4L398.6 194.1L400.5 192.1L402.6 189.1L404.3 185.9L405.6 182.5L406.4 178.9L406.6 176.2L406.5 172.5L406 169L404.9 165.5L403.4 162.2L401.4 159.1L399.7 157L397 154.5L394.8 152.8L391.7 151L388.3 149.7L384.7 148.8L381.1 148.4L378.4 148.4L374.8 148.9L371.3 149.8L368.7 150.8L365.5 152.6L363.3 154.2L360.6 156.7L358.3 159.5L356.4 162.6L355.3 165.1L354.4 167.7L353.6 171.2L353.3 174.9L353.6 178.5L354.1 181.2L355.2 184.7L356.7 188L358.7 191L361.1 193.8L363.1 195.6L366.1 197.7L368.5 199L371 200.1L374.5 201.1L378.1 201.6L381.8 201.6L384.5 201.3L388 200.4L390.6 199.5L393.8 197.8L396.1 196.3L398.8 193.9L401.2 191.1L403.2 188.1L404.4 185.6L405.7 182.2L406.4 178.6L406.7 175L406.4 171.4L405.7 167.8L404.4 164.4L403.2 161.9L401.2 158.9L398.8 156.1L396.1 153.7L393.8 152.2L390.6 150.5L388 149.6L384.5 148.7L381.8 148.4L378.1 148.4L374.5 148.9L371 149.9L368.5 151L366.1 152.3L363.1 154.4L361.1 156.2L358.7 159L356.7 162L355.2 165.3L354.1 168.8L353.6 171.5L353.3 175.1L353.6 178.8L354.4 182.3L355.3 184.9L356.4 187.4L358.3 190.5L360.6 193.3L363.3 195.8L365.5 197.4L368.7 199.2L371.3 200.2L374.8 201.1L378.4 201.6L381.1 201.6L384.7 201.2L388.3 200.3L391.7 199L394.8 197.2L397 195.5L399.7 193L401.4 190.9L403.4 187.8L404.9 184.5L406 181L406.5 177.5L406.6 173.8L406.4 171.1L405.6 167.5L404.3 164.1L402.6 160.9L400.5 157.9L398.6 155.9L396.6 154.1L393.6 152.1L390.3 150.4L386.9 149.2L384.2 148.7L380.6 148.3L376.9 148.5L373.3 149.2L370.7 150L367.4 151.5L364.3 153.4L361.5 155.8L359.1 158.5L357 161.5L355.4 164.8L354.2 168.2L353.7 170.9L353.3 174.5L353.5 178.2L354.2 181.7L355.4 185.2L357 188.5L359 191.5L360.8 193.5L362.8 195.4L365.8 197.5L369 199.3L372.4 200.6L375.1 201.2L378.7 201.6L382.3 201.6L385.9 201L389.4 199.9L392.7 198.4L395.8 196.5L398.6 194.1L401 191.4L402.6 189.2L404.3 186L405.6 182.5L406.4 179L406.6 176.3L406.6 172.6L406 169L405.2 166.4L403.8 163L402 159.9L399.7 157L397.8 155.1L394.9 152.9L391.7 151.1L388.3 149.7L384.8 148.8L381.2 148.4L377.5 148.5L373.9 149"/>
  <path class="f1" d="M406.7 171L409.9 178.3L403.4 178.3Z"/>
  <path class="s1" d="M371.4 211.9L376.5 212.7L381.7 212.8L386.8 212.2L390.6 211.3L394.3 210L398.9 207.8L403.2 204.9L407.1 201.4L410.4 197.5L413.2 193.1L415.4 188.4L416.9 183.5L417.7 178.4L417.8 174.5L417.4 169.4L416.3 164.3L414.5 159.4L412.7 156L409.8 151.7L406.4 147.9L402.4 144.5L398.1 141.7L394.6 140.1L389.7 138.4L384.6 137.4L379.4 137.2L374.3 137.6L369.2 138.7L364.4 140.5L360.9 142.3L356.6 145.2L352.8 148.7L349.5 152.7L347.3 155.9L345 160.5L343.4 165.4L342.6 169.2L342.2 174.4L342.4 179.6L343.4 184.6L345.1 189.5L346.7 193L349.5 197.4L352.9 201.4L356.7 204.8L361 207.7L365.6 210L369.3 211.3L374.3 212.4L379.5 212.8L383.4 212.7L388.5 211.9L393.4 210.4L398.1 208.2L402.5 205.4L406.4 202.1L409.1 199.2L412.1 195L414.5 190.5L416.3 185.6L417.4 180.6L417.8 176.7L417.7 171.5L416.9 166.4L415.8 162.7L413.8 157.9L411.1 153.5L408.8 150.4L406.1 147.6L402.1 144.3L397.7 141.6L393 139.5L388 138L382.9 137.3L379 137.2L373.9 137.7L368.8 138.8L364 140.7L359.5 143.2L356.3 145.5L352.5 149L349.2 153L347.1 156.3L344.9 160.9L343.6 164.6L342.5 169.6L342.2 174.8L342.3 178.7L343.2 183.8L344.7 188.7L346.9 193.4L349 196.7L352.2 200.7L355 203.4L359.1 206.6L363.6 209.1L368.4 211L373.5 212.3L378.6 212.8L382.5 212.8L386.3 212.3L391.4 211.1L396.2 209.2L400.7 206.7L403.8 204.4L407.6 200.9L410.9 196.9L413 193.6L415.2 188.9L416.8 184L417.6 178.9L417.8 175L417.6 171.1L416.8 166L415.2 161.1L413 156.4L410.9 153.1L407.6 149.1L403.8 145.6L400.7 143.3L396.2 140.8L391.4 138.9L386.3 137.7L382.5 137.2L378.6 137.2L373.5 137.7L368.4 139L363.6 140.9L359.1 143.4L355 146.6L352.2 149.3L349 153.3L346.9 156.6L344.7 161.3L343.5 165L342.5 170L342.2 175.2L342.4 179.1L343.3 184.2L344.9 189.1L347.1 193.7L349.2 197L352.5 201L356.3 204.5L359.5 206.8L364 209.3L368.8 211.2L373.9 212.3L379 212.8L382.9 212.7L388 212L393 210.5L397.7 208.4L402.1 205.7L406.1 202.4L408.8 199.6L411.1 196.5L413.8 192.1L415.8 187.3L416.9 183.6L417.7 178.5L417.8 173.3L417.4 169.4L416.3 164.4L414.5 159.5L412.1 155L409.1 150.8L406.4 147.9L402.5 144.6L398.1 141.8L393.4 139.6L389.7 138.4L385.9 137.6L380.8 137.2L375.6 137.4L370.5 138.4L365.6 140L361 142.3L356.7 145.2L352.9 148.6L349.5 152.6L346.7 157L345.1 160.5L343.4 165.4L342.4 170.4L342.2 175.6L342.6 180.8L343.4 184.6L345 189.5L347.3 194.1L349.5 197.3L352.8 201.3L356.6 204.8L360.9 207.7L364.4 209.5L369.2 211.3L374.3 212.4L379.4 212.8L384.6 212.6L389.7 211.6L394.6 209.9L398.1 208.3L402.4 205.5L406.4 202.1L409 199.3L412.1 195.1L414.5 190.6L416.3 185.7L417.4 180.6L417.8 175.5L417.7 171.6L416.9 166.5L415.4 161.6L413.2 156.9L410.4 152.5L407.1 148.6L403.2 145.1L398.9 142.2L394.3 140L390.6 138.7L386.8 137.8L381.7 137.2L376.5 137.3L371.4 138.1"/>
  <path class="f1" d="M417.8 171L421.1 178.3L414.6 178.3Z"/>
  <text class="th" x="433" y="217">centre</text>
  <circle class="fa" cx="380" cy="174" r="4.5"/>
  <rect class="box" x="384" y="304" width="92" height="92" rx="6"/>
  <path class="s1" d="M419.9 307.1L426.2 313.7L432 318.6L437.6 321.9L443.1 323.8L449 324.6L456.4 324.1L463.6 322.6L473.2 319.5"/>
  <path class="f1" d="M449 324.9L441.3 326.9L442.3 320.4Z"/>
  <path class="s1" d="M440.1 392.9L433.8 386.3L428 381.4L422.4 378.1L416.9 376.2L411 375.4L403.6 375.9L396.4 377.4L386.8 380.5"/>
  <path class="f1" d="M411 375.1L418.7 373.1L417.7 379.6Z"/>
  <path class="s1" d="M459.5 392.7L454.1 379.8L450.7 369L449.4 361.6L449.3 358.4L449.8 354.8L450.5 352.2L451.9 349L453.4 346.6L455.9 343.6L459 340.5L462.8 337.3L472.7 330.2"/>
  <path class="f1" d="M449.2 356.8L452.8 363.9L446.2 364.2Z"/>
  <path class="s1" d="M400.5 307.3L405.9 320.2L409.3 331L410.6 338.4L410.7 341.6L410.2 345.2L409.5 347.8L408.1 351L406.6 353.4L404.1 356.4L401 359.5L397.2 362.7L387.3 369.8"/>
  <path class="f1" d="M410.8 343.2L407.2 336.1L413.8 335.8Z"/>
  <text class="th" x="430" y="413" text-anchor="middle">saddle</text>
  <path class="edge" d="M345 366L384 366"/>
  <circle class="fa" cx="345" cy="366" r="4.5"/>
  <text class="t2" x="250" y="340" text-anchor="middle">one eigenvalue of each sign:</text>
  <text class="t2" x="250" y="357" text-anchor="middle">always unstable</text>
  <text class="th" x="235" y="182" text-anchor="middle">stable: τ &lt; 0, Δ &gt; 0</text>
</svg>
<figcaption>Every 2×2 linear system is one point of this plane. The parabola <i>τ</i>² = 4<i>Δ</i> separates real from complex eigenvalues, the horizontal axis separates saddles from the rest, and the vertical axis separates decay from growth. Each inset is an exact phase portrait for the marked point.</figcaption>
</figure>

The system is asymptotically stable exactly when $\tau<0$ and $\Delta>0$. Centres occupy only the line $\tau=0$: they are the borderline case, and the smallest amount of damping or driving turns them into spirals.

{% include lab.html id="phase-portrait" title="Phase portraits by trace and determinant" caption="Drag the dot on the left; the system is x″ = (trace) x′ − (determinant) x. Go from a stable spiral down through the parabola: the rotation slows, stops, and two straight-line solutions appear. Then cross the horizontal axis: one eigenvalue passes through zero and the node becomes a saddle. Tap the phase plane to release your own starting points." %}

### Forcing

With an input, $\dot{\mathbf x} = A\mathbf x + \mathbf b(t)$, the solution is the free response plus an accumulation of past inputs, each decaying since it arrived:

$$\mathbf x(t) = e^{At}\mathbf x(0) + \int_0^t e^{A(t-s)}\,\mathbf b(s)\,ds.$$

The integral is a [convolution](fourier-and-signals.html#convolution). When the input is a sinusoid it leads to resonance, worked through in [Oscillations & Waves](../physics/classical-mechanics/waves.html).

> **Stable does not mean shrinking.** Take $\dot x = -x + 10y$, $\dot y = -2y$. Both eigenvalues are negative, yet starting from $(0,1)$, $x(t) = 10(e^{-t}-e^{-2t})$ rises to 2.5 at $t=\ln 2$ before it decays. Eigenvalues describe $t\to\infty$; when the eigenvectors are far from orthogonal, the transient can be large enough to push a nonlinear system out of the region where the linear model holds.
{: .warning }

## Nonlinear systems and stability

Near an equilibrium $\mathbf x^\star$ of $\dot{\mathbf x} = \mathbf f(\mathbf x)$, a small displacement $\mathbf u$ obeys $\dot{\mathbf u} \approx J\mathbf u$, where $J$ is the Jacobian matrix $\partial f_i/\partial x_j$ at $\mathbf x^\star$. The recipe is: find the equilibria, compute $J$ at each, classify.

| Eigenvalues of $J$ | Conclusion for the nonlinear system |
|---|---|
| All real parts negative | Asymptotically stable: nearby starts converge |
| Any real part positive | Unstable |
| Largest real part exactly zero | Undecided; the nonlinear terms settle it |

When no eigenvalue has zero real part, the Hartman–Grobman theorem says more: near $\mathbf x^\star$ the nonlinear portrait is a continuous distortion of the linear one. The undecided case is real. The system $\dot x = -y + ax(x^2+y^2)$, $\dot y = x + ay(x^2+y^2)$ has a centre for its linear part, but $\dot r = ar^3$, so it is stable for $a<0$ and unstable for $a>0$.

**Worked example: the damped pendulum.** With $\dot\theta = \omega$ and $\dot\omega = -\sin\theta - 0.3\,\omega$, the equilibria are $\omega = 0$, $\theta = n\pi$, and

$$J = \begin{pmatrix} 0 & 1\\ -\cos\theta & -0.3\end{pmatrix}.$$

Hanging down, $\tau=-0.3$ and $\Delta=1$: a stable spiral. Upright, $\Delta=-1$: a saddle.

<figure class="fig">
<svg viewBox="0 0 740 360" role="img" aria-label="Phase portraits of a damped pendulum and the Van der Pol oscillator">
  <path class="grid" d="M50 273.2L430 273.2"/>
  <path class="grid" d="M50 169L430 169"/>
  <path class="grid" d="M50 64.8L430 64.8"/>
  <path class="grid" d="M97.2 44L97.2 294"/>
  <path class="grid" d="M192.3 44L192.3 294"/>
  <path class="grid" d="M287.4 44L287.4 294"/>
  <path class="grid" d="M382.6 44L382.6 294"/>
  <text class="t2" x="43" y="277.2" text-anchor="end">−3</text>
  <text class="t2" x="43" y="173" text-anchor="end">0</text>
  <text class="t2" x="43" y="68.8" text-anchor="end">3</text>
  <text class="t2" x="97.2" y="311" text-anchor="middle">−π</text>
  <text class="t2" x="192.3" y="311" text-anchor="middle">0</text>
  <text class="t2" x="287.4" y="311" text-anchor="middle">π</text>
  <text class="t2" x="382.6" y="311" text-anchor="middle">2π</text>
  <path class="axis" d="M50 294L430 294"/>
  <path class="axis" d="M50 44L50 294"/>
  <text class="t2" x="240" y="330" text-anchor="middle">angle θ</text>
  <text class="th" x="240" y="34" text-anchor="middle">Pendulum, θ″ = −sin θ − 0.3 θ′</text>
  <path class="s1" d="M50 57.9L68.3 70.7L79.3 77.7L87.1 81.9L92.1 84.2L101.7 87.6L111.1 89.4L115.7 89.8L122.6 89.9L131.8 89.2L150.7 86.6L160.4 85.6L170.1 85.4L177.4 85.9L187 87.7L196.3 90.8L205.1 95.1L209.4 97.6L215.4 101.9L221.1 106.4L226.3 111.2L235.6 121L244.2 132.1L251.4 143.5L254.1 148.6L256.2 153.4L257.7 157.8L259 163L259.5 166.9L259.5 170.6L259.1 174.2L258 178.5L256.7 181.9L254.5 186.2L251.7 190.5L249 193.9L245.1 198.2L241.5 201.6L237.5 204.8L233.1 207.9L224.7 212.6L219.5 214.6L215.5 215.8L211.4 216.6L207.2 217L203 217L198.8 216.6L192 214.8L188.1 213.2L184.3 211.2L178.4 207.1L172.3 201.3L167.2 194.8L163.3 188.1L160.6 181.2L159.6 177.9L158.9 173.5L158.6 168.2L159.3 162.2L160.9 156.7L163.5 151.8L166.9 147.5L171.7 143.6L176.4 141.2L181.3 139.9L185.6 139.7L189.8 140.3L193.9 141.6L197.7 143.6L201.3 146.2L204.9 149.9L207.9 154.1L210.1 158.5L211.4 162.2L212.2 166.7L212.2 170.3L211.7 174.3L210.7 177.3L208.9 180.5L206.7 183.2L204 185.2L201.6 186.3L198.5 187L195.9 187L192.8 186.4L189.8 185.2L187.2 183.4L184.8 181.1L183 178.6L180.8 173.9L180.3 171.5L180.1 168.7L180.3 166.5L181 164.1L182 162L183.4 160.3L185.9 158.6L189.1 157.8L192.3 158.3L195.4 160.1L197.7 162.5L199.2 165.4L199.8 168.3L199.5 171.3L198.4 173.7L196.4 175.4L194 175.9L191.5 175.3L189.7 173.9L188.3 171.9L187.7 169.7L187.8 167.6L188.7 165.9L190.1 164.9L191.8 164.8L193.5 165.6L194.8 167.3L195.2 169.4L194.4 171.1L193.6 171.6L192.8 171.7L191.8 171.3L191.1 170.6L190.6 169.7L190.5 168.7L190.9 167.8L191.7 167.4L192.6 167.5L193.2 168.2"/>
  <path class="f1" d="M84.5 80.6L76.5 80.2L79.5 74.4Z"/>
  <path class="s1" d="M50 89.1L72.3 108.3L82.2 115.9L88.2 119.7L92.4 122L97.7 124.1L102.9 125.4L106.7 125.9L110.4 125.9L114.2 125.5L119.3 124.5L127.3 122L144.9 114.9L153 112L161.5 109.6L168.5 108.4L177.3 108L182.6 108.4L186.1 109L193 111L201.2 114.7L208.8 119.7L212.9 123.1L216.8 126.8L223.5 134.6L228.8 142.7L232.7 150.7L234.1 154.5L235.5 159.6L236.5 166.8L236.5 170.3L236.1 174.8L234.5 181.1L233.3 184.1L231.4 187.9L229.6 190.6L226.9 194L222.1 198.4L216.7 202L210.7 204.4L204.4 205.6L198 205.4L192.8 204.2L186.8 201.5L182.3 198.5L177.5 194.1L173.6 189.1L170.5 183.7L168.5 178.2L167.3 172.8L167.1 168.4L167.6 163.5L168.7 159.7L170.7 155.7L172.8 152.8L175.9 149.9L179.4 147.9L183.2 146.8L186.5 146.5L189.8 146.8L192.9 147.7L195.9 149.2L198.7 151.1L201.6 153.8L203.6 156.5L205.5 159.9L206.6 162.8L207.3 165.7L207.6 168.6L207.3 171.9L206.7 174.4L205.6 177.1L204 179.3L202 181L200.2 182L197.8 182.8L195.8 182.9L193.4 182.6L191.5 182L189.3 180.8L187.4 179.2L185.7 177.3L183.8 173.8L182.9 169.7L183.3 166L184 164.3L184.9 162.8L186.8 161.3L189.2 160.4L191.7 160.6L194.2 161.7L196.1 163.5L197.4 165.6L198 167.9L198 170.3L197.2 172.3L195.8 173.8L194 174.3L192.2 174.1L190.7 173.2L189.5 171.7L188.8 170L188.8 168.3L189.6 166.5L190.5 165.9L191.4 165.7L192.6 166L193.7 166.7L194.3 167.9L194.5 169.1L194.2 170.4L193.3 171L192.2 170.9L191.2 170.1L190.9 168.9L191.3 168L192.2 167.7L193 168.4"/>
  <path class="f1" d="M74.1 109.7L66.3 107.7L70.4 102.6Z"/>
  <path class="s1" d="M50 110L63.5 124.6L90 156.1L94.9 160.5L96.7 161.6L98.6 162.1L100 162L101.7 161.4L105.7 158.9L127.3 140.4L138.8 131.6L148.2 125.6L156.1 121.6L161.7 119.5L166.1 118.2L172.1 117L176.7 116.6L181.2 116.7L185.8 117.3L190.3 118.3L196 120.5L202.8 124.2L209 128.8L215.5 135.3L220.8 142.4L224.8 149.6L226.3 153.3L227.9 158L229.2 164.9L229.4 168.3L229.2 172.6L228.3 177.7L226.3 183.4L223.3 188.5L219.5 192.9L215.1 196.4L210 199L204.6 200.5L199.1 200.7L194.5 200L190.1 198.5L186 196.2L182.2 193.4L178.9 190.1L175.6 185.6L173.1 180.9L171.5 176L170.8 172L170.6 167.4L171.1 163.8L172.4 159.9L174.3 156.4L176.7 153.6L179.6 151.5L182.8 150.1L185.6 149.5L189 149.5L191.8 150.1L195 151.5L197.4 153.1L200 155.4L202.2 158.2L203.8 161.1L204.7 163.7L205.3 166.3L205.5 168.8L205.3 171.6L204.8 173.8L203.7 176.1L202.6 177.8L200.9 179.3L198 180.8L194.5 181.1L191.1 180.1L188.1 178L185.9 175.2L184.5 171.7L184.2 168.2L184.9 165.2L186.7 162.8L189.1 161.6L191.7 161.6L194.3 162.9L195.8 164.5L196.9 166.6L197.4 168.8L197 171L196 172.7L194.4 173.6L192.5 173.5L190.7 172.5L189.5 170.5L189.2 168.4L190.2 166.6L190.9 166.2L191.8 166.1L192.8 166.5L193.6 167.1L194.1 168.1L194.2 169.2L194 170.1L193.3 170.7L192.4 170.7L191.6 170.2"/>
  <path class="f1" d="M67.2 128.9L60 125.5L64.9 121.2Z"/>
  <path class="s1" d="M430 280.1L410.6 279.9L397.8 278.5L391.4 277.2L385.2 275.5L379 273.4L370.1 269.4L358.8 262.9L353.4 259.3L345.8 253.6L334.2 243.9L310.2 222.4L301.5 215.5L296.3 212L292.6 209.9L289.1 208.3L284.6 206.9L280.3 206.1L276 206L271.6 206.6L267.2 207.6L259.1 210.6L240.4 219.3L232.8 222.4L224.9 225.1L218.2 226.6L209.8 227.5L203 227.2L196.3 226L188.1 223.2L180.5 219.1L173.6 213.9L169.9 210.4L166.4 206.7L160.5 199L155.9 191.2L154.1 187.3L152.3 182.2L151.3 178.5L150.5 173.7L150.3 170.2L150.4 165.6L151.5 159.2L153.8 153.3L157 147.9L159.6 144.6L161.9 142.4L165.1 139.7L167.8 138L173.4 135.4L179.4 134L185.6 133.9L190.6 134.8L195.5 136.6L200 139.2L204.9 143.2L208.4 147L211.8 152.1L214.3 157.3L215.8 162.6L216.5 167L216.4 171.1L215.9 175L214.4 179.3L212.7 182.4L210.1 185.6L206.9 188.1L203.4 189.8L200.4 190.5L197.2 190.7L194.1 190.2L190.5 189L187.7 187.4L184.7 184.9L182.5 182.6L180.4 179.4L179.1 176.6L178.1 173.2L177.7 170.4L177.7 167.2L178.3 164.2L179.4 161.6L180.9 159.4L182.7 157.6L184.5 156.6L186.3 155.9L188.2 155.6L190.6 155.7L192.5 156.2L194.6 157.3L196.6 158.7L198.2 160.4L200.2 163.8L201.2 167.3L201.2 170.7L200.1 173.9L198.6 175.7L196.4 177L194 177.3L191.5 176.6L189.3 175L187.7 172.8L186.8 170.2L186.9 167.7L187.6 165.8L189 164.4L190.7 163.8L192.6 164.2L193.8 164.9L194.8 166L195.5 167.4L195.8 168.9L195.5 170.5L194.7 171.6L193.5 172.2L192.2 172L190.9 171.1L190.2 169.6L190.3 168.1L191.2 167.1L192.5 167.2L193.4 168.1L193.6 169.4L192.8 170.2"/>
  <path class="f1" d="M391.4 277.2L399.3 275.9L397.7 282.2Z"/>
  <path class="s1" d="M430 241.9L414.9 244.5L408.2 245L401.6 245.1L395 244.5L388.4 243.3L384.1 242.1L377.9 239.8L371.8 236.8L366 233.3L360.6 229.4L355.5 225.1L350.8 220.6L345.1 214.5L340.2 208.3L336 202.2L330.3 192.2L327.9 186.8L326.1 181.7L325.1 178.1L324.4 173.5L324.1 169L324.3 164.8L325.1 160.6L326.3 156.6L328 152.7L330.1 148.9L333.3 144.3L336.4 140.7L339.9 137.3L343.8 134.1L350.2 130L357.4 126.8L361.1 125.6L364.9 124.8L371.4 124.4L377.8 125.1L381.6 126.1L385.3 127.5L391.1 130.6L397.4 135.4L402 140.1L406.5 146.2L409.4 151.5L411.9 158L413.3 164.3L413.6 170.3L412.9 176L410.8 182L408.7 185.8L405.4 189.7L401.5 192.7L397.9 194.6L394.1 195.8L389.3 196.2L384.6 195.6L380.1 194L376.6 192L373.4 189.5L370.7 186.6L367.9 182.7L366.2 179.2L364.8 175L364.2 171.5L364.1 167.5L364.5 164.4L365.4 161.5L366.7 158.9L368.7 156.3L370.7 154.6L373.3 153.1L375.7 152.4L378.6 152.2L381 152.5L383.4 153.3L385.6 154.4L388 156.2L389.7 158L391.4 160.4L392.7 163L393.5 165.7L393.9 167.9L393.8 170.4L393.5 172.4L392.7 174.5L391.6 176.3L390.2 177.7L388.6 178.7L386.8 179.3L383.8 179.3L380.7 178.1L378.1 175.8L376.4 173L375.7 170.5L375.6 167.8L376.3 165.5L377.7 163.7L379.4 162.8L381.3 162.6L383.3 163.1L385 164.4L386.2 166.1L386.8 168.2L386.8 170.1L386 171.8L385 172.7L383.7 173L382.5 172.8L381.3 172.1L380.3 170.8L379.9 169.4L380 168.1L380.7 167L381.8 166.5L383.1 166.9L384 168L384.2 169.4L383.5 170.4L382.3 170.4L381.5 169.2L381.6 168.5L382 168.1"/>
  <path class="f1" d="M403.8 245.1L411.2 242L411.1 248.6Z"/>
  <path class="s1" d="M162 50.9L168.9 51.5L175.7 52.4L185.8 54.6L195.6 57.8L202 60.5L208.3 63.6L217.2 68.9L228.4 76.6L238.7 84.7L262.4 104.4L271.3 111.1L276.2 114.3L280.9 116.9L285.3 118.9L289.6 120.4L293.8 121.4L299.3 121.9L303.5 121.7L309 121L319 118.2L336.3 111.9L344.8 109.2L353.6 107.1L360.9 106.2L370.1 106.2L377.3 107.4L384.4 109.6L391.1 112.7L399 117.7L403.3 121.2L407.3 124.9L414.3 132.9L419.9 141.2L424 149.3L425.6 153.3L427.1 158.4L427.9 162.1L428.4 166.9L428.4 170.4L428 174.9L426.4 181.2L425.2 184.3L423.2 188.1L421.4 190.9L418.7 194.3L413.8 198.9L410.2 201.5L407.3 203.1L401.1 205.5L394.6 206.7L388 206.4L382.7 205.1L377.6 202.8L372.9 199.8L367.9 195.4L363.7 190.3L360.5 184.8L358.2 179.2L356.9 173.6L356.6 169.1L357 164L358 160.1L359.9 155.9L362.1 152.8L365.2 149.8L368.7 147.6L372.6 146.3L375.9 145.8L379.3 146.1L382.6 146.9L386.3 148.6L389.1 150.6L392.1 153.4L394.2 156.1L396.1 159.6L397.3 162.6L398.1 166.2L398.3 169.2L397.9 172.5L397.1 175.5L395.7 178.1L393.9 180.2L391.8 181.8L389.9 182.7L387.4 183.3L385.3 183.3L382.9 182.8L380.9 182L378.8 180.6L376.9 178.9L375.3 176.9L373.6 173.2L372.9 169.4L373.4 165.6L375 162.7L376.9 161L379.3 160.2L381.9 160.3L384.5 161.5L386.4 163.3L387.9 165.8L388.5 168.4L388.3 171L387.3 172.8L385.7 174.1L383.7 174.5L381.7 173.9L380.4 172.8L379.4 171.4L378.9 169.7L378.9 168.2L379.5 166.7L380.6 165.8L381.9 165.6L383.2 166.1L384.4 167.3L384.9 169L384.4 170.4L383.3 171.1L381.9 170.7L381.2 169.4L381.5 168L382 167.7L382.7 167.8"/>
  <path class="f1" d="M202 60.5L194 60.3L196.9 54.4Z"/>
  <path class="s1" d="M252.9 290.5L224.7 289.8L210.7 288.4L203.8 287.1L196.9 285.3L190.2 283.1L183.7 280.5L177.3 277.4L171.1 273.9L159.3 266.3L148.4 258.1L123.3 237.7L113.8 230.7L108.6 227.4L103.6 224.6L95.8 221.5L91.3 220.3L86.8 219.7L82.4 219.6L78 219.9L73.5 220.6L67.4 222.1L51.2 227.4"/>
  <path class="f1" d="M210.7 288.4L218.4 286.4L217.3 292.8Z"/>
  <path class="s2" d="M97.2 169L112.5 189.3L123.8 203.6L134.3 216L143.5 226.1L152.7 235.1L162.2 243.3L170.6 249.5L179.7 254.9L188 258.8L195.5 261.4L203.1 263.3L210.8 264.5L217.3 264.9L225.1 265L251 263.4L261.3 263.2L271.5 264L280.6 265.8L285.9 267.3L291.3 269.2L302.5 274.4L314.3 281.2L333.6 293.8"/>
  <path class="s2" d="M97.2 169L81.6 148.4L70.1 133.8L59.4 121.2L50.1 111.1"/>
  <path class="s2" d="M287.4 169L311 199.7L320.3 211.1L328.6 220.5L336.9 229.3L344.7 236.8L352.5 243.3L360.9 249.5L368.8 254.3L375.9 257.8L384.5 261.1L392.1 263.1L399.8 264.3L408.9 265L418 264.9L429.7 264.2"/>
  <path class="s2" d="M287.4 169L272.1 148.7L260.8 134.4L250.3 122L241.1 111.9L231.9 102.9L222.4 94.7L214 88.5L204.9 83.1L196.6 79.2L189.2 76.6L181.5 74.7L173.8 73.5L167.3 73.1L159.5 73L133.6 74.6L123.4 74.8L113.1 74L104 72.2L98.7 70.7L93.3 68.8L82.1 63.6L70.3 56.8L51.1 44.2"/>
  <circle class="box" cx="97.2" cy="169" r="5"/>
  <circle class="box" cx="287.4" cy="169" r="5"/>
  <circle class="fa" cx="192.3" cy="169" r="5"/>
  <circle class="fa" cx="382.6" cy="169" r="5"/>
  <path class="grid" d="M480 258.3L720 258.3"/>
  <path class="grid" d="M480 169L720 169"/>
  <path class="grid" d="M480 79.7L720 79.7"/>
  <path class="grid" d="M520 44L520 294"/>
  <path class="grid" d="M600 44L600 294"/>
  <path class="grid" d="M680 44L680 294"/>
  <text class="t2" x="473" y="262.3" text-anchor="end">−3</text>
  <text class="t2" x="473" y="173" text-anchor="end">0</text>
  <text class="t2" x="473" y="83.7" text-anchor="end">3</text>
  <text class="t2" x="520" y="311" text-anchor="middle">−2</text>
  <text class="t2" x="600" y="311" text-anchor="middle">0</text>
  <text class="t2" x="680" y="311" text-anchor="middle">2</text>
  <path class="axis" d="M480 294L720 294"/>
  <path class="axis" d="M480 44L480 294"/>
  <text class="t2" x="600" y="330" text-anchor="middle">x</text>
  <text class="th" x="600" y="34" text-anchor="middle">Van der Pol, μ = 1</text>
  <path class="s1" d="M604 169L603.3 171.1L601.2 173.5L598.2 175.6L594.7 177.3L591.4 178.3L588 178.6L585 178.2L582.4 177.1L580.5 175.6L579.2 173.6L578.3 171.2L578.1 168.6L578.5 165.8L579.4 162.9L580.9 159.9L583.1 156.6L588.3 150.5L595 144.3L602.4 138.6L609.9 134L616.2 131L622.5 129.1L628 128.6L633.4 129.2L636.5 130.2L639.6 131.7L642.5 133.7L645.3 136L647.8 138.8L650.5 142.4L652.8 146.2L654.8 150.2L656.4 154.2L657.7 158.7L658.6 162.9L659.1 167.2L659.1 171.2L658.6 174.7L657.7 177.8L656.3 181L654.5 183.9L652.3 186.6L645.9 192.6L605.8 224.6L594.6 232.9L585.6 238.4L577.9 241.8L571 243.5L567 243.8L563.9 243.6L559 242.4L555.1 240.7L551.3 238.3L547.6 235.1L544.2 231.4L540.1 226L536.5 219.9L533.3 213.6L530 205.8L527 197.1L524.4 188.1L522.8 180.3L521.9 173.2L521.8 167.1L522.4 162.1L523.9 158.1L526.2 154.8L529.9 151.7L534.7 148.8L552.1 139.5L563.7 132.3L573.9 124.9L597.3 106.5L607.1 99.5L611.9 96.5L616.9 93.8L622 91.6L626.2 90.3L632.6 89.5L637.9 89.9L641.1 90.7L644.2 92L649.3 95.1L654.1 99.5L659.5 106.1L664.3 113.8L669 123.5L672.8 133.3L675.7 142.5L678.1 151.8L679.7 161.2L680.3 168.4L679.9 174.1L678.6 178.9L676.4 182.4L673.8 184.9L670.3 187.2L649.9 197.6L636.9 205.6L624.9 214.2L599.1 234.3L588 241.8L581 245.4L574.7 247.6L568.3 248.7L563 248.4L558.7 247.4L554.6 245.6L550.5 242.9L546.6 239.5L542.9 235.4L538.7 229.4L535.6 224.1L532.1 217.1L528.6 208.7L525.3 199.1L522.6 189.3L520.8 181L519.9 173.5L519.7 167.2L520.4 162.1L521.8 158.2L524.4 154.7L528.4 151.5L551.2 139.7L558.4 135.5L565.6 130.7L576.3 122.9L599.1 105L608.1 98.6L616.9 93.6L621.1 91.8L625.2 90.4L631.6 89.3L637 89.6L640.2 90.3L643.3 91.4L648.5 94.3L653.4 98.5L658.8 104.9L663.7 112.5L667.9 120.8L672 130.7L675.1 140.1L677.7 149.7L679.6 159.6L680.3 167.2L680 173.8L678.8 178.6L676.6 182.3L674 184.7L670.6 187.1L650 197.6L636.4 205.9L624.3 214.6L600.1 233.6L593.8 238.1L588.1 241.7L581 245.3L574.8 247.6L568.4 248.7L563 248.4L558.8 247.4L554.6 245.6L550.6 243L546.7 239.6L543 235.4L539.5 230.7L536.4 225.5L532.8 218.7L529.1 210.2L526.1 201.9L523.5 192.9L521.6 185.1L520.3 177.5L519.7 170.8L519.8 165.2L520.8 160.7L521.8 158.2L523.1 156.2L524.7 154.3L527 152.5L531.9 149.6L550.4 140.2L562.1 133.1L574.5 124.3L600.8 103.8L611.9 96.3L618.9 92.7L625.2 90.4L631.6 89.3L636.9 89.6L642.2 90.9L647.4 93.6L652.3 97.5L657.9 103.7L663.6 112.4L668.5 122.1L672.9 133.3L676.8 146.2L679.3 157.8L680.3 167.8L680.2 171.8L679.7 175.4L678.9 178.3L677.6 180.8"/>
  <path class="s1" d="M488 61.9L492 78.8L496.3 95.2L500.8 109.4L505.1 120.8L509.2 129.3L513.6 136.1L517.7 140.4L519.9 141.9L522.4 143.2L525.1 144L528.1 144.3L531.5 144.2L534.8 143.7L542.6 141.5L551.7 137.5L560.3 132.7L569.2 126.7L578.4 119.9L599.1 103.7L610.2 96L616.2 92.6L621.5 90.3L626.8 88.7L631.2 88L634.4 87.9L637.7 88.3L643.1 89.9L648.3 92.8L651.3 95.1L654.2 97.9L659.7 104.7L664.6 112.6L669.4 122.6L673.3 132.6L675.9 140.8L678.2 149.3L679.8 157.6L680.7 165L680.9 170.7L680.3 175.4L678.9 179.5L676.8 182.6L674.4 184.8L671 187.1L650.4 197.4L637 205.6L624.9 214.2L600.1 233.6L590 240.6L585.1 243.4L580 245.8L574.8 247.6L570.5 248.5L565.2 248.7L559.8 247.8L554.6 245.6L550.5 243L545.7 238.6L541.2 233.1L537.1 226.9L532.8 218.6L528.6 208.7L524.5 196.6L521.8 186.1L520.1 175.9L519.6 168.3L520.3 162.1L522.1 157.6L523.4 155.7L525.1 154L530.1 150.5L549.6 140.6L562.6 132.8L575 123.9L599.9 104.4L609 98.1L617.9 93.1L622 91.4L626.2 90.2L632.6 89.3L638 89.7L641.1 90.6L644.3 91.8L649.4 95L654.2 99.4L658.7 104.8L663.6 112.4L667.8 120.7L671.9 130.6L675.1 140L677.7 149.6L679.4 158.7L680.3 166.5L680.2 172.8L679.1 177.6L677.1 181.6L674.5 184.4L670.9 186.9L649.6 197.8L642.6 201.9L636 206.2L624.4 214.6L601 232.9L591.1 239.9L582.2 244.8L578 246.6L573.8 247.8L568.5 248.7L563.1 248.5L557.8 247.1L553.7 245.1L548.7 241.4L544 236.6L539.6 230.8L535.7 224.3L530.9 214.5L527.1 204.7L523.5 193.1L521 182.2L519.8 172.9L519.8 165.7L520.9 160.4L521.9 157.9L523.2 156L525.7 153.5L529.3 151L550 140.4L563.5 132.2L575.6 123.4L598.9 105.1L608.9 98.1L617.8 93.2L625.1 90.5L631.5 89.3L636.8 89.5L642.1 90.9L647.3 93.5L652.2 97.4L656.9 102.4L662 109.7L666.4 117.8L670.8 127.6L674.2 137.3L677.1 147.3L679.3 157.7L680.2 165.8L680.2 172.8L679 178L677 181.8L674.3 184.5L670.7 187L649.6 197.8L642.6 201.9L636 206.2L624.4 214.6L600.2 233.5L590.2 240.4L584.3 243.8L579.2 246.1L573.9 247.8L568.6 248.7L563.2 248.5L557.9 247.1L552.8 244.5L548.8 241.5L545 237.7L540.5 232.1L536.5 225.8L532.2 217.5L528.1 207.6L524.6 196.9L521.9 186.3L520.2 176.8L519.7 169L520.2 163L520.9 160.4L521.8 158.2L523 156.2L524.5 154.6L526.8 152.6L529.8 150.7L550 140.4L563 132.5L575 123.9L599.7 104.5L610.8 97L616.7 93.7L621.8 91.5L627.1 90L631.4 89.3L634.6 89.3L637.8 89.7L641 90.5L644.1 91.8L647.2 93.5L650.2 95.7L653.1 98.3L655.9 101.3L658.6 104.6L661.9 109.6L667.1 119.1L671.8 130.3L675.8 142.3L677.9 150.6L679.4 158.5L680.2 165L680.3 170.7L679.8 175L678.7 178.9L676.8 182L674.1 184.7L668.7 188.1L649.3 198L638.5 204.5L625.7 213.6L596.8 236L589.3 241L582.3 244.8L578.2 246.5L574 247.8L569.7 248.6L565.4 248.7L561.2 248.1L558 247.1L553.8 245.2L550.8 243.1"/>
  <path class="s1" d="M712 276.1L708 259.2L703.7 242.8L699.2 228.6L694.9 217.2L690.8 208.7L686.4 201.9L682.3 197.6L680.1 196.1L677.6 194.8L674.9 194L671.9 193.7L668.5 193.8L665.2 194.3L657.4 196.5L648.3 200.5L639.7 205.3L630.8 211.3L621.6 218.1L600.9 234.3L589.8 242L583.8 245.4L578.5 247.7L573.2 249.3L568.8 250L565.6 250.1L562.3 249.7L556.9 248.1L551.7 245.2L548.7 242.9L545.8 240.1L540.3 233.3L535.4 225.4L530.6 215.4L526.7 205.4L524.1 197.2L521.8 188.7L520.2 180.4L519.3 173L519.1 167.3L519.7 162.6L521.1 158.5L523.2 155.4L525.6 153.2L529 150.9L549.6 140.6L563 132.4L575.1 123.8L599.9 104.4L610 97.4L614.9 94.6L620 92.2L625.2 90.4L629.5 89.5L634.8 89.3L640.2 90.2L645.4 92.4L649.5 95L654.3 99.4L658.8 104.9L662.9 111.1L667.2 119.4L671.4 129.3L675.5 141.4L678.2 151.9L679.9 162.1L680.4 169.7L679.7 175.9L677.9 180.4L676.6 182.3L674.9 184L669.9 187.5L650.4 197.4L637.4 205.2L625 214.1L600.1 233.6L591 239.9L582.1 244.9L578 246.6L573.8 247.8L567.4 248.7L562 248.3L558.9 247.4L555.7 246.2L550.6 243L545.8 238.6L541.3 233.2L536.4 225.6L532.2 217.3L528.1 207.4L524.9 198L522.3 188.4L520.6 179.3L519.7 171.5L519.8 165.2L520.9 160.4L522.9 156.4L525.5 153.6L529.1 151.1L550.4 140.2L557.4 136.1L564 131.8L575.6 123.4L599 105.1L608.9 98.1L617.8 93.2L622 91.4L626.2 90.2L631.5 89.3L636.9 89.5L642.2 90.9L646.3 92.9L651.3 96.6L656 101.4L660.4 107.2L664.3 113.7L669.1 123.5L672.9 133.3L676.5 144.9L679 155.8L680.2 165.1L680.2 172.3L679.1 177.6L678.1 180.1L676.8 182L674.3 184.5L670.7 187L650 197.6L636.5 205.8L624.4 214.6L601.1 232.9L591.1 239.9L582.2 244.8L574.9 247.5L568.5 248.7L563.2 248.5L557.9 247.1L552.7 244.5L547.8 240.6L543.1 235.6L538 228.3L533.6 220.2L529.2 210.4L525.8 200.7L522.9 190.7L520.7 180.3L519.8 172.2L519.8 165.2L521 160L523 156.2L525.7 153.5L529.3 151L550.4 140.2L557.4 136.1L564 131.8L575.6 123.4L599.8 104.5L609.8 97.6L615.7 94.2L620.8 91.9L626.1 90.2L631.4 89.3L636.8 89.5L642.1 90.9L647.2 93.5L651.2 96.5L655 100.3L659.5 105.9L663.5 112.2L667.8 120.5L671.9 130.4L675.4 141.1L678.1 151.7L679.8 161.2L680.3 169L679.8 175L679.1 177.6L678.2 179.8L677 181.8L675.5 183.4L673.2 185.4L670.2 187.3L650 197.6L637 205.5L625 214.1L600.3 233.5L589.2 241L583.3 244.3L578.2 246.5L572.9 248L568.6 248.7L565.4 248.7L562.2 248.3L559 247.5L555.9 246.2L552.8 244.5L549.8 242.3L546.9 239.7L544.1 236.7L541.4 233.4L538.1 228.4L532.9 218.9L528.2 207.7L524.2 195.7L522.1 187.4L520.6 179.5L519.8 173L519.7 167.3L520.2 163L521.3 159.1L523.2 156L525.9 153.3L531.3 149.9L550.7 140L561.5 133.5L574.3 124.4L603.2 102L610.7 97L617.7 93.2L621.8 91.5L626 90.2L630.3 89.4L634.6 89.3L638.8 89.9L642 90.9L646.2 92.8L649.2 94.9"/>
  <path class="s1" d="M576 288L569.5 289.8L566.3 290.2L563 290.2L559.8 289.8L556.5 288.9L551.7 286.8L547.1 283.6L544 280.8L541 277.6L535.4 269.9L530.2 260.9L524.4 248.3L518.7 232.6L513.5 215.2L509.5 198.3L506.7 182.5L505.6 170.3L505.7 165.8L506.2 162.4L507 159.7L508.4 157.4L510.5 155.5L513.3 154L530.6 148.2L538.4 145.2L547.4 141.1L556.3 136.2L563.9 131.4L572 125.7L603.6 101.3L610.1 97L616.1 93.6L622.3 90.9L628.7 89.2L631.9 88.9L635.1 88.9L640.5 89.9L645.7 92.2L649.8 94.9L653.7 98.4L658.3 103.7L662.4 109.9L666.2 116.7L670.1 125.3L673.2 133.7L676.5 144.2L678.6 153.2L680 161.6L680.5 169.3L680 174.8L678.7 179.1L676.5 182.5L673 185.6L668.2 188.5L650.1 197.6L638 204.8L625.1 214.1L599.4 234.1L593.1 238.6L587.3 242.2L581.3 245.2L575 247.5L569.7 248.6L564.4 248.6L560.1 247.8L557 246.7L552.8 244.6L549.8 242.4L546.9 239.8L543.2 235.7L540.6 232.2L537.3 227.2L534.3 221.8L531 214.8L528.2 207.7L525.8 200.9L521.9 186.4L520.6 179.5L519.9 173.8L519.7 166.3L520.2 163L520.8 160.4L521.9 158L523.2 156L524.9 154.2L527 152.5L531.8 149.6L550.3 140.2L562 133.2L574.9 124L600.5 103.9L606.9 99.5L612.6 95.9L619.7 92.3L626 90.2L632.4 89.3L637.7 89.7L643 91.3L647.1 93.4L651.1 96.4L655.8 101.2L660.2 106.9L664.2 113.4L668.3 121.8L671.8 130.2L675 139.7L677.9 150.5L679.5 159.4L680.3 167.6L680.1 173.6L678.8 178.5L676.6 182.2L673.2 185.3L668.2 188.4L649.3 198L637.6 205.1L625.1 214L600.4 233.4L590.3 240.3L585.4 243.2L580.4 245.6L576.2 247.2L572 248.2L568.8 248.6L565.5 248.7L560.2 247.8L557 246.8L553.9 245.2L548.9 241.6L544.2 236.9L539 229.9L534.4 221.9L529.9 212L526.3 202.3L523.6 193.3L521.5 184.4L520 175.3L519.7 169.1L520.1 163.5L521.3 159.2L523.5 155.6L526.1 153.2L529.5 150.9L549.9 140.5L563.4 132.2L575.5 123.5L600.5 104L611.6 96.5L617.6 93.3L623.8 90.8L629.1 89.6L634.4 89.3L639.8 90.1L645 92.2L649.1 94.8L653.9 99.1L658.4 104.4L662.6 110.6L666.3 117.4L670.1 125.9L673.7 135.6L677 147L679.3 157.5L680.3 166.3L680.2 172.6L679 177.9L678.1 180L676.8 182L673.5 185.2L668.2 188.4L649.3 197.9L637.6 205.1L625.2 214L599.6 234L588.5 241.5L582.5 244.7L576.3 247.2L571 248.4L565.6 248.7L561.3 248.1L558.2 247.2L554 245.3L551 243.3L548 240.8L544.3 237L541.6 233.6L538.2 228.7L535.2 223.4L532.4 217.8L529.4 210.7L526.8 203.8L524.3 195.9L522.4 188.7L520.9 181.5L520 175.4L519.7 167.4L520 164L520.6 161.2L521.6 158.6L522.8 156.5L524.5 154.6L526.7 152.7L531.8 149.6L550.7 140.1L562.4 132.9L574.8 124L600.4 104L606.7 99.6L612.5 96L619.5 92.4L625.8 90.3L632.2 89.3L637.6 89.7L641.8 90.8L644.9 92.2L648 94L651 96.3L653.8 99L657.5 103.2L663.3 111.9L668.9 123L671.7 130L674.1 136.9L677.8 150.3L680 162.6L680.3 169.4L679.9 174.9L678.5 179.1L676.3 182.6L673.7 185L670 187.4L649.7 197.7"/>
  <path class="s2" d="M675.4 141.1L677.5 149L679 156.3L680 162.8L680.3 168.4L680.1 173.2L679.3 177.1L677.9 180.3L675.9 183L673.4 185.2L670.2 187.3L650 197.6L636.8 205.6L624.8 214.3L600.3 233.4L590.7 240.1L581.8 245L577.7 246.7L574 247.8L569.8 248.6L565.5 248.7L561.2 248.1L557.5 246.9L553.4 244.9L549.8 242.4L546.5 239.3L542.8 235.2L539.4 230.4L535.8 224.6L532.6 218.3L529.6 211.3L526.7 203.6L524.3 195.7L522.3 188.1L520.7 180.4L519.7 170.7L519.7 166.6L520.2 163.1L521 160.1L522.1 157.6L523.7 155.4L525.8 153.4L531.3 149.9L551.3 139.7L562.4 132.9L574.9 124L600.5 104L611.1 96.8L617 93.5L622.2 91.4L626.9 90L631.7 89.3L636 89.4L640.3 90.3L644.5 91.9L648 94L652 97.2L655.7 101.1L659.3 105.6L662.6 110.6L666.3 117.4L669.5 124.4L672.5 132.2L675.3 140.8L677.6 149.3L679.2 157.5L680.2 164.9L680.3 170.8"/>
  <text class="t2" x="608" y="75.3" text-anchor="middle">limit cycle</text>
  <text class="t2" x="50" y="350">Filled dots: stable equilibria. Open dots: saddles. Vertical axes: velocity.</text>
</svg>
<figcaption>Two nonlinear phase portraits, integrated numerically. Left: for the damped pendulum, linearisation predicts a stable spiral at <i>θ</i> = 0 and 2π and a saddle at <i>θ</i> = ±π; the orange separatrices run into the saddles and divide the starting points that settle in one well from those that go over the top. Right: Van der Pol trajectories from inside and outside approach the same closed orbit, something no linear system can do.</figcaption>
</figure>

### Lyapunov functions

Linearisation is local. To show that a whole region converges, find a function $V$ that is positive except at the equilibrium and never increases along trajectories. For the pendulum the energy works: $V = \tfrac12\omega^2 + 1-\cos\theta$ gives $\dot V = -0.3\,\omega^2 \le 0$. Energy is only stationary while $\omega=0$, and the pendulum cannot stay at $\omega = 0$ except at an equilibrium, so it must settle (LaSalle's principle). No solution formula was needed. The same argument, with $V$ chosen by the designer, is a standard way to prove that a feedback controller is stable. Gradient flow $\dot{\mathbf x} = -\nabla f$ has $V = f - f^\star$, which connects this page to [optimisation](optimization.html).

### Limit cycles, and why chaos needs three dimensions

A limit cycle is an isolated closed orbit: a self-sustained oscillation whose amplitude is set by the system, not by the start. Heartbeats, bowed strings and clocks behave this way. In the plane, trajectories cannot cross, so there is little else they can do. The Poincaré–Bendixson theorem makes this exact: a bounded trajectory that stays away from equilibria must approach a closed orbit. Chaos in an autonomous system therefore needs at least three dimensions, where trajectories can pass over and under each other. [Chaos & Nonlinear Dynamics](../physics/classical-mechanics/chaos-and-computational.html) continues from there.

## Numerical methods

A solver replaces the curve by short steps of size $h$. **Euler's method** follows the current slope, $y_{n+1} = y_n + hf(t_n, y_n)$. **Runge–Kutta** methods sample the slope several times within the step and combine the samples so that more terms of the Taylor series agree. The classical fourth-order method is

$$y_{n+1} = y_n + \tfrac h6(k_1+2k_2+2k_3+k_4),$$

$$k_1 = f(t_n,y_n),\quad k_2 = f(t_n+\tfrac h2, y_n+\tfrac h2k_1),\quad k_3 = f(t_n+\tfrac h2, y_n+\tfrac h2k_2),\quad k_4 = f(t_n+h, y_n+hk_3).$$

A method has *order* $p$ if its error at a fixed time shrinks like $h^p$. For $y'=y(1-y)$, $y(0)=0.1$, the error at $t=5$ is:

| Step $h$ | Euler (order 1) | Midpoint (order 2) | RK4 (order 4) |
|---|---|---|---|
| 0.5 | 8.4e-3 | 3.1e-3 | 5.0e-5 |
| 0.25 | 3.8e-3 | 7.2e-4 | 2.9e-6 |
| 0.125 | 1.8e-3 | 1.7e-4 | 1.8e-7 |
| 0.0625 | 8.8e-4 | 4.3e-5 | 1.1e-8 |

Halving the step divides the error by about 2, 4 and 16. RK4 costs four evaluations per step, but at $h=0.5$ it already beats Euler at $h=0.0625$ by a factor of 17 for half the work. Reproducing such a table is also the best test of a solver you wrote yourself: if the ratios are wrong, there is a bug.

Production solvers choose $h$ themselves. An *embedded pair* computes two answers of different order from the same evaluations, uses their difference as an error estimate, and accepts, shrinks or grows the step to meet a tolerance. SciPy's default `RK45` is the Dormand–Prince 5(4) pair.

### Stiffness

Accuracy is not the only limit on $h$. Apply Euler to $y'=\lambda y$ with $\lambda<0$: each step multiplies by $1+h\lambda$, so the numerical solution decays only if $h < 2/\lvert\lambda\rvert$. RK4's limit is $2.785/\lvert\lambda\rvert$, hardly better. A system with one mode that decays in a microsecond forces microsecond steps for as long as you integrate, even though that mode vanished long ago. Such a problem is called **stiff**: stability, not accuracy, dictates the step.

<figure class="fig">
<svg viewBox="0 0 760 350" role="img" aria-label="Stability regions of three methods and a stiff test problem">
  <path class="grid" d="M45 286.2L365 286.2"/>
  <path class="grid" d="M45 169L365 169"/>
  <path class="grid" d="M45 51.8L365 51.8"/>
  <path class="grid" d="M54.1 44L54.1 294"/>
  <path class="grid" d="M99.9 44L99.9 294"/>
  <path class="grid" d="M145.6 44L145.6 294"/>
  <path class="grid" d="M191.3 44L191.3 294"/>
  <path class="grid" d="M237 44L237 294"/>
  <path class="grid" d="M282.7 44L282.7 294"/>
  <path class="grid" d="M328.4 44L328.4 294"/>
  <text class="t2" x="38" y="290.2" text-anchor="end">−3</text>
  <text class="t2" x="38" y="173" text-anchor="end">0</text>
  <text class="t2" x="38" y="55.8" text-anchor="end">3</text>
  <text class="t2" x="54.1" y="311" text-anchor="middle">−4</text>
  <text class="t2" x="99.9" y="311" text-anchor="middle">−3</text>
  <text class="t2" x="145.6" y="311" text-anchor="middle">−2</text>
  <text class="t2" x="191.3" y="311" text-anchor="middle">−1</text>
  <text class="t2" x="237" y="311" text-anchor="middle">0</text>
  <text class="t2" x="282.7" y="311" text-anchor="middle">1</text>
  <text class="t2" x="328.4" y="311" text-anchor="middle">2</text>
  <path class="axis" d="M45 294L365 294"/>
  <path class="axis" d="M45 44L45 294"/>
  <text class="t2" x="205" y="330" text-anchor="middle">Re(hλ)</text>
  <text class="th" x="205" y="34" text-anchor="middle">Stability regions</text>
  <path class="axis" d="M237 44L237 294"/>
  <path class="s1" d="M237 169L236.8 165.3L236.2 161.6L235.2 158L233.8 154.6L232 151.2L229.8 148L227.3 145L224.5 142.2L220.3 138.8L216.8 136.6L213.1 134.7L209.2 133.1L201 130.8L192.4 129.9L183.7 130.5L175.4 132.4L171.4 133.8L166.4 136.2L162.9 138.4L159.6 140.8L156.6 143.5L154 146.4L151.6 149.6L149.7 152.8L148.1 156.3L146.8 159.8L146 163.5L145.6 168.4L145.7 172.1L146.3 175.7L147.2 179.4L149.1 184L150.9 187.4L153.2 190.5L155.7 193.5L158.6 196.3L161.7 198.8L165.2 201.1L170.1 203.6L174 205.2L182.3 207.3L190.9 208.1L199.5 207.4L207.9 205.4L211.8 203.9L216.8 201.4L220.3 199.2L223.5 196.7L226.4 194L229 191.1L231.3 187.9L233.2 184.6L234.7 181.1L236.2 176.4L236.8 172.7L237 169"/>
  <path class="s3" d="M328.4 169L328.2 165.3L327.6 161.6L326.6 158L325.2 154.6L323.4 151.2L321.2 148L318.7 145L315.9 142.2L311.7 138.8L308.2 136.6L304.5 134.7L300.6 133.1L292.4 130.8L283.8 129.9L275.2 130.5L266.8 132.4L262.8 133.8L257.8 136.2L254.3 138.4L251 140.8L248.1 143.5L245.4 146.4L243.1 149.6L241.1 152.8L239 157.5L238 161L237.3 164.7L237 168.4L237.1 172.1L237.7 175.7L238.6 179.4L240 182.9L241.7 186.3L243.8 189.5L247.1 193.5L250 196.3L253.2 198.8L256.6 201.1L261.5 203.6L265.5 205.2L273.8 207.3L282.4 208.1L291 207.4L299.3 205.4L303.2 203.9L308.2 201.4L311.7 199.2L314.9 196.7L317.8 194L320.4 191.1L322.7 187.9L324.6 184.6L326.6 180L327.6 176.4L328.2 172.7L328.4 169"/>
  <path class="s2" d="M109.9 178.8L110.6 189.3L111.9 197.1L113.9 204.9L116.3 211.2L119.6 217.4L124.1 223.9L129.7 229.9L135.6 234.9L141.3 238.9L147 242.3L168.4 252.9L177 257.7L184.1 262.8L198.9 275.2L203.6 278.4L209.9 281.4L214.1 282.8L217 283.3L221.3 283.7L225.6 283.5L229.9 282.7L233.2 281.5L237 279.5L239.9 277.3L243.2 273.7L245.9 269L247.3 264.3L247.8 259.6L247.6 254.9L246.7 250.2L245.6 245.9L240.8 231.5L238.9 223.7L237.8 215.9L237.2 204.9L237 142.4L237.7 123.7L238.4 117.4L239.6 111.2L241.3 104.9L246.4 89.3L247.4 84.6L247.8 79.9L247.6 75.2L246.5 70.6L244.3 65.9L242 62.8L238.6 59.6L235.6 57.7L231.3 55.8L227 54.7L222.7 54.3L218.4 54.5L214.1 55.2L209.9 56.6L203.6 59.6L198.9 62.8L184.1 75.2L177 80.3L169.9 84.4L152.7 92.7L145.6 96.5L138.4 101L131.4 106.5L125.2 112.8L120.6 119L116.3 126.8L113.4 134.6L111.3 144L110.2 153.4L109.7 165.9L109.9 178.8"/>
  <text class="t2" x="191.3" y="165.1" text-anchor="middle">forward</text>
  <text class="t2" x="191.3" y="180.7" text-anchor="middle">Euler</text>
  <text class="t2" x="111.3" y="94.8" text-anchor="middle">RK4</text>
  <text class="t2" x="285" y="165.1" text-anchor="middle">backward</text>
  <text class="t2" x="285" y="180.7" text-anchor="middle">Euler</text>
  <path class="grid" d="M425 294L735 294"/>
  <path class="grid" d="M425 231.5L735 231.5"/>
  <path class="grid" d="M425 169L735 169"/>
  <path class="grid" d="M425 106.5L735 106.5"/>
  <path class="grid" d="M425 44L735 44"/>
  <path class="grid" d="M425 44L425 294"/>
  <path class="grid" d="M502.5 44L502.5 294"/>
  <path class="grid" d="M580 44L580 294"/>
  <path class="grid" d="M657.5 44L657.5 294"/>
  <path class="grid" d="M735 44L735 294"/>
  <text class="t2" x="418" y="298" text-anchor="end">−1</text>
  <text class="t2" x="418" y="235.5" text-anchor="end">0</text>
  <text class="t2" x="418" y="173" text-anchor="end">1</text>
  <text class="t2" x="418" y="110.5" text-anchor="end">2</text>
  <text class="t2" x="418" y="48" text-anchor="end">3</text>
  <text class="t2" x="425" y="311" text-anchor="middle">0</text>
  <text class="t2" x="502.5" y="311" text-anchor="middle">0.25</text>
  <text class="t2" x="580" y="311" text-anchor="middle">0.5</text>
  <text class="t2" x="657.5" y="311" text-anchor="middle">0.75</text>
  <text class="t2" x="735" y="311" text-anchor="middle">1</text>
  <path class="axis" d="M425 294L735 294"/>
  <path class="axis" d="M425 44L425 294"/>
  <text class="t2" x="580" y="330" text-anchor="middle">time</text>
  <text class="th" x="580" y="34" text-anchor="middle">Same step, two methods</text>
  <path class="axis" d="M425 194L427.1 186.9L430.2 179.8L433.3 175.6L436.4 173L440.6 171.1L445.7 170L452 169.5L461.3 169.4L491.4 170.2L524.5 171.8L557.7 174.1L591.9 177.2L626.1 181L661.4 185.5L697.7 190.7L735 196.7"/>
  <path class="s1" d="M425 194L438 141.5L451 199.4L464.1 136.1L477.1 206.3L490.1 129.8L503.1 215L516.1 122.6L529.2 225.7L542.2 114L555.2 238.8L568.2 103.7L581.2 254.6L594.3 91.1L607.3 273.7L620.3 75.8"/>
  <path class="s3" d="M425 194L438 177.1L451 171.8L464.1 170.2L477.1 170L503.1 170.7L529.2 172.1L555.2 174L594.3 177.5L620.3 180.3L659.4 185.2L685.4 188.9L724.5 195"/>
  <circle class="f3" cx="425" cy="194" r="2.6"/>
  <circle class="f3" cx="438" cy="177.1" r="2.6"/>
  <circle class="f3" cx="451" cy="171.8" r="2.6"/>
  <circle class="f3" cx="464.1" cy="170.2" r="2.6"/>
  <circle class="f3" cx="477.1" cy="170" r="2.6"/>
  <circle class="f3" cx="490.1" cy="170.3" r="2.6"/>
  <circle class="f3" cx="503.1" cy="170.7" r="2.6"/>
  <circle class="f3" cx="516.1" cy="171.4" r="2.6"/>
  <circle class="f3" cx="529.2" cy="172.1" r="2.6"/>
  <circle class="f3" cx="542.2" cy="173" r="2.6"/>
  <circle class="f3" cx="555.2" cy="174" r="2.6"/>
  <circle class="f3" cx="568.2" cy="175" r="2.6"/>
  <circle class="f3" cx="581.2" cy="176.2" r="2.6"/>
  <circle class="f3" cx="594.3" cy="177.5" r="2.6"/>
  <circle class="f3" cx="607.3" cy="178.8" r="2.6"/>
  <circle class="f3" cx="620.3" cy="180.3" r="2.6"/>
  <circle class="f3" cx="633.3" cy="181.9" r="2.6"/>
  <circle class="f3" cx="646.3" cy="183.5" r="2.6"/>
  <circle class="f3" cx="659.4" cy="185.2" r="2.6"/>
  <circle class="f3" cx="672.4" cy="187" r="2.6"/>
  <circle class="f3" cx="685.4" cy="188.9" r="2.6"/>
  <circle class="f3" cx="698.4" cy="190.8" r="2.6"/>
  <circle class="f3" cx="711.4" cy="192.9" r="2.6"/>
  <circle class="f3" cx="724.5" cy="195" r="2.6"/>
  <circle class="f1" cx="425" cy="194" r="2.6"/>
  <circle class="f1" cx="438" cy="141.5" r="2.6"/>
  <circle class="f1" cx="451" cy="199.4" r="2.6"/>
  <circle class="f1" cx="464.1" cy="136.1" r="2.6"/>
  <circle class="f1" cx="477.1" cy="206.3" r="2.6"/>
  <circle class="f1" cx="490.1" cy="129.8" r="2.6"/>
  <circle class="f1" cx="503.1" cy="215" r="2.6"/>
  <circle class="f1" cx="516.1" cy="122.6" r="2.6"/>
  <circle class="f1" cx="529.2" cy="225.7" r="2.6"/>
  <circle class="f1" cx="542.2" cy="114" r="2.6"/>
  <circle class="f1" cx="555.2" cy="238.8" r="2.6"/>
  <circle class="f1" cx="568.2" cy="103.7" r="2.6"/>
  <circle class="f1" cx="581.2" cy="254.6" r="2.6"/>
  <circle class="f1" cx="594.3" cy="91.1" r="2.6"/>
  <circle class="f1" cx="607.3" cy="273.7" r="2.6"/>
  <circle class="f1" cx="620.3" cy="75.8" r="2.6"/>
  <circle class="f1" cx="646.3" cy="57.1" r="2.6"/>
  <text x="437.4" y="84.6">forward Euler</text>
  <text x="635.8" y="142.8">backward Euler</text>
  <text x="635.8" y="159.6">and exact</text>
</svg>
<figcaption>Left: a method damps the mode <i>y</i>′ = <i>λy</i> only if <i>hλ</i> lies in its stability region. Forward Euler and RK4 are stable inside their curves; backward Euler is stable everywhere outside its circle, which includes the whole left half-plane. Right: <i>y</i>′ = −50(<i>y</i> − cos <i>t</i>) with <i>h</i> = 0.042, so <i>hλ</i> = −2.1, just outside the Euler circle. The solution is smooth, yet explicit Euler oscillates with growing amplitude.</figcaption>
</figure>

The cure is an **implicit** method. Backward Euler, $y_{n+1} = y_n + hf(t_{n+1}, y_{n+1})$, multiplies by $1/(1-h\lambda)$, which is below 1 in size for every decaying mode and every step. Methods with this property are called A-stable. The price is an algebraic system to solve at each step, usually by Newton's method with the Jacobian. There is no free way out: no explicit Runge–Kutta method is A-stable, and Dahlquist's second barrier says an A-stable linear multistep method has order at most 2.

The Van der Pol oscillator with $\mu=1000$ shows what is at stake:

```python
from scipy.integrate import solve_ivp

mu = 1000
def vdp(t, y):
    return [y[1], mu * (1 - y[0]**2) * y[1] - y[0]]

for method in ("RK45", "Radau"):
    s = solve_ivp(vdp, (0, 200), [2, 0], method=method, rtol=1e-6, atol=1e-8)
    print(method, "steps:", s.t.size - 1, "evaluations:", s.nfev, "x(200) =", round(s.y[0, -1], 6))

# RK45 steps: 164859 evaluations: 1153862 x(200) = 1.858206
# Radau steps: 28 evaluations: 217 x(200) = 1.858206
```

Same answer, about 5,000 times fewer evaluations (SciPy 1.18; `nfev` does not count the extra calls Radau makes to estimate the Jacobian). A solver that is unexpectedly slow, taking tiny steps along a smooth curve, is the usual symptom of stiffness.

### Choosing a method

| Problem | Use | In SciPy |
|---|---|---|
| Smooth, not stiff, moderate accuracy | Embedded Runge–Kutta 5(4) | `RK45` |
| Smooth, tight tolerance | High-order explicit | `DOP853` |
| Stiff: chemical kinetics, circuits, diffusion on a grid | Implicit Runge–Kutta or BDF | `Radau`, `BDF` |
| Unknown stiffness | Automatic switching | `LSODA` |
| Long orbits, molecular dynamics | Symplectic, fixed step | See [computational mechanics](../physics/classical-mechanics/computational-classical-mechanics.html) |

Symplectic methods are the case where order misleads. Leapfrog is only second order, but over millions of periods its energy error stays bounded while RK4's drifts.

## The three classical PDEs

When the unknown depends on space as well as time, derivatives in both appear. Second-order linear equations $Au_{xx}+Bu_{xy}+Cu_{yy}+\dots=0$ fall into three types according to the sign of $B^2-4AC$, just as conic sections do, and each type has its own physics.

<figure class="fig">
<svg viewBox="0 0 760 300" role="img" aria-label="The heat equation, wave equation and Laplace equation compared">
  <path class="grid" d="M35 240L240 240"/>
  <path class="grid" d="M35 153.6L240 153.6"/>
  <path class="grid" d="M35 67.3L240 67.3"/>
  <path class="grid" d="M55.5 50L55.5 240"/>
  <path class="grid" d="M137.5 50L137.5 240"/>
  <path class="grid" d="M219.5 50L219.5 240"/>
  <text class="t2" x="28" y="244" text-anchor="end">0</text>
  <text class="t2" x="28" y="157.6" text-anchor="end">0.5</text>
  <text class="t2" x="28" y="71.3" text-anchor="end">1</text>
  <text class="t2" x="55.5" y="257" text-anchor="middle">−4</text>
  <text class="t2" x="137.5" y="257" text-anchor="middle">0</text>
  <text class="t2" x="219.5" y="257" text-anchor="middle">4</text>
  <path class="axis" d="M35 240L240 240"/>
  <path class="axis" d="M35 50L35 240"/>
  <text class="t2" x="137.5" y="276" text-anchor="middle">x</text>
  <text class="th" x="137.5" y="40" text-anchor="middle">Heat (parabolic)</text>
  <path class="axis dash" d="M35 240L117 240L117 67.3L158 67.3L158 240L240 240"/>
  <path class="s1" d="M35 240L96.3 239.9L99.2 239.5L101.2 238.7L103.1 237.3L104.5 235.4L106.3 231.4L108.2 225L109.8 216.8L111.5 206L114.1 183.2L120.9 114.6L122.9 98.3L124.8 87.1L127 77.7L128.3 74.4L129.7 71.6L131.1 69.8L133 68.5L135 67.8L137.5 67.5L140 67.8L142 68.5L143.9 69.8L145.3 71.6L146.7 74.4L148 77.7L150.2 87.1L152.1 98.3L154.1 114.6L160.9 183.2L163.5 206L165.2 216.8L166.8 225L168.7 231.4L170.5 235.4L171.9 237.3L173.8 238.7L175.8 239.5L178.7 239.9L240 240"/>
  <path class="s2" d="M35 240L61.4 239.8L68 239.3L73.1 238.6L78.1 237.1L82.4 234.9L86.2 231.9L89.7 228.2L93 223.6L96.3 217.7L99.6 210.6L102.9 202.2L108.8 184.1L120.9 142.8L124 133.5L126.6 126.6L129.5 120.4L132.2 116.2L134.8 113.7L136.3 113L137.5 112.8L138.7 113L140.2 113.7L142.8 116.2L145.5 120.4L148.4 126.6L151 133.5L154.1 142.8L166.2 184.1L172.1 202.2L175.4 210.6L178.7 217.7L182 223.6L185.3 228.2L188.8 231.9L192.6 234.9L197 237.1L201.9 238.6L207 239.3L213.6 239.8L240 240"/>
  <path class="s3" d="M35 236.3L42.8 234.4L50.2 231.8L57.1 228.7L64.1 224.9L71.5 220L79.1 214L86.7 207.4L105.3 190.2L110.6 185.7L115.6 182L121.3 178.4L126.8 175.9L132.2 174.4L137.5 173.9L142.8 174.4L148.2 175.9L153.7 178.4L159.4 182L164.4 185.7L169.7 190.2L188.3 207.4L195.9 214L203.5 220L210.9 224.9L217.9 228.7L224.8 231.8L232.2 234.4L240 236.3"/>
  <text class="t2" x="163.1" y="101.8">t = 0.05</text>
  <text class="t2" x="173.4" y="184.7">0.4</text>
  <text class="t2" x="199" y="214.1">2</text>
  <path class="grid" d="M285 240L490 240"/>
  <path class="grid" d="M285 153.6L490 153.6"/>
  <path class="grid" d="M285 67.3L490 67.3"/>
  <path class="grid" d="M305.5 50L305.5 240"/>
  <path class="grid" d="M387.5 50L387.5 240"/>
  <path class="grid" d="M469.5 50L469.5 240"/>
  <text class="t2" x="278" y="244" text-anchor="end">0</text>
  <text class="t2" x="278" y="157.6" text-anchor="end">0.5</text>
  <text class="t2" x="278" y="71.3" text-anchor="end">1</text>
  <text class="t2" x="305.5" y="257" text-anchor="middle">−4</text>
  <text class="t2" x="387.5" y="257" text-anchor="middle">0</text>
  <text class="t2" x="469.5" y="257" text-anchor="middle">4</text>
  <path class="axis" d="M285 240L490 240"/>
  <path class="axis" d="M285 50L285 240"/>
  <text class="t2" x="387.5" y="276" text-anchor="middle">x</text>
  <text class="th" x="387.5" y="40" text-anchor="middle">Wave (hyperbolic)</text>
  <path class="axis dash" d="M285 240L367 240L367 67.3L408 67.3L408 240L490 240"/>
  <path class="s1" d="M285 240L305.5 240L305.5 153.6L346.5 153.6L346.5 240L428.5 240L428.5 153.6L469.5 153.6L469.5 240L490 240"/>
  <text class="t2" x="387.5" y="62.1" text-anchor="middle">t = 0</text>
  <text class="t2" x="449" y="145" text-anchor="middle">t = 3/c</text>
  <path class="edge" d="M449 196.8L476.8 196.8"/>
  <path class="head" d="M481.8 196.8L474.5 200.1L474.5 193.6Z"/>
  <path class="edge" d="M326 196.8L298.2 196.8"/>
  <path class="head" d="M293.2 196.8L300.5 193.6L300.5 200.1Z"/>
  <text class="t2" x="533" y="244" text-anchor="end">0</text>
  <text class="t2" x="533" y="149" text-anchor="end">0.5</text>
  <text class="t2" x="533" y="54" text-anchor="end">1</text>
  <text class="t2" x="540" y="257" text-anchor="middle">0</text>
  <text class="t2" x="635" y="257" text-anchor="middle">0.5</text>
  <text class="t2" x="730" y="257" text-anchor="middle">1</text>
  <path class="axis" d="M540 240L730 240"/>
  <path class="axis" d="M540 50L540 240"/>
  <text class="t2" x="635" y="276" text-anchor="middle">x</text>
  <text class="th" x="635" y="40" text-anchor="middle">Laplace (elliptic)</text>
  <rect class="box" x="540" y="50" width="190" height="190"/>
  <path class="s1" d="M540.3 51.5L543.2 69.7L546.7 89.2L549.7 103.4L553.3 117.5L557.4 130.2L561.7 141L566.4 150.5L571.2 158.3L577.3 166.2L583.6 172.5L590.7 178L598.6 182.6L606.5 185.9L616 188.6L625.5 190.1L635 190.6L644.5 190.1L654 188.6L663.5 185.9L671.4 182.6L679.3 178L686.4 172.5L692.7 166.2L698.8 158.3L703.6 150.5L708.3 141L712.6 130.2L716.7 117.5L720.3 103.4L723.3 89.2L726.8 69.7L729.7 51.5"/>
  <path class="s1" d="M540.8 51.5L544.8 61.4L551.1 75.8L555.8 85.6L560.6 94.4L565.3 102.2L570.1 109L574.8 115.1L581.2 121.9L587.5 127.6L593.8 132.3L600.2 136.1L606.5 139.2L612.8 141.5L620.8 143.6L627.1 144.6L635 145L642.9 144.6L649.2 143.6L657.2 141.5L663.5 139.2L669.8 136.1L676.2 132.3L682.5 127.6L688.8 121.9L695.2 115.1L699.9 109L704.7 102.2L709.4 94.4L714.2 85.6L718.9 75.8L725.2 61.4L729.2 51.5"/>
  <path class="s1" d="M541.5 51.5L555.8 65.5L566.9 75.2L578 83.6L589.1 90.4L600.2 95.7L611.2 99.5L617.6 101L623.9 102L635 102.7L646.1 102L652.4 101L658.8 99.5L669.8 95.7L680.9 90.4L692 83.6L703.1 75.2L714.2 65.5L728.5 51.5"/>
  <path class="s1" d="M543.8 51.5L557.4 57.1L570.1 61.9L582.8 66L593.8 69.1L604.9 71.4L614.4 72.9L625.5 73.9L635 74.2L644.5 73.9L655.6 72.9L665.1 71.4L676.2 69.1L687.2 66L699.9 61.9L712.6 57.1L726.2 51.5"/>
  <path class="s1" d="M549.7 51.5L574.8 55.2L595.4 57.5L616 59L635 59.5L654 59L674.6 57.5L695.2 55.2L720.3 51.5"/>
  <text class="t2" x="635" y="139.3" text-anchor="middle">0.25</text>
  <text class="t2" x="635" y="97.5" text-anchor="middle">0.5</text>
</svg>
<figcaption>The three archetypes, computed. Heat: a top-hat smooths at once and then spreads in proportion to √<i>t</i>. Wave: the same top-hat splits into two half-height copies that travel unchanged. Laplace: there is no time; the interior (contours at 0.1 to 0.9) is fixed by the boundary, here 1 on the top edge and 0 on the others.</figcaption>
</figure>

| | Heat, $u_t = \alpha\nabla^2u$ | Wave, $u_{tt} = c^2\nabla^2u$ | Laplace, $\nabla^2u = 0$ |
|---|---|---|---|
| Type | Parabolic ($B^2=4AC$) | Hyperbolic ($B^2>4AC$) | Elliptic ($B^2<4AC$) |
| Describes | Diffusion, conduction, random walks | Sound, light, strings | Steady states, electrostatics |
| Data needed | Initial $u$, plus boundary | Initial $u$ and $u_t$, plus boundary | Boundary values only |
| Influence travels | Instantly, but tiny far away | At speed $c$ exactly | Everywhere at once |
| Rough data | Smoothed immediately | Kept as it is | Smooth inside |
| Runs backwards? | No: ill-posed | Yes | No time in it |

The Laplacian $\nabla^2u$ measures how far $u$ at a point falls below the average of its neighbours. That one sentence explains all three: heat flows until each point matches its surroundings; a string accelerates towards the average of its neighbours; and Laplace's equation says every point *is* the average of its surroundings. A consequence is the maximum principle: a harmonic function has no interior peaks.

A check by symmetry: in the Laplace panel the centre value must be $1/4$. Add the four solutions with the hot edge on each side in turn; the total has $u=1$ on the entire boundary, so it is 1 everywhere, and the four contribute equally.

### Separation of variables

On a rod $0\le x\le L$ with ends held at zero, look for solutions $u = X(x)\,T(t)$ of the heat equation. Substituting gives $T'/\alpha T = X''/X$. The left side depends only on $t$ and the right only on $x$, so both equal a constant $-k^2$, and the boundary allows only $k = n\pi/L$:

$$u(x,t) = \sum_{n=1}^\infty b_n\sin\frac{n\pi x}{L}\;e^{-\alpha(n\pi/L)^2t}.$$

The PDE has become an eigenvalue problem, with the sine functions as eigenvectors of $d^2/dx^2$ and the $b_n$ as the [Fourier coefficients](fourier-and-signals.html) of the initial temperature. The decay rate grows as $n^2$, which is why fine detail vanishes first. The slowest mode sets the overall time $L^2/(\pi^2\alpha)$. For steel, $\alpha\approx1.2\times10^{-5}\ \mathrm{m^2/s}$: a plate 1 cm thick relaxes in about 0.8 s, one 10 cm thick in 84 s, one 1 m thick in 2.3 hours. Diffusion time grows as the square of distance.

The same method on the wave equation gives $\cos(n\pi ct/L)$ in place of the decaying exponential: these are the harmonics of a string.

### Without boundaries

On the whole line both time-dependent equations have closed solutions:

$$\text{Heat:}\quad u(x,t) = \int_{-\infty}^{\infty}\frac{e^{-(x-s)^2/4\alpha t}}{\sqrt{4\pi\alpha t}}\,u_0(s)\,ds, \qquad\qquad \text{Wave:}\quad u(x,t) = \tfrac12\bigl[g(x-ct)+g(x+ct)\bigr] + \frac1{2c}\int_{x-ct}^{x+ct}v(s)\,ds.$$

Heat blurs the initial data with a Gaussian of standard deviation $\sqrt{2\alpha t}$. This is the same Gaussian as in the [central limit theorem](probability-and-statistics.html), because diffusion is the sum of many small random steps. Waves (d'Alembert's formula, with initial shape $g$ and velocity $v$) move the shape in both directions without changing it.

### Solving PDEs on a grid

Replace $u_{xx}$ by $(u_{j+1}-2u_j+u_{j-1})/\Delta x^2$ and a PDE becomes a large ODE system, so stability limits return:

- **Heat, forward Euler:** $\alpha\,\Delta t/\Delta x^2 \le \tfrac12$. Halving the grid spacing requires four times as many steps. The system is stiff, so implicit schemes (backward Euler, Crank–Nicolson) are normal.
- **Wave, leapfrog:** $c\,\Delta t/\Delta x \le 1$, the Courant–Friedrichs–Lewy condition. Information in the scheme must be able to travel at least as fast as information in the equation. Explicit methods are normal here.
- **Laplace:** no time step, one large sparse linear system, solved with multigrid or conjugate gradients.

[Finite Elements & CFD](../physics/computational-physics/fem-and-cfd.html) covers irregular geometry and fluids.

> **Check the problem before the solver.** A problem is *well-posed* if a solution exists, is unique, and changes little when the data change little. The backward heat equation fails the last test: a ripple of wavenumber $k$ in the data is amplified by $e^{\alpha k^2t}$. Refining the grid makes the answer worse, because it admits larger $k$. Deblurring an image is this problem, and it needs regularisation, not more resolution.
{: .key }

## See also

- [Linear Algebra](linear-algebra.html): eigenvalues, diagonalisation and the matrix exponential.
- [Fourier Analysis & Signals](fourier-and-signals.html): the basis in which linear, constant-coefficient equations become algebra.
- [Oscillations & Waves](../physics/classical-mechanics/waves.html): resonance, normal modes and the wave equation in physical detail.
- [Chaos & Nonlinear Dynamics](../physics/classical-mechanics/chaos-and-computational.html): Lyapunov exponents, bifurcations and strange attractors.
- [Fluid Mechanics](../physics/fluid-mechanics.html): the Navier–Stokes equations, where all three PDE types meet.
