---
layout: docs
title: "Quantum Mechanics: Bell's Theorem & Experimental Tests"
description: "Why no theory of pre-set local answers can match quantum mechanics: the EPR argument, the CHSH inequality, the loopholes, the experiments that closed them, and what Bell violations are used for."
permalink: /docs/physics/quantum-mechanics/bell-inequalities-and-tests.html
---

Two people far apart each choose one of two questions to ask of a particle, and each gets a yes or a no. **Bell's theorem** says that if the particles carry their answers with them, and neither side can influence the other, then a certain combination of the results, $S$, can never exceed 2. Quantum mechanics predicts up to $2\sqrt 2 \approx 2.83$, and experiments agree with quantum mechanics. This page derives both numbers, explains the loopholes that kept the matter technically open until 2015, and covers the randomness and key-distribution protocols built on the result.

## The Bell Test Scenario

Every Bell experiment has the same abstract structure. A source emits pairs of systems to two distant stations. At each station an experimenter chooses one of two measurement settings at random and records a binary outcome. Each choice is made too late for light to carry it to the other station before the outcome there is recorded.

```mermaid
flowchart LR
    RA["Random setting<br/>x in {a, a'}"] --> A["Alice's station<br/>outcome A = +1 or -1"]
    S["Source of<br/>entangled pairs"] -- "particle 1" --> A
    S -- "particle 2" --> B["Bob's station<br/>outcome B = +1 or -1"]
    RB["Random setting<br/>y in {b, b'}"] --> B
    A --> C["Compare records afterwards<br/>estimate correlations E(x, y)"]
    B --> C
```

Only the joint statistics $P(A, B \mid x, y)$ are used. Nothing about the internal workings of the source or detectors is assumed, which is why a Bell violation is such a strong and portable conclusion.

## The EPR Argument

In 1935 Einstein, Podolsky, and Rosen argued that quantum mechanics, although correct in its predictions, is *incomplete*. Their argument rests on two premises:

- **Locality.** A measurement on one system cannot instantaneously influence a distant system.
- **The reality criterion.** "If, without in any way disturbing a system, we can predict with certainty the value of a physical quantity, then there exists an element of physical reality corresponding to that quantity."

Bohm's spin version of the argument uses two spin-½ particles in the **singlet state**, sent to Alice and Bob:

$$
|\Psi^-\rangle = \frac{1}{\sqrt{2}}\left(|{\uparrow}\rangle_A|{\downarrow}\rangle_B - |{\downarrow}\rangle_A|{\uparrow}\rangle_B\right).
$$

The singlet is rotationally invariant, so the spins are perfectly anti-correlated along *any* common axis. If Alice measures $z$ and gets up, Bob's $z$-spin is certainly down; had she measured $x$ instead, she could equally have predicted Bob's $x$-spin with certainty. By locality, Alice's choice cannot affect Bob's particle, so by the reality criterion Bob's particle must carry definite values of *both* $S_z$ and $S_x$. Quantum mechanics assigns no such simultaneous values ($[\hat S_x, \hat S_z] \neq 0$), so EPR concluded that the wave function omits "elements of reality", additional **hidden variables** that fix outcomes in advance.

Bohr rejected the reality criterion as inapplicable to entangled systems, but for nearly thirty years the dispute remained philosophical: it was widely assumed that a local hidden-variable theory could reproduce every quantum prediction. Bell showed in 1964 that it cannot.

## Local Hidden Variables

Suppose each pair carries a hidden variable $\lambda$, an arbitrary list of instructions, drawn from a distribution $\rho(\lambda)$ with $\int\rho(\lambda)\,d\lambda = 1$. A **local hidden-variable (LHV)** model makes three assumptions:

| Assumption | Formal statement | Loophole if it fails |
|------------|------------------|----------------------|
| **Realism** (outcome determinism) | Outcomes are functions $A(x,\lambda) = \pm 1$, $B(y,\lambda) = \pm 1$ | None: dropping it alone does not help (see below) |
| **Locality** | $A$ does not depend on Bob's setting $y$; $B$ does not depend on Alice's setting $x$ | Locality loophole |
| **Measurement independence** ("free choice") | $\rho(\lambda \mid x, y) = \rho(\lambda)$ | Freedom-of-choice loophole |

The predicted correlation is then an average over the hidden variable:

$$
E(x, y) = \int \rho(\lambda)\, A(x, \lambda)\, B(y, \lambda)\, d\lambda.
$$

Determinism is less essential than it looks. Bell's more general **local causality** condition allows stochastic outcomes, requiring only that the joint probabilities factorize once $\lambda$ is given:

$$
P(A, B \mid x, y, \lambda) = P(A \mid x, \lambda)\; P(B \mid y, \lambda).
$$

Any such stochastic model can be rewritten as a deterministic one with a larger $\lambda$, so the inequality below holds for it too. Bell's theorem therefore rules out *local causality*, not merely determinism.

## The CHSH Inequality

Bell's original 1964 inequality assumed perfect anti-correlation, which no real experiment achieves. The **CHSH inequality** (Clauser, Horne, Shimony, Holt, 1969) tolerates imperfections and is the form used by almost all modern tests. Alice chooses between settings $a$ and $a'$, Bob between $b$ and $b'$, and each outcome is $\pm 1$. Define

$$
S = E(a, b) - E(a, b') + E(a', b) + E(a', b').
$$

### Derivation

For a single value of $\lambda$ write $A = A(a,\lambda)$, $A' = A(a',\lambda)$, $B = B(b,\lambda)$, $B' = B(b',\lambda)$, all $\pm 1$. Then

$$
AB - AB' + A'B + A'B' = A\,(B - B') + A'\,(B + B').
$$

Since $B, B' = \pm 1$, one of $(B - B')$ and $(B + B')$ is zero and the other is $\pm 2$, so the expression equals $\pm 2$ for every $\lambda$. Averaging a quantity confined to $[-2, 2]$ with a non-negative weight $\rho(\lambda)$ keeps it in $[-2, 2]$, which gives the **CHSH inequality**:

$$
|S| = \left| E(a, b) - E(a, b') + E(a', b) + E(a', b') \right| \le 2.
$$

The derivation uses no quantum mechanics. Its only inputs are the three assumptions in the table above: definite $\pm 1$ outcomes for all four settings (realism), the same $A$ regardless of Bob's setting and vice versa (locality), and one $\rho(\lambda)$ for all setting pairs (measurement independence). A measured violation refutes that conjunction.

## The Quantum Prediction and Tsirelson's Bound

For the singlet state, measuring spin along unit vectors $\mathbf a$ and $\mathbf b$ with the $\pm 1$-valued observables $\boldsymbol\sigma\cdot\mathbf a$ and $\boldsymbol\sigma\cdot\mathbf b$ gives

$$
E_{\text{QM}}(\mathbf a, \mathbf b) = \langle\Psi^-|\,(\boldsymbol\sigma\cdot\mathbf a)\otimes(\boldsymbol\sigma\cdot\mathbf b)\,|\Psi^-\rangle = -\,\mathbf a\cdot\mathbf b = -\cos\theta_{ab}.
$$

A simple local model shows what has to be beaten. Let each pair share a random direction $\boldsymbol\lambda$, and let each side answer according to which side of its own axis $\boldsymbol\lambda$ falls on. This reproduces perfect anti-correlation at $\theta = 0$, but as the axes separate the correlation falls off only in proportion to the angle.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 298" role="img" aria-label="Left: correlation against angle, a cosine for quantum mechanics and a straight line for a shared-axis local model. Right: CHSH value against the angle step; the quantum curve exceeds 2 and peaks at 2.83 at 45 degrees.">
<path class="grid" d="M56 250H330"/>
<text x="49" y="254" class="t2" text-anchor="end">−1</text>
<path class="grid" d="M56 199H330"/>
<text x="49" y="203" class="t2" text-anchor="end">−0.5</text>
<path class="grid" d="M56 148H330"/>
<text x="49" y="152" class="t2" text-anchor="end">0</text>
<path class="grid" d="M56 97H330"/>
<text x="49" y="101" class="t2" text-anchor="end">0.5</text>
<path class="grid" d="M56 46H330"/>
<text x="49" y="50" class="t2" text-anchor="end">1</text>
<text x="56" y="268" class="t2" text-anchor="middle">0°</text>
<text x="124" y="268" class="t2" text-anchor="middle">45°</text>
<text x="193" y="268" class="t2" text-anchor="middle">90°</text>
<text x="262" y="268" class="t2" text-anchor="middle">135°</text>
<text x="330" y="268" class="t2" text-anchor="middle">180°</text>
<path class="axis" d="M56 250H330"/>
<path class="s2 dash" d="M56 250L330 46"/>
<path class="s1" d="M56.0 250.0L58.3 250.0L60.6 249.9L62.9 249.7L65.1 249.4L67.4 249.1L69.7 248.7L72.0 248.3L74.3 247.8L76.5 247.2L78.8 246.5L81.1 245.8L83.4 245.0L85.7 244.1L88.0 243.2L90.2 242.2L92.5 241.2L94.8 240.1L97.1 238.9L99.4 237.6L101.7 236.3L103.9 235.0L106.2 233.5L108.5 232.1L110.8 230.5L113.1 228.9L115.4 227.3L117.7 225.6L119.9 223.8L122.2 222.0L124.5 220.1L126.8 218.2L129.1 216.3L131.4 214.2L133.6 212.2L135.9 210.1L138.2 208.0L140.5 205.8L142.8 203.6L145.1 201.3L147.3 199.0L149.6 196.7L151.9 194.3L154.2 191.9L156.5 189.5L158.8 187.0L161.0 184.6L163.3 182.0L165.6 179.5L167.9 177.0L170.2 174.4L172.4 171.8L174.7 169.2L177.0 166.6L179.3 164.0L181.6 161.3L183.9 158.7L186.2 156.0L188.4 153.3L190.7 150.7L193.0 148.0L195.3 145.3L197.6 142.7L199.8 140.0L202.1 137.3L204.4 134.7L206.7 132.0L209.0 129.4L211.3 126.8L213.5 124.2L215.8 121.6L218.1 119.0L220.4 116.5L222.7 114.0L225.0 111.4L227.2 109.0L229.5 106.5L231.8 104.1L234.1 101.7L236.4 99.3L238.7 97.0L241.0 94.7L243.2 92.4L245.5 90.2L247.8 88.0L250.1 85.9L252.4 83.8L254.7 81.8L256.9 79.7L259.2 77.8L261.5 75.9L263.8 74.0L266.1 72.2L268.4 70.4L270.6 68.7L272.9 67.1L275.2 65.5L277.5 63.9L279.8 62.5L282.0 61.0L284.3 59.7L286.6 58.4L288.9 57.1L291.2 55.9L293.5 54.8L295.8 53.8L298.0 52.8L300.3 51.9L302.6 51.0L304.9 50.2L307.2 49.5L309.5 48.8L311.7 48.2L314.0 47.7L316.3 47.3L318.6 46.9L320.9 46.6L323.1 46.3L325.4 46.1L327.7 46.0L330.0 46.0"/>
<circle class="f1" cx="124.5" cy="220.1" r="4.5"/><circle class="f2" cx="124.5" cy="199.0" r="4.5"/>
<circle class="f1" cx="261.5" cy="75.9" r="4.5"/><circle class="f2" cx="261.5" cy="97.0" r="4.5"/>
<text x="193.0" y="24" class="th" text-anchor="middle">Correlation E</text>
<text x="193.0" y="288" class="t2" text-anchor="middle">angle between settings</text>
<text x="258.4555555555556" y="63.34" text-anchor="end">quantum</text>
<text x="226.48888888888888" y="140.86">local model</text>
<path class="grid" d="M420 250H700"/>
<text x="413" y="254" class="t2" text-anchor="end">0</text>
<path class="grid" d="M420 182H700"/>
<text x="413" y="186" class="t2" text-anchor="end">1</text>
<path class="grid" d="M420 114H700"/>
<text x="413" y="118" class="t2" text-anchor="end">2</text>
<path class="grid" d="M420 46H700"/>
<text x="413" y="50" class="t2" text-anchor="end">3</text>
<path class="w1" d="M421.6 114.0L423.1 113.9L424.7 113.9L426.2 113.8L427.8 113.6L429.3 113.4L430.9 113.2L432.4 113.0L434.0 112.8L435.6 112.5L437.1 112.1L438.7 111.8L440.2 111.4L441.8 111.0L443.3 110.6L444.9 110.1L446.4 109.6L448.0 109.1L449.6 108.6L451.1 108.0L452.7 107.4L454.2 106.8L455.8 106.1L457.3 105.5L458.9 104.8L460.4 104.1L462.0 103.3L463.6 102.6L465.1 101.8L466.7 101.0L468.2 100.2L469.8 99.4L471.3 98.6L472.9 97.7L474.4 96.8L476.0 96.0L477.6 95.1L479.1 94.1L480.7 93.2L482.2 92.3L483.8 91.4L485.3 90.4L486.9 89.5L488.4 88.5L490.0 87.6L491.6 86.6L493.1 85.6L494.7 84.6L496.2 83.7L497.8 82.7L499.3 81.7L500.9 80.8L502.4 79.8L504.0 78.9L505.6 77.9L507.1 77.0L508.7 76.1L510.2 75.1L511.8 74.2L513.3 73.3L514.9 72.4L516.4 71.6L518.0 70.7L519.6 69.9L521.1 69.1L522.7 68.3L524.2 67.5L525.8 66.7L527.3 66.0L528.9 65.3L530.4 64.6L532.0 63.9L533.6 63.3L535.1 62.7L536.7 62.1L538.2 61.6L539.8 61.1L541.3 60.6L542.9 60.1L544.4 59.7L546.0 59.3L547.6 59.0L549.1 58.7L550.7 58.4L552.2 58.2L553.8 58.0L555.3 57.9L556.9 57.8L558.4 57.7L560.0 57.7L561.6 57.7L563.1 57.8L564.7 57.9L566.2 58.0L567.8 58.2L569.3 58.5L570.9 58.8L572.4 59.1L574.0 59.5L575.6 60.0L577.1 60.5L578.7 61.0L580.2 61.6L581.8 62.3L583.3 63.0L584.9 63.7L586.4 64.6L588.0 65.4L589.6 66.3L591.1 67.3L592.7 68.3L594.2 69.4L595.8 70.5L597.3 71.7L598.9 73.0L600.4 74.3L602.0 75.6L603.6 77.0L605.1 78.5L606.7 80.0L608.2 81.6L609.8 83.2L611.3 84.9L612.9 86.6L614.4 88.4L616.0 90.2L617.6 92.1L619.1 94.1L620.7 96.1L622.2 98.1L623.8 100.2L625.3 102.4L626.9 104.6L628.4 106.8L630.0 109.1L631.6 111.5L633.1 113.9L633.1 114.0L421.6 114.0Z"/>
<path class="axis" d="M420 250H700"/>
<path class="edge dash" d="M420 114H700"/>
<path class="s2 dash" d="M420.0 114.0L421.6 114.0L423.1 114.0L424.7 114.0L426.2 114.0L427.8 114.0L429.3 114.0L430.9 114.0L432.4 114.0L434.0 114.0L435.6 114.0L437.1 114.0L438.7 114.0L440.2 114.0L441.8 114.0L443.3 114.0L444.9 114.0L446.4 114.0L448.0 114.0L449.6 114.0L451.1 114.0L452.7 114.0L454.2 114.0L455.8 114.0L457.3 114.0L458.9 114.0L460.4 114.0L462.0 114.0L463.6 114.0L465.1 114.0L466.7 114.0L468.2 114.0L469.8 114.0L471.3 114.0L472.9 114.0L474.4 114.0L476.0 114.0L477.6 114.0L479.1 114.0L480.7 114.0L482.2 114.0L483.8 114.0L485.3 114.0L486.9 114.0L488.4 114.0L490.0 114.0L491.6 114.0L493.1 114.0L494.7 114.0L496.2 114.0L497.8 114.0L499.3 114.0L500.9 114.0L502.4 114.0L504.0 114.0L505.6 114.0L507.1 114.0L508.7 114.0L510.2 114.0L511.8 114.0L513.3 114.0L514.9 114.0L516.4 114.0L518.0 114.0L519.6 114.0L521.1 114.0L522.7 114.0L524.2 114.0L525.8 114.0L527.3 114.0L528.9 114.0L530.4 114.0L532.0 114.0L533.6 114.0L535.1 114.0L536.7 114.0L538.2 114.0L539.8 114.0L541.3 114.0L542.9 114.0L544.4 114.0L546.0 114.0L547.6 114.0L549.1 114.0L550.7 114.0L552.2 114.0L553.8 114.0L555.3 114.0L556.9 114.0L558.4 114.0L560.0 114.0L561.6 114.0L563.1 114.0L564.7 114.0L566.2 114.0L567.8 114.0L569.3 114.0L570.9 114.0L572.4 114.0L574.0 114.0L575.6 114.0L577.1 114.0L578.7 114.0L580.2 114.0L581.8 114.0L583.3 114.0L584.9 114.0L586.4 114.0L588.0 114.0L589.6 114.0L591.1 114.0L592.7 114.0L594.2 114.0L595.8 114.0L597.3 114.0L598.9 114.0L600.4 114.0L602.0 114.0L603.6 114.0L605.1 114.0L606.7 114.0L608.2 116.3L609.8 118.5L611.3 120.8L612.9 123.1L614.4 125.3L616.0 127.6L617.6 129.9L619.1 132.1L620.7 134.4L622.2 136.7L623.8 138.9L625.3 141.2L626.9 143.5L628.4 145.7L630.0 148.0L631.6 150.3L633.1 152.5L634.7 154.8L636.2 157.1L637.8 159.3L639.3 161.6L640.9 163.9L642.4 166.1L644.0 168.4L645.6 170.7L647.1 172.9L648.7 175.2L650.2 177.5L651.8 179.7L653.3 182.0L654.9 184.3L656.4 186.5L658.0 188.8L659.6 191.1L661.1 193.3L662.7 195.6L664.2 197.9L665.8 200.1L667.3 202.4L668.9 204.7L670.4 206.9L672.0 209.2L673.6 211.5L675.1 213.7L676.7 216.0L678.2 218.3L679.8 220.5L681.3 222.8L682.9 225.1L684.4 227.3L686.0 229.6L687.6 231.9L689.1 234.1L690.7 236.4L692.2 238.7L693.8 240.9L695.3 243.2L696.9 245.5L698.4 247.7L700.0 250.0"/>
<path class="s1" d="M420.0 114.0L421.6 114.0L423.1 113.9L424.7 113.9L426.2 113.8L427.8 113.6L429.3 113.4L430.9 113.2L432.4 113.0L434.0 112.8L435.6 112.5L437.1 112.1L438.7 111.8L440.2 111.4L441.8 111.0L443.3 110.6L444.9 110.1L446.4 109.6L448.0 109.1L449.6 108.6L451.1 108.0L452.7 107.4L454.2 106.8L455.8 106.1L457.3 105.5L458.9 104.8L460.4 104.1L462.0 103.3L463.6 102.6L465.1 101.8L466.7 101.0L468.2 100.2L469.8 99.4L471.3 98.6L472.9 97.7L474.4 96.8L476.0 96.0L477.6 95.1L479.1 94.1L480.7 93.2L482.2 92.3L483.8 91.4L485.3 90.4L486.9 89.5L488.4 88.5L490.0 87.6L491.6 86.6L493.1 85.6L494.7 84.6L496.2 83.7L497.8 82.7L499.3 81.7L500.9 80.8L502.4 79.8L504.0 78.9L505.6 77.9L507.1 77.0L508.7 76.1L510.2 75.1L511.8 74.2L513.3 73.3L514.9 72.4L516.4 71.6L518.0 70.7L519.6 69.9L521.1 69.1L522.7 68.3L524.2 67.5L525.8 66.7L527.3 66.0L528.9 65.3L530.4 64.6L532.0 63.9L533.6 63.3L535.1 62.7L536.7 62.1L538.2 61.6L539.8 61.1L541.3 60.6L542.9 60.1L544.4 59.7L546.0 59.3L547.6 59.0L549.1 58.7L550.7 58.4L552.2 58.2L553.8 58.0L555.3 57.9L556.9 57.8L558.4 57.7L560.0 57.7L561.6 57.7L563.1 57.8L564.7 57.9L566.2 58.0L567.8 58.2L569.3 58.5L570.9 58.8L572.4 59.1L574.0 59.5L575.6 60.0L577.1 60.5L578.7 61.0L580.2 61.6L581.8 62.3L583.3 63.0L584.9 63.7L586.4 64.6L588.0 65.4L589.6 66.3L591.1 67.3L592.7 68.3L594.2 69.4L595.8 70.5L597.3 71.7L598.9 73.0L600.4 74.3L602.0 75.6L603.6 77.0L605.1 78.5L606.7 80.0L608.2 81.6L609.8 83.2L611.3 84.9L612.9 86.6L614.4 88.4L616.0 90.2L617.6 92.1L619.1 94.1L620.7 96.1L622.2 98.1L623.8 100.2L625.3 102.4L626.9 104.6L628.4 106.8L630.0 109.1L631.6 111.5L633.1 113.9L634.7 116.3L636.2 118.8L637.8 121.3L639.3 123.9L640.9 126.6L642.4 129.2L644.0 131.9L645.6 134.7L647.1 137.5L648.7 140.4L650.2 143.2L651.8 146.2L653.3 149.1L654.9 152.1L656.4 155.1L658.0 158.2L659.6 161.3L661.1 164.5L662.7 167.6L664.2 170.8L665.8 174.0L667.3 177.3L668.9 180.6L670.4 183.9L672.0 187.2L673.6 190.6L675.1 194.0L676.7 197.4L678.2 200.8L679.8 204.2L681.3 207.7L682.9 211.1L684.4 214.6L686.0 218.1L687.6 221.6L689.1 225.2L690.7 228.7L692.2 232.2L693.8 235.8L695.3 239.3L696.9 242.9L698.4 246.4L700.0 250.0"/>
<circle class="f1" cx="560.0" cy="57.7" r="4.5"/>
<text x="420" y="268" class="t2" text-anchor="middle">0°</text>
<text x="490" y="268" class="t2" text-anchor="middle">22.5°</text>
<text x="560" y="268" class="t2" text-anchor="middle">45°</text>
<text x="630" y="268" class="t2" text-anchor="middle">67.5°</text>
<text x="700" y="268" class="t2" text-anchor="middle">90°</text>
<text x="560.0" y="24" class="th" text-anchor="middle">CHSH value |S|</text>
<text x="560.0" y="288" class="t2" text-anchor="middle">step θ between a, b, a′, b′</text>
<text x="560.0" y="83.39999999999998" text-anchor="middle">2√2 at 45°</text>
<text x="426" y="132.0" class="t2">local limit 2</text>
</svg>
<figcaption>Left: both theories agree at 0°, 90° and 180°; in between the quantum correlation is stronger than that of the shared-axis local model. Right: the same two theories in the CHSH combination, with settings spaced by $\theta$ ($a = 0$, $b = \theta$, $a^{\prime} = 2\theta$, $b^{\prime} = 3\theta$). Bell's theorem says that no local model of any kind can enter the shaded region.</figcaption>
</figure>

The violation is not confined to a special point: for evenly spaced settings $\lvert S\rvert$ exceeds 2 for every step from just above 0° to 68.5°. The shared-axis model saturates the local limit over a wide range but never crosses it.

{% include lab.html id="bell" title="A Bell test, pair by pair" caption="Each pair gets random settings and is counted towards S for the quantum state and for a local model with the same settings. After a few thousand pairs the quantum curve separates from 2. Drag the arrows to look for settings where the local model beats the limit. Then choose Discard misses, which lets Bob's detector fail depending on the hidden direction: the local model now fakes the full quantum value, using only the 64% of pairs it kept." %}

The last option is the detection loophole, discussed [below](#detection-fair-sampling-loophole). It is the reason experiments must count every pair.

### Optimal settings

Take coplanar directions $a = 0^\circ$, $b = 45^\circ$, $a' = 90^\circ$, $b' = 135^\circ$. Three pairs are $45^\circ$ apart and one pair ($a$, $b'$) is $135^\circ$ apart, so

$$
E(a,b) = E(a',b) = E(a',b') = -\frac{1}{\sqrt 2}, \qquad E(a,b') = +\frac{1}{\sqrt 2},
$$

$$
S_{\text{QM}} = -\frac{1}{\sqrt 2} - \frac{1}{\sqrt 2} - \frac{1}{\sqrt 2} - \frac{1}{\sqrt 2} = -2\sqrt 2, \qquad |S_{\text{QM}}| = 2\sqrt 2 \approx 2.828.
$$

### Tsirelson's bound

Quantum mechanics cannot exceed $\lvert S\rvert = 2\sqrt 2$ (Tsirelson, 1980), so the settings above are optimal. Write the CHSH operator as $\hat S = \hat A(\hat B - \hat B') + \hat A'(\hat B + \hat B')$, where $\hat A, \hat A'$ act on Alice's system, $\hat B, \hat B'$ on Bob's, and each is Hermitian with square equal to the identity. Expanding and using $\hat A^2 = \hat B^2 = \hat 1$:

$$
\hat S^2 = 4\,\hat 1 + [\hat A, \hat A']\otimes[\hat B, \hat B'].
$$

Each commutator has operator norm at most $2$, so $\lVert\hat S^2\rVert \le 8$ and $\lVert\hat S\rVert \le 2\sqrt 2$. Equality requires anticommuting observables on each side, as with the orthogonal spin directions used above.

### Beyond quantum: the no-signaling bound

Algebraically $\lvert S\rvert$ could reach $4$, and hypothetical **Popescu–Rohrlich (PR) boxes** do so without permitting faster-than-light signaling. Nature appears to stop at Tsirelson's bound. Why physical correlations stop there is an open question; proposed principles such as *information causality* and *macroscopic locality* recover the bound, at least for this scenario.

## Bell's Theorem

> No physical theory satisfying local causality and measurement independence can reproduce all the predictions of quantum mechanics.

It is a no-go theorem. It says the assumptions cannot all hold, not which one fails. Experiments (below) side with quantum mechanics, so at least one assumption is false in nature. The main options:

- **Give up locality** while keeping definite outcomes, as in de Broglie–Bohm mechanics, which is explicitly nonlocal (but still cannot be used to signal).
- **Give up the idea of a single outcome or of observer-independent facts**, as in many-worlds, QBism, or relational quantum mechanics.
- **Give up measurement independence**, as in superdeterminism, in which the hidden variables and the experimenters' choices are correlated from the start. It evades the theorem but is widely regarded as undermining the basis of empirical science.

The common summary "local realism is false" compresses these options; strictly, what is ruled out is the conjunction of assumptions in the derivation.

## Loopholes

A loophole is an auxiliary assumption that, if false, would let an LHV model mimic a violation in a real (imperfect) experiment.

### Locality loophole

If a light-speed signal could carry Alice's setting to Bob's station before his outcome is fixed, an LHV model could make $B$ depend on $x$. **Closing it** requires each station's setting choice and outcome recording to be space-like separated from the other station's, with settings chosen by a fast random process.

<figure class="fig">
<svg viewBox="0 0 720 318" role="img" aria-label="Spacetime diagram of a Bell test. Two particles travel from the source to Alice and Bob. Each setting is chosen late, and its future light cone does not reach the other station until after the outcome there is recorded.">
<defs><marker id="be-ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<path class="edge" marker-end="url(#be-ar)" d="M60 286V28"/><path class="edge" marker-end="url(#be-ar)" d="M60 286H690"/>
<text x="66" y="24" class="t2">time</text>
<text x="690" y="306" class="t2" text-anchor="end">distance</text>
<path class="w3" opacity="0.75" d="M170 96L62 51V30H327Z"/>
<path class="w5" opacity="0.75" d="M580 96L688 51V30H423Z"/>
<path class="s1" d="M375 250L170 164V62M375 250L580 164V62"/>
<circle class="f1" cx="375" cy="250" r="7"/>
<text x="375" y="274" text-anchor="middle">source emits a pair</text>
<circle class="fa" cx="170" cy="96" r="6"/>
<rect class="fa" x="164" y="56" width="12" height="12"/>
<path class="edge dash" d="M170 164V286"/>
<text x="170" y="306" class="th" text-anchor="middle">Alice</text>
<circle class="fa" cx="580" cy="96" r="6"/>
<rect class="fa" x="574" y="56" width="12" height="12"/>
<path class="edge dash" d="M580 164V286"/>
<text x="580" y="306" class="th" text-anchor="middle">Bob</text>
<text x="158" y="116" text-anchor="end">setting</text>
<text x="158" y="67" text-anchor="end">outcome</text>
<text x="592" y="116">setting</text>
<text x="592" y="67">outcome</text>
<text x="375" y="150" class="t2" text-anchor="middle">news of each setting arrives only</text>
<text x="375" y="168" class="t2" text-anchor="middle">after the far outcome is fixed</text>
</svg>
<figcaption>What closing the locality loophole means. Settings (circles) are chosen after the pair has left the source, and each outcome (squares) is recorded before light carrying the news of the other setting could arrive. The shaded regions are the futures of the two setting choices; neither contains the opposite outcome.</figcaption>
</figure>

### Detection (fair-sampling) loophole

Real detectors miss particles. If the unregistered events are simply discarded, an LHV model can let each particle "decide" whether to be detected depending on the local setting, biasing the surviving sample into an apparent violation. The local model in the lab above does exactly this. **Closing it** requires counting every trial and a sufficiently high overall efficiency $\eta$:

| Scenario | Required detection efficiency |
|----------|-------------------------------|
| CHSH with a maximally entangled state | $\eta > 2(\sqrt 2 - 1) \approx 82.8\%$ |
| Non-maximally entangled states with the CH/Eberhard inequality | $\eta > 2/3 \approx 66.7\%$ (in the limit of vanishing entanglement and no background) |

### Freedom-of-choice loophole

If the hidden variable could influence, or share a common cause with, the setting choices, measurement independence fails. It can be pushed back, though never closed completely, by generating settings from processes space-like separated from the source, from human choices, or from light emitted by distant astronomical sources long ago.

### Other assumptions

- **Memory loophole.** Trials in a long run are not independent. Modern analyses use martingale-based statistics that give valid $p$-values without assuming independent, identically distributed trials.
- **Coincidence-time loophole.** Using a sliding time window to pair detections can be exploited by LHV models; fixed, pre-defined time slots avoid it.

### Why closing both main loopholes was hard

The locality and detection loopholes pull in opposite directions. **Photons** travel far and fast, making locality easy, but are lost in transmission and detectors, making detection hard. **Trapped ions, atoms and solid-state spins** can be measured with near-unit efficiency but are hard to entangle across the distances needed for space-like separation. Until 2015 each platform closed one loophole while leaving the other open.

## Experimental History

<figure class="fig fig--wide">
<svg viewBox="0 0 720 304" role="img" aria-label="Measured CHSH values from five experiments between 1982 and 2023, all above 2 and below 2.83, with the loopholes each left open.">
<path class="grid" d="M278 44V252"/>
<text x="278" y="272" class="t2" text-anchor="middle">2</text>
<path class="grid" d="M333 44V252"/>
<text x="333" y="272" class="t2" text-anchor="middle">2.2</text>
<path class="grid" d="M388 44V252"/>
<text x="388" y="272" class="t2" text-anchor="middle">2.4</text>
<path class="grid" d="M443 44V252"/>
<text x="443" y="272" class="t2" text-anchor="middle">2.6</text>
<path class="grid" d="M499 44V252"/>
<text x="499" y="272" class="t2" text-anchor="middle">2.8</text>
<path class="edge" d="M278 44V252"/>
<path class="edge dash" d="M506 44V252"/>
<text x="277.61904761904765" y="34" class="t2" text-anchor="middle">local limit</text>
<text x="506" y="34" class="t2" text-anchor="middle">2√2</text>
<text x="570" y="34" class="t2">Open main loopholes</text>
<text x="395" y="294" class="t2" text-anchor="middle">measured |S|, error bars one standard deviation</text>
<text x="12" y="68" class="th">Orsay 1982</text>
<text x="12" y="85" class="t2">photons</text>
<path class="s2" d="M466.0 68H474.3"/>
<rect class="f2" x="465.1" y="63" width="10" height="10"/>
<text x="570" y="73">locality, detection</text>
<text x="12" y="109" class="th">Innsbruck 1998</text>
<text x="12" y="126" class="t2">photons, 400 m</text>
<path class="s2" d="M473.7 109H484.8"/>
<rect class="f2" x="474.2" y="104" width="10" height="10"/>
<text x="570" y="114">detection</text>
<text x="12" y="150" class="th">Delft 2015</text>
<text x="12" y="167" class="t2">electron spins, 1.3 km</text>
<path class="s1" d="M338.4 150H448.9"/>
<circle class="f1" cx="393.6" cy="150" r="5.5"/>
<text x="570" y="155" class="th">none</text>
<text x="12" y="191" class="th">Munich 2017</text>
<text x="12" y="208" class="t2">atoms, 398 m</text>
<path class="s1" d="M329.5 191H347.8"/>
<circle class="f1" cx="338.7" cy="191" r="5.5"/>
<text x="570" y="196" class="th">none</text>
<text x="12" y="232" class="th">Zurich 2023</text>
<text x="12" y="249" class="t2">superconducting, 30 m</text>
<path class="s1" d="M297.3 232H299.2"/>
<circle class="f1" cx="298.3" cy="232" r="5.5"/>
<text x="570" y="237" class="th">none</text>
</svg>
<figcaption>CHSH values of five experiments. A large $S$ and a convincing test are different things: the early photon experiments came close to $2\sqrt 2$ on the pairs they kept, while the loophole-free ones (blue circles) have smaller violations with no trial discarded. The 2015 Vienna and Boulder tests are absent because they used a different inequality.</figcaption>
</figure>

### Early tests (1972–1998)

| Year | Group | Platform | Result | Advance |
|------|-------|----------|--------|---------|
| 1972 | Freedman & Clauser (Berkeley) | Photons from a calcium atomic cascade | Violation by about 6 standard deviations | First experimental test; static polarizers |
| 1982 | Aspect, Grangier & Roger (Orsay) | Cascade photons, two-channel polarizers | $S = 2.697 \pm 0.015$, about 40 standard deviations | Direct CHSH measurement close to the quantum prediction |
| 1982 | Aspect, Dalibard & Roger (Orsay) | Cascade photons, switched analyzers | Violation by about 5 standard deviations | Settings changed during flight (quasi-periodically) |
| 1998 | Weihs, Zeilinger et al. (Innsbruck) | Polarization-entangled photons, stations about 400 m apart | $S \approx 2.73$, about 30 standard deviations | Independent fast random setting choices; strict Einstein locality |

Aspect's switched-analyzer experiment changed each photon's analyzer faster than light could cross between the stations, but the switching was periodic rather than random. Weihs et al. used physical random number generators at each station, closing the locality loophole for photons; the detection loophole remained open because only a few percent of pairs were registered.

### Loophole-free experiments (2015 onward)

| Year | Group | Platform and separation | Result | Notes |
|------|-------|-------------------------|--------|-------|
| 2015 | Hensen et al. (Delft) | NV-center electron spins in diamond, 1.3 km | $S = 2.42 \pm 0.20$, $p \approx 0.039$ | Event-ready (heralded) entanglement; 245 trials |
| 2015 | Giustina et al. (Vienna) | Polarization-entangled photons | $p \le 3.74 \times 10^{-31}$ (11.5 standard deviations) | Superconducting detectors; Eberhard inequality |
| 2015 | Shalm et al. (NIST Boulder) | Polarization-entangled photons | $p \approx 2.3 \times 10^{-7}$ (conservative) | Superconducting detectors; Eberhard inequality |
| 2017 | Rosenfeld et al. (Munich) | Trapped rubidium atoms, 398 m | $S = 2.221 \pm 0.033$, $p < 2.57 \times 10^{-9}$ | Heralded atom–atom entanglement |
| 2023 | Storz et al. (ETH Zurich) | Superconducting qubits, about 30 m cryogenic link | $S = 2.0747 \pm 0.0033$, over one million trials, $p < 10^{-108}$ | First loophole-free test with superconducting circuits |

The **Delft** experiment solved the distance problem with *entanglement swapping*: each electron spin was entangled with an emitted photon, the photons were brought together at a midpoint, and a successful joint measurement there heralded spin–spin entanglement, too far away for the setting choices to influence it. A second run brought the combined value to $S = 2.38 \pm 0.14$. The spin readout was fast and essentially deterministic, closing the detection loophole; the 1.3 km separation closed the locality loophole. The price was a very low event rate. The **Vienna** and **NIST** photonic experiments instead used superconducting single-photon detectors with efficiencies above the Eberhard threshold, combined with fast random setting choices, giving far higher event rates and statistical significance. The **ETH Zurich** experiment showed the same can be done with superconducting circuits, a platform relevant to distributed quantum computing, by cooling a 30 m waveguide link to millikelvin temperatures.

### Freedom-of-choice tests

- **The BIG Bell Test** (performed November 2016, published 2018) had roughly 100,000 volunteers worldwide generate setting bits through an online game, which drove Bell tests at laboratories on several continents using photons, atoms and superconducting circuits.
- **Cosmic Bell tests** chose settings from the color of astronomical photons. Handsteiner et al. (2017) used Milky Way stars, pushing any setting-correlating mechanism back about 600 years; Rauch et al. (2018) used two high-redshift quasars, pushing it back at least 7.8 billion years, with a violation of 9.3 standard deviations.

### Recognition

The 2022 Nobel Prize in Physics was awarded to Alain Aspect, John Clauser, and Anton Zeilinger "for experiments with entangled photons, establishing the violation of Bell inequalities and pioneering quantum information science."

## Implications

### No-signaling

A Bell violation does not allow faster-than-light communication. For any quantum state and any local measurements, each party's marginal outcome distribution is independent of the other party's setting:

$$
\sum_{A} P(A, B \mid x, y) = \sum_{A} P(A, B \mid x', y) \quad \text{for all } B, y, x, x'.
$$

Bob sees the same local statistics whatever Alice does; the correlations appear only when the two records are compared over an ordinary classical channel. Quantum nonlocality is a property of correlations, not of signals, and is compatible with relativistic causality. (See the no-communication discussion on the [Quantum Computing](qm-computing.html#entanglement-as-a-resource) page.)

### Device-independent protocols

Because a CHSH value above $2$ cannot be produced by any local classical mechanism, it certifies properties of devices treated as black boxes, characterized only by their inputs and outputs. This is **device-independent (DI)** quantum information:

- **Certified randomness.** A violation bounds how predictable the outcomes can be to anyone, including the device manufacturer. NIST demonstrated certified randomness from a loophole-free Bell test in 2018, and the Colorado University Randomness Beacon (CURBy), run by NIST and the University of Colorado Boulder and described in *Nature* in June 2025, publishes Bell-certified random numbers as a public service.
- **Device-independent quantum key distribution (DIQKD).** The size of the violation bounds an eavesdropper's information, so security does not depend on trusting the hardware. The first experimental demonstrations were reported in 2022 with trapped ions and with trapped atoms; in 2026 a group at USTC reported a positive key rate, in the limit of long runs, between single atoms linked by 100 km of fibre, and a rate valid for finite data at 11 km ([Lu et al., *Science* 391, 592](https://arxiv.org/abs/2602.09596)). Key rates remain far below those of conventional QKD.
- **Self-testing.** Observing $\lvert S\rvert = 2\sqrt 2$ exactly certifies, up to local isometries, that the devices share a maximally entangled pair and measure anticommuting observables. Robust versions tolerate small deviations and are used to benchmark quantum hardware.

## See also

- [Systems & Phenomena](systems-and-phenomena.html#entanglement): entangled states and the no-communication theorem in outline.
- [States, Operators & Dynamics](formalism.html): Pauli matrices, the singlet state and the measurement rules behind $E(\mathbf a,\mathbf b)$.
- [The Physics of Qubits](qm-computing.html): entanglement as a computational resource.
- [Research Frontiers](qm-research-frontiers.html#foundations-and-open-questions): open foundational questions.
