---
layout: docs
title: "AI: Deep Learning Theory"
description: "What is known about why deep networks work: what they can represent, how gradients reach every layer, how gradient descent moves, and why huge models still generalize."
permalink: /docs/technology/ai/deep-learning-theory.html
---

Three questions organize this page. Can a network represent the function you want (**approximation**)? Can gradient descent find it (**optimization**)? Will what it finds work on new data (**generalization**)? The first is largely answered. The second is understood in idealized limits and partly in practice. The third is still open for networks of realistic size. Most of the plots here are measurements on networks small enough to rerun on a laptop.

[Deep Learning Architectures](deep-learning-architectures.html) describes the models themselves, and [ML Foundations](ml-foundations.html) the classical learning theory this page keeps running into.

Start by training one. Everything in this lab, including the backward pass, is written out in about a hundred lines of plain JavaScript.

{% include lab.html id="neural-network" title="Train a small network" caption="The left picture is the network's output, with a line drawn along the boundary; the small squares show what each hidden unit responds to. Things to try: set the activation to none and see that extra units do not help. On the circle, two tanh units cannot close a loop around the inner class but three can. The two spirals need more: with two layers of 8 they come apart cleanly. Then go back to the circle with three units, let it settle, push the learning rate all the way to the right and watch the loss jump." %}

Click through the hidden units and the idea of a layer becomes concrete: each unit in the first layer is a soft straight cut, and the output combines the cuts. With a second layer, units combine cuts into curved shapes, and the output combines the shapes.

## Universal Approximation

### Single hidden layer

**Cybenko (1989)** proved that a network with one hidden layer of sigmoidal units can approximate any continuous function on the unit cube as closely as you like. For any continuous $g$ and any $\varepsilon > 0$ there is a width $N$ and a choice of parameters such that

$$f(x) = \sum_{j=1}^{N} \alpha_j\, \sigma\!\left(w_j^\top x + b_j\right) \qquad\text{satisfies}\qquad \sup_{x \in [0,1]^n}\left| f(x) - g(x) \right| < \varepsilon.$$

With ReLU units in one dimension you can see why:

<figure class="fig fig--wide">
<svg viewBox="0 0 720 206" role="img" aria-label="Piecewise-linear approximations of a sine with 4, 8 and 16 ReLU units">
<path class="grid" d="M50 170.1L235 170.1"/>
<text x="43" y="174.1" class="t2" text-anchor="end">−1</text>
<path class="grid" d="M50 111L235 111"/>
<text x="43" y="115" class="t2" text-anchor="end">0</text>
<path class="grid" d="M50 51.9L235 51.9"/>
<text x="43" y="55.9" class="t2" text-anchor="end">1</text>
<text x="50" y="193" class="t2" text-anchor="middle">0</text>
<text x="142.5" y="193" class="t2" text-anchor="middle">0.5</text>
<text x="235" y="193" class="t2" text-anchor="middle">1</text>
<path class="axis" d="M50 46V176H235"/>
<path class="axis" stroke-opacity="0.5" stroke-width="5" d="M50 111L52.3 106.4L54.6 101.8L56.9 97.2L59.2 92.7L61.6 88.4L63.9 84.2L66.2 80.1L68.5 76.3L70.8 72.6L73.1 69.2L75.4 66.1L77.8 63.2L80.1 60.6L82.4 58.3L84.7 56.4L87 54.8L89.3 53.5L91.6 52.6L93.9 52.1L96.2 51.9L98.6 52.1L100.9 52.6L103.2 53.5L105.5 54.8L107.8 56.4L110.1 58.3L112.4 60.6L114.8 63.2L117.1 66.1L119.4 69.2L121.7 72.6L124 76.3L126.3 80.1L128.6 84.2L130.9 88.4L133.2 92.7L135.6 97.2L137.9 101.8L140.2 106.4L142.5 111L144.8 115.6L147.1 120.2L149.4 124.8L151.8 129.3L154.1 133.6L156.4 137.8L158.7 141.9L161 145.7L163.3 149.4L165.6 152.8L167.9 155.9L170.2 158.8L172.6 161.4L174.9 163.7L177.2 165.6L179.5 167.2L181.8 168.5L184.1 169.4L186.4 169.9L188.8 170.1L191.1 169.9L193.4 169.4L195.7 168.5L198 167.2L200.3 165.6L202.6 163.7L204.9 161.4L207.2 158.8L209.6 155.9L211.9 152.8L214.2 149.4L216.5 145.7L218.8 141.9L221.1 137.8L223.4 133.6L225.8 129.3L228.1 124.8L230.4 120.2L232.7 115.6L235 111"/>
<path class="s2" d="M50 111L96.2 51.9L142.5 111L188.8 170.1L235 111"/>
<circle class="f2" cx="50" cy="111" r="3"/>
<circle class="f2" cx="96.2" cy="51.9" r="3"/>
<circle class="f2" cx="142.5" cy="111" r="3"/>
<circle class="f2" cx="188.8" cy="170.1" r="3"/>
<text x="50" y="26" class="th">4 units</text>
<text x="235" y="26" class="t2" text-anchor="end">max error 0.211</text>
<path class="grid" d="M275 170.1L460 170.1"/>
<text x="268" y="174.1" class="t2" text-anchor="end">−1</text>
<path class="grid" d="M275 111L460 111"/>
<text x="268" y="115" class="t2" text-anchor="end">0</text>
<path class="grid" d="M275 51.9L460 51.9"/>
<text x="268" y="55.9" class="t2" text-anchor="end">1</text>
<text x="275" y="193" class="t2" text-anchor="middle">0</text>
<text x="367.5" y="193" class="t2" text-anchor="middle">0.5</text>
<text x="460" y="193" class="t2" text-anchor="middle">1</text>
<path class="axis" d="M275 46V176H460"/>
<path class="axis" stroke-opacity="0.5" stroke-width="5" d="M275 111L277.3 106.4L279.6 101.8L281.9 97.2L284.2 92.7L286.6 88.4L288.9 84.2L291.2 80.1L293.5 76.3L295.8 72.6L298.1 69.2L300.4 66.1L302.8 63.2L305.1 60.6L307.4 58.3L309.7 56.4L312 54.8L314.3 53.5L316.6 52.6L318.9 52.1L321.2 51.9L323.6 52.1L325.9 52.6L328.2 53.5L330.5 54.8L332.8 56.4L335.1 58.3L337.4 60.6L339.8 63.2L342.1 66.1L344.4 69.2L346.7 72.6L349 76.3L351.3 80.1L353.6 84.2L355.9 88.4L358.2 92.7L360.6 97.2L362.9 101.8L365.2 106.4L367.5 111L369.8 115.6L372.1 120.2L374.4 124.8L376.8 129.3L379.1 133.6L381.4 137.8L383.7 141.9L386 145.7L388.3 149.4L390.6 152.8L392.9 155.9L395.2 158.8L397.6 161.4L399.9 163.7L402.2 165.6L404.5 167.2L406.8 168.5L409.1 169.4L411.4 169.9L413.8 170.1L416.1 169.9L418.4 169.4L420.7 168.5L423 167.2L425.3 165.6L427.6 163.7L429.9 161.4L432.2 158.8L434.6 155.9L436.9 152.8L439.2 149.4L441.5 145.7L443.8 141.9L446.1 137.8L448.4 133.6L450.8 129.3L453.1 124.8L455.4 120.2L457.7 115.6L460 111"/>
<path class="s2" d="M275 111L298.1 69.2L321.2 51.9L344.4 69.2L367.5 111L390.6 152.8L413.8 170.1L436.9 152.8L460 111"/>
<circle class="f2" cx="275" cy="111" r="3"/>
<circle class="f2" cx="298.1" cy="69.2" r="3"/>
<circle class="f2" cx="321.2" cy="51.9" r="3"/>
<circle class="f2" cx="344.4" cy="69.2" r="3"/>
<circle class="f2" cx="367.5" cy="111" r="3"/>
<circle class="f2" cx="390.6" cy="152.8" r="3"/>
<circle class="f2" cx="413.8" cy="170.1" r="3"/>
<circle class="f2" cx="436.9" cy="152.8" r="3"/>
<text x="275" y="26" class="th">8 units</text>
<text x="460" y="26" class="t2" text-anchor="end">max error 0.070</text>
<path class="grid" d="M500 170.1L685 170.1"/>
<text x="493" y="174.1" class="t2" text-anchor="end">−1</text>
<path class="grid" d="M500 111L685 111"/>
<text x="493" y="115" class="t2" text-anchor="end">0</text>
<path class="grid" d="M500 51.9L685 51.9"/>
<text x="493" y="55.9" class="t2" text-anchor="end">1</text>
<text x="500" y="193" class="t2" text-anchor="middle">0</text>
<text x="592.5" y="193" class="t2" text-anchor="middle">0.5</text>
<text x="685" y="193" class="t2" text-anchor="middle">1</text>
<path class="axis" d="M500 46V176H685"/>
<path class="axis" stroke-opacity="0.5" stroke-width="5" d="M500 111L502.3 106.4L504.6 101.8L506.9 97.2L509.2 92.7L511.6 88.4L513.9 84.2L516.2 80.1L518.5 76.3L520.8 72.6L523.1 69.2L525.4 66.1L527.8 63.2L530.1 60.6L532.4 58.3L534.7 56.4L537 54.8L539.3 53.5L541.6 52.6L543.9 52.1L546.2 51.9L548.6 52.1L550.9 52.6L553.2 53.5L555.5 54.8L557.8 56.4L560.1 58.3L562.4 60.6L564.8 63.2L567.1 66.1L569.4 69.2L571.7 72.6L574 76.3L576.3 80.1L578.6 84.2L580.9 88.4L583.2 92.7L585.6 97.2L587.9 101.8L590.2 106.4L592.5 111L594.8 115.6L597.1 120.2L599.4 124.8L601.8 129.3L604.1 133.6L606.4 137.8L608.7 141.9L611 145.7L613.3 149.4L615.6 152.8L617.9 155.9L620.2 158.8L622.6 161.4L624.9 163.7L627.2 165.6L629.5 167.2L631.8 168.5L634.1 169.4L636.4 169.9L638.8 170.1L641.1 169.9L643.4 169.4L645.7 168.5L648 167.2L650.3 165.6L652.6 163.7L654.9 161.4L657.2 158.8L659.6 155.9L661.9 152.8L664.2 149.4L666.5 145.7L668.8 141.9L671.1 137.8L673.4 133.6L675.8 129.3L678.1 124.8L680.4 120.2L682.7 115.6L685 111"/>
<path class="s2" d="M500 111L511.6 88.4L523.1 69.2L534.7 56.4L546.2 51.9L557.8 56.4L569.4 69.2L580.9 88.4L592.5 111L604.1 133.6L615.6 152.8L627.2 165.6L638.8 170.1L650.3 165.6L661.9 152.8L673.4 133.6L685 111"/>
<circle class="f2" cx="500" cy="111" r="3"/>
<circle class="f2" cx="511.6" cy="88.4" r="3"/>
<circle class="f2" cx="523.1" cy="69.2" r="3"/>
<circle class="f2" cx="534.7" cy="56.4" r="3"/>
<circle class="f2" cx="546.2" cy="51.9" r="3"/>
<circle class="f2" cx="557.8" cy="56.4" r="3"/>
<circle class="f2" cx="569.4" cy="69.2" r="3"/>
<circle class="f2" cx="580.9" cy="88.4" r="3"/>
<circle class="f2" cx="592.5" cy="111" r="3"/>
<circle class="f2" cx="604.1" cy="133.6" r="3"/>
<circle class="f2" cx="615.6" cy="152.8" r="3"/>
<circle class="f2" cx="627.2" cy="165.6" r="3"/>
<circle class="f2" cx="638.8" cy="170.1" r="3"/>
<circle class="f2" cx="650.3" cy="165.6" r="3"/>
<circle class="f2" cx="661.9" cy="152.8" r="3"/>
<circle class="f2" cx="673.4" cy="133.6" r="3"/>
<text x="500" y="26" class="th">16 units</text>
<text x="685" y="26" class="t2" text-anchor="end">max error 0.019</text>
</svg>
<figcaption>A one-hidden-layer ReLU network is a piecewise-linear function, and each unit contributes one kink (dot). Placing kinks evenly along sin(2πx) (grey), doubling the width takes the worst error from 0.21 to 0.07 to 0.019, closing in on a factor of four each time.</figcaption>
</figure>

The sigmoid is not special. **Hornik (1991)** extended the result to any continuous, bounded, non-constant activation, and **Leshno et al. (1993)** found the exact condition: a continuous activation works if and only if it is **not a polynomial**. ReLU qualifies.

What the theorem leaves out matters more than what it says. It does not bound $N$, which for generic functions grows exponentially with the input dimension. And it says nothing about whether training would find the weights.

### Dimension-independent rates: Barron's theorem

**Barron (1993)** identified functions for which the width does *not* explode. If the Fourier transform of $g$ has a finite first moment

$$C_g = \int_{\mathbb{R}^n} \lVert \omega \rVert \, |\hat{g}(\omega)| \, d\omega < \infty,$$

then on a ball of radius $r$, under any probability measure $\mu$, some network with $N$ sigmoidal units achieves

$$\int_{B_r} \left( f_N(x) - g(x) \right)^2 \mu(dx) \;\le\; \frac{(2 C_g r)^2}{N}.$$

The rate $1/N$ does not depend on the dimension $n$. No method that combines $N$ *fixed* basis functions can match that: its worst case over the same class is of order $N^{-2/n}$, which for $n = 20$ means that halving the error takes about a thousand times as many functions. The network wins because it chooses its basis functions to suit the target. (The dimension can still hide inside $C_g$.)

### Depth separation

Some functions are far cheaper to build deep than wide. The standard example is folding a line in half, repeatedly:

<figure class="fig fig--wide">
<svg viewBox="0 0 720 234" role="img" aria-label="A tent map composed with itself one, two and five times">
<path class="grid" d="M50 166L235 166"/>
<text x="43" y="170" class="t2" text-anchor="end">0</text>
<path class="grid" d="M50 46L235 46"/>
<text x="43" y="50" class="t2" text-anchor="end">1</text>
<text x="50" y="183" class="t2" text-anchor="middle">0</text>
<text x="235" y="183" class="t2" text-anchor="middle">1</text>
<path class="axis" d="M50 46V166H235"/>
<path class="s1" d="M50 166L142.5 46L235 166"/>
<text x="50" y="26" class="th">One layer</text>
<text x="142" y="204" class="t2" text-anchor="middle">folded: 2 units, 2 pieces</text>
<text x="142" y="222" class="t2" text-anchor="middle">one-layer version: 2 units</text>
<path class="grid" d="M275 166L460 166"/>
<text x="268" y="170" class="t2" text-anchor="end">0</text>
<path class="grid" d="M275 46L460 46"/>
<text x="268" y="50" class="t2" text-anchor="end">1</text>
<text x="275" y="183" class="t2" text-anchor="middle">0</text>
<text x="460" y="183" class="t2" text-anchor="middle">1</text>
<path class="axis" d="M275 46V166H460"/>
<path class="s1" d="M275 166L321.2 46L367.5 166L413.8 46L460 166"/>
<text x="275" y="26" class="th">Two layers</text>
<text x="367" y="204" class="t2" text-anchor="middle">folded: 4 units, 4 pieces</text>
<text x="367" y="222" class="t2" text-anchor="middle">one-layer version: 4 units</text>
<path class="grid" d="M500 166L685 166"/>
<text x="493" y="170" class="t2" text-anchor="end">0</text>
<path class="grid" d="M500 46L685 46"/>
<text x="493" y="50" class="t2" text-anchor="end">1</text>
<text x="500" y="183" class="t2" text-anchor="middle">0</text>
<text x="685" y="183" class="t2" text-anchor="middle">1</text>
<path class="axis" d="M500 46V166H685"/>
<path class="s1" d="M500 166L505.8 46L511.6 166L517.3 46L523.1 166L528.9 46L534.7 166L540.5 46L546.2 166L552 46L557.8 166L563.6 46L569.4 166L575.2 46L580.9 166L586.7 46L592.5 166L598.3 46L604.1 166L609.8 46L615.6 166L621.4 46L627.2 166L633 46L638.8 166L644.5 46L650.3 166L656.1 46L661.9 166L667.7 46L673.4 166L679.2 46L685 166"/>
<text x="500" y="26" class="th">Five layers</text>
<text x="592" y="204" class="t2" text-anchor="middle">folded: 10 units, 32 pieces</text>
<text x="592" y="222" class="t2" text-anchor="middle">one-layer version: 32 units</text>
</svg>
<figcaption>The tent map needs two ReLU units: 2·relu(x) − 4·relu(x − ½) on [0, 1]. Feeding its output into another copy folds the interval again. Each extra layer costs two units and doubles the number of linear pieces; a one-hidden-layer network has to pay for every piece separately.</figcaption>
</figure>

| Result | Statement |
|--------|-----------|
| **Montúfar et al. (2014)** | With $n$ inputs, $L$ hidden layers and width $m \ge n$, a ReLU network can cut its input space into at least $\Omega\!\left((m/n)^{(L-1)n}\, m^n\right)$ linear regions: exponential in depth, polynomial in width |
| **Telgarsky (2016)** | For every $k$ there is a network with $\Theta(k^3)$ layers of constant width that no network with $O(k)$ layers can approximate unless it has $\Omega(2^k)$ units |
| **Eldan & Shamir (2016)** | Some radial functions on $\mathbb{R}^n$ need width exponential in $n$ with one hidden layer, but only polynomial with two |

Depth is an advantage when the target is itself a composition of steps. These results show such functions exist; that natural images and language are of this kind is a plausible belief, not a theorem.

## Backpropagation

Good weights exist. To find them, gradient descent needs the derivative of the loss with respect to every weight, and **backpropagation** gets all of them in one backward sweep.

### A worked example

Take the smallest network with all the parts: one input, one tanh unit, one output, squared error. The input is $x = 2$ and the target is $y = 0$.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 222" role="img" aria-label="Backpropagation through a four-parameter network with numbers">
<defs><marker id="bp" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10Z"/></marker></defs>
<rect class="box" x="20" y="80" width="50" height="56" rx="6"/>
<text x="45" y="103" text-anchor="middle">x</text>
<text x="45" y="125" class="th" text-anchor="middle">2</text>
<path class="edge" d="M70 100L168 100" marker-end="url(#bp)"/>
<rect class="box" x="170" y="80" width="104" height="56" rx="6"/>
<text x="222" y="103" text-anchor="middle">z = w₁x + b₁</text>
<text x="222" y="125" class="th" text-anchor="middle">0.500</text>
<text x="222" y="166" class="th" text-anchor="middle">1.054</text>
<path class="edge" d="M274 100L318 100" marker-end="url(#bp)"/>
<path class="s2" stroke-dasharray="5 4" d="M320 160H278"/>
<path class="f2" d="M273 160l9 -5v10z"/>
<rect class="box" x="320" y="80" width="104" height="56" rx="6"/>
<text x="372" y="103" text-anchor="middle">a = tanh z</text>
<text x="372" y="125" class="th" text-anchor="middle">0.462</text>
<text x="372" y="166" class="th" text-anchor="middle">1.340</text>
<path class="edge" d="M424 100L468 100" marker-end="url(#bp)"/>
<path class="s2" stroke-dasharray="5 4" d="M470 160H428"/>
<path class="f2" d="M423 160l9 -5v10z"/>
<rect class="box" x="470" y="80" width="104" height="56" rx="6"/>
<text x="522" y="103" text-anchor="middle">ŷ = w₂a + b₂</text>
<text x="522" y="125" class="th" text-anchor="middle">0.893</text>
<text x="522" y="166" class="th" text-anchor="middle">0.893</text>
<path class="edge" d="M574 100L618 100" marker-end="url(#bp)"/>
<path class="s2" stroke-dasharray="5 4" d="M620 160H578"/>
<path class="f2" d="M573 160l9 -5v10z"/>
<rect class="hot" x="620" y="80" width="90" height="56" rx="6"/>
<text x="665" y="103" text-anchor="middle">½(ŷ − y)²</text>
<text x="665" y="125" class="th" text-anchor="middle">0.399</text>
<text x="665" y="166" class="th" text-anchor="middle">1</text>
<text x="193" y="30" text-anchor="middle">w₁ = 0.5</text>
<path class="edge" d="M193 38L193 78" marker-end="url(#bp)"/>
<text x="193" y="206" class="th" text-anchor="middle">2.107</text>
<text x="251" y="30" text-anchor="middle">b₁ = −0.5</text>
<path class="edge" d="M251 38L251 78" marker-end="url(#bp)"/>
<text x="251" y="206" class="th" text-anchor="middle">1.054</text>
<text x="493" y="30" text-anchor="middle">w₂ = 1.5</text>
<path class="edge" d="M493 38L493 78" marker-end="url(#bp)"/>
<text x="493" y="206" class="th" text-anchor="middle">0.413</text>
<text x="551" y="30" text-anchor="middle">b₂ = 0.2</text>
<path class="edge" d="M551 38L551 78" marker-end="url(#bp)"/>
<text x="551" y="206" class="th" text-anchor="middle">0.893</text>
<text x="20" y="166" class="t2">∂L/∂node</text>
<text x="20" y="206" class="t2">∂L/∂weight</text>
<text x="695" y="206" class="t2" text-anchor="end">target y = 0</text>
<text x="297" y="186" class="t2" text-anchor="middle">× 0.786</text>
<text x="447" y="186" class="t2" text-anchor="middle">× w₂ = 1.5</text>
</svg>
<figcaption>One forward pass (solid, left to right) and one backward pass (dashed, right to left). Each backward step multiplies by one local slope. A weight’s gradient is the error at its node times the value that came in: 2.107 = 1.054 × 2.</figcaption>
</figure>

Read the row of node gradients from the right. The output is 0.893 too high, so $\partial L/\partial \hat y = 0.893$. The unit's activation reaches the output through $w_2 = 1.5$, so its gradient is $0.893 \times 1.5 = 1.340$. The tanh has slope $1 - 0.462^2 = 0.786$ there, giving $1.054$ at $z$. A gradient step of size 0.1 on all four parameters takes the loss from 0.399 to 0.003.

Nothing was computed twice. The error at $z$ reuses the error at $a$, which reuses the error at $\hat y$. That reuse is the entire algorithm.

### The four equations

For an $L$-layer network

$$z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)}, \qquad a^{(l)} = \sigma\!\left(z^{(l)}\right), \qquad a^{(0)} = x,$$

write $\delta^{(l)} = \partial \mathcal{L} / \partial z^{(l)}$ for the error at layer $l$. Then

$$\delta^{(L)} = \nabla_{a^{(L)}} \mathcal{L} \odot \sigma'\!\left(z^{(L)}\right), \qquad \delta^{(l)} = \left( W^{(l+1)\top} \delta^{(l+1)} \right) \odot \sigma'\!\left(z^{(l)}\right),$$

$$\frac{\partial \mathcal{L}}{\partial W^{(l)}} = \delta^{(l)} \, a^{(l-1)\top}, \qquad \frac{\partial \mathcal{L}}{\partial b^{(l)}} = \delta^{(l)}.$$

Errors start at the output, travel back through the transposed weights, and meet the stored activations to give the gradients.

### Cost

Backpropagation is **reverse-mode automatic differentiation**. For one scalar loss it returns the gradient with respect to *all* parameters for a small constant multiple of the cost of a forward pass, usually two to three. Estimating the same gradient by nudging one weight at a time would take a forward pass per weight: billions of them for a language model.

The price is memory, since every activation has to be kept until the backward pass needs it. **Activation checkpointing** keeps only some and recomputes the rest.

```python
import torch

x = torch.tensor(2.0)
w1, b1, w2, b2 = (torch.tensor(v, requires_grad=True) for v in (0.5, -0.5, 1.5, 0.2))

loss = 0.5 * (w2 * torch.tanh(w1 * x + b1) + b2) ** 2   # records the graph
loss.backward()                                         # one sweep
print([round(p.grad.item(), 3) for p in (w1, b1, w2, b2)])
# [2.107, 1.054, 0.413, 0.893]
```

### Vanishing and exploding gradients

Unrolling the recursion gives a product with one factor per layer:

$$\left\lVert \delta^{(1)} \right\rVert \;\le\; \left\lVert \delta^{(L)} \right\rVert \prod_{l=2}^{L} \left\lVert W^{(l)} \right\rVert \, \max_z \left| \sigma'(z) \right|.$$

Factors below 1 make the gradient shrink exponentially with depth (**vanishing**); factors above 1 can make it grow (**exploding**). The sigmoid is a bad case, because its slope never exceeds $1/4$: ten layers of it, with weight matrices of norm 1, cut the gradient by at least a million. The remedies are activations that do not saturate, careful initialization, normalization and residual connections.

## Signal Propagation: Initialization, Normalization, and Residuals

A deep network can learn only if signals keep roughly the same size from layer to layer, activations on the way forward and gradients on the way back.

### Variance-preserving initialization

For a layer with $n_{\text{in}}$ inputs and independent zero-mean weights,

$$\mathrm{Var}\!\left(z^{(l)}\right) = n_{\text{in}}\, \mathrm{Var}\!\left(W^{(l)}\right) \mathbb{E}\!\left[\big(a^{(l-1)}\big)^2\right].$$

A ReLU discards half of a symmetric input's energy, so the weights have to make up for it: $\mathrm{Var}(W) = 2/n_{\text{in}}$. Being off by a small factor is not a small mistake, because the factor is raised to the power of the depth.

<figure class="fig">
<svg viewBox="0 0 760 322" role="img" aria-label="Activation size through 50 ReLU layers under three weight variances">
<path class="grid" d="M60 274L540 274"/>
<text x="53" y="278" class="t2" text-anchor="end">10⁻⁸</text>
<path class="grid" d="M60 239.7L540 239.7"/>
<text x="53" y="243.7" class="t2" text-anchor="end">10⁻⁶</text>
<path class="grid" d="M60 205.4L540 205.4"/>
<text x="53" y="209.4" class="t2" text-anchor="end">10⁻⁴</text>
<path class="grid" d="M60 171.1L540 171.1"/>
<text x="53" y="175.1" class="t2" text-anchor="end">10⁻²</text>
<path class="grid" d="M60 136.9L540 136.9"/>
<text x="53" y="140.9" class="t2" text-anchor="end">1</text>
<path class="grid" d="M60 102.6L540 102.6"/>
<text x="53" y="106.6" class="t2" text-anchor="end">10²</text>
<path class="grid" d="M60 68.3L540 68.3"/>
<text x="53" y="72.3" class="t2" text-anchor="end">10⁴</text>
<path class="grid" d="M60 34L540 34"/>
<text x="53" y="38" class="t2" text-anchor="end">10⁶</text>
<text x="60" y="291" class="t2" text-anchor="middle">0</text>
<text x="156" y="291" class="t2" text-anchor="middle">10</text>
<text x="252" y="291" class="t2" text-anchor="middle">20</text>
<text x="348" y="291" class="t2" text-anchor="middle">30</text>
<text x="444" y="291" class="t2" text-anchor="middle">40</text>
<text x="540" y="291" class="t2" text-anchor="middle">50</text>
<path class="axis" d="M60 34V274H540"/>
<text x="300" y="311" class="t2" text-anchor="middle">layer</text>
<text x="30" y="23" class="t2">RMS activation</text>
<path class="s1" d="M60 136.9L69.6 139.4L79.2 141.9L88.8 144.3L98.4 146.8L108 149.5L117.6 152.1L127.2 154.5L136.8 157.1L146.4 159.9L156 162.3L165.6 164.8L175.2 167.3L184.8 170L194.4 172.6L204 175.2L213.6 177.8L223.2 180.1L232.8 182.8L242.4 185.5L252 188.2L261.6 191L271.2 193.4L280.8 195.7L290.4 198.4L300 200.7L309.6 203.1L319.2 205.3L328.8 207.7L338.4 210.2L348 213.1L357.6 215.8L367.2 218.4L376.8 221L386.4 223.4L396 225.9L405.6 228.7L415.2 231.4L424.8 234.2L434.4 237.2L444 239.9L453.6 242.9L463.2 245.4L472.8 247.9L482.4 250.4L492 252.8L501.6 255.6L511.2 258.2L520.8 260.9L530.4 263.3L540 266"/>
<path class="s3" d="M60 136.9L69.6 136.9L79.2 136.7L88.8 136.5L98.4 136.5L108 136.6L117.6 136.6L127.2 136.4L136.8 136.5L146.4 136.7L156 136.5L165.6 136.4L175.2 136.3L184.8 136.5L194.4 136.5L204 136.5L213.6 136.6L223.2 136.3L232.8 136.4L242.4 136.5L252 136.6L261.6 136.8L271.2 136.6L280.8 136.4L290.4 136.5L300 136.2L309.6 136L319.2 135.7L328.8 135.4L338.4 135.4L348 135.7L357.6 135.8L367.2 135.8L376.8 135.8L386.4 135.7L396 135.6L405.6 135.8L415.2 135.9L424.8 136.1L434.4 136.5L444 136.7L453.6 137.1L463.2 137L472.8 136.9L482.4 136.9L492 136.6L501.6 136.9L511.2 136.9L520.8 137L530.4 136.9L540 137"/>
<path class="s2" d="M60 136.9L69.6 135.4L79.2 133.7L88.8 132L98.4 130.5L108 129.1L117.6 127.5L127.2 125.9L136.8 124.4L146.4 123.1L156 121.4L165.6 119.8L175.2 118.2L184.8 116.9L194.4 115.4L204 113.8L213.6 112.4L223.2 110.6L232.8 109.2L242.4 107.8L252 106.5L261.6 105.1L271.2 103.4L280.8 101.7L290.4 100.3L300 98.4L309.6 96.8L319.2 94.9L328.8 93.2L338.4 91.6L348 90.4L357.6 89L367.2 87.5L376.8 86L386.4 84.4L396 82.8L405.6 81.5L415.2 80.1L424.8 78.8L434.4 77.7L444 76.3L453.6 75.2L463.2 73.6L472.8 72L482.4 70.5L492 68.7L501.6 67.5L511.2 66L520.8 64.6L530.4 62.9L540 61.6"/>
<text x="548" y="65.6">variance 3/n: ×1.22 per layer</text>
<text x="548" y="141">He, 2/n: stays near 1</text>
<text x="548" y="270">1/n: ×0.71 per layer</text>
</svg>
<figcaption>A measured forward pass through 50 ReLU layers of width 512, at initialization, averaged over three random draws. Weight variances of 1/n and 3/n look harmless and differ from the right one by a factor of 2 and 1.5. After 50 layers they are 34 million times too small and 25 thousand times too large.</figcaption>
</figure>

| Scheme | $\mathrm{Var}(W)$ | For |
|--------|-------------------|---------------------|
| LeCun (1998) | $1/n_{\text{in}}$ | Linear, SELU |
| Xavier / Glorot (2010) | $2/(n_{\text{in}} + n_{\text{out}})$, a compromise between forward ($1/n_{\text{in}}$) and backward ($1/n_{\text{out}}$) | tanh, sigmoid |
| He / Kaiming (2015) | $2/n_{\text{in}}$ | ReLU family |

These rules fix the *average* gain. A stricter goal, **dynamical isometry** (Saxe et al., 2014; Pennington et al., 2017), asks every direction to be passed on with gain near 1. Orthogonal weights with tanh units achieve it, and [Xiao et al. (2018)](https://arxiv.org/abs/1806.05393) used this to train plain convolutional networks of 10,000 layers. ReLU networks cannot reach it.

### Residual connections

A residual block $x \mapsto x + \mathcal{F}(x)$ has Jacobian $I + \partial \mathcal{F}/\partial x$. Whatever $\mathcal{F}$ does, the identity term carries the gradient back. Signals can still grow, because each block adds variance: $L$ branches of unit variance leave the stream with variance about $L + 1$. Deep stacks therefore keep the branches small, by starting each branch's last layer at or near zero, or by scaling it with depth ($1/\sqrt{2L}$ in GPT-2, which has two branches per layer).

### Normalization layers

Normalization rescales activations explicitly at every step. The variants differ in what they average over:

| Layer | Statistics over | Notes |
|-------|-----------------|-------|
| **BatchNorm** (Ioffe & Szegedy, 2015) | The batch and all positions, per channel | Standard in CNNs. Uses running averages at test time; suffers with small or skewed batches |
| **LayerNorm** (Ba et al., 2016) | The features of one example or token | Independent of the batch |
| **RMSNorm** (Zhang & Sennrich, 2019) | As LayerNorm, without subtracting the mean | Cheaper; used in most current language models |
| **GroupNorm, InstanceNorm** | A group of channels; one channel | Detection and segmentation with small batches; style transfer |

$$\text{BatchNorm:}\quad y = \gamma\, \frac{x - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}} + \beta \qquad\qquad \text{RMSNorm:}\quad y = \gamma \odot \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}}$$

BatchNorm was introduced to reduce "internal covariate shift". **Santurkar et al. (2018)** found that a smoother loss surface, which tolerates larger learning rates, explains the benefit better. Normalization also has a side effect that surprises people: a layer followed by it computes the same function when its weights are scaled up, but its gradient then shrinks. The size of the weights acts as a hidden learning-rate control, and weight decay works largely by holding it in place.

Normalization is not strictly necessary. [Zhu et al. (2025)](https://arxiv.org/abs/2503.10622) replaced it in Transformers with an elementwise $\tanh(\alpha x)$ and matched the originals.

## Training Dynamics: Lazy and Feature-Learning Regimes

What happens as a network gets wider and wider? It depends on how the initialization and the learning rate are scaled along the way, and there are two very different answers.

| | Lazy (NTK) limit | Feature-learning limit (mean-field, muP) |
|---|---|---|
| Weights during training | Barely move | Move enough to change the features |
| Hidden representations | Fixed at random initialization | Learned |
| Model | Linear in its parameters; kernel regression | Nonlinear |
| Mathematics | Solvable in closed form | Limiting equations, usually solved numerically |
| Closest to | Very wide networks with small learning rates | Networks people train |

### The neural tangent kernel

The **neural tangent kernel** (NTK) of a network $f(x;\theta)$ compares two inputs by their parameter gradients:

$$\Theta(x, x') = \nabla_\theta f(x;\theta)^\top \, \nabla_\theta f(x';\theta).$$

It answers a concrete question: if a gradient step raises the output at $x$, how much does the output at $x'$ rise with it? Under gradient flow on squared error the training outputs obey $\dot{f}_t(X) = -\eta\, \Theta_t(X, X)\,(f_t(X) - y)$ exactly.

In general $\Theta$ changes as the network learns. **Jacot, Gabriel & Hongler (2018)** proved that, with suitable scaling, it stops changing as the width goes to infinity: many weights each move by a vanishing amount. The effect is easy to measure. One hidden layer of tanh units, 16 points of $\sin 3x$, 3,000 steps of gradient descent with NTK scaling, averaged over four runs:

| Width | Change in weights, relative | Change in kernel, relative |
|---|---|---|
| 16 | 102% | 83% |
| 64 | 48% | 22% |
| 256 | 22% | 6.3% |
| 1,024 | 11% | 1.4% |
| 4,096 | 6.0% | 0.5% |

All of them fit the data. The wide ones do it almost without moving, so the network stays equal to its first-order expansion around the starting point, $f(x;\theta_t) \approx f(x;\theta_0) + \nabla_\theta f(x;\theta_0)^\top (\theta_t - \theta_0)$. A linear model can be solved exactly:

$$f_t(X) - y = e^{-\eta\, \Theta_\infty t}\,\big(f_0(X) - y\big), \qquad f_\infty(x) = f_0(x) + \Theta_\infty(x, X)\, \Theta_\infty(X, X)^{-1} \big(y - f_0(X)\big).$$

The second formula is kernel regression. The first says that each eigen-direction of the kernel is learned at a rate set by its eigenvalue. Smooth, slowly varying functions have the largest eigenvalues, so they are learned first (**spectral bias**).

A related kernel describes the network *before* training: a random network of infinite width is a **Gaussian process** (Neal, 1996; Lee et al., 2018). Training only the last layer gives the mean prediction of that process; training all layers gives the NTK formula.

**What it explains, and what it does not.** The NTK shows why gradient descent can reach zero training loss on a non-convex problem: in this limit the problem is effectively convex. It cannot explain representation learning, because here the features never change. Networks trained normally usually beat their own tangent kernels on image and language tasks, and that gap measures what feature learning is worth.

### Maximal update parameterization and hyperparameter transfer

**Yang & Hu (2021)** asked which scalings of initialization and learning rate, layer by layer, keep a network stable at infinite width while every layer still learns. There is essentially one, the **maximal update parameterization** (muP). It has a practical payoff. Under the usual parameterization the best learning rate drifts as a model gets wider; under muP it stays put. So you can tune on a small model and reuse the settings on a large one (**muTransfer**, Yang et al., 2022), which matters when the large one can be trained only once.

## The Optimization Landscape

The loss of a deep network is not convex, yet plain gradient descent reliably drives it down. The reasons lie in how surfaces behave in very many dimensions, and in how gradient descent moves over them.

### Saddle points rather than bad local minima

Where the gradient is zero, the eigenvalues of the Hessian $H$ say what kind of point it is, and a minimum needs *all* of them positive. If each sign were a coin flip, a point in 100 dimensions would be a minimum with probability $2^{-100}$. The signs are not independent coins, but calculations on random surfaces agree with the conclusion: critical points with high loss are nearly always saddles, with some way down, and the true minima lie close to the bottom (**Dauphin et al., 2014**; **Choromanska et al., 2015**). What slows training is the flat ground near saddles, not traps. Noise from minibatches helps to leave it.

### Overparameterization and mode connectivity

With more parameters than constraints, the solutions form connected valleys, not isolated points. Independently trained networks can be joined by simple curves of low loss (**Garipov et al., 2018**; **Draxler et al., 2018**). Many can even be joined by a straight line, once hidden units have been reordered to match, since units can be permuted without changing the function. This is why **model merging** works: networks fine-tuned from the same checkpoint often lie in one valley, and the average of their weights lies there too.

### Flat and sharp minima

At a **flat** minimum the loss stays low when the weights are disturbed; at a **sharp** one it does not. Sharpness is commonly measured by the largest Hessian eigenvalue $\lambda_{\max}(H)$. Flat minima tend to generalize better, and **sharpness-aware minimization** (SAM; Foret et al., 2021) seeks them directly:

$$\min_{\theta} \; \max_{\lVert \epsilon \rVert_2 \le \rho} \; \mathcal{L}(\theta + \epsilon).$$

The link has limits. Scaling one ReLU layer up and the next one down by the same factor leaves the function unchanged but can make the minimum as sharp as you like (Dinh et al., 2017).

The largest eigenvalue can be had without ever forming $H$, because a Hessian-vector product costs about as much as two backward passes:

```python
import torch

def sharpness(loss_fn, params, iters=100):
    """Hessian eigenvalue of largest magnitude, by power iteration."""
    grads = torch.autograd.grad(loss_fn(), params, create_graph=True)
    v = [torch.randn_like(p) for p in params]
    eig = 0.0
    for _ in range(iters):
        norm = torch.sqrt(sum((x * x).sum() for x in v))
        v = [x / norm for x in v]
        Hv = torch.autograd.grad(grads, params, grad_outputs=v, retain_graph=True)
        eig = sum((h * x).sum() for h, x in zip(Hv, v)).item()
        v = [h.detach() for h in Hv]
    return eig
```

### The edge of stability

On a quadratic with curvature $\lambda$, gradient descent multiplies the error by $1 - \eta\lambda$ each step, so it diverges as soon as $\lambda > 2/\eta$. The textbook advice is to choose $\eta$ small enough for the curvature you have. **Cohen et al. (2021)** found that neural networks do the reverse: the curvature adapts to the step size.

<figure class="fig">
<svg viewBox="0 0 720 384" role="img" aria-label="Sharpness and loss during gradient descent at two step sizes">
<path class="grid" d="M60 184L660 184"/>
<text x="53" y="188" class="t2" text-anchor="end">0</text>
<path class="grid" d="M60 139.9L660 139.9"/>
<text x="53" y="143.9" class="t2" text-anchor="end">5</text>
<path class="grid" d="M60 95.8L660 95.8"/>
<text x="53" y="99.8" class="t2" text-anchor="end">10</text>
<path class="grid" d="M60 51.6L660 51.6"/>
<text x="53" y="55.6" class="t2" text-anchor="end">15</text>
<path class="axis" d="M60 34V184H660"/>
<text x="30" y="23" class="t2">largest Hessian eigenvalue</text>
<path class="axis dash" d="M60 95.8H660"/>
<path class="s1" d="M60 127.2L61.7 128.1L63.4 127.9L65.1 127L66.9 125.8L68.6 124.1L70.3 122.1L72 119.7L73.7 117L75.4 114L77.1 110.8L78.9 107.3L80.6 103.6L82.3 99.8L84 95.9L85.7 92L87.4 88.2L89.1 84.4L90.9 80.8L92.6 77.4L94.3 74.1L96 71L97.7 68.1L99.4 65.4L101.1 62.8L102.9 60.4L104.6 58.2L106.3 56L108 54.1L109.7 52.2L111.4 50.4L113.1 48.8L114.9 47.2L116.6 45.7L118.3 44.3L120 42.9L121.7 41.9L123.4 56.3L125.1 99.4L126.9 135.1L128.6 131.7L130.3 128.9L132 126.3L133.7 123.9L135.4 121.7L137.1 119.6L138.9 117.8L140.6 116.2L142.3 114.7L144 113.4L145.7 112.3L147.4 111.3L149.1 110.4L150.9 109.6L152.6 108.8L154.3 108.2L156 107.6L157.7 107.1L159.4 106.6L161.1 106.2L162.9 105.8L164.6 105.4L166.3 105L168 104.7L169.7 104.4L171.4 104.2L173.1 103.9L174.9 103.7L176.6 103.4L178.3 103.2L180 103L181.7 102.8L183.4 102.6L185.1 102.5L186.9 102.3L188.6 102.2L190.3 102L192 101.9L193.7 101.7L195.4 101.6L197.1 101.5L198.9 101.4L200.6 101.3L202.3 101.1L204 101L205.7 100.9L207.4 100.8L209.1 100.7L210.9 100.6L212.6 100.6L214.3 100.5L216 100.4L217.7 100.3L219.4 100.2L221.1 100.1L222.9 100.1L224.6 100L226.3 99.9L228 99.8L229.7 99.8L231.4 99.7L233.1 99.6L234.9 99.6L236.6 99.5L238.3 99.4L240 99.4L241.7 99.3L243.4 99.2L245.1 99.2L246.9 99.1L248.6 99.1L250.3 99L252 98.9L253.7 98.9L255.4 98.8L257.1 98.8L258.9 98.7L260.6 98.6L262.3 98.6L264 98.5L265.7 98.5L267.4 98.4L269.1 98.4L270.9 98.3L272.6 98.3L274.3 98.2L276 98.2L277.7 98.1L279.4 98L281.1 98L282.9 97.9L284.6 97.9L286.3 97.8L288 97.8L289.7 97.7L291.4 97.7L293.1 97.6L294.9 97.6L296.6 97.5L298.3 97.5L300 97.4L301.7 97.4L303.4 97.3L305.1 97.3L306.9 97.2L308.6 97.2L310.3 97.1L312 97.1L313.7 97L315.4 97L317.1 96.9L318.9 96.9L320.6 96.8L322.3 96.8L324 96.7L325.7 96.7L327.4 96.6L329.1 96.6L330.9 96.5L332.6 96.5L334.3 96.4L336 96.4L337.7 96.3L339.4 96.3L341.1 96.2L342.9 96.2L344.6 96.1L346.3 96.1L348 96L349.7 96L351.4 95.9L353.1 95.9L354.9 95.8L356.6 95.8L358.3 95.7L360 95.7L361.7 95.6L363.4 95.6L365.1 95.5L366.9 95.5L368.6 95.4L370.3 95.4L372 95.4L373.7 95.3L375.4 95.3L377.1 95.2L378.9 95.2L380.6 95.1L382.3 95.1L384 95L385.7 95L387.4 94.9L389.1 94.9L390.9 94.9L392.6 94.8L394.3 94.8L396 94.7L397.7 94.7L399.4 94.6L401.1 94.6L402.9 94.6L404.6 94.5L406.3 94.5L408 94.4L409.7 94.4L411.4 94.3L413.1 94.3L414.9 94.3L416.6 94.2L418.3 94.2L420 94.1L421.7 94.1L423.4 94.1L425.1 94L426.9 94L428.6 93.9L430.3 93.9L432 93.9L433.7 93.8L435.4 93.8L437.1 93.7L438.9 93.7L440.6 93.7L442.3 93.6L444 93.6L445.7 93.5L447.4 93.5L449.1 93.5L450.9 93.4L452.6 93.4L454.3 93.4L456 93.3L457.7 93.3L459.4 93.3L461.1 93.2L462.9 93.2L464.6 93.1L466.3 93.1L468 93.1L469.7 93L471.4 93L473.1 93L474.9 92.9L476.6 92.9L478.3 92.9L480 92.8L481.7 92.8L483.4 92.8L485.1 92.7L486.9 92.7L488.6 92.7L490.3 92.6L492 92.6L493.7 92.6L495.4 92.6L497.1 92.5L498.9 92.5L500.6 92.5L502.3 92.4L504 92.4L505.7 92.4L507.4 92.3L509.1 92.3L510.9 92.3L512.6 92.3L514.3 92.2L516 92.2L517.7 92.2L519.4 92.1L521.1 92.1L522.9 92.1L524.6 92.1L526.3 92L528 92L529.7 92L531.4 91.9L533.1 91.9L534.9 91.9L536.6 91.9L538.3 91.8L540 91.8L541.7 91.8L543.4 91.8L545.1 91.7L546.9 91.7L548.6 91.7L550.3 91.7L552 91.6L553.7 91.6L555.4 91.6L557.1 91.6L558.9 91.5L560.6 91.5L562.3 91.5L564 91.5L565.7 91.5L567.4 91.4L569.1 91.4L570.9 91.4L572.6 91.4L574.3 91.3L576 91.3L577.7 91.3L579.4 91.3L581.1 91.3L582.9 91.2L584.6 91.2L586.3 91.2L588 91.2L589.7 91.1L591.4 91.1L593.1 91.1L594.9 91.1L596.6 91.1L598.3 91L600 91L601.7 91L603.4 91L605.1 91L606.9 90.9L608.6 90.9L610.3 90.9L612 90.9L613.7 90.9L615.4 90.9L617.1 90.8L618.9 90.8L620.6 90.8L622.3 90.8L624 90.8L625.7 90.7L627.4 90.7L629.1 90.7L630.9 90.7L632.6 90.7L634.3 90.7L636 90.6L637.7 90.6L639.4 90.6L641.1 90.6L642.9 90.6L644.6 90.6L646.3 90.5L648 90.5L649.7 90.5L651.4 90.5L653.1 90.5L654.9 90.5L656.6 90.5L658.3 90.4L660 90.4"/>
<text x="660" y="112.8" class="t2" text-anchor="end">2/0.2 = 10</text>
<text x="402.9" y="86.8">η = 0.2</text>
<path class="axis dash" d="M60 139.9H660"/>
<path class="s2" d="M60 127.2L61.7 128.6L63.4 128L65.1 129.7L66.9 142.9L68.6 156.8L70.3 150.9L72 145.5L73.7 139.6L75.4 133.2L77.1 126.7L78.9 120.4L80.6 114.8L82.3 114.7L84 134.3L85.7 156.6L87.4 154.1L89.1 151.2L90.9 147.9L92.6 144.4L94.3 140.8L96 137.2L97.7 133.9L99.4 131L101.1 128.4L102.9 126.1L104.6 124.1L106.3 122.3L108 120.7L109.7 119.3L111.4 118.2L113.1 118.4L114.9 129.5L116.6 146.9L118.3 143.8L120 141.2L121.7 138.9L123.4 137.1L125.1 135.6L126.9 134.5L128.6 133.6L130.3 133L132 133.1L133.7 134.9L135.4 140.3L137.1 144.8L138.9 144.2L140.6 142.8L142.3 141.9L144 141.2L145.7 140.6L147.4 140.1L149.1 139.6L150.9 139.2L152.6 138.8L154.3 138.5L156 138.2L157.7 137.9L159.4 137.6L161.1 137.4L162.9 137.1L164.6 136.9L166.3 136.7L168 136.5L169.7 136.4L171.4 136.3L173.1 136.3L174.9 136.5L176.6 136.8L178.3 137.1L180 137.4L181.7 137.5L183.4 137.7L185.1 137.7L186.9 137.8L188.6 138L190.3 138.3L192 138.8L193.7 139.4L195.4 140.2L197.1 141L198.9 141.8L200.6 142.3L202.3 142.5L204 142.5L205.7 142.4L207.4 142.1L209.1 141.8L210.9 141.5L212.6 141.2L214.3 140.9L216 140.6L217.7 140.4L219.4 140.2L221.1 140L222.9 139.9L224.6 139.7L226.3 139.6L228 139.5L229.7 139.4L231.4 139.4L233.1 139.3L234.9 139.2L236.6 139.2L238.3 139.1L240 139.1L241.7 139L243.4 139L245.1 139L246.9 139L248.6 138.9L250.3 138.9L252 138.9L253.7 138.9L255.4 138.8L257.1 138.8L258.9 138.8L260.6 138.8L262.3 138.8L264 138.8L265.7 138.8L267.4 138.8L269.1 138.9L270.9 138.9L272.6 138.9L274.3 138.9L276 139L277.7 139L279.4 139.1L281.1 139.2L282.9 139.3L284.6 139.4L286.3 139.5L288 139.6L289.7 139.8L291.4 139.9L293.1 140L294.9 140.1L296.6 140.1L298.3 140.2L300 140.2L301.7 140.2L303.4 140.2L305.1 140.2L306.9 140.2L308.6 140.2L310.3 140.2L312 140.2L313.7 140.1L315.4 140.1L317.1 140.1L318.9 140.1L320.6 140.1L322.3 140.1L324 140L325.7 140L327.4 140L329.1 140L330.9 140L332.6 140L334.3 140L336 139.9L337.7 139.9L339.4 139.9L341.1 139.9L342.9 139.9L344.6 139.9L346.3 139.9L348 139.9L349.7 139.9L351.4 139.9L353.1 139.8L354.9 139.8L356.6 139.8L358.3 139.8L360 139.8L361.7 139.8L363.4 139.8L365.1 139.8L366.9 139.8L368.6 139.8L370.3 139.8L372 139.8L373.7 139.8L375.4 139.8L377.1 139.8L378.9 139.8L380.6 139.9L382.3 139.9L384 139.9L385.7 139.9L387.4 139.9L389.1 139.9L390.9 139.9L392.6 139.9L394.3 139.9L396 140L397.7 140L399.4 140L401.1 140L402.9 140L404.6 140L406.3 140L408 140L409.7 140L411.4 140.1L413.1 140.1L414.9 140.1L416.6 140.1L418.3 140.1L420 140.1L421.7 140.1L423.4 140.1L425.1 140.1L426.9 140.1L428.6 140.1L430.3 140.1L432 140L433.7 140L435.4 140L437.1 140L438.9 140L440.6 140L442.3 140L444 139.9L445.7 139.9L447.4 139.9L449.1 139.9L450.9 139.9L452.6 139.9L454.3 139.9L456 139.8L457.7 139.8L459.4 139.8L461.1 139.8L462.9 139.8L464.6 139.8L466.3 139.8L468 139.8L469.7 139.8L471.4 139.7L473.1 139.7L474.9 139.7L476.6 139.7L478.3 139.7L480 139.7L481.7 139.7L483.4 139.7L485.1 139.7L486.9 139.7L488.6 139.7L490.3 139.7L492 139.7L493.7 139.7L495.4 139.7L497.1 139.7L498.9 139.7L500.6 139.6L502.3 139.6L504 139.6L505.7 139.6L507.4 139.6L509.1 139.6L510.9 139.6L512.6 139.6L514.3 139.6L516 139.6L517.7 139.6L519.4 139.6L521.1 139.6L522.9 139.6L524.6 139.6L526.3 139.6L528 139.6L529.7 139.6L531.4 139.6L533.1 139.6L534.9 139.6L536.6 139.6L538.3 139.6L540 139.6L541.7 139.6L543.4 139.6L545.1 139.6L546.9 139.6L548.6 139.6L550.3 139.6L552 139.6L553.7 139.6L555.4 139.6L557.1 139.5L558.9 139.5L560.6 139.5L562.3 139.5L564 139.5L565.7 139.5L567.4 139.5L569.1 139.5L570.9 139.5L572.6 139.5L574.3 139.5L576 139.5L577.7 139.5L579.4 139.5L581.1 139.5L582.9 139.5L584.6 139.5L586.3 139.5L588 139.5L589.7 139.5L591.4 139.5L593.1 139.5L594.9 139.5L596.6 139.5L598.3 139.5L600 139.5L601.7 139.5L603.4 139.5L605.1 139.5L606.9 139.5L608.6 139.5L610.3 139.5L612 139.5L613.7 139.5L615.4 139.5L617.1 139.5L618.9 139.5L620.6 139.5L622.3 139.5L624 139.5L625.7 139.5L627.4 139.5L629.1 139.5L630.9 139.5L632.6 139.5L634.3 139.5L636 139.5L637.7 139.5L639.4 139.5L641.1 139.5L642.9 139.5L644.6 139.5L646.3 139.5L648 139.5L649.7 139.5L651.4 139.5L653.1 139.5L654.9 139.5L656.6 139.5L658.3 139.5L660 139.5"/>
<text x="660" y="156.9" class="t2" text-anchor="end">2/0.4 = 5</text>
<text x="402.9" y="130.9">η = 0.4</text>
<path class="grid" d="M60 340L660 340"/>
<text x="53" y="344" class="t2" text-anchor="end">10⁻⁴</text>
<path class="grid" d="M60 292L660 292"/>
<text x="53" y="296" class="t2" text-anchor="end">10⁻²</text>
<path class="grid" d="M60 244L660 244"/>
<text x="53" y="248" class="t2" text-anchor="end">1</text>
<text x="60" y="357" class="t2" text-anchor="middle">0</text>
<text x="145.7" y="357" class="t2" text-anchor="middle">100</text>
<text x="231.4" y="357" class="t2" text-anchor="middle">200</text>
<text x="317.1" y="357" class="t2" text-anchor="middle">300</text>
<text x="402.9" y="357" class="t2" text-anchor="middle">400</text>
<text x="488.6" y="357" class="t2" text-anchor="middle">500</text>
<text x="574.3" y="357" class="t2" text-anchor="middle">600</text>
<text x="660" y="357" class="t2" text-anchor="middle">700</text>
<path class="axis" d="M60 220V340H660"/>
<text x="360" y="377" class="t2" text-anchor="middle">gradient-descent step</text>
<text x="30" y="209" class="t2">training loss</text>
<path class="s1" d="M60 251.4L61.7 252.3L63.4 253L65.1 253.5L66.9 254.2L68.6 254.8L70.3 255.5L72 256.2L73.7 257L75.4 257.9L77.1 258.8L78.9 259.8L80.6 260.8L82.3 261.9L84 262.9L85.7 264L87.4 265.1L89.1 266.2L90.9 267.2L92.6 268.3L94.3 269.3L96 270.3L97.7 271.3L99.4 272.2L101.1 273.2L102.9 274.1L104.6 275L106.3 275.9L108 276.8L109.7 277.6L111.4 278.5L113.1 279.3L114.9 280.1L116.6 280.8L118.3 281.5L120 281.8L121.7 274.8L123.4 249.1L125.1 237.9L126.9 267.5L128.6 270.5L130.3 272.7L132 274.7L133.7 276.5L135.4 278.2L137.1 279.7L138.9 281L140.6 282.2L142.3 283.2L144 284.2L145.7 285L147.4 285.8L149.1 286.6L150.9 287.2L152.6 287.9L154.3 288.5L156 289.1L157.7 289.6L159.4 290.1L161.1 290.6L162.9 291.1L164.6 291.6L166.3 292L168 292.4L169.7 292.8L171.4 293.2L173.1 293.6L174.9 294L176.6 294.4L178.3 294.7L180 295.1L181.7 295.4L183.4 295.7L185.1 296L186.9 296.4L188.6 296.7L190.3 297L192 297.2L193.7 297.5L195.4 297.8L197.1 298.1L198.9 298.3L200.6 298.6L202.3 298.8L204 299.1L205.7 299.3L207.4 299.6L209.1 299.8L210.9 300.1L212.6 300.3L214.3 300.5L216 300.7L217.7 301L219.4 301.2L221.1 301.4L222.9 301.6L224.6 301.8L226.3 302L228 302.2L229.7 302.4L231.4 302.6L233.1 302.8L234.9 303L236.6 303.2L238.3 303.4L240 303.6L241.7 303.8L243.4 304L245.1 304.2L246.9 304.4L248.6 304.6L250.3 304.8L252 304.9L253.7 305.1L255.4 305.3L257.1 305.5L258.9 305.7L260.6 305.9L262.3 306L264 306.2L265.7 306.4L267.4 306.6L269.1 306.7L270.9 306.9L272.6 307.1L274.3 307.3L276 307.4L277.7 307.6L279.4 307.8L281.1 308L282.9 308.1L284.6 308.3L286.3 308.5L288 308.6L289.7 308.8L291.4 309L293.1 309.2L294.9 309.3L296.6 309.5L298.3 309.7L300 309.8L301.7 310L303.4 310.2L305.1 310.3L306.9 310.5L308.6 310.7L310.3 310.8L312 311L313.7 311.2L315.4 311.3L317.1 311.5L318.9 311.6L320.6 311.8L322.3 312L324 312.1L325.7 312.3L327.4 312.5L329.1 312.6L330.9 312.8L332.6 313L334.3 313.1L336 313.3L337.7 313.4L339.4 313.6L341.1 313.8L342.9 313.9L344.6 314.1L346.3 314.2L348 314.4L349.7 314.6L351.4 314.7L353.1 314.9L354.9 315.1L356.6 315.2L358.3 315.4L360 315.5L361.7 315.7L363.4 315.9L365.1 316L366.9 316.2L368.6 316.3L370.3 316.5L372 316.6L373.7 316.8L375.4 317L377.1 317.1L378.9 317.3L380.6 317.4L382.3 317.6L384 317.8L385.7 317.9L387.4 318.1L389.1 318.2L390.9 318.4L392.6 318.5L394.3 318.7L396 318.9L397.7 319L399.4 319.2L401.1 319.3L402.9 319.5L404.6 319.6L406.3 319.8L408 320L409.7 320.1L411.4 320.3L413.1 320.4L414.9 320.6L416.6 320.7L418.3 320.9L420 321L421.7 321.2L423.4 321.4L425.1 321.5L426.9 321.7L428.6 321.8L430.3 322L432 322.1L433.7 322.3L435.4 322.4L437.1 322.6L438.9 322.7L440.6 322.9L442.3 323L444 323.2L445.7 323.3L447.4 323.5L449.1 323.6L450.9 323.8L452.6 324L454.3 324.1L456 324.3L457.7 324.4L459.4 324.6L461.1 324.7L462.9 324.9L464.6 325L466.3 325.2L468 325.3L469.7 325.5L471.4 325.6L473.1 325.8L474.9 325.9L476.6 326.1L478.3 326.2L480 326.4L481.7 326.5L483.4 326.7L485.1 326.8L486.9 327L488.6 327.1L490.3 327.2L492 327.4L493.7 327.5L495.4 327.7L497.1 327.8L498.9 328L500.6 328.1L502.3 328.3L504 328.4L505.7 328.6L507.4 328.7L509.1 328.9L510.9 329L512.6 329.1L514.3 329.3L516 329.4L517.7 329.6L519.4 329.7L521.1 329.9L522.9 330L524.6 330.2L526.3 330.3L528 330.4L529.7 330.6L531.4 330.7L533.1 330.9L534.9 331L536.6 331.2L538.3 331.3L540 331.4L541.7 331.6L543.4 331.7L545.1 331.9L546.9 332L548.6 332.1L550.3 332.3L552 332.4L553.7 332.6L555.4 332.7L557.1 332.8L558.9 333L560.6 333.1L562.3 333.3L564 333.4L565.7 333.5L567.4 333.7L569.1 333.8L570.9 334L572.6 334.1L574.3 334.2L576 334.4L577.7 334.5L579.4 334.6L581.1 334.8L582.9 334.9L584.6 335.1L586.3 335.2L588 335.3L589.7 335.5L591.4 335.6L593.1 335.7L594.9 335.9L596.6 336L598.3 336.1L600 336.3L601.7 336.4L603.4 336.5L605.1 336.7L606.9 336.8L608.6 336.9L610.3 337.1L612 337.2L613.7 337.3L615.4 337.5L617.1 337.6L618.9 337.7L620.6 337.8L622.3 338L624 338.1L625.7 338.2L627.4 338.4L629.1 338.5L630.9 338.6L632.6 338.8L634.3 338.9L636 339L637.7 339.1L639.4 339.3L641.1 339.4L642.9 339.5L644.6 339.6L646.3 339.8L648 339.9L649.7 340L651.4 340L653.1 340L654.9 340L656.6 340L658.3 340L660 340"/>
<path class="s2" d="M60 251.4L61.7 252.8L63.4 253.1L65.1 250L66.9 246.9L68.6 255.5L70.3 257.2L72 258.6L73.7 260.2L75.4 261.9L77.1 263.7L78.9 265.4L80.6 266.3L82.3 254.9L84 240L85.7 259.3L87.4 262L89.1 264.5L90.9 266.9L92.6 269.1L94.3 271.2L96 273.2L97.7 275L99.4 276.7L101.1 278.3L102.9 279.8L104.6 281.2L106.3 282.5L108 283.7L109.7 284.5L111.4 280.1L113.1 260L114.9 245.2L116.6 267.8L118.3 274.3L120 278L121.7 281L123.4 283.3L125.1 284.9L126.9 285.2L128.6 283.4L130.3 278.2L132 270.2L133.7 263.4L135.4 263.3L137.1 272.1L138.9 282L140.6 287.6L142.3 290.5L144 292.3L145.7 293.6L147.4 294.6L149.1 295.5L150.9 296.2L152.6 296.8L154.3 297.3L156 297.7L157.7 297.9L159.4 297.7L161.1 297.3L162.9 296.3L164.6 294.7L166.3 292.4L168 289.6L169.7 286.5L171.4 283.4L173.1 280.8L174.9 279.2L176.6 278.9L178.3 279.9L180 281.8L181.7 284.2L183.4 286.5L185.1 288.4L186.9 289.4L188.6 289.4L190.3 288.3L192 286.2L193.7 283.8L195.4 281.6L197.1 280.3L198.9 280.5L200.6 282.2L202.3 284.9L204 288.1L205.7 291.3L207.4 294.2L209.1 296.7L210.9 298.7L212.6 300.3L214.3 301.6L216 302.7L217.7 303.5L219.4 304.2L221.1 304.7L222.9 305.1L224.6 305.4L226.3 305.6L228 305.6L229.7 305.6L231.4 305.5L233.1 305.3L234.9 305L236.6 304.6L238.3 304.2L240 303.6L241.7 303L243.4 302.3L245.1 301.5L246.9 300.7L248.6 300L250.3 299.2L252 298.6L253.7 298L255.4 297.5L257.1 297.1L258.9 296.8L260.6 296.7L262.3 296.6L264 296.6L265.7 296.7L267.4 296.8L269.1 296.9L270.9 296.9L272.6 296.8L274.3 296.6L276 296.2L277.7 295.7L279.4 295.1L281.1 294.3L282.9 293.6L284.6 292.8L286.3 292.2L288 291.6L289.7 291.2L291.4 291L293.1 291L294.9 291.2L296.6 291.6L298.3 292.1L300 292.8L301.7 293.6L303.4 294.4L305.1 295.3L306.9 296.2L308.6 297.1L310.3 298L312 298.8L313.7 299.7L315.4 300.5L317.1 301.2L318.9 302L320.6 302.7L322.3 303.3L324 303.9L325.7 304.5L327.4 305L329.1 305.5L330.9 306L332.6 306.4L334.3 306.7L336 307.1L337.7 307.4L339.4 307.7L341.1 307.9L342.9 308.1L344.6 308.3L346.3 308.5L348 308.6L349.7 308.7L351.4 308.8L353.1 308.9L354.9 308.9L356.6 308.9L358.3 308.9L360 308.8L361.7 308.8L363.4 308.7L365.1 308.6L366.9 308.5L368.6 308.4L370.3 308.2L372 308.1L373.7 307.9L375.4 307.7L377.1 307.5L378.9 307.4L380.6 307.2L382.3 307L384 306.8L385.7 306.6L387.4 306.4L389.1 306.2L390.9 306L392.6 305.9L394.3 305.7L396 305.6L397.7 305.5L399.4 305.4L401.1 305.3L402.9 305.2L404.6 305.2L406.3 305.2L408 305.2L409.7 305.2L411.4 305.3L413.1 305.3L414.9 305.4L416.6 305.5L418.3 305.7L420 305.8L421.7 306L423.4 306.2L425.1 306.4L426.9 306.6L428.6 306.9L430.3 307.1L432 307.4L433.7 307.6L435.4 307.9L437.1 308.2L438.9 308.5L440.6 308.8L442.3 309L444 309.3L445.7 309.6L447.4 309.9L449.1 310.2L450.9 310.5L452.6 310.7L454.3 311L456 311.2L457.7 311.5L459.4 311.7L461.1 312L462.9 312.2L464.6 312.4L466.3 312.6L468 312.8L469.7 313L471.4 313.2L473.1 313.4L474.9 313.6L476.6 313.7L478.3 313.9L480 314L481.7 314.2L483.4 314.3L485.1 314.4L486.9 314.5L488.6 314.6L490.3 314.7L492 314.8L493.7 314.9L495.4 314.9L497.1 315L498.9 315.1L500.6 315.1L502.3 315.2L504 315.2L505.7 315.3L507.4 315.3L509.1 315.4L510.9 315.4L512.6 315.4L514.3 315.5L516 315.5L517.7 315.5L519.4 315.6L521.1 315.6L522.9 315.6L524.6 315.7L526.3 315.7L528 315.7L529.7 315.8L531.4 315.8L533.1 315.8L534.9 315.9L536.6 315.9L538.3 315.9L540 316L541.7 316L543.4 316.1L545.1 316.2L546.9 316.2L548.6 316.3L550.3 316.3L552 316.4L553.7 316.5L555.4 316.5L557.1 316.6L558.9 316.7L560.6 316.8L562.3 316.8L564 316.9L565.7 317L567.4 317.1L569.1 317.2L570.9 317.2L572.6 317.3L574.3 317.4L576 317.5L577.7 317.5L579.4 317.6L581.1 317.7L582.9 317.7L584.6 317.8L586.3 317.9L588 317.9L589.7 317.9L591.4 318L593.1 318L594.9 318L596.6 318L598.3 318L600 318L601.7 318L603.4 317.9L605.1 317.9L606.9 317.8L608.6 317.7L610.3 317.7L612 317.5L613.7 317.4L615.4 317.3L617.1 317.1L618.9 317L620.6 316.8L622.3 316.6L624 316.4L625.7 316.2L627.4 316L629.1 315.7L630.9 315.5L632.6 315.2L634.3 315L636 314.7L637.7 314.4L639.4 314.2L641.1 313.9L642.9 313.6L644.6 313.4L646.3 313.1L648 312.8L649.7 312.6L651.4 312.3L653.1 312L654.9 311.8L656.6 311.6L658.3 311.3L660 311.1"/>
</svg>
<figcaption>Full-batch gradient descent on a small tanh network (40 points, two hidden layers of 32). Dashed lines mark 2/η, above which a quadratic would diverge. With η = 0.4 the sharpness starts above its limit, is thrown about, and settles at 5; the loss jumps but keeps falling. With η = 0.2 it overshoots to 16, one bounce throws it back, and it creeps up to 10: the same network from the same start, twice as sharp.</figcaption>
</figure>

Sharpness rises while it can (*progressive sharpening*), and once it reaches $2/\eta$ it hovers there. If it goes over, the iterate starts to bounce across the valley, and the bouncing pushes it toward flatter ground. The loss is not monotone, but it falls in the long run. So a larger learning rate does more than go faster. It selects a flatter solution.

### Optimizers in practice

**AdamW** is still the default for Transformers. Its main rival is **Muon** (2024), which treats each weight matrix as a matrix and not as a bag of numbers: it orthogonalizes the update, so that all directions move at the same rate. [Kimi K2](https://arxiv.org/abs/2507.20534) and GLM-5 were pretrained with variants of it. [ML Foundations](ml-foundations.html#optimization) covers optimizers and schedules.

## Double Descent, Benign Overfitting, and Grokking

### Double descent

The classical picture is a U: as a model gets larger, test error falls while it underfits and rises once it overfits. **Belkin et al. (2019)** showed what happens if you keep going.

<figure class="fig">
<svg viewBox="0 0 720 360" role="img" aria-label="Measured double descent of random-feature regression, with and without ridge">
<path class="grid" d="M60 263.9L660 263.9"/>
<text x="53" y="267.9" class="t2" text-anchor="end">0.1</text>
<path class="grid" d="M60 187.3L660 187.3"/>
<text x="53" y="191.3" class="t2" text-anchor="end">1</text>
<path class="grid" d="M60 110.6L660 110.6"/>
<text x="53" y="114.6" class="t2" text-anchor="end">10</text>
<path class="grid" d="M60 34L660 34"/>
<text x="53" y="38" class="t2" text-anchor="end">100</text>
<text x="60" y="321" class="t2" text-anchor="middle">5</text>
<text x="128.3" y="321" class="t2" text-anchor="middle">10</text>
<text x="196.7" y="321" class="t2" text-anchor="middle">20</text>
<text x="287" y="321" class="t2" text-anchor="middle">50</text>
<text x="355.3" y="321" class="t2" text-anchor="middle">100</text>
<text x="423.6" y="321" class="t2" text-anchor="middle">200</text>
<text x="514" y="321" class="t2" text-anchor="middle">500</text>
<text x="582.3" y="321" class="t2" text-anchor="middle">1,000</text>
<text x="650.6" y="321" class="t2" text-anchor="middle">2,000</text>
<path class="axis" d="M60 34V304H660"/>
<text x="360" y="341" class="t2" text-anchor="middle">number of random features p (training points n = 100)</text>
<text x="30" y="23" class="t2">mean squared error</text>
<path class="edge dash" d="M355.3 34V304"/>
<path class="s4" d="M60 187.2L128.3 192L196.7 207.3L236.6 218.5L265 228.7L287 239.6L304.9 252.8L320.1 263.9L333.3 277.9L340.4 286.6L347.1 304"/>
<path class="s3" d="M60 182.5L128.3 185.8L196.7 194.3L236.6 199.2L265 203.5L287 207.3L304.9 209.7L320.1 210.7L333.3 211.8L340.4 213.9L347.1 212.9L351.3 213.8L355.3 213.8L359.2 213.4L364.7 214.9L371.6 214.9L381.2 215.5L395.3 217.1L413.2 218.3L433 219L463.6 220.4L496.8 220.7L531.9 221.6L571.9 221.7L615.4 222.8L660 222.6"/>
<path class="s1" d="M60 182.2L128.3 184.7L196.7 192L236.6 194.1L265 193.3L287 195.5L304.9 188.7L320.1 177.1L333.3 168.9L340.4 158.3L347.1 137.4L351.3 118.5L355.3 37.3L359.2 124.5L364.7 142.5L371.6 157.6L381.2 170.4L395.3 182.9L413.2 191.5L433 195.8L463.6 203.1L496.8 205.7L531.9 209.1L571.9 210.6L615.4 213L660 213.3"/>
<text x="365.3" y="51">interpolation threshold</text>
<text x="365.3" y="69" class="t2">p = n</text>
<text x="433.6" y="176.1">test, no regularization</text>
<text x="571.9" y="241.7" text-anchor="middle">test, ridge</text>
<text x="201.5" y="230.2" text-anchor="end">training error</text>
</svg>
<figcaption>Measured, not schematic: least squares on random ReLU features, 100 noisy training points in 20 dimensions, median of 30 runs, log axes. Without regularization test error bottoms out at about 0.8, climbs to 90 where the model can just fit every point, then falls to 0.46, below its first minimum. Label noise alone accounts for 0.25. With a tuned ridge penalty the peak does not appear at all.</figcaption>
</figure>

**Why the peak?** With exactly as many parameters as data points, one setting of the parameters passes through every noisy point, and it has to contort itself to do so. In the experiment above, the weight vector at $p = 100$ is about 17 times as long as at $p = 2{,}200$. With more parameters there are infinitely many exact fits, and the method picks the *shortest* one, which gets smoother as the choice widens. Gradient descent started from zero makes the same choice, without being told to.

**Nakkiran et al. (2019)** found the same shape in deep networks along other axes: with training time, and even with data. Near the threshold, *adding* training examples can make test error worse, because it moves the peak onto you. The remedy is the green curve. Any tuned regularization removes most of the effect.

### Benign overfitting

Past the peak the model still fits every noisy label exactly, yet predicts well. **Bartlett et al. (2020)** worked out when this happens in linear regression: the data must have a great many weak directions besides the few strong ones. The noise is soaked up by the weak directions, spread so thin that it hardly affects any prediction. Fitting the noise exactly is not harmful in itself. What matters is where the fit puts it.

### Grokking

**Power et al. (2022)** trained small Transformers on arithmetic tables such as addition modulo 97. Training accuracy reached 100% early, while test accuracy stayed near chance. Thousands of steps later, with nothing left to gain on the training set, test accuracy rose sharply to near 100%. They called it **grokking**.

Nanda et al. (2023) took one such network apart. It had first memorized the table. Under the steady pressure of weight decay it then built a general method, adding numbers as rotations on a circle, and finally discarded the memorized part. The test curve jumps at the end, but the internal progress was gradual. It is a clean demonstration that training loss alone does not say which solution a network holds.

## Generalization

A standard image classifier can reach zero training error on *randomly labelled* images (**Zhang et al., 2017**). The same network, trained the same way on true labels, generalizes. So the explanation cannot lie in the architecture alone. It has to involve the data and the training procedure.

### Why classical bounds fail

Uniform-convergence bounds have the form

$$\text{test error} \;\le\; \text{train error} + O\!\left(\sqrt{\frac{\text{capacity}}{n}}\right).$$

They hold for every function the model could represent, including the ones that memorize noise. With capacity counted in parameters and far more parameters than examples, the bound exceeds 1 and says nothing.

### Implicit regularization

Among all the solutions that fit, gradient descent has favourites. On separable data with logistic loss it drifts toward the **maximum-margin** separator, the one a support vector machine would choose (**Soudry et al., 2018**). On underdetermined least squares, starting from zero, it finds the **minimum-norm** solution. For deep homogeneous networks it converges in direction to a stationary point of a margin-maximization problem (Lyu & Li, 2020). Large learning rates and minibatch noise add a preference for flat regions. Weight decay, dropout and data augmentation act on top of these.

### Norm-based and PAC-Bayes bounds

Better bounds measure the solution found, not the space it was found in. Margin bounds (Bartlett et al., 2017; Neyshabur et al., 2018) use the size of the weights relative to the classification margin.

**PAC-Bayes** bounds use a distribution $Q$ over weights and a prior $P$ fixed before seeing the data. With probability at least $1 - \delta$ over $n$ samples:

$$\mathbb{E}_{Q}\!\left[\text{test error}\right] \;\le\; \mathbb{E}_{Q}\!\left[\text{train error}\right] + \sqrt{\frac{\mathrm{KL}(Q \,\Vert\, P) + \ln\frac{n}{\delta}}{2(n-1)}}.$$

This makes the case for flatness precise. At a flat minimum, $Q$ can be spread widely without hurting the training error, and a spread-out $Q$ is closer to the prior: it takes fewer bits to say where you are. **Dziugaite & Roy (2017)** optimized such a bound to get the first non-vacuous guarantee for a deep network, on a two-class version of MNIST, and compression-based versions now reach language models ([Lotfi et al., 2024](https://arxiv.org/abs/2312.17173)). All remain loose, and none predicts reliably which of two architectures will do better.

[AI Mathematics](../../advanced/ai-mathematics/) has the formal statements.

## Scaling Laws

Theory does not yet say how good a model of a given size will be. Measurement does. The pretraining loss of language models follows a smooth power law in parameters $N$ and training tokens $D$ over many orders of magnitude (Kaplan et al., 2020; Hoffmann et al., 2022):

$$L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}, \qquad \alpha,\ \beta \approx \tfrac{1}{3}.$$

Small exponents mean steady but slow returns: with $\alpha = \tfrac13$, halving the size-limited part of the loss takes eight times the parameters. Why the exponents take these values is an open question. The practical use of the law, including the 20-tokens-per-parameter rule and why deployed models ignore it, is in [Pretraining & Scaling](../../llm/pretraining-and-scaling.html#scaling-laws).

## What Is Settled and What Is Not

| Question | Main results | Status |
|----------|--------------|--------|
| Can networks represent the target? | Universal approximation, Barron rates, depth separation | Largely settled |
| Can gradients be computed cheaply? | Reverse-mode differentiation | Settled |
| Can very deep networks be trained? | Initialization, residuals, normalization, muP | Solved in practice, partly in theory |
| Why does gradient descent succeed? | Saddles, NTK convergence proofs, edge of stability | Proved in limits |
| Why do huge networks generalize? | Implicit bias, benign overfitting, PAC-Bayes | Open for realistic networks |
| How good will a larger model be? | Scaling laws | Empirical; no derivation |

## See also

- [Deep Learning Architectures](deep-learning-architectures.html): the models this theory is about
- [ML Foundations](ml-foundations.html): bias and variance, kernels, optimizers
- [Loss Functions](loss-functions.html): what is being minimized
- [AI Mathematics](../../advanced/ai-mathematics/): formal statements and proofs
