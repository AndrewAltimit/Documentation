---
layout: docs
title: "Information & Coding Theory"
permalink: /docs/advanced/information-coding-theory/
description: "How far data can be compressed, how fast it can cross a noisy channel, and the codes that reach those limits."
---

Flip one bit in every nine at random and a message can still be recovered, with failures as rare as you like, provided you send about twice as many bits and arrange them well. Before 1948 engineers assumed that driving errors to zero meant driving the data rate to zero. Claude Shannon showed that the errors can vanish at a fixed, computable rate, and that trying to go faster fails.

**Information theory** answers two questions: *how far can a source be compressed?* and *how fast can data cross a noisy channel reliably?* Both answers come from one quantity, entropy. **Coding theory** builds explicit codes that approach the limits with efficient encoders and decoders. The two problems also **separate**: compress to the entropy first, then protect against noise at any rate below capacity, and nothing is lost by designing the two stages independently. The page assumes [probability](../../math/probability-and-statistics.html) and some [linear algebra](../../math/linear-algebra.html).

## Overview

A point-to-point communication system has the structure below. Each block corresponds to one of the theorems on this page.

```mermaid
flowchart LR
    S["Source<br/>X"] --> SE["Source encoder<br/>(compression)"]
    SE -- "~H(X) bits/symbol" --> CE["Channel encoder<br/>(add redundancy)"]
    CE -- "rate R < C" --> CH["Noisy channel<br/>p(y|x)"]
    CH --> CD["Channel decoder"]
    CD --> SD["Source decoder"]
    SD --> D["Destination<br/>X-hat"]
```

| Block | Governing limit | Result | Practical realizations |
|---|---|---|---|
| Source encoder (lossless) | Entropy $H(X)$ | Source coding theorem | Huffman, arithmetic coding, ANS, Lempel–Ziv |
| Source encoder (lossy) | Rate–distortion function $R(D)$ | Rate–distortion theorem | Transform codecs, vector quantization, neural codecs |
| Channel encoder/decoder | Capacity $C = \max I(X;Y)$ | Noisy-channel coding theorem | LDPC, polar, turbo, Reed–Solomon |
| Whole chain | $H(X) < C$ (or $R(D) < C$) | Source–channel separation | Almost every digital system |

## Entropy and Information Measures

### Shannon entropy

You are told the result of an event. How much did you learn? Nothing if it was certain, one bit if it was a fair coin, and more the less likely it was. The **surprise** of an outcome of probability $p$ is $\log(1/p)$, the only choice for which the surprises of independent events add. Entropy is the expected surprise, equivalently the average number of bits needed to describe the outcome.

> **Definition (Entropy).** For a discrete random variable $X$ with probability mass function $p(x)$ on alphabet $\mathcal{X}$,
>
> $$H(X) = -\sum_{x \in \mathcal{X}} p(x) \log_2 p(x) = \mathbb{E}\!\left[\log_2 \frac{1}{p(X)}\right].$$
>
> The unit is the **bit** with $\log_2$ and the **nat** with $\ln$; by convention $0 \log 0 = 0$.
{: .key }

Entropy is not an arbitrary choice. Shannon's uniqueness theorem (refined by Khinchin and Faddeev) shows that any measure $H(p_1,\dots,p_n)$ that is continuous, increasing in $n$ for uniform distributions, and satisfies the **grouping rule** (splitting an outcome into sub-outcomes adds the weighted entropy of the split) must equal $-K\sum_i p_i \log p_i$ for some $K>0$. The only freedom is the base of the logarithm.

For a Bernoulli($p$) variable the entropy is the **binary entropy function** $H_b(p) = -p\log_2 p - (1-p)\log_2(1-p)$. It is zero at $p \in \{0,1\}$, peaks at 1 bit when $p = \tfrac12$, and is concave and symmetric. A coin with $p = 0.11$ has $H_b(0.11) \approx 0.50$ bits, so a long run of its flips can in principle be stored in about half the naive length. The same curve reappears below as the capacity of the binary symmetric channel.

<figure class="fig">
<svg viewBox="0 0 680 340" role="img" aria-label="Binary entropy and binary symmetric channel capacity against probability p, crossing at p about 0.11 where both equal one half">
<path class="grid" d="M70 290L520 290"/>
<text class="t2" x="62" y="294" text-anchor="end">0</text>
<path class="grid" d="M70 165L520 165"/>
<text class="t2" x="62" y="169" text-anchor="end">0.5</text>
<path class="grid" d="M70 40L520 40"/>
<text class="t2" x="62" y="44" text-anchor="end">1</text>
<path class="grid" d="M70 40L70 290"/>
<text class="t2" x="70" y="308" text-anchor="middle">0</text>
<path class="grid" d="M182.5 40L182.5 290"/>
<text class="t2" x="182.5" y="308" text-anchor="middle">0.25</text>
<path class="grid" d="M295 40L295 290"/>
<text class="t2" x="295" y="308" text-anchor="middle">0.5</text>
<path class="grid" d="M407.5 40L407.5 290"/>
<text class="t2" x="407.5" y="308" text-anchor="middle">0.75</text>
<path class="grid" d="M520 40L520 290"/>
<text class="t2" x="520" y="308" text-anchor="middle">1</text>
<path class="axis" d="M70 290L520 290"/>
<path class="axis" d="M70 290L70 40"/>
<text class="t2" x="295" y="328" text-anchor="middle">probability p</text>
<text class="t2" x="30" y="28">bits</text>
<path class="s1" d="M70.0 290.0L72.2 278.6L74.5 269.8L76.8 261.9L79.0 254.6L81.2 247.8L83.5 241.4L85.8 235.3L88.0 229.4L90.2 223.8L92.5 218.4L94.8 213.2L97.0 208.1L99.2 203.3L101.5 198.5L103.8 193.9L106.0 189.5L108.2 185.1L110.5 180.9L112.8 176.8L115.0 172.8L117.2 168.8L119.5 165.0L121.8 161.3L124.0 157.7L126.2 154.1L128.5 150.6L130.8 147.3L133.0 143.9L135.2 140.7L137.5 137.5L139.8 134.4L142.0 131.4L144.2 128.5L146.5 125.6L148.8 122.7L151.0 120.0L153.2 117.3L155.5 114.6L157.8 112.0L160.0 109.5L162.2 107.0L164.5 104.6L166.8 102.3L169.0 100.0L171.2 97.7L173.5 95.5L175.8 93.3L178.0 91.2L180.2 89.2L182.5 87.2L184.8 85.2L187.0 83.3L189.2 81.5L191.5 79.6L193.8 77.9L196.0 76.1L198.2 74.5L200.5 72.8L202.8 71.2L205.0 69.7L207.2 68.2L209.5 66.7L211.8 65.3L214.0 63.9L216.2 62.6L218.5 61.3L220.8 60.0L223.0 58.8L225.2 57.6L227.5 56.5L229.8 55.4L232.0 54.3L234.2 53.3L236.5 52.3L238.8 51.4L241.0 50.5L243.2 49.6L245.5 48.8L247.8 48.0L250.0 47.3L252.2 46.5L254.5 45.9L256.8 45.2L259.0 44.6L261.2 44.1L263.5 43.5L265.8 43.1L268.0 42.6L270.2 42.2L272.5 41.8L274.8 41.5L277.0 41.2L279.2 40.9L281.5 40.6L283.8 40.5L286.0 40.3L288.2 40.2L290.5 40.1L292.8 40.0L295.0 40.0L297.2 40.0L299.5 40.1L301.8 40.2L304.0 40.3L306.2 40.5L308.5 40.6L310.8 40.9L313.0 41.2L315.2 41.5L317.5 41.8L319.8 42.2L322.0 42.6L324.2 43.1L326.5 43.5L328.8 44.1L331.0 44.6L333.2 45.2L335.5 45.9L337.8 46.5L340.0 47.3L342.2 48.0L344.5 48.8L346.8 49.6L349.0 50.5L351.2 51.4L353.5 52.3L355.8 53.3L358.0 54.3L360.2 55.4L362.5 56.5L364.8 57.6L367.0 58.8L369.2 60.0L371.5 61.3L373.8 62.6L376.0 63.9L378.2 65.3L380.5 66.7L382.8 68.2L385.0 69.7L387.2 71.2L389.5 72.8L391.8 74.5L394.0 76.1L396.2 77.9L398.5 79.6L400.8 81.5L403.0 83.3L405.2 85.2L407.5 87.2L409.8 89.2L412.0 91.2L414.2 93.3L416.5 95.5L418.8 97.7L421.0 100.0L423.2 102.3L425.5 104.6L427.8 107.0L430.0 109.5L432.2 112.0L434.5 114.6L436.8 117.3L439.0 120.0L441.2 122.7L443.5 125.6L445.8 128.5L448.0 131.4L450.2 134.4L452.5 137.5L454.8 140.7L457.0 143.9L459.2 147.3L461.5 150.6L463.8 154.1L466.0 157.7L468.2 161.3L470.5 165.0L472.8 168.8L475.0 172.8L477.2 176.8L479.5 180.9L481.8 185.1L484.0 189.5L486.2 193.9L488.5 198.5L490.8 203.3L493.0 208.1L495.2 213.2L497.5 218.4L499.8 223.8L502.0 229.4L504.2 235.3L506.5 241.4L508.8 247.8L511.0 254.6L513.2 261.9L515.5 269.8L517.8 278.6L520.0 290.0"/>
<path class="s2" d="M70.0 40.0L72.2 51.4L74.5 60.2L76.8 68.1L79.0 75.4L81.2 82.2L83.5 88.6L85.8 94.7L88.0 100.6L90.2 106.2L92.5 111.6L94.8 116.8L97.0 121.9L99.2 126.7L101.5 131.5L103.8 136.1L106.0 140.5L108.2 144.9L110.5 149.1L112.8 153.2L115.0 157.2L117.2 161.2L119.5 165.0L121.8 168.7L124.0 172.3L126.2 175.9L128.5 179.4L130.8 182.7L133.0 186.1L135.2 189.3L137.5 192.5L139.8 195.6L142.0 198.6L144.2 201.5L146.5 204.4L148.8 207.3L151.0 210.0L153.2 212.7L155.5 215.4L157.8 218.0L160.0 220.5L162.2 223.0L164.5 225.4L166.8 227.7L169.0 230.0L171.2 232.3L173.5 234.5L175.8 236.7L178.0 238.8L180.2 240.8L182.5 242.8L184.8 244.8L187.0 246.7L189.2 248.5L191.5 250.4L193.8 252.1L196.0 253.9L198.2 255.5L200.5 257.2L202.8 258.8L205.0 260.3L207.2 261.8L209.5 263.3L211.8 264.7L214.0 266.1L216.2 267.4L218.5 268.7L220.8 270.0L223.0 271.2L225.2 272.4L227.5 273.5L229.8 274.6L232.0 275.7L234.2 276.7L236.5 277.7L238.8 278.6L241.0 279.5L243.2 280.4L245.5 281.2L247.8 282.0L250.0 282.7L252.2 283.5L254.5 284.1L256.8 284.8L259.0 285.4L261.2 285.9L263.5 286.5L265.8 286.9L268.0 287.4L270.2 287.8L272.5 288.2L274.8 288.5L277.0 288.8L279.2 289.1L281.5 289.4L283.8 289.5L286.0 289.7L288.2 289.8L290.5 289.9L292.8 290.0L295.0 290.0L297.2 290.0L299.5 289.9L301.8 289.8L304.0 289.7L306.2 289.5L308.5 289.4L310.8 289.1L313.0 288.8L315.2 288.5L317.5 288.2L319.8 287.8L322.0 287.4L324.2 286.9L326.5 286.5L328.8 285.9L331.0 285.4L333.2 284.8L335.5 284.1L337.8 283.5L340.0 282.7L342.2 282.0L344.5 281.2L346.8 280.4L349.0 279.5L351.2 278.6L353.5 277.7L355.8 276.7L358.0 275.7L360.2 274.6L362.5 273.5L364.8 272.4L367.0 271.2L369.2 270.0L371.5 268.7L373.8 267.4L376.0 266.1L378.2 264.7L380.5 263.3L382.8 261.8L385.0 260.3L387.2 258.8L389.5 257.2L391.8 255.5L394.0 253.9L396.2 252.1L398.5 250.4L400.8 248.5L403.0 246.7L405.2 244.8L407.5 242.8L409.8 240.8L412.0 238.8L414.2 236.7L416.5 234.5L418.8 232.3L421.0 230.0L423.2 227.7L425.5 225.4L427.8 223.0L430.0 220.5L432.2 218.0L434.5 215.4L436.8 212.7L439.0 210.0L441.2 207.3L443.5 204.4L445.8 201.5L448.0 198.6L450.2 195.6L452.5 192.5L454.8 189.3L457.0 186.1L459.2 182.7L461.5 179.4L463.8 175.9L466.0 172.3L468.2 168.7L470.5 165.0L472.8 161.2L475.0 157.2L477.2 153.2L479.5 149.1L481.8 144.9L484.0 140.5L486.2 136.1L488.5 131.5L490.8 126.7L493.0 121.9L495.2 116.8L497.5 111.6L499.8 106.2L502.0 100.6L504.2 94.7L506.5 88.6L508.8 82.2L511.0 75.4L513.2 68.1L515.5 60.2L517.8 51.4L520.0 40.0"/>
<text x="295" y="80" text-anchor="middle">entropy of a</text>
<text x="295" y="98" text-anchor="middle">coin with bias p</text>
<text x="295" y="240" text-anchor="middle">capacity of a channel</text>
<text x="295" y="258" text-anchor="middle">that flips bits</text>
<path class="axis dash" d="M119.5 290L119.5 165"/>
<circle class="fa" cx="119.5" cy="165.025" r="5"/>
<text class="t2" x="131.5" y="170">p = 0.11: both are 0.50</text>
<text class="t2" x="538" y="45">a fair coin: 1 bit</text>
<text class="t2" x="538" y="286">no surprise</text>
</svg>
<figcaption>Two readings of one curve. The entropy is what a biased coin costs to record. One minus it is what a channel with that flip rate can still carry. At a flip rate of 11% the noise eats exactly half of each transmitted bit.</figcaption>
</figure>

### Joint and conditional entropy; the chain rule

For $(X,Y)\sim p(x,y)$ the **joint entropy** is $H(X,Y) = -\sum_{x,y} p(x,y)\log_2 p(x,y)$. The **conditional entropy** is the uncertainty left in $Y$ once $X$ is known:

$$H(Y \mid X) = -\sum_{x,y} p(x,y) \log_2 p(y \mid x) = \sum_x p(x)\, H(Y \mid X = x).$$

These satisfy the **chain rule**, the most-used identity in the subject:

$$H(X,Y) = H(X) + H(Y \mid X), \qquad H(X_1,\dots,X_n) = \sum_{i=1}^{n} H(X_i \mid X_1,\dots,X_{i-1}).$$

Conditioning never increases entropy on average, $H(Y\mid X) \le H(Y)$, with equality iff $X$ and $Y$ are independent. (A *particular* observation $X = x$ can increase uncertainty; only the average cannot.)

### Bounds and maximum entropy

$$0 \le H(X) \le \log_2 |\mathcal{X}|,$$

with the lower bound attained iff $X$ is deterministic and the upper bound iff $X$ is uniform. More generally, among all distributions satisfying linear moment constraints $\mathbb{E}[f_k(X)] = \alpha_k$, entropy is maximized by the exponential-family form $p(x) \propto \exp\big(\sum_k \lambda_k f_k(x)\big)$: the geometric distribution under a mean constraint on $\{0,1,2,\dots\}$, the Gaussian under a variance constraint on $\mathbb{R}$.

### Differential entropy

For a continuous density $f$, the **differential entropy** is $h(X) = -\int f(x)\log_2 f(x)\,dx$. It can be negative and is not invariant under change of variables ($h(aX) = h(X) + \log_2|a|$), so it is not a limit of discrete entropy; but differences such as mutual information remain well defined. The key example: for $X\sim\mathcal{N}(\mu,\sigma^2)$,

$$h(X) = \tfrac{1}{2}\log_2\!\left(2\pi e\,\sigma^2\right),$$

and this is the largest differential entropy of any density with variance $\sigma^2$. That extremal property is why Gaussian noise is the worst case for a power-limited channel.

## Relative Entropy and Mutual Information

### Relative entropy (Kullback–Leibler divergence)

$$D(p \,\|\, q) = \sum_{x} p(x) \log_2 \frac{p(x)}{q(x)}$$

is the expected number of extra bits per symbol paid for coding a $p$-source with a code optimized for $q$. **Gibbs' inequality** gives $D(p\,\|\,q) \ge 0$ with equality iff $p = q$. KL divergence is not a metric (it is asymmetric and violates the triangle inequality), but it is the exponent that governs hypothesis testing: by **Stein's lemma**, the best type-II error probability at fixed type-I error decays as $2^{-n D(p\|q)}$. Cross-entropy training loss in machine learning is $H(p) + D(p\,\|\,q_\theta)$, so minimizing it minimizes the divergence from the data distribution.

### Mutual information

> **Definition (Mutual Information).**
>
> $$I(X;Y) = D\big(p(x,y) \,\big\|\, p(x)p(y)\big) = H(X) - H(X \mid Y) = H(X) + H(Y) - H(X,Y).$$
{: .key }

Mutual information is the reduction in uncertainty about $X$ from observing $Y$. It is symmetric, non-negative, and zero iff $X$ and $Y$ are independent. For two variables the relations can be drawn as overlapping bars.

<figure class="fig fig--small">
<svg viewBox="0 0 620 216" role="img" aria-label="Bars to scale showing joint entropy, the two entropies, and their overlap, the mutual information">
<text x="120" y="42" text-anchor="end">H(X,Y)</text>
<rect class="box" x="130" y="20" width="449.975" height="34" rx="3"/>
<text x="354.987" y="42" text-anchor="middle">1.50 bits</text>
<text x="120" y="90" text-anchor="end">H(X)</text>
<rect class="w1" x="130" y="68" width="300" height="34" rx="3"/>
<text x="205" y="90" text-anchor="middle">1 bit</text>
<text x="120" y="138" text-anchor="end">H(Y)</text>
<rect class="w2" x="279.975" y="116" width="300" height="34" rx="3"/>
<text x="504.975" y="138" text-anchor="middle">1 bit</text>
<rect class="w1" x="130" y="170" width="149.975" height="34" rx="3"/>
<text x="204.987" y="192" text-anchor="middle">H(X|Y) = 0.50</text>
<rect class="hot" x="279.975" y="170" width="150.025" height="34" rx="3"/>
<text x="354.987" y="192" text-anchor="middle">I(X;Y) = 0.50</text>
<rect class="w2" x="430" y="170" width="149.975" height="34" rx="3"/>
<text x="504.987" y="192" text-anchor="middle">H(Y|X) = 0.50</text>
<path class="axis dash" d="M279.975 60L279.975 166"/>
<path class="axis dash" d="M430 60L430 166"/>
</svg>
<figcaption>Entropies of a fair bit <em>X</em> and the copy <em>Y</em> received over a channel that flips 11% of bits, to scale. The two bars overlap by the mutual information. Half of what <em>Y</em> contains is about <em>X</em>, the other half is noise.</figcaption>
</figure>

For three or more variables the picture stops working: the central overlap can be negative.

### Data-processing and Fano inequalities

If $X \to Y \to Z$ is a Markov chain (so $Z$ is any processing of $Y$, deterministic or random), then

$$I(X;Z) \le I(X;Y).$$

No post-processing creates information about $X$ that $Y$ did not already carry. Equality holds iff $Z$ is a **sufficient statistic** of $Y$ for $X$.

**Fano's inequality** turns this into a bound on estimation error. For any estimator $\hat{X}$ of $X$ built from $Y$, with $P_e = \Pr[\hat{X} \ne X]$,

$$H(X \mid Y) \le H_b(P_e) + P_e \log_2\!\left(|\mathcal{X}| - 1\right) \le 1 + P_e \log_2 |\mathcal{X}|.$$

If the residual uncertainty $H(X\mid Y)$ is large, no estimator can have small error. Fano's inequality supplies the converse half of almost every coding theorem.

## The Asymptotic Equipartition Property

The AEP is the law of large numbers applied to $-\log p(X)$, and it is the engine behind both coding theorems.

> **Theorem (AEP).** If $X_1, X_2, \dots$ are i.i.d. with pmf $p$, then
>
> $$-\frac{1}{n}\log_2 p(X_1,\dots,X_n) \xrightarrow{\ \text{prob}\ } H(X).$$
>
> For $\epsilon>0$ define the **typical set** $A_\epsilon^{(n)}$ as the sequences with $2^{-n(H+\epsilon)} \le p(x^n) \le 2^{-n(H-\epsilon)}$. Then for large $n$: (i) $\Pr[A_\epsilon^{(n)}] > 1-\epsilon$; (ii) $|A_\epsilon^{(n)}| \le 2^{n(H+\epsilon)}$; (iii) $|A_\epsilon^{(n)}| \ge (1-\epsilon)\,2^{n(H-\epsilon)}$.
{: .key }

Take 1,000 flips of a coin with $p = 0.11$ for heads. The single most likely sequence is all tails, but nobody will ever see it. What occurs is about 110 heads, and there are only about $2^{500}$ such sequences out of $2^{1000}$. In general, of the $|\mathcal{X}|^n$ possible sequences, essentially all the probability sits on about $2^{nH(X)}$ of them, each roughly equally likely. Unless $X$ is uniform this is an exponentially small fraction of all sequences. Compression indexes the typical set with about $nH$ bits and spends a flag bit plus a raw description on the rare non-typical sequences. **Joint typicality** extends the idea to pairs $(x^n, y^n)$ and underlies the channel coding theorem. The AEP extends to stationary ergodic sources (the Shannon–McMillan–Breiman theorem), with $H$ replaced by the entropy rate.

## Source Coding

### Kraft–McMillan inequality

A code maps each symbol to a binary codeword. **Prefix codes** (no codeword is a prefix of another) decode instantaneously. Any **uniquely decodable** code has codeword lengths satisfying

$$\sum_{x \in \mathcal{X}} 2^{-\ell(x)} \le 1,$$

and conversely any lengths satisfying this admit a prefix code. So restricting to prefix codes loses nothing. Minimizing expected length $L = \sum_x p(x)\ell(x)$ subject to Kraft, ignoring integrality, gives $\ell^*(x) = -\log_2 p(x)$ and $L^* = H(X)$.

> **Theorem (Source Coding).** Every uniquely decodable code has $L \ge H(X)$, and there is a prefix code (for example with lengths $\lceil -\log_2 p(x) \rceil$) with
>
> $$H(X) \le L < H(X) + 1.$$
>
> Coding blocks of $n$ symbols reduces the overhead to $1/n$ bit per symbol, so the rate approaches $H(X)$. For a stationary source the limit is the **entropy rate** $\mathcal{H} = \lim_{n\to\infty} \tfrac{1}{n} H(X_1,\dots,X_n)$.
{: .key }

### Huffman coding

Huffman's algorithm builds the optimal symbol-by-symbol prefix code by repeatedly merging the two least-probable nodes. For $p = (0.5, 0.25, 0.125, 0.125)$ on $(a,b,c,d)$ it yields $a=0$, $b=10$, $c=110$, $d=111$, with $L = 1.75$ bits, which equals $H(X)$ exactly because every probability is a power of two (a dyadic source). For non-dyadic sources the gap to entropy can approach 1 bit per symbol when one symbol dominates.

{% include lab.html id="huffman" title="Huffman coding" caption="Type any text and step through the merges. The two lightest trees (orange) are always joined next. On the right, bars are the code lengths and thin ticks the ideal lengths: Huffman must round to whole bits, which costs most when one letter dominates. Try aaaaaaaab." %}

```python
import heapq
from itertools import count

def huffman(probs):
    """Return an optimal prefix code {symbol: bitstring} for a pmf."""
    tie = count()                       # tie-breaker so the heap never compares dicts
    heap = [(p, next(tie), {s: ""}) for s, p in probs.items()]
    heapq.heapify(heap)
    if len(heap) == 1:                  # degenerate one-symbol source
        return {s: "0" for s in probs}
    while len(heap) > 1:
        p0, _, c0 = heapq.heappop(heap)
        p1, _, c1 = heapq.heappop(heap)
        merged = {s: "0" + w for s, w in c0.items()}
        merged.update({s: "1" + w for s, w in c1.items()})
        heapq.heappush(heap, (p0 + p1, next(tie), merged))
    return heap[0][2]

probs = {"a": 0.5, "b": 0.25, "c": 0.125, "d": 0.125}
code = huffman(probs)                   # {'a': '0', 'b': '10', 'c': '110', 'd': '111'}
L = sum(probs[s] * len(w) for s, w in code.items())   # 1.75
```

### Arithmetic coding and ANS

**Arithmetic coding** removes Huffman's integer-length restriction by encoding the whole message as a subinterval of $[0,1)$: the interval is repeatedly subdivided in proportion to the (possibly adaptive) symbol probabilities, and any binary fraction inside the final interval identifies the message. A block of $n$ symbols costs fewer than $nH(X) + 2$ bits, so the per-symbol redundancy is $O(1/n)$ however skewed the source. Because the model can change at every symbol, arithmetic coding is the natural back end for context modeling: **CABAC** in H.264/HEVC/VVC is a binary arithmetic coder driven by adaptive context models.

**Asymmetric numeral systems (ANS)**, introduced by Jarek Duda (2009–2013), achieve arithmetic-coding compression at roughly Huffman speed by keeping the state in a single integer that is updated with table lookups (tANS) or a multiply-and-shift (rANS). ANS is now the entropy stage of Zstandard (as "FSE"), Apple's LZFSE, JPEG XL, and several GPU and genomics codecs.

| Property | Huffman | Arithmetic | ANS |
|---|---|---|---|
| Bits per symbol | Integer | Fractional | Fractional |
| Redundancy | $< 1$ bit/symbol | $< 2$ bits/message | Near-arithmetic; small table-quantization loss |
| Adaptive models | Needs code rebuild | Natural | Possible (rANS); static tables typical for tANS |
| Speed | Very fast (table lookup) | Slower (per-symbol multiply/renormalize) | Near Huffman speed |
| Order | FIFO | FIFO | LIFO (encode in reverse) |
| Typical use | DEFLATE, JPEG baseline | CABAC, PPM, CM compressors | Zstandard, LZFSE, JPEG XL |

### Universal coding and the prediction–compression equivalence

Huffman and arithmetic coding need the source distribution. **Universal** codes do not. Lempel–Ziv parsing (LZ77, LZ78) replaces repeated substrings with back-references and achieves the entropy rate of *any* stationary ergodic source asymptotically; LZ77 plus Huffman is DEFLATE (gzip, PNG, zip), and LZ77 plus ANS is Zstandard.

Arithmetic coding also makes explicit that **compression equals prediction**: a model assigning probability $q(x_t \mid x_{<t})$ to each next symbol yields a code of length $-\sum_t \log_2 q(x_t \mid x_{<t})$ bits, which is exactly the model's cross-entropy (log-loss) on the data. Better predictors are better compressors. Delétang et al., "Language Modeling Is Compression" (ICLR 2024), made the point quantitatively: Chinchilla 70B driving an arithmetic coder compressed ImageNet patches to 43.4% of raw size and LibriSpeech audio to 16.4%, beating PNG (58.5%) and FLAC (30.3%), though the model's own size is not counted and it is far too slow for practical use. The same identity is the basis of the minimum description length (MDL) principle discussed on the [AI Mathematics](../ai-mathematics/) page.

## Channel Capacity and the Noisy-Channel Coding Theorem

### Discrete memoryless channels

A **discrete memoryless channel (DMC)** has input alphabet $\mathcal{X}$, output alphabet $\mathcal{Y}$, and transition probabilities $p(y\mid x)$ applied independently to each use.

> **Definition (Capacity).**
>
> $$C = \max_{p(x)} I(X;Y) \quad \text{bits per channel use.}$$
{: .key }

$I(X;Y)$ is concave in $p(x)$ for a fixed channel, so the maximization is a convex problem.

| Channel | Model | Capacity | Optimal input |
|---|---|---|---|
| Binary symmetric (BSC) | Each bit flipped with probability $p$ | $1 - H_b(p)$ | Uniform |
| Binary erasure (BEC) | Each bit erased ("?") with probability $\alpha$ | $1 - \alpha$ | Uniform |
| Z-channel | $1 \to 0$ with probability $p$; $0$ is error-free | $\log_2\!\big(1 + (1-p)\,p^{p/(1-p)}\big)$ | Non-uniform |
| AWGN (real, power $P$, noise variance $N$) | $Y = X + Z$, $Z\sim\mathcal{N}(0,N)$ | $\tfrac12\log_2(1 + P/N)$ | Gaussian |

For channels without a closed form, the **Blahut–Arimoto algorithm** (1972) computes capacity by alternating maximization; each iteration also gives upper and lower bounds on $C$, so it has a built-in stopping rule.

```python
import numpy as np

def dmc_capacity(W, iters=1000, tol=1e-12):
    """Blahut-Arimoto. W[x, y] = p(y|x). Returns (capacity in bits, optimal p(x))."""
    p = np.full(W.shape[0], 1.0 / W.shape[0])
    for _ in range(iters):
        q = p @ W                                        # induced output distribution
        with np.errstate(divide="ignore", invalid="ignore"):
            d = np.where(W > 0, W * np.log2(W / q), 0.0).sum(axis=1)  # D(W(.|x) || q)
        lower, upper = p @ d, d.max()                    # lower <= C <= upper
        if upper - lower < tol:
            break
        p = p * np.exp2(d)
        p /= p.sum()
    return lower, p

eps = 0.11
bsc = np.array([[1 - eps, eps], [eps, 1 - eps]])
C, p_opt = dmc_capacity(bsc)     # C ~ 0.5000 bits = 1 - H_b(0.11); p_opt = [0.5, 0.5]
```

### The coding theorem

> **Theorem (Shannon, 1948).** For a DMC of capacity $C$: for every rate $R < C$ there exist block codes of rate $R$ whose maximal error probability tends to $0$ as the block length $n \to \infty$ (**achievability**). Every sequence of codes with $R > C$ has error probability bounded away from zero (**weak converse**); in fact for DMCs it tends to one (**strong converse**, Wolfowitz).
{: .key }

**Achievability** is proved by random coding. Draw $2^{nR}$ codewords i.i.d. from the capacity-achieving input distribution; decode by finding the unique codeword jointly typical with the received sequence. The transmitted codeword is jointly typical with high probability, while any other codeword is jointly typical by chance with probability about $2^{-nI(X;Y)}$; a union bound over $2^{nR}$ competitors gives vanishing error when $R < I(X;Y)$. Since the error averaged over codebooks is small, some fixed codebook is good, and discarding its worst half of codewords turns average error into maximal error.

**The converse** applies Fano's inequality to the message $W$: $nR = H(W) \le I(W;\hat{W}) + 1 + P_e nR \le nC + 1 + P_e nR$, so $P_e \ge 1 - C/R - 1/(nR)$, which is bounded away from zero when $R > C$.

Feedback does not increase the capacity of a memoryless channel, though it can greatly simplify coding and improve error exponents.

### The Gaussian channel and the Shannon limit

For a band-limited AWGN channel with bandwidth $B$ (Hz), received power $P$, and one-sided noise spectral density $N_0$, the **Shannon–Hartley** formula is

$$C = B \log_2\!\left(1 + \frac{P}{N_0 B}\right) \quad \text{bits per second.}$$

Writing $P = E_b C$ (energy per information bit times bit rate) and letting the spectral efficiency $C/B \to 0$ gives the ultimate power-efficiency limit

$$\frac{E_b}{N_0} \ge \ln 2 \approx 0.693, \quad \text{i.e. about } -1.59 \text{ dB}.$$

No code, at any bandwidth, communicates reliably below this ratio. At a finite spectral efficiency $\eta = C/B$ the requirement is $E_b/N_0 \ge (2^{\eta}-1)/\eta$:

<figure class="fig">
<svg viewBox="0 0 680 370" role="img" aria-label="Spectral efficiency against Eb/N0 with the Shannon limit curve separating the possible from the impossible region">
<path class="w2" stroke="none" d="M80 320L93.4 320.0L93.4 319.7L93.4 319.3L93.5 318.9L93.5 318.6L93.5 318.2L93.5 317.9L93.5 317.6L93.5 317.2L93.6 316.9L93.6 316.5L93.6 316.1L93.6 315.8L93.6 315.4L93.7 315.1L93.7 314.8L93.7 314.4L93.7 314.1L93.7 313.7L93.8 313.4L93.8 313.0L93.8 312.6L93.8 312.3L93.8 311.9L93.9 311.6L93.9 311.2L93.9 310.9L93.9 310.6L93.9 310.2L94.0 309.9L94.0 309.5L94.0 309.1L94.0 308.8L94.1 308.4L94.1 308.1L94.1 307.8L94.1 307.4L94.1 307.1L94.2 306.7L94.2 306.4L94.2 306.0L94.2 305.6L94.3 305.3L94.3 304.9L94.3 304.6L94.3 304.2L94.4 303.9L94.4 303.6L94.4 303.2L94.4 302.9L94.5 302.5L94.5 302.1L94.5 301.8L94.5 301.4L94.6 301.1L94.6 300.8L94.6 300.4L94.6 300.1L94.7 299.7L94.7 299.4L94.7 299.0L94.7 298.6L94.8 298.3L94.8 297.9L94.8 297.6L94.8 297.2L94.9 296.9L94.9 296.6L94.9 296.2L95.0 295.9L95.0 295.5L95.0 295.1L95.0 294.8L95.1 294.4L95.1 294.1L95.1 293.8L95.2 293.4L95.2 293.1L95.2 292.7L95.3 292.4L95.3 292.0L95.3 291.6L95.3 291.3L95.4 290.9L95.4 290.6L95.4 290.2L95.5 289.9L95.5 289.6L95.5 289.2L95.6 288.9L95.6 288.5L95.6 288.1L95.7 287.8L95.7 287.4L95.7 287.1L95.8 286.8L95.8 286.4L95.8 286.1L95.9 285.7L95.9 285.4L95.9 285.0L96.0 284.6L96.0 284.3L96.0 283.9L96.1 283.6L96.1 283.2L96.2 282.9L96.2 282.6L96.2 282.2L96.3 281.9L96.3 281.5L96.3 281.1L96.4 280.8L96.4 280.4L96.5 280.1L96.5 279.8L96.5 279.4L96.6 279.1L96.6 278.7L96.7 278.4L96.7 278.0L96.7 277.6L96.8 277.3L96.8 276.9L96.9 276.6L96.9 276.2L96.9 275.9L97.0 275.6L97.0 275.2L97.1 274.9L97.1 274.5L97.2 274.1L97.2 273.8L97.3 273.4L97.3 273.1L97.3 272.8L97.4 272.4L97.4 272.1L97.5 271.7L97.5 271.4L97.6 271.0L97.6 270.6L97.7 270.3L97.7 269.9L97.8 269.6L97.8 269.2L97.9 268.9L97.9 268.6L98.0 268.2L98.0 267.9L98.1 267.5L98.1 267.1L98.2 266.8L98.2 266.4L98.3 266.1L98.3 265.8L98.4 265.4L98.4 265.1L98.5 264.7L98.5 264.4L98.6 264.0L98.6 263.6L98.7 263.3L98.7 262.9L98.8 262.6L98.8 262.2L98.9 261.9L99.0 261.6L99.0 261.2L99.1 260.9L99.1 260.5L99.2 260.1L99.2 259.8L99.3 259.4L99.4 259.1L99.4 258.8L99.5 258.4L99.5 258.1L99.6 257.7L99.7 257.4L99.7 257.0L99.8 256.6L99.9 256.3L99.9 255.9L100.0 255.6L100.0 255.2L100.1 254.9L100.2 254.6L100.2 254.2L100.3 253.8L100.4 253.5L100.4 253.1L100.5 252.8L100.6 252.4L100.6 252.1L100.7 251.8L100.8 251.4L100.9 251.1L100.9 250.7L101.0 250.3L101.1 250.0L101.1 249.7L101.2 249.3L101.3 248.9L101.4 248.6L101.4 248.2L101.5 247.9L101.6 247.5L101.7 247.2L101.7 246.9L101.8 246.5L101.9 246.1L102.0 245.8L102.0 245.4L102.1 245.1L102.2 244.8L102.3 244.4L102.4 244.1L102.4 243.7L102.5 243.4L102.6 243.0L102.7 242.7L102.8 242.3L102.9 241.9L102.9 241.6L103.0 241.2L103.1 240.9L103.2 240.6L103.3 240.2L103.4 239.8L103.5 239.5L103.5 239.1L103.6 238.8L103.7 238.4L103.8 238.1L103.9 237.8L104.0 237.4L104.1 237.1L104.2 236.7L104.3 236.4L104.4 236.0L104.5 235.6L104.6 235.3L104.7 235.0L104.8 234.6L104.9 234.2L105.0 233.9L105.1 233.6L105.2 233.2L105.3 232.8L105.4 232.5L105.5 232.2L105.6 231.8L105.7 231.4L105.8 231.1L105.9 230.8L106.0 230.4L106.1 230.0L106.2 229.7L106.3 229.4L106.4 229.0L106.5 228.6L106.7 228.3L106.8 227.9L106.9 227.6L107.0 227.2L107.1 226.9L107.2 226.6L107.3 226.2L107.5 225.9L107.6 225.5L107.7 225.2L107.8 224.8L107.9 224.4L108.0 224.1L108.2 223.8L108.3 223.4L108.4 223.1L108.5 222.7L108.7 222.3L108.8 222.0L108.9 221.6L109.1 221.3L109.2 220.9L109.3 220.6L109.4 220.2L109.6 219.9L109.7 219.6L109.8 219.2L110.0 218.9L110.1 218.5L110.3 218.1L110.4 217.8L110.5 217.5L110.7 217.1L110.8 216.8L111.0 216.4L111.1 216.1L111.2 215.7L111.4 215.3L111.5 215.0L111.7 214.6L111.8 214.3L112.0 213.9L112.1 213.6L112.3 213.2L112.4 212.9L112.6 212.6L112.7 212.2L112.9 211.9L113.1 211.5L113.2 211.1L113.4 210.8L113.5 210.4L113.7 210.1L113.9 209.8L114.0 209.4L114.2 209.1L114.4 208.7L114.5 208.4L114.7 208.0L114.9 207.7L115.0 207.3L115.2 206.9L115.4 206.6L115.6 206.2L115.7 205.9L115.9 205.6L116.1 205.2L116.3 204.8L116.5 204.5L116.7 204.1L116.8 203.8L117.0 203.4L117.2 203.1L117.4 202.8L117.6 202.4L117.8 202.1L118.0 201.7L118.2 201.3L118.4 201.0L118.6 200.6L118.8 200.3L119.0 200.0L119.2 199.6L119.4 199.2L119.6 198.9L119.8 198.6L120.0 198.2L120.2 197.8L120.4 197.5L120.6 197.2L120.9 196.8L121.1 196.4L121.3 196.1L121.5 195.8L121.7 195.4L122.0 195.0L122.2 194.7L122.4 194.4L122.6 194.0L122.9 193.7L123.1 193.3L123.3 192.9L123.6 192.6L123.8 192.2L124.0 191.9L124.3 191.6L124.5 191.2L124.8 190.8L125.0 190.5L125.3 190.2L125.5 189.8L125.8 189.4L126.0 189.1L126.3 188.8L126.5 188.4L126.8 188.1L127.1 187.7L127.3 187.3L127.6 187.0L127.8 186.7L128.1 186.3L128.4 185.9L128.7 185.6L128.9 185.2L129.2 184.9L129.5 184.5L129.8 184.2L130.1 183.8L130.3 183.5L130.6 183.2L130.9 182.8L131.2 182.5L131.5 182.1L131.8 181.8L132.1 181.4L132.4 181.1L132.7 180.7L133.0 180.3L133.3 180.0L133.6 179.7L134.0 179.3L134.3 178.9L134.6 178.6L134.9 178.2L135.2 177.9L135.6 177.5L135.9 177.2L136.2 176.8L136.6 176.5L136.9 176.1L137.2 175.8L137.6 175.5L137.9 175.1L138.3 174.8L138.6 174.4L139.0 174.1L139.3 173.7L139.7 173.3L140.0 173.0L140.4 172.7L140.8 172.3L141.1 171.9L141.5 171.6L141.9 171.2L142.3 170.9L142.6 170.6L143.0 170.2L143.4 169.8L143.8 169.5L144.2 169.1L144.6 168.8L145.0 168.4L145.4 168.1L145.8 167.8L146.2 167.4L146.6 167.0L147.0 166.7L147.4 166.4L147.9 166.0L148.3 165.7L148.7 165.3L149.1 165.0L149.6 164.6L150.0 164.2L150.5 163.9L150.9 163.6L151.3 163.2L151.8 162.8L152.2 162.5L152.7 162.2L153.2 161.8L153.6 161.4L154.1 161.1L154.6 160.8L155.1 160.4L155.5 160.0L156.0 159.7L156.5 159.3L157.0 159.0L157.5 158.6L158.0 158.3L158.5 158.0L159.0 157.6L159.5 157.2L160.0 156.9L160.6 156.6L161.1 156.2L161.6 155.9L162.1 155.5L162.7 155.2L163.2 154.8L163.8 154.4L164.3 154.1L164.9 153.8L165.4 153.4L166.0 153.1L166.6 152.7L167.1 152.3L167.7 152.0L168.3 151.6L168.9 151.3L169.5 150.9L170.1 150.6L170.7 150.2L171.3 149.9L171.9 149.5L172.5 149.2L173.1 148.9L173.7 148.5L174.4 148.2L175.0 147.8L175.7 147.5L176.3 147.1L177.0 146.8L177.6 146.4L178.3 146.1L178.9 145.7L179.6 145.3L180.3 145.0L181.0 144.7L181.7 144.3L182.4 143.9L183.1 143.6L183.8 143.2L184.5 142.9L185.2 142.5L185.9 142.2L186.7 141.8L187.4 141.5L188.1 141.1L188.9 140.8L189.6 140.5L190.4 140.1L191.2 139.8L191.9 139.4L192.7 139.1L193.5 138.7L194.3 138.4L195.1 138.0L195.9 137.7L196.7 137.3L197.5 136.9L198.3 136.6L199.2 136.2L200.0 135.9L200.9 135.6L201.7 135.2L202.6 134.8L203.4 134.5L204.3 134.1L205.2 133.8L206.1 133.4L207.0 133.1L207.9 132.8L208.8 132.4L209.7 132.0L210.7 131.7L211.6 131.4L212.5 131.0L213.5 130.7L214.4 130.3L215.4 130.0L216.4 129.6L217.4 129.2L218.4 128.9L219.4 128.6L220.4 128.2L221.4 127.8L222.4 127.5L223.4 127.2L224.5 126.8L225.5 126.4L226.6 126.1L227.7 125.8L228.7 125.4L229.8 125.0L230.9 124.7L232.0 124.3L233.1 124.0L234.3 123.6L235.4 123.3L236.5 123.0L237.7 122.6L238.8 122.2L240.0 121.9L241.2 121.6L242.4 121.2L243.6 120.9L244.8 120.5L246.0 120.2L247.3 119.8L248.5 119.4L249.8 119.1L251.0 118.8L252.3 118.4L253.6 118.1L254.9 117.7L256.2 117.3L257.5 117.0L258.8 116.6L260.2 116.3L261.5 115.9L262.9 115.6L264.3 115.2L265.7 114.9L267.1 114.5L268.5 114.2L269.9 113.9L271.3 113.5L272.8 113.2L274.3 112.8L275.7 112.5L277.2 112.1L278.7 111.8L280.2 111.4L281.8 111.1L283.3 110.7L284.8 110.3L286.4 110.0L288.0 109.7L289.6 109.3L291.2 109.0L292.8 108.6L294.4 108.2L296.1 107.9L297.7 107.5L299.4 107.2L301.1 106.8L302.8 106.5L304.5 106.2L306.3 105.8L308.0 105.5L309.8 105.1L311.6 104.8L313.3 104.4L315.2 104.1L317.0 103.7L318.8 103.4L320.7 103.0L322.6 102.7L324.4 102.3L326.3 101.9L328.3 101.6L330.2 101.2L332.2 100.9L334.1 100.6L336.1 100.2L338.1 99.8L340.1 99.5L342.2 99.1L344.2 98.8L346.3 98.4L348.4 98.1L350.5 97.8L352.6 97.4L354.8 97.0L357.0 96.7L359.1 96.3L361.3 96.0L363.6 95.7L365.8 95.3L368.1 95.0L370.3 94.6L372.6 94.2L375.0 93.9L377.3 93.5L379.7 93.2L382.0 92.8L384.4 92.5L386.8 92.2L389.3 91.8L391.7 91.5L394.2 91.1L396.7 90.8L399.3 90.4L401.8 90.0L404.4 89.7L407.0 89.3L409.6 89.0L412.2 88.7L414.9 88.3L417.5 88.0L420.2 87.6L423.0 87.2L425.7 86.9L428.5 86.6L431.3 86.2L434.1 85.9L436.9 85.5L439.8 85.2L442.7 84.8L445.6 84.4L448.5 84.1L451.5 83.8L454.5 83.4L457.5 83.1L460.5 82.7L463.6 82.3L466.7 82.0L469.8 81.6L473.0 81.3L476.1 80.9L479.3 80.6L482.5 80.2L485.8 79.9L489.1 79.5L492.4 79.2L495.7 78.8L499.1 78.5L502.5 78.2L505.9 77.8L509.3 77.5L512.8 77.1L516.3 76.8L519.8 76.4L523.4 76.0L527.0 75.7L530.6 75.3L534.3 75.0L537.9 74.7L541.6 74.3L545.4 74.0L549.2 73.6L553.0 73.2L556.8 72.9L556.8 40H80Z"/>
<path class="grid" d="M80 320L560 320"/>
<text class="t2" x="72" y="324" text-anchor="end">1/16</text>
<path class="grid" d="M80 250L560 250"/>
<text class="t2" x="72" y="254" text-anchor="end">1/4</text>
<path class="grid" d="M80 180L560 180"/>
<text class="t2" x="72" y="184" text-anchor="end">1</text>
<path class="grid" d="M80 110L560 110"/>
<text class="t2" x="72" y="114" text-anchor="end">4</text>
<path class="grid" d="M80 40L560 40"/>
<text class="t2" x="72" y="44" text-anchor="end">16</text>
<path class="grid" d="M80 40L80 320"/>
<text class="t2" x="80" y="338" text-anchor="middle">−2</text>
<path class="grid" d="M133.333 40L133.333 320"/>
<text class="t2" x="133.333" y="338" text-anchor="middle">0</text>
<path class="grid" d="M186.667 40L186.667 320"/>
<text class="t2" x="186.667" y="338" text-anchor="middle">2</text>
<path class="grid" d="M240 40L240 320"/>
<text class="t2" x="240" y="338" text-anchor="middle">4</text>
<path class="grid" d="M293.333 40L293.333 320"/>
<text class="t2" x="293.333" y="338" text-anchor="middle">6</text>
<path class="grid" d="M346.667 40L346.667 320"/>
<text class="t2" x="346.667" y="338" text-anchor="middle">8</text>
<path class="grid" d="M400 40L400 320"/>
<text class="t2" x="400" y="338" text-anchor="middle">10</text>
<path class="grid" d="M453.333 40L453.333 320"/>
<text class="t2" x="453.333" y="338" text-anchor="middle">12</text>
<path class="grid" d="M506.667 40L506.667 320"/>
<text class="t2" x="506.667" y="338" text-anchor="middle">14</text>
<path class="grid" d="M560 40L560 320"/>
<text class="t2" x="560" y="338" text-anchor="middle">16</text>
<path class="axis" d="M80 320L560 320"/>
<path class="axis" d="M80 320L80 40"/>
<text class="t2" x="320" y="358" text-anchor="middle">energy per bit over noise density, Eb/N0 (dB)</text>
<text class="t2" x="40" y="28">bits/s per Hz</text>
<path class="s2" d="M93.4 320.0L93.4 319.7L93.4 319.3L93.5 318.9L93.5 318.6L93.5 318.2L93.5 317.9L93.5 317.6L93.5 317.2L93.6 316.9L93.6 316.5L93.6 316.1L93.6 315.8L93.6 315.4L93.7 315.1L93.7 314.8L93.7 314.4L93.7 314.1L93.7 313.7L93.8 313.4L93.8 313.0L93.8 312.6L93.8 312.3L93.8 311.9L93.9 311.6L93.9 311.2L93.9 310.9L93.9 310.6L93.9 310.2L94.0 309.9L94.0 309.5L94.0 309.1L94.0 308.8L94.1 308.4L94.1 308.1L94.1 307.8L94.1 307.4L94.1 307.1L94.2 306.7L94.2 306.4L94.2 306.0L94.2 305.6L94.3 305.3L94.3 304.9L94.3 304.6L94.3 304.2L94.4 303.9L94.4 303.6L94.4 303.2L94.4 302.9L94.5 302.5L94.5 302.1L94.5 301.8L94.5 301.4L94.6 301.1L94.6 300.8L94.6 300.4L94.6 300.1L94.7 299.7L94.7 299.4L94.7 299.0L94.7 298.6L94.8 298.3L94.8 297.9L94.8 297.6L94.8 297.2L94.9 296.9L94.9 296.6L94.9 296.2L95.0 295.9L95.0 295.5L95.0 295.1L95.0 294.8L95.1 294.4L95.1 294.1L95.1 293.8L95.2 293.4L95.2 293.1L95.2 292.7L95.3 292.4L95.3 292.0L95.3 291.6L95.3 291.3L95.4 290.9L95.4 290.6L95.4 290.2L95.5 289.9L95.5 289.6L95.5 289.2L95.6 288.9L95.6 288.5L95.6 288.1L95.7 287.8L95.7 287.4L95.7 287.1L95.8 286.8L95.8 286.4L95.8 286.1L95.9 285.7L95.9 285.4L95.9 285.0L96.0 284.6L96.0 284.3L96.0 283.9L96.1 283.6L96.1 283.2L96.2 282.9L96.2 282.6L96.2 282.2L96.3 281.9L96.3 281.5L96.3 281.1L96.4 280.8L96.4 280.4L96.5 280.1L96.5 279.8L96.5 279.4L96.6 279.1L96.6 278.7L96.7 278.4L96.7 278.0L96.7 277.6L96.8 277.3L96.8 276.9L96.9 276.6L96.9 276.2L96.9 275.9L97.0 275.6L97.0 275.2L97.1 274.9L97.1 274.5L97.2 274.1L97.2 273.8L97.3 273.4L97.3 273.1L97.3 272.8L97.4 272.4L97.4 272.1L97.5 271.7L97.5 271.4L97.6 271.0L97.6 270.6L97.7 270.3L97.7 269.9L97.8 269.6L97.8 269.2L97.9 268.9L97.9 268.6L98.0 268.2L98.0 267.9L98.1 267.5L98.1 267.1L98.2 266.8L98.2 266.4L98.3 266.1L98.3 265.8L98.4 265.4L98.4 265.1L98.5 264.7L98.5 264.4L98.6 264.0L98.6 263.6L98.7 263.3L98.7 262.9L98.8 262.6L98.8 262.2L98.9 261.9L99.0 261.6L99.0 261.2L99.1 260.9L99.1 260.5L99.2 260.1L99.2 259.8L99.3 259.4L99.4 259.1L99.4 258.8L99.5 258.4L99.5 258.1L99.6 257.7L99.7 257.4L99.7 257.0L99.8 256.6L99.9 256.3L99.9 255.9L100.0 255.6L100.0 255.2L100.1 254.9L100.2 254.6L100.2 254.2L100.3 253.8L100.4 253.5L100.4 253.1L100.5 252.8L100.6 252.4L100.6 252.1L100.7 251.8L100.8 251.4L100.9 251.1L100.9 250.7L101.0 250.3L101.1 250.0L101.1 249.7L101.2 249.3L101.3 248.9L101.4 248.6L101.4 248.2L101.5 247.9L101.6 247.5L101.7 247.2L101.7 246.9L101.8 246.5L101.9 246.1L102.0 245.8L102.0 245.4L102.1 245.1L102.2 244.8L102.3 244.4L102.4 244.1L102.4 243.7L102.5 243.4L102.6 243.0L102.7 242.7L102.8 242.3L102.9 241.9L102.9 241.6L103.0 241.2L103.1 240.9L103.2 240.6L103.3 240.2L103.4 239.8L103.5 239.5L103.5 239.1L103.6 238.8L103.7 238.4L103.8 238.1L103.9 237.8L104.0 237.4L104.1 237.1L104.2 236.7L104.3 236.4L104.4 236.0L104.5 235.6L104.6 235.3L104.7 235.0L104.8 234.6L104.9 234.2L105.0 233.9L105.1 233.6L105.2 233.2L105.3 232.8L105.4 232.5L105.5 232.2L105.6 231.8L105.7 231.4L105.8 231.1L105.9 230.8L106.0 230.4L106.1 230.0L106.2 229.7L106.3 229.4L106.4 229.0L106.5 228.6L106.7 228.3L106.8 227.9L106.9 227.6L107.0 227.2L107.1 226.9L107.2 226.6L107.3 226.2L107.5 225.9L107.6 225.5L107.7 225.2L107.8 224.8L107.9 224.4L108.0 224.1L108.2 223.8L108.3 223.4L108.4 223.1L108.5 222.7L108.7 222.3L108.8 222.0L108.9 221.6L109.1 221.3L109.2 220.9L109.3 220.6L109.4 220.2L109.6 219.9L109.7 219.6L109.8 219.2L110.0 218.9L110.1 218.5L110.3 218.1L110.4 217.8L110.5 217.5L110.7 217.1L110.8 216.8L111.0 216.4L111.1 216.1L111.2 215.7L111.4 215.3L111.5 215.0L111.7 214.6L111.8 214.3L112.0 213.9L112.1 213.6L112.3 213.2L112.4 212.9L112.6 212.6L112.7 212.2L112.9 211.9L113.1 211.5L113.2 211.1L113.4 210.8L113.5 210.4L113.7 210.1L113.9 209.8L114.0 209.4L114.2 209.1L114.4 208.7L114.5 208.4L114.7 208.0L114.9 207.7L115.0 207.3L115.2 206.9L115.4 206.6L115.6 206.2L115.7 205.9L115.9 205.6L116.1 205.2L116.3 204.8L116.5 204.5L116.7 204.1L116.8 203.8L117.0 203.4L117.2 203.1L117.4 202.8L117.6 202.4L117.8 202.1L118.0 201.7L118.2 201.3L118.4 201.0L118.6 200.6L118.8 200.3L119.0 200.0L119.2 199.6L119.4 199.2L119.6 198.9L119.8 198.6L120.0 198.2L120.2 197.8L120.4 197.5L120.6 197.2L120.9 196.8L121.1 196.4L121.3 196.1L121.5 195.8L121.7 195.4L122.0 195.0L122.2 194.7L122.4 194.4L122.6 194.0L122.9 193.7L123.1 193.3L123.3 192.9L123.6 192.6L123.8 192.2L124.0 191.9L124.3 191.6L124.5 191.2L124.8 190.8L125.0 190.5L125.3 190.2L125.5 189.8L125.8 189.4L126.0 189.1L126.3 188.8L126.5 188.4L126.8 188.1L127.1 187.7L127.3 187.3L127.6 187.0L127.8 186.7L128.1 186.3L128.4 185.9L128.7 185.6L128.9 185.2L129.2 184.9L129.5 184.5L129.8 184.2L130.1 183.8L130.3 183.5L130.6 183.2L130.9 182.8L131.2 182.5L131.5 182.1L131.8 181.8L132.1 181.4L132.4 181.1L132.7 180.7L133.0 180.3L133.3 180.0L133.6 179.7L134.0 179.3L134.3 178.9L134.6 178.6L134.9 178.2L135.2 177.9L135.6 177.5L135.9 177.2L136.2 176.8L136.6 176.5L136.9 176.1L137.2 175.8L137.6 175.5L137.9 175.1L138.3 174.8L138.6 174.4L139.0 174.1L139.3 173.7L139.7 173.3L140.0 173.0L140.4 172.7L140.8 172.3L141.1 171.9L141.5 171.6L141.9 171.2L142.3 170.9L142.6 170.6L143.0 170.2L143.4 169.8L143.8 169.5L144.2 169.1L144.6 168.8L145.0 168.4L145.4 168.1L145.8 167.8L146.2 167.4L146.6 167.0L147.0 166.7L147.4 166.4L147.9 166.0L148.3 165.7L148.7 165.3L149.1 165.0L149.6 164.6L150.0 164.2L150.5 163.9L150.9 163.6L151.3 163.2L151.8 162.8L152.2 162.5L152.7 162.2L153.2 161.8L153.6 161.4L154.1 161.1L154.6 160.8L155.1 160.4L155.5 160.0L156.0 159.7L156.5 159.3L157.0 159.0L157.5 158.6L158.0 158.3L158.5 158.0L159.0 157.6L159.5 157.2L160.0 156.9L160.6 156.6L161.1 156.2L161.6 155.9L162.1 155.5L162.7 155.2L163.2 154.8L163.8 154.4L164.3 154.1L164.9 153.8L165.4 153.4L166.0 153.1L166.6 152.7L167.1 152.3L167.7 152.0L168.3 151.6L168.9 151.3L169.5 150.9L170.1 150.6L170.7 150.2L171.3 149.9L171.9 149.5L172.5 149.2L173.1 148.9L173.7 148.5L174.4 148.2L175.0 147.8L175.7 147.5L176.3 147.1L177.0 146.8L177.6 146.4L178.3 146.1L178.9 145.7L179.6 145.3L180.3 145.0L181.0 144.7L181.7 144.3L182.4 143.9L183.1 143.6L183.8 143.2L184.5 142.9L185.2 142.5L185.9 142.2L186.7 141.8L187.4 141.5L188.1 141.1L188.9 140.8L189.6 140.5L190.4 140.1L191.2 139.8L191.9 139.4L192.7 139.1L193.5 138.7L194.3 138.4L195.1 138.0L195.9 137.7L196.7 137.3L197.5 136.9L198.3 136.6L199.2 136.2L200.0 135.9L200.9 135.6L201.7 135.2L202.6 134.8L203.4 134.5L204.3 134.1L205.2 133.8L206.1 133.4L207.0 133.1L207.9 132.8L208.8 132.4L209.7 132.0L210.7 131.7L211.6 131.4L212.5 131.0L213.5 130.7L214.4 130.3L215.4 130.0L216.4 129.6L217.4 129.2L218.4 128.9L219.4 128.6L220.4 128.2L221.4 127.8L222.4 127.5L223.4 127.2L224.5 126.8L225.5 126.4L226.6 126.1L227.7 125.8L228.7 125.4L229.8 125.0L230.9 124.7L232.0 124.3L233.1 124.0L234.3 123.6L235.4 123.3L236.5 123.0L237.7 122.6L238.8 122.2L240.0 121.9L241.2 121.6L242.4 121.2L243.6 120.9L244.8 120.5L246.0 120.2L247.3 119.8L248.5 119.4L249.8 119.1L251.0 118.8L252.3 118.4L253.6 118.1L254.9 117.7L256.2 117.3L257.5 117.0L258.8 116.6L260.2 116.3L261.5 115.9L262.9 115.6L264.3 115.2L265.7 114.9L267.1 114.5L268.5 114.2L269.9 113.9L271.3 113.5L272.8 113.2L274.3 112.8L275.7 112.5L277.2 112.1L278.7 111.8L280.2 111.4L281.8 111.1L283.3 110.7L284.8 110.3L286.4 110.0L288.0 109.7L289.6 109.3L291.2 109.0L292.8 108.6L294.4 108.2L296.1 107.9L297.7 107.5L299.4 107.2L301.1 106.8L302.8 106.5L304.5 106.2L306.3 105.8L308.0 105.5L309.8 105.1L311.6 104.8L313.3 104.4L315.2 104.1L317.0 103.7L318.8 103.4L320.7 103.0L322.6 102.7L324.4 102.3L326.3 101.9L328.3 101.6L330.2 101.2L332.2 100.9L334.1 100.6L336.1 100.2L338.1 99.8L340.1 99.5L342.2 99.1L344.2 98.8L346.3 98.4L348.4 98.1L350.5 97.8L352.6 97.4L354.8 97.0L357.0 96.7L359.1 96.3L361.3 96.0L363.6 95.7L365.8 95.3L368.1 95.0L370.3 94.6L372.6 94.2L375.0 93.9L377.3 93.5L379.7 93.2L382.0 92.8L384.4 92.5L386.8 92.2L389.3 91.8L391.7 91.5L394.2 91.1L396.7 90.8L399.3 90.4L401.8 90.0L404.4 89.7L407.0 89.3L409.6 89.0L412.2 88.7L414.9 88.3L417.5 88.0L420.2 87.6L423.0 87.2L425.7 86.9L428.5 86.6L431.3 86.2L434.1 85.9L436.9 85.5L439.8 85.2L442.7 84.8L445.6 84.4L448.5 84.1L451.5 83.8L454.5 83.4L457.5 83.1L460.5 82.7L463.6 82.3L466.7 82.0L469.8 81.6L473.0 81.3L476.1 80.9L479.3 80.6L482.5 80.2L485.8 79.9L489.1 79.5L492.4 79.2L495.7 78.8L499.1 78.5L502.5 78.2L505.9 77.8L509.3 77.5L512.8 77.1L516.3 76.8L519.8 76.4L523.4 76.0L527.0 75.7L530.6 75.3L534.3 75.0L537.9 74.7L541.6 74.3L545.4 74.0L549.2 73.6L553.0 73.2L556.8 72.9"/>
<path class="axis dash" d="M90.9333 320L90.9333 40"/>
<text class="t2" x="96" y="71.9388">−1.59 dB: the floor</text>
<text class="th" x="165.333" y="115.32">impossible</text>
<text class="th" x="373.333" y="226.267" text-anchor="middle">reliable communication possible</text>
<circle class="f1" cx="389.067" cy="145" r="5"/>
<text x="399.067" y="150">uncoded QPSK, 9.6 dB</text>
<path class="edge dash" d="M184.267 145L383.067 145"/>
<text class="t2" x="285.333" y="137" text-anchor="middle">7.8 dB left to gain</text>
<circle class="f3" cx="138.32" cy="180" r="5"/>
<text x="148.32" y="196">rate-1/2 binary codes: limit 0.19 dB</text>
</svg>
<figcaption>The Shannon limit of the Gaussian channel. Uncoded QPSK needs 9.6 dB for one bit error in 100,000. At the same bandwidth efficiency the limit is 1.76 dB, and that 7.8 dB is what channel coding is for. The best LDPC designs have thresholds within a few thousandths of a decibel of the lower point.</figcaption>
</figure>

With parallel Gaussian sub-channels of different noise levels (OFDM tones, MIMO eigenmodes), the capacity-achieving power allocation is **water-filling**: pour power into the quietest sub-channels first, up to a common "water level".

### Finite blocklength

The coding theorem is asymptotic. Real systems use blocks of hundreds to tens of thousands of bits, and ultra-reliable low-latency links (5G URLLC, control loops) use very short blocks. Polyanskiy, Poor, and Verdú (2010) gave the second-order **normal approximation** for the largest number of messages $M^*(n,\epsilon)$ decodable with error probability $\epsilon$ at blocklength $n$:

$$\log_2 M^*(n,\epsilon) = nC - \sqrt{nV}\, Q^{-1}(\epsilon) + O(\log n),$$

where $V$ is the **channel dispersion** (the variance of the information density) and $Q^{-1}$ is the inverse Gaussian tail function. The rate penalty shrinks only as $1/\sqrt{n}$: for the BSC with $p = 0.11$ ($C \approx 0.50$, $V \approx 0.89$), blocklength $n = 1000$ and block error $\epsilon = 10^{-3}$, the approximation gives about 0.41 bits per use, roughly 18% below capacity.

<figure class="fig">
<svg viewBox="0 0 640 346" role="img" aria-label="Best achievable rate against block length for two target error rates, approaching the capacity of 0.5 slowly">
<path class="grid" d="M80 300L560 300"/>
<text class="t2" x="72" y="304" text-anchor="end">0.1</text>
<path class="grid" d="M80 242.222L560 242.222"/>
<text class="t2" x="72" y="246.222" text-anchor="end">0.2</text>
<path class="grid" d="M80 184.444L560 184.444"/>
<text class="t2" x="72" y="188.444" text-anchor="end">0.3</text>
<path class="grid" d="M80 126.667L560 126.667"/>
<text class="t2" x="72" y="130.667" text-anchor="end">0.4</text>
<path class="grid" d="M80 68.8889L560 68.8889"/>
<text class="t2" x="72" y="72.8889" text-anchor="end">0.5</text>
<path class="grid" d="M80 40L80 300"/>
<text class="t2" x="80" y="318" text-anchor="middle">100</text>
<path class="grid" d="M240 40L240 300"/>
<text class="t2" x="240" y="318" text-anchor="middle">1,000</text>
<path class="grid" d="M400 40L400 300"/>
<text class="t2" x="400" y="318" text-anchor="middle">10,000</text>
<path class="grid" d="M560 40L560 300"/>
<text class="t2" x="560" y="318" text-anchor="middle">100,000</text>
<path class="axis" d="M80 300L560 300"/>
<path class="axis" d="M80 300L80 40"/>
<text class="t2" x="320" y="338" text-anchor="middle">block length n (bits)</text>
<text class="t2" x="40" y="28">rate</text>
<path class="axis dash" d="M80 68.8403L560 68.8403"/>
<text class="t2" x="88" y="60.8403">capacity 0.50</text>
<path class="s1" d="M80.0 218.2L84.8 213.4L89.6 208.9L94.4 204.5L99.2 200.2L104.0 196.0L108.8 192.0L113.6 188.1L118.4 184.3L123.2 180.6L128.0 177.1L132.8 173.6L137.6 170.3L142.4 167.0L147.2 163.9L152.0 160.9L156.8 157.9L161.6 155.1L166.4 152.3L171.2 149.6L176.0 147.0L180.8 144.5L185.6 142.1L190.4 139.7L195.2 137.4L200.0 135.2L204.8 133.1L209.6 131.0L214.4 129.0L219.2 127.0L224.0 125.1L228.8 123.3L233.6 121.5L238.4 119.8L243.2 118.1L248.0 116.5L252.8 115.0L257.6 113.5L262.4 112.0L267.2 110.6L272.0 109.2L276.8 107.9L281.6 106.6L286.4 105.4L291.2 104.2L296.0 103.0L300.8 101.9L305.6 100.8L310.4 99.8L315.2 98.7L320.0 97.7L324.8 96.8L329.6 95.9L334.4 95.0L339.2 94.1L344.0 93.3L348.8 92.5L353.6 91.7L358.4 90.9L363.2 90.2L368.0 89.5L372.8 88.8L377.6 88.1L382.4 87.5L387.2 86.9L392.0 86.3L396.8 85.7L401.6 85.1L406.4 84.6L411.2 84.1L416.0 83.5L420.8 83.1L425.6 82.6L430.4 82.1L435.2 81.7L440.0 81.2L444.8 80.8L449.6 80.4L454.4 80.0L459.2 79.7L464.0 79.3L468.8 79.0L473.6 78.6L478.4 78.3L483.2 78.0L488.0 77.7L492.8 77.4L497.6 77.1L502.4 76.8L507.2 76.5L512.0 76.3L516.8 76.0L521.6 75.8L526.4 75.6L531.2 75.3L536.0 75.1L540.8 74.9L545.6 74.7L550.4 74.5L555.2 74.3L560.0 74.1"/>
<path class="s2" d="M89.6 293.5L94.4 286.2L99.2 279.2L104.0 272.3L108.8 265.7L113.6 259.3L118.4 253.1L123.2 247.1L128.0 241.3L132.8 235.7L137.6 230.2L142.4 224.9L147.2 219.8L152.0 214.9L156.8 210.1L161.6 205.5L166.4 201.0L171.2 196.7L176.0 192.5L180.8 188.4L185.6 184.5L190.4 180.7L195.2 177.0L200.0 173.5L204.8 170.0L209.6 166.7L214.4 163.4L219.2 160.3L224.0 157.3L228.8 154.4L233.6 151.6L238.4 148.8L243.2 146.2L248.0 143.6L252.8 141.1L257.6 138.7L262.4 136.4L267.2 134.2L272.0 132.0L276.8 129.9L281.6 127.9L286.4 125.9L291.2 124.0L296.0 122.2L300.8 120.4L305.6 118.7L310.4 117.0L315.2 115.4L320.0 113.9L324.8 112.4L329.6 110.9L334.4 109.5L339.2 108.2L344.0 106.8L348.8 105.6L353.6 104.3L358.4 103.2L363.2 102.0L368.0 100.9L372.8 99.8L377.6 98.8L382.4 97.8L387.2 96.8L392.0 95.9L396.8 95.0L401.6 94.1L406.4 93.2L411.2 92.4L416.0 91.6L420.8 90.9L425.6 90.1L430.4 89.4L435.2 88.7L440.0 88.0L444.8 87.4L449.6 86.8L454.4 86.2L459.2 85.6L464.0 85.0L468.8 84.5L473.6 84.0L478.4 83.4L483.2 83.0L488.0 82.5L492.8 82.0L497.6 81.6L502.4 81.1L507.2 80.7L512.0 80.3L516.8 79.9L521.6 79.6L526.4 79.2L531.2 78.9L536.0 78.5L540.8 78.2L545.6 77.9L550.4 77.6L555.2 77.3L560.0 77.0"/>
<circle class="f1" cx="240" cy="119.248" r="5"/>
<text class="th" x="232" y="109.333" text-anchor="end">0.41</text>
<text class="t2" x="87.8749" y="142.844">block error 10⁻³</text>
<text class="t2" x="162.962" y="219.111">block error 10⁻⁶</text>
</svg>
<figcaption>The price of short blocks on a channel that flips 11% of bits (normal approximation with its ½ log <em>n</em> term). At 1,000 bits nearly a fifth of the capacity is out of reach, and closing the last few percent takes blocks of tens of thousands.</figcaption>
</figure>

Benchmarking modern short codes against this bound, rather than against $C$, is now standard.

## Error-Correcting Codes

Shannon's proof shows that good codes exist but gives no efficient decoder; a random code of length $n$ needs exponential-time decoding. Coding theory supplies **structured** codes with fast encoders and decoders. The simplest one, sending every bit three times and taking a majority vote, corrects one error per triple but runs at rate $1/3$, and longer repetition drives the rate to zero. Everything below is about doing better by making each redundant bit protect many data bits at once. The history splits into an *algebraic* era (distance guarantees, bounded-distance decoding) and a *modern* era (sparse graphs and iterative or successive decoding that operate near capacity).

```mermaid
timeline
    title Milestones in channel coding
    1948 : Shannon - capacity theorem
    1950 : Hamming codes
    1954 : Reed-Muller codes
    1955 : Convolutional codes (Elias)
    1960 : Reed-Solomon and BCH codes
    1962 : LDPC codes (Gallager), then largely forgotten
    1967 : Viterbi algorithm
    1993 : Turbo codes (Berrou, Glavieux, Thitimajshima)
    1996 : LDPC rediscovered (MacKay, Neal)
    2001 : Irregular LDPC within 0.0045 dB of capacity
    2009 : Polar codes (Arikan) - first explicit capacity-achieving family
    2018 : 5G NR adopts LDPC (data) and polar (control)
    2023 : Reed-Muller codes proved capacity-achieving on BMS channels
```

### Linear block codes

An $[n,k,d]$ **linear code** over $\mathbb{F}_q$ is a $k$-dimensional subspace of $\mathbb{F}_q^n$ with minimum Hamming distance $d$. It has rate $R = k/n$, a **generator matrix** $G$ ($\mathbf{c} = \mathbf{m}G$), and a **parity-check matrix** $H$ with $GH^\top = 0$, so every codeword satisfies $\mathbf{c}H^\top = 0$. For a linear code, $d$ equals the minimum weight of a nonzero codeword. A code detects up to $d-1$ errors, corrects up to $t = \lfloor (d-1)/2 \rfloor$ errors, or corrects up to $d-1$ erasures.

The fundamental bounds relate $n$, $k$, and $d$:

| Bound | Statement | Type | Codes meeting it |
|---|---|---|---|
| Singleton | $d \le n - k + 1$ | Upper | MDS codes (Reed–Solomon) |
| Hamming (sphere packing) | $q^k \sum_{i=0}^{t} \binom{n}{i}(q-1)^i \le q^n$ | Upper | Perfect codes: Hamming, Golay |
| Gilbert–Varshamov | Codes exist with $q^k \sum_{i=0}^{d-2}\binom{n-1}{i}(q-1)^i < q^n$ | Existence (lower) | Random linear codes |
| Plotkin, Elias–Bassalygo, LP (MRRW) | Tighter upper bounds at large $d/n$ | Upper | — |

For half a century the best asymptotic upper bound for binary codes was the linear-programming bound of McEliece, Rodemich, Rumsey and Welch (MRRW, 1977). In 2026 it was improved by an exponential factor at every relative distance strictly between 0 and $\tfrac12$, by OpenAI and concurrently, with a different method, by Alrabiah and Guruswami. A gap remains between these bounds and Gilbert–Varshamov, and whether the latter is asymptotically tight is still open.

### Hamming codes

The $[7,4,3]$ **Hamming code** corrects any single error. Its parity-check matrix lists the binary numbers 1 to 7 as columns, so the **syndrome** $\mathbf{s} = H\mathbf{r}^\top$ of a received word is zero for a codeword and otherwise spells out the position of the flipped bit. In practice: put parity bits at positions 1, 2 and 4, and let check $k$ cover every position whose binary form contains $k$. A flipped bit at position 5 = 4 + 1 breaks checks 4 and 1 and no other.

{% include lab.html id="hamming-code" title="Hamming code" caption="Flip a received bit and watch which circles fail: the failed checks add up to its position. Then flip a second bit. The decoder still finds a codeword one flip away, but the wrong one, and gives no warning. The overall parity bit fixes that: it cannot repair two errors but always notices them." %}

Hamming codes are **perfect**: radius-1 spheres around the 16 codewords tile $\mathbb{F}_2^7$ exactly. Extended with an overall parity bit they become the SEC-DED codes of ECC memory.

```python
import numpy as np

# Parity-check matrix of the [7,4] Hamming code: column j is j in binary (MSB on top)
H = np.array([
    [0, 0, 0, 1, 1, 1, 1],
    [0, 1, 1, 0, 0, 1, 1],
    [1, 0, 1, 0, 1, 0, 1],
])

def correct(r):
    """Correct up to one bit error in a length-7 received word."""
    s = H @ r % 2                               # syndrome
    pos = int("".join(map(str, s)), 2)          # 1-based error position, 0 = none
    if pos:
        r = r.copy()
        r[pos - 1] ^= 1
    return r
```

### Reed–Solomon codes

**Reed–Solomon (RS)** codes evaluate a message polynomial of degree less than $k$ at $n$ distinct points of $\mathbb{F}_q$ (typically $q = 256$, so symbols are bytes, and $n \le q$). Two distinct polynomials of degree less than $k$ agree on at most $k-1$ points, so codewords differ in at least $n-k+1$ positions: RS codes are **MDS**, meeting the Singleton bound. An RS code corrects $\lfloor (n-k)/2 \rfloor$ symbol errors or $n-k$ erasures, and because errors are counted per symbol, a burst that corrupts every bit of a byte costs one unit of the budget. Berlekamp–Massey or Euclidean decoding runs in polynomial time; Guruswami–Sudan **list decoding** corrects beyond half the distance (up to $n - \sqrt{nk}$ errors).

Applications: CDs and DVDs (cross-interleaved RS), QR codes, deep-space telemetry (concatenated with convolutional codes on Voyager), DSL, RAID-6, and **erasure-coded storage**, where an object is split into $k$ data and $n-k$ parity fragments and survives the loss of any $n-k$ disks or nodes. Large storage systems also use **locally repairable codes** (for example Azure's LRC) that trade a little of RS's optimality for cheaper single-node repair.

### LDPC codes

**Low-density parity-check (LDPC)** codes, introduced by Gallager in 1962 and rediscovered in the 1990s, are linear codes with a **sparse** parity-check matrix. Sparsity allows near-linear-time decoding by **belief propagation** (the sum–product algorithm) on the code's bipartite **Tanner graph**: variable nodes (bits) and check nodes (parity equations) exchange log-likelihood-ratio messages for a fixed number of iterations or until all checks are satisfied.

<figure class="fig">
<svg viewBox="0 0 720 244" role="img" aria-label="Tanner graph with three check nodes on top connected to six bit nodes below">
<path class="edge" d="M180 60L90 190"/>
<path class="edge" d="M180 60L198 190"/>
<path class="edge" d="M180 60L306 190"/>
<path class="edge" d="M360 60L198 190"/>
<path class="edge" d="M360 60L414 190"/>
<path class="edge" d="M360 60L522 190"/>
<path class="edge" d="M540 60L306 190"/>
<path class="edge" d="M540 60L522 190"/>
<path class="edge" d="M540 60L630 190"/>
<rect class="w2" x="162" y="42" width="36" height="36" rx="3"/>
<text x="180" y="66" text-anchor="middle">c₁</text>
<text class="t2" x="180" y="28" text-anchor="middle">v₁ + v₂ + v₃ = 0</text>
<rect class="w2" x="342" y="42" width="36" height="36" rx="3"/>
<text x="360" y="66" text-anchor="middle">c₂</text>
<text class="t2" x="360" y="28" text-anchor="middle">v₂ + v₄ + v₅ = 0</text>
<rect class="w2" x="522" y="42" width="36" height="36" rx="3"/>
<text x="540" y="66" text-anchor="middle">c₃</text>
<text class="t2" x="540" y="28" text-anchor="middle">v₃ + v₅ + v₆ = 0</text>
<circle class="w1" cx="90" cy="190" r="19"/>
<text x="90" y="195" text-anchor="middle">v₁</text>
<circle class="w1" cx="198" cy="190" r="19"/>
<text x="198" y="195" text-anchor="middle">v₂</text>
<circle class="w1" cx="306" cy="190" r="19"/>
<text x="306" y="195" text-anchor="middle">v₃</text>
<circle class="w1" cx="414" cy="190" r="19"/>
<text x="414" y="195" text-anchor="middle">v₄</text>
<circle class="w1" cx="522" cy="190" r="19"/>
<text x="522" y="195" text-anchor="middle">v₅</text>
<circle class="w1" cx="630" cy="190" r="19"/>
<text x="630" y="195" text-anchor="middle">v₆</text>
<text class="t2" x="26" y="64">checks</text>
<text class="t2" x="8" y="232">bits (received values enter here)</text>
</svg>
<figcaption>A toy Tanner graph. Belief propagation runs along the edges: each bit tells its checks how likely it is to be 1, each check tells each of its bits what the others imply, and the two rounds repeat. Real codes have thousands of nodes with only a few edges each.</figcaption>
</figure>

**Density evolution** (Richardson–Urbanke) tracks the distribution of messages in the large-$n$ limit and predicts a sharp noise **threshold** below which decoding succeeds with high probability. Optimized irregular degree distributions push that threshold to within a few thousandths of a dB of capacity on the AWGN channel (Chung et al., 2001). **Spatially coupled** LDPC codes go further: their belief-propagation threshold provably rises to the optimal (MAP) threshold, a phenomenon called *threshold saturation*. The practical challenges are the **error floor** (a flattening of the error curve at low error rates caused by small graph substructures called trapping sets) and hardware-friendly structure, typically obtained with quasi-cyclic constructions.

LDPC codes are used in Wi-Fi (802.11n onward, including Wi-Fi 6/7), the 5G NR data channels, DVB-S2/S2X, 10GBASE-T and faster Ethernet PHYs, and the read channels of NAND flash SSDs.

### Turbo, polar, and Reed–Muller codes

**Turbo codes** (1993) concatenate two convolutional encoders through an interleaver and decode iteratively by exchanging soft information between two BCJR decoders. They were the first practical codes within about 1 dB of capacity and were used in 3G/4G LTE data channels and deep-space links.

**Polar codes** (Arıkan, 2009) are the first explicit, provably capacity-achieving codes for binary-input symmetric memoryless channels with $O(n\log n)$ encoding and decoding. Recursively combining two copies of a channel and splitting them creates synthetic channels that **polarize**: as $n$ grows, a fraction $C$ of them become nearly noiseless and the rest nearly useless. 

<figure class="fig">
<svg viewBox="0 0 640 336" role="img" aria-label="Sorted capacities of synthetic channels for polar transforms of length 16, 256 and 65536, approaching a step function">
<path class="grid" d="M70 290L560 290"/>
<text class="t2" x="62" y="294" text-anchor="end">0</text>
<path class="grid" d="M70 165L560 165"/>
<text class="t2" x="62" y="169" text-anchor="end">0.5</text>
<path class="grid" d="M70 40L560 40"/>
<text class="t2" x="62" y="44" text-anchor="end">1</text>
<path class="grid" d="M70 40L70 290"/>
<text class="t2" x="70" y="308" text-anchor="middle">0</text>
<path class="grid" d="M192.5 40L192.5 290"/>
<text class="t2" x="192.5" y="308" text-anchor="middle">0.25</text>
<path class="grid" d="M315 40L315 290"/>
<text class="t2" x="315" y="308" text-anchor="middle">0.5</text>
<path class="grid" d="M437.5 40L437.5 290"/>
<text class="t2" x="437.5" y="308" text-anchor="middle">0.75</text>
<path class="grid" d="M560 40L560 290"/>
<text class="t2" x="560" y="308" text-anchor="middle">1</text>
<path class="axis" d="M70 290L560 290"/>
<path class="axis" d="M70 290L70 40"/>
<text class="t2" x="315" y="328" text-anchor="middle">synthetic channels, sorted from worst to best (fraction)</text>
<text class="t2" x="30" y="28">capacity of the channel</text>
<path class="axis dash" d="M70 165L560 165"/>
<path class="s1" d="M85.3 290.0L115.9 288.1L146.6 286.3L177.2 280.8L207.8 265.0L238.4 233.1L269.1 203.5L299.7 173.2L330.3 156.8L360.9 126.5L391.6 96.9L422.2 65.0L452.8 49.2L483.4 43.7L514.1 41.9L544.7 40.0"/>
<path class="s2" d="M71.0 290.0L74.8 290.0L76.7 290.0L80.5 290.0L82.4 290.0L86.3 290.0L90.1 290.0L92.0 290.0L95.8 290.0L97.8 290.0L101.6 290.0L105.4 290.0L107.3 290.0L111.2 290.0L113.1 290.0L116.9 290.0L120.7 290.0L122.6 290.0L126.5 290.0L128.4 290.0L132.2 290.0L134.1 290.0L137.9 290.0L141.8 290.0L143.7 290.0L147.5 290.0L149.4 290.0L153.3 290.0L157.1 290.0L159.0 290.0L162.8 290.0L164.7 290.0L168.6 290.0L172.4 290.0L174.3 290.0L178.1 290.0L180.1 290.0L183.9 289.9L187.7 289.9L189.6 289.9L193.5 289.8L195.4 289.8L199.2 289.8L203.0 289.6L204.9 289.6L208.8 289.4L210.7 289.3L214.5 289.1L216.4 288.9L220.3 288.4L224.1 287.3L226.0 287.3L229.8 286.9L231.7 286.8L235.6 286.0L239.4 284.9L241.3 284.3L245.1 280.8L247.1 280.5L250.9 275.9L254.7 273.6L256.6 273.3L260.4 270.6L262.4 267.7L266.2 262.4L270.0 255.7L271.9 255.2L275.8 247.0L277.7 245.6L281.5 239.2L285.3 237.4L287.2 234.3L291.1 220.0L293.0 218.7L296.8 208.8L300.6 203.4L302.6 200.0L306.4 185.5L308.3 178.5L312.1 175.7L316.0 162.9L317.9 154.3L321.7 151.5L323.6 144.5L327.4 130.0L329.4 126.6L333.2 121.2L337.0 111.3L338.9 110.0L342.8 95.7L344.7 92.6L348.5 90.8L352.3 84.4L354.2 83.0L358.1 74.8L360.0 74.3L363.8 67.6L367.6 62.3L369.6 59.4L373.4 56.7L375.3 56.4L379.1 54.1L382.9 49.5L384.9 49.2L388.7 45.7L390.6 45.1L394.4 44.0L398.3 43.2L400.2 43.1L404.0 42.7L405.9 42.7L409.7 41.6L411.7 41.3L415.5 40.9L419.3 40.7L421.2 40.6L425.1 40.4L427.0 40.4L430.8 40.2L434.6 40.2L436.5 40.2L440.4 40.1L442.3 40.1L446.1 40.1L449.9 40.0L451.9 40.0L455.7 40.0L457.6 40.0L461.4 40.0L465.3 40.0L467.2 40.0L471.0 40.0L472.9 40.0L476.7 40.0L480.6 40.0L482.5 40.0L486.3 40.0L488.2 40.0L492.1 40.0L495.9 40.0L497.8 40.0L501.6 40.0L503.5 40.0L507.4 40.0L511.2 40.0L513.1 40.0L516.9 40.0L518.8 40.0L522.7 40.0L524.6 40.0L528.4 40.0L532.2 40.0L534.2 40.0L538.0 40.0L539.9 40.0L543.7 40.0L547.6 40.0L549.5 40.0L553.3 40.0L555.2 40.0L559.0 40.0"/>
<path class="s3" d="M70.0 290.0L73.1 290.0L76.1 290.0L79.2 290.0L82.3 290.0L85.3 290.0L88.4 290.0L91.4 290.0L94.5 290.0L97.6 290.0L100.6 290.0L103.7 290.0L106.8 290.0L109.8 290.0L112.9 290.0L115.9 290.0L119.0 290.0L122.1 290.0L125.1 290.0L128.2 290.0L131.3 290.0L134.3 290.0L137.4 290.0L140.4 290.0L143.5 290.0L146.6 290.0L149.6 290.0L152.7 290.0L155.8 290.0L158.8 290.0L161.9 290.0L164.9 290.0L168.0 290.0L171.1 290.0L174.1 290.0L177.2 290.0L180.2 290.0L183.3 290.0L186.4 290.0L189.4 290.0L192.5 290.0L195.6 290.0L198.6 290.0L201.7 290.0L204.8 290.0L207.8 290.0L210.9 290.0L213.9 290.0L217.0 290.0L220.1 290.0L223.1 290.0L226.2 290.0L229.3 290.0L232.3 290.0L235.4 290.0L238.4 290.0L241.5 290.0L244.6 290.0L247.6 290.0L250.7 290.0L253.8 290.0L256.8 290.0L259.9 290.0L262.9 290.0L266.0 290.0L269.1 290.0L272.1 290.0L275.2 290.0L278.2 290.0L281.3 290.0L284.4 289.9L287.4 289.8L290.5 289.5L293.6 288.6L296.6 286.4L299.7 281.6L302.7 272.4L305.8 257.0L308.9 233.3L311.9 202.4L315.0 164.9L318.1 127.6L321.1 96.7L324.2 73.0L327.3 57.6L330.3 48.4L333.4 43.6L336.4 41.4L339.5 40.5L342.6 40.2L345.6 40.1L348.7 40.0L351.8 40.0L354.8 40.0L357.9 40.0L360.9 40.0L364.0 40.0L367.1 40.0L370.1 40.0L373.2 40.0L376.2 40.0L379.3 40.0L382.4 40.0L385.4 40.0L388.5 40.0L391.6 40.0L394.6 40.0L397.7 40.0L400.7 40.0L403.8 40.0L406.9 40.0L409.9 40.0L413.0 40.0L416.1 40.0L419.1 40.0L422.2 40.0L425.2 40.0L428.3 40.0L431.4 40.0L434.4 40.0L437.5 40.0L440.6 40.0L443.6 40.0L446.7 40.0L449.8 40.0L452.8 40.0L455.9 40.0L458.9 40.0L462.0 40.0L465.1 40.0L468.1 40.0L471.2 40.0L474.2 40.0L477.3 40.0L480.4 40.0L483.4 40.0L486.5 40.0L489.6 40.0L492.6 40.0L495.7 40.0L498.7 40.0L501.8 40.0L504.9 40.0L507.9 40.0L511.0 40.0L514.1 40.0L517.1 40.0L520.2 40.0L523.2 40.0L526.3 40.0L529.4 40.0L532.4 40.0L535.5 40.0L538.6 40.0L541.6 40.0L544.7 40.0L547.7 40.0L550.8 40.0L553.9 40.0L556.9 40.0L560.0 40.0"/>
<text class="t2" x="84.7" y="157">the raw channel: 0.5 for every use</text>
<text class="t2" x="462" y="80">n = 16</text>
<text class="t2" x="229.25" y="267.5">256</text>
<text class="t2" x="324.8" y="227.5">65,536</text>
</svg>
<figcaption>Polarization, computed exactly for a channel that erases half its bits. Each doubling step replaces a pair of equal channels by a worse one and a better one. The average never changes, but the middle empties out, until about half of the channels are perfect and half are useless.</figcaption>
</figure>

Information bits go on the good channels and known "frozen" bits on the bad ones. Plain successive-cancellation decoding is weak at short lengths; **CRC-aided successive-cancellation list decoding** (Tal–Vardy) makes polar codes competitive, and this is the form adopted for the 5G NR control channels.

**Reed–Muller (RM) codes** (1954) are among the oldest codes and are closely related to polar codes (both use the same Kronecker-power matrix, choosing rows differently). Whether they achieve capacity was open for decades. Kudekar et al. (2016) proved it for the erasure channel; Reeves and Pfister (2021) showed vanishing bit-error probability on binary memoryless symmetric (BMS) channels; and Abbe and Sandon (FOCS 2023) proved vanishing block-error probability, settling the question for BMS channels. Efficient decoding that matches this performance at long lengths remains an active research topic.

### Comparison

| Family | Structure | Guarantee | Decoder | Deployed in |
|---|---|---|---|---|
| Hamming / BCH | Algebraic, binary | Designed distance | Syndrome, Berlekamp–Massey | ECC DRAM, flash (older), teaching |
| Reed–Solomon | MDS over $\mathbb{F}_q$ | $d = n-k+1$ | Berlekamp–Massey, list decoding | QR, optical media, RAID-6, storage clusters |
| Convolutional | Shift-register trellis | Free distance | Viterbi | Legacy cellular, satellite, Wi-Fi (legacy rates) |
| Turbo | Parallel concatenated convolutional | Near capacity | Iterative BCJR | 3G/4G data, deep space |
| LDPC | Sparse parity-check graph | Near capacity (threshold) | Belief propagation | Wi-Fi, 5G data, DVB-S2, Ethernet, SSDs |
| Polar | Channel polarization | Achieves capacity (BMS) | SC list + CRC | 5G control channels |
| Reed–Muller | Evaluations of Boolean polynomials | Achieves capacity (BMS, 2023) | Recursive / list (research) | Research; historical deep space (Mariner 9) |

## Rate–Distortion Theory

Lossless compression stops at $H(X)$, and continuous sources cannot be described losslessly with finitely many bits at all. **Rate–distortion theory** asks: at average distortion at most $D$ under a per-symbol measure $d(x,\hat{x})$, what is the least rate needed?

> **Definition (Rate–Distortion Function).**
>
> $$R(D) = \min_{p(\hat{x} \mid x)\,:\,\mathbb{E}[d(X,\hat{X})] \le D} I(X;\hat{X}).$$
{: .key }

The **rate–distortion theorem** states that $R(D)$ is exactly the minimum achievable rate at distortion $D$, proved by a random-coding argument that mirrors the channel theorem. $R(D)$ is non-increasing and convex, and it is the *dual* of capacity: capacity maximizes mutual information over the input, rate–distortion minimizes it over the "test channel" from source to reconstruction. Blahut–Arimoto computes both.

Two closed forms:

- **Gaussian source, squared error.** For $X\sim\mathcal{N}(0,\sigma^2)$,

  $$R(D) = \max\!\left(0,\ \tfrac{1}{2}\log_2 \frac{\sigma^2}{D}\right).$$

  Each additional bit per sample divides the distortion by four (about 6.02 dB per bit), and for $D \ge \sigma^2$ the mean alone suffices. For a vector of independent Gaussians with different variances the optimal allocation is **reverse water-filling**: components with variance below a threshold get zero bits.

- **Bernoulli($p$) source, Hamming distortion** ($p \le \tfrac12$):

  $$R(D) = \max\!\big(0,\ H_b(p) - H_b(D)\big) \quad \text{for } 0 \le D \le p.$$

**Source–channel separation** combines the two halves: a source can be sent over a channel and reconstructed with distortion $D$ iff $R(D) \le C$ (per channel use, with matched symbol rates), and it loses nothing to design the source code and channel code separately. Separation can fail for multi-user networks and for finite blocklengths, which is one motivation for joint source–channel coding.

Every lossy codec is an engineering approximation of $R(D)$: transform coding (DCT in JPEG, MDCT in AAC and Opus) decorrelates the source so that reverse water-filling can be approximated by quantizing coefficients separately. **Learned (neural) image and video codecs**, trained end-to-end on a loss of the form $R + \lambda D$ with an entropy model driving an arithmetic coder, now outperform hand-designed codecs such as VVC intra coding in rate–distortion terms in research benchmarks, at much higher decoding cost. JPEG AI, the first standardized learning-based image codec, was completed by the JPEG committee in 2025. For perceptual quality, **rate–distortion–perception** theory (Blau and Michaeli, 2019) adds a constraint on the divergence between source and reconstruction distributions and shows that realism costs extra rate.

## Quantum Information Measures

Replace probability distributions by **density operators** $\rho$ (positive semidefinite, unit trace). Shannon entropy becomes the **von Neumann entropy**

$$S(\rho) = -\mathrm{Tr}\left(\rho \log_2 \rho\right) = -\sum_i \lambda_i \log_2 \lambda_i,$$

where $\lambda_i$ are the eigenvalues of $\rho$; for diagonal $\rho$ it reduces to Shannon entropy. Schumacher compression (1995) is the quantum source coding theorem: $n$ copies of a source with average state $\rho$ can be compressed into about $nS(\rho)$ qubits. Quantum mechanics also adds new behavior:

- **Negative conditional entropy.** Classically $H(X,Y) \ge H(X)$. For a maximally entangled pair of qubits, $S(\rho_{AB}) = 0$ while $S(\rho_A) = S(\rho_B) = 1$, so $S(A\mid B) = S(\rho_{AB}) - S(\rho_B) = -1$. Negative conditional entropy has an operational meaning in **state merging**: it counts entanglement gained rather than consumed.
- **Holevo bound.** The classical information accessible from an ensemble $\{p_i, \rho_i\}$ is at most $\chi = S\big(\sum_i p_i \rho_i\big) - \sum_i p_i S(\rho_i)$. Hence $n$ qubits convey at most $n$ classical bits despite their continuous parameters (or $2n$ with pre-shared entanglement, via superdense coding).
- **Strong subadditivity.** $S(\rho_{ABC}) + S(\rho_B) \le S(\rho_{AB}) + S(\rho_{BC})$ (Lieb–Ruskai, 1973), equivalent to non-negativity of quantum conditional mutual information, is the deepest general inequality of the theory.
- **Many capacities.** A quantum channel has distinct classical, private, and quantum capacities; the quantum capacity is not additive in general and needs regularization, and entanglement assistance changes the answer.

Quantum error correction transfers classical coding ideas to qubits. Stabilizer codes are built from pairs of classical codes (CSS construction), and **quantum LDPC codes** are the active frontier: IBM's bivariate-bicycle "gross" code, $[[144,12,12]]$, encodes 12 logical qubits in 144 data qubits (Bravyi et al., *Nature*, 2024), roughly an order of magnitude fewer physical qubits than a surface code of similar distance. Details, together with the threshold theorem, are on the [Quantum Algorithms Research](../quantum-algorithms-research/) page.

## References

1. Cover, T., & Thomas, J. (2006). *Elements of Information Theory*, 2nd ed. Wiley. The standard textbook.
2. MacKay, D. (2003). *Information Theory, Inference, and Learning Algorithms*. Cambridge University Press. Free online, and the best source of intuition.
3. Richardson, T., & Urbanke, R. (2008). *Modern Coding Theory*. Cambridge University Press.
4. Shannon, C. (1948). "A Mathematical Theory of Communication." *Bell System Technical Journal* 27.
5. Polyanskiy, Y., Poor, H. V., & Verdú, S. (2010). "Channel Coding Rate in the Finite Blocklength Regime." *IEEE Transactions on Information Theory* 56(5).
6. Arıkan, E. (2009). "Channel Polarization." *IEEE Transactions on Information Theory* 55(7).
7. Barg, A. (2026). "Comments on the recent improvements of the MRRW bounds." [arXiv:2609.01860](https://arxiv.org/abs/2609.01860).

## See also

- [AI Mathematics](../ai-mathematics/): learning as compression, and information-theoretic generalization bounds
- [Quantum Algorithms Research](../quantum-algorithms-research/): quantum error correction and fault tolerance
- [Cryptography](../cryptography/): perfect secrecy, min-entropy, and code-based post-quantum schemes
- [Networking](../../technology/networking/): checksums, CRCs and reliable transmission in practice
- [Statistical Mechanics](../../physics/statistical-mechanics/): Boltzmann and Gibbs entropy
