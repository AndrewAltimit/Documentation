---
layout: docs
title: "AI: Loss Functions & Objectives"
description: "What each training objective assumes, how hard it pulls on each example, and when to choose it, from regression and classification to contrastive, preference and generative losses."
permalink: /docs/technology/ai/loss-functions.html
---

A **loss function** turns "good" into a single number the model is trained to minimize. The choice decides what the model will predict when the data is ambiguous, which mistakes it works hardest to fix, and what it will ignore. Two questions tell you most of what you need about any loss: what does its minimizer estimate, and how does its gradient depend on the size of the error?

## Two Organizing Ideas

### Losses as Negative Log-Likelihoods

Suppose the model outputs not a number but a probability distribution $p_\theta(y \mid x)$. The natural fit is the one that makes the observed data most likely, which means minimizing

$$\mathcal{L}(\theta) = -\frac{1}{N}\sum_{i=1}^{N} \log p_\theta(y_i \mid x_i).$$

Nearly every standard loss is this formula with a particular distribution filled in:

| Assumed noise | Resulting loss | What the model predicts |
|------------------------------|----------------|--------------------|
| Gaussian, fixed variance | Squared error | Conditional mean |
| Laplace | Absolute error | Conditional median |
| Asymmetric Laplace | Quantile (pinball) loss | Conditional quantile |
| Gaussian, predicted variance | $\tfrac{1}{2}\log\sigma^2 + \tfrac{(y-\mu)^2}{2\sigma^2}$ | Mean and uncertainty |
| Bernoulli | Binary cross-entropy | Probability of the positive class |
| Categorical | Cross-entropy | Probability of each class |

For example, the Gaussian density contains $\exp(-(y-\mu)^2/2\sigma^2)$. Its negative logarithm is a squared error plus a constant. Choosing a loss is therefore choosing what you believe about the noise. Squared error says large errors are so rare that one is worth bending the whole fit for. Absolute error says they happen.

### Surrogate Loss vs. Task Metric

The number you report (accuracy, overlap, ranking quality) usually cannot be trained on. It is a step function of the weights: a tiny change leaves it exactly the same, so its gradient is zero almost everywhere. Training uses a smooth **surrogate** instead.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 290" role="img" aria-label="Classification surrogate losses, and gradient size against logit">
<text x="20" y="22" class="th">Surrogates bound the 0–1 error</text>
<text x="370" y="22" class="th">Gradient size on the logit</text>
<path class="grid" d="M50 240L340 240"/>
<text x="43" y="244" class="t2" text-anchor="end">0</text>
<path class="grid" d="M50 192.4L340 192.4"/>
<text x="43" y="196.4" class="t2" text-anchor="end">1</text>
<path class="grid" d="M50 144.8L340 144.8"/>
<text x="43" y="148.8" class="t2" text-anchor="end">2</text>
<path class="grid" d="M50 97.1L340 97.1"/>
<text x="43" y="101.1" class="t2" text-anchor="end">3</text>
<path class="grid" d="M50 49.5L340 49.5"/>
<text x="43" y="53.5" class="t2" text-anchor="end">4</text>
<text x="50" y="257" class="t2" text-anchor="middle">−3</text>
<text x="98.3" y="257" class="t2" text-anchor="middle">−2</text>
<text x="146.7" y="257" class="t2" text-anchor="middle">−1</text>
<text x="195" y="257" class="t2" text-anchor="middle">0</text>
<text x="243.3" y="257" class="t2" text-anchor="middle">1</text>
<text x="291.7" y="257" class="t2" text-anchor="middle">2</text>
<text x="340" y="257" class="t2" text-anchor="middle">3</text>
<path class="axis" d="M50 40V240H340"/>
<text x="195" y="277" class="t2" text-anchor="middle">margin y·s</text>
<path class="edge" d="M50.0 192.4H195.0V240.0H340.0"/>
<path class="s1" d="M50 49.5L243.3 240L340 240"/>
<path class="s2" d="M54.8 40L59.7 43.6L64.5 50L69.3 56.5L74.2 62.8L79 69.2L83.8 75.4L88.7 81.6L93.5 87.8L98.3 93.9L103.2 99.9L108 105.8L112.8 111.7L117.7 117.4L122.5 123.1L127.3 128.7L132.2 134.1L137 139.5L141.8 144.7L146.7 149.8L151.5 154.7L156.3 159.5L161.2 164.2L166 168.7L170.8 173.1L175.7 177.3L180.5 181.3L185.3 185.2L190.2 188.9L195 192.4L199.8 195.7L204.7 198.9L209.5 201.9L214.3 204.8L219.2 207.4L224 209.9L228.8 212.3L233.7 214.5L238.5 216.6L243.3 218.5L248.2 220.3L253 221.9L257.8 223.4L262.7 224.9L267.5 226.2L272.3 227.4L277.2 228.5L282 229.5L286.8 230.4L291.7 231.3L296.5 232.1L301.3 232.8L306.2 233.4L311 234L315.8 234.6L320.7 235.1L325.5 235.5L330.3 235.9L335.2 236.3L340 236.7"/>
<text x="54.8" y="209.4">0–1 error</text>
<path class="s1" d="M210 59h26"/><text x="243" y="64">hinge</text>
<path class="s2" d="M210 81h26"/><text x="243" y="86">log loss (base 2)</text>
<path class="grid" d="M400 240L690 240"/>
<text x="393" y="244" class="t2" text-anchor="end">0</text>
<path class="grid" d="M400 144.8L690 144.8"/>
<text x="393" y="148.8" class="t2" text-anchor="end">0.5</text>
<path class="grid" d="M400 49.5L690 49.5"/>
<text x="393" y="53.5" class="t2" text-anchor="end">1</text>
<text x="400" y="257" class="t2" text-anchor="middle">−8</text>
<text x="472.5" y="257" class="t2" text-anchor="middle">−4</text>
<text x="545" y="257" class="t2" text-anchor="middle">0</text>
<text x="617.5" y="257" class="t2" text-anchor="middle">4</text>
<text x="690" y="257" class="t2" text-anchor="middle">8</text>
<path class="axis" d="M400 40V240H690"/>
<text x="545" y="277" class="t2" text-anchor="middle">logit of the true class</text>
<path class="s2" d="M400 49.6L403.6 49.6L407.2 49.6L410.9 49.6L414.5 49.7L418.1 49.7L421.8 49.7L425.4 49.8L429 49.8L432.6 49.9L436.2 50L439.9 50.1L443.5 50.2L447.1 50.4L450.8 50.6L454.4 50.8L458 51.1L461.6 51.4L465.2 51.8L468.9 52.3L472.5 52.9L476.1 53.7L479.8 54.6L483.4 55.7L487 57L490.6 58.6L494.2 60.4L497.9 62.7L501.5 65.4L505.1 68.5L508.8 72.2L512.4 76.5L516 81.5L519.6 87.2L523.2 93.6L526.9 100.8L530.5 108.6L534.1 117L537.8 126L541.4 135.3L545 144.8L548.6 154.3L552.2 163.6L555.9 172.5L559.5 180.9L563.1 188.8L566.8 195.9L570.4 202.3L574 208L577.6 213L581.2 217.3L584.9 221L588.5 224.2L592.1 226.8L595.8 229.1L599.4 231L603 232.5L606.6 233.8L610.2 234.9L613.9 235.8L617.5 236.6L621.1 237.2L624.8 237.7L628.4 238.1L632 238.4L635.6 238.7L639.2 239L642.9 239.1L646.5 239.3L650.1 239.4L653.8 239.5L657.4 239.6L661 239.7L664.6 239.7L668.2 239.8L671.9 239.8L675.5 239.9L679.1 239.9L682.8 239.9L686.4 239.9L690 239.9"/>
<path class="s4" d="M400 239.9L403.6 239.8L407.2 239.8L410.9 239.8L414.5 239.7L418.1 239.7L421.8 239.6L425.4 239.5L429 239.4L432.6 239.2L436.2 239.1L439.9 238.9L443.5 238.6L447.1 238.3L450.8 237.9L454.4 237.5L458 236.9L461.6 236.3L465.2 235.5L468.9 234.5L472.5 233.4L476.1 232L479.8 230.4L483.4 228.5L487 226.2L490.6 223.6L494.2 220.6L497.9 217.2L501.5 213.4L505.1 209.2L508.8 204.8L512.4 200.2L516 195.7L519.6 191.5L523.2 187.9L526.9 185.2L530.5 183.8L534.1 183.7L537.8 185.2L541.4 188.2L545 192.4L548.6 197.6L552.2 203.3L555.9 209.1L559.5 214.7L563.1 219.9L566.8 224.3L570.4 228L574 231.1L577.6 233.4L581.2 235.2L584.9 236.6L588.5 237.6L592.1 238.3L595.8 238.8L599.4 239.2L603 239.4L606.6 239.6L610.2 239.7L613.9 239.8L617.5 239.9L621.1 239.9L624.8 239.9L628.4 240L632 240L635.6 240L639.2 240L642.9 240L646.5 240L650.1 240L653.8 240L657.4 240L661 240L664.6 240L668.2 240L671.9 240L675.5 240L679.1 240L682.8 240L686.4 240L690 240"/>
<path class="s2" d="M565 59h26"/><text x="598" y="64">cross-entropy</text>
<path class="s4" d="M565 81h26"/><text x="598" y="86">squared error</text>
</svg>
<figcaption>Left: accuracy is a step, with no slope to follow; hinge and log loss sit above it and have one. Right: a sigmoid output that is badly wrong (far left) gets a full-size gradient from cross-entropy and almost none from squared error, so it stays wrong.</figcaption>
</figure>

A good surrogate is *consistent* with the metric: driving it to its minimum also drives the metric to its best value. Away from the minimum the two can disagree. A classifier's validation loss can rise while its accuracy still improves, because a few confident mistakes cost a lot in log loss and one unit each in accuracy.

## Regression Losses

<figure class="fig fig--wide">
<svg viewBox="0 0 720 322" role="img" aria-label="Squared, absolute and Huber losses and their derivatives">
<text x="20" y="22" class="th">Loss</text>
<text x="370" y="22" class="th">Derivative: how hard the point pulls</text>
<path class="grid" d="M50 240L340 240"/>
<text x="43" y="244" class="t2" text-anchor="end">0</text>
<path class="grid" d="M50 195.6L340 195.6"/>
<text x="43" y="199.6" class="t2" text-anchor="end">1</text>
<path class="grid" d="M50 151.1L340 151.1"/>
<text x="43" y="155.1" class="t2" text-anchor="end">2</text>
<path class="grid" d="M50 106.7L340 106.7"/>
<text x="43" y="110.7" class="t2" text-anchor="end">3</text>
<path class="grid" d="M50 62.2L340 62.2"/>
<text x="43" y="66.2" class="t2" text-anchor="end">4</text>
<text x="50" y="257" class="t2" text-anchor="middle">−3</text>
<text x="98.3" y="257" class="t2" text-anchor="middle">−2</text>
<text x="146.7" y="257" class="t2" text-anchor="middle">−1</text>
<text x="195" y="257" class="t2" text-anchor="middle">0</text>
<text x="243.3" y="257" class="t2" text-anchor="middle">1</text>
<text x="291.7" y="257" class="t2" text-anchor="middle">2</text>
<text x="340" y="257" class="t2" text-anchor="middle">3</text>
<path class="axis" d="M50 40V240H340"/>
<text x="195" y="277" class="t2" text-anchor="middle">residual r = y − ŷ</text>
<path class="s1" d="M50 40L54.8 53.1L59.7 65.8L64.5 78L69.3 89.8L74.2 101.1L79 112L83.8 122.4L88.7 132.4L93.5 142L98.3 151.1L103.2 159.8L108 168L112.8 175.8L117.7 183.1L122.5 190L127.3 196.4L132.2 202.4L137 208L141.8 213.1L146.7 217.8L151.5 222L156.3 225.8L161.2 229.1L166 232L170.8 234.4L175.7 236.4L180.5 238L185.3 239.1L190.2 239.8L195 240L199.8 239.8L204.7 239.1L209.5 238L214.3 236.4L219.2 234.4L224 232L228.8 229.1L233.7 225.8L238.5 222L243.3 217.8L248.2 213.1L253 208L257.8 202.4L262.7 196.4L267.5 190L272.3 183.1L277.2 175.8L282 168L286.8 159.8L291.7 151.1L296.5 142L301.3 132.4L306.2 122.4L311 112L315.8 101.1L320.7 89.8L325.5 78L330.3 65.8L335.2 53.1L340 40"/>
<path class="s2" d="M50 106.7L195 240L340 106.7"/>
<path class="s3" d="M50 128.9L54.8 133.3L59.7 137.8L64.5 142.2L69.3 146.7L74.2 151.1L79 155.6L83.8 160L88.7 164.4L93.5 168.9L98.3 173.3L103.2 177.8L108 182.2L112.8 186.7L117.7 191.1L122.5 195.6L127.3 200L132.2 204.4L137 208.9L141.8 213.3L146.7 217.8L151.5 222L156.3 225.8L161.2 229.1L166 232L170.8 234.4L175.7 236.4L180.5 238L185.3 239.1L190.2 239.8L195 240L199.8 239.8L204.7 239.1L209.5 238L214.3 236.4L219.2 234.4L224 232L228.8 229.1L233.7 225.8L238.5 222L243.3 217.8L248.2 213.3L253 208.9L257.8 204.4L262.7 200L267.5 195.6L272.3 191.1L277.2 186.7L282 182.2L286.8 177.8L291.7 173.3L296.5 168.9L301.3 164.4L306.2 160L311 155.6L315.8 151.1L320.7 146.7L325.5 142.2L330.3 137.8L335.2 133.3L340 128.9"/>
<path class="s1" d="M110 305h26"/><text x="143" y="310">squared, ½r²</text>
<path class="s2" d="M300 305h26"/><text x="333" y="310">absolute, |r|</text>
<path class="s3" d="M480 305h26"/><text x="513" y="310">Huber, δ = 1</text>
<path class="grid" d="M400 240L690 240"/>
<text x="393" y="244" class="t2" text-anchor="end">−3</text>
<path class="grid" d="M400 206.7L690 206.7"/>
<text x="393" y="210.7" class="t2" text-anchor="end">−2</text>
<path class="grid" d="M400 173.3L690 173.3"/>
<text x="393" y="177.3" class="t2" text-anchor="end">−1</text>
<path class="grid" d="M400 140L690 140"/>
<text x="393" y="144" class="t2" text-anchor="end">0</text>
<path class="grid" d="M400 106.7L690 106.7"/>
<text x="393" y="110.7" class="t2" text-anchor="end">1</text>
<path class="grid" d="M400 73.3L690 73.3"/>
<text x="393" y="77.3" class="t2" text-anchor="end">2</text>
<path class="grid" d="M400 40L690 40"/>
<text x="393" y="44" class="t2" text-anchor="end">3</text>
<text x="400" y="257" class="t2" text-anchor="middle">−3</text>
<text x="448.3" y="257" class="t2" text-anchor="middle">−2</text>
<text x="496.7" y="257" class="t2" text-anchor="middle">−1</text>
<text x="545" y="257" class="t2" text-anchor="middle">0</text>
<text x="593.3" y="257" class="t2" text-anchor="middle">1</text>
<text x="641.7" y="257" class="t2" text-anchor="middle">2</text>
<text x="690" y="257" class="t2" text-anchor="middle">3</text>
<path class="axis" d="M400 40V240H690"/>
<text x="545" y="277" class="t2" text-anchor="middle">residual r = y − ŷ</text>
<path class="s1" d="M400 240L690 40"/>
<path class="s2" d="M400 174.3L545 174.3L545 105.7L690 105.7"/>
<path class="s3" d="M400 172.3L498.1 172.3L591.9 107.7L690 107.7"/>
</svg>
<figcaption>The right panel explains the left. Under squared error a residual of 3 pulls three times as hard as a residual of 1. Under absolute error every point pulls equally, however close it is. Huber follows the first rule for small residuals and the second for large ones.</figcaption>
</figure>

### Mean Squared Error (L2)

$$\mathcal{L}_{\text{MSE}} = \frac{1}{N}\sum_{i=1}^{N}\left(y_i - \hat{y}_i\right)^2$$

The gradient is proportional to the residual, so the worst-fitted points dominate. That makes squared error smooth and quick to converge, and it makes the fit hostage to outliers. Its minimizer is the conditional **mean**. For values 1, 2, 3 and 100 the best constant prediction is 26.5, which resembles none of them.

### Mean Absolute Error (L1)

$$\mathcal{L}_{\text{MAE}} = \frac{1}{N}\sum_{i=1}^{N}\left|y_i - \hat{y}_i\right|$$

Every point pulls with the same force, whatever its distance. The minimizer is the **median**: for 1, 2, 3 and 100 anything between 2 and 3, and it would not change if the 100 became a million. The cost shows up at the end of training. The gradient does not shrink as the error does, so with a constant learning rate the prediction rattles around the answer.

### Huber (Smooth L1)

Huber loss is squared error for small residuals and absolute error for large ones:

$$\mathcal{L}_{\delta}(r) =
\begin{cases}
\tfrac{1}{2}\, r^2 & \text{if } |r| \le \delta, \\[4pt]
\delta\left(|r| - \tfrac{1}{2}\delta\right) & \text{if } |r| > \delta.
\end{cases}$$

The threshold $\delta$ is the size at which you stop trusting a residual, so it should be set in units of the target's normal scatter. *Smooth L1* is the same curve divided by $\delta$. It is a common box-regression loss in object detectors, and Huber loss is the usual choice for the temporal-difference error in deep Q-learning.

{% include lab.html id="robust-fit" title="One outlier, three losses" caption="Ten points follow the grey line; the eleventh is bad. Drag it up and down. The squared-error fit follows it all the way, while the absolute-error fit stops caring once the point is on the other side. The right panel shows why: it plots the pull of each point, with the last point you dragged drawn large. Robust does not mean immune, though: drag the points on either side of it down as well, and with the third bad point the absolute-error fit gives way too." %}

### Log-Cosh and Quantile Loss

- **Log-cosh**, $\log\cosh(\hat{y} - y)$, behaves like $r^2/2$ near zero and like $\lvert r\rvert - \log 2$ far away. It is a Huber loss with no corner in its derivative, which suits methods that use second derivatives, such as gradient boosting.
- **Quantile (pinball) loss** charges different prices for being too low and too high:

$$\mathcal{L}_{\tau}(r) = \max\left(\tau\, r,\ (\tau - 1)\, r\right), \qquad r = y - \hat{y}.$$

With $\tau = 0.9$, predicting too low costs nine times as much as predicting too high by the same amount. The model responds by predicting a level that the target stays under 90% of the time. Training for 0.1, 0.5 and 0.9 together gives a forecast with an 80% interval.

| Loss | Sensitivity to outliers | Smooth at 0 | Estimates |
|------|--------------------|-------------|-----------|
| Squared (L2) | High | Yes | Mean |
| Absolute (L1) | Low | No | Median |
| Huber | Set by $\delta$ | Yes | Between mean and median |
| Log-cosh | Low | Yes | Between mean and median |
| Quantile | Low | No | Quantile $\tau$ |
| Gaussian with predicted variance | Points can be excused as noisy | Yes | Mean and variance |

## Classification Losses

### Cross-Entropy

For $K$ classes the network produces scores (**logits**) $z_k$, and the softmax turns them into probabilities $\hat{p}_k = e^{z_k}/\sum_j e^{z_j}$. If the true class is $c$, the loss is

$$\mathcal{L}_{\text{CE}} = -\sum_{k=1}^{K} y_k \log \hat{p}_k = -\log \hat{p}_{c}.$$

Read it as surprise. Giving the right answer probability 0.9 costs 0.11, giving it 0.5 costs 0.69, and giving it 0.01 costs 4.6. A model that knows nothing about 1,000 classes scores $\log 1000 = 6.9$, a useful check on the first training step.

With two classes and a sigmoid output this becomes binary cross-entropy:

$$\mathcal{L}_{\text{BCE}} = -\left[\, y \log \hat{p} + (1-y)\log(1-\hat{p})\,\right].$$

When several labels can be true at once, use one binary loss per label, not a softmax.

Cross-entropy owes much of its success to its gradient. The softmax and the logarithm cancel, leaving

$$\frac{\partial \mathcal{L}_{\text{CE}}}{\partial z_k} = \hat{p}_k - y_k,$$

predicted minus true. A confidently wrong model gets a gradient close to its maximum. Under squared error on the same probabilities, a logit of $-6$ for the true class gives a gradient of 0.005, two hundred times smaller (right panel [above](#surrogate-loss-vs-task-metric)).

Cross-entropy is also a **proper scoring rule**: the expected loss is lowest when the model reports the true probabilities. This is why its outputs can be read as confidences at all, although large networks trained on it still tend to be overconfident and are often recalibrated on held-out data.

### Label Smoothing

A one-hot target is reached only by infinite logits, so the model never stops growing them. **Label smoothing** (Szegedy et al., 2016) asks for slightly less than certainty:

$$y_k^{\text{LS}} = (1-\epsilon)\, y_k + \frac{\epsilon}{K}.$$

With $\epsilon = 0.1$ and 1,000 classes the target is 0.9001 for the true class and 0.0001 for the others, and the best logit gap is finite: $\log 9001 = 9.1$. Accuracy usually improves a little. The cost is that the model stops distinguishing which wrong answers are nearly right, which makes it a poorer teacher for distillation ([Müller et al., 2019](https://arxiv.org/abs/1906.02629)).

### Focal Loss

An object detector may score a hundred thousand candidate boxes per image, nearly all of them background. Each easy box costs almost nothing, but there are so many that they drown the rest. **Focal loss** ([Lin et al., 2017](https://arxiv.org/abs/1708.02002)) turns down the ones already handled. With $p_t$ the probability given to the true class:

$$\mathcal{L}_{\text{focal}} = -\alpha_t\,(1 - p_t)^{\gamma}\,\log p_t.$$

<figure class="fig fig--small">
<svg viewBox="0 0 720 312" role="img" aria-label="Focal loss for four values of gamma">
<path class="grid" d="M60 264L620 264"/>
<text x="53" y="268" class="t2" text-anchor="end">0</text>
<path class="grid" d="M60 209.2L620 209.2"/>
<text x="53" y="213.2" class="t2" text-anchor="end">1</text>
<path class="grid" d="M60 154.5L620 154.5"/>
<text x="53" y="158.5" class="t2" text-anchor="end">2</text>
<path class="grid" d="M60 99.7L620 99.7"/>
<text x="53" y="103.7" class="t2" text-anchor="end">3</text>
<path class="grid" d="M60 45L620 45"/>
<text x="53" y="49" class="t2" text-anchor="end">4</text>
<text x="60" y="281" class="t2" text-anchor="middle">0</text>
<text x="172" y="281" class="t2" text-anchor="middle">0.2</text>
<text x="284" y="281" class="t2" text-anchor="middle">0.4</text>
<text x="396" y="281" class="t2" text-anchor="middle">0.6</text>
<text x="508" y="281" class="t2" text-anchor="middle">0.8</text>
<text x="620" y="281" class="t2" text-anchor="middle">1</text>
<path class="axis" d="M60 34V264H620"/>
<text x="340" y="301" class="t2" text-anchor="middle">predicted probability of the true class</text>
<text x="30" y="23" class="t2">loss</text>
<path class="s1" d="M71.2 49.8L82.4 87.7L93.6 109.9L104.8 125.7L116 137.9L127.2 147.9L138.4 156.3L149.6 163.6L160.8 170.1L172 175.9L183.2 181.1L194.4 185.8L205.6 190.2L216.8 194.3L228 198.1L239.2 201.6L250.4 204.9L261.6 208.1L272.8 211L284 213.8L295.2 216.5L306.4 219L317.6 221.5L328.8 223.8L340 226L351.2 228.2L362.4 230.3L373.6 232.2L384.8 234.2L396 236L407.2 237.8L418.4 239.6L429.6 241.2L440.8 242.9L452 244.5L463.2 246L474.4 247.5L485.6 249L496.8 250.4L508 251.8L519.2 253.1L530.4 254.5L541.6 255.7L552.8 257L564 258.2L575.2 259.4L586.4 260.6L597.6 261.8L608.8 262.9L620 264"/>
<path class="s2" d="M71.2 54.1L82.4 94.8L93.6 119.2L104.8 136.8L116 150.5L127.2 161.8L138.4 171.4L149.6 179.7L160.8 187L172 193.5L183.2 199.3L194.4 204.6L205.6 209.4L216.8 213.8L228 217.8L239.2 221.6L250.4 225L261.6 228.2L272.8 231.1L284 233.9L295.2 236.4L306.4 238.8L317.6 241L328.8 243.1L340 245L351.2 246.8L362.4 248.5L373.6 250L384.8 251.5L396 252.8L407.2 254.1L418.4 255.2L429.6 256.3L440.8 257.2L452 258.1L463.2 259L474.4 259.7L485.6 260.4L496.8 261L508 261.6L519.2 262L530.4 262.5L541.6 262.8L552.8 263.2L564 263.4L575.2 263.6L586.4 263.8L597.6 263.9L608.8 264L620 264"/>
<path class="s3" d="M71.2 58.3L82.4 101.5L93.6 127.9L104.8 146.9L116 161.9L127.2 174.1L138.4 184.4L149.6 193.2L160.8 200.9L172 207.6L183.2 213.6L194.4 218.9L205.6 223.6L216.8 227.9L228 231.7L239.2 235.1L250.4 238.3L261.6 241.1L272.8 243.6L284 245.9L295.2 248L306.4 249.9L317.6 251.6L328.8 253.1L340 254.5L351.2 255.7L362.4 256.9L373.6 257.9L384.8 258.7L396 259.5L407.2 260.2L418.4 260.8L429.6 261.4L440.8 261.8L452 262.2L463.2 262.6L474.4 262.9L485.6 263.1L496.8 263.3L508 263.5L519.2 263.6L530.4 263.8L541.6 263.8L552.8 263.9L564 263.9L575.2 264L586.4 264L597.6 264L608.8 264L620 264"/>
<path class="s4" d="M71.2 70.4L82.4 120.3L93.6 150.9L104.8 172.8L116 189.5L127.2 202.7L138.4 213.4L149.6 222L160.8 229.2L172 235.1L183.2 240.1L194.4 244.2L205.6 247.6L216.8 250.5L228 252.9L239.2 254.9L250.4 256.6L261.6 258L272.8 259.1L284 260.1L295.2 260.9L306.4 261.5L317.6 262L328.8 262.5L340 262.8L351.2 263.1L362.4 263.3L373.6 263.5L384.8 263.6L396 263.7L407.2 263.8L418.4 263.9L429.6 263.9L440.8 263.9L452 264L463.2 264L474.4 264L485.6 264L496.8 264L508 264L519.2 264L530.4 264L541.6 264L552.8 264L564 264L575.2 264L586.4 264L597.6 264L608.8 264L620 264"/>
<path class="s1" d="M400 59h26"/><text x="433" y="64">γ = 0 (cross-entropy)</text>
<path class="s2" d="M400 83h26"/><text x="433" y="88">γ = 1</text>
<path class="s3" d="M400 107h26"/><text x="433" y="112">γ = 2</text>
<path class="s4" d="M400 131h26"/><text x="433" y="136">γ = 5</text>
</svg>
<figcaption>Raising γ flattens the right side, where examples are already classified confidently, and changes the left side much less.</figcaption>
</figure>

Take 100,000 easy boxes at $p_t = 0.99$ and 100 hard ones at $p_t = 0.3$ (ignoring $\alpha_t$):

| | Easy boxes, total | Hard boxes, total |
|---|---|---|
| Cross-entropy | 1,005 | 120 |
| Focal, $\gamma = 2$ | 0.1 | 59 |

Under cross-entropy, 89% of the loss comes from boxes the model already gets right. Under focal loss almost none does.

### Hinge Loss

The loss of support vector machines, for labels $y \in \{-1, +1\}$ and a score $s$:

$$\mathcal{L}_{\text{hinge}} = \max\left(0,\ 1 - y\,s\right).$$

It is exactly zero once a point is correct with a margin of 1, so confidently correct points stop influencing the model. What remains is a boundary held up by a few support vectors. The scores are not probabilities. In deep learning it survives mainly in the discriminators of GANs.

### Segmentation Overlap Losses

If a tumour covers 1% of a scan, predicting "healthy" everywhere is 99% accurate per pixel. The **Dice loss** scores overlap instead, between predicted probabilities $p_i$ and the true mask $g_i$:

$$\mathcal{L}_{\text{Dice}} = 1 - \frac{2\sum_i p_i g_i + s}{\sum_i p_i + \sum_i g_i + s},$$

with a small constant $s$ to keep empty masks from dividing by zero. The empty prediction now scores nearly the worst value, 1. Correctly labelled background appears nowhere in the formula. Because one ratio covers the whole region its gradients are noisy for small objects, so the usual default is Dice plus cross-entropy. **Lovász-softmax** optimizes intersection over union in a similar spirit.

## Metric Learning: Contrastive, Triplet, and InfoNCE

These losses train an **embedding**: a space where similar things are close. They judge distances between examples, not predictions, and lie behind face recognition, semantic search and self-supervised pretraining. They differ mainly in how many examples they compare at once.

### Contrastive (Pairwise) Loss

Two at a time. With $Y = 1$ for a similar pair, 0 otherwise, and distance $D = \lVert z_i - z_j \rVert_2$:

$$\mathcal{L}_{\text{contrastive}} = Y\, D^2 + (1 - Y)\,\max\left(0,\ m - D\right)^2.$$

Similar pairs attract. Dissimilar pairs repel, but only until they are a margin $m$ apart. Without that limit the model could lower the loss forever by pushing everything outward.

### Triplet Loss

Three at a time: an anchor $a$, a positive $p$ and a negative $n$.

$$\mathcal{L}_{\text{triplet}} = \max\left(0,\ \lVert z_a - z_p \rVert^2 - \lVert z_a - z_n \rVert^2 + m\right).$$

Only relative distance counts, so a loose cluster is allowed to stay loose. FaceNet (2015) made it popular. The difficulty is finding useful triplets: after a little training most random ones already satisfy the margin and give no gradient, so the pipeline has to search for hard ones.

### InfoNCE

Many at a time. **InfoNCE** (van den Oord et al., 2018) hides the positive among many negatives and asks the model to pick it out. It is ordinary cross-entropy over similarities:

$$\mathcal{L}_{\text{InfoNCE}} = -\log \frac{\exp\left(\mathrm{sim}(z, z^{+})/\tau\right)}{\exp\left(\mathrm{sim}(z, z^{+})/\tau\right) + \sum_{k}\exp\left(\mathrm{sim}(z, z^{-}_k)/\tau\right)}.$$

The temperature $\tau$ decides which negatives matter. Take a positive at similarity 0.8 and negatives at 0.7, 0.3 and 0:

| $\tau$ | Probability of the positive | Share of the push that goes to the hardest negative |
|---|---|---|
| 1 | 0.34 | 46% |
| 0.1 | 0.73 | 98% |
| 0.05 | 0.88 | 99.97% |

A low temperature does the job of hard-negative mining. Too low, and the model spends its effort on "negatives" that are really unlabelled positives.

Minimizing InfoNCE maximizes a lower bound on the mutual information between the two views. With $K$ negatives the bound cannot exceed $\log(K + 1)$, which is one argument for many negatives; MoCo keeps a queue of them, and CLIP used batches of 32,768. **SigLIP** replaces the softmax with a yes/no question per pair, which removes the need for one normalization across all devices. [Deep Learning Architectures](deep-learning-architectures.html#clip) works through the CLIP matrix.

## Ranking Losses

In search and recommendation only the order counts. A model that scores the best result 0.2 and the others 0.1 is perfect.

- **Pairwise (RankNet).** For an item $i$ that should be above $j$, treat $\sigma(s_i - s_j)$ as the probability of getting the order right and minimize $\log\left(1 + e^{-(s_i - s_j)}\right)$.
- **Weighted by position (LambdaRank, LambdaMART).** Swapping ranks 1 and 2 hurts users more than swapping 101 and 102. LambdaRank multiplies each pair's gradient by the change in NDCG that the swap would cause. LambdaMART, the same idea with boosted trees, is still a strong baseline.
- **Listwise (ListNet, softmax).** Treat the scores of a whole list as logits and apply cross-entropy. With one positive and sampled negatives this is InfoNCE again, and it is the standard way to train two-tower [retrieval models](../../llm/retrieval.html).

## Knowledge Distillation

A teacher that sees a photo of a husky and says "husky 0.85, malamute 0.14, teapot $10^{-9}$" conveys more than the label "husky" does. **Distillation** (Hinton, Vinyals & Dean, 2015) trains a small student on the teacher's whole distribution, softened by a temperature $T$ so that the small probabilities become visible:

$$\mathcal{L}_{\text{KD}} = (1-\lambda)\,\mathcal{L}_{\text{CE}}\left(y,\ \mathrm{softmax}(\mathbf{z}_s)\right) + \lambda\, T^2\, D_{\mathrm{KL}}\left(\mathrm{softmax}(\mathbf{z}_t / T)\ \|\ \mathrm{softmax}(\mathbf{z}_s / T)\right).$$

Softening shrinks the gradients by about $1/T^2$, and the factor $T^2$ restores them, so $\lambda$ keeps its meaning as $T$ changes.

### Which Way Round the KL Goes

KL divergence is not symmetric, and the direction matters whenever the model is too simple to match the target:

<figure class="fig">
<svg viewBox="0 0 720 262" role="img" aria-label="A single Gaussian fitted to a two-mode distribution under forward and reverse KL">
<text x="50" y="237" class="t2" text-anchor="middle">−6</text>
<text x="153.3" y="237" class="t2" text-anchor="middle">−4</text>
<text x="256.7" y="237" class="t2" text-anchor="middle">−2</text>
<text x="360" y="237" class="t2" text-anchor="middle">0</text>
<text x="463.3" y="237" class="t2" text-anchor="middle">2</text>
<text x="566.7" y="237" class="t2" text-anchor="middle">4</text>
<text x="670" y="237" class="t2" text-anchor="middle">6</text>
<path class="axis" d="M50 30V220H670"/>
<path class="w1" stroke-opacity="0" d="M50.0 220.0L50.0 220.0L55.2 220.0L60.3 220.0L65.5 220.0L70.7 220.0L75.8 220.0L81.0 220.0L86.2 220.0L91.3 220.0L96.5 220.0L101.7 220.0L106.8 220.0L112.0 220.0L117.2 219.9L122.3 219.9L127.5 219.8L132.7 219.7L137.8 219.5L143.0 219.2L148.2 218.8L153.3 218.2L158.5 217.4L163.7 216.2L168.8 214.5L174.0 212.3L179.2 209.5L184.3 205.8L189.5 201.3L194.7 195.9L199.8 189.5L205.0 182.2L210.2 174.1L215.3 165.5L220.5 156.4L225.7 147.4L230.8 138.8L236.0 131.0L241.2 124.4L246.3 119.4L251.5 116.3L256.7 115.2L261.8 116.3L267.0 119.4L272.2 124.4L277.3 131.0L282.5 138.8L287.7 147.4L292.8 156.4L298.0 165.5L303.2 174.1L308.3 182.2L313.5 189.5L318.7 195.9L323.8 201.3L329.0 205.8L334.2 209.4L339.3 212.3L344.5 214.5L349.7 216.1L354.8 217.3L360.0 218.1L365.2 218.7L370.3 218.9L375.5 219.0L380.7 218.8L385.8 218.3L391.0 217.6L396.2 216.4L401.3 214.6L406.5 212.2L411.7 209.0L416.8 204.8L422.0 199.7L427.2 193.5L432.3 186.5L437.5 178.7L442.7 170.6L447.8 162.4L453.0 154.7L458.2 148.1L463.3 142.9L468.5 139.6L473.7 138.5L478.8 139.6L484.0 142.9L489.2 148.1L494.3 154.7L499.5 162.4L504.7 170.6L509.8 178.7L515.0 186.5L520.2 193.5L525.3 199.7L530.5 204.8L535.7 209.0L540.8 212.2L546.0 214.6L551.2 216.4L556.3 217.7L561.5 218.5L566.7 219.1L571.8 219.5L577.0 219.7L582.2 219.8L587.3 219.9L592.5 219.9L597.7 220.0L602.8 220.0L608.0 220.0L613.2 220.0L618.3 220.0L623.5 220.0L628.7 220.0L633.8 220.0L639.0 220.0L644.2 220.0L649.3 220.0L654.5 220.0L659.7 220.0L664.8 220.0L670.0 220.0L670.0 220.0Z"/>
<path class="s2" d="M50 218.2L55.2 218L60.3 217.7L65.5 217.4L70.7 217.1L75.8 216.8L81 216.4L86.2 216L91.3 215.6L96.5 215.1L101.7 214.6L106.8 214L112 213.4L117.2 212.7L122.3 212L127.5 211.3L132.7 210.5L137.8 209.6L143 208.7L148.2 207.7L153.3 206.7L158.5 205.7L163.7 204.5L168.8 203.3L174 202.1L179.2 200.8L184.3 199.5L189.5 198.1L194.7 196.7L199.8 195.3L205 193.8L210.2 192.3L215.3 190.7L220.5 189.2L225.7 187.6L230.8 186L236 184.4L241.2 182.8L246.3 181.3L251.5 179.7L256.7 178.2L261.8 176.7L267 175.3L272.2 173.9L277.3 172.5L282.5 171.3L287.7 170.1L292.8 169L298 167.9L303.2 167L308.3 166.2L313.5 165.4L318.7 164.8L323.8 164.3L329 163.9L334.2 163.6L339.3 163.5L344.5 163.4L349.7 163.5L354.8 163.7L360 164.1L365.2 164.5L370.3 165L375.5 165.7L380.7 166.5L385.8 167.4L391 168.3L396.2 169.4L401.3 170.5L406.5 171.8L411.7 173.1L416.8 174.4L422 175.8L427.2 177.3L432.3 178.8L437.5 180.3L442.7 181.9L447.8 183.5L453 185L458.2 186.6L463.3 188.2L468.5 189.8L473.7 191.3L478.8 192.9L484 194.4L489.2 195.9L494.3 197.3L499.5 198.7L504.7 200L509.8 201.4L515 202.6L520.2 203.8L525.3 205L530.5 206.1L535.7 207.1L540.8 208.1L546 209.1L551.2 210L556.3 210.8L561.5 211.6L566.7 212.3L571.8 213L577 213.6L582.2 214.2L587.3 214.8L592.5 215.3L597.7 215.8L602.8 216.2L608 216.6L613.2 216.9L618.3 217.3L623.5 217.6L628.7 217.8L633.8 218.1L639 218.3L644.2 218.5L649.3 218.7L654.5 218.8L659.7 219L664.8 219.1L670 219.2"/>
<path class="s3" d="M50 220L55.2 220L60.3 220L65.5 220L70.7 220L75.8 220L81 220L86.2 220L91.3 220L96.5 220L101.7 220L106.8 220L112 219.9L117.2 219.9L122.3 219.8L127.5 219.7L132.7 219.5L137.8 219.2L143 218.7L148.2 218.1L153.3 217.1L158.5 215.6L163.7 213.6L168.8 210.8L174 207.2L179.2 202.4L184.3 196.4L189.5 188.9L194.7 179.8L199.8 169.2L205 157L210.2 143.6L215.3 129.1L220.5 114.1L225.7 99L230.8 84.7L236 71.7L241.2 60.7L246.3 52.3L251.5 47.1L256.7 45.3L261.8 47.1L267 52.3L272.2 60.7L277.3 71.7L282.5 84.7L287.7 99L292.8 114.1L298 129.1L303.2 143.6L308.3 157L313.5 169.2L318.7 179.8L323.8 188.9L329 196.4L334.2 202.4L339.3 207.2L344.5 210.8L349.7 213.6L354.8 215.6L360 217.1L365.2 218.1L370.3 218.7L375.5 219.2L380.7 219.5L385.8 219.7L391 219.8L396.2 219.9L401.3 219.9L406.5 220L411.7 220L416.8 220L422 220L427.2 220L432.3 220L437.5 220L442.7 220L447.8 220L453 220L458.2 220L463.3 220L468.5 220L473.7 220L478.8 220L484 220L489.2 220L494.3 220L499.5 220L504.7 220L509.8 220L515 220L520.2 220L525.3 220L530.5 220L535.7 220L540.8 220L546 220L551.2 220L556.3 220L561.5 220L566.7 220L571.8 220L577 220L582.2 220L587.3 220L592.5 220L597.7 220L602.8 220L608 220L613.2 220L618.3 220L623.5 220L628.7 220L633.8 220L639 220L644.2 220L649.3 220L654.5 220L659.7 220L664.8 220L670 220"/>
<text x="473.7" y="158.7" text-anchor="middle">data p</text>
<text x="365.2" y="153.8" text-anchor="middle">forward KL</text>
<text x="302" y="66.8">reverse KL</text>
</svg>
<figcaption>The best single Gaussian for a two-peaked target. Minimizing KL(p‖q), which is what maximum likelihood does, covers both peaks and puts mass between them where there is no data. Minimizing KL(q‖p) picks one peak and ignores the other.</figcaption>
</figure>

The forward direction punishes assigning low probability to something that happens, so the model covers everything, at the price of also covering things that never happen. The reverse direction punishes producing something the target would not, so the model plays safe. For a small language model the forward version can mean fluent nonsense in the gaps, which is why distillation on the student's *own* samples with reverse KL often works better. See [distillation of language models](../../llm/post-training.html#distillation) and [Model Compression](../../ai-ml/model-compression.html).

## Language-Model and Preference Objectives

### Next-Token Cross-Entropy

A language model is a classifier over its vocabulary, applied at every position:

$$\mathcal{L}_{\text{LM}} = -\frac{1}{T}\sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t}), \qquad \mathrm{PPL} = e^{\mathcal{L}_{\text{LM}}}.$$

The **perplexity** PPL reads as an effective number of choices: a loss of 2.0 nats is a perplexity of 7.4, as if the model were picking uniformly among 7.4 tokens each time. Large runs add small auxiliary terms: a **z-loss** $\lambda\,(\log Z)^2$ that keeps the softmax normalizer $Z$ near 1 (PaLM used $\lambda = 10^{-4}$), and load balancing for [mixture-of-experts](deep-learning-architectures.html#mixture-of-experts) routers. In supervised fine-tuning, the prompt tokens are masked out so that only the response is scored.

### Preference Objectives

People find it easier to say which of two answers is better than to write the ideal one. Given a preferred answer $y_w$ and a rejected one $y_l$ to the prompt $x$, the **Bradley–Terry** model says the probability of preferring $y_w$ is a sigmoid of a difference in reward. Its negative log-likelihood trains a reward model:

$$\mathcal{L}_{\text{RM}} = -\log \sigma\left(r_\phi(x, y_w) - r_\phi(x, y_l)\right).$$

This is the pairwise ranking loss again. The reward model then supervises reinforcement learning. **Direct preference optimization** (DPO; Rafailov et al., 2023) skips it, using the policy's own log-probability ratio to a frozen reference as the reward:

$$\mathcal{L}_{\text{DPO}} = -\log \sigma\left(\beta \log \frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} - \beta \log \frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\right).$$

When answers can be checked automatically (a proof, a unit test), policy-gradient objectives such as PPO and GRPO use the check itself as the reward. [Post-Training](../../llm/post-training.html) and [Reinforcement Learning](reinforcement-learning.html) take it from there.

## Generative Objectives

A generative model learns a distribution over data. Its objective says how the distance to the true distribution is measured, and that choice largely determines what the family is good at. [Generative Models](generative-models.html) covers the models themselves.

| Family | Objective | Consequence |
|---|---|---|
| Autoregressive | Exact likelihood, one element at a time | Stable training; slow, sequential sampling |
| VAE | Lower bound on the likelihood | Useful latent space; blurry samples |
| Normalizing flow | Exact likelihood by change of variables | Layers must be invertible |
| GAN | Fool a discriminator | Sharp, one-step samples; unstable, may drop modes |
| Diffusion, flow matching | Squared error on noise or velocity | Stable training, good coverage; many sampling steps |

### Maximum Likelihood and the ELBO

Autoregressive models maximize $\log p_\theta(x)$ exactly, with next-token cross-entropy. A model with latent variables cannot, because $p_\theta(x) = \int p_\theta(x \mid z)\,p(z)\,dz$ averages over every possible latent. A VAE introduces an encoder $q_\phi(z \mid x)$ that guesses which latents matter for this $x$, and maximizes the **evidence lower bound**:

$$\log p_\theta(x) \;\ge\; \mathbb{E}_{q_\phi(z \mid x)}\left[\log p_\theta(x \mid z)\right] - D_{\mathrm{KL}}\left(q_\phi(z \mid x)\ \|\ p(z)\right).$$

The first term rewards reconstruction. The second keeps the latents close to a prior you can sample from. The gap in the inequality is exactly the KL divergence from the encoder's guess to the true posterior. Weighting the KL term by $\beta$ trades one against the other; the autoencoders inside latent diffusion models use a tiny $\beta$ and add perceptual and adversarial terms to stay sharp.

### Adversarial Objectives

A GAN learns its own loss. The discriminator $D$ tries to tell real from generated, and the generator $G$ tries to prevent it:

$$\min_G \max_D\ \mathbb{E}_{x \sim p_{\text{data}}}\left[\log D(x)\right] + \mathbb{E}_{z \sim p_z}\left[\log\left(1 - D(G(z))\right)\right].$$

Against a perfect discriminator the generator is minimizing the Jensen–Shannon divergence. Early in training, real and generated samples barely overlap; the discriminator wins easily, the divergence is flat, and the generator gets no gradient. In practice it therefore minimizes $-\log D(G(z))$, which is steep exactly when it is losing.

The **Wasserstein GAN** measures how far mass has to be moved, which stays informative without overlap:

$$\min_G \max_{D\ \text{1-Lipschitz}}\ \mathbb{E}_{x \sim p_{\text{data}}}\left[D(x)\right] - \mathbb{E}_{z \sim p_z}\left[D(G(z))\right].$$

The slope limit on $D$ is enforced with a gradient penalty or spectral normalization.

### Diffusion and Score Matching

Mix an image with Gaussian noise, $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1 - \bar\alpha_t}\,\varepsilon$, and train a network to say what noise was added:

$$\mathcal{L}_{\text{simple}} = \mathbb{E}_{t,\,x_0,\,\varepsilon}\left[\left\lVert \varepsilon - \varepsilon_\theta(x_t, t)\right\rVert^2\right].$$

It is plain regression with a fixed target and no opponent, which is why it trains so much more steadily than a GAN. By the rule for squared error, the network learns the *mean* of the noise that could have produced $x_t$, and that mean is, up to the factor $-1/\sqrt{1-\bar\alpha_t}$, the **score** $\nabla_x \log p_t(x)$: the direction in which the data becomes more likely. Predicting $\varepsilon$, $x_0$ or a combination of the two ("$v$") is equivalent up to a weighting of noise levels, but that weighting has a large effect on quality.

### Flow Matching

Flow matching draws a straight line from data to noise, $x_t = (1-t)\,x_0 + t\,\varepsilon$, and regresses the velocity along it:

$$\mathcal{L}_{\text{FM}} = \mathbb{E}_{t,\,x_0,\,\varepsilon}\left[\left\lVert v_\theta(x_t, t) - (\varepsilon - x_0)\right\rVert^2\right].$$

Again squared error, again a mean: where many lines cross, the network predicts their average direction, so the sampling paths themselves are curved, and a straight training line does not by itself mean fewer sampling steps ([the lab on Generative Models](generative-models.html#lab-flow-paths) shows this). What it buys is a simple loss with a target of uniform scale. Stable Diffusion 3 and FLUX are trained this way.

### Masked and Contrastive Pretraining

Self-supervised learning makes its own labels.

- **Hide and reconstruct.** Cross-entropy on masked words (BERT), squared error on masked patches (MAE). I-JEPA and V-JEPA predict the *representation* of the hidden region instead of its pixels, so no effort goes into unpredictable texture.
- **Match two views.** InfoNCE or its sigmoid variant between augmentations (SimCLR, MoCo) or modalities (CLIP, SigLIP).
- **Match a slow copy of yourself.** BYOL and DINO train a student to agree with a moving average of its own past weights. With no negatives, a constant output would be a perfect solution; the slow teacher, together with centring and sharpening in DINO, prevents that collapse.

## Practical Considerations

- **Pass logits, not probabilities.** `nn.CrossEntropyLoss` and `nn.BCEWithLogitsLoss` combine the softmax or sigmoid with the logarithm and stay finite where separate steps give $\log 0$. Applying a softmax first, and then `CrossEntropyLoss`, is a common silent bug: training works, badly.
- **Check the first loss.** An untrained $K$-way classifier should start near $\log K$.
- **Class imbalance.** Weight classes, resample, use focal or overlap losses, or adjust the logits by the log class frequencies. All of these shift the predicted probabilities, so recalibrate if you need them.
- **Noisy labels.** Cross-entropy will eventually memorize them. Label smoothing, bounded losses and early stopping limit the damage.
- **Mean or sum.** Summing over the batch ties the effective learning rate to the batch size. For text, averaging per token gives long examples more weight; averaging per sequence does not.
- **Several terms.** Weights between terms often matter more than the form of any of them. Log each term separately, before weighting.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import sigmoid_focal_loss

huber = nn.HuberLoss(delta=1.0)                                # robust regression
ce = nn.CrossEntropyLoss(label_smoothing=0.1)                  # takes raw logits
bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([4.0]))     # positives count 4 times

def focal(logits, targets):
    return sigmoid_focal_loss(logits, targets, alpha=0.25, gamma=2.0, reduction="mean")

def clip_loss(img_emb, txt_emb, temperature=0.07):
    """Symmetric InfoNCE; row i of each tensor is a matching pair."""
    img = F.normalize(img_emb, dim=-1)
    txt = F.normalize(txt_emb, dim=-1)
    logits = img @ txt.T / temperature
    labels = torch.arange(logits.size(0), device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

def kd_loss(student_logits, teacher_logits, labels, T=2.0, lam=0.5):
    soft = F.kl_div(
        F.log_softmax(student_logits / T, dim=-1),
        F.log_softmax(teacher_logits / T, dim=-1),
        reduction="batchmean",
        log_target=True,
    ) * T * T
    return (1 - lam) * F.cross_entropy(student_logits, labels) + lam * soft
```

## Choosing a Loss

| Task | Default | Change it when |
|------|---------|------------------------|
| Regression | Squared error | Outliers: Huber or absolute. Intervals: quantile. Noise varies with the input: Gaussian with predicted variance |
| One of several classes | Cross-entropy | Overconfident: label smoothing or recalibration. Imbalanced: class weights or logit adjustment |
| Yes/no, or several labels | Binary cross-entropy on logits | Negatives outnumber positives enormously: focal |
| Segmentation | Cross-entropy plus Dice | Small structures: more weight on Dice |
| Embeddings, retrieval | InfoNCE | Small batches or many devices: sigmoid |
| Ranking | Pairwise logistic | Only the top matters: LambdaRank |
| Compression | Cross-entropy plus softened KL | Generative student: reverse KL on its own samples |
| Preferences | DPO | Answers can be checked: PPO or GRPO |
| Image and video generation | Flow matching | One-step sampling: add adversarial or distillation losses |

## See also

- [ML Foundations](ml-foundations.html): maximum likelihood, regularization and optimizers
- [Deep Learning Theory](deep-learning-theory.html): how the gradient of a loss reaches every weight
- [Post-Training & Reasoning](../../llm/post-training.html): preference and reward objectives in detail
- [Generative Models](generative-models.html): the models behind the generative objectives
- [AI Mathematics](../../advanced/ai-mathematics/): divergences, evidence bounds and proofs
