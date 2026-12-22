---
layout: docs
title: "Machine Learning: ML Foundations"
description: "Why fitting finite data can work, how parameters are found, and what kernels, Gaussian processes and variational inference add."
permalink: /docs/technology/ai/ml-foundations.html
---

Fit a curve through fifteen noisy points and you can always drive the error to zero by making the curve flexible enough. The result is usually useless on the sixteenth. This page is about that gap. It explains when a model fitted to finite data can be trusted on new data, how its parameters are found, and what three classical frameworks (kernels, Gaussian processes, and variational inference) add. Proofs are in [Mathematics of AI](../../advanced/ai-mathematics/); the standard algorithms are in [Core ML Algorithms](core-ml-algorithms.html).

## The Learning Problem

### Risk and Empirical Risk Minimization

Supervised learning assumes that training pairs $(x_i, y_i)$ are drawn independently from a fixed but unknown distribution $\mathcal{D}$ over $\mathcal{X} \times \mathcal{Y}$. An algorithm chooses a hypothesis $h$ from a **hypothesis class** $\mathcal{H}$ and is judged by a loss $\ell(h(x), y)$. The goal is to minimize the **true (population) risk**

$$R(h) = \mathbb{E}_{(x,y) \sim \mathcal{D}}\big[\ell(h(x), y)\big],$$

but only the **empirical risk** on the $n$ observed samples can be computed:

$$\hat{R}_n(h) = \frac{1}{n}\sum_{i=1}^{n} \ell(h(x_i), y_i).$$

Choosing $\hat{h} = \arg\min_{h \in \mathcal{H}} \hat{R}_n(h)$ is **empirical risk minimization (ERM)**. ERM is justified only when the **generalization gap** $R(h) - \hat{R}_n(h)$ is small, and small uniformly over $\mathcal{H}$, since the minimizer is chosen after looking at the data.

### Where Error Comes From

The excess risk of a trained model over the best achievable (Bayes) risk $R^\star$ splits into three parts (Bottou and Bousquet, 2008). Each has its own remedy.

```mermaid
flowchart LR
    B["Bayes-optimal predictor<br/>risk R*"] -->|"approximation error<br/>(class H too small)"| H["Best model in H<br/>risk R(h*)"]
    H -->|"estimation error<br/>(finite data)"| E["Exact ERM solution<br/>risk R(h_n)"]
    E -->|"optimization error<br/>(training stopped early,<br/>non-convexity)"| T["Model actually returned<br/>risk R(h_trained)"]
```

| Component | Cause | Reduced by |
|-----------|-------|------------|
| Approximation error | $\mathcal{H}$ cannot express the target | Richer model class, better features |
| Estimation error | Only $n$ samples observed | More data, regularization, smaller effective capacity |
| Optimization error | The optimizer does not find the ERM solution | More compute, better optimizers, better conditioning |

Classical theory concentrates on the first two, which trade off against each other. Large-scale deep learning is often limited by the third: a fixed compute budget means that training on more data for fewer passes can beat fitting a smaller dataset exactly.

### Bias–Variance Decomposition

For squared-error regression with $y = f(x) + \varepsilon$, $\mathbb{E}[\varepsilon] = 0$ and $\operatorname{Var}(\varepsilon) = \sigma^2$, the expected error of a learned predictor $\hat{f}$ at a point $x$ decomposes exactly. The expectation is over random draws of the training set and the noise:

$$\mathbb{E}\big[(y - \hat{f}(x))^2\big] = \underbrace{\big(f(x) - \mathbb{E}[\hat{f}(x)]\big)^2}_{\text{bias}^2} + \underbrace{\mathbb{E}\big[(\hat{f}(x) - \mathbb{E}[\hat{f}(x)])^2\big]}_{\text{variance}} + \underbrace{\sigma^2}_{\text{irreducible noise}}$$

- **Bias** is systematic error from a model too simple to represent $f$ (underfitting).
- **Variance** is sensitivity to the particular training sample (overfitting).
- **Irreducible noise** $\sigma^2$ is a floor that no model can go below.

Raising capacity lowers bias and raises variance, which gives a U-shaped test-error curve with an optimum in between.

<figure class="fig">
<svg viewBox="0 0 740 300" role="img" aria-label="Left: twenty degree-1 fits and twenty degree-9 fits to different samples. Right: squared bias falls and variance rises with degree, giving a U-shaped total">
<path class="axis" d="M14 34V134H254"/>
<g opacity=".4">
<path class="s1" d="M14.0 105.8L18.8 105.0L23.6 104.2L28.4 103.4L33.2 102.7L38.0 101.9L42.8 101.1L47.6 100.4L52.4 99.6L57.2 98.8L62.0 98.0L66.8 97.3L71.6 96.5L76.4 95.7L81.2 95.0L86.0 94.2L90.8 93.4L95.6 92.6L100.4 91.9L105.2 91.1L110.0 90.3L114.8 89.6L119.6 88.8L124.4 88.0L129.2 87.2L134.0 86.5L138.8 85.7L143.6 84.9L148.4 84.2L153.2 83.4L158.0 82.6L162.8 81.8L167.6 81.1L172.4 80.3L177.2 79.5L182.0 78.8L186.8 78.0L191.6 77.2L196.4 76.4L201.2 75.7L206.0 74.9L210.8 74.1L215.6 73.4L220.4 72.6L225.2 71.8L230.0 71.0L234.8 70.3L239.6 69.5L244.4 68.7L249.2 68.0L254.0 67.2"/>
<path class="s1" d="M14.0 110.9L18.8 109.8L23.6 108.7L28.4 107.6L33.2 106.6L38.0 105.5L42.8 104.4L47.6 103.4L52.4 102.3L57.2 101.2L62.0 100.1L66.8 99.1L71.6 98.0L76.4 96.9L81.2 95.9L86.0 94.8L90.8 93.7L95.6 92.7L100.4 91.6L105.2 90.5L110.0 89.4L114.8 88.4L119.6 87.3L124.4 86.2L129.2 85.2L134.0 84.1L138.8 83.0L143.6 81.9L148.4 80.9L153.2 79.8L158.0 78.7L162.8 77.7L167.6 76.6L172.4 75.5L177.2 74.4L182.0 73.4L186.8 72.3L191.6 71.2L196.4 70.2L201.2 69.1L206.0 68.0L210.8 66.9L215.6 65.9L220.4 64.8L225.2 63.7L230.0 62.7L234.8 61.6L239.6 60.5L244.4 59.5L249.2 58.4L254.0 57.3"/>
<path class="s1" d="M14.0 115.4L18.8 114.0L23.6 112.7L28.4 111.3L33.2 109.9L38.0 108.6L42.8 107.2L47.6 105.8L52.4 104.5L57.2 103.1L62.0 101.7L66.8 100.4L71.6 99.0L76.4 97.6L81.2 96.3L86.0 94.9L90.8 93.6L95.6 92.2L100.4 90.8L105.2 89.5L110.0 88.1L114.8 86.7L119.6 85.4L124.4 84.0L129.2 82.6L134.0 81.3L138.8 79.9L143.6 78.6L148.4 77.2L153.2 75.8L158.0 74.5L162.8 73.1L167.6 71.7L172.4 70.4L177.2 69.0L182.0 67.6L186.8 66.3L191.6 64.9L196.4 63.6L201.2 62.2L206.0 60.8L210.8 59.5L215.6 58.1L220.4 56.7L225.2 55.4L230.0 54.0L234.8 52.6L239.6 51.3L244.4 49.9L249.2 48.5L254.0 47.2"/>
<path class="s1" d="M14.0 99.3L18.8 98.5L23.6 97.8L28.4 97.1L33.2 96.3L38.0 95.6L42.8 94.9L47.6 94.1L52.4 93.4L57.2 92.6L62.0 91.9L66.8 91.2L71.6 90.4L76.4 89.7L81.2 89.0L86.0 88.2L90.8 87.5L95.6 86.8L100.4 86.0L105.2 85.3L110.0 84.6L114.8 83.8L119.6 83.1L124.4 82.4L129.2 81.6L134.0 80.9L138.8 80.2L143.6 79.4L148.4 78.7L153.2 78.0L158.0 77.2L162.8 76.5L167.6 75.8L172.4 75.0L177.2 74.3L182.0 73.6L186.8 72.8L191.6 72.1L196.4 71.4L201.2 70.6L206.0 69.9L210.8 69.2L215.6 68.4L220.4 67.7L225.2 67.0L230.0 66.2L234.8 65.5L239.6 64.8L244.4 64.0L249.2 63.3L254.0 62.6"/>
<path class="s1" d="M14.0 112.4L18.8 111.1L23.6 109.9L28.4 108.6L33.2 107.4L38.0 106.2L42.8 104.9L47.6 103.7L52.4 102.4L57.2 101.2L62.0 99.9L66.8 98.7L71.6 97.4L76.4 96.2L81.2 94.9L86.0 93.7L90.8 92.4L95.6 91.2L100.4 89.9L105.2 88.7L110.0 87.4L114.8 86.2L119.6 84.9L124.4 83.7L129.2 82.5L134.0 81.2L138.8 80.0L143.6 78.7L148.4 77.5L153.2 76.2L158.0 75.0L162.8 73.7L167.6 72.5L172.4 71.2L177.2 70.0L182.0 68.7L186.8 67.5L191.6 66.2L196.4 65.0L201.2 63.7L206.0 62.5L210.8 61.2L215.6 60.0L220.4 58.8L225.2 57.5L230.0 56.3L234.8 55.0L239.6 53.8L244.4 52.5L249.2 51.3L254.0 50.0"/>
<path class="s1" d="M14.0 114.9L18.8 113.7L23.6 112.4L28.4 111.1L33.2 109.9L38.0 108.6L42.8 107.3L47.6 106.0L52.4 104.8L57.2 103.5L62.0 102.2L66.8 100.9L71.6 99.7L76.4 98.4L81.2 97.1L86.0 95.8L90.8 94.6L95.6 93.3L100.4 92.0L105.2 90.8L110.0 89.5L114.8 88.2L119.6 86.9L124.4 85.7L129.2 84.4L134.0 83.1L138.8 81.8L143.6 80.6L148.4 79.3L153.2 78.0L158.0 76.8L162.8 75.5L167.6 74.2L172.4 72.9L177.2 71.7L182.0 70.4L186.8 69.1L191.6 67.8L196.4 66.6L201.2 65.3L206.0 64.0L210.8 62.8L215.6 61.5L220.4 60.2L225.2 58.9L230.0 57.7L234.8 56.4L239.6 55.1L244.4 53.8L249.2 52.6L254.0 51.3"/>
<path class="s1" d="M14.0 110.5L18.8 109.4L23.6 108.4L28.4 107.3L33.2 106.3L38.0 105.3L42.8 104.2L47.6 103.2L52.4 102.1L57.2 101.1L62.0 100.1L66.8 99.0L71.6 98.0L76.4 96.9L81.2 95.9L86.0 94.9L90.8 93.8L95.6 92.8L100.4 91.7L105.2 90.7L110.0 89.7L114.8 88.6L119.6 87.6L124.4 86.5L129.2 85.5L134.0 84.4L138.8 83.4L143.6 82.4L148.4 81.3L153.2 80.3L158.0 79.2L162.8 78.2L167.6 77.2L172.4 76.1L177.2 75.1L182.0 74.0L186.8 73.0L191.6 72.0L196.4 70.9L201.2 69.9L206.0 68.8L210.8 67.8L215.6 66.8L220.4 65.7L225.2 64.7L230.0 63.6L234.8 62.6L239.6 61.6L244.4 60.5L249.2 59.5L254.0 58.4"/>
<path class="s1" d="M14.0 121.8L18.8 120.2L23.6 118.7L28.4 117.2L33.2 115.7L38.0 114.1L42.8 112.6L47.6 111.1L52.4 109.6L57.2 108.0L62.0 106.5L66.8 105.0L71.6 103.5L76.4 101.9L81.2 100.4L86.0 98.9L90.8 97.4L95.6 95.8L100.4 94.3L105.2 92.8L110.0 91.3L114.8 89.7L119.6 88.2L124.4 86.7L129.2 85.2L134.0 83.6L138.8 82.1L143.6 80.6L148.4 79.1L153.2 77.5L158.0 76.0L162.8 74.5L167.6 73.0L172.4 71.4L177.2 69.9L182.0 68.4L186.8 66.9L191.6 65.3L196.4 63.8L201.2 62.3L206.0 60.8L210.8 59.2L215.6 57.7L220.4 56.2L225.2 54.7L230.0 53.1L234.8 51.6L239.6 50.1L244.4 48.6L249.2 47.0L254.0 45.5"/>
<path class="s1" d="M14.0 113.9L18.8 112.8L23.6 111.7L28.4 110.5L33.2 109.4L38.0 108.3L42.8 107.2L47.6 106.0L52.4 104.9L57.2 103.8L62.0 102.7L66.8 101.5L71.6 100.4L76.4 99.3L81.2 98.1L86.0 97.0L90.8 95.9L95.6 94.8L100.4 93.6L105.2 92.5L110.0 91.4L114.8 90.3L119.6 89.1L124.4 88.0L129.2 86.9L134.0 85.8L138.8 84.6L143.6 83.5L148.4 82.4L153.2 81.2L158.0 80.1L162.8 79.0L167.6 77.9L172.4 76.7L177.2 75.6L182.0 74.5L186.8 73.4L191.6 72.2L196.4 71.1L201.2 70.0L206.0 68.8L210.8 67.7L215.6 66.6L220.4 65.5L225.2 64.3L230.0 63.2L234.8 62.1L239.6 61.0L244.4 59.8L249.2 58.7L254.0 57.6"/>
<path class="s1" d="M14.0 104.0L18.8 103.1L23.6 102.2L28.4 101.4L33.2 100.5L38.0 99.7L42.8 98.8L47.6 97.9L52.4 97.1L57.2 96.2L62.0 95.4L66.8 94.5L71.6 93.6L76.4 92.8L81.2 91.9L86.0 91.1L90.8 90.2L95.6 89.3L100.4 88.5L105.2 87.6L110.0 86.8L114.8 85.9L119.6 85.0L124.4 84.2L129.2 83.3L134.0 82.5L138.8 81.6L143.6 80.7L148.4 79.9L153.2 79.0L158.0 78.2L162.8 77.3L167.6 76.4L172.4 75.6L177.2 74.7L182.0 73.8L186.8 73.0L191.6 72.1L196.4 71.3L201.2 70.4L206.0 69.5L210.8 68.7L215.6 67.8L220.4 67.0L225.2 66.1L230.0 65.2L234.8 64.4L239.6 63.5L244.4 62.7L249.2 61.8L254.0 60.9"/>
<path class="s1" d="M14.0 118.6L18.8 117.3L23.6 116.1L28.4 114.9L33.2 113.6L38.0 112.4L42.8 111.1L47.6 109.9L52.4 108.7L57.2 107.4L62.0 106.2L66.8 105.0L71.6 103.7L76.4 102.5L81.2 101.2L86.0 100.0L90.8 98.8L95.6 97.5L100.4 96.3L105.2 95.1L110.0 93.8L114.8 92.6L119.6 91.4L124.4 90.1L129.2 88.9L134.0 87.6L138.8 86.4L143.6 85.2L148.4 83.9L153.2 82.7L158.0 81.5L162.8 80.2L167.6 79.0L172.4 77.7L177.2 76.5L182.0 75.3L186.8 74.0L191.6 72.8L196.4 71.6L201.2 70.3L206.0 69.1L210.8 67.8L215.6 66.6L220.4 65.4L225.2 64.1L230.0 62.9L234.8 61.7L239.6 60.4L244.4 59.2L249.2 57.9L254.0 56.7"/>
<path class="s1" d="M14.0 105.9L18.8 105.0L23.6 104.1L28.4 103.2L33.2 102.2L38.0 101.3L42.8 100.4L47.6 99.5L52.4 98.6L57.2 97.7L62.0 96.8L66.8 95.8L71.6 94.9L76.4 94.0L81.2 93.1L86.0 92.2L90.8 91.3L95.6 90.4L100.4 89.4L105.2 88.5L110.0 87.6L114.8 86.7L119.6 85.8L124.4 84.9L129.2 84.0L134.0 83.0L138.8 82.1L143.6 81.2L148.4 80.3L153.2 79.4L158.0 78.5L162.8 77.6L167.6 76.6L172.4 75.7L177.2 74.8L182.0 73.9L186.8 73.0L191.6 72.1L196.4 71.2L201.2 70.2L206.0 69.3L210.8 68.4L215.6 67.5L220.4 66.6L225.2 65.7L230.0 64.8L234.8 63.8L239.6 62.9L244.4 62.0L249.2 61.1L254.0 60.2"/>
<path class="s1" d="M14.0 112.5L18.8 111.4L23.6 110.3L28.4 109.3L33.2 108.2L38.0 107.1L42.8 106.1L47.6 105.0L52.4 103.9L57.2 102.8L62.0 101.8L66.8 100.7L71.6 99.6L76.4 98.6L81.2 97.5L86.0 96.4L90.8 95.4L95.6 94.3L100.4 93.2L105.2 92.1L110.0 91.1L114.8 90.0L119.6 88.9L124.4 87.9L129.2 86.8L134.0 85.7L138.8 84.7L143.6 83.6L148.4 82.5L153.2 81.4L158.0 80.4L162.8 79.3L167.6 78.2L172.4 77.2L177.2 76.1L182.0 75.0L186.8 74.0L191.6 72.9L196.4 71.8L201.2 70.7L206.0 69.7L210.8 68.6L215.6 67.5L220.4 66.5L225.2 65.4L230.0 64.3L234.8 63.3L239.6 62.2L244.4 61.1L249.2 60.0L254.0 59.0"/>
<path class="s1" d="M14.0 113.7L18.8 112.6L23.6 111.4L28.4 110.3L33.2 109.2L38.0 108.1L42.8 106.9L47.6 105.8L52.4 104.7L57.2 103.6L62.0 102.4L66.8 101.3L71.6 100.2L76.4 99.0L81.2 97.9L86.0 96.8L90.8 95.7L95.6 94.5L100.4 93.4L105.2 92.3L110.0 91.2L114.8 90.0L119.6 88.9L124.4 87.8L129.2 86.6L134.0 85.5L138.8 84.4L143.6 83.3L148.4 82.1L153.2 81.0L158.0 79.9L162.8 78.7L167.6 77.6L172.4 76.5L177.2 75.4L182.0 74.2L186.8 73.1L191.6 72.0L196.4 70.9L201.2 69.7L206.0 68.6L210.8 67.5L215.6 66.3L220.4 65.2L225.2 64.1L230.0 63.0L234.8 61.8L239.6 60.7L244.4 59.6L249.2 58.5L254.0 57.3"/>
<path class="s1" d="M14.0 105.1L18.8 104.2L23.6 103.3L28.4 102.4L33.2 101.5L38.0 100.6L42.8 99.7L47.6 98.8L52.4 98.0L57.2 97.1L62.0 96.2L66.8 95.3L71.6 94.4L76.4 93.5L81.2 92.6L86.0 91.7L90.8 90.8L95.6 89.9L100.4 89.1L105.2 88.2L110.0 87.3L114.8 86.4L119.6 85.5L124.4 84.6L129.2 83.7L134.0 82.8L138.8 81.9L143.6 81.0L148.4 80.2L153.2 79.3L158.0 78.4L162.8 77.5L167.6 76.6L172.4 75.7L177.2 74.8L182.0 73.9L186.8 73.0L191.6 72.1L196.4 71.3L201.2 70.4L206.0 69.5L210.8 68.6L215.6 67.7L220.4 66.8L225.2 65.9L230.0 65.0L234.8 64.1L239.6 63.2L244.4 62.4L249.2 61.5L254.0 60.6"/>
<path class="s1" d="M14.0 103.9L18.8 103.3L23.6 102.7L28.4 102.2L33.2 101.6L38.0 101.0L42.8 100.5L47.6 99.9L52.4 99.3L57.2 98.8L62.0 98.2L66.8 97.6L71.6 97.0L76.4 96.5L81.2 95.9L86.0 95.3L90.8 94.8L95.6 94.2L100.4 93.6L105.2 93.1L110.0 92.5L114.8 91.9L119.6 91.4L124.4 90.8L129.2 90.2L134.0 89.7L138.8 89.1L143.6 88.5L148.4 88.0L153.2 87.4L158.0 86.8L162.8 86.2L167.6 85.7L172.4 85.1L177.2 84.5L182.0 84.0L186.8 83.4L191.6 82.8L196.4 82.3L201.2 81.7L206.0 81.1L210.8 80.6L215.6 80.0L220.4 79.4L225.2 78.9L230.0 78.3L234.8 77.7L239.6 77.2L244.4 76.6L249.2 76.0L254.0 75.4"/>
<path class="s1" d="M14.0 104.8L18.8 103.9L23.6 102.9L28.4 101.9L33.2 100.9L38.0 100.0L42.8 99.0L47.6 98.0L52.4 97.0L57.2 96.1L62.0 95.1L66.8 94.1L71.6 93.1L76.4 92.2L81.2 91.2L86.0 90.2L90.8 89.2L95.6 88.3L100.4 87.3L105.2 86.3L110.0 85.4L114.8 84.4L119.6 83.4L124.4 82.4L129.2 81.5L134.0 80.5L138.8 79.5L143.6 78.5L148.4 77.6L153.2 76.6L158.0 75.6L162.8 74.6L167.6 73.7L172.4 72.7L177.2 71.7L182.0 70.7L186.8 69.8L191.6 68.8L196.4 67.8L201.2 66.8L206.0 65.9L210.8 64.9L215.6 63.9L220.4 63.0L225.2 62.0L230.0 61.0L234.8 60.0L239.6 59.1L244.4 58.1L249.2 57.1L254.0 56.1"/>
<path class="s1" d="M14.0 108.1L18.8 107.2L23.6 106.3L28.4 105.5L33.2 104.6L38.0 103.7L42.8 102.8L47.6 101.9L52.4 101.1L57.2 100.2L62.0 99.3L66.8 98.4L71.6 97.5L76.4 96.7L81.2 95.8L86.0 94.9L90.8 94.0L95.6 93.1L100.4 92.3L105.2 91.4L110.0 90.5L114.8 89.6L119.6 88.7L124.4 87.9L129.2 87.0L134.0 86.1L138.8 85.2L143.6 84.3L148.4 83.5L153.2 82.6L158.0 81.7L162.8 80.8L167.6 79.9L172.4 79.0L177.2 78.2L182.0 77.3L186.8 76.4L191.6 75.5L196.4 74.6L201.2 73.8L206.0 72.9L210.8 72.0L215.6 71.1L220.4 70.2L225.2 69.4L230.0 68.5L234.8 67.6L239.6 66.7L244.4 65.8L249.2 65.0L254.0 64.1"/>
<path class="s1" d="M14.0 104.2L18.8 103.4L23.6 102.7L28.4 102.0L33.2 101.3L38.0 100.6L42.8 99.9L47.6 99.2L52.4 98.5L57.2 97.8L62.0 97.1L66.8 96.4L71.6 95.7L76.4 95.0L81.2 94.2L86.0 93.5L90.8 92.8L95.6 92.1L100.4 91.4L105.2 90.7L110.0 90.0L114.8 89.3L119.6 88.6L124.4 87.9L129.2 87.2L134.0 86.5L138.8 85.7L143.6 85.0L148.4 84.3L153.2 83.6L158.0 82.9L162.8 82.2L167.6 81.5L172.4 80.8L177.2 80.1L182.0 79.4L186.8 78.7L191.6 78.0L196.4 77.3L201.2 76.5L206.0 75.8L210.8 75.1L215.6 74.4L220.4 73.7L225.2 73.0L230.0 72.3L234.8 71.6L239.6 70.9L244.4 70.2L249.2 69.5L254.0 68.8"/>
<path class="s1" d="M14.0 117.8L18.8 116.5L23.6 115.3L28.4 114.0L33.2 112.8L38.0 111.6L42.8 110.3L47.6 109.1L52.4 107.8L57.2 106.6L62.0 105.3L66.8 104.1L71.6 102.9L76.4 101.6L81.2 100.4L86.0 99.1L90.8 97.9L95.6 96.7L100.4 95.4L105.2 94.2L110.0 92.9L114.8 91.7L119.6 90.5L124.4 89.2L129.2 88.0L134.0 86.7L138.8 85.5L143.6 84.2L148.4 83.0L153.2 81.8L158.0 80.5L162.8 79.3L167.6 78.0L172.4 76.8L177.2 75.6L182.0 74.3L186.8 73.1L191.6 71.8L196.4 70.6L201.2 69.4L206.0 68.1L210.8 66.9L215.6 65.6L220.4 64.4L225.2 63.2L230.0 61.9L234.8 60.7L239.6 59.4L244.4 58.2L249.2 56.9L254.0 55.7"/>
</g>
<path class="s2" d="M14.0 93.2L18.8 95.8L23.6 98.4L28.4 100.8L33.2 103.1L38.0 105.3L42.8 107.2L47.6 108.9L52.4 110.3L57.2 111.3L62.0 112.1L66.8 112.4L71.6 112.4L76.4 112.1L81.2 111.3L86.0 110.2L90.8 108.7L95.6 106.9L100.4 104.8L105.2 102.4L110.0 99.8L114.8 96.9L119.6 93.8L124.4 90.6L129.2 87.3L134.0 84.0L138.8 80.7L143.6 77.4L148.4 74.2L153.2 71.1L158.0 68.2L162.8 65.6L167.6 63.2L172.4 61.1L177.2 59.3L182.0 57.8L186.8 56.7L191.6 55.9L196.4 55.6L201.2 55.6L206.0 55.9L210.8 56.7L215.6 57.7L220.4 59.1L225.2 60.8L230.0 62.7L234.8 64.9L239.6 67.2L244.4 69.6L249.2 72.2L254.0 74.8"/>
<text x="14" y="24" class="t2">Degree 1: all wrong the same way</text>
<path class="axis" d="M14 166V266H254"/>
<g opacity=".4">
<path class="s1" d="M14.0 223.6L18.8 246.9L23.6 248.7L28.4 242.0L33.2 234.1L38.0 228.8L42.8 227.3L47.6 229.3L52.4 233.7L57.2 239.3L62.0 244.8L66.8 249.1L71.6 251.5L76.4 251.8L81.2 249.9L86.0 246.1L90.8 240.9L95.6 234.9L100.4 228.8L105.2 223.0L110.0 218.1L114.8 214.3L119.6 211.7L124.4 210.4L129.2 210.1L134.0 210.5L138.8 211.2L143.6 211.9L148.4 212.2L153.2 211.8L158.0 210.5L162.8 208.3L167.6 205.4L172.4 201.9L177.2 198.3L182.0 195.1L186.8 192.7L191.6 191.5L196.4 191.9L201.2 194.0L206.0 197.4L210.8 201.8L215.6 206.2L220.4 209.7L225.2 211.1L230.0 209.6L234.8 205.0L239.6 198.5L244.4 193.4L249.2 196.6L254.0 219.6"/>
<path class="s1" d="M14.0 232.9L18.8 233.0L23.6 235.3L28.4 238.3L33.2 241.0L38.0 243.0L42.8 244.1L47.6 244.3L52.4 243.8L57.2 242.6L62.0 241.1L66.8 239.5L71.6 237.8L76.4 236.3L81.2 234.9L86.0 233.7L90.8 232.6L95.6 231.5L100.4 230.4L105.2 229.2L110.0 227.8L114.8 226.0L119.6 223.8L124.4 221.2L129.2 218.1L134.0 214.7L138.8 211.0L143.6 207.0L148.4 203.0L153.2 199.1L158.0 195.4L162.8 192.2L167.6 189.5L172.4 187.6L177.2 186.5L182.0 186.3L186.8 186.9L191.6 188.4L196.4 190.4L201.2 193.0L206.0 195.8L210.8 198.5L215.6 200.8L220.4 202.6L225.2 203.5L230.0 203.4L234.8 202.5L239.6 201.2L244.4 200.2L249.2 200.7L254.0 204.6"/>
<path class="s1" d="M14.0 235.9L18.8 225.7L23.6 226.9L28.4 232.3L33.2 238.1L38.0 242.3L42.8 244.3L47.6 244.4L52.4 243.1L57.2 241.2L62.0 239.2L66.8 237.6L71.6 236.7L76.4 236.6L81.2 237.1L86.0 238.0L90.8 238.9L95.6 239.6L100.4 239.6L105.2 238.7L110.0 236.9L114.8 233.9L119.6 229.9L124.4 225.1L129.2 219.7L134.0 214.0L138.8 208.3L143.6 203.1L148.4 198.4L153.2 194.7L158.0 191.8L162.8 190.0L167.6 189.0L172.4 188.6L177.2 188.5L182.0 188.4L186.8 188.0L191.6 186.9L196.4 185.1L201.2 182.5L206.0 179.4L210.8 176.3L215.6 173.8L220.4 172.8L225.2 174.2L230.0 178.6L234.8 186.3L239.6 196.4L244.4 206.6L249.2 211.9L254.0 203.9"/>
<path class="s1" d="M14.0 228.5L18.8 219.4L23.6 217.2L28.4 217.9L33.2 219.3L38.0 220.5L42.8 221.1L47.6 221.4L52.4 221.4L57.2 221.7L62.0 222.4L66.8 223.6L71.6 225.3L76.4 227.5L81.2 230.0L86.0 232.4L90.8 234.5L95.6 236.1L100.4 236.9L105.2 236.8L110.0 235.8L114.8 233.8L119.6 230.9L124.4 227.4L129.2 223.3L134.0 219.0L138.8 214.7L143.6 210.6L148.4 206.9L153.2 203.7L158.0 201.0L162.8 198.8L167.6 197.0L172.4 195.5L177.2 194.0L182.0 192.4L186.8 190.6L191.6 188.5L196.4 186.1L201.2 183.6L206.0 181.4L210.8 180.1L215.6 180.3L220.4 182.6L225.2 187.6L230.0 195.6L234.8 206.1L239.6 217.5L244.4 226.8L249.2 228.5L254.0 213.6"/>
<path class="s1" d="M14.0 229.9L18.8 256.1L23.6 259.2L28.4 251.6L33.2 241.3L38.0 232.5L42.8 227.3L47.6 226.1L52.4 228.2L57.2 232.5L62.0 237.9L66.8 243.2L71.6 247.3L76.4 249.7L81.2 250.0L86.0 248.2L90.8 244.4L95.6 239.1L100.4 232.7L105.2 226.0L110.0 219.3L114.8 213.3L119.6 208.3L124.4 204.6L129.2 202.3L134.0 201.4L138.8 201.6L143.6 202.7L148.4 204.3L153.2 205.9L158.0 207.2L162.8 207.8L167.6 207.4L172.4 205.7L177.2 202.9L182.0 198.9L186.8 194.1L191.6 188.8L196.4 183.8L201.2 179.5L206.0 176.6L210.8 175.7L215.6 177.0L220.4 180.8L225.2 186.7L230.0 194.1L234.8 201.7L239.6 207.7L244.4 209.4L249.2 203.9L254.0 187.6"/>
<path class="s1" d="M14.0 239.3L18.8 238.8L23.6 239.1L28.4 239.4L33.2 239.4L38.0 239.0L42.8 238.2L47.6 237.1L52.4 236.0L57.2 234.8L62.0 233.9L66.8 233.1L71.6 232.6L76.4 232.3L81.2 232.2L86.0 232.2L90.8 232.3L95.6 232.2L100.4 232.1L105.2 231.8L110.0 231.3L114.8 230.5L119.6 229.4L124.4 228.1L129.2 226.5L134.0 224.6L138.8 222.5L143.6 220.2L148.4 217.5L153.2 214.6L158.0 211.5L162.8 208.0L167.6 204.3L172.4 200.3L177.2 196.1L182.0 191.7L186.8 187.4L191.6 183.4L196.4 179.8L201.2 177.0L206.0 175.3L210.8 175.2L215.6 176.9L220.4 180.6L225.2 186.3L230.0 193.6L234.8 201.7L239.6 208.8L244.4 212.2L249.2 207.6L254.0 189.1"/>
<path class="s1" d="M14.0 228.2L18.8 214.9L23.6 211.4L28.4 214.4L33.2 221.0L38.0 229.2L42.8 237.2L47.6 244.1L52.4 249.2L57.2 252.2L62.0 253.1L66.8 252.1L71.6 249.6L76.4 246.0L81.2 241.8L86.0 237.4L90.8 233.3L95.6 229.6L100.4 226.7L105.2 224.6L110.0 223.4L114.8 222.9L119.6 223.0L124.4 223.5L129.2 224.1L134.0 224.4L138.8 224.3L143.6 223.6L148.4 221.9L153.2 219.3L158.0 215.7L162.8 211.2L167.6 206.1L172.4 200.4L177.2 194.7L182.0 189.2L186.8 184.5L191.6 180.8L196.4 178.5L201.2 177.9L206.0 179.1L210.8 182.1L215.6 186.6L220.4 192.2L225.2 198.2L230.0 204.0L234.8 208.4L239.6 210.6L244.4 209.8L249.2 205.4L254.0 197.5"/>
<path class="s1" d="M14.0 239.1L18.8 240.5L23.6 239.9L28.4 239.0L33.2 238.8L38.0 239.5L42.8 241.2L47.6 243.6L52.4 246.3L57.2 249.0L62.0 251.2L66.8 252.8L71.6 253.5L76.4 253.3L81.2 252.1L86.0 250.0L90.8 247.2L95.6 243.8L100.4 239.9L105.2 235.8L110.0 231.7L114.8 227.6L119.6 223.6L124.4 219.9L129.2 216.5L134.0 213.4L138.8 210.5L143.6 207.8L148.4 205.3L153.2 202.8L158.0 200.3L162.8 197.8L167.6 195.3L172.4 192.7L177.2 190.1L182.0 187.5L186.8 185.1L191.6 182.9L196.4 181.2L201.2 179.9L206.0 179.3L210.8 179.3L215.6 180.1L220.4 181.5L225.2 183.4L230.0 185.7L234.8 188.1L239.6 190.4L244.4 192.3L249.2 193.7L254.0 194.5"/>
<path class="s1" d="M14.0 217.0L18.8 214.5L23.6 216.7L28.4 221.4L33.2 227.1L38.0 232.9L42.8 238.2L47.6 242.8L52.4 246.6L57.2 249.4L62.0 251.4L66.8 252.6L71.6 253.1L76.4 253.0L81.2 252.3L86.0 251.1L90.8 249.4L95.6 247.2L100.4 244.7L105.2 241.9L110.0 238.7L114.8 235.3L119.6 231.8L124.4 228.2L129.2 224.7L134.0 221.2L138.8 217.9L143.6 214.8L148.4 211.9L153.2 209.4L158.0 207.2L162.8 205.2L167.6 203.4L172.4 201.8L177.2 200.3L182.0 198.7L186.8 197.1L191.6 195.3L196.4 193.3L201.2 191.2L206.0 188.9L210.8 186.6L215.6 184.5L220.4 182.9L225.2 182.1L230.0 182.3L234.8 184.0L239.6 187.4L244.4 192.5L249.2 199.2L254.0 206.8"/>
<path class="s1" d="M14.0 214.8L18.8 204.1L23.6 204.3L28.4 210.3L33.2 218.8L38.0 227.6L42.8 235.3L47.6 241.5L52.4 245.8L57.2 248.4L62.0 249.5L66.8 249.3L71.6 248.2L76.4 246.4L81.2 244.1L86.0 241.5L90.8 238.7L95.6 235.7L100.4 232.6L105.2 229.5L110.0 226.2L114.8 222.9L119.6 219.5L124.4 216.1L129.2 212.8L134.0 209.5L138.8 206.5L143.6 203.7L148.4 201.2L153.2 199.0L158.0 197.3L162.8 196.1L167.6 195.3L172.4 194.9L177.2 194.9L182.0 195.2L186.8 195.7L191.6 196.4L196.4 197.0L201.2 197.7L206.0 198.4L210.8 199.0L215.6 199.6L220.4 200.2L225.2 201.0L230.0 201.9L234.8 202.9L239.6 203.7L244.4 203.6L249.2 201.6L254.0 195.8"/>
<path class="s1" d="M14.0 227.9L18.8 232.3L23.6 233.9L28.4 234.8L33.2 236.2L38.0 238.3L42.8 241.1L47.6 244.3L52.4 247.5L57.2 250.2L62.0 252.3L66.8 253.4L71.6 253.5L76.4 252.6L81.2 250.8L86.0 248.3L90.8 245.3L95.6 242.0L100.4 238.6L105.2 235.4L110.0 232.5L114.8 229.9L119.6 227.8L124.4 226.0L129.2 224.4L134.0 223.1L138.8 221.7L143.6 220.3L148.4 218.6L153.2 216.6L158.0 214.1L162.8 211.3L167.6 208.0L172.4 204.5L177.2 200.8L182.0 197.3L186.8 194.0L191.6 191.4L196.4 189.5L201.2 188.6L206.0 188.8L210.8 190.0L215.6 192.1L220.4 194.8L225.2 197.7L230.0 200.1L234.8 201.5L239.6 201.2L244.4 198.8L249.2 194.1L254.0 187.4"/>
<path class="s1" d="M14.0 225.6L18.8 208.3L23.6 213.2L28.4 226.2L33.2 239.5L38.0 249.1L42.8 253.7L47.6 253.6L52.4 250.1L57.2 244.6L62.0 238.5L66.8 232.9L71.6 228.6L76.4 226.0L81.2 225.1L86.0 225.5L90.8 226.8L95.6 228.4L100.4 229.8L105.2 230.5L110.0 230.0L114.8 228.2L119.6 225.1L124.4 220.8L129.2 215.6L134.0 210.0L138.8 204.3L143.6 199.1L148.4 194.9L153.2 191.8L158.0 190.1L162.8 189.8L167.6 190.6L172.4 192.3L177.2 194.4L182.0 196.3L186.8 197.6L191.6 197.9L196.4 196.8L201.2 194.5L206.0 191.3L210.8 188.1L215.6 185.9L220.4 186.0L225.2 189.7L230.0 197.8L234.8 210.3L239.6 225.0L244.4 237.1L249.2 237.1L254.0 209.5"/>
<path class="s1" d="M14.0 227.6L18.8 236.4L23.6 241.3L28.4 243.2L33.2 243.2L38.0 242.0L42.8 240.6L47.6 239.5L52.4 239.1L57.2 239.3L62.0 240.3L66.8 241.8L71.6 243.4L76.4 244.9L81.2 246.0L86.0 246.2L90.8 245.5L95.6 243.6L100.4 240.6L105.2 236.6L110.0 231.7L114.8 226.2L119.6 220.4L124.4 214.7L129.2 209.4L134.0 204.9L138.8 201.4L143.6 199.1L148.4 198.0L153.2 198.1L158.0 199.3L162.8 201.2L167.6 203.5L172.4 205.8L177.2 207.7L182.0 208.7L186.8 208.4L191.6 206.8L196.4 203.8L201.2 199.6L206.0 194.6L210.8 189.4L215.6 185.1L220.4 182.5L225.2 182.6L230.0 186.1L234.8 193.2L239.6 202.8L244.4 212.5L249.2 217.6L254.0 210.0"/>
<path class="s1" d="M14.0 208.1L18.8 222.0L23.6 233.9L28.4 242.8L33.2 248.6L38.0 251.5L42.8 252.2L47.6 251.2L52.4 249.3L57.2 247.0L62.0 244.8L66.8 243.0L71.6 241.8L76.4 241.2L81.2 241.1L86.0 241.4L90.8 241.9L95.6 242.4L100.4 242.5L105.2 242.2L110.0 241.1L114.8 239.3L119.6 236.5L124.4 233.0L129.2 228.6L134.0 223.6L138.8 218.2L143.6 212.5L148.4 206.9L153.2 201.5L158.0 196.6L162.8 192.4L167.6 189.1L172.4 186.8L177.2 185.5L182.0 185.2L186.8 185.9L191.6 187.4L196.4 189.5L201.2 192.1L206.0 194.8L210.8 197.5L215.6 199.9L220.4 201.9L225.2 203.2L230.0 203.9L234.8 203.7L239.6 202.7L244.4 200.7L249.2 197.4L254.0 192.2"/>
<path class="s1" d="M14.0 223.8L18.8 195.5L23.6 192.5L28.4 202.1L33.2 216.1L38.0 229.6L42.8 240.1L47.6 246.8L52.4 249.7L57.2 249.6L62.0 247.5L66.8 244.2L71.6 240.7L76.4 237.7L81.2 235.4L86.0 234.1L90.8 233.7L95.6 234.0L100.4 234.7L105.2 235.2L110.0 235.4L114.8 234.7L119.6 233.0L124.4 230.1L129.2 226.0L134.0 220.8L138.8 214.8L143.6 208.2L148.4 201.5L153.2 195.1L158.0 189.5L162.8 185.0L167.6 181.9L172.4 180.6L177.2 181.0L182.0 183.0L186.8 186.4L191.6 190.7L196.4 195.5L201.2 200.1L206.0 203.8L210.8 206.1L215.6 206.5L220.4 204.7L225.2 200.9L230.0 195.6L234.8 190.1L239.6 186.0L244.4 186.0L249.2 193.4L254.0 212.4"/>
<path class="s1" d="M14.0 210.9L18.8 205.1L23.6 209.8L28.4 218.4L33.2 227.1L38.0 234.4L42.8 239.6L47.6 242.9L52.4 245.0L57.2 246.3L62.0 247.5L66.8 248.6L71.6 249.9L76.4 251.3L81.2 252.6L86.0 253.4L90.8 253.4L95.6 252.5L100.4 250.3L105.2 246.8L110.0 241.9L114.8 236.0L119.6 229.3L124.4 222.1L129.2 214.9L134.0 208.1L138.8 202.2L143.6 197.6L148.4 194.5L153.2 193.0L158.0 193.1L162.8 194.6L167.6 197.2L172.4 200.3L177.2 203.5L182.0 206.3L186.8 208.2L191.6 208.8L196.4 208.0L201.2 206.1L206.0 203.5L210.8 200.9L215.6 199.5L220.4 200.4L225.2 204.8L230.0 213.2L234.8 225.2L239.6 238.7L244.4 248.9L249.2 247.0L254.0 218.7"/>
<path class="s1" d="M14.0 211.7L18.8 223.9L23.6 231.4L28.4 235.4L33.2 237.2L38.0 237.6L42.8 237.5L47.6 237.2L52.4 237.1L57.2 237.2L62.0 237.6L66.8 238.1L71.6 238.5L76.4 238.6L81.2 238.3L86.0 237.5L90.8 236.0L95.6 233.9L100.4 231.2L105.2 227.9L110.0 224.2L114.8 220.4L119.6 216.5L124.4 212.9L129.2 209.6L134.0 206.8L138.8 204.6L143.6 203.0L148.4 202.0L153.2 201.5L158.0 201.3L162.8 201.2L167.6 201.0L172.4 200.5L177.2 199.3L182.0 197.6L186.8 195.0L191.6 191.9L196.4 188.3L201.2 184.6L206.0 181.4L210.8 179.3L215.6 179.0L220.4 181.1L225.2 185.9L230.0 193.5L234.8 203.2L239.6 213.0L244.4 219.7L249.2 217.6L254.0 198.3"/>
<path class="s1" d="M14.0 216.5L18.8 219.5L23.6 226.8L28.4 234.8L33.2 241.4L38.0 245.7L42.8 247.7L47.6 247.6L52.4 245.9L57.2 243.4L62.0 240.5L66.8 237.8L71.6 235.7L76.4 234.2L81.2 233.6L86.0 233.6L90.8 234.1L95.6 234.9L100.4 235.7L105.2 236.4L110.0 236.5L114.8 236.0L119.6 234.7L124.4 232.6L129.2 229.6L134.0 225.9L138.8 221.6L143.6 216.8L148.4 211.8L153.2 206.7L158.0 201.9L162.8 197.5L167.6 193.6L172.4 190.4L177.2 188.0L182.0 186.4L186.8 185.6L191.6 185.5L196.4 186.2L201.2 187.4L206.0 189.2L210.8 191.5L215.6 194.2L220.4 197.4L225.2 201.1L230.0 205.2L234.8 209.5L239.6 213.8L244.4 217.2L249.2 218.6L254.0 215.7"/>
<path class="s1" d="M14.0 196.3L18.8 200.8L23.6 208.1L28.4 217.0L33.2 226.5L38.0 235.5L42.8 243.5L47.6 250.0L52.4 254.7L57.2 257.5L62.0 258.6L66.8 258.3L71.6 256.7L76.4 254.2L81.2 251.2L86.0 247.9L90.8 244.6L95.6 241.4L100.4 238.6L105.2 236.0L110.0 233.8L114.8 231.7L119.6 229.7L124.4 227.6L129.2 225.2L134.0 222.5L138.8 219.4L143.6 215.7L148.4 211.5L153.2 206.9L158.0 202.1L162.8 197.2L167.6 192.5L172.4 188.3L177.2 184.8L182.0 182.4L186.8 181.2L191.6 181.3L196.4 182.7L201.2 185.2L206.0 188.6L210.8 192.3L215.6 196.0L220.4 199.0L225.2 200.9L230.0 201.6L234.8 201.5L239.6 201.7L244.4 204.6L249.2 214.5L254.0 238.0"/>
<path class="s1" d="M14.0 224.0L18.8 225.0L23.6 232.4L28.4 241.0L33.2 248.0L38.0 252.3L42.8 254.0L47.6 253.4L52.4 251.6L57.2 249.2L62.0 246.8L66.8 245.0L71.6 244.0L76.4 243.7L81.2 244.0L86.0 244.7L90.8 245.3L95.6 245.6L100.4 245.2L105.2 243.9L110.0 241.6L114.8 238.2L119.6 233.9L124.4 228.7L129.2 223.1L134.0 217.2L138.8 211.5L143.6 206.3L148.4 201.7L153.2 198.1L158.0 195.4L162.8 193.7L167.6 192.8L172.4 192.5L177.2 192.6L182.0 192.6L186.8 192.4L191.6 191.8L196.4 190.6L201.2 189.0L206.0 187.2L210.8 185.9L215.6 185.6L220.4 187.2L225.2 191.3L230.0 198.2L234.8 207.4L239.6 217.4L244.4 224.2L249.2 221.3L254.0 197.9"/>
</g>
<path class="s2" d="M14.0 225.2L18.8 227.8L23.6 230.4L28.4 232.8L33.2 235.1L38.0 237.3L42.8 239.2L47.6 240.9L52.4 242.3L57.2 243.3L62.0 244.1L66.8 244.4L71.6 244.4L76.4 244.1L81.2 243.3L86.0 242.2L90.8 240.7L95.6 238.9L100.4 236.8L105.2 234.4L110.0 231.8L114.8 228.9L119.6 225.8L124.4 222.6L129.2 219.3L134.0 216.0L138.8 212.7L143.6 209.4L148.4 206.2L153.2 203.1L158.0 200.2L162.8 197.6L167.6 195.2L172.4 193.1L177.2 191.3L182.0 189.8L186.8 188.7L191.6 187.9L196.4 187.6L201.2 187.6L206.0 187.9L210.8 188.7L215.6 189.7L220.4 191.1L225.2 192.8L230.0 194.7L234.8 196.9L239.6 199.2L244.4 201.6L249.2 204.2L254.0 206.8"/>
<text x="14" y="156" class="t2">Degree 9: each wrong in its own way</text>
<path class="grid" d="M310 248.0H720"/>
<text x="304" y="252" class="t2" text-anchor="end">0</text>
<path class="grid" d="M310 194.5H720"/>
<text x="304" y="198.5" class="t2" text-anchor="end">0.2</text>
<path class="grid" d="M310 141.0H720"/>
<text x="304" y="145" class="t2" text-anchor="end">0.4</text>
<path class="grid" d="M310 87.5H720"/>
<text x="304" y="91.5" class="t2" text-anchor="end">0.6</text>
<path class="grid" d="M310 34.0H720"/>
<text x="304" y="38" class="t2" text-anchor="end">0.8</text>
<text x="310" y="265" class="t2" text-anchor="middle">0</text>
<text x="392" y="265" class="t2" text-anchor="middle">2</text>
<text x="474" y="265" class="t2" text-anchor="middle">4</text>
<text x="556" y="265" class="t2" text-anchor="middle">6</text>
<text x="638" y="265" class="t2" text-anchor="middle">8</text>
<text x="720" y="265" class="t2" text-anchor="middle">10</text>
<path class="axis" d="M310 34V248H720"/>
<text x="515" y="284" class="t2" text-anchor="middle">polynomial degree</text>
<text x="310" y="26" class="t2">mean squared error</text>
<path class="s1" d="M310.0 75.8L351.0 202.7L392.0 202.7L433.0 246.7L474.0 246.7L515.0 248.0L556.0 248.0L597.0 248.0L638.0 248.0L679.0 248.0L720.0 248.0"/>
<path class="s3" d="M310.0 245.1L351.0 242.6L392.0 240.4L433.0 238.2L474.0 235.9L515.0 233.3L556.0 230.6L597.0 227.4L638.0 223.5L679.0 217.8L720.0 207.0"/>
<path class="axis dash" d="M310.0 205.2L351.0 205.2L392.0 205.2L433.0 205.2L474.0 205.2L515.0 205.2L556.0 205.2L597.0 205.2L638.0 205.2L679.0 205.2L720.0 205.2"/>
<path class="s2" d="M310.0 34.0L351.0 154.5L392.0 152.3L433.0 194.1L474.0 191.8L515.0 190.5L556.0 187.8L597.0 184.6L638.0 180.7L679.0 174.9L720.0 164.2"/>
<circle class="f2" cx="433" cy="194.1" r="5"/>
<text x="437.1" y="165.1" class="th">lowest at degree 3</text>
<text x="646.2" y="154.7" class="th" text-anchor="end">total</text>
<text x="416.6" y="220.6" class="t2">squared bias</text>
<text x="621.6" y="245.5" class="t2">variance</text>
<text x="717.9" y="199.2" class="t2" text-anchor="end">noise floor 0.16</text>
</svg>
<figcaption>Computed from 4,000 training sets: 15 fixed inputs with fresh noise each time. Left: 20 of the fits against the true curve (orange). Right: averaged over inputs, squared bias falls in steps while variance climbs. Their sum plus the noise is lowest at degree 3.</figcaption>
</figure>

You see only one training set, so you never observe bias and variance separately. What you can observe is the pair of curves in the next figure: error on the training points, and error on data held back from them.

{% include lab.html id="overfitting" title="Fit a polynomial, then overfit it" caption="The degree-11 curve passes close to all 15 points and is nearly 80 times worse on new data than degree 3. Drag across the right-hand plot to change the degree. Then try each cure on the overfitted model: raise the number of points to 100, or move the ridge penalty to about 0.01. With no penalty, push the degree past the line marked 'fits every point' and watch the error on new data explode and then come back down, though here it never beats degree 3." %}

The three cures for the overfitted model are visible there: more data, a smaller model, or a penalty on large coefficients. None of them requires knowing the true curve.

### Double Descent and Benign Overfitting

Modern overparameterized models do not follow the U-curve. As capacity grows past the **interpolation threshold**, the point where the model can fit the training set exactly, test error peaks and then falls again, often below the classical optimum. This **double descent** was described by Belkin et al. (2019) and shown for deep networks, both as a function of model size and of training epochs, by Nakkiran et al. (2019).

<figure class="fig">
<svg viewBox="0 0 740 300" role="img" aria-label="Median test error of random-feature regression against number of features: a dip, a spike at 60 features, then a second descent below the first">
<path class="grid" d="M60 240.8H720"/>
<text x="54" y="244.8" class="t2" text-anchor="end">0.1</text>
<path class="grid" d="M60 170.5H720"/>
<text x="54" y="174.5" class="t2" text-anchor="end">1</text>
<path class="grid" d="M60 100.3H720"/>
<text x="54" y="104.3" class="t2" text-anchor="end">10</text>
<path class="grid" d="M60 30.0H720"/>
<text x="54" y="34" class="t2" text-anchor="end">100</text>
<text x="151.4" y="261" class="t2" text-anchor="middle">10</text>
<text x="330" y="261" class="t2" text-anchor="middle">60</text>
<text x="380.9" y="261" class="t2" text-anchor="middle"></text>
<text x="610.5" y="261" class="t2" text-anchor="middle">1,000</text>
<text x="720" y="261" class="t2" text-anchor="middle">3,000</text>
<path class="axis" d="M60 30V244H720"/>
<text x="390" y="280" class="t2" text-anchor="middle">number of random features (parameters fitted)</text>
<text x="60" y="22" class="t2">mean squared error</text>
<path class="axis dash" d="M330.0 30V244"/>
<text x="338" y="42" class="t2">60 parameters = 60 training points</text>
<path class="s2" d="M60.0 169.2L82.2 170.9L100.4 172.4L115.8 174.0L140.8 175.1L151.4 176.6L169.5 178.5L184.9 179.3L198.2 182.4L215.3 183.6L230.0 183.2L242.7 184.6L260.9 181.8L276.2 178.6L289.6 178.5L305.6 168.5L321.3 140.0L323.1 133.6L326.6 116.3L330.0 63.6L333.3 112.3L336.4 129.3L338.0 141.4L352.2 163.7L367.0 176.9L381.9 182.1L397.4 186.3L413.0 189.5L428.4 191.1L443.8 193.8L459.1 194.8L474.2 196.0L489.8 196.9L505.2 197.5L520.4 198.4L535.8 198.6L551.2 198.6L566.4 199.2L581.9 199.5L597.2 199.5L612.5 199.7L627.9 200.2L643.2 200.1L658.6 200.1L673.9 200.3L689.3 200.2L704.7 200.4L720.0 200.8"/>
<path class="s3 dash" d="M60.0 169.2L82.2 171.0L100.4 172.4L115.8 174.0L140.8 175.4L151.4 176.8L169.5 179.2L184.9 179.8L198.2 183.2L215.3 184.7L230.0 186.8L242.7 188.2L260.9 189.1L276.2 191.9L289.6 192.7L305.6 195.5L321.3 196.5L323.1 197.0L326.6 198.1L330.0 199.1L333.3 198.7L336.4 198.7L338.0 199.3L352.2 201.3L367.0 202.8L381.9 204.7L397.4 205.1L413.0 206.0L428.4 207.1L443.8 207.6L459.1 207.9L474.2 208.1L489.8 208.7L505.2 209.1L520.4 209.7L535.8 209.9L551.2 209.8L566.4 210.2L581.9 210.3L597.2 210.2L612.5 210.2L627.9 210.5L643.2 210.5L658.6 210.5L673.9 210.4L689.3 210.1L704.7 210.1L720.0 210.1"/>
<path class="s1" d="M60.0 172.7L82.2 176.2L100.4 177.7L115.8 180.1L140.8 182.7L151.4 186.4L169.5 193.1L184.9 198.5L198.2 200.9L215.3 208.3L230.0 214.6L242.7 219.3L260.9 229.4L276.2 238.3"/>
<text x="644" y="188.1" text-anchor="middle">no regularization</text>
<text x="204.3" y="156.4" class="th" text-anchor="middle">test error</text>
<text x="421.3" y="225.5" class="t2">with a ridge penalty</text>
<text x="100.4" y="219.6" class="t2">training error</text>
</svg>
<figcaption>Computed, not a sketch: least squares on random ReLU features of 60 noisy training points in 12 dimensions, median of 40 runs. With as many parameters as points there is exactly one way to fit the noise, and it is a violent one. With thousands of parameters the solver can pick a gentle one. A small ridge penalty (dashed) removes the spike.</figcaption>
</figure>

The bias–variance identity still holds. What changes is that among the many interpolating solutions, gradient descent is implicitly biased toward low-norm, smooth ones, and extra parameters let it find smoother interpolants. When the noise is absorbed in many directions that barely affect predictions, fitting noisy labels exactly does little harm (**benign overfitting**). In the figure the unregularized model ends at an error of 0.37, against 0.63 for the best small model, and a small ridge penalty does better still (0.27) without ever passing through the spike. The theory is covered in [AI Mathematics: double descent](../../advanced/ai-mathematics/#double-descent-and-benign-overfitting) and [Deep Learning Theory](deep-learning-theory.html).

## Generalization Theory

Generalization bounds make "not too much capacity" precise. They all follow one pattern: with probability at least $1 - \delta$ over the draw of the sample, for every $h \in \mathcal{H}$,

$$R(h) \le \hat{R}_n(h) + \text{(capacity term shrinking with } n\text{)}.$$

This is **uniform convergence**. If it holds, minimizing training error is safe.

### PAC Learning

The *Probably Approximately Correct* framework defines learnability. A class $\mathcal{H}$ is PAC-learnable if some algorithm, for any $\varepsilon, \delta \in (0,1)$, returns with probability at least $1 - \delta$ a hypothesis with risk at most $\varepsilon$, using a number of samples polynomial in $1/\varepsilon$ and $1/\delta$. For a **finite** class in the realizable case, a union bound is enough. A hypothesis with true error above $\varepsilon$ survives $n$ independent samples with probability at most $(1-\varepsilon)^n \le e^{-\varepsilon n}$. Summing over $|\mathcal{H}|$ candidates shows that

$$n \ge \frac{1}{\varepsilon}\left(\ln|\mathcal{H}| + \ln\frac{1}{\delta}\right)$$

samples make it unlikely (probability below $\delta$) that any hypothesis that fits the training data perfectly still has error above $\varepsilon$.

As an example, take rules that are conjunctions over 20 yes/no features, where each feature must be true, must be false, or is ignored. There are $3^{20} \approx 3.5$ billion such rules, yet $\ln|\mathcal{H}|$ is only 22. For $\varepsilon = 0.05$ and $\delta = 0.01$, the bound asks for $(22.0 + 4.6)/0.05 \approx 532$ examples. The cost of a larger class is logarithmic in its size.

### VC Dimension

For infinite binary classes, $\ln|\mathcal{H}|$ is replaced by the **VC dimension** $d_{VC}$, the size of the largest point set that $\mathcal{H}$ can **shatter** (label in all $2^{d_{VC}}$ ways). Linear classifiers in $\mathbb{R}^d$ have $d_{VC} = d + 1$. One standard form of the VC bound is

$$R(h) \le \hat{R}_n(h) + \sqrt{\frac{d_{VC}\big(\ln(2n/d_{VC}) + 1\big) + \ln(4/\delta)}{n}}.$$

The gap shrinks like $\sqrt{d_{VC}/n}$, so more capacity needs proportionally more data. For a linear classifier on 20 features ($d_{VC} = 21$) with 10,000 examples and $\delta = 0.01$, the square root comes to 0.13. The bound holds for every possible distribution, so on real problems the actual gap is usually much smaller. The **fundamental theorem of statistical learning** says that a binary class is PAC-learnable if and only if its VC dimension is finite.

### Rademacher Complexity

**Rademacher complexity** is a sharper capacity measure that depends on the data. Given samples $x_1, \dots, x_n$ and independent random signs $\sigma_i \in \{-1, +1\}$, the empirical Rademacher complexity of a real-valued class $\mathcal{F}$ is

$$\hat{\mathfrak{R}}_n(\mathcal{F}) = \mathbb{E}_{\sigma}\left[\sup_{f \in \mathcal{F}} \frac{1}{n}\sum_{i=1}^{n} \sigma_i\, f(x_i)\right],$$

which measures how well the class can correlate with random noise. For losses bounded in $[0, 1]$, with probability at least $1 - \delta$,

$$R(h) \le \hat{R}_n(h) + 2\,\hat{\mathfrak{R}}_n(\mathcal{F}) + 3\sqrt{\frac{\ln(2/\delta)}{2n}}.$$

Here $\mathcal{F}$ is the loss class induced by $\mathcal{H}$. Because it adapts to the data distribution and handles real-valued outputs, Rademacher complexity gives the margin-based bounds used for SVMs and norm-based bounds for neural networks.

### Comparing Capacity Measures

| Measure | Depends on data? | Typical use | Limitation |
|---------|------------------|-------------|------------|
| $\ln\lvert\mathcal{H}\rvert$ | No | Finite classes, rule learning | Useless for continuous parameters |
| VC dimension | No | Binary classifiers, PAC theory | Worst-case; vacuous for large networks |
| Rademacher complexity | Yes | Margin bounds, kernel methods | Hard to compute exactly for deep nets |
| PAC-Bayes | Yes (via a posterior) | Stochastic or flat-minimum networks | Needs a prior and posterior over weights |

Parameter-counting bounds are **vacuous** for modern networks: a network with more parameters than training points can fit random labels (Zhang et al., 2017), yet it generalizes on real labels. Explaining this requires norm-based, compression, or PAC-Bayes arguments, covered in [AI Mathematics](../../advanced/ai-mathematics/#statistical-learning-theory).

## Model Selection and Validation

Bounds say what is guaranteed in the worst case. Held-out evaluation measures what is happening on a given dataset.

| Protocol | How it works | When to use |
|----------|--------------|-------------|
| Train / validation / test split | Fit on train, tune on validation, report once on test | Large datasets, deep learning |
| $k$-fold cross-validation | Rotate each of $k$ folds as the validation set and average | Small and medium tabular data; $k = 5$ or $10$ is standard |
| Leave-one-out | $k = n$ | Very small data, or models with a closed-form shortcut such as ridge; nearly unbiased, otherwise expensive |
| Stratified $k$-fold | Folds keep class proportions | Imbalanced classification |
| Grouped $k$-fold | All samples from one group (patient, user) stay in the same fold | Correlated samples |
| Time-series split | Train on the past, validate on the future, in expanding windows | Temporal data; random shuffling leaks the future |
| Nested cross-validation | Inner loop tunes hyperparameters, outer loop estimates error | Unbiased error estimate when tuning on small data |

**Data leakage** is the most common way validation goes wrong. It happens whenever information from validation or test data reaches training, for example by fitting a scaler or feature selector on the full dataset, putting near-duplicate samples in different folds, or tuning repeatedly against the test set. Fitting all preprocessing inside the cross-validation loop, for instance with a scikit-learn `Pipeline`, prevents the first case:

```python
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)

# The scaler is refit on each training fold, so no statistics leak from validation folds.
pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
param_grid = {"logisticregression__alpha": [0.1, 1, 10, 100]}   # scikit-learn 1.10+; before that, C = 1/alpha

inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=1)

# Nested CV: GridSearchCV tunes alpha on inner folds; cross_val_score estimates error on outer folds.
search = GridSearchCV(pipe, param_grid, cv=inner)
scores = cross_val_score(search, X, y, cv=outer)
print(f"accuracy: {scores.mean():.3f} +/- {scores.std():.3f}")
```

## Optimization

Learning theory says a good hypothesis exists in the class. Optimization finds it by minimizing the (regularized) empirical risk $\mathcal{L}(\theta)$.

### Gradient Descent and Convexity

The basic update moves the parameters against the gradient with learning rate $\eta$:

$$\theta_{t+1} = \theta_t - \eta\,\nabla_\theta \mathcal{L}(\theta_t).$$

A function is **convex** if its graph lies below every chord:

$$f\big(\lambda x + (1-\lambda) y\big) \le \lambda f(x) + (1-\lambda) f(y), \qquad \lambda \in [0,1].$$

For convex functions every local minimum is global, and a zero gradient proves optimality. A twice-differentiable $f$ is convex if and only if its Hessian is positive semidefinite, $\nabla^2 f \succeq 0$. Least squares, logistic regression, and the SVM hinge loss are convex, which is why those methods train reliably. Deep networks are non-convex and full of saddle points, yet gradient methods still work well on them. [Deep Learning Theory](deep-learning-theory.html#the-optimization-landscape) discusses why.

Convergence rates depend on the problem class. Here $L$ is the smoothness constant (Lipschitz constant of the gradient) and $\mu$ is the strong-convexity constant:

| Setting | Method | Rate on $f(\theta_t) - f^\star$ |
|---------|--------|----------------------------------|
| Convex, $L$-smooth | Gradient descent, $\eta = 1/L$ | $O(1/t)$ |
| Convex, $L$-smooth | Nesterov accelerated gradient | $O(1/t^2)$, optimal for first-order methods |
| $\mu$-strongly convex, $L$-smooth | Gradient descent | $O\big((1 - \mu/L)^t\big)$, linear |
| Convex, stochastic gradients | SGD with decaying $\eta_t$ | $O(1/\sqrt{t})$ |

The ratio $\kappa = L/\mu$ is the **condition number**. Ill-conditioned problems, with long narrow valleys, converge slowly, and much of optimizer design (momentum, adaptive scaling, normalization layers, preconditioning) is about working around poor conditioning. The [optimization page](../../math/optimization.html) has a figure that races gradient descent, momentum, and Adam down such a valley.

### Stochastic Gradient Descent and Momentum

Computing the full gradient over millions of examples at every step is wasteful. **SGD** uses an unbiased estimate from a mini-batch $B_t$:

$$\theta_{t+1} = \theta_t - \eta_t\, \nabla_\theta \mathcal{L}_{B_t}(\theta_t), \qquad \mathbb{E}\big[\nabla \mathcal{L}_{B}\big] = \nabla \mathcal{L}.$$

Gradient noise slows asymptotic convergence, but it also helps escape saddle points and biases training toward flatter minima, which tend to generalize better. The noise scale grows with $\eta / |B|$. This is why the learning rate is usually scaled up with batch size, roughly linearly for SGD, up to a critical batch size beyond which larger batches stop helping.

**Momentum** keeps an exponentially decaying average of past gradients. It damps oscillation across steep directions and speeds progress along consistent ones:

$$v_{t+1} = \beta\, v_t + \nabla_\theta \mathcal{L}(\theta_t), \qquad \theta_{t+1} = \theta_t - \eta\, v_{t+1}.$$

**Nesterov momentum** evaluates the gradient at the look-ahead point $\theta_t - \eta\beta v_t$, which gives the accelerated rate in the table above.

### Adam and AdamW

**Adam** keeps running estimates of the first moment $m_t$ and the uncentered second moment $v_t$ of the gradient $g_t$, both computed element-wise:

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1)\, g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2)\, g_t^2.$$

Both start at zero, so early estimates are biased toward zero. Adam corrects them with $\hat{m}_t = m_t / (1 - \beta_1^t)$ and $\hat{v}_t = v_t / (1 - \beta_2^t)$. Dividing by $\sqrt{\hat{v}_t}$ gives each parameter its own step size: large where gradients are consistent and small where they are noisy.

**AdamW** (Loshchilov and Hutter, 2019) applies weight decay directly to the weights instead of adding an L2 term to the gradient. With plain Adam, an L2 penalty is rescaled by $\sqrt{\hat{v}_t}$ and no longer acts as uniform shrinkage:

$$\theta_{t+1} = \theta_t - \eta\left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda\,\theta_t\right).$$

AdamW with $\beta_1 = 0.9$, $\beta_2$ between $0.95$ and $0.999$, and gradient clipping is the default optimizer for transformers. Its main drawback is memory: it stores two extra values per parameter.

### Learning-Rate Schedules

The learning rate is the most important hyperparameter, and in modern training it changes over time.

<figure class="fig">
<svg viewBox="0 0 740 230" role="img" aria-label="Learning rate over training for warmup with cosine decay, warmup stable decay, and step decay">
<path class="grid" d="M44 174.0H240"/>
<text x="38" y="178" class="t2" text-anchor="end">0</text>
<path class="grid" d="M44 110.4H240"/>
<text x="38" y="114.4" class="t2" text-anchor="end">0.5</text>
<path class="grid" d="M44 46.7H240"/>
<text x="38" y="50.73" class="t2" text-anchor="end">1</text>
<text x="44" y="191" class="t2" text-anchor="middle">0%</text>
<text x="142" y="191" class="t2" text-anchor="middle">50%</text>
<text x="240" y="191" class="t2" text-anchor="middle">100%</text>
<path class="axis" d="M44 34V174H240"/>
<text x="142" y="210" class="t2" text-anchor="middle">fraction of training</text>
<text x="44" y="26" class="t2">relative rate</text>
<path class="s1" d="M44.0 174.0L44.8 160.7L45.6 147.5L46.5 134.2L47.3 121.0L48.1 107.7L48.9 94.5L49.7 81.2L50.5 67.9L51.4 54.7L52.2 46.7L53.0 46.7L53.8 46.8L54.6 46.8L55.4 46.8L56.2 46.9L57.1 47.0L57.9 47.0L58.7 47.1L59.5 47.2L60.3 47.3L61.1 47.5L62.0 47.6L62.8 47.7L63.6 47.9L64.4 48.1L65.2 48.2L66.0 48.4L66.9 48.6L67.7 48.8L68.5 49.1L69.3 49.3L70.1 49.5L71.0 49.8L71.8 50.0L72.6 50.3L73.4 50.6L74.2 50.9L75.0 51.2L75.8 51.5L76.7 51.8L77.5 52.2L78.3 52.5L79.1 52.9L79.9 53.3L80.8 53.6L81.6 54.0L82.4 54.4L83.2 54.8L84.0 55.2L84.8 55.7L85.7 56.1L86.5 56.6L87.3 57.0L88.1 57.5L88.9 57.9L89.7 58.4L90.5 58.9L91.4 59.4L92.2 59.9L93.0 60.4L93.8 61.0L94.6 61.5L95.5 62.1L96.3 62.6L97.1 63.2L97.9 63.7L98.7 64.3L99.5 64.9L100.3 65.5L101.2 66.1L102.0 66.7L102.8 67.3L103.6 67.9L104.4 68.6L105.2 69.2L106.1 69.9L106.9 70.5L107.7 71.2L108.5 71.8L109.3 72.5L110.2 73.2L111.0 73.9L111.8 74.6L112.6 75.3L113.4 76.0L114.2 76.7L115.0 77.4L115.9 78.1L116.7 78.8L117.5 79.6L118.3 80.3L119.1 81.0L120.0 81.8L120.8 82.5L121.6 83.3L122.4 84.0L123.2 84.8L124.0 85.6L124.8 86.4L125.7 87.1L126.5 87.9L127.3 88.7L128.1 89.5L128.9 90.3L129.8 91.1L130.6 91.9L131.4 92.7L132.2 93.5L133.0 94.3L133.8 95.1L134.6 95.9L135.5 96.7L136.3 97.5L137.1 98.3L137.9 99.1L138.7 99.9L139.6 100.8L140.4 101.6L141.2 102.4L142.0 103.2L142.8 104.1L143.6 104.9L144.4 105.7L145.3 106.5L146.1 107.3L146.9 108.2L147.7 109.0L148.5 109.8L149.3 110.6L150.2 111.5L151.0 112.3L151.8 113.1L152.6 113.9L153.4 114.7L154.2 115.6L155.1 116.4L155.9 117.2L156.7 118.0L157.5 118.8L158.3 119.6L159.2 120.4L160.0 121.2L160.8 122.0L161.6 122.8L162.4 123.6L163.2 124.4L164.1 125.2L164.9 126.0L165.7 126.8L166.5 127.5L167.3 128.3L168.1 129.1L168.9 129.9L169.8 130.6L170.6 131.4L171.4 132.1L172.2 132.9L173.0 133.6L173.8 134.4L174.7 135.1L175.5 135.8L176.3 136.5L177.1 137.3L177.9 138.0L178.8 138.7L179.6 139.4L180.4 140.1L181.2 140.8L182.0 141.5L182.8 142.1L183.7 142.8L184.5 143.5L185.3 144.1L186.1 144.8L186.9 145.4L187.7 146.0L188.6 146.7L189.4 147.3L190.2 147.9L191.0 148.5L191.8 149.1L192.6 149.7L193.4 150.3L194.3 150.9L195.1 151.4L195.9 152.0L196.7 152.5L197.5 153.1L198.3 153.6L199.2 154.1L200.0 154.6L200.8 155.1L201.6 155.6L202.4 156.1L203.2 156.6L204.1 157.1L204.9 157.5L205.7 158.0L206.5 158.4L207.3 158.9L208.2 159.3L209.0 159.7L209.8 160.1L210.6 160.5L211.4 160.9L212.2 161.3L213.0 161.6L213.9 162.0L214.7 162.3L215.5 162.6L216.3 163.0L217.1 163.3L217.9 163.6L218.8 163.9L219.6 164.2L220.4 164.4L221.2 164.7L222.0 164.9L222.8 165.2L223.7 165.4L224.5 165.6L225.3 165.8L226.1 166.0L226.9 166.2L227.8 166.4L228.6 166.5L229.4 166.7L230.2 166.8L231.0 167.0L231.8 167.1L232.7 167.2L233.5 167.3L234.3 167.4L235.1 167.4L235.9 167.5L236.7 167.5L237.5 167.6L238.4 167.6L239.2 167.6L240.0 167.6"/>
<text x="174" y="26" class="th" text-anchor="middle">Warmup + cosine</text>
<path class="grid" d="M282 174.0H478"/>
<text x="276" y="178" class="t2" text-anchor="end">0</text>
<path class="grid" d="M282 110.4H478"/>
<text x="276" y="114.4" class="t2" text-anchor="end">0.5</text>
<path class="grid" d="M282 46.7H478"/>
<text x="276" y="50.73" class="t2" text-anchor="end">1</text>
<text x="282" y="191" class="t2" text-anchor="middle">0%</text>
<text x="380" y="191" class="t2" text-anchor="middle">50%</text>
<text x="478" y="191" class="t2" text-anchor="middle">100%</text>
<path class="axis" d="M282 34V174H478"/>
<text x="380" y="210" class="t2" text-anchor="middle">fraction of training</text>
<path class="s1" d="M282.0 174.0L282.8 160.7L283.6 147.5L284.4 134.2L285.3 121.0L286.1 107.7L286.9 94.5L287.7 81.2L288.5 67.9L289.4 54.7L290.2 46.7L291.0 46.7L291.8 46.7L292.6 46.7L293.4 46.7L294.2 46.7L295.1 46.7L295.9 46.7L296.7 46.7L297.5 46.7L298.3 46.7L299.1 46.7L300.0 46.7L300.8 46.7L301.6 46.7L302.4 46.7L303.2 46.7L304.1 46.7L304.9 46.7L305.7 46.7L306.5 46.7L307.3 46.7L308.1 46.7L308.9 46.7L309.8 46.7L310.6 46.7L311.4 46.7L312.2 46.7L313.0 46.7L313.9 46.7L314.7 46.7L315.5 46.7L316.3 46.7L317.1 46.7L317.9 46.7L318.8 46.7L319.6 46.7L320.4 46.7L321.2 46.7L322.0 46.7L322.8 46.7L323.6 46.7L324.5 46.7L325.3 46.7L326.1 46.7L326.9 46.7L327.7 46.7L328.6 46.7L329.4 46.7L330.2 46.7L331.0 46.7L331.8 46.7L332.6 46.7L333.4 46.7L334.3 46.7L335.1 46.7L335.9 46.7L336.7 46.7L337.5 46.7L338.4 46.7L339.2 46.7L340.0 46.7L340.8 46.7L341.6 46.7L342.4 46.7L343.2 46.7L344.1 46.7L344.9 46.7L345.7 46.7L346.5 46.7L347.3 46.7L348.1 46.7L349.0 46.7L349.8 46.7L350.6 46.7L351.4 46.7L352.2 46.7L353.1 46.7L353.9 46.7L354.7 46.7L355.5 46.7L356.3 46.7L357.1 46.7L357.9 46.7L358.8 46.7L359.6 46.7L360.4 46.7L361.2 46.7L362.0 46.7L362.9 46.7L363.7 46.7L364.5 46.7L365.3 46.7L366.1 46.7L366.9 46.7L367.8 46.7L368.6 46.7L369.4 46.7L370.2 46.7L371.0 46.7L371.8 46.7L372.6 46.7L373.5 46.7L374.3 46.7L375.1 46.7L375.9 46.7L376.7 46.7L377.6 46.7L378.4 46.7L379.2 46.7L380.0 46.7L380.8 46.7L381.6 46.7L382.4 46.7L383.3 46.7L384.1 46.7L384.9 46.7L385.7 46.7L386.5 46.7L387.4 46.7L388.2 46.7L389.0 46.7L389.8 46.7L390.6 46.7L391.4 46.7L392.2 46.7L393.1 46.7L393.9 46.7L394.7 46.7L395.5 46.7L396.3 46.7L397.1 46.7L398.0 46.7L398.8 46.7L399.6 46.7L400.4 46.7L401.2 46.7L402.1 46.7L402.9 46.7L403.7 46.7L404.5 46.7L405.3 46.7L406.1 46.7L406.9 46.7L407.8 46.7L408.6 46.7L409.4 46.7L410.2 46.7L411.0 46.7L411.9 46.7L412.7 46.7L413.5 46.7L414.3 46.7L415.1 46.7L415.9 46.7L416.8 46.7L417.6 46.7L418.4 46.7L419.2 46.7L420.0 46.7L420.8 46.7L421.6 46.7L422.5 46.7L423.3 46.7L424.1 46.7L424.9 46.7L425.7 46.7L426.6 46.7L427.4 46.7L428.2 46.7L429.0 46.7L429.8 46.7L430.6 46.7L431.4 46.7L432.3 46.7L433.1 46.7L433.9 46.7L434.7 46.7L435.5 46.7L436.4 46.7L437.2 46.7L438.0 46.7L438.8 46.7L439.6 46.7L440.4 46.7L441.2 46.7L442.1 46.7L442.9 46.7L443.7 46.7L444.5 46.7L445.3 46.7L446.1 46.7L447.0 46.7L447.8 46.7L448.6 46.7L449.4 50.3L450.2 53.8L451.0 57.3L451.9 60.9L452.7 64.4L453.5 67.9L454.3 71.5L455.1 75.0L455.9 78.5L456.8 82.1L457.6 85.6L458.4 89.2L459.2 92.7L460.0 96.2L460.9 99.8L461.7 103.3L462.5 106.8L463.3 110.4L464.1 113.9L464.9 117.4L465.8 121.0L466.6 124.5L467.4 128.0L468.2 131.6L469.0 135.1L469.8 138.6L470.6 142.2L471.5 145.7L472.3 149.3L473.1 152.8L473.9 156.3L474.7 159.9L475.5 163.4L476.4 166.9L477.2 170.5L478.0 174.0"/>
<text x="380" y="24" class="th" text-anchor="middle">Warmup, stable, decay</text>
<path class="grid" d="M520 174.0H716"/>
<text x="514" y="178" class="t2" text-anchor="end">0</text>
<path class="grid" d="M520 110.4H716"/>
<text x="514" y="114.4" class="t2" text-anchor="end">0.5</text>
<path class="grid" d="M520 46.7H716"/>
<text x="514" y="50.73" class="t2" text-anchor="end">1</text>
<text x="520" y="191" class="t2" text-anchor="middle">0%</text>
<text x="618" y="191" class="t2" text-anchor="middle">50%</text>
<text x="716" y="191" class="t2" text-anchor="middle">100%</text>
<path class="axis" d="M520 34V174H716"/>
<text x="618" y="210" class="t2" text-anchor="middle">fraction of training</text>
<path class="s1" d="M520.0 46.7L520.8 46.7L521.6 46.7L522.5 46.7L523.3 46.7L524.1 46.7L524.9 46.7L525.7 46.7L526.5 46.7L527.4 46.7L528.2 46.7L529.0 46.7L529.8 46.7L530.6 46.7L531.4 46.7L532.2 46.7L533.1 46.7L533.9 46.7L534.7 46.7L535.5 46.7L536.3 46.7L537.1 46.7L538.0 46.7L538.8 46.7L539.6 46.7L540.4 46.7L541.2 46.7L542.0 46.7L542.9 46.7L543.7 46.7L544.5 46.7L545.3 46.7L546.1 46.7L547.0 46.7L547.8 46.7L548.6 46.7L549.4 46.7L550.2 46.7L551.0 46.7L551.9 46.7L552.7 46.7L553.5 46.7L554.3 46.7L555.1 46.7L555.9 46.7L556.8 46.7L557.6 46.7L558.4 46.7L559.2 46.7L560.0 46.7L560.8 46.7L561.6 46.7L562.5 46.7L563.3 46.7L564.1 46.7L564.9 46.7L565.7 46.7L566.5 46.7L567.4 46.7L568.2 46.7L569.0 46.7L569.8 46.7L570.6 46.7L571.5 46.7L572.3 46.7L573.1 46.7L573.9 46.7L574.7 46.7L575.5 46.7L576.4 46.7L577.2 46.7L578.0 46.7L578.8 46.7L579.6 46.7L580.4 46.7L581.2 46.7L582.1 46.7L582.9 46.7L583.7 46.7L584.5 46.7L585.3 46.7L586.1 46.7L587.0 46.7L587.8 46.7L588.6 46.7L589.4 46.7L590.2 46.7L591.0 46.7L591.9 46.7L592.7 46.7L593.5 46.7L594.3 46.7L595.1 46.7L596.0 46.7L596.8 46.7L597.6 46.7L598.4 46.7L599.2 46.7L600.0 46.7L600.9 46.7L601.7 46.7L602.5 46.7L603.3 46.7L604.1 46.7L604.9 46.7L605.8 46.7L606.6 46.7L607.4 46.7L608.2 46.7L609.0 46.7L609.8 46.7L610.6 46.7L611.5 46.7L612.3 46.7L613.1 46.7L613.9 46.7L614.7 46.7L615.5 46.7L616.4 46.7L617.2 46.7L618.0 161.3L618.8 161.3L619.6 161.3L620.5 161.3L621.3 161.3L622.1 161.3L622.9 161.3L623.7 161.3L624.5 161.3L625.4 161.3L626.2 161.3L627.0 161.3L627.8 161.3L628.6 161.3L629.4 161.3L630.2 161.3L631.1 161.3L631.9 161.3L632.7 161.3L633.5 161.3L634.3 161.3L635.1 161.3L636.0 161.3L636.8 161.3L637.6 161.3L638.4 161.3L639.2 161.3L640.0 161.3L640.9 161.3L641.7 161.3L642.5 161.3L643.3 161.3L644.1 161.3L645.0 161.3L645.8 161.3L646.6 161.3L647.4 161.3L648.2 161.3L649.0 161.3L649.9 161.3L650.7 161.3L651.5 161.3L652.3 161.3L653.1 161.3L653.9 161.3L654.8 161.3L655.6 161.3L656.4 161.3L657.2 161.3L658.0 161.3L658.8 161.3L659.6 161.3L660.5 161.3L661.3 161.3L662.1 161.3L662.9 161.3L663.7 161.3L664.5 161.3L665.4 161.3L666.2 161.3L667.0 172.7L667.8 172.7L668.6 172.7L669.5 172.7L670.3 172.7L671.1 172.7L671.9 172.7L672.7 172.7L673.5 172.7L674.4 172.7L675.2 172.7L676.0 172.7L676.8 172.7L677.6 172.7L678.4 172.7L679.2 172.7L680.1 172.7L680.9 172.7L681.7 172.7L682.5 172.7L683.3 172.7L684.1 172.7L685.0 172.7L685.8 172.7L686.6 172.7L687.4 172.7L688.2 172.7L689.0 172.7L689.9 172.7L690.7 172.7L691.5 172.7L692.3 172.7L693.1 172.7L694.0 172.7L694.8 172.7L695.6 172.7L696.4 172.7L697.2 172.7L698.0 172.7L698.9 172.7L699.7 172.7L700.5 172.7L701.3 172.7L702.1 172.7L702.9 172.7L703.8 172.7L704.6 172.7L705.4 172.7L706.2 172.7L707.0 172.7L707.8 172.7L708.6 172.7L709.5 172.7L710.3 172.7L711.1 172.7L711.9 172.7L712.7 172.7L713.5 172.7L714.4 172.7L715.2 172.7L716.0 172.7"/>
<text x="618" y="24" class="th" text-anchor="middle">Step decay</text>
</svg>
<figcaption>Three schedules drawn to scale. The flat middle of the second one is what lets a run be extended, or branched into several decay phases from one checkpoint.</figcaption>
</figure>

- **Warmup** raises $\eta$ linearly over the first few hundred to few thousand steps. This avoids instability while Adam's second-moment estimates are still unreliable.
- **Cosine decay** then lowers $\eta$ along a half cosine to a small final value. Warmup followed by cosine decay has long been the default for transformer pretraining.
- **Warmup–stable–decay (WSD)**, also called trapezoidal, keeps $\eta$ constant for most of training and decays quickly at the end. Because training does not need a fixed end point, a run can be continued, or branched into several decay phases from one checkpoint, which is useful for scaling-law studies and continued pretraining.
- **Step decay** and **one-cycle** schedules remain common for CNNs trained with SGD.

### Newer Optimizers

Since 2023 several alternatives to AdamW have been adopted in large-scale training.

| Optimizer | Idea | Notes |
|-----------|------|-------|
| **Lion** (Chen et al., 2023) | Updates with the *sign* of an interpolated momentum | Found by program search; stores one state instead of two; needs a smaller learning rate than AdamW |
| **Shampoo / SOAP** | Kronecker-factored preconditioning, an approximation to full-matrix AdaGrad | Stronger per-step progress at higher compute and memory cost; SOAP runs Adam in Shampoo's eigenbasis |
| **Muon** (Jordan et al., 2024) | Orthogonalizes the momentum of each 2-D weight matrix with a few Newton–Schulz iterations, so the update has uniform singular values | Used for hidden-layer matrices, with AdamW for embeddings, output head, and scalar parameters. Moonshot AI's "Muon is Scalable for LLM Training" (2025) reported about 2x compute efficiency over AdamW in compute-optimal training |
| **Schedule-Free** (Defazio et al., 2024) | Replaces the decay schedule with iterate averaging | No need to set the training length in advance |

None of these has replaced AdamW everywhere. Reported gains depend heavily on how carefully the AdamW baseline was tuned. The theory behind these methods is covered in [AI Mathematics: adaptive and modern optimizers](../../advanced/ai-mathematics/#adaptive-and-modern-optimizers).

## Regularization

Regularization accepts a little bias in exchange for a larger cut in variance, by limiting how much of the model's capacity is used.

| Technique | Mechanism | Effect |
|-----------|-----------|--------|
| **L2 / ridge / weight decay** | Adds $\frac{\lambda}{2}\lVert\theta\rVert_2^2$ | Shrinks weights smoothly. For least squares, $\hat{\theta} = (X^\top X + \lambda I)^{-1} X^\top y$, and the $\lambda I$ term also fixes ill-conditioning |
| **L1 / lasso** | Adds $\lambda \lVert\theta\rVert_1$ | The corners of the L1 ball push many weights to exactly zero, giving sparse models that select features |
| **Elastic net** | Mix of L1 and L2 | Sparsity with stability when features are correlated |
| **Early stopping** | Stops training when validation loss is lowest | For linear models trained by gradient descent, roughly equivalent to L2 |
| **Dropout** | Randomly zeroes activations during training | Acts like an average over many subnetworks and discourages co-adaptation |
| **Data augmentation** | Trains on label-preserving transformations | Encodes known invariances; often the strongest regularizer for vision and audio |
| **Label smoothing** | Replaces one-hot targets with $1 - \epsilon$ on the true class | Discourages overconfident logits and improves calibration |

<figure class="fig">
<svg viewBox="0 0 740 300" role="img" aria-label="Elliptical error contours touching a round constraint region off-axis and a diamond-shaped region at a corner">
<path class="axis" d="M20 184.0H350M115.0 34V284"/>
<clipPath id="lg0"><rect x="20" y="34" width="330" height="250"/></clipPath>
<path class="w1" d="M177.5 184.0L177.5 181.8L177.3 179.6L177.2 177.5L176.9 175.3L176.6 173.1L176.1 171.0L175.6 168.9L175.1 166.8L174.4 164.7L173.7 162.6L172.9 160.6L172.1 158.6L171.2 156.6L170.2 154.7L169.1 152.8L168.0 150.9L166.8 149.1L165.6 147.3L164.3 145.5L162.9 143.8L161.4 142.2L160.0 140.6L158.4 139.0L156.8 137.6L155.2 136.1L153.5 134.7L151.7 133.4L149.9 132.2L148.1 131.0L146.2 129.9L144.3 128.8L142.4 127.8L140.4 126.9L138.4 126.1L136.4 125.3L134.3 124.6L132.2 123.9L130.1 123.4L128.0 122.9L125.9 122.4L123.7 122.1L121.5 121.8L119.4 121.7L117.2 121.5L115.0 121.5L112.8 121.5L110.6 121.7L108.5 121.8L106.3 122.1L104.1 122.4L102.0 122.9L99.9 123.4L97.8 123.9L95.7 124.6L93.6 125.3L91.6 126.1L89.6 126.9L87.6 127.8L85.7 128.8L83.8 129.9L81.9 131.0L80.1 132.2L78.3 133.4L76.5 134.7L74.8 136.1L73.2 137.6L71.6 139.0L70.0 140.6L68.6 142.2L67.1 143.8L65.7 145.5L64.4 147.3L63.2 149.1L62.0 150.9L60.9 152.8L59.8 154.7L58.8 156.6L57.9 158.6L57.1 160.6L56.3 162.6L55.6 164.7L54.9 166.8L54.4 168.9L53.9 171.0L53.4 173.1L53.1 175.3L52.8 177.5L52.7 179.6L52.5 181.8L52.5 184.0L52.5 186.2L52.7 188.4L52.8 190.5L53.1 192.7L53.4 194.9L53.9 197.0L54.4 199.1L54.9 201.2L55.6 203.3L56.3 205.4L57.1 207.4L57.9 209.4L58.8 211.4L59.8 213.3L60.9 215.2L62.0 217.1L63.2 218.9L64.4 220.7L65.7 222.5L67.1 224.2L68.6 225.8L70.0 227.4L71.6 229.0L73.2 230.4L74.8 231.9L76.5 233.3L78.3 234.6L80.1 235.8L81.9 237.0L83.7 238.1L85.7 239.2L87.6 240.2L89.6 241.1L91.6 241.9L93.6 242.7L95.7 243.4L97.8 244.1L99.9 244.6L102.0 245.1L104.1 245.6L106.3 245.9L108.5 246.2L110.6 246.3L112.8 246.5L115.0 246.5L117.2 246.5L119.4 246.3L121.5 246.2L123.7 245.9L125.9 245.6L128.0 245.1L130.1 244.6L132.2 244.1L134.3 243.4L136.4 242.7L138.4 241.9L140.4 241.1L142.4 240.2L144.3 239.2L146.2 238.1L148.1 237.0L149.9 235.8L151.7 234.6L153.5 233.3L155.2 231.9L156.8 230.4L158.4 229.0L160.0 227.4L161.4 225.8L162.9 224.2L164.3 222.5L165.6 220.7L166.8 218.9L168.0 217.1L169.1 215.3L170.2 213.3L171.2 211.4L172.1 209.4L172.9 207.4L173.7 205.4L174.4 203.3L175.1 201.2L175.6 199.1L176.1 197.0L176.6 194.9L176.9 192.7L177.2 190.5L177.3 188.4L177.5 186.2L177.5 184.0Z"/>
<g clip-path="url(#lg0)">
<path class="s2 dash" d="M292.7 198.5L291.1 199.3L289.4 200.1L287.7 200.8L285.9 201.4L284.0 201.9L282.1 202.3L280.2 202.5L278.2 202.7L276.2 202.8L274.2 202.8L272.1 202.6L270.0 202.4L267.9 202.1L265.7 201.6L263.5 201.1L261.3 200.4L259.1 199.7L256.8 198.9L254.6 197.9L252.3 196.9L250.0 195.8L247.7 194.5L245.4 193.2L243.2 191.8L240.9 190.3L238.6 188.7L236.4 187.0L234.1 185.3L231.9 183.5L229.7 181.5L227.5 179.5L225.3 177.5L223.1 175.3L221.0 173.1L218.9 170.9L216.9 168.5L214.8 166.1L212.9 163.7L210.9 161.1L209.0 158.6L207.2 156.0L205.4 153.3L203.6 150.6L201.9 147.8L200.3 145.1L198.7 142.3L197.1 139.4L195.6 136.6L194.2 133.7L192.9 130.8L191.6 127.8L190.4 124.9L189.2 122.0L188.1 119.0L187.1 116.1L186.2 113.1L185.3 110.2L184.5 107.3L183.8 104.3L183.2 101.4L182.6 98.6L182.1 95.7L181.7 92.9L181.4 90.1L181.1 87.3L181.0 84.6L180.9 81.9L180.9 79.3L180.9 76.7L181.1 74.2L181.3 71.7L181.6 69.3L182.0 66.9L182.5 64.6L183.0 62.4L183.6 60.2L184.3 58.1L185.1 56.1L185.9 54.1L186.8 52.2L187.8 50.5L188.9 48.7L190.0 47.1L191.2 45.6L192.5 44.1L193.8 42.8L195.2 41.5L196.7 40.3L198.2 39.3L199.8 38.3L201.4 37.4L203.1 36.6L204.8 35.9L206.6 35.3L208.5 34.9L210.4 34.5L212.3 34.2L214.3 34.0L216.3 34.0L218.3 34.0L220.4 34.1L222.5 34.4L224.6 34.7L226.8 35.1L229.0 35.7L231.2 36.3L233.4 37.1L235.7 37.9L237.9 38.8L240.2 39.9L242.5 41.0L244.8 42.2L247.1 43.5L249.3 44.9L251.6 46.4L253.9 48.0L256.1 49.7L258.4 51.5L260.6 53.3L262.8 55.2L265.0 57.2L267.2 59.3L269.4 61.4L271.5 63.6L273.6 65.9L275.6 68.2L277.7 70.6L279.6 73.1L281.6 75.6L283.5 78.2L285.3 80.8L287.1 83.5L288.9 86.2L290.6 88.9L292.2 91.7L293.8 94.5L295.4 97.3L296.9 100.2L298.3 103.1L299.6 106.0L300.9 108.9L302.1 111.8L303.3 114.8L304.4 117.7L305.4 120.7L306.3 123.6L307.2 126.6L308.0 129.5L308.7 132.4L309.3 135.3L309.9 138.2L310.4 141.0L310.8 143.9L311.1 146.6L311.4 149.4L311.5 152.1L311.6 154.8L311.6 157.4L311.6 160.0L311.4 162.6L311.2 165.1L310.9 167.5L310.5 169.8L310.0 172.1L309.5 174.4L308.9 176.6L308.2 178.7L307.4 180.7L306.6 182.6L305.7 184.5L304.7 186.3L303.6 188.0L302.5 189.6L301.3 191.2L300.0 192.6L298.7 194.0L297.3 195.2L295.8 196.4L294.3 197.5L292.7 198.5"/>
</g>
<g clip-path="url(#lg0)">
<path class="s2" d="M319.7 245.0L317.2 246.4L314.5 247.6L311.7 248.7L308.9 249.6L306.0 250.4L303.0 251.0L300.0 251.5L296.8 251.7L293.7 251.9L290.4 251.8L287.1 251.6L283.8 251.2L280.4 250.7L277.0 250.0L273.5 249.1L270.0 248.1L266.5 247.0L263.0 245.6L259.4 244.1L255.8 242.5L252.2 240.7L248.6 238.8L245.0 236.7L241.4 234.5L237.8 232.1L234.2 229.6L230.6 227.0L227.0 224.2L223.5 221.3L220.0 218.2L216.5 215.1L213.1 211.8L209.7 208.4L206.3 204.9L203.0 201.3L199.8 197.6L196.6 193.9L193.5 190.0L190.4 186.0L187.4 181.9L184.5 177.8L181.6 173.6L178.8 169.3L176.1 165.0L173.5 160.6L171.0 156.1L168.6 151.6L166.2 147.1L164.0 142.5L161.9 138.0L159.8 133.3L157.9 128.7L156.1 124.0L154.4 119.4L152.8 114.7L151.3 110.1L149.9 105.4L148.7 100.8L147.5 96.2L146.5 91.6L145.6 87.1L144.9 82.6L144.2 78.1L143.7 73.7L143.3 69.3L143.0 65.0L142.9 60.8L142.9 56.6L143.0 52.5L143.2 48.5L143.6 44.6L144.0 40.7L144.7 37.0L145.4 33.4L146.2 29.8L147.2 26.4L148.3 23.1L149.5 19.9L150.9 16.8L152.3 13.8L153.9 11.0L155.6 8.3L157.3 5.7L159.2 3.3L161.2 1.0L163.4 -1.2L165.6 -3.2L167.9 -5.0L170.3 -6.7L172.8 -8.3L175.3 -9.7L178.0 -10.9L180.8 -12.0L183.6 -12.9L186.5 -13.7L189.5 -14.3L192.5 -14.7L195.7 -15.0L198.8 -15.1L202.1 -15.1L205.4 -14.8L208.7 -14.5L212.1 -13.9L215.5 -13.3L219.0 -12.4L222.5 -11.4L226.0 -10.2L229.5 -8.9L233.1 -7.4L236.7 -5.8L240.3 -4.0L243.9 -2.0L247.5 0.0L251.1 2.3L254.7 4.6L258.3 7.2L261.9 9.8L265.5 12.6L269.0 15.5L272.5 18.5L276.0 21.7L279.4 24.9L282.8 28.3L286.2 31.8L289.5 35.4L292.7 39.1L295.9 42.9L299.0 46.8L302.1 50.8L305.1 54.8L308.0 59.0L310.9 63.2L313.7 67.4L316.4 71.8L319.0 76.2L321.5 80.6L323.9 85.1L326.3 89.6L328.5 94.2L330.6 98.8L332.7 103.4L334.6 108.1L336.4 112.7L338.1 117.4L339.7 122.0L341.2 126.7L342.6 131.3L343.8 136.0L345.0 140.6L346.0 145.1L346.9 149.7L347.6 154.2L348.3 158.7L348.8 163.1L349.2 167.4L349.5 171.7L349.6 176.0L349.6 180.1L349.5 184.2L349.3 188.3L348.9 192.2L348.5 196.0L347.8 199.8L347.1 203.4L346.3 206.9L345.3 210.4L344.2 213.7L343.0 216.9L341.6 220.0L340.2 222.9L338.6 225.8L336.9 228.5L335.2 231.0L333.3 233.5L331.3 235.8L329.1 237.9L326.9 239.9L324.6 241.8L322.2 243.5L319.7 245.0"/>
</g>
<circle class="head" cx="246.3" cy="118.4" r="4"/>
<text x="246.3" y="107" class="t2" text-anchor="middle">least squares</text>
<circle class="fa" cx="170.2" cy="154.7" r="6"/>
<text x="185" y="20" class="th" text-anchor="middle">L2: contact anywhere on the circle</text>
<text x="348" y="178" class="ti" text-anchor="end">w<tspan dy="4">1</tspan></text>
<text x="107" y="46" class="ti" text-anchor="end">w<tspan dy="4">2</tspan></text>
<text x="160.2" y="159.7" class="th" text-anchor="end">(0.88, 0.47)</text>
<path class="axis" d="M390 184.0H720M485.0 34V284"/>
<clipPath id="lg1"><rect x="390" y="34" width="330" height="250"/></clipPath>
<path class="w1" d="M547.5 184.0L485.0 121.5L422.5 184.0L485.0 246.5Z"/>
<g clip-path="url(#lg1)">
<path class="s2 dash" d="M667.8 207.2L666.0 208.2L664.1 209.1L662.2 209.8L660.2 210.5L658.2 211.0L656.1 211.4L653.9 211.7L651.7 211.9L649.5 212.0L647.2 212.0L644.9 211.8L642.6 211.6L640.2 211.2L637.8 210.7L635.4 210.1L632.9 209.4L630.5 208.6L628.0 207.7L625.5 206.6L622.9 205.5L620.4 204.2L617.9 202.9L615.4 201.4L612.8 199.8L610.3 198.2L607.8 196.4L605.3 194.6L602.8 192.6L600.3 190.6L597.8 188.4L595.4 186.2L593.0 183.9L590.6 181.6L588.3 179.1L585.9 176.6L583.7 174.0L581.4 171.3L579.2 168.6L577.1 165.8L575.0 163.0L572.9 160.1L570.9 157.1L568.9 154.1L567.1 151.1L565.2 148.0L563.5 144.9L561.8 141.7L560.1 138.5L558.5 135.3L557.0 132.1L555.6 128.9L554.3 125.6L553.0 122.4L551.8 119.1L550.7 115.8L549.6 112.6L548.7 109.3L547.8 106.0L547.0 102.8L546.3 99.6L545.7 96.4L545.1 93.2L544.7 90.1L544.3 87.0L544.0 84.0L543.8 80.9L543.7 78.0L543.7 75.0L543.8 72.2L544.0 69.4L544.2 66.6L544.5 63.9L545.0 61.3L545.5 58.7L546.1 56.2L546.8 53.8L547.5 51.5L548.4 49.3L549.3 47.1L550.4 45.0L551.4 43.0L552.6 41.1L553.9 39.3L555.2 37.6L556.6 36.0L558.1 34.5L559.6 33.1L561.3 31.8L562.9 30.6L564.7 29.5L566.5 28.6L568.4 27.7L570.3 26.9L572.3 26.3L574.3 25.7L576.4 25.3L578.6 25.0L580.8 24.8L583.0 24.7L585.3 24.8L587.6 24.9L589.9 25.2L592.3 25.5L594.7 26.0L597.1 26.6L599.6 27.3L602.0 28.2L604.5 29.1L607.0 30.1L609.6 31.3L612.1 32.5L614.6 33.9L617.1 35.4L619.7 36.9L622.2 38.6L624.7 40.3L627.2 42.2L629.7 44.1L632.2 46.2L634.7 48.3L637.1 50.5L639.5 52.8L641.9 55.2L644.2 57.6L646.6 60.2L648.8 62.8L651.1 65.4L653.3 68.2L655.4 70.9L657.5 73.8L659.6 76.7L661.6 79.6L663.6 82.6L665.4 85.7L667.3 88.8L669.0 91.9L670.7 95.0L672.4 98.2L674.0 101.4L675.5 104.6L676.9 107.9L678.2 111.1L679.5 114.4L680.7 117.7L681.8 120.9L682.9 124.2L683.8 127.5L684.7 130.7L685.5 133.9L686.2 137.2L686.8 140.3L687.4 143.5L687.8 146.6L688.2 149.7L688.5 152.8L688.7 155.8L688.8 158.8L688.8 161.7L688.7 164.6L688.5 167.4L688.3 170.2L688.0 172.8L687.5 175.5L687.0 178.0L686.4 180.5L685.7 182.9L685.0 185.2L684.1 187.5L683.2 189.7L682.1 191.7L681.1 193.7L679.9 195.6L678.6 197.4L677.3 199.1L675.9 200.7L674.4 202.2L672.9 203.6L671.2 204.9L669.6 206.1L667.8 207.2"/>
</g>
<g clip-path="url(#lg1)">
<path class="s2" d="M697.8 258.8L694.9 260.4L691.9 261.8L688.9 263.0L685.7 264.0L682.5 264.8L679.2 265.5L675.8 266.0L672.4 266.3L668.8 266.4L665.3 266.4L661.6 266.2L657.9 265.7L654.2 265.2L650.3 264.4L646.5 263.4L642.6 262.3L638.7 261.0L634.8 259.5L630.8 257.9L626.8 256.1L622.8 254.1L618.8 251.9L614.8 249.6L610.8 247.2L606.8 244.5L602.9 241.8L598.9 238.8L594.9 235.7L591.0 232.5L587.1 229.2L583.3 225.7L579.5 222.0L575.7 218.3L572.0 214.4L568.3 210.4L564.7 206.3L561.2 202.1L557.7 197.8L554.3 193.4L551.0 188.9L547.7 184.3L544.5 179.6L541.5 174.9L538.5 170.1L535.6 165.2L532.8 160.3L530.1 155.3L527.5 150.3L525.0 145.2L522.6 140.1L520.4 135.0L518.2 129.8L516.2 124.7L514.3 119.5L512.6 114.3L510.9 109.2L509.4 104.0L508.0 98.9L506.7 93.8L505.6 88.7L504.6 83.6L503.8 78.6L503.1 73.7L502.5 68.8L502.0 63.9L501.7 59.2L501.6 54.5L501.6 49.9L501.7 45.3L501.9 40.9L502.3 36.5L502.9 32.3L503.6 28.1L504.4 24.1L505.3 20.1L506.4 16.3L507.6 12.6L509.0 9.1L510.4 5.7L512.1 2.4L513.8 -0.8L515.7 -3.7L517.6 -6.6L519.7 -9.3L522.0 -11.8L524.3 -14.2L526.7 -16.4L529.3 -18.5L532.0 -20.4L534.7 -22.1L537.6 -23.6L540.6 -25.0L543.6 -26.2L546.8 -27.2L550.0 -28.1L553.3 -28.8L556.7 -29.2L560.1 -29.6L563.7 -29.7L567.2 -29.6L570.9 -29.4L574.6 -29.0L578.3 -28.4L582.2 -27.6L586.0 -26.7L589.9 -25.6L593.8 -24.3L597.7 -22.8L601.7 -21.1L605.7 -19.3L609.7 -17.3L613.7 -15.2L617.7 -12.9L621.7 -10.4L625.7 -7.8L629.6 -5.0L633.6 -2.1L637.6 1.0L641.5 4.2L645.4 7.6L649.2 11.1L653.0 14.7L656.8 18.5L660.5 22.3L664.2 26.3L667.8 30.4L671.3 34.6L674.8 39.0L678.2 43.4L681.5 47.9L684.8 52.5L688.0 57.1L691.0 61.9L694.0 66.7L696.9 71.6L699.7 76.5L702.4 81.5L705.0 86.5L707.5 91.6L709.9 96.7L712.1 101.8L714.3 106.9L716.3 112.1L718.2 117.3L719.9 122.4L721.6 127.6L723.1 132.7L724.5 137.9L725.8 143.0L726.9 148.1L727.9 153.1L728.7 158.1L729.4 163.1L730.0 168.0L730.5 172.8L730.8 177.6L730.9 182.3L730.9 186.9L730.8 191.4L730.6 195.9L730.2 200.2L729.6 204.5L728.9 208.6L728.1 212.7L727.2 216.6L726.1 220.4L724.9 224.1L723.5 227.7L722.1 231.1L720.4 234.4L718.7 237.5L716.8 240.5L714.9 243.3L712.8 246.0L710.5 248.6L708.2 251.0L705.8 253.2L703.2 255.2L700.5 257.1L697.8 258.8"/>
</g>
<circle class="head" cx="616.2" cy="118.4" r="4"/>
<text x="616.2" y="107" class="t2" text-anchor="middle">least squares</text>
<circle class="fa" cx="547.5" cy="184" r="6"/>
<text x="555" y="20" class="th" text-anchor="middle">L1: contact at a corner</text>
<text x="718" y="178" class="ti" text-anchor="end">w<tspan dy="4">1</tspan></text>
<text x="477" y="46" class="ti" text-anchor="end">w<tspan dy="4">2</tspan></text>
<text x="525" y="176" class="th" text-anchor="end">(1.00, 0.00)</text>
</svg>
<figcaption>The orange ellipses join weights with equal training error; the blue region holds the weights a fixed penalty budget allows. The solution (large dot) is where the smallest ellipse touches the region. On the diamond that is usually a corner, where one weight is exactly zero.</figcaption>
</figure>

From a Bayesian point of view, L2 regularization is MAP estimation with a Gaussian prior on the weights, and L1 corresponds to a Laplace prior. The strength $\lambda$ encodes how confident the prior is, and it is chosen by validation like any other hyperparameter.

Code: [generalization bounds and convex optimizers (proximal gradient, accelerated gradient, ADMM)](https://github.com/andrewaltimit/Documentation/blob/main/github-pages/code-examples/technology/ai/machine_learning_foundations.py).

## Kernel Methods {#the-kernel-trick-making-linear-methods-powerful}

Linear models are convex, fast, and well understood, but they can only draw linear boundaries. Kernel methods keep the linear algorithm and change the feature space. A disc of one class inside a ring of another cannot be separated by a line, but adding the feature $\lVert x \rVert^2$ makes it easy.

<figure class="fig">
<svg viewBox="0 0 740 280" role="img" aria-label="A disc of points inside a ring cannot be split by a line. Plotted with squared radius as a new axis, a straight line separates them">
<defs><marker id="kl" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10Z"/></marker></defs>
<path class="grid" d="M20 144.0H250M135.0 34V254"/>
<circle class="f1" cx="145.1" cy="171.7" r="4.2"/>
<circle class="f1" cx="150.2" cy="183.3" r="4.2"/>
<circle class="f1" cx="105.6" cy="146.8" r="4.2"/>
<circle class="f1" cx="126" cy="105.2" r="4.2"/>
<circle class="f1" cx="170.3" cy="131.7" r="4.2"/>
<circle class="f1" cx="100.5" cy="113.4" r="4.2"/>
<circle class="f1" cx="95.03" cy="118.5" r="4.2"/>
<circle class="f1" cx="174.1" cy="132.7" r="4.2"/>
<circle class="f1" cx="176" cy="131.2" r="4.2"/>
<circle class="f1" cx="153.7" cy="144.1" r="4.2"/>
<circle class="f1" cx="111.7" cy="176.5" r="4.2"/>
<circle class="f1" cx="139.3" cy="100.8" r="4.2"/>
<circle class="f1" cx="107.2" cy="132.1" r="4.2"/>
<circle class="f1" cx="170.1" cy="149.7" r="4.2"/>
<circle class="f1" cx="161.5" cy="163.6" r="4.2"/>
<circle class="f1" cx="161.1" cy="182.3" r="4.2"/>
<circle class="f1" cx="114" cy="127.4" r="4.2"/>
<circle class="f1" cx="104.7" cy="142.7" r="4.2"/>
<circle class="f1" cx="134.4" cy="145.3" r="4.2"/>
<circle class="f1" cx="163.8" cy="132.6" r="4.2"/>
<circle class="f1" cx="99.29" cy="156.8" r="4.2"/>
<circle class="f1" cx="128.8" cy="98.83" r="4.2"/>
<circle class="f1" cx="168.4" cy="175.1" r="4.2"/>
<circle class="f1" cx="160.2" cy="133.4" r="4.2"/>
<circle class="f1" cx="114.5" cy="186.3" r="4.2"/>
<circle class="f1" cx="149.2" cy="158.9" r="4.2"/>
<circle class="f1" cx="141.2" cy="101.7" r="4.2"/>
<circle class="f1" cx="150" cy="155.4" r="4.2"/>
<circle class="f1" cx="156.1" cy="165.6" r="4.2"/>
<circle class="f1" cx="147.9" cy="142.5" r="4.2"/>
<rect class="f2" x="105.96" y="232.95" width="6.8" height="6.8"/>
<rect class="f2" x="227.86" y="139.88" width="6.8" height="6.8"/>
<rect class="f2" x="56.332" y="142.17" width="6.8" height="6.8"/>
<rect class="f2" x="51.329" y="107.35" width="6.8" height="6.8"/>
<rect class="f2" x="154.44" y="66.185" width="6.8" height="6.8"/>
<rect class="f2" x="92.585" y="65.07" width="6.8" height="6.8"/>
<rect class="f2" x="162" y="221.85" width="6.8" height="6.8"/>
<rect class="f2" x="101.49" y="73.699" width="6.8" height="6.8"/>
<rect class="f2" x="189.29" y="63.332" width="6.8" height="6.8"/>
<rect class="f2" x="106.32" y="214.9" width="6.8" height="6.8"/>
<rect class="f2" x="51.345" y="114.1" width="6.8" height="6.8"/>
<rect class="f2" x="153.63" y="208.95" width="6.8" height="6.8"/>
<rect class="f2" x="138.06" y="70.808" width="6.8" height="6.8"/>
<rect class="f2" x="98.922" y="71.921" width="6.8" height="6.8"/>
<rect class="f2" x="156.7" y="216.94" width="6.8" height="6.8"/>
<rect class="f2" x="32.416" y="144.94" width="6.8" height="6.8"/>
<rect class="f2" x="33.565" y="144.48" width="6.8" height="6.8"/>
<rect class="f2" x="139.02" y="56.502" width="6.8" height="6.8"/>
<rect class="f2" x="216.12" y="132.97" width="6.8" height="6.8"/>
<rect class="f2" x="215.01" y="177.27" width="6.8" height="6.8"/>
<rect class="f2" x="214.98" y="91.426" width="6.8" height="6.8"/>
<rect class="f2" x="177.26" y="206.89" width="6.8" height="6.8"/>
<rect class="f2" x="67.368" y="71.367" width="6.8" height="6.8"/>
<rect class="f2" x="210.87" y="165.43" width="6.8" height="6.8"/>
<rect class="f2" x="59.696" y="88.724" width="6.8" height="6.8"/>
<rect class="f2" x="217.72" y="176.42" width="6.8" height="6.8"/>
<rect class="f2" x="50.625" y="169.99" width="6.8" height="6.8"/>
<rect class="f2" x="137.3" y="50.051" width="6.8" height="6.8"/>
<rect class="f2" x="126.63" y="231.39" width="6.8" height="6.8"/>
<rect class="f2" x="99.031" y="203" width="6.8" height="6.8"/>
<rect class="f2" x="102.59" y="205.78" width="6.8" height="6.8"/>
<rect class="f2" x="57.977" y="123.82" width="6.8" height="6.8"/>
<rect class="f2" x="145.22" y="65.38" width="6.8" height="6.8"/>
<rect class="f2" x="82.733" y="199.52" width="6.8" height="6.8"/>
<rect class="f2" x="188.31" y="96.059" width="6.8" height="6.8"/>
<rect class="f2" x="104.03" y="212.13" width="6.8" height="6.8"/>
<rect class="f2" x="72.693" y="206.77" width="6.8" height="6.8"/>
<rect class="f2" x="61.646" y="72.958" width="6.8" height="6.8"/>
<rect class="f2" x="156.12" y="217.37" width="6.8" height="6.8"/>
<rect class="f2" x="159.91" y="64.565" width="6.8" height="6.8"/>
<circle class="sa dash" cx="135" cy="144" r="60.5"/>
<text x="135" y="20" class="th" text-anchor="middle">Original features</text>
<text x="250" y="138" class="ti" text-anchor="end">x<tspan dy="4">1</tspan></text>
<text x="141" y="44" class="ti">x<tspan dy="4">2</tspan></text>
<path class="edge" d="M268 144H336" marker-end="url(#kl)"/>
<text x="302" y="134" class="t2" text-anchor="middle">add a feature</text>
<path class="grid" d="M385 234.0H720"/>
<text x="379" y="238" class="t2" text-anchor="end">0</text>
<path class="grid" d="M385 150.7H720"/>
<text x="379" y="154.7" class="t2" text-anchor="end">1</text>
<path class="grid" d="M385 67.3H720"/>
<text x="379" y="71.33" class="t2" text-anchor="end">2</text>
<text x="454" y="251" class="t2" text-anchor="middle">-1</text>
<text x="552.5" y="251" class="t2" text-anchor="middle">0</text>
<text x="651" y="251" class="t2" text-anchor="middle">1</text>
<path class="axis" d="M385 34V234H720"/>
<circle class="f1" cx="567.2" cy="217.7" r="4.2"/>
<circle class="f1" cx="574.7" cy="200.8" r="4.2"/>
<circle class="f1" cx="509.7" cy="218.1" r="4.2"/>
<circle class="f1" cx="539.4" cy="204.3" r="4.2"/>
<circle class="f1" cx="603.9" cy="208.5" r="4.2"/>
<circle class="f1" cx="502.3" cy="194.8" r="4.2"/>
<circle class="f1" cx="494.3" cy="192.7" r="4.2"/>
<circle class="f1" cx="609.4" cy="203.8" r="4.2"/>
<circle class="f1" cx="612.2" cy="200.3" r="4.2"/>
<circle class="f1" cx="579.7" cy="227.6" r="4.2"/>
<circle class="f1" cx="518.6" cy="204.3" r="4.2"/>
<circle class="f1" cx="558.7" cy="198.7" r="4.2"/>
<circle class="f1" cx="512" cy="217.3" r="4.2"/>
<circle class="f1" cx="603.6" cy="210.9" r="4.2"/>
<circle class="f1" cx="591.1" cy="214" r="4.2"/>
<circle class="f1" cx="590.6" cy="194.1" r="4.2"/>
<circle class="f1" cx="521.9" cy="220.8" r="4.2"/>
<circle class="f1" cx="508.4" cy="217.2" r="4.2"/>
<circle class="f1" cx="551.6" cy="234" r="4.2"/>
<circle class="f1" cx="594.4" cy="216.5" r="4.2"/>
<circle class="f1" cx="500.5" cy="207.7" r="4.2"/>
<circle class="f1" cx="543.4" cy="195" r="4.2"/>
<circle class="f1" cx="601.2" cy="195.5" r="4.2"/>
<circle class="f1" cx="589.2" cy="220.4" r="4.2"/>
<circle class="f1" cx="522.7" cy="192.8" r="4.2"/>
<circle class="f1" cx="573.2" cy="226.2" r="4.2"/>
<circle class="f1" cx="561.5" cy="199.7" r="4.2"/>
<circle class="f1" cx="574.4" cy="227.4" r="4.2"/>
<circle class="f1" cx="583.3" cy="217.1" r="4.2"/>
<circle class="f1" cx="571.3" cy="230.9" r="4.2"/>
<rect class="f2" x="511.76" y="58.731" width="6.8" height="6.8"/>
<rect class="f2" x="689.3" y="61.866" width="6.8" height="6.8"/>
<rect class="f2" x="439.47" y="127.39" width="6.8" height="6.8"/>
<rect class="f2" x="432.18" y="92.527" width="6.8" height="6.8"/>
<rect class="f2" x="582.37" y="117.27" width="6.8" height="6.8"/>
<rect class="f2" x="492.27" y="95.917" width="6.8" height="6.8"/>
<rect class="f2" x="593.37" y="89.996" width="6.8" height="6.8"/>
<rect class="f2" x="505.24" y="130.17" width="6.8" height="6.8"/>
<rect class="f2" x="633.13" y="58.047" width="6.8" height="6.8"/>
<rect class="f2" x="512.28" y="115.47" width="6.8" height="6.8"/>
<rect class="f2" x="432.21" y="100.14" width="6.8" height="6.8"/>
<rect class="f2" x="581.18" y="134.16" width="6.8" height="6.8"/>
<rect class="f2" x="558.51" y="138.51" width="6.8" height="6.8"/>
<rect class="f2" x="501.5" y="122.71" width="6.8" height="6.8"/>
<rect class="f2" x="585.67" y="109.85" width="6.8" height="6.8"/>
<rect class="f2" x="404.64" y="51.1" width="6.8" height="6.8"/>
<rect class="f2" x="406.31" y="55.3" width="6.8" height="6.8"/>
<rect class="f2" x="559.91" y="96.989" width="6.8" height="6.8"/>
<rect class="f2" x="672.2" y="99.423" width="6.8" height="6.8"/>
<rect class="f2" x="670.59" y="78.692" width="6.8" height="6.8"/>
<rect class="f2" x="670.55" y="58.653" width="6.8" height="6.8"/>
<rect class="f2" x="615.61" y="110.24" width="6.8" height="6.8"/>
<rect class="f2" x="455.55" y="65.595" width="6.8" height="6.8"/>
<rect class="f2" x="664.56" y="104.62" width="6.8" height="6.8"/>
<rect class="f2" x="444.37" y="85.988" width="6.8" height="6.8"/>
<rect class="f2" x="674.54" y="71.472" width="6.8" height="6.8"/>
<rect class="f2" x="431.16" y="95.001" width="6.8" height="6.8"/>
<rect class="f2" x="557.41" y="76.274" width="6.8" height="6.8"/>
<rect class="f2" x="541.86" y="75.606" width="6.8" height="6.8"/>
<rect class="f2" x="501.66" y="138.27" width="6.8" height="6.8"/>
<rect class="f2" x="506.84" y="135.62" width="6.8" height="6.8"/>
<rect class="f2" x="441.87" y="126.61" width="6.8" height="6.8"/>
<rect class="f2" x="568.94" y="121.13" width="6.8" height="6.8"/>
<rect class="f2" x="477.92" y="122.02" width="6.8" height="6.8"/>
<rect class="f2" x="631.7" y="134.83" width="6.8" height="6.8"/>
<rect class="f2" x="508.94" y="120.82" width="6.8" height="6.8"/>
<rect class="f2" x="463.3" y="85.306" width="6.8" height="6.8"/>
<rect class="f2" x="447.21" y="55.698" width="6.8" height="6.8"/>
<rect class="f2" x="584.81" y="109.14" width="6.8" height="6.8"/>
<rect class="f2" x="590.34" y="107.61" width="6.8" height="6.8"/>
<path class="sa dash" d="M385.0 167.3L720.0 167.3"/>
<text x="552" y="20" class="th" text-anchor="middle">With the squared radius as a new axis</text>
<text x="718" y="185.3" class="t2" text-anchor="end">one straight cut at 0.8</text>
<text x="720" y="251" class="ti" text-anchor="end">x<tspan dy="4">1</tspan></text>
</svg>
<figcaption>The straight cut on the right is the dashed circle on the left. A kernel gives a linear method access to features like this one without ever computing them.</figcaption>
</figure>

### The Kernel Trick

Many algorithms, including the SVM, ridge regression, PCA, and $k$-means, can be written so they use the data only through inner products $\langle x_i, x_j \rangle$. If the inputs are mapped through a feature map $\phi: \mathcal{X} \to \mathcal{F}$ into a high- or even infinite-dimensional space, the same algorithm can run there without ever computing $\phi(x)$. It only needs a **kernel function**

$$k(x, x') = \langle \phi(x), \phi(x') \rangle.$$

A symmetric function $k$ is a valid kernel if and only if every **Gram matrix** $K_{ij} = k(x_i, x_j)$ is positive semidefinite (**Mercer's condition**). In that case $k$ is the inner product of some feature map, whose feature space is a **reproducing kernel Hilbert space (RKHS)**. By the **representer theorem**, the minimizer of a regularized risk in the RKHS has the form $f(x) = \sum_i \alpha_i\, k(x_i, x)$, a weighted sum of kernels centered on the training points.

| Kernel | Formula | Feature space | Notes |
|--------|---------|---------------|-------|
| Linear | $\langle x, x' \rangle$ | The input space | Baseline; best when $d$ is large and $n$ is small |
| Polynomial | $(\langle x, x' \rangle + c)^p$ | All monomials up to degree $p$ | Models feature interactions |
| RBF (Gaussian) | $\exp\!\big(-\lVert x - x' \rVert^2 / 2\sigma^2\big)$ | Infinite-dimensional | Common default; bandwidth $\sigma$ sets how far each point's influence reaches |
| Matérn | Depends on smoothness $\nu$ | Infinite-dimensional | Controls how smooth functions are; standard for Gaussian processes |

Kernel methods need the $n \times n$ Gram matrix, so exact solvers cost $O(n^2)$ memory and up to $O(n^3)$ time. **Random Fourier features** and the **Nyström** method approximate the kernel with an explicit low-dimensional feature map, which brings kernel methods back to linear-time training.

### Support Vector Machines

The SVM is the standard kernel method. For separable data it finds the hyperplane with the largest **margin**, the distance to the nearest points of either class. A large margin is the low-capacity choice that Rademacher margin bounds favor. The soft-margin primal problem is

$$\min_{w, b, \xi}\; \frac{1}{2}\lVert w \rVert^2 + C \sum_{i=1}^{n} \xi_i \quad \text{s.t.}\quad y_i\big(\langle w, \phi(x_i)\rangle + b\big) \ge 1 - \xi_i,\; \xi_i \ge 0,$$

where the slack variables $\xi_i$ allow margin violations and $C$ trades margin width against training errors. The Lagrangian dual uses the data only through inner products, which is where the kernel enters:

$$\max_{\alpha}\; \sum_{i=1}^{n}\alpha_i - \frac{1}{2}\sum_{i,j} \alpha_i \alpha_j\, y_i y_j\, k(x_i, x_j) \quad \text{s.t.}\quad 0 \le \alpha_i \le C,\; \sum_i \alpha_i y_i = 0.$$

The solution is sparse. Only the **support vectors**, the points on or inside the margin, have $\alpha_i > 0$, and the decision function $f(x) = \sum_i \alpha_i y_i\, k(x_i, x) + b$ sums over those points only. The problem is convex (equivalently, hinge loss $\max(0, 1 - y f(x))$ plus an L2 penalty), so its global optimum can be found reliably. Practical usage is covered on [Core ML Algorithms](core-ml-algorithms.html#support-vector-machines).

Kernels also connect to deep learning. In the infinite-width limit, gradient-descent training of a neural network is kernel regression with the **neural tangent kernel**. See [Deep Learning Theory](deep-learning-theory.html#the-neural-tangent-kernel) and [AI Mathematics: kernel methods and RKHS](../../advanced/ai-mathematics/#kernel-methods-and-rkhs).

Code: [kernel ridge regression, kernel PCA, and MMD](https://github.com/andrewaltimit/Documentation/blob/main/github-pages/code-examples/technology/ai/machine_learning_foundations.py#L162).

## Gaussian Processes

A **Gaussian process (GP)** is a probability distribution over functions in which any finite set of function values is jointly Gaussian. A GP regressor predicts both a value and its uncertainty, needs no architecture choices, and works well with little data. That makes GPs the standard surrogate model in **Bayesian optimization**, which is used for hyperparameter tuning and experimental design, and they are also used in geostatistics (as kriging), time series, and robotics.

### Prior and Posterior

A GP is specified by a mean function $m(x)$, usually $0$, and a covariance function $k(x, x')$. The covariance can be any of the positive-semidefinite kernels above:

$$f(x) \sim \mathcal{GP}\big(m(x),\, k(x, x')\big).$$

GP regression is the Bayesian, function-space form of kernel ridge regression. With noisy observations $y = f(X) + \varepsilon$, $\varepsilon \sim \mathcal{N}(0, \sigma_n^2 I)$, the posterior at test inputs $X_\star$ is Gaussian with closed-form moments:

$$\boldsymbol{\mu}_\star = K_{\star X}\big(K_{XX} + \sigma_n^2 I\big)^{-1} y,$$

$$\boldsymbol{\Sigma}_\star = K_{\star\star} - K_{\star X}\big(K_{XX} + \sigma_n^2 I\big)^{-1} K_{X\star}.$$

The posterior mean equals the kernel ridge regression prediction with $\lambda = \sigma_n^2$. The diagonal of $\boldsymbol{\Sigma}_\star$ gives error bars that are narrow near the training data and grow back to the prior variance away from it.

<figure class="fig">
<svg viewBox="0 0 740 270" role="img" aria-label="Gaussian process before and after six observations. The posterior band pinches at the data and widens in the gaps">
<path class="grid" d="M34 192.3H364"/>
<text x="28" y="196.3" class="t2" text-anchor="end">-2</text>
<path class="grid" d="M34 129.0H364"/>
<text x="28" y="133" class="t2" text-anchor="end">0</text>
<path class="grid" d="M34 65.7H364"/>
<text x="28" y="69.67" class="t2" text-anchor="end">2</text>
<text x="34" y="241" class="t2" text-anchor="middle">0</text>
<text x="100" y="241" class="t2" text-anchor="middle">2</text>
<text x="166" y="241" class="t2" text-anchor="middle">4</text>
<text x="232" y="241" class="t2" text-anchor="middle">6</text>
<text x="298" y="241" class="t2" text-anchor="middle">8</text>
<text x="364" y="241" class="t2" text-anchor="middle">10</text>
<path class="axis" d="M34 34V224H364"/>
<text x="199" y="260" class="t2" text-anchor="middle">x</text>
<path class="w1" d="M34.0 66.9L36.1 66.9L38.1 66.9L40.2 66.9L42.2 66.9L44.3 66.9L46.4 66.9L48.4 66.9L50.5 66.9L52.6 66.9L54.6 66.9L56.7 66.9L58.8 66.9L60.8 66.9L62.9 66.9L64.9 66.9L67.0 66.9L69.1 66.9L71.1 66.9L73.2 66.9L75.2 66.9L77.3 66.9L79.4 66.9L81.4 66.9L83.5 66.9L85.6 66.9L87.6 66.9L89.7 66.9L91.8 66.9L93.8 66.9L95.9 66.9L97.9 66.9L100.0 66.9L102.1 66.9L104.1 66.9L106.2 66.9L108.2 66.9L110.3 66.9L112.4 66.9L114.4 66.9L116.5 66.9L118.6 66.9L120.6 66.9L122.7 66.9L124.8 66.9L126.8 66.9L128.9 66.9L130.9 66.9L133.0 66.9L135.1 66.9L137.1 66.9L139.2 66.9L141.2 66.9L143.3 66.9L145.4 66.9L147.4 66.9L149.5 66.9L151.6 66.9L153.6 66.9L155.7 66.9L157.8 66.9L159.8 66.9L161.9 66.9L163.9 66.9L166.0 66.9L168.1 66.9L170.1 66.9L172.2 66.9L174.2 66.9L176.3 66.9L178.4 66.9L180.4 66.9L182.5 66.9L184.6 66.9L186.6 66.9L188.7 66.9L190.8 66.9L192.8 66.9L194.9 66.9L196.9 66.9L199.0 66.9L201.1 66.9L203.1 66.9L205.2 66.9L207.2 66.9L209.3 66.9L211.4 66.9L213.4 66.9L215.5 66.9L217.6 66.9L219.6 66.9L221.7 66.9L223.7 66.9L225.8 66.9L227.9 66.9L229.9 66.9L232.0 66.9L234.1 66.9L236.1 66.9L238.2 66.9L240.2 66.9L242.3 66.9L244.4 66.9L246.4 66.9L248.5 66.9L250.6 66.9L252.6 66.9L254.7 66.9L256.8 66.9L258.8 66.9L260.9 66.9L262.9 66.9L265.0 66.9L267.1 66.9L269.1 66.9L271.2 66.9L273.2 66.9L275.3 66.9L277.4 66.9L279.4 66.9L281.5 66.9L283.6 66.9L285.6 66.9L287.7 66.9L289.8 66.9L291.8 66.9L293.9 66.9L295.9 66.9L298.0 66.9L300.1 66.9L302.1 66.9L304.2 66.9L306.2 66.9L308.3 66.9L310.4 66.9L312.4 66.9L314.5 66.9L316.6 66.9L318.6 66.9L320.7 66.9L322.8 66.9L324.8 66.9L326.9 66.9L328.9 66.9L331.0 66.9L333.1 66.9L335.1 66.9L337.2 66.9L339.2 66.9L341.3 66.9L343.4 66.9L345.4 66.9L347.5 66.9L349.6 66.9L351.6 66.9L353.7 66.9L355.8 66.9L357.8 66.9L359.9 66.9L361.9 66.9L364.0 66.9L364.0 191.1L361.9 191.1L359.9 191.1L357.8 191.1L355.8 191.1L353.7 191.1L351.6 191.1L349.6 191.1L347.5 191.1L345.4 191.1L343.4 191.1L341.3 191.1L339.2 191.1L337.2 191.1L335.1 191.1L333.1 191.1L331.0 191.1L328.9 191.1L326.9 191.1L324.8 191.1L322.8 191.1L320.7 191.1L318.6 191.1L316.6 191.1L314.5 191.1L312.4 191.1L310.4 191.1L308.3 191.1L306.2 191.1L304.2 191.1L302.1 191.1L300.1 191.1L298.0 191.1L295.9 191.1L293.9 191.1L291.8 191.1L289.8 191.1L287.7 191.1L285.6 191.1L283.6 191.1L281.5 191.1L279.4 191.1L277.4 191.1L275.3 191.1L273.2 191.1L271.2 191.1L269.1 191.1L267.1 191.1L265.0 191.1L262.9 191.1L260.9 191.1L258.8 191.1L256.8 191.1L254.7 191.1L252.6 191.1L250.6 191.1L248.5 191.1L246.4 191.1L244.4 191.1L242.3 191.1L240.2 191.1L238.2 191.1L236.1 191.1L234.1 191.1L232.0 191.1L229.9 191.1L227.9 191.1L225.8 191.1L223.7 191.1L221.7 191.1L219.6 191.1L217.6 191.1L215.5 191.1L213.4 191.1L211.4 191.1L209.3 191.1L207.2 191.1L205.2 191.1L203.1 191.1L201.1 191.1L199.0 191.1L196.9 191.1L194.9 191.1L192.8 191.1L190.8 191.1L188.7 191.1L186.6 191.1L184.6 191.1L182.5 191.1L180.4 191.1L178.4 191.1L176.3 191.1L174.2 191.1L172.2 191.1L170.1 191.1L168.1 191.1L166.0 191.1L163.9 191.1L161.9 191.1L159.8 191.1L157.8 191.1L155.7 191.1L153.6 191.1L151.6 191.1L149.5 191.1L147.4 191.1L145.4 191.1L143.3 191.1L141.2 191.1L139.2 191.1L137.1 191.1L135.1 191.1L133.0 191.1L130.9 191.1L128.9 191.1L126.8 191.1L124.8 191.1L122.7 191.1L120.6 191.1L118.6 191.1L116.5 191.1L114.4 191.1L112.4 191.1L110.3 191.1L108.2 191.1L106.2 191.1L104.1 191.1L102.1 191.1L100.0 191.1L97.9 191.1L95.9 191.1L93.8 191.1L91.8 191.1L89.7 191.1L87.6 191.1L85.6 191.1L83.5 191.1L81.4 191.1L79.4 191.1L77.3 191.1L75.2 191.1L73.2 191.1L71.1 191.1L69.1 191.1L67.0 191.1L64.9 191.1L62.9 191.1L60.8 191.1L58.8 191.1L56.7 191.1L54.6 191.1L52.6 191.1L50.5 191.1L48.4 191.1L46.4 191.1L44.3 191.1L42.2 191.1L40.2 191.1L38.1 191.1L36.1 191.1L34.0 191.1Z"/>
<path class="axis" d="M34.0 159.3L36.1 157.7L38.1 156.2L40.2 154.6L42.2 153.2L44.3 151.9L46.4 150.8L48.4 150.0L50.5 149.4L52.6 149.1L54.6 149.2L56.7 149.6L58.8 150.4L60.8 151.6L62.9 153.1L64.9 155.0L67.0 157.2L69.1 159.7L71.1 162.3L73.2 165.1L75.2 168.0L77.3 170.8L79.4 173.6L81.4 176.2L83.5 178.5L85.6 180.6L87.6 182.3L89.7 183.6L91.8 184.4L93.8 184.8L95.9 184.8L97.9 184.3L100.0 183.4L102.1 182.1L104.1 180.4L106.2 178.5L108.2 176.2L110.3 173.8L112.4 171.2L114.4 168.5L116.5 165.7L118.6 163.0L120.6 160.3L122.7 157.8L124.8 155.3L126.8 153.1L128.9 151.0L130.9 149.1L133.0 147.5L135.1 146.1L137.1 144.9L139.2 144.0L141.2 143.3L143.3 142.8L145.4 142.6L147.4 142.5L149.5 142.6L151.6 142.9L153.6 143.3L155.7 143.7L157.8 144.3L159.8 144.9L161.9 145.5L163.9 146.1L166.0 146.7L168.1 147.1L170.1 147.5L172.2 147.7L174.2 147.8L176.3 147.7L178.4 147.5L180.4 147.0L182.5 146.4L184.6 145.7L186.6 144.8L188.7 143.7L190.8 142.6L192.8 141.3L194.9 140.1L196.9 138.8L199.0 137.6L201.1 136.4L203.1 135.4L205.2 134.5L207.2 133.8L209.3 133.2L211.4 132.9L213.4 132.9L215.5 133.0L217.6 133.5L219.6 134.1L221.7 135.0L223.7 136.1L225.8 137.4L227.9 138.8L229.9 140.4L232.0 142.0L234.1 143.7L236.1 145.3L238.2 146.9L240.2 148.4L242.3 149.8L244.4 151.0L246.4 152.0L248.5 152.8L250.6 153.3L252.6 153.5L254.7 153.4L256.8 153.0L258.8 152.3L260.9 151.2L262.9 149.9L265.0 148.2L267.1 146.2L269.1 143.9L271.2 141.4L273.2 138.6L275.3 135.6L277.4 132.5L279.4 129.2L281.5 125.9L283.6 122.5L285.6 119.1L287.7 115.8L289.8 112.5L291.8 109.5L293.9 106.6L295.9 104.0L298.0 101.6L300.1 99.6L302.1 97.9L304.2 96.6L306.2 95.7L308.3 95.2L310.4 95.1L312.4 95.4L314.5 96.0L316.6 97.0L318.6 98.2L320.7 99.7L322.8 101.4L324.8 103.2L326.9 105.1L328.9 107.0L331.0 108.8L333.1 110.5L335.1 112.1L337.2 113.4L339.2 114.5L341.3 115.4L343.4 116.0L345.4 116.3L347.5 116.3L349.6 116.2L351.6 115.8L353.7 115.4L355.8 114.8L357.8 114.2L359.9 113.7L361.9 113.2L364.0 113.0"/>
<path class="axis" d="M34.0 100.7L36.1 100.9L38.1 101.0L40.2 101.2L42.2 101.4L44.3 101.5L46.4 101.8L48.4 102.0L50.5 102.3L52.6 102.6L54.6 103.0L56.7 103.5L58.8 104.1L60.8 104.8L62.9 105.6L64.9 106.6L67.0 107.7L69.1 108.9L71.1 110.3L73.2 111.8L75.2 113.5L77.3 115.4L79.4 117.4L81.4 119.6L83.5 121.9L85.6 124.3L87.6 126.8L89.7 129.5L91.8 132.3L93.8 135.2L95.9 138.2L97.9 141.3L100.0 144.4L102.1 147.5L104.1 150.6L106.2 153.8L108.2 156.9L110.3 159.9L112.4 162.8L114.4 165.5L116.5 168.2L118.6 170.6L120.6 172.8L122.7 174.7L124.8 176.4L126.8 177.8L128.9 178.8L130.9 179.5L133.0 179.9L135.1 179.9L137.1 179.5L139.2 178.8L141.2 177.7L143.3 176.2L145.4 174.5L147.4 172.4L149.5 170.1L151.6 167.6L153.6 164.9L155.7 162.1L157.8 159.3L159.8 156.4L161.9 153.6L163.9 150.9L166.0 148.4L168.1 146.1L170.1 144.0L172.2 142.3L174.2 141.0L176.3 140.0L178.4 139.4L180.4 139.2L182.5 139.4L184.6 139.9L186.6 140.9L188.7 142.1L190.8 143.5L192.8 145.2L194.9 147.1L196.9 149.1L199.0 151.1L201.1 153.2L203.1 155.3L205.2 157.2L207.2 159.1L209.3 160.8L211.4 162.4L213.4 163.8L215.5 165.0L217.6 166.1L219.6 166.9L221.7 167.6L223.7 168.0L225.8 168.3L227.9 168.4L229.9 168.2L232.0 167.9L234.1 167.3L236.1 166.4L238.2 165.4L240.2 164.0L242.3 162.3L244.4 160.4L246.4 158.1L248.5 155.4L250.6 152.4L252.6 149.1L254.7 145.4L256.8 141.4L258.8 137.1L260.9 132.6L262.9 127.7L265.0 122.8L267.1 117.6L269.1 112.4L271.2 107.2L273.2 102.0L275.3 96.9L277.4 92.0L279.4 87.3L281.5 82.8L283.6 78.7L285.6 74.9L287.7 71.5L289.8 68.4L291.8 65.7L293.9 63.4L295.9 61.5L298.0 60.0L300.1 58.8L302.1 57.9L304.2 57.2L306.2 56.9L308.3 56.7L310.4 56.7L312.4 56.8L314.5 57.0L316.6 57.2L318.6 57.6L320.7 57.9L322.8 58.3L324.8 58.7L326.9 59.0L328.9 59.4L331.0 59.8L333.1 60.1L335.1 60.6L337.2 61.0L339.2 61.6L341.3 62.2L343.4 63.0L345.4 63.9L347.5 64.9L349.6 66.2L351.6 67.6L353.7 69.3L355.8 71.2L357.8 73.3L359.9 75.7L361.9 78.3L364.0 81.1"/>
<path class="axis" d="M34.0 98.7L36.1 97.1L38.1 95.6L40.2 94.2L42.2 93.0L44.3 92.0L46.4 91.2L48.4 90.6L50.5 90.2L52.6 90.0L54.6 90.0L56.7 90.2L58.8 90.6L60.8 91.1L62.9 91.8L64.9 92.5L67.0 93.4L69.1 94.3L71.1 95.2L73.2 96.1L75.2 96.9L77.3 97.6L79.4 98.2L81.4 98.6L83.5 98.7L85.6 98.6L87.6 98.2L89.7 97.5L91.8 96.5L93.8 95.1L95.9 93.4L97.9 91.4L100.0 89.1L102.1 86.5L104.1 83.7L106.2 80.7L108.2 77.6L110.3 74.5L112.4 71.4L114.4 68.5L116.5 65.7L118.6 63.2L120.6 61.0L122.7 59.3L124.8 58.0L126.8 57.2L128.9 56.9L130.9 57.1L133.0 57.9L135.1 59.2L137.1 61.0L139.2 63.3L141.2 65.9L143.3 68.9L145.4 72.2L147.4 75.7L149.5 79.3L151.6 83.0L153.6 86.7L155.7 90.3L157.8 93.9L159.8 97.2L161.9 100.4L163.9 103.3L166.0 106.0L168.1 108.4L170.1 110.5L172.2 112.3L174.2 113.8L176.3 115.1L178.4 116.1L180.4 116.8L182.5 117.3L184.6 117.7L186.6 117.8L188.7 117.7L190.8 117.5L192.8 117.2L194.9 116.8L196.9 116.3L199.0 115.7L201.1 115.1L203.1 114.5L205.2 113.9L207.2 113.3L209.3 112.7L211.4 112.3L213.4 112.0L215.5 111.7L217.6 111.6L219.6 111.7L221.7 111.9L223.7 112.3L225.8 112.9L227.9 113.6L229.9 114.4L232.0 115.5L234.1 116.6L236.1 117.9L238.2 119.3L240.2 120.8L242.3 122.4L244.4 124.0L246.4 125.7L248.5 127.4L250.6 129.1L252.6 130.8L254.7 132.4L256.8 134.0L258.8 135.6L260.9 137.1L262.9 138.6L265.0 139.9L267.1 141.1L269.1 142.3L271.2 143.3L273.2 144.1L275.3 144.8L277.4 145.4L279.4 145.7L281.5 146.0L283.6 146.0L285.6 145.9L287.7 145.6L289.8 145.2L291.8 144.7L293.9 144.0L295.9 143.3L298.0 142.5L300.1 141.6L302.1 140.8L304.2 139.9L306.2 139.1L308.3 138.4L310.4 137.7L312.4 137.2L314.5 136.8L316.6 136.6L318.6 136.5L320.7 136.6L322.8 136.9L324.8 137.4L326.9 138.1L328.9 138.9L331.0 139.9L333.1 141.1L335.1 142.5L337.2 144.0L339.2 145.7L341.3 147.5L343.4 149.4L345.4 151.4L347.5 153.6L349.6 155.9L351.6 158.3L353.7 160.8L355.8 163.4L357.8 166.0L359.9 168.8L361.9 171.5L364.0 174.4"/>
<path class="s1" d="M34.0 129.0L36.1 129.0L38.1 129.0L40.2 129.0L42.2 129.0L44.3 129.0L46.4 129.0L48.4 129.0L50.5 129.0L52.6 129.0L54.6 129.0L56.7 129.0L58.8 129.0L60.8 129.0L62.9 129.0L64.9 129.0L67.0 129.0L69.1 129.0L71.1 129.0L73.2 129.0L75.2 129.0L77.3 129.0L79.4 129.0L81.4 129.0L83.5 129.0L85.6 129.0L87.6 129.0L89.7 129.0L91.8 129.0L93.8 129.0L95.9 129.0L97.9 129.0L100.0 129.0L102.1 129.0L104.1 129.0L106.2 129.0L108.2 129.0L110.3 129.0L112.4 129.0L114.4 129.0L116.5 129.0L118.6 129.0L120.6 129.0L122.7 129.0L124.8 129.0L126.8 129.0L128.9 129.0L130.9 129.0L133.0 129.0L135.1 129.0L137.1 129.0L139.2 129.0L141.2 129.0L143.3 129.0L145.4 129.0L147.4 129.0L149.5 129.0L151.6 129.0L153.6 129.0L155.7 129.0L157.8 129.0L159.8 129.0L161.9 129.0L163.9 129.0L166.0 129.0L168.1 129.0L170.1 129.0L172.2 129.0L174.2 129.0L176.3 129.0L178.4 129.0L180.4 129.0L182.5 129.0L184.6 129.0L186.6 129.0L188.7 129.0L190.8 129.0L192.8 129.0L194.9 129.0L196.9 129.0L199.0 129.0L201.1 129.0L203.1 129.0L205.2 129.0L207.2 129.0L209.3 129.0L211.4 129.0L213.4 129.0L215.5 129.0L217.6 129.0L219.6 129.0L221.7 129.0L223.7 129.0L225.8 129.0L227.9 129.0L229.9 129.0L232.0 129.0L234.1 129.0L236.1 129.0L238.2 129.0L240.2 129.0L242.3 129.0L244.4 129.0L246.4 129.0L248.5 129.0L250.6 129.0L252.6 129.0L254.7 129.0L256.8 129.0L258.8 129.0L260.9 129.0L262.9 129.0L265.0 129.0L267.1 129.0L269.1 129.0L271.2 129.0L273.2 129.0L275.3 129.0L277.4 129.0L279.4 129.0L281.5 129.0L283.6 129.0L285.6 129.0L287.7 129.0L289.8 129.0L291.8 129.0L293.9 129.0L295.9 129.0L298.0 129.0L300.1 129.0L302.1 129.0L304.2 129.0L306.2 129.0L308.3 129.0L310.4 129.0L312.4 129.0L314.5 129.0L316.6 129.0L318.6 129.0L320.7 129.0L322.8 129.0L324.8 129.0L326.9 129.0L328.9 129.0L331.0 129.0L333.1 129.0L335.1 129.0L337.2 129.0L339.2 129.0L341.3 129.0L343.4 129.0L345.4 129.0L347.5 129.0L349.6 129.0L351.6 129.0L353.7 129.0L355.8 129.0L357.8 129.0L359.9 129.0L361.9 129.0L364.0 129.0"/>
<text x="199" y="20" class="th" text-anchor="middle">Prior: smooth functions, any height</text>
<path class="grid" d="M396 192.3H726"/>
<text x="390" y="196.3" class="t2" text-anchor="end">-2</text>
<path class="grid" d="M396 129.0H726"/>
<text x="390" y="133" class="t2" text-anchor="end">0</text>
<path class="grid" d="M396 65.7H726"/>
<text x="390" y="69.67" class="t2" text-anchor="end">2</text>
<text x="396" y="241" class="t2" text-anchor="middle">0</text>
<text x="462" y="241" class="t2" text-anchor="middle">2</text>
<text x="528" y="241" class="t2" text-anchor="middle">4</text>
<text x="594" y="241" class="t2" text-anchor="middle">6</text>
<text x="660" y="241" class="t2" text-anchor="middle">8</text>
<text x="726" y="241" class="t2" text-anchor="middle">10</text>
<path class="axis" d="M396 34V224H726"/>
<text x="561" y="260" class="t2" text-anchor="middle">x</text>
<path class="w1" d="M396.0 80.3L398.1 82.0L400.1 83.7L402.2 85.5L404.2 87.3L406.3 89.1L408.4 91.0L410.4 92.8L412.5 94.6L414.6 96.3L416.6 97.9L418.7 99.3L420.8 100.5L422.8 101.4L424.9 102.0L426.9 102.1L429.0 101.7L431.1 100.8L433.1 99.7L435.2 98.5L437.2 97.4L439.3 96.4L441.4 95.8L443.4 95.4L445.5 95.2L447.6 95.3L449.6 95.6L451.7 96.0L453.8 96.4L455.8 96.7L457.9 97.0L459.9 97.2L462.0 97.4L464.1 97.7L466.1 98.1L468.2 98.7L470.2 99.4L472.3 100.4L474.4 101.6L476.4 103.1L478.5 104.7L480.6 106.6L482.6 108.7L484.7 110.9L486.8 113.2L488.8 115.6L490.9 118.0L492.9 120.3L495.0 122.5L497.1 124.5L499.1 126.4L501.2 128.0L503.2 129.5L505.3 130.9L507.4 132.3L509.4 133.6L511.5 135.1L513.6 136.6L515.6 138.2L517.7 139.8L519.8 141.5L521.8 143.3L523.9 145.0L525.9 146.8L528.0 148.4L530.1 150.0L532.1 151.5L534.2 152.9L536.2 154.3L538.3 155.6L540.4 156.9L542.4 158.2L544.5 159.3L546.6 160.3L548.6 161.0L550.7 161.3L552.8 161.1L554.8 160.3L556.9 159.0L558.9 157.2L561.0 154.9L563.1 152.2L565.1 149.1L567.2 145.7L569.2 142.0L571.3 138.2L573.4 134.1L575.4 129.9L577.5 125.7L579.6 121.3L581.6 117.0L583.7 112.8L585.8 108.6L587.8 104.5L589.9 100.5L591.9 96.7L594.0 93.1L596.1 89.7L598.1 86.6L600.2 83.7L602.2 81.0L604.3 78.7L606.4 76.6L608.4 74.8L610.5 73.4L612.6 72.2L614.6 71.4L616.7 70.9L618.8 70.7L620.8 70.8L622.9 71.3L624.9 72.1L627.0 73.2L629.1 74.7L631.1 76.4L633.2 78.4L635.2 80.6L637.3 83.1L639.4 85.7L641.4 88.4L643.5 91.0L645.6 92.8L647.6 92.8L649.7 91.0L651.8 88.2L653.8 85.2L655.9 82.2L657.9 79.2L660.0 76.5L662.1 73.9L664.1 71.6L666.2 69.5L668.2 67.6L670.3 65.9L672.4 64.5L674.4 63.2L676.5 62.2L678.6 61.4L680.6 60.8L682.7 60.3L684.8 60.0L686.8 59.8L688.9 59.8L690.9 59.8L693.0 60.0L695.1 60.2L697.1 60.5L699.2 60.8L701.2 61.2L703.3 61.5L705.4 61.9L707.4 62.3L709.5 62.7L711.6 63.1L713.6 63.5L715.7 63.9L717.8 64.2L719.8 64.5L721.9 64.8L723.9 65.1L726.0 65.3L726.0 189.3L723.9 188.9L721.9 188.6L719.8 188.2L717.8 187.7L715.7 187.2L713.6 186.6L711.6 186.0L709.5 185.2L707.4 184.4L705.4 183.4L703.3 182.4L701.2 181.2L699.2 179.9L697.1 178.4L695.1 176.8L693.0 175.1L690.9 173.2L688.9 171.1L686.8 168.9L684.8 166.5L682.7 163.9L680.6 161.1L678.6 158.2L676.5 155.1L674.4 151.8L672.4 148.4L670.3 144.8L668.2 141.1L666.2 137.3L664.1 133.4L662.1 129.5L660.0 125.5L657.9 121.6L655.9 117.7L653.8 113.9L651.8 110.4L649.7 107.4L647.6 105.6L645.6 106.0L643.5 108.4L641.4 111.8L639.4 115.7L637.3 119.8L635.2 124.1L633.2 128.4L631.1 132.7L629.1 137.1L627.0 141.3L624.9 145.6L622.9 149.7L620.8 153.7L618.8 157.7L616.7 161.4L614.6 165.1L612.6 168.5L610.5 171.8L608.4 174.9L606.4 177.8L604.3 180.4L602.2 182.9L600.2 185.1L598.1 187.0L596.1 188.7L594.0 190.2L591.9 191.4L589.9 192.3L587.8 192.9L585.8 193.3L583.7 193.4L581.6 193.2L579.6 192.8L577.5 192.1L575.4 191.2L573.4 190.1L571.3 188.8L569.2 187.4L567.2 185.8L565.1 184.1L563.1 182.3L561.0 180.6L558.9 178.8L556.9 177.2L554.8 175.7L552.8 174.4L550.7 173.3L548.6 172.4L546.6 171.6L544.5 170.8L542.4 169.8L540.4 168.8L538.3 167.6L536.2 166.3L534.2 164.9L532.1 163.4L530.1 161.9L528.0 160.4L525.9 159.0L523.9 157.6L521.8 156.2L519.8 154.8L517.7 153.3L515.6 151.8L513.6 150.3L511.5 148.7L509.4 147.0L507.4 145.2L505.3 143.4L503.2 141.7L501.2 140.0L499.1 138.4L497.1 137.0L495.0 135.8L492.9 134.7L490.9 133.7L488.8 132.7L486.8 131.7L484.7 130.6L482.6 129.5L480.6 128.2L478.5 126.8L476.4 125.3L474.4 123.6L472.3 121.8L470.2 120.0L468.2 118.1L466.1 116.2L464.1 114.4L462.0 112.7L459.9 111.1L457.9 109.9L455.8 109.0L453.8 108.5L451.7 108.3L449.6 108.4L447.6 108.7L445.5 109.2L443.4 109.6L441.4 110.1L439.3 110.6L437.2 111.0L435.2 111.5L433.1 112.0L431.1 112.8L429.0 114.0L426.9 115.7L424.9 118.0L422.8 120.9L420.8 124.1L418.7 127.6L416.6 131.3L414.6 135.1L412.5 139.0L410.4 142.9L408.4 146.8L406.3 150.5L404.2 154.2L402.2 157.8L400.1 161.2L398.1 164.4L396.0 167.4Z"/>
<path class="axis" d="M396.0 145.1L398.1 142.5L400.1 139.9L402.2 137.3L404.2 134.7L406.3 132.2L408.4 129.8L410.4 127.6L412.5 125.4L414.6 123.5L416.6 121.7L418.7 120.1L420.8 118.6L422.8 117.3L424.9 116.1L426.9 115.0L429.0 114.1L431.1 113.1L433.1 112.3L435.2 111.4L437.2 110.5L439.3 109.6L441.4 108.7L443.4 107.7L445.5 106.6L447.6 105.6L449.6 104.5L451.7 103.4L453.8 102.4L455.8 101.6L457.9 100.8L459.9 100.2L462.0 99.8L464.1 99.7L466.1 99.8L468.2 100.2L470.2 100.9L472.3 102.0L474.4 103.3L476.4 104.9L478.5 106.8L480.6 108.9L482.6 111.3L484.7 113.8L486.8 116.4L488.8 119.2L490.9 122.0L492.9 124.8L495.0 127.6L497.1 130.3L499.1 133.0L501.2 135.5L503.2 137.9L505.3 140.2L507.4 142.3L509.4 144.3L511.5 146.1L513.6 147.8L515.6 149.3L517.7 150.7L519.8 152.0L521.8 153.2L523.9 154.3L525.9 155.4L528.0 156.4L530.1 157.3L532.1 158.1L534.2 159.0L536.2 159.8L538.3 160.6L540.4 161.4L542.4 162.2L544.5 163.0L546.6 163.8L548.6 164.5L550.7 165.3L552.8 166.1L554.8 167.0L556.9 167.8L558.9 168.6L561.0 169.4L563.1 170.2L565.1 171.0L567.2 171.8L569.2 172.5L571.3 173.2L573.4 173.9L575.4 174.5L577.5 175.0L579.6 175.4L581.6 175.6L583.7 175.8L585.8 175.8L587.8 175.5L589.9 175.1L591.9 174.5L594.0 173.6L596.1 172.5L598.1 171.1L600.2 169.4L602.2 167.5L604.3 165.2L606.4 162.7L608.4 160.0L610.5 156.9L612.6 153.6L614.6 150.1L616.7 146.4L618.8 142.6L620.8 138.6L622.9 134.5L624.9 130.4L627.0 126.2L629.1 122.1L631.1 118.1L633.2 114.3L635.2 110.6L637.3 107.1L639.4 103.9L641.4 100.9L643.5 98.3L645.6 96.1L647.6 94.3L649.7 92.8L651.8 91.8L653.8 91.2L655.9 91.0L657.9 91.3L660.0 91.9L662.1 93.0L664.1 94.5L666.2 96.3L668.2 98.5L670.3 100.9L672.4 103.6L674.4 106.5L676.5 109.5L678.6 112.6L680.6 115.8L682.7 118.9L684.8 121.9L686.8 124.7L688.9 127.3L690.9 129.7L693.0 131.7L695.1 133.4L697.1 134.7L699.2 135.6L701.2 136.1L703.3 136.2L705.4 135.8L707.4 135.1L709.5 134.1L711.6 132.8L713.6 131.3L715.7 129.7L717.8 127.9L719.8 126.2L721.9 124.6L723.9 123.1L726.0 121.8"/>
<path class="axis" d="M396.0 104.0L398.1 104.5L400.1 104.9L402.2 105.3L404.2 105.7L406.3 106.0L408.4 106.4L410.4 106.6L412.5 106.9L414.6 107.1L416.6 107.2L418.7 107.4L420.8 107.4L422.8 107.4L424.9 107.4L426.9 107.4L429.0 107.3L431.1 107.1L433.1 107.0L435.2 106.8L437.2 106.6L439.3 106.5L441.4 106.3L443.4 106.2L445.5 106.2L447.6 106.2L449.6 106.3L451.7 106.5L453.8 106.9L455.8 107.3L457.9 107.9L459.9 108.7L462.0 109.6L464.1 110.6L466.1 111.7L468.2 113.0L470.2 114.4L472.3 115.8L474.4 117.4L476.4 118.9L478.5 120.5L480.6 122.0L482.6 123.6L484.7 125.1L486.8 126.6L488.8 128.0L490.9 129.3L492.9 130.6L495.0 131.7L497.1 132.9L499.1 133.9L501.2 135.0L503.2 136.0L505.3 137.0L507.4 138.0L509.4 139.0L511.5 140.2L513.6 141.4L515.6 142.7L517.7 144.1L519.8 145.7L521.8 147.4L523.9 149.2L525.9 151.1L528.0 153.1L530.1 155.3L532.1 157.4L534.2 159.6L536.2 161.8L538.3 163.9L540.4 165.9L542.4 167.7L544.5 169.4L546.6 170.8L548.6 171.9L550.7 172.6L552.8 173.1L554.8 173.1L556.9 172.8L558.9 172.0L561.0 170.9L563.1 169.4L565.1 167.5L567.2 165.3L569.2 162.9L571.3 160.2L573.4 157.4L575.4 154.4L577.5 151.4L579.6 148.3L581.6 145.3L583.7 142.4L585.8 139.6L587.8 136.9L589.9 134.3L591.9 131.9L594.0 129.6L596.1 127.4L598.1 125.4L600.2 123.4L602.2 121.5L604.3 119.6L606.4 117.7L608.4 115.7L610.5 113.8L612.6 111.8L614.6 109.7L616.7 107.6L618.8 105.5L620.8 103.4L622.9 101.4L624.9 99.4L627.0 97.5L629.1 95.9L631.1 94.4L633.2 93.3L635.2 92.4L637.3 92.0L639.4 91.9L641.4 92.2L643.5 92.9L645.6 94.0L647.6 95.5L649.7 97.4L651.8 99.6L653.8 102.0L655.9 104.7L657.9 107.5L660.0 110.3L662.1 113.1L664.1 115.8L666.2 118.3L668.2 120.6L670.3 122.5L672.4 124.2L674.4 125.4L676.5 126.2L678.6 126.6L680.6 126.5L682.7 126.0L684.8 125.0L686.8 123.7L688.9 122.0L690.9 120.0L693.0 117.8L695.1 115.3L697.1 112.7L699.2 110.1L701.2 107.5L703.3 104.9L705.4 102.5L707.4 100.2L709.5 98.2L711.6 96.5L713.6 95.1L715.7 94.1L717.8 93.4L719.8 93.2L721.9 93.3L723.9 93.9L726.0 94.8"/>
<path class="axis" d="M396.0 102.6L398.1 102.2L400.1 102.0L402.2 101.9L404.2 102.0L406.3 102.2L408.4 102.5L410.4 102.9L412.5 103.4L414.6 104.0L416.6 104.5L418.7 105.1L420.8 105.6L422.8 106.0L424.9 106.3L426.9 106.6L429.0 106.7L431.1 106.7L433.1 106.5L435.2 106.1L437.2 105.6L439.3 105.0L441.4 104.2L443.4 103.3L445.5 102.2L447.6 101.1L449.6 100.0L451.7 98.8L453.8 97.7L455.8 96.6L457.9 95.6L459.9 94.8L462.0 94.2L464.1 93.8L466.1 93.7L468.2 93.9L470.2 94.4L472.3 95.4L474.4 96.6L476.4 98.3L478.5 100.3L480.6 102.7L482.6 105.4L484.7 108.4L486.8 111.6L488.8 115.0L490.9 118.6L492.9 122.2L495.0 125.7L497.1 129.2L499.1 132.6L501.2 135.8L503.2 138.8L505.3 141.5L507.4 144.0L509.4 146.1L511.5 147.9L513.6 149.5L515.6 150.7L517.7 151.7L519.8 152.5L521.8 153.2L523.9 153.7L525.9 154.2L528.0 154.6L530.1 155.1L532.1 155.6L534.2 156.1L536.2 156.8L538.3 157.6L540.4 158.5L542.4 159.5L544.5 160.6L546.6 161.7L548.6 162.9L550.7 164.1L552.8 165.2L554.8 166.2L556.9 167.1L558.9 167.9L561.0 168.5L563.1 168.8L565.1 168.9L567.2 168.8L569.2 168.5L571.3 167.9L573.4 167.1L575.4 166.0L577.5 164.8L579.6 163.3L581.6 161.7L583.7 160.0L585.8 158.1L587.8 156.2L589.9 154.2L591.9 152.1L594.0 150.0L596.1 147.8L598.1 145.7L600.2 143.5L602.2 141.4L604.3 139.2L606.4 137.1L608.4 135.0L610.5 132.9L612.6 130.8L614.6 128.7L616.7 126.6L618.8 124.6L620.8 122.5L622.9 120.5L624.9 118.5L627.0 116.5L629.1 114.5L631.1 112.5L633.2 110.5L635.2 108.6L637.3 106.7L639.4 104.8L641.4 103.0L643.5 101.3L645.6 99.6L647.6 98.1L649.7 96.6L651.8 95.3L653.8 94.2L655.9 93.2L657.9 92.4L660.0 91.9L662.1 91.6L664.1 91.5L666.2 91.7L668.2 92.1L670.3 92.9L672.4 93.9L674.4 95.2L676.5 96.7L678.6 98.6L680.6 100.6L682.7 103.0L684.8 105.5L686.8 108.2L688.9 111.0L690.9 114.1L693.0 117.2L695.1 120.4L697.1 123.7L699.2 127.1L701.2 130.5L703.3 133.9L705.4 137.4L707.4 140.9L709.5 144.3L711.6 147.8L713.6 151.2L715.7 154.7L717.8 158.1L719.8 161.5L721.9 164.9L723.9 168.3L726.0 171.6"/>
<path class="s1" d="M396.0 123.9L398.1 123.2L400.1 122.4L402.2 121.6L404.2 120.8L406.3 119.8L408.4 118.9L410.4 117.9L412.5 116.8L414.6 115.7L416.6 114.6L418.7 113.4L420.8 112.3L422.8 111.1L424.9 110.0L426.9 108.9L429.0 107.8L431.1 106.8L433.1 105.9L435.2 105.0L437.2 104.2L439.3 103.5L441.4 103.0L443.4 102.5L445.5 102.2L447.6 102.0L449.6 102.0L451.7 102.1L453.8 102.4L455.8 102.9L457.9 103.4L459.9 104.2L462.0 105.0L464.1 106.0L466.1 107.1L468.2 108.4L470.2 109.7L472.3 111.1L474.4 112.6L476.4 114.2L478.5 115.8L480.6 117.4L482.6 119.1L484.7 120.8L486.8 122.5L488.8 124.1L490.9 125.8L492.9 127.5L495.0 129.1L497.1 130.8L499.1 132.4L501.2 134.0L503.2 135.6L505.3 137.2L507.4 138.7L509.4 140.3L511.5 141.9L513.6 143.4L515.6 145.0L517.7 146.6L519.8 148.1L521.8 149.7L523.9 151.3L525.9 152.9L528.0 154.4L530.1 155.9L532.1 157.4L534.2 158.9L536.2 160.3L538.3 161.6L540.4 162.9L542.4 164.0L544.5 165.0L546.6 165.9L548.6 166.7L550.7 167.3L552.8 167.7L554.8 168.0L556.9 168.1L558.9 168.0L561.0 167.7L563.1 167.2L565.1 166.6L567.2 165.7L569.2 164.7L571.3 163.5L573.4 162.1L575.4 160.6L577.5 158.9L579.6 157.1L581.6 155.1L583.7 153.1L585.8 150.9L587.8 148.7L589.9 146.4L591.9 144.0L594.0 141.7L596.1 139.2L598.1 136.8L600.2 134.4L602.2 132.0L604.3 129.6L606.4 127.2L608.4 124.9L610.5 122.6L612.6 120.4L614.6 118.2L616.7 116.2L618.8 114.2L620.8 112.3L622.9 110.5L624.9 108.8L627.0 107.3L629.1 105.9L631.1 104.6L633.2 103.4L635.2 102.4L637.3 101.5L639.4 100.7L641.4 100.1L643.5 99.7L645.6 99.4L647.6 99.2L649.7 99.2L651.8 99.3L653.8 99.5L655.9 99.9L657.9 100.4L660.0 101.0L662.1 101.7L664.1 102.5L666.2 103.4L668.2 104.3L670.3 105.4L672.4 106.4L674.4 107.5L676.5 108.6L678.6 109.8L680.6 110.9L682.7 112.1L684.8 113.2L686.8 114.4L688.9 115.4L690.9 116.5L693.0 117.5L695.1 118.5L697.1 119.4L699.2 120.3L701.2 121.2L703.3 121.9L705.4 122.7L707.4 123.3L709.5 124.0L711.6 124.5L713.6 125.1L715.7 125.5L717.8 126.0L719.8 126.4L721.9 126.7L723.9 127.0L726.0 127.3"/>
<circle class="f2" cx="429" cy="107.9" r="4.5"/>
<circle class="f2" cx="455.4" cy="102.4" r="4.5"/>
<circle class="f2" cx="498.3" cy="132" r="4.5"/>
<circle class="f2" cx="528" cy="154.1" r="4.5"/>
<circle class="f2" cx="551.1" cy="168" r="4.5"/>
<circle class="f2" cx="646.8" cy="98.95" r="4.5"/>
<text x="561" y="20" class="th" text-anchor="middle">Posterior after six observations</text>
</svg>
<figcaption>Computed with an RBF kernel, length scale 1 and noise 0.1. The band is the 95% interval, the thin lines are functions drawn at random from the distribution. Seeing the points removes every function that misses them, so the band closes near the data and reopens in the gap between 5 and 7.</figcaption>
</figure>

### Hyperparameters and Scaling

Kernel hyperparameters (length scale, signal variance, noise level) are fitted by maximizing the **log marginal likelihood**:

$$\log p(y \mid X) = -\tfrac{1}{2}\, y^\top \big(K_{XX} + \sigma_n^2 I\big)^{-1} y - \tfrac{1}{2}\log\big|K_{XX} + \sigma_n^2 I\big| - \tfrac{n}{2}\log 2\pi.$$

The first term rewards fitting the data. The log-determinant term penalizes flexible models, which gives a built-in Occam's razor without a validation set. An exact GP needs a Cholesky factorization that costs $O(n^3)$ time and $O(n^2)$ memory, which in practice limits exact GPs to tens of thousands of points. Larger problems use **sparse or inducing-point approximations** (for example SVGP), structured kernels, or GPU conjugate-gradient solvers such as GPyTorch.

```python
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

rng = np.random.default_rng(0)
X_train = rng.uniform(0, 10, size=(25, 1))
y_train = np.sin(X_train).ravel() + 0.1 * rng.standard_normal(25)

# Signal variance * RBF(length scale) + learned observation noise.
kernel = ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1)
gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=5)
gp.fit(X_train, y_train)          # maximizes the log marginal likelihood

X_test = np.linspace(0, 12, 200).reshape(-1, 1)
mean, std = gp.predict(X_test, return_std=True)   # std grows beyond x = 10
print(gp.kernel_)                 # fitted hyperparameters
```

An infinitely wide neural network with random weights is exactly a GP (the NNGP correspondence), which is another link between kernels and deep learning.

Code: [from-scratch GP and Bayesian optimization (EI, UCB, PI acquisition functions)](https://github.com/andrewaltimit/Documentation/blob/main/github-pages/code-examples/technology/ai/advanced_ml_algorithms.py#L14).

## Variational Inference

Bayesian inference needs the posterior $p(z \mid x) = p(x, z) / p(x)$ over latent variables $z$. The evidence $p(x) = \int p(x, z)\, dz$ is usually an intractable integral. **Markov chain Monte Carlo** approximates the posterior by sampling, which is asymptotically exact but slow. **Variational inference (VI)** turns inference into optimization. It picks a tractable family $q_\phi(z)$ and finds the member closest to the posterior in KL divergence:

$$\phi^\star = \arg\min_\phi\; \mathrm{KL}\big(q_\phi(z) \,\|\, p(z \mid x)\big).$$

### The Evidence Lower Bound

The KL above contains the unknown $p(x)$, but the log-evidence can be rewritten as

$$\log p(x) = \underbrace{\mathbb{E}_{q_\phi}\big[\log p(x, z) - \log q_\phi(z)\big]}_{\text{ELBO } \mathcal{L}(\phi)} + \mathrm{KL}\big(q_\phi(z)\,\|\,p(z\mid x)\big).$$

The KL term is non-negative, so the first term is a lower bound on $\log p(x)$: the **evidence lower bound (ELBO)**. The left side does not depend on $\phi$, so maximizing the ELBO is the same as minimizing the KL to the true posterior. The ELBO can also be written as a reconstruction term minus a regularizer:

$$\mathcal{L}(\phi) = \mathbb{E}_{q_\phi(z)}\big[\log p(x \mid z)\big] - \mathrm{KL}\big(q_\phi(z) \,\|\, p(z)\big).$$

The first term rewards latent codes that explain the data, and the second keeps $q$ close to the prior. Because it minimizes the **reverse** KL $\mathrm{KL}(q \,\|\, p)$, VI is *mode-seeking*: it tends to fit one mode of a multimodal posterior and to underestimate posterior variance.

<figure class="fig">
<svg viewBox="0 0 740 220" role="img" aria-label="A two-peaked target with the best single Gaussian under each direction of KL. Forward KL covers both peaks, reverse KL locks onto one">
<path class="axis" d="M20 194H355"/>
<path class="w4" d="M20.0 194.0L22.2 194.0L24.5 194.0L26.7 194.0L28.9 194.0L31.2 194.0L33.4 194.0L35.6 194.0L37.9 194.0L40.1 194.0L42.3 194.0L44.6 194.0L46.8 194.0L49.0 194.0L51.3 194.0L53.5 194.0L55.7 194.0L58.0 193.9L60.2 193.9L62.4 193.8L64.7 193.8L66.9 193.6L69.1 193.5L71.4 193.2L73.6 192.9L75.8 192.5L78.1 191.9L80.3 191.2L82.5 190.3L84.8 189.0L87.0 187.5L89.2 185.6L91.5 183.4L93.7 180.6L95.9 177.4L98.2 173.7L100.4 169.5L102.6 164.7L104.9 159.5L107.1 154.0L109.3 148.1L111.6 142.0L113.8 135.9L116.0 129.9L118.3 124.2L120.5 119.0L122.7 114.5L125.0 110.8L127.2 108.0L129.4 106.3L131.7 105.8L133.9 106.3L136.1 108.0L138.4 110.8L140.6 114.5L142.8 119.0L145.1 124.2L147.3 129.9L149.5 135.9L151.8 142.0L154.0 148.0L156.2 153.9L158.5 159.5L160.7 164.6L162.9 169.3L165.2 173.5L167.4 177.2L169.6 180.3L171.9 182.9L174.1 185.1L176.3 186.8L178.6 188.1L180.8 189.1L183.0 189.7L185.3 190.1L187.5 190.2L189.7 190.1L192.0 189.7L194.2 189.2L196.4 188.5L198.7 187.6L200.9 186.5L203.1 185.2L205.4 183.7L207.6 182.1L209.8 180.3L212.1 178.4L214.3 176.3L216.5 174.1L218.8 171.7L221.0 169.3L223.2 166.9L225.5 164.4L227.7 162.0L229.9 159.6L232.2 157.4L234.4 155.3L236.6 153.4L238.9 151.8L241.1 150.4L243.3 149.4L245.6 148.6L247.8 148.3L250.0 148.3L252.3 148.6L254.5 149.4L256.7 150.4L259.0 151.8L261.2 153.4L263.4 155.3L265.7 157.4L267.9 159.6L270.1 162.0L272.4 164.4L274.6 166.9L276.8 169.3L279.1 171.7L281.3 174.1L283.5 176.3L285.8 178.4L288.0 180.4L290.2 182.2L292.5 183.8L294.7 185.3L296.9 186.6L299.2 187.8L301.4 188.8L303.6 189.7L305.9 190.5L308.1 191.1L310.3 191.7L312.6 192.2L314.8 192.5L317.0 192.8L319.3 193.1L321.5 193.3L323.7 193.5L326.0 193.6L328.2 193.7L330.4 193.8L332.7 193.8L334.9 193.9L337.1 193.9L339.4 193.9L341.6 193.9L343.8 194.0L346.1 194.0L348.3 194.0L350.5 194.0L352.8 194.0L355.0 194.0L355.0 194.0L352.8 194.0L350.5 194.0L348.3 194.0L346.1 194.0L343.8 194.0L341.6 194.0L339.4 194.0L337.1 194.0L334.9 194.0L332.7 194.0L330.4 194.0L328.2 194.0L326.0 194.0L323.7 194.0L321.5 194.0L319.3 194.0L317.0 194.0L314.8 194.0L312.6 194.0L310.3 194.0L308.1 194.0L305.9 194.0L303.6 194.0L301.4 194.0L299.2 194.0L296.9 194.0L294.7 194.0L292.5 194.0L290.2 194.0L288.0 194.0L285.8 194.0L283.5 194.0L281.3 194.0L279.1 194.0L276.8 194.0L274.6 194.0L272.4 194.0L270.1 194.0L267.9 194.0L265.7 194.0L263.4 194.0L261.2 194.0L259.0 194.0L256.7 194.0L254.5 194.0L252.3 194.0L250.0 194.0L247.8 194.0L245.6 194.0L243.3 194.0L241.1 194.0L238.9 194.0L236.6 194.0L234.4 194.0L232.2 194.0L229.9 194.0L227.7 194.0L225.5 194.0L223.2 194.0L221.0 194.0L218.8 194.0L216.5 194.0L214.3 194.0L212.1 194.0L209.8 194.0L207.6 194.0L205.4 194.0L203.1 194.0L200.9 194.0L198.7 194.0L196.4 194.0L194.2 194.0L192.0 194.0L189.7 194.0L187.5 194.0L185.3 194.0L183.0 194.0L180.8 194.0L178.6 194.0L176.3 194.0L174.1 194.0L171.9 194.0L169.6 194.0L167.4 194.0L165.2 194.0L162.9 194.0L160.7 194.0L158.5 194.0L156.2 194.0L154.0 194.0L151.8 194.0L149.5 194.0L147.3 194.0L145.1 194.0L142.8 194.0L140.6 194.0L138.4 194.0L136.1 194.0L133.9 194.0L131.7 194.0L129.4 194.0L127.2 194.0L125.0 194.0L122.7 194.0L120.5 194.0L118.3 194.0L116.0 194.0L113.8 194.0L111.6 194.0L109.3 194.0L107.1 194.0L104.9 194.0L102.6 194.0L100.4 194.0L98.2 194.0L95.9 194.0L93.7 194.0L91.5 194.0L89.2 194.0L87.0 194.0L84.8 194.0L82.5 194.0L80.3 194.0L78.1 194.0L75.8 194.0L73.6 194.0L71.4 194.0L69.1 194.0L66.9 194.0L64.7 194.0L62.4 194.0L60.2 194.0L58.0 194.0L55.7 194.0L53.5 194.0L51.3 194.0L49.0 194.0L46.8 194.0L44.6 194.0L42.3 194.0L40.1 194.0L37.9 194.0L35.6 194.0L33.4 194.0L31.2 194.0L28.9 194.0L26.7 194.0L24.5 194.0L22.2 194.0L20.0 194.0Z"/>
<path class="s2" d="M20.0 192.3L22.2 192.2L24.5 192.0L26.7 191.8L28.9 191.6L31.2 191.4L33.4 191.1L35.6 190.9L37.9 190.6L40.1 190.3L42.3 190.0L44.6 189.7L46.8 189.3L49.0 188.9L51.3 188.5L53.5 188.1L55.7 187.6L58.0 187.2L60.2 186.7L62.4 186.1L64.7 185.6L66.9 185.0L69.1 184.4L71.4 183.8L73.6 183.1L75.8 182.4L78.1 181.7L80.3 181.0L82.5 180.2L84.8 179.4L87.0 178.6L89.2 177.7L91.5 176.9L93.7 176.0L95.9 175.1L98.2 174.1L100.4 173.2L102.6 172.2L104.9 171.2L107.1 170.2L109.3 169.2L111.6 168.2L113.8 167.2L116.0 166.1L118.3 165.1L120.5 164.1L122.7 163.0L125.0 162.0L127.2 161.0L129.4 160.0L131.7 159.1L133.9 158.1L136.1 157.2L138.4 156.3L140.6 155.4L142.8 154.5L145.1 153.7L147.3 152.9L149.5 152.2L151.8 151.5L154.0 150.8L156.2 150.2L158.5 149.7L160.7 149.2L162.9 148.7L165.2 148.4L167.4 148.0L169.6 147.7L171.9 147.5L174.1 147.4L176.3 147.3L178.6 147.3L180.8 147.3L183.0 147.4L185.3 147.5L187.5 147.7L189.7 148.0L192.0 148.4L194.2 148.7L196.4 149.2L198.7 149.7L200.9 150.2L203.1 150.8L205.4 151.5L207.6 152.2L209.8 152.9L212.1 153.7L214.3 154.5L216.5 155.4L218.8 156.3L221.0 157.2L223.2 158.1L225.5 159.1L227.7 160.0L229.9 161.0L232.2 162.0L234.4 163.0L236.6 164.1L238.9 165.1L241.1 166.1L243.3 167.2L245.6 168.2L247.8 169.2L250.0 170.2L252.3 171.2L254.5 172.2L256.7 173.2L259.0 174.1L261.2 175.1L263.4 176.0L265.7 176.9L267.9 177.7L270.1 178.6L272.4 179.4L274.6 180.2L276.8 181.0L279.1 181.7L281.3 182.4L283.5 183.1L285.8 183.8L288.0 184.4L290.2 185.0L292.5 185.6L294.7 186.1L296.9 186.7L299.2 187.2L301.4 187.6L303.6 188.1L305.9 188.5L308.1 188.9L310.3 189.3L312.6 189.7L314.8 190.0L317.0 190.3L319.3 190.6L321.5 190.9L323.7 191.1L326.0 191.4L328.2 191.6L330.4 191.8L332.7 192.0L334.9 192.2L337.1 192.3L339.4 192.5L341.6 192.6L343.8 192.7L346.1 192.9L348.3 193.0L350.5 193.1L352.8 193.2L355.0 193.2"/>
<text x="187" y="20" class="th" text-anchor="middle">Forward KL(p || q): cover everything</text>
<text x="248.9" y="138.6" class="ti" text-anchor="middle">p</text>
<text x="272.7" y="170.4" class="ti">q</text>
<path class="axis" d="M385 194H720"/>
<path class="w4" d="M385.0 194.0L387.2 194.0L389.5 194.0L391.7 194.0L393.9 194.0L396.2 194.0L398.4 194.0L400.6 194.0L402.9 194.0L405.1 194.0L407.3 194.0L409.6 194.0L411.8 194.0L414.0 194.0L416.3 194.0L418.5 194.0L420.7 194.0L423.0 193.9L425.2 193.9L427.4 193.8L429.7 193.8L431.9 193.6L434.1 193.5L436.4 193.2L438.6 192.9L440.8 192.5L443.1 191.9L445.3 191.2L447.5 190.3L449.8 189.0L452.0 187.5L454.2 185.6L456.5 183.4L458.7 180.6L460.9 177.4L463.2 173.7L465.4 169.5L467.6 164.7L469.9 159.5L472.1 154.0L474.3 148.1L476.6 142.0L478.8 135.9L481.0 129.9L483.3 124.2L485.5 119.0L487.7 114.5L490.0 110.8L492.2 108.0L494.4 106.3L496.7 105.8L498.9 106.3L501.1 108.0L503.4 110.8L505.6 114.5L507.8 119.0L510.1 124.2L512.3 129.9L514.5 135.9L516.8 142.0L519.0 148.0L521.2 153.9L523.5 159.5L525.7 164.6L527.9 169.3L530.2 173.5L532.4 177.2L534.6 180.3L536.9 182.9L539.1 185.1L541.3 186.8L543.6 188.1L545.8 189.1L548.0 189.7L550.3 190.1L552.5 190.2L554.7 190.1L557.0 189.7L559.2 189.2L561.4 188.5L563.7 187.6L565.9 186.5L568.1 185.2L570.4 183.7L572.6 182.1L574.8 180.3L577.1 178.4L579.3 176.3L581.5 174.1L583.8 171.7L586.0 169.3L588.2 166.9L590.5 164.4L592.7 162.0L594.9 159.6L597.2 157.4L599.4 155.3L601.6 153.4L603.9 151.8L606.1 150.4L608.3 149.4L610.6 148.6L612.8 148.3L615.0 148.3L617.3 148.6L619.5 149.4L621.7 150.4L624.0 151.8L626.2 153.4L628.4 155.3L630.7 157.4L632.9 159.6L635.1 162.0L637.4 164.4L639.6 166.9L641.8 169.3L644.1 171.7L646.3 174.1L648.5 176.3L650.8 178.4L653.0 180.4L655.2 182.2L657.5 183.8L659.7 185.3L661.9 186.6L664.2 187.8L666.4 188.8L668.6 189.7L670.9 190.5L673.1 191.1L675.3 191.7L677.6 192.2L679.8 192.5L682.0 192.8L684.3 193.1L686.5 193.3L688.7 193.5L691.0 193.6L693.2 193.7L695.4 193.8L697.7 193.8L699.9 193.9L702.1 193.9L704.4 193.9L706.6 193.9L708.8 194.0L711.1 194.0L713.3 194.0L715.5 194.0L717.8 194.0L720.0 194.0L720.0 194.0L717.8 194.0L715.5 194.0L713.3 194.0L711.1 194.0L708.8 194.0L706.6 194.0L704.4 194.0L702.1 194.0L699.9 194.0L697.7 194.0L695.4 194.0L693.2 194.0L691.0 194.0L688.7 194.0L686.5 194.0L684.3 194.0L682.0 194.0L679.8 194.0L677.6 194.0L675.3 194.0L673.1 194.0L670.9 194.0L668.6 194.0L666.4 194.0L664.2 194.0L661.9 194.0L659.7 194.0L657.5 194.0L655.2 194.0L653.0 194.0L650.8 194.0L648.5 194.0L646.3 194.0L644.1 194.0L641.8 194.0L639.6 194.0L637.4 194.0L635.1 194.0L632.9 194.0L630.7 194.0L628.4 194.0L626.2 194.0L624.0 194.0L621.7 194.0L619.5 194.0L617.3 194.0L615.0 194.0L612.8 194.0L610.6 194.0L608.3 194.0L606.1 194.0L603.9 194.0L601.6 194.0L599.4 194.0L597.2 194.0L594.9 194.0L592.7 194.0L590.5 194.0L588.2 194.0L586.0 194.0L583.8 194.0L581.5 194.0L579.3 194.0L577.1 194.0L574.8 194.0L572.6 194.0L570.4 194.0L568.1 194.0L565.9 194.0L563.7 194.0L561.4 194.0L559.2 194.0L557.0 194.0L554.7 194.0L552.5 194.0L550.3 194.0L548.0 194.0L545.8 194.0L543.6 194.0L541.3 194.0L539.1 194.0L536.9 194.0L534.6 194.0L532.4 194.0L530.2 194.0L527.9 194.0L525.7 194.0L523.5 194.0L521.2 194.0L519.0 194.0L516.8 194.0L514.5 194.0L512.3 194.0L510.1 194.0L507.8 194.0L505.6 194.0L503.4 194.0L501.1 194.0L498.9 194.0L496.7 194.0L494.4 194.0L492.2 194.0L490.0 194.0L487.7 194.0L485.5 194.0L483.3 194.0L481.0 194.0L478.8 194.0L476.6 194.0L474.3 194.0L472.1 194.0L469.9 194.0L467.6 194.0L465.4 194.0L463.2 194.0L460.9 194.0L458.7 194.0L456.5 194.0L454.2 194.0L452.0 194.0L449.8 194.0L447.5 194.0L445.3 194.0L443.1 194.0L440.8 194.0L438.6 194.0L436.4 194.0L434.1 194.0L431.9 194.0L429.7 194.0L427.4 194.0L425.2 194.0L423.0 194.0L420.7 194.0L418.5 194.0L416.3 194.0L414.0 194.0L411.8 194.0L409.6 194.0L407.3 194.0L405.1 194.0L402.9 194.0L400.6 194.0L398.4 194.0L396.2 194.0L393.9 194.0L391.7 194.0L389.5 194.0L387.2 194.0L385.0 194.0Z"/>
<path class="s2" d="M385.0 194.0L387.2 194.0L389.5 194.0L391.7 194.0L393.9 194.0L396.2 194.0L398.4 194.0L400.6 194.0L402.9 194.0L405.1 194.0L407.3 194.0L409.6 194.0L411.8 194.0L414.0 194.0L416.3 193.9L418.5 193.9L420.7 193.9L423.0 193.8L425.2 193.7L427.4 193.5L429.7 193.3L431.9 193.1L434.1 192.7L436.4 192.2L438.6 191.6L440.8 190.7L443.1 189.6L445.3 188.3L447.5 186.5L449.8 184.4L452.0 181.8L454.2 178.7L456.5 174.9L458.7 170.6L460.9 165.5L463.2 159.8L465.4 153.3L467.6 146.3L469.9 138.6L472.1 130.4L474.3 121.8L476.6 113.0L478.8 104.1L481.0 95.4L483.3 87.1L485.5 79.3L487.7 72.5L490.0 66.6L492.2 62.0L494.4 58.8L496.7 57.0L498.9 56.8L501.1 58.2L503.4 61.1L505.6 65.3L507.8 70.9L510.1 77.5L512.3 85.1L514.5 93.3L516.8 101.9L519.0 110.7L521.2 119.6L523.5 128.2L525.7 136.6L527.9 144.4L530.2 151.6L532.4 158.2L534.6 164.1L536.9 169.4L539.1 173.9L541.3 177.8L543.6 181.1L545.8 183.8L548.0 186.0L550.3 187.9L552.5 189.3L554.7 190.5L557.0 191.4L559.2 192.1L561.4 192.6L563.7 193.0L565.9 193.3L568.1 193.5L570.4 193.6L572.6 193.8L574.8 193.8L577.1 193.9L579.3 193.9L581.5 194.0L583.8 194.0L586.0 194.0L588.2 194.0L590.5 194.0L592.7 194.0L594.9 194.0L597.2 194.0L599.4 194.0L601.6 194.0L603.9 194.0L606.1 194.0L608.3 194.0L610.6 194.0L612.8 194.0L615.0 194.0L617.3 194.0L619.5 194.0L621.7 194.0L624.0 194.0L626.2 194.0L628.4 194.0L630.7 194.0L632.9 194.0L635.1 194.0L637.4 194.0L639.6 194.0L641.8 194.0L644.1 194.0L646.3 194.0L648.5 194.0L650.8 194.0L653.0 194.0L655.2 194.0L657.5 194.0L659.7 194.0L661.9 194.0L664.2 194.0L666.4 194.0L668.6 194.0L670.9 194.0L673.1 194.0L675.3 194.0L677.6 194.0L679.8 194.0L682.0 194.0L684.3 194.0L686.5 194.0L688.7 194.0L691.0 194.0L693.2 194.0L695.4 194.0L697.7 194.0L699.9 194.0L702.1 194.0L704.4 194.0L706.6 194.0L708.8 194.0L711.1 194.0L713.3 194.0L715.5 194.0L717.8 194.0L720.0 194.0"/>
<text x="552" y="20" class="th" text-anchor="middle">Reverse KL(q || p): pick one mode</text>
<text x="613.9" y="138.6" class="ti" text-anchor="middle">p</text>
<text x="527" y="104.7" class="ti">q</text>
</svg>
<figcaption>The best single Gaussian q for a two-peaked target p, found numerically. Variational inference minimizes the right-hand version, so it can report a confident answer while missing 40% of the probability.</figcaption>
</figure>

### Mean-Field, Amortization, and Reparameterization

- **Mean-field VI** assumes the latent variables are independent, $q_\phi(z) = \prod_j q_j(z_j)$. For conjugate exponential-family models this gives closed-form coordinate-ascent updates, as in LDA topic models.
- **Stochastic VI** optimizes the ELBO with mini-batch gradients, which scales to large datasets.
- **Amortized VI** trains an encoder network to output $q_\phi(z \mid x)$ for any $x$, instead of fitting separate parameters for each data point.
- The **reparameterization trick** makes sampling differentiable by writing a sample as a deterministic function of $\phi$ plus independent noise, for example $z = \mu_\phi + \sigma_\phi \odot \epsilon$ with $\epsilon \sim \mathcal{N}(0, I)$, which gives low-variance gradients.

Together, amortization and reparameterization make up the **variational autoencoder (VAE)**:

```mermaid
flowchart LR
    X["input x"] --> ENC["encoder<br/>q_phi(z | x)"]
    ENC --> MU["mean mu, std sigma"]
    EPS["noise epsilon ~ N(0, I)"] --> Z
    MU --> Z["z = mu + sigma * epsilon"]
    Z --> DEC["decoder<br/>p_theta(x | z)"]
    DEC --> XR["reconstruction"]
    MU -. "KL(q || prior) term" .-> L["ELBO loss"]
    XR -. "reconstruction term" .-> L
```

VI is also used in Bayesian neural networks, probabilistic programming (Pyro, NumPyro), and the latent space of latent diffusion models, which is produced by a VAE. For VAEs and diffusion in practice see [Generative Models](generative-models.html).

Code: [ELBO estimation and gradient-based VI](https://github.com/andrewaltimit/Documentation/blob/main/github-pages/code-examples/technology/ai/advanced_ml_algorithms.py#L94).

## See Also

- [Core ML Algorithms](core-ml-algorithms.html): these ideas as linear models, trees, boosting, SVMs, and clustering.
- [Loss Functions](loss-functions.html): the $\ell$ in the risk, for regression, classification, and ranking.
- [Deep Learning Theory](deep-learning-theory.html): backpropagation, optimization landscapes, and why large networks generalize.
- [Generative Models](generative-models.html): VAEs and diffusion, where variational inference is put to work.
- [Mathematics of AI](../../advanced/ai-mathematics/): formal proofs for PAC learning, RKHS theory, PAC-Bayes, and scaling laws
