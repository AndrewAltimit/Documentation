---
layout: docs
title: "Machine Learning: Core ML Algorithms"
description: "Linear models, trees, random forests, boosting, SVMs, nearest neighbors and clustering: how each works, when to use it, and current code."
permalink: /docs/technology/ai/core-ml-algorithms.html
---

These are the algorithms to reach for when the data is a table: rows of customers, sensors, or patients, with named columns. They train in seconds to minutes, need little tuning, and can be inspected, and a well-tuned gradient-boosted ensemble is still the baseline a neural network has to beat on this kind of data. Deep networks earn their place on images, audio, and text; see [Architectures](deep-learning-architectures.html).

If you only want a recommendation, go to [Choosing an algorithm](#choosing-an-algorithm). The theory underneath (generalization, convexity, kernels) is in [ML Foundations](ml-foundations.html).

> **Versions.** Every listing was run with **scikit-learn 1.10**, **XGBoost 3.5**, and **LightGBM 4.7** (current as of December 2026). Recent scikit-learn changes break older tutorials: `LogisticRegression` now takes `alpha` ($= 1/C$) and `l1_ratio` instead of `C` and `penalty`, and `SVC(probability=True)` is deprecated in favor of `CalibratedClassifierCV`.

## The supervised learning setup

A supervised algorithm learns a function $f$ that maps an input $\mathbf{x} \in \mathbb{R}^d$ to an output $y$, using $n$ labeled examples $\{(\mathbf{x}_i, y_i)\}_{i=1}^n$. Almost every method on this page is an instance of **regularized empirical risk minimization**: pick $f$ from a hypothesis class $\mathcal{F}$ to minimize average training loss plus a complexity penalty.

$$\hat{f} = \arg\min_{f \in \mathcal{F}}\; \frac{1}{n}\sum_{i=1}^{n} L\bigl(y_i,\, f(\mathbf{x}_i)\bigr) + \lambda\, \Omega(f)$$

**Regression** predicts a continuous $y$ (usually squared-error loss); **classification** predicts a discrete $y$ (usually log-loss, also called cross-entropy). The penalty $\Omega$ and its weight $\lambda$ set the bias–variance tradeoff: too little regularization overfits, too much underfits, and $\lambda$ is chosen by cross-validation. The algorithms differ in the shape of $f$ they can represent and in how they search for it:

| Family | Shape of $f$ | How it is fitted | Needs feature scaling |
|--------|--------------|------------------|-----------------------|
| Linear / logistic | Hyperplane (optionally on engineered features) | Closed form or convex optimization | Yes, when regularized |
| Trees and tree ensembles | Piecewise-constant, axis-aligned regions | Greedy recursive splitting; averaging or boosting | No |
| SVM | Maximum-margin hyperplane in a kernel feature space | Convex quadratic program | Yes |
| k-NN | Local average of stored examples | None (lazy) | Yes |

The shape of $f$ is easiest to compare on two features, where the whole model can be drawn.

{% include lab.html id="classifier-boundaries" title="The same data through five classifiers" caption="Every classifier here is really trained, in your browser. The opening one, k-NN with k = 1, makes no training errors and draws an island around every stray point. Lower the flexibility and test error falls, then rises again. On the checkerboard, compare logistic regression at degree 1, which cannot do better than guessing, with a decision tree. On the overlapping blobs no method can average below about 15% test error, because the classes themselves overlap. Tap the plot to add points: one outlier moves some boundaries and not others." %}

Notice which shapes each family finds natural. Trees cut parallel to the axes, k-NN follows the points, and linear and kernel models draw smooth curves. The best choice on a dataset is usually the one whose natural shapes match it.

The code examples share one synthetic classification dataset:

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_classification(n_samples=2000, n_features=20, n_informative=8,
                           random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y,
                                      random_state=0)
```

## Linear regression

Linear regression assumes the target is an affine function of the features plus noise:

$$\hat{y} = \mathbf{w}^\top \mathbf{x} + b = b + \sum_{j=1}^{d} w_j x_j$$

The weights are fitted by minimizing mean squared error, which is the maximum-likelihood estimate under Gaussian noise:

$$L(\mathbf{w}, b) = \frac{1}{n}\sum_{i=1}^{n}\bigl(y_i - \mathbf{w}^\top \mathbf{x}_i - b\bigr)^2$$

### Closed-form solution

With the data stacked into a design matrix $X \in \mathbb{R}^{n \times d}$ (including a column of ones for the intercept) and a target vector $\mathbf{y}$, the loss is convex. When $X$ has full column rank its unique minimizer is given by the **normal equations**:

$$\hat{\mathbf{w}} = (X^\top X)^{-1} X^\top \mathbf{y}$$

Geometrically, $X\hat{\mathbf{w}}$ is the orthogonal projection of $\mathbf{y}$ onto the column space of $X$. Libraries solve the system with a QR or SVD factorization rather than forming $(X^\top X)^{-1}$, because squaring the matrix squares its condition number and becomes unstable when features are nearly collinear.

### Regularization: ridge, lasso, elastic net

When features are correlated, or $d$ is large relative to $n$, least squares overfits and individual weights become large and unstable. A penalty on the weights fixes this:

| Method | Penalty | Effect | Closed form |
|--------|---------|--------|-------------|
| Ridge | $\lambda \lVert \mathbf{w}\rVert_2^2$ | Shrinks all weights smoothly; stabilizes collinear features | $(X^\top X + \lambda I)^{-1} X^\top \mathbf{y}$ |
| Lasso | $\lambda \lVert \mathbf{w}\rVert_1$ | Drives some weights exactly to zero (feature selection) | No; coordinate descent |
| Elastic net | $\lambda\bigl(\alpha\lVert \mathbf{w}\rVert_1 + \tfrac{1-\alpha}{2}\lVert \mathbf{w}\rVert_2^2\bigr)$ | Sparse like lasso, but keeps groups of correlated features together | No |

<figure class="fig">
<svg viewBox="0 0 740 320" role="img" aria-label="Coefficients of ten diabetes features as the penalty weakens. Ridge coefficients all leave zero together, lasso coefficients leave one at a time">
<path class="grid" d="M48 258.4H358"/>
<text x="42" y="262.4" class="t2" text-anchor="end">-40</text>
<path class="grid" d="M48 202.8H358"/>
<text x="42" y="206.8" class="t2" text-anchor="end">-20</text>
<path class="grid" d="M48 147.2H358"/>
<text x="42" y="151.2" class="t2" text-anchor="end">0</text>
<path class="grid" d="M48 91.6H358"/>
<text x="42" y="95.61" class="t2" text-anchor="end">20</text>
<path class="grid" d="M48 36.0H358"/>
<text x="42" y="40" class="t2" text-anchor="end">40</text>
<text x="94.11" y="281" class="t2" text-anchor="middle">10000</text>
<text x="226.1" y="281" class="t2" text-anchor="middle">100</text>
<text x="358" y="281" class="t2" text-anchor="middle">1</text>
<path class="axis" d="M48 36V264H358"/>
<text x="203" y="300" class="t2" text-anchor="middle">weaker penalty (smaller &#955;) &#8594;</text>
<text x="48" y="28" class="t2">coefficient</text>
<path class="axis" d="M48.0 146.9L51.5 146.8L55.0 146.8L58.4 146.7L61.9 146.7L65.4 146.6L68.9 146.5L72.4 146.5L75.9 146.4L79.3 146.3L82.8 146.2L86.3 146.1L89.8 145.9L93.3 145.8L96.8 145.7L100.2 145.5L103.7 145.3L107.2 145.2L110.7 145.0L114.2 144.8L117.7 144.6L121.1 144.4L124.6 144.2L128.1 144.0L131.6 143.8L135.1 143.6L138.6 143.4L142.0 143.3L145.5 143.1L149.0 143.0L152.5 142.9L156.0 142.8L159.5 142.8L162.9 142.8L166.4 142.8L169.9 142.8L173.4 142.9L176.9 143.0L180.4 143.2L183.8 143.3L187.3 143.5L190.8 143.7L194.3 144.0L197.8 144.2L201.3 144.4L204.7 144.7L208.2 144.9L211.7 145.1L215.2 145.4L218.7 145.6L222.2 145.8L225.6 146.0L229.1 146.2L232.6 146.4L236.1 146.5L239.6 146.7L243.1 146.8L246.5 146.9L250.0 147.1L253.5 147.2L257.0 147.3L260.5 147.4L264.0 147.5L267.4 147.5L270.9 147.6L274.4 147.7L277.9 147.7L281.4 147.8L284.9 147.8L288.3 147.9L291.8 147.9L295.3 148.0L298.8 148.0L302.3 148.1L305.8 148.1L309.2 148.1L312.7 148.1L316.2 148.2L319.7 148.2L323.2 148.2L326.7 148.3L330.1 148.3L333.6 148.3L337.1 148.3L340.6 148.3L344.1 148.4L347.6 148.4L351.0 148.4L354.5 148.4L358.0 148.4"/>
<path class="axis" d="M48.0 147.1L51.5 147.1L55.0 147.1L58.4 147.1L61.9 147.1L65.4 147.1L68.9 147.1L72.4 147.1L75.9 147.1L79.3 147.1L82.8 147.1L86.3 147.1L89.8 147.1L93.3 147.1L96.8 147.1L100.2 147.1L103.7 147.1L107.2 147.1L110.7 147.2L114.2 147.3L117.7 147.3L121.1 147.5L124.6 147.6L128.1 147.8L131.6 148.0L135.1 148.3L138.6 148.6L142.0 148.9L145.5 149.4L149.0 149.8L152.5 150.4L156.0 151.0L159.5 151.7L162.9 152.5L166.4 153.3L169.9 154.2L173.4 155.2L176.9 156.2L180.4 157.2L183.8 158.3L187.3 159.4L190.8 160.6L194.3 161.7L197.8 162.8L201.3 163.9L204.7 165.0L208.2 166.1L211.7 167.1L215.2 168.0L218.7 168.9L222.2 169.8L225.6 170.6L229.1 171.3L232.6 172.0L236.1 172.6L239.6 173.2L243.1 173.8L246.5 174.2L250.0 174.7L253.5 175.1L257.0 175.5L260.5 175.8L264.0 176.1L267.4 176.4L270.9 176.6L274.4 176.8L277.9 177.0L281.4 177.2L284.9 177.3L288.3 177.5L291.8 177.6L295.3 177.7L298.8 177.8L302.3 177.9L305.8 178.0L309.2 178.1L312.7 178.2L316.2 178.3L319.7 178.3L323.2 178.4L326.7 178.4L330.1 178.5L333.6 178.5L337.1 178.6L340.6 178.6L344.1 178.6L347.6 178.7L351.0 178.7L354.5 178.7L358.0 178.7"/>
<path class="s1" d="M48.0 146.1L51.5 146.0L55.0 145.8L58.4 145.7L61.9 145.5L65.4 145.3L68.9 145.0L72.4 144.8L75.9 144.5L79.3 144.1L82.8 143.8L86.3 143.3L89.8 142.9L93.3 142.4L96.8 141.8L100.2 141.2L103.7 140.5L107.2 139.8L110.7 139.0L114.2 138.1L117.7 137.2L121.1 136.2L124.6 135.1L128.1 133.9L131.6 132.7L135.1 131.3L138.6 129.9L142.0 128.4L145.5 126.9L149.0 125.2L152.5 123.5L156.0 121.8L159.5 119.9L162.9 118.1L166.4 116.2L169.9 114.3L173.4 112.3L176.9 110.4L180.4 108.4L183.8 106.5L187.3 104.6L190.8 102.7L194.3 100.9L197.8 99.2L201.3 97.5L204.7 95.9L208.2 94.3L211.7 92.9L215.2 91.5L218.7 90.2L222.2 89.0L225.6 87.9L229.1 86.9L232.6 85.9L236.1 85.1L239.6 84.3L243.1 83.6L246.5 82.9L250.0 82.4L253.5 81.8L257.0 81.4L260.5 81.0L264.0 80.6L267.4 80.2L270.9 80.0L274.4 79.7L277.9 79.5L281.4 79.3L284.9 79.1L288.3 79.0L291.8 78.8L295.3 78.7L298.8 78.6L302.3 78.5L305.8 78.5L309.2 78.4L312.7 78.4L316.2 78.4L319.7 78.3L323.2 78.3L326.7 78.3L330.1 78.3L333.6 78.3L337.1 78.3L340.6 78.3L344.1 78.3L347.6 78.3L351.0 78.3L354.5 78.3L358.0 78.3"/>
<path class="s3" d="M48.0 146.4L51.5 146.3L55.0 146.2L58.4 146.1L61.9 145.9L65.4 145.8L68.9 145.6L72.4 145.4L75.9 145.2L79.3 144.9L82.8 144.6L86.3 144.3L89.8 144.0L93.3 143.6L96.8 143.2L100.2 142.8L103.7 142.3L107.2 141.8L110.7 141.2L114.2 140.6L117.7 139.9L121.1 139.2L124.6 138.4L128.1 137.6L131.6 136.8L135.1 135.9L138.6 134.9L142.0 133.9L145.5 132.9L149.0 131.8L152.5 130.7L156.0 129.6L159.5 128.5L162.9 127.3L166.4 126.2L169.9 125.0L173.4 123.8L176.9 122.7L180.4 121.5L183.8 120.4L187.3 119.4L190.8 118.3L194.3 117.3L197.8 116.3L201.3 115.4L204.7 114.5L208.2 113.6L211.7 112.9L215.2 112.1L218.7 111.4L222.2 110.8L225.6 110.2L229.1 109.7L232.6 109.2L236.1 108.7L239.6 108.3L243.1 107.9L246.5 107.6L250.0 107.3L253.5 107.0L257.0 106.7L260.5 106.5L264.0 106.3L267.4 106.1L270.9 106.0L274.4 105.8L277.9 105.7L281.4 105.5L284.9 105.4L288.3 105.3L291.8 105.3L295.3 105.2L298.8 105.1L302.3 105.0L305.8 105.0L309.2 104.9L312.7 104.9L316.2 104.8L319.7 104.8L323.2 104.7L326.7 104.7L330.1 104.7L333.6 104.6L337.1 104.6L340.6 104.6L344.1 104.6L347.6 104.5L351.0 104.5L354.5 104.5L358.0 104.5"/>
<path class="axis" d="M48.0 146.8L51.5 146.8L55.0 146.7L58.4 146.7L61.9 146.6L65.4 146.6L68.9 146.5L72.4 146.4L75.9 146.3L79.3 146.2L82.8 146.1L86.3 146.0L89.8 145.8L93.3 145.7L96.8 145.6L100.2 145.4L103.7 145.2L107.2 145.1L110.7 144.9L114.2 144.7L117.7 144.6L121.1 144.4L124.6 144.3L128.1 144.1L131.6 144.0L135.1 143.9L138.6 143.8L142.0 143.8L145.5 143.8L149.0 143.8L152.5 143.9L156.0 144.0L159.5 144.2L162.9 144.4L166.4 144.7L169.9 145.0L173.4 145.3L176.9 145.7L180.4 146.1L183.8 146.5L187.3 146.9L190.8 147.4L194.3 147.9L197.8 148.4L201.3 148.9L204.7 149.4L208.2 150.0L211.7 150.5L215.2 151.1L218.7 151.7L222.2 152.3L225.6 152.9L229.1 153.5L232.6 154.2L236.1 155.0L239.6 155.7L243.1 156.6L246.5 157.5L250.0 158.4L253.5 159.5L257.0 160.6L260.5 161.8L264.0 163.2L267.4 164.6L270.9 166.2L274.4 167.9L277.9 169.8L281.4 171.7L284.9 173.8L288.3 176.1L291.8 178.5L295.3 181.0L298.8 183.6L302.3 186.4L305.8 189.3L309.2 192.2L312.7 195.2L316.2 198.2L319.7 201.3L323.2 204.4L326.7 207.4L330.1 210.4L333.6 213.4L337.1 216.2L340.6 219.0L344.1 221.6L347.6 224.1L351.0 226.5L354.5 228.8L358.0 230.9"/>
<path class="axis" d="M48.0 146.9L51.5 146.9L55.0 146.8L58.4 146.8L61.9 146.7L65.4 146.7L68.9 146.6L72.4 146.6L75.9 146.5L79.3 146.4L82.8 146.3L86.3 146.2L89.8 146.1L93.3 146.0L96.8 145.9L100.2 145.8L103.7 145.7L107.2 145.6L110.7 145.5L114.2 145.4L117.7 145.4L121.1 145.3L124.6 145.3L128.1 145.2L131.6 145.3L135.1 145.3L138.6 145.4L142.0 145.5L145.5 145.7L149.0 146.0L152.5 146.3L156.0 146.6L159.5 147.0L162.9 147.5L166.4 148.0L169.9 148.6L173.4 149.2L176.9 149.8L180.4 150.5L183.8 151.2L187.3 151.9L190.8 152.6L194.3 153.3L197.8 153.9L201.3 154.6L204.7 155.2L208.2 155.7L211.7 156.2L215.2 156.6L218.7 157.0L222.2 157.3L225.6 157.5L229.1 157.6L232.6 157.7L236.1 157.6L239.6 157.5L243.1 157.3L246.5 156.9L250.0 156.5L253.5 156.0L257.0 155.3L260.5 154.6L264.0 153.7L267.4 152.7L270.9 151.6L274.4 150.3L277.9 149.0L281.4 147.5L284.9 145.9L288.3 144.2L291.8 142.3L295.3 140.3L298.8 138.3L302.3 136.1L305.8 133.9L309.2 131.6L312.7 129.2L316.2 126.8L319.7 124.3L323.2 121.9L326.7 119.5L330.1 117.1L333.6 114.8L337.1 112.5L340.6 110.3L344.1 108.3L347.6 106.3L351.0 104.4L354.5 102.6L358.0 100.9"/>
<path class="axis" d="M48.0 147.9L51.5 148.0L55.0 148.1L58.4 148.2L61.9 148.4L65.4 148.5L68.9 148.7L72.4 148.9L75.9 149.0L79.3 149.3L82.8 149.5L86.3 149.8L89.8 150.1L93.3 150.4L96.8 150.7L100.2 151.1L103.7 151.5L107.2 152.0L110.7 152.5L114.2 153.0L117.7 153.5L121.1 154.1L124.6 154.8L128.1 155.4L131.6 156.1L135.1 156.8L138.6 157.6L142.0 158.3L145.5 159.1L149.0 159.9L152.5 160.7L156.0 161.5L159.5 162.3L162.9 163.1L166.4 163.9L169.9 164.6L173.4 165.4L176.9 166.1L180.4 166.7L183.8 167.4L187.3 168.0L190.8 168.6L194.3 169.1L197.8 169.6L201.3 170.1L204.7 170.5L208.2 170.9L211.7 171.2L215.2 171.5L218.7 171.8L222.2 172.0L225.6 172.2L229.1 172.3L232.6 172.4L236.1 172.4L239.6 172.4L243.1 172.4L246.5 172.3L250.0 172.1L253.5 172.0L257.0 171.7L260.5 171.4L264.0 171.0L267.4 170.6L270.9 170.1L274.4 169.5L277.9 168.8L281.4 168.1L284.9 167.3L288.3 166.5L291.8 165.5L295.3 164.5L298.8 163.4L302.3 162.3L305.8 161.1L309.2 159.9L312.7 158.6L316.2 157.3L319.7 156.0L323.2 154.7L326.7 153.4L330.1 152.1L333.6 150.8L337.1 149.6L340.6 148.4L344.1 147.2L347.6 146.1L351.0 145.1L354.5 144.1L358.0 143.2"/>
<path class="axis" d="M48.0 146.4L51.5 146.3L55.0 146.2L58.4 146.1L61.9 146.0L65.4 145.8L68.9 145.7L72.4 145.5L75.9 145.3L79.3 145.0L82.8 144.8L86.3 144.5L89.8 144.2L93.3 143.9L96.8 143.5L100.2 143.2L103.7 142.7L107.2 142.3L110.7 141.8L114.2 141.3L117.7 140.8L121.1 140.3L124.6 139.7L128.1 139.1L131.6 138.5L135.1 137.9L138.6 137.3L142.0 136.7L145.5 136.2L149.0 135.6L152.5 135.0L156.0 134.5L159.5 134.0L162.9 133.6L166.4 133.2L169.9 132.8L173.4 132.5L176.9 132.2L180.4 131.9L183.8 131.7L187.3 131.5L190.8 131.4L194.3 131.2L197.8 131.2L201.3 131.1L204.7 131.1L208.2 131.1L211.7 131.1L215.2 131.1L218.7 131.2L222.2 131.2L225.6 131.3L229.1 131.4L232.6 131.5L236.1 131.6L239.6 131.7L243.1 131.8L246.5 131.8L250.0 131.9L253.5 132.0L257.0 132.1L260.5 132.1L264.0 132.2L267.4 132.2L270.9 132.2L274.4 132.2L277.9 132.1L281.4 132.0L284.9 131.9L288.3 131.8L291.8 131.7L295.3 131.5L298.8 131.3L302.3 131.0L305.8 130.8L309.2 130.5L312.7 130.2L316.2 129.9L319.7 129.6L323.2 129.3L326.7 129.0L330.1 128.6L333.6 128.3L337.1 128.0L340.6 127.7L344.1 127.4L347.6 127.1L351.0 126.8L354.5 126.6L358.0 126.3"/>
<path class="s2" d="M48.0 146.2L51.5 146.0L55.0 145.9L58.4 145.7L61.9 145.6L65.4 145.3L68.9 145.1L72.4 144.9L75.9 144.6L79.3 144.3L82.8 143.9L86.3 143.5L89.8 143.1L93.3 142.6L96.8 142.1L100.2 141.6L103.7 140.9L107.2 140.3L110.7 139.5L114.2 138.8L117.7 137.9L121.1 137.0L124.6 136.0L128.1 135.0L131.6 133.9L135.1 132.7L138.6 131.5L142.0 130.3L145.5 128.9L149.0 127.6L152.5 126.2L156.0 124.7L159.5 123.2L162.9 121.7L166.4 120.2L169.9 118.6L173.4 117.0L176.9 115.4L180.4 113.9L183.8 112.3L187.3 110.7L190.8 109.2L194.3 107.6L197.8 106.1L201.3 104.6L204.7 103.2L208.2 101.8L211.7 100.4L215.2 99.1L218.7 97.9L222.2 96.7L225.6 95.5L229.1 94.4L232.6 93.3L236.1 92.2L239.6 91.2L243.1 90.3L246.5 89.3L250.0 88.4L253.5 87.5L257.0 86.5L260.5 85.6L264.0 84.7L267.4 83.8L270.9 82.9L274.4 81.9L277.9 81.0L281.4 80.0L284.9 79.0L288.3 77.9L291.8 76.8L295.3 75.7L298.8 74.6L302.3 73.4L305.8 72.3L309.2 71.0L312.7 69.8L316.2 68.6L319.7 67.4L323.2 66.2L326.7 65.0L330.1 63.8L333.6 62.6L337.1 61.5L340.6 60.5L344.1 59.5L347.6 58.5L351.0 57.6L354.5 56.7L358.0 55.9"/>
<path class="axis" d="M48.0 146.5L51.5 146.4L55.0 146.3L58.4 146.2L61.9 146.1L65.4 146.0L68.9 145.8L72.4 145.7L75.9 145.5L79.3 145.3L82.8 145.0L86.3 144.8L89.8 144.5L93.3 144.2L96.8 143.9L100.2 143.5L103.7 143.2L107.2 142.7L110.7 142.3L114.2 141.8L117.7 141.3L121.1 140.8L124.6 140.3L128.1 139.7L131.6 139.2L135.1 138.6L138.6 138.0L142.0 137.4L145.5 136.8L149.0 136.2L152.5 135.6L156.0 135.1L159.5 134.6L162.9 134.1L166.4 133.7L169.9 133.4L173.4 133.0L176.9 132.8L180.4 132.6L183.8 132.4L187.3 132.3L190.8 132.3L194.3 132.3L197.8 132.4L201.3 132.5L204.7 132.6L208.2 132.8L211.7 133.0L215.2 133.3L218.7 133.5L222.2 133.8L225.6 134.0L229.1 134.3L232.6 134.6L236.1 134.8L239.6 135.1L243.1 135.3L246.5 135.6L250.0 135.8L253.5 136.0L257.0 136.2L260.5 136.4L264.0 136.5L267.4 136.7L270.9 136.8L274.4 136.9L277.9 137.0L281.4 137.2L284.9 137.3L288.3 137.3L291.8 137.4L295.3 137.5L298.8 137.6L302.3 137.6L305.8 137.7L309.2 137.7L312.7 137.8L316.2 137.8L319.7 137.9L323.2 137.9L326.7 137.9L330.1 138.0L333.6 138.0L337.1 138.0L340.6 138.0L344.1 138.1L347.6 138.1L351.0 138.1L354.5 138.1L358.0 138.1"/>
<path class="axis" d="M48 147.2H358"/>
<text x="238" y="22" class="th" text-anchor="middle">Ridge: all shrink, none reach zero</text>
<text x="222.2" y="79.02" text-anchor="end">body mass</text>
<text x="354" y="45.9" text-anchor="end">triglycerides</text>
<text x="305.8" y="98.97" text-anchor="middle">blood pressure</text>
<path class="grid" d="M414 258.4H724"/>
<text x="408" y="262.4" class="t2" text-anchor="end">-40</text>
<path class="grid" d="M414 202.8H724"/>
<text x="408" y="206.8" class="t2" text-anchor="end">-20</text>
<path class="grid" d="M414 147.2H724"/>
<text x="408" y="151.2" class="t2" text-anchor="end">0</text>
<path class="grid" d="M414 91.6H724"/>
<text x="408" y="95.61" class="t2" text-anchor="end">20</text>
<path class="grid" d="M414 36.0H724"/>
<text x="408" y="40" class="t2" text-anchor="end">40</text>
<text x="486.2" y="281" class="t2" text-anchor="middle">10</text>
<text x="589.6" y="281" class="t2" text-anchor="middle">1</text>
<text x="692.9" y="281" class="t2" text-anchor="middle">0.1</text>
<path class="axis" d="M414 36V264H724"/>
<text x="569" y="300" class="t2" text-anchor="middle">weaker penalty (smaller &#955;) &#8594;</text>
<path class="axis" d="M414.0 147.2L417.5 147.2L421.0 147.2L424.4 147.2L427.9 147.2L431.4 147.2L434.9 147.2L438.4 147.2L441.9 147.2L445.3 147.2L448.8 147.2L452.3 147.2L455.8 147.2L459.3 147.2L462.8 147.2L466.2 147.2L469.7 147.2L473.2 147.2L476.7 147.2L480.2 147.2L483.7 147.2L487.1 147.2L490.6 147.2L494.1 147.2L497.6 147.2L501.1 147.2L504.6 147.2L508.0 147.2L511.5 147.2L515.0 147.2L518.5 147.2L522.0 147.2L525.5 147.2L528.9 147.2L532.4 147.2L535.9 147.2L539.4 147.2L542.9 147.2L546.4 147.2L549.8 147.2L553.3 147.2L556.8 147.2L560.3 147.2L563.8 147.2L567.3 147.2L570.7 147.2L574.2 147.2L577.7 147.2L581.2 147.2L584.7 147.2L588.2 147.2L591.6 147.2L595.1 147.2L598.6 147.2L602.1 147.2L605.6 147.2L609.1 147.2L612.5 147.2L616.0 147.2L619.5 147.2L623.0 147.2L626.5 147.2L630.0 147.2L633.4 147.2L636.9 147.2L640.4 147.2L643.9 147.2L647.4 147.2L650.9 147.2L654.3 147.3L657.8 147.3L661.3 147.4L664.8 147.5L668.3 147.6L671.8 147.7L675.2 147.7L678.7 147.8L682.2 147.8L685.7 147.9L689.2 147.9L692.7 148.0L696.1 148.0L699.6 148.0L703.1 148.1L706.6 148.1L710.1 148.1L713.6 148.1L717.0 148.2L720.5 148.2L724.0 148.2"/>
<path class="axis" d="M414.0 147.2L417.5 147.2L421.0 147.2L424.4 147.2L427.9 147.2L431.4 147.2L434.9 147.2L438.4 147.2L441.9 147.2L445.3 147.2L448.8 147.2L452.3 147.2L455.8 147.2L459.3 147.2L462.8 147.2L466.2 147.2L469.7 147.2L473.2 147.2L476.7 147.2L480.2 147.2L483.7 147.2L487.1 147.2L490.6 147.2L494.1 147.2L497.6 147.2L501.1 147.2L504.6 147.2L508.0 147.4L511.5 149.7L515.0 151.9L518.5 153.9L522.0 155.7L525.5 157.4L528.9 159.0L532.4 160.5L535.9 161.9L539.4 163.1L542.9 164.2L546.4 165.3L549.8 166.2L553.3 167.1L556.8 167.9L560.3 168.7L563.8 169.4L567.3 170.0L570.7 170.6L574.2 171.1L577.7 171.7L581.2 172.1L584.7 172.6L588.2 173.0L591.6 173.4L595.1 173.7L598.6 174.1L602.1 174.4L605.6 174.7L609.1 175.0L612.5 175.3L616.0 175.5L619.5 175.8L623.0 176.0L626.5 176.2L630.0 176.3L633.4 176.5L636.9 176.7L640.4 176.8L643.9 176.9L647.4 177.0L650.9 177.2L654.3 177.3L657.8 177.4L661.3 177.5L664.8 177.6L668.3 177.7L671.8 177.8L675.2 177.9L678.7 178.0L682.2 178.1L685.7 178.1L689.2 178.2L692.7 178.2L696.1 178.3L699.6 178.4L703.1 178.4L706.6 178.5L710.1 178.5L713.6 178.6L717.0 178.6L720.5 178.6L724.0 178.6"/>
<path class="s1" d="M414.0 147.2L417.5 147.2L421.0 140.7L424.4 134.1L427.9 128.4L431.4 123.2L434.9 118.3L438.4 113.8L441.9 109.6L445.3 105.7L448.8 102.2L452.3 99.0L455.8 96.6L459.3 94.5L462.8 92.4L466.2 90.6L469.7 89.1L473.2 88.0L476.7 86.9L480.2 85.9L483.7 85.0L487.1 84.2L490.6 83.4L494.1 82.7L497.6 82.0L501.1 81.4L504.6 80.8L508.0 80.3L511.5 80.2L515.0 80.0L518.5 79.8L522.0 79.7L525.5 79.6L528.9 79.6L532.4 79.5L535.9 79.5L539.4 79.4L542.9 79.2L546.4 79.1L549.8 79.0L553.3 78.9L556.8 78.8L560.3 78.7L563.8 78.6L567.3 78.6L570.7 78.5L574.2 78.4L577.7 78.4L581.2 78.3L584.7 78.2L588.2 78.2L591.6 78.2L595.1 78.1L598.6 78.0L602.1 78.0L605.6 77.9L609.1 77.9L612.5 77.8L616.0 77.8L619.5 77.8L623.0 77.7L626.5 77.7L630.0 77.7L633.4 77.6L636.9 77.6L640.4 77.6L643.9 77.6L647.4 77.6L650.9 77.6L654.3 77.6L657.8 77.7L661.3 77.7L664.8 77.8L668.3 77.8L671.8 77.9L675.2 77.9L678.7 78.0L682.2 78.0L685.7 78.0L689.2 78.1L692.7 78.1L696.1 78.1L699.6 78.2L703.1 78.2L706.6 78.2L710.1 78.3L713.6 78.3L717.0 78.3L720.5 78.3L724.0 78.3"/>
<path class="s3" d="M414.0 147.2L417.5 147.2L421.0 147.2L424.4 147.2L427.9 147.2L431.4 147.2L434.9 147.2L438.4 147.2L441.9 147.2L445.3 147.2L448.8 147.2L452.3 146.8L455.8 144.3L459.3 141.9L462.8 139.7L466.2 137.7L469.7 135.8L473.2 133.9L476.7 132.3L480.2 130.7L483.7 129.3L487.1 128.0L490.6 126.7L494.1 125.6L497.6 124.6L501.1 123.6L504.6 122.7L508.0 121.8L511.5 120.5L515.0 119.3L518.5 118.1L522.0 117.1L525.5 116.1L528.9 115.3L532.4 114.6L535.9 113.9L539.4 113.3L542.9 112.7L546.4 112.1L549.8 111.7L553.3 111.2L556.8 110.8L560.3 110.4L563.8 110.0L567.3 109.7L570.7 109.4L574.2 109.1L577.7 108.8L581.2 108.6L584.7 108.3L588.2 108.1L591.6 107.9L595.1 107.7L598.6 107.5L602.1 107.3L605.6 107.1L609.1 106.9L612.5 106.8L616.0 106.6L619.5 106.5L623.0 106.3L626.5 106.2L630.0 106.1L633.4 106.0L636.9 105.9L640.4 105.8L643.9 105.8L647.4 105.7L650.9 105.6L654.3 105.5L657.8 105.4L661.3 105.4L664.8 105.3L668.3 105.2L671.8 105.1L675.2 105.1L678.7 105.0L682.2 105.0L685.7 104.9L689.2 104.9L692.7 104.8L696.1 104.8L699.6 104.8L703.1 104.8L706.6 104.7L710.1 104.7L713.6 104.7L717.0 104.7L720.5 104.6L724.0 104.6"/>
<path class="axis" d="M414.0 147.2L417.5 147.2L421.0 147.2L424.4 147.2L427.9 147.2L431.4 147.2L434.9 147.2L438.4 147.2L441.9 147.2L445.3 147.2L448.8 147.2L452.3 147.2L455.8 147.2L459.3 147.2L462.8 147.2L466.2 147.2L469.7 147.2L473.2 147.2L476.7 147.2L480.2 147.2L483.7 147.2L487.1 147.2L490.6 147.2L494.1 147.2L497.6 147.2L501.1 147.2L504.6 147.2L508.0 147.2L511.5 147.2L515.0 147.2L518.5 147.2L522.0 147.2L525.5 147.2L528.9 147.2L532.4 147.2L535.9 147.2L539.4 148.5L542.9 149.9L546.4 151.1L549.8 152.3L553.3 153.3L556.8 154.3L560.3 155.2L563.8 156.1L567.3 156.9L570.7 157.6L574.2 158.3L577.7 158.9L581.2 159.5L584.7 160.0L588.2 160.5L591.6 160.9L595.1 162.1L598.6 163.3L602.1 164.3L605.6 165.3L609.1 166.2L612.5 167.1L616.0 167.8L619.5 168.6L623.0 169.2L626.5 169.9L630.0 170.4L633.4 171.0L636.9 171.5L640.4 171.9L643.9 172.3L647.4 172.7L650.9 174.2L654.3 180.0L657.8 185.3L661.3 190.3L664.8 194.8L668.3 199.1L671.8 203.0L675.2 206.7L678.7 210.1L682.2 213.2L685.7 216.1L689.2 218.8L692.7 220.7L696.1 221.3L699.6 221.9L703.1 222.5L706.6 223.0L710.1 223.4L713.6 223.9L717.0 225.6L720.5 227.5L724.0 229.4"/>
<path class="axis" d="M414.0 147.2L417.5 147.2L421.0 147.2L424.4 147.2L427.9 147.2L431.4 147.2L434.9 147.2L438.4 147.2L441.9 147.2L445.3 147.2L448.8 147.2L452.3 147.2L455.8 147.2L459.3 147.2L462.8 147.2L466.2 147.2L469.7 147.2L473.2 147.2L476.7 147.2L480.2 147.2L483.7 147.2L487.1 147.2L490.6 147.2L494.1 147.2L497.6 147.2L501.1 147.2L504.6 147.2L508.0 147.2L511.5 147.2L515.0 147.2L518.5 147.2L522.0 147.2L525.5 147.2L528.9 147.2L532.4 147.2L535.9 147.2L539.4 147.2L542.9 147.2L546.4 147.2L549.8 147.2L553.3 147.2L556.8 147.2L560.3 147.2L563.8 147.2L567.3 147.2L570.7 147.2L574.2 147.2L577.7 147.2L581.2 147.2L584.7 147.2L588.2 147.2L591.6 147.2L595.1 147.2L598.6 147.2L602.1 147.2L605.6 147.2L609.1 147.2L612.5 147.2L616.0 147.2L619.5 147.2L623.0 147.2L626.5 147.2L630.0 147.2L633.4 147.2L636.9 147.2L640.4 147.2L643.9 147.2L647.4 147.2L650.9 146.2L654.3 141.7L657.8 137.4L661.3 133.5L664.8 129.8L668.3 126.4L671.8 123.3L675.2 120.3L678.7 117.6L682.2 115.2L685.7 112.8L689.2 110.7L692.7 109.1L696.1 108.4L699.6 107.8L703.1 107.3L706.6 106.8L710.1 106.3L713.6 105.8L717.0 104.5L720.5 103.0L724.0 101.6"/>
<path class="axis" d="M414.0 147.2L417.5 147.2L421.0 147.2L424.4 147.2L427.9 147.2L431.4 147.2L434.9 147.2L438.4 147.2L441.9 147.2L445.3 147.2L448.8 147.2L452.3 147.2L455.8 147.2L459.3 147.2L462.8 147.2L466.2 147.2L469.7 148.2L473.2 150.1L476.7 151.8L480.2 153.3L483.7 154.8L487.1 156.2L490.6 157.4L494.1 158.6L497.6 159.6L501.1 160.6L504.6 161.5L508.0 162.5L511.5 164.2L515.0 165.8L518.5 167.2L522.0 168.6L525.5 169.9L528.9 171.0L532.4 172.1L535.9 173.1L539.4 173.5L542.9 173.9L546.4 174.2L549.8 174.5L553.3 174.8L556.8 175.1L560.3 175.3L563.8 175.5L567.3 175.7L570.7 175.9L574.2 176.1L577.7 176.3L581.2 176.4L584.7 176.6L588.2 176.7L591.6 176.8L595.1 176.0L598.6 175.1L602.1 174.2L605.6 173.5L609.1 172.7L612.5 172.1L616.0 171.5L619.5 170.9L623.0 170.4L626.5 169.9L630.0 169.4L633.4 169.0L636.9 168.6L640.4 168.3L643.9 168.0L647.4 167.6L650.9 166.9L654.3 164.4L657.8 162.2L661.3 160.1L664.8 158.1L668.3 156.3L671.8 154.7L675.2 153.1L678.7 151.7L682.2 150.3L685.7 149.1L689.2 148.0L692.7 147.2L696.1 147.2L699.6 147.2L703.1 147.2L706.6 147.2L710.1 147.2L713.6 147.2L717.0 146.5L720.5 145.5L724.0 144.6"/>
<path class="axis" d="M414.0 147.2L417.5 147.2L421.0 147.2L424.4 147.2L427.9 147.2L431.4 147.2L434.9 147.2L438.4 147.2L441.9 147.2L445.3 147.2L448.8 147.2L452.3 147.2L455.8 147.2L459.3 147.2L462.8 147.2L466.2 147.2L469.7 147.2L473.2 147.2L476.7 147.2L480.2 147.2L483.7 147.2L487.1 147.2L490.6 147.2L494.1 147.2L497.6 147.2L501.1 147.2L504.6 147.2L508.0 147.2L511.5 147.2L515.0 147.2L518.5 147.2L522.0 147.2L525.5 147.2L528.9 147.2L532.4 147.2L535.9 147.2L539.4 147.2L542.9 147.2L546.4 147.2L549.8 147.2L553.3 147.2L556.8 147.2L560.3 147.2L563.8 147.2L567.3 147.2L570.7 147.2L574.2 147.2L577.7 147.2L581.2 147.2L584.7 147.2L588.2 147.2L591.6 147.2L595.1 145.9L598.6 144.6L602.1 143.3L605.6 142.2L609.1 141.1L612.5 140.1L616.0 139.2L619.5 138.4L623.0 137.6L626.5 136.9L630.0 136.2L633.4 135.6L636.9 135.0L640.4 134.5L643.9 134.0L647.4 133.5L650.9 133.0L654.3 132.3L657.8 131.7L661.3 131.1L664.8 130.6L668.3 130.1L671.8 129.6L675.2 129.2L678.7 128.8L682.2 128.4L685.7 128.1L689.2 127.7L692.7 127.6L696.1 127.8L699.6 128.0L703.1 128.2L706.6 128.4L710.1 128.5L713.6 128.7L717.0 128.4L720.5 128.1L724.0 127.8"/>
<path class="s2" d="M414.0 147.2L417.5 147.2L421.0 147.2L424.4 142.1L427.9 136.4L431.4 131.1L434.9 126.2L438.4 121.7L441.9 117.6L445.3 113.7L448.8 110.1L452.3 106.9L455.8 104.6L459.3 102.4L462.8 100.4L466.2 98.5L469.7 97.1L473.2 96.0L476.7 95.1L480.2 94.2L483.7 93.3L487.1 92.6L490.6 91.9L494.1 91.2L497.6 90.6L501.1 90.0L504.6 89.5L508.0 89.0L511.5 88.7L515.0 88.4L518.5 88.1L522.0 87.8L525.5 87.6L528.9 87.5L532.4 87.5L535.9 87.4L539.4 86.6L542.9 85.8L546.4 85.0L549.8 84.4L553.3 83.7L556.8 83.1L560.3 82.6L563.8 82.1L567.3 81.6L570.7 81.2L574.2 80.8L577.7 80.4L581.2 80.0L584.7 79.7L588.2 79.4L591.6 79.2L595.1 79.0L598.6 78.8L602.1 78.6L605.6 78.4L609.1 78.3L612.5 78.1L616.0 78.0L619.5 77.9L623.0 77.8L626.5 77.7L630.0 77.6L633.4 77.5L636.9 77.4L640.4 77.3L643.9 77.3L647.4 77.2L650.9 76.7L654.3 74.6L657.8 72.6L661.3 70.8L664.8 69.1L668.3 67.5L671.8 66.0L675.2 64.7L678.7 63.4L682.2 62.3L685.7 61.2L689.2 60.2L692.7 59.4L696.1 59.2L699.6 58.9L703.1 58.6L706.6 58.4L710.1 58.2L713.6 58.0L717.0 57.4L720.5 56.7L724.0 56.0"/>
<path class="axis" d="M414.0 147.2L417.5 147.2L421.0 147.2L424.4 147.2L427.9 147.2L431.4 147.2L434.9 147.2L438.4 147.2L441.9 147.2L445.3 147.2L448.8 147.2L452.3 147.2L455.8 147.2L459.3 147.2L462.8 147.2L466.2 147.2L469.7 147.2L473.2 147.2L476.7 147.2L480.2 147.2L483.7 147.2L487.1 147.2L490.6 147.2L494.1 147.2L497.6 147.2L501.1 147.2L504.6 147.2L508.0 147.2L511.5 147.2L515.0 147.2L518.5 147.2L522.0 147.2L525.5 147.1L528.9 146.6L532.4 146.1L535.9 145.7L539.4 145.1L542.9 144.5L546.4 144.0L549.8 143.5L553.3 143.1L556.8 142.7L560.3 142.3L563.8 142.0L567.3 141.7L570.7 141.4L574.2 141.1L577.7 140.8L581.2 140.6L584.7 140.4L588.2 140.2L591.6 140.0L595.1 139.9L598.6 139.7L602.1 139.6L605.6 139.5L609.1 139.4L612.5 139.3L616.0 139.2L619.5 139.2L623.0 139.1L626.5 139.0L630.0 139.0L633.4 138.9L636.9 138.9L640.4 138.8L643.9 138.8L647.4 138.7L650.9 138.7L654.3 138.7L657.8 138.6L661.3 138.6L664.8 138.6L668.3 138.6L671.8 138.5L675.2 138.5L678.7 138.5L682.2 138.5L685.7 138.5L689.2 138.5L692.7 138.4L696.1 138.4L699.6 138.4L703.1 138.4L706.6 138.4L710.1 138.4L713.6 138.3L717.0 138.3L720.5 138.3L724.0 138.3"/>
<path class="axis" d="M414 147.2H724"/>
<text x="569" y="22" class="th" text-anchor="middle">Lasso: weights switch on one by one</text>
<text x="497.6" y="72.01" text-anchor="end">body mass</text>
<text x="720" y="46.01" text-anchor="end">triglycerides</text>
<text x="636.9" y="99.93" text-anchor="middle">blood pressure</text>
</svg>
<figcaption>Coefficient paths on scikit-learn's diabetes data (442 patients, 10 standardized features). Reading right to left is increasing the penalty. The lasso discards features in turn, so a point on its path is also a choice of features. The labeled line for triglycerides is the log-triglyceride measurement <code>s5</code>.</figcaption>
</figure>

$$L_{\text{ridge}} = \lVert \mathbf{y} - X\mathbf{w}\rVert_2^2 + \lambda\lVert \mathbf{w}\rVert_2^2, \qquad L_{\text{lasso}} = \lVert \mathbf{y} - X\mathbf{w}\rVert_2^2 + \lambda\lVert \mathbf{w}\rVert_1$$

The intercept is not penalized. Because the penalty treats all weights alike, features must be on comparable scales, so standardize them first. In scikit-learn $\lambda$ is called `alpha`, and its scale differs between models: `Ridge` penalizes the *sum* of squared errors as written here, while `Lasso` and `ElasticNet` use the sum divided by $2n$, so an `alpha` cannot be carried from one to the other. `RidgeCV`, `LassoCV`, and `ElasticNetCV` choose it by cross-validation.

```python
from sklearn.linear_model import LinearRegression, Ridge, LassoCV
from sklearn.model_selection import cross_val_score

rng = np.random.default_rng(0)
Xr = rng.standard_normal((500, 10))
true_w = np.array([3, 0, -2, 0, 0, 1.5, 0, 0, 0, 0.0])
yr = Xr @ true_w + 0.5 * rng.standard_normal(500)

models = {
    "OLS":   make_pipeline(StandardScaler(), LinearRegression()),
    "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "Lasso": make_pipeline(StandardScaler(), LassoCV(cv=5)),  # picks alpha by CV
}
for name, model in models.items():
    r2 = cross_val_score(model, Xr, yr, cv=5, scoring="r2").mean()
    print(f"{name:6s} CV R^2 = {r2:.3f}")

lasso = models["Lasso"].fit(Xr, yr)
print("Lasso coefficients:", np.round(lasso[-1].coef_, 2))
# [ 2.96 -0.01 -1.98 -0.03  0.    1.52  0.02 -0.03  0.01  0.03]
```

The three real effects are recovered, but only one of the seven useless features is dropped completely. Cross-validation picks the penalty that predicts best, and that is weaker than the penalty that selects the right features. If selection is the goal, use a larger `alpha` than `LassoCV` suggests.

**Assumptions and diagnostics.** The model assumes a linear relationship, errors with constant variance, and limited multicollinearity. Plot residuals against fitted values: a funnel shape suggests transforming the target (for example, $\log y$), and curvature suggests adding polynomial, spline (`SplineTransformer`), or interaction features. Each coefficient is the change in $\hat{y}$ per unit change in $x_j$ with the other features held fixed, which is only a causal statement if the data were collected to support one.

## Logistic regression

Logistic regression is a **classification** model. It passes a linear score through the sigmoid to produce a probability:

$$p(y = 1 \mid \mathbf{x}) = \sigma(\mathbf{w}^\top \mathbf{x} + b), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}$$

Equivalently, the log-odds $\log\frac{p}{1-p}$ is linear in $\mathbf{x}$, so $e^{w_j}$ is the multiplicative change in the odds per unit increase of $x_j$ (an **odds ratio**). The decision boundary $\mathbf{w}^\top \mathbf{x} + b = 0$ is a hyperplane. The weights minimize binary cross-entropy (the negative log-likelihood), which is convex:

$$L(\mathbf{w}, b) = -\frac{1}{n}\sum_{i=1}^{n}\Bigl[\,y_i \log \hat{p}_i + (1 - y_i)\log(1 - \hat{p}_i)\,\Bigr]$$

There is no closed form, but the gradient has the same shape as in linear regression, with the prediction passed through the sigmoid, so solvers that use curvature, such as L-BFGS and Newton-CG, converge quickly:

$$\nabla_{\mathbf{w}} L = \frac{1}{n}\sum_{i=1}^{n}(\hat{p}_i - y_i)\,\mathbf{x}_i$$

### Multiclass and regularization

For $K > 2$ classes, **softmax (multinomial) regression** gives each class its own weight vector:

$$p(y = k \mid \mathbf{x}) = \frac{\exp(\mathbf{w}_k^\top \mathbf{x})}{\sum_{j=1}^{K} \exp(\mathbf{w}_j^\top \mathbf{x})}$$

This is also the output layer of nearly every neural-network classifier. scikit-learn's `LogisticRegression` fits the multinomial model for multiclass targets and is $\ell_2$-regularized by default. Set the strength with `alpha` and the penalty type with `l1_ratio` (0 for $\ell_2$, 1 for $\ell_1$, in between for elastic net). Before version 1.10 the strength was `C` $= 1/$`alpha`, so older code reads backwards: a small `C` meant strong regularization. `C` is deprecated and will be removed in 1.14.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score

clf = make_pipeline(StandardScaler(),
                    LogisticRegression(alpha=1.0, l1_ratio=0.0, max_iter=1000))
clf.fit(Xtr, ytr)

proba = clf.predict_proba(Xte)[:, 1]
print(classification_report(yte, clf.predict(Xte)))
print(f"ROC-AUC: {roc_auc_score(yte, proba):.3f}")
```

Logistic regression is fast, convex (so results are reproducible), usually well calibrated out of the box, and interpretable. It is the standard first model for binary classification and a strong baseline for high-dimensional sparse data such as bag-of-words text.

## Decision trees

A decision tree partitions the feature space into axis-aligned boxes by asking a sequence of threshold questions. Each internal node tests one feature against a threshold; each leaf predicts a constant (the mean target for regression, the class distribution for classification). The figure shows the depth-2 tree that the code below fits to the iris dataset.

<figure class="fig">
<svg viewBox="0 0 740 300" role="img" aria-label="Iris flowers plotted by petal length and width, cut into three regions by the two thresholds of a depth-2 tree, beside the tree">
<defs><marker id="ir" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10Z"/></marker></defs>
<rect class="box" x="62" y="30" width="176" height="46" rx="5"/>
<text x="150" y="49" class="th" text-anchor="middle">width &#8804; 0.80 cm?</text>
<text x="150" y="66" class="t2" text-anchor="middle">150 flowers</text>
<rect class="w1" x="8" y="130" width="124" height="46" rx="5"/>
<text x="70" y="149" class="th" text-anchor="middle">setosa</text>
<text x="70" y="166" class="t2" text-anchor="middle">50 of 50</text>
<rect class="box" x="148" y="130" width="176" height="46" rx="5"/>
<text x="236" y="149" class="th" text-anchor="middle">width &#8804; 1.75 cm?</text>
<text x="236" y="166" class="t2" text-anchor="middle">100 flowers</text>
<rect class="w2" x="65" y="230" width="150" height="46" rx="5"/>
<text x="140" y="249" class="th" text-anchor="middle">versicolor</text>
<text x="140" y="266" class="t2" text-anchor="middle">49 of 54</text>
<rect class="w3" x="234" y="230" width="140" height="46" rx="5"/>
<text x="304" y="249" class="th" text-anchor="middle">virginica</text>
<text x="304" y="266" class="t2" text-anchor="middle">45 of 46</text>
<path class="edge" d="M130 76L76 128" marker-end="url(#ir)"/>
<text x="93" y="106" class="t2" text-anchor="end">yes</text>
<path class="edge" d="M172 76L222 128" marker-end="url(#ir)"/>
<text x="207" y="106" class="t2" text-anchor="start">no</text>
<path class="edge" d="M214 176L148 228" marker-end="url(#ir)"/>
<text x="171" y="206" class="t2" text-anchor="end">yes</text>
<path class="edge" d="M258 176L298 228" marker-end="url(#ir)"/>
<text x="288" y="206" class="t2" text-anchor="start">no</text>
<rect class="w1" x="430" y="189.04" width="296" height="66.963"/>
<rect class="w2" x="430" y="109.52" width="296" height="79.519"/>
<rect class="w3" x="430" y="30" width="296" height="79.519"/>
<text x="424" y="193" class="t2" text-anchor="end">0.80</text>
<text x="424" y="113.5" class="t2" text-anchor="end">1.75</text>
<text x="492.8" y="273" class="t2" text-anchor="middle">2</text>
<text x="582.5" y="273" class="t2" text-anchor="middle">4</text>
<text x="672.2" y="273" class="t2" text-anchor="middle">6</text>
<path class="axis" d="M430 30V256H726"/>
<text x="578" y="292" class="t2" text-anchor="middle">petal length (cm)</text>
<text x="430" y="22" class="t2">petal width (cm)</text>
<circle class="f1" cx="447.9" cy="239.3" r="3.5"/>
<circle class="f1" cx="452.4" cy="247.6" r="3.5"/>
<circle class="f1" cx="456.9" cy="239.3" r="3.5"/>
<circle class="f1" cx="461.4" cy="239.3" r="3.5"/>
<circle class="f1" cx="461.4" cy="230.9" r="3.5"/>
<circle class="f1" cx="461.4" cy="222.5" r="3.5"/>
<circle class="f1" cx="465.9" cy="247.6" r="3.5"/>
<circle class="f1" cx="465.9" cy="239.3" r="3.5"/>
<circle class="f1" cx="465.9" cy="230.9" r="3.5"/>
<circle class="f1" cx="470.4" cy="247.6" r="3.5"/>
<circle class="f1" cx="470.4" cy="239.3" r="3.5"/>
<circle class="f1" cx="470.4" cy="230.9" r="3.5"/>
<circle class="f1" cx="470.4" cy="222.5" r="3.5"/>
<circle class="f1" cx="474.8" cy="239.3" r="3.5"/>
<circle class="f1" cx="474.8" cy="222.5" r="3.5"/>
<circle class="f1" cx="474.8" cy="205.8" r="3.5"/>
<circle class="f1" cx="479.3" cy="239.3" r="3.5"/>
<circle class="f1" cx="479.3" cy="230.9" r="3.5"/>
<circle class="f1" cx="479.3" cy="222.5" r="3.5"/>
<circle class="f1" cx="479.3" cy="214.1" r="3.5"/>
<circle class="f1" cx="488.3" cy="239.3" r="3.5"/>
<circle class="f1" cx="488.3" cy="222.5" r="3.5"/>
<rect class="f2" x="534.44" y="160.73" width="6.4" height="6.4"/>
<rect class="f2" x="547.89" y="169.1" width="6.4" height="6.4"/>
<rect class="f2" x="556.86" y="169.1" width="6.4" height="6.4"/>
<rect class="f2" x="561.35" y="143.99" width="6.4" height="6.4"/>
<rect class="f2" x="565.83" y="169.1" width="6.4" height="6.4"/>
<rect class="f2" x="570.32" y="160.73" width="6.4" height="6.4"/>
<rect class="f2" x="574.8" y="160.73" width="6.4" height="6.4"/>
<rect class="f2" x="574.8" y="152.36" width="6.4" height="6.4"/>
<rect class="f2" x="574.8" y="135.61" width="6.4" height="6.4"/>
<rect class="f2" x="579.28" y="169.1" width="6.4" height="6.4"/>
<rect class="f2" x="579.28" y="152.36" width="6.4" height="6.4"/>
<rect class="f2" x="579.28" y="143.99" width="6.4" height="6.4"/>
<rect class="f2" x="583.77" y="169.1" width="6.4" height="6.4"/>
<rect class="f2" x="583.77" y="143.99" width="6.4" height="6.4"/>
<rect class="f2" x="588.25" y="152.36" width="6.4" height="6.4"/>
<rect class="f2" x="588.25" y="143.99" width="6.4" height="6.4"/>
<rect class="f2" x="588.25" y="127.24" width="6.4" height="6.4"/>
<rect class="f2" x="592.74" y="143.99" width="6.4" height="6.4"/>
<rect class="f2" x="597.22" y="152.36" width="6.4" height="6.4"/>
<rect class="f2" x="597.22" y="143.99" width="6.4" height="6.4"/>
<rect class="f2" x="597.22" y="135.61" width="6.4" height="6.4"/>
<rect class="f2" x="601.71" y="143.99" width="6.4" height="6.4"/>
<rect class="f2" x="601.71" y="127.24" width="6.4" height="6.4"/>
<rect class="f2" x="601.71" y="118.87" width="6.4" height="6.4"/>
<rect class="f2" x="606.19" y="143.99" width="6.4" height="6.4"/>
<rect class="f2" x="606.19" y="135.61" width="6.4" height="6.4"/>
<rect class="f2" x="606.19" y="127.24" width="6.4" height="6.4"/>
<rect class="f2" x="610.68" y="152.36" width="6.4" height="6.4"/>
<rect class="f2" x="610.68" y="135.61" width="6.4" height="6.4"/>
<rect class="f2" x="610.68" y="127.24" width="6.4" height="6.4"/>
<rect class="f2" x="610.68" y="118.87" width="6.4" height="6.4"/>
<rect class="f2" x="615.16" y="135.61" width="6.4" height="6.4"/>
<rect class="f2" x="615.16" y="102.13" width="6.4" height="6.4"/>
<rect class="f2" x="619.65" y="127.24" width="6.4" height="6.4"/>
<rect class="f2" x="624.13" y="110.5" width="6.4" height="6.4"/>
<rect class="f2" x="628.62" y="118.87" width="6.4" height="6.4"/>
<path class="f3" d="M604.9 109.2l4.3 7.6h-8.6z"/>
<path class="f3" d="M618.4 100.8l4.3 7.6h-8.6z"/>
<path class="f3" d="M622.8 100.8l4.3 7.6h-8.6z"/>
<path class="f3" d="M622.8 84.1l4.3 7.6h-8.6z"/>
<path class="f3" d="M627.3 125.9l4.3 7.6h-8.6z"/>
<path class="f3" d="M627.3 92.5l4.3 7.6h-8.6z"/>
<path class="f3" d="M627.3 84.1l4.3 7.6h-8.6z"/>
<path class="f3" d="M631.8 125.9l4.3 7.6h-8.6z"/>
<path class="f3" d="M631.8 100.8l4.3 7.6h-8.6z"/>
<path class="f3" d="M631.8 92.5l4.3 7.6h-8.6z"/>
<path class="f3" d="M631.8 84.1l4.3 7.6h-8.6z"/>
<path class="f3" d="M631.8 59.0l4.3 7.6h-8.6z"/>
<path class="f3" d="M631.8 50.6l4.3 7.6h-8.6z"/>
<path class="f3" d="M636.3 84.1l4.3 7.6h-8.6z"/>
<path class="f3" d="M636.3 59.0l4.3 7.6h-8.6z"/>
<path class="f3" d="M640.8 92.5l4.3 7.6h-8.6z"/>
<path class="f3" d="M640.8 59.0l4.3 7.6h-8.6z"/>
<path class="f3" d="M645.3 75.7l4.3 7.6h-8.6z"/>
<path class="f3" d="M645.3 59.0l4.3 7.6h-8.6z"/>
<path class="f3" d="M649.8 100.8l4.3 7.6h-8.6z"/>
<path class="f3" d="M649.8 75.7l4.3 7.6h-8.6z"/>
<path class="f3" d="M654.2 134.3l4.3 7.6h-8.6z"/>
<path class="f3" d="M654.2 100.8l4.3 7.6h-8.6z"/>
<path class="f3" d="M654.2 75.7l4.3 7.6h-8.6z"/>
<path class="f3" d="M654.2 67.4l4.3 7.6h-8.6z"/>
<path class="f3" d="M654.2 50.6l4.3 7.6h-8.6z"/>
<path class="f3" d="M658.7 75.7l4.3 7.6h-8.6z"/>
<path class="f3" d="M658.7 59.0l4.3 7.6h-8.6z"/>
<path class="f3" d="M658.7 42.2l4.3 7.6h-8.6z"/>
<path class="f3" d="M663.2 117.6l4.3 7.6h-8.6z"/>
<path class="f3" d="M663.2 100.8l4.3 7.6h-8.6z"/>
<path class="f3" d="M663.2 67.4l4.3 7.6h-8.6z"/>
<path class="f3" d="M667.7 75.7l4.3 7.6h-8.6z"/>
<path class="f3" d="M667.7 59.0l4.3 7.6h-8.6z"/>
<path class="f3" d="M672.2 100.8l4.3 7.6h-8.6z"/>
<path class="f3" d="M672.2 42.2l4.3 7.6h-8.6z"/>
<path class="f3" d="M676.7 92.5l4.3 7.6h-8.6z"/>
<path class="f3" d="M676.7 59.0l4.3 7.6h-8.6z"/>
<path class="f3" d="M676.7 42.2l4.3 7.6h-8.6z"/>
<path class="f3" d="M685.6 100.8l4.3 7.6h-8.6z"/>
<path class="f3" d="M690.1 84.1l4.3 7.6h-8.6z"/>
<path class="f3" d="M699.1 75.7l4.3 7.6h-8.6z"/>
<path class="f3" d="M703.6 84.1l4.3 7.6h-8.6z"/>
<path class="f3" d="M703.6 67.4l4.3 7.6h-8.6z"/>
<path class="f3" d="M712.5 59.0l4.3 7.6h-8.6z"/>
<text x="718" y="246" class="th" text-anchor="end">setosa</text>
<text x="438" y="180.7" class="th">versicolor</text>
<text x="438" y="42.56" class="th">virginica</text>
</svg>
<figcaption>The same tree as rules and as regions. Every question cuts the space with a line parallel to an axis. Six flowers fall on the wrong side; a deeper tree would carve boxes around them.</figcaption>
</figure>

Trees handle mixed feature types and nonlinear interactions, need no feature scaling, are invariant to monotone transformations of a feature, and can be read as rules.

### Choosing splits

Trees are grown greedily: at each node the algorithm tries every feature and candidate threshold and keeps the split that most reduces **impurity**. For class proportions $p_k$ in a node, the two standard impurity measures are:

$$\text{Gini} = 1 - \sum_{k=1}^{K} p_k^2, \qquad \text{Entropy} = -\sum_{k=1}^{K} p_k \log_2 p_k$$

A split sending $n_L$ of a node's $n$ samples left and $n_R$ right is scored by the impurity decrease (called **information gain** when $I$ is entropy):

$$\Delta = I(\text{parent}) - \frac{n_L}{n}I(\text{left}) - \frac{n_R}{n}I(\text{right})$$

At the second question of the iris tree, for instance, the node holds 50 versicolor and 50 virginica flowers, so its Gini impurity is 0.5. The cut at 1.75 cm leaves 54 flowers with impurity 0.168 and 46 with impurity 0.043, a weighted average of 0.110. The split is worth 0.390, more than any other cut on petal width achieves.

For regression the impurity is the variance of the targets in the node. Growth stops when a limit is hit (maximum depth, minimum samples per leaf) or no split helps. This greedy procedure is the CART algorithm; finding the globally optimal tree is NP-hard.

### Controlling overfitting

A fully grown tree memorizes the training set: near-zero bias, very high variance. Two remedies:

- **Pre-pruning** caps growth with `max_depth`, `min_samples_leaf`, or `min_samples_split`.
- **Cost-complexity pruning** grows a full tree and then removes branches whose impurity reduction does not justify their size, controlled by `ccp_alpha` (the candidate values come from `cost_complexity_pruning_path`).

scikit-learn trees accept missing values (`NaN`) and learn which branch they should follow. Since 1.10, trees and forests also split on categorical columns natively with `categorical_features="from_dtype"`.

```python
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier, export_text

iris = load_iris()
tree = DecisionTreeClassifier(max_depth=2, random_state=0).fit(iris.data, iris.target)
print(export_text(tree, feature_names=iris.feature_names, show_weights=True))
```

The weakness of a single tree is instability: a small change in the data can produce a very different tree. Random forests and gradient boosting both fix this by combining many trees.

## Ensembles: bagging, boosting, and stacking {#ensemble-methods-the-big-idea}

An **ensemble** combines many base models into one predictor. Expected error splits into [squared bias, variance, and noise](ml-foundations.html#biasvariance-decomposition). The two dominant ensemble strategies attack different terms.

<figure class="fig">
<svg viewBox="0 0 740 300" role="img" aria-label="Bagging trains trees side by side on resampled data and averages them. Boosting trains trees in sequence, each on the errors left by the sum so far">
<defs><marker id="en" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10Z"/></marker></defs>
<text x="10" y="18" class="th">Bagging: independent deep trees, averaged</text>
<rect class="box" x="10" y="80" width="110" height="44" rx="5"/>
<text x="65" y="107" text-anchor="middle">Training data</text>
<rect class="box" x="180" y="28" width="140" height="44" rx="5"/>
<text x="250" y="47" text-anchor="middle">Resample 1</text>
<text x="250" y="63" class="t2" text-anchor="middle">rows with repeats</text>
<rect class="w1" x="380" y="28" width="140" height="44" rx="5"/>
<text x="450" y="47" text-anchor="middle">Deep tree 1</text>
<text x="450" y="63" class="t2" text-anchor="middle">low bias, unstable</text>
<path class="edge" d="M120 102L178 50" marker-end="url(#en)"/>
<path class="edge" d="M320 50H378" marker-end="url(#en)"/>
<path class="edge" d="M520 50L598 102" marker-end="url(#en)"/>
<rect class="box" x="180" y="80" width="140" height="44" rx="5"/>
<text x="250" y="99" text-anchor="middle">Resample 2</text>
<text x="250" y="115" class="t2" text-anchor="middle">rows with repeats</text>
<rect class="w1" x="380" y="80" width="140" height="44" rx="5"/>
<text x="450" y="99" text-anchor="middle">Deep tree 2</text>
<text x="450" y="115" class="t2" text-anchor="middle">low bias, unstable</text>
<path class="edge" d="M120 102L178 102" marker-end="url(#en)"/>
<path class="edge" d="M320 102H378" marker-end="url(#en)"/>
<path class="edge" d="M520 102L598 102" marker-end="url(#en)"/>
<rect class="box" x="180" y="132" width="140" height="44" rx="5"/>
<text x="250" y="151" text-anchor="middle">Resample B</text>
<text x="250" y="167" class="t2" text-anchor="middle">rows with repeats</text>
<rect class="w1" x="380" y="132" width="140" height="44" rx="5"/>
<text x="450" y="151" text-anchor="middle">Deep tree B</text>
<text x="450" y="167" class="t2" text-anchor="middle">low bias, unstable</text>
<path class="edge" d="M120 102L178 154" marker-end="url(#en)"/>
<path class="edge" d="M320 154H378" marker-end="url(#en)"/>
<path class="edge" d="M520 154L598 102" marker-end="url(#en)"/>
<rect class="hot" x="600" y="80" width="130" height="44" rx="5"/>
<text x="665" y="99" text-anchor="middle">Average</text>
<text x="665" y="115" class="t2" text-anchor="middle">variance falls</text>
<text x="10" y="212" class="th">Boosting: shallow trees in sequence, added</text>
<rect class="box" x="10" y="232" width="110" height="44" rx="5"/>
<text x="65" y="259" text-anchor="middle">Constant</text>
<rect class="w2" x="170" y="232" width="126" height="44" rx="5"/>
<text x="233" y="251" text-anchor="middle">+ tree 1</text>
<text x="233" y="267" class="t2" text-anchor="middle">fits the errors</text>
<path class="edge" d="M120 254H168" marker-end="url(#en)"/>
<rect class="w2" x="326" y="232" width="126" height="44" rx="5"/>
<text x="389" y="251" text-anchor="middle">+ tree 2</text>
<text x="389" y="267" class="t2" text-anchor="middle">fits what is left</text>
<path class="edge" d="M296 254H324" marker-end="url(#en)"/>
<rect class="w2" x="482" y="232" width="126" height="44" rx="5"/>
<text x="545" y="251" text-anchor="middle">+ tree 3</text>
<text x="545" y="267" class="t2" text-anchor="middle">and so on</text>
<path class="edge" d="M452 254H480" marker-end="url(#en)"/>
<rect class="hot" x="638" y="232" width="92" height="44" rx="5"/>
<text x="684" y="251" text-anchor="middle">Sum</text>
<text x="684" y="267" class="t2" text-anchor="middle">bias falls</text>
<path class="edge" d="M608 254H636" marker-end="url(#en)"/>
</svg>
<figcaption>Bagging keeps each tree strong and cancels their disagreements. Boosting keeps each tree weak and lets every new one repair what the sum so far gets wrong, so its trees cannot be trained in parallel.</figcaption>
</figure>

| | Bagging | Boosting | Stacking |
|---|---------|----------|----------|
| Base learners | Deep, low-bias trees | Shallow, high-bias trees | Diverse model types |
| Training | Independent, parallel | Sequential; each corrects the last | Base models, then a meta-model on their out-of-fold predictions |
| Mainly reduces | Variance | Bias | Both, by exploiting uncorrelated errors |
| Canonical example | Random forest | XGBoost, LightGBM, CatBoost | `StackingClassifier` |
| Overfits as members are added? | No | Yes, without early stopping | Only if the meta-model sees in-sample predictions |

## Random forests

A random forest (Breiman, 2001) is bagging applied to decision trees with one addition. It grows $B$ deep trees, each on a bootstrap sample of the rows, and at every split each tree considers only a **random subset of features** (scikit-learn defaults to $\sqrt{d}$ for classification and all $d$ for regression; $d/3$ is the classic regression recommendation). The forest averages the trees (regression) or their class probabilities (classification):

$$\hat{f}_{\text{RF}}(\mathbf{x}) = \frac{1}{B}\sum_{b=1}^{B} T_b(\mathbf{x})$$

### Why decorrelation matters

If each tree has variance $\sigma^2$ and trees have pairwise correlation $\rho$, the variance of their average is:

$$\operatorname{Var}\Bigl[\frac{1}{B}\sum_{b=1}^{B} T_b\Bigr] = \rho\,\sigma^2 + \frac{1 - \rho}{B}\,\sigma^2$$

More trees drive the second term to zero, but the first term $\rho\sigma^2$ is a floor. Random feature subsampling lowers $\rho$, which is why a random forest beats plain bagged trees. With $\sigma^2 = 1$ and 100 trees, a correlation of 0.3 gives a variance of 0.307, and lowering the correlation to 0.1 gives 0.109. Going from 100 trees to infinitely many would have saved only 0.007 in the first case. It also explains why adding trees does not cause overfitting: it only removes the second term.

### Out-of-bag error and feature importance

The chance that a given row is left out of a bootstrap sample is $(1 - 1/n)^n \to e^{-1} \approx 0.368$, so each tree never sees about 37% of the rows. Those **out-of-bag (OOB)** rows give a free estimate of generalization error without a separate validation set.

Forests report **impurity-based importance** (mean decrease in impurity), but it is computed on training data and inflated for high-cardinality and continuous features. **Permutation importance** on held-out data, which measures how much the score drops when one feature's values are shuffled, is more trustworthy. Neither is causal, and both split credit arbitrarily between correlated features. For per-prediction explanations, SHAP's `TreeExplainer` computes exact Shapley values for tree ensembles efficiently.

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

rf = RandomForestClassifier(
    n_estimators=300,
    max_features="sqrt",   # the decorrelation knob
    oob_score=True,        # free generalization estimate
    n_jobs=-1,
    random_state=0,
).fit(Xtr, ytr)
print(f"OOB accuracy:  {rf.oob_score_:.3f}")
print(f"Test accuracy: {rf.score(Xte, yte):.3f}")

perm = permutation_importance(rf, Xte, yte, n_repeats=10, random_state=0, n_jobs=-1)
for i in perm.importances_mean.argsort()[::-1][:5]:
    print(f"feature {i}: {perm.importances_mean[i]:.3f} +/- {perm.importances_std[i]:.3f}")
```

Random forests are robust to outliers and irrelevant features, parallelize trivially, and work well with default settings, which makes them a good first nonlinear model. The main knobs are `n_estimators` (more is better, with diminishing returns), `max_features`, and `min_samples_leaf`. **Extremely randomized trees** (`ExtraTreesClassifier`) also randomize the split thresholds, trading a little bias for lower variance and faster training.

## Gradient boosting

Gradient boosting (Friedman, 2001) builds an additive model one tree at a time, each tree fitted to the **negative gradient** of the loss with respect to the current predictions. It is gradient descent in function space. Starting from a constant $F_0$ (for example, the mean target or the log-odds of the base rate), stage $m$ computes:

$$r_{im} = -\left.\frac{\partial L\bigl(y_i, F(\mathbf{x}_i)\bigr)}{\partial F(\mathbf{x}_i)}\right|_{F = F_{m-1}}, \qquad F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \nu\, h_m(\mathbf{x})$$

where $h_m$ is a shallow regression tree fitted to the **pseudo-residuals** $r_{im}$ and $\nu \in (0, 1]$ is the **learning rate** (shrinkage). For squared-error loss the pseudo-residuals are the ordinary residuals $y_i - F_{m-1}(\mathbf{x}_i)$, hence the description "each tree fits the leftover error." For log-loss they are $y_i - \hat{p}_i$.

<figure class="fig">
<svg viewBox="0 0 740 240" role="img" aria-label="Gradient boosting fit to sixty points after 5, 60 and 2000 trees">
<path class="axis" d="M14 34V200H238"/>
<circle class="head" cx="22.65" cy="137.1" r="3"/>
<circle class="head" cx="26.35" cy="139.5" r="3"/>
<circle class="head" cx="34.59" cy="127.5" r="3"/>
<circle class="head" cx="36.56" cy="124.3" r="3"/>
<circle class="head" cx="37.42" cy="115.9" r="3"/>
<circle class="head" cx="38.01" cy="131.7" r="3"/>
<circle class="head" cx="47.61" cy="126.3" r="3"/>
<circle class="head" cx="55.94" cy="129.6" r="3"/>
<circle class="head" cx="56.09" cy="94.52" r="3"/>
<circle class="head" cx="57.94" cy="104.6" r="3"/>
<circle class="head" cx="59.23" cy="90.33" r="3"/>
<circle class="head" cx="62.43" cy="104.2" r="3"/>
<circle class="head" cx="72.6" cy="112.1" r="3"/>
<circle class="head" cx="75.59" cy="101.4" r="3"/>
<circle class="head" cx="80.86" cy="109.5" r="3"/>
<circle class="head" cx="85.26" cy="123.9" r="3"/>
<circle class="head" cx="89.94" cy="124.1" r="3"/>
<circle class="head" cx="91.5" cy="99.89" r="3"/>
<circle class="head" cx="100.3" cy="122.1" r="3"/>
<circle class="head" cx="101.7" cy="123" r="3"/>
<circle class="head" cx="105.1" cy="133.1" r="3"/>
<circle class="head" cx="105.2" cy="137.2" r="3"/>
<circle class="head" cx="108.7" cy="125.6" r="3"/>
<circle class="head" cx="110.9" cy="137.4" r="3"/>
<circle class="head" cx="112.2" cy="144.9" r="3"/>
<circle class="head" cx="116.2" cy="142.8" r="3"/>
<circle class="head" cx="119.5" cy="153.1" r="3"/>
<circle class="head" cx="125.6" cy="147.2" r="3"/>
<circle class="head" cx="128.5" cy="140" r="3"/>
<circle class="head" cx="129.7" cy="159.7" r="3"/>
<circle class="head" cx="131.1" cy="138.5" r="3"/>
<circle class="head" cx="139.9" cy="161.5" r="3"/>
<circle class="head" cx="146.6" cy="153.3" r="3"/>
<circle class="head" cx="146.9" cy="162.8" r="3"/>
<circle class="head" cx="148.4" cy="156.6" r="3"/>
<circle class="head" cx="151.5" cy="152.9" r="3"/>
<circle class="head" cx="155.8" cy="155.4" r="3"/>
<circle class="head" cx="158.4" cy="156.3" r="3"/>
<circle class="head" cx="161.3" cy="153.7" r="3"/>
<circle class="head" cx="163.9" cy="152.7" r="3"/>
<circle class="head" cx="166.3" cy="157.5" r="3"/>
<circle class="head" cx="167" cy="144.1" r="3"/>
<circle class="head" cx="169.1" cy="135.3" r="3"/>
<circle class="head" cx="169.4" cy="130.1" r="3"/>
<circle class="head" cx="171.2" cy="130.4" r="3"/>
<circle class="head" cx="177.2" cy="105" r="3"/>
<circle class="head" cx="185.6" cy="113" r="3"/>
<circle class="head" cx="187.7" cy="117" r="3"/>
<circle class="head" cx="196.4" cy="80.28" r="3"/>
<circle class="head" cx="199.8" cy="102.9" r="3"/>
<circle class="head" cx="201.1" cy="81.3" r="3"/>
<circle class="head" cx="204.2" cy="94.84" r="3"/>
<circle class="head" cx="207.1" cy="77.72" r="3"/>
<circle class="head" cx="212.1" cy="92.78" r="3"/>
<circle class="head" cx="213.6" cy="63.01" r="3"/>
<circle class="head" cx="213.9" cy="72.9" r="3"/>
<circle class="head" cx="215.1" cy="79.06" r="3"/>
<circle class="head" cx="221" cy="46.27" r="3"/>
<circle class="head" cx="230.7" cy="46.13" r="3"/>
<circle class="head" cx="232.1" cy="52.12" r="3"/>
<path class="s2 dash" d="M14.0 157.5L14.4 156.9L14.7 156.3L15.1 155.7L15.5 155.1L15.9 154.4L16.2 153.8L16.6 153.2L17.0 152.6L17.4 152.0L17.7 151.4L18.1 150.8L18.5 150.1L18.9 149.5L19.2 148.9L19.6 148.3L20.0 147.7L20.3 147.1L20.7 146.5L21.1 145.9L21.5 145.3L21.8 144.7L22.2 144.1L22.6 143.5L23.0 142.9L23.3 142.3L23.7 141.7L24.1 141.1L24.5 140.5L24.8 140.0L25.2 139.4L25.6 138.8L25.9 138.2L26.3 137.7L26.7 137.1L27.1 136.5L27.4 136.0L27.8 135.4L28.2 134.8L28.6 134.3L28.9 133.7L29.3 133.2L29.7 132.6L30.1 132.1L30.4 131.5L30.8 131.0L31.2 130.5L31.5 129.9L31.9 129.4L32.3 128.9L32.7 128.4L33.0 127.9L33.4 127.4L33.8 126.9L34.2 126.4L34.5 125.9L34.9 125.4L35.3 124.9L35.7 124.4L36.0 123.9L36.4 123.4L36.8 123.0L37.1 122.5L37.5 122.0L37.9 121.6L38.3 121.1L38.6 120.7L39.0 120.2L39.4 119.8L39.8 119.4L40.1 118.9L40.5 118.5L40.9 118.1L41.3 117.7L41.6 117.3L42.0 116.9L42.4 116.5L42.7 116.1L43.1 115.7L43.5 115.3L43.9 115.0L44.2 114.6L44.6 114.2L45.0 113.9L45.4 113.5L45.7 113.2L46.1 112.9L46.5 112.5L46.9 112.2L47.2 111.9L47.6 111.6L48.0 111.3L48.3 111.0L48.7 110.7L49.1 110.4L49.5 110.1L49.8 109.8L50.2 109.5L50.6 109.3L51.0 109.0L51.3 108.8L51.7 108.5L52.1 108.3L52.5 108.0L52.8 107.8L53.2 107.6L53.6 107.4L53.9 107.2L54.3 107.0L54.7 106.8L55.1 106.6L55.4 106.4L55.8 106.2L56.2 106.0L56.6 105.9L56.9 105.7L57.3 105.6L57.7 105.4L58.1 105.3L58.4 105.2L58.8 105.0L59.2 104.9L59.5 104.8L59.9 104.7L60.3 104.6L60.7 104.5L61.0 104.4L61.4 104.3L61.8 104.3L62.2 104.2L62.5 104.1L62.9 104.1L63.3 104.0L63.7 104.0L64.0 104.0L64.4 103.9L64.8 103.9L65.1 103.9L65.5 103.9L65.9 103.9L66.3 103.9L66.6 103.9L67.0 103.9L67.4 104.0L67.8 104.0L68.1 104.0L68.5 104.1L68.9 104.1L69.3 104.2L69.6 104.2L70.0 104.3L70.4 104.4L70.7 104.5L71.1 104.5L71.5 104.6L71.9 104.7L72.2 104.8L72.6 104.9L73.0 105.1L73.4 105.2L73.7 105.3L74.1 105.4L74.5 105.6L74.9 105.7L75.2 105.9L75.6 106.0L76.0 106.2L76.3 106.3L76.7 106.5L77.1 106.7L77.5 106.9L77.8 107.0L78.2 107.2L78.6 107.4L79.0 107.6L79.3 107.8L79.7 108.1L80.1 108.3L80.5 108.5L80.8 108.7L81.2 109.0L81.6 109.2L81.9 109.4L82.3 109.7L82.7 109.9L83.1 110.2L83.4 110.4L83.8 110.7L84.2 111.0L84.6 111.2L84.9 111.5L85.3 111.8L85.7 112.1L86.1 112.4L86.4 112.6L86.8 112.9L87.2 113.2L87.5 113.5L87.9 113.8L88.3 114.2L88.7 114.5L89.0 114.8L89.4 115.1L89.8 115.4L90.2 115.8L90.5 116.1L90.9 116.4L91.3 116.7L91.7 117.1L92.0 117.4L92.4 117.8L92.8 118.1L93.1 118.5L93.5 118.8L93.9 119.2L94.3 119.5L94.6 119.9L95.0 120.2L95.4 120.6L95.8 121.0L96.1 121.3L96.5 121.7L96.9 122.1L97.3 122.4L97.6 122.8L98.0 123.2L98.4 123.6L98.7 123.9L99.1 124.3L99.5 124.7L99.9 125.1L100.2 125.4L100.6 125.8L101.0 126.2L101.4 126.6L101.7 127.0L102.1 127.4L102.5 127.7L102.9 128.1L103.2 128.5L103.6 128.9L104.0 129.3L104.3 129.7L104.7 130.1L105.1 130.4L105.5 130.8L105.8 131.2L106.2 131.6L106.6 132.0L107.0 132.4L107.3 132.8L107.7 133.1L108.1 133.5L108.5 133.9L108.8 134.3L109.2 134.7L109.6 135.0L109.9 135.4L110.3 135.8L110.7 136.2L111.1 136.5L111.4 136.9L111.8 137.3L112.2 137.6L112.6 138.0L112.9 138.4L113.3 138.7L113.7 139.1L114.1 139.5L114.4 139.8L114.8 140.2L115.2 140.5L115.5 140.9L115.9 141.2L116.3 141.6L116.7 141.9L117.0 142.2L117.4 142.6L117.8 142.9L118.2 143.2L118.5 143.6L118.9 143.9L119.3 144.2L119.7 144.5L120.0 144.8L120.4 145.1L120.8 145.5L121.1 145.8L121.5 146.1L121.9 146.4L122.3 146.6L122.6 146.9L123.0 147.2L123.4 147.5L123.8 147.8L124.1 148.0L124.5 148.3L124.9 148.6L125.3 148.8L125.6 149.1L126.0 149.3L126.4 149.6L126.7 149.8L127.1 150.1L127.5 150.3L127.9 150.5L128.2 150.7L128.6 151.0L129.0 151.2L129.4 151.4L129.7 151.6L130.1 151.8L130.5 152.0L130.9 152.2L131.2 152.4L131.6 152.5L132.0 152.7L132.3 152.9L132.7 153.0L133.1 153.2L133.5 153.3L133.8 153.5L134.2 153.6L134.6 153.8L135.0 153.9L135.3 154.0L135.7 154.1L136.1 154.2L136.5 154.3L136.8 154.4L137.2 154.5L137.6 154.6L137.9 154.7L138.3 154.8L138.7 154.8L139.1 154.9L139.4 155.0L139.8 155.0L140.2 155.1L140.6 155.1L140.9 155.1L141.3 155.2L141.7 155.2L142.1 155.2L142.4 155.2L142.8 155.2L143.2 155.2L143.5 155.2L143.9 155.2L144.3 155.1L144.7 155.1L145.0 155.1L145.4 155.0L145.8 155.0L146.2 154.9L146.5 154.8L146.9 154.8L147.3 154.7L147.7 154.6L148.0 154.5L148.4 154.4L148.8 154.3L149.1 154.2L149.5 154.1L149.9 154.0L150.3 153.8L150.6 153.7L151.0 153.6L151.4 153.4L151.8 153.3L152.1 153.1L152.5 152.9L152.9 152.8L153.3 152.6L153.6 152.4L154.0 152.2L154.4 152.0L154.7 151.8L155.1 151.6L155.5 151.4L155.9 151.1L156.2 150.9L156.6 150.7L157.0 150.4L157.4 150.2L157.7 149.9L158.1 149.6L158.5 149.4L158.9 149.1L159.2 148.8L159.6 148.5L160.0 148.2L160.3 147.9L160.7 147.6L161.1 147.3L161.5 147.0L161.8 146.7L162.2 146.3L162.6 146.0L163.0 145.7L163.3 145.3L163.7 145.0L164.1 144.6L164.5 144.2L164.8 143.9L165.2 143.5L165.6 143.1L165.9 142.7L166.3 142.3L166.7 141.9L167.1 141.5L167.4 141.1L167.8 140.7L168.2 140.3L168.6 139.9L168.9 139.4L169.3 139.0L169.7 138.6L170.1 138.1L170.4 137.7L170.8 137.2L171.2 136.7L171.5 136.3L171.9 135.8L172.3 135.3L172.7 134.9L173.0 134.4L173.4 133.9L173.8 133.4L174.2 132.9L174.5 132.4L174.9 131.9L175.3 131.4L175.7 130.9L176.0 130.4L176.4 129.8L176.8 129.3L177.1 128.8L177.5 128.3L177.9 127.7L178.3 127.2L178.6 126.6L179.0 126.1L179.4 125.6L179.8 125.0L180.1 124.4L180.5 123.9L180.9 123.3L181.3 122.8L181.6 122.2L182.0 121.6L182.4 121.1L182.7 120.5L183.1 119.9L183.5 119.3L183.9 118.7L184.2 118.1L184.6 117.6L185.0 117.0L185.4 116.4L185.7 115.8L186.1 115.2L186.5 114.6L186.9 114.0L187.2 113.4L187.6 112.8L188.0 112.2L188.3 111.6L188.7 111.0L189.1 110.4L189.5 109.8L189.8 109.1L190.2 108.5L190.6 107.9L191.0 107.3L191.3 106.7L191.7 106.1L192.1 105.5L192.5 104.8L192.8 104.2L193.2 103.6L193.6 103.0L193.9 102.4L194.3 101.8L194.7 101.1L195.1 100.5L195.4 99.9L195.8 99.3L196.2 98.7L196.6 98.1L196.9 97.4L197.3 96.8L197.7 96.2L198.1 95.6L198.4 95.0L198.8 94.4L199.2 93.8L199.5 93.1L199.9 92.5L200.3 91.9L200.7 91.3L201.0 90.7L201.4 90.1L201.8 89.5L202.2 88.9L202.5 88.3L202.9 87.7L203.3 87.1L203.7 86.5L204.0 85.9L204.4 85.3L204.8 84.8L205.1 84.2L205.5 83.6L205.9 83.0L206.3 82.4L206.6 81.9L207.0 81.3L207.4 80.7L207.8 80.2L208.1 79.6L208.5 79.0L208.9 78.5L209.3 77.9L209.6 77.4L210.0 76.8L210.4 76.3L210.7 75.7L211.1 75.2L211.5 74.7L211.9 74.1L212.2 73.6L212.6 73.1L213.0 72.6L213.4 72.1L213.7 71.5L214.1 71.0L214.5 70.5L214.9 70.0L215.2 69.5L215.6 69.1L216.0 68.6L216.3 68.1L216.7 67.6L217.1 67.1L217.5 66.7L217.8 66.2L218.2 65.8L218.6 65.3L219.0 64.9L219.3 64.4L219.7 64.0L220.1 63.5L220.5 63.1L220.8 62.7L221.2 62.3L221.6 61.9L221.9 61.5L222.3 61.0L222.7 60.7L223.1 60.3L223.4 59.9L223.8 59.5L224.2 59.1L224.6 58.8L224.9 58.4L225.3 58.0L225.7 57.7L226.1 57.3L226.4 57.0L226.8 56.7L227.2 56.3L227.5 56.0L227.9 55.7L228.3 55.4L228.7 55.1L229.0 54.8L229.4 54.5L229.8 54.2L230.2 53.9L230.5 53.6L230.9 53.4L231.3 53.1L231.7 52.9L232.0 52.6L232.4 52.4L232.8 52.1L233.1 51.9L233.5 51.7L233.9 51.5L234.3 51.3L234.6 51.0L235.0 50.8L235.4 50.7L235.8 50.5L236.1 50.3L236.5 50.1L236.9 50.0L237.3 49.8L237.6 49.6L238.0 49.5"/>
<path class="s1" d="M14.0 119.5H103.6V124.4H109.9V128.8H111.8V130.8H174.5V122.6H192.1V106.7H213.0V101.4H218.2V92.3H238"/>
<text x="126" y="20" class="th" text-anchor="middle">5 trees</text>
<text x="126" y="222" class="t2" text-anchor="middle">training error 0.277, new data 0.309</text>
<path class="axis" d="M258 34V200H482"/>
<circle class="head" cx="266.6" cy="137.1" r="3"/>
<circle class="head" cx="270.4" cy="139.5" r="3"/>
<circle class="head" cx="278.6" cy="127.5" r="3"/>
<circle class="head" cx="280.6" cy="124.3" r="3"/>
<circle class="head" cx="281.4" cy="115.9" r="3"/>
<circle class="head" cx="282" cy="131.7" r="3"/>
<circle class="head" cx="291.6" cy="126.3" r="3"/>
<circle class="head" cx="299.9" cy="129.6" r="3"/>
<circle class="head" cx="300.1" cy="94.52" r="3"/>
<circle class="head" cx="301.9" cy="104.6" r="3"/>
<circle class="head" cx="303.2" cy="90.33" r="3"/>
<circle class="head" cx="306.4" cy="104.2" r="3"/>
<circle class="head" cx="316.6" cy="112.1" r="3"/>
<circle class="head" cx="319.6" cy="101.4" r="3"/>
<circle class="head" cx="324.9" cy="109.5" r="3"/>
<circle class="head" cx="329.3" cy="123.9" r="3"/>
<circle class="head" cx="333.9" cy="124.1" r="3"/>
<circle class="head" cx="335.5" cy="99.89" r="3"/>
<circle class="head" cx="344.3" cy="122.1" r="3"/>
<circle class="head" cx="345.7" cy="123" r="3"/>
<circle class="head" cx="349.1" cy="133.1" r="3"/>
<circle class="head" cx="349.2" cy="137.2" r="3"/>
<circle class="head" cx="352.7" cy="125.6" r="3"/>
<circle class="head" cx="354.9" cy="137.4" r="3"/>
<circle class="head" cx="356.2" cy="144.9" r="3"/>
<circle class="head" cx="360.2" cy="142.8" r="3"/>
<circle class="head" cx="363.5" cy="153.1" r="3"/>
<circle class="head" cx="369.6" cy="147.2" r="3"/>
<circle class="head" cx="372.5" cy="140" r="3"/>
<circle class="head" cx="373.7" cy="159.7" r="3"/>
<circle class="head" cx="375.1" cy="138.5" r="3"/>
<circle class="head" cx="383.9" cy="161.5" r="3"/>
<circle class="head" cx="390.6" cy="153.3" r="3"/>
<circle class="head" cx="390.9" cy="162.8" r="3"/>
<circle class="head" cx="392.4" cy="156.6" r="3"/>
<circle class="head" cx="395.5" cy="152.9" r="3"/>
<circle class="head" cx="399.8" cy="155.4" r="3"/>
<circle class="head" cx="402.4" cy="156.3" r="3"/>
<circle class="head" cx="405.3" cy="153.7" r="3"/>
<circle class="head" cx="407.9" cy="152.7" r="3"/>
<circle class="head" cx="410.3" cy="157.5" r="3"/>
<circle class="head" cx="411" cy="144.1" r="3"/>
<circle class="head" cx="413.1" cy="135.3" r="3"/>
<circle class="head" cx="413.4" cy="130.1" r="3"/>
<circle class="head" cx="415.2" cy="130.4" r="3"/>
<circle class="head" cx="421.2" cy="105" r="3"/>
<circle class="head" cx="429.6" cy="113" r="3"/>
<circle class="head" cx="431.7" cy="117" r="3"/>
<circle class="head" cx="440.4" cy="80.28" r="3"/>
<circle class="head" cx="443.8" cy="102.9" r="3"/>
<circle class="head" cx="445.1" cy="81.3" r="3"/>
<circle class="head" cx="448.2" cy="94.84" r="3"/>
<circle class="head" cx="451.1" cy="77.72" r="3"/>
<circle class="head" cx="456.1" cy="92.78" r="3"/>
<circle class="head" cx="457.6" cy="63.01" r="3"/>
<circle class="head" cx="457.9" cy="72.9" r="3"/>
<circle class="head" cx="459.1" cy="79.06" r="3"/>
<circle class="head" cx="465" cy="46.27" r="3"/>
<circle class="head" cx="474.7" cy="46.13" r="3"/>
<circle class="head" cx="476.1" cy="52.12" r="3"/>
<path class="s2 dash" d="M258.0 157.5L258.4 156.9L258.7 156.3L259.1 155.7L259.5 155.1L259.9 154.4L260.2 153.8L260.6 153.2L261.0 152.6L261.4 152.0L261.7 151.4L262.1 150.8L262.5 150.1L262.9 149.5L263.2 148.9L263.6 148.3L264.0 147.7L264.3 147.1L264.7 146.5L265.1 145.9L265.5 145.3L265.8 144.7L266.2 144.1L266.6 143.5L267.0 142.9L267.3 142.3L267.7 141.7L268.1 141.1L268.5 140.5L268.8 140.0L269.2 139.4L269.6 138.8L269.9 138.2L270.3 137.7L270.7 137.1L271.1 136.5L271.4 136.0L271.8 135.4L272.2 134.8L272.6 134.3L272.9 133.7L273.3 133.2L273.7 132.6L274.1 132.1L274.4 131.5L274.8 131.0L275.2 130.5L275.5 129.9L275.9 129.4L276.3 128.9L276.7 128.4L277.0 127.9L277.4 127.4L277.8 126.9L278.2 126.4L278.5 125.9L278.9 125.4L279.3 124.9L279.7 124.4L280.0 123.9L280.4 123.4L280.8 123.0L281.1 122.5L281.5 122.0L281.9 121.6L282.3 121.1L282.6 120.7L283.0 120.2L283.4 119.8L283.8 119.4L284.1 118.9L284.5 118.5L284.9 118.1L285.3 117.7L285.6 117.3L286.0 116.9L286.4 116.5L286.7 116.1L287.1 115.7L287.5 115.3L287.9 115.0L288.2 114.6L288.6 114.2L289.0 113.9L289.4 113.5L289.7 113.2L290.1 112.9L290.5 112.5L290.9 112.2L291.2 111.9L291.6 111.6L292.0 111.3L292.3 111.0L292.7 110.7L293.1 110.4L293.5 110.1L293.8 109.8L294.2 109.5L294.6 109.3L295.0 109.0L295.3 108.8L295.7 108.5L296.1 108.3L296.5 108.0L296.8 107.8L297.2 107.6L297.6 107.4L297.9 107.2L298.3 107.0L298.7 106.8L299.1 106.6L299.4 106.4L299.8 106.2L300.2 106.0L300.6 105.9L300.9 105.7L301.3 105.6L301.7 105.4L302.1 105.3L302.4 105.2L302.8 105.0L303.2 104.9L303.5 104.8L303.9 104.7L304.3 104.6L304.7 104.5L305.0 104.4L305.4 104.3L305.8 104.3L306.2 104.2L306.5 104.1L306.9 104.1L307.3 104.0L307.7 104.0L308.0 104.0L308.4 103.9L308.8 103.9L309.1 103.9L309.5 103.9L309.9 103.9L310.3 103.9L310.6 103.9L311.0 103.9L311.4 104.0L311.8 104.0L312.1 104.0L312.5 104.1L312.9 104.1L313.3 104.2L313.6 104.2L314.0 104.3L314.4 104.4L314.7 104.5L315.1 104.5L315.5 104.6L315.9 104.7L316.2 104.8L316.6 104.9L317.0 105.1L317.4 105.2L317.7 105.3L318.1 105.4L318.5 105.6L318.9 105.7L319.2 105.9L319.6 106.0L320.0 106.2L320.3 106.3L320.7 106.5L321.1 106.7L321.5 106.9L321.8 107.0L322.2 107.2L322.6 107.4L323.0 107.6L323.3 107.8L323.7 108.1L324.1 108.3L324.5 108.5L324.8 108.7L325.2 109.0L325.6 109.2L325.9 109.4L326.3 109.7L326.7 109.9L327.1 110.2L327.4 110.4L327.8 110.7L328.2 111.0L328.6 111.2L328.9 111.5L329.3 111.8L329.7 112.1L330.1 112.4L330.4 112.6L330.8 112.9L331.2 113.2L331.5 113.5L331.9 113.8L332.3 114.2L332.7 114.5L333.0 114.8L333.4 115.1L333.8 115.4L334.2 115.8L334.5 116.1L334.9 116.4L335.3 116.7L335.7 117.1L336.0 117.4L336.4 117.8L336.8 118.1L337.1 118.5L337.5 118.8L337.9 119.2L338.3 119.5L338.6 119.9L339.0 120.2L339.4 120.6L339.8 121.0L340.1 121.3L340.5 121.7L340.9 122.1L341.3 122.4L341.6 122.8L342.0 123.2L342.4 123.6L342.7 123.9L343.1 124.3L343.5 124.7L343.9 125.1L344.2 125.4L344.6 125.8L345.0 126.2L345.4 126.6L345.7 127.0L346.1 127.4L346.5 127.7L346.9 128.1L347.2 128.5L347.6 128.9L348.0 129.3L348.3 129.7L348.7 130.1L349.1 130.4L349.5 130.8L349.8 131.2L350.2 131.6L350.6 132.0L351.0 132.4L351.3 132.8L351.7 133.1L352.1 133.5L352.5 133.9L352.8 134.3L353.2 134.7L353.6 135.0L353.9 135.4L354.3 135.8L354.7 136.2L355.1 136.5L355.4 136.9L355.8 137.3L356.2 137.6L356.6 138.0L356.9 138.4L357.3 138.7L357.7 139.1L358.1 139.5L358.4 139.8L358.8 140.2L359.2 140.5L359.5 140.9L359.9 141.2L360.3 141.6L360.7 141.9L361.0 142.2L361.4 142.6L361.8 142.9L362.2 143.2L362.5 143.6L362.9 143.9L363.3 144.2L363.7 144.5L364.0 144.8L364.4 145.1L364.8 145.5L365.1 145.8L365.5 146.1L365.9 146.4L366.3 146.6L366.6 146.9L367.0 147.2L367.4 147.5L367.8 147.8L368.1 148.0L368.5 148.3L368.9 148.6L369.3 148.8L369.6 149.1L370.0 149.3L370.4 149.6L370.7 149.8L371.1 150.1L371.5 150.3L371.9 150.5L372.2 150.7L372.6 151.0L373.0 151.2L373.4 151.4L373.7 151.6L374.1 151.8L374.5 152.0L374.9 152.2L375.2 152.4L375.6 152.5L376.0 152.7L376.3 152.9L376.7 153.0L377.1 153.2L377.5 153.3L377.8 153.5L378.2 153.6L378.6 153.8L379.0 153.9L379.3 154.0L379.7 154.1L380.1 154.2L380.5 154.3L380.8 154.4L381.2 154.5L381.6 154.6L381.9 154.7L382.3 154.8L382.7 154.8L383.1 154.9L383.4 155.0L383.8 155.0L384.2 155.1L384.6 155.1L384.9 155.1L385.3 155.2L385.7 155.2L386.1 155.2L386.4 155.2L386.8 155.2L387.2 155.2L387.5 155.2L387.9 155.2L388.3 155.1L388.7 155.1L389.0 155.1L389.4 155.0L389.8 155.0L390.2 154.9L390.5 154.8L390.9 154.8L391.3 154.7L391.7 154.6L392.0 154.5L392.4 154.4L392.8 154.3L393.1 154.2L393.5 154.1L393.9 154.0L394.3 153.8L394.6 153.7L395.0 153.6L395.4 153.4L395.8 153.3L396.1 153.1L396.5 152.9L396.9 152.8L397.3 152.6L397.6 152.4L398.0 152.2L398.4 152.0L398.7 151.8L399.1 151.6L399.5 151.4L399.9 151.1L400.2 150.9L400.6 150.7L401.0 150.4L401.4 150.2L401.7 149.9L402.1 149.6L402.5 149.4L402.9 149.1L403.2 148.8L403.6 148.5L404.0 148.2L404.3 147.9L404.7 147.6L405.1 147.3L405.5 147.0L405.8 146.7L406.2 146.3L406.6 146.0L407.0 145.7L407.3 145.3L407.7 145.0L408.1 144.6L408.5 144.2L408.8 143.9L409.2 143.5L409.6 143.1L409.9 142.7L410.3 142.3L410.7 141.9L411.1 141.5L411.4 141.1L411.8 140.7L412.2 140.3L412.6 139.9L412.9 139.4L413.3 139.0L413.7 138.6L414.1 138.1L414.4 137.7L414.8 137.2L415.2 136.7L415.5 136.3L415.9 135.8L416.3 135.3L416.7 134.9L417.0 134.4L417.4 133.9L417.8 133.4L418.2 132.9L418.5 132.4L418.9 131.9L419.3 131.4L419.7 130.9L420.0 130.4L420.4 129.8L420.8 129.3L421.1 128.8L421.5 128.3L421.9 127.7L422.3 127.2L422.6 126.6L423.0 126.1L423.4 125.6L423.8 125.0L424.1 124.4L424.5 123.9L424.9 123.3L425.3 122.8L425.6 122.2L426.0 121.6L426.4 121.1L426.7 120.5L427.1 119.9L427.5 119.3L427.9 118.7L428.2 118.1L428.6 117.6L429.0 117.0L429.4 116.4L429.7 115.8L430.1 115.2L430.5 114.6L430.9 114.0L431.2 113.4L431.6 112.8L432.0 112.2L432.3 111.6L432.7 111.0L433.1 110.4L433.5 109.8L433.8 109.1L434.2 108.5L434.6 107.9L435.0 107.3L435.3 106.7L435.7 106.1L436.1 105.5L436.5 104.8L436.8 104.2L437.2 103.6L437.6 103.0L437.9 102.4L438.3 101.8L438.7 101.1L439.1 100.5L439.4 99.9L439.8 99.3L440.2 98.7L440.6 98.1L440.9 97.4L441.3 96.8L441.7 96.2L442.1 95.6L442.4 95.0L442.8 94.4L443.2 93.8L443.5 93.1L443.9 92.5L444.3 91.9L444.7 91.3L445.0 90.7L445.4 90.1L445.8 89.5L446.2 88.9L446.5 88.3L446.9 87.7L447.3 87.1L447.7 86.5L448.0 85.9L448.4 85.3L448.8 84.8L449.1 84.2L449.5 83.6L449.9 83.0L450.3 82.4L450.6 81.9L451.0 81.3L451.4 80.7L451.8 80.2L452.1 79.6L452.5 79.0L452.9 78.5L453.3 77.9L453.6 77.4L454.0 76.8L454.4 76.3L454.7 75.7L455.1 75.2L455.5 74.7L455.9 74.1L456.2 73.6L456.6 73.1L457.0 72.6L457.4 72.1L457.7 71.5L458.1 71.0L458.5 70.5L458.9 70.0L459.2 69.5L459.6 69.1L460.0 68.6L460.3 68.1L460.7 67.6L461.1 67.1L461.5 66.7L461.8 66.2L462.2 65.8L462.6 65.3L463.0 64.9L463.3 64.4L463.7 64.0L464.1 63.5L464.5 63.1L464.8 62.7L465.2 62.3L465.6 61.9L465.9 61.5L466.3 61.0L466.7 60.7L467.1 60.3L467.4 59.9L467.8 59.5L468.2 59.1L468.6 58.8L468.9 58.4L469.3 58.0L469.7 57.7L470.1 57.3L470.4 57.0L470.8 56.7L471.2 56.3L471.5 56.0L471.9 55.7L472.3 55.4L472.7 55.1L473.0 54.8L473.4 54.5L473.8 54.2L474.2 53.9L474.5 53.6L474.9 53.4L475.3 53.1L475.7 52.9L476.0 52.6L476.4 52.4L476.8 52.1L477.1 51.9L477.5 51.7L477.9 51.5L478.3 51.3L478.6 51.0L479.0 50.8L479.4 50.7L479.8 50.5L480.1 50.3L480.5 50.1L480.9 50.0L481.3 49.8L481.6 49.6L482.0 49.5"/>
<path class="s1" d="M258.0 135.2H274.8V125.9H279.7V123.3H281.9V125.5H300.2V100.8H305.0V105.8H311.8V108.1H322.6V110.8H327.1V116.9H340.1V121.4H345.4V122.6H347.6V131.3H353.9V137.6H355.8V143.4H362.2V146.1H373.4V148.4H379.7V154.2H410.7V144.6H412.2V135.8H413.3V130.6H418.5V112.0H436.1V91.6H442.4V92.8H444.7V87.8H446.9V89.5H449.9V86.4H457.0V73.0H462.2V50.6H482"/>
<text x="370" y="20" class="th" text-anchor="middle">60 trees</text>
<text x="370" y="222" class="t2" text-anchor="middle">training error 0.022, new data 0.098</text>
<path class="axis" d="M502 34V200H726"/>
<circle class="head" cx="510.6" cy="137.1" r="3"/>
<circle class="head" cx="514.4" cy="139.5" r="3"/>
<circle class="head" cx="522.6" cy="127.5" r="3"/>
<circle class="head" cx="524.6" cy="124.3" r="3"/>
<circle class="head" cx="525.4" cy="115.9" r="3"/>
<circle class="head" cx="526" cy="131.7" r="3"/>
<circle class="head" cx="535.6" cy="126.3" r="3"/>
<circle class="head" cx="543.9" cy="129.6" r="3"/>
<circle class="head" cx="544.1" cy="94.52" r="3"/>
<circle class="head" cx="545.9" cy="104.6" r="3"/>
<circle class="head" cx="547.2" cy="90.33" r="3"/>
<circle class="head" cx="550.4" cy="104.2" r="3"/>
<circle class="head" cx="560.6" cy="112.1" r="3"/>
<circle class="head" cx="563.6" cy="101.4" r="3"/>
<circle class="head" cx="568.9" cy="109.5" r="3"/>
<circle class="head" cx="573.3" cy="123.9" r="3"/>
<circle class="head" cx="577.9" cy="124.1" r="3"/>
<circle class="head" cx="579.5" cy="99.89" r="3"/>
<circle class="head" cx="588.3" cy="122.1" r="3"/>
<circle class="head" cx="589.7" cy="123" r="3"/>
<circle class="head" cx="593.1" cy="133.1" r="3"/>
<circle class="head" cx="593.2" cy="137.2" r="3"/>
<circle class="head" cx="596.7" cy="125.6" r="3"/>
<circle class="head" cx="598.9" cy="137.4" r="3"/>
<circle class="head" cx="600.2" cy="144.9" r="3"/>
<circle class="head" cx="604.2" cy="142.8" r="3"/>
<circle class="head" cx="607.5" cy="153.1" r="3"/>
<circle class="head" cx="613.6" cy="147.2" r="3"/>
<circle class="head" cx="616.5" cy="140" r="3"/>
<circle class="head" cx="617.7" cy="159.7" r="3"/>
<circle class="head" cx="619.1" cy="138.5" r="3"/>
<circle class="head" cx="627.9" cy="161.5" r="3"/>
<circle class="head" cx="634.6" cy="153.3" r="3"/>
<circle class="head" cx="634.9" cy="162.8" r="3"/>
<circle class="head" cx="636.4" cy="156.6" r="3"/>
<circle class="head" cx="639.5" cy="152.9" r="3"/>
<circle class="head" cx="643.8" cy="155.4" r="3"/>
<circle class="head" cx="646.4" cy="156.3" r="3"/>
<circle class="head" cx="649.3" cy="153.7" r="3"/>
<circle class="head" cx="651.9" cy="152.7" r="3"/>
<circle class="head" cx="654.3" cy="157.5" r="3"/>
<circle class="head" cx="655" cy="144.1" r="3"/>
<circle class="head" cx="657.1" cy="135.3" r="3"/>
<circle class="head" cx="657.4" cy="130.1" r="3"/>
<circle class="head" cx="659.2" cy="130.4" r="3"/>
<circle class="head" cx="665.2" cy="105" r="3"/>
<circle class="head" cx="673.6" cy="113" r="3"/>
<circle class="head" cx="675.7" cy="117" r="3"/>
<circle class="head" cx="684.4" cy="80.28" r="3"/>
<circle class="head" cx="687.8" cy="102.9" r="3"/>
<circle class="head" cx="689.1" cy="81.3" r="3"/>
<circle class="head" cx="692.2" cy="94.84" r="3"/>
<circle class="head" cx="695.1" cy="77.72" r="3"/>
<circle class="head" cx="700.1" cy="92.78" r="3"/>
<circle class="head" cx="701.6" cy="63.01" r="3"/>
<circle class="head" cx="701.9" cy="72.9" r="3"/>
<circle class="head" cx="703.1" cy="79.06" r="3"/>
<circle class="head" cx="709" cy="46.27" r="3"/>
<circle class="head" cx="718.7" cy="46.13" r="3"/>
<circle class="head" cx="720.1" cy="52.12" r="3"/>
<path class="s2 dash" d="M502.0 157.5L502.4 156.9L502.7 156.3L503.1 155.7L503.5 155.1L503.9 154.4L504.2 153.8L504.6 153.2L505.0 152.6L505.4 152.0L505.7 151.4L506.1 150.8L506.5 150.1L506.9 149.5L507.2 148.9L507.6 148.3L508.0 147.7L508.3 147.1L508.7 146.5L509.1 145.9L509.5 145.3L509.8 144.7L510.2 144.1L510.6 143.5L511.0 142.9L511.3 142.3L511.7 141.7L512.1 141.1L512.5 140.5L512.8 140.0L513.2 139.4L513.6 138.8L513.9 138.2L514.3 137.7L514.7 137.1L515.1 136.5L515.4 136.0L515.8 135.4L516.2 134.8L516.6 134.3L516.9 133.7L517.3 133.2L517.7 132.6L518.1 132.1L518.4 131.5L518.8 131.0L519.2 130.5L519.5 129.9L519.9 129.4L520.3 128.9L520.7 128.4L521.0 127.9L521.4 127.4L521.8 126.9L522.2 126.4L522.5 125.9L522.9 125.4L523.3 124.9L523.7 124.4L524.0 123.9L524.4 123.4L524.8 123.0L525.1 122.5L525.5 122.0L525.9 121.6L526.3 121.1L526.6 120.7L527.0 120.2L527.4 119.8L527.8 119.4L528.1 118.9L528.5 118.5L528.9 118.1L529.3 117.7L529.6 117.3L530.0 116.9L530.4 116.5L530.7 116.1L531.1 115.7L531.5 115.3L531.9 115.0L532.2 114.6L532.6 114.2L533.0 113.9L533.4 113.5L533.7 113.2L534.1 112.9L534.5 112.5L534.9 112.2L535.2 111.9L535.6 111.6L536.0 111.3L536.3 111.0L536.7 110.7L537.1 110.4L537.5 110.1L537.8 109.8L538.2 109.5L538.6 109.3L539.0 109.0L539.3 108.8L539.7 108.5L540.1 108.3L540.5 108.0L540.8 107.8L541.2 107.6L541.6 107.4L541.9 107.2L542.3 107.0L542.7 106.8L543.1 106.6L543.4 106.4L543.8 106.2L544.2 106.0L544.6 105.9L544.9 105.7L545.3 105.6L545.7 105.4L546.1 105.3L546.4 105.2L546.8 105.0L547.2 104.9L547.5 104.8L547.9 104.7L548.3 104.6L548.7 104.5L549.0 104.4L549.4 104.3L549.8 104.3L550.2 104.2L550.5 104.1L550.9 104.1L551.3 104.0L551.7 104.0L552.0 104.0L552.4 103.9L552.8 103.9L553.1 103.9L553.5 103.9L553.9 103.9L554.3 103.9L554.6 103.9L555.0 103.9L555.4 104.0L555.8 104.0L556.1 104.0L556.5 104.1L556.9 104.1L557.3 104.2L557.6 104.2L558.0 104.3L558.4 104.4L558.7 104.5L559.1 104.5L559.5 104.6L559.9 104.7L560.2 104.8L560.6 104.9L561.0 105.1L561.4 105.2L561.7 105.3L562.1 105.4L562.5 105.6L562.9 105.7L563.2 105.9L563.6 106.0L564.0 106.2L564.3 106.3L564.7 106.5L565.1 106.7L565.5 106.9L565.8 107.0L566.2 107.2L566.6 107.4L567.0 107.6L567.3 107.8L567.7 108.1L568.1 108.3L568.5 108.5L568.8 108.7L569.2 109.0L569.6 109.2L569.9 109.4L570.3 109.7L570.7 109.9L571.1 110.2L571.4 110.4L571.8 110.7L572.2 111.0L572.6 111.2L572.9 111.5L573.3 111.8L573.7 112.1L574.1 112.4L574.4 112.6L574.8 112.9L575.2 113.2L575.5 113.5L575.9 113.8L576.3 114.2L576.7 114.5L577.0 114.8L577.4 115.1L577.8 115.4L578.2 115.8L578.5 116.1L578.9 116.4L579.3 116.7L579.7 117.1L580.0 117.4L580.4 117.8L580.8 118.1L581.1 118.5L581.5 118.8L581.9 119.2L582.3 119.5L582.6 119.9L583.0 120.2L583.4 120.6L583.8 121.0L584.1 121.3L584.5 121.7L584.9 122.1L585.3 122.4L585.6 122.8L586.0 123.2L586.4 123.6L586.7 123.9L587.1 124.3L587.5 124.7L587.9 125.1L588.2 125.4L588.6 125.8L589.0 126.2L589.4 126.6L589.7 127.0L590.1 127.4L590.5 127.7L590.9 128.1L591.2 128.5L591.6 128.9L592.0 129.3L592.3 129.7L592.7 130.1L593.1 130.4L593.5 130.8L593.8 131.2L594.2 131.6L594.6 132.0L595.0 132.4L595.3 132.8L595.7 133.1L596.1 133.5L596.5 133.9L596.8 134.3L597.2 134.7L597.6 135.0L597.9 135.4L598.3 135.8L598.7 136.2L599.1 136.5L599.4 136.9L599.8 137.3L600.2 137.6L600.6 138.0L600.9 138.4L601.3 138.7L601.7 139.1L602.1 139.5L602.4 139.8L602.8 140.2L603.2 140.5L603.5 140.9L603.9 141.2L604.3 141.6L604.7 141.9L605.0 142.2L605.4 142.6L605.8 142.9L606.2 143.2L606.5 143.6L606.9 143.9L607.3 144.2L607.7 144.5L608.0 144.8L608.4 145.1L608.8 145.5L609.1 145.8L609.5 146.1L609.9 146.4L610.3 146.6L610.6 146.9L611.0 147.2L611.4 147.5L611.8 147.8L612.1 148.0L612.5 148.3L612.9 148.6L613.3 148.8L613.6 149.1L614.0 149.3L614.4 149.6L614.7 149.8L615.1 150.1L615.5 150.3L615.9 150.5L616.2 150.7L616.6 151.0L617.0 151.2L617.4 151.4L617.7 151.6L618.1 151.8L618.5 152.0L618.9 152.2L619.2 152.4L619.6 152.5L620.0 152.7L620.3 152.9L620.7 153.0L621.1 153.2L621.5 153.3L621.8 153.5L622.2 153.6L622.6 153.8L623.0 153.9L623.3 154.0L623.7 154.1L624.1 154.2L624.5 154.3L624.8 154.4L625.2 154.5L625.6 154.6L625.9 154.7L626.3 154.8L626.7 154.8L627.1 154.9L627.4 155.0L627.8 155.0L628.2 155.1L628.6 155.1L628.9 155.1L629.3 155.2L629.7 155.2L630.1 155.2L630.4 155.2L630.8 155.2L631.2 155.2L631.5 155.2L631.9 155.2L632.3 155.1L632.7 155.1L633.0 155.1L633.4 155.0L633.8 155.0L634.2 154.9L634.5 154.8L634.9 154.8L635.3 154.7L635.7 154.6L636.0 154.5L636.4 154.4L636.8 154.3L637.1 154.2L637.5 154.1L637.9 154.0L638.3 153.8L638.6 153.7L639.0 153.6L639.4 153.4L639.8 153.3L640.1 153.1L640.5 152.9L640.9 152.8L641.3 152.6L641.6 152.4L642.0 152.2L642.4 152.0L642.7 151.8L643.1 151.6L643.5 151.4L643.9 151.1L644.2 150.9L644.6 150.7L645.0 150.4L645.4 150.2L645.7 149.9L646.1 149.6L646.5 149.4L646.9 149.1L647.2 148.8L647.6 148.5L648.0 148.2L648.3 147.9L648.7 147.6L649.1 147.3L649.5 147.0L649.8 146.7L650.2 146.3L650.6 146.0L651.0 145.7L651.3 145.3L651.7 145.0L652.1 144.6L652.5 144.2L652.8 143.9L653.2 143.5L653.6 143.1L653.9 142.7L654.3 142.3L654.7 141.9L655.1 141.5L655.4 141.1L655.8 140.7L656.2 140.3L656.6 139.9L656.9 139.4L657.3 139.0L657.7 138.6L658.1 138.1L658.4 137.7L658.8 137.2L659.2 136.7L659.5 136.3L659.9 135.8L660.3 135.3L660.7 134.9L661.0 134.4L661.4 133.9L661.8 133.4L662.2 132.9L662.5 132.4L662.9 131.9L663.3 131.4L663.7 130.9L664.0 130.4L664.4 129.8L664.8 129.3L665.1 128.8L665.5 128.3L665.9 127.7L666.3 127.2L666.6 126.6L667.0 126.1L667.4 125.6L667.8 125.0L668.1 124.4L668.5 123.9L668.9 123.3L669.3 122.8L669.6 122.2L670.0 121.6L670.4 121.1L670.7 120.5L671.1 119.9L671.5 119.3L671.9 118.7L672.2 118.1L672.6 117.6L673.0 117.0L673.4 116.4L673.7 115.8L674.1 115.2L674.5 114.6L674.9 114.0L675.2 113.4L675.6 112.8L676.0 112.2L676.3 111.6L676.7 111.0L677.1 110.4L677.5 109.8L677.8 109.1L678.2 108.5L678.6 107.9L679.0 107.3L679.3 106.7L679.7 106.1L680.1 105.5L680.5 104.8L680.8 104.2L681.2 103.6L681.6 103.0L681.9 102.4L682.3 101.8L682.7 101.1L683.1 100.5L683.4 99.9L683.8 99.3L684.2 98.7L684.6 98.1L684.9 97.4L685.3 96.8L685.7 96.2L686.1 95.6L686.4 95.0L686.8 94.4L687.2 93.8L687.5 93.1L687.9 92.5L688.3 91.9L688.7 91.3L689.0 90.7L689.4 90.1L689.8 89.5L690.2 88.9L690.5 88.3L690.9 87.7L691.3 87.1L691.7 86.5L692.0 85.9L692.4 85.3L692.8 84.8L693.1 84.2L693.5 83.6L693.9 83.0L694.3 82.4L694.6 81.9L695.0 81.3L695.4 80.7L695.8 80.2L696.1 79.6L696.5 79.0L696.9 78.5L697.3 77.9L697.6 77.4L698.0 76.8L698.4 76.3L698.7 75.7L699.1 75.2L699.5 74.7L699.9 74.1L700.2 73.6L700.6 73.1L701.0 72.6L701.4 72.1L701.7 71.5L702.1 71.0L702.5 70.5L702.9 70.0L703.2 69.5L703.6 69.1L704.0 68.6L704.3 68.1L704.7 67.6L705.1 67.1L705.5 66.7L705.8 66.2L706.2 65.8L706.6 65.3L707.0 64.9L707.3 64.4L707.7 64.0L708.1 63.5L708.5 63.1L708.8 62.7L709.2 62.3L709.6 61.9L709.9 61.5L710.3 61.0L710.7 60.7L711.1 60.3L711.4 59.9L711.8 59.5L712.2 59.1L712.6 58.8L712.9 58.4L713.3 58.0L713.7 57.7L714.1 57.3L714.4 57.0L714.8 56.7L715.2 56.3L715.5 56.0L715.9 55.7L716.3 55.4L716.7 55.1L717.0 54.8L717.4 54.5L717.8 54.2L718.2 53.9L718.5 53.6L718.9 53.4L719.3 53.1L719.7 52.9L720.0 52.6L720.4 52.4L720.8 52.1L721.1 51.9L721.5 51.7L721.9 51.5L722.3 51.3L722.6 51.0L723.0 50.8L723.4 50.7L723.8 50.5L724.1 50.3L724.5 50.1L724.9 50.0L725.3 49.8L725.6 49.6L726.0 49.5"/>
<path class="s1" d="M502.0 137.1H512.8V139.5H518.8V127.5H523.7V124.3H525.1V115.9H525.9V131.7H531.1V126.3H540.1V129.6H544.2V94.5H545.3V104.6H546.8V90.3H549.0V104.3H555.8V112.1H562.1V101.4H566.6V109.5H571.1V123.9H575.9V124.1H578.9V99.9H584.1V122.0H589.4V123.0H591.6V133.1H593.5V137.2H595.0V125.6H597.9V137.4H599.8V144.9H602.4V142.8H606.2V153.1H610.6V147.2H615.1V140.0H617.4V159.6H618.5V138.5H623.7V161.5H631.5V153.3H634.9V162.8H636.0V156.6H638.3V152.9H642.0V155.3H645.4V156.3H648.0V153.7H651.0V152.7H653.2V157.5H654.7V144.1H656.2V135.3H657.3V130.1H658.4V130.4H662.5V105.0H669.6V113.0H674.9V117.0H680.1V80.3H686.4V102.9H688.7V81.3H690.9V94.8H693.9V77.7H697.6V92.8H701.0V63.0H702.1V72.9H702.5V79.1H706.2V46.3H714.1V46.1H719.7V52.1H726"/>
<text x="614" y="20" class="th" text-anchor="middle">2,000 trees</text>
<text x="614" y="222" class="t2" text-anchor="middle">training error 0.000, new data 0.140</text>
</svg>
<figcaption>Boosting with depth-2 trees and learning rate 0.1. The dashed line is the true function; errors are mean squared errors and the noise floor is 0.063. Early on the model is too flat. Around 60 trees it follows the curve. By 2,000 it is chasing individual points: training error keeps falling while the error on new data rises again.</figcaption>
</figure>

Because each tree depends on the previous ones, boosting keeps reducing bias and will eventually overfit. The standard regularizers are:

- a small learning rate (0.01 to 0.1) with many trees, stopped by **early stopping** on a validation set;
- shallow trees (depth 3 to 8, or a cap on leaves);
- row and column subsampling (stochastic gradient boosting);
- $\ell_1$/$\ell_2$ penalties on leaf values and a minimum gain or minimum samples per leaf.

### The main implementations

All modern implementations bin continuous features into histograms (typically 255 bins), which makes split finding fast, and all handle missing values natively.

| | XGBoost | LightGBM | CatBoost | scikit-learn `HistGradientBoosting*` |
|---|---------|----------|----------|--------------------------------------|
| Origin | Chen and Guestrin, 2016 | Microsoft, 2017 | Yandex, 2017 | scikit-learn, stable since 1.0 |
| Tree growth | Depth-wise by default (`grow_policy="lossguide"` available) | Leaf-wise (best-first) | Symmetric (oblivious) trees | Leaf-wise, capped by `max_leaf_nodes` |
| Categorical features | Native (`enable_categorical=True`) | Native | Native, with ordered target statistics | Native (`categorical_features="from_dtype"`) |
| Distinctive ideas | Second-order objective with explicit tree penalty; sparsity-aware splits | GOSS row sampling, exclusive feature bundling | Ordered boosting to avoid target leakage | No extra dependency; integrates with pipelines |
| GPU training | `device="cuda"` | `device_type="cuda"` (build-dependent) | `task_type="GPU"` | No |
| Typical strength | Robust default; mature distributed and GPU support | Fastest on large and wide data | Strong defaults with many categoricals | Good default when you want to stay in scikit-learn |

Differences in accuracy between the four are usually small once each is tuned; choose by data size, the number of categorical columns, deployment constraints, and familiarity.

### XGBoost

XGBoost made boosting the dominant method in tabular competitions. It approximates the loss to second order, so each tree uses both the gradient $g_i$ and the Hessian $h_i$ of the loss at each point, and adds an explicit penalty on tree complexity:

$$\mathcal{L}^{(m)} \approx \sum_{i=1}^{n}\Bigl[g_i\, h_m(\mathbf{x}_i) + \tfrac{1}{2} h_i\, h_m(\mathbf{x}_i)^2\Bigr] + \gamma\, T + \tfrac{1}{2}\lambda \sum_{j=1}^{T} w_j^2$$

where $T$ is the number of leaves and $w_j$ the leaf values. Minimizing this gives each leaf the closed-form value $w_j^\ast = -G_j / (H_j + \lambda)$, where $G_j$ and $H_j$ sum $g_i$ and $h_i$ over the samples in leaf $j$; a split is kept only if its gain exceeds $\gamma$.

```python
import xgboost as xgb

Xfit, Xval, yfit, yval = train_test_split(Xtr, ytr, test_size=0.2,
                                          stratify=ytr, random_state=0)
model = xgb.XGBClassifier(
    n_estimators=2000,         # upper bound; early stopping picks the real number
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    tree_method="hist",        # the default in XGBoost 2+
    early_stopping_rounds=50,
    eval_metric="logloss",
    n_jobs=-1,
    random_state=0,
)
model.fit(Xfit, yfit, eval_set=[(Xval, yval)], verbose=False)
print("Best iteration:", model.best_iteration)
print("Test accuracy:", model.score(Xte, yte))
```

Early stopping uses a validation split carved out of the training data. Stopping on the test set, as many tutorials do, leaks test information into model selection and inflates the reported score.

### LightGBM

LightGBM grows trees **leaf-wise**: it always splits the leaf with the largest loss reduction, producing deeper, lopsided trees that reach a given loss with fewer leaves than level-wise growth. `num_leaves` is therefore the main capacity knob, and on small datasets it should be kept low (and `min_child_samples` raised) to avoid overfitting. Two further optimizations target large data: **gradient-based one-side sampling** (GOSS) keeps rows with large gradients and subsamples the rest, and **exclusive feature bundling** packs sparse features that are rarely nonzero together into one.

```python
import lightgbm as lgb

model = lgb.LGBMClassifier(
    n_estimators=2000,
    learning_rate=0.05,
    num_leaves=31,             # main capacity knob for leaf-wise growth
    min_child_samples=20,
    subsample=0.8, subsample_freq=1,   # row bagging needs a nonzero frequency
    colsample_bytree=0.8,
    reg_lambda=1.0,
    n_jobs=-1,
    random_state=0,
    verbose=-1,
)
model.fit(Xfit, yfit, eval_X=(Xval,), eval_y=(yval,),   # LightGBM 4.7+; older: eval_set=[(Xval, yval)]
          callbacks=[lgb.early_stopping(50, verbose=False)])
print("Trees used:", model.best_iteration_, " Test accuracy:", model.score(Xte, yte))
```

### scikit-learn's histogram booster

`HistGradientBoostingClassifier` and `HistGradientBoostingRegressor` implement the same histogram and leaf-wise ideas inside scikit-learn. They support missing values, native categorical features, monotonic and interaction constraints, and built-in early stopping, and they fit into `Pipeline` and `GridSearchCV` without an extra dependency.

```python
from sklearn.ensemble import HistGradientBoostingClassifier

hgb = HistGradientBoostingClassifier(
    learning_rate=0.05,
    max_iter=2000,
    max_leaf_nodes=31,
    l2_regularization=1.0,
    early_stopping=True,       # holds out validation_fraction=0.1 internally
    random_state=0,
).fit(Xtr, ytr)
print("Iterations:", hgb.n_iter_, " Test accuracy:", hgb.score(Xte, yte))
```

## Support vector machines

A support vector machine (Cortes and Vapnik, 1995) separates two classes with the hyperplane that has the **maximum margin**, the largest gap to the nearest training points of either class. With labels $y_i \in \{-1, +1\}$ and classifier $\hat{y} = \operatorname{sign}(\mathbf{w}^\top \mathbf{x} + b)$, the hard-margin problem is:

$$\min_{\mathbf{w}, b}\; \tfrac{1}{2}\lVert \mathbf{w}\rVert^2 \quad \text{s.t.} \quad y_i(\mathbf{w}^\top \mathbf{x}_i + b) \ge 1 \;\;\text{for all } i$$

The margin width is $2 / \lVert \mathbf{w}\rVert$, so minimizing $\lVert \mathbf{w}\rVert$ maximizes it. Only the points on or inside the margin, the **support vectors**, determine the solution; removing any other point leaves the classifier unchanged.

### Soft margin and C

Real data is rarely separable, so the soft-margin SVM adds slack variables $\xi_i \ge 0$ that allow violations at a cost set by $C$:

$$\min_{\mathbf{w}, b, \boldsymbol{\xi}}\; \tfrac{1}{2}\lVert \mathbf{w}\rVert^2 + C\sum_{i=1}^{n}\xi_i \quad \text{s.t.}\quad y_i(\mathbf{w}^\top \mathbf{x}_i + b) \ge 1 - \xi_i,\; \xi_i \ge 0$$

This is the same as minimizing the **hinge loss** $\sum_i \max\bigl(0,\, 1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b)\bigr)$ plus the penalty $\tfrac{1}{2C}\lVert\mathbf{w}\rVert^2$. A large $C$ tolerates few violations (low bias, high variance); a small $C$ gives a wider, softer margin (stronger regularization).

<figure class="fig">
<svg viewBox="0 0 740 310" role="img" aria-label="The same two classes separated with a wide soft margin at small C and a narrow one at large C, support vectors ringed">
<clipPath id="sv0"><rect x="14" y="34" width="344" height="246"/></clipPath><g clip-path="url(#sv0)">
<path class="w4" d="M-82.1 -493.2L454.1 518.7L454.1 783.7L-82.1 -228.2Z"/>
<path class="sa" d="M-82.1 -360.7L454.1 651.2"/>
</g>
<circle class="f1" cx="179.3" cy="112.8" r="4.5"/>
<circle class="f1" cx="26.26" cy="194.2" r="4.5"/>
<circle class="f1" cx="177.6" cy="130.9" r="4.5"/>
<circle class="f1" cx="162.4" cy="124.7" r="4.5"/>
<circle class="f1" cx="146.9" cy="164.9" r="4.5"/>
<circle class="f1" cx="142.2" cy="233.9" r="4.5"/>
<circle class="f1" cx="98.69" cy="172.2" r="4.5"/>
<circle class="f1" cx="110" cy="134.3" r="4.5"/>
<circle class="f1" cx="189.5" cy="111.9" r="4.5"/>
<circle class="f1" cx="133.5" cy="129.5" r="4.5"/>
<circle class="f1" cx="96.18" cy="223" r="4.5"/>
<circle class="f1" cx="138.1" cy="176.4" r="4.5"/>
<circle class="f1" cx="66.76" cy="261.8" r="4.5"/>
<circle class="f1" cx="149.7" cy="224.9" r="4.5"/>
<circle class="f1" cx="185.9" cy="171.5" r="4.5"/>
<circle class="f1" cx="147.7" cy="179.5" r="4.5"/>
<circle class="f1" cx="172.6" cy="194.8" r="4.5"/>
<circle class="f1" cx="180.7" cy="210.7" r="4.5"/>
<rect class="f2" x="223.63" y="150.41" width="8.4" height="8.4"/>
<rect class="f2" x="258.54" y="119.97" width="8.4" height="8.4"/>
<rect class="f2" x="196.58" y="36.429" width="8.4" height="8.4"/>
<rect class="f2" x="217.74" y="126.43" width="8.4" height="8.4"/>
<rect class="f2" x="249.91" y="47.232" width="8.4" height="8.4"/>
<rect class="f2" x="226.88" y="91.612" width="8.4" height="8.4"/>
<rect class="f2" x="237.37" y="183.69" width="8.4" height="8.4"/>
<rect class="f2" x="266.79" y="78.123" width="8.4" height="8.4"/>
<rect class="f2" x="222.99" y="122.15" width="8.4" height="8.4"/>
<rect class="f2" x="169.46" y="186.2" width="8.4" height="8.4"/>
<rect class="f2" x="216.56" y="94.894" width="8.4" height="8.4"/>
<rect class="f2" x="213.25" y="109.08" width="8.4" height="8.4"/>
<rect class="f2" x="274.25" y="117.42" width="8.4" height="8.4"/>
<rect class="f2" x="257.56" y="59.969" width="8.4" height="8.4"/>
<rect class="f2" x="180.29" y="89.874" width="8.4" height="8.4"/>
<rect class="f2" x="153.19" y="103.15" width="8.4" height="8.4"/>
<rect class="f2" x="241.79" y="144.58" width="8.4" height="8.4"/>
<rect class="f2" x="187.45" y="124.12" width="8.4" height="8.4"/>
<circle class="axis" cx="179.3" cy="112.8" r="9"/>
<circle class="axis" cx="177.6" cy="130.9" r="9"/>
<circle class="axis" cx="162.4" cy="124.7" r="9"/>
<circle class="axis" cx="146.9" cy="164.9" r="9"/>
<circle class="axis" cx="110" cy="134.3" r="9"/>
<circle class="axis" cx="189.5" cy="111.9" r="9"/>
<circle class="axis" cx="133.5" cy="129.5" r="9"/>
<circle class="axis" cx="138.1" cy="176.4" r="9"/>
<circle class="axis" cx="185.9" cy="171.5" r="9"/>
<circle class="axis" cx="147.7" cy="179.5" r="9"/>
<circle class="axis" cx="172.6" cy="194.8" r="9"/>
<circle class="axis" cx="180.7" cy="210.7" r="9"/>
<circle class="axis" cx="227.8" cy="154.6" r="9"/>
<circle class="axis" cx="200.8" cy="40.63" r="9"/>
<circle class="axis" cx="221.9" cy="130.6" r="9"/>
<circle class="axis" cx="241.6" cy="187.9" r="9"/>
<circle class="axis" cx="227.2" cy="126.3" r="9"/>
<circle class="axis" cx="173.7" cy="190.4" r="9"/>
<circle class="axis" cx="220.8" cy="99.09" r="9"/>
<circle class="axis" cx="217.4" cy="113.3" r="9"/>
<circle class="axis" cx="184.5" cy="94.07" r="9"/>
<circle class="axis" cx="157.4" cy="107.4" r="9"/>
<circle class="axis" cx="246" cy="148.8" r="9"/>
<circle class="axis" cx="191.7" cy="128.3" r="9"/>
<path class="axis" d="M14 34V280H358"/>
<text x="186" y="20" class="th" text-anchor="middle">C = 0.05: margin 2.78, 24 support vectors, 4 errors</text>
<clipPath id="sv1"><rect x="382" y="34" width="344" height="246"/></clipPath><g clip-path="url(#sv1)">
<path class="w4" d="M285.9 -1079.0L822.1 1055.2L822.1 1285.9L285.9 -848.4Z"/>
<path class="sa" d="M285.9 -963.7L822.1 1170.6"/>
</g>
<circle class="f1" cx="547.3" cy="112.8" r="4.5"/>
<circle class="f1" cx="394.3" cy="194.2" r="4.5"/>
<circle class="f1" cx="545.6" cy="130.9" r="4.5"/>
<circle class="f1" cx="530.4" cy="124.7" r="4.5"/>
<circle class="f1" cx="514.9" cy="164.9" r="4.5"/>
<circle class="f1" cx="510.2" cy="233.9" r="4.5"/>
<circle class="f1" cx="466.7" cy="172.2" r="4.5"/>
<circle class="f1" cx="478" cy="134.3" r="4.5"/>
<circle class="f1" cx="557.5" cy="111.9" r="4.5"/>
<circle class="f1" cx="501.5" cy="129.5" r="4.5"/>
<circle class="f1" cx="464.2" cy="223" r="4.5"/>
<circle class="f1" cx="506.1" cy="176.4" r="4.5"/>
<circle class="f1" cx="434.8" cy="261.8" r="4.5"/>
<circle class="f1" cx="517.7" cy="224.9" r="4.5"/>
<circle class="f1" cx="553.9" cy="171.5" r="4.5"/>
<circle class="f1" cx="515.7" cy="179.5" r="4.5"/>
<circle class="f1" cx="540.6" cy="194.8" r="4.5"/>
<circle class="f1" cx="548.7" cy="210.7" r="4.5"/>
<rect class="f2" x="591.63" y="150.41" width="8.4" height="8.4"/>
<rect class="f2" x="626.54" y="119.97" width="8.4" height="8.4"/>
<rect class="f2" x="564.58" y="36.429" width="8.4" height="8.4"/>
<rect class="f2" x="585.74" y="126.43" width="8.4" height="8.4"/>
<rect class="f2" x="617.91" y="47.232" width="8.4" height="8.4"/>
<rect class="f2" x="594.88" y="91.612" width="8.4" height="8.4"/>
<rect class="f2" x="605.37" y="183.69" width="8.4" height="8.4"/>
<rect class="f2" x="634.79" y="78.123" width="8.4" height="8.4"/>
<rect class="f2" x="590.99" y="122.15" width="8.4" height="8.4"/>
<rect class="f2" x="537.46" y="186.2" width="8.4" height="8.4"/>
<rect class="f2" x="584.56" y="94.894" width="8.4" height="8.4"/>
<rect class="f2" x="581.25" y="109.08" width="8.4" height="8.4"/>
<rect class="f2" x="642.25" y="117.42" width="8.4" height="8.4"/>
<rect class="f2" x="625.56" y="59.969" width="8.4" height="8.4"/>
<rect class="f2" x="548.29" y="89.874" width="8.4" height="8.4"/>
<rect class="f2" x="521.19" y="103.15" width="8.4" height="8.4"/>
<rect class="f2" x="609.79" y="144.58" width="8.4" height="8.4"/>
<rect class="f2" x="555.45" y="124.12" width="8.4" height="8.4"/>
<circle class="axis" cx="547.3" cy="112.8" r="9"/>
<circle class="axis" cx="545.6" cy="130.9" r="9"/>
<circle class="axis" cx="530.4" cy="124.7" r="9"/>
<circle class="axis" cx="557.5" cy="111.9" r="9"/>
<circle class="axis" cx="553.9" cy="171.5" r="9"/>
<circle class="axis" cx="595.8" cy="154.6" r="9"/>
<circle class="axis" cx="541.7" cy="190.4" r="9"/>
<circle class="axis" cx="585.4" cy="113.3" r="9"/>
<circle class="axis" cx="552.5" cy="94.07" r="9"/>
<circle class="axis" cx="525.4" cy="107.4" r="9"/>
<circle class="axis" cx="559.7" cy="128.3" r="9"/>
<path class="axis" d="M382 34V280H726"/>
<text x="554" y="20" class="th" text-anchor="middle">C = 100: margin 1.26, 11 support vectors, 4 errors</text>
</svg>
<figcaption>A linear SVM on 36 points at two values of C. The shaded band is the margin and the ringed points are the support vectors, the only ones that affect the line. Small C accepts points inside the band in exchange for a wide one.</figcaption>
</figure>

### The kernel trick

The dual of the SVM problem uses the data only through inner products $\mathbf{x}_i^\top \mathbf{x}_j$. Replacing them with a kernel $k(\mathbf{x}_i, \mathbf{x}_j) = \langle \phi(\mathbf{x}_i), \phi(\mathbf{x}_j)\rangle$ fits a linear separator in a high- or infinite-dimensional feature space without ever computing $\phi$. The decision function becomes:

$$f(\mathbf{x}) = \operatorname{sign}\!\left(\sum_{i \in \text{SV}} \alpha_i\, y_i\, k(\mathbf{x}_i, \mathbf{x}) + b\right)$$

| Kernel | $k(\mathbf{x}, \mathbf{x}')$ | Use |
|--------|------------------------------|-----|
| Linear | $\mathbf{x}^\top \mathbf{x}'$ | High-dimensional sparse data such as text; use `LinearSVC`, which scales far better |
| RBF (Gaussian) | $\exp(-\gamma\lVert \mathbf{x} - \mathbf{x}'\rVert^2)$ | Default nonlinear choice; $\gamma$ sets how far each point's influence reaches |
| Polynomial | $(\gamma\,\mathbf{x}^\top \mathbf{x}' + r)^p$ | Fixed-degree feature interactions |

[ML Foundations](ml-foundations.html#the-kernel-trick-making-linear-methods-powerful) develops the kernel trick and the SVM dual in more depth.

```python
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV

svm = make_pipeline(StandardScaler(), SVC(kernel="rbf"))   # always scale for SVMs
grid = GridSearchCV(
    svm,
    param_grid={"svc__C": [0.1, 1, 10, 100],
                "svc__gamma": ["scale", 0.01, 0.1, 1.0]},
    cv=5, n_jobs=-1,
).fit(Xtr, ytr)
print("Best params:", grid.best_params_)
print("Test accuracy:", grid.score(Xte, yte))
```

SVMs output a signed distance from the boundary, not a probability. `SVC(probability=True)` is deprecated and will be removed in scikit-learn 1.11; wrap the model in `CalibratedClassifierCV(..., ensemble=False)` when calibrated probabilities are needed.

Kernel SVMs do well on small-to-medium datasets with many features and a clear margin. Training time grows between roughly $O(n^2)$ and $O(n^3)$ in the number of samples, so beyond tens of thousands of rows use a linear SVM, an approximate kernel map (`Nystroem`, `RBFSampler`) followed by a linear model, or gradient boosting.

## k-nearest neighbors

k-NN stores the training set and predicts for a new point from its $k$ closest training points: the majority class for classification, the mean for regression:

$$\hat{y}(\mathbf{x}) = \frac{1}{k}\sum_{i \in N_k(\mathbf{x})} y_i$$

where $N_k(\mathbf{x})$ is the set of the $k$ nearest neighbors, usually by Euclidean distance. It is a **non-parametric, instance-based** method: the training data is the model, and all the work happens at prediction time.

- **$k$** sets the bias–variance tradeoff. $k = 1$ gives a jagged boundary that fits every training point; larger $k$ smooths it. Choose by cross-validation; an odd $k$ avoids ties in binary problems. `weights="distance"` lets closer neighbors count more.
- **Scaling** matters because a feature with a large range dominates the distance. Standardize.
- **Dimensionality** is the main limit. In high dimensions distances concentrate. Among 1,000 points spread uniformly in a square, the farthest from a random query is typically about 70 times as far as the nearest; in 100 dimensions the ratio is 1.4, and "nearest" has lost most of its meaning. As a result k-NN degrades past a few dozen features unless dimensionality is reduced first.

```python
from sklearn.neighbors import KNeighborsClassifier

param_grid = {"kneighborsclassifier__n_neighbors": [1, 3, 5, 9, 15, 25]}
knn = GridSearchCV(
    make_pipeline(StandardScaler(), KNeighborsClassifier(weights="distance")),
    param_grid, cv=5,
).fit(Xtr, ytr)
print("Best k:", knn.best_params_, " Test accuracy:", knn.score(Xte, yte))
```

Exact neighbor search uses KD-trees or ball trees in low dimensions and brute force otherwise. At scale, and for embedding vectors in particular, **approximate nearest neighbor** indexes such as HNSW graphs or FAISS inverted-file indexes trade a little recall for orders-of-magnitude faster queries; the same machinery underlies vector databases and [retrieval](../../llm/retrieval.html).

## Clustering

Clustering groups unlabeled points so that points in a cluster are more similar to each other than to points in other clusters. There is no target to score against, so the choice of algorithm encodes an assumption about what a cluster is.

| Algorithm | Cluster model | Needs $K$ | Handles noise | Scales to |
|-----------|---------------|-----------|---------------|-----------|
| k-means | Spherical, similar size, around a centroid | Yes | No | Millions of rows (`MiniBatchKMeans` beyond) |
| Gaussian mixture | Ellipsoids with soft membership | Yes (choose by BIC) | No | Large |
| Agglomerative | Nested hierarchy; shape depends on linkage | No (cut the dendrogram) | No | Tens of thousands |
| DBSCAN | Dense regions separated by sparse ones | No | Yes | Large, with spatial indexing |
| HDBSCAN | Dense regions at varying density | No | Yes | Large |

### k-means

k-means partitions data into $K$ clusters by minimizing the within-cluster sum of squares (inertia):

$$J = \sum_{j=1}^{K}\sum_{\mathbf{x} \in C_j} \lVert \mathbf{x} - \boldsymbol{\mu}_j\rVert^2$$

**Lloyd's algorithm** alternates two steps. It assigns each point to its nearest centroid, then moves each centroid to the mean of its points. Neither step can increase $J$, so the algorithm always converges, but only to a local minimum.

{% include lab.html id="k-means" title="k-means, one half-step at a time" caption="Press Play. This random start puts three centroids in one cluster and two in another, leaving three clusters with none of their own, and the algorithm converges with an inertia about five times the best. No further iteration can fix that. Press New start a few times, or switch to k-means++, which gets stuck less often but still not never. Drag a centroid to see whether you can rescue a bad run. Then try the data with one wide cluster at K = 3: the lowest inertia comes from splitting the wide cluster and merging the two tight ones. On data with no clusters, k-means still reports K of them." %}

Use **k-means++** seeding, which picks starting centroids far apart, and several restarts. On the five-cluster data above, 400 single runs from random points missed the best solution 57% of the time and 400 k-means++ runs missed it 33% of the time, so ten k-means++ restarts would almost never miss. scikit-learn does only one k-means++ run by default; set `n_init=10` when the result matters. Choose $K$ with the silhouette score, the elbow of inertia against $K$, or domain knowledge. A **Gaussian mixture model** fitted by expectation-maximization generalizes k-means to ellipsoidal clusters with soft assignments.

### Hierarchical (agglomerative) clustering

Agglomerative clustering starts with each point as its own cluster and repeatedly merges the closest pair, producing a **dendrogram** that can be cut at any height. The **linkage** defines "closest": single (nearest points, finds chains), complete (farthest points), average, or Ward (smallest increase in within-cluster variance, which gives compact clusters). It needs no preset $K$ and shows nested structure, but pairwise distances cost $O(n^2)$ memory.

### DBSCAN and HDBSCAN

DBSCAN marks a point as a **core** point if at least `min_samples` points lie within radius `eps`, grows clusters from connected core points, and labels everything unreachable as **noise**. It finds arbitrarily shaped clusters and does not need $K$, but a single `eps` cannot fit clusters of very different density. **HDBSCAN** (in scikit-learn since 1.3) runs DBSCAN across all values of `eps` and keeps the most stable clusters, so it handles varying density and needs essentially one parameter, `min_cluster_size`. It is the better default for density-based clustering.

<figure class="fig">
<svg viewBox="0 0 740 250" role="img" aria-label="k-means cuts two interlocking crescents down the middle; HDBSCAN recovers each crescent and marks stray points as noise">
<rect class="box" x="14" y="34" width="344" height="200" rx="4"/>
<circle class="f1" cx="57.73" cy="124.2" r="3.6"/>
<circle class="f1" cx="120.8" cy="75.7" r="3.6"/>
<circle class="f1" cx="187.2" cy="85.11" r="3.6"/>
<circle class="f1" cx="107.4" cy="79.64" r="3.6"/>
<circle class="f1" cx="57.32" cy="127.8" r="3.6"/>
<circle class="f1" cx="102" cy="76.11" r="3.6"/>
<circle class="f1" cx="92.65" cy="80.68" r="3.6"/>
<circle class="f1" cx="154.6" cy="148.1" r="3.6"/>
<circle class="f1" cx="56.34" cy="128" r="3.6"/>
<circle class="f1" cx="61.37" cy="124.8" r="3.6"/>
<circle class="f1" cx="87.34" cy="95.53" r="3.6"/>
<circle class="f1" cx="147.5" cy="121.3" r="3.6"/>
<circle class="f1" cx="69.28" cy="116.7" r="3.6"/>
<circle class="f1" cx="147.5" cy="74.31" r="3.6"/>
<circle class="f1" cx="173.4" cy="73.2" r="3.6"/>
<circle class="f1" cx="160.3" cy="168.2" r="3.6"/>
<circle class="f1" cx="143.5" cy="130.1" r="3.6"/>
<circle class="f1" cx="162.4" cy="162.2" r="3.6"/>
<circle class="f1" cx="61.01" cy="147.9" r="3.6"/>
<circle class="f1" cx="172.2" cy="156.6" r="3.6"/>
<circle class="f1" cx="138.5" cy="71.42" r="3.6"/>
<circle class="f1" cx="81.24" cy="109.4" r="3.6"/>
<circle class="f1" cx="176.6" cy="80.26" r="3.6"/>
<circle class="f1" cx="57.14" cy="129" r="3.6"/>
<circle class="f1" cx="75.31" cy="123.3" r="3.6"/>
<circle class="f1" cx="57.02" cy="132.9" r="3.6"/>
<circle class="f1" cx="135.9" cy="73.23" r="3.6"/>
<circle class="f1" cx="150.8" cy="150.5" r="3.6"/>
<circle class="f1" cx="66.41" cy="104.6" r="3.6"/>
<circle class="f1" cx="56.58" cy="149.1" r="3.6"/>
<circle class="f1" cx="114.7" cy="75.42" r="3.6"/>
<circle class="f1" cx="83.69" cy="101.3" r="3.6"/>
<circle class="f1" cx="142.3" cy="133.1" r="3.6"/>
<circle class="f1" cx="103" cy="78.12" r="3.6"/>
<circle class="f1" cx="59.68" cy="128.6" r="3.6"/>
<circle class="f1" cx="141.7" cy="87.37" r="3.6"/>
<circle class="f1" cx="156.6" cy="77.44" r="3.6"/>
<circle class="f1" cx="130.9" cy="75.73" r="3.6"/>
<circle class="f1" cx="199" cy="93.39" r="3.6"/>
<circle class="f1" cx="179.9" cy="78.56" r="3.6"/>
<circle class="f1" cx="135.1" cy="66.05" r="3.6"/>
<circle class="f1" cx="150.3" cy="77.61" r="3.6"/>
<circle class="f1" cx="149.4" cy="137.1" r="3.6"/>
<circle class="f1" cx="143.7" cy="153.3" r="3.6"/>
<circle class="f1" cx="153.5" cy="74.39" r="3.6"/>
<circle class="f1" cx="98.38" cy="85.95" r="3.6"/>
<circle class="f1" cx="158.4" cy="79.91" r="3.6"/>
<circle class="f1" cx="142.7" cy="111.6" r="3.6"/>
<circle class="f1" cx="83.99" cy="88.26" r="3.6"/>
<circle class="f1" cx="147.9" cy="132.3" r="3.6"/>
<circle class="f1" cx="153.6" cy="150.5" r="3.6"/>
<circle class="f1" cx="134.2" cy="118.2" r="3.6"/>
<circle class="f1" cx="179.8" cy="75.39" r="3.6"/>
<circle class="f1" cx="162.1" cy="77.85" r="3.6"/>
<circle class="f1" cx="180" cy="82.34" r="3.6"/>
<circle class="f1" cx="150.1" cy="147.6" r="3.6"/>
<circle class="f1" cx="142.1" cy="72.54" r="3.6"/>
<circle class="f1" cx="142.8" cy="79.42" r="3.6"/>
<circle class="f1" cx="163.9" cy="169.5" r="3.6"/>
<circle class="f1" cx="179.5" cy="79.1" r="3.6"/>
<circle class="f1" cx="142.8" cy="146.9" r="3.6"/>
<circle class="f1" cx="58.66" cy="147.3" r="3.6"/>
<circle class="f1" cx="78.39" cy="111.1" r="3.6"/>
<circle class="f1" cx="74.65" cy="111.1" r="3.6"/>
<circle class="f1" cx="65.64" cy="137.3" r="3.6"/>
<circle class="f1" cx="79.02" cy="103.2" r="3.6"/>
<circle class="f1" cx="64.57" cy="104.9" r="3.6"/>
<circle class="f1" cx="125.9" cy="76.22" r="3.6"/>
<circle class="f1" cx="165.6" cy="80.93" r="3.6"/>
<circle class="f1" cx="161.2" cy="73.82" r="3.6"/>
<circle class="f1" cx="87.78" cy="92.57" r="3.6"/>
<circle class="f1" cx="157.8" cy="155.4" r="3.6"/>
<circle class="f1" cx="163.2" cy="156.9" r="3.6"/>
<circle class="f1" cx="91.84" cy="82.76" r="3.6"/>
<circle class="f1" cx="66.92" cy="115.1" r="3.6"/>
<circle class="f1" cx="151.5" cy="150.1" r="3.6"/>
<circle class="f1" cx="118.9" cy="74.49" r="3.6"/>
<circle class="f1" cx="95.41" cy="90.13" r="3.6"/>
<circle class="f1" cx="147.2" cy="115.7" r="3.6"/>
<circle class="f1" cx="74" cy="96.17" r="3.6"/>
<circle class="f1" cx="54.58" cy="164.6" r="3.6"/>
<circle class="f1" cx="66.55" cy="119.5" r="3.6"/>
<circle class="f1" cx="192.2" cy="94.86" r="3.6"/>
<circle class="f1" cx="146.4" cy="73.3" r="3.6"/>
<circle class="f1" cx="128" cy="63.26" r="3.6"/>
<circle class="f1" cx="131.2" cy="112.8" r="3.6"/>
<circle class="f1" cx="179.9" cy="85.79" r="3.6"/>
<circle class="f1" cx="71.78" cy="120.3" r="3.6"/>
<circle class="f1" cx="154.1" cy="143.2" r="3.6"/>
<circle class="f1" cx="184.5" cy="88.58" r="3.6"/>
<circle class="f1" cx="152.5" cy="153.7" r="3.6"/>
<circle class="f1" cx="165.5" cy="72.52" r="3.6"/>
<circle class="f1" cx="150.6" cy="124.5" r="3.6"/>
<circle class="f1" cx="59.72" cy="143.6" r="3.6"/>
<circle class="f1" cx="193.3" cy="103.1" r="3.6"/>
<circle class="f1" cx="149.1" cy="122.1" r="3.6"/>
<circle class="f1" cx="201.6" cy="85.81" r="3.6"/>
<circle class="f1" cx="148.4" cy="162.2" r="3.6"/>
<circle class="f1" cx="168.8" cy="159.5" r="3.6"/>
<circle class="f1" cx="192.8" cy="94.42" r="3.6"/>
<circle class="f1" cx="75.03" cy="113.4" r="3.6"/>
<circle class="f1" cx="88.26" cy="90.51" r="3.6"/>
<circle class="f1" cx="101.8" cy="90.17" r="3.6"/>
<circle class="f1" cx="63.04" cy="157.9" r="3.6"/>
<circle class="f1" cx="120" cy="79.6" r="3.6"/>
<circle class="f1" cx="101.2" cy="76.16" r="3.6"/>
<circle class="f1" cx="107.1" cy="86.76" r="3.6"/>
<circle class="f1" cx="187.3" cy="82.9" r="3.6"/>
<circle class="f1" cx="146.6" cy="70.38" r="3.6"/>
<circle class="f1" cx="157.8" cy="156.1" r="3.6"/>
<circle class="f1" cx="80.07" cy="101" r="3.6"/>
<circle class="f1" cx="109.4" cy="80.22" r="3.6"/>
<circle class="f1" cx="80.02" cy="90.41" r="3.6"/>
<circle class="f1" cx="190.1" cy="91.17" r="3.6"/>
<circle class="f1" cx="63.43" cy="126.4" r="3.6"/>
<circle class="f1" cx="123.7" cy="76.6" r="3.6"/>
<circle class="f1" cx="49.12" cy="147.8" r="3.6"/>
<circle class="f1" cx="166" cy="77.17" r="3.6"/>
<circle class="f1" cx="110.8" cy="193.7" r="3.6"/>
<circle class="f1" cx="35.99" cy="67.18" r="3.6"/>
<circle class="f1" cx="28" cy="126.4" r="3.6"/>
<circle class="f1" cx="23.49" cy="155.4" r="3.6"/>
<circle class="f1" cx="33.58" cy="45.53" r="3.6"/>
<rect class="f2" x="310.5" y="136.72" width="6.4" height="6.4"/>
<rect class="f2" x="177.85" y="181.14" width="6.4" height="6.4"/>
<rect class="f2" x="293.51" y="147.16" width="6.4" height="6.4"/>
<rect class="f2" x="169.57" y="167.58" width="6.4" height="6.4"/>
<rect class="f2" x="270.22" y="180.48" width="6.4" height="6.4"/>
<rect class="f2" x="267.14" y="179.31" width="6.4" height="6.4"/>
<rect class="f2" x="173.82" y="181.06" width="6.4" height="6.4"/>
<rect class="f2" x="310.54" y="124.51" width="6.4" height="6.4"/>
<rect class="f2" x="230.07" y="192.34" width="6.4" height="6.4"/>
<rect class="f2" x="307.17" y="146.98" width="6.4" height="6.4"/>
<rect class="f2" x="217.57" y="129.98" width="6.4" height="6.4"/>
<rect class="f2" x="230.8" y="189.27" width="6.4" height="6.4"/>
<rect class="f2" x="219.72" y="137" width="6.4" height="6.4"/>
<rect class="f2" x="207.55" y="110.21" width="6.4" height="6.4"/>
<rect class="f2" x="265.79" y="180.35" width="6.4" height="6.4"/>
<rect class="f2" x="218.2" y="136.55" width="6.4" height="6.4"/>
<rect class="f2" x="199.02" y="193.46" width="6.4" height="6.4"/>
<rect class="f2" x="202.55" y="189.45" width="6.4" height="6.4"/>
<rect class="f2" x="172.05" y="176.89" width="6.4" height="6.4"/>
<rect class="f2" x="304.78" y="149.58" width="6.4" height="6.4"/>
<rect class="f2" x="220.33" y="116.44" width="6.4" height="6.4"/>
<rect class="f2" x="219.06" y="118.12" width="6.4" height="6.4"/>
<rect class="f2" x="219.4" y="137.76" width="6.4" height="6.4"/>
<rect class="f2" x="303.85" y="110.5" width="6.4" height="6.4"/>
<rect class="f2" x="167.34" y="173.15" width="6.4" height="6.4"/>
<rect class="f2" x="303.38" y="125.79" width="6.4" height="6.4"/>
<rect class="f2" x="202.89" y="99.528" width="6.4" height="6.4"/>
<rect class="f2" x="312.09" y="124.32" width="6.4" height="6.4"/>
<rect class="f2" x="176.28" y="180.16" width="6.4" height="6.4"/>
<rect class="f2" x="198.5" y="195.19" width="6.4" height="6.4"/>
<rect class="f2" x="290.91" y="165.2" width="6.4" height="6.4"/>
<rect class="f2" x="310.12" y="131.16" width="6.4" height="6.4"/>
<rect class="f2" x="275.6" y="174.92" width="6.4" height="6.4"/>
<rect class="f2" x="170.23" y="181.28" width="6.4" height="6.4"/>
<rect class="f2" x="210.07" y="115.07" width="6.4" height="6.4"/>
<rect class="f2" x="292.78" y="155.35" width="6.4" height="6.4"/>
<rect class="f2" x="228.02" y="141.94" width="6.4" height="6.4"/>
<rect class="f2" x="297.9" y="164.37" width="6.4" height="6.4"/>
<rect class="f2" x="217.29" y="185.56" width="6.4" height="6.4"/>
<rect class="f2" x="183.9" y="175.04" width="6.4" height="6.4"/>
<rect class="f2" x="293.8" y="158.58" width="6.4" height="6.4"/>
<rect class="f2" x="224.34" y="117.63" width="6.4" height="6.4"/>
<rect class="f2" x="222.29" y="146.78" width="6.4" height="6.4"/>
<rect class="f2" x="318.67" y="142.81" width="6.4" height="6.4"/>
<rect class="f2" x="208.41" y="97.979" width="6.4" height="6.4"/>
<rect class="f2" x="200.71" y="91.061" width="6.4" height="6.4"/>
<rect class="f2" x="291.68" y="158.07" width="6.4" height="6.4"/>
<rect class="f2" x="218.79" y="113.1" width="6.4" height="6.4"/>
<rect class="f2" x="221.71" y="185.56" width="6.4" height="6.4"/>
<rect class="f2" x="179.63" y="184.95" width="6.4" height="6.4"/>
<rect class="f2" x="251.29" y="188.52" width="6.4" height="6.4"/>
<rect class="f2" x="208.08" y="193.07" width="6.4" height="6.4"/>
<rect class="f2" x="223.23" y="192.24" width="6.4" height="6.4"/>
<rect class="f2" x="188.54" y="184.84" width="6.4" height="6.4"/>
<rect class="f2" x="225.51" y="124.08" width="6.4" height="6.4"/>
<rect class="f2" x="201.31" y="104.31" width="6.4" height="6.4"/>
<rect class="f2" x="295.82" y="153.94" width="6.4" height="6.4"/>
<rect class="f2" x="217.07" y="108.82" width="6.4" height="6.4"/>
<rect class="f2" x="177.55" y="186.27" width="6.4" height="6.4"/>
<rect class="f2" x="241.57" y="191.3" width="6.4" height="6.4"/>
<rect class="f2" x="301.81" y="121.53" width="6.4" height="6.4"/>
<rect class="f2" x="289.81" y="167.72" width="6.4" height="6.4"/>
<rect class="f2" x="281.1" y="171.24" width="6.4" height="6.4"/>
<rect class="f2" x="224.7" y="148.47" width="6.4" height="6.4"/>
<rect class="f2" x="308.58" y="144.79" width="6.4" height="6.4"/>
<rect class="f2" x="246.04" y="196.78" width="6.4" height="6.4"/>
<rect class="f2" x="221.75" y="125.7" width="6.4" height="6.4"/>
<rect class="f2" x="235.5" y="193.21" width="6.4" height="6.4"/>
<rect class="f2" x="206.03" y="196.69" width="6.4" height="6.4"/>
<rect class="f2" x="168.32" y="168.81" width="6.4" height="6.4"/>
<rect class="f2" x="181.95" y="184.09" width="6.4" height="6.4"/>
<rect class="f2" x="313.25" y="126.2" width="6.4" height="6.4"/>
<rect class="f2" x="222.71" y="156.16" width="6.4" height="6.4"/>
<rect class="f2" x="320.62" y="111.74" width="6.4" height="6.4"/>
<rect class="f2" x="218.27" y="96.9" width="6.4" height="6.4"/>
<rect class="f2" x="276.48" y="172.05" width="6.4" height="6.4"/>
<rect class="f2" x="309.36" y="119.71" width="6.4" height="6.4"/>
<rect class="f2" x="229.21" y="136.85" width="6.4" height="6.4"/>
<rect class="f2" x="303.11" y="147.22" width="6.4" height="6.4"/>
<rect class="f2" x="226.49" y="189.86" width="6.4" height="6.4"/>
<rect class="f2" x="280.32" y="176.44" width="6.4" height="6.4"/>
<rect class="f2" x="268.51" y="186.08" width="6.4" height="6.4"/>
<rect class="f2" x="227.43" y="191.16" width="6.4" height="6.4"/>
<rect class="f2" x="280.02" y="173.3" width="6.4" height="6.4"/>
<rect class="f2" x="223.95" y="118.19" width="6.4" height="6.4"/>
<rect class="f2" x="220.81" y="152.5" width="6.4" height="6.4"/>
<rect class="f2" x="238.93" y="190.34" width="6.4" height="6.4"/>
<rect class="f2" x="288.72" y="168.25" width="6.4" height="6.4"/>
<rect class="f2" x="221.26" y="111.15" width="6.4" height="6.4"/>
<rect class="f2" x="191.35" y="183.14" width="6.4" height="6.4"/>
<rect class="f2" x="235.17" y="191.3" width="6.4" height="6.4"/>
<rect class="f2" x="207.33" y="88.608" width="6.4" height="6.4"/>
<rect class="f2" x="199.96" y="99.373" width="6.4" height="6.4"/>
<rect class="f2" x="228.48" y="190.83" width="6.4" height="6.4"/>
<rect class="f2" x="195.17" y="184.45" width="6.4" height="6.4"/>
<rect class="f2" x="165.24" y="171.99" width="6.4" height="6.4"/>
<rect class="f2" x="256" y="177.08" width="6.4" height="6.4"/>
<rect class="f2" x="231.37" y="199.41" width="6.4" height="6.4"/>
<rect class="f2" x="287.46" y="162.27" width="6.4" height="6.4"/>
<rect class="f2" x="305.86" y="140.48" width="6.4" height="6.4"/>
<rect class="f2" x="196.78" y="190.87" width="6.4" height="6.4"/>
<rect class="f2" x="271.35" y="183.63" width="6.4" height="6.4"/>
<rect class="f2" x="208.57" y="188.7" width="6.4" height="6.4"/>
<rect class="f2" x="310.18" y="118" width="6.4" height="6.4"/>
<rect class="f2" x="214.56" y="190.76" width="6.4" height="6.4"/>
<rect class="f2" x="262.88" y="175.13" width="6.4" height="6.4"/>
<rect class="f2" x="282.59" y="171.33" width="6.4" height="6.4"/>
<rect class="f2" x="168.34" y="167.73" width="6.4" height="6.4"/>
<rect class="f2" x="311.18" y="125.04" width="6.4" height="6.4"/>
<rect class="f2" x="195.54" y="101.65" width="6.4" height="6.4"/>
<rect class="f2" x="186.72" y="188.67" width="6.4" height="6.4"/>
<rect class="f2" x="307" y="148.25" width="6.4" height="6.4"/>
<rect class="f2" x="209.59" y="189.01" width="6.4" height="6.4"/>
<rect class="f2" x="310.03" y="130.75" width="6.4" height="6.4"/>
<rect class="f2" x="258.15" y="194.56" width="6.4" height="6.4"/>
<rect class="f2" x="295.75" y="151.01" width="6.4" height="6.4"/>
<rect class="f2" x="211.8" y="106.55" width="6.4" height="6.4"/>
<rect class="f2" x="287.33" y="179.32" width="6.4" height="6.4"/>
<rect class="f2" x="226.19" y="129.86" width="6.4" height="6.4"/>
<rect class="f2" x="261.83" y="182.37" width="6.4" height="6.4"/>
<rect class="f2" x="248.87" y="187.34" width="6.4" height="6.4"/>
<rect class="f2" x="201.63" y="192.07" width="6.4" height="6.4"/>
<rect class="f2" x="227.56" y="88.543" width="6.4" height="6.4"/>
<rect class="f2" x="285.18" y="167.65" width="6.4" height="6.4"/>
<rect class="f2" x="317.69" y="145.03" width="6.4" height="6.4"/>
<rect class="f2" x="217.65" y="217.59" width="6.4" height="6.4"/>
<rect class="f2" x="257.8" y="199.93" width="6.4" height="6.4"/>
<rect class="f2" x="197.06" y="99.405" width="6.4" height="6.4"/>
<rect class="f2" x="324.98" y="103.72" width="6.4" height="6.4"/>
<rect class="f2" x="286.02" y="109.57" width="6.4" height="6.4"/>
<rect class="f2" x="299.6" y="39.313" width="6.4" height="6.4"/>
<text x="186" y="20" class="th" text-anchor="middle">k-means, K = 2</text>
<rect class="box" x="382" y="34" width="344" height="200" rx="4"/>
<circle class="f1" cx="425.7" cy="124.2" r="3.6"/>
<circle class="f1" cx="488.8" cy="75.7" r="3.6"/>
<circle class="f1" cx="555.2" cy="85.11" r="3.6"/>
<circle class="f1" cx="475.4" cy="79.64" r="3.6"/>
<circle class="f1" cx="425.3" cy="127.8" r="3.6"/>
<circle class="f1" cx="470" cy="76.11" r="3.6"/>
<circle class="f1" cx="460.7" cy="80.68" r="3.6"/>
<circle class="f1" cx="424.3" cy="128" r="3.6"/>
<circle class="f1" cx="588.8" cy="133.2" r="3.6"/>
<circle class="f1" cx="429.4" cy="124.8" r="3.6"/>
<circle class="f1" cx="455.3" cy="95.53" r="3.6"/>
<circle class="f1" cx="590.9" cy="140.2" r="3.6"/>
<circle class="f1" cx="578.8" cy="113.4" r="3.6"/>
<circle class="f1" cx="437.3" cy="116.7" r="3.6"/>
<circle class="f1" cx="589.4" cy="139.8" r="3.6"/>
<circle class="f1" cx="515.5" cy="74.31" r="3.6"/>
<circle class="f1" cx="541.4" cy="73.2" r="3.6"/>
<circle class="f1" cx="429" cy="147.9" r="3.6"/>
<circle class="f1" cx="506.5" cy="71.42" r="3.6"/>
<circle class="f1" cx="449.2" cy="109.4" r="3.6"/>
<circle class="f1" cx="544.6" cy="80.26" r="3.6"/>
<circle class="f1" cx="591.5" cy="119.6" r="3.6"/>
<circle class="f1" cx="425.1" cy="129" r="3.6"/>
<circle class="f1" cx="590.3" cy="121.3" r="3.6"/>
<circle class="f1" cx="443.3" cy="123.3" r="3.6"/>
<circle class="f1" cx="590.6" cy="141" r="3.6"/>
<circle class="f1" cx="425" cy="132.9" r="3.6"/>
<circle class="f1" cx="503.9" cy="73.23" r="3.6"/>
<circle class="f1" cx="434.4" cy="104.6" r="3.6"/>
<circle class="f1" cx="574.1" cy="102.7" r="3.6"/>
<circle class="f1" cx="424.6" cy="149.1" r="3.6"/>
<circle class="f1" cx="482.7" cy="75.42" r="3.6"/>
<circle class="f1" cx="451.7" cy="101.3" r="3.6"/>
<circle class="f1" cx="581.3" cy="118.3" r="3.6"/>
<circle class="f1" cx="471" cy="78.12" r="3.6"/>
<circle class="f1" cx="599.2" cy="145.1" r="3.6"/>
<circle class="f1" cx="427.7" cy="128.6" r="3.6"/>
<circle class="f1" cx="509.7" cy="87.37" r="3.6"/>
<circle class="f1" cx="524.6" cy="77.44" r="3.6"/>
<circle class="f1" cx="498.9" cy="75.73" r="3.6"/>
<circle class="f1" cx="567" cy="93.39" r="3.6"/>
<circle class="f1" cx="547.9" cy="78.56" r="3.6"/>
<circle class="f1" cx="595.5" cy="120.8" r="3.6"/>
<circle class="f1" cx="579.6" cy="101.2" r="3.6"/>
<circle class="f1" cx="571.9" cy="94.26" r="3.6"/>
<circle class="f1" cx="503.1" cy="66.05" r="3.6"/>
<circle class="f1" cx="518.3" cy="77.61" r="3.6"/>
<circle class="f1" cx="590" cy="116.3" r="3.6"/>
<circle class="f1" cx="521.5" cy="74.39" r="3.6"/>
<circle class="f1" cx="466.4" cy="85.95" r="3.6"/>
<circle class="f1" cx="526.4" cy="79.91" r="3.6"/>
<circle class="f1" cx="452" cy="88.26" r="3.6"/>
<circle class="f1" cx="547.8" cy="75.39" r="3.6"/>
<circle class="f1" cx="596.7" cy="127.3" r="3.6"/>
<circle class="f1" cx="572.5" cy="107.5" r="3.6"/>
<circle class="f1" cx="530.1" cy="77.85" r="3.6"/>
<circle class="f1" cx="588.3" cy="112" r="3.6"/>
<circle class="f1" cx="548" cy="82.34" r="3.6"/>
<circle class="f1" cx="510.1" cy="72.54" r="3.6"/>
<circle class="f1" cx="510.8" cy="79.42" r="3.6"/>
<circle class="f1" cx="547.5" cy="79.1" r="3.6"/>
<circle class="f1" cx="593" cy="128.9" r="3.6"/>
<circle class="f1" cx="426.7" cy="147.3" r="3.6"/>
<circle class="f1" cx="446.4" cy="111.1" r="3.6"/>
<circle class="f1" cx="442.7" cy="111.1" r="3.6"/>
<circle class="f1" cx="433.6" cy="137.3" r="3.6"/>
<circle class="f1" cx="447" cy="103.2" r="3.6"/>
<circle class="f1" cx="432.6" cy="104.9" r="3.6"/>
<circle class="f1" cx="493.9" cy="76.22" r="3.6"/>
<circle class="f1" cx="533.6" cy="80.93" r="3.6"/>
<circle class="f1" cx="529.2" cy="73.82" r="3.6"/>
<circle class="f1" cx="455.8" cy="92.57" r="3.6"/>
<circle class="f1" cx="589.5" cy="100.1" r="3.6"/>
<circle class="f1" cx="459.8" cy="82.76" r="3.6"/>
<circle class="f1" cx="434.9" cy="115.1" r="3.6"/>
<circle class="f1" cx="600.4" cy="140.1" r="3.6"/>
<circle class="f1" cx="486.9" cy="74.49" r="3.6"/>
<circle class="f1" cx="463.4" cy="90.13" r="3.6"/>
<circle class="f1" cx="442" cy="96.17" r="3.6"/>
<circle class="f1" cx="595.1" cy="121.4" r="3.6"/>
<circle class="f1" cx="434.5" cy="119.5" r="3.6"/>
<circle class="f1" cx="560.2" cy="94.86" r="3.6"/>
<circle class="f1" cx="514.4" cy="73.3" r="3.6"/>
<circle class="f1" cx="496" cy="63.26" r="3.6"/>
<circle class="f1" cx="547.9" cy="85.79" r="3.6"/>
<circle class="f1" cx="439.8" cy="120.3" r="3.6"/>
<circle class="f1" cx="592.5" cy="114.3" r="3.6"/>
<circle class="f1" cx="552.5" cy="88.58" r="3.6"/>
<circle class="f1" cx="533.5" cy="72.52" r="3.6"/>
<circle class="f1" cx="578.5" cy="91.81" r="3.6"/>
<circle class="f1" cx="571.2" cy="102.6" r="3.6"/>
<circle class="f1" cx="427.7" cy="143.6" r="3.6"/>
<circle class="f1" cx="561.3" cy="103.1" r="3.6"/>
<circle class="f1" cx="569.6" cy="85.81" r="3.6"/>
<circle class="f1" cx="560.8" cy="94.42" r="3.6"/>
<circle class="f1" cx="443" cy="113.4" r="3.6"/>
<circle class="f1" cx="456.3" cy="90.51" r="3.6"/>
<circle class="f1" cx="469.8" cy="90.17" r="3.6"/>
<circle class="f1" cx="488" cy="79.6" r="3.6"/>
<circle class="f1" cx="469.2" cy="76.16" r="3.6"/>
<circle class="f1" cx="566.7" cy="104.9" r="3.6"/>
<circle class="f1" cx="475.1" cy="86.76" r="3.6"/>
<circle class="f1" cx="555.3" cy="82.9" r="3.6"/>
<circle class="f1" cx="514.6" cy="70.38" r="3.6"/>
<circle class="f1" cx="448.1" cy="101" r="3.6"/>
<circle class="f1" cx="477.4" cy="80.22" r="3.6"/>
<circle class="f1" cx="448" cy="90.41" r="3.6"/>
<circle class="f1" cx="558.1" cy="91.17" r="3.6"/>
<circle class="f1" cx="583" cy="109.7" r="3.6"/>
<circle class="f1" cx="597.4" cy="133.1" r="3.6"/>
<circle class="f1" cx="431.4" cy="126.4" r="3.6"/>
<circle class="f1" cx="491.7" cy="76.6" r="3.6"/>
<circle class="f1" cx="534" cy="77.17" r="3.6"/>
<circle class="f1" cx="598.8" cy="91.74" r="3.6"/>
<circle class="f1" cx="568.3" cy="102.6" r="3.6"/>
<rect class="f2" x="678.5" y="136.72" width="6.4" height="6.4"/>
<rect class="f2" x="545.85" y="181.14" width="6.4" height="6.4"/>
<rect class="f2" x="661.51" y="147.16" width="6.4" height="6.4"/>
<rect class="f2" x="537.57" y="167.58" width="6.4" height="6.4"/>
<rect class="f2" x="638.22" y="180.48" width="6.4" height="6.4"/>
<rect class="f2" x="635.14" y="179.31" width="6.4" height="6.4"/>
<rect class="f2" x="541.82" y="181.06" width="6.4" height="6.4"/>
<rect class="f2" x="678.54" y="124.51" width="6.4" height="6.4"/>
<rect class="f2" x="519.42" y="144.88" width="6.4" height="6.4"/>
<rect class="f2" x="598.07" y="192.34" width="6.4" height="6.4"/>
<rect class="f2" x="675.17" y="146.98" width="6.4" height="6.4"/>
<rect class="f2" x="598.8" y="189.27" width="6.4" height="6.4"/>
<rect class="f2" x="512.34" y="118.15" width="6.4" height="6.4"/>
<rect class="f2" x="633.79" y="180.35" width="6.4" height="6.4"/>
<rect class="f2" x="567.02" y="193.46" width="6.4" height="6.4"/>
<rect class="f2" x="525.13" y="164.96" width="6.4" height="6.4"/>
<rect class="f2" x="508.35" y="126.94" width="6.4" height="6.4"/>
<rect class="f2" x="527.19" y="158.99" width="6.4" height="6.4"/>
<rect class="f2" x="537.02" y="153.43" width="6.4" height="6.4"/>
<rect class="f2" x="570.55" y="189.45" width="6.4" height="6.4"/>
<rect class="f2" x="540.05" y="176.89" width="6.4" height="6.4"/>
<rect class="f2" x="672.78" y="149.58" width="6.4" height="6.4"/>
<rect class="f2" x="535.34" y="173.15" width="6.4" height="6.4"/>
<rect class="f2" x="671.38" y="125.79" width="6.4" height="6.4"/>
<rect class="f2" x="515.59" y="147.27" width="6.4" height="6.4"/>
<rect class="f2" x="680.09" y="124.32" width="6.4" height="6.4"/>
<rect class="f2" x="544.28" y="180.16" width="6.4" height="6.4"/>
<rect class="f2" x="566.5" y="195.19" width="6.4" height="6.4"/>
<rect class="f2" x="658.91" y="165.2" width="6.4" height="6.4"/>
<rect class="f2" x="678.12" y="131.16" width="6.4" height="6.4"/>
<rect class="f2" x="643.6" y="174.92" width="6.4" height="6.4"/>
<rect class="f2" x="538.23" y="181.28" width="6.4" height="6.4"/>
<rect class="f2" x="660.78" y="155.35" width="6.4" height="6.4"/>
<rect class="f2" x="507.14" y="129.88" width="6.4" height="6.4"/>
<rect class="f2" x="665.9" y="164.37" width="6.4" height="6.4"/>
<rect class="f2" x="585.29" y="185.56" width="6.4" height="6.4"/>
<rect class="f2" x="551.9" y="175.04" width="6.4" height="6.4"/>
<rect class="f2" x="661.8" y="158.58" width="6.4" height="6.4"/>
<rect class="f2" x="686.67" y="142.81" width="6.4" height="6.4"/>
<rect class="f2" x="659.68" y="158.07" width="6.4" height="6.4"/>
<rect class="f2" x="514.22" y="133.89" width="6.4" height="6.4"/>
<rect class="f2" x="508.47" y="150.06" width="6.4" height="6.4"/>
<rect class="f2" x="589.71" y="185.56" width="6.4" height="6.4"/>
<rect class="f2" x="547.63" y="184.95" width="6.4" height="6.4"/>
<rect class="f2" x="619.29" y="188.52" width="6.4" height="6.4"/>
<rect class="f2" x="576.08" y="193.07" width="6.4" height="6.4"/>
<rect class="f2" x="591.23" y="192.24" width="6.4" height="6.4"/>
<rect class="f2" x="512.73" y="129.13" width="6.4" height="6.4"/>
<rect class="f2" x="518.45" y="147.34" width="6.4" height="6.4"/>
<rect class="f2" x="556.54" y="184.84" width="6.4" height="6.4"/>
<rect class="f2" x="663.82" y="153.94" width="6.4" height="6.4"/>
<rect class="f2" x="545.55" y="186.27" width="6.4" height="6.4"/>
<rect class="f2" x="609.57" y="191.3" width="6.4" height="6.4"/>
<rect class="f2" x="669.81" y="121.53" width="6.4" height="6.4"/>
<rect class="f2" x="514.85" y="144.42" width="6.4" height="6.4"/>
<rect class="f2" x="657.81" y="167.72" width="6.4" height="6.4"/>
<rect class="f2" x="649.1" y="171.24" width="6.4" height="6.4"/>
<rect class="f2" x="528.72" y="166.27" width="6.4" height="6.4"/>
<rect class="f2" x="676.58" y="144.79" width="6.4" height="6.4"/>
<rect class="f2" x="614.04" y="196.78" width="6.4" height="6.4"/>
<rect class="f2" x="507.55" y="143.65" width="6.4" height="6.4"/>
<rect class="f2" x="603.5" y="193.21" width="6.4" height="6.4"/>
<rect class="f2" x="574.03" y="196.69" width="6.4" height="6.4"/>
<rect class="f2" x="536.32" y="168.81" width="6.4" height="6.4"/>
<rect class="f2" x="549.95" y="184.09" width="6.4" height="6.4"/>
<rect class="f2" x="681.25" y="126.2" width="6.4" height="6.4"/>
<rect class="f2" x="522.59" y="152.23" width="6.4" height="6.4"/>
<rect class="f2" x="527.97" y="153.65" width="6.4" height="6.4"/>
<rect class="f2" x="516.27" y="146.86" width="6.4" height="6.4"/>
<rect class="f2" x="644.48" y="172.05" width="6.4" height="6.4"/>
<rect class="f2" x="677.36" y="119.71" width="6.4" height="6.4"/>
<rect class="f2" x="671.11" y="147.22" width="6.4" height="6.4"/>
<rect class="f2" x="594.49" y="189.86" width="6.4" height="6.4"/>
<rect class="f2" x="648.32" y="176.44" width="6.4" height="6.4"/>
<rect class="f2" x="636.51" y="186.08" width="6.4" height="6.4"/>
<rect class="f2" x="595.43" y="191.16" width="6.4" height="6.4"/>
<rect class="f2" x="648.02" y="173.3" width="6.4" height="6.4"/>
<rect class="f2" x="606.93" y="190.34" width="6.4" height="6.4"/>
<rect class="f2" x="518.89" y="139.96" width="6.4" height="6.4"/>
<rect class="f2" x="656.72" y="168.25" width="6.4" height="6.4"/>
<rect class="f2" x="517.27" y="150.47" width="6.4" height="6.4"/>
<rect class="f2" x="559.35" y="183.14" width="6.4" height="6.4"/>
<rect class="f2" x="603.17" y="191.3" width="6.4" height="6.4"/>
<rect class="f2" x="515.39" y="121.34" width="6.4" height="6.4"/>
<rect class="f2" x="596.48" y="190.83" width="6.4" height="6.4"/>
<rect class="f2" x="563.17" y="184.45" width="6.4" height="6.4"/>
<rect class="f2" x="533.24" y="171.99" width="6.4" height="6.4"/>
<rect class="f2" x="624" y="177.08" width="6.4" height="6.4"/>
<rect class="f2" x="513.88" y="118.9" width="6.4" height="6.4"/>
<rect class="f2" x="599.37" y="199.41" width="6.4" height="6.4"/>
<rect class="f2" x="655.46" y="162.27" width="6.4" height="6.4"/>
<rect class="f2" x="673.86" y="140.48" width="6.4" height="6.4"/>
<rect class="f2" x="564.78" y="190.87" width="6.4" height="6.4"/>
<rect class="f2" x="513.23" y="158.96" width="6.4" height="6.4"/>
<rect class="f2" x="639.35" y="183.63" width="6.4" height="6.4"/>
<rect class="f2" x="533.57" y="156.34" width="6.4" height="6.4"/>
<rect class="f2" x="576.57" y="188.7" width="6.4" height="6.4"/>
<rect class="f2" x="678.18" y="118" width="6.4" height="6.4"/>
<rect class="f2" x="582.56" y="190.76" width="6.4" height="6.4"/>
<rect class="f2" x="630.88" y="175.13" width="6.4" height="6.4"/>
<rect class="f2" x="650.59" y="171.33" width="6.4" height="6.4"/>
<rect class="f2" x="536.34" y="167.73" width="6.4" height="6.4"/>
<rect class="f2" x="679.18" y="125.04" width="6.4" height="6.4"/>
<rect class="f2" x="554.72" y="188.67" width="6.4" height="6.4"/>
<rect class="f2" x="675" y="148.25" width="6.4" height="6.4"/>
<rect class="f2" x="577.59" y="189.01" width="6.4" height="6.4"/>
<rect class="f2" x="678.03" y="130.75" width="6.4" height="6.4"/>
<rect class="f2" x="626.15" y="194.56" width="6.4" height="6.4"/>
<rect class="f2" x="522.56" y="152.85" width="6.4" height="6.4"/>
<rect class="f2" x="663.75" y="151.01" width="6.4" height="6.4"/>
<rect class="f2" x="655.33" y="179.32" width="6.4" height="6.4"/>
<rect class="f2" x="629.83" y="182.37" width="6.4" height="6.4"/>
<rect class="f2" x="616.87" y="187.34" width="6.4" height="6.4"/>
<rect class="f2" x="569.63" y="192.07" width="6.4" height="6.4"/>
<rect class="f2" x="653.18" y="167.65" width="6.4" height="6.4"/>
<rect class="f2" x="685.69" y="145.03" width="6.4" height="6.4"/>
<rect class="f2" x="585.65" y="217.59" width="6.4" height="6.4"/>
<rect class="f2" x="625.8" y="199.93" width="6.4" height="6.4"/>
<path class="axis" d="M671.0 109.7l8 8m0 -8l-8 8"/>
<path class="axis" d="M589.5 146.0l8 8m0 -8l-8 8"/>
<path class="axis" d="M506.7 107.6l8 8m0 -8l-8 8"/>
<path class="axis" d="M498.2 114.2l8 8m0 -8l-8 8"/>
<path class="axis" d="M591.9 147.7l8 8m0 -8l-8 8"/>
<path class="axis" d="M589.9 155.4l8 8m0 -8l-8 8"/>
<path class="axis" d="M687.8 110.9l8 8m0 -8l-8 8"/>
<path class="axis" d="M511.2 111.7l8 8m0 -8l-8 8"/>
<path class="axis" d="M418.6 160.6l8 8m0 -8l-8 8"/>
<path class="axis" d="M588.0 151.7l8 8m0 -8l-8 8"/>
<path class="axis" d="M495.2 108.8l8 8m0 -8l-8 8"/>
<path class="axis" d="M427.0 153.9l8 8m0 -8l-8 8"/>
<path class="axis" d="M413.1 143.8l8 8m0 -8l-8 8"/>
<path class="axis" d="M474.8 189.7l8 8m0 -8l-8 8"/>
<path class="axis" d="M400.0 63.2l8 8m0 -8l-8 8"/>
<path class="axis" d="M392.0 122.4l8 8m0 -8l-8 8"/>
<path class="axis" d="M692.2 102.9l8 8m0 -8l-8 8"/>
<path class="axis" d="M653.2 108.8l8 8m0 -8l-8 8"/>
<path class="axis" d="M387.5 151.4l8 8m0 -8l-8 8"/>
<path class="axis" d="M666.8 38.5l8 8m0 -8l-8 8"/>
<path class="axis" d="M397.6 41.5l8 8m0 -8l-8 8"/>
<text x="554" y="20" class="th" text-anchor="middle">HDBSCAN, min_cluster_size = 20</text>
</svg>
<figcaption>Two crescents plus 14 stray points. k-means must assign every point to the nearest center, so it splits both shapes with a straight line. HDBSCAN follows the density, and leaves points it considers noise (crosses) unassigned.</figcaption>
</figure>

```python
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, HDBSCAN
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import silhouette_score

Xb, _ = make_blobs(n_samples=600, centers=4, cluster_std=0.8, random_state=0)
Xb = StandardScaler().fit_transform(Xb)
for k in range(2, 7):
    km = KMeans(n_clusters=k, random_state=0).fit(Xb)
    print(f"k={k}  inertia={km.inertia_:.0f}  silhouette={silhouette_score(Xb, km.labels_):.3f}")

agg = AgglomerativeClustering(n_clusters=4, linkage="ward").fit(Xb)

# Density-based methods recover non-convex shapes where k-means fails.
Xm, _ = make_moons(n_samples=600, noise=0.06, random_state=0)
for name, algo in [("DBSCAN", DBSCAN(eps=0.2, min_samples=5)),
                   ("HDBSCAN", HDBSCAN(min_cluster_size=20, copy=True))]:
    labels = algo.fit_predict(Xm)
    n_clusters = len(set(labels) - {-1})
    print(f"{name}: {n_clusters} clusters, {(labels == -1).sum()} noise points")
```

Always scale features before distance-based clustering, and check the result against domain knowledge. Internal scores such as silhouette favor convex clusters and can rank a meaningless partition above a useful one.

## Dimensionality reduction

Dimensionality reduction maps data to fewer dimensions, either to speed up and regularize a downstream model or to visualize structure.

- **Principal component analysis (PCA)** projects onto the orthogonal directions of maximum variance, the top eigenvectors of the covariance matrix, computed by an SVD of the centered data. It is linear, fast, and invertible up to the discarded variance; `explained_variance_ratio_` shows how many components are needed. Standardize first when features have different units.
- **t-SNE** and **UMAP** are nonlinear methods that preserve local neighborhoods and are used mainly for 2-D and 3-D visualization. Distances between clusters and cluster sizes in their plots are not meaningful, and results depend on hyperparameters (perplexity, `n_neighbors`) and the random seed. Do not cluster on t-SNE output.

## Evaluation and common pitfalls

Most bad tabular results come from evaluation mistakes, not from the choice of algorithm.

- **Keep preprocessing inside the pipeline.** Scaling, imputation, target encoding, and feature selection must be fitted on training folds only. Wrapping them in a `Pipeline` (or `ColumnTransformer`) and cross-validating the whole pipeline prevents leakage; fitting a scaler on all data before splitting does not.
- **Split the way the model will be used.** Use `TimeSeriesSplit` for temporal data, `GroupKFold` when rows from the same user, patient, or device must not appear on both sides, and stratification for imbalanced classes.
- **Tune on validation data, report on untouched test data.** Nested cross-validation, or a final hold-out set that is used once, gives an unbiased estimate after hyperparameter search.
- **Pick metrics that match the decision.** Accuracy is misleading for imbalanced classes; use ROC-AUC or, for rare positives, precision–recall AUC, and choose the decision threshold for the actual cost of errors (`TunedThresholdClassifierCV`). Check calibration (`CalibrationDisplay`) when probabilities are consumed downstream.
- **Search hyperparameters efficiently.** Random search or successive halving (`HalvingRandomSearchCV`) beat an exhaustive grid for more than two or three parameters; Bayesian optimizers such as Optuna help for expensive boosted models.

## Stacking and voting

**Stacking** (stacked generalization) trains several diverse base models, collects their **out-of-fold** predictions, and fits a simple **meta-model** on those predictions to learn how to weight them. Out-of-fold predictions are essential: a meta-model trained on in-sample predictions learns to trust whichever base model overfits most.

```python
from sklearn.ensemble import StackingClassifier

stack = StackingClassifier(
    estimators=[
        ("rf",  RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0)),
        ("hgb", HistGradientBoostingClassifier(random_state=0)),
        ("svm", make_pipeline(StandardScaler(), SVC())),   # decision_function is used
        ("lr",  make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
    ],
    final_estimator=LogisticRegression(),
    cv=5,          # out-of-fold predictions feed the meta-model
    n_jobs=-1,
).fit(Xtr, ytr)
print("Stacked ensemble test accuracy:", stack.score(Xte, yte))
```

A **voting ensemble** (majority vote, or averaged probabilities for soft voting) needs no meta-model. Either kind helps most when the base models are individually strong and make uncorrelated errors; averaging near-identical models gains little.

## Tabular foundation models

Since 2025, pretrained **tabular foundation models** have become a practical alternative, first on small datasets. **TabPFN** (Hollmann et al., *Nature*, 2025) is a transformer pretrained on millions of synthetic datasets drawn from a prior over data-generating processes. It does not train on your data in the usual sense: `fit` stores the training set, and `predict` runs the training rows and test rows through the network together, performing in-context learning in a single forward pass. On datasets of up to about ten thousand rows, the published results showed it matching or beating tuned gradient-boosting ensembles with no hyperparameter search. Later releases (TabPFN-2.5, 3, and 3.5, the current default) extend the supported dataset size.

Later releases raised the size limit: TabPFN-3.5, the default in the open package as of December 2026, accepts up to a million rows. TabPFN-4, released that month, is claimed to handle ten million but is offered only as a hosted service so far.

Three constraints apply in practice. Prediction needs the training set at hand and, beyond a few thousand rows, a GPU. The weights of versions 2.5 to 3.5 are licensed for non-commercial use only, while version 2 is permissive. And most published comparisons come from the developers, so run your own: put the model into the same cross-validation as a tuned booster, and compare accuracy, latency, and cost.

## Choosing an algorithm

```mermaid
flowchart TD
    S["Labeled data?"] -->|no| U["Clustering:<br/>k-means, then HDBSCAN<br/>for irregular shapes"]
    S -->|yes| T["Tabular with<br/>named columns?"]
    T -->|no: images, audio, text| DL["Deep learning or<br/>pretrained embeddings"]
    T -->|yes| B["Baseline:<br/>linear / logistic regression"]
    B --> RF["Random forest"]
    RF --> N["Rows?"]
    N -->|small, or GPU available| P["Also try a tabular<br/>foundation model"]
    N -->|any size| G["Tuned gradient boosting<br/>with early stopping"]
    P --> G
    G --> E["Stack only if the<br/>gain justifies it"]
```

| Algorithm | Best for | Strengths | Watch out for |
|-----------|----------|-----------|---------------|
| Linear / logistic regression | Baselines, linear effects, sparse text features | Fast, convex, interpretable, calibrated | Underfits nonlinear structure without feature engineering |
| Decision tree | Human-readable rules | No scaling, handles interactions and missing values | High variance on its own |
| Random forest | Strong low-effort baseline | Robust, parallel, few knobs, OOB estimate | Large models; weaker than tuned boosting |
| Gradient boosting | Best accuracy on most tabular data | Handles mixed types, missing values, categoricals | Needs early stopping and some tuning |
| SVM | Small-to-medium, high-dimensional data | Maximum-margin generalization; kernels | Poor scaling in $n$; no native probabilities |
| k-NN | Low-dimensional data, similarity search | No training; simple | Slow prediction; curse of dimensionality |
| Tabular foundation model | Small datasets | Strong accuracy without tuning | GPU cost, licensing, slow prediction |

In practice, start with a regularized linear model and a random forest to calibrate expectations, then tune a gradient-boosting model with early stopping, which on most tabular problems is the model to beat. Use SVMs for small high-dimensional problems and k-NN as a sanity check. For unlabeled data, start with k-means and move to HDBSCAN when clusters are irregular or noisy. Move to deep learning when the inputs are high-dimensional and unstructured, or when you need to learn representations from raw signals.

## See also

- [ML Foundations](ml-foundations.html): generalization, optimization, kernels, and Gaussian processes behind these algorithms.
- [Architectures](deep-learning-architectures.html): the models to use when the data is images, audio, or text.
- [Loss Functions](loss-functions.html): the objectives these models minimize.
- [Probability & Statistics](../../math/probability-and-statistics.html): likelihood, estimation, and testing.
- [Model lifecycle in production](../../ai-ml/mlops-production.html): deployment, monitoring, and drift.
