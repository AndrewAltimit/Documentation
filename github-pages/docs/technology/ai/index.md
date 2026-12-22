---
layout: docs
title: AI & Machine Learning
description: "What machine learning is made of: a training signal, a model, a loss, an optimizer, and a test on data the model has not seen."
permalink: /docs/technology/ai/
---

Machine learning replaces a hand-written rule with a parameterized function and a procedure that adjusts the parameters until the function fits examples. A spam filter, a price forecast, a chess engine trained by self-play, and a language model differ in scale and in detail, but all are built from the same five parts. Knowing which part is responsible for a problem is most of the skill.

These pages assume some calculus, linear algebra, and probability. For an introduction without mathematics, read [AI Fundamentals](../ai-fundamentals-simple.html) first.

## What the learner is told

The first question about any learning problem is what feedback is available. It decides which methods are possible and usually what the project costs.

<figure class="fig">
<svg viewBox="0 0 740 392" role="img" aria-label="What the learner is given under four kinds of training signal: labeled points, unlabeled points, a sentence with a hidden word, and an action and reward loop">
<defs><marker id="sg" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10Z"/></marker></defs>
<rect class="box" x="8" y="6" width="354" height="182" rx="6"/>
<text x="22" y="30" class="th">Supervised</text>
<text x="348" y="30" class="t2" text-anchor="end">inputs with the right answer</text>
<rect class="box" x="378" y="6" width="354" height="182" rx="6"/>
<text x="392" y="30" class="th">Unsupervised</text>
<text x="718" y="30" class="t2" text-anchor="end">inputs only</text>
<rect class="box" x="8" y="202" width="354" height="182" rx="6"/>
<text x="22" y="226" class="th">Self-supervised</text>
<text x="348" y="226" class="t2" text-anchor="end">the data hides part of itself</text>
<rect class="box" x="378" y="202" width="354" height="182" rx="6"/>
<text x="392" y="226" class="th">Reinforcement</text>
<text x="718" y="226" class="t2" text-anchor="end">a score for what you did</text>
<circle class="f1" cx="95.84" cy="125" r="4.5"/>
<circle class="f1" cx="174.6" cy="139.2" r="4.5"/>
<circle class="f1" cx="62.19" cy="127.9" r="4.5"/>
<circle class="f1" cx="96.8" cy="130.5" r="4.5"/>
<circle class="f1" cx="63.32" cy="132.1" r="4.5"/>
<circle class="f1" cx="126" cy="154.8" r="4.5"/>
<circle class="f1" cx="128.8" cy="136.7" r="4.5"/>
<circle class="f1" cx="67.23" cy="166.3" r="4.5"/>
<circle class="f1" cx="52.87" cy="146.7" r="4.5"/>
<circle class="f1" cx="106.8" cy="113" r="4.5"/>
<circle class="f1" cx="95.69" cy="116.6" r="4.5"/>
<circle class="f1" cx="130.9" cy="126.1" r="4.5"/>
<circle class="f1" cx="168.4" cy="96.9" r="4.5"/>
<circle class="f1" cx="117.9" cy="112.8" r="4.5"/>
<circle class="f1" cx="144.4" cy="91.99" r="4.5"/>
<circle class="f1" cx="106.3" cy="131.6" r="4.5"/>
<rect class="f2" x="198.53" y="94.749" width="8" height="8"/>
<rect class="f2" x="255.08" y="95.117" width="8" height="8"/>
<rect class="f2" x="281.61" y="61.342" width="8" height="8"/>
<rect class="f2" x="221.87" y="74.543" width="8" height="8"/>
<rect class="f2" x="274.43" y="92.466" width="8" height="8"/>
<rect class="f2" x="224.87" y="67.678" width="8" height="8"/>
<rect class="f2" x="221.87" y="68.068" width="8" height="8"/>
<rect class="f2" x="240.91" y="75.759" width="8" height="8"/>
<rect class="f2" x="318.98" y="69.391" width="8" height="8"/>
<rect class="f2" x="239.18" y="85.796" width="8" height="8"/>
<rect class="f2" x="216.6" y="71.733" width="8" height="8"/>
<rect class="f2" x="249.45" y="91.16" width="8" height="8"/>
<rect class="f2" x="204.26" y="101.31" width="8" height="8"/>
<rect class="f2" x="237.02" y="80.88" width="8" height="8"/>
<rect class="f2" x="277.8" y="89.233" width="8" height="8"/>
<rect class="f2" x="285.01" y="80.944" width="8" height="8"/>
<circle class="head" cx="465.8" cy="125" r="4.5"/>
<circle class="head" cx="544.6" cy="139.2" r="4.5"/>
<circle class="head" cx="432.2" cy="127.9" r="4.5"/>
<circle class="head" cx="466.8" cy="130.5" r="4.5"/>
<circle class="head" cx="433.3" cy="132.1" r="4.5"/>
<circle class="head" cx="496" cy="154.8" r="4.5"/>
<circle class="head" cx="498.8" cy="136.7" r="4.5"/>
<circle class="head" cx="437.2" cy="166.3" r="4.5"/>
<circle class="head" cx="422.9" cy="146.7" r="4.5"/>
<circle class="head" cx="476.8" cy="113" r="4.5"/>
<circle class="head" cx="465.7" cy="116.6" r="4.5"/>
<circle class="head" cx="500.9" cy="126.1" r="4.5"/>
<circle class="head" cx="538.4" cy="96.9" r="4.5"/>
<circle class="head" cx="487.9" cy="112.8" r="4.5"/>
<circle class="head" cx="514.4" cy="91.99" r="4.5"/>
<circle class="head" cx="476.3" cy="131.6" r="4.5"/>
<circle class="head" cx="572.5" cy="98.75" r="4.5"/>
<circle class="head" cx="629.1" cy="99.12" r="4.5"/>
<circle class="head" cx="655.6" cy="65.34" r="4.5"/>
<circle class="head" cx="595.9" cy="78.54" r="4.5"/>
<circle class="head" cx="648.4" cy="96.47" r="4.5"/>
<circle class="head" cx="598.9" cy="71.68" r="4.5"/>
<circle class="head" cx="595.9" cy="72.07" r="4.5"/>
<circle class="head" cx="614.9" cy="79.76" r="4.5"/>
<circle class="head" cx="693" cy="73.39" r="4.5"/>
<circle class="head" cx="613.2" cy="89.8" r="4.5"/>
<circle class="head" cx="590.6" cy="75.73" r="4.5"/>
<circle class="head" cx="623.5" cy="95.16" r="4.5"/>
<circle class="head" cx="578.3" cy="105.3" r="4.5"/>
<circle class="head" cx="611" cy="84.88" r="4.5"/>
<circle class="head" cx="651.8" cy="93.23" r="4.5"/>
<circle class="head" cx="659" cy="84.94" r="4.5"/>
<path class="sa" d="M165 52L225 170"/>
<text x="235" y="170" class="t2">learned boundary</text>
<ellipse class="sa dash" cx="484" cy="128" rx="92" ry="48"/><ellipse class="sa dash" cx="623" cy="82" rx="82" ry="40"/>
<text x="716" y="172" class="t2" text-anchor="end">groups it finds</text>
<rect class="box" x="26" y="262" width="38" height="30" rx="4"/>
<text x="45" y="282" text-anchor="middle">The</text>
<rect class="box" x="70" y="262" width="64" height="30" rx="4"/>
<text x="102" y="282" text-anchor="middle">capital</text>
<rect class="box" x="140" y="262" width="32" height="30" rx="4"/>
<text x="156" y="282" text-anchor="middle">of</text>
<rect class="box" x="178" y="262" width="60" height="30" rx="4"/>
<text x="208" y="282" text-anchor="middle">France</text>
<rect class="box" x="244" y="262" width="30" height="30" rx="4"/>
<text x="259" y="282" text-anchor="middle">is</text>
<rect class="hot" x="280" y="262" width="52" height="30" rx="4"/>
<text x="306" y="282" class="th" text-anchor="middle">?</text>
<path class="edge" d="M302 296V322" marker-end="url(#sg)"/>
<text x="302" y="340" class="th" text-anchor="middle">Paris</text>
<text x="352" y="358" class="t2" text-anchor="end">the text already had it</text>
<text x="26" y="322" class="t2">Hide a piece, predict it, and</text>
<text x="26" y="340" class="t2">check against the original.</text>
<rect class="w1" x="396" y="268" width="100" height="44" rx="5"/>
<text x="446" y="295" class="th" text-anchor="middle">Agent</text>
<rect class="w3" x="610" y="268" width="104" height="44" rx="5"/>
<text x="662" y="295" class="th" text-anchor="middle">Environment</text>
<path class="edge" d="M446 266C470 236 636 236 660 266" marker-end="url(#sg)"/>
<text x="553" y="262" class="t2" text-anchor="middle">action</text>
<path class="edge" d="M660 314C636 346 470 346 446 314" marker-end="url(#sg)"/>
<text x="553" y="328" class="t2" text-anchor="middle">new state, reward</text>
<text x="553" y="372" class="t2" text-anchor="middle">No one says which action was right, only how well it went.</text>
</svg>
<figcaption>The same learner can be driven by four different signals. They differ in how much each example tells it, and in how much that signal costs to collect.</figcaption>
</figure>

| Signal | What each example says | Typical uses | Read |
|---|---|---|---|
| Supervised | The right output for this input. People often have to supply it | Classification, regression, forecasting | [Core ML Algorithms](core-ml-algorithms.html), [Loss Functions](loss-functions.html) |
| Unsupervised | Nothing beyond the input | Clustering, dimensionality reduction, density estimation | [Clustering](core-ml-algorithms.html#clustering), [Generative Models](generative-models.html) |
| Self-supervised | The right output, taken from the input itself | Pretraining language, vision, and diffusion models | [Pretraining & Scaling](../../llm/pretraining-and-scaling.html), [Generative Models](generative-models.html) |
| Reinforcement | How good the outcome was, often late and noisy | Games, robotics, preference tuning, reasoning models | [Reinforcement Learning](reinforcement-learning.html) |

One system often uses several in turn. A chat model is pretrained by self-supervision, fine-tuned on supervised examples, and finished with reinforcement learning.

## The five parts of a learning system

| Part | House prices | Spam filter | Language model |
|---|---|---|---|
| **Data** | 5,000 past sales | 100,000 labeled emails | Trillions of tokens of text |
| **Model** | Weighted sum of size, age, location | Boosted trees on word counts and sender features | Transformer with billions of weights |
| **Loss** | Squared error in price | Cross-entropy on spam / not spam | Cross-entropy on the next token |
| **Optimizer** | Solve one linear system | Add one tree at a time | AdamW or Muon on small batches |
| **Test** | Error on later sales | Recall at a fixed false-alarm rate | Held-out loss, then task evaluations |

Sizes are illustrative. What matters is how the parts divide the work:

- The **model** decides which functions can be represented at all. A weighted sum cannot express "large houses are worth less per square metre in the suburbs" unless someone adds that feature.
- The **loss** decides which of those functions is preferred. Most losses are negative log-likelihoods under an assumed noise model: squared error assumes Gaussian noise, and cross-entropy assumes categorical labels. Choosing a loss is stating what you believe about the errors.
- The **optimizer** decides which one is found. For convex problems it only affects speed. For neural networks it also affects which of many equally good fits you get, and that affects how well the result generalizes.
- The **data** decides what "good" means, including any bias or gap in how it was collected. It is the most common source of failure.
- The **test** is the only part that measures what you wanted. Fit on the training set is not evidence. A sufficiently flexible model can fit random labels.

For gradient-based models the first four parts meet in one line. With loss $\mathcal{L}$ averaged over a batch of data, parameters $\theta$, and step size $\eta$:

$$\theta_{t+1} = \theta_t - \eta\,\nabla_\theta \mathcal{L}(\theta_t)$$

## Two questions to ask of any result

**Does it hold on new data?** Compare error on the training set with error on data that played no part in training or tuning. High error on both means the model is too weak or the features carry no signal. Low training error with high test error means overfitting. The two call for opposite remedies, so make this comparison before changing anything. [ML Foundations](ml-foundations.html#biasvariance-decomposition) has a figure you can operate that shows both.

**Will new data look like the old?** Every guarantee in learning theory assumes that training and test examples come from the same distribution. Deployed systems break that assumption: customers change, sensors drift, and people adapt to the model itself. A held-out set drawn from the same month cannot reveal it. Splitting by time and monitoring after launch can.

## The pages

| Page | What it answers |
|---|---|
| [ML Foundations](ml-foundations.html) | Why does fitting finite data ever work, and how are parameters found? Generalization, optimization, regularization, kernels, Gaussian processes, variational inference |
| [Core ML Algorithms](core-ml-algorithms.html) | What should I use on a table of data? Linear models, trees, boosting, SVMs, nearest neighbors, clustering |
| [Loss Functions](loss-functions.html) | What exactly is being minimized, and what does that assume? |
| [Reinforcement Learning](reinforcement-learning.html) | How do you learn from consequences instead of answers? |
| [Deep Learning](architectures.html) | How do neural networks work? Leads to architectures, theory, generative models, fine-tuning, and frontier research |

Read the first two in order, whatever your goal. After that, [Loss Functions](loss-functions.html) and [Deep Learning](architectures.html) lead toward neural networks, and [Reinforcement Learning](reinforcement-learning.html) toward agents and post-training. If you want to use a language model instead of training one, go straight to [LLMs & Agents](../../llm/).

## See also

- [Artificial Intelligence](../../artificial-intelligence/): the hub for the whole section, including image generation and production.
- [Optimization](../../math/optimization.html): gradient descent, convexity, and constraints, with a figure that races the optimizers.
- [Probability & Statistics](../../math/probability-and-statistics.html): likelihood, Bayes, and estimation.
- [Mathematics of AI](../../advanced/ai-mathematics/): formal statements and proofs.
