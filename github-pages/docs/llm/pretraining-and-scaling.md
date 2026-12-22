---
layout: docs
title: "LLMs & Agents: Pretraining & Scaling"
description: "Where the training data comes from, how loss falls with size and compute, how a run is spread over thousands of GPUs, and what it costs."
permalink: /docs/llm/pretraining-and-scaling.html
---

Pretraining turns a pile of text and a very large amount of arithmetic into a base model. The important decisions are made before the run starts: which text, cut into which tokens, how large a model, for how many tokens, on what hardware. This page covers each, with a worked budget at the end. The fully open [Olmo 3](https://arxiv.org/abs/2512.13961) and the unusually well documented Llama 3 and DeepSeek models supply the numbers.

## Data

The raw material is mostly the public web, through archives such as Common Crawl. Most of it is unusable: spam, menus, machine-generated filler, and the same page crawled again and again.

<figure class="fig">
<svg viewBox="0 0 720 312" role="img" aria-label="Olmo 3 data pipeline: document counts after each filter and the final mix">
<defs><marker id="fu" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10Z"/></marker></defs>
<text x="158" y="32" text-anchor="end">Crawled pages</text>
<rect class="w3" x="168" y="14" width="300" height="26" rx="2"/>
<text x="476" y="32" class="th">252.6B documents</text>
<text x="184" y="32" class="t2"></text>
<text x="158" y="68" text-anchor="end">After quality filters</text>
<rect class="w3" x="168" y="50" width="45.962" height="26" rx="2"/>
<text x="221.962" y="68" class="th">38.7B documents</text>
<text x="347.962" y="68" class="t2">spam, length, symbols, repetition, non-English</text>
<text x="158" y="104" text-anchor="end">After exact dedup</text>
<rect class="w3" x="168" y="86" width="15.2019" height="26" rx="2"/>
<text x="191.202" y="104" class="th">12.8B documents</text>
<text x="317.202" y="104" class="t2">67% were exact copies of another page</text>
<text x="158" y="140" text-anchor="end">After fuzzy dedup</text>
<rect class="w3" x="168" y="122" width="11.639" height="26" rx="2"/>
<text x="187.639" y="140" class="th">9.8B documents</text>
<text x="313.639" y="140" class="t2">MinHash finds near-copies</text>
<text x="158" y="176" text-anchor="end">After substring dedup</text>
<rect class="w1" x="168" y="158" width="11.5202" height="26" rx="2"/>
<text x="187.52" y="176" class="th">9.7B documents</text>
<text x="313.52" y="176" class="t2">repeated passages cut out</text>
<path class="grid" d="M8 212H712"/>
<text x="8" y="236" class="th">The 5.93T-token training mix</text>
<rect class="w1" x="8" y="248" width="535.482" height="36" rx="2"/>
<text x="275.741" y="271" text-anchor="middle">web 76%</text>
<rect class="w2" x="543.482" y="248" width="95.5794" height="36" rx="2"/>
<text x="591.272" y="271" text-anchor="middle">PDFs 14%</text>
<rect class="w3" x="639.062" y="248" width="48.5615" height="36" rx="2"/>
<text x="663.342" y="271" class="t2" text-anchor="middle">code</text>
<rect class="w4" x="687.623" y="248" width="24.3769" height="36" rx="2"/>
<text x="712" y="304" class="t2" text-anchor="end">code 7%, math, arXiv, wiki 3%</text>
</svg>
<figcaption>The data pipeline of Olmo 3, bars to scale. Of 100 crawled pages about four survive. The surviving pool is then re-weighted by topic and quality: the worst 40% is dropped and the best 5% repeated up to seven times.</figcaption>
</figure>

Each step in the pipeline has a reason:

- **Filtering** starts with cheap rules on length, symbols and repetition, then uses small classifiers trained to recognise text that resembles good reference material. The definition of "good" is a design decision that shapes the model, including which dialects and communities it represents well.
- **Deduplication** saves compute, and it reduces verbatim memorization, which concentrates on text seen many times.
- **Mixing** sets the proportions. Code and mathematics are a few percent of the web but are raised well above that, because they help reasoning generally. Llama 3 used about 50% general text, 25% mathematics and reasoning, 17% code and 8% other languages.
- **Decontamination** removes benchmark questions, so that later evaluations mean something.
- **Synthetic data.** Models rewrite, translate or generate text, especially textbook-style explanations and worked solutions. This works well when the output is checked or grounded in real documents. Training repeatedly on unfiltered model output narrows the distribution and degrades later models.

High-quality text is finite. [Epoch AI estimated](https://epoch.ai/blog/will-we-run-out-of-data-limits-of-llm-scaling-based-on-human-generated-data) the usable stock of public human text at about 300 trillion tokens (90% interval 100 trillion to 1,000 trillion). DeepSeek-V4-Pro was trained on 33 trillion.

## Tokenizers

A model needs a fixed vocabulary. Whole words will not do, since new ones keep appearing. Single bytes work, but make sequences several times longer, and attention cost grows with length. **Byte-pair encoding** (BPE) sits between them. Start with the 256 byte values and repeatedly merge the most frequent adjacent pair into a new token:

{% include lab.html id="bpe-tokenizer" title="Learn a tokenizer from your own text" caption="Press Merge next pair and watch the orange token appear wherever its pair occurred; the middle dot is a space. Common fragments become single tokens within a dozen merges, and an unseen word is spelled from the pieces. Then paste text in another language or some accented letters, which start out as several bytes each." %}

A production tokenizer runs the same algorithm over gigabytes of text for 50,000 to 260,000 merges. The result is frozen before pretraining, and three effects of it last for the life of the model:

- **Uneven cost across languages.** A script that was rare in the tokenizer's training text is cut into fragments. The Hindi sentence बिल्ली चटाई पर बैठी थी। ("the cat was sitting on the mat") takes 37 tokens in GPT-2's tokenizer and 23 in Qwen2.5's. The English takes 7 in both.
- **Digits.** GPT-2 splits 1234567 as 123, 45, 67, so place value depends on where the cuts fall. Qwen gives every digit its own token, and Llama 3 groups digits in threes.
- **Vocabulary size.** Larger vocabularies shorten sequences but enlarge the embedding tables. The trend is upward: 50,257 for GPT-2, 128,256 for Llama 3, 262,144 for Gemma 4.

## The objective

The model is trained to give high probability to each token given those before it. The loss is the average negative log-probability, or **cross-entropy**:

$$\mathcal{L} = -\frac{1}{T}\sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t})$$

<figure class="fig">
<svg viewBox="0 0 720 204" role="img" aria-label="Per-token loss of a small model on one sentence">
<path class="grid" d="M44 150H712"/>
<text x="38" y="154" class="t2" text-anchor="end">0</text>
<path class="grid" d="M44 116H712"/>
<text x="38" y="120" class="t2" text-anchor="end">2</text>
<path class="grid" d="M44 82H712"/>
<text x="38" y="86" class="t2" text-anchor="end">4</text>
<path class="grid" d="M44 48H712"/>
<text x="38" y="52" class="t2" text-anchor="end">6</text>
<text x="44" y="16" class="t2">loss at each token (nats)</text>
<text class="t2" text-anchor="end" transform="translate(68 164) rotate(-40)">Mar</text>
<rect class="f1" x="87" y="106.82" width="32" height="43.18" rx="1"/>
<text x="103" y="101.82" class="t2" text-anchor="middle">2.5</text>
<text class="t2" text-anchor="end" transform="translate(107 164) rotate(-40)">ie</text>
<rect class="f1" x="126" y="86.93" width="32" height="63.07" rx="1"/>
<text x="142" y="81.93" class="t2" text-anchor="middle">3.7</text>
<text class="t2" text-anchor="end" transform="translate(146 164) rotate(-40)">Cur</text>
<rect class="f1" x="165" y="148.98" width="32" height="1.02" rx="1"/>
<text x="181" y="144.83" class="t2" text-anchor="middle">0.0</text>
<text class="t2" text-anchor="end" transform="translate(185 164) rotate(-40)">ie</text>
<rect class="f1" x="204" y="122.8" width="32" height="27.2" rx="1"/>
<text x="220" y="117.8" class="t2" text-anchor="middle">1.6</text>
<text class="t2" text-anchor="end" transform="translate(224 164) rotate(-40)">was</text>
<rect class="f1" x="243" y="127.05" width="32" height="22.95" rx="1"/>
<text x="259" y="122.05" class="t2" text-anchor="middle">1.4</text>
<text class="t2" text-anchor="end" transform="translate(263 164) rotate(-40)">born</text>
<rect class="f1" x="282" y="138.27" width="32" height="11.73" rx="1"/>
<text x="298" y="133.27" class="t2" text-anchor="middle">0.7</text>
<text class="t2" text-anchor="end" transform="translate(302 164) rotate(-40)">in</text>
<rect class="f1" x="321" y="119.4" width="32" height="30.6" rx="1"/>
<text x="337" y="114.4" class="t2" text-anchor="middle">1.8</text>
<text class="t2" text-anchor="end" transform="translate(341 164) rotate(-40)">Warsaw</text>
<rect class="f1" x="360" y="124.84" width="32" height="25.16" rx="1"/>
<text x="376" y="119.84" class="t2" text-anchor="middle">1.5</text>
<text class="t2" text-anchor="end" transform="translate(380 164) rotate(-40)">in</text>
<rect class="f1" x="399" y="146.09" width="32" height="3.91" rx="1"/>
<text x="415" y="141.09" class="t2" text-anchor="middle">0.2</text>
<text class="t2" text-anchor="end" transform="translate(419 164) rotate(-40)">1867</text>
<rect class="f1" x="438" y="122.97" width="32" height="27.03" rx="1"/>
<text x="454" y="117.97" class="t2" text-anchor="middle">1.6</text>
<text class="t2" text-anchor="end" transform="translate(458 164) rotate(-40)">and</text>
<rect class="f2" x="477" y="26.41" width="32" height="123.59" rx="1"/>
<text x="493" y="21.41" class="t2" text-anchor="middle">7.3</text>
<text class="t2" text-anchor="end" transform="translate(497 164) rotate(-40)">won</text>
<rect class="f1" x="516" y="97.3" width="32" height="52.7" rx="1"/>
<text x="532" y="92.3" class="t2" text-anchor="middle">3.1</text>
<text class="t2" text-anchor="end" transform="translate(536 164) rotate(-40)">two</text>
<rect class="f1" x="555" y="147.45" width="32" height="2.55" rx="1"/>
<text x="571" y="142.45" class="t2" text-anchor="middle">0.1</text>
<text class="t2" text-anchor="end" transform="translate(575 164) rotate(-40)">Nobel</text>
<rect class="f1" x="594" y="143.54" width="32" height="6.46" rx="1"/>
<text x="610" y="138.54" class="t2" text-anchor="middle">0.4</text>
<text class="t2" text-anchor="end" transform="translate(614 164) rotate(-40)">Pr</text>
<rect class="f1" x="633" y="148.98" width="32" height="1.02" rx="1"/>
<text x="649" y="145" class="t2" text-anchor="middle">0.0</text>
<text class="t2" text-anchor="end" transform="translate(653 164) rotate(-40)">izes</text>
<rect class="f1" x="672" y="119.74" width="32" height="30.26" rx="1"/>
<text x="688" y="114.74" class="t2" text-anchor="middle">1.8</text>
<text class="t2" text-anchor="end" transform="translate(692 164) rotate(-40)">.</text>
</svg>
<figcaption>Loss is surprise, token by token. Qwen2.5-0.5B expects “ie” after “Cur” and “izes” after “Nobel Pr”, so those cost nothing; “won” was one of many possible continuations and costs 7.3 nats. Training lowers the average of these bars over trillions of tokens. (“1867” is really five tokens, a space and four digits, summed here.)</figcaption>
</figure>

A loss of $\mathcal{L}$ nats means the model is as uncertain, on average, as if choosing evenly among $e^{\mathcal{L}}$ tokens, a quantity called **perplexity**. An untrained model with 128,256 tokens starts at $\ln 128256 = 11.8$ and reaches single digits within minutes. A good model ends near 2 on web text. It cannot reach zero, because text is not fully predictable. Losses are comparable only between models with the same tokenizer and the same test text.

Because of the causal mask, a sequence of 8,192 tokens yields 8,192 predictions from a single pass. This is one reason next-token prediction displaced masked objectives like BERT's, which learn from only the hidden 15%.

### The optimizer

**AdamW** has been the default since GPT-2's time. It keeps running averages of each parameter's gradient and squared gradient, and so gives every parameter its own step size. **Muon** treats each weight matrix as a whole and orthogonalizes its update, so that no single direction dominates. Moonshot's [scaling study](https://arxiv.org/abs/2502.16982) found that it needed about half the compute of AdamW for the same loss. Kimi K2 and DeepSeek-V4 use Muon for most matrices.

The rest of the recipe is conventional. DeepSeek-V4-Pro warms its learning rate up linearly, holds it at $2.0 \times 10^{-4}$, and decays it tenfold along a cosine at the end. Batches reach 94.4 million tokens, and training sequences grow from 4K tokens to 1M over the run.

## Scaling laws

Train many models of different sizes on different amounts of text and the losses fall on a smooth surface. The Chinchilla study ([Hoffmann et al., 2022](https://arxiv.org/abs/2203.15556)) fitted it with

$$L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}$$

for $N$ parameters and $D$ training tokens. The three terms have plain meanings: noise in the text that no model removes, error from a model that is too small, and error from too little data. Training costs about $C = 6ND$ FLOP (2 per parameter for the forward pass, 4 for the backward), so for a fixed budget the two errors trade off.

{% include lab.html id="scaling-laws" title="Spend a compute budget" caption="Drag on the left chart to choose a model size; the budget then fixes the number of training tokens. Too small and the model cannot use the data; too large and it hardly sees any. The curve is flat near its minimum, so a factor of two either way costs little. Then raise the tokens served and watch the best model shrink." %}

### Compute-optimal

At the optimum, a marginal FLOP spent on size helps exactly as much as one spent on data. Since $\alpha$ and $\beta$ are nearly equal, $N$ and $D$ should both grow roughly as $\sqrt{C}$, which gives the rule of thumb of **about 20 tokens per parameter**. For $10^{24}$ FLOP, the fit gives about 96 billion parameters and 1.7 trillion tokens.

This overturned earlier practice. Kaplan et al. (2020) had concluded that extra compute should go mostly into size, and GPT-3 followed that advice with 1.7 tokens per parameter. Chinchilla, at 70 billion parameters, beat DeepMind's own 280-billion-parameter Gopher on a similar budget.

> **Check the constants before you reuse them.** The coefficients printed in the Chinchilla paper disagree with its own headline: at Chinchilla's scale they imply about 60 tokens per parameter, not 20. [Besiroglu et al. (2024)](https://arxiv.org/abs/2404.10102) traced this to the fitting procedure and published corrected values, which the lab uses by default.
{: .warning }

### Inference-aware

Compute-optimal means cheapest to *train*. A deployed model also has to be *run*, at roughly $2N$ FLOP per token. Serving $T$ tokens over its lifetime brings the bill to

$$C_{\text{total}} = 6ND + 2NT$$

Both terms grow with $N$, but only the first buys training data. The more you expect to serve, the smaller the model should be and the longer it should train. With a total budget of $10^{24}$ FLOP:

| Tokens served | Best size | Training tokens | Tokens per parameter | Predicted loss |
|---|---|---|---|---|
| None | 96B | 1.7T | 18 | 1.960 |
| 1 trillion | 71B | 2.0T | 28 | 1.964 |
| 10 trillion | 25B | 3.3T | 130 | 1.989 |

Real models show the same shift:

| Model | Parameters | Training tokens | Tokens per parameter |
|---|---|---|---|
| GPT-3 (2020) | 175B | 0.3T | 1.7 |
| Chinchilla (2022) | 70B | 1.4T | 20 |
| Llama 3.1 405B (2024) | 405B | 15.6T | 39 |
| Llama 3 8B (2024) | 8.0B | 15T | 1,900 |
| Olmo 3 32B (2025) | 32B | 5.5T | 170 |
| DeepSeek-V4-Pro (2026) | 49B active, 1.6T total | 33T | 670 per active, 21 per stored |

### What the curves do not say

- **They predict loss, not abilities.** A skill that needs several steps to be right at once can seem to appear suddenly while loss falls smoothly.
- **The constants belong to one setup.** Better data, a better optimizer or a mixture of experts moves the whole surface. Labs refit on small runs with their own recipe, then extrapolate. Llama 3's fit suggested 402 billion parameters for its budget, and Meta trained 405 billion.
- **Extrapolation is a bet.** The Chinchilla models used under $10^{24}$ FLOP. Applying the formula at $10^{27}$ goes far beyond the data.
- **Pretraining is no longer the only axis.** Reinforcement learning and longer thinking at answer time scale too, with their own curves; see [Post-Training & Reasoning](post-training.html).

## Spreading a run over thousands of GPUs

One GPU cannot do it, for two reasons. **Memory:** training needs the weights, their gradients and two optimizer averages, about 16 bytes per parameter in a common setup. For 405 billion parameters that is 6.5 TB before any activations, or 81 GPUs of 80 GB. **Time:** at a realistic 400 TFLOP/s, $3.8 \times 10^{25}$ FLOP would take one H100 about 3,000 years.

The work can be cut along several axes at once.

<figure class="fig">
<svg viewBox="0 0 720 364" role="img" aria-label="Twenty-four GPUs arranged as two data-parallel replicas of three pipeline stages of four tensor-parallel ranks">
<defs><marker id="pa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10Z"/></marker></defs>
<rect class="box" x="52" y="34" width="318" height="250" rx="6"/>
<text x="211" y="26" class="th" text-anchor="middle">data-parallel replica 1: its own batch</text>
<rect class="w4" x="60" y="50" width="302" height="62" rx="4"/>
<text x="68" y="67" class="t2">pipeline stage 1: layers 1–11</text>
<rect class="w1" x="68" y="75" width="67" height="29" rx="3"/>
<text x="101" y="94" class="t2" text-anchor="middle">GPU 1</text>
<rect class="w1" x="141" y="75" width="67" height="29" rx="3"/>
<text x="174" y="94" class="t2" text-anchor="middle">GPU 2</text>
<rect class="w1" x="214" y="75" width="67" height="29" rx="3"/>
<text x="247" y="94" class="t2" text-anchor="middle">GPU 3</text>
<rect class="w1" x="287" y="75" width="67" height="29" rx="3"/>
<text x="320" y="94" class="t2" text-anchor="middle">GPU 4</text>
<path class="edge" d="M211 112V127" marker-end="url(#pa)"/>
<rect class="w4" x="60" y="128" width="302" height="62" rx="4"/>
<text x="68" y="145" class="t2">pipeline stage 2: layers 12–22</text>
<rect class="w1" x="68" y="153" width="67" height="29" rx="3"/>
<text x="101" y="172" class="t2" text-anchor="middle">GPU 5</text>
<rect class="w1" x="141" y="153" width="67" height="29" rx="3"/>
<text x="174" y="172" class="t2" text-anchor="middle">GPU 6</text>
<rect class="w1" x="214" y="153" width="67" height="29" rx="3"/>
<text x="247" y="172" class="t2" text-anchor="middle">GPU 7</text>
<rect class="w1" x="287" y="153" width="67" height="29" rx="3"/>
<text x="320" y="172" class="t2" text-anchor="middle">GPU 8</text>
<path class="edge" d="M211 190V205" marker-end="url(#pa)"/>
<rect class="w4" x="60" y="206" width="302" height="62" rx="4"/>
<text x="68" y="223" class="t2">pipeline stage 3: layers 23–32</text>
<rect class="w1" x="68" y="231" width="67" height="29" rx="3"/>
<text x="101" y="250" class="t2" text-anchor="middle">GPU 9</text>
<rect class="w1" x="141" y="231" width="67" height="29" rx="3"/>
<text x="174" y="250" class="t2" text-anchor="middle">GPU 10</text>
<rect class="w1" x="214" y="231" width="67" height="29" rx="3"/>
<text x="247" y="250" class="t2" text-anchor="middle">GPU 11</text>
<rect class="w1" x="287" y="231" width="67" height="29" rx="3"/>
<text x="320" y="250" class="t2" text-anchor="middle">GPU 12</text>
<rect class="box" x="392" y="34" width="318" height="250" rx="6"/>
<text x="551" y="26" class="th" text-anchor="middle">data-parallel replica 2: its own batch</text>
<rect class="w4" x="400" y="50" width="302" height="62" rx="4"/>
<text x="408" y="67" class="t2">pipeline stage 1: layers 1–11</text>
<rect class="w1" x="408" y="75" width="67" height="29" rx="3"/>
<text x="441" y="94" class="t2" text-anchor="middle">GPU 13</text>
<rect class="w1" x="481" y="75" width="67" height="29" rx="3"/>
<text x="514" y="94" class="t2" text-anchor="middle">GPU 14</text>
<rect class="w1" x="554" y="75" width="67" height="29" rx="3"/>
<text x="587" y="94" class="t2" text-anchor="middle">GPU 15</text>
<rect class="w1" x="627" y="75" width="67" height="29" rx="3"/>
<text x="660" y="94" class="t2" text-anchor="middle">GPU 16</text>
<path class="edge" d="M551 112V127" marker-end="url(#pa)"/>
<rect class="w4" x="400" y="128" width="302" height="62" rx="4"/>
<text x="408" y="145" class="t2">pipeline stage 2: layers 12–22</text>
<rect class="w1" x="408" y="153" width="67" height="29" rx="3"/>
<text x="441" y="172" class="t2" text-anchor="middle">GPU 17</text>
<rect class="w1" x="481" y="153" width="67" height="29" rx="3"/>
<text x="514" y="172" class="t2" text-anchor="middle">GPU 18</text>
<rect class="w1" x="554" y="153" width="67" height="29" rx="3"/>
<text x="587" y="172" class="t2" text-anchor="middle">GPU 19</text>
<rect class="w1" x="627" y="153" width="67" height="29" rx="3"/>
<text x="660" y="172" class="t2" text-anchor="middle">GPU 20</text>
<path class="edge" d="M551 190V205" marker-end="url(#pa)"/>
<rect class="w4" x="400" y="206" width="302" height="62" rx="4"/>
<text x="408" y="223" class="t2">pipeline stage 3: layers 23–32</text>
<rect class="w1" x="408" y="231" width="67" height="29" rx="3"/>
<text x="441" y="250" class="t2" text-anchor="middle">GPU 21</text>
<rect class="w1" x="481" y="231" width="67" height="29" rx="3"/>
<text x="514" y="250" class="t2" text-anchor="middle">GPU 22</text>
<rect class="w1" x="554" y="231" width="67" height="29" rx="3"/>
<text x="587" y="250" class="t2" text-anchor="middle">GPU 23</text>
<rect class="w1" x="627" y="231" width="67" height="29" rx="3"/>
<text x="660" y="250" class="t2" text-anchor="middle">GPU 24</text>
<text x="8" y="310" class="th">Across a row:</text>
<text x="104" y="310" class="t2">tensor parallel. Each GPU holds a quarter of every matrix. Talks inside every layer, so stays within a node.</text>
<text x="8" y="332" class="th">Down a replica:</text>
<text x="112" y="332" class="t2">pipeline parallel. Activations pass between stages once per micro-batch.</text>
<text x="8" y="354" class="th">Between replicas:</text>
<text x="124" y="354" class="t2">data parallel. Gradients are averaged once per step.</text>
</svg>
<figcaption>A 32-layer model on 24 GPUs: 2 (data) × 3 (pipeline) × 4 (tensor). The arrangement follows bandwidth. The chattiest split goes on the fastest links, and the one that talks once per step spans the building.</figcaption>
</figure>

| Split | What each GPU holds | Communication | Limit |
|---|---|---|---|
| Data | A full copy, a slice of the batch | Average gradients once per step | Batches too large stop helping |
| Sharded data (ZeRO, FSDP) | A shard of weights, gradients and optimizer state | Gather weights before each layer, scatter gradients after | Network bandwidth |
| Tensor | A slice of every matrix | Twice in each layer | Needs very fast links, so 8 GPUs up to one rack |
| Pipeline | A contiguous group of layers | Activations between neighbours | Stages idle while the pipeline fills |
| Context | A segment of a long sequence | Keys and values between segments | Pays off for very long sequences |
| Expert | A subset of the experts | All-to-all token exchange in each MoE layer | Uneven routing |

Llama 3.1 405B used 16,384 GPUs as 8 (tensor) × 16 (pipeline) × 128 (data), then changed to 16 × 16 × 8 for long-context training with segments of the sequence split across GPUs.

**Utilization.** An H100 is rated at 989 TFLOP/s in 16-bit precision. The fraction that ends up in useful model arithmetic is the *model FLOPs utilization* (MFU). Around 40% is good at scale: Llama 3 reported 38 to 43%, and Olmo 3 41 to 43%. Memory traffic, communication and waiting take up the rest.

**Failure is routine.** In a 54-day window on up to 16,384 GPUs, the Llama 3 run was interrupted 466 times, 419 of them unexpectedly, or about once every three hours. More than half of the unexpected ones were GPU faults. Runs at this scale depend on frequent checkpoints, automatic restart, and checks for hardware that silently returns wrong numbers.

## Numerical precision

Halving the bits roughly doubles arithmetic speed and halves memory traffic, so the lowest precision that still converges is the cheapest way to train.

<figure class="fig">
<svg viewBox="0 0 720 228" role="img" aria-label="Bit layouts of FP32, BF16, FP16, FP8 and FP4">
<text x="82" y="54" class="th" text-anchor="end">FP32</text>
<rect class="w4" x="92" y="36" width="11" height="24" rx="1"/>
<rect class="w2" x="104.4" y="36" width="11" height="24" rx="1"/>
<rect class="w2" x="116.8" y="36" width="11" height="24" rx="1"/>
<rect class="w2" x="129.2" y="36" width="11" height="24" rx="1"/>
<rect class="w2" x="141.6" y="36" width="11" height="24" rx="1"/>
<rect class="w2" x="154" y="36" width="11" height="24" rx="1"/>
<rect class="w2" x="166.4" y="36" width="11" height="24" rx="1"/>
<rect class="w2" x="178.8" y="36" width="11" height="24" rx="1"/>
<rect class="w2" x="191.2" y="36" width="11" height="24" rx="1"/>
<rect class="w1" x="203.6" y="36" width="11" height="24" rx="1"/>
<rect class="w1" x="216" y="36" width="11" height="24" rx="1"/>
<rect class="w1" x="228.4" y="36" width="11" height="24" rx="1"/>
<rect class="w1" x="240.8" y="36" width="11" height="24" rx="1"/>
<rect class="w1" x="253.2" y="36" width="11" height="24" rx="1"/>
<rect class="w1" x="265.6" y="36" width="11" height="24" rx="1"/>
<rect class="w1" x="278" y="36" width="11" height="24" rx="1"/>
<rect class="w1" x="290.4" y="36" width="11" height="24" rx="1"/>
<rect class="w1" x="302.8" y="36" width="11" height="24" rx="1"/>
<rect class="w1" x="315.2" y="36" width="11" height="24" rx="1"/>
<rect class="w1" x="327.6" y="36" width="11" height="24" rx="1"/>
<rect class="w1" x="340" y="36" width="11" height="24" rx="1"/>
<rect class="w1" x="352.4" y="36" width="11" height="24" rx="1"/>
<rect class="w1" x="364.8" y="36" width="11" height="24" rx="1"/>
<rect class="w1" x="377.2" y="36" width="11" height="24" rx="1"/>
<rect class="w1" x="389.6" y="36" width="11" height="24" rx="1"/>
<rect class="w1" x="402" y="36" width="11" height="24" rx="1"/>
<rect class="w1" x="414.4" y="36" width="11" height="24" rx="1"/>
<rect class="w1" x="426.8" y="36" width="11" height="24" rx="1"/>
<rect class="w1" x="439.2" y="36" width="11" height="24" rx="1"/>
<rect class="w1" x="451.6" y="36" width="11" height="24" rx="1"/>
<rect class="w1" x="464" y="36" width="11" height="24" rx="1"/>
<rect class="w1" x="476.4" y="36" width="11" height="24" rx="1"/>
<text x="496.8" y="53" class="t2"></text>
<text x="506" y="53" class="t2">±3.4 × 10³⁸</text>
<text x="620" y="53" class="t2">about 7 digits</text>
<text x="82" y="88" class="th" text-anchor="end">BF16</text>
<rect class="w4" x="92" y="70" width="11" height="24" rx="1"/>
<rect class="w2" x="104.4" y="70" width="11" height="24" rx="1"/>
<rect class="w2" x="116.8" y="70" width="11" height="24" rx="1"/>
<rect class="w2" x="129.2" y="70" width="11" height="24" rx="1"/>
<rect class="w2" x="141.6" y="70" width="11" height="24" rx="1"/>
<rect class="w2" x="154" y="70" width="11" height="24" rx="1"/>
<rect class="w2" x="166.4" y="70" width="11" height="24" rx="1"/>
<rect class="w2" x="178.8" y="70" width="11" height="24" rx="1"/>
<rect class="w2" x="191.2" y="70" width="11" height="24" rx="1"/>
<rect class="w1" x="203.6" y="70" width="11" height="24" rx="1"/>
<rect class="w1" x="216" y="70" width="11" height="24" rx="1"/>
<rect class="w1" x="228.4" y="70" width="11" height="24" rx="1"/>
<rect class="w1" x="240.8" y="70" width="11" height="24" rx="1"/>
<rect class="w1" x="253.2" y="70" width="11" height="24" rx="1"/>
<rect class="w1" x="265.6" y="70" width="11" height="24" rx="1"/>
<rect class="w1" x="278" y="70" width="11" height="24" rx="1"/>
<text x="298.4" y="87" class="t2"></text>
<text x="506" y="87" class="t2">±3.4 × 10³⁸</text>
<text x="620" y="87" class="t2">2 to 3 digits</text>
<text x="82" y="122" class="th" text-anchor="end">FP16</text>
<rect class="w4" x="92" y="104" width="11" height="24" rx="1"/>
<rect class="w2" x="104.4" y="104" width="11" height="24" rx="1"/>
<rect class="w2" x="116.8" y="104" width="11" height="24" rx="1"/>
<rect class="w2" x="129.2" y="104" width="11" height="24" rx="1"/>
<rect class="w2" x="141.6" y="104" width="11" height="24" rx="1"/>
<rect class="w2" x="154" y="104" width="11" height="24" rx="1"/>
<rect class="w1" x="166.4" y="104" width="11" height="24" rx="1"/>
<rect class="w1" x="178.8" y="104" width="11" height="24" rx="1"/>
<rect class="w1" x="191.2" y="104" width="11" height="24" rx="1"/>
<rect class="w1" x="203.6" y="104" width="11" height="24" rx="1"/>
<rect class="w1" x="216" y="104" width="11" height="24" rx="1"/>
<rect class="w1" x="228.4" y="104" width="11" height="24" rx="1"/>
<rect class="w1" x="240.8" y="104" width="11" height="24" rx="1"/>
<rect class="w1" x="253.2" y="104" width="11" height="24" rx="1"/>
<rect class="w1" x="265.6" y="104" width="11" height="24" rx="1"/>
<rect class="w1" x="278" y="104" width="11" height="24" rx="1"/>
<text x="298.4" y="121" class="t2"></text>
<text x="506" y="121" class="t2">±65,504</text>
<text x="620" y="121" class="t2">3 to 4 digits</text>
<text x="82" y="156" class="th" text-anchor="end">FP8 E4M3</text>
<rect class="w4" x="92" y="138" width="11" height="24" rx="1"/>
<rect class="w2" x="104.4" y="138" width="11" height="24" rx="1"/>
<rect class="w2" x="116.8" y="138" width="11" height="24" rx="1"/>
<rect class="w2" x="129.2" y="138" width="11" height="24" rx="1"/>
<rect class="w2" x="141.6" y="138" width="11" height="24" rx="1"/>
<rect class="w1" x="154" y="138" width="11" height="24" rx="1"/>
<rect class="w1" x="166.4" y="138" width="11" height="24" rx="1"/>
<rect class="w1" x="178.8" y="138" width="11" height="24" rx="1"/>
<text x="199.2" y="155" class="t2"></text>
<text x="506" y="155" class="t2">±448</text>
<text x="620" y="155" class="t2">1 to 2 digits</text>
<text x="82" y="190" class="th" text-anchor="end">FP4 E2M1</text>
<rect class="w4" x="92" y="172" width="11" height="24" rx="1"/>
<rect class="w2" x="104.4" y="172" width="11" height="24" rx="1"/>
<rect class="w2" x="116.8" y="172" width="11" height="24" rx="1"/>
<rect class="w1" x="129.2" y="172" width="11" height="24" rx="1"/>
<text x="149.6" y="189" class="t2"></text>
<text x="506" y="189" class="t2">±6</text>
<text x="620" y="189" class="t2">16 codes</text>
<text x="92" y="20" class="t2">sign, exponent, mantissa bits</text>
<text x="506" y="20" class="t2">range</text>
<text x="620" y="20" class="t2">precision</text>
<rect class="w4" x="92" y="208" width="12" height="12" rx="1"/>
<text x="109" y="219" class="t2">sign</text>
<rect class="w2" x="152" y="208" width="12" height="12" rx="1"/>
<text x="169" y="219" class="t2">exponent (range)</text>
<rect class="w1" x="282" y="208" width="12" height="12" rx="1"/>
<text x="299" y="219" class="t2">mantissa (precision)</text>
</svg>
<figcaption>Floating-point formats used in training, bits drawn to scale. BF16 gave up precision to keep the range of FP32. FP8 and FP4 have so little range that each small block of numbers carries its own scale factor.</figcaption>
</figure>

Gradients vary over many orders of magnitude, so *range* matters more than *precision*. FP16's narrow range forced early mixed-precision training to rescale the loss to avoid underflow. BF16 removed the problem and became the standard.

- **FP8.** DeepSeek-V3 ran most of its matrix multiplications in FP8 and reported a loss within 0.25% of BF16. The trick is a scale factor for each small tile of a matrix, with sums accumulated in higher precision.
- **FP4.** NVFP4 stores numbers in blocks of 16 with a shared 8-bit scale. NVIDIA pretrained Nemotron 3 Ultra this way on about 20 trillion tokens in 2026, keeping sensitive layers in higher precision. DeepSeek-V4 takes a more cautious route: FP8 in pretraining, then FP4 expert weights introduced with quantization-aware training during post-training.

In all of these, a high-precision master copy of the weights is kept. A single update is often smaller than the gap between adjacent low-precision numbers and would otherwise be rounded away.

## What a run costs

### A worked example

Olmo 3 32B trained on 5.5 trillion tokens. Its measured speed was 1,960 tokens per second per H100.

1. **GPU time at full speed.** $5.5 \times 10^{12} / 1960 = 2.8 \times 10^{9}$ GPU-seconds, or 780,000 GPU-hours.
2. **Actual time.** The run took 9.5 days on 512 GPUs and 35 days on 1,024, which is 977,000 GPU-hours. The 20% difference is restarts and other time not at full speed.
3. **Price.** At the authors' rate of 2 dollars per GPU-hour, about 1.95 million dollars. With mid-training, long-context extension, post-training and evaluation, they put the full 56 days at 2.75 million.
4. **Cross-check.** $6ND = 6 \times 32.2 \times 10^{9} \times 5.5 \times 10^{12} = 1.1 \times 10^{24}$ FLOP. Dividing by 977,000 GPU-hours gives 302 TFLOP/s per GPU, 31% of peak. The reported 41% while running, times 80% uptime, gives 33%, which also counts the attention arithmetic that $6ND$ leaves out.

The price is the soft part. In late 2026, H100 rental indexes ranged from about [\$2.50](https://www.silicondata.com/products/silicon-index/h100) per hour on specialist clouds to a median near [\$3.90](https://aimultiple.com/gpu-index) on demand.

### Published figures

| Model | GPU-hours | At \$2 per hour | Notes |
|---|---|---|---|
| Olmo 3 32B | 0.98M (H100) | \$2.0M | Pretraining only |
| DeepSeek-V3 | 2.79M (H800) | \$5.6M | Official run, post-training included |
| Llama 3.1 405B | 30.84M (H100) | \$62M | From the model card; price is our assumption |

These are the costs of the final run and not of the model. DeepSeek states that its figure excludes earlier research and experiments. Epoch AI [estimates](https://epoch.ai/gradient-updates/r-and-d-vs-training-compute) that final training runs were about 10% of OpenAI's roughly \$5 billion of research compute in 2024, and 12% to 23% at two Chinese labs. Salaries and data come on top.

### The trend

<figure class="fig">
<svg viewBox="0 0 720 326" role="img" aria-label="Training compute of notable language models from 2017 to 2026 on a log scale">
<path class="grid" d="M52 24V300"/>
<text x="52" y="318" class="t2" text-anchor="middle">2017</text>
<path class="grid" d="M118 24V300"/>
<text x="117.6" y="318" class="t2" text-anchor="middle">2018</text>
<path class="grid" d="M183 24V300"/>
<text x="183.2" y="318" class="t2" text-anchor="middle">2019</text>
<path class="grid" d="M249 24V300"/>
<text x="248.8" y="318" class="t2" text-anchor="middle">2020</text>
<path class="grid" d="M314 24V300"/>
<text x="314.4" y="318" class="t2" text-anchor="middle">2021</text>
<path class="grid" d="M380 24V300"/>
<text x="380" y="318" class="t2" text-anchor="middle">2022</text>
<path class="grid" d="M446 24V300"/>
<text x="445.6" y="318" class="t2" text-anchor="middle">2023</text>
<path class="grid" d="M511 24V300"/>
<text x="511.2" y="318" class="t2" text-anchor="middle">2024</text>
<path class="grid" d="M577 24V300"/>
<text x="576.8" y="318" class="t2" text-anchor="middle">2025</text>
<path class="grid" d="M642 24V300"/>
<text x="642.4" y="318" class="t2" text-anchor="middle">2026</text>
<path class="grid" d="M708 24V300"/>
<path class="grid" d="M52 300H708"/>
<text x="46" y="304" class="t2" text-anchor="end">10¹⁸</text>
<path class="grid" d="M52 241H708"/>
<text x="46" y="245.277" class="t2" text-anchor="end">10²⁰</text>
<path class="grid" d="M52 183H708"/>
<text x="46" y="186.553" class="t2" text-anchor="end">10²²</text>
<path class="grid" d="M52 124H708"/>
<text x="46" y="127.83" class="t2" text-anchor="end">10²⁴</text>
<path class="grid" d="M52 65H708"/>
<text x="46" y="69.1064" class="t2" text-anchor="end">10²⁶</text>
<text x="52" y="16" class="t2">training compute (FLOP)</text>
<path class="axis dash" d="M249 146.8L590 40.1"/>
<circle class="f3" cx="692.7" cy="91.7" r="5"/>
<text x="700.678" y="111.725" class="t2" text-anchor="end">Mistral Large 4</text>
<circle class="f2" cx="686.7" cy="36.5" r="5"/>
<text x="679.673" y="28.5337" class="t2" text-anchor="end">GPT-6 Astra</text>
<circle class="w3" cx="678.1" cy="85.6" r="5"/>
<text x="678.076" y="75.6287" class="t2" text-anchor="middle">Kimi K3</text>
<circle class="f3" cx="663.1" cy="94.9" r="5"/>
<text x="655.113" y="99.8539" class="t2" text-anchor="end">DeepSeek-V4-Pro</text>
<circle class="f3" cx="635.1" cy="122.6" r="5"/>
<text x="642.061" y="134.614" class="t2">Olmo 3 32B</text>
<circle class="w2" cx="611.2" cy="44.6" r="5"/>
<text x="604.218" y="36.5834" class="t2" text-anchor="end">Grok 4</text>
<circle class="f2" cx="587.1" cy="48.1" r="5"/>
<text x="579.119" y="48.0829" class="t2" text-anchor="end">GPT-4.5</text>
<circle class="f3" cx="575.6" cy="108.6" r="5"/>
<text x="568.647" y="122.605" class="t2" text-anchor="end">DeepSeek-V3</text>
<circle class="f3" cx="548.1" cy="77.4" r="5"/>
<text x="556.134" y="81.4447" class="t2">Llama 3.1 405B</text>
<circle class="f3" cx="481.6" cy="126.5" r="5"/>
<text x="488.635" y="140.517" class="t2">Llama 2 70B</text>
<circle class="f2" cx="459.2" cy="85.0" r="5"/>
<text x="452.229" y="78.0072" class="t2" text-anchor="end">GPT-4</text>
<circle class="f2" cx="397.1" cy="112.0" r="5"/>
<text x="390.119" y="106.008" class="t2" text-anchor="end">PaLM</text>
<circle class="f2" cx="396.1" cy="130.9" r="5"/>
<text x="403.145" y="143.864" class="t2">Chinchilla</text>
<circle class="f2" cx="275.7" cy="138.6" r="5"/>
<text x="267.699" y="134.601" class="t2" text-anchor="end">GPT-3</text>
<circle class="w3" cx="191.2" cy="203.6" r="5"/>
<text x="199.183" y="208.597" class="t2">GPT-2</text>
<circle class="f3" cx="168.8" cy="227.9" r="5"/>
<text x="176.777" y="232.922" class="t2">BERT</text>
<circle class="f3" cx="145.1" cy="263.4" r="5"/>
<text x="153.113" y="268.445" class="t2">GPT-1</text>
<circle class="f3" cx="81.5" cy="274.4" r="5"/>
<text x="89.49" y="279.436" class="t2">Transformer</text>
<circle class="f3" cx="540" cy="232" r="5"/>
<text x="552" y="236" class="t2">weights released</text>
<circle class="f2" cx="540" cy="252" r="5"/>
<text x="552" y="256" class="t2">closed</text>
<circle class="w2" cx="540" cy="272" r="5"/>
<text x="552" y="276" class="t2">pale: speculative estimate</text>
<text x="312" y="206" class="t2">dashed: 5× per year</text>
</svg>
<figcaption>Training compute of selected language models, from the <a href="https://epoch.ai/data/ai-models">Epoch AI models database</a> (CC BY, downloaded 22 December 2026). Values for closed models are estimates. Since 2025 the open models shown have used roughly 25 to 900 times less compute than the largest closed run.</figcaption>
</figure>

Epoch's [trend data](https://epoch.ai/trends) (November 2026) puts growth in frontier training compute at about 5 times per year since 2020 (90% interval 4 to 6) and growth in cost at about 3.5 times per year. The gap between the two is cheaper computation. The largest run in its database at the time of writing is GPT-6 Astra, estimated at $9.4 \times 10^{26}$ FLOP.

## After pretraining

The result is a base model. Two short stages often follow before post-training. **Mid-training** spends a small number of tokens on the best curated and task-like data (100 billion for Olmo 3, under 2% of the total), with a decaying learning rate. **Context extension** rescales the position encoding and trains on long documents. What happens next is the subject of [Post-Training & Reasoning](post-training.html).

## See also

- [Inside the Transformer](transformer-internals.html): where the parameters and FLOPs counted here come from
- [Post-Training & Reasoning](post-training.html): turning the base model into an assistant
- [Deep Learning Theory](../technology/ai/deep-learning-theory.html): why over-parameterized networks generalize, and how hyperparameters transfer across sizes
- [Information & Coding Theory](../advanced/information-coding-theory/): entropy, cross-entropy and compression
