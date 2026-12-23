---
layout: docs
title: "LLMs & Agents: Inside the Transformer"
description: "What happens between token IDs and next-token probabilities: attention by hand, positions, feed-forward layers, mixture of experts, and where the parameters and compute go."
permalink: /docs/llm/transformer-internals.html
---

After this page you should be able to read a model's `config.json` and say what each number does, how many parameters it implies, and what it costs to run. One model serves as the running example: **Llama 3.1 8B**, a plain design whose every dimension is public. The later sections cover what the largest open models of 2026 do differently.

## The whole machine

A decoder-only transformer turns $n$ token IDs into $n$ probability distributions, one for the token after each position. Between input and output, each token is represented by a vector of $d$ numbers ($d = 4096$ here), and the vectors pass through a stack of identical layers.

<figure class="fig">
<svg viewBox="0 0 720 520" role="img" aria-label="Llama 3.1 8B architecture with the residual stream and one layer expanded">
<defs><marker id="bl" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10Z"/></marker></defs>
<path class="edge" d="M90 14V36" marker-end="url(#bl)"/>
<text x="104" y="24" class="t2">token IDs: n integers</text>
<rect class="w4" x="30" y="38" width="120" height="32" rx="5"/>
<text x="90" y="59" text-anchor="middle">Embedding</text>
<text x="162" y="59" class="t2">128,256 × 4,096 table: one row per token ID</text>
<rect class="box" x="14" y="96" width="620" height="300" rx="5"/>
<text x="620" y="118" class="th" text-anchor="end">one of 32 identical layers</text>
<path class="s1" d="M90 70V430"/>
<text x="26" y="118" class="t2">residual</text>
<text x="26" y="134" class="t2">stream</text>
<path class="edge" d="M90 170H176" marker-end="url(#bl)"/>
<rect class="box" x="180" y="153" width="92" height="34" rx="5"/>
<text x="226" y="175" text-anchor="middle">RMSNorm</text>
<path class="edge" d="M272 170H296" marker-end="url(#bl)"/>
<rect class="w1" x="300" y="136" width="320" height="72" rx="5"/>
<text x="316" y="157" class="th">Attention: moves information between tokens</text>
<text x="316" y="177" class="t2">32 query heads, 8 key/value heads, 128 dims each</text>
<text x="316" y="195" class="t2">RoPE rotates q and k; causal mask</text>
<path class="edge" d="M460 208V232H103" marker-end="url(#bl)"/>
<circle class="box" cx="90" cy="232" r="11"/>
<path class="edge" d="M84 232H96M90 226V238"/>
<path class="edge" d="M90 292H176" marker-end="url(#bl)"/>
<rect class="box" x="180" y="275" width="92" height="34" rx="5"/>
<text x="226" y="297" text-anchor="middle">RMSNorm</text>
<path class="edge" d="M272 292H296" marker-end="url(#bl)"/>
<rect class="w2" x="300" y="258" width="320" height="72" rx="5"/>
<text x="316" y="279" class="th">SwiGLU feed-forward: works on each token alone</text>
<text x="316" y="299" class="t2">expand 4,096 to 14,336 (twice, one is a gate),</text>
<text x="316" y="317" class="t2">multiply, project back to 4,096</text>
<path class="edge" d="M460 330V354H103" marker-end="url(#bl)"/>
<circle class="box" cx="90" cy="354" r="11"/>
<path class="edge" d="M84 354H96M90 348V360"/>
<rect class="box" x="30" y="430" width="120" height="32" rx="5"/>
<text x="90" y="451" text-anchor="middle">RMSNorm</text>
<rect class="w4" x="30" y="480" width="120" height="32" rx="5"/>
<text x="90" y="501" text-anchor="middle">Unembedding</text>
<path class="edge" d="M90 462V478" marker-end="url(#bl)"/>
<text x="162" y="501" class="t2">4,096 → 128,256 logits, then softmax: next-token probabilities</text>
<text x="162" y="451" class="t2">n vectors of 4,096 numbers, all the way down</text>
</svg>
<figcaption>Llama 3.1 8B drawn around its residual stream. Each token owns one 4,096-number vector that runs straight down. Sub-layers read a normalized copy and <em>add</em> their result back, so information written by layer 3 is still available, unmodified in form, to layer 30.</figcaption>
</figure>

$$\mathbf{x} \leftarrow \mathbf{x} + \mathrm{Attn}(\mathrm{Norm}(\mathbf{x})), \qquad \mathbf{x} \leftarrow \mathbf{x} + \mathrm{FFN}(\mathrm{Norm}(\mathbf{x}))$$

The vector being added to is the **residual stream**. It acts as shared memory: a layer cannot overwrite it, only add to it, and any later layer can read what any earlier one wrote. The addition also gives gradients a direct path from the loss to the first layer, which is what makes a stack of 32 or 90 layers trainable.

The division of labour is strict. **Attention is the only place where tokens exchange information.** The feed-forward network (FFN) sees one token at a time and applies the same function to each.

### What changed since 2017

The design above descends from the machine-translation model that introduced the transformer.

<figure class="fig">
<a href="{{ '/images/transformer-architecture.png' | relative_url }}"><img src="{{ '/images/transformer-architecture.png' | relative_url }}" width="420" height="567" loading="lazy" alt="The original transformer. On the left, an encoder block repeated N times: multi-head attention, then a feed-forward layer, each followed by Add and Norm. On the right, a decoder block repeated N times: masked multi-head attention, multi-head attention over the encoder output, then a feed-forward layer, each followed by Add and Norm, ending in a linear layer and softmax. Sinusoidal positional encodings are added to both embeddings and outlined in red."></a>
<figcaption>The 2017 transformer, read from bottom to top. The left stack encodes the source sentence and the right stack writes the translation. Figure 1 of Vaswani et al., <a href="https://arxiv.org/abs/1706.03762">Attention Is All You Need</a>; the red outline is a later addition, marking the positional encodings that most current models have replaced.</figcaption>
</figure>

The skeleton survives: embeddings, alternating attention and feed-forward layers, additions around each, and a softmax at the end. Most of the parts have been exchanged.

| Part | 2017 | Llama 3.1 8B |
|---|---|---|
| Stacks | Encoder and decoder, 6 layers each, joined by cross-attention | One decoder stack, 32 layers |
| Position | Sinusoids added to the embeddings | [RoPE](#position-rope), inside every attention layer |
| Normalization | LayerNorm after each addition | [RMSNorm](#normalization) before each sub-layer |
| Attention | 8 heads, each with its own keys and values | 32 query heads sharing 8 key/value heads ([GQA](#storing-less-per-token)) |
| Feed-forward | ReLU, 512 to 2,048 | [SwiGLU](#the-feed-forward-layer), 4,096 to 14,336 |
| Embedding tables | One matrix shared by both inputs and the output | Separate input and output tables |

In the 2017 diagram the "Add & Norm" boxes sit on the main path. In the modern one normalization has moved into the branches, which leaves the residual stream untouched from top to bottom.

### Tokens and embeddings

Text is split by a tokenizer into IDs from a fixed vocabulary (128,256 entries here; [Pretraining & Scaling](pretraining-and-scaling.html#tokenizers) shows how the vocabulary is learned). The embedding layer is a table with one row of $d$ numbers per ID. Looking up a row is the whole operation.

At the far end, the **unembedding** matrix takes the dot product of the final vector with one row per vocabulary entry. The resulting scores, called logits, become probabilities through a softmax. Small models often reuse the embedding table here (**weight tying**), because for them it is a large share of the parameters. Llama 3.1 8B keeps two separate tables, 13% of its total.

## Attention, computed by hand

Each token's vector is multiplied by three learned matrices to give a **query** (what this token is looking for), a **key** (what it can be found by) and a **value** (what it hands over when found):

$$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}} + M\right)V$$

Here is the entire calculation for three tokens with two-dimensional queries and keys.

<figure class="fig">
<svg viewBox="0 0 720 318" role="img" aria-label="Attention computed on three tokens with small integer matrices">
<defs><marker id="ha" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10Z"/></marker></defs>
<text x="92" y="30" class="th" text-anchor="middle">Q = X W_Q</text>
<text x="42" y="60" class="t2" text-anchor="end">the</text>
<rect class="w1" x="50" y="40" width="40" height="28" rx="2"/>
<text x="70" y="59" text-anchor="middle">2</text>
<rect class="w1" x="92" y="40" width="40" height="28" rx="2"/>
<text x="112" y="59" text-anchor="middle">1</text>
<text x="42" y="90" class="t2" text-anchor="end">cat</text>
<rect class="w1" x="50" y="70" width="40" height="28" rx="2"/>
<text x="70" y="89" text-anchor="middle">0</text>
<rect class="w1" x="92" y="70" width="40" height="28" rx="2"/>
<text x="112" y="89" text-anchor="middle">2</text>
<text x="42" y="120" class="t2" text-anchor="end">sat</text>
<rect class="w1" x="50" y="100" width="40" height="28" rx="2"/>
<text x="70" y="119" text-anchor="middle">2</text>
<rect class="w1" x="92" y="100" width="40" height="28" rx="2"/>
<text x="112" y="119" text-anchor="middle">1</text>
<text x="252" y="30" class="th" text-anchor="middle">K = X W_K</text>
<text x="202" y="60" class="t2" text-anchor="end">the</text>
<rect class="w2" x="210" y="40" width="40" height="28" rx="2"/>
<text x="230" y="59" text-anchor="middle">1</text>
<rect class="w2" x="252" y="40" width="40" height="28" rx="2"/>
<text x="272" y="59" text-anchor="middle">1</text>
<text x="202" y="90" class="t2" text-anchor="end">cat</text>
<rect class="w2" x="210" y="70" width="40" height="28" rx="2"/>
<text x="230" y="89" text-anchor="middle">2</text>
<rect class="w2" x="252" y="70" width="40" height="28" rx="2"/>
<text x="272" y="89" text-anchor="middle">0</text>
<text x="202" y="120" class="t2" text-anchor="end">sat</text>
<rect class="w2" x="210" y="100" width="40" height="28" rx="2"/>
<text x="230" y="119" text-anchor="middle">1</text>
<rect class="w2" x="252" y="100" width="40" height="28" rx="2"/>
<text x="272" y="119" text-anchor="middle">1</text>
<text x="412" y="30" class="th" text-anchor="middle">V = X W_V</text>
<text x="362" y="60" class="t2" text-anchor="end">the</text>
<rect class="w3" x="370" y="40" width="40" height="28" rx="2"/>
<text x="390" y="59" text-anchor="middle">1</text>
<rect class="w3" x="412" y="40" width="40" height="28" rx="2"/>
<text x="432" y="59" text-anchor="middle">1</text>
<text x="362" y="90" class="t2" text-anchor="end">cat</text>
<rect class="w3" x="370" y="70" width="40" height="28" rx="2"/>
<text x="390" y="89" text-anchor="middle">0</text>
<rect class="w3" x="412" y="70" width="40" height="28" rx="2"/>
<text x="432" y="89" text-anchor="middle">4</text>
<text x="362" y="120" class="t2" text-anchor="end">sat</text>
<rect class="w3" x="370" y="100" width="40" height="28" rx="2"/>
<text x="390" y="119" text-anchor="middle">1</text>
<rect class="w3" x="412" y="100" width="40" height="28" rx="2"/>
<text x="432" y="119" text-anchor="middle">2</text>
<text x="476" y="62" class="t2">d_k = 2, so the scale is</text>
<text x="476" y="82" class="t2">1/√2 = 0.707</text>
<text x="476" y="102" class="t2">X and the W matrices are</text>
<text x="476" y="122" class="t2">in the listing below.</text>
<text x="110" y="180" class="th" text-anchor="middle">Q Kᵀ</text>
<text x="42" y="210" class="t2" text-anchor="end">the</text>
<rect class="box" x="50" y="190" width="38" height="28" rx="2"/>
<text x="69" y="209" text-anchor="middle">3</text>
<rect class="box" x="90" y="190" width="38" height="28" rx="2"/>
<text x="109" y="209" text-anchor="middle">4</text>
<rect class="box" x="130" y="190" width="38" height="28" rx="2"/>
<text x="149" y="209" text-anchor="middle">3</text>
<text x="42" y="240" class="t2" text-anchor="end">cat</text>
<rect class="box" x="50" y="220" width="38" height="28" rx="2"/>
<text x="69" y="239" text-anchor="middle">2</text>
<rect class="box" x="90" y="220" width="38" height="28" rx="2"/>
<text x="109" y="239" text-anchor="middle">0</text>
<rect class="box" x="130" y="220" width="38" height="28" rx="2"/>
<text x="149" y="239" text-anchor="middle">2</text>
<text x="42" y="270" class="t2" text-anchor="end">sat</text>
<rect class="box" x="50" y="250" width="38" height="28" rx="2"/>
<text x="69" y="269" text-anchor="middle">3</text>
<rect class="box" x="90" y="250" width="38" height="28" rx="2"/>
<text x="109" y="269" text-anchor="middle">4</text>
<rect class="box" x="130" y="250" width="38" height="28" rx="2"/>
<text x="149" y="269" text-anchor="middle">3</text>
<text x="291" y="180" class="th" text-anchor="middle">÷ √2, then mask</text>
<rect class="box" x="222" y="190" width="44" height="28" rx="2"/>
<text x="244" y="209" text-anchor="middle">2.12</text>
<rect class="box" x="268" y="190" width="44" height="28" rx="2"/>
<text x="290" y="209" text-anchor="middle">−∞</text>
<rect class="box" x="314" y="190" width="44" height="28" rx="2"/>
<text x="336" y="209" text-anchor="middle">−∞</text>
<rect class="box" x="222" y="220" width="44" height="28" rx="2"/>
<text x="244" y="239" text-anchor="middle">1.41</text>
<rect class="box" x="268" y="220" width="44" height="28" rx="2"/>
<text x="290" y="239" text-anchor="middle">0.00</text>
<rect class="box" x="314" y="220" width="44" height="28" rx="2"/>
<text x="336" y="239" text-anchor="middle">−∞</text>
<rect class="box" x="222" y="250" width="44" height="28" rx="2"/>
<text x="244" y="269" text-anchor="middle">2.12</text>
<rect class="box" x="268" y="250" width="44" height="28" rx="2"/>
<text x="290" y="269" text-anchor="middle">2.83</text>
<rect class="box" x="314" y="250" width="44" height="28" rx="2"/>
<text x="336" y="269" text-anchor="middle">2.12</text>
<text x="481" y="180" class="th" text-anchor="middle">softmax by row</text>
<rect class="box" x="412" y="190" width="44" height="28" rx="2"/>
<text x="434" y="209" text-anchor="middle">1.00</text>
<rect class="box" x="458" y="190" width="44" height="28" rx="2"/>
<text x="480" y="209" text-anchor="middle">0.00</text>
<rect class="box" x="504" y="190" width="44" height="28" rx="2"/>
<text x="526" y="209" text-anchor="middle">0.00</text>
<rect class="box" x="412" y="220" width="44" height="28" rx="2"/>
<text x="434" y="239" text-anchor="middle">0.80</text>
<rect class="box" x="458" y="220" width="44" height="28" rx="2"/>
<text x="480" y="239" text-anchor="middle">0.20</text>
<rect class="box" x="504" y="220" width="44" height="28" rx="2"/>
<text x="526" y="239" text-anchor="middle">0.00</text>
<rect class="w1" x="412" y="250" width="44" height="28" rx="2"/>
<text x="434" y="269" text-anchor="middle">0.25</text>
<rect class="w1" x="458" y="250" width="44" height="28" rx="2"/>
<text x="480" y="269" text-anchor="middle">0.50</text>
<rect class="w1" x="504" y="250" width="44" height="28" rx="2"/>
<text x="526" y="269" text-anchor="middle">0.25</text>
<text x="654" y="180" class="th" text-anchor="middle">× V = output</text>
<rect class="box" x="604" y="190" width="48" height="28" rx="2"/>
<text x="628" y="209" text-anchor="middle">1.00</text>
<rect class="box" x="654" y="190" width="48" height="28" rx="2"/>
<text x="678" y="209" text-anchor="middle">1.00</text>
<rect class="box" x="604" y="220" width="48" height="28" rx="2"/>
<text x="628" y="239" text-anchor="middle">0.80</text>
<rect class="box" x="654" y="220" width="48" height="28" rx="2"/>
<text x="678" y="239" text-anchor="middle">1.59</text>
<rect class="hot" x="604" y="250" width="48" height="28" rx="2"/>
<text x="628" y="269" text-anchor="middle">0.50</text>
<rect class="hot" x="654" y="250" width="48" height="28" rx="2"/>
<text x="678" y="269" text-anchor="middle">2.76</text>
<path class="edge" d="M174 234H216" marker-end="url(#ha)"/>
<path class="edge" d="M364 234H406" marker-end="url(#ha)"/>
<path class="edge" d="M554 234H598" marker-end="url(#ha)"/>
<text x="50" y="306" class="t2">Row “sat”: scores 3, 4, 3 become weights 0.25, 0.50, 0.25, so its output is 0.25·(1, 1) + 0.50·(0, 4) + 0.25·(1, 2) = (0.50, 2.76).</text>
</svg>
<figcaption>Every step of one causal attention head on three tokens. Follow the bottom row: “sat” asks a question whose best match is the key of “cat”, so half of what it receives is the value of “cat”. The first row can only look at itself.</figcaption>
</figure>

1. **Score.** $QK^\top$ is a dot product of every query with every key. The query of "sat" is $(2, 1)$ and the key of "cat" is $(2, 0)$, so the score is 4.
2. **Scale and mask.** Divide by $\sqrt{d_k}$, then set the entries for later tokens to $-\infty$. With this causal mask, position $t$ depends only on positions up to $t$, so one pass over a text yields a valid training example at every position.
3. **Normalize.** Softmax along each row turns scores into weights that sum to 1.
4. **Mix.** Each output is the weighted average of the value vectors.

The scale factor is there because the dot product of two $d_k$-dimensional vectors with independent unit-variance entries has variance $d_k$. For $d_k = 128$, unscaled scores would typically differ by more than ten, the softmax would put nearly all its weight on one entry, and its gradient would vanish.

```python
import numpy as np

X = np.array([[1, 0, 1], [0, 2, 0], [1, 1, 0]])          # the, cat, sat
Wq = np.array([[2, 0], [0, 1], [0, 1]])
Wk = np.array([[0, 1], [1, 0], [1, 0]])
Wv = np.array([[1, 0], [0, 2], [0, 1]])

Q, K, V = X @ Wq, X @ Wk, X @ Wv
scores = Q @ K.T / np.sqrt(K.shape[1])
scores[np.triu_indices(3, k=1)] = -np.inf                # causal mask
weights = np.exp(scores - scores.max(1, keepdims=True))
weights /= weights.sum(1, keepdims=True)
print(weights.round(2))       # last row: [0.25 0.5  0.25]
print((weights @ V).round(2)) # last row: [0.5  2.76]
```

The same procedure in motion, on a different example:

<figure class="fig">
<a href="{{ '/images/self-attention.gif' | relative_url }}"><img src="{{ '/images/self-attention.gif' | relative_url }}" width="720" height="395" loading="lazy" alt="Animation of self-attention on three input vectors. Each input produces a key and a value. Then, for one input at a time, its query is multiplied with all three keys to give scores, a softmax turns the scores into weights, the weights multiply the values, and the weighted values are added into an output. The three outputs are (2.0, 7.0, 1.5), (2.0, 8.0, 0.0) and (2.0, 7.8, 0.3)."></a>
<figcaption>One output at a time: scores, softmax, weighted values, sum. It differs from the calculation above in two ways: there is no causal mask, so input 1 also reads inputs 2 and 3, and the scores are not divided by √d<sub>k</sub>. Weights are rounded to one decimal, so the first output reads (2.0, 7.0, 1.5) where the exact result is (1.94, 6.68, 1.60). Animation by Raimi Karim, from <a href="https://web.archive.org/web/20250105191552/https://towardsdatascience.com/illustrated-self-attention-2d627e33b20a">Illustrated: Self-Attention</a> (2019). Select it for full size.</figcaption>
</figure>

### Many heads

One softmax can express one kind of relevance. A layer therefore runs many small attentions in parallel on separate projections and combines them with an output matrix $W_O$. Llama 3.1 8B has 32 heads of 128 dimensions ($32 \times 128 = 4096$). Splitting costs nothing extra: 32 small heads take the same arithmetic as one large one.

What do heads learn? Many resist description, but some have a clear job.

<figure class="fig">
<svg viewBox="0 0 720 352" role="img" aria-label="Measured attention matrices of two GPT-2 heads">
<path class="box" stroke-width="0" d="M66 74h21v21h-21zM66 96.5h21v21h-21zM88.5 96.5h21v21h-21zM66 119h21v21h-21zM88.5 119h21v21h-21zM111 119h21v21h-21zM66 141.5h21v21h-21zM88.5 141.5h21v21h-21zM111 141.5h21v21h-21zM133.5 141.5h21v21h-21zM66 164h21v21h-21zM88.5 164h21v21h-21zM111 164h21v21h-21zM133.5 164h21v21h-21zM156 164h21v21h-21zM66 186.5h21v21h-21zM88.5 186.5h21v21h-21zM111 186.5h21v21h-21zM133.5 186.5h21v21h-21zM156 186.5h21v21h-21zM178.5 186.5h21v21h-21zM66 209h21v21h-21zM88.5 209h21v21h-21zM111 209h21v21h-21zM133.5 209h21v21h-21zM156 209h21v21h-21zM178.5 209h21v21h-21zM201 209h21v21h-21zM66 231.5h21v21h-21zM88.5 231.5h21v21h-21zM111 231.5h21v21h-21zM133.5 231.5h21v21h-21zM156 231.5h21v21h-21zM178.5 231.5h21v21h-21zM201 231.5h21v21h-21zM223.5 231.5h21v21h-21zM66 254h21v21h-21zM88.5 254h21v21h-21zM111 254h21v21h-21zM133.5 254h21v21h-21zM156 254h21v21h-21zM178.5 254h21v21h-21zM201 254h21v21h-21zM223.5 254h21v21h-21zM246 254h21v21h-21zM66 276.5h21v21h-21zM88.5 276.5h21v21h-21zM111 276.5h21v21h-21zM133.5 276.5h21v21h-21zM156 276.5h21v21h-21zM178.5 276.5h21v21h-21zM201 276.5h21v21h-21zM223.5 276.5h21v21h-21zM246 276.5h21v21h-21zM268.5 276.5h21v21h-21zM66 299h21v21h-21zM88.5 299h21v21h-21zM111 299h21v21h-21zM133.5 299h21v21h-21zM156 299h21v21h-21zM178.5 299h21v21h-21zM201 299h21v21h-21zM223.5 299h21v21h-21zM246 299h21v21h-21zM268.5 299h21v21h-21zM291 299h21v21h-21zM66 321.5h21v21h-21zM88.5 321.5h21v21h-21zM111 321.5h21v21h-21zM133.5 321.5h21v21h-21zM156 321.5h21v21h-21zM178.5 321.5h21v21h-21zM201 321.5h21v21h-21zM223.5 321.5h21v21h-21zM246 321.5h21v21h-21zM268.5 321.5h21v21h-21zM291 321.5h21v21h-21zM313.5 321.5h21v21h-21z"/>
<text x="201" y="16" class="th" text-anchor="middle">Layer 4, head 11: previous token</text>
<text x="60" y="89.75" class="t2" text-anchor="end">The</text>
<text class="t2" transform="translate(79.5 69) rotate(-60)">The</text>
<rect class="f1" x="66" y="74" width="21" height="21" opacity="1.00"/>
<text x="60" y="112.25" class="t2" text-anchor="end">animal</text>
<text class="t2" transform="translate(102.0 69) rotate(-60)">animal</text>
<rect class="f1" x="66" y="96.5" width="21" height="21" opacity="1.00"/>
<text x="60" y="134.75" class="t2" text-anchor="end">didn</text>
<text class="t2" transform="translate(124.5 69) rotate(-60)">didn</text>
<rect class="f1" x="88.5" y="119" width="21" height="21" opacity="1.00"/>
<text x="60" y="157.25" class="t2" text-anchor="end">'t</text>
<text class="t2" transform="translate(147.0 69) rotate(-60)">'t</text>
<rect class="f1" x="111" y="141.5" width="21" height="21" opacity="1.00"/>
<text x="60" y="179.75" class="t2" text-anchor="end">cross</text>
<text class="t2" transform="translate(169.5 69) rotate(-60)">cross</text>
<rect class="f1" x="133.5" y="164" width="21" height="21" opacity="1.00"/>
<text x="60" y="202.25" class="t2" text-anchor="end">the</text>
<text class="t2" transform="translate(192.0 69) rotate(-60)">the</text>
<rect class="f1" x="156" y="186.5" width="21" height="21" opacity="1.00"/>
<text x="60" y="224.75" class="t2" text-anchor="end">street</text>
<text class="t2" transform="translate(214.5 69) rotate(-60)">street</text>
<rect class="f1" x="178.5" y="209" width="21" height="21" opacity="1.00"/>
<text x="60" y="247.25" class="t2" text-anchor="end">because</text>
<text class="t2" transform="translate(237.0 69) rotate(-60)">because</text>
<rect class="f1" x="201" y="231.5" width="21" height="21" opacity="1.00"/>
<text x="60" y="269.75" class="t2" text-anchor="end">it</text>
<text class="t2" transform="translate(259.5 69) rotate(-60)">it</text>
<rect class="f1" x="223.5" y="254" width="21" height="21" opacity="1.00"/>
<text x="60" y="292.25" class="t2" text-anchor="end">was</text>
<text class="t2" transform="translate(282.0 69) rotate(-60)">was</text>
<rect class="f1" x="246" y="276.5" width="21" height="21" opacity="1.00"/>
<text x="60" y="314.75" class="t2" text-anchor="end">too</text>
<text class="t2" transform="translate(304.5 69) rotate(-60)">too</text>
<rect class="f1" x="268.5" y="299" width="21" height="21" opacity="1.00"/>
<text x="60" y="337.25" class="t2" text-anchor="end">tired</text>
<text class="t2" transform="translate(327.0 69) rotate(-60)">tired</text>
<rect class="f1" x="291" y="321.5" width="21" height="21" opacity="1.00"/>
<path class="box" stroke-width="0" d="M426 74h21v21h-21zM426 96.5h21v21h-21zM448.5 96.5h21v21h-21zM426 119h21v21h-21zM448.5 119h21v21h-21zM471 119h21v21h-21zM426 141.5h21v21h-21zM448.5 141.5h21v21h-21zM471 141.5h21v21h-21zM493.5 141.5h21v21h-21zM426 164h21v21h-21zM448.5 164h21v21h-21zM471 164h21v21h-21zM493.5 164h21v21h-21zM516 164h21v21h-21zM426 186.5h21v21h-21zM448.5 186.5h21v21h-21zM471 186.5h21v21h-21zM493.5 186.5h21v21h-21zM516 186.5h21v21h-21zM538.5 186.5h21v21h-21zM426 209h21v21h-21zM448.5 209h21v21h-21zM471 209h21v21h-21zM493.5 209h21v21h-21zM516 209h21v21h-21zM538.5 209h21v21h-21zM561 209h21v21h-21zM426 231.5h21v21h-21zM448.5 231.5h21v21h-21zM471 231.5h21v21h-21zM493.5 231.5h21v21h-21zM516 231.5h21v21h-21zM538.5 231.5h21v21h-21zM561 231.5h21v21h-21zM583.5 231.5h21v21h-21zM426 254h21v21h-21zM448.5 254h21v21h-21zM471 254h21v21h-21zM493.5 254h21v21h-21zM516 254h21v21h-21zM538.5 254h21v21h-21zM561 254h21v21h-21zM583.5 254h21v21h-21zM606 254h21v21h-21zM426 276.5h21v21h-21zM448.5 276.5h21v21h-21zM471 276.5h21v21h-21zM493.5 276.5h21v21h-21zM516 276.5h21v21h-21zM538.5 276.5h21v21h-21zM561 276.5h21v21h-21zM583.5 276.5h21v21h-21zM606 276.5h21v21h-21zM628.5 276.5h21v21h-21zM426 299h21v21h-21zM448.5 299h21v21h-21zM471 299h21v21h-21zM493.5 299h21v21h-21zM516 299h21v21h-21zM538.5 299h21v21h-21zM561 299h21v21h-21zM583.5 299h21v21h-21zM606 299h21v21h-21zM628.5 299h21v21h-21zM651 299h21v21h-21zM426 321.5h21v21h-21zM448.5 321.5h21v21h-21zM471 321.5h21v21h-21zM493.5 321.5h21v21h-21zM516 321.5h21v21h-21zM538.5 321.5h21v21h-21zM561 321.5h21v21h-21zM583.5 321.5h21v21h-21zM606 321.5h21v21h-21zM628.5 321.5h21v21h-21zM651 321.5h21v21h-21zM673.5 321.5h21v21h-21z"/>
<text x="561" y="16" class="th" text-anchor="middle">Layer 4, head 3: points to the subject</text>
<text x="420" y="89.75" class="t2" text-anchor="end">The</text>
<text class="t2" transform="translate(439.5 69) rotate(-60)">The</text>
<rect class="f1" x="426" y="74" width="21" height="21" opacity="1.00"/>
<text x="420" y="112.25" class="t2" text-anchor="end">animal</text>
<text class="t2" transform="translate(462.0 69) rotate(-60)">animal</text>
<rect class="f1" x="426" y="96.5" width="21" height="21" opacity="0.90"/>
<rect class="f1" x="448.5" y="96.5" width="21" height="21" opacity="0.10"/>
<text x="420" y="134.75" class="t2" text-anchor="end">didn</text>
<text class="t2" transform="translate(484.5 69) rotate(-60)">didn</text>
<rect class="f1" x="426" y="119" width="21" height="21" opacity="0.10"/>
<rect class="f1" x="448.5" y="119" width="21" height="21" opacity="0.89"/>
<text x="420" y="157.25" class="t2" text-anchor="end">'t</text>
<text class="t2" transform="translate(507.0 69) rotate(-60)">'t</text>
<rect class="f1" x="426" y="141.5" width="21" height="21" opacity="0.16"/>
<rect class="f1" x="448.5" y="141.5" width="21" height="21" opacity="0.80"/>
<rect class="f1" x="471" y="141.5" width="21" height="21" opacity="0.04"/>
<text x="420" y="179.75" class="t2" text-anchor="end">cross</text>
<text class="t2" transform="translate(529.5 69) rotate(-60)">cross</text>
<rect class="f1" x="426" y="164" width="21" height="21" opacity="0.09"/>
<rect class="f1" x="448.5" y="164" width="21" height="21" opacity="0.87"/>
<rect class="f1" x="471" y="164" width="21" height="21" opacity="0.02"/>
<text x="420" y="202.25" class="t2" text-anchor="end">the</text>
<text class="t2" transform="translate(552.0 69) rotate(-60)">the</text>
<rect class="f1" x="426" y="186.5" width="21" height="21" opacity="0.62"/>
<rect class="f1" x="448.5" y="186.5" width="21" height="21" opacity="0.28"/>
<rect class="f1" x="471" y="186.5" width="21" height="21" opacity="0.02"/>
<rect class="f1" x="516" y="186.5" width="21" height="21" opacity="0.05"/>
<text x="420" y="224.75" class="t2" text-anchor="end">street</text>
<text class="t2" transform="translate(574.5 69) rotate(-60)">street</text>
<rect class="f1" x="426" y="209" width="21" height="21" opacity="0.59"/>
<rect class="f1" x="448.5" y="209" width="21" height="21" opacity="0.28"/>
<rect class="f1" x="471" y="209" width="21" height="21" opacity="0.03"/>
<rect class="f1" x="516" y="209" width="21" height="21" opacity="0.04"/>
<rect class="f1" x="538.5" y="209" width="21" height="21" opacity="0.03"/>
<text x="420" y="247.25" class="t2" text-anchor="end">because</text>
<text class="t2" transform="translate(597.0 69) rotate(-60)">because</text>
<rect class="f1" x="426" y="231.5" width="21" height="21" opacity="0.13"/>
<rect class="f1" x="448.5" y="231.5" width="21" height="21" opacity="0.20"/>
<rect class="f1" x="471" y="231.5" width="21" height="21" opacity="0.07"/>
<rect class="f1" x="516" y="231.5" width="21" height="21" opacity="0.48"/>
<rect class="f1" x="538.5" y="231.5" width="21" height="21" opacity="0.06"/>
<rect class="f1" x="583.5" y="231.5" width="21" height="21" opacity="0.03"/>
<text x="420" y="269.75" class="t2" text-anchor="end">it</text>
<text class="t2" transform="translate(619.5 69) rotate(-60)">it</text>
<rect class="f1" x="426" y="254" width="21" height="21" opacity="0.08"/>
<rect class="f1" x="448.5" y="254" width="21" height="21" opacity="0.85"/>
<text x="420" y="292.25" class="t2" text-anchor="end">was</text>
<text class="t2" transform="translate(642.0 69) rotate(-60)">was</text>
<rect class="f1" x="426" y="276.5" width="21" height="21" opacity="0.15"/>
<rect class="f1" x="448.5" y="276.5" width="21" height="21" opacity="0.56"/>
<rect class="f1" x="583.5" y="276.5" width="21" height="21" opacity="0.04"/>
<rect class="f1" x="606" y="276.5" width="21" height="21" opacity="0.17"/>
<rect class="f1" x="628.5" y="276.5" width="21" height="21" opacity="0.05"/>
<text x="420" y="314.75" class="t2" text-anchor="end">too</text>
<text class="t2" transform="translate(664.5 69) rotate(-60)">too</text>
<rect class="f1" x="426" y="299" width="21" height="21" opacity="0.29"/>
<rect class="f1" x="448.5" y="299" width="21" height="21" opacity="0.17"/>
<rect class="f1" x="516" y="299" width="21" height="21" opacity="0.02"/>
<rect class="f1" x="583.5" y="299" width="21" height="21" opacity="0.07"/>
<rect class="f1" x="606" y="299" width="21" height="21" opacity="0.21"/>
<rect class="f1" x="628.5" y="299" width="21" height="21" opacity="0.16"/>
<rect class="f1" x="651" y="299" width="21" height="21" opacity="0.05"/>
<text x="420" y="337.25" class="t2" text-anchor="end">tired</text>
<text class="t2" transform="translate(687.0 69) rotate(-60)">tired</text>
<rect class="f1" x="426" y="321.5" width="21" height="21" opacity="0.06"/>
<rect class="f1" x="448.5" y="321.5" width="21" height="21" opacity="0.34"/>
<rect class="f1" x="606" y="321.5" width="21" height="21" opacity="0.47"/>
<rect class="f1" x="628.5" y="321.5" width="21" height="21" opacity="0.06"/>
<rect class="f1" x="673.5" y="321.5" width="21" height="21" opacity="0.03"/>
</svg>
<figcaption>Measured weights from two heads in the same layer of GPT-2 small. Rows are queries, columns are keys, and stronger blue is larger. The upper triangle is empty because of the causal mask. The left head is almost perfectly mechanical. The right one tracks who the sentence is about: “didn’t”, “cross” and “it” all look to “animal”. Rows with nothing to look up, such as “the”, spread to the first token, which many heads use as a parking place.</figcaption>
</figure>

Heads also work in sequence. A previous-token head in one layer writes "the token before me was X" into the stream. A head in a later layer can then search for places where the preceding token matches the current one, and copy what followed. This two-step circuit is an **induction head**. It completes patterns of the form A B ... A → B, and its appearance during training [coincides with](https://arxiv.org/abs/2209.11895) a jump in the ability to learn from examples in the prompt.

The lab below runs the full computation on a sentence of your own. The four heads have hand-set matrices, so that you can see why each score comes out as it does.

{% include lab.html id="attention" title="Attention on your own sentence" caption="Tap a row to select the query token. Its query is compared with every key on the right. Try changing cat to box: the pronoun head loosens, because a box is a less likely thing to be tired. Then turn off the causal mask with head 2 and see slept reach forward to mat. The weights are set by hand, not learned; the arithmetic is the real thing." %}

## Position: RoPE

Without a position signal and mask, attention treats its input as a set: "dog bites man" and "man bites dog" would give each word the same output. Most current models use **rotary position embedding** (RoPE). Split each query and key into pairs of numbers, treat each pair as a point in a plane, and rotate pair $i$ of the token at position $m$ by the angle $m\theta_i$:

$$\theta_i = b^{-2i/d_k}, \qquad \begin{pmatrix} q'_{2i} \\ q'_{2i+1} \end{pmatrix} = \begin{pmatrix} \cos m\theta_i & -\sin m\theta_i \\ \sin m\theta_i & \cos m\theta_i \end{pmatrix}\begin{pmatrix} q_{2i} \\ q_{2i+1} \end{pmatrix}$$

<figure class="fig">
<svg viewBox="0 0 720 268" role="img" aria-label="Rotary position embedding dials for two pairs of positions with the same offset">
<defs><marker id="rp" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10Z"/></marker></defs>
<text x="214" y="20" class="t2" text-anchor="middle">pair 0: 1 rad/token</text>
<circle class="axis" cx="214" cy="78" r="40"/>
<path class="s2" d="M214 78L174.4 72.4"/>
<path class="s1" d="M214 78L208.2 38.4"/>
<path class="edge" d="M199.2 75.9A15 15 0 0 1 211.8 63.2"/>
<circle class="axis" cx="214" cy="186" r="40"/>
<path class="s2" d="M214 186L182.7 161.1"/>
<path class="s1" d="M214 186L229.0 148.9"/>
<path class="edge" d="M202.3 176.7A15 15 0 0 1 219.6 172.1"/>
<text x="354" y="20" class="t2" text-anchor="middle">pair 8: 0.316 rad/token</text>
<circle class="axis" cx="354" cy="78" r="40"/>
<path class="s2" d="M354 78L377.3 45.5"/>
<path class="s1" d="M354 78L321.3 55.0"/>
<path class="edge" d="M362.7 65.8A15 15 0 0 0 341.7 69.4"/>
<circle class="axis" cx="354" cy="186" r="40"/>
<path class="s2" d="M354 186L370.1 149.4"/>
<path class="s1" d="M354 186L317.2 170.2"/>
<path class="edge" d="M360.1 172.3A15 15 0 0 0 340.2 180.1"/>
<text x="494" y="20" class="t2" text-anchor="middle">pair 16: 0.1 rad/token</text>
<circle class="axis" cx="494" cy="78" r="40"/>
<path class="s2" d="M494 78L532.2 66.2"/>
<path class="s1" d="M494 78L521.9 49.3"/>
<path class="edge" d="M508.3 73.6A15 15 0 0 0 504.5 67.2"/>
<circle class="axis" cx="494" cy="186" r="40"/>
<path class="s2" d="M494 186L468.4 216.7"/>
<path class="s1" d="M494 186L486.2 225.2"/>
<path class="edge" d="M484.4 197.5A15 15 0 0 0 491.1 200.7"/>
<text x="634" y="20" class="t2" text-anchor="middle">pair 24: 0.0316 rad/token</text>
<circle class="axis" cx="634" cy="78" r="40"/>
<path class="s2" d="M634 78L673.8 74.2"/>
<path class="s1" d="M634 78L672.7 68.0"/>
<path class="edge" d="M648.9 76.6A15 15 0 0 0 648.5 74.2"/>
<circle class="axis" cx="634" cy="186" r="40"/>
<path class="s2" d="M634 186L594.3 190.6"/>
<path class="s1" d="M634 186L595.5 196.8"/>
<path class="edge" d="M619.1 187.7A15 15 0 0 0 619.6 190.1"/>
<text x="8" y="68">query at 8</text>
<text x="8" y="88">key at 3</text>
<text x="8" y="108" class="t2">offset 5</text>
<text x="8" y="176">query at 108</text>
<text x="8" y="196">key at 103</text>
<text x="8" y="216" class="t2">offset 5</text>
<text x="8" y="254" class="t2">Blue: query direction. Orange: key direction. The arc is the angle between them, which is all the dot product sees.</text>
</svg>
<figcaption>RoPE as clock hands (base 10,000, 128-dimensional heads; query and key start out aligned). Moving both tokens 100 positions later turns every hand, but the angle between the hands stays the same in every pair. Fast pairs resolve neighbours. The slowest pair, not shown, takes about 54,000 tokens to come full circle, so it separates distant positions.</figcaption>
</figure>

A dot product depends on the angle between two vectors, and rotating both by the same extra amount does not change it. The score therefore depends on the distance $m - n$ and not on the absolute positions, with nothing added to the residual stream and no parameters.

The base $b$ sets the range of speeds. The original paper used 10,000. Llama 3 uses 500,000, which slows the slowest pairs so that they stay unambiguous over longer texts. Extending a trained model to longer contexts is mostly a matter of rescaling these frequencies (position interpolation, YaRN) and then training briefly on long documents. The `rope_scaling` entry in a config records what was done. Some recent designs rotate only part of each head, or leave out rotation in some layers.

## Normalization

Each sub-layer reads a normalized copy of the stream. **RMSNorm** divides a vector by its root-mean-square and multiplies by a learned gain per dimension:

$$\mathrm{RMSNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\sqrt{\frac{1}{d}\sum_j x_j^2 + \epsilon}} \odot \mathbf{g}$$

It drops the mean subtraction and bias of the older LayerNorm with no loss in quality. Placement matters more. The 2017 design normalized *after* each addition, which puts a normalization in the residual path and makes deep stacks hard to train. Normalizing the *input* of each sub-layer (**pre-norm**) leaves the path clear.

Many models also normalize queries and keys before their dot product (**QK-norm**, used by Qwen3 among others). This bounds the attention scores, which can otherwise grow during long runs until training diverges.

## The feed-forward layer

The original FFN was two matrices with a ReLU between them. Current models use **SwiGLU**, which has three:

$$\mathrm{FFN}(\mathbf{x}) = W_{\text{down}}\left(\mathrm{SiLU}(W_{\text{gate}}\,\mathbf{x}) \odot W_{\text{up}}\,\mathbf{x}\right), \qquad \mathrm{SiLU}(z) = \frac{z}{1 + e^{-z}}$$

One projection proposes 14,336 features and the other decides how much of each to let through. The input can thus scale its own features, a multiplication that a plain ReLU network can only approximate.

A useful reading is that each hidden unit is a key-value pair: a row of the input matrices detects a pattern in the stream, and the matching column of $W_{\text{down}}$ is what gets written when the pattern is present. Editing and probing experiments locate much of a model's factual recall in these layers.

### Mixture of experts

Wider FFNs hold more knowledge but cost more for every token, including tokens that need none of it. A **mixture of experts** (MoE) replaces the one FFN with many smaller ones and a router that picks a few per token:

<figure class="fig">
<svg viewBox="0 0 720 236" role="img" aria-label="A router choosing two of eight experts for one token">
<defs><marker id="mo" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10Z"/></marker></defs>
<rect class="w4" x="8" y="96" width="96" height="40" rx="5"/>
<text x="56" y="121" text-anchor="middle">token x</text>
<path class="edge" d="M104 116H140" marker-end="url(#mo)"/>
<rect class="box" x="144" y="92" width="92" height="48" rx="5"/>
<text x="190" y="113" class="th" text-anchor="middle">router</text>
<text x="190" y="130" class="t2" text-anchor="middle">W_r x</text>
<text x="262" y="27" class="t2">0.03</text>
<rect class="w2" x="296" y="14" width="3.3" height="16" rx="2"/>
<rect class="box" x="400" y="12" width="100" height="22" rx="3"/>
<text x="450" y="27" class="t2" text-anchor="middle">expert 1</text>
<text x="262" y="54" class="t2">0.41</text>
<rect class="f2" x="296" y="41" width="45.1" height="16" rx="2"/>
<rect class="hot" x="400" y="39" width="100" height="22" rx="3"/>
<text x="450" y="54" text-anchor="middle">expert 2</text>
<path class="edge" d="M346 50H396" marker-end="url(#mo)"/>
<path class="edge" d="M500 50H540V104H568" marker-end="url(#mo)"/>
<text x="262" y="81" class="t2">0.05</text>
<rect class="w2" x="296" y="68" width="5.5" height="16" rx="2"/>
<rect class="box" x="400" y="66" width="100" height="22" rx="3"/>
<text x="450" y="81" class="t2" text-anchor="middle">expert 3</text>
<text x="262" y="108" class="t2">0.02</text>
<rect class="w2" x="296" y="95" width="2.2" height="16" rx="2"/>
<rect class="box" x="400" y="93" width="100" height="22" rx="3"/>
<text x="450" y="108" class="t2" text-anchor="middle">expert 4</text>
<text x="262" y="135" class="t2">0.27</text>
<rect class="f2" x="296" y="122" width="29.7" height="16" rx="2"/>
<rect class="hot" x="400" y="120" width="100" height="22" rx="3"/>
<text x="450" y="135" text-anchor="middle">expert 5</text>
<path class="edge" d="M346 131H396" marker-end="url(#mo)"/>
<path class="edge" d="M500 131H540V126H568" marker-end="url(#mo)"/>
<text x="262" y="162" class="t2">0.08</text>
<rect class="w2" x="296" y="149" width="8.8" height="16" rx="2"/>
<rect class="box" x="400" y="147" width="100" height="22" rx="3"/>
<text x="450" y="162" class="t2" text-anchor="middle">expert 6</text>
<text x="262" y="189" class="t2">0.10</text>
<rect class="w2" x="296" y="176" width="11" height="16" rx="2"/>
<rect class="box" x="400" y="174" width="100" height="22" rx="3"/>
<text x="450" y="189" class="t2" text-anchor="middle">expert 7</text>
<text x="262" y="216" class="t2">0.04</text>
<rect class="w2" x="296" y="203" width="4.4" height="16" rx="2"/>
<rect class="box" x="400" y="201" width="100" height="22" rx="3"/>
<text x="450" y="216" class="t2" text-anchor="middle">expert 8</text>
<rect class="w1" x="572" y="90" width="140" height="50" rx="5"/>
<text x="642" y="111" text-anchor="middle">0.60·E₂ + 0.40·E₅</text>
<text x="642" y="130" class="t2" text-anchor="middle">added to stream</text>
<path class="edge" d="M236 116H256" marker-end="url(#mo)"/>
</svg>
<figcaption>Top-2 routing over eight experts. The two winning scores are renormalized (0.41 and 0.27 become 0.60 and 0.40) and the other six experts do no work for this token. The next token may pick a different pair.</figcaption>
</figure>

Total parameters and compute per token come apart. DeepSeek-V3 stores 671 billion parameters and uses 37.6 billion of them for a given token. The costs are elsewhere:

- **Load balancing.** Left alone, a router tends to favour a few experts, which then get all the training. An auxiliary loss, or a per-expert bias adjusted during training as in DeepSeek-V3, evens out the traffic.
- **Memory.** All the experts must be in fast memory, even though each token touches few.
- **Communication.** Experts live on different GPUs, so tokens have to be shuffled to them and back in every layer.

Most designs keep a **shared expert** that always runs, for common patterns. "Expert" is a loose word here: experts rarely specialize in subjects a person would name.

## Attention variants

During generation each new token needs the keys and values of all earlier ones, so they are kept in a **KV cache**. For long contexts, the size of that cache and the time to read it limit performance more than arithmetic does. Attention variants attack the problem in two ways.

### Storing less per token

<figure class="fig">
<svg viewBox="0 0 720 302" role="img" aria-label="Four ways to share keys and values between query heads, with cache sizes to scale">
<text x="84" y="18" class="th" text-anchor="middle">MHA</text>
<text x="84" y="37" class="t2" text-anchor="middle">every query head has its own</text>
<path class="grid" d="M19 72L19.5 104"/>
<rect class="w1" x="12" y="54" width="14" height="18" rx="2"/>
<path class="grid" d="M37.5 72L38.5 104"/>
<rect class="w1" x="30.5" y="54" width="14" height="18" rx="2"/>
<path class="grid" d="M56 72L57.5 104"/>
<rect class="w1" x="49" y="54" width="14" height="18" rx="2"/>
<path class="grid" d="M74.5 72L76.5 104"/>
<rect class="w1" x="67.5" y="54" width="14" height="18" rx="2"/>
<path class="grid" d="M93 72L95.5 104"/>
<rect class="w1" x="86" y="54" width="14" height="18" rx="2"/>
<path class="grid" d="M111.5 72L114.5 104"/>
<rect class="w1" x="104.5" y="54" width="14" height="18" rx="2"/>
<path class="grid" d="M130 72L133.5 104"/>
<rect class="w1" x="123" y="54" width="14" height="18" rx="2"/>
<path class="grid" d="M148.5 72L152.5 104"/>
<rect class="w1" x="141.5" y="54" width="14" height="18" rx="2"/>
<rect class="w2" x="12" y="104" width="15" height="18" rx="2"/>
<rect class="w2" x="31" y="104" width="15" height="18" rx="2"/>
<rect class="w2" x="50" y="104" width="15" height="18" rx="2"/>
<rect class="w2" x="69" y="104" width="15" height="18" rx="2"/>
<rect class="w2" x="88" y="104" width="15" height="18" rx="2"/>
<rect class="w2" x="107" y="104" width="15" height="18" rx="2"/>
<rect class="w2" x="126" y="104" width="15" height="18" rx="2"/>
<rect class="w2" x="145" y="104" width="15" height="18" rx="2"/>
<text x="84" y="142" class="t2" text-anchor="middle">GPT-3</text>
<text x="262" y="18" class="th" text-anchor="middle">GQA</text>
<text x="262" y="37" class="t2" text-anchor="middle">groups share a pair</text>
<path class="grid" d="M197 72L226 104"/>
<rect class="w1" x="190" y="54" width="14" height="18" rx="2"/>
<path class="grid" d="M215.5 72L226 104"/>
<rect class="w1" x="208.5" y="54" width="14" height="18" rx="2"/>
<path class="grid" d="M234 72L226 104"/>
<rect class="w1" x="227" y="54" width="14" height="18" rx="2"/>
<path class="grid" d="M252.5 72L226 104"/>
<rect class="w1" x="245.5" y="54" width="14" height="18" rx="2"/>
<path class="grid" d="M271 72L302 104"/>
<rect class="w1" x="264" y="54" width="14" height="18" rx="2"/>
<path class="grid" d="M289.5 72L302 104"/>
<rect class="w1" x="282.5" y="54" width="14" height="18" rx="2"/>
<path class="grid" d="M308 72L302 104"/>
<rect class="w1" x="301" y="54" width="14" height="18" rx="2"/>
<path class="grid" d="M326.5 72L302 104"/>
<rect class="w1" x="319.5" y="54" width="14" height="18" rx="2"/>
<rect class="w2" x="190" y="104" width="72" height="18" rx="2"/>
<rect class="w2" x="266" y="104" width="72" height="18" rx="2"/>
<text x="262" y="142" class="t2" text-anchor="middle">Llama 3, Qwen3</text>
<text x="440" y="18" class="th" text-anchor="middle">MQA</text>
<text x="440" y="37" class="t2" text-anchor="middle">all share one pair</text>
<path class="grid" d="M375 72L442 104"/>
<rect class="w1" x="368" y="54" width="14" height="18" rx="2"/>
<path class="grid" d="M393.5 72L442 104"/>
<rect class="w1" x="386.5" y="54" width="14" height="18" rx="2"/>
<path class="grid" d="M412 72L442 104"/>
<rect class="w1" x="405" y="54" width="14" height="18" rx="2"/>
<path class="grid" d="M430.5 72L442 104"/>
<rect class="w1" x="423.5" y="54" width="14" height="18" rx="2"/>
<path class="grid" d="M449 72L442 104"/>
<rect class="w1" x="442" y="54" width="14" height="18" rx="2"/>
<path class="grid" d="M467.5 72L442 104"/>
<rect class="w1" x="460.5" y="54" width="14" height="18" rx="2"/>
<path class="grid" d="M486 72L442 104"/>
<rect class="w1" x="479" y="54" width="14" height="18" rx="2"/>
<path class="grid" d="M504.5 72L442 104"/>
<rect class="w1" x="497.5" y="54" width="14" height="18" rx="2"/>
<rect class="w2" x="368" y="104" width="148" height="18" rx="2"/>
<text x="440" y="142" class="t2" text-anchor="middle">PaLM</text>
<text x="626" y="18" class="th" text-anchor="middle">MLA</text>
<text x="626" y="37" class="t2" text-anchor="middle">store one compressed vector</text>
<rect class="w1" x="552" y="54" width="14" height="18" rx="2"/>
<path class="grid" d="M559 72V80"/>
<rect class="w2 dash" x="552" y="80" width="14" height="14" rx="2"/>
<path class="grid" d="M559 94L626 104"/>
<rect class="w1" x="570.5" y="54" width="14" height="18" rx="2"/>
<path class="grid" d="M577.5 72V80"/>
<rect class="w2 dash" x="570.5" y="80" width="14" height="14" rx="2"/>
<path class="grid" d="M577.5 94L626 104"/>
<rect class="w1" x="589" y="54" width="14" height="18" rx="2"/>
<path class="grid" d="M596 72V80"/>
<rect class="w2 dash" x="589" y="80" width="14" height="14" rx="2"/>
<path class="grid" d="M596 94L626 104"/>
<rect class="w1" x="607.5" y="54" width="14" height="18" rx="2"/>
<path class="grid" d="M614.5 72V80"/>
<rect class="w2 dash" x="607.5" y="80" width="14" height="14" rx="2"/>
<path class="grid" d="M614.5 94L626 104"/>
<rect class="w1" x="626" y="54" width="14" height="18" rx="2"/>
<path class="grid" d="M633 72V80"/>
<rect class="w2 dash" x="626" y="80" width="14" height="14" rx="2"/>
<path class="grid" d="M633 94L626 104"/>
<rect class="w1" x="644.5" y="54" width="14" height="18" rx="2"/>
<path class="grid" d="M651.5 72V80"/>
<rect class="w2 dash" x="644.5" y="80" width="14" height="14" rx="2"/>
<path class="grid" d="M651.5 94L626 104"/>
<rect class="w1" x="663" y="54" width="14" height="18" rx="2"/>
<path class="grid" d="M670 72V80"/>
<rect class="w2 dash" x="663" y="80" width="14" height="14" rx="2"/>
<path class="grid" d="M670 94L626 104"/>
<rect class="w1" x="681.5" y="54" width="14" height="18" rx="2"/>
<path class="grid" d="M688.5 72V80"/>
<rect class="w2 dash" x="681.5" y="80" width="14" height="14" rx="2"/>
<path class="grid" d="M688.5 94L626 104"/>
<rect class="w3" x="590" y="104" width="72" height="18" rx="2"/>
<text x="626" y="142" class="t2" text-anchor="middle">DeepSeek-V3</text>
<text x="8" y="184" class="th">Cache per token per layer, 128 heads of 128 dims (DeepSeek-V3 dimensions), in stored numbers</text>
<text x="136" y="210" class="t2" text-anchor="end">MHA</text>
<rect class="w2" x="144" y="196" width="440" height="18" rx="2"/>
<text x="592" y="210" class="t2">32,768</text>
<text x="136" y="235" class="t2" text-anchor="end">GQA, 4 per group</text>
<rect class="w2" x="144" y="221" width="110" height="18" rx="2"/>
<text x="262" y="235" class="t2">8,192</text>
<text x="136" y="260" class="t2" text-anchor="end">MQA</text>
<rect class="w2" x="144" y="246" width="3.4375" height="18" rx="2"/>
<text x="155.438" y="260" class="t2">256</text>
<text x="136" y="285" class="t2" text-anchor="end">MLA</text>
<rect class="w3" x="144" y="271" width="7.73438" height="18" rx="2"/>
<text x="159.734" y="285" class="t2">576</text>
</svg>
<figcaption>Blue: queries. Orange: keys and values. Green: what MLA stores, from which keys and values are rebuilt (dashed) when needed. Bars are to scale. MLA keeps 57 times fewer numbers than full multi-head attention without forcing heads to share the same keys and values.</figcaption>
</figure>

**Grouped-query attention (GQA)** lets several query heads share one key and value head. Llama 3.1 8B has 32 query and 8 key/value heads, so its cache is a quarter of the full size:

$$2 \times 32\ \text{layers} \times 8\ \text{heads} \times 128\ \text{dims} \times 2\ \text{bytes} = 131{,}072\ \text{bytes} = 128\ \text{KiB per token}$$

At its full context of 131,072 tokens, that is 16 GiB for one conversation, about the size of the model itself.

**Multi-head latent attention (MLA)**, from DeepSeek-V2, stores a single 512-number compressed vector per token, from which every head's keys and values are rebuilt with learned matrices. Rotary positions do not survive compression, so 64 further numbers per token carry a separate, rotated key shared by all heads: 576 in all.

### Looking at fewer tokens

<figure class="fig">
<svg viewBox="0 0 720 240" role="img" aria-label="Which earlier tokens each token reads under four attention patterns">
<text x="88" y="18" class="th" text-anchor="middle">Full</text>
<path class="f1" d="M8 30h7v7h-7zM8 38h7v7h-7zM16 38h7v7h-7zM8 46h7v7h-7zM16 46h7v7h-7zM24 46h7v7h-7zM8 54h7v7h-7zM16 54h7v7h-7zM24 54h7v7h-7zM32 54h7v7h-7zM8 62h7v7h-7zM16 62h7v7h-7zM24 62h7v7h-7zM32 62h7v7h-7zM40 62h7v7h-7zM8 70h7v7h-7zM16 70h7v7h-7zM24 70h7v7h-7zM32 70h7v7h-7zM40 70h7v7h-7zM48 70h7v7h-7zM8 78h7v7h-7zM16 78h7v7h-7zM24 78h7v7h-7zM32 78h7v7h-7zM40 78h7v7h-7zM48 78h7v7h-7zM56 78h7v7h-7zM8 86h7v7h-7zM16 86h7v7h-7zM24 86h7v7h-7zM32 86h7v7h-7zM40 86h7v7h-7zM48 86h7v7h-7zM56 86h7v7h-7zM64 86h7v7h-7zM8 94h7v7h-7zM16 94h7v7h-7zM24 94h7v7h-7zM32 94h7v7h-7zM40 94h7v7h-7zM48 94h7v7h-7zM56 94h7v7h-7zM64 94h7v7h-7zM72 94h7v7h-7zM8 102h7v7h-7zM16 102h7v7h-7zM24 102h7v7h-7zM32 102h7v7h-7zM40 102h7v7h-7zM48 102h7v7h-7zM56 102h7v7h-7zM64 102h7v7h-7zM72 102h7v7h-7zM80 102h7v7h-7zM8 110h7v7h-7zM16 110h7v7h-7zM24 110h7v7h-7zM32 110h7v7h-7zM40 110h7v7h-7zM48 110h7v7h-7zM56 110h7v7h-7zM64 110h7v7h-7zM72 110h7v7h-7zM80 110h7v7h-7zM88 110h7v7h-7zM8 118h7v7h-7zM16 118h7v7h-7zM24 118h7v7h-7zM32 118h7v7h-7zM40 118h7v7h-7zM48 118h7v7h-7zM56 118h7v7h-7zM64 118h7v7h-7zM72 118h7v7h-7zM80 118h7v7h-7zM88 118h7v7h-7zM96 118h7v7h-7zM8 126h7v7h-7zM16 126h7v7h-7zM24 126h7v7h-7zM32 126h7v7h-7zM40 126h7v7h-7zM48 126h7v7h-7zM56 126h7v7h-7zM64 126h7v7h-7zM72 126h7v7h-7zM80 126h7v7h-7zM88 126h7v7h-7zM96 126h7v7h-7zM104 126h7v7h-7zM8 134h7v7h-7zM16 134h7v7h-7zM24 134h7v7h-7zM32 134h7v7h-7zM40 134h7v7h-7zM48 134h7v7h-7zM56 134h7v7h-7zM64 134h7v7h-7zM72 134h7v7h-7zM80 134h7v7h-7zM88 134h7v7h-7zM96 134h7v7h-7zM104 134h7v7h-7zM112 134h7v7h-7zM8 142h7v7h-7zM16 142h7v7h-7zM24 142h7v7h-7zM32 142h7v7h-7zM40 142h7v7h-7zM48 142h7v7h-7zM56 142h7v7h-7zM64 142h7v7h-7zM72 142h7v7h-7zM80 142h7v7h-7zM88 142h7v7h-7zM96 142h7v7h-7zM104 142h7v7h-7zM112 142h7v7h-7zM120 142h7v7h-7zM8 150h7v7h-7zM16 150h7v7h-7zM24 150h7v7h-7zM32 150h7v7h-7zM40 150h7v7h-7zM48 150h7v7h-7zM56 150h7v7h-7zM64 150h7v7h-7zM72 150h7v7h-7zM80 150h7v7h-7zM88 150h7v7h-7zM96 150h7v7h-7zM104 150h7v7h-7zM112 150h7v7h-7zM120 150h7v7h-7zM128 150h7v7h-7zM8 158h7v7h-7zM16 158h7v7h-7zM24 158h7v7h-7zM32 158h7v7h-7zM40 158h7v7h-7zM48 158h7v7h-7zM56 158h7v7h-7zM64 158h7v7h-7zM72 158h7v7h-7zM80 158h7v7h-7zM88 158h7v7h-7zM96 158h7v7h-7zM104 158h7v7h-7zM112 158h7v7h-7zM120 158h7v7h-7zM128 158h7v7h-7zM136 158h7v7h-7zM8 166h7v7h-7zM16 166h7v7h-7zM24 166h7v7h-7zM32 166h7v7h-7zM40 166h7v7h-7zM48 166h7v7h-7zM56 166h7v7h-7zM64 166h7v7h-7zM72 166h7v7h-7zM80 166h7v7h-7zM88 166h7v7h-7zM96 166h7v7h-7zM104 166h7v7h-7zM112 166h7v7h-7zM120 166h7v7h-7zM128 166h7v7h-7zM136 166h7v7h-7zM144 166h7v7h-7zM8 174h7v7h-7zM16 174h7v7h-7zM24 174h7v7h-7zM32 174h7v7h-7zM40 174h7v7h-7zM48 174h7v7h-7zM56 174h7v7h-7zM64 174h7v7h-7zM72 174h7v7h-7zM80 174h7v7h-7zM88 174h7v7h-7zM96 174h7v7h-7zM104 174h7v7h-7zM112 174h7v7h-7zM120 174h7v7h-7zM128 174h7v7h-7zM136 174h7v7h-7zM144 174h7v7h-7zM152 174h7v7h-7zM8 182h7v7h-7zM16 182h7v7h-7zM24 182h7v7h-7zM32 182h7v7h-7zM40 182h7v7h-7zM48 182h7v7h-7zM56 182h7v7h-7zM64 182h7v7h-7zM72 182h7v7h-7zM80 182h7v7h-7zM88 182h7v7h-7zM96 182h7v7h-7zM104 182h7v7h-7zM112 182h7v7h-7zM120 182h7v7h-7zM128 182h7v7h-7zM136 182h7v7h-7zM144 182h7v7h-7zM152 182h7v7h-7zM160 182h7v7h-7z"/>
<text x="88" y="212" class="t2" text-anchor="middle">every earlier token</text>
<text x="88" y="230" class="t2" text-anchor="middle">210 of 210 cells</text>
<text x="268" y="18" class="th" text-anchor="middle">Sliding window</text>
<path class="f1" d="M188 30h7v7h-7zM188 38h7v7h-7zM196 38h7v7h-7zM188 46h7v7h-7zM196 46h7v7h-7zM204 46h7v7h-7zM188 54h7v7h-7zM196 54h7v7h-7zM204 54h7v7h-7zM212 54h7v7h-7zM196 62h7v7h-7zM204 62h7v7h-7zM212 62h7v7h-7zM220 62h7v7h-7zM204 70h7v7h-7zM212 70h7v7h-7zM220 70h7v7h-7zM228 70h7v7h-7zM212 78h7v7h-7zM220 78h7v7h-7zM228 78h7v7h-7zM236 78h7v7h-7zM220 86h7v7h-7zM228 86h7v7h-7zM236 86h7v7h-7zM244 86h7v7h-7zM228 94h7v7h-7zM236 94h7v7h-7zM244 94h7v7h-7zM252 94h7v7h-7zM236 102h7v7h-7zM244 102h7v7h-7zM252 102h7v7h-7zM260 102h7v7h-7zM244 110h7v7h-7zM252 110h7v7h-7zM260 110h7v7h-7zM268 110h7v7h-7zM252 118h7v7h-7zM260 118h7v7h-7zM268 118h7v7h-7zM276 118h7v7h-7zM260 126h7v7h-7zM268 126h7v7h-7zM276 126h7v7h-7zM284 126h7v7h-7zM268 134h7v7h-7zM276 134h7v7h-7zM284 134h7v7h-7zM292 134h7v7h-7zM276 142h7v7h-7zM284 142h7v7h-7zM292 142h7v7h-7zM300 142h7v7h-7zM284 150h7v7h-7zM292 150h7v7h-7zM300 150h7v7h-7zM308 150h7v7h-7zM292 158h7v7h-7zM300 158h7v7h-7zM308 158h7v7h-7zM316 158h7v7h-7zM300 166h7v7h-7zM308 166h7v7h-7zM316 166h7v7h-7zM324 166h7v7h-7zM308 174h7v7h-7zM316 174h7v7h-7zM324 174h7v7h-7zM332 174h7v7h-7zM316 182h7v7h-7zM324 182h7v7h-7zM332 182h7v7h-7zM340 182h7v7h-7z"/>
<path class="box" d="M188 62h7v7h-7zM188 70h7v7h-7zM196 70h7v7h-7zM188 78h7v7h-7zM196 78h7v7h-7zM204 78h7v7h-7zM188 86h7v7h-7zM196 86h7v7h-7zM204 86h7v7h-7zM212 86h7v7h-7zM188 94h7v7h-7zM196 94h7v7h-7zM204 94h7v7h-7zM212 94h7v7h-7zM220 94h7v7h-7zM188 102h7v7h-7zM196 102h7v7h-7zM204 102h7v7h-7zM212 102h7v7h-7zM220 102h7v7h-7zM228 102h7v7h-7zM188 110h7v7h-7zM196 110h7v7h-7zM204 110h7v7h-7zM212 110h7v7h-7zM220 110h7v7h-7zM228 110h7v7h-7zM236 110h7v7h-7zM188 118h7v7h-7zM196 118h7v7h-7zM204 118h7v7h-7zM212 118h7v7h-7zM220 118h7v7h-7zM228 118h7v7h-7zM236 118h7v7h-7zM244 118h7v7h-7zM188 126h7v7h-7zM196 126h7v7h-7zM204 126h7v7h-7zM212 126h7v7h-7zM220 126h7v7h-7zM228 126h7v7h-7zM236 126h7v7h-7zM244 126h7v7h-7zM252 126h7v7h-7zM188 134h7v7h-7zM196 134h7v7h-7zM204 134h7v7h-7zM212 134h7v7h-7zM220 134h7v7h-7zM228 134h7v7h-7zM236 134h7v7h-7zM244 134h7v7h-7zM252 134h7v7h-7zM260 134h7v7h-7zM188 142h7v7h-7zM196 142h7v7h-7zM204 142h7v7h-7zM212 142h7v7h-7zM220 142h7v7h-7zM228 142h7v7h-7zM236 142h7v7h-7zM244 142h7v7h-7zM252 142h7v7h-7zM260 142h7v7h-7zM268 142h7v7h-7zM188 150h7v7h-7zM196 150h7v7h-7zM204 150h7v7h-7zM212 150h7v7h-7zM220 150h7v7h-7zM228 150h7v7h-7zM236 150h7v7h-7zM244 150h7v7h-7zM252 150h7v7h-7zM260 150h7v7h-7zM268 150h7v7h-7zM276 150h7v7h-7zM188 158h7v7h-7zM196 158h7v7h-7zM204 158h7v7h-7zM212 158h7v7h-7zM220 158h7v7h-7zM228 158h7v7h-7zM236 158h7v7h-7zM244 158h7v7h-7zM252 158h7v7h-7zM260 158h7v7h-7zM268 158h7v7h-7zM276 158h7v7h-7zM284 158h7v7h-7zM188 166h7v7h-7zM196 166h7v7h-7zM204 166h7v7h-7zM212 166h7v7h-7zM220 166h7v7h-7zM228 166h7v7h-7zM236 166h7v7h-7zM244 166h7v7h-7zM252 166h7v7h-7zM260 166h7v7h-7zM268 166h7v7h-7zM276 166h7v7h-7zM284 166h7v7h-7zM292 166h7v7h-7zM188 174h7v7h-7zM196 174h7v7h-7zM204 174h7v7h-7zM212 174h7v7h-7zM220 174h7v7h-7zM228 174h7v7h-7zM236 174h7v7h-7zM244 174h7v7h-7zM252 174h7v7h-7zM260 174h7v7h-7zM268 174h7v7h-7zM276 174h7v7h-7zM284 174h7v7h-7zM292 174h7v7h-7zM300 174h7v7h-7zM188 182h7v7h-7zM196 182h7v7h-7zM204 182h7v7h-7zM212 182h7v7h-7zM220 182h7v7h-7zM228 182h7v7h-7zM236 182h7v7h-7zM244 182h7v7h-7zM252 182h7v7h-7zM260 182h7v7h-7zM268 182h7v7h-7zM276 182h7v7h-7zM284 182h7v7h-7zM292 182h7v7h-7zM300 182h7v7h-7zM308 182h7v7h-7z" stroke-width="0"/>
<text x="268" y="212" class="t2" text-anchor="middle">the last 4 tokens</text>
<text x="268" y="230" class="t2" text-anchor="middle">74 of 210 cells</text>
<text x="448" y="18" class="th" text-anchor="middle">Sparse top-k</text>
<path class="f1" d="M368 30h7v7h-7zM368 38h7v7h-7zM376 38h7v7h-7zM368 46h7v7h-7zM376 46h7v7h-7zM384 46h7v7h-7zM368 54h7v7h-7zM376 54h7v7h-7zM384 54h7v7h-7zM392 54h7v7h-7zM368 62h7v7h-7zM384 62h7v7h-7zM392 62h7v7h-7zM400 62h7v7h-7zM368 70h7v7h-7zM376 70h7v7h-7zM384 70h7v7h-7zM408 70h7v7h-7zM384 78h7v7h-7zM400 78h7v7h-7zM416 78h7v7h-7zM376 86h7v7h-7zM400 86h7v7h-7zM416 86h7v7h-7zM424 86h7v7h-7zM376 94h7v7h-7zM400 94h7v7h-7zM432 94h7v7h-7zM368 102h7v7h-7zM400 102h7v7h-7zM432 102h7v7h-7zM440 102h7v7h-7zM384 110h7v7h-7zM392 110h7v7h-7zM400 110h7v7h-7zM448 110h7v7h-7zM400 118h7v7h-7zM408 118h7v7h-7zM448 118h7v7h-7zM456 118h7v7h-7zM376 126h7v7h-7zM408 126h7v7h-7zM440 126h7v7h-7zM464 126h7v7h-7zM416 134h7v7h-7zM432 134h7v7h-7zM448 134h7v7h-7zM472 134h7v7h-7zM384 142h7v7h-7zM392 142h7v7h-7zM480 142h7v7h-7zM376 150h7v7h-7zM400 150h7v7h-7zM488 150h7v7h-7zM368 158h7v7h-7zM440 158h7v7h-7zM480 158h7v7h-7zM496 158h7v7h-7zM416 166h7v7h-7zM440 166h7v7h-7zM504 166h7v7h-7zM440 174h7v7h-7zM472 174h7v7h-7zM512 174h7v7h-7zM408 182h7v7h-7zM472 182h7v7h-7zM480 182h7v7h-7zM520 182h7v7h-7zM368 78h7v7h-7zM416 94h7v7h-7zM448 142h7v7h-7zM440 150h7v7h-7zM376 166h7v7h-7zM400 174h7v7h-7z"/>
<path class="box" d="M376 62h7v7h-7zM392 70h7v7h-7zM400 70h7v7h-7zM376 78h7v7h-7zM392 78h7v7h-7zM408 78h7v7h-7zM368 86h7v7h-7zM384 86h7v7h-7zM392 86h7v7h-7zM408 86h7v7h-7zM368 94h7v7h-7zM384 94h7v7h-7zM392 94h7v7h-7zM408 94h7v7h-7zM424 94h7v7h-7zM376 102h7v7h-7zM384 102h7v7h-7zM392 102h7v7h-7zM408 102h7v7h-7zM416 102h7v7h-7zM424 102h7v7h-7zM368 110h7v7h-7zM376 110h7v7h-7zM408 110h7v7h-7zM416 110h7v7h-7zM424 110h7v7h-7zM432 110h7v7h-7zM440 110h7v7h-7zM368 118h7v7h-7zM376 118h7v7h-7zM384 118h7v7h-7zM392 118h7v7h-7zM416 118h7v7h-7zM424 118h7v7h-7zM432 118h7v7h-7zM440 118h7v7h-7zM368 126h7v7h-7zM384 126h7v7h-7zM392 126h7v7h-7zM400 126h7v7h-7zM416 126h7v7h-7zM424 126h7v7h-7zM432 126h7v7h-7zM448 126h7v7h-7zM456 126h7v7h-7zM368 134h7v7h-7zM376 134h7v7h-7zM384 134h7v7h-7zM392 134h7v7h-7zM400 134h7v7h-7zM408 134h7v7h-7zM424 134h7v7h-7zM440 134h7v7h-7zM456 134h7v7h-7zM464 134h7v7h-7zM368 142h7v7h-7zM376 142h7v7h-7zM400 142h7v7h-7zM408 142h7v7h-7zM416 142h7v7h-7zM424 142h7v7h-7zM432 142h7v7h-7zM440 142h7v7h-7zM456 142h7v7h-7zM464 142h7v7h-7zM472 142h7v7h-7zM368 150h7v7h-7zM384 150h7v7h-7zM392 150h7v7h-7zM408 150h7v7h-7zM416 150h7v7h-7zM424 150h7v7h-7zM432 150h7v7h-7zM448 150h7v7h-7zM456 150h7v7h-7zM464 150h7v7h-7zM472 150h7v7h-7zM480 150h7v7h-7zM376 158h7v7h-7zM384 158h7v7h-7zM392 158h7v7h-7zM400 158h7v7h-7zM408 158h7v7h-7zM416 158h7v7h-7zM424 158h7v7h-7zM432 158h7v7h-7zM448 158h7v7h-7zM456 158h7v7h-7zM464 158h7v7h-7zM472 158h7v7h-7zM488 158h7v7h-7zM368 166h7v7h-7zM384 166h7v7h-7zM392 166h7v7h-7zM400 166h7v7h-7zM408 166h7v7h-7zM424 166h7v7h-7zM432 166h7v7h-7zM448 166h7v7h-7zM456 166h7v7h-7zM464 166h7v7h-7zM472 166h7v7h-7zM480 166h7v7h-7zM488 166h7v7h-7zM496 166h7v7h-7zM368 174h7v7h-7zM376 174h7v7h-7zM384 174h7v7h-7zM392 174h7v7h-7zM408 174h7v7h-7zM416 174h7v7h-7zM424 174h7v7h-7zM432 174h7v7h-7zM448 174h7v7h-7zM456 174h7v7h-7zM464 174h7v7h-7zM480 174h7v7h-7zM488 174h7v7h-7zM496 174h7v7h-7zM504 174h7v7h-7zM368 182h7v7h-7zM376 182h7v7h-7zM384 182h7v7h-7zM392 182h7v7h-7zM400 182h7v7h-7zM416 182h7v7h-7zM424 182h7v7h-7zM432 182h7v7h-7zM440 182h7v7h-7zM448 182h7v7h-7zM456 182h7v7h-7zM464 182h7v7h-7zM488 182h7v7h-7zM496 182h7v7h-7zM504 182h7v7h-7zM512 182h7v7h-7z" stroke-width="0"/>
<text x="448" y="212" class="t2" text-anchor="middle">3 chosen by an indexer, + self</text>
<text x="448" y="230" class="t2" text-anchor="middle">74 of 210 cells</text>
<text x="628" y="18" class="th" text-anchor="middle">Compressed + window</text>
<path class="f1" d="M548 30h7v7h-7zM548 38h7v7h-7zM556 38h7v7h-7zM548 46h7v7h-7zM556 46h7v7h-7zM564 46h7v7h-7zM548 54h7v7h-7zM556 54h7v7h-7zM564 54h7v7h-7zM572 54h7v7h-7zM556 62h7v7h-7zM564 62h7v7h-7zM572 62h7v7h-7zM580 62h7v7h-7zM564 70h7v7h-7zM572 70h7v7h-7zM580 70h7v7h-7zM588 70h7v7h-7zM572 78h7v7h-7zM580 78h7v7h-7zM588 78h7v7h-7zM596 78h7v7h-7zM580 86h7v7h-7zM588 86h7v7h-7zM596 86h7v7h-7zM604 86h7v7h-7zM588 94h7v7h-7zM596 94h7v7h-7zM604 94h7v7h-7zM612 94h7v7h-7zM596 102h7v7h-7zM604 102h7v7h-7zM612 102h7v7h-7zM620 102h7v7h-7zM604 110h7v7h-7zM612 110h7v7h-7zM620 110h7v7h-7zM628 110h7v7h-7zM612 118h7v7h-7zM620 118h7v7h-7zM628 118h7v7h-7zM636 118h7v7h-7zM620 126h7v7h-7zM628 126h7v7h-7zM636 126h7v7h-7zM644 126h7v7h-7zM628 134h7v7h-7zM636 134h7v7h-7zM644 134h7v7h-7zM652 134h7v7h-7zM636 142h7v7h-7zM644 142h7v7h-7zM652 142h7v7h-7zM660 142h7v7h-7zM644 150h7v7h-7zM652 150h7v7h-7zM660 150h7v7h-7zM668 150h7v7h-7zM652 158h7v7h-7zM660 158h7v7h-7zM668 158h7v7h-7zM676 158h7v7h-7zM660 166h7v7h-7zM668 166h7v7h-7zM676 166h7v7h-7zM684 166h7v7h-7zM668 174h7v7h-7zM676 174h7v7h-7zM684 174h7v7h-7zM692 174h7v7h-7zM676 182h7v7h-7zM684 182h7v7h-7zM692 182h7v7h-7zM700 182h7v7h-7z"/>
<path class="f3" d="M548 62h7v7h-7zM548 70h7v7h-7zM548 78h7v7h-7zM548 86h7v7h-7zM548 94h7v7h-7zM580 94h7v7h-7zM548 102h7v7h-7zM580 102h7v7h-7zM548 110h7v7h-7zM580 110h7v7h-7zM548 118h7v7h-7zM580 118h7v7h-7zM548 126h7v7h-7zM580 126h7v7h-7zM612 126h7v7h-7zM548 134h7v7h-7zM580 134h7v7h-7zM612 134h7v7h-7zM548 142h7v7h-7zM580 142h7v7h-7zM612 142h7v7h-7zM548 150h7v7h-7zM580 150h7v7h-7zM612 150h7v7h-7zM548 158h7v7h-7zM580 158h7v7h-7zM612 158h7v7h-7zM644 158h7v7h-7zM548 166h7v7h-7zM580 166h7v7h-7zM612 166h7v7h-7zM644 166h7v7h-7zM548 174h7v7h-7zM580 174h7v7h-7zM612 174h7v7h-7zM644 174h7v7h-7zM548 182h7v7h-7zM580 182h7v7h-7zM612 182h7v7h-7zM644 182h7v7h-7z"/>
<path class="box" d="M556 70h7v7h-7zM556 78h7v7h-7zM564 78h7v7h-7zM556 86h7v7h-7zM564 86h7v7h-7zM572 86h7v7h-7zM556 94h7v7h-7zM564 94h7v7h-7zM572 94h7v7h-7zM556 102h7v7h-7zM564 102h7v7h-7zM572 102h7v7h-7zM588 102h7v7h-7zM556 110h7v7h-7zM564 110h7v7h-7zM572 110h7v7h-7zM588 110h7v7h-7zM596 110h7v7h-7zM556 118h7v7h-7zM564 118h7v7h-7zM572 118h7v7h-7zM588 118h7v7h-7zM596 118h7v7h-7zM604 118h7v7h-7zM556 126h7v7h-7zM564 126h7v7h-7zM572 126h7v7h-7zM588 126h7v7h-7zM596 126h7v7h-7zM604 126h7v7h-7zM556 134h7v7h-7zM564 134h7v7h-7zM572 134h7v7h-7zM588 134h7v7h-7zM596 134h7v7h-7zM604 134h7v7h-7zM620 134h7v7h-7zM556 142h7v7h-7zM564 142h7v7h-7zM572 142h7v7h-7zM588 142h7v7h-7zM596 142h7v7h-7zM604 142h7v7h-7zM620 142h7v7h-7zM628 142h7v7h-7zM556 150h7v7h-7zM564 150h7v7h-7zM572 150h7v7h-7zM588 150h7v7h-7zM596 150h7v7h-7zM604 150h7v7h-7zM620 150h7v7h-7zM628 150h7v7h-7zM636 150h7v7h-7zM556 158h7v7h-7zM564 158h7v7h-7zM572 158h7v7h-7zM588 158h7v7h-7zM596 158h7v7h-7zM604 158h7v7h-7zM620 158h7v7h-7zM628 158h7v7h-7zM636 158h7v7h-7zM556 166h7v7h-7zM564 166h7v7h-7zM572 166h7v7h-7zM588 166h7v7h-7zM596 166h7v7h-7zM604 166h7v7h-7zM620 166h7v7h-7zM628 166h7v7h-7zM636 166h7v7h-7zM652 166h7v7h-7zM556 174h7v7h-7zM564 174h7v7h-7zM572 174h7v7h-7zM588 174h7v7h-7zM596 174h7v7h-7zM604 174h7v7h-7zM620 174h7v7h-7zM628 174h7v7h-7zM636 174h7v7h-7zM652 174h7v7h-7zM660 174h7v7h-7zM556 182h7v7h-7zM564 182h7v7h-7zM572 182h7v7h-7zM588 182h7v7h-7zM596 182h7v7h-7zM604 182h7v7h-7zM620 182h7v7h-7zM628 182h7v7h-7zM636 182h7v7h-7zM652 182h7v7h-7zM660 182h7v7h-7zM668 182h7v7h-7z" stroke-width="0"/>
<text x="628" y="212" class="t2" text-anchor="middle">4-token blocks; last 4 exact</text>
<text x="628" y="230" class="t2" text-anchor="middle">114 of 210 cells</text>
</svg>
<figcaption>Who reads whom on a 20-token sequence, rows reading columns. Full attention grows with the square of the length. The others cost a fixed amount per row, or nearly so. In the last panel each green cell stands for a stored summary of four tokens.</figcaption>
</figure>

- **Sliding window.** Attend only to the last $w$ tokens. Information from further back can still arrive indirectly through the layers. Usually combined with occasional full layers: Olmo 3 uses a 4,096-token window in three of every four.
- **Sparse, chosen by content.** A small, cheap indexer scores all earlier tokens and real attention runs only on the top few. DeepSeek introduced this in V3.2 as DeepSeek Sparse Attention, keeping 2,048 tokens.
- **Compressed.** DeepSeek-V4 merges the keys and values of neighbouring tokens. Its layers alternate between 4-to-1 compression with sparse selection on top, and 128-to-1 compression that is short enough to read in full. Both add an uncompressed window of the last 128 tokens. Its authors report 10% of the V3.2 cache at a million tokens.

### Replacing attention with a recurrent state

Without the softmax, the order of multiplication can change. $(QK^\top)V$ becomes $Q(K^\top V)$, and $K^\top V$ is a matrix of fixed size that is updated as each token arrives:

$$S_t = S_{t-1} + \mathbf{v}_t \mathbf{k}_t^{\top}, \qquad \mathbf{o}_t = S_t\,\mathbf{q}_t$$

This is **linear attention**. The cost per token is constant and the state does not grow with length. The weakness is just as plain: a fixed-size matrix cannot hold an arbitrarily long text exactly, so precise recall of one item far back degrades. Better update rules help. Gated DeltaNet erases the old value stored under a key before writing the new one, and state-space models such as Mamba-2 reach nearly the same recurrence from another direction.

Large models have settled on **hybrids**: mostly recurrent layers for cheap bulk processing, with a full or sparse attention layer every few layers for exact lookup.

## Parameter accounting

Llama 3.1 8B, from five numbers in its config: width $d = 4096$, 32 layers, 8 key/value heads of 128, FFN width 14,336, vocabulary 128,256. It uses no bias terms.

| Component | Shape | Parameters |
|---|---|---|
| Query, output | 2 matrices, 4096 × 4096 | 33,554,432 |
| Key, value | 2 matrices, 4096 × 1024 | 8,388,608 |
| FFN gate, up, down | 3 matrices, 4096 × 14,336 | 176,160,768 |
| Two RMSNorms | 2 × 4096 | 8,192 |
| **One layer** | | **218,112,000** |
| 32 layers | | 6,979,584,000 |
| Embedding, unembedding | 2 tables, 128,256 × 4096 | 1,050,673,152 |
| Final norm | 4096 | 4,096 |
| **Total** | | **8,030,261,248** |

This matches the published checkpoint to the last parameter. At two bytes each it is a 16.06 GB file.

<figure class="fig">
<svg viewBox="0 0 720 264" role="img" aria-label="Parameter breakdown of Llama 3.1 8B and DeepSeek-V3 to scale">
<text x="8" y="22" class="th">Llama 3.1 8B, stored</text>
<text x="712" y="22" class="t2" text-anchor="end">8.03B parameters</text>
<rect class="w2" x="8" y="30" width="494.216" height="40" rx="2"/>
<text x="255.108" y="47" text-anchor="middle">feed-forward</text>
<text x="255.108" y="64" class="t2" text-anchor="middle">70.2%</text>
<rect class="w1" x="502.216" y="30" width="117.67" height="40" rx="2"/>
<text x="561.051" y="47" text-anchor="middle">attention</text>
<text x="561.051" y="64" class="t2" text-anchor="middle">16.7%</text>
<rect class="w4" x="619.886" y="30" width="92.1139" height="40" rx="2"/>
<text x="665.943" y="47" text-anchor="middle">embeddings</text>
<text x="665.943" y="64" class="t2" text-anchor="middle">13.1%</text>
<text x="8" y="102" class="th">DeepSeek-V3, stored</text>
<text x="712" y="102" class="t2" text-anchor="end">671B parameters</text>
<rect class="w2" x="8" y="110" width="686.042" height="40" rx="2"/>
<text x="351.021" y="127" text-anchor="middle">256 routed experts in each of 58 layers</text>
<text x="351.021" y="144" class="t2" text-anchor="middle">97.4%</text>
<rect class="w1" x="694.042" y="110" width="17.9577" height="40" rx="2"/>
<text x="8" y="182" class="th">DeepSeek-V3, used for one token</text>
<text x="712" y="182" class="t2" text-anchor="end">37.6B parameters</text>
<rect class="w2" x="8" y="190" width="383.103" height="40" rx="2"/>
<text x="199.551" y="207" text-anchor="middle">8 routed experts per layer</text>
<text x="199.551" y="224" class="t2" text-anchor="middle">54.4%</text>
<rect class="w1" x="391.103" y="190" width="213.975" height="40" rx="2"/>
<text x="498.09" y="207" text-anchor="middle">attention</text>
<text x="498.09" y="224" class="t2" text-anchor="middle">30.4%</text>
<rect class="w3" x="605.078" y="190" width="70.1804" height="40" rx="2"/>
<text x="640.168" y="207" text-anchor="middle">other FFN</text>
<text x="640.168" y="224" class="t2" text-anchor="middle">10.0%</text>
<rect class="w4" x="675.258" y="190" width="36.7415" height="40" rx="2"/>
<text x="8" y="254" class="t2">Unlabelled slices: everything but the experts, 2.6% (middle); embeddings and routers, 5.2% (bottom).</text>
</svg>
<figcaption>Computed from the published configurations. A dense model keeps most of its weights in the feed-forward layers. A mixture of experts pushes this to 97%, then touches only one weight in eighteen for any given token.</figcaption>
</figure>

## Compute accounting

Multiplying a vector by a matrix takes one multiplication and one addition per matrix entry, so **a forward pass costs about 2 FLOPs per parameter per token**. Leaving out the embedding table, which is only a lookup, the weights of Llama 3.1 8B cost $2 \times 7.50 \times 10^9 = 15.0$ GFLOP per token.

The attention scores are extra, and they depend on context length. For a token with $n$ others in view, each layer does $n$ dot products and $n$ weighted additions over 4,096 dimensions:

$$2 \times 32\ \text{layers} \times 2 \times 4096 \times n \approx 0.52\,n\ \text{MFLOP}$$

| Tokens in view | Weights | Attention scores | KV cache |
|---|---|---|---|
| 1 | 15.0 GFLOP | under 0.001 GFLOP | 128 KiB |
| 8,192 | 15.0 GFLOP | 4.3 GFLOP | 1 GiB |
| 131,072 | 15.0 GFLOP | 68.7 GFLOP | 16 GiB |

At short lengths the quadratic cost of attention is hardly visible. The two are equal at about 29,000 tokens, and beyond that attention dominates. Exact implementations such as FlashAttention do not change these counts. They avoid writing the $n \times n$ matrix to slow memory, which is where the time was going.

Training adds a backward pass costing about twice the forward one, which gives the standard estimate of **6 FLOPs per parameter per token**. For Llama 3.1 8B and 15 trillion tokens, that is about $7 \times 10^{23}$ FLOP. For a mixture of experts, count active parameters.

## What large open models look like in late 2026

All figures are from the published configuration files and model cards, checked in December 2026.

| Model | Parameters (active) | Layers × width | Token mixing | Feed-forward |
|---|---|---|---|---|
| Llama 3.1 8B (2024) | 8.0B | 32 × 4096 | GQA, 32 query / 8 KV heads | Dense |
| DeepSeek-V3 (Dec 2024) | 671B (37B) | 61 × 7168 | MLA | 8 of 256 experts |
| Olmo 3 32B (Nov 2025) | 32B | 64 × 5120 | GQA; 3 of 4 layers sliding-window | Dense |
| DeepSeek-V4-Pro (Apr 2026) | 1.6T (49B) | 61 × 7168 | Compressed attention, 4:1 sparse alternating with 128:1 | 6 of 384 experts |
| Nemotron 3 Ultra (Jun 2026) | 550B (55B) | 60 mixing layers × 8192 | 48 Mamba-2 + 12 attention | 22 of 512 experts |
| Kimi K3 (Jul 2026) | 2.8T (104B) | 93 × 7168 | 69 linear (Kimi Delta Attention) + 24 MLA | 16 of 896 experts |
| Qwen4-35B-A3B (Dec 2026) | 35B (3B) | 40 × 2048 | 3 Gated DeltaNet to 1 sparse attention | 8 of 256 experts |

Three trends stand out. Almost every large model is a sparse mixture of experts, and the active fraction keeps falling. Full attention in every layer has gone from the largest designs in the table, replaced by linear, sparse or compressed attention, which is what makes million-token contexts affordable. And the plain residual connection, untouched since 2017, is being varied: DeepSeek-V4 carries several parallel streams with constrained mixing between them, and Kimi K3 lets a layer attend over the outputs of earlier layers.

The skeleton has not changed: embed, alternate between mixing across tokens and transforming each token, add everything to a residual stream, unembed.

## See also

- [Pretraining & Scaling](pretraining-and-scaling.html): how these weights get their values
- [Inference & Serving](inference.html): the KV cache, batching and quantization in practice
- [Deep Learning Architectures](../technology/ai/deep-learning-architectures.html): the transformer among its relatives, with FlashAttention and linear attention in more depth
- [AI Mathematics](../advanced/ai-mathematics/): the theory behind the design
