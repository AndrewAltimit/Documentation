---
layout: docs
title: "AI/ML: Stable Diffusion 3 and 3.5"
description: "How SD3 and SD3.5 work: the MM-DiT transformer, rectified flow, three text encoders, and the settings, memory and license terms that follow from them."
permalink: /docs/ai-ml/sd3-guide.html
---

Stable Diffusion 3 is Stability AI's move from U-Nets to transformers. Its paper, *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis* (Esser et al., 2024), is the clearest public account of the recipe that FLUX, Qwen-Image and most open image models since have followed, so it repays study even if you run something newer. After reading this page you should be able to say what each part of that recipe does and set the sampler knobs for a reason.

## Overview

SD3 was announced in February 2024 and the 2B-parameter **SD3 Medium** weights followed in June. That release was criticized for anatomy failures on simple prompts and for a license that was unclear about commercial use. Stability answered in October 2024 with **SD3.5** under a clearer license. As of December 2026 it is still the company's most recent open image model.

Every major component differs from SDXL:

| Component | SD 1.5 / SDXL | SD3 / SD3.5 |
|-----------|---------------|-------------|
| Denoiser | Convolutional U-Net | MM-DiT, a transformer over patch and text tokens |
| Text conditioning | Cross-attention; the text never changes | Joint attention; text and image streams update each other |
| Text encoders | CLIP-L (SD 1.5); CLIP-L and OpenCLIP bigG (SDXL) | CLIP-L, OpenCLIP bigG and T5-XXL |
| Training objective | Noise prediction | Rectified flow (velocity prediction) |
| VAE latent | 4 channels | 16 channels |

### Model variants

| Variant | Released | Parameters | Resolution | Steps / CFG | Notes |
|---------|----------|------------|------------|-------------|-------|
| SD3 Medium | Jun 2024 | 2B | ~1 MP | 28 / 4.5-7 | Superseded; avoid for new work |
| SD3.5 Large | Oct 2024 | 8.1B | ~1 MP | 28 / 3.5-4.5 | Best quality in the family |
| SD3.5 Large Turbo | Oct 2024 | 8.1B | ~1 MP | 4 / off | Adversarial distillation of Large |
| SD3.5 Medium | Oct 2024 | 2.5B | 0.25-2 MP | 40 / 4.5 | MMDiT-X backbone |

**MMDiT-X**, used only in 3.5 Medium, adds a second, image-only self-attention to the first 13 of its 24 blocks and was trained progressively from 256 to 1440 px, which is why this small model tolerates a wide range of sizes.

### The 16-channel VAE

The denoiser works on a compressed latent, and whatever the autoencoder discards cannot be generated. SD 1.5 and SDXL squeeze each 8×8 pixel patch into 4 numbers. SD3 keeps 16.

<figure class="fig">
<svg viewBox="0 0 720 248" role="img" aria-label="An 8 by 8 pixel patch compressed to 4, 8 or 16 latent numbers, with reconstruction quality for each">
  <text class="th" x="80" y="30" text-anchor="middle">8 × 8 pixel patch</text>
  <text class="t2" x="80" y="48" text-anchor="middle">192 numbers (RGB)</text>
  <rect class="box" x="32" y="64" width="12" height="12" rx="0"/>
  <rect class="box" x="32" y="76" width="12" height="12" rx="0"/>
  <rect class="box" x="32" y="88" width="12" height="12" rx="0"/>
  <rect class="box" x="32" y="100" width="12" height="12" rx="0"/>
  <rect class="box" x="32" y="112" width="12" height="12" rx="0"/>
  <rect class="box" x="32" y="124" width="12" height="12" rx="0"/>
  <rect class="box" x="32" y="136" width="12" height="12" rx="0"/>
  <rect class="box" x="32" y="148" width="12" height="12" rx="0"/>
  <rect class="box" x="44" y="64" width="12" height="12" rx="0"/>
  <rect class="box" x="44" y="76" width="12" height="12" rx="0"/>
  <rect class="box" x="44" y="88" width="12" height="12" rx="0"/>
  <rect class="box" x="44" y="100" width="12" height="12" rx="0"/>
  <rect class="box" x="44" y="112" width="12" height="12" rx="0"/>
  <rect class="box" x="44" y="124" width="12" height="12" rx="0"/>
  <rect class="box" x="44" y="136" width="12" height="12" rx="0"/>
  <rect class="box" x="44" y="148" width="12" height="12" rx="0"/>
  <rect class="box" x="56" y="64" width="12" height="12" rx="0"/>
  <rect class="box" x="56" y="76" width="12" height="12" rx="0"/>
  <rect class="box" x="56" y="88" width="12" height="12" rx="0"/>
  <rect class="box" x="56" y="100" width="12" height="12" rx="0"/>
  <rect class="box" x="56" y="112" width="12" height="12" rx="0"/>
  <rect class="box" x="56" y="124" width="12" height="12" rx="0"/>
  <rect class="box" x="56" y="136" width="12" height="12" rx="0"/>
  <rect class="box" x="56" y="148" width="12" height="12" rx="0"/>
  <rect class="box" x="68" y="64" width="12" height="12" rx="0"/>
  <rect class="box" x="68" y="76" width="12" height="12" rx="0"/>
  <rect class="box" x="68" y="88" width="12" height="12" rx="0"/>
  <rect class="box" x="68" y="100" width="12" height="12" rx="0"/>
  <rect class="box" x="68" y="112" width="12" height="12" rx="0"/>
  <rect class="box" x="68" y="124" width="12" height="12" rx="0"/>
  <rect class="box" x="68" y="136" width="12" height="12" rx="0"/>
  <rect class="box" x="68" y="148" width="12" height="12" rx="0"/>
  <rect class="box" x="80" y="64" width="12" height="12" rx="0"/>
  <rect class="box" x="80" y="76" width="12" height="12" rx="0"/>
  <rect class="box" x="80" y="88" width="12" height="12" rx="0"/>
  <rect class="box" x="80" y="100" width="12" height="12" rx="0"/>
  <rect class="box" x="80" y="112" width="12" height="12" rx="0"/>
  <rect class="box" x="80" y="124" width="12" height="12" rx="0"/>
  <rect class="box" x="80" y="136" width="12" height="12" rx="0"/>
  <rect class="box" x="80" y="148" width="12" height="12" rx="0"/>
  <rect class="box" x="92" y="64" width="12" height="12" rx="0"/>
  <rect class="box" x="92" y="76" width="12" height="12" rx="0"/>
  <rect class="box" x="92" y="88" width="12" height="12" rx="0"/>
  <rect class="box" x="92" y="100" width="12" height="12" rx="0"/>
  <rect class="box" x="92" y="112" width="12" height="12" rx="0"/>
  <rect class="box" x="92" y="124" width="12" height="12" rx="0"/>
  <rect class="box" x="92" y="136" width="12" height="12" rx="0"/>
  <rect class="box" x="92" y="148" width="12" height="12" rx="0"/>
  <rect class="box" x="104" y="64" width="12" height="12" rx="0"/>
  <rect class="box" x="104" y="76" width="12" height="12" rx="0"/>
  <rect class="box" x="104" y="88" width="12" height="12" rx="0"/>
  <rect class="box" x="104" y="100" width="12" height="12" rx="0"/>
  <rect class="box" x="104" y="112" width="12" height="12" rx="0"/>
  <rect class="box" x="104" y="124" width="12" height="12" rx="0"/>
  <rect class="box" x="104" y="136" width="12" height="12" rx="0"/>
  <rect class="box" x="104" y="148" width="12" height="12" rx="0"/>
  <rect class="box" x="116" y="64" width="12" height="12" rx="0"/>
  <rect class="box" x="116" y="76" width="12" height="12" rx="0"/>
  <rect class="box" x="116" y="88" width="12" height="12" rx="0"/>
  <rect class="box" x="116" y="100" width="12" height="12" rx="0"/>
  <rect class="box" x="116" y="112" width="12" height="12" rx="0"/>
  <rect class="box" x="116" y="124" width="12" height="12" rx="0"/>
  <rect class="box" x="116" y="136" width="12" height="12" rx="0"/>
  <rect class="box" x="116" y="148" width="12" height="12" rx="0"/>
  <text class="th" x="280" y="30" text-anchor="middle">4 latent channels</text>
  <text class="t2" x="280" y="48" text-anchor="middle">48:1 compression</text>
  <rect class="w2" x="230" y="64" width="25" height="25" rx="0"/>
  <rect class="w2" x="255" y="64" width="25" height="25" rx="0"/>
  <rect class="w2" x="280" y="64" width="25" height="25" rx="0"/>
  <rect class="w2" x="305" y="64" width="25" height="25" rx="0"/>
  <text x="280" y="192" text-anchor="middle">PSNR 25.12 dB</text>
  <text x="280" y="212" text-anchor="middle">FID 2.41</text>
  <text class="th" x="445" y="30" text-anchor="middle">8 latent channels</text>
  <text class="t2" x="445" y="48" text-anchor="middle">24:1 compression</text>
  <rect class="w3" x="395" y="64" width="25" height="25" rx="0"/>
  <rect class="w3" x="420" y="64" width="25" height="25" rx="0"/>
  <rect class="w3" x="445" y="64" width="25" height="25" rx="0"/>
  <rect class="w3" x="470" y="64" width="25" height="25" rx="0"/>
  <rect class="w3" x="395" y="89" width="25" height="25" rx="0"/>
  <rect class="w3" x="420" y="89" width="25" height="25" rx="0"/>
  <rect class="w3" x="445" y="89" width="25" height="25" rx="0"/>
  <rect class="w3" x="470" y="89" width="25" height="25" rx="0"/>
  <text x="445" y="192" text-anchor="middle">PSNR 26.40 dB</text>
  <text x="445" y="212" text-anchor="middle">FID 1.56</text>
  <text class="th" x="610" y="30" text-anchor="middle">16 latent channels</text>
  <text class="t2" x="610" y="48" text-anchor="middle">12:1 compression</text>
  <rect class="w1" x="560" y="64" width="25" height="25" rx="0"/>
  <rect class="w1" x="585" y="64" width="25" height="25" rx="0"/>
  <rect class="w1" x="610" y="64" width="25" height="25" rx="0"/>
  <rect class="w1" x="635" y="64" width="25" height="25" rx="0"/>
  <rect class="w1" x="560" y="89" width="25" height="25" rx="0"/>
  <rect class="w1" x="585" y="89" width="25" height="25" rx="0"/>
  <rect class="w1" x="610" y="89" width="25" height="25" rx="0"/>
  <rect class="w1" x="635" y="89" width="25" height="25" rx="0"/>
  <rect class="w1" x="560" y="114" width="25" height="25" rx="0"/>
  <rect class="w1" x="585" y="114" width="25" height="25" rx="0"/>
  <rect class="w1" x="610" y="114" width="25" height="25" rx="0"/>
  <rect class="w1" x="635" y="114" width="25" height="25" rx="0"/>
  <rect class="w1" x="560" y="139" width="25" height="25" rx="0"/>
  <rect class="w1" x="585" y="139" width="25" height="25" rx="0"/>
  <rect class="w1" x="610" y="139" width="25" height="25" rx="0"/>
  <rect class="w1" x="635" y="139" width="25" height="25" rx="0"/>
  <text x="610" y="192" text-anchor="middle">PSNR 28.62 dB</text>
  <text x="610" y="212" text-anchor="middle">FID 1.06</text>
  <text class="t2" x="280" y="236" text-anchor="middle">SD 1.5, SDXL</text>
  <text class="t2" x="610" y="236" text-anchor="middle">SD3, SD3.5, FLUX.1</text>
  <text x="32" y="192">Reconstruction</text>
  <text class="t2" x="32" y="212">(no diffusion at all)</text>
</svg>
<figcaption>What the autoencoder keeps of each 8×8 patch, with the reconstruction scores the SD3 paper reports for each width (Table 3). The loss at 4 channels is a ceiling no denoiser can lift, and small lettering is the first thing to go.</figcaption>
</figure>

The wider latent is harder to model, and the paper finds that it pays off only once the denoiser is large enough. It also means that SDXL LoRAs, ControlNets and VAEs cannot be used with SD3: the two latent spaces have different shapes.

## The MM-DiT Architecture

### From U-Net to Diffusion Transformer

A U-Net shrinks the latent to a bottleneck and expands it again, reading the prompt through cross-attention on the way. A **Diffusion Transformer** has no pyramid. It cuts the latent into 2×2 patches, turns each into a token with a positional embedding, and passes the sequence through identical blocks at constant width.

For a 1024×1024 image the latent is 128×128 with 16 channels, so there are 64 × 64 = **4096 image tokens**. The text adds 77 CLIP tokens and up to 256 T5 tokens, **333** in all. Doubling the image side quadruples the image tokens and multiplies the attention matrix by about sixteen; this, not convolution, is what limits resolution.

### What "multimodal" means

Words and image patches are different kinds of data, so MM-DiT gives each stream **its own weights**: separate projections, MLPs and normalization. The two sequences are joined for one operation only, attention, then split again.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 316" role="img" aria-label="An MM-DiT block: image and text tokens have separate projections and MLPs but share one attention operation, whose matrix is drawn to scale">
  <defs><marker id="mm-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="box" x="10" y="20" width="500" height="34" rx="4"/>
  <text x="260" y="42" text-anchor="middle">timestep + pooled CLIP vector: scale, shift and gate for every step below</text>
  <rect class="w1" x="10" y="88" width="92" height="62" rx="4"/>
  <text class="th" x="56" y="116" text-anchor="middle">Image tokens</text>
  <text class="t2" x="56" y="135" text-anchor="middle">4096</text>
  <rect class="w1" x="130" y="88" width="84" height="62" rx="4"/>
  <text x="172" y="116" text-anchor="middle">Q, K, V</text>
  <text class="t2" x="172" y="135" text-anchor="middle">own weights</text>
  <rect class="w1" x="352" y="88" width="72" height="62" rx="4"/>
  <text x="388" y="116" text-anchor="middle">MLP</text>
  <text class="t2" x="388" y="135" text-anchor="middle">own weights</text>
  <rect class="w1" x="450" y="88" width="60" height="62" rx="4"/>
  <text x="480" y="116" text-anchor="middle">updated</text>
  <text class="t2" x="480" y="135" text-anchor="middle">tokens</text>
  <path class="edge" d="M102 119H129" marker-end="url(#mm-a)"/>
  <path class="edge" d="M214 119H241" marker-end="url(#mm-a)"/>
  <path class="edge" d="M324 119H351" marker-end="url(#mm-a)"/>
  <path class="edge" d="M424 119H449" marker-end="url(#mm-a)"/>
  <rect class="w2" x="10" y="208" width="92" height="62" rx="4"/>
  <text class="th" x="56" y="236" text-anchor="middle">Text tokens</text>
  <text class="t2" x="56" y="255" text-anchor="middle">333</text>
  <rect class="w2" x="130" y="208" width="84" height="62" rx="4"/>
  <text x="172" y="236" text-anchor="middle">Q, K, V</text>
  <text class="t2" x="172" y="255" text-anchor="middle">own weights</text>
  <rect class="w2" x="352" y="208" width="72" height="62" rx="4"/>
  <text x="388" y="236" text-anchor="middle">MLP</text>
  <text class="t2" x="388" y="255" text-anchor="middle">own weights</text>
  <rect class="w2" x="450" y="208" width="60" height="62" rx="4"/>
  <text x="480" y="236" text-anchor="middle">updated</text>
  <text class="t2" x="480" y="255" text-anchor="middle">tokens</text>
  <path class="edge" d="M102 239H129" marker-end="url(#mm-a)"/>
  <path class="edge" d="M214 239H241" marker-end="url(#mm-a)"/>
  <path class="edge" d="M324 239H351" marker-end="url(#mm-a)"/>
  <path class="edge" d="M424 239H449" marker-end="url(#mm-a)"/>
  <rect class="hot" x="242" y="80" width="82" height="198" rx="6"/>
  <text class="th" x="283" y="160" text-anchor="middle">Joint</text>
  <text class="th" x="283" y="178" text-anchor="middle">attention</text>
  <text class="t2" x="283" y="202" text-anchor="middle">one softmax</text>
  <text class="t2" x="283" y="218" text-anchor="middle">over 4429</text>
  <path class="edge dash" d="M172 54V86" marker-end="url(#mm-a)"/>
  <path class="edge dash" d="M388 54V86" marker-end="url(#mm-a)"/>
  <text class="t2" x="260" y="306" text-anchor="middle">Attention and MLP each have a residual connection around them (not drawn).</text>
  <text class="th" x="630" y="42" text-anchor="middle">The attention matrix</text>
  <text class="t2" x="630" y="60" text-anchor="middle">rows ask, columns answer</text>
  <rect class="w1" x="550" y="96" width="147.97" height="147.97" rx="0"/>
  <rect class="w3" x="697.97" y="96" width="12.0298" height="147.97" rx="0"/>
  <rect class="w2" x="550" y="243.97" width="147.97" height="12.0298" rx="0"/>
  <rect class="w4" x="697.97" y="243.97" width="12.0298" height="12.0298" rx="0"/>
  <text x="623.985" y="170" text-anchor="middle">image reads image</text>
  <text class="t2" x="623.985" y="188" text-anchor="middle">85.5%</text>
  <text class="t2" x="716" y="84" text-anchor="end">image reads text 7.0%</text>
  <text class="t2" x="630" y="276" text-anchor="middle">text reads image 7.0%</text>
  <text class="t2" x="630" y="294" text-anchor="middle">text reads text 0.6%</text>
</svg>
<figcaption>One MM-DiT block for a 1024×1024 image and 333 text tokens. Weights are separate; attention is shared. The thin strips of the matrix are where language and picture meet: the right strip is what cross-attention in a U-Net also does, and the bottom strip, where the text reads the image, is what is new.</figcaption>
</figure>

In a U-Net the text embedding is a fixed reference that the image consults. In MM-DiT the token for "red" can look at the half-formed image, see which region has become the cube, and carry that forward to the next block. This two-way exchange is the paper's explanation for better prompt following on cases such as "a red cube on a blue sphere", where SDXL often swaps the colors.

The timestep and the pooled CLIP vector take a different route. They are embedded into one vector that scales, shifts and gates every normalization layer (adaLN). It carries global information, how noisy the input is and roughly what the picture is about, with no spatial detail.

**Scaling.** The SD3 models form a series in which one number, the depth $d$, sets everything: $d$ blocks, $d$ attention heads and a width of $64d$. SD3.5 Large is the $d = 38$ model, with width 2432. Across the series validation loss fell smoothly with size and tracked human preference, which is the practical argument for transformers here: you can buy quality with compute predictably. Large models trained in mixed precision tended to diverge as attention logits grew, and normalizing queries and keys (**QK-normalization**) fixed that.

## Rectified Flow

### The objective

Training pairs an image latent $x_0$ with Gaussian noise $\epsilon$ and mixes them along a straight line:

$$
x_t = (1 - t)\, x_0 + t\, \epsilon, \qquad t \in [0, 1]
$$

The velocity along that line is the same at every point:

$$
\frac{d x_t}{d t} = \epsilon - x_0
$$

The network $v_\theta(x_t, t, c)$, given the noise level and the text $c$, is trained to predict it:

$$
\mathcal{L} = \mathbb{E}_{t,\, x_0,\, \epsilon}\left[ w(t)\, \lVert v_\theta(x_t, t, c) - (\epsilon - x_0) \rVert^2 \right]
$$

To generate, start from noise at $t = 1$ and follow the field down to $t = 0$. One Euler step is

$$
x_{t - \Delta t} = x_t - \Delta t \; v_\theta(x_t, t, c)
$$

### Why the paths are not straight

If every target is a straight line, one step ought to be enough. It is not, because many lines cross at the same point and the network can only output one velocity there. The best answer under squared error is the *average*, and the averaged field bends.

The extreme case is worth working through. At $t = 1$ the input is pure noise and says nothing about the image, so the best prediction is $\epsilon - \mathbb{E}[x_0]$. A single full step then lands on $\epsilon - (\epsilon - \mathbb{E}[x_0]) = \mathbb{E}[x_0]$: the mean of all images that match the prompt, which is a blur. The lab below shows this in one dimension, where the ideal field can be computed exactly.

{% include lab.html id="rectified-flow" title="Sampling a rectified flow" caption="Data are three narrow clusters (orange). Set the steps to 1 and every sample lands on their mean. Raise the steps and the samples find the clusters. Then change how many pixels carry each detail: with more, the flow commits to a cluster earlier (closer to noise), and the shift that minimises the error rises. The field is the exact optimum for this data, not a trained network." %}

The curves are still gentler than those of older diffusion schedules, so about 28 deterministic steps suffice for Large, and distillation to 4 steps works well.

### Timestep sampling and shift

Not all noise levels are equally useful to train on. Near $t = 1$ the answer is close to the average image, near $t = 0$ it is close to the input, and the hard decisions are in between. The paper compared many distributions for $t$ and found that a **logit-normal** one, which concentrates on the middle, worked best.

"The middle" moves with resolution. In a larger image neighbouring pixels agree with each other, so averaging them sees through more noise, and a given $t$ destroys less information. To compensate, the schedule is **shifted** toward noise:

$$
t' = \frac{s\, t}{1 + (s - 1)\, t}
$$

<figure class="fig">
<svg viewBox="0 0 720 292" role="img" aria-label="Probability density of the training timestep for a logit-normal distribution and after applying a shift of three">
  <path class="grid" d="M60 162H660"/>
  <path class="grid" d="M60 84H660"/>
  <path class="axis" d="M60 240H660"/>
  <text class="t2" x="60" y="258" text-anchor="middle">0</text>
  <text class="t2" x="210" y="258" text-anchor="middle">0.25</text>
  <text class="t2" x="360" y="258" text-anchor="middle">0.5</text>
  <text class="t2" x="510" y="258" text-anchor="middle">0.75</text>
  <text class="t2" x="660" y="258" text-anchor="middle">1</text>
  <text class="t2" x="52" y="244" text-anchor="end">0</text>
  <text class="t2" x="52" y="166" text-anchor="end">1</text>
  <text class="t2" x="52" y="88" text-anchor="end">2</text>
  <path class="s1" d="M61.2 240.0L65.0 240.0L68.7 239.7L72.5 239.1L76.2 238.1L80.0 236.7L83.8 234.9L87.5 232.9L91.3 230.6L95.0 228.1L98.8 225.5L102.5 222.7L106.3 219.9L110.1 217.0L113.8 214.0L117.6 211.0L121.3 208.0L125.1 205.0L128.9 202.0L132.6 199.0L136.4 196.1L140.1 193.2L143.9 190.3L147.6 187.5L151.4 184.8L155.2 182.0L158.9 179.4L162.7 176.8L166.4 174.3L170.2 171.8L174.0 169.4L177.7 167.0L181.5 164.7L185.2 162.5L189.0 160.3L192.7 158.2L196.5 156.1L200.3 154.1L204.0 152.2L207.8 150.3L211.5 148.5L215.3 146.7L219.1 145.0L222.8 143.4L226.6 141.8L230.3 140.2L234.1 138.7L237.8 137.3L241.6 135.9L245.4 134.6L249.1 133.3L252.9 132.1L256.6 130.9L260.4 129.8L264.2 128.7L267.9 127.6L271.7 126.6L275.4 125.7L279.2 124.8L283.0 123.9L286.7 123.1L290.5 122.3L294.2 121.6L298.0 120.9L301.7 120.3L305.5 119.7L309.3 119.1L313.0 118.6L316.8 118.1L320.5 117.7L324.3 117.3L328.1 116.9L331.8 116.6L335.6 116.4L339.3 116.1L343.1 115.9L346.8 115.8L350.6 115.7L354.4 115.6L358.1 115.5L361.9 115.5L365.6 115.6L369.4 115.7L373.2 115.8L376.9 115.9L380.7 116.1L384.4 116.4L388.2 116.6L391.9 116.9L395.7 117.3L399.5 117.7L403.2 118.1L407.0 118.6L410.7 119.1L414.5 119.7L418.3 120.3L422.0 120.9L425.8 121.6L429.5 122.3L433.3 123.1L437.0 123.9L440.8 124.8L444.6 125.7L448.3 126.6L452.1 127.6L455.8 128.7L459.6 129.8L463.4 130.9L467.1 132.1L470.9 133.3L474.6 134.6L478.4 135.9L482.2 137.3L485.9 138.7L489.7 140.2L493.4 141.8L497.2 143.4L500.9 145.0L504.7 146.7L508.5 148.5L512.2 150.3L516.0 152.2L519.7 154.1L523.5 156.1L527.3 158.2L531.0 160.3L534.8 162.5L538.5 164.7L542.3 167.0L546.0 169.4L549.8 171.8L553.6 174.3L557.3 176.8L561.1 179.4L564.8 182.0L568.6 184.8L572.4 187.5L576.1 190.3L579.9 193.2L583.6 196.1L587.4 199.0L591.1 202.0L594.9 205.0L598.7 208.0L602.4 211.0L606.2 214.0L609.9 217.0L613.7 219.9L617.5 222.7L621.2 225.5L625.0 228.1L628.7 230.6L632.5 232.9L636.2 234.9L640.0 236.7L643.8 238.1L647.5 239.1L651.3 239.7L655.0 240.0L658.8 240.0"/>
  <path class="s2" d="M61.2 240.0L65.0 240.0L68.7 240.0L72.5 240.0L76.2 240.0L80.0 240.0L83.8 239.9L87.5 239.9L91.3 239.8L95.0 239.7L98.8 239.6L102.5 239.4L106.3 239.3L110.1 239.1L113.8 238.9L117.6 238.7L121.3 238.4L125.1 238.1L128.9 237.8L132.6 237.5L136.4 237.1L140.1 236.7L143.9 236.3L147.6 235.9L151.4 235.4L155.2 234.9L158.9 234.4L162.7 233.9L166.4 233.3L170.2 232.8L174.0 232.1L177.7 231.5L181.5 230.9L185.2 230.2L189.0 229.5L192.7 228.8L196.5 228.0L200.3 227.3L204.0 226.5L207.8 225.6L211.5 224.8L215.3 223.9L219.1 223.1L222.8 222.1L226.6 221.2L230.3 220.3L234.1 219.3L237.8 218.3L241.6 217.2L245.4 216.2L249.1 215.1L252.9 214.0L256.6 212.9L260.4 211.8L264.2 210.6L267.9 209.4L271.7 208.2L275.4 206.9L279.2 205.7L283.0 204.4L286.7 203.0L290.5 201.7L294.2 200.3L298.0 198.9L301.7 197.5L305.5 196.1L309.3 194.6L313.0 193.1L316.8 191.5L320.5 190.0L324.3 188.4L328.1 186.8L331.8 185.1L335.6 183.5L339.3 181.8L343.1 180.1L346.8 178.3L350.6 176.5L354.4 174.7L358.1 172.9L361.9 171.0L365.6 169.1L369.4 167.1L373.2 165.2L376.9 163.2L380.7 161.2L384.4 159.1L388.2 157.0L391.9 154.9L395.7 152.7L399.5 150.5L403.2 148.3L407.0 146.1L410.7 143.8L414.5 141.5L418.3 139.1L422.0 136.8L425.8 134.3L429.5 131.9L433.3 129.4L437.0 126.9L440.8 124.4L444.6 121.8L448.3 119.2L452.1 116.6L455.8 114.0L459.6 111.3L463.4 108.6L467.1 105.9L470.9 103.2L474.6 100.4L478.4 97.6L482.2 94.8L485.9 92.0L489.7 89.2L493.4 86.4L497.2 83.6L500.9 80.8L504.7 78.0L508.5 75.2L512.2 72.4L516.0 69.7L519.7 67.0L523.5 64.3L527.3 61.7L531.0 59.1L534.8 56.7L538.5 54.3L542.3 52.0L546.0 49.9L549.8 47.9L553.6 46.0L557.3 44.4L561.1 43.0L564.8 41.8L568.6 40.9L572.4 40.3L576.1 40.1L579.9 40.3L583.6 40.9L587.4 42.1L591.1 43.9L594.9 46.4L598.7 49.6L602.4 53.6L606.2 58.7L609.9 64.7L613.7 72.0L617.5 80.7L621.2 90.8L625.0 102.4L628.7 115.8L632.5 131.0L636.2 147.9L640.0 166.4L643.8 185.9L647.5 205.5L651.3 223.2L655.0 235.8L658.8 240.0"/>
  <path class="edge dash" d="M360 240V115"/>
  <path class="edge dash" d="M510 240V72"/>
  <text x="75" y="116">logit-normal, s = 1</text>
  <text class="t2" x="75" y="134">median t = 0.5</text>
  <text x="500" y="52" text-anchor="end">after shift s = 3</text>
  <text class="t2" x="500" y="70" text-anchor="end">median t = 0.75</text>
  <text x="360" y="282" text-anchor="middle">noise level t   (0 = clean image, 1 = pure noise)</text>
  <text class="t2" x="60" y="30">training density</text>
</svg>
<figcaption>How often each noise level is trained. The logit-normal density (blue) favours the middle; the shift of 3 used at 1024×1024 moves the median from 0.5 to 0.75. The same map is applied to the sampling steps.</figcaption>
</figure>

For an image of constant color the argument gives $s = \sqrt{m/n}$ when going from $n$ to $m$ pixels. Real images are not constant, so the authors tuned $s$ by human preference, found clear gains above 1.5 and little difference among higher values, and settled on $s = 3.0$ at 1024×1024. ComfyUI exposes it as `shift` in the `ModelSamplingSD3` node.

## Text Encoders and Text Rendering

| Encoder | Parameters | Context | Contribution |
|---------|-----------:|---------|--------------|
| CLIP ViT-L/14 | ~0.12B | 77 tokens | Visual concepts |
| OpenCLIP ViT-bigG/14 | ~0.7B | 77 tokens | A broader set of visual concepts |
| T5-v1.1-XXL (encoder half) | ~4.7B | 256 tokens recommended | Word order, long prompts, spelling |

The two CLIP outputs are joined channel by channel (768 + 1280 = 2048), padded to T5's width of 4096, and placed before the T5 tokens in one sequence. Their pooled vectors feed adaLN.

CLIP was trained to match images with captions, which rewards knowing *what* is mentioned more than how it is spelled or arranged. T5 is a language model and retains both. With an autoencoder that can reproduce small glyphs, that is why SD3 writes short strings legibly and SDXL does not.

**Dropping T5.** Each encoder was zeroed independently for 46.4% of training samples, so the model is used to working without any of them. The paper reports limited loss when T5 is left out, except for highly detailed prompts and for longer written text. A quantized T5 is usually the better compromise when memory is short.

**Prompting.** Write sentences. Quality-tag stacks such as `masterpiece, best quality` do little. Put literal text in quotes and keep it short:

```text
A vintage shop window at night with a neon sign reading "OPEN",
rain-streaked glass, warm interior light, 35mm photograph
```

## Recommended Settings

| Setting | SD3.5 Large | SD3.5 Large Turbo | SD3.5 Medium |
|---------|-------------|-------------------|--------------|
| Resolution | ~1 MP (1024×1024, 1152×896) | ~1 MP | 0.25-2 MP |
| Steps | 28 | 4 | 40 |
| CFG | 3.5-4.5 | off (1.0 in ComfyUI, 0.0 in diffusers) | 4.5 |
| Sampler (ComfyUI) | `euler` or `dpmpp_2m` | `euler` | `euler` or `dpmpp_2m` |
| Scheduler | `sgm_uniform` or `simple` | `sgm_uniform` | `sgm_uniform` |
| Shift | 3.0 | 3.0 | 3.0 |

- **Keep CFG low.** SDXL values of 7 and above oversaturate the image. Lower it before changing anything else if colors look burnt.
- **Raise the shift for larger images.** Above 1 MP a higher shift protects the overall composition, for the reason shown in the lab.
- **Try Skip Layer Guidance on Medium.** Stability recommends this extra guidance term, computed by skipping a few middle blocks during part of sampling, for better structure and anatomy. ComfyUI has a node for it and diffusers takes it as pipeline arguments.
- **Turbo ignores the negative prompt**, because it runs without CFG.

### Memory

<figure class="fig">
<svg viewBox="0 0 720 272" role="img" aria-label="Stacked bars of weight sizes for SD3.5 Large and Medium with and without a quantized T5 encoder">
  <path class="grid" d="M205 38V236"/>
  <text class="t2" x="205" y="253" text-anchor="middle">0</text>
  <path class="grid" d="M325 38V236"/>
  <text class="t2" x="325" y="253" text-anchor="middle">8</text>
  <path class="grid" d="M445 38V236"/>
  <text class="t2" x="445" y="253" text-anchor="middle">16</text>
  <path class="grid" d="M565 38V236"/>
  <text class="t2" x="565" y="253" text-anchor="middle">24</text>
  <rect class="w1" x="205" y="10" width="12" height="12" rx="2"/>
  <text class="t2" x="222" y="21">Transformer</text>
  <rect class="w2" x="312" y="10" width="12" height="12" rx="2"/>
  <text class="t2" x="329" y="21">T5-XXL</text>
  <rect class="w3" x="384" y="10" width="12" height="12" rx="2"/>
  <text class="t2" x="401" y="21">CLIP-L + bigG</text>
  <rect class="w4" x="505" y="10" width="12" height="12" rx="2"/>
  <text class="t2" x="522" y="21">VAE</text>
  <text class="th" x="195" y="59" text-anchor="end">3.5 Large</text>
  <text class="t2" x="195" y="74" text-anchor="end">all fp16/bf16</text>
  <rect class="w1" x="205" y="48" width="244.5" height="24" rx="0"/>
  <rect class="w2" x="449.5" y="48" width="147" height="24" rx="0"/>
  <rect class="w3" x="596.5" y="48" width="24" height="24" rx="0"/>
  <rect class="w4" x="620.5" y="48" width="3" height="24" rx="0"/>
  <text x="630.5" y="65">27.9 GB</text>
  <text class="th" x="195" y="97" text-anchor="end">3.5 Large</text>
  <text class="t2" x="195" y="112" text-anchor="end">fp8, fp8 T5</text>
  <rect class="w1" x="205" y="86" width="123" height="24" rx="0"/>
  <rect class="w2" x="328" y="86" width="73.5" height="24" rx="0"/>
  <rect class="w3" x="401.5" y="86" width="24" height="24" rx="0"/>
  <rect class="w4" x="425.5" y="86" width="3" height="24" rx="0"/>
  <text x="435.5" y="103">14.9 GB</text>
  <text class="th" x="195" y="135" text-anchor="end">3.5 Medium</text>
  <text class="t2" x="195" y="150" text-anchor="end">all fp16/bf16</text>
  <rect class="w1" x="205" y="124" width="73.5" height="24" rx="0"/>
  <rect class="w2" x="278.5" y="124" width="147" height="24" rx="0"/>
  <rect class="w3" x="425.5" y="124" width="24" height="24" rx="0"/>
  <rect class="w4" x="449.5" y="124" width="3" height="24" rx="0"/>
  <text x="459.5" y="141">16.5 GB</text>
  <text class="th" x="195" y="173" text-anchor="end">3.5 Medium</text>
  <text class="t2" x="195" y="188" text-anchor="end">fp8 T5</text>
  <rect class="w1" x="205" y="162" width="73.5" height="24" rx="0"/>
  <rect class="w2" x="278.5" y="162" width="73.5" height="24" rx="0"/>
  <rect class="w3" x="352" y="162" width="24" height="24" rx="0"/>
  <rect class="w4" x="376" y="162" width="3" height="24" rx="0"/>
  <text x="386" y="179">11.6 GB</text>
  <text class="th" x="195" y="211" text-anchor="end">3.5 Medium</text>
  <text class="t2" x="195" y="226" text-anchor="end">no T5</text>
  <rect class="w1" x="205" y="200" width="73.5" height="24" rx="0"/>
  <rect class="w3" x="278.5" y="200" width="24" height="24" rx="0"/>
  <rect class="w4" x="302.5" y="200" width="3" height="24" rx="0"/>
  <text x="312.5" y="217">6.7 GB</text>
  <path class="axis" d="M205 38V236"/>
  <text class="t2" x="420" y="269" text-anchor="middle">weights in GB</text>
</svg>
<figcaption>Weights on disk, from the Hugging Face repositories (the fp8 transformer is half of bf16). Next to the Medium transformer the text encoder is the larger model. Because the encoders run once and can be offloaded before sampling starts, peak VRAM follows the largest single part plus working memory, not the total.</figcaption>
</figure>

A 16 GB card runs Large in fp8 or with offloading. A card with 8 GB runs Medium if the encoders are offloaded or T5 is quantized.

### diffusers example

```python
import torch
from diffusers import StableDiffusion3Pipeline

pipe = StableDiffusion3Pipeline.from_pretrained(
    "stabilityai/stable-diffusion-3.5-large",
    torch_dtype=torch.bfloat16,
)
pipe.enable_model_cpu_offload()  # one component on the GPU at a time

image = pipe(
    'a vintage shop window with a neon sign reading "OPEN", rainy night',
    num_inference_steps=28,
    guidance_scale=3.5,
    max_sequence_length=256,     # T5 tokens
).images[0]
image.save("sd35_large.png")
```

The repositories are gated: accept the license on the model page and run `hf auth login` first.

## Ecosystem

- **ControlNets.** Stability released Blur, Canny and Depth models for 3.5 Large in November 2024. Coverage beyond those is thin; see [ControlNet](controlnet.html).
- **LoRA training** is supported by diffusers, kohya's `sd-scripts` and SimpleTuner; see [LoRA Training](lora-training.html).
- **Adoption** stayed modest. Hobbyist effort went to FLUX and to [SDXL fine-tunes](pony-and-finetunes.html), so expect far fewer ready-made LoRAs.

## Licensing

SD3 and SD3.5 use the **Stability AI Community License**, checked here in December 2026. This is a summary, not legal advice.

| Use | Terms |
|-----|-------|
| Research and non-commercial | Free |
| Commercial, annual revenue under US\$1M | Free, including fine-tunes |
| Commercial, annual revenue of US\$1M or more | Needs an Enterprise license |
| Outputs | Yours, as between you and Stability, subject to law and the Acceptable Use Policy |
| Training a competing foundation model on the model or its outputs | Not allowed |

## SD3.5 vs SDXL vs FLUX

| | SDXL | SD3.5 | FLUX.1 [dev] | FLUX.2 [dev] |
|--|------|-------|--------------|--------------|
| Released | Jul 2023 | Oct 2024 | Aug 2024 | Nov 2025 |
| Denoiser | U-Net, 2.6B | MM-DiT, 2.5B or 8.1B | Double and single stream, 12B | Double and single stream, 32B |
| Text encoders | CLIP-L, bigG | CLIP-L, bigG, T5-XXL | CLIP-L, T5-XXL | Mistral Small 3.2 (24B) |
| Guidance | CFG 5-9 | CFG 3.5-4.5 | Distilled, ~3.5 | Distilled, ~4 |
| Text rendering | Poor | Good for short strings | Very good | Very good |
| Ecosystem | Deepest | Small | Large | Growing |
| License | Open RAIL++-M | Community (free under \$1M) | Non-commercial | Non-commercial |

SD3.5 remains a reasonable choice when you want a small, **undistilled** transformer that takes real CFG and negative prompts, or a base for research close to the published paper. For new projects compare it first with newer small open models, several of them Apache-licensed, in [Base Models Compared](base-models-comparison.html).

## See also

- [FLUX](flux-guide.html): the same ideas scaled up, with guidance distilled in
- [Diffusion Fundamentals](stable-diffusion-fundamentals.html): noise schedules, samplers and latents from the beginning
- [Base Models Compared](base-models-comparison.html): choosing between model families
- [ComfyUI](comfyui-guide.html): building the graph
