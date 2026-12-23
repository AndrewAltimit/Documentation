---
layout: docs
title: "Generative Media: Video Generation"
description: "How video diffusion and autoregressive video models work, what they cost to run, which models are available, and how to use them responsibly."
permalink: /docs/ai-ml/video-generation.html
---

A video model is an image diffusion model with one more axis and a much bigger bill. The denoising idea is the one described in [Diffusion Fundamentals](stable-diffusion-fundamentals.html); what changes is that the thing being denoised is a block of space and time, large enough that compression and attention decide almost everything about the design. After this page you should be able to work out how many tokens a clip becomes, predict what doubling its length will cost, read a model card critically, and plan a local or hosted workflow.

Why not generate frames one at a time with an image model? Because each frame would be a separate random draw. Two draws from the same prompt differ in face, fabric and lighting, so the result flickers. Video models avoid this by denoising all the frames of a clip jointly, so that every frame can look at every other one while the content is still being decided.

```mermaid
flowchart LR
    P["Prompt"] --> E["Text encoder"] --> D
    I["Image, clip,<br/>pose, audio"] --> V1["VAE encoder"] --> D
    N["Noise:<br/>C × T × H × W"] --> D["Transformer<br/>repeat for N steps"]
    D --> Z["Clean latent"] --> V2["VAE decoder"] --> O["Frames"]
    D --> A["Audio latent"] --> W["Audio decoder"] --> S["Waveform"]
```

## From pixels to tokens

### The 3D autoencoder

Five seconds of 720p at 24 fps is 121 frames × 1280 × 720 × 3 = 335 million numbers. No transformer works on that directly. A **3D VAE** first compresses the clip in space and in time. Its strides are written *time × height × width*: a 4 × 8 × 8 VAE turns every 4 frames of 8 × 8 pixels into one latent cell with, say, 16 channels.

Neighbouring frames are nearly identical, so time compresses well, but it is also where the artefacts come from. Fast motion that is not resolved within a group of 4 or 8 frames has to be packed into the channels, and what does not fit comes back as smearing on hands, spokes and rain.

Most video VAEs are **causal** in time: their convolutions look only at the current and earlier frames. The first frame is encoded alone and the rest follow in groups.

<figure class="fig">
<svg viewBox="0 0 720 274" role="img" aria-label="Seventeen video frames compressed in time: the first frame maps alone to latent frame one, and each following group of four maps to one more latent frame">
  <text class="th" x="54" y="24">17 video frames</text>
  <rect class="hot" x="54" y="34" width="31" height="34" rx="3"/>
  <text class="t2" x="69.5" y="56" text-anchor="middle">1</text>
  <rect class="w1" x="90" y="34" width="31" height="34" rx="3"/>
  <text class="t2" x="105.5" y="56" text-anchor="middle">2</text>
  <rect class="w1" x="126" y="34" width="31" height="34" rx="3"/>
  <text class="t2" x="141.5" y="56" text-anchor="middle">3</text>
  <rect class="w1" x="162" y="34" width="31" height="34" rx="3"/>
  <text class="t2" x="177.5" y="56" text-anchor="middle">4</text>
  <rect class="w1" x="198" y="34" width="31" height="34" rx="3"/>
  <text class="t2" x="213.5" y="56" text-anchor="middle">5</text>
  <rect class="w2" x="234" y="34" width="31" height="34" rx="3"/>
  <text class="t2" x="249.5" y="56" text-anchor="middle">6</text>
  <rect class="w2" x="270" y="34" width="31" height="34" rx="3"/>
  <text class="t2" x="285.5" y="56" text-anchor="middle">7</text>
  <rect class="w2" x="306" y="34" width="31" height="34" rx="3"/>
  <text class="t2" x="321.5" y="56" text-anchor="middle">8</text>
  <rect class="w2" x="342" y="34" width="31" height="34" rx="3"/>
  <text class="t2" x="357.5" y="56" text-anchor="middle">9</text>
  <rect class="w1" x="378" y="34" width="31" height="34" rx="3"/>
  <text class="t2" x="393.5" y="56" text-anchor="middle">10</text>
  <rect class="w1" x="414" y="34" width="31" height="34" rx="3"/>
  <text class="t2" x="429.5" y="56" text-anchor="middle">11</text>
  <rect class="w1" x="450" y="34" width="31" height="34" rx="3"/>
  <text class="t2" x="465.5" y="56" text-anchor="middle">12</text>
  <rect class="w1" x="486" y="34" width="31" height="34" rx="3"/>
  <text class="t2" x="501.5" y="56" text-anchor="middle">13</text>
  <rect class="w2" x="522" y="34" width="31" height="34" rx="3"/>
  <text class="t2" x="537.5" y="56" text-anchor="middle">14</text>
  <rect class="w2" x="558" y="34" width="31" height="34" rx="3"/>
  <text class="t2" x="573.5" y="56" text-anchor="middle">15</text>
  <rect class="w2" x="594" y="34" width="31" height="34" rx="3"/>
  <text class="t2" x="609.5" y="56" text-anchor="middle">16</text>
  <rect class="w2" x="630" y="34" width="31" height="34" rx="3"/>
  <text class="t2" x="645.5" y="56" text-anchor="middle">17</text>
  <text class="th" x="54" y="232">5 latent frames</text>
  <path class="edge dash" d="M69.5 74V164"/>
  <rect class="hot" x="54" y="166" width="31" height="46" rx="3"/>
  <text x="69.5" y="194" text-anchor="middle">1</text>
  <path class="edge dash" d="M90 74L133.5 164M229 74L185.5 164"/>
  <rect class="w1" x="133.5" y="166" width="52" height="46" rx="3"/>
  <text x="159.5" y="194" text-anchor="middle">2</text>
  <path class="edge dash" d="M234 74L277.5 164M373 74L329.5 164"/>
  <rect class="w2" x="277.5" y="166" width="52" height="46" rx="3"/>
  <text x="303.5" y="194" text-anchor="middle">3</text>
  <path class="edge dash" d="M378 74L421.5 164M517 74L473.5 164"/>
  <rect class="w1" x="421.5" y="166" width="52" height="46" rx="3"/>
  <text x="447.5" y="194" text-anchor="middle">4</text>
  <path class="edge dash" d="M522 74L565.5 164M661 74L617.5 164"/>
  <rect class="w2" x="565.5" y="166" width="52" height="46" rx="3"/>
  <text x="591.5" y="194" text-anchor="middle">5</text>
  <path class="edge" d="M190 228H640"/>
  <path class="head" d="M650 228l-11 -5v10z"/>
  <text class="t2" x="415" y="250" text-anchor="middle">causal: a latent may depend on earlier frames, never on later ones</text>
</svg>
<figcaption>Temporal compression in a causal video VAE with stride 4. The first frame gets a latent frame of its own, then every four frames share one, which is why valid lengths are 5, 9, 13, ... 81, 121. A still image is just a clip of length 1, so the same autoencoder and the same model can train on images.</figcaption>
</figure>

This gives the length rule found in every model card. For temporal stride $s_t$, a clip needs $F = s_t k + 1$ frames and becomes

$$
T = \frac{F - 1}{s_t} + 1
$$

latent frames. Causality has a second use: the clip can be encoded or decoded in chunks, carrying a small cache of features across the boundary, so memory does not grow with length.

### A worked example

Take Wan 2.2 A14B at 1280 × 720 with 81 frames (5 seconds at its 16 fps).

1. **Compress.** $T = 80/4 + 1 = 21$, height $720/8 = 90$, width $1280/8 = 160$. The latent is 16 × 21 × 90 × 160, about 4.8 million numbers instead of 224 million.
2. **Patchify.** The transformer groups latent cells 1 × 2 × 2 into tokens: $21 \times 45 \times 80 = 75{,}600$ tokens. One token covers 16 × 16 pixels and 4 frames.
3. **Attend.** Full self-attention compares every token with every other: $75{,}600^2 = 5.7$ billion pairs, per head, per layer, per step.

A 1-megapixel image in the same scheme is about 4,000 tokens. The clip has around 19 times more, and so around 340 times the attention work.

Models differ widely in how hard they compress. More compression means fewer tokens, which means speed, paid for with more channels and a harder job for the decoder.

| Model | VAE stride (t × h × w) | Channels | Patch | Pixels per token | Compression | Tokens, 5 s at 720p |
|---|---|---|---|---|---|---|
| Wan 2.2 A14B | 4 × 8 × 8 | 16 | 2 × 2 | 16 × 16 | 48× | 75,600 (16 fps) |
| HunyuanVideo 1.5 | 4 × 16 × 16 | 32 | 1 × 1 | 16 × 16 | 96× | 111,600 |
| Wan 2.2 TI2V-5B | 4 × 16 × 16 | 48 | 2 × 2 | 32 × 32 | 64× | 27,280 |
| MiniMax H3 | 4 × 16 × 16 | 24 | 2 × 2 | 32 × 32 | 128× | 27,280 |
| LTX-2 | 8 × 32 × 32 | 128 | 1 × 1 | 32 × 32 | 192× | 14,080 |

Compression here is $3\,s_t s_h s_w / C$, the ratio of pixel values to latent values. The 32-pixel models run at 1280 × 704, since both sides must be multiples of 32. H3 is listed at that size for comparison; its default is 768 pixels on the short side.

{% include lab.html id="video-latents" title="What a clip costs" caption="Switch from Wan 2.2 A14B to LTX-2 at the same size and length and compare the tokens. Then lengthen the clip: attention overtakes the other layers and pulls away, because it grows with the square of the length. The shaded frames show what the marked token can see; try the two cheaper attention patterns, whose cost grows roughly in step with length instead. Times assume a sustained 0.58 PFLOP/s, and one clip needs tens of passes." %}

## Attention over space and time

For $N$ tokens and attention width $d$, computing the scores and applying them costs about $4N^2d$ floating-point operations per layer, while the projections and feed-forward layers cost a constant amount per token. The first term wins once clips get long. In the worked example, one forward pass is 4.7 PFLOP of attention plus 1.8 PFLOP of everything else. Double the clip to 161 frames and the split becomes 17.9 and 3.5.

> **Check against a measurement.** The LTX-2 paper reports 22.3 s per step for Wan 2.2 14B on an H100 at 720p and 121 frames. The same arithmetic gives 12.9 PFLOP for that pass, so the card is sustaining 0.58 PFLOP/s, or 58% of its 0.99 PFLOP/s bfloat16 peak. That is a believable figure for well-optimised attention, and it is the rate the lab uses.

Storing the scores is out of the question: in half precision the 40 heads of a single layer would need 457 GB. Kernels such as FlashAttention compute them in tiles and never hold the whole matrix, so memory grows linearly with tokens while time still grows quadratically. This is why long clips become unbearably slow before they run out of memory.

The way to cut the time is to compare fewer pairs.

<figure class="fig fig--wide">
<svg viewBox="0 0 726 222" role="img" aria-label="Four attention masks for a clip of five frames with three tokens each: full, factorised, local window and causal">
  <text class="th" x="102" y="20" text-anchor="middle">Full 3D</text>
  <rect class="box" x="30" y="34" width="144" height="144"/>
  <rect class="f1" x="30.0" y="34.0" width="144.0" height="10.0"/>
  <rect class="f1" x="30.0" y="43.6" width="144.0" height="10.0"/>
  <rect class="f1" x="30.0" y="53.2" width="144.0" height="10.0"/>
  <rect class="f1" x="30.0" y="62.8" width="144.0" height="10.0"/>
  <rect class="f1" x="30.0" y="72.4" width="144.0" height="10.0"/>
  <rect class="f1" x="30.0" y="82.0" width="144.0" height="10.0"/>
  <rect class="f1" x="30.0" y="91.6" width="144.0" height="10.0"/>
  <rect class="f1" x="30.0" y="101.2" width="144.0" height="10.0"/>
  <rect class="f1" x="30.0" y="110.8" width="144.0" height="10.0"/>
  <rect class="f1" x="30.0" y="120.4" width="144.0" height="10.0"/>
  <rect class="f1" x="30.0" y="130.0" width="144.0" height="10.0"/>
  <rect class="f1" x="30.0" y="139.6" width="144.0" height="10.0"/>
  <rect class="f1" x="30.0" y="149.2" width="144.0" height="10.0"/>
  <rect class="f1" x="30.0" y="158.8" width="144.0" height="10.0"/>
  <rect class="f1" x="30.0" y="168.4" width="144.0" height="10.0"/>
  <path class="grid" d="M58.8 34v144M30 62.8h144M87.6 34v144M30 91.6h144M116.4 34v144M30 120.4h144M145.2 34v144M30 149.2h144"/>
  <text class="t2" x="102" y="198" text-anchor="middle">every token sees</text>
  <text class="t2" x="102" y="215" text-anchor="middle">every token: (TS)²</text>
  <text class="th" x="280" y="20" text-anchor="middle">Factorised</text>
  <rect class="box" x="208" y="34" width="144" height="144"/>
  <rect class="f1" x="208.0" y="34.0" width="38.4" height="10.0"/>
  <rect class="f1" x="265.6" y="34.0" width="9.6" height="10.0"/>
  <rect class="f1" x="294.4" y="34.0" width="9.6" height="10.0"/>
  <rect class="f1" x="323.2" y="34.0" width="9.6" height="10.0"/>
  <rect class="f1" x="208.0" y="43.6" width="28.8" height="10.0"/>
  <rect class="f1" x="246.4" y="43.6" width="9.6" height="10.0"/>
  <rect class="f1" x="275.2" y="43.6" width="9.6" height="10.0"/>
  <rect class="f1" x="304.0" y="43.6" width="9.6" height="10.0"/>
  <rect class="f1" x="332.8" y="43.6" width="9.6" height="10.0"/>
  <rect class="f1" x="208.0" y="53.2" width="28.8" height="10.0"/>
  <rect class="f1" x="256.0" y="53.2" width="9.6" height="10.0"/>
  <rect class="f1" x="284.8" y="53.2" width="9.6" height="10.0"/>
  <rect class="f1" x="313.6" y="53.2" width="9.6" height="10.0"/>
  <rect class="f1" x="342.4" y="53.2" width="9.6" height="10.0"/>
  <rect class="f1" x="208.0" y="62.8" width="9.6" height="10.0"/>
  <rect class="f1" x="236.8" y="62.8" width="38.4" height="10.0"/>
  <rect class="f1" x="294.4" y="62.8" width="9.6" height="10.0"/>
  <rect class="f1" x="323.2" y="62.8" width="9.6" height="10.0"/>
  <rect class="f1" x="217.6" y="72.4" width="9.6" height="10.0"/>
  <rect class="f1" x="236.8" y="72.4" width="28.8" height="10.0"/>
  <rect class="f1" x="275.2" y="72.4" width="9.6" height="10.0"/>
  <rect class="f1" x="304.0" y="72.4" width="9.6" height="10.0"/>
  <rect class="f1" x="332.8" y="72.4" width="9.6" height="10.0"/>
  <rect class="f1" x="227.2" y="82.0" width="38.4" height="10.0"/>
  <rect class="f1" x="284.8" y="82.0" width="9.6" height="10.0"/>
  <rect class="f1" x="313.6" y="82.0" width="9.6" height="10.0"/>
  <rect class="f1" x="342.4" y="82.0" width="9.6" height="10.0"/>
  <rect class="f1" x="208.0" y="91.6" width="9.6" height="10.0"/>
  <rect class="f1" x="236.8" y="91.6" width="9.6" height="10.0"/>
  <rect class="f1" x="265.6" y="91.6" width="38.4" height="10.0"/>
  <rect class="f1" x="323.2" y="91.6" width="9.6" height="10.0"/>
  <rect class="f1" x="217.6" y="101.2" width="9.6" height="10.0"/>
  <rect class="f1" x="246.4" y="101.2" width="9.6" height="10.0"/>
  <rect class="f1" x="265.6" y="101.2" width="28.8" height="10.0"/>
  <rect class="f1" x="304.0" y="101.2" width="9.6" height="10.0"/>
  <rect class="f1" x="332.8" y="101.2" width="9.6" height="10.0"/>
  <rect class="f1" x="227.2" y="110.8" width="9.6" height="10.0"/>
  <rect class="f1" x="256.0" y="110.8" width="38.4" height="10.0"/>
  <rect class="f1" x="313.6" y="110.8" width="9.6" height="10.0"/>
  <rect class="f1" x="342.4" y="110.8" width="9.6" height="10.0"/>
  <rect class="f1" x="208.0" y="120.4" width="9.6" height="10.0"/>
  <rect class="f1" x="236.8" y="120.4" width="9.6" height="10.0"/>
  <rect class="f1" x="265.6" y="120.4" width="9.6" height="10.0"/>
  <rect class="f1" x="294.4" y="120.4" width="38.4" height="10.0"/>
  <rect class="f1" x="217.6" y="130.0" width="9.6" height="10.0"/>
  <rect class="f1" x="246.4" y="130.0" width="9.6" height="10.0"/>
  <rect class="f1" x="275.2" y="130.0" width="9.6" height="10.0"/>
  <rect class="f1" x="294.4" y="130.0" width="28.8" height="10.0"/>
  <rect class="f1" x="332.8" y="130.0" width="9.6" height="10.0"/>
  <rect class="f1" x="227.2" y="139.6" width="9.6" height="10.0"/>
  <rect class="f1" x="256.0" y="139.6" width="9.6" height="10.0"/>
  <rect class="f1" x="284.8" y="139.6" width="38.4" height="10.0"/>
  <rect class="f1" x="342.4" y="139.6" width="9.6" height="10.0"/>
  <rect class="f1" x="208.0" y="149.2" width="9.6" height="10.0"/>
  <rect class="f1" x="236.8" y="149.2" width="9.6" height="10.0"/>
  <rect class="f1" x="265.6" y="149.2" width="9.6" height="10.0"/>
  <rect class="f1" x="294.4" y="149.2" width="9.6" height="10.0"/>
  <rect class="f1" x="323.2" y="149.2" width="28.8" height="10.0"/>
  <rect class="f1" x="217.6" y="158.8" width="9.6" height="10.0"/>
  <rect class="f1" x="246.4" y="158.8" width="9.6" height="10.0"/>
  <rect class="f1" x="275.2" y="158.8" width="9.6" height="10.0"/>
  <rect class="f1" x="304.0" y="158.8" width="9.6" height="10.0"/>
  <rect class="f1" x="323.2" y="158.8" width="28.8" height="10.0"/>
  <rect class="f1" x="227.2" y="168.4" width="9.6" height="10.0"/>
  <rect class="f1" x="256.0" y="168.4" width="9.6" height="10.0"/>
  <rect class="f1" x="284.8" y="168.4" width="9.6" height="10.0"/>
  <rect class="f1" x="313.6" y="168.4" width="38.4" height="10.0"/>
  <path class="grid" d="M236.8 34v144M208 62.8h144M265.6 34v144M208 91.6h144M294.4 34v144M208 120.4h144M323.2 34v144M208 149.2h144"/>
  <text class="t2" x="280" y="198" text-anchor="middle">same frame, then same</text>
  <text class="t2" x="280" y="215" text-anchor="middle">position: TS(T + S)</text>
  <text class="th" x="458" y="20" text-anchor="middle">Local window</text>
  <rect class="box" x="386" y="34" width="144" height="144"/>
  <rect class="f1" x="386.0" y="34.0" width="57.6" height="10.0"/>
  <rect class="f1" x="386.0" y="43.6" width="57.6" height="10.0"/>
  <rect class="f1" x="386.0" y="53.2" width="57.6" height="10.0"/>
  <rect class="f1" x="386.0" y="62.8" width="86.4" height="10.0"/>
  <rect class="f1" x="386.0" y="72.4" width="86.4" height="10.0"/>
  <rect class="f1" x="386.0" y="82.0" width="86.4" height="10.0"/>
  <rect class="f1" x="414.8" y="91.6" width="86.4" height="10.0"/>
  <rect class="f1" x="414.8" y="101.2" width="86.4" height="10.0"/>
  <rect class="f1" x="414.8" y="110.8" width="86.4" height="10.0"/>
  <rect class="f1" x="443.6" y="120.4" width="86.4" height="10.0"/>
  <rect class="f1" x="443.6" y="130.0" width="86.4" height="10.0"/>
  <rect class="f1" x="443.6" y="139.6" width="86.4" height="10.0"/>
  <rect class="f1" x="472.4" y="149.2" width="57.6" height="10.0"/>
  <rect class="f1" x="472.4" y="158.8" width="57.6" height="10.0"/>
  <rect class="f1" x="472.4" y="168.4" width="57.6" height="10.0"/>
  <path class="grid" d="M414.8 34v144M386 62.8h144M443.6 34v144M386 91.6h144M472.4 34v144M386 120.4h144M501.2 34v144M386 149.2h144"/>
  <text class="t2" x="458" y="198" text-anchor="middle">neighbouring frames</text>
  <text class="t2" x="458" y="215" text-anchor="middle">only: up to TS · wS</text>
  <text class="th" x="636" y="20" text-anchor="middle">Causal</text>
  <rect class="box" x="564" y="34" width="144" height="144"/>
  <rect class="f1" x="564.0" y="34.0" width="28.8" height="10.0"/>
  <rect class="f1" x="564.0" y="43.6" width="28.8" height="10.0"/>
  <rect class="f1" x="564.0" y="53.2" width="28.8" height="10.0"/>
  <rect class="f1" x="564.0" y="62.8" width="57.6" height="10.0"/>
  <rect class="f1" x="564.0" y="72.4" width="57.6" height="10.0"/>
  <rect class="f1" x="564.0" y="82.0" width="57.6" height="10.0"/>
  <rect class="f1" x="564.0" y="91.6" width="86.4" height="10.0"/>
  <rect class="f1" x="564.0" y="101.2" width="86.4" height="10.0"/>
  <rect class="f1" x="564.0" y="110.8" width="86.4" height="10.0"/>
  <rect class="f1" x="564.0" y="120.4" width="115.2" height="10.0"/>
  <rect class="f1" x="564.0" y="130.0" width="115.2" height="10.0"/>
  <rect class="f1" x="564.0" y="139.6" width="115.2" height="10.0"/>
  <rect class="f1" x="564.0" y="149.2" width="144.0" height="10.0"/>
  <rect class="f1" x="564.0" y="158.8" width="144.0" height="10.0"/>
  <rect class="f1" x="564.0" y="168.4" width="144.0" height="10.0"/>
  <path class="grid" d="M592.8 34v144M564 62.8h144M621.6 34v144M564 91.6h144M650.4 34v144M564 120.4h144M679.2 34v144M564 149.2h144"/>
  <text class="t2" x="636" y="198" text-anchor="middle">past and present: a</text>
  <text class="t2" x="636" y="215" text-anchor="middle">cache holds the past</text>
  <text class="t2" transform="translate(18 106) rotate(-90)" text-anchor="middle">query token</text>
</svg>
<figcaption>Which tokens attend to which, for a toy clip of T = 5 latent frames with S = 3 tokens each. Rows are queries, columns are the tokens they read, and grid lines separate frames. Filled area is the number of attention scores to compute.</figcaption>
</figure>

- **Full 3D attention** is the standard for quality. An object can move anywhere between two frames and still be matched directly. Wan, LTX-2 and most current models use it.
- **Factorised attention** alternates a spatial layer and a temporal layer. It is cheap, and it is how the first generation inflated image models into video models (AnimateDiff adds temporal layers to a frozen Stable Diffusion). Its weakness is in the picture: the temporal layer only links the *same position* across frames, so anything that moves by more than a patch is matched indirectly.
- **Windowed and sparse attention** keep only nearby or relevant blocks. HunyuanVideo 1.5 prunes the least useful key and value blocks in its sparse variant and reports a 1.87× end-to-end speedup for 10-second 720p clips.
- **Causal attention** lets each frame see only the past, which makes streaming possible (see [below](#autoregressive-and-streaming-models)).

Position is encoded with **3D rotary embeddings**: the channels of each query and key are divided into three groups, rotated by the time, height and width index. This is also what limits length. Past the durations seen in training, the time rotations take values the model has never met, and motion loops or freezes.

## Training and sampling

Current models are trained with **flow matching**. A clean latent $x_0$ and noise $\epsilon$ are mixed at a random level $\sigma \in [0, 1]$, and the network learns the direction from data to noise:

$$
x_\sigma = (1 - \sigma)\,x_0 + \sigma\,\epsilon, \qquad
\mathcal{L} = \mathbb{E}\,\big\lVert v_\theta(x_\sigma, \sigma, c) - (\epsilon - x_0) \big\rVert^2
$$

Sampling starts at $\sigma = 1$ and steps down to 0. The loss does not change for video; the choice of which noise levels to spend steps on does.

### Why video needs a larger timestep shift

Noise hides a small picture better than a large one. Average $n$ latent cells that show the same thing and the signal stays put while the noise shrinks by $\sqrt{n}$. A video has far more redundant cells than an image, so at a given $\sigma$ its layout is still visible, and the model spends its steps on noise levels where nothing is left to decide. To compensate, scale the noise-to-signal ratio by a **shift** $s$:

$$
\frac{\sigma'}{1 - \sigma'} = s\,\frac{\sigma}{1 - \sigma}
\quad\Longrightarrow\quad
\sigma' = \frac{s\,\sigma}{1 + (s - 1)\,\sigma}
$$

The averaging argument suggests that $s$ should grow with the square root of the token count. Published defaults are tuned by eye and are often larger.

<figure class="fig">
<svg viewBox="0 0 720 308" role="img" aria-label="Noise level against sampling step for timestep shifts of 1, 5 and 12, with the region above 0.875 marked as the high-noise expert">
  <rect class="w4" x="58" y="24" width="502" height="29.75"/>
  <path class="grid" d="M58 262.0H560"/>
  <text class="t2" x="50" y="266" text-anchor="end">0</text>
  <path class="grid" d="M58 202.5H560"/>
  <text class="t2" x="50" y="206.5" text-anchor="end">0.25</text>
  <path class="grid" d="M58 143.0H560"/>
  <text class="t2" x="50" y="147" text-anchor="end">0.5</text>
  <path class="grid" d="M58 83.5H560"/>
  <text class="t2" x="50" y="87.5" text-anchor="end">0.75</text>
  <path class="grid" d="M58 24.0H560"/>
  <text class="t2" x="50" y="28" text-anchor="end">1</text>
  <text class="t2" x="58" y="280" text-anchor="middle">0</text>
  <text class="t2" x="183.5" y="280" text-anchor="middle">10</text>
  <text class="t2" x="309" y="280" text-anchor="middle">20</text>
  <text class="t2" x="434.5" y="280" text-anchor="middle">30</text>
  <text class="t2" x="560" y="280" text-anchor="middle">40</text>
  <path class="axis" d="M58 24V262H560"/>
  <path class="s3" d="M58.0 24.0L70.5 30.0L83.1 35.9L95.7 41.8L108.2 47.8L120.8 53.8L133.3 59.7L145.8 65.7L158.4 71.6L170.9 77.5L183.5 83.5L196.1 89.5L208.6 95.4L221.2 101.3L233.7 107.3L246.2 113.2L258.8 119.2L271.4 125.2L283.9 131.1L296.4 137.1L309.0 143.0L321.6 148.9L334.1 154.9L346.6 160.8L359.2 166.8L371.8 172.8L384.3 178.7L396.9 184.7L409.4 190.6L421.9 196.6L434.5 202.5L447.1 208.4L459.6 214.4L472.1 220.3L484.7 226.3L497.2 232.2L509.8 238.2L522.4 244.2L534.9 250.1L547.5 256.1L560.0 262.0"/>
  <path class="s2" d="M58.0 24.0L70.5 25.2L83.1 26.5L95.7 27.8L108.2 29.2L120.8 30.6L133.3 32.1L145.8 33.7L158.4 35.3L170.9 37.1L183.5 38.9L196.1 40.8L208.6 42.8L221.2 44.9L233.7 47.1L246.2 49.5L258.8 52.0L271.4 54.7L283.9 57.5L296.4 60.5L309.0 63.7L321.6 67.1L334.1 70.8L346.6 74.7L359.2 78.9L371.8 83.5L384.3 88.5L396.9 93.8L409.4 99.7L421.9 106.2L434.5 113.2L447.1 121.1L459.6 129.8L472.1 139.5L484.7 150.4L497.2 162.8L509.8 177.0L522.4 193.3L534.9 212.4L547.5 235.0L560.0 262.0"/>
  <path class="s1" d="M58.0 24.0L70.5 24.5L83.1 25.0L95.7 25.6L108.2 26.2L120.8 26.8L133.3 27.4L145.8 28.1L158.4 28.9L170.9 29.6L183.5 30.4L196.1 31.3L208.6 32.2L221.2 33.2L233.7 34.2L246.2 35.3L258.8 36.5L271.4 37.8L283.9 39.2L296.4 40.7L309.0 42.3L321.6 44.1L334.1 46.0L346.6 48.1L359.2 50.4L371.8 53.0L384.3 55.9L396.9 59.1L409.4 62.7L421.9 66.9L434.5 71.6L447.1 77.1L459.6 83.5L472.1 91.1L484.7 100.3L497.2 111.7L509.8 126.0L522.4 144.6L534.9 169.9L547.5 206.0L560.0 262.0"/>
  <text class="th" x="301" y="157" text-anchor="end">shift 1</text>
  <text class="th" x="428.5" y="128.25" text-anchor="end">5</text>
  <text class="th" x="481.15" y="87.1282">shift 12</text>
  <text class="th" x="572" y="38">High-noise expert</text>
  <text class="t2" x="572" y="56">σ ≥ 0.875</text>
  <text class="th" x="572" y="119.2">Low-noise expert</text>
  <text class="t2" x="572" y="137.2">σ below 0.875</text>
  <text class="t2" x="309" y="300" text-anchor="middle">sampling step (of 40)</text>
  <text class="t2" x="58" y="14">noise level σ</text>
  <text class="t2" x="572" y="190">shift 1: 6 of 40 high</text>
  <text class="t2" x="572" y="210">shift 5: 17 of 40 high</text>
  <text class="t2" x="572" y="230">shift 12: 26 of 40 high</text>
</svg>
<figcaption>The same 40 uniform steps after shifting. At shift 12, the Wan 2.2 text-to-video default, 26 of the 40 steps land in the band where layout and motion are decided; without the shift only 6 would. The shaded band is the range handled by that model's high-noise expert.</figcaption>
</figure>

If a clip has weak or incoherent motion, raise the shift. If motion is good but texture is soft, lower it or add steps.

**Two experts.** Wan 2.2 A14B takes this split literally. It is two 14B networks: one for high noise, which decides composition and motion, and one for low noise, which refines detail. Only one runs at each step, so compute per step matches a single 14B model, but both sets of weights have to live somewhere.

**Guidance and distillation.** Classifier-free guidance runs the network twice per step, with and without the prompt. At 40 steps that is 80 passes, or about 15 minutes on an H100 for the worked example. Distilled variants fold guidance into the weights and cut the steps to between 4 and 12. At 8 passes the same clip takes about 90 seconds. The usual price is less varied motion, so explore with the distilled model and consider the full one for final shots.

## Conditioning

Everything the user supplies becomes either extra tokens or extra channels.

| Input | How it usually enters | What it fixes |
|---|---|---|
| Text | Cross-attention, or joint attention with text tokens in the sequence | Content, style, camera direction |
| First frame | Encoded by the VAE, then concatenated as extra channels with a mask, or placed as a clean first latent frame | Exact look of the opening |
| First and last frame | Same, at both ends | Start and destination; the model invents the path |
| Reference images | Extra tokens that are attended to but not denoised | Identity of a person, product or place |
| Reference video | Extra tokens, or control features | Motion, camera path or an edit source |
| Pose, depth, edges | Added control features, as in [ControlNet](controlnet.html) | Structure of every frame |
| Audio | Cross-attention or joint tokens aligned in time | Lip sync, rhythm |

Wan 2.2's image-to-video model shows the channel approach. Its input has 36 channels: 16 of noisy latent, 16 of encoded reference frame, and 4 of mask that say which frames are given. The 5B model takes the other route, setting the first latent frame to the clean image and telling the network that this one frame has zero noise.

Text encoders have grown to match the prompts. Wan uses a 5.7-billion-parameter UMT5 encoder, and MiniMax H3 reads its prompts through a 32B vision-language model. These models expect a paragraph, not a list of tags: subject, action in order, setting, light, lens and camera movement, and sound if the model makes it. The hosted tools typically rewrite short prompts into that form first.

## Generating sound with the picture

Until 2025 sound was added afterwards by a separate video-to-audio model. The leading models now generate both together, which is the only way a footstep or a syllable can influence the frame it belongs to.

LTX-2 is the best documented open example. It runs two transformers side by side: 14B parameters for video and 5B for audio. At every layer each stream cross-attends to the other. The two sequences have nothing in common except time, so only the time part of the rotary embedding is used between them.

<figure class="fig">
<svg viewBox="0 0 720 218" role="img" aria-label="Sixteen video latent frames above one hundred and twenty-six audio tokens on a shared five second time axis">
  <text class="th" x="108" y="66" text-anchor="end">Video</text>
  <text class="t2" x="108" y="84" text-anchor="end">880 per frame</text>
  <rect class="hot" x="120" y="46" width="2.628" height="46"/>
  <rect class="w1" x="124.6" y="46" width="35.02" height="46"/>
  <rect class="w1" x="161.7" y="46" width="35.02" height="46"/>
  <rect class="w1" x="198.7" y="46" width="35.02" height="46"/>
  <rect class="w1" x="235.7" y="46" width="35.02" height="46"/>
  <rect class="w1" x="272.7" y="46" width="35.02" height="46"/>
  <rect class="w1" x="309.8" y="46" width="35.02" height="46"/>
  <rect class="w1" x="346.8" y="46" width="35.02" height="46"/>
  <rect class="w1" x="383.8" y="46" width="35.02" height="46"/>
  <rect class="w1" x="420.8" y="46" width="35.02" height="46"/>
  <rect class="w1" x="457.9" y="46" width="35.02" height="46"/>
  <rect class="w1" x="494.9" y="46" width="35.02" height="46"/>
  <rect class="w1" x="531.9" y="46" width="35.02" height="46"/>
  <rect class="w1" x="568.9" y="46" width="35.02" height="46"/>
  <rect class="w1" x="606" y="46" width="35.02" height="46"/>
  <rect class="w1" x="643" y="46" width="35.02" height="46"/>
  <text class="th" x="108" y="140" text-anchor="end">Audio</text>
  <text class="t2" x="108" y="158" text-anchor="end">1 per 40 ms</text>
  <path class="s2" d="M122.2 126v36M126.7 126v36M131.1 126v36M135.6 126v36M140.0 126v36M144.4 126v36M148.9 126v36M153.3 126v36M157.8 126v36M162.2 126v36M166.7 126v36M171.1 126v36M175.5 126v36M180.0 126v36M184.4 126v36M188.9 126v36M193.3 126v36M197.8 126v36M202.2 126v36M206.6 126v36M211.1 126v36M215.5 126v36M220.0 126v36M224.4 126v36M228.9 126v36M233.3 126v36M237.7 126v36M242.2 126v36M246.6 126v36M251.1 126v36M255.5 126v36M260.0 126v36M264.4 126v36M268.8 126v36M273.3 126v36M277.7 126v36M282.2 126v36M286.6 126v36M291.1 126v36M295.5 126v36M299.9 126v36M304.4 126v36M308.8 126v36M313.3 126v36M317.7 126v36M322.2 126v36M326.6 126v36M331.0 126v36M335.5 126v36M339.9 126v36M344.4 126v36M348.8 126v36M353.3 126v36M357.7 126v36M362.1 126v36M366.6 126v36M371.0 126v36M375.5 126v36M379.9 126v36M384.4 126v36M388.8 126v36M393.2 126v36M397.7 126v36M402.1 126v36M406.6 126v36M411.0 126v36M415.5 126v36M419.9 126v36M424.3 126v36M428.8 126v36M433.2 126v36M437.7 126v36M442.1 126v36M446.6 126v36M451.0 126v36M455.4 126v36M459.9 126v36M464.3 126v36M468.8 126v36M473.2 126v36M477.7 126v36M482.1 126v36M486.5 126v36M491.0 126v36M495.4 126v36M499.9 126v36M504.3 126v36M508.8 126v36M513.2 126v36M517.6 126v36M522.1 126v36M526.5 126v36M531.0 126v36M535.4 126v36M539.9 126v36M544.3 126v36M548.7 126v36M553.2 126v36M557.6 126v36M562.1 126v36M566.5 126v36M571.0 126v36M575.4 126v36M579.8 126v36M584.3 126v36M588.7 126v36M593.2 126v36M597.6 126v36M602.1 126v36M606.5 126v36M610.9 126v36M615.4 126v36M619.8 126v36M624.3 126v36M628.7 126v36M633.2 126v36M637.6 126v36M642.0 126v36M646.5 126v36M650.9 126v36M655.4 126v36M659.8 126v36M664.3 126v36M668.7 126v36M673.2 126v36M677.6 126v36"/>
  <path class="axis" d="M120 186H680"/>
  <path class="axis" d="M120.0 186v6"/>
  <text class="t2" x="120" y="208" text-anchor="middle">0 s</text>
  <path class="axis" d="M231.1 186v6"/>
  <text class="t2" x="231.074" y="208" text-anchor="middle">1 s</text>
  <path class="axis" d="M342.1 186v6"/>
  <text class="t2" x="342.149" y="208" text-anchor="middle">2 s</text>
  <path class="axis" d="M453.2 186v6"/>
  <text class="t2" x="453.223" y="208" text-anchor="middle">3 s</text>
  <path class="axis" d="M564.3 186v6"/>
  <text class="t2" x="564.298" y="208" text-anchor="middle">4 s</text>
  <path class="axis" d="M675.4 186v6"/>
  <text class="t2" x="675.372" y="208" text-anchor="middle">5 s</text>
  <text class="t2" x="120" y="30">16 latent frames, 14,080 tokens</text>
  <text class="t2" x="120" y="116">126 audio tokens</text>
</svg>
<figcaption>One 121-frame clip at 1280 × 704 as LTX-2 sees it. The two streams have very different rates, so they are aligned by the timestamps in their position encodings, not by index. Sound adds under 1% to the token count.</figcaption>
</figure>

Others put all modalities in one sequence and one transformer. MiniMax H3 is a single 33B stream with separate modulation weights per modality. In both designs guidance can be applied separately to the text and to the other modality; LTX-2's defaults weight the text far more heavily for audio (7) than for video (3).

## Autoregressive and streaming models

A bidirectional model must finish the whole clip before showing any of it, and cannot continue past the length it was built for. An **autoregressive** model generates in order, one frame or chunk at a time, conditioned on what came before. With causal attention, the keys and values of finished frames go into a cache, as in a language model.

The term covers two families:

- **Token models** quantise video into discrete codes and predict them with a language-model transformer (VideoPoet, 2023). This is simple and multimodal by nature, but quantisation costs fidelity.
- **Autoregressive diffusion** predicts each chunk by denoising it, given earlier clean chunks. MAGI-1 worked in 24-frame chunks. Most real-time systems take this route.

Their characteristic problem is **exposure bias**. In training the model continues from real frames; in use it continues from its own, slightly wrong, frames. The errors feed back, and the picture drifts towards oversaturated, static or melted. The remedies form a progression:

1. **Diffusion Forcing** trains with a different noise level on each frame, so that imperfect history is familiar.
2. **Self Forcing** (NeurIPS 2025) goes further, rolling the model out on its own output during training and scoring the finished video. The authors report 17 fps with sub-second latency on one H100.
3. **Bounded memory** keeps a sliding window of recent frames, plus a few anchor frames from the start to hold colour and identity in place.

Once generation is faster than playback, the user can steer it. Interactive world models such as Google's Genie 4 stream 24 fps video that responds to controls. They trade the last bit of image quality for latency and persistence.

## The models, December 2026

This list ages in weeks. The Elo column is from the [Artificial Analysis](https://artificialanalysis.ai/video/leaderboard/text-to-video) text-to-video board (with audio), read on 22 December 2026.

### Open weights

| Model | Size | Output | Licence | Elo |
|---|---|---|---|---|
| **MiniMax H3** (Aug 2026) | 33B, of which 13B can be cached away for inference | 768p, 24 fps, 4-15 s, stereo sound | Community licence that **excludes the US, EU, UK and South Korea**, outputs included | 1161 |
| **LTX-2.5** (Aug 2026) | 22B video and audio | Up to 4K with upscaling, sound | Free below \$10M annual revenue, then paid | 933 |
| **MAGI-2 Preview** (Nov 2026) | 114B mixture of experts, 6B active | 1080p via a refiner, 10 s, sound | Apache 2.0; reference setup is 8 data-centre GPUs | not listed; the hosted MAGI-2 scores 1148 |
| **HunyuanVideo 1.5** (Nov 2025) | 8.3B | 720p, 24 fps, 5-10 s, silent; upscaler to 1080p | Community licence; excludes the EU, UK and South Korea | not listed |
| **Wan 2.2** (Jul 2025) | 2 × 14B, or 5B | 720p, 5 s, silent; speech and character-animation variants | Apache 2.0 | not listed |

Three points the table does not show:

- **"Open" is mostly a licence question.** The strongest downloadable model may not be used in the United States or the European Union without a separate agreement, and derivatives such as Hyperflow H3 inherit that. For unrestricted commercial work, Wan 2.2 remains the usual base, with the largest stock of LoRAs and control models.
- **Wan stopped being open.** Versions 2.5, 2.6, 2.7 and 3.0 are hosted only. Pages offering "Wan 3.0 weights" are not from Alibaba. Side projects are still released under Apache 2.0, most recently Wan2.2-Animate-2 in August 2026.
- **The gap is real but uneven.** H3 is within about 100 points of the best closed model. The next open family rated on this board, LTX-2.5, is some 230 points behind H3.

### Hosted

A selection from the top of the board. PixVerse V7 (1208) ranks between the first two rows.

| Model | Clip length | Notes |
|---|---|---|
| Muse Video 2 (Meta) | 4-30 s | Leads the board at 1260; 720p |
| HappyWan and Wan 3.0 (Alibaba) | up to 45 s and 30 s | 1197 and 1169 |
| Seedance 2.5 (ByteDance) | up to 30 s | 1151; accepts many image, video and audio references |
| Kling 4.0 (Kuaishou) | 3-30 s | 1142; stereo sound with lip sync |
| Gemini Omni Flash 1.2 (Google) | 3-15 s | 1148; edits by conversation over several turns |
| FLUX 3 (Black Forest Labs) | up to 20 s | 1134, and 1149 for FLUX 3 Max; open-weight version promised, not released |

List prices for a minute of finished video on that board run from about \$2.10 to \$34, with little relation to rank. Budget for the takes you discard as well: at one usable clip in four, multiply by four.

> **Hosted models disappear.** OpenAI announced the end of Sora in March 2026 and shut down the Sora 2 API on 24 September. The Veo 3.1 previews left the Gemini API on 22 October. Keep prompts, seeds, references and lossless outputs on your own storage, and put a thin adapter between your pipeline and any one vendor.
{: .warning }

## Memory arithmetic

Three things compete for GPU memory, at different times.

**Weights** are parameters times bytes: 2 bytes each in bfloat16, 1 in 8-bit formats, about 0.56 in the common 4-bit GGUF types.

<figure class="fig">
<svg viewBox="0 0 720 250" role="img" aria-label="Weight memory for Wan 2.2 A14B: 68.6 gigabytes with everything loaded, 28.6 with one stage at a time, 14.3 at eight bits and 8 at about 4.5 bits">
  <path class="edge dash" d="M299.6 28V222"/>
  <text class="t2" x="299.6" y="20" text-anchor="middle">16</text>
  <path class="edge dash" d="M344.4 28V222"/>
  <text class="t2" x="344.4" y="20" text-anchor="middle">24</text>
  <path class="edge dash" d="M389.2 28V222"/>
  <text class="t2" x="389.2" y="20" text-anchor="middle">32</text>
  <path class="edge dash" d="M478.8 28V222"/>
  <text class="t2" x="478.8" y="20" text-anchor="middle">48</text>
  <path class="edge dash" d="M658.0 28V222"/>
  <text class="t2" x="658" y="20" text-anchor="middle">80 GB</text>
  <text x="200" y="61" text-anchor="end">All loaded, bf16</text>
  <rect class="w4" x="210" y="40" width="63.84" height="32"/>
  <text class="t2" x="241.92" y="61" text-anchor="middle">text 11.4</text>
  <rect class="w1" x="273.8" y="40" width="160.2" height="32"/>
  <text class="t2" x="353.92" y="61" text-anchor="middle">high noise 28.6</text>
  <rect class="w2" x="434" y="40" width="160.2" height="32"/>
  <text class="t2" x="514.08" y="61" text-anchor="middle">low noise 28.6</text>
  <text x="200" y="107" text-anchor="end">One stage at a time, bf16</text>
  <rect class="w1" x="210" y="86" width="160.2" height="32"/>
  <text class="t2" x="290.08" y="107" text-anchor="middle">28.6</text>
  <text x="200" y="153" text-anchor="end">One stage at a time, 8-bit</text>
  <rect class="w1" x="210" y="132" width="80.08" height="32"/>
  <text class="t2" x="250.04" y="153" text-anchor="middle">14.3</text>
  <text x="200" y="199" text-anchor="end">One stage at a time, ~4.5-bit</text>
  <rect class="w1" x="210" y="178" width="44.8" height="32"/>
  <text class="t2" x="232.4" y="199" text-anchor="middle">8.0</text>
  <text class="t2" x="210" y="240">weights in GB; dashed lines are common card sizes</text>
</svg>
<figcaption>Weights only, for Wan 2.2 A14B (two 14.3B experts and a 5.7B-parameter text encoder). Running the stages in sequence saves more than halving the precision does. Activations and the VAE decode come on top.</figcaption>
</figure>

**Activations** scale with tokens. For Wan 2.2 at 720p and 81 frames, one hidden state is 75,600 tokens × 5,120 × 2 bytes = 0.77 GB. With queries, keys, values and the wider feed-forward layer alive at once, expect several gigabytes on top of the weights.

**Decoding** is the step that surprises people. The last stage of the Wan 2.1 decoder, which A14B uses, holds 96 channels at full resolution. For all 81 frames at once a single such feature map is 14.3 GB in half precision. Decoding four frames at a time with a causal cache brings it to 0.7 GB, and spatial tiling reduces it further.

In order of what to try first:

1. **Run the stages in sequence**: encode text, free the encoder, denoise, free the transformer, decode.
2. **Chunk and tile the VAE.** It costs little time. Overlap the tiles, or seams show in flat areas.
3. **Quantise the transformer** to 8-bit, then to 4-bit. Text encoders tolerate it better still.
4. **Swap blocks** between system RAM and the GPU. Clips take so long per step that a transfer over PCIe is a modest overhead: 28.6 GB at a realistic 25 GB/s adds just over a second to an 11-second pass.
5. **Reduce frames before resolution.** Both cut tokens, but a short 720p clip can be extended, while detail missing at 480p has to be invented by an upscaler.

[Optimization](optimization-guide.html) and [Model Compression](model-compression.html) cover quantisation and offloading in depth.

## A working process

Expensive steps go last. Most of the cost of a shot is in takes nobody uses, so make the takes cheap.

```mermaid
flowchart LR
    A["Still image<br/>of the opening"] --> B["Drafts: 480p,<br/>distilled, 4-8 steps"]
    B --> C{"Motion<br/>right?"}
    C -->|no| B
    C -->|yes| D["Final: full model,<br/>same prompt"]
    D --> E["Upscale"] --> F["Interpolate"] --> G["Grade, sound,<br/>encode"]
```

1. **Start from a still.** An image model gives finer control of composition and costs seconds. Image-to-video then only has to solve motion, and a shared set of stills keeps a sequence consistent.
2. **Draft small.** At 480p the worked example has 32,760 tokens and needs a quarter of the compute. Judge motion only.
3. **Do not expect the seed to transfer.** A different resolution means a different noise tensor, so the final is a new take. To preserve a draft exactly, upscale it with a video-to-video pass at low noise.
4. **Build scenes from shots.** Professional films cut every few seconds, and so can you. For a continuous take, extend from the last few frames, not from one: a single frame carries no velocity, and motion stutters at the join.
5. **Interpolate, then grade and encode.** [Output Formats](output-formats.html#video) covers frame rates, masters and codecs.

This runs the 5B Wan model through Diffusers. It fits a 24 GB card because the encoder, transformer and VAE take turns on the GPU.

```python
import torch
from diffusers import AutoencoderKLWan, WanPipeline
from diffusers.utils import export_to_video

repo = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
vae = AutoencoderKLWan.from_pretrained(repo, subfolder="vae", torch_dtype=torch.float32)
pipe = WanPipeline.from_pretrained(repo, vae=vae, torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()   # one component on the GPU at a time
pipe.vae.enable_tiling()

frames = pipe(
    prompt=(
        "A ceramic teapot on a wooden table by a rain-streaked window, late afternoon. "
        "Steam rises and drifts left. The camera pushes in slowly. Soft side light, 50mm lens."
    ),
    height=704, width=1280,       # multiples of 32
    num_frames=121,               # 4k + 1, about 5 s at 24 fps
    num_inference_steps=50,
    guidance_scale=5.0,
    generator=torch.Generator("cpu").manual_seed(7),
).frames[0]
export_to_video(frames, "teapot.mp4", fps=24)
```

For node graphs, LoRAs and control inputs, use [ComfyUI](comfyui-guide.html), which supports all of the open models above.

### When it goes wrong

| Symptom | Likely cause | Try |
|---|---|---|
| Almost no motion | Prompt describes a photograph; low shift; over-distilled model | Name the action and camera move; raise the shift; use the full model |
| Error about frame count, or silent trimming | Length is not $s_t k + 1$ | 81 or 121, not 80 or 120 |
| Smeared hands, wheels, rain | Motion too fast for the temporal stride | Slow the action; generate slow and retime |
| Identity drifts | Nothing pins it down | Reference images, first and last frame, or a character LoRA |
| Flash or colour jump at a join | Extension from one frame, or repeated lossy decode and encode | Overlap several frames; pass latents or lossless frames; match colour |
| Grid or seams in flat areas | VAE tiles too small | Larger tiles, more overlap |
| Out of memory at the very end | Decoder, not transformer | Tiled and chunked decode |

## Evaluation

No single number captures a good video, and the older metrics can be gamed.

**Fréchet Video Distance** compares feature statistics of generated and real clips. Ge and colleagues (CVPR 2024) showed that it responds mostly to the quality of individual frames: strong temporal corruption barely moves it. Treat it as a coarse regression test within one project.

**VBench** scores separate properties such as subject consistency, flicker, motion smoothness and dynamic degree. Read them together, because a frozen image scores perfectly on consistency. **VBench-2.0** adds harder questions in five groups (human fidelity, controllability, creativity, physics, commonsense), judged partly by vision-language models.

**Human preference** decides the public leaderboards. On the usual Elo scale, a rating gap $\Delta$ means the stronger model wins a pairwise vote with probability

$$
p = \frac{1}{1 + 10^{-\Delta/400}}
$$

so H3 at 1161 against LTX-2.5 at 933 predicts about 79% of votes. That also means roughly one comparison in five goes the other way. Voters see short clips from generic prompts, which says little about your characters or your style.

For your own decisions, a small private test is worth more. Fix 20 to 30 prompts from real work, include a few that stress hands, text, crowds, occlusion and a turn of the camera, generate several seeds of each, and compare pairs blind. Record the fraction of *usable* clips. Together with price per attempt it gives cost per usable second, which is the number that matters.

Physics deserves its own check. These models learn what motion looks like, not why it happens, so watch object permanence behind occluders, liquid levels, contact and counts. Plausible frames can add up to an impossible event.

## Consent, provenance and law

Video of a real person doing something they did not do is the main way this technology hurts people. The working rules are short:

- **Get written consent** before generating a recognisable person's likeness or voice, covering the uses, the duration and how to withdraw. A public photograph is not consent.
- **Never** make sexual content of a real person without consent, or sexual content involving minors in any form.
- **Label** realistic synthetic footage where viewers first meet it, not in a caption they may never open.
- **Keep records**: model and version, prompts, references and their rights, and who approved what.

The legal position as of December 2026, in outline and not as advice:

| Where | Rule |
|---|---|
| EU | AI Act Article 50 has applied since 2 August 2026. Deployers must disclose deepfakes; providers must mark output in machine-readable form. Systems already on the market had until 2 December 2026 for the marking duty |
| US, federal | The TAKE IT DOWN Act makes it a crime to publish non-consensual intimate imagery, including AI-made. Since 19 May 2026, covered platforms must remove it within 48 hours of a valid request |
| US, likeness | The NO FAKES Act, a federal right over digital replicas, passed the Senate Judiciary Committee in June 2026 but was not law at last check (late October). Several states have their own statutes |

Technically, provenance rests on signed metadata (C2PA) plus an invisible watermark such as SynthID, which marks every frame. Neither proves that unmarked footage is real. Open models can be run without either, and metadata is lost in most re-uploads. [Output Formats](output-formats.html#provenance-and-ai-disclosure) explains how to attach and check both.

## See also

- [Diffusion Fundamentals](stable-diffusion-fundamentals.html): noise, latents, guidance and samplers.
- [Output Formats](output-formats.html): frame rates, masters, codecs and content credentials.
- [Advanced Techniques](advanced-techniques.html): few-step models, upscaling and multi-stage workflows.
- [LoRA Training](lora-training.html): teaching a model a character or style.
- [Optimization](optimization-guide.html): offloading, attention kernels and caching.
