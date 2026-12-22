---
layout: docs
title: "AI/ML: Model Compression"
description: "How quantization, pruning, distillation and low-rank factorization make a trained network smaller, measured on real weights, and which of them make it faster."
permalink: /docs/ai-ml/model-compression.html
---

A trained network holds far more precision and often more structure than its task needs. Compression removes the excess in four ways: **quantization** stores numbers in fewer bits, **pruning** deletes weights, **distillation** trains a smaller network to imitate the large one, and **low-rank factorization** replaces a matrix by two thin ones. This page explains each from the inside, using weights from a real language model where possible, so that you can predict which will work on your model and which will only look good on paper. For running a model that has already been compressed, see [Optimization](optimization-guide.html).

| Technique | Typical reduction | Faster when | Needs |
|-----------|-------------------|-------------|-------|
| [Quantization](#quantization) | 2 to 4 times against 16-bit | The model waits for memory, or the chip has low-precision units | Minutes to hours |
| [Pruning](#pruning) | 1.3 to 3 times | Whole rows, heads or layers go | Fine-tuning, for more than mild pruning |
| [Distillation](#knowledge-distillation) | Whatever size you choose | Always: the student is just a smaller model | A training run |
| [Low-rank factorization](#low-rank-factorization) | Up to 2 times per layer | The rank is well below half the width | Usually fine-tuning |

Start with quantization. It is the cheapest and gives the most for the least damage, and the others can be added when it is not enough.

Judge all of them by wall-clock time and memory on the target device, along with accuracy on your task. Parameter counts and FLOPs mislead in both directions: a network with 80% scattered zeros has a fifth of the FLOPs and runs no faster on ordinary kernels, while 4-bit weights leave the FLOPs unchanged and more than double the speed of an LLM that was waiting for memory.

## Quantization

### The affine quantization map

A real value $r$ becomes an integer $q$ through a **scale** $S$ and a **zero-point** $Z$, and comes back as $\hat r$:

$$
q = \mathrm{clamp}\!\left(\mathrm{round}\!\left(\frac{r}{S}\right) + Z,\; q_{\min},\; q_{\max}\right), \qquad \hat{r} = S\,(q - Z)
$$

**Symmetric** quantization fixes $Z = 0$ and, for signed INT8, sets $S = \max\lvert r \rvert / 127$. It suits weights, which are centered on zero. **Asymmetric** quantization uses the zero-point to cover a lopsided range such as the outputs of a ReLU. For unsigned 8-bit values

$$
S = \frac{r_{\max} - r_{\min}}{255}, \qquad Z = \mathrm{round}\!\left(-\frac{r_{\min}}{S}\right)
$$

*Example.* With $\max\lvert r\rvert = 0.5$ and INT4 (levels $-7$ to $7$), $S = 0.0714$. The weight $0.12$ is $1.68$ steps, rounds to $2$ and returns as $0.143$. The weight $0.03$ rounds to $0$ and is gone.

Values inside the range suffer rounding error, at most half a step. Values outside are clipped. A smaller scale reduces the first and increases the second, so the best range is often narrower than the full one, particularly at few bits.

### Granularity

One scale has to serve every weight that shares it, and a single large weight stretches it for all of them. How many weights share a scale is therefore the main design decision.

{% include lab.html id="quantization" title="Quantizing real weights" caption="2,048 weights from a feed-forward layer of Qwen2.5-1.5B. One INT4 scale for all of them leaves nearly every weight at zero, because one weight in the last row is six times larger than anything in the other rows. Give each row its own scale, then each group of 32. Go back to one per tensor and shrink the range covered: clipping the outlier helps the others, up to a point." %}

The same comparison over the complete matrix:

<figure class="fig fig--wide">
<svg viewBox="0 0 720 360" role="img" aria-label="Signal to quantization noise ratio of one language-model weight matrix under nine schemes">
  <path class="grid" d="M230 30V318"/>
  <text class="t2" x="230" y="336" text-anchor="middle">0</text>
  <path class="grid" d="M310 30V318"/>
  <text class="t2" x="310" y="336" text-anchor="middle">10</text>
  <path class="grid" d="M390 30V318"/>
  <text class="t2" x="390" y="336" text-anchor="middle">20</text>
  <path class="grid" d="M470 30V318"/>
  <text class="t2" x="470" y="336" text-anchor="middle">30</text>
  <path class="grid" d="M550 30V318"/>
  <text class="t2" x="550" y="336" text-anchor="middle">40</text>
  <path class="grid" d="M630 30V318"/>
  <text class="t2" x="630" y="336" text-anchor="middle">50</text>
  <text class="t2" x="430" y="355" text-anchor="middle">signal-to-noise ratio (dB); every 20 dB is a tenfold smaller error</text>
  <text class="t2" x="712" y="20" text-anchor="end">round to zero</text>
  <text x="220" y="51" text-anchor="end">INT8, one scale per tensor</text>
  <rect class="w1" x="230" y="34" width="184" height="22" rx="2"/>
  <text class="t2" x="422" y="50">23.0</text>
  <text class="t2" x="712" y="50" text-anchor="end">10.9%</text>
  <text x="220" y="83" text-anchor="end">INT8, one per row</text>
  <rect class="w1" x="230" y="66" width="297.6" height="22" rx="2"/>
  <text class="t2" x="535.6" y="82">37.2</text>
  <text class="t2" x="712" y="82" text-anchor="end">2.1%</text>
  <text x="220" y="115" text-anchor="end">INT8, one per 128 weights</text>
  <rect class="w1" x="230" y="98" width="340.8" height="22" rx="2"/>
  <text class="t2" x="578.8" y="114">42.6</text>
  <text class="t2" x="712" y="114" text-anchor="end">1.1%</text>
  <text x="220" y="147" text-anchor="end">INT4, one scale per tensor</text>
  <rect class="w2" x="230" y="130" width="5.6" height="22" rx="2"/>
  <text class="t2" x="243.6" y="146">0.7</text>
  <text class="t2" x="712" y="146" text-anchor="end">97.0%</text>
  <text x="220" y="179" text-anchor="end">INT4, one per row</text>
  <rect class="w2" x="230" y="162" width="97.6" height="22" rx="2"/>
  <text class="t2" x="335.6" y="178">12.2</text>
  <text class="t2" x="712" y="178" text-anchor="end">34.2%</text>
  <text x="220" y="211" text-anchor="end">INT4, one per 128 weights</text>
  <rect class="w2" x="230" y="194" width="140" height="22" rx="2"/>
  <text class="t2" x="378" y="210">17.5</text>
  <text class="t2" x="712" y="210" text-anchor="end">19.2%</text>
  <text x="220" y="243" text-anchor="end">INT4, one per 32 weights</text>
  <rect class="w2" x="230" y="226" width="156.8" height="22" rx="2"/>
  <text class="t2" x="394.8" y="242">19.6</text>
  <text class="t2" x="712" y="242" text-anchor="end">15.0%</text>
  <text x="220" y="275" text-anchor="end">MXFP4 (32, power of two)</text>
  <rect class="w2" x="230" y="258" width="147.2" height="22" rx="2"/>
  <text class="t2" x="385.2" y="274">18.4</text>
  <text x="220" y="307" text-anchor="end">NVFP4 (16, FP8 scale)</text>
  <rect class="w2" x="230" y="290" width="164" height="22" rx="2"/>
  <text class="t2" x="402" y="306">20.5</text>
</svg>
<figcaption>Measured on the <code>down_proj</code> matrix of layer 14 of Qwen2.5-1.5B (1536 × 8960, standard deviation 0.026, largest weight 0.83), with symmetric max-abs scales and no calibration. With one INT4 scale the step is 0.118, so 97% of the weights round to zero and the layer is destroyed. Granularity matters more than anything else at 4 bits.</figcaption>
</figure>

| One scale per | Overhead | Used for |
|---------------|----------|----------|
| Tensor | None | INT8 activations on simple hardware |
| Row or channel | Negligible | INT8 and FP8 weights |
| Token (computed at run time) | Small | INT8 activations in transformers |
| Group of 16 to 128 | 0.1 to 1 bit per weight | Everything at 4 bits: GPTQ, AWQ, GGUF, MXFP4, NVFP4 |

### Number formats

<figure class="fig fig--wide">
<svg viewBox="0 0 720 400" role="img" aria-label="Bit layouts of eight number formats drawn to scale, and the storage of one MXFP4 and one NVFP4 block">
  <text class="t2" x="112" y="16" text-anchor="middle">sign</text>
  <text class="t2" x="176" y="16" text-anchor="middle">exponent</text>
  <text class="t2" x="400" y="16" text-anchor="middle">mantissa</text>
  <text class="t2" x="712" y="16" text-anchor="end">largest value</text>
  <text x="94" y="43" text-anchor="end">FP32</text>
  <rect class="w3" x="104" y="26" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="119" y="26" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="134" y="26" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="149" y="26" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="164" y="26" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="179" y="26" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="194" y="26" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="209" y="26" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="224" y="26" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="239" y="26" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="254" y="26" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="269" y="26" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="284" y="26" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="299" y="26" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="314" y="26" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="329" y="26" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="344" y="26" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="359" y="26" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="374" y="26" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="389" y="26" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="404" y="26" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="419" y="26" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="434" y="26" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="449" y="26" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="464" y="26" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="479" y="26" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="494" y="26" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="509" y="26" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="524" y="26" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="539" y="26" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="554" y="26" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="569" y="26" width="13.5" height="24" rx="1"/>
  <text class="t2" x="712" y="43" text-anchor="end">3.4 × 10³⁸</text>
  <text x="94" y="77" text-anchor="end">BF16</text>
  <rect class="w3" x="104" y="60" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="119" y="60" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="134" y="60" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="149" y="60" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="164" y="60" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="179" y="60" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="194" y="60" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="209" y="60" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="224" y="60" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="239" y="60" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="254" y="60" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="269" y="60" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="284" y="60" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="299" y="60" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="314" y="60" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="329" y="60" width="13.5" height="24" rx="1"/>
  <text class="t2" x="712" y="77" text-anchor="end">3.4 × 10³⁸</text>
  <text x="94" y="111" text-anchor="end">FP16</text>
  <rect class="w3" x="104" y="94" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="119" y="94" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="134" y="94" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="149" y="94" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="164" y="94" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="179" y="94" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="194" y="94" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="209" y="94" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="224" y="94" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="239" y="94" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="254" y="94" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="269" y="94" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="284" y="94" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="299" y="94" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="314" y="94" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="329" y="94" width="13.5" height="24" rx="1"/>
  <text class="t2" x="712" y="111" text-anchor="end">65,504</text>
  <text x="94" y="145" text-anchor="end">FP8 E5M2</text>
  <rect class="w3" x="104" y="128" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="119" y="128" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="134" y="128" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="149" y="128" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="164" y="128" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="179" y="128" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="194" y="128" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="209" y="128" width="13.5" height="24" rx="1"/>
  <text class="t2" x="712" y="145" text-anchor="end">57,344</text>
  <text x="94" y="179" text-anchor="end">FP8 E4M3</text>
  <rect class="w3" x="104" y="162" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="119" y="162" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="134" y="162" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="149" y="162" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="164" y="162" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="179" y="162" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="194" y="162" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="209" y="162" width="13.5" height="24" rx="1"/>
  <text class="t2" x="712" y="179" text-anchor="end">448</text>
  <text x="94" y="213" text-anchor="end">FP4 E2M1</text>
  <rect class="w3" x="104" y="196" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="119" y="196" width="13.5" height="24" rx="1"/>
  <rect class="w2" x="134" y="196" width="13.5" height="24" rx="1"/>
  <rect class="w1" x="149" y="196" width="13.5" height="24" rx="1"/>
  <text class="t2" x="712" y="213" text-anchor="end">6</text>
  <path class="grid" d="M8 240H712"/>
  <text x="94" y="283" text-anchor="end">MXFP4</text>
  <rect class="w4" x="104" y="266" width="32.6" height="24" rx="1"/>
  <text class="t2" x="104" y="308">32 values + one 8-bit power-of-two scale = 136 bits, 4.25 per value</text>
  <rect class="w1" x="137.6" y="266" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="154.4" y="266" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="171.2" y="266" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="188" y="266" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="204.8" y="266" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="221.6" y="266" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="238.4" y="266" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="255.2" y="266" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="272" y="266" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="288.8" y="266" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="305.6" y="266" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="322.4" y="266" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="339.2" y="266" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="356" y="266" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="372.8" y="266" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="389.6" y="266" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="406.4" y="266" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="423.2" y="266" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="440" y="266" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="456.8" y="266" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="473.6" y="266" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="490.4" y="266" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="507.2" y="266" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="524" y="266" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="540.8" y="266" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="557.6" y="266" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="574.4" y="266" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="591.2" y="266" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="608" y="266" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="624.8" y="266" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="641.6" y="266" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="658.4" y="266" width="15.3" height="24" rx="1"/>
  <text x="94" y="349" text-anchor="end">NVFP4</text>
  <rect class="w4" x="104" y="332" width="32.6" height="24" rx="1"/>
  <text class="t2" x="104" y="374">16 values + one FP8 scale = 72 bits, 4.5 per value (plus one FP32 per tensor)</text>
  <rect class="w1" x="137.6" y="332" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="154.4" y="332" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="171.2" y="332" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="188" y="332" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="204.8" y="332" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="221.6" y="332" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="238.4" y="332" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="255.2" y="332" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="272" y="332" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="288.8" y="332" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="305.6" y="332" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="322.4" y="332" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="339.2" y="332" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="356" y="332" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="372.8" y="332" width="15.3" height="24" rx="1"/>
  <rect class="w1" x="389.6" y="332" width="15.3" height="24" rx="1"/>
</svg>
<figcaption>Top: bits per number, to scale. BF16 keeps the exponent of FP32 and gives up mantissa, so it almost never overflows. Bottom: a 4-bit value has only eight magnitudes (0, 0.5, 1, 1.5, 2, 3, 4, 6), so it is useful only with a scale (left, first cell) shared by a small block.</figcaption>
</figure>

**FP16 against BF16.** Same size, different split. BF16 has the range of FP32 and three fewer mantissa bits than FP16. Networks care more about range, so BF16 is the default for training and inference.

**FP8.** E4M3 is used for weights and activations, E5M2, with more range, mostly for gradients. Compared with INT8, FP8 spaces its levels logarithmically, which suits data with outliers, so it usually needs less calibration.

**FP4.** Values share a scale per block, and Blackwell tensor cores apply that scale themselves, so FP4 is a format to compute in and not only to store. MXFP4 is an open standard also implemented by AMD. NVFP4 has smaller blocks and a finer scale, which is worth about 2 dB in the chart above. NVIDIA [reports](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) that quantizing DeepSeek-R1-0528 from FP8 to NVFP4 moved six of seven benchmark scores by at most one point.

**INT4 weights** need no special hardware. The kernel unpacks them to 16 bits just before multiplying.

### Weight-only against weight-and-activation

**Weight-only** schemes (written W4A16) store weights in few bits and compute in 16. They save memory and memory traffic, which is what limits a language model generating text for one user.

**Weight-and-activation** schemes (W8A8, FP8, W4A4) also run the arithmetic in low precision. That is what speeds up compute-bound work: diffusion, long prompts, large batches. It is harder, because transformer activations have a few channels that are far larger than all others, and one scale cannot serve both. Three remedies recur:

- **Move the outliers.** SmoothQuant divides the large activation channels by a factor and multiplies the matching weights by it. The product is unchanged, and the activations become easy to quantize.
- **Spread them.** QuaRot and SpinQuant rotate the activations with an orthogonal matrix, so that the energy of one large channel is shared by all. The rotation is undone in the next weight matrix.
- **Set them aside.** SVDQuant keeps the dominant directions in a small 16-bit branch and quantizes the remainder to 4 bits.

### Post-training quantization

Post-training quantization (PTQ) works on a finished model:

- **Dynamic:** weights are quantized in advance and activation scales are computed per token as the model runs. It needs no data, and is the usual choice for transformers.
- **Static:** activation ranges are measured beforehand on a few hundred representative inputs. It has no run-time overhead, and is the usual choice for convolutional networks and phone chips.
- **Reconstruction:** do better than rounding each weight to its nearest level. **GPTQ** quantizes a layer column by column and adjusts the columns still to come, so that they cancel the error already made. **AWQ** finds the few input channels that carry large activations and scales them so that they are rounded more finely. Both need a small calibration set and one GPU.

The idea behind both is that weights matter in proportion to the inputs they multiply. The signal-to-noise figures above treat all weights alike. They show which *formats* are hopeless, but they do not rank good methods; for that, measure the model's output.

### Quantization-aware training

When PTQ loses too much, usually at 4 bits or below or in an already compact model, let the network adapt. Quantization-aware training (QAT) rounds the weights in the forward pass. Rounding has zero gradient almost everywhere, so the backward pass pretends it was the identity, which is called the **straight-through estimator**:

$$
\frac{\partial\, \mathrm{round}(x)}{\partial x} \approx 1
$$

In PyTorch the whole trick is one line: `w_q = w + (quantize(w) - w).detach()`. The value is quantized, and the gradient flows to `w`. QAT costs a fine-tuning run. Some model families publish checkpoints made this way (Google's Gemma 3 QAT builds, for example), and those are preferable to someone else's PTQ of the same model.

### Example: quantization in PyTorch with torchao

```python
import torch
from torch import nn
from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_

model = nn.Sequential(nn.Linear(256, 1024), nn.ReLU(), nn.Linear(1024, 256)).eval()
x = torch.randn(64, 256)

with torch.no_grad():
    before = model(x)
    quantize_(model, Int8DynamicActivationInt8WeightConfig())   # edits the model in place
    after = model(x)

print(f"relative error: {(after - before).norm() / before.norm():.3f}")   # about 0.01
```

`Int4WeightOnlyConfig(group_size=32)` gives 4-bit weights in groups, on a GPU. The older `torch.ao.quantization` functions are deprecated in favor of this library. To produce checkpoints for vLLM or SGLang, use **LLM Compressor** (GPTQ, AWQ, FP8, NVFP4) or NVIDIA's **Model Optimizer**.

## Pruning

### Unstructured, semi-structured, structured

<figure class="fig fig--wide">
<svg viewBox="0 0 720 250" role="img" aria-label="The same 8 by 12 weight matrix pruned to half its weights in three patterns: scattered, two of every four, and whole rows">
  <text class="th" x="18" y="22">Unstructured</text>
  <rect class="box" x="18" y="36" width="15" height="15" rx="2"/>
  <rect class="w1" x="35" y="36" width="15" height="15" rx="2"/>
  <rect class="w1" x="52" y="36" width="15" height="15" rx="2"/>
  <rect class="w1" x="69" y="36" width="15" height="15" rx="2"/>
  <rect class="w1" x="86" y="36" width="15" height="15" rx="2"/>
  <rect class="w1" x="103" y="36" width="15" height="15" rx="2"/>
  <rect class="box" x="120" y="36" width="15" height="15" rx="2"/>
  <rect class="box" x="137" y="36" width="15" height="15" rx="2"/>
  <rect class="box" x="154" y="36" width="15" height="15" rx="2"/>
  <rect class="w1" x="171" y="36" width="15" height="15" rx="2"/>
  <rect class="w1" x="188" y="36" width="15" height="15" rx="2"/>
  <rect class="box" x="205" y="36" width="15" height="15" rx="2"/>
  <rect class="box" x="18" y="53" width="15" height="15" rx="2"/>
  <rect class="w1" x="35" y="53" width="15" height="15" rx="2"/>
  <rect class="box" x="52" y="53" width="15" height="15" rx="2"/>
  <rect class="box" x="69" y="53" width="15" height="15" rx="2"/>
  <rect class="w1" x="86" y="53" width="15" height="15" rx="2"/>
  <rect class="w1" x="103" y="53" width="15" height="15" rx="2"/>
  <rect class="box" x="120" y="53" width="15" height="15" rx="2"/>
  <rect class="box" x="137" y="53" width="15" height="15" rx="2"/>
  <rect class="w1" x="154" y="53" width="15" height="15" rx="2"/>
  <rect class="w1" x="171" y="53" width="15" height="15" rx="2"/>
  <rect class="w1" x="188" y="53" width="15" height="15" rx="2"/>
  <rect class="w1" x="205" y="53" width="15" height="15" rx="2"/>
  <rect class="box" x="18" y="70" width="15" height="15" rx="2"/>
  <rect class="w1" x="35" y="70" width="15" height="15" rx="2"/>
  <rect class="box" x="52" y="70" width="15" height="15" rx="2"/>
  <rect class="w1" x="69" y="70" width="15" height="15" rx="2"/>
  <rect class="w1" x="86" y="70" width="15" height="15" rx="2"/>
  <rect class="w1" x="103" y="70" width="15" height="15" rx="2"/>
  <rect class="box" x="120" y="70" width="15" height="15" rx="2"/>
  <rect class="w1" x="137" y="70" width="15" height="15" rx="2"/>
  <rect class="w1" x="154" y="70" width="15" height="15" rx="2"/>
  <rect class="w1" x="171" y="70" width="15" height="15" rx="2"/>
  <rect class="box" x="188" y="70" width="15" height="15" rx="2"/>
  <rect class="box" x="205" y="70" width="15" height="15" rx="2"/>
  <rect class="box" x="18" y="87" width="15" height="15" rx="2"/>
  <rect class="w1" x="35" y="87" width="15" height="15" rx="2"/>
  <rect class="w1" x="52" y="87" width="15" height="15" rx="2"/>
  <rect class="w1" x="69" y="87" width="15" height="15" rx="2"/>
  <rect class="w1" x="86" y="87" width="15" height="15" rx="2"/>
  <rect class="box" x="103" y="87" width="15" height="15" rx="2"/>
  <rect class="w1" x="120" y="87" width="15" height="15" rx="2"/>
  <rect class="w1" x="137" y="87" width="15" height="15" rx="2"/>
  <rect class="w1" x="154" y="87" width="15" height="15" rx="2"/>
  <rect class="box" x="171" y="87" width="15" height="15" rx="2"/>
  <rect class="w1" x="188" y="87" width="15" height="15" rx="2"/>
  <rect class="w1" x="205" y="87" width="15" height="15" rx="2"/>
  <rect class="box" x="18" y="104" width="15" height="15" rx="2"/>
  <rect class="w1" x="35" y="104" width="15" height="15" rx="2"/>
  <rect class="w1" x="52" y="104" width="15" height="15" rx="2"/>
  <rect class="box" x="69" y="104" width="15" height="15" rx="2"/>
  <rect class="box" x="86" y="104" width="15" height="15" rx="2"/>
  <rect class="box" x="103" y="104" width="15" height="15" rx="2"/>
  <rect class="box" x="120" y="104" width="15" height="15" rx="2"/>
  <rect class="box" x="137" y="104" width="15" height="15" rx="2"/>
  <rect class="box" x="154" y="104" width="15" height="15" rx="2"/>
  <rect class="box" x="171" y="104" width="15" height="15" rx="2"/>
  <rect class="box" x="188" y="104" width="15" height="15" rx="2"/>
  <rect class="box" x="205" y="104" width="15" height="15" rx="2"/>
  <rect class="box" x="18" y="121" width="15" height="15" rx="2"/>
  <rect class="box" x="35" y="121" width="15" height="15" rx="2"/>
  <rect class="w1" x="52" y="121" width="15" height="15" rx="2"/>
  <rect class="w1" x="69" y="121" width="15" height="15" rx="2"/>
  <rect class="w1" x="86" y="121" width="15" height="15" rx="2"/>
  <rect class="box" x="103" y="121" width="15" height="15" rx="2"/>
  <rect class="w1" x="120" y="121" width="15" height="15" rx="2"/>
  <rect class="w1" x="137" y="121" width="15" height="15" rx="2"/>
  <rect class="box" x="154" y="121" width="15" height="15" rx="2"/>
  <rect class="box" x="171" y="121" width="15" height="15" rx="2"/>
  <rect class="box" x="188" y="121" width="15" height="15" rx="2"/>
  <rect class="w1" x="205" y="121" width="15" height="15" rx="2"/>
  <rect class="w1" x="18" y="138" width="15" height="15" rx="2"/>
  <rect class="w1" x="35" y="138" width="15" height="15" rx="2"/>
  <rect class="box" x="52" y="138" width="15" height="15" rx="2"/>
  <rect class="w1" x="69" y="138" width="15" height="15" rx="2"/>
  <rect class="box" x="86" y="138" width="15" height="15" rx="2"/>
  <rect class="box" x="103" y="138" width="15" height="15" rx="2"/>
  <rect class="box" x="120" y="138" width="15" height="15" rx="2"/>
  <rect class="w1" x="137" y="138" width="15" height="15" rx="2"/>
  <rect class="w1" x="154" y="138" width="15" height="15" rx="2"/>
  <rect class="w1" x="171" y="138" width="15" height="15" rx="2"/>
  <rect class="box" x="188" y="138" width="15" height="15" rx="2"/>
  <rect class="w1" x="205" y="138" width="15" height="15" rx="2"/>
  <rect class="box" x="18" y="155" width="15" height="15" rx="2"/>
  <rect class="box" x="35" y="155" width="15" height="15" rx="2"/>
  <rect class="w1" x="52" y="155" width="15" height="15" rx="2"/>
  <rect class="box" x="69" y="155" width="15" height="15" rx="2"/>
  <rect class="box" x="86" y="155" width="15" height="15" rx="2"/>
  <rect class="w1" x="103" y="155" width="15" height="15" rx="2"/>
  <rect class="w1" x="120" y="155" width="15" height="15" rx="2"/>
  <rect class="w1" x="137" y="155" width="15" height="15" rx="2"/>
  <rect class="box" x="154" y="155" width="15" height="15" rx="2"/>
  <rect class="box" x="171" y="155" width="15" height="15" rx="2"/>
  <rect class="box" x="188" y="155" width="15" height="15" rx="2"/>
  <rect class="box" x="205" y="155" width="15" height="15" rx="2"/>
  <text class="t2" x="18" y="196">8 × 12, zeros anywhere</text>
  <text class="t2" x="18" y="216">keeps 92% of the squared weight</text>
  <text class="t2" x="18" y="236">dense kernels: no speedup</text>
  <text class="th" x="258" y="22">2:4 semi-structured</text>
  <rect class="box" x="258" y="36" width="15" height="15" rx="2"/>
  <rect class="w1" x="275" y="36" width="15" height="15" rx="2"/>
  <rect class="box" x="292" y="36" width="15" height="15" rx="2"/>
  <rect class="w1" x="309" y="36" width="15" height="15" rx="2"/>
  <rect class="w1" x="326" y="36" width="15" height="15" rx="2"/>
  <rect class="w1" x="343" y="36" width="15" height="15" rx="2"/>
  <rect class="box" x="360" y="36" width="15" height="15" rx="2"/>
  <rect class="box" x="377" y="36" width="15" height="15" rx="2"/>
  <rect class="box" x="394" y="36" width="15" height="15" rx="2"/>
  <rect class="w1" x="411" y="36" width="15" height="15" rx="2"/>
  <rect class="w1" x="428" y="36" width="15" height="15" rx="2"/>
  <rect class="box" x="445" y="36" width="15" height="15" rx="2"/>
  <rect class="box" x="258" y="53" width="15" height="15" rx="2"/>
  <rect class="w1" x="275" y="53" width="15" height="15" rx="2"/>
  <rect class="w1" x="292" y="53" width="15" height="15" rx="2"/>
  <rect class="box" x="309" y="53" width="15" height="15" rx="2"/>
  <rect class="w1" x="326" y="53" width="15" height="15" rx="2"/>
  <rect class="w1" x="343" y="53" width="15" height="15" rx="2"/>
  <rect class="box" x="360" y="53" width="15" height="15" rx="2"/>
  <rect class="box" x="377" y="53" width="15" height="15" rx="2"/>
  <rect class="w1" x="394" y="53" width="15" height="15" rx="2"/>
  <rect class="box" x="411" y="53" width="15" height="15" rx="2"/>
  <rect class="box" x="428" y="53" width="15" height="15" rx="2"/>
  <rect class="w1" x="445" y="53" width="15" height="15" rx="2"/>
  <rect class="box" x="258" y="70" width="15" height="15" rx="2"/>
  <rect class="w1" x="275" y="70" width="15" height="15" rx="2"/>
  <rect class="box" x="292" y="70" width="15" height="15" rx="2"/>
  <rect class="w1" x="309" y="70" width="15" height="15" rx="2"/>
  <rect class="box" x="326" y="70" width="15" height="15" rx="2"/>
  <rect class="w1" x="343" y="70" width="15" height="15" rx="2"/>
  <rect class="box" x="360" y="70" width="15" height="15" rx="2"/>
  <rect class="w1" x="377" y="70" width="15" height="15" rx="2"/>
  <rect class="w1" x="394" y="70" width="15" height="15" rx="2"/>
  <rect class="w1" x="411" y="70" width="15" height="15" rx="2"/>
  <rect class="box" x="428" y="70" width="15" height="15" rx="2"/>
  <rect class="box" x="445" y="70" width="15" height="15" rx="2"/>
  <rect class="box" x="258" y="87" width="15" height="15" rx="2"/>
  <rect class="w1" x="275" y="87" width="15" height="15" rx="2"/>
  <rect class="box" x="292" y="87" width="15" height="15" rx="2"/>
  <rect class="w1" x="309" y="87" width="15" height="15" rx="2"/>
  <rect class="box" x="326" y="87" width="15" height="15" rx="2"/>
  <rect class="box" x="343" y="87" width="15" height="15" rx="2"/>
  <rect class="w1" x="360" y="87" width="15" height="15" rx="2"/>
  <rect class="w1" x="377" y="87" width="15" height="15" rx="2"/>
  <rect class="w1" x="394" y="87" width="15" height="15" rx="2"/>
  <rect class="box" x="411" y="87" width="15" height="15" rx="2"/>
  <rect class="box" x="428" y="87" width="15" height="15" rx="2"/>
  <rect class="w1" x="445" y="87" width="15" height="15" rx="2"/>
  <rect class="box" x="258" y="104" width="15" height="15" rx="2"/>
  <rect class="w1" x="275" y="104" width="15" height="15" rx="2"/>
  <rect class="w1" x="292" y="104" width="15" height="15" rx="2"/>
  <rect class="box" x="309" y="104" width="15" height="15" rx="2"/>
  <rect class="box" x="326" y="104" width="15" height="15" rx="2"/>
  <rect class="w1" x="343" y="104" width="15" height="15" rx="2"/>
  <rect class="w1" x="360" y="104" width="15" height="15" rx="2"/>
  <rect class="box" x="377" y="104" width="15" height="15" rx="2"/>
  <rect class="w1" x="394" y="104" width="15" height="15" rx="2"/>
  <rect class="box" x="411" y="104" width="15" height="15" rx="2"/>
  <rect class="box" x="428" y="104" width="15" height="15" rx="2"/>
  <rect class="w1" x="445" y="104" width="15" height="15" rx="2"/>
  <rect class="box" x="258" y="121" width="15" height="15" rx="2"/>
  <rect class="box" x="275" y="121" width="15" height="15" rx="2"/>
  <rect class="w1" x="292" y="121" width="15" height="15" rx="2"/>
  <rect class="w1" x="309" y="121" width="15" height="15" rx="2"/>
  <rect class="w1" x="326" y="121" width="15" height="15" rx="2"/>
  <rect class="box" x="343" y="121" width="15" height="15" rx="2"/>
  <rect class="box" x="360" y="121" width="15" height="15" rx="2"/>
  <rect class="w1" x="377" y="121" width="15" height="15" rx="2"/>
  <rect class="box" x="394" y="121" width="15" height="15" rx="2"/>
  <rect class="w1" x="411" y="121" width="15" height="15" rx="2"/>
  <rect class="box" x="428" y="121" width="15" height="15" rx="2"/>
  <rect class="w1" x="445" y="121" width="15" height="15" rx="2"/>
  <rect class="w1" x="258" y="138" width="15" height="15" rx="2"/>
  <rect class="box" x="275" y="138" width="15" height="15" rx="2"/>
  <rect class="box" x="292" y="138" width="15" height="15" rx="2"/>
  <rect class="w1" x="309" y="138" width="15" height="15" rx="2"/>
  <rect class="box" x="326" y="138" width="15" height="15" rx="2"/>
  <rect class="w1" x="343" y="138" width="15" height="15" rx="2"/>
  <rect class="box" x="360" y="138" width="15" height="15" rx="2"/>
  <rect class="w1" x="377" y="138" width="15" height="15" rx="2"/>
  <rect class="w1" x="394" y="138" width="15" height="15" rx="2"/>
  <rect class="box" x="411" y="138" width="15" height="15" rx="2"/>
  <rect class="box" x="428" y="138" width="15" height="15" rx="2"/>
  <rect class="w1" x="445" y="138" width="15" height="15" rx="2"/>
  <rect class="box" x="258" y="155" width="15" height="15" rx="2"/>
  <rect class="w1" x="275" y="155" width="15" height="15" rx="2"/>
  <rect class="w1" x="292" y="155" width="15" height="15" rx="2"/>
  <rect class="box" x="309" y="155" width="15" height="15" rx="2"/>
  <rect class="box" x="326" y="155" width="15" height="15" rx="2"/>
  <rect class="w1" x="343" y="155" width="15" height="15" rx="2"/>
  <rect class="w1" x="360" y="155" width="15" height="15" rx="2"/>
  <rect class="box" x="377" y="155" width="15" height="15" rx="2"/>
  <rect class="box" x="394" y="155" width="15" height="15" rx="2"/>
  <rect class="box" x="411" y="155" width="15" height="15" rx="2"/>
  <rect class="w1" x="428" y="155" width="15" height="15" rx="2"/>
  <rect class="w1" x="445" y="155" width="15" height="15" rx="2"/>
  <path class="edge" d="M325 32V174"/>
  <path class="edge" d="M393 32V174"/>
  <text class="t2" x="258" y="196">8 × 12, two zeros per group of 4</text>
  <text class="t2" x="258" y="216">keeps 87% of the squared weight</text>
  <text class="t2" x="258" y="236">needs a sparse kernel</text>
  <text class="th" x="498" y="22">Structured (rows)</text>
  <rect class="box" x="498" y="36" width="15" height="15" rx="2"/>
  <rect class="box" x="515" y="36" width="15" height="15" rx="2"/>
  <rect class="box" x="532" y="36" width="15" height="15" rx="2"/>
  <rect class="box" x="549" y="36" width="15" height="15" rx="2"/>
  <rect class="box" x="566" y="36" width="15" height="15" rx="2"/>
  <rect class="box" x="583" y="36" width="15" height="15" rx="2"/>
  <rect class="box" x="600" y="36" width="15" height="15" rx="2"/>
  <rect class="box" x="617" y="36" width="15" height="15" rx="2"/>
  <rect class="box" x="634" y="36" width="15" height="15" rx="2"/>
  <rect class="box" x="651" y="36" width="15" height="15" rx="2"/>
  <rect class="box" x="668" y="36" width="15" height="15" rx="2"/>
  <rect class="box" x="685" y="36" width="15" height="15" rx="2"/>
  <rect class="w1" x="498" y="53" width="15" height="15" rx="2"/>
  <rect class="w1" x="515" y="53" width="15" height="15" rx="2"/>
  <rect class="w1" x="532" y="53" width="15" height="15" rx="2"/>
  <rect class="w1" x="549" y="53" width="15" height="15" rx="2"/>
  <rect class="w1" x="566" y="53" width="15" height="15" rx="2"/>
  <rect class="w1" x="583" y="53" width="15" height="15" rx="2"/>
  <rect class="w1" x="600" y="53" width="15" height="15" rx="2"/>
  <rect class="w1" x="617" y="53" width="15" height="15" rx="2"/>
  <rect class="w1" x="634" y="53" width="15" height="15" rx="2"/>
  <rect class="w1" x="651" y="53" width="15" height="15" rx="2"/>
  <rect class="w1" x="668" y="53" width="15" height="15" rx="2"/>
  <rect class="w1" x="685" y="53" width="15" height="15" rx="2"/>
  <rect class="w1" x="498" y="70" width="15" height="15" rx="2"/>
  <rect class="w1" x="515" y="70" width="15" height="15" rx="2"/>
  <rect class="w1" x="532" y="70" width="15" height="15" rx="2"/>
  <rect class="w1" x="549" y="70" width="15" height="15" rx="2"/>
  <rect class="w1" x="566" y="70" width="15" height="15" rx="2"/>
  <rect class="w1" x="583" y="70" width="15" height="15" rx="2"/>
  <rect class="w1" x="600" y="70" width="15" height="15" rx="2"/>
  <rect class="w1" x="617" y="70" width="15" height="15" rx="2"/>
  <rect class="w1" x="634" y="70" width="15" height="15" rx="2"/>
  <rect class="w1" x="651" y="70" width="15" height="15" rx="2"/>
  <rect class="w1" x="668" y="70" width="15" height="15" rx="2"/>
  <rect class="w1" x="685" y="70" width="15" height="15" rx="2"/>
  <rect class="w1" x="498" y="87" width="15" height="15" rx="2"/>
  <rect class="w1" x="515" y="87" width="15" height="15" rx="2"/>
  <rect class="w1" x="532" y="87" width="15" height="15" rx="2"/>
  <rect class="w1" x="549" y="87" width="15" height="15" rx="2"/>
  <rect class="w1" x="566" y="87" width="15" height="15" rx="2"/>
  <rect class="w1" x="583" y="87" width="15" height="15" rx="2"/>
  <rect class="w1" x="600" y="87" width="15" height="15" rx="2"/>
  <rect class="w1" x="617" y="87" width="15" height="15" rx="2"/>
  <rect class="w1" x="634" y="87" width="15" height="15" rx="2"/>
  <rect class="w1" x="651" y="87" width="15" height="15" rx="2"/>
  <rect class="w1" x="668" y="87" width="15" height="15" rx="2"/>
  <rect class="w1" x="685" y="87" width="15" height="15" rx="2"/>
  <rect class="box" x="498" y="104" width="15" height="15" rx="2"/>
  <rect class="box" x="515" y="104" width="15" height="15" rx="2"/>
  <rect class="box" x="532" y="104" width="15" height="15" rx="2"/>
  <rect class="box" x="549" y="104" width="15" height="15" rx="2"/>
  <rect class="box" x="566" y="104" width="15" height="15" rx="2"/>
  <rect class="box" x="583" y="104" width="15" height="15" rx="2"/>
  <rect class="box" x="600" y="104" width="15" height="15" rx="2"/>
  <rect class="box" x="617" y="104" width="15" height="15" rx="2"/>
  <rect class="box" x="634" y="104" width="15" height="15" rx="2"/>
  <rect class="box" x="651" y="104" width="15" height="15" rx="2"/>
  <rect class="box" x="668" y="104" width="15" height="15" rx="2"/>
  <rect class="box" x="685" y="104" width="15" height="15" rx="2"/>
  <rect class="w1" x="498" y="121" width="15" height="15" rx="2"/>
  <rect class="w1" x="515" y="121" width="15" height="15" rx="2"/>
  <rect class="w1" x="532" y="121" width="15" height="15" rx="2"/>
  <rect class="w1" x="549" y="121" width="15" height="15" rx="2"/>
  <rect class="w1" x="566" y="121" width="15" height="15" rx="2"/>
  <rect class="w1" x="583" y="121" width="15" height="15" rx="2"/>
  <rect class="w1" x="600" y="121" width="15" height="15" rx="2"/>
  <rect class="w1" x="617" y="121" width="15" height="15" rx="2"/>
  <rect class="w1" x="634" y="121" width="15" height="15" rx="2"/>
  <rect class="w1" x="651" y="121" width="15" height="15" rx="2"/>
  <rect class="w1" x="668" y="121" width="15" height="15" rx="2"/>
  <rect class="w1" x="685" y="121" width="15" height="15" rx="2"/>
  <rect class="box" x="498" y="138" width="15" height="15" rx="2"/>
  <rect class="box" x="515" y="138" width="15" height="15" rx="2"/>
  <rect class="box" x="532" y="138" width="15" height="15" rx="2"/>
  <rect class="box" x="549" y="138" width="15" height="15" rx="2"/>
  <rect class="box" x="566" y="138" width="15" height="15" rx="2"/>
  <rect class="box" x="583" y="138" width="15" height="15" rx="2"/>
  <rect class="box" x="600" y="138" width="15" height="15" rx="2"/>
  <rect class="box" x="617" y="138" width="15" height="15" rx="2"/>
  <rect class="box" x="634" y="138" width="15" height="15" rx="2"/>
  <rect class="box" x="651" y="138" width="15" height="15" rx="2"/>
  <rect class="box" x="668" y="138" width="15" height="15" rx="2"/>
  <rect class="box" x="685" y="138" width="15" height="15" rx="2"/>
  <rect class="box" x="498" y="155" width="15" height="15" rx="2"/>
  <rect class="box" x="515" y="155" width="15" height="15" rx="2"/>
  <rect class="box" x="532" y="155" width="15" height="15" rx="2"/>
  <rect class="box" x="549" y="155" width="15" height="15" rx="2"/>
  <rect class="box" x="566" y="155" width="15" height="15" rx="2"/>
  <rect class="box" x="583" y="155" width="15" height="15" rx="2"/>
  <rect class="box" x="600" y="155" width="15" height="15" rx="2"/>
  <rect class="box" x="617" y="155" width="15" height="15" rx="2"/>
  <rect class="box" x="634" y="155" width="15" height="15" rx="2"/>
  <rect class="box" x="651" y="155" width="15" height="15" rx="2"/>
  <rect class="box" x="668" y="155" width="15" height="15" rx="2"/>
  <rect class="box" x="685" y="155" width="15" height="15" rx="2"/>
  <text class="t2" x="498" y="196">4 × 12 after rebuilding</text>
  <text class="t2" x="498" y="216">keeps 64% of the squared weight</text>
  <text class="t2" x="498" y="236">smaller on any hardware</text>
</svg>
<figcaption>Half the weights of one real 8 × 12 patch (from a feed-forward layer of Qwen2.5-1.5B) removed three ways, always keeping the largest it can. The tighter the pattern, the more useful weight is thrown away, and the easier the result is to run fast.</figcaption>
</figure>

**Unstructured** pruning keeps the most accuracy at a given sparsity, and usually brings no speed at all: a dense kernel multiplies by zero as slowly as by anything else. It does make the file compress better.

**2:4 sparsity** forces two zeros into every group of four, a pattern regular enough for hardware. NVIDIA tensor cores since Ampere can skip the zeros and double the throughput of those multiplications. The gain for a whole model is smaller, and adoption has been limited, since quantization offers more for less effort.

**Structured** pruning removes whole channels, attention heads or layers. What remains is an ordinary smaller network that is faster everywhere, so this is the form that ships.

### Importance criteria

| Criterion | Score of a weight or unit | Notes |
|-----------|---------------------------|-------|
| Magnitude | $\lvert w \rvert$, or the norm of a filter | Simple, and a strong baseline |
| Taylor | $\lvert w \cdot \partial L / \partial w \rvert$ | First-order estimate of the loss change if removed |
| Wanda | $\lvert w_{ij} \rvert \cdot \lVert X_j \rVert_2$ | Magnitude times the size of the input it sees; needs no gradients |
| SparseGPT | Second-order reconstruction | Also corrects the surviving weights |
| Ablation | Accuracy lost when the unit is removed | Practical for layers and heads |

### Iterative pruning and the lottery ticket

Removing 80% of a network at once usually ruins it. Removing 20%, fine-tuning, and repeating lets the survivors take over the work of what was cut, and reaches the same sparsity at far less loss.

The **lottery ticket hypothesis** (Frankle and Carbin, 2019) grew out of this. A sparse subnetwork found by pruning, reset to its *original initial* weights and trained alone, can match the full network, while the same sparse shape with new random weights does worse. So part of what a large network buys is many chances at a lucky start. In larger networks the effect holds only when the weights are rewound to a point early in training instead of to the very beginning.

### Pruning large language models

Rounds of retraining are too expensive for models with billions of parameters, which leaves two routes. SparseGPT and Wanda prune to about 50% in one pass from a few hundred calibration texts. The more useful route in practice is to **cut structure, then distill**. NVIDIA's Minitron work removed either layers or width from Llama 3.1 8B to reach 4B, then trained the result to imitate the original on 94 billion tokens, a small fraction of what training from scratch takes. The version with fewer layers ran 2.7 times faster than the original and the narrower one 1.8 times, but the narrower one was more accurate ([NVIDIA's report](https://developer.nvidia.com/blog/how-to-prune-and-distill-llama-3-1-8b-to-an-nvidia-llama-3-1-minitron-4b-model/)). Depth buys latency, because layers run one after another; width buys quality.

### Example: pruning in PyTorch

```python
import torch
import torch.nn.utils.prune as prune

layer = torch.nn.Linear(512, 512)
prune.l1_unstructured(layer, name="weight", amount=0.6)
print((layer.weight == 0).float().mean())       # 0.60: zeros, but the same shape and speed

keep = layer.weight.norm(dim=1).topk(256).indices.sort().values
smaller = torch.nn.Linear(512, 256)             # structured: a physically smaller layer
smaller.weight.data = layer.weight[keep].detach().clone()
smaller.bias.data = layer.bias[keep].detach().clone()
```

The second half is where the difficulty lies: the next layer must now drop the same 256 inputs, and with residual connections so must every layer that shares them. The Torch-Pruning library traces those dependencies.

## Knowledge Distillation

Distillation (Hinton, Vinyals and Dean, 2015) trains a small **student** to reproduce the outputs of a large **teacher**. It does not edit the large model. It moves what the model learned into a new one of any architecture.

### Soft targets and temperature

A label says "dog". A teacher says "90% dog, 8% wolf, 2% cat", and so also says that this dog looks somewhat like a wolf and nothing like a car. That extra signal, on every example, is why a student learns faster from a teacher than from labels. Because the interesting probabilities are small, they are magnified by dividing the logits by a temperature $T$ before the softmax:

$$
p_i^{(T)} = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}
$$

<figure class="fig fig--wide">
<svg viewBox="0 0 720 220" role="img" aria-label="Teacher probabilities for four classes at temperature 1 and temperature 4">
  <text class="th" x="70" y="24">T = 1</text>
  <text x="60" y="62" text-anchor="end">dog</text>
  <rect class="w1" x="70" y="42" width="207" height="28" rx="2"/>
  <text class="t2" x="285" y="62">90%</text>
  <text x="60" y="104" text-anchor="end">wolf</text>
  <rect class="w2" x="70" y="84" width="18.4" height="28" rx="2"/>
  <text class="t2" x="96.4" y="104">8%</text>
  <text x="60" y="146" text-anchor="end">cat</text>
  <rect class="w2" x="70" y="126" width="4.577" height="28" rx="2"/>
  <text class="t2" x="82.58" y="146">2%</text>
  <text x="60" y="188" text-anchor="end">car</text>
  <rect class="w2" x="70" y="168" width="1" height="28" rx="2"/>
  <text class="t2" x="79" y="188">0.01%</text>
  <text class="th" x="430" y="24">T = 4</text>
  <text x="420" y="62" text-anchor="end">dog</text>
  <rect class="w1" x="430" y="42" width="113.1" height="28" rx="2"/>
  <text class="t2" x="551.1" y="62">49%</text>
  <text x="420" y="104" text-anchor="end">wolf</text>
  <rect class="w2" x="430" y="84" width="61.73" height="28" rx="2"/>
  <text class="t2" x="499.7" y="104">27%</text>
  <text x="420" y="146" text-anchor="end">cat</text>
  <rect class="w2" x="430" y="126" width="43.6" height="28" rx="2"/>
  <text class="t2" x="481.6" y="146">19%</text>
  <text x="420" y="188" text-anchor="end">car</text>
  <rect class="w2" x="430" y="168" width="11.61" height="28" rx="2"/>
  <text class="t2" x="449.6" y="188">5%</text>
</svg>
<figcaption>One teacher output at two temperatures. At T = 1 the student sees little beyond "dog". At T = 4 the ranking of the wrong answers (wolf over cat, cat far over car) carries real weight in the loss.</figcaption>
</figure>

The loss mixes matching the teacher with matching the label $y$:

$$
\mathcal{L} = (1 - \alpha)\, \mathcal{L}_{\mathrm{CE}}\!\left(y,\, p_S^{(1)}\right) + \alpha\, T^2\, D_{\mathrm{KL}}\!\left(p_T^{(T)} \,\middle\|\, p_S^{(T)}\right)
$$

The soft term's gradients shrink as $1/T^2$, and the factor $T^2$ compensates, so that changing the temperature does not silently change the balance.

```python
import torch.nn.functional as F

def distillation_loss(student_logits, teacher_logits, labels, T=4.0, alpha=0.7):
    soft = F.kl_div(
        F.log_softmax(student_logits / T, dim=-1),    # student first
        F.log_softmax(teacher_logits / T, dim=-1),
        reduction="batchmean",
        log_target=True,
    ) * (T * T)
    hard = F.cross_entropy(student_logits, labels)
    return alpha * soft + (1.0 - alpha) * hard
```

### What gets matched

| Match | Meaning | Example |
|-------|---------|---------|
| Outputs | The probabilities, as above | DistilBERT, Minitron |
| Internal features | Activations of chosen layers, through a projection if the widths differ | FitNets, TinyBERT |
| Generated text | Train on what the teacher writes | Most small "reasoning" models |
| Outputs on the student's own text | The student writes, the teacher scores each token | GKD, MiniLLM |

DistilBERT is the classic result: 40% smaller than BERT-base, 60% faster, and 97% of its language-understanding score.

The last two rows are the language-model versions. Training on teacher text needs only the text, not the teacher's probabilities, so it also works through an API, where the provider's terms allow it. Its weakness is that the student only sees good text and never learns to recover from its own mistakes. The on-policy version in the last row fixes that at the price of running the teacher during training.

In image generation, *step* distillation keeps the network the same size and teaches it to need fewer denoising steps: see [Few-Step Generation](advanced-techniques.html#few-step-generation).

## Low-Rank Factorization

Replace an $m \times n$ matrix by a product of two thin ones:

$$
W \approx U V, \qquad U \in \mathbb{R}^{m \times r}, \quad V \in \mathbb{R}^{r \times n}
$$

Storage and arithmetic drop from $mn$ to $r(m+n)$. For a $4096 \times 4096$ layer that breaks even at $r = 2048$ and reaches a fourfold saving at $r = 512$. The best rank-$r$ approximation is known exactly: compute the singular value decomposition and keep the $r$ largest singular values (the Eckart–Young theorem). What is discarded is exactly the error, so the spectrum tells you in advance how compressible a layer is.

For language models the answer is usually disappointing:

<figure class="fig fig--wide">
<svg viewBox="0 0 720 340" role="img" aria-label="Relative error against compression ratio for low-rank factorization and for quantization of the same matrix">
  <path class="grid" d="M70 266.4H690"/>
  <text class="t2" x="62" y="270.4" text-anchor="end">1%</text>
  <path class="grid" d="M70 210.0H690"/>
  <text class="t2" x="62" y="214" text-anchor="end">3%</text>
  <path class="grid" d="M70 148.2H690"/>
  <text class="t2" x="62" y="152.2" text-anchor="end">10%</text>
  <path class="grid" d="M70 91.8H690"/>
  <text class="t2" x="62" y="95.79" text-anchor="end">30%</text>
  <path class="grid" d="M70 30.0H690"/>
  <text class="t2" x="62" y="34" text-anchor="end">100%</text>
  <text class="t2" x="70" y="310" text-anchor="middle">1×</text>
  <text class="t2" x="276.7" y="310" text-anchor="middle">2×</text>
  <text class="t2" x="483.3" y="310" text-anchor="middle">4×</text>
  <text class="t2" x="690" y="310" text-anchor="middle">8×</text>
  <text class="t2" x="380" y="332" text-anchor="middle">size reduction against the 16-bit original</text>
  <text class="t2" x="8" y="18">relative error</text>
  <path class="s4 dash" d="M690.0 36.1L666.1 36.6L644.0 37.1L623.5 37.6L604.2 38.1L586.1 38.6L569.1 39.1L553.0 39.6L537.7 40.1L523.1 40.6L509.3 41.1L496.0 41.6L483.3 42.1L471.2 42.6L459.5 43.1L448.2 43.7L437.4 44.2L426.9 44.7L416.8 45.2L407.0 45.7L397.6 46.3L388.4 46.8L379.5 47.3L370.8 47.9L362.4 48.4L354.3 48.9L346.3 49.5L338.6 50.0L331.0 50.6L323.7 51.1L316.5 51.7L309.5 52.2L302.6 52.8L295.9 53.3L289.4 53.9L282.9 54.5L276.7 55.0L270.5 55.6L264.5 56.2L258.6 56.8L252.8 57.4L247.1 57.9L241.5 58.5L236.1 59.1L230.7 59.7L225.4 60.3L220.2 60.9L215.1 61.5L210.1 62.2L205.2 62.8L200.4 63.4L195.6 64.0L190.9 64.6L186.3 65.3L181.7 65.9L177.2 66.6L172.8 67.2L168.5 67.9L164.2 68.5L159.9 69.2L155.8 69.8L151.7 70.5L147.6 71.2L143.6 71.9L139.7 72.6L135.8 73.2L131.9 73.9L128.1 74.7L124.4 75.4L120.7 76.1L117.0 76.8L113.4 77.5L109.8 78.3L106.3 79.0L102.8 79.7L99.4 80.5L95.9 81.3L92.6 82.0L89.2 82.8L85.9 83.6L82.7 84.4L79.5 85.2L76.3 86.0L73.1 86.8L70.0 87.6"/>
  <path class="s2" d="M690.0 42.9L666.1 43.8L644.0 44.7L623.5 45.6L604.2 46.5L586.1 47.4L569.1 48.3L553.0 49.1L537.7 50.0L523.1 50.9L509.3 51.8L496.0 52.6L483.3 53.5L471.2 54.3L459.5 55.2L448.2 56.1L437.4 56.9L426.9 57.8L416.8 58.6L407.0 59.5L397.6 60.3L388.4 61.2L379.5 62.0L370.8 62.9L362.4 63.7L354.3 64.6L346.3 65.4L338.6 66.3L331.0 67.1L323.7 68.0L316.5 68.8L309.5 69.6L302.6 70.5L295.9 71.3L289.4 72.2L282.9 73.0L276.7 73.9L270.5 74.7L264.5 75.6L258.6 76.4L252.8 77.3L247.1 78.1L241.5 79.0L236.1 79.8L230.7 80.7L225.4 81.6L220.2 82.4L215.1 83.3L210.1 84.1L205.2 85.0L200.4 85.9L195.6 86.7L190.9 87.6L186.3 88.5L181.7 89.3L177.2 90.2L172.8 91.1L168.5 92.0L164.2 92.9L159.9 93.8L155.8 94.6L151.7 95.5L147.6 96.4L143.6 97.3L139.7 98.2L135.8 99.1L131.9 100.0L128.1 101.0L124.4 101.9L120.7 102.8L117.0 103.7L113.4 104.6L109.8 105.6L106.3 106.5L102.8 107.5L99.4 108.4L95.9 109.4L92.6 110.3L89.2 111.3L85.9 112.3L82.7 113.2L79.5 114.2L76.3 115.2L73.1 116.2L70.0 117.2"/>
  <text class="t2" x="81.69" y="51.33">truncated SVD, random matrix</text>
  <text class="t2" x="416.8" y="77.03">truncated SVD, this weight matrix</text>
  <circle class="f1" cx="276.67" cy="260.45" r="5"/>
  <text x="286.7" y="264.5">INT8 per row</text>
  <circle class="f1" cx="474.16" cy="138.14" r="5"/>
  <text x="484.2" y="142.1">INT4, groups of 128</text>
  <circle class="f1" cx="448.22" cy="151.14" r="5"/>
  <text x="438.2" y="167.1" text-anchor="end">NVFP4</text>
  <path class="axis" d="M70 290H690"/>
</svg>
<figcaption>Two ways to shrink the same matrix (<code>o_proj</code>, layer 14, Qwen2.5-1.5B, 1536 × 1536). Halving it by factorization costs a 42% error; halving it with INT8 costs 1%. The matrix is more compressible than noise, but not nearly low-rank.</figcaption>
</figure>

This is why quantization won. Factorization still has a place where a layer is oversized for its job, in expensive convolutions, and where fine-tuning can repair the damage. Activation-aware variants such as SVD-LLM do better than plain SVD by weighting the directions real inputs use.

```python
import torch

def factorize(layer: torch.nn.Linear, r: int) -> torch.nn.Sequential:
    U, S, Vh = torch.linalg.svd(layer.weight.detach().float(), full_matrices=False)
    first = torch.nn.Linear(layer.in_features, r, bias=False)
    second = torch.nn.Linear(r, layer.out_features, bias=layer.bias is not None)
    first.weight.data = Vh[:r]                  # (r, in)
    second.weight.data = U[:, :r] * S[:r]       # (out, r), singular values folded in
    if layer.bias is not None:
        second.bias.data = layer.bias.detach().clone()
    return torch.nn.Sequential(first, second)
```

**LoRA** turns the idea around. Weights are not low-rank, but the *change* made by fine-tuning often nearly is, so LoRA freezes $W$ and learns only a thin $\Delta W = BA$. The lab in [LoRA Training](lora-training.html#how-lora-works) shows what a given rank can hold.

## Deployment Runtimes

A compressed model is only as fast as the kernels that run it. Choose the runtime before the format, since each supports its own set:

| Runtime | Target | Compressed formats |
|---------|--------|--------------------|
| **ONNX Runtime** | CPU, GPU and NPU across vendors | INT8 static and dynamic, 4-bit weights |
| **TensorRT, TensorRT-LLM** | NVIDIA GPUs and Jetson | INT8, FP8, INT4 weights, NVFP4 |
| **LiteRT** (formerly TensorFlow Lite) | Android, embedded, microcontrollers | INT8, 16-bit activations with 8-bit weights |
| **Core ML** | iOS and macOS | Lookup-table (palettized) weights, linear quantization, pruning |
| **ExecuTorch** | Phones and embedded, from PyTorch | Through its backends: XNNPACK, Core ML, Qualcomm, Arm, Vulkan |
| **llama.cpp** | CPU, Apple silicon, consumer GPUs | GGUF, 2 to 8 bits |
| **vLLM, SGLang** | Data-center LLM serving | FP8, INT8, GPTQ, AWQ, MXFP4, NVFP4 |

What the hardware offers:

- **CPUs** multiply INT8 with vector instructions (VNNI and AMX on x86, SDOT and I8MM on Arm). 4-bit weights also help, since CPUs are short of memory bandwidth.
- **NVIDIA GPUs** have tensor cores for INT8 from Turing, BF16 from Ampere, FP8 from Ada and Hopper, FP4 from Blackwell.
- **Phone NPUs** want INT8 or INT16 and fixed shapes. One unsupported operator sends part of the graph to the CPU, and the copying can cost more than the NPU saved.
- **Microcontrollers** run INT8 models in tens to hundreds of kilobytes of RAM.

### Example: export to ONNX and quantize

ONNX Runtime recommends dynamic quantization for transformers and static, calibrated quantization for convolutional networks. This is the static route:

```python
import torch
from onnxruntime.quantization import CalibrationDataReader, quantize_static

model.eval()                                    # a CNN taking (batch, 3, 224, 224)
program = torch.onnx.export(
    model, (torch.randn(2, 3, 224, 224),), dynamo=True,
    input_names=["input"], output_names=["logits"],
    dynamic_shapes=({0: torch.export.Dim("batch")},),
)
program.save("model.onnx")

class Calibration(CalibrationDataReader):
    """Feeds real, preprocessed inputs so that activation ranges can be measured."""
    def __init__(self, images):                 # a few hundred float32 arrays, (1, 3, 224, 224)
        self.batches = iter([{"input": image} for image in images])
    def get_next(self):
        return next(self.batches, None)

quantize_static("model.onnx", "model.int8.onnx", Calibration(images), per_channel=True)
```

## Combining Techniques

Shrink the architecture first (distill, or prune and distill), then quantize, then compile for the target. The order follows from cost and from noise: architecture changes need training, which is easiest at full precision, and importance scores computed on rounded weights are less reliable. Reductions multiply. A model distilled to half the size and quantized from 16 to 4 bits takes about one seventh of the memory.

What goes wrong, most often first:

- **Testing only perplexity or top-1 accuracy.** Averages hide damage to rare classes, long contexts, exact formats and multi-step reasoning. Test the task you will ship.
- **Calibrating on the wrong data.** Ranges measured on tidy samples clip real traffic. Calibrate on production-like inputs, including long ones.
- **Quantizing everything.** The first and last layers, normalization and a few sensitive layers are cheap to keep at 16 bits. If quality drops, quantize one layer at a time to find the culprit.
- **Benchmarking on the wrong device.** Faster on a desktop GPU says nothing about a phone.

## See also

- [Optimization](optimization-guide.html): choosing a format to run, offloading, compilation and caching
- [Inference & Serving](../llm/inference.html): what fewer bytes per weight buy on a server
- [LoRA Training](lora-training.html): low-rank adapters and QLoRA
- [Model Types](model-types.html): quantized files for image models
- [GPU Optimization](../optimization/gpu-optimization.html): the hardware behind the speedups
