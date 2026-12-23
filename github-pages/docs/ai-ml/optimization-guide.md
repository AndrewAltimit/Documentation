---
layout: docs
title: "AI/ML: Optimization & Performance"
description: "Making image, video and language models fit on a GPU and run faster: finding the bottleneck, memory arithmetic, quantized formats, offloading, attention kernels, compilation and step reduction."
permalink: /docs/ai-ml/optimization-guide.html
---

Two questions cover most work on running generative models: how do I make it fit, and how do I make it faster? After this page you should be able to answer the first with arithmetic before downloading anything, and to pick the right technique for the second by knowing which resource is running out. It treats diffusion models in depth and language models on your own machine. Serving a language model to many users is covered in [Inference & Serving](../llm/inference.html), and methods that change the model itself in [Model Compression](model-compression.html).

## Diagnosing the Bottleneck

Every performance problem is one of three:

| What runs out | Symptom | Typical case | What helps |
|---------------|---------|--------------|------------|
| **Memory capacity** | Out-of-memory error, or a sudden tenfold slowdown as weights spill to system RAM | A large model on a consumer card | Fewer bits, offloading, tiling |
| **Memory bandwidth** | GPU shows 100% busy but draws little power | A language model writing one reply | Fewer bytes per weight, batching, speculative decoding |
| **Compute** | GPU busy at full power | Diffusion sampling, reading long prompts | Fewer steps, low-precision math, compilation |

The distinction decides what works. Storing weights in 4 bits and unpacking them to 16 for the arithmetic makes a language model about 2.5 times faster, because it was waiting for memory. The same trick makes a diffusion model slightly *slower*, because it was waiting for the arithmetic and now has unpacking to do as well.

Make it fit first, then make it fast, and measure in between. `torch.cuda.max_memory_allocated()` gives the memory peak and the PyTorch Profiler shows where time goes. The "GPU utilization" in `nvidia-smi` only says that some kernel was running, so read the power draw beside it.

### Estimating memory

Weights dominate:

$$
M_{\text{weights}} \approx N_{\text{params}} \times \frac{b}{8} \text{ bytes}
$$

with $b$ bits per weight. A 12-billion-parameter model takes 24 GB at 16 bits, 12 GB at 8 and about 7 GB at 4.5. Add working memory for activations, which grows with resolution and batch size, and about 1 GB for the driver and allocator.

A language model also keeps a **KV cache**, two vectors per layer for every token in the context. Llama 3.1 8B uses 128 KiB per token at 16 bits, so a full 128K-token context takes 16 GiB, as much as the weights. [The KV cache](../llm/inference.html#the-kv-cache) derives this.

### Estimating LLM decode speed

Writing one token means reading every weight once. At batch size 1 that gives an upper bound:

$$
\text{tokens/s} \lesssim \frac{\text{memory bandwidth}}{M_{\text{weights}}}
$$

An 8B model at 4.9 bits is 4.9 GB. On a GPU with 1 TB/s the limit is about 200 tokens per second; on a desktop CPU with 80 GB/s it is 16. Measurements follow the rule closely:

<figure class="fig fig--wide">
<svg viewBox="0 0 720 330" role="img" aria-label="Milliseconds per generated token against model file size for eight quantization levels of Llama 3.1 8B">
  <path class="grid" d="M60 280.0H700"/>
  <text class="t2" x="52" y="284" text-anchor="end">0</text>
  <path class="grid" d="M60 210.6H700"/>
  <text class="t2" x="52" y="214.6" text-anchor="end">10</text>
  <path class="grid" d="M60 141.1H700"/>
  <text class="t2" x="52" y="145.1" text-anchor="end">20</text>
  <path class="grid" d="M60 71.7H700"/>
  <text class="t2" x="52" y="75.67" text-anchor="end">30</text>
  <text class="t2" x="60" y="298" text-anchor="middle">0</text>
  <text class="t2" x="220" y="298" text-anchor="middle">4</text>
  <text class="t2" x="380" y="298" text-anchor="middle">8</text>
  <text class="t2" x="540" y="298" text-anchor="middle">12</text>
  <text class="t2" x="700" y="298" text-anchor="middle">16</text>
  <text class="t2" x="380" y="322" text-anchor="middle">weights (GiB)</text>
  <text class="t2" x="8" y="18">milliseconds per token</text>
  <path class="s4 dash" d="M60.0 248.5L700.0 28.8"/>
  <circle class="f1" cx="156.8" cy="191.01" r="5"/>
  <text x="148.8" y="177" text-anchor="middle">IQ2_XS: 78</text>
  <circle class="f1" cx="178" cy="193.03" r="5"/>
  <circle class="f1" cx="209.6" cy="183.12" r="5"/>
  <circle class="f1" cx="243.2" cy="183.46" r="5"/>
  <text x="247.2" y="207.5" text-anchor="start">Q4_K_M: 72</text>
  <circle class="f1" cx="273.2" cy="176.71" r="5"/>
  <circle class="f1" cx="305.6" cy="161.64" r="5"/>
  <text x="295.6" y="153.6" text-anchor="end">Q6_K: 59 tokens/s</text>
  <circle class="f1" cx="378" cy="143.65" r="5"/>
  <text x="368" y="135.6" text-anchor="end">Q8_0: 51 tokens/s</text>
  <circle class="f1" cx="658.4" cy="41.932" r="5"/>
  <text x="648.4" y="33.93" text-anchor="end">F16: 29 tokens/s</text>
</svg>
<figcaption>Llama 3.1 8B at eight quantization levels, from the <a href="https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md">llama.cpp benchmark table</a>. From F16 to Q4 the time per token falls along a straight line (fitted: 4.5 ms fixed cost plus 2.0 ms per GiB read). Below about 4 GiB the points leave the line: unpacking the more elaborate formats now costs as much as the reading they save.</figcaption>
</figure>

The fitted slope corresponds to about 540 GB/s of effective bandwidth.

## Numeric Precision and Quantization

[Model Compression](model-compression.html#quantization) explains how quantization works and draws the [number formats](model-compression.html#number-formats). This section is about choosing one to run.

What a format does for speed depends on whether the GPU can multiply in it directly:

| Format | Native matrix math on NVIDIA from | Otherwise |
|--------|-----------------------------------|-----------|
| BF16 | Ampere (RTX 30, A100) | Use FP16 |
| INT8 | Turing (RTX 20) | |
| FP8 | Ada, Hopper (RTX 40, H100) | Saves memory only; unpacked to 16 bits to compute |
| MXFP4, NVFP4 | Blackwell (RTX 50, B200) | Saves memory only |

FP16 has the same size as BF16 but overflows above 65,504. That is the cause of the black images some VAEs produce in FP16, notably SDXL's.

### LLM quantization formats

| Format | Bits | How it keeps quality | Use it with |
|--------|------|----------------------|-------------|
| **GGUF** | 2 to 8 | Small blocks; important tensors get more bits; optional importance matrix from sample text | llama.cpp, Ollama, LM Studio, on GPU, CPU or both |
| **AWQ, GPTQ** | 4 | Calibrated on a few hundred samples to protect the weights that matter | vLLM, SGLang |
| **bitsandbytes NF4** | 4 | Levels spaced for bell-shaped weights; quantizes at load time | transformers, diffusers, QLoRA training |
| **FP8** | 8 | Scales per channel | vLLM, SGLang, TensorRT-LLM on RTX 40 / H100 or newer |
| **NVFP4, MXFP4** | 4 | A scale per 16 or 32 weights, in hardware | The same, on Blackwell |
| **EXL3** | 1.5 to 8 | Trellis-coded quantization | ExLlamaV3 on NVIDIA |

#### Choosing a GGUF level

Sizes are measured for Llama 3.1 8B by the llama.cpp project. The quality column is a rule of thumb; small models lose more than large ones, so test on your own task.

| Level | Bits per weight | Size against F16 | Quality |
|-------|-----------------|------------------|---------|
| `Q8_0` | 8.5 | 53% | Practically lossless |
| `Q6_K` | 6.6 | 41% | Hard to tell apart |
| `Q5_K_M` | 5.7 | 36% | Very good |
| `Q4_K_M` | 4.9 | 31% | Good; the usual default |
| `Q3_K_M`, `IQ3_M` | 4.0, 3.8 | 24 to 25% | Noticeable loss |
| `Q2_K`, `IQ2_XS` | 3.2, 2.6 | 16 to 20% | Large loss; last resort |

For a fixed amount of memory, a larger model at 4 bits usually beats a smaller one at 8. Below about 3 bits that stops being true.

### Quantization for diffusion models

- **FP8** halves the denoiser with almost no visible change, and on RTX 40 cards and newer it can also run faster. It is the default choice when it fits. "Scaled" FP8 files carry a scale per tensor and keep more quality than a plain cast.
- **GGUF** (`Q8_0` to `Q4`) goes smaller and runs on any GPU through the ComfyUI-GGUF nodes. It saves memory, not time, because the weights are unpacked at every step. Low levels first damage fine texture and small lettering.
- **Native 4-bit math** saves both. NVFP4 checkpoints do this on Blackwell. **SVDQuant**, run by the Nunchaku engine, also does it with INT4 on older RTX cards: it puts the hardest-to-quantize part of each layer in a small 16-bit side branch. Its [paper](https://arxiv.org/abs/2411.05007) reports 3.5 times less memory for FLUX.1 and three times the speed of ordinary 4-bit weights on a laptop RTX 4090.
- **The text encoder** is often as large as the denoiser and runs once per prompt. Quantize it or move it off the GPU before touching the denoiser.

[Model Types](model-types.html#memory-requirements) lists the actual sizes per model.

## Reducing Memory

### Offloading and layerwise casting

A diffusion pipeline is several models that run one after another, so they need not be in GPU memory together.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 330" role="img" aria-label="GPU memory held over the three stages of a FLUX.1 dev run under three loading policies">
  <text class="t2" x="190" y="18" text-anchor="middle">encode prompt</text>
  <text class="t2" x="420" y="18" text-anchor="middle">denoise (28 steps)</text>
  <text class="t2" x="645" y="18" text-anchor="middle">decode</text>
  <rect class="w1" x="131" y="57.28" width="118" height="57.12"/>
  <rect class="w2" x="131" y="33.28" width="118" height="24"/>
  <rect class="w4" x="131" y="31.28" width="118" height="2"/>
  <rect class="w1" x="251" y="57.28" width="338" height="57.12"/>
  <rect class="w2" x="251" y="33.28" width="338" height="24"/>
  <rect class="w4" x="251" y="31.28" width="338" height="2"/>
  <rect class="w1" x="591" y="57.28" width="108" height="57.12"/>
  <rect class="w2" x="591" y="33.28" width="108" height="24"/>
  <rect class="w4" x="591" y="31.28" width="108" height="2"/>
  <path class="axis" d="M130 114.39999999999999H700"/>
  <path class="sa dash" d="M130 56.8H700"/>
  <text class="th" x="120" y="84.4" text-anchor="end">All resident</text>
  <text class="t2" x="120" y="102.4" text-anchor="end">peak 34 GB</text>
  <text x="420" y="90.4" text-anchor="middle">transformer 23.8</text>
  <text x="420" y="50.2" text-anchor="middle">text encoders 10.0</text>
  <rect class="w2" x="131" y="188.8" width="118" height="24"/>
  <rect class="w1" x="251" y="155.68" width="338" height="57.12"/>
  <rect class="w4" x="591" y="210.8" width="108" height="2"/>
  <path class="axis" d="M130 212.79999999999998H700"/>
  <path class="sa dash" d="M130 155.2H700"/>
  <text class="th" x="120" y="182.8" text-anchor="end">Component offload</text>
  <text class="t2" x="120" y="200.8" text-anchor="end">peak 24 GB</text>
  <text x="420" y="188.8" text-anchor="middle">transformer 23.8</text>
  <text x="190" y="204.4" text-anchor="middle">encoders</text>
  <rect class="w2" x="131" y="299.2" width="118" height="12"/>
  <rect class="w1" x="251" y="282.64" width="338" height="28.56"/>
  <rect class="w4" x="591" y="309.2" width="108" height="2"/>
  <path class="axis" d="M130 311.2H700"/>
  <path class="sa dash" d="M130 253.6H700"/>
  <text class="th" x="120" y="281.2" text-anchor="end">Offload + FP8</text>
  <text class="t2" x="120" y="299.2" text-anchor="end">peak 12 GB</text>
  <text x="420" y="301.6" text-anchor="middle">transformer 11.9</text>
  <text class="t2" x="700" y="248.6" text-anchor="end">24 GB</text>
</svg>
<figcaption>Weights held on the GPU during one FLUX.1 [dev] image, drawn to scale (dashed line: 24 GB). The parts never run at the same moment, so the peak can be the largest part rather than the sum. Working memory, a few GB more, is not drawn, and the 23.8 GB transformer still does not quite fit a 24 GB card.</figcaption>
</figure>

Diffusers offers this at several granularities:

| Method | What moves | Cost |
|--------|-----------|------|
| `pipe.enable_model_cpu_offload()` | Whole components | A few transfers per image |
| `transformer.enable_group_offload(..., use_stream=True)` | Groups of layers, prefetched while the previous group computes | Moderate; for when the denoiser alone is too big |
| `pipe.enable_sequential_cpu_offload()` | One layer at a time | Very slow; last resort |
| `transformer.enable_layerwise_casting(...)` | Nothing; stores FP8, computes in BF16 | Small |

```python
import torch
from diffusers import FluxPipeline

pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.bfloat16)
pipe.transformer.enable_layerwise_casting(
    storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16
)
pipe.enable_model_cpu_offload()   # encoders, transformer and VAE take turns on the GPU
pipe.vae.enable_tiling()
```

Measured on one model and one GPU, the options look like this:

<figure class="fig fig--wide">
<svg viewBox="0 0 720 350" role="img" aria-label="Seconds per image against peak memory for seven configurations of FLUX.1 dev on one H100">
  <path class="grid" d="M105.7 30V300"/>
  <text class="t2" x="105.7" y="318" text-anchor="middle">10</text>
  <path class="grid" d="M220.0 30V300"/>
  <text class="t2" x="220" y="318" text-anchor="middle">15</text>
  <path class="grid" d="M334.3 30V300"/>
  <text class="t2" x="334.3" y="318" text-anchor="middle">20</text>
  <path class="grid" d="M448.6 30V300"/>
  <text class="t2" x="448.6" y="318" text-anchor="middle">25</text>
  <path class="grid" d="M562.9 30V300"/>
  <text class="t2" x="562.9" y="318" text-anchor="middle">30</text>
  <path class="grid" d="M677.1 30V300"/>
  <text class="t2" x="677.1" y="318" text-anchor="middle">35</text>
  <path class="grid" d="M60 300.0H700"/>
  <text class="t2" x="52" y="304" text-anchor="end">0</text>
  <path class="grid" d="M60 243.8H700"/>
  <text class="t2" x="52" y="247.8" text-anchor="end">5</text>
  <path class="grid" d="M60 187.5H700"/>
  <text class="t2" x="52" y="191.5" text-anchor="end">10</text>
  <path class="grid" d="M60 131.2H700"/>
  <text class="t2" x="52" y="135.2" text-anchor="end">15</text>
  <path class="grid" d="M60 75.0H700"/>
  <text class="t2" x="52" y="79" text-anchor="end">20</text>
  <text class="t2" x="380" y="342" text-anchor="middle">peak GPU memory (GB)</text>
  <text class="t2" x="8" y="18">seconds per image (lower is better)</text>
  <path class="edge" d="M631.4 224.6V249.4"/>
  <circle class="f2" cx="631.43" cy="224.62" r="5"/>
  <circle class="f1" cx="631.43" cy="249.38" r="5"/>
  <text x="631.4" y="212.6" text-anchor="end">BF16, all on GPU</text>
  <path class="edge" d="M396.0 58.1V89.6"/>
  <circle class="f2" cx="396" cy="58.125" r="5"/>
  <circle class="f1" cx="396" cy="89.625" r="5"/>
  <text x="396" y="46.12" text-anchor="middle">BF16 + model offload</text>
  <path class="edge" d="M156.0 162.8V189.8"/>
  <circle class="f2" cx="156" cy="162.75" r="5"/>
  <circle class="f1" cx="156" cy="189.75" r="5"/>
  <text x="156" y="150.8" text-anchor="middle">NF4 + model offload</text>
  <path class="edge" d="M220.0 218.1V243.2"/>
  <circle class="f2" cx="220" cy="218.11" r="5"/>
  <circle class="f1" cx="220" cy="243.21" r="5"/>
  <text x="220" y="206.1" text-anchor="middle">NF4, all on GPU</text>
  <text class="t2" x="641.4" y="228.6">plain</text>
  <text class="t2" x="641.4" y="257.4">compiled</text>
</svg>
<figcaption>FLUX.1 [dev], 28 steps, on one H100, plotted from the <a href="https://pytorch.org/blog/torch-compile-and-diffusers-a-hands-on-guide-to-peak-performance/">PyTorch and diffusers team’s measurements</a> (July 2025). Offload saves 10 GB and triples the time. Four-bit weights save 18 GB and cost 9%. Compiled 4-bit is both smaller and faster than plain BF16.</figcaption>
</figure>

The lesson is general: if quantizing makes the model fit, do that before offloading. Moving 24 GB across the PCIe bus for every image costs more than the arithmetic it feeds. A server that keeps the model loaded and makes several images per prompt spreads that cost.

**ComfyUI** manages all this by itself. Its dynamic VRAM mode loads what fits and streams the rest, and where that mode is active `--lowvram` no longer has any effect. `--reserve-vram 2` keeps 2 GB free for other programs.

### Splitting a language model across GPU and CPU

llama.cpp and its relatives can keep some layers in GPU memory and run the others from system RAM. Every token has to wait for both parts, and system RAM is about ten times slower, so the slow part dominates long before it is large.

{% include lab.html id="gpu-offload" title="What the last few layers cost" caption="By default only 8 of 64 layers spill to system RAM, yet they take 60% of the time and halve the speed. Switch to Q4_K_M: now everything fits and the speed more than doubles. Then lengthen the context and watch the cache push layers off again. These are upper limits from bandwidth alone; real speeds are lower, in similar proportion." %}

So choose the largest quantization that fits *entirely*, with its context, before considering a split. Recent llama.cpp versions pick the number of GPU layers automatically (`-ngl auto`). Mixture-of-experts models are the exception to the rule: each token uses only a few experts, so keeping the expert weights in system RAM (`--n-cpu-moe`) and the rest on the GPU costs far less than the same number of gigabytes in a dense model.

### KV-cache and context memory

Before anything else, set the context length you need rather than the model's maximum, since local runtimes may allocate the whole cache at start. After that, an 8-bit cache halves it with little quality loss (`--cache-type-k q8_0 --cache-type-v q8_0` in llama.cpp, `--kv-cache-dtype fp8` in vLLM). [Inference & Serving](../llm/inference.html#the-kv-cache) covers paging, prefix sharing and the architectures that shrink the cache.

### Tiled VAE and tiled diffusion

The VAE decoder works at full pixel resolution, so at high resolution, and in video, its activations can be the memory peak of the whole pipeline although its weights are tiny. `pipe.vae.enable_tiling()` (or *VAE Decode (Tiled)* in ComfyUI) decodes overlapping tiles and blends them, so memory depends on the tile instead of the image. The price is a little time and, rarely, a faint seam or tone shift.

Tiled *diffusion* applies the idea to sampling itself, for upscaling beyond the size a model was trained on. See [Advanced Techniques](advanced-techniques.html#progressive-upscaling).

### Training-time levers

- **Gradient checkpointing** discards most activations in the forward pass and recomputes them in the backward pass. It trades roughly one extra forward pass, about a third more compute, for a large cut in memory.
- **8-bit optimizers** (`AdamW8bit`) shrink Adam's two moment buffers, which at 32 bits take twice the memory of the 32-bit weights.
- **Smaller batches with gradient accumulation** keep the effective batch size while holding only one small batch at a time.

[LoRA Training](lora-training.html#vram) applies these to consumer cards.

## Speeding Up Inference

### Efficient attention kernels

Attention compares every token with every other. Computed naively, it stores an $N \times N$ matrix per head. At 1024 × 1024 a FLUX-class model has 4,096 image tokens plus the text, and video models have tens of thousands. **FlashAttention** computes the same result in blocks and never writes the matrix to GPU memory. Memory grows linearly with length, and it is also faster, because the matrix was mostly memory traffic.

You already have this: PyTorch's `scaled_dot_product_attention` picks a fused kernel automatically, and diffusers, transformers and ComfyUI all use it. Alternatives are worth trying in this order:

| Kernel | Runs on | Note |
|--------|---------|------|
| SDPA (the default) | Everything | FlashAttention-2, cuDNN or a memory-efficient fallback |
| FlashAttention-3 | Hopper | Asynchronous execution, FP8 support |
| FlashAttention-4 | Blackwell, Hopper | Its [paper](https://arxiv.org/abs/2603.05451) reports up to 1.3 times cuDNN on a B200 |
| SageAttention | Ampere and newer | *Quantized* attention, so slightly approximate; large gains on video. ComfyUI: `--use-sage-attention` |

In diffusers, `pipe.transformer.set_attention_backend("flash_4_hub")` or `"sage_hub"` switches kernels without other changes. The old memory savers, attention slicing and xFormers, have no use on a current stack.

### torch.compile

`torch.compile` turns the model into fused kernels, removing Python overhead and intermediate memory traffic. For FLUX.1 [dev] on an H100 it cut an image from 6.7 to 4.5 seconds. The cost is the first call: 67 seconds to compile the whole transformer, or under 10 to compile one block and reuse it for all the identical ones, with the same final speed:

```python
pipe.transformer.compile_repeated_blocks(fullgraph=True)
```

A new resolution or batch size triggers a new compilation, unless you pass `dynamic=True`. Compile for long-running services and big batches, not for a single image. `fullgraph=True` raises an error where the compiler would otherwise silently split the graph and lose the benefit.

### Fewer steps: distilled models and caching

The cost of an image is *steps × passes per step × cost of a pass*. Quantization and kernels attack the last factor and win tens of percent. The first two can win a factor of ten.

**Guidance distillation** removes the second pass that classifier-free guidance needs, which halves the cost (FLUX.1 [dev]). **Step distillation** trains a student to cover the whole path in 1 to 8 steps:

| Model or add-on | Steps | CFG |
|-----------------|-------|-----|
| SDXL-Turbo, FLUX.1 [schnell] | 1 to 4 | Off |
| SDXL-Lightning, Hyper-SD, DMD2 (LoRA or checkpoint) | 1 to 8 | Off or low |
| LCM-LoRA | 4 to 8 | 1 to 2 |
| Z-Image Turbo, FLUX.2 [klein] distilled | 4 to 8 | Off |
| Lightning LoRAs for Qwen-Image and Wan | 4 to 8 | Off |

These lose some variety between seeds and some fine detail. [Few-Step Generation](advanced-techniques.html#few-step-generation) explains how they are trained and lets you try the effect.

**Step caching** needs no new model. Neighboring steps of a diffusion transformer compute nearly the same thing, so when a cheap test says little has changed, the expensive blocks are skipped and the previous result is reused:

| Method | The cheap test |
|--------|----------------|
| TeaCache | Accumulated change in the timestep-modulated input |
| First Block Cache | Change in the output of the first block |
| MagCache | An error budget from precomputed residual magnitudes |
| TaylorSeer | No test: extrapolates the skipped features from recent ones |

```python
from diffusers.hooks import apply_first_block_cache, FirstBlockCacheConfig

apply_first_block_cache(pipe.transformer, FirstBlockCacheConfig(threshold=0.08))
```

The threshold trades detail for speed. The library default is a cautious 0.05; compare a few seeds at each setting before going higher. Caching helps long schedules most. It does almost nothing for a 4-step model, whose steps have nothing in common to reuse, so choose one or the other.

### Speculative decoding

The LLM counterpart of skipping work: a small draft model, or a small extra head on the large one, proposes several tokens, and the large model checks them all in one pass. The output distribution is unchanged. It helps when one user is waiting on an otherwise idle GPU, and fades as batches grow. [Inference & Serving](../llm/inference.html#speculative-decoding) has the arithmetic and a simulation.

### Engines

| Engine | Choose it for |
|--------|---------------|
| llama.cpp, Ollama, LM Studio | One user, any hardware, models larger than the GPU |
| vLLM, SGLang | Many users on data-center GPUs |
| TensorRT-LLM | The most throughput on NVIDIA hardware. Since version 1.0 it runs models through PyTorch, without the ahead-of-time engine build older guides describe |
| Nunchaku | 4-bit diffusion on RTX cards |
| TensorRT (diffusion) | One model, fixed shapes, one GPU type |
| ONNX Runtime | Non-NVIDIA hardware, desktop applications |

## Batching and Throughput

Batching raises throughput at the expense of each request's latency. For images, `num_images_per_prompt=4` shares the text encoding and fills the GPU better, so time per image falls until the GPU is saturated. Beyond that point the batch only uses more memory. Diffusion is compute-bound, so the gain is modest.

For language models it is dramatic, because a single request leaves most of the arithmetic units idle. Requests differ in length, so serving engines batch at the level of single tokens and fill a slot as soon as a request ends. [Batching](../llm/inference.html#batching) compares the two policies interactively. If several people use your model, moving from a `generate()` loop to vLLM or SGLang will do more than everything else on this page.

## Worked Recipes

**FLUX.1 [dev] on a 12 GB card.** The transformer is 23.8 GB at 16 bits, so 8 bits (11.9 GB) leaves nothing for activations and 4 bits (about 7 GB) fits. On an RTX 30, 40 or 50 card use the SVDQuant 4-bit model, which is also the fastest option. Otherwise use GGUF `Q4` to `Q6`. Offload the text encoders after use and tile the VAE. If quality suffers, use FP8 and let ComfyUI stream the part that does not fit.

**Interactive SDXL.** A fine-tune with a DMD2 or Lightning LoRA, 4 to 8 steps, CFG 1. That is 4 to 8 passes instead of 60. Keep everything resident, cache the prompt embeddings, and compile the U-Net once the resolution is settled.

**A 70B language model at home.** `Q4_K_M` is 43 GB. One 24 GB card holds about half the layers, and at DDR5 speed the other half alone takes a quarter of a second per token, so expect at most 4 tokens per second. Two 24 GB cards hold it with an 8K context and little room to spare. Machines with large unified memory (Apple silicon, AMD Strix Halo) also hold it, at their own bandwidth. Compare first with a model of about 30B that fits on one card entirely: it will be roughly ten times faster, and for many tasks as good.

**LoRA training on 12 GB.** BF16, gradient checkpointing, `AdamW8bit`, batch size 1 with accumulation, latents and text embeddings cached to disk so that the VAE and encoder never load, and the base model in FP8 or NF4 if it is FLUX-sized.

## Trade-Off Summary

| Technique | Gains | Costs | Changes the output? |
|-----------|-------|-------|---------------------|
| FP8 weights | Half the memory; time too on RTX 40 / H100 and newer | | Barely |
| 4-bit weights, unpacked to compute | About 70% of the memory; LLM decoding speed | Slightly slower diffusion | Somewhat |
| Native 4-bit math (NVFP4, SVDQuant) | Memory and time | Specific GPUs and models | Somewhat |
| Fused attention | Memory and time | | No |
| Quantized attention | Time | | Slightly |
| Component offload | Memory down to the largest part | Transfer time per image | No |
| Layers on the CPU | Runs what otherwise would not | Most of the speed | No |
| VAE tiling | Peak memory | A little time | Rare seams |
| `torch.compile` | About a third less time | Compilation at first use | No |
| Step distillation | Up to ten times less time | A different checkpoint or LoRA | Yes: less variety |
| Step caching | Time, on long schedules | | Slightly, tunable |
| Speculative decoding | Latency for a single user | Memory for the drafter | No |
| Batching | Throughput | Latency, memory | No |

## See also

- [Model Compression](model-compression.html): how quantization, pruning and distillation work
- [Inference & Serving](../llm/inference.html): capacity planning, batching and caching for language models
- [Advanced Techniques](advanced-techniques.html): few-step methods and upscaling in depth
- [Model Types](model-types.html): file formats and the size of every common model
- [GPU Optimization](../optimization/gpu-optimization.html): the hardware underneath, and the roofline model
