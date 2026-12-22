---
layout: docs
title: "Image Generation: Model Types"
description: "The parts of an image generator, the add-ons that modify it, the file formats they come in, and what works with what."
permalink: /docs/ai-ml/model-types.html
---

Download an image model and you may get one file or five, with names like `flux3-image-klein-int8-convrot.safetensors`. This page explains what the pieces are, which ones you need, and which fit together. The short version: a **text encoder** turns the prompt into vectors, a **denoiser** builds the picture in a compressed space, and a **VAE** turns that into pixels. Everything else is an add-on that modifies the denoiser, and works with one family only.

## Quick Reference

| Component | Role | Required? | Typical size | Details |
|-----------|------|-----------|--------------|---------|
| Denoiser (U-Net / DiT) | Generates the image in latent space; the "model" | Yes | 1.7-66 GB | [Families](#base-models-and-families) |
| Text encoder | Converts the prompt into conditioning vectors | Usually | 0.25-67 GB | [Text encoders](#text-encoders) |
| VAE | Encodes pixels to latents and decodes latents to pixels | Usually | 0.2-2.3 GB | [VAE](#vae-variational-autoencoder) |
| LoRA / LyCORIS | Small learned weight delta: style, character, concept | No | 5 MB-1 GB | [LoRA](#lora-and-lycoris) |
| ControlNet / control LoRA | Conditions on structure (pose, depth, edges) | No | 0.3-3.5 GB | [ControlNet](#controlnet-and-structural-control) |
| Image adapter / edit model | Uses reference images for style, identity, or edits | No | 0.1-20 GB | [Image prompting](#image-prompting-and-editing) |
| Embedding (textual inversion) | New "word" vectors for a CLIP text encoder | No | 4-200 KB | [Embeddings](#embeddings-textual-inversion) |

A **checkpoint** in the SD 1.5/SDXL sense is a single `.safetensors` file that bundles the denoiser, text encoder(s), and VAE. Newer and larger models are usually distributed as **separate component files** instead, because the text encoder alone can be larger than an entire SDXL checkpoint and is often swapped for a quantized copy.

## How the Components Fit Together

```mermaid
flowchart LR
    Prompt["Prompt"] --> TE["Text encoder<br/>CLIP / T5 / LLM"]
    Emb["Embeddings"] -.-> TE
    TE -->|conditioning| Den["Denoiser<br/>U-Net or DiT"]
    Noise["Random latent noise"] --> Den
    Den -->|"repeat N steps"| Den
    LoRA["LoRA / LyCORIS"] -.->|"patches weights"| Den
    Ctrl["ControlNet"] -.->|"adds residuals"| Den
    IPA["Image adapter /<br/>reference image"] -.->|"extra attention input"| Den
    Den --> VAE["VAE decoder"]
    VAE --> Img["Image"]
```

The text encoder and the VAE run once each. The denoiser runs once or twice per step, for 4 to 50 steps, and so takes nearly all the time. The dashed add-ons never replace the base model. A LoRA changes its weights, a ControlNet adds features to its layers, and an image adapter gives its attention something more to look at. Each is shaped to fit particular layers, which is why it fits one architecture only. [Diffusion Fundamentals](stable-diffusion-fundamentals.html) covers what the denoiser does.

## Base Models and Families

The denoiser defines the **family**, and the family fixes the text encoder, the VAE and the add-ons.

| Family | Denoiser | Text encoder(s) | VAE | Latent channels |
|---|---|---|---|---|
| SD 1.5 | 0.86B U-Net | CLIP ViT-L | SD | 4 |
| SDXL, Pony V6, Illustrious, NoobAI | 2.6B U-Net | CLIP ViT-L + OpenCLIP bigG | SDXL | 4 |
| SD 3.5 Large / Medium | 8.1B / 2.5B MMDiT | CLIP-L + bigG + T5-XXL | SD3 | 16 |
| FLUX.1 | 12B MMDiT | CLIP-L + T5-XXL | FLUX.1 | 16 |
| Qwen-Image, up to 2512 | 20B MMDiT | Qwen2.5-VL-7B | Qwen-Image | 16 |
| Z-Image | 6B single-stream DiT | Qwen3-4B | FLUX.1 | 16 |
| FLUX.2 [dev] | 32B DiT | Mistral Small 3 (24B) | FLUX.2 | 32 |
| FLUX.2 [klein] 4B / 9B | 4B / 9B DiT | Qwen3-4B / Qwen3-8B | FLUX.2 | 32 |
| Krea 2 | 12.9B DiT | Qwen3-VL-4B | Qwen-Image | 16 |
| Qwen-Image-2.1 | 7B single-stream DiT | Qwen3-VL-8B | Qwen-Image-2.1 | 64, at 1/16 size |
| FLUX 3 Image Klein | 5.6B | Qwen3-VL-4B | FLUX.2 | 32 |

Two patterns are worth knowing. Encoders and VAEs are shared across families, so one Qwen3-4B file serves both Z-Image and FLUX.2 [klein] 4B. And sharing a VAE does not make two models compatible: Z-Image uses the FLUX.1 VAE, but a FLUX.1 LoRA does nothing for it.

For release dates, licences, quality ratings and a guide to choosing, see [Base Models Compared](base-models-comparison.html).

## File Formats and Precision Variants

### Container formats

| Format | Extension | Notes |
|--------|-----------|-------|
| SafeTensors | `.safetensors` | The standard. Stores tensors only, so it cannot run code; memory-mappable and fast to load |
| Pickle checkpoint | `.ckpt`, `.pt`, `.bin` | Legacy. Python pickle can execute arbitrary code on load; avoid untrusted files |
| GGUF | `.gguf` | Block-quantized weights (from llama.cpp), loaded in ComfyUI via the ComfyUI-GGUF custom nodes |
| Diffusers folder | directory with `model_index.json` | Hugging Face layout, one subfolder per component; used from Python |

### Single-file vs. split components

SD 1.5 and SDXL usually come as one all-in-one **checkpoint** holding denoiser, encoders and VAE. Later models come as **separate files**, because the encoder is often larger than a whole SDXL checkpoint, is shared between models, and is usually swapped for a quantized copy. In ComfyUI the parts load through *Load Diffusion Model*, *Load CLIP* (or *DualCLIPLoader*) and *Load VAE*.

### Precision variants

The same model is often published at several precisions. Smaller variants need less VRAM. Quality loss is negligible at 8 bits and noticeable in fine detail at 4 bits.

| Variant | Bits per weight | Size vs. BF16 | Runs fast on | Notes |
|---------|-----------------|---------------|--------------|-------|
| `bf16` / `fp16` | 16 | 1x | Any modern GPU | Reference quality |
| `fp8_e4m3fn` (and "scaled" fp8) | 8 | ~0.5x | Ada, Hopper, Blackwell (older GPUs upcast) | The most common way to fit FLUX-class models |
| `int8` (ComfyUI names it `int8_convrot`) | 8 | ~0.5x | Most recent GPUs | Common in 2026 releases |
| GGUF `Q8_0` | ~8.5 | ~0.53x | Any GPU (dequantized on the fly) | Close to bf16 quality |
| GGUF `Q5_K` / `Q4_K` | ~5.5 / ~4.5 | ~0.35x / ~0.3x | Any GPU | Lets 12B-20B models run on 8-12 GB cards |
| NVFP4 / SVDQuant (Nunchaku) | ~4 | ~0.28x | Blackwell (FP4); SVDQuant INT4 on older GPUs | Also *faster*, not just smaller |

For the mechanics of these formats, see [Model Compression](model-compression.html#quantization) and [Optimization & Performance](optimization-guide.html#quantization-for-diffusion-models).

## Text Encoders

The text encoder decides how well a model understands the prompt. Each generation of models has used a more capable encoder:

| Encoder | Used by | Max tokens | Best prompt style |
|---------|---------|------------|-------------------|
| CLIP ViT-L/14 | SD 1.5 (and SDXL, SD3, FLUX.1 as a second encoder) | 77 per chunk | Comma-separated tags and short phrases |
| OpenCLIP ViT-bigG | SDXL, SD 3.5 (as "CLIP-G") | 77 per chunk | Tags plus short sentences |
| T5-XXL (encoder only, ~4.7B) | SD 3.5, FLUX.1, Chroma | 256 (schnell) / 512 (dev) | Full natural-language descriptions |
| LLM / VLM encoders | FLUX.2 (Mistral Small 3), Qwen-Image (Qwen2.5-VL), Z-Image and FLUX.2 [klein] (Qwen3), FLUX 3 and Qwen-Image-2.1 (Qwen3-VL) | Long | Detailed natural language; understands layout, counting, and text to render |

- **The 77-token limit** belongs to CLIP. UIs such as ComfyUI and A1111 work around it by splitting long prompts into 77-token chunks and concatenating the embeddings, which works but weakens attention to later chunks.
- **CLIP skip** takes the embedding from an earlier CLIP layer. Many anime fine-tunes of SD 1.5 were trained with CLIP skip 2 and look worse without it. SDXL fine-tunes vary, so follow the model card. CLIP skip has no meaning for T5 or LLM encoders.
- **Prompt weighting** syntax such as `(word:1.3)` was designed around CLIP embeddings. Its effect on T5 and LLM encoders is weaker and less predictable.
- **Encoder size matters for VRAM.** FLUX.1's T5-XXL is 9.8 GB in 16-bit, and the encoder of Qwen-Image-2.1 (17.5 GB) is larger than its denoiser. An fp8 or int8 encoder, or one moved off the GPU after encoding, is often the cheapest saving available, because it runs only once per prompt.
- **Prompt upsamplers are a separate model.** FLUX 3 Image Klein and Qwen-Image-2.1 come with an optional 9B language model that rewrites a short request into the long caption style they were trained on. It needs its own memory, or can run elsewhere.

## VAE (Variational Autoencoder)

The **VAE** compresses images into the latent space where the denoiser works, and decodes the result back to pixels. A latent is only meaningful to the VAE that made it.

| VAE | Used by | Channels | Size reduction per side | Notes |
|---|---|---|---|---|
| SD 1.x, `vae-ft-mse-840000-ema` | SD 1.5 | 4 | 8× | The MSE fine-tune gives cleaner faces; built into most fine-tunes |
| SDXL, `sdxl-vae-fp16-fix` | SDXL family | 4 | 8× | The original overflows in fp16 and gives black images; use the fix, or decode in bf16 or fp32 |
| SD3; FLUX.1 | SD 3.5; FLUX.1, Z-Image | 16 | 8× | Two separate VAEs with the same shape |
| Qwen-Image | Qwen-Image, Krea 2 | 16 | 8× | |
| FLUX.2 | FLUX.2, FLUX 3 Klein, ERNIE-Image | 32 | 8× | Apache-2.0 |
| Qwen-Image-2.1 | Qwen-Image-2.1 | 64 | 16× | Takes RGBA, which is how the model produces transparency |

Compare them by how many numbers describe one 8×8 pixel patch, which starts as 192 values. SDXL keeps 4. FLUX.1 keeps 16, FLUX.2 keeps 32, and Qwen-Image-2.1, with 64 for a 16×16 patch, also keeps 16. More numbers mean less detail lost, and a harder job for the denoiser. The [figure in Diffusion Fundamentals](stable-diffusion-fundamentals.html#working-in-latents) shows the sizes to scale.

**When to change the VAE.** Consider it for faded or desaturated colors (common with SD 1.5 fine-tunes that shipped without a baked VAE), for black or NaN images from SDXL in fp16, or for a VAE mismatch after merging models. Otherwise, use the VAE that ships with the model.

**Tiled VAE.** Decoding a high-resolution latent is a memory spike of its own. Tiled decoding (ComfyUI *VAE Decode (Tiled)*, diffusers `enable_vae_tiling()`) processes overlapping tiles and uses far less peak memory, at a small speed cost and occasionally faint seams.

## LoRA and LyCORIS

A **LoRA** (Low-Rank Adaptation) stores a learned *difference* to some of the denoiser's weight matrices (and optionally the text encoder's) as the product of two thin matrices. At load time the difference is added to the base weights, scaled by a user-chosen strength. This makes LoRAs small and stackable, and it also means they only fit the architecture they were trained on. How LoRAs are trained is covered in [LoRA Training](lora-training.html).

<figure class="fig">
<svg viewBox="0 0 720 276" role="img" aria-label="A 1280 by 1280 weight matrix next to the two thin rank 16 matrices of a LoRA, drawn to the same scale">
  <rect class="w1" x="30" y="40" width="217.6" height="217.6"/>
  <text class="ti" x="138.8" y="148.8" text-anchor="middle">W</text>
  <text class="t2" x="138.8" y="170.8" text-anchor="middle">1280 × 1280</text>
  <text class="t2" x="138.8" y="188.8" text-anchor="middle">1,638,400 numbers</text>
  <text class="th" x="273.6" y="154.8" text-anchor="middle">+</text>
  <text x="305.6" y="153.8" text-anchor="middle">s ·</text>
  <rect class="f2" x="330" y="40" width="2.7" height="217.6"/>
  <text class="t2" x="322" y="30">B: 1280 × 16</text>
  <text class="th" x="352" y="153.8" text-anchor="middle">×</text>
  <rect class="f2" x="372" y="147.4" width="217.6" height="2.7"/>
  <text class="t2" x="372" y="134.8">A: 16 × 1280</text>
  <text class="t2" x="372" y="178.8">40,960 numbers in B and A together:</text>
  <text class="th" x="372" y="196.8">2.5% of W</text>
</svg>
<figcaption>A rank-16 LoRA on one SDXL attention matrix, drawn to scale. The base weight W stays as it is; the product BA, multiplied by your chosen strength s, is added to it.</figcaption>
</figure>

The parameter count follows from the shapes. Two matrices of size $d \times r$ hold $2dr$ numbers against $d^2$ in the original, a fraction $2r/d$. With $d = 1280$ and $r = 16$ that is $32/1280 = 2.5\%$. Over all the attention layers of SDXL this comes to files of tens to hundreds of megabytes.

### Using LoRAs

| LoRA purpose | Typical strength | Notes |
|--------------|------------------|-------|
| Style | 0.6-1.0 | Can override a base model's look entirely |
| Character / likeness | 0.7-1.0 | Usually needs a trigger word |
| Concept (object, pose, clothing) | 0.5-0.9 | Weaker settings blend better with other LoRAs |
| Detail / quality tweaker | 0.2-0.6 | Some are designed to be used at negative strength too |

- **Trigger words.** Many LoRAs were trained with a specific token or phrase in their captions. Include it in the prompt. It is listed on the model page or in the file's metadata (`ss_tag_frequency`).
- **Stacking.** Effects add, so two strong LoRAs can over-saturate or distort the image. Lower each strength as you add more, and watch for LoRAs that fight over the same features, such as two faces or two styles.
- **Model vs. CLIP strength.** ComfyUI's *LoraLoader* has separate strengths for the denoiser and the text encoder. Most modern LoRAs, including nearly all FLUX LoRAs, train only the denoiser.

### LyCORIS and other variants

**LyCORIS** is a family of LoRA-like parameterizations with different trade-offs. Current tools (ComfyUI, Forge, diffusers via PEFT) load the common ones directly.

| Variant | Idea | Typical use |
|---------|------|-------------|
| LoRA | $\Delta W = BA$, low-rank product | Default for everything |
| LoCon | LoRA extended to convolution layers | Styles and textures on U-Net models |
| LoHa | Hadamard product of two low-rank products | More expressive at the same file size |
| LoKr | Kronecker-product factorization | Very small files; popular for FLUX and SDXL |
| DoRA | Separates weight *magnitude* and *direction*, applies LoRA to direction | Often closer to full fine-tune quality |

### Compatibility

A LoRA works only with the architecture it was trained for:

| LoRA trained on | Works with |
|-----------------|------------|
| SD 1.5 | SD 1.5 and its fine-tunes |
| SDXL | SDXL, Pony, Illustrious, NoobAI (best within the same lineage) |
| SD 3.5 Large / Medium | The same SD 3.5 size only |
| FLUX.1 [dev] | FLUX.1 [dev], [schnell], and FLUX.1 fine-tunes (quality varies on schnell) |
| FLUX.2 [dev], [klein] 4B, [klein] 9B | The same size only; a LoRA trained on a Klein Base also works on its distilled version |
| Z-Image | Z-Image and Z-Image Turbo (lower the strength on Turbo) |
| Qwen-Image | The 20B line; not Qwen-Image-2.1 |
| FLUX 3 Image Klein Base | Base and distilled; BFL suggests a strength of 0.5 to 1.0 on distilled |

Loading a LoRA on the wrong architecture fails outright ("keys not found" or shape mismatch) or does nothing. Loading an SDXL LoRA on a *distant* SDXL fine-tune loads fine but can give weak or odd results.

## ControlNet and Structural Control

A **ControlNet** is a trainable copy of the denoiser's encoder that takes a control image (pose skeleton, depth map, edges, and so on) and adds its features into the base model, so the output follows that structure. Full coverage, including preprocessors, is in [ControlNet](controlnet.html).

| Goal | Control type | Preprocessor output |
|------|--------------|---------------------|
| Match a human pose | OpenPose / DWPose | Stick-figure skeleton |
| Keep spatial layout and depth | Depth (Depth Anything, MiDaS) | Grayscale depth map |
| Keep outlines precisely | Canny, Lineart | Edge map |
| Sketch to image | Scribble, Lineart | Rough strokes |
| Keep composition loosely | Tile, Blur | Downscaled / blurred source |

- **Union / Pro models.** A single ControlNet that accepts many control types, such as Xinsir's ControlNet Union for SDXL and InstantX/Shakker Union for FLUX.1. One file replaces a folder of single-purpose models.
- **Lighter alternatives.** T2I-Adapters are small and fast. For FLUX.1, Black Forest Labs' official *FLUX.1 Canny/Depth* came as both full models and control LoRAs.
- **Strength and timing.** Strength 0.5-0.8 guides the image while leaving the model room to work. 1.0 is strict. Applying control only over the first 30-60% of steps (*start/end percent*) fixes composition and leaves details free.

## Image Prompting and Editing

Several kinds of model let a *reference image* steer generation. They differ in what they take from the image:

| Approach | Examples | What it takes from the reference |
|----------|----------|----------------------------------|
| Image-prompt adapters | IP-Adapter (Plus, FaceID), FLUX.1 Redux | Style, subject, overall look, via image embeddings in extra cross-attention |
| Identity adapters | InstantID, PuLID | A specific face, kept consistent across poses |
| Instruction editing models | FLUX.1 Kontext, Qwen-Image-Edit | Whole image, changed according to a text instruction ("make it night", "replace the text") |
| Native multi-reference | FLUX.2, FLUX 3 Image Klein, Qwen-Image-2.1 | Several reference images combined in one generation |

**Adapters vs. ControlNet.** An image adapter says what the output should *look like* (style, identity, content). A ControlNet says where things should *be* (structure). They combine well: IP-Adapter for style plus OpenPose for pose gives a specific character in a specific pose.

Edit models have taken over much of what inpainting and adapter stacks used to do. See [Inpainting & Editing](inpainting-editing.html).

## Embeddings (Textual Inversion)

A **textual inversion embedding** is a handful of learned vectors that act as a new "word" in a CLIP text encoder's vocabulary. The model's weights are not changed, which makes the files tiny (kilobytes). The trade-off is that an embedding can only express what the frozen model can already draw.

- **Main use today:** negative embeddings for SD 1.5 and SDXL, such as *EasyNegative* and *badhandv4* for SD 1.5 and assorted SDXL equivalents. You reference them by filename in the negative prompt, for example `embedding:EasyNegative` in ComfyUI.
- **Compatibility:** an embedding is tied to its text encoder. SD 1.5 embeddings don't work on SDXL (which needs vectors for both of its CLIP encoders). Embeddings have essentially no role with T5 or LLM encoders, so there is no FLUX, SD 3.5, or Qwen-Image equivalent in common use.

## Legacy: Hypernetworks

**Hypernetworks** were small networks that modified the cross-attention layers of SD 1.x. LoRAs replaced them in 2023 because LoRAs are smaller, faster, easier to train, and give better results. You will only meet hypernetworks in old SD 1.5 archives.

## Model Merging

Merging combines the weights of models *of the same architecture* into a new checkpoint. Many popular community checkpoints are merges.

| Method | Formula | Use |
|--------|---------|-----|
| Weighted sum | $W = (1-\alpha) W_A + \alpha W_B$ | Blend two fine-tunes' looks |
| Add difference | $W = W_A + \lambda\,(W_B - W_C)$ | Transplant what fine-tune B learned relative to its base C onto model A |
| Block-weighted | Different $\alpha$ per U-Net/DiT block | Take composition from one model and detail from another |
| TIES / DARE | Prune and resolve sign conflicts between task vectors before adding | Merge several fine-tunes with less interference |
| LoRA baking | $W = W_{\text{base}} + s \cdot BA$ | Make a LoRA permanent in a checkpoint |

Merging is empirical. Results are hard to predict, and a merged model's license is bounded by the most restrictive ingredient.

## Speed-Optimized Variants

**Step-distilled** models generate in 1-8 denoising steps instead of 20-50, trading some diversity and fine detail for speed. They usually need CFG near 1 and a matching sampler and scheduler.

| Variant | Form | Steps | Base |
|---------|------|-------|------|
| LCM-LoRA, TCD | LoRA | 4-8 | SD 1.5, SDXL |
| SDXL-Turbo, SD-Turbo | Checkpoint | 1-4 | SDXL / SD 2.1 |
| SDXL-Lightning, Hyper-SD, DMD2 | LoRA or checkpoint | 1-8 | SDXL (Hyper-SD also FLUX.1) |
| FLUX.1 [schnell] | Checkpoint | 1-4 | FLUX.1 |
| FLUX.2 [klein] (distilled) | Checkpoint | 4 | FLUX.2 |
| Z-Image Turbo | Checkpoint | 8 | Z-Image |
| Qwen-Image-2.1-Turbo | Checkpoint | 8 | Qwen-Image-2.1 |
| FLUX 3 Image Klein (distilled) | Checkpoint | 16 | FLUX 3 Image Klein Base |
| Lightning/turbo LoRAs for Qwen-Image, Wan | LoRA | 4-8 | Respective family |

*Guidance-distilled* models such as FLUX.1 [dev] are a separate case. They take guidance as an input and run one pass per step instead of two, but they still need about 20-30 steps. See [Optimization & Performance](optimization-guide.html#fewer-steps-distilled-models-and-caching).

## Memory Requirements

<figure class="fig fig--wide">
<svg viewBox="0 0 720 380" role="img" aria-label="Stacked bars of 16-bit weight sizes for nine models, split into denoiser, text encoder and VAE">
  <path class="grid" d="M160 34V352"/>
  <text class="t2" x="160" y="370" text-anchor="middle">0 GB</text>
  <path class="grid" d="M264 34V352"/>
  <text class="t2" x="264" y="370" text-anchor="middle">24 GB</text>
  <path class="grid" d="M368 34V352"/>
  <text class="t2" x="368" y="370" text-anchor="middle">48 GB</text>
  <path class="grid" d="M472 34V352"/>
  <text class="t2" x="472" y="370" text-anchor="middle">72 GB</text>
  <path class="grid" d="M576 34V352"/>
  <text class="t2" x="576" y="370" text-anchor="middle">96 GB</text>
  <path class="grid" d="M680 34V352"/>
  <text class="t2" x="680" y="370" text-anchor="middle">120 GB</text>
  <rect class="w1" x="160" y="8" width="14" height="14" rx="2"/>
  <text class="t2" x="180" y="20">denoiser</text>
  <rect class="w2" x="256" y="8" width="14" height="14" rx="2"/>
  <text class="t2" x="276" y="20">text encoder(s)</text>
  <rect class="w4" x="384" y="8" width="14" height="14" rx="2"/>
  <text class="t2" x="404" y="20">VAE, under 1 GB each</text>
  <text x="152" y="59" text-anchor="end">SDXL</text>
  <rect class="w1" x="160" y="42" width="22.3" height="24"/>
  <rect class="w2" x="182.3" y="42" width="7.1" height="24"/>
  <rect class="w4" x="189.4" y="42" width="1.2" height="24"/>
  <text class="t2" x="198.117" y="59">6.9 GB</text>
  <text x="152" y="93.5" text-anchor="end">SD 3.5 Large</text>
  <rect class="w1" x="160" y="76.5" width="70.6" height="24"/>
  <rect class="w2" x="230.6" y="76.5" width="49.5" height="24"/>
  <rect class="w4" x="280.2" y="76.5" width="1.2" height="24"/>
  <text class="t2" x="288.9" y="93.5">28 GB</text>
  <text x="152" y="128" text-anchor="end">FLUX.1 [dev]</text>
  <rect class="w1" x="160" y="111" width="103.1" height="24"/>
  <rect class="w2" x="263.1" y="111" width="43.5" height="24"/>
  <rect class="w4" x="306.6" y="111" width="1.5" height="24"/>
  <text class="t2" x="316.113" y="128">34 GB</text>
  <text x="152" y="162.5" text-anchor="end">Qwen-Image-2512</text>
  <rect class="w1" x="160" y="145.5" width="177.2" height="24"/>
  <rect class="w2" x="337.2" y="145.5" width="71.9" height="24"/>
  <rect class="w4" x="409.2" y="145.5" width="1.2" height="24"/>
  <text class="t2" x="418.25" y="162.5">58 GB</text>
  <text x="152" y="197" text-anchor="end">Z-Image</text>
  <rect class="w1" x="160" y="180" width="53.3" height="24"/>
  <rect class="w2" x="213.3" y="180" width="34.8" height="24"/>
  <rect class="w4" x="248.1" y="180" width="1.5" height="24"/>
  <text class="t2" x="257.613" y="197">21 GB</text>
  <text x="152" y="231.5" text-anchor="end">FLUX.2 [dev]</text>
  <rect class="w1" x="160" y="214.5" width="279.1" height="24"/>
  <rect class="w2" x="439.1" y="214.5" width="208" height="24"/>
  <rect class="w4" x="647.1" y="214.5" width="1.5" height="24"/>
  <text x="640.54" y="231.5" text-anchor="end">113 GB</text>
  <text x="152" y="266" text-anchor="end">FLUX.2 [klein] 4B</text>
  <rect class="w1" x="160" y="249" width="33.6" height="24"/>
  <rect class="w2" x="193.6" y="249" width="34.8" height="24"/>
  <rect class="w4" x="228.4" y="249" width="1.5" height="24"/>
  <text class="t2" x="237.897" y="266">16.1 GB</text>
  <text x="152" y="300.5" text-anchor="end">Qwen-Image-2.1</text>
  <rect class="w1" x="160" y="283.5" width="61.5" height="24"/>
  <rect class="w2" x="221.5" y="283.5" width="75.8" height="24"/>
  <rect class="w4" x="297.4" y="283.5" width="2.9" height="24"/>
  <text class="t2" x="308.313" y="300.5">32 GB</text>
  <text x="152" y="335" text-anchor="end">FLUX 3 Image Klein</text>
  <rect class="w1" x="160" y="318" width="48.1" height="24"/>
  <rect class="w2" x="208.1" y="318" width="38.5" height="24"/>
  <rect class="w4" x="246.6" y="318" width="1.5" height="24"/>
  <text class="t2" x="256.053" y="335">20 GB</text>
</svg>
<figcaption>Size of the 16-bit weights, from the published files. In the small 2026 models the text encoder is about as large as the denoiser, or larger. It runs once per prompt, so moving it off the GPU after encoding costs little and frees that share of the memory.</figcaption>
</figure>

The parts run one after another, so they need not be on the GPU together. ComfyUI and diffusers move out whatever is idle. What has to fit is the largest single part plus working memory, which grows with resolution and batch size. That is how a 12 GB card runs FLUX.1 [dev]: a 12 GB fp8 denoiser, part of it streamed from system memory, or a 7 GB 4-bit one entirely on the card.

Quantized sizes, in GB, for the denoisers people most often shrink:

| Denoiser | 16-bit | 8-bit | about 4-bit |
|---|---|---|---|
| Z-Image Turbo | 12.3 | 6.2 | 4.5 (NVFP4) |
| FLUX 3 Image Klein | 11.1 | 5.8 | 5.3 (NVFP4) |
| Krea 2 | 26.3 | 13.1 | 7.7 (NVFP4) |
| Qwen-Image-2.1 | 14.2 | 7.3 | |
| Qwen-Image-2512 | 40.9 | 20.4 | about 12 (GGUF Q4) |
| FLUX.1 [dev] | 23.8 | about 12 | about 7 (GGUF Q4) |

Add-ons are smaller: a LoRA is 5 MB to about 1 GB, and a ControlNet for SDXL or FLUX.1 is 1.2 to 3.5 GB. See [Optimization](optimization-guide.html) for offloading and the speed cost of each option.

## Organizing Model Files

ComfyUI's default layout, which other tools largely mirror:

```
models/
├── checkpoints/       # All-in-one SD 1.5 / SDXL checkpoints
├── diffusion_models/  # Standalone denoisers: FLUX, Qwen-Image, Z-Image, Wan
│                      #   (older name: unet/)
├── text_encoders/     # CLIP-L, CLIP-G, T5-XXL, Qwen, Mistral encoders (older name: clip/)
├── vae/               # Standalone VAEs
├── loras/             # LoRA and LyCORIS files
├── controlnet/        # ControlNets, T2I-Adapters
├── clip_vision/       # Image encoders used by IP-Adapter / Redux
├── embeddings/        # Textual inversions
└── upscale_models/    # ESRGAN-style upscalers
```

Put the family and precision in filenames (for example `detailer_lora_sdxl.safetensors` or `flux1-dev_fp8_e4m3fn.safetensors`). Architecture mismatch is the most common cause of silent failures.

## Choosing Components

Start with the bare base model and add one thing at a time, in this order. Each step has a cost, and the prompt is free.

| If the picture lacks | Add |
|---|---|
| A particular style or character | A LoRA made for the family |
| An exact pose or layout | A ControlNet, or bounding boxes on models that accept them |
| The look or identity of a reference image | An image adapter, or a model that edits |
| Speed, or room in memory | A distilled version, a quantized build, or offloading |

## See also

- [Base Models Compared](base-models-comparison.html): which family to choose
- [Diffusion Fundamentals](stable-diffusion-fundamentals.html): what the denoiser does
- [ComfyUI](comfyui-guide.html): wiring these parts together
- [LoRA Training](lora-training.html): making your own
- [Model Compression](model-compression.html): how the smaller builds are made
