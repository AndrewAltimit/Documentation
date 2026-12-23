---
layout: docs
title: "Image Generation: Base Models Compared"
description: "Open-weight image models as of December 2026: size, quality ratings, licences and hardware, with a way to choose between them."
permalink: /docs/ai-ml/base-models-comparison.html
---

The base model decides almost everything downstream: how good the pictures can be, how you write prompts, how much memory you need, which LoRAs and ControlNets you can use, and whether you may sell the result. Changing it later means replacing all your add-ons. This page compares the open-weight models as they stand in December 2026 and gives a short way to pick one.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 328" role="img" aria-label="Open-weight image models by release date and denoiser size, marked by license type">
  <path class="grid" d="M46 281.5H712"/>
  <text class="t2" x="40" y="285.521" text-anchor="end">1B</text>
  <path class="grid" d="M46 224.6H712"/>
  <text class="t2" x="40" y="228.605" text-anchor="end">3B</text>
  <path class="grid" d="M46 162.2H712"/>
  <text class="t2" x="40" y="166.23" text-anchor="end">10B</text>
  <path class="grid" d="M46 105.3H712"/>
  <text class="t2" x="40" y="109.313" text-anchor="end">30B</text>
  <path class="grid" d="M46 42.9H712"/>
  <text class="t2" x="40" y="46.9378" text-anchor="end">100B</text>
  <path class="axis" d="M46 300H150M166 300H712"/>
  <path class="axis" d="M146 306L154 294M162 306L170 294"/>
  <path class="grid" d="M290.4 38V300"/>
  <text class="t2" x="290.4" y="318" text-anchor="middle">Jan 2025</text>
  <path class="grid" d="M482.0 38V300"/>
  <text class="t2" x="482.036" y="318" text-anchor="middle">Jan 2026</text>
  <path class="grid" d="M673.7 38V300"/>
  <text class="t2" x="673.673" y="318" text-anchor="middle">Jan 2027</text>
  <circle class="f3" cx="74.0" cy="289.3" r="6"/>
  <text class="t2" x="84" y="293.335">SD 1.5</text>
  <text class="t2" x="74" y="318" text-anchor="middle">2022</text>
  <circle class="f3" cx="118.0" cy="232.6" r="6"/>
  <text class="t2" x="118" y="221.62" text-anchor="middle">SDXL</text>
  <text class="t2" x="122" y="318" text-anchor="middle">2023</text>
  <path class="f8" d="M210.6 145.3L217.6 158.3H203.6z"/>
  <text class="t2" x="218.6" y="144.8">FLUX.1 [dev]</text>
  <rect class="f2" x="248.2" y="167.6" width="11" height="11"/>
  <text class="t2" x="261.7" y="191.1">SD 3.5 Large</text>
  <circle class="f3" cx="343.1" cy="134.7" r="6"/>
  <text class="t2" x="343.1" y="123.7" text-anchor="middle">HiDream-I1</text>
  <circle class="f3" cx="403.8" cy="126.3" r="6"/>
  <text class="t2" x="403.8" y="145.3" text-anchor="middle">Qwen-Image</text>
  <circle class="f3" cx="410.2" cy="168.3" r="6"/>
  <text class="t2" x="401.2" y="173.3" text-anchor="end">Chroma1</text>
  <rect class="f2" x="427.0" y="49.0" width="11" height="11"/>
  <text class="t2" x="422.5" y="59.5" text-anchor="end">HunyuanImage 3.0</text>
  <path class="f8" d="M462.9 94.5L469.9 107.5H455.9z"/>
  <text class="t2" x="462.9" y="90" text-anchor="middle">FLUX.2 [dev]</text>
  <circle class="f3" cx="463.7" cy="187.4" r="6"/>
  <text class="t2" x="453.7" y="192.4" text-anchor="end">Z-Image</text>
  <circle class="f3" cx="490.0" cy="211.0" r="6"/>
  <text class="t2" x="490" y="231" text-anchor="middle">klein 4B</text>
  <path class="f8" d="M490.0 159.6L497.0 172.6H483.0z"/>
  <text class="t2" x="490" y="156.1" text-anchor="middle">klein 9B</text>
  <circle class="f3" cx="536.3" cy="173.8" r="6"/>
  <text class="t2" x="536.3" y="192.8" text-anchor="middle">ERNIE-Image</text>
  <circle class="f3" cx="561.9" cy="66.1" r="6"/>
  <text class="t2" x="561.9" y="55.1" text-anchor="middle">Cosmos3-Super</text>
  <path class="f8" d="M563.5 158.5L570.5 171.5H556.5z"/>
  <text class="t2" x="573.5" y="165">Ideogram 4</text>
  <rect class="f2" x="567.6" y="143.5" width="11" height="11"/>
  <text class="t2" x="573.1" y="138" text-anchor="middle">Krea 2</text>
  <path class="f8" d="M619.4 172.5L626.4 185.5H612.4z"/>
  <text class="t2" x="630.4" y="180">Qwen-Image-2.1</text>
  <rect class="f2" x="628.2" y="186.8" width="11" height="11"/>
  <text class="t2" x="639.7" y="211.3">FLUX 3 Klein</text>
  <rect class="f2" x="637.8" y="94.7" width="11" height="11"/>
  <text class="t2" x="643.3" y="89.2" text-anchor="middle">H3-Image</text>
  <circle class="f3" cx="60.0" cy="16.0" r="6"/>
  <text class="t2" x="72" y="20">open or permissive licence</text>
  <rect class="f2" x="252.5" y="10.5" width="11" height="11"/>
  <text class="t2" x="270" y="20">commercial with conditions</text>
  <path class="f8" d="M460.0 8.5L467.0 21.5H453.0z"/>
  <text class="t2" x="472" y="20">non-commercial or research</text>
</svg>
<figcaption>Selected open-weight releases by date and denoiser size (logarithmic scale). Size peaked in 2025 and the 2026 releases are mostly smaller, with 5 to 10 billion parameters. The licence shapes tell the other half of the story: many of the strongest 2026 models can be downloaded but not freely used in a product.</figcaption>
</figure>

Three things have happened since 2024:

- **Size stopped being the main lever.** FLUX.2 [dev] has 32 billion parameters. FLUX 3 Image Klein, eleven months later, has 5.6 billion and is rated higher.
- **Generation and editing merged.** FLUX.2, FLUX 3, Qwen-Image-2.1 and MiniMax-H3-Image take text, reference images or both in one checkpoint. Separate inpainting models are becoming a legacy of the U-Net era.
- **Licences tightened.** Qwen-Image was Apache-2.0 and Qwen-Image-2.1 is research-only. Under Apache or MIT terms the choice is still good: Z-Image, FLUX.2 [klein] 4B, Qwen-Image-2512, ERNIE-Image and Ming-Image.

## The models

Parameter counts are for the denoiser alone. The rating is the [Artificial Analysis open-weights text-to-image board](https://artificialanalysis.ai/image/leaderboard/text-to-image/open-weights), read on 22 December 2026, on which FLUX.2 [dev] is fixed at 1000. Models marked n/a have no score recorded here.

### Current

| Model | Released | Denoiser | Text encoder | Steps | Licence | Rating |
|---|---|---|---|---|---|---|
| Ming-Image-0.2-Design | Nov 2026 | 6B | Ling-mini-2.0 | see card | MIT | 1094 |
| MiniMax-H3-Image | Nov 2026 | 33.1B | Qwen3-VL (67 GB) | 6 | Community; excludes the EU, UK, South Korea and US | 1063 |
| Qwen-Image-2.1 | Sep 2026 | 7B | Qwen3-VL-8B | 40; Turbo 8 | Qwen Research | 1046 |
| FLUX 3 Image Klein | Oct 2026 | 5.6B | Qwen3-VL-4B | 16; Base 50 | FLUX Kommunity; free commercial use below US\$5M revenue | 1037 |
| Fibo 2.0 Dev | Oct 2026 | 8B | 4B vision-language model | 50 | CC BY-NC 4.0; commercial by agreement | 1036 |
| Ideogram 4.6 Dev | Dec 2026 | 9.3B | Qwen3-VL-8B | 12 | Ideogram 4.6 agreement; free business use below US\$1M revenue | n/a |
| Ideogram 4 | Jun 2026 | 9.3B | Qwen3-VL-8B | up to 48 | Non-commercial | 1024 |
| FLUX.2 [dev] | Nov 2025 | 32B | Mistral Small 3 (24B) | 28 to 50 | FLUX Non-Commercial | 1000 |
| Cosmos3-Super-Text2Image | May 2026 | 64B | Built in | also a 4-step version | OpenMDW-1.1 | 986 |
| HiDream-O1-Image | May 2026 | 8B, on pixels | Built in | 50; Dev 28 | MIT | 979 |
| Z-Image Turbo / Z-Image | Nov 2025 / Jan 2026 | 6B | Qwen3-4B | 8 / 28 to 50 | Apache-2.0 | 934 (Turbo) |
| FLUX.2 [klein] 9B | Jan 2026 | 9B | Qwen3-8B | 4; Base 50 | FLUX Non-Commercial | 928 |
| FLUX.2 [klein] 4B | Jan 2026 | 4B | Qwen3-4B | 4; Base 50 | Apache-2.0 | 835 |
| Krea 2 Turbo / Raw | Jun 2026 | 12.9B | Qwen3-VL-4B | 8 / more | Krea 2 Community; limits on larger companies | n/a |
| ERNIE-Image / Turbo | Apr 2026 | 8B | Ministral 3 3B | 50 / 8 | Apache-2.0 | n/a |

### Established

| Model | Released | Denoiser | Text encoder | Steps | Licence | Rating |
|---|---|---|---|---|---|---|
| Qwen-Image, updated as 2512 | Aug / Dec 2025 | 20B | Qwen2.5-VL-7B | 50; 4 to 8 with a Lightning LoRA | Apache-2.0 | 910 (Aug 2025) |
| FLUX.1 [dev] | Aug 2024 | 12B | CLIP-L + T5-XXL | 20 to 30 | FLUX Non-Commercial | 810 |
| FLUX.1 [schnell] | Aug 2024 | 12B | CLIP-L + T5-XXL | 1 to 4 | Apache-2.0 | 743 |
| Chroma1-HD | Aug 2025 | 8.9B | T5-XXL | 20 to 40 | Apache-2.0 | n/a |
| SD 3.5 Large / Medium | Oct 2024 | 8.1B / 2.5B | CLIP-L + bigG + T5-XXL | 28 to 40 | Stability Community; free below US\$1M revenue | n/a |
| SDXL and its fine-tunes | Jul 2023 | 2.6B U-Net | CLIP-L + bigG | 25 to 35; 4 to 8 distilled | OpenRAIL++-M | n/a |
| SD 1.5 | Oct 2022 | 0.86B U-Net | CLIP-L | 20 to 30 | OpenRAIL-M | n/a |

> **How to read a rating gap.** Ratings come from blind votes between two images for the same prompt. A gap of 100 points means the higher model wins about 64% of the time, and 25 points means about 54%. The top four span 57 points, about a 58% win rate from first to fourth. The ratings also say nothing about speed, licence, editing, LoRA support or your particular style, and any new model can move within weeks.
{: .key }

Two entries need a caution. The H3-Image licence does not grant use in the European Union, the United Kingdom, South Korea or the United States, and elsewhere asks companies above US\$1M in revenue to obtain permission. HunyuanImage 3.0 (Tencent, September 2025, 80B mixture-of-experts) is also open-weight, but its model card asks for at least three 80 GB GPUs.

## Two generations

SD 1.5 and SDXL belong to one design generation and nearly everything since to another. The differences explain most of what you notice in use.

| | U-Net generation | Transformer generation |
|---|---|---|
| Models | SD 1.5, SDXL, Pony V6, Illustrious, NoobAI | SD 3.5, FLUX, Qwen-Image, Z-Image and later |
| How text enters | Image regions read the prompt (cross-attention) | Text and image share one sequence and read each other |
| Text encoder | CLIP | T5, then full language and vision-language models |
| Training target | Noise | Flow velocity |
| Latent | 4 channels at 1/8 size | 16 to 32 channels at 1/8, or more at 1/16 |
| Strong at | Style variety, tags, low cost, add-ons | Long prompts, counting, layout, lettering, editing |
| Weak at | Relations between objects, text, hands | Memory use, smaller add-on libraries |

**Why prompts are followed better.** Two causes work together. A language model keeps the grammar that says which adjective belongs to which noun, and joint attention lets each image patch look it up. Swapping only the encoder on an old U-Net does not get you there.

**Why small text became legible.** An 8×8 pixel patch holds 192 numbers. SDXL's VAE keeps 4 of them and FLUX.1's keeps 16. A thin letter stroke has to survive that before the denoiser gets to work on it.

[Diffusion Fundamentals](stable-diffusion-fundamentals.html) explains the mechanisms.

## Family notes

**SDXL** remains one of the most downloaded image models on Hugging Face more than three years after release. The reasons are practical: it fits in 8 GB, it trains cheaply, and thousands of LoRAs and full fine-tunes exist, above all for anime. Its prompt understanding is its limit. See [SDXL](sdxl-guide.html) and [Community Fine-Tunes](pony-and-finetunes.html).

**Stable Diffusion 3.5** introduced the joint-attention transformer to open weights. It never gathered the community that SDXL and FLUX.1 have, and there is little reason to start a new project on it today. See [Stable Diffusion 3](sd3-guide.html).

**FLUX** (Black Forest Labs) is three generations in. FLUX.1 [dev] still has the largest LoRA library of any transformer model. FLUX.2 [dev] adds editing with several reference images. FLUX.2 [klein] 4B is the small Apache-2.0 option. FLUX 3 Image Klein (15 October 2026) accepts up to ten references and bounding boxes, and outputs up to 4K. It expects long captions, so BFL recommends always running its separate 9B prompt upsampler. Weights for a larger FLUX 3 [dev] have been announced but were not out in early December 2026. See [FLUX](flux-guide.html).

**Qwen-Image** (Alibaba) made its name on lettering in English and Chinese. The 20B Apache-2.0 line ends with the 2512 update. Version 2.1 is a different, smaller model: 7B, 2048×2048 by default, transparent RGBA output, and editing with up to ten references. It is licensed for research, with commercial use by separate agreement.

**Z-Image** (Alibaba's Tongyi Lab) showed that 6B is enough for good photographic images in 8 steps. The undistilled Z-Image, released in January 2026, supports CFG and negative prompts and is the one to train on. Turbo is the one to generate with. The Apache-2.0 licence makes it a common base for fine-tuning.

**Krea 2** separates the roles explicitly: train LoRAs on Raw, then apply them to the 8-step Turbo. The licence requires content filtering in deployments and sets terms by company size; read it before commercial use.

**Ideogram 4** and **Ming-Image** target graphic design: posters, interfaces, exact lettering. Both work best from structured prompts that state each element and its position. Ideogram 4 ships two transformers, one conditional and one unconditional, for its guidance. Ideogram 4.6 Dev (9 December 2026) adds editing, needs 12 steps without guidance and allows small businesses to use it. Ming has a companion model that splits a design into transparent layers.

**HiDream-O1-Image** has neither a VAE nor a separate text encoder. One 8B transformer processes pixels and text together. **ERNIE-Image** (Baidu) is a conventional 8B model with permissive terms.

## What it costs to run

Three numbers set the cost of an image: the size of the denoiser, the calls per step, and the number of steps. CFG needs two calls per step, and distilled models need one.

| Model | Calls for one image | 16-bit denoiser | Smallest common build |
|---|---|---|---|
| SDXL | 30 steps × 2 = 60 | 5.1 GB | 5.1 GB (fp16) |
| SDXL with a DMD2 LoRA | 4 × 1 = 4 | 5.1 GB | 5.1 GB |
| FLUX.2 [klein] 4B | 4 × 1 = 4 | 7.8 GB | about 4 GB (fp8) |
| Z-Image Turbo | 8 × 1 = 8 | 12.3 GB | 4.5 GB (NVFP4) |
| FLUX 3 Image Klein | 16 × 1 = 16 | 11.1 GB | 5.3 GB (NVFP4) |
| Qwen-Image-2.1 | 40 steps, or 8 × 1 with Turbo | 14.2 GB | 7.3 GB (int8) |
| Qwen-Image-2512 | 50 × 2 = 100 | 40.9 GB | about 12 GB (GGUF Q4) |
| FLUX.2 [dev] | 28 to 50 × 1 | 64.4 GB | about 18 GB (GGUF Q4) |

A call to a 20B model costs several times a call to a 6B one, so Qwen-Image-2512 without a Lightning LoRA is tens of times more work per image than Z-Image Turbo. To estimate memory, take the largest single component, add 1 to 3 GB of working space for a 1 MP image, and assume the interface moves the text encoder off the GPU after use. [Model Types](model-types.html#memory-requirements) has the encoder sizes, and [Optimization](optimization-guide.html) covers low-bit builds and offloading.

## Choosing

```mermaid
flowchart TD
    A{"Commercial product?"} -->|Yes| B{"Revenue above the<br/>licence threshold?"}
    A -->|"No, or research"| C{"Anime or<br/>illustration?"}
    B -->|No| D["FLUX 3 Klein, Z-Image<br/>or klein 4B"]
    B -->|"Yes, or unsure"| E["Apache / MIT:<br/>Z-Image, klein 4B,<br/>Qwen-Image-2512, Ming"]
    C -->|Yes| F["Illustrious or NoobAI<br/>on SDXL"]
    C -->|No| G{"VRAM?"}
    G -->|"8 GB"| H["SDXL, or a 4-bit or int8<br/>Z-Image or FLUX 3 Klein"]
    G -->|"12 to 24 GB"| I["FLUX 3 Klein or<br/>Qwen-Image-2.1"]
```

| Need | First choice | Also consider |
|---|---|---|
| Permissive licence, good all round | Z-Image Turbo | FLUX.2 [klein] 4B, ERNIE-Image |
| Best quality on one consumer GPU | FLUX 3 Image Klein | Qwen-Image-2.1 (research) |
| Posters, signs, interfaces | Ming-Image-0.2-Design | Ideogram 4.6 Dev (revenue limit), Qwen-Image-2512 |
| Editing with reference images | FLUX 3 Image Klein, Qwen-Image-2.1 | FLUX.2 [klein], Qwen-Image-Edit-2511 |
| Transparent images | Qwen-Image-2.1 | Ming-Image |
| Anime, tags, characters | Illustrious or NoobAI | Pony V6 |
| Interactive speed | FLUX.2 [klein] 4B | SDXL with DMD2 or Lightning |
| Training your own LoRA | Z-Image, or a Klein Base | SDXL (cheapest), Krea 2 Raw |
| Widest choice of ready-made add-ons | SDXL | FLUX.1 [dev], SD 1.5 |

Before committing, run twenty of your own prompts through two or three candidates with several fixed seeds. The differences that matter to you are often not the ones a public rating measures.

## Prompting by family

The same picture, asked for in the way each family was trained to hear it:

| Family | Prompt |
|---|---|
| SD 1.5 | `portrait of a girl, red hair, blue eyes, smile, outdoors, soft light, masterpiece` |
| Pony V6 | `score_9, score_8_up, score_7_up, 1girl, red hair, blue eyes, smile, outdoors` |
| Illustrious, NoobAI | `masterpiece, best quality, 1girl, red hair, blue eyes, smile, outdoors` |
| SDXL, photographic | `Portrait of a smiling young woman with red hair and blue eyes, outdoors in soft evening light` |
| Language-model encoders | `A close portrait of a young woman with wavy red hair and blue eyes, smiling at the camera. She stands in a meadow in the last hour of daylight, lit from behind, with the background out of focus. 85mm photograph.` |

Tags such as `masterpiece` and `8k` mean something only to models trained on captions that contained them.

## Compatibility

LoRAs, ControlNets and image adapters belong to one architecture. Nothing carries over from SDXL to FLUX, from FLUX.1 to FLUX.2, or from FLUX.2 to FLUX 3. Fine-tunes of one base share add-ons to a degree: an SDXL LoRA loads on Illustrious, though its style may not come through cleanly. Pony is the trap here, because V6 is SDXL and V7 is built on AuraFlow. [Model Types](model-types.html#compatibility) has the table.

## See also

- [Model Types](model-types.html): components, file formats and memory
- [FLUX](flux-guide.html), [SDXL](sdxl-guide.html), [Stable Diffusion 3](sd3-guide.html): the families in depth
- [Inpainting & Editing](inpainting-editing.html): editing models compared
- [LoRA Training](lora-training.html): training on these bases
