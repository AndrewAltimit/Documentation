---
layout: docs
title: "Image Generation"
description: "How open-weight image generators work, which model to pick in December 2026, and how to get from a prompt to a finished picture."
permalink: /docs/ai-ml/
---

An image generator turns random noise into a picture that fits a description. It does this in small steps: a network looks at a noisy image, estimates what is noise and what is picture, removes a little of the noise, and repeats. Everything on these pages is a detail of that loop: which network runs it, how the prompt steers it, how to add your own style or a fixed pose, and how to make it fit on the GPU you have.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 340" role="img" aria-label="The image generation pipeline: prompt, text encoder, denoiser loop, VAE and image, with four kinds of add-on attached to the denoiser">
  <defs><marker id="ah-pipe" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="box" x="10" y="60" width="92" height="56" rx="5"/>
  <text class="th" x="56" y="84" text-anchor="middle">Prompt</text>
  <text class="t2" x="56" y="103" text-anchor="middle">words</text>
  <rect class="w2" x="136" y="60" width="122" height="56" rx="5"/>
  <text class="th" x="197" y="84" text-anchor="middle">Text encoder</text>
  <text class="t2" x="197" y="103" text-anchor="middle">runs once</text>
  <rect class="box" x="136" y="168" width="122" height="56" rx="5"/>
  <text class="th" x="197" y="192" text-anchor="middle">Random latent</text>
  <text class="t2" x="197" y="211" text-anchor="middle">chosen by the seed</text>
  <rect class="hot" x="306" y="60" width="164" height="164" rx="6"/>
  <text class="th" x="388" y="96" text-anchor="middle">Denoiser</text>
  <text class="t2" x="388" y="118" text-anchor="middle">U-Net or transformer</text>
  <text class="t2" x="388" y="140" text-anchor="middle">removes a little noise</text>
  <text class="t2" x="388" y="158" text-anchor="middle">per call, guided by</text>
  <text class="t2" x="388" y="176" text-anchor="middle">the prompt</text>
  <path class="edge" d="M430 60C430 18 346 18 346 54" marker-end="url(#ah-pipe)"/>
  <text class="t2" x="388" y="18" text-anchor="middle">repeat 4 to 50 times</text>
  <rect class="w3" x="516" y="114" width="92" height="56" rx="5"/>
  <text class="th" x="562" y="138" text-anchor="middle">VAE</text>
  <text class="t2" x="562" y="157" text-anchor="middle">runs once</text>
  <rect class="box" x="640" y="106" width="72" height="72" rx="3"/>
  <text class="th" x="676" y="147" text-anchor="middle">Image</text>
  <path class="edge" d="M102 88H130" marker-end="url(#ah-pipe)"/>
  <path class="edge" d="M258 88H300" marker-end="url(#ah-pipe)"/>
  <path class="edge" d="M258 196H300" marker-end="url(#ah-pipe)"/>
  <path class="edge" d="M470 142H510" marker-end="url(#ah-pipe)"/>
  <path class="edge" d="M608 142H634" marker-end="url(#ah-pipe)"/>
  <rect class="box" x="30" y="280" width="154" height="50" rx="5"/>
  <text class="th" x="107" y="301" text-anchor="middle">Image prompt</text>
  <text class="t2" x="107" y="319" text-anchor="middle">extra attention input</text>
  <rect class="box" x="207" y="280" width="154" height="50" rx="5"/>
  <text class="th" x="284" y="301" text-anchor="middle">LoRA</text>
  <text class="t2" x="284" y="319" text-anchor="middle">changes the weights</text>
  <rect class="box" x="384" y="280" width="154" height="50" rx="5"/>
  <text class="th" x="461" y="301" text-anchor="middle">ControlNet</text>
  <text class="t2" x="461" y="319" text-anchor="middle">adds pose, depth, edges</text>
  <rect class="box" x="561" y="280" width="154" height="50" rx="5"/>
  <text class="th" x="638" y="301" text-anchor="middle">Sampler, guidance</text>
  <text class="t2" x="638" y="319" text-anchor="middle">decide each step</text>
  <path class="edge dash" d="M107 280V256H336V230" marker-end="url(#ah-pipe)"/>
  <path class="edge dash" d="M284 280V264H372V230" marker-end="url(#ah-pipe)"/>
  <path class="edge dash" d="M461 280V264H406V230" marker-end="url(#ah-pipe)"/>
  <path class="edge dash" d="M638 280V256H442V230" marker-end="url(#ah-pipe)"/>
</svg>
<figcaption>Almost all the computation, and almost every way of steering the result, happens in the denoiser loop. The pages below are organised around this picture.</figcaption>
</figure>

- **Text encoder.** Turns the prompt into vectors. Older models use CLIP, which reads a prompt as a loose bag of concepts. Newer ones use a language model, which is why they can follow "the red cube is left of the blue sphere" and spell a sign correctly.
- **Denoiser.** The large network, and what people usually mean by "the model". SD 1.5 and SDXL use a convolutional U-Net. Nearly everything since 2024 uses a transformer.
- **VAE.** Converts between pixels and the compressed **latent** in which the denoiser works. For SDXL this means 48 times fewer numbers to process.
- **Add-ons.** A LoRA teaches a style or character, a ControlNet fixes the pose or layout, and an image prompt supplies a visual reference. Each is made for one model family and does not work on another.

[Diffusion Fundamentals](stable-diffusion-fundamentals.html) explains the loop and lets you operate one. [Model Types](model-types.html) covers the files and which fit together.

## Where to start

| You want to | Read | Then |
|---|---|---|
| Understand how it works | [Diffusion Fundamentals](stable-diffusion-fundamentals.html) | [Model Types](model-types.html) |
| Choose a model | [Base Models Compared](base-models-comparison.html) | [SDXL](sdxl-guide.html), [SD3](sd3-guide.html), [FLUX](flux-guide.html) or [Community Fine-Tunes](pony-and-finetunes.html) |
| Make pictures | [ComfyUI](comfyui-guide.html) | [Advanced Techniques](advanced-techniques.html) |
| Fix a pose, depth or outline | [ControlNet](controlnet.html) | [ComfyUI](comfyui-guide.html) |
| Change an existing picture | [Inpainting & Editing](inpainting-editing.html) | [FLUX](flux-guide.html) |
| Teach a style or character | [LoRA Training](lora-training.html) | [Community Fine-Tunes](pony-and-finetunes.html) |
| Make video, audio or 3D | [Video Generation](video-generation.html) | [Output Formats](output-formats.html) |
| Fit a smaller GPU, or go faster | [Optimization](optimization-guide.html) | [Model Compression](model-compression.html) |
| Run it as a service | [Production Pipelines](production-pipelines.html) | [Production ML](mlops-production.html) |

## Which model in December 2026

Four starting points cover most needs. [Base Models Compared](base-models-comparison.html) has the full table, the licences and the reasoning.

| Situation | Start with | Why |
|---|---|---|
| A product, no licence worries | Z-Image Turbo or FLUX.2 [klein] 4B | Apache-2.0, few steps, consumer GPU |
| Best quality on one consumer GPU | FLUX 3 Image Klein, or Qwen-Image-2.1 for research | Among the highest-rated open weights; both also edit images |
| Anime and illustration | An Illustrious or NoobAI checkpoint (SDXL) | Deep character and style knowledge, very large LoRA library |
| 8 GB card, or an old workflow | An SDXL fine-tune | Small, fast, supported by every tool |

> **Check the licence of the exact checkpoint.** Terms change between versions of the same family. Qwen-Image was Apache-2.0; Qwen-Image-2.1 is for research only.
{: .warning }

## First image

These pages use **ComfyUI**, because its graph shows every component and because the same graph can run headless in [production](production-pipelines.html). Install the desktop app or the portable Windows build, or run it from source:

```bash
git clone https://github.com/Comfy-Org/ComfyUI.git
cd ComfyUI
python -m venv .venv && source .venv/bin/activate      # Python 3.12 to 3.14
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130   # NVIDIA
pip install -r requirements.txt
python main.py                                         # then open http://127.0.0.1:8188
```

Open the template browser, choose a text-to-image template, let it download the files it asks for, type a prompt and queue it. The [ComfyUI guide](comfyui-guide.html) explains the nodes, the model folders and the API.

ComfyUI is not the only interface. As of December 2026:

| Interface | Style | Status |
|---|---|---|
| ComfyUI | Node graph | Very active; usually supports new models on release day |
| SwarmUI | Prompt form on top of a ComfyUI backend | Active |
| InvokeAI | Canvas and layers | Active; version 7 |
| SD.Next | Tabs, many backends | Active |
| Forge Classic / Neo | Tabs in the style of Automatic1111 | Active fork; the original Forge has not changed since June 2025 |
| Automatic1111 | Tabs and extensions | Last release February 2025; keep it for existing setups only |

## Prompting in one paragraph

Match the prompt to what the text encoder was trained on. Anime fine-tunes of SDXL expect comma-separated Danbooru tags. Base SDXL and photographic fine-tunes like one or two short sentences. Models with a language-model encoder want a full description: subject first, then setting, composition, light and style, with any lettering in quotation marks. Several 2026 models are trained on long structured captions and ship a **prompt upsampler** that expands a short request; skipping it noticeably weakens the result.

## When it goes wrong

| Symptom | Likely cause | First thing to try |
|---|---|---|
| Out of memory | Weights plus resolution exceed VRAM | An fp8, int8 or 4-bit build; let the interface offload the text encoder |
| Black image | The SDXL VAE overflowed in fp16 | The fp16-fix VAE, or decode in bf16 |
| Grey, noisy image | Wrong VAE or wrong prediction type | The VAE and sampling settings from the model card |
| Burnt colours, harsh contrast | Guidance too high | Lower CFG; use exactly 1 on distilled models |
| Two heads, repeated subjects | Resolution far above what the model was trained on | Generate at native size, then upscale |
| LoRA has no effect | Made for another family, or trigger word missing | Check the family first, then the trigger word |
| Soft or smeared detail | Too few steps on a model that is not distilled | 20 to 30 steps |

## See also

- [Diffusion Fundamentals](stable-diffusion-fundamentals.html): the mechanism, with an interactive sampler
- [Base Models Compared](base-models-comparison.html): sizes, licences and quality ratings
- [ComfyUI](comfyui-guide.html): building and automating workflows
- [AI Fundamentals](../technology/ai/): the machine learning underneath
