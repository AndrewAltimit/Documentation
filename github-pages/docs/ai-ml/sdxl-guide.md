---
layout: docs
title: "Image Generation: SDXL"
description: "How Stable Diffusion XL works, the settings it expects, and why it is still in daily use three years after release."
permalink: /docs/ai-ml/sdxl-guide.html
---

SDXL (Stability AI, July 2023) is the last and largest of the U-Net image models, and still one of the most downloaded. Newer models follow complicated prompts and spell words far better. SDXL holds on because it fits on an 8 GB GPU, draws an image in 4 to 30 steps, and has a larger collection of LoRAs, ControlNets and fine-tunes than any newer architecture. Most anime and illustration work with open models still runs on it, through Illustrious XL and NoobAI XL.

After reading this page you should be able to set it up correctly the first time, understand its two odd features (size conditioning and the refiner), and know which fine-tune conventions apply. To compare it with other models, see [Base Models Compared](base-models-comparison.html).

## Quick settings

| Setting | Value | Why |
|---|---|---|
| Resolution | One of the [1 MP buckets](#resolutions-and-aspect-ratios) | Other sizes repeat or crop subjects |
| Steps | 25-35 | Little gain past 40 with DPM++ |
| CFG | 5-7 | 8 or more burns colours |
| Sampler and scheduler | `dpmpp_2m` or `dpmpp_2m_sde`, `karras` | Euler a for many anime fine-tunes |
| CLIP skip | Leave alone | SDXL already reads the second-to-last layer. "Clip skip 2" on a model card means this default |
| Negative prompt | Short and specific | Long SD 1.5 lists help little |
| VAE | fp16-fix, or decode in bf16 or fp32 | The original overflows in fp16 |
| Crop conditioning | (0, 0) | Whole subject in frame |

These suit base SDXL and photographic fine-tunes. If a fine-tune's model card says otherwise, follow the card.

## Architecture

### Specifications

| Property | Value |
|----------|-------|
| Backbone | U-Net with 70 transformer blocks, 2.6B parameters |
| Total base model | ~3.5B parameters (U-Net + both text encoders + VAE) |
| Refiner | Separate ~2.3B U-Net; ~6.6B parameters for base + refiner together |
| Text encoders | CLIP ViT-L/14 (hidden size 768) + OpenCLIP ViT-bigG/14 (hidden size 1280) |
| Cross-attention context | 77 tokens × 2048 channels |
| Extra conditioning | Pooled text embedding + original size, crop offset, target size |
| Latent space | KL-f8 VAE: 8× spatial downsample, 4 channels (128×128×4 at 1024×1024) |
| Training objective | ε-prediction (noise prediction), discrete DDPM schedule |
| Native resolution | ~1024×1024, multi-aspect buckets |
| Checkpoint size | ~6.9 GB base, ~6.1 GB refiner (fp16 safetensors) |
| License | CreativeML OpenRAIL++-M (commercial use allowed, with use restrictions) |

### Data Flow

Both text encoders feed the U-Net's cross-attention layers. A separate global vector carries the pooled text embedding and the geometry values, and is added to the timestep embedding.

```mermaid
flowchart TD
    Prompt["Prompt"] --> E1["CLIP ViT-L<br/>penultimate layer, 77×768"]
    Prompt --> E2["OpenCLIP ViT-bigG<br/>penultimate layer, 77×1280"]
    E1 --> Ctx["Context c: 77×2048"]
    E2 --> Ctx
    E2 --> Pool["Pooled embedding<br/>1280"]
    Geo["original_size, crop_coords,<br/>target_size (6 integers)"] --> Four["Fourier embedding<br/>6×256 = 1536"]
    Pool --> Vec["Global vector v: 2816"]
    Four --> Vec
    T["Timestep t"] --> TE["Timestep embedding"]
    Vec --> TE
    Noise["Latent noise<br/>128×128×4"] --> UNet["U-Net"]
    Ctx -->|cross-attention| UNet
    TE -->|added to every ResNet block| UNet
    UNet -->|repeat for N steps| Lat["Denoised latent"]
    Lat --> VAE["VAE decode"] --> Img["1024×1024 image"]
```

### U-Net Changes Relative to SD 1.5

SDXL has three times the parameters of SD 1.5, and they are not spread evenly.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 304" role="img" aria-label="Resolution levels of the SD 1.5 and SDXL U-Nets with their transformer depth">
  <text class="th" x="10" y="22">SD 1.5: 0.86B parameters</text>
  <text class="t2" x="10" y="40">512 px input; 16 transformer blocks in total</text>
  <rect class="w1" x="10" y="54" width="92.8" height="40" rx="3"/>
  <text class="t2" x="112.8" y="71">64×64, 320 channels</text>
  <rect class="f2" x="112.8" y="78" width="7" height="12"/>
  <text class="t2" x="126.8" y="89">1 per attention block</text>
  <rect class="w1" x="10" y="106" width="46.4" height="40" rx="3"/>
  <text class="t2" x="66.4" y="123">32×32, 640 channels</text>
  <rect class="f2" x="66.4" y="130" width="7" height="12"/>
  <text class="t2" x="80.4" y="141">1 per attention block</text>
  <rect class="w1" x="10" y="158" width="23.2" height="40" rx="3"/>
  <text class="t2" x="43.2" y="175">16×16, 1280 channels</text>
  <rect class="f2" x="43.2" y="182" width="7" height="12"/>
  <text class="t2" x="57.2" y="193">1 per attention block</text>
  <rect class="box" x="10" y="210" width="11.6" height="40" rx="3"/>
  <text class="t2" x="31.6" y="227">8×8, 1280 channels</text>
  <text class="t2" x="31.6" y="245">convolutions only</text>
  <rect class="w3" x="10" y="262" width="11.6" height="30" rx="3"/>
  <text class="t2" x="31.6" y="282">middle: 1 transformer block</text>
  <text class="th" x="330" y="22">SDXL: 2.6B parameters</text>
  <text class="t2" x="330" y="40">1024 px input; 70 transformer blocks in total</text>
  <rect class="box" x="330" y="54" width="185.6" height="40" rx="3"/>
  <text class="t2" x="525.6" y="71">128×128, 320 channels</text>
  <text class="t2" x="525.6" y="89">convolutions only</text>
  <rect class="w1" x="330" y="106" width="92.8" height="40" rx="3"/>
  <text class="t2" x="432.8" y="123">64×64, 640 channels</text>
  <rect class="f2" x="432.8" y="130" width="7" height="12"/>
  <rect class="f2" x="441.8" y="130" width="7" height="12"/>
  <text class="t2" x="455.8" y="141">2 per attention block</text>
  <rect class="w1" x="330" y="158" width="46.4" height="40" rx="3"/>
  <text class="t2" x="386.4" y="175">32×32, 1280 channels</text>
  <rect class="f2" x="386.4" y="182" width="7" height="12"/>
  <rect class="f2" x="395.4" y="182" width="7" height="12"/>
  <rect class="f2" x="404.4" y="182" width="7" height="12"/>
  <rect class="f2" x="413.4" y="182" width="7" height="12"/>
  <rect class="f2" x="422.4" y="182" width="7" height="12"/>
  <rect class="f2" x="431.4" y="182" width="7" height="12"/>
  <rect class="f2" x="440.4" y="182" width="7" height="12"/>
  <rect class="f2" x="449.4" y="182" width="7" height="12"/>
  <rect class="f2" x="458.4" y="182" width="7" height="12"/>
  <rect class="f2" x="467.4" y="182" width="7" height="12"/>
  <text class="t2" x="481.4" y="193">10 per attention block</text>
  <rect class="w3" x="330" y="210" width="46.4" height="30" rx="3"/>
  <text class="t2" x="386.4" y="230">middle: 10 transformer blocks</text>
</svg>
<figcaption>The levels of each U-Net at its native image size. Bar length is the width of the feature map; each small mark is one transformer block in an attention block at that level (the downsampling path has two attention blocks per level, the upsampling path three). SDXL removes attention from its largest map and stacks it ten deep on the 32×32 map, where it is cheap.</figcaption>
</figure>

Attention compares every position with every other, so its cost grows with the fourth power of the side length. One layer on a 128×128 map would cost 256 times as much as on a 32×32 map. SDXL therefore leaves its largest map to convolutions and puts most of its transformer blocks on the smallest. Those blocks also read a wider text context, 2048 channels against 768.

## Dual Text Encoders

The most consequential change from SD 1.5 is that SDXL encodes the prompt with two text encoders and concatenates their outputs.

| Encoder | Origin | What SDXL uses |
|---------|--------|----------------|
| CLIP ViT-L/14 | OpenAI; the same encoder SD 1.5 used | Penultimate-layer token states (768-d) |
| OpenCLIP ViT-bigG/14 | LAION-trained; about 5× larger | Penultimate-layer token states (1280-d) **and** the pooled embedding |

If $h_L$ and $h_G$ are the per-token hidden states of the two encoders, the cross-attention context is their channel-wise concatenation:

$$
c = \mathrm{concat}(h_L, h_G) \in \mathbb{R}^{77 \times 2048}
$$

The global conditioning vector joins the pooled bigG embedding $p_G$ with Fourier-feature embeddings of the six geometry integers described in the next section:

$$
v = \mathrm{concat}\big(p_G,\; \phi(h_{\text{orig}}, w_{\text{orig}}),\; \phi(c_{\text{top}}, c_{\text{left}}),\; \phi(h_{\text{tgt}}, w_{\text{tgt}})\big) \in \mathbb{R}^{1280 + 1536}
$$

The U-Net reads $c$ in every cross-attention layer and adds $v$ to its timestep embedding, so both the words and the requested geometry affect every denoising step.

### Consequences for Prompting

- **Descriptive phrasing works.** The bigG encoder handles short natural-language sentences better than SD 1.5's encoder did. For base SDXL and photographic fine-tunes, *"a young woman sitting on a park bench on a sunny afternoon, shallow depth of field"* usually beats a comma-separated tag list. CLIP is still a bag-of-concepts encoder, though. Complex spatial relations ("the red cube to the left of the blue sphere") remain unreliable. Models with T5 or LLM text encoders handle those better.
- **Quality tags have little effect on base SDXL.** `masterpiece, best quality` carry much less weight than on SD 1.5. They matter again on fine-tunes trained with them, such as Illustrious and NoobAI (`masterpiece, best quality`) and Pony V6 (`score_9, score_8_up, ...`).
- **Each encoder still has a 77-token window.** Front-ends such as ComfyUI, A1111, and Forge encode longer prompts in 75-token chunks and concatenate the results. This works, but concepts in later chunks tend to have weaker influence.
- **The two encoders can take different text.** ComfyUI's `CLIPTextEncodeSDXL` node exposes separate `text_g` and `text_l` inputs, and diffusers accepts `prompt` and `prompt_2`. Most people send the same text to both, and there is little evidence that splitting it helps consistently.

## Size and Crop Conditioning

Earlier models learned two bad habits from their data. Small images were either thrown away or upscaled, which taught the model that blur is normal. Random crops taught it that heads are often cut off. SDXL keeps the imperfect images but tells the model what was done to each, as six numbers. At generation time you supply the numbers of a good image.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 242" role="img" aria-label="A training crop that cuts through a figure, the six numbers recorded with it, and the numbers used at generation time">
  <defs><marker id="ah-crop" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="20" y="24">Training image, 1536×1024</text>
  <rect class="box" x="20" y="36" width="288" height="192" rx="3"/>
  <rect class="hot" x="112" y="36" width="192" height="192"/>
  <circle class="w2" cx="96" cy="92" r="26"/>
  <path class="w2" d="M52 228V170Q52 126 96 126Q140 126 140 170V228z"/>
  <text class="t2" x="208" y="60" text-anchor="middle">random crop</text>
  <text class="t2" x="208" y="220" text-anchor="middle">1024×1024</text>
  <path class="edge" d="M316 132H352" marker-end="url(#ah-crop)"/>
  <rect class="hot" x="364" y="36" width="150" height="192" rx="3"/>
  <text class="th" x="439" y="62" text-anchor="middle">What the U-Net sees</text>
  <text class="t2" x="439" y="96" text-anchor="middle">the cropped pixels:</text>
  <text class="t2" x="439" y="114" text-anchor="middle">head cut off at the left</text>
  <text class="t2" x="439" y="150" text-anchor="middle">and six integers:</text>
  <text class="tm" x="439" y="170" text-anchor="middle">(1024, 1536)</text>
  <text class="tm" x="439" y="190" text-anchor="middle">(0, 491)</text>
  <text class="tm" x="439" y="210" text-anchor="middle">(1024, 1024)</text>
  <path class="edge" d="M522 132H552" marker-end="url(#ah-crop)"/>
  <rect class="box" x="564" y="36" width="146" height="192" rx="3"/>
  <text class="th" x="637" y="62" text-anchor="middle">When you generate</text>
  <text class="t2" x="637" y="96" text-anchor="middle">ask for the numbers</text>
  <text class="t2" x="637" y="114" text-anchor="middle">of a good picture:</text>
  <text class="tm" x="637" y="150" text-anchor="middle">(1024, 1024)</text>
  <text class="tm" x="637" y="170" text-anchor="middle">(0, 0)</text>
  <text class="tm" x="637" y="190" text-anchor="middle">(1024, 1024)</text>
  <text class="t2" x="637" y="214" text-anchor="middle">large, uncropped</text>
</svg>
<figcaption>Size and crop conditioning. Because the damaged crop always arrived with the numbers that explain it, the model can attribute the cut-off head to those numbers instead of learning that heads are cut off.</figcaption>
</figure>

| Signal | Meaning during training | Effect at inference |
|--------|------------------------|---------------------|
| `original_size` (h, w) | Resolution of the source image before resizing | Large values ask for "high-resolution source" behavior. Small values (e.g. 256×256) produce blurry, low-detail output. |
| `crops_coords_top_left` (top, left) | Pixel offset of the random crop | `(0, 0)` gives centered, uncropped framing. Non-zero values produce subjects cut off at the edges. |
| `target_size` (h, w) | Output bucket resolution | Set it to the resolution you are generating. |

For normal use, set `original_size` and `target_size` to the size you are generating and leave the crop at `(0, 0)`.

Where these values are set:

- **ComfyUI:** `width`, `height`, `crop_w`, `crop_h`, `target_width`, and `target_height` on `CLIPTextEncodeSDXL`. The plain `CLIPTextEncode` node fills in defaults.
- **diffusers:** `original_size`, `crops_coords_top_left`, and `target_size` on the SDXL pipelines, plus `negative_original_size` and related arguments for the negative branch. A common trick is to set `negative_original_size=(512, 512)` so that low-resolution appearance is steered away from.
- **A1111 and Forge:** handled internally with sensible defaults.

## Resolutions and Aspect Ratios

SDXL was trained on **buckets**: groups of images with different shapes but about the same area, 1024² ≈ 1.05 megapixels, with sides that are multiples of 64. Generating at a bucket size gives the cleanest results.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 170" role="img" aria-label="SDXL landscape resolution buckets drawn to a common scale beside the SD 1.5 canvas">
  <rect class="box" x="12" y="81.6" width="40.4" height="40.4" rx="2"/>
  <text class="t2" x="32.224" y="106.776" text-anchor="middle">SD 1.5</text>
  <text class="t2" x="32.224" y="142" text-anchor="middle">512×512</text>
  <text class="t2" x="32.224" y="160" text-anchor="middle">0.26 MP</text>
  <rect class="w1" x="86.4" y="41.1" width="80.9" height="80.9" rx="2"/>
  <text class="th" x="126.896" y="86.552" text-anchor="middle">1:1</text>
  <text class="t2" x="126.896" y="142" text-anchor="middle">1024×1024</text>
  <text class="t2" x="126.896" y="160" text-anchor="middle">1.05 MP</text>
  <rect class="w1" x="193.3" y="51.2" width="91" height="70.8" rx="2"/>
  <text class="th" x="238.848" y="91.608" text-anchor="middle">9:7</text>
  <text class="t2" x="238.848" y="142" text-anchor="middle">1152×896</text>
  <text class="t2" x="238.848" y="160" text-anchor="middle">1.03 MP</text>
  <rect class="w1" x="310.4" y="56.3" width="96.1" height="65.7" rx="2"/>
  <text class="th" x="358.384" y="94.136" text-anchor="middle">19:13</text>
  <text class="t2" x="358.384" y="142" text-anchor="middle">1216×832</text>
  <text class="t2" x="358.384" y="160" text-anchor="middle">1.01 MP</text>
  <rect class="w1" x="432.4" y="61.3" width="106.2" height="60.7" rx="2"/>
  <text class="th" x="485.504" y="96.664" text-anchor="middle">7:4</text>
  <text class="t2" x="485.504" y="142" text-anchor="middle">1344×768</text>
  <text class="t2" x="485.504" y="160" text-anchor="middle">1.03 MP</text>
  <rect class="w1" x="564.6" y="71.4" width="121.3" height="50.6" rx="2"/>
  <text class="th" x="625.264" y="101.72" text-anchor="middle">12:5</text>
  <text class="t2" x="625.264" y="142" text-anchor="middle">1536×640</text>
  <text class="t2" x="625.264" y="160" text-anchor="middle">0.98 MP</text>
</svg>
<figcaption>Five SDXL buckets and the SD 1.5 canvas at the same scale. The shape changes and the area barely does. Swap width and height for portrait.</figcaption>
</figure>

| Ratio | Landscape | Portrait | Typical use |
|---|---|---|---|
| 1:1 | 1024×1024 | | General |
| 9:7 | 1152×896 | 896×1152 | Standard photo, portrait |
| 19:13 | 1216×832 | 832×1216 | Close to 3:2 film |
| 7:4 | 1344×768 | 768×1344 | Close to 16:9 |
| 12:5 | 1536×640 | 640×1536 | Banner |

Practical rules:

- **Stay near one megapixel.** Much larger latents (e.g. 2048×2048 in one pass) produce duplicated subjects, extra limbs, and tiled composition because the U-Net never saw that scale during training. Much smaller canvases (e.g. 512×512) look soft and badly composed.
- **Use multiples of 64.** Other sizes work but may be padded or cropped internally, and they fall between trained buckets.
- **Upscale in a second pass for large output.** Generate at a native bucket, then upscale and run img2img at low denoise (about 0.3-0.45), or use a tiled upscaler with a tile ControlNet. See [Advanced Techniques](advanced-techniques.html) for multi-stage workflows.

## VAE and Prediction Type

Two settings cause most "broken model" reports.

### VAE Precision

The SDXL VAE has the same architecture as the SD 1.x VAE but was retrained, and it gives better color and fine detail. Its internal activations exceed the fp16 range, so decoding in pure fp16 can return an all-black image. There are three fixes: decode in fp32 (A1111's `--no-half-vae`), decode in bf16, or use the community `madebyollin/sdxl-vae-fp16-fix` weights. That VAE is fine-tuned to stay in the fp16 range and decodes almost identically. Most current fine-tunes ship with the fixed VAE baked in.

### ε-Prediction vs v-Prediction Checkpoints

Base SDXL predicts noise (ε). Some later fine-tunes, notably the **NoobAI XL V-Pred** series, were retrained to predict *velocity* (v-prediction), often with a zero-terminal-SNR schedule. This extends the tonal range to true blacks and brights and fixes the washed-out mid-gray bias of ε-models. A v-pred checkpoint loaded as an ε-model produces gray, noisy garbage. In ComfyUI, add a `ModelSamplingDiscrete` node set to `v_prediction` (with `zsnr` if the model card says so). Forge and recent A1111 builds detect it from checkpoint metadata. LoRAs usually transfer between ε and v-pred models of the same family, but not always cleanly.

## The Refiner

SDXL 1.0 shipped with a second model, the **refiner**. Few people use it now, but it introduced an idea that later video models such as Wan 2.2 took up: different networks for different noise levels. It is a U-Net trained only on the low-noise end of the schedule, the last ~20% of timesteps, where fine texture is resolved. It differs from the base model in three ways: it uses only the OpenCLIP bigG encoder, it has a different channel layout, and it adds an **aesthetic-score** conditioning input (diffusers defaults: 6.0 positive, 2.5 negative).

### Handoff

The base model denoises from pure noise to about 80% of the schedule. It then passes the partially denoised **latent**, not a decoded image, to the refiner, which runs the remaining steps. The VAE decodes once, at the end.

```mermaid
sequenceDiagram
    participant B as Base U-Net
    participant R as Refiner U-Net
    participant V as VAE
    Note over B: steps 0 to 0.8 of the schedule<br/>(high to medium noise: composition)
    B->>R: noisy latent at t = 0.8
    Note over R: steps 0.8 to 1.0<br/>(low noise: texture, micro-detail)
    R->>V: clean latent
    V-->>V: decode to pixels
```

The SDXL paper calls this an **ensemble of expert denoisers**: two models, each specialized on part of the same noise schedule. A second, cruder mode also exists, in which the base finishes completely, the result is decoded, and the refiner runs as a low-denoise img2img pass. It works but wastes one decode and gives the refiner inputs it was not trained on.

In diffusers the handoff uses `denoising_end` and `denoising_start`:

```python
import torch
from diffusers import StableDiffusionXLPipeline, StableDiffusionXLImg2ImgPipeline

base = StableDiffusionXLPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    torch_dtype=torch.float16, variant="fp16", use_safetensors=True,
).to("cuda")
refiner = StableDiffusionXLImg2ImgPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-refiner-1.0",
    text_encoder_2=base.text_encoder_2, vae=base.vae,   # share weights
    torch_dtype=torch.float16, variant="fp16", use_safetensors=True,
).to("cuda")

prompt = "a lighthouse on a basalt cliff at dusk, long exposure, sharp focus"
latents = base(prompt=prompt, num_inference_steps=40,
               denoising_end=0.8, output_type="latent").images
image = refiner(prompt=prompt, num_inference_steps=40,
                denoising_start=0.8, image=latents).images[0]
```

In ComfyUI the same pattern uses two `KSamplerAdvanced` nodes. The base node gets `end_at_step = 32` and `return_with_leftover_noise = enable`. The refiner node gets `start_at_step = 32` and `add_noise = disable`, with the same total of 40 steps.

### Whether to Use the Refiner

In practice the community largely dropped it. Popular fine-tunes such as Juggernaut XL, RealVisXL, DreamShaper XL, and the entire anime branch were trained to look finished in one pass. A refiner trained against base SDXL can also pull a fine-tune's style back toward the base look. The refiner is only compatible with base SDXL's latent distribution, and LoRAs trained on the base do not apply to it.

| Use it when | Skip it when |
|-------------|--------------|
| Rendering with the original `sd_xl_base_1.0` checkpoint | Using any modern fine-tune |
| You want maximum photographic micro-texture and have ~13 GB of disk and VRAM headroom | On 8 GB cards or iterating quickly |
| No LoRA controls style | A LoRA or fine-tune controls style (the refiner ignores it) |

A cheaper way to add detail is a hires-fix pass (upscale plus low-denoise img2img) with the same model.

## Distilled Few-Step Variants

Several distillation methods produce SDXL checkpoints or LoRAs that need far fewer steps. They run at CFG ≈ 1-2 (guidance is baked in), so negative prompts have little or no effect.

| Variant | Method | Steps | Notes |
|---------|--------|-------|-------|
| LCM / LCM-LoRA (2023) | Latent consistency distillation | 4-8 | Available as a LoRA that plugs into any SDXL fine-tune; softer detail |
| SDXL Turbo (Nov 2023) | Adversarial diffusion distillation (ADD) | 1-4 | Trained at 512×512; commercial use needs a Stability AI license |
| SDXL Lightning (Feb 2024, ByteDance) | Progressive + adversarial distillation | 1, 2, 4, 8 | Full checkpoints and LoRAs; 1024px; good quality retention |
| Hyper-SD (2024, ByteDance) | Trajectory-segmented consistency + human feedback | 1-8 | LoRAs for SDXL, some CFG-preserving |
| DMD2 (2024) | Distribution matching distillation | 4 | Often the sharpest 4-step SDXL option; available as a LoRA |

Distilled LoRAs are commonly stacked on a normal fine-tune for fast previews. For the final render you then either keep the LoRA or switch back to a full-step sampler. See the [Optimization Guide](optimization-guide.html) for how distillation compares with other speed techniques.

## Fine-Tune Ecosystem

Every model below shares the SDXL architecture. SDXL LoRAs, ControlNets, and IP-Adapters therefore load on all of them, although a LoRA trained on a photographic checkpoint may look wrong on an anime one. The deeper a fine-tune's continued training, the further it drifts from base SDXL, and cross-compatibility degrades accordingly.

```mermaid
flowchart TD
    Base["SDXL 1.0 base<br/>(Stability AI, 2023)"]
    Base --> Photo["Photographic / general<br/>Juggernaut XL, RealVisXL,<br/>DreamShaper XL"]
    Base --> Pony["Pony Diffusion V6 XL<br/>(score_* tags)"]
    Base --> Ill["Illustrious XL<br/>(danbooru tags)"]
    Ill --> Noob["NoobAI XL<br/>(ε and v-pred)"]
    Ill --> Merges["Community merges<br/>(e.g. WAI-Illustrious)"]
    Base --> Fast["Distilled<br/>Turbo, Lightning, Hyper, DMD2"]
    Pony -.->|"V7 moved to AuraFlow<br/>(not SDXL)"| PV7["Pony V7"]
```

### Photographic and General

| Fine-tune | Focus |
|-----------|-------|
| Juggernaut XL | Versatile photorealism; one of the most used SDXL checkpoints |
| RealVisXL | Photorealistic people and scenes |
| DreamShaper XL | Semi-realistic and stylized all-rounder |

### Anime and Illustration

| Fine-tune | Prompt convention | Notes |
|-----------|-------------------|-------|
| Pony Diffusion V6 XL | `score_9, score_8_up, score_7_up, ...` prefix plus `source_*` tags | Huge LoRA library; separate LoRA ecosystem that only partly transfers to other SDXL models |
| Illustrious XL (v0.1 to v2.0) | Danbooru tags plus quality tags | Strong character and artist recall. v1.0 and later add higher native resolutions. |
| NoobAI XL (ε and V-Pred 1.0) | Danbooru and e621 tags | Continued pretraining of Illustrious by Laxhar Lab (from November 2024); strong tag comprehension |

Pony's quirk is **score-based prompting**: it learned a quality ladder (`score_9` down to `score_4`) that you prepend to steer toward higher-rated output. Illustrious and NoobAI use plain danbooru tags with conventional quality tags instead. See the [Pony & Fine-Tunes guide](pony-and-finetunes.html) for tag conventions and settings.

## Migrating from SD 1.5

| Concern | SD 1.5 habit | SDXL adjustment |
|---------|--------------|-----------------|
| Prompt style | Comma-separated tags | Natural language on base and photographic models; tags on anime fine-tunes |
| Quality boosters | `masterpiece, best quality` carry weight | Mostly inert on base SDXL; they matter again on Illustrious and NoobAI |
| Resolution | 512×512 | 1024×1024-class buckets |
| CFG | 7-9 | 5-7 |
| Negative prompt | Long "bad anatomy" lists and negative embeddings | Short, targeted negatives |
| Framing | Prompt tricks to avoid cropped heads | Crop conditioning at `(0, 0)` |
| VAE | Swap in `vae-ft-mse-840000` | Built-in VAE, or the fp16-fix VAE |
| Add-ons | SD 1.5 LoRAs, embeddings, ControlNets | **Must be SDXL versions.** SD 1.5 add-ons do not load. |

The compatibility rule is strict. SD 1.5 LoRAs, textual-inversion embeddings, and ControlNets target a different U-Net shape and text-encoder width, so they fail to load or have no effect on SDXL. SDXL embeddings contain two tensors, `clip_l` and `clip_g`, one for each encoder.

## Worked Example

A base-only setup for an 8 GB card:

```text
Checkpoint:  Juggernaut XL (any photographic SDXL fine-tune)
Resolution:  1216×832 (native landscape bucket)
Positive:    a golden retriever puppy sitting in tall summer grass at sunset,
             warm rim light, professional wildlife photography,
             shallow depth of field, sharp focus
Negative:    blurry, lowres, watermark, text
Steps:       30
CFG:         6.0
Sampler:     dpmpp_2m_sde
Scheduler:   karras
Size cond:   original_size = target_size = 1216×832
Crop cond:   (0, 0)
VAE:         fp16-fix (or decode in bf16/fp32)
```

To go larger, upscale the result 1.5-2× with an ESRGAN-family model, then run img2img at denoise 0.35 with the same prompt. A tile ControlNet keeps composition locked while detail is added.

## See also

- [Base Models Compared](base-models-comparison.html): SDXL against newer models
- [Community Fine-Tunes](pony-and-finetunes.html): Pony, Illustrious and NoobAI prompting
- [Diffusion Fundamentals](stable-diffusion-fundamentals.html): samplers, schedules and guidance
- [LoRA Training](lora-training.html): training SDXL LoRAs
- [ControlNet](controlnet.html): pose, depth and edge control
