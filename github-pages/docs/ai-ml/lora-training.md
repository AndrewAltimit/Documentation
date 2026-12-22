---
layout: docs
title: "LoRA Training"
description: "How LoRA adapters work and how to train one for an image or video model: dataset, captions, settings, evaluation and consent."
permalink: /docs/ai-ml/lora-training.html
---

A **LoRA** (Low-Rank Adaptation) is a small add-on file that teaches a frozen base model something new: a style, a character, an object, a person's likeness, or, for edit models, a transformation. This page explains what the file contains, when training one is worth it, how to build the dataset, which settings matter, and how to tell a good checkpoint from an overfitted one. It covers diffusion models; for LoRA and QLoRA on language models, see [Fine-Tuning & Transfer Learning](../technology/ai/fine-tuning.html#parameter-efficient-fine-tuning-peft).

## How LoRA Works

LoRA was introduced for large language models (Hu et al., 2021) and adopted for diffusion models in 2023. Instead of updating a large weight matrix $W \in \mathbb{R}^{d \times k}$, it freezes $W$ and learns a low-rank correction:

$$W' = W + \Delta W = W + \frac{\alpha}{r}\,BA, \qquad B \in \mathbb{R}^{d \times r},\; A \in \mathbb{R}^{r \times k},\; r \ll \min(d, k)$$

$A$ starts with small random values and $B$ starts at zero, so at step 0 $\Delta W = 0$ and the model behaves exactly like the base. Training updates only $A$ and $B$, which hold $r(d + k)$ numbers instead of $dk$.

<figure class="fig">
<svg viewBox="0 0 720 336" role="img" aria-label="A 3072 by 3072 weight matrix beside its rank 16 factors drawn to the same scale">
<rect class="box" x="30" y="48" width="250" height="250"/>
  <text x="155" y="173" text-anchor="middle">W, frozen</text>
  <text class="t2" x="155" y="192" text-anchor="middle">9,437,184 numbers</text>
  <text class="t2" x="155" y="36" text-anchor="middle">3072 columns</text>
  <text class="t2" x="155" y="320" text-anchor="middle">3072 rows</text>
  <text class="th" x="308" y="179" text-anchor="middle">+</text>
  <rect class="f1" x="345" y="48" width="1.30" height="250"/>
  <rect class="f2" x="375" y="48" width="250" height="1.30"/>
  <text class="ti" x="345" y="36" text-anchor="middle">B</text>
  <text class="ti" x="500" y="36" text-anchor="middle">A</text>
  <text x="375" y="120">Trained: B is 3072 × 16, A is 16 × 3072</text>
  <text class="t2" x="375" y="142">98,304 numbers, 1.04% of W</text>
  <text class="t2" x="375" y="178">B and A are drawn to the same scale</text>
  <text class="t2" x="375" y="196">as W: each is a sliver 16 cells wide.</text>
</svg>
<figcaption>A rank-16 LoRA on one 3072 × 3072 FLUX projection, to scale. The product $BA$ has the full 3072 × 3072 shape, but every row of it is a mix of the same 16 rows of $A$.</figcaption>
</figure>

The bet is that teaching one new concept needs a change of low rank: a few directions in which the layer's output should move, rather than an independent change to every weight. The lab shows when that bet pays. A matrix with shared structure is captured by a handful of directions; one without structure is not, at any useful saving.

{% include lab.html id="lora-rank" title="What a low-rank matrix can hold" caption="Raise the rank on the picture: broad bands arrive first, the round sun and sloping roof last. Then switch to the rank-4 signal. Its error drops steeply until rank 4 and crawls afterwards, because the extra rank is only fitting noise. The error is the best any rank-r product can reach; a trained LoRA finds its factors by gradient descent instead." %}

In real training, that crawl after the elbow is what excess rank does: with the concept already captured, the spare capacity memorizes backgrounds, watermarks and other accidents of your images.

Some consequences follow directly from the formula:

- **The adapter is always active once loaded.** It modifies weights, not the prompt. A trigger word concentrates the learned concept so that you can call it up on demand. Leaving the trigger word out weakens the effect but does not turn the LoRA off.
- **Strength is a multiplier.** A strength of 0.7 at inference scales $\Delta W$ by 0.7. Stacking LoRAs adds their deltas, which is why stacked LoRAs interfere.
- **File size grows linearly with rank** and with the number of layers adapted. Adapting every linear layer in the 57 transformer blocks of FLUX.1 (12 B parameters) stores 4.79 M numbers per unit of rank: at rank 16 that is 76.6 M, or about 153 MB in fp16.
- **A LoRA is tied to its base family.** The factors must match the shapes and the meaning of the layers they modify. An SDXL LoRA works on SDXL fine-tunes such as Pony or Illustrious, with varying fidelity. It does not work on FLUX, and a FLUX.1 LoRA does not work on FLUX.2.

### Rank and alpha

The update is scaled by $\alpha / r$, so rank and alpha interact:

| Setting | Scale | Effect |
|---------|-------|--------|
| alpha = rank (e.g. 16/16) | 1.0 | Neutral default |
| alpha = rank / 2 | 0.5 | Halves the effective step size; steadier, needs a higher learning rate |
| alpha = 1 (common in older kohya configs) | $1/r$ | Very small updates; needs a much higher learning rate |

Changing rank without changing alpha changes the effective learning rate. That is one reason "just raise the rank" often makes results worse. Pick an alpha convention, keep it fixed, and tune the learning rate. **rsLoRA** (rank-stabilized LoRA) scales by $\alpha / \sqrt{r}$ instead, which keeps the update magnitude stable as rank grows. Some trainers expose it as an option.

### Adapter variants

All of these are applied like a LoRA at inference. ComfyUI loads them directly; support in other tools varies by format and base model.

| Variant | What changes | When it helps |
|---------|--------------|---------------|
| LoRA | Low-rank $BA$ on attention and linear layers | Default for nearly everything |
| LoCon (LyCORIS) | Also adapts convolution layers (UNet models) | SD 1.5 and SDXL styles where brushwork and texture matter |
| LoHa / LoKr | Hadamard or Kronecker-product factorization | More capacity per parameter; LoKr is popular for FLUX, Qwen-Image, and Z-Image |
| DoRA | Splits each weight into magnitude and direction; trains the magnitude directly and the direction through a LoRA | Sometimes better fidelity at low rank; slower to train |

Start with plain LoRA. Try LoKr or DoRA only after a plain LoRA has shown where it falls short.

## When to Train a LoRA

| Goal | Train a LoRA? | Alternative |
|------|---------------|-------------|
| Consistent original character across many images | Yes | Instruction editors (Qwen-Image-Edit, FLUX.2, FLUX 3 Image Klein) with a reference image get close for a few shots |
| Specific style not covered by existing LoRAs | Yes | Style reference (IP-Adapter, FLUX Redux, multi-reference editors) |
| Likeness of a real person | Only [with their consent](#consent-and-likeness) | Reference-image editors, under the same condition |
| Product or object with exact details (logo, shape) | Yes | Reference editing plus inpainting for one-off images |
| Repeatable image *transformation* | Yes: an edit-model LoRA | Careful prompting of an instruction editor |
| Generic look (anime, photoreal) | Usually no | A suitable checkpoint or existing LoRA |
| One-off image | No | Prompting, img2img, or [inpainting](inpainting-editing.html) |

Multi-reference [instruction editors](inpainting-editing.html#instruction-based-editing) now handle many "same character, new scene" requests without any training. A LoRA still wins when you need hundreds of consistent images, fine detail a reference cannot convey, or a small, fast base model.

### Consent and likeness

A likeness LoRA is a reusable tool for producing images of someone who is not in the room. Treat that as a decision the person makes, not you.

- **Ask first, and be specific.** Get written permission from the person, covering training as well as the images: what they may depict, where they will be published, who will hold the file, and how consent is withdrawn. For a child, a parent or guardian has to agree, and the bar for doing it at all should be high.
- **Public photos are not permission.** Being famous, being on social media, or being a colleague does not amount to consent. A photographer's licence covers the photograph, not the subject.
- **Never train or use one for sexual or intimate images without the person's explicit consent, or at all when the person is a minor.** In the US, the TAKE IT DOWN Act makes publishing non-consensual intimate imagery a crime, including AI-made imagery, and since 19 May 2026 platforms must remove it within 48 hours of a valid request. In the EU, AI systems that produce it are a [prohibited practice](https://eur-lex.europa.eu/eli/reg/2026/1744/oj/eng) since 2 December 2026.
- **Withdrawal means deletion.** A LoRA cannot be made to forget one person selectively. Keep likeness LoRAs in separate files, restrict who can read them, and delete the file and the dataset when consent ends.
- **Hosts have their own rules.** Civitai has [refused models of real people](https://civitai.com/articles/15022/policy-update-removal-of-real-person-likeness-content) since May 2025.

Photographs of a person are personal data in many jurisdictions, so uploading them to a hosted trainer is a disclosure in itself. Living artists deserve a similar thought: a style LoRA trained on one person's portfolio and named after them trades on their name.

## Training Tools and Hardware

### Trainers

| Tool | Interface | Model coverage (December 2026, selected) | Notes |
|------|-----------|-----------------------|-------|
| [kohya-ss sd-scripts](https://github.com/kohya-ss/sd-scripts) | CLI | SD 1.5, SD 2.x, SDXL, SD3/3.5, FLUX.1, Lumina, HunyuanImage-2.1, Anima, MOSS-Image | The long-standing reference for SD-family training; v0.13.1 in November 2026. bmaltais maintains a separate GUI |
| [musubi-tuner](https://github.com/kohya-ss/musubi-tuner) | CLI | FLUX.1 Kontext, FLUX.2, Qwen-Image, Z-Image, HiDream-O1, Wan 2.1/2.2, HunyuanVideo and 1.5, FramePack, Kandinsky 5, MiniMax-H3 | kohya's trainer for transformer image and video models |
| [ai-toolkit](https://github.com/ostris/ai-toolkit) (Ostris) | YAML configs and web UI | FLUX.1, FLUX.2, FLUX 3 Image Klein, Qwen-Image and its editors, Z-Image, Krea 2, SDXL, SD 1.5, Wan, LTX-2, MiniMax-H3 | Usually quick to support new models; MIT license |
| [OneTrainer](https://github.com/Nerogar/OneTrainer) | Desktop GUI | SD 1.5 to 3.5, SDXL, FLUX.1, FLUX.2, Qwen-Image, Z-Image, Chroma, HunyuanVideo | Built-in captioning and masking tools |
| [SimpleTuner](https://github.com/bghira/SimpleTuner) | CLI | Broad DiT and UNet coverage | Research-oriented, many options |
| [diffusers training scripts](https://github.com/huggingface/diffusers/tree/main/examples) | Python | Reference scripts per model | Easiest to read and modify |
| Hosted trainers (Replicate, fal, Civitai, and others) | Web | Popular bases | No local GPU needed; you pay per run |

### VRAM

Memory depends on the base model's size, on whether the frozen base is quantized (fp8, NF4), on block-swapping or offloading to CPU RAM, on resolution, and on batch size. The figures below are typical single-GPU starting points for rank 16–32 at batch size 1, not hard limits.

| Base model | Parameters | Practical minimum | Comfortable |
|------------|-----------|-------------------|-------------|
| SD 1.5 | ~0.9 B UNet | 6–8 GB | 12 GB |
| SDXL / Pony / Illustrious | ~2.6 B UNet | 10–12 GB | 16–24 GB |
| FLUX.1 [dev] | 12 B | 12–16 GB with fp8 base and offload | 24 GB |
| Z-Image (Turbo) | ~6 B | 16 GB | 24 GB |
| Qwen-Image / Qwen-Image-Edit | 20 B | 24 GB with a quantized base and offload | 48 GB+ |
| FLUX.2 [dev] | 32 B | 24–32 GB with heavy quantization and offload | 80 GB class |
| Wan 2.1/2.2 (video, 14B) | 14 B | 24 GB with offload, short clips | 48 GB+ |

Budget 32–64 GB of system RAM when offloading, plus fast storage for cached latents.

## Building the Dataset

The dataset decides most of the result. A small, clean, varied, well-captioned set beats a large, repetitive one.

```mermaid
flowchart LR
    Col["Collect<br/>candidates"] --> Cull["Cull: blur, dupes,<br/>watermarks, off-model"]
    Cull --> Crop["Crop / resize;<br/>enable aspect buckets"]
    Crop --> Cap["Caption<br/>(VLM or tagger + review)"]
    Cap --> Val["Hold out prompts<br/>for evaluation"]
    Val --> Train["Train"]
```

### Size and variety

These are rules of thumb from community practice, not measured thresholds. The last column matters more than the counts.

| LoRA type | Minimum | Typical | What must vary |
|-----------|---------|---------|----------------|
| Style | 10–15 | 20–50 | Subjects and compositions, so the model learns the style instead of the content |
| Character | 15 | 20–60 | Poses, angles, expressions, outfits, backgrounds |
| Object / product | 10 | 15–40 | Angles, lighting, scale, context |
| Likeness | 15–20 | 20–50 | Lighting, expressions, distances, settings; no near-duplicates |
| Edit-model pair set | 20 pairs | 50–200 pairs | Input content, with the transformation kept consistent |

Image quality rules:

- Use at least the base model's native resolution: 512 px for SD 1.5, and 1024 px for SDXL, FLUX, Qwen-Image, and Z-Image.
- Enable aspect-ratio bucketing instead of square-cropping everything.
- Use images you have the right to use, and people who have [agreed to it](#consent-and-likeness).
- Remove blur, JPEG artifacts, watermarks, text overlays, and near-duplicates. Ten copies of one photo teach that photo.
- Keep the concept consistent: every image should show the same character or the same style.

### Captioning

Each image gets a same-named `.txt` caption file:

```text
dataset/
  001.jpg   001.txt
  002.png   002.txt
```

The rule that matters: **caption what should stay promptable. Leave uncaptioned what should be absorbed into the concept.** If every image of your character has a red scarf and you never caption it, the scarf becomes part of the character. If you caption "red scarf", the scarf becomes optional and promptable. For a style LoRA, describe the content ("a lighthouse on a cliff at dusk") and leave the style itself undescribed, so it binds to the trigger.

Match the caption style to the text encoder the base model uses:

| Base family | Text encoder | Caption style | Example |
|-------------|--------------|---------------|---------|
| SD 1.5 | CLIP-L | Tags | `ohwx_style, landscape, mountains, sunset, vivid colors` |
| SDXL general | CLIP-L + OpenCLIP-G | Short sentence plus tags | `ohwx_style painting of mountains at sunset, vivid colors` |
| Pony / Illustrious (SDXL anime) | CLIP | Booru tags, in the model's tag conventions | `ohwx_char, 1girl, red hair, smile, outdoors` |
| FLUX, SD3.5, Qwen-Image, Z-Image | T5 or an LLM encoder | Natural-language sentences | `A mountain valley at sunset in the ohwx style, with orange and violet light` |

Automatic captioners: vision-language models such as JoyCaption, Florence-2, and Qwen2.5-VL / Qwen3-VL for natural language, and WD-series taggers for booru tags. Always review and edit their output. Captioners hallucinate details and often describe the very style you want absorbed.

**Trigger words** should be rare tokens that don't collide with real vocabulary (`ohwx_style`, not `style` or `vintage`). With LLM-based text encoders, a distinctive name ("Mira Voss") often works as well as a nonsense token.

### Edit-model LoRAs

Instruction editors (FLUX.1 Kontext, Qwen-Image-Edit, FLUX.2 and others) can be fine-tuned on **paired** data: a control image, a target image, and an instruction caption such as "convert to a clean line drawing". The LoRA learns a transformation instead of a subject. musubi-tuner and ai-toolkit both support paired datasets for these models. Keep the transformation identical across pairs and vary the content, the same principle as ordinary LoRA datasets.

### Regularization images

For likeness and character LoRAs, **regularization (prior-preservation) images** are generic images of the same class ("a photo of a woman"), usually generated by the base model itself and trained at lower weight. They discourage the LoRA from pulling the whole class toward your subject, which otherwise makes every generated person look like the subject. They add training time and are optional. Skip them for style LoRAs, where shifting the whole output is the point.

## Training Settings

### Starting points

These are conservative first-run values to adjust from samples, not optimal settings.

| Base | Rank / alpha | LR (AdamW) | Resolution | Typical steps | Notes |
|------|--------------|------------|------------|---------------|-------|
| SD 1.5 | 32 / 16 | 1e-4 (UNet), 5e-5 (text encoder) | 512 | 1500–3000 | Training the text encoder helps tag-captioned sets |
| SDXL | 16–32 / 16 | 1e-4 | 1024, bucketed | 1500–3000 | Usually UNet only; min-SNR-gamma 5 is a common stabilizer |
| FLUX.1 [dev] | 16 / 16 | 1e-4 | 512–1024 mixed | 1000–3000 | Transformer only, not the text encoders; sample at CFG 1 with distilled guidance around 3.5 |
| Qwen-Image / Z-Image | 16–32 / 16–32 | 1e-4 | 1024, bucketed | 1500–3000 | Often trained with a quantized base; LoKr is a common alternative |
| Wan 2.x video | 16–32 | 1e-4 | Low-res clips (e.g. 480p, 33–81 frames) plus stills | 1500–3000 | Images alone can teach appearance; clips teach motion |

Settings that rarely need changing on a first run:

- **Optimizer:** AdamW8bit, which cuts optimizer memory with negligible quality cost. Prodigy (learning rate 1.0) adapts the rate automatically and forgives a bad LR guess, at some cost in control. Adafactor is a low-memory fallback.
- **Scheduler and warmup:** constant or cosine, with 0–10% warmup. With so few steps, the scheduler matters less than the peak learning rate.
- **Precision:** bf16 on Ampere or newer GPUs, fp16 otherwise. fp8 or NF4 for the frozen base on large DiT models.
- **Batch size:** 1–4. If you raise the batch size, raise the learning rate modestly, or keep it fixed and accept that each epoch has fewer steps.
- **Cache latents and text embeddings** to disk. Encoding is then paid once and the VAE and text encoders can leave VRAM.
- **Gradient checkpointing:** on whenever memory is tight. It costs roughly 20–30% speed.

### Steps, repeats, and epochs

$$\text{total steps} = \frac{\text{images} \times \text{repeats} \times \text{epochs}}{\text{batch size}}$$

Repeats and epochs trade off against each other. Epochs are the convenient unit for checkpointing, so you can save every epoch and choose among them. For example, 30 images with 10 repeats over 8 epochs at batch size 2 is $30 \times 10 \times 8 / 2 = 1200$ steps, and each image is seen 80 times. A useful rough target is 80–150 views of each image for small sets, with fewer as the set grows. Most LoRAs peak somewhere between 1,000 and 4,000 steps. Past that, extra steps usually overfit rather than add fidelity.

### Rank

| Rank | Use |
|------|-----|
| 4–8 | Simple styles, small adjustments, very large base models |
| 16 | Default for FLUX, Qwen-Image, and Z-Image; most styles and characters |
| 32 | SD 1.5 and SDXL characters; complex styles |
| 64–128 | Many concepts in one LoRA, or detailed multi-outfit characters; higher overfitting risk |

Large transformer models usually need less rank than SD 1.5 for the same concept. Their matrices are wider and more numerous, so each unit of rank already buys more parameters. If two ranks give similar samples, keep the smaller.

## Monitoring and Evaluation

Each training step takes one image latent and its caption, adds noise at a random timestep, asks the base model plus LoRA to predict that noise (or, for flow models, the velocity), and updates $A$ and $B$ from the squared error.

### Loss is a weak signal

The loss depends mostly on which random timestep was drawn. When an image carries little noise, that noise is hard to tell from texture and even a perfect model scores badly; when the input is nearly all noise, predicting it is easy. This spread is far larger than anything your training run will change, so raw loss looks like static and even a smoothed curve falls only slightly.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 310" role="img" aria-label="Left, the lowest achievable loss against timestep; right, a simulated training run where that spread hides the improvement">
<path class="grid" d="M60 260.0H320"/>
  <text class="t2" x="53" y="264" text-anchor="end">0</text>
  <path class="grid" d="M60 150.0H320"/>
  <text class="t2" x="53" y="154" text-anchor="end">0.5</text>
  <path class="grid" d="M60 40.0H320"/>
  <text class="t2" x="53" y="44" text-anchor="end">1</text>
  <text class="t2" x="60" y="278" text-anchor="middle">0</text>
  <text class="t2" x="190" y="278" text-anchor="middle">500</text>
  <text class="t2" x="320" y="278" text-anchor="middle">1000</text>
  <path class="axis" d="M60 40V260H320"/>
  <text class="t2" x="190" y="298" text-anchor="middle">timestep (1000 = pure noise)</text>
  <text class="t2" x="28" y="28">best possible loss</text>
  <path class="s1" d="M60.0 40.8L63.1 50.3L66.2 59.3L69.4 67.9L72.5 76.2L75.6 84.1L78.7 91.6L81.8 98.8L85.0 105.7L88.1 112.3L91.2 118.6L94.3 124.7L97.4 130.5L100.6 136.0L103.7 141.4L106.8 146.5L109.9 151.4L113.0 156.1L116.2 160.6L119.3 164.9L122.4 169.1L125.5 173.1L128.6 176.9L131.8 180.6L134.9 184.1L138.0 187.6L141.1 190.8L144.2 194.0L147.4 197.0L150.5 199.9L153.6 202.7L156.7 205.4L159.8 208.0L163.0 210.5L166.1 212.9L169.2 215.3L172.3 217.5L175.4 219.6L178.6 221.7L181.7 223.7L184.8 225.6L187.9 227.4L191.0 229.1L194.2 230.8L197.3 232.4L200.4 234.0L203.5 235.5L206.6 236.9L209.8 238.3L212.9 239.6L216.0 240.8L219.1 242.0L222.2 243.2L225.4 244.3L228.5 245.3L231.6 246.3L234.7 247.2L237.8 248.1L241.0 249.0L244.1 249.8L247.2 250.5L250.3 251.2L253.4 251.9L256.6 252.5L259.7 253.1L262.8 253.7L265.9 254.2L269.0 254.7L272.2 255.2L275.3 255.6L278.4 256.0L281.5 256.4L284.6 256.7L287.8 257.0L290.9 257.3L294.0 257.6L297.1 257.8L300.2 258.1L303.4 258.3L306.5 258.5L309.6 258.6L312.7 258.8L315.8 258.9L319.0 259.1"/>
  <path class="grid" d="M420 260.0H700"/>
  <text class="t2" x="413" y="264" text-anchor="end">0</text>
  <path class="grid" d="M420 150.0H700"/>
  <text class="t2" x="413" y="154" text-anchor="end">0.5</text>
  <path class="grid" d="M420 40.0H700"/>
  <text class="t2" x="413" y="44" text-anchor="end">1</text>
  <text class="t2" x="420" y="278" text-anchor="middle">0</text>
  <text class="t2" x="513.3" y="278" text-anchor="middle">500</text>
  <text class="t2" x="606.7" y="278" text-anchor="middle">1000</text>
  <text class="t2" x="700" y="278" text-anchor="middle">1500</text>
  <path class="axis" d="M420 40V260H700"/>
  <text class="t2" x="560" y="298" text-anchor="middle">training step</text>
  <text class="t2" x="388" y="28">recorded loss</text>
  <g class="f1" opacity=".45">
    <circle cx="420" cy="255" r="1.6"/><circle cx="421" cy="119" r="1.6"/><circle cx="421" cy="57" r="1.6"/><circle cx="422" cy="241" r="1.6"/><circle cx="423" cy="247" r="1.6"/><circle cx="424" cy="224" r="1.6"/><circle cx="424" cy="213" r="1.6"/><circle cx="425" cy="119" r="1.6"/><circle cx="426" cy="255" r="1.6"/><circle cx="427" cy="245" r="1.6"/><circle cx="427" cy="258" r="1.6"/><circle cx="428" cy="258" r="1.6"/><circle cx="429" cy="91" r="1.6"/><circle cx="430" cy="153" r="1.6"/><circle cx="430" cy="215" r="1.6"/><circle cx="431" cy="226" r="1.6"/><circle cx="432" cy="239" r="1.6"/><circle cx="433" cy="258" r="1.6"/><circle cx="433" cy="159" r="1.6"/><circle cx="434" cy="184" r="1.6"/><circle cx="435" cy="192" r="1.6"/><circle cx="436" cy="42" r="1.6"/><circle cx="436" cy="258" r="1.6"/><circle cx="437" cy="185" r="1.6"/><circle cx="438" cy="238" r="1.6"/><circle cx="439" cy="258" r="1.6"/><circle cx="439" cy="162" r="1.6"/><circle cx="440" cy="245" r="1.6"/><circle cx="441" cy="229" r="1.6"/><circle cx="442" cy="81" r="1.6"/><circle cx="442" cy="254" r="1.6"/><circle cx="443" cy="153" r="1.6"/><circle cx="444" cy="258" r="1.6"/><circle cx="445" cy="173" r="1.6"/><circle cx="445" cy="257" r="1.6"/><circle cx="446" cy="259" r="1.6"/><circle cx="447" cy="243" r="1.6"/><circle cx="448" cy="259" r="1.6"/><circle cx="448" cy="75" r="1.6"/><circle cx="449" cy="249" r="1.6"/><circle cx="450" cy="218" r="1.6"/><circle cx="451" cy="202" r="1.6"/><circle cx="451" cy="232" r="1.6"/><circle cx="452" cy="40" r="1.6"/><circle cx="453" cy="259" r="1.6"/><circle cx="454" cy="189" r="1.6"/><circle cx="454" cy="122" r="1.6"/><circle cx="455" cy="252" r="1.6"/><circle cx="456" cy="176" r="1.6"/><circle cx="457" cy="75" r="1.6"/><circle cx="457" cy="258" r="1.6"/><circle cx="458" cy="250" r="1.6"/><circle cx="459" cy="243" r="1.6"/><circle cx="460" cy="118" r="1.6"/><circle cx="460" cy="247" r="1.6"/><circle cx="461" cy="191" r="1.6"/><circle cx="462" cy="48" r="1.6"/><circle cx="463" cy="229" r="1.6"/><circle cx="463" cy="187" r="1.6"/><circle cx="464" cy="256" r="1.6"/><circle cx="465" cy="49" r="1.6"/><circle cx="466" cy="255" r="1.6"/><circle cx="466" cy="259" r="1.6"/><circle cx="467" cy="235" r="1.6"/><circle cx="468" cy="207" r="1.6"/><circle cx="469" cy="221" r="1.6"/><circle cx="469" cy="70" r="1.6"/><circle cx="470" cy="239" r="1.6"/><circle cx="471" cy="178" r="1.6"/><circle cx="472" cy="73" r="1.6"/><circle cx="472" cy="236" r="1.6"/><circle cx="473" cy="121" r="1.6"/><circle cx="474" cy="256" r="1.6"/><circle cx="475" cy="256" r="1.6"/><circle cx="475" cy="194" r="1.6"/><circle cx="476" cy="244" r="1.6"/><circle cx="477" cy="258" r="1.6"/><circle cx="477" cy="254" r="1.6"/><circle cx="478" cy="258" r="1.6"/><circle cx="479" cy="242" r="1.6"/><circle cx="480" cy="165" r="1.6"/><circle cx="480" cy="81" r="1.6"/><circle cx="481" cy="256" r="1.6"/><circle cx="482" cy="194" r="1.6"/><circle cx="483" cy="118" r="1.6"/><circle cx="483" cy="242" r="1.6"/><circle cx="484" cy="252" r="1.6"/><circle cx="485" cy="259" r="1.6"/><circle cx="486" cy="256" r="1.6"/><circle cx="486" cy="204" r="1.6"/><circle cx="487" cy="164" r="1.6"/><circle cx="488" cy="170" r="1.6"/><circle cx="489" cy="194" r="1.6"/><circle cx="489" cy="227" r="1.6"/><circle cx="490" cy="176" r="1.6"/><circle cx="491" cy="140" r="1.6"/><circle cx="492" cy="254" r="1.6"/><circle cx="492" cy="215" r="1.6"/><circle cx="493" cy="225" r="1.6"/><circle cx="494" cy="224" r="1.6"/><circle cx="495" cy="192" r="1.6"/><circle cx="495" cy="88" r="1.6"/><circle cx="496" cy="221" r="1.6"/><circle cx="497" cy="218" r="1.6"/><circle cx="498" cy="114" r="1.6"/><circle cx="498" cy="248" r="1.6"/><circle cx="499" cy="258" r="1.6"/><circle cx="500" cy="217" r="1.6"/><circle cx="501" cy="45" r="1.6"/><circle cx="501" cy="257" r="1.6"/><circle cx="502" cy="251" r="1.6"/><circle cx="503" cy="219" r="1.6"/><circle cx="504" cy="101" r="1.6"/><circle cx="504" cy="247" r="1.6"/><circle cx="505" cy="237" r="1.6"/><circle cx="506" cy="240" r="1.6"/><circle cx="507" cy="224" r="1.6"/><circle cx="507" cy="181" r="1.6"/><circle cx="508" cy="242" r="1.6"/><circle cx="509" cy="65" r="1.6"/><circle cx="510" cy="145" r="1.6"/><circle cx="510" cy="245" r="1.6"/><circle cx="511" cy="221" r="1.6"/><circle cx="512" cy="137" r="1.6"/><circle cx="513" cy="259" r="1.6"/><circle cx="513" cy="252" r="1.6"/><circle cx="514" cy="212" r="1.6"/><circle cx="515" cy="227" r="1.6"/><circle cx="516" cy="258" r="1.6"/><circle cx="516" cy="129" r="1.6"/><circle cx="517" cy="153" r="1.6"/><circle cx="518" cy="40" r="1.6"/><circle cx="519" cy="246" r="1.6"/><circle cx="519" cy="233" r="1.6"/><circle cx="520" cy="257" r="1.6"/><circle cx="521" cy="241" r="1.6"/><circle cx="522" cy="164" r="1.6"/><circle cx="522" cy="218" r="1.6"/><circle cx="523" cy="54" r="1.6"/><circle cx="524" cy="171" r="1.6"/><circle cx="525" cy="241" r="1.6"/><circle cx="525" cy="142" r="1.6"/><circle cx="526" cy="258" r="1.6"/><circle cx="527" cy="40" r="1.6"/><circle cx="528" cy="249" r="1.6"/><circle cx="528" cy="102" r="1.6"/><circle cx="529" cy="248" r="1.6"/><circle cx="530" cy="182" r="1.6"/><circle cx="531" cy="258" r="1.6"/><circle cx="531" cy="205" r="1.6"/><circle cx="532" cy="145" r="1.6"/><circle cx="533" cy="256" r="1.6"/><circle cx="533" cy="250" r="1.6"/><circle cx="534" cy="136" r="1.6"/><circle cx="535" cy="254" r="1.6"/><circle cx="536" cy="126" r="1.6"/><circle cx="536" cy="245" r="1.6"/><circle cx="537" cy="143" r="1.6"/><circle cx="538" cy="233" r="1.6"/><circle cx="539" cy="233" r="1.6"/><circle cx="539" cy="59" r="1.6"/><circle cx="540" cy="201" r="1.6"/><circle cx="541" cy="187" r="1.6"/><circle cx="542" cy="213" r="1.6"/><circle cx="542" cy="74" r="1.6"/><circle cx="543" cy="248" r="1.6"/><circle cx="544" cy="190" r="1.6"/><circle cx="545" cy="166" r="1.6"/><circle cx="545" cy="200" r="1.6"/><circle cx="546" cy="174" r="1.6"/><circle cx="547" cy="214" r="1.6"/><circle cx="548" cy="259" r="1.6"/><circle cx="548" cy="161" r="1.6"/><circle cx="549" cy="55" r="1.6"/><circle cx="550" cy="184" r="1.6"/><circle cx="551" cy="139" r="1.6"/><circle cx="551" cy="256" r="1.6"/><circle cx="552" cy="224" r="1.6"/><circle cx="553" cy="95" r="1.6"/><circle cx="554" cy="240" r="1.6"/><circle cx="554" cy="256" r="1.6"/><circle cx="555" cy="255" r="1.6"/><circle cx="556" cy="259" r="1.6"/><circle cx="557" cy="250" r="1.6"/><circle cx="557" cy="257" r="1.6"/><circle cx="558" cy="139" r="1.6"/><circle cx="559" cy="249" r="1.6"/><circle cx="560" cy="254" r="1.6"/><circle cx="560" cy="252" r="1.6"/><circle cx="561" cy="252" r="1.6"/><circle cx="562" cy="138" r="1.6"/><circle cx="563" cy="258" r="1.6"/><circle cx="563" cy="244" r="1.6"/><circle cx="564" cy="98" r="1.6"/><circle cx="565" cy="118" r="1.6"/><circle cx="566" cy="40" r="1.6"/><circle cx="566" cy="254" r="1.6"/><circle cx="567" cy="213" r="1.6"/><circle cx="568" cy="259" r="1.6"/><circle cx="569" cy="157" r="1.6"/><circle cx="569" cy="238" r="1.6"/><circle cx="570" cy="227" r="1.6"/><circle cx="571" cy="161" r="1.6"/><circle cx="572" cy="202" r="1.6"/><circle cx="572" cy="202" r="1.6"/><circle cx="573" cy="51" r="1.6"/><circle cx="574" cy="258" r="1.6"/><circle cx="575" cy="157" r="1.6"/><circle cx="575" cy="221" r="1.6"/><circle cx="576" cy="213" r="1.6"/><circle cx="577" cy="205" r="1.6"/><circle cx="578" cy="255" r="1.6"/><circle cx="578" cy="235" r="1.6"/><circle cx="579" cy="68" r="1.6"/><circle cx="580" cy="249" r="1.6"/><circle cx="581" cy="221" r="1.6"/><circle cx="581" cy="70" r="1.6"/><circle cx="582" cy="252" r="1.6"/><circle cx="583" cy="108" r="1.6"/><circle cx="584" cy="255" r="1.6"/><circle cx="584" cy="131" r="1.6"/><circle cx="585" cy="246" r="1.6"/><circle cx="586" cy="255" r="1.6"/><circle cx="587" cy="257" r="1.6"/><circle cx="587" cy="248" r="1.6"/><circle cx="588" cy="40" r="1.6"/><circle cx="589" cy="40" r="1.6"/><circle cx="589" cy="227" r="1.6"/><circle cx="590" cy="258" r="1.6"/><circle cx="591" cy="236" r="1.6"/><circle cx="592" cy="254" r="1.6"/><circle cx="592" cy="259" r="1.6"/><circle cx="593" cy="40" r="1.6"/><circle cx="594" cy="207" r="1.6"/><circle cx="595" cy="255" r="1.6"/><circle cx="595" cy="224" r="1.6"/><circle cx="596" cy="224" r="1.6"/><circle cx="597" cy="155" r="1.6"/><circle cx="598" cy="246" r="1.6"/><circle cx="598" cy="117" r="1.6"/><circle cx="599" cy="220" r="1.6"/><circle cx="600" cy="112" r="1.6"/><circle cx="601" cy="249" r="1.6"/><circle cx="601" cy="253" r="1.6"/><circle cx="602" cy="257" r="1.6"/><circle cx="603" cy="186" r="1.6"/><circle cx="604" cy="236" r="1.6"/><circle cx="604" cy="257" r="1.6"/><circle cx="605" cy="256" r="1.6"/><circle cx="606" cy="182" r="1.6"/><circle cx="607" cy="75" r="1.6"/><circle cx="607" cy="220" r="1.6"/><circle cx="608" cy="232" r="1.6"/><circle cx="609" cy="226" r="1.6"/><circle cx="610" cy="242" r="1.6"/><circle cx="610" cy="211" r="1.6"/><circle cx="611" cy="158" r="1.6"/><circle cx="612" cy="250" r="1.6"/><circle cx="613" cy="180" r="1.6"/><circle cx="613" cy="79" r="1.6"/><circle cx="614" cy="217" r="1.6"/><circle cx="615" cy="251" r="1.6"/><circle cx="616" cy="257" r="1.6"/><circle cx="616" cy="220" r="1.6"/><circle cx="617" cy="227" r="1.6"/><circle cx="618" cy="218" r="1.6"/><circle cx="619" cy="44" r="1.6"/><circle cx="619" cy="258" r="1.6"/><circle cx="620" cy="250" r="1.6"/><circle cx="621" cy="249" r="1.6"/><circle cx="622" cy="244" r="1.6"/><circle cx="622" cy="105" r="1.6"/><circle cx="623" cy="253" r="1.6"/><circle cx="624" cy="243" r="1.6"/><circle cx="625" cy="229" r="1.6"/><circle cx="625" cy="243" r="1.6"/><circle cx="626" cy="231" r="1.6"/><circle cx="627" cy="255" r="1.6"/><circle cx="628" cy="256" r="1.6"/><circle cx="628" cy="131" r="1.6"/><circle cx="629" cy="257" r="1.6"/><circle cx="630" cy="246" r="1.6"/><circle cx="631" cy="258" r="1.6"/><circle cx="631" cy="255" r="1.6"/><circle cx="632" cy="87" r="1.6"/><circle cx="633" cy="127" r="1.6"/><circle cx="634" cy="169" r="1.6"/><circle cx="634" cy="120" r="1.6"/><circle cx="635" cy="87" r="1.6"/><circle cx="636" cy="151" r="1.6"/><circle cx="637" cy="193" r="1.6"/><circle cx="637" cy="98" r="1.6"/><circle cx="638" cy="140" r="1.6"/><circle cx="639" cy="117" r="1.6"/><circle cx="640" cy="214" r="1.6"/><circle cx="640" cy="180" r="1.6"/><circle cx="641" cy="231" r="1.6"/><circle cx="642" cy="131" r="1.6"/><circle cx="643" cy="127" r="1.6"/><circle cx="643" cy="258" r="1.6"/><circle cx="644" cy="166" r="1.6"/><circle cx="645" cy="208" r="1.6"/><circle cx="645" cy="258" r="1.6"/><circle cx="646" cy="226" r="1.6"/><circle cx="647" cy="51" r="1.6"/><circle cx="648" cy="200" r="1.6"/><circle cx="648" cy="166" r="1.6"/><circle cx="649" cy="219" r="1.6"/><circle cx="650" cy="244" r="1.6"/><circle cx="651" cy="60" r="1.6"/><circle cx="651" cy="220" r="1.6"/><circle cx="652" cy="219" r="1.6"/><circle cx="653" cy="79" r="1.6"/><circle cx="654" cy="154" r="1.6"/><circle cx="654" cy="259" r="1.6"/><circle cx="655" cy="251" r="1.6"/><circle cx="656" cy="246" r="1.6"/><circle cx="657" cy="82" r="1.6"/><circle cx="657" cy="219" r="1.6"/><circle cx="658" cy="208" r="1.6"/><circle cx="659" cy="188" r="1.6"/><circle cx="660" cy="202" r="1.6"/><circle cx="660" cy="222" r="1.6"/><circle cx="661" cy="225" r="1.6"/><circle cx="662" cy="173" r="1.6"/><circle cx="663" cy="103" r="1.6"/><circle cx="663" cy="161" r="1.6"/><circle cx="664" cy="253" r="1.6"/><circle cx="665" cy="142" r="1.6"/><circle cx="666" cy="132" r="1.6"/><circle cx="666" cy="258" r="1.6"/><circle cx="667" cy="227" r="1.6"/><circle cx="668" cy="258" r="1.6"/><circle cx="669" cy="236" r="1.6"/><circle cx="669" cy="212" r="1.6"/><circle cx="670" cy="242" r="1.6"/><circle cx="671" cy="259" r="1.6"/><circle cx="672" cy="243" r="1.6"/><circle cx="672" cy="258" r="1.6"/><circle cx="673" cy="256" r="1.6"/><circle cx="674" cy="245" r="1.6"/><circle cx="675" cy="248" r="1.6"/><circle cx="675" cy="197" r="1.6"/><circle cx="676" cy="133" r="1.6"/><circle cx="677" cy="190" r="1.6"/><circle cx="678" cy="239" r="1.6"/><circle cx="678" cy="250" r="1.6"/><circle cx="679" cy="251" r="1.6"/><circle cx="680" cy="170" r="1.6"/><circle cx="681" cy="124" r="1.6"/><circle cx="681" cy="247" r="1.6"/><circle cx="682" cy="254" r="1.6"/><circle cx="683" cy="255" r="1.6"/><circle cx="684" cy="247" r="1.6"/><circle cx="684" cy="244" r="1.6"/><circle cx="685" cy="241" r="1.6"/><circle cx="686" cy="183" r="1.6"/><circle cx="687" cy="249" r="1.6"/><circle cx="687" cy="109" r="1.6"/><circle cx="688" cy="250" r="1.6"/><circle cx="689" cy="222" r="1.6"/><circle cx="690" cy="242" r="1.6"/><circle cx="690" cy="240" r="1.6"/><circle cx="691" cy="217" r="1.6"/><circle cx="692" cy="250" r="1.6"/><circle cx="693" cy="211" r="1.6"/><circle cx="693" cy="193" r="1.6"/><circle cx="694" cy="247" r="1.6"/><circle cx="695" cy="252" r="1.6"/><circle cx="696" cy="145" r="1.6"/><circle cx="696" cy="257" r="1.6"/><circle cx="697" cy="178" r="1.6"/><circle cx="698" cy="217" r="1.6"/><circle cx="699" cy="259" r="1.6"/><circle cx="699" cy="164" r="1.6"/>
  </g>
  <path class="s2" d="M420.0 193.8L422.8 190.3L425.6 192.7L428.4 194.7L431.2 194.2L434.0 196.4L436.8 198.8L439.6 199.9L442.4 200.8L445.2 200.2L448.0 204.5L450.8 200.4L453.6 201.0L456.4 200.9L459.2 201.1L462.0 197.6L464.8 196.1L467.6 199.2L470.4 199.9L473.2 199.0L476.0 197.3L478.8 198.2L481.6 198.0L484.4 195.7L487.2 196.6L490.0 194.2L492.8 198.7L495.6 198.8L498.4 197.8L501.2 195.0L504.0 196.4L506.8 197.2L509.6 195.8L512.4 199.1L515.2 202.4L518.0 198.0L520.8 202.1L523.6 202.1L526.4 200.8L529.2 201.5L532.0 201.3L534.8 202.5L537.6 200.9L540.4 200.0L543.2 198.2L546.0 196.2L548.8 198.3L551.6 197.2L554.4 198.0L557.2 202.1L560.0 203.6L562.8 198.8L565.6 199.6L568.4 201.4L571.2 200.2L574.0 200.3L576.8 202.8L579.6 197.7L582.4 197.9L585.2 199.5L588.0 198.9L590.8 195.8L593.6 192.6L596.4 191.2L599.2 191.7L602.0 193.3L604.8 195.8L607.6 194.7L610.4 195.3L613.2 199.1L616.0 199.5L618.8 197.5L621.6 196.1L624.4 197.6L627.2 201.3L630.0 204.2L632.8 200.6L635.6 198.9L638.4 194.6L641.2 191.3L644.0 190.3L646.8 196.5L649.6 195.8L652.4 193.3L655.2 191.1L658.0 190.8L660.8 190.4L663.6 189.5L666.4 189.9L669.2 190.3L672.0 192.6L674.8 193.9L677.6 196.1L680.4 198.1L683.2 199.2L686.0 199.9L688.8 199.9L691.6 199.9L694.4 201.5L697.2 204.2"/>
  <path class="s3" d="M420.0 197.7L422.8 197.8L425.6 198.0L428.4 198.1L431.2 198.3L434.0 198.4L436.8 198.5L439.6 198.6L442.4 198.8L445.2 198.9L448.0 199.0L450.8 199.1L453.6 199.2L456.4 199.3L459.2 199.4L462.0 199.5L464.8 199.6L467.6 199.7L470.4 199.8L473.2 199.9L476.0 199.9L478.8 200.0L481.6 200.1L484.4 200.2L487.2 200.3L490.0 200.3L492.8 200.4L495.6 200.5L498.4 200.5L501.2 200.6L504.0 200.7L506.8 200.7L509.6 200.8L512.4 200.8L515.2 200.9L518.0 200.9L520.8 201.0L523.6 201.0L526.4 201.1L529.2 201.1L532.0 201.2L534.8 201.2L537.6 201.3L540.4 201.3L543.2 201.4L546.0 201.4L548.8 201.4L551.6 201.5L554.4 201.5L557.2 201.5L560.0 201.6L562.8 201.6L565.6 201.6L568.4 201.7L571.2 201.7L574.0 201.7L576.8 201.8L579.6 201.8L582.4 201.8L585.2 201.8L588.0 201.9L590.8 201.9L593.6 201.9L596.4 201.9L599.2 202.0L602.0 202.0L604.8 202.0L607.6 202.0L610.4 202.0L613.2 202.1L616.0 202.1L618.8 202.1L621.6 202.1L624.4 202.1L627.2 202.2L630.0 202.2L632.8 202.2L635.6 202.2L638.4 202.2L641.2 202.2L644.0 202.2L646.8 202.3L649.6 202.3L652.4 202.3L655.2 202.3L658.0 202.3L660.8 202.3L663.6 202.3L666.4 202.3L669.2 202.4L672.0 202.4L674.8 202.4L677.6 202.4L680.4 202.4L683.2 202.4L686.0 202.4L688.8 202.4L691.6 202.4L694.4 202.4L697.2 202.4"/>
</svg>
<figcaption>A model of why the loss curve is unreadable. Left: lowest achievable noise-prediction loss at each SDXL timestep, for synthetic Gaussian images with a natural $1/f^2$ spectrum. Right: a simulated run whose error really does shrink. Dots are raw batches, the jagged line is their moving average, and the smooth line is the average over all timesteps, which a fixed validation set estimates.</figcaption>
</figure>

Use loss to catch outright failures, such as NaN values, sudden spikes, or a steady climb that means the learning rate is too high. Do not use it to decide when the LoRA is done. Some trainers offer a **validation loss** at fixed timesteps and seeds on held-out images, which is much more stable and worth enabling if available.

### Judge by samples

Render a fixed prompt set with a fixed seed at every checkpoint:

- **Training-like prompts.** Is the concept learned?
- **Novel prompts.** New scene, pose, outfit, or medium. Does it generalize, or does it drag in training backgrounds?
- **Prompts without the trigger.** How much does the LoRA leak into unrelated generations?
- **Strength sweep** at 0.6, 0.8, and 1.0. A good LoRA works at 0.7–1.0. Needing 1.2 or more suggests undertraining; breaking above 0.6 suggests overtraining.
- **Similarity check.** Put each sample beside its nearest training image. A copy means the LoRA has memorized, which for photos of people is a privacy problem as well as a quality one.

Pick the **earliest** checkpoint that passes the novel-prompt tests, not the last one saved. An x/y grid of checkpoints against strengths makes the choice quick.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| Outputs reproduce training images, same backgrounds and poses | Overfitting | Use an earlier checkpoint, lower LR or steps, add variety, caption backgrounds |
| No visible effect | Underfitting, or wrong base, or the loader skipped layers | Raise steps or LR; check base-family compatibility and loader warnings about unmatched keys |
| Everything looks like the subject | Class bleed | Add regularization images, lower the strength, use a rarer trigger |
| Concept only appears with one outfit or setting | That attribute was never captioned | Caption the attribute so it becomes promptable, or add variety |
| Style LoRA changes content too | Content was absorbed | Describe content in captions; diversify subjects |
| Oversaturated, fried, or noisy images | LR too high, alpha/rank scale too high, or too many steps | Lower LR, use an earlier checkpoint, check the alpha convention |
| NaN loss or black images | fp16 overflow, or LR far too high | Use bf16, lower LR, check the VAE precision setting |
| Out of memory | Resolution, batch size, or unquantized base too large | Gradient checkpointing, cache latents, fp8 or NF4 base, block swap, smaller buckets |

## Using a Trained LoRA

- **Start at strength 0.7–1.0** and adjust from there. In ComfyUI, *LoraLoader* has separate model and CLIP strengths. The CLIP strength matters only if the text encoder was trained.
- **Include the trigger** and the vocabulary your captions used.
- **When stacking LoRAs**, lower each strength so the combined effect stays sane. For example, use a character at 0.8 and a style at 0.5. Two LoRAs trained on overlapping layers for competing concepts will fight. Test the combination, or merge them deliberately.
- **Match the family.** SDXL LoRAs transfer imperfectly between SDXL fine-tunes (base SDXL, Pony, Illustrious, NoobAI). Train on the base you plan to generate with.
- **Check licenses.** A LoRA inherits the base model's license terms. For example, derivatives of FLUX.1 [dev] and FLUX.2 [dev] fall under Black Forest Labs' non-commercial license unless you hold a commercial one, and Qwen-Image-2.1 is research-only although the 2025 Qwen-Image models are Apache 2.0. Likeness LoRAs also need the [subject's consent](#consent-and-likeness).

## See also

- [Base Models Compared](base-models-comparison.html): choosing a base to train on
- [Inpainting & Editing](inpainting-editing.html): the instruction editors that edit-model LoRAs extend
- [Community Fine-Tunes](pony-and-finetunes.html): SDXL families and LoRA compatibility
- [Fine-Tuning & Transfer Learning](../technology/ai/fine-tuning.html): LoRA, QLoRA and PEFT for language models
