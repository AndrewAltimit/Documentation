---
layout: docs
title: "AI/ML: ControlNet"
description: "How ControlNet makes a diffusion model follow a pose, an outline or a depth map, which control to pick, and how to tune and debug it."
permalink: /docs/ai-ml/controlnet.html
---

A prompt can say *what* to draw but is a poor way to say *where*. **ControlNet** adds that second channel: you supply a picture of the structure you want (a pose skeleton, an outline, a depth map), and a pretrained model fills it with whatever the prompt describes. Zhang, Rao and Agrawala introduced it in *Adding Conditional Control to Text-to-Image Diffusion Models* (2023). This page explains why it does no harm to the base model, how to choose a control, and how to fix one that misbehaves.

## How ControlNet Works

There are two stages, and most confusion comes from mixing them up.

1. A **preprocessor** turns a reference image into a **control map**. This is ordinary computer vision, runs once and knows nothing about diffusion.
2. The **ControlNet** reads the map at every denoising step and nudges the base model's internal features toward it.

The map is the whole interface. Depth estimated from a photo, rendered from a 3D scene or painted by hand is all the same to a depth ControlNet. If a pose was detected wrongly, edit the skeleton; do not reach for another seed.

### Architecture: locked copy, trainable copy, zero convolutions

The base U-Net is **locked**. A second copy of its encoder and middle block is made **trainable** and receives the control map as an extra input. The copy's features are added into the locked decoder through **zero convolutions**, 1×1 convolutions whose weights and biases start at zero.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 354" role="img" aria-label="ControlNet for Stable Diffusion 1.5: a trainable copy of the encoder reads the control map and adds its outputs to the locked decoder through zero convolutions">
  <defs><marker id="cn-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="80" y="24" text-anchor="middle">Locked U-Net</text>
  <text class="t2" x="80" y="42" text-anchor="middle">encoder, 12 blocks</text>
  <text class="th" x="300" y="24" text-anchor="middle">Locked U-Net</text>
  <text class="t2" x="300" y="42" text-anchor="middle">decoder, 12 blocks</text>
  <text class="th" x="560" y="24" text-anchor="middle">Trainable copy</text>
  <text class="t2" x="560" y="42" text-anchor="middle">of encoder and middle</text>
  <rect class="box" x="21" y="58" width="118" height="40" rx="4"/>
  <text class="t2" x="80" y="83" text-anchor="middle">64², 3 blocks</text>
  <rect class="box" x="241" y="58" width="118" height="40" rx="4"/>
  <text class="t2" x="300" y="83" text-anchor="middle">64², 3 blocks</text>
  <rect class="w1" x="501" y="58" width="118" height="40" rx="4"/>
  <text class="t2" x="560" y="83" text-anchor="middle">64², 3 blocks</text>
  <path class="edge" d="M139.0 70H239.0" marker-end="url(#cn-a)"/>
  <path class="s1" d="M501.0 78H456"/>
  <rect class="w2" x="398" y="65" width="58" height="26" rx="4"/>
  <text class="t2" x="427" y="83" text-anchor="middle">zero</text>
  <path class="s1" d="M398 78H362.0" marker-end="url(#cn-a)"/>
  <path class="edge" d="M80 98V110" marker-end="url(#cn-a)"/>
  <path class="edge" d="M300 111V100" marker-end="url(#cn-a)"/>
  <path class="edge" d="M560 98V110" marker-end="url(#cn-a)"/>
  <rect class="box" x="30" y="111" width="100" height="40" rx="4"/>
  <text class="t2" x="80" y="136" text-anchor="middle">32², 3 blocks</text>
  <rect class="box" x="250" y="111" width="100" height="40" rx="4"/>
  <text class="t2" x="300" y="136" text-anchor="middle">32², 3 blocks</text>
  <rect class="w1" x="510" y="111" width="100" height="40" rx="4"/>
  <text class="t2" x="560" y="136" text-anchor="middle">32², 3 blocks</text>
  <path class="edge" d="M130.0 123H248.0" marker-end="url(#cn-a)"/>
  <path class="s1" d="M510.0 131H456"/>
  <rect class="w2" x="398" y="118" width="58" height="26" rx="4"/>
  <text class="t2" x="427" y="136" text-anchor="middle">zero</text>
  <path class="s1" d="M398 131H353.0" marker-end="url(#cn-a)"/>
  <path class="edge" d="M80 151V163" marker-end="url(#cn-a)"/>
  <path class="edge" d="M300 164V153" marker-end="url(#cn-a)"/>
  <path class="edge" d="M560 151V163" marker-end="url(#cn-a)"/>
  <rect class="box" x="39" y="164" width="82" height="40" rx="4"/>
  <text class="t2" x="80" y="189" text-anchor="middle">16² ×3</text>
  <rect class="box" x="259" y="164" width="82" height="40" rx="4"/>
  <text class="t2" x="300" y="189" text-anchor="middle">16² ×3</text>
  <rect class="w1" x="519" y="164" width="82" height="40" rx="4"/>
  <text class="t2" x="560" y="189" text-anchor="middle">16² ×3</text>
  <path class="edge" d="M121.0 176H257.0" marker-end="url(#cn-a)"/>
  <path class="s1" d="M519.0 184H456"/>
  <rect class="w2" x="398" y="171" width="58" height="26" rx="4"/>
  <text class="t2" x="427" y="189" text-anchor="middle">zero</text>
  <path class="s1" d="M398 184H344.0" marker-end="url(#cn-a)"/>
  <path class="edge" d="M80 204V216" marker-end="url(#cn-a)"/>
  <path class="edge" d="M300 217V206" marker-end="url(#cn-a)"/>
  <path class="edge" d="M560 204V216" marker-end="url(#cn-a)"/>
  <rect class="box" x="48" y="217" width="64" height="40" rx="4"/>
  <text class="t2" x="80" y="242" text-anchor="middle">8² ×3</text>
  <rect class="box" x="268" y="217" width="64" height="40" rx="4"/>
  <text class="t2" x="300" y="242" text-anchor="middle">8² ×3</text>
  <rect class="w1" x="528" y="217" width="64" height="40" rx="4"/>
  <text class="t2" x="560" y="242" text-anchor="middle">8² ×3</text>
  <path class="edge" d="M112.0 229H266.0" marker-end="url(#cn-a)"/>
  <path class="s1" d="M528.0 237H456"/>
  <rect class="w2" x="398" y="224" width="58" height="26" rx="4"/>
  <text class="t2" x="427" y="242" text-anchor="middle">zero</text>
  <path class="s1" d="M398 237H335.0" marker-end="url(#cn-a)"/>
  <text class="t2" x="190" y="62" text-anchor="middle">skips</text>
  <rect class="box" x="158" y="280" width="64" height="34" rx="4"/>
  <text class="t2" x="190" y="302" text-anchor="middle">middle</text>
  <path class="edge" d="M80 257V297H156" marker-end="url(#cn-a)"/>
  <path class="edge" d="M222 297H300V259" marker-end="url(#cn-a)"/>
  <rect class="w1" x="528" y="280" width="64" height="34" rx="4"/>
  <text class="t2" x="560" y="302" text-anchor="middle">middle</text>
  <path class="edge" d="M560 257V278" marker-end="url(#cn-a)"/>
  <path class="s1" d="M528 297H456"/>
  <rect class="w2" x="398" y="284" width="58" height="26" rx="4"/>
  <text class="t2" x="427" y="302" text-anchor="middle">zero</text>
  <path class="s1" d="M398 297H303" marker-end="url(#cn-a)"/>
  <rect class="hot" x="650" y="60" width="66" height="54" rx="4"/>
  <text class="th" x="683" y="82" text-anchor="middle">control</text>
  <text class="th" x="683" y="99" text-anchor="middle">map</text>
  <path class="edge" d="M683 114V146" marker-end="url(#cn-a)"/>
  <rect class="w2" x="654" y="148" width="58" height="26" rx="4"/>
  <text class="t2" x="683" y="166" text-anchor="middle">zero</text>
  <path class="s1" d="M683 174V200H638V78H621" marker-end="url(#cn-a)"/>
  <text class="t2" x="20" y="342">The same noisy latent, timestep and prompt go to both networks. The control map enters only on the right.</text>
</svg>
<figcaption>ControlNet on the SD 1.5 U-Net. The copy (blue) never writes into the locked encoder; its 13 outputs are added to the features entering the locked decoder, each through a zero convolution (orange). SDXL has three resolution levels instead of four.</figcaption>
</figure>

For one block $\mathcal{F}$ with input $x$, frozen weights $\Theta$, trained copy $\Theta_c$ and condition $c$:

$$
y = \mathcal{F}(x; \Theta) + \mathcal{Z}_2\big(\mathcal{F}(x + \mathcal{Z}_1(c);\, \Theta_c)\big)
$$

Before training both $\mathcal{Z}$ terms are zero, so $y = \mathcal{F}(x; \Theta)$: the combined model *is* the original model. Training starts from a working image generator, not from one disturbed by random features.

**Can a layer of zeros learn?** Take one weight, $y = wx + b$. Its gradients are $\partial y / \partial w = x$ and $\partial y / \partial b = 1$, neither of which depends on $w$. As long as the input $x$ is not zero, the first update moves $w$ off zero. Only the gradient passed further back, $\partial y / \partial x = w$, is zero at first, so the copy itself begins to learn one step later. (Two zero layers directly in series would never start.)

Three practical properties follow:

- **The base model is never damaged.** Disconnect the ControlNet and you have the original back, exactly.
- **Training needs little data.** The copy already knows how to read images. The paper trained useful controls on datasets of under 50,000 pairs.
- **It fits one architecture only.** The copy mirrors a specific network. An SD 1.5 ControlNet cannot drive SDXL, and neither can drive FLUX.

Transformer models have no encoder to copy, so a few blocks are duplicated and their outputs added to the matching blocks of the frozen model. InstantX's Qwen-Image model copies 5 blocks; Shakker Labs' FLUX.1 model uses 6 double-stream blocks and no single-stream ones.

## Control Types and Preprocessors

Choose by what you want to **preserve** from the reference, and remember that everything you preserve is something the prompt can no longer change.

| Preserve | Control | Preprocessor node (comfyui_controlnet_aux) | Strength to start with |
|----------|-------------|---------------------------------------|------------------|
| Posture, hands, gaze | OpenPose | `DWPreprocessor` | 0.8-1.0 |
| 3D layout, near and far | Depth | `DepthAnythingV2Preprocessor` | 0.5-0.8 |
| Exact outlines | Canny | `CannyEdgePreprocessor` | 0.6-0.9 |
| Loose outlines | SoftEdge / HED | `HEDPreprocessor`, `PiDiNetPreprocessor` | 0.5-0.8 |
| Clean strokes of a drawing | Lineart | `LineArtPreprocessor`, `AnimeLineArtPreprocessor` | 0.7-1.0 |
| Straight architectural lines | MLSD | `M-LSDPreprocessor` | 0.7-1.0 |
| A rough idea | Scribble | `ScribblePreprocessor` or your own drawing | 0.6-0.9 |
| Which object is where | Segmentation | `OneFormer-ADE20K-SemSegPreprocessor` | 0.5-0.8 |
| Surface relief | Normal map | `BAE-NormalMapPreprocessor` | 0.5-0.8 |
| Everything but fine detail | Tile / Blur | none, or a blurred copy | 0.4-1.0 |

If unsure, start with **depth**. It fixes the arrangement and leaves outlines and surfaces free. **Canny** is the most literal: it also reproduces the reference's wrinkles, textures and accidents.

### Pose

DWPose, the usual estimator, finds body, hand and face keypoints. A pose constrains posture only, so clothing, build and camera distance stay with the prompt. If a hand is missing from the skeleton, expect a poor hand in the image.

### Edges and lines

Canny finds places where brightness changes sharply, thins them to one pixel, and then applies **two** thresholds. Anything above the high one is an edge. Anything between them counts only if it touches an edge already accepted. This keeps faint stretches of a real outline and drops isolated noise. The thresholds are the main control you have over the map, and the map decides the picture.

{% include lab.html id="canny-edges" title="What Canny hands to the ControlNet" caption="A real Canny detector on a synthetic photo, on the same threshold scale as OpenCV. At 100 and 200 the house is clean, but the faint corner between its two walls is lost. Lower the thresholds to 50 and 130: the corner returns, together with about 1,700 pixels of grass that a ControlNet would try to honour. Then blur by 2 px and use 15 and 35: the corner stays and more than half of the grass goes." %}

SoftEdge gives thick, graded boundaries that tolerate painterly input. Lineart extracts clean strokes. MLSD keeps only straight segments.

### Depth

Near is bright, far is dark. **Depth Anything V2** is the usual estimator. A depth pass rendered from Blender or a game engine is cleaner than any estimate, which makes ControlNet a quick way from a blocked-out scene to concept art. Estimators flatten distant backgrounds, so expect the control to be weak there.

### Segmentation and normals

Segmentation ControlNets for SD 1.5 use the 150-class ADE20K palette, where each class has a fixed color. Painting in those colors lays out a scene directly: sky here, building there. The color must match exactly, or it means something else.

### Tile, blur and inpaint

- **Tile** and **Blur** condition on a softened version of the image itself. Used on each tile of an upscale, they let the model invent detail while staying faithful to what was there.
- **Inpaint** controls see the image with the masked area blanked, and help blend an edit when no dedicated inpainting model exists; see [Inpainting and Editing](inpainting-editing.html).

## Model Support by Family

Checked in December 2026. Sizes are for half-precision files.

| Base model | ControlNets | Size | License of the add-on |
|-------------|--------------------|------|------|
| SD 1.5 | ControlNet v1.1, 14 models by lllyasviel | 0.7 GB each | Open RAIL |
| SDXL | xinsir `controlnet-union-sdxl-1.0`; the ProMax file adds tile and inpainting | 2.5 GB | Apache-2.0 |
| SD3.5 Large | Stability AI Blur, Canny, Depth | 8.7 GB each | Stability Community |
| FLUX.1 [dev] | Shakker Labs Union Pro 2.0 (canny, soft edge, depth, pose, gray) | 4.3 GB | FLUX.1 non-commercial |
| FLUX.1 [dev] | BFL Canny and Depth: separate full models, or LoRAs on dev | 23.8 GB or a small LoRA | FLUX.1 non-commercial |
| Qwen-Image | InstantX Union (canny, soft edge, depth, pose) | 3.5 GB | Apache-2.0 |
| Z-Image Turbo | Alibaba PAI Fun Union 2.1 (canny, HED, depth, pose, MLSD, scribble, gray) and Tile | 6.7 GB, lite 2.0 GB | Apache-2.0 |

**Union** models hold several control types in one network and replace a folder of single-purpose files. Some recognize the type from the map; others want to be told. For Z-Image Turbo take the files marked `8steps`: attaching a control that was not distilled itself makes a turbo model need more steps.

## Workflows

### ComfyUI

Install `comfyui_controlnet_aux` from the Manager for the preprocessors, and put weights in `models/controlnet/`:

```bash
cd ComfyUI/models/controlnet
hf download xinsir/controlnet-union-sdxl-1.0 \
  diffusion_pytorch_model_promax.safetensors --local-dir sdxl-union
```

One node goes between the text encoders and the sampler:

```mermaid
flowchart LR
    LI["Load Image"] --> Pre["Preprocessor"]
    Pre --> Prev["Preview Image"]
    Pre --> Apply["Apply ControlNet<br/>strength, start, end"]
    CN["Load ControlNet Model"] --> Apply
    TE["CLIP Text Encode<br/>positive and negative"] --> Apply
    VAE["VAE"] -.->|"DiT models"| Apply
    Apply -->|"positive and negative"| KS["KSampler"]
```

- The optional `vae` input is **required** for SD3, FLUX and similar models, whose ControlNets read the map as a latent.
- Union models that need the type stated take a `SetUnionControlNetType` node after the loader.
- To combine controls, chain `Apply ControlNet` nodes: the outputs of the first feed the second.

### diffusers

```python
import cv2
import numpy as np
import torch
from diffusers import ControlNetModel, StableDiffusionXLControlNetPipeline
from diffusers.utils import load_image
from PIL import Image

controlnet = ControlNetModel.from_pretrained(
    "diffusers/controlnet-canny-sdxl-1.0", torch_dtype=torch.float16
)
pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    controlnet=controlnet,
    torch_dtype=torch.float16,
)
pipe.enable_model_cpu_offload()

ref = np.array(load_image("reference.png").resize((1024, 1024)))
edges = cv2.Canny(ref, 100, 200)
control = Image.fromarray(np.stack([edges] * 3, axis=-1))

image = pipe(
    prompt="a glass-and-steel pavilion at golden hour, architectural photography",
    image=control,
    controlnet_conditioning_scale=0.7,   # strength
    control_guidance_start=0.0,
    control_guidance_end=0.8,
    num_inference_steps=30,
).images[0]
```

Pass lists to use several ControlNets. Community models for FLUX.1 use `FluxControlNetPipeline`; BFL's Canny and Depth models use `FluxControlPipeline`.

## Tuning

| ComfyUI | diffusers | Effect |
|---|---|---|
| `strength` | `controlnet_conditioning_scale` | Multiplies the features the ControlNet adds |
| `start_percent` | `control_guidance_start` | When control begins, 0 to 1 |
| `end_percent` | `control_guidance_end` | When control stops, 0 to 1 |

**The window matters as much as the strength.** Composition is settled in the early, noisy steps and texture in the late ones. Ending at 0.6-0.8 fixes the layout and then lets the model add detail that the map never specified. It is the usual cure for results that look traced or stiff.

The number does not mean the same thing everywhere. diffusers counts steps. ComfyUI converts the fraction to a noise level first, so the scheduler matters:

<figure class="fig">
<svg viewBox="0 0 720 184" role="img" aria-label="Which of 30 sampling steps are controlled when the end value is 0.6 in diffusers and in ComfyUI with two schedulers">
  <text class="th" x="160" y="20">end = 0.6, 30 steps, SDXL</text>
  <text class="th" x="150" y="46" text-anchor="end">diffusers</text>
  <text class="t2" x="150" y="62" text-anchor="end">counts steps</text>
  <rect class="w1" x="160" y="36" width="14" height="24" rx="2"/>
  <rect class="w1" x="176" y="36" width="14" height="24" rx="2"/>
  <rect class="w1" x="192" y="36" width="14" height="24" rx="2"/>
  <rect class="w1" x="208" y="36" width="14" height="24" rx="2"/>
  <rect class="w1" x="224" y="36" width="14" height="24" rx="2"/>
  <rect class="w1" x="240" y="36" width="14" height="24" rx="2"/>
  <rect class="w1" x="256" y="36" width="14" height="24" rx="2"/>
  <rect class="w1" x="272" y="36" width="14" height="24" rx="2"/>
  <rect class="w1" x="288" y="36" width="14" height="24" rx="2"/>
  <rect class="w1" x="304" y="36" width="14" height="24" rx="2"/>
  <rect class="w1" x="320" y="36" width="14" height="24" rx="2"/>
  <rect class="w1" x="336" y="36" width="14" height="24" rx="2"/>
  <rect class="w1" x="352" y="36" width="14" height="24" rx="2"/>
  <rect class="w1" x="368" y="36" width="14" height="24" rx="2"/>
  <rect class="w1" x="384" y="36" width="14" height="24" rx="2"/>
  <rect class="w1" x="400" y="36" width="14" height="24" rx="2"/>
  <rect class="w1" x="416" y="36" width="14" height="24" rx="2"/>
  <rect class="w1" x="432" y="36" width="14" height="24" rx="2"/>
  <rect class="box" x="448" y="36" width="14" height="24" rx="2"/>
  <rect class="box" x="464" y="36" width="14" height="24" rx="2"/>
  <rect class="box" x="480" y="36" width="14" height="24" rx="2"/>
  <rect class="box" x="496" y="36" width="14" height="24" rx="2"/>
  <rect class="box" x="512" y="36" width="14" height="24" rx="2"/>
  <rect class="box" x="528" y="36" width="14" height="24" rx="2"/>
  <rect class="box" x="544" y="36" width="14" height="24" rx="2"/>
  <rect class="box" x="560" y="36" width="14" height="24" rx="2"/>
  <rect class="box" x="576" y="36" width="14" height="24" rx="2"/>
  <rect class="box" x="592" y="36" width="14" height="24" rx="2"/>
  <rect class="box" x="608" y="36" width="14" height="24" rx="2"/>
  <rect class="box" x="624" y="36" width="14" height="24" rx="2"/>
  <text x="650" y="53">18 of 30</text>
  <text class="th" x="150" y="90" text-anchor="end">ComfyUI, Karras</text>
  <text class="t2" x="150" y="106" text-anchor="end">converts to a noise level</text>
  <rect class="w1" x="160" y="80" width="14" height="24" rx="2"/>
  <rect class="w1" x="176" y="80" width="14" height="24" rx="2"/>
  <rect class="w1" x="192" y="80" width="14" height="24" rx="2"/>
  <rect class="w1" x="208" y="80" width="14" height="24" rx="2"/>
  <rect class="w1" x="224" y="80" width="14" height="24" rx="2"/>
  <rect class="w1" x="240" y="80" width="14" height="24" rx="2"/>
  <rect class="w1" x="256" y="80" width="14" height="24" rx="2"/>
  <rect class="w1" x="272" y="80" width="14" height="24" rx="2"/>
  <rect class="w1" x="288" y="80" width="14" height="24" rx="2"/>
  <rect class="w1" x="304" y="80" width="14" height="24" rx="2"/>
  <rect class="w1" x="320" y="80" width="14" height="24" rx="2"/>
  <rect class="w1" x="336" y="80" width="14" height="24" rx="2"/>
  <rect class="w1" x="352" y="80" width="14" height="24" rx="2"/>
  <rect class="w1" x="368" y="80" width="14" height="24" rx="2"/>
  <rect class="w1" x="384" y="80" width="14" height="24" rx="2"/>
  <rect class="box" x="400" y="80" width="14" height="24" rx="2"/>
  <rect class="box" x="416" y="80" width="14" height="24" rx="2"/>
  <rect class="box" x="432" y="80" width="14" height="24" rx="2"/>
  <rect class="box" x="448" y="80" width="14" height="24" rx="2"/>
  <rect class="box" x="464" y="80" width="14" height="24" rx="2"/>
  <rect class="box" x="480" y="80" width="14" height="24" rx="2"/>
  <rect class="box" x="496" y="80" width="14" height="24" rx="2"/>
  <rect class="box" x="512" y="80" width="14" height="24" rx="2"/>
  <rect class="box" x="528" y="80" width="14" height="24" rx="2"/>
  <rect class="box" x="544" y="80" width="14" height="24" rx="2"/>
  <rect class="box" x="560" y="80" width="14" height="24" rx="2"/>
  <rect class="box" x="576" y="80" width="14" height="24" rx="2"/>
  <rect class="box" x="592" y="80" width="14" height="24" rx="2"/>
  <rect class="box" x="608" y="80" width="14" height="24" rx="2"/>
  <rect class="box" x="624" y="80" width="14" height="24" rx="2"/>
  <text x="650" y="97">15 of 30</text>
  <text class="th" x="150" y="134" text-anchor="end">ComfyUI, normal</text>
  <text class="t2" x="150" y="150" text-anchor="end">converts to a noise level</text>
  <rect class="w1" x="160" y="124" width="14" height="24" rx="2"/>
  <rect class="w1" x="176" y="124" width="14" height="24" rx="2"/>
  <rect class="w1" x="192" y="124" width="14" height="24" rx="2"/>
  <rect class="w1" x="208" y="124" width="14" height="24" rx="2"/>
  <rect class="w1" x="224" y="124" width="14" height="24" rx="2"/>
  <rect class="w1" x="240" y="124" width="14" height="24" rx="2"/>
  <rect class="w1" x="256" y="124" width="14" height="24" rx="2"/>
  <rect class="w1" x="272" y="124" width="14" height="24" rx="2"/>
  <rect class="w1" x="288" y="124" width="14" height="24" rx="2"/>
  <rect class="w1" x="304" y="124" width="14" height="24" rx="2"/>
  <rect class="w1" x="320" y="124" width="14" height="24" rx="2"/>
  <rect class="w1" x="336" y="124" width="14" height="24" rx="2"/>
  <rect class="w1" x="352" y="124" width="14" height="24" rx="2"/>
  <rect class="w1" x="368" y="124" width="14" height="24" rx="2"/>
  <rect class="w1" x="384" y="124" width="14" height="24" rx="2"/>
  <rect class="w1" x="400" y="124" width="14" height="24" rx="2"/>
  <rect class="w1" x="416" y="124" width="14" height="24" rx="2"/>
  <rect class="w1" x="432" y="124" width="14" height="24" rx="2"/>
  <rect class="box" x="448" y="124" width="14" height="24" rx="2"/>
  <rect class="box" x="464" y="124" width="14" height="24" rx="2"/>
  <rect class="box" x="480" y="124" width="14" height="24" rx="2"/>
  <rect class="box" x="496" y="124" width="14" height="24" rx="2"/>
  <rect class="box" x="512" y="124" width="14" height="24" rx="2"/>
  <rect class="box" x="528" y="124" width="14" height="24" rx="2"/>
  <rect class="box" x="544" y="124" width="14" height="24" rx="2"/>
  <rect class="box" x="560" y="124" width="14" height="24" rx="2"/>
  <rect class="box" x="576" y="124" width="14" height="24" rx="2"/>
  <rect class="box" x="592" y="124" width="14" height="24" rx="2"/>
  <rect class="box" x="608" y="124" width="14" height="24" rx="2"/>
  <rect class="box" x="624" y="124" width="14" height="24" rx="2"/>
  <text x="650" y="141">18 of 30</text>
  <text class="t2" x="160" y="174">first step (all noise)</text>
  <text class="t2" x="638" y="174" text-anchor="end">last step</text>
</svg>
<figcaption>The same <code>end</code> value covers different steps in different tools (computed from each tool’s rule). Karras spacing crowds steps into low noise, so 60% of the noise range is crossed in half of the steps.</figcaption>
</figure>

When moving a workflow from one tool to the other, match the number of controlled steps. For `end` 0.8 with Karras spacing the counts are 24 and 19.

### Worked example: transferring a pose

Goal: a knight standing in the pose of a reference photo, on SDXL.

1. Run `DWPreprocessor` at 1024 px and look at the skeleton. Are both hands there?
2. Prompt for content and style only: *"a knight in ornate steel armour, dramatic studio lighting"*. Do not contradict the pose, for example with "sitting".
3. Load the union model with `strength` 0.85, `start_percent` 0, `end_percent` 0.8.
4. Sample as usual: DPM++ 2M Karras, 30 steps, CFG 5-6.

If the pose drifts, raise the strength toward 1.0, then extend the window. If the armour looks flat, end earlier. Change one setting at a time with a fixed seed.

### Combining controls

Two controls work together when each owns a different job. Give the main one full strength and the other about half.

| Combination | Who decides what | Strengths |
|-------------|-------|---------------------|
| Pose + depth | Pose: the figure. Depth: the room around it | 0.9 / 0.5 |
| Canny + segmentation | Canny: outlines. Segmentation: what is inside them | 0.8 / 0.6 |
| Depth + soft edge | Depth: layout. Soft edge: shapes | 0.7 / 0.4 |

Three controls usually fight. It works better to mix *kinds* of information: a ControlNet for structure, an IP-Adapter for appearance and a LoRA for a specific subject.

## Related Methods

| Method | Conditions on | Compared with ControlNet |
|--------|---------------|-----------|
| T2I-Adapter | The same maps | ~77M parameters against 361M (SD 1.5) or 1.25B (SDXL), and runs once instead of every step; follows less strictly |
| Control-LoRA | The same maps | A low-rank version: 0.14 GB instead of 0.72 GB on SD 1.5; slightly weaker |
| IP-Adapter, Redux | A reference image's look | Transfers appearance, not layout |
| InstantID, PuLID | A face | Keeps identity from one photo; get the person's consent |
| Instruction editing (Kontext, Qwen-Image-Edit, FLUX.2, FLUX 3) | Images and a sentence | No map needed; less exact geometry |

Instruction-editing models have taken over much of what once needed a ControlNet and a mask, such as relighting or a change of outfit. Several accept a pose or depth image as a reference. ControlNet is still the tool when geometry must match: architecture from line drawings, renders of 3D scenes, animation that follows a skeleton.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| No effect, or garbage | ControlNet for another base model; no `vae` on a DiT ControlNet | Match the family; connect the VAE |
| Map is empty or wrong | Low contrast, small subject | Crop or enlarge the reference; try another detector; edit the map |
| Traced, flat, stiff | Too strong, or held to the end | Strength 0.6-0.7, end at 0.6-0.8 |
| Halos and busy texture | Canny picked up texture or noise | Blur first, raise the thresholds, or use SoftEdge |
| Structure shifted or stretched | Map and image have different aspect ratios | Preprocess at the generation size |
| Right pose, bad hands | Hands missing from the skeleton | Use a detector with hands; repair it in a pose editor |
| Muddy with two controls | They disagree | Weaken the second, or end it earlier |
| Out of memory | An extra network per control | Use a union or lite model, fp8 weights, or offloading |

For video, applying a ControlNet frame by frame flickers, because every frame's map carries its own errors. Use a video model with built-in control; see [Video Generation](video-generation.html).

## See also

- [ComfyUI](comfyui-guide.html): how the node graph executes
- [Inpainting and Editing](inpainting-editing.html): masks and instruction-based edits
- [SDXL](sdxl-guide.html): the family with the widest ControlNet support
- [Advanced Techniques](advanced-techniques.html): regional prompting and multi-stage pipelines
