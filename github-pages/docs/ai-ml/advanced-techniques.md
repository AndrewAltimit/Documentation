---
layout: docs
title: "Advanced Techniques & Workflows"
description: "What the options beyond prompt, sampler and steps actually do: guidance variants, schedules, few-step models, multi-stage pipelines and memory tools."
permalink: /docs/ai-ml/advanced-techniques.html
---

Most advanced image-generation techniques arrive as a node, a LoRA, a checkpoint or a launch flag. Knowing what each one changes tells you which can be combined and what each will cost you. This page assumes the material in [Diffusion Fundamentals](stable-diffusion-fundamentals.html) and basic [ComfyUI](comfyui-guide.html) workflows.

## Where the Cost of an Image Goes

The cost of an image is roughly the product of three factors: steps, forward passes per step, and the cost of one pass. A 30-step run with classifier-free guidance makes $30 \times 2 = 60$ passes. A 4-step guidance-distilled model makes 4, a 15-fold saving before any kernel or quantization work. Each technique family attacks one factor.

```mermaid
flowchart LR
    C["Cost of one image"] --> S["Number of steps"]
    C --> P["Forward passes per step"]
    C --> F["Cost of one pass"]
    S --> S1["Distillation: LCM, Lightning,<br/>DMD2, Turbo, schnell, klein"]
    S --> S2["Better solvers and schedules;<br/>straighter flow-matching paths"]
    P --> P1["Guidance distillation<br/>(CFG 1: one pass instead of two)"]
    F --> F1["Attention kernels:<br/>SDPA, FlashAttention, SageAttention"]
    F --> F2["Quantization: fp8, GGUF,<br/>NVFP4, SVDQuant"]
    F --> F3["Step caching: TeaCache,<br/>first-block cache"]
```

Quality techniques (guidance variants, detailers, multi-pass upscaling) usually add cost. The practical skill is spending that budget where it shows.

## Latent-Space Techniques

The latent is a tensor, so it can be blended, interpolated, or composited by region before or between sampling passes.

### Linear and spherical interpolation

Linear interpolation (LERP) blends two latents with a weight $\alpha$:

$$\mathbf{x}_\alpha = (1-\alpha)\,\mathbf{x}_a + \alpha\,\mathbf{x}_b, \qquad \alpha \in [0, 1].$$

For **initial noise** this is the wrong operation. A high-dimensional Gaussian sample lies close to a sphere of radius $\sqrt{d}$, and the midpoint of two independent samples has norm about $\sqrt{d/2}$. The sampler then receives noise with too little variance and produces flat, washed-out images. **Spherical linear interpolation (SLERP)** follows the arc between the two vectors and keeps the norm approximately constant:

$$\operatorname{slerp}(\mathbf{a}, \mathbf{b}; \alpha) = \frac{\sin\big((1-\alpha)\theta\big)}{\sin\theta}\,\mathbf{a} + \frac{\sin(\alpha\theta)}{\sin\theta}\,\mathbf{b}, \qquad \theta = \arccos\!\left(\frac{\mathbf{a}\cdot\mathbf{b}}{\lVert\mathbf{a}\rVert\,\lVert\mathbf{b}\rVert}\right)$$

<figure class="fig">
<svg viewBox="0 0 720 310" role="img" aria-label="Norm of the interpolated noise for linear and spherical interpolation, and the geometry behind it">
<path class="grid" d="M60 217.3H420"/>
  <text class="t2" x="53" y="221.3" text-anchor="end">60%</text>
  <path class="grid" d="M60 144.0H420"/>
  <text class="t2" x="53" y="148" text-anchor="end">80%</text>
  <path class="grid" d="M60 70.7H420"/>
  <text class="t2" x="53" y="74.7" text-anchor="end">100%</text>
  <text class="t2" x="60" y="272" text-anchor="middle">0</text>
  <text class="t2" x="150" y="272" text-anchor="middle">0.25</text>
  <text class="t2" x="240" y="272" text-anchor="middle">0.5</text>
  <text class="t2" x="330" y="272" text-anchor="middle">0.75</text>
  <text class="t2" x="420" y="272" text-anchor="middle">1</text>
  <path class="axis" d="M60 34V254H420"/>
  <text class="t2" x="240" y="292" text-anchor="middle">interpolation weight α</text>
  <text class="t2" x="28" y="22">norm relative to a real noise sample</text>
  <path class="s2" d="M60.0 70.7L66.0 76.7L72.0 82.7L78.0 88.5L84.0 94.2L90.0 99.8L96.0 105.3L102.0 110.6L108.0 115.8L114.0 120.9L120.0 125.7L126.0 130.4L132.0 135.0L138.0 139.3L144.0 143.5L150.0 147.5L156.0 151.2L162.0 154.8L168.0 158.1L174.0 161.2L180.0 164.0L186.0 166.6L192.0 169.0L198.0 171.1L204.0 172.9L210.0 174.5L216.0 175.8L222.0 176.8L228.0 177.5L234.0 177.9L240.0 178.1L246.0 177.9L252.0 177.5L258.0 176.8L264.0 175.8L270.0 174.5L276.0 172.9L282.0 171.1L288.0 169.0L294.0 166.6L300.0 164.0L306.0 161.2L312.0 158.1L318.0 154.8L324.0 151.2L330.0 147.5L336.0 143.5L342.0 139.3L348.0 135.0L354.0 130.4L360.0 125.7L366.0 120.9L372.0 115.8L378.0 110.6L384.0 105.3L390.0 99.8L396.0 94.2L402.0 88.5L408.0 82.7L414.0 76.7L420.0 70.7"/>
  <path class="s1" d="M60.0 70.7L66.0 70.7L72.0 70.7L78.0 70.7L84.0 70.7L90.0 70.7L96.0 70.7L102.0 70.7L108.0 70.7L114.0 70.7L120.0 70.7L126.0 70.7L132.0 70.7L138.0 70.7L144.0 70.7L150.0 70.7L156.0 70.7L162.0 70.7L168.0 70.7L174.0 70.7L180.0 70.7L186.0 70.7L192.0 70.7L198.0 70.7L204.0 70.7L210.0 70.7L216.0 70.7L222.0 70.7L228.0 70.7L234.0 70.7L240.0 70.7L246.0 70.7L252.0 70.7L258.0 70.7L264.0 70.7L270.0 70.7L276.0 70.7L282.0 70.7L288.0 70.7L294.0 70.7L300.0 70.7L306.0 70.7L312.0 70.7L318.0 70.7L324.0 70.7L330.0 70.7L336.0 70.7L342.0 70.7L348.0 70.7L354.0 70.7L360.0 70.7L366.0 70.7L372.0 70.7L378.0 70.7L384.0 70.7L390.0 70.7L396.0 70.7L402.0 70.7L408.0 70.7L414.0 70.7L420.0 70.7"/>
  <text x="240" y="59.6667" text-anchor="middle">SLERP</text>
  <text x="240" y="195.333" text-anchor="middle">LERP: 71% at the midpoint</text>
  <path class="grid" d="M490 254H660M490 254V84"/>
  <path class="s1" d="M660 254A170 170 0 0 0 490 84"/>
  <path class="s2" d="M660 254L490 84"/>
  <path class="edge dash" d="M490 254L610.2 133.8"/>
  <circle class="f2" cx="575.0" cy="169.0" r="5"/>
  <circle class="f1" cx="610.2" cy="133.8" r="5"/>
  <text class="t2" x="660" y="274" text-anchor="middle">seed a</text>
  <text class="t2" x="490" y="74" text-anchor="middle">seed b</text>
  <text x="618.208" y="125.792">arc</text>
  <text x="561" y="168" text-anchor="end">chord</text>
</svg>
<figcaption>Two independent noise tensors are almost exactly perpendicular and equally long. The straight chord between them dips inside the sphere where all real noise lives; the arc stays on it.</figcaption>
</figure>

The angle must be computed over the whole latent of each sample, not per channel:

```python
import torch

def slerp(a: torch.Tensor, b: torch.Tensor, alpha: float, eps: float = 1e-6) -> torch.Tensor:
    """Spherical interpolation between two batches of latents of shape [B, C, H, W]."""
    a_flat, b_flat = a.flatten(1), b.flatten(1)
    a_unit = a_flat / a_flat.norm(dim=1, keepdim=True)
    b_unit = b_flat / b_flat.norm(dim=1, keepdim=True)
    dot = (a_unit * b_unit).sum(dim=1).clamp(-1 + eps, 1 - eps)
    theta = torch.acos(dot)
    sin_theta = torch.sin(theta)
    wa = (torch.sin((1 - alpha) * theta) / sin_theta).unsqueeze(1)
    wb = (torch.sin(alpha * theta) / sin_theta).unsqueeze(1)
    out = wa * a_flat + wb * b_flat
    # Nearly parallel vectors: SLERP degenerates, fall back to LERP
    lerp = (1 - alpha) * a_flat + alpha * b_flat
    out = torch.where(sin_theta.abs().unsqueeze(1) < 1e-4, lerp, out)
    return out.view_as(a)
```

Sweeping $\alpha$ while holding the prompt fixed produces a smooth morph between two seeds. Interpolating the text conditioning as well morphs between concepts. For transitions meant to look like footage, a [video model](video-generation.html) does far better than a latent walk.

### Latent composition

Instead of blending globally, latents can be **composited by region** with masks: latent A where mask A is set, latent B where mask B is set. Seams blend more cleanly than pasted pixels because a subsequent low-denoise pass and the VAE decode harmonize the boundary. This is the latent-space counterpart of regional prompting.

## Regional and Layout Control

A single prompt applies to the whole image. On CLIP-conditioned models, "a robot on the left, a forest on the right" often bleeds the two together. Two remedies exist: route different prompts to different regions, or use a model whose text encoder understands layout.

| Technique | Mechanism | Where available |
|-----------|-----------|-----------------|
| Area / mask conditioning | Each prompt's conditioning is restricted to a rectangle or mask; the predictions are combined per region | ComfyUI *Conditioning (Set Area)* and *Conditioning (Set Mask)*; Forge Regional Prompter |
| Attention masking | Cross-attention from each region's pixels is restricted to that region's prompt tokens | Regional-prompting node packs; built into some FLUX and SDXL regional nodes |
| GLIGEN | Extra gated attention layers ground phrases in bounding boxes | SD 1.5 (largely superseded) |
| Composable diffusion (`AND`) | Each sub-prompt is denoised separately and the guided predictions are summed | A1111/Forge syntax; ComfyUI via *Conditioning (Combine)* |
| Prompt scheduling | The prompt changes partway through sampling (`[cat:dog:0.4]` switches at 40%) | A1111/Forge syntax; ComfyUI via timestep-range conditioning nodes |
| Layout in the prompt | The model's LLM text encoder resolves "left", "behind", and counts directly | FLUX.2, Qwen-Image, Z-Image, HiDream |

On current LLM-encoded models, spatial phrasing in the prompt succeeds often enough that regional conditioning is needed mainly for strict layouts, or for several characters that each need their own LoRA.

## Guidance Beyond Plain CFG

Classifier-free guidance combines an unconditional (or negative-prompt) prediction $\epsilon_u$ with a conditional one $\epsilon_c$:

$$\hat{\epsilon} = \epsilon_u + w\,(\epsilon_c - \epsilon_u).$$

A large $w$ improves prompt adherence but pushes the prediction outside the range the model was trained on. The result is oversaturated colors, burnt contrast, and reduced diversity. The methods below keep the benefit and reduce the damage, or recover guidance for models that cannot run true CFG.

| Method | What it does | Typical use |
|--------|--------------|-------------|
| **CFG rescale** (Lin et al., 2023) | Rescales the guided prediction to match the standard deviation of $\epsilon_c$, then blends with factor $\phi \approx 0.7$ | High CFG on v-prediction and zero-terminal-SNR models |
| **Dynamic thresholding** (Imagen) | Clamps the predicted clean image to a per-step percentile of its magnitude | Very high CFG on pixel or latent models |
| **Guidance interval** (Kynkäänniemi et al., 2024) | Applies CFG only in the middle of the noise range and skips it at the highest and lowest noise levels | Better diversity and fewer artifacts at no extra cost |
| **APG** (Sadat et al., 2024) | Splits the guidance update into components parallel and orthogonal to the conditional prediction and down-weights the parallel part | Removes oversaturation at high guidance scales |
| **PAG** (Ahn et al., 2024) | Guides away from a prediction made with self-attention maps replaced by identity, which degrades structure | Sharper structure; works without a prompt |
| **SAG** (Hong et al., 2023) | Guides away from a version blurred in the regions the model attends to | Mild detail enhancement |
| **NAG** (Chen et al., 2025) | Applies guidance in attention-feature space with normalization, using the negative prompt | Negative prompts on few-step and guidance-distilled models that run at CFG 1 |

APG shows how simple these fixes can be. A guided prediction is too long rather than wrong in direction, so shorten it. With $D_c$ the conditional denoised prediction and $\Delta = D_c - D_u$ the guidance direction:

$$\Delta_\parallel = \frac{\langle \Delta, D_c\rangle}{\lVert D_c\rVert^2}\,D_c, \qquad \Delta_\perp = \Delta - \Delta_\parallel, \qquad \hat{D} = D_c + (w-1)\left(\Delta_\perp + \eta\,\Delta_\parallel\right)$$

<figure class="fig fig--wide">
<svg viewBox="0 0 720 320" role="img" aria-label="Vector diagram of classifier-free guidance split into components parallel and perpendicular to the conditional prediction">
<defs><marker id="apg-h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <path class="edge" marker-end="url(#apg-h)" d="M60.0 290.0L275.0 247.0"/>
  <path class="edge" marker-end="url(#apg-h)" d="M60.0 290.0L330.0 190.0"/>
  <path class="s2" marker-end="url(#apg-h)" d="M330.0 190.0L440.0 76.0"/>
  <path class="s1" marker-end="url(#apg-h)" d="M330.0 190.0L306.1 125.6"/>
  <path class="edge dash" d="M330 190L463.9 140.4L440.0 76.0"/>
  <text x="205" y="288"><tspan class="ti">D</tspan><tspan class="t2" dy="4">u</tspan></text>
  <text x="175" y="230" text-anchor="end"><tspan class="ti">D</tspan><tspan class="t2" dy="4">c</tspan></text>
  <text x="450" y="80">plain CFG</text>
  <text class="t2" x="450" y="97">1.51 × the original length</text>
  <text x="296.14" y="129.578" text-anchor="end">APG, η = 0</text>
  <text class="t2" x="296.14" y="146.578" text-anchor="end">1.03 × the original length</text>
  <text x="473.86" y="148.422">parallel part of the push:</text>
  <text class="t2" x="473.86" y="165.422">mostly adds contrast</text>
</svg>
<figcaption>Guidance at $w=3$, drawn in the plane of the conditional prediction $D_c$ and the unconditional one $D_u$. Plain CFG pushes along the whole difference and lands far outside the length the model was trained to produce. APG keeps only the sideways part, which carries the change of content.</figcaption>
</figure>

With $\eta = 1$ this reduces to standard CFG. Setting $\eta$ near $0$ removes the component that mainly inflates saturation, while the orthogonal component that improves detail and adherence is kept.

**Guidance-distilled models.** FLUX.1 [dev] and similar models embed guidance strength as an input and run a single forward pass per step at `cfg = 1.0`. Raising CFG on them doubles the cost and usually harms the image. Negative prompts on these models need NAG, or a *true CFG* pass that deliberately runs the model twice at a low scale.

## Samplers and Noise Schedules

A schedule decides which noise levels get the limited number of model evaluations. High noise is where composition is settled and low noise is where texture is settled, so moving steps along the schedule trades one for the other.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 310" role="img" aria-label="Noise level at each of 20 steps: Karras against uniform spacing for SDXL, and shifted against unshifted for flow models">
<path class="grid" d="M60 260.0H330"/>
  <text class="t2" x="53" y="264" text-anchor="end">0%</text>
  <path class="grid" d="M60 150.0H330"/>
  <text class="t2" x="53" y="154" text-anchor="end">50%</text>
  <path class="grid" d="M60 40.0H330"/>
  <text class="t2" x="53" y="44" text-anchor="end">100%</text>
  <text class="t2" x="60" y="278" text-anchor="middle">0</text>
  <text class="t2" x="127.5" y="278" text-anchor="middle">5</text>
  <text class="t2" x="195" y="278" text-anchor="middle">10</text>
  <text class="t2" x="262.5" y="278" text-anchor="middle">15</text>
  <text class="t2" x="330" y="278" text-anchor="middle">20</text>
  <path class="axis" d="M60 40V260H330"/>
  <text class="t2" x="195" y="298" text-anchor="middle">step of 20</text>
  <text class="t2" x="28" y="28">noise share, SDXL</text>
  <path class="s2" d="M60.0 54.1L73.5 58.5L87.0 63.6L100.5 69.5L114.0 76.1L127.5 83.3L141.0 90.9L154.5 98.8L168.0 107.1L181.5 115.5L195.0 124.1L208.5 132.8L222.0 141.7L235.5 150.8L249.0 160.1L262.5 169.8L276.0 180.0L289.5 191.1L303.0 203.7L316.5 219.5L330.0 260.0"/>
  <circle class="f2" cx="60.0" cy="54.1" r="2.6"/><circle class="f2" cx="73.5" cy="58.5" r="2.6"/><circle class="f2" cx="87.0" cy="63.6" r="2.6"/><circle class="f2" cx="100.5" cy="69.5" r="2.6"/><circle class="f2" cx="114.0" cy="76.1" r="2.6"/><circle class="f2" cx="127.5" cy="83.3" r="2.6"/><circle class="f2" cx="141.0" cy="90.9" r="2.6"/><circle class="f2" cx="154.5" cy="98.8" r="2.6"/><circle class="f2" cx="168.0" cy="107.1" r="2.6"/><circle class="f2" cx="181.5" cy="115.5" r="2.6"/><circle class="f2" cx="195.0" cy="124.1" r="2.6"/><circle class="f2" cx="208.5" cy="132.8" r="2.6"/><circle class="f2" cx="222.0" cy="141.7" r="2.6"/><circle class="f2" cx="235.5" cy="150.8" r="2.6"/><circle class="f2" cx="249.0" cy="160.1" r="2.6"/><circle class="f2" cx="262.5" cy="169.8" r="2.6"/><circle class="f2" cx="276.0" cy="180.0" r="2.6"/><circle class="f2" cx="289.5" cy="191.1" r="2.6"/><circle class="f2" cx="303.0" cy="203.7" r="2.6"/><circle class="f2" cx="316.5" cy="219.5" r="2.6"/><circle class="f2" cx="330.0" cy="260.0" r="2.6"/>
  <path class="s1" d="M60.0 54.1L73.5 57.3L87.0 61.3L100.5 66.2L114.0 72.4L127.5 80.0L141.0 89.3L154.5 100.4L168.0 113.6L181.5 128.6L195.0 145.2L208.5 162.8L222.0 180.6L235.5 197.5L249.0 212.8L262.5 225.8L276.0 236.2L289.5 244.1L303.0 249.8L316.5 253.8L330.0 260.0"/>
  <circle class="f1" cx="60.0" cy="54.1" r="2.6"/><circle class="f1" cx="73.5" cy="57.3" r="2.6"/><circle class="f1" cx="87.0" cy="61.3" r="2.6"/><circle class="f1" cx="100.5" cy="66.2" r="2.6"/><circle class="f1" cx="114.0" cy="72.4" r="2.6"/><circle class="f1" cx="127.5" cy="80.0" r="2.6"/><circle class="f1" cx="141.0" cy="89.3" r="2.6"/><circle class="f1" cx="154.5" cy="100.4" r="2.6"/><circle class="f1" cx="168.0" cy="113.6" r="2.6"/><circle class="f1" cx="181.5" cy="128.6" r="2.6"/><circle class="f1" cx="195.0" cy="145.2" r="2.6"/><circle class="f1" cx="208.5" cy="162.8" r="2.6"/><circle class="f1" cx="222.0" cy="180.6" r="2.6"/><circle class="f1" cx="235.5" cy="197.5" r="2.6"/><circle class="f1" cx="249.0" cy="212.8" r="2.6"/><circle class="f1" cx="262.5" cy="225.8" r="2.6"/><circle class="f1" cx="276.0" cy="236.2" r="2.6"/><circle class="f1" cx="289.5" cy="244.1" r="2.6"/><circle class="f1" cx="303.0" cy="249.8" r="2.6"/><circle class="f1" cx="316.5" cy="253.8" r="2.6"/><circle class="f1" cx="330.0" cy="260.0" r="2.6"/>
  <text x="226.05" y="101.6">uniform timesteps</text>
  <text x="151.8" y="187.4" text-anchor="end">Karras</text>
  <path class="grid" d="M420 260.0H690"/>
  <text class="t2" x="413" y="264" text-anchor="end">0%</text>
  <path class="grid" d="M420 150.0H690"/>
  <text class="t2" x="413" y="154" text-anchor="end">50%</text>
  <path class="grid" d="M420 40.0H690"/>
  <text class="t2" x="413" y="44" text-anchor="end">100%</text>
  <text class="t2" x="420" y="278" text-anchor="middle">0</text>
  <text class="t2" x="487.5" y="278" text-anchor="middle">5</text>
  <text class="t2" x="555" y="278" text-anchor="middle">10</text>
  <text class="t2" x="622.5" y="278" text-anchor="middle">15</text>
  <text class="t2" x="690" y="278" text-anchor="middle">20</text>
  <path class="axis" d="M420 40V260H690"/>
  <text class="t2" x="555" y="298" text-anchor="middle">step of 20</text>
  <text class="t2" x="388" y="28">noise level t, flow models</text>
  <path class="s2" d="M420.0 40.0L433.5 51.0L447.0 62.0L460.5 73.0L474.0 84.0L487.5 95.0L501.0 106.0L514.5 117.0L528.0 128.0L541.5 139.0L555.0 150.0L568.5 161.0L582.0 172.0L595.5 183.0L609.0 194.0L622.5 205.0L636.0 216.0L649.5 227.0L663.0 238.0L676.5 249.0L690.0 260.0"/>
  <circle class="f2" cx="420.0" cy="40.0" r="2.6"/><circle class="f2" cx="433.5" cy="51.0" r="2.6"/><circle class="f2" cx="447.0" cy="62.0" r="2.6"/><circle class="f2" cx="460.5" cy="73.0" r="2.6"/><circle class="f2" cx="474.0" cy="84.0" r="2.6"/><circle class="f2" cx="487.5" cy="95.0" r="2.6"/><circle class="f2" cx="501.0" cy="106.0" r="2.6"/><circle class="f2" cx="514.5" cy="117.0" r="2.6"/><circle class="f2" cx="528.0" cy="128.0" r="2.6"/><circle class="f2" cx="541.5" cy="139.0" r="2.6"/><circle class="f2" cx="555.0" cy="150.0" r="2.6"/><circle class="f2" cx="568.5" cy="161.0" r="2.6"/><circle class="f2" cx="582.0" cy="172.0" r="2.6"/><circle class="f2" cx="595.5" cy="183.0" r="2.6"/><circle class="f2" cx="609.0" cy="194.0" r="2.6"/><circle class="f2" cx="622.5" cy="205.0" r="2.6"/><circle class="f2" cx="636.0" cy="216.0" r="2.6"/><circle class="f2" cx="649.5" cy="227.0" r="2.6"/><circle class="f2" cx="663.0" cy="238.0" r="2.6"/><circle class="f2" cx="676.5" cy="249.0" r="2.6"/><circle class="f2" cx="690.0" cy="260.0" r="2.6"/>
  <path class="s1" d="M420.0 40.0L433.5 43.6L447.0 47.5L460.5 51.6L474.0 56.1L487.5 61.0L501.0 66.3L514.5 72.0L528.0 78.3L541.5 85.3L555.0 92.9L568.5 101.4L582.0 110.8L595.5 121.5L609.0 133.5L622.5 147.2L636.0 162.9L649.5 181.3L663.0 202.9L676.5 228.6L690.0 260.0"/>
  <circle class="f1" cx="420.0" cy="40.0" r="2.6"/><circle class="f1" cx="433.5" cy="43.6" r="2.6"/><circle class="f1" cx="447.0" cy="47.5" r="2.6"/><circle class="f1" cx="460.5" cy="51.6" r="2.6"/><circle class="f1" cx="474.0" cy="56.1" r="2.6"/><circle class="f1" cx="487.5" cy="61.0" r="2.6"/><circle class="f1" cx="501.0" cy="66.3" r="2.6"/><circle class="f1" cx="514.5" cy="72.0" r="2.6"/><circle class="f1" cx="528.0" cy="78.3" r="2.6"/><circle class="f1" cx="541.5" cy="85.3" r="2.6"/><circle class="f1" cx="555.0" cy="92.9" r="2.6"/><circle class="f1" cx="568.5" cy="101.4" r="2.6"/><circle class="f1" cx="582.0" cy="110.8" r="2.6"/><circle class="f1" cx="595.5" cy="121.5" r="2.6"/><circle class="f1" cx="609.0" cy="133.5" r="2.6"/><circle class="f1" cx="622.5" cy="147.2" r="2.6"/><circle class="f1" cx="636.0" cy="162.9" r="2.6"/><circle class="f1" cx="649.5" cy="181.3" r="2.6"/><circle class="f1" cx="663.0" cy="202.9" r="2.6"/><circle class="f1" cx="676.5" cy="228.6" r="2.6"/><circle class="f1" cx="690.0" cy="260.0" r="2.6"/>
  <text x="575.25" y="70.8">shift 3.16</text>
  <text x="532.05" y="185.2" text-anchor="end">no shift</text>
</svg>
<figcaption>Where 20 steps are spent. Left: Karras spacing evaluates SDXL at noise shares below 30% on 7 steps, uniform spacing on 2. Right: a shift of 3.16 puts 16 of 20 evaluations above half noise, against 10 unshifted.</figcaption>
</figure>

- **Ancestral samplers** (`euler_ancestral`, `dpmpp_2s_ancestral`, and other `_a` or SDE variants) inject fresh noise at every step. They never converge to a fixed image as the step count rises, which trades reproducibility for variety and texture. Deterministic samplers (`euler`, `dpmpp_2m`, `uni_pc`) converge.
- **Karras schedule.** Places the noise levels on the curve below, with $\rho = 7$, which concentrates steps at low noise levels where fine detail forms:

  $$\sigma_i = \left(\sigma_{\max}^{1/\rho} + \frac{i}{n-1}\big(\sigma_{\min}^{1/\rho} - \sigma_{\max}^{1/\rho}\big)\right)^{\rho}, \qquad i = 0, \dots, n-1.$$

  `dpmpp_2m` with `karras` remains a strong default for SD 1.5 and SDXL.
- **Timestep shift for flow models.** Flow-matching models are sampled on $t \in [0,1]$ with a *shift* that spends more steps at high noise for larger images. With shift $s$, the level $t$ becomes $s\,t / (1 + (s-1)\,t)$. A larger image needs more noise to hide its layout, because neighbouring pixels are redundant and average the noise away. The setting is exposed by ComfyUI's `ModelSamplingFlux`, `ModelSamplingSD3`, and `ModelSamplingAuraFlow` nodes. Use `euler` or `dpmpp_2m` with the `simple` or `beta` scheduler. Raise the shift if large images come out incoherent.
- **Restart sampling** (Xu et al., 2023) periodically re-adds a large amount of noise and re-integrates. This recovers some of the quality advantage of stochastic sampling at deterministic-sampler step counts.
- **Best-of-N.** Generating 4–8 seeds and choosing one is still the cheapest quality lever. Automatic selection with an aesthetic or preference model (for example, a VLM judge) works at scale but inherits the scorer's biases.

## Few-Step Generation

Standard diffusion needs 20–50 steps because each step moves only a short distance along a curved trajectory from noise to image. Two strategies reduce this: **make the path straighter** (flow matching and reflow) or **train a student that takes large jumps** (distillation).

{% include lab.html id="few-step-sampling" title="Why few steps fail, and what fixes it" caption="Data has two modes. With one step every sample lands on the average of the two, which is the blur you see when a normal model is run at too few steps. Add steps and the split appears. Then switch to the reflowed model: its paths are straight, so one step is already exact." %}

```mermaid
flowchart LR
    T["Teacher model<br/>(20-50 steps, CFG)"] --> GD["Guidance distillation<br/>CFG folded into weights"]
    T --> CD["Consistency distillation<br/>LCM, TCD"]
    T --> AD["Adversarial distillation<br/>ADD, LADD, Lightning"]
    T --> DM["Distribution matching<br/>DMD2, Decoupled-DMD"]
    GD --> S1["1 pass / step<br/>FLUX.1 dev"]
    CD --> S2["4-8 steps<br/>portable LoRA"]
    AD --> S3["1-4 steps<br/>SDXL-Turbo, SD3.5 Turbo, schnell"]
    DM --> S4["4-8 steps<br/>SDXL DMD2, Z-Image-Turbo"]
```

| Method | Idea | Steps | Examples | Trade-off |
|--------|------|-------|----------|-----------|
| Guidance distillation | Student reproduces the CFG output in one pass, with guidance scale as an input | Unchanged (halves passes) | FLUX.1 [dev] | Negative prompts need extra techniques |
| Consistency distillation | Student maps any point on a trajectory to its endpoint | 4–8 | LCM-LoRA, TCD | Softer detail; ships as a LoRA |
| Adversarial distillation | Discriminator loss keeps few-step outputs sharp | 1–4 | SDXL-Turbo (ADD), SD3-Turbo and SD3.5 Large Turbo (LADD), FLUX.1 [schnell] | Lower diversity; CFG must stay near 1 |
| Progressive adversarial distillation | Step count halved in stages with an adversarial loss | 2–8 | SDXL-Lightning, Hyper-SD | LoRA or full checkpoint; per-step-count variants |
| Distribution matching (DMD2 and variants) | Student's output distribution is matched to the teacher's through score differences, plus a GAN loss | 1–8 | SDXL DMD2, Z-Image-Turbo (Decoupled-DMD) | Among the best quality-per-step today |
| Size and step distillation | Smaller student distilled from a large flow model | 4 | FLUX.2 [klein] | Smaller model, lower ceiling |

Most of these ship both as full checkpoints and as LoRAs that retrofit an existing fine-tune. Use the sampler, scheduler, and CFG listed on the distilled model's card. They are usually `euler` or LCM, few steps, and CFG between 1 and 2, and defaults tuned for a 30-step model give poor results.

### Flow matching

SD3, FLUX, Qwen-Image, and Z-Image are trained with **flow matching** (rectified flow). With $\mathbf{x}_0$ noise and $\mathbf{x}_1$ data, the model learns a velocity field along the straight-line interpolant:

$$\mathbf{x}_t = (1-t)\,\mathbf{x}_0 + t\,\mathbf{x}_1, \qquad \mathcal{L} = \mathbb{E}_{t,\mathbf{x}_0,\mathbf{x}_1}\Big[\big\lVert \mathbf{v}_\theta(\mathbf{x}_t, t) - (\mathbf{x}_1 - \mathbf{x}_0)\big\rVert^2\Big]$$

Libraries differ in the direction of $t$. Diffusers and the SD3 paper put noise at $t = 1$, so check the convention before reusing code. SD3 found that sampling $t$ from a **logit-normal** distribution, which concentrates training on intermediate noise levels, works better than uniform sampling.

```python
import torch
import torch.nn.functional as F

def flow_matching_loss(model, x_data, cond):
    """Rectified-flow training loss; noise at t=0, data at t=1."""
    noise = torch.randn_like(x_data)
    t = torch.sigmoid(torch.randn(x_data.shape[0], device=x_data.device))  # logit-normal
    t_b = t.view(-1, *([1] * (x_data.dim() - 1)))                          # broadcastable
    x_t = (1 - t_b) * noise + t_b * x_data
    return F.mse_loss(model(x_t, t, cond), x_data - noise)

@torch.no_grad()
def sample_euler(model, shape, cond, steps=28, device="cuda"):
    """Integrate dx/dt = v(x, t) from noise (t=0) to data (t=1)."""
    x = torch.randn(shape, device=device)
    ts = torch.linspace(0, 1, steps + 1, device=device)
    for t0, t1 in zip(ts[:-1], ts[1:]):
        x = x + (t1 - t0) * model(x, t0.expand(shape[0]), cond)
    return x
```

Each training pair is joined by a straight line, but the learned sampling paths still bend. Many lines from different pairs cross at the same point, and the model can only output their average velocity there. Early on, that average points at the middle of the data; only later does a sample commit to one outcome. That is why flow models still use about 20–30 steps, and why reflow (retraining on the model's own noise–image pairs, whose lines no longer cross) or distillation is needed to reach 1–4.

## Multi-Stage Workflows

The strongest results rarely come from one pass. Multi-stage pipelines establish composition at native resolution, then add resolution and detail in controlled increments. Each later pass uses a lower denoise so that it refines the image rather than redrawing it.

```mermaid
flowchart LR
    Base["Base pass<br/>native res, denoise 1.0"] --> Up["Upscale 1.5-2x<br/>(model or latent)"]
    Up --> Ref["Refine pass<br/>denoise 0.3-0.5"]
    Ref --> Det["Detailer<br/>detect face / hands"]
    Det --> Crop["Crop, upscale,<br/>re-sample at 0.3-0.45"]
    Crop --> Comp["Composite back<br/>with feathered mask"]
    Comp --> Final["Final image"]
```

### Progressive upscaling

| Stage | Resolution | Denoise | Purpose |
|-------|-----------|---------|---------|
| Base | Native (about 1 MP) | 1.0 | Composition |
| Upscale 1 | ~1.5× | 0.4–0.5 | Structure and coherence at the new scale |
| Upscale 2 (tiled) | ~2× | 0.25–0.35 | Fine detail |
| Final (optional) | Target | 0.15–0.25 | Polish without redrawing |

<figure class="fig fig--wide">
<svg viewBox="0 0 720 306" role="img" aria-label="Canvas sizes of three upscaling stages to scale, and the denoiser work each one costs">
<rect class="w3" x="30" y="40.0" width="230.0" height="230.0"/>
  <path class="edge dash" d="M106.7 40V270M30 116.7H260"/>
  <path class="edge dash" d="M183.3 40V270M30 193.3H260"/>
  <rect class="w2" x="30" y="155.0" width="115.0" height="115.0"/>
  <rect class="w1" x="30" y="193.3" width="76.7" height="76.7"/>
  <text x="68" y="236" text-anchor="middle">1024</text>
  <text x="120" y="172" text-anchor="middle">1536</text>
  <text x="200" y="66" text-anchor="middle">3072</text>
  <text class="t2" x="145" y="292" text-anchor="middle">canvas sizes to scale, 1024 px tiles dashed</text>
  <text class="th" x="330" y="36">Denoiser work, base pass = 1</text>
  <text x="330" y="70">Base</text>
  <text class="t2" x="700" y="70" text-anchor="end">30 steps × 1.0 MP</text>
  <rect class="w1" x="330" y="80" width="110.0" height="22"/>
  <text x="448" y="96">1.0</text>
  <text x="330" y="142">Refine 1.5×</text>
  <text class="t2" x="700" y="142" text-anchor="end">13.5 steps × 2.4 MP</text>
  <rect class="w2" x="330" y="152" width="111.4" height="22"/>
  <text x="449.375" y="168">1.0</text>
  <text x="330" y="214">Tiled refine 2×</text>
  <text class="t2" x="700" y="214" text-anchor="end">9 steps × 9.4 MP</text>
  <rect class="w3" x="330" y="224" width="297.0" height="22"/>
  <text x="635" y="240">2.7</text>
</svg>
<figcaption>A three-stage upscale from 1024 to 3072 px at 30 nominal steps with denoise 1.0, 0.45 and 0.3. Work is counted as steps × pixels, which ignores tile overlap and so understates the last stage. That stage still costs more than the other two together.</figcaption>
</figure>

This is why the last pass is the one worth caching, quantizing or shortening, and why it pays to reject bad compositions after the base pass, before spending four fifths of the budget on them.

Beyond about 2 MP, sample in overlapping tiles (Ultimate SD Upscale, or tiled-diffusion nodes), optionally with a Tile ControlNet so that each tile stays faithful to the low-resolution image. FLUX.2 and Qwen-Image generate natively at higher resolutions than the U-Net models, so they need fewer stages. Dedicated restoration upscalers (SUPIR, SeedVR2) are an alternative when the goal is fidelity rather than added detail.

### Detailers

A detailer finds a region with a detector (a YOLO face or hand model, or a segmentation model such as SAM 2), crops it with padding, upscales the crop so the model works at its native resolution, re-samples it at low denoise, and pastes it back with a feathered mask. ComfyUI's Impact Pack *FaceDetailer* and Forge's ADetailer implement this pattern. It fixes small faces and hands far more cheaply than regenerating the whole image.

### Editing models as a stage

[Instruction editors](inpainting-editing.html#instruction-based-editing) such as FLUX.2 and Qwen-Image-Edit can now replace several classic stages: changing an outfit, relighting, removing an object, or keeping a character consistent across shots. They take the image plus a text instruction and need no mask. When the untouched area must stay pixel-exact, finish with a masked paste or use [differential diffusion](inpainting-editing.html#differential-diffusion). Changing a real person's appearance or setting [needs their consent](inpainting-editing.html#editing-images-of-real-people) at any stage of a pipeline, including automatic face detailers that redraw identity as a side effect.

### Style mixing

To combine the character of several models, the options, from most to least controllable, are: one base model with stacked style LoRAs at reduced strengths; a merged checkpoint (a fixed weighted blend of models *of the same architecture*); and switching checkpoints between passes, for example composing with one model and refining with another at low denoise. Averaging latents across different model families does not work, because their latent spaces differ.

## Performance and Memory

When resolution, batch size, or model size exceeds the GPU, there are three kinds of lever: make each forward pass cheaper, skip redundant computation, or trade speed for memory. The [Optimization](optimization-guide.html) page covers the underlying numerics.

### Faster forward passes

| Technique | Effect | Notes |
|-----------|--------|-------|
| PyTorch SDPA / FlashAttention | Fused, memory-efficient attention | Default in current PyTorch, ComfyUI, and diffusers; xFormers is no longer needed |
| **SageAttention** (2 and 3) | 8-bit (and on Blackwell GPUs, FP4) attention kernels | ComfyUI `--use-sage-attention`; large gains on video and high-resolution work, small quality cost |
| `torch.compile` | Fuses operations into optimized kernels | Warm-up compile on first run; recompiles when shapes change |
| fp8 weights | Halves memory versus bf16 with little quality loss | Native fp8 compute on Ada, Hopper, and Blackwell GPUs; ComfyUI `--fast` enables fp8 matrix multiplication |
| **SVDQuant / Nunchaku** | 4-bit weights *and* activations, with a low-rank branch that absorbs outliers | About 3.5× less memory than the original FLUX.1 and about 3× faster than a 4-bit weight-only baseline, as reported in [the paper](https://arxiv.org/abs/2411.05007); community ComfyUI nodes for FLUX, Qwen-Image, and others |
| NVFP4 | Hardware 4-bit floating point on Blackwell (RTX 50-series, B200) | Official NVFP4 checkpoints exist for FLUX.2 [klein] and other models |
| Token merging (ToMe) | Merges redundant tokens before attention | Mainly SD 1.5 and SDXL; less useful on DiTs |

### Skipping redundant computation

Adjacent sampling steps produce very similar intermediate features. **Step caching** methods reuse them. TeaCache (CVPR 2025) estimates from the timestep-modulated input how much the output will change and skips the transformer when the change is small. First-block caching compares the first block's residual between steps for the same purpose. The threshold trades speed against fine detail. Caching pays off most in video models and long schedules, and hardly at all in 4-step models, whose steps differ too much to reuse.

### Fitting in memory

- **Offloading.** ComfyUI loads and unloads models automatically, and `--lowvram` or `--novram` force weights to stream from system RAM. diffusers offers `enable_model_cpu_offload()` and sequential offload. Both are slower but let 20–30B models run on 12–16 GB cards.
- **GGUF quantization** (Q8 down to Q4 and below) through the ComfyUI-GGUF nodes. Q8 is nearly lossless; Q4 visibly degrades fine detail.
- **Tiled VAE decode.** The VAE decode of a large image can use more memory than the denoiser. Use `VAE Decode (Tiled)`, whose peak memory scales with tile size.
- **Text-encoder placement.** A 7–24B text encoder can run on the CPU or in fp8, or be unloaded after encoding, because it runs only once per prompt.
- **Gradient checkpointing** matters only for training (see [LoRA Training](lora-training.html)).

## Advanced ControlNet Use

These patterns extend the basics covered in the [ControlNet guide](controlnet.html).

- **Control windowing.** Apply structure strongly early and release it before the final steps (`start_percent` and `end_percent` on *Apply ControlNet*). Late steps then add detail that the control map never specified, which avoids the "traced" look.
- **Union and multi-condition models.** Single ControlNets that accept several control types (for example the Union models for SDXL and FLUX) replace a stack of per-type models, which saves VRAM.
- **Reference instead of control.** For identity and style, reference-image conditioning (IP-Adapter, FLUX Redux, or the reference inputs of FLUX.2 and Qwen-Image-Edit) often beats structural ControlNets.
- **Temporal consistency.** Per-frame control maps flicker because each is estimated independently. For video, use a video model with native control inputs (Wan VACE, for example) rather than image ControlNets applied frame by frame.

## Automation and Experiment Design

Once a workflow works, run it reproducibly and at scale through ComfyUI's HTTP and WebSocket API. The [ComfyUI guide](comfyui-guide.html#automation-with-the-api) shows the request format.

- **Parameter sweeps.** Load an API-format workflow, patch the fields to vary (seed, CFG, LoRA strength, shift), queue each variant, and store the patched values with each output. ComfyUI also embeds the full workflow in each PNG's metadata.
- **Change one variable at a time.** Hold seeds fixed and vary a single axis. Lay the results out as an XY grid, so each difference has a single known cause.
- **Real-time loops.** Keep the model resident, cache text encodings for repeated prompts, and use a 1–4-step distilled model (FLUX.2 [klein], Z-Image-Turbo, SDXL with DMD2 or Lightning). This combination makes live preview responsive.
- **Profile before optimizing.** Measure wall-clock time and peak VRAM per stage, including model load, text encoding, sampling, and VAE decode. The bottleneck is often not the sampler.

## See also

- [Diffusion Fundamentals](stable-diffusion-fundamentals.html): samplers, CFG and flow matching from the start
- [Inpainting & Editing](inpainting-editing.html): masks, differential diffusion and instruction editors
- [Optimization](optimization-guide.html): precision, quantization and inference speed
- [ComfyUI](comfyui-guide.html): building the workflows described here
