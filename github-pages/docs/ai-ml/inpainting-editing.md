---
layout: docs
title: "AI/ML: Inpainting & Image Editing"
description: "How diffusion models change an existing image: denoise strength, masks, inpainting, outpainting, instruction editors, and what consent requires."
permalink: /docs/ai-ml/inpainting-editing.html
---

An edit starts from a real image, and most of it should survive. Two questions decide every result: **where** change is allowed, and **how much**. There are two families of tools for answering them.

- **Mask-based editing** (img2img, inpainting, outpainting, differential diffusion) partly re-noises the image and denoises it again. You set both answers explicitly, with a mask and a denoise strength.
- **Instruction-based editing** (Qwen-Image-Edit, FLUX.2, FLUX 3 Image Klein and others) uses a model trained on before/after pairs. You write "make the jacket red" and the model decides both.

## Overview

```mermaid
flowchart TD
    Q{"What do you need to change?"}
    Q -->|"Whole image, lightly<br/>(restyle, polish)"| I2I["img2img"]
    Q -->|"One region<br/>(replace, remove, repair)"| Inp["Inpainting"]
    Q -->|"Canvas beyond the edges"| Out["Outpainting"]
    Q -->|"Graded change, no seam"| DD["Differential diffusion"]
    Q -->|"Semantic change described<br/>in words, no mask"| IE["Instruction editing<br/>(Qwen-Image-Edit, FLUX.2)"]
    I2I & Inp & Out & DD & IE --> CN["Optional: ControlNet<br/>to lock structure"]
```

| Technique | What changes | Source of new content | Typical use |
|-----------|--------------|-----------------------|-------------|
| img2img | Whole image, by a set amount | The re-noised original | Restyle, refine, sketch-to-render |
| Inpainting | Masked region only | Model, conditioned on the surroundings | Replace, remove, or repair an object |
| Outpainting | New canvas past the borders | Model, conditioned on the existing edge | Extend a scene, change aspect ratio |
| Differential diffusion | Every pixel, by a per-pixel amount | Per-pixel re-noise level | Feathered, seamless partial edits |
| Instruction editing | Whatever the instruction implies | Edit model reading the image as context | Attribute, object, text, style, and pose edits without masks |
| Regional prompting | New generation, prompt split by region | Per-region conditioning | Several subjects in one frame without concept bleed |

Regional prompting (attention masking, GLIGEN boxes, composable `AND` prompts) shapes a *new* generation rather than editing an existing one. It is covered in [Advanced Techniques](advanced-techniques.html#regional-and-layout-control).

## Editing Images of Real People

Every technique on this page works on photographs of people, and none of them can tell whether the person agreed. That part is yours.

- **Get consent for the edit, not only the photo.** Permission to take or publish a picture does not cover changing the person's body, clothing, words, company or surroundings. Show them the result before it is published.
- **Never make sexual or intimate images of a real person without their explicit consent, and never of a minor under any circumstances.** This includes "undressing" edits. In the US, the [TAKE IT DOWN Act](https://www.ftc.gov/business-guidance/resources/complying-take-it-down-act) criminalizes publishing such images, AI-made ones included, and since 19 May 2026 obliges platforms to remove them within 48 hours of a valid request. In the EU, [Regulation 2026/1744](https://eur-lex.europa.eu/eli/reg/2026/1744/oj/eng) added AI systems that generate them to the AI Act's prohibited practices, applying since 2 December 2026.
- **Do not deceive.** An edit that puts a person somewhere they were not, or has them do something they did not do, is a deepfake even when it is well meant. The EU AI Act has required deployers to disclose deepfakes since 2 August 2026. Label the image visibly and keep provenance metadata such as C2PA intact instead of stripping it.
- **Restoration and retouching count too.** Diffusion invents plausible detail; it does not recover it. A face "enhanced" from a blurry photo is a guess at someone, and must never be used to identify a person.
- **Mind where the photo goes.** A hosted editor receives the picture. For photos of clients, patients or children, use a local model or a service whose terms you have checked.

Laws differ by country and are changing quickly; these examples are as of December 2026. The same consent rule applies to [training a likeness LoRA](lora-training.html#consent-and-likeness).

## Denoise Strength

Every mask-based technique is the same three operations: encode the image to latents with the VAE, add a controlled amount of noise (optionally only inside a mask), then denoise under a possibly new prompt and decode.

Denoise strength $d \in [0, 1]$ (also *denoising strength*) sets the noise level the edit starts from. That level caps how far the result can move from the original. At $d = 0$ nothing changes. At $d = 1$ the input is fully replaced by noise, so the run is plain generation, though some tools still use the image's size and seed.

### What denoise does to the latent

Every diffusion sampler walks a noise schedule from high noise to none. An edit skips the top of the schedule and injects the encoded image $\mathbf{z}_0$ partway down, at the level that corresponds to $d$. The general form is:

$$\mathbf{z}_{\text{start}} = a(t_d)\,\mathbf{z}_0 + b(t_d)\,\boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$

The coefficients depend on the model family:

| Formulation | Models | $a(t)$ | $b(t)$ |
|-------------|--------|--------|--------|
| Variance-preserving (DDPM) | SD 1.5, SDXL | $\sqrt{\bar{\alpha}_t}$ | $\sqrt{1 - \bar{\alpha}_t}$ |
| Variance-exploding (k-diffusion / EDM samplers) | SD 1.5, SDXL as run by A1111 and ComfyUI | $1$ | $\sigma_t$ |
| Rectified flow | SD3, FLUX, Qwen-Image | $1 - t$ | $t$ |

For rectified-flow models the mapping is direct. Before any schedule shift, denoise $d$ starts sampling at $t = d$, and the starting latent is a straight interpolation:

$$\mathbf{z}_{\text{start}} = (1 - d)\,\mathbf{z}_0 + d\,\boldsymbol{\epsilon}$$

Real schedules then bend that mapping. Models sampled with a [timestep shift](advanced-techniques.html#samplers-and-noise-schedules) $s$ start at $t = \dfrac{s\,d}{1 + (s-1)\,d}$, which is much noisier. This is why a denoise value that worked on one model or scheduler can be far too strong or too weak on another.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 370" role="img" aria-label="Noise share of the starting latent against nominal denoise strength for four model and schedule combinations">
<path class="grid" d="M60 304.0H660"/>
  <text class="t2" x="53" y="308" text-anchor="end">0%</text>
  <path class="grid" d="M60 236.5H660"/>
  <text class="t2" x="53" y="240.5" text-anchor="end">25%</text>
  <path class="grid" d="M60 169.0H660"/>
  <text class="t2" x="53" y="173" text-anchor="end">50%</text>
  <path class="grid" d="M60 101.5H660"/>
  <text class="t2" x="53" y="105.5" text-anchor="end">75%</text>
  <path class="grid" d="M60 34.0H660"/>
  <text class="t2" x="53" y="38" text-anchor="end">100%</text>
  <text class="t2" x="60" y="322" text-anchor="middle">0</text>
  <text class="t2" x="180" y="322" text-anchor="middle">0.2</text>
  <text class="t2" x="300" y="322" text-anchor="middle">0.4</text>
  <text class="t2" x="420" y="322" text-anchor="middle">0.6</text>
  <text class="t2" x="540" y="322" text-anchor="middle">0.8</text>
  <text class="t2" x="660" y="322" text-anchor="middle">1</text>
  <path class="axis" d="M60 34V304H660"/>
  <text class="t2" x="360" y="342" text-anchor="middle">nominal denoise strength</text>
  <text class="t2" x="28" y="22">noise share of the starting latent</text>
  <path class="s1" d="M60.0 304.0L70.0 290.3L80.0 277.5L90.0 265.5L100.0 254.3L110.0 243.8L120.0 233.9L130.0 224.5L140.0 215.7L150.0 207.4L160.0 199.5L170.0 192.0L180.0 184.9L190.0 178.1L200.0 171.7L210.0 165.5L220.0 159.7L230.0 154.1L240.0 148.7L250.0 143.6L260.0 138.7L270.0 134.0L280.0 129.5L290.0 125.1L300.0 120.9L310.0 116.9L320.0 113.1L330.0 109.3L340.0 105.7L350.0 102.3L360.0 98.9L370.0 95.7L380.0 92.6L390.0 89.6L400.0 86.6L410.0 83.8L420.0 81.1L430.0 78.4L440.0 75.8L450.0 73.3L460.0 70.9L470.0 68.5L480.0 66.3L490.0 64.0L500.0 61.9L510.0 59.8L520.0 57.7L530.0 55.7L540.0 53.8L550.0 51.9L560.0 50.1L570.0 48.3L580.0 46.5L590.0 44.8L600.0 43.2L610.0 41.6L620.0 40.0L630.0 38.4L640.0 36.9L650.0 35.4L660.0 34.0"/>
  <path class="s2" d="M60.0 296.3L70.0 273.8L80.0 262.8L90.0 254.3L100.0 247.2L110.0 240.8L120.0 234.9L130.0 229.5L140.0 224.4L150.0 219.5L160.0 214.8L170.0 210.2L180.0 205.8L190.0 201.6L200.0 197.4L210.0 193.3L220.0 189.3L230.0 185.3L240.0 181.4L250.0 177.5L260.0 173.7L270.0 170.0L280.0 166.2L290.0 162.5L300.0 158.8L310.0 155.2L320.0 151.6L330.0 147.9L340.0 144.4L350.0 140.8L360.0 137.2L370.0 133.7L380.0 130.2L390.0 126.7L400.0 123.2L410.0 119.8L420.0 116.3L430.0 112.9L440.0 109.5L450.0 106.2L460.0 102.9L470.0 99.6L480.0 96.4L490.0 93.3L500.0 90.1L510.0 87.1L520.0 84.1L530.0 81.2L540.0 78.3L550.0 75.5L560.0 72.9L570.0 70.3L580.0 67.7L590.0 65.3L600.0 63.0L610.0 60.8L620.0 58.7L630.0 56.7L640.0 54.8L650.0 53.0L660.0 51.3"/>
  <path class="s3" d="M60.0 304.0L70.0 299.5L80.0 295.0L90.0 290.5L100.0 286.0L110.0 281.5L120.0 277.0L130.0 272.5L140.0 268.0L150.0 263.5L160.0 259.0L170.0 254.5L180.0 250.0L190.0 245.5L200.0 241.0L210.0 236.5L220.0 232.0L230.0 227.5L240.0 223.0L250.0 218.5L260.0 214.0L270.0 209.5L280.0 205.0L290.0 200.5L300.0 196.0L310.0 191.5L320.0 187.0L330.0 182.5L340.0 178.0L350.0 173.5L360.0 169.0L370.0 164.5L380.0 160.0L390.0 155.5L400.0 151.0L410.0 146.5L420.0 142.0L430.0 137.5L440.0 133.0L450.0 128.5L460.0 124.0L470.0 119.5L480.0 115.0L490.0 110.5L500.0 106.0L510.0 101.5L520.0 97.0L530.0 92.5L540.0 88.0L550.0 83.5L560.0 79.0L570.0 74.5L580.0 70.0L590.0 65.5L600.0 61.0L610.0 56.5L620.0 52.0L630.0 47.5L640.0 43.0L650.0 38.5L660.0 34.0"/>
  <path class="s4 dash" d="M60.0 296.3L70.0 295.0L80.0 293.5L90.0 291.8L100.0 289.9L110.0 287.7L120.0 285.3L130.0 282.6L140.0 279.7L150.0 276.4L160.0 272.9L170.0 269.0L180.0 264.8L190.0 260.3L200.0 255.5L210.0 250.4L220.0 244.9L230.0 239.2L240.0 233.2L250.0 227.0L260.0 220.6L270.0 214.0L280.0 207.3L290.0 200.4L300.0 193.5L310.0 186.6L320.0 179.7L330.0 172.8L340.0 166.0L350.0 159.3L360.0 152.7L370.0 146.3L380.0 140.1L390.0 134.2L400.0 128.4L410.0 122.8L420.0 117.5L430.0 112.5L440.0 107.7L450.0 103.1L460.0 98.8L470.0 94.7L480.0 90.8L490.0 87.2L500.0 83.8L510.0 80.6L520.0 77.6L530.0 74.8L540.0 72.1L550.0 69.7L560.0 67.4L570.0 65.2L580.0 63.2L590.0 61.3L600.0 59.6L610.0 57.9L620.0 56.4L630.0 55.0L640.0 53.7L650.0 52.4L660.0 51.3"/>
  <path class="edge dash" d="M360.0 34V304.0"/>
  <text class="t2" x="650" y="185.2" text-anchor="end">at 0.5</text>
  <circle class="f1" cx="360.0" cy="98.9" r="4.5"/>
  <path class="s1" d="M398 201.8h26"/>
  <text x="432" y="206.8">FLUX.1 at 1 MP, shift 3.16</text>
  <text class="th" x="650" y="206.8" text-anchor="end">76%</text>
  <circle class="f2" cx="360.0" cy="137.2" r="4.5"/>
  <path class="s2" d="M398 223.8h26"/>
  <text x="432" y="228.8">SDXL, uniform steps</text>
  <text class="th" x="650" y="228.8" text-anchor="end">62%</text>
  <circle class="f4" cx="360.0" cy="152.7" r="4.5"/>
  <path class="s4 dash" d="M398 245.8h26"/>
  <text x="432" y="250.8">SDXL, Karras</text>
  <text class="th" x="650" y="250.8" text-anchor="end">56%</text>
  <circle class="f3" cx="360.0" cy="169.0" r="4.5"/>
  <path class="s3" d="M398 267.8h26"/>
  <text x="432" y="272.8">flow model, no shift</text>
  <text class="th" x="650" y="272.8" text-anchor="end">50%</text>
</svg>
<figcaption>The same number means different things. Curves show the noise share $b/(a+b)$ of the starting latent, computed from each schedule. At a nominal 0.5, FLUX.1 with its usual shift at 1 megapixel starts from 76% noise, SDXL from 62% with uniform steps and 56% with Karras spacing.</figcaption>
</figure>

### What a given strength can change

Noise erases fine differences before coarse ones. At a low starting level the noised image is still unmistakably closest to the original, so the denoiser returns to it. As the level rises, first the detail and then the layout becomes ambiguous, and the model is free to choose again.

{% include lab.html id="denoise-strength" title="How far can an edit travel?" caption="Nine circles stand for nine possible images: three layouts, each with three variants of detail. Every edit starts at the ringed source, is noised, and follows the exact denoising path back. Detail is lost well before layout. Set the prompt to ask for another layout and notice that at low strength it is simply ignored, which is the ghosting problem in miniature." %}

**Step count depends on the tool.** By default A1111 and Forge run about $d \cdot N$ of the requested $N$ steps, so a low denoise is also faster. ComfyUI's KSampler builds a schedule of $\lfloor N / d \rfloor$ steps and runs the last $N$, so it always runs the number you asked for, spread over the shorter noise range.

### Choosing a value

These ranges suit SDXL-class models with uniform spacing. Shift them down for shifted flow models and up for Karras schedules, following the curves above.

| Denoise | Effect | Use for |
|---------|--------|---------|
| 0.10 – 0.25 | Texture, grain, micro-detail | Detail passes, upscale refinement, seam harmonizing |
| 0.30 – 0.45 | Shapes refined; composition and identity kept | Repairs, cleanup of a rough base |
| 0.50 – 0.65 | Clear restyle; layout kept | Style transfer, material and color swaps |
| 0.70 – 0.85 | Content reimagined; broad layout kept | Inpainted replacements, sketch-to-image |
| 0.90 – 1.00 | Near-total replacement | Full inpaint of a region, especially with dedicated inpaint models |

The two common mistakes are opposites. Too high a value changes things that should have stayed, such as a whole face redrawn when only an eye needed fixing. Too low a value lets the old content survive, and a removed object ghosts back. With a fixed seed, sweep denoise in steps of 0.1 and keep the lowest value that achieves the change.

### img2img

img2img re-noises the whole image with no mask and denoises under a new or refined prompt. Denoise strength alone decides what survives. Common patterns:

| Pattern | Denoise | Approach |
|---------|---------|----------|
| Polish | 0.2–0.4 | Same prompt; clean up a rough base or upscaled image |
| Restyle | 0.45–0.65 | New style prompt; composition and subject survive |
| Reinterpret | 0.7–0.85 | Substantially new prompt; only broad layout survives |
| Sketch to render | 0.75–0.9 | Rough sketch or color block-in as input; the prompt describes the finished subject |

**Iterative refinement** runs img2img several times at low denoise and nudges the prompt each pass. This steers toward a target without one high-denoise jump that loses the composition. It is the manual version of the multi-stage upscaling pipeline in [Advanced Techniques](advanced-techniques.html).

For sketches, a high denoise alone keeps color placement but not linework. Add a Scribble or Lineart ControlNet (see [ControlNet-Guided Edits](#controlnet-guided-edits)) when the lines themselves must hold.

## Masks

A mask is a single-channel image. White means regenerate, black means keep, and gray means partial change, which only differential diffusion honors. The mask often decides the quality of an inpaint before sampling starts.

### Mask guidelines

- **Cover all of it.** A mask that clips an object leaves a sliver the model tries to explain, often by regrowing the object. Include shadows, reflections, and contact points.
- **Feather the edge.** A hard binary boundary leaves a visible seam. A few pixels of blur (*mask blur* or *feather*) let the two regions blend.
- **Grow before feathering.** Dilate the mask a few pixels first (ComfyUI `GrowMask`, or `grow_mask_by` on the inpaint-encode node) so the blur ramp lands outside the object, not inside it.
- **Give the model context and pixels.** A tiny mask gives the model little to work with. Crop around it and inpaint at native resolution (see [Crop-and-stitch](#crop-and-stitch)).
- **Size the mask to the edit.** Removal wants a snug mask with generous feather. Replacement wants a looser mask so the new object can have a different silhouette.

### Feathering

If $m(x, y) \in [0, 1]$ is the blurred mask, compositing regenerated pixels over the original is a per-pixel linear blend:

$$I_{\text{out}} = m\,I_{\text{new}} + (1 - m)\,I_{\text{orig}}$$

A Gaussian-blurred mask gives $m$ a soft ramp, so the seam fades over several pixels. Blurring alone puts the middle of that ramp on the object's outline, which is why the mask has to grow first.

<figure class="fig">
<svg viewBox="0 0 720 320" role="img" aria-label="Mask value across an object's edge for a mask that is only blurred and one that is grown first">
<rect class="box" x="60.0" y="34" width="300.0" height="220"/>
  <path class="grid" d="M60 254.0H660"/>
  <text class="t2" x="53" y="258" text-anchor="end">0</text>
  <path class="grid" d="M60 144.0H660"/>
  <text class="t2" x="53" y="148" text-anchor="end">0.5</text>
  <path class="grid" d="M60 34.0H660"/>
  <text class="t2" x="53" y="38" text-anchor="end">1</text>
  <text class="t2" x="60" y="272" text-anchor="middle">-30</text>
  <text class="t2" x="160" y="272" text-anchor="middle">-20</text>
  <text class="t2" x="260" y="272" text-anchor="middle">-10</text>
  <text class="t2" x="360" y="272" text-anchor="middle">0</text>
  <text class="t2" x="460" y="272" text-anchor="middle">10</text>
  <text class="t2" x="560" y="272" text-anchor="middle">20</text>
  <text class="t2" x="660" y="272" text-anchor="middle">30</text>
  <path class="axis" d="M60 34V254H660"/>
  <text class="t2" x="360" y="292" text-anchor="middle">distance from the object's edge (px)</text>
  <text class="t2" x="28" y="22">mask value (share of new pixels)</text>
  <path class="s2 dash" d="M60.0 34.0L65.0 34.0L70.0 34.0L75.0 34.0L80.0 34.0L85.0 34.0L90.0 34.0L95.0 34.0L100.0 34.0L105.0 34.0L110.0 34.0L115.0 34.0L120.0 34.0L125.0 34.0L130.0 34.0L135.0 34.0L140.0 34.0L145.0 34.0L150.0 34.0L155.0 34.0L160.0 34.0L165.0 34.0L170.0 34.0L175.0 34.0L180.0 34.0L185.0 34.0L190.0 34.0L195.0 34.0L200.0 34.0L205.0 34.0L210.0 34.0L215.0 34.0L220.0 34.1L225.0 34.1L230.0 34.1L235.0 34.2L240.0 34.3L245.0 34.4L250.0 34.7L255.0 35.0L260.0 35.4L265.0 35.9L270.0 36.7L275.0 37.7L280.0 39.0L285.0 40.7L290.0 42.8L295.0 45.5L300.0 48.7L305.0 52.6L310.0 57.2L315.0 62.7L320.0 68.9L325.0 76.0L330.0 83.9L335.0 92.5L340.0 101.9L345.0 111.8L350.0 122.3L355.0 133.1L360.0 144.0L365.0 154.9L370.0 165.7L375.0 176.2L380.0 186.1L385.0 195.5L390.0 204.1L395.0 212.0L400.0 219.1L405.0 225.3L410.0 230.8L415.0 235.4L420.0 239.3L425.0 242.5L430.0 245.2L435.0 247.3L440.0 249.0L445.0 250.3L450.0 251.3L455.0 252.1L460.0 252.6L465.0 253.0L470.0 253.3L475.0 253.6L480.0 253.7L485.0 253.8L490.0 253.9L495.0 253.9L500.0 253.9L505.0 254.0L510.0 254.0L515.0 254.0L520.0 254.0L525.0 254.0L530.0 254.0L535.0 254.0L540.0 254.0L545.0 254.0L550.0 254.0L555.0 254.0L560.0 254.0L565.0 254.0L570.0 254.0L575.0 254.0L580.0 254.0L585.0 254.0L590.0 254.0L595.0 254.0L600.0 254.0L605.0 254.0L610.0 254.0L615.0 254.0L620.0 254.0L625.0 254.0L630.0 254.0L635.0 254.0L640.0 254.0L645.0 254.0L650.0 254.0L655.0 254.0L660.0 254.0"/>
  <path class="s1" d="M60.0 34.0L65.0 34.0L70.0 34.0L75.0 34.0L80.0 34.0L85.0 34.0L90.0 34.0L95.0 34.0L100.0 34.0L105.0 34.0L110.0 34.0L115.0 34.0L120.0 34.0L125.0 34.0L130.0 34.0L135.0 34.0L140.0 34.0L145.0 34.0L150.0 34.0L155.0 34.0L160.0 34.0L165.0 34.0L170.0 34.0L175.0 34.0L180.0 34.0L185.0 34.0L190.0 34.0L195.0 34.0L200.0 34.0L205.0 34.0L210.0 34.0L215.0 34.0L220.0 34.0L225.0 34.0L230.0 34.0L235.0 34.0L240.0 34.0L245.0 34.0L250.0 34.0L255.0 34.0L260.0 34.0L265.0 34.0L270.0 34.0L275.0 34.0L280.0 34.0L285.0 34.0L290.0 34.0L295.0 34.0L300.0 34.0L305.0 34.0L310.0 34.0L315.0 34.0L320.0 34.1L325.0 34.1L330.0 34.1L335.0 34.2L340.0 34.3L345.0 34.4L350.0 34.7L355.0 35.0L360.0 35.4L365.0 35.9L370.0 36.7L375.0 37.7L380.0 39.0L385.0 40.7L390.0 42.8L395.0 45.5L400.0 48.7L405.0 52.6L410.0 57.2L415.0 62.7L420.0 68.9L425.0 76.0L430.0 83.9L435.0 92.5L440.0 101.9L445.0 111.8L450.0 122.3L455.0 133.1L460.0 144.0L465.0 154.9L470.0 165.7L475.0 176.2L480.0 186.1L485.0 195.5L490.0 204.1L495.0 212.0L500.0 219.1L505.0 225.3L510.0 230.8L515.0 235.4L520.0 239.3L525.0 242.5L530.0 245.2L535.0 247.3L540.0 249.0L545.0 250.3L550.0 251.3L555.0 252.1L560.0 252.6L565.0 253.0L570.0 253.3L575.0 253.6L580.0 253.7L585.0 253.8L590.0 253.9L595.0 253.9L600.0 253.9L605.0 254.0L610.0 254.0L615.0 254.0L620.0 254.0L625.0 254.0L630.0 254.0L635.0 254.0L640.0 254.0L645.0 254.0L650.0 254.0L655.0 254.0L660.0 254.0"/>
  <text class="t2" x="210" y="144" text-anchor="middle">old object</text>
  <text x="470" y="95.6">grow 10, then blur</text>
  <text x="405" y="188">blur only</text>
  <circle class="f2" cx="360.0" cy="144.0" r="5"/>
  <circle class="f1" cx="360.0" cy="35.4" r="5"/>
</svg>
<figcaption>A blur of $\sigma = 4$ px on a tight mask leaves the composite 50% old object at its edge, which shows as a halo. Growing the mask by 10 px first moves the ramp outside: the edge itself is then 99% new.</figcaption>
</figure>

The grow distance should be at least twice the blur $\sigma$.

```python
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter

def prepare_mask(mask: np.ndarray, grow_px: int = 10, blur_sigma: float = 4.0) -> np.ndarray:
    """Grow then feather a binary mask (1 = regenerate, 0 = keep)."""
    grown = binary_dilation(mask > 0.5, iterations=grow_px)
    soft = gaussian_filter(grown.astype(np.float32), sigma=blur_sigma)
    return np.clip(soft, 0.0, 1.0)

def composite(orig: np.ndarray, generated: np.ndarray, soft_mask: np.ndarray) -> np.ndarray:
    """Per-pixel linear blend of float images in [0, 1], shape (H, W, C)."""
    m = soft_mask[..., None]
    return m * generated + (1.0 - m) * orig
```

### Mask sources

| Source | How it works | Best for |
|--------|--------------|----------|
| Brush | Paint in the tool's canvas | Quick one-off edits |
| SAM 2 (2024) | Click or box prompt gives a precise mask; tracks through video | Selecting one object cleanly |
| SAM 3 (Nov 2025) | Text or exemplar prompt ("red car") gives masks for *every* matching instance | Batch masking by concept, no clicking |
| Detectors (YOLO, face/hand models) | Auto-detect faces, hands, people | ADetailer-style automatic face and hand repair |
| Text-grounded detection | Grounding DINO, Florence-2: text to box, then SAM refines the mask | Pipelines that describe the target in words |
| Luminance / color key | Threshold on brightness or hue | Sky replacement, background keys |
| Alpha channel | Reuse existing transparency | Layered asset compositing |

In ComfyUI the Impact Pack and similar node packs chain detectors and SAM into the editing graph, so a "fix every face" pass needs no manual masking.

## Inpainting

Inpainting regenerates the masked region while conditioning on the unmasked surroundings, so new content matches the scene's lighting, perspective, and style.

### How it works

The simplest method works with any checkpoint and is sometimes called *latent blending*. At every sampling step, the latent outside the mask is overwritten with the original latent, re-noised to that step's level. Inside the mask the model denoises freely. Because the context is re-imposed at every step, the model always "sees" the surroundings it has to match.

```mermaid
flowchart LR
    Img["Input image"] --> Enc["VAE encode"]
    Enc --> Noise["Add noise at<br/>start level (denoise)"]
    Noise --> Step["Sampler step k"]
    Prompt["Prompt"] --> Step
    Step --> Pin["Outside mask: replace with<br/>original re-noised to level k+1"]
    Mask["Mask"] --> Pin
    Pin -->|"next step"| Step
    Pin -->|"after last step"| Dec["VAE decode"]
    Dec --> Comp["Paste over original<br/>through feathered mask"]
    Mask --> Comp
    Comp --> Out["Edited image"]
```

The final pixel-space paste matters. VAE decoding slightly changes even untouched regions, so good pipelines composite the decoded result back over the original image instead of keeping the decode everywhere.

### Inpainting model types

| Approach | How it conditions | Strengths | Notes |
|----------|-------------------|-----------|-------|
| Base checkpoint + latent mask | Latent blending only | Works with any model or LoRA | Seams and incoherence at high denoise; the model never learned to fill holes |
| Dedicated inpaint checkpoint | Extra UNet input channels for mask and masked image (SD 1.5 inpainting, SDXL inpainting 0.1) | Clean fills at denoise 1.0 | One variant per base model; custom fine-tunes often lack one |
| FLUX.1 Fill [dev] | Mask and masked image concatenated to the transformer's input | Strong inpaint and outpaint for FLUX | Non-commercial dev license |
| ControlNet Inpaint / Fooocus inpaint patch | Side network or patch adds inpaint conditioning to a normal checkpoint | Keeps your favorite checkpoint | Quality depends on the model family |
| BrushNet / PowerPaint | Dual-branch: a separate branch encodes the masked image | Better boundary coherence on SD 1.5 and SDXL | Research-grade node packs |
| LaMa (non-diffusion) | Fast Fourier-convolution inpainter | Very fast, clean object *removal* | Cannot add new content; often used as a pre-fill before a diffusion pass |

For large replacements or removals, use a dedicated inpaint model, FLUX Fill, or an instruction editor. Base-model inpainting is fine for small touch-ups at moderate denoise.

In ComfyUI, **VAE Encode (for Inpainting)** blanks the masked pixels and expects denoise 1.0, which suits dedicated inpaint models. **InpaintModelConditioning** passes the original pixels and so works at any denoise. **Set Latent Noise Mask** is the plain latent-blending route for base checkpoints.

### Crop-and-stitch

A 200 px face in a 2048 px image gets very few latent cells if you inpaint the full canvas. *Inpaint only masked* (A1111 and Forge) and crop-and-stitch nodes (ComfyUI) fix this:

<figure class="fig fig--wide">
<svg viewBox="0 0 720 326" role="img" aria-label="A 200 pixel face in a 2048 pixel canvas, and the same face after its padded crop is upscaled to 1024 pixels">
<rect class="box" x="20" y="44" width="266" height="266"/>
  <rect class="s1 dash" x="161.2" y="103.3" width="42.6" height="42.6"/>
  <rect class="w2" x="169.5" y="111.6" width="26.0" height="26.0"/>
  <text x="20" y="32">Full canvas, 2048 px</text>
  <text x="153.18" y="129.6" text-anchor="end">200 px face</text>
  <text class="t2" x="153" y="250" text-anchor="middle">25 × 25 latent cells</text>
  <text class="t2" x="153" y="268" text-anchor="middle">for the face</text>
  <rect class="s1 dash" x="420" y="44" width="266" height="266"/>
  <rect class="w2" x="471.9" y="95.9" width="162.3" height="162.3"/>
  <text x="420" y="32">Crop upscaled to 1024 px</text>
  <text x="553.12" y="173.12" text-anchor="middle">78 × 78 cells</text>
  <text class="t2" x="553.12" y="191.12" text-anchor="middle">about 10 times as many</text>
  <text class="t2" x="553.12" y="292.24" text-anchor="middle">64 px of context, upscaled</text>
  <path class="edge dash" d="M203.8 103.3L420 44M203.8 145.9L420 310"/>
</svg>
<figcaption>Crop-and-stitch with real numbers, for a VAE that downsamples by 8. The 200 px face plus 64 px of padding makes a 328 px crop; upscaled to 1024 px, the face covers 78 × 78 latent cells instead of 25 × 25.</figcaption>
</figure>

Crop a padded box around the mask, upscale it to the model's native resolution, inpaint, scale it back down, and paste it through the feathered mask. The face is drawn with the detail budget of a portrait instead of a thumbnail.

The padding controls how much context the model sees. With too little, the fill ignores the scene; with too much, the pixel budget goes back to regenerating surroundings.

### Parameters

| Parameter | Effect | Typical value |
|-----------|--------|---------------|
| Denoise | How far the masked region may change | 0.3–0.5 repair; 0.75–1.0 replace (1.0 with inpaint models) |
| Mask blur / feather | Softens the seam | 4–16 px |
| Grow mask | Pushes the seam outside the object | 4–16 px |
| Masked content (A1111) | Starting point: `original`, `fill`, `latent noise`, `latent nothing` | `original` to repair; `fill` or `latent noise` to replace |
| Inpaint area | `whole picture` or `only masked` | `only masked` for small regions |
| Context padding | Surrounding pixels included in the crop | 32–128 px |

### Troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| Old object ghosts back | Denoise too low, or starting from `original` | Raise denoise, switch to `fill` or `latent noise`, or use an inpaint model at 1.0 |
| Visible seam or halo | Hard mask edge, or no pixel-space composite | Grow and feather the mask; composite over the original |
| Fill ignores lighting or perspective | Too little context | Increase padding, or inpaint whole picture |
| Blurry fill in a small region | Region inpainted at its tiny native size | Use only-masked or crop-and-stitch |
| Incoherent large fill | Base checkpoint at high denoise | Use an inpaint model, FLUX Fill, or an instruction editor |
| Color shift in untouched areas | VAE round trip on the whole image | Paste only the masked region back over the original |

## Outpainting

Outpainting extends an image past its borders. Mechanically it is inpainting where the mask is new, empty canvas and the context is the existing edge.

<figure class="fig">
<svg viewBox="0 0 720 320" role="img" aria-label="An image extended to the right: the mask covers the new canvas and a strip of the original">
<rect class="box" x="30" y="44" width="230" height="230"/>
  <rect class="w1" x="246" y="44" width="72" height="230"/>
  <path class="s2 dash" d="M260 34V284"/>
  <text x="135" y="150" text-anchor="middle">original, kept</text>
  <text class="t2" x="260" y="26" text-anchor="middle">old border</text>
  <text class="t2" x="30" y="300">1024 px</text>
  <text x="330" y="110">Mask, tinted: 256 px of new canvas</text>
  <text x="330" y="130">(25%) plus a 64 px overlap strip</text>
  <text class="t2" x="330" y="170">The new canvas is pre-filled with stretched</text>
  <text class="t2" x="330" y="188">or blurred edge color before sampling.</text>
</svg>
<figcaption>One outpainting pass to scale: a 1024 px image extended by 256 px. The mask reaches back across the old border, so the seam falls inside regenerated pixels.</figcaption>
</figure>

- **Extend in steps.** A huge border in one pass anchors on too little context and drifts or repeats. Extend by 25–50% of a dimension per pass.
- **Overlap the seam.** Include a strip of the original inside the mask so the model continues gradients instead of meeting a hard wall.
- **Pre-fill the padding.** Stretched edge pixels, a blurred fill, or a LaMa pre-fill give the sampler plausible colors to start from. A flat gray or black border biases the result toward flat regions.
- **Describe the new area.** The prompt should fit the scene and name what should appear there.
- **Use a fill-trained model.** SDXL inpaint checkpoints, FLUX.1 Fill, and instruction editors ("extend the scene to the left") produce far more coherent borders than base checkpoints.

For large extensions, repeat the pass and move the window along. It pairs with the tiling and multi-stage workflows in [Advanced Techniques](advanced-techniques.html).

## Differential Diffusion

Differential diffusion (Levin and Fried, 2023) replaces the binary mask with a continuous **change map** $s(x, y) \in [0, 1]$ that sets how much each pixel may change. It needs no retraining and works with any diffusion model. ComfyUI ships it as a core node that wraps the model, used together with a grayscale mask.

### Mechanism

The change map is compared with the current noise level. Pixels whose strength is at or above it are free and denoise normally. The rest are overwritten with the original, re-noised to the same level, just as in inpainting. With $t$ running from 1 (noise) to 0 (clean):

$$\text{free}_t(x, y) = \mathbb{1}\left[\, s(x, y) \ge t \,\right]$$

<figure class="fig">
<svg viewBox="0 0 720 326" role="img" aria-label="Change map across an image, dividing noise level into a pinned region above and a free region below">
<path class="w1" d="M60.0 274.0L64.3 274.0L68.6 274.0L72.9 274.0L77.1 274.0L81.4 274.0L85.7 274.0L90.0 274.0L94.3 274.0L98.6 274.0L102.9 274.0L107.1 274.0L111.4 274.0L115.7 274.0L120.0 274.0L124.3 274.0L128.6 274.0L132.9 274.0L137.1 274.0L141.4 274.0L145.7 274.0L150.0 274.0L154.3 274.0L158.6 274.0L162.9 274.0L167.1 274.0L171.4 274.0L175.7 273.8L180.0 273.4L184.3 272.9L188.6 272.3L192.9 271.5L197.1 270.6L201.4 269.5L205.7 268.3L210.0 267.0L214.3 265.5L218.6 263.9L222.9 262.1L227.1 260.2L231.4 258.2L235.7 256.1L240.0 253.8L244.3 251.4L248.6 248.9L252.9 246.2L257.1 243.5L261.4 240.6L265.7 237.7L270.0 234.6L274.3 231.4L278.6 228.2L282.9 224.8L287.1 221.4L291.4 217.8L295.7 214.2L300.0 210.6L304.3 206.8L308.6 203.0L312.9 199.1L317.1 195.2L321.4 191.2L325.7 187.2L330.0 183.2L334.3 179.1L338.6 174.9L342.9 170.8L347.1 166.6L351.4 162.4L355.7 158.2L360.0 154.0L364.3 149.8L368.6 145.6L372.9 141.4L377.1 137.2L381.4 133.1L385.7 128.9L390.0 124.8L394.3 120.8L398.6 116.8L402.9 112.8L407.1 108.9L411.4 105.0L415.7 101.2L420.0 97.4L424.3 93.8L428.6 90.2L432.9 86.6L437.1 83.2L441.4 79.8L445.7 76.6L450.0 73.4L454.3 70.3L458.6 67.4L462.9 64.5L467.1 61.8L471.4 59.1L475.7 56.6L480.0 54.2L484.3 51.9L488.6 49.8L492.9 47.8L497.1 45.9L501.4 44.1L505.7 42.5L510.0 41.0L514.3 39.7L518.6 38.5L522.9 37.4L527.1 36.5L531.4 35.7L535.7 35.1L540.0 34.6L544.3 34.2L548.6 34.0L552.9 34.0L557.1 34.0L561.4 34.0L565.7 34.0L570.0 34.0L574.3 34.0L578.6 34.0L582.9 34.0L587.1 34.0L591.4 34.0L595.7 34.0L600.0 34.0L604.3 34.0L608.6 34.0L612.9 34.0L617.1 34.0L621.4 34.0L625.7 34.0L630.0 34.0L634.3 34.0L638.6 34.0L642.9 34.0L647.1 34.0L651.4 34.0L655.7 34.0L660.0 34.0L660.0 274.0L60.0 274.0Z"/>
  <path class="grid" d="M60 274.0H660"/>
  <text class="t2" x="53" y="278" text-anchor="end">0</text>
  <path class="grid" d="M60 214.0H660"/>
  <text class="t2" x="53" y="218" text-anchor="end">0.25</text>
  <path class="grid" d="M60 154.0H660"/>
  <text class="t2" x="53" y="158" text-anchor="end">0.5</text>
  <path class="grid" d="M60 94.0H660"/>
  <text class="t2" x="53" y="98" text-anchor="end">0.75</text>
  <path class="grid" d="M60 34.0H660"/>
  <text class="t2" x="53" y="38" text-anchor="end">1</text>
  <path class="axis" d="M60 34V274H660"/>
  <text class="t2" x="360" y="312" text-anchor="middle">position across the image</text>
  <text class="t2" x="28" y="22">noise level t (sampling runs downward)</text>
  <path class="s1" d="M60.0 274.0L64.3 274.0L68.6 274.0L72.9 274.0L77.1 274.0L81.4 274.0L85.7 274.0L90.0 274.0L94.3 274.0L98.6 274.0L102.9 274.0L107.1 274.0L111.4 274.0L115.7 274.0L120.0 274.0L124.3 274.0L128.6 274.0L132.9 274.0L137.1 274.0L141.4 274.0L145.7 274.0L150.0 274.0L154.3 274.0L158.6 274.0L162.9 274.0L167.1 274.0L171.4 274.0L175.7 273.8L180.0 273.4L184.3 272.9L188.6 272.3L192.9 271.5L197.1 270.6L201.4 269.5L205.7 268.3L210.0 267.0L214.3 265.5L218.6 263.9L222.9 262.1L227.1 260.2L231.4 258.2L235.7 256.1L240.0 253.8L244.3 251.4L248.6 248.9L252.9 246.2L257.1 243.5L261.4 240.6L265.7 237.7L270.0 234.6L274.3 231.4L278.6 228.2L282.9 224.8L287.1 221.4L291.4 217.8L295.7 214.2L300.0 210.6L304.3 206.8L308.6 203.0L312.9 199.1L317.1 195.2L321.4 191.2L325.7 187.2L330.0 183.2L334.3 179.1L338.6 174.9L342.9 170.8L347.1 166.6L351.4 162.4L355.7 158.2L360.0 154.0L364.3 149.8L368.6 145.6L372.9 141.4L377.1 137.2L381.4 133.1L385.7 128.9L390.0 124.8L394.3 120.8L398.6 116.8L402.9 112.8L407.1 108.9L411.4 105.0L415.7 101.2L420.0 97.4L424.3 93.8L428.6 90.2L432.9 86.6L437.1 83.2L441.4 79.8L445.7 76.6L450.0 73.4L454.3 70.3L458.6 67.4L462.9 64.5L467.1 61.8L471.4 59.1L475.7 56.6L480.0 54.2L484.3 51.9L488.6 49.8L492.9 47.8L497.1 45.9L501.4 44.1L505.7 42.5L510.0 41.0L514.3 39.7L518.6 38.5L522.9 37.4L527.1 36.5L531.4 35.7L535.7 35.1L540.0 34.6L544.3 34.2L548.6 34.0L552.9 34.0L557.1 34.0L561.4 34.0L565.7 34.0L570.0 34.0L574.3 34.0L578.6 34.0L582.9 34.0L587.1 34.0L591.4 34.0L595.7 34.0L600.0 34.0L604.3 34.0L608.6 34.0L612.9 34.0L617.1 34.0L621.4 34.0L625.7 34.0L630.0 34.0L634.3 34.0L638.6 34.0L642.9 34.0L647.1 34.0L651.4 34.0L655.7 34.0L660.0 34.0"/>
  <text x="517.2" y="222" text-anchor="middle">free: denoised normally</text>
  <text x="192" y="101.2" text-anchor="middle">pinned: overwritten with the</text>
  <text x="192" y="118.2" text-anchor="middle">re-noised original</text>
  <path class="edge dash" d="M360.0 34V154.0"/>
  <circle class="f2" cx="360.0" cy="154.0" r="5"/>
  <text x="374" y="174">s = 0.5: released at t = 0.5</text>
</svg>
<figcaption>One row of pixels under a smooth change map $s$. Reading downward at any position gives that pixel's history: pinned to the original until the noise level drops to $s$, free after that. The left edge is never released, the right edge is free from the start.</figcaption>
</figure>

In effect each pixel gets its own denoise strength $d(x, y) = s(x, y)$. High-strength pixels are released early, while there is enough noise to change layout. Low-strength pixels are released late and can only change texture. ComfyUI's node normalizes $t$ to the range actually sampled, so with KSampler denoise below 1 the map scales that value instead of replacing it.

### Uses

- **Feathered edits.** A strong change in the subject fades into an untouched background.
- **Graduated restyling.** Restyle the foreground heavily and the background lightly in one pass.
- **Soft insertion and removal.** Blend a change continuously instead of pasting a hard patch.

The simplest change map is the blurred binary mask you would have used anyway. That alone removes most inpainting seams. Depth maps and segmentation maps make useful change maps too, for example "change the background more the farther away it is".

## Instruction-Based Editing

Since 2025 the most capable editors take **an image plus a text instruction** and no mask. They are trained on large sets of (source, instruction, target) triples, so they learn which regions to change and which to leave pixel-identical. The source image is fed in as context tokens alongside the noisy target latent (in-context conditioning), so the model can copy unchanged regions directly instead of reconstructing them.

```mermaid
flowchart LR
    Src["Source image"] --> VAE["VAE encode"]
    VAE --> Ctx["Context tokens"]
    Ins["Instruction:<br/>'replace the mug with a<br/>glass of orange juice'"] --> TE["Text / VLM encoder"]
    Noise["Noisy target latent"] --> DiT["Diffusion transformer<br/>(joint attention over<br/>target + context + text)"]
    Ctx --> DiT
    TE --> DiT
    DiT --> Out["Edited image"]
```

### Open-weight editors

As of December 2026:

| Model | Released | Size | Notable for | License |
|-------|----------|------|-------------|---------|
| FLUX.1 Kontext [dev] | Jun 2025 | 12B | Character consistency and local edits; widely supported | FLUX.1 non-commercial |
| Qwen-Image-Edit (2509, 2511) | Aug 2025 onward | 20B | Text editing inside images, several input images; 2511 reduces drift | Apache 2.0 |
| FLUX.2 [dev] | Nov 2025 | 32B | Generation and editing in one model, multiple references | FLUX non-commercial |
| FLUX.2 [klein] 4B / 9B | Jan 2026 | 4B, 9B | Fast generation and editing on consumer GPUs | 4B Apache 2.0; 9B non-commercial |
| [Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) | Sep 2026 | 7B | Generation and editing in one model, up to 10 references | Qwen Research License: no commercial use |
| [FLUX 3 Image Klein](https://huggingface.co/black-forest-labs) | Oct 2026 | 5.6B | Generation and editing, up to 10 references, placement by bounding box; base and distilled versions | FLUX Kommunity License: free commercial use below \$5M annual revenue |

The trend is toward one model for both jobs, and toward smaller ones. For unrestricted commercial use, Qwen-Image-Edit-2511 and FLUX.2 [klein] 4B are the simple choices.

Hosted proprietary editors, such as Google's Gemini image models and OpenAI's GPT-Image models, work the same way from the user's side: image in, instruction in, edited image out.

### Instruction editing compared with mask-based editing

| | Instruction editing | Mask-based inpainting |
|---|---|---|
| Specifying the region | Implicit, from the instruction | Explicit mask |
| Global edits (relight, restyle, season change) | Natural | Awkward; needs img2img |
| Pixel-exact preservation | Good but not guaranteed; can drift in color or detail | Exact outside the mask after pasting |
| Text in images | Strong (Qwen-Image-Edit in particular) | Weak |
| Control over shape | Limited to wording and references | Mask plus ControlNet |
| Compute | 4–32B transformers | Also works with small SD 1.5 and SDXL models |

The two combine well. Run the instruction edit, then paste back only the region you meant to change through a feathered mask. That keeps the editor's semantic understanding and inpainting's pixel-exact preservation. Repeated instruction edits accumulate drift, so edit from the original where possible instead of chaining many generations.

Instruction editors can also be fine-tuned with paired before/after LoRAs, for example "turn a photo into a line drawing". See [LoRA Training](lora-training.html#edit-model-loras).

## Compositing and Blending

Whatever produced the new content, the last step is to make the seam invisible. Three methods, from crudest to most thorough:

1. **Pixel-space feathered paste.** The `composite()` blend above. It is fast and predictable, but it only hides the *edge* and cannot fix mismatched lighting or color.
2. **Latent compositing.** Combine latents through a mask, then decode once. The VAE decoder's receptive field smooths the boundary, so textures meet more naturally.
3. **Re-diffusing the seam.** After pasting, run img2img at about 0.2–0.35 over the whole image, or with differential diffusion over a band around the seam. The model harmonizes grain, lighting, and color across the boundary. This is the standard finishing pass for serious composites.

```mermaid
flowchart LR
    El["New element"] --> Match["Match color, white balance,<br/>light direction, grain"]
    Match --> Paste["Feathered paste<br/>over base"]
    Base["Base image"] --> Paste
    Paste --> Harm["Low-denoise pass<br/>(0.2–0.35) or differential<br/>diffusion on seam band"]
    Harm --> Out["Seamless composite"]
```

Match the sources before blending. A blend can hide an edge, but it cannot reconcile a daylight subject with a night scene. Instruction editors can take over the harmonizing step outright: "blend the pasted person into the scene's lighting".

## ControlNet-Guided Edits

[ControlNet](controlnet.html) constrains **structure** (pose, edges, depth) while the prompt and denoise control **content**. That makes it the natural partner for mask-based edits.

| Goal | ControlNet | Edit method | Why it works |
|------|-----------|-------------|--------------|
| Restyle a photo, keep composition | Depth, optionally with SoftEdge | img2img, denoise about 0.6 | Geometry is pinned while the look changes |
| Replace an object, keep its silhouette | Canny or Lineart on the region | Inpaint | Edges hold the shape; the fill supplies new material |
| Render a sketch faithfully | Scribble or Lineart | img2img, high denoise | Lines are locked; denoise renders them |
| Repaint clothing on a posed figure | OpenPose, optionally with Depth | Inpaint the garment mask | The body stays; only the garment changes |
| Add detail while upscaling | Tile | Tiled img2img, low denoise | Tiles stay consistent with the source |
| Fill with a normal checkpoint | Inpaint ControlNet | Inpaint | Adds inpaint conditioning without switching models |

```mermaid
flowchart LR
    Ref["Image to edit"] --> Pre["Preprocessor<br/>(depth / canny / pose)"]
    Pre --> Apply["Apply ControlNet<br/>strength 0.6–0.8,<br/>end_percent 0.7–0.9"]
    Prompt["Edit prompt"] --> Apply
    Apply -->|"conditioning"| Samp["Inpaint / img2img sampler"]
    Ref --> Samp
    Mask["Mask (if inpainting)"] --> Samp
    Samp --> Out["Edit with preserved structure"]
```

Keep ControlNet strength moderate on edits and end control before the last steps (`end_percent`), so the sampler can add detail the control map never specified. Union ControlNets and FLUX ControlNets work the same way.

## Example: Replacing an Object

A typical "replace this object cleanly" pipeline:

1. **Select.** Use SAM 2 (click) or SAM 3 (text prompt, e.g. "coffee mug") to mask the object. Grow the mask about 8 px, feather it about 8 px, and include the shadow.
2. **Choose the engine.** Use an instruction editor if the change is easy to describe and the model fits in memory. Otherwise use an inpaint model or FLUX Fill at denoise 1.0, or a base checkpoint at 0.75–0.9 starting from `fill` or latent noise.
3. **Work at resolution.** Crop and stitch so the region is regenerated at native resolution.
4. **Constrain shape if needed.** Add Canny or Depth ControlNet when the replacement must match the old silhouette.
5. **Composite and harmonize.** Paste only the masked region back over the original, then run a 0.2–0.3 denoise pass or differential diffusion across the seam band.

## See also

- [Diffusion Fundamentals](stable-diffusion-fundamentals.html): the process that editing partly reverses
- [ControlNet](controlnet.html): constraining structure while content changes
- [Advanced Techniques](advanced-techniques.html): regional prompting, multi-stage upscaling and detailers
- [LoRA Training](lora-training.html#edit-model-loras): teaching an instruction editor a new transformation
