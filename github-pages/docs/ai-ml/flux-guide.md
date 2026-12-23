---
layout: docs
title: "AI/ML: FLUX Guide"
description: "The FLUX image models from Black Forest Labs: architecture, resolution-dependent schedules, guidance distillation, and how to choose, license and run each open-weight generation."
permalink: /docs/ai-ml/flux-guide.html
---

FLUX is a family of image generation and editing models from **Black Forest Labs (BFL)**, founded in 2024 by several of the original Stable Diffusion researchers. All of them are transformers trained with flow matching. Two things surprise people coming from SDXL: guidance is an *input* to the network rather than a sampler setting, and the license, not the quality, often decides which model you can use.

## Release History

Three generations have open weights. Facts below were checked in December 2026.

| Date | Release | Parameters | Weights and license | What it adds |
|------|---------|------------|---------------------|--------------|
| Aug 2024 | FLUX.1 [pro] | 12B | API only | First flagship |
| Aug 2024 | FLUX.1 [dev] | 12B | Open, non-commercial | Guidance-distilled from pro |
| Aug 2024 | FLUX.1 [schnell] | 12B | Open, Apache-2.0 | 1-4 steps |
| Nov 2024 | FLUX.1 Fill, Canny, Depth, Redux [dev] | 12B | Open, non-commercial | Inpainting, structure, image variation |
| Jun 2025 | FLUX.1 Kontext [dev] | 12B | Open, non-commercial | Editing by instruction |
| Jul 2025 | FLUX.1 Krea [dev] | 12B | Open, non-commercial | A less "AI-looking" replacement for dev |
| Nov 2025 | FLUX.2 [dev] | 32B | Open, non-commercial | One model for generation and multi-reference editing |
| Jan 2026 | FLUX.2 [klein] 4B, 9B | 4B, 9B | 4B Apache-2.0; 9B non-commercial | 4 steps; undistilled base versions too |
| Jul 2026 | FLUX 3 | not stated | API only | Images, video and audio in one model |
| Oct 2026 | **FLUX 3 Image Klein** | 5.6B | Open, free below US\$5M revenue | Bounding boxes, up to 10 references, 4K output |
| Dec 2026 | FLUX 3.1 Image, Video | not stated | API only | Update of the FLUX 3 image and video models |

BFL has said an open FLUX 3 [dev] will follow, but it had not been released when this page was checked.

## Architecture

FLUX.1 keeps the ideas of [Stable Diffusion 3](sd3-guide.html): cut a 16-channel latent into 2×2 patches, treat patches and words as tokens, and let them attend to each other. The changes are in what happens after the first blocks.

- **Double-stream blocks** are SD3's MM-DiT blocks. Image and text have separate weights and share one attention operation.
- **Single-stream blocks** concatenate the two sequences and process them with one set of weights, with attention and MLP computed in parallel. By this depth the streams have mixed enough that keeping two sets of weights is a poor use of parameters.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 326.0" role="img" aria-label="Rows of transformer blocks for SD3.5 Large, FLUX.1, FLUX.2 dev and the two klein models, with block height proportional to model width">
  <rect class="w1" x="150" y="10" width="12" height="12" rx="2"/>
  <text class="t2" x="167" y="21">double-stream (separate image and text weights)</text>
  <rect class="w2" x="480" y="10" width="12" height="12" rx="2"/>
  <text class="t2" x="497" y="21">single-stream (shared weights)</text>
  <text class="th" x="140" y="55" text-anchor="end">SD3.5 Large</text>
  <text class="t2" x="140" y="71" text-anchor="end">8.1B, width 2432</text>
  <rect class="w1" x="150" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="158.6" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="167.2" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="175.8" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="184.4" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="193" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="201.6" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="210.2" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="218.8" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="227.4" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="236" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="244.6" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="253.2" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="261.8" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="270.4" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="279" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="287.6" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="296.2" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="304.8" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="313.4" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="322" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="330.6" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="339.2" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="347.8" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="356.4" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="365" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="373.6" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="382.2" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="390.8" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="399.4" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="408" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="416.6" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="425.2" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="433.8" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="442.4" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="451" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="459.6" y="47.5" width="7.4" height="19" rx="1"/>
  <rect class="w1" x="468.2" y="47.5" width="7.4" height="19" rx="1"/>
  <text class="t2" x="484.8" y="62">all of it</text>
  <text class="th" x="140" y="105" text-anchor="end">FLUX.1 [dev]</text>
  <text class="t2" x="140" y="121" text-anchor="end">11.9B, width 3072</text>
  <rect class="w1" x="150" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w1" x="158.6" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w1" x="167.2" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w1" x="175.8" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w1" x="184.4" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w1" x="193" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w1" x="201.6" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w1" x="210.2" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w1" x="218.8" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w1" x="227.4" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w1" x="236" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w1" x="244.6" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w1" x="253.2" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w1" x="261.8" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w1" x="270.4" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w1" x="279" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w1" x="287.6" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w1" x="296.2" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w1" x="304.8" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="313.4" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="322" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="330.6" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="339.2" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="347.8" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="356.4" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="365" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="373.6" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="382.2" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="390.8" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="399.4" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="408" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="416.6" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="425.2" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="433.8" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="442.4" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="451" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="459.6" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="468.2" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="476.8" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="485.4" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="494" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="502.6" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="511.2" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="519.8" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="528.4" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="537" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="545.6" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="554.2" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="562.8" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="571.4" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="580" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="588.6" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="597.2" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="605.8" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="614.4" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="623" y="95" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="631.6" y="95" width="7.4" height="24" rx="1"/>
  <text class="t2" x="648.2" y="112">55%</text>
  <text class="th" x="140" y="162" text-anchor="end">FLUX.2 [dev]</text>
  <text class="t2" x="140" y="178" text-anchor="end">32B, width 6144</text>
  <rect class="w1" x="150" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w1" x="158.6" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w1" x="167.2" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w1" x="175.8" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w1" x="184.4" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w1" x="193" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w1" x="201.6" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w1" x="210.2" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="218.8" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="227.4" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="236" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="244.6" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="253.2" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="261.8" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="270.4" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="279" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="287.6" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="296.2" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="304.8" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="313.4" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="322" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="330.6" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="339.2" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="347.8" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="356.4" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="365" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="373.6" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="382.2" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="390.8" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="399.4" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="408" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="416.6" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="425.2" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="433.8" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="442.4" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="451" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="459.6" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="468.2" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="476.8" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="485.4" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="494" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="502.6" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="511.2" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="519.8" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="528.4" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="537" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="545.6" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="554.2" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="562.8" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="571.4" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="580" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="588.6" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="597.2" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="605.8" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="614.4" y="140" width="7.4" height="48" rx="1"/>
  <rect class="w2" x="623" y="140" width="7.4" height="48" rx="1"/>
  <text class="t2" x="639.6" y="169">25%</text>
  <text class="th" x="140" y="219" text-anchor="end">FLUX.2 [klein] 9B</text>
  <text class="t2" x="140" y="235" text-anchor="end">width 4096</text>
  <rect class="w1" x="150" y="205" width="7.4" height="32" rx="1"/>
  <rect class="w1" x="158.6" y="205" width="7.4" height="32" rx="1"/>
  <rect class="w1" x="167.2" y="205" width="7.4" height="32" rx="1"/>
  <rect class="w1" x="175.8" y="205" width="7.4" height="32" rx="1"/>
  <rect class="w1" x="184.4" y="205" width="7.4" height="32" rx="1"/>
  <rect class="w1" x="193" y="205" width="7.4" height="32" rx="1"/>
  <rect class="w1" x="201.6" y="205" width="7.4" height="32" rx="1"/>
  <rect class="w1" x="210.2" y="205" width="7.4" height="32" rx="1"/>
  <rect class="w2" x="218.8" y="205" width="7.4" height="32" rx="1"/>
  <rect class="w2" x="227.4" y="205" width="7.4" height="32" rx="1"/>
  <rect class="w2" x="236" y="205" width="7.4" height="32" rx="1"/>
  <rect class="w2" x="244.6" y="205" width="7.4" height="32" rx="1"/>
  <rect class="w2" x="253.2" y="205" width="7.4" height="32" rx="1"/>
  <rect class="w2" x="261.8" y="205" width="7.4" height="32" rx="1"/>
  <rect class="w2" x="270.4" y="205" width="7.4" height="32" rx="1"/>
  <rect class="w2" x="279" y="205" width="7.4" height="32" rx="1"/>
  <rect class="w2" x="287.6" y="205" width="7.4" height="32" rx="1"/>
  <rect class="w2" x="296.2" y="205" width="7.4" height="32" rx="1"/>
  <rect class="w2" x="304.8" y="205" width="7.4" height="32" rx="1"/>
  <rect class="w2" x="313.4" y="205" width="7.4" height="32" rx="1"/>
  <rect class="w2" x="322" y="205" width="7.4" height="32" rx="1"/>
  <rect class="w2" x="330.6" y="205" width="7.4" height="32" rx="1"/>
  <rect class="w2" x="339.2" y="205" width="7.4" height="32" rx="1"/>
  <rect class="w2" x="347.8" y="205" width="7.4" height="32" rx="1"/>
  <rect class="w2" x="356.4" y="205" width="7.4" height="32" rx="1"/>
  <rect class="w2" x="365" y="205" width="7.4" height="32" rx="1"/>
  <rect class="w2" x="373.6" y="205" width="7.4" height="32" rx="1"/>
  <rect class="w2" x="382.2" y="205" width="7.4" height="32" rx="1"/>
  <rect class="w2" x="390.8" y="205" width="7.4" height="32" rx="1"/>
  <rect class="w2" x="399.4" y="205" width="7.4" height="32" rx="1"/>
  <rect class="w2" x="408" y="205" width="7.4" height="32" rx="1"/>
  <rect class="w2" x="416.6" y="205" width="7.4" height="32" rx="1"/>
  <text class="t2" x="433.2" y="226">40%</text>
  <text class="th" x="140" y="269" text-anchor="end">FLUX.2 [klein] 4B</text>
  <text class="t2" x="140" y="285" text-anchor="end">width 3072</text>
  <rect class="w1" x="150" y="259" width="7.4" height="24" rx="1"/>
  <rect class="w1" x="158.6" y="259" width="7.4" height="24" rx="1"/>
  <rect class="w1" x="167.2" y="259" width="7.4" height="24" rx="1"/>
  <rect class="w1" x="175.8" y="259" width="7.4" height="24" rx="1"/>
  <rect class="w1" x="184.4" y="259" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="193" y="259" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="201.6" y="259" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="210.2" y="259" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="218.8" y="259" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="227.4" y="259" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="236" y="259" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="244.6" y="259" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="253.2" y="259" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="261.8" y="259" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="270.4" y="259" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="279" y="259" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="287.6" y="259" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="296.2" y="259" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="304.8" y="259" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="313.4" y="259" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="322" y="259" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="330.6" y="259" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="339.2" y="259" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="347.8" y="259" width="7.4" height="24" rx="1"/>
  <rect class="w2" x="356.4" y="259" width="7.4" height="24" rx="1"/>
  <text class="t2" x="373" y="276">33%</text>
  <text class="t2" x="150" y="314">One mark per block; height shows hidden width. Right: share of parameters in double-stream blocks.</text>
</svg>
<figcaption>The denoisers side by side. SD3.5 keeps text and image weights apart to the end. FLUX merges them after a few blocks, and FLUX.2 merges sooner, putting three quarters of its block parameters into the shared part.</figcaption>
</figure>

```mermaid
flowchart LR
    P["Prompt"] --> T5["T5-XXL<br/>token sequence"]
    P --> CL["CLIP-L<br/>pooled vector"]
    Z["Noisy latent<br/>16 x H/8 x W/8"] --> PT["2x2 patches<br/>+ RoPE positions"]
    CL --> MOD["Modulation"]
    t["Noise level"] --> MOD
    g["Guidance value"] --> MOD
    T5 --> DS["19 double-stream<br/>blocks"]
    PT --> DS
    MOD -.-> DS
    DS --> SS["38 single-stream<br/>blocks"]
    MOD -.-> SS
    SS --> V["Velocity<br/>(image tokens)"]
```

The noise level, the pooled CLIP vector and, in dev, the guidance value are embedded into one vector that scales and shifts every normalization layer. Only T5 supplies a token sequence, which is why T5 carries the content of the prompt and CLIP only its general flavour.

Positions enter through **rotary embeddings** on each token's row and column. The network therefore sees relative offsets rather than a fixed grid and copes well with unusual aspect ratios. FLUX.1 still degrades above about 2 MP.

### FLUX.2 changes

| Property | FLUX.1 [dev] | FLUX.2 [dev] | FLUX.2 [klein] |
|----------|--------------|--------------|----------------|
| Text encoder | T5-XXL + CLIP-L | Mistral Small 3.2, 24B | Qwen3-4B or Qwen3-8B |
| VAE latent | 16 channels | 32 channels | 32 channels |
| Reference images | No | Up to 10 | Yes |
| Output | up to ~2 MP | up to ~4 MP | about the same range |
| Steps | 20-30 | 28-50 | 4 (50 for base) |
| Guidance | distilled, 3.5 | distilled, 4 | built in (base: real CFG 4) |

Replacing T5 and CLIP with a vision-language model is what makes long structured prompts, infographics and several lines of lettering work. References are handled by appending their tokens to the sequence, so one checkpoint does both generation and editing.

### FLUX 3 Image Klein

The newest open model is also one of the smallest: a 5.6B transformer with Qwen3-VL-4B as text encoder and the FLUX.2 VAE. It exists in two forms, a **distilled** checkpoint for 16 steps without guidance and a **base** checkpoint (50 steps, CFG 3.5) for fine-tuning. Two habits differ from earlier models:

- **It expects full captions.** A short prompt gives a generic picture, so BFL supplies a separate 9B prompt upsampler that expands it first. BFL's reference command-line tool runs it by default. In diffusers it is a separate model: you run it and pass its output as the prompt. It can be skipped if you write complete scene descriptions yourself.
- **It understands boxes.** Elements can be placed, moved or removed with bounding boxes on a 0-1000 grid. Boxes guide position and scale; they are not a hard mask, and an edit can still change pixels outside them.

BFL's own evaluation puts it ahead of FLUX.2 [klein] 9B by 91 Elo in text-to-image and 70 in editing. It needs ComfyUI 0.41 or later.

> **Add-ons do not cross generations.** FLUX.1, FLUX.2 and FLUX 3 are different networks with different widths. A LoRA or ControlNet works only on the generation it was trained for, and within FLUX.2 only on the size it was trained for.
{: .key }

## Flow Matching

The training objective is the rectified flow described under [Stable Diffusion 3](sd3-guide.html#rectified-flow): the network regresses the constant velocity of straight lines between image and noise, and sampling integrates that field with a plain ODE solver. This is why the standard FLUX sampler is simply `euler`. What FLUX adds is a schedule that depends on image size.

### Timestep shift

Large images hide their structure less well under noise, so more steps should be spent at high noise. The shift maps a noise level $\sigma$ to

$$
\sigma' = \frac{s\, \sigma}{1 + (s - 1)\, \sigma}
$$

SD3 fixes $s = 3$. FLUX.1 [dev] computes it from the number of image tokens $L$:

$$
\mu = 0.5 + (1.15 - 0.5)\,\frac{L - 256}{4096 - 256}, \qquad s = e^{\mu}
$$

At 1024×1024, $L = 64 \times 64 = 4096$, so $\mu = 1.15$ and $s = 3.16$, close to SD3's hand-tuned 3. At 512×512, $L = 1024$ and $s = 1.88$.

<figure class="fig">
<svg viewBox="0 0 720 292" role="img" aria-label="Noise level against sampling step for 28 steps at three resolutions, with larger images staying at high noise longer">
  <path class="grid" d="M60 140H620"/>
  <path class="grid" d="M60 40H620"/>
  <path class="axis" d="M60 240H620"/>
  <text class="t2" x="52" y="244" text-anchor="end">0</text>
  <text class="t2" x="52" y="144" text-anchor="end">0.5</text>
  <text class="t2" x="52" y="44" text-anchor="end">1</text>
  <text class="t2" x="60" y="258" text-anchor="middle">0</text>
  <text class="t2" x="200" y="258" text-anchor="middle">7</text>
  <text class="t2" x="340" y="258" text-anchor="middle">14</text>
  <text class="t2" x="480" y="258" text-anchor="middle">21</text>
  <text class="t2" x="620" y="258" text-anchor="middle">28</text>
  <path class="edge dash" d="M60.0 40.0L80.0 47.1L100.0 54.3L120.0 61.4L140.0 68.6L160.0 75.7L180.0 82.9L200.0 90.0L220.0 97.1L240.0 104.3L260.0 111.4L280.0 118.6L300.0 125.7L320.0 132.9L340.0 140.0L360.0 147.1L380.0 154.3L400.0 161.4L420.0 168.6L440.0 175.7L460.0 182.9L480.0 190.0L500.0 197.1L520.0 204.3L540.0 211.4L560.0 218.6L580.0 225.7L600.0 232.9L620.0 240.0"/>
  <path class="s3" d="M60.0 40.0L80.0 43.9L100.0 47.9L120.0 52.0L140.0 56.3L160.0 60.8L180.0 65.4L200.0 70.2L220.0 75.1L240.0 80.3L260.0 85.7L280.0 91.3L300.0 97.1L320.0 103.2L340.0 109.5L360.0 116.1L380.0 123.0L400.0 130.3L420.0 137.9L440.0 145.9L460.0 154.2L480.0 163.0L500.0 172.3L520.0 182.0L540.0 192.3L560.0 203.2L580.0 214.8L600.0 227.0L620.0 240.0"/>
  <path class="s1" d="M60.0 40.0L80.0 42.3L100.0 44.8L120.0 47.3L140.0 50.0L160.0 52.9L180.0 55.9L200.0 59.1L220.0 62.5L240.0 66.1L260.0 69.9L280.0 74.0L300.0 78.4L320.0 83.1L340.0 88.1L360.0 93.5L380.0 99.4L400.0 105.7L420.0 112.6L440.0 120.1L460.0 128.4L480.0 137.4L500.0 147.5L520.0 158.6L540.0 171.0L560.0 185.0L580.0 200.9L600.0 219.1L620.0 240.0"/>
  <path class="s2" d="M60.0 40.0L80.0 41.2L100.0 42.4L120.0 43.8L140.0 45.2L160.0 46.8L180.0 48.4L200.0 50.2L220.0 52.1L240.0 54.2L260.0 56.4L280.0 58.8L300.0 61.5L320.0 64.5L340.0 67.7L360.0 71.3L380.0 75.3L400.0 79.8L420.0 84.9L440.0 90.7L460.0 97.3L480.0 105.1L500.0 114.2L520.0 125.0L540.0 138.2L560.0 154.5L580.0 175.3L600.0 202.6L620.0 240.0"/>
  <text class="t2" x="268" y="132" text-anchor="end">no shift</text>
  <text x="330" y="222">512 px, s = 1.9</text>
  <path class="edge" d="M432 212L478 164"/>
  <text x="420" y="30">1440 px, s = 6.2</text>
  <path class="edge" d="M470 36L458 92"/>
  <text x="560" y="92">1024 px, s = 3.2</text>
  <path class="edge" d="M556 96L524 154"/>
  <text x="340" y="282" text-anchor="middle">sampling step</text>
  <text class="t2" x="60" y="26">noise level &#963;</text>
</svg>
<figcaption>The 28-step schedule FLUX.1 [dev] uses at three square sizes, computed from its published rule. At 1024 px, 22 of the 28 steps are spent above σ = 0.5; without the shift it would be 14.</figcaption>
</figure>

ComfyUI and diffusers call the endpoints `base_shift` (0.5) and `max_shift` (1.15). **They are values of $\mu$, not of $s$**, which is why a "shift" of 1.15 in a FLUX workflow and 3.0 in an SD3 workflow mean nearly the same thing. Without a `ModelSamplingFlux` node ComfyUI uses $\mu = 1.15$ at every size, which is right at 1 MP and too much at 512 px. FLUX.2 uses the same map with a rule that also depends on the step count, and schnell uses no shift.

## Guidance Distillation

### Classifier-free guidance

Ordinary guidance runs the network twice per step, with and without the prompt, and extrapolates:

$$
\hat{v} = v_{\text{uncond}} + w \left( v_{\text{cond}} - v_{\text{uncond}} \right)
$$

At $w = 1$ this is just the conditional prediction. A negative prompt works by taking the place of the empty one in $v_{\text{uncond}}$.

### What FLUX does instead

FLUX.1 [dev] and FLUX.2 [dev] were trained to output $\hat{v}$ directly, in one pass, with the strength given as an input. The student has learned what guided predictions look like, so it no longer needs the second pass. Three consequences follow:

- Prompt strength is set by a **`guidance`** value, default **3.5**, through the `FluxGuidance` node in ComfyUI or `guidance_scale` in diffusers.
- The sampler's **`cfg` stays at 1.0**. Raising it applies real CFG on top of predictions that already contain guidance, doubles the cost and usually burns the image.
- **Negative prompts do nothing**, because no unconditional pass remains for them to replace.

| Guidance | Typical effect on FLUX.1 [dev] |
|----------|--------------------------------|
| 1.5-2.5 | More natural and varied; looser prompt following |
| 3.0-3.5 | Default balance |
| 4.0-5.0 | Stronger contrast and adherence, waxier skin |

If a negative prompt is essential, use a model that was not guidance-distilled: a FLUX.2 [klein] base checkpoint, FLUX 3 Image Klein base, or [SD3.5](sd3-guide.html).

### Step distillation

Schnell and the distilled klein models are also trained to cover the whole trajectory in a few large steps. They take no guidance setting at all. The price is less variety between seeds and a lower ceiling on fine detail. Train LoRAs on the matching base checkpoint, then apply them to the distilled one.

## Choosing a Model

```mermaid
flowchart TD
    Q1{"Commercial product<br/>or service?"}
    Q1 -->|No| Q3{"What matters most?"}
    Q1 -->|Yes| Q2{"Revenue under<br/>US$5M, or willing to<br/>buy a license?"}
    Q2 -->|No| A["FLUX.2 [klein] 4B or<br/>FLUX.1 [schnell]<br/>(Apache-2.0)"]
    Q2 -->|Yes| K["FLUX 3 Image Klein"]
    Q3 -->|"Quality per GB"| K
    Q3 -->|"Existing LoRAs"| D["FLUX.1 [dev]<br/>or Krea [dev]"]
    Q3 -->|"Largest open model"| F["FLUX.2 [dev]"]
```

| Model | Use it for | Steps | Guidance |
|-------|-----------|-------|----------|
| FLUX.1 [dev] | The largest LoRA library | 20-30 | 3.5 |
| FLUX.1 Krea [dev] | Photographic look; most dev LoRAs still work | 20-30 | 3.5-4.5 |
| FLUX.1 [schnell] | Fast, permissive | 1-4 | none |
| FLUX.1 Fill [dev] | Inpainting, outpainting | 20-50 | 30 |
| FLUX.1 Canny / Depth [dev] | Structure from a map | 20-50 | 30 / 10 |
| FLUX.1 Kontext [dev] | "Change X, keep the rest" | 20-30 | 2.5 |
| FLUX.2 [dev] | Multi-reference editing at up to 4 MP | 28-50 | 4 |
| FLUX.2 [klein] 4B / 9B | Interactive use | 4 | none |
| FLUX 3 Image Klein | First choice for new local work | 16 | none |

The high values for Fill, Canny and Depth are BFL's own reference settings. These models were distilled over a different guidance range, so 3.5 is too weak for them.

## Settings and Workflows

### Recommended settings (FLUX.1 [dev])

| Setting | Value |
|---------|-------|
| Resolution | ~1 MP (1024×1024, 832×1216), sides divisible by 16 |
| Steps | 20-30 |
| Sampler / scheduler | `euler` / `simple` or `beta` |
| `cfg` | **1.0** |
| Guidance | 3.5 |
| Prompt | Full sentences: subject, composition, light, and any lettering in quotes |

In ComfyUI the transformer, text encoders and VAE are separate files with separate loaders. The [ComfyUI page](comfyui-guide.html#split-file-models-flux-and-newer) shows that graph. For Kontext, FLUX.2 and FLUX 3 start from the built-in templates, which wire the reference images correctly.

### diffusers

```python
import torch
from diffusers import FluxPipeline

pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-dev", torch_dtype=torch.bfloat16
)
pipe.enable_model_cpu_offload()  # keep only the active component on the GPU

image = pipe(
    prompt='A weathered lighthouse at dusk, a hand-painted sign reading "OPEN"',
    height=1024,
    width=1024,
    num_inference_steps=28,
    guidance_scale=3.5,          # distilled guidance, not CFG
    max_sequence_length=512,     # T5 tokens; use 256 for schnell
    generator=torch.Generator("cpu").manual_seed(0),
).images[0]
image.save("lighthouse.png")
```

For schnell set `num_inference_steps=4`, `guidance_scale=0.0` and `max_sequence_length=256`. FLUX.2 uses `Flux2Pipeline`, Kontext uses `FluxKontextPipeline` with an `image=` argument, and FLUX 3 Image Klein loads through `ModularPipeline`.

### Fitting FLUX in less VRAM

<figure class="fig">
<svg viewBox="0 0 720 348" role="img" aria-label="Stacked bars of transformer and text encoder weight sizes for FLUX models at several precisions">
  <path class="grid" d="M205 38V312"/>
  <text class="t2" x="205" y="329" text-anchor="middle">0</text>
  <path class="grid" d="M301 38V312"/>
  <text class="t2" x="301" y="329" text-anchor="middle">24</text>
  <path class="grid" d="M397 38V312"/>
  <text class="t2" x="397" y="329" text-anchor="middle">48</text>
  <path class="grid" d="M493 38V312"/>
  <text class="t2" x="493" y="329" text-anchor="middle">72</text>
  <path class="grid" d="M589 38V312"/>
  <text class="t2" x="589" y="329" text-anchor="middle">96</text>
  <rect class="w1" x="205" y="10" width="12" height="12" rx="2"/>
  <text class="t2" x="222" y="21">Transformer</text>
  <rect class="w2" x="312" y="10" width="12" height="12" rx="2"/>
  <text class="t2" x="329" y="21">Text encoder(s)</text>
  <text class="th" x="195" y="59" text-anchor="end">FLUX.1 [dev]</text>
  <text class="t2" x="195" y="74" text-anchor="end">bf16</text>
  <rect class="w1" x="205" y="48" width="95.2" height="24" rx="0"/>
  <rect class="w2" x="300.2" y="48" width="40" height="24" rx="0"/>
  <text x="347.2" y="65">33.8 GB</text>
  <text class="th" x="195" y="97" text-anchor="end">FLUX.1 [dev]</text>
  <text class="t2" x="195" y="112" text-anchor="end">fp8, fp8 T5</text>
  <rect class="w1" x="205" y="86" width="47.6" height="24" rx="0"/>
  <rect class="w2" x="252.6" y="86" width="20.4" height="24" rx="0"/>
  <text x="280" y="103">17.0 GB</text>
  <text class="th" x="195" y="135" text-anchor="end">FLUX.2 [dev]</text>
  <text class="t2" x="195" y="150" text-anchor="end">bf16</text>
  <rect class="w1" x="205" y="124" width="258" height="24" rx="0"/>
  <rect class="w2" x="463" y="124" width="192" height="24" rx="0"/>
  <text x="662" y="141">112.5 GB</text>
  <text class="th" x="195" y="173" text-anchor="end">FLUX.2 [klein] 9B</text>
  <text class="t2" x="195" y="188" text-anchor="end">bf16</text>
  <rect class="w1" x="205" y="162" width="72.8" height="24" rx="0"/>
  <rect class="w2" x="277.8" y="162" width="65.6" height="24" rx="0"/>
  <text x="350.4" y="179">34.6 GB</text>
  <text class="th" x="195" y="211" text-anchor="end">FLUX.2 [klein] 4B</text>
  <text class="t2" x="195" y="226" text-anchor="end">bf16</text>
  <rect class="w1" x="205" y="200" width="31.2" height="24" rx="0"/>
  <rect class="w2" x="236.2" y="200" width="32.4" height="24" rx="0"/>
  <text x="275.6" y="217">15.9 GB</text>
  <text class="th" x="195" y="249" text-anchor="end">FLUX 3 Image Klein</text>
  <text class="t2" x="195" y="264" text-anchor="end">bf16</text>
  <rect class="w1" x="205" y="238" width="44.4" height="24" rx="0"/>
  <rect class="w2" x="249.4" y="238" width="35.6" height="24" rx="0"/>
  <text x="292" y="255">20.0 GB</text>
  <text class="th" x="195" y="287" text-anchor="end">FLUX 3 Image Klein</text>
  <text class="t2" x="195" y="302" text-anchor="end">int8</text>
  <rect class="w1" x="205" y="276" width="23.2" height="24" rx="0"/>
  <rect class="w2" x="228.2" y="276" width="19.6" height="24" rx="0"/>
  <text x="254.8" y="293">10.7 GB</text>
  <path class="axis" d="M205 38V312"/>
  <text class="t2" x="430" y="345" text-anchor="middle">weights in GB</text>
</svg>
<figcaption>Published weight files (FLUX.1 fp8 is half of bf16). Only one bar segment has to be on the GPU at a time if the text encoder is offloaded after it has run. FLUX 3 Image Klein can also load a 9B prompt upsampler, another 18.8 GB in bf16 or 9.8 GB in int8, which is not shown.</figcaption>
</figure>

Work down this list and stop when it fits:

1. **Offload whole components.** Text encoders run once per prompt. ComfyUI does this automatically; in diffusers call `enable_model_cpu_offload()`.
2. **Quantize the transformer to 8 bits.** Halves its size with a small loss of detail.
3. **Quantize to 4 bits.** NVFP4 on RTX 50 cards, or SVDQuant and GGUF Q4 elsewhere, bring FLUX.1 [dev] to about 7 GB. Fine texture suffers first.
4. **Stream layers from system RAM.** Runs almost anything, slowly in older tools; ComfyUI's asynchronous weight streaming makes it much more usable.
5. **Switch model.** With its INT8 build FLUX 3 Image Klein runs on 8 GB cards; BFL quotes under 9 seconds for a 1 MP image on an RTX 4070 at 16 steps.

[Optimization](optimization-guide.html) covers these methods in general.

## Licensing

A summary as of December 2026, not legal advice. Read the text that ships with the weights.

| License | Applies to | Running it in a business | Selling the images |
|---------|-----------|--------------------------|--------------------|
| Apache-2.0 | FLUX.1 [schnell], FLUX.2 [klein] 4B, FLUX.2 VAE | Yes | Yes |
| FLUX Kommunity License v1.0 | FLUX 3 Image Klein | To generate images, free if annual revenue including affiliates is below US\$5M | Yes, below the same threshold |
| FLUX non-commercial licenses | All FLUX.1 and FLUX.2 [dev] models, FLUX.2 [klein] 9B | Only with a paid license | Yes: BFL claims no rights in outputs and allows commercial use of them |

Points that are easy to miss:

- "Non-commercial" restricts **running the model** for revenue-generating activity. It does not reach a picture you legitimately made.
- Both custom licenses require content filtering or a review of outputs before you distribute them, and the non-commercial one forbids training a competing model on outputs.
- BFL sells self-hosting licenses in tiers. The standard ones do not allow you to expose the model itself as a public API.

## Ecosystem

- **LoRAs.** FLUX.1 [dev] has by far the largest collection. ai-toolkit, SimpleTuner and kohya's `sd-scripts` train them; see [LoRA Training](lora-training.html).
- **Structure.** For FLUX.1 use BFL's Canny and Depth models or the community union [ControlNet](controlnet.html). FLUX.2 can take a pose or depth image as a reference. FLUX 3 Image Klein places elements with boxes, but its card warns that reference images do not lock structure.
- **Editing.** Kontext and later models replace many jobs that needed masks; see [Inpainting and Editing](inpainting-editing.html).

## Migrating from SDXL

| SDXL habit | On FLUX |
|------------|---------|
| `cfg` around 7 | `cfg` 1.0 and guidance 3.5 |
| Negative prompt to remove defects | Describe what you do want |
| Comma-separated tags, `masterpiece` | Sentences; quality tags do little |
| `(word:1.3)` weighting | Rephrase; weighting has little effect on T5 and LLM encoders |
| DPM++ 2M Karras, 30 steps | `euler` / `simple`, about 25 steps |
| SDXL LoRAs and ControlNets | Not loadable; use ones made for that FLUX generation |
| Shallow depth of field on request | Often the default in FLUX.1 [dev]; ask for deep focus, or use Krea |

## See also

- [Stable Diffusion 3](sd3-guide.html): MM-DiT blocks and rectified flow explained from the start
- [Base Models Compared](base-models-comparison.html): FLUX against Qwen-Image, Z-Image and others
- [Advanced Techniques](advanced-techniques.html): guidance and distillation in more depth
- [Inpainting and Editing](inpainting-editing.html): Fill, Kontext and mask-based work
