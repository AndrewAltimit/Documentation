---
layout: docs
title: "Generative Media: Output Formats"
description: "Which file formats and encoder settings to use for generated images, video, audio and 3D, and how to record where a file came from."
permalink: /docs/ai-ml/output-formats.html
---

A generative model ends in a tensor. What people receive is a file, and the choices made in between decide whether colours survive, whether it plays on a phone, and whether anyone can later tell how it was made. This page covers those choices for images, video, audio and 3D, and the provenance records that should travel with each.

One rule covers most cases: **save one lossless master with its metadata, and derive every delivery file from it.** Lossy formats are for the last step only.

| | Master | Delivery | When it must open anywhere |
|---|---|---|---|
| Image | PNG (8 or 16-bit), EXR for compositing | AVIF or WebP | JPEG, quality 85 |
| Video | PNG sequence, ProRes or DNxHR | AV1 or H.265 | H.264 MP4, `yuv420p` |
| Audio | WAV or FLAC, 48 kHz, 24-bit | Opus or AAC | AAC or MP3 |
| 3D | GLB with full textures, or OpenUSD | GLB with Meshopt and KTX2 | GLB |
| Gaussian splats | PLY | SPZ, or glTF with `KHR_gaussian_splatting` | PLY |

## Images

### Choosing a format

| Format | Compression | Bit depth | Alpha | Use it for |
|---|---|---|---|---|
| **PNG** | Lossless | 8, 16 | Yes | Masters, editing, anything that must keep its metadata |
| **JPEG** | Lossy | 8 | No | Universal sharing |
| **WebP** | Lossy or lossless | 8 | Yes | Web images, with or without transparency |
| **AVIF** | Lossy or lossless | 8, 10, 12 | Yes | Smallest widely supported web files, HDR |
| **JPEG XL** | Lossy or lossless | up to 32-bit float | Yes | Archives; repacking existing JPEGs without loss |
| **TIFF** | Usually lossless | 8, 16, 32 | Yes | Print hand-off |
| **OpenEXR** | Lossless or lossy | 16, 32-bit float | Yes | Compositing with several named layers |

How much do the newer formats save? It depends on the picture and the quality you aim for, so here is a measurement.

<figure class="fig">
<svg viewBox="0 0 720 336" role="img" aria-label="Measured structural similarity against bits per pixel for JPEG, WebP and AVIF; AVIF is highest at every rate">
  <path class="grid" d="M56 290.0H620"/>
  <text class="t2" x="48" y="294" text-anchor="end">0.84</text>
  <path class="grid" d="M56 225.0H620"/>
  <text class="t2" x="48" y="229" text-anchor="end">0.88</text>
  <path class="grid" d="M56 160.0H620"/>
  <text class="t2" x="48" y="164" text-anchor="end">0.92</text>
  <path class="grid" d="M56 95.0H620"/>
  <text class="t2" x="48" y="99" text-anchor="end">0.96</text>
  <path class="grid" d="M56 30.0H620"/>
  <text class="t2" x="48" y="34" text-anchor="end">1.00</text>
  <text class="t2" x="56" y="308" text-anchor="middle">0</text>
  <text class="t2" x="217.143" y="308" text-anchor="middle">1</text>
  <text class="t2" x="378.286" y="308" text-anchor="middle">2</text>
  <text class="t2" x="539.429" y="308" text-anchor="middle">3</text>
  <path class="axis" d="M56 30V290H620"/>
  <path class="edge dash" d="M56 111.3H287.1"/>
  <path class="s3" d="M136.9 268.6L175.9 197.9L206.5 163.7L243.7 135.3L282.9 113.0L359.1 84.8L469.7 61.7"/>
  <circle class="f3" cx="136.9" cy="268.6" r="3.5"/>
  <circle class="f3" cx="175.9" cy="197.9" r="3.5"/>
  <circle class="f3" cx="206.5" cy="163.7" r="3.5"/>
  <circle class="f3" cx="243.7" cy="135.3" r="3.5"/>
  <circle class="f3" cx="282.9" cy="113.0" r="3.5"/>
  <circle class="f3" cx="359.1" cy="84.8" r="3.5"/>
  <circle class="f3" cx="469.7" cy="61.7" r="3.5"/>
  <path class="s2" d="M118.5 275.4L145.6 203.9L181.0 150.7L207.2 126.0L227.8 110.9L310.8 76.8L432.9 55.3L602.6 42.8"/>
  <circle class="f2" cx="118.5" cy="275.4" r="3.5"/>
  <circle class="f2" cx="145.6" cy="203.9" r="3.5"/>
  <circle class="f2" cx="181.0" cy="150.7" r="3.5"/>
  <circle class="f2" cx="207.2" cy="126.0" r="3.5"/>
  <circle class="f2" cx="227.8" cy="110.9" r="3.5"/>
  <circle class="f2" cx="310.8" cy="76.8" r="3.5"/>
  <circle class="f2" cx="432.9" cy="55.3" r="3.5"/>
  <circle class="f2" cx="602.6" cy="42.8" r="3.5"/>
  <path class="s1" d="M101.9 278.0L128.0 196.4L163.8 137.6L214.6 96.5L262.9 76.5L309.6 65.1L418.9 49.0L555.9 39.3"/>
  <circle class="f1" cx="101.9" cy="278.0" r="3.5"/>
  <circle class="f1" cx="128.0" cy="196.4" r="3.5"/>
  <circle class="f1" cx="163.8" cy="137.6" r="3.5"/>
  <circle class="f1" cx="214.6" cy="96.5" r="3.5"/>
  <circle class="f1" cx="262.9" cy="76.5" r="3.5"/>
  <circle class="f1" cx="309.6" cy="65.1" r="3.5"/>
  <circle class="f1" cx="418.9" cy="49.0" r="3.5"/>
  <circle class="f1" cx="555.9" cy="39.3" r="3.5"/>
  <text class="th" x="205.863" y="80.375" text-anchor="end">AVIF</text>
  <text class="th" x="317.051" y="128">JPEG</text>
  <text class="th" x="223.143" y="168.125">WebP</text>
  <path class="edge" d="M233.1 154.1L220.4 119.4"/>
  <text class="t2" x="338" y="330" text-anchor="middle">bits per pixel</text>
  <text class="t2" x="56" y="18">SSIM of luma (1 = identical)</text>
</svg>
<figcaption>Mean over six Kodak test photographs (768 × 512), encoded with Pillow 11.3 at its default 4:2:0 and scored by SSIM on luma. At SSIM 0.95 (dashed) JPEG needs 1.43 bits per pixel, WebP 1.06 and AVIF 0.86. The same images average 14.0 as PNG and 10.0 as lossless WebP.</figcaption>
</figure>

At equal similarity WebP saves about a quarter over JPEG and AVIF about 40%. The advantage narrows towards the top right: near-lossless settings are where modern codecs help least. SSIM is a rough stand-in for the eye, so judge final settings by looking, particularly at skin, gradients and thin lines.

> **JPEG XL has arrived in browsers.** Chrome 155 (October 2026) and Firefox 158 decode it by default. Safari has had partial support since version 17, and caniuse still lists Edge as unsupported. It now works as the first choice in a `<picture>` element, but it still needs a fallback.
{: .tip }

### Bit depth and colour

Most image pipelines decode to values between 0 and 1 and round them to 8-bit sRGB. That has two consequences. Converting the file to 16-bit PNG or EXR afterwards adds no information, although it does stop later edits from adding their own rounding. And an EXR made this way is not HDR: the highlights were clipped at white before it was written. If heavy grading is planned, save 16-bit or float directly from the decoder's output, before the rounding.

Three more habits prevent most colour complaints:

- Embed an sRGB profile or tag, so that viewers on wide-gamut screens do not have to guess.
- Keep data maps out of colour management. Albedo is sRGB. Normal, roughness, metallic and depth are linear numbers, and a gamma curve applied to them is a bug.
- Convert to CMYK only at the printer's request and with the printer's profile.

### Re-saving

"JPEG gets worse every time you save it" is only half true. Saving the same picture at the same quality soon settles, because the values already sit on the quantiser's grid. Any change that moves the 8 × 8 blocks breaks that. Measured on one Kodak photograph at quality 85:

| Saves | Untouched between saves (SSIM) | Shifted by 1 pixel each time (SSIM) |
|---|---|---|
| 1 | 0.969 | 0.970 |
| 10 | 0.969 | 0.928 |
| 30 | 0.969 | 0.864 |

Cropping, resizing and platform re-encoding all count as moving the blocks. Edit from the master.

### Size and print

Generate at the model's native size, about one megapixel for the SDXL, SD 3.5 and FLUX.1 generation and up to four for FLUX.2, then resize. Print needs more than people expect: at 300 pixels per inch, a 1024-pixel image is 3.4 inches wide, and an A4 page is 2480 × 3508, or 8.7 megapixels. Getting there takes an upscaler, usually followed by a low-strength detail pass; see [Advanced Techniques](advanced-techniques.html).

For the web, export several widths and let the browser choose:

```html
<picture>
  <source type="image/avif" srcset="hero-800.avif 800w, hero-1600.avif 1600w" sizes="100vw">
  <source type="image/webp" srcset="hero-800.webp 800w, hero-1600.webp 1600w" sizes="100vw">
  <img src="hero-1600.jpg" width="1600" height="900" alt="Harbour at dawn">
</picture>
```

For game engines, supply PNG at power-of-two sizes and let the engine compress to BC7 or ASTC, the block formats a GPU can sample directly. AVIF and JPEG save disk space but are unpacked to full size in video memory.

### Lettering, layers and companion maps

Current models with a large text encoder (FLUX.2, Qwen-Image) spell short phrases reliably; SDXL and older models do not. Logos, legal text and anything that must be exact should be set in real type over the image. For stylised lettering, render the words in a font and use that as a [ControlNet](controlnet.html) or [inpainting](inpainting-editing.html) guide.

Estimators can add layers for later stages. Save them at the same pixel size as the picture.

| Layer | Typical source | Used for | Save as |
|---|---|---|---|
| Depth | Depth Anything | Parallax, relighting, occlusion | 16-bit PNG or EXR; 8 bits gives visible steps |
| Normals | Marigold-style estimators | Relighting, materials | 16-bit PNG, linear |
| Masks | SAM | Per-object edits | PNG |
| Cut-out | BiRefNet, RMBG | Stickers, product shots | PNG or WebP with alpha |
| Material set | Texture models | Real-time rendering | Albedo in sRGB; occlusion, roughness and metallic packed into R, G and B, linear |

## Video

[Video Generation](video-generation.html) covers the models. This section starts when the frames exist.

### Why the master matters

<figure class="fig">
<svg viewBox="0 0 780 310" role="img" aria-label="Bitrates of 1080p video at 30 frames per second: 1492 megabits per second raw, 746 as 4:2:0, 330 and 220 for ProRes, 8 for H.264">
  <path class="grid" d="M190.0 24V262"/>
  <text class="t2" x="190" y="280" text-anchor="middle">0.1</text>
  <path class="grid" d="M287.8 24V262"/>
  <text class="t2" x="287.778" y="280" text-anchor="middle">1</text>
  <path class="grid" d="M385.6 24V262"/>
  <text class="t2" x="385.556" y="280" text-anchor="middle">10</text>
  <path class="grid" d="M483.3 24V262"/>
  <text class="t2" x="483.333" y="280" text-anchor="middle">100</text>
  <path class="grid" d="M581.1 24V262"/>
  <text class="t2" x="581.111" y="280" text-anchor="middle">1,000</text>
  <text x="180" y="49" text-anchor="end">RGB, uncompressed</text>
  <rect class="w3" x="190" y="30" width="408.1" height="27"/>
  <text class="t2" x="605.102" y="48">1,492 Mb/s · 11.2 GB/min</text>
  <text x="180" y="88" text-anchor="end">4:2:0, uncompressed</text>
  <rect class="w3" x="190" y="69" width="378.7" height="27"/>
  <text class="t2" x="575.668" y="87">746 Mb/s · 5.6 GB/min</text>
  <text x="180" y="127" text-anchor="end">ProRes 4444</text>
  <rect class="w2" x="190" y="108" width="344" height="27"/>
  <text class="t2" x="541.032" y="126">330 Mb/s · 2.5 GB/min</text>
  <text x="180" y="166" text-anchor="end">ProRes 422 HQ</text>
  <rect class="w2" x="190" y="147" width="326.8" height="27"/>
  <text class="t2" x="523.815" y="165">220 Mb/s · 1.6 GB/min</text>
  <text x="180" y="205" text-anchor="end">H.264, YouTube upload</text>
  <rect class="w1" x="190" y="186" width="186.1" height="27"/>
  <text class="t2" x="383.08" y="204">8 Mb/s · 60 MB/min</text>
  <text x="180" y="244" text-anchor="end">AAC stereo audio</text>
  <rect class="w4" x="190" y="225" width="27.7" height="27"/>
  <text class="t2" x="224.701" y="243">0.192 Mb/s · 1.4 MB/min</text>
  <text class="t2" x="410" y="300" text-anchor="middle">megabits per second, log scale</text>
</svg>
<figcaption>1080p at 29.97 fps, 8-bit where uncompressed. ProRes figures are Apple's published targets and the H.264 figure is YouTube's recommended upload rate for SDR. Delivery codecs discard over 99% of the raw signal, so they are where a workflow should end, never where it should branch.</figcaption>
</figure>

A minute of ProRes is large but affordable, and it survives several rounds of grading. A minute of delivery H.264 has already had almost everything removed, and each new encode removes more. Hosted video models usually return a compressed MP4. Treat that file as the master, keep it untouched, and move to ProRes or a PNG sequence for editing.

### Colour sampling

Video formats usually store colour at lower resolution than brightness, because the eye resolves it less finely.

<figure class="fig">
<svg viewBox="0 0 720 248" role="img" aria-label="Four by four pixel blocks showing one brightness sample per pixel and progressively fewer colour samples in 4:4:4, 4:2:2 and 4:2:0">
  <text class="th" x="120" y="20" text-anchor="middle">4:4:4</text>
  <rect class="w2" x="41.5" y="35.5" width="37" height="37" rx="4"/>
  <rect class="w2" x="81.5" y="35.5" width="37" height="37" rx="4"/>
  <rect class="w2" x="121.5" y="35.5" width="37" height="37" rx="4"/>
  <rect class="w2" x="161.5" y="35.5" width="37" height="37" rx="4"/>
  <rect class="w2" x="41.5" y="75.5" width="37" height="37" rx="4"/>
  <rect class="w2" x="81.5" y="75.5" width="37" height="37" rx="4"/>
  <rect class="w2" x="121.5" y="75.5" width="37" height="37" rx="4"/>
  <rect class="w2" x="161.5" y="75.5" width="37" height="37" rx="4"/>
  <rect class="w2" x="41.5" y="115.5" width="37" height="37" rx="4"/>
  <rect class="w2" x="81.5" y="115.5" width="37" height="37" rx="4"/>
  <rect class="w2" x="121.5" y="115.5" width="37" height="37" rx="4"/>
  <rect class="w2" x="161.5" y="115.5" width="37" height="37" rx="4"/>
  <rect class="w2" x="41.5" y="155.5" width="37" height="37" rx="4"/>
  <rect class="w2" x="81.5" y="155.5" width="37" height="37" rx="4"/>
  <rect class="w2" x="121.5" y="155.5" width="37" height="37" rx="4"/>
  <rect class="w2" x="161.5" y="155.5" width="37" height="37" rx="4"/>
  <circle class="f1" cx="60" cy="54" r="4.5"/>
  <circle class="f1" cx="100" cy="54" r="4.5"/>
  <circle class="f1" cx="140" cy="54" r="4.5"/>
  <circle class="f1" cx="180" cy="54" r="4.5"/>
  <circle class="f1" cx="60" cy="94" r="4.5"/>
  <circle class="f1" cx="100" cy="94" r="4.5"/>
  <circle class="f1" cx="140" cy="94" r="4.5"/>
  <circle class="f1" cx="180" cy="94" r="4.5"/>
  <circle class="f1" cx="60" cy="134" r="4.5"/>
  <circle class="f1" cx="100" cy="134" r="4.5"/>
  <circle class="f1" cx="140" cy="134" r="4.5"/>
  <circle class="f1" cx="180" cy="134" r="4.5"/>
  <circle class="f1" cx="60" cy="174" r="4.5"/>
  <circle class="f1" cx="100" cy="174" r="4.5"/>
  <circle class="f1" cx="140" cy="174" r="4.5"/>
  <circle class="f1" cx="180" cy="174" r="4.5"/>
  <text x="120" y="218" text-anchor="middle">3 bytes per pixel</text>
  <text class="t2" x="120" y="237" text-anchor="middle">PNG, EXR, ProRes 4444</text>
  <text class="th" x="350" y="20" text-anchor="middle">4:2:2</text>
  <rect class="w2" x="271.5" y="35.5" width="77" height="37" rx="4"/>
  <rect class="w2" x="351.5" y="35.5" width="77" height="37" rx="4"/>
  <rect class="w2" x="271.5" y="75.5" width="77" height="37" rx="4"/>
  <rect class="w2" x="351.5" y="75.5" width="77" height="37" rx="4"/>
  <rect class="w2" x="271.5" y="115.5" width="77" height="37" rx="4"/>
  <rect class="w2" x="351.5" y="115.5" width="77" height="37" rx="4"/>
  <rect class="w2" x="271.5" y="155.5" width="77" height="37" rx="4"/>
  <rect class="w2" x="351.5" y="155.5" width="77" height="37" rx="4"/>
  <circle class="f1" cx="290" cy="54" r="4.5"/>
  <circle class="f1" cx="330" cy="54" r="4.5"/>
  <circle class="f1" cx="370" cy="54" r="4.5"/>
  <circle class="f1" cx="410" cy="54" r="4.5"/>
  <circle class="f1" cx="290" cy="94" r="4.5"/>
  <circle class="f1" cx="330" cy="94" r="4.5"/>
  <circle class="f1" cx="370" cy="94" r="4.5"/>
  <circle class="f1" cx="410" cy="94" r="4.5"/>
  <circle class="f1" cx="290" cy="134" r="4.5"/>
  <circle class="f1" cx="330" cy="134" r="4.5"/>
  <circle class="f1" cx="370" cy="134" r="4.5"/>
  <circle class="f1" cx="410" cy="134" r="4.5"/>
  <circle class="f1" cx="290" cy="174" r="4.5"/>
  <circle class="f1" cx="330" cy="174" r="4.5"/>
  <circle class="f1" cx="370" cy="174" r="4.5"/>
  <circle class="f1" cx="410" cy="174" r="4.5"/>
  <text x="350" y="218" text-anchor="middle">2 bytes per pixel</text>
  <text class="t2" x="350" y="237" text-anchor="middle">ProRes 422, DNxHR HQ</text>
  <text class="th" x="580" y="20" text-anchor="middle">4:2:0</text>
  <rect class="w2" x="501.5" y="35.5" width="77" height="77" rx="4"/>
  <rect class="w2" x="581.5" y="35.5" width="77" height="77" rx="4"/>
  <rect class="w2" x="501.5" y="115.5" width="77" height="77" rx="4"/>
  <rect class="w2" x="581.5" y="115.5" width="77" height="77" rx="4"/>
  <circle class="f1" cx="520" cy="54" r="4.5"/>
  <circle class="f1" cx="560" cy="54" r="4.5"/>
  <circle class="f1" cx="600" cy="54" r="4.5"/>
  <circle class="f1" cx="640" cy="54" r="4.5"/>
  <circle class="f1" cx="520" cy="94" r="4.5"/>
  <circle class="f1" cx="560" cy="94" r="4.5"/>
  <circle class="f1" cx="600" cy="94" r="4.5"/>
  <circle class="f1" cx="640" cy="94" r="4.5"/>
  <circle class="f1" cx="520" cy="134" r="4.5"/>
  <circle class="f1" cx="560" cy="134" r="4.5"/>
  <circle class="f1" cx="600" cy="134" r="4.5"/>
  <circle class="f1" cx="640" cy="134" r="4.5"/>
  <circle class="f1" cx="520" cy="174" r="4.5"/>
  <circle class="f1" cx="560" cy="174" r="4.5"/>
  <circle class="f1" cx="600" cy="174" r="4.5"/>
  <circle class="f1" cx="640" cy="174" r="4.5"/>
  <text x="580" y="218" text-anchor="middle">1.5 bytes per pixel</text>
  <text class="t2" x="580" y="237" text-anchor="middle">most JPEG, web and phone video</text>
</svg>
<figcaption>Dots are brightness (luma) samples, tiles are colour (chroma) samples; bytes are at 8 bits. In 4:2:0 four pixels share one colour, which is invisible in most photographs and obvious on thin red text or a hard edge between saturated colours.</figcaption>
</figure>

Phones and browsers expect 4:2:0, so delivery files must use it. ffmpeg, given PNG frames, will otherwise choose a 4:4:4 variant of H.264 that many players show as a black screen or refuse to open. That is why recipes carry `-pix_fmt yuv420p`, or `format=yuv420p` in the filter below. Do graphics and titles before that conversion, at 4:4:4.

### Frame rate

Know the model's native rate: Wan 2.2 A14B works at 16 fps and most others at 24. Playing 16 fps footage at 24 makes it run 1.5 times too fast. To convert properly, interpolate with RIFE or FILM by a whole number and then drop frames: 16 × 3 = 48, and every second frame gives 24. Interpolation guesses motion between frames, so check fast hands and anything passing behind an object.

### Encoding

A compatible H.264 file from frames and a soundtrack:

```bash
ffmpeg -framerate 24 -i frames/%05d.png -i audio.wav \
  -vf "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p" \
  -colorspace bt709 -color_primaries bt709 -color_trc bt709 \
  -c:v libx264 -preset slow -crf 18 \
  -c:a aac -b:a 192k -ar 48000 -movflags +faststart -shortest out.mp4
```

- `crf` sets constant quality. 18 is visually close to the source, 23 is the default, and each step of 6 roughly halves or doubles the size.
- The `bt709` settings matter. Without the scale option ffmpeg converts RGB with the older BT.601 matrix, HD players assume BT.709, and reds and greens shift slightly.
- `+faststart` moves the index to the front of the file so playback can begin before the download ends.

An editing master from the same frames:

```bash
ffmpeg -framerate 24 -i frames/%05d.png -c:v prores_ks -profile:v 3 \
  -vf "scale=out_color_matrix=bt709:out_range=tv,format=yuv422p10le" \
  -colorspace bt709 -color_primaries bt709 -color_trc bt709 master.mov
```

| Need | Use |
|---|---|
| Plays everywhere | H.264 High, 4:2:0, AAC, in MP4 |
| Smaller, recent devices | AV1, or H.265 for Apple devices, with an H.264 fallback |
| Transparency | ProRes 4444 for editing; VP9 with alpha in WebM for Chromium and Firefox |
| Short silent loops | A muted, looping MP4. GIF has 256 colours per frame and is many times larger |
| Game engine | Image sequence or sprite sheet |

**AV2** is final (specification 1.0, May 2026) and aims at roughly 30% lower bitrate than AV1. As of October 2026 no consumer GPU or television decodes it in hardware, and YouTube plans its first web streams for early 2027. It is not yet a delivery choice.

Dark gradients such as skies and fog show **banding** after 8-bit encoding. Adding a little grain before the encode hides it, and 10-bit H.265 or AV1 avoids most of it.

## Audio

Audio models generate a compressed latent and decode it to samples, or predict a spectrogram and run a vocoder.

| Need | Open options (December 2026) | Note |
|---|---|---|
| Music | Stable Audio 3 Small and Medium; ACE-Step 1.5 | Medium runs past six minutes, trained on licensed data, community licence. ACE-Step covers 10 seconds to 10 minutes, MIT |
| Effects | Stable Audio 3 Small SFX | Up to about two minutes |
| Sound for silent video | MMAudio | Follows the frames; joint audio-video models now do this in one pass |
| Speech | F5-TTS and many others | Cloning a voice needs the speaker's consent |

| Use | Format | Settings |
|---|---|---|
| Mixing | WAV or FLAC | 48 kHz, 24-bit; 32-bit float between tools |
| Video soundtrack | AAC | 48 kHz, 192-384 kb/s stereo |
| Web and games | Opus | 96-160 kb/s stereo; always 48 kHz internally |

Match the project's sample rate once, with a good resampler, before mixing. Many models output 16, 24 or 44.1 kHz, and upsampling to 48 kHz does not restore treble that was never generated.

**Loudness** is measured in LUFS, not by peaks. Streaming services turn loud tracks down to a common level: about -14 LUFS for YouTube and Spotify and -16 for Apple Music. Mastering louder gains nothing and costs dynamics. Leave at least 1 dB below full scale (-1 dBTP), because lossy encoding raises peaks.

```bash
ffmpeg -i mix.wav -af loudnorm=I=-14:TP=-1:LRA=11 -ar 48000 -c:a pcm_s24le mix-14.wav
```

This single pass adjusts gain as it goes. For finished music, use the filter's two-pass mode, which measures first and then applies one fixed gain where it can.

For loops, generate more than you need, cut on the beat at a zero crossing, and crossfade a few milliseconds.

## 3D

Image-to-3D models return either a textured mesh or a cloud of Gaussian splats. Meshes can be lit, rigged, collided with and edited. Splats look better for captured scenes but have their lighting baked in.

| Model | Output | Licence |
|---|---|---|
| TRELLIS.2 (Microsoft, 4B) | Mesh with base colour, roughness, metallic and opacity, up to 1536³ | MIT |
| Hunyuan3D 2.1 (Tencent) | Mesh with PBR textures, shape and texture in separate stages | Community; excludes the EU, UK and South Korea |
| Stable Fast 3D (Stability AI) | UV-unwrapped textured mesh in about a second | Community |

Feed them one centred subject, evenly lit, with the background removed. Shadows in the input end up painted on the model.

```mermaid
flowchart LR
    R["Clean reference<br/>image"] --> M["Image-to-3D<br/>model"]
    M --> C["Retopology, UVs,<br/>texture baking"]
    C --> E{"Target"}
    E -->|Web| GLB["GLB + Meshopt<br/>+ KTX2"]
    E -->|Unity, Unreal| FBX["GLB or FBX"]
    E -->|Apple AR| USDZ["USDZ"]
    E -->|Printing| STL["3MF or STL,<br/>watertight"]
```

Do not skip the third step. Generated meshes are dense, evenly triangulated and arbitrarily unwrapped: fine for a render, wasteful in a game and awkward to animate.

- **glTF and GLB** are the default for exchange, with PBR materials built in. Meshopt or Draco compress geometry. KTX2 textures stay compressed on the GPU, which PNG and JPEG textures do not.
- **OpenUSD** suits film and large scenes built from layers. USDZ is its zipped form, used by Apple's AR viewer.
- **FBX** persists for rigs and animation. **OBJ** has no PBR materials in its base specification.
- **3MF** carries units and colour, so it is a better choice than STL for printing.
- **Splats** are commonly raw PLY or compressed SPZ. The glTF extension `KHR_gaussian_splatting` is now ratified by Khronos, which gives them a standard container.

## Provenance and AI Disclosure

Metadata answers two questions: *how was this made*, for you, and *was this made by AI*, for everyone else.

### Reproducibility records

Keep the prompt and negative prompt, model, LoRA and VAE file hashes, sampler, scheduler, steps, guidance, seed, size, and tool versions. ComfyUI writes its whole graph into each PNG, in text chunks named `prompt` and `workflow`; Automatic1111 and Forge write one named `parameters`. Dragging such a PNG into ComfyUI restores the graph.

That metadata is lost the moment someone converts the file, so copy it out as well. This writes a sidecar next to every PNG, keyed by the hash of the file:

```python
import hashlib, json, pathlib
from PIL import Image

for png in pathlib.Path("output").glob("*.png"):
    with Image.open(png) as im:
        record = {
            "file": png.name,
            "sha256": hashlib.sha256(png.read_bytes()).hexdigest(),
            "size": im.size,
            "text": dict(im.text),      # ComfyUI: prompt, workflow. A1111: parameters
        }
    png.with_suffix(".json").write_text(json.dumps(record, indent=2), encoding="utf-8")
```

The same metadata can leak. A shared PNG may reveal private prompts, file paths and client names. Strip it from delivery copies on purpose, not by accident. [Production Pipelines](production-pipelines.html#provenance) automates both sides.

### Disclosure: Content Credentials and watermarks

Three mechanisms are in use, and each fails where another holds.

| | Exact copy | Re-encode or resize | Screenshot | Tells you |
|---|---|---|---|---|
| Plain metadata (EXIF, XMP, IPTC) | Survives | Often lost | Lost | Whatever the last writer typed |
| C2PA Content Credentials | Survives, and tampering shows | Lost, unless the tool signs a new entry | Lost | Who signed, with which tool, and the edit history |
| Invisible watermark (SynthID and others) | Survives | Usually survives | Often survives | That a particular generator made it |

- **C2PA** attaches a cryptographically signed manifest. The IPTC term `trainedAlgorithmicMedia` inside it means "fully AI-generated". The open-source `c2patool` prints a file's manifest: `c2patool image.jpg`.
- **SynthID** is Google's watermark for images, audio, video and text, and other companies have adopted it. Since December 2026 Google's SynthID Detector also reads C2PA credentials.
- **Absence proves nothing.** An unmarked file may come from an open model, from a tool that ignores the standards, or from a camera.

### What the EU requires

Article 50 of the AI Act has applied since 2 August 2026, to anyone whose output is meant for use in the EU.

- **Providers** must make synthetic output detectable by machine. Systems already on the market before that date had until 2 December 2026, a date added by Regulation (EU) 2026/1744. Both dates have now passed.
- **Deployers** must visibly disclose deepfakes, and AI-generated text on matters of public interest unless a human takes editorial responsibility.
- A voluntary **Code of Practice**, published on 10 June 2026 and accepted by the Commission as an adequate way to comply, generally expects two layers: signed metadata and an imperceptible watermark. That matches the table above.

This is an outline, not legal advice. Likeness and consent rules, which matter most for video and voice, are in [Video Generation](video-generation.html#consent-provenance-and-law).

## Previews while sampling

Sampling is iterative, so a rough picture is available long before the end. A tiny approximate decoder such as TAESD turns the unfinished latent into a small image in milliseconds, and ComfyUI streams these previews over its WebSocket (see [Production Pipelines](production-pipelines.html#tracking-progress)). They exist to let you cancel a bad run early. Never save one as the result.

## Text diffusion

Diffusion can also generate text, by starting from masked tokens and refining many positions in parallel. The attraction is speed. Google released **DiffusionGemma** as experimental open weights (Apache 2.0) in June 2026, claiming up to four times faster generation while recommending standard Gemma 4 where quality matters most. **LLaDA** is the main open research line. Inception's commercial **Mercury** API is due to close on 28 December 2026. The output is ordinary text, so nothing about file formats changes. [Language models](../llm/) in general remain autoregressive.

## See also

- [Video Generation](video-generation.html): the models that produce the frames, and what they cost.
- [Production Pipelines](production-pipelines.html): automating exports, metadata and catalogues.
- [Advanced Techniques](advanced-techniques.html): upscaling and few-step models.
- [ComfyUI](comfyui-guide.html): the workflow graphs stored inside your PNGs.
