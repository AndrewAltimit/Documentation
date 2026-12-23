---
layout: docs
title: "AI/ML: Pony & Community Fine-Tunes"
description: "How the large community fine-tunes of SDXL were trained and captioned, the prompt structure each one expects, and what their licenses allow."
permalink: /docs/ai-ml/pony-and-finetunes.html
---

Pony Diffusion, Illustrious, NoobAI and Animagine share one architecture, SDXL, and yet a prompt that works on one can fail on another. The difference lies in their training captions. This page explains how those captions become a prompting dialect, gives the structure each model expects, and covers the licenses, which vary more than people assume.

## Fine-Tunes vs. Base Models

A **base model** is trained from scratch on broad data. A **fine-tune** continues from its weights on a narrower, curated set. The large illustration fine-tunes are unusually heavy: Pony V6 used about 2.6 million images, and Animagine XL 4.0 used 8.4 million images and roughly 2650 GPU-hours. That is enough to replace much of SDXL's visual habit and vocabulary while leaving the network itself untouched.

| Unchanged | Changed |
|-----------|---------|
| U-Net and the two CLIP text encoders' architecture | Default look and subject matter |
| VAE and latent space | Vocabulary: tags, character and series names |
| ControlNet and IP-Adapter compatibility | Prompt convention: score, quality and date tags |
| ~1 MP native size and SDXL aspect buckets | Recommended CFG, sampler and CLIP skip |
| `(tag:1.2)` weighting | Sometimes what the network predicts (noise or velocity) |

### Captions are the interface

A text-to-image model has no notion of "quality" or "anime" as commands. It learns which images appeared with which words. If every highly rated training picture carries the string `score_9` in its caption, then `score_9` becomes a control for the look of highly rated pictures. If none did, the word does nothing. Three rules follow, and they explain nearly everything below:

1. **Use the words that were in the captions.** `masterpiece` helps on Illustrious and is noise on Pony V6.
2. **Use the order they were in.** Models trained with a fixed tag order respond best to it.
3. **Look at how the label was assigned.** A quality tag built from popularity steers toward what was popular, which is not the same as well drawn.

### Lineage

```mermaid
flowchart TD
    SDXL["SDXL 1.0"] --> Pony6["Pony Diffusion V6 XL"]
    SDXL --> Anim["Animagine XL 4.0"]
    SDXL --> Kohaku["Kohaku-XL beta"]
    Kohaku --> Illu0["Illustrious XL v0.1"]
    Illu0 --> IlluN["Illustrious XL v1, v2"]
    Illu0 --> Noob["NoobAI XL"]
    Aura["AuraFlow"] --> Pony7["Pony V7"]
```

Pony V7 stands apart. It is built on AuraFlow, a transformer, and shares nothing with the SDXL family except its name.

## Booru Tag Conventions

These models learned from community image boards such as Danbooru, where volunteers label each picture with a controlled vocabulary of short tags. Prompts are therefore lists of tags rather than sentences.

### Tag syntax

- **Spaces, not underscores.** Boards store `long_hair`, but the captions were written `long hair`. The CLIP tokenizer splits the two differently. Pony's `score_9` tags are the exception and keep their underscores.
- **Escape parentheses.** In `graphite \(medium\)` the backslashes are needed because bare parentheses mean emphasis in ComfyUI and A1111-style interfaces.
- **State the subject count.** `1girl`, `2boys`, `solo` and `no humans` anchor the composition more firmly than a description does.
- **Name a character with its series.** The usual form is `name \(series\)` plus a separate series tag.
- **Artist tags** were trained in some models and removed or obscured in others. Imitating a living artist raises ethical questions and, in some places, legal ones, whatever the model permits. A description of medium and technique (`watercolor \(medium\)`, `limited palette`) usually gives enough control.
- **Mind the length.** CLIP reads 77 tokens at a time, 75 of them usable. Interfaces split longer prompts into chunks, and tags in different chunks influence each other less.

### Prompt structure by family

<figure class="fig fig--wide">
<svg viewBox="0 0 720 278" role="img" aria-label="The order of prompt parts expected by SDXL base, Pony V6, Illustrious, NoobAI and Animagine">
  <rect class="w2" x="120" y="8" width="12" height="12" rx="2"/>
  <text class="t2" x="137" y="19">Quality</text>
  <rect class="w4" x="198" y="8" width="12" height="12" rx="2"/>
  <text class="t2" x="215" y="19">Source / rating</text>
  <rect class="w1" x="324" y="8" width="12" height="12" rx="2"/>
  <text class="t2" x="341" y="19">Subject count</text>
  <rect class="w5" x="438" y="8" width="12" height="12" rx="2"/>
  <text class="t2" x="455" y="19">Character, series</text>
  <rect class="w3" x="576" y="8" width="12" height="12" rx="2"/>
  <text class="t2" x="593" y="19">Description</text>
  <text class="th" x="110" y="60" text-anchor="end">SDXL base</text>
  <rect class="w3" x="120" y="40" width="542" height="31" rx="3"/>
  <text class="t2" x="391" y="60" text-anchor="middle">a girl with long blue hair in a school uniform, clean line art</text>
  <text class="th" x="110" y="104" text-anchor="end">Pony V6</text>
  <rect class="w2" x="120" y="84" width="202" height="31" rx="3"/>
  <text class="t2" x="221" y="104" text-anchor="middle">score_9, score_8_up, ... score_4_up</text>
  <rect class="w4" x="325" y="84" width="127" height="31" rx="3"/>
  <text class="t2" x="388.5" y="104" text-anchor="middle">source_, rating_safe</text>
  <rect class="w1" x="455" y="84" width="65" height="31" rx="3"/>
  <text class="t2" x="487.5" y="104" text-anchor="middle">1girl, solo</text>
  <rect class="w3" x="523" y="84" width="139" height="31" rx="3"/>
  <text class="t2" x="592.5" y="104" text-anchor="middle">tags and sentences</text>
  <text class="th" x="110" y="148" text-anchor="end">Illustrious</text>
  <rect class="w2" x="120" y="128" width="167" height="31" rx="3"/>
  <text class="t2" x="203.5" y="148" text-anchor="middle">masterpiece, best quality</text>
  <rect class="w1" x="290" y="128" width="82" height="31" rx="3"/>
  <text class="t2" x="331" y="148" text-anchor="middle">1girl, solo</text>
  <rect class="w5" x="375" y="128" width="117" height="31" rx="3"/>
  <text class="t2" x="433.5" y="148" text-anchor="middle">name, series</text>
  <rect class="w3" x="495" y="128" width="167" height="31" rx="3"/>
  <text class="t2" x="578.5" y="148" text-anchor="middle">general tags</text>
  <text class="th" x="110" y="192" text-anchor="end">NoobAI</text>
  <rect class="w2" x="120" y="172" width="212" height="31" rx="3"/>
  <text class="t2" x="226" y="192" text-anchor="middle">masterpiece, ..., newest, highres</text>
  <rect class="w4" x="335" y="172" width="39" height="31" rx="3"/>
  <text class="t2" x="354.5" y="192" text-anchor="middle">safe</text>
  <rect class="w1" x="377" y="172" width="69" height="31" rx="3"/>
  <text class="t2" x="411.5" y="192" text-anchor="middle">1girl, solo</text>
  <rect class="w5" x="449" y="172" width="87" height="31" rx="3"/>
  <text class="t2" x="492.5" y="192" text-anchor="middle">name, series</text>
  <rect class="w3" x="539" y="172" width="123" height="31" rx="3"/>
  <text class="t2" x="600.5" y="192" text-anchor="middle">general tags</text>
  <text class="th" x="110" y="236" text-anchor="end">Animagine 4.0</text>
  <rect class="w1" x="120" y="216" width="72" height="31" rx="3"/>
  <text class="t2" x="156" y="236" text-anchor="middle">1girl, solo</text>
  <rect class="w5" x="195" y="216" width="92" height="31" rx="3"/>
  <text class="t2" x="241" y="236" text-anchor="middle">name, series</text>
  <rect class="w4" x="290" y="216" width="39" height="31" rx="3"/>
  <text class="t2" x="309.5" y="236" text-anchor="middle">safe</text>
  <rect class="w3" x="332" y="216" width="115" height="31" rx="3"/>
  <text class="t2" x="389.5" y="236" text-anchor="middle">general tags</text>
  <rect class="w2" x="450" y="216" width="212" height="31" rx="3"/>
  <text class="t2" x="556" y="236" text-anchor="middle">masterpiece, high score, ...</text>
  <text class="t2" x="120" y="268">start of prompt</text>
  <text class="t2" x="662" y="268" text-anchor="end">end</text>
</svg>
<figcaption>The same request in five dialects. The parts are nearly the same; the order and the quality vocabulary are not. Animagine wants its quality tags last, the others first.</figcaption>
</figure>

Written out for one request:

| Model | Prompt |
|-------|--------|
| SDXL base | `anime illustration of a girl with long blue hair in a school uniform, clean line art` |
| Pony V6 | `score_9, score_8_up, score_7_up, score_6_up, score_5_up, score_4_up, source_anime, rating_safe, 1girl, solo, long hair, blue hair, school uniform` |
| Illustrious XL | `masterpiece, best quality, 1girl, solo, long hair, blue hair, school uniform` |
| NoobAI XL | `masterpiece, best quality, newest, absurdres, highres, safe, 1girl, solo, long hair, blue hair, school uniform` |
| Animagine XL 4.0 | `1girl, solo, safe, long hair, blue hair, school uniform, masterpiece, high score, great score, absurdres` |

### Rating tags

The source boards rate every image for audience, and those ratings are in the captions. Training sets were often balanced across ratings, so these models do **not** default to content suitable for everyone. State the general-audience tag explicitly (`rating_safe` on Pony, `safe` on NoobAI and Animagine) and put `nsfw` in the negative prompt. For anything public, treat the prompt as a preference and not as a safeguard: run a separate safety classifier on the outputs, or use a base model trained on filtered data.

## Pony Diffusion V6 XL

Released by PurpleSmartAI in early 2024 for cartoon, anime and animal-character illustration. It has a very large library of LoRAs and introduced the score convention.

| Property | Value |
|----------|-------|
| Training data | ~2.6M images ranked by an aesthetic model, balanced across four source styles |
| Captions | Tags on every image; detailed natural-language captions on about half |
| CLIP skip | **2**, required; for SDXL this is already the default in ComfyUI and diffusers |
| Sampler | Euler a, 25 steps, around CFG 7 |
| Negative prompt | Usually unnecessary |

### The `score_*` system

An aesthetic classifier rated every training image and the rating was written into its caption. The recommended prefix is the full string:

```text
score_9, score_8_up, score_7_up, score_6_up, score_5_up, score_4_up
```

The redundancy is an accident that became part of the model. The intention was that `score_8_up` would mean "eight or better", but good images received the whole chain in their captions, so the network learned the complete string as one signal. `score_9` alone is much weaker. The lesson for anyone preparing a dataset is that labels which always occur together are learned together.

`source_anime`, `source_cartoon`, `source_furry` and `source_pony` choose among the four source styles. Artist names were removed from the captions.

### Pony V7

V7 (October 2025) is a roughly 7B-parameter flow-matching model based on AuraFlow, trained on about 10M images selected from more than 30M, all with both captions and tags. It takes natural language in a fixed order: special tags, factual description, stylistic description, then extra tags. It works from 768 to 1536 px and wants at least 30 steps.

Its own model card is frank about weaknesses: score tags do much less than in V6, and small details and faces can degrade. A V7.1 was announced to address this; we found no release as of December 2026. **SDXL LoRAs, ControlNets and IP-Adapters do not work on V7.**

## Illustrious XL

From OnomaAI Research (September 2024), trained on Danbooru with an accompanying paper. It is known for recognizing tags reliably without any score prefix.

- **Prompting:** plain tags, with `masterpiece, best quality` in front and `worst quality, low quality` in the negative.
- **Versions:** v0.1 is the base most community merges, and NoobAI, build on. v1.0 raised the native size to 1536 px, and v2.0 added more natural-language captions.
- **Settings:** CFG 4-7, 20-30 steps, Euler a or DPM++ 2M.

Many popular checkpoints labelled "Illustrious" are merges. Their prompting follows this section, but read the merge's own page for sampler settings.

## NoobAI XL

Laxhar Lab continued from Illustrious v0.1 on the full Danbooru set, up to October 2024, plus a second board, e621. Two properties make it worth studying even if you never run it.

### Quality as a percentile

Its card says exactly how the quality tags were assigned: images were ranked by popularity after correcting for source and age, and each band received a word.

<figure class="fig">
<svg viewBox="0 0 720 132" role="img" aria-label="Percentile bands from 0 to 100 mapped to NoobAI quality tags">
  <rect class="w2" x="50" y="40" width="186" height="40" rx="0"/>
  <text x="143" y="65" text-anchor="middle">worst quality</text>
  <rect class="w4" x="236" y="40" width="186" height="40" rx="0"/>
  <text x="329" y="65" text-anchor="middle">normal quality</text>
  <rect class="w3" x="422" y="40" width="155" height="40" rx="0"/>
  <text x="499.5" y="65" text-anchor="middle">good quality</text>
  <rect class="w5" x="577" y="40" width="62" height="40" rx="0"/>
  <text x="608" y="65" text-anchor="middle">best</text>
  <rect class="w1" x="639" y="40" width="31" height="40" rx="0"/>
  <text class="th" x="670" y="28" text-anchor="end">masterpiece</text>
  <text class="t2" x="50" y="98" text-anchor="middle">0</text>
  <text class="t2" x="236" y="98" text-anchor="middle">30</text>
  <text class="t2" x="422" y="98" text-anchor="middle">60</text>
  <text class="t2" x="577" y="98" text-anchor="middle">85</text>
  <text class="t2" x="639" y="98" text-anchor="middle">95</text>
  <text class="t2" x="676" y="98" text-anchor="middle">100</text>
  <text x="360" y="122" text-anchor="middle">popularity percentile within the dataset, after correcting for age</text>
</svg>
<figcaption>NoobAI quality tags are ranks, not judgements of craft. <code>best quality</code> covers the 85th to 95th percentile, and only the top twentieth of the dataset was captioned <code>masterpiece</code>.</figcaption>
</figure>

A separate pair, `very awa` and `worst aesthetic`, marks the top and bottom 5% by an automatic aesthetic scorer. **Period tags** set the era of the style: `old` (2005-2010), `early` (2011-2014), `mid` (2014-2017), `recent` (2018-2020), `newest` (2021-2024), or `year 2023` for a single year.

### Epsilon and v-prediction

NoobAI ships in two lines. The epsilon version predicts noise, like SDXL. The **v-prediction** version predicts a mix of noise and image, and was trained with a noise schedule that ends at **zero terminal SNR**. The motive is a flaw in SDXL's own schedule:

<figure class="fig">
<svg viewBox="0 0 720 292" role="img" aria-label="Signal amplitude against timestep for the SDXL schedule, ending at 0.068, and the rescaled schedule, ending at zero">
  <path class="grid" d="M60 140H660"/>
  <path class="grid" d="M60 40H660"/>
  <path class="axis" d="M60 240H660"/>
  <text class="t2" x="52" y="244" text-anchor="end">0</text>
  <text class="t2" x="52" y="144" text-anchor="end">0.5</text>
  <text class="t2" x="52" y="44" text-anchor="end">1</text>
  <text class="t2" x="60" y="258" text-anchor="middle">0</text>
  <text class="t2" x="210" y="258" text-anchor="middle">250</text>
  <text class="t2" x="360" y="258" text-anchor="middle">500</text>
  <text class="t2" x="510" y="258" text-anchor="middle">750</text>
  <text class="t2" x="659.4" y="258" text-anchor="middle">999</text>
  <path class="s1" d="M60.0 40.1L75.0 42.4L90.0 44.9L105.0 47.7L120.0 50.9L135.0 54.3L150.0 58.0L165.0 62.1L180.0 66.4L195.0 71.0L210.0 75.8L225.0 81.0L240.0 86.3L255.0 91.9L270.0 97.7L285.0 103.6L300.0 109.7L315.0 115.9L330.0 122.2L345.0 128.5L360.0 134.9L375.0 141.2L390.0 147.5L405.0 153.7L420.0 159.8L435.0 165.8L450.0 171.6L465.0 177.2L480.0 182.5L495.0 187.7L510.0 192.6L525.0 197.2L540.0 201.6L555.0 205.7L570.0 209.5L585.0 213.0L600.0 216.2L615.0 219.2L630.0 221.8L645.0 224.3L659.4 226.3"/>
  <path class="s2" d="M60.0 40.1L75.0 42.5L90.0 45.3L105.0 48.3L120.0 51.7L135.0 55.3L150.0 59.3L165.0 63.7L180.0 68.3L195.0 73.2L210.0 78.5L225.0 83.9L240.0 89.7L255.0 95.7L270.0 101.9L285.0 108.3L300.0 114.8L315.0 121.5L330.0 128.2L345.0 135.0L360.0 141.8L375.0 148.6L390.0 155.4L405.0 162.0L420.0 168.6L435.0 175.0L450.0 181.2L465.0 187.2L480.0 193.0L495.0 198.5L510.0 203.8L525.0 208.8L540.0 213.4L555.0 217.8L570.0 221.9L585.0 225.7L600.0 229.1L615.0 232.3L630.0 235.2L645.0 237.8L659.4 240.0"/>
  <text x="418" y="140">SDXL schedule</text>
  <text x="300" y="186" text-anchor="end">zero terminal SNR</text>
  <path class="edge" d="M306 180L364 147"/>
  <text x="660" y="178" text-anchor="end">6.8% of the image</text>
  <text x="660" y="196" text-anchor="end">is still there</text>
  <text x="360" y="282" text-anchor="middle">training timestep</text>
  <text class="t2" x="60" y="26">share of signal kept</text>
</svg>
<figcaption>The amplitude of the clean image left in the noisy input. SDXL never sees pure noise in training, but sampling starts from it, so the model expects a faint average brightness that is not there. Rescaling the schedule to end at zero removes the mismatch.</figcaption>
</figure>

Because of that leftover signal, SDXL pulls every picture toward medium brightness. A night scene comes out grey. Training the last step on true noise fixes it, and v-prediction is needed there, since predicting the noise in an input that is *only* noise would teach nothing.

The sampler has to match. In ComfyUI use a `ModelSamplingDiscrete` node with `v_prediction` and `zsnr` on, unless the checkpoint metadata sets it for you. In diffusers:

```python
from diffusers import EulerDiscreteScheduler

pipe.scheduler = EulerDiscreteScheduler.from_config(
    pipe.scheduler.config,
    prediction_type="v_prediction",
    rescale_betas_zero_snr=True,
)
```

Loading a v-prediction file with epsilon settings gives washed-out noise, which is the quickest way to recognize the mistake.

| Setting (V-Pred 1.0 card) | Value |
|---------|-------|
| Resolution | ~1 MP, 832×1216 preferred |
| Steps, CFG | 28-35 steps, CFG 4-5 |
| Sampler | Euler only |
| Prefix | `masterpiece, best quality, newest, absurdres, highres, safe,` |

## Animagine XL

Cagliostro Research Lab's series. Version 4.0 (January 2025, refined as "4.0 Opt" that February) was retrained from SDXL 1.0 instead of continuing version 3, on 8.4M images with a cut-off of 7 January 2025.

- **Structure:** subject count, character, series, rating, everything else, then **quality tags last**.
- **Quality tags:** `masterpiece, high score, great score, absurdres`; in the negative, `low score, bad score, average score` with `worst quality, low quality, lowres`.
- **Settings:** CFG 5, 28 steps, Euler a.

## Comparing the Families

| | Pony V6 XL | Illustrious XL v0.1 | NoobAI XL | Animagine XL 4.0 |
|--|-----------|----------------|-----------|------------------|
| Starts from | SDXL | Kohaku-XL beta | Illustrious v0.1 | SDXL |
| Prediction | epsilon | epsilon | epsilon or v | epsilon |
| Quality tags | `score_*`, first | conventional, first | percentile, first | score words, last |
| CLIP skip | 2 | 1-2 | 1-2 | default |
| CFG | ~7 | 4-7 | 4-5 | 5 |

## Licensing

This is where the families differ most. Checked in December 2026; read the current text before you rely on it.

| Model | License | Selling images | Hosting it for others |
|-------|---------|----------------|-----------------------|
| Animagine XL 4.0 | Open RAIL++-M | Allowed | Allowed, with use restrictions |
| Illustrious XL v0.1 | Fair AI Public License 1.0-SD | Not restricted | Allowed; modified models must be shared under the same terms |
| Illustrious XL v2.0 | Open RAIL-M | Allowed | Allowed, with use restrictions |
| NoobAI XL | Fair AI license plus its own terms | **Prohibited** | **Commercial use prohibited** |
| Pony V6 XL | Modified Fair AI license | Ask the author for commercial use | Not on monetized services without permission |
| Pony V7 | Pony License | Allowed, except companies with revenue over 1M and professional video production | Not without a commercial license |

Two traps deserve attention. NoobAI's card forbids commercial use of the model, its derivatives **and the images it produces**, which is stricter than the license it starts from. And terms follow derivatives: a merge that contains NoobAI or Pony weights carries their restrictions even if its download page does not say so. For commercial work start from a model whose whole ancestry you can name.

A license covers the model only. Rights in a depicted character or trademark belong to someone else, whichever model drew it.

## Choosing a Fine-Tune

| Situation | Choice |
|-----------|--------|
| Commercial illustration on SDXL | Animagine XL 4.0 |
| Broad tag knowledge, community merges | Illustrious XL |
| Dark or high-contrast scenes, non-commercial | NoobAI XL v-prediction |
| You depend on an existing Pony LoRA | Pony V6 XL |
| Photographs, long sentences, lettering | A base model such as [FLUX](flux-guide.html) |

## Cross-Compatibility

SDXL add-ons *load* on every SDXL fine-tune, because the tensors have the same shapes. Whether they *look right* depends on how far the weights have drifted apart.

| You have | On Pony V6 | On Illustrious or NoobAI | On Pony V7 |
|----------|-----------|--------------------------|-----------|
| SDXL ControlNet or IP-Adapter | Works, sometimes weaker | Works, sometimes weaker | No |
| LoRA trained on stock SDXL | Often off-style | Often off-style | No |
| LoRA trained on Pony V6 | Best | Usually degraded | No |
| LoRA trained on Illustrious or NoobAI | Usually degraded | Best | No |
| SD 1.5, SD3.5 or FLUX add-on | No | No | No |

Illustrious and NoobAI share the v0.1 root, so LoRAs usually move between them. The same idea guides training: train a LoRA on the common ancestor of the checkpoints you want to use it with. See [LoRA Training](lora-training.html).

## See also

- [SDXL](sdxl-guide.html): the architecture these models share
- [LoRA Training](lora-training.html): captioning and training on top of a fine-tune
- [Diffusion Fundamentals](stable-diffusion-fundamentals.html): noise schedules, epsilon and v-prediction
- [Base Models Compared](base-models-comparison.html): when not to use an SDXL derivative
