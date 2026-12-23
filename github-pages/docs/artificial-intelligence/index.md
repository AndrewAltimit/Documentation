---
layout: docs
title: Artificial Intelligence
description: "Where to start with AI on this site: the learning theory and algorithms, language models and agents, and image and video generation."
---

Artificial intelligence is the engineering of systems that perceive, predict, plan, generate language and images, and act toward goals. Nearly all of it today is **machine learning**: behaviour fitted to data instead of written as rules. Most of that is **deep learning**, which uses many-layered neural networks, and the systems in the news are **foundation models**, single large networks pretrained on broad data and then adapted to many tasks.

<figure class="fig fig--wide">
<svg viewBox="0 0 760 400" role="img" aria-label="Timeline from 1950 to 2026 in four lanes: symbolic AI, statistical machine learning, deep learning, and foundation models, with landmark systems">
<path class="grid" d="M150 26V366"/>
<text x="150" y="384" class="t2" text-anchor="middle">1950</text>
<path class="grid" d="M227 26V366"/>
<text x="226.6" y="384" class="t2" text-anchor="middle">1960</text>
<path class="grid" d="M303 26V366"/>
<text x="303.2" y="384" class="t2" text-anchor="middle">1970</text>
<path class="grid" d="M380 26V366"/>
<text x="379.9" y="384" class="t2" text-anchor="middle">1980</text>
<path class="grid" d="M456 26V366"/>
<text x="456.5" y="384" class="t2" text-anchor="middle">1990</text>
<path class="grid" d="M533 26V366"/>
<text x="533.1" y="384" class="t2" text-anchor="middle">2000</text>
<path class="grid" d="M610 26V366"/>
<text x="609.7" y="384" class="t2" text-anchor="middle">2010</text>
<path class="grid" d="M686 26V366"/>
<text x="686.4" y="384" class="t2" text-anchor="middle">2020</text>
<text x="8" y="64" class="th">Symbolic AI</text>
<text x="8" y="82" class="t2">rules and search</text>
<rect class="w4" x="195.97" y="64" width="544.03" height="14" rx="3"/>
<circle class="f4" cx="196" cy="71" r="5"/>
<text x="196" y="56" text-anchor="middle">Dartmouth</text>
<circle class="f4" cx="379.9" cy="71" r="5"/>
<text x="379.9" y="56" text-anchor="middle">expert systems</text>
<circle class="f4" cx="510.1" cy="71" r="5"/>
<text x="510.1" y="56" text-anchor="middle">Deep Blue</text>
<text x="8" y="148" class="th">Statistical ML</text>
<text x="8" y="166" class="t2">learn from examples</text>
<rect class="w2" x="211.3" y="148" width="528.7" height="14" rx="3"/>
<circle class="f2" cx="211.3" cy="155" r="5"/>
<text x="211.3" y="140" text-anchor="middle">perceptron</text>
<circle class="f2" cx="494.8" cy="155" r="5"/>
<text x="494.8" y="140" text-anchor="middle">SVM</text>
<circle class="f2" cx="540.8" cy="155" r="5"/>
<text x="540.8" y="180" text-anchor="middle">random forest</text>
<circle class="f2" cx="655.7" cy="155" r="5"/>
<text x="655.7" y="140" text-anchor="middle">XGBoost</text>
<text x="8" y="232" class="th">Deep learning</text>
<text x="8" y="250" class="t2">learned features</text>
<rect class="w1" x="425.84" y="232" width="314.16" height="14" rx="3"/>
<circle class="f1" cx="425.8" cy="239" r="5"/>
<text x="425.8" y="224" text-anchor="middle">backprop</text>
<circle class="f1" cx="517.8" cy="239" r="5"/>
<text x="517.8" y="224" text-anchor="middle">LeNet</text>
<circle class="f1" cx="625.1" cy="239" r="5"/>
<text x="625.1" y="224" text-anchor="middle">AlexNet</text>
<circle class="f1" cx="655.7" cy="239" r="5"/>
<text x="655.7" y="264" text-anchor="middle">AlphaGo</text>
<circle class="f1" cx="686.4" cy="239" r="5"/>
<text x="686.4" y="224" text-anchor="middle">AlphaFold 2</text>
<text x="8" y="316" class="th">Foundation models</text>
<text x="8" y="334" class="t2">one model, many tasks</text>
<rect class="w3" x="663.38" y="316" width="76.623" height="14" rx="3"/>
<circle class="f3" cx="663.4" cy="323" r="5"/>
<text x="654.4" y="346" text-anchor="end">Transformer</text>
<path class="edge" d="M663 323V342h-5"/>
<circle class="f3" cx="686.4" cy="323" r="5"/>
<text x="677.4" y="310" text-anchor="end">GPT-3</text>
<path class="edge" d="M686 323V306h-5"/>
<circle class="f3" cx="701.7" cy="323" r="5"/>
<text x="692.7" y="294" text-anchor="end">ChatGPT, Stable Diffusion</text>
<path class="edge" d="M702 323V290h-5"/>
<circle class="f3" cx="717" cy="323" r="5"/>
<text x="708" y="362" text-anchor="end">reasoning models</text>
<path class="edge" d="M717 323V358h-5"/>
</svg>
<figcaption>Bars show how long each approach has been in active use, to scale. New approaches were added on top of old ones, and the old ones are still running: search inside chess engines and route planners, boosted trees on tables of business data.</figcaption>
</figure>

The names are nested. Deep learning is one kind of machine learning, and a foundation model is one kind of deep network. Each addition moved work from people to data. In an expert system, people write the rules. In classical machine learning, people choose the features and the rules are fitted. In deep learning the features are fitted too. In a foundation model, even the task is supplied at run time, as a prompt.

## Where to start

| You want to | Start with | Then |
|---|---|---|
| Understand AI without mathematics | [AI Fundamentals](../technology/ai-fundamentals-simple.html) | [Language Models Explained](../technology/ai-lecture-2023.html) |
| Build an application on a language model | [LLMs & Agents](../llm/) | [Prompting & Context](../llm/context-engineering.html), [Retrieval](../llm/retrieval.html), [Evaluation](../llm/evaluation.html) |
| Predict something from a table of data | [Core ML Algorithms](../technology/ai/core-ml-algorithms.html) | [ML Foundations](../technology/ai/ml-foundations.html) for why a good training score can mislead |
| Know how neural networks work | [Architectures](../technology/ai/deep-learning-architectures.html) | [Inside the Transformer](../llm/transformer-internals.html), [Deep Learning Theory](../technology/ai/deep-learning-theory.html) |
| Generate or edit images | [Diffusion Fundamentals](../ai-ml/stable-diffusion-fundamentals.html) | [ComfyUI](../ai-ml/comfyui-guide.html), [LoRA Training](../ai-ml/lora-training.html) |
| Run models in production | [Inference & Serving](../llm/inference.html) | [Production ML](../ai-ml/mlops-production.html), [Model Compression](../ai-ml/model-compression.html) |
| Follow the proofs | [Mathematics of AI](../advanced/ai-mathematics/) | [Deep Learning Theory](../technology/ai/deep-learning-theory.html) |

## Everything in this section

{% include section-map.html id="ai" %}

## How a foundation model is made

Language models and image generators go through the same stages, and most of their habits can be traced to one of them.

```mermaid
flowchart LR
    Data["Broad data"] --> Pre["Pretraining:<br/>predict what is missing"]
    Pre --> Post["Post-training:<br/>shape the behaviour"]
    Post --> Inf["Inference:<br/>sample and serve"]
    Inf --> Sys["System:<br/>retrieval, tools, checks"]
    Sys -. "failures become<br/>tests and data" .-> Post
```

1. **Pretraining** fits a large network to a self-supervised objective: predict the next token of text, or the noise added to an image. Almost all of the model's knowledge comes from here, which is why it has a cutoff date and why rare facts are shaky. See [Pretraining & Scaling](../llm/pretraining-and-scaling.html).
2. **Post-training** turns a predictor into something usable, first with example conversations, then by rewarding preferred or verifiably correct answers. Reinforcement learning on checkable problems is what produced reasoning models. See [Post-Training & Reasoning](../llm/post-training.html).
3. **Inference** runs the fixed weights. Spending more computation per answer can improve it; quantization, distillation, and caching make it cheaper.
4. **The system around the model** supplies what the weights lack: current documents through [retrieval](../llm/retrieval.html), the ability to act through [tools and agents](../llm/agents.html), and [evaluation](../llm/evaluation.html) to show whether any of it works.

## The field in December 2026

- **Reasoning at inference time is standard.** OpenAI's o1 (September 2024) and the open-weight DeepSeek-R1 (January 2025), which published its training recipe, established models that work through a problem at length before answering. Many APIs let the caller set how much.
- **Models operate software.** They call APIs, write and run code, and work through multi-step tasks. The Model Context Protocol, released by Anthropic in November 2024 and given to the Linux Foundation's Agentic AI Foundation in December 2025, is a widely used interface between models and tools. Reliability over long tasks and [prompt injection](../llm/agents.html#permissions-and-prompt-injection) remain unsolved.
- **One architecture covers most media.** Transformers handle text, images, audio, and video. In image generation, diffusion transformers trained with flow matching (SD3, FLUX) have displaced the U-Nets of earlier Stable Diffusion versions.
- **Classical methods have not gone away.** On tables of business data, gradient-boosted trees are still the baseline to beat, although pretrained [tabular models](../technology/ai/core-ml-algorithms.html#tabular-foundation-models) now compete.
- **Regulation is phasing in.** The EU AI Act has applied to general-purpose models since August 2025, and its transparency rules since August 2026. An amending regulation in force since 27 July 2026 moved the high-risk obligations to 2 December 2027 for stand-alone systems and 2 August 2028 for AI built into regulated products. See [Frontier Research & Ethics](../technology/ai/frontier-and-ethics.html).

Leading models and benchmark scores change every few months, so these pages describe mechanisms and name products only as dated examples.

## See also

- [Statistical Mechanics](../physics/statistical-mechanics/): the physics behind energy-based and diffusion models.
- [Probability & Statistics](../math/probability-and-statistics.html) and [Optimization](../math/optimization.html): the mathematics these pages assume.
- [Game AI](../ai-ml/game-ai.html): search, planning, and behaviour trees, the symbolic side of the field in daily use.
