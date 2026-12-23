---
layout: docs
title: "LLMs & Agents"
description: "How large language models are built, run, supplied with context, turned into agents and evaluated."
permalink: /docs/llm/
---

A large language model (LLM) is a neural network trained to predict the next token of text. A token is a word or a piece of one. Given everything so far, the model outputs a probability for every token in its vocabulary; one is chosen, appended, and the process repeats. Chat, translation, code, tool calls and long chains of reasoning are all produced by this one loop.

Two facts explain most of how these systems behave:

- **The weights are frozen.** Training happens once. A deployed model does not learn from your conversation. What it appears to remember is text that the application puts back into its input.
- **The context is everything else.** Instructions, documents, earlier turns and tool results all arrive as tokens in one sequence. Building a product on an LLM is mostly the work of deciding what goes into that sequence and what to do with what comes out.

## From raw text to a working agent

<figure class="fig fig--wide">
<svg viewBox="0 0 724 436" role="img" aria-label="Lifecycle of a language model from data collection through pretraining, extension and post-training to serving, context assembly and an agent loop">
<defs><marker id="lc" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10Z"/></marker></defs>
<rect class="w3" x="8" y="34" width="166" height="92" rx="5"/>
<text x="91" y="60" class="th" text-anchor="middle">1. Collect</text>
<text x="91" y="84" class="t2" text-anchor="middle">252.6B web documents</text>
<text x="91" y="104" class="t2" text-anchor="middle">filtered to a 5.9T-token mix</text>
<path class="edge" d="M91 126V150" marker-end="url(#lc)"/>
<text x="91" y="167" text-anchor="middle">Dataset</text>
<path class="edge" d="M174 80H185" marker-end="url(#lc)"/>
<rect class="w1" x="187" y="34" width="166" height="92" rx="5"/>
<text x="270" y="60" class="th" text-anchor="middle">2. Pretrain</text>
<text x="270" y="84" class="t2" text-anchor="middle">5.5T tokens, about 45 days</text>
<text x="270" y="104" class="t2" text-anchor="middle">512, then 1,024 H100s</text>
<path class="edge" d="M270 126V150" marker-end="url(#lc)"/>
<text x="270" y="167" text-anchor="middle">Base model</text>
<path class="edge" d="M353 80H364" marker-end="url(#lc)"/>
<rect class="w1" x="366" y="34" width="166" height="92" rx="5"/>
<text x="449" y="60" class="th" text-anchor="middle">3. Extend</text>
<text x="449" y="84" class="t2" text-anchor="middle">2 x 100B curated, 100B long</text>
<text x="449" y="104" class="t2" text-anchor="middle">2.5 days; context 8K to 65K</text>
<path class="edge" d="M449 126V150" marker-end="url(#lc)"/>
<text x="449" y="167" text-anchor="middle">Better base</text>
<path class="edge" d="M532 80H543" marker-end="url(#lc)"/>
<rect class="w2" x="545" y="34" width="166" height="92" rx="5"/>
<text x="628" y="60" class="th" text-anchor="middle">4. Post-train</text>
<text x="628" y="84" class="t2" text-anchor="middle">2.25M examples, 200K pairs,</text>
<text x="628" y="104" class="t2" text-anchor="middle">105K RL prompts; 9 days</text>
<path class="edge" d="M628 126V150" marker-end="url(#lc)"/>
<text x="628" y="167" text-anchor="middle">Reasoning model</text>
<text x="8" y="20" class="th">Built once: weeks of training</text>
<text x="8" y="212" class="th">Run for every request: milliseconds per token</text>
<path class="edge" d="M628 174V196Q628 206 618 206H520Q510 206 510 216V252" marker-end="url(#lc)"/>
<rect class="box" x="8" y="228" width="205" height="136" rx="5"/>
<text x="24" y="252" class="th">5. Context</text>
<rect class="w3" x="24" y="262" width="173" height="20" rx="3"/>
<text x="32" y="277" class="t2">system prompt and rules</text>
<rect class="w3" x="24" y="286" width="173" height="20" rx="3"/>
<text x="32" y="301" class="t2">retrieved documents</text>
<rect class="w3" x="24" y="310" width="173" height="20" rx="3"/>
<text x="32" y="325" class="t2">conversation so far</text>
<rect class="w4" x="24" y="334" width="173" height="20" rx="3"/>
<text x="32" y="349" class="t2">tool results</text>
<rect class="hot" x="400" y="256" width="220" height="80" rx="5"/>
<text x="510" y="284" class="th" text-anchor="middle">6. Serve the model</text>
<text x="510" y="306" class="t2" text-anchor="middle">reads the whole context,</text>
<text x="510" y="323" class="t2" text-anchor="middle">emits one token at a time</text>
<path class="edge" d="M213 280H396" marker-end="url(#lc)"/>
<text x="305" y="272" class="t2" text-anchor="middle">tokens in</text>
<path class="edge" d="M620 296H650Q662 296 662 308V388Q662 400 650 400H624" marker-end="url(#lc)"/>
<text x="668" y="350" class="t2">tool call</text>
<rect class="w4" x="400" y="376" width="220" height="48" rx="5"/>
<text x="510" y="396" class="th" text-anchor="middle">7. Agent loop</text>
<text x="510" y="414" class="t2" text-anchor="middle">your code runs the tool</text>
<path class="edge" d="M400 400H122Q110 400 110 388V368" marker-end="url(#lc)"/>
<text x="255" y="392" class="t2" text-anchor="middle">result joins the context</text>
<path class="edge" d="M400 318H330" marker-end="url(#lc)"/>
<text x="322" y="322" text-anchor="end">answer</text>
</svg>
<figcaption>One real model from crawl to agent. The numbers in the top row are for Olmo 3 32B Think, whose developers published <a href="https://arxiv.org/abs/2512.13961">every stage</a>. Training happens once and freezes the weights. Everything in the bottom row happens per request, and only the context changes.</figcaption>
</figure>

The top row costs a fixed amount, paid by the developer: about 56 days on up to 1,024 GPUs for the model shown, which its authors price at $2.75 million before any research or failed experiments. The bottom row costs a little per token, paid for every request for as long as the model is used. Much of the engineering in this field is a trade between the two, such as training a smaller model for longer so that it is cheaper to serve.

## Which page answers which question

| Question | Page |
|---|---|
| What is a language model, without the heavy mathematics? | [Language Models Explained](../technology/ai-lecture-2023.html) |
| What happens inside, number by number? Where do the parameters and the compute go? | [Inside the Transformer](transformer-internals.html) |
| Where does the training data come from, how big should a model be, and what does a run cost? | [Pretraining & Scaling](pretraining-and-scaling.html) |
| How does a text predictor become an assistant that reasons? | [Post-Training & Reasoning](post-training.html) |
| Why is the first token slow, and how are models served cheaply? | [Inference & Serving](inference.html) |
| What should go into the prompt, and in what order? | [Prompting & Context](context-engineering.html) |
| How do I ground answers in my own documents? | [Retrieval & RAG](retrieval.html) |
| How do tool calls and agent loops work, and how do they fail? | [Agents & Tool Use](agents.html) |
| How do I know whether a change made things better? | [Evaluation](evaluation.html) |

**If you build with models**, read the first page, then go straight to Prompting & Context and continue from there. **If you want to understand or train them**, read in order. Inside the Transformer and Pretraining & Scaling assume matrix multiplication and a rough idea of gradient descent; [ML Foundations](../technology/ai/ml-foundations.html) covers both.

## The vocabulary, in one place

| Term | Meaning |
|---|---|
| Token | The unit of text a model reads and writes; in English about three quarters of a word on average |
| Parameters, weights | The learned numbers. Llama 3.1 8B has 8.03 billion of them |
| Context window | The most tokens the model can take into account at once, input and output together |
| Base model | The result of pretraining: continues text, does not reliably follow instructions |
| Post-training | Fine-tuning and reinforcement learning that turn a base model into an assistant |
| Mixture of experts (MoE) | A model that holds many parameters but uses only a few of them for each token. "1.6T (49B active)" gives both counts |
| Reasoning model | One trained to write out intermediate thinking before its answer |
| KV cache | Stored attention keys and values for the tokens already read; the main memory cost of long contexts |
| Open-weight | The trained parameters can be downloaded. The training data and code usually cannot; when they can, as with Olmo, the model is called fully open |
| Agent | A model in a loop with tools: it acts, sees the result, and decides what to do next |

## See also

- [Deep Learning Architectures](../technology/ai/deep-learning-architectures.html): transformers beside convolutional, recurrent and state-space networks
- [Fine-Tuning & Transfer](../technology/ai/fine-tuning.html): adapting an existing model, including LoRA
- [Frontier Research & Ethics](../technology/ai/frontier-and-ethics.html): interpretability, alignment and regulation
- [Image Generation](../ai-ml/): the other large family of generative models
