---
layout: docs
title: "LLMs: Inference & Serving"
description: "What limits the speed and cost of running a language model: prefill and decode, KV-cache arithmetic, batching, caching, speculative decoding, quantisation, sampling, and a worked capacity estimate."
permalink: /docs/llm/inference.html
---

Serving a language model is mostly a memory problem. After this page you should be able to estimate, from a model card and a GPU data sheet, how many users a machine can hold, how fast each will see text, and which optimisation is worth trying. The [transformer page](transformer-internals.html) explains the computation itself; here it is treated as a workload.

## Prefill and decode

Every request passes through two phases with opposite bottlenecks.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 200" role="img" aria-label="Timeline of one request: queue, prefill, then a run of decode steps, with time to first token and time per output token marked">
  <defs><marker id="tl-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="t2" x="8" y="28">Request arrives</text>
  <path class="edge" d="M60 36V66" marker-end="url(#tl-a)"/>
  <rect class="box" x="60" y="70" width="70" height="42"/>
  <text class="t2" x="95" y="96" text-anchor="middle">queue</text>
  <rect class="w2" x="130" y="70" width="150" height="42"/>
  <text class="th" x="205" y="88" text-anchor="middle">prefill</text>
  <text class="t2" x="205" y="105" text-anchor="middle">all 3,000 tokens at once</text>
  <rect class="w1" x="280" y="70" width="40" height="42"/>
  <text class="t2" x="300" y="96" text-anchor="middle">2</text>
  <rect class="w1" x="320" y="70" width="40" height="42"/>
  <text class="t2" x="340" y="96" text-anchor="middle">3</text>
  <rect class="w1" x="360" y="70" width="40" height="42"/>
  <text class="t2" x="380" y="96" text-anchor="middle">4</text>
  <rect class="w1" x="400" y="70" width="40" height="42"/>
  <text class="t2" x="420" y="96" text-anchor="middle">5</text>
  <rect class="w1" x="440" y="70" width="40" height="42"/>
  <text class="t2" x="460" y="96" text-anchor="middle">6</text>
  <rect class="w1" x="480" y="70" width="40" height="42"/>
  <text class="t2" x="500" y="96" text-anchor="middle">7</text>
  <rect class="w1" x="520" y="70" width="40" height="42"/>
  <text class="t2" x="540" y="96" text-anchor="middle">8</text>
  <rect class="w1" x="560" y="70" width="40" height="42"/>
  <text class="t2" x="580" y="96" text-anchor="middle">9</text>
  <rect class="w1" x="600" y="70" width="40" height="42"/>
  <text class="t2" x="620" y="96" text-anchor="middle">10</text>
  <rect class="w1" x="640" y="70" width="40" height="42"/>
  <text class="t2" x="660" y="96" text-anchor="middle">11</text>
  <path class="edge" d="M60 136H278" marker-start="url(#tl-a)" marker-end="url(#tl-a)"/>
  <text x="169" y="156" text-anchor="middle">time to first token (TTFT)</text>
  <path class="edge" d="M322 136H358" marker-start="url(#tl-a)" marker-end="url(#tl-a)"/>
  <text x="322" y="156">time per output token (TPOT)</text>
  <text class="th" x="480" y="28" text-anchor="middle">decode: one token per step</text>
  <path class="edge" d="M280 58V48H680V58"/>
  <text class="t2" x="205" y="186" text-anchor="middle">limited by arithmetic (FLOP/s)</text>
  <text class="t2" x="480" y="186" text-anchor="middle">limited by memory bandwidth (bytes/s)</text>
</svg>
<figcaption>The two phases of one request. Prefill reads the whole prompt in one parallel pass and yields the first output token. Each decode step after that must stream every weight through the chip to produce one more. Widths are not to scale.</figcaption>
</figure>

**Prefill** pushes all prompt tokens through the model together. Each weight is loaded once and used thousands of times, so arithmetic is the limit. The cost is about 2 floating-point operations per parameter per token: a 3,000-token prompt on a 70-billion-parameter model takes $2 \times 70 \times 10^9 \times 3000 = 4.2 \times 10^{14}$ operations.

**Decode** produces one token at a time, and each depends on the last. For a single stream, every step loads all the weights to do a trivial amount of arithmetic, so memory bandwidth sets the ceiling:

$$\text{tokens per second} \le \frac{\text{memory bandwidth}}{\text{bytes of weights read}}$$

A 70 GB model on a GPU with 3.35 TB/s of bandwidth cannot exceed 48 tokens per second for one user, however many FLOP/s the chip advertises. For a mixture-of-experts model, count only the experts that are active.

Two user-facing measurements follow. **Time to first token** (TTFT) is queueing plus prefill. **Time per output token** (TPOT, or inter-token latency) is the length of a decode step. A request takes roughly TTFT + TPOT × output tokens. At 50 ms per token the stream runs at 20 tokens per second, already faster than most people read, but an agent or a reasoning model that emits 5,000 tokens before answering takes over four minutes.

## The KV cache

To produce the next token, attention needs the key and value vectors of every earlier token. Recomputing them would make each step as expensive as a prefill, so they are kept:

$$\text{bytes per token} = 2 \times \text{layers} \times \text{KV heads} \times \text{head dimension} \times \text{bytes per value}$$

For Llama 3.1 70B in 16-bit precision that is $2 \times 80 \times 8 \times 128 \times 2 = 327{,}680$ bytes, or 320 KiB for every token of every active conversation.

| Model | Layers | Cached values per layer | Per token (16-bit) | 32,000-token context |
|---|---|---|---|---|
| Llama 3.1 8B | 32 | 2 × 8 heads × 128 | 128 KiB | 4.2 GB |
| Llama 3.1 70B | 80 | 2 × 8 heads × 128 | 320 KiB | 10.5 GB |
| Llama 3.1 70B, if every query head had its own KV head | 80 | 2 × 64 heads × 128 | 2,560 KiB | 83.9 GB |
| DeepSeek-V3 (latent attention) | 61 | 576 | 69 KiB | 2.2 GB |

Sharing KV heads across query heads, or caching a compressed latent as DeepSeek does, is therefore a serving decision made at architecture time. DeepSeek-V3 has 671 billion parameters and a smaller cache per token than the 8B Llama.

### Paged attention

Output length is unknown in advance. Early servers reserved a contiguous region for the longest possible output, and most of it stayed empty: the vLLM authors (2023) found that only 20.4% to 38.2% of reserved cache memory held real token states. Their fix borrows virtual memory from operating systems.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 206" role="img" aria-label="Two memory maps of 48 blocks. Left: three requests each reserve 16 blocks and use only 16 in total. Right: six requests interleaved with 6 blocks free">
  <text class="th" x="8" y="20">Reserve the maximum per request</text>
  <text class="th" x="376" y="20">Allocate fixed-size blocks on demand</text>
  <rect class="w1" x="8" y="36" width="20" height="30"/>
  <rect class="w1" x="28" y="36" width="20" height="30"/>
  <rect class="w1" x="48" y="36" width="20" height="30"/>
  <rect class="w1" x="68" y="36" width="20" height="30"/>
  <rect class="w1" x="88" y="36" width="20" height="30"/>
  <rect class="box" x="108" y="36" width="220" height="30"/>
  <text class="t2" x="116" y="56">reserved, empty</text>
  <rect class="w2" x="8" y="76" width="20" height="30"/>
  <rect class="w2" x="28" y="76" width="20" height="30"/>
  <rect class="w2" x="48" y="76" width="20" height="30"/>
  <rect class="box" x="68" y="76" width="260" height="30"/>
  <text class="t2" x="76" y="96">reserved, empty</text>
  <rect class="w3" x="8" y="116" width="20" height="30"/>
  <rect class="w3" x="28" y="116" width="20" height="30"/>
  <rect class="w3" x="48" y="116" width="20" height="30"/>
  <rect class="w3" x="68" y="116" width="20" height="30"/>
  <rect class="w3" x="88" y="116" width="20" height="30"/>
  <rect class="w3" x="108" y="116" width="20" height="30"/>
  <rect class="w3" x="128" y="116" width="20" height="30"/>
  <rect class="w3" x="148" y="116" width="20" height="30"/>
  <rect class="box" x="168" y="116" width="160" height="30"/>
  <text class="t2" x="176" y="136">reserved, empty</text>
  <text class="t2" x="8" y="176">16 of 48 blocks hold data: 33%. Memory is full</text>
  <text class="t2" x="8" y="193">at three requests.</text>
  <rect class="w1" x="376" y="36" width="20" height="30"/>
  <text class="t2" x="386" y="56" text-anchor="middle">1</text>
  <rect class="w2" x="396" y="36" width="20" height="30"/>
  <text class="t2" x="406" y="56" text-anchor="middle">2</text>
  <rect class="w3" x="416" y="36" width="20" height="30"/>
  <text class="t2" x="426" y="56" text-anchor="middle">3</text>
  <rect class="w3" x="436" y="36" width="20" height="30"/>
  <text class="t2" x="446" y="56" text-anchor="middle">3</text>
  <rect class="w1" x="456" y="36" width="20" height="30"/>
  <text class="t2" x="466" y="56" text-anchor="middle">1</text>
  <rect class="w4" x="476" y="36" width="20" height="30"/>
  <text class="t2" x="486" y="56" text-anchor="middle">4</text>
  <rect class="w5" x="496" y="36" width="20" height="30"/>
  <text class="t2" x="506" y="56" text-anchor="middle">5</text>
  <rect class="w2" x="516" y="36" width="20" height="30"/>
  <text class="t2" x="526" y="56" text-anchor="middle">2</text>
  <rect class="w3" x="536" y="36" width="20" height="30"/>
  <text class="t2" x="546" y="56" text-anchor="middle">3</text>
  <rect class="w1" x="556" y="36" width="20" height="30"/>
  <text class="t2" x="566" y="56" text-anchor="middle">1</text>
  <rect class="w6" x="576" y="36" width="20" height="30"/>
  <text class="t2" x="586" y="56" text-anchor="middle">6</text>
  <rect class="w4" x="596" y="36" width="20" height="30"/>
  <text class="t2" x="606" y="56" text-anchor="middle">4</text>
  <rect class="w3" x="616" y="36" width="20" height="30"/>
  <text class="t2" x="626" y="56" text-anchor="middle">3</text>
  <rect class="w5" x="636" y="36" width="20" height="30"/>
  <text class="t2" x="646" y="56" text-anchor="middle">5</text>
  <rect class="w5" x="656" y="36" width="20" height="30"/>
  <text class="t2" x="666" y="56" text-anchor="middle">5</text>
  <rect class="w2" x="676" y="36" width="20" height="30"/>
  <text class="t2" x="686" y="56" text-anchor="middle">2</text>
  <rect class="w1" x="376" y="76" width="20" height="30"/>
  <text class="t2" x="386" y="96" text-anchor="middle">1</text>
  <rect class="w3" x="396" y="76" width="20" height="30"/>
  <text class="t2" x="406" y="96" text-anchor="middle">3</text>
  <rect class="w6" x="416" y="76" width="20" height="30"/>
  <text class="t2" x="426" y="96" text-anchor="middle">6</text>
  <rect class="w4" x="436" y="76" width="20" height="30"/>
  <text class="t2" x="446" y="96" text-anchor="middle">4</text>
  <rect class="w3" x="456" y="76" width="20" height="30"/>
  <text class="t2" x="466" y="96" text-anchor="middle">3</text>
  <rect class="w1" x="476" y="76" width="20" height="30"/>
  <text class="t2" x="486" y="96" text-anchor="middle">1</text>
  <rect class="w5" x="496" y="76" width="20" height="30"/>
  <text class="t2" x="506" y="96" text-anchor="middle">5</text>
  <rect class="w5" x="516" y="76" width="20" height="30"/>
  <text class="t2" x="526" y="96" text-anchor="middle">5</text>
  <rect class="w6" x="536" y="76" width="20" height="30"/>
  <text class="t2" x="546" y="96" text-anchor="middle">6</text>
  <rect class="w3" x="556" y="76" width="20" height="30"/>
  <text class="t2" x="566" y="96" text-anchor="middle">3</text>
  <rect class="w4" x="576" y="76" width="20" height="30"/>
  <text class="t2" x="586" y="96" text-anchor="middle">4</text>
  <rect class="w5" x="596" y="76" width="20" height="30"/>
  <text class="t2" x="606" y="96" text-anchor="middle">5</text>
  <rect class="box" x="616" y="76" width="20" height="30"/>
  <rect class="box" x="636" y="76" width="20" height="30"/>
  <rect class="w6" x="656" y="76" width="20" height="30"/>
  <text class="t2" x="666" y="96" text-anchor="middle">6</text>
  <rect class="w4" x="676" y="76" width="20" height="30"/>
  <text class="t2" x="686" y="96" text-anchor="middle">4</text>
  <rect class="w5" x="376" y="116" width="20" height="30"/>
  <text class="t2" x="386" y="136" text-anchor="middle">5</text>
  <rect class="w3" x="396" y="116" width="20" height="30"/>
  <text class="t2" x="406" y="136" text-anchor="middle">3</text>
  <rect class="w6" x="416" y="116" width="20" height="30"/>
  <text class="t2" x="426" y="136" text-anchor="middle">6</text>
  <rect class="w4" x="436" y="116" width="20" height="30"/>
  <text class="t2" x="446" y="136" text-anchor="middle">4</text>
  <rect class="w5" x="456" y="116" width="20" height="30"/>
  <text class="t2" x="466" y="136" text-anchor="middle">5</text>
  <rect class="w6" x="476" y="116" width="20" height="30"/>
  <text class="t2" x="486" y="136" text-anchor="middle">6</text>
  <rect class="w4" x="496" y="116" width="20" height="30"/>
  <text class="t2" x="506" y="136" text-anchor="middle">4</text>
  <rect class="w5" x="516" y="116" width="20" height="30"/>
  <text class="t2" x="526" y="136" text-anchor="middle">5</text>
  <rect class="w6" x="536" y="116" width="20" height="30"/>
  <text class="t2" x="546" y="136" text-anchor="middle">6</text>
  <rect class="w4" x="556" y="116" width="20" height="30"/>
  <text class="t2" x="566" y="136" text-anchor="middle">4</text>
  <rect class="w6" x="576" y="116" width="20" height="30"/>
  <text class="t2" x="586" y="136" text-anchor="middle">6</text>
  <rect class="w6" x="596" y="116" width="20" height="30"/>
  <text class="t2" x="606" y="136" text-anchor="middle">6</text>
  <rect class="box" x="616" y="116" width="20" height="30"/>
  <rect class="box" x="636" y="116" width="20" height="30"/>
  <rect class="box" x="656" y="116" width="20" height="30"/>
  <rect class="box" x="676" y="116" width="20" height="30"/>
  <text class="t2" x="376" y="176">42 of 48 blocks hold data: 88%. The same three</text>
  <text class="t2" x="376" y="193">requests (1, 2, 3) plus three more now fit.</text>
</svg>
<figcaption>KV-cache memory under the two policies. Blocks of one request need not be adjacent: a per-request block table maps position to block, as an operating system's page table does. Waste is limited to the last, partly filled block of each request.</figcaption>
</figure>

More requests in memory means larger batches, which gave vLLM 2 to 4 times the throughput of the systems it was compared with at equal latency. Paging is now standard. When blocks run out, the scheduler evicts a request and later either recomputes its cache or copies it back from CPU memory.

### Prefix caching

Because blocks are addressed through a table, two requests that begin with the same tokens can point at the same blocks. The second skips that part of its prefill. Shared system prompts, tool definitions, few-shot examples and the growing history of a chat or agent all qualify, and hosted APIs commonly charge less for cached input.

The match is on an exact token prefix. One changed character near the start, such as a timestamp in the system prompt, invalidates everything after it. Put stable content first and variable content last; [Prompting & Context](context-engineering.html) covers how to arrange it.

## Batching

A decode step loads the weights once whether it serves one request or a hundred, so batching is what makes serving affordable. The complication is that outputs differ in length.

**Static batching** collects a group, runs it until the longest member finishes, then starts the next. **Continuous batching** (Orca, 2022) reschedules after every step: finished requests leave and waiting ones take their slot at once.

{% include lab.html id="continuous-batching" title="Static and continuous batching" caption="The same 24 requests under both policies. Grey is a slot held by a finished request while its batch-mates run on. Set the length variation to none and the gap mostly closes; with one slot they are identical. The gain comes from uneven lengths, and grows with them." %}

Orca reported 36.9 times the throughput of NVIDIA's FasterTransformer at equal latency on a 175-billion-parameter model. The size of the gain depends on the baseline and the traffic, but no current server uses static batching for interactive work.

### Long prompts and running streams

A newcomer's prefill competes with everyone else's decode. Run a long prompt whole and every active stream pauses.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 314" role="img" aria-label="Three timelines showing how a long prefill affects running decode steps: it blocks them, is interleaved with them, or runs on another GPU">
  <text class="th" x="8" y="20">Prefill first</text>
  <text class="t2" x="8" y="50">One GPU</text>
  <rect class="w1" x="150" y="30" width="36" height="30"/>
  <rect class="w1" x="186" y="30" width="36" height="30"/>
  <rect class="w1" x="222" y="30" width="36" height="30"/>
  <rect class="w2" x="258" y="30" width="216" height="30"/>
  <text class="t2" x="366" y="50" text-anchor="middle">prefill, new request</text>
  <rect class="w1" x="474" y="30" width="36" height="30"/>
  <rect class="w1" x="510" y="30" width="36" height="30"/>
  <rect class="w1" x="546" y="30" width="36" height="30"/>
  <rect class="w1" x="582" y="30" width="36" height="30"/>
  <rect class="w1" x="618" y="30" width="36" height="30"/>
  <rect class="w1" x="654" y="30" width="36" height="30"/>
  <path class="edge" d="M258 68V74H474V68"/>
  <text class="t2" x="366" y="90" text-anchor="middle">every running stream stalls</text>
  <text class="th" x="8" y="118">Chunked prefill</text>
  <text class="t2" x="8" y="148">One GPU</text>
  <rect class="w1" x="150" y="128" width="36" height="30"/>
  <rect class="w2" x="186" y="128" width="36" height="30"/>
  <rect class="w1" x="222" y="128" width="36" height="30"/>
  <rect class="w2" x="258" y="128" width="36" height="30"/>
  <rect class="w1" x="294" y="128" width="36" height="30"/>
  <rect class="w2" x="330" y="128" width="36" height="30"/>
  <rect class="w1" x="366" y="128" width="36" height="30"/>
  <rect class="w2" x="402" y="128" width="36" height="30"/>
  <rect class="w1" x="438" y="128" width="36" height="30"/>
  <rect class="w2" x="474" y="128" width="36" height="30"/>
  <rect class="w1" x="510" y="128" width="36" height="30"/>
  <rect class="w2" x="546" y="128" width="36" height="30"/>
  <rect class="w1" x="582" y="128" width="36" height="30"/>
  <rect class="w1" x="618" y="128" width="36" height="30"/>
  <rect class="w1" x="654" y="128" width="36" height="30"/>
  <text class="t2" x="150" y="178">prefill split in pieces: steps get longer, none stalls</text>
  <text class="th" x="8" y="206">Disaggregated</text>
  <text class="t2" x="8" y="236">Prefill GPU</text>
  <rect class="box" x="150" y="216" width="108" height="30"/>
  <text class="t2" x="204" y="236" text-anchor="middle">idle</text>
  <rect class="w2" x="258" y="216" width="216" height="30"/>
  <text class="t2" x="366" y="236" text-anchor="middle">prefill, new request</text>
  <rect class="box" x="474" y="216" width="216" height="30"/>
  <text class="t2" x="582" y="236" text-anchor="middle">next prompt</text>
  <text class="t2" x="8" y="278">Decode GPU</text>
  <rect class="w1" x="150" y="258" width="36" height="30"/>
  <rect class="w1" x="186" y="258" width="36" height="30"/>
  <rect class="w1" x="222" y="258" width="36" height="30"/>
  <rect class="w1" x="258" y="258" width="36" height="30"/>
  <rect class="w1" x="294" y="258" width="36" height="30"/>
  <rect class="w1" x="330" y="258" width="36" height="30"/>
  <rect class="w1" x="366" y="258" width="36" height="30"/>
  <rect class="w1" x="402" y="258" width="36" height="30"/>
  <rect class="w1" x="438" y="258" width="36" height="30"/>
  <rect class="w1" x="474" y="258" width="36" height="30"/>
  <rect class="w1" x="510" y="258" width="36" height="30"/>
  <rect class="w1" x="546" y="258" width="36" height="30"/>
  <rect class="w1" x="582" y="258" width="36" height="30"/>
  <rect class="w1" x="618" y="258" width="36" height="30"/>
  <rect class="w1" x="654" y="258" width="36" height="30"/>
  <defs><marker id="if-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <path class="edge" d="M474 246V256" marker-end="url(#if-a)"/>
  <text class="t2" x="476" y="304" text-anchor="middle">KV cache copied over the network</text>
</svg>
<figcaption>What a long prompt does to requests already streaming. Blue: decode steps of the running batch. Orange: prefill of one newcomer. Chunking bounds the stall; disaggregation removes it at the price of moving the cache between machines. Schematic.</figcaption>
</figure>

- **Chunked prefill** cuts the prompt into pieces of, say, 512 tokens and adds one to each decode step. Steps get slightly longer; none stalls.
- **Disaggregation** gives prefill and decode separate GPUs and ships the cache between them. Each pool can be sized, batched and even bought for its own bottleneck. DistServe (2024) reported up to 7.4 times more requests served within latency targets.

Disaggregation is a latency tool. The vLLM documentation says plainly that it does not improve raw throughput, and it needs a fast interconnect: the cache of a 3,000-token prompt on the 70B model is about 1 GB. Start with chunked prefill, and disaggregate when a strict latency target at scale justifies the machinery.

## Speculative decoding

Decode wastes arithmetic because it handles one token per weight load. Speculative decoding uses the spare arithmetic. A cheap **draft** proposes several tokens, and the large model checks them all in one parallel pass, just as in a prefill. The longest acceptable run is kept, and the pass always yields one extra token of the target's own.

{% include lab.html id="speculative-decoding" title="Speculative decoding" caption="With 75% acceptance and 4 drafted tokens, each target pass yields 3.05 tokens on average. Lower the acceptance rate or raise the draft cost and the best draft length shrinks, until speculation loses to doing nothing." %}

If each draft token is accepted with probability $a$, drafting $g$ tokens yields

$$\mathbb{E}[\text{tokens per pass}] = 1 + a + a^2 + \dots + a^g = \frac{1 - a^{g+1}}{1 - a}$$

and with a draft cost of $c$ target passes per token the speedup is that figure divided by $1 + cg$. For $a = 0.75$, $g = 4$, $c = 0.08$: $3.05 / 1.32 = 2.3$.

The output distribution is exactly that of the target model. The draft changes speed, never content:

<details markdown="1">
<summary>Why the output is unchanged</summary>

Let the draft propose token $x$ from $q$, and let $p$ be the target's distribution. Accept with probability $\min(1, p(x)/q(x))$. On rejection, sample instead from $\max(0, p - q)$, normalised. The probability of ending with $x$ is

$$\min(q(x), p(x)) + \left(1 - \sum_y \min(p(y), q(y))\right) \frac{\max(0, p(x) - q(x))}{\sum_y \max(0, p(y) - q(y))}$$

Since $p$ and $q$ each sum to one, $\sum_y \max(0, p - q) = 1 - \sum_y \min(p, q)$. The factors cancel, leaving $\min(p, q) + \max(0, p - q) = p(x)$. The acceptance rate is $\sum_y \min(p(y), q(y))$, the overlap of the two distributions.

</details>

Drafts come from a small model of the same family, from extra prediction heads trained on the target (Medusa, EAGLE, multi-token prediction), or from copying matching text in the prompt, which costs almost nothing and works well for code edits. The original paper reported 2 to 3 times faster decoding. The benefit fades as batches grow, because a busy GPU has no spare arithmetic to use, so many servers enable it for low-load or latency-critical traffic.

## Quantisation

Storing weights in fewer bits helps twice: the model takes less memory, leaving more for cache, and each decode step reads fewer bytes.

| Format | 70B weights | Single-stream ceiling at 3.35 TB/s | Typical quality cost |
|---|---|---|---|
| BF16 | 141 GB | 24 tokens/s | Reference |
| FP8 or INT8 | 71 GB | 47 tokens/s | Usually small |
| 4-bit (AWQ, GPTQ, NVFP4) | about 35 GB | 95 tokens/s | Task-dependent; test it |

(At 16 bits the model does not fit on one 80 GB GPU; the ceiling is shown for comparison.)

The cache can be quantised too, separately from the weights. Averages hide the damage, which tends to concentrate in long reasoning chains, rare languages and exact formats, so measure on your own task. [Model Compression](../ai-ml/model-compression.html#quantization) explains the methods.

## Worked example: sizing a node

How many requests per second can four H100 GPUs serve with Llama 3.1 70B, if requests average 3,000 input and 500 output tokens?

**Assumptions.** Weights in FP8 (70.6 GB), cache in 16-bit. Each GPU has 80 GB, 3.35 TB/s and 1,979 dense FP8 teraFLOP/s. Real kernels reach about 60% of peak bandwidth and 50% of peak FLOP/s; those two fractions are guesses to replace with measurements.

1. **Memory.** Using 90% of 320 GB leaves 288 GB. Subtract weights and about 10 GB of working buffers: 207 GB for cache. An average request is halfway through its output, so it holds 3,250 tokens, or 1.06 GB. That allows **194 concurrent requests**.
2. **Decode step.** Read the weights once and every cache in full: $70.6 + 1.06 B$ gigabytes for a batch of $B$, at an effective 8.04 TB/s. This is $8.8 + 0.13B$ milliseconds.
3. **Prefill.** One prompt costs $4.24 \times 10^{14}$ operations at an effective $3.96 \times 10^{15}$ per second: 107 ms. Each request needs that once per 500 decode steps, so prefill adds $0.21B$ milliseconds to the average step.
4. **Together.** TPOT is about $8.8 + 0.35B$ milliseconds, and throughput is $B$ divided by TPOT.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 322" role="img" aria-label="Throughput against time per output token for the worked example, with and without prefix caching. Both curves rise steeply and then flatten">
  <path class="grid" d="M70 270H670"/>
  <text class="t2" x="62" y="274" text-anchor="end">0</text>
  <path class="grid" d="M70 224H670"/>
  <text class="t2" x="62" y="228" text-anchor="end">1,000</text>
  <path class="grid" d="M70 178H670"/>
  <text class="t2" x="62" y="182" text-anchor="end">2,000</text>
  <path class="grid" d="M70 132H670"/>
  <text class="t2" x="62" y="136" text-anchor="end">3,000</text>
  <path class="grid" d="M70 86H670"/>
  <text class="t2" x="62" y="90" text-anchor="end">4,000</text>
  <path class="grid" d="M70 40H670"/>
  <text class="t2" x="62" y="44" text-anchor="end">5,000</text>
  <text class="t2" x="70" y="290" text-anchor="middle">0</text>
  <text class="t2" x="145" y="290" text-anchor="middle">10</text>
  <text class="t2" x="220" y="290" text-anchor="middle">20</text>
  <text class="t2" x="295" y="290" text-anchor="middle">30</text>
  <text class="t2" x="370" y="290" text-anchor="middle">40</text>
  <text class="t2" x="445" y="290" text-anchor="middle">50</text>
  <text class="t2" x="520" y="290" text-anchor="middle">60</text>
  <text class="t2" x="595" y="290" text-anchor="middle">70</text>
  <text class="t2" x="670" y="290" text-anchor="middle">80</text>
  <path class="axis" d="M70 270H670"/>
  <text class="t2" x="370" y="312" text-anchor="middle">time per output token under load (ms)</text>
  <text class="t2" x="12" y="20">output tokens per second, whole node</text>
  <path class="s1" d="M135.9 270.0L146.3 251.9L156.6 238.1L167.0 227.3L177.4 218.6L187.8 211.4L198.2 205.4L208.6 200.3L219.0 195.9L229.4 192.1L239.8 188.7L250.2 185.8L260.6 183.1L271.0 180.7L281.4 178.6L291.8 176.7L302.2 174.9L312.6 173.3L323.0 171.8L333.4 170.4L343.8 169.2L354.2 168.0L364.6 166.9L374.9 165.9L385.3 165.0L395.7 164.1L406.1 163.3L416.5 162.5L426.9 161.7L437.3 161.0L447.7 160.4L458.1 159.8L468.5 159.2L478.9 158.6L489.3 158.1L499.7 157.6L510.1 157.1L520.5 156.7L530.9 156.2L541.3 155.8L551.7 155.4L562.1 155.0L572.5 154.6L582.8 154.3L593.2 154.0L603.6 153.6L614.0 153.3L624.4 153.0L634.8 152.7L640.0 152.6"/>
  <circle class="f1" cx="177.4" cy="218.6" r="4.5"/>
  <text class="t2" x="185.439" y="234.622">16</text>
  <circle class="f1" cx="302.2" cy="174.9" r="4.5"/>
  <text class="t2" x="310.181" y="190.902">64</text>
  <circle class="f1" cx="640.0" cy="152.6" r="4.5"/>
  <text class="t2" x="648.023" y="143.584">194</text>
  <path class="s2" d="M135.9 270.0L142.0 250.8L148.1 234.7L154.2 220.8L160.3 208.9L166.4 198.4L172.5 189.3L178.7 181.1L184.8 173.8L190.9 167.3L197.0 161.3L203.1 156.0L209.2 151.1L215.3 146.6L221.5 142.4L227.6 138.6L233.7 135.1L239.8 131.8L245.9 128.8L252.0 126.0L258.1 123.3L264.3 120.8L270.4 118.5L276.5 116.3L282.6 114.2L288.7 112.3L294.8 110.4L300.9 108.7L307.1 107.0L313.2 105.4L319.3 103.9L325.4 102.5L331.5 101.1L337.6 99.8L343.7 98.6L349.9 97.4L356.0 96.3L362.1 95.2L368.2 94.1L374.3 93.1L380.4 92.2L386.5 91.3L392.7 90.4L398.8 89.5L404.9 88.7L411.0 87.9L417.1 87.1L423.2 86.4L429.3 85.7L432.4 85.3"/>
  <circle class="f2" cx="160.3" cy="208.9" r="4.5"/>
  <text class="t2" x="152.315" y="212.881" text-anchor="end">16</text>
  <circle class="f2" cx="233.7" cy="135.1" r="4.5"/>
  <text class="t2" x="241.686" y="139.107">64</text>
  <circle class="f2" cx="432.4" cy="85.3" r="4.5"/>
  <text class="t2" x="424.397" y="76.3132" text-anchor="end">194</text>
  <text class="th" x="490" y="174.32">no prefix cache</text>
  <text class="th" x="197.5" y="60.24">2,000 of 3,000 prompt tokens cached</text>
  <path class="axis dash" d="M445 40V270"/>
  <text class="t2" x="453" y="247">50 ms target</text>
</svg>
<figcaption>The worked example at every batch size; dots mark 16, 64 and 194 concurrent requests, the last filling memory. The curve bends early: past the knee, extra concurrency buys latency and almost no throughput.</figcaption>
</figure>

| Batch | TPOT | Output tokens/s | Requests/s |
|---|---|---|---|
| 16 | 14 ms | 1,117 | 2.2 |
| 64 | 31 ms | 2,067 | 4.1 |
| 119 | 50 ms | 2,379 | 4.8 |
| 194 | 76 ms | 2,553 | 5.1 |

Three conclusions depend less on the assumptions than the numbers do:

- **Filling memory is not the goal.** Going from 119 to 194 requests adds 7% throughput and makes every user wait 52% longer per token. Choose the latency target, then read off the batch.
- **Prefill dominates here.** It takes more time per request (107 ms) than its share of decode (89 ms at full batch). With 2,000 prompt tokens cached, capacity at full batch rises from 5.1 to 8.0 requests per second. Doubling decode speed instead would give 6.6.
- **Averages understate the load.** Arrivals are bursty, and queueing delay grows without bound as utilisation nears 100%. Plan for perhaps 60 to 70% of this figure, then check with a load test.

Little's law is a useful check: concurrency equals arrival rate times time in the system. At full batch, 5.1 requests per second × 500 tokens × 76 ms ≈ 194.

Measure it against a real server (vLLM 0.35, December 2026):

```bash
vllm serve Qwen/Qwen3-8B --max-model-len 16384 --max-num-seqs 128

# in another shell: offered load of 4 requests per second
vllm bench serve --model Qwen/Qwen3-8B --dataset-name random \
  --random-input-len 3000 --random-output-len 500 \
  --num-prompts 500 --request-rate 4
```

Repeat at several request rates and plot 95th-percentile TTFT and TPOT against load. The useful capacity is the highest rate at which both stay inside your targets, called **goodput**. Random prompts defeat prefix caching, so replay real traffic before trusting the answer.

## Sampling

The model outputs a probability for every token in its vocabulary; a sampling rule picks one. Temperature $T$ divides the logits before the softmax, which raises each probability to the power $1/T$ and renormalises. The others cut off the tail.

{% include lab.html id="sampling" title="Sampling from a token distribution" caption="The probabilities are invented but have a realistic long tail. With every filter off, at temperature 1.3, most samples already come from the thousands of individually unlikely tokens. Then add top-p or min-p and watch the tail vanish. Switch the context to compare how each filter behaves when the model is sure." %}

| Rule | Keeps | Character |
|---|---|---|
| Greedy, $T = 0$ | The top token | Repeatable in principle; prone to loops in long text |
| Top-k | The $k$ most likely tokens | Fixed count, whether the model is sure or not |
| Top-p (nucleus) | The smallest set with total probability $p$ | Adapts to confidence; admits much of the tail when the distribution is flat |
| Min-p | Tokens with at least $m$ times the top probability | Adapts to confidence; stays tight at high temperature |

The tail is why truncation exists. Each of 30,000 tokens may be nearly impossible, yet together they hold real probability, and over a 500-token answer even a 1% chance per step of a bad token means $1 - 0.99^{500} = 99.3\%$ of answers contain one.

Practical points:

- Change temperature or one truncation rule, not everything at once. Order matters: Hugging Face Transformers applies temperature before truncation, while llama.cpp by default applies it after, so the same numbers give different text.
- Evidence that one rule beats another is thin. The min-p paper (2024) claimed gains in quality and diversity; a 2025 re-analysis found none once baselines were tuned equally.
- Reasoning models are usually tuned for one setting, and some hosted APIs reject these parameters altogether. Claude Opus 5.6, for example, can return an error if `temperature`, `top_p` or `top_k` is sent.
- To get valid JSON, use **constrained decoding**, which masks tokens that would break a grammar. It guarantees syntax, not sensible values.

**Temperature 0 is not deterministic.** Thinking Machines (2025) sent one prompt 1,000 times at temperature 0 to a Qwen3 235B server and got 80 different completions, identical for the first 102 tokens. The main cause was batch size: kernels group floating-point additions differently for different batches, so other users' traffic changed the rounding. Batch-invariant kernels fixed it at a cost in speed. This matters for [evaluation](evaluation.html) and for debugging.

## What to try first

| Symptom | Likely cause | First remedy |
|---|---|---|
| High TTFT, low load | Long prompts | Reorder prompts for prefix caching |
| High TTFT, high load | Queueing | More replicas, or admission limits |
| Streams stutter | Prefill blocking decode | Chunked prefill, then disaggregation |
| Slow tokens, low load | Memory bandwidth | Quantise; speculative decoding |
| Slow tokens, high load | Batch past the knee | Cap concurrent requests |
| Requests evicted and recomputed | Cache memory full | Shorter context limit; quantise weights or cache |

## Sources

- Kwon et al., [Efficient Memory Management for LLM Serving with PagedAttention](https://arxiv.org/abs/2309.06180) (vLLM, 2023)
- Yu et al., [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) (OSDI 2022); Zhong et al., [DistServe](https://arxiv.org/abs/2401.09670) (2024)
- Leviathan, Kalman and Matias, [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) (2022)
- [vLLM: disaggregated prefilling](https://docs.vllm.ai/en/latest/features/disagg_prefill.html); [NVIDIA H100 specifications](https://www.nvidia.com/en-us/data-center/h100/) (NVIDIA lists FP8 with sparsity; the dense figure is half)
- Thinking Machines, [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) (2025)
- Nguyen et al., [Min-p Sampling](https://arxiv.org/abs/2407.01082) (2024); Schaeffer et al., [the re-analysis](https://arxiv.org/abs/2506.13681) (2025)

## See also

- [Inside the Transformer](transformer-internals.html): attention, KV-head sharing and mixture of experts.
- [Model Compression](../ai-ml/model-compression.html): quantisation, pruning and distillation in detail.
- [Prompting & Context](context-engineering.html): arranging prompts so the cache works.
- [Evaluation](evaluation.html): checking that a faster configuration is still a good one.
