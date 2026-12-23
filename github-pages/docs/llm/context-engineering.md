---
layout: docs
title: "LLMs: Prompting & Context"
description: "How to write instructions, choose examples, lay out a prompt for caching, get structured output, and keep long sessions from degrading."
permalink: /docs/llm/context-engineering.html
---

A language model has no memory between calls and no view of your system beyond the tokens you send. Everything that shapes one answer (instructions, tool definitions, examples, documents, earlier turns) sits in one sequence, the context. Prompt engineering is wording that sequence well. Context engineering is the larger job of deciding what goes into it, in what order, and what to take out as a session grows. After this page you should be able to lay out a prompt that works, costs little on repeat calls, and still works at the fortieth turn.

## What the model sees

Chat roles and tool schemas are rendered into one stream of tokens, normally tools first, then the system prompt, then the conversation. Three consequences matter in practice.

**Everything competes for attention.** Irrelevant text is not free. It costs input tokens on every call and it makes the relevant text harder to use.

**Instructions and data look alike.** Training teaches models to give system text more authority than user text, and tool results the least, but this is a learned tendency and not a parser rule. Text that merely *looks* like an instruction can be followed. [Agents](agents.html#permissions-and-prompt-injection) covers the security side.

**Position matters.** Instructions placed before a long document must be carried across it. A question placed after the document is close to where the answer starts. The usual order for a long single request is documents first, then the question.

## Instructions

Models from 2025 onwards follow instructions closely, which shifts the usual failure. The older problem was a model that ignored the prompt. The common problem now is a model that does what the prompt says when the prompt is ambiguous, contradictory or silent about the case at hand.

A useful test is to hand the prompt to a competent new colleague with no other context. Whatever they would have to ask is missing.

| Instead of | Write | Why |
|---|---|---|
| "Be concise." | "Answer in one to three sentences. Add detail only if asked." | A length the model can check |
| "Don't use jargon." | "Write for a customer who has never seen our admin console." | Says what to do, and covers words you did not list |
| "NEVER give legal advice!!!" | "We are not licensed to give legal advice. For questions about liability, explain what our policy says and suggest a lawyer." | The reason lets the model judge new cases; emphasis alone makes it over-apply the rule |
| Fifteen edge-case rules | Two principles and three examples | Rules collide, and the model cannot tell which one you care about |

State the reason for a rule whenever it is not obvious. "Dates in ISO format, because a script parses them" also tells the model not to write "around 3 May".

### Before and after

A support-ticket classifier. The first version is the kind that works in a demo.

```text
You are a world-class support expert. Carefully analyse the ticket and
determine its category and urgency. Be accurate! Do not make mistakes.

Ticket: {ticket}
```

It fails quietly: the category names change between calls, "urgent" means whatever the customer says it means, and a ticket about two things gets a paragraph of discussion.

```text
Classify one support ticket. The result routes it to a queue, so a wrong
category costs the customer about a day.

category: billing | outage | how_to | account_access | other
  - Two topics: choose the one that blocks the customer from working.
  - "other" is correct for anything that does not fit. Do not force a match.

urgency: high | normal
  - high only if a production system is down or money is being lost now.
    Angry wording alone is normal.

<ticket>
{ticket}
</ticket>
```

Nothing here is a trick. The second version defines the labels, settles the ambiguous cases, gives an exit for tickets that fit nothing, and marks where the data begins and ends. Role-play and pleas for accuracy were removed because they carry no information.

### Examples

Two to five examples fix format and tone faster than description does. They are also imitated in ways you did not intend: if every example is short, answers become short; if all three are billing tickets, billing becomes more likely. Choose examples that differ from each other in everything except the pattern you want copied, and include a hard case, such as an input for which the right answer is "other".

Surface format has measurable effects too. [Sclar and colleagues](https://arxiv.org/abs/2310.11324) changed only separators, casing and spacing in few-shot prompts and saw accuracy move by up to 76 points on LLaMA-2-13B. Newer models are steadier, but the practical rule stands: compare prompts on a test set, not on one input. [Evaluation](evaluation.html) explains how large that set must be.

### Reasoning models

If the model reasons before answering, do not script the reasoning ("first list, then compare..."). Give the goal, the constraints and how the result will be checked, and use the provider's effort setting to control depth. Hand-written steps still help when they encode knowledge the model lacks, such as your company's order of approval.

## Long context

As of December 2026 context windows of a million tokens are common. Fitting is not the same as using. The standard "needle in a haystack" demonstration is easy because the question repeats words from the needle. When the wording differs, accuracy falls long before the window is full.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 345" role="img" aria-label="Line chart: accuracy of four models falls steadily as context grows from 1K to 32K tokens">
<path class="grid" d="M60 290.0H560"/>
<text x="52" y="294" class="t2" text-anchor="end">0%</text>
<path class="grid" d="M60 227.5H560"/>
<text x="52" y="231.5" class="t2" text-anchor="end">25%</text>
<path class="grid" d="M60 165.0H560"/>
<text x="52" y="169" class="t2" text-anchor="end">50%</text>
<path class="grid" d="M60 102.5H560"/>
<text x="52" y="106.5" class="t2" text-anchor="end">75%</text>
<path class="grid" d="M60 40.0H560"/>
<text x="52" y="44" class="t2" text-anchor="end">100%</text>
<path class="axis" d="M60.0 290v5"/>
<text x="60" y="310" class="t2" text-anchor="middle">1K</text>
<path class="axis" d="M160.0 290v5"/>
<text x="160" y="310" class="t2" text-anchor="middle">2K</text>
<path class="axis" d="M260.0 290v5"/>
<text x="260" y="310" class="t2" text-anchor="middle">4K</text>
<path class="axis" d="M360.0 290v5"/>
<text x="360" y="310" class="t2" text-anchor="middle">8K</text>
<path class="axis" d="M460.0 290v5"/>
<text x="460" y="310" class="t2" text-anchor="middle">16K</text>
<path class="axis" d="M560.0 290v5"/>
<text x="560" y="310" class="t2" text-anchor="middle">32K</text>
<path class="axis" d="M60 290H560"/>
<text x="310" y="332" class="t2" text-anchor="middle">context length (tokens)</text>
<text x="18" y="26" class="t2">questions answered correctly</text>
<path class="s1" d="M60.0 44.8L160.0 45.0L260.0 50.7L360.0 67.0L460.0 86.0L560.0 115.7"/>
<circle class="f1" cx="60.0" cy="44.8" r="4"/>
<circle class="f1" cx="160.0" cy="45.0" r="4"/>
<circle class="f1" cx="260.0" cy="50.7" r="4"/>
<circle class="f1" cx="360.0" cy="67.0" r="4"/>
<circle class="f1" cx="460.0" cy="86.0" r="4"/>
<circle class="f1" cx="560.0" cy="115.7" r="4"/>
<text x="572" y="119.7">GPT-4o, 70%</text>
<path class="s2" d="M60.0 74.0L160.0 83.2L260.0 101.5L360.0 130.2L460.0 151.2L560.0 169.5"/>
<circle class="f2" cx="60.0" cy="74.0" r="4"/>
<circle class="f2" cx="160.0" cy="83.2" r="4"/>
<circle class="f2" cx="260.0" cy="101.5" r="4"/>
<circle class="f2" cx="360.0" cy="130.2" r="4"/>
<circle class="f2" cx="460.0" cy="151.2" r="4"/>
<circle class="f2" cx="560.0" cy="169.5" r="4"/>
<text x="572" y="165.5">Gemini 1.5 Pro, 48%</text>
<path class="s3" d="M60.0 54.5L160.0 71.5L260.0 86.2L360.0 109.8L460.0 141.2L560.0 183.2"/>
<circle class="f3" cx="60.0" cy="54.5" r="4"/>
<circle class="f3" cx="160.0" cy="71.5" r="4"/>
<circle class="f3" cx="260.0" cy="86.2" r="4"/>
<circle class="f3" cx="360.0" cy="109.8" r="4"/>
<circle class="f3" cx="460.0" cy="141.2" r="4"/>
<circle class="f3" cx="560.0" cy="183.2" r="4"/>
<text x="572" y="197.2">Llama 3.3 70B, 43%</text>
<path class="s4" d="M60.0 97.5L160.0 106.2L260.0 124.5L360.0 191.2L460.0 236.8L560.0 271.5"/>
<circle class="f4" cx="60.0" cy="97.5" r="4"/>
<circle class="f4" cx="160.0" cy="106.2" r="4"/>
<circle class="f4" cx="260.0" cy="124.5" r="4"/>
<circle class="f4" cx="360.0" cy="191.2" r="4"/>
<circle class="f4" cx="460.0" cy="236.8" r="4"/>
<circle class="f4" cx="560.0" cy="271.5" r="4"/>
<text x="572" y="275.5">Command R+, 7%</text>
</svg>
<figcaption>One relevant sentence, asked about in different words from those it uses, in a growing amount of irrelevant text. All of these models accept at least 128K tokens. The models are from 2024; the shape of the curve, not its height, is the lesson. Data: <a href="https://arxiv.org/abs/2502.05167">NoLiMa</a>, table of results by context length.</figcaption>
</figure>

Three findings recur across studies:

- **Similar but wrong passages hurt most.** [Chroma's 2025 report](https://www.trychroma.com/research/context-rot) on 18 models found that a single on-topic distractor lowered accuracy and four lowered it further. An outdated version of a policy does more damage than a page of unrelated text.
- **Less, but relevant, beats more.** In the same report every model answered questions about a chat history better from the 300 or so relevant tokens than from the full 113,000.
- **The middle is weakest.** [Liu and colleagues](https://arxiv.org/abs/2307.03172) found accuracy highest when the answer was near the start or the end of the input. The effect is smaller in recent models and has not disappeared from combined tasks that need several facts.

So treat the window as a budget. Send the current version of a document and not all versions. For questions over long material, ask for the relevant quotations first and the answer second: the quotes bring the evidence next to where it is needed, and you can check them against the source by string match. When the material is much larger than the question needs, [retrieve](retrieval.html) or let an agent look things up on demand.

## Layout for caching

A provider that has already processed a prefix can store the attention state and skip that work next time ([Inference & Serving](inference.html) explains the mechanism). The match is exact and starts at the first token: one changed character invalidates everything after it. That gives one layout rule, **stable content first, changing content last**:

1. Tool definitions, in a fixed order
2. System prompt, with no timestamp, user name or request ID in it
3. Shared documents and examples
4. Conversation, only ever appended to
5. Whatever is new on this call: the question, the current time, retrieved passages

<figure class="fig fig--wide">
<svg viewBox="0 0 760 345" role="img" aria-label="Cumulative input cost over 40 model calls for three prompt layouts; append-only is far cheaper">
<path class="grid" d="M60 290.0H520"/>
<text x="52" y="294" class="t2" text-anchor="end">0</text>
<path class="grid" d="M60 209.4H520"/>
<text x="52" y="213.4" class="t2" text-anchor="end">1</text>
<path class="grid" d="M60 128.7H520"/>
<text x="52" y="132.7" class="t2" text-anchor="end">2</text>
<path class="grid" d="M60 48.1H520"/>
<text x="52" y="52.1" class="t2" text-anchor="end">3</text>
<path class="axis" d="M60.0 290v5"/>
<text x="60" y="310" class="t2" text-anchor="middle">0</text>
<path class="axis" d="M175.0 290v5"/>
<text x="175" y="310" class="t2" text-anchor="middle">10</text>
<path class="axis" d="M290.0 290v5"/>
<text x="290" y="310" class="t2" text-anchor="middle">20</text>
<path class="axis" d="M405.0 290v5"/>
<text x="405" y="310" class="t2" text-anchor="middle">30</text>
<path class="axis" d="M520.0 290v5"/>
<text x="520" y="310" class="t2" text-anchor="middle">40</text>
<path class="axis" d="M60 290H520"/>
<text x="290" y="332" class="t2" text-anchor="middle">model calls in the session</text>
<text x="18" y="26" class="t2">input cost, in millions of full-price tokens</text>
<path class="s2 dash" d="M60.0 290.0L71.5 288.8L83.0 287.3L94.5 285.6L106.0 283.6L117.5 281.4L129.0 279.0L140.5 276.2L152.0 273.3L163.5 270.0L175.0 266.6L186.5 262.8L198.0 258.9L209.5 254.6L221.0 250.1L232.5 245.4L244.0 240.4L255.5 235.2L267.0 229.7L278.5 223.9L290.0 217.9L301.5 211.7L313.0 205.2L324.5 198.4L336.0 191.4L347.5 184.2L359.0 176.6L370.5 168.9L382.0 160.9L393.5 152.6L405.0 144.1L416.5 135.3L428.0 126.3L439.5 117.0L451.0 107.5L462.5 97.7L474.0 87.7L485.5 77.4L497.0 66.9L508.5 56.1L520.0 45.0"/>
<text x="530" y="49" class="th">3.04 M</text>
<text x="530" y="66" class="t2">changing prefix, cache writes wasted</text>
<path class="s3" d="M60.0 290.0L71.5 289.0L83.0 287.9L94.5 286.5L106.0 284.9L117.5 283.1L129.0 281.2L140.5 279.0L152.0 276.6L163.5 274.0L175.0 271.2L186.5 268.3L198.0 265.1L209.5 261.7L221.0 258.1L232.5 254.3L244.0 250.3L255.5 246.1L267.0 241.7L278.5 237.1L290.0 232.3L301.5 227.3L313.0 222.1L324.5 216.7L336.0 211.1L347.5 205.3L359.0 199.3L370.5 193.1L382.0 186.7L393.5 180.1L405.0 173.3L416.5 166.2L428.0 159.0L439.5 151.6L451.0 144.0L462.5 136.2L474.0 128.1L485.5 119.9L497.0 111.5L508.5 102.9L520.0 94.0"/>
<text x="530" y="98" class="th">2.43 M</text>
<text x="530" y="115" class="t2">caching off</text>
<path class="s1" d="M60.0 290.0L71.5 288.8L83.0 288.4L94.5 288.1L106.0 287.7L117.5 287.3L129.0 286.8L140.5 286.4L152.0 285.9L163.5 285.4L175.0 284.9L186.5 284.4L198.0 283.8L209.5 283.3L221.0 282.7L232.5 282.1L244.0 281.4L255.5 280.8L267.0 280.1L278.5 279.4L290.0 278.7L301.5 278.0L313.0 277.2L324.5 276.5L336.0 275.7L347.5 274.9L359.0 274.0L370.5 273.2L382.0 272.3L393.5 271.4L405.0 270.5L416.5 269.6L428.0 268.6L439.5 267.6L451.0 266.6L462.5 265.6L474.0 264.6L485.5 263.5L497.0 262.5L508.5 261.4L520.0 260.2"/>
<text x="530" y="264.2" class="th">0.37 M</text>
<text x="530" y="281.2" class="t2">append only, cache hits</text>
</svg>
<figcaption>Computed for an agent that starts with 12,000 tokens of tools and instructions and adds 2,500 tokens per call, with cache reads at 0.1 and writes at 1.25 times the input price. The session is the same in all three cases.</figcaption>
</figure>

The top line is what a clock in the first sentence of a system prompt does. Every call pays the write premium and none gets a hit. With the usual multipliers a cached prefix pays for itself on its first reuse: $1.25 + 0.1 = 1.35$ against $2$.

| December 2026 | Claude API | OpenAI (GPT-5.6 and later) | Gemini API |
|---|---|---|---|
| Turned on by | `cache_control`, automatic or per block | Automatic, or explicit breakpoints | Automatic |
| Shortest prefix | 512 to 4,096 tokens by model | 1,024 tokens | 4,096 tokens (Gemini 3 and 4) |
| Cached read, relative to input price | 0.1; 0.05 or 0.025 on the newest models | 0.1; 0.05 on some models | 0.1; 0.05 on Gemini 4 |
| Write, relative to input price | 1.25 (5 minutes), 2 (1 hour) | 1.25 (30 minutes) | 1; 1.25 on Gemini 4 from 12 January 2027 |

Sources: [Claude](https://platform.claude.com/docs/en/build-with-claude/prompt-caching), [OpenAI](https://developers.openai.com/api/docs/guides/prompt-caching), [Gemini](https://aistudio.google.com/docs/caching). Check them before budgeting; such terms change often.

Common ways to lose the cache without noticing: serialising JSON with unstable key order, adding or rewording a tool mid-session, switching model or reasoning effort, and trimming old messages on every turn. Log the cached-token count that the API returns with each response and alert when the ratio falls.

If an instruction must change mid-session, append a message that says so and leave the original in place. On some models this is more than an economy. Recent Claude models tie each returned reasoning block to the exact text before it, and [an edited history can be rejected](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking).

## Structured output

If a program reads the reply, do not ask politely for JSON. Use the provider's schema feature. The usual implementation compiles the schema into a grammar and, at each step, removes the tokens that would break it.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 240" role="img" aria-label="Next-token probabilities before and after invalid tokens are removed and the rest renormalised">
<text x="40" y="26" class="th">model alone</text>
<text x="400" y="26" class="th">after the grammar mask</text>
<text x="96" y="62" class="tm" text-anchor="end">Sure</text>
<rect class="w3" x="106.0" y="44.0" width="174.8" height="26.0" rx="3"/>
<text x="286.8" y="62" class="t2">0.46</text>
<text x="456" y="62" class="tm" text-anchor="end">Sure</text>
<text x="468" y="62" class="t2">not allowed here</text>
<text x="96" y="100" class="tm" text-anchor="end">```</text>
<rect class="w3" x="106.0" y="82.0" width="102.6" height="26.0" rx="3"/>
<text x="214.6" y="100" class="t2">0.27</text>
<text x="456" y="100" class="tm" text-anchor="end">```</text>
<text x="468" y="100" class="t2">not allowed here</text>
<text x="96" y="138" class="tm" text-anchor="end">{</text>
<rect class="w1" x="106.0" y="120.0" width="72.2" height="26.0" rx="3"/>
<text x="184.2" y="138" class="t2">0.19</text>
<text x="456" y="138" class="tm" text-anchor="end">{</text>
<rect class="w1" x="466.0" y="120.0" width="164.1" height="26.0" rx="3"/>
<text x="636.1" y="138" class="t2">0.86</text>
<text x="96" y="176" class="tm" text-anchor="end">[</text>
<rect class="w3" x="106.0" y="158.0" width="19.0" height="26.0" rx="3"/>
<text x="131" y="176" class="t2">0.05</text>
<text x="456" y="176" class="tm" text-anchor="end">[</text>
<text x="468" y="176" class="t2">not allowed here</text>
<text x="96" y="214" class="tm" text-anchor="end">{&quot;</text>
<rect class="w1" x="106.0" y="196.0" width="11.4" height="26.0" rx="3"/>
<text x="123.4" y="214" class="t2">0.03</text>
<text x="456" y="214" class="tm" text-anchor="end">{&quot;</text>
<rect class="w1" x="466.0" y="196.0" width="25.9" height="26.0" rx="3"/>
<text x="497.9" y="214" class="t2">0.14</text>
</svg>
<figcaption>The first token of a reply that must be a JSON object (illustrative probabilities). The grammar removes every token that cannot start an object and rescales the rest: 0.19 / 0.22 = 0.86. This model wanted to say something else first, which is why the format should also be described in the prompt.</figcaption>
</figure>

At best this guarantees shape and nothing else. An invoice total can be a valid number and the wrong number. Four habits cover most problems:

- **Give the model a way out.** A required `invoice_date: string` on a document with no date forces an invention. Make it nullable and say when to use null.
- **Order the fields as you want them thought.** Where output follows schema order, `evidence` before `verdict` lets the verdict depend on the evidence. The reverse order produces a justification. This is also why strict formats can [lower accuracy on reasoning tasks](https://arxiv.org/abs/2408.02442) when there is no room to reason first.
- **Prefer enums to free strings**, with an `other` value, and describe each field in the schema.
- **Check the stop reason before parsing.** A token limit or a refusal can end the reply halfway through an object. Some models can also stop because no matching output was found; Claude models after 5.5 report [`schema_enforcement_failed`](https://platform.claude.com/docs/en/build-with-claude/structured-outputs/later-models).

```python
from typing import Literal

import anthropic
from pydantic import BaseModel, Field


class Invoice(BaseModel):
    evidence: str = Field(description="The line of the document that states the total, verbatim")
    total: float | None = Field(description="Amount due. Null if the document does not state one")
    currency: Literal["EUR", "USD", "GBP", "other"]


text = "Invoice 1182. Net 400.00 EUR, VAT 76.00 EUR. Amount due: 476.00 EUR"
reply = anthropic.Anthropic().messages.parse(
    model="claude-opus-5-6",
    max_tokens=4000,
    messages=[{"role": "user", "content": f"<document>\n{text}\n</document>\nExtract the invoice."}],
    output_format=Invoice,
)
if reply.stop_reason != "end_turn":
    raise RuntimeError(f"incomplete reply: {reply.stop_reason}")
invoice = reply.parsed_output
if invoice.evidence not in text:  # shape is guaranteed, truth is not
    raise ValueError("quoted line is not in the document")
```

## Tools are part of the prompt

Every tool definition is text that the model reads on every call. A setup with several connected services can spend tens of thousands of tokens on definitions before the user has typed anything: Anthropic's documentation gives [about 55,000 tokens](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool) for a typical five-server setup, and says that choosing the right tool gets less reliable beyond 30 to 50 tools. Remove tools the task does not need, merge near-duplicates, and for large catalogues load definitions on demand through a search tool. How to write a good definition is covered in [Agents](agents.html#designing-tools).

## Keeping a long session usable

In a chat the history grows slowly. In an agent every tool result is appended, and most of them are useful once.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 322" role="img" aria-label="Stacked bars to scale showing a request growing from 12K to 126K tokens, then shrinking after clearing or compaction">
<text x="130" y="24" class="t2">the two thin segments after the tools are instructions (3K) and the task (1K)</text>
<text x="118" y="65" class="th" text-anchor="end">Call 1</text>
<rect class="w1" x="130.0" y="38.0" width="32.7" height="42.0"/>
<text x="146.4" y="64" class="t2" text-anchor="middle">tools</text>
<rect class="w2" x="162.7" y="38.0" width="12.3" height="42.0"/>
<rect class="w4" x="175.0" y="38.0" width="4.1" height="42.0"/>
<text x="189.1" y="65" class="th">12K</text>
<text x="118" y="123" class="th" text-anchor="end">Call 40</text>
<rect class="w1" x="130.0" y="96.0" width="32.7" height="42.0"/>
<text x="146.4" y="122" class="t2" text-anchor="middle">tools</text>
<rect class="w2" x="162.7" y="96.0" width="12.3" height="42.0"/>
<rect class="w4" x="175.0" y="96.0" width="4.1" height="42.0"/>
<rect class="w3" x="179.1" y="96.0" width="343.6" height="42.0"/>
<text x="350.9" y="122" class="t2" text-anchor="middle">old tool results</text>
<rect class="w5" x="522.7" y="96.0" width="73.6" height="42.0"/>
<text x="559.5" y="122" class="t2" text-anchor="middle">the calls</text>
<rect class="w6" x="596.4" y="96.0" width="49.1" height="42.0"/>
<text x="620.9" y="122" class="t2" text-anchor="middle">last 5</text>
<text x="655.5" y="123" class="th">126K</text>
<text x="118" y="181" class="th" text-anchor="end">Results cleared</text>
<rect class="w1" x="130.0" y="154.0" width="32.7" height="42.0"/>
<text x="146.4" y="180" class="t2" text-anchor="middle">tools</text>
<rect class="w2" x="162.7" y="154.0" width="12.3" height="42.0"/>
<rect class="w4" x="175.0" y="154.0" width="4.1" height="42.0"/>
<rect class="w5" x="179.1" y="154.0" width="73.6" height="42.0"/>
<text x="215.9" y="180" class="t2" text-anchor="middle">the calls</text>
<rect class="w6" x="252.7" y="154.0" width="49.1" height="42.0"/>
<text x="277.3" y="180" class="t2" text-anchor="middle">last 5</text>
<text x="311.8" y="181" class="th">42K</text>
<text x="118" y="239" class="th" text-anchor="end">Compacted</text>
<rect class="w1" x="130.0" y="212.0" width="32.7" height="42.0"/>
<text x="146.4" y="238" class="t2" text-anchor="middle">tools</text>
<rect class="w2" x="162.7" y="212.0" width="12.3" height="42.0"/>
<rect class="w4" x="175.0" y="212.0" width="4.1" height="42.0"/>
<rect class="w7" x="179.1" y="212.0" width="12.3" height="42.0"/>
<rect class="w6" x="191.4" y="212.0" width="49.1" height="42.0"/>
<text x="215.9" y="238" class="t2" text-anchor="middle">last 5</text>
<text x="250.5" y="239" class="th">27K</text>
<text x="292.455" y="239" class="t2">includes a 3K summary</text>
<path class="axis" d="M130.0 270v5"/>
<text x="130" y="290" class="t2" text-anchor="middle">0</text>
<path class="axis" d="M293.6 270v5"/>
<text x="293.6" y="290" class="t2" text-anchor="middle">40K</text>
<path class="axis" d="M457.3 270v5"/>
<text x="457.3" y="290" class="t2" text-anchor="middle">80K</text>
<path class="axis" d="M620.9 270v5"/>
<text x="620.9" y="290" class="t2" text-anchor="middle">120K</text>
<path class="axis" d="M130 270H649.5"/>
<text x="390" y="312" class="t2" text-anchor="middle">tokens in the request</text>
</svg>
<figcaption>A worked example, to scale: 40 calls of an agent whose tool results average 2,400 tokens. Two thirds of the final request is output the model has already used. Clearing old results keeps the record of what was done (the calls); compaction replaces that record with a summary too.</figcaption>
</figure>

There are four ways to shrink it, from least to most lossy:

1. **Do not let it in.** Return 20 matching lines, not the file. Write large results to disk and return the path with a summary.
2. **Clear old tool results.** Keep the record that `read_file("a.py")` was called and drop its content. The model can call it again.
3. **Compact.** Replace older turns with a summary, and keep the last few turns word for word.
4. **Hand over.** Write the state to a file and start a new session, or give a self-contained part of the work to a subagent that returns only its conclusion.

**Compaction loses what the summary does not mention**, and the model cannot know that anything is missing. A summary prompt should ask by name for the things that hurt to lose: the user's original request and constraints in their own words, decisions with reasons, approaches that failed, files changed, exact identifiers, and the next step. "Summarise the conversation" gives you a narrative and loses the port number.

**Clearing also has a price**, because it rewrites the prefix. In the figure, clearing removes 84K tokens and leaves 30K after the cut to be written again. With reads at 0.1 and writes at 1.25, that call costs $1.25 \times 30 + 0.1 \times 12 = 38.7$ thousand token-equivalents where the untouched prefix would have cost $0.1 \times 126 = 12.6$. Each later call saves $0.1 \times 84 = 8.4$, so clearing pays back after about three calls. With reads at 0.05 it takes about eight. Clear rarely and in large steps. On models that check returned reasoning against its history, use the provider's own context editing or compaction, because a client that rewrites old messages can have the request rejected. A sliding window that drops one message per turn is the worst case: it invalidates the cache on every call.

Cost is only half of the argument. A shorter context is usually also a more accurate one, which can justify compaction before it pays for itself.

## Common failures

| Symptom | Likely cause | Fix |
|---|---|---|
| Rules hold for ten turns, then fade | The rule is 80K tokens back, among material that contradicts it | Compact; repeat the rule in a new message near the end |
| Copies the example's content into answers | Examples too alike | Vary them; label them as examples |
| Confident answer that is not in the documents | No permitted way to say "not found" | State what to do when the answer is absent; require quotations |
| Uses last year's policy | Both versions are in context | Filter before the prompt; date and label sources |
| Fixing one case breaks another | Rules accumulated case by case | Rewrite from principles; run the test set on each change |
| Costs jump with no change in traffic | Cache misses after a deployment | Compare the first differing token of two consecutive requests |
| Good in testing, poor in production | Test inputs shorter and cleaner than real ones | Test on sampled production inputs at realistic context length |

When an answer is wrong, first read the exact rendered request, not the template. A surprising share of prompt bugs are an empty variable, a truncated document or the wrong file.

## See also

- [Retrieval & RAG](retrieval.html): choosing what to put in the context
- [Agents & Tool Use](agents.html): where context grows fastest
- [Inference & Serving](inference.html): what prefix caching and constrained decoding do inside the server
- [Evaluation](evaluation.html): telling whether a prompt change helped
