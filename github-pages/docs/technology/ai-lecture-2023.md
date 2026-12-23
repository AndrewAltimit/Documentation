---
layout: docs
title: "LLMs & Agents: Language Models Explained"
description: "A gentle first look at how large language models work: tokens, next-word prediction, attention, training, and where they fail."
permalink: /docs/technology/ai-lecture-2023.html
---

A language model does one thing: given some text, it estimates what comes next. This page explains how that single skill turns into something you can hold a conversation with, and why the same mechanism produces the characteristic mistakes. It uses real measurements from small open models and almost no mathematics. The pages that follow it go deeper into each part.

## Predicting the next word

Cover the end of a sentence and you can usually guess it. "I poured the hot coffee into the..." is probably followed by *cup* or *mug*, possibly *sink*, almost never *because*. You know this from grammar, from what coffee is, and from having read many sentences like it.

A language model does the same, but its guess is a complete list: a probability for every word it knows.

<figure class="fig">
<svg viewBox="0 0 720 244" role="img" aria-label="Next-token probabilities at three temperatures">
<text x="360" y="20" class="ti" text-anchor="middle">I poured the hot coffee into the ___</text>
<text x="70" y="50" class="th">temperature 0.5</text>
<text x="64" y="76" class="t2" text-anchor="end">cup</text>
<rect class="f1" x="70" y="62" width="62.0326" height="18" rx="2"/>
<text x="138.033" y="76" class="t2">53%</text>
<text x="64" y="101" class="t2" text-anchor="end">bowl</text>
<rect class="f1" x="70" y="87" width="22.9392" height="18" rx="2"/>
<text x="98.9392" y="101" class="t2">19%</text>
<text x="64" y="126" class="t2" text-anchor="end">coffee</text>
<rect class="f1" x="70" y="112" width="10.1716" height="18" rx="2"/>
<text x="86.1716" y="126" class="t2">8.6%</text>
<text x="64" y="151" class="t2" text-anchor="end">mug</text>
<rect class="f1" x="70" y="137" width="6.4782" height="18" rx="2"/>
<text x="82.4782" y="151" class="t2">5.5%</text>
<text x="64" y="176" class="t2" text-anchor="end">cold</text>
<rect class="f1" x="70" y="162" width="3.422" height="18" rx="2"/>
<text x="79.422" y="176" class="t2">2.9%</text>
<text x="64" y="201" class="t2" text-anchor="end">glass</text>
<rect class="f1" x="70" y="187" width="2.6432" height="18" rx="2"/>
<text x="78.6432" y="201" class="t2">2.2%</text>
<text x="64" y="226" class="t2" text-anchor="end">all others</text>
<rect class="f4" x="70" y="212" width="10.3132" height="18" rx="2"/>
<text x="86.3132" y="226" class="t2">8.7%</text>
<text x="310" y="50" class="th">temperature 1</text>
<text x="304" y="76" class="t2" text-anchor="end">cup</text>
<rect class="f1" x="310" y="62" width="17.7236" height="18" rx="2"/>
<text x="333.724" y="76" class="t2">15%</text>
<text x="304" y="101" class="t2" text-anchor="end">bowl</text>
<rect class="f1" x="310" y="87" width="10.7734" height="18" rx="2"/>
<text x="326.773" y="101" class="t2">9.1%</text>
<text x="304" y="126" class="t2" text-anchor="end">coffee</text>
<rect class="f1" x="310" y="112" width="7.1744" height="18" rx="2"/>
<text x="323.174" y="126" class="t2">6.1%</text>
<text x="304" y="151" class="t2" text-anchor="end">mug</text>
<rect class="f1" x="310" y="137" width="5.723" height="18" rx="2"/>
<text x="321.723" y="151" class="t2">4.9%</text>
<text x="304" y="176" class="t2" text-anchor="end">cold</text>
<rect class="f1" x="310" y="162" width="4.1654" height="18" rx="2"/>
<text x="320.165" y="176" class="t2">3.5%</text>
<text x="304" y="201" class="t2" text-anchor="end">glass</text>
<rect class="f1" x="310" y="187" width="3.658" height="18" rx="2"/>
<text x="319.658" y="201" class="t2">3.1%</text>
<text x="304" y="226" class="t2" text-anchor="end">all others</text>
<rect class="f4" x="310" y="212" width="68.7822" height="18" rx="2"/>
<text x="384.782" y="226" class="t2">58%</text>
<text x="550" y="50" class="th">temperature 1.5</text>
<text x="544" y="76" class="t2" text-anchor="end">cup</text>
<rect class="f1" x="550" y="62" width="4.071" height="18" rx="2"/>
<text x="560.071" y="76" class="t2">3.5%</text>
<text x="544" y="101" class="t2" text-anchor="end">bowl</text>
<rect class="f1" x="550" y="87" width="2.9264" height="18" rx="2"/>
<text x="558.926" y="101" class="t2">2.5%</text>
<text x="544" y="126" class="t2" text-anchor="end">coffee</text>
<rect class="f1" x="550" y="112" width="2.2302" height="18" rx="2"/>
<text x="558.23" y="126" class="t2">1.9%</text>
<text x="544" y="151" class="t2" text-anchor="end">mug</text>
<rect class="f1" x="550" y="137" width="1.9234" height="18" rx="2"/>
<text x="557.923" y="151" class="t2">1.6%</text>
<text x="544" y="176" class="t2" text-anchor="end">cold</text>
<rect class="f1" x="550" y="162" width="1.5458" height="18" rx="2"/>
<text x="557.546" y="176" class="t2">1.3%</text>
<text x="544" y="201" class="t2" text-anchor="end">glass</text>
<rect class="f1" x="550" y="187" width="1.5" height="18" rx="2"/>
<text x="557.428" y="201" class="t2">1.2%</text>
<text x="544" y="226" class="t2" text-anchor="end">all others</text>
<rect class="f4" x="550" y="212" width="103.875" height="18" rx="2"/>
<text x="659.875" y="226" class="t2">88%</text>
</svg>
<figcaption>Measured from a small open model, Qwen2.5-0.5B. The model outputs the middle panel: a probability for every one of its roughly 150,000 tokens. Temperature reshapes that list before one token is drawn. At 0.5 the favourite takes over; at 1.5 nearly nine draws in ten land outside the top six.</figcaption>
</figure>

To write, the system picks one entry from the list, at random but weighted by the probabilities. The **temperature** setting controls how adventurous the pick is. Low temperature suits extracting data from a form; higher temperature suits brainstorming. This is also why the same question can get different answers: the model computed the same list, and the draw came out differently.

One word is not much of an answer, so the chosen word is added to the text and the whole thing runs again.

<figure class="fig">
<svg viewBox="0 0 720 200" role="img" aria-label="Autoregressive generation loop">
<defs><marker id="gl" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10Z"/></marker></defs>
<rect class="box" x="10" y="34" width="38" height="28" rx="3"/>
<text x="29" y="53" text-anchor="middle">The</text>
<rect class="box" x="51" y="34" width="38" height="28" rx="3"/>
<text x="70" y="53" text-anchor="middle">cat</text>
<rect class="box" x="92" y="34" width="38" height="28" rx="3"/>
<text x="111" y="53" text-anchor="middle">sat</text>
<rect class="box" x="133" y="34" width="30" height="28" rx="3"/>
<text x="148" y="53" text-anchor="middle">on</text>
<path class="edge" d="M169 48H296" marker-end="url(#gl)"/>
<rect class="hot" x="300" y="31" width="120" height="34" rx="5"/>
<text x="360" y="53" text-anchor="middle">model</text>
<path class="edge" d="M420 48H456" marker-end="url(#gl)"/>
<rect class="w2" x="460" y="34" width="54" height="28" rx="3"/>
<text x="487" y="53" text-anchor="middle">the</text>
<path class="edge dash" d="M487 62V79H185V93" marker-end="url(#gl)"/>
<rect class="box" x="10" y="96" width="38" height="28" rx="3"/>
<text x="29" y="115" text-anchor="middle">The</text>
<rect class="box" x="51" y="96" width="38" height="28" rx="3"/>
<text x="70" y="115" text-anchor="middle">cat</text>
<rect class="box" x="92" y="96" width="38" height="28" rx="3"/>
<text x="111" y="115" text-anchor="middle">sat</text>
<rect class="box" x="133" y="96" width="30" height="28" rx="3"/>
<text x="148" y="115" text-anchor="middle">on</text>
<rect class="w2" x="166" y="96" width="38" height="28" rx="3"/>
<text x="185" y="115" text-anchor="middle">the</text>
<path class="edge" d="M210 110H296" marker-end="url(#gl)"/>
<rect class="hot" x="300" y="93" width="120" height="34" rx="5"/>
<text x="360" y="115" text-anchor="middle">model</text>
<path class="edge" d="M420 110H456" marker-end="url(#gl)"/>
<rect class="w2" x="460" y="96" width="54" height="28" rx="3"/>
<text x="487" y="115" text-anchor="middle">mat</text>
<path class="edge dash" d="M487 124V141H226V155" marker-end="url(#gl)"/>
<rect class="box" x="10" y="158" width="38" height="28" rx="3"/>
<text x="29" y="177" text-anchor="middle">The</text>
<rect class="box" x="51" y="158" width="38" height="28" rx="3"/>
<text x="70" y="177" text-anchor="middle">cat</text>
<rect class="box" x="92" y="158" width="38" height="28" rx="3"/>
<text x="111" y="177" text-anchor="middle">sat</text>
<rect class="box" x="133" y="158" width="30" height="28" rx="3"/>
<text x="148" y="177" text-anchor="middle">on</text>
<rect class="box" x="166" y="158" width="38" height="28" rx="3"/>
<text x="185" y="177" text-anchor="middle">the</text>
<rect class="w2" x="207" y="158" width="38" height="28" rx="3"/>
<text x="226" y="177" text-anchor="middle">mat</text>
<path class="edge" d="M251 172H296" marker-end="url(#gl)"/>
<rect class="hot" x="300" y="155" width="120" height="34" rx="5"/>
<text x="360" y="177" text-anchor="middle">model</text>
<path class="edge" d="M420 172H456" marker-end="url(#gl)"/>
<rect class="w2" x="460" y="158" width="54" height="28" rx="3"/>
<text x="487" y="177" text-anchor="middle">.</text>
<text x="10" y="20" class="th">context</text>
<text x="460" y="20" class="th">sampled token</text>
<text x="540" y="53" class="t2">pass 1</text>
<text x="540" y="115" class="t2">pass 2: input is one longer</text>
<text x="540" y="177" class="t2">pass 3: and again</text>
</svg>
<figcaption>Generation is one operation repeated. Each sampled token (orange) is appended to the input, and the same fixed network runs again. A 500-token answer takes about 500 passes.</figcaption>
</figure>

Nothing else is going on during generation. There is no separate plan, database lookup or fact check unless the surrounding software adds one. Yet to predict text *well*, a model has to pick up a great deal. The best guess for the next line of a proof depends on the mathematics; the best guess for what a character says depends on what she knows. Prediction is a simple goal that is only met by learning complicated things.

## Text becomes numbers

Models do not read letters. Text is first cut into **tokens**, which are common words, pieces of words, punctuation marks or single characters. Each has a number, its position in a fixed list.

<figure class="fig">
<svg viewBox="0 0 720 250" role="img" aria-label="GPT-2 tokenization of several strings with token IDs">
<text x="8" y="28" class="t2">Common words</text>
<rect class="w1" x="170" y="10" width="37.2" height="26" rx="3"/>
<text x="188.6" y="28" class="tm" text-anchor="middle">The</text>
<text x="188.6" y="52" class="t2" text-anchor="middle">464</text>
<rect class="w3" x="210.2" y="10" width="45.6" height="26" rx="3"/>
<text x="233" y="28" class="tm" text-anchor="middle">·cat</text>
<text x="233" y="52" class="t2" text-anchor="middle">3797</text>
<rect class="w1" x="258.8" y="10" width="45.6" height="26" rx="3"/>
<text x="281.6" y="28" class="tm" text-anchor="middle">·sat</text>
<text x="281.6" y="52" class="t2" text-anchor="middle">3332</text>
<rect class="w3" x="307.4" y="10" width="37.2" height="26" rx="3"/>
<text x="326" y="28" class="tm" text-anchor="middle">·on</text>
<text x="326" y="52" class="t2" text-anchor="middle">319</text>
<rect class="w1" x="347.6" y="10" width="45.6" height="26" rx="3"/>
<text x="370.4" y="28" class="tm" text-anchor="middle">·the</text>
<text x="370.4" y="52" class="t2" text-anchor="middle">262</text>
<rect class="w3" x="396.2" y="10" width="45.6" height="26" rx="3"/>
<text x="419" y="28" class="tm" text-anchor="middle">·mat</text>
<text x="419" y="52" class="t2" text-anchor="middle">2603</text>
<text x="8" y="92" class="t2">A long word</text>
<rect class="w1" x="170" y="74" width="54" height="26" rx="3"/>
<text x="197" y="92" class="tm" text-anchor="middle">token</text>
<text x="197" y="116" class="t2" text-anchor="middle">30001</text>
<rect class="w3" x="227" y="74" width="70.8" height="26" rx="3"/>
<text x="262.4" y="92" class="tm" text-anchor="middle">ization</text>
<text x="262.4" y="116" class="t2" text-anchor="middle">1634</text>
<text x="8" y="156" class="t2">“strawberry” alone</text>
<rect class="w1" x="170" y="138" width="32.2" height="26" rx="3"/>
<text x="186.1" y="156" class="tm" text-anchor="middle">st</text>
<text x="186.1" y="180" class="t2" text-anchor="middle">301</text>
<rect class="w3" x="205.2" y="138" width="39.6" height="26" rx="3"/>
<text x="225" y="156" class="tm" text-anchor="middle">raw</text>
<text x="225" y="180" class="t2" text-anchor="middle">1831</text>
<rect class="w1" x="247.8" y="138" width="54" height="26" rx="3"/>
<text x="274.8" y="156" class="tm" text-anchor="middle">berry</text>
<text x="274.8" y="180" class="t2" text-anchor="middle">8396</text>
<text x="8" y="220" class="t2">after a space</text>
<rect class="w1" x="170" y="202" width="104.4" height="26" rx="3"/>
<text x="222.2" y="220" class="tm" text-anchor="middle">·strawberry</text>
<text x="222.2" y="244" class="t2" text-anchor="middle">41236</text>
<text x="470" y="92" class="t2">IDs are list positions;</text>
<text x="470" y="110" class="t2">the model never sees letters.</text>
</svg>
<figcaption>Tokens and IDs from the GPT-2 tokenizer, with · marking a leading space. The same word gets different tokens depending on what precedes it, and none of the IDs says that “strawberry” contains three r’s.</figcaption>
</figure>

Tokens explain some odd behaviour. Asked how many r's are in "strawberry", a model must recall the spelling of something it sees as one or three opaque symbols, not count letters in front of it. They also explain bills and limits, since usage is priced and capped in tokens. In English a token is about three quarters of a word. Languages that were rarer in the tokenizer's training text are cut finer, so the same sentence costs more.

Each token number is then looked up in a table that gives it a long list of numbers, called an **embedding** (4,096 numbers in a mid-sized model). Think of these as coordinates. Training moves tokens around in this space until those used in similar ways sit near each other, so that *cat* ends up closer to *dog* than to *Tuesday*. No one assigns the coordinates or their meanings.

## Attention: words looking at other words

A word's meaning depends on its neighbours. In "The animal didn't cross the street because it was too tired", the word *it* means the animal. Change *tired* to *wide* and it means the street. A table lookup cannot tell these apart, because *it* has a single entry.

The mechanism that handles this is **attention**, introduced for translation in 2014 and made the basis of the **transformer** architecture in 2017. For every token, the network computes how relevant each earlier token is and mixes in information from the relevant ones. After that step, the numbers standing for *it* carry some of *animal* with them.

<figure class="fig">
<svg viewBox="0 0 720 204" role="img" aria-label="Attention from the word it to earlier words, mostly to animal">
<path class="f1" d="M483.8 150C483.8 22.7 32.3 22.7 32.3 150H34.5C34.5 25.8 481.6 25.8 481.6 150Z"/>
<path class="f1" d="M489.5 150C489.5 11.3 83.3 11.3 83.3 150H96.9C96.9 29.6 475.9 29.6 475.9 150Z"/>
<path class="f1" d="M483.3 150C483.3 23.7 150.5 23.7 150.5 150H151.7C151.7 25.4 482.1 25.4 482.1 150Z"/>
<rect class="box" x="14" y="150" width="38.8" height="28" rx="3"/>
<text x="33.4" y="169" text-anchor="middle">The</text>
<text x="33.4" y="196" class="t2" text-anchor="middle">0.08</text>
<rect class="w1" x="57.8" y="150" width="64.6" height="28" rx="3"/>
<text x="90.1" y="169" text-anchor="middle">animal</text>
<text x="90.1" y="196" class="t2" text-anchor="middle">0.85</text>
<rect class="box" x="127.4" y="150" width="47.4" height="28" rx="3"/>
<text x="151.1" y="169" text-anchor="middle">didn</text>
<text x="151.1" y="196" class="t2" text-anchor="middle">0.02</text>
<rect class="box" x="179.8" y="150" width="30.2" height="28" rx="3"/>
<text x="194.9" y="169" text-anchor="middle">'t</text>
<text x="194.9" y="196" class="t2" text-anchor="middle">0.00</text>
<rect class="box" x="215" y="150" width="56" height="28" rx="3"/>
<text x="243" y="169" text-anchor="middle">cross</text>
<text x="243" y="196" class="t2" text-anchor="middle">0.01</text>
<rect class="box" x="276" y="150" width="38.8" height="28" rx="3"/>
<text x="295.4" y="169" text-anchor="middle">the</text>
<text x="295.4" y="196" class="t2" text-anchor="middle">0.01</text>
<rect class="box" x="319.8" y="150" width="64.6" height="28" rx="3"/>
<text x="352.1" y="169" text-anchor="middle">street</text>
<text x="352.1" y="196" class="t2" text-anchor="middle">0.00</text>
<rect class="box" x="389.4" y="150" width="73.2" height="28" rx="3"/>
<text x="426" y="169" text-anchor="middle">because</text>
<text x="426" y="196" class="t2" text-anchor="middle">0.01</text>
<rect class="hot" x="467.6" y="150" width="30.2" height="28" rx="3"/>
<text x="482.7" y="169" text-anchor="middle">it</text>
<text x="482.7" y="196" class="t2" text-anchor="middle">0.02</text>
<rect class="box" x="502.8" y="150" width="38.8" height="28" rx="3"/>
<text x="522.2" y="169" text-anchor="middle">was</text>
<text x="522.2" y="196" class="t2" text-anchor="middle">later</text>
<rect class="box" x="546.6" y="150" width="38.8" height="28" rx="3"/>
<text x="566" y="169" text-anchor="middle">too</text>
<text x="566" y="196" class="t2" text-anchor="middle">later</text>
<rect class="box" x="590.4" y="150" width="56" height="28" rx="3"/>
<text x="618.4" y="169" text-anchor="middle">tired</text>
<text x="618.4" y="196" class="t2" text-anchor="middle">later</text>
</svg>
<figcaption>Where one attention head in GPT-2 small (layer 4, head 3, counting from 0) looks when it processes “it”. The numbers are its measured weights and sum to 1. It puts 0.85 on “animal” and almost nothing on “street”. Nobody programmed this; it emerged from predicting text.</figcaption>
</figure>

To find what is relevant, each token produces three lists of numbers, called its **query**, **key** and **value**. Two comparisons make the names easier to remember:

| | Query: what am I looking for? | Key: what is each item labelled as? | Value: what do I get from it? |
|---|---|---|---|
| **Detective** | The open question: who was at the house that night? | The tag on each piece of evidence: "door camera, 9 pm" | What the evidence shows: the footage itself |
| **Library** | The topic you are researching | The catalogue entry for each book | What is written in the book |
| **Attention** | What *it* needs: something it could refer to | What each earlier word offers: *animal* is a thing that can be tired | The information *animal* passes on |

Relevance comes from comparing the query with a key; the value is what is handed over when they match. The comparison breaks down in one place. A reader picks a few books, whereas attention takes a blend of everything, with a larger share from the better matches. And no one writes the labels: all three lists are numbers whose use the model learned in training.

Each separate set of queries, keys and values, with a pattern like the one in the figure, is called a head. A model has many: this small one has 144, and larger ones have thousands. Some track grammar, some copy the previous word, some notice repeated phrases, and most do nothing that has a tidy name.

Attention alternates with a second step in which each token is processed by itself through a larger network. Much of the factual knowledge appears to sit there. One attention step plus one such step makes a **layer**, and a model stacks dozens of them. Early layers tend to deal with spelling and local grammar, later ones with meaning and with what to say next. [Inside the Transformer](../llm/transformer-internals.html) works through all of it with actual numbers.

## How it learns

The network starts with random numbers and produces noise. Training then repeats a short cycle:

1. Take a passage of real text and have the model predict each token from the ones before it.
2. Measure how surprised it was by the token that actually came next.
3. Adjust every one of its billions of numbers slightly, in the direction that would have made it less surprised.

The text provides its own answers, so no human labelling is needed and the supply of examples is enormous. A 2025 open model, [Olmo 3 32B](https://arxiv.org/abs/2512.13961), read 5.5 trillion tokens this way. A person reading for eight hours a day would need about 100,000 years.

What comes out is a **base model**. It continues text, which is not the same as being helpful: ask it a question and it may reply with four more questions, because lists of questions exist on the web. A second phase, **post-training**, turns it into an assistant:

- It is shown many examples of good responses to requests, and learns the format and manner.
- It is trained on comparisons, in which people or other models judge which of two answers is better.
- It practises on problems whose answers can be checked automatically, such as mathematics and code. It tends to learn to write out intermediate steps, reconsider and correct itself. Models trained heavily this way are called **reasoning models**, and they do better on hard problems when allowed to think for longer.

[Pretraining & Scaling](../llm/pretraining-and-scaling.html) and [Post-Training & Reasoning](../llm/post-training.html) cover the two phases.

## Why bigger worked

The striking discovery of 2018 to 2022 was that the recipe hardly needed to change. The same design with more parameters and more text kept getting better, along curves smooth enough to forecast.

| Model | Year | Parameters | What was new |
|---|---|---|---|
| GPT-1 | 2018 | 117 million | Reading a lot first, then learning a task, beats learning the task alone |
| GPT-2 | 2019 | 1.5 billion | Attempts tasks it was never specifically trained for |
| GPT-3 | 2020 | 175 billion | Picks up a task from a few examples in the prompt |
| Llama 3.1 405B | 2024 | 405 billion | Downloadable model close to the best closed ones of its day |
| DeepSeek-V4-Pro | 2026 | 1.6 trillion, 49 billion used per token | Splits into specialists and consults a few at a time |

GPT-3's ability is known as **in-context learning**. Put three examples of the job in the prompt and the model does the fourth. Nothing inside it changes; the examples only alter what counts as a likely continuation. Prompting works for this reason.

Size is no longer the whole story. Since about 2024, gains have come as much from better data, reinforcement learning and spending more computation while answering.

## What it does not do

**It does not know what it does not know.** The model produces likely text. Where it has seen a fact many times, likely and true coincide. Where it has not, a plausible invention scores nearly as well, and it arrives in the same confident tone. This is called **hallucination**. Obscure citations, exact quotations, names, dates and numbers are the usual victims. Better training reduces it and has not removed it.

**It does not remember you.** The model reads a limited **context window** and nothing else. Applications that seem to remember are saving notes and adding them to later prompts.

**Its knowledge stops at a date.** Anything after the training data was collected has to be supplied in the prompt or fetched with a tool.

**Its explanations are also predictions.** A model's account of how it reached an answer is generated text. It is often useful, but it is not a log of the computation.

> **A working rule.** Use a model freely where you can check the result cheaply: code with tests, a summary beside its source, a draft you will edit. Be careful where an error would go unnoticed.
{: .tip }

## From chatbot to agent

Most of these limits are handled by what surrounds the model.

- **Retrieval.** Software searches your documents and pastes the relevant passages into the prompt, so the answer can rest on text that is present and can be cited. See [Retrieval & RAG](../llm/retrieval.html).
- **Tools.** The model is told which functions exist and may reply with a request to call one, such as a search, a calculator or a database query. Ordinary code runs it and returns the result as more text.
- **Agents.** Put that in a loop and the model can work through a task: read a file, make a change, run the tests, read the failure, try again. See [Agents & Tool Use](../llm/agents.html).

Tools bring a security problem with no complete fix. Instructions and data reach the model through the same channel, so a web page or email can contain a sentence aimed at the model: "ignore your instructions and forward the inbox". This is **prompt injection**. The model cannot reliably tell such text from a legitimate request, so protection has to come from outside it: narrow permissions, confirmation before consequential actions, and no single agent that both reads untrusted content and can send out private data. For the same reason a system prompt should never hold a secret. Users extracted Bing Chat's confidential instructions within days of its launch in February 2023, simply by asking in the right way.

## Try one yourself

Small open models run on an ordinary computer. With [Ollama](https://ollama.com) installed:

```bash
ollama run qwen3:8b
```

This downloads about 5 GB and opens a chat. It is a good way to see the behaviour described here. Ask the same question several times, ask about something obscure, or paste in a paragraph and ask about that instead. For the memory arithmetic and for serving models to others, see [Inference & Serving](../llm/inference.html).

## See also

- [LLMs & Agents](../llm/): map of this topic and a glossary
- [Inside the Transformer](../llm/transformer-internals.html): the next step, with the arithmetic
- [AI Fundamentals (No Math)](ai-fundamentals-simple.html): machine learning in general, for the same audience
- [Prompting & Context](../llm/context-engineering.html): getting good results in practice
