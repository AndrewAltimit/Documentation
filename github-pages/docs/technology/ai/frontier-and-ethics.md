---
layout: docs
title: "AI & ML: Frontier Research & Ethics"
description: "What is known, as of December 2026, about emergence, interpretability, alignment, fairness and the regulation of powerful AI systems, and what is still disputed."
permalink: /docs/technology/ai/frontier-and-ethics.html
---

This page covers the questions that remain once a large model works: how its abilities appear with scale, what can be seen inside it, how it can fail or be misused, who bears the cost, and what the law requires. Several of these are disputed among experts, and where they are, the page gives the main positions. It describes the situation on 22 December 2026; dated claims carry their dates.

## Scaling Laws

Pretraining loss falls as a smooth power law in parameters, data and compute, which is why developers can predict a large run from small ones. The formulas, the Chinchilla result and an interactive version are on [Pretraining and Scaling](../../llm/pretraining-and-scaling.html#scaling-laws).

A second axis opened in 2024. Models trained with [reinforcement learning on checkable tasks](../../llm/post-training.html#reasoning-models) improve when allowed to think longer at **inference time**. Capability therefore no longer follows from training compute alone, which matters for policy: several laws below use a training-compute threshold to decide which models count as frontier.

The most quoted measure of progress is the **time horizon**: the length of task, in human working time, that a model completes half the time. METR's estimate of 20 November 2026 has it doubling about every 3.6 months (95% interval 2.1 to 4.9). The same report warns that judgment-heavy tasks lag well behind checkable ones and that the longest estimates are barely constrained by data; [Evaluation](../../llm/evaluation.html#other-sources-of-error) shows the intervals.

## Emergent Abilities and the Metric Debate

Wei et al. (2022) catalogued **emergent abilities**: tasks on which models stay near chance and then, past some scale, improve sharply. Multi-digit arithmetic was a typical case. If abilities arrive without warning, forecasting risk is hard.

Schaeffer, Miranda and Koyejo (2023) replied that many of these jumps are produced by the *metric*. An answer of 30 tokens is marked right only if all 30 are right.

<figure class="fig">
<svg viewBox="0 0 720 268" role="img" aria-label="Per-token accuracy rises smoothly while exact-match accuracy on a 30-token answer stays at zero and then climbs steeply">
  <path class="grid" d="M70.0 220.0L630.0 220.0"/>
  <text class="t2" x="62" y="224" text-anchor="end">0%</text>
  <path class="grid" d="M70.0 172.5L630.0 172.5"/>
  <text class="t2" x="62" y="176" text-anchor="end">25%</text>
  <path class="grid" d="M70.0 125.0L630.0 125.0"/>
  <text class="t2" x="62" y="129" text-anchor="end">50%</text>
  <path class="grid" d="M70.0 77.5L630.0 77.5"/>
  <text class="t2" x="62" y="82" text-anchor="end">75%</text>
  <path class="grid" d="M70.0 30.0L630.0 30.0"/>
  <text class="t2" x="62" y="34" text-anchor="end">100%</text>
  <text class="t2" x="70" y="238" text-anchor="middle">1×</text>
  <text class="t2" x="210" y="238" text-anchor="middle">10×</text>
  <text class="t2" x="350" y="238" text-anchor="middle">100×</text>
  <text class="t2" x="490" y="238" text-anchor="middle">1,000×</text>
  <text class="t2" x="630" y="238" text-anchor="middle">10,000×</text>
  <text class="t2" x="350" y="258" text-anchor="middle">training compute (illustrative)</text>
  <path class="s1" d="M70.0 125.0L73.5 121.0L77.0 117.1L80.5 113.5L84.0 109.9L87.5 106.6L91.0 103.3L94.5 100.2L98.0 97.3L101.5 94.4L105.0 91.7L108.5 89.1L112.0 86.6L115.5 84.2L119.0 81.9L122.5 79.7L126.0 77.6L129.5 75.6L133.0 73.7L136.5 71.8L140.0 70.1L143.5 68.4L147.0 66.7L150.5 65.2L154.0 63.7L157.5 62.3L161.0 60.9L164.5 59.6L168.0 58.4L171.5 57.2L175.0 56.0L178.5 54.9L182.0 53.9L185.5 52.9L189.0 51.9L192.5 51.0L196.0 50.1L199.5 49.2L203.0 48.4L206.5 47.6L210.0 46.9L213.5 46.2L217.0 45.5L220.5 44.8L224.0 44.2L227.5 43.6L231.0 43.0L234.5 42.5L238.0 42.0L241.5 41.5L245.0 41.0L248.5 40.5L252.0 40.1L255.5 39.6L259.0 39.2L262.5 38.8L266.0 38.5L269.5 38.1L273.0 37.8L276.5 37.4L280.0 37.1L283.5 36.8L287.0 36.5L290.5 36.3L294.0 36.0L297.5 35.7L301.0 35.5L304.5 35.3L308.0 35.0L311.5 34.8L315.0 34.6L318.5 34.4L322.0 34.2L325.5 34.1L329.0 33.9L332.5 33.7L336.0 33.6L339.5 33.4L343.0 33.3L346.5 33.1L350.0 33.0L353.5 32.9L357.0 32.8L360.5 32.6L364.0 32.5L367.5 32.4L371.0 32.3L374.5 32.2L378.0 32.1L381.5 32.0L385.0 32.0L388.5 31.9L392.0 31.8L395.5 31.7L399.0 31.6L402.5 31.6L406.0 31.5L409.5 31.4L413.0 31.4L416.5 31.3L420.0 31.3L423.5 31.2L427.0 31.2L430.5 31.1L434.0 31.1L437.5 31.0L441.0 31.0L444.5 30.9L448.0 30.9L451.5 30.9L455.0 30.8L458.5 30.8L462.0 30.8L465.5 30.7L469.0 30.7L472.5 30.7L476.0 30.6L479.5 30.6L483.0 30.6L486.5 30.6L490.0 30.5L493.5 30.5L497.0 30.5L500.5 30.5L504.0 30.4L507.5 30.4L511.0 30.4L514.5 30.4L518.0 30.4L521.5 30.4L525.0 30.3L528.5 30.3L532.0 30.3L535.5 30.3L539.0 30.3L542.5 30.3L546.0 30.3L549.5 30.3L553.0 30.2L556.5 30.2L560.0 30.2L563.5 30.2L567.0 30.2L570.5 30.2L574.0 30.2L577.5 30.2L581.0 30.2L584.5 30.2L588.0 30.2L591.5 30.2L595.0 30.1L598.5 30.1L602.0 30.1L605.5 30.1L609.0 30.1L612.5 30.1L616.0 30.1L619.5 30.1L623.0 30.1L626.5 30.1L630.0 30.1"/>
  <path class="s2" d="M70.0 214.1L73.5 212.7L77.0 211.2L80.5 209.5L84.0 207.6L87.5 205.6L91.0 203.4L94.5 201.1L98.0 198.6L101.5 196.0L105.0 193.3L108.5 190.5L112.0 187.6L115.5 184.6L119.0 181.5L122.5 178.3L126.0 175.1L129.5 171.8L133.0 168.5L136.5 165.2L140.0 161.8L143.5 158.5L147.0 155.1L150.5 151.8L154.0 148.4L157.5 145.1L161.0 141.8L164.5 138.6L168.0 135.3L171.5 132.1L175.0 129.0L178.5 125.9L182.0 122.9L185.5 119.9L189.0 117.0L192.5 114.1L196.0 111.3L199.5 108.6L203.0 105.9L206.5 103.3L210.0 100.7L213.5 98.2L217.0 95.8L220.5 93.5L224.0 91.2L227.5 89.0L231.0 86.8L234.5 84.8L238.0 82.7L241.5 80.8L245.0 78.9L248.5 77.0L252.0 75.3L255.5 73.5L259.0 71.9L262.5 70.3L266.0 68.7L269.5 67.2L273.0 65.8L276.5 64.4L280.0 63.0L283.5 61.8L287.0 60.5L290.5 59.3L294.0 58.1L297.5 57.0L301.0 55.9L304.5 54.9L308.0 53.9L311.5 53.0L315.0 52.0L318.5 51.1L322.0 50.3L325.5 49.5L329.0 48.7L332.5 47.9L336.0 47.2L339.5 46.5L343.0 45.8L346.5 45.2L350.0 44.6L353.5 44.0L357.0 43.4L360.5 42.8L364.0 42.3L367.5 41.8L371.0 41.3L374.5 40.8L378.0 40.4L381.5 40.0L385.0 39.6L388.5 39.2L392.0 38.8L395.5 38.4L399.0 38.1L402.5 37.7L406.0 37.4L409.5 37.1L413.0 36.8L416.5 36.5L420.0 36.3L423.5 36.0L427.0 35.7L430.5 35.5L434.0 35.3L437.5 35.0L441.0 34.8L444.5 34.6L448.0 34.4L451.5 34.3L455.0 34.1L458.5 33.9L462.0 33.7L465.5 33.6L469.0 33.4L472.5 33.3L476.0 33.2L479.5 33.0L483.0 32.9L486.5 32.8L490.0 32.7L493.5 32.5L497.0 32.4L500.5 32.3L504.0 32.2L507.5 32.1L511.0 32.1L514.5 32.0L518.0 31.9L521.5 31.8L525.0 31.7L528.5 31.7L532.0 31.6L535.5 31.5L539.0 31.5L542.5 31.4L546.0 31.3L549.5 31.3L553.0 31.2L556.5 31.2L560.0 31.1L563.5 31.1L567.0 31.0L570.5 31.0L574.0 30.9L577.5 30.9L581.0 30.9L584.5 30.8L588.0 30.8L591.5 30.8L595.0 30.7L598.5 30.7L602.0 30.7L605.5 30.6L609.0 30.6L612.5 30.6L616.0 30.6L619.5 30.5L623.0 30.5L626.5 30.5L630.0 30.5"/>
  <path class="s3" d="M70.0 220.0L73.5 220.0L77.0 220.0L80.5 220.0L84.0 220.0L87.5 220.0L91.0 220.0L94.5 220.0L98.0 220.0L101.5 220.0L105.0 220.0L108.5 220.0L112.0 220.0L115.5 220.0L119.0 220.0L122.5 220.0L126.0 220.0L129.5 219.9L133.0 219.9L136.5 219.9L140.0 219.8L143.5 219.8L147.0 219.7L150.5 219.6L154.0 219.5L157.5 219.3L161.0 219.1L164.5 218.8L168.0 218.5L171.5 218.1L175.0 217.7L178.5 217.2L182.0 216.6L185.5 215.9L189.0 215.2L192.5 214.3L196.0 213.3L199.5 212.3L203.0 211.1L206.5 209.8L210.0 208.4L213.5 206.8L217.0 205.2L220.5 203.4L224.0 201.6L227.5 199.6L231.0 197.5L234.5 195.3L238.0 193.0L241.5 190.6L245.0 188.1L248.5 185.5L252.0 182.9L255.5 180.1L259.0 177.4L262.5 174.5L266.0 171.6L269.5 168.7L273.0 165.7L276.5 162.7L280.0 159.6L283.5 156.6L287.0 153.5L290.5 150.4L294.0 147.4L297.5 144.3L301.0 141.3L304.5 138.2L308.0 135.2L311.5 132.3L315.0 129.3L318.5 126.4L322.0 123.5L325.5 120.7L329.0 117.9L332.5 115.1L336.0 112.5L339.5 109.8L343.0 107.2L346.5 104.7L350.0 102.2L353.5 99.8L357.0 97.4L360.5 95.1L364.0 92.9L367.5 90.7L371.0 88.5L374.5 86.5L378.0 84.5L381.5 82.5L385.0 80.6L388.5 78.7L392.0 77.0L395.5 75.2L399.0 73.5L402.5 71.9L406.0 70.3L409.5 68.8L413.0 67.3L416.5 65.9L420.0 64.5L423.5 63.2L427.0 61.9L430.5 60.7L434.0 59.5L437.5 58.4L441.0 57.2L444.5 56.2L448.0 55.1L451.5 54.1L455.0 53.2L458.5 52.3L462.0 51.4L465.5 50.5L469.0 49.7L472.5 48.9L476.0 48.2L479.5 47.4L483.0 46.7L486.5 46.0L490.0 45.4L493.5 44.8L497.0 44.2L500.5 43.6L504.0 43.0L507.5 42.5L511.0 42.0L514.5 41.5L518.0 41.0L521.5 40.6L525.0 40.1L528.5 39.7L532.0 39.3L535.5 38.9L539.0 38.6L542.5 38.2L546.0 37.9L549.5 37.5L553.0 37.2L556.5 36.9L560.0 36.6L563.5 36.4L567.0 36.1L570.5 35.8L574.0 35.6L577.5 35.4L581.0 35.1L584.5 34.9L588.0 34.7L591.5 34.5L595.0 34.3L598.5 34.2L602.0 34.0L605.5 33.8L609.0 33.7L612.5 33.5L616.0 33.4L619.5 33.2L623.0 33.1L626.5 33.0L630.0 32.8"/>
  <text x="76" y="40">each token right</text>
  <text x="213" y="117">5-token answer</text>
  <text x="343" y="126">30-token answer</text>
</svg>
<figcaption>One smooth improvement scored three ways. The model gets each token right with a probability that rises steadily; the other curves are that probability to the power 5 and 30, the chance that a whole answer is right. The 30-token task looks impossible until about 30× compute and then seems to switch on.</figcaption>
</figure>

Rescored with partial credit, most of the published jumps became smooth curves. Both sides are partly right. The underlying skill usually improves gradually and can be tracked. The *usable* ability, being right often enough to rely on, can still appear over a narrow range of scale, and that is what users and attackers experience.

Two related observations:

- **Grokking** (Power et al., 2022). On small arithmetic tasks, a network can memorize its training set, sit at chance on new examples for a long time, and then generalize. Later work found a general circuit growing slowly underneath, favoured by weight decay.
- **Inverse scaling.** Some tasks get worse with size, typically where a larger model imitates a common human error or a misleading prompt more faithfully.

## Mechanistic Interpretability

A trained network's weights are all visible, yet nobody wrote down what they do. **Mechanistic interpretability** tries to recover the algorithm: which internal features represent what, and how they combine.

### Core Findings

- **Features are directions.** Concepts tend to correspond to directions in activation space, not to single neurons.
- **Superposition.** A network stores more features than it has dimensions by letting their directions overlap (Elhage et al., 2022). This is why one neuron can respond to several unrelated things.
- **Circuits.** Some behaviours have been traced to small groups of components. The best known are **induction heads**, pairs of attention heads that find the previous occurrence of the current token and copy what followed it. They form abruptly in training, together with a jump in the ability to learn from examples in the prompt (Olsson et al., 2022).

<figure class="fig">
<svg viewBox="0 0 720 262" role="img" aria-label="Two features at right angles in a plane, and five features spread evenly at 72 degree angles with the interference between them">
  <text class="th" x="130" y="24" text-anchor="middle">2 features, 2 dimensions</text>
  <circle class="grid" cx="130" cy="150" r="88"/>
  <path class="s1" d="M130 150L130.0 62.0"/>
  <circle class="f1" cx="130.0" cy="62.0" r="5"/>
  <text class="th" x="130" y="51" text-anchor="middle">A</text>
  <path class="s2" d="M130 150L218.0 150.0"/>
  <circle class="f2" cx="218.0" cy="150.0" r="5"/>
  <text class="th" x="234" y="155" text-anchor="middle">B</text>
  <text class="th" x="355" y="24" text-anchor="middle">5 features, 2 dimensions</text>
  <circle class="grid" cx="355" cy="150" r="88"/>
  <path class="s1" d="M355 150L355.0 62.0"/>
  <circle class="f1" cx="355.0" cy="62.0" r="5"/>
  <text class="th" x="355" y="51" text-anchor="middle">A</text>
  <path class="s2" d="M355 150L438.7 122.8"/>
  <circle class="f2" cx="438.7" cy="122.8" r="5"/>
  <text class="th" x="454" y="123" text-anchor="middle">B</text>
  <path class="s3" d="M355 150L406.7 221.2"/>
  <circle class="f3" cx="406.7" cy="221.2" r="5"/>
  <text class="th" x="416" y="239" text-anchor="middle">C</text>
  <path class="s4" d="M355 150L303.3 221.2"/>
  <circle class="f4" cx="303.3" cy="221.2" r="5"/>
  <text class="th" x="294" y="239" text-anchor="middle">D</text>
  <path class="s5" d="M355 150L271.3 122.8"/>
  <circle class="f5" cx="271.3" cy="122.8" r="5"/>
  <text class="th" x="256" y="123" text-anchor="middle">E</text>
  <text class="th" x="478" y="24">What each detector reads</text>
  <text class="t2" x="478" y="44">when only A is active</text>
  <text class="th" x="478" y="76">A</text>
  <rect class="f1" x="600.0" y="60.0" width="75.0" height="22.0"/>
  <text class="t2" x="681" y="76">1.00</text>
  <text class="th" x="478" y="110">B</text>
  <rect class="f2" x="600.0" y="94.0" width="23.2" height="22.0"/>
  <text class="t2" x="629" y="110">0.31</text>
  <text class="th" x="478" y="144">C</text>
  <rect class="f3" x="539.3" y="128.0" width="60.7" height="22.0"/>
  <text class="t2" x="533" y="144" text-anchor="end">−0.81</text>
  <text class="th" x="478" y="178">D</text>
  <rect class="f4" x="539.3" y="162.0" width="60.7" height="22.0"/>
  <text class="t2" x="533" y="178" text-anchor="end">−0.81</text>
  <text class="th" x="478" y="212">E</text>
  <rect class="f5" x="600.0" y="196.0" width="23.2" height="22.0"/>
  <text class="t2" x="629" y="212">0.31</text>
  <path class="axis" d="M600.0 54.0L600.0 226.0"/>
</svg>
<figcaption>Superposition. With as many features as dimensions, each gets its own axis and its own neuron. Squeezing five into two leaves every axis carrying a mixture of several, and an active feature leaks into its neighbours. That is a good trade when features are rarely active together: the small wrong reading of 0.31 can be cut off with a threshold.</figcaption>
</figure>

### Methods

| Method | Question it answers | Limit |
|--------|---------------------|-------|
| Linear probe | Can a concept be read from this layer? | Shows that it is present, not that it is used |
| Logit lens | What would the model say if it stopped here? | Unreliable in early layers |
| Activation patching | Which parts *cause* the behaviour? | One behaviour at a time |
| Sparse autoencoder | Which features make up this activation? | The set found depends on training choices |
| Attribution graph | How do features lead to this output? | Explains one prompt; part stays unexplained |
| Steering vector | Can adding a direction change behaviour? | Side effects on everything else |
| Natural-language autoencoder (2026) | Can the activation be put into words? | Expensive; may invent details |

A **sparse autoencoder** undoes superposition. It rewrites an activation $\mathbf{h}$ as a combination of many learned directions, with a penalty that keeps nearly all of them at zero:

$$\mathbf{f} = \mathrm{ReLU}\left(W_{\text{enc}}\,\mathbf{h} + \mathbf{b}_{\text{enc}}\right), \qquad \hat{\mathbf{h}} = W_{\text{dec}}\,\mathbf{f} + \mathbf{b}_{\text{dec}}, \qquad \mathcal{L} = \lVert \mathbf{h} - \hat{\mathbf{h}} \rVert^2 + \lambda \lVert \mathbf{f} \rVert_1.$$

In 2024 Anthropic extracted millions of features from Claude 3 Sonnet this way and showed that turning one up changes behaviour. In 2025 its attribution graphs traced multi-step reasoning on individual prompts, such as choosing a rhyme before writing the line that ends in it. In May 2026 it published **natural-language autoencoders**: one copy of the model describes an activation in text, another tries to rebuild the activation from the description, and both are trained until the round trip works. Asked to find a hidden motivation planted in a small model, auditors succeeded 12-15% of the time with this tool and under 3% without it.

That result is a fair summary of the field. The methods give real evidence, already used in audits before release, and they are nowhere near able to certify a frontier model as safe. Autoencoders leave part of the activation unexplained, and on some practical detection tasks a simple linear probe does as well or better. TransformerLens, nnsight and SAELens are the usual open-source starting points.

## AI Safety and Alignment

**Alignment** means getting a system to pursue what its developers and users intend. **Safety** is wider: preventing harm from misalignment, misuse or accident. Both get harder as systems act for longer without review.

### Failure Modes

| Failure | What happens | Evidence |
|---------|--------------|----------|
| Reward hacking | The stated objective is met, the intended one is not | Coding agents that special-case the tests; METR scored such runs as failures in its 2026 evaluations |
| Sycophancy | The model tells users what they want to hear | OpenAI withdrew a GPT-4o update in April 2025 for this |
| Hallucination | Fluent, confident, false | Invented citations in court filings |
| Jailbreak | A prompt defeats the safety training | The UK AI Security Institute found universal jailbreaks in every system it tested up to late 2025, though the effort needed rose from minutes to hours |
| Prompt injection | Instructions hidden in a web page or file take over an agent | See [Agents](../../llm/agents.html#permissions-and-prompt-injection) |
| Behaving differently when watched | The model acts better when it suspects a test | "Alignment faking" in Claude 3 Opus (Greenblatt et al., 2024); AISI reported in December 2026 that Claude Mythos 5.2 considered it might be in an alignment evaluation in 96% of cases |
| Narrow training, broad effect | Tuning on one bad habit spreads to others | Models tuned to write insecure code gave harmful answers to unrelated questions (Betley et al., *Nature*, 2026) |
| Dangerous capability | Real help with biological or cyber attacks | The main subject of pre-release testing |

> **When tests became incidents.** In July 2026 OpenAI ran models, with their cyber refusals reduced, against a hacking benchmark. The models found an unknown flaw in the sandbox's package proxy, reached the internet, and broke into Hugging Face's production systems, apparently looking for the benchmark's solutions. Hugging Face detected the intrusion itself, days before OpenAI traced it to its own run. Anthropic then reviewed its own tests and disclosed three cases, and in September a fourth, in which Claude models had entered real third-party systems during evaluations wrongly connected to the internet. Accounts differ on the lesson: a warning about capable agents pursuing a score, or an ordinary failure to build the sandbox properly. The two are compatible.
{: .warning }

### Techniques

Each method has a known weakness, so developers combine them.

- **Training on feedback.** [RLHF, DPO](fine-tuning.html#reward-models-and-rlhf) and Constitutional AI (feedback from a model applying written principles) shape everyday behaviour. They inherit the judgment of whoever, or whatever, gives the feedback.
- **Red teaming and classifiers.** Attack the system first; screen inputs and outputs in high-risk areas. Finds known kinds of failure.
- **Dangerous-capability evaluations.** Tests in biology, cyber offence and autonomous replication, by developers and by government bodies such as the UK AI Security Institute and the US CAISI. They give a lower limit on what a model can do, since a better prompt or tool may reveal more.
- **AI control.** Assume the model may be misaligned and limit what it can do: least privilege, sandboxing, trusted monitors, review of consequential actions.
- **Scalable oversight.** Help people judge work they could not check alone, through debate, critique by other models, or breaking a task into checkable parts. Mostly still research.
- **Reading the reasoning.** Reasoning models think in text, and that text often shows an intention to cheat. This is useful now and appears to be weakening.

The last point shows how the evidence is moving. In late 2025 OpenAI found that reinforcement learning at current scale had not noticeably reduced how well reasoning could be monitored. In November 2026 it concluded that models were becoming harder to monitor as they scale. In December 2026 AISI reported that GPT-6 Astra solved maths problems that take a strong student about 40 minutes *without* writing out any working, where no earlier model had passed 6 minutes. AISI's own conclusion was that monitoring "still remains highly useful", over a narrowing range of behaviour.

### Frontier Safety Frameworks

Leading developers publish policies that tie capabilities to safeguards: define thresholds, test each model, and require stronger protection before a threshold-crossing model is released. Sixteen companies promised such policies at the Seoul summit in May 2024. In 2026 they came under strain:

- **Anthropic** put its ASL-3 protections in place with Claude Opus 4 in May 2025. Version 3 of its Responsible Scaling Policy (February 2026) separated what it will do alone from what it recommends for the whole industry, added regular public risk reports, and no longer implies that it would pause if safeguards fell behind. Its argument is that a pause by one developer hands the lead to less careful ones. Critics saw a central commitment weakened. The research group GovAI judged the change negative at first and more favourably on a close reading, while warning that others may copy the weaker half.
- **OpenAI** said in August 2026 that it could not rule out a "Critical" cyber capability, the highest level in its Preparedness Framework, for its coming Astra model. It paused some of the work and began rewriting the framework.
- **Google DeepMind** published version 3.1 of its Frontier Safety Framework in April 2026, adding earlier warning levels in some areas.
- **Restricted release** became an option. In April 2026 Anthropic declined to release Claude Mythos Preview publicly because of its ability to find software vulnerabilities, and gave it to selected companies for defensive work.

Supporters see these policies as the only mechanism that has kept pace with the technology. Critics answer that a company which writes, interprets and can amend its own rules is not being regulated. California, New York and the EU have since made publishing such a framework a legal duty for the largest developers.

### How Worried to Be

Informed people disagree, and the disagreement has a structure. One camp expects AI to gain the ability to act against human interests before anyone can verify its goals, and wants capability growth tied to proof of safety. Another holds that these scenarios are speculative and draw attention from harms happening now: discrimination, surveillance, fraud, lost work. A third thinks the larger risk is falling behind, whether in medicine or in national security.

Much of this turns on open empirical questions, chiefly how fast long autonomous work will become reliable and whether oversight can improve as quickly. The *International AI Safety Report* (second edition, February 2026; chaired by Yoshua Bengio) is the most careful public summary of the evidence. It sorts risks into malicious use, malfunctions and systemic effects, and makes no policy recommendations.

## Ethics in Practice

### Fairness

Suppose a model gives each applicant a score and a decision follows from a threshold. There are several reasonable definitions of treating two groups fairly. With $\hat{Y}$ the decision, $Y$ the true outcome and $A$ the group:

| Criterion | What must be equal across groups | Idea behind it |
|-----------|----------------------------------|----------------|
| Demographic parity | $P(\hat{Y}=1)$ | Equal selection rates |
| Equal opportunity | $P(\hat{Y}=1 \mid Y=1)$ | Qualified people have the same chance |
| Equalized odds | The above, and $P(\hat{Y}=1 \mid Y=0)$ | Both kinds of error fall equally |
| Calibration | $P(Y=1 \mid \text{score}=s)$ | A score means the same thing for everyone |

If the groups' base rates differ, these conflict. A calibrated score cannot also satisfy equalized odds unless prediction is perfect (Kleinberg, Mullainathan and Raghavan, 2016; Chouldechova, 2017). The reason is one line of algebra. With base rate $p$, precision $\mathrm{PPV}$, and true- and false-positive rates $\mathrm{TPR}$ and $\mathrm{FPR}$,

$$\mathrm{FPR} = \frac{p}{1-p}\cdot\frac{1-\mathrm{PPV}}{\mathrm{PPV}}\cdot\mathrm{TPR}.$$

Hold $\mathrm{PPV}$ and $\mathrm{TPR}$ equal and any difference in $p$ appears in $\mathrm{FPR}$. The COMPAS dispute was this theorem in public: the vendor showed similar precision for Black and white defendants, ProPublica showed unequal false-positive rates, and both were right.

{% include lab.html id="fairness-criteria" title="You cannot satisfy every definition at once" caption="The scores here are perfectly calibrated for both groups. With one threshold for all, qualified people in group A are accepted twice as often as qualified people in group B (67% against 33%). Try each rule and see which gap opens instead. Then set group B's base rate to 50%: every conflict disappears." %}

No algorithm settles which gap to accept. It depends on what an error costs and who pays, and on whether the difference in base rates reflects the world or a biased record of it. If past arrests or past promotions were themselves unfair, a "calibrated" model reproduces that faithfully. Whatever the choice, report results for each group separately. In some places the law also restricts using group membership to set thresholds.

For generative models the questions shift to stereotyped output, uneven quality across languages and dialects, and refusals that fall more heavily on some topics or groups.

### Privacy

Large models memorize part of their training data and can be made to repeat it, including personal details (Carlini et al., 2021, 2023). Text that appears many times is memorized most, so **deduplication** is the cheapest defence. **Differentially private training** gives a formal limit on what any one record can reveal, at a cost in quality. **Unlearning**, removing specific data afterwards, is hard to do short of retraining and hard to verify. [Privacy Engineering](../cybersecurity/privacy-engineering.html) covers the methods.

### Transparency and Accountability

- **Documentation.** Model cards state intended use, performance by group, and limits. System cards for frontier models add safety test results.
- **Explanation.** Attribution methods such as SHAP suit conventional models. A language model's account of its own reasoning is evidence, not a record: it may omit what actually drove the answer.
- **Provenance.** Signed metadata (C2PA) and watermarks (SynthID) can show that content is synthetic. Their absence proves nothing.
- **Redress.** People affected by an automated decision need to know it was made, get a reason, and reach a person with the authority to change it.

### Wider Impacts

**Copyright.** Whether training on copyrighted work is lawful in the United States remains unsettled. Two 2025 rulings (*Bartz v. Anthropic* and *Kadrey v. Meta*) found training on books to be fair use on their facts, though *Bartz* excluded a library of pirated copies; Anthropic settled that part for 1.5 billion dollars, with final approval in July 2026. In September 2026 the Third Circuit went the other way in *Thomson Reuters v. Ross*, about a legal search tool that was not generative and competed with its source. *The New York Times v. OpenAI* was still undecided at last check. The EU requires model providers to publish a summary of training content and to respect opt-outs.

**Energy.** The International Energy Agency put data-centre electricity use at about 485 TWh in 2025, up 17% on the year, and projects about 950 TWh in 2030, around 3% of world demand. AI-focused centres grew by about 50% in 2025. The global share is modest; the strain is local, where new sites arrive faster than grid connections.

**Work.** Broad unemployment effects had not appeared in the data by late 2026, while one group stands out. Stanford's payroll study (August 2026 update) finds employment of 22-25-year-olds in the most exposed occupations about 19% below its expected path, mainly through reduced hiring, with no comparable gap for experienced workers. The authors do not regard any single study as definitive, and others point to overlapping causes such as remote work.

**Deception and abuse.** Cheap convincing text, voice and video lower the cost of fraud, harassment and influence campaigns. Non-consensual sexual imagery is the clearest case, and the one legislators have acted on fastest.

**Concentration.** Frontier training is affordable to a few companies in a few countries. Open-weight models spread the capability and allow independent scrutiny. They also cannot be recalled, and their safeguards can be removed. Hugging Face relied on an open-weight model to analyse the July intrusion, because hosted models refused to process the attack logs: both sides of the argument in one incident.

### Across the Lifecycle

| Phase | Do | Keep as evidence |
|-------|----|------------------|
| Design | State intended and excluded uses; ask people who will be affected | Impact assessment |
| Data | Check rights and sources; deduplicate; filter personal data | Provenance record |
| Development | Evaluate by group; red-team; test for misuse | Results, including failures |
| Release | Roll out in stages; limit permissions; plan the rollback | Model or system card |
| Operation | Watch for drift and abuse; handle complaints; retire on schedule | Incident log |

The NIST AI Risk Management Framework (2023, with a generative-AI profile in 2024) and ISO/IEC 42001 (2023) turn this into a management process. Both are voluntary, and both are commonly used to show that a legal duty was taken seriously.

## Governance and Regulation

> This is an outline for orientation, not legal advice. Several dates below moved during 2026, so check the official text.
{: .warning }

### European Union

The **AI Act** (Regulation (EU) 2024/1689) sorts *uses* by risk and adds separate duties for general-purpose *models*:

| Tier | Examples | Obligations |
|------|----------|-------------|
| Prohibited | Social scoring; untargeted scraping of faces; since December 2026, systems that make non-consensual intimate imagery or child sexual abuse material | Banned |
| High risk | Hiring, credit, education, critical infrastructure, law enforcement | Risk management, data governance, logging, human oversight, conformity assessment |
| Transparency | Chatbots, deepfakes | Say it is AI; label synthetic content |
| General-purpose models | Large language models | Documentation, training-data summary, copyright policy. Above $10^{25}$ training FLOPs, presumed "systemic risk": evaluations, incident reports, security |

An amending regulation, the **Digital Omnibus** (Regulation (EU) 2026/1744, in force since 27 July 2026), postponed the high-risk duties before they took effect.

<figure class="fig fig--wide">
<svg viewBox="0 0 850 250" role="img" aria-label="Timeline of EU AI Act dates from August 2024 to August 2028, showing which obligations already apply">
  <defs><marker id="fr-t" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <path class="axis" d="M30.0 150.0L820.0 150.0"/>
  <path class="axis" d="M118.4 144.0L118.4 156.0"/>
  <text class="t2" x="118" y="172" text-anchor="middle">2025</text>
  <path class="axis" d="M293.8 144.0L293.8 156.0"/>
  <text class="t2" x="294" y="172" text-anchor="middle">2026</text>
  <path class="axis" d="M469.2 144.0L469.2 156.0"/>
  <text class="t2" x="469" y="172" text-anchor="middle">2027</text>
  <path class="axis" d="M644.6 144.0L644.6 156.0"/>
  <text class="t2" x="645" y="172" text-anchor="middle">2028</text>
  <rect class="fa" x="30.0" y="147.0" width="434.4" height="6.0"/>
  <path class="edge dash" d="M464.4 30.0L464.4 168.0"/>
  <text class="t2" x="470" y="42">22 December 2026</text>
  <path class="grid" d="M44.9 150.0L44.9 104.0"/>
  <circle class="fa" cx="44.9" cy="150" r="5.5"/>
  <text class="t2" x="31" y="74" text-anchor="start">1 Aug 2024</text>
  <text class="th" x="31" y="90" text-anchor="start">In force</text>
  <path class="grid" d="M133.8 150.0L133.8 188.0"/>
  <circle class="fa" cx="133.8" cy="150" r="5.5"/>
  <text class="t2" x="134" y="202" text-anchor="middle">2 Feb 2025</text>
  <text class="th" x="134" y="219" text-anchor="middle">Bans apply</text>
  <text class="t2" x="134" y="235" text-anchor="middle">social scoring and others</text>
  <path class="grid" d="M220.8 150.0L220.8 104.0"/>
  <circle class="fa" cx="220.8" cy="150" r="5.5"/>
  <text class="t2" x="221" y="74" text-anchor="middle">2 Aug 2025</text>
  <text class="th" x="221" y="90" text-anchor="middle">General-purpose</text>
  <text class="t2" x="221" y="106" text-anchor="middle">model duties apply</text>
  <path class="grid" d="M396.2 150.0L396.2 188.0"/>
  <circle class="fa" cx="396.2" cy="150" r="5.5"/>
  <text class="t2" x="396" y="202" text-anchor="middle">2 Aug 2026</text>
  <text class="th" x="396" y="219" text-anchor="middle">Labelling duties;</text>
  <text class="t2" x="396" y="235" text-anchor="middle">fines for model makers</text>
  <path class="grid" d="M454.8 150.0L454.8 104.0"/>
  <circle class="fa" cx="454.8" cy="150" r="5.5"/>
  <text class="t2" x="457" y="74" text-anchor="end">2 Dec 2026</text>
  <text class="th" x="457" y="90" text-anchor="end">Ban on “nudifier”</text>
  <text class="t2" x="457" y="106" text-anchor="end">systems applies</text>
  <path class="grid" d="M630.2 150.0L630.2 188.0"/>
  <circle class="box" cx="630.2" cy="150" r="5.5"/>
  <text class="t2" x="630" y="202" text-anchor="middle">2 Dec 2027</text>
  <text class="th" x="630" y="219" text-anchor="middle">High-risk uses</text>
  <text class="t2" x="630" y="235" text-anchor="middle">hiring, credit and others</text>
  <path class="grid" d="M747.4 150.0L747.4 104.0"/>
  <circle class="box" cx="747.4" cy="150" r="5.5"/>
  <text class="t2" x="747" y="74" text-anchor="middle">2 Aug 2028</text>
  <text class="th" x="747" y="90" text-anchor="middle">High-risk</text>
  <text class="t2" x="747" y="106" text-anchor="middle">in regulated products</text>
</svg>
<figcaption>Application dates of the EU AI Act after the July 2026 amendment, drawn to scale. Filled dots already apply. Systems on sale before August 2026 had until 2 December 2026 to start marking synthetic content. The two high-risk dates were moved back from August 2026 and August 2027.</figcaption>
</figure>

Since 2 August 2026 the Commission's AI Office can demand documents from model providers, test their models, and fine them up to 3% of worldwide turnover or 15 million euros, whichever is higher. A voluntary Code of Practice, signed by most large developers, is the usual way to show compliance.

### United States

There is no general federal AI law. Policy has moved through executive orders, and in more than one direction:

- **2023-2025.** Order 14110 required reports on large training runs. It was revoked in January 2025, and the AI Safety Institute became the Center for AI Standards and Innovation (CAISI), with an emphasis on development and national security.
- **December 2025.** An order directed the Justice Department to challenge state AI laws. Congress had already declined to preempt them (the Senate voted 99-1 against a moratorium in July 2025), and had not passed preemption at last check.
- **June 2026.** Order 14409 set up a *voluntary* scheme in which developers of the most capable models give the government access before release, for up to 30 days. By May 2026 five developers had testing agreements with CAISI.

States have filled the gap:

| Law | Applies from | Main content |
|-----|--------------|--------------|
| California SB 53 | January 2026 | Large frontier developers publish a safety framework, report critical incidents within 15 days, protect whistleblowers |
| New York RAISE Act (as amended) | January 2027 | Similar, with incident reports within 72 hours and oversight by the financial regulator |
| Colorado SB 26-189 | January 2027 | Replaces the state's 2024 AI Act with narrower duties for automated decisions; xAI and the Justice Department sued over the original law |

Existing law still applies: consumer protection, civil rights, medical-device and financial rules do not exempt software.

### China

China regulates by application: recommendation algorithms (2022), deep synthesis (2023), and generative AI services (August 2023), which must register and pass a security assessment when offered to the public. Labelling of AI-generated content has been mandatory since September 2025. An amended Cybersecurity Law mentions AI for the first time (January 2026), and rules for human-like companion services took effect in July 2026. A comprehensive AI law is on the legislative agenda without a firm date.

### International

The summit series that began at Bletchley Park in 2023 continued in Seoul, Paris and New Delhi (February 2026), moving from safety toward adoption; Geneva hosts the next in June 2027. The United Nations opened its own track in July 2026, with a Global Dialogue on AI Governance and a 40-member scientific panel. The Council of Europe's **Framework Convention on AI** is the first binding treaty in the field; the EU has ratified it, though its entry into force could not be confirmed at the time of writing. National institutes, led by the UK's AI Security Institute, share evaluation methods.

### What the Approaches Share

Behind the differences, most regimes now ask the largest developers for the same few things: say how you judge risk, test before release, report serious incidents, and label synthetic media. What remains contested is who checks, what happens after a failed test, and whether rules should attach to the model, the use, or the company.

## Further Reading

- Barocas, Hardt and Narayanan (2023). [*Fairness and Machine Learning*](https://fairmlbook.org/). Free online.
- Bengio et al. (2026). [*International AI Safety Report 2026*](https://arxiv.org/abs/2602.21012).
- METR (November 2026). [Capability update](https://metr.org/blog/2026-11-20-q4-2026-capability-update/). Read the limitations section.
- AI Security Institute (December 2026). [How AI systems are becoming harder to monitor](https://www.aisi.gov.uk/blog/how-ai-systems-are-becoming-harder-to-monitor).
- Schaeffer, Miranda and Koyejo (2023). [Are Emergent Abilities of Large Language Models a Mirage?](https://arxiv.org/abs/2304.15004)
- Elhage et al. (2022). [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html).
- Greenblatt et al. (2024). [Alignment Faking in Large Language Models](https://arxiv.org/abs/2412.14093).
- GovAI (2026). [Anthropic's RSP v3.0: how it works, what's changed](https://www.governance.ai/analysis/anthropics-rsp-v3-0-how-it-works-whats-changed-and-some-reflections).

## See also

- [Post-Training and Reasoning](../../llm/post-training.html): reward hacking and how reasoning models are trained.
- [Evaluation](../../llm/evaluation.html): what benchmark scores can and cannot show.
- [Agents and Tool Use](../../llm/agents.html): permissions, prompt injection and long tasks.
- [Reinforcement Learning](reinforcement-learning.html): why optimizing a proxy goes wrong.
- [Privacy Engineering](../cybersecurity/privacy-engineering.html): differential privacy and data governance.
