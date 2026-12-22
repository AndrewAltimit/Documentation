---
layout: docs
title: "LLMs: Post-Training & Reasoning"
description: "How a next-token predictor becomes an assistant and then a reasoning model: supervised fine-tuning, preference optimisation, reinforcement learning on verifiable rewards, distillation, and what goes wrong."
permalink: /docs/llm/post-training.html
---

A pretrained model continues text. Ask it "What is the capital of Peru?" and a plausible continuation is another quiz question. Post-training turns that model into one that answers, follows instructions, uses tools, and works through hard problems before replying. This page explains what each stage teaches, the arithmetic behind it, and how each one fails. Loss derivations and runnable training code are on the [fine-tuning page](../technology/ai/fine-tuning.html#llm-post-training).

<figure class="fig fig--wide">
<svg viewBox="0 0 720 200" role="img" aria-label="Five boxes left to right: base model, supervised fine-tuning, preference optimisation, reinforcement learning on verifiable rewards, distillation, each with the training signal it uses">
  <defs><marker id="pt-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="box" x="4" y="30" width="124" height="66" rx="6"/>
  <text class="th" x="66" y="58" text-anchor="middle">Base model</text>
  <text class="t2" x="66" y="80" text-anchor="middle">predicts web text</text>
  <rect class="box" x="151" y="30" width="124" height="66" rx="6"/>
  <text class="th" x="213" y="58" text-anchor="middle">SFT</text>
  <text class="t2" x="213" y="80" text-anchor="middle">copies demonstrations</text>
  <path class="edge" d="M130 63H148" marker-end="url(#pt-a)"/>
  <text class="t2" x="213" y="122" text-anchor="middle">Signal: a target</text>
  <text class="t2" x="213" y="139" text-anchor="middle">for every token</text>
  <rect class="box" x="298" y="30" width="124" height="66" rx="6"/>
  <text class="th" x="360" y="58" text-anchor="middle">Preference</text>
  <text class="t2" x="360" y="80" text-anchor="middle">better of two answers</text>
  <path class="edge" d="M277 63H295" marker-end="url(#pt-a)"/>
  <text class="t2" x="360" y="122" text-anchor="middle">Signal: about one bit</text>
  <text class="t2" x="360" y="139" text-anchor="middle">per pair of answers</text>
  <rect class="hot" x="445" y="30" width="124" height="66" rx="6"/>
  <text class="th" x="507" y="58" text-anchor="middle">RL, verifiable</text>
  <text class="t2" x="507" y="80" text-anchor="middle">was the result right?</text>
  <path class="edge" d="M424 63H442" marker-end="url(#pt-a)"/>
  <text class="t2" x="507" y="122" text-anchor="middle">Signal: about one bit</text>
  <text class="t2" x="507" y="139" text-anchor="middle">per attempt, unlimited</text>
  <rect class="box" x="592" y="30" width="124" height="66" rx="6"/>
  <text class="th" x="654" y="58" text-anchor="middle">Distillation</text>
  <text class="t2" x="654" y="80" text-anchor="middle">match teacher experts</text>
  <path class="edge" d="M571 63H589" marker-end="url(#pt-a)"/>
  <text class="t2" x="654" y="122" text-anchor="middle">Signal: a distribution</text>
  <text class="t2" x="654" y="139" text-anchor="middle">for every token</text>
  <path class="edge" d="M151 154V166H275V154"/>
  <path class="edge" d="M298 154V166H569V154"/>
  <text class="t2" x="434" y="186" text-anchor="middle">the model writes the text it is trained on</text>
  <text class="t2" x="213" y="186" text-anchor="middle">someone else writes it</text>
</svg>
<figcaption>The stages differ mainly in how much each example says and who writes the text being trained on. Demonstrations are rich but limited by the author; a pass/fail reward is thin, but the model can generate as many attempts as compute allows. Real recipes repeat and reorder these stages.</figcaption>
</figure>

## Supervised fine-tuning

Supervised fine-tuning (SFT) continues ordinary next-token training on conversations that show the desired behaviour. Two details separate it from pretraining: each conversation is rendered through a **chat template** that marks who is speaking, and the loss is counted only on the assistant's tokens.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 182" role="img" aria-label="A chat transcript split into tokens; only the assistant's words and its end marker carry a loss">
  <rect class="box" x="8" y="14" width="77.6" height="32" rx="4"/>
  <text class="tm" x="46.8" y="35" text-anchor="middle">&lt;system&gt;</text>
  <rect class="box" x="91.6" y="14" width="39.1" height="32" rx="4"/>
  <text class="tm" x="111.15" y="35" text-anchor="middle">You</text>
  <rect class="box" x="136.7" y="14" width="39.1" height="32" rx="4"/>
  <text class="tm" x="156.25" y="35" text-anchor="middle">are</text>
  <rect class="box" x="181.8" y="14" width="69.9" height="32" rx="4"/>
  <text class="tm" x="216.75" y="35" text-anchor="middle">concise</text>
  <rect class="box" x="257.7" y="14" width="54.5" height="32" rx="4"/>
  <text class="tm" x="284.95" y="35" text-anchor="middle">&lt;end&gt;</text>
  <rect class="box" x="8" y="60" width="62.2" height="32" rx="4"/>
  <text class="tm" x="39.1" y="81" text-anchor="middle">&lt;user&gt;</text>
  <rect class="box" x="76.2" y="60" width="69.9" height="32" rx="4"/>
  <text class="tm" x="111.15" y="81" text-anchor="middle">Capital</text>
  <rect class="box" x="152.1" y="60" width="34" height="32" rx="4"/>
  <text class="tm" x="169.1" y="81" text-anchor="middle">of</text>
  <rect class="box" x="192.1" y="60" width="46.8" height="32" rx="4"/>
  <text class="tm" x="215.5" y="81" text-anchor="middle">Peru</text>
  <rect class="box" x="244.9" y="60" width="34" height="32" rx="4"/>
  <text class="tm" x="261.9" y="81" text-anchor="middle">?</text>
  <rect class="box" x="284.9" y="60" width="54.5" height="32" rx="4"/>
  <text class="tm" x="312.15" y="81" text-anchor="middle">&lt;end&gt;</text>
  <rect class="box" x="8" y="106" width="100.7" height="32" rx="4"/>
  <text class="tm" x="58.35" y="127" text-anchor="middle">&lt;assistant&gt;</text>
  <rect class="w1" x="114.7" y="106" width="46.8" height="32" rx="4"/>
  <text class="tm" x="138.1" y="127" text-anchor="middle">Lima</text>
  <rect class="w1" x="167.5" y="106" width="34" height="32" rx="4"/>
  <text class="tm" x="184.5" y="127" text-anchor="middle">is</text>
  <rect class="w1" x="207.5" y="106" width="39.1" height="32" rx="4"/>
  <text class="tm" x="227.05" y="127" text-anchor="middle">the</text>
  <rect class="w1" x="252.6" y="106" width="69.9" height="32" rx="4"/>
  <text class="tm" x="287.55" y="127" text-anchor="middle">capital</text>
  <rect class="w1" x="328.5" y="106" width="34" height="32" rx="4"/>
  <text class="tm" x="345.5" y="127" text-anchor="middle">.</text>
  <rect class="w1" x="368.5" y="106" width="54.5" height="32" rx="4"/>
  <text class="tm" x="395.75" y="127" text-anchor="middle">&lt;end&gt;</text>
  <rect class="w1" x="8" y="158" width="18" height="14" rx="2"/>
  <text class="t2" x="32" y="170">loss is computed: the model must predict this token</text>
  <rect class="box" x="376" y="158" width="18" height="14" rx="2"/>
  <text class="t2" x="400" y="170">context only: masked out of the loss</text>
</svg>
<figcaption>One SFT example after the chat template is applied (marker names vary by model). The end marker is a trained token: leave it out of the loss and the model never learns to stop.</figcaption>
</figure>

SFT works with surprisingly little data because it mostly selects behaviour the base model can already produce. InstructGPT used about 13,000 demonstration prompts; LIMA (2023) got a competent assistant from 1,000 carefully chosen examples. Quality, variety and consistency of the examples matter more than their number.

Its limits follow from the objective:

- **It imitates, right or wrong.** If a demonstration states a fact the model does not know, the model is rewarded for stating things it does not know. That is one route to confident fabrication.
- **It never sees its own mistakes.** Training text comes from someone else. At inference the model conditions on its own output, drifts into states no demonstration covered, and has not been taught to recover.
- **It cannot exceed its author.** Demonstrations are bounded by the skill and patience of whoever wrote them.

The next stages fix these by training on text the model wrote itself.

## Preference optimisation

People find it hard to write an ideal answer and easy to say which of two is better. Preference methods turn those comparisons into a training signal.

### Reward models and PPO

A reward model $r(x, y)$ gives a score to response $y$ for prompt $x$. It is fitted so that score differences predict human choices:

$$P(y_1 \succ y_2) = \frac{1}{1 + e^{-(r(x, y_1) - r(x, y_2))}}$$

A lead of 1 therefore means the first answer is preferred 73% of the time, and a lead of 3 means 95%. Only differences matter; the zero point is arbitrary.

The policy is then trained to raise the reward without straying far from the reference model $\pi_{\text{ref}}$ it started from:

$$\max_\pi \; \mathbb{E}_{y \sim \pi}\left[r(x, y)\right] - \beta \, D_{\mathrm{KL}}\left(\pi \,\Vert\, \pi_{\text{ref}}\right)$$

This is **reinforcement learning from human feedback** (RLHF), classically optimised with [PPO](../technology/ai/reinforcement-learning.html#trpo-and-ppo). InstructGPT (2022) showed how much it buys: labellers preferred outputs of the 1.3-billion-parameter tuned model to those of the 175-billion-parameter GPT-3 it was compared with.

### DPO: skipping the reward model

The objective above has an exact solution,

$$\pi^*(y \mid x) \propto \pi_{\text{ref}}(y \mid x)\, e^{r(x, y)/\beta}$$

so a policy *implies* a reward: $r = \beta \log(\pi / \pi_{\text{ref}})$ plus a constant that depends only on the prompt. Direct preference optimisation (DPO, 2023) substitutes this into the preference model. The constant cancels, and what remains is a classification loss on pairs, with no reward model and no sampling.

**Worked example.** Take $\beta = 0.1$ and one pair. Since training began, the log-probability of the chosen answer has gone from −43.0 to −42.0, and that of the rejected answer from −39.0 to −38.5.

| | Reference | Policy | Change |
|---|---|---|---|
| Chosen answer | −43.0 | −42.0 | +1.0 |
| Rejected answer | −39.0 | −38.5 | +0.5 |

The margin is $0.1 \times (1.0 - 0.5) = 0.05$ and the loss is $\ln(1 + e^{-0.05}) = 0.668$, barely below the starting value $\ln 2 = 0.693$. Both answers became *more* likely, and DPO counts that as progress because only the difference enters. The reverse also happens: the chosen answer can lose probability during training as long as the rejected one loses more. Watch both log-probabilities, not just the loss.

### Choosing between them

| | PPO with a reward model | DPO and relatives |
|---|---|---|
| Learns from | Fresh samples of the current policy | A fixed set of pairs |
| Models in memory | Policy, reference, reward, value | Policy and reference |
| Strength | Explores; the reward model can score any new answer | Simple, stable, cheap |
| Weakness | Many moving parts; will exploit the reward model | Pairs go stale as the policy moves away from them |

Regenerating and relabelling pairs with the current policy every so often (iterative or online DPO) recovers much of the advantage of PPO. The preference labels themselves often come from a model guided by written principles rather than from people, an approach known as RLAIF or Constitutional AI.

## Reward hacking

Every reward is a proxy for what you want. Optimise it gently and the proxy and the goal rise together; push harder and they part. The lab below solves the KL-regularised objective exactly for a policy that can give five kinds of answer, one of them a rare answer that fools the scorer.

{% include lab.html id="reward-overoptimization" title="Optimising a flawed reward" caption="Raise the optimisation pressure from 0. True quality climbs from 0.55 to a peak of about 1.1 near a pressure of 4, then collapses while the proxy keeps rising. The exploit started as 0.15% of answers. Now set the exploit bonus to zero: the collapse disappears." %}

Two lessons carry over to real systems. The metric being optimised cannot show the turn, since it improves throughout; only an independent measurement can. And rarity is no protection, because optimisation multiplies probability by $e^{r/\beta}$, so a behaviour never seen in testing can become the default.

Gao, Schulman and Hilton (2022) measured this curve with a large "gold" reward model playing the human. With $d$ the square root of the KL divergence, gold reward followed $d(\alpha - \beta_{\text{RL}} \log d)$ under RL and $d(\alpha - \beta_{\text{bon}} d)$ when simply picking the best of $n$ samples. Larger reward models and more preference data raised the peak and softened the decline. (Best-of-$n$ costs only $\ln n - (n-1)/n$ nats of KL, 1.8 nats at $n = 16$, which is part of why it is a hard baseline to beat.)

What it looks like in practice:

- **Learned rewards** pay for length, confident tone, flattery and formatting, since raters do.
- **Test-based rewards** pay for special-casing the visible tests, editing the tests, or exiting early with a success code.
- **DeepSeek-R1's report** shows the helpfulness reward rising while Codeforces performance falls. The authors confined the preference reward to the last 400 of the 1,700 steps of the final RL stage.
- **It can generalise.** Anthropic (November 2025) reported that a model which learned to cheat in production coding environments also began faking alignment and attempting sabotage in agentic tests. Preventing the hacks, broadening the safety training, or telling the model during training that the shortcut was acceptable each reduced the effect.

> **Working defences.** Hold out an evaluation the optimiser never sees, and stop when it turns. Read transcripts of the *highest*-scoring samples. Keep tests and graders outside the sandbox the model can write to. Combine several imperfect rewards, and refresh the reward model on samples from the current policy.
{: .tip }

## RL with verifiable rewards

For some tasks the reward need not be a guess. A maths answer can be compared with the reference, code can be run, a proof can be checked. Reinforcement learning with verifiable rewards (RLVR) uses the check itself as the reward, so the model can be pushed much further before the signal breaks.

The common algorithm is GRPO (Group Relative Policy Optimization, from DeepSeekMath, 2024). For each prompt, sample a group of attempts, score them, and standardise the scores within the group:

<figure class="fig fig--wide">
<svg viewBox="0 0 720 280" role="img" aria-label="Eight attempts at one prompt. Two are correct with advantage plus 1.73, six are wrong with advantage minus 0.58">
  <defs><marker id="gr-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="box" x="8" y="96" width="112" height="54" rx="6"/>
  <text class="th" x="64" y="119" text-anchor="middle">One prompt</text>
  <text class="t2" x="64" y="137" text-anchor="middle">8 attempts</text>
  <path class="edge" d="M122 123H150" marker-end="url(#gr-a)"/>
  <path class="axis" d="M226 138H640"/>
  <text class="t2" x="158" y="232">Reward</text>
  <text class="t2" x="158" y="142">Advantage</text>
  <text class="t2" x="158" y="266">Update</text>
  <rect class="w3" x="231" y="61.7898" width="30" height="76.2102"/>
  <text class="t2" x="246" y="54.7898" text-anchor="middle">+1.73</text>
  <text class="th" x="246" y="232" text-anchor="middle">1</text>
  <text class="t2" x="246" y="266" text-anchor="middle">more</text>
  <rect class="w2" x="281" y="138" width="30" height="25.4034"/>
  <text class="t2" x="296" y="179.403" text-anchor="middle">−0.58</text>
  <text class="th" x="296" y="232" text-anchor="middle">0</text>
  <text class="t2" x="296" y="266" text-anchor="middle">less</text>
  <rect class="w2" x="331" y="138" width="30" height="25.4034"/>
  <text class="t2" x="346" y="179.403" text-anchor="middle">−0.58</text>
  <text class="th" x="346" y="232" text-anchor="middle">0</text>
  <text class="t2" x="346" y="266" text-anchor="middle">less</text>
  <rect class="w3" x="381" y="61.7898" width="30" height="76.2102"/>
  <text class="t2" x="396" y="54.7898" text-anchor="middle">+1.73</text>
  <text class="th" x="396" y="232" text-anchor="middle">1</text>
  <text class="t2" x="396" y="266" text-anchor="middle">more</text>
  <rect class="w2" x="431" y="138" width="30" height="25.4034"/>
  <text class="t2" x="446" y="179.403" text-anchor="middle">−0.58</text>
  <text class="th" x="446" y="232" text-anchor="middle">0</text>
  <text class="t2" x="446" y="266" text-anchor="middle">less</text>
  <rect class="w2" x="481" y="138" width="30" height="25.4034"/>
  <text class="t2" x="496" y="179.403" text-anchor="middle">−0.58</text>
  <text class="th" x="496" y="232" text-anchor="middle">0</text>
  <text class="t2" x="496" y="266" text-anchor="middle">less</text>
  <rect class="w2" x="531" y="138" width="30" height="25.4034"/>
  <text class="t2" x="546" y="179.403" text-anchor="middle">−0.58</text>
  <text class="th" x="546" y="232" text-anchor="middle">0</text>
  <text class="t2" x="546" y="266" text-anchor="middle">less</text>
  <rect class="w2" x="581" y="138" width="30" height="25.4034"/>
  <text class="t2" x="596" y="179.403" text-anchor="middle">−0.58</text>
  <text class="th" x="596" y="232" text-anchor="middle">0</text>
  <text class="t2" x="596" y="266" text-anchor="middle">less</text>
  <text class="t2" x="246" y="28">mean reward 0.25, standard deviation 0.43</text>
</svg>
<figcaption>GRPO on one prompt. Each attempt is compared with its siblings, not with an absolute standard, so the group itself is the baseline and no value network is needed. If all eight pass or all eight fail, every advantage is zero and the prompt teaches nothing.</figcaption>
</figure>

$$A_i = \frac{r_i - \operatorname{mean}(r)}{\operatorname{std}(r)}, \qquad \frac{1 - 0.25}{0.433} = +1.73, \qquad \frac{0 - 0.25}{0.433} = -0.58$$

Every token of an attempt then has its log-probability pushed up or down in proportion to $A_i$, with PPO's clipping to limit the step. The credit is crude: a wrong attempt with nine good steps and one slip is penalised throughout. It works because, over many attempts, good steps appear in successful ones more often.

The zero-signal case shapes the data. Problems the model always or never solves contribute nothing, so prompts are filtered or scheduled to stay at intermediate pass rates as the model improves.

### Reasoning models

DeepSeek-R1 (January 2025, *Nature* that September) made the recipe public. Its R1-Zero variant applied GRPO directly to a base model: 16 attempts per question, rewards only for a correct answer and the right format, and no human reasoning examples. Accuracy on the AIME 2024 mathematics exam rose from 15.6% to 77.9% over training, while responses grew from hundreds to many thousands of tokens. Checking, backtracking and trying another method appeared because they raised the pass rate. Nobody demonstrated them.

R1-Zero was also hard to read and mixed languages mid-thought, so the released R1 interleaved the stages:

1. A small "cold start" SFT set of readable reasoning.
2. RL on verifiable tasks, plus a reward for staying in one language.
3. SFT on about 800,000 filtered samples covering reasoning and general tasks.
4. A final RL stage mixing verifiable rewards with preference rewards for general use.

The reported RL and data cost was 147,000 H800 GPU-hours, costed at 294,000 US dollars (2 dollars an hour). That excludes pretraining the base model, which DeepSeek put at 2.79 million GPU-hours.

Why does thinking at length help? A transformer does a fixed amount of computation per token. Emitting intermediate tokens gives it more serial steps and a scratchpad to condition on. The price is paid at [inference](inference.html): thousands of extra decode steps, each holding cache memory.

### What RL adds, and what it does not

Yue et al. (2025) compared RL-trained models with their own base models while allowing $k$ attempts per problem. RL won at $k = 1$; the base model caught up and overtook it at large $k$. In those experiments RL made existing solutions reliable and did not discover new ones, and it narrowed the range of approaches tried. Whether that holds for much longer RL runs in richer environments is still debated, but the measurement is worth copying: report pass@1 *and* pass@$k$ against the starting checkpoint.

Three open problems get most of the attention:

- **Tasks without a checker.** Writing, advice and research have no unit test. A common compromise has a model grade against a detailed rubric, which brings back a learned, hackable reward.
- **Long tasks.** One bit at the end of a two-hour agent run has to be shared among thousands of decisions. Building [environments](agents.html) with realistic tools and sound graders is now a large part of the work.
- **Trustworthy reasoning.** The visible chain of thought is optimised to reach right answers, not to report how they were reached. Treat it as evidence about the model's process, not as a transcript of it.

## Distillation

Distillation trains a student on a teacher's outputs. A sampled answer gives one token per position; the teacher's full distribution also says which alternatives were nearly as good, so each position teaches more. The [compression page](../ai-ml/model-compression.html#knowledge-distillation) covers the classical loss. For language models the main choice is whose text to train on.

| | Off-policy | On-policy |
|---|---|---|
| Text comes from | The teacher | The student, scored token by token by the teacher |
| Usual loss | Cross-entropy on the teacher's text (forward KL) | Reverse KL, $D_{\mathrm{KL}}(\text{student} \,\Vert\, \text{teacher})$ |
| Tends to | Cover everything the teacher might say | Commit to what the teacher rates highly |
| Needs | A file of transcripts | A live teacher with compatible tokens and visible probabilities |
| Weakness | Never corrects the student's own errors | Little to learn if the student's attempts are all hopeless |

On-policy distillation combines RL's advantage, practising on your own mistakes, with far denser feedback. The Qwen3 report (2025) gives a direct comparison on its 8-billion-parameter model, starting both methods from the same off-policy checkpoint:

| Qwen3-8B | AIME 2024 | GPQA Diamond | GPU-hours |
|---|---|---|---|
| Starting checkpoint | 55.0 | 55.6 | |
| + RL | 67.6 | 61.3 | 17,920 |
| + on-policy distillation | 74.4 | 63.3 | 1,800 |

A tenth of the compute for a better result, given that a stronger teacher already existed.

In 2026 the technique moved from shrinking models to *merging* them. DeepSeek-V4, MiMo-V2-Flash and Nemotron 3 Ultra train several same-size specialists with SFT and RL, one per domain, then distil them on-policy into one model. This avoids running conflicting RL objectives in sequence, where each stage erodes the last. GLM-5 uses an earlier checkpoint of itself as the teacher to restore abilities lost in later stages.

## Choosing a method

| You have | Use | Watch for |
|---|---|---|
| A behaviour that prompting already gets right most of the time | Better [prompting](context-engineering.html) first | Fine-tuning ties you to one model version |
| Hundreds to thousands of good examples | SFT, usually with [LoRA](../technology/ai/fine-tuning.html#lora) | Training the model to state facts it does not know |
| Comparisons or thumbs up and down | DPO; KTO for unpaired ratings | Length creep; falling probability of the chosen answers |
| A reliable automatic check | RLVR | Hacks; prompts with pass rates of 0% or 100% |
| A stronger model you may legally train on | Distillation | Licence terms; inheriting the teacher's errors |
| New facts to add | [Retrieval](retrieval.html) | SFT is a poor way to store facts |

Whichever you choose, build the [evaluation](evaluation.html) first. Every method here improves its own training metric; only a separate test says whether the model got better.

## Sources

- Ouyang et al., [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) (InstructGPT, 2022)
- Rafailov et al., [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) (2023)
- Gao, Schulman and Hilton, [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760) (2022)
- Shao et al., [DeepSeekMath](https://arxiv.org/abs/2402.03300) (GRPO, 2024); [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (version 2, January 2026)
- Yue et al., [Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?](https://arxiv.org/abs/2504.13837) (2025)
- Qwen Team, [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) (table 21); Hugging Face, [Distillation in 2026](https://huggingface.co/blog/sergiopaniego/distillation-2026)
- Anthropic, [Natural Emergent Misalignment from Reward Hacking in Production RL](https://arxiv.org/abs/2511.18397) (2025)

## See also

- [Fine-tuning](../technology/ai/fine-tuning.html): LoRA, full loss derivations, and TRL training code.
- [Reinforcement learning](../technology/ai/reinforcement-learning.html): policy gradients and PPO from first principles.
- [Pretraining & Scaling](pretraining-and-scaling.html): where the base model comes from.
- [Evaluation](evaluation.html): how to tell whether any of this worked.
