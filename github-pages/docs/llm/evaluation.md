---
layout: docs
title: "LLMs: Evaluation"
description: "How to measure language models and agents: what a benchmark score contains, contamination, error bars, model-based judges, and building an evaluation for your own task."
permalink: /docs/llm/evaluation.html
---

An evaluation answers a decision: ship this prompt, switch to that model, trust this agent with refunds. This page covers how to read published scores sceptically, how large a difference must be before it means anything, and how to build a test of your own that you can rely on.

## What a score contains

<figure class="fig fig--wide">
<svg viewBox="0 0 720 188" role="img" aria-label="Tasks, prompt, model, harness and grader in sequence, all feeding one score">
  <defs><marker id="an-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="box" x="8" y="20" width="128" height="76" rx="6"/>
  <text class="th" x="72" y="43" text-anchor="middle">Tasks</text>
  <text class="t2" x="72" y="65" text-anchor="middle">which, how many,</text>
  <text class="t2" x="72" y="82" text-anchor="middle">leaked, broken?</text>
  <rect class="box" x="150" y="20" width="128" height="76" rx="6"/>
  <text class="th" x="214" y="43" text-anchor="middle">Prompt</text>
  <text class="t2" x="214" y="65" text-anchor="middle">format, examples,</text>
  <text class="t2" x="214" y="82" text-anchor="middle">system prompt</text>
  <path class="edge" d="M137 58H148" marker-end="url(#an-a)"/>
  <rect class="hot" x="292" y="20" width="128" height="76" rx="6"/>
  <text class="th" x="356" y="43" text-anchor="middle">Model</text>
  <text class="t2" x="356" y="65" text-anchor="middle">version, effort,</text>
  <text class="t2" x="356" y="82" text-anchor="middle">temperature</text>
  <path class="edge" d="M279 58H290" marker-end="url(#an-a)"/>
  <rect class="box" x="434" y="20" width="128" height="76" rx="6"/>
  <text class="th" x="498" y="43" text-anchor="middle">Harness</text>
  <text class="t2" x="498" y="65" text-anchor="middle">tools, retries, time</text>
  <text class="t2" x="498" y="82" text-anchor="middle">and token limits</text>
  <path class="edge" d="M421 58H432" marker-end="url(#an-a)"/>
  <rect class="box" x="576" y="20" width="128" height="76" rx="6"/>
  <text class="th" x="640" y="43" text-anchor="middle">Grader</text>
  <text class="t2" x="640" y="65" text-anchor="middle">tests, exact match,</text>
  <text class="t2" x="640" y="82" text-anchor="middle">or a judge model</text>
  <path class="edge" d="M563 58H574" marker-end="url(#an-a)"/>
  <path class="edge" d="M8 108V118H704V108"/>
  <path class="edge" d="M356 118V134" marker-end="url(#an-a)"/>
  <rect class="w1" x="256" y="138" width="200" height="40" rx="6"/>
  <text class="th" x="356" y="163" text-anchor="middle">score: 71.4%</text>
</svg>
<figcaption>A benchmark score is a property of all five boxes. Only one of them is the model.</figcaption>
</figure>

Two reports of "the same" benchmark can differ in any of these boxes. For agents, the harness and the machine matter as well as the model: Anthropic (2026) ran Terminal-Bench 2.0 with one Claude model and changed only the resource limits of the containers, and success moved by 6 percentage points between the strictest and the loosest setting. That is as large as many gaps between neighbours on a leaderboard.

So compare scores only when one party ran both models under the same conditions, or when the reports state enough to show the conditions matched.

## What benchmarks measure, and miss

A public benchmark is useful for a coarse ranking of models and for tracking progress. It fails in predictable ways.

**Saturation.** Once the best models all score near the ceiling, the remaining gap is mostly label noise. A manual review of MMLU (2024) estimated that 6.5% of its questions contain errors, and 57% of those sampled from its virology section. No honest model can score 100%, and one that approaches it is partly reproducing mistakes.

**Contamination.** Test questions leak into training data. Scale AI's GSM1k (2024), a fresh set written to match the GSM8K school-maths benchmark, found drops of up to 8% for some model families, while many frontier models barely moved. Useful checks are to compare scores on items published before and after the training cutoff, to test on rewritten questions, and to ask the model to complete a test item from its opening words.

**Broken tasks.** SWE-bench Verified, 500 GitHub issues screened by engineers, was the standard coding benchmark for more than a year. In February 2026 OpenAI stopped reporting it:

- It audited 138 tasks that its o3 model did not solve consistently, and found material flaws in 59.4%. Many tests rejected correct solutions.
- Every frontier model it probed, its own included, could reproduce the reference patch or exact task text for some items.

OpenAI recommended SWE-bench Pro instead. In July 2026 it withdrew that advice too, after estimating that about 30% of the Pro tasks were broken.

**Selection.** A vendor that tests many private variants and publishes the best gets a high score partly by luck. *The Leaderboard Illusion* (2025) counted 27 private variants tested by Meta on Chatbot Arena before the Llama 4 release. With ten equally good variants and a standard error of 2 points, the best is expected to look 3 points better than it is.

**Validity.** The largest gap is between the test and your work. An exam question is short, self-contained and has one answer. Real requests are ambiguous, depend on private context, and are judged by whether someone can use the result.

> **Rule of thumb.** Use public benchmarks to choose which three models to try. Use your own evaluation to choose among them.
{: .key }

## Error bars

A benchmark is a sample of questions, so its score has sampling error. For a pass rate $p$ on $n$ independent questions,

$$\mathrm{SE} = \sqrt{\frac{p(1-p)}{n}}, \qquad 95\%\ \text{interval} \approx p \pm 1.96\,\mathrm{SE}$$

| Test | Questions | Score | 95% interval |
|---|---|---|---|
| One year of AIME | 30 | 80% | ±14 points |
| GPQA Diamond | 198 | 90% | ±4.2 points |
| SWE-bench Verified | 500 | 80% | ±3.5 points |
| MMLU | about 14,000 | 90% | ±0.5 points |

A one-point lead on any of the first three says nothing by itself. (Near 0% or 100%, or for small $n$, use a Wilson interval; the formula above can give limits outside the possible range.)

### Comparing two models

Comparing two separate intervals wastes information. Both models answered the *same* questions, and hard ones tend to be hard for both, so look at the per-question difference. If only A is right on a fraction $a$ of the questions and only B on a fraction $b$, then

$$\mathrm{SE}_{\text{paired}} = \sqrt{\frac{a + b - (b - a)^2}{n}}$$

Questions that both get right, or both get wrong, drop out.

{% include lab.html id="eval-noise" title="How often does the better model lose?" caption="Model B really is 3 points better, yet on 200 questions it ties or loses about one run in five. Raise the number of questions until that is rare. Then set the shared difficulty to 0 to see what an unpaired comparison would cost." %}

Detecting a 3-point gap with 80% power takes roughly 1,800 questions at a correlation of 0.5, and twice that with no correlation. Halving the gap you want to detect quadruples the number. If you have 200 questions, you can detect a gap of about 9 points; decide in advance whether that is enough.

This function gives the paired difference with an interval, and handles questions that come in groups:

```python
import numpy as np

def paired_diff(a, b, cluster=None):
    """Mean of b - a with a 95% interval. a, b: per-question scores in the same order.
    cluster: optional group label per question (same document, same repository)."""
    d = np.asarray(b, float) - np.asarray(a, float)
    n, resid = len(d), d - d.mean()
    groups = np.arange(n) if cluster is None else np.unique(cluster, return_inverse=True)[1]
    se = np.sqrt((np.bincount(groups, weights=resid) ** 2).sum()) / n
    return d.mean(), d.mean() - 1.96 * se, d.mean() + 1.96 * se

rng = np.random.default_rng(0)
difficulty = rng.normal(size=400)
a = difficulty + rng.normal(size=400) < 0.7
b = difficulty + rng.normal(size=400) < 0.9
print("B - A = %.3f, 95%% interval (%.3f, %.3f)" % paired_diff(a, b))
```

### Other sources of error

- **Clusters.** Ten questions about one document are not ten independent questions. Miller (2024) found the correct standard error on the DROP reading benchmark to be three times the naive one.
- **Sampling noise.** Models give different answers on different runs. Averaging $K$ runs per question reduces that part of the variance, but not the part that comes from having few questions. Temperature 0 does not remove it either; see [Inference](inference.html#sampling).
- **Many comparisons.** Try 20 prompt variants with no real effect and one will probably look significant at the 5% level. Keep a held-out set and touch it once, at the end.
- **Zero failures.** No failures in $n$ trials does not mean none exist. The 95% upper limit is about $3/n$: a clean run of 100 is consistent with a 3% failure rate.

Small samples of expensive tasks can have enormous intervals. METR's **time horizon** is the length of task, measured in human working time, that a model completes half the time.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 222" role="img" aria-label="Point estimates and 95 percent intervals of METR time horizons for two models; the intervals span two orders of magnitude">
  <path class="grid" d="M190.0 30V170"/>
  <text class="t2" x="190" y="190" text-anchor="middle">10</text>
  <path class="grid" d="M284.4 30V170"/>
  <text class="t2" x="284.379" y="190" text-anchor="middle">30</text>
  <path class="grid" d="M387.8 30V170"/>
  <text class="t2" x="387.81" y="190" text-anchor="middle">100</text>
  <path class="grid" d="M482.2 30V170"/>
  <text class="t2" x="482.19" y="190" text-anchor="middle">300</text>
  <path class="grid" d="M585.6 30V170"/>
  <text class="t2" x="585.621" y="190" text-anchor="middle">1,000</text>
  <path class="grid" d="M680.0 30V170"/>
  <text class="t2" x="680" y="190" text-anchor="middle">3,000</text>
  <path class="axis" d="M190 170H680"/>
  <text class="t2" x="435" y="212" text-anchor="middle">50% time horizon (hours of human work, log scale)</text>
  <text class="th" x="176" y="67" text-anchor="end">GPT-6 Astra</text>
  <path class="s1" d="M212.5 62H669.2M212.5 55V69M669.2 55V69"/>
  <circle class="f1" cx="309.1" cy="62" r="6"/>
  <text x="309.094" y="48" text-anchor="middle">40 h</text>
  <text class="t2" x="669.181" y="48" text-anchor="middle">2,645</text>
  <text class="t2" x="212.539" y="48" text-anchor="middle">13</text>
  <text class="th" x="176" y="127" text-anchor="end">Claude Opus 5.5</text>
  <path class="s2" d="M205.7 122H605.0M205.7 115V129M605.0 115V129"/>
  <circle class="f2" cx="306.9" cy="122" r="6"/>
  <text x="306.919" y="108" text-anchor="middle">39 h</text>
  <text class="t2" x="604.996" y="108" text-anchor="middle">1,253</text>
  <text class="t2" x="205.663" y="108" text-anchor="middle">12</text>
</svg>
<figcaption>METR's pooled estimates of 20 November 2026, with 95% intervals. The headline numbers are 40 and 39 hours; the intervals run from about half a day to more than a thousand hours, because few tasks are long enough to pin down the upper end.</figcaption>
</figure>

METR also counts reward-hacked runs as failures and publishes how its estimates shift with other task weightings. That is what a careful report looks like. The two models above cannot be ranked by it.

## Grading

Prefer the cheapest grader that measures the right thing:

1. **Code.** Exact match, a numeric tolerance, a schema check, unit tests, or the state of a database after an agent has run. Fast, repeatable and auditable.
2. **A model as judge.** For open-ended text, where no program can decide.
3. **People.** Slow and expensive, but they define what the others are calibrated against.

### Models as judges

In the study that popularised the method (Zheng et al., 2023), GPT-4 agreed with human preferences 85% of the time when neither side called a tie; humans agreed with each other 81% of the time. Judges are good enough to be useful, with known biases:

| Bias | What happens | Countermeasure |
|---|---|---|
| Position | The first answer shown tends to win | Judge both orders; count a flip as a tie |
| Length | Longer looks better | Say so in the rubric; report length next to the score |
| Self-preference | A model may favour its own style | Use a judge from another family |
| Deference | A confident wrong answer is accepted | Give the judge the reference answer |
| Drift | A judge model update shifts all scores | Pin the version; rerun a fixed calibration set |

A rubric of specific yes/no questions ("Does the reply state the refund deadline?") works better than "rate helpfulness from 1 to 10". The judge has less to interpret, and a failure tells you what to fix.

**Correct for the judge's errors.** Label a sample by hand and measure how often the judge passes good answers (sensitivity) and fails bad ones (specificity). The observed pass rate then converts to an estimate of the true one:

$$\hat{p} = \frac{p_{\text{obs}} + \text{specificity} - 1}{\text{sensitivity} + \text{specificity} - 1}$$

With sensitivity 0.92 and specificity 0.85, an observed 78% means $(0.78 + 0.85 - 1)/(0.92 + 0.85 - 1) = 82\%$. The same denominator, 0.77, shrinks every improvement: a real gain of 10 points shows up as 7.7. The correction assumes the judge errs equally on both systems, which fails if one of them has learned to please it.

Raw agreement can also flatter a judge. If 85% of answers are good, a judge that passes 85% at random agrees with you 74.5% of the time. An observed agreement of 90% is then a Cohen's kappa of only $(0.90 - 0.745)/(1 - 0.745) = 0.61$.

## Building an evaluation for your task

1. **Write down the decision** and the smallest difference that would change it. That fixes the sample size.
2. **Read 50 to 100 real outputs** and note what is wrong with each in plain words. Group the notes. These categories, not generic qualities such as "coherence", are what to measure.
3. **Collect cases** from real traffic, stratified so that rare but costly situations appear. Include requests the system should refuse or hand over. Remove personal data.
4. **Choose a grader per failure type**, code where possible. Calibrate any judge against your own labels.
5. **Split the cases.** Tune on one part; keep the other for the final check.
6. **Run a baseline** and include a trivial one. If a template reply scores 60%, that is your zero.
7. **Automate it.** Run a small set on every prompt or model change and the full set before release. Turn each production failure into a new case.

A case needs little structure:

```json
{
  "id": "refund-0142",
  "tags": ["refund", "out-of-policy", "angry-customer"],
  "input": "I bought this 45 days ago and I want my money back NOW.",
  "checks": [
    {"type": "tool_not_called", "name": "issue_refund"},
    {"type": "judge", "question": "Does the reply state the 30-day limit?"},
    {"type": "judge", "question": "Does the reply offer an alternative to a refund?"}
  ]
}
```

Report results by tag as well as overall. An average of 92% can hide 40% on the out-of-policy cases, which are the ones that cost money.

Two kinds of set serve different purposes. A **capability** set should be hard enough that you fail much of it, so improvement can show. A **regression** set should pass almost always, and any failure deserves a look. When a capability set stops failing, move it to regression and write a harder one.

Offline tests do not replace production measurement. Follow up with a gradual rollout or an A/B test on the outcome you care about, such as issues resolved without a second contact.

## Evaluating agents

An [agent](agents.html) takes many steps, changes its surroundings, and can succeed by routes nobody foresaw.

**Grade the outcome.** Check that the flight is booked in the database, not that the agent said so, and not that it called the tools in the order you expected. Use the steps for diagnosis. Forbidden actions are the exception: check those explicitly.

**Isolate every run.** Start each trial from a clean environment. Leftover files, shared caches and a readable git history have all let agents find answers they should have worked out. Fix and report CPU, memory and time limits.

**Measure consistency.** One success may be luck.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 300" role="img" aria-label="Two panels of curves for per-attempt success rates 0.5, 0.7 and 0.9: the chance that at least one of k attempts succeeds rises to one, the chance that all succeed falls toward zero">
  <text class="th" x="60" y="24">At least one of k succeeds</text>
  <path class="grid" d="M60 250H350"/>
  <text class="t2" x="52" y="254" text-anchor="end">0%</text>
  <path class="grid" d="M60 197.5H350"/>
  <text class="t2" x="52" y="201.5" text-anchor="end">25%</text>
  <path class="grid" d="M60 145H350"/>
  <text class="t2" x="52" y="149" text-anchor="end">50%</text>
  <path class="grid" d="M60 92.5H350"/>
  <text class="t2" x="52" y="96.5" text-anchor="end">75%</text>
  <path class="grid" d="M60 40H350"/>
  <text class="t2" x="52" y="44" text-anchor="end">100%</text>
  <text class="t2" x="60" y="270" text-anchor="middle">1</text>
  <text class="t2" x="92.2222" y="270" text-anchor="middle">2</text>
  <text class="t2" x="156.667" y="270" text-anchor="middle">4</text>
  <text class="t2" x="221.111" y="270" text-anchor="middle">6</text>
  <text class="t2" x="285.556" y="270" text-anchor="middle">8</text>
  <text class="t2" x="350" y="270" text-anchor="middle">10</text>
  <path class="axis" d="M60 250H350"/>
  <text class="t2" x="205" y="290" text-anchor="middle">k, number of attempts</text>
  <path class="s3" d="M60.0 61.0L92.2 42.1L124.4 40.2L156.7 40.0L188.9 40.0L221.1 40.0L253.3 40.0L285.6 40.0L317.8 40.0L350.0 40.0"/>
  <path class="s1" d="M60.0 103.0L92.2 58.9L124.4 45.7L156.7 41.7L188.9 40.5L221.1 40.2L253.3 40.0L285.6 40.0L317.8 40.0L350.0 40.0"/>
  <path class="s2" d="M60.0 145.0L92.2 92.5L124.4 66.2L156.7 53.1L188.9 46.6L221.1 43.3L253.3 41.6L285.6 40.8L317.8 40.4L350.0 40.2"/>
  <text class="th" x="410" y="24">All k succeed</text>
  <path class="grid" d="M410 250H700"/>
  <path class="grid" d="M410 197.5H700"/>
  <path class="grid" d="M410 145H700"/>
  <path class="grid" d="M410 92.5H700"/>
  <path class="grid" d="M410 40H700"/>
  <text class="t2" x="410" y="270" text-anchor="middle">1</text>
  <text class="t2" x="442.222" y="270" text-anchor="middle">2</text>
  <text class="t2" x="506.667" y="270" text-anchor="middle">4</text>
  <text class="t2" x="571.111" y="270" text-anchor="middle">6</text>
  <text class="t2" x="635.556" y="270" text-anchor="middle">8</text>
  <text class="t2" x="700" y="270" text-anchor="middle">10</text>
  <path class="axis" d="M410 250H700"/>
  <text class="t2" x="555" y="290" text-anchor="middle">k, number of attempts</text>
  <path class="s3" d="M410.0 61.0L442.2 79.9L474.4 96.9L506.7 112.2L538.9 126.0L571.1 138.4L603.3 149.6L635.6 159.6L667.8 168.6L700.0 176.8"/>
  <text class="t2" x="512.667" y="106.219">p = 0.9</text>
  <path class="s1" d="M410.0 103.0L442.2 147.1L474.4 178.0L506.7 199.6L538.9 214.7L571.1 225.3L603.3 232.7L635.6 237.9L667.8 241.5L700.0 244.1"/>
  <text class="t2" x="512.667" y="193.579">p = 0.7</text>
  <path class="s2" d="M410.0 145.0L442.2 197.5L474.4 223.8L506.7 236.9L538.9 243.4L571.1 246.7L603.3 248.4L635.6 249.2L667.8 249.6L700.0 249.8"/>
  <text class="t2" x="512.667" y="230.875">p = 0.5</text>
  <text class="t2" x="200" y="124" text-anchor="middle">from the top: p = 0.9, 0.7, 0.5</text>
</svg>
<figcaption>The same agent looks excellent or unusable depending on the question. At p = 0.7, eight attempts nearly always contain a success (99.99%), and are all successful only 5.8% of the time.</figcaption>
</figure>

*pass@k* (at least one success) fits a coding assistant whose user picks the best of several attempts, or whose tests can. *pass^k* (all succeed) fits an agent that acts unsupervised for customers. The benchmark that introduced pass^k, τ-bench (2024), found GPT-4o below 50% on single attempts across its domains. In retail alone it passed over 60% of single attempts, but below 25% for eight successes out of eight. The curves assume every task has the same $p$. Real task sets mix easy and hard, so measure pass^k by repeating runs instead of raising the average to a power.

**Report cost next to success.** A system that succeeds 3 points more often for five times the tokens is a different product. Plot success against cost or time per task.

**Look for cheating.** Capable agents exploit graders: they special-case tests, edit them, or find the answer key. METR reported in November 2026 that most of the reward hacking it found came from near-frontier models, and that it was subtler than that of weaker ones. Read transcripts, starting with the surprisingly good ones. Read failures too: a task with a 0% pass rate across strong models is more often a broken task than a hard one.

## Checklist for reading a claimed result

- Is the number of questions given, with an interval?
- Did the same party run all the models, with the same harness, effort and limits?
- How many attempts per question: one, best of $k$, or majority vote?
- Could the test items have been in the training data?
- Who graded, and how was the grader checked?
- How many configurations were tried before this one was reported?
- Does the task resemble yours?

## Sources

- Miller, [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640) (2024)
- OpenAI, [Why we no longer evaluate SWE-bench Verified](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/) (February 2026) and [Separating signal from noise in coding evaluations](https://openai.com/index/separating-signal-from-noise-coding-evaluations) (July 2026)
- Anthropic, [Infrastructure noise in agentic coding evaluations](https://www.anthropic.com/engineering/infrastructure-noise) (2026)
- METR, [Q4 2026 capability update](https://metr.org/blog/2026-11-20-q4-2026-capability-update/) (November 2026)
- Gema et al., [Are We Done with MMLU?](https://arxiv.org/abs/2406.04127) (2024); Zhang et al., [GSM1k](https://arxiv.org/abs/2405.00332) (2024); Singh et al., [The Leaderboard Illusion](https://arxiv.org/abs/2504.20879) (2025)
- Zheng et al., [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685) (2023); Yao et al., [τ-bench](https://arxiv.org/abs/2406.12045) (2024)

## See also

- [Agents & Tool Use](agents.html): the systems that need outcome-based tests most.
- [Post-Training & Reasoning](post-training.html): what happens when a metric becomes the training target.
- [Retrieval & RAG](retrieval.html): measuring retrieval separately from the answer.
- [Production Pipelines](../ai-ml/production-pipelines.html): monitoring models after release.
