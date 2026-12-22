---
layout: docs
title: "AI/ML: MLOps & Production"
description: "Keeping machine-learning models correct after launch: reproducible training, a registry, quality gates, rollouts, A/B tests, drift monitoring and rollback."
permalink: /docs/ai-ml/mlops-production.html
---

A conventional service breaks loudly: an exception, an error rate, a page at 3 a.m. A model breaks quietly. It keeps returning well-formed predictions while the world moves away from its training data, and nothing in the request log says so. **MLOps** is the set of practices that makes such a system safe to change and possible to trust: every model can be rebuilt, no model ships without passing a check, and decay is noticed before a customer reports it.

This page follows a model through that loop, with most space given to the three places where intuition misleads: joining training data, reading an A/B test, and interpreting a drift alert. Tool facts are as of December 2026.

## The ML Lifecycle

```mermaid
flowchart LR
    Data["Data pipeline<br/>ingest, validate, version"] --> Train["Training pipeline<br/>+ experiment tracking"]
    Train --> Reg[("Model registry<br/>versions + aliases")]
    Reg --> CICD["Gates and<br/>packaging"]
    CICD --> Serve["Serving<br/>canary, A/B"]
    Serve --> Mon["Monitoring<br/>ops, drift, quality"]
    Mon -->|"retrain"| Data
    Mon -->|"roll back"| Reg
```

The two arrows out of monitoring are different decisions. **Retrain** when the world has changed and the model is stale. **Roll back** when a release was bad. Retraining in response to a bad release bakes the fault in, and rolling back in response to a changed world restores a model that is staler still.

What makes this harder than ordinary DevOps:

| Concern | Conventional software | Machine learning |
|---------|----------------------|------------------|
| What defines a version | Code and config | Code, config, **data**, hyperparameters, seeds |
| Correct means | A test passes | A metric on held-out data is good enough, with an error bar |
| Typical failure | Crash, error rate | Silent degradation |
| Rebuild | Check out and compile | Also needs the exact data and environment; GPU results can still differ in the last digits |
| Release | Deploy when tests pass | Deploy, then measure on live traffic |

Google's often-quoted maturity levels describe how much of the loop runs by itself. At level 0 a notebook produces a file that someone hands over. At level 1 the training pipeline is automated, so new data yields a new candidate without human steps. At level 2 the pipeline's own code is tested and deployed by CI. Level 1 is worth reaching for any model that matters. Level 2 pays when many people or many models share pipelines.

## Data and Training Pipelines

If you cannot say which rows trained a model, you cannot debug it, audit it or rebuild it. The aim is that one commit pins code, data and configuration together.

### Data versioning

[DVC](https://dvc.org/) keeps large files in object storage and commits small pointer files, holding content hashes, to Git. It also describes the pipeline, so that stages rerun only when an input changed:

```yaml
stages:
  prepare:
    cmd: python src/prepare.py data/raw.parquet data/clean.parquet
    deps: [src/prepare.py, data/raw.parquet]
    outs: [data/clean.parquet]
  train:
    cmd: python src/train.py data/clean.parquet model.pkl
    deps: [src/train.py, data/clean.parquet]
    params: [train.lr, train.epochs]   # read from params.yaml
    outs: [model.pkl]
    metrics: [metrics.json]
```

With this in place, `git checkout <sha>` followed by `dvc pull` restores a historical model and everything it was made from, and `dvc repro` rebuilds whatever is out of date.

DVC suits datasets that belong to one repository. For a data lake shared by many teams, [lakeFS](https://lakefs.io/) (which took over DVC in November 2025) gives object storage Git-like branches, and Delta Lake and Apache Iceberg tables can be read as of a past snapshot. Larger pipelines run under an orchestrator that adds schedules, retries and lineage: Airflow, Dagster, Prefect, Kubeflow Pipelines, Flyte or Metaflow.

### Training on the past, honestly

The most expensive data bug in production ML is invisible offline. A training row describes an event at some moment, and each feature must hold the value that was known *at that moment*. Joining the feature table on its latest values is the easy query, and it is wrong.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 300" role="img" aria-label="Timeline of a feature that changes four times, two events, and the feature values that a correct and a leaking join would attach">
  <defs><marker id="asof-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <path class="axis" d="M60 236H690"/>
  <path class="axis" d="M60 236v5"/>
  <text class="t2" x="60" y="258" text-anchor="middle">day 0</text>
  <path class="axis" d="M160 236v5"/>
  <text class="t2" x="160" y="258" text-anchor="middle">day 5</text>
  <path class="axis" d="M260 236v5"/>
  <text class="t2" x="260" y="258" text-anchor="middle">day 10</text>
  <path class="axis" d="M360 236v5"/>
  <text class="t2" x="360" y="258" text-anchor="middle">day 15</text>
  <path class="axis" d="M460 236v5"/>
  <text class="t2" x="460" y="258" text-anchor="middle">day 20</text>
  <path class="axis" d="M560 236v5"/>
  <text class="t2" x="560" y="258" text-anchor="middle">day 25</text>
  <path class="axis" d="M660 236v5"/>
  <text class="t2" x="660" y="258" text-anchor="middle">day 30</text>
  <text class="tm" x="8" y="24">avg_purchase_7d</text>
  <path class="s1" d="M60 215H180V193"/>
  <text x="66" y="209">10</text>
  <path class="s1" d="M180 193H340V204"/>
  <text x="186" y="187">30</text>
  <path class="s1" d="M340 204H520V127"/>
  <text x="346" y="198">20</text>
  <path class="s1" d="M520 127H680"/>
  <text x="526" y="121">90</text>
  <path class="edge dash" d="M260 60V236"/>
  <text x="260" y="52" text-anchor="middle">event A, label known later</text>
  <circle class="f1" cx="260" cy="193" r="6"/>
  <path class="edge dash" d="M440 60V236"/>
  <text x="440" y="52" text-anchor="middle">event B, label known later</text>
  <circle class="f1" cx="440" cy="204" r="6"/>
  <path class="s2" d="M660 127C600 80 500 84 448 100" marker-end="url(#asof-a)"/>
  <circle class="f2" cx="660" cy="127" r="6"/>
  <text class="t2" x="584" y="84">the leaking join</text>
  <text class="t2" x="60" y="286">As-of join: A gets 30, B gets 20 (blue dots). Latest-value join: A and B both get 90, a number from their future.</text>
</svg>
<figcaption>The feature store’s history of one customer’s average purchase. A training row may use only the value that was in force when its event happened. If the customer’s spending jumped <em>because</em> of the outcome being predicted, the wrong join hands the model the answer.</figcaption>
</figure>

In pandas, `merge_asof` does the correct join, and most warehouses have an `ASOF JOIN` or an equivalent window query:

```python
import pandas as pd

rows = pd.merge_asof(
    events.sort_values("event_time"),
    features.sort_values("computed_at"),
    left_on="event_time", right_on="computed_at",
    by="customer_id",
    allow_exact_matches=False,         # strictly before the event
    tolerance=pd.Timedelta("7D"),      # older than a week counts as missing
)
```

Use the time a value became *available*, not the time it describes. A daily aggregate computed at 02:00 was not known at midnight.

The mirror image of this problem is **training/serving skew**: a feature computed one way in training SQL and another way in the online service. A **feature store** (Feast, Hopsworks, Databricks, SageMaker, Vertex AI) addresses both. Each feature is defined once, then served from an offline store with as-of joins for training and from a low-latency key-value store online. A smaller team can get most of the benefit by logging the features the service actually used with each prediction, and training on that log.

### Data validation

Check schema and ranges before data reaches training, and stop the run when they fail. [Pandera](https://pandera.readthedocs.io/), Great Expectations and TensorFlow Data Validation all do this.

```python
import pandera.pandas as pa

schema = pa.DataFrameSchema({
    "age":     pa.Column(int,   pa.Check.in_range(0, 120)),
    "income":  pa.Column(float, pa.Check.ge(0), nullable=False),
    "country": pa.Column(str,   pa.Check.isin(["US", "UK", "DE", "JP"])),
    "label":   pa.Column(int,   pa.Check.isin([0, 1])),
})

validated = schema.validate(df, lazy=True)   # lazy: report every violation, not just the first
```

Save summary statistics of the training set at the same time. They become the reference that [drift monitoring](#monitoring-and-drift) compares against.

## Experiment Tracking

A tracker records, for every run, what went in and what came out: parameters, code commit, data version, environment, metrics and artifacts. Without one, the best model of last quarter is a file called `model_final_v2_REAL.pkl`.

```python
import mlflow
from mlflow.models import infer_signature

mlflow.set_experiment("churn-classifier")

with mlflow.start_run(run_name="xgb-depth8"):
    mlflow.log_params({"max_depth": 8, "lr": 0.1, "n_estimators": 400})
    mlflow.set_tags({"git_sha": git_sha, "data_version": data_hash})

    model, history = train(X_train, y_train, X_val, y_val)
    for epoch, val_loss in enumerate(history):
        mlflow.log_metric("val_loss", val_loss, step=epoch)
    mlflow.log_metric("test_auc", evaluate(model, X_test, y_test))

    mlflow.sklearn.log_model(
        model,
        name="model",
        signature=infer_signature(X_val, model.predict_proba(X_val)),
        input_example=X_val[:5],
        registered_model_name="churn-classifier",   # also creates a registry version
    )
```

The two tags matter more than any metric. They turn "I think this was the good model" into "commit `a1b2c3` on data `f9e8d7`". [MLflow](https://mlflow.org/) (open source) and [Weights &amp; Biases](https://wandb.ai/) (hosted) are the most widely used trackers; Aim, ClearML, Comet and the cloud platforms' own are alternatives.

## Model Registry

The tracker answers "what did we try?" The registry answers "what is approved to run, and where?" It stores numbered versions of a named model, each linked to the run that made it.

### Aliases instead of stages

Serving code should never name a version number. It loads an **alias**, a movable pointer such as `champion`, so promoting and rolling back are both a matter of moving the pointer:

```python
import mlflow
from mlflow import MlflowClient

client = MlflowClient()
name = "churn-classifier"

client.set_registered_model_alias(name, "challenger", version=candidate)   # passed offline gates
client.set_registered_model_alias(name, "champion", version=candidate)     # passed the canary

model = mlflow.pyfunc.load_model(f"models:/{name}@champion")               # what serving runs
```

MLflow's older fixed stages (Staging, Production, Archived) have been deprecated since version 2.9. Teams that separate environments usually register one model per environment and promote with `client.copy_model_version(...)`, so that access rights follow the environment boundary.

An alias is resolved when the model is loaded. Moving it does nothing to a server that is already running, so a promotion must also restart or reload the servers, and every prediction should be logged with the version *number* that produced it.

## CI/CD and Continuous Training

The pipeline for a model tests the code, then the data, then the model itself:

```mermaid
flowchart TD
    Commit["Commit, schedule<br/>or drift trigger"] --> CI["Unit tests"]
    CI --> DV["Validate data"]
    DV --> Tr["Train and evaluate"]
    Tr --> Gate{"Better than champion?<br/>No slice worse?"}
    Gate -->|"no"| Fail["Keep champion"]
    Gate -->|"yes"| Reg["Register as<br/>challenger, build image"]
    Reg --> Can["Canary"]
    Can --> Prom{"Healthy?"}
    Prom -->|"yes"| Champ["Move champion alias"]
    Prom -->|"no"| Roll["Roll back"]
```

Running this on a schedule or on new data is called **continuous training**. It automates producing a candidate. It should not skip the gates.

### A quality gate with an error bar

The obvious gate is "candidate AUC must beat champion AUC by 0.005". On a small test set that is a coin flip. For two models of similar quality (AUC near 0.79) scored on the same 2,000 rows, the 95% interval on the difference is about ±0.018. With 20,000 rows it is about ±0.006. Compute the interval instead of guessing a margin:

```python
import numpy as np
from sklearn.metrics import roc_auc_score

def lift_interval(y, champion, candidate, metric=roc_auc_score, rounds=2000, seed=0):
    """95% interval for metric(candidate) - metric(champion) on the same rows."""
    rng = np.random.default_rng(seed)
    lifts = []
    for _ in range(rounds):
        i = rng.integers(0, len(y), len(y))      # resample rows, keep pairs together
        lifts.append(metric(y[i], candidate[i]) - metric(y[i], champion[i]))
    return np.quantile(lifts, [0.025, 0.975])

def gate(y, champion, candidate, slices, max_slice_drop=0.01):
    low, high = lift_interval(y, champion, candidate)
    if low <= 0:
        return f"FAIL: lift interval [{low:+.4f}, {high:+.4f}] includes zero"
    for name, rows in slices.items():            # rows: boolean mask
        drop = roc_auc_score(y[rows], champion[rows]) - roc_auc_score(y[rows], candidate[rows])
        if drop > max_slice_drop:
            return f"FAIL: slice {name} dropped by {drop:.4f}"
    return "PASS"
```

Resampling *rows* and scoring both models on each resample is what makes this sharp: the two models find mostly the same rows hard, and that shared difficulty cancels. For a routine retrain on fresher data, where you want "not worse" rather than "better", require `low > -0.005` instead.

Three habits keep the gate honest. Score both models on the same frozen, versioned test set, never against a number recorded months ago. Check slices, since an average can hide a regression in a small group. And retire a test set after many comparisons, because each decision made on it leaks a little of it into the choice of model.

Beyond quality, test **behavior** (changing an irrelevant field must not flip a prediction, raising income must not lower a credit score) and the **contract** (the packaged service loads the model, accepts the documented schema and meets its latency budget).

## Serving and Deployment

| Pattern | Latency | Fits |
|---------|---------|------|
| Online request/response | Milliseconds | Fraud checks, ranking |
| Streaming | Seconds | Scoring events from Kafka as they arrive |
| Batch | Minutes to hours | Nightly scoring, precomputed recommendations |
| On device | Milliseconds, offline | Phones, embedded; see [Model Compression](model-compression.html) |

Batch is underrated. If a prediction can be computed last night and looked up now, there is no model in the request path to be slow or down.

A **shadow** deployment, which sends live requests to the new model and throws its answers away, is the ML-specific strategy worth adding to the usual list. It tests the real input distribution, with real latency, at no risk to users. Canary, blue-green and rolling releases work as for any service and are covered in [Deployment Strategies](../technology/ci-cd/deployment.html). One caution: a canary judged on errors and latency cannot see a model that is fast, healthy and wrong, so include the distribution of its predictions in the comparison.

On Kubernetes, [KServe](https://kserve.github.io/website/) (a CNCF incubating project) wraps a model in an `InferenceService` and handles the runtime, networking and scaling. In its Standard deployment mode a canary is a second predictor with a traffic share:

```yaml
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata:
  name: churn-classifier
  annotations:
    serving.kserve.io/deploymentMode: "Standard"
    serving.kserve.io/autoscalerClass: "none"
spec:
  predictor:
    minReplicas: 4
    model:
      modelFormat: { name: sklearn }
      storageUri: s3://models/churn/v3
  canary:
    - trafficPercent: 10
      predictor:
        name: v4
        model:
          modelFormat: { name: sklearn }
          storageUri: s3://models/churn/v4
```

Removing the `canary` entry rolls back. In the Knative mode the mechanism is different: you change `storageUri` in place, set `canaryTrafficPercent: 10` on the predictor, and KServe splits traffic between the two revisions. Other common servers are NVIDIA Triton (many frameworks, GPU batching), BentoML (packaging Python services) and Ray Serve (pipelines of several models).

## Canary Releases and A/B Testing

A canary asks "is it broken?" and needs minutes. An **A/B test** asks "is it better for users?" and needs a sample size worked out in advance. For two conversion rates $p_A$ and $p_B = p_A + \delta$, each arm needs about

$$n \approx \frac{\left(z_{1-\alpha/2} + z_{1-\beta}\right)^2 \left[p_A(1-p_A) + p_B(1-p_B)\right]}{\delta^2}$$

users. At 5% significance ($z_{1-\alpha/2} = 1.96$) and 80% power ($z_{1-\beta} = 0.84$), detecting a rise from 5.0% to 5.5% takes about 31,000 users per arm. The $\delta^2$ in the denominator is the whole story: half the lift costs four times the users.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 300" role="img" aria-label="Left: users needed per arm against the lift to detect. Right: false positive rate against the number of times the result is checked">
  <path class="grid" d="M60 236.0H320"/>
  <text class="t2" x="52" y="240" text-anchor="end">1k</text>
  <path class="grid" d="M60 157.6H320"/>
  <text class="t2" x="52" y="161.6" text-anchor="end">10k</text>
  <path class="grid" d="M60 79.2H320"/>
  <text class="t2" x="52" y="83.2" text-anchor="end">100k</text>
  <path class="grid" d="M60.0 36V236"/>
  <text class="t2" x="60" y="254" text-anchor="middle">0.2</text>
  <path class="grid" d="M163.5 36V236"/>
  <text class="t2" x="163.5" y="254" text-anchor="middle">0.5</text>
  <path class="grid" d="M241.7 36V236"/>
  <text class="t2" x="241.7" y="254" text-anchor="middle">1</text>
  <path class="grid" d="M320.0 36V236"/>
  <text class="t2" x="320" y="254" text-anchor="middle">2</text>
  <path class="s1" d="M60.0 57.4L64.4 60.0L68.8 62.6L73.2 65.3L77.6 67.9L82.0 70.5L86.4 73.1L90.8 75.8L95.3 78.4L99.7 81.0L104.1 83.6L108.5 86.3L112.9 88.9L117.3 91.5L121.7 94.1L126.1 96.7L130.5 99.3L134.9 101.9L139.3 104.6L143.7 107.2L148.1 109.8L152.5 112.4L156.9 115.0L161.4 117.6L165.8 120.2L170.2 122.8L174.6 125.4L179.0 128.0L183.4 130.5L187.8 133.1L192.2 135.7L196.6 138.3L201.0 140.9L205.4 143.5L209.8 146.0L214.2 148.6L218.6 151.2L223.1 153.7L227.5 156.3L231.9 158.8L236.3 161.4L240.7 163.9L245.1 166.5L249.5 169.0L253.9 171.6L258.3 174.1L262.7 176.6L267.1 179.1L271.5 181.7L275.9 184.2L280.3 186.7L284.7 189.2L289.2 191.7L293.6 194.2L298.0 196.7L302.4 199.1L306.8 201.6L311.2 204.1L315.6 206.6L320.0 209.0"/>
  <circle class="fa" cx="163.46" cy="118.82" r="5"/>
  <text x="173.5" y="112.8">5.0% → 5.5%: 31,000</text>
  <text class="t2" x="190" y="276" text-anchor="middle">lift to detect (percentage points)</text>
  <text class="t2" x="8" y="18">users needed per arm</text>
  <path class="grid" d="M410 236.0H700"/>
  <text class="t2" x="402" y="240" text-anchor="end">0%</text>
  <path class="grid" d="M410 170.7H700"/>
  <text class="t2" x="402" y="174.7" text-anchor="end">10%</text>
  <path class="grid" d="M410 105.3H700"/>
  <text class="t2" x="402" y="109.3" text-anchor="end">20%</text>
  <path class="grid" d="M410 40.0H700"/>
  <text class="t2" x="402" y="44" text-anchor="end">30%</text>
  <text class="t2" x="410" y="254" text-anchor="middle">1</text>
  <text class="t2" x="474.4" y="254" text-anchor="middle">7</text>
  <text class="t2" x="549.6" y="254" text-anchor="middle">14</text>
  <text class="t2" x="700" y="254" text-anchor="middle">28</text>
  <path class="s4 dash" d="M410 203.3H700"/>
  <text class="t2" x="700" y="197.3" text-anchor="end">what you thought you had: 5%</text>
  <path class="s2" d="M410.0 203.3L420.7 181.3L431.5 165.2L453.0 143.5L474.4 127.6L506.7 109.6L549.6 92.9L614.1 74.8L700.0 56.3"/>
  <circle class="f2" cx="410" cy="203.33" r="3.5"/>
  <circle class="f2" cx="420.74" cy="181.25" r="3.5"/>
  <circle class="f2" cx="431.48" cy="165.24" r="3.5"/>
  <circle class="f2" cx="452.96" cy="143.49" r="3.5"/>
  <circle class="f2" cx="474.44" cy="127.61" r="3.5"/>
  <circle class="f2" cx="506.67" cy="109.58" r="3.5"/>
  <circle class="f2" cx="549.63" cy="92.855" r="3.5"/>
  <circle class="f2" cx="614.07" cy="74.757" r="3.5"/>
  <circle class="f2" cx="700" cy="56.333" r="3.5"/>
  <text x="700" y="46.33" text-anchor="end">28 daily looks: 27.5%</text>
  <text class="t2" x="555" y="276" text-anchor="middle">times you look and would stop</text>
  <text class="t2" x="362" y="18">false positives when A and B are identical</text>
</svg>
<figcaption>Left: halving the lift you want to detect quadruples the traffic (5% baseline, 80% power, 5% significance). Right: the cost of stopping at the first |z| > 1.96, from 200,000 simulated tests of two identical variants.</figcaption>
</figure>

The right-hand panel is the more common mistake. Checking a dashboard daily and stopping at the first significant result turns a 5% error rate into 27.5% over four weeks. Either look once, at the planned size, or use a sequential test, which is built for continuous checking and pays for it with a larger sample.

1. **Pick one primary metric and the smallest lift worth shipping** before starting. List the guardrails (latency, complaints, revenue) that must not get worse.
2. **Assign by a stable hash of the user id and the experiment name**, so each user always sees the same variant and different experiments split users independently.
3. **Run whole weeks**, because weekday and weekend users differ.
4. **Check the split first.** If a 50/50 test delivered 50.8/49.2 over 60,000 users, something is dropping users from one arm, and the result means nothing whatever its p-value.

At the end, compare the observed rates with the pooled rate $\hat{p}$:

$$z = \frac{\hat{p}_B - \hat{p}_A}{\sqrt{\hat{p}(1 - \hat{p})\left(\frac{1}{n_A} + \frac{1}{n_B}\right)}}$$

and call the difference significant when $|z| > 1.96$. If the traffic you need is out of reach, adjusting each user's outcome for their own behavior before the test (**CUPED**) removes a share of the variance equal to the squared correlation between the two periods. At a correlation of 0.7 that halves the sample.

## Monitoring and Drift

Log every prediction with its inputs, output, model version and request id. Three kinds of monitoring read that log, and they differ in how soon they can speak:

| Layer | Question | Delay |
|-------|----------|-------|
| Operational | Is the service up and fast? | Seconds; ordinary [observability](../observability/) |
| Data and prediction drift | Do inputs and outputs still look like training? | Hours; needs no labels |
| Model quality | Is it still right? | As long as the labels take: minutes for clicks, months for loan defaults |

Drift monitoring exists because the last row is slow. It is a proxy, and the rest of this section is about how good a proxy it is.

### Types of drift

| Kind | What changes | Example |
|------|--------------|---------|
| Data drift (covariate shift) | $P(X)$ | A marketing campaign brings in younger customers |
| Concept drift | $P(Y \mid X)$ | Fraudsters change tactics; the same pattern now means something else |
| Label shift | $P(Y)$ | Fraud doubles across the board |
| Pipeline bug | Nothing in the world | A column switches from dollars to cents, or silently becomes null |

Suspect the last row first. A sudden step in one feature on the day of an upstream deploy is a bug until shown otherwise.

### Detecting data drift

Two statistics cover most uses. The **Population Stability Index** compares the share of rows per bin, with bins set at the deciles of the training data. For live share $a_i$ and reference share $e_i$,

$$\text{PSI} = \sum_{i=1}^{B} (a_i - e_i)\,\ln\!\left(\frac{a_i}{e_i}\right)$$

and custom from credit scoring reads below 0.1 as stable and above 0.25 as a significant shift. For a roughly normal feature the number has a simple meaning: PSI is close to the squared shift of the mean, in standard deviations. A shift of 0.5 standard deviations gives 0.24, and one of 0.3 gives 0.09.

The **Kolmogorov–Smirnov statistic** is the largest gap between the two cumulative distributions. It comes with a p-value, which is where the trouble starts.

{% include lab.html id="drift" title="Forty days of one feature" caption="First raise the rows per day to 10,000 and shrink the change to 0.05: the KS test fires every day after the change although nothing worth knowing happened. Then drop to 100 rows with no change at all: PSI wanders around 0.1 from noise alone. Finally pick the case where only the right answer changes, and see both statistics miss a real loss of accuracy." %}

Three lessons to take from it:

- **Significance is not importance.** With enough rows, any test rejects any difference. Alert on the size of the change (PSI, the KS statistic itself, or a Wasserstein distance), not on the p-value.
- **PSI has a noise floor.** With $B$ bins and $n$ live rows, identical data gives a PSI of about $(B-1)/n$ on average: 0.09 for 10 bins and 100 rows, nearly the "moderate shift" threshold. Use at least 1,000 rows per window or fewer bins.
- **Drift and damage are separate.** When the average moves to the right, the inputs drift and accuracy *rises*, because fewer cases sit near the decision boundary. When only the relation between input and answer changes, accuracy falls and no input statistic moves.

```python
import numpy as np

def psi(reference: np.ndarray, live: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index over quantile bins of the reference sample."""
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(reference, edges)[0] / len(reference)
    a = np.histogram(live, edges)[0] / len(live)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)   # avoid log(0)
    return float(np.sum((a - e) * np.log(a / e)))
```

With 200 features checked daily, some will always be alerting. Watch the distribution of the **predictions** first, since it weighs every feature by how much the model uses it, and use per-feature statistics to explain a change there. [Evidently](https://www.evidentlyai.com/) packages these tests and reports.

### Detecting concept drift and performance loss

Only labels show concept drift. When they are late, there are four ways to see sooner:

- **Buy a few labels.** Sending 200 random predictions a week to human review gives an unbiased accuracy estimate, to within about ±4 points at 90% accuracy. It is the most reliable option and often the cheapest.
- **Watch a fast proxy** that correlates with the label: early repayment behavior, a user undoing the suggestion.
- **Compare with a fresh model.** Train a challenger on recent data and track how often the two disagree.
- **Estimate accuracy from confidence.** If a model is calibrated, its average confidence predicts its accuracy. This handles data drift but not concept drift, because calibration is exactly what concept drift breaks.

Be careful about labels that the model itself creates. If declined applicants never get a loan, you never learn whether declining was right, and retraining on the approved ones narrows the model further. Approving a small random share is the usual cure.

## Retraining and Rollback

| Retrain on | Works when | Watch out for |
|------------|------------|---------------|
| A schedule | Drift is steady | Wasted runs, or a slow response to a sudden change |
| New labeled rows | Data arrives in bursts | Bursts that are not representative |
| A quality metric below target | Labels arrive quickly | Reacting to noise; require several windows |
| A drift alert | Labels are slow | Corrupt data: that is often what fired the alert |

A schedule plus a quality trigger is a good default. To choose the interval, take a model trained on data up to some month, score it on each later month, and see how fast it decays.

Whatever the trigger, the result is a candidate that goes through the same gates. Automatic promotion after a drift alert is the dangerous case, because the new training data may be the broken data.

**Rollback** should be boring:

```python
client.set_registered_model_alias("churn-classifier", "champion", version=last_good)
client.set_model_version_tag("churn-classifier", bad_version, "status", "rolled_back")
# then restart or reload the servers so that they resolve the alias again
```

Rehearse it. Keep the previous version's image and weights at hand, and make sure the old model still accepts today's features: a schema change shipped together with the new model is what usually makes a rollback impossible.

## Operating LLM Applications

The same loop applies when the model is a language model, often one you did not train. What changes is what you version and what you can measure.

| Concern | Classic model | LLM application |
|---------|---------------|-----------------|
| Versioned artifact | Weights | Model version, **prompts**, tool definitions, retrieval index |
| Offline gate | AUC on held-out rows | An evaluation set graded by code, rubric or model judge |
| Latency | Per request | Time to first token, then time per token |
| Cost | Per instance | Per token, reduced by prompt caching |
| New failures | | Fabrication, prompt injection, a provider changing the model |

- **Treat a prompt edit as a deploy.** It goes through review, the evaluation set and a gradual rollout, like a new model.
- **Pin dated model versions** from providers. An alias such as "latest" can change behavior without any change on your side. Rerun the evaluations before moving.
- **Trace every request** as a tree of spans (retrieval, model call, tool call) with token counts and latencies. OpenTelemetry defines semantic conventions for this, and MLflow, Langfuse, Phoenix and Weave consume traces of this shape.
- **Turn failures into tests.** Each confirmed bad answer in production becomes a case in the evaluation set.

[Evaluation](../llm/evaluation.html) covers test sets, judges and error bars; [Inference & Serving](../llm/inference.html) covers engines, batching and capacity; [Agents](../llm/agents.html) covers tool use and its risks.

## Tooling Landscape

Pick one tool per concern and check that they connect. A small team can go a long way with Git, DVC, MLflow, a CI system and scheduled queries.

| Concern | Open source | Managed or commercial |
|---------|-------------|-----------------------|
| Data and pipeline versions | DVC, lakeFS, Delta Lake, Iceberg | Databricks |
| Orchestration | Airflow, Dagster, Prefect, Kubeflow Pipelines, Flyte, Metaflow | Astronomer, Vertex AI and SageMaker Pipelines |
| Feature store | Feast, Hopsworks | Databricks, SageMaker, Vertex AI |
| Tracking and registry | MLflow, Aim, ClearML | Weights &amp; Biases, Comet, cloud registries |
| Serving | KServe, Triton, BentoML, Ray Serve, vLLM, SGLang | SageMaker, Vertex AI and Azure ML endpoints |
| Rollout | Argo Rollouts, Flagger | Cloud traffic splitting |
| Monitoring | Evidently, Prometheus and Grafana | Arize, Fiddler, Datadog |
| LLM tracing and evaluation | MLflow, Langfuse, Phoenix | W&amp;B Weave, LangSmith, Braintrust |

Older guides recommend several tools that have since changed status:

| Tool | Status in December 2026 |
|------|-------------------------|
| TorchServe | Repository archived in August 2025 |
| Hugging Face TGI | Maintenance mode in December 2025, archived in March 2026; its authors point to vLLM and SGLang |
| Neptune.ai | Bought by OpenAI; hosted service closed in March 2026 |
| Tecton | Bought by Databricks (announced August 2025) |
| Langfuse | Bought by ClickHouse in January 2026; still open source |
| WhyLabs, whylogs | Company closed in 2025; `whylogs` has had no release since December 2024 |
| NannyML | No release since July 2025 |
| Seldon Core | Business Source License since January 2024 |

## See also

- [Deployment Strategies](../technology/ci-cd/deployment.html): canary, blue-green and rollback mechanics
- [Model Compression](model-compression.html): quantization, pruning and distillation for cheaper serving
- [Evaluation](../llm/evaluation.html): measuring language models with error bars
- [Production Pipelines](production-pipelines.html): unattended image generation
- [Observability](../observability/): metrics, logs and traces for the operational layer
