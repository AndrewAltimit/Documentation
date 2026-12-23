---
layout: docs
title: "CI/CD: Deployment Strategies"
description: "Rolling, blue-green, canary and feature-flag releases compared by who gets hurt when a release is bad, plus schema migrations and rollback."
permalink: /docs/technology/ci-cd/deployment.html
---

Sooner or later a bad version passes every test. A **deployment strategy** decides what happens next: how many users meet the fault, how soon you notice, and how long it takes to undo. This page compares the strategies on those terms, shows each on Kubernetes, and covers the part that most often breaks a rollback, the database schema.

**Deploying** puts new code on production machines. **Releasing** exposes its behavior to users. Rolling and blue-green updates do both at once. Canaries and feature flags separate them, and most of the risk reduction comes from that separation.

## Strategy Comparison

<figure class="fig fig--wide">
<svg viewBox="0 0 732 198" role="img" aria-label="Share of traffic on the old and new versions over time for recreate, rolling, blue-green and canary releases">
  <path class="w1" d="M44.0 36.0L89.0 36.0L89.0 166.0L111.5 166.0L111.5 36.0L194.0 36.0L194.0 36.0L111.5 36.0L111.5 166.0L89.0 166.0L89.0 166.0L44.0 166.0z"/>
  <path class="w2" d="M44.0 166.0L44.0 166.0L89.0 166.0L89.0 166.0L111.5 166.0L111.5 36.0L194.0 36.0L194.0 166.0z"/>
  <path class="axis" d="M44 36V166H194"/>
  <text class="th" x="44" y="22">Recreate</text>
  <text class="t2" x="100.25" y="105" text-anchor="middle" transform="rotate(-90 100.25 101)">outage</text>
  <text class="t2" x="38" y="41" text-anchor="end">100%</text>
  <text class="t2" x="38" y="170" text-anchor="end">0</text>
  <text x="65" y="94.5" text-anchor="middle">v1</text>
  <text x="177.5" y="107.5" text-anchor="middle">v2</text>
  <text class="t2" x="119" y="186" text-anchor="middle">time</text>
  <path class="w1" d="M220.0 36.0L250.0 36.0L250.0 36.0L265.0 36.0L265.0 36.0L280.0 36.0L280.0 36.0L295.0 36.0L295.0 36.0L310.0 36.0L310.0 36.0L325.0 36.0L325.0 36.0L370.0 36.0L370.0 36.0L325.0 36.0L325.0 57.7L310.0 57.7L310.0 79.3L295.0 79.3L295.0 101.0L280.0 101.0L280.0 122.7L265.0 122.7L265.0 144.3L250.0 144.3L250.0 166.0L220.0 166.0z"/>
  <path class="w2" d="M220.0 166.0L220.0 166.0L250.0 166.0L250.0 144.3L265.0 144.3L265.0 122.7L280.0 122.7L280.0 101.0L295.0 101.0L295.0 79.3L310.0 79.3L310.0 57.7L325.0 57.7L325.0 36.0L370.0 36.0L370.0 166.0z"/>
  <path class="axis" d="M220 36V166H370"/>
  <text class="th" x="220" y="22">Rolling</text>
  <text x="241" y="94.5" text-anchor="middle">v1</text>
  <text x="353.5" y="107.5" text-anchor="middle">v2</text>
  <text class="t2" x="295" y="186" text-anchor="middle">time</text>
  <path class="w1" d="M396.0 36.0L456.0 36.0L456.0 36.0L546.0 36.0L546.0 36.0L456.0 36.0L456.0 166.0L396.0 166.0z"/>
  <path class="w2" d="M396.0 166.0L396.0 166.0L456.0 166.0L456.0 36.0L546.0 36.0L546.0 166.0z"/>
  <path class="axis" d="M396 36V166H546"/>
  <text class="th" x="396" y="22">Blue-green</text>
  <text x="417" y="94.5" text-anchor="middle">v1</text>
  <text x="529.5" y="107.5" text-anchor="middle">v2</text>
  <text class="t2" x="471" y="186" text-anchor="middle">time</text>
  <path class="w1" d="M572.0 36.0L587.0 36.0L587.0 36.0L632.0 36.0L632.0 36.0L662.0 36.0L662.0 36.0L692.0 36.0L692.0 36.0L722.0 36.0L722.0 36.0L692.0 36.0L692.0 101.0L662.0 101.0L662.0 133.5L632.0 133.5L632.0 159.5L587.0 159.5L587.0 166.0L572.0 166.0z"/>
  <path class="w2" d="M572.0 166.0L572.0 166.0L587.0 166.0L587.0 159.5L632.0 159.5L632.0 133.5L662.0 133.5L662.0 101.0L692.0 101.0L692.0 36.0L722.0 36.0L722.0 166.0z"/>
  <path class="axis" d="M572 36V166H722"/>
  <text class="th" x="572" y="22">Canary</text>
  <text x="593" y="94.5" text-anchor="middle">v1</text>
  <text x="705.5" y="107.5" text-anchor="middle">v2</text>
  <text class="t2" x="647" y="186" text-anchor="middle">time</text>
</svg>
<figcaption>Share of traffic served by the old and new version. Recreate leaves a gap. Rolling mixes versions because it must, blue-green never does, and canary holds the new version at a small share on purpose while it is measured.</figcaption>
</figure>

| Strategy | Mechanism | Downtime | Extra capacity | Mixed versions live? | Rollback speed | Blast radius of a bad release |
|----------|-----------|----------|----------------|----------------------|----------------|-------------------------------|
| **Recreate** | Stop all old instances, start new ones | Yes | None | No | Redeploy (minutes) | All users, until fixed |
| **Rolling** | Replace instances in batches | No | Small (`maxSurge`) | Yes, during rollout | Roll back through batches (minutes) | Grows as the rollout proceeds |
| **Blue-green** | Stand up full new environment, switch traffic at once | No | 2× during switch | No (atomic cutover) | Switch back (seconds) | All users, but briefly |
| **Canary** | Route a small, growing share of traffic to the new version, gated on metrics | No | Small | Yes, deliberately | Shift weight to 0 (seconds) | The canary percentage |
| **Feature flag** | Ship code dark; enable per user or cohort at runtime | No | None | Yes (by flag) | Toggle off (seconds, no deploy) | The targeted cohort |
| **Shadow (dark launch)** | Mirror real traffic to the new version and discard its responses | No | Up to 2× | Yes, invisible to users | Not needed | None (read paths only) |

These combine. A common setup is a canary rollout of every build, with feature flags around risky behavior inside it.

### What a bad release costs

The lab ships the same faulty version three ways. A fraction of the requests it serves fail, and an alert fires once the watched error rate has stayed above 1% for the length of the alert delay. Then the rollback starts.

{% include lab.html id="deployment-strategies" title="One bad release, three strategies" caption="Start with the defaults, then turn on the per-version comparison and watch rolling improve. Then set the failure rate to 1% or less: no strategy catches it, because no alert ever fires. The model assumes 100,000 users sending one request a minute each, routed at random, and a router that switches in 10 seconds." %}

With the defaults (5% of requests fail, five-minute alert, 30-minute rollout) blue-green reaches about 22,800 of 100,000 users and canary about 1,300. Three lessons carry over to real systems:

- **Exposure is a product.** Harm is roughly error rate × traffic share × time. Blue-green shrinks the time to undo, canary shrinks the share, and faster alerts help both.
- **Rolling updates hide their own faults.** A 5% failure rate on 20% of the pods is only 1% of the service's requests, which does not cross the alert threshold. Label metrics with the version and compare versions, and the alert arrives several batches earlier.
- **A strategy only limits faults you can detect.** Below the threshold the canary is promoted like any healthy build.

## Recreate

The simplest strategy: terminate the old version, then start the new one (`strategy.type: Recreate` on a Kubernetes Deployment). There is an outage in between, but the versions never overlap. That matters for workloads that cannot tolerate two versions writing to the same resource, such as singleton consumers, some stateful apps, and GPU jobs pinned to scarce hardware. It is acceptable for dev environments and batch systems, and rarely right for user-facing services.

## Rolling Update

The default for Kubernetes Deployments. The controller creates new pods and removes old ones in increments bounded by two parameters:

- `maxSurge`: how many pods *above* the desired count may exist during the rollout (extra capacity).
- `maxUnavailable`: how many pods *below* the desired count are tolerated (reduced capacity).

`maxSurge: 25%, maxUnavailable: 0` never drops capacity. `maxSurge: 0, maxUnavailable: 1` needs no extra capacity but runs one pod short. The [Kubernetes workloads page](../kubernetes/workloads.html) steps through the controller's arithmetic. A rolling update is only as safe as its **readiness probe**. Traffic shifts to a new pod as soon as the probe passes, so a probe that returns 200 before the app can actually serve requests turns a rolling update into a rolling outage.

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: web
spec:
  replicas: 6
  progressDeadlineSeconds: 600     # mark the rollout failed if stuck this long
  strategy:
    type: RollingUpdate
    rollingUpdate:
      maxSurge: 25%                # rounds up: 2 extra pods
      maxUnavailable: 0
  selector:
    matchLabels: { app: web }
  template:
    metadata:
      labels: { app: web }
    spec:
      containers:
        - name: web
          image: ghcr.io/example/web@sha256:3f1c...   # deploy by digest
          readinessProbe:
            httpGet: { path: /healthz/ready, port: 8080 }
            periodSeconds: 5
```

```bash
# In the pipeline: apply, wait for success, and roll back automatically if it fails
kubectl apply -f web-deployment.yaml
if ! kubectl rollout status deployment/web --timeout=10m; then
  kubectl rollout undo deployment/web
  exit 1
fi
```

`kubectl rollout status` only tells you that pods became *ready*. It does not tell you whether the new version is *correct*. That gap is what canary analysis fills.

## Blue-Green

Two complete environments exist side by side. **Blue** serves production while **green** receives the new version. Green is verified out of band (smoke tests, synthetic traffic), and then the router is switched so all traffic moves at once. Blue stays up, untouched, as an instant rollback target until the release is trusted.

On Kubernetes the "router" can be as simple as a Service whose selector names the active slot:

```bash
# 1. Deploy v2 to the idle (green) slot and wait for it to become ready
kubectl set image deployment/web-green web=ghcr.io/example/web@"$DIGEST"
kubectl rollout status deployment/web-green --timeout=5m

# 2. Verify green through its own internal Service before it gets real traffic
./smoke-test.sh http://web-green.internal

# 3. Cut over: point the public Service at the green pods
kubectl patch service web -p '{"spec":{"selector":{"app":"web","slot":"green"}}}'

# Rollback is the same patch with slot=blue. It takes seconds because blue never stopped.
```

Trade-offs:

- **Cost.** You pay for double capacity during the release window. An idle slot can be kept small between releases, but it must be at full size, with warm caches and connection pools, *before* the cutover.
- **State.** Both slots usually share one database, so the schema must work for both versions at once (see [Database Migrations](#database-migrations)). Long-lived connections (WebSockets, gRPC streams) do not follow a selector change and must be drained.
- **All-or-nothing.** A bug that smoke tests miss hits 100% of users at cutover. Blue-green reduces *time to recover*, not *exposure*.

## Canary Releases

A canary sends a small fraction of real production traffic to the new version, compares its health against the stable version, and increases the fraction in steps only while the metrics stay healthy. A bad release reaches, say, 5% of requests for a few minutes instead of everyone.

Canarying needs two capabilities: **weighted traffic splitting** and **automated analysis**.

**Traffic splitting.** Simply running 1 canary pod next to 19 stable pods behind one Service gives roughly 5% of connections, but the ratio is coarse and depends on the replica count. Precise weights come from the routing layer: a service mesh (Istio, Linkerd), an ingress controller, or the Kubernetes **Gateway API**, whose `HTTPRoute` supports weighted `backendRefs` in a vendor-neutral way:

```yaml
apiVersion: gateway.networking.k8s.io/v1
kind: HTTPRoute
metadata:
  name: web
spec:
  parentRefs:
    - name: public-gateway
  rules:
    - backendRefs:
        - name: web-stable
          port: 80
          weight: 95
        - name: web-canary
          port: 80
          weight: 5
```

**Analysis.** A shell loop that polls an error rate works as an illustration but does not hold up in production. It ignores latency, has no statistical baseline, and leaves partial state behind when it fails. Use a progressive-delivery controller instead.

### How much traffic is enough?

A canary is a statistical test, and it can only see what its traffic allows. The number of requests needed to tell error rate $p_1$ from the stable version's $p_0$ is approximately

$$n \approx \left(\frac{z_\alpha\sqrt{p_0(1-p_0)} + z_\beta\sqrt{p_1(1-p_1)}}{p_1-p_0}\right)^2.$$

<figure class="fig">
<svg viewBox="0 0 700 304" role="img" aria-label="Log-log plot: requests needed to detect a regression fall as the regression gets larger and as the baseline error rate rises">
  <text class="th" x="20" y="18">Canary requests needed</text>
  <path class="grid" d="M70 260.0H670"/>
  <text class="t2" x="63" y="264" text-anchor="end">10</text>
  <path class="grid" d="M70 214.0H670"/>
  <text class="t2" x="63" y="218" text-anchor="end">100</text>
  <path class="grid" d="M70 168.0H670"/>
  <text class="t2" x="63" y="172" text-anchor="end">1,000</text>
  <path class="grid" d="M70 122.0H670"/>
  <text class="t2" x="63" y="126" text-anchor="end">10,000</text>
  <path class="grid" d="M70 76.0H670"/>
  <text class="t2" x="63" y="80" text-anchor="end">100,000</text>
  <path class="grid" d="M70 30.0H670"/>
  <text class="t2" x="63" y="34" text-anchor="end">1,000,000</text>
  <path class="axis" d="M70 260H670"/>
  <text class="t2" x="70" y="278" text-anchor="middle">1.2×</text>
  <text class="t2" x="117.589" y="278" text-anchor="middle">1.5×</text>
  <text class="t2" x="178.941" y="278" text-anchor="middle">2×</text>
  <text class="t2" x="265.412" y="278" text-anchor="middle">3×</text>
  <text class="t2" x="374.353" y="278" text-anchor="middle">5×</text>
  <text class="t2" x="522.176" y="278" text-anchor="middle">10×</text>
  <text class="t2" x="670" y="278" text-anchor="middle">20×</text>
  <text class="t2" x="370" y="298" text-anchor="middle">canary error rate, as a multiple of the stable version's</text>
  <path class="s1" d="M70.0 51.1L77.5 58.6L85.0 65.1L92.5 70.7L100.0 75.8L107.5 80.4L115.0 84.6L122.5 88.5L130.0 92.1L137.5 95.5L145.0 98.7L152.5 101.7L160.0 104.6L167.5 107.3L175.0 109.9L182.5 112.5L190.0 114.9L197.5 117.2L205.0 119.4L212.5 121.6L220.0 123.7L227.5 125.7L235.0 127.7L242.5 129.6L250.0 131.5L257.5 133.3L265.0 135.1L272.5 136.9L280.0 138.6L287.5 140.3L295.0 141.9L302.5 143.5L310.0 145.1L317.5 146.6L325.0 148.2L332.5 149.7L340.0 151.2L347.5 152.6L355.0 154.0L362.5 155.4L370.0 156.8L377.5 158.2L385.0 159.6L392.5 160.9L400.0 162.2L407.5 163.5L415.0 164.8L422.5 166.1L430.0 167.4L437.5 168.6L445.0 169.8L452.5 171.1L460.0 172.3L467.5 173.5L475.0 174.7L482.5 175.8L490.0 177.0L497.5 178.1L505.0 179.3L512.5 180.4L520.0 181.6L527.5 182.7L535.0 183.8L542.5 184.9L550.0 186.0L557.5 187.1L565.0 188.1L572.5 189.2L580.0 190.3L587.5 191.3L595.0 192.4L602.5 193.4L610.0 194.5L617.5 195.5L625.0 196.5L632.5 197.5L640.0 198.6L647.5 199.6L655.0 200.6L662.5 201.6L670.0 202.6"/>
  <path class="s2" d="M70.0 97.3L77.5 104.8L85.0 111.3L92.5 116.9L100.0 122.0L107.5 126.6L115.0 130.8L122.5 134.7L130.0 138.3L137.5 141.7L145.0 144.9L152.5 148.0L160.0 150.8L167.5 153.6L175.0 156.2L182.5 158.7L190.0 161.1L197.5 163.5L205.0 165.7L212.5 167.9L220.0 170.0L227.5 172.0L235.0 174.0L242.5 176.0L250.0 177.8L257.5 179.7L265.0 181.5L272.5 183.2L280.0 185.0L287.5 186.7L295.0 188.3L302.5 189.9L310.0 191.5L317.5 193.1L325.0 194.6L332.5 196.2L340.0 197.7L347.5 199.1L355.0 200.6L362.5 202.0L370.0 203.4L377.5 204.8L385.0 206.2L392.5 207.5L400.0 208.9L407.5 210.2L415.0 211.5L422.5 212.8L430.0 214.1L437.5 215.4L445.0 216.7L452.5 217.9L460.0 219.2L467.5 220.4L475.0 221.6L482.5 222.8L490.0 224.1L497.5 225.3L505.0 226.4L512.5 227.6L520.0 228.8L527.5 230.0L535.0 231.1L542.5 232.3L550.0 233.5L557.5 234.6L565.0 235.7L572.5 236.9L580.0 238.0L587.5 239.1L595.0 240.3L602.5 241.4L610.0 242.5L617.5 243.6L625.0 244.8L632.5 245.9L640.0 247.0L647.5 248.1L655.0 249.2L662.5 250.3L670.0 251.4"/>
  <text x="279.176" y="126.404">stable error rate 0.1%</text>
  <text x="189.346" y="190.923" text-anchor="end">stable error rate 1%</text>
  <circle class="f1" cx="178.9" cy="111.3" r="5"/>
  <text class="t2" x="188.941" y="103.274">doubling: about 17,000 requests</text>
</svg>
<figcaption>Requests the canary must serve before a rise in error rate can be told from noise (one-sided test, 1% false alarms, 90% power, baseline treated as known). Small regressions on a healthy service are expensive to see.</figcaption>
</figure>

Worked example: a service at 50 requests per second with a 5% canary sends the canary 2.5 requests per second. Noticing that errors doubled from 0.1% to 0.2% takes about 17,100 requests, or 1.9 hours. A jump from 0.1% to 1% takes about 500, or 3.3 minutes. A ten-minute step on this service therefore catches outright breakage and little else. For finer resolution use a larger weight, a longer step, or a metric that moves more, such as latency.

### Progressive Delivery with Argo Rollouts

**Argo Rollouts** (and the similar **Flagger**) replaces the Deployment with a controller that runs the canary steps, adjusts the traffic router's weights, queries a metrics provider at each step, and aborts and reverts automatically on failure. The pipeline's only job is to update the image. Promotion and rollback happen in the cluster.

```yaml
apiVersion: argoproj.io/v1alpha1
kind: Rollout
metadata:
  name: web
spec:
  replicas: 10
  selector:
    matchLabels: { app: web }
  template:
    metadata:
      labels: { app: web }
    spec:
      containers:
        - name: web
          image: ghcr.io/example/web@sha256:3f1c...
  strategy:
    canary:
      stableService: web-stable
      canaryService: web-canary
      trafficRouting:
        plugins:
          argoproj-labs/gatewayAPI:      # Gateway API traffic-router plugin
            httpRoute: web
            namespace: default
      analysis:                          # background analysis for the whole rollout
        templates:
          - templateName: success-rate
        startingStep: 1
      steps:
        - setWeight: 5
        - pause: { duration: 10m }
        - setWeight: 25
        - pause: { duration: 10m }
        - setWeight: 50
        - pause: { duration: 10m }
---
apiVersion: argoproj.io/v1alpha1
kind: AnalysisTemplate
metadata:
  name: success-rate
spec:
  metrics:
    - name: success-rate
      interval: 1m
      failureLimit: 2                    # the third failed measurement aborts
      successCondition: result[0] >= 0.99
      provider:
        prometheus:
          address: http://prometheus.monitoring:9090
          query: |
            sum(rate(http_requests_total{service="web-canary",code!~"5.."}[2m]))
            /
            sum(rate(http_requests_total{service="web-canary"}[2m]))
```

Good canary metrics are the service's **SLIs** (error rate, p95/p99 latency, saturation), compared against the stable version over the same window rather than against a fixed number, so that a dependency outage hitting both versions does not abort the release. The template above uses a fixed 99% for brevity. It also fails when the canary receives no traffic, because the ratio is then `NaN`. Handle that case on purpose: `isNaN(result[0]) || result[0] >= 0.99` tolerates it, but a canary with no traffic has proved nothing. Services too quiet for either approach need longer steps, synthetic load, or blue-green.

## Feature Flags

Feature flags decouple **deploy** from **release**. New code ships to production turned off, and a runtime flag service decides per request whether each user sees it. Flags allow percentage rollouts, targeting (internal staff first, then a region, then everyone), and a kill switch that works in seconds without a deployment. They also make trunk-based development workable, because unfinished work can merge to `main` switched off.

**OpenFeature** (a CNCF project) standardizes the flag-evaluation API so application code is not tied to a vendor. The provider (LaunchDarkly, Flagsmith, Unleash, flagd and others) is chosen at startup:

```javascript
import { OpenFeature } from '@openfeature/server-sdk';

// At startup: OpenFeature.setProvider(new SomeVendorProvider(...));
const flags = OpenFeature.getClient();

export async function checkoutHandler(req, res) {
  const useNewFlow = await flags.getBooleanValue(
    'new-checkout-flow',            // flag key
    false,                          // default if the provider is unavailable
    { targetingKey: req.user.id },  // consistent bucketing per user
  );
  return useNewFlow ? renderNewCheckout(req, res) : renderOldCheckout(req, res);
}
```

The rollout then happens in the flag service (1% → 10% → 50% → 100%) and not in the pipeline. Two cautions:

- **Flags are debt.** Each one can double the number of code paths: ten independent flags give 1,024 combinations, and you will test a handful. Give each release flag an owner and an expiry date, and delete it once it reaches 100%. Long-lived *operational* flags (kill switches, load shedding) are a separate, deliberate category.
- **Safe defaults.** The default value is what users get when the flag service is unreachable, so it should almost always be the old, known-good behavior.

## Database Migrations

Most rollback failures come from the schema, not the code. During any zero-downtime strategy, old and new application versions run against **the same database** at the same time, and after a rollback the old version must still work against whatever schema the new version left behind. The standard technique is **expand/contract** (also called *parallel change*): every schema change is split into backward-compatible steps shipped in separate releases. The figure renames a column.

<figure class="fig fig--wide">
<svg viewBox="0 0 764 254" role="img" aria-label="Timeline of the expand and contract pattern showing which columns exist and which the application reads and writes in each of five releases">
  <defs><marker id="ec-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="160" y="20" text-anchor="middle" font-size="12.5">Before</text>
  <text class="th" x="268" y="20" text-anchor="middle" font-size="12.5">1. Expand</text>
  <path class="grid" d="M214 28V232"/>
  <text class="th" x="376" y="20" text-anchor="middle" font-size="12.5">2. Dual-write</text>
  <path class="grid" d="M322 28V232"/>
  <text class="th" x="484" y="20" text-anchor="middle" font-size="12.5">3. Switch reads</text>
  <path class="grid" d="M430 28V232"/>
  <text class="th" x="592" y="20" text-anchor="middle" font-size="12.5">4. Stop old writes</text>
  <path class="grid" d="M538 28V232"/>
  <text class="th" x="700" y="20" text-anchor="middle" font-size="12.5">5. Contract</text>
  <path class="grid" d="M646 28V232"/>
  <text class="tm" x="10" y="60">old column</text>
  <rect class="w1" x="110" y="40" width="532" height="30" rx="4"/>
  <text class="t2" x="376" y="60" text-anchor="middle">exists</text>
  <text class="tm" x="10" y="100">new column</text>
  <rect class="w2" x="218" y="80" width="100" height="30" rx="4"/>
  <text class="t2" x="268" y="100" text-anchor="middle">empty</text>
  <rect class="w2" x="326" y="80" width="100" height="30" rx="4"/>
  <text class="t2" x="376" y="100" text-anchor="middle">filling, backfill</text>
  <rect class="w2" x="434" y="80" width="316" height="30" rx="4"/>
  <text class="t2" x="592" y="100" text-anchor="middle">complete</text>
  <text class="tm" x="10" y="150">app writes</text>
  <rect class="w1" x="110" y="130" width="208" height="30" rx="4"/>
  <text class="t2" x="214" y="150" text-anchor="middle">old</text>
  <rect class="hot" x="326" y="130" width="208" height="30" rx="4"/>
  <text class="t2" x="430" y="150" text-anchor="middle">old and new</text>
  <rect class="w2" x="542" y="130" width="208" height="30" rx="4"/>
  <text class="t2" x="646" y="150" text-anchor="middle">new</text>
  <text class="tm" x="10" y="190">app reads</text>
  <rect class="w1" x="110" y="170" width="316" height="30" rx="4"/>
  <text class="t2" x="268" y="190" text-anchor="middle">old</text>
  <rect class="w2" x="434" y="170" width="316" height="30" rx="4"/>
  <text class="t2" x="592" y="190" text-anchor="middle">new</text>
  <path class="edge" d="M248 222H180" marker-end="url(#ec-a)"/>
  <path class="edge" d="M356 222H288" marker-end="url(#ec-a)"/>
  <path class="edge" d="M464 222H396" marker-end="url(#ec-a)"/>
  <path class="edge" d="M572 222H504" marker-end="url(#ec-a)"/>
  <path class="edge dash" d="M680 222H612" marker-end="url(#ec-a)"/>
  <text class="tm" x="10" y="226">roll back?</text>
  <text class="t2" x="214" y="244" text-anchor="middle">safe</text>
  <text class="t2" x="322" y="244" text-anchor="middle">safe</text>
  <text class="t2" x="430" y="244" text-anchor="middle">safe</text>
  <text class="t2" x="538" y="244" text-anchor="middle">safe*</text>
  <text class="t2" x="646" y="244" text-anchor="middle">code only*</text>
</svg>
<figcaption>Renaming a column without downtime. Each step is one release, and each works beside its left-hand neighbour, so one step back is always safe for the code. *After step 4 the old column goes stale, so returning to a release that reads it needs a reverse backfill. After step 5 the old data exists only in backups.</figcaption>
</figure>

Start the backfill only once every instance is dual-writing, or rows written by the last old instance will be missed. Only the final step destroys data, and it can wait for weeks. Practical rules:

- Migrations run as their own pipeline step (or a pre-deploy job) *before* the new code rolls out, never lazily at application startup across many replicas.
- Avoid locking DDL on large tables. Use online schema-change tooling (`gh-ost`/`pt-online-schema-change` for MySQL, `CREATE INDEX CONCURRENTLY` in PostgreSQL).
- Set a lock timeout for every migration. A blocked `ALTER TABLE` makes every later query on that table queue behind it.
- [Schema Evolution](../database-design/schema-evolution-and-migrations.html) covers the database side in detail.

## Rollback and Roll-Forward

| Approach | How | When |
|----------|-----|------|
| **Automated rollback** | Controller aborts (Argo Rollouts, `rollout undo`, blue-green switch-back) when health checks or SLOs fail | Default for any detectable regression |
| **Git revert (GitOps)** | Revert the commit that bumped the image; the GitOps operator reconciles the cluster back | Keeps Git as the source of truth; see [GitOps](security-and-operations.html#gitops) |
| **Flag off** | Disable the feature flag | Behavioral bugs in flagged code; fastest option |
| **Roll forward** | Ship a fix through the normal pipeline | When rollback is impossible (irreversible migration, external side effects) or the fix is trivial |

A rollback path that has never been exercised should be assumed broken. Rehearse it in staging, keep previous artifacts available (never garbage-collect the last *N* released digests), and track **failed deployment recovery time** as a first-class metric (see [DORA metrics](security-and-operations.html#measuring-delivery-dora-metrics)).

## See also

- [Security, GitOps & Operations](security-and-operations.html): GitOps, provenance and DORA metrics
- [Kubernetes Workloads](../kubernetes/workloads.html): the Deployment controller, probes and autoscaling
- [Schema Evolution](../database-design/schema-evolution-and-migrations.html): online migrations in depth
- [Metrics & Monitoring](../../observability/metrics.html): the SLIs a canary is judged by
