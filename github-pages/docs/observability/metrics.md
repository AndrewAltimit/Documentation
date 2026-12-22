---
layout: docs
title: "Observability: Metrics & Monitoring"
description: "Counters, gauges and histograms, Prometheus and PromQL, why percentiles behave the way they do, and alerting on error budgets."
permalink: /docs/observability/metrics.html
---

A **metric** is a time series: a stream of `(timestamp, value)` samples identified by a name and a set of labels. A counter costs the same to store whether it has counted ten events or ten billion, so metrics are the natural basis for dashboards, service level objectives and alerts. The price of that economy is aggregation. A metric says how much and how often, and the individual events cannot be recovered from it. For those you need [logs](logging.html) and [traces](tracing.html).

The common open-source stack is Prometheus for collection, storage and rule evaluation, Grafana for visualization, Alertmanager for notification, and a horizontally scalable store for long retention and global views. Since Prometheus 3.0 (November 2024), metrics can also arrive over OpenTelemetry's OTLP protocol instead of being scraped.

```mermaid
flowchart LR
    subgraph Sources
        App1["App with Prometheus client<br/>/metrics endpoint"]
        App2["App with OTel SDK"]
        Exp["Exporters<br/>node, blackbox, DB"]
        Batch["Batch job"]
    end
    App1 -->|scrape| Prom["Prometheus<br/>TSDB · PromQL · rules"]
    Exp -->|scrape| Prom
    Batch -->|push| PGW["Pushgateway"] -->|scrape| Prom
    App2 -->|OTLP| Col["OTel Collector"] -->|"OTLP or remote write"| Prom
    Prom -->|query| Graf["Grafana"]
    Prom -->|alerts| AM["Alertmanager<br/>group · inhibit · route"]
    Prom -->|remote write| LTS["Long-term store<br/>Mimir · Thanos · VictoriaMetrics"]
    LTS -->|query| Graf
    AM --> Notify["PagerDuty · Slack · email"]
```

## Metric Types

Every metrics system is built from a small vocabulary of measurement types. Choosing the wrong one is a common instrumentation bug: `rate()` over a value that legitimately falls reads every decrease as a restart.

| Prometheus type | OpenTelemetry instrument | Semantics | Aggregatable across instances | Example |
|-----------------|--------------------------|-----------|-------------------------------|---------|
| **Counter** | Counter, ObservableCounter | Monotonically increasing total; query its rate, not its value | Yes (sum of rates) | `http_requests_total` |
| **Gauge** | Gauge, UpDownCounter, ObservableGauge | Value that rises and falls, sampled instantaneously | Depends on meaning (sum, avg, max) | `queue_depth`, `memory_free_bytes` |
| **Histogram** | Histogram (explicit or exponential buckets) | Bucketed distribution; quantiles computed in the backend | Yes | `http_request_duration_seconds` |
| **Summary** | (none; legacy only) | Quantiles precomputed in the client | No | per-instance φ-quantiles |

### Counter

A **counter** only increases, and starts again from zero when the process restarts. Its absolute value is rarely useful. `http_requests_total` moving from 4,000,000 to 4,000,300 over five minutes means one request per second, and it is the rate that you graph and alert on. By convention counter names end in `_total`.

<figure class="fig">
<svg viewBox="0 0 720 318" role="img" aria-label="A counter that resets at a restart, and the smooth rate computed from it">
<text class="th" x="60" y="24">http_requests_total: raw counter</text>
<path class="axis" d="M60 150L690 150"/>
<text class="th" x="60" y="194">rate(http_requests_total[2m]): requests per second</text>
<path class="axis" d="M60 290L690 290"/>
<path class="grid" d="M60 150L690 150"/>
<text class="t2" x="52" y="154" text-anchor="end">0</text>
<path class="grid" d="M60 104.167L690 104.167"/>
<text class="t2" x="52" y="108.167" text-anchor="end">500</text>
<path class="grid" d="M60 58.3333L690 58.3333"/>
<text class="t2" x="52" y="62.3333" text-anchor="end">1000</text>
<path class="grid" d="M60 290L690 290"/>
<text class="t2" x="52" y="294" text-anchor="end">0</text>
<path class="grid" d="M60 267.143L690 267.143"/>
<text class="t2" x="52" y="271.143" text-anchor="end">2</text>
<path class="grid" d="M60 244.286L690 244.286"/>
<text class="t2" x="52" y="248.286" text-anchor="end">4</text>
<path class="grid" d="M60 221.429L690 221.429"/>
<text class="t2" x="52" y="225.429" text-anchor="end">6</text>
<path class="s1" d="M60.0 140.8L123.0 129.8L186.0 118.8L249.0 107.8L312.0 96.8L375.0 74.8"/>
<path class="s1" d="M438.0 123.6L501.0 90.6L564.0 68.6L627.0 57.6L690.0 46.6"/>
<path class="edge dash" d="M375 74.8333L438 123.6"/>
<circle class="f1" cx="60" cy="140.833" r="4"/>
<circle class="f1" cx="123" cy="129.833" r="4"/>
<circle class="f1" cx="186" cy="118.833" r="4"/>
<circle class="f1" cx="249" cy="107.833" r="4"/>
<circle class="f1" cx="312" cy="96.8333" r="4"/>
<circle class="f1" cx="375" cy="74.8333" r="4"/>
<circle class="f1" cx="438" cy="123.6" r="4"/>
<circle class="f1" cx="501" cy="90.6" r="4"/>
<circle class="f1" cx="564" cy="68.6" r="4"/>
<circle class="f1" cx="627" cy="57.6" r="4"/>
<circle class="f1" cx="690" cy="46.6" r="4"/>
<path class="s2" d="M186.0 267.1L249.0 267.1L312.0 267.1L375.0 255.7L438.0 239.7L501.0 228.3L564.0 232.9L627.0 255.7L690.0 267.1"/>
<circle class="f2" cx="186" cy="267.143" r="4"/>
<circle class="f2" cx="249" cy="267.143" r="4"/>
<circle class="f2" cx="312" cy="267.143" r="4"/>
<circle class="f2" cx="375" cy="255.714" r="4"/>
<circle class="f2" cx="438" cy="239.714" r="4"/>
<circle class="f2" cx="501" cy="228.286" r="4"/>
<circle class="f2" cx="564" cy="232.857" r="4"/>
<circle class="f2" cx="627" cy="255.714" r="4"/>
<circle class="f2" cx="690" cy="267.143" r="4"/>
<text class="t2" x="483" y="139.6">process restarts: counter falls to 0</text>
<text class="t2" x="60" y="308" text-anchor="middle">0 min</text>
<text class="t2" x="186" y="308" text-anchor="middle">2 min</text>
<text class="t2" x="312" y="308" text-anchor="middle">4 min</text>
<text class="t2" x="438" y="308" text-anchor="middle">6 min</text>
<text class="t2" x="564" y="308" text-anchor="middle">8 min</text>
<text class="t2" x="690" y="308" text-anchor="middle">10 min</text>
</svg>
<figcaption>Computed from one sample a minute. The raw counter hides the change in slope, and it drops when the process restarts between minutes 5 and 6. <code>rate()</code> treats any decrease as a reset and counts up from zero, so the restart does not appear as a negative spike. The requests between the last scrape and the crash are lost, so the peak reads 5.4 rather than 6.</figcaption>
</figure>

```python
from prometheus_client import Counter

requests_total = Counter(
    "http_requests_total", "Total HTTP requests",
    ["method", "route", "status"],
)
requests_total.labels("GET", "/orders/{id}", "200").inc()
```

### Gauge

A **gauge** is a snapshot of something that fluctuates: in-flight requests, queue depth, free disk bytes, pool connections in use. Aggregate it according to what it represents: summing free memory across nodes is sensible, summing temperatures is not. Useful PromQL functions for gauges are `avg_over_time`, `max_over_time`, `deriv()`, `delta()`, and `predict_linear()` (for example, "disk full within four hours").

```python
from prometheus_client import Gauge

inflight = Gauge("http_inflight_requests", "In-flight HTTP requests")
with inflight.track_inprogress():
    handle_request()
```

### Histogram

A **histogram** records a distribution, usually of latency or payload size. A *classic* histogram keeps a fixed set of **cumulative buckets** with upper bounds labeled `le` ("less than or equal"), plus a `_sum` and `_count`:

```
http_request_duration_seconds_bucket{le="0.1"}  9234
http_request_duration_seconds_bucket{le="0.25"} 9821
http_request_duration_seconds_bucket{le="0.5"}  9950
http_request_duration_seconds_bucket{le="1"}    9990
http_request_duration_seconds_bucket{le="2.5"}  9996
http_request_duration_seconds_bucket{le="+Inf"} 10000   # equals _count
http_request_duration_seconds_sum               612.4
http_request_duration_seconds_count             10000
```

Because bucket counts are plain counters, they can be added across instances. `histogram_quantile()` then finds the bucket that contains the wanted rank and interpolates inside it:

<figure class="fig">
<svg viewBox="0 0 720 302" role="img" aria-label="Cumulative bucket counts with linear interpolation of the p99 between the 0.25 and 0.5 second bounds">
<path class="grid" d="M70 227.778L670 227.778"/>
<text class="t2" x="62" y="231.778" text-anchor="end">9,200</text>
<path class="grid" d="M70 183.333L670 183.333"/>
<text class="t2" x="62" y="187.333" text-anchor="end">9,400</text>
<path class="grid" d="M70 138.889L670 138.889"/>
<text class="t2" x="62" y="142.889" text-anchor="end">9,600</text>
<path class="grid" d="M70 94.4444L670 94.4444"/>
<text class="t2" x="62" y="98.4444" text-anchor="end">9,800</text>
<path class="grid" d="M70 50L670 50"/>
<text class="t2" x="62" y="54" text-anchor="end">10,000</text>
<text class="t2" x="14" y="24">requests at or below</text>
<path class="axis" d="M70 250L670 250"/>
<path class="s1" d="M130.0 220.2L220.0 89.8L370.0 61.1L670.0 52.2"/>
<circle class="f1" cx="130" cy="220.222" r="5"/>
<circle class="f1" cx="220" cy="89.7778" r="5"/>
<circle class="f1" cx="370" cy="61.1111" r="5"/>
<circle class="f1" cx="670" cy="52.2222" r="5"/>
<path class="axis" d="M130 250L130 256"/>
<text class="t2" x="130" y="272" text-anchor="middle">0.1 s</text>
<path class="axis" d="M220 250L220 256"/>
<text class="t2" x="220" y="272" text-anchor="middle">0.25 s</text>
<path class="axis" d="M370 250L370 256"/>
<text class="t2" x="370" y="272" text-anchor="middle">0.5 s</text>
<path class="axis" d="M670 250L670 256"/>
<text class="t2" x="670" y="272" text-anchor="middle">1 s</text>
<path class="s2 dash" d="M70 72.2222L311.86 72.2222"/>
<path class="s2 dash" d="M311.86 72.2222L311.86 250"/>
<circle class="f2" cx="311.86" cy="72.2222" r="5"/>
<text class="t2" x="78" y="66.2222">rank 0.99 × 10,000 = 9,900</text>
<text class="th" x="319.86" y="226">estimate 0.403 s</text>
<text class="t2" x="140" y="224.222">9,234</text>
<text class="t2" x="230" y="105.778">9,821</text>
<text class="t2" x="374" y="81.1111">9,950</text>
<text class="t2" x="662" y="72.2222" text-anchor="end">9,990</text>
<text class="t2" x="370" y="292" text-anchor="middle">request duration (bucket bounds le)</text>
</svg>
<figcaption>What <code>histogram_quantile(0.99, …)</code> does with the counts above. Rank 9,900 falls in the bucket from 0.25 to 0.5 s, 79 observations into its 129, so the estimate is 0.25 + 0.25 × 79/129 = 0.403 s. The data only says that the true value lies somewhere between 0.25 and 0.5 s. The straight line is an assumption.</figcaption>
</figure>

Accuracy therefore depends on where the bounds sit, and bounds should straddle SLO thresholds. An SLO of "95% under 300 ms" needs a bound at exactly 0.3; the fraction of requests under the threshold is then an exact count, with no interpolation at all.

```python
from prometheus_client import Histogram

latency = Histogram(
    "http_request_duration_seconds", "HTTP request duration",
    ["method", "route"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.3, 0.5, 1, 2.5, 5, 10),
)
with latency.labels("GET", "/orders/{id}").time():
    handle_request()
```

### Native histograms

**Native histograms** (called *exponential histograms* in OpenTelemetry) replace hand-chosen buckets with buckets on an exponential scale whose resolution is set by a single *schema* parameter. Bucket bounds grow by a factor of $2^{2^{-s}}$ for schema $s$, so schema 3 gives eight buckets per doubling, each about 9% wider than the last. Only populated buckets are stored, and the whole distribution is one series rather than one per bucket.

| | Classic histogram | Native histogram |
|---|---|---|
| Bucket layout | Fixed at instrumentation time | Exponential, automatic; resolution adjustable |
| Series per label set | One per bucket, plus `_sum` and `_count` | One |
| Accuracy across wide ranges | Poor unless many buckets are configured | Bounded relative error at every scale |
| Merging different layouts | Not possible | Automatic (resolution reduced to the coarser schema) |
| Querying | `histogram_quantile(0.99, sum by (le) (rate(x_bucket[5m])))` | `histogram_quantile(0.99, sum(rate(x[5m])))`, with no `le` label |

Native histograms became stable in Prometheus 3.8. Ingestion is still opt-in in 3.x (`scrape_native_histograms` defaults to `false`, as of 3.17 in December 2026):

```yaml
global:
  scrape_native_histograms: true   # accept native histograms from targets

remote_write:
  - url: https://mimir.example.com/api/v1/push
    send_native_histograms: true
```

Client support varies by language: the Go and Java Prometheus clients and every OpenTelemetry SDK (via exponential histograms) can emit them. PromQL adds functions such as `histogram_count()`, `histogram_sum()`, `histogram_avg()`, and `histogram_fraction(0, 0.3, ...)`. The last one answers "what fraction of requests completed in under 300 ms", which is a latency SLI.

### Summary

A **summary** computes quantiles (for example 0.5, 0.9, 0.99) inside the client over a sliding window and exports finished numbers. They cannot be combined across instances, as the lab below shows, and the quantiles and window are fixed when the code is written. New instrumentation should use histograms. Summaries remain mainly in older libraries.

### Reading percentiles

The mean hides the tail. If 980 requests take 10 ms and 20 take 5 s, the mean is about 110 ms, a latency that no request had. The median is 10 ms and the p99 is 5 s. Two further properties of percentiles cause most of the mistakes made with them:

- **Fan-out moves the tail into the middle.** A request that waits for $n$ independent calls is slow if any one of them is, with probability $1 - (1-p)^n$. With 2% slow calls and a fan-out of 32, that is 48%.
- **Percentiles do not average.** The mean of eight servers' p99s is not the p99 of the fleet, and nothing computed from those eight numbers alone can recover it. Add the bucket counts first, then take the quantile.

{% include lab.html id="latency-percentiles" title="What a percentile hides" caption="On the left, raise the number of calls each request waits for and watch the orange curve leave the fast hump: users see the tail far more often than any one service does. On the right, one server of eight is degraded. The average of the p99s says 95 ms while one request in a hundred really takes more than 265 ms. Lower the slow share on server 8 toward 3% to see the error change sign." %}

### OpenTelemetry metrics

OpenTelemetry defines its own metrics API with the instruments listed above. The SDK aggregates measurements in-process and exports them periodically over OTLP; Prometheus-compatible backends then store them as the equivalent Prometheus types. Two differences from the Prometheus model matter in practice:

- **Temporality.** OTel supports *cumulative* sums (the Prometheus model: running totals since start) and *delta* sums (increments since the last export, preferred by some vendors). Prometheus expects cumulative data; delta streams need conversion, for example with the Collector's `deltatocumulative` processor.
- **Naming.** OTel semantic conventions use dotted names with units carried as metadata (`http.server.request.duration`, unit `s`). By default Prometheus translates this to `http_server_request_duration_seconds`; Prometheus 3 can also keep the original UTF-8 name.

```python
from opentelemetry import metrics
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter

reader = PeriodicExportingMetricReader(
    OTLPMetricExporter(endpoint="http://otel-collector:4318/v1/metrics"),
    export_interval_millis=15_000,
)
metrics.set_meter_provider(MeterProvider(
    resource=Resource.create({"service.name": "order-service"}),
    metric_readers=[reader],
))

meter = metrics.get_meter("order-service")
duration = meter.create_histogram(
    "http.server.request.duration", unit="s",
    description="Duration of HTTP server requests",
)
duration.record(0.042, {
    "http.request.method": "GET",
    "http.route": "/orders/{id}",          # route template, never the raw path
    "http.response.status_code": 200,
})
```

## Prometheus

**Prometheus** is a CNCF graduated project and the de-facto open-source metrics system: a single binary that discovers and scrapes targets, stores samples in a local time-series database (TSDB), evaluates recording and alerting rules, and answers PromQL queries. The **3.x** series began in November 2024 and had reached 3.17 by December 2026. Its principal changes from 2.x:

- **OTLP ingestion**, enabled with `--web.enable-otlp-receiver`, accepts OpenTelemetry metrics at `/api/v1/otlp/v1/metrics`.
- **UTF-8 metric and label names**, so OTel names such as `http.server.request.duration` can be stored unchanged. PromQL gains a quoted form: `{"http.server.request.duration", "http.route"="/orders/{id}"}`.
- **Remote Write 2.0**, which carries metadata, exemplars, and native histograms natively and interns repeated label strings to reduce bandwidth.
- **Left-open range selectors.** A sample exactly at the start of a `[5m]` window is no longer included, which can change results for queries whose window is a small multiple of the scrape interval.
- **Long-term support (LTS) releases** supported for a year, alongside minor releases every six weeks or so. The current LTS line is 3.13, supported until July 2027.

### Data model

A series is uniquely identified by a metric name plus a set of label key/value pairs:

```
http_requests_total{method="GET", route="/orders/{id}", status="200"}
```

Every distinct combination of label values is a separate series. The metric name is itself stored as a reserved label, `__name__`. Samples are `(millisecond timestamp, float64)` pairs, or histogram values for native histograms; there are no string samples. String information lives only in labels.

### Scraping and service discovery

Prometheus is **pull-based**: targets expose `/metrics` and Prometheus fetches it every `scrape_interval` (commonly 15–60 s). Pulling lets Prometheus control load and gives a free health signal: the synthetic `up` series is 1 when a scrape succeeded and 0 otherwise. Targets come from **service discovery** (Kubernetes, Consul, EC2, DNS, HTTP, file) so the target set follows autoscaling; **relabeling** filters and rewrites target labels before the scrape.

```yaml
# prometheus.yml
global:
  scrape_interval: 15s
  evaluation_interval: 15s          # how often rules run

scrape_configs:
  - job_name: api
    static_configs:
      - targets: ["api-1:8000", "api-2:8000"]

  - job_name: kubernetes-pods
    kubernetes_sd_configs:
      - role: pod
    relabel_configs:                # keep only pods that opt in via annotation
      - source_labels: [__meta_kubernetes_pod_annotation_prometheus_io_scrape]
        action: keep
        regex: "true"

rule_files:
  - "rules/*.yml"

alerting:
  alertmanagers:
    - static_configs:
        - targets: ["alertmanager:9093"]
```

On Kubernetes, the Prometheus Operator's `ServiceMonitor` and `PodMonitor` custom resources are the more common way to declare scrape targets than raw `kubernetes_sd_configs`.

Short-lived batch jobs finish before they can be scraped, so they push final results to a **Pushgateway**, which Prometheus then scrapes. The Pushgateway is intended only for service-level batch jobs; using it for long-running services loses the `up` signal and leaves stale series behind after instances disappear.

### PromQL

**PromQL** is Prometheus's functional query language. Selectors return an **instant vector** (one sample per series at the evaluation time) or, with a duration suffix such as `[5m]`, a **range vector** (all samples in the window), which functions like `rate()` reduce back to an instant vector.

```promql
# Per-second request rate over 5 minutes, handling counter resets
rate(http_requests_total[5m])

# Aggregate away instance labels: request rate per route
sum by (route) (rate(http_requests_total[5m]))

# Error ratio per route
  sum by (route) (rate(http_requests_total{status=~"5.."}[5m]))
/ sum by (route) (rate(http_requests_total[5m]))

# Fleet-wide p99 from classic histogram buckets
histogram_quantile(0.99,
  sum by (route, le) (rate(http_request_duration_seconds_bucket[5m])))

# Disk predicted to fill within 4 hours, based on the last hour's trend
predict_linear(node_filesystem_avail_bytes[1h], 4 * 3600) < 0
```

| Function | Input | Use |
|----------|-------|-----|
| `rate()` | Counter | Average per-second increase over the window; the default for graphs and alerts |
| `irate()` | Counter | Rate from the last two samples; reacts instantly but is noisy. Use it for graphs, not alerts |
| `increase()` | Counter | Total increase over the window (`rate × window`) |
| `delta()`, `deriv()` | Gauge | Change, or least-squares slope, over the window |
| `*_over_time()` | Gauge | `avg`, `max`, `min`, `quantile` of samples in a window |
| `predict_linear()` | Gauge | Linear extrapolation for capacity alerts |

The range should span at least four scrape intervals so `rate()` always has enough samples; in Grafana, `$__rate_interval` computes this automatically.

**Recording rules** precompute expensive expressions on every evaluation cycle and store the result as a new series, so dashboards and alerts read a cheap aggregate instead of rescanning raw samples. By convention their names follow `level:metric:operations`:

```yaml
groups:
  - name: api-aggregations
    rules:
      - record: job_route:http_requests:rate5m
        expr: sum by (job, route) (rate(http_requests_total[5m]))
      - record: job:http_request_duration_seconds:p99_5m
        expr: |
          histogram_quantile(0.99,
            sum by (job, le) (rate(http_request_duration_seconds_bucket[5m])))
```

### Exemplars

Metrics are aggregate: a p99 spike shows the symptom but not which request caused it. An **exemplar** is a `trace_id` (and optional labels) attached to an individual histogram or counter observation. Grafana plots exemplars as points on the graph, and selecting one opens the corresponding trace in Tempo or Jaeger. In the OpenMetrics text format an exemplar follows the sample after a `#`:

```
http_request_duration_seconds_bucket{le="2.5"} 9996 # {trace_id="4bf92f3577b34da6a3ce929d0e0e4736"} 2.31 1758540000.123
```

Prometheus stores exemplars when started with `--enable-feature=exemplar-storage`; OpenTelemetry SDKs attach exemplars from the active span automatically when sampling allows. See [Distributed Tracing](tracing.html) for the trace side of the pivot.

## Grafana Dashboards

**Grafana** is the usual visualization layer. It queries many data sources (Prometheus and compatible stores, Loki, Tempo, SQL databases, cloud monitoring APIs) and renders time-series graphs, stat panels, heatmaps, and tables.

Principles for dashboards that help during an incident:

- **Follow the signal hierarchy.** SLO status and a RED summary of the whole service at the top, per-route breakdowns below, then USE panels for resources, then dependencies.
- **Use template variables** (`$service`, `$route`, `$instance`) so that one dashboard serves every service.
- **Use heatmaps for latency.** A heatmap of histogram buckets over time shows bimodal distributions and gradual drift that a single p99 line hides.
- **Annotate deploys and feature-flag changes**, so that regressions line up visibly with their cause.
- **Enable exemplars** on latency panels, so that a spike is one click from a trace.
- **Manage dashboards as code** (file provisioning, the Terraform provider, or the Grafana Foundation SDK) so that they are versioned and reviewed.

A minimal RED panel set:

```promql
# Rate
sum by (route) (rate(http_requests_total[$__rate_interval]))

# Error ratio
  sum by (route) (rate(http_requests_total{status=~"5.."}[$__rate_interval]))
/ sum by (route) (rate(http_requests_total[$__rate_interval]))

# Latency percentiles (one query per quantile, overlaid)
histogram_quantile(0.50, sum by (route, le) (rate(http_request_duration_seconds_bucket[$__rate_interval])))
histogram_quantile(0.99, sum by (route, le) (rate(http_request_duration_seconds_bucket[$__rate_interval])))
```

## The RED and USE Methods

Two complementary checklists answer "what should be measured?": RED for the *workload* a service handles, USE for the *resources* it consumes. Google's four golden signals combine the two.

| Method | Applies to | Signals | Answers |
|--------|------------|---------|---------|
| **RED** (Tom Wilkie) | Request-driven services: APIs, RPC handlers, queue consumers | Rate, Errors, Duration | Is the service healthy from the caller's point of view? |
| **USE** (Brendan Gregg) | Resources: CPU, memory, disks, NICs, pools, queues | Utilization, Saturation, Errors | Which resource is the bottleneck? |
| **Golden signals** (Google SRE) | Any user-facing system | Latency, Traffic, Errors, Saturation | Both of the above, in one view |

### RED

For every endpoint, record the request **R**ate, the **E**rror rate (or ratio), and the **D**uration distribution. RED describes what users experience and maps directly onto a counter plus a histogram. The middleware below (aiohttp) emits all three:

```python
import time
from aiohttp import web
from prometheus_client import Counter, Histogram, Gauge

request_count = Counter(
    "http_requests_total", "Total HTTP requests",
    ["method", "route", "status"],
)
request_duration = Histogram(
    "http_request_duration_seconds", "HTTP request duration",
    ["method", "route"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.3, 0.5, 1, 2.5, 5),
)
inflight = Gauge("http_inflight_requests", "In-flight HTTP requests")


@web.middleware
async def metrics_middleware(request, handler):
    start = time.perf_counter()
    inflight.inc()
    status = "5xx"                    # so that an unhandled exception is counted
    try:
        response = await handler(request)
        status = f"{response.status // 100}xx"
        return response
    except web.HTTPException as exc:  # aiohttp raises redirects and 4xx responses
        status = f"{exc.status // 100}xx"
        raise
    finally:
        # Route TEMPLATE (/orders/{id}), never the raw path, to bound cardinality
        resource = request.match_info.route.resource      # None when nothing matched
        route = resource.canonical if resource else "unmatched"
        request_count.labels(request.method, route, status).inc()
        request_duration.labels(request.method, route).observe(time.perf_counter() - start)
        inflight.dec()
```

### USE

For every resource, track **U**tilization (fraction of time busy, or of capacity in use), **S**aturation (work queued waiting for the resource), and **E**rrors. RED says *the service is slow*; USE says *which exhausted resource* makes it slow.

| Resource | Utilization | Saturation | Errors |
|----------|-------------|------------|--------|
| CPU | % busy | run-queue length; PSI `cpu some` | — |
| Memory | % used | swapping, PSI `memory`, OOM kills | allocation failures |
| Disk | % time busy | I/O queue depth, PSI `io` | I/O errors |
| Network | bytes/s ÷ link capacity | drops, retransmits, socket backlog | NIC errors |
| Connection pool | in use ÷ size | callers waiting on checkout | checkout timeouts |

On Linux, **pressure stall information** (PSI, `/proc/pressure/*`, exported by node_exporter and cAdvisor) measures saturation directly as the share of time tasks were stalled waiting for CPU, memory, or I/O, and is often a better saturation signal than utilization.

Saturation is the most predictive of the three because queueing delay grows non-linearly with utilization. In the M/M/1 queueing model, mean response time $T$ depends on service time $T_s$ and utilization $\rho$ as

$$
T = \frac{T_s}{1 - \rho}
$$

<figure class="fig">
<svg viewBox="0 0 720 292" role="img" aria-label="Response time relative to service time against utilization for an M/M/1 queue, rising steeply above 80 percent">
<path class="grid" d="M64 240L664 240"/>
<text class="t2" x="56" y="244" text-anchor="end">0×</text>
<path class="grid" d="M64 190L664 190"/>
<text class="t2" x="56" y="194" text-anchor="end">5×</text>
<path class="grid" d="M64 140L664 140"/>
<text class="t2" x="56" y="144" text-anchor="end">10×</text>
<path class="grid" d="M64 90L664 90"/>
<text class="t2" x="56" y="94" text-anchor="end">15×</text>
<path class="grid" d="M64 40L664 40"/>
<text class="t2" x="56" y="44" text-anchor="end">20×</text>
<text class="t2" x="64" y="260" text-anchor="middle">0%</text>
<text class="t2" x="184" y="260" text-anchor="middle">20%</text>
<text class="t2" x="304" y="260" text-anchor="middle">40%</text>
<text class="t2" x="424" y="260" text-anchor="middle">60%</text>
<text class="t2" x="544" y="260" text-anchor="middle">80%</text>
<text class="t2" x="664" y="260" text-anchor="middle">100%</text>
<path class="axis" d="M64 240L664 240"/>
<text class="t2" x="64" y="24">response time ÷ service time</text>
<text class="t2" x="364" y="282" text-anchor="middle">utilization</text>
<path class="s1" d="M64.0 230.0L65.5 230.0L67.0 229.9L68.5 229.9L70.0 229.9L71.5 229.9L73.0 229.8L74.5 229.8L76.0 229.8L77.5 229.8L79.0 229.7L80.5 229.7L82.0 229.7L83.5 229.7L85.0 229.6L86.5 229.6L88.0 229.6L89.5 229.6L91.0 229.5L92.5 229.5L94.0 229.5L95.5 229.4L97.0 229.4L98.5 229.4L100.0 229.4L101.5 229.3L103.0 229.3L104.5 229.3L106.0 229.2L107.5 229.2L109.0 229.2L110.5 229.2L112.0 229.1L113.5 229.1L115.0 229.1L116.5 229.0L118.0 229.0L119.5 229.0L121.0 229.0L122.5 228.9L124.0 228.9L125.5 228.9L127.0 228.8L128.5 228.8L130.0 228.8L131.5 228.7L133.0 228.7L134.5 228.7L136.0 228.6L137.5 228.6L139.0 228.6L140.5 228.5L142.0 228.5L143.5 228.5L145.0 228.4L146.5 228.4L148.0 228.4L149.5 228.3L151.0 228.3L152.5 228.3L154.0 228.2L155.5 228.2L157.0 228.2L158.5 228.1L160.0 228.1L161.5 228.1L163.0 228.0L164.5 228.0L166.0 228.0L167.5 227.9L169.0 227.9L170.5 227.8L172.0 227.8L173.5 227.8L175.0 227.7L176.5 227.7L178.0 227.7L179.5 227.6L181.0 227.6L182.5 227.5L184.0 227.5L185.5 227.5L187.0 227.4L188.5 227.4L190.0 227.3L191.5 227.3L193.0 227.3L194.5 227.2L196.0 227.2L197.5 227.1L199.0 227.1L200.5 227.1L202.0 227.0L203.5 227.0L205.0 226.9L206.5 226.9L208.0 226.8L209.5 226.8L211.0 226.8L212.5 226.7L214.0 226.7L215.5 226.6L217.0 226.6L218.5 226.5L220.0 226.5L221.5 226.4L223.0 226.4L224.5 226.3L226.0 226.3L227.5 226.3L229.0 226.2L230.5 226.2L232.0 226.1L233.5 226.1L235.0 226.0L236.5 226.0L238.0 225.9L239.5 225.9L241.0 225.8L242.5 225.8L244.0 225.7L245.5 225.7L247.0 225.6L248.5 225.6L250.0 225.5L251.5 225.5L253.0 225.4L254.5 225.3L256.0 225.3L257.5 225.2L259.0 225.2L260.5 225.1L262.0 225.1L263.5 225.0L265.0 225.0L266.5 224.9L268.0 224.8L269.5 224.8L271.0 224.7L272.5 224.7L274.0 224.6L275.5 224.6L277.0 224.5L278.5 224.4L280.0 224.4L281.5 224.3L283.0 224.3L284.5 224.2L286.0 224.1L287.5 224.1L289.0 224.0L290.5 223.9L292.0 223.9L293.5 223.8L295.0 223.7L296.5 223.7L298.0 223.6L299.5 223.5L301.0 223.5L302.5 223.4L304.0 223.3L305.5 223.3L307.0 223.2L308.5 223.1L310.0 223.1L311.5 223.0L313.0 222.9L314.5 222.8L316.0 222.8L317.5 222.7L319.0 222.6L320.5 222.5L322.0 222.5L323.5 222.4L325.0 222.3L326.5 222.2L328.0 222.1L329.5 222.1L331.0 222.0L332.5 221.9L334.0 221.8L335.5 221.7L337.0 221.7L338.5 221.6L340.0 221.5L341.5 221.4L343.0 221.3L344.5 221.2L346.0 221.1L347.5 221.0L349.0 221.0L350.5 220.9L352.0 220.8L353.5 220.7L355.0 220.6L356.5 220.5L358.0 220.4L359.5 220.3L361.0 220.2L362.5 220.1L364.0 220.0L365.5 219.9L367.0 219.8L368.5 219.7L370.0 219.6L371.5 219.5L373.0 219.4L374.5 219.3L376.0 219.2L377.5 219.1L379.0 218.9L380.5 218.8L382.0 218.7L383.5 218.6L385.0 218.5L386.5 218.4L388.0 218.3L389.5 218.1L391.0 218.0L392.5 217.9L394.0 217.8L395.5 217.7L397.0 217.5L398.5 217.4L400.0 217.3L401.5 217.1L403.0 217.0L404.5 216.9L406.0 216.7L407.5 216.6L409.0 216.5L410.5 216.3L412.0 216.2L413.5 216.0L415.0 215.9L416.5 215.8L418.0 215.6L419.5 215.5L421.0 215.3L422.5 215.2L424.0 215.0L425.5 214.8L427.0 214.7L428.5 214.5L430.0 214.4L431.5 214.2L433.0 214.0L434.5 213.9L436.0 213.7L437.5 213.5L439.0 213.3L440.5 213.2L442.0 213.0L443.5 212.8L445.0 212.6L446.5 212.4L448.0 212.2L449.5 212.0L451.0 211.8L452.5 211.6L454.0 211.4L455.5 211.2L457.0 211.0L458.5 210.8L460.0 210.6L461.5 210.4L463.0 210.1L464.5 209.9L466.0 209.7L467.5 209.5L469.0 209.2L470.5 209.0L472.0 208.8L473.5 208.5L475.0 208.3L476.5 208.0L478.0 207.7L479.5 207.5L481.0 207.2L482.5 206.9L484.0 206.7L485.5 206.4L487.0 206.1L488.5 205.8L490.0 205.5L491.5 205.2L493.0 204.9L494.5 204.6L496.0 204.3L497.5 204.0L499.0 203.6L500.5 203.3L502.0 203.0L503.5 202.6L505.0 202.3L506.5 201.9L508.0 201.5L509.5 201.2L511.0 200.8L512.5 200.4L514.0 200.0L515.5 199.6L517.0 199.2L518.5 198.8L520.0 198.3L521.5 197.9L523.0 197.4L524.5 197.0L526.0 196.5L527.5 196.0L529.0 195.6L530.5 195.1L532.0 194.5L533.5 194.0L535.0 193.5L536.5 192.9L538.0 192.4L539.5 191.8L541.0 191.2L542.5 190.6L544.0 190.0L545.5 189.4L547.0 188.7L548.5 188.1L550.0 187.4L551.5 186.7L553.0 185.9L554.5 185.2L556.0 184.4L557.5 183.7L559.0 182.9L560.5 182.0L562.0 181.2L563.5 180.3L565.0 179.4L566.5 178.5L568.0 177.5L569.5 176.5L571.0 175.5L572.5 174.4L574.0 173.3L575.5 172.2L577.0 171.0L578.5 169.8L580.0 168.6L581.5 167.3L583.0 165.9L584.5 164.5L586.0 163.1L587.5 161.6L589.0 160.0L590.5 158.4L592.0 156.7L593.5 154.9L595.0 153.0L596.5 151.1L598.0 149.1L599.5 147.0L601.0 144.8L602.5 142.4L604.0 140.0L605.5 137.4L607.0 134.7L608.5 131.9L610.0 128.9L611.5 125.7L613.0 122.4L614.5 118.8L616.0 115.0L617.5 111.0L619.0 106.7L620.5 102.1L622.0 97.1L623.5 91.9L625.0 86.2L626.5 80.0L628.0 73.3L629.5 66.1L631.0 58.2L632.5 49.5L634.0 40.0"/>
<circle class="f1" cx="364" cy="220" r="5"/>
<text class="th" x="354" y="214" text-anchor="end">50%: 2×</text>
<circle class="f1" cx="544" cy="190" r="5"/>
<text class="th" x="534" y="184" text-anchor="end">80%: 5×</text>
<circle class="f1" cx="604" cy="140" r="5"/>
<text class="th" x="594" y="134" text-anchor="end">90%: 10×</text>
<circle class="f1" cx="634" cy="40" r="5"/>
<text class="th" x="624" y="34" text-anchor="end">95%: 20×</text>
</svg>
<figcaption>The M/M/1 curve. Going from 50% to 80% busy costs three service times. Going from 80% to 95% costs fifteen. Real systems with several servers or steadier arrivals bend later, but they bend the same way.</figcaption>
</figure>

A resource that looks only 80% busy is already adding four service times of queueing to every request. The [networking pages](../technology/networking/performance-and-security.html) have an interactive queue in which you can vary the burstiness of arrivals as well.

## Alerting with Alertmanager

Prometheus evaluates **alerting rules** every `evaluation_interval`. An alert whose expression returns results enters the *pending* state and becomes *firing* only once the condition has held for the rule's `for` duration; `keep_firing_for` optionally holds it in the firing state after the condition clears, to damp flapping. Firing alerts are sent to **Alertmanager**, which handles everything after that: grouping, deduplication, inhibition, silencing, and routing to receivers.

```mermaid
stateDiagram-v2
    [*] --> Inactive
    Inactive --> Pending: expression returns results
    Pending --> Inactive: condition clears before "for"
    Pending --> Firing: condition held for "for"
    Firing --> Firing: still true
    Firing --> Resolved: condition clears (after keep_firing_for)
    Resolved --> Inactive
```

```yaml
# rules/alerts.yml, evaluated by Prometheus
groups:
  - name: api-availability
    rules:
      - alert: HighErrorRate
        expr: |
            sum by (job) (rate(http_requests_total{status=~"5.."}[5m]))
          / sum by (job) (rate(http_requests_total[5m])) > 0.05
        for: 10m
        keep_firing_for: 5m
        labels:
          severity: page
        annotations:
          summary: "5xx ratio above 5% on {% raw %}{{ $labels.job }}{% endraw %}"
          runbook_url: "https://runbooks.example.com/high-error-rate"
```

```yaml
# alertmanager.yml
route:
  receiver: slack-default
  group_by: ["alertname", "job"]     # one notification per group
  group_wait: 30s                    # batch alerts that fire together
  group_interval: 5m
  repeat_interval: 4h
  routes:
    - matchers: ['severity="page"']
      receiver: pagerduty
inhibit_rules:                       # suppress symptoms when the cause is firing
  - source_matchers: ['alertname="NodeDown"']
    target_matchers: ['severity="warning"']
    equal: ["instance"]
receivers:
  - name: slack-default
    slack_configs:
      - channel: "#alerts"
        api_url: "https://hooks.slack.com/services/..."
  - name: pagerduty
    pagerduty_configs:
      - routing_key: "<events-api-v2-integration-key>"
```

| Concept | Effect |
|---------|--------|
| **Grouping** | Collapses related alerts (every node in a failed rack) into one notification |
| **Deduplication** | Identical alerts from HA Prometheus replicas produce one notification |
| **Inhibition** | Suppresses lower-priority alerts while a causal alert fires |
| **Silences** | Mute matching alerts for a period, e.g. planned maintenance |

Good alerting practice: page only on **symptoms** users would notice (SLO burn, not CPU), attach a runbook to every paging alert, route cause-level and capacity alerts to tickets, and review alerts that fired without requiring action.

### Burn-rate alerting

Alerting directly on "availability below the SLO" is both too noisy (brief blips) and too slow (a gradual bleed exhausts the budget unnoticed). The approach from Google's *SRE Workbook* alerts on the **burn rate**: the observed error ratio divided by the error ratio the SLO permits.

$$
\text{burn rate} = \frac{\text{error ratio over window}}{1 - \text{SLO}}
$$

A burn rate of 1 spends exactly the whole budget over the SLO period. A burn rate $b$ sustained for a time $t$ consumes a fraction $b \, t / P$ of the budget for a period $P$. Over 30 days (720 hours), a burn rate of 14.4 for one hour uses $14.4 / 720 = 2\%$ of it.

**Multi-window, multi-burn-rate** alerts pair a long window, which establishes that a significant part of the budget has gone, with a short window one-twelfth as long, which confirms that the problem is still happening. The standard parameters for a 30-day SLO:

| Severity | Budget consumed | Long window | Short window | Burn rate |
|----------|-----------------|-------------|--------------|-----------|
| Page | 2% | 1 h | 5 min | 14.4 |
| Page | 5% | 6 h | 30 min | 6 |
| Ticket | 10% | 3 days | 6 h | 1 |

The scheme reacts in proportion to severity. With a 99.9% SLO, a total outage has a burn rate of 1,000, so the one-hour window crosses 14.4 after $60 \times 14.4 / 1000 = 0.86$ minutes, about 52 seconds. An incident that fails 2% of requests has a burn rate of 20 and pages after 43 minutes. One that fails 0.3% has a burn rate of 3 and never pages. It opens a ticket after a day.

{% include lab.html id="error-budget" title="Burn rates and what they trigger" caption="The default is a two-hour incident failing 2% of requests against a 99.9% SLO. Drop the failure rate to about 1%: only the slower page can fire, and only if the incident lasts long enough. Turn off the short window and look at how long the page stays on after the incident is over. Constant traffic and an otherwise error-free service are assumed." %}

```promql
# Fast-burn page for a 99.9% SLO (budget 0.001)
(
    sum(rate(http_requests_total{status=~"5.."}[1h]))
  / sum(rate(http_requests_total[1h]))             > (14.4 * 0.001)
)
and
(
    sum(rate(http_requests_total{status=~"5.."}[5m]))
  / sum(rate(http_requests_total[5m]))             > (14.4 * 0.001)
)
```

Low-traffic services need care: at ten requests an hour, one failure is a burn rate of 100 against a 99.9% SLO. Lengthen the windows, add synthetic traffic, or require a minimum number of failures.

In practice the error ratios for each window are precomputed as recording rules, and generators such as Sloth or Pyrra produce the complete rule set from a short SLO definition. For latency SLOs, the "bad events" are requests above the threshold, computed from the histogram bucket at the threshold (or with `histogram_fraction` on a native histogram).

## Cardinality Pitfalls

The most expensive mistake in metrics is **cardinality explosion**. Every unique combination of label values is a separate series with its own index entry and in-memory chunk, and total cardinality is the *product* of each label's distinct values. A metric labeled with `method` (5) × `route` (40) × `status` (6) yields 1,200 series; adding `user_id` with a million users yields over a billion. That is enough to exhaust the memory of the server, or the budget for a hosted backend that bills per active series. Histograms multiply this again: each classic histogram stores one series per bucket, so 1,200 label sets with twelve buckets are about 18,000 series.

Values that must not become labels:

- User, session, request, or trace IDs (put these in traces, logs, or exemplars).
- Raw URLs or paths containing IDs (`/orders/8a3f...`); use the route template (`/orders/{id}`).
- Email addresses, client IP addresses, raw error messages, timestamps, or anything unbounded.

Guidance:

- **Keep labels enumerable**: method, route template, status class, region, environment.
- **Audit regularly.** `prometheus_tsdb_head_series` reports active series; `topk(20, count by (__name__) ({__name__=~".+"}))` finds the worst metrics; the Prometheus UI's TSDB status page lists the highest-cardinality labels. Alert on unexpected series growth.
- **Limit at ingestion.** Per-scrape `sample_limit` and `label_value_length_limit` protect Prometheus from a misbehaving target; hosted backends enforce per-tenant series limits.
- **Drop at scrape time** with `metric_relabel_configs` when a library emits a label or metric you cannot change at the source:

```yaml
metric_relabel_configs:
  - action: labeldrop              # remove a runaway label from every series
    regex: user_id
  - action: drop                   # discard an unwanted metric entirely
    source_labels: [__name__]
    regex: "grpc_server_handling_seconds_bucket"
```

Dropping a label can make previously distinct series collide; drop only labels whose removal leaves series unique, or aggregate with a recording rule instead.

## Long-Term Storage

A single Prometheus server stores data on local disk with no clustering and bounded retention (15 days by default). That suits recent operational queries but not capacity planning, year-over-year comparison, or a global view across many clusters. Several systems extend Prometheus into a horizontally scalable, highly available, long-term store; all accept `remote_write` and answer PromQL, so instrumentation, dashboards, and alert rules carry over unchanged.

| | Thanos | Cortex | Grafana Mimir | VictoriaMetrics |
|---|---|---|---|---|
| Origin / status | Improbable; CNCF incubating | Weaveworks; CNCF incubating | Grafana Labs fork of Cortex (2022); AGPLv3 | VictoriaMetrics Inc.; Apache 2.0 (cluster version open source) |
| Ingest model | Sidecar uploads Prometheus blocks, or Receive component for `remote_write` | `remote_write` to sharded ingesters | `remote_write` to sharded ingesters; optional Kafka-based ingest storage | `remote_write`, many push formats, or its own scraper (vmagent) |
| Storage | Object storage (S3, GCS, Azure) | Object storage | Object storage | Local disks with its own compressed format |
| Multi-tenancy | Limited | First-class | First-class | Cluster version |
| Typical fit | Adding global query and retention to an existing Prometheus fleet | Existing multi-tenant deployments | New large-scale, multi-tenant platforms | High ingest per core, low operational footprint |

- **Thanos** leaves each Prometheus in place and attaches a **sidecar** that uploads completed TSDB blocks to object storage. A **Querier** fans a PromQL query out to sidecars and a **Store Gateway** (historical blocks) and deduplicates samples from HA replica pairs; a **Compactor** compacts and downsamples old blocks for fast long-range queries.
- **Cortex** receives `remote_write` into a horizontally sharded set of microservices (distributors, ingesters, queriers, compactors) backed by object storage, with strict tenant isolation.
- **Mimir** re-engineered the Cortex codebase for higher scale and simpler operation; the 3.x series adds its own query engine and an ingest-storage architecture that decouples the write and read paths through a Kafka-compatible log.
- **VictoriaMetrics** is a separate implementation with a PromQL-compatible dialect (MetricsQL), known for high compression and low resource use.

```yaml
# Keep local TSDB for recent data and ship every sample to a remote store
remote_write:
  - url: "https://mimir.example.com/api/v1/push"
    send_native_histograms: true
    queue_config:
      max_samples_per_send: 2000
      capacity: 10000
```

When Prometheus is used purely as a forwarder, **agent mode** (`--agent`) disables local querying and rules and keeps only a write-ahead log, reducing its footprint. The OpenTelemetry Collector and Grafana Alloy fill the same role for OTLP pipelines.

## See Also

- [Observability overview](./): how metrics relate to logs and traces, and what an SLO is
- [Distributed Tracing](tracing.html): the other side of the exemplar link
- [Distributed Systems: Observability](../distributed-systems/observability.html): SLOs across chains of dependencies
- [AWS Monitoring](../technology/aws/monitoring.html): CloudWatch metrics and alarms, Amazon Managed Service for Prometheus
- [Kubernetes Operations](../technology/kubernetes/operations.html): cluster metrics, probes and the Prometheus Operator in context
- [Advanced Testing](../testing/advanced-testing.html#load-and-performance-testing): measuring latency under load without fooling yourself

### References

- [Prometheus documentation](https://prometheus.io/docs/) and [native histograms specification](https://prometheus.io/docs/specs/native_histograms/)
- [Using Prometheus as an OpenTelemetry backend](https://prometheus.io/docs/guides/opentelemetry/)
- [OpenTelemetry metrics data model](https://opentelemetry.io/docs/specs/otel/metrics/data-model/)
- Google, *The Site Reliability Workbook*, chapter "Alerting on SLOs": [sre.google/workbook/alerting-on-slos](https://sre.google/workbook/alerting-on-slos/)
- Brendan Gregg, "The USE Method": [brendangregg.com/usemethod.html](https://www.brendangregg.com/usemethod.html)
