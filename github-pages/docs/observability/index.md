---
layout: docs
title: Observability
permalink: /docs/observability/
description: "Metrics, logs, traces and profiles: what each one can tell you about a running system, how they connect, and how SLOs turn them into decisions."
---

**Observability** is the degree to which you can work out what is happening inside a running system from the telemetry it already emits, without shipping new code to ask a new question. Four kinds of telemetry do most of the work, and their value comes from being able to move between them.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 432" role="img" aria-label="One incident seen through four signals: a metric spike, the trace behind an exemplar, the logs of its slow span, and a profile of the blocking process">
<defs><marker id="qs-ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<rect class="box" x="10" y="10" width="330" height="190" rx="5"/>
<text class="th" x="24" y="34">1  Metric: how much, how often</text>
<rect class="box" x="380" y="10" width="330" height="190" rx="5"/>
<text class="th" x="394" y="34">2  Trace: where the time went</text>
<rect class="box" x="10" y="232" width="330" height="190" rx="5"/>
<text class="th" x="24" y="256">4  Profile: which code</text>
<rect class="box" x="380" y="232" width="330" height="190" rx="5"/>
<text class="th" x="394" y="256">3  Logs: what exactly happened</text>
<path class="axis" d="M56 58L56 178"/>
<path class="axis" d="M56 178L322 178"/>
<text class="t2" x="50" y="182" text-anchor="end">0</text>
<text class="t2" x="50" y="122" text-anchor="end">500</text>
<text class="t2" x="50" y="62" text-anchor="end">1000</text>
<text class="t2" x="62" y="54">p99 of GET /checkout, ms</text>
<path class="s1" d="M56.0 157.8L60.4 158.5L64.8 156.9L69.2 158.2L73.6 158.7L78.0 156.9L82.4 154.2L86.8 154.8L91.2 155.0L95.6 157.9L100.0 156.2L104.4 157.6L108.8 158.1L113.2 158.5L117.6 157.9L122.0 154.1L126.4 154.7L130.8 154.8L135.2 154.8L139.6 158.0L144.0 157.4L148.4 155.7L152.8 155.2L157.2 154.5L161.6 154.4L166.0 158.6L170.4 155.8L174.8 155.5L179.2 156.4L183.6 158.1L188.0 156.5L192.4 158.6L196.8 154.1L201.2 154.5L205.6 156.1L210.0 157.5L214.4 154.2L218.8 156.0L223.2 154.4L227.6 127.4L232.0 111.9L236.4 101.5L240.8 93.6L245.2 90.0L249.6 88.7L254.0 86.1L258.4 82.3L262.8 85.7L267.2 85.2L271.6 81.8L276.0 83.5L280.4 82.0L284.8 82.3L289.2 82.9L293.6 79.4L298.0 83.6L302.4 82.5L306.8 83.6L311.2 81.3L315.6 83.2L320.0 82.8"/>
<circle class="f2" cx="284.8" cy="68.2801" r="5"/>
<text class="t2" x="272.8" y="72.2801" text-anchor="end">exemplar</text>
<text class="t2" x="196" y="194" text-anchor="middle">60 minutes</text>
<path class="edge" d="M291.8 68.3C330 60 350 90 377 90" marker-end="url(#qs-ar)"/>
<text class="t2" x="394" y="66">frontend</text>
<rect class="w1" x="470" y="54" width="217.3" height="16" rx="2"/>
<text class="t2" x="578.65" y="67" text-anchor="middle">820 ms</text>
<text class="t2" x="394" y="91">auth</text>
<rect class="w1" x="471.06" y="79" width="4.77" height="16" rx="2"/>
<text class="t2" x="481.83" y="92">18 ms</text>
<text class="t2" x="394" y="116">cart</text>
<rect class="w1" x="476.89" y="104" width="25.175" height="16" rx="2"/>
<text class="t2" x="508.065" y="117">95 ms</text>
<text class="t2" x="394" y="141">payment</text>
<rect class="w2" x="503.39" y="129" width="182.32" height="16" rx="2"/>
<text class="t2" x="594.55" y="142" text-anchor="middle">688 ms</text>
<text class="t2" x="394" y="166">db UPDATE</text>
<rect class="w2" x="504.98" y="154" width="178.08" height="16" rx="2"/>
<text class="t2" x="594.02" y="167" text-anchor="middle">672 ms</text>
<text class="t2" x="394" y="190">trace_id 4bf92f35… on every span</text>
<path class="edge" d="M640 200V229" marker-end="url(#qs-ar)"/>
<text class="t2" x="632" y="219" text-anchor="end">trace_id</text>
<text class="tm" x="394" y="284">14:02:11.418 WARN  lock wait 650 ms</text>
<text class="tm" x="394" y="306">  table=stock  blocker=pid 4127</text>
<text class="tm" x="394" y="328">14:02:11.442 INFO  charge ok</text>
<text class="tm" x="394" y="350">  order_id=12345  attempt=1</text>
<text class="t2" x="394" y="392">filtered by trace_id and span_id</text>
<path class="edge" d="M377 330H343" marker-end="url(#qs-ar)"/>
<rect class="w1" x="24" y="372" width="300" height="24" rx="2"/>
<text class="t2" x="174" y="388" text-anchor="middle">request loop</text>
<rect class="w2" x="24" y="346" width="214" height="24" rx="2"/>
<text class="t2" x="131" y="362" text-anchor="middle">reprice_all()</text>
<rect class="w1" x="240" y="346" width="84" height="24" rx="2"/>
<text class="t2" x="282" y="362" text-anchor="middle">json</text>
<rect class="w2" x="24" y="320" width="150" height="24" rx="2"/>
<text class="t2" x="99" y="336" text-anchor="middle">sku_lookup()</text>
<rect class="w2" x="24" y="294" width="118" height="24" rx="2"/>
<text class="t2" x="83" y="310" text-anchor="middle">str.lower</text>
<text class="t2" x="24" y="274">CPU time of pid 4127 while it holds the lock</text>
</svg>
<figcaption>One incident, followed clockwise. The metric shows that p99 jumped and when. Its exemplar opens one slow request, whose time is almost all in a single database call. The logs for that span say it waited on a row lock and name the process holding it. A profile of that process shows what it was doing. Each step works only because the signals share identifiers. Illustrative values.</figcaption>
</figure>

## Definition

The term comes from control theory, where a system is *observable* if its internal state can be reconstructed from its outputs over time (R. Kálmán, 1960). Applied to software the bar is practical. When a failure of a new kind occurs, can an engineer explain it using only what is already being collected, or must they add a log line and redeploy to find out?

### Observability and monitoring

**Monitoring** checks whether a system is in one of a known set of bad states: disk full, CPU saturated, an endpoint returning 5xx. Someone anticipated each failure and built an alert or a panel for it. **Observability** is what lets you answer a question nobody anticipated, such as why p99 latency rose only for EU mobile clients on one API version while every dashboard stayed green.

| | Monitoring | Observability |
|---|---|---|
| Questions | Pre-defined ("is the disk full?") | Arbitrary, asked during investigation |
| Failure modes | Known unknowns | Unknown unknowns |
| Data shape | Pre-aggregated, low-cardinality | High-cardinality, high-dimensional events |
| Typical output | Threshold alert, dashboard | Ad-hoc slice-and-dice across signals |

Observability does not replace monitoring. A mature system still alerts on a small number of user-facing symptoms, and observability is what makes the investigation that follows tractable. The distinction matters more as systems grow, because nobody can enumerate the failure modes of hundreds of services with autoscaled replicas, feature flags and many deploys a day.

## Telemetry Signals

Metrics, logs and traces are conventionally called the three "pillars", with profiles now joining them. The word suggests separate systems, which is misleading: they are most useful when they share identifiers.

| Signal | Unit of data | Strength | Weakness | Typical backend |
|--------|--------------|----------|----------|-----------------|
| **Metrics** | Numeric time series, pre-aggregated | Cheap, constant cost; ideal for dashboards and alerts | Aggregation discards individual events; label cardinality must stay bounded | Prometheus, Mimir, Thanos, VictoriaMetrics, CloudWatch |
| **Logs** | Timestamped discrete events | Arbitrary per-event detail (payloads, errors, stack traces) | Volume and cost; unstructured text is hard to query | Elasticsearch/OpenSearch, Loki, ClickHouse, CloudWatch Logs |
| **Traces** | Tree of timed spans for one request | Shows causality and where latency accrues across services | Must be sampled at scale; requires context propagation everywhere | Jaeger, Grafana Tempo, Zipkin, AWS X-Ray |
| **Profiles** | Stack samples aggregated over time | Attributes CPU/memory cost to specific functions in production | Newer signal; tooling and standards still maturing | Grafana Pyroscope, Parca, vendor profilers |

[Metrics](metrics.html) are what dashboards, SLOs and alerts are built on, because their cost does not grow with traffic. [Logs](logging.html) should be structured (typed fields, usually JSON) and carry the active `trace_id`. [Traces](tracing.html) show which service added the latency or raised the error, and whether it was on the critical path. **Continuous profiling** is the newest signal. OpenTelemetry's version of it entered public alpha in March 2026, while its traces, metrics and logs are stable.

### Wide events

A competing view, argued by Honeycomb's founders as "Observability 2.0", holds that the pillars are an artifact of storage engines. It proposes one primary signal: **wide, structured events**, one record per unit of work with dozens to hundreds of fields (user, tenant, build, feature flags, timings, outcome). Metrics can be derived from them at query time and traces reconstructed from their parent IDs. Columnar stores such as ClickHouse make this affordable. Most organizations run a hybrid: spans with rich attributes serve as the wide events, and pre-aggregated metrics still back SLOs and paging.

### Correlation

The steps between panels in the figure above depend on four mechanisms:

- **Shared resource attributes** (`service.name`, `service.version`, `deployment.environment.name`, `k8s.pod.name`) on every metric, log, and span, so all three can be filtered by the same dimensions.
- **Trace IDs in logs**, injected automatically by the logging integration from the active span.
- **Exemplars** on metrics: a `trace_id` attached to a sample histogram observation, so a latency spike on a graph links to a representative trace.
- **Span-to-log and span-to-metric links** configured in the query UI (in Grafana, links between the Tempo, Loki and Prometheus data sources).

## OpenTelemetry

**OpenTelemetry (OTel)** is the CNCF project that standardizes how telemetry is produced and transported: vendor-neutral APIs and SDKs for each language, a wire protocol (**OTLP**), shared **semantic conventions** for attribute names, and the **Collector**, a pipeline service that receives, processes, and exports telemetry. It is the second most active CNCF project after Kubernetes, graduated in May 2026, and is the default way to instrument new code.

The practical consequence is that instrumentation no longer depends on the choice of backend. Applications emit OTLP once; the Collector (or a distribution of it, such as Grafana Alloy) routes each signal to whatever store is appropriate, and changing vendors becomes a Collector configuration change rather than a re-instrumentation project. Most backends now accept OTLP directly, including Prometheus 3 (for metrics) and Loki 3 (for logs).

```mermaid
flowchart LR
    subgraph Workloads
        A["Service A<br/>OTel SDK"]
        B["Service B<br/>auto-instrumentation"]
        C["Legacy app<br/>stdout / Prometheus endpoint"]
    end
    A -->|OTLP| Agent["Collector agent<br/>per node"]
    B -->|OTLP| Agent
    C -->|log files / scrape| Agent
    Agent -->|OTLP| GW["Collector gateway<br/>batch · tail-sample · redact · route"]
    GW --> MS[("Metrics store<br/>Prometheus / Mimir")]
    GW --> LS[("Log store<br/>Loki / OpenSearch")]
    GW --> TS[("Trace store<br/>Tempo / Jaeger")]
    MS --> UI["Query, dashboards, alerting"]
    LS --> UI
    TS --> UI
```

Two instrumentation styles coexist:

- **Code-based instrumentation** uses the OTel API directly, or library integrations for HTTP servers, database drivers, and RPC frameworks, to create spans, record metrics, and bridge existing logging libraries.
- **Zero-code instrumentation** attaches without source changes: language agents (Java, .NET, Python, Node.js) and, increasingly, **eBPF**-based instrumentation that observes HTTP/gRPC traffic from the kernel. Grafana donated its Beyla instrumentation to OpenTelemetry in 2025, where it continues as OpenTelemetry eBPF Instrumentation (OBI), now at version 1. eBPF gives broad coverage cheaply but sees only protocol-level detail, not business attributes.

## Service Level Objectives

Telemetry is useful only if it drives decisions. The framework connecting signals to decisions is the **SLI / SLO / SLA** hierarchy popularized by Google's SRE books.

| Term | Definition | Example | Audience |
|------|------------|---------|----------|
| **SLI** (indicator) | Ratio of good events to valid events, measured where the user experiences it | Fraction of HTTP requests answered successfully in under 300 ms | Engineers |
| **SLO** (objective) | Target for an SLI over a window | 99.9% of requests good over a rolling 28 days | Engineering and product |
| **SLA** (agreement) | Contractual promise with penalties | 99.5% monthly availability, service credits if missed | Customers, legal |

The SLO is deliberately stricter than any SLA so that the team reacts before the contract is at risk. Good SLIs measure symptoms that users notice (availability, latency, correctness, freshness) rather than causes such as CPU usage.

### Error budgets

The **error budget** is the unreliability the SLO permits:

$$
\text{error budget} = 1 - \text{SLO}
$$

For a request-based SLO over a window containing $N$ valid requests, the number of bad requests that can be absorbed, and the fraction of budget consumed so far, are:

$$
\text{bad events allowed} = N \, (1 - \text{SLO}), \qquad
\text{budget consumed} = \frac{\text{bad events so far}}{N \, (1 - \text{SLO})}
$$

A service that handles 10 million requests in 28 days under a 99.9% SLO may fail 10,000 of them. A bad deploy that fails 2% of traffic for an hour costs about $10^7 / 672 \times 0.02 \approx 300$ requests, or 3% of the budget.

For a time-based availability SLO the budget is a duration:

| SLO | Downtime per 28 days | Downtime per 30 days | Downtime per year |
|-----|----------------------|----------------------|-------------------|
| 99% | 6 h 43 min | 7 h 12 min | 3.65 days |
| 99.5% | 3 h 22 min | 3 h 36 min | 1.83 days |
| 99.9% | 40 min 19 s | 43 min 12 s | 8 h 46 min |
| 99.95% | 20 min 10 s | 21 min 36 s | 4 h 23 min |
| 99.99% | 4 min 2 s | 4 min 19 s | 52 min 34 s |

The budget reframes reliability from an absolute ("never go down") into a resource that is spent on change. An **error-budget policy**, agreed in advance between engineering and product, states what happens as the budget depletes:

```mermaid
flowchart LR
    M["Measure SLI<br/>continuously"] --> B{"Budget remaining<br/>in window?"}
    B -->|"healthy"| Ship["Ship features,<br/>run experiments"]
    B -->|"burning fast"| Page["Page on-call<br/>(burn-rate alert)"]
    B -->|"exhausted"| Freeze["Freeze risky releases;<br/>prioritize reliability work"]
    Ship --> M
    Page --> M
    Freeze --> M
```

Alerting is driven by the **burn rate**: how fast the budget is being consumed, relative to the rate that would exhaust it exactly at the end of the window. A fast burn pages someone and a slow burn opens a ticket. [Metrics &amp; Monitoring](metrics.html#burn-rate-alerting) covers the technique and has an interactive version.

A 100% target is the wrong goal. It is unachievable and expensive, and users cannot tell it from 99.99% because their own networks and devices fail more often than that. The right SLO is the lowest reliability that users will not notice, which leaves the largest budget for change. Tools such as Sloth and Pyrra compile SLO definitions into Prometheus rules, and the OpenSLO specification describes them portably.

## See also

- [Distributed Systems: Observability](../distributed-systems/observability.html): SLOs across dependency chains, and context propagation through queues
- [AWS Monitoring](../technology/aws/monitoring.html): the managed equivalents, plus telemetry for infrastructure you do not operate
- [CI/CD](../technology/ci-cd/): canary analysis and SLO gates that connect releases to their observed effect

### Further reading

- Beyer, Jones, Petoff, Murphy (eds.), *Site Reliability Engineering* (Google, 2016): SLIs, SLOs, and error budgets. [sre.google/books](https://sre.google/books/)
- Beyer et al., *The Site Reliability Workbook* (Google, 2018): implementing SLOs and burn-rate alerting.
- Majors, Fong-Jones, Miranda, *Observability Engineering* (O'Reilly, 2022).
- Sridharan, *Distributed Systems Observability* (O'Reilly, 2018).
- [OpenTelemetry documentation](https://opentelemetry.io/docs/) and [specification status](https://opentelemetry.io/docs/specs/status/)
- [Prometheus documentation](https://prometheus.io/docs/)
- [OpenSLO specification](https://openslo.com/)
