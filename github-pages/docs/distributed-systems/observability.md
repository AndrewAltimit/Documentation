---
layout: docs
title: "Distributed Systems: Observability"
description: "Following one request through many services: reading traces, keeping context across queues, sampling, and budgeting reliability across dependencies."
permalink: /docs/distributed-systems/observability.html
---

When a request crosses a dozen services, the failure is often in the interaction between them: a retry storm, a slow shard, two versions that disagree during a rolling deploy. Each service's own dashboard can look normal. This page is about the problems that appear only when telemetry has to span several processes: reading a trace correctly, keeping its context intact across queues, choosing which traces to keep, instrumenting retries and breakers, and dividing an error budget among dependent services.

The [Observability](../observability/) section owns the individual signals and tools: [Metrics](../observability/metrics.html) (PromQL, histograms, alerting), [Logging](../observability/logging.html), and [Tracing](../observability/tracing.html) (OpenTelemetry, Collectors, samplers, backends).

## From an alert to a cause

No single signal is enough. Each answers one question and hands over to the next:

| Signal | Question | Sees every request? | Hands over through |
|--------|----------|---------------------|--------------------|
| **Metrics** | Is something wrong, and how much? | Yes, but only as totals | Exemplar: a trace ID attached to a histogram sample |
| **Traces** | Which service, on which call? | Usually a sample | Trace ID and span ID |
| **Logs** | What exactly happened there? | Yes, if not sampled | Trace ID on every line |
| **Profiles** | Which code used the time? | Statistical sample | Span ID |

The shared **trace ID** is what turns four tools into one investigation. Everything below depends on it surviving the whole journey of a request.

## Reading a trace

A **trace** is a tree of **spans**. Each span is one unit of work with a start, a duration, a parent, and attributes. (The [span data model](../observability/tracing.html#the-span-data-model) has the full field list.) Drawn against time, the tree becomes a waterfall.

<figure class="fig">
<svg viewBox="0 0 720 300" role="img" aria-label="Trace waterfall of a 220 millisecond checkout with eight spans and the critical path marked">
<path class="grid" d="M210 28L210 268"/>
<text class="t2" x="210" y="22" text-anchor="middle">0</text>
<path class="grid" d="M254 28L254 268"/>
<path class="grid" d="M298 28L298 268"/>
<text class="t2" x="298" y="22" text-anchor="middle">40</text>
<path class="grid" d="M342 28L342 268"/>
<path class="grid" d="M386 28L386 268"/>
<text class="t2" x="386" y="22" text-anchor="middle">80</text>
<path class="grid" d="M430 28L430 268"/>
<path class="grid" d="M474 28L474 268"/>
<text class="t2" x="474" y="22" text-anchor="middle">120</text>
<path class="grid" d="M518 28L518 268"/>
<path class="grid" d="M562 28L562 268"/>
<text class="t2" x="562" y="22" text-anchor="middle">160</text>
<path class="grid" d="M606 28L606 268"/>
<path class="grid" d="M650 28L650 268"/>
<text class="t2" x="650" y="22" text-anchor="middle">200</text>
<path class="grid" d="M694 28L694 268"/>
<text class="t2" x="202" y="22" text-anchor="end">ms</text>
<text class="t2" x="8" y="48">frontend  GET /checkout</text>
<rect class="w1" x="210" y="32" width="484" height="20" rx="3"/>
<text class="t2" x="688" y="46" text-anchor="end">220 ms</text>
<text class="t2" x="22" y="78">auth  verify_token</text>
<rect class="w1" x="218.8" y="62" width="39.6" height="20" rx="3"/>
<text class="t2" x="264.4" y="77">18 ms</text>
<text class="t2" x="22" y="108">cart  get_items</text>
<rect class="w1" x="262.8" y="92" width="209" height="20" rx="3"/>
<text class="t2" x="465.8" y="106" text-anchor="end">95 ms</text>
<text class="t2" x="36" y="138">db  SELECT items</text>
<rect class="w1" x="306.8" y="122" width="132" height="20" rx="3"/>
<text class="t2" x="432.8" y="136" text-anchor="end">60 ms</text>
<text class="t2" x="36" y="168">cache  GET prices</text>
<rect class="w1" x="271.6" y="152" width="26.4" height="20" rx="3"/>
<text class="t2" x="304" y="167">12 ms</text>
<text class="t2" x="22" y="198">recs  suggestions</text>
<rect class="box" x="262.8" y="182" width="123.2" height="20" rx="3"/>
<text class="t2" x="380" y="196" text-anchor="end">56 ms</text>
<text class="t2" x="22" y="228">payment  charge</text>
<rect class="w1" x="478.4" y="212" width="198" height="20" rx="3"/>
<text class="t2" x="670.4" y="226" text-anchor="end">90 ms</text>
<text class="t2" x="36" y="258">psp  POST /charges</text>
<rect class="w1" x="487.2" y="242" width="180.4" height="20" rx="3"/>
<text class="t2" x="661.6" y="256" text-anchor="end">82 ms</text>
<rect class="fa" x="210" y="49" width="8.8" height="5" rx="0"/>
<rect class="fa" x="218.8" y="79" width="39.6" height="5" rx="0"/>
<rect class="fa" x="258.4" y="49" width="4.4" height="5" rx="0"/>
<rect class="fa" x="262.8" y="109" width="8.8" height="5" rx="0"/>
<rect class="fa" x="271.6" y="169" width="26.4" height="5" rx="0"/>
<rect class="fa" x="298" y="109" width="8.8" height="5" rx="0"/>
<rect class="fa" x="306.8" y="139" width="132" height="5" rx="0"/>
<rect class="fa" x="438.8" y="109" width="33" height="5" rx="0"/>
<rect class="fa" x="471.8" y="49" width="6.6" height="5" rx="0"/>
<rect class="fa" x="478.4" y="229" width="8.8" height="5" rx="0"/>
<rect class="fa" x="487.2" y="259" width="180.4" height="5" rx="0"/>
<rect class="fa" x="667.6" y="229" width="8.8" height="5" rx="0"/>
<rect class="fa" x="676.4" y="49" width="17.6" height="5" rx="0"/>
<rect class="fa" x="210" y="283" width="26" height="5" rx="0"/>
<text class="t2" x="244" y="290">critical path: the span the request is waiting for at each instant</text>
</svg>
<figcaption>A trace drawn to scale. The marked segments add up to exactly 220 ms. The payment provider holds 82 of them and the items query 60. Making recommendations twice as fast would save nothing: it runs beside the cart call and finishes first.</figcaption>
</figure>

The **critical path** is what the request was waiting for at each instant. To find it, start at the end of the root span and walk backwards: at every moment, follow the child that finished last. Only work on that path can shorten the request, and only until another branch becomes the longest.

Three shapes are worth recognizing at a glance:

- **A staircase of similar short spans** is a loop making one call per item. Batch it or run the calls in parallel.
- **A gap inside a span with no children** is time that nobody instrumented: queueing for a thread or a connection, garbage collection, or plain computation. A profile of that interval tells them apart.
- **Several sibling calls of equal length to the same service** are retries, each ending at the timeout. The length gives away the configured timeout.

### Clocks disagree

Each span is timed by the clock of its own host. NTP typically keeps hosts within milliseconds, which is also how long a call within a data center takes, so a child can appear to start before its parent.

<figure class="fig">
<svg viewBox="0 0 720 140" role="img" aria-label="A server span that appears to start before its client span, and the same span after a clock adjustment">
<text class="th" x="70" y="20">As recorded: server clock 35 ms slow</text>
<path class="axis dash" d="M70 30V100M340 30V100"/>
<rect class="w1" x="70" y="34" width="270" height="24" rx="3"/>
<text class="t2" x="205" y="51" text-anchor="middle">client span, 100 ms</text>
<rect class="w2" x="29.5" y="68" width="162" height="24" rx="3"/>
<text class="t2" x="110.5" y="85" text-anchor="middle">server span, 60 ms</text>
<text class="t2" x="70" y="118">the reply seems to take 55 ms,</text>
<text class="t2" x="70" y="134">the request -15 ms</text>
<text class="th" x="430" y="20">After adjustment (+35 ms)</text>
<path class="axis dash" d="M430 30V100M700 30V100"/>
<rect class="w1" x="430" y="34" width="270" height="24" rx="3"/>
<text class="t2" x="565" y="51" text-anchor="middle">client span, 100 ms</text>
<rect class="w2" x="484" y="68" width="162" height="24" rx="3"/>
<text class="t2" x="565" y="85" text-anchor="middle">server span, 60 ms</text>
<text class="t2" x="430" y="118">20 ms each way, if the two legs</text>
<text class="t2" x="430" y="134">are assumed equal</text>
</svg>
<figcaption>Durations come from one clock and can be trusted. Offsets between hosts cannot. A viewer that centres the child inside its parent is assuming a symmetric network, so do not read the two 20 ms gaps as measurements.</figcaption>
</figure>

Compare durations across hosts freely; they come from a single clock each. Treat small offsets between hosts as unknown. Network time is best estimated as client duration minus server duration (40 ms in the figure), which does not depend on either clock's offset.

## Context propagation

A trace exists only if every hop passes its context along. Inside a process the current span lives in thread-local or async-local storage. At a process boundary it has to be **injected** into the outgoing message and **extracted** on the other side, usually as the W3C `traceparent` header:

```
traceparent: 00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01
             version  trace ID (16 bytes)        parent span (8 bytes)  flags (01 = sampled)
```

Instrumentation libraries do this for common HTTP and gRPC clients. A hop that does not do it splits the trace: the downstream half appears as an unrelated trace with its own root. Common places where that happens:

| Break | Symptom | Fix |
|-------|---------|-----|
| Work handed to a thread pool or background task | Child spans become roots | Capture the context and attach it in the worker |
| A message queue without headers support in the client | Consumers start new traces | Inject into message headers yourself (below) |
| A proxy or gateway that drops unknown headers | Every trace begins at the same service | Allow `traceparent` and `tracestate` through |
| Two header formats in use (B3 and W3C) | Traces split at a team boundary | Configure both propagators during the migration |
| An untrusted caller's `traceparent` accepted at the edge | Strangers decide what you sample | Start a new trace at the edge and link to theirs |

To measure the damage, count root spans by service. A service that is never an entry point but keeps producing roots is losing context.

### Across a queue

```mermaid
sequenceDiagram
    participant F as Frontend
    participant P as Payment
    participant K as Kafka
    participant W as Fulfilment worker
    Note over F: start root span A in trace T
    F->>P: POST /charge, traceparent T-A
    P-->>F: 200
    F->>K: OrderPlaced, header traceparent T-A
    K->>W: consume, possibly minutes later
    Note over W: child of A in trace T,<br/>or a new trace linked to A
```

The example propagates context through Kafka record headers with `aiokafka`:

```python
from opentelemetry import trace
from opentelemetry.propagate import inject, extract
from opentelemetry.trace import SpanKind, Link

tracer = trace.get_tracer("order-service")

async def publish(producer, key: bytes, value: bytes) -> None:
    with tracer.start_as_current_span("send order-events", kind=SpanKind.PRODUCER):
        carrier: dict[str, str] = {}
        inject(carrier)                       # adds traceparent, tracestate, baggage
        headers = [(k, v.encode()) for k, v in carrier.items()]
        await producer.send_and_wait("order-events", value, key=key, headers=headers)

def context_from(msg):
    return extract({k: v.decode() for k, v in (msg.headers or [])})

async def process_one(msg) -> None:           # continue the producer's trace
    with tracer.start_as_current_span(
        "process order-events", context=context_from(msg), kind=SpanKind.CONSUMER
    ):
        await handle(msg)

async def process_batch(msgs) -> None:        # one span, many causes: use links
    links = [Link(trace.get_current_span(context_from(m)).get_span_context()) for m in msgs]
    with tracer.start_as_current_span(
        "process order-events", kind=SpanKind.CONSUMER, links=links
    ):
        for m in msgs:
            await handle(m)
```

A parent-child relation gives one readable trace when the consumer runs promptly. For batches, fan-in, and work that waits for hours, use **links**: the consumer starts its own trace and points at its causes. Otherwise a trace can stay open for a day, and its duration says nothing about what the user experienced.

**Baggage** travels the same way and carries application values, such as a tenant ID, to every downstream service. Every hop and every proxy can read it, and outgoing calls to third parties may include it, so never put credentials or personal data there.

## Which traces to keep

Storing every span is expensive, so most systems sample. The mechanisms are described in [Tracing: Sampling](../observability/tracing.html#sampling). What matters across services is the arithmetic.

Take 1,000 requests per second, of which 1 in 1,000 fails: 3,600 failures per hour.

- **Head sampling at 1%** decides at the root, before the outcome is known. It keeps about 36 of the failed traces per hour. A rarer bug, hitting 1 request in 100,000, leaves one trace every three hours.
- **Independent decisions in each service** are worse than useless. If five services each keep 10% on their own, a complete trace survives with probability $0.1^5$, or 1 in 100,000. The decision has to be made once and carried in the `traceparent` flag.
- **Tail sampling** decides after the trace is complete, so it can keep every failure. The price is a buffer. At 20 spans per request, 1 kB per span and a 30-second wait, that is $1000 \times 20 \times 1\,\text{kB} \times 30 = 600\ \text{MB}$ in memory at all times, and all spans of a trace must reach the same Collector instance.

> **Do not count sampled spans.** Tail sampling keeps all errors and few successes, so an error rate computed from stored traces is wildly too high. Compute rates and percentiles from metrics recorded before sampling. Use traces to explain, not to count.
{: .warning }

## Watching the resilience patterns

Request rate, errors, and duration per service ([RED](../observability/metrics.html#the-red-and-use-methods)) show that something is wrong. They do not show whether timeouts, retries, and breakers are containing the problem or feeding it. [Those patterns](resilience-patterns.html) need signals of their own:

| Record | Why it matters |
|--------|----------------|
| Attempts and requests as separate counters | Their ratio is the retry amplification. A rise from 1.0 to 1.1 is a transient error; 3 is a storm. |
| Errors split by who gave up: callee error, caller timeout, breaker open, shed | They need opposite responses, and a single 5xx count merges them. |
| Latency as seen by the caller *and* by the callee | If the caller sees 1 s and the callee 20 ms, the time is in a queue or a connection pool between them. |
| Age of the oldest queued item, not only queue length | Age compares directly with the caller's timeout. Beyond it, the work is wasted. |
| Work finished after its deadline | The clearest sign of [metastable overload](resilience-patterns.html#metastable-failures): full utilization, no useful output. |
| Consumer lag in seconds | For asynchronous hops this is the latency; nothing else will report it. |

Two properties of percentiles cause errors here. They cannot be averaged across instances (aggregate [histogram buckets](../observability/metrics.html#histogram) instead), and they [amplify with fan-out](testing-distributed-systems.html#tail-latency-amplification): a page that waits for 100 backends sees a backend's p99 on most requests.

## Error budgets across a dependency chain

A **service level objective** states what "good enough" means: for example, 99.9% of checkout requests succeed within 300 ms over 30 days. The remainder is the **error budget**: 0.1%, equal to 43 minutes of complete failure. Definitions, SLIs, and policy are in [Service Level Objectives](../observability/index.html#service-level-objectives). The distributed-systems question is how budgets combine.

For small failure rates they add. If a request needs all of $n$ services,

$$
A = \prod_{i=1}^{n} A_i \approx 1 - \sum_{i=1}^{n} (1 - A_i) .
$$

<figure class="fig">
<svg viewBox="0 0 720 228" role="img" aria-label="Bars comparing a 43.2 minute error budget with the budgets of three hard dependencies">
<text class="th" x="142" y="59" text-anchor="end">promised</text>
<rect class="hot" x="150" y="40" width="319.68" height="28" rx="0"/>
<text class="t2" x="309.84" y="59" text-anchor="middle">99.9% allows 43.2 min</text>
<text class="th" x="142" y="107" text-anchor="end">three at 99.95%</text>
<rect class="w2" x="150" y="88" width="159.84" height="28" rx="0"/>
<text class="t2" x="229.92" y="107" text-anchor="middle">cart 21.6</text>
<rect class="w4" x="309.84" y="88" width="159.84" height="28" rx="0"/>
<text class="t2" x="389.76" y="107" text-anchor="middle">payment 21.6</text>
<rect class="w5" x="469.68" y="88" width="159.84" height="28" rx="0"/>
<text class="t2" x="549.6" y="107" text-anchor="middle">processor 21.6</text>
<text class="th" x="142" y="155" text-anchor="end">three at 99.99%</text>
<rect class="w2" x="150" y="136" width="31.82" height="28" rx="0"/>
<text class="t2" x="165.91" y="155" text-anchor="middle"></text>
<rect class="w4" x="181.82" y="136" width="31.82" height="28" rx="0"/>
<text class="t2" x="197.73" y="155" text-anchor="middle"></text>
<rect class="w5" x="213.64" y="136" width="31.82" height="28" rx="0"/>
<text class="t2" x="229.55" y="155" text-anchor="middle"></text>
<rect class="box" x="245.46" y="136" width="223.48" height="28" rx="0"/>
<text class="t2" x="357.2" y="155" text-anchor="middle">30.2 left for the gateway itself</text>
<path class="s2 dash" d="M469.68 30V176"/>
<path class="axis" d="M150 184L682.8 184"/>
<path class="axis" d="M150 184L150 189"/>
<text class="t2" x="150" y="203" text-anchor="middle">0</text>
<path class="axis" d="M224 184L224 189"/>
<text class="t2" x="224" y="203" text-anchor="middle">10</text>
<path class="axis" d="M298 184L298 189"/>
<text class="t2" x="298" y="203" text-anchor="middle">20</text>
<path class="axis" d="M372 184L372 189"/>
<text class="t2" x="372" y="203" text-anchor="middle">30</text>
<path class="axis" d="M446 184L446 189"/>
<text class="t2" x="446" y="203" text-anchor="middle">40</text>
<path class="axis" d="M520 184L520 189"/>
<text class="t2" x="520" y="203" text-anchor="middle">50</text>
<path class="axis" d="M594 184L594 189"/>
<text class="t2" x="594" y="203" text-anchor="middle">60</text>
<path class="axis" d="M668 184L668 189"/>
<text class="t2" x="668" y="203" text-anchor="middle">70</text>
<text class="t2" x="682.8" y="221" text-anchor="end">minutes of failure in 30 days</text>
<text class="t2" x="150" y="24">A gateway with three hard dependencies</text>
<text class="t2" x="477.68" y="58">budget ends here</text>
</svg>
<figcaption>Error budgets add along a synchronous chain. Three hard dependencies that each meet 99.95% can use 64.8 minutes between them, so a 99.9% promise can be broken while every team is within its own objective.</figcaption>
</figure>

This assumes independent failures. If all three fail together because they share a database, less time is lost in total, but the budget goes in one long outage instead of several short ones. There are three ways out of an over-committed budget:

- **Turn hard dependencies into soft ones.** If the page can render without recommendations, their failures cost nothing. This is usually cheaper than another nine, and it has to be tested, because a soft dependency with a missing timeout is a hard one.
- **Give each dependency a share of the budget.** To leave the gateway room for its own mistakes, critical dependencies need roughly one more nine than their caller.
- **Move work behind a queue.** An outage then becomes lag, which has its own, separate objective.

Retries hide some dependency failures from the user, but only independent, transient ones. They do nothing for the correlated failures that consume most real budgets.

### Burn rate

The **burn rate** is how fast the budget is being spent relative to the pace that would use it up exactly at the end of the window:

$$
\text{burn rate} = \frac{\text{observed error ratio}}{1 - \text{SLO}} .
$$

<figure class="fig">
<svg viewBox="0 0 720 276" role="img" aria-label="Remaining error budget against time at burn rates 1, 6 and 14.4">
<path class="grid" d="M64 230L619 230"/>
<text class="t2" x="56" y="234" text-anchor="end">0%</text>
<path class="grid" d="M64 182.5L619 182.5"/>
<text class="t2" x="56" y="186.5" text-anchor="end">25%</text>
<path class="grid" d="M64 135L619 135"/>
<text class="t2" x="56" y="139" text-anchor="end">50%</text>
<path class="grid" d="M64 87.5L619 87.5"/>
<text class="t2" x="56" y="91.5" text-anchor="end">75%</text>
<path class="grid" d="M64 40L619 40"/>
<text class="t2" x="56" y="44" text-anchor="end">100%</text>
<text class="t2" x="64" y="248" text-anchor="middle">0</text>
<text class="t2" x="175" y="248" text-anchor="middle">2</text>
<text class="t2" x="286" y="248" text-anchor="middle">4</text>
<text class="t2" x="397" y="248" text-anchor="middle">6</text>
<text class="t2" x="508" y="248" text-anchor="middle">8</text>
<text class="t2" x="619" y="248" text-anchor="middle">10</text>
<path class="s2" d="M64 40L179.625 230"/>
<path class="s4" d="M64 40L341.5 230"/>
<path class="s1" d="M64 40L619 103.333"/>
<path class="axis" d="M64 230L619 230"/>
<text class="t2" x="341" y="268" text-anchor="middle">days at a constant burn rate</text>
<text class="t2" x="64" y="20">error budget remaining</text>
<circle class="f2" cx="66.3125" cy="43.8" r="5"/>
<circle class="f4" cx="77.875" cy="49.5" r="5"/>
<circle class="f1" cx="230.5" cy="59" r="5"/>
<text class="t2" x="172.225" y="207.2">14.4: gone in 50 h</text>
<text class="t2" x="255.475" y="165.4">6: gone in 5 days</text>
<text class="t2" x="397" y="68.5">1: lasts exactly 30 days</text>
<text class="t2" x="210.5" y="32">dots: when each alert fires (2%, 5%, 10% spent)</text>
</svg>
<figcaption>Burn rate is the slope. The three alerts fire at almost the same height on this chart but on very different slopes, which is what decides whether to wake someone or open a ticket.</figcaption>
</figure>

The rules and queries for multi-window alerts are in [Burn-rate alerting](../observability/metrics.html#burn-rate-alerting). In a chain, page only on the burn rate of the user-facing objective. The same outage consumes the budget of every caller, and alerting at each level wakes five teams for one fault.

## Worked example

A shop promises 99.9% successful checkouts over 30 days. The numbers are illustrative.

1. **Alert.** Over the last hour 2% of checkouts failed. The burn rate is $0.02 / 0.001 = 20$: the hour has cost $20/720 = 2.8\%$ of the monthly budget, and the rest would be gone in about a day and a half. This pages.
2. **Exemplar.** The checkout latency histogram has a new cluster near 3 s. A trace from that cluster shows three sibling `charge` spans of exactly 1 s each. That shape means a 1 s timeout with three attempts.
3. **Both sides.** The payment service reports a p99 of 40 ms and no errors. Caller and callee disagree, so the time is spent between them. Attempts per request have risen from 1.0 to 2.6.
4. **Logs.** Filtering on the trace ID finds no log line in payment for the first two attempts: they never reached a handler. The connection pool in front of it is at 100% with a growing wait.
5. **Cause.** A deploy an hour earlier had halved the pool size. Requests that waited over 1 s for a connection were retried and joined the same queue again.
6. **Mitigation.** Disable retries on that call first, to stop the amplification; then restore the pool size. In the opposite order, the larger pool first has to work through the storm.

No service was slow, and none reported errors. The evidence was in the relation between two services' measurements, which is what the trace ID and matching metrics on both sides of a call are for.

## See also

- [Tracing](../observability/tracing.html): OpenTelemetry setup, Collectors, and sampler configuration
- [Metrics](../observability/metrics.html): histograms, PromQL, and burn-rate alert rules
- [Resilience Patterns](resilience-patterns.html): the mechanisms these signals watch
- [Testing & Chaos Engineering](testing-distributed-systems.html): using the same signals as the steady state of an experiment
