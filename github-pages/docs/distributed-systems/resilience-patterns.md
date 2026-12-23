---
layout: docs
title: "Distributed Systems: Resilience Patterns"
description: "How to keep a slow or failing dependency from becoming an outage: timeouts, retries, breakers, load shedding, idempotency, sagas and locks."
permalink: /docs/distributed-systems/resilience-patterns.html
---

Most large outages are not caused by the first thing that breaks. They are caused by how everything else reacts to it: callers that wait too long, retry too eagerly, or restart healthy processes. This page covers the patterns that keep a slow dependency at the cost of a few failed requests. For each one it gives the failure it addresses, how to set its parameters, and how it can make matters worse. The Python samples show the mechanism; production code should use the libraries named in each section.

## Failure Modes and the Patterns That Address Them

A local function call either returns or throws. A remote call can succeed, fail, hang, succeed with the response lost, or partly complete, and the caller often cannot tell which happened. (The [Two Generals and FLP results](../advanced/distributed-systems-theory/) show that this uncertainty cannot be engineered away.) Each pattern below handles one part of the problem.

| Failure mode | Pattern | Section |
|--------------|---------|---------|
| A call hangs and holds resources | Timeouts and deadlines | [Timeouts](#timeouts-and-deadlines) |
| A transient error (packet loss, restart, leader change) | Retry with backoff and jitter | [Retries](#retries-backoff-and-jitter) |
| Callers keep sending traffic to a failing dependency | Circuit breaker | [Circuit breakers](#circuit-breakers) |
| One slow dependency exhausts shared threads or connections | Bulkhead, concurrency limit | [Bulkheads](#bulkheads-and-concurrency-limits) |
| More work arrives than the service can handle | Load shedding, backpressure | [Overload](#overload-load-shedding-and-metastable-failures) |
| Traffic is routed to broken instances | Health checks | [Health checks](#health-checks) |
| A retried request executes twice | Idempotency keys | [Idempotency](#idempotency) |
| A multi-service operation fails partway through | Saga with compensations | [Sagas](#the-saga-pattern-and-compensation) |
| Two workers do the same exclusive work | Distributed lock with fencing | [Locks](#distributed-locks) |
| Two nodes both act as the single coordinator | Leader election | [Leader election](#leader-election) |
| A non-critical dependency fails the whole request | Fallbacks, graceful degradation | [Degradation](#graceful-degradation) |

Several of them wrap the same outbound call, so their order matters. The one below, outermost first, is the order .NET's standard resilience handler (`Microsoft.Extensions.Http.Resilience`) uses, with a fallback added on the outside:

```mermaid
flowchart LR
    Req["Request"] --> FB["Fallback"]
    FB --> CL["Concurrency limit<br/>(bulkhead)"]
    CL --> TT["Total timeout<br/>(deadline)"]
    TT --> RT["Retry<br/>(backoff + jitter)"]
    RT --> CB["Circuit breaker"]
    CB --> AT["Per-attempt<br/>timeout"]
    AT --> Dep["Dependency"]
```

Retry wraps the circuit breaker, so every attempt is counted by the breaker, and once the breaker opens, further retries fail immediately instead of reaching the dependency. The total timeout wraps the retry loop, so retries can never exceed the caller's deadline. The fallback is outermost and runs when everything else has given up. Libraries differ (resilience4j, for example, puts the time limiter and bulkhead inside the breaker by default), so check the order yours applies.

## Timeouts and Deadlines

A call without a timeout can wait forever while holding a thread, a connection, and memory. It is the most common way a slow dependency becomes an outage, so every network call needs one.

- **Set separate connect and request timeouts.** A connection attempt to a dead host should fail within tens or hundreds of milliseconds. The request timeout depends on the operation.
- **Derive the value from measured latency.** Start near the dependency's p99.9 latency plus a margin. That fails about one healthy request in a thousand. Set it lower and slow but healthy requests are abandoned and retried, which adds load; set it higher and a hung dependency holds resources for longer.
- **Propagate a deadline instead of stacking timeouts.** When A calls B, which calls C, each service should know how much of the original caller's time budget remains. gRPC does this natively: a client deadline travels in the `grpc-timeout` header and each hop sees the remaining time. With HTTP, pass the deadline in a header and check it before starting expensive work. Work whose caller has already given up is wasted work.
- **Cancel on timeout.** Timing out without cancelling the in-flight operation (closing the stream or aborting the query) leaves it consuming resources.

<figure class="fig">
<svg viewBox="0 0 720 350" role="img" aria-label="Timelines of a three-hop call with fixed timeouts and with a propagated deadline">
<text class="th" x="92" y="20">A fixed 1 s timeout at every hop</text>
<text class="th" x="84" y="47" text-anchor="end">client</text>
<rect class="box" x="92" y="32" width="320" height="22" rx="3"/>
<text class="t2" x="252" y="47.5" text-anchor="middle">waits 800 ms</text>
<text class="th" x="84" y="75" text-anchor="end">A</text>
<rect class="w1" x="92" y="60" width="100" height="22" rx="3"/>
<text class="t2" x="142" y="75.5" text-anchor="middle">A works</text>
<rect class="box" x="192" y="60" width="400" height="22" rx="3"/>
<text class="th" x="84" y="103" text-anchor="end">B</text>
<rect class="w1" x="192" y="88" width="140" height="22" rx="3"/>
<text class="t2" x="262" y="103.5" text-anchor="middle">B works</text>
<rect class="box" x="332" y="88" width="360" height="22" rx="3"/>
<text class="t2" x="512" y="103.5" text-anchor="middle">waits up to 1 s</text>
<text class="th" x="84" y="131" text-anchor="end">C</text>
<rect class="w1" x="332" y="116" width="80" height="22" rx="3"/>
<text class="t2" x="372" y="131.5" text-anchor="middle">C works</text>
<rect class="w2" x="412" y="116" width="200" height="22" rx="3"/>
<text class="t2" x="512" y="131.5" text-anchor="middle">500 ms for nobody</text>
<text class="t2" x="302" y="75.5" text-anchor="middle">waits up to 1 s</text>
<text class="th" x="92" y="176">One deadline, passed along</text>
<text class="th" x="84" y="203" text-anchor="end">client</text>
<rect class="box" x="92" y="188" width="320" height="22" rx="3"/>
<text class="t2" x="252" y="203.5" text-anchor="middle">waits 800 ms</text>
<text class="th" x="84" y="231" text-anchor="end">A</text>
<rect class="w1" x="92" y="216" width="100" height="22" rx="3"/>
<text class="t2" x="142" y="231.5" text-anchor="middle">A works</text>
<rect class="box" x="192" y="216" width="220" height="22" rx="3"/>
<text class="t2" x="302" y="231.5" text-anchor="middle">550 ms left</text>
<text class="th" x="84" y="259" text-anchor="end">B</text>
<rect class="w1" x="192" y="244" width="140" height="22" rx="3"/>
<text class="t2" x="262" y="259.5" text-anchor="middle">B works</text>
<rect class="box" x="332" y="244" width="80" height="22" rx="3"/>
<text class="t2" x="372" y="259.5" text-anchor="middle">200 left</text>
<text class="th" x="84" y="287" text-anchor="end">C</text>
<rect class="w1" x="332" y="272" width="0.8" height="22" rx="3"/>
<text class="t2" x="336.8" y="288">C needs 700 ms, sees 200 ms left, refuses at once</text>
<path class="s2 dash" d="M412 26V144M412 182V268"/>
<text class="t2" x="418" y="46">client gives up</text>
<path class="axis" d="M92 306L692 306"/>
<path class="axis" d="M92 306L92 311"/>
<text class="t2" x="92" y="325" text-anchor="middle">0</text>
<path class="axis" d="M192 306L192 311"/>
<text class="t2" x="192" y="325" text-anchor="middle">250</text>
<path class="axis" d="M292 306L292 311"/>
<text class="t2" x="292" y="325" text-anchor="middle">500</text>
<path class="axis" d="M392 306L392 311"/>
<text class="t2" x="392" y="325" text-anchor="middle">750</text>
<path class="axis" d="M492 306L492 311"/>
<text class="t2" x="492" y="325" text-anchor="middle">1000</text>
<path class="axis" d="M592 306L592 311"/>
<text class="t2" x="592" y="325" text-anchor="middle">1250</text>
<path class="axis" d="M692 306L692 311"/>
<text class="t2" x="692" y="325" text-anchor="middle">1500</text>
<text class="t2" x="692" y="343" text-anchor="end">milliseconds since the request</text>
</svg>
<figcaption>The client waits 800 ms; C needs 700 ms. With independent timeouts, C keeps a worker busy until 1,300 ms on an answer that nobody will read. With a propagated deadline it can see at 600 ms that the answer cannot arrive in time.</figcaption>
</figure>

```python
import asyncio, time

async def call_with_deadline(fn, deadline: float, *args):
    """Run fn within the remaining budget of an absolute deadline (monotonic seconds)."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("deadline already exceeded; skip the call")
    # wait_for cancels the call when the budget runs out
    return await asyncio.wait_for(fn(*args), timeout=remaining)
```

## Retries, Backoff, and Jitter

Many failures are transient: a dropped packet, a pod restarting, a leader election in progress. A second attempt often succeeds. But retries add load at the moment a dependency is struggling, and that can turn a short disturbance into an outage that does not end by itself.

Try it. The lab simulates 20 clients calling one service that can handle 100 requests per second. A ten-second spike doubles that, then the load returns to a comfortable 70.

{% include lab.html id="retry-storm" title="A spike, a retry policy, and what is left afterwards" caption="With immediate retries the spike ends at 30 s but the outage does not: the server stays fully busy answering requests whose callers have timed out, and nobody is served. Switch to backoff with jitter, and nothing improves, because four attempts per request still exceed capacity. Then try the retry budget, the circuit breakers, and a server that rejects work past 40 waiting. Finally raise the normal load to 85 with the budget selected." %}

Three things to take from it. The failure sustains itself, so removing the trigger does not end it. Backoff and jitter shape *when* retries arrive, not how many there are. What restores service is a bound on the total work, applied by the client (a budget or a breaker) or by the server (a short queue).

A well-behaved retry policy has five parts.

1. **Bounded attempts.** Usually two or three in total, so failures surface.
2. **Exponential backoff.** Each wait is longer than the last, which gives the dependency time to recover. With `base` the initial delay and `n` the zero-based attempt number:

   $$
   \text{delay}(n) = \min\left(\text{cap},\; \text{base} \cdot 2^{n}\right)
   $$

3. **Jitter.** Randomizing each wait keeps clients from retrying in lockstep. *Full jitter*, recommended by the AWS Architecture Blog's analysis of backoff strategies, draws the sleep uniformly from zero to the backoff ceiling:

   $$
   \text{sleep}(n) \sim \mathrm{Uniform}\left(0,\; \min\left(\text{cap},\; \text{base} \cdot 2^{n}\right)\right)
   $$

4. **A retry budget.** Limit retries to a fraction of total traffic instead of a count per request. Google's SRE book gives the numbers: with up to three attempts per request, a full outage nearly triples the load, while a client that also keeps retries below 10% of its requests adds only 10%. gRPC's retry throttling, Envoy's retry budgets, Finagle, and the AWS SDKs' standard retry mode (a token bucket that retries draw from) work this way.
5. **Respect server signals.** Honor `Retry-After` on `429 Too Many Requests` and `503 Service Unavailable`. Do not retry other 4xx responses (except `408 Request Timeout`), which will fail the same way every time.

<figure class="fig">
<svg viewBox="0 0 720 330" role="img" aria-label="Two histograms of retry arrivals. Without jitter, three spikes of one thousand. With full jitter, a low spread hump.">
<text class="th" x="60" y="22">Exponential backoff, no jitter</text>
<path class="grid" d="M60 130L700 130"/>
<text class="t2" x="52" y="134" text-anchor="end">0</text>
<path class="grid" d="M60 82.5L700 82.5"/>
<text class="t2" x="52" y="86.5" text-anchor="end">500</text>
<path class="grid" d="M60 35L700 35"/>
<text class="t2" x="52" y="39" text-anchor="end">1000</text>
<rect class="f2" x="141.5" y="35" width="13" height="95" rx="0"/>
<rect class="f2" x="301.5" y="35" width="13" height="95" rx="0"/>
<rect class="f2" x="621.5" y="35" width="13" height="95" rx="0"/>
<path class="axis" d="M60 130L700 130"/>
<text class="th" x="60" y="177">Exponential backoff with full jitter</text>
<path class="grid" d="M60 285L700 285"/>
<text class="t2" x="52" y="289" text-anchor="end">0</text>
<path class="grid" d="M60 237.5L700 237.5"/>
<text class="t2" x="52" y="241.5" text-anchor="end">500</text>
<path class="grid" d="M60 190L700 190"/>
<text class="t2" x="52" y="194" text-anchor="end">1000</text>
<rect class="f1" x="61.5" y="262.58" width="13" height="22.42" rx="0"/>
<rect class="f1" x="77.5" y="262.96" width="13" height="22.04" rx="0"/>
<rect class="f1" x="93.5" y="260.965" width="13" height="24.035" rx="0"/>
<rect class="f1" x="109.5" y="260.585" width="13" height="24.415" rx="0"/>
<rect class="f1" x="125.5" y="257.07" width="13" height="27.93" rx="0"/>
<rect class="f1" x="141.5" y="275.025" width="13" height="9.975" rx="0"/>
<rect class="f1" x="157.5" y="273.03" width="13" height="11.97" rx="0"/>
<rect class="f1" x="173.5" y="273.505" width="13" height="11.495" rx="0"/>
<rect class="f1" x="189.5" y="270.085" width="13" height="14.915" rx="0"/>
<rect class="f1" x="205.5" y="272.84" width="13" height="12.16" rx="0"/>
<rect class="f1" x="221.5" y="273.125" width="13" height="11.875" rx="0"/>
<rect class="f1" x="237.5" y="275.025" width="13" height="9.975" rx="0"/>
<rect class="f1" x="253.5" y="277.305" width="13" height="7.695" rx="0"/>
<rect class="f1" x="269.5" y="277.21" width="13" height="7.79" rx="0"/>
<rect class="f1" x="285.5" y="278.54" width="13" height="6.46" rx="0"/>
<rect class="f1" x="301.5" y="280.155" width="13" height="4.845" rx="0"/>
<rect class="f1" x="317.5" y="280.44" width="13" height="4.56" rx="0"/>
<rect class="f1" x="333.5" y="279.49" width="13" height="5.51" rx="0"/>
<rect class="f1" x="349.5" y="280.25" width="13" height="4.75" rx="0"/>
<rect class="f1" x="365.5" y="279.775" width="13" height="5.225" rx="0"/>
<rect class="f1" x="381.5" y="281.2" width="13" height="3.8" rx="0"/>
<rect class="f1" x="397.5" y="280.25" width="13" height="4.75" rx="0"/>
<rect class="f1" x="413.5" y="280.915" width="13" height="4.085" rx="0"/>
<rect class="f1" x="429.5" y="281.2" width="13" height="3.8" rx="0"/>
<rect class="f1" x="445.5" y="280.915" width="13" height="4.085" rx="0"/>
<rect class="f1" x="461.5" y="281.675" width="13" height="3.325" rx="0"/>
<rect class="f1" x="477.5" y="282.245" width="13" height="2.755" rx="0"/>
<rect class="f1" x="493.5" y="282.72" width="13" height="2.28" rx="0"/>
<rect class="f1" x="509.5" y="282.72" width="13" height="2.28" rx="0"/>
<rect class="f1" x="525.5" y="283.955" width="13" height="1.045" rx="0"/>
<rect class="f1" x="541.5" y="283.48" width="13" height="1.52" rx="0"/>
<rect class="f1" x="557.5" y="284.145" width="13" height="0.855" rx="0"/>
<rect class="f1" x="573.5" y="284.715" width="13" height="0.285" rx="0"/>
<rect class="f1" x="589.5" y="284.905" width="13" height="0.095" rx="0"/>
<path class="axis" d="M60 285L700 285"/>
<text class="t2" x="60" y="303" text-anchor="middle">0 s</text>
<text class="t2" x="220" y="303" text-anchor="middle">1 s</text>
<text class="t2" x="380" y="303" text-anchor="middle">2 s</text>
<text class="t2" x="540" y="303" text-anchor="middle">3 s</text>
<text class="t2" x="700" y="303" text-anchor="middle">4 s</text>
<text class="t2" x="162" y="45">1,000 at once: 1st retry</text>
<text class="t2" x="322" y="62">2nd</text>
<text class="t2" x="642" y="62">3rd</text>
<text class="t2" x="380" y="322" text-anchor="middle">time since the shared failure</text>
<text class="t2" x="204" y="225">peak 294 per 100 ms</text>
</svg>
<figcaption>Simulated retries from 1,000 clients that all fail at the same instant (base 0.5 s, three retries, arrivals per 100 ms). Backoff alone moves the spike without shrinking it. Full jitter spreads the same 3,000 retries and, because each wait averages half the ceiling, also finishes sooner.</figcaption>
</figure>

```python
import asyncio, random

class RetryBudget:
    """Token bucket: each request earns `ratio` tokens and each retry spends one,
    so retries stay under roughly `ratio` of traffic (plus a small burst)."""
    def __init__(self, ratio=0.1, max_tokens=10.0):
        self.ratio, self.max_tokens, self.tokens = ratio, max_tokens, max_tokens

    def on_request(self):
        self.tokens = min(self.tokens + self.ratio, self.max_tokens)

    def try_spend(self) -> bool:
        if self.tokens >= 1:
            self.tokens -= 1
            return True
        return False

async def retry(fn, budget: RetryBudget, attempts=3, base=0.1, cap=5.0,
                retryable=(ConnectionError, TimeoutError)):
    budget.on_request()
    for n in range(attempts):
        try:
            return await fn()
        except retryable:
            if n == attempts - 1 or not budget.try_spend():
                raise
            await asyncio.sleep(random.uniform(0, min(cap, base * 2 ** n)))
```

**Retry only what is safe to repeat.** Retrying a non-idempotent write (charging a card, appending to a ledger) can apply it twice, so [idempotency](#idempotency) has to come first.

**Retry at one layer.** If every hop in a call chain retries, the attempts multiply. With $a$ attempts per layer and $d$ layers, one user request can generate up to

$$
a^{d}
$$

calls to the deepest service. Three attempts at each of four layers gives 81. Retry at the edge or in one client library, and have inner layers fail fast.

**Hedged requests** address tail latency rather than failures. If the first request has not answered by roughly the p95 latency, send a second copy to another replica and use whichever answers first. That bounds the extra load at about 5%. In the example from Dean and Barroso's "The Tail at Scale" (2013), a read of 1,000 keys spread over 100 Bigtable servers dropped from 1,800 ms to 74 ms at p99.9 when hedged after 10 ms, for 2% more requests. Hedge only idempotent reads, and stop hedging when the service is overloaded.

## Circuit Breakers

A **circuit breaker** watches calls to a dependency and, once too many fail, stops sending them for a while. Calls then fail immediately instead of queuing behind a dependency that is already struggling. This protects the caller's threads and connections and gives the dependency room to recover.

```mermaid
stateDiagram-v2
    [*] --> Closed
    Closed --> Open: failure rate over window >= threshold<br/>(with a minimum call count)
    Open --> HalfOpen: wait duration elapsed
    HalfOpen --> Closed: probe calls succeed
    HalfOpen --> Open: any probe fails
    note right of Open: calls rejected immediately
    note right of HalfOpen: only N probe calls admitted
```

- **Closed:** calls pass through, and outcomes are recorded in a sliding window (the last $n$ calls, or the last $t$ seconds).
- **Open:** calls are rejected immediately (or sent to a fallback) for a wait duration.
- **Half-open:** a small, fixed number of probe calls go through. If they succeed, the breaker closes. If any fails, it opens again.

**Configuration.** Trip on a failure *rate* over a window with a minimum call count (for example, at least 20 calls with 50% failing), not on a count of consecutive failures, so one burst on a quiet endpoint does not trip it. Count slow calls as failures: resilience4j has a slow-call-rate threshold for this, because a dependency that answers in 30 seconds causes as much damage as one that errors. Keep one breaker per dependency, or per endpoint where endpoints fail independently. Exclude client errors (4xx) from the failure count.

Two details are easy to miss. Randomize the open duration, or every client's probes arrive together. And ignore results of calls that were sent before the last state change: a slow failure from ten seconds ago says nothing about whether the current probe succeeded.

> **A breaker can widen an outage.** If one shard of a dependency fails and the breaker covers all shards, a 5% failure becomes a 100% failure for the callers that trip. Scope breakers to the unit that fails independently.
{: .warning }

```python
import time

class CircuitOpen(Exception):
    pass

class CircuitBreaker:
    def __init__(self, window=20, min_calls=10, failure_rate=0.5,
                 open_seconds=30, probes=3):
        self.window, self.min_calls, self.rate = window, min_calls, failure_rate
        self.open_seconds, self.probes = open_seconds, probes
        self.opened_at = 0.0
        self._enter("closed")

    def _enter(self, state):
        self.state, self.results, self.admitted, self.passed = state, [], 0, 0
        self.epoch = getattr(self, "epoch", 0) + 1

    async def call(self, fn, *args):
        if self.state == "open":
            if time.monotonic() - self.opened_at < self.open_seconds:
                raise CircuitOpen()
            self._enter("half_open")
        if self.state == "half_open":
            if self.admitted >= self.probes:
                raise CircuitOpen()              # admit only a few probes
            self.admitted += 1
        epoch = self.epoch
        try:
            result = await fn(*args)
        except BaseException:                    # a cancelled call counts as failed, too
            self._record(False, epoch)
            raise
        self._record(True, epoch)
        return result

    def _record(self, ok: bool, epoch: int):
        if epoch != self.epoch:
            return                               # call was sent before the last transition
        if self.state == "half_open":
            self.passed += ok
            if not ok:
                self._trip()
            elif self.passed == self.probes:
                self._enter("closed")
            return
        self.results = (self.results + [ok])[-self.window:]
        failures = self.results.count(False)
        if len(self.results) >= self.min_calls and failures / len(self.results) >= self.rate:
            self._trip()

    def _trip(self):
        self._enter("open")
        self.opened_at = time.monotonic()
```

**Libraries.** Netflix Hystrix has been in maintenance mode since 2018, and Spring Cloud removed it in 2020. Current options:

| Ecosystem | Library |
|-----------|---------|
| Java / Kotlin | resilience4j (circuit breaker, retry, bulkhead, rate limiter, time limiter) |
| .NET | Polly v8 resilience pipelines; `Microsoft.Extensions.Http.Resilience` |
| Go | `sony/gobreaker`; `failsafe-go` |
| Python | `pybreaker`, `circuitbreaker`, `tenacity` (retries) |
| Service mesh / proxy | Envoy outlier detection and circuit-breaking thresholds, as configured through Istio `DestinationRule` or Linkerd |

A mesh-level breaker ejects individual unhealthy *hosts* from the load-balancing pool, which is different from an in-process breaker that trips on the *whole dependency*. Using both is common.

## Bulkheads and Concurrency Limits

The name comes from the watertight compartments in a ship's hull, which keep one breach from flooding the whole ship. A software **bulkhead** gives each dependency its own share of the service's limited resources (worker threads, connection-pool slots, concurrency permits) so that one slow dependency cannot use them all.

<figure class="fig">
<svg viewBox="0 0 720 268" role="img" aria-label="A shared worker pool filled by calls to a slow dependency, next to a pool split in two">
<defs><marker id="bulkhead-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="th" x="20" y="22">One shared pool of 20 workers</text>
<rect class="box" x="20" y="36" width="310" height="150" rx="8"/>
<text class="t2" x="36" y="60">service A</text>
<rect class="w2" x="36" y="72" width="20" height="20" rx="3"/>
<text class="t2" x="46" y="87" text-anchor="middle">X</text>
<rect class="w2" x="60" y="72" width="20" height="20" rx="3"/>
<text class="t2" x="70" y="87" text-anchor="middle">X</text>
<rect class="w2" x="84" y="72" width="20" height="20" rx="3"/>
<text class="t2" x="94" y="87" text-anchor="middle">X</text>
<rect class="w2" x="108" y="72" width="20" height="20" rx="3"/>
<text class="t2" x="118" y="87" text-anchor="middle">X</text>
<rect class="w2" x="132" y="72" width="20" height="20" rx="3"/>
<text class="t2" x="142" y="87" text-anchor="middle">X</text>
<rect class="w2" x="156" y="72" width="20" height="20" rx="3"/>
<text class="t2" x="166" y="87" text-anchor="middle">X</text>
<rect class="w2" x="180" y="72" width="20" height="20" rx="3"/>
<text class="t2" x="190" y="87" text-anchor="middle">X</text>
<rect class="w2" x="204" y="72" width="20" height="20" rx="3"/>
<text class="t2" x="214" y="87" text-anchor="middle">X</text>
<rect class="w2" x="228" y="72" width="20" height="20" rx="3"/>
<text class="t2" x="238" y="87" text-anchor="middle">X</text>
<rect class="w2" x="252" y="72" width="20" height="20" rx="3"/>
<text class="t2" x="262" y="87" text-anchor="middle">X</text>
<rect class="w2" x="36" y="96" width="20" height="20" rx="3"/>
<text class="t2" x="46" y="111" text-anchor="middle">X</text>
<rect class="w2" x="60" y="96" width="20" height="20" rx="3"/>
<text class="t2" x="70" y="111" text-anchor="middle">X</text>
<rect class="w2" x="84" y="96" width="20" height="20" rx="3"/>
<text class="t2" x="94" y="111" text-anchor="middle">X</text>
<rect class="w2" x="108" y="96" width="20" height="20" rx="3"/>
<text class="t2" x="118" y="111" text-anchor="middle">X</text>
<rect class="w2" x="132" y="96" width="20" height="20" rx="3"/>
<text class="t2" x="142" y="111" text-anchor="middle">X</text>
<rect class="w2" x="156" y="96" width="20" height="20" rx="3"/>
<text class="t2" x="166" y="111" text-anchor="middle">X</text>
<rect class="w2" x="180" y="96" width="20" height="20" rx="3"/>
<text class="t2" x="190" y="111" text-anchor="middle">X</text>
<rect class="w2" x="204" y="96" width="20" height="20" rx="3"/>
<text class="t2" x="214" y="111" text-anchor="middle">X</text>
<rect class="w2" x="228" y="96" width="20" height="20" rx="3"/>
<text class="t2" x="238" y="111" text-anchor="middle">X</text>
<rect class="w2" x="252" y="96" width="20" height="20" rx="3"/>
<text class="t2" x="262" y="111" text-anchor="middle">X</text>
<text class="t2" x="36" y="148">All 20 are waiting on X, 10 s each.</text>
<text class="t2" x="36" y="168">Calls to Y queue, then time out.</text>
<rect class="w2" x="20" y="214" width="140" height="44" rx="6"/>
<text x="90" y="241" text-anchor="middle">X: slow</text>
<rect class="box" x="190" y="214" width="140" height="44" rx="6"/>
<text x="260" y="241" text-anchor="middle">Y: healthy, idle</text>
<path class="edge" d="M90 186L90 212" marker-end="url(#bulkhead-a)"/>
<path class="edge dash" d="M260 186V212"/>
<text class="th" x="390" y="22">Separate limits of 10 and 10</text>
<rect class="box" x="390" y="36" width="310" height="150" rx="8"/>
<text class="t2" x="406" y="60">service A</text>
<rect class="w2" x="406" y="72" width="20" height="20" rx="3"/>
<text class="t2" x="416" y="87" text-anchor="middle">X</text>
<rect class="w2" x="430" y="72" width="20" height="20" rx="3"/>
<text class="t2" x="440" y="87" text-anchor="middle">X</text>
<rect class="w2" x="454" y="72" width="20" height="20" rx="3"/>
<text class="t2" x="464" y="87" text-anchor="middle">X</text>
<rect class="w2" x="478" y="72" width="20" height="20" rx="3"/>
<text class="t2" x="488" y="87" text-anchor="middle">X</text>
<rect class="w2" x="502" y="72" width="20" height="20" rx="3"/>
<text class="t2" x="512" y="87" text-anchor="middle">X</text>
<rect class="w2" x="406" y="96" width="20" height="20" rx="3"/>
<text class="t2" x="416" y="111" text-anchor="middle">X</text>
<rect class="w2" x="430" y="96" width="20" height="20" rx="3"/>
<text class="t2" x="440" y="111" text-anchor="middle">X</text>
<rect class="w2" x="454" y="96" width="20" height="20" rx="3"/>
<text class="t2" x="464" y="111" text-anchor="middle">X</text>
<rect class="w2" x="478" y="96" width="20" height="20" rx="3"/>
<text class="t2" x="488" y="111" text-anchor="middle">X</text>
<rect class="w2" x="502" y="96" width="20" height="20" rx="3"/>
<text class="t2" x="512" y="111" text-anchor="middle">X</text>
<rect class="w1" x="554" y="72" width="20" height="20" rx="3"/>
<text class="t2" x="564" y="87" text-anchor="middle">Y</text>
<rect class="w1" x="578" y="72" width="20" height="20" rx="3"/>
<text class="t2" x="588" y="87" text-anchor="middle">Y</text>
<rect class="w1" x="602" y="72" width="20" height="20" rx="3"/>
<text class="t2" x="612" y="87" text-anchor="middle">Y</text>
<rect class="w1" x="626" y="72" width="20" height="20" rx="3"/>
<text class="t2" x="636" y="87" text-anchor="middle">Y</text>
<rect class="w1" x="650" y="72" width="20" height="20" rx="3"/>
<text class="t2" x="660" y="87" text-anchor="middle">Y</text>
<rect class="w1" x="554" y="96" width="20" height="20" rx="3"/>
<text class="t2" x="564" y="111" text-anchor="middle">Y</text>
<rect class="w1" x="578" y="96" width="20" height="20" rx="3"/>
<text class="t2" x="588" y="111" text-anchor="middle">Y</text>
<rect class="w1" x="602" y="96" width="20" height="20" rx="3"/>
<text class="t2" x="612" y="111" text-anchor="middle">Y</text>
<rect class="w1" x="626" y="96" width="20" height="20" rx="3"/>
<text class="t2" x="636" y="111" text-anchor="middle">Y</text>
<rect class="w1" x="650" y="96" width="20" height="20" rx="3"/>
<text class="t2" x="660" y="111" text-anchor="middle">Y</text>
<text class="t2" x="406" y="148">Full: new X calls</text>
<text class="t2" x="406" y="168">fail at once</text>
<text class="t2" x="554" y="148">Y calls run</text>
<text class="t2" x="554" y="168">as normal</text>
<rect class="w2" x="390" y="214" width="140" height="44" rx="6"/>
<text x="460" y="241" text-anchor="middle">X: slow</text>
<rect class="w1" x="560" y="214" width="140" height="44" rx="6"/>
<text x="630" y="241" text-anchor="middle">Y: healthy</text>
<path class="edge" d="M460 186L460 212" marker-end="url(#bulkhead-a)"/>
<path class="edge" d="M630 186L630 212" marker-end="url(#bulkhead-a)"/>
</svg>
<figcaption>If X slows from 50 ms to 10 s, a shared pool of 20 workers can complete only 2 calls per second, whatever they are for. Splitting the pool sacrifices the X calls, which were failing anyway, and saves the Y calls.</figcaption>
</figure>

```python
import asyncio

class BulkheadFull(Exception):
    pass

class Bulkhead:
    """Cap concurrent calls into one dependency, with a small bounded wait queue."""
    def __init__(self, max_concurrent=10, max_waiting=0):
        self._sem = asyncio.Semaphore(max_concurrent)
        self._max_waiting, self._waiting = max_waiting, 0

    async def run(self, fn, *args):
        if self._sem.locked() and self._waiting >= self._max_waiting:
            raise BulkheadFull()            # reject rather than queue without bound
        self._waiting += 1
        try:
            await self._sem.acquire()
        finally:
            self._waiting -= 1
        try:
            return await fn(*args)
        finally:
            self._sem.release()

payments = Bulkhead(max_concurrent=10)
inventory = Bulkhead(max_concurrent=20, max_waiting=5)
```

**Sizing.** Little's Law gives the concurrency a dependency needs at a target throughput $\lambda$ and latency $L$:

$$
\text{concurrency} = \lambda \cdot L
$$

At 200 requests per second and 50 ms, that is 10 permits. Add headroom for latency variance, but not so much that one dependency can take most of the service's capacity.

**Adaptive concurrency limits** remove the need to guess. Following TCP congestion control, the limit rises while latency stays near its minimum and falls when latency increases, which indicates queuing. Netflix's `concurrency-limits` library and Envoy's adaptive concurrency filter do this. Fixed bulkheads also exist at the infrastructure level: Kubernetes CPU and memory limits, separate connection pools per database, and Envoy's `maxConnections` and `maxPendingRequests`.

## Overload: Load Shedding and Metastable Failures

A service offered more work than it can handle should reject the excess quickly. Queuing it is the worst option: a queue does not add capacity, it only makes every request wait, and once the wait passes the callers' timeout all of the work is wasted. The numbers are unforgiving. A service with a capacity of 100 requests per second and a 1 s client timeout has nothing useful to do with a queue longer than 100.

- **Load shedding.** When a utilization signal (in-flight requests, queue delay, CPU) crosses a threshold, reject new requests at the door with `503` or `429`. Rejecting 10% of requests quickly is better than serving 100% slowly.
- **Priority-aware shedding.** Tag requests by criticality (user-facing checkout above background batch jobs above prefetch) and shed from the bottom. Google's SRE practice and Envoy's overload manager both work this way.
- **Queue-age limits.** Drop queued requests older than the client's timeout, and consider LIFO service under overload so the newest requests, whose callers are still waiting, are served first.
- **Backpressure.** In streaming and messaging systems, a slow consumer should slow the producer (bounded queues, reactive-streams demand signalling, gRPC flow control) instead of buffering without limit.
- **Rate limiting.** A per-client token bucket stops a single tenant from causing overload. It complements load shedding, which protects the server regardless of who sends the traffic.

### Metastable failures

A **metastable failure** is an overload that outlives its cause. A trigger (a load spike, a cache flush, a brief loss of capacity, a bad deployment) pushes the system into a degraded state, and a feedback loop keeps it there after the trigger is gone. The retry storm in the lab above is the most common loop. Huang et al. ("Metastable Failures in the Wild", OSDI 2022) studied public incident reports from 11 organizations and found the retry policy to be a sustaining effect in more than half of them, with reported outages lasting from 1.5 to 73.5 hours.

<figure class="fig">
<svg viewBox="0 0 720 290" role="img" aria-label="Share of requests served after a spike against normal load, for four client policies">
<path class="grid" d="M64 240L634 240"/>
<text class="t2" x="56" y="244" text-anchor="end">0%</text>
<path class="grid" d="M64 190L634 190"/>
<text class="t2" x="56" y="194" text-anchor="end">25%</text>
<path class="grid" d="M64 140L634 140"/>
<text class="t2" x="56" y="144" text-anchor="end">50%</text>
<path class="grid" d="M64 90L634 90"/>
<text class="t2" x="56" y="94" text-anchor="end">75%</text>
<path class="grid" d="M64 40L634 40"/>
<text class="t2" x="56" y="44" text-anchor="end">100%</text>
<text class="t2" x="64" y="258" text-anchor="middle">0</text>
<text class="t2" x="184" y="258" text-anchor="middle">20</text>
<text class="t2" x="304" y="258" text-anchor="middle">40</text>
<text class="t2" x="424" y="258" text-anchor="middle">60</text>
<text class="t2" x="544" y="258" text-anchor="middle">80</text>
<path class="axis" d="M64 240L634 240"/>
<text class="t2" x="349" y="280" text-anchor="middle">normal load (requests per second; capacity is 100)</text>
<text class="t2" x="64" y="20">requests served in time, 70 to 90 s after the spike</text>
<path class="s3" d="M94.0 40.2L124.0 40.0L154.0 40.2L184.0 40.2L214.0 40.4L244.0 40.0L274.0 40.0L304.0 40.0L334.0 40.2L364.0 40.0L394.0 40.0L424.0 40.0L454.0 40.0L484.0 40.2L514.0 40.2L544.0 40.0L574.0 40.0L604.0 40.2L634.0 40.2"/>
<path class="s1" d="M94.0 40.4L124.0 40.0L154.0 40.2L184.0 40.0L214.0 40.4L244.0 40.0L274.0 40.0L304.0 40.0L334.0 40.2L364.0 40.0L394.0 40.0L424.0 40.0L454.0 40.2L484.0 40.0L514.0 40.2L544.0 40.2L574.0 40.0L604.0 224.8L634.0 240.0"/>
<path class="s4" d="M94.0 40.0L124.0 40.2L154.0 40.0L184.0 40.0L214.0 40.4L244.0 40.0L274.0 40.0L304.0 40.0L334.0 40.2L364.0 40.2L394.0 40.0L424.0 40.0L454.0 40.2L484.0 40.2L514.0 69.6L544.0 240.0L574.0 240.0L604.0 240.0L634.0 240.0"/>
<path class="s2" d="M94.0 110.6L124.0 240.0L154.0 240.0L184.0 240.0L214.0 240.0L244.0 240.0L274.0 240.0L304.0 240.0L334.0 240.0L364.0 240.0L394.0 240.0L424.0 240.0L454.0 240.0L484.0 240.0L514.0 240.0L544.0 240.0L574.0 240.0L604.0 240.0L634.0 240.0"/>
<text class="th" x="142" y="130">retry 3 times at once</text>
<text class="t2" x="142" y="147">does not recover even at 10</text>
<text class="th" x="512" y="130" text-anchor="end">10% budget</text>
<text class="t2" x="512" y="147" text-anchor="end">fails above 70</text>
<text class="th" x="606" y="130">no retries</text>
<text class="t2" x="606" y="147">fails above 85</text>
<text class="th" x="642" y="44">circuit</text>
<text class="th" x="642" y="60">breaker</text>
</svg>
<figcaption>What a ten-second spike to 200 requests per second leaves behind (the lab above, 12 runs per point). Without a spike every one of these policies serves nearly everything up to 90 requests per second. The retry policy decides how much of that range is safe after a disturbance, and the unsafe part looks perfectly healthy until one arrives.</figcaption>
</figure>

Retries are not required. On 20 October 2025 in AWS's us-east-1 region, the EC2 subsystem that holds leases on physical hosts lost access to DynamoDB for about two and a half hours. When DynamoDB returned, so many leases had expired that renewals timed out before they finished and were queued again. AWS's [summary](https://aws.amazon.com/message/101925/) calls the state "congestive collapse". It lasted from 2:25 to 5:28 AM PDT and ended only when engineers throttled incoming work and restarted hosts to clear their queues.

That is the general shape of the remedy: **reduce load far below normal until the backlog is gone, then restore it gradually.** Restoring the original load is not enough, and adding capacity helps only if the new capacity exceeds the amplified load.

The defenses are the patterns on this page applied together: retry budgets, load shedding at the server, circuit breakers at the client, caches that tolerate a cold start (request coalescing, serving stale data), and a normal load inside the range from which the system recovers. That range has to be measured, because the system looks healthy outside it. [Stress tests](testing-distributed-systems.html#load-and-stress-testing) should include a spike and then watch what happens *after* it.

## Health Checks

A **health check** is an endpoint that lets an orchestrator or load balancer decide what to do with an instance: route traffic to it, stop routing to it, or restart it. There are three kinds, and conflating them causes outages.

| Probe | Question | Action on failure | Check dependencies? |
|-------|----------|-------------------|---------------------|
| Liveness | Is this process stuck (deadlocked, wedged event loop)? | Restart the container | **No** |
| Readiness | Should this instance receive traffic now? | Remove it from load balancing; do not restart | Only what is specific to this instance |
| Startup | Has slow initialization finished? | Hold off liveness and readiness checks until it has | Initialization steps only |

**Never check shared dependencies in liveness.** If liveness checks the database and the database has a problem, every pod fails liveness at once and Kubernetes restarts all of them. A dependency outage the service could have survived becomes a full outage caused by the restarts.

**Be careful with shared dependencies in readiness, too.** If every replica reports not-ready when the shared database is down, the Service has no endpoints and clients get connection errors instead of a fast, meaningful `503` or a degraded response. Readiness should reflect whether *this instance* can serve: warm-up complete, not draining, its own connection pool healthy. Handle shared-dependency outages with circuit breakers and fallbacks.

**Readiness also controls graceful shutdown.** On `SIGTERM`, stop reporting ready, keep serving in-flight and newly routed requests for a few seconds while endpoint removal propagates to load balancers (a `preStop` sleep is the usual approach), then drain and exit before `terminationGracePeriodSeconds` expires.

```python
from flask import Flask, jsonify

app = Flask(__name__)
state = {"started": False, "draining": False}

@app.get("/livez")      # liveness: the process can respond at all
def livez():
    return jsonify(status="ok")

@app.get("/readyz")     # readiness: this instance should receive traffic
def readyz():
    if not state["started"] or state["draining"] or not local_pool_healthy():
        return jsonify(status="not_ready"), 503
    return jsonify(status="ready")

@app.get("/startupz")   # startup: initialization finished
def startupz():
    return (jsonify(status="started"), 200) if state["started"] else (jsonify(status="starting"), 503)
```

```yaml
startupProbe:
  httpGet: { path: /startupz, port: 8080 }
  periodSeconds: 5
  failureThreshold: 30        # up to 150 s to start before liveness takes over
livenessProbe:
  httpGet: { path: /livez, port: 8080 }
  periodSeconds: 10
  failureThreshold: 3
readinessProbe:
  httpGet: { path: /readyz, port: 8080 }
  periodSeconds: 5
  failureThreshold: 2
lifecycle:
  preStop:
    sleep: { seconds: 5 }     # let endpoint removal propagate before shutdown
```

Kubernetes also supports native gRPC probes (`grpc:` with a port), which call the standard `grpc.health.v1.Health` service, so gRPC servers do not need an HTTP sidecar endpoint. The `sleep` action for `preStop` needs no shell or `sleep` binary in the image; it has been enabled by default since Kubernetes 1.30. Health checks also drive [service discovery](service-discovery.html#health-checking-integration): an instance that fails readiness is removed from the endpoints that callers see.

## Idempotency

An operation is **idempotent** if performing it several times has the same effect as performing it once. Retries, at-least-once message delivery, and saga compensations all depend on it. A caller whose request timed out cannot know whether the request executed, so it must be able to send it again safely.

Some operations are idempotent by nature: `SET balance = 100`, `DELETE /users/42`, a `PUT` of a full resource. Others are not: `balance += 50`, "send email", "charge card", a `POST` that creates a resource. For those, the client attaches an **idempotency key**, a unique identifier for the *logical* operation, and the server stores the outcome under that key.

```mermaid
flowchart TD
    R["POST /charges<br/>Idempotency-Key: K"] --> Q{"Key K stored?"}
    Q -- no --> Claim["Claim K atomically<br/>(status: in progress)"]
    Claim --> Exec["Execute once;<br/>store response under K"]
    Exec --> Resp["Return response"]
    Q -- "yes, completed" --> Fp{"Same request<br/>fingerprint?"}
    Fp -- yes --> Replay["Replay stored response"]
    Fp -- no --> E422["422: key reused<br/>with a different request"]
    Q -- "yes, in progress" --> E409["409: retry later"]
```

The simplest correct store is a table in the same database as the side effect, written in the same transaction:

```python
import hashlib, json

# CREATE TABLE idempotency (key text PRIMARY KEY, fingerprint text NOT NULL,
#                           response jsonb, created_at timestamptz DEFAULT now());

class KeyReused(Exception):
    """Same key, different request: answer 422."""

async def execute_once(conn, key: str, body: dict, operation):
    """conn: an asyncpg connection at READ COMMITTED. operation(conn) does its writes on it."""
    fingerprint = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    async with conn.transaction():
        claimed = await conn.fetchval(
            "INSERT INTO idempotency (key, fingerprint) VALUES ($1, $2) "
            "ON CONFLICT DO NOTHING RETURNING key", key, fingerprint)
        if claimed is None:                       # someone committed this key before us
            row = await conn.fetchrow(
                "SELECT fingerprint, response FROM idempotency WHERE key = $1", key)
            if row["fingerprint"] != fingerprint:
                raise KeyReused(key)
            return json.loads(row["response"])
        response = await operation(conn)
        await conn.execute("UPDATE idempotency SET response = $2 WHERE key = $1",
                           key, json.dumps(response))
        return response
```

The database does the hard part. If two copies of a request arrive together, the second `INSERT` waits for the first transaction. If that one commits, the second replays its response; if it rolls back or its process dies, the claim disappears with it and the second runs the operation. There is no "in progress" state to clean up, and no window between doing the work and recording it.

**Practical notes.**

- **Clients generate the key**, for example a UUID per user action. Retries of that action reuse the key, and a new action gets a new one.
- **When the effect is outside the database** (a card charge, an email), no transaction covers both. Pass the key on to the external service if it accepts one. Otherwise store an explicit "in progress" record first, answer `409` to duplicates, and reconcile records that stay in progress. A key kept in a separate Redis has the same gap.
- **Do not delete the key when an attempt fails with an unknown outcome.** A timeout from the payment provider does not mean that the charge failed.
- **Standards.** Stripe popularized the `Idempotency-Key` header, and many payment APIs use it. The IETF HTTPAPI working group's `draft-ietf-httpapi-idempotency-key-header` standardizes it but was still a working-group Internet-Draft (revision 09) in December 2026.
- **Message consumers** get the same effect by recording each processed message ID in the same transaction as the consumer's state change (the *inbox* pattern), which gives effectively-once processing on top of at-least-once delivery. See [Event-Driven Patterns](../event-driven/patterns.html).

## The Saga Pattern and Compensation

A single ACID transaction cannot span several services' databases, and two-phase commit blocks when its coordinator fails. A **saga** replaces the distributed transaction with a sequence of local transactions, one per service. Each step $T_i$ has a **compensating action** $C_i$ that semantically undoes it. If step $T_{k+1}$ fails, the saga runs $C_k, \ldots, C_1$ in reverse order.

A compensation is not a rollback, because the local transaction has already committed. It is a new business action that counteracts the first: a refund rather than an "un-charge", a cancellation notice rather than an "un-send". Other transactions can see the intermediate states, so sagas are eventually consistent rather than isolated.

```mermaid
flowchart LR
    T1["T1: create order<br/>(compensatable)"] --> T2["T2: reserve inventory<br/>(compensatable)"]
    T2 --> T3["T3: charge card<br/>(pivot)"]
    T3 --> T4["T4: ship<br/>(retriable)"]
    T4 --> Done["Completed"]
    T3 -.->|fails| C2["C2: release inventory"]
    C2 --> C1["C1: cancel order"]
    C1 --> Ab["Aborted"]
```

**Order the steps by reversibility.** Chris Richardson's taxonomy classifies steps as follows:

- **Compensatable** steps can be undone. They go first.
- The **pivot** step is the point of no return. If it succeeds, the saga will complete.
- **Retriable** steps come after the pivot and must eventually succeed, so they are retried until they do.

In the diagram, inventory is *reserved* before the card is charged and shipping happens last, because a reservation can be released but a shipped package cannot be recalled.

**Coordination styles.**

- **Orchestration.** A coordinator issues each step and runs compensations on failure. Saga state lives in one place, which makes it easier to observe and debug.
- **Choreography.** Each service reacts to the previous service's events. Coupling is lower, but the saga's logic is spread across services.

**Durable execution** engines such as Temporal, Restate, DBOS, AWS Step Functions, and Azure Durable Functions have become the usual way to run orchestrated sagas. They persist workflow state after every step, so a crashed orchestrator resumes where it stopped instead of leaving a half-compensated transaction. See [Microservices and Event-Driven Architecture](microservices-and-event-driven.html#durable-execution).

```python
class SagaFailed(Exception):
    pass

async def run_saga(compensatable, pivot, retriable, ctx: dict):
    """compensatable: list of (action, compensation). All are coroutines taking ctx.
    A real orchestrator persists its position after each step so it can resume after a crash."""
    undo = []
    try:
        for action, compensate in compensatable:
            undo.append(compensate)            # before the call: a timeout may hide a success
            await action(ctx)
        await pivot(ctx)
    except Exception as exc:
        for compensate in reversed(undo):
            await retry_until_done(compensate, ctx)
        raise SagaFailed() from exc
    for action in retriable:                   # past the point of no return: only forward
        await retry_until_done(action, ctx)

# await run_saga(
#     compensatable=[(create_order, cancel_order), (reserve_inventory, release_inventory)],
#     pivot=charge_card,
#     retriable=[ship_order], ctx={"cart_id": 42})
```

If the pivot itself times out, its outcome is unknown, and compensating would cancel an order that may have been paid for. Query the payment by its idempotency key before deciding, or register a refund that does nothing when no charge exists.

**Compensations must be idempotent and retriable.** A compensation can fail, run twice, or run for a step that never took effect, so `release_inventory` must look up the reservation by the order ID and do nothing if there is none. Because sagas are not isolated, add countermeasures where intermediate states cause harm. A *semantic lock*, for example, marks an order `PENDING` so other operations treat it with care until the saga ends. [Distributed Transactions](../technology/database-design/distributed-transactions.html) and [Event-Driven Patterns](../event-driven/patterns.html#the-saga-pattern) cover the pattern from the database and event-driven perspectives.

## Distributed Locks

A **distributed lock** gives mutual exclusion across machines: at most one holder at a time. Locks are used to stop two workers from doing the same job, to serialize access to an external resource, or to protect an operation that cannot be made idempotent.

First decide what the lock is for. If it only saves work (two workers rendering the same thumbnail), an occasional double grant is harmless and a simple Redis key will do. If correctness depends on it, the lock alone is not enough, as shown below. A usable lock needs three properties:

1. **Mutual exclusion:** at most one holder at a time, as far as the lock service knows.
2. **Liveness:** a crashed holder cannot block everyone forever. Locks are **leases** with a TTL.
3. **Safe release:** a holder may delete only its own lock, never one that expired and was granted to someone else. This needs a unique token per acquisition and an atomic compare-and-delete.

```python
import uuid

RELEASE = """
if redis.call('get', KEYS[1]) == ARGV[1] then
  return redis.call('del', KEYS[1])
end
return 0
"""

class RedisLease:
    def __init__(self, redis, key, ttl_ms=10_000):
        self.redis, self.key, self.ttl_ms = redis, key, ttl_ms
        self.token = str(uuid.uuid4())

    def acquire(self) -> bool:
        # SET NX PX: create only if absent, with an expiry
        return bool(self.redis.set(self.key, self.token, nx=True, px=self.ttl_ms))

    def release(self) -> bool:
        # Atomic compare-and-delete in Lua: never delete someone else's lease
        return self.redis.eval(RELEASE, 1, self.key, self.token) == 1
```

(`redis-py` ships an equivalent `redis.lock.Lock`. The same code works against Valkey, the Linux Foundation fork of Redis.)

**Leases alone are not safe.** Suppose the holder pauses (a GC pause, VM migration, or page fault) for longer than the TTL. The lease expires, a second client acquires it, and the first client resumes and writes while still believing it holds the lock. No lease-based lock prevents this on its own. The fix is a **fencing token**: the lock service issues a number that increases with every grant, the client sends it with each write, and the protected resource rejects any token lower than the highest it has already seen.

```mermaid
sequenceDiagram
    participant A as Client A
    participant L as Lock service
    participant B as Client B
    participant S as Storage
    A->>L: acquire
    L-->>A: granted, token 33
    Note over A: long GC pause, lease expires
    B->>L: acquire
    L-->>B: granted, token 34
    B->>S: write (token 34)
    S-->>B: ok, highest seen is now 34
    A->>S: write (token 33)
    S--xA: rejected (33 is older than 34)
```

Choosing a lock service:

| Option | Safety | Notes |
|--------|--------|-------|
| Single Redis/Valkey node | Efficiency only | Fast; a failover to an async replica can hand the same lock to two clients. Fine for deduplicating best-effort work. |
| Redlock (majority of independent Redis nodes) | Disputed | Kleppmann's 2016 critique argued it depends on timing assumptions and provides no fencing tokens; Sanfilippo (antirez) disputed this. Avoid it where correctness matters. |
| etcd, ZooKeeper, Consul | Correctness | Linearizable, lease-based. etcd's revision number, ZooKeeper's `zxid`, and a Consul session's lock index can serve as fencing tokens. |
| Database locks (PostgreSQL `pg_advisory_lock`, `SELECT ... FOR UPDATE`) | Correctness within that database | Often the simplest choice when the protected state lives in the same database. |
| Conditional writes (DynamoDB condition expressions, S3 `If-None-Match` and `If-Match`, added in 2024) | Correctness | Compare-and-set on the storage itself, usable for leases and leader election without running a coordinator. |

The most robust option is to make the protected operation [idempotent](#idempotency) or version-checked on the storage side, so an occasional double acquisition does no harm.

## Leader Election

Many tasks need exactly one active instance: one scheduler so cron jobs do not run twice, one writer per partition, one controller reconciling a resource. **Leader election** chooses that instance and replaces it automatically when it fails. In effect it is a distributed lock that is held continuously: the leader holds a lease and renews it, and when renewal stops because of a crash or partition, another candidate takes over.

```mermaid
stateDiagram-v2
    [*] --> Candidate
    Candidate --> Leader: create lease key (key absent)
    Candidate --> Follower: key exists, watch it
    Follower --> Candidate: key deleted or lease expired
    Leader --> Leader: renew lease (keepalive)
    Leader --> Follower: renewal fails, so stop leader work<br/>before the lease can expire
```

Use a coordination service rather than writing the election logic yourself. etcd's Go client provides a ready-made election built on a lease and an atomic create-if-absent transaction:

```go
import (
    "context"

    clientv3 "go.etcd.io/etcd/client/v3"
    "go.etcd.io/etcd/client/v3/concurrency"
)

func runForLeader(ctx context.Context, cli *clientv3.Client, id string, lead func(context.Context)) error {
    sess, err := concurrency.NewSession(cli, concurrency.WithTTL(10)) // lease, kept alive automatically
    if err != nil {
        return err
    }
    defer sess.Close()

    e := concurrency.NewElection(sess, "/election/scheduler")
    if err := e.Campaign(ctx, id); err != nil { // blocks until this node is leader
        return err
    }
    leaderCtx, cancel := context.WithCancel(ctx)
    go func() { <-sess.Done(); cancel() }() // lease lost: stop acting as leader
    lead(leaderCtx)
    return e.Resign(context.Background())
}
```

On Kubernetes, controllers use **Lease** objects (`coordination.k8s.io/v1`) through client-go's `leaderelection` package, which is how `kube-controller-manager`, `kube-scheduler`, and most operators ensure only one active replica. Coordinated leader election, which lets the control plane choose among `LeaseCandidate` objects and prefer the oldest version during upgrades, has been beta since Kubernetes 1.33 and was still off by default in 1.38 (December 2026).

**Split brain.** A leader cut off by a partition may keep acting as leader until it notices its lease has expired, and by then a new leader may already exist. Two safeguards are needed:

- Require a **majority** to win, so a minority partition cannot elect a leader. Consensus-backed stores do this for you.
- Use the leader's term or lease revision as a **fencing token** on every write, as in [Distributed Locks](#distributed-locks), so the deposed leader's writes are rejected.

A leader should also stop leader work *before* its lease could have expired, allowing for clock drift. Raft and Paxos handle election inside the protocol with terms and majority votes. See [Consensus and Coordination](consensus-and-coordination.html#leader-election).

## Graceful Degradation

**Graceful degradation** means that under stress or partial failure, a system gives up quality before it gives up service, returning a slightly worse response instead of an error page.

Tactics:

- **Fallbacks.** When a breaker is open or a call fails, return a cached value, a default, or a reduced response. A product page can still show without its "customers also bought" panel.
- **Serve stale data.** Slightly stale cached data is usually better than none. HTTP's `stale-if-error` and `stale-while-revalidate` cache directives (RFC 5861) express this for CDNs and proxies.
- **Kill switches.** Feature flags that turn off expensive, non-essential features (personalization, live recommendations) under load to protect the core path.
- **Reduced fidelity.** Lower-resolution images, fewer search results, approximate counts.
- **Static fallback.** A cached or static version of the page served from the CDN when the origin is down.

```python
async def recommendations(user_id, breaker, cache):
    """A non-critical dependency: degrade instead of failing the page."""
    try:
        return await breaker.call(fetch_personalized, user_id)
    except (CircuitOpen, TimeoutError, ConnectionError):
        if (cached := await cache.get(f"recs:{user_id}")) is not None:
            return cached              # stale but useful
        return POPULAR_ITEMS           # generic fallback
```

Classify every dependency as **critical** (its failure must surface: checkout cannot succeed if payment is down) or **non-critical** (its failure must be hidden: a recommendations outage should not affect checkout). Build and test the fallback path before an incident needs it. An untested fallback often fails when first used, for example because it depends on the same cache that just went down.

## Combining the Patterns

A reasonable default for an outbound call: a per-attempt **timeout**, a **circuit breaker**, a budgeted **retry with jitter** (only if the operation is idempotent), an overall **deadline**, a **concurrency limit**, and a **fallback** where the dependency is non-critical. On the server side: a bounded queue, a check of the remaining deadline before expensive work, and idempotency keys on every write that may be retried. Then check that the combination behaves as intended under injected faults (see [chaos engineering](testing-distributed-systems.html#chaos-engineering)), and watch breaker state, retry rate, and shed-request counts on the service's [dashboards](observability.html).

## See also

- [Failure Detection](failure-detection.html): heartbeats, timeouts, and phi-accrual detectors behind "is it dead?"
- [Testing Distributed Systems](testing-distributed-systems.html): fault injection, chaos engineering, and load testing
- [Microservices and Event-Driven Architecture](microservices-and-event-driven.html): where these patterns sit in a service architecture
- [Event-Driven Patterns](../event-driven/patterns.html): sagas, inbox and outbox in detail
- [Distributed Transactions](../technology/database-design/distributed-transactions.html): the same problems from the database side
