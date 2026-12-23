---
layout: docs
title: "Event-Driven Architecture"
description: "Events and commands, choreography and orchestration, and what asynchronous decoupling buys and costs."
permalink: /docs/event-driven/
---

In an **event-driven architecture (EDA)**, components communicate by announcing that *something happened* rather than by calling each other to *make something happen*. A producer publishes an event such as "order placed" or "payment captured" to a broker, and any number of consumers react on their own schedule without the producer knowing who they are. That inversion is the source of EDA's decoupling, elasticity, and resilience, and also of its hardest problems: eventual consistency, duplicate and out-of-order delivery, and flows that no single service owns. This page gives you the vocabulary and the trade-offs; [message brokers](message-brokers.html) and [event-driven patterns](patterns.html) go into the machinery.

## Request-Driven vs. Event-Driven

In a request-driven system, control flows by command: service A calls B and waits, B calls C and waits, and the chain is only as available as its weakest link. Event-driven architecture replaces the call chain with a stream of facts. Components publish immutable records of what happened, and other components subscribe to the ones they care about.

```mermaid
flowchart LR
    subgraph Sync["Request-driven: a call chain"]
        direction LR
        O1["Order"] -->|"call, wait"| P1["Payment"]
        P1 -->|"call, wait"| I1["Inventory"]
        I1 -->|"call, wait"| E1["Email"]
    end
    subgraph Async["Event-driven: a stream of facts"]
        direction LR
        O2["Order"] -->|"OrderPlaced"| B[("Broker")]
        B --> P2["Payment"]
        B --> I2["Inventory"]
        B --> E2["Email"]
    end
```

In the call chain, an outage in Email fails the whole order and every added step adds latency. Availability multiplies: four services that are each up 99.9% of the time give a chain that is up $0.999^4 = 99.6\%$, about 2.9 hours of failed orders in a 30-day month instead of 43 minutes. In the event-driven version, Order returns as soon as the event is durably stored, and a failed Email service only delays emails.

## Events vs. Commands

The most important distinction in this area is between an **event** and a **command**. Both are messages, but they carry opposite intent, and confusing them is the most common way event-driven designs go wrong.

- A **command** is an imperative: *do this*. It is addressed to one handler, which owns the outcome and usually replies. `ChargeCard`, `SendEmail`, and `ReserveInventory` are commands. The sender depends on the receiver existing.
- An **event** is a notification: *this happened*. It is named in the past tense, addressed to no one, and expects no reply. `CardCharged`, `EmailSent`, and `InventoryReserved` are events. Whether zero or fifty consumers react is not the emitter's concern.

| Aspect | Command | Event |
|--------|---------|-------|
| **Intent** | "Do this" | "This happened" |
| **Naming** | Imperative (`ReserveSeat`) | Past tense (`SeatReserved`) |
| **Recipients** | Exactly one handler | Zero to many subscribers |
| **Coupling** | Sender knows the receiver | Emitter knows no one |
| **Reply** | Often expects a result | None |
| **Schema owned by** | The receiver (what it accepts) | The emitter (what it publishes) |
| **Can be rejected?** | Yes, by the handler | No; it already happened |
| **Adding a consumer** | Sender must route to it | Emitter is unchanged |

Commands keep coupling; events shed it. An "event" named in the imperative and aimed at one service, such as `OrderShipmentRequested` consumed only by shipping, is a command in disguise, and the disguise costs you the first time a second consumer appears. Both are legitimate: use commands where one party must act and own the result, and events where a fact should be broadcast. The discipline is naming each for what it is.

## What an Event Carries

Martin Fowler distinguishes several patterns that are all called "event-driven" but make different trade-offs:

| Pattern | Event contains | Consumers | Trade-off |
|---------|----------------|-----------|-----------|
| **Event notification** | A minimal signal: type, ID, timestamp | Call back to the source for details | Small, stable events; consumers re-couple through the callback |
| **Event-carried state transfer** | The changed state itself | Keep a local copy of the data they need | Consumers work when the source is down; data is duplicated and eventually consistent |
| **Event sourcing** | Every state change, as the system of record | Rebuild state by replaying events | Full history and audit trail; replay, versioning, and snapshots add complexity |
| **CQRS** | Events feed separate read models | Query-optimized projections | Reads and writes scale independently; read models lag the write side |

The first two concern *messages between services*; the last two concern *how a service stores its own state*. They combine freely. [Event-Driven Patterns](patterns.html) covers event sourcing, CQRS, and projections in depth.

Because events are an interface between teams, their shape is a public contract. Standard envelopes such as [CloudEvents](../api-design/async-and-events.html#describing-events-cloudevents) and a schema registry with compatibility rules keep producers and consumers evolving independently; see [Event Versioning & Schema Registry](patterns.html#event-versioning--schema-registry).

## Choreography vs. Orchestration

When a business process spans several services (place order, charge card, reserve stock, ship), someone has to drive the sequence. There are two answers.

**Choreography** has no conductor. Each service subscribes to the events it cares about, does its work, and emits its own event, which the next service listens for. The flow emerges from who listens to what. This maximizes decoupling and makes adding a reaction easy, but the end-to-end process exists only implicitly, spread across subscriptions, which makes it hard to see, monitor, and change.

**Orchestration** introduces a coordinator that holds the process definition explicitly. It sends commands, waits for replies, and decides what happens next, including **compensating** earlier steps when a later one fails. The flow lives in one place where it can be read and monitored, at the cost of a central component coupled to every step. **Durable execution** engines such as Temporal, Restate, and AWS Step Functions have made orchestration much cheaper to build correctly, because they persist the workflow's progress and resume it after crashes; see [Durable Execution](../distributed-systems/microservices-and-event-driven.html#durable-execution).

<figure class="fig">
<svg viewBox="0 0 720 290" role="img" aria-label="The same order process choreographed through a broker and driven by an orchestrator">
  <defs><marker id="ar-ed-topologies" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0 10 5 0 10z"/></marker></defs>
  <text x="170" y="16" class="th" text-anchor="middle">Choreography: events</text>
  <text x="545" y="16" class="th" text-anchor="middle">Orchestration: commands and replies</text>
  <path class="grid" d="M360 0V290"/>
  <rect class="hot" x="20" y="128" width="310" height="34" rx="5"/>
  <text x="175" y="150" class="th" text-anchor="middle">Broker</text>
  <rect class="w1" x="20" y="40" width="100" height="34" rx="5"/>
  <text x="70" y="62" text-anchor="middle">Order</text>
  <path class="edge" d="M52 76V126" marker-end="url(#ar-ed-topologies)"/>
  <rect class="w1" x="125" y="40" width="100" height="34" rx="5"/>
  <text x="175" y="62" text-anchor="middle">Payment</text>
  <path class="edge" d="M157 76V126" marker-end="url(#ar-ed-topologies)"/>
  <path class="edge dash" d="M197 128V78" marker-end="url(#ar-ed-topologies)"/>
  <rect class="w1" x="230" y="40" width="100" height="34" rx="5"/>
  <text x="280" y="62" text-anchor="middle">Warehouse</text>
  <path class="edge" d="M262 76V126" marker-end="url(#ar-ed-topologies)"/>
  <path class="edge dash" d="M302 128V78" marker-end="url(#ar-ed-topologies)"/>
  <text x="20" y="182" class="t2">OrderPlaced</text>
  <text x="125" y="182" class="t2">CardCharged</text>
  <text x="230" y="182" class="t2">StockReserved</text>
  <text x="20" y="200" class="t2">published in this order, left to right</text>
  <rect class="box" x="70" y="238" width="100" height="34" rx="5"/>
  <text x="120" y="260" text-anchor="middle">Email</text>
  <path class="edge dash" d="M120 206V236" marker-end="url(#ar-ed-topologies)"/>
  <rect class="box" x="190" y="238" width="100" height="34" rx="5"/>
  <text x="240" y="260" text-anchor="middle">Analytics</text>
  <path class="edge dash" d="M240 206V236" marker-end="url(#ar-ed-topologies)"/>
  <rect class="hot" x="480" y="122" width="130" height="46" rx="5"/>
  <text x="545" y="142" class="th" text-anchor="middle">Coordinator</text>
  <text x="545" y="159" class="t2" text-anchor="middle">holds the flow</text>
  <rect class="w1" x="385" y="50" width="100" height="34" rx="5"/>
  <text x="435" y="72" text-anchor="middle">Payment</text>
  <path class="edge" d="M500 122 460 86" marker-end="url(#ar-ed-topologies)"/>
  <path class="edge dash" d="M476 86 516 119" marker-end="url(#ar-ed-topologies)"/>
  <text x="435" y="43" class="t2" text-anchor="middle">1 ChargeCard</text>
  <rect class="w1" x="605" y="50" width="100" height="34" rx="5"/>
  <text x="655" y="72" text-anchor="middle">Warehouse</text>
  <path class="edge" d="M590 122 630 86" marker-end="url(#ar-ed-topologies)"/>
  <path class="edge dash" d="M646 86 606 119" marker-end="url(#ar-ed-topologies)"/>
  <text x="655" y="43" class="t2" text-anchor="middle">2 ReserveStock</text>
  <rect class="w1" x="385" y="220" width="100" height="34" rx="5"/>
  <text x="435" y="242" text-anchor="middle">Shipping</text>
  <path class="edge" d="M500 168 460 218" marker-end="url(#ar-ed-topologies)"/>
  <path class="edge dash" d="M476 218 516 171" marker-end="url(#ar-ed-topologies)"/>
  <text x="435" y="272" class="t2" text-anchor="middle">3 BookShipment</text>
  <rect class="w1" x="605" y="220" width="100" height="34" rx="5"/>
  <text x="655" y="242" text-anchor="middle">Order</text>
  <path class="edge" d="M590 168 630 218" marker-end="url(#ar-ed-topologies)"/>
  <path class="edge dash" d="M646 218 606 171" marker-end="url(#ar-ed-topologies)"/>
  <text x="655" y="272" class="t2" text-anchor="middle">4 ConfirmOrder</text>
</svg>
<figcaption>The same process, two shapes. On the left no component knows the whole flow; it exists only in who subscribes to what. On the right the coordinator holds the flow, sees every reply and runs the undo steps, and is coupled to every participant.</figcaption>
</figure>

When the warehouse is out of stock, the orchestrator simply sends `RefundCard`. In the choreographed version, Payment reacts to `OrderPlaced`, Warehouse reacts to `CardCharged`, and on failure Warehouse emits `StockReservationFailed`, to which Payment reacts by refunding. Every service must know which failure events concern it, which is manageable for two steps and hard to follow for ten.

A useful rule of thumb is **choreograph the simple, orchestrate the complex**. Independent side effects ("when an order is placed, update analytics and send a receipt") suit choreography. A distributed transaction with ordering, timeouts, and compensation, the [saga](patterns.html#the-saga-pattern), is usually clearer as an orchestration; the patterns page [compares the two in detail](patterns.html#choreography-vs-orchestration). Many systems use both: choreography between bounded contexts, orchestration for the critical path inside one.

## Asynchronous Decoupling

The central benefit of event-driven design is **temporal decoupling**: producer and consumer need not be available at the same time. A synchronous caller is coupled to its callee in time, availability, and throughput. With a broker in between, the producer writes an event and returns; the broker holds it durably; the consumer processes it when ready, possibly after recovering from a crash.

<figure class="fig">
<svg viewBox="0 0 720 330" role="img" aria-label="Arrival rate, consumer rate and queue backlog during a sixty second traffic spike">
  <path class="grid" d="M70 130H690"/>
  <text x="62" y="134" class="t2" text-anchor="end">0</text>
  <path class="grid" d="M70 90H690"/>
  <text x="62" y="94" class="t2" text-anchor="end">400</text>
  <path class="grid" d="M70 30H690"/>
  <text x="62" y="34" class="t2" text-anchor="end">1,000</text>
  <text x="0" y="16" class="th">Messages per second</text>
  <path class="s1" d="M70 110H173.333V30H276.667V110H690"/>
  <path class="s3" d="M70 107H173.333V90H586.667V107H690"/>
  <text x="283.556" y="48">arriving</text>
  <text x="380" y="83">processed: capped at 400</text>
  <text x="0" y="170" class="th">Backlog (messages)</text>
  <path class="grid" d="M70 284H690"/>
  <text x="62" y="288" class="t2" text-anchor="end">0</text>
  <path class="grid" d="M70 234H690"/>
  <text x="62" y="238" class="t2" text-anchor="end">18,000</text>
  <path class="grid" d="M70 184H690"/>
  <text x="62" y="188" class="t2" text-anchor="end">36,000</text>
  <path class="w4" d="M173.333 284L276.667 184L586.667 284Z"/>
  <text x="328.333" y="186">36,000 at the end of the spike</text>
  <text x="70" y="304" class="t2" text-anchor="middle">0</text>
  <text x="173.333" y="304" class="t2" text-anchor="middle">60</text>
  <text x="276.667" y="304" class="t2" text-anchor="middle">120</text>
  <text x="380" y="304" class="t2" text-anchor="middle">180</text>
  <text x="483.333" y="304" class="t2" text-anchor="middle">240</text>
  <text x="586.667" y="304" class="t2" text-anchor="middle">300</text>
  <text x="690" y="304" class="t2" text-anchor="middle">360</text>
  <text x="380" y="324" class="t2" text-anchor="middle">seconds</text>
</svg>
<figcaption>A spike of 1,000 msg/s for 60 s against consumers that handle 400 msg/s. The backlog peaks at (1000 - 400) x 60 = 36,000 messages, then drains at 400 - 200 = 200 msg/s, which takes 180 s. A message that joins at the peak waits 36,000 / 400 = 90 s. A synchronous callee would have had to refuse or time out 60% of the spike.</figcaption>
</figure>

That change yields several properties:

1. **Load leveling.** A traffic spike lengthens the queue instead of overwhelming the downstream service, which drains it at a sustainable rate. The figure also shows the limit: buffering turns overload into delay, and if the arrival rate never drops below capacity the delay never stops growing.
2. **Failure isolation.** A crashed consumer does not affect the producer; events accumulate until it returns.
3. **Independent scaling.** Producers and consumers scale separately, and consumers can autoscale on backlog.
4. **Cheap fan-out.** New consumers attach without any change to the producer.
5. **Replay.** Log-based brokers retain events, so a new or fixed consumer can reprocess history to build or rebuild a view.

These gains have costs:

| Cost | Consequence | Mitigation |
|------|-------------|------------|
| **Eventual consistency** | The order exists before the invoice does; reads may be stale. | Design read paths and UIs to tolerate lag; show pending states. |
| **Duplicate delivery** | At-least-once delivery means the same event arrives more than once. | [Idempotent consumers](patterns.html#idempotent-consumers). |
| **Reordering** | Events for different keys interleave; retries and redelivery reorder. | Key by entity ID; carry version numbers and discard stale updates. |
| **Dual writes** | Updating a database and publishing an event are two operations that can partially fail. | The [transactional outbox](patterns.html#the-outbox--inbox-patterns) or change data capture. |
| **Lost traceability** | One user action becomes a cascade of events with no stack trace. | Correlation IDs and distributed tracing with context propagated in message headers ([Observability](../distributed-systems/observability.html)). |
| **Poison messages** | A message that always fails blocks its queue or partition. | Bounded retries and [dead-letter queues](message-brokers.html#dead-letter-queues). |

## When Event-Driven Is the Right Choice

Event-driven architecture is a tool, not a default. It fits well when there are **multiple independent reactions to the same fact**, **spiky or unpredictable load** that benefits from buffering, **long-running or background work** that should not block a user, **integration across teams or bounded contexts** that must evolve independently, or a need for an **audit trail or replayable history**.

It is a poor fit when the caller needs an **immediate answer** (a price quote, an authorization decision), when **read-your-writes consistency** is required across services, or when the system is small enough that a direct call is simply clearer. A common, sound design is synchronous requests at the edge for queries and user-facing decisions, with events carrying state changes between services behind it.

## See also

- [Message Brokers and Streaming](message-brokers.html): Kafka, RabbitMQ and cloud services, with ordering, delivery guarantees and lag. Read this next.
- [Sagas, CQRS and Event Sourcing](patterns.html): the techniques that keep event-driven systems correct.
- [Async and Event APIs](../api-design/async-and-events.html): webhooks, server-sent events, CloudEvents and AsyncAPI at the API boundary.
- [Microservices](../distributed-systems/microservices-and-event-driven.html): where events fit in a service architecture, including durable execution.
- [Martin Fowler, "What do you mean by 'Event-Driven'?"](https://martinfowler.com/articles/201701-event-driven.html) and [Jay Kreps, "The Log"](https://web.archive.org/web/20250105192530/https://engineering.linkedin.com/distributed-systems/log-what-every-software-engineer-should-know-about-real-time-datas-unifying): the two essays behind most of this vocabulary.
