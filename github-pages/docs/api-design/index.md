---
layout: docs
title: "API Design & Communication"
description: "How REST, GraphQL, gRPC and asynchronous messaging differ, and how to choose between them for a given interaction."
permalink: /docs/api-design/
---

An **API** is a contract that lets two pieces of software exchange information without knowing each other's internals: a browser and a backend, two microservices, a producer and its consumers. The wire protocol is rarely the hard part. The hard part is picking the *style* that fits how tightly the two sides may be coupled, then keeping the contract stable while both keep changing. This page compares the four main styles; each has its own page for the detail.

The quickest way to see the difference is to load the same screen in each of them:

<figure class="fig">
<svg viewBox="0 0 720 330" role="img" aria-label="Time to fetch one screen with sequential REST calls, one expanded REST call, one GraphQL query and an asynchronous publish">
  <path class="grid" d="M200 26V286"/>
  <text x="200" y="304" class="t2" text-anchor="middle">0</text>
  <path class="grid" d="M262.5 26V286"/>
  <text x="262.5" y="304" class="t2" text-anchor="middle">40</text>
  <path class="grid" d="M325 26V286"/>
  <text x="325" y="304" class="t2" text-anchor="middle">80</text>
  <path class="grid" d="M387.5 26V286"/>
  <text x="387.5" y="304" class="t2" text-anchor="middle">120</text>
  <path class="grid" d="M450 26V286"/>
  <text x="450" y="304" class="t2" text-anchor="middle">160</text>
  <path class="grid" d="M512.5 26V286"/>
  <text x="512.5" y="304" class="t2" text-anchor="middle">200</text>
  <path class="grid" d="M575 26V286"/>
  <text x="575" y="304" class="t2" text-anchor="middle">240</text>
  <path class="grid" d="M637.5 26V286"/>
  <text x="637.5" y="304" class="t2" text-anchor="middle">280</text>
  <path class="grid" d="M700 26V286"/>
  <text x="700" y="304" class="t2" text-anchor="middle">320</text>
  <text x="450" y="324" class="t2" text-anchor="middle">milliseconds since the user tapped</text>
  <rect class="w1" x="200" y="4" width="16" height="12"/>
  <text x="222" y="15" class="t2">network</text>
  <rect class="w3" x="300" y="4" width="16" height="12"/>
  <text x="322" y="15" class="t2">server work</text>
  <text x="0" y="50" class="th">REST, one call</text>
  <text x="0" y="67" class="th">per resource</text>
  <rect class="w1" x="200" y="34" width="62.5" height="20"/>
  <rect class="w3" x="262.5" y="34" width="31.25" height="20"/>
  <rect class="w1" x="293.75" y="34" width="62.5" height="20"/>
  <rect class="w1" x="356.25" y="58" width="62.5" height="20"/>
  <rect class="w3" x="418.75" y="58" width="31.25" height="20"/>
  <rect class="w1" x="450" y="58" width="62.5" height="20"/>
  <rect class="w1" x="356.25" y="80" width="62.5" height="20"/>
  <rect class="w3" x="418.75" y="80" width="31.25" height="20"/>
  <rect class="w1" x="450" y="80" width="62.5" height="20"/>
  <rect class="w1" x="512.5" y="104" width="62.5" height="20"/>
  <rect class="w3" x="575" y="104" width="31.25" height="20"/>
  <rect class="w1" x="606.25" y="104" width="62.5" height="20"/>
  <text x="362.5" y="50" class="tm">GET /orders/42</text>
  <text x="350" y="74" class="tm" text-anchor="end">/orders/42/items</text>
  <text x="350" y="96" class="tm" text-anchor="end">/customers/7</text>
  <text x="506.25" y="120" class="tm" text-anchor="end">/products?id=3,8,9</text>
  <text x="675" y="120" class="th">300</text>
  <text x="0" y="163" class="th">REST with ?expand</text>
  <rect class="w1" x="200" y="148" width="62.5" height="20"/>
  <rect class="w3" x="262.5" y="148" width="93.75" height="20"/>
  <rect class="w1" x="356.25" y="148" width="62.5" height="20"/>
  <text x="431.25" y="163" class="th">140</text>
  <text x="0" y="203" class="th">GraphQL query</text>
  <rect class="w1" x="200" y="188" width="62.5" height="20"/>
  <rect class="w3" x="262.5" y="188" width="93.75" height="20"/>
  <rect class="w1" x="356.25" y="188" width="62.5" height="20"/>
  <text x="431.25" y="203" class="th">140</text>
  <text x="0" y="243" class="th">Publish an event</text>
  <rect class="w1" x="200" y="228" width="62.5" height="20"/>
  <rect class="w3" x="262.5" y="228" width="7.8125" height="20"/>
  <rect class="w1" x="270.312" y="228" width="62.5" height="20"/>
  <text x="339.062" y="243" class="th">85, caller released</text>
  <rect class="w3" x="317.188" y="256" width="187.5" height="20"/>
  <text x="515.625" y="271" class="t2">consumers work later</text>
</svg>
<figcaption>Loading one order screen from a phone, assuming an 80 ms round trip and 20 ms per database step. Fetching resource by resource pays the round trip once per level of nesting. One request that asks for everything pays it once, whether it is GraphQL or REST with <code>?expand</code>. Publishing releases the caller early because nobody waits for the work. gRPC behaves like the first two rows, depending on how the methods are cut, with a different encoding and connection.</figcaption>
</figure>

## Core principles

A few ideas apply to every style covered here:

- **The contract is the product.** The interface is a promise about request shapes, responses, and errors. Implementations can be rewritten freely; the contract must either stay compatible or be versioned explicitly.
- **Coupling is the real decision.** Synchronous request/response couples the caller to the callee's latency and availability. Asynchronous messaging removes that coupling but brings eventual consistency and harder debugging.
- **Every API outlives its first client.** Additive change, explicit versioning, and schemas that stay compatible in both directions separate an API that can evolve from one that is frozen.
- **No style wins everywhere.** Each one optimizes for something different: cacheability, client-shaped queries, raw throughput, or decoupling.

## Two questions that narrow the choice

Most API style decisions come down to two questions:

1. **Synchronous or asynchronous?** In a synchronous call the caller waits for the reply and depends on the callee being up. In an asynchronous exchange the caller publishes a message and moves on.
2. **Who shapes the response?** REST and gRPC give the server a fixed set of operations with fixed response types. GraphQL lets the client choose exactly which fields it gets back.

```mermaid
flowchart TD
    Start{"Does the caller need<br/>an answer now?"} -- "no: fire and forget,<br/>fan-out, buffering" --> Events["Asynchronous messaging<br/>(queues, streams, webhooks)"]
    Start -- yes --> Who{"Who shapes<br/>the response?"}
    Who -- "client picks fields<br/>across many types" --> GraphQL["GraphQL"]
    Who -- "server defines<br/>fixed operations" --> Where{"Who calls it?"}
    Where -- "public web, third parties,<br/>CDN / cache friendly" --> REST["REST over HTTP"]
    Where -- "internal services,<br/>high volume, streaming" --> gRPC["gRPC + Protobuf"]
```

## The four styles compared

The styles can be combined. Many production systems expose REST to the public web, run GraphQL as a backend-for-frontend for their own apps, use gRPC between internal services, and use events for background work.

| | REST | GraphQL | gRPC | Async messaging |
|---|---|---|---|---|
| **Model** | Resources + HTTP methods | Typed graph, one endpoint | Remote procedures on typed services | Messages/events on a broker |
| **Contract / IDL** | OpenAPI (3.2.1, Sept 2026) | GraphQL SDL (spec edition Sept 2025) | Protocol Buffers (`.proto`, Editions) | AsyncAPI (3.1.0), schema registries |
| **Transport** | HTTP/1.1, /2, /3 | Usually HTTP POST; WebSocket/SSE for subscriptions | HTTP/2 (gRPC-Web or Connect for browsers) | Kafka, AMQP, MQTT, NATS, HTTP webhooks |
| **Encoding** | JSON (usually) | JSON | Binary protobuf | Any (JSON, Avro, protobuf) |
| **Streaming** | SSE, chunked responses | Subscriptions, `@defer`/`@stream` (proposals) | Unary, client-, server-, and bidi streams | Native |
| **HTTP caching** | Native (`Cache-Control`, ETags, CDNs) | Hard (POST, one URL); persisted queries help | None built in | N/A |
| **Optimizes for** | Simplicity, ubiquity, cacheability | Client-driven shaping, fewer round trips | Throughput, latency, strong typing | Decoupling, buffering, fan-out |
| **Pays with** | Over-/under-fetching, chatty clients | Server complexity, N+1 risk, cost control | Browser/proxy friction, opaque on the wire | Eventual consistency, ordering, tracing |

### Styles in one system

In practice the choice is made per interaction, not per system. A typical layout:

```mermaid
flowchart LR
    Partner["Third-party<br/>integrations"] -- "REST + OpenAPI" --> GW["API gateway"]
    Web["Web / mobile apps"] -- "GraphQL" --> BFF["GraphQL BFF /<br/>federated router"]
    Agent["AI agents"] -- "MCP tools over<br/>existing APIs" --> GW
    GW -- "gRPC" --> Orders["Orders service"]
    BFF -- "gRPC" --> Orders
    BFF -- "gRPC" --> Users["Users service"]
    Orders -- "OrderPlaced event" --> Broker[("Event broker")]
    Broker --> Billing["Billing"]
    Broker --> Email["Notifications"]
    Broker -- "webhook (HTTP POST)" --> Partner
```

AI agents have become a significant class of API consumer. The **Model Context Protocol (MCP)**, released by Anthropic in November 2024 and handed to the Linux Foundation's Agentic AI Foundation in December 2025, is now the common way to expose existing APIs to LLM-based agents as tools. An API with clear operation descriptions, precise schemas, and machine-readable errors works well for agents for the same reasons it works well for human developers.

## Concerns every style shares

The same cross-cutting problems come up on every page in this hub:

| Concern | REST | GraphQL | gRPC | Async |
|---|---|---|---|---|
| **Evolution & versioning** | URI or media-type versions, `Deprecation`/`Sunset` headers | Additive schema, `@deprecated`, no versions | Field numbers, reserved tags, package versions | Schema registry compatibility rules |
| **Errors** | Status codes + RFC 9457 problem details | `errors` array beside partial `data` | Status codes + rich `google.rpc.Status` details | Dead-letter queues, error events |
| **Idempotency** | Method semantics + `Idempotency-Key` | Client-supplied mutation IDs | Idempotent method design, retry policy | Idempotent consumers, dedup keys |
| **Auth** | OAuth 2 bearer tokens, API keys | Same, plus field-level authorization | mTLS + per-call tokens | Broker ACLs, signed webhooks |
| **Bounding load** | Pagination, rate limits (`429`) | Depth/complexity limits, persisted queries | Deadlines, flow control, message size limits | Backpressure, consumer lag |

These problems overlap heavily with the [Distributed Systems](../distributed-systems/) hub, since idempotency, retries, and partial failure are distributed-systems problems that show up at the API boundary. The latency, ordering, and reliability of the bytes underneath every call are covered in [Networking](../technology/networking/).

## See also

- [REST](rest.html): the HTTP semantics, versioning and error-handling ideas the other pages assume. Start here.
- [GraphQL](graphql.html), [gRPC and Protocol Buffers](grpc-and-protobuf.html), [Async and event APIs](async-and-events.html): the alternatives, each with its own costs.
- [Event-Driven Architecture](../event-driven/): brokers, streams and event patterns behind an asynchronous API.
- [Resilience Patterns](../distributed-systems/resilience-patterns.html): timeouts, retries and circuit breakers on the calling side.
- [Transport and Protocols](../technology/networking/transport-and-protocols.html): TCP, TLS, HTTP/2 and HTTP/3 underneath every call.
- [Google's API Improvement Proposals](https://google.aip.dev/) and the [OWASP API Security Top 10](https://owasp.org/API-Security/editions/2023/en/0x11-t10/): two outside references worth reading in full.
