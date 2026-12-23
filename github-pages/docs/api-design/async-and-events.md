---
layout: docs
title: "API Design: Async & Event-Driven APIs"
description: "Webhooks, Server-Sent Events, WebSockets, WebTransport and long-running requests: how a server tells a client something happened."
permalink: /docs/api-design/async-and-events.html
---

A request-response API answers a question and hangs up. Many integrations need the opposite: the server learns something (a payment cleared, a build finished, a price moved) and needs to tell the client **when it happens**, not when the client next asks. This page covers the ways to do that, how to choose between them, how to describe the contract, and what a receiver must do to stay correct when messages arrive twice or out of order. The brokers behind internal event streams have [their own page](../event-driven/message-brokers.html).

## Why Asynchronous APIs

Request-response assumes the answer exists when the question is asked. Two common situations break that assumption:

1. **The server is the source of the event.** "Your order shipped" happens on the server's schedule. The client cannot ask about something it does not know exists yet.
2. **The work is too slow to wait for.** A video transcode or a large report can take minutes. Holding an HTTP request open that long ties up a socket, hits proxy idle timeouts, and blocks the client.

The simplest workaround is **polling**: the client asks "is it done yet?" on a timer. It works, but most polls return nothing, and on average the client learns of an event half a poll interval after it happens. Every style on this page avoids that waste by letting the server send first.

<figure class="fig">
<svg viewBox="0 0 720 270" role="img" aria-label="When a client learns of four events under polling, long polling and a push stream">
  <defs><marker id="ar-async-latency" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0 10 5 0 10z"/></marker></defs>
  <path class="grid" d="M130 20V232"/>
  <text x="130" y="248" class="t2" text-anchor="middle">0</text>
  <path class="grid" d="M272.5 20V232"/>
  <text x="272.5" y="248" class="t2" text-anchor="middle">5</text>
  <path class="grid" d="M415 20V232"/>
  <text x="415" y="248" class="t2" text-anchor="middle">10</text>
  <path class="grid" d="M557.5 20V232"/>
  <text x="557.5" y="248" class="t2" text-anchor="middle">15</text>
  <path class="grid" d="M700 20V232"/>
  <text x="700" y="248" class="t2" text-anchor="middle">20</text>
  <text x="415" y="266" class="t2" text-anchor="middle">seconds</text>
  <text x="0" y="38" class="th">Events</text>
  <circle class="f2" cx="198.4" cy="33" r="5"/>
  <circle class="f2" cx="332.35" cy="33" r="5"/>
  <circle class="f2" cx="358" cy="33" r="5"/>
  <circle class="f2" cx="594.55" cy="33" r="5"/>
  <text x="0" y="92" class="th">Polling, 5 s</text>
  <path class="axis" d="M130 88H700"/>
  <path class="s1" d="M130 78V98"/>
  <path class="s1" d="M272.5 78V98"/>
  <path class="s1" d="M415 78V98"/>
  <path class="s1" d="M557.5 78V98"/>
  <path class="s1" d="M700 78V98"/>
  <path class="edge dash" d="M198.4 40 269.5 76" marker-end="url(#ar-async-latency)"/>
  <path class="edge dash" d="M332.35 40 412 76" marker-end="url(#ar-async-latency)"/>
  <path class="edge dash" d="M358 40 412 76" marker-end="url(#ar-async-latency)"/>
  <path class="edge dash" d="M594.55 40 697 76" marker-end="url(#ar-async-latency)"/>
  <text x="0" y="152" class="th">Long polling</text>
  <rect class="w1" x="130" y="140" width="65.4" height="18" rx="2"/>
  <rect class="w1" x="198.4" y="140" width="130.95" height="18" rx="2"/>
  <rect class="w1" x="332.35" y="140" width="22.65" height="18" rx="2"/>
  <rect class="w1" x="358" y="140" width="233.55" height="18" rx="2"/>
  <rect class="w1" x="594.55" y="140" width="102.45" height="18" rx="2"/>
  <text x="474.85" y="154" class="t2" text-anchor="middle">request held open</text>
  <text x="0" y="206" class="th">SSE, WebSocket</text>
  <rect class="w3" x="130" y="194" width="570" height="18" rx="2"/>
  <circle class="f2" cx="198.4" cy="149" r="4"/>
  <circle class="f2" cx="198.4" cy="203" r="4"/>
  <circle class="f2" cx="332.35" cy="149" r="4"/>
  <circle class="f2" cx="332.35" cy="203" r="4"/>
  <circle class="f2" cx="358" cy="149" r="4"/>
  <circle class="f2" cx="358" cy="203" r="4"/>
  <circle class="f2" cx="594.55" cy="149" r="4"/>
  <circle class="f2" cx="594.55" cy="203" r="4"/>
  <text x="474.85" y="208" class="t2" text-anchor="middle">one open stream</text>
</svg>
<figcaption>Four events in 20 seconds. Polling every 5 s delivers them 2.0 to 3.7 s late, and two of the five polls find nothing. Long polling delivers at once by keeping a request parked at the server, one new request per event. A stream does the same over a single response.</figcaption>
</figure>

Polling also costs load that has nothing to do with how much happens: 10,000 clients polling every 5 seconds send 2,000 requests per second even on a day with no events. Halving the delay doubles that. Polling is still the right answer when a delay of a minute is fine, because it needs no connection state and no public endpoint.

### The landscape

The styles differ mainly in **direction** and in **who holds the connection**:

| Style | Direction | Who holds the connection | Resume after a disconnect | Typical use |
|-------|-----------|--------------------------|---------------------------|-------------|
| Long polling | server to client | client (re-opens after each event) | client-held cursor | fallback when nothing better works |
| Webhooks | server to server | none; provider calls the consumer | provider retries | third-party callbacks (payments, CI, SaaS) |
| Server-Sent Events | server to client | client (one long `GET`) | built in (`Last-Event-ID`) | browser feeds, notifications, LLM token streams |
| WebSockets | bidirectional | client opens, both use | application-defined | chat, collaborative editing, games |
| WebTransport | bidirectional, multi-stream, datagrams | client opens (HTTP/3) | application-defined | low-latency media, games, telemetry |
| Async request-reply | request now, result later | mixed | status resource | slow jobs behind an HTTP API |
| Event/streaming APIs | producer to many consumers | broker | consumer offsets | internal fan-out, data pipelines |

A quick way to choose:

```mermaid
flowchart TD
    Q1{"Is the receiver another<br/>server you do not control?"} -->|yes| WH["Webhooks"]
    Q1 -->|no| Q2{"Does one request start<br/>slow work with one result?"}
    Q2 -->|yes| ARR["Async request-reply<br/>(202 + status resource)"]
    Q2 -->|no| Q3{"Many internal consumers,<br/>replay needed?"}
    Q3 -->|yes| BR["Event broker / stream"]
    Q3 -->|no| Q4{"Must the client push<br/>over the same channel?"}
    Q4 -->|no| SSE["Server-Sent Events"]
    Q4 -->|yes| Q5{"Need unreliable datagrams or<br/>independent streams?"}
    Q5 -->|no| WS["WebSockets"]
    Q5 -->|yes| WT["WebTransport"]
```

Long polling is missing from the chart on purpose. It is the fallback when none of the push transports work in a given client or network.

## Long Polling

**Long polling** needs nothing beyond ordinary HTTP, which is why it is still the universal fallback. The client sends a normal `GET`. Instead of answering "nothing new" right away, the server **holds the request open** until an event arrives or a timeout expires. Once it gets a response, the client immediately sends the next request.

```mermaid
sequenceDiagram
    participant C as Client
    participant S as Server
    C->>S: GET /events?after=42
    Note over S: hold open, no events yet
    Note over S: event 43 occurs
    S-->>C: 200 [event 43]
    C->>S: GET /events?after=43 (re-poll at once)
    Note over S: hold until timeout (about 30 s)
    S-->>C: 204 No Content
    C->>S: GET /events?after=43
```

Two mechanics make it correct:

- **A cursor.** The client sends the ID of the last event it saw (`after=43`), so events that occur between one response and the next request are not lost.
- **A bounded hold.** The server returns `204` (or an empty list) before typical proxy and load-balancer idle timeouts, commonly 20–30 s, and the client re-polls.

The cost is one request always in flight per client, plus a new request after every event. That scales worse than a single persistent stream. Libraries such as Socket.IO use long polling as the transport of last resort when WebSockets are blocked.

## Webhooks

A **webhook** reverses the usual roles: the **provider sends an HTTP `POST` to a URL the consumer registered**. Stripe calls your endpoint when a charge succeeds, and GitHub calls your CI when a push lands. The consumer runs a small HTTP server to receive these callbacks. Webhooks are the main server-to-server async style because they use plain HTTP and need no persistent connection.

```mermaid
sequenceDiagram
    participant App as Consumer
    participant P as Provider
    App->>P: register https://app.example/hooks, subscribe to charge.*
    Note over P: later: charge.succeeded
    P->>App: POST /hooks (webhook-id, webhook-timestamp, webhook-signature)
    App->>App: verify signature, store event, enqueue
    App-->>P: 2xx within a few seconds
    Note over P: non-2xx or timeout: retry with backoff, same webhook-id
```

### Standard Webhooks

Most providers used to invent their own header names and signing schemes. The **[Standard Webhooks](https://www.standardwebhooks.com/)** specification defines a common scheme, and providers such as OpenAI, Anthropic, Kong, Supabase and Svix have adopted it. Every delivery carries three headers:

| Header | Content | Purpose |
|--------|---------|---------|
| `webhook-id` | Unique event ID, the same on every retry | Deduplication key |
| `webhook-timestamp` | Unix seconds of this delivery attempt | Replay protection |
| `webhook-signature` | `v1,<base64 HMAC-SHA256>` (a list, separated by spaces, to allow key rotation) | Authenticity |

The signature is computed over `"{id}.{timestamp}.{raw body}"`, so an attacker cannot reuse a captured body with a new timestamp. Official verification libraries exist for Python, JavaScript, Go and other languages. Use them instead of writing your own.

### Building a correct receiver

A receiver has to deal with five facts about webhook delivery:

1. **Anyone can `POST` to a public URL.** Recompute the HMAC over the **raw, unparsed** body and compare in constant time. Re-serialized JSON will not match byte for byte.
2. **Captured requests can be replayed.** Reject deliveries whose timestamp is more than a few minutes old. Standard Webhooks libraries use a 5-minute tolerance.
3. **Providers time out quickly.** Store the event and return `2xx` right away, then process it from a queue. Running business logic inline turns a slow database into duplicate deliveries.
4. **Delivery is at-least-once.** A lost acknowledgement causes a retry with the same ID. Record IDs atomically, for example with a unique constraint, so the same event is never processed twice (see [Idempotency](#idempotency-in-practice)).
5. **Order is not guaranteed.** Retries and parallel delivery reorder events. Compare a version or timestamp with the state you already have, or treat the event as a notification and re-fetch the current resource.

```python
import base64, hashlib, hmac, os, time
from flask import Flask, request

app = Flask(__name__)
TOLERANCE = 5 * 60  # seconds
# Standard Webhooks secrets look like "whsec_<base64>"; the HMAC key is the decoded part.
SECRET = base64.b64decode(os.environ["WEBHOOK_SECRET"].removeprefix("whsec_"))

def verify(secret: bytes, msg_id: str, ts: str, body: bytes, sig_header: str) -> bool:
    if abs(time.time() - int(ts)) > TOLERANCE:          # replay protection
        return False
    signed = f"{msg_id}.{ts}.".encode() + body          # id.timestamp.body
    expected = base64.b64encode(hmac.new(secret, signed, hashlib.sha256).digest()).decode()
    # header may hold several "v1,<sig>" entries during key rotation
    return any(hmac.compare_digest(expected.encode(), s[3:].encode())
               for s in sig_header.split() if s.startswith("v1,"))

@app.post("/hooks/payments")
def receive():
    raw = request.get_data()                             # RAW bytes, not parsed JSON
    h = request.headers
    if not verify(SECRET, h["webhook-id"], h["webhook-timestamp"], raw, h["webhook-signature"]):
        return "", 401
    # INSERT ... ON CONFLICT DO NOTHING on webhook-id, in the same transaction
    # as the enqueue: a retry of an already-stored event becomes a no-op.
    store_and_enqueue_once(h["webhook-id"], raw)
    return "", 204                                       # ack fast
```

**Check your implementation.** With the secret `whsec_c2VjcmV0LWtleS1mb3ItZG9jcw==`, ID `msg_2b7`, timestamp `1798000000` and this 45-byte body with no trailing newline

```json
{"type":"invoice.paid","data":{"id":"in_42"}}
```

the signature header must be `v1,/Tjf3zZKVAxvDgsLnRNjCD67/SkqZTvj9J+aBGC1l1A=`. If yours differs, the usual causes are using the secret without base64-decoding it, or signing a body that a framework has parsed and re-serialized. (Switch off the timestamp check for this test.)

### Payload design: fat or thin events

| Style | Payload | Pros | Cons |
|-------|---------|------|------|
| **Fat** (event-carried state) | Full resource snapshot | Consumer needs no callback | Snapshot can be stale when it arrives; larger surface of sensitive data |
| **Thin** (notification) | Type plus resource ID | Consumer always fetches current state; small, safe to log | Extra API call per event; consumer needs read access |

Thin events avoid most of the ordering problem, because the consumer re-reads the latest state no matter what order notifications arrive in. Stripe's newer v2 "thin events" work this way.

### Operating webhooks

- **Retries and dead-lettering.** Providers retry with exponential backoff, typically for hours or days, and then mark the endpoint failed and show undelivered events for manual replay. A provider should cap retries and disable endpoints that keep failing.
- **Provider-side SSRF.** Delivering to URLs that users supply lets an attacker aim your delivery workers at internal addresses. Resolve the URL and block private and link-local ranges, or send from an isolated egress proxy.
- **Local development.** A laptop behind NAT cannot receive deliveries. Use a tunnel (ngrok, Cloudflare Tunnel) or a provider CLI that forwards events (`stripe listen`).
- **Bursts.** A bulk operation can emit thousands of events at once. Put a queue in front of the receiver and rate-limit on the provider side.

**WebSub** (a W3C Recommendation, formerly PubSubHubbub) standardizes a hub-based variant: subscribers register callbacks with a *hub*, publishers notify the hub, and the hub delivers to subscribers. It is used mainly for content feeds.

## Server-Sent Events (SSE)

**Server-Sent Events** is a **one-way, server-to-client** stream carried in one long-lived HTTP response. It is defined in the WHATWG HTML Living Standard. The client sends a `GET` with `Accept: text/event-stream`, and the server keeps the response open and writes events in a simple text format. Browsers expose this as the `EventSource` API, which **reconnects automatically** and tells the server where it left off.

```
GET /stream HTTP/1.1
Accept: text/event-stream

HTTP/1.1 200 OK
Content-Type: text/event-stream
Cache-Control: no-cache

retry: 5000

: heartbeat comment, ignored by the client

event: price
id: 101
data: {"symbol": "ACME", "px": 42.10}

event: price
id: 102
data: {"symbol": "ACME", "px": 42.15}

```

Each event is a set of `field: value` lines followed by a blank line:

| Field | Meaning |
|-------|---------|
| `data` | Payload. Repeat the field for multi-line data; lines are joined with `\n`. |
| `event` | Event type. The client listens for it with `addEventListener(type, ...)`; the default type is `message`. |
| `id` | Cursor. After a reconnect the browser sends it back as the `Last-Event-ID` request header. |
| `retry` | Reconnect delay in milliseconds. |
| `:` (comment) | Ignored. Useful as a heartbeat that keeps proxies from closing an idle connection. |

Resumption works only if the server can serve events after a given ID. It needs a replay buffer or a log to read from. The protocol carries the cursor, but the server has to keep the history.

```javascript
const es = new EventSource("/stream", { withCredentials: true });
es.addEventListener("price", (e) => render(JSON.parse(e.data)));
es.onerror = () => { /* the browser reconnects and sends Last-Event-ID */ };
```

```python
# Flask producer: resume from Last-Event-ID if present
@app.get("/stream")
def stream():
    after = request.headers.get("Last-Event-ID")
    def gen():
        for ev in prices_since(after):          # replay, then block for new events
            yield f"event: price\nid: {ev.id}\ndata: {json.dumps(ev.data)}\n\n"
    return Response(gen(), mimetype="text/event-stream",
                    headers={"X-Accel-Buffering": "no"})   # stop nginx buffering
```

**Strengths.** SSE is plain HTTP, with no protocol upgrade. It works through proxies, multiplexes over HTTP/2 and HTTP/3, reconnects on its own, and has a native browser API. It is the right default for one-way live data: notifications, progress, dashboards, log tails, and streaming LLM output. Most model-provider APIs stream tokens as SSE.

**Limits.**

- **One direction only.** The client sends data with ordinary requests.
- **UTF-8 text only.** Binary data has to be base64-encoded.
- **`EventSource` cannot set request headers**, so `Authorization: Bearer` is not possible. Use cookies, or read the stream with `fetch()` and a `ReadableStream` parser. Non-browser clients and LLM SDKs usually do the latter.
- **Connection limit on HTTP/1.1.** Browsers allow about 6 connections per origin, so several open tabs can use them all. HTTP/2 and HTTP/3 remove the limit.
- **Buffering.** Reverse proxies and compression middleware that buffer the response stop events from arriving. Disable buffering on the stream route.

## WebSockets

When both sides need to send at low latency (chat, collaborative editing, multiplayer games, trading), **WebSockets** ([RFC 6455](https://www.rfc-editor.org/rfc/rfc6455)) provide a persistent, full-duplex, message-based channel.

A WebSocket starts as an HTTP/1.1 request with `Upgrade: websocket`. The server answers `101 Switching Protocols`, and from then on the TCP connection carries WebSocket frames instead of HTTP. Either side can send a message at any time, and messages are not paired as requests and responses. [RFC 8441](https://www.rfc-editor.org/rfc/rfc8441) (HTTP/2) and [RFC 9220](https://www.rfc-editor.org/rfc/rfc9220) (HTTP/3) add an *extended CONNECT* bootstrap, so a WebSocket can run as one stream of a multiplexed connection instead of taking a TCP connection of its own.

```mermaid
sequenceDiagram
    participant C as Client
    participant S as Server
    C->>S: GET /ws  Upgrade: websocket, Sec-WebSocket-Protocol: chat.v2
    S-->>C: 101 Switching Protocols
    Note over C,S: full-duplex channel open
    C->>S: {"type":"join","room":"42"}
    S-->>C: {"type":"message","from":"bob","seq":917}
    C->>S: {"type":"message","text":"hi"}
    S-->>C: {"type":"presence","online":7}
    S-->>C: ping
    C->>S: pong
```

```javascript
const ws = new WebSocket("wss://example.com/ws", ["chat.v2"]);
ws.onopen    = () => ws.send(JSON.stringify({ type: "join", room: "42", lastSeq: 916 }));
ws.onmessage = (e) => handle(JSON.parse(e.data));
ws.onclose   = () => scheduleReconnectWithBackoff();   // reconnect is your job
```

Frames carry text or binary data. Sub-protocols are negotiated with `Sec-WebSocket-Protocol`, and ping/pong control frames check that the connection is still alive. **You have to design:**

- **Your own message protocol.** WebSocket is a framing layer only. Define message types, request IDs for correlation, and a version.
- **Reconnect and resume.** There is no `Last-Event-ID` equivalent. Clients send the last sequence number they processed, and the server replays from that point.
- **Authentication.** The browser `WebSocket` constructor cannot set an `Authorization` header. Use a cookie, a short-lived ticket in the URL or the first message, and **always check the `Origin` header**. Without that check, cross-site WebSocket hijacking can ride on the user's cookies.
- **Horizontal scale.** Each connection is pinned to one server instance. To broadcast to a room whose members are on different instances, you need a pub/sub backplane (Redis, NATS, Kafka). Rolling deploys drop connections, so clients must reconnect smoothly.

```mermaid
flowchart LR
    C1["Client A"] --- N1["WS server 1"]
    C2["Client B"] --- N2["WS server 2"]
    C3["Client C"] --- N2
    N1 <-->|"publish / subscribe room:42"| PS[("Pub/sub backplane<br/>Redis / NATS")]
    N2 <--> PS
```

## WebTransport

**WebTransport** is a W3C browser API over **HTTP/3 (QUIC)**. It gives a client multiple independent **reliable streams** plus **unreliable datagrams** on one connection. Streams do not block each other when a packet is lost, unlike the single ordered stream of a WebSocket. Datagrams suit data where a late packet is useless anyway, such as game state, cursor positions and live media. Chromium and Firefox have shipped it for years, and **Safari 26.4 (March 2026)** made it Baseline, meaning available in the current version of every major browser.

```javascript
const wt = new WebTransport("https://example.com:4433/game");
await wt.ready;
const writer = wt.datagrams.writable.getWriter();
writer.write(encodeState(player));                       // unreliable, unordered
const stream = await wt.createBidirectionalStream();     // reliable, ordered
```

It needs an HTTP/3-capable server and UDP that is not blocked on the path, so production deployments usually keep a WebSocket fallback. Choose it when head-of-line blocking or the lack of datagrams actually hurts. For typical chat or notifications, WebSockets or SSE are simpler.

### Choosing a browser transport

| | SSE | WebSockets | WebTransport |
|---|---|---|---|
| Direction | server to client | bidirectional | bidirectional |
| Underlying protocol | HTTP/1.1, /2, /3 response | HTTP/1.1 upgrade (or extended CONNECT on /2, /3) | HTTP/3 over QUIC |
| Payload | UTF-8 text | text or binary messages | byte streams and datagrams |
| Multiple independent streams | one per request | no (one ordered stream) | yes |
| Unreliable delivery | no | no | yes (datagrams) |
| Automatic reconnect and resume | yes | no | no |
| Custom auth headers from the browser | no (`EventSource`) | no | no; uses a URL and cookies |
| Proxy and firewall friendliness | highest | good; some proxies break upgrades | UDP is sometimes blocked |
| Best for | feeds, notifications, token streaming | chat, collaboration, games | real-time media, fast-paced games |

Use the simplest transport that fits. Notifications, progress updates and streamed AI responses only flow one way, and apps often use WebSockets for them when SSE would do.

## Async Request-Reply

Sometimes a client wants the result of one specific request, but the work is too slow to wait for. The **async request-reply** pattern (also called the *status-monitor* or *long-running operation* pattern) keeps a normal HTTP interface and does the work in the background:

1. The client `POST`s the request. The server validates it, starts the job, and returns **`202 Accepted`** with a `Location` header that points to a **status resource**.
2. The client polls the status resource, honoring `Retry-After`. While the job runs, the resource returns `200 {"status":"running"}`. When the job finishes, it returns the result or a `303 See Other` to the created resource.
3. Optionally, the client registers a callback (webhook) or subscribes to an SSE stream, so it does not have to poll.

```mermaid
sequenceDiagram
    participant C as Client
    participant S as API
    participant W as Worker
    C->>S: POST /v1/reports (Idempotency-Key: 7f3c...)
    S->>W: enqueue job abc
    S-->>C: 202 Accepted, Location: /v1/operations/abc, Retry-After: 5
    C->>S: GET /v1/operations/abc
    S-->>C: 200 {"status":"running","progress":0.4}
    W-->>S: job abc done
    C->>S: GET /v1/operations/abc
    S-->>C: 303 See Other, Location: /v1/reports/abc
    C->>S: GET /v1/reports/abc
    S-->>C: 200 {report}
```

```http
POST /v1/reports HTTP/1.1
Content-Type: application/json
Idempotency-Key: 7f3c2a8e-5a0b-4d6c-9b1e-2f4d8c6a1e90

{ "type": "monthly-revenue", "month": "2026-08" }

HTTP/1.1 202 Accepted
Location: /v1/operations/abc123
Retry-After: 5
```

The `202`-plus-status-resource contract does not depend on how the client learns about completion. It can poll, long-poll, subscribe to SSE, or register a webhook. Google's API design guidance ([AIP-151](https://google.aip.dev/151)) standardizes the same idea as an `Operation` resource with `done`, `metadata`, and either `response` or `error`. Status resources should also support cancellation (`POST /operations/abc:cancel` or `DELETE`) and expire after a documented retention period.

The client may resend the initial `POST` if it never received the `202`. Accept an `Idempotency-Key` header so that a resent request returns the **existing** operation and does not start a duplicate (see [REST idempotency](rest.html#idempotency-keys)).

## Event and Streaming APIs

The styles above connect one provider to one consumer. At higher volume and fan-out, async APIs sit on a **message broker**: producers publish to named channels, and any number of consumers subscribe. The API contract becomes "channels and message schemas" instead of "endpoints and verbs."

```mermaid
flowchart LR
    P["Order service"] -->|"publish OrderPlaced<br/>key = orderId"| B[("Broker / log<br/>topic: orders")]
    B -->|"consumer group"| C1["Payments"]
    B -->|"consumer group"| C2["Inventory"]
    B -->|"consumer group"| C3["Analytics"]
```

What the consumer may assume depends on the broker model. A **queue** hands each message to one worker and forgets it once acknowledged. A **log** such as Kafka keeps every record for a retention period, and each consumer group reads the whole stream at its own position, so it can also replay. [Message Brokers](../event-driven/message-brokers.html#storage-models-queues-and-logs) covers both, with partitions, consumer groups and lag.

Streaming APIs can also be **exposed to external clients** directly: market-data feeds, change-data-capture endpoints, and model-inference token streams. They are usually carried over SSE, chunked HTTP, WebSockets, or a gRPC server-streaming call. What makes them streams is that the response has no end. The client keeps consuming until it disconnects.

## Describing Events: CloudEvents

Every team tends to invent its own event envelope, with different names for the ID, type and timestamp. **[CloudEvents](https://cloudevents.io/)** (a CNCF project, graduated in January 2024) standardizes that envelope so that routers, SDKs and tooling can handle events from any producer. The payload stays yours. The spec fixes only the metadata:

| Attribute | Required | Meaning |
|-----------|:--------:|---------|
| `specversion` | yes | CloudEvents version, currently `1.0` |
| `id` | yes | Unique per `source`; the deduplication key |
| `source` | yes | URI reference identifying the producer context |
| `type` | yes | Reverse-DNS event type, e.g. `com.example.order.placed` |
| `time`, `subject`, `datacontenttype`, `dataschema` | no | Timestamp, sub-resource, payload media type, schema URI |

```json
{
  "specversion": "1.0",
  "id": "8d5c9e1a-2c3f-4b7e-9f10-6a4e2b1d7c33",
  "source": "/services/orders",
  "type": "com.example.order.placed",
  "subject": "orders/9912",
  "time": "2026-09-22T14:03:11Z",
  "datacontenttype": "application/json",
  "data": { "orderId": "9912", "amountCents": 4599 }
}
```

*Protocol bindings* define how the envelope maps onto HTTP, Kafka, AMQP, MQTT and NATS. In **structured mode** the whole JSON above is the message body. In **binary mode** the attributes travel as headers (`ce-id`, `ce-type`, ...) and the body is the raw `data`. Azure Event Grid, Google Eventarc, Knative Eventing and Argo Events all use CloudEvents natively.

CloudEvents and AsyncAPI are complementary. CloudEvents fixes *the shape of one event*. AsyncAPI documents *the whole API*: which channels exist, what flows on each, and who sends and receives.

## The AsyncAPI Specification

REST APIs have OpenAPI. Event-driven APIs have **[AsyncAPI](https://www.asyncapi.com/)**, a JSON or YAML contract that describes the channels an application sends to and receives from, the message schemas, and protocol-specific **bindings** (Kafka, AMQP, MQTT, NATS, WebSockets, HTTP, and others). It supports the same kinds of tooling as OpenAPI: generated documentation, code generation, validation and mocking.

Version **3.0** (December 2023) was a major redesign. It separated channels from operations, added first-class **request/reply**, and made channels reusable across operations. Version **3.1.0** (early 2026) is a compatible minor release that adds a ROS 2 binding among other changes. Moving a document from 3.0 to 3.1 only requires changing the version string.

| OpenAPI concept | AsyncAPI concept |
|---|---|
| Path (`/orders`) | Channel (with an `address`, e.g. topic `order.placed`) |
| Operation (`GET`, `POST`) | Operation (`action: send` or `receive`) |
| Request/response body | Message (headers + payload schema) |
| Server (base URL) | Server (broker host + protocol) |
| — | Bindings (protocol-specific settings: partition key, QoS, exchange) |

**Perspective matters.** A 3.x document describes operations from the point of view of *the application it documents*. The same channel is `send` in the producer's document and `receive` in the consumer's, and neither describes the broker.

```yaml
asyncapi: 3.1.0
info:
  title: Orders Service
  version: 1.4.0
servers:
  production:
    host: broker.example.com:9092
    protocol: kafka
channels:
  orderPlaced:
    address: order.placed                 # Kafka topic
    messages:
      OrderPlaced:
        $ref: '#/components/messages/OrderPlaced'
operations:
  publishOrderPlaced:
    action: send                          # this application publishes
    channel:
      $ref: '#/channels/orderPlaced'
    bindings:
      kafka:
        key:                              # partition by order for per-order ordering
          type: string
components:
  messages:
    OrderPlaced:
      contentType: application/json
      payload:
        type: object
        required: [orderId, amountCents, placedAt]
        properties:
          orderId:     { type: string }
          amountCents: { type: integer }
          placedAt:    { type: string, format: date-time }
```

The AsyncAPI CLI and Generator produce HTML docs and typed producers and consumers from this document. Schema registries (Confluent, Apicurio) can enforce the payload schemas at runtime. Treat event schemas like any public API: add optional fields freely, never change a field's meaning, and publish a new `type` or channel for a breaking change.

## Delivery Semantics and Idempotency

Every async style retries: a webhook resent after a slow acknowledgement, a Kafka record re-read after a consumer crash, a `POST` resent after a lost `202`. So a consumer is correct only if it knows what the channel guarantees and handles duplicates.

Assume **at-least-once** delivery. A sender that hears nothing cannot tell a lost message from a lost acknowledgement, so it must either risk losing the message or risk sending it twice, and almost every channel chooses the second. "Exactly-once" in practice means at-least-once delivery plus a consumer that ignores duplicates. [Message Brokers](../event-driven/message-brokers.html#ordering-delivery-semantics--exactly-once) compares the guarantees broker by broker.

### The acknowledgement contract

A consumer acknowledges (acks) a message to tell the broker it has been processed. Whether the ack comes before or after processing sets the guarantee:

```mermaid
sequenceDiagram
    participant B as Broker
    participant C as Consumer
    participant D as Database
    B->>C: deliver msg 17
    C->>D: apply effect (dedupe on msg id)
    Note over C: crash here: no ack sent
    B->>C: redeliver msg 17 (at-least-once)
    C->>D: apply again: id already seen, no-op
    C-->>B: ack 17
```

- **Ack before processing** gives at-most-once: a crash after the ack loses the message.
- **Ack after processing** gives at-least-once: a crash before the ack causes a redelivery.

Ack after processing, and let the idempotent consumer absorb the duplicates.

### Idempotency in practice

An operation is **idempotent** if applying it twice has the same effect as applying it once. Common techniques:

1. **Deduplication keys.** Use the event's `id` (CloudEvents `id`, `webhook-id`) or a client-supplied `Idempotency-Key`. Record processed keys **in the same transaction as the effect**. If the key is recorded separately, a crash between the two writes lets a duplicate through. Expire keys after the longest realistic retry window.
2. **Naturally idempotent effects.** "Set status to shipped" and upserts keyed by entity ID are idempotent. "Add 10 to balance" is not. Design events as state assertions where you can.
3. **Versioned (conditional) writes.** Apply an event only if it moves the state forward, with `UPDATE ... WHERE version < :v`. This rejects both duplicates and events that arrive out of order.

```python
def handle(event, db):
    with db.transaction():
        inserted = db.execute(
            "INSERT INTO processed_events(id) VALUES (%s) ON CONFLICT DO NOTHING",
            (event["id"],)).rowcount
        if not inserted:
            return                         # duplicate: already applied
        apply_effect(event, db)            # same transaction as the dedupe record
```

The producer has the mirror-image problem: updating its database *and* publishing the event without losing one of them. The [transactional outbox](../event-driven/patterns.html#the-outbox--inbox-patterns) solves it.

### Ordering

Brokers order messages within a partition or queue, not globally. If the domain needs per-entity ordering (all events for one account in order), **partition by a stable key** such as the account ID. Where ordering cannot be guaranteed (webhooks, multi-partition consumers, retries), make handlers insensitive to order: include a sequence number or version and ignore anything older than the current state.

## See also

- [API Design overview](./): the synchronous styles this page complements.
- [REST](rest.html): `202 Accepted`, `Idempotency-Key` and the HTTP semantics that async request-reply builds on.
- [Message Brokers and Streaming](../event-driven/message-brokers.html): what sits behind an internal event API.
- [Sagas, CQRS and Event Sourcing](../event-driven/patterns.html): outbox, inbox, schema evolution and eventual consistency.
- [Transport and Protocols](../technology/networking/transport-and-protocols.html): TCP, QUIC, HTTP/2 and HTTP/3 underneath these transports.
