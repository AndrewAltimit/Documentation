---
layout: docs
title: "Optimization: Network & I/O Optimization"
description: "Speed up systems that spend their time waiting: remove round trips, keep requests in flight, leave headroom, and stop copying data."
permalink: /docs/optimization/network-io-optimization.html
---

Many slow systems have idle processors. Their time goes into waiting: for a packet to cross the world, for a disk to answer, or for a place in a queue. Three numbers govern all of it, whether the channel is a TCP connection, an SSD or a pool of database connections: **latency**, **bandwidth**, and how many operations are **in flight**. This page builds on them, then works through batching, compression, pooling, storage and copies.

In order of usual effect: remove round trips, keep more requests in flight, stay out of the steep part of the queueing curve, batch small operations, and stop copying what you only forward.

## Latency, Bandwidth, and Concurrency

Bandwidth can be bought. Latency has a floor: light in fiber covers about 200 km per millisecond, so a New York to London round trip cannot beat 56 ms at any price. [Typical figures](./) for the other operations are on the overview page, and [the components of network delay](../technology/networking/performance-and-security.html#where-latency-comes-from) in the networking section.

### Bandwidth-Delay Product

A sender may have only a limited amount of unacknowledged data outstanding, its window. It can send one window per round trip:

$$\text{throughput} \le \frac{\text{window}}{\text{RTT}}$$

To fill a link, the window must be at least the **bandwidth-delay product**. For 1 Gb/s and 100 ms that is $125\ \text{MB/s} \times 0.1\ \text{s} = 12.5\ \text{MB}$.

<figure class="fig">
<svg viewBox="0 0 720 330" role="img" aria-label="Maximum throughput of one TCP connection against round-trip time for three window sizes">
  <path class="grid" d="M74 270L560 270"/>
  <text class="t2" x="66" y="274" text-anchor="end">1 Mb/s</text>
  <path class="grid" d="M74 215.1L560 215.1"/>
  <text class="t2" x="66" y="219.1" text-anchor="end">10 Mb/s</text>
  <path class="grid" d="M74 160.3L560 160.3"/>
  <text class="t2" x="66" y="164.3" text-anchor="end">100 Mb/s</text>
  <path class="grid" d="M74 105.4L560 105.4"/>
  <text class="t2" x="66" y="109.4" text-anchor="end">1 Gb/s</text>
  <path class="grid" d="M74 50.5L560 50.5"/>
  <text class="t2" x="66" y="54.5" text-anchor="end">10 Gb/s</text>
  <path class="axis" d="M74 270L74 275"/>
  <text class="t2" x="74" y="290" text-anchor="middle">0.1 ms</text>
  <path class="axis" d="M213.8 270L213.8 275"/>
  <text class="t2" x="213.8" y="290" text-anchor="middle">1 ms</text>
  <path class="axis" d="M353.5 270L353.5 275"/>
  <text class="t2" x="353.5" y="290" text-anchor="middle">10 ms</text>
  <path class="axis" d="M493.3 270L493.3 275"/>
  <text class="t2" x="493.3" y="290" text-anchor="middle">100 ms</text>
  <path class="axis" d="M74 34V270H560"/>
  <text class="t2" x="317" y="310" text-anchor="middle">round-trip time (log scale)</text>
  <text class="t2" x="28" y="22">throughput limit (log scale)</text>
  <path class="s1" d="M74 65.9L560 256.7"/>
  <text class="th" x="568" y="260.7">64 KB window</text>
  <path class="s2" d="M74 50.5L203.1 50.5L560 190.6"/>
  <text class="th" x="568" y="194.6">1 MB</text>
  <path class="s3" d="M74 50.5L353.5 50.5L560 131.6"/>
  <text class="th" x="568" y="135.6">12.5 MB</text>
  <circle class="f3" cx="493.3" cy="105.4" r="4.5"/>
  <text class="t2" x="501.3" y="98.4">1 Gb/s at 100 ms</text>
  <circle class="f1" cx="493.3" cy="230.5" r="4.5"/>
  <text class="t2" x="485.3" y="248.5" text-anchor="end">5.2 Mb/s</text>
</svg>
<figcaption>Window divided by round-trip time, on a 10 Gb/s link. With a 64 KB window the link speed stops mattering beyond a twentieth of a millisecond. The same server software that saturates a link inside the building delivers 5 Mb/s across an ocean.</figcaption>
</figure>

Linux grows its socket buffers automatically up to the limits in `net.ipv4.tcp_rmem` and `tcp_wmem`. Raise those for long, fast paths. Setting `SO_RCVBUF` in the application switches the automatic tuning off, which is a common way to make a fast server slow.

### Little's Law

For any stable system, with $L$ the average number of requests inside, $\lambda$ the throughput and $W$ the average time each spends there:

$$L = \lambda W$$

It needs no assumption about distributions and answers most capacity questions. A client that sends 10 ms requests one at a time gets 100 per second; to get 5,000 per second at that latency it must keep 50 in flight. Read the other way: a service handling 2,000 requests per second at 40 ms has 80 requests inside at any moment, and needs that many threads, connections or slots.

### Utilization and Queueing

Little's law says how many requests are inside. It does not say why latency explodes before a system is full. That is the effect of randomness. Requests arrive in clumps and vary in size, so some find the server busy and wait. With random (Poisson) arrivals, exponentially distributed service times of mean $\tau$ and one server at utilization $\rho$, the mean response time is

$$T = \frac{\tau}{1 - \rho}$$

At 50% it is twice the service time, at 80% five times, at 90% ten times. With $c$ servers sharing **one** queue the mean is

$$T = \tau + \frac{C(c, \rho)\,\tau}{c\,(1 - \rho)}$$

where $C$ is the Erlang C probability that all servers are busy on arrival. Since $C \le 1$, the waiting part shrinks at least as fast as $1/c$.

{% include lab.html id="queueing" title="The price of utilization" caption="Move utilization from 80% to 95% and watch the right-hand chart as well as the mean. Then change the number of servers at a fixed load: a shared queue becomes nearly free, and a queue for each server does not improve at all, because a request can be stuck behind a slow one while another server is idle." %}

What follows for design:

- **Plan for 60 to 80% utilization** on anything latency-sensitive. The last 20% of capacity is not usable, and the closer you are to the edge, the more a small rise in load costs.
- **Share queues.** One pool of 16 workers beats 16 workers with their own queues. If a load balancer cannot hold a central queue, sending each request to the less loaded of two random servers recovers most of the benefit.
- **Reduce variance.** A few slow requests delay everyone behind them. Give large jobs a separate pool.
- **Bound every queue** and reject what does not fit. An unbounded queue turns overload into a latency of minutes, by which time the clients have gone and the work is wasted.

[Queueing models](../technology/networking/performance-and-security.html#queueing-models) derives the formulas and covers bursty arrivals.

### Tail Latency

If a response needs 100 backends and each is slow 1% of the time,

$$P(\text{at least one slow}) = 1 - 0.99^{100} \approx 0.63 ,$$

so most responses see somebody's p99. Fan-out makes the tail the typical case. Remedies: ask fewer backends, pass deadlines down the call graph, and send a **hedged request** to a second replica when the first has not answered within its p95 time. That adds about 5% load and removes most of the tail, if the slowness is specific to a server and not to the request. More in [Resilience Patterns](../distributed-systems/resilience-patterns.html).

## Protocol Choice

### Handshake cost

<figure class="fig fig--wide">
<svg viewBox="0 0 720 266" role="img" aria-label="Time before the first response byte for five connection setups on a 100 millisecond path">
  <text x="216" y="36" text-anchor="end">TCP + TLS 1.2, new</text>
  <rect class="w4" x="226" y="16" width="110.4" height="30"/>
  <text class="t2" x="281.2" y="36" text-anchor="middle">TCP</text>
  <rect class="w2" x="336.4" y="16" width="110.4" height="30"/>
  <text class="t2" x="391.6" y="36" text-anchor="middle">TLS</text>
  <rect class="w2" x="446.8" y="16" width="110.4" height="30"/>
  <text class="t2" x="502" y="36" text-anchor="middle">TLS</text>
  <rect class="w1" x="557.2" y="16" width="110.4" height="30"/>
  <text class="t2" x="612.4" y="36" text-anchor="middle">request</text>
  <text x="216" y="76" text-anchor="end">TCP + TLS 1.3, new</text>
  <rect class="w4" x="226" y="56" width="110.4" height="30"/>
  <text class="t2" x="281.2" y="76" text-anchor="middle">TCP</text>
  <rect class="w2" x="336.4" y="56" width="110.4" height="30"/>
  <text class="t2" x="391.6" y="76" text-anchor="middle">TLS</text>
  <rect class="w1" x="446.8" y="56" width="110.4" height="30"/>
  <text class="t2" x="502" y="76" text-anchor="middle">request</text>
  <text x="216" y="116" text-anchor="end">QUIC, new</text>
  <rect class="w2" x="226" y="96" width="110.4" height="30"/>
  <text class="t2" x="281.2" y="116" text-anchor="middle">QUIC + TLS</text>
  <rect class="w1" x="336.4" y="96" width="110.4" height="30"/>
  <text class="t2" x="391.6" y="116" text-anchor="middle">request</text>
  <text x="216" y="156" text-anchor="end">QUIC, resumed with 0-RTT</text>
  <rect class="w1" x="226" y="136" width="110.4" height="30"/>
  <text class="t2" x="281.2" y="156" text-anchor="middle">request</text>
  <text x="216" y="196" text-anchor="end">Any, connection reused</text>
  <rect class="w1" x="226" y="176" width="110.4" height="30"/>
  <text class="t2" x="281.2" y="196" text-anchor="middle">request</text>
  <path class="axis" d="M226 216L226 221"/>
  <text class="t2" x="226" y="236" text-anchor="middle">0 ms</text>
  <path class="axis" d="M336.4 216L336.4 221"/>
  <text class="t2" x="336.4" y="236" text-anchor="middle">100 ms</text>
  <path class="axis" d="M446.8 216L446.8 221"/>
  <text class="t2" x="446.8" y="236" text-anchor="middle">200 ms</text>
  <path class="axis" d="M557.2 216L557.2 221"/>
  <text class="t2" x="557.2" y="236" text-anchor="middle">300 ms</text>
  <path class="axis" d="M667.6 216L667.6 221"/>
  <text class="t2" x="667.6" y="236" text-anchor="middle">400 ms</text>
  <path class="axis" d="M226 216L667.6 216"/>
  <text class="t2" x="446.8" y="258" text-anchor="middle">time until the response starts to arrive, 100 ms round trip</text>
</svg>
<figcaption>Every block is one round trip. Protocol upgrades remove one or two; keeping the connection open removes all of them and needs no upgrade.</figcaption>
</figure>

A response that needs a new connection pays for setup, and then for slow start: a fresh TCP connection may send only about 10 packets (14 KB) in its first round trip. Data sent as 0-RTT can be replayed by an attacker, so accept it only for requests that are safe to repeat.

### Which protocol

| Workload | Use | Why |
|----------|-------------|---|
| Web and mobile clients | HTTP/2, and HTTP/3 where the network is lossy or changes | One connection for many requests. HTTP/3 stalls only the affected stream when a packet is lost, and survives a switch from Wi-Fi to cellular |
| Calls between services | Long-lived pooled HTTP/2 (gRPC) | Setup disappears; loss is rare inside a datacenter |
| Bulk transfer | TCP, sized for the bandwidth-delay product | Mature kernel and NIC offloads, least CPU per byte |
| Live media, game state | UDP-based: WebRTC, QUIC datagrams, custom | Late data is worthless, so do not wait for retransmission |

QUIC runs in user space and usually costs more CPU per byte than TCP with TLS, although segmentation offload has narrowed the gap. How the protocols work is in [Transport & Protocols](../technology/networking/transport-and-protocols.html).

### Transport tuning knobs

| Setting | Effect |
|---------|--------|
| `TCP_NODELAY` | Turns off Nagle's algorithm, which holds back small writes while data is unacknowledged. Set it for request/response traffic, and assemble each message into one write yourself |
| Congestion control | CUBIC is the Linux default. BBR models the path and does not treat every loss as congestion, which helps on long lossy routes |
| Buffer limits (`tcp_rmem`, `tcp_wmem`) | Must cover the bandwidth-delay product of the longest path you serve |
| NIC offloads (TSO, GRO), receive-side scaling | Less CPU per packet, spread across cores |

## Batching and Pipelining

**Batching** merges many operations into one. **Pipelining** sends the next request without waiting for the last answer. Both pay the round trip once and not once per item.

```python
import redis

r = redis.Redis()

# One round trip per command. At 1 ms each: 10 seconds.
for i in range(10_000):
    r.set(f"key:{i}", i)

# Commands are buffered and sent together: a few round trips in total.
with r.pipeline(transaction=False) as pipe:
    for i in range(10_000):
        pipe.set(f"key:{i}", i)
    pipe.execute()
```

The same idea appears as multi-row `INSERT` and `COPY` in databases, DataLoader in GraphQL, and group commit in write-ahead logs. How large should a batch be? The answer follows from two costs:

<figure class="fig">
<svg viewBox="0 0 720 320" role="img" aria-label="Throughput and mean added delay against batch size">
  <path class="grid" d="M64 260L540 260"/>
  <text class="t2" x="56" y="264" text-anchor="end">0%</text>
  <path class="grid" d="M64 206.2L540 206.2"/>
  <text class="t2" x="56" y="210.2" text-anchor="end">25%</text>
  <path class="grid" d="M64 152.4L540 152.4"/>
  <text class="t2" x="56" y="156.4" text-anchor="end">50%</text>
  <path class="grid" d="M64 98.6L540 98.6"/>
  <text class="t2" x="56" y="102.6" text-anchor="end">75%</text>
  <path class="grid" d="M64 44.8L540 44.8"/>
  <text class="t2" x="56" y="48.8" text-anchor="end">100%</text>
  <path class="axis" d="M64 260L64 265"/>
  <text class="t2" x="64" y="280" text-anchor="middle">1</text>
  <path class="axis" d="M222.7 260L222.7 265"/>
  <text class="t2" x="222.7" y="280" text-anchor="middle">10</text>
  <path class="axis" d="M381.3 260L381.3 265"/>
  <text class="t2" x="381.3" y="280" text-anchor="middle">100</text>
  <path class="axis" d="M540 260L540 265"/>
  <text class="t2" x="540" y="280" text-anchor="middle">1,000</text>
  <path class="axis" d="M64 34V260H540"/>
  <text class="t2" x="302" y="300" text-anchor="middle">items per batch (log scale)</text>
  <text class="t2" x="18" y="22">share of the time spent on useful work</text>
  <path class="s1" d="M64 255.8L71.9 255.3L79.9 254.7L87.8 254.1L95.7 253.4L103.7 252.6L111.6 251.7L119.5 250.8L127.5 249.7L135.4 248.5L143.3 247.2L151.3 245.7L159.2 244.1L167.1 242.3L175.1 240.4L183 238.2L190.9 235.9L198.9 233.3L206.8 230.5L214.7 227.4L222.7 224.1L230.6 220.6L238.5 216.7L246.5 212.6L254.4 208.2L262.3 203.5L270.3 198.6L278.2 193.4L286.1 188L294.1 182.4L302 176.6L309.9 170.7L317.9 164.6L325.8 158.4L333.7 152.3L341.7 146.1L349.6 139.9L357.5 133.9L365.5 127.9L373.4 122.1L381.3 116.5L389.3 111.1L397.2 105.9L405.1 101L413.1 96.4L421 92L428.9 87.9L436.9 84.1L444.8 80.5L452.7 77.2L460.7 74.1L468.6 71.3L476.5 68.8L484.5 66.4L492.4 64.3L500.3 62.3L508.3 60.6L516.2 59L524.1 57.5L532.1 56.2L540 55"/>
  <circle class="f2" cx="64" cy="255.8" r="4.5"/>
  <circle class="f2" cx="333.6" cy="152.4" r="4.5"/>
  <circle class="f2" cx="485" cy="66.3" r="4.5"/>
  <text class="t2" x="74" y="247.7">1 item: 2%</text>
  <text class="t2" x="323.6" y="146.4" text-anchor="end">50 items: 50%</text>
  <text class="t2" x="475" y="58.3" text-anchor="end">450 items: 90%</text>
</svg>
<figcaption>A fixed cost of 100 µs per operation and 2 µs per item. Efficiency reaches half at the batch size where both are equal (50) and then flattens: going from 1 to 50 items multiplies throughput by 25, and going from 50 to 450 by less than 2, while the wait to fill the batch grows nine times.</figcaption>
</figure>

Waiting for a batch to fill delays its first item. Production systems flush at **a maximum size or a maximum delay, whichever comes first**, so a quiet period never strands a request. In Kafka's producer these are `batch.size` and `linger.ms`. A simpler rule needs no timer: send whatever has accumulated as soon as the previous batch returns. Batches are then small when idle and grow with load.

## Compression

Compression trades CPU for bytes. For a payload of $S$ bytes and a link of $B$ bytes per second it pays when

$$
\frac{S}{v_c} + \frac{S}{r B} + \frac{S}{v_d} < \frac{S}{B}
$$

with ratio $r$, and compression and decompression speeds $v_c$ and $v_d$. A worked case: a codec with $r = 3$, $v_c = 500$ MB/s and $v_d = 1{,}500$ MB/s spends 2.67 ms of CPU per megabyte. At 1 Gb/s, a megabyte takes 8 ms raw and $2.67 + 2.67 = 5.3$ ms compressed, so it wins. At 10 Gb/s it takes 0.8 ms raw, and compression makes it almost four times slower. The break-even here is 2 Gb/s. (Streaming the stages in parallel moves the limit to the slowest stage.)

| Codec | Character | Typical use |
|-------|-------|-------------|
| LZ4 | Fastest, modest ratio | Memory pages, block storage, fast networks |
| Zstandard | Wide range of levels, very fast decompression, dictionaries | Logs, databases, RPC, HTTP |
| Brotli | Best on text at high levels, slow to compress | Static web files, compressed once at build time |
| gzip | Universal | Clients that support nothing else |

All major browsers accept `Content-Encoding: zstd` (Chrome 123 and Firefox 126 in 2024, Safari 26.3 in February 2026 on the then current Apple systems).

- **Precompress static files** at the highest level. Use a fast level for responses made on demand.
- **Skip** images, video, encrypted data, and bodies below about 1 KB.
- **Use a dictionary for many small similar messages.** A 200-byte JSON record has little internal repetition, but shares most of its text with its neighbors. On the web, Compression Dictionary Transport (RFC 9842) lets the old version of a file serve as the dictionary for the new one; Chromium browsers support it.
- **Never compress secrets together with attacker-controlled text** over TLS. The size leaks the secret (CRIME, BREACH).

## Connection Pooling

A new connection costs a TCP handshake, a TLS handshake and slow start, plus authentication and, in PostgreSQL, a new server process. A pool keeps connections open and lends them out.

```python
from sqlalchemy import create_engine, text

engine = create_engine(
    "postgresql+psycopg://user:pass@host/db",
    pool_size=10,         # connections kept open
    max_overflow=5,       # temporary extras during bursts
    pool_timeout=5,       # seconds a caller waits before failing
    pool_recycle=1800,    # replace connections older than 30 minutes
    pool_pre_ping=True,   # test a connection before lending it
)

with engine.connect() as conn:                  # returned on exit
    rows = conn.execute(text("SELECT 1")).all()
```

**Sizing.** Little's law gives the need: 400 queries per second that each hold a connection for 10 ms use 4 on average, and 10 leaves room for bursts. More is not better. A database runs about as many queries at once as it has cores and disks to serve them, and further connections only move the queue inside the server, where it holds locks and memory. Many application instances should share a pooler such as PgBouncer.

| Hazard | Symptom | Defense |
|--------|---------|---------|
| Stale connection | Errors after quiet periods, because a NAT or load balancer dropped it | Test before use; idle timeout shorter than the middlebox's |
| Exhaustion | Callers block and latency jumps | Statement timeouts, always return connections, alert on the wait time |
| Uneven load | New backends get no traffic on long-lived HTTP/2 connections | Maximum connection age, client-side balancing |

For HTTP, create one client per process. One client per request discards the pool every time.

## Storage I/O Patterns

Storage obeys the same arithmetic. Throughput is operations per second times their size, and Little's law connects operations per second to queue depth.

<figure class="fig">
<svg viewBox="0 0 720 320" role="img" aria-label="IOPS and latency against queue depth for a modelled SSD">
  <path class="grid" d="M64 250L352 250"/>
  <text class="t2" x="56" y="254" text-anchor="end">0</text>
  <path class="grid" d="M64 197L352 197"/>
  <text class="t2" x="56" y="201" text-anchor="end">200</text>
  <path class="grid" d="M64 144L352 144"/>
  <text class="t2" x="56" y="148" text-anchor="end">400</text>
  <path class="grid" d="M64 91L352 91"/>
  <text class="t2" x="56" y="95" text-anchor="end">600</text>
  <path class="grid" d="M64 38L352 38"/>
  <text class="t2" x="56" y="42" text-anchor="end">800</text>
  <path class="axis" d="M64 250L64 255"/>
  <text class="t2" x="64" y="270" text-anchor="middle">1</text>
  <path class="axis" d="M136 250L136 255"/>
  <text class="t2" x="136" y="270" text-anchor="middle">4</text>
  <path class="axis" d="M208 250L208 255"/>
  <text class="t2" x="208" y="270" text-anchor="middle">16</text>
  <path class="axis" d="M280 250L280 255"/>
  <text class="t2" x="280" y="270" text-anchor="middle">64</text>
  <path class="axis" d="M352 250L352 255"/>
  <text class="t2" x="352" y="270" text-anchor="middle">256</text>
  <path class="axis" d="M64 38V250H352"/>
  <text class="t2" x="208" y="290" text-anchor="middle">requests in flight (log scale)</text>
  <text class="t2" x="18" y="26">thousand IOPS</text>
  <path class="s1" d="M64 246.7L68.5 246.4L73 246.1L77.5 245.7L82 245.3L86.5 244.9L91 244.5L95.5 244L100 243.5L104.5 242.9L109 242.3L113.5 241.6L118 240.9L122.5 240.1L127 239.3L131.5 238.3L136 237.3L140.5 236.3L145 235.1L149.5 233.9L154 232.5L158.5 231.1L163 229.5L167.5 227.9L172 226.1L176.5 224.2L181 222.2L185.5 220L190 217.7L194.5 215.3L199 212.7L203.5 210L208 207.1L212.5 204L217 200.8L221.5 197.5L226 194L230.5 190.3L235 186.6L239.5 182.6L244 178.6L248.5 174.4L253 170.2L257.5 165.8L262 161.4L266.5 156.9L271 152.3L275.5 147.8L280 143.2L284.5 138.6L289 134L293.5 129.5L298 125L302.5 120.6L307 116.3L311.5 112L316 107.9L320.5 103.9L325 100.1L329.5 96.3L334 92.7L338.5 89.3L343 86L347.5 82.9L352 79.9"/>
  <circle class="f1" cx="64" cy="246.7" r="3.6"/>
  <circle class="f1" cx="100" cy="243.5" r="3.6"/>
  <circle class="f1" cx="136" cy="237.3" r="3.6"/>
  <circle class="f1" cx="172" cy="226.1" r="3.6"/>
  <circle class="f1" cx="208" cy="207.1" r="3.6"/>
  <circle class="f1" cx="244" cy="178.6" r="3.6"/>
  <circle class="f1" cx="280" cy="143.2" r="3.6"/>
  <circle class="f1" cx="316" cy="107.9" r="3.6"/>
  <circle class="f1" cx="352" cy="79.9" r="3.6"/>
  <path class="edge dash" d="M64 38L352 38"/>
  <text class="t2" x="74" y="54">device limit: 64 units / 80 µs</text>
  <path class="grid" d="M416 250L704 250"/>
  <text class="t2" x="408" y="254" text-anchor="end">0</text>
  <path class="grid" d="M416 197L704 197"/>
  <text class="t2" x="408" y="201" text-anchor="end">100</text>
  <path class="grid" d="M416 144L704 144"/>
  <text class="t2" x="408" y="148" text-anchor="end">200</text>
  <path class="grid" d="M416 91L704 91"/>
  <text class="t2" x="408" y="95" text-anchor="end">300</text>
  <path class="grid" d="M416 38L704 38"/>
  <text class="t2" x="408" y="42" text-anchor="end">400</text>
  <path class="axis" d="M416 250L416 255"/>
  <text class="t2" x="416" y="270" text-anchor="middle">1</text>
  <path class="axis" d="M488 250L488 255"/>
  <text class="t2" x="488" y="270" text-anchor="middle">4</text>
  <path class="axis" d="M560 250L560 255"/>
  <text class="t2" x="560" y="270" text-anchor="middle">16</text>
  <path class="axis" d="M632 250L632 255"/>
  <text class="t2" x="632" y="270" text-anchor="middle">64</text>
  <path class="axis" d="M704 250L704 255"/>
  <text class="t2" x="704" y="270" text-anchor="middle">256</text>
  <path class="axis" d="M416 38V250H704"/>
  <text class="t2" x="560" y="290" text-anchor="middle">requests in flight (log scale)</text>
  <text class="t2" x="370" y="26">mean latency, µs</text>
  <path class="s2" d="M416 207.6L420.5 207.5L425 207.5L429.5 207.4L434 207.3L438.5 207.2L443 207.1L447.5 207L452 206.9L456.5 206.8L461 206.7L465.5 206.5L470 206.4L474.5 206.2L479 206L483.5 205.8L488 205.6L492.5 205.4L497 205.1L501.5 204.8L506 204.5L510.5 204.2L515 203.8L519.5 203.4L524 203L528.5 202.5L533 202L537.5 201.4L542 200.8L546.5 200.1L551 199.3L555.5 198.5L560 197.7L564.5 196.7L569 195.7L573.5 194.5L578 193.3L582.5 191.9L587 190.4L591.5 188.8L596 187.1L600.5 185.1L605 183.1L609.5 180.8L614 178.3L618.5 175.6L623 172.6L627.5 169.4L632 165.9L636.5 162L641 157.8L645.5 153.3L650 148.3L654.5 142.9L659 137L663.5 130.5L668 123.5L672.5 115.8L677 107.4L681.5 98.3L686 88.3L690.5 77.5L695 65.6L699.5 52.7L704 38.7"/>
  <circle class="f2" cx="416" cy="207.6" r="3.6"/>
  <circle class="f2" cx="452" cy="206.9" r="3.6"/>
  <circle class="f2" cx="488" cy="205.6" r="3.6"/>
  <circle class="f2" cx="524" cy="203" r="3.6"/>
  <circle class="f2" cx="560" cy="197.7" r="3.6"/>
  <circle class="f2" cx="596" cy="187.1" r="3.6"/>
  <circle class="f2" cx="632" cy="165.9" r="3.6"/>
  <circle class="f2" cx="668" cy="123.5" r="3.6"/>
  <circle class="f2" cx="704" cy="38.7" r="3.6"/>
</svg>
<figcaption>A model of an SSD as 64 independent flash units, each taking 80 µs per read, with requests landing on random units. One request at a time gets 12,500 IOPS. Throughput climbs almost for free until several requests want the same unit; after that, extra depth buys mostly waiting. The knee is where to operate.</figcaption>
</figure>

A single thread that reads synchronously uses about 2% of this device. More threads, or asynchronous I/O, use the rest. On a real device, measure the curve with `fio` at several depths and stop just past the knee.

**Sequential or random?** On a hard disk every random access costs a seek of 5 to 10 ms, so streaming is over 100 times faster. On an SSD the gap for reads is small at high queue depth, but random *writes* still cost extra, because flash is erased in large blocks and live data must be moved out of the way. This is why storage engines turn random writes into sequential ones, with [write-ahead logs and LSM trees](../technology/database-design/storage-internals.html).

| Mode | Behavior | Use when |
|------|----------|----------|
| Buffered (default) | Through the page cache | Almost always |
| Direct (`O_DIRECT`) | Bypasses the cache; needs aligned buffers and sizes | The application has its own cache |
| `mmap` | File pages appear in the address space | Read-mostly random access; no control over eviction or I/O errors |
| Asynchronous (`io_uring`, Windows IOCP) | Many operations per thread | High queue depths, many sockets |

`io_uring` shares two rings with the kernel, one for requests and one for completions, so a batch of operations needs a single system call or none. Some container runtimes and platforms disable it for security reasons, so check the target. Its [mechanics and an example](../linux/filesystems-and-storage.html#io_uring) are on the Linux page.

## The Page Cache

The kernel keeps file contents in free memory. It decides whether a "disk" read takes 100 ns or 100 µs, and it accounts for most benchmark results that look too good. The [life of a write](../linux/filesystems-and-storage.html#the-life-of-a-write) explains it in full; for performance, remember four things.

- **`write()` returns before the data is safe.** Only `fsync` makes it durable, and that is a device round trip. **Group commit** gathers many transactions into one `fsync`, which is batching once more.
- **One large scan can evict everyone's hot data.** For backups and exports call `posix_fadvise` with `POSIX_FADV_DONTNEED` on what you have consumed, or use direct I/O.
- **Readahead** helps sequential reads and wastes bandwidth on random ones. Say which you are doing with `POSIX_FADV_SEQUENTIAL` or `POSIX_FADV_RANDOM`.
- **Test with the cache in the state you will have in production**: cold after a deployment, or warm and shared with other programs.

## Zero-Copy

A server that sends a file with `read()` and `write()` moves the bytes into its own memory and back out, although it never looks at them.

```mermaid
flowchart LR
    subgraph T["read() + write(): 2 CPU copies"]
        direction LR
        D1["Disk"] -->|DMA| P1["Page cache"] -->|copy| U1["User buffer"] -->|copy| S1["Socket buffer"] -->|DMA| N1["NIC"]
    end
    subgraph Z["sendfile(): none"]
        direction LR
        D2["Disk"] -->|DMA| P2["Page cache"] -->|"DMA"| N2["NIC"]
    end
```

| Mechanism (Linux) | What it does |
|-------------------|--------------|
| `sendfile()` | File to socket inside the kernel. The classic fast path for static files |
| `splice()` | The same between any two descriptors through a pipe; used by proxies |
| Kernel TLS | Encrypts in the kernel or the NIC, so `sendfile` works for HTTPS |
| `MSG_ZEROCOPY`, `io_uring` `SEND_ZC` | Sends straight from user memory; the buffer may not be touched until a completion arrives. Pays above roughly 10 KB |
| `io_uring` zero-copy receive (Linux 6.15) | Receives into user memory; needs support from the NIC |
| AF_XDP, DPDK, RDMA | Bypass much or all of the kernel's network stack |

```c
#include <errno.h>
#include <sys/sendfile.h>
#include <sys/types.h>

// Send a whole file on a blocking socket. Returns 0 on success.
int send_file(int client_fd, int file_fd, off_t size) {
    off_t offset = 0;
    while (offset < size) {
        ssize_t n = sendfile(client_fd, file_fd, &offset, size - offset);
        if (n == 0) return -1;                      // the file shrank
        if (n < 0 && errno != EINTR) return -1;
    }
    return 0;
}
```

It pays for file servers, video, proxies and log shipping. For small messages the bookkeeping costs more than the copy.

## Finding the Wait

| Question | Tools |
|----------|-------|
| Waiting, or computing? | Off-CPU flame graphs (`offcputime` from BCC), `pidstat -d` |
| What is the device doing? | `iostat -x`, `biolatency` |
| Which system calls are slow? | `perf trace`, `strace -c` (high overhead) |
| What does this connection see? | `ss -ti`: round-trip time, congestion window, retransmissions |
| Which hop of a request is slow? | [Distributed tracing](../observability/tracing.html) |
| What is the ceiling? | `iperf3` for a path, `fio` for a device |

Then ask one question. Is the channel **idle while someone waits**? Remove round trips, batch, and raise concurrency. Is it **full**? Compress, transfer less, and stop copying. Is it **in between, with latency climbing**? That is queueing: add headroom, share queues, or shed load.

## See also

- [Performance, QoS & Security](../technology/networking/performance-and-security.html): queueing theory and buffers in the network
- [Filesystems & Storage](../linux/filesystems-and-storage.html): durability, the block layer and `io_uring`
- [Algorithmic Optimization](algorithmic-optimization.html#caching-and-memoization): caches, the round trip you never make
- [Resilience Patterns](../distributed-systems/resilience-patterns.html): timeouts, retries and load shedding
