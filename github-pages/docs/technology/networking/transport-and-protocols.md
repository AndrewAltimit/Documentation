---
layout: docs
title: "Networking: Transport & Application Protocols"
description: "How TCP, UDP and QUIC deliver data and share the network, and the protocols built on them: HTTP, DNS, DHCP and SSH."
permalink: /docs/technology/networking/transport-and-protocols.html
---

The network layer delivers packets to a host. The **transport layer** delivers them to the right application and decides what "delivery" means: reliable and ordered (TCP), best-effort (UDP), or reliable, multiplexed and encrypted (QUIC, over UDP). The hard part is not reliability but restraint. No sender knows how fast the path is or who else is using it, and the way each one finds out, [congestion control](#congestion-control), decides how fast and how responsive the internet feels.

## Ports and Multiplexing

A host runs many networked programs at once. The transport layer tells their traffic apart with 16-bit **port numbers**. A connection is identified by its **5-tuple** (protocol, source address, source port, destination address, destination port), so one web server on port 443 can hold millions of simultaneous connections, each from a different client address or port.

| Range | Name | Assigned by |
|-------|------|-------------|
| 0–1023 | Well-known (system) ports | IANA; binding usually needs privileges |
| 1024–49151 | Registered ports | IANA registration |
| 49152–65535 | Dynamic / ephemeral | Chosen by the OS for outgoing connections (Linux defaults to 32768–60999) |

Ports worth knowing:

| Port | Transport | Service |
|------|-----------|---------|
| 22 | TCP | SSH |
| 25 / 587 | TCP | SMTP relay / mail submission |
| 53 | UDP, TCP | DNS |
| 67 / 68 | UDP | DHCP server / client |
| 80 | TCP | HTTP |
| 123 | UDP | NTP |
| 143 / 993 | TCP | IMAP / IMAP over TLS |
| 443 | TCP, UDP | HTTPS (HTTP/1.1, HTTP/2 over TCP; HTTP/3 over QUIC on UDP) |
| 853 | TCP, UDP | DNS over TLS / DNS over QUIC |
| 3306 | TCP | MySQL |
| 5432 | TCP | PostgreSQL |
| 6379 | TCP | Redis |

## TCP: Reliable Byte Streams

TCP (RFC 9293, which in 2022 consolidated the original RFC 793 and decades of updates) gives applications a reliable, ordered, bidirectional **byte stream** over an unreliable packet network. It provides:

- **Reliability.** Every byte has a sequence number; the receiver acknowledges what it has received and the sender retransmits what is lost.
- **Ordering.** Out-of-order segments are buffered and delivered in sequence.
- **Flow control.** The receiver advertises a window so a fast sender cannot overrun a slow receiver.
- **Congestion control.** The sender limits itself so it does not overrun the *network* (see [below](#congestion-control)).

<figure class="fig fig--wide">
<svg viewBox="0 0 740 210" role="img" aria-label="TCP header laid out in rows of 32 bits: ports, sequence number, acknowledgement number, data offset, flags, receive window, checksum, urgent pointer.">
  <text class="t2" x="36.8" y="16" text-anchor="middle">0</text>
  <text class="t2" x="208.8" y="16" text-anchor="middle">8</text>
  <text class="t2" x="380.8" y="16" text-anchor="middle">16</text>
  <text class="t2" x="552.8" y="16" text-anchor="middle">24</text>
  <text class="t2" x="703.3" y="16" text-anchor="middle">31</text>
  <rect class="w1" x="26" y="26" width="344" height="34"/>
  <text x="198" y="48" text-anchor="middle">Source port</text>
  <rect class="w1" x="370" y="26" width="344" height="34"/>
  <text x="542" y="48" text-anchor="middle">Destination port</text>
  <rect class="w2" x="26" y="60" width="688" height="34"/>
  <text x="370" y="82" text-anchor="middle">Sequence number</text>
  <rect class="w2" x="26" y="94" width="688" height="34"/>
  <text x="370" y="116" text-anchor="middle">Acknowledgement number</text>
  <rect class="box" x="26" y="128" width="86" height="34"/>
  <text x="69" y="150" text-anchor="middle">Offset</text>
  <rect class="box" x="112" y="128" width="86" height="34"/>
  <text x="155" y="150" text-anchor="middle">Reserved</text>
  <rect class="w4" x="198" y="128" width="172" height="34"/>
  <text x="284" y="150" text-anchor="middle">Flags</text>
  <rect class="w3" x="370" y="128" width="344" height="34"/>
  <text x="542" y="150" text-anchor="middle">Receive window</text>
  <rect class="box" x="26" y="162" width="344" height="34"/>
  <text x="198" y="184" text-anchor="middle">Checksum</text>
  <rect class="box" x="370" y="162" width="344" height="34"/>
  <text x="542" y="184" text-anchor="middle">Urgent pointer</text>
</svg>
<figcaption>The 20-byte TCP header. Ports pick the application, sequence and acknowledgement numbers count bytes for reliability, the window implements flow control, and the eight flags (CWR, ECE, URG, ACK, PSH, RST, SYN, FIN) open, close and reset the connection and signal congestion. Options (MSS, window scale, SACK, timestamps) follow.</figcaption>
</figure>

### Connection Setup and Teardown

Before data flows, the two ends exchange initial sequence numbers in a **three-way handshake**. Closing is a separate exchange in each direction, because each side closes its half of the stream independently:

```mermaid
sequenceDiagram
    participant C as Client
    participant S as Server
    Note over C,S: Setup (1 RTT before data)
    C->>S: SYN (seq=x)
    S->>C: SYN-ACK (seq=y, ack=x+1)
    C->>S: ACK (ack=y+1), may carry data
    Note over C,S: Data transfer
    C->>S: data
    S->>C: data + ACKs
    Note over C,S: Teardown
    C->>S: FIN
    S->>C: ACK
    S->>C: FIN
    C->>S: ACK
    Note over C: TIME_WAIT (2 x MSL)
```

The handshake costs one round trip before any payload moves, and TLS 1.3 adds one more. This is why connection reuse (HTTP keep-alive, connection pools), TCP Fast Open, and QUIC's combined handshake matter so much for latency.

The side that closes first enters **TIME_WAIT** for twice the maximum segment lifetime (60 seconds on Linux) so that delayed segments from the old connection cannot be mistaken for a new one. Busy clients that open many short connections to one server can exhaust ephemeral ports this way: 28,232 ports held for 60 seconds each allow only about 470 new connections per second to one destination.

The full connection lifecycle as a state machine (simplified; simultaneous open and close are omitted):

```mermaid
stateDiagram-v2
    [*] --> CLOSED
    CLOSED --> LISTEN: passive open (server)
    CLOSED --> SYN_SENT: active open / send SYN
    LISTEN --> SYN_RCVD: recv SYN / send SYN-ACK
    SYN_SENT --> ESTABLISHED: recv SYN-ACK / send ACK
    SYN_RCVD --> ESTABLISHED: recv ACK
    ESTABLISHED --> FIN_WAIT_1: close / send FIN
    ESTABLISHED --> CLOSE_WAIT: recv FIN / send ACK
    FIN_WAIT_1 --> FIN_WAIT_2: recv ACK
    FIN_WAIT_2 --> TIME_WAIT: recv FIN / send ACK
    CLOSE_WAIT --> LAST_ACK: close / send FIN
    LAST_ACK --> CLOSED: recv ACK
    TIME_WAIT --> CLOSED: 2 x MSL timeout
```

A pile-up of sockets in `CLOSE_WAIT` (visible with `ss -tan state close-wait`) almost always means an application bug: the peer closed, but the local program never called `close()`.

### Acknowledgements and Retransmission

TCP acknowledgements are **cumulative**: `ack=n` means "I have every byte before *n*". The sender detects loss in two ways:

- **Fast retransmit.** If a segment is lost but later ones arrive, the receiver keeps repeating the same ACK. Three **duplicate ACKs** tell the sender to retransmit immediately. The **SACK** option (selective acknowledgement, RFC 2018) lets the receiver list exactly which blocks it holds, so several losses in one window can be repaired in one round trip. Modern stacks also use **RACK-TLP** (RFC 8985), which detects loss by elapsed time rather than by counting duplicates.
- **Retransmission timeout (RTO).** If nothing is acknowledged for too long, the sender assumes loss and retransmits. The timer is derived from measured round-trip times (RFC 6298). For each new RTT sample $R'$:

$$
\begin{aligned}
\mathrm{RTTVAR} &\leftarrow (1-\beta)\,\mathrm{RTTVAR} + \beta\,\lvert \mathrm{SRTT} - R' \rvert \\
\mathrm{SRTT} &\leftarrow (1-\alpha)\,\mathrm{SRTT} + \alpha\, R' \\
\mathrm{RTO} &= \mathrm{SRTT} + \max\left(G,\; 4\,\mathrm{RTTVAR}\right)
\end{aligned}
$$

with $\alpha = 1/8$, $\beta = 1/4$, and $G$ the clock granularity. Including the variance is the point: a path with a steady 100 ms RTT gets a tight timer, and one that swings between 50 and 200 ms gets a generous one. The first sample initialises $\mathrm{SRTT} = R$ and $\mathrm{RTTVAR} = R/2$. The RFC recommends a minimum RTO of 1 second; Linux uses 200 ms. Each timeout doubles the RTO (exponential backoff).

### Flow Control and the Bandwidth-Delay Product

Each ACK carries the receiver's **window** (`rwnd`): how many more bytes it can buffer. The sender may have at most $\min(\mathrm{rwnd}, \mathrm{cwnd})$ unacknowledged bytes in flight, where `cwnd` is the congestion window.

To keep a path full, the amount in flight must equal the **bandwidth-delay product (BDP)**:

$$
\mathrm{BDP} = \text{bottleneck bandwidth} \times \mathrm{RTT}
$$

A 1 Gbit/s path with a 50 ms RTT needs $10^9 \times 0.05 / 8$ bytes, or 6.25 MB, in flight. The original 16-bit window field caps out at 65,535 bytes, which would limit that path to about 10 Mbit/s, so the **window scale** option (RFC 7323) multiplies it by up to $2^{14}$. A connection that is slow on a long, fast path is very often limited by a small receive buffer rather than by the network; Linux auto-tunes buffers up to `net.ipv4.tcp_rmem`/`tcp_wmem` maximums.

## Congestion Control

If every sender transmitted as fast as its link allowed, router queues would overflow, packets would be dropped and retransmitted, and useful throughput would collapse. That happened on the early internet in 1986. Van Jacobson's fix (1988) was to make each TCP sender infer the network's capacity and back off when it is exceeded. The sender maintains a **congestion window** (`cwnd`) and adjusts it from feedback: ACKs mean "there is room", loss (or delay, or an ECN mark) means "slow down".

Three algorithms matter most today. Reno defines the baseline, CUBIC carries most TCP traffic, and BBR represents the alternative of modelling the path rather than waiting for loss. The lab runs all three packet by packet over one 20 Mbit/s bottleneck with a 40 ms base RTT.

{% include lab.html id="congestion-control" title="Congestion control on a shared bottleneck" caption="The bandwidth-delay product (BDP) here is 67 packets. Start with CUBIC against BBR and move the buffer slider: BBR takes nearly everything when the buffer is shallow and loses its lead when it is deep. Then try two CUBIC flows with a deep buffer (watch the delay), and one flow with 1% random loss (compare CUBIC with BBR)." %}

Some things the lab shows, with one flow unless noted:

| Setting | Result | Why |
|---|---|---|
| CUBIC, buffer 1 BDP | Full throughput, about 30 ms of standing delay | The window must overflow the queue to learn anything |
| CUBIC, buffer 8 BDP | Same throughput, about 270 ms of delay | Bigger buffers add only delay: bufferbloat |
| BBR, buffer 8 BDP | 98% of the link, under 3 ms of delay | It aims at one BDP in flight, not at a full queue |
| CUBIC, 1% random loss | About 4 Mbit/s of 20 | Every random loss is read as congestion |
| BBR, 1% random loss | Nearly 20 Mbit/s | Version 1 ignores loss; so it also ignores the losses it causes others |
| CUBIC against Reno, 2 BDP | CUBIC takes about 73% | Its window recovers faster after each shared loss |

The simulation is deliberately simple: equal RTTs, bulk data only, no ECN, and Reno and CUBIC without HyStart++ or pacing. Treat it as a guide to mechanisms, not a benchmark.

### Reno: Slow Start and AIMD

The classic algorithm (TCP Reno, refined as NewReno) switches between a few rules. `ssthresh` is the window size at which slow start hands over to congestion avoidance:

| Phase | Rule | Effect |
|-------|------|--------|
| **Slow start** | cwnd += 1 MSS per ACK | Doubles every RTT: exponential probing from a small initial window (10 MSS on modern stacks, RFC 6928) |
| **Congestion avoidance** | cwnd += MSS²/cwnd per ACK | Grows by about 1 MSS per RTT: **additive increase** |
| **Fast recovery** (3 dup ACKs) | ssthresh = cwnd/2; cwnd = ssthresh | **Multiplicative decrease**, then continue linearly |
| **Timeout** | ssthresh = cwnd/2; cwnd = 1 MSS | Severe congestion: restart slow start |

Additive-increase / multiplicative-decrease (**AIMD**) is what makes TCP stable and fair: competing flows that each grow linearly and halve on loss converge to equal shares of a bottleneck. The resulting window trace is the familiar sawtooth:

<figure class="fig fig--wide">
<svg viewBox="0 0 730 264" role="img" aria-label="Congestion window against time: exponential slow start to 64 segments, halving, linear growth, another halving, a collapse to one segment on timeout, and slow start again.">
  <path class="grid" d="M50 220H716"/>
  <text class="t2" x="44" y="224" text-anchor="end">0</text>
  <path class="grid" d="M50 162H716"/>
  <text class="t2" x="44" y="166" text-anchor="end">20</text>
  <path class="grid" d="M50 104H716"/>
  <text class="t2" x="44" y="108" text-anchor="end">40</text>
  <path class="grid" d="M50 46H716"/>
  <text class="t2" x="44" y="50" text-anchor="end">60</text>
  <text class="t2" x="50" y="238" text-anchor="middle">0</text>
  <text class="t2" x="152" y="238" text-anchor="middle">20</text>
  <text class="t2" x="254" y="238" text-anchor="middle">40</text>
  <text class="t2" x="356" y="238" text-anchor="middle">60</text>
  <text class="t2" x="458" y="238" text-anchor="middle">80</text>
  <text class="t2" x="560" y="238" text-anchor="middle">100</text>
  <text class="t2" x="662" y="238" text-anchor="middle">120</text>
  <path class="axis" d="M50 20V220H716"/>
  <path class="s1" d="M50 214.2L55.1 208.4L60.2 196.8L65.3 173.6L70.4 127.2L75.5 34.4L80.6 127.2L85.7 124.3L90.8 121.4L95.9 118.5L101 115.6L106.1 112.7L111.2 109.8L116.3 106.9L121.4 104L126.5 101.1L131.6 98.2L136.7 95.3L141.8 92.4L146.9 89.5L152 86.6L157.1 83.7L162.2 80.8L167.3 77.9L172.4 75L177.5 72.1L182.6 69.2L187.7 66.3L192.8 63.4L197.9 60.5L203 57.6L208.1 54.7L213.2 51.8L218.3 48.9L223.4 46L228.5 43.1L233.6 40.2L238.7 37.3L243.8 34.4L248.9 31.5L254 125.8L259.1 122.9L264.2 120L269.3 117.1L274.4 114.2L279.5 111.3L284.6 108.4L289.7 105.5L294.8 102.6L299.9 99.7L305 96.8L310.1 93.9L315.2 91L320.3 88.1L325.4 85.2L330.5 82.3L335.6 79.4L340.7 76.5L345.8 73.6L350.9 70.7L356 67.8L361.1 64.9L366.2 62L371.3 59.1L376.4 56.2L381.5 53.3L386.6 50.3L391.7 47.5L396.8 44.6L401.9 41.7L407 38.8L412.1 217.1L417.2 214.2L422.3 208.4L427.4 196.8L432.5 173.6L437.6 129.4L442.7 126.5L447.8 123.6L452.9 120.7L458 117.8L463.1 114.9L468.2 112L473.3 109.1L478.4 106.2L483.5 103.3L488.6 100.4L493.7 97.5L498.8 94.6L503.9 91.7L509 88.8L514.1 85.9L519.2 83L524.3 80.1L529.4 77.2L534.5 74.3L539.6 71.4L544.7 68.5L549.8 65.6L554.9 62.7L560 59.8L565.1 56.9L570.2 54L575.3 51.1L580.4 48.2L585.5 45.3L590.6 42.4L595.7 39.5L600.8 36.6L605.9 33.7L611 30.8L616.1 27.9L621.2 25L626.3 122.5L631.4 119.6L636.5 116.7L641.6 113.8L646.7 110.9L651.8 108L656.9 105.1L662 102.2L667.1 99.3L672.2 96.4L677.3 93.5L682.4 90.6L687.5 87.7L692.6 84.8L697.7 81.9L702.8 79L707.9 76.1L713 73.2"/>
  <text class="t2" x="383" y="258" text-anchor="middle">time (round trips)</text>
  <text class="t2" x="8" y="14">cwnd (segments)</text>
  <text class="t2" x="85.5" y="40.2">loss: halve</text>
  <text class="t2" x="82.6" y="185.2">slow start: doubles each round trip</text>
  <text class="t2" x="254.9" y="33.5">halve</text>
  <text class="t2" x="345.8" y="138.8" text-anchor="middle">+1 per round trip</text>
  <text class="t2" x="415" y="38.8">timeout: back to 1 segment</text>
  <text class="t2" x="442.7" y="170.7">slow start to ssthresh, then linear</text>
</svg>
<figcaption>Reno’s sawtooth, computed round by round. Slow start overshoots the path’s capacity and is cut in half; after that the window climbs by one segment per round trip until the next loss. A timeout costs far more than a fast retransmit.</figcaption>
</figure>

A useful consequence (the Mathis model) is that a Reno-style flow's throughput is bounded by its RTT and loss rate $p$:

$$
\text{throughput} \approx \frac{\mathrm{MSS}}{\mathrm{RTT}} \cdot \frac{C}{\sqrt{p}}, \qquad C \approx \sqrt{3/2}
$$

so a long-RTT path needs a vanishingly small loss rate to run at high speed. To sustain 10 Gbit/s at 100 ms with 1460-byte segments, $p$ must be about $2 \times 10^{-10}$: one loss in five billion packets. That limitation drove the newer algorithms.

### CUBIC

**CUBIC** (RFC 9438, 2023) is the default in Linux (since 2.6.19), Windows, and Apple platforms. It replaces linear growth with a cubic function of the time $t$ since the last loss:

$$
W(t) = C\,(t - K)^3 + W_{\max}, \qquad K = \sqrt[3]{\frac{W_{\max}(1-\beta)}{C}}
$$

where $W_{\max}$ is the window at the last loss, $\beta = 0.7$ is the decrease factor, and $C = 0.4$. The window climbs quickly back toward $W_{\max}$, plateaus near it (where loss last happened), then probes beyond it. Because growth depends on elapsed time rather than on ACK arrival, CUBIC is far less penalised by long RTTs than Reno.

<figure class="fig fig--wide">
<svg viewBox="0 0 730 284" role="img" aria-label="Window recovery after a loss at 1000 segments with a 100 ms round trip. CUBIC falls to 700 and regains 1000 after 9.1 seconds; Reno falls to 500 and needs 50 seconds.">
  <path class="grid" d="M50 240H710"/>
  <text class="t2" x="44" y="244" text-anchor="end">0</text>
  <path class="grid" d="M50 195H710"/>
  <text class="t2" x="44" y="199" text-anchor="end">250</text>
  <path class="grid" d="M50 150H710"/>
  <text class="t2" x="44" y="154" text-anchor="end">500</text>
  <path class="grid" d="M50 105H710"/>
  <text class="t2" x="44" y="109" text-anchor="end">750</text>
  <path class="grid" d="M50 60H710"/>
  <text class="t2" x="44" y="64" text-anchor="end">1000</text>
  <text class="t2" x="50" y="258" text-anchor="middle">0</text>
  <text class="t2" x="160" y="258" text-anchor="middle">10</text>
  <text class="t2" x="270" y="258" text-anchor="middle">20</text>
  <text class="t2" x="380" y="258" text-anchor="middle">30</text>
  <text class="t2" x="490" y="258" text-anchor="middle">40</text>
  <text class="t2" x="600" y="258" text-anchor="middle">50</text>
  <text class="t2" x="710" y="258" text-anchor="middle">60</text>
  <path class="axis" d="M50 20V240H710"/>
  <path class="s2" d="M50 114L52.8 109.7L55.5 105.6L58.3 101.7L61 98.1L63.8 94.6L66.5 91.4L69.3 88.4L72 85.6L74.8 83L77.5 80.6L80.3 78.3L83 76.2L85.8 74.3L88.5 72.5L91.3 70.9L94 69.5L96.8 68.1L99.5 66.9L102.3 65.9L105 64.9L107.8 64.1L110.5 63.3L113.3 62.7L116 62.1L118.8 61.6L121.5 61.2L124.3 60.9L127 60.7L129.8 60.4L132.5 60.3L135.3 60.2L138 60.1L140.8 60L143.5 60L146.3 60L149 60L151.8 60L154.5 60L157.3 60L160 59.9L162.8 59.9L165.5 59.8L168.3 59.7L171 59.5L173.8 59.3L176.5 59L179.3 58.6L182 58.2L184.8 57.7L187.5 57.1L190.3 56.5L193 55.7L195.8 54.8L198.5 53.8L201.3 52.7L204 51.5L206.8 50.1L209.5 48.6L212.3 46.9L215 45.1L217.8 43.1L220.5 41L223.3 38.7L226 36.2"/>
  <path class="s1" d="M50 150L710 42"/>
  <path class="axis dash" d="M50 60H710"/>
  <text x="402" y="114">Reno: +1 per round trip, back after 50 s</text>
  <text x="242.5" y="36.6">CUBIC: back after 9.1 s, then probes upward</text>
  <text class="t2" x="413" y="76" text-anchor="end">window at last loss</text>
  <text class="t2" x="380" y="278" text-anchor="middle">time since loss (s)</text>
  <text class="t2" x="8" y="14">cwnd (segments)</text>
</svg>
<figcaption>Recovery from one loss on a path that needs about 1,000 segments in flight at 100 ms RTT (roughly 120 Mbit/s). CUBIC’s flat section around the old maximum is deliberate: it lingers where loss last happened before probing beyond it.</figcaption>
</figure>

On short or slow paths the cubic curve would grow *more slowly* than Reno. CUBIC therefore also tracks what Reno would do and uses whichever window is larger.

### BBR

Loss-based algorithms have a structural problem: they back off only once buffers overflow. With large buffers they keep queues full and inflate latency (**bufferbloat**). With random, non-congestion loss they back off needlessly.

<figure class="fig">
<svg viewBox="0 0 700 354" role="img" aria-label="Delivery rate and round-trip time against data in flight. Up to one bandwidth-delay product the rate rises and the round-trip time is flat; beyond it the rate is flat and the round-trip time rises until the buffer overflows.">
  <rect class="box" x="210" y="24" width="300" height="286"/>
  <rect class="w2" x="510" y="24" width="170" height="286"/>
  <path class="axis" d="M60 36V146H680"/>
  <text class="t2" x="8" y="28">delivery rate</text>
  <path class="s1" d="M60 146L67.5 141.8L75 137.7L82.5 133.5L90 129.3L97.5 125.1L105 121L112.5 116.8L120 112.6L127.5 108.4L135 104.3L142.5 100.1L150 95.9L157.5 91.7L165 87.6L172.5 83.4L180 79.2L187.5 75L195 70.9L202.5 66.7L210 62.5L217.5 62.5L225 62.5L232.5 62.5L240 62.5L247.5 62.5L255 62.5L262.5 62.5L270 62.5L277.5 62.5L285 62.5L292.5 62.5L300 62.5L307.5 62.5L315 62.5L322.5 62.5L330 62.5L337.5 62.5L345 62.5L352.5 62.5L360 62.5L367.5 62.5L375 62.5L382.5 62.5L390 62.5L397.5 62.5L405 62.5L412.5 62.5L420 62.5L427.5 62.5L435 62.5L442.5 62.5L450 62.5L457.5 62.5L465 62.5L472.5 62.5L480 62.5L487.5 62.5L495 62.5L502.5 62.5L510 62.5"/>
  <path class="axis" d="M60 186V296H680"/>
  <text class="t2" x="8" y="178">round-trip time</text>
  <path class="s3" d="M60 266.9L67.5 266.9L75 266.9L82.5 266.9L90 266.9L97.5 266.9L105 266.9L112.5 266.9L120 266.9L127.5 266.9L135 266.9L142.5 266.9L150 266.9L157.5 266.9L165 266.9L172.5 266.9L180 266.9L187.5 266.9L195 266.9L202.5 266.9L210 266.9L217.5 265.5L225 264L232.5 262.5L240 261.1L247.5 259.6L255 258.2L262.5 256.7L270 255.3L277.5 253.8L285 252.4L292.5 250.9L300 249.5L307.5 248L315 246.5L322.5 245.1L330 243.6L337.5 242.2L345 240.7L352.5 239.3L360 237.8L367.5 236.4L375 234.9L382.5 233.5L390 232L397.5 230.5L405 229.1L412.5 227.6L420 226.2L427.5 224.7L435 223.3L442.5 221.8L450 220.4L457.5 218.9L465 217.5L472.5 216L480 214.5L487.5 213.1L495 211.6L502.5 210.2L510 208.7"/>
  <path class="s1" d="M510 62.5H680"/>
  <path class="s3" d="M510 208.7H680"/>
  <text class="t2" x="135" y="137.3" text-anchor="middle">path not full</text>
  <text class="t2" x="360" y="114.3" text-anchor="middle">queue building: no more throughput</text>
  <text class="t2" x="572" y="114.3" text-anchor="middle">packets dropped</text>
  <text class="t2" x="340" y="227.8" text-anchor="end">only more delay</text>
  <circle class="fa" cx="210" cy="62.5" r="6"/>
  <text class="th" x="220" y="86.5">BBR aims here</text>
  <circle class="f2" cx="510" cy="62.5" r="6"/>
  <text class="th" x="500" y="86.5" text-anchor="end">loss-based: here</text>
  <text class="t2" x="60" y="316" text-anchor="middle">0</text>
  <text class="th" x="210" y="326" text-anchor="middle">1 BDP</text>
  <text class="th" x="510" y="326" text-anchor="middle">BDP + buffer</text>
  <text class="t2" x="370" y="346" text-anchor="middle">data in flight</text>
</svg>
<figcaption>Why loss is a late signal. Beyond one bandwidth-delay product, extra packets only stand in the queue. A loss-based sender learns nothing until the buffer overflows, at the far right.</figcaption>
</figure>

**BBR** (Bottleneck Bandwidth and Round-trip propagation time), developed at Google, instead builds an explicit model of the path. It estimates the bottleneck bandwidth (the windowed maximum delivery rate) and the propagation delay (the windowed minimum RTT), then **paces** packets at the estimated bandwidth while capping data in flight near one BDP. It cycles through phases: *Startup* (double the rate every round trip, with a pacing gain of $4\ln 2 \approx 2.77$, or $2/\ln 2 \approx 2.89$ in version 1), *Drain* (empty the queue Startup built), *ProbeBW* (periodically send slightly faster, then slower, to detect added capacity), and *ProbeRTT* (briefly shrink in flight to re-measure minimum RTT).

The first version (2016) was criticised for unfairness to CUBIC flows and for ignoring loss. **BBRv3** bounds the data in flight when a round's loss rate exceeds 2%, responds to ECN, and leaves headroom for other flows. It is specified in the IETF draft `draft-ietf-ccwg-bbr` (version 07, November 2026, intended status Experimental). As of December 2026 the `tcp_bbr` module in mainline Linux is still version 1; version 3 lives in Google's kernel branch. Enabling `bbr` on a stock kernel therefore gives you the behaviour in the lab.

```bash
# Which algorithm is in use, and which are available?
sysctl net.ipv4.tcp_congestion_control
sysctl net.ipv4.tcp_available_congestion_control

# Switch to BBR (pair it with the fq qdisc for pacing on older kernels)
sudo sysctl -w net.core.default_qdisc=fq
sudo sysctl -w net.ipv4.tcp_congestion_control=bbr

# Per-connection cwnd, RTT, retransmits and delivery rate
ss -tin
```

| Algorithm | Congestion signal | Strengths | Weaknesses |
|-----------|-------------------|-----------|------------|
| Reno / NewReno | Loss | Simple, well understood | Slow on high-BDP paths |
| CUBIC | Loss | Scales to fast long paths; default nearly everywhere | Fills buffers; mistakes random loss for congestion |
| BBR (v1/v3) | Delivery-rate and RTT model | High throughput, low queueing, tolerant of random loss | Fairness with loss-based flows still debated |
| DCTCP / Prague | ECN marks (proportional) | Very low, stable queues | Needs ECN support end to end |

### ECN and L4S

Dropping a packet is a wasteful way to say "slow down". **Explicit Congestion Notification** (ECN, RFC 3168) lets a router mark the IP header instead; the receiver echoes the mark and the sender reacts as if a packet had been lost, with no retransmission needed. **L4S** (Low Latency, Low Loss, Scalable throughput; RFCs 9330–9332, 2023) builds on this: L4S traffic is identified by the ECT(1) codepoint, gets a separate shallow queue that marks early and often, and uses "scalable" congestion controls (such as TCP Prague) that respond to the *fraction* of marked packets rather than halving. The target is consistently sub-millisecond queueing delay; Apple platforms support it, and Comcast began deploying it on its cable network in 2025.

## UDP: Minimal Datagrams

UDP (RFC 768) adds almost nothing to IP: source and destination ports, a length, and a checksum, in an 8-byte header. There is no connection, no acknowledgement, no ordering, and no congestion control. That minimalism is the point:

- **Latency-critical, loss-tolerant data** such as voice, video conferencing and games, where a late packet is useless and retransmission would only add delay.
- **Tiny request/response exchanges** such as DNS, NTP and DHCP, where a single datagram each way beats a handshake, and the application can simply retry.
- **Multicast and broadcast**, which TCP cannot do.
- **A substrate for new transports.** Middleboxes (firewalls, NATs) block or mangle anything that is not TCP or UDP, and TCP is implemented in OS kernels that change slowly. Building a new protocol on UDP in user space sidesteps both. QUIC took this path.

An application that sends bulk data over UDP is responsible for its own congestion control; otherwise it harms every other flow on the path.

## QUIC

**QUIC** (RFC 9000, 2021) is a general-purpose, encrypted, multiplexed transport running over UDP. Designed at Google and standardised by the IETF, it carries HTTP/3 and increasingly other protocols (DNS over QUIC, SMB over QUIC, MASQUE tunnelling, WebTransport).

What it changes relative to TCP + TLS:

- **Integrated TLS 1.3.** Transport and cryptographic handshakes are combined: a new connection is ready after **1 RTT**, and a resumed connection can send application data in its first flight (**0-RTT**). 0-RTT data can be replayed by an attacker, so it should be used only for idempotent requests.
- **Independent streams.** Many streams share a connection, and loss on one stream does not stall the others. HTTP/2 over TCP suffers **head-of-line blocking**: one lost TCP segment delays every multiplexed response behind it.
- **Connection IDs and migration.** Connections are identified by IDs rather than by the 5-tuple, so a phone moving from Wi-Fi to cellular keeps its connection.
- **Encryption of almost everything**, including most of the transport header and all acknowledgement information, which prevents middleboxes from ossifying the protocol. QUIC version 2 (RFC 9369) exists largely to keep version negotiation exercised.
- **User-space implementation**, allowing congestion control and loss recovery to evolve with application releases.

<figure class="fig fig--wide">
<svg viewBox="0 0 690 310" role="img" aria-label="Message ladders to the same time scale. TCP with TLS 1.3 delivers the first response byte after three round trips, QUIC after two, and QUIC with 0-RTT resumption after one.">
  <defs><marker id="ld-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="100" y="20" text-anchor="middle">TCP + TLS 1.3</text>
  <path class="axis" d="M30 48V280M170 48V280"/>
  <text class="t2" x="30" y="40" text-anchor="middle">client</text>
  <text class="t2" x="170" y="40" text-anchor="middle">server</text>
  <path class="edge" d="M30 55.2L170 91.2" marker-end="url(#ld-a)"/>
  <text class="t2" x="161" y="60.2" text-anchor="end">SYN</text>
  <path class="edge" d="M170 91.19999999999999L30 127.19999999999999" marker-end="url(#ld-a)"/>
  <text class="t2" x="39" y="96.2">SYN-ACK</text>
  <path class="edge" d="M30 127.2L170 163.2" marker-end="url(#ld-a)"/>
  <text class="t2" x="161" y="132.2" text-anchor="end">ClientHello</text>
  <path class="edge" d="M170 163.2L30 199.2" marker-end="url(#ld-a)"/>
  <text class="t2" x="39" y="168.2">ServerHello, Fin</text>
  <path class="sa" d="M30 199.20000000000002L170 235.20000000000002" marker-end="url(#ld-a)"/>
  <text class="t2" x="161" y="204.2" text-anchor="end">GET</text>
  <path class="sa" d="M170 235.20000000000002L30 271.20000000000005" marker-end="url(#ld-a)"/>
  <text class="t2" x="39" y="240.2">first byte</text>
  <text class="th" x="100" y="300" text-anchor="middle">first byte after 3 RTT</text>
  <text class="th" x="285" y="20" text-anchor="middle">QUIC</text>
  <path class="axis" d="M215 48V280M355 48V280"/>
  <text class="t2" x="215" y="40" text-anchor="middle">client</text>
  <text class="t2" x="355" y="40" text-anchor="middle">server</text>
  <path class="edge" d="M215 55.2L355 91.2" marker-end="url(#ld-a)"/>
  <text class="t2" x="346" y="60.2" text-anchor="end">ClientHello</text>
  <path class="edge" d="M355 91.19999999999999L215 127.19999999999999" marker-end="url(#ld-a)"/>
  <text class="t2" x="224" y="96.2">ServerHello, Fin</text>
  <path class="sa" d="M215 127.2L355 163.2" marker-end="url(#ld-a)"/>
  <text class="t2" x="346" y="132.2" text-anchor="end">GET</text>
  <path class="sa" d="M355 163.2L215 199.2" marker-end="url(#ld-a)"/>
  <text class="t2" x="224" y="168.2">first byte</text>
  <text class="th" x="285" y="300" text-anchor="middle">2 RTT</text>
  <text class="th" x="470" y="20" text-anchor="middle">QUIC, 0-RTT resumption</text>
  <path class="axis" d="M400 48V280M540 48V280"/>
  <text class="t2" x="400" y="40" text-anchor="middle">client</text>
  <text class="t2" x="540" y="40" text-anchor="middle">server</text>
  <path class="sa" d="M400 55.2L540 91.2" marker-end="url(#ld-a)"/>
  <text class="t2" x="531" y="60.2" text-anchor="end">ClientHello + GET</text>
  <path class="sa" d="M540 91.19999999999999L400 127.19999999999999" marker-end="url(#ld-a)"/>
  <text class="t2" x="409" y="96.2">first byte</text>
  <text class="th" x="470" y="300" text-anchor="middle">1 RTT</text>
  <path class="grid" d="M0 0"/>
  <path class="edge" d="M590 55.2H600V127.2H590"/>
  <text class="t2" x="608" y="96.2">one RTT</text>
</svg>
<figcaption>Time runs downward at the same scale in all three. The accent lines are the request and its response; everything before them is setup. At 80 ms RTT the difference between the first two is 80 ms on every new connection, whatever the bandwidth.</figcaption>
</figure>

<figure class="fig fig--wide">
<svg viewBox="0 0 740 310" role="img" aria-label="Nine packets of three streams with one lost. Over TCP every later packet waits for the retransmission; over QUIC only the stream that lost a packet waits.">
  <text class="th" x="20" y="20">On the wire: packet A2 is lost</text>
  <rect class="w1" x="150" y="34" width="44" height="30" rx="3"/>
  <text x="172" y="54" text-anchor="middle">A1</text>
  <rect class="w2" x="200" y="34" width="44" height="30" rx="3"/>
  <text x="222" y="54" text-anchor="middle">B1</text>
  <rect class="w3" x="250" y="34" width="44" height="30" rx="3"/>
  <text x="272" y="54" text-anchor="middle">C1</text>
  <rect class="box" x="300" y="34" width="44" height="30" rx="3"/>
  <text class="t2" x="322" y="54" text-anchor="middle">A2</text>
  <path class="s2" d="M306 40L338 58M338 40L306 58"/>
  <rect class="w2" x="350" y="34" width="44" height="30" rx="3"/>
  <text x="372" y="54" text-anchor="middle">B2</text>
  <rect class="w3" x="400" y="34" width="44" height="30" rx="3"/>
  <text x="422" y="54" text-anchor="middle">C2</text>
  <rect class="w1" x="450" y="34" width="44" height="30" rx="3"/>
  <text x="472" y="54" text-anchor="middle">A3</text>
  <rect class="w2" x="500" y="34" width="44" height="30" rx="3"/>
  <text x="522" y="54" text-anchor="middle">B3</text>
  <rect class="w3" x="550" y="34" width="44" height="30" rx="3"/>
  <text x="572" y="54" text-anchor="middle">C3</text>
  <rect class="w1" x="626" y="34" width="44" height="30" rx="3"/>
  <text x="648" y="54" text-anchor="middle">A2</text>
  <text class="t2" x="678" y="54">resent</text>
  <text class="th" x="20" y="98">HTTP/2 over TCP</text>
  <text class="t2" x="20" y="136">delivered at once</text>
  <rect class="w1" x="150" y="116" width="44" height="30" rx="3"/>
  <text x="172" y="136" text-anchor="middle">A1</text>
  <rect class="w2" x="200" y="116" width="44" height="30" rx="3"/>
  <text x="222" y="136" text-anchor="middle">B1</text>
  <rect class="w3" x="250" y="116" width="44" height="30" rx="3"/>
  <text x="272" y="136" text-anchor="middle">C1</text>
  <rect class="hot dash" x="300" y="116" width="320" height="30" rx="3"/>
  <text class="t2" x="460" y="136" text-anchor="middle">B2, C2, A3, B3, C3 have arrived but wait for A2</text>
  <text class="th" x="20" y="180">HTTP/3 over QUIC</text>
  <text class="t2" x="20" y="216">stream A</text>
  <rect class="w1" x="150" y="196" width="44" height="30" rx="3"/>
  <text x="172" y="216" text-anchor="middle">A1</text>
  <rect class="hot dash" x="300" y="196" width="320" height="30" rx="3"/>
  <text class="t2" x="460" y="216" text-anchor="middle">A3 waits for A2</text>
  <text class="t2" x="20" y="252">stream B</text>
  <rect class="w2" x="200" y="232" width="44" height="30" rx="3"/>
  <text x="222" y="252" text-anchor="middle">B1</text>
  <rect class="w2" x="350" y="232" width="44" height="30" rx="3"/>
  <text x="372" y="252" text-anchor="middle">B2</text>
  <rect class="w2" x="500" y="232" width="44" height="30" rx="3"/>
  <text x="522" y="252" text-anchor="middle">B3</text>
  <text class="t2" x="20" y="288">stream C</text>
  <rect class="w3" x="250" y="268" width="44" height="30" rx="3"/>
  <text x="272" y="288" text-anchor="middle">C1</text>
  <rect class="w3" x="400" y="268" width="44" height="30" rx="3"/>
  <text x="422" y="288" text-anchor="middle">C2</text>
  <rect class="w3" x="550" y="268" width="44" height="30" rx="3"/>
  <text x="572" y="288" text-anchor="middle">C3</text>
</svg>
<figcaption>Three responses share one connection and packet A2 is lost. TCP must hand bytes up in order, so finished data for B and C sits in the kernel until A2 is resent. QUIC orders each stream separately, so only A pauses.</figcaption>
</figure>

The costs are real: user-space UDP processing uses more CPU per byte than kernel TCP with hardware offloads (though UDP GSO/GRO narrows the gap), and some enterprise networks block UDP 443, so clients always keep a TCP fallback.

### Transport Comparison

| Property | TCP | UDP | QUIC |
|----------|-----|-----|------|
| Connection setup | 1 RTT (+1 RTT for TLS 1.3) | None | 1 RTT including TLS; 0-RTT on resumption |
| Reliability and ordering | Yes, one ordered stream | No | Yes, per stream |
| Head-of-line blocking across streams | Yes | N/A | No |
| Congestion control | Yes (kernel) | No | Yes (user space, pluggable) |
| Encryption | Optional (TLS on top) | Optional (DTLS) | Mandatory, built in |
| Connection migration | No (5-tuple bound) | N/A | Yes (connection IDs) |
| Header overhead | 20–60 bytes | 8 bytes | ~20+ bytes inside UDP |
| Typical uses | Web (HTTP/1.1, HTTP/2), SSH, databases, email | DNS, VoIP, games, streaming media | HTTP/3, DNS over QUIC, WebTransport |

Other transports exist for specific niches: **SCTP** (message-oriented, multi-streaming, multi-homing; used in telecom signalling and, over DTLS, for WebRTC data channels) and **Multipath TCP** (RFC 8684; one TCP connection spread across several paths, in mainline Linux since 5.6).

## HTTP

HTTP is a stateless request/response protocol between a client and a server. Its **semantics** (methods, status codes, headers) are defined once in RFC 9110 and shared by every version; the versions differ only in how messages are put on the wire.

| Version | Standard | Wire format | Transport | Key change |
|---------|----------|-------------|-----------|------------|
| HTTP/1.1 | RFC 9112 (originally 1997) | Text | TCP | Persistent connections; one outstanding request per connection in practice, so browsers open about six |
| HTTP/2 | RFC 9113 (originally 2015) | Binary frames, HPACK header compression | TCP | Many concurrent streams on one connection |
| HTTP/3 | RFC 9114 (2022) | Binary frames, QPACK header compression | QUIC | No transport head-of-line blocking; faster setup; migration |

Browsers discover HTTP/3 support through an `Alt-Svc` response header or an HTTPS DNS record, and fall back to HTTP/2 if UDP is blocked.

### Methods

| Method | Purpose | Safe | Idempotent |
|--------|---------|------|------------|
| GET | Retrieve a representation | Yes | Yes |
| HEAD | GET without the body | Yes | Yes |
| OPTIONS | Describe communication options (used by CORS preflight) | Yes | Yes |
| POST | Process the enclosed data (create, submit, trigger) | No | No |
| PUT | Create or replace the target resource | No | Yes |
| PATCH | Partially modify a resource | No | No (unless designed to be) |
| DELETE | Remove the resource | No | Yes |

*Safe* means the request does not change server state; *idempotent* means repeating it has the same effect as sending it once, which is what makes automatic retries safe. How to apply these to API design is covered in [REST](../../api-design/rest.html).

### Status Codes

| Class | Meaning | Common codes |
|-------|---------|--------------|
| 1xx | Informational | 101 Switching Protocols, 103 Early Hints |
| 2xx | Success | 200 OK, 201 Created, 204 No Content, 206 Partial Content |
| 3xx | Redirection | 301 Moved Permanently, 302 Found, 304 Not Modified, 307/308 Temporary/Permanent Redirect (method preserved) |
| 4xx | Client error | 400 Bad Request, 401 Unauthorized (not authenticated), 403 Forbidden (not permitted), 404 Not Found, 409 Conflict, 429 Too Many Requests |
| 5xx | Server error | 500 Internal Server Error, 502 Bad Gateway, 503 Service Unavailable, 504 Gateway Timeout |

### HTTPS and TLS

HTTPS is HTTP carried over **TLS**, which authenticates the server with a certificate and encrypts and integrity-protects the traffic. TLS 1.3 is the current version, specified since July 2026 by RFC 9846, a compatible revision that replaces RFC 8446. Its handshake takes one round trip, it removes legacy algorithms, and every key exchange provides forward secrecy. Major browsers and CDNs now negotiate the hybrid post-quantum key exchange **X25519MLKEM768** by default, protecting recorded traffic against future quantum decryption. The handshake, certificates, and the Web PKI are covered in [Cryptography: TLS in Practice](../cybersecurity/cryptography.html#tls-in-practice).

## DNS

The Domain Name System maps names to records, most commonly IP addresses, through a distributed, hierarchical, heavily cached database. The namespace is a tree: the root, top-level domains (`.com`, `.org`, `.uk`), and zones delegated beneath them, each served by **authoritative** name servers.

### Resolution

Applications call a local **stub resolver**, which asks a **recursive resolver** (run by the ISP, the enterprise, or a public service). The recursive resolver walks the tree from the root, following referrals, and caches every answer for its **TTL**:

```mermaid
sequenceDiagram
    participant App as Stub resolver
    participant R as Recursive resolver
    participant Root as Root server
    participant TLD as .com TLD server
    participant Auth as example.com authoritative
    App->>R: A? www.example.com
    Note over R: Cache miss
    R->>Root: A? www.example.com
    Root-->>R: Referral: .com NS records
    R->>TLD: A? www.example.com
    TLD-->>R: Referral: example.com NS records
    R->>Auth: A? www.example.com
    Auth-->>R: A 192.0.2.10 (TTL 300)
    R-->>App: A 192.0.2.10
    Note over R: Cached for 300 s, later queries skip the walk
```

In practice the root and TLD referrals are almost always cached, so most lookups cost one query to an authoritative server or none at all. DNS uses UDP port 53 for most queries and falls back to TCP when a response is too large; EDNS(0) negotiates larger UDP payloads, with 1,232 bytes the widely adopted safe default to avoid IP fragmentation.

### Record Types

| Type | Contents |
|------|----------|
| A / AAAA | IPv4 / IPv6 address |
| CNAME | Alias to another name (cannot coexist with other records at the same name, so not at a zone apex) |
| MX | Mail servers for the domain, with priority |
| NS | Authoritative name servers for a zone |
| SOA | Zone metadata: primary server, serial number, timers |
| TXT | Free text; used for SPF, DKIM, DMARC, and domain-ownership verification |
| PTR | Reverse lookup: address to name |
| SRV | Host and port for a named service |
| CAA | Which certificate authorities may issue for the domain |
| HTTPS / SVCB | Service parameters: supported ALPN protocols (e.g. `h3`), alternative endpoints, ECH keys (RFC 9460) |

```bash
dig www.example.com A +short          # just the answer
dig @1.1.1.1 example.com AAAA         # ask a specific resolver
dig +trace www.example.com            # walk the delegation from the root yourself
dig cloudflare.com HTTPS              # service-binding record
dig -x 8.8.8.8 +short                 # reverse lookup
```

### Security and Privacy

Classic DNS is unauthenticated and unencrypted. Two independent fixes address different problems:

- **DNSSEC** (RFC 4033–4035) adds signatures so a validating resolver can prove an answer is authentic, defeating cache poisoning. It does not hide queries. The root zone's key-signing key was replaced for the second time on 11 October 2026 (KSK-2024, key tag 38696), and the old key is due to be revoked in January 2027. A validating resolver with a hard-coded, outdated trust anchor now fails *every* lookup, so check this first if DNSSEC validation broke that week.
- **Encrypted DNS** hides queries from the network between the stub and the recursive resolver: **DNS over TLS** (DoT, RFC 7858, port 853), **DNS over HTTPS** (DoH, RFC 8484, port 443), and **DNS over QUIC** (DoQ, RFC 9250). It does not authenticate the data itself.

## DHCP

The Dynamic Host Configuration Protocol (RFC 2131) gives a host its IPv4 address, subnet mask, default gateway, DNS servers, and other options when it joins a network. The exchange is known as **DORA**; because the client has no address yet, the first messages are broadcasts from `0.0.0.0` (client port UDP 68, server port 67):

```mermaid
sequenceDiagram
    participant C as Client (no address)
    participant S as DHCP server
    C->>S: DISCOVER (broadcast)
    S->>C: OFFER 192.168.1.150, lease 24 h
    C->>S: REQUEST 192.168.1.150 (broadcast, names the chosen server)
    S->>C: ACK (address, mask, gateway, DNS, lease time)
    Note over C: At 50% of lease (T1): unicast renew to same server
    Note over C: At 87.5% (T2): broadcast rebind to any server
```

The REQUEST is broadcast so that any other servers that made offers learn they were not chosen. Routers forward DHCP broadcasts to a central server with a **relay agent** (Cisco's `ip helper-address`), which records the originating subnet in the `giaddr` field so the server can pick the right address pool. On switches, **DHCP snooping** blocks rogue servers by allowing OFFERs and ACKs only from trusted ports.

IPv6 hosts usually configure themselves with **SLAAC** (stateless address autoconfiguration, RFC 4862), learning the prefix, gateway, and DNS servers (RFC 8106) from router advertisements. **DHCPv6** (RFC 8415) is used where central address assignment is required and for **prefix delegation** to home routers.

## SSH

The Secure Shell protocol provides an encrypted, authenticated channel for remote login, command execution, file transfer (SFTP, `scp`), and tunnelling. It runs over TCP port 22 and has three layers: a transport layer (key exchange, server authentication, encryption), a user-authentication layer (public key, password, or keyboard-interactive), and a connection layer that multiplexes channels (shells, port forwards) over one session.

OpenSSH, the dominant implementation, has modernised its defaults. Since **OpenSSH 10.0** (April 2025) the hybrid post-quantum key exchange **mlkem768x25519-sha256** is used by default, and DSA keys are no longer supported at all. Ed25519 is the recommended key type.

```bash
# Generate an Ed25519 key pair (or ed25519-sk for a FIDO2 hardware key)
ssh-keygen -t ed25519 -C "alice@laptop"

# Install the public key on a server, then log in with it
ssh-copy-id alice@server.example.com
ssh alice@server.example.com

# Local forward: reach the server's private Postgres at localhost:5432
ssh -L 5432:localhost:5432 alice@server.example.com

# Dynamic SOCKS proxy through the server
ssh -D 1080 alice@server.example.com
```

Per-host settings belong in `~/.ssh/config` rather than on the command line. `ProxyJump` connects through a bastion host without copying keys onto it:

```text
Host bastion
    HostName bastion.example.com
    User alice

Host db-*.internal
    User alice
    ProxyJump bastion
    IdentityFile ~/.ssh/id_ed25519
```

On first connection the client records the server's host key in `~/.ssh/known_hosts`; a later mismatch warning means the key changed and should be investigated, not dismissed. At scale, organisations replace per-key trust with **SSH certificates** signed by an internal CA, which expire automatically and avoid distributing `authorized_keys` files.

## See also

- [Performance, QoS & Security](performance-and-security.html): queueing theory, active queue management and troubleshooting.
- [Kernel Networking & eBPF](../../linux/networking-and-ebpf.html): sockets, buffers and offloads inside Linux.
- [Cryptography](../cybersecurity/cryptography.html): the TLS handshake, certificates and post-quantum key exchange.
- [API Design](../../api-design/): REST, GraphQL and gRPC on top of HTTP.
- [Wireless & Mobile](wireless-and-mobile.html): the links that challenge loss-based congestion control.
