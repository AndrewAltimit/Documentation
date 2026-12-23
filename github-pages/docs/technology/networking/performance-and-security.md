---
layout: docs
title: "Networking: Performance, QoS & Security"
description: "Why networks get slow, how queues and priorities are managed, how traffic is filtered, and how to find a fault."
permalink: /docs/technology/networking/performance-and-security.html
---

Whether a network feels fast depends mostly on what happens in the queues at its busiest link. This page explains why delay explodes as a link fills, how buffer management and quality of service keep it in check, and which controls (firewalls, VPNs, segmentation, DDoS mitigation) sit on the same path. It ends with a method for diagnosing a slow or broken connection and the telemetry that makes diagnosis possible.

## Where Latency Comes From

The one-way delay a packet experiences at each hop is the sum of four components:

$$
d_{\text{hop}} = d_{\text{proc}} + d_{\text{queue}} + \frac{L}{R} + \frac{D}{s}
$$

| Component | Cause | Typical magnitude | What changes it |
|---|---|---|---|
| Processing $d_{\text{proc}}$ | Header parsing, lookup, checksum | Nanoseconds to microseconds in hardware | Faster silicon; software forwarding is slower |
| Queueing $d_{\text{queue}}$ | Waiting behind other packets | Zero to hundreds of milliseconds | Load, burstiness, buffer size, queue management |
| Transmission $L/R$ | Serializing $L$ bits onto a link of rate $R$ | 1500 B at 1 Gb/s = 12 &mu;s; at 10 Mb/s = 1.2 ms | Link speed |
| Propagation $D/s$ | Signal travelling distance $D$ at speed $s$ | About 5 &mu;s per km in fibre (light travels at roughly $2c/3$) | Physics; only a shorter path helps |

A related quantity is the **bandwidth-delay product** (BDP), $R \times \text{RTT}$: the amount of data that must be in flight to keep a path full. A 1 Gb/s path with a 40 ms RTT has a BDP of 5 MB, which is the minimum window a TCP sender needs to fill it and the classic reference point for sizing buffers.

### Worked example: New York to London

The great-circle distance is about 5,570 km. At 5 &mu;s per km in fibre, light needs 28 ms one way, so no protocol or purchase can bring the round trip below 56 ms; real cables are longer than the great circle. Now send a 1500-byte packet over it:

- Transmission onto a 1 Gbit/s link takes 12 &mu;s, or 0.04% of the propagation delay. Upgrading to 10 Gbit/s saves 11 &mu;s.
- A single congested port on the way with 10 MB queued ahead of the packet at 1 Gbit/s adds 80 ms, more than the ocean.

Propagation sets the floor. **Queueing is the only component that varies from packet to packet**, so it dominates jitter, and most performance engineering is really queue engineering.

## Queueing Models

Queueing theory treats a router output port as a server that transmits packets at rate $\mu$ while packets arrive at rate $\lambda$. The ratio $\rho = \lambda / \mu$ is the **utilization**; a queue is stable only when $\rho < 1$.

### Little's Law

For any stable system, the mean number of items in the system equals the arrival rate times the mean time each spends there:

$$
L = \lambda W
$$

Little's law makes no assumptions about arrival or service distributions, which makes it the most widely used result in performance analysis. A switch port holding an average of 200 packets while forwarding 100,000 packets/s adds an average of 2 ms of delay; a service handling 500 requests/s with a mean latency of 40 ms has about 20 requests in flight.

### The M/M/1 Queue

The simplest analytic model assumes Poisson arrivals, exponentially distributed service times, one server, and an unbounded FIFO buffer (M/M/1 in Kendall notation). Its steady-state results are:

$$
L = \frac{\rho}{1-\rho}, \qquad
L_q = \frac{\rho^2}{1-\rho}, \qquad
W = \frac{1}{\mu - \lambda}, \qquad
W_q = \frac{\rho}{\mu - \lambda}
$$

where $L$ and $W$ count the packet in service and $L_q$ and $W_q$ count only waiting packets. The response time is itself exponentially distributed, $P(T > t) = e^{-(\mu - \lambda)t}$, so tail latency grows at the same rate as the mean.

The critical feature is the $1/(1-\rho)$ factor: delay is modest at moderate load and grows without bound as utilization approaches 1.

At 50% load the mean time in system is 2 service times, at 80% it is 5, at 90% it is 10 and at 99% it is 100.

{% include lab.html id="queue-delay" title="Waiting time at one output port" caption="Left: what each packet waits, from a simulation of 200,000. Right: the mean for three arrival patterns. Raise the utilization from 80% to 90% and the mean more than doubles, although a tenth of the capacity is still idle. Then keep utilization fixed and switch from paced to bursty arrivals: the same load waits over four times as long." %}

This is why operators keep links well below 100% average utilization. The port in the lab is idle a fifth of the time at 80%; the mean is made by occasional long build-ups, so a dashboard showing five-minute averages will report a healthy link while users see spikes.

The closed forms are easy to check against a direct simulation. The listing below computes M/M/1 metrics and simulates the same queue with **Lindley's recursion**, $W_k = \max(0,\, W_{k-1} + S_{k-1} - A_k)$, which gives each packet's waiting time from its predecessor's:

```python
import numpy as np

def mm1(lam, mu):
    """Closed-form M/M/1 metrics (times in the units of 1/mu)."""
    rho = lam / mu
    if rho >= 1:
        raise ValueError(f"unstable: rho = {rho:.2f} >= 1")
    return {"rho": rho,
            "L": rho / (1 - rho),          # mean packets in system
            "Lq": rho**2 / (1 - rho),      # mean packets waiting
            "W": 1 / (mu - lam),           # mean time in system
            "Wq": rho / (mu - lam)}        # mean time waiting

def simulate_wq(lam, mu, n=200_000, seed=1):
    """Mean waiting time of a FIFO single-server queue via Lindley's recursion."""
    rng = np.random.default_rng(seed)
    a = rng.exponential(1 / lam, n)        # inter-arrival times
    s = rng.exponential(1 / mu, n)         # service times
    w, total = 0.0, 0.0
    for k in range(1, n):
        w = max(0.0, w + s[k - 1] - a[k])
        total += w
    return total / (n - 1)

# A link that forwards 1,000 packets/s, offered 800 packets/s
m = mm1(800, 1000)
print(f"utilization {m['rho']:.0%}, mean queueing delay {m['Wq']*1e3:.2f} ms")
print(f"simulated queueing delay       {simulate_wq(800, 1000)*1e3:.2f} ms")
# utilization 80%, mean queueing delay 4.00 ms
# simulated queueing delay       4.08 ms
```

### Beyond Poisson: Kingman's Formula

Real packet sizes are not exponential and real arrivals are burstier than Poisson (see [traffic models](modern-architecture.html#traffic-models)). For a general single-server queue (G/G/1), **Kingman's approximation** captures how variability inflates waiting time:

$$
W_q \approx \left( \frac{\rho}{1-\rho} \right) \left( \frac{c_a^2 + c_s^2}{2} \right) \tau
$$

Here $\tau = 1/\mu$ is the mean service time and $c_a$, $c_s$ are the coefficients of variation (standard deviation over mean) of inter-arrival and service times. For M/M/1 both equal 1 and the formula is exact; elsewhere it is an approximation that is best at high load. The formula separates the three levers available: reduce utilization, reduce **arrival variability** (pacing, shaping, smoothing bursts), or reduce **service variability** (more uniform packet or request sizes). Doubling $c_a$ from 1 to 2 at 80% load multiplies the wait by 2.5, the same damage as raising the load to 91%.

### Networks of Queues

A path through a network, or a request through a multi-tier service, visits several queues. In a **Jackson network** (Poisson external arrivals, exponential service, probabilistic routing), each node behaves like an independent M/M/1 queue once its total arrival rate is known. Those rates come from the **traffic equations**:

$$
\lambda_i = \gamma_i + \sum_j \lambda_j P_{ji}
\quad\Longleftrightarrow\quad
\boldsymbol{\lambda} = (I - P^{\mathsf{T}})^{-1} \boldsymbol{\gamma}
$$

where $\gamma_i$ is the external arrival rate at node $i$ and $P_{ji}$ the probability that a job leaving node $j$ goes next to node $i$. The example models a load balancer, an application tier, and a database that the application calls back into:

```python
import numpy as np

# Nodes: 0 = load balancer, 1 = app server, 2 = database
gamma = np.array([500.0, 0.0, 0.0])      # external arrivals (req/s)
P = np.array([[0.0, 1.0, 0.0],            # LB -> app always
              [0.0, 0.0, 0.6],            # app -> DB 60% of the time, else leaves
              [0.0, 1.0, 0.0]])           # DB -> back to app
mu = np.array([5000.0, 1500.0, 900.0])    # service rates (req/s)

lam = np.linalg.solve(np.eye(3) - P.T, gamma)   # traffic equations
rho = lam / mu
W = 1 / (mu - lam)                              # per-visit time at each node
visits = lam / gamma.sum()                      # mean visits per request
for name, l, r, v, w in zip(["LB", "app", "DB"], lam, rho, visits, W):
    print(f"{name:>3}: lambda={l:7.1f}/s  rho={r:.2f}  visits={v:.2f}  W={w*1e3:.2f} ms")
print(f"end-to-end mean latency: {(visits * W).sum()*1e3:.2f} ms")
#  LB: lambda=  500.0/s  rho=0.10  visits=1.00  W=0.22 ms
# app: lambda= 1250.0/s  rho=0.83  visits=2.50  W=4.00 ms
#  DB: lambda=  750.0/s  rho=0.83  visits=1.50  W=6.67 ms
# end-to-end mean latency: 20.22 ms
```

The feedback loop is the instructive part: although only 500 requests/s enter, the application tier sees 1,250/s because each request visits it 2.5 times on average, so it runs at 83% utilization. The database is equally loaded, and the two contribute 10 ms each. Caching half of the database calls ($P_{12} = 0.3$) cuts the total from 20.2 ms to 2.7 ms, because it relieves both nodes at once.

## Buffers, Bufferbloat, and Active Queue Management

A router needs buffers to absorb bursts, but how much buffering is right is a long-running debate.

- **Rule of thumb (BDP).** A single TCP flow needs about one bandwidth-delay product of buffer to keep a bottleneck busy through its sawtooth. This rule, from Villamizar and Song (1994), drove router design for a decade.
- **Many flows.** Appenzeller, Keslassy, and McKeown ("Sizing Router Buffers", 2004) showed that with $N$ desynchronized flows, $\text{BDP}/\sqrt{N}$ suffices, which for backbone links means orders of magnitude less memory.
- **Bufferbloat.** Cheap memory led to the opposite problem at the edge: home routers, cable modems, and cellular base stations with seconds of buffering. Loss-based congestion control (Reno, CUBIC) keeps increasing its window until the buffer overflows, so an oversized, always-full buffer adds its entire depth to every packet's latency. A video call sharing a link with an upload can see hundreds of milliseconds of added delay even though no packets are lost.

The remedy is **active queue management** (AQM): let the queue absorb short bursts, but signal congestion early (by dropping or ECN-marking packets) when a standing queue forms.

<figure class="fig fig--wide">
<svg viewBox="0 0 730 274" role="img" aria-label="Queueing delay over 40 seconds for one CUBIC download on a 20 megabit link. With an oversized tail-drop buffer the delay stays near 300 milliseconds; with CoDel it stays near a few milliseconds.">
  <path class="grid" d="M54 230H710"/>
  <text class="t2" x="48" y="234" text-anchor="end">0</text>
  <path class="grid" d="M54 170H710"/>
  <text class="t2" x="48" y="174" text-anchor="end">100</text>
  <path class="grid" d="M54 110H710"/>
  <text class="t2" x="48" y="114" text-anchor="end">200</text>
  <path class="grid" d="M54 50H710"/>
  <text class="t2" x="48" y="54" text-anchor="end">300</text>
  <text class="t2" x="54" y="248" text-anchor="middle">0</text>
  <text class="t2" x="218" y="248" text-anchor="middle">10</text>
  <text class="t2" x="382" y="248" text-anchor="middle">20</text>
  <text class="t2" x="546" y="248" text-anchor="middle">30</text>
  <text class="t2" x="710" y="248" text-anchor="middle">40</text>
  <path class="axis" d="M54 20V230H710"/>
  <text class="t2" x="8" y="14">queueing delay (ms)</text>
  <text class="t2" x="382" y="268" text-anchor="middle">time (s)</text>
  <path class="s2" d="M55.6 228.8L58.9 174.6L62.2 55.9L65.5 38.1L68.8 49.7L72.1 46.9L75.4 38.1L78.6 59.4L81.9 40.7L85.2 38.1L88.5 40.5L91.8 99.9L95.1 94.2L98.4 88.9L101.6 85L104.9 81.9L108.2 79.4L111.5 77.1L114.8 75.1L118.1 73.3L121.4 71.6L124.7 70.2L127.9 68.8L131.2 67.6L134.5 66.5L137.8 65.6L141.1 64.7L144.4 64L147.7 63.3L150.9 62.8L154.2 62.2L157.5 61.9L160.8 61.5L164.1 61.3L167.4 61.2L170.7 60.9L173.9 60.8L177.2 60.8L180.5 60.8L183.8 60.8L187.1 60.8L190.4 60.8L193.7 60.8L197 60.8L200.2 60.4L203.5 60.4L206.8 60.4L210.1 60.4L213.4 60.1L216.7 60.1L220 59.7L223.2 59.4L226.5 59L229.8 58.6L233.1 58L236.4 57.4L239.7 56.6L243 55.8L246.3 54.8L249.5 53.8L252.8 52.6L256.1 51.3L259.4 49.8L262.7 48.2L266 46.4L269.3 44.5L272.5 42.4L275.8 40.1L279.1 38.1L282.4 38.1L285.7 72.7L289 101.1L292.3 94.7L295.6 87.3L298.8 81.6L302.1 77L305.4 72.9L308.7 69.2L312 65.8L315.3 62.6L318.6 59.7L321.8 57L325.1 54.5L328.4 52.1L331.7 50L335 48L338.3 46.2L341.6 44.5L344.9 43L348.1 41.6L351.4 40.4L354.7 39.3L358 38.3L361.3 38.1L364.6 38.7L367.9 102.4L371.1 101.4L374.4 96.3L377.7 92.5L381 89.5L384.3 87L387.6 84.9L390.9 82.9L394.1 81.2L397.4 79.6L400.7 78.2L404 76.9L407.3 75.7L410.6 74.7L413.9 73.8L417.2 73L420.4 72.3L423.7 71.6L427 71.2L430.3 70.7L433.6 70.4L436.9 70.2L440.2 69.8L443.4 69.6L446.7 69.4L450 69.4L453.3 69.4L456.6 69.4L459.9 69.1L463.2 69.1L466.5 69.1L469.7 69.1L473 69.1L476.3 69.1L479.6 69.1L482.9 69.1L486.2 68.8L489.5 68.7L492.7 68.4L496 68.2L499.3 67.9L502.6 67.4L505.9 66.9L509.2 66.4L512.5 65.7L515.8 64.9L519 64L522.3 63L525.6 61.9L528.9 60.6L532.2 59.3L535.5 57.8L538.8 56.1L542 54.3L545.3 52.3L548.6 50.1L551.9 47.8L555.2 45.3L558.5 42.6L561.8 39.7L565.1 38.1L568.3 38.1L571.6 99.2L574.9 99.2L578.2 91.1L581.5 84.4L584.8 79.2L588.1 74.7L591.3 70.7L594.6 67.1L597.9 63.8L601.2 60.7L604.5 57.8L607.8 55.2L611.1 52.7L614.3 50.4L617.6 48.3L620.9 46.4L624.2 44.6L627.5 43L630.8 41.5L634.1 40.2L637.4 39L640.6 38.1L643.9 38.1L647.2 68L650.5 102.3L653.8 99L657.1 94.4L660.4 91L663.6 88.3L666.9 85.9L670.2 83.8L673.5 82L676.8 80.3L680.1 78.8L683.4 77.4L686.7 76.2L689.9 75.1L693.2 74.1L696.5 73.2L699.8 72.5L703.1 71.8L706.4 71.2L709.7 70.8"/>
  <path class="s1" d="M55.6 228.8L58.9 178.5L62.2 195.6L65.5 220.3L68.8 229.5L72.1 229.5L75.4 228.8L78.6 227.9L81.9 227.1L85.2 228.7L88.5 229.6L91.8 229.6L95.1 229.6L98.4 229.5L101.6 229.6L104.9 228.6L108.2 227L111.5 229.3L114.8 229.6L118.1 229.6L121.4 229.5L124.7 229.6L127.9 229.2L131.2 228.6L134.5 228L137.8 227.4L141.1 226.7L144.4 229.5L147.7 229.6L150.9 229.6L154.2 229.5L157.5 229.6L160.8 229.2L164.1 227.5L167.4 227.2L170.7 229.7L173.9 229.6L177.2 229.6L180.5 229.6L183.8 229.5L187.1 228.8L190.4 228.2L193.7 227.6L197 226.8L200.2 229.6L203.5 229.6L206.8 229.5L210.1 229.6L213.4 229.5L216.7 229.5L220 228.1L223.2 226.5L226.5 229.6L229.8 229.6L233.1 229.6L236.4 229.6L239.7 229.5L243 229L246.3 228.3L249.5 227.8L252.8 227L256.1 228.9L259.4 229.6L262.7 229.6L266 229.6L269.3 229.5L272.5 229.6L275.8 228.6L279.1 227L282.4 229.6L285.7 229.5L289 229.6L292.3 229.5L295.6 229.6L298.8 229.2L302.1 228.6L305.4 227.9L308.7 227.3L312 226.9L315.3 229.5L318.6 229.6L321.8 229.6L325.1 229.5L328.4 229.6L331.7 229.1L335 227.5L338.3 227.4L341.6 229.6L344.9 229.6L348.1 229.6L351.4 229.6L354.7 229.4L358 228.7L361.3 228.2L364.6 227.6L367.9 226.8L371.1 229.6L374.4 229.7L377.7 229.5L381 229.6L384.3 229.5L387.6 229.5L390.9 228L394.1 226.5L397.4 229.6L400.7 229.6L404 229.6L407.3 229.6L410.6 229.5L413.9 228.9L417.2 228.3L420.4 227.8L423.7 227L427 229.1L430.3 229.6L433.6 229.6L436.9 229.6L440.2 229.5L443.4 229.6L446.7 228.5L450 226.9L453.3 229.7L456.6 229.6L459.9 229.6L463.2 229.5L466.5 229.6L469.7 229.2L473 228.5L476.3 227.9L479.6 227.3L482.9 227.2L486.2 229.6L489.5 229.6L492.7 229.5L496 229.5L499.3 229.6L502.6 229L505.9 227.4L509.2 227.6L512.5 229.6L515.8 229.5L519 229.5L522.3 229.6L525.6 229.4L528.9 228.7L532.2 228.2L535.5 227.6L538.8 226.7L542 229.6L545.3 229.7L548.6 229.6L551.9 229.6L555.2 229.6L558.5 229.5L561.8 227.9L565.1 226.4L568.3 229.6L571.6 229.5L574.9 229.5L578.2 229.6L581.5 229.5L584.8 228.9L588.1 228.3L591.3 227.8L594.6 227L597.9 229.3L601.2 229.6L604.5 229.6L607.8 229.6L611.1 229.5L614.3 229.5L617.6 228.5L620.9 226.8L624.2 229.6L627.5 229.6L630.8 229.6L634.1 229.5L637.4 229.5L640.6 229.2L643.9 228.5L647.2 227.9L650.5 227.3L653.8 227.4L657.1 229.6L660.4 229.6L663.6 229.5L666.9 229.5L670.2 229.6L673.5 229L676.8 227.4L680.1 227.9L683.4 229.6L686.7 229.5L689.9 229.5L693.2 229.6L696.5 229.4L699.8 228.7L703.1 228.1L706.4 227.6L709.7 226.7"/>
  <text x="706.7" y="140" text-anchor="end">tail drop: mean 273 ms, 20.0 Mbit/s</text>
  <text x="706.7" y="207.2" text-anchor="end">CoDel: mean 2 ms, 18.8 Mbit/s</text>
</svg>
<figcaption>One CUBIC download through a 20 Mbit/s link with 40 ms base RTT and a buffer of 8 BDP, simulated packet by packet. CoDel gives up 6% of the throughput and removes nearly all of the delay that every other flow on the link would have suffered.</figcaption>
</figure>

To see how buffer size shapes the competition between senders, use the [congestion control lab](transport-and-protocols.html#congestion-control).

| Mechanism | Idea | Status |
|---|---|---|
| Tail drop | Drop arrivals only when the buffer is full | Default on much hardware; causes bufferbloat and global synchronization |
| RED | Drop with probability rising with average queue length | 1990s design; hard to tune, rarely enabled |
| CoDel (RFC 8289) | Drop when packets' **sojourn time** stays above a 5 ms target for a 100 ms interval | Parameterless in practice; standard in Linux |
| FQ-CoDel (RFC 8290) | Hash flows into separate queues, round-robin between them, CoDel on each | Linux default qdisc on most distributions; isolates sparse flows (DNS, games, VoIP) from bulk transfers |
| PIE (RFC 8033) | Control-theoretic drop probability targeting a queueing delay | Mandated in DOCSIS 3.1 cable modems |
| CAKE | FQ-CoDel plus built-in shaper, per-host fairness, and DiffServ tins | Linux `sch_cake` since 4.19; common in OpenWrt home routers |
| L4S (RFC 9330-9332) | Separate low-latency queue for scalable congestion controls that respond to fine-grained ECN marking | Standardized 2023; being deployed by cable operators and supported in Apple platforms |

**L4S** needs cooperation from both ends. Senders using a scalable congestion control such as TCP Prague set the ECT(1) codepoint. A **dual-queue coupled AQM** (RFC 9332) keeps their traffic in a shallow queue that marks at a sub-millisecond threshold, puts classic traffic in a second queue, and couples the marking probabilities so the two share capacity fairly. The goal is about 1 ms of queueing delay at full utilization. The [transport page](transport-and-protocols.html#ecn-and-l4s) covers the sender's side.

On Linux, replacing a bloated queue is a one-line change:

```bash
# Flow-queue CoDel on an interface (already the default qdisc on most distros)
tc qdisc replace dev eth0 root fq_codel

# CAKE with shaping just below the ISP rate, so the queue forms here
# (where it is managed) rather than in the modem
tc qdisc replace dev eth0 root cake bandwidth 90mbit

# Inspect drops, ECN marks, and backlog
tc -s qdisc show dev eth0
```

## Quality of Service

AQM keeps queues short; **quality of service** (QoS) decides which traffic gets served first when a link is congested. QoS only has an effect at points of contention: on an uncongested link every packet is transmitted immediately regardless of its marking.

### QoS Models

| Model | How it works | Where it is used |
|---|---|---|
| Best effort | All packets treated equally | The public internet between providers |
| IntServ | Per-flow reservations signalled with RSVP along the whole path | Rarely; per-flow state does not scale (RSVP-TE survives in MPLS traffic engineering) |
| DiffServ | Packets marked with a class at the edge; each hop applies a per-class behaviour | Enterprise, campus, carrier, and data-centre networks |

**DiffServ** is the model in practice. The 6-bit **DSCP** field in the IPv4 ToS byte or IPv6 Traffic Class selects a **per-hop behaviour** (PHB). Markings are honoured only inside a domain that agrees on them; most providers reset or ignore customer DSCP at their borders.

| Traffic class (RFC 4594) | PHB | DSCP |
|---|---|---|
| Network control (routing protocols) | CS6 | 48 |
| Telephony (voice media) | EF (Expedited Forwarding) | 46 |
| Signalling | CS5 | 40 |
| Multimedia conferencing | AF41 | 34 |
| Multimedia streaming | AF31 | 26 |
| Low-latency data (interactive, transactional) | AF21 | 18 |
| High-throughput data (bulk) | AF11 | 10 |
| Standard | DF (default) | 0 |
| Lower-effort (scavenger, backups) | LE (RFC 8622) | 1 |

Each Assured Forwarding class AF*xy* has a drop precedence *y* (1 = low, 3 = high), so a policer can re-mark out-of-contract traffic from AF41 to AF43 rather than dropping it.

### The QoS Pipeline

<figure class="fig fig--wide">
<svg viewBox="0 0 742 226" role="img" aria-label="Packets are classified, marked and policed, placed in one of several per-class queues, then scheduled and shaped onto the link.">
  <defs><marker id="qp-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="box" x="10" y="94" width="104" height="48" rx="5"/>
  <text class="th" x="62" y="115" text-anchor="middle">Classify</text>
  <text class="t2" x="62" y="132" text-anchor="middle">ports, addresses</text>
  <rect class="box" x="136" y="94" width="92" height="48" rx="5"/>
  <text class="th" x="182" y="115" text-anchor="middle">Mark</text>
  <text class="t2" x="182" y="132" text-anchor="middle">set DSCP</text>
  <rect class="box" x="250" y="94" width="104" height="48" rx="5"/>
  <text class="th" x="302" y="115" text-anchor="middle">Police</text>
  <text class="t2" x="302" y="132" text-anchor="middle">token bucket</text>
  <rect class="w1" x="400" y="24" width="104" height="48" rx="5"/>
  <text class="th" x="452" y="45" text-anchor="middle">voice</text>
  <text class="t2" x="452" y="62" text-anchor="middle">priority</text>
  <path class="edge" d="M356 118L397 48" marker-end="url(#qp-a)"/>
  <path class="edge" d="M506 48L544 118" marker-end="url(#qp-a)"/>
  <rect class="w2" x="400" y="94" width="104" height="48" rx="5"/>
  <text class="th" x="452" y="115" text-anchor="middle">interactive</text>
  <text class="t2" x="452" y="132" text-anchor="middle">weight 3</text>
  <path class="edge" d="M356 118L397 118" marker-end="url(#qp-a)"/>
  <path class="edge" d="M506 118L544 118" marker-end="url(#qp-a)"/>
  <rect class="w3" x="400" y="164" width="104" height="48" rx="5"/>
  <text class="th" x="452" y="185" text-anchor="middle">bulk</text>
  <text class="t2" x="452" y="202" text-anchor="middle">weight 1</text>
  <path class="edge" d="M356 118L397 188" marker-end="url(#qp-a)"/>
  <path class="edge" d="M506 188L544 118" marker-end="url(#qp-a)"/>
  <rect class="box" x="548" y="94" width="92" height="48" rx="5"/>
  <text class="th" x="594" y="115" text-anchor="middle">Schedule</text>
  <text class="t2" x="594" y="132" text-anchor="middle">pick a queue</text>
  <rect class="box" x="662" y="94" width="70" height="48" rx="5"/>
  <text class="th" x="697" y="115" text-anchor="middle">Shape</text>
  <text class="t2" x="697" y="132" text-anchor="middle">to rate</text>
  <path class="edge" d="M116 118H133" marker-end="url(#qp-a)"/>
  <path class="edge" d="M230 118H247" marker-end="url(#qp-a)"/>
  <path class="edge" d="M642 118H659" marker-end="url(#qp-a)"/>
  <path class="edge dash" d="M302 144V196" marker-end="url(#qp-a)"/>
  <text class="t2" x="302" y="214" text-anchor="middle">excess: drop or re-mark</text>
</svg>
<figcaption>The stages a packet passes at a QoS-enabled port. Only the middle one, the choice of queue, differs between classes; everything else decides which queue that is or how fast it drains.</figcaption>
</figure>

- **Classification and marking** happen once, as close to the source as possible (the access switch or the host itself), based on ports, addresses, or application identity.
- **Policing and shaping** both use a **token bucket** with rate $r$ and depth $b$: over any interval of length $t$, conforming traffic satisfies $A(t) \le r t + b$. A **policer** drops or re-marks excess packets immediately; a **shaper** delays them in a queue until tokens are available, trading latency for smoothness. The figure below shows both.
- **Scheduling** decides which queue transmits next. A **strict-priority** (low-latency) queue serves voice first, but must be policed or it can starve everything else. The remaining classes share bandwidth by weight, using **weighted fair queueing** or its cheaper approximation **deficit round robin**.
- **Congestion avoidance** within each class uses AQM (WRED on traditional hardware, CoDel-family algorithms in software).

<figure class="fig fig--wide">
<svg viewBox="0 0 730 368" role="img" aria-label="Offered traffic rate, the output of a policer and the output of a shaper over nine seconds, for a token bucket of 10 megabits per second and 10 megabits of depth.">
  <path class="grid" d="M54 106H710"/>
  <text class="t2" x="48" y="110" text-anchor="end">0</text>
  <path class="grid" d="M54 80H710"/>
  <text class="t2" x="48" y="84" text-anchor="end">10</text>
  <path class="grid" d="M54 54H710"/>
  <text class="t2" x="48" y="58" text-anchor="end">20</text>
  <path class="axis" d="M54 26V106H710"/>
  <path class="w3" stroke="none" d="M54 106L54 106L125.3 106L126 41L270 41L270.7 93L414 93L414.7 54L522 54L522.7 106L702 106L702 106"/>
  <text class="th" x="700" y="34" text-anchor="end">offered traffic</text>
  <text class="t2" x="700" y="52" text-anchor="end">50 + 10 + 30 Mbit</text>
  <path class="grid" d="M54 216H710"/>
  <text class="t2" x="48" y="220" text-anchor="end">0</text>
  <path class="grid" d="M54 190H710"/>
  <text class="t2" x="48" y="194" text-anchor="end">10</text>
  <path class="grid" d="M54 164H710"/>
  <text class="t2" x="48" y="168" text-anchor="end">20</text>
  <path class="axis" d="M54 136V216H710"/>
  <path class="w2" stroke="none" d="M54 216L54 216L125.3 216L126 151L172.8 151L173.5 190L270 190L270.7 203L414 203L414.7 164L485.3 164L486 190L522 190L522.7 216L702 216L702 216"/>
  <text class="th" x="700" y="144" text-anchor="end">policer</text>
  <text class="t2" x="700" y="162" text-anchor="end">25 Mbit dropped</text>
  <path class="grid" d="M54 326H710"/>
  <text class="t2" x="48" y="330" text-anchor="end">0</text>
  <path class="grid" d="M54 300H710"/>
  <text class="t2" x="48" y="304" text-anchor="end">10</text>
  <path class="grid" d="M54 274H710"/>
  <text class="t2" x="48" y="278" text-anchor="end">20</text>
  <path class="axis" d="M54 246V326H710"/>
  <path class="w1" stroke="none" d="M54 326L54 326L125.3 326L126 261L172.8 261L173.5 300L702 300L702 326"/>
  <text class="th" x="700" y="254" text-anchor="end">shaper</text>
  <text class="t2" x="700" y="272" text-anchor="end">nothing dropped, up to 2.5 s of delay</text>
  <text class="t2" x="54" y="344" text-anchor="middle">0</text>
  <text class="t2" x="198" y="344" text-anchor="middle">2</text>
  <text class="t2" x="342" y="344" text-anchor="middle">4</text>
  <text class="t2" x="486" y="344" text-anchor="middle">6</text>
  <text class="t2" x="630" y="344" text-anchor="middle">8</text>
  <text class="t2" x="8" y="14">rate (Mbit/s)</text>
  <text class="t2" x="382" y="362" text-anchor="middle">time (s)</text>
</svg>
<figcaption>The same bucket (10 Mbit/s, depth 10 Mbit) used two ways. A full bucket lets the start of the burst through at full speed. After that the policer cuts the excess off, while the shaper queues it and sends it later.</figcaption>
</figure>

This behaviour explains a common puzzle with cloud instances and rate-limited links: a speed test runs at full rate for a few seconds and then drops to a fraction of it. The bucket was full, and now it is empty.

## Network Security Primitives

Firewalls, VPNs, segmentation, and DDoS defences are the enforcement points on the data path. Higher-level policy (zero trust, identity-aware access) ultimately compiles down to rules in these devices.

### Firewalls

| Type | Inspects | Strengths | Limits |
|---|---|---|---|
| Stateless packet filter (ACL) | Individual packet headers: addresses, ports, protocol | Fast, runs in switch hardware | Must explicitly allow return traffic; no notion of a connection |
| Stateful firewall | Headers plus a connection-tracking table | Allows replies to established connections automatically; blocks unsolicited inbound | State table can be exhausted (SYN floods) |
| Application-layer proxy / WAF | Application protocol content (HTTP requests, DNS queries) | Blocks attacks invisible at L3/L4 (SQL injection, protocol abuse) | Higher latency and cost; must terminate TLS to see content |
| Next-generation firewall (NGFW) | All of the above plus application identification, user identity, IPS signatures, TLS inspection | Policy by application and user rather than port | Complex; TLS interception has privacy and breakage costs |

On Linux, **nftables** has replaced iptables as the standard packet-filtering framework (it is the default backend on current Debian, Ubuntu, and RHEL releases; the `iptables` command is often a compatibility shim over it). A minimal stateful host firewall:

```text
table inet filter {
    chain input {
        type filter hook input priority filter; policy drop;
        ct state established,related accept
        ct state invalid drop
        iif "lo" accept
        meta l4proto { icmp, ipv6-icmp } accept   # IPv6 and PMTU discovery need ICMP
        tcp dport { 22, 443 } accept
    }
}
```

The `inet` family covers IPv4 and IPv6 with one ruleset. Blocking all ICMP is a common mistake: IPv6 neighbour discovery depends on ICMPv6, and dropping "packet too big" messages breaks path-MTU discovery and causes connections that hang after the handshake.

Router ACLs follow the same first-match logic with an implicit deny at the end. A Cisco IOS extended ACL permitting only HTTPS to one server:

```text
ip access-list extended WEB-IN
 permit tcp any host 192.0.2.10 eq 443
 deny   ip any any log
!
interface GigabitEthernet0/1
 ip access-group WEB-IN in
```

### VPNs and Remote Access

A VPN carries traffic through an encrypted tunnel across an untrusted network. **Site-to-site** VPNs connect whole networks (branch to headquarters, data centre to cloud VPC); **remote-access** VPNs connect individual devices.

| Technology | Layer | Characteristics |
|---|---|---|
| IPsec (IKEv2, ESP) | Network | Standards-based and universally supported by routers, firewalls, and cloud VPN gateways; the default for site-to-site |
| WireGuard | Network (over UDP) | In the Linux kernel since 5.6 (2020); small codebase, fixed modern cryptography (Curve25519, ChaCha20-Poly1305), fast roaming; basis of many mesh VPNs |
| TLS VPN (OpenVPN, SSL VPN appliances) | Transport | Traverses restrictive firewalls on TCP/443; historically common for remote access |
| ZTNA | Application | Replaces "join the network" with per-application, identity- and device-checked access through a broker; no lateral network reachability |

Remote-access VPN concentrators are exposed to the internet and grant broad access once breached, which makes them frequent targets. That is one driver behind **zero-trust network access** (ZTNA): rather than placing a remote user on the internal network, each connection to each application is authorized separately. See [Cybersecurity](../cybersecurity/) for the zero-trust model.

### Segmentation

Flat networks let an attacker who compromises one host reach every other. **Segmentation** limits that blast radius:

- **VLANs and subnets with inter-zone firewalls** are the traditional approach. They are coarse, and rules are tied to IP addresses.
- **Microsegmentation** enforces policy at every workload (host firewalls, hypervisor distributed firewalls, Kubernetes NetworkPolicy, eBPF-based enforcement such as Cilium), typically expressed in terms of workload identity or labels rather than addresses.
- **Cloud security groups** are stateful, per-instance rules, which is microsegmentation by default; see [Cloud Networking](cloud-networking.html).

### DDoS Mitigation

| Attack class | Example | Mitigation |
|---|---|---|
| Volumetric | UDP reflection/amplification (DNS, NTP, memcached), botnet floods measured in Tb/s | Absorb with anycast scrubbing capacity (CDN or scrubbing service); upstream filtering; remotely-triggered black hole (RTBH) as a last resort |
| Protocol / state exhaustion | SYN floods, fragment floods | SYN cookies, connection-rate limits, stateless filtering ahead of stateful devices |
| Application layer | HTTP request floods, HTTP/2 Rapid Reset (2023) | Rate limiting, bot detection, WAF rules, server patches |

Scale is the reason volumetric attacks cannot be absorbed locally. The largest attack disclosed as of December 2026 peaked at [31.4 Tbit/s](https://blog.cloudflare.com/ddos-threat-report-2025-q4/) in late 2025, about 3,000 times the capacity of a 10 Gbit/s uplink. Once the uplink is full, no device behind it can help.

**BGP Flowspec** (RFC 8955) lets a network distribute fine-grained filter rules to its edge routers through BGP, and **source address validation** (BCP 38 ingress filtering) at provider edges is the systemic defence against the spoofing that reflection attacks rely on.

## Troubleshooting

### Diagnostic Tools

Several classic tools have modern replacements on Linux: `ss` supersedes `netstat`, and the `ip` command supersedes `ifconfig`, `route`, and `arp`.

| Question | Tool | Example |
|---|---|---|
| Is the host reachable, and with what RTT and loss? | `ping` | `ping -c 20 192.0.2.1` |
| Where along the path is delay or loss introduced? | `mtr` (continuous traceroute) | `mtr -rwzc 100 example.com` |
| What is the path and its MTU? | `traceroute`, `tracepath` | `tracepath example.com` |
| What addresses, routes, and neighbours does this host have? | `ip` | `ip -br addr`, `ip route get 192.0.2.1`, `ip neigh` |
| Which sockets are open, and which process owns them? | `ss` | `ss -tulpn` |
| Does the name resolve, and to what? | `dig` | `dig +short AAAA example.com @1.1.1.1` |
| What is actually on the wire? | `tcpdump`, Wireshark/`tshark` | `tcpdump -ni eth0 'tcp port 443'` |
| How much throughput does the path support? | `iperf3` | `iperf3 -c server -R -t 30` |
| Where does a web request spend its time? | `curl` timing | `curl -so /dev/null -w '%{time_connect} %{time_appconnect} %{time_starttransfer}\n' https://example.com` |
| Which hosts and ports are exposed? | `nmap` (authorized targets only) | `nmap -sS -p 1-1000 192.0.2.0/24` |
| Does latency rise under load (bufferbloat)? | `flent`, or `ping` during a large upload | `flent rrul -H server` |

### A Layered Method

Work up the stack, confirming each layer before blaming the next. A shortcut is to start in the middle: if `ping` to a remote IP address works, everything up to the network layer is fine and the fault lies above it (with the exception of MTU problems, which small pings do not reveal).

| Layer | Question | Checks |
|---|---|---|
| Physical | Is there link? | Link lights, `ip link` (state UP), interface error and CRC counters, optics levels |
| Data link | Can the host reach its gateway? | `ip neigh` for the gateway's MAC, VLAN tagging, switch port status, STP state |
| Network | Can it reach remote networks? | `ip route get`, ping a remote IP, `mtr` to see where loss begins |
| Transport | Can it open the connection? | `nc -vz host port`, firewall and security-group rules, `ss` on the server to confirm it is listening |
| Application | Does the service answer correctly? | DNS resolution, TLS certificate and SNI, HTTP status, application logs |

When the complaint is "slow" rather than "broken":

1. **Separate latency from throughput.** High RTT with low loss suggests distance or queueing; low throughput with low RTT suggests loss, a small window, or a rate limit.
2. **Measure latency under load.** If idle ping is 15 ms and it rises to 300 ms during a transfer, the problem is bufferbloat, and the fix is AQM or shaping, not more bandwidth.
3. **Look for loss and retransmissions** with `mtr` and `tshark -Y tcp.analysis.retransmission`. Loss that appears at one hop and persists to the destination is real; loss only at an intermediate hop is usually ICMP rate limiting on that router.
4. **Check the window.** Throughput of one connection cannot exceed window ÷ RTT. With a 256 KB window at 80 ms that is 26 Mbit/s on any link; `ss -tin` shows the values.
5. **Check MTU.** Tunnels (VPN, VXLAN, GRE) reduce the effective MTU; if ICMP "packet too big" is filtered, large transfers hang while small requests succeed.
6. **Check interface counters** for errors, discards, and (on older copper links) duplex mismatch.

## Network Observability

A well-instrumented network produces four complementary data streams, each at a different granularity and cost. The same data serves performance engineering (capacity planning, latency hunting) and security (anomaly detection, forensics).

| Data source | Granularity | Volume | Primary uses |
|---|---|---|---|
| Packet capture (pcap) | Every byte on the wire | Very high | Deep troubleshooting, forensics, intrusion analysis |
| Flow records (NetFlow, IPFIX, sFlow) | Per-conversation summaries | Moderate | Traffic matrices, anomaly detection, capacity planning, billing |
| Metrics and telemetry (SNMP, gNMI) | Per-interface counters and gauges | Low | Dashboards, alerting, trends |
| Logs (syslog, cloud flow logs, audit) | Per-event records | Moderate to high | Change correlation, audit trails, investigation |

### Packet Capture

Packet capture is the ground truth: it answers questions aggregated data cannot, such as which TLS handshake failed or why a retransmission storm began. Because volume is enormous, the practical workflow is to capture narrowly, store briefly, and analyze offline.

```bash
# Capture only HTTP/HTTPS to one host; rotate at 100 MB, keep 10 files
tcpdump -ni eth0 -C 100 -W 10 -w cap.pcap \
  'host 192.0.2.10 and (tcp port 80 or tcp port 443)'

# Headers only (first 128 bytes of each packet): smaller and more privacy-preserving
tcpdump -ni eth0 -s 128 -w headers.pcap

# Offline analysis with tshark
tshark -r cap.pcap -q -z conv,ip                        # top conversations
tshark -r cap.pcap -Y 'tcp.analysis.retransmission' \
  -T fields -e frame.time -e ip.src -e ip.dst           # retransmissions only
tshark -r cap.pcap -q -z follow,tcp,ascii,0             # reconstruct TCP stream 0
```

- **TAP versus SPAN.** A passive network TAP copies every frame without loss; a switch SPAN (mirror) port is cheaper but drops and reorders frames under load. Use a TAP when the capture must be authoritative.
- **Privacy.** Payloads can contain credentials and personal data. Limit snap length, capture headers where possible, and treat pcap files as sensitive; see [Privacy Engineering](../cybersecurity/privacy-engineering.html).
- **Continuous capture.** Ring-buffer recorders keep a rolling window of full packets so analysts can retrieve traffic from just before an alert fired.
- **Encryption limits visibility.** With TLS 1.3 and QUIC, captures show handshake metadata but not content; analysis shifts to flow behaviour, timing, and endpoint telemetry.

### Flow Telemetry: NetFlow, IPFIX, and sFlow

Routers and switches summarize traffic as **flow records**: one row per conversation, keyed by the 5-tuple (source and destination address and port, protocol), with byte and packet counts and timestamps. Flow data is small enough to retain for months and detailed enough to spot a scan, a DDoS ramp, or an unexpected top talker.

- **NetFlow v9 and IPFIX** (RFC 7011, the IETF standard derived from NetFlow v9) aggregate packets in a flow cache on the device and export each record when the flow ends or a timer expires.
- **sFlow** samples 1 in *N* packets and streams interface counters. Sampling keeps the cost constant at line rate, at the price of statistical rather than exact byte counts: adequate for trends and anomaly detection, less so for billing.

```mermaid
flowchart LR
    D["Router / switch<br/>flow cache"] -->|"IPFIX / NetFlow / sFlow over UDP"| C["Flow collector<br/>(nfcapd, pmacct, GoFlow2)"]
    C --> A["Analysis: traffic matrix,<br/>capacity dashboards"]
    C --> S["SIEM / NDR"]
```

```bash
# Collect NetFlow/IPFIX on UDP 2055 with nfdump's collector
nfcapd -D -p 2055 -w /var/flows

# Top 10 source addresses by bytes
nfdump -R /var/flows -s srcip/bytes -n 10

# Flows to ports commonly used by backdoors and old IRC botnets
nfdump -R /var/flows 'dst port 4444 or dst port 6667'
```

The same records serve two audiences. For **performance**, they give traffic matrices for capacity planning, validate QoS classification, and support 95th-percentile transit billing. For **security**, they reveal port scans (many destination ports, few bytes each), beaconing (small, regular flows to one host), DDoS fan-in, and exfiltration (large egress to an unfamiliar destination).

### Metrics and Streaming Telemetry

| | SNMP | Streaming telemetry (gNMI, NETCONF/YANG) |
|---|---|---|
| Model | Pull: a manager polls agents | Push: the device streams updates on subscription |
| Data schema | MIB tree of OIDs | YANG models (often OpenConfig, vendor-neutral) |
| Typical resolution | 60-300 s polling | Sub-second sampling or on-change |
| Microburst visibility | None | Good |
| Security | Use SNMPv3 (authPriv); v1/v2c send community strings in cleartext | TLS-protected gRPC |
| Transport | UDP | gRPC over HTTP/2 |

SNMP remains universal, but its polling interval averages away the microbursts that cause drops in data-centre fabrics. Streaming telemetry pushes high-frequency counters and state changes to collectors such as Telegraf or gnmic, which write to a time-series database (Prometheus, InfluxDB) visualized in Grafana.

```bash
# Poll an interface's 64-bit inbound octet counter over SNMPv3
snmpget -v3 -l authPriv -u monitor -a SHA -A "$AUTHPASS" \
  -x AES -X "$PRIVPASS" 192.0.2.1 IF-MIB::ifHCInOctets.2

# Subscribe to the same counter with gNMI, sampled every 10 s
gnmic -a 192.0.2.1:57400 -u monitor -p "$PASS" --tls-ca ca.pem \
  subscribe --path "/interfaces/interface[name=Ethernet1]/state/counters/in-octets" \
  --stream-mode sample --sample-interval 10s
```

Programmable data planes add finer-grained sources: **In-band Network Telemetry** (INT) records per-hop queue depth and latency inside the packets themselves, and eBPF programs on hosts can export per-socket RTT and retransmission data without packet capture (see [Programmable Networks](programmable-networks.html)).

The headline metrics every dashboard tracks:

| Metric | Definition | Notes |
|---|---|---|
| Bandwidth (capacity) | Maximum rate a link can carry | A property of the link |
| Throughput | Rate actually achieved | Limited by the bottleneck, window size, and loss |
| Utilization | Throughput divided by capacity | The $\rho$ of the queueing models; averages hide bursts |
| Latency | One-way or round-trip delay | Track percentiles (p50, p99), not just the mean |
| Jitter | Variation in latency | Critical for voice and video; absorbed by playout buffers |
| Packet loss | Fraction of packets dropped | Even 1% loss sharply reduces loss-based TCP throughput |
| Errors and discards | CRC errors, buffer drops | Errors point at physical faults; discards point at congestion |

### Retention and Cost

Volume and value diverge with age, so each stream needs its own policy. Full packets are kept for hours to days, flow records for months, metrics at full resolution for days and downsampled for years, and logs for as long as audit rules demand ([Compliance & Governance](../cybersecurity/compliance-and-governance.html)). The arithmetic is persuasive: a 10 Gbit/s link at 30% load produces about 32 TB of packets per day. Sampling or aggregating at the source is the cheapest place to control volume. General patterns are in [Observability](../../observability/).

### Integration with Security Operations

Network telemetry is a primary sensor for the security operations centre (SOC), and each stream plays a different part:

- **Flow records** feed network detection and response (NDR). Correlating a beaconing pattern with a suspicious DNS lookup and a firewall deny yields one high-confidence alert instead of three weak ones.
- **Packet capture** is the forensic backstop for confirming scope and extracting indicators once an alert fires.
- **Metrics and logs** provide the timeline that connects a configuration change, a CPU spike and an unusual egress flow.

For how this telemetry becomes detections and response actions, see [Security Operations](../cybersecurity/security-operations.html), [Operations & Response](../cybersecurity/operations-and-response.html), and [Incident Response](../cybersecurity/incident-response.html); for the threat models that decide what to look for, see [Attacks & Defense](../cybersecurity/attacks-and-defense.html).

## See also

- [Transport & Protocols](transport-and-protocols.html): congestion control, the senders' response to queues.
- [Modern Architecture](modern-architecture.html#traffic-models): why real traffic is burstier than Poisson.
- [Programmable Networks](programmable-networks.html): eBPF, P4 and in-band telemetry.
- [Diagnosing a Live System](../../linux/diagnostics.html): the host side of a slow connection.
- [Attacks & Network Defense](../cybersecurity/attacks-and-defense.html): defences beyond the primitives here.
