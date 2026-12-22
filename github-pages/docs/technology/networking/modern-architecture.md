---
layout: docs
title: "Networking: Modern Architecture & Frontiers"
description: "How real traffic behaves, how AI-cluster fabrics are built, and the research frontier: named data, network coding, quantum key distribution and 6G."
permalink: /docs/technology/networking/modern-architecture.html
---

Three questions sit above the day-to-day mechanics of networking. What does real traffic look like, and why do networks sized for the average drop packets? What happens to a network when thousands of GPUs all transmit at the same instant? And which research ideas might change the foundations: naming data instead of hosts, computing on packets in flight, sending quantum states, or 6G? The Python listings are small runnable models that need only NumPy.

## Traffic Models

Capacity planning, buffer sizing, and latency targets all rest on a model of the offered load. A model that underestimates burstiness produces networks that look adequate on average and drop packets in the bursts that users notice.

The telephone network's **Poisson** model carried over to early data networks until Leland, Taqqu, Willinger, and Wilson ("On the Self-Similar Nature of Ethernet Traffic", 1994) showed that measured LAN traffic is bursty across every timescale from milliseconds to hours. Later work (Paxson and Floyd, 1995) found the same for wide-area traffic and traced it to heavy-tailed file and flow sizes.

### Poisson Arrivals

A Poisson process has independent arrivals at a constant rate $\lambda$. Inter-arrival gaps are exponential, $P(T > t) = e^{-\lambda t}$, with mean $1/\lambda$, and the process is **memoryless**: the time already waited says nothing about the time remaining. Poisson arrivals underlie the Erlang formulas for telephone trunks and the M/M/1 results in [Performance, QoS & Security](performance-and-security.html#queueing-models).

Poisson's defining property for provisioning is **smoothing under aggregation**. The count of arrivals in an interval has variance equal to its mean, so the relative fluctuation shrinks as $1/\sqrt{\lambda}$ and a trunk carrying thousands of independent callers is very predictable. Packet traffic does not behave this way: a large transfer or a video stream produces correlated bursts that do not average out.

### Self-Similarity and Long-Range Dependence

A self-similar traffic trace looks statistically the same whether it is plotted per millisecond, per second, or per minute. Its degree of self-similarity is summarized by the **Hurst parameter** $H$:

- $H = 0.5$: no memory at long range. Aggregating over longer windows smooths the traffic, as with Poisson.
- $0.5 < H < 1$: **long-range dependence** (LRD). Bursts persist at large timescales; measured internet traffic typically shows $H$ between 0.7 and 0.9.

{% include lab.html id="bursty-traffic" title="Same mean, same variance, different network" caption="At 1 ms the two traces look alike, and slot by slot they have the same distribution. Widen the averaging window: independent traffic flattens into a line, long-range dependent traffic keeps its bursts. The lower charts show the consequence. Its variance falls more slowly with averaging, and a queue fed by it at the same load grows far longer. Set H to 0.5 and the two become the same process." %}

The standard model is **fractional Gaussian noise** (FGN), the increment process of fractional Brownian motion, whose autocovariance at lag $k$ is

$$
\gamma(k) = \frac{1}{2}\left( |k+1|^{2H} + |k-1|^{2H} - 2|k|^{2H} \right) \sim H(2H-1)\, k^{2H-2} \quad (k \to \infty).
$$

For $H = 0.5$ this is zero at every nonzero lag (independent increments). For $H > 0.5$ it decays as a power law rather than exponentially, and the sum of the autocorrelations diverges, which is the formal definition of long-range dependence. An equivalent and easily measured signature is the **variance-time** relationship: averaging the series over blocks of size $m$ reduces its variance only as

$$
\operatorname{Var}\left(X^{(m)}\right) \propto m^{2H-2},
$$

instead of the $m^{-1}$ that independent samples would give. The practical consequences are that buffer overflow probabilities decay far more slowly with buffer size than Poisson predicts (adding buffer gives diminishing returns and adds latency) and that measurements over short windows systematically underestimate peak load.

### Heavy Tails: The Source of Self-Similarity

Self-similarity at the aggregate level arises from **heavy-tailed** behaviour at the level of individual sources. The **Pareto** distribution is the canonical model:

$$
P(X > x) = \left( \frac{x_m}{x} \right)^{\alpha}, \qquad x \ge x_m .
$$

For $\alpha \le 2$ the variance is infinite, and for $\alpha \le 1$ the mean is infinite as well. Measured file sizes, web object sizes, and flow durations commonly fit $1 < \alpha < 2$: most flows are small "mice" while a small fraction of "elephants" carries most of the bytes.

Willinger, Taqqu, Sherman, and Wilson (1997) made the link precise. Superposing many independent ON/OFF sources whose ON or OFF periods are heavy-tailed with index $1 < \alpha < 2$ produces aggregate traffic that is asymptotically self-similar with

$$
H = \frac{3 - \alpha}{2} .
$$

So $\alpha = 1.4$ gives $H = 0.8$, matching measured traffic. The same mouse/elephant structure motivates practical designs: flow-aware scheduling that gives short flows priority, and load balancers and ECMP hashing that must cope with a few very large flows.

### Markov-Modulated Poisson Processes

Many sources switch between regimes: a voice call alternates talk-spurts and silence, a sensor toggles between active and idle, a user session alternates bursts of page loads with think time. A **Markov-modulated Poisson process** (MMPP) models this with a hidden continuous-time Markov chain; while the chain is in state $s$, arrivals are Poisson with rate $\lambda_s$. The long-run rate is $\bar{\lambda} = \sum_s \pi_s \lambda_s$, where $\pi$ is the chain's stationary distribution.

MMPP captures short-range burst correlation while remaining analytically tractable: it plugs into matrix-analytic queueing methods (MAP/M/1 and related queues) the way Poisson plugs into M/M/1. It does not reproduce correlation over many decades of timescale, but for voice, video, and IoT workloads that is often an acceptable trade.

### Generating and Measuring Traffic

The listing generates each kind of traffic and estimates $H$ with the variance-time method. Its output shows the two effects side by side: the slope of the variance recovers $H = 0.79$ from noise made with $H = 0.8$, and with $\alpha = 1.2$ the largest 1% of flows carry 41% of the bytes.

<details markdown="1">
<summary>Python: generate each kind of traffic and estimate H</summary>

```python
import numpy as np

rng = np.random.default_rng(42)

def poisson_arrivals(rate, duration):
    """Arrival times of a Poisson process: i.i.d. exponential gaps."""
    gaps = rng.exponential(1 / rate, int(rate * duration * 1.2) + 10)
    t = np.cumsum(gaps)
    return t[t < duration]

def fgn(n, H):
    """Fractional Gaussian noise by exact Cholesky factorization.
    O(n^2) memory: fine for a few thousand samples (use Davies-Harte beyond)."""
    k = np.arange(n)
    gamma = 0.5 * (np.abs(k + 1)**(2*H) + np.abs(k - 1)**(2*H) - 2 * np.abs(k)**(2*H))
    cov = gamma[np.abs(k[:, None] - k[None, :])]      # Toeplitz covariance matrix
    return np.linalg.cholesky(cov) @ rng.standard_normal(n)

def self_similar_counts(n, H, mean=100.0, cv=0.3):
    """Packets per time slot with long-range dependence (clipped at zero)."""
    return np.maximum(0.0, mean * (1 + cv * fgn(n, H)))

def pareto_sizes(n, alpha, x_min=1.0):
    """Heavy-tailed flow sizes by inverse-transform sampling."""
    return x_min / rng.uniform(size=n) ** (1 / alpha)

def mmpp_arrivals(rates, Q, duration):
    """Markov-modulated Poisson process.
    rates[s]: arrival rate in state s; Q: CTMC generator (rows sum to 0)."""
    rates, Q = np.asarray(rates, float), np.asarray(Q, float)
    t, s, out = 0.0, 0, []
    while t < duration:
        end = min(t + rng.exponential(1 / -Q[s, s]), duration)  # sojourn in s
        n = rng.poisson(rates[s] * (end - t))                   # arrivals in [t, end)
        out.extend(np.sort(rng.uniform(t, end, n)))
        jump = np.maximum(Q[s], 0) / -Q[s, s]                   # next-state probabilities
        t, s = end, rng.choice(len(rates), p=jump)
    return np.array(out)

def hurst_aggregated_variance(x, scales=(1, 2, 4, 8, 16, 32, 64)):
    """Estimate H from the slope of log Var(X^(m)) against log m."""
    v = [x[: len(x) // m * m].reshape(-1, m).mean(axis=1).var() for m in scales]
    slope = np.polyfit(np.log(scales), np.log(v), 1)[0]
    return 1 + slope / 2

print(f"H estimate, FGN(H=0.8):    {hurst_aggregated_variance(self_similar_counts(4096, 0.8)):.2f}")
print(f"H estimate, Poisson slots: {hurst_aggregated_variance(rng.poisson(100, 4096).astype(float)):.2f}")
sizes = np.sort(pareto_sizes(100_000, alpha=1.2))[::-1]
print(f"Pareto(1.2): top 1% of flows carry {sizes[:1000].sum() / sizes.sum():.0%} of bytes")
a = mmpp_arrivals([50, 500], [[-1, 1], [4, -4]], 2000)
print(f"MMPP mean rate {len(a) / 2000:.0f}/s (theory {50 * 0.8 + 500 * 0.2:.0f}/s)")
# H estimate, FGN(H=0.8):    0.79
# H estimate, Poisson slots: 0.48
# Pareto(1.2): top 1% of flows carry 41% of bytes
# MMPP mean rate 142/s (theory 140/s)
```

</details>

### Choosing a Model

| Model | Captures | Good for | Misses |
|---|---|---|---|
| Poisson | Independent, memoryless arrivals | Aggregates of many independent sources (call or session arrivals); analytic baselines | Burstiness and correlation; too optimistic for packet traffic |
| MMPP | Correlated bursts driven by hidden states | On/off voice and video, IoT duty cycles, tractable queueing analysis | Correlation spanning many timescales |
| Self-similar (FGN) | Long-range dependence, scale-invariant burstiness | Aggregate LAN/WAN traffic, buffer and tail-latency studies | Closed-form queueing results (mostly simulation) |
| Heavy-tailed (Pareto) | Mouse/elephant structure of sizes and durations | Flow and file sizes; the cause of self-similarity | Temporal correlation on its own (it models sizes, not arrivals) |

> **Provision for the tail.** With self-similar, heavy-tailed load, a network spends a meaningful fraction of time well above its average utilisation. Capacity and buffers sized from a Poisson model overflow, and latency-sensitive traffic suffers unless scheduling or [active queue management](performance-and-security.html#buffers-bufferbloat-and-active-queue-management) isolates it.
{: .key }

## Data-Centre and AI-Cluster Fabrics

The most demanding networks being built in 2026 are not on the public internet but inside data centres, and increasingly inside clusters of tens of thousands of GPUs for model training.

### Leaf-Spine (Clos) Topologies

Modern data centres replaced tree-shaped core/aggregation/access designs with **leaf-spine** fabrics, a folded **Clos** network. Every leaf (top-of-rack) switch connects to every spine switch, so servers on different leaves are always the same number of hops apart, and traffic is spread across all spines by **equal-cost multipath** (ECMP) hashing: a hash of each flow's addresses and ports picks its path.

<figure class="fig">
<svg viewBox="0 0 720 262" role="img" aria-label="Four spine switches each connected to four leaf switches with servers below; the four equal-cost paths from server X to server Y are highlighted">
<path class="edge" opacity="0.35" d="M90 150L150 62"/>
<path class="edge" opacity="0.35" d="M270 150L150 62"/>
<path class="edge" opacity="0.35" d="M450 150L150 62"/>
<path class="edge" opacity="0.35" d="M630 150L150 62"/>
<path class="edge" opacity="0.35" d="M90 150L290 62"/>
<path class="edge" opacity="0.35" d="M270 150L290 62"/>
<path class="edge" opacity="0.35" d="M450 150L290 62"/>
<path class="edge" opacity="0.35" d="M630 150L290 62"/>
<path class="edge" opacity="0.35" d="M90 150L430 62"/>
<path class="edge" opacity="0.35" d="M270 150L430 62"/>
<path class="edge" opacity="0.35" d="M450 150L430 62"/>
<path class="edge" opacity="0.35" d="M630 150L430 62"/>
<path class="edge" opacity="0.35" d="M90 150L570 62"/>
<path class="edge" opacity="0.35" d="M270 150L570 62"/>
<path class="edge" opacity="0.35" d="M450 150L570 62"/>
<path class="edge" opacity="0.35" d="M630 150L570 62"/>
<path class="s1" d="M90 150L150 62L630 150"/>
<path class="s1" d="M90 150L290 62L630 150"/>
<path class="s1" d="M90 150L430 62L630 150"/>
<path class="s1" d="M90 150L570 62L630 150"/>
<rect class="w1" x="100" y="30" width="100" height="34" rx="5"/>
<text class="th" x="150" y="52" text-anchor="middle">Spine 1</text>
<rect class="w1" x="240" y="30" width="100" height="34" rx="5"/>
<text class="th" x="290" y="52" text-anchor="middle">Spine 2</text>
<rect class="w1" x="380" y="30" width="100" height="34" rx="5"/>
<text class="th" x="430" y="52" text-anchor="middle">Spine 3</text>
<rect class="w1" x="520" y="30" width="100" height="34" rx="5"/>
<text class="th" x="570" y="52" text-anchor="middle">Spine 4</text>
<rect class="w3" x="35" y="150" width="110" height="34" rx="5"/>
<text class="th" x="90" y="172" text-anchor="middle">Leaf 1</text>
<path class="edge" d="M51 184V206"/>
<rect class="hot" x="42" y="206" width="18" height="26" rx="2"/>
<path class="edge" d="M77 184V206"/>
<rect class="box" x="68" y="206" width="18" height="26" rx="2"/>
<path class="edge" d="M103 184V206"/>
<rect class="box" x="94" y="206" width="18" height="26" rx="2"/>
<path class="edge" d="M129 184V206"/>
<rect class="box" x="120" y="206" width="18" height="26" rx="2"/>
<rect class="w3" x="215" y="150" width="110" height="34" rx="5"/>
<text class="th" x="270" y="172" text-anchor="middle">Leaf 2</text>
<path class="edge" d="M231 184V206"/>
<rect class="box" x="222" y="206" width="18" height="26" rx="2"/>
<path class="edge" d="M257 184V206"/>
<rect class="box" x="248" y="206" width="18" height="26" rx="2"/>
<path class="edge" d="M283 184V206"/>
<rect class="box" x="274" y="206" width="18" height="26" rx="2"/>
<path class="edge" d="M309 184V206"/>
<rect class="box" x="300" y="206" width="18" height="26" rx="2"/>
<rect class="w3" x="395" y="150" width="110" height="34" rx="5"/>
<text class="th" x="450" y="172" text-anchor="middle">Leaf 3</text>
<path class="edge" d="M411 184V206"/>
<rect class="box" x="402" y="206" width="18" height="26" rx="2"/>
<path class="edge" d="M437 184V206"/>
<rect class="box" x="428" y="206" width="18" height="26" rx="2"/>
<path class="edge" d="M463 184V206"/>
<rect class="box" x="454" y="206" width="18" height="26" rx="2"/>
<path class="edge" d="M489 184V206"/>
<rect class="box" x="480" y="206" width="18" height="26" rx="2"/>
<rect class="w3" x="575" y="150" width="110" height="34" rx="5"/>
<text class="th" x="630" y="172" text-anchor="middle">Leaf 4</text>
<path class="edge" d="M591 184V206"/>
<rect class="box" x="582" y="206" width="18" height="26" rx="2"/>
<path class="edge" d="M617 184V206"/>
<rect class="box" x="608" y="206" width="18" height="26" rx="2"/>
<path class="edge" d="M643 184V206"/>
<rect class="box" x="634" y="206" width="18" height="26" rx="2"/>
<path class="edge" d="M669 184V206"/>
<rect class="hot" x="660" y="206" width="18" height="26" rx="2"/>
<text class="t2" x="51" y="250" text-anchor="middle">server X</text>
<text class="t2" x="669" y="250" text-anchor="middle">server Y</text>
</svg>
<figcaption>A leaf-spine fabric. X reaches Y by four equal-cost paths, one per spine (highlighted), each exactly leaf, spine, leaf. Losing a spine costs a quarter of the capacity and no connectivity.</figcaption>
</figure>

**How big can it get?** Build it from switches with $k$ equal ports and no oversubscription. Each leaf gives half its ports to servers and half to spines, so two tiers serve $k^2/2$ servers. A third tier raises this to $k^3/4$. With 64-port switches that is 2,048 and 65,536 ports, which is why clusters beyond a few thousand accelerators need either three tiers or switches with more, slower ports.

The fabric is typically routed at layer 3 end to end, often with BGP as the only routing protocol (RFC 7938), and tenant networks are carried as VXLAN or Geneve overlays on top (see [Programmable Networks](programmable-networks.html)).

### What AI Training Does to the Network

Distributed training alternates computation with **collective communication**: all-reduce to average gradients in data-parallel training, all-to-all exchanges for mixture-of-experts layers, and point-to-point transfers between pipeline stages. That traffic is unlike the heavy-tailed mix described above:

| Property | Typical cloud traffic | AI training traffic |
|---|---|---|
| Flow count and size | Many flows, mostly small | Few, very large, long-lived flows |
| Timing | Statistically multiplexed | Synchronized: every GPU sends at once, then waits |
| What matters | Median and p99 latency per request | **Job completion time**, set by the slowest flow in each collective |
| ECMP behaviour | Many flows average out across paths | Low entropy; a few hash collisions leave some links idle and others congested |

A training step cannot finish until every participant's data arrives, so one congested link stalls thousands of GPUs. Hashing is well suited to a million small flows and badly suited to thirty-two large ones:

<figure class="fig">
<svg viewBox="0 0 720 204" role="img" aria-label="Bar chart of 32 flows hashed onto 32 links: 12 links carry none, six carry two and three carry three">
<path class="grid" d="M52 170H692"/>
<text class="t2" x="44" y="174" text-anchor="end">0</text>
<path class="grid" d="M52 128H692"/>
<text class="t2" x="44" y="132" text-anchor="end">1</text>
<path class="grid" d="M52 86H692"/>
<text class="t2" x="44" y="90" text-anchor="end">2</text>
<path class="grid" d="M52 44H692"/>
<text class="t2" x="44" y="48" text-anchor="end">3</text>
<rect class="w2" x="54" y="86" width="16" height="84"/>
<rect class="w2" x="74" y="44" width="16" height="126"/>
<path class="edge" d="M97 167h10"/>
<path class="edge" d="M117 167h10"/>
<rect class="w2" x="134" y="86" width="16" height="84"/>
<rect class="w1" x="154" y="128" width="16" height="42"/>
<rect class="w1" x="174" y="128" width="16" height="42"/>
<rect class="w1" x="194" y="128" width="16" height="42"/>
<rect class="w2" x="214" y="86" width="16" height="84"/>
<rect class="w2" x="234" y="86" width="16" height="84"/>
<path class="edge" d="M257 167h10"/>
<path class="edge" d="M277 167h10"/>
<rect class="w1" x="294" y="128" width="16" height="42"/>
<rect class="w2" x="314" y="86" width="16" height="84"/>
<path class="edge" d="M337 167h10"/>
<rect class="w1" x="354" y="128" width="16" height="42"/>
<rect class="w1" x="374" y="128" width="16" height="42"/>
<path class="edge" d="M397 167h10"/>
<rect class="w1" x="414" y="128" width="16" height="42"/>
<path class="edge" d="M437 167h10"/>
<rect class="w2" x="454" y="86" width="16" height="84"/>
<rect class="w1" x="474" y="128" width="16" height="42"/>
<path class="edge" d="M497 167h10"/>
<path class="edge" d="M517 167h10"/>
<rect class="w1" x="534" y="128" width="16" height="42"/>
<rect class="w2" x="554" y="44" width="16" height="126"/>
<path class="edge" d="M577 167h10"/>
<rect class="w1" x="594" y="128" width="16" height="42"/>
<rect class="w1" x="614" y="128" width="16" height="42"/>
<path class="edge" d="M637 167h10"/>
<path class="edge" d="M657 167h10"/>
<rect class="w2" x="674" y="44" width="16" height="126"/>
<path class="axis" d="M52 170H692"/>
<path class="s1 dash" d="M52 128H692"/>
<text class="t2" x="6" y="20">flows on the link</text>
<text class="t2" x="372" y="192" text-anchor="middle">32 uplinks</text>
<text class="t2" x="372" y="20" text-anchor="middle">dashed: every link with packet spraying</text>
</svg>
<figcaption>32 line-rate flows hashed at random onto 32 equal links (one draw). Twelve links sit idle while three must each carry three flows, so those flows run at a third of line rate, and the collective waits for them. On average 36% of links are idle and the worst carries 3.5 flows. Spraying packets puts exactly one flow of load on every link.</figcaption>
</figure>

Clusters are therefore built as a **scale-up** domain (a small group of GPUs joined by a proprietary memory-semantic interconnect such as NVLink, with UALink as an open alternative, first specified in April 2025) plus a **scale-out** network between groups. Scale-out networks are commonly **rail-optimized**: GPU *i* of every server connects to the same "rail" of leaf switches so that most collective traffic crosses a single switch hop.

The scale-out transport has historically been InfiniBand or **RoCEv2** (RDMA over Converged Ethernet). RoCEv2 assumes a lossless fabric, provided by **priority flow control** (PFC), which pauses upstream senders when a buffer fills; at scale PFC causes head-of-line blocking, congestion spreading, and occasional deadlocks, and the transport's go-back-N recovery reacts badly to any loss. The **Ultra Ethernet Consortium** (UEC), an industry group under the Linux Foundation, published its 1.0 specification in June 2025 with the goal of an open Ethernet stack for AI and HPC. Its Ultra Ethernet Transport (UET) sprays packets from one message across many paths, tolerates out-of-order arrival, uses selective retransmission instead of go-back-N, and builds in congestion control designed to work without depending on a lossless fabric. Version 1.1 (12 October 2026) extends it to scale-up links, adds collectives computed inside switches, and lets congestion-control algorithms be loaded onto the endpoint as software.

## Research Frontiers

### Information-Centric Networking

IP names *locations*: a packet is addressed to a host. Users mostly want *content*, regardless of which host serves it. **Information-centric networking** (ICN) makes named data the primitive. Its most developed design is **Named Data Networking** (NDN), which grew out of Jacobson et al.'s Content-Centric Networking ("Networking Named Content", 2009).

NDN has two packet types. A consumer sends an **Interest** carrying a hierarchical name such as `/example/video/lecture3/seg7`; a matching **Data** packet, signed by its producer, returns along the reverse path. Each router keeps three tables:

| Table | Role | IP analogue |
|---|---|---|
| Content Store (CS) | Cache of recently forwarded Data packets | None (a CDN or proxy cache, bolted on) |
| Pending Interest Table (PIT) | Interests forwarded but not yet satisfied, with the faces they arrived on | None: IP routers keep no per-packet state |
| Forwarding Information Base (FIB) | Name-prefix to next-hop mapping | Routing table |

```mermaid
sequenceDiagram
    participant C1 as Consumer 1
    participant C2 as Consumer 2
    participant R as NDN router
    participant P as Producer
    C1->>R: Interest /example/video/seg7
    Note over R: CS miss, new PIT entry, FIB lookup
    R->>P: Interest /example/video/seg7
    C2->>R: Interest /example/video/seg7
    Note over R: PIT hit, add face (not forwarded again)
    P-->>R: Data /example/video/seg7 (signed)
    Note over R: Cache in CS, consume PIT entry
    R-->>C1: Data
    R-->>C2: Data
```

<details markdown="1">
<summary>Python: the router tables</summary>

```python
class NdnRouter:
    def __init__(self, fib):
        self.cs = {}      # name -> data (cache)
        self.pit = {}     # name -> set of faces awaiting the data
        self.fib = fib    # name prefix -> list of upstream faces

    def on_interest(self, name, face):
        if name in self.cs:                       # cache hit: answer locally
            return [(face, self.cs[name])]
        if name in self.pit:                      # already requested upstream:
            self.pit[name].add(face)              # aggregate, do not re-forward
            return []
        self.pit[name] = {face}
        # longest-prefix match on whole name components, e.g. /example matches /example/video
        matches = [p for p in self.fib if name == p or name.startswith(p.rstrip("/") + "/")]
        prefix = max(matches, key=len, default=None)
        return [(up, ("interest", name)) for up in self.fib.get(prefix, []) if up != face]

    def on_data(self, name, data):
        faces = self.pit.pop(name, set())         # unsolicited data is dropped
        if faces:
            self.cs[name] = data
        return [(f, data) for f in faces]
```

</details>

The design yields in-network caching, native multicast (the PIT aggregates identical Interests), and object-level security (a signature travels with the data, so a cached copy is as trustworthy as the original), and it lets a consumer use several interfaces at once. The open problems are routing on an unbounded, application-defined namespace, PIT memory and lookup cost at line rate, cache privacy, and incremental deployment over IP. NDN remains a research architecture with a global testbed; its ideas are visible in production CDNs and in content-addressed storage systems.

### Network Coding

Ordinary routers store and forward packets unchanged. **Network coding** lets intermediate nodes transmit functions of the packets they receive. Ahlswede, Cai, Li, and Yeung ("Network Information Flow", 2000) proved that with coding, a multicast session can achieve the max-flow min-cut capacity to every receiver simultaneously, which routing alone cannot do in general.

The standard example is the **butterfly network**, in which source S multicasts packets $a$ and $b$ to receivers R1 and R2.

<figure class="fig">
<svg viewBox="0 0 720 346" role="img" aria-label="Butterfly network twice. With routing, the middle link carries packet a, so receiver 1 gets only a. With coding, the middle link carries a XOR b and both receivers recover both packets">
<defs><marker id="ma-b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="th" x="6" y="14">Routing</text>
<text class="th" x="396" y="14">Coding</text>
<path class="s1" d="M145 41.7L86.5 87.2" marker-end="url(#ma-b)"/>
<text class="ti" x="105" y="59" text-anchor="end">a</text>
<path class="s2" d="M175 41.7L233.5 87.2" marker-end="url(#ma-b)"/>
<text class="ti" x="215" y="59" text-anchor="start">b</text>
<path class="s1" d="M87.4 107.7L140.9 131.5" marker-end="url(#ma-b)"/>
<text class="ti" x="115" y="114" text-anchor="middle">a</text>
<path class="s2" d="M232.6 107.7L179.1 131.5" marker-end="url(#ma-b)"/>
<text class="ti" x="205" y="114" text-anchor="middle">b</text>
<path class="s1" d="M70 119L70 259.1" marker-end="url(#ma-b)"/>
<text class="ti" x="62" y="190" text-anchor="end">a</text>
<path class="s2" d="M250 119L250 259.1" marker-end="url(#ma-b)"/>
<text class="ti" x="258" y="190" text-anchor="start">b</text>
<path class="s1" d="M160 159L160 199.1" marker-end="url(#ma-b)"/>
<text class="ti" x="168" y="185" text-anchor="start">a</text>
<path class="s1" d="M144.2 230.5L87.4 268.4" marker-end="url(#ma-b)"/>
<text class="ti" x="109" y="242" text-anchor="end">a</text>
<path class="s1" d="M175.8 230.5L232.6 268.4" marker-end="url(#ma-b)"/>
<text class="ti" x="211" y="242" text-anchor="start">a</text>
<circle class="box" cx="160" cy="30" r="18"/>
<text class="th" x="160" y="35" text-anchor="middle">S</text>
<circle class="box" cx="70" cy="100" r="18"/>
<text class="th" x="70" y="105" text-anchor="middle">A</text>
<circle class="box" cx="250" cy="100" r="18"/>
<text class="th" x="250" y="105" text-anchor="middle">B</text>
<circle class="hot" cx="160" cy="140" r="18"/>
<text class="th" x="160" y="145" text-anchor="middle">C</text>
<circle class="box" cx="160" cy="220" r="18"/>
<text class="th" x="160" y="225" text-anchor="middle">D</text>
<circle class="box" cx="70" cy="280" r="18"/>
<text class="th" x="70" y="285" text-anchor="middle">R1</text>
<circle class="box" cx="250" cy="280" r="18"/>
<text class="th" x="250" y="285" text-anchor="middle">R2</text>
<text class="t2" x="160" y="336" text-anchor="middle">R1 gets a twice; R2 gets both</text>
<path class="s1" d="M535 41.7L476.5 87.2" marker-end="url(#ma-b)"/>
<text class="ti" x="495" y="59" text-anchor="end">a</text>
<path class="s2" d="M565 41.7L623.5 87.2" marker-end="url(#ma-b)"/>
<text class="ti" x="605" y="59" text-anchor="start">b</text>
<path class="s1" d="M477.4 107.7L530.9 131.5" marker-end="url(#ma-b)"/>
<text class="ti" x="505" y="114" text-anchor="middle">a</text>
<path class="s2" d="M622.6 107.7L569.1 131.5" marker-end="url(#ma-b)"/>
<text class="ti" x="595" y="114" text-anchor="middle">b</text>
<path class="s1" d="M460 119L460 259.1" marker-end="url(#ma-b)"/>
<text class="ti" x="452" y="190" text-anchor="end">a</text>
<path class="s2" d="M640 119L640 259.1" marker-end="url(#ma-b)"/>
<text class="ti" x="648" y="190" text-anchor="start">b</text>
<path class="s3" d="M550 159L550 199.1" marker-end="url(#ma-b)"/>
<text class="ti" x="558" y="185" text-anchor="start">a⊕b</text>
<path class="s3" d="M534.2 230.5L477.4 268.4" marker-end="url(#ma-b)"/>
<text class="ti" x="499" y="242" text-anchor="end">a⊕b</text>
<path class="s3" d="M565.8 230.5L622.6 268.4" marker-end="url(#ma-b)"/>
<text class="ti" x="601" y="242" text-anchor="start">a⊕b</text>
<circle class="box" cx="550" cy="30" r="18"/>
<text class="th" x="550" y="35" text-anchor="middle">S</text>
<circle class="box" cx="460" cy="100" r="18"/>
<text class="th" x="460" y="105" text-anchor="middle">A</text>
<circle class="box" cx="640" cy="100" r="18"/>
<text class="th" x="640" y="105" text-anchor="middle">B</text>
<circle class="hot" cx="550" cy="140" r="18"/>
<text class="th" x="550" y="145" text-anchor="middle">C</text>
<circle class="box" cx="550" cy="220" r="18"/>
<text class="th" x="550" y="225" text-anchor="middle">D</text>
<circle class="box" cx="460" cy="280" r="18"/>
<text class="th" x="460" y="285" text-anchor="middle">R1</text>
<circle class="box" cx="640" cy="280" r="18"/>
<text class="th" x="640" y="285" text-anchor="middle">R2</text>
<text class="t2" x="550" y="336" text-anchor="middle">both receivers recover both packets</text>
</svg>
<figcaption>Every link carries one packet per time slot. Routing must choose which packet crosses C to D, and one receiver loses out. If C sends the XOR instead, R1 combines it with <em>a</em> to get <em>b</em>, and R2 does the reverse.</figcaption>
</figure>

The practical form is **random linear network coding** (RLNC; Ho, Médard, and colleagues, 2006). A *generation* of $n$ source packets $\mathbf{x}_1, \dots, \mathbf{x}_n$ is treated as vectors over a finite field $\mathrm{GF}(q)$, and each coded packet carries a random combination together with its coefficient vector:

$$
\mathbf{y}_j = \sum_{i=1}^{n} c_{ji}\, \mathbf{x}_i \quad \text{over } \mathrm{GF}(q) .
$$

A receiver can decode as soon as it holds any $n$ coded packets with linearly independent coefficient vectors, by Gaussian elimination. With $q = 2^8$ a random set of $n$ packets is independent with high probability, so it does not matter *which* packets were lost, only how many arrived. That property removes the need to retransmit specific packets, which is valuable on lossy wireless links, satellite and broadcast channels, and multipath transport. Intermediate nodes can also re-encode (recombine coded packets) without decoding first, which is what distinguishes network coding from end-to-end erasure codes such as RaptorQ (RFC 6330).

<details markdown="1">
<summary>Python: random linear network coding over a prime field</summary>

```python
import numpy as np

P = 257                      # a prime, so integers mod P form the field GF(P)
rng = np.random.default_rng(0)

def encode(packets, k):
    """k coded packets, each a random linear combination of the generation."""
    C = rng.integers(0, P, size=(k, len(packets)))          # coefficient vectors
    return C, (C @ packets) % P                             # header, payload

def decode(C, Y):
    """Gauss-Jordan elimination over GF(P); needs rank(C) == generation size."""
    n = C.shape[1]
    A = np.concatenate([C, Y], axis=1) % P
    row = 0
    for col in range(n):
        pivot = next((r for r in range(row, len(A)) if A[r, col]), None)
        if pivot is None:
            raise ValueError("not enough independent packets yet")
        A[[row, pivot]] = A[[pivot, row]]
        A[row] = A[row] * pow(int(A[row, col]), -1, P) % P  # scale pivot to 1
        for r in range(len(A)):
            if r != row and A[r, col]:
                A[r] = (A[r] - A[r, col] * A[row]) % P
        row += 1
    return A[:n, n:]

gen = rng.integers(0, 256, size=(4, 8))       # generation: 4 packets of 8 bytes
C, Y = encode(gen, 6)                          # send 6 coded packets
survivors = [0, 2, 3, 5]                       # any 4 of the 6 arrive
assert np.array_equal(decode(C[survivors], Y[survivors]), gen)
```

</details>

A prime field keeps the arithmetic readable; deployed codecs use $\mathrm{GF}(2^8)$ with table-driven multiplication so symbols map exactly onto bytes. The costs are encoding and decoding computation, the coefficient header (one symbol per source packet), and decoding delay while a generation fills. Related ideas are used in distributed storage (regenerating codes) and have been explored for QUIC and multipath transport.

### Quantum Networking and QKD

Quantum networks carry quantum states (qubits, usually encoded in photons) rather than bits. Two properties drive the field: an unknown quantum state cannot be copied (the **no-cloning theorem**), and measuring a state in the wrong basis disturbs it. Together they make eavesdropping detectable. The physics is developed in [Quantum Mechanics](../../physics/quantum-mechanics/) and [Quantum Computing](../quantumcomputing.html).

**Quantum key distribution** (QKD) is the deployed application. In **BB84** (Bennett and Brassard, 1984):

1. Alice sends each random bit as a photon polarized in a randomly chosen basis, rectilinear (+) or diagonal (×).
2. Bob measures each photon in his own randomly chosen basis. When the bases match he gets Alice's bit; otherwise his result is random.
3. Over an authenticated classical channel they announce their bases (never the bit values) and keep only positions where the bases matched: the **sifted key**, about half the raw bits.
4. They reveal a random sample to estimate the **quantum bit error rate** (QBER). An intercept-resend eavesdropper who measures in random bases and re-sends what she saw introduces about 25% errors in the sifted key. Above a threshold (around 11% for BB84 with one-way post-processing) they abort.
5. Otherwise, error correction and **privacy amplification** (hashing to a shorter key) remove both errors and any partial information an eavesdropper could hold.

<figure class="fig fig--wide">
<svg viewBox="0 0 680 284" role="img" aria-label="BB84 worked example with eight photons: Alice and Bob keep the five positions where their bases match">
<text class="th" x="12" y="45">Alice's bit</text>
<text class="th" x="12" y="83">Alice's basis</text>
<text class="th" x="12" y="127">Photon sent</text>
<text class="th" x="12" y="175">Bob's basis</text>
<text class="th" x="12" y="213">Bob's result</text>
<text class="th" x="12" y="255">Kept?</text>
<rect class="w1" x="173" y="18" width="56" height="254" rx="6"/>
<text x="201" y="45" text-anchor="middle">1</text>
<text x="201" y="83" text-anchor="middle">+</text>
<path class="s2" d="M201 137L201 107"/>
<text x="201" y="175" text-anchor="middle">+</text>
<text x="201" y="213" text-anchor="middle">1</text>
<text class="th" x="201" y="255" text-anchor="middle">1</text>
<text x="263" y="45" text-anchor="middle">0</text>
<text x="263" y="83" text-anchor="middle">×</text>
<path class="s2" d="M252.4 132.6L273.6 111.4"/>
<text x="263" y="175" text-anchor="middle">+</text>
<text class="t2" x="263" y="213" text-anchor="middle">random</text>
<text class="t2" x="263" y="255" text-anchor="middle">–</text>
<rect class="w1" x="297" y="18" width="56" height="254" rx="6"/>
<text x="325" y="45" text-anchor="middle">1</text>
<text x="325" y="83" text-anchor="middle">×</text>
<path class="s2" d="M335.6 132.6L314.4 111.4"/>
<text x="325" y="175" text-anchor="middle">×</text>
<text x="325" y="213" text-anchor="middle">1</text>
<text class="th" x="325" y="255" text-anchor="middle">1</text>
<text x="387" y="45" text-anchor="middle">1</text>
<text x="387" y="83" text-anchor="middle">+</text>
<path class="s2" d="M387 137L387 107"/>
<text x="387" y="175" text-anchor="middle">×</text>
<text class="t2" x="387" y="213" text-anchor="middle">random</text>
<text class="t2" x="387" y="255" text-anchor="middle">–</text>
<rect class="w1" x="421" y="18" width="56" height="254" rx="6"/>
<text x="449" y="45" text-anchor="middle">0</text>
<text x="449" y="83" text-anchor="middle">×</text>
<path class="s2" d="M438.4 132.6L459.6 111.4"/>
<text x="449" y="175" text-anchor="middle">×</text>
<text x="449" y="213" text-anchor="middle">0</text>
<text class="th" x="449" y="255" text-anchor="middle">0</text>
<rect class="w1" x="483" y="18" width="56" height="254" rx="6"/>
<text x="511" y="45" text-anchor="middle">0</text>
<text x="511" y="83" text-anchor="middle">+</text>
<path class="s2" d="M496 122L526 122"/>
<text x="511" y="175" text-anchor="middle">+</text>
<text x="511" y="213" text-anchor="middle">0</text>
<text class="th" x="511" y="255" text-anchor="middle">0</text>
<text x="573" y="45" text-anchor="middle">1</text>
<text x="573" y="83" text-anchor="middle">+</text>
<path class="s2" d="M573 137L573 107"/>
<text x="573" y="175" text-anchor="middle">×</text>
<text class="t2" x="573" y="213" text-anchor="middle">random</text>
<text class="t2" x="573" y="255" text-anchor="middle">–</text>
<rect class="w1" x="607" y="18" width="56" height="254" rx="6"/>
<text x="635" y="45" text-anchor="middle">0</text>
<text x="635" y="83" text-anchor="middle">×</text>
<path class="s2" d="M624.4 132.6L645.6 111.4"/>
<text x="635" y="175" text-anchor="middle">×</text>
<text x="635" y="213" text-anchor="middle">0</text>
<text class="th" x="635" y="255" text-anchor="middle">0</text>
</svg>
<figcaption>Eight photons. Alice encodes each bit as a polarization in a random basis; Bob measures in a random basis of his own. Where the bases agree (shaded) his result equals her bit, so after comparing bases in public they share the key 11000. Elsewhere his result is a coin toss and is thrown away.</figcaption>
</figure>

The 25% in step 4 follows by counting: Eve picks the wrong basis half the time, and then Bob, even in the right basis, reads a random bit that is wrong half the time. A simulation agrees:

```python
import numpy as np

rng = np.random.default_rng(7)

def bb84(n, eavesdrop=False):
    """BB84 with ideal single photons; returns (sifted length, QBER)."""
    bits = rng.integers(0, 2, n)            # Alice's raw key
    a_basis = rng.integers(0, 2, n)         # 0 = rectilinear (+), 1 = diagonal (x)
    photon_bit, photon_basis = bits.copy(), a_basis.copy()

    if eavesdrop:                           # intercept-resend attack
        e_basis = rng.integers(0, 2, n)
        wrong = e_basis != photon_basis
        photon_bit = np.where(wrong, rng.integers(0, 2, n), photon_bit)
        photon_basis = e_basis              # Eve re-sends in her own basis

    b_basis = rng.integers(0, 2, n)
    # Measuring in the photon's basis is deterministic; otherwise a coin flip
    b_bits = np.where(b_basis == photon_basis, photon_bit, rng.integers(0, 2, n))

    keep = a_basis == b_basis               # sifting: bases compared publicly
    return keep.sum(), np.mean(bits[keep] != b_bits[keep])

for eve in (False, True):
    kept, qber = bb84(100_000, eavesdrop=eve)
    print(f"eavesdropper={eve!s:5}  sifted={kept}  QBER={qber:.1%}")
# eavesdropper=False  sifted=50050  QBER=0.0%
# eavesdropper=True   sifted=50136  QBER=25.4%
```

QKD's security rests on physics, but real systems have practical limits:

- **Distance.** Photons cannot be amplified without disturbing their state, and fibre loses about 0.2 dB/km, so only one photon in 10,000 survives 200 km. Point-to-point systems are practical to roughly 100-200 km. Longer networks such as China's Beijing-Shanghai backbone (about 2,000 km) chain **trusted relay** nodes, where keys exist in the clear and each node must be physically secured.
- **Satellites.** Free-space links avoid fibre loss. The Micius satellite demonstrated satellite-to-ground QKD over more than 1,200 km (2017) and entanglement-based QKD between ground stations 1,120 km apart (2020), and a 2025 experiment with the Jinan-1 microsatellite exchanged keys between ground stations in China and South Africa.
- **Implementation attacks.** Detector-blinding and similar attacks have broken commercial systems; measurement-device-independent QKD removes the detector from the trusted set at the cost of lower rates.
- **Authentication.** QKD still needs an authenticated classical channel, which in practice means pre-shared keys or classical signatures.

<figure class="fig">
<svg viewBox="0 0 720 290" role="img" aria-label="Upper bound on key rate against fibre length for a 1 gigahertz source: falls from about 1e7 bits per second at 100 km to one bit in about two thousand years at 1000 km; with a midpoint station the exponent halves">
<path class="grid" d="M70 30H560"/>
<text class="t2" x="64" y="34" text-anchor="end">10⁹</text>
<path class="grid" d="M70 72H560"/>
<text class="t2" x="64" y="76" text-anchor="end">10⁵</text>
<path class="grid" d="M70 114H560"/>
<text class="t2" x="64" y="118" text-anchor="end">10¹</text>
<path class="grid" d="M70 156H560"/>
<text class="t2" x="64" y="160" text-anchor="end">10⁻³</text>
<path class="grid" d="M70 198H560"/>
<text class="t2" x="64" y="202" text-anchor="end">10⁻⁷</text>
<path class="grid" d="M70 240H560"/>
<text class="t2" x="64" y="244" text-anchor="end">10⁻¹¹</text>
<text class="t2" x="70" y="258" text-anchor="middle">0</text>
<text class="t2" x="168" y="258" text-anchor="middle">200</text>
<text class="t2" x="266" y="258" text-anchor="middle">400</text>
<text class="t2" x="364" y="258" text-anchor="middle">600</text>
<text class="t2" x="462" y="258" text-anchor="middle">800</text>
<text class="t2" x="560" y="258" text-anchor="middle">1000</text>
<path class="axis" d="M70 240H560"/>
<text class="t2" x="315" y="278" text-anchor="middle">fibre length (km)</text>
<text class="t2" x="8" y="16">secret bits per second, upper bound, 1 GHz source</text>
<path class="s1" d="M79.8 31.4L84.7 34L89.6 36.3L94.5 38.6L99.4 40.8L104.3 42.9L109.2 45.1L114.1 47.2L119 49.3L123.9 51.4L128.8 53.5L133.7 55.6L138.6 57.7L143.5 59.8L148.4 61.9L153.3 64L158.2 66.1L163.1 68.2L168 70.3L172.9 72.4L177.8 74.5L182.7 76.6L187.6 78.7L192.5 80.8L197.4 82.9L202.3 85L207.2 87.1L212.1 89.2L217 91.3L221.9 93.4L226.8 95.5L231.7 97.6L236.6 99.7L241.5 101.8L246.4 103.9L251.3 106L256.2 108.1L261.1 110.2L266 112.3L270.9 114.4L275.8 116.5L280.7 118.6L285.6 120.7L290.5 122.8L295.4 124.9L300.3 127L305.2 129.1L310.1 131.2L315 133.3L319.9 135.4L324.8 137.5L329.7 139.6L334.6 141.7L339.5 143.8L344.4 145.9L349.3 148L354.2 150.1L359.1 152.2L364 154.3L368.9 156.4L373.8 158.5L378.7 160.6L383.6 162.7L388.5 164.8L393.4 166.9L398.3 169L403.2 171.1L408.1 173.2L413 175.3L417.9 177.4L422.8 179.5L427.7 181.6L432.6 183.7L437.5 185.8L442.4 187.9L447.3 190L452.2 192.1L457.1 194.2L462 196.3L466.9 198.4L471.8 200.5L476.7 202.6L481.6 204.7L486.5 206.8L491.4 208.9L496.3 211L501.2 213.1L506.1 215.2L511 217.3L515.9 219.4L520.8 221.5L525.7 223.6L530.6 225.7L535.5 227.8L540.4 229.9L545.3 232L550.2 234.1L555.1 236.2L560 238.3"/>
<path class="s2 dash" d="M89.6 31.4L94.5 32.7L99.4 34L104.3 35.2L109.2 36.3L114.1 37.5L119 38.6L123.9 39.7L128.8 40.8L133.7 41.9L138.6 42.9L143.5 44L148.4 45.1L153.3 46.1L158.2 47.2L163.1 48.2L168 49.3L172.9 50.4L177.8 51.4L182.7 52.5L187.6 53.5L192.5 54.6L197.4 55.6L202.3 56.7L207.2 57.7L212.1 58.8L217 59.8L221.9 60.9L226.8 61.9L231.7 63L236.6 64L241.5 65.1L246.4 66.1L251.3 67.2L256.2 68.2L261.1 69.3L266 70.3L270.9 71.4L275.8 72.4L280.7 73.5L285.6 74.5L290.5 75.6L295.4 76.6L300.3 77.7L305.2 78.7L310.1 79.8L315 80.8L319.9 81.9L324.8 82.9L329.7 84L334.6 85L339.5 86.1L344.4 87.1L349.3 88.2L354.2 89.2L359.1 90.3L364 91.3L368.9 92.4L373.8 93.4L378.7 94.5L383.6 95.5L388.5 96.6L393.4 97.6L398.3 98.7L403.2 99.7L408.1 100.8L413 101.8L417.9 102.9L422.8 103.9L427.7 105L432.6 106L437.5 107.1L442.4 108.1L447.3 109.2L452.2 110.2L457.1 111.3L462 112.3L466.9 113.4L471.8 114.4L476.7 115.5L481.6 116.5L486.5 117.6L491.4 118.6L496.3 119.7L501.2 120.7L506.1 121.8L511 122.8L515.9 123.9L520.8 124.9L525.7 126L530.6 127L535.5 128.1L540.4 129.1L545.3 130.2L550.2 131.2L555.1 132.3L560 133.3"/>
<text x="568" y="242.3">direct link</text>
<text x="568" y="127.3">one ideal</text>
<text x="568" y="143.3">midpoint station</text>
</svg>
<figcaption>The repeaterless bound, −log<sub>2</sub>(1 − η) secret bits per pulse, for fibre losing 0.2 dB/km and a source firing 10<sup>9</sup> pulses per second. No protocol on a direct link can beat the solid line, however good its hardware. A station in the middle (dashed; twin-field QKD approaches this scaling without trusting it) halves the exponent.</figcaption>
</figure>

For these reasons the NSA does not recommend QKD for national security systems, and a joint paper by the French, German, Dutch and Swedish agencies (January 2024) limits it to niche uses. Both put **post-quantum cryptography** (PQC) first: classical algorithms believed secure against quantum computers that run on existing hardware and protocols. NIST published the first PQC standards in August 2024 (FIPS 203 ML-KEM for key establishment, FIPS 204 ML-DSA and FIPS 205 SLH-DSA for signatures). Hybrid key exchange combining X25519 with ML-KEM-768 is now the default in major browsers and CDNs. Cloudflare reported in April 2026 that more than 65% of the human traffic it serves uses it, which protects that traffic from being recorded now and decrypted later. See [Cryptography](../cybersecurity/cryptography.html).

The longer-term goal is a **quantum internet** that distributes entanglement end to end, enabling not just key distribution but distributed quantum computing and quantum-enhanced sensing. That requires **quantum repeaters**, which combine quantum memories with entanglement swapping to extend entanglement across lossy links without measuring it. Repeater nodes remain experimental; in 2024 groups at Delft and Harvard/AWS demonstrated heralded entanglement between quantum-memory nodes across metropolitan deployed fibre, tens of kilometres long.

### 6G

The ITU's **IMT-2030** framework (Recommendation ITU-R M.2160, 2023) sets out what 6G is for; 3GPP writes the specifications. The Release 21 schedule was agreed in June 2026:

```mermaid
timeline
    title 6G standardization (3GPP)
    2023 : ITU-R IMT-2030 framework approved
    2025 : Release 20 studies begin
    2027 : 6G work items approved (March)
    2028 : Release 21 architecture freeze (June) : Protocol freeze (December)
    2029 : Machine-readable interfaces frozen (March)
    2030 : Expected first commercial service
```

IMT-2030 extends 5G's three usage scenarios to six, adding **integrated sensing and communication**, **AI and communication**, and **ubiquitous connectivity** to enhanced versions of the 5G trio. The main technical threads are:

- **New spectrum.** The upper mid-band (roughly 7-24 GHz) as the main new capacity layer, with sub-THz bands above 100 GHz for very short-range, very high-rate links.
- **AI-native air interface.** Parts of the physical layer (channel estimation, beam management, even waveforms) learned rather than hand-designed.
- **Integrated sensing and communication (ISAC).** The same spectrum and hardware used to sense the environment (radar-like detection and positioning) while communicating.
- **Non-terrestrial networks.** LEO satellites and high-altitude platforms integrated with the terrestrial network rather than bolted on; 3GPP began this in 5G Releases 17-19.
- **Energy efficiency** as a first-class requirement, with network elements able to sleep aggressively at low load.

How much of this survives into deployed networks is open: several headline features of 5G, slicing and URLLC among them, arrived years after its first launches. The 5G foundations are covered in [Wireless & Mobile](wireless-and-mobile.html).

### Other Active Areas

| Area | What it is | Status |
|---|---|---|
| Deterministic networking (IETF DetNet, IEEE 802.1 TSN) | Bounded latency and zero congestion loss for industrial control, automotive, and professional audio/video | Standardized; deployed in factories and in-vehicle networks |
| Network verification | Formally checking configurations and data-plane state (reachability, loop freedom, isolation) before and after changes | Used in production by large cloud providers; open tools such as Batfish |
| Network digital twins | A continuously updated model of a live network used to test changes and predict behaviour, driven by the traffic models above | Early production use by operators |
| AI for network operations | ML for anomaly detection and traffic prediction; LLM-based agents that read telemetry and propose or apply configuration changes under guard-rails | Rapidly growing; verification and safe-rollback are the limiting factors |
| In-network computing | Aggregation, caching, and consensus executed on programmable switches and SmartNICs | Research and niche production (see [Programmable Networks](programmable-networks.html)) |
| LEO satellite broadband | Large constellations with inter-satellite laser links providing global low-latency access | Commercial at scale; the direct-to-device segment is now converging with 3GPP NTN |
| Post-quantum migration | Replacing RSA and elliptic-curve key exchange and signatures in TLS, SSH, IPsec, and DNSSEC | Key exchange largely migrating; signatures and PKI lag |

## See also

- [Performance, QoS & Security](performance-and-security.html): the queueing theory these traffic models feed.
- [Programmable Networks](programmable-networks.html): SDN, P4, overlays and segment routing.
- [Wireless & Mobile](wireless-and-mobile.html): 5G, on which 6G builds.
- [Information & Coding Theory](../../advanced/information-coding-theory/): capacity, erasure codes and entropy.
- [Quantum Mechanics](../../physics/quantum-mechanics/): the physics behind no-cloning and measurement.
