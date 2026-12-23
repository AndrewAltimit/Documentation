---
layout: docs
title: "Distributed Systems: Failure Detection & Gossip"
description: "How a cluster decides that a node has died, spreads the news by gossip, and acts safely when the verdict is wrong."
permalink: /docs/distributed-systems/failure-detection.html
---

A distributed system cannot tell a node that has *crashed* from one that is merely *slow* or *unreachable*. A **failure detector** turns that uncertainty into something the system can act on, a suspicion, and a **membership protocol** spreads the suspicion so that the cluster keeps a roughly common view of who is alive. This page works from fixed timeouts through the phi-accrual detector, gossip, Merkle trees and SWIM to the defaults in Kubernetes, etcd, Cassandra and Redis, and ends with the part that matters most: how to act on a suspicion that may be wrong.

## Why Failure Detection Is Hard

In an asynchronous network there is no upper bound on message delay. A node that has been silent for 5 seconds might be:

| State | Typical causes | Will it come back? |
|-------|----------------|--------------------|
| **Crashed** | Process exit, kernel panic, power loss | No, or only after a restart with reset state |
| **Slow** | Stop-the-world GC pause, CPU throttling, disk stall, swap | Yes, possibly still believing it holds a lease or leadership |
| **Partitioned** | Broken network path between *you* and it | Yes, and it may have kept serving other clients all along |

From outside, these cases look the same. A **perfect** failure detector, one that never suspects a live process, therefore cannot be built in an asynchronous system. If it could, it would solve consensus, which the [FLP result](consensus-and-coordination.html#the-flp-impossibility-result) rules out. Practical systems add **timing assumptions**: they assume the network is *usually* well behaved and use timeouts as an imperfect oracle.

Two further failure modes make the problem harder in practice:

- **Gray failure** (Huang et al., HotOS 2017). A component is broken from its clients' point of view but looks healthy to the failure detector. For example, a node answers heartbeats while its disk-bound request path is stuck. The underlying cause is *differential observability*: the detector observes something different from what the clients use.
- **Fail-slow hardware** (Gunawi et al., FAST 2018). Disks, NICs, and SSDs that run at a fraction of their normal speed without ever failing outright. A single slow replica can drag down a whole quorum.

### Completeness and Accuracy

Chandra and Toueg (1996) describe a failure detector by two properties:

- **Completeness:** every process that crashes is eventually suspected by every correct process. The detector does not miss real failures.
- **Accuracy:** correct processes are not wrongly suspected. The detector does not raise false alarms.

The two pull against each other. Short timeouts catch crashes quickly but evict slow nodes that are still alive. Long timeouts avoid false alarms but leave real crashes unnoticed for longer. All the standard detector classes have strong completeness and differ in how accurate they are:

| Class | Accuracy guarantee |
|-------|--------------------|
| **P** (Perfect) | No correct process is ever suspected |
| **$\Diamond$P** (Eventually Perfect) | After some unknown time, no correct process is suspected |
| **S** (Strong) | Some correct process is never suspected |
| **$\Diamond$S** (Eventually Strong) | After some unknown time, some correct process is never suspected |

$\Diamond$S, and the equivalent leader oracle $\Omega$, is the weakest detector that makes consensus solvable when a majority of processes are correct. This is why Raft and Paxos only need timeouts to work *eventually*, not a perfect oracle.

### Measuring a Detector

Chen, Toueg and Aguilera (2002) proposed quality-of-service metrics that make the trade-off measurable:

| Metric | Meaning | Improves with |
|--------|---------|---------------|
| **Detection time** $T_D$ | Time from a crash until it is permanently suspected | Shorter timeouts, faster heartbeats |
| **Mistake recurrence time** $T_{MR}$ | Average time between false suspicions | Longer timeouts |
| **Mistake duration** $T_M$ | How long a false suspicion lasts before it is corrected | Faster heartbeats, refutation mechanisms |

Heartbeat frequency is the only setting that improves *both* sides of the trade-off, and it costs bandwidth and CPU.

## Heartbeats and Timeouts

The baseline mechanism is simple. Each process periodically signals that it is alive, and a monitor suspects it if the signal stops for longer than a timeout.

### Push and Pull

| Style | Mechanism | Examples |
|-------|-----------|----------|
| **Push (heartbeat)** | The monitored process sends `HEARTBEAT` every $\Delta_i$; the monitor suspects it after $\Delta_{to}$ of silence | Raft leader heartbeats, Kubernetes node leases, Cassandra gossip |
| **Pull (probe)** | The monitor sends `PING` and expects an `ACK` before a deadline | Load-balancer health checks, Kubernetes liveness probes, SWIM |

Push costs the monitor less when many processes are watched, and one message can serve many monitors. Pull lets the monitor set its own pace, and it tests the full request path, including the process's ability to answer.

### Choosing the Timeout

If the timer is measured from the last heartbeat *received*, the worst-case detection time after a crash is

$$
T_D \le \Delta_{to} + d_{\max}
$$

where $d_{\max}$ is the maximum one-way network delay. The worst case is a crash just after sending a heartbeat that then took $d_{\max}$ to arrive. A shorter heartbeat interval $\Delta_i$ does not lower this bound directly. It does let $\Delta_{to}$ be set to a smaller multiple of $\Delta_i$ without causing false positives.

Timeouts are usually derived from observed behaviour in the same way TCP computes its retransmission timeout (RFC 6298: $\mathrm{RTO} = \mathrm{SRTT} + 4 \cdot \mathrm{RTTVAR}$):

$$
\Delta_{to} = \mu + \alpha \, \sigma + \Delta_{\mathrm{pause}}
$$

Here $\mu$ and $\sigma$ are the mean and standard deviation of heartbeat inter-arrival times, $\alpha$ is a safety multiplier (typically 3 to 4), and $\Delta_{\mathrm{pause}}$ is an allowance for known pauses such as garbage collection. A fixed threshold still cannot adapt on its own: a LAN and a cross-region link need very different values, and conditions change during the day.

```python
import time

class HeartbeatDetector:
    """Fixed-timeout push heartbeat detector (monotonic clock)."""
    def __init__(self, timeout=10.0):
        self.timeout = timeout
        self.last_seen = {}                 # node_id -> monotonic time of last heartbeat

    def heartbeat(self, node_id):
        self.last_seen[node_id] = time.monotonic()

    def is_suspected(self, node_id):
        last = self.last_seen.get(node_id)
        if last is None:
            return True                     # never heard from it
        return time.monotonic() - last > self.timeout
```

Always measure timeouts with a **monotonic** clock. If the timer uses wall-clock time, an NTP step adjustment can suspect every node at once, or none.

## The Phi-Accrual Failure Detector

Hayashibara, Défago, Yared and Katayama (2004) separated *detecting* a failure from *acting* on it. The detector does not return alive or dead. It returns a continuous suspicion level $\varphi$ that grows the longer a heartbeat is overdue. Each consumer applies its own threshold $\varphi_{\mathrm{th}}$, so one stream of heartbeats can serve a latency-sensitive component (low threshold, fast but jumpy) and a conservative one (high threshold) at the same time.

### Definition

The detector keeps a sliding window of recent heartbeat **inter-arrival times** and fits a distribution to them. When queried, it computes how surprising the current silence is. Let $t_{\Delta} = t_{\mathrm{now}} - t_{\mathrm{last}}$ be the time since the last heartbeat, and let $P_{\mathrm{later}}(t)$ be the probability, under the fitted distribution, that the next heartbeat arrives more than $t$ after the previous one:

$$
\varphi(t_{\mathrm{now}}) = -\log_{10} P_{\mathrm{later}}(t_{\Delta})
$$

Each unit of $\varphi$ is one order of magnitude. At $\varphi = 1$, a live node would stay silent this long about 10% of the time. At $\varphi = 2$ that falls to about 1%, and at $\varphi = 3$ to about 0.1%. A threshold of $\varphi_{\mathrm{th}} = 8$ corresponds to a false-positive probability of about $10^{-8}$ *per decision, if the fitted model is correct*. Real inter-arrival times have heavier tails than a normal distribution, so treat $\varphi$ as a well-calibrated scale rather than a literal probability.

### Choice of Distribution

The original paper models inter-arrival times as **normally distributed**, with mean $\mu$ and standard deviation $\sigma$ taken from the window. The tail probability is then

$$
P_{\mathrm{later}}(t) = 1 - \Phi\!\left(\frac{t - \mu}{\sigma}\right)
$$

where $\Phi$ is the standard normal CDF. Cassandra uses an **exponential** model instead, $P_{\mathrm{later}}(t) = e^{-t/\mu}$, which gives a simple linear formula:

$$
\varphi(t_{\Delta}) = \frac{t_{\Delta}}{\mu \ln 10} \approx 0.434 \, \frac{t_{\Delta}}{\mu}
$$

The exponential model ignores jitter, but it is much more forgiving. With one-second gossip, Cassandra's default `phi_convict_threshold` of 8 convicts after about $8 \times 2.303 \approx 18$ seconds of silence. Akka and Apache Pekko use the normal model, approximate $\Phi$ with a logistic function, and add an `acceptable-heartbeat-pause` to $\mu$ to absorb GC pauses.

<figure class="fig">
<svg viewBox="0 0 720 330" role="img" aria-label="Suspicion level phi against silence for three fitted models.">
  <path class="grid" d="M60 270L690 270"/>
  <text class="t2" x="52" y="274" text-anchor="end">0</text>
  <path class="grid" d="M60 221.2L690 221.2"/>
  <text class="t2" x="52" y="225.2" text-anchor="end">2</text>
  <path class="grid" d="M60 172.4L690 172.4"/>
  <text class="t2" x="52" y="176.4" text-anchor="end">4</text>
  <path class="grid" d="M60 123.6L690 123.6"/>
  <text class="t2" x="52" y="127.6" text-anchor="end">6</text>
  <path class="grid" d="M60 74.8L690 74.8"/>
  <text class="t2" x="52" y="78.8" text-anchor="end">8</text>
  <path class="grid" d="M60 26L690 26"/>
  <text class="t2" x="52" y="30" text-anchor="end">10</text>
  <text class="t2" x="60" y="288" text-anchor="middle">0</text>
  <text class="t2" x="123" y="288" text-anchor="middle">2</text>
  <text class="t2" x="186" y="288" text-anchor="middle">4</text>
  <text class="t2" x="249" y="288" text-anchor="middle">6</text>
  <text class="t2" x="312" y="288" text-anchor="middle">8</text>
  <text class="t2" x="375" y="288" text-anchor="middle">10</text>
  <text class="t2" x="438" y="288" text-anchor="middle">12</text>
  <text class="t2" x="501" y="288" text-anchor="middle">14</text>
  <text class="t2" x="564" y="288" text-anchor="middle">16</text>
  <text class="t2" x="627" y="288" text-anchor="middle">18</text>
  <text class="t2" x="690" y="288" text-anchor="middle">20</text>
  <path class="axis" d="M60 270L690 270"/>
  <text class="t2" x="375" y="312" text-anchor="middle">time since the last heartbeat (s); heartbeats normally arrive every 1 s</text>
  <text class="t2" x="8" y="14">suspicion φ</text>
  <path class="s1" d="M60.0 270.0L60.3 270.0L60.6 270.0L61.0 270.0L61.3 270.0L61.6 270.0L61.9 270.0L62.3 270.0L62.6 270.0L62.9 270.0L63.2 270.0L63.5 270.0L63.9 270.0L64.2 270.0L64.5 270.0L64.8 270.0L65.2 270.0L65.5 270.0L65.8 270.0L66.1 270.0L66.4 270.0L66.8 270.0L67.1 270.0L67.4 270.0L67.7 270.0L68.1 270.0L68.4 270.0L68.7 270.0L69.0 270.0L69.3 270.0L69.7 270.0L70.0 270.0L70.3 270.0L70.6 270.0L71.0 270.0L71.3 270.0L71.6 270.0L71.9 270.0L72.2 270.0L72.6 270.0L72.9 270.0L73.2 270.0L73.5 270.0L73.9 270.0L74.2 270.0L74.5 270.0L74.8 270.0L75.1 270.0L75.5 270.0L75.8 270.0L76.1 270.0L76.4 270.0L76.7 270.0L77.1 270.0L77.4 270.0L77.7 270.0L78.0 270.0L78.4 270.0L78.7 270.0L79.0 270.0L79.3 270.0L79.6 270.0L80.0 270.0L80.3 270.0L80.6 270.0L80.9 270.0L81.3 270.0L81.6 270.0L81.9 270.0L82.2 270.0L82.5 270.0L82.9 270.0L83.2 270.0L83.5 269.9L83.8 269.9L84.2 269.9L84.5 269.9L84.8 269.8L85.1 269.8L85.4 269.7L85.8 269.6L86.1 269.5L86.4 269.4L86.7 269.3L87.1 269.1L87.4 268.9L87.7 268.7L88.0 268.5L88.3 268.2L88.7 267.8L89.0 267.5L89.3 267.0L89.6 266.6L90.0 266.0L90.3 265.4L90.6 264.8L90.9 264.1L91.2 263.3L91.6 262.5L91.9 261.6L92.2 260.6L92.5 259.5L92.9 258.4L93.2 257.1L93.5 255.8L93.8 254.5L94.1 253.0L94.5 251.4L94.8 249.8L95.1 248.0L95.4 246.2L95.8 244.3L96.1 242.3L96.4 240.2L96.7 238.0L97.0 235.7L97.4 233.3L97.7 230.8L98.0 228.2L98.3 225.5L98.7 222.7L99.0 219.9L99.3 216.9L99.6 213.8L99.9 210.6L100.3 207.3L100.6 203.9L100.9 200.4L101.2 196.8L101.6 193.1L101.9 189.3L102.2 185.4L102.5 181.4L102.8 177.3L103.2 173.1L103.5 168.8L103.8 164.3L104.1 159.8L104.5 155.2L104.8 150.4L105.1 145.6L105.4 140.6L105.7 135.5L106.1 130.4L106.4 125.1L106.7 119.7L107.0 114.2L107.4 108.6L107.7 102.9L108.0 97.1L108.3 91.2L108.6 85.1L109.0 79.0L109.3 72.7L109.6 66.4L109.9 59.9L110.2 53.4L110.6 46.7L110.9 39.9L111.2 33.0L111.5 26.0"/>
  <circle class="f1" cx="109.178" cy="74.8" r="5"/>
  <path class="s3" d="M60.0 269.8L60.8 269.7L61.6 269.7L62.5 269.6L63.3 269.6L64.1 269.6L64.9 269.5L65.8 269.4L66.6 269.4L67.4 269.3L68.2 269.2L69.1 269.2L69.9 269.1L70.7 269.0L71.5 268.9L72.3 268.7L73.2 268.6L74.0 268.5L74.8 268.3L75.6 268.2L76.5 268.0L77.3 267.9L78.1 267.7L78.9 267.5L79.8 267.3L80.6 267.0L81.4 266.8L82.2 266.5L83.0 266.3L83.9 266.0L84.7 265.7L85.5 265.4L86.3 265.1L87.2 264.7L88.0 264.4L88.8 264.0L89.6 263.6L90.5 263.2L91.3 262.8L92.1 262.3L92.9 261.9L93.7 261.4L94.6 260.9L95.4 260.4L96.2 259.8L97.0 259.2L97.9 258.7L98.7 258.1L99.5 257.4L100.3 256.8L101.2 256.1L102.0 255.4L102.8 254.7L103.6 254.0L104.4 253.2L105.3 252.5L106.1 251.7L106.9 250.8L107.7 250.0L108.6 249.1L109.4 248.2L110.2 247.3L111.0 246.4L111.9 245.4L112.7 244.4L113.5 243.4L114.3 242.4L115.1 241.3L116.0 240.2L116.8 239.1L117.6 238.0L118.4 236.8L119.3 235.6L120.1 234.4L120.9 233.2L121.7 231.9L122.6 230.6L123.4 229.3L124.2 228.0L125.0 226.6L125.8 225.2L126.7 223.8L127.5 222.4L128.3 220.9L129.1 219.4L130.0 217.9L130.8 216.3L131.6 214.8L132.4 213.2L133.3 211.5L134.1 209.9L134.9 208.2L135.7 206.5L136.5 204.8L137.4 203.0L138.2 201.2L139.0 199.4L139.8 197.6L140.7 195.7L141.5 193.8L142.3 191.9L143.1 189.9L144.0 187.9L144.8 185.9L145.6 183.9L146.4 181.9L147.2 179.8L148.1 177.7L148.9 175.5L149.7 173.4L150.5 171.2L151.4 168.9L152.2 166.7L153.0 164.4L153.8 162.1L154.7 159.8L155.5 157.4L156.3 155.0L157.1 152.6L157.9 150.2L158.8 147.7L159.6 145.2L160.4 142.7L161.2 140.1L162.1 137.6L162.9 134.9L163.7 132.3L164.5 129.6L165.4 127.0L166.2 124.2L167.0 121.5L167.8 118.7L168.6 115.9L169.5 113.1L170.3 110.2L171.1 107.3L171.9 104.4L172.8 101.5L173.6 98.5L174.4 95.5L175.2 92.5L176.1 89.4L176.9 86.3L177.7 83.2L178.5 80.1L179.3 76.9L180.2 73.7L181.0 70.5L181.8 67.2L182.6 64.0L183.5 60.6L184.3 57.3L185.1 53.9L185.9 50.5L186.8 47.1L187.6 43.7L188.4 40.2L189.2 36.7L190.0 33.2L190.9 29.6L191.7 26.0"/>
  <circle class="f3" cx="179.889" cy="74.8" r="5"/>
  <path class="s4" d="M60.0 270.0L60.9 270.0L61.8 270.0L62.7 270.0L63.7 270.0L64.6 270.0L65.5 270.0L66.4 270.0L67.3 270.0L68.2 270.0L69.1 270.0L70.0 270.0L71.0 270.0L71.9 270.0L72.8 270.0L73.7 270.0L74.6 270.0L75.5 270.0L76.4 270.0L77.3 270.0L78.3 270.0L79.2 270.0L80.1 270.0L81.0 270.0L81.9 270.0L82.8 270.0L83.7 270.0L84.6 270.0L85.6 270.0L86.5 270.0L87.4 270.0L88.3 270.0L89.2 270.0L90.1 270.0L91.0 270.0L91.9 270.0L92.9 270.0L93.8 270.0L94.7 270.0L95.6 270.0L96.5 270.0L97.4 270.0L98.3 270.0L99.2 270.0L100.2 270.0L101.1 270.0L102.0 270.0L102.9 270.0L103.8 270.0L104.7 270.0L105.6 270.0L106.5 270.0L107.5 270.0L108.4 270.0L109.3 270.0L110.2 270.0L111.1 270.0L112.0 270.0L112.9 270.0L113.9 270.0L114.8 270.0L115.7 270.0L116.6 270.0L117.5 270.0L118.4 270.0L119.3 270.0L120.2 270.0L121.2 270.0L122.1 270.0L123.0 270.0L123.9 270.0L124.8 270.0L125.7 270.0L126.6 270.0L127.5 270.0L128.5 270.0L129.4 270.0L130.3 270.0L131.2 270.0L132.1 270.0L133.0 270.0L133.9 270.0L134.8 270.0L135.8 270.0L136.7 270.0L137.6 270.0L138.5 270.0L139.4 270.0L140.3 270.0L141.2 270.0L142.1 270.0L143.1 270.0L144.0 270.0L144.9 270.0L145.8 270.0L146.7 270.0L147.6 270.0L148.5 270.0L149.4 270.0L150.4 270.0L151.3 270.0L152.2 270.0L153.1 270.0L154.0 270.0L154.9 270.0L155.8 270.0L156.8 270.0L157.7 270.0L158.6 270.0L159.5 270.0L160.4 270.0L161.3 270.0L162.2 270.0L163.1 270.0L164.1 270.0L165.0 270.0L165.9 270.0L166.8 270.0L167.7 270.0L168.6 270.0L169.5 270.0L170.4 270.0L171.4 270.0L172.3 270.0L173.2 270.0L174.1 270.0L175.0 270.0L175.9 270.0L176.8 270.0L177.7 270.0L178.7 269.9L179.6 269.8L180.5 269.6L181.4 269.2L182.3 268.6L183.2 267.8L184.1 266.6L185.0 264.9L186.0 262.8L186.9 260.1L187.8 256.7L188.7 252.7L189.6 248.0L190.5 242.6L191.4 236.5L192.3 229.5L193.3 221.8L194.2 213.3L195.1 203.9L196.0 193.8L196.9 182.8L197.8 170.9L198.7 158.3L199.6 144.7L200.6 130.4L201.5 115.1L202.4 99.0L203.3 82.1L204.2 64.2L205.1 45.6L206.0 26.0"/>
  <circle class="f4" cx="203.678" cy="74.8" r="5"/>
  <path class="s2" d="M60.0 270.0L63.9 268.7L67.9 267.4L71.8 266.0L75.8 264.7L79.7 263.4L83.6 262.1L87.6 260.7L91.5 259.4L95.4 258.1L99.4 256.8L103.3 255.4L107.2 254.1L111.2 252.8L115.1 251.5L119.1 250.1L123.0 248.8L126.9 247.5L130.9 246.2L134.8 244.8L138.8 243.5L142.7 242.2L146.6 240.9L150.6 239.5L154.5 238.2L158.4 236.9L162.4 235.6L166.3 234.2L170.2 232.9L174.2 231.6L178.1 230.3L182.1 228.9L186.0 227.6L189.9 226.3L193.9 225.0L197.8 223.6L201.8 222.3L205.7 221.0L209.6 219.7L213.6 218.3L217.5 217.0L221.4 215.7L225.4 214.4L229.3 213.0L233.2 211.7L237.2 210.4L241.1 209.1L245.1 207.7L249.0 206.4L252.9 205.1L256.9 203.8L260.8 202.4L264.8 201.1L268.7 199.8L272.6 198.5L276.6 197.1L280.5 195.8L284.4 194.5L288.4 193.2L292.3 191.8L296.2 190.5L300.2 189.2L304.1 187.9L308.1 186.6L312.0 185.2L315.9 183.9L319.9 182.6L323.8 181.3L327.8 179.9L331.7 178.6L335.6 177.3L339.6 176.0L343.5 174.6L347.4 173.3L351.4 172.0L355.3 170.7L359.2 169.3L363.2 168.0L367.1 166.7L371.1 165.4L375.0 164.0L378.9 162.7L382.9 161.4L386.8 160.1L390.8 158.7L394.7 157.4L398.6 156.1L402.6 154.8L406.5 153.4L410.4 152.1L414.4 150.8L418.3 149.5L422.2 148.1L426.2 146.8L430.1 145.5L434.1 144.2L438.0 142.8L441.9 141.5L445.9 140.2L449.8 138.9L453.8 137.5L457.7 136.2L461.6 134.9L465.6 133.6L469.5 132.2L473.4 130.9L477.4 129.6L481.3 128.3L485.2 126.9L489.2 125.6L493.1 124.3L497.1 123.0L501.0 121.6L504.9 120.3L508.9 119.0L512.8 117.7L516.8 116.3L520.7 115.0L524.6 113.7L528.6 112.4L532.5 111.0L536.4 109.7L540.4 108.4L544.3 107.1L548.2 105.7L552.2 104.4L556.1 103.1L560.1 101.8L564.0 100.5L567.9 99.1L571.9 97.8L575.8 96.5L579.8 95.2L583.7 93.8L587.6 92.5L591.6 91.2L595.5 89.9L599.4 88.5L603.4 87.2L607.3 85.9L611.2 84.6L615.2 83.2L619.1 81.9L623.1 80.6L627.0 79.3L630.9 77.9L634.9 76.6L638.8 75.3L642.8 74.0L646.7 72.6L650.6 71.3L654.6 70.0L658.5 68.7L662.4 67.3L666.4 66.0L670.3 64.7L674.2 63.4L678.2 62.0L682.1 60.7L686.1 59.4L690.0 58.1"/>
  <circle class="f2" cx="640.251" cy="74.8" r="5"/>
  <path class="edge dash" d="M60 74.8L690 74.8"/>
  <text class="t2" x="375" y="67.8" text-anchor="middle">threshold 8</text>
  <text class="t2" x="113.55" y="108.96">σ = 0.1 s</text>
  <text class="t2" x="141.9" y="209">σ = 0.5 s</text>
  <text class="t2" x="209.625" y="133.36">σ = 0.1 s + 3 s pause</text>
  <text class="t2" x="469.5" y="157.76">exponential (Cassandra)</text>
</svg>
<figcaption>Four detectors watching the same 1 s heartbeat. Under the normal model a threshold of 8 convicts after 1.56 s if the link is steady (σ = 0.1 s) and after 3.8 s if it is jittery (σ = 0.5 s). A 3 s pause allowance shifts the curve right without flattening it. Cassandra’s exponential model waits 18.4 s.</figcaption>
</figure>

### Worked Example

Heartbeats have arrived every $\mu = 1.0$ s with $\sigma = 0.1$ s, and the last one arrived at $t = 0$. Under the normal model:

| $t_{\Delta}$ | $z = (t_{\Delta} - \mu)/\sigma$ | $P_{\mathrm{later}}$ | $\varphi$ | Interpretation |
|:---:|:---:|:---:|:---:|---|
| 1.0 s | 0 | 0.5 | 0.30 | Normal; no suspicion |
| 1.3 s | 3 | $1.35 \times 10^{-3}$ | 2.87 | A threshold of 3 is about to fire |
| 1.5 s | 5 | $2.9 \times 10^{-7}$ | 6.54 | Strong evidence |
| 1.56 s | 5.6 | $1.1 \times 10^{-8}$ | 7.97 | A threshold of 8 fires here |

The same silence under Cassandra's exponential model gives $\varphi \approx 0.65$ at 1.5 s. The choice of distribution matters as much as the threshold. A very small $\sigma$ also makes the normal model too eager, which is why implementations set a minimum standard deviation.

```python
import math
from collections import deque

class PhiAccrualDetector:
    """Phi-accrual failure detector, normal-distribution variant."""
    def __init__(self, window_size=1000, min_std=0.1,
                 acceptable_pause=0.0, first_interval=1.0):
        # Seed with a plausible interval so a cold start doesn't over-suspect.
        self.intervals = deque([first_interval, first_interval], maxlen=window_size)
        self.min_std = min_std
        self.acceptable_pause = acceptable_pause
        self.last_ts = None

    def heartbeat(self, now):
        if self.last_ts is not None:
            self.intervals.append(now - self.last_ts)
        self.last_ts = now

    def phi(self, now):
        if self.last_ts is None:
            return 0.0
        n = len(self.intervals)
        mean = sum(self.intervals) / n
        std = max(math.sqrt(sum((x - mean) ** 2 for x in self.intervals) / n),
                  self.min_std)
        z = (now - self.last_ts - (mean + self.acceptable_pause)) / std
        p_later = 0.5 * math.erfc(z / math.sqrt(2.0))   # upper normal tail, stable for large z
        return -math.log10(max(p_later, 1e-300))

    def is_suspected(self, now, threshold=8.0):
        return self.phi(now) >= threshold
```

Adaptivity is the main advantage over a fixed timeout. When a WAN link gets slower and more jittery, $\sigma$ grows and the implied timeout grows with it, which avoids the burst of false positives a fixed threshold would produce. The drawback is that adaptation works both ways: a node that is getting steadily slower teaches the detector to tolerate it, which is how gray failures slip through.

## Gossip Protocols

Failure detection answers "is node X alive?" **Membership** answers "who is in the cluster, and in what state?" With hundreds or thousands of nodes, all-to-all heartbeating costs $O(N^2)$ messages per interval. **Gossip** (epidemic) protocols spread information the way a rumour spreads: in each round, every node exchanges state with a few randomly chosen peers. No single node coordinates, yet the whole cluster converges.

### Epidemic Spreading

The analysis borrows from epidemiology. A node is *susceptible* if it has not yet heard an update and *infected* if it has heard it and is spreading it. If each infected node contacts $b$ random peers per round, the expected number of informed nodes follows logistic growth:

$$
i_{r+1} \approx i_{r} + b \, i_{r} \, \frac{N - i_{r}}{N}
$$

Growth is slow at first, very fast in the middle, and slows again as almost everyone has heard. With one push per node per round, the number of rounds needed to inform everyone is $\log_2 N + \ln N + O(1)$ with high probability (Pittel, 1987). For $N = 10{,}000$ that is about 23 rounds. **Push-pull** gossip finishes in $\log_3 N + O(\log \log N)$ rounds (Karp, Schindelhauer, Shenker and Vöcking, 2000). Either way, latency grows **logarithmically** while each node's load stays **constant**. This is why gossip is used for membership in large clusters.

{% include lab.html id="gossip" title="How a rumour spreads" caption="Each round every node contacts random peers. Compare push with pull: push races ahead at first and then wastes messages on nodes that already know, pull is slow to start and quick to finish, and push-pull gets both. Raise the loss to 50% and the spread still succeeds, only later. Click any node to start a rumour there." %}

The two terms in $\log_2 N + \ln N$ are visible in the lab. The first is the doubling phase. The second is the tail, in which every remaining node has to wait until somebody happens to pick it, and that costs most of the same again. For $N = 1024$ the formula gives $10 + 6.9 = 16.9$ rounds and a simulation averages 18.

### Gossip Styles

| Style | Mechanism | Trade-off |
|-------|-----------|-----------|
| **Push** | An informed node sends the update to a random peer | Fast early; wasteful late, because most targets already know |
| **Pull** | A node asks a random peer for anything new | Slow early; fast late, because it reaches stragglers |
| **Push-pull** | Both directions in one exchange | Best overall, and the usual choice in production |

### Rumour Mongering and Anti-Entropy

Demers et al. (1987) described two complementary modes:

- **Rumour mongering** spreads a *delta*, such as "node 7 joined" or "node 3 is suspected." Each node forwards a new rumour for a limited number of rounds and then drops it. Bandwidth is low, but a rumour dropped too early can miss a few nodes.
- **Anti-entropy** periodically compares *full state* (or a digest of it) with a random peer and repairs the differences. It is slower and heavier, but it guarantees eventual convergence even when rumours are lost. It is the safety net under rumour mongering.

```python
import random

class GossipNode:
    """Push-pull anti-entropy over a versioned key-value map.

    Each key must have a single writer (in a membership table, the node it
    describes). Two writers could issue the same version and never converge.
    """
    def __init__(self, node_id):
        self.node_id = node_id
        self.peers = []                           # other GossipNode objects
        self.state = {}                           # key -> (value, version)

    def update(self, key, value):
        _, ver = self.state.get(key, (None, 0))
        self.state[key] = (value, ver + 1)

    def digest(self):
        return {k: ver for k, (_, ver) in self.state.items()}   # cheap summary

    def newer_than(self, digest):
        return {k: (v, ver) for k, (v, ver) in self.state.items()
                if ver > digest.get(k, 0)}

    def merge(self, entries):
        for k, (v, ver) in entries.items():
            if ver > self.state.get(k, (None, 0))[1]:
                self.state[k] = (v, ver)

    def gossip_round(self):
        if not self.peers:
            return
        peer = random.choice(self.peers)
        # 1. send my digest; peer returns what I'm missing (pull)
        self.merge(peer.newer_than(self.digest()))
        # 2. send what the peer is missing (push)
        peer.merge(self.newer_than(peer.digest()))
```

## Anti-Entropy and Merkle Trees

Exchanging full state works for a small membership table, but not for replicas holding millions of keys, as in Dynamo-style stores such as Cassandra and Riak. Two replicas are usually *almost* identical, and the task is to find the few keys that differ without transferring everything. **Merkle trees** (hash trees) find the differences in a number of comparisons proportional to the number of differences multiplied by the tree depth.

### Structure

- **Leaves** hash one fixed partition of the key space, such as a token range or hash bucket.
- **Internal nodes** hash the concatenation of their children's hashes.
- The **root** is a single fingerprint for the whole dataset.

$$
h_{\mathrm{parent}} = H\bigl(h_{\mathrm{left}} \,\|\, h_{\mathrm{right}}\bigr)
$$

Here $H$ is a collision-resistant hash function and $\|$ denotes concatenation. Leaves must cover **fixed key ranges** agreed by both replicas. If leaves were simply "the i-th key in sorted order," one inserted key would shift every later leaf and make the whole tree look different.

<figure class="fig">
<svg viewBox="0 0 720 300" role="img" aria-label="A Merkle tree over eight key ranges. One range differs, so only the four hashes on the path from the root to it differ.">
  <path class="edge" d="M360 49L190 85"/>
  <path class="s2" d="M360 49L530 85"/>
  <path class="edge" d="M190 115L105 151"/>
  <path class="edge" d="M190 115L275 151"/>
  <path class="s2" d="M530 115L445 151"/>
  <path class="edge" d="M530 115L615 151"/>
  <path class="edge" d="M105 181L62 217"/>
  <path class="edge" d="M105 181L148 217"/>
  <path class="edge" d="M275 181L232 217"/>
  <path class="edge" d="M275 181L318 217"/>
  <path class="edge" d="M445 181L402 217"/>
  <path class="s2" d="M445 181L488 217"/>
  <path class="edge" d="M615 181L572 217"/>
  <path class="edge" d="M615 181L658 217"/>
  <rect class="w2" x="320" y="19" width="80" height="30" rx="4"/>
  <text class="t2" x="360" y="39" text-anchor="middle">root ≠</text>
  <rect class="w3" x="154" y="85" width="72" height="30" rx="4"/>
  <text class="t2" x="190" y="105" text-anchor="middle">hash =</text>
  <rect class="w2" x="494" y="85" width="72" height="30" rx="4"/>
  <text class="t2" x="530" y="105" text-anchor="middle">hash ≠</text>
  <rect class="box" x="73" y="151" width="64" height="30" rx="4"/>
  <text class="t2" x="105" y="171" text-anchor="middle">hash</text>
  <rect class="box" x="243" y="151" width="64" height="30" rx="4"/>
  <text class="t2" x="275" y="171" text-anchor="middle">hash</text>
  <rect class="w2" x="413" y="151" width="64" height="30" rx="4"/>
  <text class="t2" x="445" y="171" text-anchor="middle">hash ≠</text>
  <rect class="w3" x="583" y="151" width="64" height="30" rx="4"/>
  <text class="t2" x="615" y="171" text-anchor="middle">hash =</text>
  <rect class="box" x="32" y="217" width="60" height="30" rx="4"/>
  <text class="t2" x="62" y="237" text-anchor="middle">range 0</text>
  <rect class="box" x="118" y="217" width="60" height="30" rx="4"/>
  <text class="t2" x="148" y="237" text-anchor="middle">range 1</text>
  <rect class="box" x="202" y="217" width="60" height="30" rx="4"/>
  <text class="t2" x="232" y="237" text-anchor="middle">range 2</text>
  <rect class="box" x="288" y="217" width="60" height="30" rx="4"/>
  <text class="t2" x="318" y="237" text-anchor="middle">range 3</text>
  <rect class="w3" x="372" y="217" width="60" height="30" rx="4"/>
  <text class="t2" x="402" y="237" text-anchor="middle">range 4 =</text>
  <rect class="w2" x="458" y="217" width="60" height="30" rx="4"/>
  <text class="t2" x="488" y="237" text-anchor="middle">range 5 ≠</text>
  <rect class="box" x="542" y="217" width="60" height="30" rx="4"/>
  <text class="t2" x="572" y="237" text-anchor="middle">range 6</text>
  <rect class="box" x="628" y="217" width="60" height="30" rx="4"/>
  <text class="t2" x="658" y="237" text-anchor="middle">range 7</text>
  <text class="t2" x="488" y="266" text-anchor="middle">stream only these keys</text>
  <text class="t2" x="10" y="290">≠ differs: descend</text>
  <text class="t2" x="150" y="290">= matches: skip the subtree</text>
  <text class="t2" x="340" y="290">grey: never compared</text>
</svg>
<figcaption>Comparing two replicas that differ in one of eight ranges. Seven hash comparisons locate it. With a million ranges the same search takes 41 (the root plus two per level), against a million for a flat list of hashes.</figcaption>
</figure>

### Reconciliation Walk

1. Exchange **root** hashes. If they match, the replicas are identical and nothing needs to be transferred.
2. If they differ, compare the children and descend only into subtrees whose hashes differ.
3. At the differing **leaves**, transfer the keys in those ranges.

Locating $d$ differing leaves in a tree of depth $\log L$ costs $O(d \log L)$ hash comparisons, far less than streaming every key. Cassandra's `nodetool repair` works this way: each replica builds a Merkle tree over a token range in a validation compaction, the trees are compared, and only mismatched ranges are streamed. Leaf granularity is a trade-off. Coarse leaves mean small trees but *overstreaming*, because a single differing key forces its whole range to be resent.

```python
import hashlib

def H(b: bytes) -> bytes:
    return hashlib.sha256(b).digest()

class MerkleTree:
    """Merkle tree over 2**depth fixed hash buckets of the key space."""
    def __init__(self, kv: dict, depth: int = 10):
        self.depth = depth
        n = 1 << depth
        buckets = [[] for _ in range(n)]
        for k, v in kv.items():
            buckets[int.from_bytes(H(k.encode())[:8], "big") % n].append((k, v))
        leaves = [H(b"".join(H(f"{k}={v}".encode()) for k, v in sorted(b)))
                  for b in buckets]
        self.levels = [leaves]
        while len(self.levels[-1]) > 1:
            prev = self.levels[-1]
            self.levels.append([H(prev[i] + prev[i + 1]) for i in range(0, len(prev), 2)])

    @property
    def root(self) -> bytes:
        return self.levels[-1][0]

def differing_buckets(a: MerkleTree, b: MerkleTree) -> list[int]:
    """Bucket indices whose contents differ; prunes every matching subtree."""
    assert a.depth == b.depth
    out = []
    def walk(level, idx):
        if a.levels[level][idx] == b.levels[level][idx]:
            return                                  # whole subtree identical
        if level == 0:
            out.append(idx)
            return
        walk(level - 1, 2 * idx)
        walk(level - 1, 2 * idx + 1)
    walk(a.depth, 0)
    return out
```

## SWIM

**SWIM** (Scalable Weakly-consistent Infection-style process group Membership; Das, Gupta and Motivala, 2002) combines failure detection and gossip in one protocol. HashiCorp's `memberlist` library implements it, and that library underlies Serf, Consul, Nomad, and the memberlist key-value store used by Grafana Loki, Mimir and Tempo. All-to-all heartbeating costs $O(N^2)$ messages in total. SWIM keeps the **per-node** load **constant** (so the total is $O(N)$), and its expected detection time does not depend on cluster size.

SWIM separates two components:

1. **Failure detection** by randomized direct and indirect probing.
2. **Dissemination** of membership changes, *piggybacked* on the probe messages, so it adds no extra traffic.

### The Probe Protocol

In every protocol period $T$, each member $M_i$ runs one round:

1. $M_i$ picks a member $M_j$ and sends it `PING`.
2. If $M_j$ answers with `ACK` before the timeout, it is alive and the round ends.
3. Otherwise $M_i$ asks $k$ other members to probe $M_j$ on its behalf with `PING-REQ`. Each of them pings $M_j$ and relays any `ACK` back.
4. If no `ACK` arrives by the end of the period, $M_i$ marks $M_j$ **suspect**.

Indirect probing separates "$M_j$ is dead" from "the path between $M_i$ and $M_j$ is congested." If any of the $k$ helpers reaches $M_j$, the false positive is avoided.

```mermaid
sequenceDiagram
    participant Mi as M_i (prober)
    participant Mj as M_j (target)
    participant Mk as k helpers
    Mi->>Mj: PING
    Note over Mi,Mj: no ACK within timeout
    Mi->>Mk: PING-REQ(M_j)
    Mk->>Mj: PING
    Mj-->>Mk: ACK (if alive)
    Mk-->>Mi: ACK relayed
    Note over Mi: no ACK by end of period: mark M_j SUSPECT
```

### Suspicion and Incarnation Numbers

Declaring a node dead after one failed round causes false positives whenever a node has a brief hiccup. The full protocol (called SWIM+Inf.+Susp. in the paper, and the form always used in practice) adds a **suspicion** stage:

- A failed probe marks the target **suspect**, and the suspicion is gossiped.
- A live node that hears it is suspected increments its **incarnation number** and gossips `alive` with the new number. This refutes the suspicion across the cluster.
- If no refutation arrives before the suspicion timeout, the node is declared **dead**, and that is gossiped too.

Only a node can increment its own incarnation number. Conflicting rumours are resolved by fixed precedence rules:

| Incoming message about node X | Overrides the local view if |
|-------------------------------|-----------------------------|
| `alive(X, i)` | local is `alive(X, j)` or `suspect(X, j)` with $i > j$ |
| `suspect(X, i)` | local is `suspect(X, j)` with $i > j$, or `alive(X, j)` with $i \ge j$ |
| `dead(X, i)` | always, since dead is final; X must rejoin with a new identity or incarnation |

```mermaid
stateDiagram-v2
    [*] --> Alive: join
    Alive --> Suspect: probe + indirect probes fail
    Suspect --> Alive: refutation with higher incarnation
    Suspect --> Dead: suspicion timeout
    Dead --> [*]
```

```python
RANK = {"alive": 0, "suspect": 1, "dead": 2}

def should_apply(local, incoming):
    """SWIM precedence: local/incoming are (state, incarnation) or None."""
    if local is None:
        return True
    (ls, li), (s, i) = local, incoming
    if ls == "dead":
        return False                      # final here; memberlist lets a newer "alive" revive it
    if s == "dead":
        return True
    if s == "alive":
        return i > li                     # only a newer incarnation clears suspicion
    # s == "suspect"
    return i > li or (i == li and ls == "alive")
```

### Dissemination and Target Selection

- **Piggybacking.** Membership updates (`join`, `suspect`, `alive`, `dead`) travel inside `PING`, `ACK` and `PING-REQ` messages. Each update is retransmitted about $\lambda \log N$ times, the epidemic bound from above, with the newest updates sent first.
- **Round-robin targets.** Picking a uniformly random target each period gives an expected first detection after $e/(e-1) \approx 1.58$ periods, but no worst-case bound. SWIM instead walks a randomly shuffled member list, which guarantees that every failed member is probed within $2N - 1$ periods.
- **Constant load.** Each period a node sends one `PING` and at most $k$ `PING-REQ`s, regardless of $N$.

### Lifeguard

SWIM assumes that the node doing the probing is healthy. In practice a prober that is itself overloaded, for example CPU-starved or with a backed-up network queue, misses `ACK`s and falsely accuses healthy peers. **Lifeguard** (Dadgar, Phillips and Currey, HashiCorp, 2018) adds *local health awareness* and is enabled in `memberlist` by default:

| Extension | Mechanism |
|-----------|-----------|
| **Local Health Multiplier (LHM)** | A saturating counter that rises when the node's own probes fail, when it gets no NACK from helpers, or when it has to refute suspicion of itself. It scales the node's probe interval and timeout, so an unhealthy node slows down instead of accusing others. |
| **Local Health Aware Suspicion** | The suspicion timeout starts long and shrinks logarithmically as *independent* members confirm the suspicion. A single possibly-sick accuser cannot convict quickly. |
| **Buddy System** | A prober tells a suspected target directly in its `PING` that it is suspected, so the target can refute immediately rather than waiting for gossip to reach it. |

In the paper's controlled tests, with a suspicion timeout tuned to match plain SWIM's median detection time, false positives fell by more than 50x and the 99th-percentile detection time rose by under 10%.

## Failure Detection in Production

| System | Mechanism | Defaults and notes |
|--------|-----------|--------------------|
| **Raft (etcd, Consul, KRaft)** | Leader heartbeats; a follower whose randomized election timeout expires starts an election | etcd: 100 ms heartbeat, 1000 ms election timeout. PreVote and CheckQuorum limit disruption from nodes on the wrong side of a partition. See [Raft](consensus-and-coordination.html#raft). |
| **Kubernetes nodes** | The kubelet renews a `Lease` object in `kube-node-lease` (every 10 s); the node lifecycle controller marks the node `NotReady` after `node-monitor-grace-period` | The grace period default rose from 40 s to 50 s in v1.32. Pods are then evicted through taint-based eviction (`not-ready`/`unreachable` taints, 300 s default toleration). |
| **Kubernetes pods** | Pull probes: liveness (restart), readiness (remove from endpoints), startup (delay the other two) | A liveness probe that checks dependencies can cause cascading restarts. Keep it local. See [Health Checks](resilience-patterns.html#health-checks). |
| **Cassandra** | Gossip every second with heartbeat versions, plus exponential phi-accrual | `phi_convict_threshold` defaults to 8. In Cassandra 6.0 (not yet generally available in December 2026), topology and schema move from gossip to Transactional Cluster Metadata, a linearized log, while gossip remains for liveness. |
| **Akka / Apache Pekko Cluster** | Normal-model phi-accrual with heartbeats sent to a subset of neighbours; gossip for membership | Threshold 8, plus `acceptable-heartbeat-pause` for GC. |
| **Consul, Nomad, Serf** | SWIM + Lifeguard via `memberlist` | Separate LAN and WAN gossip pools with different timing profiles. |
| **Redis Cluster** | Each node pings peers over the cluster bus; a peer silent past `cluster-node-timeout` is flagged `PFAIL` locally | `PFAIL` becomes `FAIL` once a majority of primaries report it. A replica of the failed primary is then promoted. |

### Acting on a Suspicion Safely

A suspicion can always be wrong. Whatever the system does next, such as promoting a replica, reassigning a lock, or rescheduling a pod, has to be safe even if the "dead" node is still running:

- **Leases** mean a node's authority expires on its own. A node that cannot renew its lease stops acting before anyone else takes over, provided clock drift is bounded.
- **Fencing tokens** are monotonically increasing epochs, such as a Raft term or a lock version, checked by the *resource*. The resource rejects writes from a deposed holder even if that holder has just woken from a long GC pause. See [Distributed Locks](resilience-patterns.html#distributed-locks).
- **STONITH** ("shoot the other node in the head") powers off or isolates a suspected node through an out-of-band channel before failing over, as in Pacemaker clusters.
- **Quorum-based decisions** mean no single observer's opinion is enough. Redis's `PFAIL`-to-`FAIL` promotion, Lifeguard's independent confirmations, and Raft's majority votes all apply this principle.

A membership view is an input to consensus, not a replacement for it. Protocols like [Raft and Paxos](consensus-and-coordination.html) use timeouts only for liveness, and their safety never depends on a failure detector being right.

## See also

- [Consensus & Coordination](consensus-and-coordination.html): FLP, quorums, and how Raft uses timeouts only for liveness
- [Resilience Patterns](resilience-patterns.html): health checks, circuit breakers, distributed locks and fencing
- [Service Discovery](service-discovery.html): turning a membership view into routable endpoints
- [Distributed Systems Theory](../advanced/distributed-systems-theory/#failure-detectors): formal detector classes and reductions

### References

- Demers et al., *Epidemic Algorithms for Replicated Database Maintenance* (1987)
- Pittel, *On Spreading a Rumor* (1987)
- Chandra, Toueg, *Unreliable Failure Detectors for Reliable Distributed Systems* (1996)
- Karp, Schindelhauer, Shenker, Vöcking, *Randomized Rumor Spreading* (2000)
- Chen, Toueg, Aguilera, *On the Quality of Service of Failure Detectors* (2002)
- Das, Gupta, Motivala, *SWIM: Scalable Weakly-consistent Infection-style Process Group Membership Protocol* (2002)
- Hayashibara, Défago, Yared, Katayama, *The φ Accrual Failure Detector* (2004)
- Huang et al., *Gray Failure: The Achilles' Heel of Cloud-Scale Systems* (HotOS 2017)
- Gunawi et al., *Fail-Slow at Scale: Evidence of Hardware Performance Faults in Large Production Systems* (FAST 2018)
- Dadgar, Phillips, Currey, *Lifeguard: Local Health Awareness for More Accurate Failure Detection* (2018)
