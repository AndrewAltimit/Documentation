---
layout: docs
title: Distributed Systems
description: "Why computers that cooperate over a network behave so differently from one computer, and which page covers each part of the problem."
---

A **distributed system** is a set of independent computers that cooperate over a network and present themselves as one service. Every replicated database, message broker, container orchestrator and microservice architecture is one. This page explains the single difficulty from which the others follow, summarises the results that limit every design, and points to the page that treats each subject properly. It assumes networking basics and some programming, nothing more.

## Why Distributed Systems Are Hard

Call a function and it returns, throws, or takes the whole process down with it. Send a request to another machine and there is a fourth outcome: nothing comes back, and you do not know why.

<figure class="fig fig--wide">
<svg viewBox="0 0 760 372" role="img" aria-label="Four space-time diagrams between a client and a server. The request is lost; the server crashes; the reply is lost; the server is slow. In all four the client sees only a timeout.">
  <text class="th" x="101" y="20" text-anchor="middle">Request lost</text>
  <text class="t2" x="46" y="44" text-anchor="middle">client</text>
  <text class="t2" x="156" y="44" text-anchor="middle">server</text>
  <path class="edge" d="M46 52L46 290"/>
  <path class="edge" d="M156 52L156 290"/>
  <rect class="w4" x="40" y="70" width="12" height="180" rx="2"/>
  <path class="s1" d="M46 70L104 98"/>
  <path class="s2" d="M104 95L116 107M104 107L116 95"/>
  <text class="t2" x="56" y="247">timeout</text>
  <text class="th" x="101" y="322" text-anchor="middle">no</text>
  <text class="th" x="287" y="20" text-anchor="middle">Server crashed</text>
  <text class="t2" x="232" y="44" text-anchor="middle">client</text>
  <text class="t2" x="342" y="44" text-anchor="middle">server</text>
  <path class="edge" d="M232 52L232 290"/>
  <path class="edge" d="M342 52L342 136"/>
  <rect class="w4" x="226" y="70" width="12" height="180" rx="2"/>
  <path class="s1" d="M232 70L336.817 112.88"/>
  <path class="f1" d="M342.0 115.0L336.5 109.2L334.0 115.3Z"/>
  <rect class="w3" x="335" y="115" width="14" height="20" rx="2"/>
  <path class="s2" d="M336 138L348 150M336 150L348 138"/>
  <path class="edge dash" d="M342 154L342 290"/>
  <text class="t2" x="242" y="247">timeout</text>
  <text class="th" x="287" y="322" text-anchor="middle">partly, perhaps</text>
  <text class="th" x="473" y="20" text-anchor="middle">Reply lost</text>
  <text class="t2" x="418" y="44" text-anchor="middle">client</text>
  <text class="t2" x="528" y="44" text-anchor="middle">server</text>
  <path class="edge" d="M418 52L418 290"/>
  <path class="edge" d="M528 52L528 290"/>
  <rect class="w4" x="412" y="70" width="12" height="180" rx="2"/>
  <path class="s1" d="M418 70L522.817 112.88"/>
  <path class="f1" d="M528.0 115.0L522.5 109.2L520.0 115.3Z"/>
  <rect class="w3" x="521" y="115" width="14" height="40" rx="2"/>
  <path class="s3" d="M528 155L480 182"/>
  <path class="s2" d="M468 179L480 191M468 191L480 179"/>
  <text class="t2" x="428" y="247">timeout</text>
  <text class="th" x="473" y="322" text-anchor="middle">yes</text>
  <text class="th" x="659" y="20" text-anchor="middle">Server slow</text>
  <text class="t2" x="604" y="44" text-anchor="middle">client</text>
  <text class="t2" x="714" y="44" text-anchor="middle">server</text>
  <path class="edge" d="M604 52L604 290"/>
  <path class="edge" d="M714 52L714 290"/>
  <rect class="w4" x="598" y="70" width="12" height="180" rx="2"/>
  <path class="s1" d="M604 70L708.817 112.88"/>
  <path class="f1" d="M714.0 115.0L708.5 109.2L706.0 115.3Z"/>
  <path class="edge dash" d="M714 115L714 200"/>
  <rect class="w3" x="707" y="205" width="14" height="40" rx="2"/>
  <path class="s3" d="M714 245L609.308 280.215"/>
  <path class="f3" d="M604.0 282.0L612.0 282.8L609.9 276.6Z"/>
  <text class="t2" x="614" y="247">timeout</text>
  <text class="th" x="659" y="322" text-anchor="middle">not yet, but it will be</text>
  <path class="grid" d="M16 300L744 300"/>
  <text class="t2" x="380" y="348" text-anchor="middle">Was the work done?</text>
</svg>
<figcaption>Time runs downwards. The yellow bar is the client waiting; the green box is the server doing the work. The client sees the same thing each time, silence until its timeout, yet the right next step differs. That is why retries need idempotent operations.</figcaption>
</figure>

Three physical facts produce this, and no amount of engineering removes them:

1. **The network is asynchronous and unreliable.** Messages can be delayed, reordered, duplicated or lost, with no upper bound on the delay. Waiting longer never settles whether a silent node is slow, crashed or cut off.
2. **Failures are partial.** Some components fail while others keep running, and the survivors hold incomplete and possibly contradictory views of who is alive.
3. **There is no global clock.** Each node's clock drifts, so wall-clock timestamps cannot reliably order events on different machines. Order has to be constructed, with logical clocks, a leader, or consensus.

Most datacentre systems assume **crash faults**: a node stops, but never lies. Tolerating **Byzantine** faults, where a node may do anything at all, costs more replicas and more messages, and is used mainly by blockchains and some safety-critical avionics.

### The eight fallacies

The **fallacies of distributed computing** (Peter Deutsch and colleagues at Sun, 1990s) are assumptions that hold inside one machine and fail across a network. They remain a good review checklist:

| Fallacy | What happens instead | Typical damage |
|---------|---------|----------------|
| The network is reliable | Packets drop, links flap, partitions happen | Lost or doubled operations |
| Latency is zero | A round trip takes roughly 0.5 ms within a datacentre and 150 ms or more between distant continents | Chatty calls, N+1 queries |
| Bandwidth is infinite | Links saturate, and cross-region traffic is billed | Replication storms, surprise invoices |
| The network is secure | Traffic can be observed or forged | Plaintext traffic between services |
| Topology doesn't change | Instances and addresses churn all day | Hard-coded addresses; see [Service Discovery](service-discovery.html) |
| There is one administrator | Many teams, providers and policies | Uncoordinated configuration changes |
| Transport cost is zero | Serialisation, encryption and egress cost CPU and money | Services cut too fine |
| The network is homogeneous | Versions and protocols are mixed | Breakage halfway through a rolling deploy |

## Results Every Design Must Respect

### CAP and PACELC

While a partition is in progress, a replicated system can give linearizable answers or it can give an answer at every live node, but not both (**CAP**; conjectured by Brewer, proved by Gilbert and Lynch in 2002). A bank ledger built on etcd refuses writes on the minority side. A shopping cart built on Cassandra accepts them on both sides and reconciles later.

Partitions are rare, so the other half of the trade-off matters more often. **PACELC** (Abadi, 2012) adds it: *else*, when nothing is wrong, choose between latency and consistency. Coordinating with other replicas costs at least a round trip on every operation. [Consensus & Coordination](consensus-and-coordination.html#cap-and-pacelc) classifies real systems both ways.

### FLP impossibility

No deterministic protocol can guarantee consensus in a fully asynchronous system if even one process may crash (Fischer, Lynch and Paterson, 1985). Raft and Paxos respect the result by never deciding two different values, whatever the network does, and by promising to decide only once the network behaves for long enough. Proofs are in [Distributed Systems Theory](../advanced/distributed-systems-theory/).

### Consistency is a dial

Pick the weakest model the application tolerates, operation by operation:

| Model | What you may rely on | What it costs | Suits |
|-------|-----------|-------------------|-------------|
| **Linearizable** | Once a write has returned, everyone sees it | A quorum or leader round trip, and no availability on the minority side | Locks, uniqueness, balances |
| **Causal** | You never see an effect before its cause | Metadata on each message | Comments, collaborative editing |
| **Eventual** | Replicas agree once writes stop | Nothing on the write path; stale reads and conflicts for you to handle | Feeds, caches, DNS |

Between the last two sit the **session guarantees**, such as reading your own writes, which remove the anomalies one user would notice at little cost.

## Choosing a Path

```mermaid
flowchart LR
    C["Consensus and<br/>coordination"] --> R["Replication"]
    R --> F["Failure<br/>detection"]
    F --> CS["Client-side<br/>consistency"]
    C --> M["Microservices"]
    M --> SD["Service<br/>discovery"]
    M --> RP["Resilience"]
    SD --> O["Observability"]
    RP --> O
    O --> T["Testing<br/>and chaos"]
```

The upper branch is about keeping **data** correct across replicas, the lower one about composing **services** and keeping them running. Read the consensus page first in either case.

| If you are asking | Read |
|------|----------------|
| How do several machines agree on anything? | [Consensus & Coordination](consensus-and-coordination.html), with a Raft cluster you can partition |
| How many copies, who accepts writes, and what is lost on failover? | [Replication Strategies](replication-strategies.html) |
| Is that node dead? How does everyone find out? | [Failure Detection & Gossip](failure-detection.html) |
| What if the client is itself a replica, sometimes offline? | [Client-Side Consistency](client-side-consistency.html) |
| Where should service boundaries go, and how do services talk? | [Microservices](microservices-and-event-driven.html) |
| How does a caller find a healthy instance? | [Service Discovery](service-discovery.html) |
| How do I stop one failure from spreading? | [Resilience Patterns](resilience-patterns.html) |
| What happened to this request across twelve services? | [Observability in Practice](observability.html) |
| How do I know any of this works? | [Testing & Chaos](testing-distributed-systems.html) |

## Design Principles

- **Assume the timeout.** Every remote call needs a deadline, and every caller needs a plan for not knowing the outcome.
- **Make side effects idempotent.** Since an unanswered request may have been executed, retries must be harmless. This one habit removes most of the trouble in the figure above.
- **Choose consistency per operation, and write the choice down.** Uniqueness, money and leadership need linearizability. Most reads do not.
- **Keep state in few places.** Stateless services recover by restarting. Concentrate the difficult part in stores built for it.
- **Start with one process.** A modular monolith with clear internal boundaries has none of these problems and can be split later.

## See also

- [Distributed Systems Theory](../advanced/distributed-systems-theory/): system models, impossibility proofs, logical clocks
- [Event-Driven Architecture](../event-driven/): brokers, event sourcing, sagas and the outbox
- [Distributed Transactions](../technology/database-design/distributed-transactions.html): two-phase commit and its alternatives
- [Networking](../technology/networking/): the substrate all of this runs on

### Further reading

- Martin Kleppmann and Chris Riccomini, *Designing Data-Intensive Applications*, 2nd ed. (O'Reilly, 2026)
- Maarten van Steen and Andrew S. Tanenbaum, *Distributed Systems*, 4th ed. (free at [distributed-systems.net](https://www.distributed-systems.net/))
- DeCandia et al., [Dynamo: Amazon's Highly Available Key-value Store](https://www.allthingsdistributed.com/files/amazon-dynamo-sosp2007.pdf) (SOSP 2007)
- [MIT 6.5840: Distributed Systems](https://pdos.csail.mit.edu/6.824/), lectures and labs in which you build Raft
