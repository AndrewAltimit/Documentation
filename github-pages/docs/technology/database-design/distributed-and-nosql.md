---
layout: docs
title: "Database Design: Distributed & NoSQL Databases"
description: "How databases spread data over many machines: partitioning, consistent hashing, CAP and PACELC, consistency models, and how to choose a store."
permalink: /docs/technology/database-design/distributed-and-nosql.html
---

A database becomes distributed when one machine is no longer enough: too much data, too many writes, too far from its users, or too costly to lose. Two techniques do all the work. **Replication** keeps several copies of the same data. **Partitioning** (also called **sharding**) splits the data into disjoint pieces. This page explains partitioning, the consistency trade-offs that copies force on you, and how to choose a database. It hands over to three companion pages for the mechanisms:

| Page | Read it to learn |
|---|---|
| [Replication & Consensus](replication-and-consensus.html) | How copies stay in step, what replicas may show you, how a new leader takes over safely |
| [Distributed Transactions](distributed-transactions.html) | How one change commits on several machines, or how to live without that |
| [NoSQL Data Models](nosql-data-models.html) | How to shape data for document, key-value, wide-column, graph, time-series and vector stores |

> **Try not to need this page.** A single PostgreSQL or MySQL primary with replicas serves most products for their whole life. Distribution buys capacity and fault tolerance with network round trips, weaker guarantees and harder operations.
{: .key }

## Replication and Partitioning

| | Replication | Partitioning |
|---|---|---|
| Each node holds | The same data | Different data |
| Read capacity | Grows with replicas | Grows with partitions |
| Write capacity and storage | Unchanged: every copy takes every write | Grows with partitions |
| Losing one node | Another copy takes over | That part of the data is gone, unless it is also replicated |

Real systems combine them. The data is split into partitions, each partition has three (sometimes five) replicas, and replicas of different partitions share machines.

<figure class="fig">
<svg viewBox="0 0 720 300" role="img" aria-label="Six partitions with three replicas each, spread over six nodes in three zones. Every zone holds one replica of every partition, and each node leads one partition.">
  <rect class="box" x="10" y="30" width="226" height="222" rx="8"/><rect class="box" x="247" y="30" width="226" height="222" rx="8"/><rect class="box" x="484" y="30" width="226" height="222" rx="8"/>
  <text class="th" x="123" y="20" text-anchor="middle">Zone A</text><text class="th" x="360" y="20" text-anchor="middle">Zone B</text><text class="th" x="597" y="20" text-anchor="middle">Zone C</text>
  <text class="t2" x="66" y="52" text-anchor="middle">node 1</text><text class="t2" x="180" y="52" text-anchor="middle">node 2</text>
  <text class="t2" x="303" y="52" text-anchor="middle">node 3</text><text class="t2" x="417" y="52" text-anchor="middle">node 4</text>
  <text class="t2" x="540" y="52" text-anchor="middle">node 5</text><text class="t2" x="654" y="52" text-anchor="middle">node 6</text>
  <rect class="f1" x="20" y="62" width="92" height="52" rx="5"/><text class="inv th" x="66" y="93" text-anchor="middle">P1 leader</text>
  <rect class="w3" x="20" y="124" width="92" height="52" rx="5"/><text x="66" y="155" text-anchor="middle">P3</text>
  <rect class="w5" x="20" y="186" width="92" height="52" rx="5"/><text x="66" y="217" text-anchor="middle">P5</text>
  <rect class="f2" x="134" y="62" width="92" height="52" rx="5"/><text class="inv th" x="180" y="93" text-anchor="middle">P2 leader</text>
  <rect class="w4" x="134" y="124" width="92" height="52" rx="5"/><text x="180" y="155" text-anchor="middle">P4</text>
  <rect class="w6" x="134" y="186" width="92" height="52" rx="5"/><text x="180" y="217" text-anchor="middle">P6</text>
  <rect class="f3" x="257" y="62" width="92" height="52" rx="5"/><text class="inv th" x="303" y="93" text-anchor="middle">P3 leader</text>
  <rect class="w1" x="257" y="124" width="92" height="52" rx="5"/><text x="303" y="155" text-anchor="middle">P1</text>
  <rect class="w6" x="257" y="186" width="92" height="52" rx="5"/><text x="303" y="217" text-anchor="middle">P6</text>
  <rect class="f4" x="371" y="62" width="92" height="52" rx="5"/><text class="inv th" x="417" y="93" text-anchor="middle">P4 leader</text>
  <rect class="w2" x="371" y="124" width="92" height="52" rx="5"/><text x="417" y="155" text-anchor="middle">P2</text>
  <rect class="w5" x="371" y="186" width="92" height="52" rx="5"/><text x="417" y="217" text-anchor="middle">P5</text>
  <rect class="f5" x="494" y="62" width="92" height="52" rx="5"/><text class="inv th" x="540" y="93" text-anchor="middle">P5 leader</text>
  <rect class="w1" x="494" y="124" width="92" height="52" rx="5"/><text x="540" y="155" text-anchor="middle">P1</text>
  <rect class="w4" x="494" y="186" width="92" height="52" rx="5"/><text x="540" y="217" text-anchor="middle">P4</text>
  <rect class="f6" x="608" y="62" width="92" height="52" rx="5"/><text class="inv th" x="654" y="93" text-anchor="middle">P6 leader</text>
  <rect class="w2" x="608" y="124" width="92" height="52" rx="5"/><text x="654" y="155" text-anchor="middle">P2</text>
  <rect class="w3" x="608" y="186" width="92" height="52" rx="5"/><text x="654" y="217" text-anchor="middle">P3</text>
  <text x="360" y="280" text-anchor="middle">Six partitions, three replicas each: 18 replicas on 6 nodes</text>
</svg>
<figcaption>Losing all of zone A costs every partition one replica, so each still has two of three and keeps working. If node 1 alone fails, the replacement copies of P1, P3 and P5 can be read from four different machines, which makes recovery faster than rebuilding one full mirror. Leadership, and with it write load, is spread evenly.</figcaption>
</figure>

### Partitioning strategies

The partitioning function decides which partition owns a key. It fixes two properties at once: whether neighbouring keys stay together, and whether load spreads evenly. Those pull in opposite directions.

| Strategy | How keys map to partitions | Range scans | Weakness | Used by |
|---|---|---|---|---|
| **Range** | Contiguous key ranges, split when they grow too large | Cheap: neighbours share a partition | Ascending keys (timestamps, sequences) all hit the last range | Bigtable, HBase, Spanner, CockroachDB, TiDB |
| **Hash ranges or slots** | Hash the key, then divide the hash space into ranges or a fixed number of slots | Touch every partition | Order is lost | DynamoDB, YugabyteDB (default), Redis Cluster (16,384 slots), Citus, MongoDB hashed shard keys |
| **Token ring** | As above, but each server owns many random points on the hash space | Touch every partition | Balance depends on the number of tokens | Cassandra, ScyllaDB, Riak |
| **Directory** | A lookup table maps each key or tenant to a partition | Depends on placement | The directory must be fast and always available | Vitess lookup vindexes, many multi-tenant systems |

Compound keys give you both properties. Cassandra and DynamoDB hash the first part of the key to choose a partition and sort by the second part inside it. "One sensor's readings for today" is then a sequential read of one partition, while different sensors spread out.

### Adding a server

The obvious scheme, `hash(key) mod N`, spreads keys evenly and fails the day $N$ changes. A key stays put only if its hash gives the same remainder for both sizes. Going from 4 servers to 5, that happens for 4 of every 20 hash values, so **80% of the data has to move**. In general, a step from $N$ to $N+1$ moves $N/(N+1)$ of the keys, when the ideal is $1/(N+1)$.

The cure is to make the assignment depend on fixed positions instead of on $N$. In **consistent hashing**, servers and keys are hashed onto the same ring, and a key belongs to the next server clockwise. A new server takes over the arc just before it and nothing else changes. With one position per server the arcs are very uneven, so each server takes many positions (**virtual nodes** or **tokens**). Pre-splitting the hash space into many more slots than servers, and moving whole slots, achieves the same thing with a simpler lookup.

<figure class="fig">
<svg viewBox="0 0 720 280" role="img" aria-label="Twenty hash values and the server that owns each. With modulo placement, adding a fifth server changes the owner of 16 of the 20. With fixed slots, only 4 of the 20 change owner.">
  <text x="132" y="28">hash(key) mod N: 16 of 20 hash values change server</text>
  <text class="th" x="8" y="58">4 servers</text><text class="t2" x="8" y="74">hash mod 4</text>
  <rect class="w1" x="132" y="44" width="28" height="34"/><text x="146" y="66" text-anchor="middle">1</text>
  <rect class="w1" x="161" y="44" width="28" height="34"/><text x="175" y="66" text-anchor="middle">2</text>
  <rect class="w1" x="190" y="44" width="28" height="34"/><text x="204" y="66" text-anchor="middle">3</text>
  <rect class="w1" x="219" y="44" width="28" height="34"/><text x="233" y="66" text-anchor="middle">4</text>
  <rect class="w1" x="248" y="44" width="28" height="34"/><text x="262" y="66" text-anchor="middle">1</text>
  <rect class="w1" x="277" y="44" width="28" height="34"/><text x="291" y="66" text-anchor="middle">2</text>
  <rect class="w1" x="306" y="44" width="28" height="34"/><text x="320" y="66" text-anchor="middle">3</text>
  <rect class="w1" x="335" y="44" width="28" height="34"/><text x="349" y="66" text-anchor="middle">4</text>
  <rect class="w1" x="364" y="44" width="28" height="34"/><text x="378" y="66" text-anchor="middle">1</text>
  <rect class="w1" x="393" y="44" width="28" height="34"/><text x="407" y="66" text-anchor="middle">2</text>
  <rect class="w1" x="422" y="44" width="28" height="34"/><text x="436" y="66" text-anchor="middle">3</text>
  <rect class="w1" x="451" y="44" width="28" height="34"/><text x="465" y="66" text-anchor="middle">4</text>
  <rect class="w1" x="480" y="44" width="28" height="34"/><text x="494" y="66" text-anchor="middle">1</text>
  <rect class="w1" x="509" y="44" width="28" height="34"/><text x="523" y="66" text-anchor="middle">2</text>
  <rect class="w1" x="538" y="44" width="28" height="34"/><text x="552" y="66" text-anchor="middle">3</text>
  <rect class="w1" x="567" y="44" width="28" height="34"/><text x="581" y="66" text-anchor="middle">4</text>
  <rect class="w1" x="596" y="44" width="28" height="34"/><text x="610" y="66" text-anchor="middle">1</text>
  <rect class="w1" x="625" y="44" width="28" height="34"/><text x="639" y="66" text-anchor="middle">2</text>
  <rect class="w1" x="654" y="44" width="28" height="34"/><text x="668" y="66" text-anchor="middle">3</text>
  <rect class="w1" x="683" y="44" width="28" height="34"/><text x="697" y="66" text-anchor="middle">4</text>
  <text class="th" x="8" y="102">5 servers</text><text class="t2" x="8" y="118">hash mod 5</text>
  <rect class="w1" x="132" y="88" width="28" height="34"/><text x="146" y="110" text-anchor="middle">1</text>
  <rect class="w1" x="161" y="88" width="28" height="34"/><text x="175" y="110" text-anchor="middle">2</text>
  <rect class="w1" x="190" y="88" width="28" height="34"/><text x="204" y="110" text-anchor="middle">3</text>
  <rect class="w1" x="219" y="88" width="28" height="34"/><text x="233" y="110" text-anchor="middle">4</text>
  <rect class="w2" x="248" y="88" width="28" height="34"/><text x="262" y="110" text-anchor="middle">5</text>
  <rect class="w2" x="277" y="88" width="28" height="34"/><text x="291" y="110" text-anchor="middle">1</text>
  <rect class="w2" x="306" y="88" width="28" height="34"/><text x="320" y="110" text-anchor="middle">2</text>
  <rect class="w2" x="335" y="88" width="28" height="34"/><text x="349" y="110" text-anchor="middle">3</text>
  <rect class="w2" x="364" y="88" width="28" height="34"/><text x="378" y="110" text-anchor="middle">4</text>
  <rect class="w2" x="393" y="88" width="28" height="34"/><text x="407" y="110" text-anchor="middle">5</text>
  <rect class="w2" x="422" y="88" width="28" height="34"/><text x="436" y="110" text-anchor="middle">1</text>
  <rect class="w2" x="451" y="88" width="28" height="34"/><text x="465" y="110" text-anchor="middle">2</text>
  <rect class="w2" x="480" y="88" width="28" height="34"/><text x="494" y="110" text-anchor="middle">3</text>
  <rect class="w2" x="509" y="88" width="28" height="34"/><text x="523" y="110" text-anchor="middle">4</text>
  <rect class="w2" x="538" y="88" width="28" height="34"/><text x="552" y="110" text-anchor="middle">5</text>
  <rect class="w2" x="567" y="88" width="28" height="34"/><text x="581" y="110" text-anchor="middle">1</text>
  <rect class="w2" x="596" y="88" width="28" height="34"/><text x="610" y="110" text-anchor="middle">2</text>
  <rect class="w2" x="625" y="88" width="28" height="34"/><text x="639" y="110" text-anchor="middle">3</text>
  <rect class="w2" x="654" y="88" width="28" height="34"/><text x="668" y="110" text-anchor="middle">4</text>
  <rect class="w2" x="683" y="88" width="28" height="34"/><text x="697" y="110" text-anchor="middle">5</text>
  <text x="132" y="176">Fixed slots, reassigned one by one: 4 of 20 change server</text>
  <text class="th" x="8" y="206">4 servers</text><text class="t2" x="8" y="222">20 fixed slots</text>
  <rect class="w1" x="132" y="192" width="28" height="34"/><text x="146" y="214" text-anchor="middle">1</text>
  <rect class="w1" x="161" y="192" width="28" height="34"/><text x="175" y="214" text-anchor="middle">1</text>
  <rect class="w1" x="190" y="192" width="28" height="34"/><text x="204" y="214" text-anchor="middle">1</text>
  <rect class="w1" x="219" y="192" width="28" height="34"/><text x="233" y="214" text-anchor="middle">1</text>
  <rect class="w1" x="248" y="192" width="28" height="34"/><text x="262" y="214" text-anchor="middle">1</text>
  <rect class="w1" x="277" y="192" width="28" height="34"/><text x="291" y="214" text-anchor="middle">2</text>
  <rect class="w1" x="306" y="192" width="28" height="34"/><text x="320" y="214" text-anchor="middle">2</text>
  <rect class="w1" x="335" y="192" width="28" height="34"/><text x="349" y="214" text-anchor="middle">2</text>
  <rect class="w1" x="364" y="192" width="28" height="34"/><text x="378" y="214" text-anchor="middle">2</text>
  <rect class="w1" x="393" y="192" width="28" height="34"/><text x="407" y="214" text-anchor="middle">2</text>
  <rect class="w1" x="422" y="192" width="28" height="34"/><text x="436" y="214" text-anchor="middle">3</text>
  <rect class="w1" x="451" y="192" width="28" height="34"/><text x="465" y="214" text-anchor="middle">3</text>
  <rect class="w1" x="480" y="192" width="28" height="34"/><text x="494" y="214" text-anchor="middle">3</text>
  <rect class="w1" x="509" y="192" width="28" height="34"/><text x="523" y="214" text-anchor="middle">3</text>
  <rect class="w1" x="538" y="192" width="28" height="34"/><text x="552" y="214" text-anchor="middle">3</text>
  <rect class="w1" x="567" y="192" width="28" height="34"/><text x="581" y="214" text-anchor="middle">4</text>
  <rect class="w1" x="596" y="192" width="28" height="34"/><text x="610" y="214" text-anchor="middle">4</text>
  <rect class="w1" x="625" y="192" width="28" height="34"/><text x="639" y="214" text-anchor="middle">4</text>
  <rect class="w1" x="654" y="192" width="28" height="34"/><text x="668" y="214" text-anchor="middle">4</text>
  <rect class="w1" x="683" y="192" width="28" height="34"/><text x="697" y="214" text-anchor="middle">4</text>
  <text class="th" x="8" y="250">5 servers</text><text class="t2" x="8" y="266">20 fixed slots</text>
  <rect class="w1" x="132" y="236" width="28" height="34"/><text x="146" y="258" text-anchor="middle">1</text>
  <rect class="w1" x="161" y="236" width="28" height="34"/><text x="175" y="258" text-anchor="middle">1</text>
  <rect class="w1" x="190" y="236" width="28" height="34"/><text x="204" y="258" text-anchor="middle">1</text>
  <rect class="w1" x="219" y="236" width="28" height="34"/><text x="233" y="258" text-anchor="middle">1</text>
  <rect class="w2" x="248" y="236" width="28" height="34"/><text x="262" y="258" text-anchor="middle">5</text>
  <rect class="w1" x="277" y="236" width="28" height="34"/><text x="291" y="258" text-anchor="middle">2</text>
  <rect class="w1" x="306" y="236" width="28" height="34"/><text x="320" y="258" text-anchor="middle">2</text>
  <rect class="w1" x="335" y="236" width="28" height="34"/><text x="349" y="258" text-anchor="middle">2</text>
  <rect class="w1" x="364" y="236" width="28" height="34"/><text x="378" y="258" text-anchor="middle">2</text>
  <rect class="w2" x="393" y="236" width="28" height="34"/><text x="407" y="258" text-anchor="middle">5</text>
  <rect class="w1" x="422" y="236" width="28" height="34"/><text x="436" y="258" text-anchor="middle">3</text>
  <rect class="w1" x="451" y="236" width="28" height="34"/><text x="465" y="258" text-anchor="middle">3</text>
  <rect class="w1" x="480" y="236" width="28" height="34"/><text x="494" y="258" text-anchor="middle">3</text>
  <rect class="w1" x="509" y="236" width="28" height="34"/><text x="523" y="258" text-anchor="middle">3</text>
  <rect class="w2" x="538" y="236" width="28" height="34"/><text x="552" y="258" text-anchor="middle">5</text>
  <rect class="w1" x="567" y="236" width="28" height="34"/><text x="581" y="258" text-anchor="middle">4</text>
  <rect class="w1" x="596" y="236" width="28" height="34"/><text x="610" y="258" text-anchor="middle">4</text>
  <rect class="w1" x="625" y="236" width="28" height="34"/><text x="639" y="258" text-anchor="middle">4</text>
  <rect class="w1" x="654" y="236" width="28" height="34"/><text x="668" y="258" text-anchor="middle">4</text>
  <rect class="w2" x="683" y="236" width="28" height="34"/><text x="697" y="258" text-anchor="middle">5</text>
</svg>
<figcaption>Each cell is one hash value and the number is the server holding it. Cells in the second colour hold data that must be copied. In the lower scheme every existing server gives up one slot, and all four go to the newcomer.</figcaption>
</figure>

To add and remove servers yourself and see how the number of tokens changes the balance, use the [consistent hashing lab](../../distributed-systems/replication-strategies.html#which-nodes-hold-a-key).

### Partitioning pitfalls

- **Hot keys.** Partitioning spreads *keys*, not *requests*. A celebrity account or a flash-sale product lands on one partition however many you add. Cache or coalesce its reads, or split the key into sub-keys (`post:42#0` to `post:42#15`), at the price of 16 reads to reassemble it. The [DynamoDB page](../aws/databases.html) has a lab on this.
- **Scatter-gather.** A query without the partition key goes to every partition and finishes with the slowest. If each partition answers slowly 1% of the time, a query over 100 of them is slow with probability $1 - 0.99^{100} \approx 63\%$. The partition key belongs in almost every query.
- **Secondary indexes.** A *local* index covers one partition's rows: writes stay cheap, but a lookup must scatter. A *global* index is partitioned by the indexed value: a lookup hits one partition, but each write touches several. DynamoDB's global secondary indexes avoid that cost by updating asynchronously, so they can be stale.
- **Cross-partition writes** need a [distributed commit](distributed-transactions.html). Choose the key so that rows changed together live together.
- **Rebalancing** competes with user traffic. Rate-limit it, and be wary of fully automatic moves: a node that is slow because it is overloaded gets no better when the cluster starts copying data off it.

## The CAP Theorem

<span id="the-cap-theorem-pick-two"></span>

Suppose the network between two datacentres fails and a client on the smaller side asks to write. The system has two options, and neither is good. It can refuse, or it can accept a write that the other side does not know about.

<figure class="fig">
<svg viewBox="0 0 720 330" role="img" aria-label="Five replicas split three and two by a network partition. A CP system accepts the write on the majority side and refuses it on the minority side. An AP system accepts both writes and must reconcile two values after the partition heals.">
  <defs><marker id="cap-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="box" x="8" y="34" width="344" height="286" rx="8"/><rect class="box" x="368" y="34" width="344" height="286" rx="8"/>
  <text class="th" x="180" y="22" text-anchor="middle">CP: refuse on the minority side</text>
  <text class="th" x="540" y="22" text-anchor="middle">AP: accept on both sides</text>
  <text class="tm" x="94" y="60" text-anchor="middle">SET x = 2</text><text class="tm" x="280" y="60" text-anchor="middle">SET x = 3</text>
  <path class="edge" d="M94 68V96" marker-end="url(#cap-a)"/><path class="edge" d="M280 68V96" marker-end="url(#cap-a)"/>
  <circle class="w3" cx="46" cy="122" r="21"/><circle class="w3" cx="94" cy="122" r="21"/><circle class="w3" cx="142" cy="122" r="21"/>
  <text x="46" y="127" text-anchor="middle">2</text><text x="94" y="127" text-anchor="middle">2</text><text x="142" y="127" text-anchor="middle">2</text>
  <circle class="box" cx="256" cy="122" r="21"/><circle class="box" cx="304" cy="122" r="21"/><text x="256" y="127" text-anchor="middle">1</text><text x="304" y="127" text-anchor="middle">1</text>
  <path class="s2 dash" d="M199 48V206"/><text class="t2" x="199" y="222" text-anchor="middle">partition</text>
  <text x="94" y="174" text-anchor="middle">3 of 5: OK</text><text x="280" y="174" text-anchor="middle">2 of 5: error</text>
  <path class="edge" d="M20 238H340"/><text class="t2" x="24" y="258">After it heals</text>
  <text x="180" y="284" text-anchor="middle">The minority copies x = 2 from the log.</text><text x="180" y="304" text-anchor="middle">There was never a second version.</text>
  <text class="tm" x="454" y="60" text-anchor="middle">SET x = 2</text><text class="tm" x="640" y="60" text-anchor="middle">SET x = 3</text>
  <path class="edge" d="M454 68V96" marker-end="url(#cap-a)"/><path class="edge" d="M640 68V96" marker-end="url(#cap-a)"/>
  <circle class="w3" cx="406" cy="122" r="21"/><circle class="w3" cx="454" cy="122" r="21"/><circle class="w3" cx="502" cy="122" r="21"/>
  <text x="406" y="127" text-anchor="middle">2</text><text x="454" y="127" text-anchor="middle">2</text><text x="502" y="127" text-anchor="middle">2</text>
  <circle class="w4" cx="616" cy="122" r="21"/><circle class="w4" cx="664" cy="122" r="21"/><text x="616" y="127" text-anchor="middle">3</text><text x="664" y="127" text-anchor="middle">3</text>
  <path class="s2 dash" d="M559 48V206"/><text class="t2" x="559" y="222" text-anchor="middle">partition</text>
  <text x="454" y="174" text-anchor="middle">OK</text><text x="640" y="174" text-anchor="middle">OK</text>
  <path class="edge" d="M380 238H700"/><text class="t2" x="384" y="258">After it heals</text>
  <text x="540" y="284" text-anchor="middle">Two versions. Keep the later timestamp</text><text x="540" y="304" text-anchor="middle">and lose one, or merge them.</text>
</svg>
<figcaption>The choice exists only while the partition lasts, and only for operations that need the other side. The majority side of a CP system carries on as normal.</figcaption>
</figure>

That is the content of the CAP theorem, conjectured by Eric Brewer in 2000 and proved by Seth Gilbert and Nancy Lynch in 2002. While messages between nodes can be lost, no system can guarantee both **consistency** (precisely, linearizability: every read sees the latest completed write) and **availability** (every live node answers every request without an error).

"Pick two of three" misleads, because losing messages is not something you can opt out of. The useful question is what each *operation* should do when it cannot reach a quorum. A bank withdrawal should fail. A shopping-cart update or a "like" should be accepted and merged later. Tunable stores let you decide per request: Cassandra by consistency level, MongoDB by read and write concern. [Consensus & Coordination](../../distributed-systems/consensus-and-coordination.html#cap-and-pacelc) covers the theorem's precise scope and its critics.

### PACELC: the trade-off when nothing is broken

Partitions are rare. Distance is permanent. Daniel Abadi's **PACELC** (2012) adds the everyday half: if **P**artitioned, choose **A** or **C**; **e**lse, choose **L**atency or **C**onsistency.

The "else" half can be computed. Light in fibre covers about 200 km per millisecond, so a round trip between New York and London (5,570 km) takes at least 56 ms on a perfectly straight cable. A write that must be confirmed on both sides of the Atlantic cannot be faster than that, on any hardware. A write confirmed by another zone in the same region needs a round trip of around a millisecond.

| System, as usually configured | During a partition | Otherwise |
|---|---|---|
| Cassandra, ScyllaDB at consistency `ONE`; Riak | Available (PA) | Low latency (EL) |
| Spanner, CockroachDB, YugabyteDB, etcd | Consistent (PC) | Consistent (EC) |
| DynamoDB, one region | Writes need a majority of the partition's replicas (PC) | You choose per read: any replica, or the leader |
| DynamoDB global tables, default mode | Every region keeps writing, last writer wins (PA) | Low latency (EL) |
| DynamoDB global tables, strong mode (since June 2025) | Consistent (PC) | Cross-region round trip on writes (EC) |

### Consistency models

Between "always up to date" and "eventually" lie several useful guarantees. Read the table as a menu: take the weakest model whose missing guarantee your application can tolerate.

| Model | What it promises | What can still surprise you | Where you get it |
|---|---|---|---|
| **Strict serializability** | Transactions appear to run one at a time, in real-time order | Nothing, apart from the latency | Spanner, FoundationDB |
| **Serializability** | Transactions appear to run in *some* serial order | A transaction may be ordered before one that finished earlier | PostgreSQL `SERIALIZABLE`, CockroachDB (which narrows the gap but does not promise strictness) |
| **Linearizability** | Each operation on one object takes effect at one instant | Says nothing about several objects together | etcd, DynamoDB strongly consistent reads |
| **Causal consistency** | You never see an effect without its cause | Concurrent writes appear in different orders to different readers | MongoDB causally consistent sessions |
| **Read-your-writes, monotonic reads** | One client's view never goes backwards | Two clients still disagree | Sessions pinned to a replica or carrying a log position |
| **Eventual consistency** | If writes stop, replicas converge | Anything, until they do | Asynchronous replicas, Dynamo-style stores at low quorums |

Strict serializability is serializability plus linearizability. [Replication & Consensus](replication-and-consensus.html#read-replicas--replication-lag) shows the anomalies that weak models produce and how to buy back a session guarantee cheaply. [Transactions & Concurrency](transactions-and-concurrency.html) covers the isolation side.

## Consensus in Brief

CP systems need the replicas to agree on one order of writes even when machines crash. **Consensus** protocols, chiefly Raft and Paxos, do this by letting only a **majority** act. Two majorities of the same group always share a member, so two conflicting decisions cannot both pass, and a minority cut off by a partition stops instead of diverging. That is why such groups have three or five voters.

In a distributed SQL database each partition is its own consensus group with its own leader, as in the figure at the top of this page. A write inside one partition costs one consensus round. A transaction across several partitions needs [atomic commit on top](distributed-transactions.html#commit-over-consensus). [Replication & Consensus](replication-and-consensus.html) shows how databases use these protocols, and [Consensus & Coordination](../../distributed-systems/consensus-and-coordination.html) derives them.

## Choosing a Database

Start from the queries and the write rate, not from the product. Find the first row that describes your *dominant* need.

| If the workload is mainly | Start with | Consider moving when |
|---|---|---|
| Business entities, joins, queries you cannot predict | PostgreSQL or MySQL, one primary plus replicas | Writes or data outgrow the largest machine you will pay for |
| The same, beyond one primary, with a natural shard key such as tenant | Citus, Vitess | Transactions regularly cross shards |
| The same, with cross-shard transactions or writes in several regions | CockroachDB, Spanner, YugabyteDB, TiDB, Aurora DSQL | Commit latency or retries dominate your hot path |
| Whole aggregates with varied structure | MongoDB, Firestore, or PostgreSQL `jsonb` | You are joining documents in application code |
| Key lookups at any scale, no operations team | DynamoDB | New access patterns keep appearing |
| Caching, counters, sessions, rate limits | Valkey, Redis | The data must outlive the machine or outgrow memory |
| Very high write rates with known queries | Cassandra, ScyllaDB, Bigtable | You need ad-hoc filters or joins |
| Paths of variable length through relationships | Neo4j, Neptune, Memgraph | Most queries turn out to be one hop |
| Metrics and sensor readings | Prometheus, TimescaleDB, InfluxDB | You need per-event detail |
| Aggregates over billions of rows | ClickHouse, BigQuery, Snowflake; DuckDB on one machine | You need single-row updates |
| Full-text relevance ranking | Elasticsearch, OpenSearch; PostgreSQL full text for modest needs | Never as the only copy of the data |
| Local or embedded storage | SQLite | Several processes must write concurrently |

The [NoSQL Data Models](nosql-data-models.html) page explains how to design for each non-relational row.

### Rules of thumb

- **Estimate before you distribute.** An order system taking 5 million orders a day averages 58 writes per second, and perhaps ten times that at peak. One server handles this comfortably. The arithmetic usually argues against sharding.
- **Need ACID and horizontal write scale?** That is what distributed SQL is for. Expect a consensus round trip on every commit and design the application to retry on serialization failures.
- **Each extra engine has a running cost.** A system of record, a cache, a search index and a warehouse is a common set. Every addition brings backups, upgrades, an on-call burden and a copy of the data that can drift. Feed the copies through [CDC or an outbox](distributed-transactions.html#the-outbox-pattern), never by writing to two stores from the application.
- **Check claims independently.** [Jepsen](https://jepsen.io/analyses) has tested many of these systems under partitions and clock faults, and often found behaviour weaker than the documentation said.

## Where Databases Are Heading

As of December 2026:

**Distributed SQL is an established category.** Spanner, CockroachDB, YugabyteDB and TiDB have been joined by Amazon Aurora DSQL (generally available since May 2025), a serverless PostgreSQL-compatible service built on optimistic concurrency control. Its limits show the cost of the design: a transaction may modify at most 3,000 rows and 10 MiB, and may last at most five minutes. CockroachDB retired its free Core edition in November 2024 in favour of one Enterprise licence with a free tier for small companies.

**PostgreSQL is the common interface.** New products tend to arrive as Postgres extensions or Postgres-compatible services. PostgreSQL 19, released on 19 November 2026, adds two features that matter for replication: `WAIT FOR LSN`, which gives read-your-writes on a standby, and logical replication of sequence values. Property-graph queries (SQL/PGQ) were in its betas but were withdrawn before release.

**Storage and compute are separate services.** Aurora, Neon, Google AlloyDB, Azure SQL Hyperscale and Azure HorizonDB (generally available since November 2026) keep data in a replicated storage layer shared by stateless compute nodes, which makes replicas, branches and scale-to-zero cheap. Databricks bought Neon in 2025 and sells the design as Lakebase. The analytical equivalent is a warehouse over open table formats such as Apache Iceberg.

**Leaderless stores are gaining transactions.** Apache Cassandra 6.0 introduces **Accord**, a leaderless consensus protocol for strictly serializable multi-partition transactions. It is still in alpha; Cassandra 5.0 is the current stable series.

**Vector search is a feature, not a product category.** Most mainstream engines now offer approximate nearest-neighbour indexes beside ordinary data. See [NoSQL Data Models](nosql-data-models.html#vector-search).

**Learned components are mostly still research.** A *learned index* (Kraska et al., 2018) replaces the upper levels of a B-tree with a model of the key distribution: predict where a key should be, then search a small window around the guess. It does well on static, sorted data. Updates and worst-case bounds are harder, and mainstream engines still ship B+ trees and LSM trees.

## Case Studies

These come from the companies' own engineering posts.

### Discord: Cassandra to ScyllaDB

Discord's main query is "recent messages in this channel", so messages are partitioned by channel plus a time bucket of ten days. The bucket keeps a busy channel's partition from growing without bound:

```sql
-- CQL
CREATE TABLE messages (
    channel_id BIGINT,
    bucket     INT,         -- ten-day window derived from the message id
    message_id BIGINT,      -- time-ordered, so the clustering key is also the sort order
    author_id  BIGINT,
    content    TEXT,
    PRIMARY KEY ((channel_id, bucket), message_id)
) WITH CLUSTERING ORDER BY (message_id DESC);
```

By early 2022 the Cassandra cluster had 177 nodes and trillions of messages, with hot partitions in large servers and long garbage-collection pauses. Discord moved to ScyllaDB, a C++ reimplementation, in May 2022. It also put *data services* in front of the database. Requests are routed by channel, so concurrent reads of the same row reach the same process and become one query.

| | Cassandra | ScyllaDB |
|---|---|---|
| Nodes | 177 | 72 |
| Disk per node | 4 TB on average | 9 TB |
| p99 read of historical messages | 40 to 125 ms | 15 ms |
| p99 insert | 5 to 70 ms | 5 ms |

**Lesson:** the partition key bounds the size of a partition, not its popularity. Popularity needs coalescing or caching in front. ([Discord, 2023](https://discord.com/blog/how-discord-stores-trillions-of-messages))

### Uber: Schemaless to Docstore

Uber's **Schemaless** (described in 2016) was an append-only store of versioned JSON cells on top of sharded MySQL. It scaled, but as more teams adopted it they needed what it had left out. Its successor **Docstore** still stores rows in MySQL. It adds enforced schemas, transactions, and Raft replication among the three to five nodes of each partition, with strict serializability inside a partition.

**Lesson:** a mature single-node engine is a good building block, and "schemaless" stores tend to grow schemas and transactions back. ([Uber, 2021](https://www.uber.com/blog/schemaless-sql-database/))

### Instagram: sharded PostgreSQL

In 2012 Instagram split its PostgreSQL data into several thousand **logical shards**, implemented as schemas, and mapped them to far fewer physical servers. Growing meant moving whole schemas to new machines, never re-hashing keys. Each row's 64-bit id carries its own address: 41 bits of milliseconds, 13 bits of logical shard and 10 bits of sequence.

**Lesson:** choose the number of logical shards once, choose it large, and embed the shard in the id so that any service can route a lookup without a directory.

## Design Practices That Scale

These choices are free on day one and expensive later. General schema design is on the [Modeling](modeling.html) page.

| Choice | Prefer | Why |
|---|---|---|
| Surrogate key width | 64-bit integer or UUID | A signed 32-bit key runs out at 2.1 billion rows |
| UUID version, single node or hash-partitioned | UUIDv7 (time-ordered; `uuidv7()` since PostgreSQL 18) | Random keys scatter inserts across the whole B-tree and defeat the cache |
| UUID version, range-partitioned cluster | UUIDv4, or a hash-sharded index | Time-ordered keys send every insert to the last range |
| Future shard key | A tenant or user id on every table, and in every query | Adding it later means a backfill and rewriting queries |
| Concurrent edits | A `version` column checked on update | Works unchanged when the row later lives on another shard |
| Retries | An [idempotency key](distributed-transactions.html#idempotency-keys) on every write request | Timeouts leave the caller unsure whether the write happened |

## See also

- [Replication & Consensus](replication-and-consensus.html): how copies stay in step, with a quorum lab.
- [Distributed Transactions](distributed-transactions.html): two-phase commit, sagas, outbox and idempotency.
- [NoSQL Data Models](nosql-data-models.html): modelling for each kind of store.
- [Storage Engines & Recovery](storage-internals.html): what happens inside each node.
- [Consensus & Coordination](../../distributed-systems/consensus-and-coordination.html): the theory behind CAP, consistency models, Raft and Paxos.
