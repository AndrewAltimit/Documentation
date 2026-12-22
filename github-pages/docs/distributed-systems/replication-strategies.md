---
layout: docs
title: "Distributed Systems: Replication Strategies"
description: "Where writes go, how many copies must confirm them, what is lost when a leader dies, and how concurrent writes are reconciled."
permalink: /docs/distributed-systems/replication-strategies.html
---

**Replication** keeps a copy of the same data on several machines, to survive the loss of one, to serve reads from nearby, or to spread the read load. Making copies is easy. Keeping them consistent while writes keep arriving and machines keep failing is not. After this page you should be able to choose an architecture, say what a given quorum setting protects against, and state exactly which writes a failover can lose.

## Goals and Trade-offs

The reasons to replicate pull in different directions, so it helps to know which one dominates before picking a design.

| Goal | What it requires | What it costs |
|------|------------------|---------------|
| High availability | Copies in independent failure domains; automatic failover | Failover complexity; split-brain risk |
| Low read latency | A replica near each user population | Staleness; cross-region write latency |
| Read scaling | Many copies to absorb reads | More lag to manage; more copies to keep healthy |
| Disaster recovery | A durable copy in another region | Asynchronous replication, so a small loss window (RPO greater than 0) |

A replica that is never stale would need synchronous replication to every copy on every write. Writes would then run at the speed of the slowest replica and would stop whenever any replica was down. Real systems therefore replicate asynchronously or to a quorum, and most of this page deals with the resulting staleness.

Replication is separate from **partitioning** (sharding), which spreads *different* data across nodes for capacity. The two are combined in practice: each shard is replicated independently. See [Database Design](../technology/database-design/) for partitioning, and [Replication & Consensus](../technology/database-design/replication-and-consensus.html) for a database-operator view of the same material.

## Replication Architectures

Replication schemes differ mainly in which nodes may accept writes and how a write becomes durable.

<figure class="fig fig--wide">
<svg viewBox="0 0 760 250" role="img" aria-label="Three replication architectures: single leader, multi-leader and leaderless.">
  <text class="th" x="125" y="20" text-anchor="middle">Single leader</text>
  <text class="t2" x="125" y="52" text-anchor="middle">client</text>
  <path class="s1" d="M125 58L125 82.4"/>
  <path class="f1" d="M125.0 88.0L128.3 80.7L121.7 80.7Z"/>
  <rect class="hot" x="79" y="90" width="92" height="34" rx="6"/>
  <text x="125" y="112" text-anchor="middle">leader</text>
  <path class="edge" d="M125 124L69.2669 171.373"/>
  <path class="head" d="M65.0 175.0L72.7 172.8L68.5 167.8Z"/>
  <rect class="box" x="19" y="177" width="92" height="34" rx="6"/>
  <text x="65" y="199" text-anchor="middle">follower</text>
  <path class="edge" d="M125 124L180.733 171.373"/>
  <path class="head" d="M185.0 175.0L181.5 167.8L177.3 172.8Z"/>
  <rect class="box" x="139" y="177" width="92" height="34" rx="6"/>
  <text x="185" y="199" text-anchor="middle">follower</text>
  <text class="t2" x="125" y="238" text-anchor="middle">one order of writes</text>
  <text class="th" x="385" y="20" text-anchor="middle">Multi-leader</text>
  <text class="t2" x="325" y="52" text-anchor="middle">region 1</text>
  <path class="s1" d="M325 58L325 82.4"/>
  <path class="f1" d="M325.0 88.0L328.3 80.7L321.7 80.7Z"/>
  <rect class="hot" x="279" y="90" width="92" height="34" rx="6"/>
  <text x="325" y="112" text-anchor="middle">leader</text>
  <text class="t2" x="445" y="52" text-anchor="middle">region 2</text>
  <path class="s1" d="M445 58L445 82.4"/>
  <path class="f1" d="M445.0 88.0L448.3 80.7L441.7 80.7Z"/>
  <rect class="hot" x="399" y="90" width="92" height="34" rx="6"/>
  <text x="445" y="112" text-anchor="middle">leader</text>
  <path class="edge" d="M345 124L425.173 171.161"/>
  <path class="head" d="M430.0 174.0L425.4 167.5L422.0 173.1Z"/>
  <path class="edge" d="M425 124L344.827 171.161"/>
  <path class="head" d="M340.0 174.0L348.0 173.1L344.6 167.5Z"/>
  <rect class="box" x="279" y="177" width="92" height="34" rx="6"/>
  <text x="325" y="199" text-anchor="middle">follower</text>
  <rect class="box" x="399" y="177" width="92" height="34" rx="6"/>
  <text x="445" y="199" text-anchor="middle">follower</text>
  <path class="edge" d="M372 101L392.4 101"/>
  <path class="head" d="M398.0 101.0L390.7 97.7L390.7 104.3Z"/>
  <path class="edge" d="M398 113L377.6 113"/>
  <path class="head" d="M372.0 113.0L379.3 116.3L379.3 109.7Z"/>
  <text class="t2" x="385" y="238" text-anchor="middle">local writes, possible conflicts</text>
  <text class="th" x="640" y="20" text-anchor="middle">Leaderless</text>
  <text class="t2" x="640" y="52" text-anchor="middle">client</text>
  <path class="s1" d="M640 58L544.162 144.254"/>
  <path class="f1" d="M540.0 148.0L547.6 145.5L543.2 140.7Z"/>
  <path class="s1" d="M640 58L640 142.4"/>
  <path class="f1" d="M640.0 148.0L643.3 140.7L636.7 140.7Z"/>
  <path class="s1 dash" d="M640 58L726.04 144.04"/>
  <path class="f1" d="M730.0 148.0L727.1 140.5L722.5 145.1Z"/>
  <rect class="hot" x="516" y="150" width="64" height="34" rx="6"/>
  <text x="548" y="172" text-anchor="middle">ack</text>
  <rect class="hot" x="608" y="150" width="64" height="34" rx="6"/>
  <text x="640" y="172" text-anchor="middle">ack</text>
  <rect class="box" x="680" y="150" width="64" height="34" rx="6"/>
  <text x="712" y="172" text-anchor="middle">down</text>
  <text class="t2" x="640" y="206" text-anchor="middle">W = 2 of N = 3 acks: success</text>
  <text class="t2" x="640" y="238" text-anchor="middle">any replica takes writes</text>
</svg>
<figcaption>Blue arrows are client writes, grey arrows are replication. What differs is how many nodes may decide the order of writes: exactly one, one per region, or none.</figcaption>
</figure>

| Architecture | Who accepts writes | Write conflicts | Failover | Typical systems |
|--------------|-------------------|-----------------|----------|-----------------|
| Single-leader, async/semi-sync | One leader | None | External orchestrator promotes a follower | PostgreSQL streaming replication, MySQL, SQL Server, Redis/Valkey, Kafka partitions (ISR) |
| Single-leader, consensus (Raft/Paxos) | One elected leader per group | None | Built into the protocol | etcd, CockroachDB, TiKV, YugabyteDB, Spanner, MongoDB replica sets, Kafka's KRaft metadata quorum |
| Multi-leader | One leader per region or device | Yes | Not needed for writes; each site keeps writing | MySQL/PostgreSQL bidirectional logical replication, CouchDB, offline-first apps |
| Leaderless (Dynamo-style) | Any replica | Yes | Not needed; live replicas keep serving | Cassandra, ScyllaDB, Riak |

### Single-Leader Replication

One node, the **leader** (primary), accepts all writes. It applies each write locally and sends the change to its **followers** (replicas, standbys) through a **replication log**. Followers apply the changes in log order and can serve reads. Because the leader imposes one total order on writes, followers never disagree about the order of updates. They can only be behind.

The main design choice is when a write counts as committed relative to follower acknowledgements.

| Mode | Leader waits for | Leader crash loses | Cost |
|------|------------------|--------------------|------|
| Asynchronous | Nothing | Writes not yet shipped | Fastest; a loss window on failover |
| Synchronous (one standby) | That standby's ack | Nothing, if the standby survives | Writes stall if the standby is slow or down |
| Quorum commit | Any $k$ of the standbys | Nothing, if one of the $k$ survives | One slow standby no longer stalls writes |
| Majority (consensus) | A majority of the group | Nothing while a majority survives | One majority round-trip per commit |

Waiting for *every* follower is impractical, because any slow follower stalls every write. Production systems wait for one designated standby, for any $k$ of a set, or for a majority. The next figure shows how much the choice matters: the slowest replica governs the tail.

<figure class="fig">
<svg viewBox="0 0 720 330" role="img" aria-label="Fraction of writes slower than t, for one, two or three acknowledgements out of three replicas. Waiting for all three has a far heavier tail.">
  <path class="grid" d="M70 30L690 30"/>
  <text class="t2" x="62" y="34" text-anchor="end">100%</text>
  <path class="grid" d="M70 90L690 90"/>
  <text class="t2" x="62" y="94" text-anchor="end">10%</text>
  <path class="grid" d="M70 150L690 150"/>
  <text class="t2" x="62" y="154" text-anchor="end">1%</text>
  <path class="grid" d="M70 210L690 210"/>
  <text class="t2" x="62" y="214" text-anchor="end">0.1%</text>
  <path class="grid" d="M70 270L690 270"/>
  <text class="t2" x="62" y="274" text-anchor="end">0.01%</text>
  <text class="t2" x="70" y="288" text-anchor="middle">0</text>
  <text class="t2" x="173.333" y="288" text-anchor="middle">10</text>
  <text class="t2" x="276.667" y="288" text-anchor="middle">20</text>
  <text class="t2" x="380" y="288" text-anchor="middle">30</text>
  <text class="t2" x="483.333" y="288" text-anchor="middle">40</text>
  <text class="t2" x="586.667" y="288" text-anchor="middle">50</text>
  <text class="t2" x="690" y="288" text-anchor="middle">60</text>
  <path class="axis" d="M70 270L690 270"/>
  <text class="t2" x="380" y="312" text-anchor="middle">time until the write is acknowledged, t (ms)</text>
  <text class="t2" x="10" y="16">writes still waiting after t</text>
  <path class="s3" d="M70.0 30.0L72.6 30.0L75.2 30.0L77.8 30.0L80.3 30.0L82.9 49.1L85.5 68.1L88.1 86.9L90.7 105.5L93.2 123.9L95.8 142.0L98.4 159.7L101.0 176.9L103.6 193.6L106.2 209.7L108.8 224.9L111.3 239.2L113.9 252.6L116.5 264.8"/>
  <path class="s1" d="M70.0 30.0L72.6 30.0L75.2 30.0L77.8 30.0L80.3 30.0L82.9 33.3L85.5 40.5L88.1 49.4L90.7 59.4L93.2 69.8L95.8 80.6L98.4 91.4L101.0 102.1L103.6 112.7L106.2 122.9L108.8 132.8L111.3 142.1L113.9 150.8L116.5 158.8L119.1 166.1L121.7 172.5L124.2 178.2L126.8 183.1L129.4 187.3L132.0 190.8L134.6 193.8L137.2 196.2L139.8 198.1L142.3 199.7L144.9 200.9L147.5 201.9L150.1 202.7L152.7 203.3L155.2 203.8L157.8 204.2L160.4 204.5L163.0 204.8L165.6 204.9L168.2 205.1L170.8 205.2L173.3 205.3L175.9 205.4L178.5 205.4L181.1 205.5L183.7 205.5L186.2 205.5L188.8 205.5L191.4 205.5L194.0 205.6L196.6 205.6L199.2 205.6L201.8 205.6L204.3 205.6L206.9 205.6L209.5 205.6L212.1 205.6L214.7 205.6L217.2 205.6L219.8 205.6L222.4 205.6L225.0 205.6L227.6 205.6L230.2 205.6L232.8 205.6L235.3 205.6L237.9 205.6L240.5 205.6L243.1 205.6L245.7 205.6L248.2 205.6L250.8 205.6L253.4 205.6L256.0 205.6L258.6 205.6L261.2 205.6L263.8 205.6L266.3 205.6L268.9 205.6L271.5 205.6L274.1 205.6L276.7 205.6L279.2 205.6L281.8 205.6L284.4 205.6L287.0 205.6L289.6 206.9L292.2 208.2L294.8 209.5L297.3 210.8L299.9 212.1L302.5 213.4L305.1 214.7L307.7 216.0L310.2 217.3L312.8 218.5L315.4 219.8L318.0 221.1L320.6 222.4L323.2 223.7L325.8 225.0L328.3 226.3L330.9 227.6L333.5 228.9L336.1 230.2L338.7 231.5L341.2 232.8L343.8 234.1L346.4 235.4L349.0 236.7L351.6 238.0L354.2 239.3L356.8 240.6L359.3 241.9L361.9 243.2L364.5 244.5L367.1 245.8L369.7 247.1L372.2 248.4L374.8 249.7L377.4 251.0L380.0 252.3L382.6 253.6L385.2 254.9L387.8 256.2L390.3 257.5L392.9 258.8L395.5 260.1L398.1 261.4L400.7 262.7L403.2 264.0L405.8 265.3L408.4 266.6L411.0 267.9L413.6 269.2"/>
  <path class="s2" d="M70.0 30.0L72.6 30.0L75.2 30.0L77.8 30.0L80.3 30.0L82.9 30.3L85.5 31.5L88.1 33.9L90.7 37.1L93.2 40.9L95.8 45.2L98.4 49.7L101.0 54.4L103.6 59.2L106.2 63.9L108.8 68.5L111.3 72.9L113.9 77.1L116.5 81.0L119.1 84.5L121.7 87.6L124.2 90.4L126.8 92.8L129.4 94.8L132.0 96.6L134.6 98.0L137.2 99.2L139.8 100.1L142.3 100.9L144.9 101.5L147.5 102.0L150.1 102.4L152.7 102.7L155.2 103.0L157.8 103.2L160.4 103.3L163.0 103.4L165.6 103.5L168.2 103.6L170.8 103.6L173.3 103.7L175.9 103.7L178.5 103.7L181.1 103.8L183.7 103.8L186.2 103.8L188.8 103.8L191.4 103.8L194.0 103.8L196.6 103.8L199.2 103.8L201.8 103.8L204.3 103.8L206.9 103.8L209.5 103.8L212.1 103.8L214.7 103.8L217.2 103.8L219.8 103.8L222.4 103.8L225.0 103.8L227.6 103.8L230.2 103.8L232.8 103.8L235.3 103.8L237.9 103.8L240.5 103.8L243.1 103.8L245.7 103.8L248.2 103.8L250.8 103.8L253.4 103.8L256.0 103.8L258.6 103.8L261.2 103.8L263.8 103.8L266.3 103.8L268.9 103.8L271.5 103.8L274.1 103.8L276.7 103.8L279.2 103.8L281.8 103.8L284.4 103.8L287.0 103.8L289.6 104.5L292.2 105.1L294.8 105.8L297.3 106.4L299.9 107.0L302.5 107.7L305.1 108.3L307.7 109.0L310.2 109.6L312.8 110.2L315.4 110.9L318.0 111.5L320.6 112.2L323.2 112.8L325.8 113.4L328.3 114.1L330.9 114.7L333.5 115.4L336.1 116.0L338.7 116.7L341.2 117.3L343.8 117.9L346.4 118.6L349.0 119.2L351.6 119.9L354.2 120.5L356.8 121.2L359.3 121.8L361.9 122.5L364.5 123.1L367.1 123.7L369.7 124.4L372.2 125.0L374.8 125.7L377.4 126.3L380.0 127.0L382.6 127.6L385.2 128.3L387.8 128.9L390.3 129.6L392.9 130.2L395.5 130.9L398.1 131.5L400.7 132.1L403.2 132.8L405.8 133.4L408.4 134.1L411.0 134.7L413.6 135.4L416.2 136.0L418.8 136.7L421.3 137.3L423.9 138.0L426.5 138.6L429.1 139.3L431.7 139.9L434.2 140.6L436.8 141.2L439.4 141.9L442.0 142.5L444.6 143.2L447.2 143.8L449.8 144.5L452.3 145.1L454.9 145.8L457.5 146.4L460.1 147.1L462.7 147.7L465.2 148.4L467.8 149.0L470.4 149.7L473.0 150.3L475.6 151.0L478.2 151.6L480.8 152.2L483.3 152.9L485.9 153.5L488.5 154.2L491.1 154.8L493.7 155.5L496.2 156.1L498.8 156.8L501.4 157.4L504.0 158.1L506.6 158.7L509.2 159.4L511.8 160.0L514.3 160.7L516.9 161.3L519.5 162.0L522.1 162.6L524.7 163.3L527.2 163.9L529.8 164.6L532.4 165.2L535.0 165.9L537.6 166.5L540.2 167.2L542.8 167.8L545.3 168.5L547.9 169.1L550.5 169.8L553.1 170.4L555.7 171.1L558.2 171.8L560.8 172.4L563.4 173.1L566.0 173.7L568.6 174.4L571.2 175.0L573.8 175.7L576.3 176.3L578.9 177.0L581.5 177.6L584.1 178.3L586.7 178.9L589.2 179.6L591.8 180.2L594.4 180.9L597.0 181.5L599.6 182.2L602.2 182.8L604.8 183.5L607.3 184.1L609.9 184.8L612.5 185.4L615.1 186.1L617.7 186.7L620.2 187.4L622.8 188.0L625.4 188.7L628.0 189.3L630.6 190.0L633.2 190.6L635.8 191.3L638.3 191.9L640.9 192.6L643.5 193.2L646.1 193.9L648.7 194.5L651.2 195.2L653.8 195.8L656.4 196.5L659.0 197.1L661.6 197.8L664.2 198.4L666.8 199.1L669.3 199.7L671.9 200.4L674.5 201.0L677.1 201.7L679.7 202.3L682.2 203.0L684.8 203.6L687.4 204.3L690.0 204.9"/>
  <text class="th" x="123.733" y="249.455">W = 1</text>
  <text class="th" x="163" y="189.455">W = 2</text>
  <text class="th" x="318" y="97.4963">W = 3 (every replica)</text>
</svg>
<figcaption>Computed for three replicas that each answer in 1 ms plus an exponential delay of mean 1 ms, except that 2% of answers hit a stall of 20 ms or more. The medians are close (1.2, 1.7 and 2.7 ms), but the 99th percentiles are 2.6, 4.2 and 39 ms. Waiting for the last replica means waiting for whichever one is stalled.</figcaption>
</figure>

- **PostgreSQL** sets this with `synchronous_standby_names`. `FIRST 1 (a, b)` waits for the highest-priority available standby, and `ANY 2 (a, b, c)` waits for any two (quorum commit). `synchronous_commit` then selects how far along each standby must be: `remote_write`, `on` (flushed to disk), or `remote_apply` (visible to queries).
- **MySQL** semi-synchronous replication waits for `rpl_semi_sync_source_wait_for_replica_count` replicas to acknowledge receipt. Group Replication (InnoDB Cluster) uses a Paxos-derived protocol instead.
- **Kafka** tracks an **in-sync replica set (ISR)** per partition. A producer using `acks=all` is acknowledged once every ISR member has the record, and `min.insync.replicas` makes the leader refuse writes when the ISR shrinks below that floor. Kafka 4.0 removed ZooKeeper in favor of the Raft-based KRaft controller. Kafka 4.1 enables **Eligible Leader Replicas** (KIP-966) by default on new clusters: the controller tracks replicas that have fallen out of the ISR but are still known to hold every committed record, so a leader can be elected from them without data loss.

```mermaid
sequenceDiagram
    participant C as Client
    participant L as Leader
    participant S as Sync standby
    participant A as Async follower
    C->>L: write(x = 5)
    L->>L: append to local log
    par ship log
        L->>S: log record
    and
        L->>A: log record
    end
    S-->>L: ack (flushed)
    L-->>C: committed
    A-->>L: ack (later, not awaited)
```

#### What the Replication Log Carries

| Log format | What ships | Strengths | Weaknesses | Examples |
|------------|-----------|-----------|------------|----------|
| Statement-based | SQL statements | Compact | Breaks on nondeterminism (`NOW()`, `RAND()`, triggers) | Old MySQL default; largely abandoned |
| Physical (WAL shipping) | Storage-engine page changes | Exact byte-for-byte copy; cheap to apply | Same major version and architecture on both ends; entire cluster only | PostgreSQL streaming replication |
| Logical (row-based) | Row-level changes per table | Crosses versions (enables upgrades); selective; feeds **change data capture** | More CPU; DDL often not replicated | MySQL row-based binlog, PostgreSQL logical replication, Debezium |
| Trigger-based | Rows written by triggers into a change table | Arbitrary filtering and transformation | Slow; fragile | Legacy tools such as Slony |

Logical replication has absorbed most of the special cases. It is how zero-downtime major-version upgrades, cross-database migrations, and CDC pipelines work. PostgreSQL 17 added **failover slots**: with `failover = true` on the subscription and `sync_replication_slots` on a physical standby, logical slots are copied to that standby, so CDC consumers survive a primary failover without a full resync. List the standby in `synchronized_standby_slots` as well, or a subscriber can get ahead of the standby that is about to be promoted. PostgreSQL 17 also added `pg_createsubscriber`, which converts a physical standby into a logical subscriber without recopying the data.

#### Adding a Follower Without Downtime

1. Take a consistent snapshot of the leader at a known log position without blocking writes (PostgreSQL `pg_basebackup`, MySQL `CLONE` or Percona XtraBackup).
2. Restore the snapshot on the new node.
3. Stream every change since the snapshot's log position (the PostgreSQL **LSN**, MySQL **GTID** set, or Kafka offset).
4. Once the backlog is applied, the follower is caught up and continues streaming live changes.

### Consensus-Based Replication

Many modern databases keep the single-leader shape but replace the external failover machinery with a consensus protocol. Each shard (a "range" in CockroachDB, a "region" in TiKV, a "tablet" in YugabyteDB) is a Raft or Paxos group of usually three or five replicas. The leader appends each write to the replicated log and commits it once a **majority** has persisted it. Leader election is part of the protocol, so failover needs no orchestrator and can never produce two leaders in the same term.

The trade-offs:

- **Consistency:** writes are linearizable, and reads can be too when served by the leader under a lease or through a read-index round.
- **Availability:** a group of $2f + 1$ replicas tolerates $f$ failures. A minority partition cannot write.
- **Latency:** every commit costs one round-trip to the nearest majority. With replicas in three regions, that is a cross-region round-trip per write. This is why such databases let you pin leaders (leaseholders) near the users who write most.
- **Scale:** each shard has its own leader, so write throughput scales with the number of shards even though any single key has one writer.

Raft and Paxos themselves are covered in [Consensus and Coordination](consensus-and-coordination.html).

### Multi-Leader Replication

Several nodes accept writes and replicate them to one another. Each leader is also a follower of the others. Typical reasons:

- **Multi-region writes.** A leader in each region keeps writes local and lets each region keep accepting writes when another is down.
- **Offline clients.** Every device is effectively a leader that syncs later. A calendar app on a plane is the standard example. See [Client-Side Consistency](client-side-consistency.html).
- **Collaborative editing.** Each user's edits apply locally first and propagate afterward.

The cost is **write conflicts**. Two leaders can modify the same record concurrently, and nothing orders the two writes. Conflict handling (see [below](#conflict-handling)) must be designed in from the start, which is why multi-leader replication is used only where one of these needs is real.

The replication topology also matters. In **ring** and **star** topologies, one failed node can break propagation for the others. **All-to-all** topologies avoid that, but writes can arrive out of causal order when links have different latencies: an update can reach a node before the insert it modifies. Version vectors (below) detect this. Wall-clock timestamps do not.

### Leaderless Replication

There is no leader. The client, or a coordinator node acting for it, sends each write to all $N$ replicas of a key and each read to several of them, and uses **quorums** to decide success. This design comes from Amazon's 2007 Dynamo paper and is used by Cassandra, ScyllaDB, and Riak. (The managed DynamoDB service uses a different, Paxos-based design internally despite the name.)

There is no failover. When a replica dies the others keep serving, which makes leaderless stores highly available for writes. In exchange, consistency is reassembled at read time, and concurrent writes to the same key can conflict.

## Quorum Reads and Writes

Let $N$ be the number of replicas that store a key. A write is sent to all $N$ and reported successful once $W$ have acknowledged it. A read queries replicas until $R$ have responded and returns the newest version among them. The central condition is:

$$
R + W > N
$$

When it holds, any set of $R$ replicas and any set of $W$ replicas must share at least one node (pigeonhole principle). Every read therefore reaches at least one replica that acknowledged the latest successful write, and version metadata lets the coordinator recognize that value as the newest. With $N = 5$ and $W = R = 3$ the overlap is one replica, the same picture as for [majority quorums](consensus-and-coordination.html#quorums-the-arithmetic-underneath). You can set the three numbers and take replicas down in the [quorum lab](../technology/database-design/replication-and-consensus.html#lab-quorum).

The number of unavailable replicas each path can tolerate follows from the same arithmetic. Reads succeed while $N - R$ or fewer replicas are down, and writes succeed while $N - W$ or fewer are down.

| N | W | R | $R + W > N$? | Write survives | Read survives | Character |
|---|---|---|------------|----------------|---------------|-----------|
| 3 | 2 | 2 | yes | 1 down | 1 down | Balanced; the common default |
| 3 | 3 | 1 | yes | 0 down | 2 down | Fast reads, fragile writes |
| 3 | 1 | 3 | yes | 2 down | 0 down | Fast writes, fragile reads |
| 5 | 3 | 3 | yes | 2 down | 2 down | Survives two failures on both paths |
| 3 | 1 | 1 | **no** | 2 down | 2 down | Eventual consistency; lowest latency |

The coordinator waits only for the fastest $W$ or $R$ responses, so a larger $N$ with the same quorum sizes also hides slow replicas and cuts tail latency.

Cassandra and ScyllaDB expose the dial per request as a **consistency level**:

| Level | Replicas that must respond | Use |
|-------|---------------------------|-----|
| `ONE`, `LOCAL_ONE` | 1 (in the local DC for `LOCAL_ONE`) | Lowest latency, weakest guarantee |
| `QUORUM` | Majority of all replicas across DCs | Strong reads and writes in a single-DC cluster |
| `LOCAL_QUORUM` | Majority in the coordinator's DC | Usual multi-DC choice: strong within the region, no cross-region wait |
| `EACH_QUORUM` (writes) | Majority in every DC | Writes that must be durable in every region before returning |
| `ALL` | Every replica | Rarely justified; any one failure blocks the request |

### Why Quorums Are Not Linearizable

$R + W > N$ is weaker than it looks. Several cases break it:

- **Sloppy quorums.** When some of a key's home replicas are unreachable, Dynamo and Riak can accept the write on other nodes and hand it back later (**hinted handoff**). Until then, the read and write sets need not overlap. Cassandra stores hints too, but hints do not count toward the consistency level except for the explicit `ANY` level.
- **Concurrent writes.** Two writes to the same key can land in different orders on different replicas. Without a conflict rule, "the newest value" is undefined.
- **Partial writes.** A write that reaches fewer than $W$ replicas is reported as failed but is not rolled back where it did land. Later reads may or may not return it.
- **Restores from stale copies.** If a replica holding the new value fails and is rebuilt from an older one, the number of replicas holding the new value can drop below $W$.
- **Reads during a write.** Even with quorums on both paths, a reader can see a new value and a later reader can see the old one while the write is still propagating. Making that impossible requires read repair to complete before the read returns (Cassandra's blocking read repair does this), and even then sequences of operations are not linearizable.

Quorums provide good staleness bounds and high availability, not linearizability. For linearizable reads and writes, use a [consensus-backed system](consensus-and-coordination.html). Cassandra offers lightweight transactions (Paxos-based compare-and-set) for single-partition cases. Cassandra 6.0, not yet generally available in December 2026, adds **Accord**, a leaderless consensus protocol for multi-partition strict-serializable transactions.

### Anti-Entropy

Leaderless stores use two background mechanisms to bring divergent replicas back together:

- **Read repair.** When a read sees a replica return an older version, the coordinator writes the newer one back to it. Frequently read keys get fixed this way. Keys that are rarely read do not. Cassandra 4.0 removed the probabilistic background read repair setting (`read_repair_chance`) and kept blocking read repair on quorum reads.
- **Merkle-tree repair.** Replicas exchange hash trees over their key ranges, skip subtrees whose hashes match, and recurse only into ranges that differ, so the data transferred is proportional to the divergence rather than the dataset. Cassandra runs this as `nodetool repair`, usually incrementally and on a schedule shorter than `gc_grace_seconds` so that deleted data cannot come back. [Failure Detection](failure-detection.html#anti-entropy-and-merkle-trees) walks through the tree comparison.

```python
# Sketch of a leaderless quorum coordinator with read repair.
# Replica clients are assumed to expose store(key, value, version) and
# fetch(key) -> (value, version), raising ReplicaUnavailable on failure.

class QuorumStore:
    def __init__(self, replicas, w, r):
        self.replicas = replicas               # the N replicas that own this key
        self.N, self.W, self.R = len(replicas), w, r
        assert self.R + self.W > self.N, "quorums must overlap"

    def put(self, key, value, version):
        # version: from a logical clock or version vector, not time.time()
        acks = 0
        for replica in self.replicas:          # real systems send in parallel
            try:
                replica.store(key, value, version)
                acks += 1
            except ReplicaUnavailable:
                continue
        if acks < self.W:
            raise QuorumNotReached(f"{acks}/{self.W} write acks")

    def get(self, key):
        responses = []                          # (value, version, replica)
        for replica in self.replicas:
            try:
                value, version = replica.fetch(key)
                responses.append((value, version, replica))
            except ReplicaUnavailable:
                continue
            if len(responses) == self.R:
                break
        if len(responses) < self.R:
            raise QuorumNotReached(f"{len(responses)}/{self.R} read acks")

        value, newest, _ = max(responses, key=lambda t: t[1])
        for _, version, replica in responses:
            if version < newest:
                replica.store(key, value, newest)   # read repair
        return value
```

## Session Guarantees

With asynchronous followers, a client can write to the leader and then read from a follower that has not applied the write yet. From the user's point of view the edit has vanished. Full linearizability everywhere is expensive, so systems offer cheaper **session guarantees** (client-centric consistency) that remove the anomalies users notice.

```mermaid
sequenceDiagram
    participant U as User
    participant L as Leader
    participant F as Lagging follower
    U->>L: update profile bio
    L-->>U: ok (LSN 1042)
    U->>F: read profile
    Note over F: applied only up to LSN 1038
    F-->>U: old bio
```

| Guarantee | Promise to one session | Anomaly prevented |
|-----------|------------------------|-------------------|
| Read-your-writes | You see your own completed writes | A posted comment disappears on refresh |
| Monotonic reads | Successive reads never go back in time | Data appears, then disappears on the next refresh |
| Consistent prefix | You never see an effect before its cause (implied by causal consistency) | An answer shown before its question |
| Monotonic writes | Your writes take effect in the order you made them | A later edit is overwritten by your own earlier one |
| Writes-follow-reads | Your writes are ordered after writes you have read | A reply to a comment that other replicas do not have yet |

Common implementations, cheapest first:

- **Route by recency.** Read a user's own recently modified data from the leader and everything else from followers.
- **Carry a position token.** The session remembers the LSN, GTID, or version vector of its last write and reads only from replicas that have applied at least that position, falling back to the leader otherwise. MongoDB's causally consistent sessions and CockroachDB's follower reads are built-in forms of this.
- **Stick to one replica.** Pinning a session to one replica gives monotonic reads. If that replica fails, the session must move to a replica that is at least as far ahead.

These guarantees apply to one session only and say nothing about what other clients observe. That is what makes them cheap. [Client-Side Consistency](client-side-consistency.html#session-guarantees) covers enforcement with version vectors, and [Consensus and Coordination](consensus-and-coordination.html#consistency-models) places them in the consistency hierarchy.

```python
# Read-your-writes by tracking the session's last-write LSN.
class Session:
    def __init__(self, leader, followers):
        self.leader, self.followers = leader, followers
        self.last_write_lsn = 0

    def write(self, key, value):
        self.last_write_lsn = self.leader.write(key, value)  # leader returns commit LSN

    def read(self, key):
        for f in self.followers:
            if f.replay_lsn() >= self.last_write_lsn:
                return f.read(key)
        return self.leader.read(key)   # no follower has caught up yet
```

## Which Nodes Hold a Key

A leaderless store with 50 nodes and $N = 3$ needs a rule that turns a key into three nodes, and that every coordinator can evaluate without asking anyone. `hash(key) mod n` is such a rule, but a bad one: going from 4 servers to 5 changes the answer for 80% of all keys, and each of those keys has to be copied.

**Consistent hashing** (Karger et al., 1997) hashes servers onto the same circle as keys. A key belongs to the first server clockwise from it, and its other replicas are the next *distinct* servers after that, usually chosen in different racks. A new server takes over only the arcs just before its own points, so about $1/n$ of the keys move, all of them to the newcomer.

With one point per server the arcs are very uneven, and a departing server dumps its whole load on one neighbour. **Virtual nodes** fix both by giving each server many points. The relative spread of load falls roughly as $1/\sqrt{V}$ for $V$ points per server: about 33% at 8 points and 12% at 64, in a simulation of ten servers.

{% include lab.html id="consistent-hashing" title="Consistent hashing with virtual nodes" caption="Add a server and compare the two bars under Keys that changed server: the ring moves about one key in n, modulo hashing moves most of them. The dark outer band marks the arcs that changed hands. Then set virtual nodes to 1 to see how uneven the shares become. Click an arc to remove its server." %}

Cassandra 4.0 and later default to 16 virtual nodes per server with an allocation algorithm that places them evenly, because more points per server also means more neighbours to stream from and a higher chance that some pair of failures hits a common range. DynamoDB, Kafka and most distributed SQL databases use explicit partition maps instead, which take a metadata service to maintain but allow single partitions to be moved or split. For load balancers that use the same idea, see [Service Discovery](service-discovery.html#load-balancing-after-discovery).

## Replica Placement

Where the copies live determines which failures the system survives and what latency users see. Put replicas in **independent failure domains** and weigh that against the latency cost of distance.

| Domain | Survives | Replication latency | Typical use |
|--------|----------|---------------------|-------------|
| Different hosts and racks | Host, top-of-rack switch, or power-feed failure | Tens to hundreds of microseconds | Minimum for any replicated store (HDFS rack awareness, Kubernetes topology spread) |
| Availability zones in one region | Loss of a datacenter | Usually around 1 ms or less; a few ms at most | Synchronous or quorum replication |
| Regions | Loss of a whole region | Tens to hundreds of ms | Async disaster-recovery copies, local reads, or multi-leader/consensus with leader pinning |

Quorum systems should also make the quorum span failure domains. With three replicas in three zones and $W = 2$, losing one zone leaves every key writable and readable. Cassandra's `NetworkTopologyStrategy` places replicas by rack and DC for this reason.

```mermaid
flowchart TD
    subgraph P["Primary region"]
        subgraph a["Zone a"]
            r1[(Leader)]
        end
        subgraph b["Zone b"]
            r2[(Sync standby)]
        end
        subgraph c["Zone c"]
            r3[(Async read replica)]
        end
    end
    subgraph D["DR region"]
        r4[(Async replica:<br/>DR and local reads)]
    end
    r1 -->|sync| r2
    r1 -->|async| r3
    r1 -.->|async, cross-region| r4
```

The layout shown is a common single-leader production setup: a leader and a synchronous standby in two zones (a zone failure loses no data), an asynchronous replica in a third zone for read scaling, and an asynchronous replica in a second region for disaster recovery.

## Failover and Failback

When the leader of a single-leader system fails, a follower has to be promoted. Failover is the most dangerous routine operation in replication: it happens rarely, it happens under stress, and it has many edge cases. Consensus-based systems run it inside the protocol. Everything else relies on an external orchestrator such as **Patroni** or **CloudNativePG** for PostgreSQL, **Orchestrator** or InnoDB Cluster for MySQL, or Sentinel for Redis/Valkey. (The original `openark/orchestrator` repository is archived; Percona keeps a fork.)

```mermaid
stateDiagram-v2
    [*] --> Healthy
    Healthy --> Suspected: heartbeats missed
    Suspected --> Healthy: leader responds
    Suspected --> Fencing: timeout confirmed
    Fencing --> Promoting: old leader fenced<br/>(lease revoked, epoch bumped)
    Promoting --> Rerouting: most up-to-date<br/>follower promoted
    Rerouting --> Healthy: clients and followers<br/>follow new leader
    Healthy --> Rejoining: old leader returns
    Rejoining --> Healthy: resynced as follower
```

1. **Detect the failure.** No failure detector is perfect in an asynchronous network (see [Failure Detection](failure-detection.html)), so systems use heartbeat timeouts, typically tens of seconds. A short timeout mistakes a GC pause or network blip for a crash. A long one extends the outage.
2. **Fence the old leader.** Before a new leader starts accepting writes, make sure the old one cannot. Options: let its lease expire (Patroni's leader key in etcd or Consul has a TTL, and a primary that cannot renew it demotes itself), bump an **epoch** or fencing token that storage rejects when stale, or cut power (STONITH, "shoot the other node in the head").
3. **Choose the new leader.** Pick the follower with the highest applied log position to minimize lost writes. With synchronous or quorum commit, promote a replica known to hold every committed write.
4. **Reroute clients.** Point writers at the new leader through a virtual IP, a proxy (HAProxy, PgBouncer, ProxySQL), DNS, or [service discovery](service-discovery.html). Clients holding connections to the old leader must be disconnected.

### How Failover Goes Wrong

<figure class="fig">
<svg viewBox="0 0 720 268" role="img" aria-label="Logs of a leader and two followers at the moment the leader dies. The leader has acknowledged up to position 8, follower A has 7, follower B has 5.">
  <text class="th" x="10" y="66">Old leader</text>
  <rect class="w8" x="120" y="44" width="42" height="34" rx="3"/>
  <text x="141" y="66" text-anchor="middle">1</text>
  <rect class="w8" x="166" y="44" width="42" height="34" rx="3"/>
  <text x="187" y="66" text-anchor="middle">2</text>
  <rect class="w8" x="212" y="44" width="42" height="34" rx="3"/>
  <text x="233" y="66" text-anchor="middle">3</text>
  <rect class="w8" x="258" y="44" width="42" height="34" rx="3"/>
  <text x="279" y="66" text-anchor="middle">4</text>
  <rect class="w8" x="304" y="44" width="42" height="34" rx="3"/>
  <text x="325" y="66" text-anchor="middle">5</text>
  <rect class="w8" x="350" y="44" width="42" height="34" rx="3"/>
  <text x="371" y="66" text-anchor="middle">6</text>
  <rect class="w8" x="396" y="44" width="42" height="34" rx="3"/>
  <text x="417" y="66" text-anchor="middle">7</text>
  <rect class="w2" x="442" y="44" width="42" height="34" rx="3"/>
  <text x="463" y="66" text-anchor="middle">8</text>
  <text class="th" x="10" y="124">Follower A</text>
  <rect class="w1" x="120" y="102" width="42" height="34" rx="3"/>
  <text x="141" y="124" text-anchor="middle">1</text>
  <rect class="w1" x="166" y="102" width="42" height="34" rx="3"/>
  <text x="187" y="124" text-anchor="middle">2</text>
  <rect class="w1" x="212" y="102" width="42" height="34" rx="3"/>
  <text x="233" y="124" text-anchor="middle">3</text>
  <rect class="w1" x="258" y="102" width="42" height="34" rx="3"/>
  <text x="279" y="124" text-anchor="middle">4</text>
  <rect class="w1" x="304" y="102" width="42" height="34" rx="3"/>
  <text x="325" y="124" text-anchor="middle">5</text>
  <rect class="w1" x="350" y="102" width="42" height="34" rx="3"/>
  <text x="371" y="124" text-anchor="middle">6</text>
  <rect class="w1" x="396" y="102" width="42" height="34" rx="3"/>
  <text x="417" y="124" text-anchor="middle">7</text>
  <text class="th" x="10" y="182">Follower B</text>
  <rect class="w1" x="120" y="160" width="42" height="34" rx="3"/>
  <text x="141" y="182" text-anchor="middle">1</text>
  <rect class="w1" x="166" y="160" width="42" height="34" rx="3"/>
  <text x="187" y="182" text-anchor="middle">2</text>
  <rect class="w1" x="212" y="160" width="42" height="34" rx="3"/>
  <text x="233" y="182" text-anchor="middle">3</text>
  <rect class="w1" x="258" y="160" width="42" height="34" rx="3"/>
  <text x="279" y="182" text-anchor="middle">4</text>
  <rect class="w1" x="304" y="160" width="42" height="34" rx="3"/>
  <text x="325" y="182" text-anchor="middle">5</text>
  <path class="s2" d="M94 55L106 67M94 67L106 55"/>
  <text class="t2" x="510" y="58">8 was acknowledged and exists</text>
  <text class="t2" x="510" y="75">nowhere else: lost on failover</text>
  <text class="th" x="464" y="124">promote this one</text>
  <text class="t2" x="372" y="182">promoting this one would lose 6 to 8</text>
  <text class="t2" x="10" y="24">Write position (LSN)</text>
  <path class="grid" d="M10 214L710 214"/>
  <text class="t2" x="10" y="238">If the old leader comes back it still holds 8 and may accept more, so it must be</text>
  <text class="t2" x="10" y="256">fenced first, then rewound to 7, before it can follow the new leader.</text>
</svg>
<figcaption>Asynchronous failover. The loss is whatever the best surviving follower had not yet received, so the replication lag at the moment of the crash is the recovery point.</figcaption>
</figure>

- **Lost writes.** Under asynchronous replication, writes acknowledged by the old leader but not yet shipped disappear when a less advanced follower is promoted. In a 2012 GitHub incident, an out-of-date MySQL follower was promoted and reissued auto-increment primary keys that were already referenced in Redis, which exposed some private data to the wrong users.
- **Split brain.** Without fencing, the old and new leaders both accept writes, and one history must later be discarded or reconciled by hand.
- **Flapping.** An aggressive timeout under heavy load triggers a failover, the new leader is just as overloaded, and leadership moves back and forth while no work gets done. Rate-limit automatic failovers.
- **Stranded consumers.** CDC pipelines and logical subscribers attached to the old primary break unless their replication slots were synchronized. This is the gap PostgreSQL 17 failover slots close.

### Failback

**Failback** returns leadership to the original or preferred node. The recovered node rejoins as a follower first. If its log diverged (it accepted writes the new leader never saw), it has to be rewound (`pg_rewind`) or rebuilt. Only then, and during a quiet period, should it be promoted back. Many teams automate failover but leave failback manual, because each leadership change is a disruption and the new leader is usually fine where it is.

```python
# Orchestrator-driven failover with an epoch-based fencing token.
class FailoverController:
    def __init__(self, followers, coord):
        self.followers = followers
        self.coord = coord          # linearizable store (etcd/ZooKeeper) holding the epoch

    def on_leader_suspected(self):
        if not self._confirm_dead():            # re-check across the timeout window
            return
        epoch = self.coord.increment("leader_epoch")   # atomic; old leader's epoch is now stale
        candidate = max(self.followers, key=lambda f: f.applied_lsn())
        candidate.promote(epoch=epoch)          # storage rejects writes carrying an older epoch
        self._repoint_clients(candidate)
```

## Replication Lag

**Replication lag** is the delay between a write committing on the leader and becoming visible on a replica. Under normal load it is milliseconds. Large transactions, long-running queries on the replica, network trouble, or a single-threaded apply process can stretch it to minutes, and that is when the session anomalies above become visible to users.

Track lag in two forms:

- **Time lag:** how many seconds the replica is behind. Easy to state as an SLO ("replicas within 1 s").
- **Position lag:** how many WAL bytes, binlog events, or offsets the replica has not applied. It shows a growing backlog before time lag does.

| Signal | System | Notes |
|--------|--------|-------|
| `write_lag`, `flush_lag`, `replay_lag` in `pg_stat_replication` | PostgreSQL (on the primary) | Time lag at each stage for each standby |
| `pg_wal_lsn_diff(pg_current_wal_lsn(), replay_lsn)` | PostgreSQL | Byte lag for each standby |
| `pg_replication_slots.wal_status`, retained WAL | PostgreSQL | An abandoned slot retains WAL until the disk fills; cap it with `max_slot_wal_keep_size` |
| `Seconds_Behind_Source` from `SHOW REPLICA STATUS` | MySQL 8.0.22+ (formerly `Seconds_Behind_Master`) | See the caveat below |
| Heartbeat table (for example `pt-heartbeat`) | MySQL, any database | The leader writes a timestamp every second; lag is the replica's age of that row |
| `UnderReplicatedPartitions`, `UnderMinIsrPartitionCount` | Kafka | ISR shrinkage; partitions under the minimum reject `acks=all` writes |
| Replication connection status | All | A dead link can look like zero lag |

**The `Seconds_Behind_Source` caveat.** MySQL computes it from the timestamp of the last event the applier (SQL) thread executed from the relay log. If the receiver (I/O) thread stalls, for example because of a network problem, the applier drains the relay log and the value drops to 0 while the replica falls further and further behind. The value is NULL when replication is stopped. Always check `Replica_IO_Running` and `Replica_SQL_Running`, and prefer a heartbeat table for real end-to-end lag.

```python
# Lag monitor: alert on a dead link first, then on byte or time lag.
def check_replicas(leader, replicas, max_bytes, max_seconds):
    head = leader.current_lsn()
    alerts = []
    for r in replicas:
        if not r.replication_connected():
            alerts.append(f"{r.id}: replication link down")   # would otherwise read as 0 lag
            continue
        if (lag := head - r.replay_lsn()) > max_bytes:
            alerts.append(f"{r.id}: {lag} bytes behind")
        if (secs := r.replay_lag_seconds()) > max_seconds:
            alerts.append(f"{r.id}: {secs:.1f}s behind")
    return alerts
```

Lag also drives routing policy. Send consistency-sensitive reads to the leader or to replicas below a lag threshold, take badly lagging replicas out of the read pool, and set a minimum in-sync replica count (Kafka `min.insync.replicas`, MySQL semi-sync wait count, PostgreSQL `ANY k`) so the leader refuses writes instead of silently weakening durability.

## Conflict Handling

Once more than one node accepts writes to the same key (multi-leader or leaderless), two clients can update that key concurrently, and each replica may see the updates in a different order. There is no way to design this away. The only choice is which resolution policy to use.

### Detecting Concurrency with Version Vectors

<figure class="fig">
<svg viewBox="0 0 740 262" role="img" aria-label="Two replicas exchanging versions of one key. Version vectors identify the concurrent pair and the later write that replaces both.">
  <text x="8" y="75">Replica A</text>
  <path class="edge" d="M92 70L730 70"/>
  <text x="8" y="195">Replica B</text>
  <path class="edge" d="M92 190L730 190"/>
  <circle class="f1" cx="140" cy="70" r="7"/>
  <text class="tm" x="140" y="36" text-anchor="middle">cart={ham}</text>
  <text class="t2" x="140" y="53" text-anchor="middle">A1</text>
  <path class="edge" d="M150 74L232.551 179.588"/>
  <path class="head" d="M236.0 184.0L234.1 176.2L228.9 180.3Z"/>
  <circle class="f8" cx="240" cy="190" r="7"/>
  <text class="tm" x="240" y="218" text-anchor="middle">copy</text>
  <text class="t2" x="240" y="236" text-anchor="middle">A1</text>
  <circle class="f1" cx="330" cy="70" r="7"/>
  <text class="tm" x="330" y="36" text-anchor="middle">{ham, eggs}</text>
  <text class="t2" x="330" y="53" text-anchor="middle">A2</text>
  <circle class="f2" cx="330" cy="190" r="7"/>
  <text class="tm" x="330" y="218" text-anchor="middle">{ham, jam}</text>
  <text class="t2" x="330" y="236" text-anchor="middle">A1 B1</text>
  <path class="edge" d="M340 76L491.396 180.812"/>
  <path class="head" d="M496.0 184.0L491.9 177.2L488.1 182.5Z"/>
  <path class="edge" d="M340 184L491.396 79.1876"/>
  <path class="head" d="M496.0 76.0L488.1 77.5L491.9 82.8Z"/>
  <circle class="f4" cx="500" cy="70" r="7"/>
  <circle class="f4" cx="500" cy="190" r="7"/>
  <text class="th" x="500" y="36" text-anchor="middle">two siblings kept</text>
  <text class="t2" x="500" y="53" text-anchor="middle">A2 | A1 B1</text>
  <circle class="f3" cx="650" cy="70" r="7"/>
  <text class="tm" x="650" y="36" text-anchor="middle">{ham, eggs, jam}</text>
  <text class="t2" x="650" y="53" text-anchor="middle">A3 B1</text>
  <text class="th" x="500" y="218" text-anchor="middle">two siblings kept</text>
  <text class="t2" x="500" y="236" text-anchor="middle">A2 | A1 B1</text>
  <path class="s4 dash" d="M330 84L330 176"/>
  <text class="t2" x="338" y="134">concurrent</text>
  <text class="t2" x="650" y="96" text-anchor="middle">merge covers both</text>
</svg>
<figcaption>“A2” means “includes two writes accepted by A”. Compare <code>A2</code> with <code>A1 B1</code>: the first is ahead on A, the second on B, so neither has seen the other. The merged write <code>A3 B1</code> is at least as large in every position and replaces both. Comparing wall-clock times would have silently dropped one item.</figcaption>
</figure>

Resolving a conflict requires first telling a **concurrent** write apart from a **sequential** update. Wall-clock timestamps cannot do this: clocks are not synchronized, and a timestamp order says nothing about whether one writer had seen the other's value. A **version vector** holds one counter per replica:

- A replica increments its own counter for each write it accepts.
- Each value carries the vector of writes it reflects.
- Compare two vectors component by component. If every entry of $A$ is at least the matching entry of $B$ and one is greater, $A$ descends from $B$ and cleanly replaces it. If neither dominates, the writes are concurrent.

Dynamo used vector clocks, and Riak uses **dotted version vectors**, a refinement that stops the number of siblings from growing without bound. **Cassandra does not use vector clocks.** Each cell carries a write timestamp and the highest timestamp wins, so Cassandra is last-write-wins at cell granularity. The happens-before relation behind all of this is covered in [Distributed Systems Theory](../advanced/distributed-systems-theory/#time-and-clocks).

```python
def relation(a: dict, b: dict) -> str:
    """Compare two version vectors ({replica_id: counter})."""
    keys = a.keys() | b.keys()
    a_ge = all(a.get(k, 0) >= b.get(k, 0) for k in keys)
    b_ge = all(b.get(k, 0) >= a.get(k, 0) for k in keys)
    if a_ge and b_ge:
        return "equal"
    if a_ge:
        return "a_after_b"
    if b_ge:
        return "b_after_a"
    return "concurrent"          # a genuine conflict

def merge_vectors(a: dict, b: dict) -> dict:
    return {k: max(a.get(k, 0), b.get(k, 0)) for k in a.keys() | b.keys()}
```

### Resolution Strategies

| Strategy | How it resolves | Data loss? | Suitable for |
|----------|-----------------|-----------|--------------|
| Last-write-wins (LWW) | Highest timestamp wins | Yes, silently; clock skew can pick the "older" write | Caches, metrics, immutable-once-written data |
| Designated winner | A fixed site or priority wins | Yes, for the losing sites | Simple primary/secondary region setups |
| Siblings | Store every concurrent version and return them all on the next read | No; the application or user chooses | Shopping carts, documents (Riak's model) |
| Application merge | Custom merge function run on conflict | Depends on the function | Domain-specific records |
| CRDTs | Data types whose merge is commutative, associative, and idempotent | No; replicas converge automatically | Counters, sets, maps, collaborative text |

**CRDTs** (conflict-free replicated data types) make convergence a property of the data type. Any two replicas that have received the same set of updates reach the same state, in any order, with no coordination. Grow-only and PN counters, observed-remove sets, LWW registers, and sequence CRDTs for text are the standard building blocks. They underlie collaborative editors (Automerge, Yjs), Redis Enterprise active-active databases, and Riak data types. The cost is modeling data as CRDTs and carrying extra metadata. [Client-Side Consistency](client-side-consistency.html#crdts-conflict-free-replicated-data-types) covers how they work.

In practice, **avoid concurrent writes to the same key where possible**. Route all writes for a given record to one home region (partition users by region, for example) so conflicts are rare. Where concurrent writes are unavoidable, prefer CRDTs or siblings over LWW for user data. Use LWW only where losing one of two concurrent values does no harm.

## Choosing a Strategy

```mermaid
flowchart TD
    Q1{"Do writes need to be local<br/>in several regions, or offline?"}
    Q1 -->|no| Q2{"Must failover be automatic<br/>and lossless without an<br/>external orchestrator?"}
    Q1 -->|yes| Q3{"Must every write be<br/>linearizable?"}
    Q2 -->|no| SL["Single-leader, semi-sync<br/>+ orchestrator + fencing<br/>(PostgreSQL + Patroni, MySQL)"]
    Q2 -->|yes| CR["Consensus replication<br/>(CockroachDB, YugabyteDB, etcd)"]
    Q3 -->|yes| CG["Geo-distributed consensus<br/>with leader pinning<br/>(pay a cross-region RTT per write)"]
    Q3 -->|no| Q4{"Mostly keyed writes, availability<br/>above all, tunable reads?"}
    Q4 -->|yes| LL["Leaderless quorum<br/>(Cassandra, ScyllaDB)"]
    Q4 -->|no| ML["Multi-leader<br/>+ CRDTs or siblings"]
```

**Default to a single leader.** It is the simplest correct design, it suits most applications, and its failure modes are well understood. Every other branch of the diagram buys something specific at a price: consensus replication buys lossless automatic failover for a majority round trip per write, multi-leader buys local writes in every region for conflict handling you must design, and leaderless quorums buy write availability for scheduled repair and weaker reads. Whichever you choose, measure lag, fence on failover, and never drop concurrent writes to user data silently.

## See also

- [Consensus & Coordination](consensus-and-coordination.html): consistency models, quorums, Paxos and Raft
- [Client-Side Consistency](client-side-consistency.html): offline clients, CRDTs and session guarantees
- [Replication & Consensus](../technology/database-design/replication-and-consensus.html): PostgreSQL and MySQL replication in operational detail
- [Distributed Systems Theory](../advanced/distributed-systems-theory/): formal consistency models and logical clocks
