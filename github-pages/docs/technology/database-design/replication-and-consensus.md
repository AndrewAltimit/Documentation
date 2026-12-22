---
layout: docs
title: "Database Design: Replication & Consensus"
description: "How databases keep several copies in step: physical and logical replication, what a commit waits for, reading from lagging replicas, safe failover, and quorums."
permalink: /docs/technology/database-design/replication-and-consensus.html
---

Keeping a second copy of a database is easy. The hard parts are the questions that follow. What has "committed" promised if the primary dies a second later? What may a replica show a user who has just saved a form? Who is in charge after a network fault? This page answers them for real databases, mostly with PostgreSQL and Cassandra as examples. By the end you should be able to choose a commit setting, read from replicas without confusing users, and spot a failover plan that can lose or fork data.

The general theory lives in the distributed-systems section: [Replication Strategies](../../distributed-systems/replication-strategies.html) for the design space and [Consensus & Coordination](../../distributed-systems/consensus-and-coordination.html) for the protocols and their proofs.

## Replication Topologies

The first question is who may accept a write.

| Topology | Accepts writes | Conflicting writes | Examples |
|---|---|---|---|
| **Single leader** | One node | Impossible: the leader puts all writes in order | PostgreSQL, MySQL, SQL Server, MongoDB replica sets |
| **Consensus groups** | One elected leader per partition | Impossible within a partition | CockroachDB, TiDB, YugabyteDB, Spanner, DynamoDB (one region) |
| **Certification** | Any node, but commits are globally ordered | Detected at commit; the later transaction is aborted | MySQL Group Replication (multi-primary mode), Galera |
| **Multi-leader** | One node per region, replicating afterwards | Found later, then resolved | EDB Postgres Distributed, pgactive, CouchDB, DynamoDB global tables (default mode) |
| **Leaderless** | Any $W$ of the key's $N$ replicas | Found at read time, resolved by version | Cassandra, ScyllaDB, Riak |

**Single leader** is the default because replicas can never disagree about *what* happened, only about *how far* they have got. The leader limits write throughput, and losing it requires a failover.

**Multi-leader** lets every region write at local speed and keep working alone. The price is that two regions can both accept a change to the same row and both report success. Last-write-wins then discards one of them silently, and which one depends on clocks. Merging needs data types designed for it ([CRDTs](../../distributed-systems/client-side-consistency.html#crdts-conflict-free-replicated-data-types)) or application code. If you need several writable regions, first try giving each row a *home region* and sending its writes there.

## Streaming vs. Logical Replication

A leader can describe its changes as bytes or as rows.

```mermaid
flowchart LR
    W["Primary WAL"] -->|"block 4217, offset 96:<br/>these bytes"| PS["Physical standby<br/>identical files"]
    W --> DEC["Logical decoding"]
    DEC -->|"INSERT orders<br/>(id = 42, ...)"| SUB["Subscriber, Kafka,<br/>search index, warehouse"]
```

| | Physical (streaming) | Logical |
|---|---|---|
| Unit replicated | The whole cluster | Chosen tables, rows or columns |
| Versions | Same major version | Can differ |
| Replica is writable | No | Yes, it is an independent database |
| Schema changes | Included | Not in PostgreSQL: apply them on both sides |
| Best for | High availability, read replicas | Upgrades with little downtime, change data capture, consolidation |

### Physical (Streaming) Replication

The primary sends its [write-ahead log](storage-internals.html), the record it already keeps for crash recovery, and the standby replays it for ever. The standby's files are byte-for-byte copies, so it can be promoted within seconds and can serve read-only queries meanwhile. PostgreSQL streaming replication and SQL Server availability groups work this way. MySQL does not. Its replicas apply the **binary log**, which describes row changes, so even its high-availability replicas are logical copies.

A **replication slot** makes the primary keep WAL until a given consumer has received it. The risk is a consumer that never returns: the primary keeps WAL until its disk is full and then stops. Set `max_slot_wal_keep_size`, and from PostgreSQL 18 `idle_replication_slot_timeout`, and alert on this query:

```sql
SELECT slot_name, slot_type, active,
       pg_size_pretty(pg_wal_lsn_diff(pg_current_wal_lsn(), restart_lsn)) AS retained
FROM pg_replication_slots
ORDER BY pg_wal_lsn_diff(pg_current_wal_lsn(), restart_lsn) DESC NULLS LAST;
```

### Logical Replication

**Logical decoding** turns WAL back into row changes, grouped by transaction and sent in commit order.

```sql
-- Source
CREATE PUBLICATION orders_pub FOR TABLE orders, order_items;

-- Destination, which may run a newer major version
CREATE SUBSCRIPTION orders_sub
  CONNECTION 'host=source dbname=shop user=repl'
  PUBLICATION orders_pub;
```

Two things surprise people. Each table needs a primary key or another *replica identity*, or updates and deletes on it fail at the source. And because the subscriber is an ordinary writable database, a local row can collide with an incoming one, which stops replication until someone resolves it.

| PostgreSQL | What it added |
|---|---|
| 16 | Decoding from a standby, parallel apply of large transactions, `origin = none` to stop loops in two-way setups |
| 17 | Failover slots, so logical consumers survive a primary failover; `pg_createsubscriber`, which turns a physical standby into a subscriber without copying the data again |
| 18 | Parallel streaming by default, apply conflicts counted in `pg_stat_subscription_stats` |
| 19 (November 2026) | Synchronizing sequence values on request; turning logical decoding on without a restart |

Sequences deserve a warning. Before version 19 they were not replicated at all, so a switch-over to the subscriber handed out ids that already existed. In 19 they are copied when you run `ALTER SUBSCRIPTION ... REFRESH SEQUENCES`, not continuously. Run it just before the switch.

Sending the logical stream to other systems is **change data capture** (CDC), and Debezium is the usual open-source tool. It exposes your table layout to every consumer. For events meant as a contract between services, use the [outbox pattern](distributed-transactions.html#the-outbox-pattern).

## Synchronous vs. Asynchronous Replication

When a client sees `COMMIT` succeed, how many failures will that commit survive? It depends on which moment the primary waits for.

<figure class="fig fig--wide">
<svg viewBox="0 0 760 316" role="img" aria-label="Path of a commit through primary and standby. The primary flushes WAL to disk, sends it, the standby writes it to the operating system, flushes it to disk and replays it. Each synchronous_commit setting answers the client at a different moment.">
  <defs><marker id="sc-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="8" y="46">Primary</text><text class="th" x="8" y="126">Standby</text>
  <path class="axis" d="M96 42H750"/><path class="axis" d="M96 122H750"/>
  <rect class="w1" x="104" y="24" width="86" height="36" rx="5"/><text x="147" y="47" text-anchor="middle">COMMIT</text>
  <rect class="w1" x="214" y="24" width="104" height="36" rx="5"/><text x="266" y="47" text-anchor="middle">WAL flushed</text>
  <path class="edge" d="M318 60L372 102" marker-end="url(#sc-a)"/><text class="t2" x="356" y="78">network</text>
  <rect class="w3" x="376" y="104" width="96" height="36" rx="5"/><text x="424" y="127" text-anchor="middle">received</text>
  <rect class="w3" x="502" y="104" width="96" height="36" rx="5"/><text x="550" y="127" text-anchor="middle">flushed</text>
  <rect class="w3" x="628" y="104" width="96" height="36" rx="5"/><text x="676" y="127" text-anchor="middle">replayed</text>
  <path class="grid dash" d="M147 62V174M266 62V174M424 142V174M550 142V174M676 142V174"/>
  <text class="th" x="8" y="194">Setting</text><text class="tm" x="147" y="194" text-anchor="middle">off</text><text class="tm" x="266" y="194" text-anchor="middle">local</text><text class="tm" x="424" y="194" text-anchor="middle">remote_write</text><text class="tm" x="550" y="194" text-anchor="middle">on</text><text class="tm" x="676" y="194" text-anchor="middle">remote_apply</text>
  <text class="th" x="8" y="232">Then a loss</text><text class="th" x="8" y="250">requires</text>
  <text class="t2" x="147" y="232" text-anchor="middle">primary</text><text class="t2" x="147" y="250" text-anchor="middle">crash</text>
  <text class="t2" x="266" y="232" text-anchor="middle">primary's</text><text class="t2" x="266" y="250" text-anchor="middle">disk lost</text>
  <text class="t2" x="424" y="232" text-anchor="middle">primary lost and</text><text class="t2" x="424" y="250" text-anchor="middle">standby OS crash</text>
  <text class="t2" x="550" y="232" text-anchor="middle">both disks</text><text class="t2" x="550" y="250" text-anchor="middle">lost</text>
  <text class="t2" x="676" y="232" text-anchor="middle">both disks</text><text class="t2" x="676" y="250" text-anchor="middle">lost</text>
  <text class="th" x="8" y="290">Also</text><text class="t2" x="676" y="282" text-anchor="middle">standby reads</text><text class="t2" x="676" y="300" text-anchor="middle">see the commit</text>
  <path class="edge" d="M104 290H590" marker-end="url(#sc-a)"/><text class="t2" x="347" y="306" text-anchor="middle">later answer, stronger promise</text>
</svg>
<figcaption>PostgreSQL's <code>synchronous_commit</code> levels, with the event that can still destroy an acknowledged commit. <code>remote_write</code>, <code>on</code> and <code>remote_apply</code> have this meaning only when <code>synchronous_standby_names</code> is set. Without it, <code>on</code> behaves like <code>local</code>, which is the default installation.</figcaption>
</figure>

Waiting for *every* standby makes one slow machine stop all writes. Waiting for any one of several does not:

```sql
ALTER SYSTEM SET synchronous_standby_names = 'ANY 1 (s1, s2, s3)';
SELECT pg_reload_conf();

-- Per transaction: relax it for data you can afford to lose
BEGIN;
SET LOCAL synchronous_commit = 'local';
INSERT INTO page_views (url, seen_at) VALUES ('/pricing', now());
COMMIT;
```

The added latency is one round trip plus one flush at the fastest standby: around a millisecond between zones of one region, and at least the speed-of-light delay between regions.

Two behaviours to know before an incident:

- **PostgreSQL waits for ever.** With no synchronous standby reachable, commits hang. If you cancel one, PostgreSQL warns that the transaction has *already committed locally* but may not have been replicated. The client must not treat that as a rollback.
- **MySQL gives up.** Semi-synchronous replication falls back to asynchronous after `rpl_semi_sync_source_timeout`, 10 seconds by default. Writes continue, and the durability promise is gone without an error.

**How much can asynchronous replication lose?** Whatever had not been shipped. A primary writing 20 MB of WAL per second with 300 ms of lag has 6 MB of acknowledged commits that exist nowhere else.

## Read Replicas & Replication Lag

Replicas add read capacity but answer from the past. Lag is usually milliseconds. It grows to seconds or minutes during bulk loads, after a large transaction, or when a long query on the standby blocks replay (PostgreSQL lets it do so for up to `max_standby_streaming_delay`, 30 seconds by default).

<figure class="fig">
<svg viewBox="0 0 720 296" role="img" aria-label="Timeline. A user saves a name at log position 900 on the primary. Replica 1 has replayed to 900 and returns the new name. Replica 2 has replayed only to 850 and returns the old one. With a log position token, the read on replica 2 waits until it reaches 900.">
  <defs><marker id="rl-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="8" y="45">User</text><text class="th" x="8" y="115">Primary</text><text class="th" x="8" y="185">Replica 1</text><text class="th" x="8" y="255">Replica 2</text>
  <path class="axis" d="M90 40H712M90 110H712"/>
  <path class="s1" d="M90 180H226"/><path class="s3" d="M226 180H712"/><path class="s1" d="M90 250H560"/><path class="s3" d="M560 250H712"/>
  <circle class="f3" cx="160" cy="110" r="6"/><text class="t2" x="172" y="102">commit at LSN 900</text>
  <path class="edge" d="M130 40L156 102" marker-end="url(#rl-a)"/><text x="126" y="28" text-anchor="middle">save "Ada"</text>
  <path class="edge dash" d="M164 114L222 174" marker-end="url(#rl-a)"/><path class="edge dash" d="M164 112L552 245" marker-end="url(#rl-a)"/>
  <circle class="f3" cx="226" cy="180" r="6"/><text class="t2" x="236" y="200">replayed 900</text><circle class="f3" cx="560" cy="250" r="6"/><text class="t2" x="572" y="274">replayed 900</text>
  <path class="edge" d="M290 40V170" marker-end="url(#rl-a)"/><text x="290" y="28" text-anchor="middle">read: "Ada"</text>
  <path class="s2" d="M400 40V238" marker-end="url(#rl-a)"/><text x="400" y="28" text-anchor="middle">read: "Bob"</text><circle class="f2" cx="400" cy="250" r="6"/><text class="t2" x="400" y="274" text-anchor="middle">still at 850</text>
  <path class="edge" d="M500 40L500 238" marker-end="url(#rl-a)"/><rect class="hot" x="500" y="240" width="58" height="20" rx="3"/><text class="t2" x="529" y="278" text-anchor="middle">wait</text>
  <path class="edge" d="M566 240L640 48" marker-end="url(#rl-a)"/><text x="590" y="28" text-anchor="middle">read "at least 900": "Ada"</text>
</svg>
<figcaption>The second read went backwards in time, although each replica was behaving correctly. The third read carries the log position of the user's own write, so the lagging replica waits before answering.</figcaption>
</figure>

| Anomaly | What the user sees | Remedy |
|---|---|---|
| **Read-your-writes violated** | "I saved it and it's gone" | Send a log position with the read, or read from the primary for a few seconds after a write |
| **Monotonic reads violated** | A comment appears, then vanishes on refresh | Pin the session to one replica, or keep the highest position seen |
| **Consistent prefix violated** | An answer appears before its question | Keep causally related rows in the same partition |

Pinning by hashing the user id is simple and fixes only the second problem. The position token fixes the first two. PostgreSQL 19 supports it directly:

```sql
-- On the primary, after COMMIT has returned; keep the result in the user's session
SELECT pg_current_wal_insert_lsn();     -- e.g. 0/306EE20

-- On any standby, before the transaction that reads.
-- Returns success, timeout or not in recovery.
WAIT FOR LSN '0/306EE20' WITH (TIMEOUT '200ms', NO_THROW);
SELECT name FROM users WHERE id = 7;
```

On `timeout`, send the read to the primary. On older versions, compare the token with `pg_last_wal_replay_lsn()` yourself. MySQL's equivalent is `WAIT_FOR_EXECUTED_GTID_SET()`. [Client-Side Consistency](../../distributed-systems/client-side-consistency.html#session-guarantees) treats session guarantees in general.

**Measuring lag.** On the primary, `pg_stat_replication` gives `replay_lag` for each standby. On a standby, `now() - pg_last_xact_replay_timestamp()` is popular and misleading: on an idle system it grows although nothing is missing. Compare received and replayed positions first. In MySQL, use `Seconds_Behind_Source` from `SHOW REPLICA STATUS`.

## Consensus: Getting Distributed Nodes to Agree

Shipping a log does not say who may write to it. If the primary becomes unreachable and a standby is promoted, the old primary may only have been cut off, and now two nodes accept writes (**split brain**). **Consensus** protocols prevent this by requiring a majority for both decisions that matter:

1. **Who leads.** A node becomes leader only with votes from a majority, and each reign has a number (a *term* in Raft, a *ballot* in Paxos). Messages from an older reign are refused, so a deposed leader cannot do harm.
2. **What is committed.** An entry counts as committed only once a majority has stored it.

The two majorities always overlap, so any new leader's voters include someone who holds every committed entry. That one fact carries most of the safety argument.

### Raft

In Raft each log entry has an index and a term. A follower that hears nothing for a randomized time (150 to 300 ms in the paper) stands for election. Others vote for it only if its log is at least as up to date as theirs, which is how committed entries survive. The leader then forces its followers' logs to match its own.

Compared with asynchronous streaming replication, the differences are few and important:

| | Asynchronous primary/standby | Raft group |
|---|---|---|
| Acknowledged write can be lost in a failover | Yes | No |
| Choice of new leader | An external tool | Built in, by majority vote |
| Old leader after a partition | Keeps accepting writes until fenced | Cannot commit: it has no majority |
| Diverged log | `pg_rewind` or rebuild | The divergent tail is overwritten; it never contains acknowledged entries |
| Cost of a commit | Local flush | Local flush plus one round trip to the nearest majority |

A leader must also prove that it is still the leader before answering a linearizable *read*. Databases avoid a round trip per read with a **lease**: a period in which no other node may be elected, valid while clock drift stays bounded.

Databases that split data into many partitions run one group for each (CockroachDB's ranges, TiKV's regions), which spreads leadership over the cluster. The [Raft section](../../distributed-systems/consensus-and-coordination.html#raft) has the full protocol and a five-server cluster you can crash and partition.

### Paxos

Paxos (Lamport, 1998) proved that the problem was solvable, and Raft is close to its multi-decision form with a stable leader. It runs inside Spanner, DynamoDB's partitions, MySQL Group Replication and Cassandra's lightweight transactions. The [Paxos section](../../distributed-systems/consensus-and-coordination.html#paxos) steps through it.

### Why an Odd Number of Nodes?

A cluster of $n$ voters needs $\lfloor n/2 \rfloor + 1$ of them, so it survives $\lfloor (n-1)/2 \rfloor$ failures. Three nodes survive one failure. Four also survive one, wait for more acknowledgements, and add a machine that can break. Use three or five voters, and add read capacity with *non-voting* members.

Placement matters as much as the count. With two datacentres, one of them holds the majority, and losing that one stops the cluster. A small third site that only votes fixes this.

## Failover & High Availability

PostgreSQL and MySQL primaries do not elect successors. An external manager has to detect the failure, choose a standby, promote it and redirect clients. The danger is the moment when two nodes both believe they are primary.

<figure class="fig">
<svg viewBox="0 0 720 268" role="img" aria-label="Log positions of the old and new primary. They share history to position 900, where the standby is promoted. The old primary had also written 900 to 940, which was never shipped. pg_rewind copies the changed blocks from the new primary and discards that tail.">
  <defs><marker id="fo-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="8" y="66">Old primary</text><text class="t2" x="8" y="84">timeline 1</text>
  <text class="th" x="8" y="166">New primary</text><text class="t2" x="8" y="184">timeline 2</text>
  <rect class="w1" x="116" y="48" width="284" height="40"/><text x="258" y="73" text-anchor="middle">shared history</text>
  <rect class="w2" x="400" y="48" width="104" height="40"/><text x="452" y="73" text-anchor="middle">not shipped</text>
  <rect class="w1" x="116" y="148" width="284" height="40"/><text x="258" y="173" text-anchor="middle">shared history</text>
  <rect class="w3" x="400" y="148" width="304" height="40"/><text x="552" y="173" text-anchor="middle">writes since the promotion</text>
  <path class="axis dash" d="M400 26V212"/><text class="tm" x="400" y="20" text-anchor="middle">LSN 900: standby promoted</text>
  <text class="t2" x="514" y="64">Acknowledged to clients,</text><text class="t2" x="514" y="82">present on no other node.</text>
  <path class="edge" d="M452 92V142" marker-end="url(#fo-a)"/><text x="464" y="122">pg_rewind discards this tail</text>
  <text x="116" y="240">With a synchronous standby the unshipped block holds no acknowledged commit.</text>
  <text x="116" y="260">Without fencing it keeps growing, because clients can still reach the old node.</text>
</svg>
<figcaption>What a failover does to the log under asynchronous replication. The unshipped tail is the data loss, and its length is the lag at the moment of failure.</figcaption>
</figure>

1. **Detect.** A long garbage-collection pause, a stalled disk and a crash look identical from outside. Require several missed checks, seen by more than one observer.
2. **Fence.** Make sure the old primary *cannot* write before the new one starts: let its lease expire, block it at the proxy, or cut its power.
3. **Promote** the standby with the most WAL.
4. **Redirect** clients through a proxy, virtual IP or DNS. Libpq's `target_session_attrs=read-write` lets a client find the writable node in a list of hosts.
5. **Rejoin** the old primary as a standby after `pg_rewind` or a rebuild. Never simply start it again.

**Patroni** shows the standard design for PostgreSQL. It does not implement consensus. It stores a *leader key* with a time to live in etcd, Consul, ZooKeeper or the Kubernetes API, and that store's consensus guarantees one holder. The primary renews the key every 10 seconds and must stop accepting writes if it cannot. Standbys compete for the key once its 30 seconds have run out. With those defaults a crashed primary leaves you without writes for something like half a minute. Shorter values fail over sooner and also react to shorter network glitches.

| Database | Failover managers |
|---|---|
| PostgreSQL | Patroni, CloudNativePG (Kubernetes), repmgr, pg_auto_failover |
| MySQL | InnoDB Cluster (Group Replication plus MySQL Router), VTOrc inside Vitess. The original Orchestrator repository is archived, and Percona maintains a fork. |
| Managed | RDS and Aurora Multi-AZ, Cloud SQL, Azure Database: see [AWS Databases](../aws/databases.html) |

> **Replication is not a backup.** A bad `DELETE` reaches every replica within milliseconds. Only [point-in-time recovery](operations-and-monitoring.html#point-in-time-recovery-pitr) or a deliberately delayed standby helps then.
{: .warning }

## Quorum Reads & Writes

Leaderless stores avoid failover by having no leader. Every write goes to all $N$ replicas of the key and succeeds after $W$ acknowledgements. Every read asks the replicas and uses the first $R$ answers, keeping the one with the newest version. If

$$
W + R > N
$$

then any $R$ replicas and any $W$ replicas have at least one in common, so a read always meets the latest acknowledged write. With $N = 3$ and $W = R = 2$, the two groups have four places for three replicas. If $W + R \le N$, a read may meet only old copies. How often depends on a race between the write still travelling and the read.

{% include lab.html id="quorum" title="A write, then a read, against N replicas" caption="With W = R = 1 about 15% of immediate reads are stale, and a few milliseconds of delay removes most of that. Now tap replica 1 until it says missed write: the curve levels off at about a third and waiting no longer helps. Raise W and R to 2 and stale reads stop. Then set W to 3 with one replica down: the write fails, yet two replicas keep the new value." %}

The lab uses the delay model of *Probabilistically Bounded Staleness* (Bailis et al., 2012). Its numbers show what each setting buys. These are simulated values for one-way delays of 1 ms plus an exponential with a 4 ms mean:

| $N = 3$ | Write p50 / p99 | Read p50 / p99 | Stale, read at once | Survives for writes / reads |
|---|---|---|---|---|
| $W = 1$, $R = 1$ | 5 / 14 ms | 5 / 14 ms | 15% | 2 down / 2 down |
| $W = 2$, $R = 1$ | 9 / 20 ms | 5 / 14 ms | 5% | 1 down / 2 down |
| $W = 2$, $R = 2$ | 9 / 20 ms | 9 / 20 ms | 0 | 1 down / 1 down |
| $W = 3$, $R = 1$ | 14 / 34 ms | 5 / 14 ms | 0 | **0 down** / 2 down |

Two of three is the usual choice because it hides one slow or dead replica on both paths.

### Tuning the Knobs

In Cassandra and ScyllaDB, $N$ is the keyspace's replication factor and each statement chooses a **consistency level**. `ONE` waits for one replica, `QUORUM` for a majority of all replicas, and `LOCAL_QUORUM` for a majority in the coordinator's datacentre. With three replicas in each of two regions, `QUORUM` needs four of six and so crosses the ocean on every request. `LOCAL_QUORUM` needs two local ones. That makes `LOCAL_QUORUM` for reads and writes the common production setting: consistent within a region, and a little stale between regions.

DynamoDB is *not* leaderless, despite sharing part of its name with Amazon's 2007 Dynamo paper. Each partition has a Paxos-elected leader. Strongly consistent reads go to that leader, and eventually consistent reads may be served by any replica.

### The Catch: Quorums Aren't Quite Linearizable

Overlap guarantees that a read *meets* the last acknowledged write. It does not make several copies behave like one:

- **A failed write is not undone.** If only one of three replicas took the write, the client gets an error, and later reads may or may not return that value. Retry with the same data until it succeeds, and make writes idempotent.
- **Concurrent writes need a tiebreak.** Cassandra keeps the value with the highest timestamp and silently drops the other. A client whose clock runs a minute fast wins every conflict for that minute.
- **During a write, readers can disagree.** One client may already see the new value while another, starting later, still gets the old one. Blocking read repair narrows this.
- **Sloppy quorums do not overlap.** Riak can count a stand-in node towards $W$ when home replicas are unreachable, which keeps writes available and drops the guarantee.

Read repair and periodic anti-entropy repair bring replicas back together afterwards. For the few operations that need a true compare-and-set, such as claiming a username, Cassandra has Paxos-based lightweight transactions (`INSERT ... IF NOT EXISTS`), at several times the latency. If most operations need it, use a consensus-replicated database. [Replication Strategies](../../distributed-systems/replication-strategies.html#why-quorums-are-not-linearizable) goes further into both topics.

## Log-Based Cloud Storage

Classic replication sends the log to a second *database server*, which repeats all the work. Several cloud databases send it to a *storage service* instead:

<figure class="fig">
<svg viewBox="0 0 720 252" role="img" aria-label="Aurora: one writer sends redo log records to six storage copies, two in each of three zones, and a commit needs four acknowledgements. A read replica uses the same storage.">
  <defs><marker id="au-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="hot" x="90" y="14" width="200" height="52" rx="6"/><text class="th" x="190" y="37" text-anchor="middle">Writer</text><text class="t2" x="190" y="55" text-anchor="middle">SQL, locks, buffer pool</text>
  <rect class="box" x="430" y="14" width="200" height="52" rx="6"/><text class="th" x="530" y="37" text-anchor="middle">Read replica</text><text class="t2" x="530" y="55" text-anchor="middle">same storage, own cache</text>
  <path class="edge dash" d="M290 40H426" marker-end="url(#au-a)"/><text class="t2" x="358" y="32" text-anchor="middle">redo, to refresh cache</text>
  <path class="edge" d="M190 66V112" marker-end="url(#au-a)"/><text x="202" y="94">redo log records only, no data pages</text>
  <path class="edge" d="M530 112V70" marker-end="url(#au-a)"/><text class="t2" x="542" y="94">pages</text>
  <rect class="box" x="20" y="116" width="220" height="92" rx="6"/><rect class="box" x="250" y="116" width="220" height="92" rx="6"/><rect class="box" x="480" y="116" width="220" height="92" rx="6"/>
  <text class="t2" x="130" y="134" text-anchor="middle">Zone A</text><text class="t2" x="360" y="134" text-anchor="middle">Zone B</text><text class="t2" x="590" y="134" text-anchor="middle">Zone C</text>
  <rect class="w3" x="32" y="144" width="94" height="52" rx="4"/><rect class="w3" x="134" y="144" width="94" height="52" rx="4"/><rect class="w3" x="262" y="144" width="94" height="52" rx="4"/><rect class="w3" x="364" y="144" width="94" height="52" rx="4"/><rect class="box" x="492" y="144" width="94" height="52" rx="4"/><rect class="box" x="594" y="144" width="94" height="52" rx="4"/>
  <text x="79" y="175" text-anchor="middle">ack 1</text><text x="181" y="175" text-anchor="middle">ack 2</text><text x="309" y="175" text-anchor="middle">ack 3</text><text x="411" y="175" text-anchor="middle">ack 4</text><text class="t2" x="539" y="175" text-anchor="middle">late</text><text class="t2" x="641" y="175" text-anchor="middle">late</text>
  <text x="360" y="238" text-anchor="middle">Durable at 4 of 6. Losing a whole zone leaves exactly 4, so writes continue.</text>
</svg>
<figcaption>Amazon Aurora's write path. Storage nodes build the data pages from the log themselves. After losing a zone plus one more copy, three remain, which is still enough to read and rebuild (the read quorum is 3, and 4 + 3 &gt; 6).</figcaption>
</figure>

Adding a replica copies no data, and failover starts a new writer on storage that is already current. In normal running the writer knows which copies are up to date, so reads do not need a quorum. Neon makes the PostgreSQL WAL durable on three *safekeepers* through a Paxos-based protocol, and serves pages from separate *pageservers*. AlloyDB, Azure SQL Hyperscale and HorizonDB are relatives. The principle is the one used throughout this page: one ordered log, made durable by a quorum.

## See also

- [Consensus & Coordination](../../distributed-systems/consensus-and-coordination.html): Raft and Paxos in full, with a cluster to break.
- [Replication Strategies](../../distributed-systems/replication-strategies.html): version vectors, conflict resolution, and placement.
- [Distributed Transactions](distributed-transactions.html): committing across several replicated partitions.
- [Storage Engines & Recovery](storage-internals.html): the write-ahead log that replication ships.
- [Operations & Monitoring](operations-and-monitoring.html): backups, recovery drills and replica monitoring.
