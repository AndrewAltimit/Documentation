---
layout: docs
title: Database Design
description: "How databases store, find and protect data: modeling, indexing, transactions, storage engines, distribution and operations."
permalink: /docs/technology/database-design/
---

A file of JSON records works as a data store until two customers buy the last laptop at the same moment, the server dies halfway through a write, or someone asks for every product under \$50 among ten million. A database is the machinery that answers those problems, and these guides explain how each part of it works and how to design around it.

> **New to databases?** Read the [Database Crash Course](../database-crash-course.html) first. It covers tables, SQL, joins, indexes and transactions in one page.
{: .tip }

<figure class="fig fig--wide">
<svg viewBox="0 0 720 444" role="img" aria-label="Map of a database system from application to replicas, each part linked to its guide">
<defs><marker id="mp" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path class="head" d="M0 0L8 4L0 8z"/></marker></defs>
<rect class="box dash" x="150" y="14" width="390" height="406" rx="8"/>
<text x="162" y="34" class="t2">one database server</text>
<a href="orm-patterns.html"><rect class="w1" x="4" y="60" width="116" height="62" rx="6"/><text x="62" y="88" class="th" text-anchor="middle">Application</text><text x="62" y="107" class="t2" text-anchor="middle">ORM, pool</text></a>
<a href="modeling.html"><rect class="w3" x="170" y="50" width="350" height="56" rx="6"/><text x="345" y="75" class="th" text-anchor="middle">Schema: types, keys, constraints</text><text x="345" y="94" class="t2" text-anchor="middle">what may be stored</text></a>
<a href="indexing-and-queries.html"><rect class="hot" x="170" y="126" width="350" height="56" rx="6"/><text x="345" y="151" class="th" text-anchor="middle">Parser and planner</text><text x="345" y="170" class="t2" text-anchor="middle">SQL text to cheapest plan</text></a>
<a href="indexing-and-queries.html#scan-and-join-operators"><rect class="hot" x="170" y="202" width="350" height="56" rx="6"/><text x="345" y="227" class="th" text-anchor="middle">Executor and access paths</text><text x="345" y="246" class="t2" text-anchor="middle">scans, joins, index lookups</text></a>
<a href="transactions-and-concurrency.html"><rect class="w2" x="170" y="278" width="166" height="56" rx="6"/><text x="253" y="303" class="th" text-anchor="middle">Transactions</text><text x="253" y="322" class="t2" text-anchor="middle">locks, MVCC</text></a>
<a href="storage-internals.html#buffer-pool-your-databases-cache"><rect class="w4" x="354" y="278" width="166" height="56" rx="6"/><text x="437" y="303" class="th" text-anchor="middle">Buffer pool</text><text x="437" y="322" class="t2" text-anchor="middle">cached 8 KB pages</text></a>
<a href="storage-internals.html#write-ahead-logging-surviving-crashes"><rect class="w4" x="170" y="354" width="166" height="56" rx="6"/><text x="253" y="379" class="th" text-anchor="middle">Write-ahead log</text><text x="253" y="398" class="t2" text-anchor="middle">durable before data</text></a>
<a href="storage-internals.html"><rect class="w4" x="354" y="354" width="166" height="56" rx="6"/><text x="437" y="379" class="th" text-anchor="middle">Data files</text><text x="437" y="398" class="t2" text-anchor="middle">B+ trees, heaps, LSM</text></a>
<a href="replication-and-consensus.html"><rect class="w5" x="570" y="340" width="146" height="56" rx="6"/><text x="643" y="365" class="th" text-anchor="middle">Replicas</text><text x="643" y="384" class="t2" text-anchor="middle">consensus, failover</text></a>
<a href="distributed-transactions.html"><rect class="w5" x="570" y="262" width="146" height="56" rx="6"/><text x="643" y="287" class="th" text-anchor="middle">Shards and 2PC</text><text x="643" y="306" class="t2" text-anchor="middle">distributed commit</text></a>
<a href="nosql-data-models.html"><rect class="w5" x="570" y="184" width="146" height="56" rx="6"/><text x="643" y="209" class="th" text-anchor="middle">NoSQL stores</text><text x="643" y="228" class="t2" text-anchor="middle">other data models</text></a>
<a href="operations-and-monitoring.html"><rect class="w1" x="4" y="278" width="116" height="56" rx="6"/><text x="62" y="303" class="th" text-anchor="middle">Operations</text><text x="62" y="322" class="t2" text-anchor="middle">backup, vacuum</text></a>
<a href="schema-evolution-and-migrations.html"><rect class="w1" x="4" y="184" width="116" height="56" rx="6"/><text x="62" y="209" class="th" text-anchor="middle">Migrations</text><text x="62" y="228" class="t2" text-anchor="middle">evolving schema</text></a>
<path class="edge" d="M120 78H162" marker-end="url(#mp)"/>
<path class="edge" d="M345 106V118" marker-end="url(#mp)"/>
<path class="edge" d="M345 182V194" marker-end="url(#mp)"/>
<path class="edge" d="M253 258V270" marker-end="url(#mp)"/>
<path class="edge" d="M437 258V270" marker-end="url(#mp)"/>
<path class="edge" d="M253 334V346" marker-end="url(#mp)"/>
<path class="edge" d="M437 334V346" marker-end="url(#mp)"/>
<path class="edge" d="M253 410V430H643V404" marker-end="url(#mp)"/>
<text x="548" y="424" class="t2">log shipping</text>
</svg>
<figcaption>The path of a statement through a database, with the guide that covers each part. Every box is a link. The log is drawn separately from the data files because it does two jobs: crash recovery on this machine and replication to others.</figcaption>
</figure>

## Which guide answers your question

| Question | Guide |
|---|---|
| How should I split this data into tables, and which rules can the database enforce? | [Modeling & Normalization](modeling.html) |
| Why is this query slow, and which index would fix it? | [Indexing & Queries](indexing-and-queries.html) |
| Two requests changed the same data at once. What can go wrong, and what prevents it? | [Transactions & Concurrency](transactions-and-concurrency.html) |
| What happens to a write between `COMMIT` and the disk, and after a crash? | [Storage Engines & Recovery](storage-internals.html) |
| Is my ORM issuing sensible SQL? | [ORMs & Data Access](orm-patterns.html) |
| How do I change a live schema without downtime? | [Schema Evolution](schema-evolution-and-migrations.html) |
| How do I back it up, vacuum it, pool connections and know it is healthy? | [Operations & Monitoring](operations-and-monitoring.html) |
| One server is not enough. What do I give up by adding more? | [Distributed & NoSQL](distributed-and-nosql.html) |
| Would a document, key-value, wide-column, graph or vector store fit better? | [NoSQL Data Models](nosql-data-models.html) |
| How do copies stay in step, and who takes over on failure? | [Replication & Consensus](replication-and-consensus.html) |
| How do I commit atomically across databases or services? | [Distributed Transactions](distributed-transactions.html) |

For a front-to-back reading, take the first four in order. The distributed guides assume them, and the operational ones can be read whenever you need them.

## Core principles

- **Model for integrity first.** Store each fact once, so that an update cannot leave the data contradicting itself. Denormalize for a measured reason.
- **An index trades write cost for read speed.** It turns a full scan into a lookup of a few pages, and every relevant write then has to maintain it.
- **An isolation level is a list of permitted bugs.** Weaker levels run faster and admit specific, documented anomalies. Know which ones your default allows.
- **You write the question, the planner chooses the method.** Its choice rests on estimated row counts, so most bad plans are bad estimates. `EXPLAIN ANALYZE` shows both.
- **Distribution forces a choice.** During a network partition a system gives up either consistency or availability, and even without one, stronger consistency costs latency.
- **Pick the data model by access pattern.** Start relational unless a specific pattern or scale requirement says otherwise.

## Glossary

| Term | Definition |
|---|---|
| **ACID** | Atomicity, consistency, isolation, durability: the guarantees of a database transaction |
| **B+ tree** | Balanced search tree with all keys in linked leaf pages; the standard on-disk index |
| **Buffer pool** | The database's in-memory cache of disk pages |
| **CAP theorem** | During a network partition, a distributed store must give up either linearizable consistency or availability |
| **Cardinality** | The number of distinct values in a column; also the number of rows an operator returns |
| **Change data capture (CDC)** | Streaming committed changes out of a database, usually by reading its replication log |
| **Deadlock** | Transactions waiting in a cycle for locks the others hold |
| **Idempotency** | Repeating an operation has the same effect as doing it once |
| **LSM tree** | Log-structured merge tree: buffers writes in memory, flushes sorted files and compacts them |
| **MVCC** | Multi-version concurrency control: readers see a snapshot while writers create new row versions |
| **OLTP / OLAP** | Many small reads and writes, versus large scans and aggregations |
| **PACELC** | If partitioned, choose availability or consistency; else, latency or consistency |
| **Saga** | A sequence of local transactions with compensating actions, used instead of a distributed commit |
| **Selectivity** | The fraction of rows a predicate matches |
| **Sharding** | Splitting data into disjoint subsets stored on different nodes |
| **WAL** | Write-ahead log: changes are made durable in the log before data pages are modified |

## Learn by building one

Writing a small database is the most direct way to understand one. Each step builds on the last:

1. **Log-structured key-value store:** an append-only log and an in-memory hash index, then compaction and crash recovery.
2. **B+ tree:** insertion with splits, deletion, and range scans over linked leaves, on fixed-size pages behind a buffer pool.
3. **Query engine:** a subset of SQL, an operator tree (scan, filter, nested-loop and hash join), and a cost-based choice between two plans.
4. **Transactions:** write-ahead logging with redo recovery, then two-phase locking or MVCC.
5. **Replicated store:** Raft leader election and log replication across three nodes, the path MIT's distributed-systems labs follow.

CMU's teaching database, [BusTub](https://github.com/cmu-db/bustub), provides a skeleton for steps 2 to 4.

## References

- Kleppmann, M. and Riccomini, C. *Designing Data-Intensive Applications*, 2nd edition (O'Reilly, 2026). Storage, replication, partitioning, transactions and stream processing.
- Petrov, A. *Database Internals* (O'Reilly, 2019). Storage engines and distributed algorithms in detail.
- Karwin, B. *SQL Antipatterns, Volume 1* (Pragmatic Bookshelf, 2022). Common schema and query mistakes and their fixes.
- Winand, M. [Use The Index, Luke](https://use-the-index-luke.com/). Indexing from the developer's side.
- [PostgreSQL documentation](https://www.postgresql.org/docs/current/), especially the chapters on indexes, `EXPLAIN` and concurrency control.
- [CMU Database Group lectures](https://www.youtube.com/c/CMUDatabaseGroup), Andy Pavlo's introductory and advanced courses.
- [Jepsen analyses](https://jepsen.io/analyses), independent tests of distributed databases' consistency claims.
- [PostgreSQL Exercises](https://pgexercises.com/) and [SQL Murder Mystery](https://mystery.knightlab.com/), for practice.

## See also

- [Database Crash Course](../database-crash-course.html): tables and SQL from the beginning.
- [AWS Databases](../aws/databases.html): managed relational, key-value and serverless services.
- [Distributed Systems](../../distributed-systems/): the theory behind the distributed guides.
- [Application security](../cybersecurity/application-and-cloud-security.html#sql-injection): SQL injection and how parameters prevent it.
