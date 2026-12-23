---
layout: docs
title: "AWS: Databases"
description: "RDS, Aurora, Aurora DSQL, DynamoDB and ElastiCache: how they store data, how they fail over, and how to choose."
permalink: /docs/technology/aws/databases.html
---

AWS runs managed versions of most database families: relational (RDS, Aurora, Aurora DSQL), key-value and document (DynamoDB, DocumentDB), in-memory (ElastiCache, MemoryDB), graph (Neptune), wide-column (Keyspaces), time series (Timestream), and search (OpenSearch Service). "Managed" means AWS handles provisioning, patching, backups, replication, and failover; you still own schema design, query performance, capacity choices, and access control. This page explains how the main services work inside, because that is what determines how they fail and what they cost, and then how to choose. Limits and prices (US East, N. Virginia) were checked in December 2026. General data-modelling concepts are in the [Database Design guide](../database-design/).

## Choosing a Database

Start from the data model and access pattern, not from the service list.

| Data model / need | Service | Typical workloads |
|-------------------|---------|-------------------|
| Relational, moderate scale, standard engines | **RDS** (PostgreSQL, MySQL, MariaDB, Oracle, SQL Server, Db2) | Line-of-business apps, SaaS backends, packaged software |
| Relational, high throughput or fast failover, MySQL/PostgreSQL | **Aurora** | Large OLTP systems, read-heavy apps with many replicas |
| Relational, serverless, active-active across Regions | **Aurora DSQL** | Globally available transactional apps, serverless and event-driven services |
| Key-value or document at any scale, predictable latency | **DynamoDB** | User profiles, carts, sessions, gaming state, IoT metadata |
| In-memory cache | **ElastiCache** (Valkey, Redis OSS, Memcached) | Caching, sessions, leaderboards, rate limits |
| In-memory *durable* primary database | **MemoryDB** (Valkey and Redis OSS compatible) | Low-latency primary store where a cache's data loss is unacceptable |
| JSON documents with MongoDB API | **DocumentDB** | Content and catalogue data, apps built on MongoDB drivers |
| Highly connected data | **Neptune** / **Neptune Analytics** | Fraud rings, knowledge graphs, identity graphs, recommendations |
| Wide-column with Cassandra API | **Keyspaces** | Cassandra workloads without running clusters |
| Time series | **Timestream for InfluxDB** | Metrics, telemetry, IoT sensor data |
| Full-text and vector search, log analytics | **OpenSearch Service** | Site search, log search, retrieval for generative AI |
| Analytical SQL over large datasets | **Redshift** (see also Athena on S3) | Data warehousing, BI dashboards |

```mermaid
flowchart TD
    Start([Shape of data and queries]) --> Q1{Relational with joins<br/>and multi-row transactions?}
    Q1 -->|Yes| Q2{Need active-active<br/>writes in several Regions?}
    Q2 -->|Yes| DSQL[(Aurora DSQL)]
    Q2 -->|No| Q3{MySQL/PostgreSQL and need<br/>many replicas, fast failover,<br/>or large storage?}
    Q3 -->|Yes| Aurora[(Aurora)]
    Q3 -->|No, or other engine| RDS[(RDS)]
    Q1 -->|No| Q4{Primary access pattern}
    Q4 -->|Get/put by key at scale| DDB[(DynamoDB)]
    Q4 -->|Sub-millisecond cache| EC[(ElastiCache)]
    Q4 -->|MongoDB-style documents| DocDB[(DocumentDB)]
    Q4 -->|Graph traversal| Neptune[(Neptune)]
    Q4 -->|Time series| TS[(Timestream for InfluxDB)]
    Q4 -->|Text or vector search| OS[(OpenSearch Service)]
```

Two common mistakes: choosing DynamoDB for a workload that needs ad-hoc queries and reporting (it can do it, but only through exports or secondary indexes you design up front), and choosing a relational database for a very high-volume key-value workload that will eventually need sharding.

## Amazon RDS

**Amazon Relational Database Service (RDS)** runs standard database engines on instances that AWS manages. You choose an engine version, an instance class, and storage; RDS handles installation, minor-version patching in a maintenance window, automated backups, and replication.

### High availability and read scaling

RDS offers three replication features, which are often combined:

| Feature | Topology | Readable? | Failover | Purpose |
|---------|----------|-----------|----------|---------|
| **Multi-AZ DB instance** | Primary plus one synchronous standby in another AZ | No | Automatic, typically 60 to 120 seconds (DNS endpoint flips) | Availability |
| **Multi-AZ DB cluster** (MySQL, PostgreSQL) | Writer plus two readable standbys in different AZs, semi-synchronous replication | Yes, via reader endpoint | Automatic, typically under 35 seconds | Availability and some read scaling |
| **Read replicas** | Asynchronous copies, same or different Region; up to 15 for MySQL, MariaDB, and PostgreSQL | Yes | Manual promotion | Read scaling, cross-Region disaster recovery |

```mermaid
flowchart LR
    App[Application] -->|writer endpoint| P[(Primary<br/>AZ a)]
    P -->|synchronous| S[(Standby<br/>AZ b)]
    P -.->|asynchronous| R1[(Read replica<br/>AZ c)]
    P -.->|asynchronous, cross-Region| R2[(Read replica<br/>other Region)]
    App -->|read-only queries| R1
```

A Multi-AZ standby protects against instance, storage, and AZ failure but does nothing for bad writes or dropped tables. That is what backups are for.

### Storage, backups, and maintenance

- **Storage:** gp3 for general use (IOPS and throughput provisioned separately from size), io2 Block Express for latency-sensitive, high-IOPS databases. Enable **storage autoscaling** to avoid outages when disks fill.
- **Automated backups** take a daily snapshot and keep transaction logs, allowing **point-in-time restore** to any second within the retention period (up to 35 days). A restore always creates a *new* instance. Manual snapshots and AWS Backup plans cover longer retention.
- **Blue/Green Deployments** create a synchronized copy of the database for major-version upgrades or schema changes, then switch over in typically under a minute.
- **RDS Extended Support** keeps a major version running past its standard end of support for an extra per-vCPU-hour charge; plan major upgrades to avoid it.

### Instance classes

| Class | Profile | Use |
|-------|---------|-----|
| **db.t4g** | Burstable | Development, test, small or spiky workloads |
| **db.m9g, db.m8g / db.m8a** | General purpose (Graviton / AMD) | Most production databases |
| **db.r9g, db.r8g / db.r8a** | Memory optimized | Large working sets, high connection counts |

Graviton classes usually give the best price-performance and support all open-source engines. The instance class determines CPU, memory, and network bandwidth; EBS bandwidth limits can bottleneck I/O-heavy workloads on small classes.

### Connections and access

- Put databases in **private subnets** with security groups that allow only the application tier; never enable public accessibility for production.
- Use **RDS Proxy** to pool connections from Lambda functions or large container fleets, which otherwise exhaust `max_connections`. It also shortens failover for clients.
- Prefer **IAM database authentication** or credentials managed in **Secrets Manager** (RDS can manage and rotate the master password itself) over passwords in configuration.
- Enable **encryption at rest** with KMS at creation time; an unencrypted instance can only be encrypted by restoring a snapshot copy.

## Amazon Aurora

**Amazon Aurora** is AWS's cloud-native relational database, compatible with MySQL and PostgreSQL. It keeps the engines' query layers but replaces their storage with a distributed, log-structured storage service shared by all instances in a cluster.

<figure class="fig fig--wide">
<svg viewBox="0 0 762 228" role="img" aria-label="Six Aurora storage copies in three Availability Zones in three states: healthy, one zone lost with four copies left, and one zone plus one more copy lost with three left">
  <text class="th" x="120" y="24" text-anchor="middle">Healthy</text>
  <rect class="box" x="10" y="38" width="68" height="130" rx="6"/>
  <text class="t2" x="44" y="56" text-anchor="middle">AZ a</text>
  <circle class="w1" cx="44" cy="84" r="19"/>
  <text x="44" y="89" text-anchor="middle">1</text>
  <circle class="w1" cx="44" cy="132" r="19"/>
  <text x="44" y="137" text-anchor="middle">2</text>
  <rect class="box" x="86" y="38" width="68" height="130" rx="6"/>
  <text class="t2" x="120" y="56" text-anchor="middle">AZ b</text>
  <circle class="w1" cx="120" cy="84" r="19"/>
  <text x="120" y="89" text-anchor="middle">3</text>
  <circle class="w1" cx="120" cy="132" r="19"/>
  <text x="120" y="137" text-anchor="middle">4</text>
  <rect class="box" x="162" y="38" width="68" height="130" rx="6"/>
  <text class="t2" x="196" y="56" text-anchor="middle">AZ c</text>
  <circle class="w1" cx="196" cy="84" r="19"/>
  <text x="196" y="89" text-anchor="middle">5</text>
  <circle class="w1" cx="196" cy="132" r="19"/>
  <text x="196" y="137" text-anchor="middle">6</text>
  <text x="120" y="194" text-anchor="middle">6 copies</text>
  <text x="120" y="214" text-anchor="middle">writes yes, reads yes</text>
  <text class="th" x="378" y="24" text-anchor="middle">One AZ lost</text>
  <rect class="box" x="268" y="38" width="68" height="130" rx="6"/>
  <text class="t2" x="302" y="56" text-anchor="middle">AZ a</text>
  <circle class="w1" cx="302" cy="84" r="19"/>
  <text x="302" y="89" text-anchor="middle">1</text>
  <circle class="w1" cx="302" cy="132" r="19"/>
  <text x="302" y="137" text-anchor="middle">2</text>
  <rect class="box" x="344" y="38" width="68" height="130" rx="6"/>
  <text class="t2" x="378" y="56" text-anchor="middle">AZ b</text>
  <circle class="w1" cx="378" cy="84" r="19"/>
  <text x="378" y="89" text-anchor="middle">3</text>
  <circle class="w1" cx="378" cy="132" r="19"/>
  <text x="378" y="137" text-anchor="middle">4</text>
  <rect class="box" x="420" y="38" width="68" height="130" rx="6"/>
  <text class="t2" x="454" y="56" text-anchor="middle">AZ c</text>
  <circle class="box dash" cx="454" cy="84" r="19"/>
  <path class="s2" d="M446 76L462 92M462 76L446 92"/>
  <circle class="box dash" cx="454" cy="132" r="19"/>
  <path class="s2" d="M446 124L462 140M462 124L446 140"/>
  <text x="378" y="194" text-anchor="middle">4 copies: meets write quorum</text>
  <text x="378" y="214" text-anchor="middle">writes yes, reads yes</text>
  <text class="th" x="636" y="24" text-anchor="middle">AZ lost plus one more</text>
  <rect class="box" x="526" y="38" width="68" height="130" rx="6"/>
  <text class="t2" x="560" y="56" text-anchor="middle">AZ a</text>
  <circle class="w1" cx="560" cy="84" r="19"/>
  <text x="560" y="89" text-anchor="middle">1</text>
  <circle class="w1" cx="560" cy="132" r="19"/>
  <text x="560" y="137" text-anchor="middle">2</text>
  <rect class="box" x="602" y="38" width="68" height="130" rx="6"/>
  <text class="t2" x="636" y="56" text-anchor="middle">AZ b</text>
  <circle class="w1" cx="636" cy="84" r="19"/>
  <text x="636" y="89" text-anchor="middle">3</text>
  <circle class="box dash" cx="636" cy="132" r="19"/>
  <path class="s2" d="M628 124L644 140M644 124L628 140"/>
  <rect class="box" x="678" y="38" width="68" height="130" rx="6"/>
  <text class="t2" x="712" y="56" text-anchor="middle">AZ c</text>
  <circle class="box dash" cx="712" cy="84" r="19"/>
  <path class="s2" d="M704 76L720 92M720 76L704 92"/>
  <circle class="box dash" cx="712" cy="132" r="19"/>
  <path class="s2" d="M704 124L720 140M720 124L704 140"/>
  <text x="636" y="194" text-anchor="middle">3 copies: meets read quorum</text>
  <text x="636" y="214" text-anchor="middle">writes stop, no data lost</text>
</svg>
<figcaption>Aurora writes need 4 of 6 copies and recovery reads need 3 of 6. Because 4 + 3 &gt; 6, any read quorum overlaps the last write quorum, so three surviving copies are always enough to find the latest committed data and rebuild the rest.</figcaption>
</figure>

How this differs from RDS:

- **Only redo log records are shipped to storage**, which applies them to data pages itself. This removes most of the write amplification of a traditional engine, which is the source of AWS's "up to 5x MySQL and 3x PostgreSQL throughput" claim; real gains depend heavily on workload.
- **Six copies across three AZs** with a write quorum of 4 and a read quorum of 3: the volume survives the loss of an entire AZ plus one more copy without losing data, and keeps accepting writes after losing an AZ.
- **Replicas share the volume**, so adding one copies no data. A cluster can have up to 15 Aurora Replicas with replica lag typically in the tens of milliseconds, and failover to a replica usually takes under 60 seconds, often under 30. Without a replica, Aurora has to rebuild the writer, which can take up to 10 minutes, so run at least one replica in another AZ.
- **Storage grows automatically** in 10 GiB increments up to 128 TiB, or 256 TiB on recent engine versions, and shrinks again when data is deleted. You pay for storage used.
- **Backups are continuous** to S3, with no performance impact, and **cloning** creates a copy-on-write copy of a cluster in minutes.

### Aurora features and variants

| Feature | What it does |
|---------|--------------|
| **Aurora Serverless v2** | Instances scale in fine-grained capacity units (ACUs) in seconds, up to 256 (384 on recent Aurora PostgreSQL versions), and can scale down to 0 ACUs (pausing) when idle. An ACU is about 2 GiB of memory with matching CPU and costs USD 0.12 per hour. Can be mixed with provisioned instances in one cluster. |
| **I/O-Optimized storage** | No per-I/O charges in exchange for higher instance and storage prices; worthwhile when I/O is a quarter or more of the cluster's cost |
| **Global Database** | Storage-level replication to secondary Regions with typical lag under a second; managed switchover and failover for disaster recovery |
| **Limitless Database** (PostgreSQL) | Horizontal sharding across many instances behind one endpoint, for write throughput beyond a single writer |
| **Zero-ETL integrations** | Continuous replication into Redshift (and other targets) for analytics without building pipelines |

### Aurora DSQL

**Aurora DSQL** (generally available since 2025) is a separate, serverless, distributed SQL database that speaks the PostgreSQL 16 protocol. There are no instances to size and no failover to manage: compute, transaction log and storage are independent and spread over three AZs. A single-Region cluster is designed for 99.99% availability.

A **multi-Region cluster** gives two Regions (plus a witness that stores only the transaction log) or three Regions their own endpoint. All of them accept reads and writes and all see the same data, with 99.999% availability. Since 2026 the Regions can be on different continents, but every commit then waits for the distance between them.

DSQL uses **optimistic concurrency control**. Transactions run against a snapshot without taking locks, and conflicts are detected at commit: the first to commit wins and the other receives SQLSTATE `40001`. The application must catch that error and retry the whole transaction. Two consequences follow: a counter that every request updates will spend its time in retries, and there are no deadlocks.

DSQL gained much of the PostgreSQL feature set during 2026, including foreign keys, JSONB, triggers and savepoints. The limits that shape a design are these: a transaction can change at most 3,000 rows and 10 MiB, and can last at most 5 minutes; there is one database per cluster and there are no temporary tables. Bulk jobs need to be split into batches. It fits new transactional applications that need Regional or multi-Region availability without running a failover plan.

### RDS or Aurora?

| Factor | RDS | Aurora |
|--------|-----|--------|
| Engines | Six, including commercial engines | MySQL- and PostgreSQL-compatible |
| Storage | EBS volume per instance, provisioned size | Shared distributed volume, grows automatically |
| Read replicas | Up to 15, each with its own copy | Up to 15 sharing storage, millisecond lag |
| Failover | 60 to 120 s (Multi-AZ instance), under 35 s (Multi-AZ cluster) | Under 60 s to a replica, often under 30 s |
| Cost at small scale | Lower | Higher minimum (storage and I/O model) |
| Serverless option | No | Serverless v2 |

Choose RDS for commercial engines, small or cost-sensitive databases, and when standard community-engine behaviour matters. Choose Aurora when read scaling, fast failover, cross-Region DR, or storage growth are the pressing concerns.

## Amazon DynamoDB

**DynamoDB** is a serverless key-value and document database. There are no instances; tables scale by partitioning data across storage nodes, and latency stays in single-digit milliseconds regardless of table size, provided the key design spreads traffic evenly.

### Data model

- A **table** holds **items** (up to 400 KB each), which are sets of attributes. Only the key attributes are required.
- The **primary key** is either a **partition key** alone, or a partition key plus **sort key**. The partition key is hashed to choose the physical partition; items with the same partition key are stored together, ordered by sort key.
- **Global secondary indexes (GSIs)** provide alternate keys with their own partitioning; **local secondary indexes (LSIs)** provide an alternate sort key within the same partition and must be defined at table creation. A table with an LSI limits each item collection (all items sharing a partition key) to 10 GB, which is a good reason to prefer GSIs.
- **Vector indexes**, added in 2026, support approximate nearest-neighbour search over embeddings stored in the items, on on-demand tables.

<figure class="fig fig--wide">
<svg viewBox="0 0 760 354" role="img" aria-label="A DynamoDB query hashes the partition key USER#123 to one partition, where items are stored in sort-key order, and reads the two adjacent items whose sort key begins with ORDER#2026">
  <defs><marker id="ddb-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="hot" x="10" y="30" width="196" height="112" rx="6"/>
  <text class="th" x="24" y="54">Query</text>
  <text class="tm" x="24" y="78">PK = USER#123</text>
  <text class="tm" x="24" y="98">SK begins_with</text>
  <text class="tm" x="24" y="118">  ORDER#2026</text>
  <rect class="box" x="246" y="58" width="96" height="56" rx="6"/>
  <text x="294" y="82" text-anchor="middle">hash of</text>
  <text class="tm" x="294" y="100" text-anchor="middle">PK</text>
  <path class="edge" d="M206 86H242" marker-end="url(#ddb-a)"/>
  <rect class="box" x="396" y="22" width="354" height="84" rx="6"/>
  <text class="th" x="408" y="40">Partition 1</text>
  <text class="t2" x="504" y="40">PK</text>
  <text class="t2" x="592" y="40">SK</text>
  <text class="tm" x="504" y="65">USER#007</text>
  <text class="tm" x="592" y="65">ORDER#2025-11-02</text>
  <text class="tm" x="504" y="91">USER#007</text>
  <text class="tm" x="592" y="91">PROFILE</text>
  <rect class="box" x="396" y="118" width="354" height="136" rx="6"/>
  <text class="th" x="408" y="136">Partition 2</text>
  <text class="tm" x="504" y="161">USER#123</text>
  <text class="tm" x="592" y="161">ORDER#2025-12-19</text>
  <rect class="hot" x="402" y="170" width="342" height="24" rx="3"/>
  <text class="tm" x="504" y="187">USER#123</text>
  <text class="tm" x="592" y="187">ORDER#2026-08-12</text>
  <rect class="hot" x="402" y="196" width="342" height="24" rx="3"/>
  <text class="tm" x="504" y="213">USER#123</text>
  <text class="tm" x="592" y="213">ORDER#2026-09-01</text>
  <text class="tm" x="504" y="239">USER#123</text>
  <text class="tm" x="592" y="239">PROFILE</text>
  <rect class="box" x="396" y="264" width="354" height="84" rx="6"/>
  <text class="th" x="408" y="282">Partition 3</text>
  <text class="tm" x="504" y="307">USER#456</text>
  <text class="tm" x="592" y="307">ORDER#2026-02-14</text>
  <text class="tm" x="504" y="333">USER#456</text>
  <text class="tm" x="592" y="333">PROFILE</text>
  <path class="edge" d="M342 86H368V210H392" marker-end="url(#ddb-a)"/>
  <text x="10" y="196">One hash finds the partition.</text>
  <text x="10" y="216">Items there are sorted by SK,</text>
  <text x="10" y="236">so a key-range query reads</text>
  <text x="10" y="256">adjacent items and nothing else.</text>
</svg>
<figcaption>An item collection: every item with the same partition key, stored together in sort-key order. The query touches two items however large the table is.</figcaption>
</figure>

Each partition supports up to 3,000 read capacity units and 1,000 write capacity units per second. **Adaptive capacity** shifts throughput to busy partitions and splits hot ones, but a single partition key value that receives most of the traffic will still throttle. High-cardinality partition keys (user ID, order ID) avoid this; low-cardinality ones (status, date) cause it.

{% include lab.html id="dynamodb-partitions" title="Hot partitions" caption="This table has 16 partitions, so 16,000 writes per second in total, yet a status key throttles at 6,000. Switch to user ID, then go back and add random suffixes instead. Suffixes spread the writes, but each read of the logical key then needs one query per suffix." %}

The fix for a key that must stay low-cardinality is **write sharding**: append a suffix (`SHIPPED#0` to `SHIPPED#15`), either random or derived from the item ID, and query all the suffixes in parallel when reading.

### Designing for access patterns

Relational design normalizes data and relies on the query planner. DynamoDB inverts this: list the queries first, then choose keys so that each query is a single `GetItem` or `Query` against a table or index.

**Single-table design** stores several entity types in one table with generic key names, so related items share a partition and can be fetched together:

| Entity | PK | SK | Attributes |
|--------|----|----|-----------|
| User profile | `USER#123` | `PROFILE` | name, email |
| User's order | `USER#123` | `ORDER#2026-09-01#789` | total, status |
| Order line | `ORDER#789` | `ITEM#1` | sku, qty |
| Order by status (GSI) | `GSI1PK = STATUS#SHIPPED` | `GSI1SK = 2026-09-01` | (projected) |

`Query PK = USER#123` returns the profile and orders in one request; `begins_with(SK, "ORDER#2026")` narrows it to a year. Single-table design pays off for high-scale services with stable access patterns; for smaller or fast-changing applications, one table per entity is easier to evolve and query.

```bash
# Table with composite key and on-demand capacity
aws dynamodb create-table --table-name app \
  --attribute-definitions AttributeName=PK,AttributeType=S AttributeName=SK,AttributeType=S \
  --key-schema AttributeName=PK,KeyType=HASH AttributeName=SK,KeyType=RANGE \
  --billing-mode PAY_PER_REQUEST

# All orders for a user in 2026, newest first
aws dynamodb query --table-name app \
  --key-condition-expression "PK = :pk AND begins_with(SK, :prefix)" \
  --expression-attribute-values '{":pk":{"S":"USER#123"},":prefix":{"S":"ORDER#2026"}}' \
  --no-scan-index-forward
```

### Capacity, consistency, and features

| Topic | Details |
|-------|---------|
| **Capacity modes** | **On-demand** bills per request and scales automatically; the default for new and variable workloads. **Provisioned** with auto scaling is cheaper for steady traffic (see below). |
| **Read consistency** | Eventually consistent reads by default (half the cost); strongly consistent reads available on the table and LSIs, not GSIs |
| **Transactions** | `TransactWriteItems` / `TransactGetItems`: ACID across up to 100 items in one Region, at twice the capacity cost |
| **Streams** | Ordered per-item change log, consumed by Lambda or Kinesis for event-driven processing |
| **TTL** | Deletes expired items automatically at no write cost |
| **Backups** | On-demand backups and point-in-time recovery (continuous backups for up to 35 days) |
| **DAX** | In-memory, write-through cache with microsecond reads for eventually consistent read-heavy workloads |
| **Table classes** | Standard, or Standard-Infrequent Access for tables where storage dominates cost |

**On-demand or provisioned?** On-demand writes cost USD 0.625 per million. A provisioned write unit costs USD 0.00065 per hour and can do 3,600 writes in that hour, which is USD 0.18 per million if it is fully used. Provisioned capacity therefore wins once average utilization passes 0.18 / 0.625, or 29%. The ratio is the same for reads. Start on-demand, and switch only when the utilization you can really sustain is well above a third.

### Global tables

**Global tables** replicate a table across Regions, with every replica accepting writes. Two consistency modes exist, chosen at creation:

| Mode | Replication | Conflict handling | Constraints |
|------|-------------|-------------------|-------------|
| **Multi-Region eventual consistency (MREC)** (default) | Asynchronous, typically under a second | Last writer wins for the whole item, silently discarding the other write | Any number of Regions; RPO equals replication delay |
| **Multi-Region strong consistency (MRSC)** | Synchronous to at least one other Region before acknowledging, so writes and strongly consistent reads pay a cross-Region round trip | Concurrent writes to the same item fail with `ReplicatedWriteConflictException` and can be retried | Exactly three Regions (three replicas, or two plus a witness), chosen from 15 supported Regions; RPO of zero; no transactions, TTL, or LSIs |

## ElastiCache and MemoryDB

**ElastiCache** provides managed in-memory data stores running **Valkey** (the open-source fork of Redis, which AWS recommends for new deployments), **Redis OSS**, or **Memcached**. It is available as **serverless** (no nodes to size; scales automatically) or as **node-based clusters** (you choose node types and shard count). Valkey costs 20% less than Redis OSS on node-based clusters and about a third less on serverless.

| Pattern | How it works | Watch for |
|---------|--------------|-----------|
| **Cache-aside (lazy loading)** | Read from cache; on a miss, read the database and populate the cache with a TTL | Stale data until TTL expires; stampedes on popular keys (use request coalescing or jittered TTLs) |
| **Write-through** | Application writes to the database and the cache together | Caches data that may never be read |
| **Session store** | Session data keyed by session ID with a TTL | Size sessions modestly; enable replication so a node loss does not log users out |
| **Rate limiting / counters** | Atomic `INCR` with expiry per key or sliding-window sorted sets | Clock skew across clients; use server-side time |
| **Leaderboards** | Sorted sets ranked by score | Memory growth; trim old entries |

Set an eviction policy (`maxmemory-policy`, for example `allkeys-lru`) on caches so that a full cache evicts rather than rejects writes, and enable Multi-AZ with automatic failover for anything user-facing.

**MemoryDB** is a Valkey- and Redis OSS-compatible *database*, not a cache: writes are committed to a distributed, Multi-AZ transaction log before being acknowledged, so data survives node failures. Use it when an in-memory data structure store is the system of record.

## Other Purpose-Built Databases

| Service | Summary |
|---------|---------|
| **DocumentDB** | Document database with MongoDB API compatibility, using an Aurora-like shared storage architecture. Compatibility covers most, but not all, MongoDB features. |
| **Neptune** | Graph database supporting property graphs (Gremlin, openCypher) and RDF (SPARQL). **Neptune Analytics** is an in-memory engine for graph algorithms and vector search over large graphs. |
| **Keyspaces** | Serverless, Cassandra Query Language (CQL)-compatible wide-column store. |
| **Timestream** | **Timestream for InfluxDB** runs managed InfluxDB and is the option for new time-series workloads; the original **Timestream for LiveAnalytics** engine is no longer open to new customers. |
| **OpenSearch Service** | Managed OpenSearch for full-text search, log analytics, and vector (k-NN) search; also available as OpenSearch Serverless. |
| **Redshift** | Columnar data warehouse (provisioned or Serverless) for analytical SQL; pairs with Aurora and DynamoDB zero-ETL integrations. |

## Common Pitfalls

| Pitfall | Consequence | Remedy |
|---------|-------------|--------|
| Single-AZ production database | Hours of downtime when an instance or AZ fails | Multi-AZ (RDS), replicas in other AZs (Aurora) |
| Publicly accessible database | Exposed to internet scanning and credential stuffing | Private subnets; access via application tier, Session Manager port forwarding, or a VPN |
| No tested restore | Backups exist but cannot meet the recovery time objective | Rehearse point-in-time restores; measure how long they take |
| Connection storms from Lambda | `too many connections`, failed requests | RDS Proxy, or a connectionless data API (DynamoDB, Aurora DSQL, RDS Data API) |
| DynamoDB hot partition | Throttling despite spare table capacity | High-cardinality partition keys; write sharding with a random suffix for hot keys |
| Scans in DynamoDB request paths | Latency and cost grow with table size | Model the query with a key or GSI; export to S3 for analytics |
| Cache with no eviction policy or TTLs | Full cache rejects writes; stale data | `maxmemory-policy`, TTLs on every key |
| Running past end of standard support | Extended Support charges; forced upgrades | Track engine lifecycles; use Blue/Green Deployments for major upgrades |

## See also

- [Compute](compute.html): connection management for Lambda and containers
- [Storage](storage.html): the EBS volumes under RDS, and S3 for exports
- [Architecture & Case Studies](architecture.html): databases in complete designs, including multi-Region
- [Cost Optimization](cost.html): reserved capacity and Database Savings Plans
- [Database Design](../database-design/): modelling, indexing and transactions in general
- [NoSQL Data Models](../database-design/nosql-data-models.html): key-value, document and wide-column design
