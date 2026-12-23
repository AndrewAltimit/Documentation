---
layout: docs
title: "Database Design: NoSQL Data Models"
description: "How to design data for document, key-value, wide-column, graph, time-series and vector stores, starting from the queries."
permalink: /docs/technology/database-design/nosql-data-models.html
---

"NoSQL" names what a database is not. It covers several unrelated **data models**, each built around one cheap access path: fetch a document, look up a key, scan a sorted partition, follow an edge, read a time range, find similar vectors. Designing for one means arranging your data so that the common queries use that path. This page shows how, model by model, with the mistakes that hurt later. How these stores replicate and partition is covered in [Distributed & NoSQL Databases](distributed-and-nosql.html).

## Query-First Modeling

Relational design starts from the *data*. Normalize it so that each fact is stored once, then let joins and the planner answer whatever questions arrive. Most NoSQL stores have no general join, and only the key gives fast access, so design starts from the *queries*. The same order looks different in each store:

<figure class="fig fig--wide">
<svg viewBox="0 0 760 452" role="img" aria-label="One customer order represented five ways: three normalized relational tables, one nested document, several key-value entries, one sorted wide-column partition, and a small graph">
  <defs><marker id="nm-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="8" y="20">Relational: each fact once, joined on demand</text>
  <rect class="w1" x="8" y="32" width="104" height="70" rx="5"/><text class="th" x="18" y="52">customers</text><text class="tm" x="18" y="72">id&#160;&#160;9</text><text class="tm" x="18" y="90">name&#160;&#160;Ada</text>
  <rect class="w1" x="136" y="32" width="112" height="70" rx="5"/><text class="th" x="146" y="52">orders</text><text class="tm" x="146" y="72">id&#160;&#160;1001</text><text class="tm" x="146" y="90">cust&#160;&#160;9</text>
  <rect class="w1" x="272" y="32" width="112" height="70" rx="5"/><text class="th" x="282" y="52">order_items</text><text class="tm" x="282" y="72">1001&#160;&#160;LAP&#160;&#160;1</text><text class="tm" x="282" y="90">1001&#160;&#160;BAG&#160;&#160;2</text>
  <path class="edge" d="M136 86H116" marker-end="url(#nm-a)"/><path class="edge" d="M272 68H252" marker-end="url(#nm-a)"/>
  <text class="th" x="412" y="20">Document: one aggregate</text>
  <rect class="w2" x="412" y="32" width="340" height="146" rx="5"/>
  <text class="tm" x="424" y="54">{ _id: 1001,</text><text class="tm" x="424" y="74">&#160;&#160;customer: { id: 9, name: "Ada" },</text><text class="tm" x="424" y="94">&#160;&#160;items: [ { sku: "LAP", qty: 1 },</text><text class="tm" x="424" y="114">&#160;&#160;&#160;&#160;&#160;&#160;&#160;&#160;&#160;&#160;&#160;{ sku: "BAG", qty: 2 } ],</text><text class="tm" x="424" y="134">&#160;&#160;total: 1579.00 }</text>
  <text class="t2" x="424" y="164">name copied in, as it was at purchase</text>
  <text class="th" x="8" y="142">Key-value: the key is the query</text>
  <rect class="w3" x="8" y="154" width="152" height="28" rx="4"/><text class="tm" x="18" y="173">order:1001</text><path class="edge" d="M164 168H196" marker-end="url(#nm-a)"/><rect class="box" x="200" y="154" width="184" height="28" rx="4"/><text class="tm" x="210" y="173">{ …whole order… }</text>
  <rect class="w3" x="8" y="188" width="152" height="28" rx="4"/><text class="tm" x="18" y="207">cust:9:orders</text><path class="edge" d="M164 202H196" marker-end="url(#nm-a)"/><rect class="box" x="200" y="188" width="184" height="28" rx="4"/><text class="tm" x="210" y="207">[1001, 987, 954]</text>
  <text class="t2" x="8" y="238">The second key is an index you maintain yourself.</text>
  <text class="th" x="8" y="282">Wide-column: one sorted partition per query</text>
  <rect class="box" x="8" y="294" width="376" height="122" rx="5"/>
  <text class="tm" x="20" y="316">partition key: customer 9</text>
  <rect class="w4" x="18" y="326" width="356" height="24"/><rect class="w4" x="18" y="354" width="356" height="24"/><rect class="w4" x="18" y="382" width="356" height="24"/>
  <text class="tm" x="28" y="343">2026-12-20</text><text class="tm" x="128" y="343">order 1001</text><text class="tm" x="238" y="343">1579.00&#160;&#160;2 items</text>
  <text class="tm" x="28" y="371">2026-11-28</text><text class="tm" x="128" y="371">order 987</text><text class="tm" x="238" y="371">24.50&#160;&#160;1 item</text>
  <text class="tm" x="28" y="399">2026-11-02</text><text class="tm" x="128" y="399">order 954</text><text class="tm" x="238" y="399">310.00&#160;&#160;4 items</text>
  <text class="t2" x="8" y="438">"Latest orders of customer 9" is one short sequential read.</text>
  <text class="th" x="412" y="218">Graph: edges stored as data</text>
  <circle class="w5" cx="452" cy="318" r="33"/><text x="452" y="323" text-anchor="middle">Ada</text>
  <circle class="w5" cx="582" cy="318" r="33"/><text x="582" y="323" text-anchor="middle">1001</text>
  <circle class="w5" cx="714" cy="262" r="33"/><text x="714" y="267" text-anchor="middle">LAP</text>
  <circle class="w5" cx="714" cy="374" r="33"/><text x="714" y="379" text-anchor="middle">BAG</text>
  <path class="edge" d="M485 318H546" marker-end="url(#nm-a)"/><text class="t2" x="516" y="308" text-anchor="middle">PLACED</text>
  <path class="edge" d="M613 305L680 277" marker-end="url(#nm-a)"/><path class="edge" d="M613 331L680 359" marker-end="url(#nm-a)"/>
  <text class="t2" x="636" y="268" text-anchor="middle">CONTAINS</text><text class="t2" x="626" y="372" text-anchor="middle">CONTAINS</text>
  <text class="t2" x="412" y="438">Good for "who else bought what Ada bought?"</text>
</svg>
<figcaption>Moving away from the relational form, reads get cheaper and copies multiply. Renaming a customer is one row update in the first form. In the others, you must decide which copies change. Here the order deliberately keeps the name used at the time of purchase.</figcaption>
</figure>

Before choosing a store, write the access patterns down with their rates:

| Access pattern | Peak rate | Latency target | Freshness |
|---|---|---|---|
| Show one order | 2,000/s | 10 ms | Must see own changes |
| Latest 20 orders of a customer | 800/s | 20 ms | Seconds stale is fine |
| Orders over \$1,000 this week, by region | 1/hour | Minutes | Yesterday's data is fine |

The first two suit a document, key-value or wide-column store. The third suits none of them, and belongs in a warehouse fed by change data capture. If most of your rows look like the third, stay relational.

| Model | Cheap operation | Fits | Engines |
|---|---|---|---|
| **Document** | Read or replace one aggregate; filter on indexed fields | Catalogues, profiles, content | MongoDB, Couchbase, Firestore, Amazon DocumentDB |
| **Key-value** | Get or update by exact key | Caches, sessions, counters | Valkey, Redis, Memcached, DynamoDB, etcd |
| **Wide-column** | Scan a sorted slice of one partition | Feeds, messages, large write-heavy tables | Cassandra, ScyllaDB, HBase, Bigtable |
| **Graph** | Follow relationships from a starting node | Fraud rings, permissions, recommendations | Neo4j, Neptune, Memgraph |
| **Time-series** | Append; aggregate over a time range | Metrics, telemetry | Prometheus, InfluxDB, TimescaleDB, QuestDB |
| **Vector** | Find the nearest embeddings | Semantic search, retrieval for language models | pgvector, Milvus, Qdrant, and most engines above |

## Document Stores

A document store keeps each record as a nested JSON-like document (BSON in MongoDB). The unit to design is the **aggregate**: the data the application loads, changes and saves together. A write to one document is atomic, so a well-chosen aggregate rarely needs a multi-document transaction.

```javascript
// MongoDB: attributes differ by category, yet nested fields can be indexed
db.products.insertOne({
  sku: "LAP-15-G",
  name: "15-inch Gaming Laptop",
  price: NumberDecimal("1499.00"),
  category: "laptop",
  specs: { ram_gb: 32, gpu_vram_gb: 8, display: { size_in: 15.6, refresh_hz: 165 } },
  rating: { sum: 975, count: 212 },        // summary kept on the parent
  schema_version: 2
});

db.products.createIndex({ category: 1, "specs.ram_gb": 1 });
db.products.find({ category: "laptop", "specs.ram_gb": { $gte: 32 } });
```

### Embed vs. reference

| Embed the child when | Reference it by id when |
|---|---|
| It belongs to one parent (order lines) | Many parents share it (authors) |
| There are few, with a known bound | The number can grow without limit |
| It is read with the parent | It is often read alone |
| Both must change atomically | It changes often and independently |

The classic failure is the unbounded embedded array. Documents have a hard limit (16 MiB in MongoDB, 400 KB per DynamoDB item), but the cost arrives long before it. Suppose a post embeds its comments at 300 bytes each. At 5,000 comments, every page view reads 1.5 MB to show the first ten, and every edit rewrites the document. Four patterns cover the middle ground:

- **Subset:** embed the ten newest comments and keep all of them in their own collection.
- **Extended reference:** copy the two or three fields you always display next to the id. Decide who updates the copy, or decide that it is a snapshot.
- **Bucket:** one document per sensor per hour instead of one per reading.
- **Computed:** maintain `sum` and `count` on write. Storing those two, rather than the average, lets concurrent updates use an atomic `$inc`.

MongoDB has multi-document ACID transactions (replica sets since 4.0, sharded clusters since 4.2). Needing them on the hot path usually means an aggregate was split in the wrong place.

### Schema flexibility is a contract

"Schemaless" means the database does not know the schema. The code reading the data still depends on one. Validate the parts that matter, and store a version so that old and new shapes can coexist during a [migration](schema-evolution-and-migrations.html):

```javascript
db.runCommand({
  collMod: "products",
  validator: { $jsonSchema: {
    bsonType: "object",
    required: ["sku", "name", "price", "schema_version"],
    properties: {
      sku:            { bsonType: "string" },
      price:          { bsonType: "decimal", minimum: 0 },
      schema_version: { bsonType: "int" }
    }
  } },
  validationLevel: "moderate"     // do not reject updates to old invalid documents
});
```

## Key-Value Stores

A key-value store is a dictionary spread over machines. In Memcached, etcd and RocksDB the value is opaque bytes. Redis and **Valkey** are *data-structure servers* whose values are lists, hashes, sorted sets and streams with operations that run on the server. Valkey is the BSD-licensed fork created under the Linux Foundation in 2024, after Redis changed its licence. Redis 8 (2025) added AGPLv3 as an option.

```bash
# Leaderboard: a sorted set, O(log n) per update
ZINCRBY game:leaderboard 100 player:alice
ZRANGE game:leaderboard 0 9 REV WITHSCORES

# Cache entry that expires
SET cache:product:42 '{"id":42,"name":"Laptop"}' EX 300

# Session: update one field, then slide the expiry
HSET session:abc123 cart_items 3
EXPIRE session:abc123 1800

# Fixed-window rate limit: create the counter with its TTL, then count.
# INCR then EXPIRE is the common mistake: a client that dies in between
# leaves a counter that never resets.
SET rate:user:1234:202612221405 0 EX 60 NX
INCR rate:user:1234:202612221405
```

### Keys are the schema

Data can be found only by a key you can construct, so the key names are the design:

```text
user:1234:profile      hash         profile fields
user:1234:sessions     set          ids of active sessions: an index you maintain
session:abc123         hash + TTL   disappears by itself
game:leaderboard       sorted set   member -> score
```

- **Every other lookup is another key.** To list a user's sessions, maintain `user:{id}:sessions` on each login and logout, and expect it to contain ids that have expired.
- **Give ephemeral data a TTL**, and add jitter to it. If a million cache entries expire in the same second, the database behind the cache takes a million misses.
- **Avoid big and hot keys.** A key lives on one shard. Deleting a set of ten million members can stall the server (`UNLINK` frees it in the background). Split a hot counter into `counter:0` to `counter:15` and sum them on read.
- **Decide what a restart may lose.** Redis and Valkey are memory first. With append-only-file persistence at its usual `everysec` setting, a crash can lose about a second of writes, and asynchronous replication can lose more on failover.

### DynamoDB and single-table design

DynamoDB adds an ordered second half to the key. The **partition key** chooses the partition and the optional **sort key** orders items within it, so one `Query` returns a contiguous run of items. **Global secondary indexes** (GSIs) keep an asynchronously updated copy of the items under other keys.

**Single-table design** puts several entity types in one table so that related items share a partition key:

| PK | SK | Other attributes |
|---|---|---|
| `CUSTOMER#1234` | `ORDER#2026-12-19#8812` | total, status |
| `CUSTOMER#1234` | `ORDER#2026-12-21#8830` | total, status |
| `CUSTOMER#1234` | `PROFILE` | name, email |
| `ORDER#8830` | `ITEM#1` | sku, quantity |

`PK = "CUSTOMER#1234" AND begins_with(SK, "ORDER#")` with `ScanIndexForward = false` returns the newest orders first. A query on `PK` alone returns the customer and all their orders in one request, which is the join a relational database would have done.

The price is rigidity. A new access pattern usually means a new GSI and perhaps a backfill, and nobody can explore the table with ad-hoc queries. The habit of gluing attributes into strings (`REGION#EU#STATUS#OPEN`) is less necessary than it was. Since November 2025 a GSI key can be made of up to four attributes for its partition key and four for its sort key. Use one table where items really are fetched together, and separate tables elsewhere. [AWS Databases](../aws/databases.html) covers capacity, hot partitions and cost.

### When key-value is the wrong primary store

"All orders over \$100 this week" has no key. Each such question needs a hand-built index or a full scan, and hand-built indexes drift from the data when a client crashes between two writes. If questions like that are common, use a store that maintains indexes for you.

## Wide-Column Stores

A wide-column store looks like a table and behaves like a large collection of sorted lists. The **partition key** is hashed to find the replicas. Inside the partition, rows are stored sorted by the **clustering columns**. Writes append to a [log-structured merge tree](storage-internals.html), which is why these systems absorb writes so well.

<figure class="fig">
<svg viewBox="0 0 720 306" role="img" aria-label="A query for sensor 42 on 22 December after 12:02 hashes the partition key to one of four partitions. In that partition rows are sorted by time, newest first, and only the first three rows are read.">
  <defs><marker id="wc-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="hot" x="8" y="40" width="222" height="116" rx="6"/><text class="tm" x="20" y="64">WHERE sensor_id = 42</text><text class="tm" x="20" y="86">&#160;&#160;AND day = '2026-12-22'</text><text class="tm" x="20" y="124">&#160;&#160;AND ts > '12:02'</text>
  <text class="t2" x="20" y="104">↑ which partition</text><text class="t2" x="20" y="144">↑ which slice of it</text>
  <path class="edge" d="M230 78H292" marker-end="url(#wc-a)"/><text class="t2" x="260" y="68" text-anchor="middle">hash</text>
  <rect class="box" x="300" y="8" width="408" height="26" rx="4"/><text class="tm t2" x="312" y="26">(17, 2026-12-22)&#160;&#160;&#160;on nodes 2, 5, 6</text>
  <rect class="box" x="300" y="42" width="408" height="188" rx="4"/><text class="tm" x="312" y="62">(42, 2026-12-22)&#160;&#160;&#160;on nodes 1, 4, 5</text>
  <rect class="w3" x="312" y="72" width="384" height="26"/><rect class="w3" x="312" y="98" width="384" height="26"/><rect class="w3" x="312" y="124" width="384" height="26"/><rect class="box" x="312" y="150" width="384" height="26"/><rect class="box" x="312" y="176" width="384" height="26"/>
  <text class="tm" x="322" y="90">12:05&#160;&#160;&#160;22.9&#160;&#160;&#160;44</text><text class="tm" x="322" y="116">12:04&#160;&#160;&#160;22.8&#160;&#160;&#160;44</text><text class="tm" x="322" y="142">12:03&#160;&#160;&#160;22.8&#160;&#160;&#160;45</text><text class="tm" x="322" y="168">12:02&#160;&#160;&#160;22.7&#160;&#160;&#160;45</text><text class="tm" x="322" y="194">12:01&#160;&#160;&#160;22.7&#160;&#160;&#160;45</text>
  <text class="t2" x="686" y="116" text-anchor="end">read these, then stop</text><text class="t2" x="322" y="220">… older rows, never touched</text>
  <rect class="box" x="300" y="238" width="408" height="26" rx="4"/><text class="tm t2" x="312" y="256">(42, 2026-12-21)&#160;&#160;&#160;on nodes 2, 3, 6</text>
  <rect class="box" x="300" y="272" width="408" height="26" rx="4"/><text class="tm t2" x="312" y="290">(99, 2026-12-22)&#160;&#160;&#160;on nodes 1, 3, 4</text>
  <text x="8" y="196">Without sensor_id and day,</text><text x="8" y="216">there is nothing to hash, and</text><text x="8" y="236">every node must be asked.</text>
</svg>
<figcaption>One hash, one seek, one short sequential read. Yesterday's readings for the same sensor form another partition, usually on other nodes.</figcaption>
</figure>

```sql
-- Cassandra CQL
CREATE TABLE sensor_readings (
    sensor_id   bigint,
    day         date,
    ts          timestamp,
    temperature double,
    humidity    double,
    PRIMARY KEY ((sensor_id, day), ts)     -- (partition key), clustering column
) WITH CLUSTERING ORDER BY (ts DESC);
```

### One table per query

1. Put the columns that every query fixes with `=` in the partition key.
2. Put the columns you sort or range over in the clustering key, in that order. A range is allowed only on the last clustering column you restrict.
3. For a second access pattern, write a **second table** keyed the other way. A *logged batch* guarantees that both writes eventually happen. It gives no isolation, so a reader may see one before the other.

So "messages in a channel" and "messages by an author" become `messages_by_channel` with key `((channel_id, bucket), message_id)` and `messages_by_author` with key `((author_id, bucket), message_id)`, both holding the full text.

**Sizing the bucket.** The usual guidance for Cassandra is to keep partitions under about 100 MB and 100,000 rows. A sensor that reports every second writes 86,400 rows a day, so a daily bucket fits and a weekly one does not. At one reading per minute, a daily bucket holds only 1,440 rows, and a month-long query would touch 30 partitions. A monthly bucket (about 43,000 rows) is better.

Other rules that save trouble:

- **Do not use the date alone as the partition key.** Every current write would go to one replica set.
- **Deletes are writes.** A delete adds a *tombstone* that reads must skip until compaction removes it, ten days later by default. A table used as a queue becomes slower the more it is consumed.
- **Indexes do not replace the partition key.** Cassandra 5.0's Storage-Attached Indexes are far better than the older ones, but a query that omits the partition key still visits many nodes. `ALLOW FILTERING` gives permission for a full scan.

### Wide-column is not columnar

The names are unrelated. **Wide-column** stores (Cassandra, Bigtable) keep each row's cells together and answer "this sensor's last hour" in milliseconds. **Columnar** engines (ClickHouse, DuckDB, warehouses over Parquet) keep each *column* together and answer "average temperature by region this year" by scanning billions of values. [Storage Engines & Recovery](storage-internals.html) compares the layouts.

## Graph Databases

A graph database stores **nodes** and typed, directed **relationships**, both with properties. Native engines keep each node's adjacency list with the node (*index-free adjacency*), so following an edge is a pointer lookup.

```mermaid
flowchart LR
    alice((Alice)) -- FRIENDS_WITH --> bob((Bob))
    alice -- FRIENDS_WITH --> carol((Carol))
    bob -- FRIENDS_WITH --> dave((Dave))
    carol -- FRIENDS_WITH --> dave
    carol -- FRIENDS_WITH --> erin((Erin))
```

```cypher
// People Alice may know, ranked by the number of mutual friends
MATCH (me:Person {name: 'Alice'})-[:FRIENDS_WITH]-(friend)-[:FRIENDS_WITH]-(foaf:Person)
WHERE foaf <> me
  AND NOT EXISTS { (me)-[:FRIENDS_WITH]-(foaf) }
RETURN foaf.name AS suggestion, count(DISTINCT friend) AS mutual
ORDER BY mutual DESC
LIMIT 10;
```

The answer is Dave with two mutual friends and Erin with one.

### Why graphs win at deep traversal

They do not escape the branching. If everyone has 50 friends, three hops reach up to $50^3 = 125{,}000$ paths in any database. What changes is the cost per step and the ease of asking. A relational plan performs an index lookup for each step, and its cost grows with the logarithm of the *whole* table. A native graph step depends only on the node's own edges. Variable-length patterns ("any chain of transfers up to six hops that returns to the start") take one line of Cypher and a delicate recursive CTE in SQL.

For one or two hops over indexed tables, PostgreSQL is usually just as fast. Choose a graph store when paths are long, irregular, or themselves the answer.

### Modeling guidance

- **Nouns become nodes, verbs become relationships.** Attributes of the relationship go on the edge: `(:User)-[:RATED {stars: 4}]->(:Film)`.
- **A relationship that needs its own relationships becomes a node.** An order links a customer, products, a payment and a shipment, so it is a node.
- **Index the entry points.** The traversal is cheap once started, but finding `name: 'Alice'` still needs an index.
- **Watch supernodes.** A country node with ten million residents makes every path through it explode. Store the country as a property, or split its edges by type or period.

### Property graphs, RDF, and standards

**Property graphs** (Neo4j, Memgraph, Neptune) are queried with Cypher, openCypher or Gremlin. **RDF** stores (GraphDB, Stardog, Neptune) hold subject-predicate-object triples queried with SPARQL, and suit linked data and formal ontologies.

There are now two ISO standards for property graphs. **GQL** (ISO/IEC 39075:2024) is a standalone language close to Cypher. **SQL/PGQ** (part 16 of SQL:2023) adds `GRAPH_TABLE` pattern matching over ordinary tables, and Oracle Database supports it. PostgreSQL 19 had SQL/PGQ in its betas but reverted it in September 2026 before release, so guides written during the beta describe a feature that did not ship.

## Time-Series Databases

A time-series database assumes that data is appended in roughly time order, almost never updated, read by time range, and worthless after a while. A **series** is one metric with one combination of **tags** (`host=web-01, region=eu`). The engine splits time into chunks, compresses old chunks by column, and expires data by deleting whole files.

Compression is where most of the advantage comes from, because neighbouring points are nearly equal. Facebook's Gorilla paper (2015) introduced the scheme that most engines now use a version of:

<figure class="fig">
<svg viewBox="0 0 720 236" role="img" aria-label="Five readings taken every 60 seconds. Timestamps become differences and then differences of differences, which are nearly all zero. Values are XORed with the previous value, giving zero when unchanged.">
  <text class="th" x="10" y="38">timestamp</text><text class="th" x="10" y="80">difference</text><text class="th" x="10" y="122">diff. of diff.</text>
  <text class="th" x="10" y="174">value</text><text class="th" x="10" y="216">XOR with last</text>
  <rect class="w1" x="130" y="16" width="112" height="32"/><rect class="w1" x="246" y="16" width="112" height="32"/><rect class="w1" x="362" y="16" width="112" height="32"/><rect class="w1" x="478" y="16" width="112" height="32"/><rect class="w1" x="594" y="16" width="112" height="32"/>
  <text class="tm" x="186" y="37" text-anchor="middle">1790000000</text><text class="tm" x="302" y="37" text-anchor="middle">1790000060</text><text class="tm" x="418" y="37" text-anchor="middle">1790000120</text><text class="tm" x="534" y="37" text-anchor="middle">1790000181</text><text class="tm" x="650" y="37" text-anchor="middle">1790000241</text>
  <rect class="box" x="246" y="58" width="112" height="32"/><rect class="box" x="362" y="58" width="112" height="32"/><rect class="box" x="478" y="58" width="112" height="32"/><rect class="box" x="594" y="58" width="112" height="32"/>
  <text class="tm" x="302" y="79" text-anchor="middle">60</text><text class="tm" x="418" y="79" text-anchor="middle">60</text><text class="tm" x="534" y="79" text-anchor="middle">61</text><text class="tm" x="650" y="79" text-anchor="middle">60</text>
  <rect class="w3" x="362" y="100" width="112" height="32"/><rect class="w2" x="478" y="100" width="112" height="32"/><rect class="w2" x="594" y="100" width="112" height="32"/>
  <text class="tm" x="418" y="121" text-anchor="middle">0&#160;&#160;(1 bit)</text><text class="tm" x="534" y="121" text-anchor="middle">+1&#160;&#160;(9 bits)</text><text class="tm" x="650" y="121" text-anchor="middle">-1&#160;&#160;(9 bits)</text>
  <rect class="w1" x="130" y="152" width="112" height="32"/><rect class="w1" x="246" y="152" width="112" height="32"/><rect class="w1" x="362" y="152" width="112" height="32"/><rect class="w1" x="478" y="152" width="112" height="32"/><rect class="w1" x="594" y="152" width="112" height="32"/>
  <text class="tm" x="186" y="173" text-anchor="middle">22.5</text><text class="tm" x="302" y="173" text-anchor="middle">22.5</text><text class="tm" x="418" y="173" text-anchor="middle">22.5</text><text class="tm" x="534" y="173" text-anchor="middle">23.0</text><text class="tm" x="650" y="173" text-anchor="middle">23.0</text>
  <rect class="w3" x="246" y="194" width="112" height="32"/><rect class="w3" x="362" y="194" width="112" height="32"/><rect class="w2" x="478" y="194" width="112" height="32"/><rect class="w3" x="594" y="194" width="112" height="32"/>
  <text class="tm" x="302" y="215" text-anchor="middle">0&#160;&#160;(1 bit)</text><text class="tm" x="418" y="215" text-anchor="middle">0&#160;&#160;(1 bit)</text><text class="tm" x="534" y="215" text-anchor="middle">few bits set</text><text class="tm" x="650" y="215" text-anchor="middle">0&#160;&#160;(1 bit)</text>
</svg>
<figcaption>A regular reading that repeats its value costs 2 bits instead of 16 bytes. Across Facebook's production metrics the average was 1.37 bytes per point. Jitter in the timestamps and noise in the last decimal places are what you pay for.</figcaption>
</figure>

**What that does to a budget.** 10,000 devices reporting one value every 10 seconds produce 86.4 million points a day. At 16 bytes each that is 1.4 GB a day, and at 1.37 bytes it is 118 MB. An hourly rollup has 360 times fewer rows and can be kept for years.

TimescaleDB, from the company now called TigerData, does this inside PostgreSQL:

```sql
CREATE TABLE metrics (
    time        timestamptz NOT NULL,
    device_id   int         NOT NULL,
    temperature double precision
) WITH (
    tsdb.hypertable,
    tsdb.partition_column = 'time',
    tsdb.segmentby = 'device_id',        -- compress each device's points together
    tsdb.orderby   = 'time DESC'
);

CREATE MATERIALIZED VIEW metrics_hourly
WITH (timescaledb.continuous) AS
SELECT time_bucket('1 hour', time) AS hour, device_id,
       avg(temperature) AS avg_temp, max(temperature) AS max_temp
FROM metrics
GROUP BY hour, device_id;

-- Refresh it every hour; only buckets whose data changed are recomputed
SELECT add_continuous_aggregate_policy('metrics_hourly',
    start_offset => INTERVAL '3 hours', end_offset => INTERVAL '1 hour',
    schedule_interval => INTERVAL '1 hour');

SELECT add_retention_policy('metrics', INTERVAL '30 days');
```

InfluxDB 3 (generally available since 2025) stores Parquet files on local disk or object storage and is queried with SQL or InfluxQL. Prometheus is a monitoring system with a time-series store inside, and pulls metrics itself. Amazon Timestream for LiveAnalytics has been closed to new customers since June 2025; AWS points new projects to managed InfluxDB.

### Modeling guidance

- **Keep tag cardinality bounded.** Each new combination of tag values is a new series with its own index entry. Take 50 hosts, 20 endpoints and 5 status classes: 5,000 series. Add a `user_id` tag with 100,000 users and the limit is 500 million. This is the most common way to bring down Prometheus. Put unbounded identifiers in logs or traces.
- **Store what can be combined.** Hourly averages cannot be averaged into a correct daily value unless every hour has the same count, and percentiles cannot be combined at all. Keep sum and count, or a histogram.
- **Send points roughly in time order.** Late data that lands in a compressed chunk is accepted but costs much more.

## Vector Search

An **embedding** model maps text or images to vectors so that similar meanings lie close together. Finding the nearest vectors exactly means comparing against all of them, so engines use **approximate nearest-neighbour** indexes, chiefly HNSW graphs and IVF clusters, which give up a little recall for a large speedup. [Retrieval](../../llm/retrieval.html) has a lab that walks through such a graph.

```sql
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE doc_chunks (
    id        bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    tenant_id bigint NOT NULL,
    model     text   NOT NULL,             -- which embedding model produced the vector
    body      text   NOT NULL,
    embedding vector(1024) NOT NULL
);
CREATE INDEX ON doc_chunks USING hnsw (embedding vector_cosine_ops);

-- Keep searching if the filter discards hits. Needed on pgvector 0.8;
-- iterative scans are on by default for HNSW since 1.0 (December 2026)
SET hnsw.iterative_scan = strict_order;
SELECT id, body
FROM doc_chunks
WHERE tenant_id = 7
ORDER BY embedding <=> $1                  -- $1: query embedding, <=> is cosine distance
LIMIT 10;
```

Three modelling points decide whether this works:

- **Filters and approximate indexes interact badly.** Without iterative scans, the index returns its nearest 40 candidates (the default `hnsw.ef_search`) and *then* the filter runs. If tenant 7 owns 1% of the rows, on average 0.4 of the 40 survive. Iterative scans, partial indexes or partitioning by tenant fix it.
- **Vectors from different models cannot be compared.** Record the model, and plan for re-embedding everything when you change it.
- **Size it.** A 1,024-dimension single-precision vector takes 4 KB, so ten million of them take 41 GB before the index, and HNSW wants to be in memory. Half-precision or binary quantization cuts this by 2 or 32 times.

Keeping vectors beside the rows they describe keeps deletes and permissions consistent, which is the argument for pgvector and its equivalents. Dedicated engines (Milvus, Qdrant, Weaviate, Pinecone) make sense at very large scale or under heavy filtered load.

## Choosing a Model

| Model | Query by | Joins | Choose it when | Avoid it when |
|---|---|---|---|---|
| **Document** | Any indexed field | `$lookup`, costly at scale | You load and save whole aggregates | Entities are queried from many directions |
| **Key-value** | Exact key | None | You always know the key | You must search by attribute |
| **Wide-column** | Partition key, then a clustering range | None | Writes are huge and queries are fixed | Queries are ad hoc, or rows are often deleted |
| **Graph** | Patterns from a start node | Native | Path length varies or is unknown | You mostly aggregate over everything |
| **Time-series** | Time range and tags | Limited | Data is appended and expires | Rows are updated |
| **Vector** | Similarity, plus filters | Depends on the host engine | Meaning matters more than exact words | Exact matching is enough |
| **Relational** | Anything | Native | The questions will change | One primary cannot take the writes |

[Distributed & NoSQL Databases](distributed-and-nosql.html#choosing-a-database) turns this into product choices.

### Polyglot persistence and multi-model convergence

Large systems often combine stores, each with its best access pattern, and pay by keeping copies in step. Meanwhile the models are converging. PostgreSQL covers documents (`jsonb`), time series (TimescaleDB) and vectors (pgvector), and document and key-value stores have gained transactions and secondary indexes. One well-run PostgreSQL covers most applications. Add a specialised store when a measured access pattern has outgrown it.

## See also

- [Distributed & NoSQL Databases](distributed-and-nosql.html): partitioning, CAP and choosing a product.
- [Replication & Consensus](replication-and-consensus.html): the quorums behind Dynamo-style stores.
- [Modeling & Normalization](modeling.html): the relational counterpart, including `jsonb`.
- [Storage Engines & Recovery](storage-internals.html): B+ trees, LSM trees and columnar layout.
- [AWS Databases](../aws/databases.html): DynamoDB and the managed services.
