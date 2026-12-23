---
layout: docs
title: "Database Design: Indexing & Query Execution"
description: "Why an index makes a query fast, how to design one, when it hurts, and how to read what the planner chose."
permalink: /docs/technology/database-design/indexing-and-queries.html
---

SQL says *what* rows you want and leaves the database to decide *how* to find them. This page covers both halves of that bargain: the **indexes** that make selective lookups cheap, and the **planner** that decides whether to use them. By the end you should be able to choose an index for a query, predict when it will be ignored, and find the wrong estimate in a slow plan.

Examples use PostgreSQL. Plans and measurements marked as such were taken on PostgreSQL 19.0 (released November 2026) with all data in memory; page counts are repeatable, timings only indicative. The concepts carry over to MySQL/InnoDB, SQL Server and Oracle under different names.

<span id="indexing-making-queries-lightning-fast"></span>

## Why indexes matter

Without an index, the only way to answer `WHERE email = 'john@example.com'` is a **sequential scan**: read every page of the table and test every row. A B+ tree index replaces that with a descent from root to leaf, which costs about $\log_f N$ page reads for fan-out $f$. The fan-out is what makes it work. A `bigint` index fits 367 entries in a leaf page and 285 children under each inner page, so measured heights grow very slowly:

| Rows | Index pages | Levels (pages read to reach a leaf) |
|---:|---:|---:|
| 1,000 | 5 | 2 |
| 100,000 | 276 | 2 |
| 1,000,000 | 2,745 | 3 |
| 10,000,000 | 27,422 | 3 |

Three levels hold up to about $285^2 \times 367 \approx 30$ million `bigint` keys, and a fourth takes it past 8 billion.

### Watch a B+ tree grow {#watch-a-b-tree-grow}

{% include lab.html id="btree" title="B+ tree: insert, search, range scan" caption="Each box is one disk page. Insert until a leaf overflows and watch the split send a separator up to its parent. Then compare key orders: ascending keys always land in the last leaf, so with the fast path that PostgreSQL uses for that case the pages stay full, while random keys split pages all over the tree. Tap a leaf key to search for it." %}

Two things to take from it. A search costs one page per level, however many leaves there are. And insertion order decides how full the pages end up: loading 2 million UUID primary keys into PostgreSQL left leaf pages 71% full with random UUIDv4 and 90% full with time-ordered UUIDv7, an index of 76 MB against 60 MB. The random order also touches pages throughout the index, so on a table larger than memory each insert risks a disk read.

### From index entry to row

An index entry stores the key plus a pointer to the row. In PostgreSQL that is a *tuple ID*, the heap page and slot. In InnoDB it is the row's primary key, because the table itself is a B+ tree clustered on the primary key. How the executor follows those pointers determines which scan appears in a plan:

<figure class="fig fig--wide">
<svg viewBox="0 0 720 216" role="img" aria-label="Heap pages visited by an index scan, a bitmap heap scan and a sequential scan for the same ten matching rows">
<text x="0" y="20" class="th">Index scan: heap pages in key order</text>
<text x="720" y="20" class="t2" text-anchor="end">10 fetches, 2 pages visited twice</text>
<rect class="box" x="0" y="30" width="26" height="30"/>
<rect class="hot" x="30" y="30" width="26" height="30"/>
<text x="43" y="50" class="t2" text-anchor="middle">9</text>
<rect class="box" x="60" y="30" width="26" height="30"/>
<rect class="hot" x="90" y="30" width="26" height="30"/>
<text x="103" y="50" class="t2" text-anchor="middle">2,5</text>
<rect class="box" x="120" y="30" width="26" height="30"/>
<rect class="box" x="150" y="30" width="26" height="30"/>
<rect class="hot" x="180" y="30" width="26" height="30"/>
<text x="193" y="50" class="t2" text-anchor="middle">7</text>
<rect class="box" x="210" y="30" width="26" height="30"/>
<rect class="box" x="240" y="30" width="26" height="30"/>
<rect class="hot" x="270" y="30" width="26" height="30"/>
<text x="283" y="50" class="t2" text-anchor="middle">3</text>
<rect class="box" x="300" y="30" width="26" height="30"/>
<rect class="box" x="330" y="30" width="26" height="30"/>
<rect class="hot" x="360" y="30" width="26" height="30"/>
<text x="373" y="50" class="t2" text-anchor="middle">6</text>
<rect class="box" x="390" y="30" width="26" height="30"/>
<rect class="hot" x="420" y="30" width="26" height="30"/>
<text x="433" y="50" class="t2" text-anchor="middle">10</text>
<rect class="box" x="450" y="30" width="26" height="30"/>
<rect class="box" x="480" y="30" width="26" height="30"/>
<rect class="hot" x="510" y="30" width="26" height="30"/>
<text x="523" y="50" class="t2" text-anchor="middle">1,8</text>
<rect class="box" x="540" y="30" width="26" height="30"/>
<rect class="box" x="570" y="30" width="26" height="30"/>
<rect class="hot" x="600" y="30" width="26" height="30"/>
<text x="613" y="50" class="t2" text-anchor="middle">4</text>
<rect class="box" x="630" y="30" width="26" height="30"/>
<rect class="box" x="660" y="30" width="26" height="30"/>
<rect class="box" x="690" y="30" width="26" height="30"/>
<text x="0" y="94" class="th">Bitmap heap scan: the same pages in physical order</text>
<text x="720" y="94" class="t2" text-anchor="end">8 pages, each read once</text>
<rect class="box" x="0" y="104" width="26" height="30"/>
<rect class="hot" x="30" y="104" width="26" height="30"/>
<text x="43" y="124" class="t2" text-anchor="middle">1</text>
<rect class="box" x="60" y="104" width="26" height="30"/>
<rect class="hot" x="90" y="104" width="26" height="30"/>
<text x="103" y="124" class="t2" text-anchor="middle">2</text>
<rect class="box" x="120" y="104" width="26" height="30"/>
<rect class="box" x="150" y="104" width="26" height="30"/>
<rect class="hot" x="180" y="104" width="26" height="30"/>
<text x="193" y="124" class="t2" text-anchor="middle">3</text>
<rect class="box" x="210" y="104" width="26" height="30"/>
<rect class="box" x="240" y="104" width="26" height="30"/>
<rect class="hot" x="270" y="104" width="26" height="30"/>
<text x="283" y="124" class="t2" text-anchor="middle">4</text>
<rect class="box" x="300" y="104" width="26" height="30"/>
<rect class="box" x="330" y="104" width="26" height="30"/>
<rect class="hot" x="360" y="104" width="26" height="30"/>
<text x="373" y="124" class="t2" text-anchor="middle">5</text>
<rect class="box" x="390" y="104" width="26" height="30"/>
<rect class="hot" x="420" y="104" width="26" height="30"/>
<text x="433" y="124" class="t2" text-anchor="middle">6</text>
<rect class="box" x="450" y="104" width="26" height="30"/>
<rect class="box" x="480" y="104" width="26" height="30"/>
<rect class="hot" x="510" y="104" width="26" height="30"/>
<text x="523" y="124" class="t2" text-anchor="middle">7</text>
<rect class="box" x="540" y="104" width="26" height="30"/>
<rect class="box" x="570" y="104" width="26" height="30"/>
<rect class="hot" x="600" y="104" width="26" height="30"/>
<text x="613" y="124" class="t2" text-anchor="middle">8</text>
<rect class="box" x="630" y="104" width="26" height="30"/>
<rect class="box" x="660" y="104" width="26" height="30"/>
<rect class="box" x="690" y="104" width="26" height="30"/>
<text x="0" y="168" class="th">Sequential scan: every page in physical order</text>
<text x="720" y="168" class="t2" text-anchor="end">24 pages, no index needed</text>
<rect class="hot" x="0" y="178" width="26" height="30"/>
<text x="13" y="198" class="t2" text-anchor="middle">1</text>
<rect class="hot" x="30" y="178" width="26" height="30"/>
<text x="43" y="198" class="t2" text-anchor="middle">2</text>
<rect class="hot" x="60" y="178" width="26" height="30"/>
<text x="73" y="198" class="t2" text-anchor="middle">3</text>
<rect class="hot" x="90" y="178" width="26" height="30"/>
<text x="103" y="198" class="t2" text-anchor="middle">4</text>
<rect class="hot" x="120" y="178" width="26" height="30"/>
<text x="133" y="198" class="t2" text-anchor="middle">5</text>
<rect class="hot" x="150" y="178" width="26" height="30"/>
<text x="163" y="198" class="t2" text-anchor="middle">6</text>
<rect class="hot" x="180" y="178" width="26" height="30"/>
<text x="193" y="198" class="t2" text-anchor="middle">7</text>
<rect class="hot" x="210" y="178" width="26" height="30"/>
<text x="223" y="198" class="t2" text-anchor="middle">8</text>
<rect class="hot" x="240" y="178" width="26" height="30"/>
<text x="253" y="198" class="t2" text-anchor="middle">9</text>
<rect class="hot" x="270" y="178" width="26" height="30"/>
<text x="283" y="198" class="t2" text-anchor="middle">10</text>
<rect class="hot" x="300" y="178" width="26" height="30"/>
<text x="313" y="198" class="t2" text-anchor="middle">11</text>
<rect class="hot" x="330" y="178" width="26" height="30"/>
<text x="343" y="198" class="t2" text-anchor="middle">12</text>
<rect class="hot" x="360" y="178" width="26" height="30"/>
<text x="373" y="198" class="t2" text-anchor="middle">13</text>
<rect class="hot" x="390" y="178" width="26" height="30"/>
<text x="403" y="198" class="t2" text-anchor="middle">14</text>
<rect class="hot" x="420" y="178" width="26" height="30"/>
<text x="433" y="198" class="t2" text-anchor="middle">15</text>
<rect class="hot" x="450" y="178" width="26" height="30"/>
<text x="463" y="198" class="t2" text-anchor="middle">16</text>
<rect class="hot" x="480" y="178" width="26" height="30"/>
<text x="493" y="198" class="t2" text-anchor="middle">17</text>
<rect class="hot" x="510" y="178" width="26" height="30"/>
<text x="523" y="198" class="t2" text-anchor="middle">18</text>
<rect class="hot" x="540" y="178" width="26" height="30"/>
<text x="553" y="198" class="t2" text-anchor="middle">19</text>
<rect class="hot" x="570" y="178" width="26" height="30"/>
<text x="583" y="198" class="t2" text-anchor="middle">20</text>
<rect class="hot" x="600" y="178" width="26" height="30"/>
<text x="613" y="198" class="t2" text-anchor="middle">21</text>
<rect class="hot" x="630" y="178" width="26" height="30"/>
<text x="643" y="198" class="t2" text-anchor="middle">22</text>
<rect class="hot" x="660" y="178" width="26" height="30"/>
<text x="673" y="198" class="t2" text-anchor="middle">23</text>
<rect class="hot" x="690" y="178" width="26" height="30"/>
<text x="703" y="198" class="t2" text-anchor="middle">24</text>
</svg>
<figcaption>Ten matching rows spread over a 24-page table; the numbers give the order of page reads. The index scan returns rows already sorted by key but jumps around the table. The bitmap scan sorts the page numbers first, which removes the repeats and the backward jumps, but loses the key order.</figcaption>
</figure>

There is a fourth option. If the index already contains every column the query needs, an **index-only scan** can skip the heap altogether (see [Covering indexes](#covering-indexes)). Splits, fill factor and page layout are covered in [Storage Engines & Recovery](storage-internals.html#b-trees).

## Index Types

The right structure follows from the *shape* of the predicate you run most often.

| Index type | Answers | Ordered / ranges | Typical use | Availability |
|---|---|---|---|---|
| **B-tree** (B+ tree) | `=`, `<`, `>`, `BETWEEN`, `IN`, `IS NULL`, `LIKE 'prefix%'`, `ORDER BY` | Yes | The default for almost everything | All engines |
| **Hash** | `=` only | No | Very long keys where only equality matters | PostgreSQL (crash-safe since 10), MySQL MEMORY; InnoDB uses an internal *adaptive* hash |
| **GIN** (inverted) | Containment: `@>`, `?`, `&&`, full-text `@@`, trigram `LIKE '%x%'` | No | `jsonb`, arrays, `tsvector`, `pg_trgm` | PostgreSQL |
| **GiST / SP-GiST** | Overlap, containment, nearest-neighbour (`<->`) | Partial | Geometry (PostGIS), ranges, exclusion constraints, IP ranges | PostgreSQL |
| **BRIN** (block range) | Range predicates on physically ordered data | Coarse | Append-only time-series, logs | PostgreSQL; similar zone maps in Oracle, ClickHouse, Snowflake |
| **Bitmap** (persistent) | `=` on low-cardinality columns, combined with AND/OR | No | Read-mostly warehouse filters | Oracle and other DW engines. PostgreSQL has no stored bitmap index; it builds bitmaps on the fly in *Bitmap Index Scans* |
| **Full-text** | Word and phrase matching with ranking | No | Article and product search | PostgreSQL (`tsvector` + GIN), MySQL `FULLTEXT`, SQL Server |
| **Vector** (HNSW, IVFFlat) | Approximate nearest-neighbour on embeddings | No | Semantic search, retrieval-augmented generation | `pgvector`, dedicated vector stores |

Notes on the less obvious rows:

- **B-tree** is the default because one structure serves equality, ranges and ordering, and it stays balanced under writes. If you are unsure, use a B-tree.
- **Hash** indexes are smaller and faster than B-trees only for equality on wide keys. They cannot serve ranges or sorting, and PostgreSQL hash indexes support neither `UNIQUE` nor multiple columns, so they rarely win in practice.
- **GIN** indexes map each *element* (a word, an array member, a JSON key) to the rows containing it. They are fast to read and slow to update; PostgreSQL buffers updates in a *pending list* (`fastupdate`) to soften the write cost. PostgreSQL 18 and later can build GIN indexes in parallel.
- **BRIN** stores only the minimum and maximum of each range of pages (128 by default). On a million-row table it took 24 kB against 21 MB for the B-tree. It only helps when the column's values correlate with physical row order, for example an `inserted_at` column on an append-only table.
- **Vector indexes** trade exactness for speed. A `WHERE` clause is applied after the approximate search, which can leave too few rows; `pgvector` handles this with *iterative index scans*, available since 0.8.0 and on by default for HNSW since 1.0.0 (December 2026). [NoSQL Data Models](nosql-data-models.html) covers vector stores.

## Designing Indexes

Once the structure is chosen, the design questions are *which columns*, *in what order*, and *which rows*.

### Composite indexes and column order

A composite B-tree on `(a, b, c)` is sorted by `a`, then by `b` within each `a`, then by `c`. It can seek directly to a contiguous slice for predicates on `a`, on `a, b`, or on `a, b, c` (the **leftmost-prefix rule**), but not for a predicate on `b` alone, because rows with a given `b` are scattered across every value of `a`.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 232" role="img" aria-label="Thirteen composite index entries sorted by customer then date, and which of them three predicates select">
<text x="0" y="18" class="th">Index on (customer_id, order_date), entries in stored order</text>
<rect class="w1" x="0" y="28" width="52.3846" height="42"/>
<text x="26.1923" y="46" class="th" text-anchor="middle">1</text>
<text x="26.1923" y="62" class="t2" text-anchor="middle">01-05</text>
<rect class="w1" x="55.3846" y="28" width="52.3846" height="42"/>
<text x="81.5769" y="46" class="th" text-anchor="middle">1</text>
<text x="81.5769" y="62" class="t2" text-anchor="middle">02-11</text>
<rect class="w1" x="110.769" y="28" width="52.3846" height="42"/>
<text x="136.962" y="46" class="th" text-anchor="middle">1</text>
<text x="136.962" y="62" class="t2" text-anchor="middle">03-02</text>
<rect class="w2" x="166.154" y="28" width="52.3846" height="42"/>
<text x="192.346" y="46" class="th" text-anchor="middle">2</text>
<text x="192.346" y="62" class="t2" text-anchor="middle">01-09</text>
<rect class="w2" x="221.538" y="28" width="52.3846" height="42"/>
<text x="247.731" y="46" class="th" text-anchor="middle">2</text>
<text x="247.731" y="62" class="t2" text-anchor="middle">01-30</text>
<rect class="w2" x="276.923" y="28" width="52.3846" height="42"/>
<text x="303.115" y="46" class="th" text-anchor="middle">2</text>
<text x="303.115" y="62" class="t2" text-anchor="middle">02-14</text>
<rect class="w2" x="332.308" y="28" width="52.3846" height="42"/>
<text x="358.5" y="46" class="th" text-anchor="middle">2</text>
<text x="358.5" y="62" class="t2" text-anchor="middle">03-21</text>
<rect class="w3" x="387.692" y="28" width="52.3846" height="42"/>
<text x="413.885" y="46" class="th" text-anchor="middle">3</text>
<text x="413.885" y="62" class="t2" text-anchor="middle">01-02</text>
<rect class="w3" x="443.077" y="28" width="52.3846" height="42"/>
<text x="469.269" y="46" class="th" text-anchor="middle">3</text>
<text x="469.269" y="62" class="t2" text-anchor="middle">02-20</text>
<rect class="w3" x="498.462" y="28" width="52.3846" height="42"/>
<text x="524.654" y="46" class="th" text-anchor="middle">3</text>
<text x="524.654" y="62" class="t2" text-anchor="middle">03-08</text>
<rect class="w4" x="553.846" y="28" width="52.3846" height="42"/>
<text x="580.038" y="46" class="th" text-anchor="middle">4</text>
<text x="580.038" y="62" class="t2" text-anchor="middle">01-17</text>
<rect class="w4" x="609.231" y="28" width="52.3846" height="42"/>
<text x="635.423" y="46" class="th" text-anchor="middle">4</text>
<text x="635.423" y="62" class="t2" text-anchor="middle">02-25</text>
<rect class="w4" x="664.615" y="28" width="52.3846" height="42"/>
<text x="690.808" y="46" class="th" text-anchor="middle">4</text>
<text x="690.808" y="62" class="t2" text-anchor="middle">03-30</text>
<text x="0" y="100" class="tm">customer_id = 2</text>
<text x="717" y="100" class="t2" text-anchor="end">one slice of 4</text>
<rect class="box" x="0" y="108" width="52.3846" height="14"/>
<rect class="box" x="55.3846" y="108" width="52.3846" height="14"/>
<rect class="box" x="110.769" y="108" width="52.3846" height="14"/>
<rect class="fa" x="166.154" y="108" width="52.3846" height="14"/>
<rect class="fa" x="221.538" y="108" width="52.3846" height="14"/>
<rect class="fa" x="276.923" y="108" width="52.3846" height="14"/>
<rect class="fa" x="332.308" y="108" width="52.3846" height="14"/>
<rect class="box" x="387.692" y="108" width="52.3846" height="14"/>
<rect class="box" x="443.077" y="108" width="52.3846" height="14"/>
<rect class="box" x="498.462" y="108" width="52.3846" height="14"/>
<rect class="box" x="553.846" y="108" width="52.3846" height="14"/>
<rect class="box" x="609.231" y="108" width="52.3846" height="14"/>
<rect class="box" x="664.615" y="108" width="52.3846" height="14"/>
<text x="0" y="152" class="tm">customer_id = 2 AND order_date &gt;= '02-01'</text>
<text x="717" y="152" class="t2" text-anchor="end">one slice of 2</text>
<rect class="box" x="0" y="160" width="52.3846" height="14"/>
<rect class="box" x="55.3846" y="160" width="52.3846" height="14"/>
<rect class="box" x="110.769" y="160" width="52.3846" height="14"/>
<rect class="box" x="166.154" y="160" width="52.3846" height="14"/>
<rect class="box" x="221.538" y="160" width="52.3846" height="14"/>
<rect class="fa" x="276.923" y="160" width="52.3846" height="14"/>
<rect class="fa" x="332.308" y="160" width="52.3846" height="14"/>
<rect class="box" x="387.692" y="160" width="52.3846" height="14"/>
<rect class="box" x="443.077" y="160" width="52.3846" height="14"/>
<rect class="box" x="498.462" y="160" width="52.3846" height="14"/>
<rect class="box" x="553.846" y="160" width="52.3846" height="14"/>
<rect class="box" x="609.231" y="160" width="52.3846" height="14"/>
<rect class="box" x="664.615" y="160" width="52.3846" height="14"/>
<text x="0" y="204" class="tm">order_date &gt;= '02-01'</text>
<text x="717" y="204" class="t2" text-anchor="end">4 fragments</text>
<rect class="box" x="0" y="212" width="52.3846" height="14"/>
<rect class="fa" x="55.3846" y="212" width="52.3846" height="14"/>
<rect class="fa" x="110.769" y="212" width="52.3846" height="14"/>
<rect class="box" x="166.154" y="212" width="52.3846" height="14"/>
<rect class="box" x="221.538" y="212" width="52.3846" height="14"/>
<rect class="fa" x="276.923" y="212" width="52.3846" height="14"/>
<rect class="fa" x="332.308" y="212" width="52.3846" height="14"/>
<rect class="box" x="387.692" y="212" width="52.3846" height="14"/>
<rect class="fa" x="443.077" y="212" width="52.3846" height="14"/>
<rect class="fa" x="498.462" y="212" width="52.3846" height="14"/>
<rect class="box" x="553.846" y="212" width="52.3846" height="14"/>
<rect class="fa" x="609.231" y="212" width="52.3846" height="14"/>
<rect class="fa" x="664.615" y="212" width="52.3846" height="14"/>
</svg>
<figcaption>A seek is cheap when the matching entries are contiguous. Dates are sorted only within a customer, so the third predicate matches one fragment per customer. Skip scan visits those fragments one probe at a time.</figcaption>
</figure>

```sql
CREATE INDEX idx_orders_customer_date ON orders (customer_id, order_date);

-- Seek on the leading column
SELECT * FROM orders WHERE customer_id = 123;
-- Seek on customer_id, then range-scan order_date inside that slice
SELECT * FROM orders WHERE customer_id = 123 AND order_date > '2026-01-01';
-- Leading column unconstrained: no contiguous slice (but see skip scan below)
SELECT * FROM orders WHERE order_date > '2026-01-01';
```

A reliable ordering heuristic is **equality, sort, range** (ESR): put columns tested with `=` first, then the column used by `ORDER BY`, then the column with a range predicate. A range predicate on a column ends the seekable prefix: every column after it can only be used as a filter within the scanned range.

**Skip scan.** PostgreSQL 18 added *skip scan* for multicolumn B-trees (MySQL has had it since 8.0.13, Oracle for much longer). When the leading column is unconstrained, the scan runs one probe per distinct leading value. That is cheap only if there are few of them. Filtering 200,000 orders on `order_date` alone, PostgreSQL used an index on `(status, order_date)`, where `status` has four values, with 9 index searches and 20 index pages. Given `(customer_id, order_date)` with about 100,000 customers instead, it scanned the whole table. Skip scan rescues an imperfect index; it does not make column order irrelevant.

### Covering indexes

If every column a query needs is in the index, the executor can answer from the index alone: an **Index Only Scan** in PostgreSQL, a *covering index* in MySQL and SQL Server.

```sql
CREATE INDEX idx_orders_covering
    ON orders (customer_id, order_date)
    INCLUDE (total, status);
```

`INCLUDE` columns (PostgreSQL 11+, SQL Server) are stored in the leaf pages but are not part of the sort key, so they cost space but do not affect ordering or uniqueness. In InnoDB every secondary index implicitly contains the primary key, so a query needing only indexed columns plus the primary key is already covered.

In PostgreSQL an index-only scan still has to confirm that each row is visible to the current snapshot. It skips the heap only for pages marked *all-visible* in the visibility map, which `VACUUM` maintains; on a heavily updated table that has not been vacuumed recently, the plan shows a large `Heap Fetches` count and most of the benefit disappears.

### Partial and expression indexes

A **partial index** covers only the rows matching a predicate. It is smaller, cheaper to maintain, and can enforce conditional uniqueness:

```sql
-- Only active users are ever looked up by email
CREATE INDEX idx_active_users_email ON users (email) WHERE active;

-- At most one open order per customer
CREATE UNIQUE INDEX one_open_order ON orders (customer_id) WHERE status = 'open';
```

The planner uses a partial index only when it can prove the query's `WHERE` clause implies the index predicate, so write the predicate the same way in both places.

An **expression index** indexes the result of a function, which is the fix when a query must filter on a computed value:

```sql
CREATE INDEX idx_users_email_lower ON users (lower(email));
SELECT * FROM users WHERE lower(email) = 'john@example.com';   -- uses the index
```

### Building indexes on live tables

A plain `CREATE INDEX` in PostgreSQL takes a `SHARE` lock on the table: reads continue, but every `INSERT`, `UPDATE` and `DELETE` waits until the build finishes. On a large production table use the concurrent form, which takes the weaker `SHARE UPDATE EXCLUSIVE` lock:

```sql
CREATE INDEX CONCURRENTLY idx_orders_status ON orders (status);
REINDEX INDEX CONCURRENTLY idx_orders_status;      -- PostgreSQL 12+
DROP INDEX CONCURRENTLY idx_orders_status;
```

Concurrent builds scan the table twice and wait for existing transactions to finish, so they are slower. They cannot run inside a transaction block, and a failed build leaves an `INVALID` index behind that must be dropped and retried. MySQL's equivalent is online DDL (`ALTER TABLE ... ADD INDEX ..., ALGORITHM=INPLACE, LOCK=NONE`). The full list of lock modes is in [Locks taken by index operations](#locks-taken-by-index-operations); schema-change workflow is covered in [Schema Evolution & Migrations](schema-evolution-and-migrations.html).

> **Dialect note.** MySQL accepts an inline `INDEX idx_name (cols)` clause inside `CREATE TABLE`. That syntax is invalid in PostgreSQL, where every non-constraint index is created with a separate `CREATE INDEX` statement.

## When Indexes Hurt

Every index is a second copy of part of the table that must be kept exactly in sync. The costs:

| Cost | What happens |
|---|---|
| **Write amplification** | Every `INSERT` and `DELETE`, and every `UPDATE` that touches an indexed column, must modify every affected index. Each change is also written to the WAL. Inserting 200,000 rows generated 18 MB of WAL with no index, 42 MB with one, 112 MB with four and 207 MB with eight. |
| **Lost HOT updates** | PostgreSQL can write the new row version on the same page and leave every index alone (a *heap-only tuple* update) only if no indexed column changed and the page has free space. Indexing a frequently updated column disables this: in a test, the same `UPDATE` went from 100% HOT to 0% once its column was indexed. |
| **Storage and cache pressure** | Indexes compete with table pages for the buffer pool. A wide multi-column index can approach the size of the table. |
| **Bloat and maintenance** | Churned indexes accumulate dead entries and half-empty pages; they need `VACUUM` and occasionally `REINDEX CONCURRENTLY`. |
| **Planning overhead** | Each candidate index is another access path the planner must cost. |

Query shapes where an index is the wrong tool:

1. **Low selectivity.** If a predicate matches a large fraction of the table, following each pointer means reading most pages, some many times over, while a sequential scan reads each page once. The crossover depends on how the matching rows are laid out:

   <figure class="fig fig--wide">
   <svg viewBox="0 0 740 300" role="img" aria-label="Planner cost against the share of rows matched for index, bitmap and sequential scans">
   <path class="grid" d="M64 20V250"/>
   <text x="64" y="268" class="t2" text-anchor="middle">0.01%</text>
   <path class="grid" d="M188 20V250"/>
   <text x="188" y="268" class="t2" text-anchor="middle">0.1%</text>
   <path class="grid" d="M312 20V250"/>
   <text x="312" y="268" class="t2" text-anchor="middle">1%</text>
   <path class="grid" d="M436 20V250"/>
   <text x="436" y="268" class="t2" text-anchor="middle">10%</text>
   <path class="grid" d="M560 20V250"/>
   <text x="560" y="268" class="t2" text-anchor="middle">100%</text>
   <path class="grid" d="M64 250H560"/>
   <text x="56" y="254" class="t2" text-anchor="end">10</text>
   <path class="grid" d="M64 192.5H560"/>
   <text x="56" y="196.5" class="t2" text-anchor="end">100</text>
   <path class="grid" d="M64 135H560"/>
   <text x="56" y="139" class="t2" text-anchor="end">1,000</text>
   <path class="grid" d="M64 77.5H560"/>
   <text x="56" y="81.5" class="t2" text-anchor="end">10,000</text>
   <path class="grid" d="M64 20H560"/>
   <text x="56" y="24" class="t2" text-anchor="end">100,000</text>
   <path class="axis" d="M64 250H560"/>
   <text x="312" y="290" class="t2" text-anchor="middle">share of rows matched</text>
   <text x="64" y="12" class="t2">planner cost (seq_page_cost units)</text>
   <path class="s1" d="M64.0 161.2L123.2 134.7L188.0 105.3L247.2 79.4L312.0 53.9L349.3 40.7L371.2 35.3L398.7 35.0L416.8 34.7L436.0 34.4L457.8 33.8L473.3 33.2L495.2 32.1L510.7 31.0L522.7 29.9L540.8 28.0L560.0 25.4"/>
   <path class="s2" d="M64.0 162.7L123.2 137.3L188.0 110.4L247.2 88.6L312.0 71.8L349.3 68.0L371.2 68.7L398.7 67.6L416.8 66.6L436.0 65.2L457.8 63.0L473.3 61.0L495.2 57.5L510.7 54.3L522.7 51.4L540.8 46.7L560.0 40.9"/>
   <path class="s3" d="M64.0 53.8L123.2 53.8L188.0 53.8L247.2 53.8L312.0 53.8L349.3 53.8L371.2 53.8L398.7 53.8L416.8 53.8L436.0 53.8L457.8 53.8L473.3 53.8L495.2 53.8L510.7 53.8L522.7 53.8L540.8 53.8L560.0 53.8"/>
   <path class="s1 dash" d="M64.0 247.1L123.2 235.6L188.0 211.2L247.2 185.0L312.0 155.8L349.3 138.5L371.2 128.9L398.7 116.8L416.8 108.5L436.0 99.5L457.8 89.1L473.3 81.6L495.2 71.4L510.7 64.1L522.7 58.6L540.8 50.5L560.0 41.7"/>
   <text x="568" y="29.3758">index scan, random order</text>
   <text x="568" y="49.9285">bitmap scan</text>
   <text x="568" y="73.7584">sequential scan</text>
   <text x="363.328" y="157.907">index scan, column in</text>
   <text x="363.328" y="174.907">physical order</text>
   </svg>
   <figcaption>Costs reported by PostgreSQL 19 for a million-row, 13,376-page table at default settings. For a randomly placed column the plain index scan loses to a full scan at about 1% of rows, while the bitmap scan holds on to about 40%. When the column follows the physical order (dashed) the index wins past 50%. Both axes are logarithmic.</figcaption>
   </figure>

   Lowering `random_page_cost` for SSDs moves the crossover to the right. The planner does this arithmetic for you; your job is to give it good statistics.
2. **The column is wrapped in a function or cast.** The index stores `created_at`, not `EXTRACT(YEAR FROM created_at)`:

   ```sql
   -- Cannot use an index on created_at
   WHERE EXTRACT(YEAR FROM created_at) = 2026
   -- Sargable rewrite: a half-open range
   WHERE created_at >= '2026-01-01' AND created_at < '2027-01-01'
   ```

   Either rewrite the predicate as a range on the bare column, or create an expression index that matches it exactly.
3. **Leading wildcards.** `LIKE '%term'` has no known prefix to seek to. Use a trigram GIN index (`pg_trgm`) or full-text search.
4. **Tiny tables.** A table that fits in a few pages is cheaper to scan than to probe; the planner correctly ignores the index.
5. **Write-heavy ingest paths.** A high-rate event or log table is often best served by few indexes, or by BRIN, with heavier read indexes on a downstream copy.

### Finding unused and missing indexes

Start from measurements, not guesses:

```sql
-- Indexes never used since statistics were last reset
SELECT schemaname, relname, indexrelname, idx_scan,
       pg_size_pretty(pg_relation_size(indexrelid)) AS size
FROM pg_stat_user_indexes
WHERE idx_scan = 0
ORDER BY pg_relation_size(indexrelid) DESC;

-- Tables that are scanned sequentially a lot (candidates for a missing index)
SELECT relname, seq_scan, seq_tup_read, idx_scan
FROM pg_stat_user_tables
ORDER BY seq_tup_read DESC
LIMIT 20;
```

Check `idx_scan` on every replica before dropping an index, because a replica serving reports may use an index the primary never touches, and keep any index that backs a `PRIMARY KEY` or `UNIQUE` constraint. `pg_stat_statements` identifies the queries worth optimising (see [Operations & Monitoring](operations-and-monitoring.html#query-hotspots-pg_stat_statements)), and the `hypopg` extension lets you test a *hypothetical* index with `EXPLAIN` before building it. Managed-service advisors (for example Azure SQL automatic tuning or the index recommendations in cloud Postgres consoles) are useful for generating candidates, but they optimise the workload they have observed: an index that speeds up a weekly report may slow every write on the OLTP path.

## How a Query Is Executed

### The pipeline

1. **Parse:** check syntax and build a parse tree.
2. **Analyse:** resolve table and column names against the catalog, assign types.
3. **Rewrite:** replace views with their definitions and apply row-level-security policies.
4. **Plan:** generate alternative physical plans (access paths for each table, join orders, join algorithms), estimate the cost of each using table statistics, and keep the cheapest.
5. **Execute:** check table and column privileges, then run the chosen plan. Most executors use the *iterator* (Volcano) model: each operator pulls rows from its children one at a time, so rows stream up the tree without materialising intermediate results unless an operator (a sort, a hash build) needs them all.

Prepared statements can skip steps 1–4 on re-execution. PostgreSQL decides per statement whether to reuse a *generic* plan or re-plan with the actual parameter values (`plan_cache_mode`).

### Choosing between plans

Consider:

```sql
SELECT c.customer_id, c.name, SUM(o.total) AS lifetime_value
FROM customers c
JOIN orders o ON o.customer_id = c.customer_id
WHERE c.country = 'USA'
GROUP BY c.customer_id, c.name
HAVING SUM(o.total) > 1000;
```

With 100,000 customers (18% in the USA) and 200,000 orders, the planner weighs plans such as:

- **Filter customers first, then hash join:** scan or index-scan `customers` for the ~18,000 US rows, build a hash table on them, stream `orders` through it.
- **Nested loop from customers:** for each US customer, probe an index on `orders(customer_id)`. Good if there are few US customers and the index exists; poor at 18,000 probes if each probe is a random read.
- **Join everything, filter later:** never competitive, because the planner pushes the `country` filter below the join (see [Relational algebra rewrites](#relational-algebra-rewrites)).

Which one wins depends on estimated row counts, so accurate statistics matter more than any hint.

### Scan and join operators

| Operator | What it does | Cheap when |
|---|---|---|
| **Seq Scan** | Reads every page in order | A large fraction of rows is needed, or the table is small |
| **Index Scan** | Walks the index, fetches each matching heap row | Few rows match; also returns rows in index order |
| **Index Only Scan** | Answers from the index; skips all-visible heap pages | All needed columns are in the index and the table is well vacuumed |
| **Bitmap Index + Bitmap Heap Scan** | Collects matching row pointers into a bitmap, then reads heap pages in physical order; can AND/OR several indexes | A moderate number of rows match, or several indexes are combined |
| **Nested Loop** | For each outer row, scan or probe the inner input | Outer side is small and the inner side has an index on the join key. Cost roughly $O(n \cdot \log m)$ with an index, $O(n \cdot m)$ without |
| **Hash Join** | Build a hash table on the smaller input, probe with the larger | Equality joins on unsorted inputs; build side fits in memory. $O(n + m)$ |
| **Merge Join** | Walk two inputs sorted on the join key in step | Both inputs are already sorted (e.g. by index) or needed sorted anyway; works for large inputs. $O(n + m)$ after sorting |
| **Hash / Group Aggregate** | Group rows with a hash table, or by scanning sorted input | Hash when groups fit in memory; group when input is already sorted |

## Reading EXPLAIN ANALYZE

`EXPLAIN` shows the plan the optimizer chose and its *estimates*. `EXPLAIN ANALYZE` **executes** the statement and adds *measured* times and row counts. Comparing estimates with actuals is the most useful skill for diagnosing slow queries.

`EXPLAIN ANALYZE` really runs the statement, including `INSERT`, `UPDATE` and `DELETE`. To analyse a data-modifying statement without keeping its effects, wrap it in `BEGIN; ... ROLLBACK;`. Since PostgreSQL 18, `EXPLAIN ANALYZE` includes buffer statistics automatically; on older versions ask for them with `EXPLAIN (ANALYZE, BUFFERS)`.

### A plan is a tree

Rows flow from the leaves upward. Read the output bottom-up to follow the data and top-down to see the goal. For the query above, with the row counts from the run below:

```mermaid
flowchart BT
    S1["Seq Scan on orders<br/>200,000 rows"] --> HJ["Hash Join on customer_id<br/>36,194 rows"]
    S2["Seq Scan on customers<br/>country = 'USA'<br/>18,050 rows"] --> H["Hash<br/>table built in memory"]
    H --> HJ
    HJ --> SO["Sort by customer_id<br/>spills to disk"]
    SO --> GA["GroupAggregate<br/>HAVING sum > 1000<br/>1,061 rows"]
```

### An annotated plan

This is real output from PostgreSQL 19, lightly trimmed. Left alone, the planner aggregates with an in-memory hash table; here `work_mem` was cut to 1 MB and hash aggregation disabled so that the plan also shows a sort spilling to disk.

```text
GroupAggregate  (cost=10290.83..10838.63 rows=6087 width=54)
                (actual time=156.998..166.658 rows=1061.00 loops=1)
  Group Key: c.customer_id
  Filter: (sum(o.total) > '1000'::numeric)
  Rows Removed by Filter: 14518
  Buffers: shared hit=1623 read=1022, temp read=179 written=181
  ->  Sort  (cost=10290.83..10382.13 rows=36520 width=28)
            (actual time=156.974..159.692 rows=36194.00 loops=1)
        Sort Key: c.customer_id
        Sort Method: external merge  Disk: 1432kB
        ->  Hash Join  (cost=2500.25..6648.27 rows=36520 width=28)
                       (actual time=107.782..145.334 rows=36194.00 loops=1)
              Hash Cond: (o.customer_id = c.customer_id)
              ->  Seq Scan on orders o  (cost=0.00..3623.00 rows=200000 width=14)
                                        (actual time=0.020..11.611 rows=200000.00 loops=1)
                    Buffers: shared hit=1623
              ->  Hash  (cost=2272.00..2272.00 rows=18260 width=22)
                        (actual time=107.574..107.576 rows=18050.00 loops=1)
                    Buckets: 32768  Batches: 1  Memory Usage: 1224kB
                    ->  Seq Scan on customers c  (cost=0.00..2272.00 rows=18260 width=22)
                                                 (actual time=41.022..106.205 rows=18050.00 loops=1)
                          Filter: (country = 'USA'::text)
                          Rows Removed by Filter: 81950
                          Buffers: shared read=1022
Planning Time: 102.736 ms
Execution Time: 167.213 ms
```

Read it in this order:

1. **Estimated against actual rows.** This is the most important comparison. The scans and the join are within about 1%, so the statistics are healthy. The top node is off by a factor of six (6,087 against 1,061) because the planner has no statistics for a `HAVING` condition on an aggregate and assumes one third of groups pass. At the root that is harmless. The same error *below* a join would push the planner toward the wrong join algorithm, and **a large gap low in the tree is the first thing to look for in a slow plan.** The remedies are under [Statistics and selectivity](#statistics-and-selectivity).
2. **Time, minus the children's time.** `actual time=156.974..159.692` is milliseconds to the first and to the last row, and includes the node's children. The `customers` scan accounts for 106 of the 167 ms, although it reads fewer rows than the `orders` scan, which took 12.
3. **Buffers explain why.** `hit` pages were in PostgreSQL's cache; `read` pages were requested from the operating system. All 1,022 `customers` pages were `read`. Run again with a warm cache and default settings, the scan took 15 ms. That was a cold cache, not a bad plan, so always look at a second run.
4. **Loops.** `actual time` and `rows` are **per loop**. On the inner side of a nested loop, multiply by `loops`: a 0.05 ms node executed 50,000 times costs 2.5 seconds. (Fractional row counts such as `1061.00` appear since PostgreSQL 18 for the same reason.)
5. **Spills.** `Sort Method: external merge  Disk: 1432kB` means the sort did not fit in `work_mem`. With more memory it would read `quicksort  Memory: ...`. For a hash, `Batches: 1` means it fitted; more than one means the join spilled.
6. **`Rows Removed by Filter`.** The scan read 100,000 rows to keep 18,050. At 18% that is reasonable; at 0.1% it would be the signature of a missing index.
7. **Planning time.** It is normally a millisecond or less for a query like this. The 103 ms here is another first-run effect. When planning dominates repeatedly (many partitions, many joins), use prepared statements or reduce the number of partitions touched.

`cost=10290.83..10838.63` is the estimated startup and total cost in the planner's arbitrary units, useful only for comparing plans of the same query.

Useful variants: `EXPLAIN (ANALYZE, FORMAT JSON)` feeds visualisers such as `explain.dalibo.com`; `SETTINGS` lists non-default planner settings; PostgreSQL 17 added `SERIALIZE` and `MEMORY`, and 19 adds `IO`, which reports asynchronous I/O. In MySQL (8.0.18+) `EXPLAIN ANALYZE` prints a similar tree; in SQL Server use the actual execution plan. The discipline is the same everywhere: compare estimates with actuals, multiply by loops, and look for spills.

## Common Query Anti-Patterns

Most slow queries in practice come from a short list of mistakes, each of which is visible in a plan.

### The N+1 query problem

Fetching a list and then issuing one further query per row turns one round trip into $N + 1$. The cost is dominated by latency: at 0.5 ms per round trip, 1,000 extra queries add half a second before any real work.

```python
# 1 + N queries
customers = db.query("SELECT id, name FROM customers")
for c in customers:
    orders = db.query("SELECT * FROM orders WHERE customer_id = %s", (c.id,))

# 2 queries, regardless of N
customers = db.query("SELECT id, name FROM customers")
orders = db.query("SELECT * FROM orders WHERE customer_id = ANY(%s)",
                  ([c.id for c in customers],))
```

ORMs hide the problem behind lazy-loaded relationships; the fix is eager loading (`selectinload` in SQLAlchemy, `prefetch_related` / `select_related` in Django). See [ORMs & Data-Access Patterns](orm-patterns.html#the-n1-problem).

### Unindexed foreign keys

A foreign-key constraint requires an index on the *referenced* (parent) key, which the primary key provides. It does **not** create one on the *referencing* (child) column in PostgreSQL; InnoDB creates one automatically. Without it, joins from parent to child scan the child table, and every `DELETE` or key `UPDATE` on the parent scans the child to check the constraint, a common cause of slow deletes and lock contention.

```sql
CREATE INDEX CONCURRENTLY idx_orders_customer_id ON orders (customer_id);
```

### Type mismatches and implicit casts

Storing numbers or dates as strings makes range comparisons wrong as well as slow (`'100' < '99'` as text). The subtler version is a type mismatch in the predicate: comparing a `varchar` column with a number, or comparing columns of different types in a join, can force a per-row cast of the *column*, which disables its index. Use proper column types, and make literals and join keys match the column type.

### `SELECT *`

Fetching every column wastes network bandwidth and memory, breaks when columns are added, and prevents index-only scans: a query that needs only indexed columns could skip the heap entirely, but `SELECT *` forces a heap fetch per row.

### Deep `OFFSET` pagination

`LIMIT 20 OFFSET 100000` still reads and discards 100,000 rows, so each page is slower than the last. **Keyset** (seek) pagination remembers the last row seen and seeks past it through an index. Include a unique tie-breaker so rows with equal sort keys are neither skipped nor repeated:

```sql
CREATE INDEX idx_events_created_id ON events (created_at DESC, id DESC);

-- Next page: rows strictly after the last (created_at, id) of the previous page
SELECT * FROM events
WHERE (created_at, id) < ('2026-05-01 10:00:00', 918273)
ORDER BY created_at DESC, id DESC
LIMIT 20;
```

<figure class="fig">
<svg viewBox="0 0 680 254" role="img" aria-label="Pages read by OFFSET and by keyset pagination against position in a million-row list">
<path class="grid" d="M64 24V210"/>
<text x="64" y="228" class="t2" text-anchor="middle">10</text>
<path class="grid" d="M171.2 24V210"/>
<text x="171.2" y="228" class="t2" text-anchor="middle">100</text>
<path class="grid" d="M278.4 24V210"/>
<text x="278.4" y="228" class="t2" text-anchor="middle">1,000</text>
<path class="grid" d="M385.6 24V210"/>
<text x="385.6" y="228" class="t2" text-anchor="middle">10,000</text>
<path class="grid" d="M492.8 24V210"/>
<text x="492.8" y="228" class="t2" text-anchor="middle">100,000</text>
<path class="grid" d="M600 24V210"/>
<text x="600" y="228" class="t2" text-anchor="middle">1,000,000</text>
<path class="grid" d="M64 210H600"/>
<text x="56" y="214" class="t2" text-anchor="end">1</text>
<path class="grid" d="M64 167.727H600"/>
<text x="56" y="171.727" class="t2" text-anchor="end">10</text>
<path class="grid" d="M64 125.455H600"/>
<text x="56" y="129.455" class="t2" text-anchor="end">100</text>
<path class="grid" d="M64 83.1818H600"/>
<text x="56" y="87.1818" class="t2" text-anchor="end">1,000</text>
<path class="grid" d="M64 40.9091H600"/>
<text x="56" y="44.9091" class="t2" text-anchor="end">10,000</text>
<path class="axis" d="M64 210H600"/>
<text x="332" y="248" class="t2" text-anchor="middle">rows from the start of the list</text>
<text x="64" y="14" class="t2">8 KB pages read for one page of 20 rows</text>
<path class="s2" d="M96.3 184.5L179.7 180.5L279.3 156.9L385.7 118.5L460.5 89.4L492.8 76.8L525.1 64.1L567.7 47.3L595.1 36.5"/>
<path class="s1" d="M96.3 184.5L179.7 184.5L279.3 184.5L385.7 180.5L460.5 184.5L492.8 184.5L525.1 184.5L567.7 184.5L595.1 184.5"/>
<text x="603.096" y="40.4763">OFFSET</text>
<text x="603.096" y="188.549">keyset</text>
<circle class="f2" cx="96.3" cy="184.5" r="3.5"/>
<circle class="f1" cx="96.3" cy="184.5" r="3.5"/>
<circle class="f2" cx="179.7" cy="180.5" r="3.5"/>
<circle class="f1" cx="179.7" cy="184.5" r="3.5"/>
<circle class="f2" cx="279.3" cy="156.9" r="3.5"/>
<circle class="f1" cx="279.3" cy="184.5" r="3.5"/>
<circle class="f2" cx="385.7" cy="118.5" r="3.5"/>
<circle class="f1" cx="385.7" cy="180.5" r="3.5"/>
<circle class="f2" cx="460.5" cy="89.4" r="3.5"/>
<circle class="f1" cx="460.5" cy="184.5" r="3.5"/>
<circle class="f2" cx="492.8" cy="76.8" r="3.5"/>
<circle class="f1" cx="492.8" cy="184.5" r="3.5"/>
<circle class="f2" cx="525.1" cy="64.1" r="3.5"/>
<circle class="f1" cx="525.1" cy="184.5" r="3.5"/>
<circle class="f2" cx="567.7" cy="47.3" r="3.5"/>
<circle class="f1" cx="567.7" cy="184.5" r="3.5"/>
<circle class="f2" cx="595.1" cy="36.5" r="3.5"/>
<circle class="f1" cx="595.1" cy="184.5" r="3.5"/>
</svg>
<figcaption>Measured on PostgreSQL 19 with a million-row table and an index on the sort columns. Keyset reads four or five pages wherever you are; <code>OFFSET 900000</code> reads 12,731.</figcaption>
</figure>

The trade-off is that keyset pagination supports "next" and "previous" but not "jump to page 500".

### Correlated columns the planner treats as independent

By default the planner multiplies selectivities as if columns were independent. For `WHERE city = 'Paris' AND country = 'France'` it underestimates badly, because every Paris row is also a France row. On a 500,000-row test table of that shape (200 cities, 20 countries) the estimate was 121 rows and the truth 2,569. After `CREATE STATISTICS` ([below](#statistics-and-selectivity)) the estimate became 2,683.

## Optimizer Internals

### The cost model

PostgreSQL estimates each plan's cost as a weighted sum of expected page reads and per-row CPU work. The weights are configuration parameters:

| Parameter | Default | Meaning |
|---|---|---|
| `seq_page_cost` | 1.0 | Reading one page as part of a sequential scan (the unit of cost) |
| `random_page_cost` | 4.0 | Reading one page non-sequentially. Commonly lowered to about 1.1 on SSD or NVMe storage |
| `cpu_tuple_cost` | 0.01 | Processing one row |
| `cpu_index_tuple_cost` | 0.005 | Processing one index entry |
| `cpu_operator_cost` | 0.0025 | Evaluating one operator or function call |
| `effective_cache_size` | 4 GB | The planner's assumption about how much data the OS and PostgreSQL caches hold together; higher values make index scans look cheaper |

For a sequential scan with a filter involving $k$ operators, the estimate is:

$$
\text{cost}_{\text{seq}} = N_{\text{pages}} \cdot c_{\text{seq\_page}} + N_{\text{rows}} \cdot \left( c_{\text{tuple}} + k \cdot c_{\text{operator}} \right)
$$

For the `customers` scan above, 1,022 pages and 100,000 rows with one comparison give $1022 + 100000 \times (0.01 + 0.0025) = 2272$, exactly the total cost shown in the plan. Index scans are costed from the estimated number of matching rows, the index depth, and the column's *correlation* with physical order (a well-correlated column needs few distinct heap pages).

### Statistics and selectivity

`ANALYZE` (run automatically by autovacuum) samples each table and stores per-column statistics, readable through `pg_stats`:

```sql
SELECT attname, null_frac, n_distinct, most_common_vals,
       most_common_freqs, histogram_bounds, correlation
FROM pg_stats
WHERE tablename = 'orders';
```

- **Most common values** (MCVs) and their frequencies give exact selectivity for frequent values.
- A **histogram** of the remaining values estimates range predicates.
- **`n_distinct`** estimates equality selectivity for values not in the MCV list and the number of groups for `GROUP BY`.
- **`correlation`** (between -1 and 1) measures how well the column's order matches physical row order.

The sample size is controlled by `default_statistics_target` (100) or per column with `ALTER TABLE ... ALTER COLUMN ... SET STATISTICS`. Raise it for skewed columns whose estimates are poor.

Per-column statistics cannot capture relationships *between* columns. **Extended statistics** (PostgreSQL 10+) can:

```sql
CREATE STATISTICS st_addr_city_country (dependencies, ndistinct, mcv)
    ON city, country FROM addresses;
ANALYZE addresses;
```

`dependencies` records functional dependencies (city implies country), `ndistinct` gives the number of distinct combinations for multi-column `GROUP BY`, and `mcv` stores the most common value combinations.

### Relational algebra rewrites

Between parsing and costing, a query is an expression in **relational algebra**. Each operator takes relations and returns a relation, so operators nest into a tree. Three carry most of the load: **selection** $\sigma_p(R)$ keeps the rows where $p$ holds, **projection** $\pi_A(R)$ keeps the columns $A$, and **join** $R \bowtie S$ pairs rows with matching keys. The algebra has laws, and each law is a rewrite that changes the work without changing the answer. Two matter most:

$$
\sigma_{p}(R \bowtie S) \equiv \sigma_{p}(R) \bowtie S \quad \text{if } p \text{ uses only columns of } R, \qquad
(R \bowtie S) \bowtie T \equiv R \bowtie (S \bowtie T)
$$

The first is **selection pushdown**: filter before joining. The second, with $R \bowtie S \equiv S \bowtie R$, allows **join reordering**. Take a query for the products that Norwegian customers returned:

```sql
SELECT c.name, l.product_id
FROM order_lines l
JOIN orders o    USING (order_id)
JOIN customers c USING (customer_id)
WHERE c.country = 'NO' AND o.status = 'returned';
```

<figure class="fig fig--wide">
<svg viewBox="0 0 760 336" role="img" aria-label="Three equivalent plan trees for one query, with the rows leaving each operator: filter last, filters pushed down, and joins reordered">
<text x="4" y="18" class="th">1. As written</text>
<text x="4" y="36" class="t2">joins emit 1,200,000 rows</text>
<path class="edge" d="M122 122L122 92"/>
<path class="edge" d="M80 192L122 162"/>
<path class="edge" d="M182 192L122 162"/>
<path class="edge" d="M43 262L80 232"/>
<path class="edge" d="M129 262L80 232"/>
<rect class="box" x="83" y="52" width="78" height="40" rx="5"/>
<text x="122" y="69" class="tm" text-anchor="middle">σ no, ret</text>
<text x="122" y="85" class="t2" text-anchor="middle">291</text>
<rect class="w2" x="83" y="122" width="78" height="40" rx="5"/>
<text x="122" y="139" class="tm" text-anchor="middle">⋈ cust</text>
<text x="122" y="155" class="t2" text-anchor="middle">600,000</text>
<rect class="w2" x="41" y="192" width="78" height="40" rx="5"/>
<text x="80" y="209" class="tm" text-anchor="middle">⋈ order</text>
<text x="80" y="225" class="t2" text-anchor="middle">600,000</text>
<rect class="box" x="143" y="192" width="78" height="40" rx="5"/>
<text x="182" y="209" class="tm" text-anchor="middle">C</text>
<text x="182" y="225" class="t2" text-anchor="middle">100,000</text>
<rect class="box" x="4" y="262" width="78" height="40" rx="5"/>
<text x="43" y="279" class="tm" text-anchor="middle">L</text>
<text x="43" y="295" class="t2" text-anchor="middle">600,000</text>
<rect class="box" x="90" y="262" width="78" height="40" rx="5"/>
<text x="129" y="279" class="tm" text-anchor="middle">O</text>
<text x="129" y="295" class="t2" text-anchor="middle">200,000</text>
<text x="266" y="18" class="th">2. Filters pushed down</text>
<text x="266" y="36" class="t2">joins emit 29,627 rows</text>
<path class="edge" d="M342 192L384 162"/>
<path class="edge" d="M444 192L384 162"/>
<path class="edge" d="M305 262L342 232"/>
<path class="edge" d="M391 262L342 232"/>
<rect class="w2" x="345" y="122" width="78" height="40" rx="5"/>
<text x="384" y="139" class="tm" text-anchor="middle">⋈ cust</text>
<text x="384" y="155" class="t2" text-anchor="middle">291</text>
<rect class="w2" x="303" y="192" width="78" height="40" rx="5"/>
<text x="342" y="209" class="tm" text-anchor="middle">⋈ order</text>
<text x="342" y="225" class="t2" text-anchor="middle">29,336</text>
<rect class="w1" x="405" y="192" width="78" height="40" rx="5"/>
<text x="444" y="209" class="tm" text-anchor="middle">σ no C</text>
<text x="444" y="225" class="t2" text-anchor="middle">1,025</text>
<rect class="box" x="266" y="262" width="78" height="40" rx="5"/>
<text x="305" y="279" class="tm" text-anchor="middle">L</text>
<text x="305" y="295" class="t2" text-anchor="middle">600,000</text>
<rect class="w1" x="352" y="262" width="78" height="40" rx="5"/>
<text x="391" y="279" class="tm" text-anchor="middle">σ ret O</text>
<text x="391" y="295" class="t2" text-anchor="middle">9,766</text>
<text x="528" y="18" class="th">3. Joins reordered</text>
<text x="528" y="36" class="t2">joins emit 384 rows</text>
<path class="edge" d="M604 192L646 162"/>
<path class="edge" d="M706 192L646 162"/>
<path class="edge" d="M567 262L604 232"/>
<path class="edge" d="M653 262L604 232"/>
<rect class="w2" x="607" y="122" width="78" height="40" rx="5"/>
<text x="646" y="139" class="tm" text-anchor="middle">⋈ order</text>
<text x="646" y="155" class="t2" text-anchor="middle">291</text>
<rect class="w2" x="565" y="192" width="78" height="40" rx="5"/>
<text x="604" y="209" class="tm" text-anchor="middle">⋈ cust</text>
<text x="604" y="225" class="t2" text-anchor="middle">93</text>
<rect class="box" x="667" y="192" width="78" height="40" rx="5"/>
<text x="706" y="209" class="tm" text-anchor="middle">L</text>
<text x="706" y="225" class="t2" text-anchor="middle">600,000</text>
<rect class="w1" x="528" y="262" width="78" height="40" rx="5"/>
<text x="567" y="279" class="tm" text-anchor="middle">σ ret O</text>
<text x="567" y="295" class="t2" text-anchor="middle">9,766</text>
<rect class="w1" x="614" y="262" width="78" height="40" rx="5"/>
<text x="653" y="279" class="tm" text-anchor="middle">σ no C</text>
<text x="653" y="295" class="t2" text-anchor="middle">1,025</text>
<text x="4" y="328" class="t2">C = customers, O = orders, L = order_lines; no: country = 'NO'; ret: status = 'returned'. Numbers are rows leaving each operator.</text>
</svg>
<figcaption>Row counts measured on PostgreSQL 19 with 600,000 order lines, 200,000 orders and 100,000 customers. "⋈ order" joins on <code>order_id</code> and "⋈ cust" on <code>customer_id</code>. The final projection is omitted. All three trees return the same 291 rows. Pushdown cuts the rows the joins emit by a factor of 40, and joining the two small filtered inputs first cuts them by another 77.</figcaption>
</figure>

Left alone, PostgreSQL chooses the third tree. What remains is the full scan of `order_lines`, which no rewrite can remove but an index can: with one on `order_lines (order_id)`, the last join became a nested loop of 93 index probes. That is the usual division of labour. The algebra keeps intermediate results small, and indexes then make small inputs cheap to join.

<details markdown="1">
<summary>Reproduce the three plans</summary>

```sql
SELECT setseed(0.42);
CREATE TABLE customers AS SELECT g AS customer_id, 'customer ' || g AS name,
       CASE WHEN random() < 0.01 THEN 'NO' ELSE 'US' END AS country
FROM generate_series(1, 100000) g;
CREATE TABLE orders AS SELECT g AS order_id, 1 + floor(random() * 100000)::int AS customer_id,
       CASE WHEN random() < 0.05 THEN 'returned' ELSE 'shipped' END AS status
FROM generate_series(1, 200000) g;
CREATE TABLE order_lines AS SELECT 1 + floor(random() * 200000)::int AS order_id,
       1 + floor(random() * 5000)::int AS product_id
FROM generate_series(1, 600000);
ANALYZE customers; ANALYZE orders; ANALYZE order_lines;

SET max_parallel_workers_per_gather = 0;

-- Tree 1: MATERIALIZED stops the planner from pushing the filter down
SET join_collapse_limit = 1;                    -- keep joins in written order
EXPLAIN ANALYZE
WITH j AS MATERIALIZED (
  SELECT * FROM order_lines l
  JOIN orders o USING (order_id) JOIN customers c USING (customer_id)
)
SELECT name, product_id FROM j WHERE country = 'NO' AND status = 'returned';

-- Tree 2: the query above, joins still in written order
-- Tree 3: the query above after RESET join_collapse_limit
```

</details>

Other rewrites include **projection pushdown** (drop unneeded columns early), **subquery flattening** (turn `IN (SELECT ...)` and `EXISTS` into semi-joins), **outer-join simplification** (an outer join whose nullable side is filtered by a strict predicate becomes an inner join), **self-join elimination** (PostgreSQL 18), and **eager aggregation**, which aggregates before a join when that shrinks the input (PostgreSQL 19). PostgreSQL 19 also plans `NOT IN` as an anti-join when neither side can be `NULL`; for nullable columns `NOT EXISTS` is still the one to write. Writing the pushed-down form by hand, as a subquery, rarely helps; the planner already does it.

### Join ordering

Inner joins are commutative and associative, so the planner can join tables in any order. The number of orderings grows factorially ($n!$ left-deep orders for $n$ tables, and more if bushy trees are allowed), so exhaustive search is impossible for large queries. PostgreSQL uses bottom-up **dynamic programming** (the approach introduced by IBM's System R): find the best plan for every pair of tables, then every triple built from the best pairs, and so on. Two limits keep this tractable:

- `join_collapse_limit` and `from_collapse_limit` (default 8) cap how many items the planner will reorder together; beyond that, it keeps the order you wrote.
- At `geqo_threshold` (default 12) tables, PostgreSQL switches to the **genetic query optimizer**, a randomised search that finds a good rather than optimal order.

For a query with more than eight explicit `JOIN`s, the written order therefore matters.

### Memory Management Internals

Two kinds of memory matter to a query:

**Shared buffer pool.** Table and index pages are read into a fixed array of page-sized *frames* in shared memory (`shared_buffers`). A hash table maps each page identifier to its frame. When a needed page is not present, the buffer manager must evict one: PostgreSQL uses a **clock-sweep** approximation of LRU, in which each frame has a small usage counter that is incremented on access and decremented as the "clock hand" sweeps past; the first unpinned frame found with a count of zero is evicted (after writing it out if dirty). Pinned frames, the pages an operator is currently using, are never evicted. The buffer pool is covered in more detail in [Storage Engines & Recovery](storage-internals.html#buffer-pool-your-databases-cache).

**Per-operation working memory.** Sorts, hash tables, and some other operators get private memory:

| Setting | Default | Used by |
|---|---|---|
| `work_mem` | 4 MB | Each sort, and each hash table (times `hash_mem_multiplier`), per operation, per process. A complex query can use several multiples of it, and each parallel worker gets its own |
| `hash_mem_multiplier` | 2.0 (PostgreSQL 15+) | Extra headroom for hash joins and hash aggregates, which degrade more sharply than sorts when they spill |
| `maintenance_work_mem` | 64 MB | `CREATE INDEX`, `VACUUM`, `ALTER TABLE ADD FOREIGN KEY` |

When an operation exceeds its limit it spills to temporary files: `Sort Method: external merge`, a hash with `Batches` greater than 1, or a hash aggregate reporting `Disk Usage`. Because `work_mem` is per operation rather than per connection, raise it for specific sessions or roles (`SET work_mem = '256MB'` inside a reporting job) instead of globally.

### Locks taken by index operations

Index maintenance interacts with PostgreSQL's table-level locks, which is why the choice between `CREATE INDEX` and `CREATE INDEX CONCURRENTLY` matters in production.

| Statement | Table lock | Blocks |
|---|---|---|
| `SELECT` | `ACCESS SHARE` | Only `ACCESS EXCLUSIVE` |
| `INSERT` / `UPDATE` / `DELETE` | `ROW EXCLUSIVE` | `SHARE` and stronger |
| `CREATE INDEX` | `SHARE` | All writes, for the whole build |
| `CREATE INDEX CONCURRENTLY`, `REINDEX CONCURRENTLY`, `VACUUM`, `ANALYZE` | `SHARE UPDATE EXCLUSIVE` | Other schema changes and vacuums; not reads or writes |
| `DROP INDEX`, most `ALTER TABLE` forms | `ACCESS EXCLUSIVE` | Everything, including reads |

The complete conflict matrix for the eight table-level modes (an **X** means the two modes conflict):

| Requested \ Held | AS | RS | RE | SUE | S | SRE | E | AE |
|---|---|---|---|---|---|---|---|---|
| **ACCESS SHARE** (AS) | | | | | | | | X |
| **ROW SHARE** (RS) | | | | | | | X | X |
| **ROW EXCLUSIVE** (RE) | | | | | X | X | X | X |
| **SHARE UPDATE EXCLUSIVE** (SUE) | | | | X | X | X | X | X |
| **SHARE** (S) | | | X | X | | X | X | X |
| **SHARE ROW EXCLUSIVE** (SRE) | | | X | X | X | X | X | X |
| **EXCLUSIVE** (E) | | X | X | X | X | X | X | X |
| **ACCESS EXCLUSIVE** (AE) | X | X | X | X | X | X | X | X |

A waiting `ACCESS EXCLUSIVE` request also queues every later request behind it, so even a fast `DROP INDEX` can stall all reads if it waits behind a long-running transaction. Set `lock_timeout` before running DDL on busy tables. Row-level locks, deadlock detection and isolation are covered in [Transactions & Concurrency](transactions-and-concurrency.html).

## See also

- [Transactions & Concurrency](transactions-and-concurrency.html): how locks and MVCC keep concurrent queries correct.
- [Storage Engines & Recovery](storage-internals.html): the pages, trees and buffer pool beneath the plan.
- [Operations & Monitoring](operations-and-monitoring.html): finding slow queries in production with `pg_stat_statements`.
