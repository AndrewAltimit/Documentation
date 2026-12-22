---
layout: docs
title: Database Crash Course
description: "Databases in one page: tables and keys, the SQL you will write most, indexes, transactions, and when a non-relational store fits better."
permalink: /docs/technology/database-crash-course.html
---

By the end of this page you should be able to design a small schema, query it with joins and aggregates, know why an index makes a query fast, and avoid the concurrency bug that loses money. Examples use PostgreSQL syntax unless noted. The [Database Design](database-design/) section goes deeper on every topic here.

## What a database is

A **database** is an organized, persistent collection of data. A **database management system (DBMS)** such as PostgreSQL, MySQL, SQLite or MongoDB is the software that stores it and provides four things a directory of files does not:

| Capability | What it means in practice |
|------------|---------------------------|
| **Declarative querying** | You describe *what* you want (SQL); the query planner decides *how* to fetch it. |
| **Integrity** | Types, keys and constraints reject invalid data before it is stored. |
| **Concurrency control** | Many clients read and write at once without corrupting each other's work. |
| **Durability and recovery** | Committed data survives crashes, via a write-ahead log (WAL) replayed on restart. |

### The database landscape

"SQL or NoSQL" is a useful first split, but data model is a better one, and many products blur the lines (PostgreSQL stores JSON documents and, via the `pgvector` extension, vector embeddings; MongoDB supports multi-document ACID transactions).

| Model | Shape of data | Typical products | Reach for it when |
|-------|---------------|------------------|-------------------|
| **Relational** | Tables of typed rows, joined by keys | PostgreSQL, MySQL, SQLite, SQL Server | Default choice: structured data, relationships, ad-hoc queries |
| **Distributed SQL** | Relational, sharded and replicated across nodes | CockroachDB, YugabyteDB, Google Spanner | You need SQL and transactions beyond one machine |
| **Document** | JSON-like nested documents | MongoDB, Couchbase | Data is read and written as whole aggregates |
| **Key-value** | Opaque value per key, often in memory | Redis, Valkey, DynamoDB | Caches, sessions, counters, sub-millisecond lookups |
| **Wide-column** | Rows partitioned by key across a cluster | Cassandra, ScyllaDB, Bigtable | Very high write throughput with known query patterns |
| **Graph** | Nodes and edges | Neo4j, Amazon Neptune | Queries are multi-hop traversals |
| **Analytical (OLAP)** | Columnar storage for scans and aggregates | DuckDB, ClickHouse, Snowflake, BigQuery | Reporting and analytics over large datasets |
| **Vector** | High-dimensional embeddings with similarity search | pgvector, Qdrant, Milvus | Semantic search and retrieval for ML applications |

**Rule of thumb:** start with a relational database; PostgreSQL is an excellent default and SQLite is ideal for embedded or single-user use. Move to a specialised store when a concrete requirement (scale, an aggregate-shaped access pattern, latency, traversal) demands it.

## The relational model

Relational data lives in **tables** (relations). Each **row** is one entity and each **column** one typed attribute. Tables reference each other through keys:

- A **primary key** (PK) uniquely identifies each row of its table.
- A **foreign key** (FK) is a column whose value must match a primary key in another table, so the database itself guarantees that an order cannot point to a customer that does not exist.

```mermaid
erDiagram
    CUSTOMER ||--o{ ORDER : places
    ORDER ||--|{ ORDER_ITEM : contains
    PRODUCT ||--o{ ORDER_ITEM : "appears in"
    CUSTOMER {
        bigint id PK
        text name
        text email UK
        timestamptz created_at
    }
    ORDER {
        bigint id PK
        bigint customer_id FK
        text status
        numeric total
        timestamptz created_at
    }
    PRODUCT {
        bigint id PK
        text name
        numeric price
    }
    ORDER_ITEM {
        bigint order_id FK
        bigint product_id FK
        int quantity
    }
```

The crow's-foot notation reads as cardinality: one customer places zero or more orders; each order contains one or more items. `ORDER_ITEM` is a **junction table** resolving the many-to-many relationship between orders and products; its primary key is the composite `(order_id, product_id)`.

**Normalization** is the discipline of storing each fact exactly once (a customer's email lives only in `customers`, never copied into `orders`) so that updates cannot leave contradictory copies behind. In practice, aim for third normal form and denormalize deliberately when measurements justify it; see [Normalization](database-design/modeling.html#database-normalization-avoiding-data-disasters).

## SQL essentials

SQL is standardized (ISO/IEC 9075) but every engine has dialect differences. Its statements fall into a few groups:

| Group | Purpose | Statements |
|-------|---------|------------|
| **DDL** (definition) | Create and change structure | `CREATE`, `ALTER`, `DROP`, `TRUNCATE` |
| **DML** (manipulation) | Read and change rows | `SELECT`, `INSERT`, `UPDATE`, `DELETE`, `MERGE` |
| **TCL** (transaction control) | Group statements atomically | `BEGIN`, `COMMIT`, `ROLLBACK`, `SAVEPOINT` |
| **DCL** (access control) | Grant and revoke privileges | `GRANT`, `REVOKE` |

### Defining tables and constraints

```sql
CREATE TABLE customers (
    id          bigint      GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name        text        NOT NULL,
    email       text        NOT NULL UNIQUE,
    created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE orders (
    id          bigint        GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    customer_id bigint        NOT NULL REFERENCES customers (id) ON DELETE RESTRICT,
    status      text          NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'paid')),
    total       numeric(10,2) NOT NULL CHECK (total >= 0),
    created_at  timestamptz   NOT NULL DEFAULT now()
);

-- PostgreSQL does not index foreign-key columns automatically
CREATE INDEX orders_customer_id_idx ON orders (customer_id);

ALTER TABLE customers ADD COLUMN phone text;
```

Constraints are the cheapest data-quality tool available, because they are checked on every write from every client.

| Constraint | Guarantees |
|------------|------------|
| `PRIMARY KEY` | Unique and non-null; identifies the row |
| `FOREIGN KEY` / `REFERENCES` | The value exists in the referenced table; `ON DELETE` decides what happens when the parent row goes (`RESTRICT`, `CASCADE`, `SET NULL`) |
| `UNIQUE` | No two rows share the value (enforced with an index) |
| `NOT NULL` | A value is always present |
| `CHECK` | An arbitrary boolean condition holds |
| `DEFAULT` | Value used when an insert omits the column |

Type choices worth getting right from the start: use `timestamptz` (a point in time) rather than `timestamp` for events, `numeric` rather than floating point for money, and `GENERATED ... AS IDENTITY` (standard SQL) rather than the older PostgreSQL-specific `SERIAL`. When you need UUID keys (for example, so that services can mint IDs without a round trip), prefer time-ordered UUIDv7, built into PostgreSQL 18 and later as `uuidv7()`, over random UUIDv4; [the reason](database-design/indexing-and-queries.html#watch-a-b-tree-grow) is where new keys land in the index.

### Reading and writing rows

The four core DML statements map onto the CRUD operations (Create, Read, Update, Delete):

```sql
-- Create; RETURNING hands back generated values without a second query
INSERT INTO customers (name, email)
VALUES ('Ada Lovelace', 'ada@example.com')
RETURNING id;

-- Read
SELECT name, email
FROM customers
WHERE created_at >= '2026-01-01'
ORDER BY name
LIMIT 10;

-- Update: always scope with WHERE
UPDATE customers SET phone = '555-0100' WHERE id = 1;

-- Delete
DELETE FROM customers WHERE id = 1;

-- Upsert: insert, or update the existing row on a key conflict
INSERT INTO customers (name, email)
VALUES ('Ada King', 'ada@example.com')
ON CONFLICT (email) DO UPDATE SET name = EXCLUDED.name;
```

`ON CONFLICT` is shared by PostgreSQL and SQLite; MySQL uses `ON DUPLICATE KEY UPDATE`, and the standard `MERGE` statement is available in PostgreSQL 15+, SQL Server and Oracle.

### How a query is evaluated

A `SELECT` is written in one order but logically evaluated in another. Knowing the evaluation order explains most "why can't I use that alias here?" errors: `WHERE` runs before `SELECT`, so it cannot see column aliases, and it runs before `GROUP BY`, so filters on aggregates belong in `HAVING`.

```sql
SELECT customer_id, SUM(total) AS spent
FROM orders
WHERE status = 'paid'
GROUP BY customer_id
HAVING SUM(total) > 100
ORDER BY spent DESC;
```

<figure class="fig fig--wide">
<svg viewBox="0 0 720 236" role="img" aria-label="Six order rows passing through FROM, WHERE, GROUP BY, HAVING, SELECT and ORDER BY">
<defs><marker id="pl" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path class="head" d="M0 0L8 4L0 8z"/></marker></defs>
<rect class="box" x="0" y="60" width="28" height="24"/>
<text x="7" y="76.5" class="t2">id</text>
<rect class="box" x="28" y="60" width="40" height="24"/>
<text x="35" y="76.5" class="t2">cust</text>
<rect class="box" x="68" y="60" width="52" height="24"/>
<text x="75" y="76.5" class="t2">status</text>
<rect class="box" x="120" y="60" width="44" height="24"/>
<text x="127" y="76.5" class="t2">total</text>
<rect class="w1" x="0" y="84" width="28" height="24"/>
<text x="7" y="100.5" class="tm">1</text>
<rect class="w1" x="28" y="84" width="40" height="24"/>
<text x="35" y="100.5" class="tm">1</text>
<rect class="w1" x="68" y="84" width="52" height="24"/>
<text x="75" y="100.5" class="tm">paid</text>
<rect class="w1" x="120" y="84" width="44" height="24"/>
<text x="127" y="100.5" class="tm">40</text>
<rect class="w1" x="0" y="108" width="28" height="24"/>
<text x="7" y="124.5" class="tm">2</text>
<rect class="w1" x="28" y="108" width="40" height="24"/>
<text x="35" y="124.5" class="tm">1</text>
<rect class="w1" x="68" y="108" width="52" height="24"/>
<text x="75" y="124.5" class="tm">paid</text>
<rect class="w1" x="120" y="108" width="44" height="24"/>
<text x="127" y="124.5" class="tm">90</text>
<rect class="w2" x="0" y="132" width="28" height="24"/>
<text x="7" y="148.5" class="tm">3</text>
<rect class="w2" x="28" y="132" width="40" height="24"/>
<text x="35" y="148.5" class="tm">2</text>
<rect class="w2" x="68" y="132" width="52" height="24"/>
<text x="75" y="148.5" class="tm">open</text>
<rect class="w2" x="120" y="132" width="44" height="24"/>
<text x="127" y="148.5" class="tm">75</text>
<rect class="w2" x="0" y="156" width="28" height="24"/>
<text x="7" y="172.5" class="tm">4</text>
<rect class="w2" x="28" y="156" width="40" height="24"/>
<text x="35" y="172.5" class="tm">2</text>
<rect class="w2" x="68" y="156" width="52" height="24"/>
<text x="75" y="172.5" class="tm">paid</text>
<rect class="w2" x="120" y="156" width="44" height="24"/>
<text x="127" y="172.5" class="tm">50</text>
<rect class="w4" x="0" y="180" width="28" height="24"/>
<text x="7" y="196.5" class="tm">5</text>
<rect class="w4" x="28" y="180" width="40" height="24"/>
<text x="35" y="196.5" class="tm">3</text>
<rect class="w4" x="68" y="180" width="52" height="24"/>
<text x="75" y="196.5" class="tm">paid</text>
<rect class="w4" x="120" y="180" width="44" height="24"/>
<text x="127" y="196.5" class="tm">200</text>
<rect class="w1" x="0" y="204" width="28" height="24"/>
<text x="7" y="220.5" class="tm">6</text>
<rect class="w1" x="28" y="204" width="40" height="24"/>
<text x="35" y="220.5" class="tm">1</text>
<rect class="w1" x="68" y="204" width="52" height="24"/>
<text x="75" y="220.5" class="tm">open</text>
<rect class="w1" x="120" y="204" width="44" height="24"/>
<text x="127" y="220.5" class="tm">10</text>
<rect class="box" x="196" y="60" width="40" height="24"/>
<text x="203" y="76.5" class="t2">cust</text>
<rect class="box" x="236" y="60" width="44" height="24"/>
<text x="243" y="76.5" class="t2">total</text>
<rect class="w1" x="196" y="84" width="40" height="24"/>
<text x="203" y="100.5" class="tm">1</text>
<rect class="w1" x="236" y="84" width="44" height="24"/>
<text x="243" y="100.5" class="tm">40</text>
<rect class="w1" x="196" y="108" width="40" height="24"/>
<text x="203" y="124.5" class="tm">1</text>
<rect class="w1" x="236" y="108" width="44" height="24"/>
<text x="243" y="124.5" class="tm">90</text>
<rect class="w2" x="196" y="132" width="40" height="24"/>
<text x="203" y="148.5" class="tm">2</text>
<rect class="w2" x="236" y="132" width="44" height="24"/>
<text x="243" y="148.5" class="tm">50</text>
<rect class="w4" x="196" y="156" width="40" height="24"/>
<text x="203" y="172.5" class="tm">3</text>
<rect class="w4" x="236" y="156" width="44" height="24"/>
<text x="243" y="172.5" class="tm">200</text>
<rect class="box" x="312" y="60" width="40" height="24"/>
<text x="319" y="76.5" class="t2">cust</text>
<rect class="box" x="352" y="60" width="44" height="24"/>
<text x="359" y="76.5" class="t2">sum</text>
<rect class="w1" x="312" y="84" width="40" height="24"/>
<text x="319" y="100.5" class="tm">1</text>
<rect class="w1" x="352" y="84" width="44" height="24"/>
<text x="359" y="100.5" class="tm">130</text>
<rect class="w2" x="312" y="108" width="40" height="24"/>
<text x="319" y="124.5" class="tm">2</text>
<rect class="w2" x="352" y="108" width="44" height="24"/>
<text x="359" y="124.5" class="tm">50</text>
<rect class="w4" x="312" y="132" width="40" height="24"/>
<text x="319" y="148.5" class="tm">3</text>
<rect class="w4" x="352" y="132" width="44" height="24"/>
<text x="359" y="148.5" class="tm">200</text>
<rect class="box" x="428" y="60" width="40" height="24"/>
<text x="435" y="76.5" class="t2">cust</text>
<rect class="box" x="468" y="60" width="44" height="24"/>
<text x="475" y="76.5" class="t2">sum</text>
<rect class="w1" x="428" y="84" width="40" height="24"/>
<text x="435" y="100.5" class="tm">1</text>
<rect class="w1" x="468" y="84" width="44" height="24"/>
<text x="475" y="100.5" class="tm">130</text>
<rect class="w4" x="428" y="108" width="40" height="24"/>
<text x="435" y="124.5" class="tm">3</text>
<rect class="w4" x="468" y="108" width="44" height="24"/>
<text x="475" y="124.5" class="tm">200</text>
<rect class="box" x="544" y="60" width="40" height="24"/>
<text x="551" y="76.5" class="t2">cust</text>
<rect class="box" x="584" y="60" width="48" height="24"/>
<text x="591" y="76.5" class="t2">spent</text>
<rect class="w4" x="544" y="84" width="40" height="24"/>
<text x="551" y="100.5" class="tm">3</text>
<rect class="w4" x="584" y="84" width="48" height="24"/>
<text x="591" y="100.5" class="tm">200</text>
<rect class="w1" x="544" y="108" width="40" height="24"/>
<text x="551" y="124.5" class="tm">1</text>
<rect class="w1" x="584" y="108" width="48" height="24"/>
<text x="591" y="124.5" class="tm">130</text>
<text x="0" y="24" class="th">1  FROM orders</text>
<text x="0" y="44" class="t2">6 rows</text>
<text x="196" y="24" class="th">2  WHERE</text>
<text x="196" y="44" class="t2">paid: 4 rows</text>
<text x="312" y="24" class="th">3  GROUP BY</text>
<text x="312" y="44" class="t2">3 groups</text>
<text x="428" y="24" class="th">4  HAVING</text>
<text x="428" y="44" class="t2">sum &gt; 100: 2</text>
<text x="544" y="24" class="th">5  SELECT, 6  ORDER BY</text>
<text x="544" y="44" class="t2">names, then sorts</text>
<path class="edge" d="M170 72H190" marker-end="url(#pl)"/>
<path class="edge" d="M286 72H306" marker-end="url(#pl)"/>
<path class="edge" d="M402 72H422" marker-end="url(#pl)"/>
<path class="edge" d="M518 72H538" marker-end="url(#pl)"/>
</svg>
<figcaption>Each clause consumes the previous one's output. The alias <code>spent</code> is born at step 5, so step 6 can use it and steps 2 to 4 cannot.</figcaption>
</figure>

`DISTINCT` applies after `SELECT`, and `LIMIT` / `OFFSET` come last. This is the *logical* order that defines the result. The planner may execute the query in any physical order that produces the same answer.

### Joins

Joins combine rows from related tables in a single query.

```sql
-- Orders with their customer's name (only rows that match)
SELECT o.id, c.name, o.total
FROM orders o
JOIN customers c ON c.id = o.customer_id;

-- Every customer with an order count, including customers with none
SELECT c.name, COUNT(o.id) AS order_count
FROM customers c
LEFT JOIN orders o ON o.customer_id = c.id
GROUP BY c.id, c.name;
```

<figure class="fig fig--wide">
<svg viewBox="0 0 720 300" role="img" aria-label="Customers and orders tables joined two ways, and the resulting counts">
<text x="0" y="26" class="th">customers</text>
<rect class="box" x="0" y="34" width="34" height="24"/>
<text x="7" y="50.5" class="t2">id</text>
<rect class="box" x="34" y="34" width="66" height="24"/>
<text x="41" y="50.5" class="t2">name</text>
<rect class="w1" x="0" y="58" width="34" height="24"/>
<text x="7" y="74.5" class="tm">1</text>
<rect class="w1" x="34" y="58" width="66" height="24"/>
<text x="41" y="74.5" class="tm">Ada</text>
<rect class="w2" x="0" y="82" width="34" height="24"/>
<text x="7" y="98.5" class="tm">2</text>
<rect class="w2" x="34" y="82" width="66" height="24"/>
<text x="41" y="98.5" class="tm">Grace</text>
<rect class="w4" x="0" y="106" width="34" height="24"/>
<text x="7" y="122.5" class="tm">3</text>
<rect class="w4" x="34" y="106" width="66" height="24"/>
<text x="41" y="122.5" class="tm">Alan</text>
<text x="0" y="168" class="th">orders</text>
<rect class="box" x="0" y="176" width="44" height="24"/>
<text x="7" y="192.5" class="t2">id</text>
<rect class="box" x="44" y="176" width="88" height="24"/>
<text x="51" y="192.5" class="t2">customer_id</text>
<rect class="box" x="132" y="176" width="52" height="24"/>
<text x="139" y="192.5" class="t2">total</text>
<rect class="w1" x="0" y="200" width="44" height="24"/>
<text x="7" y="216.5" class="tm">101</text>
<rect class="w1" x="44" y="200" width="88" height="24"/>
<text x="51" y="216.5" class="tm">1</text>
<rect class="w1" x="132" y="200" width="52" height="24"/>
<text x="139" y="216.5" class="tm">40</text>
<rect class="w1" x="0" y="224" width="44" height="24"/>
<text x="7" y="240.5" class="tm">102</text>
<rect class="w1" x="44" y="224" width="88" height="24"/>
<text x="51" y="240.5" class="tm">1</text>
<rect class="w1" x="132" y="224" width="52" height="24"/>
<text x="139" y="240.5" class="tm">60</text>
<rect class="w2" x="0" y="248" width="44" height="24"/>
<text x="7" y="264.5" class="tm">103</text>
<rect class="w2" x="44" y="248" width="88" height="24"/>
<text x="51" y="264.5" class="tm">2</text>
<rect class="w2" x="132" y="248" width="52" height="24"/>
<text x="139" y="264.5" class="tm">75</text>
<text x="262" y="26" class="th">INNER JOIN: 3 rows</text>
<rect class="box" x="262" y="34" width="66" height="24"/>
<text x="269" y="50.5" class="t2">name</text>
<rect class="box" x="328" y="34" width="52" height="24"/>
<text x="335" y="50.5" class="t2">order</text>
<rect class="box" x="380" y="34" width="56" height="24"/>
<text x="387" y="50.5" class="t2">total</text>
<rect class="w1" x="262" y="58" width="66" height="24"/>
<text x="269" y="74.5" class="tm">Ada</text>
<rect class="w1" x="328" y="58" width="52" height="24"/>
<text x="335" y="74.5" class="tm">101</text>
<rect class="w1" x="380" y="58" width="56" height="24"/>
<text x="387" y="74.5" class="tm">40</text>
<rect class="w1" x="262" y="82" width="66" height="24"/>
<text x="269" y="98.5" class="tm">Ada</text>
<rect class="w1" x="328" y="82" width="52" height="24"/>
<text x="335" y="98.5" class="tm">102</text>
<rect class="w1" x="380" y="82" width="56" height="24"/>
<text x="387" y="98.5" class="tm">60</text>
<rect class="w2" x="262" y="106" width="66" height="24"/>
<text x="269" y="122.5" class="tm">Grace</text>
<rect class="w2" x="328" y="106" width="52" height="24"/>
<text x="335" y="122.5" class="tm">103</text>
<rect class="w2" x="380" y="106" width="56" height="24"/>
<text x="387" y="122.5" class="tm">75</text>
<text x="262" y="168" class="th">LEFT JOIN: 4 rows</text>
<rect class="box" x="262" y="176" width="66" height="24"/>
<text x="269" y="192.5" class="t2">name</text>
<rect class="box" x="328" y="176" width="52" height="24"/>
<text x="335" y="192.5" class="t2">order</text>
<rect class="box" x="380" y="176" width="56" height="24"/>
<text x="387" y="192.5" class="t2">total</text>
<rect class="w1" x="262" y="200" width="66" height="24"/>
<text x="269" y="216.5" class="tm">Ada</text>
<rect class="w1" x="328" y="200" width="52" height="24"/>
<text x="335" y="216.5" class="tm">101</text>
<rect class="w1" x="380" y="200" width="56" height="24"/>
<text x="387" y="216.5" class="tm">40</text>
<rect class="w1" x="262" y="224" width="66" height="24"/>
<text x="269" y="240.5" class="tm">Ada</text>
<rect class="w1" x="328" y="224" width="52" height="24"/>
<text x="335" y="240.5" class="tm">102</text>
<rect class="w1" x="380" y="224" width="56" height="24"/>
<text x="387" y="240.5" class="tm">60</text>
<rect class="w2" x="262" y="248" width="66" height="24"/>
<text x="269" y="264.5" class="tm">Grace</text>
<rect class="w2" x="328" y="248" width="52" height="24"/>
<text x="335" y="264.5" class="tm">103</text>
<rect class="w2" x="380" y="248" width="56" height="24"/>
<text x="387" y="264.5" class="tm">75</text>
<rect class="w4" x="262" y="272" width="66" height="24"/>
<text x="269" y="288.5" class="tm">Alan</text>
<rect class="box dash" x="328" y="272" width="52" height="24"/>
<text x="335" y="288.5" class="tm">NULL</text>
<rect class="box dash" x="380" y="272" width="56" height="24"/>
<text x="387" y="288.5" class="tm">NULL</text>
<text x="496" y="168" class="th">then GROUP BY name</text>
<rect class="box" x="496" y="176" width="66" height="24"/>
<text x="503" y="192.5" class="t2">name</text>
<rect class="box" x="562" y="176" width="72" height="24"/>
<text x="569" y="192.5" class="t2">count(*)</text>
<rect class="box" x="634" y="176" width="86" height="24"/>
<text x="641" y="192.5" class="t2">count(o.id)</text>
<rect class="w1" x="496" y="200" width="66" height="24"/>
<text x="503" y="216.5" class="tm">Ada</text>
<rect class="w1" x="562" y="200" width="72" height="24"/>
<text x="569" y="216.5" class="tm">2</text>
<rect class="w1" x="634" y="200" width="86" height="24"/>
<text x="641" y="216.5" class="tm">2</text>
<rect class="w2" x="496" y="224" width="66" height="24"/>
<text x="503" y="240.5" class="tm">Grace</text>
<rect class="w2" x="562" y="224" width="72" height="24"/>
<text x="569" y="240.5" class="tm">1</text>
<rect class="w2" x="634" y="224" width="86" height="24"/>
<text x="641" y="240.5" class="tm">1</text>
<rect class="w4" x="496" y="248" width="66" height="24"/>
<text x="503" y="264.5" class="tm">Alan</text>
<rect class="w4" x="562" y="248" width="72" height="24"/>
<text x="569" y="264.5" class="tm">1</text>
<rect class="w4" x="634" y="248" width="86" height="24"/>
<text x="641" y="264.5" class="tm">0</text>
<defs><marker id="jn" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path class="head" d="M0 0L8 4L0 8z"/></marker></defs>
<path class="edge" d="M196 160H248" marker-end="url(#jn)"/>
<path class="edge" d="M444 236H486" marker-end="url(#jn)"/>
<text x="496" y="54">Alan has no orders.</text>
<text x="496" y="74" class="t2">INNER drops him, LEFT keeps him</text>
<text x="496" y="92" class="t2">once, padded with NULLs, so</text>
<text x="496" y="110" class="t2">count(*) reports 1.</text>
</svg>
<figcaption>Each join row is a matching pair, so Ada appears twice. <code>LEFT JOIN</code> adds the padded row for Alan, and that row is why the count must be over <code>o.id</code>.</figcaption>
</figure>

| Join | Returns |
|------|---------|
| `INNER JOIN` (plain `JOIN`) | Only row pairs that satisfy the `ON` condition |
| `LEFT JOIN` | Every left-table row; right-side columns are `NULL` where nothing matches |
| `RIGHT JOIN` | Mirror image of `LEFT JOIN` (rarely used; swap the tables instead) |
| `FULL JOIN` | Every row from both sides, matched where possible |
| `CROSS JOIN` | Every combination of rows (Cartesian product) |

### Aggregates, CTEs and window functions

```sql
-- Aggregate per group, then filter the groups
SELECT customer_id, SUM(total) AS spent
FROM orders
GROUP BY customer_id
HAVING SUM(total) > 1000;

-- A common table expression (CTE) names an intermediate result
WITH big_spenders AS (
    SELECT customer_id, SUM(total) AS spent
    FROM orders
    GROUP BY customer_id
    HAVING SUM(total) > 1000
)
SELECT c.name, b.spent
FROM big_spenders b
JOIN customers c ON c.id = b.customer_id
ORDER BY b.spent DESC;

-- A window function computes across related rows without collapsing them
SELECT customer_id, created_at, total,
       SUM(total) OVER (PARTITION BY customer_id ORDER BY created_at) AS running_total,
       ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY created_at DESC) AS recency
FROM orders;
```

<figure class="fig fig--wide">
<svg viewBox="0 0 720 190" role="img" aria-label="The same five order rows under GROUP BY, giving two rows, and under a window function, giving five rows with a running total">
<defs><marker id="wn" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path class="head" d="M0 0L8 4L0 8z"/></marker></defs>
<text x="0" y="26" class="th">orders</text>
<rect class="box" x="0" y="34" width="44" height="24"/>
<text x="7" y="50.5" class="t2">cust</text>
<rect class="box" x="44" y="34" width="60" height="24"/>
<text x="51" y="50.5" class="t2">day</text>
<rect class="box" x="104" y="34" width="52" height="24"/>
<text x="111" y="50.5" class="t2">total</text>
<rect class="w1" x="0" y="58" width="44" height="24"/>
<text x="7" y="74.5" class="tm">1</text>
<rect class="w1" x="44" y="58" width="60" height="24"/>
<text x="51" y="74.5" class="tm">Jan 3</text>
<rect class="w1" x="104" y="58" width="52" height="24"/>
<text x="111" y="74.5" class="tm">40</text>
<rect class="w1" x="0" y="82" width="44" height="24"/>
<text x="7" y="98.5" class="tm">1</text>
<rect class="w1" x="44" y="82" width="60" height="24"/>
<text x="51" y="98.5" class="tm">Feb 1</text>
<rect class="w1" x="104" y="82" width="52" height="24"/>
<text x="111" y="98.5" class="tm">60</text>
<rect class="w2" x="0" y="106" width="44" height="24"/>
<text x="7" y="122.5" class="tm">2</text>
<rect class="w2" x="44" y="106" width="60" height="24"/>
<text x="51" y="122.5" class="tm">Jan 9</text>
<rect class="w2" x="104" y="106" width="52" height="24"/>
<text x="111" y="122.5" class="tm">75</text>
<rect class="w2" x="0" y="130" width="44" height="24"/>
<text x="7" y="146.5" class="tm">2</text>
<rect class="w2" x="44" y="130" width="60" height="24"/>
<text x="51" y="146.5" class="tm">Mar 4</text>
<rect class="w2" x="104" y="130" width="52" height="24"/>
<text x="111" y="146.5" class="tm">25</text>
<rect class="w2" x="0" y="154" width="44" height="24"/>
<text x="7" y="170.5" class="tm">2</text>
<rect class="w2" x="44" y="154" width="60" height="24"/>
<text x="51" y="170.5" class="tm">Mar 8</text>
<rect class="w2" x="104" y="154" width="52" height="24"/>
<text x="111" y="170.5" class="tm">50</text>
<text x="236" y="26" class="th">GROUP BY: one row per group</text>
<rect class="box" x="236" y="34" width="44" height="24"/>
<text x="243" y="50.5" class="t2">cust</text>
<rect class="box" x="280" y="34" width="52" height="24"/>
<text x="287" y="50.5" class="t2">sum</text>
<rect class="w1" x="236" y="58" width="44" height="24"/>
<text x="243" y="74.5" class="tm">1</text>
<rect class="w1" x="280" y="58" width="52" height="24"/>
<text x="287" y="74.5" class="tm">100</text>
<rect class="w2" x="236" y="82" width="44" height="24"/>
<text x="243" y="98.5" class="tm">2</text>
<rect class="w2" x="280" y="82" width="52" height="24"/>
<text x="287" y="98.5" class="tm">150</text>
<text x="470" y="26" class="th">OVER: every row kept</text>
<rect class="box" x="470" y="34" width="44" height="24"/>
<text x="477" y="50.5" class="t2">cust</text>
<rect class="box" x="514" y="34" width="60" height="24"/>
<text x="521" y="50.5" class="t2">day</text>
<rect class="box" x="574" y="34" width="52" height="24"/>
<text x="581" y="50.5" class="t2">total</text>
<rect class="box" x="626" y="34" width="62" height="24"/>
<text x="633" y="50.5" class="t2">running</text>
<rect class="w1" x="470" y="58" width="44" height="24"/>
<text x="477" y="74.5" class="tm">1</text>
<rect class="w1" x="514" y="58" width="60" height="24"/>
<text x="521" y="74.5" class="tm">Jan 3</text>
<rect class="w1" x="574" y="58" width="52" height="24"/>
<text x="581" y="74.5" class="tm">40</text>
<rect class="w1" x="626" y="58" width="62" height="24"/>
<text x="633" y="74.5" class="tm">40</text>
<rect class="w1" x="470" y="82" width="44" height="24"/>
<text x="477" y="98.5" class="tm">1</text>
<rect class="w1" x="514" y="82" width="60" height="24"/>
<text x="521" y="98.5" class="tm">Feb 1</text>
<rect class="w1" x="574" y="82" width="52" height="24"/>
<text x="581" y="98.5" class="tm">60</text>
<rect class="w1" x="626" y="82" width="62" height="24"/>
<text x="633" y="98.5" class="tm">100</text>
<rect class="w2" x="470" y="106" width="44" height="24"/>
<text x="477" y="122.5" class="tm">2</text>
<rect class="w2" x="514" y="106" width="60" height="24"/>
<text x="521" y="122.5" class="tm">Jan 9</text>
<rect class="w2" x="574" y="106" width="52" height="24"/>
<text x="581" y="122.5" class="tm">75</text>
<rect class="w2" x="626" y="106" width="62" height="24"/>
<text x="633" y="122.5" class="tm">75</text>
<rect class="w2" x="470" y="130" width="44" height="24"/>
<text x="477" y="146.5" class="tm">2</text>
<rect class="w2" x="514" y="130" width="60" height="24"/>
<text x="521" y="146.5" class="tm">Mar 4</text>
<rect class="w2" x="574" y="130" width="52" height="24"/>
<text x="581" y="146.5" class="tm">25</text>
<rect class="w2" x="626" y="130" width="62" height="24"/>
<text x="633" y="146.5" class="tm">100</text>
<rect class="w2" x="470" y="154" width="44" height="24"/>
<text x="477" y="170.5" class="tm">2</text>
<rect class="w2" x="514" y="154" width="60" height="24"/>
<text x="521" y="170.5" class="tm">Mar 8</text>
<rect class="w2" x="574" y="154" width="52" height="24"/>
<text x="581" y="170.5" class="tm">50</text>
<rect class="w2" x="626" y="154" width="62" height="24"/>
<text x="633" y="170.5" class="tm">150</text>
<path class="edge" d="M166 106H226" marker-end="url(#wn)"/>
<text x="236" y="146" class="t2">PARTITION BY picks the group,</text>
<text x="236" y="164" class="t2">ORDER BY makes sum() cumulative</text>
</svg>
<figcaption>Aggregation collapses each group. A window function computes over the same group but leaves the detail rows in place.</figcaption>
</figure>

Window functions are the standard tool for running totals, rankings and "latest row per group" queries. For the last, compute `ROW_NUMBER()` in a CTE and keep the rows where it equals 1.

### NULL and three-valued logic

`NULL` means "unknown", not zero or empty string, and any comparison with it yields `UNKNOWN` rather than true or false. `WHERE` keeps only rows where the condition is true, which produces several classic bugs:

| Expression | Result | Use instead |
|------------|--------|-------------|
| `phone = NULL` | Never true | `phone IS NULL` |
| `phone <> '555-0100'` | Skips rows where `phone` is `NULL` | `phone IS DISTINCT FROM '555-0100'` |
| `id NOT IN (SELECT customer_id FROM ...)` | Returns no rows if the subquery yields any `NULL` | `NOT EXISTS (...)` |
| `SUM(x)` over zero rows | `NULL`, not 0 | `COALESCE(SUM(x), 0)` |

## Indexes

Without an index, finding rows that match a condition means reading the whole table (a **sequential scan**). An **index** is a separate, sorted structure (usually a B-tree) that maps column values to row locations, turning a scan of millions of rows into a handful of page reads. On a million-row test table, PostgreSQL 19 answered a query matching 12 rows by reading 15 pages (8 KB each) through an index, against 13,376 pages for the full scan.

```sql
CREATE INDEX orders_customer_created_idx ON orders (customer_id, created_at);

-- Ask the planner what it will do, and (with ANALYZE) what it actually did
EXPLAIN ANALYZE
SELECT * FROM orders WHERE customer_id = 42 ORDER BY created_at DESC LIMIT 5;
```

| Indexes help | Indexes cost |
|--------------|--------------|
| `WHERE`, `JOIN` and `ORDER BY` on the indexed columns | Disk space and memory |
| Enforcing uniqueness (`UNIQUE` and `PRIMARY KEY` create one automatically) | Every `INSERT`, `UPDATE` and `DELETE` must also maintain the index |
| Index-only scans, when the index contains every column the query needs | Planning time; unused indexes are pure cost |

Practical guidance:

- Index columns you filter, join or sort on frequently, including foreign keys.
- In a composite index, column order matters: `(customer_id, created_at)` serves "orders for a customer, newest first" but is much less useful for a filter on `created_at` alone. (The *skip scan* added in PostgreSQL 18 can use such an index when the leading column is missing, but efficiently only when that column has few distinct values.)
- Wrapping an indexed column in a function (`WHERE lower(email) = ...`) prevents the index from being used unless you create an index on that expression.
- Confirm with `EXPLAIN` rather than guessing.

See [Indexing & Queries](database-design/indexing-and-queries.html#indexing-making-queries-lightning-fast) for B-tree internals, other index types and reading query plans.

## Transactions and ACID

A **transaction** groups statements into one all-or-nothing unit. The canonical example is a bank transfer, which is two separate updates that must never be observed half-done:

```sql
-- Transfer 100 from account 1 to account 2
BEGIN;
UPDATE accounts SET balance = balance - 100 WHERE id = 1;
-- a crash here must not lose the money
UPDATE accounts SET balance = balance + 100 WHERE id = 2;
COMMIT;   -- or ROLLBACK to discard both changes
```

If anything fails before `COMMIT` (a crash, a constraint violation, a deadlock), the database rolls back and both accounts are exactly as they were before `BEGIN`. The guarantees are summarised as **ACID**:

| Property | Promise | In the transfer |
|----------|---------|-----------------|
| **Atomicity** | All statements take effect, or none do | Never a debit without the matching credit |
| **Consistency** | Each commit moves the database from one valid state to another | A `CHECK (balance >= 0)` violation aborts the whole transfer |
| **Isolation** | Concurrent transactions do not see each other's partial work | Another session summing both accounts in one query gets the same total before, during and after |
| **Durability** | Once `COMMIT` returns, the change survives a crash | The commit record is flushed to the write-ahead log before the client is told it succeeded |

### Isolation levels

Full isolation (every transaction behaving as if it ran alone) costs concurrency, so SQL defines weaker **isolation levels** that permit specific anomalies in exchange for throughput:

| Level | Dirty read | Non-repeatable read | Phantom read | Notes |
|-------|:----------:|:-------------------:|:------------:|-------|
| Read uncommitted | possible | possible | possible | PostgreSQL treats it as read committed |
| **Read committed** | prevented | possible | possible | PostgreSQL default |
| **Repeatable read** | prevented | prevented | possible in the standard | MySQL InnoDB default; PostgreSQL implements it as snapshot isolation, which also prevents phantoms |
| **Serializable** | prevented | prevented | prevented | Result is equivalent to some serial order; transactions may abort with a serialization failure and must be retried |

The most common real-world concurrency bug is not in that table: it is the **lost update**, caused by application code that reads a value, computes in the application, and writes it back.

```mermaid
sequenceDiagram
    participant A as Session A
    participant DB as Database (balance = 500)
    participant B as Session B
    A->>DB: SELECT balance → 500
    B->>DB: SELECT balance → 500
    A->>DB: UPDATE balance = 400 (500 - 100)
    B->>DB: UPDATE balance = 450 (500 - 50)
    Note over DB: Final balance 450, so A's withdrawal is lost
```

Fixes, in order of preference: let the database do the arithmetic atomically (`SET balance = balance - 100`), lock the row while you work (`SELECT ... FOR UPDATE`), or run at `SERIALIZABLE` and retry on failure. The [isolation-level lab](database-design/transactions-and-concurrency.html#lab-isolation-levels) lets you step through this and five other anomalies under each level.

## Querying from application code

Never build SQL by concatenating user input into a string; that is how **SQL injection** happens. Pass values as **parameters** so the driver sends them separately from the query text:

```python
import psycopg  # psycopg 3

with psycopg.connect("dbname=app user=app") as conn:
    row = conn.execute(
        "SELECT id, name FROM customers WHERE email = %s",
        (email,),                     # a value, never spliced into the SQL text
    ).fetchone()
```

Other habits that pay off in production code:

- **Use a connection pool** (built into most frameworks, or PgBouncer in front of PostgreSQL); opening a connection per request is slow and exhausts server limits.
- **Keep transactions short**; an idle open transaction holds locks and, in PostgreSQL, prevents `VACUUM` from reclaiming dead rows.
- **Watch for the N+1 pattern** in ORMs, where loading a list issues one extra query per item; fetch related rows with a join or a batched query instead.
- **Manage schema changes as versioned migrations** (Alembic, Flyway, Liquibase, framework migrations) rather than ad-hoc `ALTER` statements; see [Schema Evolution and Migrations](database-design/schema-evolution-and-migrations.html).

## When to use NoSQL

Relational databases optimise for **flexible, ad-hoc queries** over normalized data: you can join any tables and ask questions nobody anticipated. Non-relational stores trade some of that flexibility for **scale or a specific access pattern**. The case for one is usually one of these:

- **The data is always read the same way.** If nearly every request is "load this user's profile with recent orders", a document store returns that whole aggregate in one lookup, with no joins.
- **Writes must scale horizontally.** A single relational primary has a ceiling; wide-column stores such as Cassandra partition writes across many nodes by key, typically with tunable consistency.
- **The shape varies by record.** Catalog items with category-specific attributes or evolving event payloads fit documents naturally (though a PostgreSQL `jsonb` column often suffices).
- **Latency must be sub-millisecond.** An in-memory key-value store answers session, cache and rate-limit lookups faster than any disk-backed table.

```javascript
// Document store (MongoDB): the customer and their orders are stored
// together because the application always reads them together.
{
  "_id": "c-1000",
  "name": "Ada Lovelace",
  "email": "ada@example.com",
  "orders": [
    { "id": 1, "items": ["widget", "gadget"], "total": 99.99 }
  ]
}
```

```bash
# Key-value store (Redis/Valkey): in-memory lookups by key,
# with optional expiry; ideal for sessions, caches and counters
SET  session:8f3a "user:1000" EX 3600
HSET user:1000:prefs theme dark lang en
INCR ratelimit:user:1000
```

The benefit of embedding orders in the customer document is also its cost: "which customers bought a widget?" now requires scanning or separately indexing every document, while in SQL it is a simple join. Model non-relational stores around known access patterns, and default to relational while your queries are still evolving. See [NoSQL Data Models](database-design/nosql-data-models.html).

## Running a database locally

With Docker, a disposable PostgreSQL server is one command. Images for PostgreSQL 18 and later expect the data volume at `/var/lib/postgresql` (earlier major versions used `/var/lib/postgresql/data`):

```bash
docker run -d --name pg \
  -e POSTGRES_PASSWORD=dev \
  -p 5432:5432 \
  -v pgdata:/var/lib/postgresql \
  postgres:19

docker exec -it pg psql -U postgres
```

For learning and single-user work, **SQLite** needs no server at all; the whole database is one file:

```bash
sqlite3 practice.db
sqlite> CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT NOT NULL);
sqlite> .tables
```

**DuckDB** plays a similar embedded role for analytics: it runs SQL directly over CSV and Parquet files (`SELECT * FROM 'events.parquet'`), which makes it a convenient way to practise aggregates and window functions on real data.

## See also

- [Database Design](database-design/): the in-depth guides, starting with a map of the whole system
- [AWS Databases](aws/databases.html): managed RDS, Aurora and DynamoDB
- [Distributed Systems](../distributed-systems/): consistency, replication and failure beyond one machine

## References

- [PostgreSQL Documentation](https://www.postgresql.org/docs/current/)
- [MySQL Reference Manual](https://dev.mysql.com/doc/)
- [SQLite Documentation](https://www.sqlite.org/docs.html)
- [MongoDB Documentation](https://www.mongodb.com/docs/)
- [Use The Index, Luke!](https://use-the-index-luke.com/): a practical guide to SQL indexing
- [OWASP SQL Injection Prevention Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/SQL_Injection_Prevention_Cheat_Sheet.html)
