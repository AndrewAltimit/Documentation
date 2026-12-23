---
layout: docs
title: "Database Design: Data Modeling & Normalization"
description: "How to turn requirements into tables: keys, constraints, normal forms, relationships, hierarchies, history and star schemas."
permalink: /docs/technology/database-design/modeling.html
---

**Data modeling** decides what a database stores and how: which entities exist, how they relate, which facts depend on which keys, and which rules the database itself enforces. A good relational model makes invalid states unrepresentable and keeps each fact in exactly one place. After this page you should be able to normalize a messy table, choose keys and constraints, and recognise the schema patterns that cause trouble later.

Examples use PostgreSQL syntax. Features that need version 18 are marked.

## Levels of a Data Model

Modeling moves through three levels of increasing detail. Mistakes are cheapest to fix at the top.

| Level | Audience | Artifacts | Typical decisions |
|---|---|---|---|
| Conceptual | Domain experts, product | ER sketch, glossary | "A customer places orders; an order has one or more line items." |
| Logical | Engineers | Relations, keys, functional dependencies | Which attributes form the key; which normal form to target |
| Physical | Engineers, DBAs | `CREATE TABLE`, indexes, partitions | `numeric(12,2)` vs `bigint` cents; B-tree vs GIN index; partition by month |

## The Relational Model

Edgar F. Codd's relational model (1970) represents data as **relations** (sets of tuples over named, typed attributes) and manipulates them with a small algebra (selection, projection, join, union, difference). SQL tables are a pragmatic approximation: rows are unordered, but duplicates and `NULL`s are allowed, which is why a well-designed table always declares a key.

### Keys

| Term | Meaning |
|---|---|
| **Superkey** | Any set of columns whose values uniquely identify a row |
| **Candidate key** | A minimal superkey (remove any column and it stops being unique) |
| **Primary key** | The candidate key chosen as the row's canonical identifier |
| **Alternate key** | Any other candidate key; enforce it with `UNIQUE` |
| **Natural key** | A key drawn from the domain (ISO country code, ISBN, email) |
| **Surrogate key** | A meaningless generated identifier (identity column, UUID) |
| **Foreign key** | Columns that must match a candidate key in another (or the same) table |

The usual practice is a **surrogate primary key plus `UNIQUE` constraints on the natural keys**. Surrogates stay stable when business identifiers change, are compact to index and cheap to join on. The `UNIQUE` constraints still enforce the natural identity rules; without them a surrogate key lets the same customer in twice.

Prefer standard identity columns over PostgreSQL's legacy `SERIAL`. When keys must be generated outside the database (distributed services, offline clients), use **UUIDv7**, which is time-ordered and so [fills index pages in sequence](indexing-and-queries.html#watch-a-b-tree-grow) where random UUIDv4 scatters. PostgreSQL has a built-in `uuidv7()` from version 18; older versions need an extension or application-side generation.

```sql
CREATE TABLE customers (
    customer_id  bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    email        text NOT NULL UNIQUE,              -- natural key, still enforced
    name         text NOT NULL,
    created_at   timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE products (
    product_id   bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    sku          text NOT NULL UNIQUE,
    name         text NOT NULL,
    price        numeric(12,2) NOT NULL CHECK (price >= 0),
    stock        integer NOT NULL CHECK (stock >= 0)
);

CREATE TABLE orders (
    order_id     uuid PRIMARY KEY DEFAULT uuidv7(),  -- PostgreSQL 18+
    customer_id  bigint NOT NULL REFERENCES customers (customer_id),
    status       text NOT NULL DEFAULT 'pending'
                 CHECK (status IN ('pending', 'paid', 'shipped', 'cancelled')),
    ordered_at   timestamptz NOT NULL DEFAULT now()
);
```

### Constraints: Let the Database Enforce the Rules

Application validation can be bypassed by a second service, a migration script, or a bug; constraints cannot. Declare every rule the schema can express:

| Constraint | Enforces | Notes |
|---|---|---|
| `NOT NULL` | Presence | The default should be `NOT NULL`; allow `NULL` only when "unknown" is a real state |
| `CHECK` | Row-level predicates | Ranges, enumerations, cross-column rules (`end_at > start_at`) |
| `UNIQUE` | Alternate keys | Partial unique indexes handle conditional uniqueness (`WHERE deleted_at IS NULL`) |
| `PRIMARY KEY` | Identity | Implies `NOT NULL` + `UNIQUE` |
| `FOREIGN KEY` | Referential integrity | Choose `ON DELETE` behavior deliberately (below) |
| `EXCLUDE` (PostgreSQL) | No two rows "conflict" under an operator | Classic use: no overlapping bookings for the same room |

Foreign-key actions encode ownership:

| `ON DELETE` | Use when |
|---|---|
| `RESTRICT` / `NO ACTION` (default) | The child is independent and must be dealt with explicitly (orders referencing a customer) |
| `CASCADE` | The child is *owned* by the parent and meaningless without it (line items of an order) |
| `SET NULL` / `SET DEFAULT` | The relationship is optional (a ticket's assignee leaves the company) |

PostgreSQL does not automatically index the referencing side of a foreign key. Index it yourself, or deletes on the parent and joins from the parent will scan the child table ([details](indexing-and-queries.html#unindexed-foreign-keys)).

### Where ACID Fits

Constraints define what a valid state is; **transactions** guarantee the database only moves between valid states ([Transactions & Concurrency](transactions-and-concurrency.html)). Two consequences for modeling:

- A transaction covers only database work. Sending an email or calling a payment API inside a transaction does not make that side effect roll back; record the intent in the same transaction and deliver it afterwards (the [transactional outbox](distributed-transactions.html#the-outbox-pattern)).
- The "C" in ACID is only as strong as your constraints. A schema without `CHECK` and `FOREIGN KEY` constraints delegates consistency entirely to application code.

## Normalization {#database-normalization-avoiding-data-disasters}

**Normalization** decomposes relations so that every non-key fact depends on the key, the whole key, and nothing but the key. Its purpose is not saving disk space; it is eliminating **update anomalies**, the situations where the schema lets the same fact hold two different values.

### Anomalies in an Unnormalized Table

<figure class="fig fig--wide">
<svg viewBox="0 0 760 396" role="img" aria-label="A wide order table with repeated customer and product columns, decomposed into customers, orders, products and order items">
<defs><marker id="un" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path class="head" d="M0 0L8 4L0 8z"/></marker></defs>
<text x="0" y="26" class="th">one wide table</text>
<rect class="box" x="0" y="34" width="70" height="24"/>
<text x="7" y="50.5" class="t2">order_id</text>
<rect class="box" x="70" y="34" width="112" height="24"/>
<text x="77" y="50.5" class="t2">email</text>
<rect class="box" x="182" y="34" width="92" height="24"/>
<text x="189" y="50.5" class="t2">customer</text>
<rect class="box" x="274" y="34" width="80" height="24"/>
<text x="281" y="50.5" class="t2">product_1</text>
<rect class="box" x="354" y="34" width="62" height="24"/>
<text x="361" y="50.5" class="t2">price_1</text>
<rect class="box" x="416" y="34" width="80" height="24"/>
<text x="423" y="50.5" class="t2">product_2</text>
<rect class="box" x="496" y="34" width="62" height="24"/>
<text x="503" y="50.5" class="t2">price_2</text>
<rect class="w1" x="0" y="58" width="70" height="24"/>
<text x="7" y="74.5" class="tm">1001</text>
<rect class="w2" x="70" y="58" width="112" height="24"/>
<text x="77" y="74.5" class="tm">john@ex.com</text>
<rect class="w2" x="182" y="58" width="92" height="24"/>
<text x="189" y="74.5" class="tm">John Smith</text>
<rect class="w3" x="274" y="58" width="80" height="24"/>
<text x="281" y="74.5" class="tm">Laptop</text>
<rect class="w3" x="354" y="58" width="62" height="24"/>
<text x="361" y="74.5" class="tm">999.00</text>
<rect class="w3" x="416" y="58" width="80" height="24"/>
<text x="423" y="74.5" class="tm">Mouse</text>
<rect class="w3" x="496" y="58" width="62" height="24"/>
<text x="503" y="74.5" class="tm">29.00</text>
<rect class="w1" x="0" y="82" width="70" height="24"/>
<text x="7" y="98.5" class="tm">1002</text>
<rect class="w2" x="70" y="82" width="112" height="24"/>
<text x="77" y="98.5" class="tm">john@ex.com</text>
<rect class="w2" x="182" y="82" width="92" height="24"/>
<text x="189" y="98.5" class="tm">John Smith</text>
<rect class="w3" x="274" y="82" width="80" height="24"/>
<text x="281" y="98.5" class="tm">Keyboard</text>
<rect class="w3" x="354" y="82" width="62" height="24"/>
<text x="361" y="98.5" class="tm">79.00</text>
<rect class="w3" x="416" y="82" width="80" height="24"/>
<text x="423" y="98.5" class="tm">NULL</text>
<rect class="w3" x="496" y="82" width="62" height="24"/>
<text x="503" y="98.5" class="tm">NULL</text>
<text x="576" y="56">John is stored twice</text>
<text x="576" y="76" class="t2">two product slots, no more</text>
<text x="576" y="96" class="t2">no order, no product</text>
<text x="0" y="178" class="th">customers</text>
<rect class="box" x="0" y="186" width="86" height="24"/>
<text x="7" y="202.5" class="t2">customer_id</text>
<rect class="box" x="86" y="186" width="98" height="24"/>
<text x="93" y="202.5" class="t2">email</text>
<rect class="box" x="184" y="186" width="86" height="24"/>
<text x="191" y="202.5" class="t2">name</text>
<rect class="w2" x="0" y="210" width="86" height="24"/>
<text x="7" y="226.5" class="tm">7</text>
<rect class="w2" x="86" y="210" width="98" height="24"/>
<text x="93" y="226.5" class="tm">john@ex.com</text>
<rect class="w2" x="184" y="210" width="86" height="24"/>
<text x="191" y="226.5" class="tm">John Smith</text>
<text x="300" y="178" class="th">orders</text>
<rect class="box" x="300" y="186" width="70" height="24"/>
<text x="307" y="202.5" class="t2">order_id</text>
<rect class="box" x="370" y="186" width="86" height="24"/>
<text x="377" y="202.5" class="t2">customer_id</text>
<rect class="w1" x="300" y="210" width="70" height="24"/>
<text x="307" y="226.5" class="tm">1001</text>
<rect class="w2" x="370" y="210" width="86" height="24"/>
<text x="377" y="226.5" class="tm">7</text>
<rect class="w1" x="300" y="234" width="70" height="24"/>
<text x="307" y="250.5" class="tm">1002</text>
<rect class="w2" x="370" y="234" width="86" height="24"/>
<text x="377" y="250.5" class="tm">7</text>
<text x="0" y="284" class="th">products</text>
<rect class="box" x="0" y="292" width="50" height="24"/>
<text x="7" y="308.5" class="t2">sku</text>
<rect class="box" x="50" y="292" width="76" height="24"/>
<text x="57" y="308.5" class="t2">name</text>
<rect class="box" x="126" y="292" width="60" height="24"/>
<text x="133" y="308.5" class="t2">price</text>
<rect class="w3" x="0" y="316" width="50" height="24"/>
<text x="7" y="332.5" class="tm">L1</text>
<rect class="w3" x="50" y="316" width="76" height="24"/>
<text x="57" y="332.5" class="tm">Laptop</text>
<rect class="w3" x="126" y="316" width="60" height="24"/>
<text x="133" y="332.5" class="tm">999.00</text>
<rect class="w3" x="0" y="340" width="50" height="24"/>
<text x="7" y="356.5" class="tm">M1</text>
<rect class="w3" x="50" y="340" width="76" height="24"/>
<text x="57" y="356.5" class="tm">Mouse</text>
<rect class="w3" x="126" y="340" width="60" height="24"/>
<text x="133" y="356.5" class="tm">29.00</text>
<rect class="w3" x="0" y="364" width="50" height="24"/>
<text x="7" y="380.5" class="tm">K1</text>
<rect class="w3" x="50" y="364" width="76" height="24"/>
<text x="57" y="380.5" class="tm">Keyboard</text>
<rect class="w3" x="126" y="364" width="60" height="24"/>
<text x="133" y="380.5" class="tm">79.00</text>
<text x="300" y="284" class="th">order_items</text>
<rect class="box" x="300" y="292" width="70" height="24"/>
<text x="307" y="308.5" class="t2">order_id</text>
<rect class="box" x="370" y="292" width="50" height="24"/>
<text x="377" y="308.5" class="t2">sku</text>
<rect class="box" x="420" y="292" width="40" height="24"/>
<text x="427" y="308.5" class="t2">qty</text>
<rect class="box" x="460" y="292" width="80" height="24"/>
<text x="467" y="308.5" class="t2">unit_price</text>
<rect class="w1" x="300" y="316" width="70" height="24"/>
<text x="307" y="332.5" class="tm">1001</text>
<rect class="w3" x="370" y="316" width="50" height="24"/>
<text x="377" y="332.5" class="tm">L1</text>
<rect class="w4" x="420" y="316" width="40" height="24"/>
<text x="427" y="332.5" class="tm">1</text>
<rect class="w4" x="460" y="316" width="80" height="24"/>
<text x="467" y="332.5" class="tm">999.00</text>
<rect class="w1" x="300" y="340" width="70" height="24"/>
<text x="307" y="356.5" class="tm">1001</text>
<rect class="w3" x="370" y="340" width="50" height="24"/>
<text x="377" y="356.5" class="tm">M1</text>
<rect class="w4" x="420" y="340" width="40" height="24"/>
<text x="427" y="356.5" class="tm">1</text>
<rect class="w4" x="460" y="340" width="80" height="24"/>
<text x="467" y="356.5" class="tm">29.00</text>
<rect class="w1" x="300" y="364" width="70" height="24"/>
<text x="307" y="380.5" class="tm">1002</text>
<rect class="w3" x="370" y="364" width="50" height="24"/>
<text x="377" y="380.5" class="tm">K1</text>
<rect class="w4" x="420" y="364" width="40" height="24"/>
<text x="427" y="380.5" class="tm">1</text>
<rect class="w4" x="460" y="364" width="80" height="24"/>
<text x="467" y="380.5" class="tm">79.00</text>
<path class="edge" d="M300 222H276" marker-end="url(#un)"/>
<path class="edge" d="M300 340H192" marker-end="url(#un)"/>
<path class="edge" d="M296 316C282 316 282 246 296 246" marker-end="url(#un)"/>
<path class="edge" d="M240 112V150" marker-end="url(#un)"/>
<text x="252" y="138" class="t2">one table per determinant</text>
<text x="576" y="322">facts about the line:</text>
<text x="576" y="342" class="t2">quantity and price charged</text>
</svg>
<figcaption>Colour marks which key each fact depends on: order (blue), customer, product, or the order line. Normalization gives each colour its own table; foreign keys (arrows) reconnect them.</figcaption>
</figure>

| Anomaly | Example |
|---|---|
| **Update** | John changes his email; every order row must be updated, and missing one leaves two "truths" |
| **Insert** | A new product cannot be recorded until someone orders it |
| **Delete** | Deleting order 1002 may delete the only record of the Keyboard's price |
| **Structural** | An order with three products does not fit; `product_1..n` columns cap the design |

### Functional Dependencies

A **functional dependency** $X \to Y$ holds when any two rows that agree on columns $X$ also agree on $Y$. Dependencies come from business rules, not from sample data: `sku -> price` holds if the catalog has one current price per SKU; `(order_id, sku) -> quantity` holds because an order lists each product once.

Normal forms are defined in terms of these dependencies and the table's candidate keys. Attributes that belong to some candidate key are **prime**; the rest are **non-prime**.

To find the keys, compute an **attribute closure**: start with a set of columns and keep adding whatever its dependencies determine. For a line-item table $R(\text{order}, \text{sku}, \text{qty}, \text{name}, \text{cust}, \text{email})$ with

$$
\text{order} \to \text{cust}, \qquad \text{cust} \to \text{email}, \qquad \text{sku} \to \text{name}, \qquad (\text{order}, \text{sku}) \to \text{qty}
$$

the closure of $\{\text{order}\}$ is $\{\text{order}, \text{cust}, \text{email}\}$, which is not everything, while the closure of $\{\text{order}, \text{sku}\}$ is all six columns. So $(\text{order}, \text{sku})$ is the key, and each of the first three dependencies has a left side that is not a superkey. Those are exactly the three tables to split out.

### The Normal Forms

| Normal form | Requirement | Violation it removes |
|---|---|---|
| **1NF** | Every column holds a single value of its domain; no repeating groups | `product_1, product_2, ...` columns; comma-separated lists |
| **2NF** | 1NF, and no non-prime attribute depends on *part* of a composite key | `product_name` depending only on `sku` in an `(order_id, sku)` table |
| **3NF** | 2NF, and no non-prime attribute depends on another non-prime attribute (no transitive dependency) | `customer_name` depending on `customer_id`, which depends on `order_id` |
| **BCNF** | For every non-trivial $X \to Y$, $X$ is a superkey | Rare 3NF cases with overlapping candidate keys |
| **4NF** | BCNF, and no non-trivial multivalued dependencies | Independent multi-valued facts stored together (a person's skills × languages) |
| **5NF** | 4NF, and every join dependency is implied by the candidate keys | Facts that can only be reconstructed by joining three or more projections |

In practice, **3NF or BCNF is the target** for transactional (OLTP) schemas. 4NF and 5NF violations are uncommon and usually show up as a table whose row count is the cross product of two unrelated lists.

**When 3NF is not BCNF.** A table `enrolment(student, course, instructor)` where each instructor teaches one course, and a student has one instructor per course, has $(\text{student}, \text{course}) \to \text{instructor}$ and $\text{instructor} \to \text{course}$. The second violates BCNF (an instructor is not a key), yet it is legal in 3NF because `course` is prime. The cost is real: an instructor's course is repeated for every student. Splitting into `(instructor, course)` and `(student, instructor)` removes the repetition, but then "one instructor per student per course" can no longer be declared as a simple key. That is the general trade-off: a 3NF decomposition can always keep every dependency checkable within a single table, and a BCNF one sometimes cannot.

### Worked Decomposition

The figure above is reached in three steps:

1. **1NF:** turn the repeating product columns into one row per line item, giving `order_lines(order_id, sku, product_name, price, quantity, customer_id, customer_email, customer_name)`.
2. **2NF:** the key is `(order_id, sku)`. The catalog price and `product_name` depend on `sku` alone, and `customer_*` depends on `order_id` alone, so split out `products` and `orders`.
3. **3NF:** in `orders(order_id, customer_id, customer_email, customer_name)`, the email and name depend on `customer_id`, a non-key attribute. Move them into `customers`.

The line-item table that remains, with a surrogate `product_id` standing in for the SKU:

```sql
CREATE TABLE order_items (
    order_id    uuid   NOT NULL REFERENCES orders (order_id) ON DELETE CASCADE,
    product_id  bigint NOT NULL REFERENCES products (product_id),
    quantity    integer NOT NULL CHECK (quantity > 0),
    unit_price  numeric(12,2) NOT NULL,     -- price at time of sale (see below)
    PRIMARY KEY (order_id, product_id)
);
CREATE INDEX ON order_items (product_id);   -- FK side is not indexed automatically
```

Note `order_items.unit_price`. It looks like a duplicate of `products.price`, but it is a different fact: *the price this order was charged*, which must not change when the catalog price does. Recognizing when an apparently redundant column is really a distinct, time-bound fact is one of the most common judgment calls in modeling.

### Denormalization

Some read paths need data pre-joined or pre-aggregated. **Denormalization** deliberately stores derived or duplicated data. It should be a measured decision, with a named mechanism that keeps the copy correct:

| Technique | Keeps the copy correct via | Good for |
|---|---|---|
| Materialized view | `REFRESH MATERIALIZED VIEW [CONCURRENTLY]` on a schedule | Dashboards and reports that tolerate staleness |
| Generated column | The database, on write (`STORED`) or on read (virtual; the default since PostgreSQL 18) | Values derived from the same row (`total = qty * unit_price`) |
| Counter / summary column | A trigger or the same transaction as the source write | `posts.comment_count`, account balances |
| Read model / projection | Change data capture or an event stream | Search indexes, caches, CQRS read stores |
| Duplicated attribute | Application code (weakest guarantee) | Last resort; document it |

A correctly indexed join over normalized tables is often fast enough, so measure that first.

## Modeling Relationships

Every relationship between entities has a **cardinality** (how many on each side) and an **optionality** (whether participation is required). Crow's-foot notation, used by the mermaid diagrams on this page, encodes both.

```mermaid
erDiagram
    USERS ||--o| USER_PROFILES : "has (1:0..1)"
    AUTHORS ||--o{ BOOKS : "writes (1:N)"
    STUDENTS ||--o{ ENROLLMENTS : enrolls
    COURSES ||--o{ ENROLLMENTS : "has"
    EMPLOYEES |o--o{ EMPLOYEES : "manages (self-reference)"
```

| Cardinality | Implementation |
|---|---|
| One-to-one | Foreign key that is also the primary key (or `UNIQUE`) on the dependent side |
| One-to-many | Foreign key on the "many" side |
| Many-to-many | Junction (associative) table with a foreign key to each side; the pair is its primary key |
| Self-referencing | Foreign key to the same table (hierarchies, manager chains) |

```sql
-- One-to-one: the profile's PK *is* the FK, so at most one profile per user
CREATE TABLE user_profiles (
    user_id    bigint PRIMARY KEY REFERENCES users (user_id) ON DELETE CASCADE,
    bio        text,
    avatar_url text
);

-- Many-to-many: the junction table often carries attributes of the relationship
CREATE TABLE enrollments (
    student_id  bigint NOT NULL REFERENCES students (student_id),
    course_id   bigint NOT NULL REFERENCES courses (course_id),
    enrolled_on date   NOT NULL DEFAULT current_date,
    grade       text,
    PRIMARY KEY (student_id, course_id)
);
CREATE INDEX ON enrollments (course_id);   -- the PK already covers student_id lookups
```

A one-to-one split is justified when the second table is optional, large and rarely read (keeping the hot table narrow), or subject to different access controls. Otherwise, keep the columns in one table.

## Hierarchical Data

Trees (categories, org charts, threaded comments) need an encoding, because standard SQL has no tree type. Four are common, and they differ in what a read or a move costs:

<figure class="fig fig--wide">
<svg viewBox="0 0 750 256" role="img" aria-label="A six-node category tree with adjacency list, materialized path and nested set encodings side by side">
<path class="edge" d="M170 56L90 104"/>
<path class="edge" d="M170 56L250 104"/>
<path class="edge" d="M90 136L40 184"/>
<path class="edge" d="M90 136L140 184"/>
<path class="edge" d="M250 136L250 184"/>
<rect class="box" x="130" y="24" width="80" height="32" rx="5"/>
<text x="170" y="45" text-anchor="middle">All</text>
<text x="130" y="70" class="t2">1</text>
<text x="210" y="70" class="t2" text-anchor="end">12</text>
<rect class="hot" x="50" y="104" width="80" height="32" rx="5"/>
<text x="90" y="125" text-anchor="middle">Audio</text>
<text x="50" y="150" class="t2">2</text>
<text x="130" y="150" class="t2" text-anchor="end">7</text>
<rect class="box" x="210" y="104" width="80" height="32" rx="5"/>
<text x="250" y="125" text-anchor="middle">Video</text>
<text x="210" y="150" class="t2">8</text>
<text x="290" y="150" class="t2" text-anchor="end">11</text>
<rect class="hot" x="0" y="184" width="80" height="32" rx="5"/>
<text x="40" y="205" text-anchor="middle">Speakers</text>
<text x="0" y="230" class="t2">3</text>
<text x="80" y="230" class="t2" text-anchor="end">4</text>
<rect class="hot" x="100" y="184" width="80" height="32" rx="5"/>
<text x="140" y="205" text-anchor="middle">Phones</text>
<text x="100" y="230" class="t2">5</text>
<text x="180" y="230" class="t2" text-anchor="end">6</text>
<rect class="box" x="210" y="184" width="80" height="32" rx="5"/>
<text x="250" y="205" text-anchor="middle">TVs</text>
<text x="210" y="230" class="t2">9</text>
<text x="290" y="230" class="t2" text-anchor="end">10</text>
<rect class="box" x="330" y="34" width="32" height="24"/>
<text x="337" y="50.5" class="t2">id</text>
<rect class="box" x="362" y="34" width="78" height="24"/>
<text x="369" y="50.5" class="t2">name</text>
<rect class="box" x="440" y="34" width="74" height="24"/>
<text x="447" y="50.5" class="t2">parent_id</text>
<rect class="box" x="514" y="34" width="62" height="24"/>
<text x="521" y="50.5" class="t2">path</text>
<rect class="box" x="576" y="34" width="66" height="24"/>
<text x="583" y="50.5" class="t2">lft, rgt</text>
<path class="grid" d="M330 82h32"/>
<text x="337" y="74.5" class="tm">1</text>
<path class="grid" d="M362 82h78"/>
<text x="369" y="74.5" class="tm">All</text>
<path class="grid" d="M440 82h74"/>
<text x="447" y="74.5" class="tm">NULL</text>
<path class="grid" d="M514 82h62"/>
<text x="521" y="74.5" class="tm">1</text>
<path class="grid" d="M576 82h66"/>
<text x="583" y="74.5" class="tm">1, 12</text>
<rect class="hot" x="330" y="82" width="32" height="24"/>
<text x="337" y="98.5" class="tm">2</text>
<rect class="hot" x="362" y="82" width="78" height="24"/>
<text x="369" y="98.5" class="tm">Audio</text>
<rect class="hot" x="440" y="82" width="74" height="24"/>
<text x="447" y="98.5" class="tm">1</text>
<rect class="hot" x="514" y="82" width="62" height="24"/>
<text x="521" y="98.5" class="tm">1.2</text>
<rect class="hot" x="576" y="82" width="66" height="24"/>
<text x="583" y="98.5" class="tm">2, 7</text>
<rect class="hot" x="330" y="106" width="32" height="24"/>
<text x="337" y="122.5" class="tm">4</text>
<rect class="hot" x="362" y="106" width="78" height="24"/>
<text x="369" y="122.5" class="tm">Speakers</text>
<rect class="hot" x="440" y="106" width="74" height="24"/>
<text x="447" y="122.5" class="tm">2</text>
<rect class="hot" x="514" y="106" width="62" height="24"/>
<text x="521" y="122.5" class="tm">1.2.4</text>
<rect class="hot" x="576" y="106" width="66" height="24"/>
<text x="583" y="122.5" class="tm">3, 4</text>
<rect class="hot" x="330" y="130" width="32" height="24"/>
<text x="337" y="146.5" class="tm">5</text>
<rect class="hot" x="362" y="130" width="78" height="24"/>
<text x="369" y="146.5" class="tm">Phones</text>
<rect class="hot" x="440" y="130" width="74" height="24"/>
<text x="447" y="146.5" class="tm">2</text>
<rect class="hot" x="514" y="130" width="62" height="24"/>
<text x="521" y="146.5" class="tm">1.2.5</text>
<rect class="hot" x="576" y="130" width="66" height="24"/>
<text x="583" y="146.5" class="tm">5, 6</text>
<path class="grid" d="M330 178h32"/>
<text x="337" y="170.5" class="tm">3</text>
<path class="grid" d="M362 178h78"/>
<text x="369" y="170.5" class="tm">Video</text>
<path class="grid" d="M440 178h74"/>
<text x="447" y="170.5" class="tm">1</text>
<path class="grid" d="M514 178h62"/>
<text x="521" y="170.5" class="tm">1.3</text>
<path class="grid" d="M576 178h66"/>
<text x="583" y="170.5" class="tm">8, 11</text>
<path class="grid" d="M330 202h32"/>
<text x="337" y="194.5" class="tm">6</text>
<path class="grid" d="M362 202h78"/>
<text x="369" y="194.5" class="tm">TVs</text>
<path class="grid" d="M440 202h74"/>
<text x="447" y="194.5" class="tm">3</text>
<path class="grid" d="M514 202h62"/>
<text x="521" y="194.5" class="tm">1.3.6</text>
<path class="grid" d="M576 202h66"/>
<text x="583" y="194.5" class="tm">9, 10</text>
<text x="330" y="20" class="th">One tree, three encodings</text>
<text x="330" y="226" class="t2">Subtree of Audio (highlighted):</text>
<text x="330" y="244" class="tm">walk parent_id</text>
<text x="484" y="244" class="tm">path &lt;@ '1.2'</text>
<text x="618" y="244" class="tm">lft in 2..7</text>
</svg>
<figcaption>Numbers under the nodes are the nested-set interval, assigned by walking around the tree once. Adding a node under Speakers writes one new row in the first two encodings, but in nested sets it also renumbers every interval end to its right. A closure table would store 14 (ancestor, descendant) rows for this tree.</figcaption>
</figure>

| Model | Structure | Read subtree | Move subtree | Integrity |
|---|---|---|---|---|
| **Adjacency list** | `parent_id` FK | Recursive CTE | Update one row | FK enforced |
| **Materialized path** | `path` such as `1.3.7` (PostgreSQL `ltree`) | Prefix match, indexable | Rewrite paths of whole subtree | Not enforced by FK |
| **Nested sets** | `lft`, `rgt` interval numbers | Range query, very fast | Renumber much of the tree | Fragile under concurrent writes |
| **Closure table** | Separate `(ancestor, descendant, depth)` table | Join, fast | Delete/insert closure rows | FK enforced |

The adjacency list is the right default, since every major database supports recursive CTEs:

```sql
CREATE TABLE categories (
    category_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    parent_id   bigint REFERENCES categories (category_id),
    name        text NOT NULL
);

-- All descendants of category 3, with depth
WITH RECURSIVE subtree AS (
    SELECT category_id, parent_id, name, 0 AS depth
    FROM categories WHERE category_id = 3
  UNION ALL
    SELECT c.category_id, c.parent_id, c.name, s.depth + 1
    FROM categories c
    JOIN subtree s ON c.parent_id = s.category_id
)
SELECT * FROM subtree;
```

Reach for a materialized path (`ltree` with a GiST index) or a closure table when subtree reads dominate on deep, large trees; nested sets are mainly of historical interest.

## Polymorphic and Variant Data

### Polymorphic associations

A common framework pattern lets one table point at rows in several others via a `(type, id)` pair:

```sql
-- Anti-pattern: commentable_id cannot be a foreign key
CREATE TABLE comments (
    comment_id       bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    commentable_type text   NOT NULL,   -- 'post' | 'photo' | 'video'
    commentable_id   bigint NOT NULL,
    body             text   NOT NULL
);
```

Because `commentable_id` refers to different tables depending on another column, the database cannot enforce referential integrity: deleting a post orphans its comments silently. Two alternatives preserve integrity:

```sql
-- Option A: exclusive arcs - one nullable FK per target, exactly one set
CREATE TABLE comments (
    comment_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    post_id    bigint REFERENCES posts (post_id)   ON DELETE CASCADE,
    photo_id   bigint REFERENCES photos (photo_id) ON DELETE CASCADE,
    body       text NOT NULL,
    CHECK (num_nonnulls(post_id, photo_id) = 1)
);

-- Option B: a common supertype - posts and photos each reference a
-- "commentable" row, and comments reference that
CREATE TABLE commentables (commentable_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY);
-- posts.commentable_id and photos.commentable_id: UNIQUE REFERENCES commentables
-- comments.commentable_id: REFERENCES commentables
```

Exclusive arcs suit a small, stable set of targets; the supertype table scales to many.

### Subtypes and inheritance

When entities share a core but differ in detail (an `employee` who may be a `manager` or an `engineer`), the same three strategies apply as in ORM inheritance mapping: single table with a discriminator and nullable subtype columns, one table per subtype joined to a base table, or one independent table per concrete type. The trade-offs are discussed in [ORMs & Data-Access Patterns](orm-patterns.html#mapping-inheritance).

### Semi-structured attributes: JSONB, not EAV

For attributes that genuinely vary per row (product specifications across categories), the **entity–attribute–value** (EAV) design stores one row per attribute:

```sql
-- EAV: every value is text, every read is a pivot, nothing is constrained
CREATE TABLE product_attributes (
    product_id bigint REFERENCES products (product_id),
    attribute  text,
    value      text,
    PRIMARY KEY (product_id, attribute)
);
```

EAV loses types, constraints, and readable queries; reassembling one product takes a pivot or one join per attribute. A **JSON column**, available in all the major databases and indexable in PostgreSQL, is the better tool: keep stable, frequently filtered attributes as real columns and put the long tail in `jsonb`.

```sql
ALTER TABLE products ADD COLUMN specs jsonb NOT NULL DEFAULT '{}';

-- Constrain what matters, index what you query
ALTER TABLE products ADD CONSTRAINT specs_is_object
    CHECK (jsonb_typeof(specs) = 'object');
CREATE INDEX products_specs_gin ON products USING gin (specs jsonb_path_ops);

SELECT name FROM products WHERE specs @> '{"ram_gb": 32}';
```

## Temporal Data and History

Most business data changes over time, and many questions are about the past ("what was the price on 1 March?", "who changed this row?"). Choose a mechanism per requirement:

| Need | Pattern |
|---|---|
| Who changed what, when (forensics, compliance) | **Audit table** populated by a trigger or change data capture |
| Value as of a point in time, queried by the app | **Validity periods** (`valid_from`, `valid_to` or a range column) |
| Prevent overlapping periods | `EXCLUDE` constraint, or `PRIMARY KEY ... WITHOUT OVERLAPS` (PostgreSQL 18+) |
| History of dimension attributes in a warehouse | **Slowly changing dimension**, type 2 (see below) |

<figure class="fig fig--wide">
<svg viewBox="0 0 720 236" role="img" aria-label="Timeline of validity periods for a price, and of two versions of a customer dimension row with sales attached to the version current at the time">
<defs><marker id="tp" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path class="head" d="M0 0L8 4L0 8z"/></marker></defs>
<text x="0" y="20" class="th">product_prices for product 42</text>
<path class="grid" d="M90 32V214"/>
<text x="93" y="228" class="t2">Jan</text>
<path class="grid" d="M140 32V214"/>
<text x="143" y="228" class="t2">Feb</text>
<path class="grid" d="M190 32V214"/>
<text x="193" y="228" class="t2">Mar</text>
<path class="grid" d="M240 32V214"/>
<text x="243" y="228" class="t2">Apr</text>
<path class="grid" d="M290 32V214"/>
<text x="293" y="228" class="t2">May</text>
<path class="grid" d="M340 32V214"/>
<text x="343" y="228" class="t2">Jun</text>
<path class="grid" d="M390 32V214"/>
<text x="393" y="228" class="t2">Jul</text>
<path class="grid" d="M440 32V214"/>
<text x="443" y="228" class="t2">Aug</text>
<path class="grid" d="M490 32V214"/>
<text x="493" y="228" class="t2">Sep</text>
<path class="grid" d="M540 32V214"/>
<text x="543" y="228" class="t2">Oct</text>
<path class="grid" d="M590 32V214"/>
<text x="593" y="228" class="t2">Nov</text>
<path class="grid" d="M640 32V214"/>
<text x="643" y="228" class="t2">Dec</text>
<rect class="w1" x="90" y="40" width="125" height="30"/>
<text x="98" y="60">19.00</text>
<rect class="w2" x="215" y="40" width="275" height="30"/>
<text x="223" y="60">24.00</text>
<rect class="w3" x="490" y="40" width="200" height="30"/>
<text x="498" y="60">21.00, valid_to open</text>
<rect class="box dash" x="400" y="84" width="140" height="30"/>
<text x="408" y="104">17.00: rejected</text>
<path class="sa" d="M290 30V120"/>
<text x="284" y="104" class="t2" text-anchor="end">valid @&gt; 1 May returns 24.00</text>
<text x="0" y="146" class="th">dim_customer</text>
<rect class="w5" x="90" y="154" width="350" height="26"/>
<text x="98" y="172">key 881: customer 7, Paris</text>
<rect class="w6" x="440" y="154" width="250" height="26"/>
<text x="448" y="172">key 1204: customer 7, Lyon</text>
<text x="0" y="204" class="th">fact_sales</text>
<path class="edge" d="M150.0 194V182" marker-end="url(#tp)"/>
<circle class="f5" cx="150.0" cy="200" r="6"/>
<path class="edge" d="M270.0 194V182" marker-end="url(#tp)"/>
<circle class="f5" cx="270.0" cy="200" r="6"/>
<path class="edge" d="M395.0 194V182" marker-end="url(#tp)"/>
<circle class="f5" cx="395.0" cy="200" r="6"/>
<path class="edge" d="M505.00000000000006 194V182" marker-end="url(#tp)"/>
<circle class="f6" cx="505.00000000000006" cy="200" r="6"/>
<path class="edge" d="M610.0 194V182" marker-end="url(#tp)"/>
<circle class="f6" cx="610.0" cy="200" r="6"/>
</svg>
<figcaption>Top: half-open periods let a point-in-time lookup find exactly one row, and the key rejects an overlap. Bottom: a type 2 dimension applies the same idea to analytics. Sales made while the customer lived in Paris stay attributed to Paris.</figcaption>
</figure>

An audit trigger in PostgreSQL:

```sql
CREATE TABLE users_audit (
    audit_id    bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id     bigint      NOT NULL,
    operation   text        NOT NULL,           -- INSERT | UPDATE | DELETE
    changed_at  timestamptz NOT NULL DEFAULT now(),
    changed_by  text        DEFAULT current_setting('app.user_name', true),  -- the app runs SET app.user_name = '...'
    old_row     jsonb,
    new_row     jsonb
);

CREATE FUNCTION log_user_changes() RETURNS trigger
LANGUAGE plpgsql AS $fn$
BEGIN
    INSERT INTO users_audit (user_id, operation, old_row, new_row)
    VALUES (
        COALESCE(NEW.user_id, OLD.user_id),
        TG_OP,
        CASE WHEN TG_OP <> 'INSERT' THEN to_jsonb(OLD) END,
        CASE WHEN TG_OP <> 'DELETE' THEN to_jsonb(NEW) END
    );
    RETURN NULL;   -- return value is ignored for AFTER triggers
END
$fn$;

CREATE TRIGGER users_audit_trg
AFTER INSERT OR UPDATE OR DELETE ON users
FOR EACH ROW EXECUTE FUNCTION log_user_changes();
```

Validity periods with database-enforced non-overlap (PostgreSQL 18 temporal keys; on earlier versions use an `EXCLUDE USING gist` constraint with the `btree_gist` extension):

```sql
CREATE EXTENSION IF NOT EXISTS btree_gist;

CREATE TABLE product_prices (
    product_id bigint    NOT NULL REFERENCES products (product_id),
    valid      tstzrange NOT NULL,
    price      numeric(12,2) NOT NULL,
    PRIMARY KEY (product_id, valid WITHOUT OVERLAPS)   -- PostgreSQL 18+
);

SELECT price FROM product_prices
WHERE product_id = 42 AND valid @> timestamptz '2026-03-01';
```

## Dimensional Models for Analytics

Transactional schemas are normalized for many small writes. Analytical workloads read large slices and aggregate them, and are usually modeled **dimensionally** (Kimball): a central **fact table** of measurements at a declared **grain**, surrounded by **dimension tables** of descriptive context.

```mermaid
erDiagram
    FACT_SALES }o--|| DIM_DATE : "sold on"
    FACT_SALES }o--|| DIM_PRODUCT : "of"
    FACT_SALES }o--|| DIM_CUSTOMER : "to"
    FACT_SALES }o--|| DIM_STORE : "at"
    FACT_SALES {
        int date_key FK
        int product_key FK
        int customer_key FK
        int store_key FK
        int quantity
        numeric net_amount
    }
    DIM_PRODUCT {
        int product_key PK
        text sku
        text category
        text brand
    }
```

- **Star schema:** dimensions are denormalized (category and brand live directly on `dim_product`), so any question is one join away from the fact table. The default choice.
- **Snowflake schema:** dimensions are themselves normalized (`dim_product -> dim_category -> dim_department`). Saves space and centralizes hierarchies at the cost of more joins; modern columnar engines make the space argument weak.
- **Grain:** state it explicitly ("one row per order line"). Mixing grains in one fact table makes sums double-count.
- **Slowly changing dimensions (SCD):** type 1 overwrites an attribute (history lost); **type 2** inserts a new dimension row with its own surrogate key and validity dates, so old facts keep pointing at the attribute values that were true when they happened (lower half of the figure above).

```sql
CREATE TABLE dim_customer (
    customer_key  bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,  -- surrogate per version
    customer_id   bigint  NOT NULL,          -- natural/business key
    city          text,
    segment       text,
    valid_from    date    NOT NULL,
    valid_to      date    NOT NULL DEFAULT '9999-12-31',
    is_current    boolean NOT NULL DEFAULT true
);
```

Dimensional models typically live in columnar warehouses or lakehouse tables (Parquet with Iceberg or Delta Lake) rather than in the OLTP database; wide, denormalized "one big table" designs are also common there because columnar storage makes unused columns nearly free to carry.

## Schema Anti-Patterns

| Anti-pattern | Symptom | Better design |
|---|---|---|
| **Repeating columns** (`tag1`, `tag2`, `tag3`) | Arbitrary limits; `OR` across columns in every query | Child or junction table (`post_tags`) |
| **Delimited lists in a column** (`'12,45,97'`) | Cannot index, join, or constrain members | Junction table, or an array/JSON column when members are never joined |
| **EAV for core attributes** | Pivots everywhere; no types or constraints | Real columns plus `jsonb` for the long tail |
| **Polymorphic foreign keys** | Orphaned rows; no FK possible | Exclusive arcs or a supertype table |
| **Intelligent keys** (`'US-2024-WEB-00123'`) | Parsing keys in queries; key changes when rules change | Surrogate key + separate columns + composite `UNIQUE` |
| **Floating point for money** | `0.1 + 0.2 <> 0.3` rounding drift | `numeric(p,s)` or integer minor units |
| **Timestamps without time zone** for events | Ambiguous across DST and regions | `timestamptz` (stored as UTC) |
| **Nullable everything** | Three-valued logic surprises; unclear required fields | `NOT NULL` by default, explicit defaults |
| **Soft delete without partial unique index** | Re-creating a "deleted" email fails the `UNIQUE` check | `CREATE UNIQUE INDEX ON users (email) WHERE deleted_at IS NULL`, or archive tables |
| **One giant `status` text column with no `CHECK`** | Typos become new states | `CHECK (status IN (...))`, an enum type, or a lookup table with FK |

The intelligent-key fix, concretely:

```sql
CREATE TABLE orders_v2 (
    order_id     bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    country      char(2)  NOT NULL,
    order_year   smallint NOT NULL,
    channel      text     NOT NULL,
    order_number integer  NOT NULL,
    UNIQUE (country, order_year, channel, order_number)
);
-- The human-readable reference is derived, not stored as the key:
-- country || '-' || order_year || '-' || channel || '-' || lpad(order_number::text, 5, '0')
```

> **Dialect notes.** MySQL spells identity columns `AUTO_INCREMENT` and allows an inline `INDEX name (cols)` clause inside `CREATE TABLE`; PostgreSQL requires a separate `CREATE INDEX`. `uuidv7()`, virtual-by-default generated columns, and `WITHOUT OVERLAPS` keys require PostgreSQL 18 or later.

## See also

- [Indexing & Queries](indexing-and-queries.html): make the schema you just modeled fast to read.
- [Schema Evolution](schema-evolution-and-migrations.html): change a live schema without downtime.
- [NoSQL Data Models](nosql-data-models.html): the query-first alternative to normalization.
- [`normalization.py`](../../../code-examples/technology/database-design/normalization.py): attribute closure, BCNF decomposition and 3NF synthesis in Python.
