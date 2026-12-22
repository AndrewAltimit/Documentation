---
layout: docs
title: "Database Design: Distributed Transactions"
description: "How to make one change take effect on several machines: two-phase commit and why it blocks, commit over consensus, sagas, the outbox, and idempotency."
permalink: /docs/technology/database-design/distributed-transactions.html
---

On one machine a transaction commits by writing a single record to a log. Before that record is durable nothing has happened, and afterwards everything has. When a change touches several machines there is no single log. One of them can commit while another crashes, and a lost message looks the same as a slow one.

There are two ways out. You can build an **atomic commit** protocol that makes all the machines decide together, which is what distributed databases do inside. Or you can let each machine commit on its own and make the *application* converge, which is what most systems built from separate services do. This page covers both, and ends with the retry and deduplication techniques that the second way depends on.

## The Atomic Commitment Problem

Each of several participants must end in the same state, commit or abort:

- **Agreement:** no two participants decide differently.
- **Validity:** commit requires a yes from everyone. If all say yes and nothing fails, the result is commit.
- **Termination:** every working participant eventually decides.

This is harder than ordinary consensus in one respect: a majority is not enough, because a single "no" must abort. And the third property has limits. No commit protocol can guarantee that every working participant decides when the network may partition (Skeen and Stonebraker, 1983). So each approach gives something up:

| Approach | What you get | What you give up | Use it |
|---|---|---|---|
| **One database, one partition** | An ordinary local transaction | Nothing | Whenever the design allows it |
| **Two-phase commit (XA)** | Atomicity across separate databases | Availability: locks can hang when the coordinator dies | Few participants, close together, one operator |
| **Two-phase commit over consensus groups** | Atomicity, usually serializable | Commit latency; retries under contention | Inside distributed SQL databases |
| **Saga** | All steps complete, or are compensated | Isolation: others see the intermediate states | Business processes across services |
| **Outbox with idempotent consumers** | A database change and its event never diverge | Immediate consistency | Publishing events from a service |

> **The cheapest distributed transaction is the one you avoid.** If two rows must change together, first ask whether they can live in the same database, or in the same partition.
{: .key }

## Two-Phase Commit (2PC)

One **coordinator** asks every **participant** to promise, then tells them all the result.

```mermaid
sequenceDiagram
    participant A as Participant A
    participant C as Coordinator
    participant B as Participant B
    Note over A,B: Phase 1: vote
    C->>A: PREPARE
    C->>B: PREPARE
    Note over A: force PREPARED to log
    Note over B: force PREPARED to log
    A-->>C: YES
    B-->>C: YES
    Note over C: force COMMIT to log: the commit point
    Note over A,B: Phase 2: decision
    C->>A: COMMIT
    C->>B: COMMIT
    A-->>C: ACK
    B-->>C: ACK
```

**Phase 1.** Before voting yes, a participant writes its changes and a `PREPARED` record durably, and keeps its locks. A yes is a promise: *whatever happens to me, I can still commit this.* It has given up the right to abort alone, and is **in doubt** until told the outcome. A participant that votes no aborts at once.

**Phase 2.** If every vote is yes, the coordinator decides commit. A no, or a vote that does not arrive in time, means abort.

### The commit point

The transaction commits at one instant: when the coordinator's decision reaches its own disk. A crash before that ends in abort. A crash after it ends in commit, because recovery reads the log and sends `COMMIT` again until everyone has acknowledged. Two-phase commit therefore does not remove the single log record of a local transaction. It moves that record to the coordinator.

Most implementations use **presumed abort**: only commits are logged. If a participant asks about a transaction the coordinator has no record of, the answer is "abort".

### Why 2PC blocks

Suppose the coordinator dies after all votes are in. Participant A has voted yes. It cannot commit, since B may have voted no. It cannot abort either, since the coordinator may have decided commit and told B. So it waits, holding its locks, and every transaction that needs those rows waits behind it.

{% include lab.html id="two-phase-commit" title="Crash the coordinator" caption="Move the crash through the protocol. Before PREPARE, both participants time out and abort. From the first vote onwards they are in doubt, and with the commit record on a dead disk they stay locked for the full 30 seconds. If COMMIT reached A only, B can learn it from A, unless you switch off peer questions. Then choose the replicated coordinator: the protocol is unchanged, but the wait is the length of a leader election." %}

Asking the other participants helps only if one of them knows the outcome. If all are in doubt, nothing they tell each other resolves it. Some operators end the wait with a *heuristic decision*, forcing one side to commit or abort by hand. That trades blocking for a possible split.

Even without failures, 2PC has costs:

- **Latency.** The client can be answered after one round trip and two forced log writes in sequence. The participants' locks are held until the decision arrives, another half round trip later, so hot rows stay locked across network delays.
- **Availability multiplies.** An operation that needs five components, each up 99.9% of the time and failing independently, is available $0.999^5 \approx 99.5\%$ of the time. That is about 44 hours of downtime a year instead of 9.

### 2PC in practice: XA and prepared transactions

The **XA** standard defines how a transaction manager drives such participants. Most relational databases can take that role:

```sql
-- PostgreSQL; needs max_prepared_transactions > 0 (the default is 0) and a restart
BEGIN;
UPDATE accounts SET balance = balance - 100 WHERE id = 1;
PREPARE TRANSACTION 'transfer-7f3a';     -- vote yes: durable, still locked

-- Later, from any session, once the coordinator has decided
COMMIT PREPARED 'transfer-7f3a';         -- or ROLLBACK PREPARED

-- Alert on anything old: it holds locks and stops VACUUM
-- from cleaning up, even after a restart
SELECT gid, prepared, now() - prepared AS age, owner, database
FROM pg_prepared_xacts ORDER BY prepared;
```

A forgotten prepared transaction is the typical XA incident. It belongs to no session, so nothing appears in the list of active queries, yet it blocks writers and lets tables bloat until someone finds it. PostgreSQL disables the feature by default for this reason.

## Three-Phase Commit (3PC)

Skeen's three-phase commit (1981) inserts a *pre-commit* round, so that nobody commits until everyone knows that everyone voted yes. A participant that times out can then decide alone: commit if it saw pre-commit, abort if it did not.

It is not used in practice, because the rule assumes that a silent node is a dead node. If a partition separates participants that saw pre-commit from those that did not, one side commits and the other aborts, and atomicity is lost. It also adds a round trip to every transaction. What works is to leave 2PC alone and make its coordinator hard to kill.

## Commit Over Consensus

Distributed SQL databases run 2PC in which every party, the coordinator included, is a [Raft or Paxos group](replication-and-consensus.html#consensus-getting-distributed-nodes-to-agree). A machine can still die, but the *party* survives with its log, and the in-doubt window shrinks to a leader election. Jim Gray and Leslie Lamport worked out the combination in *Consensus on Transaction Commit* (2006).

The price is that each "force to log" becomes a consensus round. The layout of rounds therefore decides the commit latency:

<figure class="fig">
<svg viewBox="0 0 720 286" role="img" aria-label="Commit latency with replicas 60 milliseconds apart. One partition takes 60 ms. Classic two-phase commit over consensus takes 120 ms: prepare, then the commit record. Parallel commit takes 60 ms because both rounds run at the same time.">
  <path class="grid" d="M180 30V236M300 30V236M420 30V236M540 30V236M660 30V236"/>
  <text class="t2" x="180" y="22" text-anchor="middle">0 ms</text><text class="t2" x="300" y="22" text-anchor="middle">30</text><text class="t2" x="420" y="22" text-anchor="middle">60</text><text class="t2" x="540" y="22" text-anchor="middle">90</text><text class="t2" x="660" y="22" text-anchor="middle">120</text>
  <text class="th" x="8" y="55">One partition</text>
  <rect class="w1" x="180" y="38" width="240" height="28" rx="4"/><text x="300" y="57" text-anchor="middle">write and commit</text><circle class="f3" cx="420" cy="52" r="6"/><text class="th" x="434" y="57">client told</text>
  <text class="th" x="8" y="108">2PC over</text><text class="th" x="8" y="126">consensus</text>
  <rect class="w1" x="180" y="84" width="240" height="24" rx="4"/><text x="300" y="101" text-anchor="middle">prepare A</text><rect class="w1" x="180" y="112" width="240" height="24" rx="4"/><text x="300" y="129" text-anchor="middle">prepare B</text>
  <rect class="w2" x="420" y="84" width="240" height="52" rx="4"/><text x="534" y="115" text-anchor="middle">commit record</text><circle class="f3" cx="660" cy="110" r="6"/><text class="th" x="660" y="156" text-anchor="middle">client told</text>
  <text class="th" x="8" y="192">Parallel</text><text class="th" x="8" y="210">commit</text>
  <rect class="w1" x="180" y="164" width="240" height="22" rx="4"/><text x="300" y="180" text-anchor="middle">intent A</text><rect class="w1" x="180" y="189" width="240" height="22" rx="4"/><text x="300" y="205" text-anchor="middle">intent B</text><rect class="w2" x="180" y="214" width="240" height="22" rx="4"/><text x="300" y="230" text-anchor="middle">record: STAGING</text>
  <circle class="f3" cx="420" cy="200" r="6"/><text class="th" x="434" y="196">client told</text>
  <rect class="box dash" x="434" y="208" width="226" height="28" rx="4"/><text class="t2" x="547" y="227" text-anchor="middle">mark committed, in background</text>
  <text class="t2" x="8" y="266">Each block is one consensus round to replicas 60 ms away (round trip), drawn to scale. Within one region a round</text><text class="t2" x="8" y="282">is nearer 1 ms, and the difference hardly matters. Local processing is left out.</text>
</svg>
<figcaption>The number of sequential consensus rounds is the number of round trips a user waits for. Keeping related rows in one partition saves a round, and so does overlapping the two rounds.</figcaption>
</figure>

- **Google Spanner** runs 2PC across Paxos groups. Timestamps come from **TrueTime**, a clock that returns an interval guaranteed to contain the true time. A transaction picks a timestamp and then *waits* until that instant has certainly passed before it reveals its result. Any transaction that starts afterwards must therefore get a later timestamp. This gives strict serializability worldwide for a wait of a few milliseconds.
- **CockroachDB** writes *intents* (provisional values that also act as locks) and one transaction record. With **parallel commits** (since v19.2) the record is written in state `STAGING` at the same time as the last intents, listing them. The transaction counts as committed as soon as the record and all the listed intents are replicated. A reader that meets a `STAGING` record can check this for itself.
- **TiDB** follows Google's Percolator. One of the written keys is chosen as *primary*, and the fate of its lock is the commit point for all the others.
- **Amazon Aurora DSQL** takes no locks. A transaction runs against a snapshot, and at commit its writes are checked against concurrent ones. The loser gets a serialization error.

To an application these look like plain `BEGIN ... COMMIT`, with one obligation: **retry the whole transaction** on SQLSTATE `40001`, including the reads and the logic that depended on them.

```python
import random, time
import psycopg

def run_transaction(conn, work, attempts=5):
    for attempt in range(attempts):
        try:
            with conn.transaction():
                return work(conn)                # no outside side effects in here
        except psycopg.errors.SerializationFailure:      # SQLSTATE 40001
            if attempt == attempts - 1:
                raise
            time.sleep(random.uniform(0, 0.05 * 2 ** attempt))  # with jitter
```

## The Saga Pattern

Booking a trip needs a flight, a hotel and a car from three companies, and may take minutes. Nobody will hold database locks for you that long. A **saga** (Garcia-Molina and Salem, 1987) is a sequence of local transactions, each committed at once and each paired with a **compensation** that undoes its business effect. If step 3 fails, compensations 2 and 1 run, in that order.

### Compensation is semantic, not physical

A compensation is not a rollback. The flight *was* booked, others may have seen it, and the refund may carry a fee. Some steps cannot be compensated at all: you cannot unsend an email. That limits the order of steps:

<figure class="fig">
<svg viewBox="0 0 720 226" role="img" aria-label="An order saga: reserve stock and authorise payment can be compensated, capturing payment is the pivot, and ship and email can only be retried forward.">
  <defs><marker id="sg-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="138" y="22" text-anchor="middle">Can be undone</text><text class="th" x="360" y="22" text-anchor="middle">Pivot</text><text class="th" x="582" y="22" text-anchor="middle">Must be finished</text>
  <path class="axis dash" d="M284 12V214M436 12V214"/>
  <rect class="w1" x="8" y="42" width="122" height="54" rx="6"/><text x="69" y="65" text-anchor="middle">Reserve</text><text x="69" y="84" text-anchor="middle">stock</text>
  <rect class="w1" x="150" y="42" width="122" height="54" rx="6"/><text x="211" y="65" text-anchor="middle">Authorise</text><text x="211" y="84" text-anchor="middle">payment</text>
  <rect class="hot" x="298" y="42" width="124" height="54" rx="6"/><text x="360" y="65" text-anchor="middle">Capture</text><text x="360" y="84" text-anchor="middle">payment</text>
  <rect class="w3" x="450" y="42" width="122" height="54" rx="6"/><text x="511" y="74" text-anchor="middle">Ship</text>
  <rect class="w3" x="590" y="42" width="122" height="54" rx="6"/><text x="651" y="65" text-anchor="middle">Email</text><text x="651" y="84" text-anchor="middle">receipt</text>
  <path class="edge" d="M130 69H146" marker-end="url(#sg-a)"/><path class="edge" d="M272 69H294" marker-end="url(#sg-a)"/><path class="edge" d="M422 69H446" marker-end="url(#sg-a)"/><path class="edge" d="M572 69H586" marker-end="url(#sg-a)"/>
  <rect class="w2" x="8" y="136" width="122" height="54" rx="6"/><text x="69" y="159" text-anchor="middle">Release</text><text x="69" y="178" text-anchor="middle">stock</text>
  <rect class="w2" x="150" y="136" width="122" height="54" rx="6"/><text x="211" y="159" text-anchor="middle">Void</text><text x="211" y="178" text-anchor="middle">authorisation</text>
  <path class="edge" d="M150 163H134" marker-end="url(#sg-a)"/><path class="edge" d="M330 96V163H276" marker-end="url(#sg-a)"/><text class="t2" x="344" y="140">declined</text>
  <text x="450" y="130">On failure: retry until it works.</text><text x="450" y="150">There is no way back, so these</text><text x="450" y="170">steps must not be able to fail</text><text x="450" y="190">for a business reason.</text>
  <text class="t2" x="8" y="212">On failure: go left</text>
</svg>
<figcaption>Order the steps so that everything that may be refused comes before the pivot, and everything irreversible comes after it. Splitting an action into reserve and confirm (authorise, then capture) moves it to the safe side.</figcaption>
</figure>

Compensations must be idempotent and must eventually succeed, so they are retried, and a person is told if they keep failing.

### Orchestration and choreography

In an **orchestrated** saga one component calls each step and records progress. In a **choreographed** saga each service reacts to the previous one's event, and no single place shows the whole flow. Orchestrate anything with more than a few steps, with timeouts, or with branches. [Event-Driven Patterns](../../event-driven/patterns.html#the-saga-pattern) compares the two and has a worked implementation.

The orchestrator can crash too. It must record the outcome of each step durably before starting the next, and resume from that record. *Durable execution* engines (Temporal, AWS Step Functions, Azure Durable Functions, Restate, DBOS) supply this, along with timers and retries. Use one before writing your own.

### Sagas lack isolation

Between steps, other requests see the half-finished state. A customer sees an order that is about to be cancelled, or two sagas both count on the last item in stock. Common countermeasures:

- **Semantic lock:** mark the row `PENDING`, and make other code respect the mark.
- **Commutative updates:** write `stock = stock - 1`, not `stock = 41`, so that interleaving does no harm.
- **Check again:** re-read the row and compare its version just before acting on it.
- **Order the steps** so that a wrong intermediate view costs little. Reserve stock before announcing the sale.

## The Outbox Pattern

A service that stores an order and announces it to a broker writes to two systems. There is no safe order for the two writes:

| Order of operations | Crash in between leaves |
|---|---|
| Commit the row, then publish | An order nobody hears about |
| Publish, then commit the row | An announcement for an order that does not exist |

### The transactional outbox

Write the message to a table in the *same local transaction* as the data. A separate relay delivers it afterwards.

```mermaid
flowchart LR
    APP["Service"] -->|"one tx"| DB[("orders +<br/>outbox")]
    DB -->|"poll<br/>or CDC"| RELAY["Relay"]
    RELAY -->|"at least<br/>once"| BROKER["Broker"]
    BROKER --> C1["Consumer<br/>removes duplicates"]
```

```sql
BEGIN;
  INSERT INTO orders (id, customer_id, total, status)
  VALUES (8830, 1234, 49.99, 'created');

  INSERT INTO outbox (id, aggregate_id, topic, payload, created_at)
  VALUES (gen_random_uuid(), '8830', 'OrderCreated',
          '{"orderId": 8830, "total": 49.99}', now());
COMMIT;
```

The relay either **polls** the table (`SELECT ... WHERE published_at IS NULL ... FOR UPDATE SKIP LOCKED`) or reads the change stream with a **CDC** connector such as Debezium, which adds no query load and reacts faster but needs a replication slot to look after. [Event-Driven Patterns](../../event-driven/patterns.html#the-outbox--inbox-patterns) has code for both ends. Three details cause most of the bugs:

- **Do not track progress with "id greater than the last one sent".** Ids are assigned before commit, so row 101 can become visible before row 100. The relay moves on to 101 and never sends 100. Mark rows as published instead, or read the WAL, which is in commit order.
- **Several polling workers break ordering.** `SKIP LOCKED` hands two events of the same order to two workers, which may publish them in either order. If order matters, use one worker per group of aggregates, and use the aggregate id as the message key.
- **Delete what you have sent.** Otherwise the outbox becomes the largest table in the database.

The relay may crash after publishing and before marking the row, and will then publish it again. So the outbox promises **at-least-once** delivery: nothing is lost, and duplicates are the consumer's job.

## Idempotency Keys

A client sends "charge \$50" and the connection drops. Was the card charged? It cannot know, and both retrying and giving up may be wrong. An operation is **idempotent** if repeating it changes nothing further, which makes retrying always right.

Some operations are idempotent by nature: `SET status = 'shipped'`, `DELETE`, an HTTP `PUT`. For others, the client creates a unique **idempotency key** for the *intention* and sends the same key with every attempt. The server does the work once per key and replays the stored answer after that.

A "look up the key, then insert" implementation has a race, because two simultaneous retries both find nothing. Let a unique constraint decide:

```python
def charge(db, gateway, key, request):
    fingerprint = hash_of(request)

    # 1. Claim the key. Its primary key lets exactly one attempt through.
    claimed = db.execute(
        "INSERT INTO idempotency (key, request_hash, status, created_at) "
        "VALUES (%s, %s, 'started', now()) ON CONFLICT (key) DO NOTHING",
        (key, fingerprint)).rowcount == 1
    db.commit()

    if not claimed:
        prev_hash, status, response = db.execute(
            "SELECT request_hash, status, response FROM idempotency WHERE key = %s",
            (key,)).fetchone()
        if prev_hash != fingerprint:
            raise Conflict("key reused with different parameters")
        if status == "done":
            return response                       # replay the first answer
        raise RetryLater("first attempt still running, or it crashed")

    # 2. Pass the same key on, so the provider removes duplicates too
    #    if we crash after it has charged the card.
    result = gateway.charge(request, idempotency_key=key)

    # 3. Record the answer for later retries.
    db.execute("UPDATE idempotency SET status = 'done', response = %s WHERE key = %s",
               (result, key))
    db.commit()
    return result
```

- **The client makes the key once per intention**, not once per attempt. A fresh UUID inside the retry loop defeats the scheme.
- **If the effect is local, put it in the same transaction as the key.** Then there is no `started` state to clean up.
- **If it is not, something must finish abandoned attempts.** A crash between steps 1 and 3 leaves the key at `started` for ever. A sweeper should repeat step 2 with the same key, which is safe, and record the answer.
- **Keep keys longer than clients retry.** Stripe's v1 API, the best-known example, may drop them once they are 24 hours old.

HTTP has no standard for this yet. The IETF draft that defines an `Idempotency-Key` header was revived in October 2026 after its previous version had expired.

## Distributed Deadlocks

A [deadlock](transactions-and-concurrency.html) is a cycle of transactions waiting for each other. On one node the lock manager sees the cycle and aborts a victim. Across nodes, nobody sees all of it:

<figure class="fig">
<svg viewBox="0 0 720 208" role="img" aria-label="Node 1 sees that T2 waits for T1. Node 2 sees that T1 waits for T2. Neither is a cycle alone; together they are.">
  <defs><marker id="dl-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="box" x="8" y="34" width="210" height="130" rx="8"/><rect class="box" x="255" y="34" width="210" height="130" rx="8"/><rect class="hot" x="502" y="34" width="210" height="130" rx="8"/>
  <text class="th" x="113" y="22" text-anchor="middle">Node 1 sees</text><text class="th" x="360" y="22" text-anchor="middle">Node 2 sees</text><text class="th" x="607" y="22" text-anchor="middle">The truth</text>
  <circle class="w1" cx="58" cy="84" r="25"/><text x="58" y="89" text-anchor="middle">T1</text><circle class="w2" cx="168" cy="84" r="25"/><text x="168" y="89" text-anchor="middle">T2</text>
  <path class="edge" d="M143 84H88" marker-end="url(#dl-a)"/><text class="t2" x="113" y="140" text-anchor="middle">T1 has row A, T2 wants it</text>
  <circle class="w1" cx="305" cy="84" r="25"/><text x="305" y="89" text-anchor="middle">T1</text><circle class="w2" cx="415" cy="84" r="25"/><text x="415" y="89" text-anchor="middle">T2</text>
  <path class="edge" d="M330 84H385" marker-end="url(#dl-a)"/><text class="t2" x="360" y="140" text-anchor="middle">T2 has row B, T1 wants it</text>
  <circle class="w1" cx="552" cy="84" r="25"/><text x="552" y="89" text-anchor="middle">T1</text><circle class="w2" cx="662" cy="84" r="25"/><text x="662" y="89" text-anchor="middle">T2</text>
  <path class="edge" d="M574 72Q607 52 637 69" marker-end="url(#dl-a)"/><path class="edge" d="M640 96Q607 116 577 99" marker-end="url(#dl-a)"/><text class="t2" x="607" y="140" text-anchor="middle">a cycle: neither can proceed</text>
  <text x="360" y="194" text-anchor="middle">An arrow means "waits for"</text>
</svg>
<figcaption>Each local graph has one edge and looks healthy.</figcaption>
</figure>

- **Timeouts.** Abort whoever waits too long. Simple and robust, but too short a limit kills healthy transactions during a load spike, and their retries add load.
- **Detection.** Follow the chain of waits from node to node. CockroachDB does this: a blocked transaction asks after the one blocking it, dependencies travel along the queues, and one member of a cycle is aborted.
- **Prevention by age.** Give each transaction a timestamp at its start and let waiting go in one direction only, so a cycle cannot form.

| Scheme | An older transaction wants a younger one's lock | A younger one wants an older one's lock |
|---|---|---|
| **Wait-die** | It waits | It aborts itself |
| **Wound-wait** (Spanner) | It aborts the younger holder | It waits |

The victim restarts with its *original* timestamp. It gets relatively older each time and so eventually wins. Optimistic systems such as Aurora DSQL never wait for locks and cannot deadlock. They pay with aborts at commit.

> **Lock in a fixed order.** Most application deadlocks come from two code paths taking the same rows in opposite orders. If every transfer locks the lower account id first, no cycle can form, on one node or many.
{: .tip }

## Exactly-Once Semantics

A sender that gets no acknowledgement cannot tell whether the message or the reply was lost. It can retry and risk a duplicate, or stop and risk a loss. No protocol removes that choice, so exactly-once *delivery* does not exist over an unreliable network. What can be built is exactly-once *effect*:

1. The producer loses nothing, because the [outbox](#the-outbox-pattern) commits with the data and the relay retries.
2. The consumer records each message's id in an `inbox` table **in the same transaction** as the effect, and skips ids already present.
3. It acknowledges the broker only after that transaction has committed.

```python
def handle(message, db, broker):
    with db.transaction():
        first_time = db.execute(
            "INSERT INTO inbox (msg_id, processed_at) VALUES (%s, now()) "
            "ON CONFLICT (msg_id) DO NOTHING", (message.id,)).rowcount == 1
        if first_time:
            apply_business_effect(db, message)
    broker.ack(message)        # crash before this line: redelivered, then skipped
```

**Kafka's exactly-once** applies the same idea within Kafka. Idempotent producers number their writes so that brokers drop duplicates, and transactions commit the output records together with the consumed offsets. The guarantee ends at Kafka's edge. A consumer that writes to your database still needs the inbox, or must store its offsets in that database. KIP-939, which would let Kafka join an external two-phase commit, has been accepted, but the producer API in Kafka 4.4 (October 2026) does not include it.

When a product advertises exactly-once delivery, ask what happens if the consumer crashes after its side effect and before its acknowledgement. The answer shows where the guarantee ends.

## Putting It Together: A Distributed Order

```mermaid
sequenceDiagram
    participant OS as Orders
    participant K as Broker
    participant IS as Inventory
    participant PS as Payment
    OS->>OS: tx: order PENDING + outbox
    OS->>K: OrderCreated
    K->>IS: OrderCreated
    IS->>IS: tx: inbox + reserve + outbox
    IS->>K: StockReserved
    K->>PS: StockReserved
    PS->>PS: charge with key = order id
    PS->>K: PaymentCompleted
    K->>OS: PaymentCompleted
    OS->>OS: tx: inbox + order CONFIRMED
    Note over OS,PS: Card declined: PaymentFailed, so Inventory releases the stock and Orders cancels
```

Each step marked *tx* is a local transaction. The outbox means no event is lost, the inbox and the payment key make redelivery harmless, and compensation cleans up after a refusal. No service holds a lock while waiting for another. If Payment is down for ten minutes, orders stay `PENDING` for ten minutes, and nothing else stops.

## See also

- [Replication & Consensus](replication-and-consensus.html): the groups that make a commit coordinator survive.
- [Transactions & Concurrency](transactions-and-concurrency.html): isolation levels, locking and MVCC on one node.
- [Sagas, CQRS & Event Sourcing](../../event-driven/patterns.html): outbox, inbox and saga implementations in services.
- [Message Brokers & Streaming](../../event-driven/message-brokers.html): delivery guarantees and ordering.
- [Distributed & NoSQL Databases](distributed-and-nosql.html): partitioning, which decides how often you need any of this.
