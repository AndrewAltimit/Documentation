---
layout: docs
title: "Distributed Systems: Consensus & Coordination"
description: "How unreliable machines agree: consistency models, quorums, Paxos, Raft and Byzantine protocols, and what limits all of them."
permalink: /docs/distributed-systems/consensus-and-coordination.html
---

**Consensus** is the problem of getting a group of unreliable machines to agree on a value, or on a sequence of values, even though some of them crash and messages are delayed or lost. It underlies every replicated database, lock service and cluster orchestrator. This page covers the limits on agreement, the guarantees a system can offer its clients, the counting argument that makes agreement safe, and the algorithms built on it. If you want to see consensus before reading about it, start with the [Raft cluster](#raft) and come back. Proofs are in [Distributed Systems Theory](../advanced/distributed-systems-theory/).

## Why Coordination Is Hard

A single machine either works or stops. A group of machines can be half working, and its members cannot tell which half: a silent peer may have crashed, or it may be slow, or only the link to it may be broken (see [why distributed systems are hard](./#why-distributed-systems-are-hard)). Coordination is the work of making such a group behave like one reliable machine.

The **Two Generals Problem** shows the core difficulty. Two armies must attack at the same time, and they can communicate only through messengers who may be captured. No finite exchange of messages can guarantee that both generals commit, because the sender of the last message never knows whether it arrived. Real systems therefore settle for *eventual* or *probabilistic* certainty rather than the absolute kind (see the [formal statement](../advanced/distributed-systems-theory/#two-generals-problem)).

## CAP and PACELC

### CAP Theorem

The CAP theorem (conjectured by Brewer in 2000, proved by Gilbert and Lynch in 2002) involves three properties of a replicated data store:

- **Consistency (C):** every read returns the most recent write. Here this specifically means *linearizability*.
- **Availability (A):** every request to a non-failing node eventually gets a non-error response.
- **Partition tolerance (P):** the system keeps operating even when messages between groups of nodes are lost.

Real networks do partition, so P is not optional. The theorem therefore comes down to one choice, which only applies *while a partition is in progress*.

A **CP** system (etcd, ZooKeeper, Spanner, CockroachDB) refuses requests it cannot prove are consistent, so the minority side of a partition stops accepting writes and often stops serving linearizable reads too. An **AP** system (Cassandra, Riak, DynamoDB global tables in their default mode) keeps answering on both sides and reconciles divergent writes afterwards, so some reads will be stale.

"Pick two of three" is a common misreading. CAP forces a choice only during a partition, and only for the two narrow definitions of C and A above. Most real systems are neither fully CP nor fully AP. Many offer per-operation choices, and many satisfy neither definition exactly (Kleppmann, *A Critique of the CAP Theorem*, 2015). PACELC is the more useful way to describe them.

### PACELC

PACELC (Abadi, 2012) adds the normal case, when there is no partition, to CAP:

> **If** there is a **P**artition, trade **A**vailability against **C**onsistency; **E**lse, trade **L**atency against **C**onsistency.

The "else" half matters more day to day. Stronger consistency means coordinating with more replicas on each operation, which adds latency. A linearizable read may have to contact a quorum or confirm leadership, while an eventually consistent read can be served by the nearest replica.

| System | During a partition | Normal operation | PACELC |
|--------|--------------------|------------------|--------|
| Spanner, CockroachDB | Consistent; minority stalls | Consistent; pays quorum latency (and commit wait, in Spanner) | PC/EC |
| etcd, ZooKeeper, Consul | PC | EC | PC/EC |
| MongoDB (majority write/read concerns) | PC | EC | PC/EC; weaker concerns move it toward PA/EL |
| Cassandra, ScyllaDB (`ONE`/`LOCAL_ONE`) | PA | EL | PA/EL; `QUORUM` moves it toward EC |
| DynamoDB global tables (default mode) | PA | EL | PA/EL; the multi-Region strong consistency mode is PC/EC |

Describe a data store by both halves. "It's AP" tells you what happens during a rare partition. "It's EL" tells you the trade-off you pay on every request.

## The FLP Impossibility Result

The **Fischer–Lynch–Paterson** theorem (1985) is the formal foundation of consensus:

> In an asynchronous system in which even **one** process may crash, **no** deterministic algorithm can guarantee that all non-faulty processes reach agreement.

"Asynchronous" means there is no bound on message delay or processing time, so a timeout cannot reliably detect a crash. The proof constructs an execution that stays forever *bivalent*, meaning both decision values remain reachable. An adversarial scheduler can always delay the one message that would force a decision (see the [full argument](../advanced/distributed-systems-theory/#flp-impossibility-theorem)).

FLP limits *guaranteed termination*, not safety. It does not say consensus is impossible in practice. It says no algorithm can be **safe** (never decides wrongly), **live** (always eventually decides), and **fully asynchronous** at the same time. Real systems get around it by relaxing one assumption:

| Escape route | Idea | Used by |
|--------------|------|---------|
| **Partial synchrony** | Assume the network *eventually* delivers messages within some unknown bound (Dwork, Lynch, Stockmeyer, 1988). The protocol is always safe, and becomes live once that bound holds. | Paxos, Raft, PBFT, HotStuff: almost everything in production |
| **Randomization** | Random coin flips stop the adversary from scheduling the system into permanent indecision. Termination happens with probability 1. | Ben-Or (1983), asynchronous BFT (HoneyBadgerBFT and descendants) |
| **Failure detectors** | Add an unreliable oracle that suspects crashed processes. Chandra, Hadzilacos and Toueg (1996) showed that the weakest detector sufficient for consensus is $\Omega$, which eventually names the same correct leader at every process. $\Omega$ is equivalent to $\Diamond W$. | The theoretical model behind leader election |

The practical lesson is to **keep safety unconditional and accept that liveness is conditional**. A consensus system that sometimes stalls and resumes when the network heals is correct. One that sometimes decides two different values is broken.

## Consistency Models

Consistency is a spectrum. Stronger guarantees need more coordination and cost more latency, so pick the *weakest* model your application can tolerate. The single-object models, strongest first:

| Model | Guarantee | Available under partition? | Typical use |
|-------|-----------|----------------------------|-------------|
| **Linearizable** | Each operation appears to happen atomically at one instant between its call and its return, in real-time order | No | Locks, leader election, config stores, uniqueness |
| **Sequential** | One global order consistent with each process's program order, not necessarily with real time | No | Replicated state machines without real-time reads |
| **Causal** | Operations related by happens-before are seen in that order everywhere; concurrent operations may appear in different orders | Yes, if each client stays with its replica | Comment threads, collaborative editing |
| **Eventual** | If writes stop, replicas converge; intermediate reads may be stale | Yes | Caches, DNS, shopping carts, feeds |

Consistency models describe **single operations on single objects**. Isolation levels (serializable, snapshot isolation, and so on) describe **multi-object transactions**. The two meet in **strict serializability**: transactions that are serializable *and* respect real-time order. Spanner, FoundationDB, and Cassandra 6's Accord transactions aim for this. CockroachDB promises slightly less: serializable transactions with no stale reads, while two transactions that touch different keys may be ordered against real time. For how these claims are tested, see [Testing Distributed Systems](testing-distributed-systems.html).

### Linearizability

<figure class="fig">
<svg viewBox="0 0 740 232" role="img" aria-label="Timeline of a write and two reads on a register. Client B reads the new value and finishes before client C starts, but C reads the old value.">
  <text x="14" y="53">Client A</text>
  <path class="grid" d="M90 48L720 48"/>
  <text x="14" y="109">Client B</text>
  <path class="grid" d="M90 104L720 104"/>
  <text x="14" y="165">Client C</text>
  <path class="grid" d="M90 160L720 160"/>
  <rect class="w1" x="130" y="32" width="420" height="32" rx="4"/>
  <text class="tm" x="340" y="53" text-anchor="middle">write x = 1</text>
  <rect class="w3" x="220" y="88" width="120" height="32" rx="4"/>
  <text class="tm" x="280" y="109" text-anchor="middle">read → 1</text>
  <rect class="w2" x="455" y="144" width="120" height="32" rx="4"/>
  <text class="tm" x="515" y="165" text-anchor="middle">read → 0</text>
  <path class="edge dash" d="M340 88L340 196"/>
  <path class="edge dash" d="M455 140L455 196"/>
  <text class="t2" x="397" y="182" text-anchor="middle">B is done</text>
  <text class="t2" x="397" y="197" text-anchor="middle">before C starts</text>
  <path class="axis" d="M90 218L714.4 218"/>
  <path class="head" d="M720.0 218.0L712.7 214.7L712.7 221.3Z"/>
  <text class="t2" x="715" y="210" text-anchor="end">real time</text>
</svg>
<figcaption>Each box runs from call to return. While the write is in progress a read may return either value, so B is fine. But B’s answer proves the write has taken effect, and C starts later, so C’s 0 is not linearizable. It is still sequentially consistent: the order C, A, B respects each client’s own order.</figcaption>
</figure>

A linearizable register behaves exactly like a single, non-replicated variable. If operation A completes before operation B starts in wall-clock time, then A is ordered before B. Linearizability is also *composable*: a system made of linearizable objects is linearizable as a whole. Consensus protocols exist to provide linearizable replicated state. For example, etcd's default reads and writes are linearizable, and its `serializable` read option trades that for lower latency.

### Sequential Consistency

There is *some* total order of all operations that respects each process's program order, but it does not have to match real time across processes. A client can write a value, tell a friend by phone, and the friend's read can still legally return the old value. A replicated state machine that serves reads from any follower's local copy gives roughly this model.

### Causal Consistency

If one operation happens-before another (Lamport's relation), every node sees them in that order. Concurrent operations may be seen in different orders on different nodes. No model much stronger than this can stay available on both sides of a partition, so it fits well where cause and effect must be preserved but global agreement is too expensive. A reply must never appear before the comment it answers.

### Eventual Consistency

If writes stop, all replicas eventually converge. Nothing is promised about *when*, or about what reads return in the meantime. Systems make this tolerable with **session guarantees** (read-your-writes, monotonic reads, monotonic writes, writes-follow-reads), which are described on [Client-Side Consistency](client-side-consistency.html#session-guarantees). Convergence comes from conflict resolution: last-writer-wins timestamps, version vectors with application-level merges, or [CRDTs](client-side-consistency.html#crdts-conflict-free-replicated-data-types).

Formal definitions are in [Distributed Systems Theory](../advanced/distributed-systems-theory/#consistency-models).

## Quorums: The Arithmetic Underneath

Every algorithm below rests on one counting argument.

<figure class="fig">
<svg viewBox="0 0 740 250" role="img" aria-label="Two pairs of quorums. With five servers, two majorities of three share one server. With seven servers and two Byzantine, two quorums of five share three.">
  <text class="th" x="152" y="22" text-anchor="middle">Crash faults: N = 5, f = 2</text>
  <text class="t2" x="152" y="42" text-anchor="middle">quorum = 3</text>
  <rect class="w1" x="34" y="72" width="144" height="62" rx="28"/>
  <rect class="w2" x="126" y="102" width="144" height="62" rx="28"/>
  <circle class="box" cx="60" cy="118" r="15"/>
  <text x="60" y="123" text-anchor="middle">1</text>
  <circle class="box" cx="106" cy="118" r="15"/>
  <text x="106" y="123" text-anchor="middle">2</text>
  <circle class="fa" cx="152" cy="118" r="15"/>
  <text class="inv th" x="152" y="123" text-anchor="middle">3</text>
  <circle class="box" cx="198" cy="118" r="15"/>
  <text x="198" y="123" text-anchor="middle">4</text>
  <circle class="box" cx="244" cy="118" r="15"/>
  <text x="244" y="123" text-anchor="middle">5</text>
  <text class="t2" x="36" y="64">quorum A (3)</text>
  <text class="t2" x="268" y="182" text-anchor="end">quorum B (3)</text>
  <text x="152" y="212" text-anchor="middle">Overlap 1. That server is honest,</text>
  <text x="152" y="231" text-anchor="middle">so one is enough.</text>
  <text class="th" x="538" y="22" text-anchor="middle">Byzantine faults: N = 7, f = 2</text>
  <text class="t2" x="538" y="42" text-anchor="middle">quorum = 2f + 1 = 5</text>
  <rect class="w1" x="374" y="72" width="236" height="62" rx="28"/>
  <rect class="w2" x="466" y="102" width="236" height="62" rx="28"/>
  <circle class="box" cx="400" cy="118" r="15"/>
  <text x="400" y="123" text-anchor="middle">1</text>
  <circle class="box" cx="446" cy="118" r="15"/>
  <text x="446" y="123" text-anchor="middle">2</text>
  <circle class="fa" cx="492" cy="118" r="15"/>
  <text class="inv th" x="492" y="123" text-anchor="middle">3</text>
  <circle class="fa" cx="538" cy="118" r="15"/>
  <text class="inv th" x="538" y="123" text-anchor="middle">4</text>
  <circle class="fa" cx="584" cy="118" r="15"/>
  <text class="inv th" x="584" y="123" text-anchor="middle">5</text>
  <circle class="box" cx="630" cy="118" r="15"/>
  <text x="630" y="123" text-anchor="middle">6</text>
  <circle class="box" cx="676" cy="118" r="15"/>
  <text x="676" y="123" text-anchor="middle">7</text>
  <text class="t2" x="376" y="64">quorum A (5)</text>
  <text class="t2" x="700" y="182" text-anchor="end">quorum B (5)</text>
  <text x="538" y="212" text-anchor="middle">Overlap 3. Two of them may lie,</text>
  <text x="538" y="231" text-anchor="middle">so at least one tells the truth.</text>
</svg>
<figcaption>Agreement survives because any two quorums share a member. If members only crash, one shared member suffices. If members can lie, the overlap must exceed the number of liars, and that is where 3<em>f</em> + 1 comes from.</figcaption>
</figure>

 A **quorum** is a set of nodes chosen so that *any two quorums that must not conflict share at least one node*, or in the Byzantine case at least one honest node. If every committed decision is recorded by a quorum, any later quorum includes at least one node that knows about it. That shared node prevents a contradictory decision from committing.

For $N$ replicas with read quorum $R$ and write quorum $W$:

$$
W + R > N \qquad \text{and} \qquad 2W > N
$$

- $W + R > N$: every read quorum overlaps every write quorum, so a read reaches at least one replica holding the latest write.
- $2W > N$: any two write quorums overlap, so two conflicting writes cannot both commit.

The usual choice is a **strict majority**, $W = R = \lfloor N/2 \rfloor + 1$:

| Cluster size $N$ | Majority | Crash failures tolerated | A majority is up, if each node is up 99% of the time |
|:---:|:---:|:---:|:---:|
| 3 | 2 | 1 | 99.970% |
| 4 | 3 | 1 | 99.941% |
| 5 | 3 | 2 | 99.9990% |
| 7 | 4 | 3 | 99.99997% |
| $2f+1$ | $f+1$ | $f$ | |

The $N=4$ row shows why consensus clusters use odd sizes. A fourth node adds no fault tolerance, makes the quorum larger, and gives the cluster one more thing to lose, so it is *less* available than three. (The last column assumes independent failures, which shared racks, power and software versions make optimistic.) Clusters larger than 5 or 7 voters are rare because each write waits for more acknowledgements. Systems scale reads with **non-voting members** instead (etcd learners, ZooKeeper observers).

Dynamo-style stores expose $N$, $R$ and $W$ as per-request settings. $R = W = 1$ is fast but gives no overlap. $R + W > N$ gives overlap but not linearizability, because concurrent writes and read repair still allow anomalies without extra machinery. Consensus systems fix both quorums at a majority.

**Flexible Paxos** (Howard, Malkhi and Spiegelman, 2016) showed that majority-for-everything is stronger than necessary. Leader election (Paxos phase 1) and replication (phase 2) must intersect *each other*, but two replication quorums do not need to intersect. The condition is $Q_1 + Q_2 > N$. For example, with $N = 10$ a system can replicate to 3 nodes and elect with 8, which trades slower, rarer elections for faster commits.

## Paxos

Paxos (Lamport; written in 1989, published in 1998 as *The Part-Time Parliament*, and re-explained in *Paxos Made Simple*, 2001) is the protocol most later ones are described in terms of. (Viewstamped Replication, by Oki and Liskov in 1988, arrived at a similar design independently.) It lets a set of nodes agree on one value despite crashes and lost, delayed, or reordered messages. Its safety does not depend on timing at all. FLP costs it only liveness.

### Roles

- **Proposers** suggest values.
- **Acceptors** vote. A value is *chosen* once a majority of acceptors accept it.
- **Learners** find out which value was chosen.

In practice each process plays all three roles. The protocol proceeds in **ballots**, each with a unique, increasing proposal number (typically a counter paired with the node ID).

### The Two Phases

**Phase 1: Prepare and Promise.**

1. A proposer picks a number `n` and sends `Prepare(n)` to the acceptors.
2. An acceptor that has not promised anything higher replies `Promise(n)`, including the highest-numbered proposal `(n', v')` it has already accepted, if any. It then ignores any proposal numbered below `n`.

**Phase 2: Accept and Accepted.**

3. Once a proposer has promises from a majority, it chooses a value. If any promise reported an accepted `(n', v')`, it **must** use the value with the highest `n'`, and this rule is what preserves agreement. Otherwise it may propose its own value. It sends `Accept(n, v)`.
4. An acceptor accepts `(n, v)` unless it has since promised a higher number. Once a majority accept, `v` is **chosen** permanently.

```mermaid
sequenceDiagram
    participant Pr as Proposer
    participant A1 as Acceptor 1
    participant A2 as Acceptor 2
    participant A3 as Acceptor 3
    Note over Pr,A3: Phase 1
    Pr->>A1: Prepare(n)
    Pr->>A2: Prepare(n)
    Pr->>A3: Prepare(n)
    A1-->>Pr: Promise(n, last accepted?)
    A2-->>Pr: Promise(n, last accepted?)
    Note over Pr,A3: Majority promised: Phase 2
    Pr->>A1: Accept(n, v)
    Pr->>A2: Accept(n, v)
    A1-->>Pr: Accepted(n, v)
    A2-->>Pr: Accepted(n, v)
    Note over Pr,A3: Majority accepted: v is chosen
```

The safety invariant: **once a value is chosen, every higher-numbered proposal that completes carries the same value.** Phase 1 makes a new proposer adopt the highest accepted value reported by a majority, and that majority overlaps the majority that chose the value.

**A worked case.** Three acceptors, two rival proposers. P1 completes phase 1 with number 1 and sends `Accept(1, "red")`, but only A1 receives it before P1 stalls. "Red" is on one acceptor of three, so it is not chosen. Now P2 starts with number 2. What happens depends on which majority answers:

| P2 hears from | Promises report | P2 must propose | Outcome |
|---|---|---|---|
| A1 and A2 | A1: `(1, red)`; A2: nothing | red | Red is chosen, although P2 wanted blue |
| A2 and A3 | nothing | anything; it picks blue | Blue is chosen. P1's late `Accept(1, red)` is refused by A2 and A3, which promised 2 |

In the first row P2 cannot tell whether red had already been chosen, since A3 may have accepted it too, so it has to assume the worst. Proposers in Paxos often finish somebody else's proposal.

### Multi-Paxos

Basic Paxos agrees on *one* value. A replicated state machine needs agreement on an unbounded *log* of commands. Running a separate two-phase instance for each log slot is slow. Competing proposers can also **livelock**: each keeps raising its proposal number above the other's, so neither ever finishes phase 2. This is the liveness gap FLP predicts, showing up in practice.

**Multi-Paxos** addresses both problems. It elects a stable **leader** (a distinguished proposer), which runs phase 1 once for all future slots and then commits each new command with a single phase-2 round trip. Google's Chubby and Spanner use this form. Raft has the same structure, described more concretely.

## Raft

{% include lab.html id="raft" title="A five-server Raft cluster" caption="Press Cut off the leader, then Client write a few times: the old leader still accepts entries but can never commit them, while the other three servers elect a leader and carry on. Press Heal and watch the stranded entries get overwritten. Click single servers to build other partitions, or switch to crashing them; three crashes stop the cluster without losing anything committed. The grey ring round a server is its election timer." %}

Raft (Ongaro and Ousterhout, 2014) was designed to be *understandable* while giving the same guarantees as Multi-Paxos. It splits consensus into **leader election**, **log replication**, and **safety**. etcd (and therefore Kubernetes), Consul, CockroachDB, TiKV, YugabyteDB, and Kafka's KRaft metadata quorum all use Raft or a close variant.

Every node is a follower, a candidate, or the leader. Time is divided into **terms**, increasing integers that act as a logical clock. Each term starts with an election and has at most one leader. A node that sees a higher term immediately adopts it and becomes a follower.

```mermaid
stateDiagram-v2
    [*] --> Follower
    Follower --> Candidate: no heartbeat<br/>in time
    Candidate --> Leader: votes from<br/>a majority
    Candidate --> Follower: sees leader<br/>or higher term
    note right of Candidate
        split vote: times out,
        starts a new term
    end note
    Leader --> Follower: sees higher term
```

### Leader Election

- Each follower has a randomized **election timeout**. The paper suggests 150–300 ms; etcd defaults to a 100 ms heartbeat and a 1000 ms election timeout. The leader's periodic `AppendEntries` heartbeats reset the timeout.
- When the timeout fires, the follower increments its term, becomes a **candidate**, votes for itself, and sends `RequestVote` to every peer.
- A node grants at most one vote per term. It votes only for a candidate whose log is **at least as up-to-date** as its own: a higher last term, or the same last term and an equal or longer log. A candidate with votes from a majority becomes leader.
- **Split votes** are resolved by the randomized timeouts: in the next round one node almost always times out first.

The receiving side of `RequestVote` is where the safety rules are enforced:

```python
def handle_request_vote(self, term, candidate_id, last_log_index, last_log_term):
    if term > self.current_term:              # newer term: step down, forget old vote
        self.current_term, self.voted_for, self.state = term, None, "follower"
        self.persist()                        # the new term must survive a crash too
    if term < self.current_term:
        return self.current_term, False       # stale candidate

    my_last_term = self.log[-1].term if self.log else 0
    my_last_index = len(self.log)
    log_ok = (last_log_term > my_last_term or
              (last_log_term == my_last_term and last_log_index >= my_last_index))

    if self.voted_for in (None, candidate_id) and log_ok:
        self.voted_for = candidate_id
        self.persist()                        # the vote must hit disk before replying
        self.reset_election_timer()
        return self.current_term, True
    return self.current_term, False

def is_majority(votes, cluster_size):
    return votes >= cluster_size // 2 + 1     # cluster_size counts the candidate itself
```

### Log Replication

The leader is the only entry point for commands:

1. The leader appends the command to its log with the current term and the next index.
2. It sends `AppendEntries(term, prevLogIndex, prevLogTerm, entries, leaderCommit)` to each follower.
3. A follower accepts only if its log contains an entry at `prevLogIndex` with term `prevLogTerm`. This consistency check enforces the **Log Matching Property**. If the check fails, the leader moves `prevLogIndex` back until the logs agree, then overwrites the follower's divergent tail.
4. When the entry is stored on a **majority**, it is **committed**. The leader applies it and replies to the client. Followers learn the new commit index from later `AppendEntries` messages.

```mermaid
sequenceDiagram
    participant C as Client
    participant L as Leader
    participant F1 as Follower 1
    participant F2 as Follower 2
    C->>L: command x=3
    L->>L: append (term, x=3), fsync
    par replicate
        L->>F1: AppendEntries(x=3)
        L->>F2: AppendEntries(x=3)
    end
    F1-->>L: ok (fsynced)
    Note over L: 2 of 3 stored: committed
    L->>L: apply x=3
    L-->>C: success
    F2-->>L: ok (late, still fine)
    L->>F1: next AppendEntries carries leaderCommit
    L->>F2: next AppendEntries carries leaderCommit
```

Log Matching gives an inductive guarantee: if two logs have an entry with the same index and term, they are identical up to that index. A follower therefore only needs to check a single `(index, term)` pair.

### Safety

| Rule | Statement | Why it matters |
|------|-----------|----------------|
| **Election restriction** | Only a candidate whose log is at least as up-to-date as a majority's can win | Committed entries are on a majority, the voters are a majority, and the two overlap, so a new leader already has every committed entry |
| **Leader append-only** | A leader never overwrites or deletes its own entries | Divergence is always repaired on followers, never on the leader |
| **Current-term commit rule** | A leader counts replicas only for entries **from its own term**. Earlier entries commit indirectly when a current-term entry above them commits. | Closes the case (Figure 8 in the paper) where an old entry stored on a majority could still be overwritten by a later leader. New leaders therefore commit a no-op entry at once. |

The third rule is the subtle one. Without it, a majority would not be enough:

<figure class="fig fig--wide">
<svg viewBox="0 0 760 300" role="img" aria-label="Five snapshots of the logs of five servers, from Figure 8 of the Raft paper.">
  <text class="th" x="82" y="20" text-anchor="middle">(a)</text>
  <text class="t2" x="82" y="40" text-anchor="middle">S1 leads term 2</text>
  <text class="t2" x="50" y="62" text-anchor="middle">1</text>
  <text class="t2" x="84" y="62" text-anchor="middle">2</text>
  <text class="t2" x="118" y="62" text-anchor="middle">3</text>
  <text class="th" x="6" y="91">S1</text>
  <rect class="hot" x="29" y="67" width="108" height="36" rx="5"/>
  <rect class="w8" x="36" y="71" width="28" height="28" rx="3"/>
  <text x="50" y="90" text-anchor="middle">1</text>
  <rect class="w1" x="70" y="71" width="28" height="28" rx="3"/>
  <text x="84" y="90" text-anchor="middle">2</text>
  <text class="th" x="6" y="129">S2</text>
  <rect class="w8" x="36" y="109" width="28" height="28" rx="3"/>
  <text x="50" y="128" text-anchor="middle">1</text>
  <rect class="w1" x="70" y="109" width="28" height="28" rx="3"/>
  <text x="84" y="128" text-anchor="middle">2</text>
  <text class="th" x="6" y="167">S3</text>
  <rect class="w8" x="36" y="147" width="28" height="28" rx="3"/>
  <text x="50" y="166" text-anchor="middle">1</text>
  <text class="th" x="6" y="205">S4</text>
  <rect class="w8" x="36" y="185" width="28" height="28" rx="3"/>
  <text x="50" y="204" text-anchor="middle">1</text>
  <text class="th" x="6" y="243">S5</text>
  <rect class="w8" x="36" y="223" width="28" height="28" rx="3"/>
  <text x="50" y="242" text-anchor="middle">1</text>
  <text class="th" x="229" y="20" text-anchor="middle">(b)</text>
  <text class="t2" x="229" y="40" text-anchor="middle">S5 leads term 3</text>
  <text class="t2" x="197" y="62" text-anchor="middle">1</text>
  <text class="t2" x="231" y="62" text-anchor="middle">2</text>
  <text class="t2" x="265" y="62" text-anchor="middle">3</text>
  <rect class="w8" x="183" y="71" width="28" height="28" rx="3"/>
  <text x="197" y="90" text-anchor="middle">1</text>
  <rect class="w1" x="217" y="71" width="28" height="28" rx="3"/>
  <text x="231" y="90" text-anchor="middle">2</text>
  <rect class="w8" x="183" y="109" width="28" height="28" rx="3"/>
  <text x="197" y="128" text-anchor="middle">1</text>
  <rect class="w1" x="217" y="109" width="28" height="28" rx="3"/>
  <text x="231" y="128" text-anchor="middle">2</text>
  <rect class="w8" x="183" y="147" width="28" height="28" rx="3"/>
  <text x="197" y="166" text-anchor="middle">1</text>
  <rect class="w8" x="183" y="185" width="28" height="28" rx="3"/>
  <text x="197" y="204" text-anchor="middle">1</text>
  <rect class="hot" x="176" y="219" width="108" height="36" rx="5"/>
  <rect class="w8" x="183" y="223" width="28" height="28" rx="3"/>
  <text x="197" y="242" text-anchor="middle">1</text>
  <rect class="w2" x="217" y="223" width="28" height="28" rx="3"/>
  <text x="231" y="242" text-anchor="middle">3</text>
  <text class="th" x="376" y="20" text-anchor="middle">(c)</text>
  <text class="t2" x="376" y="40" text-anchor="middle">S1 leads term 4</text>
  <text class="t2" x="344" y="62" text-anchor="middle">1</text>
  <text class="t2" x="378" y="62" text-anchor="middle">2</text>
  <text class="t2" x="412" y="62" text-anchor="middle">3</text>
  <rect class="hot" x="323" y="67" width="108" height="36" rx="5"/>
  <rect class="w8" x="330" y="71" width="28" height="28" rx="3"/>
  <text x="344" y="90" text-anchor="middle">1</text>
  <rect class="w1" x="364" y="71" width="28" height="28" rx="3"/>
  <text x="378" y="90" text-anchor="middle">2</text>
  <rect class="w3" x="398" y="71" width="28" height="28" rx="3"/>
  <text x="412" y="90" text-anchor="middle">4</text>
  <rect class="w8" x="330" y="109" width="28" height="28" rx="3"/>
  <text x="344" y="128" text-anchor="middle">1</text>
  <rect class="w1" x="364" y="109" width="28" height="28" rx="3"/>
  <text x="378" y="128" text-anchor="middle">2</text>
  <rect class="w8" x="330" y="147" width="28" height="28" rx="3"/>
  <text x="344" y="166" text-anchor="middle">1</text>
  <rect class="w1" x="364" y="147" width="28" height="28" rx="3"/>
  <text x="378" y="166" text-anchor="middle">2</text>
  <rect class="w8" x="330" y="185" width="28" height="28" rx="3"/>
  <text x="344" y="204" text-anchor="middle">1</text>
  <rect class="w8" x="330" y="223" width="28" height="28" rx="3"/>
  <text x="344" y="242" text-anchor="middle">1</text>
  <rect class="w2" x="364" y="223" width="28" height="28" rx="3"/>
  <text x="378" y="242" text-anchor="middle">3</text>
  <text class="th" x="523" y="20" text-anchor="middle">(d)</text>
  <text class="t2" x="523" y="40" text-anchor="middle">S5 leads term 5</text>
  <text class="t2" x="491" y="62" text-anchor="middle">1</text>
  <text class="t2" x="525" y="62" text-anchor="middle">2</text>
  <text class="t2" x="559" y="62" text-anchor="middle">3</text>
  <rect class="w8" x="477" y="71" width="28" height="28" rx="3"/>
  <text x="491" y="90" text-anchor="middle">1</text>
  <rect class="w2" x="511" y="71" width="28" height="28" rx="3"/>
  <text x="525" y="90" text-anchor="middle">3</text>
  <rect class="w8" x="477" y="109" width="28" height="28" rx="3"/>
  <text x="491" y="128" text-anchor="middle">1</text>
  <rect class="w2" x="511" y="109" width="28" height="28" rx="3"/>
  <text x="525" y="128" text-anchor="middle">3</text>
  <rect class="w8" x="477" y="147" width="28" height="28" rx="3"/>
  <text x="491" y="166" text-anchor="middle">1</text>
  <rect class="w2" x="511" y="147" width="28" height="28" rx="3"/>
  <text x="525" y="166" text-anchor="middle">3</text>
  <rect class="w8" x="477" y="185" width="28" height="28" rx="3"/>
  <text x="491" y="204" text-anchor="middle">1</text>
  <rect class="w2" x="511" y="185" width="28" height="28" rx="3"/>
  <text x="525" y="204" text-anchor="middle">3</text>
  <rect class="hot" x="470" y="219" width="108" height="36" rx="5"/>
  <rect class="w8" x="477" y="223" width="28" height="28" rx="3"/>
  <text x="491" y="242" text-anchor="middle">1</text>
  <rect class="w2" x="511" y="223" width="28" height="28" rx="3"/>
  <text x="525" y="242" text-anchor="middle">3</text>
  <text class="t2" x="523" y="284" text-anchor="middle">entry 2 overwritten</text>
  <text class="th" x="670" y="20" text-anchor="middle">(e)</text>
  <text class="t2" x="670" y="40" text-anchor="middle">instead of d</text>
  <text class="t2" x="638" y="62" text-anchor="middle">1</text>
  <text class="t2" x="672" y="62" text-anchor="middle">2</text>
  <text class="t2" x="706" y="62" text-anchor="middle">3</text>
  <rect class="hot" x="617" y="67" width="108" height="36" rx="5"/>
  <rect class="w8" x="624" y="71" width="28" height="28" rx="3"/>
  <text x="638" y="90" text-anchor="middle">1</text>
  <rect class="w1" x="658" y="71" width="28" height="28" rx="3"/>
  <text x="672" y="90" text-anchor="middle">2</text>
  <rect class="w3" x="692" y="71" width="28" height="28" rx="3"/>
  <text x="706" y="90" text-anchor="middle">4</text>
  <rect class="w8" x="624" y="109" width="28" height="28" rx="3"/>
  <text x="638" y="128" text-anchor="middle">1</text>
  <rect class="w1" x="658" y="109" width="28" height="28" rx="3"/>
  <text x="672" y="128" text-anchor="middle">2</text>
  <rect class="w3" x="692" y="109" width="28" height="28" rx="3"/>
  <text x="706" y="128" text-anchor="middle">4</text>
  <rect class="w8" x="624" y="147" width="28" height="28" rx="3"/>
  <text x="638" y="166" text-anchor="middle">1</text>
  <rect class="w1" x="658" y="147" width="28" height="28" rx="3"/>
  <text x="672" y="166" text-anchor="middle">2</text>
  <rect class="w3" x="692" y="147" width="28" height="28" rx="3"/>
  <text x="706" y="166" text-anchor="middle">4</text>
  <rect class="w8" x="624" y="185" width="28" height="28" rx="3"/>
  <text x="638" y="204" text-anchor="middle">1</text>
  <rect class="w8" x="624" y="223" width="28" height="28" rx="3"/>
  <text x="638" y="242" text-anchor="middle">1</text>
  <rect class="w2" x="658" y="223" width="28" height="28" rx="3"/>
  <text x="672" y="242" text-anchor="middle">3</text>
  <text class="t2" x="670" y="284" text-anchor="middle">S5 can no longer win</text>
</svg>
<figcaption>After Figure 8 of the Raft paper. Numbers in boxes are terms; the outlined row is the leader. In (c) the term-2 entry is on three of five servers, a majority, yet S5 can still win an election, because its last entry has a higher term, and erase it (d). Once a term-4 entry is on a majority (e), S5 loses every election, so everything below that entry is safe too.</figcaption>
</figure>

Together these rules give **State Machine Safety**: if any node has applied an entry at some index, no node will ever apply a different entry at that index.

### Linearizable Reads

A leader cannot simply answer reads from local state, because it may have been deposed without knowing it. Serving local reads could return stale data. The options:

| Technique | How | Cost |
|-----------|-----|------|
| **Log read** | Append the read to the log like a write | A full replication round and a disk write |
| **ReadIndex** | Record the commit index (once an entry of the current term has committed), confirm leadership with one heartbeat round to a majority, wait until that index is applied, then read locally | One network round trip, no disk write. etcd's default. |
| **Lease read** | The leader assumes that no rival can be elected until its lease expires, so it reads locally with no network round | No extra round, but **depends on bounded clock drift** |
| **Follower read** | A follower asks the leader for the current ReadIndex, waits to catch up, then serves the read | Spreads read load across followers |

### Operational Refinements

- **PreVote.** Before incrementing its term, a would-be candidate asks whether it *could* win. This stops a node that has been partitioned away, and has been raising its term in isolation, from disrupting a healthy leader when it rejoins.
- **CheckQuorum.** A leader that has not heard from a majority within an election timeout steps down, so a leader on the minority side of a partition stops acting as leader.
- **Membership changes.** The paper's **joint consensus** moves through a configuration that requires majorities of *both* the old and new member sets, so two disjoint majorities cannot exist during the change. Ongaro's dissertation adds a simpler method: change **one server at a time**, since any majorities of two configurations that differ by one node overlap. As published, this had a bug when leadership changes in the middle, which Ongaro [reported in 2015](https://groups.google.com/g/raft-dev/c/t4xj6dJTP6E) with a fix: a leader must commit an entry of its own term before it appends a configuration change. etcd adds **learners**, non-voting members that catch up before being promoted.
- **Snapshots.** Nodes periodically snapshot the state machine and discard the log prefix it covers. A follower that falls behind the snapshot is caught up with `InstallSnapshot`.

## Beyond a Single Leader

A single stable leader is simple, but the leader is a throughput bottleneck, and in a geo-distributed cluster clients far from it pay extra round trips.

| Approach | Idea | Examples |
|----------|------|----------|
| **Sharded consensus** | Split the keyspace into ranges, each with its own Raft or Paxos group and its own leader, spread across nodes | Spanner, CockroachDB, TiKV, YugabyteDB |
| **Leaderless / multi-leader Paxos** | Any replica can lead a command. Commands that don't conflict commit in one round trip. | EPaxos (2013), Accord (Cassandra 6, not yet generally available in December 2026) |
| **Flexible quorums** | Smaller replication quorums, larger election quorums | Flexible Paxos |
| **Consensus for metadata only** | Replicate data with a simpler primary-backup protocol, and use consensus only to choose the primary and configuration | Kafka (KRaft controller quorum), FoundationDB, many storage systems |

## Byzantine Fault Tolerance

Paxos and Raft assume **crash faults**: a node may stop or fall behind, but it never lies. **Byzantine** faults cover everything else. A node may send conflicting messages to different peers, forge values, or collude with others, whether because of a bug, corrupted hardware, or an attacker. This is the fault model for permissionless blockchains, multi-organization consortia, and some safety-critical avionics.

### The 3f + 1 Bound

Lamport, Shostak and Pease (1982) showed that with unauthenticated ("oral") messages, tolerating $f$ Byzantine nodes requires

$$
N \ge 3f + 1
$$

The same bound applies to any consensus protocol under **partial synchrony**, even when messages are signed (Dwork, Lynch and Stockmeyer, 1988). Only in fully synchronous models can signatures do better: the Dolev–Strong protocol tolerates any $f < N$, at the cost of $f + 1$ rounds.

The reason is quorum overlap again. With $N = 3f + 1$, the protocol can wait for only $N - f = 2f + 1$ replies, because $f$ nodes may never answer. Two quorums of size $2f + 1$ overlap in at least

$$
2(2f + 1) - (3f + 1) = f + 1
$$

nodes, so at least one node in the overlap is honest. Crash tolerance needs only one overlapping node. Byzantine tolerance needs $f$ more, because faulty nodes can vote on both sides. The [proof is on the theory page](../advanced/distributed-systems-theory/#byzantine-fault-tolerance).

### PBFT

**Practical Byzantine Fault Tolerance** (Castro and Liskov, 1999) was the first BFT protocol fast enough for real use. It runs with $N = 3f + 1$ replicas under partial synchrony and uses MACs or signatures to authenticate messages. One replica is the **primary** and the others are **backups**. Each request goes through three phases:

<figure class="fig fig--wide">
<svg viewBox="0 0 760 300" role="img" aria-label="Message pattern of PBFT with four replicas: request, pre-prepare, prepare, commit and reply.">
  <text x="6" y="55">Client</text>
  <path class="edge" d="M88 50L740 50"/>
  <text x="6" y="105">Primary</text>
  <path class="edge" d="M88 100L740 100"/>
  <text x="6" y="155">Backup 1</text>
  <path class="edge" d="M88 150L740 150"/>
  <text x="6" y="205">Backup 2</text>
  <path class="edge" d="M88 200L740 200"/>
  <text x="6" y="255">Backup 3</text>
  <path class="edge dash" d="M88 250L740 250"/>
  <text class="th" x="150" y="24" text-anchor="middle">request</text>
  <path class="grid" d="M200 34L200 262"/>
  <text class="th" x="260" y="24" text-anchor="middle">pre-prepare</text>
  <path class="grid" d="M320 34L320 262"/>
  <text class="th" x="390" y="24" text-anchor="middle">prepare</text>
  <path class="grid" d="M460 34L460 262"/>
  <text class="th" x="530" y="24" text-anchor="middle">commit</text>
  <path class="grid" d="M600 34L600 262"/>
  <text class="th" x="665" y="24" text-anchor="middle">reply</text>
  <path class="grid" d="M730 34L730 262"/>
  <path class="s1" d="M100 50L189.056 97.3702"/>
  <path class="f1" d="M194.0 100.0L189.1 93.7L186.0 99.4Z"/>
  <path class="s1" d="M204 100L306.918 147.647"/>
  <path class="f1" d="M312.0 150.0L306.7 144.0L304.0 149.9Z"/>
  <path class="s1" d="M204 100L307.891 196.195"/>
  <path class="f1" d="M312.0 200.0L308.9 192.6L304.4 197.4Z"/>
  <path class="s1" d="M204 100L308.728 245.455"/>
  <path class="f1" d="M312.0 250.0L310.4 242.2L305.1 246.0Z"/>
  <path class="s3" d="M324 150L442.806 102.094"/>
  <path class="f3" d="M448.0 100.0L440.0 99.7L442.4 105.8Z"/>
  <path class="s3" d="M324 150L442.806 197.906"/>
  <path class="f3" d="M448.0 200.0L442.4 194.2L440.0 200.3Z"/>
  <path class="s3" d="M324 150L443.641 246.485"/>
  <path class="f3" d="M448.0 250.0L444.4 242.9L440.3 248.0Z"/>
  <path class="s3" d="M324 200L443.641 103.515"/>
  <path class="f3" d="M448.0 100.0L440.3 102.0L444.4 107.1Z"/>
  <path class="s3" d="M324 200L442.806 152.094"/>
  <path class="f3" d="M448.0 150.0L440.0 149.7L442.4 155.8Z"/>
  <path class="s3" d="M324 200L442.806 247.906"/>
  <path class="f3" d="M448.0 250.0L442.4 244.2L440.0 250.3Z"/>
  <path class="s5" d="M464 100L582.806 147.906"/>
  <path class="f5" d="M588.0 150.0L582.4 144.2L580.0 150.3Z"/>
  <path class="s5" d="M464 100L583.641 196.485"/>
  <path class="f5" d="M588.0 200.0L584.4 192.9L580.3 198.0Z"/>
  <path class="s5" d="M464 100L584.432 245.684"/>
  <path class="f5" d="M588.0 250.0L585.9 242.3L580.8 246.4Z"/>
  <path class="s5" d="M464 150L582.806 102.094"/>
  <path class="f5" d="M588.0 100.0L580.0 99.7L582.4 105.8Z"/>
  <path class="s5" d="M464 150L582.806 197.906"/>
  <path class="f5" d="M588.0 200.0L582.4 194.2L580.0 200.3Z"/>
  <path class="s5" d="M464 150L583.641 246.485"/>
  <path class="f5" d="M588.0 250.0L584.4 242.9L580.3 248.0Z"/>
  <path class="s5" d="M464 200L583.641 103.515"/>
  <path class="f5" d="M588.0 100.0L580.3 102.0L584.4 107.1Z"/>
  <path class="s5" d="M464 200L582.806 152.094"/>
  <path class="f5" d="M588.0 150.0L580.0 149.7L582.4 155.8Z"/>
  <path class="s5" d="M464 200L582.806 247.906"/>
  <path class="f5" d="M588.0 250.0L582.4 244.2L580.0 250.3Z"/>
  <path class="s1" d="M604 100L718.831 52.1538"/>
  <path class="f1" d="M724.0 50.0L716.0 49.8L718.5 55.8Z"/>
  <path class="s1" d="M604 150L719.698 53.585"/>
  <path class="f1" d="M724.0 50.0L716.3 52.2L720.5 57.2Z"/>
  <path class="s1" d="M604 200L720.502 54.3729"/>
  <path class="f1" d="M724.0 50.0L716.9 53.7L722.0 57.7Z"/>
  <path class="s2" d="M104 244L116 256M104 256L116 244"/>
  <text class="t2" x="124" y="270">faulty: sends nothing</text>
</svg>
<figcaption>PBFT with <em>N</em> = 4 and <em>f</em> = 1. Backup 3 says nothing and the other three still form a quorum of 2<em>f</em> + 1 in every phase. The prepare and commit phases are all-to-all, which is why message count grows as <em>N</em>².</figcaption>
</figure>

1. **Pre-prepare.** The primary assigns the request a sequence number in the current view `v` and broadcasts `pre-prepare` with the request digest `d`.
2. **Prepare.** Each backup that accepts the pre-prepare broadcasts `prepare`. A replica with the pre-prepare and $2f$ matching prepares from other replicas is **prepared**. A quorum of $2f + 1$ replicas has endorsed this order in this view, so no conflicting order can be prepared.
3. **Commit.** Each prepared replica broadcasts `commit`. With $2f + 1$ matching commits, a replica executes the request and replies.

The client waits for **$f + 1$ matching replies**. At most $f$ replicas are faulty, so at least one of those replies is from an honest replica.

If the primary is faulty (it equivocates or stalls), backups time out and start a **view change** to the next primary. The view change carries proof of every prepared request, so committed history survives.

### Modern BFT

PBFT's all-to-all phases cost $O(N^2)$ messages per decision, and its view change is more expensive still. That limits it to a few dozen replicas. Later protocols keep the $3f + 1$ bound and the quorum logic but change how messages flow:

| Protocol | Key idea | Deployed in |
|----------|----------|-------------|
| **Tendermint / CometBFT** | Round-based BFT with a rotating proposer and gossip dissemination | Cosmos-ecosystem chains |
| **HotStuff** (Yin et al., 2019) | Leader gathers votes into threshold or aggregated signatures. Linear communication, including view change. Pipelined phases. | Diem (discontinued), and descendants in Aptos and others |
| **DAG-based BFT** (Narwhal/Bullshark, Mysticeti) | Separate data dissemination (a DAG of certified or uncertified blocks) from ordering. The order is read off the DAG with no extra messages. | Sui (Mysticeti on mainnet since 2024, v2 announced in late 2025) |

### When to Pay for BFT

Byzantine tolerance is expensive: more replicas, more messages, and cryptographic signing on the critical path. Use it only when a node really cannot be trusted to fail cleanly, as in permissionless blockchains, consortia of mutually distrustful organizations, or systems where one corrupted component must not be able to drive the others to a wrong decision. Within a single operator's data center, crash-tolerant Raft or Paxos plus end-to-end checksums is almost always the better choice.

## Consensus in Production (2026)

| System | Protocol | Notes |
|--------|----------|-------|
| **etcd** (Kubernetes control plane) | Raft | v3.7 (July 2026) streams large range reads and no longer needs the legacy v2 store to start. Linearizable reads use ReadIndex. |
| **Apache Kafka** | KRaft (Raft variant) | ZooKeeper mode was removed in Kafka 4.0 (March 2025). Metadata lives in a Raft-replicated log on controller nodes. |
| **ZooKeeper** | ZAB (atomic broadcast, Paxos-like) | Still widely used (HBase, older Hadoop stacks, Solr). |
| **Consul, Nomad, Vault** | Raft (`hashicorp/raft`) | Consul and Nomad also use SWIM gossip (Serf/memberlist) for membership (see [Failure Detection](failure-detection.html#swim)). |
| **Spanner** | Multi-Paxos per split | TrueTime commit-wait gives external consistency. |
| **CockroachDB, TiKV, YugabyteDB** | Raft per range or tablet | Thousands of Raft groups per node, with batched heartbeats. |
| **Apache Cassandra** | Paxos (LWT); Accord and Transactional Cluster Metadata in 6.0 | Cassandra 6.0 had published alpha builds but no general release as of December 2026. It moves cluster metadata from gossip to a linearized log. |

## Choosing the Right Tool

```mermaid
flowchart TD
    Q1{"Can nodes lie<br/>(untrusted operators)?"} -->|yes| BFT["BFT: CometBFT, HotStuff family,<br/>DAG-based; N >= 3f+1"]
    Q1 -->|no| Q2{"Need one real-time-ordered truth<br/>(locks, leader, uniqueness, SQL)?"}
    Q2 -->|yes| Q3{"Data size / write rate"}
    Q3 -->|"small metadata"| Coord["Coordination store<br/>etcd, ZooKeeper, Consul"]
    Q3 -->|"large, sharded"| Sharded["Raft/Paxos per shard<br/>Spanner, CockroachDB, TiKV"]
    Q2 -->|no| Q4{"Concurrent offline or<br/>multi-region writes?"}
    Q4 -->|yes| CRDT["CRDTs, causal consistency"]
    Q4 -->|no| Tunable["Tunable quorums<br/>Cassandra, ScyllaDB"]
```

## See also

- [Failure Detection & Gossip](failure-detection.html): the timeouts and membership views that liveness relies on
- [Replication Strategies](replication-strategies.html): what to build on these primitives, and what to build without them
- [Testing Distributed Systems](testing-distributed-systems.html): checking consistency claims, Jepsen style
- [Distributed Systems Theory](../advanced/distributed-systems-theory/): proofs of FLP, CAP and the Byzantine bound, and TLA+

### References

- Lamport, Shostak, Pease, *The Byzantine Generals Problem* (1982)
- Fischer, Lynch, Paterson, *Impossibility of Distributed Consensus with One Faulty Process* (1985)
- Dwork, Lynch, Stockmeyer, *Consensus in the Presence of Partial Synchrony* (1988)
- Chandra, Hadzilacos, Toueg, *The Weakest Failure Detector for Solving Consensus* (1996)
- Lamport, *The Part-Time Parliament* (1998) and *Paxos Made Simple* (2001)
- Castro, Liskov, *Practical Byzantine Fault Tolerance* (1999)
- Gilbert, Lynch, *Brewer's Conjecture and the Feasibility of Consistent, Available, Partition-Tolerant Web Services* (2002)
- Abadi, *Consistency Tradeoffs in Modern Distributed Database System Design* (2012)
- Ongaro, Ousterhout, *In Search of an Understandable Consensus Algorithm* (2014); Ongaro, *Consensus: Bridging Theory and Practice* (PhD thesis, 2014)
- Howard, Malkhi, Spiegelman, *Flexible Paxos: Quorum Intersection Revisited* (2016)
- Yin et al., *HotStuff: BFT Consensus with Linearity and Responsiveness* (2019)
