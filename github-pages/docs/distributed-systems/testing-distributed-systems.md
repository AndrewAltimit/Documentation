---
layout: docs
title: "Distributed Systems: Testing & Chaos Engineering"
description: "Finding bugs that need a partition, a crash or a rare interleaving: fault injection, simulation, Jepsen-style checking and load tests."
permalink: /docs/distributed-systems/testing-distributed-systems.html
---

The bugs that matter in distributed systems live in the interleavings of concurrent operations, in the seconds during a network partition, and in the recovery path after a crash. Ordinary unit and integration tests rarely reach any of those states. This page covers the techniques that do, which class of bug each one finds, and what it misses.

Four principles run through all of them:

- **Test the failure path.** Most serious outages are bugs in recovery code. Recovery code that never runs in a test rots.
- **Make nondeterminism reproducible.** A concurrency bug that cannot be replayed cannot be fixed with confidence. Seeded schedulers turn "flaky once a week" into "fails every time on seed 42."
- **Check properties, not examples.** Asserting that one specific history is correct does not scale; asserting that *every* history is linearizable covers the whole space of interleavings.
- **Test at saturation.** Queues, retry storms, and timeout cascades appear only under load. Correctness at low load says nothing about behavior at peak.

## Why Distributed Testing Is Different

A single-process program has one timeline. A distributed system has *N* timelines that interact only through messages whose relative order you do not control. The number of schedules explodes: three nodes that each execute 5 steps can interleave in $15!/(5!)^3 = 756{,}756$ ways, and with 10 steps each in more than $5 \times 10^{12}$. That is before any message is lost or any node crashes. The interesting states are also the rare ones: the partition that strands a leader, the reply that arrives after its timeout fired, the crash between an `fsync` and the acknowledgement to the client.

Three properties make this its own discipline:

| Property | What it means for testing |
|----------|---------------------------|
| **Partial failure** | Components fail independently, and the survivors often cannot tell which part failed. The hard cases are "half is down and the other half disagrees about which half," the regime of the [Two Generals and FLP results](../advanced/distributed-systems-theory/). |
| **No global clock** | Events on different nodes have no inherent total order. Bugs hide in the gap between physical time and the happens-before order the code assumes. |
| **Nondeterministic scheduling** | Network delay, GC pauses, and thread scheduling reorder events on every run, so the same code can pass a thousand times and fail on run 1,001. |

The techniques below attack the problem from two directions. **Fault injection and chaos engineering** raise the probability of reaching a bad state by perturbing a *real* system. **Property-based testing, simulation, and model checking** control the schedule so the state space can be searched systematically and failures replayed exactly. They complement each other: chaos finds failure modes nobody modeled; simulation finds bugs in the modes you did model but implemented wrong.

```mermaid
flowchart TD
    Q["What are you trying to find?"] --> D{"Design flaw or<br/>implementation bug?"}
    D -- "design flaw" --> MC["Model checking<br/>TLA+, P"]
    D -- "implementation bug" --> R{"Real deployment or<br/>controlled harness?"}
    R -- "real infra" --> Chaos["Chaos engineering<br/>fault injection"]
    R -- "controlled harness" --> S{"Need exact replay<br/>of schedules?"}
    S -- yes --> DST["Deterministic simulation<br/>seeded scheduler, virtual clock"]
    S -- "no, input space" --> PBT["Property-based testing<br/>generated inputs + invariants"]
    Chaos -. "check the recorded history" .-> J["Jepsen-style checkers<br/>Knossos, Elle, Porcupine"]
    DST -. "same checkers" .-> J
    Q --> L["Load and stress testing<br/>behavior at saturation"]
```

## Chaos Engineering

Chaos engineering is the practice of running controlled failure experiments against a system to confirm that it tolerates the failures it is believed to tolerate. Netflix's Chaos Monkey, which terminated random production instances, popularized the idea; the [Principles of Chaos Engineering](https://principlesofchaos.org/) formalized it. The premise is empirical: retries, timeouts, and failover are not known to work until they have been observed working under a real fault.

### The Experiment Loop

A chaos experiment is a hypothesis test, not random breakage.

```mermaid
flowchart LR
    A["Define steady state<br/>(business metric)"] --> B["Hypothesize<br/>'steady state holds if X fails'"]
    B --> C["Inject fault<br/>smallest blast radius"]
    C --> D{"Guardrail<br/>breached?"}
    D -- yes --> E["Abort and roll back<br/>automatically"]
    D -- no --> F["Measure steady state"]
    E --> G["Learn: fix weakness,<br/>widen or repeat"]
    F --> G
    G --> B
```

1. **Define steady state.** Choose a measurable, user-relevant signal, such as checkout success rate, p99 latency, or replication lag. Host metrics like CPU are poor choices because they do not say whether users are affected.
2. **Hypothesize.** "If one replica of the order service is killed, checkout success stays above 99.9%."
3. **Inject the fault** at the smallest scope that tests the hypothesis: one instance, one availability zone, one dependency, a small traffic fraction.
4. **Measure** the steady-state signal against a control group or baseline.
5. **Learn.** If steady state held, you have evidence (not proof) of resilience. If it broke, you found a weakness before an outage did.

The discipline is in the controls: a bounded blast radius, **stop conditions** that abort automatically when a guardrail metric crosses a threshold, and teardown that runs even if the harness crashes. Mature programs run experiments in production, because staging rarely has production's traffic shape, data volume, or dependency behavior.

### Fault Taxonomy

Real systems fail in more ways than "the process died." A useful program exercises every layer:

| Layer | Faults to inject | What it validates |
|-------|------------------|-------------------|
| **Process** | kill, OOM, long GC or `SIGSTOP` pause, slow start | Restart logic, health checks, leader re-election, lease expiry |
| **Network** | latency, jitter, loss, reordering, full and asymmetric partitions, DNS failure | Timeouts, retries, partition handling, the CP/AP choice |
| **Storage** | `fsync` errors, disk full, torn or lost writes, slow I/O | Durability claims, write-ahead-log recovery, error propagation |
| **Resource** | CPU saturation, memory pressure, file-descriptor or connection-pool exhaustion | Backpressure, load shedding, graceful degradation |
| **Dependency** | downstream 5xx, slow responses, throttling, expired certificates | Circuit breakers, fallbacks, bulkheads |
| **Clock** | skew, jumps backward, drift between nodes | Time-based leases, token expiry, timestamp ordering |
| **Infrastructure** | availability-zone or region loss, control-plane outage | Multi-AZ failover, static stability, runbooks |

Two faults deserve special attention. The **asymmetric partition**, where A can reach B but B's replies are dropped, breaks the assumption that reachability is symmetric; naive leader election can end up with two leaders. The **process pause** (a stop-the-world GC, a VM migration, `SIGSTOP`) is worse than a crash because the paused node resumes believing it still holds its lease or leadership. Both are covered in [Failure Detection](failure-detection.html) and [Resilience Patterns](resilience-patterns.html).

### Game Days

A **game day** is a scheduled, supervised exercise in which a team injects a large fault, such as losing an entire availability zone, and rehearses the response live. It tests the system and also the people around it: alerting, dashboards, runbooks, escalation paths, and the time to detect and mitigate. Blast radius is limited by scope (one zone, not all), by traffic fraction, and by automated abort conditions.

### Chaos Tooling

| Tool | Layer | Notes |
|------|-------|-------|
| **AWS Fault Injection Service (FIS)** | AWS resources | Managed experiments with CloudWatch-alarm stop conditions and a scenario library (AZ power interruption, AZ application slowdown, cross-Region connectivity disruption). |
| **Azure Chaos Studio** | Azure resources | Service-direct and agent-based faults. Application-level workspaces with ready-made outage scenarios entered public preview in 2026. |
| **Chaos Mesh** | Kubernetes | CNCF project; experiments as custom resources (`PodChaos`, `NetworkChaos`, `IOChaos`, `TimeChaos`). |
| **LitmusChaos** | Kubernetes | CNCF project; experiment hub and workflow-based chaos. |
| **Gremlin**, **Steadybit** | Hosts, containers, Kubernetes | Commercial platforms with safety controls and reporting. |
| **Toxiproxy** | Application network | TCP proxy that adds latency, bandwidth limits, and connection resets between a service and a dependency; well suited to integration tests. |

### An In-Process Fault Injector

Infrastructure tools inject faults below the application. In tests it is often simpler to wrap a dependency client in a proxy that injects faults with a seeded random source, so a failing run can be replayed:

```python
import asyncio
import random


class InjectedFault(Exception):
    """Raised in place of a real dependency failure."""


class FaultyClient:
    """Wraps an async client and injects one fault per call, chosen by weight.

    The RNG is seeded, so the same sequence of calls sees the same faults.
    """

    WEIGHTS = {"none": 80, "delay": 10, "refuse": 5, "lose_reply": 4, "hang": 1}

    def __init__(self, inner, seed, weights=WEIGHTS):
        self.inner, self.rng, self.weights = inner, random.Random(seed), weights

    async def call(self, method, *args, **kwargs):
        fault = self.rng.choices(list(self.weights), list(self.weights.values()))[0]
        if fault == "hang":
            await asyncio.sleep(3600)                  # caller's timeout must fire
        if fault == "refuse":
            raise InjectedFault(f"{method}: failed before executing")
        if fault == "delay":
            await asyncio.sleep(self.rng.uniform(0.1, 2.0))
        result = await getattr(self.inner, method)(*args, **kwargs)
        if fault == "lose_reply":
            raise InjectedFault(f"{method}: executed, but the reply was lost")
        return result
```

`lose_reply` is the fault most hand-written mocks leave out, and the one that finds missing idempotency: the operation happened, the caller sees an error and retries. A test then asserts the caller's contract, for example that every request succeeds or fails within its deadline and that no operation is applied twice. If the code under test makes concurrent calls, their order can still vary between runs; making that reproducible as well is the subject of [deterministic simulation](#deterministic-simulation-testing).

## Fault Injection at the Infrastructure Layer

An in-process injector only reaches code paths someone thought to wrap. To test faults the application cannot see, such as packet loss or a failing `write` syscall, inject below it:

- **Network emulation** with `tc`/`netem` (latency, jitter, loss, reordering, duplication) and `iptables`/`nftables` drop rules for partitions.
- **Resource pressure** with cgroup limits and `stress-ng`.
- **Syscall faults** with `strace`'s `inject` qualifier or eBPF-based tools, to make a specific call fail with a chosen errno.
- **Process pauses** with `kill -STOP` / `kill -CONT`.
- **Clock faults** with `libfaketime`, or by setting the clock of a disposable virtual machine. Linux time namespaces do not help here: they offset the monotonic and boot-time clocks, not the wall clock, and changing the wall clock inside a container changes it for the whole host.

```bash
# 200ms +/- 50ms latency and 5% loss on eth0
tc qdisc add dev eth0 root netem delay 200ms 50ms loss 5%

# Full partition from a peer: drop traffic in both directions
iptables -A INPUT  -s 10.0.0.7 -j DROP
iptables -A OUTPUT -d 10.0.0.7 -j DROP

# Make every write(2) in a process fail with ENOSPC
strace -f -e trace=write -e inject=write:error=ENOSPC -p "$PID"

# Pause a process for 30s to simulate a long GC or VM stall
kill -STOP "$PID"; sleep 30; kill -CONT "$PID"

# Teardown: delete exactly the rules that were added (never flush all rules)
tc qdisc del dev eth0 root
iptables -D INPUT  -s 10.0.0.7 -j DROP
iptables -D OUTPUT -d 10.0.0.7 -j DROP
```

The cardinal rule is that **cleanup must be automatic and idempotent**. A `netem` qdisc or drop rule that outlives the test is no longer a test; it is the incident. Wrap every injection in a time-boxed lease or a shell `trap ... EXIT`, and delete only the rules the experiment created. Flushing an entire firewall table can remove unrelated production rules.

## Property-Based Testing

Example-based tests assert a fact about one input. **Property-based testing (PBT)** states an invariant that must hold for *all* inputs and lets a generator search for a counterexample, including adversarial edge cases. When it finds one, it **shrinks** the input to a minimal failing case: instead of a 200-operation history, you get the three operations that break the invariant. Hypothesis (Python), QuickCheck (Haskell, Erlang), proptest (Rust), and jqwik (Java) are common implementations; the general technique is covered in [Advanced Testing](../testing/advanced-testing.html#property-based-testing).

For distributed code, the most valuable targets are the algebraic laws the system depends on. A state-based CRDT converges only if its merge function is commutative, associative, and idempotent, so those laws, plus convergence under any delivery order, make a strong test:

```python
from functools import reduce

from hypothesis import given, strategies as st

NODES = 3


def increment(state, node):
    """G-Counter: each node increments only its own slot."""
    s = list(state)
    s[node] += 1
    return tuple(s)


def merge(a, b):
    return tuple(max(x, y) for x, y in zip(a, b))


def value(state):
    return sum(state)


counters = st.tuples(*[st.integers(min_value=0, max_value=1000)] * NODES)


@given(counters, counters)
def test_merge_commutative(a, b):
    assert merge(a, b) == merge(b, a)


@given(counters, counters, counters)
def test_merge_associative(a, b, c):
    assert merge(merge(a, b), c) == merge(a, merge(b, c))


@given(counters)
def test_merge_idempotent(a):
    assert merge(a, a) == a


@given(st.lists(st.integers(min_value=0, max_value=NODES - 1), max_size=50),
       st.randoms())
def test_replicas_converge_in_any_delivery_order(ops, rnd):
    # Each op increments on one node; every node's state is then delivered
    # to a fresh replica in a random order, with duplicates.
    replicas = [(0,) * NODES for _ in range(NODES)]
    for node in ops:
        replicas[node] = increment(replicas[node], node)
    deliveries = replicas * 2
    rnd.shuffle(deliveries)
    merged = reduce(merge, deliveries, (0,) * NODES)
    assert value(merged) == len(ops)
```

### Choosing Properties

The hard part of PBT is stating a property strong enough to catch bugs but checkable without reimplementing the system:

- **Invariants**: "tokens are conserved," "no key has two owners," "the committed log is a prefix of every replica's log."
- **Algebraic laws**: commutativity, associativity, and idempotence of merges; idempotence of retried operations.
- **Round trips**: `decode(encode(x)) == x` for every wire format and schema version.
- **Model equivalence**: run the same operations against a simple sequential model and check that the real system's results match *some* valid ordering. Hypothesis's stateful testing (`RuleBasedStateMachine`) generates operation sequences for this, and it is the bridge to linearizability checking below.

PBT's blind spot is scheduling. Generated inputs are explored systematically, but the interleaving of threads, messages, and timers is whatever the runtime happens to produce, so a failure caused by a rare schedule may not reproduce. Deterministic simulation removes that limitation.

## Deterministic Simulation Testing

**Deterministic simulation testing (DST)** runs the entire system (every node, the network, the clock, the disk) inside one process on a scheduler whose only source of randomness is a seed. Every nondeterministic decision, such as which message is delivered next, how long an RPC takes, whether a write fails, or when a node crashes, is drawn from that seeded PRNG, so a run is a pure function of the seed: **same seed, same execution.** FoundationDB built its reputation for reliability on this approach, and TigerBeetle (the VOPR simulator), Antithesis, and the Rust frameworks `turmoil` and `madsim` apply it today.

The payoff is twofold. A bug found on seed `0x9c4f` reproduces every time that seed is replayed, which ends "flaky in CI." And because simulated time is virtual, a 30-second timeout costs no real time, so days of simulated operation, including clock skew and long partitions, run in seconds and millions of seeds fit in a CI budget.

### How It Works

```mermaid
flowchart LR
    Seed["Seed"] --> RNG["Seeded PRNG"]
    RNG --> Sched["Scheduler<br/>event queue + virtual clock"]
    Sched --> Net["Simulated network<br/>delay, drop, duplicate, partition"]
    Sched --> Disk["Simulated disk<br/>errors, torn writes"]
    Sched --> N1["Node 1"]
    Sched --> N2["Node 2"]
    Sched --> N3["Node 3"]
    N1 & N2 & N3 --> Hist["History + invariants"]
```

Three components make a run deterministic:

1. **A simulated clock.** Code never reads the OS clock; it asks the simulator for "now," and time advances only when the scheduler moves it.
2. **A simulated network.** Messages go into a queue the scheduler owns. The scheduler chooses delivery order, delay, loss, and duplication from the seed, so sweeping seeds sweeps interleavings.
3. **Simulated I/O and faults.** Disk writes can fail or tear; nodes can be paused, killed, and restarted, with all decisions drawn from the same PRNG.

```python
import heapq
import random


class Simulation:
    """Minimal seeded discrete-event simulator: same seed, same run."""

    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.now = 0.0
        self.queue = []          # (time, seq, callback)
        self._seq = 0

    def schedule(self, delay, callback):
        self._seq += 1           # seq breaks ties deterministically
        heapq.heappush(self.queue, (self.now + delay, self._seq, callback))

    def send(self, deliver, payload):
        roll = self.rng.random()
        if roll < 0.02:
            return                                   # dropped
        delay = self.rng.uniform(0.001, 0.050)
        self.schedule(delay, lambda: deliver(payload))
        if roll > 0.98:                              # duplicated
            self.schedule(delay * 2, lambda: deliver(payload))

    def run(self, until):
        while self.queue and self.queue[0][0] <= until:
            self.now, _, callback = heapq.heappop(self.queue)
            callback()


def run_scenario(seed):
    sim = Simulation(seed)
    # ... build nodes whose only I/O goes through sim.send / sim.schedule ...
    sim.run(until=86_400.0)      # one simulated day
    # ... assert invariants over the recorded history ...


for seed in range(100_000):      # explore the state space by sweeping seeds
    run_scenario(seed)
```

### Making It Find Bugs

A uniform random schedule rarely hits the rare states. Effective simulators bias the search:

- **Fault amplification.** FoundationDB's `BUGGIFY` macro marks points in production code where the simulator may inject unusual but legal behavior (a smaller buffer, an early timeout, an extra retry), enabled only in simulation.
- **Swarm testing.** Each seed also randomizes *which* fault types are active and at what rates, so some runs have heavy partitions and no disk faults, others the reverse. This covers more combinations than one fixed fault mix.
- **Liveness checks.** After the fault phase, the simulator heals the network and asserts that the system makes progress within a bounded time, which catches deadlocks and livelocks as well as safety violations.

The discipline DST demands is architectural: **all** nondeterminism must go through the simulator. One stray `time.time()`, `os.urandom`, OS thread, or direct socket call breaks determinism. Systems designed for DST route clocks, randomness, and I/O through injectable interfaces from the start. For systems that were not, Antithesis runs unmodified software inside a deterministic hypervisor, which makes the whole machine, including the OS scheduler, replayable.

### PBT vs. DST

| | Property-based testing | Deterministic simulation |
|---|---|---|
| **Controls scheduling** | No; schedules come from the runtime | Yes; the scheduler owns every event |
| **Reproducing failures** | Input shrinks and replays; schedule may differ | Exact replay from the seed |
| **Rare interleavings** | Found only by chance | Explored systematically and biased toward faults |
| **Adoption cost** | Low; add a library to existing tests | High; the system must be built for it (or run under a deterministic hypervisor) |
| **Best for** | Pure logic, data structures, CRDTs, codecs | Whole-system correctness of stateful protocols |

## Model Checking the Design

Some bugs are in the design, not the code: a protocol that loses committed writes in a particular failover order will do so however carefully it is implemented. **Model checking** describes the protocol as a state machine in a specification language and has a tool explore every reachable state of a small configuration (for example three nodes, two clients, a bounded number of messages), checking safety invariants and liveness properties in each.

- **TLA+** with the TLC or Apalache checkers is the most widely used; AWS reported using it on DynamoDB, S3, and other services to find design bugs that testing had missed (Newcombe et al., "How Amazon Web Services Uses Formal Methods," CACM 2015). Raft, Paxos variants, and many database commit protocols have published TLA+ specifications.
- **P** is a language of communicating state machines, first developed at Microsoft Research, that is closer to implementation code and is also used at AWS.

Model checking is exhaustive but only for the model: it says nothing about whether the code implements the specification. It pairs naturally with DST, which tests the code, and with Jepsen-style testing, which tests the deployed artifact.

## Jepsen-Style Consistency Testing

[Jepsen](https://jepsen.io/), created by Kyle Kingsbury, is the black-box approach. Rather than control the system's internals, it treats the database as an opaque box, runs concurrent clients against it while injecting faults, records every operation, and then asks whether the recorded history is consistent with the guarantees the system advertises. Jepsen analyses have found safety bugs in most of the distributed databases and queues they have examined, because documented guarantees and behavior under partition often diverge.

Recent analyses show the range of findings:

- **NATS 2.12.1** (December 2025): JetStream acknowledged writes but by default flushed them to disk only every two minutes. One simulated power failure lost 131,418 of 930,005 acknowledged messages.
- **MariaDB Galera Cluster 12.1.2** (March 2026): a transaction could overwrite an update it had not seen (lost update), and a later transaction could miss an earlier committed one, in *healthy* clusters with no faults injected.
- **Orkes Conductor 5.3.2** (October 2026): a workflow engine could mark a workflow `COMPLETED` although its task had never run, because a failed retry between two database writes was ignored. The serious safety problems were fixed in 5.5.6.

### The Method

A Jepsen test has four parts:

1. **A generator** that produces operations (reads, writes, compare-and-set, list appends) for many concurrent clients.
2. **A nemesis**, the fault injector, which partitions the cluster, pauses and kills processes, skews clocks, and corrupts files, interleaved with the workload.
3. **A recorded history.** Each operation is logged when invoked and when it completes (`ok`), definitely fails (`fail`), or has an unknown outcome (`info`, typically a timeout). Two operations are concurrent if their invoke-to-complete intervals overlap.
4. **A checker** that decides whether some valid sequential order of the operations, consistent with real time, could have produced the observed results.

```mermaid
flowchart LR
    Gen["Generator<br/>concurrent ops"] --> Sys["System under test"]
    Nem["Nemesis<br/>partition, pause, kill, skew"] -. perturbs .-> Sys
    Sys --> Hist["History<br/>invoke / ok / fail / info"]
    Hist --> Chk["Checker<br/>Knossos, Elle"]
    Chk --> V{"Valid order<br/>exists?"}
    V -- yes --> OK["Consistent with the<br/>claimed model"]
    V -- no --> Bug["Anomaly with a<br/>minimal counterexample"]
```

Operations with unknown outcomes matter. A write that timed out may or may not have taken effect, so the checker must consider both possibilities; treating a timeout as a failure is a common source of both false alarms in tests and real bugs in clients.

### What a Violation Looks Like

The classic linearizability violation is a stale read from a deposed leader. The old leader, partitioned from the majority, still believes it leads and answers reads locally:

```mermaid
sequenceDiagram
    participant A as Client A
    participant L1 as Old leader (minority side)
    participant L2 as New leader (majority side)
    participant B as Client B
    Note over L1,L2: Partition: L1 is cut off but has not noticed
    A->>L2: write x = 2
    L2-->>A: ok (committed by majority)
    B->>L1: read x
    L1-->>B: x = 1 (served from local state)
    Note over A,B: B's read starts after A's write completed,<br/>yet returns the old value: not linearizable
```

Neither operation is wrong on its own. The violation exists only in the combination of the two and their real-time order, which is why the checker must look at the whole history. The fix is to confirm leadership before serving reads (a read index or quorum read) or to use leases with bounded clock drift; see [Linearizable Reads](consensus-and-coordination.html#linearizable-reads).

### Linearizability Checking

A history is **linearizable** if each operation can be assigned a single instant, its *linearization point*, between its invocation and completion, such that executing the operations in that order under the object's sequential specification produces the observed results. Formally, a concurrent history $H$ is linearizable if there is a legal sequential history $S$ containing the completed operations of $H$ (and possibly some of the pending ones) such that

$$
\forall a, b \in H:\quad \mathrm{complete}(a) < \mathrm{invoke}(b) \;\Longrightarrow\; a \prec_S b .
$$

<figure class="fig">
<svg viewBox="0 0 720 240" role="img" aria-label="Two histories of concurrent reads and writes on a register, one linearizable and one not">
<text class="th" x="16" y="20">History 1</text>
<text class="th" x="16" y="57">A</text>
<path class="s1" d="M50 46v12M50 52H232M232 46v12"/>
<text class="t2" x="141" y="41" text-anchor="middle">write 2</text>
<circle class="fa" cx="134" cy="52" r="5"/>
<text class="th" x="16" y="109">B</text>
<path class="s3" d="M78 98v12M78 104H122.8M122.8 98v12"/>
<text class="t2" x="100.4" y="93" text-anchor="middle">read 1</text>
<circle class="fa" cx="100.4" cy="104" r="5"/>
<path class="s3" d="M150.8 98v12M150.8 104H206.8M206.8 98v12"/>
<text class="t2" x="178.8" y="93" text-anchor="middle">read 2</text>
<circle class="fa" cx="178.8" cy="104" r="5"/>
<text class="th" x="16" y="161">C</text>
<path class="s4" d="M167.6 150v12M167.6 156H290.8M290.8 150v12"/>
<text class="t2" x="229.2" y="145" text-anchor="middle">read 2</text>
<circle class="fa" cx="218" cy="156" r="5"/>
<path class="axis" d="M16 190L330 190"/>
<text class="t2" x="330" y="208" text-anchor="end">real time</text>
<text class="th" x="16" y="214">Linearizable</text>
<text class="t2" x="16" y="232">write takes effect at the dot</text>
<text class="th" x="386" y="20">History 2</text>
<text class="th" x="386" y="57">A</text>
<path class="s1" d="M420 46v12M420 52H602M602 46v12"/>
<text class="t2" x="511" y="41" text-anchor="middle">write 2</text>
<text class="th" x="386" y="109">B</text>
<path class="s3" d="M448 98v12M448 104H504M504 98v12"/>
<text class="t2" x="476" y="93" text-anchor="middle">read 2</text>
<text class="th" x="386" y="161">C</text>
<path class="s2" d="M532 150v12M532 156H588M588 150v12"/>
<text class="t2" x="560" y="145" text-anchor="middle">read 1</text>
<path class="axis" d="M386 190L700 190"/>
<text class="t2" x="700" y="208" text-anchor="end">real time</text>
<text class="th" x="386" y="214">Not linearizable</text>
<text class="t2" x="386" y="232">C starts after B saw 2, yet returns 1</text>
</svg>
<figcaption>Register x starts at 1. Each bar runs from invocation to response. In history 1 a single instant can be chosen inside every bar so that the results follow that order. In history 2 none exists: B forces the write to happen before B returns, and C starts later. Each operation alone is plausible.</figcaption>
</figure>

Deciding this is NP-complete in general (Gibbons and Korach, 1997), so checkers rely on pruning. **Knossos**, Jepsen's original checker, and **Porcupine**, a fast checker in Go, search for a linearization using variants of the Wing–Gong algorithm and work well for single-object histories of moderate size. The brute-force version below shows the idea; it is exponential and only for intuition:

```python
from itertools import permutations


def is_linearizable(history, apply, initial_state):
    """history: list of ops with 'invoke' and 'complete' timestamps.
    apply(state, op) -> (new_state, legal). Brute force for intuition only."""

    def respects_real_time(order):
        pos = {id(op): i for i, op in enumerate(order)}
        return all(
            not (a["complete"] < b["invoke"] and pos[id(a)] > pos[id(b)])
            for a in history for b in history
        )

    for order in permutations(history):
        if not respects_real_time(order):
            continue
        state, legal = initial_state, True
        for op in order:
            state, legal = apply(state, op)
            if not legal:
                break
        if legal:
            return True
    return False
```

### Transactional Checking with Elle

For transactional databases Jepsen uses **Elle** (Kingsbury and Alvaro, VLDB 2020). Elle has clients write unique values, often by appending to lists, so every read reveals exactly which writes preceded it. From that it builds a **dependency graph** between transactions with write-write, write-read, and read-write (anti-dependency) edges, following Adya's formalization of isolation levels, and then searches for cycles. Each forbidden cycle pattern corresponds to a named anomaly (G0 dirty write, G1c circular information flow, G-single read skew, G2 write skew), so Elle reports *which* anomaly occurred with a concrete witness rather than a bare "not serializable." Its analysis runs in roughly linear time, which makes it practical for histories of hundreds of thousands of transactions.

### Match the Checker to the Claim

The same history can be valid under snapshot isolation and invalid under serializability. Elle checks a ladder of models (strict serializable, serializable, snapshot isolation, repeatable read, read committed, and others) by looking for the cycles each model forbids. Checking against a *stronger* model than the system promises produces false alarms; checking against a weaker one misses real bugs. Knowing precisely which model the system claims (see [Consistency Models](consensus-and-coordination.html#consistency-models) and [Transactions and Concurrency](../technology/database-design/transactions-and-concurrency.html)) is a prerequisite.

## Load and Stress Testing

Correctness with one client says little about behavior with ten thousand. **Load testing** measures latency, throughput, and error rate as offered load rises to the expected peak. **Stress testing** pushes past the breaking point to see *how* the system fails: whether it sheds load gracefully or collapses.

### What to Measure

- **Throughput** at each load level, and the point where it plateaus or *falls*. Falling throughput past saturation means capacity is going to retries, queueing, and contention instead of useful work.
- **Latency percentiles** (p50, p99, p99.9), never the mean.
- **Error rate and its mix**: timeouts, 5xx, connection refused, and rejections from load shedding, as a function of load.
- **Saturation** of CPU, memory, connection pools, thread pools, and queue depth. Saturation is the leading indicator; latency blowup follows it.

### Tail Latency Amplification

When one request fans out to many backends, the slowest backend sets the response time. If a request touches $n$ backends and each independently has probability $p$ of being slow, the probability that the request is slow is

$$
P(\text{slow request}) = 1 - (1 - p)^{n} .
$$

With $p = 0.01$ and $n = 100$ this is about $0.63$: a component's p99 becomes roughly the median of the whole request. This is why distributed systems are specified and tested on tail percentiles, and why techniques such as hedged requests exist (Dean and Barroso, "The Tail at Scale," CACM 2013).

<figure class="fig">
<svg viewBox="0 0 720 282" role="img" aria-label="Probability that a fanned-out request is slow against the number of backends, for three per-backend probabilities">
<path class="grid" d="M64 236L604 236"/>
<text class="t2" x="56" y="240" text-anchor="end">0%</text>
<path class="grid" d="M64 186L604 186"/>
<text class="t2" x="56" y="190" text-anchor="end">25%</text>
<path class="grid" d="M64 136L604 136"/>
<text class="t2" x="56" y="140" text-anchor="end">50%</text>
<path class="grid" d="M64 86L604 86"/>
<text class="t2" x="56" y="90" text-anchor="end">75%</text>
<path class="grid" d="M64 36L604 36"/>
<text class="t2" x="56" y="40" text-anchor="end">100%</text>
<text class="t2" x="64" y="254" text-anchor="middle">1</text>
<text class="t2" x="244" y="254" text-anchor="middle">10</text>
<text class="t2" x="424" y="254" text-anchor="middle">100</text>
<text class="t2" x="604" y="254" text-anchor="middle">1,000</text>
<path class="s2" d="M64.0 234.0L68.5 233.9L73.0 233.8L77.5 233.6L82.0 233.5L86.5 233.3L91.0 233.2L95.5 233.0L100.0 232.8L104.5 232.7L109.0 232.5L113.5 232.2L118.0 232.0L122.5 231.8L127.0 231.6L131.5 231.3L136.0 231.0L140.5 230.7L145.0 230.4L149.5 230.1L154.0 229.7L158.5 229.4L163.0 229.0L167.5 228.6L172.0 228.2L176.5 227.7L181.0 227.2L185.5 226.7L190.0 226.2L194.5 225.6L199.0 225.0L203.5 224.4L208.0 223.7L212.5 223.0L217.0 222.3L221.5 221.5L226.0 220.7L230.5 219.8L235.0 218.9L239.5 217.9L244.0 216.9L248.5 215.8L253.0 214.7L257.5 213.5L262.0 212.2L266.5 210.9L271.0 209.5L275.5 208.1L280.0 206.6L284.5 204.9L289.0 203.3L293.5 201.5L298.0 199.7L302.5 197.7L307.0 195.7L311.5 193.6L316.0 191.4L320.5 189.1L325.0 186.7L329.5 184.2L334.0 181.5L338.5 178.8L343.0 176.0L347.5 173.1L352.0 170.0L356.5 166.9L361.0 163.7L365.5 160.3L370.0 156.9L374.5 153.3L379.0 149.7L383.5 145.9L388.0 142.1L392.5 138.2L397.0 134.2L401.5 130.1L406.0 126.0L410.5 121.9L415.0 117.7L419.5 113.4L424.0 109.2L428.5 105.0L433.0 100.8L437.5 96.6L442.0 92.4L446.5 88.4L451.0 84.4L455.5 80.5L460.0 76.7L464.5 73.0L469.0 69.5L473.5 66.1L478.0 62.9L482.5 59.9L487.0 57.1L491.5 54.4L496.0 52.0L500.5 49.8L505.0 47.8L509.5 46.0L514.0 44.3L518.5 42.9L523.0 41.7L527.5 40.6L532.0 39.7L536.5 38.9L541.0 38.2L545.5 37.7L550.0 37.3L554.5 37.0L559.0 36.7L563.5 36.5L568.0 36.4L572.5 36.2L577.0 36.2L581.5 36.1L586.0 36.1L590.5 36.0L595.0 36.0L599.5 36.0L604.0 36.0"/>
<path class="s1" d="M64.0 235.8L68.5 235.8L73.0 235.8L77.5 235.8L82.0 235.7L86.5 235.7L91.0 235.7L95.5 235.7L100.0 235.7L104.5 235.7L109.0 235.6L113.5 235.6L118.0 235.6L122.5 235.6L127.0 235.6L131.5 235.5L136.0 235.5L140.5 235.5L145.0 235.4L149.5 235.4L154.0 235.4L158.5 235.3L163.0 235.3L167.5 235.2L172.0 235.2L176.5 235.2L181.0 235.1L185.5 235.1L190.0 235.0L194.5 234.9L199.0 234.9L203.5 234.8L208.0 234.7L212.5 234.7L217.0 234.6L221.5 234.5L226.0 234.4L230.5 234.3L235.0 234.2L239.5 234.1L244.0 234.0L248.5 233.9L253.0 233.8L257.5 233.6L262.0 233.5L266.5 233.3L271.0 233.2L275.5 233.0L280.0 232.9L284.5 232.7L289.0 232.5L293.5 232.3L298.0 232.0L302.5 231.8L307.0 231.6L311.5 231.3L316.0 231.0L320.5 230.7L325.0 230.4L329.5 230.1L334.0 229.8L338.5 229.4L343.0 229.0L347.5 228.6L352.0 228.2L356.5 227.7L361.0 227.3L365.5 226.8L370.0 226.2L374.5 225.7L379.0 225.1L383.5 224.4L388.0 223.8L392.5 223.1L397.0 222.3L401.5 221.5L406.0 220.7L410.5 219.9L415.0 218.9L419.5 218.0L424.0 217.0L428.5 215.9L433.0 214.8L437.5 213.6L442.0 212.3L446.5 211.0L451.0 209.6L455.5 208.2L460.0 206.7L464.5 205.1L469.0 203.4L473.5 201.6L478.0 199.8L482.5 197.9L487.0 195.9L491.5 193.8L496.0 191.6L500.5 189.3L505.0 186.9L509.5 184.4L514.0 181.8L518.5 179.0L523.0 176.2L527.5 173.3L532.0 170.3L536.5 167.2L541.0 163.9L545.5 160.6L550.0 157.1L554.5 153.6L559.0 149.9L563.5 146.2L568.0 142.4L572.5 138.5L577.0 134.5L581.5 130.4L586.0 126.3L590.5 122.2L595.0 118.0L599.5 113.8L604.0 109.5"/>
<path class="s3" d="M64.0 236.0L68.5 236.0L73.0 236.0L77.5 236.0L82.0 236.0L86.5 236.0L91.0 236.0L95.5 236.0L100.0 236.0L104.5 236.0L109.0 236.0L113.5 236.0L118.0 236.0L122.5 236.0L127.0 236.0L131.5 236.0L136.0 235.9L140.5 235.9L145.0 235.9L149.5 235.9L154.0 235.9L158.5 235.9L163.0 235.9L167.5 235.9L172.0 235.9L176.5 235.9L181.0 235.9L185.5 235.9L190.0 235.9L194.5 235.9L199.0 235.9L203.5 235.9L208.0 235.9L212.5 235.9L217.0 235.9L221.5 235.9L226.0 235.8L230.5 235.8L235.0 235.8L239.5 235.8L244.0 235.8L248.5 235.8L253.0 235.8L257.5 235.8L262.0 235.7L266.5 235.7L271.0 235.7L275.5 235.7L280.0 235.7L284.5 235.7L289.0 235.6L293.5 235.6L298.0 235.6L302.5 235.6L307.0 235.6L311.5 235.5L316.0 235.5L320.5 235.5L325.0 235.4L329.5 235.4L334.0 235.4L338.5 235.3L343.0 235.3L347.5 235.2L352.0 235.2L356.5 235.2L361.0 235.1L365.5 235.1L370.0 235.0L374.5 234.9L379.0 234.9L383.5 234.8L388.0 234.7L392.5 234.7L397.0 234.6L401.5 234.5L406.0 234.4L410.5 234.3L415.0 234.2L419.5 234.1L424.0 234.0L428.5 233.9L433.0 233.8L437.5 233.6L442.0 233.5L446.5 233.4L451.0 233.2L455.5 233.0L460.0 232.9L464.5 232.7L469.0 232.5L473.5 232.3L478.0 232.0L482.5 231.8L487.0 231.6L491.5 231.3L496.0 231.0L500.5 230.7L505.0 230.4L509.5 230.1L514.0 229.8L518.5 229.4L523.0 229.0L527.5 228.6L532.0 228.2L536.5 227.7L541.0 227.3L545.5 226.8L550.0 226.2L554.5 225.7L559.0 225.1L563.5 224.4L568.0 223.8L572.5 223.1L577.0 222.3L581.5 221.5L586.0 220.7L590.5 219.9L595.0 218.9L599.5 218.0L604.0 217.0"/>
<path class="axis" d="M64 236L604 236"/>
<text class="t2" x="334" y="274" text-anchor="middle">backends called in parallel by one request</text>
<text class="t2" x="64" y="24">requests that hit at least one slow backend</text>
<circle class="f2" cx="424" cy="109.206" r="5"/>
<text class="th" x="414" y="103.2" text-anchor="end">100 backends: 63%</text>
<text class="t2" x="612" y="41">slow 1 in 100</text>
<text class="t2" x="612" y="114.539">1 in 1,000</text>
<text class="t2" x="612" y="221.967">1 in 10,000</text>
</svg>
<figcaption>Fan-out moves the tail into the middle. For a request that touches 100 backends, a backend p99 is roughly the experience of the typical request, and the backend percentile that matters is p99.9 or beyond.</figcaption>
</figure>

### How Overload Becomes Collapse

Three mechanisms combine under saturation:

- **Queues grow without bound.** Little's Law, $L = \lambda W$, ties queue length $L$ to arrival rate $\lambda$ and time in system $W$. As utilization approaches 1, waiting time rises sharply; in the simplest single-server queue (M/M/1) the mean time in system is $W = 1/(\mu - \lambda)$, which diverges as the arrival rate $\lambda$ approaches the service rate $\mu$.
- **Retries amplify load.** A slow backend triggers client retries, adding load to the component that is already overloaded. With three retry attempts at each of three layers, one user request can become up to $4^3 = 64$ requests at the bottom layer.
- **Timeouts waste work.** An upstream timeout abandons work already in progress downstream, and the client immediately sends it again.

<figure class="fig">
<svg viewBox="0 0 720 282" role="img" aria-label="Goodput against offered load for a server with an unbounded queue and one with a bounded queue">
<path class="grid" d="M64 236L624 236"/>
<text class="t2" x="56" y="240" text-anchor="end">0</text>
<path class="grid" d="M64 192.25L624 192.25"/>
<text class="t2" x="56" y="196.25" text-anchor="end">25</text>
<path class="grid" d="M64 148.5L624 148.5"/>
<text class="t2" x="56" y="152.5" text-anchor="end">50</text>
<path class="grid" d="M64 104.75L624 104.75"/>
<text class="t2" x="56" y="108.75" text-anchor="end">75</text>
<path class="grid" d="M64 61L624 61"/>
<text class="t2" x="56" y="65" text-anchor="end">100</text>
<text class="t2" x="64" y="254" text-anchor="middle">0</text>
<text class="t2" x="204" y="254" text-anchor="middle">50</text>
<text class="t2" x="344" y="254" text-anchor="middle">100</text>
<text class="t2" x="484" y="254" text-anchor="middle">150</text>
<text class="t2" x="624" y="254" text-anchor="middle">200</text>
<path class="axis dash" d="M64.0 236.0L372 43.5"/>
<path class="s2" d="M92.0 218.5L120.0 201.0L148.0 183.7L176.0 166.0L204.0 148.5L232.0 131.0L260.0 113.5L288.0 96.2L316.0 78.3L344.0 166.2L372.0 236.0L400.0 236.0L428.0 236.0L456.0 236.0L484.0 236.0L512.0 236.0L540.0 236.0L568.0 236.0L596.0 236.0L624.0 236.0"/>
<path class="s1" d="M92.0 218.5L120.0 201.0L148.0 183.7L176.0 166.0L204.0 148.5L232.0 131.0L260.0 113.5L288.0 96.2L316.0 78.3L344.0 62.8L372.0 60.5L400.0 56.6L428.0 57.3L456.0 59.1L484.0 61.9L512.0 59.1L540.0 61.9L568.0 62.9L596.0 63.3L624.0 64.2"/>
<path class="axis" d="M64 236L624 236"/>
<text class="t2" x="344" y="274" text-anchor="middle">offered load (requests per second)</text>
<text class="t2" x="64" y="20">answered within the 1 s timeout (per second)</text>
<text class="th" x="414" y="51">bounded queue, excess rejected</text>
<text class="th" x="394.4" y="211.5">unbounded queue</text>
<text class="t2" x="394.4" y="229">fully busy, on answers nobody awaits</text>
</svg>
<figcaption>Simulated: ten workers, 100 ms mean service time, 1 s client timeout, no retries, measured after 100 s of steady load. Both servers are fully busy past 100 requests per second. A test that reported only CPU or completed requests would not tell them apart.</figcaption>
</figure>

The result can be a **metastable failure**: the system stays overloaded even after the original trigger is gone, because the retry load alone exceeds capacity (Bronson et al., HotOS 2021). A stress test should therefore exceed capacity, confirm that goodput stays flat instead of falling, and then return to normal load and confirm that the system recovers by itself. The last step is the one usually left out. The [retry-storm lab](resilience-patterns.html#lab-retry-storm) shows a service that never comes back, and the [defenses](resilience-patterns.html#metastable-failures) that fix it.

### Open-Loop vs. Closed-Loop Load

A **closed-loop** load generator has a fixed pool of virtual users, each waiting for a response before sending the next request. When the system slows down, the generator slows down with it, which hides the overload being studied. An **open-loop** generator sends requests at a fixed arrival rate regardless of responses, as independent internet users do.

Closed-loop generators also suffer from **coordinated omission**, a term introduced by Gil Tene: when the system stalls, the generator stops sending during exactly the window when latency is worst, so those latencies are never recorded and the reported percentiles look far better than reality. Open-loop tools such as `wrk2`, `vegeta`, and k6's arrival-rate executors avoid this. The [coordinated omission lab](../testing/advanced-testing.html#lab-coordinated-omission) lets you vary the length of the stall.

<figure class="fig">
<svg viewBox="0 0 720 284" role="img" aria-label="Latency percentiles reported by an open-loop and a closed-loop load generator for the same one-second stall">
<path class="grid" d="M64 236L624 236"/>
<text class="t2" x="56" y="240" text-anchor="end">1 ms</text>
<path class="grid" d="M64 170.667L624 170.667"/>
<text class="t2" x="56" y="174.667" text-anchor="end">10 ms</text>
<path class="grid" d="M64 105.333L624 105.333"/>
<text class="t2" x="56" y="109.333" text-anchor="end">100 ms</text>
<path class="grid" d="M64 40L624 40"/>
<text class="t2" x="56" y="44" text-anchor="end">1 s</text>
<text class="t2" x="64" y="254" text-anchor="middle">0</text>
<text class="t2" x="204" y="254" text-anchor="middle">p90</text>
<text class="t2" x="344" y="254" text-anchor="middle">p99</text>
<text class="t2" x="484" y="254" text-anchor="middle">p99.9</text>
<text class="t2" x="624" y="254" text-anchor="middle">p99.99</text>
<path class="s2" d="M64.0 234.0L64.7 234.0L65.4 234.0L66.1 234.0L66.8 234.0L67.5 234.0L68.2 234.0L68.9 234.0L69.6 234.0L70.3 234.0L71.0 234.0L71.7 234.0L72.4 234.0L73.1 234.0L73.8 234.0L74.5 234.0L75.2 234.0L75.9 234.0L76.6 234.0L77.3 234.0L78.0 234.0L78.7 234.0L79.4 234.0L80.1 234.0L80.8 234.0L81.5 234.0L82.2 234.0L82.9 234.0L83.6 234.0L84.3 234.0L85.0 234.0L85.7 234.0L86.4 234.0L87.1 234.0L87.8 234.0L88.5 234.0L89.2 234.0L89.9 234.0L90.6 234.0L91.3 234.0L92.0 234.0L92.7 234.0L93.4 234.0L94.1 234.0L94.8 234.0L95.5 234.0L96.2 234.0L96.9 234.0L97.6 234.0L98.3 234.0L99.0 234.0L99.7 234.0L100.4 234.0L101.1 234.0L101.8 234.0L102.5 234.0L103.2 234.0L103.9 234.0L104.6 234.0L105.3 234.0L106.0 234.0L106.7 234.0L107.4 234.0L108.1 234.0L108.8 234.0L109.5 234.0L110.2 234.0L110.9 234.0L111.6 234.0L112.3 234.0L113.0 234.0L113.7 234.0L114.4 234.0L115.1 234.0L115.8 234.0L116.5 234.0L117.2 234.0L117.9 234.0L118.6 234.0L119.3 234.0L120.0 234.0L120.7 234.0L121.4 234.0L122.1 234.0L122.8 234.0L123.5 234.0L124.2 234.0L124.9 234.0L125.6 234.0L126.3 234.0L127.0 234.0L127.7 234.0L128.4 234.0L129.1 234.0L129.8 234.0L130.5 234.0L131.2 234.0L131.9 234.0L132.6 234.0L133.3 234.0L134.0 234.0L134.7 234.0L135.4 234.0L136.1 234.0L136.8 234.0L137.5 234.0L138.2 234.0L138.9 234.0L139.6 234.0L140.3 234.0L141.0 234.0L141.7 234.0L142.4 234.0L143.1 234.0L143.8 234.0L144.5 234.0L145.2 234.0L145.9 234.0L146.6 234.0L147.3 234.0L148.0 234.0L148.7 234.0L149.4 234.0L150.1 234.0L150.8 234.0L151.5 234.0L152.2 234.0L152.9 234.0L153.6 234.0L154.3 234.0L155.0 234.0L155.7 234.0L156.4 234.0L157.1 234.0L157.8 234.0L158.5 234.0L159.2 234.0L159.9 234.0L160.6 234.0L161.3 234.0L162.0 234.0L162.7 234.0L163.4 234.0L164.1 234.0L164.8 234.0L165.5 234.0L166.2 234.0L166.9 234.0L167.6 234.0L168.3 234.0L169.0 234.0L169.7 234.0L170.4 234.0L171.1 234.0L171.8 234.0L172.5 234.0L173.2 234.0L173.9 234.0L174.6 234.0L175.3 234.0L176.0 234.0L176.7 234.0L177.4 234.0L178.1 234.0L178.8 234.0L179.5 234.0L180.2 234.0L180.9 234.0L181.6 234.0L182.3 234.0L183.0 234.0L183.7 234.0L184.4 234.0L185.1 234.0L185.8 234.0L186.5 234.0L187.2 234.0L187.9 234.0L188.6 234.0L189.3 234.0L190.0 234.0L190.7 234.0L191.4 234.0L192.1 234.0L192.8 234.0L193.5 234.0L194.2 234.0L194.9 234.0L195.6 234.0L196.3 234.0L197.0 234.0L197.7 234.0L198.4 234.0L199.1 234.0L199.8 234.0L200.5 234.0L201.2 234.0L201.9 234.0L202.6 234.0L203.3 234.0L204.0 234.0L204.7 234.0L205.4 234.0L206.1 234.0L206.8 234.0L207.5 234.0L208.2 234.0L208.9 234.0L209.6 234.0L210.3 234.0L211.0 234.0L211.7 234.0L212.4 234.0L213.1 234.0L213.8 234.0L214.5 234.0L215.2 234.0L215.9 234.0L216.6 234.0L217.3 234.0L218.0 234.0L218.7 234.0L219.4 234.0L220.1 234.0L220.8 234.0L221.5 234.0L222.2 234.0L222.9 234.0L223.6 234.0L224.3 234.0L225.0 234.0L225.7 234.0L226.4 234.0L227.1 234.0L227.8 234.0L228.5 234.0L229.2 234.0L229.9 234.0L230.6 234.0L231.3 234.0L232.0 234.0L232.7 234.0L233.4 234.0L234.1 234.0L234.8 234.0L235.5 234.0L236.2 234.0L236.9 234.0L237.6 234.0L238.3 234.0L239.0 234.0L239.7 234.0L240.4 234.0L241.1 234.0L241.8 234.0L242.5 234.0L243.2 234.0L243.9 234.0L244.6 234.0L245.3 234.0L246.0 234.0L246.7 234.0L247.4 234.0L248.1 234.0L248.8 234.0L249.5 234.0L250.2 234.0L250.9 234.0L251.6 234.0L252.3 234.0L253.0 234.0L253.7 234.0L254.4 234.0L255.1 234.0L255.8 234.0L256.5 234.0L257.2 234.0L257.9 234.0L258.6 234.0L259.3 234.0L260.0 234.0L260.7 234.0L261.4 234.0L262.1 234.0L262.8 234.0L263.5 234.0L264.2 234.0L264.9 234.0L265.6 234.0L266.3 234.0L267.0 234.0L267.7 234.0L268.4 234.0L269.1 234.0L269.8 234.0L270.5 234.0L271.2 234.0L271.9 234.0L272.6 234.0L273.3 234.0L274.0 234.0L274.7 234.0L275.4 234.0L276.1 234.0L276.8 234.0L277.5 234.0L278.2 234.0L278.9 234.0L279.6 234.0L280.3 234.0L281.0 234.0L281.7 234.0L282.4 234.0L283.1 234.0L283.8 234.0L284.5 234.0L285.2 234.0L285.9 234.0L286.6 234.0L287.3 234.0L288.0 234.0L288.7 234.0L289.4 234.0L290.1 234.0L290.8 234.0L291.5 234.0L292.2 234.0L292.9 234.0L293.6 234.0L294.3 234.0L295.0 234.0L295.7 234.0L296.4 234.0L297.1 234.0L297.8 234.0L298.5 234.0L299.2 234.0L299.9 234.0L300.6 234.0L301.3 234.0L302.0 234.0L302.7 234.0L303.4 234.0L304.1 234.0L304.8 234.0L305.5 234.0L306.2 234.0L306.9 234.0L307.6 234.0L308.3 234.0L309.0 234.0L309.7 234.0L310.4 234.0L311.1 234.0L311.8 234.0L312.5 234.0L313.2 234.0L313.9 234.0L314.6 234.0L315.3 234.0L316.0 234.0L316.7 234.0L317.4 234.0L318.1 234.0L318.8 234.0L319.5 234.0L320.2 234.0L320.9 234.0L321.6 234.0L322.3 234.0L323.0 234.0L323.7 234.0L324.4 234.0L325.1 234.0L325.8 234.0L326.5 234.0L327.2 234.0L327.9 234.0L328.6 234.0L329.3 234.0L330.0 234.0L330.7 234.0L331.4 234.0L332.1 234.0L332.8 234.0L333.5 234.0L334.2 234.0L334.9 234.0L335.6 234.0L336.3 234.0L337.0 234.0L337.7 234.0L338.4 234.0L339.1 234.0L339.8 234.0L340.5 234.0L341.2 234.0L341.9 234.0L342.6 234.0L343.3 234.0L344.0 234.0L344.7 234.0L345.4 234.0L346.1 234.0L346.8 234.0L347.5 234.0L348.2 234.0L348.9 234.0L349.6 234.0L350.3 234.0L351.0 234.0L351.7 234.0L352.4 234.0L353.1 234.0L353.8 234.0L354.5 234.0L355.2 234.0L355.9 234.0L356.6 234.0L357.3 234.0L358.0 234.0L358.7 234.0L359.4 234.0L360.1 234.0L360.8 234.0L361.5 234.0L362.2 234.0L362.9 234.0L363.6 234.0L364.3 234.0L365.0 234.0L365.7 234.0L366.4 234.0L367.1 234.0L367.8 234.0L368.5 234.0L369.2 234.0L369.9 234.0L370.6 234.0L371.3 234.0L372.0 234.0L372.7 234.0L373.4 234.0L374.1 234.0L374.8 234.0L375.5 234.0L376.2 234.0L376.9 234.0L377.6 234.0L378.3 234.0L379.0 234.0L379.7 234.0L380.4 234.0L381.1 234.0L381.8 234.0L382.5 234.0L383.2 234.0L383.9 234.0L384.6 234.0L385.3 234.0L386.0 234.0L386.7 234.0L387.4 234.0L388.1 234.0L388.8 234.0L389.5 234.0L390.2 234.0L390.9 234.0L391.6 234.0L392.3 234.0L393.0 234.0L393.7 234.0L394.4 234.0L395.1 234.0L395.8 234.0L396.5 234.0L397.2 234.0L397.9 234.0L398.6 234.0L399.3 234.0L400.0 234.0L400.7 234.0L401.4 234.0L402.1 234.0L402.8 234.0L403.5 234.0L404.2 234.0L404.9 234.0L405.6 234.0L406.3 234.0L407.0 234.0L407.7 234.0L408.4 234.0L409.1 234.0L409.8 234.0L410.5 234.0L411.2 234.0L411.9 234.0L412.6 234.0L413.3 234.0L414.0 234.0L414.7 234.0L415.4 234.0L416.1 234.0L416.8 234.0L417.5 234.0L418.2 234.0L418.9 234.0L419.6 234.0L420.3 234.0L421.0 234.0L421.7 234.0L422.4 234.0L423.1 234.0L423.8 234.0L424.5 234.0L425.2 234.0L425.9 234.0L426.6 234.0L427.3 234.0L428.0 234.0L428.7 234.0L429.4 234.0L430.1 234.0L430.8 234.0L431.5 234.0L432.2 234.0L432.9 234.0L433.6 234.0L434.3 234.0L435.0 234.0L435.7 234.0L436.4 234.0L437.1 234.0L437.8 234.0L438.5 234.0L439.2 234.0L439.9 234.0L440.6 234.0L441.3 234.0L442.0 234.0L442.7 234.0L443.4 234.0L444.1 234.0L444.8 234.0L445.5 234.0L446.2 234.0L446.9 234.0L447.6 234.0L448.3 234.0L449.0 234.0L449.7 234.0L450.4 234.0L451.1 234.0L451.8 234.0L452.5 234.0L453.2 234.0L453.9 234.0L454.6 234.0L455.3 234.0L456.0 234.0L456.7 234.0L457.4 234.0L458.1 234.0L458.8 234.0L459.5 234.0L460.2 234.0L460.9 234.0L461.6 234.0L462.3 234.0L463.0 234.0L463.7 234.0L464.4 234.0L465.1 234.0L465.8 234.0L466.5 234.0L467.2 234.0L467.9 234.0L468.6 234.0L469.3 234.0L470.0 234.0L470.7 234.0L471.4 234.0L472.1 234.0L472.8 234.0L473.5 234.0L474.2 234.0L474.9 234.0L475.6 234.0L476.3 234.0L477.0 234.0L477.7 234.0L478.4 234.0L479.1 234.0L479.8 234.0L480.5 234.0L481.2 234.0L481.9 234.0L482.6 234.0L483.3 234.0L484.0 234.0L484.7 234.0L485.4 234.0L486.1 234.0L486.8 234.0L487.5 234.0L488.2 234.0L488.9 234.0L489.6 234.0L490.3 234.0L491.0 234.0L491.7 234.0L492.4 234.0L493.1 234.0L493.8 234.0L494.5 234.0L495.2 234.0L495.9 234.0L496.6 234.0L497.3 234.0L498.0 234.0L498.7 234.0L499.4 234.0L500.1 234.0L500.8 234.0L501.5 234.0L502.2 234.0L502.9 234.0L503.6 234.0L504.3 234.0L505.0 234.0L505.7 234.0L506.4 234.0L507.1 234.0L507.8 234.0L508.5 234.0L509.2 234.0L509.9 234.0L510.6 234.0L511.3 234.0L512.0 234.0L512.7 234.0L513.4 234.0L514.1 234.0L514.8 234.0L515.5 234.0L516.2 234.0L516.9 234.0L517.6 234.0L518.3 234.0L519.0 234.0L519.7 234.0L520.4 234.0L521.1 234.0L521.8 234.0L522.5 234.0L523.2 234.0L523.9 234.0L524.6 234.0L525.3 234.0L526.0 234.0L526.7 234.0L527.4 234.0L528.1 234.0L528.8 234.0L529.5 234.0L530.2 234.0L530.9 234.0L531.6 234.0L532.3 234.0L533.0 234.0L533.7 234.0L534.4 234.0L535.1 234.0L535.8 234.0L536.5 234.0L537.2 234.0L537.9 234.0L538.6 234.0L539.3 234.0L540.0 234.0L540.7 234.0L541.4 234.0L542.1 234.0L542.8 234.0L543.5 234.0L544.2 234.0L544.9 234.0L545.6 234.0L546.3 234.0L547.0 234.0L547.7 234.0L548.4 234.0L549.1 234.0L549.8 234.0L550.5 234.0L551.2 234.0L551.9 234.0L552.6 234.0L553.3 234.0L554.0 234.0L554.7 234.0L555.4 234.0L556.1 234.0L556.8 234.0L557.5 234.0L558.2 234.0L558.9 234.0L559.6 234.0L560.3 234.0L561.0 234.0L561.7 234.0L562.4 234.0L563.1 234.0L563.8 234.0L564.5 234.0L565.2 234.0L565.9 234.0L566.6 234.0L567.3 234.0L568.0 234.0L568.7 234.0L569.4 234.0L570.1 234.0L570.8 234.0L571.5 234.0L572.2 234.0L572.9 234.0L573.6 234.0L574.3 234.0L575.0 234.0L575.7 234.0L576.4 234.0L577.1 234.0L577.8 234.0L578.5 234.0L579.2 234.0L579.9 234.0L580.6 234.0L581.3 234.0L582.0 234.0L582.7 234.0L583.4 234.0L584.1 234.0L584.8 234.0L585.5 234.0L586.2 234.0L586.9 234.0L587.6 234.0L588.3 234.0L589.0 234.0L589.7 234.0L590.4 234.0L591.1 234.0L591.8 234.0L592.5 38.0L593.2 38.0L593.9 38.0L594.6 38.0L595.3 38.0L596.0 38.0L596.7 38.0L597.4 38.0L598.1 38.0L598.8 38.0L599.5 38.0L600.2 38.0L600.9 38.0L601.6 38.0L602.3 38.0L603.0 38.0L603.7 38.0L604.4 38.0L605.1 38.0L605.8 38.0L606.5 38.0L607.2 38.0L607.9 38.0L608.6 38.0L609.3 38.0L610.0 38.0L610.7 38.0L611.4 38.0L612.1 38.0L612.8 38.0L613.5 38.0L614.2 38.0L614.9 38.0L615.6 38.0L616.3 38.0L617.0 38.0L617.7 38.0L618.4 38.0L619.1 38.0L619.8 38.0L620.5 38.0L621.2 38.0L621.9 38.0L622.6 38.0L623.3 38.0L624.0 38.0"/>
<path class="s1" d="M64.0 236.0L64.7 236.0L65.4 236.0L66.1 236.0L66.8 236.0L67.5 236.0L68.2 236.0L68.9 236.0L69.6 236.0L70.3 236.0L71.0 236.0L71.7 236.0L72.4 236.0L73.1 236.0L73.8 236.0L74.5 236.0L75.2 236.0L75.9 236.0L76.6 236.0L77.3 236.0L78.0 236.0L78.7 236.0L79.4 236.0L80.1 236.0L80.8 236.0L81.5 236.0L82.2 236.0L82.9 236.0L83.6 236.0L84.3 236.0L85.0 236.0L85.7 236.0L86.4 236.0L87.1 236.0L87.8 236.0L88.5 236.0L89.2 236.0L89.9 236.0L90.6 236.0L91.3 236.0L92.0 236.0L92.7 236.0L93.4 236.0L94.1 236.0L94.8 236.0L95.5 236.0L96.2 236.0L96.9 236.0L97.6 236.0L98.3 236.0L99.0 236.0L99.7 236.0L100.4 236.0L101.1 236.0L101.8 236.0L102.5 236.0L103.2 236.0L103.9 236.0L104.6 236.0L105.3 236.0L106.0 236.0L106.7 236.0L107.4 236.0L108.1 236.0L108.8 236.0L109.5 236.0L110.2 236.0L110.9 236.0L111.6 236.0L112.3 236.0L113.0 236.0L113.7 236.0L114.4 236.0L115.1 236.0L115.8 236.0L116.5 236.0L117.2 236.0L117.9 236.0L118.6 236.0L119.3 236.0L120.0 236.0L120.7 236.0L121.4 236.0L122.1 236.0L122.8 236.0L123.5 236.0L124.2 236.0L124.9 236.0L125.6 236.0L126.3 236.0L127.0 236.0L127.7 236.0L128.4 236.0L129.1 236.0L129.8 236.0L130.5 236.0L131.2 236.0L131.9 236.0L132.6 236.0L133.3 236.0L134.0 236.0L134.7 236.0L135.4 236.0L136.1 236.0L136.8 236.0L137.5 236.0L138.2 236.0L138.9 236.0L139.6 236.0L140.3 236.0L141.0 236.0L141.7 236.0L142.4 236.0L143.1 236.0L143.8 236.0L144.5 236.0L145.2 236.0L145.9 236.0L146.6 236.0L147.3 236.0L148.0 236.0L148.7 236.0L149.4 236.0L150.1 236.0L150.8 236.0L151.5 236.0L152.2 236.0L152.9 236.0L153.6 236.0L154.3 236.0L155.0 236.0L155.7 236.0L156.4 236.0L157.1 236.0L157.8 236.0L158.5 236.0L159.2 236.0L159.9 236.0L160.6 236.0L161.3 236.0L162.0 236.0L162.7 236.0L163.4 236.0L164.1 236.0L164.8 236.0L165.5 236.0L166.2 236.0L166.9 236.0L167.6 236.0L168.3 236.0L169.0 236.0L169.7 236.0L170.4 236.0L171.1 236.0L171.8 236.0L172.5 236.0L173.2 236.0L173.9 236.0L174.6 236.0L175.3 236.0L176.0 236.0L176.7 236.0L177.4 236.0L178.1 236.0L178.8 236.0L179.5 236.0L180.2 236.0L180.9 236.0L181.6 236.0L182.3 236.0L183.0 236.0L183.7 236.0L184.4 236.0L185.1 236.0L185.8 236.0L186.5 236.0L187.2 236.0L187.9 236.0L188.6 236.0L189.3 236.0L190.0 236.0L190.7 236.0L191.4 236.0L192.1 236.0L192.8 236.0L193.5 236.0L194.2 236.0L194.9 236.0L195.6 236.0L196.3 236.0L197.0 236.0L197.7 236.0L198.4 236.0L199.1 236.0L199.8 236.0L200.5 236.0L201.2 236.0L201.9 236.0L202.6 236.0L203.3 236.0L204.0 236.0L204.7 236.0L205.4 236.0L206.1 236.0L206.8 236.0L207.5 236.0L208.2 236.0L208.9 236.0L209.6 236.0L210.3 236.0L211.0 236.0L211.7 236.0L212.4 236.0L213.1 236.0L213.8 236.0L214.5 236.0L215.2 236.0L215.9 236.0L216.6 236.0L217.3 236.0L218.0 236.0L218.7 236.0L219.4 236.0L220.1 236.0L220.8 236.0L221.5 236.0L222.2 236.0L222.9 236.0L223.6 236.0L224.3 236.0L225.0 236.0L225.7 236.0L226.4 236.0L227.1 236.0L227.8 236.0L228.5 236.0L229.2 236.0L229.9 236.0L230.6 236.0L231.3 236.0L232.0 236.0L232.7 236.0L233.4 236.0L234.1 236.0L234.8 236.0L235.5 236.0L236.2 236.0L236.9 236.0L237.6 236.0L238.3 236.0L239.0 236.0L239.7 236.0L240.4 236.0L241.1 236.0L241.8 236.0L242.5 236.0L243.2 236.0L243.9 236.0L244.6 236.0L245.3 236.0L246.0 236.0L246.7 236.0L247.4 236.0L248.1 236.0L248.8 236.0L249.5 236.0L250.2 236.0L250.9 236.0L251.6 236.0L252.3 236.0L253.0 236.0L253.7 236.0L254.4 236.0L255.1 236.0L255.8 236.0L256.5 236.0L257.2 236.0L257.9 236.0L258.6 236.0L259.3 236.0L260.0 236.0L260.7 236.0L261.4 236.0L262.1 236.0L262.8 236.0L263.5 236.0L264.2 236.0L264.9 236.0L265.6 236.0L266.3 236.0L267.0 236.0L267.7 236.0L268.4 236.0L269.1 236.0L269.8 236.0L270.5 236.0L271.2 236.0L271.9 236.0L272.6 236.0L273.3 236.0L274.0 236.0L274.7 236.0L275.4 236.0L276.1 236.0L276.8 236.0L277.5 236.0L278.2 236.0L278.9 236.0L279.6 236.0L280.3 236.0L281.0 236.0L281.7 236.0L282.4 236.0L283.1 236.0L283.8 236.0L284.5 236.0L285.2 236.0L285.9 236.0L286.6 236.0L287.3 236.0L288.0 236.0L288.7 236.0L289.4 236.0L290.1 236.0L290.8 236.0L291.5 236.0L292.2 236.0L292.9 236.0L293.6 236.0L294.3 236.0L295.0 236.0L295.7 236.0L296.4 236.0L297.1 236.0L297.8 236.0L298.5 236.0L299.2 236.0L299.9 236.0L300.6 236.0L301.3 236.0L302.0 236.0L302.7 236.0L303.4 236.0L304.1 236.0L304.8 236.0L305.5 236.0L306.2 236.0L306.9 236.0L307.6 236.0L308.3 236.0L309.0 236.0L309.7 236.0L310.4 236.0L311.1 236.0L311.8 236.0L312.5 236.0L313.2 195.0L313.9 158.0L314.6 142.6L315.3 132.7L316.0 125.5L316.7 119.9L317.4 115.2L318.1 111.2L318.8 107.7L319.5 104.7L320.2 102.0L320.9 99.5L321.6 97.3L322.3 95.3L323.0 93.4L323.7 91.6L324.4 90.0L325.1 88.5L325.8 87.0L326.5 85.7L327.2 84.4L327.9 83.2L328.6 82.1L329.3 81.0L330.0 79.9L330.7 79.0L331.4 78.0L332.1 77.1L332.8 76.3L333.5 75.4L334.2 74.6L334.9 73.9L335.6 73.1L336.3 72.4L337.0 71.7L337.7 71.1L338.4 70.4L339.1 69.8L339.8 69.2L340.5 68.6L341.2 68.1L341.9 67.5L342.6 67.0L343.3 66.5L344.0 66.0L344.7 65.5L345.4 65.0L346.1 64.6L346.8 64.1L347.5 63.7L348.2 63.3L348.9 62.9L349.6 62.5L350.3 62.1L351.0 61.7L351.7 61.3L352.4 61.0L353.1 60.6L353.8 60.3L354.5 59.9L355.2 59.6L355.9 59.3L356.6 59.0L357.3 58.7L358.0 58.4L358.7 58.1L359.4 57.8L360.1 57.5L360.8 57.2L361.5 57.0L362.2 56.7L362.9 56.4L363.6 56.2L364.3 55.9L365.0 55.7L365.7 55.5L366.4 55.2L367.1 55.0L367.8 54.8L368.5 54.5L369.2 54.3L369.9 54.1L370.6 53.9L371.3 53.7L372.0 53.5L372.7 53.3L373.4 53.1L374.1 52.9L374.8 52.7L375.5 52.5L376.2 52.4L376.9 52.2L377.6 52.0L378.3 51.8L379.0 51.7L379.7 51.5L380.4 51.4L381.1 51.2L381.8 51.0L382.5 50.9L383.2 50.7L383.9 50.6L384.6 50.4L385.3 50.3L386.0 50.1L386.7 50.0L387.4 49.9L388.1 49.7L388.8 49.6L389.5 49.5L390.2 49.3L390.9 49.2L391.6 49.1L392.3 49.0L393.0 48.9L393.7 48.7L394.4 48.6L395.1 48.5L395.8 48.4L396.5 48.3L397.2 48.2L397.9 48.1L398.6 48.0L399.3 47.8L400.0 47.7L400.7 47.6L401.4 47.5L402.1 47.4L402.8 47.3L403.5 47.3L404.2 47.2L404.9 47.1L405.6 47.0L406.3 46.9L407.0 46.8L407.7 46.7L408.4 46.6L409.1 46.5L409.8 46.4L410.5 46.4L411.2 46.3L411.9 46.2L412.6 46.1L413.3 46.0L414.0 46.0L414.7 45.9L415.4 45.8L416.1 45.7L416.8 45.7L417.5 45.6L418.2 45.5L418.9 45.5L419.6 45.4L420.3 45.3L421.0 45.3L421.7 45.2L422.4 45.1L423.1 45.1L423.8 45.0L424.5 44.9L425.2 44.9L425.9 44.8L426.6 44.8L427.3 44.7L428.0 44.6L428.7 44.6L429.4 44.5L430.1 44.5L430.8 44.4L431.5 44.4L432.2 44.3L432.9 44.2L433.6 44.2L434.3 44.1L435.0 44.1L435.7 44.0L436.4 44.0L437.1 43.9L437.8 43.9L438.5 43.8L439.2 43.8L439.9 43.8L440.6 43.7L441.3 43.7L442.0 43.6L442.7 43.6L443.4 43.5L444.1 43.5L444.8 43.4L445.5 43.4L446.2 43.4L446.9 43.3L447.6 43.3L448.3 43.2L449.0 43.2L449.7 43.2L450.4 43.1L451.1 43.1L451.8 43.0L452.5 43.0L453.2 43.0L453.9 42.9L454.6 42.9L455.3 42.9L456.0 42.8L456.7 42.8L457.4 42.8L458.1 42.7L458.8 42.7L459.5 42.7L460.2 42.6L460.9 42.6L461.6 42.6L462.3 42.5L463.0 42.5L463.7 42.5L464.4 42.5L465.1 42.4L465.8 42.4L466.5 42.4L467.2 42.3L467.9 42.3L468.6 42.3L469.3 42.3L470.0 42.2L470.7 42.2L471.4 42.2L472.1 42.1L472.8 42.1L473.5 42.1L474.2 42.1L474.9 42.0L475.6 42.0L476.3 42.0L477.0 42.0L477.7 42.0L478.4 41.9L479.1 41.9L479.8 41.9L480.5 41.9L481.2 41.8L481.9 41.8L482.6 41.8L483.3 41.8L484.0 41.8L484.7 41.7L485.4 41.7L486.1 41.7L486.8 41.7L487.5 41.7L488.2 41.6L488.9 41.6L489.6 41.6L490.3 41.6L491.0 41.6L491.7 41.5L492.4 41.5L493.1 41.5L493.8 41.5L494.5 41.5L495.2 41.5L495.9 41.4L496.6 41.4L497.3 41.4L498.0 41.4L498.7 41.4L499.4 41.4L500.1 41.3L500.8 41.3L501.5 41.3L502.2 41.3L502.9 41.3L503.6 41.3L504.3 41.2L505.0 41.2L505.7 41.2L506.4 41.2L507.1 41.2L507.8 41.2L508.5 41.2L509.2 41.1L509.9 41.1L510.6 41.1L511.3 41.1L512.0 41.1L512.7 41.1L513.4 41.1L514.1 41.1L514.8 41.0L515.5 41.0L516.2 41.0L516.9 41.0L517.6 41.0L518.3 41.0L519.0 41.0L519.7 41.0L520.4 41.0L521.1 40.9L521.8 40.9L522.5 40.9L523.2 40.9L523.9 40.9L524.6 40.9L525.3 40.9L526.0 40.9L526.7 40.9L527.4 40.8L528.1 40.8L528.8 40.8L529.5 40.8L530.2 40.8L530.9 40.8L531.6 40.8L532.3 40.8L533.0 40.8L533.7 40.8L534.4 40.8L535.1 40.7L535.8 40.7L536.5 40.7L537.2 40.7L537.9 40.7L538.6 40.7L539.3 40.7L540.0 40.7L540.7 40.7L541.4 40.7L542.1 40.7L542.8 40.7L543.5 40.6L544.2 40.6L544.9 40.6L545.6 40.6L546.3 40.6L547.0 40.6L547.7 40.6L548.4 40.6L549.1 40.6L549.8 40.6L550.5 40.6L551.2 40.6L551.9 40.6L552.6 40.6L553.3 40.5L554.0 40.5L554.7 40.5L555.4 40.5L556.1 40.5L556.8 40.5L557.5 40.5L558.2 40.5L558.9 40.5L559.6 40.5L560.3 40.5L561.0 40.5L561.7 40.5L562.4 40.5L563.1 40.5L563.8 40.5L564.5 40.5L565.2 40.5L565.9 40.4L566.6 40.4L567.3 40.4L568.0 40.4L568.7 40.4L569.4 40.4L570.1 40.4L570.8 40.4L571.5 40.4L572.2 40.4L572.9 40.4L573.6 40.4L574.3 40.4L575.0 40.4L575.7 40.4L576.4 40.4L577.1 40.4L577.8 40.4L578.5 40.4L579.2 40.4L579.9 40.4L580.6 40.3L581.3 40.3L582.0 40.3L582.7 40.3L583.4 40.3L584.1 40.3L584.8 40.3L585.5 40.3L586.2 40.3L586.9 40.3L587.6 40.3L588.3 40.3L589.0 40.3L589.7 40.3L590.4 40.3L591.1 40.3L591.8 40.3L592.5 40.3L593.2 40.3L593.9 40.3L594.6 40.3L595.3 40.3L596.0 40.3L596.7 40.3L597.4 40.3L598.1 40.3L598.8 40.3L599.5 40.3L600.2 40.3L600.9 40.3L601.6 40.2L602.3 40.2L603.0 40.2L603.7 40.2L604.4 40.2L605.1 40.2L605.8 40.2L606.5 40.2L607.2 40.2L607.9 40.2L608.6 40.2L609.3 40.2L610.0 40.2L610.7 40.2L611.4 40.2L612.1 40.2L612.8 40.2L613.5 40.2L614.2 40.2L614.9 40.2L615.6 40.2L616.3 40.2L617.0 40.2L617.7 40.2L618.4 40.2L619.1 40.2L619.8 40.2L620.5 40.2L621.2 40.2L621.9 40.2L622.6 40.2L623.3 40.2L624.0 40.2"/>
<path class="axis" d="M64 236L624 236"/>
<text class="t2" x="64" y="24">reported latency</text>
<text class="t2" x="344" y="274" text-anchor="middle">percentile</text>
<circle class="f1" cx="344" cy="65.9987" r="5"/>
<text class="th" x="334" y="67.9987" text-anchor="end">open loop: p99 = 400 ms</text>
<text class="th" x="476" y="222" text-anchor="middle">closed loop: p99 = 1 ms</text>
</svg>
<figcaption>The same server, tested twice for 60 s: it answers in 1 ms but freezes once for 1 s. A closed-loop client with one connection, pacing itself at 100 requests per second, records a single slow sample out of about 5,900. An open-loop generator records all 100 requests that arrived during the freeze.</figcaption>
</figure>

```bash
# Open loop: a constant 5,000 requests/s for 60s, regardless of response time
echo "GET https://api.example.com/health" \
  | vegeta attack -rate=5000/s -duration=60s \
  | vegeta report -type='hist[0,10ms,50ms,100ms,500ms,1s]'
```

```javascript
// k6: ramp the arrival rate, not the number of virtual users
import http from 'k6/http';

export const options = {
  scenarios: {
    ramp: {
      executor: 'ramping-arrival-rate',
      startRate: 500,
      timeUnit: '1s',
      preAllocatedVUs: 200,
      maxVUs: 2000,
      stages: [
        { target: 5000, duration: '5m' },   // ramp to 5,000 req/s
        { target: 5000, duration: '10m' },  // hold at peak
      ],
    },
  },
  thresholds: { http_req_duration: ['p(99)<300'] },
};

export default function () {
  http.get('https://api.example.com/health');
}
```

### Realistic Load

Uniform synthetic load understates risk because production traffic is bursty and skewed. Three refinements make load tests predictive:

- **Skewed key distributions.** Real workloads are often Zipfian: a few keys receive most of the traffic and overload individual shards or partitions.
- **Replayed or shadowed production traffic**, so the request mix, payload sizes, and cache-hit ratios match reality.
- **Load combined with faults.** Running a load test while a nemesis partitions the cluster or kills a node exercises failover at realistic traffic, which is where the most expensive surprises are found.

## A Testing Strategy

No single technique is sufficient. Together they form defense in depth:

| Technique | Catches | Misses | When to run |
|-----------|---------|--------|-------------|
| **Property-based** | Logic bugs, broken invariants and algebraic laws, edge-case inputs | Rare schedules, real-infrastructure faults | Every CI run |
| **Deterministic simulation** | Concurrency and recovery bugs, with exact replay | Bugs in components outside the simulation | Every CI run, plus nightly seed sweeps |
| **Model checking** | Design flaws in protocols | Implementation bugs | When designing or changing a protocol |
| **Jepsen-style** | Consistency violations in the real, deployed system | Performance problems, slow leaks | Per release or major change |
| **Chaos engineering** | Unmodeled failure modes, gaps in alerting and runbooks | Faults nobody thought to inject | Continuously at low blast radius, plus game days |
| **Load and stress** | Saturation collapse, tail amplification, retry storms | Logical correctness | Before releases, capacity changes, and peak events |

If you have none of these, start with the cheapest that reaches a failure path: a fault-injecting client in the integration tests, a property test for every merge function and codec, and one open-loop load test that includes a spike and its aftermath.

## See also

- [Resilience Patterns](resilience-patterns.html): the timeouts, retries, and breakers that fault injection exercises
- [Consensus & Coordination](consensus-and-coordination.html): the consistency models that checkers verify against
- [Observability in Practice](observability.html): the steady-state signals a chaos experiment needs
- [Advanced Testing](../testing/advanced-testing.html): property-based testing and fuzzing for a single service

### Further Reading

- [Principles of Chaos Engineering](https://principlesofchaos.org/)
- [Jepsen analyses](https://jepsen.io/analyses) and the [Jepsen consistency models map](https://jepsen.io/consistency)
- Kingsbury and Alvaro, "Elle: Inferring Isolation Anomalies from Experimental Observations," VLDB 2020
- Newcombe et al., "How Amazon Web Services Uses Formal Methods," CACM 2015
- Dean and Barroso, "The Tail at Scale," CACM 2013
- Bronson et al., "Metastable Failures in Distributed Systems," HotOS 2021
