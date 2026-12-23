---
layout: docs
title: "Languages & Runtimes: Concurrency & Memory Models"
description: "Races, locks, atomics and memory models, then the ways languages organise concurrent work: threads, async, actors, channels and structured concurrency."
permalink: /docs/languages/concurrency.html
---

**Concurrency** is dealing with several things whose lifetimes overlap. **Parallelism** is doing several at the same instant. A single-threaded server juggling a thousand connections is concurrent and not parallel; a matrix multiplication on 16 cores is parallel and barely concurrent. The first is about structure and the second about speed.

This page starts with what goes wrong when threads share memory, works down to what the hardware promises, and then climbs back up to the structures that keep most code away from those problems.

## A lost update

`x = x + 1` looks like one action. It is three: read `x` into a register, add one, write it back. If two threads interleave those steps, one increment can disappear.

{% include lab.html id="race-condition" title="Two threads, one counter" caption="Both threads have just read 0, so an update is already certain to be lost: the bars show every schedule still possible. Press Reset and step the threads yourself. Then try two increments per thread, and compare the mutex, the CAS loop and fetch_add." %}

With one increment each there are 20 possible schedules and only 2 are correct: those in which one thread finishes before the other starts. With two increments each there are 924 schedules and 6 are correct. These are counts of schedules, not probabilities. On a real machine the unlucky ones may be so rare that tests pass for months.

Or they may be common. Two threads each adding one to a shared counter a million times, with separate atomic loads and stores, should reach 2,000,000. Four runs on a desktop PC gave 1,031,061, 1,171,821, 1,038,583 and 1,287,336.

Two terms are often confused:

- A **race condition** is a flaw in logic: the result depends on timing. "Check that the balance is enough, then withdraw" is one, even if each step is perfectly synchronised.
- A **data race** is a specific technical event: two threads access the same location, at least one writes, at least one access is not atomic, and nothing orders them. The program above has a race condition and no data race.

Removing all data races does not remove all race conditions. It is still the first step, because a data race can void every guarantee the language gives.

## Three ways out

Trouble needs memory that is **shared**, **mutable** and **unsynchronised**. Remove any one of the three and it goes away. The cheapest fix is usually not to share (give each thread its own data and combine at the end), and the next cheapest is not to mutate (publish immutable values). When state must be shared and mutable, synchronise it.

### Locks

A mutex turns a sequence of steps into one indivisible step, as seen by everyone else who takes the same lock. The lock protects data, not code, so the discipline is to know which lock guards which data. Rust puts this in the type: the counter is *inside* the mutex and cannot be reached without locking.

```rust
use std::sync::Mutex;
use std::thread;

fn main() {
    let x = Mutex::new(0);
    thread::scope(|s| {
        for _ in 0..2 {
            s.spawn(|| {
                for _ in 0..1_000_000 {
                    *x.lock().unwrap() += 1;
                }
            });
        }
    }); // both threads have been joined here
    println!("{}", x.into_inner().unwrap()); // 2000000
}
```

Use a plain integer and `x += 1` in both closures, and this does not compile: `cannot borrow x as mutable more than once at a time`.

What goes wrong with locks:

- **Deadlock.** Thread 1 holds A and wants B while thread 2 holds B and wants A. It takes four conditions together: exclusive resources, holding one while waiting for another, no forced release, and a cycle of waiters. Break the cycle by always taking locks in one global order. `std::scoped_lock` in C++ acquires several at once safely.
- **Calling out while holding a lock.** A callback, a log call or an `await` inside a critical section may block, or may come back for the same lock.
- **Waiting without a loop.** A condition variable can wake for no reason, and another thread may consume the condition first. Always wait in a loop that tests the predicate.
- **Convoys and priority inversion.** One slow holder delays everyone. A low-priority holder can delay a high-priority waiter indefinitely unless the lock supports priority inheritance.

An uncontended lock is cheap, often a single atomic instruction in user space. Contention is what costs, and the fix is to hold the lock for less time or to split the data across several locks. A reader-writer lock helps only when reads are long and writes are rare, since its own bookkeeping is a shared write.

### Atomics

Processors provide indivisible read-modify-write instructions. `fetch_add` does a whole increment. **Compare-and-swap** (CAS) is the general tool: *if this location still holds `old`, store `new`; otherwise tell me what it holds*. Any single-word update can be built as a loop around it.

```cpp
#include <atomic>

// Raise `hi` to at least v, whatever other threads are doing.
void raise_to(std::atomic<int>& hi, int v) {
    int old = hi.load(std::memory_order_relaxed);
    while (old < v && !hi.compare_exchange_weak(old, v)) {
        // on failure, `old` has been refreshed with the current value: test again
    }
}
```

Atomic does not mean free. To write a cache line a core must own it exclusively, so threads updating one location pass its line around and take turns.

<figure class="fig">
<svg viewBox="0 0 720 330" role="img" aria-label="Total increments per second against thread count for a mutex, one atomic, and per-thread counters">
  <path class="grid" d="M66 280.0H560"/>
  <text class="t2" x="58" y="284" text-anchor="end">10 M</text>
  <path class="grid" d="M66 196.0H560"/>
  <text class="t2" x="58" y="200" text-anchor="end">100 M</text>
  <path class="grid" d="M66 112.0H560"/>
  <text class="t2" x="58" y="116" text-anchor="end">1 G</text>
  <path class="grid" d="M66 28.0H560"/>
  <text class="t2" x="58" y="32" text-anchor="end">10 G</text>
  <path class="axis" d="M66.0 280v5"/>
  <text class="t2" x="66" y="300" text-anchor="middle">1</text>
  <path class="axis" d="M189.5 280v5"/>
  <text class="t2" x="189.5" y="300" text-anchor="middle">2</text>
  <path class="axis" d="M313.0 280v5"/>
  <text class="t2" x="313" y="300" text-anchor="middle">4</text>
  <path class="axis" d="M436.5 280v5"/>
  <text class="t2" x="436.5" y="300" text-anchor="middle">8</text>
  <path class="axis" d="M560.0 280v5"/>
  <text class="t2" x="560" y="300" text-anchor="middle">16</text>
  <path class="axis" d="M66 28V280H560"/>
  <text class="t2" x="66" y="14">increments per second, all threads together (log scale)</text>
  <text class="t2" x="313" y="320" text-anchor="middle">threads</text>
  <path class="s1" d="M66.0 133.5L189.5 109.5L313.0 83.2L436.5 64.8L560.0 49.6"/>
  <circle class="f1" cx="66" cy="133.486" r="4"/>
  <circle class="f1" cx="189.5" cy="109.515" r="4"/>
  <circle class="f1" cx="313" cy="83.2183" r="4"/>
  <circle class="f1" cx="436.5" cy="64.8304" r="4"/>
  <circle class="f1" cx="560" cy="49.6322" r="4"/>
  <text class="t2" x="570" y="53.6322">one counter per thread</text>
  <path class="s2" d="M66.0 133.3L189.5 173.5L313.0 188.9L436.5 196.5L560.0 193.8"/>
  <circle class="f2" cx="66" cy="133.25" r="4"/>
  <circle class="f2" cx="189.5" cy="173.459" r="4"/>
  <circle class="f2" cx="313" cy="188.896" r="4"/>
  <circle class="f2" cx="436.5" cy="196.514" r="4"/>
  <circle class="f2" cx="560" cy="193.806" r="4"/>
  <text class="t2" x="570" y="189.806">one shared atomic</text>
  <path class="s3" d="M66.0 164.4L189.5 175.7L313.0 191.1L436.5 207.1L560.0 213.0"/>
  <circle class="f3" cx="66" cy="164.383" r="4"/>
  <circle class="f3" cx="189.5" cy="175.668" r="4"/>
  <circle class="f3" cx="313" cy="191.06" r="4"/>
  <circle class="f3" cx="436.5" cy="207.083" r="4"/>
  <circle class="f3" cx="560" cy="212.971" r="4"/>
  <text class="t2" x="570" y="226.971">one mutex</text>
</svg>
<figcaption>Total throughput of threads doing nothing but incrementing, best of 25 runs on a 16-core Ryzen 9 7950X3D (GCC 14.2, Windows; other work was running, so read the shape and not the second digit). Adding threads to one shared counter makes the whole system slower than one thread. Giving each its own cache line, and summing at the end, scales.</figcaption>
</figure>

At 16 threads the shared atomic manages less than a fifth of what one thread achieves alone. The per-thread counters are about 50 times faster than the shared one. In the same test, per-thread counters packed next to each other in one cache line were as slow as the shared atomic. That is [false sharing](../optimization/cpu-optimization.html#false-sharing).

## Memory models

So far we have imagined that threads take turns, one operation at a time, each seeing the latest value. That ideal is **sequential consistency**. Neither compilers nor processors provide it by default.

<figure class="fig">
<svg viewBox="0 0 720 300" role="img" aria-label="Two cores whose writes wait in private store buffers while their reads go to the cache">
  <defs><marker id="ah10" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="11" markerHeight="11" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="box" x="20" y="10" width="320" height="186" rx="4"/>
  <text class="th" x="32" y="32">Core 1</text>
  <rect class="w1" x="32" y="44" width="126" height="54" rx="4"/>
  <text class="tm" x="44" y="66">x = 1</text>
  <text class="tm" x="44" y="86">r1 = y   // 0</text>
  <rect class="box" x="200" y="122" width="126" height="56" rx="4"/>
  <text class="t2" x="263" y="142" text-anchor="middle">store buffer</text>
  <text class="tm" x="263" y="164" text-anchor="middle">x = 1</text>
  <path class="edge" d="M159 60H263V121" marker-end="url(#ah10)"/>
  <text class="t2" x="170" y="52">write: queued</text>
  <path class="edge" d="M76 235V99" marker-end="url(#ah10)"/>
  <text class="t2" x="84" y="150">read: goes</text>
  <text class="t2" x="84" y="166">straight through</text>
  <path class="edge dash" d="M263 179V235" marker-end="url(#ah10)"/>
  <text class="t2" x="270" y="216">later</text>
  <rect class="box" x="380" y="10" width="320" height="186" rx="4"/>
  <text class="th" x="392" y="32">Core 2</text>
  <rect class="w2" x="392" y="44" width="126" height="54" rx="4"/>
  <text class="tm" x="404" y="66">y = 1</text>
  <text class="tm" x="404" y="86">r2 = x   // 0</text>
  <rect class="box" x="560" y="122" width="126" height="56" rx="4"/>
  <text class="t2" x="623" y="142" text-anchor="middle">store buffer</text>
  <text class="tm" x="623" y="164" text-anchor="middle">y = 1</text>
  <path class="edge" d="M519 60H623V121" marker-end="url(#ah10)"/>
  <text class="t2" x="530" y="52">write: queued</text>
  <path class="edge" d="M436 235V99" marker-end="url(#ah10)"/>
  <text class="t2" x="444" y="150">read: goes</text>
  <text class="t2" x="444" y="166">straight through</text>
  <path class="edge dash" d="M623 179V235" marker-end="url(#ah10)"/>
  <text class="t2" x="630" y="216">later</text>
  <rect class="hot" x="20" y="236" width="680" height="46" rx="4"/>
  <text class="tm" x="360" y="264" text-anchor="middle">coherent caches and memory:   x = 0,   y = 0</text>
</svg>
<figcaption>Both reads can return 0. Each write is waiting in its own core's buffer, invisible to the other core, when the reads are served. No interleaving of the four statements produces this result.</figcaption>
</figure>

Start with `x = y = 0`. Core 1 runs `x = 1; r1 = y` while core 2 runs `y = 1; r2 = x`. Under any interleaving at least one core sees the other's write, so `r1 = r2 = 0` should be impossible. It happens. On the same Ryzen desktop, five million rounds of this test with relaxed atomics produced both zeros between 306,000 and 409,000 times, or 6 to 8%. With sequentially consistent atomics the count was zero.

The hardware is not broken. Waiting for each write to reach the cache would waste a great deal of time, and a single-threaded program can never tell the difference. Compilers do the same kind of thing when they keep a variable in a register or move a load out of a loop.

Architectures differ in how much they relax. x86-64 allows only the reordering shown here, a later load passing an earlier store to a different address. Arm, POWER and RISC-V allow nearly any reordering of independent accesses. Code with a missing barrier can therefore run for years on x86 and fail on a phone or an Arm server.

### Happens-before

A language memory model hides these differences behind one relation. Within a thread, earlier statements are *sequenced before* later ones. Between threads, certain pairs of operations *synchronise*: unlocking a mutex with the next lock of it, sending on a channel with the matching receive, finishing a thread with joining it, a release store with an acquire load that reads its value. **Happens-before** is what you get by following those edges.

> **The contract.** If every pair of conflicting accesses is ordered by happens-before, so that there are no data races, the program behaves as if it were sequentially consistent. You may then reason with simple interleavings. This is called DRF-SC, and it is the reason to care about data races even when they look harmless.
{: .key }

The most common pattern is publishing data through a flag:

```cpp
#include <atomic>
#include <cassert>
#include <thread>

int payload = 0;                  // ordinary memory
std::atomic<bool> ready{false};

void producer() {
    payload = 42;
    ready.store(true, std::memory_order_release);
}

void consumer() {
    while (!ready.load(std::memory_order_acquire)) { }
    assert(payload == 42);        // cannot fail
}

int main() {
    std::jthread a(producer), b(consumer);
}
```

<figure class="fig">
<svg viewBox="0 0 720 250" role="img" aria-label="Happens-before edges in the message-passing example">
  <defs><marker id="ah11" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="11" markerHeight="11" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="150" y="20" text-anchor="middle">Producer</text>
  <text class="th" x="560" y="20" text-anchor="middle">Consumer</text>
  <rect class="w1" x="30" y="36" width="250" height="38" rx="4"/>
  <text class="tm" x="155" y="60" text-anchor="middle">payload = 42</text>
  <rect class="w1" x="30" y="130" width="250" height="38" rx="4"/>
  <text class="tm" x="155" y="154" text-anchor="middle">ready.store(true, release)</text>
  <rect class="w2" x="440" y="130" width="250" height="38" rx="4"/>
  <text class="tm" x="565" y="154" text-anchor="middle">ready.load(acquire) is true</text>
  <rect class="w2" x="440" y="204" width="250" height="38" rx="4"/>
  <text class="tm" x="565" y="228" text-anchor="middle">read payload: 42</text>
  <path class="edge" d="M155 75V129" marker-end="url(#ah11)"/>
  <text class="t2" x="163" y="106">sequenced before</text>
  <path class="sa" d="M281 149H439" marker-end="url(#ah11)"/>
  <text class="t2" x="360" y="140" text-anchor="middle">synchronises with</text>
  <path class="edge" d="M565 169V203" marker-end="url(#ah11)"/>
  <text class="t2" x="573" y="190">sequenced before</text>
  <path class="edge dash" d="M281 55H708V223H691" marker-end="url(#ah11)"/>
  <text class="t2" x="300" y="47">so: happens before</text>
</svg>
<figcaption>Follow the arrows from the write of <code>payload</code> to the read. Sequenced-before inside each thread and synchronises-with between them make an unbroken path, so the read must see 42. Make <code>ready</code> relaxed and the middle edge disappears.</figcaption>
</figure>

Without the release-acquire pair, the compiler or an Arm processor may let the consumer see `ready` before `payload`. If `ready` were an ordinary `bool`, the compiler could also read it once and loop forever.

### Choosing an ordering

| C++ and Rust ordering | Promises | Typical use |
|---|---|---|
| `relaxed` | Atomicity, and one agreed order per location. No ordering of other memory | Statistics counters |
| `acquire` / `release` | What came before the release is visible after the acquire | Flags, queues, locks |
| `seq_cst` (C++ default) | The above, plus a single total order of all `seq_cst` operations | Anything you have not proved needs less |

Acquire and release are not enough for the store-buffer example, which needs a store ordered before a later load of something else. That is precisely what `seq_cst` adds, and it is why Dekker- and Peterson-style algorithms need it. Start with `seq_cst`, and weaken only with a measurement and a written argument.

### What a data race means in each language

| Language | Consequence of a data race |
|---|---|
| C, C++, unsafe Rust | Undefined behaviour: anything, including code the optimiser has deleted |
| Safe Rust | Does not compile |
| Java, Kotlin | Bounded. You read some value that was really written, perhaps a stale one. Plain `long` and `double` may tear. `volatile` gives ordering |
| Go | Reads of a machine word return some written value. Races on multi-word values (interfaces, slices, strings) can mix two writes and corrupt memory |
| C# | Aligned word-sized accesses do not tear; `volatile` and `Interlocked` give ordering |
| JavaScript | Possible only through `SharedArrayBuffer`; defined, but values may be stale or torn |
| Python | The language reference defines no formal model. Individual operations on built-in containers are protected; sequences of them are not |

## Lock-free code, and why to avoid writing it

An algorithm is **lock-free** if some thread always makes progress, even when others are stopped at the worst moment, and **wait-free** if every thread does. This matters in interrupt handlers, real-time audio and kernels. It is a guarantee about progress, not speed: under contention a lock-free structure still fights over cache lines, and a failed CAS is wasted work.

The traps are subtle. The best known is **ABA**: a value changes from A to B and back to A, and a CAS that compares only the value sees no change.

<figure class="fig">
<svg viewBox="0 0 720 236" role="img" aria-label="The ABA problem on a lock-free stack in three steps">
  <defs><marker id="ah12" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="11" markerHeight="11" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="box" x="2" y="46" width="228" height="184" rx="4"/>
  <text class="th" x="4" y="18">1. Thread 1 reads</text>
  <text class="t2" x="4" y="37">top is A, next is B</text>
  <text class="tm" x="16" y="74">top</text>
  <path class="edge" d="M48 70H83" marker-end="url(#ah12)"/>
  <rect class="w1" x="84" y="56" width="64" height="30" rx="4"/>
  <text class="th" x="116" y="76" text-anchor="middle">A</text>
  <text class="t2" x="156" y="76"></text>
  <rect class="w1" x="84" y="116" width="64" height="30" rx="4"/>
  <text class="th" x="116" y="136" text-anchor="middle">B</text>
  <text class="t2" x="156" y="136"></text>
  <rect class="w1" x="84" y="176" width="64" height="30" rx="4"/>
  <text class="th" x="116" y="196" text-anchor="middle">C</text>
  <text class="t2" x="156" y="196"></text>
  <path class="edge" d="M116 87V115" marker-end="url(#ah12)"/>
  <path class="edge" d="M116 147V175" marker-end="url(#ah12)"/>
  <rect class="box" x="246" y="46" width="228" height="184" rx="4"/>
  <text class="th" x="248" y="18">2. Thread 2 runs</text>
  <text class="t2" x="248" y="37">pop A, pop B, push A</text>
  <text class="tm" x="260" y="74">top</text>
  <path class="edge" d="M292 70H327" marker-end="url(#ah12)"/>
  <rect class="w1" x="328" y="56" width="64" height="30" rx="4"/>
  <text class="th" x="360" y="76" text-anchor="middle">A</text>
  <text class="t2" x="400" y="76"></text>
  <rect class="box dash" x="328" y="116" width="64" height="30" rx="4"/>
  <text class="th" x="360" y="136" text-anchor="middle">B</text>
  <text class="t2" x="400" y="136">freed</text>
  <rect class="w1" x="328" y="176" width="64" height="30" rx="4"/>
  <text class="th" x="360" y="196" text-anchor="middle">C</text>
  <text class="t2" x="400" y="196"></text>
  <path class="edge" d="M327 80C294 110 294 170 327 190" marker-end="url(#ah12)"/>
  <rect class="box" x="490" y="46" width="228" height="184" rx="4"/>
  <text class="th" x="492" y="18">3. Thread 1 resumes</text>
  <text class="t2" x="492" y="37">CAS(top, A, B) succeeds</text>
  <text class="tm" x="504" y="74">top</text>
  <rect class="w1" x="572" y="56" width="64" height="30" rx="4"/>
  <text class="th" x="604" y="76" text-anchor="middle">A</text>
  <text class="t2" x="644" y="76">popped</text>
  <rect class="box dash" x="572" y="116" width="64" height="30" rx="4"/>
  <text class="th" x="604" y="136" text-anchor="middle">B</text>
  <text class="t2" x="644" y="136">freed</text>
  <rect class="w1" x="572" y="176" width="64" height="30" rx="4"/>
  <text class="th" x="604" y="196" text-anchor="middle">C</text>
  <text class="t2" x="644" y="196"></text>
  <path class="s2" d="M520 80V131H571" marker-end="url(#ah12)"/>
</svg>
<figcaption>Popping a lock-free stack. Thread 1 read <code>top = A</code> and <code>next = B</code>, then stalled. The comparison succeeds because the address is the same, although the stack underneath has changed, and <code>top</code> now points at freed memory.</figcaption>
</figure>

Behind ABA is a deeper problem, **memory reclamation**. In a lock-free structure you may unlink a node while another thread is still reading it, so when can it be freed?

- **Tagged pointers** pair the pointer with a counter that changes on every update, using a double-width CAS. This solves ABA but not reclamation.
- **Hazard pointers** let each thread announce which nodes it is reading. A node is freed only when nobody has announced it.
- **Epochs and RCU** free a node once every thread has passed through a point where it held no references. Reads become nearly free, at the cost of delayed freeing. The Linux kernel relies on this heavily.
- **A garbage collector** solves it outright, and with it ABA for freshly allocated nodes. This is one reason why `java.util.concurrent` is so rich.

Use the library version: `ConcurrentHashMap`, `crossbeam`, `folly`, `moodycamel::ConcurrentQueue`. If you must write one, test it with a tool that explores interleavings, listed [below](#finding-the-bugs).

## Tasks: threads, async and fibres

The other half of concurrency is waiting. How many tasks must exist at once follows from Little's law: concurrency = arrival rate × time in the system. A service handling 10,000 requests per second at 50 ms each holds 500 in flight. If a dependency slows to 2 seconds, it holds 20,000. One OS thread per request is comfortable in the first case and strained in the second.

| | OS thread | Lightweight thread | `async` task |
|---|---|---|---|
| Scheduled by | Kernel, preemptive | Runtime, onto a few OS threads | Event loop or executor, at each `await` |
| Stack | Fixed reservation, often 8 MB of address space on Linux | Small and growable; 2 KB initially in Go | None: the compiler builds a state machine |
| Blocking call | Fine | The runtime parks the task | Stalls every task on that thread |
| Examples | C, C++, Rust `std::thread` | Go, Java virtual threads, Erlang | JavaScript, Python, C#, Rust |

An `async` function is compiled into an object that remembers where it stopped. This is compact and makes every suspension point visible in the source, which is useful: between two `await`s in a single-threaded event loop, nothing else runs. **Across an `await`, anything may have changed.**

```javascript
// Broken, although JavaScript is single-threaded
async function withdraw(account, amount) {
  const balance = await db.read(account);        // another withdraw can run here
  if (balance >= amount) {
    await db.write(account, balance - amount);   // and overwrite it here
  }
}
```

This is the lost update again, with no threads at all. Do it in one step in the database, as [Transactions & Concurrency](../technology/database-design/transactions-and-concurrency.html) explains.

The usual complaint about async is that it divides a language in two. An async function can be called properly only from another, so the property spreads upwards and libraries appear in two versions. Lightweight threads avoid this by making blocking cheap. Java took that route in version 21, and since JDK 24 a virtual thread that blocks inside `synchronized` no longer ties up its carrier thread. Zig 0.16 took another: functions that do I/O receive an `Io` object, and the caller decides whether it is threaded or something else.

Two rules cover most async faults. Never run a long computation or a blocking call on the event loop; hand it to a thread pool. And never start a task without something that will await it, which is the subject of [structured concurrency](#structured-concurrency).

## Message passing

> Do not communicate by sharing memory; instead, share memory by communicating.
{: .quote }

The Go proverb describes a style much older than Go. There are two main forms.

**Communicating sequential processes** (CSP; Hoare, 1978) has anonymous workers and named *channels*. Sending on an unbuffered channel waits for a receiver, so communication is also synchronisation. This is the style of Go, Clojure's core.async and Kotlin channels.

**Actors** (Hewitt, 1973) have named workers, each with private state and a mailbox. Sending never waits. Each actor handles one message at a time, so its state needs no lock. In Erlang and Akka an actor can live on another machine, and a *supervisor* restarts those that crash.

```go
package main

import (
	"fmt"
	"sync"
)

func main() {
	jobs := make(chan int)
	results := make(chan int)

	var wg sync.WaitGroup
	for range 4 { // four workers share one queue
		wg.Go(func() {
			for n := range jobs { // ends when jobs is closed and empty
				results <- n * n
			}
		})
	}
	go func() {
		for i := 1; i <= 100; i++ {
			jobs <- i
		}
		close(jobs)
		wg.Wait()
		close(results)
	}()

	sum := 0
	for r := range results {
		sum += r
	}
	fmt.Println(sum) // 338350
}
```

Messages do not abolish concurrency bugs. Two actors waiting for each other's reply are deadlocked. A goroutine sending to a channel nobody reads leaks for ever; Go 1.27 includes a `goroutineleak` profile that finds many of these. An unbounded mailbox turns overload into memory exhaustion, so bound the queues and decide what happens when they are full. The same questions return between machines, in [Message Brokers & Streaming](../event-driven/message-brokers.html).

## Structured concurrency

`go f()`, `create_task(f())` and `new Thread(f).start()` share a problem: the new task belongs to nobody. If it fails, who hears? If the caller gives up, who stops it? **Structured concurrency** applies the lesson of structured programming. A task may be started only inside a block, and the block does not end until all of its tasks have.

<figure class="fig">
<svg viewBox="0 0 720 270" role="img" aria-label="Task lifetimes with unstructured spawning and inside a task group">
  <defs><marker id="ah13" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="11" markerHeight="11" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="4" y="18">Spawn and forget</text>
  <text class="tm" x="4" y="62">page()</text>
  <text class="tm" x="4" y="108">user</text>
  <text class="tm" x="4" y="154">ads</text>
  <text class="tm" x="4" y="200">feed</text>
  <rect class="w1" x="62" y="46" width="110" height="24" rx="4"/>
  <text class="t2" x="178" y="62">returns</text>
  <rect class="w2" x="84" y="92" width="70" height="24" rx="4"/>
  <rect class="w2" x="94" y="138" width="100" height="24" rx="4"/>
  <rect class="w2" x="104" y="184" width="236" height="24" rx="4"/>
  <text class="t2" x="214" y="155">error, logged at best</text>
  <text class="t2" x="212" y="201">still running</text>
  <text class="th" x="200" y="155" text-anchor="middle">✕</text>
  <path class="edge dash" d="M172 32V222"/>
  <path class="axis" d="M62 238H344" marker-end="url(#ah13)"/>
  <text class="t2" x="203" y="258" text-anchor="middle">time</text>
  <text class="th" x="370" y="18">Task group</text>
  <rect class="hot" x="432" y="32" width="206" height="190" rx="4"/>
  <text class="tm" x="370" y="62">page()</text>
  <text class="tm" x="370" y="108">user</text>
  <text class="tm" x="370" y="154">ads</text>
  <text class="tm" x="370" y="200">feed</text>
  <rect class="w1" x="428" y="46" width="282" height="24" rx="4"/>
  <rect class="w2" x="450" y="92" width="70" height="24" rx="4"/>
  <rect class="w2" x="460" y="138" width="110" height="24" rx="4"/>
  <text class="th" x="578" y="155" text-anchor="middle">✕</text>
  <rect class="w2" x="470" y="184" width="118" height="24" rx="4"/>
  <text class="th" x="596" y="201" text-anchor="middle">✕</text>
  <path class="s2" d="M584 156V183" marker-end="url(#ah13)"/>
  <text class="t2" x="476" y="201">cancelled</text>
  <text class="t2" x="644" y="63">raises</text>
  <path class="axis" d="M428 238H710" marker-end="url(#ah13)"/>
  <text class="t2" x="569" y="258" text-anchor="middle">time</text>
</svg>
<figcaption>Time runs right. Left: spawned tasks outlive the function that started them, and one failure goes unseen. Right: the block cannot be left until every child has finished; when <code>ads</code> fails, its siblings are cancelled and the error is raised in the parent.</figcaption>
</figure>

In Python this is `asyncio.TaskGroup`:

```python
import asyncio

async def fetch(name, seconds, fail=False):
    try:
        await asyncio.sleep(seconds)
        if fail:
            raise RuntimeError(f"{name} failed")
        return name
    except asyncio.CancelledError:
        print(f"{name}: cancelled, cleaning up")
        raise                      # always re-raise after cleaning up

async def page():
    async with asyncio.TaskGroup() as tg:
        user = tg.create_task(fetch("user", 0.1))
        ads = tg.create_task(fetch("ads", 0.2, fail=True))
        feed = tg.create_task(fetch("feed", 5.0))
    return user.result(), ads.result(), feed.result()

try:
    asyncio.run(page())
except* RuntimeError as group:
    print("page failed:", group.exceptions[0])
```

```text
feed: cancelled, cleaning up
page failed: ads failed
```

It ends after 0.2 seconds, not 5, with nothing left running and the error where a caller can handle it. By contrast, `asyncio.gather` with default settings raises the first error and leaves the other tasks running.

Cancellation is cooperative nearly everywhere. A task stops at its next suspension point, or when it checks a token, so a tight loop that never checks cannot be cancelled.

| Language | Facility | Status, December 2026 |
|---|---|---|
| Kotlin | `coroutineScope`, `supervisorScope` | Stable; the default style |
| Swift | `async let`, `withTaskGroup` | Stable |
| Python | `asyncio.TaskGroup` (3.11); the idea was popularised by Trio | Stable; 3.15 adds `TaskGroup.cancel()` |
| Rust | `std::thread::scope` for threads; `JoinSet` in Tokio | Stable; nothing for async in the standard library |
| Java | `StructuredTaskScope` | Seventh preview in JDK 27. Scoped values have been final since JDK 25 |
| Go | By convention: `errgroup` with a `context` | A library, not enforced |

## Free-threaded Python

CPython has traditionally held a **global interpreter lock** (GIL), so only one thread at a time executes Python bytecode. Threads helped with I/O and with native code that releases the lock, such as NumPy, but not with Python loops.

The GIL protects the interpreter. It was never a promise about your code. This function, run by four threads three million times each on ordinary Python 3.13, ended at 7,243,504 instead of 12,000,000:

```python
def work(n):
    global counter
    for _ in range(n):
        counter = ident(counter) + 1    # ident(x) just returns x
```

With a plain `counter += 1` the same test lost nothing, because CPython currently switches threads only at certain points, such as calls and backward jumps. That is an accident of the implementation and not something to rely on.

A separate **free-threaded build** removes the GIL. As of December 2026:

- It arrived as an experiment in 3.13 and became officially supported, though not the default, in 3.14 ([PEP 779](https://peps.python.org/pep-0779/)). No date has been set for making it the default.
- Single-threaded code is slower by about 1% on Apple silicon to 8% on x86-64 Linux, on average over the pyperformance suite, according to the [3.15 documentation](https://docs.python.org/3/howto/free-threading-python.html).
- `dict`, `list` and `set` use internal locks, so one operation will not corrupt them. Compound operations still need a `threading.Lock`, and sharing one iterator between threads is unsafe.
- Importing an extension module that does not declare support turns the GIL back on, with a warning. Check with `sys._is_gil_enabled()`.
- Python 3.15 adds `abi3t`, a stable ABI for free-threaded extensions, so that a package need not build a separate binary for each version.

For CPU-bound pure Python that parallelises well, it is worth testing now. If the time is spent in native libraries, the GIL was probably not your bottleneck.

## Which tool for which job

| Situation | Start with |
|---|---|
| CPU-bound work over a collection | A data-parallel library: Rayon, `parallelStream`, `Parallel.For`, a process pool in Python |
| Many tasks that mostly wait | Virtual threads or goroutines if you have them, otherwise `async` |
| A pipeline of stages | Bounded queues or channels between them |
| Small shared state | One mutex, held briefly |
| A counter or a flag | An atomic |
| Read constantly, changed rarely | An immutable snapshot behind an atomic pointer |
| Independent components that may fail | Actors, or separate processes |

## Finding the bugs

Ordinary tests see only the few schedules that the machine happens to produce. Use tools that look further.

- **Race detectors** watch happens-before at run time: ThreadSanitizer for C and C++ (`-fsanitize=thread`), `go test -race` for Go. They report races on code that actually ran, even if nothing went wrong that time.
- **Interleaving explorers** try schedules systematically, as the lab above does: Loom and Shuttle for Rust, jcstress for Java, Coyote for .NET. Miri interprets Rust and detects both undefined behaviour and data races.
- **Model checkers** such as TLA+ and SPIN check the design before the code exists. They pay off for protocols, as in [Distributed Systems Theory](../advanced/distributed-systems-theory/#formal-verification).

## See also

- [Compilers & Runtimes](compilers-and-runtimes.html): why compilers reorder, and how collectors race with your program
- [CPU Profiling & Tuning](../optimization/cpu-optimization.html): cache lines, false sharing and parallel speed-up
- [Transactions & Concurrency](../technology/database-design/transactions-and-concurrency.html): the same anomalies, solved by isolation levels
- [Client-Side Consistency](../distributed-systems/client-side-consistency.html): ordering guarantees when the "threads" are machines
