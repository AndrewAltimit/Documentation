---
layout: docs
title: "Linux: Processes & Memory"
description: "How Linux creates processes, shares CPU time, translates and reclaims memory, and confines groups of processes with cgroups and namespaces."
permalink: /docs/linux/processes-and-memory.html
---

This page explains the two resources every program uses without asking: CPU time and memory. By the end you should be able to predict how two busy programs will share a core, explain why a container at 20% CPU is stalling, read `free` correctly, and say why the OOM killer chose its victim.

## Tasks: processes and threads

The kernel schedules **tasks**. A thread is a task; a process is a group of tasks that share one address space. Both come from the same system call, `clone()`, whose flags say what the new task shares with its parent:

| Created by | Memory | Open files | Namespaces | Result |
|---|---|---|---|---|
| `fork()` | Copy (on write) | Copy of the table | Shared | A new process |
| `pthread_create()` | Shared | Shared | Shared | A thread |
| A container runtime | Copy (on write) | Copy of the table | New ones | The first process of a container |

A container is therefore not a kernel object. It is a task created with different flags.

### fork, copy-on-write, exec

`fork()` duplicates the page tables but not the data. Parent and child point at the same frames, now marked read-only; the first write to a page faults, and the kernel copies that page.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 226" role="img" aria-label="After fork, parent and child page tables point to the same frames, marked read-only. After the child writes page 2 it has its own copy of that frame; the others stay shared.">
<defs><marker id="lx-fork" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="th" x="160" y="18" text-anchor="middle">After fork()</text>
<text class="t2" x="10" y="40">parent</text>
<text class="t2" x="165" y="40" text-anchor="middle">frames</text>
<text class="t2" x="320" y="40" text-anchor="end">child</text>
<rect class="w1" x="10" y="50" width="52" height="26" rx="3"/>
<text x="36" y="68" text-anchor="middle">p1</text>
<rect class="w1" x="268" y="50" width="52" height="26" rx="3"/>
<text x="294" y="68" text-anchor="middle">p1</text>
<rect class="w3" x="139" y="50" width="52" height="26" rx="3"/>
<text x="165" y="68" text-anchor="middle">v1</text>
<path class="edge" d="M62 63H137" marker-end="url(#lx-fork)"/>
<path class="edge" d="M268 63H193" marker-end="url(#lx-fork)"/>
<rect class="w1" x="10" y="90" width="52" height="26" rx="3"/>
<text x="36" y="108" text-anchor="middle">p2</text>
<rect class="w1" x="268" y="90" width="52" height="26" rx="3"/>
<text x="294" y="108" text-anchor="middle">p2</text>
<rect class="w3" x="139" y="90" width="52" height="26" rx="3"/>
<text x="165" y="108" text-anchor="middle">v1</text>
<path class="edge" d="M62 103H137" marker-end="url(#lx-fork)"/>
<path class="edge" d="M268 103H193" marker-end="url(#lx-fork)"/>
<rect class="w1" x="10" y="130" width="52" height="26" rx="3"/>
<text x="36" y="148" text-anchor="middle">p3</text>
<rect class="w1" x="268" y="130" width="52" height="26" rx="3"/>
<text x="294" y="148" text-anchor="middle">p3</text>
<rect class="w3" x="139" y="130" width="52" height="26" rx="3"/>
<text x="165" y="148" text-anchor="middle">v1</text>
<path class="edge" d="M62 143H137" marker-end="url(#lx-fork)"/>
<path class="edge" d="M268 143H193" marker-end="url(#lx-fork)"/>
<text class="th" x="540" y="18" text-anchor="middle">After the child writes page 2</text>
<text class="t2" x="390" y="40">parent</text>
<text class="t2" x="545" y="40" text-anchor="middle">frames</text>
<text class="t2" x="700" y="40" text-anchor="end">child</text>
<rect class="w1" x="390" y="50" width="52" height="26" rx="3"/>
<text x="416" y="68" text-anchor="middle">p1</text>
<rect class="w1" x="648" y="50" width="52" height="26" rx="3"/>
<text x="674" y="68" text-anchor="middle">p1</text>
<rect class="w3" x="519" y="50" width="52" height="26" rx="3"/>
<text x="545" y="68" text-anchor="middle">v1</text>
<path class="edge" d="M442 63H517" marker-end="url(#lx-fork)"/>
<path class="edge" d="M648 63H573" marker-end="url(#lx-fork)"/>
<rect class="w1" x="390" y="90" width="52" height="26" rx="3"/>
<text x="416" y="108" text-anchor="middle">p2</text>
<rect class="w1" x="648" y="90" width="52" height="26" rx="3"/>
<text x="674" y="108" text-anchor="middle">p2</text>
<rect class="w1" x="519" y="90" width="52" height="26" rx="3"/>
<text x="545" y="108" text-anchor="middle">v1</text>
<path class="edge" d="M442 103H517" marker-end="url(#lx-fork)"/>
<rect class="w1" x="390" y="130" width="52" height="26" rx="3"/>
<text x="416" y="148" text-anchor="middle">p3</text>
<rect class="w1" x="648" y="130" width="52" height="26" rx="3"/>
<text x="674" y="148" text-anchor="middle">p3</text>
<rect class="w3" x="519" y="130" width="52" height="26" rx="3"/>
<text x="545" y="148" text-anchor="middle">v1</text>
<path class="edge" d="M442 143H517" marker-end="url(#lx-fork)"/>
<path class="edge" d="M648 143H573" marker-end="url(#lx-fork)"/>
<rect class="w2" x="519" y="170" width="52" height="26" rx="3"/>
<text x="545" y="188" text-anchor="middle">v2</text>
<path class="s2" d="M700 103H714V183H573" marker-end="url(#lx-fork)"/>
<text class="t2" x="10" y="215">Green: shared, mapped read-only in both. A write to one faults; the kernel copies that single page and retries the write.</text>
</svg>
<figcaption>Copy-on-write after <code>fork</code>. Only page tables are copied up front, and data pages one at a time as they are written.</figcaption>
</figure>

A program that maps 64 MiB (16,384 pages of 4 KiB) and counts its own page faults shows this directly:

```text
first touch: 16385 faults
child read:  0 faults
child write: 16384 faults
```

This has three practical consequences. Forking a large process costs time in proportion to its page tables (11.5 ms for 256 MiB in our test, against 0.18 ms for a small process). A database that forks to take a snapshot, as Redis does, can need up to twice its memory if clients rewrite everything meanwhile. And a program that forks only to call `exec` should use `posix_spawn`, which avoids the copying.

`execve()` then replaces the address space with a new program. The PID, the open file descriptors without the close-on-exec flag, the working directory and the cgroup survive. This is how a shell sets up redirection before starting a command.

### States

```mermaid
stateDiagram-v2
    [*] --> Runnable: fork
    Runnable --> Running: scheduler picks it
    Running --> Runnable: preempted
    Running --> Sleeping: waits for an event (S)
    Running --> Blocked: waits for I/O or a kernel lock (D)
    Sleeping --> Runnable: event or signal
    Blocked --> Runnable: I/O completes
    Running --> Zombie: exit
    Zombie --> [*]: parent calls wait
```

`ps` prints one letter for each. Three deserve attention:

- **R** covers both running and runnable. More `R` tasks than CPUs means a queue.
- **D** is uninterruptible sleep, normally waiting for storage. The task cannot be interrupted by ordinary signals, and it counts toward the load average. Tasks stuck in `D` for seconds point at a disk, a network filesystem or a driver. Some of these waits still accept fatal signals.
- **Z** is a zombie: a finished task whose parent has not collected its exit status. It holds a PID and nothing else, and cannot be killed because it is already dead. Fix or restart the parent.

If a parent dies first, its children are adopted by PID 1 (or a designated subreaper), which must call `wait()` for them. An application running as PID 1 in a container that does not do this accumulates zombies; `docker run --init` adds a small process that does.

### Signals

A signal is a small asynchronous message. A process may ignore it, install a handler, or accept the default action. `SIGKILL` and `SIGSTOP` allow no choice.

| Signal | Default | Used for |
|---|---|---|
| `SIGTERM` (15) | Terminate | "Please finish." Sent by `kill`, systemd, Kubernetes |
| `SIGKILL` (9) | Terminate | Cannot be handled. Sent after the grace period, and by the OOM killer |
| `SIGINT` (2), `SIGHUP` (1) | Terminate | Ctrl-C; terminal closed, or by convention "reload" |
| `SIGCHLD` (17) | Ignore | A child changed state: time to `wait()` |
| `SIGSEGV` (11) | Terminate, core dump | Invalid memory access |
| `SIGPIPE` (13) | Terminate | Write to a pipe or socket with no reader |

Exit status 128 + *n* in a shell means killed by signal *n*, so 137 is `SIGKILL` and 143 is `SIGTERM`.

Two traps cause most signal bugs. First, a handler can interrupt the program anywhere, including inside `malloc`, so it may call only async-signal-safe functions; set a flag or use `signalfd`, and do the work in the main loop. Second, **PID 1 receives only the signals it has handlers for**. A program that relies on the default action of `SIGTERM` works on a laptop, but as PID 1 in a container it ignores the request and is killed when the grace period ends.

## Scheduling

Each CPU has its own run queue, and a balancer moves tasks between them. The scheduler has several classes, consulted in order of urgency:

| Class | Policies | Rule |
|---|---|---|
| Deadline | `SCHED_DEADLINE` | A declared budget per period, earliest deadline first, with an admission test |
| Real-time | `SCHED_FIFO`, `SCHED_RR` | Priority 1 to 99, highest runs until it blocks |
| Fair | `SCHED_OTHER`, `SCHED_BATCH`, `SCHED_IDLE` | Weighted fair sharing; almost everything |
| Extensible | `SCHED_EXT` | A policy loaded as an eBPF program (`sched_ext`, since 6.12) |

A real-time task that never blocks would starve everything below it. A safeguard reserves a little time for fair tasks (50 ms per second by default), so a runaway one slows the machine instead of locking it.

### Fair sharing: EEVDF

Since Linux 6.6 the fair class uses **EEVDF**, Earliest Eligible Virtual Deadline First. It answers two separate questions: how *much* CPU each task gets, and how *soon*.

**How much** is set by weight. Each step of `nice` changes the weight by a factor of about 1.25: nice 0 is 1024, nice 5 is 335, nice −5 is 3121. A task's share is its weight divided by the total on that CPU.

<figure class="fig">
<svg viewBox="0 0 720 302" role="img" aria-label="Curve of the CPU share of task B against its nice value, from 99 percent at nice minus 20 to 1.4 percent at nice 19, with a measured point at nice 5.">
<path class="grid" d="M64 250H704"/>
<text class="t2" x="56" y="254" text-anchor="end">0%</text>
<path class="grid" d="M64 195H704"/>
<text class="t2" x="56" y="199" text-anchor="end">25%</text>
<path class="grid" d="M64 140H704"/>
<text class="t2" x="56" y="144" text-anchor="end">50%</text>
<path class="grid" d="M64 85H704"/>
<text class="t2" x="56" y="89" text-anchor="end">75%</text>
<path class="grid" d="M64 30H704"/>
<text class="t2" x="56" y="34" text-anchor="end">100%</text>
<text class="t2" x="64" y="270" text-anchor="middle">−20</text>
<text class="t2" x="146.1" y="270" text-anchor="middle">−15</text>
<text class="t2" x="228.1" y="270" text-anchor="middle">−10</text>
<text class="t2" x="310.2" y="270" text-anchor="middle">−5</text>
<text class="t2" x="392.2" y="270" text-anchor="middle">0</text>
<text class="t2" x="474.3" y="270" text-anchor="middle">5</text>
<text class="t2" x="556.3" y="270" text-anchor="middle">10</text>
<text class="t2" x="638.4" y="270" text-anchor="middle">15</text>
<text class="t2" x="704" y="270" text-anchor="middle">19</text>
<path class="axis" d="M64 250H704"/>
<text class="t2" x="8" y="16">Task B's share of the CPU</text>
<text class="t2" x="384" y="292" text-anchor="middle">nice value of task B (task A stays at nice 0)</text>
<path class="s1" d="M64 32.5L80.4 33.1L96.8 33.9L113.2 34.8L129.6 36L146.1 37.5L162.5 39.3L178.9 41.4L195.3 44.1L211.7 47.4L228.1 51.3L244.5 56.1L260.9 61.6L277.3 68L293.7 75.7L310.2 84.3L326.6 93.9L343 104.7L359.4 116.3L375.8 127.9L392.2 140L408.6 152.2L425 164.2L441.4 175.3L457.8 185.7L474.3 195.8L490.7 203.8L507.1 211.8L523.5 218.4L539.9 224L556.3 228.7L572.7 232.8L589.1 235.9L605.5 238.6L621.9 240.7L638.4 242.5L654.8 243.9L671.2 245.2L687.6 246.2L704 246.8"/>
<circle class="f1" cx="64" cy="32.5" r="2.6"/>
<circle class="f1" cx="80.4" cy="33.1" r="2.6"/>
<circle class="f1" cx="96.8" cy="33.9" r="2.6"/>
<circle class="f1" cx="113.2" cy="34.8" r="2.6"/>
<circle class="f1" cx="129.6" cy="36" r="2.6"/>
<circle class="f1" cx="146.1" cy="37.5" r="2.6"/>
<circle class="f1" cx="162.5" cy="39.3" r="2.6"/>
<circle class="f1" cx="178.9" cy="41.4" r="2.6"/>
<circle class="f1" cx="195.3" cy="44.1" r="2.6"/>
<circle class="f1" cx="211.7" cy="47.4" r="2.6"/>
<circle class="f1" cx="228.1" cy="51.3" r="2.6"/>
<circle class="f1" cx="244.5" cy="56.1" r="2.6"/>
<circle class="f1" cx="260.9" cy="61.6" r="2.6"/>
<circle class="f1" cx="277.3" cy="68" r="2.6"/>
<circle class="f1" cx="293.7" cy="75.7" r="2.6"/>
<circle class="f1" cx="310.2" cy="84.3" r="2.6"/>
<circle class="f1" cx="326.6" cy="93.9" r="2.6"/>
<circle class="f1" cx="343" cy="104.7" r="2.6"/>
<circle class="f1" cx="359.4" cy="116.3" r="2.6"/>
<circle class="f1" cx="375.8" cy="127.9" r="2.6"/>
<circle class="f1" cx="392.2" cy="140" r="2.6"/>
<circle class="f1" cx="408.6" cy="152.2" r="2.6"/>
<circle class="f1" cx="425" cy="164.2" r="2.6"/>
<circle class="f1" cx="441.4" cy="175.3" r="2.6"/>
<circle class="f1" cx="457.8" cy="185.7" r="2.6"/>
<circle class="f1" cx="474.3" cy="195.8" r="2.6"/>
<circle class="f1" cx="490.7" cy="203.8" r="2.6"/>
<circle class="f1" cx="507.1" cy="211.8" r="2.6"/>
<circle class="f1" cx="523.5" cy="218.4" r="2.6"/>
<circle class="f1" cx="539.9" cy="224" r="2.6"/>
<circle class="f1" cx="556.3" cy="228.7" r="2.6"/>
<circle class="f1" cx="572.7" cy="232.8" r="2.6"/>
<circle class="f1" cx="589.1" cy="235.9" r="2.6"/>
<circle class="f1" cx="605.5" cy="238.6" r="2.6"/>
<circle class="f1" cx="621.9" cy="240.7" r="2.6"/>
<circle class="f1" cx="638.4" cy="242.5" r="2.6"/>
<circle class="f1" cx="654.8" cy="243.9" r="2.6"/>
<circle class="f1" cx="671.2" cy="245.2" r="2.6"/>
<circle class="f1" cx="687.6" cy="246.2" r="2.6"/>
<circle class="f1" cx="704" cy="246.8" r="2.6"/>
<circle class="s2" cx="474.3" cy="195.9" r="8"/>
<path class="edge" d="M482.3 189.9L524.3 155.9"/>
<text class="th" x="528.3" y="141.9">Measured at nice 5: 24.6%</text>
<text class="t2" x="528.3" y="158.9">weights predict 335 / 1359 = 24.7%</text>
<text class="t2" x="402.2" y="134">equal weights</text>
</svg>
<figcaption>Share of one CPU that task B gets when it competes with one nice-0 task, computed from the kernel's weight table. The ring is a real run: two busy loops pinned to one CPU for ten seconds.</figcaption>
</figure>

To enforce the shares, each task has a **virtual runtime** $v_i$ that advances by (time run) × 1024 / $w_i$, so heavy tasks age slowly. The queue's fair position is the weighted average

$$V = \frac{\sum_i w_i v_i}{\sum_i w_i}.$$

The difference $\frac{w_i}{1024}(V - v_i)$ is the task's **lag**: the CPU time it is owed. A task with negative lag has had more than its share and is not **eligible** to be picked.

**How soon** is set by the request size, or **slice**. A task's virtual deadline is

$$d_i = v_i + \frac{1024}{w_i}\, r_i,$$

and among eligible tasks the earliest deadline runs. A task with a short slice has an earlier deadline, so it is picked sooner, but it receives the same share. The default slice is 0.7 ms × (1 + log₂ of the CPU count, counting at most 8 CPUs), which is 2.8 ms on any machine with eight or more.

**Worked example.** Tasks A (nice 0) and B (nice 5) both start at $v = 0$ with a 2.8 ms slice. B's slice is worth 2.8 × 1024/335 = 8.56 virtual ms.

| Step | $v_A$ | $v_B$ | $V$ | Eligible | Deadlines A, B | Runs |
|---|---|---|---|---|---|---|
| 1 | 0 | 0 | 0 | A, B | 2.8, 8.56 | A |
| 2 | 2.8 | 0 | 2.11 | B | 5.6, 8.56 | B |
| 3 | 2.8 | 8.56 | 4.22 | A | 5.6, 17.1 | A |
| 4 | 5.6 | 8.56 | 6.33 | A | 8.4, 17.1 | A |
| 5 | 8.4 | 8.56 | 8.44 | A | 11.2, 17.1 | A |
| 6 | 11.2 | 8.56 | 10.55 | B | 14.0, 17.1 | B |

A runs three slices for each one of B's, close to the ratio 1024 : 335 = 3.06.

{% include lab.html id="scheduler" title="Three tasks, one CPU" caption="Two busy loops and one task that wakes every 13 to 25 ms for a little work. Set C's slice to 1.0 ms, equal to its work: it finishes much sooner and nobody's share changes. Now set it to 0.5 ms: C starts even sooner but finishes later than it did at 1.0, because its work no longer fits in one request. Statistics cover 20 simulated seconds." %}

The lab shows why latency should be tuned with the slice and not with nice. Lowering a task's nice value makes it run sooner only as a side effect of giving it more CPU. A program can request its own slice, from 0.1 to 100 ms, by passing `sched_runtime` to `sched_setattr()` with the ordinary `SCHED_OTHER` policy (Linux 6.12 and later).

> **Nice values are local to a cgroup.** The scheduler first divides time between groups, then between the tasks inside each. On a systemd machine, `nice -n 19` in one service does not make it yield to another service; `CPUWeight=` does. Linux 7.3 reworked how group weights are turned into task weights, but not this rule.
{: .warning }

### Quotas and throttling

Weights matter only under competition. A **quota** is a hard cap: `cpu.max` holds a budget and a period in microseconds, and once the group has spent the budget, all its tasks stop until the next period.

<figure class="fig">
<svg viewBox="0 0 720 256" role="img" aria-label="Timeline of four threads under a CPU quota of 20 milliseconds per 100. All four run for 5 milliseconds and are then throttled for 95 milliseconds in each period.">
<path class="edge" d="M70 34V206"/>
<text class="t2" x="70" y="226" text-anchor="middle">0</text>
<path class="grid" d="M217.5 34V206"/>
<text class="t2" x="217.5" y="226" text-anchor="middle">50</text>
<path class="edge" d="M365 34V206"/>
<text class="t2" x="365" y="226" text-anchor="middle">100</text>
<path class="grid" d="M512.5 34V206"/>
<text class="t2" x="512.5" y="226" text-anchor="middle">150</text>
<path class="edge" d="M660 34V206"/>
<text class="t2" x="660" y="226" text-anchor="middle">200</text>
<text class="t2" x="365" y="246" text-anchor="middle">time (ms)</text>
<text class="t2" x="60" y="63" text-anchor="end">thread 1</text>
<rect class="f1" x="70" y="44" width="14.8" height="28" rx="2"/>
<rect class="w2" x="84.8" y="44" width="277.3" height="28" rx="2"/>
<text class="t2" x="223.4" y="63" text-anchor="middle">throttled: runnable, but the group has no quota left</text>
<rect class="f1" x="365" y="44" width="14.8" height="28" rx="2"/>
<rect class="w2" x="379.8" y="44" width="277.3" height="28" rx="2"/>
<text class="t2" x="518.4" y="63" text-anchor="middle">throttled: runnable, but the group has no quota left</text>
<text class="t2" x="60" y="103" text-anchor="end">thread 2</text>
<rect class="f1" x="70" y="84" width="14.8" height="28" rx="2"/>
<rect class="w2" x="84.8" y="84" width="277.3" height="28" rx="2"/>
<rect class="f1" x="365" y="84" width="14.8" height="28" rx="2"/>
<rect class="w2" x="379.8" y="84" width="277.3" height="28" rx="2"/>
<text class="t2" x="60" y="143" text-anchor="end">thread 3</text>
<rect class="f1" x="70" y="124" width="14.8" height="28" rx="2"/>
<rect class="w2" x="84.8" y="124" width="277.3" height="28" rx="2"/>
<rect class="f1" x="365" y="124" width="14.8" height="28" rx="2"/>
<rect class="w2" x="379.8" y="124" width="277.3" height="28" rx="2"/>
<text class="t2" x="60" y="183" text-anchor="end">thread 4</text>
<rect class="f1" x="70" y="164" width="14.8" height="28" rx="2"/>
<rect class="w2" x="84.8" y="164" width="277.3" height="28" rx="2"/>
<rect class="f1" x="365" y="164" width="14.8" height="28" rx="2"/>
<rect class="w2" x="379.8" y="164" width="277.3" height="28" rx="2"/>
<text class="th" x="70" y="20">period 1</text>
<text class="th" x="365" y="20">period 2</text>
</svg>
<figcaption><code>cpu.max = "20000 100000"</code> with four busy threads on four CPUs. The group burns its 20 ms in 5 ms of wall time, then all four threads stall for 95 ms, even if the rest of the machine is idle. The average CPU use still reads as a calm 20%.</figcaption>
</figure>

We ran four processes, each doing 10 ms of work about ten times per second, in a group limited to 20 ms per 100 ms. Each job should take 10 ms. The median took 110 ms and the slowest 705 ms, and the kernel recorded why:

```console
$ grep -E 'nr_periods|nr_throttled|throttled_usec' /sys/fs/cgroup/q/cpu.stat
nr_periods 135
nr_throttled 131
throttled_usec 28170744
```

The group was throttled in 131 of 135 periods. A Kubernetes CPU *limit* is this quota, and a CPU *request* is a weight; see [Health & Resources](../technology/kubernetes/fundamentals-resources.html). The usual fixes are to size thread pools to the quota rather than to the host's CPU count, to raise the limit, or to rely on weights alone.

## Virtual memory

Every process has its own address space, 128 TiB on x86-64 with four-level page tables. Nearly all of it is unmapped. `/proc/<pid>/maps` lists the regions that exist: program text, heap, libraries, stacks and mapped files.

### From address to frame

Memory is managed in **pages** of 4 KiB. The CPU translates each virtual page to a physical **frame** by walking a tree of tables, using nine bits of the address at each level.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 312" role="img" aria-label="A 48-bit virtual address split into four 9-bit indexes and a 12-bit offset. Each index selects an entry in one level of the page table, starting from the CR3 register; the last entry gives the physical frame. The TLB caches the result.">
<defs><marker id="lx-walk" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="th" x="40" y="18">48-bit virtual address</text>
<rect class="w1" x="40" y="28" width="115.7" height="32" rx="5"/>
<text x="97.8" y="49" text-anchor="middle">PGD index</text>
<text class="t2" x="97.8" y="78" text-anchor="middle">bits 47..39</text>
<rect class="w1" x="159.7" y="28" width="115.7" height="32" rx="5"/>
<text x="217.5" y="49" text-anchor="middle">PUD index</text>
<text class="t2" x="217.5" y="78" text-anchor="middle">bits 38..30</text>
<rect class="w1" x="279.4" y="28" width="115.7" height="32" rx="5"/>
<text x="337.3" y="49" text-anchor="middle">PMD index</text>
<text class="t2" x="337.3" y="78" text-anchor="middle">bits 29..21</text>
<rect class="w1" x="399.1" y="28" width="115.7" height="32" rx="5"/>
<text x="456.9" y="49" text-anchor="middle">PTE index</text>
<text class="t2" x="456.9" y="78" text-anchor="middle">bits 20..12</text>
<rect class="w3" x="518.8" y="28" width="155.6" height="32" rx="5"/>
<text x="596.6" y="49" text-anchor="middle">offset, 12 bits</text>
<text class="t2" x="596.6" y="78" text-anchor="middle">bits 11..0</text>
<rect class="hot" x="4" y="150" width="44" height="34" rx="5"/>
<text class="tm" x="26" y="172" text-anchor="middle">CR3</text>
<rect class="box" x="63.8" y="120" width="68" height="110" rx="5"/>
<path class="grid" d="M63.8 142h68"/>
<path class="grid" d="M63.8 164h68"/>
<path class="grid" d="M63.8 186h68"/>
<path class="grid" d="M63.8 208h68"/>
<rect class="w2" x="63.8" y="120" width="68" height="22"/>
<text class="t2" x="97.8" y="250" text-anchor="middle">PGD</text>
<path class="edge dash" d="M97.8 84V117" marker-end="url(#lx-walk)"/>
<rect class="box" x="183.5" y="120" width="68" height="110" rx="5"/>
<path class="grid" d="M183.5 142h68"/>
<path class="grid" d="M183.5 164h68"/>
<path class="grid" d="M183.5 186h68"/>
<path class="grid" d="M183.5 208h68"/>
<rect class="w2" x="183.5" y="164" width="68" height="22"/>
<text class="t2" x="217.5" y="250" text-anchor="middle">PUD</text>
<path class="edge dash" d="M217.5 84V117" marker-end="url(#lx-walk)"/>
<rect class="box" x="303.3" y="120" width="68" height="110" rx="5"/>
<path class="grid" d="M303.3 142h68"/>
<path class="grid" d="M303.3 164h68"/>
<path class="grid" d="M303.3 186h68"/>
<path class="grid" d="M303.3 208h68"/>
<rect class="w2" x="303.3" y="164" width="68" height="22"/>
<text class="t2" x="337.3" y="250" text-anchor="middle">PMD</text>
<path class="edge dash" d="M337.3 84V117" marker-end="url(#lx-walk)"/>
<rect class="box" x="422.9" y="120" width="68" height="110" rx="5"/>
<path class="grid" d="M422.9 142h68"/>
<path class="grid" d="M422.9 164h68"/>
<path class="grid" d="M422.9 186h68"/>
<path class="grid" d="M422.9 208h68"/>
<rect class="w2" x="422.9" y="208" width="68" height="22"/>
<text class="t2" x="456.9" y="250" text-anchor="middle">PTE table</text>
<path class="edge dash" d="M456.9 84V117" marker-end="url(#lx-walk)"/>
<path class="edge" d="M48 167H60.8" marker-end="url(#lx-walk)"/>
<path class="edge" d="M131.8 131C147.8 131 161.5 170 180.5 170" marker-end="url(#lx-walk)"/>
<path class="edge" d="M251.5 175C267.5 175 281.3 170 300.3 170" marker-end="url(#lx-walk)"/>
<path class="edge" d="M371.3 175C387.3 175 400.9 170 419.9 170" marker-end="url(#lx-walk)"/>
<rect class="w3" x="570" y="120" width="130" height="110" rx="5"/>
<text class="t2" x="635" y="250" text-anchor="middle">4 KiB frame in RAM</text>
<path class="edge" d="M490.9 219C545 219 540 170 567 170" marker-end="url(#lx-walk)"/>
<path class="s3" d="M570 196h130"/>
<text x="635" y="189" text-anchor="middle">your byte</text>
<path class="edge dash" d="M616.6 84V102H716V196"/>
<path class="edge dash" d="M716 196H703" marker-end="url(#lx-walk)"/>
<rect class="hot" x="70" y="268" width="430" height="34" rx="5"/>
<text x="285" y="290" text-anchor="middle">TLB: remembers virtual page to frame, and skips all four reads</text>
<path class="edge" d="M500 285H610V256" marker-end="url(#lx-walk)"/>
</svg>
<figcaption>Translation on x86-64 with four-level tables. Each table is itself one 4 KiB page of 512 eight-byte entries, which is why each level consumes nine bits. A TLB hit replaces the whole chain.</figcaption>
</figure>

A walk is four memory reads, so CPUs keep recent translations in a **translation lookaside buffer** (TLB). The lab is a scaled-down version: two levels with three index bits each, a four-entry TLB and ten frames of memory.

{% include lab.html id="virtual-memory" title="Page tables, TLB and faults" caption="Press Play, then raise the working set. Up to 4 pages, every access hits the TLB. At 5, a loop under LRU misses every time. At 11, it no longer fits in memory and every access is a major fault: the average cost jumps from about 20 ns to 100 µs (use Run 200). Compare with the 90% to 3 pages pattern, which degrades gently. Click a page outside the regions for a segmentation fault." %}

### Page faults

When the walk finds no valid entry, the CPU traps into the kernel, which looks up the region and decides:

| Fault | Cause | Cost |
|---|---|---|
| **Minor** | First touch of anonymous memory, copy-on-write, or data already in the page cache | About a microsecond |
| **Major** | The data must be read from disk or swap | The latency of the device |
| **Invalid** | No region there, or the access is not permitted | `SIGSEGV` |

Because frames are supplied on first touch, allocation and use are different events. `malloc` of 10 GiB succeeds immediately and raises only **VSZ** (virtual size). **RSS** (resident set size) grows as pages are touched. RSS counts shared pages in full for every process; **PSS**, in `/proc/<pid>/smaps_rollup`, divides them among the sharers, so PSS values can be added up.

### TLB reach and huge pages

The TLB covers a fixed number of pages. With 3,072 second-level entries and 4 KiB pages, that is 12 MiB, less than the L3 cache of a server. Programs with large random-access working sets can spend a large part of their time walking tables.

<figure class="fig">
<svg viewBox="0 0 720 308" role="img" aria-label="Measured latency against the number of pages touched. With 4 KiB pages it steps from 0.8 to 2 nanoseconds at 72 pages and from 4.5 to 16 nanoseconds beyond 3072 pages. With 2 MiB pages it stays low until the data outgrows the L2 cache.">
<path class="grid" d="M58 258H690"/>
<text class="t2" x="50" y="262" text-anchor="end">0</text>
<path class="grid" d="M58 189.3H690"/>
<text class="t2" x="50" y="193.3" text-anchor="end">10</text>
<path class="grid" d="M58 120.5H690"/>
<text class="t2" x="50" y="124.5" text-anchor="end">20</text>
<path class="grid" d="M58 51.8H690"/>
<text class="t2" x="50" y="55.8" text-anchor="end">30</text>
<text class="t2" x="58" y="277" text-anchor="middle">8</text>
<text class="t2" x="172.9" y="277" text-anchor="middle">32</text>
<text class="t2" x="287.8" y="277" text-anchor="middle">128</text>
<text class="t2" x="402.7" y="277" text-anchor="middle">512</text>
<text class="t2" x="517.6" y="277" text-anchor="middle">2K</text>
<text class="t2" x="632.5" y="277" text-anchor="middle">8K</text>
<text class="t2" x="690" y="277" text-anchor="middle">16K</text>
<path class="axis" d="M58 258H690"/>
<text class="t2" x="8" y="16">ns per access</text>
<text class="t2" x="374" y="298" text-anchor="middle">4 KiB pages touched in random order (one cache line in each)</text>
<path class="edge dash" d="M240.1 34V258"/>
<text class="t2" x="233.1" y="46" text-anchor="end">L1 TLB: 72 entries</text>
<path class="edge dash" d="M551.2 34V258"/>
<text class="t2" x="544.2" y="46" text-anchor="end">L2 TLB: 3,072 entries</text>
<path class="s2" d="M58 252.6L84.4 252.6L115.5 252.6L145.5 252.7L172.9 252.6L201.2 252.5L230.4 252.6L259.5 243.3L287.8 243.9L316.5 243L345.3 242.9L374 242.6L402.7 239L431.4 227.7L460.2 227.3L488.9 227.3L517.6 226.9L546.4 222L575.1 147.4L603.8 153.6L632.5 103L661.3 79.3L690 61.9"/>
<path class="s1" d="M58 252.7L84.4 252.7L115.5 252.6L145.5 252.6L172.9 252.6L201.2 252.6L230.4 252.6L259.5 252.6L287.8 252.6L316.5 252.6L345.3 252.7L374 249.1L402.7 244.8L431.4 231.1L460.2 229.5L488.9 229.4L517.6 228.2L546.4 228.1L575.1 227.8L603.8 223.9L632.5 222.1L661.3 179.1L690 138.2"/>
<circle class="f2" cx="58" cy="252.6" r="3"/>
<circle class="f2" cx="84.4" cy="252.6" r="3"/>
<circle class="f2" cx="115.5" cy="252.6" r="3"/>
<circle class="f2" cx="145.5" cy="252.7" r="3"/>
<circle class="f2" cx="172.9" cy="252.6" r="3"/>
<circle class="f2" cx="201.2" cy="252.5" r="3"/>
<circle class="f2" cx="230.4" cy="252.6" r="3"/>
<circle class="f2" cx="259.5" cy="243.3" r="3"/>
<circle class="f2" cx="287.8" cy="243.9" r="3"/>
<circle class="f2" cx="316.5" cy="243" r="3"/>
<circle class="f2" cx="345.3" cy="242.9" r="3"/>
<circle class="f2" cx="374" cy="242.6" r="3"/>
<circle class="f2" cx="402.7" cy="239" r="3"/>
<circle class="f2" cx="431.4" cy="227.7" r="3"/>
<circle class="f2" cx="460.2" cy="227.3" r="3"/>
<circle class="f2" cx="488.9" cy="227.3" r="3"/>
<circle class="f2" cx="517.6" cy="226.9" r="3"/>
<circle class="f2" cx="546.4" cy="222" r="3"/>
<circle class="f2" cx="575.1" cy="147.4" r="3"/>
<circle class="f2" cx="603.8" cy="153.6" r="3"/>
<circle class="f2" cx="632.5" cy="103" r="3"/>
<circle class="f2" cx="661.3" cy="79.3" r="3"/>
<circle class="f2" cx="690" cy="61.9" r="3"/>
<circle class="f1" cx="58" cy="252.7" r="3"/>
<circle class="f1" cx="84.4" cy="252.7" r="3"/>
<circle class="f1" cx="115.5" cy="252.6" r="3"/>
<circle class="f1" cx="145.5" cy="252.6" r="3"/>
<circle class="f1" cx="172.9" cy="252.6" r="3"/>
<circle class="f1" cx="201.2" cy="252.6" r="3"/>
<circle class="f1" cx="230.4" cy="252.6" r="3"/>
<circle class="f1" cx="259.5" cy="252.6" r="3"/>
<circle class="f1" cx="287.8" cy="252.6" r="3"/>
<circle class="f1" cx="316.5" cy="252.6" r="3"/>
<circle class="f1" cx="345.3" cy="252.7" r="3"/>
<circle class="f1" cx="374" cy="249.1" r="3"/>
<circle class="f1" cx="402.7" cy="244.8" r="3"/>
<circle class="f1" cx="431.4" cy="231.1" r="3"/>
<circle class="f1" cx="460.2" cy="229.5" r="3"/>
<circle class="f1" cx="488.9" cy="229.4" r="3"/>
<circle class="f1" cx="517.6" cy="228.2" r="3"/>
<circle class="f1" cx="546.4" cy="228.1" r="3"/>
<circle class="f1" cx="575.1" cy="227.8" r="3"/>
<circle class="f1" cx="603.8" cy="223.9" r="3"/>
<circle class="f1" cx="632.5" cy="222.1" r="3"/>
<circle class="f1" cx="661.3" cy="179.1" r="3"/>
<circle class="f1" cx="690" cy="138.2" r="3"/>
<text class="th" x="680" y="54.1" text-anchor="end">4 KiB pages</text>
<text class="th" x="586.5" y="178.9">2 MiB</text>
<text class="th" x="586.5" y="194.9">pages</text>
</svg>
<figcaption>A pointer chase that touches one cache line per page, so the data stays small while the number of translations grows. Best of 75 runs on a Zen 4 core, Linux 6.18, inside a virtual machine (where a page walk costs more than on bare metal). The orange curve leaves the blue one where each TLB level runs out. The rises they share, near 512 pages and near 16K, are the L1 and L2 data caches filling.</figcaption>
</figure>

A **huge page** of 2 MiB covers 512 times as much with one entry. Linux offers them in two ways:

- **Transparent huge pages** (THP) are assembled by the kernel. `/sys/kernel/mm/transparent_hugepage/enabled` is `always`, `madvise` or `never`. With `madvise`, a program opts in per region with `madvise(p, n, MADV_HUGEPAGE)`. The risks are wasted memory when only part of the page is used, and latency when the kernel must compact memory to find 2 MiB in one piece.
- **hugetlbfs** pages are reserved in advance (`vm.nr_hugepages`) and used explicitly, for example by PostgreSQL's shared buffers and by virtual machines. They are never swapped and cannot fragment, but nothing else can use the reservation.

Recent kernels also use intermediate sizes such as 64 KiB, for anonymous memory (multi-size THP) and in the page cache (large folios), without any change to programs.

## The page cache and reclaim

RAM that programs do not need holds copies of file data. This is why a healthy machine looks nearly full:

```console
$ free -m
               total        used        free      shared  buff/cache   available
Mem:           31665        5545         239         138       26386       26119
Swap:           8192          27        8164
```

Only 239 MiB is free, but 26 GiB is **available**: the kernel's estimate of what could be handed out without swapping. Watch `available`, not `free`.

When free memory falls below a watermark, the `kswapd` thread reclaims pages in the background. If it falls further, allocating tasks must do the work themselves (**direct reclaim**), and their latency suffers. What reclaim does depends on the kind of page:

- A **clean file page** is dropped. It can be read again.
- A **dirty file page** must be written back first.
- An **anonymous page** (heap, stack) has no file behind it, so it can only go to swap.

It follows that a machine without swap is not protected from thrashing. With nowhere to put idle heap pages, the kernel evicts file pages instead, including the program code that is running, and reads them back from disk again and again. A little swap, or compressed memory with zram or zswap, gives reclaim a better choice. `vm.swappiness` (0 to 200, default 60) sets the relative cost of the two; it is not a threshold.

Reclaim chooses victims by approximating least-recently-used order, either with the classic active and inactive lists or with the multi-generational LRU, which tracks age in finer steps. Both are in the kernel, and which one is on depends on the distribution: read `/sys/kernel/mm/lru_gen/enabled`.

### Overcommit and the OOM killer

By default the kernel grants more memory than it has, on the assumption that not all of it will be touched. `vm.overcommit_memory` selects the policy: 0 refuses only obvious excess, 1 never refuses, and 2 enforces a hard limit of swap plus a fraction of RAM.

If the bet fails and reclaim finds nothing, the **OOM killer** picks a process. The score is simple: resident memory plus swap plus page tables, shifted by `oom_score_adj` (from −1000, never kill, to 1000, kill first). The victim is usually the largest process, which is not necessarily the one that is leaking.

The log says which limit was hit. This is a real kill, trimmed:

```text
oom-kill:constraint=CONSTRAINT_MEMCG, ... oom_memcg=/m,task_memcg=/m,task=python3,pid=18422,uid=0
Memory cgroup out of memory: Killed process 18422 (python3) total-vm:321640kB, anon-rss:101888kB,
  file-rss:5608kB, shmem-rss:0kB, UID:0 pgtables:268kB oom_score_adj:0
```

`CONSTRAINT_MEMCG` means a cgroup reached its own limit, here 100 MiB, while the machine may have had plenty free. `CONSTRAINT_NONE` means the whole machine ran out.

The kernel acts late, often after a long period of thrashing. `systemd-oomd` and similar daemons watch [memory pressure](diagnostics.html#pressure-stall-information) and kill earlier.

## cgroups v2: limiting groups

A **control group** is a directory under `/sys/fs/cgroup`. Processes are members of exactly one, children inherit membership, and each controller distributes a resource down the tree. systemd puts every service in its own group, and every container runtime does the same for containers.

| Controller | Weight (relative) | Cap (absolute) | Protection |
|---|---|---|---|
| CPU | `cpu.weight` 1 to 10000, default 100 | `cpu.max` | |
| Memory | | `memory.high`, `memory.max` | `memory.min`, `memory.low` |
| I/O | `io.weight` | `io.max` (bytes/s, IOPS per device) | `io.latency` |
| Processes | | `pids.max` | |

<figure class="fig">
<svg viewBox="0 0 720 148" role="img" aria-label="A bar of memory use in a cgroup divided by memory.min, memory.low, memory.high and memory.max.">
<rect class="box" x="40" y="60" width="640" height="44" rx="3"/>
<rect class="w3" x="40" y="60" width="125" height="44"/>
<rect class="w1" x="165" y="60" width="125" height="44"/>
<rect class="box" x="290" y="60" width="250" height="44"/>
<rect class="w4" x="540" y="60" width="125" height="44"/>
<text x="102.5" y="87" text-anchor="middle">protected</text>
<text x="227.5" y="87" text-anchor="middle">best effort</text>
<text x="415" y="87" text-anchor="middle">normal</text>
<text x="602.5" y="87" text-anchor="middle">throttled</text>
<path class="axis" d="M165 48V116"/>
<text class="tm" x="165" y="40" text-anchor="middle">memory.min</text>
<path class="axis" d="M290 48V116"/>
<text class="tm" x="290" y="40" text-anchor="middle">memory.low</text>
<path class="axis" d="M540 48V116"/>
<text class="tm" x="540" y="40" text-anchor="middle">memory.high</text>
<path class="axis" d="M665 48V116"/>
<text class="tm" x="671" y="40" text-anchor="end">memory.max</text>
<text class="t2" x="102.5" y="134" text-anchor="middle">never reclaimed</text>
<text class="t2" x="227.5" y="134" text-anchor="middle">taken last</text>
<text class="t2" x="415" y="134" text-anchor="middle">reclaimed under pressure</text>
<text class="t2" x="665" y="134" text-anchor="end">at max: reclaim, then OOM kill</text>
<text class="th" x="40" y="20">Memory charged to the cgroup</text>
</svg>
<figcaption>The four memory knobs of cgroup v2. Below the first two marks the group is protected from its neighbours; above the last two the neighbours are protected from it.</figcaption>
</figure>

The difference between `memory.high` and `memory.max` is the difference between slowing down and dying. Set `high` somewhat below `max` so that a leaking service becomes slow, and visible, before it is killed.

**Page cache counts toward the limit.** A process that writes a 500 MiB file inside a group with a 100 MiB limit is not killed. In our test, usage sat at 98 MiB, `memory.events` counted 763 occasions when the limit was reached, and there was no OOM kill, because clean cache can be dropped. A container that shows 98% memory use may simply have read some files. Look at `anon` in `memory.stat` for the part that cannot be dropped.

To try limits without editing files, use a transient systemd unit:

```bash
# One CPU at most, slow down at 400 MiB, kill at 500 MiB, at most 200 tasks
sudo systemd-run --scope -p CPUQuota=100% -p MemoryHigh=400M -p MemoryMax=500M \
  -p TasksMax=200 -- ./build.sh

# Live usage per group
systemd-cgtop
```

One structural rule surprises people: apart from the root, a group that distributes resources to child groups may not contain processes itself. Processes live in the leaves.

## Namespaces: limiting what is visible

Cgroups limit how much a process can use. **Namespaces** limit what it can see. There are eight kinds:

| Namespace | Private copy of |
|---|---|
| `mnt` | The mount table |
| `pid` | Process IDs; the first process inside is PID 1 |
| `net` | Interfaces, addresses, routes, firewall rules, ports |
| `user` | UID and GID mappings, and capabilities |
| `uts` | Hostname |
| `ipc` | System V IPC, POSIX message queues |
| `cgroup` | The apparent root of the cgroup tree |
| `time` | Offsets for the monotonic and boot-time clocks |

A process's memberships are links in `/proc/<pid>/ns`. Two processes with the same link are in the same namespace. That gives a debugging technique that needs no tools inside the container: enter only its network namespace and use the host's binaries.

```bash
# A shell with its own PID, mount and network namespaces, as an unprivileged user
unshare --user --map-root-user --pid --fork --mount-proc --net bash

# Use the host's ss inside a container's network namespace
sudo nsenter --target "$(docker inspect -f '{% raw %}{{.State.Pid}}{% endraw %}' web)" --net ss -ltnp
```

Some distributions restrict unprivileged user namespaces, in which case the first command needs `sudo`. All namespaces share one kernel, so they are a weaker boundary than a virtual machine. [Container Runtimes](../technology/container-runtimes.html) covers seccomp, capabilities and sandboxed runtimes that strengthen it.

## See also

- [Diagnosing a Live System](diagnostics.html): turning these mechanisms into a method.
- [Container Runtimes](../technology/container-runtimes.html): how namespaces and cgroups become a container.
- [Memory Optimization](../optimization/memory-optimization.html): allocators, locality and fragmentation above the page level.
- [Concurrency & Memory Models](../languages/concurrency.html): what threads can assume about shared memory.
- Kernel documentation: [EEVDF](https://docs.kernel.org/scheduler/sched-eevdf.html), [cgroup v2](https://docs.kernel.org/admin-guide/cgroup-v2.html).
