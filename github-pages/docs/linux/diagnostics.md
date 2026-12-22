---
layout: docs
title: "Linux: Diagnosing a Live System"
description: "A method for finding out why a Linux machine is slow or failing, and the commands to use at each step, with real output explained."
permalink: /docs/linux/diagnostics.html
---

A machine is slow, someone is waiting, and there are two hundred tools. The way through is to ask questions in an order that discards possibilities quickly. This page gives that order, explains how to read the output, and ends with worked cases. The mechanisms are explained in [Processes & Memory](processes-and-memory.html), [Filesystems & Storage](filesystems-and-storage.html) and [Kernel Networking](networking-and-ebpf.html).

## Before touching the machine

Write down answers to four questions. They solve a surprising number of cases.

1. **What exactly is wrong, in numbers?** "Checkout p99 went from 200 ms to 3 s" can be tested. "It is slow" cannot.
2. **When did it start, and what changed then?** Deployments, configuration, traffic, a kernel update, a full disk, an expired certificate.
3. **Who is affected?** One user, one host, one zone, or everyone. If one host in ten is slow, compare it with a healthy one.
4. **Is it slow or is it failing?** Errors come first, because retries and timeouts often look like slowness.

If the fault is an outage, restore service first: roll back, drain the host, fail over. Before restarting anything, spend thirty seconds saving evidence, since a restart destroys it.

## The first minute

Ten commands, all read-only, all cheap. `vmstat`, `iostat`, `mpstat` and `sar` come from the *procps* and *sysstat* packages. Install them, and bpftrace, before you need them.

| Command | Question | Look for |
|---|---|---|
| `uptime` | Rising or falling? | The three load averages, compared with each other and with `nproc` |
| `dmesg -T`, last lines | Is the kernel complaining? | OOM kills, disk errors, "table full", "hung task" |
| `tail /proc/pressure/*` | What are tasks waiting for? | Any `some avg10` above a few percent |
| `vmstat 1 5` | Overall picture | `r` above CPU count, `b` above 0, `si`/`so` not 0, `wa`, `st` |
| `mpstat -P ALL 1 3` | Is one CPU overloaded? | One core at 100% while others idle |
| `pidstat 1 3` | Which process? | CPU by process; add `-d` for I/O, `-w` for context switches |
| `iostat -xz 1 3` | Are disks slow? | `r_await`, `w_await`, `aqu-sz` |
| `free -m` | Is memory short? | `available`, not `free` |
| `ss -s`; `nstat` | Sockets and TCP errors | Many `timewait`, growing retransmits or `ListenOverflows` |
| `df -h`; `df -i` | Is something full? | Space, then inodes |

The first line `vmstat` and `iostat` print is the average since boot. Ignore it. In `vmstat`, `st` is steal: time the hypervisor gave to another virtual machine. Nothing inside the guest can fix that.

## The USE method

Brendan Gregg's **USE method** turns the list above into something systematic. For every resource, check **U**tilization (how busy), **S**aturation (how much work is queued) and **E**rrors.

| Resource | Utilization | Saturation | Errors |
|---|---|---|---|
| CPU | `mpstat -P ALL 1` | `/proc/pressure/cpu`, `vmstat` `r` | Rare; `dmesg` for machine checks |
| CPU quota | `cpu.stat`: `usage_usec` | `cpu.stat`: `nr_throttled` | |
| Memory | `free -m`, `memory.current` | `/proc/pressure/memory`, `vmstat` `si`/`so` | `dmesg` OOM lines, `memory.events` |
| Disk | `iostat -x`: `%util` | `aqu-sz`, `/proc/pressure/io` | `dmesg`, `smartctl -a`, `nvme smart-log` |
| Network card | `sar -n DEV 1` against link speed | `ethtool -S` drops, `tc -s qdisc` | `ip -s link` |
| TCP listener | | `ss -ltn`: `Recv-Q` near `Send-Q` | `nstat TcpExtListenOverflows` |
| File descriptors | Entries in `/proc/<pid>/fd` against `ulimit -n` | | `EMFILE` in logs or `strace` |

Saturation tells you more than utilization. A CPU at 100% with nothing waiting is well used. A CPU at 70%, averaged over a minute, may have been overloaded for ten seconds of it.

USE examines resources. For services use its counterpart, **RED** (rate, errors, duration), described under [Metrics & Monitoring](../observability/metrics.html). RED tells you which service is hurt, USE tells you which resource is hurting it.

### Load average

Linux load counts tasks that are running, runnable, **or in uninterruptible sleep**. A load of 40 on 8 CPUs can mean that 32 tasks wait for a CPU, or that 40 tasks wait for a dead NFS server while the CPUs are idle. The averages are also slow to respond:

<figure class="fig">
<svg viewBox="0 0 700 282" role="img" aria-label="Response of the 1, 5 and 15 minute load averages to eight runnable tasks for ten minutes. At the end they read 8.0, 6.9 and 3.9, then decay.">
<path class="grid" d="M50 232H674"/>
<text class="t2" x="42" y="236" text-anchor="end">0</text>
<path class="grid" d="M50 186H674"/>
<text class="t2" x="42" y="190" text-anchor="end">2</text>
<path class="grid" d="M50 140H674"/>
<text class="t2" x="42" y="144" text-anchor="end">4</text>
<path class="grid" d="M50 94H674"/>
<text class="t2" x="42" y="98" text-anchor="end">6</text>
<path class="grid" d="M50 48H674"/>
<text class="t2" x="42" y="52" text-anchor="end">8</text>
<text class="t2" x="50" y="251" text-anchor="middle">0</text>
<text class="t2" x="154" y="251" text-anchor="middle">5</text>
<text class="t2" x="258" y="251" text-anchor="middle">10</text>
<text class="t2" x="362" y="251" text-anchor="middle">15</text>
<text class="t2" x="466" y="251" text-anchor="middle">20</text>
<text class="t2" x="570" y="251" text-anchor="middle">25</text>
<text class="t2" x="674" y="251" text-anchor="middle">30</text>
<path class="axis" d="M50 232H674"/>
<text class="t2" x="8" y="16">load</text>
<text class="t2" x="362" y="272" text-anchor="middle">minutes</text>
<path class="edge dash" d="M50 232H91.6V48H299.6V232H674"/>
<text class="t2" x="195.6" y="41" text-anchor="middle">8 tasks runnable for 10 minutes</text>
<path class="s1" d="M50 232L60.4 232L70.8 232L81.2 232L91.6 232L102 159.6L112.4 115.7L122.8 89.1L133.2 72.9L143.6 63.1L154 57.2L164.4 53.6L174.8 51.4L185.2 50L195.6 49.2L206 48.8L216.4 48.5L226.8 48.3L237.2 48.2L247.6 48.1L258 48.1L268.4 48L278.8 48L289.2 48L299.6 48L310 120.4L320.4 164.3L330.8 190.9L341.2 207.1L351.6 216.9L362 222.8L372.4 226.4L382.8 228.6L393.2 230L403.6 230.8L414 231.2L424.4 231.5L434.8 231.7L445.2 231.8L455.6 231.9L466 231.9L476.4 232L486.8 232L497.2 232L507.6 232L518 232L528.4 232L538.8 232L549.2 232L559.6 232L570 232L580.4 232L590.8 232L601.2 232L611.6 232L622 232L632.4 232L642.8 232L653.2 232L663.6 232L674 232"/>
<path class="s2" d="M50 232L60.4 232L70.8 232L81.2 232L91.6 232L102 214.5L112.4 198.6L122.8 184.3L133.2 171.3L143.6 159.6L154 149L164.4 139.4L174.8 130.7L185.2 122.8L195.6 115.7L206 109.2L216.4 103.4L226.8 98.1L237.2 93.4L247.6 89.1L258 85.1L268.4 81.6L278.8 78.4L289.2 75.5L299.6 72.9L310 88L320.4 101.7L330.8 114.1L341.2 125.4L351.6 135.5L362 144.7L372.4 153L382.8 160.5L393.2 167.3L403.6 173.5L414 179L424.4 184.1L434.8 188.6L445.2 192.8L455.6 196.5L466 199.9L476.4 202.9L486.8 205.7L497.2 208.2L507.6 210.5L518 212.5L528.4 214.4L538.8 216L549.2 217.6L559.6 218.9L570 220.2L580.4 221.3L590.8 222.3L601.2 223.2L611.6 224.1L622 224.8L632.4 225.5L642.8 226.1L653.2 226.7L663.6 227.2L674 227.7"/>
<path class="s3" d="M50 232L60.4 232L70.8 232L81.2 232L91.6 232L102 226L112.4 220.1L122.8 214.5L133.2 209L143.6 203.8L154 198.6L164.4 193.7L174.8 188.9L185.2 184.3L195.6 179.8L206 175.5L216.4 171.3L226.8 167.3L237.2 163.4L247.6 159.6L258 155.9L268.4 152.4L278.8 149L289.2 145.7L299.6 142.5L310 145.4L320.4 148.2L330.8 151L341.2 153.6L351.6 156.2L362 158.7L372.4 161.1L382.8 163.4L393.2 165.7L403.6 167.8L414 170L424.4 172L434.8 174L445.2 175.9L455.6 177.7L466 179.5L476.4 181.2L486.8 182.9L497.2 184.5L507.6 186L518 187.5L528.4 189L538.8 190.4L549.2 191.8L559.6 193.1L570 194.4L580.4 195.6L590.8 196.8L601.2 197.9L611.6 199.1L622 200.1L632.4 201.2L642.8 202.2L653.2 203.2L663.6 204.1L674 205"/>
<text class="th" x="135.2" y="103.2">1 min</text>
<text class="th" x="220.6" y="122.8">5 min</text>
<text class="th" x="237.2" y="179.1">15 min</text>
</svg>
<figcaption>The three load averages responding to a burst, computed with the kernel's update rule (an exponential filter stepped every 5 seconds). After ten minutes of a load of 8, the "15 minute" figure has only reached 3.9. Read the three together for direction: 1 &gt; 5 &gt; 15 is rising.</figcaption>
</figure>

Use load to see direction, then pressure to see the cause.

## Pressure stall information

**PSI** (Linux 4.20 and later) measures what we want to know: how much time tasks lost because a resource was not available.

<figure class="fig">
<svg viewBox="0 0 720 250" role="img" aria-label="Two tasks over ten seconds. PSI some covers the five seconds in which at least one task is stalled, full covers the two seconds in which every non-idle task is stalled.">
<path class="grid" d="M110 26V206"/>
<text class="t2" x="110" y="224" text-anchor="middle">0</text>
<path class="grid" d="M226 26V206"/>
<text class="t2" x="226" y="224" text-anchor="middle">2</text>
<path class="grid" d="M342 26V206"/>
<text class="t2" x="342" y="224" text-anchor="middle">4</text>
<path class="grid" d="M458 26V206"/>
<text class="t2" x="458" y="224" text-anchor="middle">6</text>
<path class="grid" d="M574 26V206"/>
<text class="t2" x="574" y="224" text-anchor="middle">8</text>
<path class="grid" d="M690 26V206"/>
<text class="t2" x="690" y="224" text-anchor="middle">10</text>
<text class="t2" x="400" y="242" text-anchor="middle">time (s)</text>
<text class="th" x="98" y="50" text-anchor="end">task X</text>
<rect class="w1" x="110" y="32" width="114.5" height="26" rx="2"/>
<text class="t2" x="168" y="50" text-anchor="middle">working</text>
<rect class="w2" x="226" y="32" width="172.5" height="26" rx="2"/>
<text class="t2" x="313" y="50" text-anchor="middle">stalled on I/O</text>
<rect class="w1" x="400" y="32" width="172.5" height="26" rx="2"/>
<text class="t2" x="487" y="50" text-anchor="middle">working</text>
<rect class="w2" x="574" y="32" width="56.5" height="26" rx="2"/>
<text class="t2" x="603" y="50" text-anchor="middle">stall</text>
<rect class="w1" x="632" y="32" width="56.5" height="26" rx="2"/>
<text class="th" x="98" y="86" text-anchor="end">task Y</text>
<rect class="w1" x="110" y="68" width="230.5" height="26" rx="2"/>
<text class="t2" x="226" y="86" text-anchor="middle">working</text>
<rect class="w2" x="342" y="68" width="114.5" height="26" rx="2"/>
<text class="t2" x="400" y="86" text-anchor="middle">stalled</text>
<rect class="w1" x="458" y="68" width="85.5" height="26" rx="2"/>
<text class="t2" x="501.5" y="86" text-anchor="middle">working</text>
<rect class="box" x="545" y="68" width="143.5" height="26" rx="2"/>
<text class="t2" x="617.5" y="86" text-anchor="middle">idle (sleeping)</text>
<path class="axis" d="M110 110H690"/>
<text class="th" x="98" y="142" text-anchor="end">some</text>
<rect class="w4" x="226" y="124" width="230.5" height="26" rx="2"/>
<text class="t2" x="342" y="142" text-anchor="middle">at least one stalled: 4 s</text>
<rect class="w4" x="574" y="124" width="56.5" height="26" rx="2"/>
<text class="t2" x="603" y="142" text-anchor="middle">1 s</text>
<text class="th" x="98" y="180" text-anchor="end">full</text>
<rect class="w2" x="342" y="162" width="56.5" height="26" rx="2"/>
<text class="t2" x="371" y="180" text-anchor="middle">1 s</text>
<rect class="w2" x="574" y="162" width="56.5" height="26" rx="2"/>
<text class="t2" x="603" y="180" text-anchor="middle">1 s</text>
</svg>
<figcaption>How PSI counts. Here <code>some</code> is 50% and <code>full</code> is 20%. An idle task does not count, so when only X has work to do, its stall alone is a <code>full</code> stall.</figcaption>
</figure>

This was one of our test machines while other jobs were writing to its disk:

```console
$ cat /proc/pressure/io
some avg10=8.21 avg60=3.94 avg300=4.17 total=1589012402
full avg10=7.77 avg60=3.73 avg300=3.80 total=1449846193
```

In the last ten seconds, some task was waiting for I/O 8.2% of the time, and 7.8% of the time every non-idle task was. `total` is in microseconds; sample it twice for an exact figure over any interval.

| Reading | Meaning |
|---|---|
| `cpu some` high | More runnable tasks than CPUs, or a cgroup being throttled |
| `memory some` above a few percent | Reclaim is slowing programs down: memory is too small for the working set |
| `memory full` above a few percent | Thrashing. An OOM kill or a hang may be close |
| `io full` high | Storage is the bottleneck for everything that runs |

Each cgroup has its own files (`cpu.pressure`, `memory.pressure`, `io.pressure`), so you can ask which service is suffering. Reading them for every service takes one line:

```bash
grep -H some /sys/fs/cgroup/system.slice/*.service/memory.pressure | sort -t= -k2 -rn | head
```

## Choosing the next tool

```mermaid
flowchart TD
    S["One process is slow"] --> Q{"Is it using CPU?"}
    Q -->|"yes, a full core"| P["perf record: which code?"]
    Q -->|"a little"| T{"nr_throttled growing?"}
    T -->|yes| K["CPU quota too small"]
    T -->|no| W{"What is it waiting for?"}
    W -->|"state D"| D["iostat, biolatency"]
    W -->|"state S, in recv or epoll"| N["ss -tinp, then the peer"]
    W -->|"state S, in futex"| L["Lock: thread dump, off-CPU profile"]
    W -->|"state R but not running"| R["CPU queue: runqlat"]
```

To see the state and the kernel function in which each thread sleeps:

```bash
ps -L -o tid,state,wchan:30,comm -p "$PID"
sudo cat /proc/$PID/stack           # kernel stack of a task stuck in D
```

### perf: where CPU time goes

`perf` samples the program counter many times per second. The cost is small and the program needs no change.

```bash
sudo perf top -p "$PID"                          # live view
sudo perf record -F 99 -g -p "$PID" -- sleep 30  # sample with call stacks
sudo perf report --stdio | head -50
```

Sampling at 99 Hz rather than 100 avoids running in step with timers. If stacks are broken, the program was built without frame pointers. [CPU Profiling & Tuning](../optimization/cpu-optimization.html) covers flame graphs and hardware counters.

A CPU profile says nothing about a program that is waiting. For that you need tracing.

### strace: what it asks of the kernel

`strace` prints each system call with arguments and result. It is the quickest way to answer "which file is it looking for?" or "what is it stuck on?"

```bash
strace -f -p "$PID" -e trace=network -T     # network calls with duration
strace -c -f -p "$PID"                      # totals per call, Ctrl-C to print
strace -y -e trace=openat,read ./program    # -y shows paths beside descriptors
```

> **strace can stop a production service.** It pauses the program twice for each system call. A worst case, `dd` copying single bytes, went from 0.3 s to between 100 and 190 s in our tests, several hundred times slower. If you need only a few calls from a program you start yourself, `strace -f --seccomp-bpf -e trace=openat` leaves the others at full speed: the same test then took 0.25 s. For a running process under load, use bpftrace.
{: .danger }

### ss: the state of connections

`ss -tinp` shows what TCP itself knows. The useful fields are:

| Field | Meaning |
|---|---|
| `Recv-Q` large | The local application is not reading |
| `Send-Q` large | The peer or the network is not taking data |
| `rtt:48.1/2.3` | Smoothed round-trip time and its variation, in ms |
| `retrans:0/17` | Retransmissions now and in total |
| `cwnd:10` | Congestion window, in segments |
| `rwnd_limited`, `sndbuf_limited` | Share of time blocked by the receiver or by a small send buffer |
| `app_limited` | The application is not supplying data fast enough |

These settle the argument about whether the network, the client or the server is slow.

### bpftrace: questions nobody anticipated

`bpftrace` compiles a one-line script into an [eBPF](networking-and-ebpf.html#ebpf) program. Aggregation happens in the kernel, so even frequent events are affordable. Averages hide problems; histograms show them. This one records how long each disk request took:

```bash
sudo bpftrace -e '
tracepoint:block:block_rq_issue    { @t[args.dev, args.sector] = nsecs; }
tracepoint:block:block_rq_complete /@t[args.dev, args.sector]/ {
  @usecs = hist((nsecs - @t[args.dev, args.sector]) / 1000);
  delete(@t[args.dev, args.sector]);
}
END { clear(@t); }'
```

```text
@usecs:
[16, 32)               1 |                                                    |
[32, 64)               1 |                                                    |
[64, 128)             30 |@@@@@@@                                             |
[128, 256)           124 |@@@@@@@@@@@@@@@@@@@@@@@@@@@@@                       |
[256, 512)           151 |@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@                |
[512, 1K)             60 |@@@@@@@@@@@@@@                                      |
[1K, 2K)              42 |@@@@@@@@@@                                          |
[2K, 4K)              84 |@@@@@@@@@@@@@@@@@@@@                                |
[4K, 8K)             216 |@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@|
[8K, 16K)              7 |@                                                   |
```

There are two humps, one near 0.3 ms and one near 6 ms. An average of about 2.5 ms would describe almost no request. Two humps mean two kinds of work, for example cached writes and cache flushes, and the next step is to split the histogram by request type.

More that are worth keeping:

```bash
# Time from wakeup to running: the CPU queue as tasks experience it (microseconds)
sudo bpftrace -e '
tracepoint:sched:sched_wakeup, tracepoint:sched:sched_wakeup_new { @q[args.pid] = nsecs; }
tracepoint:sched:sched_switch {
  $t = @q[args.next_pid];
  if ($t) { @usecs = hist((nsecs - $t) / 1000); delete(@q[args.next_pid]); }
}
END { clear(@q); }'

# Who opens which files
sudo bpftrace -e 'tracepoint:syscalls:sys_enter_openat { printf("%s %s\n", comm, str(args.filename)); }'

# TCP retransmissions by destination
sudo bpftrace -e 'tracepoint:tcp:tcp_retransmit_skb { @[ntop(args.daddr), args.dport] = count(); }'

# System calls by process
sudo bpftrace -e 'tracepoint:raw_syscalls:sys_enter { @[comm] = count(); }'
```

The *bcc* and *bpftrace* packages include finished versions of these and many more: `runqlat`, `biolatency`, `opensnoop`, `tcpretrans`, `execsnoop` (short-lived processes that `top` misses) and `offcputime` (stacks of waiting threads).

## Worked cases

### Slow at 20% CPU

**Symptom.** An API in a container has p99 latency of 200 ms and more. Its dashboard shows 20% CPU.

**Wrong turn.** CPU is low, so blame the database.

**Evidence.** `cat /sys/fs/cgroup/cpu.stat` in the container shows `nr_throttled 131` of `nr_periods 135`. Twenty percent *is* the limit: `cpu.max` reads `20000 100000`. The four worker threads use up the budget in 5 ms and wait for the remaining 95.

**Fix.** Raise or remove the limit, and match the worker count to it. The [quota section](processes-and-memory.html#quotas-and-throttling) has the timeline and the measurements.

### Memory at 98%, nothing wrong

**Symptom.** An alert fires because a container uses 98% of its memory limit. A restart brings it down, and it climbs again within an hour.

**Evidence.** `memory.stat` shows a small, constant `anon` and a large `file`. `memory.pressure` is zero, and `oom_kill` in `memory.events` is 0. The container reads files and the kernel caches them.

**Fix.** Change the alert, not the service: watch `anon`, pressure and `oom_kill`. A real leak shows as `anon` that grows without levelling off.

### New connections take one extra second

**Symptom.** Most requests take 20 ms. A few take 1.02 s, and some 2.02 s.

**Reasoning.** Those are not random numbers. They are the TCP retransmission timer for a lost SYN: one second per try on current kernels, and 1 s then 1 + 2 s before Linux 6.5. Something drops the first packet of some connections.

**Evidence.** `nstat -az TcpExtListenOverflows` rises on the server, and `ss -ltn` shows `Recv-Q` at its limit during bursts. If those are clean, check `nf_conntrack_count` on every hop that does NAT.

**Fix.** Make the server accept faster (often an event loop blocked by something else), and raise the backlog in both the application and `somaxconn`.

### High load, idle CPUs

**Symptom.** Load 60 on 16 CPUs, 95% idle. SSH works, `df` hangs.

**Evidence.** `ps -eo state,pid,wchan:30,comm | awk '$1=="D"'` lists dozens of processes, all with an `nfs` or `rpc` function in the `wchan` column.

**Cause.** A network mount whose server is gone. Every process that touches it blocks in `D` and adds one to the load. `df` hung because it asks every mount.

**Fix.** Restore the server, or detach with `umount -l`. For mounts that are not essential, use automounting so that boot and monitoring do not depend on them.

## Being ready beforehand

Most incidents are over before anyone logs in, so record in advance:

- **History at short intervals.** `sysstat` collects every ten minutes by default. One minute or less is far more useful. `atop` also records each process.
- **PSI, throttling, `ListenOverflows`, retransmits and conntrack usage** in the [metrics system](../observability/metrics.html). Few default dashboards include them.
- **Tools and symbols on the machine,** or a tested debug image. For Kubernetes, `kubectl debug node/<name> -it --image=<image>` starts one.
- **What normal looks like.** `iostat` reporting 8 ms means nothing unless you know last week's figure.

Change one thing at a time, and check that the number from your first question moved. If you cannot explain why a change helped, the cause is probably still there.

## See also

- [Processes & Memory](processes-and-memory.html): throttling, reclaim and the OOM killer.
- [CPU Profiling & Tuning](../optimization/cpu-optimization.html): from a flame graph to faster code.
- [Observability](../observability/): metrics, logs and traces across many machines.
- [Incident Response](../technology/cybersecurity/incident-response.html): when the cause may be an intruder.
- Brendan Gregg, [The USE Method](https://www.brendangregg.com/usemethod.html).
