---
layout: docs
title: "Linux"
description: "The kernel under every container, cloud instance and database on this site: what it does, what its operations cost, and where to look when it is slow."
permalink: /docs/linux/
---

Containers, Kubernetes nodes, cloud instances, databases and most build machines are Linux processes with different names. When one of them misbehaves, the explanation is often in the kernel: a cgroup that ran out of quota, a page cache under pressure, an `fsync` waiting for a disk, a full accept queue. These pages explain the kernel well enough to predict that behaviour and to find it on a live machine.

## One kernel, four things to share

The kernel shares four resources among programs that each believe they own the machine: CPU time, memory, storage and the network. Each has a subsystem, a queue where work waits, and a set of files and tools that expose it.

<figure class="fig fig--wide">
<svg viewBox="0 0 760 370" role="img" aria-label="Layers of a Linux system. User space sits on the system call interface, below it four kernel subsystems: scheduler, virtual memory, VFS and block layer, network stack, each on its hardware, with the tools that observe each.">
<defs><marker id="lx-map" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<rect class="box" x="20" y="16" width="720" height="50" rx="5"/>
<text class="th" x="34" y="46">User space</text>
<text class="t2" x="150" y="38">your program, its threads, libc</text>
<text class="tm" x="150" y="55">strace, ltrace, language profilers</text>
<rect class="hot" x="20" y="80" width="720" height="30" rx="5"/>
<text class="th" x="34" y="100">System call interface</text>
<text class="t2" x="726" y="100" text-anchor="end">several hundred calls: read, mmap, clone, futex, epoll_wait ...</text>
<path class="edge" d="M80 66V79" marker-end="url(#lx-map)"/>
<path class="edge" d="M80 110V123" marker-end="url(#lx-map)"/>
<rect class="w1" x="20" y="124" width="174" height="120" rx="5"/>
<text class="th" x="107" y="148" text-anchor="middle">Scheduler</text>
<text class="t2" x="107" y="167" text-anchor="middle">who runs, for how long</text>
<text class="tm" x="107" y="200" text-anchor="middle">perf sched</text>
<text class="tm" x="107" y="220" text-anchor="middle">/proc/pressure/cpu</text>
<path class="edge" d="M107 244V275" marker-end="url(#lx-map)"/>
<rect class="box" x="20" y="276" width="174" height="30" rx="5"/>
<text x="107" y="296" text-anchor="middle">CPUs</text>
<rect class="w2" x="202" y="124" width="174" height="120" rx="5"/>
<text class="th" x="289" y="148" text-anchor="middle">Virtual memory</text>
<text class="t2" x="289" y="167" text-anchor="middle">page tables, page cache</text>
<text class="tm" x="289" y="200" text-anchor="middle">free, vmstat</text>
<text class="tm" x="289" y="220" text-anchor="middle">/proc/pressure/memory</text>
<path class="edge" d="M289 244V275" marker-end="url(#lx-map)"/>
<rect class="box" x="202" y="276" width="174" height="30" rx="5"/>
<text x="289" y="296" text-anchor="middle">RAM, swap</text>
<rect class="w3" x="384" y="124" width="174" height="120" rx="5"/>
<text class="th" x="471" y="148" text-anchor="middle">VFS and block layer</text>
<text class="t2" x="471" y="167" text-anchor="middle">ext4, XFS, btrfs, queues</text>
<text class="tm" x="471" y="200" text-anchor="middle">iostat, biolatency</text>
<text class="tm" x="471" y="220" text-anchor="middle">/proc/pressure/io</text>
<path class="edge" d="M471 244V275" marker-end="url(#lx-map)"/>
<rect class="box" x="384" y="276" width="174" height="30" rx="5"/>
<text x="471" y="296" text-anchor="middle">SSDs, disks</text>
<rect class="w4" x="566" y="124" width="174" height="120" rx="5"/>
<text class="th" x="653" y="148" text-anchor="middle">Network stack</text>
<text class="t2" x="653" y="167" text-anchor="middle">TCP, netfilter, qdisc</text>
<text class="tm" x="653" y="200" text-anchor="middle">ss, nstat</text>
<text class="tm" x="653" y="220" text-anchor="middle">tcpdump, nft</text>
<path class="edge" d="M653 244V275" marker-end="url(#lx-map)"/>
<rect class="box" x="566" y="276" width="174" height="30" rx="5"/>
<text x="653" y="296" text-anchor="middle">NICs</text>
<rect class="box" x="20" y="322" width="720" height="34" rx="5"/>
<text class="th" x="34" y="344">eBPF, tracepoints, kprobes</text>
<text class="t2" x="726" y="344" text-anchor="end">programmable probes that attach inside any box above: bpftrace, bcc, perf</text>
</svg>
<figcaption>The four subsystems, the hardware each one shares out, and (in monospace) where to look at each. Almost every performance question starts by deciding which column it belongs to.</figcaption>
</figure>

Programs reach all of it through **system calls**. A system call switches the CPU to kernel mode, runs kernel code on behalf of the calling thread, and returns. Everything else in the kernel happens because hardware interrupted it or because a kernel thread (`kswapd`, `ksoftirqd`, writeback workers) had deferred work to do.

### Following one request

A web server answering a request for a small file touches all four columns:

1. A packet lands in the NIC's ring buffer. The driver's poll loop picks it up, the TCP code appends the data to a **socket queue**, and the server's thread is marked runnable.
2. The **scheduler** decides when that thread gets a CPU. Until it does, the request waits, and no application log will show it.
3. The thread calls `read()` on the file. If the data is in the **page cache**, the kernel copies it out in microseconds. If not, the thread sleeps while the block layer fetches it.
4. Touching a buffer for the first time raises a **page fault**, and the kernel supplies a frame of memory.
5. `write()` on the socket hands data to TCP, which sends it when the congestion and receive windows allow.

The application sees three system calls. A latency problem can sit in any of the five steps.

## What kernel operations cost

Knowing rough costs is what turns "it is slow" into a hypothesis. A service that calls `fsync` for each request has a throughput ceiling set by the disk; a service that makes ten extra system calls per request usually has nothing to worry about.

<figure class="fig">
<svg viewBox="0 0 760 348" role="img" aria-label="Logarithmic bar chart of measured costs, from 0.8 nanoseconds for a cached memory access to 14 milliseconds for an fsync that extends a file.">
<path class="grid" d="M326 24V334"/>
<text class="t2" x="326" y="16" text-anchor="middle">1 ns</text>
<path class="grid" d="M482 24V334"/>
<text class="t2" x="482" y="16" text-anchor="middle">1 µs</text>
<path class="grid" d="M638 24V334"/>
<text class="t2" x="638" y="16" text-anchor="middle">1 ms</text>
<path class="grid" d="M716 24V334"/>
<text class="t2" x="716" y="16" text-anchor="middle">30 ms</text>
<text x="262" y="49" text-anchor="end">TLB hit and L1 cache hit</text>
<rect class="w3" x="274" y="35" width="46.7" height="18" rx="3"/>
<text class="th" x="328.7" y="49">0.8 ns</text>
<text x="262" y="79" text-anchor="end">System call (getppid)</text>
<rect class="w1" x="274" y="65" width="172.8" height="18" rx="3"/>
<text class="th" x="454.8" y="79">210 ns</text>
<text x="262" y="109" text-anchor="end">Minor page fault, 4 KiB</text>
<rect class="w1" x="274" y="95" width="224" height="18" rx="3"/>
<text class="th" x="506" y="109">2 µs</text>
<text x="262" y="139" text-anchor="end">write() of 4 KiB into the page cache</text>
<rect class="w1" x="274" y="125" width="232.8" height="18" rx="3"/>
<text class="th" x="514.8" y="139">3 µs</text>
<text x="262" y="169" text-anchor="end">Switch to another process and wake it</text>
<rect class="w1" x="274" y="155" width="236.5" height="18" rx="3"/>
<text class="th" x="518.5" y="169">3.5 µs</text>
<text x="262" y="199" text-anchor="end">Create and join a thread</text>
<rect class="w2" x="274" y="185" width="293.5" height="18" rx="3"/>
<text class="th" x="575.5" y="199">44 µs</text>
<text x="262" y="229" text-anchor="end">fork, exit, wait: small process</text>
<rect class="w2" x="274" y="215" width="325.1" height="18" rx="3"/>
<text class="th" x="607.1" y="229">180 µs</text>
<text x="262" y="259" text-anchor="end">fdatasync() after overwriting a block</text>
<rect class="w2" x="274" y="245" width="326.4" height="18" rx="3"/>
<text class="th" x="608.4" y="259">190 µs</text>
<text x="262" y="289" text-anchor="end">fork, exit, wait: 256 MiB resident</text>
<rect class="w2" x="274" y="275" width="419.2" height="18" rx="3"/>
<text class="th" x="701.2" y="289">11.5 ms</text>
<text x="262" y="319" text-anchor="end">fsync() after extending a file</text>
<rect class="w2" x="274" y="305" width="424.2" height="18" rx="3"/>
<text class="th" x="706.2" y="319">14 ms</text>
</svg>
<figcaption>Typical cost (mean or median over many runs) of common kernel operations on a logarithmic scale, measured for this page on Linux 6.18 in a busy WSL2 virtual machine (Ryzen 9 7950X3D, ext4 on a virtual disk). Absolute numbers will differ on your hardware; the seven orders of magnitude between top and bottom will not.</figcaption>
</figure>

Two comparisons are worth remembering. Forking a process with 256 MiB of resident memory took about sixty times longer than forking a small one, although no memory was copied: the kernel had to duplicate 65,536 page-table entries. And making a write durable costs from sixty to nearly five thousand times as much as making it, which is the central fact of [database storage engines](../technology/database-design/storage-internals.html).

## Everything is a file, more or less

Processes, devices, tunables and kernel statistics all appear in the file tree, so ordinary tools can read them.

| Path | What is there | Try |
|---|---|---|
| `/proc/<pid>/` | One process: memory map, open files, status, limits | `ls -l /proc/self/fd` |
| `/proc/pressure/` | Time lost waiting for CPU, memory and I/O | `cat /proc/pressure/io` |
| `/proc/sys/` | Tunables, also reached with `sysctl` | `sysctl vm.swappiness` |
| `/sys/fs/cgroup/` | Resource groups: limits and usage of every service and container | `cat /sys/fs/cgroup/cpu.stat` |
| `/sys/block/`, `/sys/class/net/` | Devices and their queues | `cat /sys/block/*/queue/scheduler` |
| `/sys/kernel/tracing/` | Trace events, the raw interface under perf and bpftrace | `ls /sys/kernel/tracing/events` |

These files are generated when read; nothing is stored on disk. A container sees the same `/proc/meminfo` and `/proc/loadavg` as its host, which is why naive programs in containers size themselves for the whole machine. Its own limits are in `/sys/fs/cgroup`.

## Kernel versions

A new kernel is released every nine or ten weeks. Distributions pick one, then backport fixes for years, so the version from `uname -r` tells you the base but not every feature. As of 22 December 2026, [kernel.org](https://www.kernel.org/category/releases.html) lists:

| Series | Released | Projected end of life | Note |
|---|---|---|---|
| 7.4 | December 2026 | when 7.5 settles | Newest mainline release |
| 7.3 | October 2026 | October 2028 | Newest long-term series |
| 6.18 | November 2025 | December 2028 | Long-term |
| 6.12 | November 2024 | December 2028 | Long-term |
| 6.6 | October 2023 | December 2027 | Long-term |
| 6.1 | December 2022 | December 2027 | Long-term |

The 5.10 and 5.15 series reached end of life on 1 December 2026. The change from 6 to 7 marks no break: the major number goes up when the minor number gets large.

The rule that matters more than the numbers is that the kernel does not knowingly break user space. A static binary built fifteen years ago still runs. In-kernel interfaces have no such promise, so out-of-tree drivers need rebuilding for every version.

## Where to go

| You want to know | Page |
|---|---|
| Who gets the CPU, what a page fault is, why something was OOM-killed, how containers are limited | [Processes & Memory](processes-and-memory.html) |
| What `write()` and `fsync()` promise, which filesystem to choose, how io_uring works | [Filesystems & Storage](filesystems-and-storage.html) |
| Where a packet goes, where it was dropped, what eBPF can do | [Kernel Networking & eBPF](networking-and-ebpf.html) |
| What to type on a slow machine, in what order | [Diagnosing a Live System](diagnostics.html) |

Read Processes & Memory first if you are reading in order; the others lean on it.

## See also

- [Container Runtimes](../technology/container-runtimes.html): how namespaces and cgroups are assembled into a container.
- [Networking](../technology/networking/): protocols, routing and transport, independent of the operating system.
- [Performance](../optimization/): making the program faster once you know the kernel is not the problem.
- [Concurrency & Memory Models](../languages/concurrency.html): locks and atomics above the futex.
