---
layout: docs
title: "Optimization: CPU Profiling & Tuning"
description: "Find out why code is slow on a real core, then fix it: sampling and top-down analysis, SIMD, branches, and the limits of adding threads."
permalink: /docs/optimization/cpu-optimization.html
---

A modern core can finish four to eight instructions per cycle, and most programs get one or two. The missing work is not lost to arithmetic. It is lost to waiting for memory, to guesses about branches that turned out wrong, and to dependencies that force operations into a line. This page shows how to measure which of these it is, and what to do about each. Check the [algorithm](./algorithmic-optimization.html) first; data layout has [its own page](./memory-optimization.html).

## Worked Example: An Optimization Pass

Here is the whole method once, with measurements. A loop advances a million game entities, `position += velocity * dt`. Each entity is a 96-byte struct with names, icons and other fields between the numbers.

| Step | What limits it | Change | Time |
|------|-------------|--------|------:|
| Start | Memory: 96 MB of entities do not fit in the cache | | 5.8 ms |
| 1. Layout | The loop uses 24 of every 96 bytes it loads | Positions and velocities in [their own arrays](./memory-optimization.html#aos-vs-soa) | 0.73 ms |
| 2. Vectorize | Now limited by arithmetic, one number at a time | `-O3 -march=x86-64-v3`: 8 numbers per instruction | 0.28 ms |
| 3. Threads | Independent elements | 8 threads, pinned | about 0.07 ms |

That is about 80 times faster with the same algorithm. The order matters. Giving the *original* loop 8 threads brings it to 2.3 ms, a gain of 2.5, because eight cores then wait for the same memory.

<small>One million entities, GCC 14, Ryzen 9 7950X3D, best of 3,000 runs on a machine with other work running; the last figure varied between 0.03 and 0.12 ms. The memory page plots a separate run, with 5.5 and 0.20 ms for the first and third rows.</small>

## Profiling Tools

Profile a **release build with debug symbols** (`-O2 -g`, or RelWithDebInfo) on a realistic, unfavorable workload.

| Approach | How it works | Strengths | Weaknesses |
|----------|-------------|-----------|------------|
| **Sampling** (`perf`, samply, VTune, Instruments, Superluminal) | Interrupt periodically and record the call stack | Low overhead, unmodified binaries, shows where time goes | Misses rare events; no call counts |
| **Instrumentation** (Tracy zones, engine profilers) | Record a timestamp at scope entry and exit | Exact durations and ordering on a timeline | Distorts small functions; sees only what you marked |

Start with sampling to find where time goes. Add instrumentation where you need the story of one particular frame or request.

### perf on Linux

```bash
# Sample call stacks 999 times a second. Frame-pointer unwinding is cheap and accurate
# if the code was built with -fno-omit-frame-pointer; --call-graph dwarf works without.
perf record -F 999 --call-graph fp ./my_app --workload=stress

perf report            # hot functions, with callers and callees
perf annotate          # samples per instruction inside one function

# Hardware events for the whole run
perf stat -e cycles,instructions,branches,branch-misses,cache-misses ./my_app

# Top-down breakdown (needs CPU and kernel support)
perf stat -M TopdownL1 ./my_app
```

Ubuntu since 24.04 and Fedora since 38 compile their packages with frame pointers, so stacks through system libraries unwind cleanly. Build your own code the same way; the cost is typically one or two percent.

Two ratios give a first diagnosis:

- **Instructions per cycle** (IPC). Below about 1, the core is mostly stalled and removing arithmetic will not help. Between 2 and 4 is good for compute loops.
- **Branch miss rate**. Above a few percent in a hot loop deserves a look.

High IPC does not mean useful work. A spinning lock has excellent IPC.

### Flame graphs

<figure class="fig fig--wide">
<svg viewBox="0 0 720 222" role="img" aria-label="A flame graph of a server: wide frames at the top are where the time goes">
  <rect class="box" x="20" y="172" width="680" height="30" rx="2"/>
  <text class="t2" x="26" y="192">main</text>
  <rect class="box" x="20" y="140" width="625.6" height="30" rx="2"/>
  <text class="t2" x="26" y="160">handle_request  92%</text>
  <rect class="box" x="645.6" y="140" width="54.4" height="30" rx="2"/>
  <text class="t2" x="651.6" y="160">log</text>
  <rect class="box" x="20" y="108" width="394.4" height="30" rx="2"/>
  <text class="t2" x="26" y="128">render_page  58%</text>
  <rect class="box" x="414.4" y="108" width="163.2" height="30" rx="2"/>
  <text class="t2" x="420.4" y="128">query  24%</text>
  <rect class="box" x="577.6" y="108" width="68" height="30" rx="2"/>
  <text class="t2" x="583.6" y="128">parse  10%</text>
  <rect class="box" x="20" y="76" width="81.6" height="30" rx="2"/>
  <text class="t2" x="26" y="96">escape</text>
  <rect class="box" x="101.6" y="76" width="299.2" height="30" rx="2"/>
  <text class="t2" x="107.6" y="96">format_row  44%</text>
  <rect class="box" x="414.4" y="76" width="115.6" height="30" rx="2"/>
  <text class="t2" x="420.4" y="96">socket wait</text>
  <rect class="w2" x="101.6" y="44" width="251.6" height="30" rx="2"/>
  <text class="t2" x="107.6" y="64">malloc / free  37%</text>
  <rect class="box" x="353.2" y="44" width="40.8" height="30" rx="2"/>
  <text class="t2" x="359.2" y="64">copy</text>
  <rect class="w2" x="101.6" y="12" width="95.2" height="30" rx="2"/>
  <text class="t2" x="107.6" y="32">lock  14%</text>
  <text class="t2" x="20" y="218">width = share of samples (order along x means nothing)</text>
</svg>
<figcaption>How to read a flame graph (constructed example). Each box is a function, sitting on its caller. The width is the share of samples that had it on the stack. Look for wide boxes with little on top. Here <code>format_row</code> is 44% of the time, but almost none of it is its own code: it allocates once per row, and the fix is to reuse a buffer.</figcaption>
</figure>

```bash
perf record -F 999 --call-graph fp ./my_app
perf script | stackcollapse-perf.pl | flamegraph.pl > profile.svg   # Brendan Gregg's scripts
# or: samply record ./my_app      opens an interactive view
```

A **differential** flame graph colors the functions that grew or shrank between two profiles. It is the quickest way to explain a regression. A CPU flame graph shows only time spent *running*; if a program is slow while its CPU use is low, record an off-CPU profile instead.

### Top-down microarchitecture analysis

When a function is hot and its code looks innocent, ask the hardware. Each cycle a core offers a fixed number of issue slots, and every slot has one of four fates.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 262" role="img" aria-label="Pipeline issue slots over ten cycles on an eight-wide core, coloured by what each slot was used for">
  <text class="t2" x="24" y="20">one column per cycle, one cell per issue slot</text>
  <rect class="w3" x="24" y="198" width="29" height="21"/>
  <text class="t2" x="38.5" y="213" text-anchor="middle">R</text>
  <rect class="w3" x="24" y="174" width="29" height="21"/>
  <text class="t2" x="38.5" y="189" text-anchor="middle">R</text>
  <rect class="w3" x="24" y="150" width="29" height="21"/>
  <text class="t2" x="38.5" y="165" text-anchor="middle">R</text>
  <rect class="w3" x="24" y="126" width="29" height="21"/>
  <text class="t2" x="38.5" y="141" text-anchor="middle">R</text>
  <rect class="w3" x="24" y="102" width="29" height="21"/>
  <text class="t2" x="38.5" y="117" text-anchor="middle">R</text>
  <rect class="w3" x="24" y="78" width="29" height="21"/>
  <text class="t2" x="38.5" y="93" text-anchor="middle">R</text>
  <rect class="w3" x="24" y="54" width="29" height="21"/>
  <text class="t2" x="38.5" y="69" text-anchor="middle">R</text>
  <rect class="w3" x="24" y="30" width="29" height="21"/>
  <text class="t2" x="38.5" y="45" text-anchor="middle">R</text>
  <text class="t2" x="38.5" y="240" text-anchor="middle">1</text>
  <rect class="w3" x="56" y="198" width="29" height="21"/>
  <text class="t2" x="70.5" y="213" text-anchor="middle">R</text>
  <rect class="w3" x="56" y="174" width="29" height="21"/>
  <text class="t2" x="70.5" y="189" text-anchor="middle">R</text>
  <rect class="w3" x="56" y="150" width="29" height="21"/>
  <text class="t2" x="70.5" y="165" text-anchor="middle">R</text>
  <rect class="w3" x="56" y="126" width="29" height="21"/>
  <text class="t2" x="70.5" y="141" text-anchor="middle">R</text>
  <rect class="w3" x="56" y="102" width="29" height="21"/>
  <text class="t2" x="70.5" y="117" text-anchor="middle">R</text>
  <rect class="w5" x="56" y="78" width="29" height="21"/>
  <text class="t2" x="70.5" y="93" text-anchor="middle">C</text>
  <rect class="w5" x="56" y="54" width="29" height="21"/>
  <text class="t2" x="70.5" y="69" text-anchor="middle">C</text>
  <rect class="w5" x="56" y="30" width="29" height="21"/>
  <text class="t2" x="70.5" y="45" text-anchor="middle">C</text>
  <text class="t2" x="70.5" y="240" text-anchor="middle">2</text>
  <rect class="w3" x="88" y="198" width="29" height="21"/>
  <text class="t2" x="102.5" y="213" text-anchor="middle">R</text>
  <rect class="w3" x="88" y="174" width="29" height="21"/>
  <text class="t2" x="102.5" y="189" text-anchor="middle">R</text>
  <rect class="w1" x="88" y="150" width="29" height="21"/>
  <text class="t2" x="102.5" y="165" text-anchor="middle">M</text>
  <rect class="w1" x="88" y="126" width="29" height="21"/>
  <text class="t2" x="102.5" y="141" text-anchor="middle">M</text>
  <rect class="w1" x="88" y="102" width="29" height="21"/>
  <text class="t2" x="102.5" y="117" text-anchor="middle">M</text>
  <rect class="w1" x="88" y="78" width="29" height="21"/>
  <text class="t2" x="102.5" y="93" text-anchor="middle">M</text>
  <rect class="w1" x="88" y="54" width="29" height="21"/>
  <text class="t2" x="102.5" y="69" text-anchor="middle">M</text>
  <rect class="w1" x="88" y="30" width="29" height="21"/>
  <text class="t2" x="102.5" y="45" text-anchor="middle">M</text>
  <text class="t2" x="102.5" y="240" text-anchor="middle">3</text>
  <rect class="w1" x="120" y="198" width="29" height="21"/>
  <text class="t2" x="134.5" y="213" text-anchor="middle">M</text>
  <rect class="w1" x="120" y="174" width="29" height="21"/>
  <text class="t2" x="134.5" y="189" text-anchor="middle">M</text>
  <rect class="w1" x="120" y="150" width="29" height="21"/>
  <text class="t2" x="134.5" y="165" text-anchor="middle">M</text>
  <rect class="w1" x="120" y="126" width="29" height="21"/>
  <text class="t2" x="134.5" y="141" text-anchor="middle">M</text>
  <rect class="w1" x="120" y="102" width="29" height="21"/>
  <text class="t2" x="134.5" y="117" text-anchor="middle">M</text>
  <rect class="w1" x="120" y="78" width="29" height="21"/>
  <text class="t2" x="134.5" y="93" text-anchor="middle">M</text>
  <rect class="w1" x="120" y="54" width="29" height="21"/>
  <text class="t2" x="134.5" y="69" text-anchor="middle">M</text>
  <rect class="w1" x="120" y="30" width="29" height="21"/>
  <text class="t2" x="134.5" y="45" text-anchor="middle">M</text>
  <text class="t2" x="134.5" y="240" text-anchor="middle">4</text>
  <rect class="w1" x="152" y="198" width="29" height="21"/>
  <text class="t2" x="166.5" y="213" text-anchor="middle">M</text>
  <rect class="w1" x="152" y="174" width="29" height="21"/>
  <text class="t2" x="166.5" y="189" text-anchor="middle">M</text>
  <rect class="w1" x="152" y="150" width="29" height="21"/>
  <text class="t2" x="166.5" y="165" text-anchor="middle">M</text>
  <rect class="w1" x="152" y="126" width="29" height="21"/>
  <text class="t2" x="166.5" y="141" text-anchor="middle">M</text>
  <rect class="w1" x="152" y="102" width="29" height="21"/>
  <text class="t2" x="166.5" y="117" text-anchor="middle">M</text>
  <rect class="w1" x="152" y="78" width="29" height="21"/>
  <text class="t2" x="166.5" y="93" text-anchor="middle">M</text>
  <rect class="w1" x="152" y="54" width="29" height="21"/>
  <text class="t2" x="166.5" y="69" text-anchor="middle">M</text>
  <rect class="w1" x="152" y="30" width="29" height="21"/>
  <text class="t2" x="166.5" y="45" text-anchor="middle">M</text>
  <text class="t2" x="166.5" y="240" text-anchor="middle">5</text>
  <rect class="w3" x="184" y="198" width="29" height="21"/>
  <text class="t2" x="198.5" y="213" text-anchor="middle">R</text>
  <rect class="w3" x="184" y="174" width="29" height="21"/>
  <text class="t2" x="198.5" y="189" text-anchor="middle">R</text>
  <rect class="w3" x="184" y="150" width="29" height="21"/>
  <text class="t2" x="198.5" y="165" text-anchor="middle">R</text>
  <rect class="w3" x="184" y="126" width="29" height="21"/>
  <text class="t2" x="198.5" y="141" text-anchor="middle">R</text>
  <rect class="w3" x="184" y="102" width="29" height="21"/>
  <text class="t2" x="198.5" y="117" text-anchor="middle">R</text>
  <rect class="w3" x="184" y="78" width="29" height="21"/>
  <text class="t2" x="198.5" y="93" text-anchor="middle">R</text>
  <rect class="w5" x="184" y="54" width="29" height="21"/>
  <text class="t2" x="198.5" y="69" text-anchor="middle">C</text>
  <rect class="w5" x="184" y="30" width="29" height="21"/>
  <text class="t2" x="198.5" y="45" text-anchor="middle">C</text>
  <text class="t2" x="198.5" y="240" text-anchor="middle">6</text>
  <rect class="w3" x="216" y="198" width="29" height="21"/>
  <text class="t2" x="230.5" y="213" text-anchor="middle">R</text>
  <rect class="w3" x="216" y="174" width="29" height="21"/>
  <text class="t2" x="230.5" y="189" text-anchor="middle">R</text>
  <rect class="w3" x="216" y="150" width="29" height="21"/>
  <text class="t2" x="230.5" y="165" text-anchor="middle">R</text>
  <rect class="w2" x="216" y="126" width="29" height="21"/>
  <text class="t2" x="230.5" y="141" text-anchor="middle">B</text>
  <rect class="w2" x="216" y="102" width="29" height="21"/>
  <text class="t2" x="230.5" y="117" text-anchor="middle">B</text>
  <rect class="w2" x="216" y="78" width="29" height="21"/>
  <text class="t2" x="230.5" y="93" text-anchor="middle">B</text>
  <rect class="w2" x="216" y="54" width="29" height="21"/>
  <text class="t2" x="230.5" y="69" text-anchor="middle">B</text>
  <rect class="w2" x="216" y="30" width="29" height="21"/>
  <text class="t2" x="230.5" y="45" text-anchor="middle">B</text>
  <text class="t2" x="230.5" y="240" text-anchor="middle">7</text>
  <rect class="w2" x="248" y="198" width="29" height="21"/>
  <text class="t2" x="262.5" y="213" text-anchor="middle">B</text>
  <rect class="w2" x="248" y="174" width="29" height="21"/>
  <text class="t2" x="262.5" y="189" text-anchor="middle">B</text>
  <rect class="w2" x="248" y="150" width="29" height="21"/>
  <text class="t2" x="262.5" y="165" text-anchor="middle">B</text>
  <rect class="w2" x="248" y="126" width="29" height="21"/>
  <text class="t2" x="262.5" y="141" text-anchor="middle">B</text>
  <rect class="w2" x="248" y="102" width="29" height="21"/>
  <text class="t2" x="262.5" y="117" text-anchor="middle">B</text>
  <rect class="w2" x="248" y="78" width="29" height="21"/>
  <text class="t2" x="262.5" y="93" text-anchor="middle">B</text>
  <rect class="w2" x="248" y="54" width="29" height="21"/>
  <text class="t2" x="262.5" y="69" text-anchor="middle">B</text>
  <rect class="w2" x="248" y="30" width="29" height="21"/>
  <text class="t2" x="262.5" y="45" text-anchor="middle">B</text>
  <text class="t2" x="262.5" y="240" text-anchor="middle">8</text>
  <rect class="w4" x="280" y="198" width="29" height="21"/>
  <text class="t2" x="294.5" y="213" text-anchor="middle">F</text>
  <rect class="w4" x="280" y="174" width="29" height="21"/>
  <text class="t2" x="294.5" y="189" text-anchor="middle">F</text>
  <rect class="w4" x="280" y="150" width="29" height="21"/>
  <text class="t2" x="294.5" y="165" text-anchor="middle">F</text>
  <rect class="w4" x="280" y="126" width="29" height="21"/>
  <text class="t2" x="294.5" y="141" text-anchor="middle">F</text>
  <rect class="w4" x="280" y="102" width="29" height="21"/>
  <text class="t2" x="294.5" y="117" text-anchor="middle">F</text>
  <rect class="w4" x="280" y="78" width="29" height="21"/>
  <text class="t2" x="294.5" y="93" text-anchor="middle">F</text>
  <rect class="w4" x="280" y="54" width="29" height="21"/>
  <text class="t2" x="294.5" y="69" text-anchor="middle">F</text>
  <rect class="w4" x="280" y="30" width="29" height="21"/>
  <text class="t2" x="294.5" y="45" text-anchor="middle">F</text>
  <text class="t2" x="294.5" y="240" text-anchor="middle">9</text>
  <rect class="w3" x="312" y="198" width="29" height="21"/>
  <text class="t2" x="326.5" y="213" text-anchor="middle">R</text>
  <rect class="w3" x="312" y="174" width="29" height="21"/>
  <text class="t2" x="326.5" y="189" text-anchor="middle">R</text>
  <rect class="w3" x="312" y="150" width="29" height="21"/>
  <text class="t2" x="326.5" y="165" text-anchor="middle">R</text>
  <rect class="w3" x="312" y="126" width="29" height="21"/>
  <text class="t2" x="326.5" y="141" text-anchor="middle">R</text>
  <rect class="w3" x="312" y="102" width="29" height="21"/>
  <text class="t2" x="326.5" y="117" text-anchor="middle">R</text>
  <rect class="w4" x="312" y="78" width="29" height="21"/>
  <text class="t2" x="326.5" y="93" text-anchor="middle">F</text>
  <rect class="w4" x="312" y="54" width="29" height="21"/>
  <text class="t2" x="326.5" y="69" text-anchor="middle">F</text>
  <rect class="w4" x="312" y="30" width="29" height="21"/>
  <text class="t2" x="326.5" y="45" text-anchor="middle">F</text>
  <text class="t2" x="326.5" y="240" text-anchor="middle">10</text>
  <rect class="w3" x="366" y="46" width="20" height="18"/>
  <text class="t2" x="376" y="59.5" text-anchor="middle">R</text>
  <text class="th" x="396" y="60">36%</text>
  <text class="t2" x="438" y="60">Retiring: useful work</text>
  <rect class="w1" x="366" y="80" width="20" height="18"/>
  <text class="t2" x="376" y="93.5" text-anchor="middle">M</text>
  <text class="th" x="396" y="94">28%</text>
  <text class="t2" x="438" y="94">Back end, memory: waiting for data</text>
  <rect class="w2" x="366" y="114" width="20" height="18"/>
  <text class="t2" x="376" y="127.5" text-anchor="middle">B</text>
  <text class="th" x="396" y="128">16%</text>
  <text class="t2" x="438" y="128">Bad speculation: work thrown away</text>
  <rect class="w4" x="366" y="148" width="20" height="18"/>
  <text class="t2" x="376" y="161.5" text-anchor="middle">F</text>
  <text class="th" x="396" y="162">14%</text>
  <text class="t2" x="438" y="162">Front end: nothing was fetched in time</text>
  <rect class="w5" x="366" y="182" width="20" height="18"/>
  <text class="t2" x="376" y="195.5" text-anchor="middle">C</text>
  <text class="th" x="396" y="196">6%</text>
  <text class="t2" x="438" y="196">Back end, core: no free execution unit</text>
  <text class="t2" x="366" y="226">29 instructions in 10 cycles: IPC 2.9</text>
</svg>
<figcaption>Top-down analysis asks one question of every slot: did it retire an instruction, and if not, whose fault was it? In this constructed example a cache miss, one mispredicted branch and one fetch gap leave an 8-wide core running at an IPC of 2.9. The largest group that is not R names the next thing to fix.</figcaption>
</figure>

| Dominant group | What to try |
|-------------------|-----------|
| Retiring | The code is efficient per instruction. Do less work, or more per instruction with [SIMD](#simd-and-vectorization) |
| Back end, memory | [Better locality and layout](./memory-optimization.html#cache-locality-and-data-layout), smaller data, tiling, prefetching |
| Back end, core | Break dependency chains, use several accumulators, avoid division |
| Bad speculation | [Make branches predictable, or remove them](#branch-prediction) |
| Front end | Hot code too large or scattered: profile-guided optimization, [post-link layout](./platform-tuning.html#post-link-optimization), fewer indirect calls |

The method is Intel's; VTune, AMD uProf and `perf` all report it.

### Benchmarking hygiene

A profile says where. A microbenchmark says whether a change helped, and is easy to get wrong:

- Use a harness that handles repetition and statistics: Google Benchmark or nanobench (C++), Criterion (Rust), JMH (Java), pyperf (Python).
- Stop the compiler from deleting the work (`benchmark::DoNotOptimize`, `std::hint::black_box`).
- Randomize the input and make it large. A predictor can memorize several thousand outcomes of a repeated test array, and then the branch you are studying appears to be free.
- Pin the thread, to one type of core on hybrid CPUs, and fix the clock frequency if you can.
- Confirm the gain in the full program, where the cache is shared with everything else.

## SIMD and Vectorization

A **SIMD** instruction applies one operation to every lane of a wide register.

| Instruction set | Width | 32-bit lanes | Where |
|-----|---------------|:---:|--------------|
| SSE2 | 128 bits | 4 | Every x86-64 CPU |
| AVX2 with FMA | 256 bits | 8 | Most x86 CPUs since 2013 to 2015 |
| AVX-512 | 512 bits | 16 | Intel servers since 2017, AMD since Zen 4 (2022) |
| Arm NEON | 128 bits | 4 | Every 64-bit Arm CPU |
| Arm SVE, SVE2 | 128 to 2,048 bits, chosen by the hardware | varies | Graviton 3 and 4, NVIDIA Grace |

Intel dropped AVX-512 from its hybrid desktop CPUs because their efficiency cores lacked it. **AVX10** is its successor scheme: versioned, and the same on all cores of a chip.

### Auto-vectorization

Compilers vectorize loops when they can prove that it is safe. What stops them:

- **Aliasing.** If two pointers might overlap, a write through one may change what the other reads. `__restrict` promises that they do not.
- **Dependencies between iterations.** Floating-point sums are the common case: vectorizing reorders the additions and changes the rounding, so the compiler refuses unless you allow it with `-fassociative-math` or `#pragma omp simd reduction`.
- **Calls and early exits** in the loop body.
- **Scattered data.** Loading eight floats from eight structs costs about as much as eight scalar loads.

```cpp
#include <cstddef>

void add_scaled(float* __restrict out, const float* __restrict a,
                const float* __restrict b, float k, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i)
        out[i] = a[i] + k * b[i];
}
```

Ask the compiler what it did:

```bash
g++ -O3 -march=x86-64-v3 -fopt-info-vec-optimized -fopt-info-vec-missed -c add.cpp
clang++ -O3 -march=x86-64-v3 -Rpass=loop-vectorize -Rpass-missed=loop-vectorize -c add.cpp
```

Without a target flag, compilers emit SSE2 only. [Targeting the CPU](./platform-tuning.html#targeting-the-cpu) covers safe baselines and shipping several versions of a function.

### Latency hides in the accumulator

Vectorizing a sum is only half of the job. Each addition below must wait for the previous one, so one accumulator is limited by the *latency* of an add and not by how many the core can do at once. Several independent accumulators fill the gap.

```cpp
#include <immintrin.h>
#include <cstddef>

// Sum with AVX, 8 lanes and 4 independent accumulators.
float sum_avx(const float* d, std::size_t n) {
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    std::size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        a0 = _mm256_add_ps(a0, _mm256_loadu_ps(d + i));
        a1 = _mm256_add_ps(a1, _mm256_loadu_ps(d + i + 8));
        a2 = _mm256_add_ps(a2, _mm256_loadu_ps(d + i + 16));
        a3 = _mm256_add_ps(a3, _mm256_loadu_ps(d + i + 24));
    }
    __m256 a = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    float lane[8];
    _mm256_storeu_ps(lane, a);
    float total = 0;
    for (float x : lane) total += x;
    for (; i < n; ++i) total += d[i];      // the tail
    return total;
}
```

| Nanoseconds per element | 256 KB (fits in L2) | 256 MB (main memory) |
|---|---:|---:|
| Scalar loop | 0.63 | 0.63 |
| AVX, 1 accumulator | 0.078 | 0.11 |
| AVX, 2 accumulators | 0.040 | 0.10 |
| AVX, 4 accumulators | 0.026 | 0.10 |
| AVX, 8 accumulators | 0.026 | 0.10 |

Measured on a Ryzen 9 7950X3D. In cache the total gain is 24 times: 8 from the lanes and 3 from the accumulators. From main memory everything after the first step is useless, because the loop already runs as fast as the data arrives.

### Portable SIMD

Intrinsics are tied to one instruction set. The alternatives:

- **`std::simd`** (header `<simd>`) is part of C++26. GCC 16 ships an experimental implementation.
- **Google Highway**, **xsimd** and **EVE** compile one source for many targets, with runtime dispatch.
- Rust has `std::simd` (nightly only) and the `wide` crate; .NET has `Vector<T>`; Java has the Vector API, still incubating.

Prefer auto-vectorization with a compiler report in CI, and write explicit SIMD only for a hot loop that needs it.

## Branch Prediction

A core does not wait to find out which way a branch goes. It guesses and runs ahead. A correct guess is nearly free. A wrong one discards everything started since. Predictors learn loops, repeating patterns and correlations between branches very well. They cannot learn random data.

<figure class="fig">
<svg viewBox="0 0 720 320" role="img" aria-label="Measured nanoseconds per element against the fraction of elements that pass a test, with and without a branch">
  <path class="grid" d="M64 260L540 260"/>
  <text class="t2" x="56" y="264" text-anchor="end">0</text>
  <path class="grid" d="M64 184.7L540 184.7"/>
  <text class="t2" x="56" y="188.7" text-anchor="end">1</text>
  <path class="grid" d="M64 109.3L540 109.3"/>
  <text class="t2" x="56" y="113.3" text-anchor="end">2</text>
  <path class="grid" d="M64 34L540 34"/>
  <text class="t2" x="56" y="38" text-anchor="end">3</text>
  <path class="axis" d="M64 260L64 265"/>
  <text class="t2" x="64" y="280" text-anchor="middle">0%</text>
  <path class="axis" d="M159.2 260L159.2 265"/>
  <text class="t2" x="159.2" y="280" text-anchor="middle">20%</text>
  <path class="axis" d="M254.4 260L254.4 265"/>
  <text class="t2" x="254.4" y="280" text-anchor="middle">40%</text>
  <path class="axis" d="M349.6 260L349.6 265"/>
  <text class="t2" x="349.6" y="280" text-anchor="middle">60%</text>
  <path class="axis" d="M444.8 260L444.8 265"/>
  <text class="t2" x="444.8" y="280" text-anchor="middle">80%</text>
  <path class="axis" d="M540 260L540 265"/>
  <text class="t2" x="540" y="280" text-anchor="middle">100%</text>
  <path class="axis" d="M64 34V260H540"/>
  <text class="t2" x="302" y="300" text-anchor="middle">elements that take the branch (random positions)</text>
  <text class="t2" x="18" y="22">nanoseconds per element</text>
  <path class="s2" d="M64 228.4L68.8 224.8L73.5 221.4L87.8 211.9L111.6 196L159.2 162.2L206.8 124.4L254.4 81.3L302 58.2L349.6 83L397.2 126.9L444.8 151.2L492.4 207.3L516.2 221.1L530.5 233.5L535.2 240.3L540 241.9"/>
  <path class="s1" d="M64 228.5L540 228.5"/>
  <circle class="f3" cx="302" cy="234.5" r="5"/>
  <text class="t2" x="302" y="253.5" text-anchor="middle">same data, sorted: 0.34 ns</text>
  <text class="th" x="378.2" y="90.5">with a branch</text>
  <text class="th" x="548" y="232.5">conditional move</text>
</svg>
<figcaption>Measured: sum the elements below a threshold, 4 million random integers, with the compiler prevented from changing the branch (GCC 14, Ryzen 9 7950X3D). At 50% half the guesses are wrong. The extra 2.3 ns per element is therefore about 4.6 ns per wrong guess, more than 20 cycles. Sorting the same data makes the branch predictable and removes the cost, although every instruction executed is the same.</figcaption>
</figure>

### Removing a branch

If a branch is both hot and unpredictable, compute both outcomes and select one:

```cpp
#include <algorithm>

int clamp_branchy(int x, int hi) {
    if (x < 0)  return 0;
    if (x > hi) return hi;
    return x;
}

// Typically compiles to min/max or conditional moves
int clamp_branchless(int x, int hi) {
    return std::min(std::max(x, 0), hi);
}
```

The figure shows the price as well: the conditional move costs the same everywhere, and loses to a branch that is right more than about 97% of the time. It also adds a dependency, so the CPU can no longer run ahead on a guess. For a binary search over data in main memory, that can make the branchless version slower.

Other options: partition or sort the data once so that equal decisions are adjacent, replace a decision by a table lookup, or process both sides with SIMD and a mask. Compilers convert simple conditions to selects on their own, so read the assembly before drawing conclusions from a benchmark. `[[likely]]` and `[[unlikely]]` (C++20) do not steer the predictor. They tell the compiler which path to lay out in a straight line.

## Compiler and Build Optimizations

Build settings are often the cheapest gain available. In order of effort: a proper `-O2` or `-O3` build, a [target architecture](./platform-tuning.html#targeting-the-cpu) newer than 2003, [link-time optimization](./platform-tuning.html#link-time-optimization), and [profile-guided optimization](./platform-tuning.html#profile-guided-optimization), which helps large branchy programs most. A faster `malloc` belongs on the same list; see [general-purpose allocators](./memory-optimization.html#general-purpose-allocators).

## Multithreading

### Amdahl's and Gustafson's Laws

Let $s$ be the fraction of a job that must run serially. On $N$ cores the rest shrinks and the serial part does not:

$$
S_{\text{Amdahl}}(N) = \frac{1}{s + (1 - s)/N} \;\le\; \frac{1}{s}
$$

With 5% serial work, no machine is more than 20 times faster. Gustafson pointed out that people buy larger machines to solve larger problems. If the run time stays fixed and the parallel part grows with $N$, the speedup is

$$
S_{\text{Gustafson}}(N) = s + (1 - s)N .
$$

Both assume that cores do not disturb one another. In practice they exchange cache lines, locks and messages, and that cost grows with the number of *pairs*. Gunther's universal scalability law adds one term for it:

$$
S(N) = \frac{N}{1 + s(N - 1) + \kappa N (N - 1)}
$$

With $\kappa = 0$ this is Amdahl's law. With any $\kappa > 0$ the curve has a maximum at $N^{\ast} = \sqrt{(1 - s)/\kappa}$, and adding cores beyond it makes the program slower.

{% include lab.html id="amdahl" title="Three laws of scaling" caption="The orange curve starts on Amdahl's and then turns down. Move the core count past its peak and watch the coordination bar take over. Then set coordination to zero: orange joins blue, which flattens at one over the serial fraction. Click the chart to choose a core count." %}

To use it, time a program at 1, 2, 4, 8 and 16 threads and see which curve the points follow. Flattening means serial work or a saturated shared resource. A decline means coordination: contended locks, shared counters, false sharing.

### The shared resource nobody counts

<figure class="fig">
<svg viewBox="0 0 720 330" role="img" aria-label="Measured speedup against threads for an arithmetic loop and a loop that streams from main memory">
  <path class="grid" d="M64 270L540 270"/>
  <text class="t2" x="56" y="274" text-anchor="end">0x</text>
  <path class="grid" d="M64 211L540 211"/>
  <text class="t2" x="56" y="215" text-anchor="end">4x</text>
  <path class="grid" d="M64 152L540 152"/>
  <text class="t2" x="56" y="156" text-anchor="end">8x</text>
  <path class="grid" d="M64 93L540 93"/>
  <text class="t2" x="56" y="97" text-anchor="end">12x</text>
  <path class="grid" d="M64 34L540 34"/>
  <text class="t2" x="56" y="38" text-anchor="end">16x</text>
  <path class="axis" d="M93.8 270L93.8 275"/>
  <text class="t2" x="93.8" y="290" text-anchor="middle">1</text>
  <path class="axis" d="M183 270L183 275"/>
  <text class="t2" x="183" y="290" text-anchor="middle">4</text>
  <path class="axis" d="M302 270L302 275"/>
  <text class="t2" x="302" y="290" text-anchor="middle">8</text>
  <path class="axis" d="M421 270L421 275"/>
  <text class="t2" x="421" y="290" text-anchor="middle">12</text>
  <path class="axis" d="M540 270L540 275"/>
  <text class="t2" x="540" y="290" text-anchor="middle">16</text>
  <path class="axis" d="M64 34V270H540"/>
  <text class="t2" x="302" y="310" text-anchor="middle">threads, one per physical core</text>
  <text class="t2" x="18" y="22">speedup over one thread</text>
  <path class="edge dash" d="M64 270L540 34"/>
  <path class="s1" d="M93.8 255.2L123.5 240.7L153.2 226.1L183 211.6L242.5 181.8L302 153.2L421 97.3L540 39.7"/>
  <circle class="f1" cx="93.8" cy="255.2" r="3.8"/>
  <circle class="f1" cx="123.5" cy="240.7" r="3.8"/>
  <circle class="f1" cx="153.2" cy="226.1" r="3.8"/>
  <circle class="f1" cx="183" cy="211.6" r="3.8"/>
  <circle class="f1" cx="242.5" cy="181.8" r="3.8"/>
  <circle class="f1" cx="302" cy="153.2" r="3.8"/>
  <circle class="f1" cx="421" cy="97.3" r="3.8"/>
  <circle class="f1" cx="540" cy="39.7" r="3.8"/>
  <path class="s2" d="M93.8 255.2L123.5 251.2L153.2 250.9L183 251.2L242.5 252.3L302 251.5L421 250.7L540 249.4"/>
  <circle class="f2" cx="93.8" cy="255.2" r="3.8"/>
  <circle class="f2" cx="123.5" cy="251.2" r="3.8"/>
  <circle class="f2" cx="153.2" cy="250.9" r="3.8"/>
  <circle class="f2" cx="183" cy="251.2" r="3.8"/>
  <circle class="f2" cx="242.5" cy="252.3" r="3.8"/>
  <circle class="f2" cx="302" cy="251.5" r="3.8"/>
  <circle class="f2" cx="421" cy="250.7" r="3.8"/>
  <circle class="f2" cx="540" cy="249.4" r="3.8"/>
  <text class="th" x="548" y="45.9">arithmetic only</text>
  <text class="t2" x="548" y="63.9">15.6x at 16</text>
  <text class="th" x="548" y="249.3">sum of a 512 MB array</text>
  <text class="t2" x="548" y="267.4">1.4x at 16</text>
</svg>
<figcaption>Measured on a 16-core Ryzen 9 7950X3D (best of 120 runs, other programs active). Both loops are perfectly parallel. One core already consumes 37 GB/s of a memory system that delivers about 52 GB/s here, so more cores only share the same traffic. Amdahl's law does not predict this; a shared resource does.</figcaption>
</figure>

Before parallelizing a loop, estimate its memory traffic. If one core already uses a large part of the bandwidth, threads will not help until each element does more work per byte loaded: fuse passes, tile the loop, or shrink the data. The [roofline model](./gpu-optimization.html#the-roofline-model) turns this into arithmetic.

### Tasks, not threads

Creating a thread costs tens of microseconds. Use a pool with **work stealing**, in which idle workers take tasks from busy ones: oneTBB, Taskflow or OpenMP in C++, Rayon in Rust, `ForkJoinPool` in Java, the Task Parallel Library in .NET, or the job system of your engine.

```cpp
#include <algorithm>
#include <execution>
#include <vector>

struct Particle { float pos, vel; };

// par: split across threads. unseq: allow vectorization inside each part.
// With GCC this uses oneTBB: link with -ltbb.
void integrate(std::vector<Particle>& ps, float dt) {
    std::for_each(std::execution::par_unseq, ps.begin(), ps.end(),
                  [dt](Particle& p) { p.pos += p.vel * dt; });
}
```

Task size is the main parameter. Tasks of a microsecond spend much of their time being scheduled, and a few huge tasks leave cores idle at the end. Aim for tens of microseconds or more, and several tasks per core. On hybrid CPUs with fast and slow cores, equal static shares finish at different times, so dynamic scheduling is not optional.

Locks, atomics and memory ordering are covered in [Concurrency & Memory Models](../languages/concurrency.html).

### False Sharing

Cores exchange whole cache lines. If two threads write *different* variables on the same line, the line travels back and forth on every write.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 232" role="img" aria-label="Eight counters in one cache line against counters padded to a line each">
  <text class="th" x="20" y="20">Packed: one 64-byte line holds the counters of eight threads</text>
  <rect class="w2" x="20" y="32" width="84" height="38"/>
  <text class="t2" x="62" y="56" text-anchor="middle">thread 0</text>
  <rect class="w2" x="104" y="32" width="84" height="38"/>
  <text class="t2" x="146" y="56" text-anchor="middle">thread 1</text>
  <rect class="w2" x="188" y="32" width="84" height="38"/>
  <text class="t2" x="230" y="56" text-anchor="middle">thread 2</text>
  <rect class="w2" x="272" y="32" width="84" height="38"/>
  <text class="t2" x="314" y="56" text-anchor="middle">thread 3</text>
  <rect class="w2" x="356" y="32" width="84" height="38"/>
  <text class="t2" x="398" y="56" text-anchor="middle">thread 4</text>
  <rect class="w2" x="440" y="32" width="84" height="38"/>
  <text class="t2" x="482" y="56" text-anchor="middle">thread 5</text>
  <rect class="w2" x="524" y="32" width="84" height="38"/>
  <text class="t2" x="566" y="56" text-anchor="middle">thread 6</text>
  <rect class="w2" x="608" y="32" width="84" height="38"/>
  <text class="t2" x="650" y="56" text-anchor="middle">thread 7</text>
  <text class="t2" x="20" y="92">A write to any of them takes the whole line away from the other seven cores.</text>
  <text class="th" x="20" y="132">Padded: a line each</text>
  <rect class="box" x="20" y="144" width="332" height="38"/>
  <rect class="w1" x="20" y="144" width="41.5" height="38"/>
  <text class="t2" x="40.7" y="168" text-anchor="middle">t0</text>
  <text class="t2" x="206" y="168" text-anchor="middle">56 bytes unused</text>
  <rect class="box" x="360" y="144" width="332" height="38"/>
  <rect class="w1" x="360" y="144" width="41.5" height="38"/>
  <text class="t2" x="380.7" y="168" text-anchor="middle">t1</text>
  <text class="t2" x="546" y="168" text-anchor="middle">56 bytes unused</text>
  <text class="t2" x="20" y="206">Each core keeps its line in its own cache and never waits. The price is 56 bytes per counter.</text>
</svg>
<figcaption>False sharing to scale. In both layouts the threads touch different variables, so the source code looks innocent either way.</figcaption>
</figure>

```cpp
#include <atomic>

// Contended: all eight counters share one line
struct Counters { std::atomic<long> value[8]; };

// Fixed: one line each. 128 also covers Apple silicon (128-byte lines)
// and Intel's prefetcher, which fetches lines in pairs.
struct alignas(128) PaddedCounter { std::atomic<long> value{0}; };
PaddedCounter counters[8];
```

In [this measurement](../languages/concurrency.html#atomics), 16 threads with a line each were about 50 times faster than 16 threads sharing one counter, and packed counters were as slow as the shared one. On Linux, `perf c2c` lists the contended lines and the source lines that touch them. Better than padding is not to write shared memory in the loop at all: accumulate in a local variable and combine once at the end.

## See also

- [Memory Optimization](./memory-optimization.html): caches, layout and allocators, the usual next step
- [Concurrency & Memory Models](../languages/concurrency.html): correctness of the threads you add
- [Compilers & Runtimes](../languages/compilers-and-runtimes.html): what the optimizer does and what stops it
- [Diagnosing a Live System](../linux/diagnostics.html): the same questions asked of a whole machine
