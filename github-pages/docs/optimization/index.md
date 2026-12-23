---
layout: docs
title: Performance Optimization
description: "How to find what limits a program and remove it: budgets, bottlenecks, measurement, and which guide to open next."
---

Performance work is finding the one thing that limits a program, changing it, and proving that the change helped. Most wasted effort goes into the wrong place: a function made ten times faster that was 2% of the time, or a loop tuned for arithmetic while it waits for memory. This page gives the method and the numbers for choosing the right place. The six guides cover the layers.

<figure class="fig fig--wide">
<svg viewBox="0 0 750 476" role="img" aria-label="Log-scale chart of typical durations from a cache hit to a transoceanic round trip, with frame budgets marked">
  <path class="grid" d="M196 30L196 430"/>
  <text class="t2" x="196" y="450" text-anchor="middle">1 ns</text>
  <path class="grid" d="M366 30L366 430"/>
  <text class="t2" x="366" y="450" text-anchor="middle">1 µs</text>
  <path class="grid" d="M536 30L536 430"/>
  <text class="t2" x="536" y="450" text-anchor="middle">1 ms</text>
  <path class="grid" d="M706 30L706 430"/>
  <text class="t2" x="706" y="450" text-anchor="end">1 s</text>
  <path class="axis" d="M196 430L706 430"/>
  <path class="edge dash" d="M605.2 30L605.2 430"/>
  <text class="t2" x="610.2" y="24" text-anchor="middle">one 60 Hz frame</text>
  <text x="186" y="54" text-anchor="end">L1 cache hit</text>
  <rect class="w1" x="193.4" y="42" width="9" height="17" rx="3"/>
  <text class="t2" x="209.5" y="55">0.9-1.3 ns</text>
  <text x="186" y="86.5" text-anchor="end">L2 cache hit</text>
  <rect class="w1" x="218.5" y="74.5" width="11.6" height="17" rx="3"/>
  <text class="t2" x="237.1" y="87.5">2.5-4 ns</text>
  <text x="186" y="119" text-anchor="end">Branch mispredict</text>
  <rect class="w1" x="223" y="107" width="17.1" height="17" rx="3"/>
  <text class="t2" x="247.1" y="120">3-6 ns</text>
  <text x="186" y="151.5" text-anchor="end">L3 cache hit</text>
  <rect class="w1" x="252.7" y="139.5" width="17.1" height="17" rx="3"/>
  <text class="t2" x="276.7" y="152.5">10-20 ns</text>
  <text x="186" y="184" text-anchor="end">malloc + free</text>
  <rect class="w1" x="269.7" y="172" width="39.6" height="17" rx="3"/>
  <text class="t2" x="316.3" y="185">20-100 ns</text>
  <text x="186" y="216.5" text-anchor="end">DRAM access</text>
  <rect class="w1" x="303.8" y="204.5" width="10" height="17" rx="3"/>
  <text class="t2" x="320.8" y="217.5">80-120 ns</text>
  <text x="186" y="249" text-anchor="end">Simple system call</text>
  <rect class="w2" x="309.3" y="237" width="56.7" height="17" rx="3"/>
  <text class="t2" x="373" y="250">100 ns - 1 µs</text>
  <text x="186" y="281.5" text-anchor="end">NVMe random read</text>
  <rect class="w3" x="462.3" y="269.5" width="17.1" height="17" rx="3"/>
  <text class="t2" x="486.3" y="282.5">50-100 µs</text>
  <text x="186" y="314" text-anchor="end">Datacenter round trip</text>
  <rect class="w4" x="462.3" y="302" width="56.7" height="17" rx="3"/>
  <text class="t2" x="525.9" y="315">50-500 µs</text>
  <text x="186" y="346.5" text-anchor="end">Hard disk seek</text>
  <rect class="w3" x="575.6" y="334.5" width="17.1" height="17" rx="3"/>
  <text class="t2" x="568.6" y="347.5" text-anchor="end">5-10 ms</text>
  <text x="186" y="379" text-anchor="end">Round trip, same continent</text>
  <rect class="w4" x="609.7" y="367" width="27" height="17" rx="3"/>
  <text class="t2" x="643.8" y="380">20-60 ms</text>
  <text x="186" y="411.5" text-anchor="end">Round trip across an ocean</text>
  <rect class="w4" x="640.6" y="399.5" width="25.8" height="17" rx="3"/>
  <text class="t2" x="673.4" y="412.5">70-200 ms</text>
  <text class="t2" x="451" y="470" text-anchor="middle">time for one operation (log scale)</text>
</svg>
<figcaption>Typical costs in December 2026, rounded. Each gridline is a factor of 1,000. A 60 Hz frame has room for about 170,000 cache misses in a row, some 200 disk reads one after another, and not even one round trip to another continent. A bottleneck usually sits in one of these rows, and work on another row does not move it.</figcaption>
</figure>

## Where to Start

| Symptom | Likely bottleneck | Start with |
|---------|-------------------|------------|
| Run time grows much faster than the input | Algorithm or data structure | [Algorithmic Optimization](algorithmic-optimization.html) |
| One core at 100%, or main-thread frame time over budget while the GPU idles | CPU | [CPU Profiling & Tuning](cpu-optimization.html) |
| Many instructions stalled, high cache-miss rate, rising resident memory, out-of-memory kills | Memory | [Memory Optimization](memory-optimization.html) |
| GPU busy for the whole frame; lowering the resolution helps | GPU fill rate, bandwidth or shaders | [GPU Optimization](gpu-optimization.html) |
| Low CPU use but high latency; threads blocked in system calls | Network or storage | [Network & I/O Optimization](network-io-optimization.html) |
| Latency climbs steeply with load, although nothing is at 100% | Queueing | [Utilization and queueing](network-io-optimization.html#utilization-and-queueing) |
| Fast at first and slow after minutes; good on one device and poor on another | Heat or hardware variance | [Platform-Specific Tuning](platform-tuning.html) |
| Mostly smooth with periodic hitches | Garbage collection, shader compilation, streaming, locks | A frame-timeline profiler, then the matching guide |

On a server you have just logged into, [Diagnosing a Live System](../linux/diagnostics.html) is the faster entry point: it covers the first minute and the USE method.

## Budgets

"Faster" is not a target. A target is a number that ends the work when it is reached. For interactive software it is the frame time, $1000 / \text{FPS}$ milliseconds:

| Target | Frame budget | Typical context |
|-------:|-------------:|-----------------|
| 30 FPS | 33.3 ms | Battery-saver and cinematic modes |
| 60 FPS | 16.7 ms | Action games, smooth UI |
| 90 FPS | 11.1 ms | Common baseline for VR headsets |
| 120 FPS | 8.3 ms | High-refresh displays, console performance modes |
| 240 FPS | 4.2 ms | Competitive games |

Divide the budget among subsystems, for example 4 ms for simulation, 2 ms for animation and 3 ms for render submission, and give each part an owner. The CPU and GPU work on different frames at the same time, so each has the whole budget to itself, and the slower of the two sets the frame rate.

A service states the same thing as a latency objective ("99% of requests under 200 ms"), a throughput target and a cost per request.

### Averages lie

<figure class="fig">
<svg viewBox="0 0 720 300" role="img" aria-label="Frame times of two builds: a steady one near 15 milliseconds and one near 11 milliseconds with four spikes of 50">
  <path class="grid" d="M54 135L560 135"/>
  <text class="t2" x="46" y="139" text-anchor="end">0</text>
  <path class="grid" d="M54 91.8L560 91.8"/>
  <text class="t2" x="46" y="95.8" text-anchor="end">25</text>
  <path class="grid" d="M54 48.6L560 48.6"/>
  <text class="t2" x="46" y="52.6" text-anchor="end">50</text>
  <rect class="f1" x="54.6" y="108.7" width="3" height="26.3"/>
  <rect class="f1" x="58.8" y="108.1" width="3" height="26.9"/>
  <rect class="f1" x="63" y="108.9" width="3" height="26.1"/>
  <rect class="f1" x="67.2" y="109.4" width="3" height="25.6"/>
  <rect class="f1" x="71.5" y="108.4" width="3" height="26.6"/>
  <rect class="f1" x="75.7" y="108.2" width="3" height="26.8"/>
  <rect class="f1" x="79.9" y="109.2" width="3" height="25.8"/>
  <rect class="f1" x="84.1" y="109.2" width="3" height="25.8"/>
  <rect class="f1" x="88.3" y="108.2" width="3" height="26.8"/>
  <rect class="f1" x="92.5" y="108.5" width="3" height="26.5"/>
  <rect class="f1" x="96.8" y="109.4" width="3" height="25.6"/>
  <rect class="f1" x="101" y="108.8" width="3" height="26.2"/>
  <rect class="f1" x="105.2" y="108.1" width="3" height="26.9"/>
  <rect class="f1" x="109.4" y="108.8" width="3" height="26.2"/>
  <rect class="f1" x="113.6" y="109.4" width="3" height="25.6"/>
  <rect class="f1" x="117.8" y="108.5" width="3" height="26.5"/>
  <rect class="f1" x="122.1" y="108.1" width="3" height="26.9"/>
  <rect class="f1" x="126.3" y="109.2" width="3" height="25.8"/>
  <rect class="f1" x="130.5" y="109.2" width="3" height="25.8"/>
  <rect class="f1" x="134.7" y="108.2" width="3" height="26.8"/>
  <rect class="f1" x="138.9" y="108.4" width="3" height="26.6"/>
  <rect class="f1" x="143.2" y="109.4" width="3" height="25.6"/>
  <rect class="f1" x="147.4" y="108.9" width="3" height="26.1"/>
  <rect class="f1" x="151.6" y="108.1" width="3" height="26.9"/>
  <rect class="f1" x="155.8" y="108.7" width="3" height="26.3"/>
  <rect class="f1" x="160" y="109.4" width="3" height="25.6"/>
  <rect class="f1" x="164.2" y="108.6" width="3" height="26.4"/>
  <rect class="f1" x="168.5" y="108.1" width="3" height="26.9"/>
  <rect class="f1" x="172.7" y="109.1" width="3" height="25.9"/>
  <rect class="f1" x="176.9" y="109.3" width="3" height="25.7"/>
  <rect class="f1" x="181.1" y="108.3" width="3" height="26.7"/>
  <rect class="f1" x="185.3" y="108.3" width="3" height="26.7"/>
  <rect class="f1" x="189.5" y="109.3" width="3" height="25.7"/>
  <rect class="f1" x="193.8" y="109" width="3" height="26"/>
  <rect class="f1" x="198" y="108.1" width="3" height="26.9"/>
  <rect class="f1" x="202.2" y="108.6" width="3" height="26.4"/>
  <rect class="f1" x="206.4" y="109.4" width="3" height="25.6"/>
  <rect class="f1" x="210.6" y="108.7" width="3" height="26.3"/>
  <rect class="f1" x="214.8" y="108.1" width="3" height="26.9"/>
  <rect class="f1" x="219.1" y="109" width="3" height="26"/>
  <rect class="f1" x="223.3" y="109.4" width="3" height="25.6"/>
  <rect class="f1" x="227.5" y="108.4" width="3" height="26.6"/>
  <rect class="f1" x="231.7" y="108.2" width="3" height="26.8"/>
  <rect class="f1" x="235.9" y="109.3" width="3" height="25.7"/>
  <rect class="f1" x="240.1" y="109.1" width="3" height="25.9"/>
  <rect class="f1" x="244.3" y="108.1" width="3" height="26.9"/>
  <rect class="f1" x="248.6" y="108.5" width="3" height="26.5"/>
  <rect class="f1" x="252.8" y="109.4" width="3" height="25.6"/>
  <rect class="f1" x="257" y="108.8" width="3" height="26.2"/>
  <rect class="f1" x="261.2" y="108.1" width="3" height="26.9"/>
  <rect class="f1" x="265.4" y="108.9" width="3" height="26.1"/>
  <rect class="f1" x="269.6" y="109.4" width="3" height="25.6"/>
  <rect class="f1" x="273.9" y="108.5" width="3" height="26.5"/>
  <rect class="f1" x="278.1" y="108.2" width="3" height="26.8"/>
  <rect class="f1" x="282.3" y="109.2" width="3" height="25.8"/>
  <rect class="f1" x="286.5" y="109.2" width="3" height="25.8"/>
  <rect class="f1" x="290.7" y="108.2" width="3" height="26.8"/>
  <rect class="f1" x="295" y="108.4" width="3" height="26.6"/>
  <rect class="f1" x="299.2" y="109.4" width="3" height="25.6"/>
  <rect class="f1" x="303.4" y="108.9" width="3" height="26.1"/>
  <rect class="f1" x="307.6" y="108.1" width="3" height="26.9"/>
  <rect class="f1" x="311.8" y="108.8" width="3" height="26.2"/>
  <rect class="f1" x="316" y="109.4" width="3" height="25.6"/>
  <rect class="f1" x="320.3" y="108.6" width="3" height="26.4"/>
  <rect class="f1" x="324.5" y="108.1" width="3" height="26.9"/>
  <rect class="f1" x="328.7" y="109.1" width="3" height="25.9"/>
  <rect class="f1" x="332.9" y="109.3" width="3" height="25.7"/>
  <rect class="f1" x="337.1" y="108.2" width="3" height="26.8"/>
  <rect class="f1" x="341.3" y="108.3" width="3" height="26.7"/>
  <rect class="f1" x="345.6" y="109.3" width="3" height="25.7"/>
  <rect class="f1" x="349.8" y="109" width="3" height="26"/>
  <rect class="f1" x="354" y="108.1" width="3" height="26.9"/>
  <rect class="f1" x="358.2" y="108.7" width="3" height="26.3"/>
  <rect class="f1" x="362.4" y="109.4" width="3" height="25.6"/>
  <rect class="f1" x="366.6" y="108.7" width="3" height="26.3"/>
  <rect class="f1" x="370.9" y="108.1" width="3" height="26.9"/>
  <rect class="f1" x="375.1" y="109" width="3" height="26"/>
  <rect class="f1" x="379.3" y="109.3" width="3" height="25.7"/>
  <rect class="f1" x="383.5" y="108.3" width="3" height="26.7"/>
  <rect class="f1" x="387.7" y="108.3" width="3" height="26.7"/>
  <rect class="f1" x="391.9" y="109.3" width="3" height="25.7"/>
  <rect class="f1" x="396.2" y="109.1" width="3" height="25.9"/>
  <rect class="f1" x="400.4" y="108.1" width="3" height="26.9"/>
  <rect class="f1" x="404.6" y="108.6" width="3" height="26.4"/>
  <rect class="f1" x="408.8" y="109.4" width="3" height="25.6"/>
  <rect class="f1" x="413" y="108.8" width="3" height="26.2"/>
  <rect class="f1" x="417.2" y="108.1" width="3" height="26.9"/>
  <rect class="f1" x="421.4" y="108.9" width="3" height="26.1"/>
  <rect class="f1" x="425.7" y="109.4" width="3" height="25.6"/>
  <rect class="f1" x="429.9" y="108.4" width="3" height="26.6"/>
  <rect class="f1" x="434.1" y="108.2" width="3" height="26.8"/>
  <rect class="f1" x="438.3" y="109.2" width="3" height="25.8"/>
  <rect class="f1" x="442.5" y="109.2" width="3" height="25.8"/>
  <rect class="f1" x="446.8" y="108.2" width="3" height="26.8"/>
  <rect class="f1" x="451" y="108.5" width="3" height="26.5"/>
  <rect class="f1" x="455.2" y="109.4" width="3" height="25.6"/>
  <rect class="f1" x="459.4" y="108.9" width="3" height="26.1"/>
  <rect class="f1" x="463.6" y="108.1" width="3" height="26.9"/>
  <rect class="f1" x="467.8" y="108.8" width="3" height="26.2"/>
  <rect class="f1" x="472.1" y="109.4" width="3" height="25.6"/>
  <rect class="f1" x="476.3" y="108.5" width="3" height="26.5"/>
  <rect class="f1" x="480.5" y="108.1" width="3" height="26.9"/>
  <rect class="f1" x="484.7" y="109.1" width="3" height="25.9"/>
  <rect class="f1" x="488.9" y="109.3" width="3" height="25.7"/>
  <rect class="f1" x="493.1" y="108.2" width="3" height="26.8"/>
  <rect class="f1" x="497.4" y="108.4" width="3" height="26.6"/>
  <rect class="f1" x="501.6" y="109.4" width="3" height="25.6"/>
  <rect class="f1" x="505.8" y="109" width="3" height="26"/>
  <rect class="f1" x="510" y="108.1" width="3" height="26.9"/>
  <rect class="f1" x="514.2" y="108.7" width="3" height="26.3"/>
  <rect class="f1" x="518.4" y="109.4" width="3" height="25.6"/>
  <rect class="f1" x="522.6" y="108.6" width="3" height="26.4"/>
  <rect class="f1" x="526.9" y="108.1" width="3" height="26.9"/>
  <rect class="f1" x="531.1" y="109.1" width="3" height="25.9"/>
  <rect class="f1" x="535.3" y="109.3" width="3" height="25.7"/>
  <rect class="f1" x="539.5" y="108.3" width="3" height="26.7"/>
  <rect class="f1" x="543.7" y="108.3" width="3" height="26.7"/>
  <rect class="f1" x="547.9" y="109.3" width="3" height="25.7"/>
  <rect class="f1" x="552.2" y="109.1" width="3" height="25.9"/>
  <rect class="f1" x="556.4" y="108.1" width="3" height="26.9"/>
  <path class="edge dash" d="M54 106.2L560 106.2"/>
  <path class="axis" d="M54 135L560 135"/>
  <text class="th" x="572" y="58">Build A</text>
  <text class="t2" x="572" y="80">mean 15.2 ms</text>
  <text class="t2" x="572" y="98">= 66 FPS average</text>
  <text class="t2" x="572" y="116">p99 15.6 ms</text>
  <path class="grid" d="M54 265L560 265"/>
  <text class="t2" x="46" y="269" text-anchor="end">0</text>
  <path class="grid" d="M54 221.8L560 221.8"/>
  <text class="t2" x="46" y="225.8" text-anchor="end">25</text>
  <path class="grid" d="M54 178.6L560 178.6"/>
  <text class="t2" x="46" y="182.6" text-anchor="end">50</text>
  <rect class="f2" x="54.6" y="246.3" width="3" height="18.7"/>
  <rect class="f2" x="58.8" y="245.5" width="3" height="19.5"/>
  <rect class="f2" x="63" y="245.9" width="3" height="19.1"/>
  <rect class="f2" x="67.2" y="246.9" width="3" height="18.1"/>
  <rect class="f2" x="71.5" y="247.1" width="3" height="17.9"/>
  <rect class="f2" x="75.7" y="246.2" width="3" height="18.8"/>
  <rect class="f2" x="79.9" y="245.5" width="3" height="19.5"/>
  <rect class="f2" x="84.1" y="246.1" width="3" height="18.9"/>
  <rect class="f2" x="88.3" y="247.1" width="3" height="17.9"/>
  <rect class="f2" x="92.5" y="247" width="3" height="18"/>
  <rect class="f2" x="96.8" y="246" width="3" height="19"/>
  <rect class="f2" x="101" y="245.5" width="3" height="19.5"/>
  <rect class="f2" x="105.2" y="246.3" width="3" height="18.7"/>
  <rect class="f2" x="109.4" y="247.1" width="3" height="17.9"/>
  <rect class="f2" x="113.6" y="246.9" width="3" height="18.1"/>
  <rect class="f2" x="117.8" y="245.8" width="3" height="19.2"/>
  <rect class="f2" x="122.1" y="245.5" width="3" height="19.5"/>
  <rect class="f2" x="126.3" y="246.4" width="3" height="18.6"/>
  <rect class="f2" x="130.5" y="247.2" width="3" height="17.8"/>
  <rect class="f2" x="134.7" y="246.7" width="3" height="18.3"/>
  <rect class="f2" x="138.9" y="245.7" width="3" height="19.3"/>
  <rect class="f2" x="143.2" y="245.6" width="3" height="19.4"/>
  <rect class="f2" x="147.4" y="178.6" width="3" height="86.4"/>
  <rect class="f2" x="151.6" y="247.2" width="3" height="17.8"/>
  <rect class="f2" x="155.8" y="246.5" width="3" height="18.5"/>
  <rect class="f2" x="160" y="245.6" width="3" height="19.4"/>
  <rect class="f2" x="164.2" y="245.8" width="3" height="19.2"/>
  <rect class="f2" x="168.5" y="246.8" width="3" height="18.2"/>
  <rect class="f2" x="172.7" y="247.2" width="3" height="17.8"/>
  <rect class="f2" x="176.9" y="246.3" width="3" height="18.7"/>
  <rect class="f2" x="181.1" y="245.5" width="3" height="19.5"/>
  <rect class="f2" x="185.3" y="245.9" width="3" height="19.1"/>
  <rect class="f2" x="189.5" y="246.9" width="3" height="18.1"/>
  <rect class="f2" x="193.8" y="247.1" width="3" height="17.9"/>
  <rect class="f2" x="198" y="246.2" width="3" height="18.8"/>
  <rect class="f2" x="202.2" y="245.5" width="3" height="19.5"/>
  <rect class="f2" x="206.4" y="246.1" width="3" height="18.9"/>
  <rect class="f2" x="210.6" y="247.1" width="3" height="17.9"/>
  <rect class="f2" x="214.8" y="247" width="3" height="18"/>
  <rect class="f2" x="219.1" y="246" width="3" height="19"/>
  <rect class="f2" x="223.3" y="245.5" width="3" height="19.5"/>
  <rect class="f2" x="227.5" y="246.3" width="3" height="18.7"/>
  <rect class="f2" x="231.7" y="247.1" width="3" height="17.9"/>
  <rect class="f2" x="235.9" y="246.9" width="3" height="18.1"/>
  <rect class="f2" x="240.1" y="245.8" width="3" height="19.2"/>
  <rect class="f2" x="244.3" y="245.5" width="3" height="19.5"/>
  <rect class="f2" x="248.6" y="246.4" width="3" height="18.6"/>
  <rect class="f2" x="252.8" y="247.2" width="3" height="17.8"/>
  <rect class="f2" x="257" y="246.7" width="3" height="18.3"/>
  <rect class="f2" x="261.2" y="245.7" width="3" height="19.3"/>
  <rect class="f2" x="265.4" y="245.6" width="3" height="19.4"/>
  <rect class="f2" x="269.6" y="178.6" width="3" height="86.4"/>
  <rect class="f2" x="273.9" y="247.2" width="3" height="17.8"/>
  <rect class="f2" x="278.1" y="246.5" width="3" height="18.5"/>
  <rect class="f2" x="282.3" y="245.6" width="3" height="19.4"/>
  <rect class="f2" x="286.5" y="245.8" width="3" height="19.2"/>
  <rect class="f2" x="290.7" y="246.8" width="3" height="18.2"/>
  <rect class="f2" x="295" y="247.2" width="3" height="17.8"/>
  <rect class="f2" x="299.2" y="246.3" width="3" height="18.7"/>
  <rect class="f2" x="303.4" y="245.5" width="3" height="19.5"/>
  <rect class="f2" x="307.6" y="245.9" width="3" height="19.1"/>
  <rect class="f2" x="311.8" y="246.9" width="3" height="18.1"/>
  <rect class="f2" x="316" y="247.1" width="3" height="17.9"/>
  <rect class="f2" x="320.3" y="246.2" width="3" height="18.8"/>
  <rect class="f2" x="324.5" y="245.5" width="3" height="19.5"/>
  <rect class="f2" x="328.7" y="246.1" width="3" height="18.9"/>
  <rect class="f2" x="332.9" y="247.1" width="3" height="17.9"/>
  <rect class="f2" x="337.1" y="247" width="3" height="18"/>
  <rect class="f2" x="341.3" y="246" width="3" height="19"/>
  <rect class="f2" x="345.6" y="245.5" width="3" height="19.5"/>
  <rect class="f2" x="349.8" y="246.3" width="3" height="18.7"/>
  <rect class="f2" x="354" y="247.1" width="3" height="17.9"/>
  <rect class="f2" x="358.2" y="246.9" width="3" height="18.1"/>
  <rect class="f2" x="362.4" y="245.8" width="3" height="19.2"/>
  <rect class="f2" x="366.6" y="245.5" width="3" height="19.5"/>
  <rect class="f2" x="370.9" y="246.4" width="3" height="18.6"/>
  <rect class="f2" x="375.1" y="247.2" width="3" height="17.8"/>
  <rect class="f2" x="379.3" y="246.7" width="3" height="18.3"/>
  <rect class="f2" x="383.5" y="245.7" width="3" height="19.3"/>
  <rect class="f2" x="387.7" y="245.6" width="3" height="19.4"/>
  <rect class="f2" x="391.9" y="246.6" width="3" height="18.4"/>
  <rect class="f2" x="396.2" y="247.2" width="3" height="17.8"/>
  <rect class="f2" x="400.4" y="246.5" width="3" height="18.5"/>
  <rect class="f2" x="404.6" y="245.6" width="3" height="19.4"/>
  <rect class="f2" x="408.8" y="245.8" width="3" height="19.2"/>
  <rect class="f2" x="413" y="246.8" width="3" height="18.2"/>
  <rect class="f2" x="417.2" y="247.2" width="3" height="17.8"/>
  <rect class="f2" x="421.4" y="178.6" width="3" height="86.4"/>
  <rect class="f2" x="425.7" y="245.5" width="3" height="19.5"/>
  <rect class="f2" x="429.9" y="245.9" width="3" height="19.1"/>
  <rect class="f2" x="434.1" y="246.9" width="3" height="18.1"/>
  <rect class="f2" x="438.3" y="247.1" width="3" height="17.9"/>
  <rect class="f2" x="442.5" y="246.2" width="3" height="18.8"/>
  <rect class="f2" x="446.8" y="245.5" width="3" height="19.5"/>
  <rect class="f2" x="451" y="246.1" width="3" height="18.9"/>
  <rect class="f2" x="455.2" y="247.1" width="3" height="17.9"/>
  <rect class="f2" x="459.4" y="247" width="3" height="18"/>
  <rect class="f2" x="463.6" y="246" width="3" height="19"/>
  <rect class="f2" x="467.8" y="245.5" width="3" height="19.5"/>
  <rect class="f2" x="472.1" y="246.3" width="3" height="18.7"/>
  <rect class="f2" x="476.3" y="247.1" width="3" height="17.9"/>
  <rect class="f2" x="480.5" y="246.9" width="3" height="18.1"/>
  <rect class="f2" x="484.7" y="245.8" width="3" height="19.2"/>
  <rect class="f2" x="488.9" y="245.5" width="3" height="19.5"/>
  <rect class="f2" x="493.1" y="246.4" width="3" height="18.6"/>
  <rect class="f2" x="497.4" y="247.2" width="3" height="17.8"/>
  <rect class="f2" x="501.6" y="246.7" width="3" height="18.3"/>
  <rect class="f2" x="505.8" y="245.7" width="3" height="19.3"/>
  <rect class="f2" x="510" y="245.6" width="3" height="19.4"/>
  <rect class="f2" x="514.2" y="246.6" width="3" height="18.4"/>
  <rect class="f2" x="518.4" y="178.6" width="3" height="86.4"/>
  <rect class="f2" x="522.6" y="246.5" width="3" height="18.5"/>
  <rect class="f2" x="526.9" y="245.6" width="3" height="19.4"/>
  <rect class="f2" x="531.1" y="245.8" width="3" height="19.2"/>
  <rect class="f2" x="535.3" y="246.8" width="3" height="18.2"/>
  <rect class="f2" x="539.5" y="247.2" width="3" height="17.8"/>
  <rect class="f2" x="543.7" y="246.3" width="3" height="18.7"/>
  <rect class="f2" x="547.9" y="245.5" width="3" height="19.5"/>
  <rect class="f2" x="552.2" y="245.9" width="3" height="19.1"/>
  <rect class="f2" x="556.4" y="246.9" width="3" height="18.1"/>
  <path class="edge dash" d="M54 236.2L560 236.2"/>
  <path class="axis" d="M54 265L560 265"/>
  <text class="th" x="572" y="188">Build B</text>
  <text class="t2" x="572" y="210">mean 12.1 ms</text>
  <text class="t2" x="572" y="228">= 83 FPS average</text>
  <text class="t2" x="572" y="246">p99 50.0 ms</text>
  <text class="t2" x="54" y="22">milliseconds per frame; dashed line: 16.7 ms budget</text>
  <text class="t2" x="307" y="288" text-anchor="middle">120 consecutive frames</text>
</svg>
<figcaption>Two synthetic traces. Build B wins on average FPS (83 against 66) and is the worse game: it stutters four times in under two seconds. The mean hides this; the 99th percentile states it.</figcaption>
</figure>

Set targets on percentiles (p95, p99, or the "1% lows" of game benchmarks). Percentiles matter even more when work fans out: a page that waits for 100 backend calls is as slow as the slowest of them, so [most pages see somebody's p99](network-io-optimization.html#tail-latency).

### How much can a fix buy?

If a part takes a fraction $p$ of the time and becomes $s$ times faster, the whole becomes

$$S = \frac{1}{(1 - p) + p/s}$$

times faster. This is **Amdahl's law**, and it is worth doing in your head before starting:

| Share of time $p$ | Part made 2x faster | Part made 10x faster | Part removed |
|---:|---:|---:|---:|
| 5% | 1.03x | 1.05x | 1.05x |
| 25% | 1.14x | 1.29x | 1.33x |
| 50% | 1.33x | 1.82x | 2x |
| 90% | 1.82x | 5.3x | 10x |

A modest gain on half the time beats a miracle on a twentieth of it. The same formula limits parallel programs; the [CPU guide](cpu-optimization.html#amdahls-and-gustafsons-laws) has an interactive version.

## The Optimization Loop

```mermaid
flowchart TD
    A["Set a target"] --> B["Measure<br/>realistic workload, optimized build"]
    B --> C["Name the bottleneck"]
    C --> D["Change one thing"]
    D --> E["Measure again<br/>same workload, several runs"]
    E -->|"no gain"| R["Revert"] --> C
    E -->|"target not met"| B
    E -->|"target met"| F["Stop, and add a<br/>regression test"]
```

Removing one bottleneck exposes the next, so the profile must be taken again after every success. "Revert" is part of the loop: a change that did not measurably help is complexity with no return.

What makes a measurement trustworthy:

- **Profile optimized builds**, with debug symbols. An unoptimized build has different hot spots.
- **Repeat, and report the spread.** Clock boosting, temperature and other processes can move a result by more than the effect you are testing. Use medians over many runs and compare distributions. The minimum is useful for a small deterministic loop on a noisy machine, because noise only ever adds time.
- **Measure the bad cases**: the densest scene, the largest customer, cold caches after a restart.
- **Guard against the load generator.** A test client that waits for each reply before sending the next request slows down along with the server and never records the queue that real users would see. This error is called *coordinated omission*; use a generator that sends on a fixed schedule.
- **Automate the check.** Run benchmarks in CI on fixed hardware, and use continuous profiling in production (Grafana Pyroscope, Parca, the profilers of the large cloud and monitoring vendors) for what synthetic benchmarks miss.

## Profiling Tools

Each guide explains how to read the output of its tools. This table is for finding the right one.

| Question | Tools |
|----------|-------|
| Which functions use the CPU? | `perf` and `samply` (Linux), Instruments (Apple), Visual Studio Profiler and Windows Performance Analyzer, Superluminal (Windows and consoles, Linux in beta) |
| Why is this code slow on this core? | Intel VTune, AMD uProf, `perf stat` with top-down metrics |
| What happened in this one slow frame? | Tracy, Perfetto, Unreal Insights, Unity Profiler |
| What is the GPU doing? | Nsight Graphics, Nsight Systems and Nsight Compute (NVIDIA), Radeon GPU Profiler, PIX (Windows, Xbox), Xcode's Metal tools, Android Performance Analyzer, RenderDoc for inspection |
| Who allocates memory, and who leaks it? | heaptrack, Valgrind Massif and DHAT, Instruments, Visual Studio, AddressSanitizer with LeakSanitizer |
| Where does a request wait? | `bpftrace` and the BCC tools, `perf trace`, [distributed tracing](../observability/tracing.html) |
| What can the device or link deliver? | `fio` (storage), `iperf3` (network), STREAM or Intel MLC (memory) |
| Is this small function faster? | Google Benchmark, Criterion (Rust), BenchmarkDotNet, JMH |

A platform profiler says which *function* is slow. An engine or application profiler says which *feature* asked for the work. You usually need both answers.

## See also

- [Algorithms & Data Structures](../algorithms/): growth rates and the cost models behind the first guide
- [Performance, QoS & Security](../technology/networking/performance-and-security.html): queueing theory applied to networks
- [Observability](../observability/): metrics, logs and traces for performance in production
- [Model optimization for generative AI](../ai-ml/optimization-guide.html): the same method applied to inference
