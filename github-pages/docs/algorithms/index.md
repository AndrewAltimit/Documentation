---
layout: docs
title: "Algorithms & Data Structures"
description: "How to reason about the cost of a program: growth rates, amortised analysis, sorting, and why memory access decides so much in practice."
permalink: /docs/algorithms/
---

An algorithm is a procedure with a correctness argument and a cost. This page covers the cost: how to state it, how to compute it, and how far the statement can be trusted on real hardware. The pages after it apply the same reasoning to storage ([core data structures](data-structures.html)), to networks of relationships ([graphs and search](graphs-and-search.html)), to [designing new algorithms](design-techniques.html), and to [structures that trade exactness for space](probabilistic-structures.html).

## Growth rates

Running time depends on the machine, the compiler and the data. Asymptotic notation keeps the one part that survives a change of machine: how the cost grows with the input size $n$.

- $f(n) = O(g(n))$ is an upper bound: beyond some size, $f(n) \le c\,g(n)$ for a fixed constant $c$.
- $f(n) = \Omega(g(n))$ is the matching lower bound.
- $f(n) = \Theta(g(n))$ means both, so $f$ and $g$ grow at the same rate.

The letters say nothing about *which* input is meant. "Quicksort is $O(n \log n)$" is false for the worst case and true for the expected cost with random pivots. A complete claim names four things: the operation counted, what $n$ measures, the case (worst, expected, amortised), and the bound.

The differences are not subtle. At $10^9$ simple operations per second:

| $n$ | $n \log_2 n$ | $n^2$ | $n^3$ | $2^n$ |
|---:|---:|---:|---:|---:|
| 10 | 33 ns | 100 ns | 1 µs | 1 µs |
| 50 | 0.28 µs | 2.5 µs | 0.13 ms | 13 days |
| 1,000 | 10 µs | 1 ms | 1 s | |
| 100,000 | 1.7 ms | 10 s | 11.6 days | |
| 1,000,000 | 20 ms | 17 min | 32 years | |
| 1,000,000,000 | 30 s | 32 years | | |

Reading the table the other way is often more useful. It gives the largest input that fits a time budget, and so the complexity a problem will tolerate:

| Budget | $n \log_2 n$ | $n^2$ | $n^3$ | $2^n$ | $n!$ |
|---|---:|---:|---:|---:|---:|
| 1 second | 39.6 million | 31,622 | 1,000 | 29 | 12 |
| 1 hour | 98.6 billion | 1.9 million | 15,326 | 41 | 15 |

An hour is 3,600 times a second. It buys 60 times more input for a quadratic algorithm and twelve more items for an exponential one. Faster hardware does not rescue an exponential algorithm.

### Where the constant matters

Asymptotics describe what happens eventually. Below the crossover the "worse" algorithm can win, because it does less bookkeeping per step.

<figure class="fig">
<svg viewBox="0 0 700 330" role="img" aria-label="Log-log chart of measured time per item for insertion sort, merge sort and std::sort">
  <path class="grid" d="M60 223.2H560"/>
  <text class="t2" x="52" y="227.15" text-anchor="end">10</text>
  <path class="grid" d="M60 141.8H560"/>
  <text class="t2" x="52" y="145.817" text-anchor="end">100</text>
  <path class="grid" d="M60 60.5H560"/>
  <text class="t2" x="52" y="64.4838" text-anchor="end">1,000</text>
  <path class="grid" d="M60.0 36V280"/>
  <text class="t2" x="60" y="298" text-anchor="middle">4</text>
  <path class="grid" d="M153.8 36V280"/>
  <text class="t2" x="153.75" y="298" text-anchor="middle">32</text>
  <path class="grid" d="M247.5 36V280"/>
  <text class="t2" x="247.5" y="298" text-anchor="middle">256</text>
  <path class="grid" d="M372.5 36V280"/>
  <text class="t2" x="372.5" y="298" text-anchor="middle">4,096</text>
  <path class="grid" d="M497.5 36V280"/>
  <text class="t2" x="497.5" y="298" text-anchor="middle">65,536</text>
  <path class="axis" d="M60 36V280H560"/>
  <text class="t2" x="310" y="320" text-anchor="middle">items sorted, n (log scale)</text>
  <text class="t2" x="16" y="24">nanoseconds per item (log scale)</text>
  <path class="s2" d="M60.0 261.6L91.2 246.7L122.5 238.6L153.8 232.4L185.0 219.2L216.2 205.3L247.5 187.6L278.8 167.2L310.0 154.4L341.2 129.4L372.5 106.4L435.0 52.3"/>
  <path class="s1" d="M60.0 233.8L91.2 221.3L122.5 211.3L153.8 202.6L185.0 197.7L216.2 190.7L247.5 186.8L278.8 183.1L310.0 180.8L341.2 177.9L372.5 172.7L435.0 167.0L497.5 164.0L560.0 160.7"/>
  <path class="s3" d="M60.0 253.4L91.2 244.4L122.5 237.6L153.8 218.9L185.0 210.8L216.2 205.1L247.5 200.7L278.8 196.3L310.0 193.3L341.2 190.2L372.5 186.7L435.0 181.9L497.5 179.1L560.0 174.5"/>
  <text class="th" x="393" y="66.334" text-anchor="end">insertion sort, Θ(n²)</text>
  <text class="th" x="568" y="156.659">merge sort</text>
  <text class="th" x="568" y="186.529">std::sort</text>
</svg>
<figcaption>Measured time per item for sorting random 32-bit integers (GCC 14, -O2, same machine as below). Insertion sort is the fastest or near it up to about 32 items, crosses this plain merge sort between 256 and 512, and is 90 times slower at 65,536, off the top of this chart.</figcaption>
</figure>

This is why library sorts are hybrids: they divide with an $n \log n$ method and hand short ranges to insertion sort. The lesson goes both ways. If $n$ is known to stay below a few dozen, choose the simple method. If $n$ comes from users, the curve on the left of the chart is irrelevant.

## Sorting, run side by side

Four classic sorts below process the same array, one comparison each per step.

{% include lab.html id="sorting" title="Four sorts, one comparison at a time" caption="Start with random data, then try the other orders. Insertion sort is quadratic on random input but finishes almost at once on nearly sorted data. This quicksort always takes the last element as pivot, so sorted input, which looks easiest, is its worst case." %}

| Algorithm | Comparisons, typical | Worst case | Extra space | Stable | Notes |
|---|---|---|---|---|---|
| Insertion | $n^2/4$ | $n^2/2$ | $O(1)$ | yes | $O(n + d)$ for $d$ out-of-order pairs |
| Merge | $n \log_2 n$ | $n \log_2 n$ | $O(n)$ | yes | sequential access; suits disks and linked lists |
| Quick, random pivot | $1.39\, n \log_2 n$ | $n^2/2$ | $O(\log n)$ | no | in place, cache-friendly |
| Heap | $2 n \log_2 n$ | $2 n \log_2 n$ | $O(1)$ | no | guaranteed bound, scattered access |

(Leading terms only.) A **stable** sort keeps equal items in their original order, which is what lets you sort by date, then by customer, and find each customer's rows still in date order.

**No comparison sort can beat $n \log n$.** Each comparison has two outcomes, so $k$ comparisons distinguish at most $2^k$ cases. There are $n!$ possible orderings to tell apart, hence $k \ge \log_2 n! \approx n \log_2 n - 1.44\,n$. For 40 items that is at least 160 comparisons in the worst case; merge sort in the lab lands within a few percent of it.

The bound is about comparisons, so algorithms that look *inside* the keys escape it. Counting sort takes $O(n + k)$ for integer keys in a range of size $k$. LSD radix sort applies it digit by digit: a million 32-bit integers need four passes of 256 buckets, whatever their order.

In production, call the library. What it runs:

| Library | Algorithm |
|---|---|
| CPython `sorted`, `list.sort` | Timsort's run detection and galloping, with the Powersort merge policy since 3.11; stable |
| Java `Arrays.sort`, `Collections.sort` | dual-pivot quicksort for primitives, Timsort for objects |
| C++ `std::sort` | in the major implementations, introsort: quicksort that falls back to heapsort; not stable (`std::stable_sort` is) |
| Go `slices.Sort` | pattern-defeating quicksort; not stable |
| Rust `sort`, `sort_unstable` | driftsort (stable) and ipnsort (unstable) since 1.81 |

## Amortised analysis

Some operations are usually cheap and occasionally expensive. Appending to a dynamic array writes one slot, except when the array is full and everything must be copied to a larger block. Quoting the worst case, $O(n)$, is true and misleading. The **amortised** cost is the total over any sequence of operations divided by their number.

<figure class="fig">
<svg viewBox="0 0 700 262" role="img" aria-label="Bar chart of the cost of 32 successive appends with capacity doubling, with the running average">
  <path class="grid" d="M50 210H660"/>
  <text class="t2" x="42" y="214" text-anchor="end">0</text>
  <path class="grid" d="M50 170H660"/>
  <text class="t2" x="42" y="174" text-anchor="end">8</text>
  <path class="grid" d="M50 130H660"/>
  <text class="t2" x="42" y="134" text-anchor="end">16</text>
  <path class="grid" d="M50 90H660"/>
  <text class="t2" x="42" y="94" text-anchor="end">24</text>
  <path class="grid" d="M50 50H660"/>
  <text class="t2" x="42" y="54" text-anchor="end">32</text>
  <rect class="f1" x="54" y="205" width="15" height="5"/>
  <text class="t2" x="61.5" y="228" text-anchor="middle">1</text>
  <rect class="f1" x="73" y="205" width="15" height="5"/>
  <rect class="f2" x="73" y="200" width="15" height="5"/>
  <rect class="f1" x="92" y="205" width="15" height="5"/>
  <rect class="f2" x="92" y="195" width="15" height="10"/>
  <rect class="f1" x="111" y="205" width="15" height="5"/>
  <rect class="f1" x="130" y="205" width="15" height="5"/>
  <rect class="f2" x="130" y="185" width="15" height="20"/>
  <rect class="f1" x="149" y="205" width="15" height="5"/>
  <rect class="f1" x="168" y="205" width="15" height="5"/>
  <rect class="f1" x="187" y="205" width="15" height="5"/>
  <text class="t2" x="194.5" y="228" text-anchor="middle">8</text>
  <rect class="f1" x="206" y="205" width="15" height="5"/>
  <rect class="f2" x="206" y="165" width="15" height="40"/>
  <rect class="f1" x="225" y="205" width="15" height="5"/>
  <rect class="f1" x="244" y="205" width="15" height="5"/>
  <rect class="f1" x="263" y="205" width="15" height="5"/>
  <rect class="f1" x="282" y="205" width="15" height="5"/>
  <rect class="f1" x="301" y="205" width="15" height="5"/>
  <rect class="f1" x="320" y="205" width="15" height="5"/>
  <rect class="f1" x="339" y="205" width="15" height="5"/>
  <rect class="f1" x="358" y="205" width="15" height="5"/>
  <rect class="f2" x="358" y="125" width="15" height="80"/>
  <text class="t2" x="365.5" y="228" text-anchor="middle">17</text>
  <rect class="f1" x="377" y="205" width="15" height="5"/>
  <rect class="f1" x="396" y="205" width="15" height="5"/>
  <rect class="f1" x="415" y="205" width="15" height="5"/>
  <rect class="f1" x="434" y="205" width="15" height="5"/>
  <rect class="f1" x="453" y="205" width="15" height="5"/>
  <rect class="f1" x="472" y="205" width="15" height="5"/>
  <rect class="f1" x="491" y="205" width="15" height="5"/>
  <rect class="f1" x="510" y="205" width="15" height="5"/>
  <rect class="f1" x="529" y="205" width="15" height="5"/>
  <rect class="f1" x="548" y="205" width="15" height="5"/>
  <rect class="f1" x="567" y="205" width="15" height="5"/>
  <rect class="f1" x="586" y="205" width="15" height="5"/>
  <rect class="f1" x="605" y="205" width="15" height="5"/>
  <rect class="f1" x="624" y="205" width="15" height="5"/>
  <rect class="f1" x="643" y="205" width="15" height="5"/>
  <text class="t2" x="650.5" y="228" text-anchor="middle">32</text>
  <path class="axis" d="M50 40V210H660"/>
  <path class="s7" d="M61.5 205.0L80.5 202.5L99.5 200.0L118.5 201.2L137.5 198.0L156.5 199.2L175.5 200.0L194.5 200.6L213.5 196.7L232.5 197.5L251.5 198.2L270.5 198.8L289.5 199.2L308.5 199.6L327.5 200.0L346.5 200.3L365.5 195.9L384.5 196.4L403.5 196.8L422.5 197.2L441.5 197.6L460.5 198.0L479.5 198.3L498.5 198.5L517.5 198.8L536.5 199.0L555.5 199.3L574.5 199.5L593.5 199.7L612.5 199.8L631.5 200.0L650.5 200.2"/>
  <text class="t2" x="6" y="26">writes</text>
  <text class="t2" x="355" y="250" text-anchor="middle">append number</text>
  <text class="th" x="382" y="136">17th append copies 16 items</text>
  <text class="t2" x="382" y="183">running average, always below 3</text>
</svg>
<figcaption>Cost of 32 appends to an array that starts with room for one item and doubles when full. Blue is the write of the new item, orange the copying. Spikes double in height but also in spacing, so the running average (violet) never reaches 3.</figcaption>
</figure>

With doubling, $n$ appends copy at most $1 + 2 + 4 + \dots < 2n$ items, plus $n$ writes of the new items: under $3n$ in total, so each append costs $O(1)$ amortised. The growth must be *proportional*. Adding a fixed 1,000 slots each time copies $1000 + 2000 + 3000 + \dots$, about $n^2/2000$ items, and appending is linear again.

Two arguments prove such bounds without summing a series:

- **Accounting.** Charge each append 3 units. One pays for writing the item. Two are saved on it. When an array of capacity $m$ fills up, the $m/2$ items added since the last resize hold $m$ units, exactly the price of copying all $m$.
- **Potential.** Define stored work $\Phi = 2 \cdot \text{size} - \text{capacity}$. The amortised cost is the actual cost plus the change in $\Phi$. A resize spends the potential that cheap appends built up.

> **Amortised is not average-case.** An amortised bound holds for *every* sequence of operations and involves no probability. It says nothing about a single operation, though: one append in a million still stalls to copy a million items. A system with a deadline on each operation needs a structure that spreads the work, such as a hash table that resizes incrementally.
{: .key }

## The memory hierarchy

The standard cost model charges one unit for any memory access. Real machines charge between 1 and more than 100, depending on where the data is.

<figure class="fig">
<svg viewBox="0 0 700 330" role="img" aria-label="Log-log chart of measured load latency against working set size for random and sequential access">
  <path class="grid" d="M60 253.6H560"/>
  <text class="t2" x="52" y="257.561" text-anchor="end">1</text>
  <path class="grid" d="M60 165.7H560"/>
  <text class="t2" x="52" y="169.733" text-anchor="end">10</text>
  <path class="grid" d="M60 77.9H560"/>
  <text class="t2" x="52" y="81.9047" text-anchor="end">100</text>
  <path class="grid" d="M60.0 36V280"/>
  <text class="t2" x="60" y="298" text-anchor="middle">16 KB</text>
  <path class="grid" d="M185.0 36V280"/>
  <text class="t2" x="185" y="298" text-anchor="middle">256 KB</text>
  <path class="grid" d="M310.0 36V280"/>
  <text class="t2" x="310" y="298" text-anchor="middle">4 MB</text>
  <path class="grid" d="M435.0 36V280"/>
  <text class="t2" x="435" y="298" text-anchor="middle">64 MB</text>
  <path class="grid" d="M560.0 36V280"/>
  <text class="t2" x="560" y="298" text-anchor="middle">1 GB</text>
  <path class="axis" d="M60 36V280H560"/>
  <text class="t2" x="310" y="320" text-anchor="middle">memory touched (log scale)</text>
  <text class="t2" x="16" y="24">nanoseconds per load (log scale)</text>
  <path class="edge dash" d="M91.2 36V280"/>
  <text class="t2" x="97.25" y="50">L1: 32 KB</text>
  <path class="edge dash" d="M247.5 36V280"/>
  <text class="t2" x="253.5" y="50">L2: 1 MB</text>
  <path class="edge dash" d="M403.7 36V280"/>
  <text class="t2" x="409.75" y="50">L3: 32 MB</text>
  <path class="s1" d="M60.0 259.3L78.3 259.3L91.2 253.9L109.5 211.7L122.5 211.3L140.8 211.2L153.8 211.0L172.0 210.9L185.0 210.4L203.3 204.8L216.2 200.3L234.5 186.2L247.5 176.4L265.8 166.9L278.8 165.1L297.0 162.2L310.0 160.4L328.3 158.8L341.2 150.3L359.5 79.4L372.5 75.2L390.8 73.0L403.7 72.0L422.0 73.4L435.0 67.6L453.3 69.1L466.2 69.2L484.5 69.9L497.5 72.6L515.8 68.9L528.8 65.0L547.0 73.4L560.0 73.2"/>
  <path class="s2" d="M60.0 258.9L78.3 258.9L91.2 258.9L109.5 255.9L122.5 255.9L140.8 256.3L153.8 256.3L172.0 255.5L185.0 257.6L203.3 258.4L216.2 258.9L234.5 255.5L247.5 251.7L265.8 255.5L278.8 256.3L297.0 256.3L310.0 257.6L328.3 258.0L341.2 258.0L359.5 258.0L372.5 255.9L390.8 250.3L403.7 238.9L422.0 235.6L435.0 222.0L453.3 230.9L466.2 224.2L484.5 222.6L497.5 226.4L515.8 226.0L528.8 230.3L547.0 235.4L560.0 238.4"/>
  <text class="th" x="568" y="77.1889">random order</text>
  <text class="t2" x="568" y="95.1889">113 ns</text>
  <text class="th" x="568" y="242.35">in order</text>
  <text class="t2" x="568" y="260.35">1.5 ns</text>
</svg>
<figcaption>Measured on one core of a 2023 desktop processor (Ryzen 9 7950X3D; best of several runs, other programs active). Each load supplies the address of the next, so loads cannot overlap. In random order the cost climbs from 0.86 ns in the first-level cache to 113 ns in main memory. The last step comes well before the nominal 32 MB of L3, because that cache is shared with whatever else is running. In sequential order the hardware prefetches, and it never exceeds 2.3 ns.</figcaption>
</figure>

The unit of transfer is a **cache line**, 64 bytes on most current processors (128 on Apple silicon). This suggests a better model for large data: count *blocks* moved rather than operations. With $B$ items per block,

- scanning $n$ items costs $n/B$ transfers;
- following $n$ pointers to random places costs up to $n$;
- a search tree whose nodes fill a block needs $\log_B n$ transfers instead of $\log_2 n$.

The same model works one level down, with 4 KB or larger pages on a disk, which is why [databases use B+ trees](../technology/database-design/storage-internals.html#b-trees).

Three measurements from the machine used for the charts show the effect with the step count held constant:

| Same work, two layouts | Fast | Slow | Ratio |
|---|---:|---:|---:|
| Sum 10 million integers: array, or linked list with shuffled nodes | 0.11 ns per item | 109 ns per item | 1021 |
| Same list, nodes in memory order or shuffled | 8.8 ns per item | 109 ns per item | 12 |
| Sum a 4,096 x 4,096 matrix of floats: by rows, or by columns | 11 ms | 98 ms | 9 |

None of these pairs differs in $\Theta$. They differ in whether the next address is predictable, and whether its neighbours are useful.

## Estimating a cost in practice

1. **Find $n$ and its realistic maximum.** Is it rows per user (tens) or rows in total (a billion)?
2. **Count the innermost operation.** Nested loops multiply, consecutive phases add, and halving gives a logarithm. Look for hidden loops: `x in some_list` is a scan, and so is `s = s + t` on a long string.
3. **Put in numbers.** Around $10^8$ to $10^9$ simple operations per second when data stays in cache; around $10^7$ per second when every step is a cache miss that the next one waits for.
4. **Check memory.** An $n \times n$ table of 8-byte values for $n = 100{,}000$ is 80 GB, and rules a method out sooner than its running time does.
5. **Measure at two sizes.** Double $n$. If time doubles, the program is linear or close; if it quadruples, something quadratic is hiding in it.

A worked example. Find the duplicate entries in a list of a million email addresses.

- Compare every pair: $n^2/2 = 5 \times 10^{11}$ comparisons, more than eight minutes at $10^9$ per second and in practice much longer.
- Sort, then compare neighbours: about $2 \times 10^7$ comparisons. Strings are compared through pointers, so allow tens of nanoseconds each: under a second.
- Insert into a hash set and test before each insertion: $10^6$ operations at about 100 ns, or 0.1 s, at the price of holding the set in memory.

If the list does not fit in memory, sorting wins, because merge sort reads and writes sequentially. If a small error rate is acceptable, a [Bloom filter](probabilistic-structures.html) does it in about 10 bits per address.

## Where to go next

| You need to | Read |
|---|---|
| Store things and find them again; keep things in order; take the smallest | [Core data structures](data-structures.html) |
| Find routes, dependencies, clusters or cheapest connections | [Graphs and search](graphs-and-search.html) |
| Invent an algorithm: divide and conquer, greedy, dynamic programming | [Algorithm design techniques](design-techniques.html) |
| Count, deduplicate or sample a stream too large to store | [Probabilistic data structures](probabilistic-structures.html) |
| Know whether an efficient algorithm can exist at all | [Complexity theory](../advanced/complexity-theory/) |
| Settle for a provably good answer to a hard problem | [Approximation algorithms](../advanced/approximation-algorithms/) |

## See also

- [Compilers and runtimes](../languages/compilers-and-runtimes.html): what happens between the algorithm and the instructions.
- [Concurrency and memory models](../languages/concurrency.html): costs and guarantees when several threads share a structure.
- [Indexing and queries](../technology/database-design/indexing-and-queries.html): the same trade-offs inside a database planner.
