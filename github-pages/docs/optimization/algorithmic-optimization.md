---
layout: docs
title: "Optimization: Algorithmic Optimization"
description: "Finding and removing excess work: nested searches, spatial partitioning, caching, and the latency spikes hidden inside good averages."
permalink: /docs/optimization/algorithmic-optimization.html
---

The cheapest operation is the one that is not executed. This page is about finding excess work in real programs: searches inside loops, all-pairs tests, repeated computation, and full scans that only need the top few results. The theory of growth rates and the structures themselves are in [Algorithms & Data Structures](../algorithms/). Once the amount of work is right, [CPU](./cpu-optimization.html) and [memory](./memory-optimization.html) tuning make each step cheaper.

## Complexity Analysis in Practice

At $10^9$ simple operations per second, a million items cost about 20 ms with an $n \log_2 n$ method and 17 minutes with an $n^2$ method. Making the quadratic version twice as fast still leaves it 25,000 times behind. That is why the algorithm comes first.

### Worked example: a search inside a loop

The most common accidental quadratic is "for each item, search a list for its match":

```cpp
// O(n * m): for each event, linearly search for its handler
for (const Event& e : events) {
    for (Handler& h : handlers) {
        if (h.id == e.target_id) { h.process(e); break; }
    }
}
```

Build an index once, and the pass becomes $O(n + m)$ on average:

```cpp
// O(n + m): index handlers by id once, then look up directly
std::unordered_map<Id, Handler*> by_id;
by_id.reserve(handlers.size());            // avoid rehashing while building
for (Handler& h : handlers) by_id.emplace(h.id, &h);

for (const Event& e : events) {
    if (auto it = by_id.find(e.target_id); it != by_id.end())
        it->second->process(e);
}
```

<figure class="fig">
<svg viewBox="0 0 720 340" role="img" aria-label="Log-log chart of measured time to match n events to n handlers by nested search and by building a hash index">
  <path class="grid" d="M64 280L560 280"/>
  <text class="t2" x="56" y="284" text-anchor="end">1 µs</text>
  <path class="grid" d="M64 166.1L560 166.1"/>
  <text class="t2" x="56" y="170.1" text-anchor="end">1 ms</text>
  <path class="grid" d="M64 52.1L560 52.1"/>
  <text class="t2" x="56" y="56.1" text-anchor="end">1 s</text>
  <path class="axis" d="M80.7 280L80.7 285"/>
  <text class="t2" x="80.7" y="300" text-anchor="middle">128</text>
  <path class="axis" d="M221.8 280L221.8 285"/>
  <text class="t2" x="221.8" y="300" text-anchor="middle">1,024</text>
  <path class="axis" d="M362.8 280L362.8 285"/>
  <text class="t2" x="362.8" y="300" text-anchor="middle">8,192</text>
  <path class="axis" d="M503.8 280L503.8 285"/>
  <text class="t2" x="503.8" y="300" text-anchor="middle">65,536</text>
  <path class="axis" d="M64 34V280H560"/>
  <text class="t2" x="312" y="320" text-anchor="middle">events and handlers, n (log scale)</text>
  <text class="t2" x="18" y="22">total time (log scale)</text>
  <path class="s2" d="M80.7 267.8L127.8 244.9L174.8 223.3L221.8 201.3L268.8 179.1L315.8 156.5L362.8 133.8L409.8 110.8L456.8 88L503.8 65.2L550.9 42.2"/>
  <path class="s1" d="M80.7 256.7L127.8 245.3L174.8 229.2L221.8 217.8L268.8 204.9L315.8 192.1L362.8 180L409.8 169.6L456.8 155.5L503.8 142.4L550.9 129.6"/>
  <path class="edge dash" d="M64 119.7L560 119.7"/>
  <text class="t2" x="72" y="113.7">one 60 Hz frame</text>
  <text class="th" x="568" y="46.2">nested search</text>
  <text class="t2" x="568" y="64.2">1.8 s</text>
  <text class="th" x="568" y="133.6">index first</text>
  <text class="t2" x="568" y="151.6">9.1 ms</text>
</svg>
<figcaption>Measured time for the whole job, including building the index (GCC 14, -O2, <code>std::unordered_map</code>, one core of a Ryzen 9 7950X3D, best of several runs). The lines cross near 250 items. Below that the scan wins, because it reads a few cache lines in order. Every doubling after it costs the scan four times as much and the index about twice. At 131,072 the ratio is 200.</figcaption>
</figure>

This is how such code reaches production. In development there are 50 handlers and the scan is the faster choice. At 1,000 it costs a tenth of a millisecond and nobody looks. At 20,000 it is more than two frames long.

The same shape hides behind innocent syntax: `x in some_list` or `list.index(x)` inside a Python loop, `s = s + piece` on a long immutable string, a database query per row (the [N+1 problem](../technology/database-design/orm-patterns.html)), or `erase` from the front of a `std::vector`. Profilers show these as one hot leaf function called an absurd number of times.

### Common upgrades

| Pattern in the profile | Replace with | Cost before and after |
|-----------|--------|-------|
| Lookup by scanning | Hash table, or binary search in a sorted array | $O(n)$ to $O(1)$ average or $O(\log n)$ |
| Sorting to take the first few | Bounded heap or selection: `std::partial_sort`, `std::nth_element`, `heapq.nlargest` | $O(n \log n)$ to $O(n \log k)$, or $O(n)$ average for selection |
| Re-sorting after each insertion | Heap, B-tree, or one sort at the end | $O(n^2 \log n)$ to $O(n \log n)$ in total |
| Range sums over data that never changes | Prefix sums | $O(n)$ to $O(1)$ per query |
| Range sums or minima over changing data | Fenwick or segment tree | $O(n)$ to $O(\log n)$ per query |
| Testing all pairs for proximity | [Grid or tree](#spatial-data-structures) | $O(n^2)$ to about $O(n)$ or $O(n \log n)$ |
| Recomputing everything after a small change | Incremental update, dirty flags | $O(n)$ to $O(\text{changes})$ |
| Nearest neighbors in high dimensions | Approximate index (HNSW, IVF); see [Retrieval & RAG](../llm/retrieval.html) | Sub-linear queries, recall below 100% |

### When Big O misleads

1. **Small inputs favor simple methods.** The figure above has its crossover near 250. Library sorts use the same fact and switch to insertion sort for short ranges.
2. **Memory access is a hidden constant.** Two $O(\log n)$ lookups can differ by a factor of four at large sizes because one follows pointers and the other stays in one block. The [measured comparison](../algorithms/data-structures.html#trees-against-hash-tables-measured) shows it.
3. **Average, amortized and worst case are different promises.** An insertion that is $O(1)$ amortized can stop for a full copy, and a hash lookup is $O(n)$ when the keys are chosen by an attacker. See [amortized cost and latency](#amortized-analysis).

Use the analysis to choose candidates, then time them at the sizes and distributions you will really have.

## Choosing Data Structures

Start from the operations the hot path performs.

| The hot path mostly... | Use | Because |
|---|---|---|
| walks everything, appends at the end | Dynamic array | Contiguous, prefetched, vectorizable |
| looks up by key, order irrelevant | Open-addressing hash table | One or two cache lines per lookup |
| looks up by key in a table built once | Sorted array | No pointers, half the memory, and ranges for free |
| looks up and inserts, needs order or ranges | B-tree | Many keys per cache line or page |
| takes the smallest item, repeatedly | Binary heap | $O(\log n)$ in a flat array |
| tests small integers for membership | Bit set | One bit per element, 512 per cache line |

Three rules cover most of the rest:

- **Default to an array**, and require a reason for anything with pointers in it.
- **Prefer open addressing.** Abseil's `flat_hash_map`, `boost::unordered_flat_map` and Rust's `HashMap` store entries inline and probe groups of control bytes with SIMD. `std::unordered_map` promises that elements never move, which forces one heap node per element. Reserve capacity when you know the size.
- **Use a keyed hash for untrusted keys** (SipHash is the default in Rust and Python), or an attacker can choose keys that all collide.

## Spatial Data Structures

Collision detection, view culling, ray casting, neighbor search in simulations and AI perception all ask "what is near this?" Testing every pair of 20,000 objects takes 200 million tests. Partitioning space turns the global question into a local one.

<figure class="fig">
<svg viewBox="0 0 720 340" role="img" aria-label="A point set divided into square cells; a query inspects only the nine cells around it">
  <rect class="hot" x="181" y="75" width="165" height="165"/>
  <path class="grid" d="M16 20L16 320"/>
  <path class="grid" d="M71 20L71 320"/>
  <path class="grid" d="M126 20L126 320"/>
  <path class="grid" d="M181 20L181 320"/>
  <path class="grid" d="M236 20L236 320"/>
  <path class="grid" d="M291 20L291 320"/>
  <path class="grid" d="M346 20L346 320"/>
  <path class="grid" d="M401 20L401 320"/>
  <path class="grid" d="M456 20L456 320"/>
  <path class="grid" d="M16 20L456 20"/>
  <path class="grid" d="M16 75L456 75"/>
  <path class="grid" d="M16 130L456 130"/>
  <path class="grid" d="M16 185L456 185"/>
  <path class="grid" d="M16 240L456 240"/>
  <path class="grid" d="M16 295L456 295"/>
  <path class="edge" d="M16 20H456V320H16Z"/>
  <circle class="box" cx="123" cy="55.7" r="3.6"/>
  <circle class="box" cx="191.5" cy="70.6" r="3.6"/>
  <circle class="box" cx="50.5" cy="141.7" r="3.6"/>
  <circle class="box" cx="414.9" cy="256.5" r="3.6"/>
  <circle class="box" cx="349.5" cy="89.9" r="3.6"/>
  <circle class="f2" cx="251.7" cy="105.7" r="3.6"/>
  <circle class="box" cx="95.9" cy="56.6" r="3.6"/>
  <circle class="box" cx="113.8" cy="293.1" r="3.6"/>
  <circle class="box" cx="376.8" cy="258.3" r="3.6"/>
  <circle class="box" cx="364.6" cy="81.7" r="3.6"/>
  <circle class="box" cx="154.6" cy="206.6" r="3.6"/>
  <circle class="box" cx="335.3" cy="272.1" r="3.6"/>
  <circle class="box" cx="398.7" cy="51" r="3.6"/>
  <circle class="f1" cx="281.3" cy="219.5" r="3.6"/>
  <circle class="f2" cx="238.5" cy="77.2" r="3.6"/>
  <circle class="box" cx="224.7" cy="51.7" r="3.6"/>
  <circle class="box" cx="422" cy="275.3" r="3.6"/>
  <circle class="f2" cx="256.4" cy="112.5" r="3.6"/>
  <circle class="box" cx="411" cy="190.8" r="3.6"/>
  <circle class="box" cx="399.6" cy="270.2" r="3.6"/>
  <circle class="f1" cx="239.6" cy="145.2" r="3.6"/>
  <circle class="f1" cx="278.3" cy="150.1" r="3.6"/>
  <circle class="box" cx="91" cy="113.9" r="3.6"/>
  <circle class="box" cx="369.8" cy="38.5" r="3.6"/>
  <circle class="box" cx="41.8" cy="206.4" r="3.6"/>
  <circle class="box" cx="142" cy="180" r="3.6"/>
  <circle class="f2" cx="223.7" cy="124.7" r="3.6"/>
  <circle class="box" cx="448.8" cy="82.3" r="3.6"/>
  <circle class="f2" cx="198.7" cy="84.4" r="3.6"/>
  <circle class="f2" cx="292.8" cy="105.6" r="3.6"/>
  <circle class="box" cx="174.3" cy="241.1" r="3.6"/>
  <circle class="box" cx="159.2" cy="186.9" r="3.6"/>
  <circle class="box" cx="409" cy="55.1" r="3.6"/>
  <circle class="box" cx="48.4" cy="91.9" r="3.6"/>
  <circle class="box" cx="349.5" cy="203.2" r="3.6"/>
  <circle class="box" cx="123.6" cy="121.3" r="3.6"/>
  <circle class="box" cx="98" cy="158.2" r="3.6"/>
  <circle class="box" cx="40.3" cy="226.8" r="3.6"/>
  <circle class="box" cx="405.5" cy="301" r="3.6"/>
  <circle class="box" cx="336.5" cy="302.4" r="3.6"/>
  <circle class="box" cx="29.8" cy="109.2" r="3.6"/>
  <circle class="box" cx="435.5" cy="249.3" r="3.6"/>
  <circle class="box" cx="197.7" cy="297.7" r="3.6"/>
  <circle class="box" cx="287.6" cy="261.6" r="3.6"/>
  <circle class="box" cx="147.6" cy="81.1" r="3.6"/>
  <circle class="box" cx="212.1" cy="65.3" r="3.6"/>
  <circle class="box" cx="185.3" cy="303" r="3.6"/>
  <circle class="box" cx="163.8" cy="28.7" r="3.6"/>
  <circle class="box" cx="41.2" cy="74.8" r="3.6"/>
  <circle class="box" cx="357.4" cy="130.5" r="3.6"/>
  <circle class="box" cx="146.3" cy="54" r="3.6"/>
  <circle class="box" cx="442.2" cy="148.1" r="3.6"/>
  <circle class="box" cx="111" cy="43.1" r="3.6"/>
  <circle class="box" cx="45.7" cy="74.6" r="3.6"/>
  <circle class="box" cx="311.7" cy="69.1" r="3.6"/>
  <circle class="box" cx="39.5" cy="167.3" r="3.6"/>
  <circle class="box" cx="128.6" cy="313.3" r="3.6"/>
  <circle class="box" cx="74.3" cy="178.4" r="3.6"/>
  <circle class="box" cx="353.2" cy="143.9" r="3.6"/>
  <circle class="box" cx="444.7" cy="163.6" r="3.6"/>
  <circle class="box" cx="125.5" cy="144.3" r="3.6"/>
  <circle class="box" cx="37.8" cy="147.3" r="3.6"/>
  <circle class="box" cx="128.4" cy="282.1" r="3.6"/>
  <circle class="box" cx="377.7" cy="169.6" r="3.6"/>
  <circle class="box" cx="35.5" cy="99.3" r="3.6"/>
  <circle class="box" cx="125.7" cy="85.9" r="3.6"/>
  <circle class="box" cx="121.1" cy="276.5" r="3.6"/>
  <circle class="box" cx="82.6" cy="40.8" r="3.6"/>
  <circle class="box" cx="419.2" cy="188.8" r="3.6"/>
  <circle class="box" cx="446" cy="142.1" r="3.6"/>
  <circle class="box" cx="407.6" cy="214.3" r="3.6"/>
  <circle class="box" cx="360.5" cy="240.5" r="3.6"/>
  <circle class="box" cx="233.6" cy="52.8" r="3.6"/>
  <circle class="box" cx="112.3" cy="277.7" r="3.6"/>
  <circle class="box" cx="407.1" cy="292.3" r="3.6"/>
  <circle class="box" cx="166.1" cy="215.2" r="3.6"/>
  <circle class="box" cx="364.2" cy="211" r="3.6"/>
  <circle class="box" cx="370.7" cy="178.1" r="3.6"/>
  <circle class="f2" cx="302.2" cy="223.6" r="3.6"/>
  <circle class="box" cx="136.8" cy="291.8" r="3.6"/>
  <circle class="box" cx="431.3" cy="47.4" r="3.6"/>
  <circle class="box" cx="437.6" cy="303" r="3.6"/>
  <circle class="box" cx="308.1" cy="38.8" r="3.6"/>
  <circle class="box" cx="406.8" cy="62.8" r="3.6"/>
  <circle class="box" cx="436.5" cy="218.2" r="3.6"/>
  <circle class="box" cx="47.9" cy="74.2" r="3.6"/>
  <circle class="f1" cx="293.9" cy="189.9" r="3.6"/>
  <circle class="box" cx="341.5" cy="293.1" r="3.6"/>
  <circle class="box" cx="115.5" cy="26.9" r="3.6"/>
  <circle class="box" cx="416.8" cy="29.8" r="3.6"/>
  <circle class="box" cx="397.1" cy="59.4" r="3.6"/>
  <circle class="box" cx="368.6" cy="251.5" r="3.6"/>
  <circle class="box" cx="397.7" cy="184.6" r="3.6"/>
  <circle class="box" cx="398.1" cy="84.1" r="3.6"/>
  <circle class="f2" cx="309.4" cy="121.2" r="3.6"/>
  <circle class="box" cx="403.7" cy="248.8" r="3.6"/>
  <circle class="f1" cx="223.8" cy="177.6" r="3.6"/>
  <circle class="box" cx="33.3" cy="35.8" r="3.6"/>
  <circle class="box" cx="392.1" cy="201.1" r="3.6"/>
  <circle class="box" cx="81.4" cy="130.4" r="3.6"/>
  <circle class="box" cx="350.5" cy="176.6" r="3.6"/>
  <circle class="box" cx="26.5" cy="267.3" r="3.6"/>
  <circle class="box" cx="376.2" cy="50.5" r="3.6"/>
  <circle class="f1" cx="254.6" cy="135.8" r="3.6"/>
  <circle class="box" cx="359" cy="115.6" r="3.6"/>
  <circle class="box" cx="122" cy="166.2" r="3.6"/>
  <circle class="box" cx="435.6" cy="53.4" r="3.6"/>
  <circle class="box" cx="71" cy="204.8" r="3.6"/>
  <circle class="box" cx="400.9" cy="173.6" r="3.6"/>
  <circle class="s1" cx="276.4" cy="166.8" r="55"/>
  <circle class="fa" cx="276.4" cy="166.8" r="5.5"/>
  <text class="th" x="480" y="60">Query</text>
  <text class="t2" x="480" y="80">everything within one cell width</text>
  <text class="t2" x="480" y="98">of the center point</text>
  <circle class="box" cx="487" cy="132" r="4.5"/>
  <text x="502" y="137">95 never looked at</text>
  <circle class="f2" cx="487" cy="160" r="4.5"/>
  <text x="502" y="165">8 tested, too far</text>
  <circle class="f1" cx="487" cy="188" r="4.5"/>
  <text x="502" y="193">6 tested, in range</text>
  <text class="t2" x="480" y="240">If the cell is at least as wide as</text>
  <text class="t2" x="480" y="258">the search radius, nine cells are</text>
  <text class="t2" x="480" y="276">always enough.</text>
</svg>
<figcaption>A uniform grid with 110 random points. The query computes its own cell from its coordinates and examines the 3 x 3 block around it: 14 distance tests where a scan needs 109. The cost now depends on local density and not on the total number of objects.</figcaption>
</figure>

### Uniform spatial hashing

For objects of similar size that are spread fairly evenly, a hashed grid is the simplest fast option. Rebuilding it every frame is $O(n)$ and usually cheaper than updating it.

```cpp
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

struct Vec3   { float x, y, z; };
struct Object { Vec3 position; };

struct CellKey {
    int32_t x, y, z;
    bool operator==(const CellKey&) const = default;   // C++20
};

struct CellHash {
    size_t operator()(const CellKey& k) const noexcept {
        // Unsigned arithmetic: signed overflow would be undefined behavior.
        uint64_t h = uint64_t(uint32_t(k.x)) * 73856093u
                   ^ uint64_t(uint32_t(k.y)) * 19349663u
                   ^ uint64_t(uint32_t(k.z)) * 83492791u;
        return size_t(h);
    }
};

class SpatialHash {
    float cell_size_;
    std::unordered_map<CellKey, std::vector<Object*>, CellHash> cells_;

    CellKey key_of(const Vec3& p) const {
        return { int32_t(std::floor(p.x / cell_size_)),
                 int32_t(std::floor(p.y / cell_size_)),
                 int32_t(std::floor(p.z / cell_size_)) };
    }

public:
    explicit SpatialHash(float cell_size) : cell_size_(cell_size) {}

    void clear() { for (auto& [key, list] : cells_) list.clear(); }   // keep the memory
    void insert(Object* o) { cells_[key_of(o->position)].push_back(o); }

    // Append candidates from the point's cell and its 26 neighbors.
    void query(const Vec3& p, std::vector<Object*>& out) const {
        const CellKey c = key_of(p);
        for (int dz = -1; dz <= 1; ++dz)
        for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx)
            if (auto it = cells_.find({c.x + dx, c.y + dy, c.z + dz}); it != cells_.end())
                out.insert(out.end(), it->second.begin(), it->second.end());
    }
};
```

The cell size is the one parameter, and it has a clear optimum:

<figure class="fig">
<svg viewBox="0 0 720 330" role="img" aria-label="Log-log chart of cells visited and distance tests per query against cell size">
  <path class="grid" d="M64 270L540 270"/>
  <text class="t2" x="56" y="274" text-anchor="end">1</text>
  <path class="grid" d="M64 215.1L540 215.1"/>
  <text class="t2" x="56" y="219.1" text-anchor="end">10</text>
  <path class="grid" d="M64 160.3L540 160.3"/>
  <text class="t2" x="56" y="164.3" text-anchor="end">100</text>
  <path class="grid" d="M64 105.4L540 105.4"/>
  <text class="t2" x="56" y="109.4" text-anchor="end">1,000</text>
  <path class="grid" d="M64 50.5L540 50.5"/>
  <text class="t2" x="56" y="54.5" text-anchor="end">10,000</text>
  <path class="axis" d="M64 270L64 275"/>
  <text class="t2" x="64" y="290" text-anchor="middle">¼</text>
  <path class="axis" d="M135.6 270L135.6 275"/>
  <text class="t2" x="135.6" y="290" text-anchor="middle">½</text>
  <path class="axis" d="M207.3 270L207.3 275"/>
  <text class="t2" x="207.3" y="290" text-anchor="middle">1</text>
  <path class="axis" d="M278.9 270L278.9 275"/>
  <text class="t2" x="278.9" y="290" text-anchor="middle">2</text>
  <path class="axis" d="M350.6 270L350.6 275"/>
  <text class="t2" x="350.6" y="290" text-anchor="middle">4</text>
  <path class="axis" d="M422.2 270L422.2 275"/>
  <text class="t2" x="422.2" y="290" text-anchor="middle">8</text>
  <path class="axis" d="M493.9 270L493.9 275"/>
  <text class="t2" x="493.9" y="290" text-anchor="middle">16</text>
  <path class="axis" d="M64 34V270H540"/>
  <text class="t2" x="302" y="310" text-anchor="middle">cell width in search radii (log scale)</text>
  <text class="t2" x="18" y="22">count per query (log scale)</text>
  <path class="s2" d="M64 165.3L93.7 177.3L135.6 193.3L207.3 217.6L249.2 217.6L278.9 217.6L320.8 217.6L350.6 217.6L392.5 217.6L422.2 217.6L464.1 217.6L493.9 217.6L540 217.6"/>
  <path class="s1" d="M64 215.1L93.7 213.4L135.6 210.1L207.3 201.5L249.2 182.3L278.9 168.7L320.8 149.8L350.6 136.3L392.5 117.9L422.2 105L464.1 87.2L493.9 74.9L540 56.3"/>
  <path class="edge dash" d="M207.3 34L207.3 270"/>
  <text class="t2" x="213.3" y="48">cell = radius</text>
  <text class="th" x="548" y="60.3">distance tests</text>
  <text class="th" x="548" y="221.6">cells looked up</text>
</svg>
<figcaption>Counted for 20,000 random points in a square, search radius 1/100 of its side. Small cells waste hash lookups on mostly empty cells; large cells drag in distant points, and the tests grow with the square of the width. With the cell equal to the radius a query looks at 9 cells and tests 18 points, of which 6.3 on average are in range.</figcaption>
</figure>

Set the cell width to the query radius, or to the diameter of the largest common object when testing for overlap. If a few objects are much larger than the rest, keep them in a separate list or use a hierarchy.

### Hierarchies

A grid has one resolution. When density varies widely, use a structure that adapts:

| Structure | Build | Good at | Typical use |
|-----------|-------|---------|-------------|
| Quadtree, octree | $O(n \log n)$ | Uneven density in a bounded world | Static or slowly changing scenes |
| BVH (nested bounding boxes) | $O(n \log n)$, refit in $O(n)$ | Objects of any shape and size; rays | Ray tracing, physics engines |
| k-d tree | $O(n \log n)$ | Exact nearest neighbor of points in low dimensions | Point clouds |
| R-tree | $O(n \log n)$ | Rectangles and polygons, in disk pages | Spatial databases such as PostGIS |

A **bounding volume hierarchy** descends only into boxes the query touches. When objects move a little, its boxes can be recomputed bottom-up without rebuilding the tree, which is why it suits physics and [ray tracing](../graphics/3d-rendering.html#acceleration-structures).

All of these lose their power as dimensions grow. Beyond a few dozen dimensions nearly every partition intersects the query region and the search degrades to a scan, which is why embedding search uses approximate graphs instead.

### Broad phase and narrow phase

Physics engines split collision detection in two. A **broad phase** compares only bounding boxes, using a grid, a BVH or a sorted sweep along one axis, and returns candidate pairs. A **narrow phase** runs the exact shape test (GJK, separating axes) on those few. The pattern is general: a cheap test that never misses a true match, followed by an expensive exact one. A [Bloom filter](../algorithms/probabilistic-structures.html#bloom-filters) in front of a disk read is the same idea.

## Caching and Memoization

If the same expensive computation recurs with the same inputs, store the result. The value of a cache depends almost entirely on its hit ratio $h$:

$$
t_{\text{avg}} = t_{\text{lookup}} + (1 - h)\, t_{\text{miss}}
$$

Take a 1 ms lookup in front of a 50 ms query. At a 90% hit ratio the average is 6 ms; at 99% it is 1.5 ms. The step from 90% to 99% cuts the load on the database by ten, and it works in reverse too: a service sized for 99% hits receives ten times its usual load when the ratio drops to 90%, for example after a cache restart.

<figure class="fig">
<svg viewBox="0 0 720 330" role="img" aria-label="Hit ratio against cache size for three access patterns">
  <path class="grid" d="M64 270L520 270"/>
  <text class="t2" x="56" y="274" text-anchor="end">0</text>
  <path class="grid" d="M64 211L520 211"/>
  <text class="t2" x="56" y="215" text-anchor="end">25%</text>
  <path class="grid" d="M64 152L520 152"/>
  <text class="t2" x="56" y="156" text-anchor="end">50%</text>
  <path class="grid" d="M64 93L520 93"/>
  <text class="t2" x="56" y="97" text-anchor="end">75%</text>
  <path class="grid" d="M64 34L520 34"/>
  <text class="t2" x="56" y="38" text-anchor="end">100%</text>
  <path class="axis" d="M123.7 270L123.7 275"/>
  <text class="t2" x="123.7" y="290" text-anchor="middle">100</text>
  <path class="axis" d="M321.8 270L321.8 275"/>
  <text class="t2" x="321.8" y="290" text-anchor="middle">1,000</text>
  <path class="axis" d="M520 270L520 275"/>
  <text class="t2" x="520" y="290" text-anchor="middle">10,000</text>
  <path class="axis" d="M64 34V270H520"/>
  <text class="t2" x="292" y="310" text-anchor="middle">entries the cache can hold (log scale)</text>
  <text class="t2" x="18" y="22">hit ratio</text>
  <path class="s1" d="M64 225.1L123.7 208.6L183.3 190.1L243 170L291.1 151.6L321.8 139.2L356.7 123.9L377.1 114.5L381.5 112.4L385.7 110.5L416.4 95.5L460.3 73.3L489.3 59L520 49.4"/>
  <path class="s2" d="M64 246.4L123.7 236.4L183.3 225.6L243 213.5L291.1 203.2L321.8 196.1L356.7 187.8L377.1 182.8L381.5 181.6L385.7 180.6L416.4 172.7L460.3 161.1L489.3 153.5L520 145.8"/>
  <path class="s3" d="M64 221.1L123.7 209.6L183.3 199.9L243 188.5L291.1 179.1L321.8 173L356.7 166.1L377.1 161.7L381.5 160.8L385.7 160L416.4 153.6L460.3 144.6L489.3 139.1L520 134.2"/>
  <path class="s4 dash" d="M64 270L381.4 270L381.5 41.9L520 41.9"/>
  <text class="th" x="528" y="33.9">LRU, loop over 2,000 keys</text>
  <text class="th" x="528" y="61.4">LRU, popular keys (Zipf)</text>
  <text class="th" x="528" y="159.8">LRU, with one-off keys</text>
  <text class="th" x="528" y="128.2">SIEVE, same trace</text>
</svg>
<figcaption>Simulated on 10,000 keys with Zipf(0.9) popularity, starting from an empty cache. A small cache already catches the popular keys. If a third of the requests are for keys that never recur, LRU spends most of its space on them, and SIEVE, which evicts unvisited entries early, does better, by a factor of two at small sizes. A cyclic scan is the worst case for LRU: nothing hits until the whole loop fits.</figcaption>
</figure>

### Eviction

| Policy | Evicts | Works well for | Weakness |
|--------|--------|----------|----------|
| LRU | Least recently used | Temporal locality | Scans and one-off keys flush it |
| LFU | Least frequently used | Stable popular keys | Slow to forget; needs aging |
| W-TinyLFU (Caffeine) | Admits a newcomer only if it is estimated to be hotter than the victim | Mixed workloads | More bookkeeping |
| S3-FIFO, SIEVE | FIFO order, with a second chance for entries that were hit | Web and CDN traffic with many one-hit keys | Weaker on some block workloads with loops |

Replay a trace of your own keys through a simulator before choosing; the ranking depends on the workload.

### Invalidation

A cached result is correct only while its inputs are unchanged. In order of preference:

1. **Make the key contain everything the result depends on**, including a version or a content hash. Nothing ever needs invalidating, and old entries age out.
2. **Give entries a time to live** and accept staleness up to that limit.
3. **Delete on write.** This needs every writer to cooperate, and races between a slow reader and a writer can still store an old value.

Two failure modes deserve a guard from the start. When a popular key expires, every request misses at once and recomputes it (a **stampede**): let one request compute while the others wait or serve the old value. When many keys were loaded at the same time, they expire together: add random jitter to the lifetime.

### Memoization and dynamic programming

Caching the results of a recursive function turns exponential work into polynomial work when the subproblems overlap. Language helpers make it a one-line change (`functools.cache` in Python). The design method, with worked problems, is in [Dynamic programming](../algorithms/design-techniques.html#dynamic-programming).

## Amortized Analysis

Amortized $O(1)$ means that the *total* cost of $n$ operations is $O(n)$. It says nothing about any single one. The [derivation for growing arrays](../algorithms/#amortised-analysis) shows why the average is constant; this section is about the operation that pays for everyone else.

Appending 100 million 8-byte items to a doubling array costs a few nanoseconds each on average. The last resize allocates about a gigabyte and copies half of that, which takes on the order of 100 ms. A server's mean request time will not show it. A game drops several frames, and an audio callback misses its deadline. Hash-table growth, log compaction and garbage collection have the same shape.

Defenses:

- **Reserve** when the final size is known. The hot path then never grows anything.
- **Spread the work.** Redis keeps two hash tables during growth and moves a few buckets with each operation. Incremental collectors do the same for garbage.
- **Do it deliberately** at a time you choose: during a loading screen, or on a background thread that prepares the larger copy and then swaps a pointer.
- **Use fixed-capacity structures** on hard real-time paths: ring buffers, [pools and arenas](./memory-optimization.html#allocation-strategies).

When you choose a library structure for a latency-critical path, look up which of the three promises it makes: worst case, amortized, or average over random inputs.

## See also

- [CPU Profiling & Tuning](./cpu-optimization.html): how to find the function that does the excess work
- [Core Data Structures](../algorithms/data-structures.html): how the structures work, with measurements
- [Probabilistic Data Structures](../algorithms/probabilistic-structures.html): approximate answers in a small, fixed amount of memory
- [Indexing & Queries](../technology/database-design/indexing-and-queries.html): the same ideas where each step is a page read
