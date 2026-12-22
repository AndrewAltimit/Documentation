---
layout: docs
title: "Optimization: Memory Optimization"
description: "Arrange data so caches can serve it, allocate it cheaply, and keep a long-running process within its budget."
permalink: /docs/optimization/memory-optimization.html
---

A load that misses every cache takes about 100 ns, in which the core could have executed several hundred instructions. For data-heavy code, *where the data is* therefore matters more than what is done with it. There are two halves to the subject. **Layout** decides how many bytes must move and whether the hardware can see them coming. **Allocation** decides what each object costs to create, where it lands, and whether the process slowly fills up with holes.

## The Memory Hierarchy

| Level | Typical size, 2026 desktop and server cores | Latency | Shared by |
|-------|-------------------|-----------------|-------|
| L1 data | 32 to 48 KB (128 KB on Apple performance cores) | 4 to 5 cycles, about 1 ns | One core |
| L2 | 1 to 3 MB | 12 to 17 cycles, 3 to 4 ns | One core, or a cluster |
| L3 | 16 to 128 MB, more with stacked cache | 40 to 70 cycles, 10 to 20 ns | A group of cores |
| DRAM | Gigabytes | 80 to 120 ns | One socket |
| DRAM on another socket | | 1.3 to 2 times local | |

[A measured latency curve](../algorithms/#the-memory-hierarchy) shows these steps on a real machine. Three mechanisms explain almost everything on this page:

- **Lines.** Memory moves in 64-byte lines (128 on Apple silicon). Touching one byte pays for all 64, so use them.
- **Prefetching.** The hardware recognizes sequential and evenly strided access and fetches ahead. It cannot predict a pointer it has not loaded yet.
- **Sets.** An address may live in only a few places in the cache, chosen by some of its middle bits. Data at large power-of-two spacing competes for the same places while the rest of the cache stays empty.

The lab puts all three quantities on screen: a small matrix, and a small cache that behaves like a real one.

{% include lab.html id="cache-lines" title="A loop, a matrix and a cache" caption="Press Play. Going down the columns misses on every read, although all 16 lines of a column would fit in the cache: they all belong to the same set. Tick the padding box and the same loop misses only once per line. Going along rows, or in small tiles, works without that trick." %}

The first configuration is worth understanding. Each row is 16 numbers, or 4 lines, and the cache has 4 sets, so the start of every row maps to the same set. Four ways cannot hold sixteen lines, and each line is evicted just before it is needed again. These are **conflict misses**. They are why a 1,024 x 1,024 matrix can be much slower than a 1,000 x 1,000 one, and why numerical libraries pad the leading dimension.

## Cache Locality and Data Layout

### AoS vs. SoA

The natural way to store entities is an array of structures (AoS). A loop that reads one or two fields drags all the others through the cache with them. A structure of arrays (SoA) keeps each field contiguous.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 300" role="img" aria-label="Bytes of an array of structures and a structure of arrays, divided into 64-byte cache lines">
  <text class="th" x="20" y="20">Array of structures, 96 bytes per entity</text>
  <rect class="w1" x="20" y="32" width="41.2" height="36"/>
  <text class="t2" x="40.6" y="55" text-anchor="middle">pos</text>
  <rect class="w1" x="61.2" y="32" width="41.2" height="36"/>
  <text class="t2" x="81.8" y="55" text-anchor="middle">vel</text>
  <rect class="box" x="102.4" y="32" width="13.7" height="36"/>
  <rect class="box" x="116.1" y="32" width="233.4" height="36"/>
  <text class="t2" x="232.8" y="55" text-anchor="middle">name, icon and other fields</text>
  <rect class="w1" x="349.5" y="32" width="41.2" height="36"/>
  <text class="t2" x="370.1" y="55" text-anchor="middle">pos</text>
  <rect class="w1" x="390.7" y="32" width="41.2" height="36"/>
  <text class="t2" x="411.2" y="55" text-anchor="middle">vel</text>
  <rect class="box" x="431.8" y="32" width="13.7" height="36"/>
  <rect class="box" x="445.6" y="32" width="233.4" height="36"/>
  <text class="t2" x="562.3" y="55" text-anchor="middle">other fields</text>
  <path class="axis" d="M20 25L20 32"/>
  <path class="axis" d="M20 68L20 86"/>
  <path class="axis" d="M239.6 25L239.6 32"/>
  <path class="axis" d="M239.6 68L239.6 86"/>
  <path class="axis" d="M459.3 25L459.3 32"/>
  <path class="axis" d="M459.3 68L459.3 86"/>
  <path class="axis" d="M678.9 25L678.9 32"/>
  <path class="axis" d="M678.9 68L678.9 86"/>
  <text class="t2" x="129.8" y="84" text-anchor="middle">line 1</text>
  <text class="t2" x="349.5" y="84" text-anchor="middle">line 2</text>
  <text class="t2" x="569.1" y="84" text-anchor="middle">line 3</text>
  <text class="t2" x="20" y="108">3 lines fetched for 2 entities: 48 of 192 bytes are used.</text>
  <text class="th" x="20" y="150">Structure of arrays</text>
  <path class="axis" d="M20 155L20 162"/>
  <path class="axis" d="M20 198L20 216"/>
  <path class="axis" d="M239.6 155L239.6 162"/>
  <path class="axis" d="M239.6 198L239.6 216"/>
  <path class="axis" d="M459.3 155L459.3 162"/>
  <path class="axis" d="M459.3 198L459.3 216"/>
  <rect class="w1" x="20" y="162" width="41.2" height="36"/>
  <text class="t2" x="40.6" y="185" text-anchor="middle">pos 0</text>
  <rect class="w1" x="61.2" y="162" width="41.2" height="36"/>
  <text class="t2" x="81.8" y="185" text-anchor="middle">pos 1</text>
  <rect class="w1" x="102.4" y="162" width="41.2" height="36"/>
  <text class="t2" x="123" y="185" text-anchor="middle">pos 2</text>
  <rect class="w1" x="143.6" y="162" width="41.2" height="36"/>
  <text class="t2" x="164.1" y="185" text-anchor="middle">pos 3</text>
  <rect class="w1" x="184.7" y="162" width="41.2" height="36"/>
  <text class="t2" x="205.3" y="185" text-anchor="middle">pos 4</text>
  <rect class="w1" x="225.9" y="162" width="41.2" height="36"/>
  <text class="t2" x="246.5" y="185" text-anchor="middle">pos 5</text>
  <rect class="w1" x="267.1" y="162" width="41.2" height="36"/>
  <text class="t2" x="287.7" y="185" text-anchor="middle">pos 6</text>
  <rect class="w1" x="308.3" y="162" width="41.2" height="36"/>
  <text class="t2" x="328.9" y="185" text-anchor="middle">pos 7</text>
  <rect class="w1" x="349.5" y="162" width="41.2" height="36"/>
  <text class="t2" x="370.1" y="185" text-anchor="middle">pos 8</text>
  <rect class="w1" x="390.7" y="162" width="41.2" height="36"/>
  <text class="t2" x="411.2" y="185" text-anchor="middle">pos 9</text>
  <text class="t2" x="129.8" y="214" text-anchor="middle">line 1</text>
  <text class="t2" x="349.5" y="214" text-anchor="middle">line 2</text>
  <text class="t2" x="462" y="185">... then velocities, in their own array</text>
  <text class="t2" x="20" y="238">Every fetched byte is a position. Five entities per line, and the prefetcher can run ahead.</text>
  <rect class="w1" x="20" y="262" width="18" height="16"/>
  <text class="t2" x="44" y="275">read by the update loop</text>
  <rect class="box" x="210" y="262" width="18" height="16"/>
  <text class="t2" x="234" y="275">carried along unused</text>
</svg>
<figcaption>Memory drawn to scale, with cache-line boundaries. The loop <code>position += velocity * dt</code> needs 24 bytes per entity. The first layout moves 96.</figcaption>
</figure>

```cpp
#include <cstddef>
#include <string>
#include <vector>

struct Vec3 { float x, y, z; };
struct Texture;

// AoS: hot and cold fields share cache lines
struct Entity {
    Vec3        position;   // read and written every frame
    Vec3        velocity;   // read every frame
    float       health;
    std::string name;       // rarely needed
    Texture*    icon;
    // ...
};

// SoA: the update loop touches two dense streams
struct Entities {
    std::vector<Vec3>        position, velocity;
    std::vector<float>       health;
    std::vector<std::string> name;
    std::vector<Texture*>    icon;
};

void integrate(Entities& e, float dt) {
    for (std::size_t i = 0; i < e.position.size(); ++i) {
        e.position[i].x += e.velocity[i].x * dt;
        e.position[i].y += e.velocity[i].y * dt;
        e.position[i].z += e.velocity[i].z * dt;
    }
}
```

<figure class="fig">
<svg viewBox="0 0 720 330" role="img" aria-label="Log-log chart of measured time per entity against number of entities for the two layouts">
  <path class="grid" d="M64 270L540 270"/>
  <text class="t2" x="56" y="274" text-anchor="end">0.1</text>
  <path class="grid" d="M64 152L540 152"/>
  <text class="t2" x="56" y="156" text-anchor="end">1</text>
  <path class="grid" d="M64 34L540 34"/>
  <text class="t2" x="56" y="38" text-anchor="end">10</text>
  <path class="axis" d="M64 270L64 275"/>
  <text class="t2" x="64" y="290" text-anchor="middle">1 K</text>
  <path class="axis" d="M210.5 270L210.5 275"/>
  <text class="t2" x="210.5" y="290" text-anchor="middle">16 K</text>
  <path class="axis" d="M356.9 270L356.9 275"/>
  <text class="t2" x="356.9" y="290" text-anchor="middle">256 K</text>
  <path class="axis" d="M430.2 270L430.2 275"/>
  <text class="t2" x="430.2" y="290" text-anchor="middle">1 M</text>
  <path class="axis" d="M540 270L540 275"/>
  <text class="t2" x="540" y="290" text-anchor="middle">8 M</text>
  <path class="axis" d="M64 34V270H540"/>
  <text class="t2" x="302" y="310" text-anchor="middle">entities (log scale)</text>
  <text class="t2" x="18" y="22">nanoseconds per entity (log scale)</text>
  <path class="s2" d="M64 175.9L100.6 176.3L137.2 176.3L173.8 178.3L210.5 169.4L247.1 169.1L283.7 169.3L320.3 169.4L356.9 168.6L393.5 112.4L430.2 64.5L466.8 49.9L503.4 46.6L540 50.2"/>
  <path class="s1" d="M64 263.8L100.6 245.4L137.2 245.8L173.8 245.8L210.5 246.3L247.1 237.3L283.7 235.3L320.3 238L356.9 239.4L393.5 239.7L430.2 234.3L466.8 188.3L503.4 173.7L540 160.8"/>
  <text class="th" x="548" y="54.1">array of structures</text>
  <text class="th" x="548" y="164.9">structure of arrays</text>
</svg>
<figcaption>Measured: <code>position += velocity * dt</code> for 96-byte entities (GCC 14, -O3, AVX2, Ryzen 9 7950X3D, best of many runs). While everything fits in cache the arrays win by about 4 times, because the loop vectorizes. At 1 million entities the structures (96 MB) have left the cache and the arrays (24 MB) have not, and the gap is 27 times. Beyond that both stream from memory and it settles near 10.</figcaption>
</figure>

The gain is larger than the factor of 4 in bytes, for two reasons: the compiler can [vectorize](./cpu-optimization.html#simd-and-vectorization) contiguous numbers, and smaller data stays in a faster cache for longer.

SoA is not free. Reading *all* fields of one random entity now takes one miss per array, and code that adds or removes entities must update every array. Choose by the loop that dominates. Two compromises are common: **hot/cold splitting**, which moves only the rarely used fields elsewhere, and **AoSoA**, blocks of 8 or 16 entities with SoA inside each block. Entity-component systems (Unity DOTS, Bevy, EnTT, Flecs, Unreal Mass) and columnar databases are built on this idea.

### Order of access

Often the data can stay where it is and only the loop needs to change. Three ways to multiply two 1,024 x 1,024 matrices of floats, all with the same number of multiplications:

| Loop order | Inner loop walks | Time |
|---|---|---:|
| `i, j, k` (as in the textbook) | down a column of B: a new line on every step | 4,280 ms |
| `i, k, j` | along rows of B and C | 278 ms |
| `i, k, j` in tiles of 64 x 512 | along rows, within a block that stays in cache | 309 ms |

<small>GCC 14, -O2, AVX2, one core of a Ryzen 9 7950X3D.</small>

Swapping two loops gives a factor of 15. Tiling adds nothing here, because one matrix is 4 MB and fits in this processor's L3. That is the honest rule for **tiling** (or blocking): it helps when the working set of the untiled loop exceeds a cache level that the tile fits in. Out-of-place transposition shows it at the same scale: a 4,096 x 4,096 matrix takes 97 ms element by element, 37 ms in tiles of 4 and 57 ms in tiles of 32.

### Locality principles

| Principle | Practice |
|-----------|----------|
| Store together what is read together | Flat arrays and flat hash maps before lists, trees and nested vectors |
| Use indices, not pointers | 32-bit indices into an array are half the size, survive relocation, and can be written to disk |
| Shrink the data | Smaller integer types, bit sets, quantized floats. `pahole` and `-Wpadded` show padding holes |
| Sort the work by the data it touches | Grouping by material, cell or key turns random access into sequential access |
| Overlap the misses you cannot avoid | Batch several lookups and prefetch all of them (`__builtin_prefetch`); a core can have a dozen or more misses in flight |

### Huge Pages and the TLB

Every address must also be translated from virtual to physical. The TLB caches a few thousand translations; with 4 KB pages, 3,072 entries cover 12 MB. Random access across gigabytes misses it constantly, and each miss costs a walk through the page tables. Huge pages of 2 MB cover 512 times as much per entry.

| Mechanism | How | Notes |
|-----------|------------|-------|
| Transparent huge pages (Linux) | `madvise(p, n, MADV_HUGEPAGE)` | The `always` mode can cause latency spikes and waste, so many databases ask for `madvise` or `never` |
| Reserved huge pages | `mmap` with `MAP_HUGETLB` | Predictable, but the memory is set aside |
| Allocator support | tcmalloc, jemalloc and mimalloc options | No change to the program |
| Windows | `VirtualAlloc` with `MEM_LARGE_PAGES` | Needs the "Lock pages in memory" right |

They help hash tables, graphs, in-memory databases and JIT code. They do little for data that is small or streamed in order. [Page tables and the TLB](../linux/processes-and-memory.html#virtual-memory) are explained, with a lab, on the Linux page.

### NUMA

On multi-socket servers each socket has its own memory. Linux places a page on the node of the thread that **first touches** it, so a single-threaded initialization loop can put an entire data set on one node and make every other socket read it remotely.

- Initialize data on the threads that will use it, or spread shared data with `numactl --interleave=all`.
- Keep workers and their memory together: `numactl --cpunodebind=0 --membind=0`.
- Watch `numastat` for remote accesses.

## Allocation Strategies

A general-purpose allocator serves any size, from any thread, freed in any order. Modern ones keep per-thread caches and handle the common case in tens of nanoseconds. A specialized allocator is faster because it refuses to be general.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 312" role="img" aria-label="How an arena, a pool and a general-purpose heap place the same allocations">
  <text class="th" x="20" y="20">Arena: move one offset forward</text>
  <rect class="w1" x="20" y="30" width="70" height="32"/>
  <rect class="w1" x="90" y="30" width="40" height="32"/>
  <rect class="w1" x="130" y="30" width="110" height="32"/>
  <rect class="w1" x="240" y="30" width="56" height="32"/>
  <rect class="w1" x="296" y="30" width="84" height="32"/>
  <rect class="box" x="380" y="30" width="320" height="32"/>
  <path class="edge" d="M380 86L380 70"/>
  <path class="head" d="M380 64L376.5 72.3L383.5 72.3Z"/>
  <text class="t2" x="388" y="84">offset: the next allocation starts here</text>
  <text class="t2" x="530" y="51">free</text>
  <text class="th" x="20" y="122">Pool: equal slots, free ones linked</text>
  <rect class="w1" x="20" y="132" width="68" height="32"/>
  <text class="t2" x="54" y="153" text-anchor="middle">used</text>
  <rect class="w1" x="88" y="132" width="68" height="32"/>
  <text class="t2" x="122" y="153" text-anchor="middle">used</text>
  <rect class="box" x="156" y="132" width="68" height="32"/>
  <text class="t2" x="190" y="153" text-anchor="middle">free</text>
  <rect class="w1" x="224" y="132" width="68" height="32"/>
  <text class="t2" x="258" y="153" text-anchor="middle">used</text>
  <rect class="box" x="292" y="132" width="68" height="32"/>
  <text class="t2" x="326" y="153" text-anchor="middle">free</text>
  <rect class="w1" x="360" y="132" width="68" height="32"/>
  <text class="t2" x="394" y="153" text-anchor="middle">used</text>
  <rect class="w1" x="428" y="132" width="68" height="32"/>
  <text class="t2" x="462" y="153" text-anchor="middle">used</text>
  <rect class="box" x="496" y="132" width="68" height="32"/>
  <text class="t2" x="530" y="153" text-anchor="middle">free</text>
  <rect class="w1" x="564" y="132" width="68" height="32"/>
  <text class="t2" x="598" y="153" text-anchor="middle">used</text>
  <rect class="w1" x="632" y="132" width="68" height="32"/>
  <text class="t2" x="666" y="153" text-anchor="middle">used</text>
  <path class="edge" d="M190 164C190 194 326 194 326 170"/>
  <path class="head" d="M326 164l-4 9h8Z"/>
  <path class="edge" d="M326 164C326 194 530 194 530 170"/>
  <path class="head" d="M530 164l-4 9h8Z"/>
  <text class="t2" x="300" y="204">any free slot fits the next object</text>
  <text class="th" x="20" y="236">General heap: mixed sizes, freed in any order</text>
  <rect class="w1" x="20" y="246" width="90" height="32"/>
  <text class="t2" x="65" y="267" text-anchor="middle">used</text>
  <rect class="box" x="110" y="246" width="60" height="32"/>
  <text class="t2" x="140" y="267" text-anchor="middle">6 KB</text>
  <rect class="w1" x="170" y="246" width="110" height="32"/>
  <text class="t2" x="225" y="267" text-anchor="middle">used</text>
  <rect class="box" x="280" y="246" width="50" height="32"/>
  <text class="t2" x="305" y="267" text-anchor="middle">5 KB</text>
  <rect class="w1" x="330" y="246" width="80" height="32"/>
  <text class="t2" x="370" y="267" text-anchor="middle">used</text>
  <rect class="box" x="410" y="246" width="70" height="32"/>
  <text class="t2" x="445" y="267" text-anchor="middle">7 KB</text>
  <rect class="w1" x="480" y="246" width="100" height="32"/>
  <text class="t2" x="530" y="267" text-anchor="middle">used</text>
  <rect class="box" x="580" y="246" width="60" height="32"/>
  <text class="t2" x="610" y="267" text-anchor="middle">6 KB</text>
  <rect class="w1" x="640" y="246" width="60" height="32"/>
  <text class="t2" x="670" y="267" text-anchor="middle">used</text>
  <text class="t2" x="20" y="300">24 KB are free, yet a request for 8 KB does not fit in any hole.</text>
</svg>
<figcaption>The three ways to manage a block of memory. The first two are fast because they refuse to answer general questions: an arena cannot free one object, and a pool has one size. The heap accepts everything and pays with searching and holes.</figcaption>
</figure>

| 100,000 objects of 48 bytes | Allocate and free, per object |
|---|---:|
| `malloc` and `free` (Windows C runtime) | 46 ns |
| Pool | 1.8 ns |
| Arena | 0.4 ns |

The time in the allocator is only part of the gain. Objects from an arena or a fresh pool are adjacent, so the code that uses them later misses less.

```mermaid
flowchart TD
    A["Allocation in a hot path?"] -->|no| G["Default allocator"]
    A -->|yes| B{"When are they freed?"}
    B -->|"all together:<br/>frame, request, parse"| C["Arena"]
    B -->|"in reverse order"| E["Stack: arena with markers"]
    B -->|"one by one, same size"| D["Pool"]
    B -->|"one by one, any size"| F["General allocator;<br/>try to reuse buffers"]
```

### Arena (linear or bump) allocator

```cpp
#include <cstddef>

class Arena {
    std::byte*  base_;
    std::size_t capacity_, offset_ = 0;

public:
    // buffer must be aligned at least as strictly as anything allocated from it
    Arena(void* buffer, std::size_t capacity)
        : base_(static_cast<std::byte*>(buffer)), capacity_(capacity) {}

    // align must be a power of two
    void* allocate(std::size_t size, std::size_t align = alignof(std::max_align_t)) {
        std::size_t at = (offset_ + align - 1) & ~(align - 1);
        if (at > capacity_ || size > capacity_ - at) return nullptr;
        offset_ = at + size;
        return base_ + at;
    }

    // Frees everything at once. No destructors run.
    void reset() { offset_ = 0; }

    // Nested scopes: remember a position and return to it
    std::size_t mark() const { return offset_; }
    void rewind(std::size_t m) { offset_ = m; }
};
```

Games reset one per frame, servers one per request, compilers one per file. The risk is a pointer that outlives the reset; debug builds should fill the memory with a pattern at that moment.

### Pool (free-list) allocator

```cpp
#include <cstddef>
#include <new>
#include <utility>

template <typename T, std::size_t N>
class Pool {
    union Slot {
        Slot* next;                               // while free
        alignas(T) std::byte storage[sizeof(T)];  // while in use
    };
    Slot  slots_[N];
    Slot* free_ = nullptr;

public:
    Pool() {
        for (std::size_t i = N; i-- > 0;) {       // first slot ends up first in the list
            slots_[i].next = free_;
            free_ = &slots_[i];
        }
    }

    template <typename... Args>
    T* create(Args&&... args) {
        if (!free_) return nullptr;
        Slot* s = free_;
        free_ = s->next;
        return ::new (s->storage) T(std::forward<Args>(args)...);
    }

    void destroy(T* obj) {
        obj->~T();
        Slot* s = reinterpret_cast<Slot*>(obj);
        s->next = free_;
        free_ = s;
    }
};
```

The list lives inside the free slots, so the pool needs no extra memory. After much churn the free list is in random order and neighbors are no longer adjacent. A **generational handle**, an index plus a counter that increases on every reuse, lets callers detect that their object is gone, which a raw pointer cannot.

### Polymorphic allocators (std::pmr)

Since C++17, standard containers can use such allocators without a change of type:

```cpp
#include <array>
#include <memory_resource>
#include <string>
#include <vector>

void handle_request(const Request& req) {
    std::array<std::byte, 64 * 1024> buffer;                 // on the stack
    std::pmr::monotonic_buffer_resource arena{
        buffer.data(), buffer.size()};                       // falls back to the heap when full

    std::pmr::vector<std::pmr::string> tokens{&arena};       // the strings use it too
    tokenize(req.body, tokens);
}                                                            // everything released here
```

`monotonic_buffer_resource` is an arena, `unsynchronized_pool_resource` a set of pools for one thread, and `null_memory_resource()` throws on use, which proves that a buffer is large enough. Rust has the `bumpalo` crate; Zig passes allocators explicitly everywhere.

### General-purpose allocators

Replacing the platform's `malloc` needs no code change and often helps allocation-heavy, multithreaded programs. As of December 2026:

| Allocator | Notes |
|-----------|-------------------------|
| **mimalloc** (Microsoft) | Compact and fast. Version 3 is recommended (3.7.2, November 2026); versions 1 and 2 are legacy lines. CPython's free-threaded build uses mimalloc |
| **jemalloc** | Good fragmentation control and detailed statistics. Meta resumed its development in 2026 after a pause: 5.3.1 in April, 5.4.0 in September. FreeBSD's default |
| **tcmalloc** (Google) | Per-CPU caches and a backend that packs allocations into huge pages. The gperftools version is a separate, older project |
| glibc `malloc` | The usual Linux default. Many threads create many arenas and can inflate memory use; `MALLOC_ARENA_MAX` limits them |

Swap one in with `LD_PRELOAD`, then compare throughput, p99 latency and peak resident memory on your workload.

## Fragmentation

Fragmentation is how long-running processes fail slowly. There is plenty of free memory, and none of it is usable.

- **External**: the free space is split into holes, each too small. The heap in the figure above has 24 KB free and cannot serve 8 KB.
- **Internal**: requests are rounded up to a size class, so 33 bytes may occupy 48.
- **Page-level**: a page cannot return to the operating system while one object on it is alive. A few survivors of a traffic spike can pin most of the peak. With size-class allocators, this is the form you will usually meet.

Two metrics to track over hours:

$$
F_{\text{ext}} = 1 - \frac{\text{largest free block}}{\text{total free memory}}
\qquad\qquad
\text{overhead} = \frac{\text{resident memory}}{\text{live allocated bytes}}
$$

For the heap in the figure, $F_{\text{ext}} = 1 - 7/24 = 0.71$. The absolute level of the overhead ratio depends on the allocator. A rising trend at constant load is the warning sign.

The most effective cure is to **separate by lifetime**: never place a long-lived object between short-lived ones. Arenas for transient data and pools for long-lived objects do this without any cleverness in the general allocator. The complete cure is **compaction**, which moves live objects together. It requires that nobody holds a raw address, so it is found in garbage-collected runtimes and in systems that hand out indices.

## Memory Profiling

| Question | What to look at |
|----------|-----------------|
| How much is really used? | Resident set size, or `Pss` in `/proc/<pid>/smaps_rollup`. Virtual size includes memory never touched |
| Who uses it? | Live bytes by call stack or by subsystem |
| What is churning? | Allocation *rate* by call stack: short-lived garbage does not show in a snapshot |
| Is it a leak? | Whether live bytes grow with each repetition of the same work |
| Is it fragmentation? | Resident memory against the allocator's own count of live bytes |

| Tool | Platform | Good for |
|------|----------|-----------|
| heaptrack | Linux | Every allocation with its stack, temporary allocations, leaks |
| Valgrind DHAT, Massif | Linux | Lifetimes and access patterns per allocation site; tens of times slower |
| AddressSanitizer, LeakSanitizer | Clang, GCC; MSVC has the first | Leaks, overflows, use after free; about 2 times slower, so usable in CI |
| Allocator statistics | jemalloc, mimalloc, tcmalloc | Cost-free view of size classes and retained memory |
| Visual Studio, Instruments | Windows, Apple | Snapshots with comparison |
| Perfetto `heapprofd`, Android Studio | Android | Sampling of native and Java heaps |
| `perf mem`, `perf c2c` | Linux | Which loads are slow, which lines are contended |

**Finding a leak.** Take a snapshot in a known state, run a repeatable operation (load and unload a level, serve 1,000 requests), return to the same state and take another. Whatever is new and should be gone is a candidate. Repeat the operation: a leak grows with every repetition, and a cache or lazy initialization grows once.

**Not a leak.** Allocators keep freed pages for reuse, so resident memory stays high after a spike. Tune the decay or purge interval before searching for a bug.

## Managed Runtimes

In Java, C#, Go, JavaScript and Python the same layout rules apply, and one more quantity matters: the **allocation rate**. A generational collector pays for the objects that survive, but each allocated byte brings the next collection closer.

- Reuse buffers on hot paths: `ArrayPool<T>` in .NET, `sync.Pool` in Go. Do not pool small objects; the collector handles those well.
- Use value types and flat arrays (`struct` and `Span<T>` in .NET, structs in Go, primitive arrays in Java).
- Match the collector to the target. Low-pause collectors such as ZGC and Shenandoah give up some throughput and memory for pauses below a millisecond.

How collectors work, and what they cost as the heap fills, is in [Garbage collection](../languages/compilers-and-runtimes.html#garbage-collection).

## Asset Memory

In games and media software most memory is content.

### Texture compression

GPUs decode block-compressed textures while sampling, so these formats save memory *and* bandwidth.

| Format | Bits per pixel | 4096 x 4096 | Use |
|--------|----------------:|---:|-----|
| RGBA8, uncompressed | 32 | 64 MB | Reference |
| BC7 | 8 | 16 MB | Color and alpha on desktop and console |
| BC6H | 8 | 16 MB | HDR color |
| BC5 | 8 | 16 MB | Two channels: normal maps |
| BC1, BC4 | 4 | 8 MB | Opaque color; one channel |
| ASTC 4x4 to 12x12 | 8 to 0.89 | 16 to 1.8 MB | Mobile and Apple GPUs, adjustable |

A full mip chain adds a third ($1 + \tfrac14 + \tfrac1{16} + \dots = \tfrac43$) and pays for itself by keeping distant surfaces from reading the largest level. Basis Universal in KTX2 files can be transcoded to either family at load time.

These are *runtime* formats. For disk, a lossless codec goes on top (Zstandard, Oodle, GDeflate); BC7 data encoded with rate-distortion optimization compresses noticeably better.

### Meshes

Deduplicate vertices, reorder them for the vertex cache (the **meshoptimizer** library does this and simplification), use 16-bit indices where a mesh has fewer than 65,536 vertices, and quantize: octahedral normals and 16-bit positions and UVs commonly halve a vertex.

## Streaming and Budgets

When the content does not fit, keep what is visible or about to be, and never wait for storage on the main thread.

```mermaid
flowchart LR
    V["Visibility and<br/>prediction"] --> Q["Priority queue"]
    Q --> IO["Async reads"]
    IO --> DC["Decompress"]
    DC --> R["Resident set"]
    R --> B{"Over budget?"}
    B -->|yes| E["Evict lowest priority;<br/>drop top mips first"]
    E --> R
    P["Memory-pressure<br/>signal"] --> E
```

- **Give every category a budget** (textures, meshes, audio, gameplay) and fail loudly in development when one is exceeded.
- **Make requests cancellable.** The player may turn around before an asset arrives.
- **Drop the top mip before dropping a texture.** The largest level holds three quarters of the bytes and is the least missed.
- **Obey the pressure signals** of the platform. The next step after a warning on a phone is [termination](platform-tuning.html#memory-limits).

## See also

- [CPU Profiling & Tuning](cpu-optimization.html): how to tell that memory is the bottleneck, and false sharing between threads
- [Processes & Memory](../linux/processes-and-memory.html): page faults, reclaim, and the OOM killer
- [GPU Optimization](gpu-optimization.html): the same ideas with thousands of threads
- [Languages & Runtimes](../languages/#where-memory-layout-shows): what an array of points costs in C, Java and Python
