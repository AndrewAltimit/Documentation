---
layout: docs
title: "Optimization: GPU Optimization"
description: "Find which unit limits a frame or a kernel, keep enough work in flight, move fewer bytes, and stop the CPU and GPU from waiting on each other."
permalink: /docs/optimization/gpu-optimization.html
---

A GPU is a throughput machine. It runs thousands of threads and hides the latency of memory by switching between them, where a CPU tries to avoid the latency in the first place. Optimizing for it means four things: find the unit that is saturated, keep enough independent work in flight, move as few bytes as possible, and never let the CPU and GPU take turns. The same reasoning serves graphics (Vulkan, Direct3D 12, Metal) and compute (CUDA, HIP, compute shaders).

## The GPU Execution Model

Threads execute in groups that share one instruction stream. NVIDIA calls the model **SIMT** and the group a **warp**; this page uses its words.

| Vendor | Group | Width | Grouped into |
|--------|-----------|-------|----------------|
| NVIDIA | Warp | 32 | Streaming multiprocessor (SM) |
| AMD RDNA (Radeon) | Wavefront | 32 or 64 | Compute unit |
| AMD CDNA (Instinct) | Wavefront | 64 | Compute unit |
| Apple | SIMD-group | 32 | GPU core |
| Intel Xe | Sub-group | 8, 16 or 32 | Xe core |

A launch or draw becomes a grid of **blocks** (workgroups). Each block is assigned to one SM, split into warps, and stays there until it finishes. In every cycle the SM's schedulers pick a warp that is ready. When one warp waits for memory, another runs, at no cost.

Two consequences drive most of what follows:

1. **Latency is hidden by parallelism.** A load from DRAM takes hundreds of cycles. The SM stays busy only if other warps have something to do in the meantime.
2. **Divergence wastes lanes.** If threads of one warp take different branches, the hardware runs both paths one after the other with some lanes switched off. A branch that is the same for the whole warp costs almost nothing.

Pixel shaders run on the same machinery, in 2 x 2 **quads** so that derivatives can be computed. A triangle that covers one pixel still shades four, which is why very small triangles are expensive.

## GPU Profiling

Work on a GPU is asynchronous and overlapping, so timing it from the CPU misleads. Start with a capture.

| Question | Tool |
|------|-----------|
| Is the GPU idle, and why? | Nsight Systems (NVIDIA), PIX timing captures, Metal System Trace |
| Which pass or draw is expensive, and which unit limits it? | Nsight Graphics GPU Trace, Radeon GPU Profiler, PIX, Xcode Metal debugger, Android Performance Analyzer |
| Why is this compute kernel slow? | Nsight Compute; ROCm Compute Profiler (`rocprof-compute`, formerly Omniperf) for AMD Instinct |
| What exactly did this draw do? | RenderDoc, for inspection and not for timing |
| Which operator of my model takes the time? | PyTorch Profiler |

Always check the timeline first. If it shows gaps, the problem is [synchronization](#cpu-gpu-synchronization) or submission, and no shader change will help.

## Identifying the Bottleneck

Units work in parallel, so the one that is busiest sets the time. Relieving any other changes nothing.

| Bound | Symptoms | Typical fixes |
|-------|----------|---------------|
| **Pixels, fill rate** | Time scales with resolution; high overdraw | Depth prepass, front-to-back order, cheaper pixel shaders, [upscaling](platform-tuning.html#dynamic-resolution), variable-rate shading |
| **Geometry** | Time scales with triangles and not with resolution | LOD, culling, meshlets |
| **Bandwidth** | DRAM traffic near peak | Compressed textures, mipmaps, smaller render targets, fused passes |
| **Shader math** | ALU use near peak | Simpler math, earlier stages, lower precision |
| **Latency** | Nothing near peak, warps stalled on memory | More warps or more independent work per thread |
| **CPU, submission** | GPU idle between bursts | Batching, indirect draws, multithreaded recording |

Without a profiler, three experiments separate most cases. Halve the resolution: if the time barely moves, look at geometry or the CPU. Replace a suspect pixel shader by a flat color. Switch off one pass at a time.

### The Roofline Model

For compute kernels, one number decides between "limited by math" and "limited by memory". The **arithmetic intensity** $I$ is the useful work per byte moved to or from DRAM. Performance is bounded by two roofs:

$$
P \le \min\left(P_{\text{peak}},\; I \times B_{\text{peak}}\right)
$$

They meet at the ridge $I^{\ast} = P_{\text{peak}} / B_{\text{peak}}$. Kernels to its left are memory-bound and those to its right compute-bound.

<figure class="fig">
<svg viewBox="0 0 720 350" role="img" aria-label="Roofline of an NVIDIA H100: attainable FP32 performance against arithmetic intensity, log-log">
  <path class="grid" d="M74 267.8L700 267.8"/>
  <text class="t2" x="66" y="271.8" text-anchor="end">0.1</text>
  <path class="grid" d="M74 194.2L700 194.2"/>
  <text class="t2" x="66" y="198.2" text-anchor="end">1</text>
  <path class="grid" d="M74 120.6L700 120.6"/>
  <text class="t2" x="66" y="124.6" text-anchor="end">10</text>
  <path class="grid" d="M74 47L700 47"/>
  <text class="t2" x="66" y="51" text-anchor="end">100</text>
  <path class="axis" d="M161.5 290L161.5 295"/>
  <text class="t2" x="161.5" y="310" text-anchor="middle">0.1</text>
  <path class="axis" d="M286.7 290L286.7 295"/>
  <text class="t2" x="286.7" y="310" text-anchor="middle">1</text>
  <path class="axis" d="M411.9 290L411.9 295"/>
  <text class="t2" x="411.9" y="310" text-anchor="middle">10</text>
  <path class="axis" d="M537.1 290L537.1 295"/>
  <text class="t2" x="537.1" y="310" text-anchor="middle">100</text>
  <path class="axis" d="M662.3 290L662.3 295"/>
  <text class="t2" x="662.3" y="310" text-anchor="middle">1,000</text>
  <path class="axis" d="M74 34V290H700"/>
  <text class="t2" x="387" y="330" text-anchor="middle">arithmetic intensity: floating-point operations per byte moved (log scale)</text>
  <text class="t2" x="28" y="22">TFLOP/s (log scale)</text>
  <path class="s1" d="M74 280.6L449.6 59.8L700 59.8"/>
  <path class="edge dash" d="M449.6 59.8L449.6 290"/>
  <text class="t2" x="456.6" y="282">ridge: 20 FLOP/byte</text>
  <text class="th" x="509.3" y="50.8">compute roof, 67 TFLOP/s</text>
  <text class="th" x="271.1" y="133.9" text-anchor="end">memory roof, 3.35 TB/s</text>
  <circle class="f2" cx="151.6" cy="235" r="5.5"/>
  <text class="t2" x="163.6" y="240">c = a + b: 1 FLOP per 12 bytes: 0.28 TFLOP/s</text>
  <circle class="f2" cx="641.6" cy="59.8" r="5.5"/>
  <text class="t2" x="641.6" y="81.8" text-anchor="middle">4096 x 4096 matrix product</text>
</svg>
<figcaption>Roofline for an H100 SXM using ordinary FP32 units. The elementwise add can reach 0.28 TFLOP/s, 0.4% of the peak, however well it is written. A square matrix product of side <em>n</em> does 2<em>n</em>³ operations on 12<em>n</em>² bytes, an ideal intensity of <em>n</em>/6, and lies far to the right of the ridge. Real kernels fall below the roof; the roof above them says which resource to work on.</figcaption>
</figure>

A memory-bound kernel improves only by moving fewer bytes for the same work. The main tool is **fusion**: compute `c = a + b` inside the kernel that produced `a`, and neither `a` nor its reload touches DRAM. The model works for CPUs too, with their own two numbers.

## Occupancy

**Occupancy** is the number of warps resident on an SM as a share of the maximum. Whichever per-SM resource runs out first sets it: registers, shared memory, or the block limit.

| Compute capability | Examples | Max warps | Max threads | 32-bit registers per SM |
|--------------------|----------|---:|---:|---:|
| 8.0 | A100 | 64 | 2,048 | 65,536 |
| 8.6, 8.9 | RTX 30 and 40 series | 48 | 1,536 | 65,536 |
| 9.0 | H100, H200 | 64 | 2,048 | 65,536 |
| 10.0 | B200 | 64 | 2,048 | 65,536 |
| 12.0 | RTX 50 series | 48 | 1,536 | 65,536 |

Registers are the usual limit. A warp needs $32 \times$ (registers per thread), and whole blocks are allocated at once.

<figure class="fig">
<svg viewBox="0 0 720 320" role="img" aria-label="Resident warps against registers per thread, a staircase falling from 64">
  <path class="grid" d="M64 260L560 260"/>
  <text class="t2" x="56" y="264" text-anchor="end">0</text>
  <path class="grid" d="M64 208.3L560 208.3"/>
  <text class="t2" x="56" y="212.3" text-anchor="end">16</text>
  <path class="grid" d="M64 156.7L560 156.7"/>
  <text class="t2" x="56" y="160.7" text-anchor="end">32</text>
  <path class="grid" d="M64 105L560 105"/>
  <text class="t2" x="56" y="109" text-anchor="end">48</text>
  <path class="grid" d="M64 53.4L560 53.4"/>
  <text class="t2" x="56" y="57.4" text-anchor="end">64</text>
  <path class="axis" d="M112.2 260L112.2 265"/>
  <text class="t2" x="112.2" y="280" text-anchor="middle">32</text>
  <path class="axis" d="M176.5 260L176.5 265"/>
  <text class="t2" x="176.5" y="280" text-anchor="middle">64</text>
  <path class="axis" d="M240.7 260L240.7 265"/>
  <text class="t2" x="240.7" y="280" text-anchor="middle">96</text>
  <path class="axis" d="M305 260L305 265"/>
  <text class="t2" x="305" y="280" text-anchor="middle">128</text>
  <path class="axis" d="M433.5 260L433.5 265"/>
  <text class="t2" x="433.5" y="280" text-anchor="middle">192</text>
  <path class="axis" d="M560 260L560 265"/>
  <text class="t2" x="560" y="280" text-anchor="middle">255</text>
  <path class="axis" d="M64 34V260H560"/>
  <text class="t2" x="312" y="300" text-anchor="middle">registers per thread</text>
  <text class="t2" x="18" y="22">resident warps per SM</text>
  <path class="s1" d="M64 53.4L80.1 53.4L80.1 53.4L96.1 53.4L96.1 53.4L112.2 53.4L112.2 53.4L128.3 53.4L128.3 105L144.3 105L144.3 130.9L160.4 130.9L160.4 156.7L176.5 156.7L176.5 156.7L192.5 156.7L192.5 182.5L208.6 182.5L208.6 182.5L224.6 182.5L224.6 208.3L240.7 208.3L240.7 208.3L256.8 208.3L256.8 208.3L272.8 208.3L272.8 208.3L288.9 208.3L288.9 208.3L305 208.3L305 208.3L321 208.3L321 234.2L337.1 234.2L337.1 234.2L353.2 234.2L353.2 234.2L369.2 234.2L369.2 234.2L385.3 234.2L385.3 234.2L401.4 234.2L401.4 234.2L417.4 234.2L417.4 234.2L433.5 234.2L433.5 234.2L449.6 234.2L449.6 234.2L465.6 234.2L465.6 234.2L481.7 234.2L481.7 234.2L497.7 234.2L497.7 234.2L513.8 234.2L513.8 234.2L529.9 234.2L529.9 234.2L545.9 234.2L545.9 234.2L560 234.2"/>
  <circle class="f2" cx="112.2" cy="53.4" r="4.5"/>
  <text class="t2" x="122.2" y="44.4">32 registers: 64 warps</text>
  <circle class="f2" cx="128.3" cy="105" r="4.5"/>
  <text class="t2" x="138.3" y="97">40 registers: 48 warps</text>
  <circle class="f2" cx="305" cy="208.3" r="4.5"/>
  <text class="t2" x="315" y="200.3">128 registers: 16 warps</text>
  <text class="th" x="568" y="238.2">blocks of 256 threads</text>
</svg>
<figcaption>Warps that fit in one Hopper SM (65,536 registers) when threads come in blocks of 256, that is 8 warps at a time, and registers are allocated in groups of 8. Only whole blocks fit, so the curve is a staircase: eight more registers per thread can evict a quarter of the resident work.</figcaption>
</figure>

**Worked example** (Hopper, blocks of 256 threads). At 32 registers per thread a block takes $256 \times 32 = 8{,}192$ registers, so 8 blocks fit: 64 warps, the maximum. A small code change raises usage to 40. A block now takes 10,240, only 6 fit, and occupancy drops to 48 warps, or 75%.

**Higher is not always better.** Occupancy is a means of covering latency. Once enough warps are resident, more add nothing, and forcing register use down can cause spills to memory that cost more. Tuned matrix-multiply kernels run at *low* occupancy on purpose: each thread keeps many registers and several independent operations in flight. Judge by the stall reasons, not by the percentage.

If stalls say that latency is the problem: shorten the lives of values, split very large kernels, use block sizes that are multiples of 32 and divide the limit evenly, and issue independent loads before the first use.

## Memory Access

### Coalescing

On NVIDIA GPUs, memory moves in 32-byte **sectors**, four to a 128-byte line. The requests of one warp are merged, so what counts is how many different sectors its 32 threads touch.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 300" role="img" aria-label="Sectors fetched by a warp of threads for contiguous and for strided access">
  <text class="th" x="20" y="20">Contiguous: thread t reads element t</text>
  <rect class="w1" x="20" y="56" width="41" height="30"/>
  <rect class="w1" x="61" y="56" width="41" height="30"/>
  <rect class="w1" x="102" y="56" width="41" height="30"/>
  <rect class="w1" x="143" y="56" width="41" height="30"/>
  <path class="axis" d="M20 56h164v30h-164Z"/>
  <rect class="box" x="192" y="56" width="41" height="30"/>
  <rect class="box" x="233" y="56" width="41" height="30"/>
  <rect class="box" x="274" y="56" width="41" height="30"/>
  <rect class="box" x="315" y="56" width="41" height="30"/>
  <path class="axis" d="M192 56h164v30h-164Z"/>
  <rect class="box" x="364" y="56" width="41" height="30"/>
  <rect class="box" x="405" y="56" width="41" height="30"/>
  <rect class="box" x="446" y="56" width="41" height="30"/>
  <rect class="box" x="487" y="56" width="41" height="30"/>
  <path class="axis" d="M364 56h164v30h-164Z"/>
  <rect class="box" x="536" y="56" width="41" height="30"/>
  <rect class="box" x="577" y="56" width="41" height="30"/>
  <rect class="box" x="618" y="56" width="41" height="30"/>
  <rect class="box" x="659" y="56" width="41" height="30"/>
  <path class="axis" d="M536 56h164v30h-164Z"/>
  <text class="t2" x="20" y="108">32 threads, 4 sectors, 128 bytes moved, 128 used</text>
  <path class="edge" d="M30.2 40L30.2 48"/>
  <path class="head" d="M30.2 54L33.7 45.7L26.7 45.7Z"/>
  <path class="edge" d="M50.7 40L50.7 48"/>
  <path class="head" d="M50.7 54L54.2 45.7L47.2 45.7Z"/>
  <path class="edge" d="M71.2 40L71.2 48"/>
  <path class="head" d="M71.2 54L74.7 45.7L67.7 45.7Z"/>
  <path class="edge" d="M91.7 40L91.7 48"/>
  <path class="head" d="M91.7 54L95.2 45.7L88.2 45.7Z"/>
  <path class="edge" d="M112.2 40L112.2 48"/>
  <path class="head" d="M112.2 54L115.7 45.7L108.7 45.7Z"/>
  <path class="edge" d="M132.7 40L132.7 48"/>
  <path class="head" d="M132.7 54L136.2 45.7L129.2 45.7Z"/>
  <path class="edge" d="M153.2 40L153.2 48"/>
  <path class="head" d="M153.2 54L156.7 45.7L149.7 45.7Z"/>
  <path class="edge" d="M173.7 40L173.7 48"/>
  <path class="head" d="M173.7 54L177.2 45.7L170.2 45.7Z"/>
  <text class="th" x="20" y="140">Strided: thread t reads element 16 t (first 8 of 32 threads shown)</text>
  <rect class="w2" x="20" y="176" width="41" height="30"/>
  <rect class="f1" x="20" y="176" width="5.1" height="30"/>
  <rect class="box" x="61" y="176" width="41" height="30"/>
  <rect class="w2" x="102" y="176" width="41" height="30"/>
  <rect class="f1" x="102" y="176" width="5.1" height="30"/>
  <rect class="box" x="143" y="176" width="41" height="30"/>
  <path class="axis" d="M20 176h164v30h-164Z"/>
  <rect class="w2" x="192" y="176" width="41" height="30"/>
  <rect class="f1" x="192" y="176" width="5.1" height="30"/>
  <rect class="box" x="233" y="176" width="41" height="30"/>
  <rect class="w2" x="274" y="176" width="41" height="30"/>
  <rect class="f1" x="274" y="176" width="5.1" height="30"/>
  <rect class="box" x="315" y="176" width="41" height="30"/>
  <path class="axis" d="M192 176h164v30h-164Z"/>
  <rect class="w2" x="364" y="176" width="41" height="30"/>
  <rect class="f1" x="364" y="176" width="5.1" height="30"/>
  <rect class="box" x="405" y="176" width="41" height="30"/>
  <rect class="w2" x="446" y="176" width="41" height="30"/>
  <rect class="f1" x="446" y="176" width="5.1" height="30"/>
  <rect class="box" x="487" y="176" width="41" height="30"/>
  <path class="axis" d="M364 176h164v30h-164Z"/>
  <rect class="w2" x="536" y="176" width="41" height="30"/>
  <rect class="f1" x="536" y="176" width="5.1" height="30"/>
  <rect class="box" x="577" y="176" width="41" height="30"/>
  <rect class="w2" x="618" y="176" width="41" height="30"/>
  <rect class="f1" x="618" y="176" width="5.1" height="30"/>
  <rect class="box" x="659" y="176" width="41" height="30"/>
  <path class="axis" d="M536 176h164v30h-164Z"/>
  <text class="t2" x="20" y="228">32 threads, 32 sectors, 1,024 bytes moved, 128 used</text>
  <path class="edge" d="M23 160L23 168"/>
  <path class="head" d="M23 174L26.5 165.7L19.5 165.7Z"/>
  <path class="edge" d="M105 160L105 168"/>
  <path class="head" d="M105 174L108.5 165.7L101.5 165.7Z"/>
  <path class="edge" d="M195 160L195 168"/>
  <path class="head" d="M195 174L198.5 165.7L191.5 165.7Z"/>
  <path class="edge" d="M277 160L277 168"/>
  <path class="head" d="M277 174L280.5 165.7L273.5 165.7Z"/>
  <path class="edge" d="M367 160L367 168"/>
  <path class="head" d="M367 174L370.5 165.7L363.5 165.7Z"/>
  <path class="edge" d="M449 160L449 168"/>
  <path class="head" d="M449 174L452.5 165.7L445.5 165.7Z"/>
  <path class="edge" d="M539 160L539 168"/>
  <path class="head" d="M539 174L542.5 165.7L535.5 165.7Z"/>
  <path class="edge" d="M621 160L621 168"/>
  <path class="head" d="M621 174L624.5 165.7L617.5 165.7Z"/>
  <rect class="w1" x="20" y="262" width="18" height="16"/>
  <text class="t2" x="44" y="275">fetched and used</text>
  <rect class="w2" x="180" y="262" width="18" height="16"/>
  <text class="t2" x="204" y="275">fetched and thrown away</text>
  <text class="t2" x="390" y="275">outlined groups: 128-byte lines of four 32-byte sectors</text>
</svg>
<figcaption>GPU memory moves in 32-byte sectors. A warp whose threads read neighboring words shares four of them. With a stride of 64 bytes every thread drags in a sector of its own and uses an eighth of it, so the kernel gets one eighth of the bandwidth.</figcaption>
</figure>

So **structure of arrays** matters even more here than [on the CPU](memory-optimization.html#aos-vs-soa). With an array of structures, neighboring threads read one field at a stride of the whole struct.

```cpp
// AoS: thread t reads particles[t].position, strided by sizeof(Particle)
struct Particle { float3 position; float3 velocity; float4 color; float mass; };

// SoA: thread t reads positions[t], contiguous
struct Particles { float3* positions; float3* velocities; float4* colors; float* masses; };
```

- Let the fastest-varying thread index walk the contiguous dimension: along rows for a row-major array.
- Sample textures with mipmaps. Reading a large texture from far away without them touches a new line for every pixel.

### Shared Memory and Bank Conflicts

**Shared memory** (`groupshared`, threadgroup memory, LDS) is a fast scratchpad for one block. The standard pattern: load a tile with coalesced reads, synchronize, then read it in any order.

It has 32 banks of 4 bytes, and two threads of a warp that want different words in the same bank must take turns. A transpose shows both problems and their cure:

```cpp
constexpr int TILE = 32;

// in: rows x cols, row-major; out: cols x rows. Launch with blockDim = (32, 8).
__global__ void transpose(float* __restrict__ out, const float* __restrict__ in,
                          int rows, int cols) {
    // One extra column shifts each row by a bank, so reading a column
    // touches 32 different banks and not the same one 32 times.
    __shared__ float tile[TILE][TILE + 1];

    int x = blockIdx.x * TILE + threadIdx.x;       // column in `in`
    int y = blockIdx.y * TILE + threadIdx.y;       // row in `in`
    for (int j = 0; j < TILE; j += blockDim.y)     // coalesced read along rows
        if (x < cols && y + j < rows)
            tile[threadIdx.y + j][threadIdx.x] = in[(y + j) * cols + x];

    __syncthreads();

    x = blockIdx.y * TILE + threadIdx.x;           // column in `out`
    y = blockIdx.x * TILE + threadIdx.y;           // row in `out`
    for (int j = 0; j < TILE; j += blockDim.y)     // coalesced write along rows
        if (x < rows && y + j < cols)
            out[(y + j) * rows + x] = tile[threadIdx.x][threadIdx.y + j];
}
```

A naive transpose reads along rows and writes down columns, so one of its two memory streams is always strided. Here both are contiguous and the turning happens on the chip. The padding column is the same trick as the padded rows in the [cache lab](memory-optimization.html#the-memory-hierarchy).

## Draw Calls and GPU-Driven Rendering

Each draw costs CPU time for state, bindings and encoding. Explicit APIs made draws much cheaper and allow recording on several threads, but tens of thousands of small draws still leave the GPU waiting.

| Technique | What it does | Best for |
|-----------|-------------|----------|
| Static batching | Merge meshes that share a material | Level geometry |
| Instancing | One draw, many copies with per-instance data | Foliage, crowds, debris |
| Bindless resources | Index textures from one large table | Removing state changes between draws |
| Multi-draw indirect | The GPU reads draw arguments from a buffer | Many different meshes in one call |
| GPU culling | A compute pass writes those arguments | Large scenes |
| Mesh shaders | Compute-like stages emit small clusters of triangles | Fine-grained culling and LOD |

The end of this road is **GPU-driven rendering**: the scene lives in GPU buffers, a compute pass culls it and writes one indirect draw, and the CPU's work no longer depends on the number of objects.

```mermaid
flowchart LR
    A["Scene buffer"] --> B["Compute:<br/>frustum + occlusion cull"]
    B --> C["Draw arguments"]
    C --> D["One indirect draw"]
    D --> E["Depth buffer"]
    E -->|"depth pyramid for the next frame"| B
```

Where the CPU still issues draws, sort them by the cost of the state change: render target, then pipeline, then material. Details of culling, LOD and Nanite are in [Performance Techniques](../graphics/3d-rendering.html#performance-techniques).

## Shader Optimization

A pixel shader runs millions of times per frame, so small savings multiply.

- **Keep warps coherent.** Branches on constants are cheap, and so are branches where whole screen regions agree. For long divergent branches, sort or bin the work so that each warp sees one case. Ray tracers do this by material.
- **Move work earlier.** Per draw on the CPU, slowly varying terms in the vertex shader, and per pixel only what must be.
- **Use 16-bit floats** for colors, normals and modest ranges. They can double the arithmetic rate and halve register use, which raises occupancy. Keep positions and depth in 32 bits. Desktop OpenGL ignores `mediump`; use explicit 16-bit types.
- **Avoid chains of dependent fetches**, where one texture provides the coordinates for the next. Their latencies add.
- **Read the generated code** (Radeon GPU Analyzer, Nsight, Xcode) before rewriting math. The compiler has already folded constants and turned `pow(x, 2.0)` into a multiply.

The [cost model for shaders](../graphics/shaders.html#performance) goes further into permutations and platform differences.

## Compute and ML Workloads

- **Use the matrix units.** Tensor cores multiply in FP16, BF16 or FP8 (FP4 on Blackwell) many times faster than the ordinary units do in FP32. An H100 does about 67 TFLOP/s in FP32 and close to 1,000 in FP16.
- **Fuse.** Chains of elementwise operations are memory-bound. `torch.compile`, XLA and Triton fuse them. FlashAttention is the famous case done by hand: it computes attention in tiles and never writes the full attention matrix to DRAM.
- **Cut launch overhead.** A launch costs several microseconds. Thousands of tiny kernels are launch-bound; CUDA Graphs record a sequence once and replay it with one call.
- **Overlap transfers.** Pinned host memory and asynchronous copies let the next batch arrive while the current one computes.
- **Batch.** Small batches leave lanes empty. Throughput rises almost in proportion until a roof is reached.

Quantization, pruning and distillation are in [Model Compression](../ai-ml/model-compression.html); batching for language models is in [Inference & Serving](../llm/inference.html).

## CPU-GPU Synchronization

The CPU records commands that the GPU executes later, normally one or two frames behind. Both run at full speed only while neither waits. The classic mistake is a **readback**: asking for a result and needing it immediately.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 300" role="img" aria-label="Timelines of CPU and GPU with immediate readback and with two frames in flight">
  <text class="th" x="20" y="20">Readback every frame: 20 ms per frame</text>
  <text class="t2" x="20" y="52">CPU</text>
  <path class="grid" d="M62 62L700 62"/>
  <rect class="w1" x="62" y="32" width="79.4" height="28" rx="2"/>
  <text class="t2" x="101.7" y="51" text-anchor="middle">frame 1</text>
  <rect class="box" x="141.4" y="32" width="119" height="28" rx="2"/>
  <text class="t2" x="200.9" y="51" text-anchor="middle">wait</text>
  <rect class="w2" x="260.4" y="32" width="79.4" height="28" rx="2"/>
  <text class="t2" x="300.1" y="51" text-anchor="middle">frame 2</text>
  <rect class="box" x="339.8" y="32" width="119" height="28" rx="2"/>
  <text class="t2" x="399.3" y="51" text-anchor="middle">wait</text>
  <rect class="w3" x="458.8" y="32" width="79.4" height="28" rx="2"/>
  <text class="t2" x="498.5" y="51" text-anchor="middle">frame 3</text>
  <rect class="box" x="538.2" y="32" width="119" height="28" rx="2"/>
  <text class="t2" x="597.7" y="51" text-anchor="middle">wait</text>
  <text class="t2" x="20" y="88">GPU</text>
  <path class="grid" d="M62 98L700 98"/>
  <rect class="w1" x="141.4" y="68" width="119" height="28" rx="2"/>
  <text class="t2" x="200.9" y="87" text-anchor="middle">frame 1</text>
  <rect class="w2" x="339.8" y="68" width="119" height="28" rx="2"/>
  <text class="t2" x="399.3" y="87" text-anchor="middle">frame 2</text>
  <rect class="w3" x="538.2" y="68" width="119" height="28" rx="2"/>
  <text class="t2" x="597.7" y="87" text-anchor="middle">frame 3</text>
  <text class="t2" x="62" y="118">The CPU reads the result at once, so it waits for the GPU, and then the GPU waits for the CPU.</text>
  <text class="th" x="20" y="164">Results read later, frames overlap: 12 ms per frame</text>
  <text class="t2" x="20" y="196">CPU</text>
  <path class="grid" d="M62 206L700 206"/>
  <rect class="w1" x="62" y="176" width="79.4" height="28" rx="2"/>
  <text class="t2" x="101.7" y="195" text-anchor="middle">frame 1</text>
  <rect class="w2" x="141.4" y="176" width="79.4" height="28" rx="2"/>
  <text class="t2" x="181" y="195" text-anchor="middle">frame 2</text>
  <rect class="box" x="220.7" y="176" width="39.7" height="28" rx="2"/>
  <text class="t2" x="240.6" y="195" text-anchor="middle">wait</text>
  <rect class="w3" x="260.4" y="176" width="79.4" height="28" rx="2"/>
  <text class="t2" x="300.1" y="195" text-anchor="middle">frame 3</text>
  <rect class="box" x="339.8" y="176" width="39.7" height="28" rx="2"/>
  <text class="t2" x="359.6" y="195" text-anchor="middle">wait</text>
  <rect class="w4" x="379.4" y="176" width="79.4" height="28" rx="2"/>
  <text class="t2" x="419.1" y="195" text-anchor="middle">frame 4</text>
  <rect class="box" x="458.8" y="176" width="39.7" height="28" rx="2"/>
  <text class="t2" x="478.6" y="195" text-anchor="middle">wait</text>
  <rect class="w1" x="498.5" y="176" width="79.4" height="28" rx="2"/>
  <text class="t2" x="538.2" y="195" text-anchor="middle">frame 5</text>
  <rect class="box" x="577.8" y="176" width="39.7" height="28" rx="2"/>
  <text class="t2" x="597.7" y="195" text-anchor="middle">wait</text>
  <rect class="w2" x="617.5" y="176" width="79.4" height="28" rx="2"/>
  <text class="t2" x="657.2" y="195" text-anchor="middle">frame 6</text>
  <text class="t2" x="20" y="232">GPU</text>
  <path class="grid" d="M62 242L700 242"/>
  <rect class="w1" x="141.4" y="212" width="119" height="28" rx="2"/>
  <text class="t2" x="200.9" y="231" text-anchor="middle">frame 1</text>
  <rect class="w2" x="260.4" y="212" width="119" height="28" rx="2"/>
  <text class="t2" x="319.9" y="231" text-anchor="middle">frame 2</text>
  <rect class="w3" x="379.4" y="212" width="119" height="28" rx="2"/>
  <text class="t2" x="439" y="231" text-anchor="middle">frame 3</text>
  <rect class="w4" x="498.5" y="212" width="119" height="28" rx="2"/>
  <text class="t2" x="558" y="231" text-anchor="middle">frame 4</text>
  <rect class="w1" x="617.5" y="212" width="79.4" height="28" rx="2"/>
  <text class="t2" x="657.2" y="231" text-anchor="middle">frame 5</text>
  <text class="t2" x="62" y="262">The GPU never idles after the first frame. The fence makes the CPU wait only when it is a frame ahead.</text>
</svg>
<figcaption>The same work, 8 ms of CPU and 12 ms of GPU per frame, drawn to scale over 64 ms. An immediate readback turns the larger of the two costs into their sum.</figcaption>
</figure>

Ways to avoid it:

- **Read late.** Copy results into a ring of staging buffers and read each one two or three frames later, when its fence has signaled.
- **Keep results on the GPU.** With indirect draws, the count of visible objects never needs to reach the CPU.
- **Never write what the GPU may still read.** Keep one copy of each dynamic buffer per frame in flight.

| Primitive | Orders | Notes |
|-----------|-------------|-------|
| Fence | GPU before CPU | Wait only when about to reuse a resource |
| Semaphore | Queue before queue | No CPU involvement; timeline semaphores are core since Vulkan 1.2 |
| Barrier | Pass before pass in one queue | An over-broad barrier drains the GPU. Name the exact stages and batch them |

**Async compute** runs compute work on a second queue, on top of graphics passes that leave the arithmetic units idle. Shadow maps are the usual partner because they are limited by rasterization. It gains nothing when both want the same unit.

**Frames in flight** trade latency for throughput. Each queued frame adds a frame of input lag. NVIDIA Reflex, AMD Anti-Lag and Intel XeLL shorten the queue when the GPU is the bottleneck.

## See also

- [3D Graphics & Rendering](../graphics/3d-rendering.html): the pipeline these techniques act on
- [Memory Optimization](memory-optimization.html): texture formats, streaming and budgets
- [Platform-Specific Tuning](platform-tuning.html): tile-based GPUs, consoles and upscalers
- [Model optimization for generative AI](../ai-ml/optimization-guide.html): the same principles in inference
