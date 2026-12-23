---
layout: docs
title: "Game Dev: Procedural Content Generation"
description: "How seeds, noise, constraints and graphs become terrain, caves, plants and dungeons, and how to keep the results playable."
permalink: /docs/gamedev/procedural-generation.html
---

Procedural content generation (PCG) builds terrain, levels, plants, items or quests with an algorithm instead of by hand. It trades direct control for variety and scale: a seed and a few kilobytes of code can expand into a planet. The hard part is not producing variety, which any random number generator will do, but controlling its statistics so that every output is playable and few feel alike.

Most generators follow the same pipeline: a seed drives a base signal (noise or random samples), rules shape it into structure, the result is interpreted as playable content, and a validation step rejects or repairs anything unplayable.

```mermaid
flowchart LR
    S["Seed<br/>(world seed + coordinates)"] --> B["Base signal<br/>noise, random samples"]
    B --> R["Rules and constraints<br/>fractals, automata, grammars, WFC"]
    R --> I["Interpretation<br/>heightmap to mesh, tiles to rooms,<br/>points to trees"]
    I --> V{"Validate<br/>reachable? fair? in budget?"}
    V -- "pass" --> O[Content]
    V -- "fail: repair or reseed" --> R
```

## Why Generate Content

| Goal | What PCG provides | Examples |
|------|-------------------|----------|
| Replayability | A different layout every run | *Spelunky*, *The Binding of Isaac*, *Dead Cells*, roguelikes generally |
| Scale | More content than could be authored | *Minecraft*, *No Man's Sky*, *Elite Dangerous* |
| Compression | Tiny data expands into large worlds | *.kkrieger* (a 96 KB 3D shooter, 2004), the demoscene |
| Variety | Non-repeating textures, foliage, crowds | SpeedTree, Substance Designer, Houdini pipelines |
| Production speed | Artists direct generators instead of placing every asset | Unreal PCG Framework, Houdini Engine scattering |
| Adaptivity | Content tuned to the player at runtime | Director systems, mission generators |

The central tension is **control versus randomness**. Pure randomness has unlimited variety and no meaning; pure authoring has meaning and no variety. PCG sits between them, shaping randomness with structure and constraints. Many successful games mix the two: *Spelunky* and *Dead Cells* assemble hand-authored rooms or tiles along procedurally chosen layouts, keeping local quality high while varying the whole.

## Seeding and Determinism

A **pseudo-random number generator (PRNG)** maps an integer seed deterministically to a stream of numbers. The same seed reproduces the same stream, which makes seed codes shareable between players and generation bugs reproducible.

### Choosing a PRNG

C's `rand()` and many language defaults are poor choices: short periods, weak low bits, and hidden global state shared with the rest of the program. Generators need an explicit, fast, well-distributed PRNG whose state you own. Common choices are the **PCG** family (permuted congruential generators), **xoshiro256\*\*** / **xoshiro128+**, and **SplitMix64**, which is also used to seed the others:

```python
MASK64 = (1 << 64) - 1

def splitmix64(state):
    """One SplitMix64 step. Returns (random_u64, new_state)."""
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return z ^ (z >> 31), state
```

The same algorithm must run on every platform. C++ `std::mt19937` is fully specified, but `std::uniform_int_distribution` and the other standard distributions are implementation-defined, so the same seed can give different results on different standard libraries. Write your own range mapping when results must match across platforms.

### Positional (Hierarchical) Seeding

Large worlds need **positional determinism**: chunk (10, 7) must generate identically whether it is visited first or last. Rather than drawing from one sequential stream, derive each chunk's or feature's seed by **hashing the world seed together with its coordinates**, then run a local PRNG from that seed:

```python
def mix64(z):
    """SplitMix64 finalizer: a strong 64-bit integer hash."""
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return z ^ (z >> 31)

def position_seed(world_seed, x, y, salt=0):
    h = mix64(world_seed ^ salt)
    h = mix64(h ^ (x & MASK64))
    h = mix64(h ^ (y & MASK64))
    return h
```

The `salt` separates independent decisions at the same position (terrain, ore, vegetation), so changing how trees are placed does not reshuffle every ore deposit. This gives **order-independent, position-addressable** randomness: whether a feature exists at a location can be decided by hashing its coordinates, without generating its neighbors. Coordinate hashes are also the basis of the noise functions below.

Avoid ad-hoc combiners such as `h ^= v + 0x9e3779b9 + (h << 6) + (h >> 2)` (from Boost's `hash_combine`) for this purpose: they are designed for hash tables, not statistical quality, and produce visible correlations between neighboring coordinates.

### Determinism Pitfalls

- **Floating point.** Results can differ across CPUs, compilers, and flags (x87 versus SSE, fused multiply-add contraction, `-ffast-math`, transcendental functions in different math libraries). Where results must match exactly, such as lockstep multiplayer or shared seeds across platforms, use integer or fixed-point math, or pin compiler floating-point behavior and avoid platform `sin`/`exp`.
- **Iteration order.** Iterating a hash map or set in unspecified order desynchronizes generation. Sort, or use ordered containers.
- **Conditional consumption.** If one branch draws random numbers and another does not, every later draw shifts. Use a separate stream per feature (positional seeding makes this natural).
- **Parallelism.** Threads drawing from a shared generator produce schedule-dependent results. Give each job its own seeded stream.
- **Version drift.** Changing any generator code changes what existing seeds produce, which is why a *Minecraft* seed gives a different world after a major terrain update. Games that promise stable seeds must keep old generator versions available.

## Noise Functions

**Coherent noise** is a function $\text{noise}(x, y, \ldots)$ that looks random but is smooth: nearby inputs give nearby outputs. The smoothness makes it usable as terrain height, density, or texture without single-sample spikes.

### Value Noise

Assign a pseudo-random value to each integer lattice point (by hashing its coordinates) and interpolate between them:

```python
def value_noise_1d(x, seed):
    x0 = math.floor(x)
    t = x - x0
    v0 = hash_to_unit(x0, seed)        # deterministic value in [0, 1)
    v1 = hash_to_unit(x0 + 1, seed)
    return lerp(v0, v1, fade(t))
```

The interpolation curve matters. Linear interpolation leaves visible creases at lattice lines because the derivative is discontinuous there. The cubic smoothstep makes the first derivative continuous:

$$
s(t) = 3t^2 - 2t^3
$$

Perlin's quintic fade also makes the second derivative continuous, which matters when normals or lighting are derived from the height field:

$$
s(t) = 6t^5 - 15t^4 + 10t^3
$$

Value noise is cheap but blobby, with features visibly aligned to the grid.

### Perlin (Gradient) Noise

Perlin noise (Ken Perlin, 1985; "improved noise," 2002) stores a pseudo-random **gradient vector** at each lattice point instead of a value. Each corner contributes the dot product of its gradient with the offset from that corner to the sample point, and the contributions are blended with the fade curve. For a 2D sample $p$ in a cell with corners $c$:

$$
n_c = g(c) \cdot (p - c)
$$

$$
n(p) = \text{lerp}\big(\text{lerp}(n_{00}, n_{10}, s(u)),\ \text{lerp}(n_{01}, n_{11}, s(u)),\ s(v)\big)
$$

where $u, v$ are the fractional coordinates within the cell. Noise is exactly zero at every lattice point, which removes value noise's blobs and gives features a more consistent size, but a slight **axis-aligned bias** remains.

```python
def perlin2d(x, y, perm, grad):
    xi, yi = math.floor(x) & 255, math.floor(y) & 255
    xf, yf = x - math.floor(x), y - math.floor(y)
    u, v = fade(xf), fade(yf)                     # quintic fade

    # perm is a shuffled 0..255 table repeated twice (512 entries)
    aa = perm[perm[xi] + yi]
    ab = perm[perm[xi] + yi + 1]
    ba = perm[perm[xi + 1] + yi]
    bb = perm[perm[xi + 1] + yi + 1]

    n00 = dot(grad[aa % len(grad)], (xf,     yf))
    n10 = dot(grad[ba % len(grad)], (xf - 1, yf))
    n01 = dot(grad[ab % len(grad)], (xf,     yf - 1))
    n11 = dot(grad[bb % len(grad)], (xf - 1, yf - 1))

    return lerp(lerp(n00, n10, u), lerp(n01, n11, u), v)   # roughly in [-0.7, 0.7] in 2D
```

The permutation table repeats every 256 units; hashing coordinates with a function like `mix64` instead gives a non-repeating domain and lets the seed change the pattern.

### Simplex and OpenSimplex2

Simplex noise (Perlin, 2001) tessellates space into **simplices** (triangles in 2D, tetrahedra in 3D) instead of hypercubes. An $n$-dimensional hypercube has $2^n$ corners; a simplex has $n + 1$:

$$
\text{corners}_{\text{Perlin}} = 2^n \qquad \text{corners}_{\text{simplex}} = n + 1
$$

That is 8 versus 4 corners in 3D and 16 versus 5 in 4D. Each corner's contribution is a radially symmetric kernel rather than a separable interpolation, which removes the axis-aligned bias and gives a continuous gradient everywhere:

$$
n(p) = \sum_{i} \max\!\big(0,\ r^2 - \lVert d_i \rVert^2\big)^4 \,\big(g_i \cdot d_i\big)
$$

where $d_i$ is the offset from corner $i$ to the sample, $g_i$ is that corner's gradient, and $r$ is the kernel radius ($r^2 = 0.5$ in common 2D implementations).

The US patent on simplex noise for 3D and higher texture synthesis (US 6,867,776) expired on 8 January 2022, so the old licensing concern is gone. **OpenSimplex2** (by K.jpg), created as an unencumbered alternative, remains a popular choice for its quality, and libraries such as **FastNoiseLite** provide Perlin, value, OpenSimplex2, cellular noise, fractals, and domain warping behind one API in many languages, including GPU shader ports.

### Worley (Cellular) Noise

Worley noise scatters feature points, typically one jittered point per grid cell, and returns the distance from the sample to the nearest ones, searching the surrounding 3x3 cells in 2D:

$$
F_1(p) = \min_{i} \lVert p - q_i \rVert
$$

(A 3x3 search is the usual compromise. With fully random jitter the true nearest point is occasionally one ring further out, and $F_2$ misses more often, so exact implementations search 5x5 or reduce the jitter.) $F_1$ gives a cellular Voronoi look; $F_2 - F_1$ (second-nearest minus nearest) gives crack and vein patterns. It is used for stone, scales, caustics, cracked mud, and partitioning a world into regions such as biomes or territories.

### Comparison

| Property | Value | Perlin | Simplex / OpenSimplex2 | Worley |
|----------|-------|--------|------------------------|--------|
| Corners or points per sample | $2^n$ values | $2^n$ gradients | $n+1$ gradients | $3^n$ cells searched |
| Look | Blobby, grid-aligned | Good, slight axis bias | Isotropic | Cellular, crystalline |
| Gradient continuity | Depends on fade | Continuous; the quintic fade makes the second derivative continuous too | Continuous everywhere | Discontinuous at cell edges |
| Typical use | Cheap effects | General 2D and 3D terrain | 3D/4D, animated noise, normals | Stone, cracks, regions |

## Fractal Noise and Terrain

One octave of noise has a single characteristic feature size. Real terrain has detail at every scale, from mountain ranges down to gravel. **Fractional Brownian motion (fBm)** sums octaves of the same noise at increasing frequency and decreasing amplitude:

$$
f(p) = \sum_{i=0}^{N-1} g^{\,i}\, \text{noise}\!\big(\ell^{\,i}\, p\big)
$$

- **Lacunarity** $\ell$ multiplies frequency per octave (typically 2).
- **Gain** or persistence $g$ multiplies amplitude per octave (typically 0.5). Lower gain gives smoother terrain, higher gain rougher.

Gain and lacunarity together set the self-similarity of the result. Writing $g = \ell^{-H}$ defines the Hurst exponent $H$; the common choice $\ell = 2, g = 0.5$ gives $H = 1$: halving the size of a feature halves its height, so slopes look alike at every zoom. Strict fractional Brownian motion has $0 < H < 1$, which is rougher; $H$ near 0 gives spikes. The maximum amplitude is bounded by a geometric series, which is why implementations normalize by the sum of amplitudes:

$$
\sum_{i=0}^{N-1} g^{\,i} = \frac{1 - g^N}{1 - g}
$$

```python
def fbm(x, y, octaves=6, lacunarity=2.0, gain=0.5):
    amplitude, frequency, total, norm = 1.0, 1.0, 0.0, 0.0
    for i in range(octaves):
        # Offset each octave so lattice artifacts do not line up.
        total += amplitude * noise(x * frequency + 17.3 * i, y * frequency - 9.1 * i)
        norm += amplitude
        amplitude *= gain
        frequency *= lacunarity
    return total / norm
```

<figure class="fig">
<svg viewBox="0 0 724 418" role="img" aria-label="Five octaves of one-dimensional gradient noise, each with twice the frequency and half the amplitude of the last, and terrain profiles made by summing one, three and five of them">
  <path class="grid" d="M20 34H330"/>
  <path class="s1" d="M20 34L21.4 33.7L22.8 33.4L24.2 33L25.6 32.7L27 32.4L28.5 32L29.9 31.7L31.3 31.3L32.7 31L34.1 30.6L35.5 30.3L36.9 30L38.3 29.6L39.7 29.3L41.1 29L42.5 28.7L44 28.5L45.4 28.2L46.8 28L48.2 27.8L49.6 27.6L51 27.5L52.4 27.4L53.8 27.3L55.2 27.3L56.6 27.3L58 27.3L59.5 27.4L60.9 27.5L62.3 27.6L63.7 27.8L65.1 28L66.5 28.2L67.9 28.4L69.3 28.7L70.7 28.9L72.1 29.2L73.5 29.5L75 29.9L76.4 30.2L77.8 30.5L79.2 30.8L80.6 31.1L82 31.5L83.4 31.8L84.8 32L86.2 32.3L87.6 32.6L89 32.8L90.5 33.1L91.9 33.3L93.3 33.5L94.7 33.7L96.1 33.8L97.5 34L98.9 34.2L100.3 34.3L101.7 34.5L103.1 34.6L104.5 34.7L106 34.7L107.4 34.7L108.8 34.7L110.2 34.6L111.6 34.5L113 34.3L114.4 34.1L115.8 33.9L117.2 33.6L118.6 33.3L120 33L121.5 32.6L122.9 32.3L124.3 31.9L125.7 31.5L127.1 31.1L128.5 30.7L129.9 30.3L131.3 29.9L132.7 29.5L134.1 29.1L135.5 28.8L137 28.5L138.4 28.2L139.8 27.9L141.2 27.7L142.6 27.5L144 27.3L145.4 27.2L146.8 27.2L148.2 27.2L149.6 27.2L151 27.3L152.5 27.4L153.9 27.5L155.3 27.8L156.7 28L158.1 28.3L159.5 28.6L160.9 29L162.3 29.4L163.7 29.8L165.1 30.3L166.5 30.8L168 31.3L169.4 31.8L170.8 32.3L172.2 32.9L173.6 33.4L175 34L176.4 34.6L177.8 35.1L179.2 35.7L180.6 36.2L182 36.7L183.5 37.2L184.9 37.6L186.3 38L187.7 38.4L189.1 38.7L190.5 39L191.9 39.2L193.3 39.4L194.7 39.6L196.1 39.7L197.5 39.7L199 39.7L200.4 39.6L201.8 39.6L203.2 39.4L204.6 39.2L206 39L207.4 38.8L208.8 38.5L210.2 38.2L211.6 37.8L213 37.4L214.5 37.1L215.9 36.7L217.3 36.2L218.7 35.8L220.1 35.4L221.5 35L222.9 34.6L224.3 34.2L225.7 33.8L227.1 33.5L228.5 33.2L230 32.9L231.4 32.7L232.8 32.4L234.2 32.3L235.6 32.1L237 32.1L238.4 32L239.8 32.1L241.2 32.1L242.6 32.2L244 32.4L245.5 32.6L246.9 32.8L248.3 33.1L249.7 33.4L251.1 33.7L252.5 34L253.9 34.3L255.3 34.7L256.7 35L258.1 35.4L259.5 35.8L261 36.3L262.4 36.8L263.8 37.3L265.2 37.9L266.6 38.5L268 39.1L269.4 39.8L270.8 40.4L272.2 41.1L273.6 41.8L275 42.5L276.5 43.1L277.9 43.8L279.3 44.4L280.7 45L282.1 45.6L283.5 46.1L284.9 46.6L286.3 47L287.7 47.3L289.1 47.6L290.5 47.9L292 48L293.4 48.1L294.8 48.1L296.2 48.1L297.6 48L299 47.8L300.4 47.5L301.8 47.2L303.2 46.8L304.6 46.3L306 45.8L307.5 45.3L308.9 44.7L310.3 44.1L311.7 43.4L313.1 42.7L314.5 42L315.9 41.3L317.3 40.5L318.7 39.8L320.1 39L321.5 38.3L323 37.5L324.4 36.8L325.8 36.1L327.2 35.4L328.6 34.7L330 34"/>
  <text x="342" y="38" class="t2">octave 1: frequency 1, amplitude 1</text>
  <path class="grid" d="M20 84H330"/>
  <path class="s1" d="M20 85.4L21.4 85.7L22.8 85.9L24.2 86L25.6 86.2L27 86.3L28.5 86.4L29.9 86.4L31.3 86.3L32.7 86.3L34.1 86.1L35.5 86L36.9 85.8L38.3 85.6L39.7 85.3L41.1 85.1L42.5 84.8L44 84.6L45.4 84.3L46.8 84.1L48.2 83.8L49.6 83.6L51 83.3L52.4 83.1L53.8 82.9L55.2 82.7L56.6 82.5L58 82.4L59.5 82.3L60.9 82.2L62.3 82.2L63.7 82.2L65.1 82.3L66.5 82.4L67.9 82.5L69.3 82.7L70.7 82.8L72.1 83L73.5 83.2L75 83.4L76.4 83.5L77.8 83.7L79.2 83.8L80.6 83.9L82 84L83.4 84L84.8 84L86.2 84L87.6 84L89 84L90.5 84L91.9 84.1L93.3 84.1L94.7 84.2L96.1 84.2L97.5 84.3L98.9 84.4L100.3 84.5L101.7 84.6L103.1 84.7L104.5 84.7L106 84.8L107.4 84.8L108.8 84.8L110.2 84.8L111.6 84.8L113 84.8L114.4 84.7L115.8 84.7L117.2 84.6L118.6 84.5L120 84.4L121.5 84.3L122.9 84.1L124.3 84L125.7 83.9L127.1 83.8L128.5 83.5L129.9 83.3L131.3 82.9L132.7 82.5L134.1 82L135.5 81.5L137 81L138.4 80.5L139.8 80L141.2 79.6L142.6 79.2L144 79L145.4 78.8L146.8 78.7L148.2 78.8L149.6 78.9L151 79.2L152.5 79.6L153.9 80L155.3 80.5L156.7 81.1L158.1 81.7L159.5 82.3L160.9 82.9L162.3 83.5L163.7 84.2L165.1 84.8L166.5 85.4L168 86L169.4 86.6L170.8 87.2L172.2 87.7L173.6 88.2L175 88.6L176.4 88.9L177.8 89.1L179.2 89.3L180.6 89.2L182 89.1L183.5 88.9L184.9 88.6L186.3 88.2L187.7 87.8L189.1 87.3L190.5 86.7L191.9 86.2L193.3 85.7L194.7 85.3L196.1 84.9L197.5 84.6L199 84.3L200.4 84.2L201.8 84L203.2 83.9L204.6 83.8L206 83.7L207.4 83.6L208.8 83.5L210.2 83.5L211.6 83.4L213 83.4L214.5 83.4L215.9 83.5L217.3 83.5L218.7 83.6L220.1 83.6L221.5 83.7L222.9 83.8L224.3 83.9L225.7 84L227.1 84.1L228.5 84.1L230 84.2L231.4 84.2L232.8 84.2L234.2 84.2L235.6 84.2L237 84.2L238.4 84.1L239.8 84.1L241.2 84L242.6 83.9L244 83.9L245.5 83.9L246.9 83.9L248.3 84L249.7 84.2L251.1 84.3L252.5 84.6L253.9 84.8L255.3 85.1L256.7 85.3L258.1 85.6L259.5 85.8L261 86L262.4 86.1L263.8 86.2L265.2 86.2L266.6 86.2L268 86.2L269.4 86L270.8 85.9L272.2 85.6L273.6 85.4L275 85.1L276.5 84.8L277.9 84.4L279.3 84.1L280.7 83.7L282.1 83.4L283.5 83L284.9 82.5L286.3 82L287.7 81.5L289.1 81L290.5 80.5L292 80L293.4 79.6L294.8 79.2L296.2 78.9L297.6 78.7L299 78.7L300.4 78.7L301.8 78.8L303.2 79L304.6 79.3L306 79.7L307.5 80.2L308.9 80.7L310.3 81.2L311.7 81.7L313.1 82.3L314.5 82.8L315.9 83.2L317.3 83.7L318.7 84.1L320.1 84.5L321.5 85L323 85.4L324.4 85.9L325.8 86.3L327.2 86.8L328.6 87.2L330 87.5"/>
  <text x="342" y="88" class="t2">octave 2: 2, 1/2</text>
  <path class="grid" d="M20 134H330"/>
  <path class="s1" d="M20 136.7L21.4 136.2L22.8 135.7L24.2 135.1L25.6 134.6L27 134.2L28.5 133.8L29.9 133.6L31.3 133.5L32.7 133.6L34.1 133.9L35.5 134.3L36.9 134.7L38.3 135.1L39.7 135.4L41.1 135.5L42.5 135.5L44 135.2L45.4 134.7L46.8 134.2L48.2 133.5L49.6 132.8L51 132.1L52.4 131.3L53.8 130.7L55.2 130.3L56.6 130.1L58 130.3L59.5 130.7L60.9 131.4L62.3 132.1L63.7 132.8L65.1 133.5L66.5 134L67.9 134.5L69.3 135L70.7 135.4L72.1 135.6L73.5 135.8L75 135.7L76.4 135.5L77.8 135.2L79.2 134.8L80.6 134.4L82 134.2L83.4 134L84.8 134L86.2 134L87.6 134L89 134L90.5 133.8L91.9 133.5L93.3 133.2L94.7 132.9L96.1 132.7L97.5 132.6L98.9 132.6L100.3 132.7L101.7 133L103.1 133.4L104.5 133.8L106 134.2L107.4 134.5L108.8 134.7L110.2 134.6L111.6 134.4L113 134L114.4 133.5L115.8 133L117.2 132.7L118.6 132.5L120 132.6L121.5 132.8L122.9 133.3L124.3 133.8L125.7 134.5L127.1 135.1L128.5 135.8L129.9 136.5L131.3 137L132.7 137.3L134.1 137.4L135.5 137.2L137 136.7L138.4 136.1L139.8 135.5L141.2 134.9L142.6 134.4L144 134L145.4 133.6L146.8 133.2L148.2 132.8L149.6 132.3L151 131.9L152.5 131.7L153.9 131.7L155.3 131.8L156.7 132.1L158.1 132.5L159.5 132.9L160.9 133.4L162.3 133.7L163.7 134.1L165.1 134.5L166.5 134.9L168 135.5L169.4 136.1L170.8 136.6L172.2 136.9L173.6 137.1L175 137L176.4 136.6L177.8 136.1L179.2 135.5L180.6 134.9L182 134.3L183.5 133.7L184.9 133.2L186.3 132.9L187.7 132.8L189.1 132.8L190.5 133.1L191.9 133.5L193.3 133.9L194.7 134.3L196.1 134.7L197.5 134.8L199 134.8L200.4 134.5L201.8 134.1L203.2 133.6L204.6 133.1L206 132.5L207.4 131.9L208.8 131.3L210.2 130.9L211.6 130.8L213 130.9L214.5 131.2L215.9 131.7L217.3 132.3L218.7 132.9L220.1 133.5L221.5 134L222.9 134.5L224.3 135L225.7 135.4L227.1 135.8L228.5 136L230 136.1L231.4 136L232.8 135.7L234.2 135.4L235.6 135L237 134.6L238.4 134.3L239.8 134.1L241.2 134L242.6 133.9L244 134L245.5 134.3L246.9 134.7L248.3 135.1L249.7 135.5L251.1 135.9L252.5 136L253.9 136L255.3 135.8L256.7 135.4L258.1 134.9L259.5 134.3L261 133.7L262.4 133.2L263.8 132.9L265.2 132.9L266.6 133.1L268 133.6L269.4 134.1L270.8 134.7L272.2 135.2L273.6 135.5L275 135.5L276.5 135.3L277.9 134.8L279.3 134.2L280.7 133.5L282.1 132.7L283.5 132.1L284.9 131.5L286.3 131.1L287.7 131L289.1 131.1L290.5 131.5L292 132L293.4 132.6L294.8 133.1L296.2 133.6L297.6 133.9L299 134L300.4 134.1L301.8 134.2L303.2 134.2L304.6 134.2L306 134.2L307.5 134.2L308.9 134.1L310.3 134L311.7 133.9L313.1 133.9L314.5 133.8L315.9 133.9L317.3 133.9L318.7 134L320.1 134.2L321.5 134.4L323 134.8L324.4 135.2L325.8 135.6L327.2 136L328.6 136.2L330 136.2"/>
  <text x="342" y="138" class="t2">octave 3: 4, 1/4</text>
  <path class="grid" d="M20 184H330"/>
  <path class="s1" d="M20 184.5L21.4 183.8L22.8 183.4L24.2 183.4L25.6 183.8L27 184.3L28.5 184.5L29.9 184.3L31.3 183.7L32.7 183L34.1 182.2L35.5 181.8L36.9 182L38.3 182.8L39.7 183.7L41.1 184.4L42.5 184.9L44 184.9L45.4 184.6L46.8 184.1L48.2 183.8L49.6 183.9L51 184.2L52.4 184.5L53.8 184.6L55.2 184.5L56.6 184.3L58 184.1L59.5 184L60.9 184.1L62.3 184.3L63.7 184.7L65.1 184.9L66.5 184.8L67.9 184.5L69.3 184L70.7 183.6L72.1 183.6L73.5 183.9L75 184.4L76.4 184.6L77.8 184.5L79.2 184L80.6 183.5L82 183.2L83.4 183.3L84.8 183.7L86.2 184L87.6 184.1L89 184L90.5 183.7L91.9 183.3L93.3 183L94.7 183L96.1 183.3L97.5 183.7L98.9 184.1L100.3 184.3L101.7 184L103.1 183.6L104.5 183.2L106 183.2L107.4 183.6L108.8 184.3L110.2 185L111.6 185.5L113 185.6L114.4 185.2L115.8 184.6L117.2 184.1L118.6 183.8L120 183.4L121.5 182.8L122.9 182.5L124.3 182.6L125.7 183.2L127.1 183.8L128.5 184.4L129.9 184.6L131.3 184.4L132.7 183.9L134.1 183.5L135.5 183.5L137 183.9L138.4 184.4L139.8 184.6L141.2 184.3L142.6 183.8L144 183.5L145.4 183.5L146.8 184L148.2 184.5L149.6 184.8L151 184.8L152.5 184.5L153.9 184.1L155.3 183.9L156.7 184L158.1 184.1L159.5 183.9L160.9 183.6L162.3 183.3L163.7 183.3L165.1 183.6L166.5 184.1L168 184.4L169.4 184.4L170.8 184.1L172.2 183.7L173.6 183.5L175 183.7L176.4 184.1L177.8 184.5L179.2 184.5L180.6 184.3L182 183.9L183.5 183.7L184.9 183.8L186.3 184.1L187.7 184.3L189.1 184.2L190.5 183.9L191.9 183.6L193.3 183.5L194.7 183.8L196.1 184.2L197.5 184.5L199 184.4L200.4 184.2L201.8 183.9L203.2 183.7L204.6 183.9L206 184.2L207.4 184.4L208.8 184.4L210.2 184.2L211.6 184L213 183.9L214.5 184L215.9 184.2L217.3 184.7L218.7 185.2L220.1 185.5L221.5 185.3L222.9 184.8L224.3 184L225.7 183.3L227.1 182.6L228.5 182.2L230 182.4L231.4 183L232.8 183.6L234.2 184L235.6 184.3L237 184.4L238.4 184.3L239.8 184.1L241.2 183.9L242.6 183.9L244 184L245.5 184.1L246.9 183.8L248.3 183.5L249.7 183.2L251.1 183.3L252.5 183.7L253.9 184.2L255.3 184.7L256.7 185L258.1 185.1L259.5 184.8L261 184.4L262.4 184.1L263.8 183.9L265.2 183.7L266.6 183.2L268 182.8L269.4 182.8L270.8 183.2L272.2 183.7L273.6 184.3L275 185.1L276.5 185.8L277.9 186L279.3 185.6L280.7 184.9L282.1 184.2L283.5 183.6L284.9 183.3L286.3 183.4L287.7 183.8L289.1 184.3L290.5 184.4L292 184.1L293.4 183.7L294.8 183.5L296.2 183.6L297.6 183.9L299 184.2L300.4 184.2L301.8 184L303.2 183.8L304.6 183.7L306 183.9L307.5 184.2L308.9 184.3L310.3 184.3L311.7 184L313.1 183.7L314.5 183.4L315.9 183.3L317.3 183.5L318.7 183.7L320.1 183.9L321.5 184L323 183.9L324.4 183.4L325.8 182.9L327.2 182.7L328.6 182.9L330 183.5"/>
  <text x="342" y="188" class="t2">octave 4: 8, 1/8</text>
  <path class="grid" d="M20 234H330"/>
  <path class="s1" d="M20 234.2L21.4 234.1L22.8 233.8L24.2 234.1L25.6 234.3L27 234.2L28.5 234L29.9 233.9L31.3 233.9L32.7 233.9L34.1 234.1L35.5 234.4L36.9 234.5L38.3 234L39.7 233.5L41.1 233.4L42.5 233.8L44 234.1L45.4 233.9L46.8 233.7L48.2 234L49.6 234.6L51 234.8L52.4 234.2L53.8 233.7L55.2 234L56.6 234.4L58 233.9L59.5 233.2L60.9 233.3L62.3 233.9L63.7 234.2L65.1 234.3L66.5 234.1L67.9 234L69.3 234.2L70.7 234.3L72.1 234L73.5 233.8L75 233.9L76.4 234.1L77.8 233.9L79.2 234.1L80.6 234.3L82 234L83.4 233.9L84.8 234.3L86.2 234.3L87.6 233.6L89 233.4L90.5 233.8L91.9 234L93.3 233.7L94.7 233.5L96.1 233.8L97.5 234.3L98.9 234.1L100.3 233.8L101.7 234.1L103.1 234.6L104.5 234.5L106 234.1L107.4 233.9L108.8 234.1L110.2 234.1L111.6 233.9L113 234L114.4 234.3L115.8 234L117.2 233.4L118.6 233.1L120 233.7L121.5 234.3L122.9 234.9L124.3 234.6L125.7 234L127.1 233.7L128.5 233.9L129.9 234.1L131.3 233.8L132.7 233.4L134.1 233.6L135.5 234.1L137 234.8L138.4 234.9L139.8 234.2L141.2 233.6L142.6 233.9L144 234.3L145.4 233.8L146.8 233.3L148.2 233.5L149.6 234L151 234.2L152.5 234.3L153.9 234.1L155.3 234L156.7 234.1L158.1 234.2L159.5 234L160.9 233.9L162.3 234L163.7 234.1L165.1 233.8L166.5 233.3L168 233.4L169.4 234.1L170.8 234.4L172.2 234L173.6 233.9L175 234.3L176.4 234.3L177.8 234.1L179.2 234L180.6 233.7L182 233.5L183.5 233.9L184.9 234.6L186.3 235L187.7 234.4L189.1 233.8L190.5 233.8L191.9 234.2L193.3 234L194.7 233.7L196.1 233.9L197.5 234.1L199 233.8L200.4 233.5L201.8 233.6L203.2 234L204.6 234.4L206 234.4L207.4 234.1L208.8 233.8L210.2 233.4L211.6 233.6L213 234.1L214.5 234.7L215.9 234.7L217.3 234.1L218.7 233.7L220.1 233.6L221.5 234L222.9 234L224.3 234.2L225.7 234.3L227.1 234L228.5 233.8L230 233.8L231.4 234L232.8 233.9L234.2 233.6L235.6 233.6L237 234L238.4 234.2L239.8 233.9L241.2 233.8L242.6 234.3L244 234.3L245.5 234L246.9 234L248.3 234.1L249.7 233.9L251.1 233.9L252.5 234.2L253.9 234.8L255.3 234.5L256.7 233.8L258.1 233.6L259.5 234L261 234.1L262.4 233.6L263.8 233.6L265.2 233.9L266.6 234L268 234.3L269.4 234.3L270.8 234L272.2 233.9L273.6 234.2L275 234.2L276.5 233.7L277.9 233.2L279.3 233.5L280.7 234L282.1 234.4L283.5 234.2L284.9 234L286.3 234.1L287.7 234.4L289.1 234.3L290.5 233.9L292 233.8L293.4 234.2L294.8 234.1L296.2 233.6L297.6 233.1L299 233.6L300.4 234.2L301.8 234.3L303.2 234L304.6 234L306 234.3L307.5 234.4L308.9 234.1L310.3 233.9L311.7 233.3L313.1 233.3L314.5 234L315.9 234.4L317.3 234L318.7 233.8L320.1 234.3L321.5 234.3L323 233.9L324.4 234L325.8 234.6L327.2 234.9L328.6 234.2L330 233.5"/>
  <text x="342" y="238" class="t2">octave 5: 16, 1/16</text>
  <text x="20" y="292" class="th">Sum of octave 1</text>
  <text x="262" y="292" class="th">Sum of octaves 1 to 3</text>
  <text x="504" y="292" class="th">Sum of octaves 1 to 5</text>
  <path class="w3" stroke="none" d="M20 352L21.2 351.3L22.5 350.5L23.8 349.7L25 349L26.2 348.1L27.5 347.3L28.8 346.5L30 345.7L31.2 344.9L32.5 344.2L33.8 343.5L35 342.8L36.2 342.2L37.5 341.7L38.8 341.3L40 340.9L41.2 340.7L42.5 340.6L43.8 340.6L45 340.7L46.2 340.9L47.5 341.2L48.8 341.6L50 342.1L51.2 342.7L52.5 343.3L53.8 344L55 344.7L56.2 345.4L57.5 346.2L58.8 346.9L60 347.7L61.2 348.4L62.5 349L63.8 349.7L65 350.2L66.2 350.7L67.5 351.2L68.8 351.6L70 352L71.2 352.4L72.5 352.7L73.8 353L75 353.2L76.2 353.2L77.5 353.1L78.8 352.9L80 352.5L81.2 352.1L82.5 351.5L83.8 350.8L85 350L86.2 349.1L87.5 348.2L88.8 347.3L90 346.3L91.2 345.4L92.5 344.5L93.8 343.6L95 342.8L96.2 342.1L97.5 341.5L98.8 341L100 340.7L101.2 340.5L102.5 340.4L103.8 340.4L105 340.6L106.2 341L107.5 341.5L108.8 342.1L110 342.9L111.2 343.7L112.5 344.7L113.8 345.8L115 346.9L116.2 348.1L117.5 349.4L118.8 350.7L120 352L121.2 353.3L122.5 354.6L123.8 355.8L125 357L126.2 358L127.5 359L128.8 359.8L130 360.5L131.2 361L132.5 361.4L133.8 361.6L135 361.7L136.2 361.6L137.5 361.4L138.8 361L140 360.5L141.2 359.9L142.5 359.2L143.8 358.4L145 357.5L146.2 356.6L147.5 355.6L148.8 354.7L150 353.7L151.2 352.8L152.5 351.9L153.8 351.1L155 350.4L156.2 349.8L157.5 349.3L158.8 348.9L160 348.7L161.2 348.7L162.5 348.8L163.8 349L165 349.4L166.2 349.9L167.5 350.5L168.8 351.3L170 352L171.2 352.8L172.5 353.6L173.8 354.5L175 355.5L176.2 356.6L177.5 357.9L178.8 359.2L180 360.7L181.2 362.2L182.5 363.8L183.8 365.4L185 367L186.2 368.5L187.5 370L188.8 371.4L190 372.6L191.2 373.7L192.5 374.5L193.8 375.2L195 375.7L196.2 376L197.5 376L198.8 375.8L200 375.4L201.2 374.8L202.5 373.9L203.8 372.9L205 371.7L206.2 370.3L207.5 368.8L208.8 367.2L210 365.6L211.2 363.9L212.5 362.1L213.8 360.4L215 358.6L216.2 356.9L217.5 355.3L218.8 353.6L220 352L220 410H20Z"/>
  <path class="s3" d="M20 352L21.2 351.3L22.5 350.5L23.8 349.7L25 349L26.2 348.1L27.5 347.3L28.8 346.5L30 345.7L31.2 344.9L32.5 344.2L33.8 343.5L35 342.8L36.2 342.2L37.5 341.7L38.8 341.3L40 340.9L41.2 340.7L42.5 340.6L43.8 340.6L45 340.7L46.2 340.9L47.5 341.2L48.8 341.6L50 342.1L51.2 342.7L52.5 343.3L53.8 344L55 344.7L56.2 345.4L57.5 346.2L58.8 346.9L60 347.7L61.2 348.4L62.5 349L63.8 349.7L65 350.2L66.2 350.7L67.5 351.2L68.8 351.6L70 352L71.2 352.4L72.5 352.7L73.8 353L75 353.2L76.2 353.2L77.5 353.1L78.8 352.9L80 352.5L81.2 352.1L82.5 351.5L83.8 350.8L85 350L86.2 349.1L87.5 348.2L88.8 347.3L90 346.3L91.2 345.4L92.5 344.5L93.8 343.6L95 342.8L96.2 342.1L97.5 341.5L98.8 341L100 340.7L101.2 340.5L102.5 340.4L103.8 340.4L105 340.6L106.2 341L107.5 341.5L108.8 342.1L110 342.9L111.2 343.7L112.5 344.7L113.8 345.8L115 346.9L116.2 348.1L117.5 349.4L118.8 350.7L120 352L121.2 353.3L122.5 354.6L123.8 355.8L125 357L126.2 358L127.5 359L128.8 359.8L130 360.5L131.2 361L132.5 361.4L133.8 361.6L135 361.7L136.2 361.6L137.5 361.4L138.8 361L140 360.5L141.2 359.9L142.5 359.2L143.8 358.4L145 357.5L146.2 356.6L147.5 355.6L148.8 354.7L150 353.7L151.2 352.8L152.5 351.9L153.8 351.1L155 350.4L156.2 349.8L157.5 349.3L158.8 348.9L160 348.7L161.2 348.7L162.5 348.8L163.8 349L165 349.4L166.2 349.9L167.5 350.5L168.8 351.3L170 352L171.2 352.8L172.5 353.6L173.8 354.5L175 355.5L176.2 356.6L177.5 357.9L178.8 359.2L180 360.7L181.2 362.2L182.5 363.8L183.8 365.4L185 367L186.2 368.5L187.5 370L188.8 371.4L190 372.6L191.2 373.7L192.5 374.5L193.8 375.2L195 375.7L196.2 376L197.5 376L198.8 375.8L200 375.4L201.2 374.8L202.5 373.9L203.8 372.9L205 371.7L206.2 370.3L207.5 368.8L208.8 367.2L210 365.6L211.2 363.9L212.5 362.1L213.8 360.4L215 358.6L216.2 356.9L217.5 355.3L218.8 353.6L220 352"/>
  <path class="w3" stroke="none" d="M262 359L263.2 357.7L264.5 356L265.8 354.4L267 352.9L268.2 351.5L269.5 350.4L270.8 349.8L272 349.5L273.2 349.3L274.5 348.8L275.8 347.8L277 346.2L278.2 344.1L279.5 341.7L280.8 339.2L282 336.6L283.2 334.1L284.5 332.3L285.8 331.5L287 331.9L288.2 333.3L289.5 335.3L290.8 337.4L292 339.3L293.2 341.4L294.5 343.4L295.8 345.2L297 346.5L298.2 347.2L299.5 347.6L300.8 347.7L302 347.9L303.2 348.3L304.5 349L305.8 349.7L307 350.1L308.2 350.1L309.5 349.9L310.8 349.9L312 350.1L313.2 350.8L314.5 351.9L315.8 353.2L317 354.5L318.2 355.5L319.5 355.7L320.8 355.1L322 353.8L323.2 352.1L324.5 350.4L325.8 349L327 348.2L328.2 348L329.5 348.2L330.8 348.5L332 348.7L333.2 348.5L334.5 347.7L335.8 345.9L337 343.2L338.2 340L339.5 336.8L340.8 334.1L342 332.1L343.2 330.7L344.5 329.6L345.8 328.9L347 329.1L348.2 330.1L349.5 332.1L350.8 334.9L352 338.1L353.2 341.5L354.5 344.7L355.8 348.1L357 351.9L358.2 355.9L359.5 359.7L360.8 362.8L362 364.9L363.2 366L364.5 366.3L365.8 366.1L367 365.5L368.2 364.7L369.5 364L370.8 363.6L372 363.6L373.2 363.9L374.5 364.2L375.8 364.3L377 363.9L378.2 362.9L379.5 361.4L380.8 359.6L382 357.5L383.2 355.2L384.5 353.3L385.8 352L387 351.5L388.2 351.6L389.5 352.2L390.8 352.8L392 353.2L393.2 353.6L394.5 354.1L395.8 354.3L397 354.2L398.2 353.5L399.5 352.5L400.8 351.2L402 350L403.2 349.2L404.5 348.8L405.8 348.7L407 349.4L408.2 350.8L409.5 352.7L410.8 354.7L412 356.4L413.2 357.6L414.5 358.3L415.8 358.6L417 358.7L418.2 358.9L419.5 359.7L420.8 361.4L422 363.7L423.2 366.2L424.5 368.6L425.8 370.3L427 371.1L428.2 370.9L429.5 370L430.8 368.8L432 367.5L433.2 366.3L434.5 365.5L435.8 365.2L437 365.4L438.2 366L439.5 366.5L440.8 366.6L442 366.3L443.2 366L444.5 365.7L445.8 365.5L447 365.1L448.2 364.7L449.5 364.2L450.8 363.7L452 363.2L453.2 362.7L454.5 362.1L455.8 361.7L457 361.6L458.2 362L459.5 362.3L460.8 362.3L462 361.7L462 410H262Z"/>
  <path class="s3" d="M262 359L263.2 357.7L264.5 356L265.8 354.4L267 352.9L268.2 351.5L269.5 350.4L270.8 349.8L272 349.5L273.2 349.3L274.5 348.8L275.8 347.8L277 346.2L278.2 344.1L279.5 341.7L280.8 339.2L282 336.6L283.2 334.1L284.5 332.3L285.8 331.5L287 331.9L288.2 333.3L289.5 335.3L290.8 337.4L292 339.3L293.2 341.4L294.5 343.4L295.8 345.2L297 346.5L298.2 347.2L299.5 347.6L300.8 347.7L302 347.9L303.2 348.3L304.5 349L305.8 349.7L307 350.1L308.2 350.1L309.5 349.9L310.8 349.9L312 350.1L313.2 350.8L314.5 351.9L315.8 353.2L317 354.5L318.2 355.5L319.5 355.7L320.8 355.1L322 353.8L323.2 352.1L324.5 350.4L325.8 349L327 348.2L328.2 348L329.5 348.2L330.8 348.5L332 348.7L333.2 348.5L334.5 347.7L335.8 345.9L337 343.2L338.2 340L339.5 336.8L340.8 334.1L342 332.1L343.2 330.7L344.5 329.6L345.8 328.9L347 329.1L348.2 330.1L349.5 332.1L350.8 334.9L352 338.1L353.2 341.5L354.5 344.7L355.8 348.1L357 351.9L358.2 355.9L359.5 359.7L360.8 362.8L362 364.9L363.2 366L364.5 366.3L365.8 366.1L367 365.5L368.2 364.7L369.5 364L370.8 363.6L372 363.6L373.2 363.9L374.5 364.2L375.8 364.3L377 363.9L378.2 362.9L379.5 361.4L380.8 359.6L382 357.5L383.2 355.2L384.5 353.3L385.8 352L387 351.5L388.2 351.6L389.5 352.2L390.8 352.8L392 353.2L393.2 353.6L394.5 354.1L395.8 354.3L397 354.2L398.2 353.5L399.5 352.5L400.8 351.2L402 350L403.2 349.2L404.5 348.8L405.8 348.7L407 349.4L408.2 350.8L409.5 352.7L410.8 354.7L412 356.4L413.2 357.6L414.5 358.3L415.8 358.6L417 358.7L418.2 358.9L419.5 359.7L420.8 361.4L422 363.7L423.2 366.2L424.5 368.6L425.8 370.3L427 371.1L428.2 370.9L429.5 370L430.8 368.8L432 367.5L433.2 366.3L434.5 365.5L435.8 365.2L437 365.4L438.2 366L439.5 366.5L440.8 366.6L442 366.3L443.2 366L444.5 365.7L445.8 365.5L447 365.1L448.2 364.7L449.5 364.2L450.8 363.7L452 363.2L453.2 362.7L454.5 362.1L455.8 361.7L457 361.6L458.2 362L459.5 362.3L460.8 362.3L462 361.7"/>
  <path class="w3" stroke="none" d="M504 360.1L505.2 356.9L506.5 354.9L507.8 354.8L509 353.9L510.2 352L511.5 349.4L512.8 347.1L514 346.5L515.2 347L516.5 347.3L517.8 347.6L519 347.9L520.2 345.2L521.5 341.2L522.8 339.5L524 338.4L525.2 335.1L526.5 333.1L527.8 332.5L529 331.1L530.2 332L531.5 335.9L532.8 339.4L534 340.9L535.2 342L536.5 343.4L537.8 344.5L539 346.4L540.2 348.4L541.5 348.1L542.8 347.5L544 346.6L545.2 347.4L546.5 349.6L547.8 349.2L549 349L550.2 348.9L551.5 347.5L552.8 347.9L554 350.2L555.2 351L556.5 352.1L557.8 353.4L559 353.4L560.2 354.5L561.5 356.7L562.8 357.4L564 356.5L565.2 354.1L566.5 350.1L567.8 347.2L569 346.6L570.2 347L571.5 346.8L572.8 347.2L574 349.1L575.2 349.6L576.5 346.9L577.8 344.4L579 343.3L580.2 342.3L581.5 337.7L582.8 333.6L584 331.7L585.2 329.3L586.5 329.1L587.8 330.4L589 330.7L590.2 330.5L591.5 331.9L592.8 335.3L594 338L595.2 340.4L596.5 343.7L597.8 347.1L599 351.1L600.2 356.7L601.5 360.2L602.8 361.7L604 364.9L605.2 366.9L606.5 367.2L607.8 365.9L609 364.5L610.2 365.2L611.5 365.9L612.8 364L614 363L615.2 363.5L616.5 363.2L617.8 364.6L619 364.7L620.2 362.4L621.5 360.6L622.8 359.7L624 358.6L625.2 355.9L626.5 352.9L627.8 351.4L629 351.9L630.2 353.1L631.5 353.6L632.8 354.6L634 355.5L635.2 354.5L636.5 353.7L637.8 351.8L639 350.7L640.2 351.7L641.5 351.8L642.8 350.7L644 350.7L645.2 349.8L646.5 348.3L647.8 349.1L649 349.8L650.2 350.6L651.5 351.8L652.8 353.2L654 356.2L655.2 359.6L656.5 359.9L657.8 359.8L659 360L660.2 358.5L661.5 358.9L662.8 360.3L664 362.2L665.2 364.8L666.5 367.7L667.8 371.4L669 373.5L670.2 373L671.5 371.8L672.8 370L674 367.3L675.2 365.2L676.5 365.6L677.8 366.2L679 365.6L680.2 365.8L681.5 365.6L682.8 364.8L684 365.8L685.2 366.9L686.5 365.5L687.8 365L689 365.9L690.2 365.6L691.5 364.2L692.8 362L694 362.2L695.2 362.1L696.5 361.2L697.8 362.1L699 361.7L700.2 361.1L701.5 361.6L702.8 361.1L704 360L704 410H504Z"/>
  <path class="s3" d="M504 360.1L505.2 356.9L506.5 354.9L507.8 354.8L509 353.9L510.2 352L511.5 349.4L512.8 347.1L514 346.5L515.2 347L516.5 347.3L517.8 347.6L519 347.9L520.2 345.2L521.5 341.2L522.8 339.5L524 338.4L525.2 335.1L526.5 333.1L527.8 332.5L529 331.1L530.2 332L531.5 335.9L532.8 339.4L534 340.9L535.2 342L536.5 343.4L537.8 344.5L539 346.4L540.2 348.4L541.5 348.1L542.8 347.5L544 346.6L545.2 347.4L546.5 349.6L547.8 349.2L549 349L550.2 348.9L551.5 347.5L552.8 347.9L554 350.2L555.2 351L556.5 352.1L557.8 353.4L559 353.4L560.2 354.5L561.5 356.7L562.8 357.4L564 356.5L565.2 354.1L566.5 350.1L567.8 347.2L569 346.6L570.2 347L571.5 346.8L572.8 347.2L574 349.1L575.2 349.6L576.5 346.9L577.8 344.4L579 343.3L580.2 342.3L581.5 337.7L582.8 333.6L584 331.7L585.2 329.3L586.5 329.1L587.8 330.4L589 330.7L590.2 330.5L591.5 331.9L592.8 335.3L594 338L595.2 340.4L596.5 343.7L597.8 347.1L599 351.1L600.2 356.7L601.5 360.2L602.8 361.7L604 364.9L605.2 366.9L606.5 367.2L607.8 365.9L609 364.5L610.2 365.2L611.5 365.9L612.8 364L614 363L615.2 363.5L616.5 363.2L617.8 364.6L619 364.7L620.2 362.4L621.5 360.6L622.8 359.7L624 358.6L625.2 355.9L626.5 352.9L627.8 351.4L629 351.9L630.2 353.1L631.5 353.6L632.8 354.6L634 355.5L635.2 354.5L636.5 353.7L637.8 351.8L639 350.7L640.2 351.7L641.5 351.8L642.8 350.7L644 350.7L645.2 349.8L646.5 348.3L647.8 349.1L649 349.8L650.2 350.6L651.5 351.8L652.8 353.2L654 356.2L655.2 359.6L656.5 359.9L657.8 359.8L659 360L660.2 358.5L661.5 358.9L662.8 360.3L664 362.2L665.2 364.8L666.5 367.7L667.8 371.4L669 373.5L670.2 373L671.5 371.8L672.8 370L674 367.3L675.2 365.2L676.5 365.6L677.8 366.2L679 365.6L680.2 365.8L681.5 365.6L682.8 364.8L684 365.8L685.2 366.9L686.5 365.5L687.8 365L689 365.9L690.2 365.6L691.5 364.2L692.8 362L694 362.2L695.2 362.1L696.5 361.2L697.8 362.1L699 361.7L700.2 361.1L701.5 361.6L702.8 361.1L704 360"/>
</svg>
<figcaption>Computed from the gradient noise and mix64 hash on this page, with lacunarity 2 and gain 0.5. The first octave places the hills; the later ones only roughen them, because each contributes half as much height as the last.</figcaption>
</figure>

Variations give characteristic landforms:

- **Ridged multifractal.** Use $1 - \lvert \text{noise} \rvert$ per octave (often squared) to turn rounded hills into sharp ridges. Good for mountain ranges.
- **Billow.** Use $\lvert \text{noise} \rvert$ for puffy, rolling shapes such as clouds and dunes.
- **Domain warping.** Offset the input coordinates by another noise field, $f(p + k \cdot \text{fbm}(p))$, for flowing, folded, marbled structure that plain fBm cannot produce.

{% include lab.html id="noise-terrain" title="Fractal terrain" caption="Start at one octave and add them one at a time: the coastline moves less with each step while the surface gets rougher. Then raise the gain past 0.7, where fine octaves stop fading and mountains turn to gravel. Drag on the map to move the section line." %}

### Shaping a Heightmap

A heightmap $h(x, y)$ is usually built from several fields at different scales, each with a job:

```python
def terrain_height(x, y):
    continent = fbm(x * 0.0005, y * 0.0005, octaves=4)           # land vs. ocean, large scale
    land = smoothstep(-0.05, 0.1, continent)                    # coastline mask
    mountains = ridged_fbm(x * 0.004, y * 0.004, octaves=6)
    mountain_mask = smoothstep(0.3, 0.6, fbm(x * 0.001, y * 0.001, octaves=3))
    detail = fbm(x * 0.05, y * 0.05, octaves=3)

    h = -200 + land * (220 + mountains * mountain_mask * 900) + detail * 8
    return h
```

Common shaping steps:

- **Masks.** Low-frequency fields decide where land, mountains, or plateaus occur, so high-frequency detail is applied only where wanted.
- **Falloff maps.** For islands, subtract a radial gradient so edges drop into the ocean.
- **Redistribution.** Raising normalized height to a power, $h' = h^k$ with $k > 1$, flattens lowlands and sharpens peaks.
- **Curves or splines.** Map noise values through artist-edited curves instead of formulas. *Minecraft* has done this since version 1.18, driving terrain height from splines over several noise parameters.

### Erosion

Noise terrain looks unweathered: slopes are uniform and there are no drainage networks. Simulating erosion usually does more for realism than any further layer of noise.

- **Hydraulic erosion.** Simulate water picking up sediment on steep, fast descents and depositing it where it slows. The common particle ("droplet") method releases many droplets that follow the gradient downhill, carrying sediment up to a capacity proportional to speed and slope, and depositing the excess. Grid-based pipe models simulate water flow per cell and parallelize well on GPUs.
- **Thermal erosion.** Material slides downhill wherever the slope exceeds a talus angle, producing scree slopes and softened cliffs.

Erosion is expensive and non-local (a droplet can travel far), which conflicts with independent chunk generation. Games often erode a coarse world-scale map offline or at load time and add local detail on top, or approximate erosion with cheaper noise tricks such as analytical-derivative noise that dampens detail on steep slopes.

### Biomes

The classic approach is a lookup on two more noise fields, **temperature** and **moisture**, following the Whittaker diagram from ecology. The table below is one way to divide it:

<figure class="fig fig--small">
<svg viewBox="0 0 520 308" role="img" aria-label="Temperature against moisture, divided into eight biome rectangles from tundra to rainforest">
  <rect class="w1" x="80" y="24" width="105" height="240"/>
  <text x="132.5" y="149" text-anchor="middle">Tundra</text>
  <rect class="w4" x="185" y="204" width="189" height="60"/>
  <text x="279.5" y="239" text-anchor="middle">Steppe</text>
  <rect class="w7" x="185" y="24" width="84" height="180"/>
  <text x="227" y="110.5" text-anchor="middle">Boreal</text>
  <text x="227" y="127.5" text-anchor="middle">forest</text>
  <rect class="w5" x="269" y="144" width="105" height="60"/>
  <text x="321.5" y="179" text-anchor="middle">Grassland</text>
  <rect class="w3" x="269" y="24" width="105" height="120"/>
  <text x="321.5" y="80.5" text-anchor="middle">Temperate</text>
  <text x="321.5" y="97.5" text-anchor="middle">forest</text>
  <rect class="w2" x="374" y="204" width="126" height="60"/>
  <text x="437" y="239" text-anchor="middle">Desert</text>
  <rect class="w8" x="374" y="120" width="126" height="84"/>
  <text x="437" y="167" text-anchor="middle">Savanna</text>
  <rect class="w6" x="374" y="24" width="126" height="96"/>
  <text x="437" y="77" text-anchor="middle">Rainforest</text>
  <text x="80" y="282" class="t2" text-anchor="middle">0</text>
  <text x="72" y="268" class="t2" text-anchor="end">0</text>
  <text x="185" y="282" class="t2" text-anchor="middle">0.25</text>
  <text x="72" y="208" class="t2" text-anchor="end">0.25</text>
  <text x="290" y="282" class="t2" text-anchor="middle">0.5</text>
  <text x="72" y="148" class="t2" text-anchor="end">0.5</text>
  <text x="395" y="282" class="t2" text-anchor="middle">0.75</text>
  <text x="72" y="88" class="t2" text-anchor="end">0.75</text>
  <text x="500" y="282" class="t2" text-anchor="middle">1</text>
  <text x="72" y="28" class="t2" text-anchor="end">1</text>
  <text x="290" y="302" class="t2" text-anchor="middle">temperature (noise field 1)</text>
  <text x="20" y="16" class="t2">moisture (noise field 2)</text>
</svg>
<figcaption>A simplified Whittaker lookup. Two smooth fields go in, so borders between biomes are smooth on the map, and only biomes that touch in this table can be neighbours in the world.</figcaption>
</figure>

*Minecraft* since 1.18 generalizes this into a **multi-noise** system. Each position samples several noise parameters: temperature, humidity, **continentalness** (ocean to inland), **erosion** (flat to mountainous), **weirdness** (which also yields a "peaks and valleys" value), and depth. Each biome is defined as a region in that parameter space, and the position takes the nearest biome. The terrain-shaping parameters also drive height, so biomes and landforms stay correlated (peaks biomes appear on peaks) without being rigidly coupled.

### Chunking and Infinite Worlds

Open worlds generate in **chunks** on demand, seeded by chunk coordinates (see [Positional Seeding](#positional-hierarchical-seeding)). Because the height function is a deterministic function of world position, neighboring chunks evaluate the same continuous field and their edges match without stitching. Features that cross chunk borders, such as trees, structures, and rivers, are handled by generating them in a larger region than the chunk and keeping only the part inside, or by deciding them on a coarser grid that each chunk can query. Very large worlds also need **floating-origin** rendering or double-precision positions, because the spacing between adjacent 32-bit floats grows with distance: about 1 mm at 10 km from the origin, 8 mm past 66 km and 16 mm past 131 km. Error accumulated through matrix multiplications makes jitter visible well before positions themselves become that coarse.

## Point Distribution and Object Placement

Placing trees, rocks, and loot needs points that are random but not clumped. **Poisson disk sampling** produces points no closer than a minimum distance $r$ while filling space evenly, the "blue noise" distribution seen in natural spacing. Bridson's algorithm (2007) does this in linear time:

```python
def poisson_disk(width, height, r, k, rng):
    cell = r / math.sqrt(2)                     # each grid cell holds at most one point
    grid = {}
    first = (rng.uniform(0, width), rng.uniform(0, height))
    points, active = [first], [first]
    grid[(int(first[0] // cell), int(first[1] // cell))] = first
    while active:
        i = rng.randrange(len(active))
        px, py = active[i]
        for _ in range(k):                      # k candidates, typically 30
            a = rng.uniform(0, 2 * math.pi)
            d = rng.uniform(r, 2 * r)           # annulus between r and 2r
            q = (px + d * math.cos(a), py + d * math.sin(a))
            if in_bounds(q, width, height) and far_from_neighbors(q, grid, cell, r):
                points.append(q); active.append(q)
                grid[(int(q[0] // cell), int(q[1] // cell))] = q
                break
        else:
            active.pop(i)                       # no valid candidate: retire this point
    return points
```

<figure class="fig">
<svg viewBox="0 0 724 266" role="img" aria-label="Three point sets of about the same size: uniform random with clumps and gaps, a jittered grid, and Poisson disk sampling with even spacing">
  <text x="15" y="18" class="th">Uniform random</text>
  <text x="225" y="18" class="t2" text-anchor="end">101 points</text>
  <rect class="box" x="15" y="28" width="210" height="210"/>
  <g class="f2"><circle cx="223.9" cy="132.2" r="3"/><circle cx="159.8" cy="201.3" r="3"/><circle cx="191.5" cy="167.1" r="3"/><circle cx="161.3" cy="235.5" r="3"/><circle cx="201.6" cy="233.6" r="3"/><circle cx="190.4" cy="124.9" r="3"/><circle cx="144.8" cy="223.3" r="3"/><circle cx="194.3" cy="196.7" r="3"/><circle cx="43.4" cy="202.8" r="3"/><circle cx="140.2" cy="100.4" r="3"/><circle cx="121.8" cy="146.3" r="3"/><circle cx="192.7" cy="148.4" r="3"/><circle cx="136.3" cy="41.2" r="3"/><circle cx="16.5" cy="30.6" r="3"/><circle cx="151.6" cy="129" r="3"/><circle cx="44.1" cy="35.7" r="3"/><circle cx="197.6" cy="61.3" r="3"/><circle cx="27.4" cy="118.7" r="3"/><circle cx="75.1" cy="47.7" r="3"/><circle cx="70" cy="191" r="3"/><circle cx="202.7" cy="77" r="3"/><circle cx="94.2" cy="193.8" r="3"/><circle cx="175.4" cy="85.3" r="3"/><circle cx="123.7" cy="31.7" r="3"/><circle cx="176.5" cy="29.8" r="3"/><circle cx="55.6" cy="116.8" r="3"/><circle cx="45.8" cy="94.9" r="3"/><circle cx="37.1" cy="200.4" r="3"/><circle cx="95.9" cy="28.3" r="3"/><circle cx="90.8" cy="194.2" r="3"/><circle cx="84.9" cy="85.7" r="3"/><circle cx="185.4" cy="148.4" r="3"/><circle cx="109.3" cy="135.1" r="3"/><circle cx="155.7" cy="177" r="3"/><circle cx="45.7" cy="64.3" r="3"/><circle cx="74.2" cy="66" r="3"/><circle cx="199.3" cy="57.1" r="3"/><circle cx="76.9" cy="29.1" r="3"/><circle cx="63.4" cy="202.2" r="3"/><circle cx="143.1" cy="229.8" r="3"/><circle cx="165.9" cy="233" r="3"/><circle cx="163.6" cy="223.5" r="3"/><circle cx="75.7" cy="224.2" r="3"/><circle cx="111" cy="28.8" r="3"/><circle cx="29.1" cy="35.8" r="3"/><circle cx="63.9" cy="122.2" r="3"/><circle cx="160.8" cy="61.8" r="3"/><circle cx="119.3" cy="103.8" r="3"/><circle cx="116.1" cy="149.2" r="3"/><circle cx="119.7" cy="96.3" r="3"/><circle cx="144" cy="183.9" r="3"/><circle cx="173.8" cy="84.1" r="3"/><circle cx="97.9" cy="171.2" r="3"/><circle cx="80.1" cy="205.4" r="3"/><circle cx="213.7" cy="204.8" r="3"/><circle cx="24.3" cy="134.4" r="3"/><circle cx="26.8" cy="191.9" r="3"/><circle cx="160.2" cy="231" r="3"/><circle cx="189.3" cy="189.7" r="3"/><circle cx="206" cy="157.5" r="3"/><circle cx="130.6" cy="148.3" r="3"/><circle cx="28.3" cy="87" r="3"/><circle cx="94.4" cy="156.3" r="3"/><circle cx="223.9" cy="32.7" r="3"/><circle cx="153.4" cy="188.4" r="3"/><circle cx="184.8" cy="117.4" r="3"/><circle cx="50.7" cy="118.6" r="3"/><circle cx="205.9" cy="147.7" r="3"/><circle cx="53.9" cy="62.2" r="3"/><circle cx="132.4" cy="232.5" r="3"/><circle cx="200.6" cy="84.8" r="3"/><circle cx="65.9" cy="33.2" r="3"/><circle cx="64" cy="63.5" r="3"/><circle cx="87.8" cy="189.5" r="3"/><circle cx="48.7" cy="120.2" r="3"/><circle cx="136.8" cy="69.3" r="3"/><circle cx="204.7" cy="215.1" r="3"/><circle cx="35" cy="131.6" r="3"/><circle cx="109.5" cy="70.8" r="3"/><circle cx="89.9" cy="93.4" r="3"/><circle cx="69.8" cy="160.6" r="3"/><circle cx="52.4" cy="39" r="3"/><circle cx="115.7" cy="148.9" r="3"/><circle cx="25.6" cy="170.5" r="3"/><circle cx="206.8" cy="66.5" r="3"/><circle cx="67.3" cy="223.2" r="3"/><circle cx="141.9" cy="90" r="3"/><circle cx="94.9" cy="175.7" r="3"/><circle cx="90.5" cy="96.8" r="3"/><circle cx="188.9" cy="199.8" r="3"/><circle cx="47" cy="150.3" r="3"/><circle cx="196.6" cy="169.1" r="3"/><circle cx="76.2" cy="108.4" r="3"/><circle cx="204.8" cy="145.7" r="3"/><circle cx="51.7" cy="116.7" r="3"/><circle cx="130.7" cy="43.9" r="3"/><circle cx="102.3" cy="106" r="3"/><circle cx="185.9" cy="212" r="3"/><circle cx="145.4" cy="47.4" r="3"/><circle cx="17.5" cy="161.8" r="3"/><circle cx="168" cy="223.1" r="3"/></g>
  <text x="15" y="258" class="t2">closest pair: 0.03 r</text>
  <text x="257" y="18" class="th">Jittered grid</text>
  <text x="467" y="18" class="t2" text-anchor="end">100 points</text>
  <rect class="box" x="257" y="28" width="210" height="210"/>
  <g class="f4"><circle cx="259.2" cy="31.1" r="3"/><circle cx="265.3" cy="55.2" r="3"/><circle cx="277.3" cy="84.1" r="3"/><circle cx="263.8" cy="107.1" r="3"/><circle cx="258.7" cy="115.4" r="3"/><circle cx="273.3" cy="135.5" r="3"/><circle cx="268.4" cy="161.8" r="3"/><circle cx="263.3" cy="189" r="3"/><circle cx="271.5" cy="216.5" r="3"/><circle cx="275.9" cy="234.1" r="3"/><circle cx="295.3" cy="33.9" r="3"/><circle cx="283" cy="52.5" r="3"/><circle cx="280.5" cy="73.1" r="3"/><circle cx="284.6" cy="111.7" r="3"/><circle cx="281.5" cy="125.7" r="3"/><circle cx="285.3" cy="150.4" r="3"/><circle cx="290.5" cy="159.2" r="3"/><circle cx="279.8" cy="187.1" r="3"/><circle cx="291.5" cy="208.4" r="3"/><circle cx="282.6" cy="222" r="3"/><circle cx="310.1" cy="36.8" r="3"/><circle cx="303.5" cy="58" r="3"/><circle cx="303.7" cy="89.8" r="3"/><circle cx="313" cy="92.7" r="3"/><circle cx="316.2" cy="132.6" r="3"/><circle cx="307.5" cy="143.1" r="3"/><circle cx="302.4" cy="173" r="3"/><circle cx="302.3" cy="193.8" r="3"/><circle cx="303" cy="201.1" r="3"/><circle cx="311.1" cy="223" r="3"/><circle cx="321.9" cy="35.2" r="3"/><circle cx="324.3" cy="59.8" r="3"/><circle cx="328.6" cy="70.1" r="3"/><circle cx="340.6" cy="106.2" r="3"/><circle cx="336.5" cy="121" r="3"/><circle cx="329.1" cy="141" r="3"/><circle cx="338.1" cy="167.6" r="3"/><circle cx="324.7" cy="185.4" r="3"/><circle cx="324.5" cy="207" r="3"/><circle cx="329.9" cy="219" r="3"/><circle cx="342.1" cy="45.9" r="3"/><circle cx="354" cy="53.1" r="3"/><circle cx="355.6" cy="70.7" r="3"/><circle cx="341.6" cy="108.2" r="3"/><circle cx="360" cy="127.2" r="3"/><circle cx="355.5" cy="135.3" r="3"/><circle cx="361.9" cy="157.6" r="3"/><circle cx="354.7" cy="182.8" r="3"/><circle cx="360.8" cy="204.4" r="3"/><circle cx="350.9" cy="231.5" r="3"/><circle cx="368.8" cy="42.6" r="3"/><circle cx="368.3" cy="55.8" r="3"/><circle cx="366.6" cy="82.2" r="3"/><circle cx="378" cy="105.4" r="3"/><circle cx="378" cy="120.1" r="3"/><circle cx="374.5" cy="135.8" r="3"/><circle cx="362.6" cy="171.6" r="3"/><circle cx="363.9" cy="186.4" r="3"/><circle cx="380.8" cy="203.1" r="3"/><circle cx="370.2" cy="228" r="3"/><circle cx="389.3" cy="28" r="3"/><circle cx="388.7" cy="57.7" r="3"/><circle cx="388.9" cy="70" r="3"/><circle cx="403.1" cy="100.8" r="3"/><circle cx="388.4" cy="114.2" r="3"/><circle cx="398.8" cy="138" r="3"/><circle cx="387.8" cy="154.4" r="3"/><circle cx="398.2" cy="184.8" r="3"/><circle cx="384.5" cy="197.2" r="3"/><circle cx="388" cy="233.9" r="3"/><circle cx="416.1" cy="39.5" r="3"/><circle cx="414.5" cy="67" r="3"/><circle cx="411.4" cy="72.7" r="3"/><circle cx="423.7" cy="111" r="3"/><circle cx="423" cy="114.8" r="3"/><circle cx="417.1" cy="149.9" r="3"/><circle cx="424.4" cy="167.7" r="3"/><circle cx="423.8" cy="177.9" r="3"/><circle cx="405.5" cy="208.1" r="3"/><circle cx="424.4" cy="226.6" r="3"/><circle cx="428.2" cy="28" r="3"/><circle cx="430.5" cy="49.4" r="3"/><circle cx="431.7" cy="79.8" r="3"/><circle cx="439.2" cy="99.2" r="3"/><circle cx="431.8" cy="127.2" r="3"/><circle cx="433.3" cy="148" r="3"/><circle cx="432.6" cy="162.6" r="3"/><circle cx="434.9" cy="178.2" r="3"/><circle cx="428.4" cy="203.3" r="3"/><circle cx="434.8" cy="223.2" r="3"/><circle cx="455.5" cy="39.8" r="3"/><circle cx="463.8" cy="54.2" r="3"/><circle cx="462" cy="89.1" r="3"/><circle cx="449.6" cy="95.6" r="3"/><circle cx="446.8" cy="130.9" r="3"/><circle cx="454" cy="139.1" r="3"/><circle cx="447.7" cy="170.9" r="3"/><circle cx="459.8" cy="181" r="3"/><circle cx="465.1" cy="210.7" r="3"/><circle cx="464.5" cy="230.3" r="3"/></g>
  <text x="257" y="258" class="t2">closest pair: 0.13 r</text>
  <text x="499" y="18" class="th">Poisson disk</text>
  <text x="709" y="18" class="t2" text-anchor="end">101 points</text>
  <rect class="box" x="499" y="28" width="210" height="210"/>
  <g class="f1"><circle cx="548.6" cy="49.7" r="3"/><circle cx="529.7" cy="52.2" r="3"/><circle cx="521.2" cy="69.1" r="3"/><circle cx="553.3" cy="76.1" r="3"/><circle cx="518.7" cy="103" r="3"/><circle cx="555.1" cy="29.8" r="3"/><circle cx="501.9" cy="76.6" r="3"/><circle cx="568.3" cy="87.2" r="3"/><circle cx="548.5" cy="103.4" r="3"/><circle cx="574.4" cy="51.1" r="3"/><circle cx="534.7" cy="28.9" r="3"/><circle cx="527.6" cy="135.4" r="3"/><circle cx="507.8" cy="53.5" r="3"/><circle cx="575.8" cy="29.8" r="3"/><circle cx="533.8" cy="83.7" r="3"/><circle cx="541.6" cy="122.7" r="3"/><circle cx="501.3" cy="31.5" r="3"/><circle cx="505" cy="114.6" r="3"/><circle cx="605.4" cy="31.8" r="3"/><circle cx="601.1" cy="90.9" r="3"/><circle cx="617.7" cy="103.7" r="3"/><circle cx="581.2" cy="111" r="3"/><circle cx="586.6" cy="68.6" r="3"/><circle cx="506.2" cy="160" r="3"/><circle cx="519" cy="37.8" r="3"/><circle cx="594.3" cy="49.6" r="3"/><circle cx="558.5" cy="135.5" r="3"/><circle cx="501.2" cy="182.8" r="3"/><circle cx="500.9" cy="94.4" r="3"/><circle cx="624.7" cy="82.6" r="3"/><circle cx="561.4" cy="116.6" r="3"/><circle cx="603.8" cy="123.1" r="3"/><circle cx="588.5" cy="140.6" r="3"/><circle cx="521.1" cy="188.7" r="3"/><circle cx="507.5" cy="138.4" r="3"/><circle cx="505.3" cy="214.8" r="3"/><circle cx="549.2" cy="151.8" r="3"/><circle cx="627.8" cy="126.3" r="3"/><circle cx="626.4" cy="55.6" r="3"/><circle cx="528" cy="163.9" r="3"/><circle cx="655.4" cy="49.8" r="3"/><circle cx="608.4" cy="64.2" r="3"/><circle cx="543.1" cy="190.5" r="3"/><circle cx="631" cy="29.6" r="3"/><circle cx="575.4" cy="129" r="3"/><circle cx="571.1" cy="149.8" r="3"/><circle cx="557.1" cy="177.1" r="3"/><circle cx="548.2" cy="207.7" r="3"/><circle cx="653.5" cy="74.7" r="3"/><circle cx="567.7" cy="214.3" r="3"/><circle cx="652" cy="29.7" r="3"/><circle cx="510.1" cy="235.2" r="3"/><circle cx="622.7" cy="153.6" r="3"/><circle cx="545" cy="234.5" r="3"/><circle cx="655.3" cy="97.9" r="3"/><circle cx="636.9" cy="104.1" r="3"/><circle cx="527.2" cy="206.5" r="3"/><circle cx="606" cy="144.9" r="3"/><circle cx="673" cy="51.3" r="3"/><circle cx="687" cy="74.5" r="3"/><circle cx="620" cy="176.2" r="3"/><circle cx="570.4" cy="233.2" r="3"/><circle cx="594" cy="209.1" r="3"/><circle cx="578.2" cy="181.3" r="3"/><circle cx="673.4" cy="101.1" r="3"/><circle cx="528.2" cy="224.9" r="3"/><circle cx="613.6" cy="218.7" r="3"/><circle cx="594.5" cy="173.3" r="3"/><circle cx="594.5" cy="233.6" r="3"/><circle cx="692.8" cy="56.5" r="3"/><circle cx="613" cy="198.3" r="3"/><circle cx="671.1" cy="32.1" r="3"/><circle cx="577.4" cy="199" r="3"/><circle cx="645.4" cy="129.6" r="3"/><circle cx="649.8" cy="153.1" r="3"/><circle cx="687.5" cy="129.9" r="3"/><circle cx="668.7" cy="119.9" r="3"/><circle cx="652.7" cy="181.4" r="3"/><circle cx="708.8" cy="105.4" r="3"/><circle cx="663.7" cy="137.1" r="3"/><circle cx="638.8" cy="169" r="3"/><circle cx="691" cy="93.7" r="3"/><circle cx="705.1" cy="74" r="3"/><circle cx="634.5" cy="198.3" r="3"/><circle cx="654.7" cy="214.5" r="3"/><circle cx="667.8" cy="156.1" r="3"/><circle cx="669.9" cy="68.5" r="3"/><circle cx="673.9" cy="174.7" r="3"/><circle cx="634.9" cy="217.4" r="3"/><circle cx="690.1" cy="149.7" r="3"/><circle cx="661" cy="197.7" r="3"/><circle cx="693.9" cy="174.2" r="3"/><circle cx="695.7" cy="196.9" r="3"/><circle cx="696" cy="38.6" r="3"/><circle cx="703.9" cy="136.9" r="3"/><circle cx="674.6" cy="211.9" r="3"/><circle cx="704.7" cy="224.7" r="3"/><circle cx="689.3" cy="112.5" r="3"/><circle cx="624.9" cy="236.7" r="3"/><circle cx="683.5" cy="228.2" r="3"/><circle cx="650.5" cy="234.2" r="3"/></g>
  <text x="499" y="258" class="t2">closest pair: 1.00 r</text>
</svg>
<figcaption>About the same number of points three ways. Uniform sampling clumps and leaves holes; a jittered grid still allows near-touching pairs across cell borders; Poisson disk sampling enforces the minimum spacing <em>r</em> everywhere.</figcaption>
</figure>

In production, placement is usually a chain of filters over candidate points: sample, reject by slope, altitude, or biome, thin by density maps painted by artists, then enforce spacing between asset types. Unreal's PCG Framework and Houdini scattering tools are built around exactly this point-processing model.

## Cellular Automata

A **cellular automaton** (CA) is a grid of cells whose next state depends on its current state and its neighbors'. Simple local rules produce coherent global structure, which makes CAs cheap generators for caves and organic regions. The general update rule is

$$
c_{t+1}(x) = R\Big(c_t(x),\ \sum_{j \in N(x)} c_t(j)\Big)
$$

where $N(x)$ is the neighborhood and $R$ the transition rule. Conway's Game of Life is the best-known example (a live cell survives with 2 or 3 live neighbors; a dead cell is born with exactly 3).

### Cave Generation

Fill a grid randomly with wall and floor, then repeatedly apply a smoothing rule that takes a majority vote over the 8-cell Moore neighborhood:

```python
def generate_cave(width, height, fill_prob, iterations, rng):
    grid = [[1 if rng.random() < fill_prob else 0 for _ in range(width)]
            for _ in range(height)]
    for _ in range(iterations):
        new = [[0] * width for _ in range(height)]
        for y in range(height):
            for x in range(width):
                walls = count_wall_neighbors(grid, x, y)   # out-of-bounds counts as wall
                if walls > 4:
                    new[y][x] = 1
                elif walls < 4:
                    new[y][x] = 0
                else:
                    new[y][x] = grid[y][x]
        grid = new
    return grid
```

<figure class="fig">
<svg viewBox="0 0 724 232" role="img" aria-label="A 52 by 40 grid of random walls, the same grid after one smoothing pass, and after five passes when it has become smooth caves with several disconnected pockets">
  <text x="10" y="18" class="th">Random fill, 45% wall</text>
  <rect class="box" x="10" y="28" width="208" height="160"/>
  <path class="head" d="M22 28h4v4h-4zM38 28h12v4h-12zM54 28h4v4h-4zM62 28h4v4h-4zM74 28h4v4h-4zM82 28h4v4h-4zM94 28h4v4h-4zM110 28h4v4h-4zM126 28h8v4h-8zM146 28h4v4h-4zM162 28h12v4h-12zM178 28h4v4h-4zM186 28h4v4h-4zM198 28h4v4h-4zM214 28h4v4h-4zM10 32h4v4h-4zM18 32h4v4h-4zM34 32h4v4h-4zM46 32h8v4h-8zM62 32h8v4h-8zM74 32h4v4h-4zM82 32h4v4h-4zM94 32h8v4h-8zM110 32h4v4h-4zM122 32h4v4h-4zM138 32h24v4h-24zM182 32h4v4h-4zM190 32h4v4h-4zM206 32h12v4h-12zM14 36h4v4h-4zM22 36h12v4h-12zM42 36h4v4h-4zM58 36h4v4h-4zM70 36h20v4h-20zM98 36h4v4h-4zM106 36h4v4h-4zM126 36h4v4h-4zM138 36h8v4h-8zM158 36h4v4h-4zM174 36h8v4h-8zM194 36h8v4h-8zM10 40h8v4h-8zM26 40h4v4h-4zM46 40h4v4h-4zM58 40h4v4h-4zM70 40h4v4h-4zM86 40h8v4h-8zM98 40h4v4h-4zM106 40h8v4h-8zM126 40h8v4h-8zM138 40h4v4h-4zM150 40h4v4h-4zM158 40h12v4h-12zM174 40h4v4h-4zM182 40h12v4h-12zM198 40h16v4h-16zM14 44h12v4h-12zM30 44h4v4h-4zM42 44h4v4h-4zM50 44h4v4h-4zM58 44h4v4h-4zM74 44h4v4h-4zM82 44h4v4h-4zM94 44h8v4h-8zM114 44h24v4h-24zM142 44h4v4h-4zM150 44h8v4h-8zM162 44h8v4h-8zM174 44h4v4h-4zM186 44h4v4h-4zM202 44h8v4h-8zM22 48h8v4h-8zM38 48h16v4h-16zM58 48h12v4h-12zM74 48h4v4h-4zM86 48h12v4h-12zM110 48h12v4h-12zM130 48h4v4h-4zM138 48h4v4h-4zM146 48h4v4h-4zM166 48h4v4h-4zM174 48h4v4h-4zM186 48h8v4h-8zM206 48h4v4h-4zM22 52h4v4h-4zM38 52h8v4h-8zM50 52h28v4h-28zM82 52h16v4h-16zM106 52h4v4h-4zM126 52h4v4h-4zM146 52h8v4h-8zM158 52h4v4h-4zM174 52h4v4h-4zM182 52h4v4h-4zM190 52h8v4h-8zM206 52h12v4h-12zM14 56h8v4h-8zM26 56h4v4h-4zM34 56h4v4h-4zM42 56h8v4h-8zM54 56h4v4h-4zM62 56h20v4h-20zM94 56h4v4h-4zM110 56h4v4h-4zM118 56h4v4h-4zM142 56h16v4h-16zM166 56h16v4h-16zM186 56h8v4h-8zM198 56h4v4h-4zM206 56h8v4h-8zM10 60h8v4h-8zM42 60h12v4h-12zM58 60h8v4h-8zM74 60h20v4h-20zM102 60h8v4h-8zM118 60h4v4h-4zM130 60h4v4h-4zM146 60h4v4h-4zM178 60h12v4h-12zM202 60h12v4h-12zM10 64h12v4h-12zM34 64h4v4h-4zM50 64h4v4h-4zM58 64h12v4h-12zM74 64h8v4h-8zM86 64h4v4h-4zM98 64h4v4h-4zM106 64h8v4h-8zM118 64h32v4h-32zM162 64h4v4h-4zM170 64h4v4h-4zM182 64h8v4h-8zM202 64h8v4h-8zM214 64h4v4h-4zM14 68h8v4h-8zM26 68h8v4h-8zM50 68h8v4h-8zM78 68h4v4h-4zM86 68h4v4h-4zM94 68h4v4h-4zM118 68h4v4h-4zM126 68h4v4h-4zM134 68h20v4h-20zM162 68h4v4h-4zM174 68h12v4h-12zM202 68h4v4h-4zM10 72h4v4h-4zM18 72h4v4h-4zM38 72h12v4h-12zM54 72h4v4h-4zM66 72h4v4h-4zM78 72h4v4h-4zM86 72h4v4h-4zM94 72h4v4h-4zM102 72h8v4h-8zM118 72h24v4h-24zM154 72h4v4h-4zM162 72h4v4h-4zM190 72h4v4h-4zM206 72h8v4h-8zM10 76h4v4h-4zM26 76h8v4h-8zM38 76h8v4h-8zM50 76h8v4h-8zM70 76h16v4h-16zM102 76h4v4h-4zM122 76h12v4h-12zM138 76h4v4h-4zM150 76h4v4h-4zM158 76h8v4h-8zM170 76h4v4h-4zM182 76h4v4h-4zM206 76h4v4h-4zM14 80h12v4h-12zM30 80h12v4h-12zM46 80h4v4h-4zM62 80h4v4h-4zM70 80h8v4h-8zM82 80h12v4h-12zM102 80h4v4h-4zM114 80h4v4h-4zM122 80h4v4h-4zM138 80h8v4h-8zM154 80h12v4h-12zM170 80h12v4h-12zM186 80h4v4h-4zM194 80h4v4h-4zM202 80h4v4h-4zM10 84h8v4h-8zM22 84h12v4h-12zM38 84h8v4h-8zM58 84h8v4h-8zM74 84h4v4h-4zM82 84h4v4h-4zM94 84h4v4h-4zM102 84h8v4h-8zM114 84h4v4h-4zM138 84h20v4h-20zM162 84h8v4h-8zM186 84h4v4h-4zM206 84h12v4h-12zM10 88h4v4h-4zM18 88h4v4h-4zM30 88h12v4h-12zM50 88h4v4h-4zM58 88h20v4h-20zM82 88h8v4h-8zM94 88h4v4h-4zM102 88h8v4h-8zM118 88h8v4h-8zM142 88h16v4h-16zM174 88h4v4h-4zM182 88h12v4h-12zM198 88h4v4h-4zM214 88h4v4h-4zM18 92h12v4h-12zM38 92h8v4h-8zM58 92h16v4h-16zM78 92h4v4h-4zM86 92h4v4h-4zM138 92h12v4h-12zM162 92h8v4h-8zM174 92h4v4h-4zM182 92h8v4h-8zM198 92h8v4h-8zM214 92h4v4h-4zM10 96h4v4h-4zM26 96h4v4h-4zM38 96h4v4h-4zM46 96h8v4h-8zM58 96h16v4h-16zM78 96h4v4h-4zM86 96h4v4h-4zM94 96h8v4h-8zM114 96h4v4h-4zM130 96h4v4h-4zM150 96h4v4h-4zM162 96h8v4h-8zM182 96h4v4h-4zM198 96h8v4h-8zM210 96h4v4h-4zM14 100h12v4h-12zM38 100h4v4h-4zM46 100h8v4h-8zM58 100h4v4h-4zM66 100h12v4h-12zM90 100h4v4h-4zM102 100h8v4h-8zM118 100h4v4h-4zM130 100h4v4h-4zM138 100h4v4h-4zM150 100h4v4h-4zM162 100h12v4h-12zM178 100h4v4h-4zM186 100h4v4h-4zM194 100h4v4h-4zM202 100h4v4h-4zM10 104h8v4h-8zM26 104h8v4h-8zM38 104h8v4h-8zM50 104h4v4h-4zM66 104h4v4h-4zM74 104h4v4h-4zM82 104h4v4h-4zM94 104h4v4h-4zM114 104h4v4h-4zM126 104h4v4h-4zM134 104h4v4h-4zM150 104h4v4h-4zM162 104h4v4h-4zM174 104h24v4h-24zM214 104h4v4h-4zM10 108h16v4h-16zM34 108h4v4h-4zM58 108h4v4h-4zM70 108h4v4h-4zM78 108h24v4h-24zM110 108h4v4h-4zM150 108h4v4h-4zM162 108h4v4h-4zM170 108h4v4h-4zM182 108h4v4h-4zM190 108h8v4h-8zM206 108h12v4h-12zM14 112h4v4h-4zM30 112h16v4h-16zM54 112h8v4h-8zM74 112h8v4h-8zM86 112h24v4h-24zM118 112h4v4h-4zM138 112h4v4h-4zM146 112h4v4h-4zM158 112h8v4h-8zM170 112h20v4h-20zM194 112h4v4h-4zM10 116h4v4h-4zM18 116h8v4h-8zM38 116h4v4h-4zM54 116h4v4h-4zM66 116h12v4h-12zM82 116h4v4h-4zM90 116h4v4h-4zM102 116h12v4h-12zM118 116h12v4h-12zM134 116h4v4h-4zM150 116h4v4h-4zM158 116h4v4h-4zM186 116h12v4h-12zM18 120h4v4h-4zM26 120h4v4h-4zM38 120h8v4h-8zM58 120h8v4h-8zM70 120h4v4h-4zM90 120h4v4h-4zM98 120h4v4h-4zM110 120h24v4h-24zM138 120h16v4h-16zM166 120h4v4h-4zM174 120h12v4h-12zM190 120h4v4h-4zM18 124h8v4h-8zM34 124h8v4h-8zM46 124h8v4h-8zM58 124h4v4h-4zM66 124h4v4h-4zM86 124h8v4h-8zM102 124h4v4h-4zM110 124h8v4h-8zM126 124h4v4h-4zM134 124h16v4h-16zM158 124h4v4h-4zM166 124h4v4h-4zM194 124h4v4h-4zM10 128h4v4h-4zM22 128h8v4h-8zM38 128h4v4h-4zM46 128h4v4h-4zM62 128h4v4h-4zM78 128h8v4h-8zM94 128h4v4h-4zM102 128h4v4h-4zM114 128h8v4h-8zM130 128h24v4h-24zM162 128h4v4h-4zM178 128h8v4h-8zM190 128h4v4h-4zM214 128h4v4h-4zM18 132h4v4h-4zM26 132h12v4h-12zM50 132h4v4h-4zM66 132h12v4h-12zM82 132h4v4h-4zM102 132h12v4h-12zM118 132h4v4h-4zM126 132h4v4h-4zM146 132h12v4h-12zM162 132h8v4h-8zM178 132h4v4h-4zM198 132h4v4h-4zM210 132h8v4h-8zM26 136h20v4h-20zM54 136h8v4h-8zM70 136h8v4h-8zM86 136h4v4h-4zM94 136h4v4h-4zM102 136h16v4h-16zM122 136h4v4h-4zM134 136h4v4h-4zM146 136h4v4h-4zM154 136h4v4h-4zM166 136h4v4h-4zM174 136h4v4h-4zM186 136h12v4h-12zM202 136h4v4h-4zM210 136h8v4h-8zM10 140h4v4h-4zM22 140h4v4h-4zM38 140h8v4h-8zM50 140h4v4h-4zM58 140h4v4h-4zM74 140h4v4h-4zM82 140h4v4h-4zM94 140h4v4h-4zM102 140h4v4h-4zM110 140h12v4h-12zM170 140h4v4h-4zM178 140h12v4h-12zM194 140h4v4h-4zM210 140h4v4h-4zM14 144h12v4h-12zM30 144h4v4h-4zM38 144h4v4h-4zM46 144h4v4h-4zM54 144h4v4h-4zM62 144h4v4h-4zM74 144h4v4h-4zM102 144h12v4h-12zM122 144h8v4h-8zM138 144h12v4h-12zM162 144h12v4h-12zM178 144h12v4h-12zM202 144h4v4h-4zM10 148h4v4h-4zM22 148h16v4h-16zM42 148h4v4h-4zM50 148h4v4h-4zM58 148h12v4h-12zM74 148h4v4h-4zM82 148h12v4h-12zM98 148h4v4h-4zM122 148h4v4h-4zM138 148h12v4h-12zM158 148h4v4h-4zM174 148h12v4h-12zM194 148h8v4h-8zM206 148h4v4h-4zM10 152h8v4h-8zM26 152h4v4h-4zM38 152h8v4h-8zM50 152h8v4h-8zM62 152h4v4h-4zM74 152h8v4h-8zM86 152h4v4h-4zM102 152h4v4h-4zM110 152h4v4h-4zM122 152h4v4h-4zM134 152h8v4h-8zM154 152h16v4h-16zM182 152h8v4h-8zM198 152h8v4h-8zM214 152h4v4h-4zM10 156h8v4h-8zM34 156h4v4h-4zM62 156h12v4h-12zM86 156h8v4h-8zM98 156h4v4h-4zM110 156h24v4h-24zM138 156h12v4h-12zM162 156h24v4h-24zM198 156h8v4h-8zM14 160h4v4h-4zM30 160h4v4h-4zM46 160h8v4h-8zM78 160h4v4h-4zM102 160h8v4h-8zM114 160h4v4h-4zM142 160h4v4h-4zM166 160h4v4h-4zM182 160h12v4h-12zM198 160h12v4h-12zM214 160h4v4h-4zM14 164h4v4h-4zM22 164h4v4h-4zM30 164h4v4h-4zM38 164h4v4h-4zM62 164h8v4h-8zM78 164h8v4h-8zM102 164h4v4h-4zM114 164h4v4h-4zM122 164h4v4h-4zM134 164h4v4h-4zM142 164h4v4h-4zM150 164h4v4h-4zM158 164h4v4h-4zM166 164h4v4h-4zM190 164h4v4h-4zM198 164h12v4h-12zM14 168h4v4h-4zM22 168h16v4h-16zM42 168h4v4h-4zM58 168h12v4h-12zM74 168h8v4h-8zM86 168h16v4h-16zM114 168h20v4h-20zM142 168h4v4h-4zM150 168h8v4h-8zM170 168h4v4h-4zM186 168h4v4h-4zM202 168h16v4h-16zM14 172h12v4h-12zM38 172h8v4h-8zM58 172h4v4h-4zM78 172h4v4h-4zM86 172h12v4h-12zM130 172h4v4h-4zM146 172h8v4h-8zM158 172h8v4h-8zM194 172h4v4h-4zM214 172h4v4h-4zM22 176h4v4h-4zM30 176h4v4h-4zM38 176h8v4h-8zM50 176h8v4h-8zM66 176h12v4h-12zM90 176h20v4h-20zM122 176h4v4h-4zM130 176h4v4h-4zM142 176h8v4h-8zM154 176h8v4h-8zM174 176h8v4h-8zM202 176h4v4h-4zM214 176h4v4h-4zM10 180h8v4h-8zM22 180h4v4h-4zM34 180h4v4h-4zM42 180h4v4h-4zM50 180h4v4h-4zM66 180h4v4h-4zM74 180h4v4h-4zM82 180h4v4h-4zM102 180h8v4h-8zM118 180h8v4h-8zM130 180h4v4h-4zM142 180h4v4h-4zM154 180h8v4h-8zM166 180h4v4h-4zM178 180h12v4h-12zM194 180h8v4h-8zM210 180h4v4h-4zM18 184h4v4h-4zM30 184h8v4h-8zM42 184h8v4h-8zM58 184h16v4h-16zM82 184h4v4h-4zM102 184h8v4h-8zM114 184h16v4h-16zM134 184h4v4h-4zM142 184h4v4h-4zM158 184h4v4h-4zM166 184h12v4h-12zM186 184h4v4h-4zM202 184h4v4h-4zM210 184h4v4h-4z"/>
  <text x="250" y="18" class="th">After 1 pass</text>
  <rect class="box" x="250" y="28" width="208" height="160"/>
  <path class="head" d="M250 28h16v4h-16zM274 28h68v4h-68zM346 28h12v4h-12zM362 28h76v4h-76zM442 28h16v4h-16zM250 32h4v4h-4zM282 32h8v4h-8zM310 32h16v4h-16zM382 32h8v4h-8zM454 32h4v4h-4zM250 36h8v4h-8zM310 36h20v4h-20zM334 36h4v4h-4zM342 36h4v4h-4zM378 36h12v4h-12zM394 36h12v4h-12zM418 36h4v4h-4zM426 36h4v4h-4zM434 36h4v4h-4zM442 36h16v4h-16zM250 40h20v4h-20zM314 40h16v4h-16zM334 40h4v4h-4zM342 40h4v4h-4zM362 40h20v4h-20zM394 40h12v4h-12zM410 40h4v4h-4zM418 40h4v4h-4zM438 40h12v4h-12zM250 44h4v4h-4zM258 44h12v4h-12zM282 44h8v4h-8zM294 44h4v4h-4zM302 44h4v4h-4zM326 44h12v4h-12zM350 44h28v4h-28zM402 44h12v4h-12zM426 44h8v4h-8zM442 44h8v4h-8zM258 48h12v4h-12zM278 48h36v4h-36zM318 48h4v4h-4zM326 48h12v4h-12zM354 48h20v4h-20zM386 48h8v4h-8zM410 48h4v4h-4zM426 48h8v4h-8zM446 48h12v4h-12zM262 52h4v4h-4zM278 52h44v4h-44zM326 52h12v4h-12zM354 52h4v4h-4zM382 52h12v4h-12zM410 52h12v4h-12zM426 52h12v4h-12zM446 52h12v4h-12zM250 56h4v4h-4zM278 56h56v4h-56zM386 56h8v4h-8zM414 56h20v4h-20zM442 56h16v4h-16zM250 60h12v4h-12zM286 60h40v4h-40zM346 60h4v4h-4zM354 60h4v4h-4zM362 60h4v4h-4zM382 60h12v4h-12zM414 60h16v4h-16zM442 60h16v4h-16zM250 64h12v4h-12zM286 64h20v4h-20zM314 64h20v4h-20zM362 64h28v4h-28zM418 64h12v4h-12zM442 64h8v4h-8zM454 64h4v4h-4zM250 68h12v4h-12zM290 68h8v4h-8zM322 68h4v4h-4zM330 68h4v4h-4zM358 68h32v4h-32zM446 68h4v4h-4zM454 68h4v4h-4zM250 72h8v4h-8zM282 72h16v4h-16zM314 72h12v4h-12zM362 72h24v4h-24zM398 72h4v4h-4zM250 76h8v4h-8zM274 76h20v4h-20zM310 76h20v4h-20zM358 76h24v4h-24zM394 76h16v4h-16zM250 80h36v4h-36zM310 80h20v4h-20zM378 80h32v4h-32zM454 80h4v4h-4zM250 84h36v4h-36zM298 84h36v4h-36zM338 84h12v4h-12zM358 84h4v4h-4zM378 84h24v4h-24zM422 84h12v4h-12zM454 84h4v4h-4zM250 88h36v4h-36zM298 88h28v4h-28zM378 88h16v4h-16zM422 88h8v4h-8zM450 88h8v4h-8zM250 92h4v4h-4zM262 92h4v4h-4zM274 92h12v4h-12zM294 92h24v4h-24zM322 92h4v4h-4zM330 92h4v4h-4zM382 92h12v4h-12zM418 92h12v4h-12zM438 92h8v4h-8zM454 92h4v4h-4zM250 96h4v4h-4zM258 96h8v4h-8zM282 96h8v4h-8zM294 96h24v4h-24zM402 96h12v4h-12zM422 96h4v4h-4zM438 96h8v4h-8zM454 96h4v4h-4zM250 100h8v4h-8zM282 100h16v4h-16zM302 100h16v4h-16zM402 100h8v4h-8zM418 100h16v4h-16zM438 100h4v4h-4zM454 100h4v4h-4zM250 104h16v4h-16zM310 104h12v4h-12zM326 104h12v4h-12zM406 104h4v4h-4zM414 104h24v4h-24zM454 104h4v4h-4zM250 108h12v4h-12zM270 108h12v4h-12zM314 108h28v4h-28zM406 108h4v4h-4zM414 108h24v4h-24zM454 108h4v4h-4zM250 112h12v4h-12zM274 112h8v4h-8zM310 112h40v4h-40zM422 112h16v4h-16zM454 112h4v4h-4zM250 116h4v4h-4zM274 116h12v4h-12zM298 116h4v4h-4zM310 116h8v4h-8zM326 116h44v4h-44zM382 116h8v4h-8zM414 116h20v4h-20zM258 120h8v4h-8zM278 120h8v4h-8zM302 120h12v4h-12zM326 120h4v4h-4zM346 120h44v4h-44zM430 120h4v4h-4zM262 124h4v4h-4zM278 124h8v4h-8zM302 124h4v4h-4zM350 124h44v4h-44zM418 124h4v4h-4zM262 128h16v4h-16zM346 128h12v4h-12zM370 128h24v4h-24zM402 128h4v4h-4zM454 128h4v4h-4zM262 132h20v4h-20zM310 132h12v4h-12zM338 132h24v4h-24zM382 132h12v4h-12zM450 132h8v4h-8zM266 136h16v4h-16zM294 136h4v4h-4zM310 136h12v4h-12zM338 136h24v4h-24zM390 136h4v4h-4zM422 136h4v4h-4zM430 136h4v4h-4zM450 136h8v4h-8zM250 140h4v4h-4zM266 140h4v4h-4zM274 140h12v4h-12zM294 140h8v4h-8zM338 140h24v4h-24zM406 140h28v4h-28zM454 140h4v4h-4zM250 144h4v4h-4zM258 144h12v4h-12zM274 144h16v4h-16zM294 144h12v4h-12zM318 144h4v4h-4zM346 144h4v4h-4zM382 144h4v4h-4zM414 144h16v4h-16zM250 148h56v4h-56zM318 148h4v4h-4zM346 148h4v4h-4zM378 148h8v4h-8zM398 148h12v4h-12zM418 148h12v4h-12zM438 148h8v4h-8zM250 152h8v4h-8zM270 152h4v4h-4zM278 152h4v4h-4zM298 152h16v4h-16zM322 152h12v4h-12zM358 152h12v4h-12zM374 152h12v4h-12zM398 152h28v4h-28zM438 152h8v4h-8zM250 156h8v4h-8zM346 156h16v4h-16zM378 156h8v4h-8zM402 156h12v4h-12zM418 156h12v4h-12zM438 156h8v4h-8zM454 156h4v4h-4zM250 160h4v4h-4zM306 160h4v4h-4zM350 160h12v4h-12zM378 160h12v4h-12zM402 160h12v4h-12zM426 160h4v4h-4zM434 160h16v4h-16zM250 164h4v4h-4zM258 164h4v4h-4zM266 164h12v4h-12zM302 164h4v4h-4zM318 164h8v4h-8zM358 164h4v4h-4zM386 164h4v4h-4zM426 164h4v4h-4zM438 164h20v4h-20zM250 168h4v4h-4zM258 168h12v4h-12zM274 168h8v4h-8zM302 168h4v4h-4zM318 168h20v4h-20zM358 168h4v4h-4zM366 168h4v4h-4zM386 168h12v4h-12zM442 168h16v4h-16zM250 172h4v4h-4zM258 172h12v4h-12zM274 172h12v4h-12zM302 172h4v4h-4zM310 172h8v4h-8zM326 172h16v4h-16zM366 172h4v4h-4zM386 172h16v4h-16zM450 172h8v4h-8zM250 176h4v4h-4zM258 176h4v4h-4zM278 176h12v4h-12zM310 176h4v4h-4zM330 176h16v4h-16zM366 176h4v4h-4zM386 176h20v4h-20zM454 176h4v4h-4zM250 180h4v4h-4zM274 180h16v4h-16zM302 180h12v4h-12zM338 180h12v4h-12zM358 180h12v4h-12zM394 180h12v4h-12zM410 180h16v4h-16zM454 180h4v4h-4zM250 184h80v4h-80zM338 184h52v4h-52zM394 184h64v4h-64z"/>
  <text x="490" y="18" class="th">After 5 passes</text>
  <rect class="box" x="490" y="28" width="208" height="160"/>
  <path class="head" d="M490 28h16v4h-16zM514 28h184v4h-184zM490 32h12v4h-12zM522 32h8v4h-8zM546 32h32v4h-32zM606 32h44v4h-44zM678 32h20v4h-20zM490 36h12v4h-12zM550 36h24v4h-24zM606 36h20v4h-20zM634 36h16v4h-16zM682 36h16v4h-16zM490 40h16v4h-16zM554 40h20v4h-20zM602 40h20v4h-20zM638 40h8v4h-8zM682 40h16v4h-16zM490 44h16v4h-16zM522 44h16v4h-16zM550 44h28v4h-28zM602 44h16v4h-16zM642 44h12v4h-12zM682 44h16v4h-16zM490 48h12v4h-12zM518 48h60v4h-60zM602 48h12v4h-12zM650 48h4v4h-4zM686 48h12v4h-12zM490 52h8v4h-8zM518 52h60v4h-60zM650 52h20v4h-20zM686 52h12v4h-12zM490 56h4v4h-4zM522 56h52v4h-52zM622 56h12v4h-12zM654 56h20v4h-20zM682 56h16v4h-16zM490 60h8v4h-8zM522 60h48v4h-48zM618 60h16v4h-16zM654 60h16v4h-16zM682 60h16v4h-16zM490 64h12v4h-12zM526 64h44v4h-44zM606 64h24v4h-24zM658 64h8v4h-8zM686 64h12v4h-12zM490 68h12v4h-12zM526 68h16v4h-16zM554 68h16v4h-16zM602 68h28v4h-28zM694 68h4v4h-4zM490 72h12v4h-12zM522 72h16v4h-16zM554 72h16v4h-16zM602 72h32v4h-32zM490 76h16v4h-16zM514 76h20v4h-20zM550 76h20v4h-20zM606 76h32v4h-32zM490 80h40v4h-40zM546 80h24v4h-24zM614 80h28v4h-28zM694 80h4v4h-4zM490 84h36v4h-36zM542 84h28v4h-28zM618 84h24v4h-24zM694 84h4v4h-4zM490 88h40v4h-40zM538 88h28v4h-28zM618 88h20v4h-20zM694 88h4v4h-4zM490 92h72v4h-72zM622 92h8v4h-8zM662 92h8v4h-8zM694 92h4v4h-4zM490 96h16v4h-16zM518 96h44v4h-44zM658 96h16v4h-16zM694 96h4v4h-4zM490 100h12v4h-12zM526 100h40v4h-40zM654 100h24v4h-24zM694 100h4v4h-4zM490 104h12v4h-12zM546 104h32v4h-32zM654 104h24v4h-24zM694 104h4v4h-4zM490 108h12v4h-12zM550 108h32v4h-32zM654 108h24v4h-24zM694 108h4v4h-4zM490 112h8v4h-8zM550 112h40v4h-40zM658 112h20v4h-20zM694 112h4v4h-4zM490 116h4v4h-4zM514 116h12v4h-12zM554 116h56v4h-56zM662 116h12v4h-12zM490 120h4v4h-4zM514 120h12v4h-12zM582 120h48v4h-48zM510 124h12v4h-12zM586 124h48v4h-48zM506 128h16v4h-16zM586 128h48v4h-48zM694 128h4v4h-4zM502 132h20v4h-20zM582 132h24v4h-24zM622 132h8v4h-8zM690 132h8v4h-8zM502 136h20v4h-20zM582 136h20v4h-20zM690 136h8v4h-8zM490 140h36v4h-36zM534 140h8v4h-8zM582 140h16v4h-16zM654 140h12v4h-12zM694 140h4v4h-4zM490 144h56v4h-56zM586 144h8v4h-8zM650 144h20v4h-20zM490 148h56v4h-56zM646 148h24v4h-24zM490 152h12v4h-12zM646 152h24v4h-24zM694 152h4v4h-4zM490 156h8v4h-8zM646 156h20v4h-20zM682 156h16v4h-16zM490 160h12v4h-12zM622 160h8v4h-8zM678 160h20v4h-20zM490 164h16v4h-16zM626 164h8v4h-8zM678 164h20v4h-20zM490 168h32v4h-32zM570 168h8v4h-8zM626 168h12v4h-12zM682 168h16v4h-16zM490 172h36v4h-36zM566 172h16v4h-16zM626 172h16v4h-16zM686 172h12v4h-12zM490 176h40v4h-40zM546 176h8v4h-8zM566 176h20v4h-20zM626 176h20v4h-20zM686 176h12v4h-12zM490 180h44v4h-44zM542 180h16v4h-16zM566 180h24v4h-24zM598 180h16v4h-16zM622 180h44v4h-44zM686 180h12v4h-12zM490 184h208v4h-208z"/>
  <path class="f3" d="M578 32h28v4h-28zM650 32h28v4h-28zM574 36h32v4h-32zM626 36h8v4h-8zM650 36h32v4h-32zM574 40h28v4h-28zM622 40h16v4h-16zM646 40h36v4h-36zM578 44h24v4h-24zM618 44h24v4h-24zM654 44h28v4h-28zM578 48h24v4h-24zM614 48h36v4h-36zM654 48h32v4h-32zM578 52h72v4h-72zM670 52h16v4h-16zM574 56h48v4h-48zM634 56h20v4h-20zM674 56h8v4h-8zM570 60h48v4h-48zM634 60h20v4h-20zM670 60h12v4h-12zM570 64h36v4h-36zM630 64h28v4h-28zM666 64h20v4h-20zM570 68h32v4h-32zM630 68h64v4h-64zM570 72h32v4h-32zM634 72h64v4h-64zM570 76h36v4h-36zM638 76h60v4h-60zM570 80h44v4h-44zM642 80h52v4h-52zM570 84h48v4h-48zM642 84h52v4h-52zM566 88h52v4h-52zM638 88h56v4h-56zM562 92h60v4h-60zM630 92h32v4h-32zM670 92h24v4h-24zM506 96h12v4h-12zM562 96h96v4h-96zM674 96h20v4h-20zM502 100h24v4h-24zM566 100h88v4h-88zM678 100h16v4h-16zM502 104h44v4h-44zM578 104h76v4h-76zM678 104h16v4h-16zM502 108h48v4h-48zM582 108h72v4h-72zM678 108h16v4h-16zM498 112h52v4h-52zM590 112h68v4h-68zM678 112h16v4h-16zM494 116h20v4h-20zM526 116h28v4h-28zM610 116h52v4h-52zM674 116h24v4h-24zM494 120h20v4h-20zM526 120h56v4h-56zM630 120h68v4h-68zM490 124h20v4h-20zM522 124h64v4h-64zM634 124h64v4h-64zM490 128h16v4h-16zM522 128h64v4h-64zM634 128h60v4h-60zM490 132h12v4h-12zM522 132h60v4h-60zM606 132h16v4h-16zM630 132h60v4h-60zM490 136h12v4h-12zM522 136h60v4h-60zM602 136h88v4h-88zM526 140h8v4h-8zM542 140h40v4h-40zM598 140h56v4h-56zM666 140h28v4h-28zM546 144h40v4h-40zM594 144h56v4h-56zM670 144h28v4h-28zM546 148h100v4h-100zM670 148h28v4h-28zM502 152h144v4h-144zM670 152h24v4h-24zM498 156h148v4h-148zM666 156h16v4h-16zM502 160h120v4h-120zM630 160h48v4h-48zM506 164h120v4h-120zM634 164h44v4h-44zM522 168h48v4h-48zM578 168h48v4h-48zM638 168h44v4h-44zM526 172h40v4h-40zM582 172h44v4h-44zM642 172h44v4h-44zM530 176h16v4h-16zM554 176h12v4h-12zM586 176h40v4h-40zM646 176h40v4h-40zM534 180h8v4h-8zM558 180h8v4h-8zM590 180h8v4h-8zM614 180h8v4h-8zM666 180h20v4h-20z"/>
  <path class="f2" d="M506 28h8v4h-8zM502 32h20v4h-20zM530 32h16v4h-16zM502 36h48v4h-48zM506 40h48v4h-48zM506 44h16v4h-16zM538 44h12v4h-12zM502 48h16v4h-16zM498 52h20v4h-20zM494 56h28v4h-28zM498 60h24v4h-24zM502 64h24v4h-24zM502 68h24v4h-24zM542 68h12v4h-12zM502 72h20v4h-20zM538 72h16v4h-16zM506 76h8v4h-8zM534 76h16v4h-16zM530 80h16v4h-16zM526 84h16v4h-16zM530 88h8v4h-8z"/>
  <text x="490" y="206" class="t2"><tspan class="th">Green:</tspan> main cave, 1104 cells</text>
  <text x="490" y="224" class="t2"><tspan class="th">Orange:</tspan> 2 cut-off pockets</text>
</svg>
<figcaption>The majority rule applied to one random grid. Most of the shape appears in the first pass. The pockets left at the end are why a flood fill has to follow: nothing in a local rule can see that they are unreachable.</figcaption>
</figure>

A fill probability around 0.45 with 4 to 5 iterations is a common starting point. Raw output usually contains disconnected pockets, so **post-processing is required**: flood-fill to find connected regions, keep the largest (or carve tunnels to join the others), and fill the rest. Only then is the cave guaranteed to be traversable.

## L-Systems

**Lindenmayer systems** are parallel rewriting grammars introduced by Aristid Lindenmayer (1968) to model plant growth. Start from an **axiom**, rewrite every symbol simultaneously using **production rules** for several generations, then interpret the resulting string as **turtle-graphics** commands:

```
Axiom:  X
Rules:  X -> F+[[X]-X]-F[-FX]+X
        F -> FF
Angle:  25 degrees

F  draw forward        +  turn left by the angle
[  push position and heading onto a stack
]  pop position and heading       -  turn right by the angle
```

Each `[ ... ]` pair is a branch: save the turtle state, draw the sub-branch, and return to the trunk.

```python
def expand(axiom, rules, generations):
    s = axiom
    for _ in range(generations):
        s = "".join(rules.get(ch, ch) for ch in s)   # parallel rewrite
    return s
```

<figure class="fig">
<svg viewBox="0 0 724 300" role="img" aria-label="The plant L-system drawn after two, three, four and five generations, growing from a few twigs to a fern-like plant">
  <path class="s3" stroke-linecap="round" d="M33.7 250L41.5 233.3L41.5 224.2L41.5 215L45.4 206.7M41.5 233.3L45.4 225L49.3 216.7L56.3 210.8M41.5 233.3L49.3 216.7L70.4 199L77.4 193.1L86.3 190.7M49.3 216.7L49.3 207.5L49.3 198.3L53.1 190"/>
  <text x="60" y="274" class="th" text-anchor="middle">2 generations</text>
  <text x="60" y="292" class="t2" text-anchor="middle">89 symbols</text>
  <path class="s3" stroke-linecap="round" d="M131.8 250L144.3 223.1L144.3 208.3L141.2 201.6L138.1 194.9L138.1 187.5M144.3 208.3L144.3 200.9L144.3 193.5L147.5 186.8M144.3 208.3L144.3 193.5L153.7 173.3L156.9 166.6L162.5 161.9M144.3 193.5L141.2 186.8L138.1 180.1L138.1 172.7M144.3 223.1L150.6 209.7L150.6 202.3L150.6 194.9L153.7 188.2M150.6 209.7L153.7 203L156.9 196.3L162.5 191.5M150.6 209.7L156.9 196.3L173.9 182L179.6 177.2L186.7 175.3M156.9 196.3L156.9 188.9L156.9 181.4L160 174.7M144.3 223.1L156.9 196.3L190.9 167.7L194 161L197.2 154.3L202.9 149.5M190.9 167.7L196.6 162.9L202.3 158.2L209.4 156.2M190.9 167.7L202.3 158.2L223.7 152.4L230.9 150.5L238.2 151.8M202.3 158.2L205.4 151.4L208.5 144.7L214.2 140M156.9 196.3L156.9 181.4L153.7 174.7L150.6 168L150.6 160.6M156.9 181.4L156.9 174L156.9 166.6L160 159.9M156.9 181.4L156.9 166.6L166.3 146.5L169.4 139.8L175.1 135M156.9 166.6L153.7 159.9L150.6 153.2L150.6 145.8"/>
  <text x="185" y="274" class="th" text-anchor="middle">3 generations</text>
  <text x="185" y="292" class="t2" text-anchor="middle">379 symbols</text>
  <path class="s3" stroke-linecap="round" d="M266.3 250L284.4 211.1L284.4 189.7L279.9 180L275.8 176.6L271.7 173.1L269.4 168.3M279.9 180L277.6 175.1L275.4 170.3L275.4 164.9M279.9 180L275.4 170.3L275.4 154.2L275.4 148.9L277.6 144M275.4 170.3L271.3 166.8L267.1 163.4L264.9 158.5M284.4 189.7L284.4 179L282.2 174.1L279.9 169.3L279.9 163.9M284.4 179L284.4 173.6L284.4 168.3L286.7 163.4M284.4 179L284.4 168.3L291.2 153.7L293.5 148.9L297.6 145.4M284.4 168.3L282.2 163.4L279.9 158.6L279.9 153.2M284.4 189.7L284.4 168.3L298 139.1L298 133.8L298 128.4L300.3 123.6M298 139.1L300.3 134.3L302.5 129.4L306.6 126M298 139.1L302.5 129.4L314.8 119.1L319 115.6L324.1 114.3M302.5 129.4L302.5 124.1L302.5 118.7L304.8 113.9M284.4 168.3L279.9 158.6L275.8 155.1L271.7 151.7L269.4 146.8M279.9 158.6L277.6 153.7L275.4 148.9L275.4 143.5M279.9 158.6L275.4 148.9L275.4 132.8L275.4 127.4L277.6 122.6M275.4 148.9L271.3 145.4L267.1 142L264.9 137.1M284.4 211.1L293.5 191.7L293.5 181L291.2 176.1L288.9 171.3L288.9 165.9M293.5 181L293.5 175.6L293.5 170.3L295.7 165.4M293.5 181L293.5 170.3L300.3 155.7L302.5 150.9L306.6 147.4M293.5 170.3L291.2 165.4L288.9 160.6L288.9 155.2M293.5 191.7L298 182L298 176.6L298 171.3L300.3 166.4M298 182L300.3 177.2L302.5 172.3L306.6 168.9M298 182L302.5 172.3L314.8 162L319 158.5L324.1 157.1M302.5 172.3L302.5 166.9L302.5 161.6L304.8 156.7M293.5 191.7L302.5 172.3L327.2 151.6L329.4 146.8L331.7 141.9L335.8 138.5M327.2 151.6L331.3 148.2L335.4 144.7L340.5 143.4M327.2 151.6L335.4 144.7L350.9 140.6L356.1 139.2L361.4 140.1M335.4 144.7L337.6 139.9L339.9 135L344 131.6M302.5 172.3L302.5 161.6L300.3 156.7L298 151.9L298 146.5M302.5 161.6L302.5 156.2L302.5 150.9L304.8 146M302.5 161.6L302.5 150.9L309.3 136.3L311.6 131.4L315.7 128M302.5 150.9L300.3 146L298 141.1L298 135.8M284.4 211.1L302.5 172.3L351.8 131L356.3 121.2L356.3 115.9L356.3 110.5L358.6 105.7M356.3 121.2L358.6 116.4L360.9 111.5L365 108.1M356.3 121.2L360.9 111.5L373.2 101.2L377.3 97.8L382.4 96.4M360.9 111.5L360.9 106.2L360.9 100.8L363.1 96M351.8 131L360 124.1L362.3 119.2L364.5 114.4L368.6 110.9M360 124.1L364.1 120.6L368.2 117.2L373.4 115.8M360 124.1L368.2 117.2L383.7 113L388.9 111.6L394.2 112.6M368.2 117.2L370.5 112.3L372.7 107.5L376.8 104M351.8 131L368.2 117.2L399.3 108.9L403.4 105.4L407.5 102L412.7 100.6M399.3 108.9L404.4 107.5L409.6 106.1L414.9 107M399.3 108.9L409.6 106.1L425.5 108.9L430.7 109.8L435.1 112.9M409.6 106.1L413.7 102.6L417.8 99.2L423 97.8M368.2 117.2L372.7 107.5L372.7 102.1L372.7 96.8L375 91.9M372.7 107.5L375 102.6L377.3 97.8L381.4 94.3M372.7 107.5L377.3 97.8L389.6 87.4L393.7 84L398.9 82.6M377.3 97.8L377.3 92.4L377.3 87L379.5 82.2M302.5 172.3L302.5 150.9L298 141.1L293.9 137.7L289.8 134.3L287.5 129.4M298 141.1L295.7 136.3L293.5 131.4L293.5 126.1M298 141.1L293.5 131.4L293.5 115.4L293.5 110L295.7 105.1M293.5 131.4L289.4 128L285.3 124.5L283 119.7M302.5 150.9L302.5 140.1L300.3 135.3L298 130.4L298 125.1M302.5 140.1L302.5 134.8L302.5 129.4L304.8 124.6M302.5 140.1L302.5 129.4L309.3 114.9L311.6 110L315.7 106.6M302.5 129.4L300.3 124.6L298 119.7L298 114.4M302.5 150.9L302.5 129.4L316.1 100.3L316.1 94.9L316.1 89.6L318.4 84.7M316.1 100.3L318.4 95.4L320.6 90.6L324.8 87.1M316.1 100.3L320.6 90.6L333 80.2L337.1 76.8L342.2 75.4M320.6 90.6L320.6 85.2L320.6 79.9L322.9 75M302.5 129.4L298 119.7L293.9 116.3L289.8 112.8L287.5 108M298 119.7L295.7 114.9L293.5 110L293.5 104.6M298 119.7L293.5 110L293.5 93.9L293.5 88.6L295.7 83.7M293.5 110L289.4 106.6L285.3 103.1L283 98.3"/>
  <text x="350" y="274" class="th" text-anchor="middle">4 generations</text>
  <text x="350" y="292" class="t2" text-anchor="middle">1,551 symbols</text>
  <path class="s3" stroke-linecap="round" d="M459.8 250L483.5 199.1L483.5 171L477.6 158.2L472.2 153.7L468.8 152.8L465.4 151.9L462.7 149.7M472.2 153.7L469.5 151.5L466.8 149.2L465.4 146M472.2 153.7L466.8 149.2L462.4 139.7L460.9 136.5L460.9 133M466.8 149.2L463.4 148.3L460.1 147.4L457.4 145.1M477.6 158.2L474.6 151.9L471.9 149.6L469.2 147.4L467.8 144.2M474.6 151.9L473.1 148.7L471.7 145.5L471.7 142M474.6 151.9L471.7 145.5L471.7 135L471.7 131.5L473.1 128.3M471.7 145.5L469 143.3L466.3 141L464.8 137.8M477.6 158.2L471.7 145.5L471.7 124.4L470.2 121.3L468.7 118.1L468.7 114.6M471.7 124.4L471.7 120.9L471.7 117.4L473.1 114.2M471.7 124.4L471.7 117.4L476.1 107.9L477.6 104.7L480.3 102.4M471.7 117.4L470.2 114.2L468.7 111.1L468.7 107.5M471.7 145.5L466.3 141L462.9 140.1L459.5 139.2L456.8 136.9M466.3 141L463.6 138.7L460.9 136.5L459.4 133.3M466.3 141L460.9 136.5L456.4 126.9L455 123.8L455 120.2M460.9 136.5L457.5 135.6L454.1 134.7L451.4 132.4M483.5 171L483.5 156.9L480.6 150.6L477.9 148.3L475.2 146.1L473.7 142.9M480.6 150.6L479.1 147.4L477.6 144.2L477.6 140.7M480.6 150.6L477.6 144.2L477.6 133.7L477.6 130.2L479.1 127M477.6 144.2L474.9 141.9L472.2 139.7L470.7 136.5M483.5 156.9L483.5 149.9L482.1 146.7L480.6 143.5L480.6 140M483.5 149.9L483.5 146.4L483.5 142.9L485 139.7M483.5 149.9L483.5 142.9L488 133.3L489.5 130.2L492.2 127.9M483.5 142.9L482.1 139.7L480.6 136.5L480.6 133M483.5 156.9L483.5 142.9L492.4 123.8L492.4 120.3L492.4 116.8L493.9 113.6M492.4 123.8L493.9 120.6L495.4 117.4L498.1 115.2M492.4 123.8L495.4 117.4L503.5 110.7L506.2 108.4L509.6 107.5M495.4 117.4L495.4 113.9L495.4 110.4L496.9 107.2M483.5 142.9L480.6 136.5L477.9 134.3L475.2 132L473.7 128.8M480.6 136.5L479.1 133.3L477.6 130.2L477.6 126.6M480.6 136.5L477.6 130.2L477.6 119.6L477.6 116.1L479.1 112.9M477.6 130.2L474.9 127.9L472.2 125.6L470.7 122.5M483.5 171L483.5 142.9L501.3 104.7L501.3 97.7L499.9 94.5L498.4 91.3L498.4 87.8M501.3 97.7L501.3 94.2L501.3 90.6L502.8 87.5M501.3 97.7L501.3 90.6L505.8 81.1L507.3 77.9L510 75.7M501.3 90.6L499.9 87.5L498.4 84.3L498.4 80.8M501.3 104.7L504.3 98.3L504.3 94.8L504.3 91.3L505.8 88.1M504.3 98.3L505.8 95.1L507.3 92L510 89.7M504.3 98.3L507.3 92L515.4 85.2L518 82.9L521.4 82M507.3 92L507.3 88.4L507.3 84.9L508.8 81.8M501.3 104.7L507.3 92L523.4 78.4L524.9 75.2L526.4 72.1L529.1 69.8M523.4 78.4L526.1 76.2L528.8 73.9L532.2 73M523.4 78.4L528.8 73.9L539 71.2L542.4 70.3L545.8 70.9M528.8 73.9L530.3 70.7L531.8 67.5L534.5 65.3M507.3 92L507.3 84.9L505.8 81.8L504.3 78.6L504.3 75.1M507.3 84.9L507.3 81.4L507.3 77.9L508.8 74.7M507.3 84.9L507.3 77.9L511.7 68.4L513.2 65.2L515.9 62.9M507.3 77.9L505.8 74.7L504.3 71.5L504.3 68M483.5 142.9L477.6 130.2L472.2 125.6L468.8 124.7L465.4 123.8L462.7 121.6M472.2 125.6L469.5 123.4L466.8 121.1L465.4 117.9M472.2 125.6L466.8 121.1L462.4 111.6L460.9 108.4L460.9 104.9M466.8 121.1L463.4 120.2L460.1 119.3L457.4 117M477.6 130.2L474.6 123.8L471.9 121.5L469.2 119.3L467.8 116.1M474.6 123.8L473.1 120.6L471.7 117.4L471.7 113.9M474.6 123.8L471.7 117.4L471.7 106.9L471.7 103.4L473.1 100.2M471.7 117.4L469 115.2L466.3 112.9L464.8 109.7M477.6 130.2L471.7 117.4L471.7 96.4L470.2 93.2L468.7 90L468.7 86.5M471.7 96.4L471.7 92.8L471.7 89.3L473.1 86.1M471.7 96.4L471.7 89.3L476.1 79.8L477.6 76.6L480.3 74.3M471.7 89.3L470.2 86.1L468.7 83L468.7 79.5M471.7 117.4L466.3 112.9L462.9 112L459.5 111.1L456.8 108.8M466.3 112.9L463.6 110.7L460.9 108.4L459.4 105.2M466.3 112.9L460.9 108.4L456.4 98.8L455 95.7L455 92.2M460.9 108.4L457.5 107.5L454.1 106.6L451.4 104.3M483.5 199.1L495.4 173.6L495.4 159.6L492.4 153.2L489.7 150.9L487.1 148.7L485.6 145.5M492.4 153.2L491 150L489.5 146.8L489.5 143.3M492.4 153.2L489.5 146.8L489.5 136.3L489.5 132.8L491 129.6M489.5 146.8L486.8 144.6L484.1 142.3L482.6 139.1M495.4 159.6L495.4 152.5L493.9 149.4L492.4 146.2L492.4 142.7M495.4 152.5L495.4 149L495.4 145.5L496.9 142.3M495.4 152.5L495.4 145.5L499.9 136L501.3 132.8L504 130.5M495.4 145.5L493.9 142.3L492.4 139.2L492.4 135.6M495.4 159.6L495.4 145.5L504.3 126.4L504.3 122.9L504.3 119.4L505.8 116.2M504.3 126.4L505.8 123.2L507.3 120.1L510 117.8M504.3 126.4L507.3 120.1L515.4 113.3L518 111L521.4 110.1M507.3 120.1L507.3 116.5L507.3 113L508.8 109.8M495.4 145.5L492.4 139.2L489.7 136.9L487.1 134.6L485.6 131.5M492.4 139.2L491 136L489.5 132.8L489.5 129.3M492.4 139.2L489.5 132.8L489.5 122.3L489.5 118.7L491 115.6M489.5 132.8L486.8 130.5L484.1 128.3L482.6 125.1M495.4 173.6L501.3 160.9L501.3 153.9L499.9 150.7L498.4 147.5L498.4 144M501.3 153.9L501.3 150.3L501.3 146.8L502.8 143.7M501.3 153.9L501.3 146.8L505.8 137.3L507.3 134.1L510 131.8M501.3 146.8L499.9 143.7L498.4 140.5L498.4 137M501.3 160.9L504.3 154.5L504.3 151L504.3 147.5L505.8 144.3M504.3 154.5L505.8 151.3L507.3 148.2L510 145.9M504.3 154.5L507.3 148.2L515.4 141.4L518 139.1L521.4 138.2M507.3 148.2L507.3 144.6L507.3 141.1L508.8 137.9M501.3 160.9L507.3 148.2L523.4 134.6L524.9 131.4L526.4 128.2L529.1 126M523.4 134.6L526.1 132.3L528.8 130.1L532.2 129.2M523.4 134.6L528.8 130.1L539 127.4L542.4 126.5L545.8 127.1M528.8 130.1L530.3 126.9L531.8 123.7L534.5 121.5M507.3 148.2L507.3 141.1L505.8 137.9L504.3 134.8L504.3 131.2M507.3 141.1L507.3 137.6L507.3 134.1L508.8 130.9M507.3 141.1L507.3 134.1L511.7 124.6L513.2 121.4L515.9 119.1M507.3 134.1L505.8 130.9L504.3 127.7L504.3 124.2M495.4 173.6L507.3 148.2L539.6 121.1L542.5 114.7L542.5 111.2L542.5 107.7L544 104.5M542.5 114.7L544 111.5L545.5 108.3L548.2 106.1M542.5 114.7L545.5 108.3L553.6 101.6L556.3 99.3L559.7 98.4M545.5 108.3L545.5 104.8L545.5 101.3L547 98.1M539.6 121.1L544.9 116.5L546.4 113.4L547.9 110.2L550.6 107.9M544.9 116.5L547.6 114.3L550.3 112L553.7 111.1M544.9 116.5L550.3 112L560.5 109.3L563.9 108.4L567.4 109M550.3 112L551.8 108.8L553.3 105.7L556 103.4M539.6 121.1L550.3 112L570.7 106.6L573.4 104.3L576.1 102.1L579.5 101.2M570.7 106.6L574.1 105.7L577.5 104.8L580.9 105.4M570.7 106.6L577.5 104.8L587.8 106.6L591.3 107.2L594.2 109.2M577.5 104.8L580.2 102.5L582.8 100.2L586.2 99.3M550.3 112L553.3 105.7L553.3 102.2L553.3 98.6L554.8 95.5M553.3 105.7L554.8 102.5L556.3 99.3L559 97M553.3 105.7L556.3 99.3L564.3 92.5L567 90.3L570.4 89.4M556.3 99.3L556.3 95.8L556.3 92.3L557.7 89.1M507.3 148.2L507.3 134.1L504.3 127.7L501.6 125.5L498.9 123.2L497.4 120M504.3 127.7L502.8 124.6L501.3 121.4L501.3 117.9M504.3 127.7L501.3 121.4L501.3 110.8L501.3 107.3L502.8 104.1M501.3 121.4L498.7 119.1L496 116.9L494.5 113.7M507.3 134.1L507.3 127.1L505.8 123.9L504.3 120.7L504.3 117.2M507.3 127.1L507.3 123.6L507.3 120.1L508.8 116.9M507.3 127.1L507.3 120.1L511.7 110.5L513.2 107.3L515.9 105.1M507.3 120.1L505.8 116.9L504.3 113.7L504.3 110.2M507.3 134.1L507.3 120.1L516.2 101L516.2 97.4L516.2 93.9L517.7 90.8M516.2 101L517.7 97.8L519.2 94.6L521.8 92.3M516.2 101L519.2 94.6L527.2 87.8L529.9 85.6L533.3 84.7M519.2 94.6L519.2 91.1L519.2 87.6L520.6 84.4M507.3 120.1L504.3 113.7L501.6 111.4L498.9 109.2L497.4 106M504.3 113.7L502.8 110.5L501.3 107.3L501.3 103.8M504.3 113.7L501.3 107.3L501.3 96.8L501.3 93.3L502.8 90.1M501.3 107.3L498.7 105.1L496 102.8L494.5 99.6M483.5 199.1L507.3 148.2L571.8 94L577.8 81.2L577.8 74.2L576.3 71L574.8 67.9L574.8 64.3M577.8 74.2L577.8 70.7L577.8 67.2L579.3 64M577.8 74.2L577.8 67.2L582.2 57.6L583.7 54.5L586.4 52.2M577.8 67.2L576.3 64L574.8 60.8L574.8 57.3M577.8 81.2L580.8 74.9L580.8 71.4L580.8 67.9L582.2 64.7M580.8 74.9L582.2 71.7L583.7 68.5L586.4 66.3M580.8 74.9L583.7 68.5L591.8 61.7L594.5 59.5L597.9 58.6M583.7 68.5L583.7 65L583.7 61.5L585.2 58.3M577.8 81.2L583.7 68.5L599.9 55L601.3 51.8L602.8 48.6L605.5 46.3M599.9 55L602.6 52.7L605.2 50.5L608.6 49.5M599.9 55L605.2 50.5L615.4 47.7L618.8 46.8L622.3 47.4M605.2 50.5L606.7 47.3L608.2 44.1L610.9 41.8M583.7 68.5L583.7 61.5L582.2 58.3L580.8 55.1L580.8 51.6M583.7 61.5L583.7 58L583.7 54.5L585.2 51.3M583.7 61.5L583.7 54.5L588.2 44.9L589.7 41.7L592.3 39.5M583.7 54.5L582.2 51.3L580.8 48.1L580.8 44.6M571.8 94L582.6 84.9L585.6 78.6L585.6 75.1L585.6 71.6L587.1 68.4M585.6 78.6L587.1 75.4L588.5 72.2L591.2 70M585.6 78.6L588.5 72.2L596.6 65.4L599.3 63.2L602.7 62.3M588.5 72.2L588.5 68.7L588.5 65.2L590 62M582.6 84.9L588 80.4L589.5 77.2L591 74.1L593.6 71.8M588 80.4L590.7 78.2L593.4 75.9L596.8 75M588 80.4L593.4 75.9L603.5 73.2L606.9 72.3L610.4 72.9M593.4 75.9L594.9 72.7L596.3 69.5L599 67.3M582.6 84.9L593.4 75.9L613.7 70.5L616.4 68.2L619.1 65.9L622.5 65M613.7 70.5L617.1 69.6L620.5 68.6L624 69.3M613.7 70.5L620.5 68.6L630.9 70.5L634.3 71.1L637.2 73.1M620.5 68.6L623.2 66.4L625.9 64.1L629.3 63.2M593.4 75.9L596.3 69.5L596.3 66L596.3 62.5L597.8 59.3M596.3 69.5L597.8 66.4L599.3 63.2L602 60.9M596.3 69.5L599.3 63.2L607.4 56.4L610.1 54.2L613.5 53.2M599.3 63.2L599.3 59.7L599.3 56.2L600.8 53M571.8 94L593.4 75.9L634.1 65L639.5 60.5L640.9 57.3L642.4 54.1L645.1 51.9M639.5 60.5L642.1 58.2L644.8 56L648.2 55.1M639.5 60.5L644.8 56L655 53.3L658.4 52.3L661.9 53M644.8 56L646.3 52.8L647.8 49.6L650.5 47.4M634.1 65L640.9 63.2L643.5 60.9L646.2 58.7L649.6 57.8M640.9 63.2L644.3 62.3L647.6 61.4L651.1 62M640.9 63.2L647.6 61.4L658 63.2L661.5 63.8L664.4 65.8M647.6 61.4L650.3 59.1L653 56.9L656.4 55.9M634.1 65L647.6 61.4L668.4 65L671.8 64.1L675.2 63.2L678.6 63.8M668.4 65L671.9 65.6L675.3 66.3L678.2 68.3M668.4 65L675.3 66.3L683.9 72.3L686.8 74.3L688.6 77.3M675.3 66.3L678.7 65.3L682.1 64.4L685.6 65M647.6 61.4L653 56.9L654.5 53.7L656 50.5L658.7 48.2M653 56.9L655.7 54.6L658.4 52.3L661.8 51.4M653 56.9L658.4 52.3L668.6 49.6L672 48.7L675.4 49.3M658.4 52.3L659.9 49.2L661.4 46L664.1 43.7M593.4 75.9L599.3 63.2L599.3 56.2L597.8 53L596.3 49.8L596.3 46.3M599.3 56.2L599.3 52.6L599.3 49.1L600.8 46M599.3 56.2L599.3 49.1L603.8 39.6L605.2 36.4L607.9 34.1M599.3 49.1L597.8 46L596.3 42.8L596.3 39.3M599.3 63.2L602.3 56.8L602.3 53.3L602.3 49.8L603.8 46.6M602.3 56.8L603.8 53.6L605.2 50.5L607.9 48.2M602.3 56.8L605.2 50.5L613.3 43.7L616 41.4L619.4 40.5M605.2 50.5L605.2 46.9L605.2 43.4L606.7 40.2M599.3 63.2L605.2 50.5L621.4 36.9L622.9 33.7L624.4 30.5L627 28.3M621.4 36.9L624.1 34.7L626.8 32.4L630.2 31.5M621.4 36.9L626.8 32.4L636.9 29.7L640.3 28.8L643.8 29.4M626.8 32.4L628.2 29.2L629.7 26L632.4 23.8M605.2 50.5L605.2 43.4L603.8 40.2L602.3 37.1L602.3 33.6M605.2 43.4L605.2 39.9L605.2 36.4L606.7 33.2M605.2 43.4L605.2 36.4L609.7 26.9L611.2 23.7L613.9 21.4M605.2 36.4L603.8 33.2L602.3 30L602.3 26.5M507.3 148.2L507.3 120.1L501.3 107.3L496 102.8L492.6 101.9L489.2 101L486.5 98.7M496 102.8L493.3 100.6L490.6 98.3L489.1 95.1M496 102.8L490.6 98.3L486.1 88.7L484.6 85.6L484.6 82.1M490.6 98.3L487.2 97.4L483.8 96.5L481.1 94.2M501.3 107.3L498.4 101L495.7 98.7L493 96.4L491.5 93.3M498.4 101L496.9 97.8L495.4 94.6L495.4 91.1M498.4 101L495.4 94.6L495.4 84.1L495.4 80.5L496.9 77.4M495.4 94.6L492.7 92.3L490 90.1L488.5 86.9M501.3 107.3L495.4 94.6L495.4 73.5L493.9 70.3L492.4 67.2L492.4 63.6M495.4 73.5L495.4 70L495.4 66.5L496.9 63.3M495.4 73.5L495.4 66.5L499.9 56.9L501.3 53.8L504 51.5M495.4 66.5L493.9 63.3L492.4 60.1L492.4 56.6M495.4 94.6L490 90.1L486.6 89.2L483.2 88.3L480.6 86M490 90.1L487.3 87.8L484.6 85.6L483.2 82.4M490 90.1L484.6 85.6L480.2 76L478.7 72.8L478.7 69.3M484.6 85.6L481.3 84.7L477.9 83.7L475.2 81.5M507.3 120.1L507.3 106L504.3 99.6L501.6 97.4L498.9 95.1L497.4 91.9M504.3 99.6L502.8 96.5L501.3 93.3L501.3 89.8M504.3 99.6L501.3 93.3L501.3 82.7L501.3 79.2L502.8 76M501.3 93.3L498.7 91L496 88.8L494.5 85.6M507.3 106L507.3 99L505.8 95.8L504.3 92.6L504.3 89.1M507.3 99L507.3 95.5L507.3 92L508.8 88.8M507.3 99L507.3 92L511.7 82.4L513.2 79.2L515.9 77M507.3 92L505.8 88.8L504.3 85.6L504.3 82.1M507.3 106L507.3 92L516.2 72.9L516.2 69.4L516.2 65.8L517.7 62.7M516.2 72.9L517.7 69.7L519.2 66.5L521.8 64.2M516.2 72.9L519.2 66.5L527.2 59.7L529.9 57.5L533.3 56.6M519.2 66.5L519.2 63L519.2 59.5L520.6 56.3M507.3 92L504.3 85.6L501.6 83.3L498.9 81.1L497.4 77.9M504.3 85.6L502.8 82.4L501.3 79.2L501.3 75.7M504.3 85.6L501.3 79.2L501.3 68.7L501.3 65.2L502.8 62M501.3 79.2L498.7 77L496 74.7L494.5 71.5M507.3 120.1L507.3 92L525.1 53.8L525.1 46.7L523.6 43.6L522.1 40.4L522.1 36.9M525.1 46.7L525.1 43.2L525.1 39.7L526.6 36.5M525.1 46.7L525.1 39.7L529.5 30.2L531 27L533.7 24.7M525.1 39.7L523.6 36.5L522.1 33.4L522.1 29.8M525.1 53.8L528.1 47.4L528.1 43.9L528.1 40.4L529.5 37.2M528.1 47.4L529.5 44.2L531 41L533.7 38.8M528.1 47.4L531 41L539.1 34.3L541.8 32L545.2 31.1M531 41L531 37.5L531 34L532.5 30.8M525.1 53.8L531 41L547.2 27.5L548.7 24.3L550.1 21.1L552.8 18.9M547.2 27.5L549.9 25.2L552.5 23L555.9 22.1M547.2 27.5L552.5 23L562.7 20.3L566.1 19.3L569.6 20M552.5 23L554 19.8L555.5 16.6L558.2 14.4M531 41L531 34L529.5 30.8L528.1 27.6L528.1 24.1M531 34L531 30.5L531 27L532.5 23.8M531 34L531 27L535.5 17.4L537 14.3L539.7 12M531 27L529.5 23.8L528.1 20.6L528.1 17.1M507.3 92L501.3 79.2L496 74.7L492.6 73.8L489.2 72.9L486.5 70.6M496 74.7L493.3 72.5L490.6 70.2L489.1 67M496 74.7L490.6 70.2L486.1 60.7L484.6 57.5L484.6 54M490.6 70.2L487.2 69.3L483.8 68.4L481.1 66.1M501.3 79.2L498.4 72.9L495.7 70.6L493 68.3L491.5 65.2M498.4 72.9L496.9 69.7L495.4 66.5L495.4 63M498.4 72.9L495.4 66.5L495.4 56L495.4 52.5L496.9 49.3M495.4 66.5L492.7 64.2L490 62L488.5 58.8M501.3 79.2L495.4 66.5L495.4 45.4L493.9 42.2L492.4 39.1L492.4 35.5M495.4 45.4L495.4 41.9L495.4 38.4L496.9 35.2M495.4 45.4L495.4 38.4L499.9 28.9L501.3 25.7L504 23.4M495.4 38.4L493.9 35.2L492.4 32L492.4 28.5M495.4 66.5L490 62L486.6 61.1L483.2 60.2L480.6 57.9M490 62L487.3 59.7L484.6 57.5L483.2 54.3M490 62L484.6 57.5L480.2 47.9L478.7 44.7L478.7 41.2M484.6 57.5L481.3 56.6L477.9 55.7L475.2 53.4"/>
  <text x="570" y="274" class="th" text-anchor="middle">5 generations</text>
  <text x="570" y="292" class="t2" text-anchor="middle">6,263 symbols</text>
</svg>
<figcaption>The rules above, expanded and drawn. Each picture contains scaled copies of the one before it, and the string grows roughly fourfold per generation, so depth is limited by memory long before it is limited by code.</figcaption>
</figure>

Variants increase realism:

- **Stochastic** L-systems choose among several productions by probability, so every plant differs (seed the choice for determinism).
- **Context-sensitive** rules fire only given particular neighbors, modeling signals traveling through the plant.
- **Parametric** symbols carry values such as length, width, and age, allowing tapering and continuous growth.

L-systems suit self-similar branching: plants, rivers, lightning, and road networks. For trees that respond to their surroundings, the **space colonization** algorithm (Runions et al., 2007) is a common alternative: scatter attraction points in the crown volume and grow branches toward them, which fills space naturally and avoids self-intersection. Production tools such as SpeedTree combine rule-based growth with artist control.

## Wave Function Collapse

**Wave function collapse** (WFC) is a constraint-solving generator that produces output locally similar to an example or consistent with tile adjacency rules. Maxim Gumin published it in 2016, building on Paul Merrell's earlier **model synthesis** (2007). The name is an analogy: every cell starts in a "superposition" of all possible tiles, and the algorithm repeatedly collapses one cell to a single tile and propagates the consequences.

There are two common modes:

- **Simple tiled model.** Tiles and their allowed neighbors are authored explicitly.
- **Overlapping model.** All $N \times N$ patterns (commonly 3x3) are extracted from a sample image, and adjacency is inferred from how patterns overlap. One small bitmap is enough input.

```mermaid
flowchart TD
    A["Initialize: every cell may be any tile"] --> B{"Any undecided cells?"}
    B -- "no" --> Done[Output]
    B -- "yes" --> C["Observe: pick the lowest-entropy cell"]
    C --> D["Collapse it to one tile,<br/>chosen by weight"]
    D --> E["Propagate: remove now-incompatible<br/>tiles from neighbors, cascading"]
    E --> F{"Contradiction?<br/>(some cell has no options)"}
    F -- "no" --> B
    F -- "yes" --> G["Backtrack or restart"]
    G --> B
```

The "most constrained" cell is chosen by Shannon entropy over its remaining tiles $D$ with weights $w_t$:

$$
H = -\sum_{t \in D} p_t \log p_t, \qquad p_t = \frac{w_t}{\sum_{u \in D} w_u}
$$

Collapsing low-entropy cells first reduces the chance of contradictions, in the same way a Sudoku solver fills the most constrained square first.

```python
def wfc_step(grid, rng):
    cell = min_entropy_cell(grid)            # undecided cell with lowest H (ties broken randomly)
    if cell is None:
        return DONE
    cell.collapse_to(weighted_choice(cell.options, rng))
    if not propagate(grid, cell):            # arc-consistency style pruning
        return CONTRADICTION                 # backtrack or restart
    return CONTINUE
```

{% include lab.html id="wave-function-collapse" title="Wave function collapse on pipe tiles" caption="Numbers count the tiles still possible in each cell. Press Play, or click a cell to collapse it yourself. With all 16 tiles a contradiction cannot happen, because some tile fits every combination of neighbours. With straights and corners only it can: choosing cells at random averaged about 30 failed attempts per map in a test of 400 maps, against almost none when choosing by entropy. The finished map also shows what local rules cannot promise: the pipes fit perfectly and still form many separate networks." %}

WFC is used in *Townscaper*, *Bad North*, and *Caves of Qud*, and suits tile-based content with strong local rules: towns, dungeon rooms, pipe and circuit layouts, and texture synthesis. Its limitations:

- **Only local guarantees.** Adjacency rules do not ensure a path from entrance to exit. Pre-place key tiles (start, exit, paths) as fixed constraints, or verify connectivity afterwards.
- **Contradictions.** Dense rule sets make the solver fail and restart. Backtracking, better tile sets, and generating in overlapping chunks (as model synthesis does) help.
- **Scale.** Propagation over large grids is expensive and output tends to lack large-scale structure. Hierarchical or chunked WFC, or seeding the grid with a coarse layout from another method, addresses both.

## Dungeon Generation

Dungeons must be **playable**: connected, fair, and paced. Several families of generators dominate.

| Method | Output character | Connectivity | Design control |
|--------|------------------|--------------|----------------|
| Room templates on a grid | Hand-made rooms, varied arrangement | Guaranteed by a solution path | High locally |
| Rooms plus graph (Delaunay, MST) | Scattered rooms, natural corridors | Guaranteed by the spanning tree | Medium |
| BSP partitioning | Evenly distributed rectangular rooms | Guaranteed by the tree | Medium |
| Random walk, cellular automata | Organic caves | Needs post-processing | Low |
| Mission graphs (graph grammars) | Structured progression | Guaranteed by construction | High globally |

### Room Templates

*Spelunky* divides each level into a 4x4 grid of rooms. It first walks a random path from a top-row entrance to a bottom-row exit, marking the rooms it passes through as types with the openings the path needs. Each room is then filled from a pool of hand-authored templates for that type, with random chunks varied inside. A solution path is guaranteed and each room still looks designed. *Dead Cells* and *The Binding of Isaac* use related template-over-layout approaches.

### Rooms and Graphs

Scatter rectangular rooms and reject or separate overlaps, then decide connections as a graph problem:

1. **Delaunay-triangulate** room centers to get candidate connections between neighboring rooms.
2. Take a **minimum spanning tree** of that graph, which guarantees every room is reachable.
3. **Add back** a fraction (for example 10 to 15%) of the remaining Delaunay edges to create loops, so the dungeon is not a pure tree with only dead ends.
4. Carve L-shaped or pathfound corridors along the chosen edges.

<figure class="fig">
<svg viewBox="0 0 724 250" role="img" aria-label="Eleven rooms joined by a Delaunay triangulation, then by a spanning tree with a few loop edges added back, then with corridors carved along those edges">
  <text x="8" y="18" class="th">1. Rooms and Delaunay edges</text>
  <rect class="box" x="8" y="28" width="222" height="192.4"/>
  <rect class="w1" x="178.2" y="131.6" width="37" height="44.4"/>
  <rect class="w1" x="59.8" y="146.4" width="44.4" height="44.4"/>
  <rect class="w1" x="15.4" y="35.4" width="37" height="29.6"/>
  <rect class="w1" x="178.2" y="42.8" width="37" height="29.6"/>
  <rect class="w1" x="15.4" y="139" width="29.6" height="22.2"/>
  <rect class="w1" x="30.2" y="79.8" width="51.8" height="29.6"/>
  <rect class="w1" x="126.4" y="153.8" width="29.6" height="37"/>
  <rect class="w1" x="111.6" y="87.2" width="44.4" height="22.2"/>
  <rect class="w1" x="111.6" y="35.4" width="51.8" height="37"/>
  <rect class="w1" x="178.2" y="87.2" width="44.4" height="22.2"/>
  <rect class="w1" x="170.8" y="190.8" width="44.4" height="22.2"/>
  <path class="edge dash" d="M196.7 61.3L204.1 98.3M196.7 157.5L196.7 201.9M137.5 98.3L137.5 53.9M33.9 53.9L56.1 98.3M196.7 157.5L144.9 172.3M85.7 172.3L33.9 150.1M33.9 150.1L56.1 98.3M85.7 172.3L144.9 172.3M144.9 172.3L196.7 201.9M196.7 61.3L137.5 53.9M196.7 157.5L204.1 98.3M137.5 98.3L204.1 98.3M196.7 61.3L137.5 98.3M144.9 172.3L137.5 98.3M85.7 172.3L56.1 98.3M56.1 98.3L137.5 98.3M196.7 157.5L137.5 98.3M85.7 172.3L137.5 98.3M56.1 98.3L137.5 53.9M33.9 53.9L33.9 150.1M33.9 53.9L137.5 53.9M204.1 98.3L196.7 201.9M85.7 172.3L196.7 201.9"/>
  <g class="head"><circle cx="196.7" cy="157.5" r="3.2"/><circle cx="85.7" cy="172.3" r="3.2"/><circle cx="33.9" cy="53.9" r="3.2"/><circle cx="196.7" cy="61.3" r="3.2"/><circle cx="33.9" cy="150.1" r="3.2"/><circle cx="56.1" cy="98.3" r="3.2"/><circle cx="144.9" cy="172.3" r="3.2"/><circle cx="137.5" cy="98.3" r="3.2"/><circle cx="137.5" cy="53.9" r="3.2"/><circle cx="204.1" cy="98.3" r="3.2"/><circle cx="196.7" cy="201.9" r="3.2"/></g>
  <text x="250" y="18" class="th">2. Spanning tree plus loops</text>
  <rect class="box" x="250" y="28" width="222" height="192.4"/>
  <rect class="w1" x="420.2" y="131.6" width="37" height="44.4"/>
  <rect class="w1" x="301.8" y="146.4" width="44.4" height="44.4"/>
  <rect class="w1" x="257.4" y="35.4" width="37" height="29.6"/>
  <rect class="w1" x="420.2" y="42.8" width="37" height="29.6"/>
  <rect class="w1" x="257.4" y="139" width="29.6" height="22.2"/>
  <rect class="w1" x="272.2" y="79.8" width="51.8" height="29.6"/>
  <rect class="w1" x="368.4" y="153.8" width="29.6" height="37"/>
  <rect class="w1" x="353.6" y="87.2" width="44.4" height="22.2"/>
  <rect class="w1" x="353.6" y="35.4" width="51.8" height="37"/>
  <rect class="w1" x="420.2" y="87.2" width="44.4" height="22.2"/>
  <rect class="w1" x="412.8" y="190.8" width="44.4" height="22.2"/>
  <path class="s1" d="M438.7 61.3L446.1 98.3M438.7 157.5L438.7 201.9M379.5 98.3L379.5 53.9M275.9 53.9L298.1 98.3M438.7 157.5L386.9 172.3M327.7 172.3L275.9 150.1M275.9 150.1L298.1 98.3M327.7 172.3L386.9 172.3M438.7 61.3L379.5 53.9M438.7 157.5L446.1 98.3"/>
  <path class="s2 dash" d="M438.7 61.3L379.5 98.3M298.1 98.3L379.5 98.3"/>
  <g class="head"><circle cx="438.7" cy="157.5" r="3.2"/><circle cx="327.7" cy="172.3" r="3.2"/><circle cx="275.9" cy="53.9" r="3.2"/><circle cx="438.7" cy="61.3" r="3.2"/><circle cx="275.9" cy="150.1" r="3.2"/><circle cx="298.1" cy="98.3" r="3.2"/><circle cx="386.9" cy="172.3" r="3.2"/><circle cx="379.5" cy="98.3" r="3.2"/><circle cx="379.5" cy="53.9" r="3.2"/><circle cx="446.1" cy="98.3" r="3.2"/><circle cx="438.7" cy="201.9" r="3.2"/></g>
  <text x="492" y="18" class="th">3. Corridors carved</text>
  <rect class="box" x="492" y="28" width="222" height="192.4"/>
  <path class="f1" d="M677 57.6h14.8v7.4h-14.8zM684.4 57.6v44.4h7.4v-44.4zM677 153.8h7.4v7.4h-7.4zM677 153.8v51.8h7.4v-51.8zM617.8 94.6h7.4v7.4h-7.4zM617.8 50.2v51.8h7.4v-51.8zM514.2 50.2h29.6v7.4h-29.6zM536.4 50.2v51.8h7.4v-51.8zM625.2 153.8h59.2v7.4h-59.2zM625.2 153.8v22.2h7.4v-22.2zM514.2 168.6h59.2v7.4h-59.2zM514.2 146.4v29.6h7.4v-29.6zM514.2 146.4h29.6v7.4h-29.6zM536.4 94.6v59.2h7.4v-59.2zM566 168.6h66.6v7.4h-66.6zM625.2 168.6v7.4h7.4v-7.4zM617.8 57.6h66.6v7.4h-66.6zM617.8 50.2v14.8h7.4v-14.8zM677 153.8h14.8v7.4h-14.8zM684.4 94.6v66.6h7.4v-66.6zM617.8 57.6h66.6v7.4h-66.6zM617.8 57.6v44.4h7.4v-44.4zM536.4 94.6h88.8v7.4h-88.8zM617.8 94.6v7.4h7.4v-7.4z"/>
  <rect class="w1" x="662.2" y="131.6" width="37" height="44.4"/>
  <rect class="w1" x="543.8" y="146.4" width="44.4" height="44.4"/>
  <rect class="w1" x="499.4" y="35.4" width="37" height="29.6"/>
  <rect class="w1" x="662.2" y="42.8" width="37" height="29.6"/>
  <rect class="w1" x="499.4" y="139" width="29.6" height="22.2"/>
  <rect class="w1" x="514.2" y="79.8" width="51.8" height="29.6"/>
  <rect class="w1" x="610.4" y="153.8" width="29.6" height="37"/>
  <rect class="w1" x="595.6" y="87.2" width="44.4" height="22.2"/>
  <rect class="w1" x="595.6" y="35.4" width="51.8" height="37"/>
  <rect class="w1" x="662.2" y="87.2" width="44.4" height="22.2"/>
  <rect class="w1" x="654.8" y="190.8" width="44.4" height="22.2"/>
  <text x="8" y="240" class="t2">23 candidate edges</text>
  <text x="250" y="240" class="t2">10 tree edges, 2 loop edges (dashed)</text>
  <text x="492" y="240" class="t2">every room reachable</text>
</svg>
<figcaption>One seed through the whole pipeline. The triangulation proposes only sensible neighbours, the spanning tree guarantees that every room is reachable, and the dashed edges put back loops so the player is not forced to retrace every branch.</figcaption>
</figure>

This approach was popularized by the developer of *TinyKeep*.

```python
def generate_dungeon(rng):
    rooms = place_non_overlapping_rooms(rng)
    candidates = delaunay(centers(rooms))
    corridors = minimum_spanning_tree(candidates)
    extras = [e for e in candidates if e not in corridors]
    corridors += rng.sample(extras, k=int(0.15 * len(extras)))   # loops
    carve(rooms, corridors)
    return rooms, corridors
```

### BSP Partitioning

**Binary space partitioning** recursively splits the map rectangle, alternating roughly between horizontal and vertical cuts, until cells reach a target size. Each leaf gets a room, and each internal node connects its two children, so the tree structure guarantees connectivity and spreads rooms evenly.

<figure class="fig">
<svg viewBox="0 0 724 222" role="img" aria-label="A map rectangle cut recursively three times, and the same map with one room per leaf and corridors between sibling subtrees">
  <text x="16" y="18" class="th">Cuts, numbered by depth</text>
  <rect class="box" x="16" y="28" width="324" height="183.6"/>
  <path class="s1" d="M183.4 28L183.4 211.6"/>
  <path class="s2" d="M16 130.6L183.4 130.6"/>
  <path class="s3" d="M107.8 28L107.8 130.6"/>
  <path class="s3" d="M113.2 130.6L113.2 211.6"/>
  <path class="s2" d="M183.4 130.6L340 130.6"/>
  <path class="s3" d="M275.2 28L275.2 130.6"/>
  <path class="s3" d="M248.2 130.6L248.2 211.6"/>
  <circle class="box" cx="183.4" cy="79.4" r="10"/>
  <text x="183.4" y="83.9" class="t2" text-anchor="middle">1</text>
  <circle class="box" cx="99.7" cy="130.6" r="10"/>
  <text x="99.7" y="135.1" class="t2" text-anchor="middle">2</text>
  <circle class="box" cx="107.8" cy="79.3" r="10"/>
  <text x="107.8" y="83.8" class="t2" text-anchor="middle">3</text>
  <circle class="box" cx="113.2" cy="171.1" r="10"/>
  <text x="113.2" y="175.6" class="t2" text-anchor="middle">3</text>
  <circle class="box" cx="261.7" cy="130.6" r="10"/>
  <text x="261.7" y="135.1" class="t2" text-anchor="middle">2</text>
  <circle class="box" cx="275.2" cy="79.3" r="10"/>
  <text x="275.2" y="83.8" class="t2" text-anchor="middle">3</text>
  <circle class="box" cx="248.2" cy="171.1" r="10"/>
  <text x="248.2" y="175.6" class="t2" text-anchor="middle">3</text>
  <text x="380" y="18" class="th">A room in each leaf, siblings joined</text>
  <rect class="box" x="380" y="28" width="324" height="183.6"/>
  <path class="s3" d="M425.9 79.3L509.6 79.3L509.6 79.3"/>
  <path class="s3" d="M428.6 171.1L512.3 171.1L512.3 171.1"/>
  <path class="s2" d="M425.9 79.3L428.6 79.3L428.6 171.1"/>
  <path class="s3" d="M593.3 79.3L671.6 79.3L671.6 79.3"/>
  <path class="s3" d="M579.8 171.1L658.1 171.1L658.1 171.1"/>
  <path class="s2" d="M593.3 79.3L579.8 79.3L579.8 171.1"/>
  <path class="s1" d="M512.3 171.1L579.8 171.1L579.8 171.1"/>
  <rect class="box" x="392.3" y="53.1" width="68.6" height="56.4" rx="3"/>
  <rect class="box" x="480.3" y="42.1" width="48.2" height="75" rx="3"/>
  <rect class="box" x="399.1" y="144.3" width="61.8" height="53.2" rx="3"/>
  <rect class="box" x="486.2" y="148.8" width="53.2" height="51.9" rx="3"/>
  <rect class="box" x="556.9" y="42.4" width="67.6" height="64.1" rx="3"/>
  <rect class="box" x="649.4" y="40" width="45.6" height="65.1" rx="3"/>
  <rect class="box" x="554.5" y="146.2" width="47.6" height="49.2" rx="3"/>
  <rect class="box" x="626" y="147.1" width="61.9" height="48.5" rx="3"/>
</svg>
<figcaption>Binary space partitioning, three levels deep. Corridor colour matches the cut it crosses: the deepest siblings are joined first, and the single depth-1 corridor connects the two halves of the map. Each join uses the closest pair of rooms.</figcaption>
</figure>

### Random Walks and Caves

For organic layouts, carve floor with a **drunkard's walk** (a random walk that turns cells to floor) until a target floor percentage is reached, or use the [cellular-automata method](#cave-generation). Both need connectivity post-processing, and multiple walkers or biased walks give more control over shape.

### Mission Graphs

The most controllable approach separates the **mission**, the logical sequence of goals (find the key, open the locked door, defeat the boss), from the **space** that realizes it. A graph grammar generates the mission graph, including lock-and-key dependencies; a second step embeds that graph into rooms and corridors. This guarantees solvability and pacing by construction. Joris Dormans formalized the approach in academic work and applied a related idea, **cyclic dungeon generation** (building levels from loops rather than trees), in *Unexplored* (2017).

## Steering Randomness

The recurring problem is steering a random process toward good content.

| Technique | What it does |
|-----------|--------------|
| Seeded determinism | Reproducible, shareable, debuggable output |
| Hard constraints | Forbid invalid output (WFC adjacency, no overlap, reachability) |
| Weighting | Bias choices toward desirable outcomes (loot rarity, biome frequency) |
| Authored pieces | Hand-made rooms, vistas, and set pieces placed inside procedural space |
| Grammars and templates | Guarantee structure and pacing (mission graphs, room templates) |
| Generate and test | Produce many candidates, score them, keep the best |

### Generate and Test

When direct control is hard, generate candidates and **evaluate** them against metrics such as path length, difficulty, reachability, and item spread. A weighted sum is the simplest fitness function:

$$
\text{fitness}(L) = \sum_{k} w_k \, m_k(L)
$$

Candidates that fail a hard requirement are rejected outright; the rest are ranked by the soft metrics. **Search-based PCG** replaces blind sampling with optimization, using evolutionary algorithms or quality-diversity methods such as MAP-Elites, which keep the best candidate in each cell of a grid of behavioral features and so return a *range* of good but different levels. **Constraint solvers**, including answer-set programming (ASP) and SAT/SMT solvers, generate only content that satisfies the hard constraints by construction.

### Designer Controls

In production, generators are rarely autonomous. Designers get **controls**: density maps, biome weights, difficulty curves, exclusion zones, and hand-placed anchors the generator must respect. Hard requirements such as solvability and performance budget belong in automated checks; soft qualities belong in weights and metrics. Run generators across thousands of seeds in CI to catch the rare seed that produces an unwinnable level; see [Testing & QA](testing-qa.html).

## Machine Learning and PCG

Machine-learned generation (often called PCGML) learns content distributions from examples instead of hand-writing rules. Research has applied Markov chains, LSTMs, GANs, and more recently diffusion models and transformers to levels, terrain, textures, and 3D assets; large language models are used to draft quest text, item descriptions, and dialogue under designer review. Generative "world models", such as Google DeepMind's Genie 3 (2025, opened to some subscribers as Project Genie in January 2026), produce explorable environments frame by frame from a prompt. They stay consistent for minutes, not for a whole playthrough.

Classical PCG remains the default at runtime for practical reasons: it is deterministic from a seed, cheap to evaluate, easy to constrain, and explainable when a designer asks why a level looks the way it does. Learned models need training data, cost more per sample, and are harder to constrain to hard requirements such as solvability. Hybrids are common, with a classical generator guaranteeing structure and a learned model adding surface detail or scoring candidates.

## Tools and Engines

| Tool | Role |
|------|------|
| Unreal Engine PCG Framework | Node-graph point processing and scattering, introduced in UE 5.2 and production-ready since 5.7 (November 2025); integrates with World Partition and runs in the editor or at runtime |
| Houdini (with Houdini Engine) | Industry-standard procedural modeling; tools packaged as digital assets and run inside Unreal or Unity |
| SpeedTree | Procedural vegetation modeling and wind animation |
| Substance Designer | Node-based procedural materials and textures |
| World Machine, Gaea | Terrain generation with erosion simulation |
| FastNoiseLite | Portable noise library (Perlin, value, OpenSimplex2, cellular, fractals, domain warp) |

## See also

- [Testing & QA](testing-qa.html): automated and determinism testing, useful for validating generators across seeds
- [Save Systems & Persistence](save-systems.html): storing seeds plus player-made changes instead of whole generated worlds
- [Game AI Systems](../ai-ml/game-ai.html): pathfinding and decision-making over generated worlds
- [Unreal Engine](../technology/unreal.html): PCG Framework, World Partition, and procedural tooling
