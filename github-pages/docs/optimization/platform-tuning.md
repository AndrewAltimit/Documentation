---
layout: docs
title: "Optimization: Platform-Specific Tuning"
description: "What limits a phone, a console and a PC, how to hold a frame rate on each, and what the compiler and linker can add on all of them."
permalink: /docs/optimization/platform-tuning.html
---

The same 16.7 ms frame is easy for a desktop GPU, overheats a phone in minutes, and is a precisely known quantity on a console. Each class of hardware has its own binding constraint, and each needs a different question asked of every frame.

| Platform | Binding constraint | The question |
|----------|--------------------|-----------------|
| **Phone, tablet, standalone headset** | Heat and battery | Does the ten-thousandth frame, on a warm device, still hit the target? |
| **Console** | Fixed hardware, one shared memory bus | Does the worst scene fit? |
| **PC** | Unknown hardware, spanning far more than a factor of ten | Does the minimum run, and does the maximum scale? |
| **Handheld PC** | PC software on 15 to 30 W | Does it hold its target within the power limit? |

The last part of the page is about [builds](#compiler-and-build-optimizations), where the same methods apply everywhere.

## Mobile

A phone has no fan. Almost all the power it draws becomes heat that must leave through the case. The chip can exceed what the case can shed for a few minutes, while the body warms up. Then the system lowers the clocks.

<figure class="fig">
<svg viewBox="0 0 720 340" role="img" aria-label="Modelled temperature and performance of a phone under continuous full load, without and with a cap">
  <path class="grid" d="M64 264L540 264"/>
  <text class="t2" x="56" y="268" text-anchor="end">0%</text>
  <path class="grid" d="M64 211.7L540 211.7"/>
  <text class="t2" x="56" y="215.7" text-anchor="end">25%</text>
  <path class="grid" d="M64 159.5L540 159.5"/>
  <text class="t2" x="56" y="163.5" text-anchor="end">50%</text>
  <path class="grid" d="M64 107.2L540 107.2"/>
  <text class="t2" x="56" y="111.2" text-anchor="end">75%</text>
  <path class="grid" d="M64 54.9L540 54.9"/>
  <text class="t2" x="56" y="58.9" text-anchor="end">100%</text>
  <path class="axis" d="M64 264L64 269"/>
  <text class="t2" x="64" y="284" text-anchor="middle">0</text>
  <path class="axis" d="M183 264L183 269"/>
  <text class="t2" x="183" y="284" text-anchor="middle">5</text>
  <path class="axis" d="M302 264L302 269"/>
  <text class="t2" x="302" y="284" text-anchor="middle">10</text>
  <path class="axis" d="M421 264L421 269"/>
  <text class="t2" x="421" y="284" text-anchor="middle">15</text>
  <path class="axis" d="M540 264L540 269"/>
  <text class="t2" x="540" y="284" text-anchor="middle">20</text>
  <path class="axis" d="M64 34V264H540"/>
  <text class="t2" x="302" y="304" text-anchor="middle">minutes of continuous load</text>
  <text class="t2" x="18" y="22">clock speed, share of maximum</text>
  <path class="s2" d="M64 55.4L68.8 60.6L73.5 65.7L78.3 70.5L83 75.1L87.8 79.5L92.6 83.7L97.3 87.7L102.1 91.5L106.8 95.2L111.6 98.6L116.4 101.9L121.1 105.1L125.9 108.1L130.6 110.9L135.4 113.6L140.2 116.2L144.9 118.6L149.7 120.9L154.4 123.1L159.2 125.1L164 127.1L168.7 128.9L173.5 130.6L178.2 132.2L183 133.6L187.8 135L192.5 136.3L197.3 137.6L202 138.7L206.8 139.7L211.6 140.7L216.3 141.6L221.1 142.4L225.8 143.2L230.6 143.9L235.4 144.5L240.1 145.1L244.9 145.7L249.6 146.2L254.4 146.6L259.2 147L263.9 147.4L268.7 147.7L273.4 148L278.2 148.2L283 148.5L287.7 148.7L292.5 148.8L297.2 149L302 149.1L306.8 149.3L311.5 149.4L316.3 149.4L321 149.5L325.8 149.6L330.6 149.6L335.3 149.7L340.1 149.7L344.8 149.7L349.6 149.7L354.4 149.7L359.1 149.8L363.9 149.8L368.6 149.8L373.4 149.8L378.2 149.7L382.9 149.7L387.7 149.7L392.4 149.7L397.2 149.7L402 149.7L406.7 149.7L411.5 149.7L416.2 149.6L421 149.6L425.8 149.6L430.5 149.6L435.3 149.6L440 149.6L444.8 149.6L449.6 149.6L454.3 149.5L459.1 149.5L463.8 149.5L468.6 149.5L473.4 149.5L478.1 149.5L482.9 149.5L487.6 149.5L492.4 149.5L497.2 149.5L501.9 149.5L506.7 149.5L511.4 149.5L516.2 149.5L521 149.5L525.7 149.4L530.5 149.4L535.2 149.4L540 149.4"/>
  <path class="s1" d="M64 152.9L540 152.9"/>
  <text class="th" x="548" y="139.4">run flat out</text>
  <text class="th" x="548" y="170.9">capped from the start</text>
</svg>
<figcaption>A model, not a measurement: a chassis with a heat capacity of 40 J/K loses heat through 9 K/W, power rises with clock speed to the power 2.5, and a governor holds 44 °C. The clock starts at its maximum, sags while the case warms up, and settles at 55%. A game that asks for slightly less than the sustainable level from the beginning never throttles.</figcaption>
</figure>

So **peak performance is not the target**. Measure after 10 to 20 minutes of continuous load, in a case, at normal room temperature, on the slowest device you support. A benchmark of the first minute measures something players see once.

### Energy per frame

Power is energy per frame times frame rate, plus a constant $P_0$ for the display, radios and system. Battery life with a charge of $Q$ joules is

$$L = \frac{Q}{P_0 + e f}$$

A worked case: 50 kJ (about 14 Wh), $P_0 = 1.5$ W and $e = 60$ mJ per frame. At 60 FPS the device draws 5.1 W and lasts 2.7 hours; at 30 FPS it draws 3.3 W and lasts 4.2 hours. Halving the frame rate does not double battery life, but it is the largest single lever a game has.

How fast should a core run while it works?

<figure class="fig">
<svg viewBox="0 0 720 320" role="img" aria-label="Energy per task against clock speed, with leakage and dynamic parts">
  <path class="grid" d="M64 260L540 260"/>
  <text class="t2" x="56" y="264" text-anchor="end">0</text>
  <path class="grid" d="M64 165.8L540 165.8"/>
  <text class="t2" x="56" y="169.8" text-anchor="end">1</text>
  <path class="grid" d="M64 71.7L540 71.7"/>
  <text class="t2" x="56" y="75.7" text-anchor="end">2</text>
  <path class="axis" d="M64 260L64 265"/>
  <text class="t2" x="64" y="280" text-anchor="middle">20%</text>
  <path class="axis" d="M183 260L183 265"/>
  <text class="t2" x="183" y="280" text-anchor="middle">40%</text>
  <path class="axis" d="M302 260L302 265"/>
  <text class="t2" x="302" y="280" text-anchor="middle">60%</text>
  <path class="axis" d="M421 260L421 265"/>
  <text class="t2" x="421" y="280" text-anchor="middle">80%</text>
  <path class="axis" d="M540 260L540 265"/>
  <text class="t2" x="540" y="280" text-anchor="middle">100%</text>
  <path class="axis" d="M64 34V260H540"/>
  <text class="t2" x="302" y="300" text-anchor="middle">clock speed, share of maximum</text>
  <text class="t2" x="18" y="22">energy per task (at full speed = 1)</text>
  <path class="s1" d="M64 139.5L70 144.8L75.9 149.6L81.8 153.9L87.8 157.8L93.8 161.4L99.7 164.7L105.7 167.7L111.6 170.4L117.6 172.9L123.5 175.2L129.4 177.3L135.4 179.2L141.4 181L147.3 182.6L153.2 184.1L159.2 185.5L165.1 186.7L171.1 187.8L177.1 188.9L183 189.8L188.9 190.7L194.9 191.5L200.9 192.2L206.8 192.8L212.8 193.4L218.7 193.9L224.7 194.3L230.6 194.7L236.5 195L242.5 195.3L248.4 195.5L254.4 195.6L260.4 195.7L266.3 195.8L272.2 195.8L278.2 195.8L284.1 195.8L290.1 195.7L296.1 195.5L302 195.3L308 195.1L313.9 194.9L319.9 194.6L325.8 194.3L331.8 193.9L337.7 193.6L343.7 193.2L349.6 192.7L355.5 192.3L361.5 191.8L367.4 191.2L373.4 190.7L379.3 190.1L385.3 189.5L391.2 188.9L397.2 188.2L403.2 187.6L409.1 186.9L415.1 186.1L421 185.4L427 184.6L432.9 183.8L438.9 183L444.8 182.1L450.8 181.3L456.7 180.4L462.7 179.5L468.6 178.6L474.6 177.6L480.5 176.6L486.4 175.6L492.4 174.6L498.3 173.6L504.3 172.6L510.2 171.5L516.2 170.4L522.2 169.3L528.1 168.1L534 167L540 165.8"/>
  <path class="s4 dash" d="M64 142.3L70 147.9L75.9 153L81.8 157.6L87.8 161.9L93.8 165.8L99.7 169.5L105.7 172.8L111.6 175.9L117.6 178.8L123.5 181.5L129.4 184.1L135.4 186.4L141.4 188.7L147.3 190.8L153.2 192.7L159.2 194.6L165.1 196.4L171.1 198L177.1 199.6L183 201.1L188.9 202.6L194.9 203.9L200.9 205.3L206.8 206.5L212.8 207.7L218.7 208.8L224.7 209.9L230.6 211L236.5 212L242.5 212.9L248.4 213.8L254.4 214.7L260.4 215.6L266.3 216.4L272.2 217.2L278.2 218L284.1 218.7L290.1 219.4L296.1 220.1L302 220.8L308 221.4L313.9 222L319.9 222.6L325.8 223.2L331.8 223.8L337.7 224.3L343.7 224.9L349.6 225.4L355.5 225.9L361.5 226.4L367.4 226.8L373.4 227.3L379.3 227.8L385.3 228.2L391.2 228.6L397.2 229L403.2 229.4L409.1 229.8L415.1 230.2L421 230.6L427 230.9L432.9 231.3L438.9 231.6L444.8 232L450.8 232.3L456.7 232.6L462.7 232.9L468.6 233.2L474.6 233.5L480.5 233.8L486.4 234.1L492.4 234.4L498.3 234.7L504.3 235L510.2 235.2L516.2 235.5L522.2 235.7L528.1 236L534 236.2L540 236.5"/>
  <path class="s2 dash" d="M64 257.2L70 256.9L75.9 256.6L81.8 256.3L87.8 255.9L93.8 255.6L99.7 255.2L105.7 254.9L111.6 254.5L117.6 254.1L123.5 253.6L129.4 253.2L135.4 252.8L141.4 252.3L147.3 251.8L153.2 251.3L159.2 250.8L165.1 250.3L171.1 249.8L177.1 249.3L183 248.7L188.9 248.1L194.9 247.5L200.9 246.9L206.8 246.3L212.8 245.7L218.7 245.1L224.7 244.4L230.6 243.7L236.5 243L242.5 242.3L248.4 241.6L254.4 240.9L260.4 240.2L266.3 239.4L272.2 238.6L278.2 237.9L284.1 237.1L290.1 236.2L296.1 235.4L302 234.6L308 233.7L313.9 232.9L319.9 232L325.8 231.1L331.8 230.2L337.7 229.2L343.7 228.3L349.6 227.3L355.5 226.4L361.5 225.4L367.4 224.4L373.4 223.4L379.3 222.4L385.3 221.3L391.2 220.3L397.2 219.2L403.2 218.1L409.1 217L415.1 215.9L421 214.8L427 213.7L432.9 212.5L438.9 211.3L444.8 210.2L450.8 209L456.7 207.8L462.7 206.5L468.6 205.3L474.6 204.1L480.5 202.8L486.4 201.5L492.4 200.2L498.3 198.9L504.3 197.6L510.2 196.3L516.2 194.9L522.2 193.5L528.1 192.2L534 190.8L540 189.4"/>
  <circle class="f1" cx="272.4" cy="195.8" r="5"/>
  <text class="t2" x="272.4" y="181.8" text-anchor="middle">least energy: 55% clock, 0.68</text>
  <text class="th" x="548" y="169.8">total</text>
  <text class="th" x="548" y="201.4">switching</text>
  <text class="th" x="548" y="240.5">being awake</text>
</svg>
<figcaption>Energy to finish a fixed piece of work when a quarter of full power is a constant cost of being awake and the rest rises with the cube of the clock. Too slow, and the constant cost is paid for longer. Too fast, and each operation needs a higher voltage. The best point lies between, and it moves right as the constant share grows.</figcaption>
</figure>

"Finish fast and sleep" is therefore right near the bottom of the range and wrong at the top. The operating system chooses the clock; your part is to tell it the truth about deadlines, as below, and not to do work nobody sees. Cap the frame rate at a divisor of the refresh rate.

### Tile-based GPUs

Phone GPUs (Apple, Arm, Qualcomm, Imagination) divide the screen into small tiles and shade each one completely in on-chip memory.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 262" role="img" aria-label="Data flow in an immediate-mode and in a tile-based GPU">
  <text class="th" x="20" y="20">Immediate: every pixel write goes to memory</text>
  <rect class="box" x="20" y="34" width="120" height="46" rx="5"/>
  <text x="80" y="62" text-anchor="middle">Triangles</text>
  <rect class="box" x="210" y="34" width="150" height="46" rx="5"/>
  <text x="285" y="62" text-anchor="middle">Shade pixels</text>
  <rect class="w2" x="500" y="34" width="200" height="46" rx="5"/>
  <text x="600" y="54" text-anchor="middle">DRAM</text>
  <text class="t2" x="600" y="71" text-anchor="middle">color, depth, G-buffer</text>
  <path class="edge" d="M140 57L202 57"/>
  <path class="head" d="M208 57L199.7 53.5L199.7 60.5Z"/>
  <path class="edge" d="M360 48L492 48"/>
  <path class="head" d="M498 48L489.7 44.5L489.7 51.5Z"/>
  <path class="edge" d="M500 68L368 68"/>
  <path class="head" d="M362 68L370.3 71.5L370.3 64.5Z"/>
  <text class="t2" x="430" y="40" text-anchor="middle">write</text>
  <text class="t2" x="430" y="86" text-anchor="middle">read back</text>
  <text class="th" x="20" y="130">Tile-based: shade one small tile at a time on the chip</text>
  <rect class="box" x="20" y="146" width="120" height="46" rx="5"/>
  <text x="80" y="174" text-anchor="middle">Triangles</text>
  <rect class="box" x="180" y="146" width="120" height="46" rx="5"/>
  <text x="240" y="174" text-anchor="middle">Sort by tile</text>
  <rect class="w1" x="340" y="146" width="140" height="46" rx="5"/>
  <text x="410" y="166" text-anchor="middle">Shade one tile</text>
  <text class="t2" x="410" y="183" text-anchor="middle">in tile memory</text>
  <rect class="w2" x="580" y="146" width="120" height="46" rx="5"/>
  <text x="640" y="174" text-anchor="middle">DRAM</text>
  <path class="edge" d="M140 169L172 169"/>
  <path class="head" d="M178 169L169.7 165.5L169.7 172.5Z"/>
  <path class="edge" d="M300 169L332 169"/>
  <path class="head" d="M338 169L329.7 165.5L329.7 172.5Z"/>
  <path class="edge" d="M480 169L572 169"/>
  <path class="head" d="M578 169L569.7 165.5L569.7 172.5Z"/>
  <text class="t2" x="530" y="160" text-anchor="middle">once</text>
  <path class="edge" d="M372 192C372 226 448 226 448 198"/>
  <path class="head" d="M448 192l-5 9h10Z"/>
  <text class="t2" x="410" y="238" text-anchor="middle">depth, blending, MSAA stay here</text>
</svg>
<figcaption>Why the rules differ on phones. A desktop GPU spends power on a wide memory bus; a tile-based GPU avoids the bus. Anything that needs a finished render target in the middle of the frame forces the tile out to DRAM and back.</figcaption>
</figure>

| Practice | Why |
|----------|-----|
| Do not read a render target in the pass that writes it, unless through a tile-local mechanism | It forces the tile out to DRAM and back |
| Clear or discard on load, and discard depth on store | Otherwise data is loaded or saved that nobody needs |
| Use memoryless or lazily allocated attachments for depth and MSAA | They never occupy DRAM |
| Keep post-processing in the pass (subpasses, tile shaders, framebuffer fetch) | The data is already in tile memory |
| Consider MSAA | The samples stay on the chip and only the resolved color leaves |
| Keep the G-buffer small | A fat one does not fit in the tile |

### Reacting to thermal state

Both systems report heat before they throttle:

| Platform | API | What it gives |
|----------|-----|-------|
| Android 11 and later | `PowerManager.getThermalHeadroom()` | A forecast of how close the device is to severe throttling |
| Android 12 and later | `PerformanceHintManager` | You report target and actual work time per frame, and the scheduler picks clocks and cores |
| iOS, iPadOS | `ProcessInfo.thermalState` | Nominal, fair, serious or critical, with a notification |
| iOS, iPadOS | `isLowPowerModeEnabled` | The user wants battery over quality |

Map the state to a quality tier and lower the resolution first, then the effects, and the frame rate last. Step down promptly and step up only after the state has been stable for some seconds, or the game will oscillate between two tiers.

### Memory limits

A phone does not swap an application to disk. It terminates the one that uses too much, usually without a chance to react.

- Compress all textures with ASTC. ETC2 is for old devices only.
- Treat `onTrimMemory` (Android) and `didReceiveMemoryWarning` (iOS) as orders to free caches now.
- On iOS, ask `os_proc_available_memory()` how much is left.
- Budget well below the physical size. See [Streaming and Budgets](memory-optimization.html#streaming-and-budgets).

## Consoles

One specification, shared by every unit for years. A frame that fits on the development kit fits for every player.

| Console | CPU | GPU | Memory |
|---------|-----|-----|--------|
| PlayStation 5 | 8 cores Zen 2, up to 3.5 GHz | 36 CUs, up to 2.23 GHz | 16 GB at 448 GB/s |
| PlayStation 5 Pro | Same family | 60 CUs, better ray tracing, ML upscaling | 16 GB at 576 GB/s |
| Xbox Series X | 8 cores Zen 2, 3.8 GHz | 52 CUs, 1.825 GHz | 10 GB at 560 GB/s and 6 GB at 336 GB/s |
| Xbox Series S | 8 cores Zen 2, 3.6 GHz | 20 CUs, 1.565 GHz | 8 GB at 224 GB/s and 2 GB at 56 GB/s |
| Nintendo Switch 2 | 8 Arm cores | NVIDIA Ampere generation, 1,536 shader cores | 12 GB at 102 GB/s docked, 68 GB/s handheld |

<small>Switch 2 figures from Digital Foundry's hardware analysis of May 2025; Nintendo does not publish them.</small>

What this allows:

- **Exact budgets**, and optimizations worth a tenth of a millisecond, because they reach every player.
- **Precompiled shaders.** The GPU is known, so there is no compilation at run time and no stutter from it.
- **Unconditional use of features** such as the decompression hardware, without a fallback path.

"Fixed" still means several targets. The Series S has the smallest memory and is usually where an Xbox title runs out first.

### The bandwidth budget

CPU and GPU share one memory. Nothing needs copying between them, but both use the same bus. Divide it by the frame rate:

$$B_{\text{frame}} = \frac{448\ \text{GB/s}}{60\ \text{s}^{-1}} \approx 7.5\ \text{GB per frame}$$

That sounds like plenty. At 4K, one full-screen pass over a single 8-byte-per-pixel target moves 66 MB, or 133 MB if it reads and writes. A G-buffer of five such targets, overdraw of 2 and a dozen full-screen passes already exceed 2 GB, before textures, shadows, ray tracing and the CPU. Peak bandwidth is never reached in practice either. On consoles, count the bytes per pass as carefully as the milliseconds.

## PC and Handheld PC

Integrated laptop graphics and a flagship GPU run the same binary. The only strategy is to scale.

| Setting | Main cost | Notes |
|---------|-----------|-------|
| Texture quality | Video memory | Almost free in time, until it no longer fits; then severe stutter |
| Shadows | Geometry, fill rate, CPU draws | Often good value in the middle of the range |
| Draw distance, LOD | Geometry, CPU | The setting for slow CPUs |
| Global illumination, reflections | Ray tracing or shader time | Largest range from low to high |
| Volumetrics, post-processing | Fill rate | Half resolution is rarely noticed |
| Internal resolution | Everything per pixel | See [below](#dynamic-resolution) |

- **Order settings by visible gain per millisecond**, and build presets from that list.
- **Low must run** on the real minimum hardware, tested there and not extrapolated.
- **Detect and choose a preset** at first launch, and show how much video memory the current settings need.
- **Compile shaders before play.** Compilation during play is still among the most common complaints about PC versions.

**Handhelds** such as the Steam Deck, and small fixed boxes such as Valve's Steam Machine (June 2026), are PCs that can be treated like consoles: one known configuration deserves its own tested preset. On battery, a cap at a divisor of the refresh rate (45 FPS on a 90 Hz screen) works as it does on a phone.

### Dynamic resolution

The heaviest scene is always heavier than the one you tuned for. **Dynamic resolution** adjusts the internal resolution every frame to hold a time target. If GPU time were proportional to the number of pixels, which is the square of the scale $s$, the correct new scale would be

$$s_{n+1} = s_n \sqrt{\frac{t_{\text{target}}}{t_n}}$$

Part of the cost does not depend on resolution, and timings are noisy, so controllers move only a part of the way at each step.

<figure class="fig">
<svg viewBox="0 0 720 400" role="img" aria-label="Frame time and render scale through a load spike with no scaling and with two controllers">
  <path class="grid" d="M64 190L540 190"/>
  <text class="t2" x="56" y="194" text-anchor="end">10</text>
  <path class="grid" d="M64 134.3L540 134.3"/>
  <text class="t2" x="56" y="138.3" text-anchor="end">15</text>
  <path class="grid" d="M64 78.6L540 78.6"/>
  <text class="t2" x="56" y="82.6" text-anchor="end">20</text>
  <path class="axis" d="M64 34V190H540"/>
  <text class="t2" x="18" y="22">GPU ms per frame</text>
  <path class="edge dash" d="M64 115.7L540 115.7"/>
  <text class="t2" x="536" y="110.7" text-anchor="end">budget 16.7 ms</text>
  <path class="s4" d="M64 145.4L68 145.4L71.9 145.4L75.9 145.4L79.9 145.4L83.8 145.4L87.8 145.4L91.8 145.4L95.7 145.4L99.7 145.4L103.7 145.4L107.6 145.4L111.6 145.4L115.6 145.4L119.5 145.4L123.5 145.4L127.5 145.4L131.4 145.4L135.4 145.4L139.4 145.4L143.3 53.5L147.3 53.5L151.3 53.5L155.2 53.5L159.2 53.5L163.2 53.5L167.1 53.5L171.1 53.5L175.1 53.5L179 53.5L183 53.5L187 53.5L190.9 53.5L194.9 53.5L198.9 53.5L202.8 53.5L206.8 53.5L210.8 53.5L214.7 53.5L218.7 53.5L222.7 53.5L226.6 53.5L230.6 53.5L234.6 53.5L238.5 53.5L242.5 53.5L246.5 53.5L250.4 53.5L254.4 53.5L258.4 53.5L262.3 53.5L266.3 53.5L270.3 53.5L274.2 53.5L278.2 53.5L282.2 53.5L286.1 53.5L290.1 53.5L294.1 53.5L298 53.5L302 53.5L306 53.5L309.9 53.5L313.9 53.5L317.9 53.5L321.8 53.5L325.8 53.5L329.8 53.5L333.7 53.5L337.7 53.5L341.7 120.9L345.6 120.9L349.6 120.9L353.6 120.9L357.5 120.9L361.5 120.9L365.5 120.9L369.4 120.9L373.4 120.9L377.4 120.9L381.3 120.9L385.3 120.9L389.3 120.9L393.2 120.9L397.2 120.9L401.2 120.9L405.1 120.9L409.1 120.9L413.1 120.9L417 120.9L421 120.9L425 120.9L428.9 120.9L432.9 120.9L436.9 120.9L440.8 120.9L444.8 120.9L448.8 120.9L452.7 120.9L456.7 120.9L460.7 120.9L464.6 120.9L468.6 120.9L472.6 120.9L476.5 120.9L480.5 120.9L484.5 120.9L488.4 120.9L492.4 120.9L496.4 120.9L500.3 120.9L504.3 120.9L508.3 120.9L512.2 120.9L516.2 120.9L520.2 120.9L524.1 120.9L528.1 120.9L532.1 120.9L536 120.9"/>
  <path class="s2" d="M64 145.4L68 145.4L71.9 145.4L75.9 145.4L79.9 145.4L83.8 145.4L87.8 145.4L91.8 145.4L95.7 145.4L99.7 145.4L103.7 145.4L107.6 145.4L111.6 145.4L115.6 145.4L119.5 145.4L123.5 145.4L127.5 145.4L131.4 145.4L135.4 145.4L139.4 145.4L143.3 53.5L147.3 72.3L151.3 86.3L155.2 96.9L159.2 105L163.2 111.3L167.1 116.1L171.1 119.9L175.1 122.9L179 125.2L183 127.1L187 128.6L190.9 129.7L194.9 130.6L198.9 131.4L202.8 132L206.8 132.4L210.8 132.8L214.7 133.1L218.7 133.3L222.7 133.5L226.6 133.7L230.6 133.8L234.6 133.9L238.5 134L242.5 134L246.5 134.1L250.4 134.1L254.4 134.2L258.4 134.2L262.3 134.2L266.3 134.2L270.3 134.2L274.2 134.2L278.2 134.3L282.2 134.3L286.1 134.3L290.1 134.3L294.1 134.3L298 134.3L302 134.3L306 134.3L309.9 134.3L313.9 134.3L317.9 134.3L321.8 134.3L325.8 134.3L329.8 134.3L333.7 134.3L337.7 134.3L341.7 176.3L345.6 169L349.6 162.8L353.6 157.6L357.5 153.2L361.5 149.7L365.5 146.7L369.4 144.3L373.4 142.4L377.4 140.8L381.3 139.5L385.3 138.5L389.3 137.6L393.2 137L397.2 136.4L401.2 136L405.1 135.7L409.1 135.4L413.1 135.2L417 135L421 134.9L425 134.7L428.9 134.7L432.9 134.6L436.9 134.5L440.8 134.5L444.8 134.4L448.8 134.4L452.7 134.4L456.7 134.4L460.7 134.3L464.6 134.3L468.6 134.3L472.6 134.3L476.5 134.3L480.5 134.3L484.5 134.3L488.4 134.3L492.4 134.3L496.4 134.3L500.3 134.3L504.3 134.3L508.3 134.3L512.2 134.3L516.2 134.3L520.2 134.3L524.1 134.3L528.1 134.3L532.1 134.3L536 134.3"/>
  <path class="s1" d="M64 145.4L68 145.4L71.9 145.4L75.9 145.4L79.9 145.4L83.8 145.4L87.8 145.4L91.8 145.4L95.7 145.4L99.7 145.4L103.7 145.4L107.6 145.4L111.6 145.4L115.6 145.4L119.5 145.4L123.5 145.4L127.5 145.4L131.4 145.4L135.4 145.4L139.4 145.4L143.3 53.5L147.3 110.5L151.3 126.3L155.2 131.5L159.2 133.3L163.2 133.9L167.1 134.2L171.1 134.2L175.1 134.3L179 134.3L183 134.3L187 134.3L190.9 134.3L194.9 134.3L198.9 134.3L202.8 134.3L206.8 134.3L210.8 134.3L214.7 134.3L218.7 134.3L222.7 134.3L226.6 134.3L230.6 134.3L234.6 134.3L238.5 134.3L242.5 134.3L246.5 134.3L250.4 134.3L254.4 134.3L258.4 134.3L262.3 134.3L266.3 134.3L270.3 134.3L274.2 134.3L278.2 134.3L282.2 134.3L286.1 134.3L290.1 134.3L294.1 134.3L298 134.3L302 134.3L306 134.3L309.9 134.3L313.9 134.3L317.9 134.3L321.8 134.3L325.8 134.3L329.8 134.3L333.7 134.3L337.7 134.3L341.7 176.3L345.6 173.4L349.6 170.7L353.6 168.2L357.5 165.7L361.5 163.5L365.5 161.4L369.4 159.4L373.4 157.5L377.4 155.8L381.3 154.2L385.3 152.7L389.3 151.3L393.2 150L397.2 148.8L401.2 147.7L405.1 146.7L409.1 145.7L413.1 144.8L417 144L421 143.3L425 142.6L428.9 141.9L432.9 141.3L436.9 140.8L440.8 140.3L444.8 139.8L448.8 139.4L452.7 139L456.7 138.6L460.7 138.3L464.6 137.9L468.6 137.6L472.6 137.4L476.5 137.1L480.5 136.9L484.5 136.7L488.4 136.5L492.4 136.3L496.4 136.2L500.3 136L504.3 135.9L508.3 135.8L512.2 135.6L516.2 135.5L520.2 135.4L524.1 135.3L528.1 135.3L532.1 135.2L536 135.1"/>
  <text class="th" x="548" y="61.9">no scaling</text>
  <path class="grid" d="M64 340L540 340"/>
  <text class="t2" x="56" y="344" text-anchor="end">60%</text>
  <path class="grid" d="M64 289.5L540 289.5"/>
  <text class="t2" x="56" y="293.5" text-anchor="end">80%</text>
  <path class="grid" d="M64 239L540 239"/>
  <text class="t2" x="56" y="243" text-anchor="end">100%</text>
  <path class="axis" d="M64 340L64 345"/>
  <text class="t2" x="64" y="360" text-anchor="middle">0</text>
  <path class="axis" d="M222.7 340L222.7 345"/>
  <text class="t2" x="222.7" y="360" text-anchor="middle">40</text>
  <path class="axis" d="M381.3 340L381.3 345"/>
  <text class="t2" x="381.3" y="360" text-anchor="middle">80</text>
  <path class="axis" d="M540 340L540 345"/>
  <text class="t2" x="540" y="360" text-anchor="middle">120</text>
  <path class="axis" d="M64 234V340H540"/>
  <text class="t2" x="302" y="380" text-anchor="middle">frame number</text>
  <text class="t2" x="18" y="222">render scale (per axis)</text>
  <path class="s2" d="M64 239L68 239L71.9 239L75.9 239L79.9 239L83.8 239L87.8 239L91.8 239L95.7 239L99.7 239L103.7 239L107.6 239L111.6 239L115.6 239L119.5 239L123.5 239L127.5 239L131.4 239L135.4 239L139.4 239L143.3 239L147.3 250.3L151.3 259.1L155.2 266L159.2 271.4L163.2 275.7L167.1 279.1L171.1 281.7L175.1 283.8L179 285.5L183 286.9L187 287.9L190.9 288.8L194.9 289.5L198.9 290L202.8 290.4L206.8 290.8L210.8 291.1L214.7 291.3L218.7 291.5L222.7 291.6L226.6 291.7L230.6 291.8L234.6 291.9L238.5 291.9L242.5 292L246.5 292L250.4 292L254.4 292.1L258.4 292.1L262.3 292.1L266.3 292.1L270.3 292.1L274.2 292.1L278.2 292.1L282.2 292.1L286.1 292.1L290.1 292.2L294.1 292.2L298 292.2L302 292.2L306 292.2L309.9 292.2L313.9 292.2L317.9 292.2L321.8 292.2L325.8 292.2L329.8 292.2L333.7 292.2L337.7 292.2L341.7 292.2L345.6 284.4L349.6 278L353.6 272.8L357.5 268.5L361.5 265L365.5 262.3L369.4 260L373.4 258.2L377.4 256.7L381.3 255.5L385.3 254.6L389.3 253.8L393.2 253.2L397.2 252.7L401.2 252.4L405.1 252L409.1 251.8L413.1 251.6L417 251.4L421 251.3L425 251.2L428.9 251.1L432.9 251.1L436.9 251L440.8 251L444.8 250.9L448.8 250.9L452.7 250.9L456.7 250.9L460.7 250.8L464.6 250.8L468.6 250.8L472.6 250.8L476.5 250.8L480.5 250.8L484.5 250.8L488.4 250.8L492.4 250.8L496.4 250.8L500.3 250.8L504.3 250.8L508.3 250.8L512.2 250.8L516.2 250.8L520.2 250.8L524.1 250.8L528.1 250.8L532.1 250.8L536 250.8"/>
  <path class="s1" d="M64 239L68 239L71.9 239L75.9 239L79.9 239L83.8 239L87.8 239L91.8 239L95.7 239L99.7 239L103.7 239L107.6 239L111.6 239L115.6 239L119.5 239L123.5 239L127.5 239L131.4 239L135.4 239L139.4 239L143.3 239L147.3 275.2L151.3 286.3L155.2 290.1L159.2 291.4L163.2 291.9L167.1 292.1L171.1 292.1L175.1 292.2L179 292.2L183 292.2L187 292.2L190.9 292.2L194.9 292.2L198.9 292.2L202.8 292.2L206.8 292.2L210.8 292.2L214.7 292.2L218.7 292.2L222.7 292.2L226.6 292.2L230.6 292.2L234.6 292.2L238.5 292.2L242.5 292.2L246.5 292.2L250.4 292.2L254.4 292.2L258.4 292.2L262.3 292.2L266.3 292.2L270.3 292.2L274.2 292.2L278.2 292.2L282.2 292.2L286.1 292.2L290.1 292.2L294.1 292.2L298 292.2L302 292.2L306 292.2L309.9 292.2L313.9 292.2L317.9 292.2L321.8 292.2L325.8 292.2L329.8 292.2L333.7 292.2L337.7 292.2L341.7 292.2L345.6 289.1L349.6 286.2L353.6 283.5L357.5 281L361.5 278.7L365.5 276.5L369.4 274.6L373.4 272.7L377.4 271L381.3 269.4L385.3 268L389.3 266.6L393.2 265.4L397.2 264.3L401.2 263.2L405.1 262.2L409.1 261.3L413.1 260.5L417 259.7L421 259L425 258.4L428.9 257.8L432.9 257.2L436.9 256.7L440.8 256.2L444.8 255.8L448.8 255.4L452.7 255L456.7 254.7L460.7 254.4L464.6 254.1L468.6 253.8L472.6 253.6L476.5 253.4L480.5 253.2L484.5 253L488.4 252.8L492.4 252.6L496.4 252.5L500.3 252.4L504.3 252.2L508.3 252.1L512.2 252L516.2 251.9L520.2 251.8L524.1 251.7L528.1 251.7L532.1 251.6L536 251.5"/>
  <text class="th" x="548" y="254.8">even damping, 25%</text>
  <text class="th" x="548" y="273.5">fast down, slow up</text>
</svg>
<figcaption>Simulated: 3 ms of fixed GPU work plus 11 ms that scales with pixels, and a scene that becomes 75% heavier at frame 20. Without scaling 50 frames miss the budget. The damped controller misses 6. Reacting quickly to a miss and slowly to spare time cuts that to 2, and the slow recovery is not visible.</figcaption>
</figure>

```cpp
#include <algorithm>
#include <cmath>

// Once per frame, with the measured GPU time of a recent frame.
float update_render_scale(float gpu_ms, float target_ms, float scale,
                          float min_s = 0.5f, float max_s = 1.0f) {
    float wanted = scale * std::sqrt(target_ms / std::max(gpu_ms, 0.01f));
    float gain   = wanted < scale ? 0.8f : 0.1f;   // quick to help, slow to recover
    return std::clamp(scale + gain * (wanted - scale), min_s, max_s);
}
```

Aim below the budget (15 ms of 16.7 in the figure). Real measurements arrive a few frames late, so lower the fast gain if the scale starts to oscillate.

### Upscaling and Frame Generation

Temporal upscalers rebuild a sharp image from a smaller render, motion vectors and earlier frames. [How they work](../graphics/3d-rendering.html#temporal-accumulation) is on the graphics page. The options in December 2026:

| Technology | Runs on | Notes |
|------------|----------|-------|
| DLSS 4.5 Super Resolution (NVIDIA) | All GeForce RTX GPUs | Second-generation transformer model; slower on RTX 20 and 30, which lack FP8 |
| FSR 4.1 (AMD) | Radeon RX 9000; RX 7000 since June 2026 and desktop RX 6000 since October 2026 | Machine-learned. The older cards use an INT8 model. FSR 3.1 remains for all other GPUs |
| XeSS 3 (Intel) | Best on Arc; fallback path on other GPUs | Multi-frame generation on Intel hardware only |
| PSSR (Sony) | PS5 Pro | Upgraded model released in March 2026 |
| MetalFX (Apple) | Apple silicon | Upscaling, denoising and frame interpolation |
| TSR (Unreal Engine) | Any GPU | Part of the engine; not machine-learned |

**Frame generation** inserts synthesized frames between rendered ones: up to five per rendered frame with DLSS 4.5 on the RTX 50 series, up to three with XeSS 3. Motion looks smoother. The game does not respond faster: input is still sampled at the rendered rate, and holding a frame back for interpolation adds delay. Meet the budget first and use it on top.

## Compiler and Build Optimizations

The build can be worth as much as weeks of source changes, and it applies to the entire program.

```mermaid
flowchart LR
    S["Source"] --> C["Compile<br/>-O2, -march"]
    C --> L["Link<br/>LTO"]
    L --> P["Rebuild with<br/>a profile (PGO)"]
    P --> B["Reorder the binary<br/>(BOLT, Propeller)"]
```

| GCC, Clang | MSVC | Meaning |
|-------------|------|---------|
| `-O0` | `/Od` | None. Debugging only |
| `-O2` | `/O2` | The default for release builds |
| `-O3` | | More inlining, unrolling and vectorization. Usually helps numeric code, and can hurt by growing the program |
| `-Os`, `-Oz` | `/O1` | Small code |
| `-Ofast` | `/fp:fast` | `-O3` plus unsafe floating-point math: assumes no NaN, reorders sums. Prefer the specific flag you need |

Never profile an unoptimized build. Use `-O2 -g`, or `/O2 /Zi`.

### Link-time optimization

Normally the compiler sees one source file at a time and cannot inline a function from another. **LTO** (`-flto`; MSVC `/GL` with `/LTCG`) postpones optimization until the whole program is visible. Clang's **ThinLTO** (`-flto=thin`) gets most of the benefit with parallel, incremental links, and is the practical choice for large code bases.

### Targeting the CPU

| Target | Adds | Safe for |
|--------|------------------|-----|
| `x86-64` (default) | SSE2 | Everything since 2003 |
| `x86-64-v2` | SSE4.2, POPCNT | Almost all PCs in use; baseline of RHEL 9 |
| `x86-64-v3` | AVX2, FMA, BMI | Most PCs since about 2015, but not some low-end chips of later years; baseline of RHEL 10 |
| `x86-64-v4` | AVX-512 | Servers and recent AMD desktops. Not a safe PC baseline |
| `-march=native` | Whatever the build machine has | Only programs that never leave it |

On fixed hardware, name the exact CPU (`-mcpu=` on Arm). On PCs, set a modest baseline and compile the few hot functions several times. The best version is chosen when the program loads:

```cpp
#include <cstddef>

// GCC, and recent Clang, on Linux
__attribute__((target_clones("avx2", "default")))
void scale(float* v, std::size_t n, float k) {
    for (std::size_t i = 0; i < n; ++i) v[i] *= k;
}
```

### Profile-guided optimization

Which side of a branch is common? Which calls deserve inlining? A compiler guesses. **PGO** replaces the guesses by counts from a training run.

```bash
clang++ -O2 -fprofile-generate -o app.inst app.cpp
./app.inst --run-representative-workload     # writes default_*.profraw
llvm-profdata merge -output=app.profdata default_*.profraw
clang++ -O2 -fprofile-use=app.profdata -o app app.cpp
```

GCC uses the same two flags with its own file format, and MSVC uses `/GENPROFILE` and `/USEPROFILE`. The result has likely paths laid out in a straight line, hot calls inlined even when large, cold code moved elsewhere, and frequent targets of indirect calls tested first.

It helps large, branchy programs such as compilers, databases, interpreters and browsers, often by 5 to 20 percent. A small numeric loop gains nothing. **The training run must resemble real use**: a profile of the test suite optimizes error handling. Automate the cycle in CI, because a stale profile fades as the code changes.

**Sampling-based** PGO (AutoFDO) takes the profile from `perf` on an ordinary release build, even in production, and is easier to keep fresh. Other languages have it too: Rust (`cargo-pgo`), Go (a `default.pgo` file in the main package, since Go 1.21), and .NET, where the JIT does it by default since .NET 8.

### Post-link optimization

**BOLT** (part of LLVM) and **Propeller** reorder the functions and basic blocks of a finished binary according to a sampled profile. They matter when hot code is larger than the instruction cache, as in large servers and compilers, and add to the gains from LTO and PGO. The top-down category *front end* tells you [whether you have that problem](./cpu-optimization.html#top-down-microarchitecture-analysis).

## See also

- [GPU Optimization](gpu-optimization.html): finding the unit that limits a frame
- [CPU Profiling & Tuning](cpu-optimization.html): the measurements that justify a build change
- [VR & AR](../vr-ar/): phone-class heat limits with stricter frame deadlines
- [Unreal Engine](../technology/unreal.html): scalability groups and platform profiling in practice
