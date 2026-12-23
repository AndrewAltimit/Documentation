---
layout: docs
title: Game Development
description: "How a game runs: the engine, the frame, the fixed-timestep loop and data-oriented entities, with a map of the pages on rendering, netcode, AI and production."
---

A game is a simulation with a deadline. It reads input, advances a model of the world, and turns the result into images and sound, 30 to 240 times a second. At 60 frames per second everything has to fit in 16.7 ms, and a frame that is ready late is a visible stutter. Most of the architecture described in this section exists to meet that deadline while leaving designers free to change the rules.

{% include section-map.html id="games" %}

**Where to start.** New to game programming: read this page, then [Save Systems](save-systems.html) and [UI/UX & Menus](ui-design.html). Building something small: [Procedural Generation](procedural-generation.html) stretches a small content budget, and [Testing & QA](testing-qa.html) is worth reading early. Online games: [Multiplayer Networking](multiplayer-networking.html) first, because it constrains how everything else is written.

## Anatomy of a frame

The engine owns the loop and the subsystems. Game code mostly lives in the simulation step, and the other systems read the world state it produces: the renderer draws it, audio positions sounds in it, the UI reports on it, the save system writes it out, and networking keeps several copies of it in agreement.

These jobs do not run one after another. The game thread simulates frame N+1 while the render thread prepares draw calls for frame N, and the GPU may still be drawing the frame before that.

<figure class="fig">
<svg viewBox="0 0 720 296" role="img" aria-label="Game thread, render thread and GPU each working on a different frame at the same moment">
<defs><marker id="pf-a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path class="head" d="M0 0L8 4L0 8z"/></marker></defs>
<text x="8" y="58" class="th">Game thread</text>
<rect class="w1" x="110" y="34" width="100.8" height="36" rx="4"/>
<text x="160.4" y="57" class="th" text-anchor="middle">frame N</text>
<rect class="box" x="250" y="34" width="100.8" height="36" rx="4"/>
<text x="300.4" y="57" class="t2" text-anchor="middle">N+1</text>
<rect class="box" x="390" y="34" width="100.8" height="36" rx="4"/>
<text x="440.4" y="57" class="t2" text-anchor="middle">N+2</text>
<rect class="box" x="530" y="34" width="100.8" height="36" rx="4"/>
<text x="580.4" y="57" class="t2" text-anchor="middle">N+3</text>
<text x="8" y="108" class="th">Render thread</text>
<rect class="w2" x="250" y="84" width="75.6" height="36" rx="4"/>
<text x="287.8" y="107" class="th" text-anchor="middle">frame N</text>
<rect class="box" x="390" y="84" width="75.6" height="36" rx="4"/>
<text x="427.8" y="107" class="t2" text-anchor="middle">N+1</text>
<rect class="box" x="530" y="84" width="75.6" height="36" rx="4"/>
<text x="567.8" y="107" class="t2" text-anchor="middle">N+2</text>
<text x="8" y="158" class="th">GPU</text>
<rect class="w3" x="285" y="134" width="117.6" height="36" rx="4"/>
<text x="343.8" y="157" class="th" text-anchor="middle">frame N</text>
<rect class="box" x="425" y="134" width="117.6" height="36" rx="4"/>
<text x="483.8" y="157" class="t2" text-anchor="middle">N+1</text>
<rect class="box" x="565" y="134" width="105" height="36" rx="4"/>
<text x="617.5" y="157" class="t2" text-anchor="middle">N+2</text>
<text x="8" y="208" class="th">Display</text>
<rect class="w4" x="530" y="184" width="140" height="36" rx="4"/>
<text x="600" y="207" class="th" text-anchor="middle">frame N</text>
<path class="grid" d="M110 24V228"/>
<text x="110" y="244" class="t2" text-anchor="middle">0 ms</text>
<path class="grid" d="M250 24V228"/>
<text x="250" y="244" class="t2" text-anchor="middle">16.7 ms</text>
<path class="grid" d="M390 24V228"/>
<text x="390" y="244" class="t2" text-anchor="middle">33.3 ms</text>
<path class="grid" d="M530 24V228"/>
<text x="530" y="244" class="t2" text-anchor="middle">50.0 ms</text>
<path class="grid" d="M670 24V228"/>
<text x="670" y="244" class="t2" text-anchor="middle">66.7 ms</text>
<path class="edge" d="M110 266H530" marker-end="url(#pf-a)" marker-start="url(#pf-a)"/>
<text x="320" y="286" text-anchor="middle">input sampled to image on screen: 3 × 16.7 = 50 ms</text>
</svg>
<figcaption>A pipelined 60 Hz frame with illustrative stage times of 12, 9 and 14 ms. The stages add up to 35 ms, more than two frame intervals, yet a new image is ready every 16.7 ms because each stage already works on the next frame. The price is latency: input read for frame N is seen 50 ms later.</figcaption>
</figure>

This explains two things that surprise newcomers. A game can run at 60 fps although no single frame takes less than 35 ms of work, and raising the frame rate reduces input lag by more than one frame interval, because every stage of the pipeline gets shorter.

**Frame pacing** matters as much as the average. Alternating 10 ms and 23 ms frames average 60 fps but look worse than a steady 50 fps, because motion advances in uneven jumps. Track the slowest 1% of frame times, not only the mean; [Performance Optimization](../optimization/) covers how to find what causes them.

## Engines

An engine supplies the loop, renderer, audio, physics, input, asset pipeline and editor. The choice fixes the language the team works in, the platforms it can reach and what it pays.

| Engine | Languages | Strengths | Terms (December 2026) |
|--------|-----------|-----------|-----------|
| [**Unreal Engine 5**](../technology/unreal.html) | C++, Blueprints | High-end 3D, large streamed worlds, console tooling, built-in replication | 5% royalty on a product's lifetime gross revenue above US\$1 million; 3.5% for eligible games that also launch on the Epic Games Store. Sales made through that store are royalty-free |
| **Unity 6** | C# | Mobile and cross-platform reach, 2D and 3D, large asset ecosystem, ECS for data-oriented code | Free Personal tier up to US\$200,000 a year in revenue and funding; Pro from US\$2,310 per seat per year. No royalty; the 2023 per-install fee was cancelled in 2024 |
| **Godot 4** | GDScript, C#, C++ | Light, fast iteration, strong 2D, readable source | MIT license, no fees |
| **Bevy, O3DE, Defold, GameMaker** | Rust; C++; Lua; GML | Bevy is ECS-first and pre-1.0; O3DE targets open-source 3D; Defold and GameMaker suit 2D | Varies |
| **In-house** (id Tech, Frostbite, Decima, RE Engine) | C++ | Tuned to one studio's genres and platforms | Internal |

Weigh target platforms (console support and certification tooling), the languages the team already knows, genre, source access (Unreal and Godot ship it; Unity sells it as an enterprise add-on) and cost over the product's life. Moving engines in mid-project is close to starting again, so prototype the riskiest system in the candidate engine before committing.

## Game Loop Architecture

The central decision in a game loop is how simulated time relates to real time.

| Approach | What happens | Problem |
|----------|----------|---------|
| Variable timestep, `update(dt)` | Each update advances by the measured frame time | Physics depends on frame rate. A long frame gives a large `dt`, and objects tunnel through walls. Replays do not reproduce |
| Fixed step, locked frame rate | One update per frame, constant `dt` | The game runs in slow motion when frames are late and cannot use a faster display |
| **Fixed simulation, variable rendering** | Whole fixed steps are taken from an accumulator; rendering interpolates between the last two states | Up to one step of added latency, and the previous state must be kept |

The third approach is the standard one, popularized by Glenn Fiedler's article "Fix Your Timestep!". Real time is poured into an accumulator, and the simulation removes it in fixed portions:

```cpp
const double dt = 1.0 / 60.0;          // simulation step
double accumulator = 0.0;
double previous = now();

while (running) {
    double current = now();
    double frameTime = std::min(current - previous, 0.25);  // cap: see below
    previous = current;
    accumulator += frameTime;

    pollInput();
    while (accumulator >= dt) {        // catch up in whole fixed steps
        prevState = state;
        simulate(state, dt);           // physics, gameplay, AI
        accumulator -= dt;
    }

    double alpha = accumulator / dt;   // how far into the next step we are
    render(lerp(prevState, state, alpha));
}
```

<figure class="fig">
<svg viewBox="0 0 720 252" role="img" aria-label="Eight rendered frames of uneven length above seven simulation steps of exactly 16.7 milliseconds">
<defs><marker id="ts-a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path class="head" d="M0 0L8 4L0 8z"/></marker></defs>
<text x="10" y="64" class="th">Frames</text>
<text x="10" y="154" class="th">Steps</text>
<text x="10" y="218" class="th">Shown</text>
<rect class="w4" x="70" y="40" width="51.7" height="38"/>
<text x="95.8" y="64" class="t2" text-anchor="middle">11</text>
<rect class="box" x="121.7" y="40" width="56.4" height="38"/>
<text x="149.9" y="64" class="t2" text-anchor="middle">12</text>
<rect class="w4" x="178.1" y="40" width="112.8" height="38"/>
<text x="234.5" y="64" class="t2" text-anchor="middle">24</text>
<rect class="box" x="290.9" y="40" width="42.3" height="38"/>
<text x="312.1" y="64" class="t2" text-anchor="middle">9</text>
<rect class="w4" x="333.2" y="40" width="216.2" height="38"/>
<text x="441.3" y="64" class="t2" text-anchor="middle">46</text>
<rect class="box" x="549.4" y="40" width="56.4" height="38"/>
<text x="577.6" y="64" class="t2" text-anchor="middle">12</text>
<rect class="w4" x="605.8" y="40" width="47" height="38"/>
<text x="629.3" y="64" class="t2" text-anchor="middle">10</text>
<rect class="box" x="652.8" y="40" width="37.6" height="38"/>
<text x="671.6" y="64" class="t2" text-anchor="middle">8</text>
<rect class="w1" x="71.5" y="130" width="75.3" height="38"/>
<text x="109.2" y="154" class="t2" text-anchor="middle">S1</text>
<rect class="w1" x="149.8" y="130" width="75.3" height="38"/>
<text x="187.5" y="154" class="t2" text-anchor="middle">S2</text>
<rect class="w1" x="228.2" y="130" width="75.3" height="38"/>
<text x="265.8" y="154" class="t2" text-anchor="middle">S3</text>
<rect class="w1" x="306.5" y="130" width="75.3" height="38"/>
<text x="344.2" y="154" class="t2" text-anchor="middle">S4</text>
<rect class="w1" x="384.8" y="130" width="75.3" height="38"/>
<text x="422.5" y="154" class="t2" text-anchor="middle">S5</text>
<rect class="w1" x="463.2" y="130" width="75.3" height="38"/>
<text x="500.8" y="154" class="t2" text-anchor="middle">S6</text>
<rect class="w1" x="541.5" y="130" width="75.3" height="38"/>
<text x="579.2" y="154" class="t2" text-anchor="middle">S7</text>
<path class="edge dash" d="M121.7 78V124" marker-end="url(#ts-a)"/>
<text x="121.7" y="30" class="th" text-anchor="middle">0</text>
<path class="edge dash" d="M178.1 78V124" marker-end="url(#ts-a)"/>
<text x="178.1" y="30" class="th" text-anchor="middle">1</text>
<circle class="f2" cx="99.8" cy="213" r="4.5"/>
<path class="edge dash" d="M290.9 78V124" marker-end="url(#ts-a)"/>
<text x="290.9" y="30" class="th" text-anchor="middle">1</text>
<circle class="f2" cx="212.6" cy="213" r="4.5"/>
<path class="edge dash" d="M333.2 78V124" marker-end="url(#ts-a)"/>
<text x="333.2" y="30" class="th" text-anchor="middle">1</text>
<circle class="f2" cx="254.9" cy="213" r="4.5"/>
<path class="edge dash" d="M549.4 78V124" marker-end="url(#ts-a)"/>
<text x="549.4" y="30" class="th" text-anchor="middle">3</text>
<circle class="f2" cx="471.1" cy="213" r="4.5"/>
<path class="edge dash" d="M605.8 78V124" marker-end="url(#ts-a)"/>
<text x="605.8" y="30" class="th" text-anchor="middle">0</text>
<circle class="f2" cx="527.5" cy="213" r="4.5"/>
<path class="edge dash" d="M652.8 78V124" marker-end="url(#ts-a)"/>
<text x="652.8" y="30" class="th" text-anchor="middle">1</text>
<circle class="f2" cx="574.5" cy="213" r="4.5"/>
<path class="edge dash" d="M690.4 78V124" marker-end="url(#ts-a)"/>
<text x="690.4" y="30" class="th" text-anchor="middle">0</text>
<circle class="f2" cx="612.1" cy="213" r="4.5"/>
<text x="10" y="30" class="t2">Run</text>
<path class="axis" d="M70 213H690.4"/>
<path class="axis" d="M70 209v8"/>
<text x="70" y="240" class="t2" text-anchor="middle">0 ms</text>
<path class="axis" d="M164 209v8"/>
<text x="164" y="240" class="t2" text-anchor="middle">20 ms</text>
<path class="axis" d="M258 209v8"/>
<text x="258" y="240" class="t2" text-anchor="middle">40 ms</text>
<path class="axis" d="M352 209v8"/>
<text x="352" y="240" class="t2" text-anchor="middle">60 ms</text>
<path class="axis" d="M446 209v8"/>
<text x="446" y="240" class="t2" text-anchor="middle">80 ms</text>
<path class="axis" d="M540 209v8"/>
<text x="540" y="240" class="t2" text-anchor="middle">100 ms</text>
<path class="axis" d="M634 209v8"/>
<text x="634" y="240" class="t2" text-anchor="middle">120 ms</text>
</svg>
<figcaption>Uneven frames (lengths in ms) driving a fixed 60 Hz simulation, drawn to scale. The top number is how many steps the loop runs at the end of that frame: none after a short frame, three after the 46 ms hitch. Dots mark the simulated time each frame displays, always one step behind the wall clock, so motion stays even.</figcaption>
</figure>

The cap on `frameTime` prevents the *spiral of death*: if one step takes longer than `dt` to compute, each frame adds more steps than it can finish, and the loop never catches up. With the cap the game slows down instead of freezing.

Unity exposes the two clocks as `FixedUpdate` and `Update`, and Godot as `_physics_process` and `_process`. Unreal ticks at a variable rate by default, with optional physics substepping and fixed-tick async physics. Lockstep and [rollback netcode](multiplayer-networking.html#rollback-netcode) go further: they need a fixed step that is also **deterministic**, so that every machine computes exactly the same result.

### State machines

Logic above the loop is often a **finite state machine**: a character is in exactly one of Idle, Moving, Airborne or Stunned, with explicit transitions. Nesting states keeps the number of transitions down. Below, "hit leads to Stunned" is written once for `Grounded` rather than once for each state inside it.

```mermaid
stateDiagram-v2
    [*] --> Grounded
    state Grounded {
        [*] --> Idle
        Idle --> Moving: input
        Moving --> Idle: no input
    }
    Grounded --> Airborne: jump / fall
    Airborne --> Grounded: land
    Grounded --> Stunned: hit
    Airborne --> Stunned: hit
    Stunned --> Grounded: recover
```

The same structure runs menus, animation graphs and the overall game flow (boot, menu, loading, playing, paused). For characters that must choose among many behaviors, behavior trees and utility scoring scale better; see [Game AI](../ai-ml/game-ai.html#decision-making).

## Entity Component System (ECS)

An inheritance tree such as `Actor`, `Pawn`, `Character`, `FlyingCharacter` breaks down as soon as a designer asks for a flying turret. **Composition** solves this: an object is the set of components it has. An **entity component system** goes one step further and separates data from behavior.

| Part | What it is |
|------|------------|
| **Entity** | An identifier, usually an index plus a generation counter so that stale references can be detected |
| **Component** | Plain data with no behavior: `Position`, `Velocity`, `Health` |
| **System** | A function that runs over every entity with a given set of components |

The performance argument is about memory, not about elegance. A cache miss to main memory costs on the order of 100 ns, enough for hundreds of instructions, and the processor always loads whole 64-byte lines.

<figure class="fig fig--wide">
<svg viewBox="0 0 724 240" role="img" aria-label="Two cache lines holding two whole objects, compared with two cache lines holding five positions and five velocities">
<text x="8" y="26" class="th">Array of objects</text>
<text x="8" y="58" class="t2">line 0</text>
<rect class="w1" x="84" y="38" width="118.8" height="30"/>
<text x="143.4" y="58" class="t2" text-anchor="middle">position</text>
<rect class="w2" x="202.8" y="38" width="118.8" height="30"/>
<text x="262.2" y="58" class="t2" text-anchor="middle">velocity</text>
<rect class="box" x="321.6" y="38" width="39.6" height="30"/>
<text x="341.4" y="58" class="t2" text-anchor="middle">hp</text>
<rect class="box" x="361.2" y="38" width="356.4" height="30"/>
<text x="539.4" y="58" class="t2" text-anchor="middle">mesh, name, AI state, inventory …</text>
<text x="8" y="94" class="t2">line 1</text>
<rect class="w1" x="84" y="74" width="118.8" height="30"/>
<text x="143.4" y="94" class="t2" text-anchor="middle">position</text>
<rect class="w2" x="202.8" y="74" width="118.8" height="30"/>
<text x="262.2" y="94" class="t2" text-anchor="middle">velocity</text>
<rect class="box" x="321.6" y="74" width="39.6" height="30"/>
<text x="341.4" y="94" class="t2" text-anchor="middle">hp</text>
<rect class="box" x="361.2" y="74" width="356.4" height="30"/>
<text x="539.4" y="94" class="t2" text-anchor="middle">mesh, name, AI state, inventory …</text>
<text x="8" y="146" class="th">Array per component</text>
<text x="8" y="178" class="t2">position</text>
<rect class="w1" x="84" y="158" width="118.8" height="30"/>
<text x="143.4" y="178" class="t2" text-anchor="middle">entity 0</text>
<rect class="w1" x="202.8" y="158" width="118.8" height="30"/>
<text x="262.2" y="178" class="t2" text-anchor="middle">entity 1</text>
<rect class="w1" x="321.6" y="158" width="118.8" height="30"/>
<text x="381" y="178" class="t2" text-anchor="middle">entity 2</text>
<rect class="w1" x="440.4" y="158" width="118.8" height="30"/>
<text x="499.8" y="178" class="t2" text-anchor="middle">entity 3</text>
<rect class="w1" x="559.2" y="158" width="118.8" height="30"/>
<text x="618.6" y="178" class="t2" text-anchor="middle">entity 4</text>
<rect class="w1" x="678" y="158" width="39.6" height="30"/>
<text x="697.8" y="178" class="t2" text-anchor="middle">p5</text>
<text x="8" y="214" class="t2">velocity</text>
<rect class="w2" x="84" y="194" width="118.8" height="30"/>
<text x="143.4" y="214" class="t2" text-anchor="middle">entity 0</text>
<rect class="w2" x="202.8" y="194" width="118.8" height="30"/>
<text x="262.2" y="214" class="t2" text-anchor="middle">entity 1</text>
<rect class="w2" x="321.6" y="194" width="118.8" height="30"/>
<text x="381" y="214" class="t2" text-anchor="middle">entity 2</text>
<rect class="w2" x="440.4" y="194" width="118.8" height="30"/>
<text x="499.8" y="214" class="t2" text-anchor="middle">entity 3</text>
<rect class="w2" x="559.2" y="194" width="118.8" height="30"/>
<text x="618.6" y="214" class="t2" text-anchor="middle">entity 4</text>
<rect class="w2" x="678" y="194" width="39.6" height="30"/>
<text x="697.8" y="214" class="t2" text-anchor="middle">v5</text>
</svg>
<figcaption>Each row is one 64-byte cache line. A movement system needs 24 bytes per entity (tinted). With whole 64-byte objects it loads one line per entity and wastes 62% of it. With one array per component every loaded byte is used: 1,000 entities take 376 lines instead of 1,000.</figcaption>
</figure>

Tightly packed arrays also suit SIMD instructions, and systems that touch different components can run in parallel without locks. Two storage designs are common:

- **Archetype tables.** Entities with the same set of components share a table with one column per component. Iteration is as fast as in the figure, but adding or removing a component moves the entity to another table. Used by Unity Entities, Unreal Mass, Bevy and flecs.
- **Sparse sets.** Each component type has its own packed array with an index from entity to slot. Adding and removing is cheap; iterating over several components at once needs an extra lookup. Used by EnTT, and available per component in Bevy.

ECS pays off with thousands of similar things: crowds, projectiles, RTS units. For a few hundred unique, script-heavy objects, GameObjects, Actors or nodes are simpler to work with, and many games use both.

## Physics and collision {#design-physics-and-platforms}

Engines ship a rigid-body solver: Chaos in Unreal, PhysX in Unity's GameObject physics, and Jolt in Godot, where it has been the default for new 3D projects since 4.6. Testing every pair of $n$ objects costs $n(n-1)/2$ checks, almost 500,000 for 1,000 objects, so collision detection works in two phases:

1. The **broad phase** uses a bounding-volume tree, sweep-and-prune or a grid to find pairs whose boxes overlap, usually a few per object.
2. The **narrow phase** computes exact contacts for those pairs with GJK and EPA or the separating-axis test.

Player characters are usually not rigid bodies. A kinematic capsule with its own rules for steps, slopes and ledges gives control that a physically correct body cannot.

## Platforms

Platform limits shape technical choices early. Consoles require certification and usually offer fixed 30, 60 or 120 fps modes. Phones are limited by heat and battery long before peak speed, and by touch input. PCs range from handhelds to machines ten times faster, so every expensive feature needs a quality setting. See [Testing & QA](testing-qa.html) for certification and [Platform Tuning](../optimization/platform-tuning.html) for budgets.

## See also

- [Unreal Engine](../technology/unreal.html): how one large engine implements everything on this page
- [Game AI](../ai-ml/game-ai.html): decisions, navigation and movement for non-player characters
- [3D Rendering](../graphics/3d-rendering.html): what the render thread and GPU do with the frame
- [Performance Optimization](../optimization/): profiling and fixing the frames that miss the deadline
