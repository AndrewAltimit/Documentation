---
layout: docs
title: Unreal Engine
description: "How Unreal Engine 5 works, through version 5.9: Nanite, Lumen and MegaLights, the gameplay framework, Blueprints and C++, world streaming, replication and profiling."
permalink: /docs/technology/unreal.html
---

Unreal Engine is Epic Games' real-time 3D engine and editor, used for games and, outside games, for film, architecture, automotive design and simulation. The current release is **5.9** (10 December 2026).

Two ideas explain most of version 5. The renderer pays for *pixels* rather than for scene complexity: Nanite, Virtual Shadow Maps, Lumen and MegaLights each spend work only where the screen shows it. That removed the hand-made detail levels and lightmap baking that dominated production before. And gameplay is built on a **fixed framework** of classes (GameMode, PlayerController, Pawn and so on) that already assumes a networked game. Working with the framework is quick; working against it is not.

This page covers how Unreal does things. The engine-independent ideas are in [Game Development](../gamedev/), [Multiplayer Networking](../gamedev/multiplayer-networking.html), [Game AI](../ai-ml/game-ai.html), [Audio Design](../gamedev/audio-design.html) and [3D Rendering](../graphics/3d-rendering.html).

## Versions and licensing

### Release history

Epic ships roughly two feature releases a year. Features move through three maturity levels: **Experimental** (for evaluation; may change or be removed), **Beta** (stable API, not yet proven in large productions), and **Production-Ready**.

| Version | Released | Notable additions |
|---------|----------|-------------------|
| 5.0 | April 2022 | Nanite, Lumen, Virtual Shadow Maps, World Partition, MetaSounds, Temporal Super Resolution; Chaos replaces PhysX |
| 5.1 | November 2022 | Nanite support for masked materials and World Position Offset (enables Nanite foliage); Lumen and Nanite at 60 fps on current consoles |
| 5.2 | May 2023 | Procedural Content Generation (PCG) framework and Substrate materials (both Experimental) |
| 5.3 | September 2023 | Sparse volume textures, Skeletal Editor, continued PCG and Lumen work |
| 5.4 | April 2024 | Motion Matching, Nanite Tessellation (Experimental), faster rendering and cooking |
| 5.5 | November 2024 | MegaLights (Experimental), Substrate to Beta, Path Tracer and Choosers Production-Ready, animation authoring in Sequencer, Mobile Forward renderer improvements |
| 5.6 | June 2025 | In-editor MetaHuman Creator, faster hardware-ray-traced Lumen for 60 Hz on consoles, Fast Geometry Streaming (Experimental) |
| 5.7 | November 2025 | Substrate and PCG Production-Ready, Nanite Foliage (Experimental), MegaLights to Beta |
| 5.8 | June 2026 | MegaLights, Iris replication, Movie Render Graph, Mutable, and Chaos Cloth Production-Ready; Lumen Lite (Beta); Mesh Terrain, Substrate toon shading, and an editor MCP server (Experimental) |
| 5.9 | December 2026 | Faster Nanite culling, Unreal Animation Framework, WebAssembly and WebGPU browser builds for Blueprint-only projects, Gaussian splats, AI agent tooling and Unreal Canvas (all but the culling Experimental); revised license |

Epic called 5.8 the last planned major UE5 release, then shipped 5.9 six months later. Feature status changes between releases, so check the release notes and the Experimental/Beta feature lists for the exact version a project targets.

### Licensing

The engine is free to download and its C++ source is available on GitHub to anyone who links a GitHub account to an Epic account.

| Use | Terms (license of 10 December 2026) |
|-----|-------|
| Games and other interactive products sold to end users | 5% royalty on lifetime gross revenue above US\$1 million per product, or 3.5% for eligible games that launch on the Epic Games Store no later than on other stores. Sales made through the Epic Games Store itself are royalty-free. No seat fees |
| Other commercial use, such as visualization, live broadcast or digital twins | Free for companies with under US\$10 million in gross revenue over the last 12 months (funding counts); per-seat subscription above that |
| Rendered film, television, trailers and images | Free at any company size |

The same license lets anyone publish engine source code, including modified forks, provided the license travels with it and the fork is labelled as independent. It is still not open source: a fork cannot be relicensed. The previous limit for seat-free use was US\$1 million, so older guides are out of date. Read the [license itself](https://www.unrealengine.com/eula) before relying on any of this.

Assets are distributed through **Fab**, Epic's unified marketplace, launched in October 2024. It replaced the Unreal Engine Marketplace and absorbed the Sketchfab store, the ArtStation Marketplace, and Quixel's Megascans photogrammetry library.

### System requirements

A comfortable development machine runs Windows 11 with 32 GB of RAM or more and a DirectX 12 GPU with at least 8 GB of memory. Hardware-accelerated Lumen and ray tracing need a GPU with ray-tracing support and Shader Model 6 (NVIDIA RTX 2000 series, AMD RX 6000 series, Intel Arc A-series, or newer). For 5.9, Epic recommends Visual Studio 2026 (2022 version 17.14 is the minimum); JetBrains Rider is a common alternative. macOS and Linux are supported as editor hosts with their own toolchain requirements. Plan for well over 100 GB of fast SSD space for the engine, derived data cache, and project.

Engine versions are installed through the Epic Games Launcher, or built from source for studios that modify the engine.

## Rendering

UE5's renderer is built around a few cooperating systems. Nanite decides which triangles to draw; Virtual Shadow Maps and Lumen use Nanite's output for shadows and indirect light; MegaLights handles many shadowed local lights; and Temporal Super Resolution reconstructs a full-resolution image from a lower-resolution render.

```mermaid
flowchart LR
    G["Scene geometry<br/>(Nanite clusters +<br/>traditional meshes)"] --> N["Nanite culling and<br/>rasterization<br/>(visibility buffer)"]
    N --> B["Material evaluation<br/>(GBuffer / Substrate)"]
    N --> V["Virtual Shadow Maps"]
    B --> L["Lumen<br/>GI and reflections"]
    V --> D["Direct lighting<br/>(+ MegaLights)"]
    L --> C["Composite, translucency,<br/>post-processing"]
    D --> C
    C --> T["TSR / DLSS / FSR / XeSS<br/>upscale to output"]
```

### Nanite virtualized geometry

Nanite renders very dense meshes without hand-made level-of-detail (LOD) models. At import it splits a mesh into clusters of up to 128 triangles and builds a hierarchy in which groups of detailed clusters are replaced by simplified parent clusters. Each frame a GPU compute pass traverses this hierarchy, culls clusters that are off-screen or occluded, and selects detail so that the simplification error stays under about a pixel. Clusters are simplified in groups with their outer edge locked, so neighbours at different levels meet without cracks.

<figure class="fig">
<svg viewBox="0 0 720 256" role="img" aria-label="Five levels of clusters; the selected ones cover the whole mesh once, fine on the left and coarse on the right">
<defs><marker id="nn-a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path class="head" d="M0 0L8 4L0 8z"/></marker></defs>
<text x="8" y="51" class="t2">level 4</text>
<rect class="box" x="97.5" y="30" width="605" height="32" rx="3"/>
<text x="400" y="51" class="t2" text-anchor="middle">128 tris</text>
<text x="8" y="89" class="t2">level 3</text>
<rect class="box" x="97.5" y="68" width="301" height="32" rx="3"/>
<text x="248" y="89" class="t2" text-anchor="middle">128 tris</text>
<rect class="w1" x="401.5" y="68" width="301" height="32" rx="3"/>
<text x="552" y="89" class="th" text-anchor="middle">128 tris</text>
<text x="8" y="127" class="t2">level 2</text>
<rect class="box" x="97.5" y="106" width="149" height="32" rx="3"/>
<text x="172" y="127" class="t2" text-anchor="middle">128 tris</text>
<rect class="box" x="249.5" y="106" width="149" height="32" rx="3"/>
<text x="324" y="127" class="t2" text-anchor="middle">128 tris</text>
<rect class="box" x="401.5" y="106" width="149" height="32" rx="3"/>
<text x="476" y="127" class="t2" text-anchor="middle">128 tris</text>
<rect class="box" x="553.5" y="106" width="149" height="32" rx="3"/>
<text x="628" y="127" class="t2" text-anchor="middle">128 tris</text>
<text x="8" y="165" class="t2">level 1</text>
<rect class="box" x="97.5" y="144" width="73" height="32" rx="3"/>

<rect class="box" x="173.5" y="144" width="73" height="32" rx="3"/>

<rect class="w1" x="249.5" y="144" width="73" height="32" rx="3"/>
<text x="286" y="165" class="th" text-anchor="middle">128 tris</text>
<rect class="w1" x="325.5" y="144" width="73" height="32" rx="3"/>
<text x="362" y="165" class="th" text-anchor="middle">128 tris</text>
<rect class="box" x="401.5" y="144" width="73" height="32" rx="3"/>

<rect class="box" x="477.5" y="144" width="73" height="32" rx="3"/>

<rect class="box" x="553.5" y="144" width="73" height="32" rx="3"/>

<rect class="box" x="629.5" y="144" width="73" height="32" rx="3"/>

<text x="8" y="203" class="t2">level 0</text>
<rect class="w1" x="97.5" y="182" width="35" height="32" rx="3"/>
<text x="115" y="203" class="th" text-anchor="middle">128</text>
<rect class="w1" x="135.5" y="182" width="35" height="32" rx="3"/>
<text x="153" y="203" class="th" text-anchor="middle">128</text>
<rect class="w1" x="173.5" y="182" width="35" height="32" rx="3"/>
<text x="191" y="203" class="th" text-anchor="middle">128</text>
<rect class="w1" x="211.5" y="182" width="35" height="32" rx="3"/>
<text x="229" y="203" class="th" text-anchor="middle">128</text>
<rect class="box" x="249.5" y="182" width="35" height="32" rx="3"/>

<rect class="box" x="287.5" y="182" width="35" height="32" rx="3"/>

<rect class="box" x="325.5" y="182" width="35" height="32" rx="3"/>

<rect class="box" x="363.5" y="182" width="35" height="32" rx="3"/>

<rect class="box" x="401.5" y="182" width="35" height="32" rx="3"/>

<rect class="box" x="439.5" y="182" width="35" height="32" rx="3"/>

<rect class="box" x="477.5" y="182" width="35" height="32" rx="3"/>

<rect class="box" x="515.5" y="182" width="35" height="32" rx="3"/>

<rect class="box" x="553.5" y="182" width="35" height="32" rx="3"/>

<rect class="box" x="591.5" y="182" width="35" height="32" rx="3"/>

<rect class="box" x="629.5" y="182" width="35" height="32" rx="3"/>

<rect class="box" x="667.5" y="182" width="35" height="32" rx="3"/>

<text x="96" y="244" class="th">near the camera</text>
<text x="704" y="244" class="th" text-anchor="end">far away</text>
<path class="edge" d="M218 239H634" marker-end="url(#nn-a)"/>
<text x="96" y="20" class="t2">whole mesh in one cluster</text>
</svg>
<figcaption>A mesh of 16 clusters and its coarser versions, each box spanning the surface it covers. Nanite draws the tinted cut: every part of the surface exactly once, at the coarsest level whose error stays under about a pixel. Here that is 7 clusters (896 triangles) instead of 2,048. In the engine, clusters are grouped before each simplification, so the structure is a graph rather than this simple tree and group borders move from level to level.</figcaption>
</figure>

Small triangles are rasterized in a compute shader, which is faster than the hardware rasterizer for pixel-sized triangles; large ones go through the hardware path. Compressed geometry streams from disk on demand, so memory stays bounded.

The practical results:

- **Source-quality assets.** Photogrammetry scans, ZBrush sculpts, and CAD data can be used directly, without a manual LOD chain or baked normal maps for detail.
- **Cost tracks screen resolution, not triangle count.** Two versions of a statue with 1 million and 10 million triangles cost about the same when they cover the same pixels.
- **Instancing at scale.** Many instances of Nanite meshes are cheap, which suits kitbashed environments.

Nanite initially supported only rigid, opaque static meshes. Later releases added masked materials and World Position Offset (5.1), displacement through **Nanite Tessellation** (5.4, Experimental), skinned (skeletal) meshes, and dense foliage through **Nanite Foliage** (5.7, Experimental). Translucent materials still render through the traditional path. Nanite also expects a GPU with modern features; mobile platforms use traditional meshes.

### Lumen global illumination and reflections

Lumen computes diffuse indirect lighting (bounce light) and reflections every frame, so lighting responds immediately to moving objects, opening doors, and time-of-day changes without a lightmap bake.

- **Software ray tracing** traces against signed distance fields of the scene's meshes. It runs on any GPU that meets UE5's requirements, at lower precision.
- **Hardware ray tracing** traces against the triangle geometry using the GPU's ray-tracing units. It is more accurate, supports skinned meshes, and gives sharper reflections; since 5.6 it is efficient enough for 60 Hz targets on current consoles.
- A **surface cache** stores lighting on simplified cards around each mesh so that rays can look up lighting instead of re-evaluating materials.
- **Lumen Lite** (5.8, Beta) is a medium-quality mode based on irradiance fields with probe occlusion. Epic reports it as about twice as fast as Lumen's high-quality mode, and it is the default on current-generation handheld consoles.

Lumen's cost is significant. Projects targeting mobile or low-end PCs, or with fully static scenes, often still use baked lighting through **GPU Lightmass**.

### Shadows and many-light rendering

**Virtual Shadow Maps (VSM)** give each light a very large virtual shadow map (16,384 × 16,384 texels) divided into 128 × 128 pages of 128 texels each. A page is allocated and rendered only where a visible surface needs it. This replaces cascaded shadow maps, removing cascade transitions and giving consistent detail for Nanite geometry. VSMs cache pages between frames, so static geometry is not re-rendered every frame.

**MegaLights** (Experimental in 5.5, Beta in 5.7, Production-Ready in 5.8) makes the cost of shadowed local lights roughly independent of their number. Instead of evaluating every light at every pixel, it stochastically samples a small number of important lights per pixel, traces shadow rays for them, and denoises the result. This allows hundreds of shadow-casting point, spot, and textured area lights in a scene.

### Upscaling and anti-aliasing

**Temporal Super Resolution (TSR)** is Unreal's built-in temporal upscaler and the default anti-aliasing method. It renders at a lower internal resolution, reprojects previous frames using motion vectors, and reconstructs a full-resolution image. TSR runs on any supported GPU. Vendor upscalers and frame generation (NVIDIA DLSS, AMD FSR, Intel XeSS) are available as plugins. Temporal methods can soften fine detail and produce ghosting on fast motion; this is one of the most common criticisms of UE5 image quality and should be tuned per project.

### Materials

A **material** defines how a surface responds to light. Materials are authored as node graphs in the **Material Editor** and compiled to shaders for each platform and feature combination. Unreal uses a physically based rendering (PBR) model:

| Input | Controls | Typical source |
|-------|----------|----------------|
| Base Color | Albedo (surface color without lighting) | Color texture |
| Metallic | Metal (1) or dielectric (0) | Mask channel |
| Roughness | Microsurface roughness: 0 is a mirror, 1 is fully diffuse | Mask channel |
| Normal | Fine surface detail without extra geometry | Normal map |
| Emissive | Light emitted by the surface | Emissive texture |
| Ambient Occlusion | Small-scale occlusion in crevices | Mask channel |

Common practice is to pack single-channel masks (for example roughness, metallic, and ambient occlusion) into the channels of one texture, and to create a **parent material** with exposed parameters from which many **Material Instances** are derived. Instances change parameter values without creating new shaders, which keeps both iteration time and shader count down. Uncontrolled static switches and material permutations are a leading cause of long shader compile times and large shader caches.

**Substrate** (Experimental in 5.2, Beta in 5.5, Production-Ready in 5.7) replaces the fixed list of shading models (Default Lit, Clear Coat, Subsurface, and so on) with composable material layers called slabs. It can express surfaces the legacy models cannot, such as coated metal with thin-film iridescence or layered car paint, and 5.8 adds measured-material import (X-Rite AxF) and experimental toon shading. New projects should evaluate Substrate; existing projects can convert legacy materials automatically but should budget time to check cost and appearance.

### Lighting

Light types describe the shape of emission; **mobility** determines how the light is computed.

| Light | Emission | Typical use |
|-------|----------|-------------|
| Directional | Parallel rays from infinitely far away | Sun or moon; usually one per scene |
| Sky Light | Captured or HDRI environment | Ambient fill and sky contribution to GI |
| Point | All directions from a point | Bulbs, torches |
| Spot | A cone | Flashlights, stage lights |
| Rect | A rectangular area | Windows, screens, softboxes |

| Mobility | Behavior | Cost |
|----------|----------|------|
| Static | Fully baked into lightmaps; cannot change at runtime | Cheapest at runtime; needs a bake |
| Stationary | Indirect light baked; direct light and shadows dynamic | Medium |
| Movable | Fully dynamic; with Lumen, indirect light is dynamic too | Highest; the default workflow with Lumen |

With Lumen, the usual setup is a directional light, a sky light, and a Sky Atmosphere with volumetric clouds for exteriors, with local lights left movable.

## Editor and project structure

### The editor

The **Level Editor** is organized around four linked panels: selecting an actor in the viewport or Outliner shows its properties in the Details panel.

| Panel | Shows | Used to |
|-------|-------|---------|
| Viewport | The level in 3D | Navigate; place, transform, and preview actors; play in editor |
| Content Browser | Every asset in the project | Import, organize, and drag assets into the level |
| Outliner | The actors in the current level, hierarchically | Select, group, and filter actors; manage Data Layers |
| Details | Properties of the selected actor and its components | Edit transforms, components, and exposed variables |

Other editors open for specific asset types: the Blueprint Editor, Material Editor, Niagara editor, Animation and Control Rig editors, the Sequencer cinematic timeline, and the MetaSound editor. **Modeling Mode** provides in-editor polygon modeling, UV, and mesh-repair tools for blockouts and fixes that would otherwise need a round trip to a DCC tool.

### Project templates

New projects start from a template (First Person, Third Person, Top Down, Vehicle, Virtual Reality, or film, architecture, and automotive templates) as either a **Blueprint** or **C++** project. C++ can be added to a Blueprint project at any time, so the choice is not permanent. The target platform and quality preset set default scalability: the Maximum preset enables Lumen, Nanite, and Virtual Shadow Maps, and the Scalable preset targets lower-end hardware. **Lyra** is Epic's sample project demonstrating current practice for a full game (modular gameplay features, the Gameplay Ability System, Common UI, and Enhanced Input).

### Modules, plugins, and builds

A project consists of **modules** (units of C++ code with a `.Build.cs` file listing dependencies) and **plugins** (packages of modules and content that can be enabled per project). **Unreal Build Tool** compiles modules and **Unreal Header Tool** generates the reflection code for `UCLASS`, `UPROPERTY`, and `UFUNCTION` declarations. Assets are converted to platform formats by **cooking** and packaged into IoStore container files. The **Zen** storage server (production-ready as a shared derived-data cache since 5.5) and **Unreal Build Accelerator** speed up builds for teams, and **Incremental Cooking** (Beta) recooks only changed assets. **Horde** is Epic's continuous-integration and remote-execution system.

## The gameplay framework

### Actors and components

Everything placed in a level is an **Actor** (`AActor`). An actor's behavior and appearance come from **components** (`UActorComponent`, or `USceneComponent` when it has a transform): a Static Mesh Component renders geometry, a Capsule Component provides collision, a Camera Component provides a view, a Character Movement Component implements walking, swimming, and flying. Scene components form an attachment hierarchy under the actor's root component. Composition, rather than deep inheritance, is the main way behavior is reused.

All engine objects derive from `UObject`, which provides reflection, serialization, garbage collection, and Blueprint exposure. Objects are referenced through `TObjectPtr` or `UPROPERTY` members so that the garbage collector can see them.

### Framework classes

The engine defines a fixed set of classes that give each gameplay responsibility a home. Where each class exists matters in multiplayer:

<figure class="fig fig--wide">
<svg viewBox="0 0 720 346" role="img" aria-label="Matrix of gameplay framework classes against server and two clients, showing which machine holds an instance">
<text x="270" y="22" class="th" text-anchor="middle">Server</text>
<text x="450" y="22" class="th" text-anchor="middle">Client A</text>
<text x="630" y="22" class="th" text-anchor="middle">Client B</text>
<text x="8" y="50" class="th">GameMode</text>
<text x="8" y="66" class="t2">rules, spawning</text>
<rect class="w1" x="190" y="34" width="160" height="36" rx="5"/>
<text x="270" y="57" class="t2" text-anchor="middle">one</text>
<text x="450" y="57" class="t2" text-anchor="middle">does not exist</text>
<text x="630" y="57" class="t2" text-anchor="middle">does not exist</text>
<text x="8" y="94" class="th">GameState</text>
<text x="8" y="110" class="t2">score, clock</text>
<rect class="w1" x="190" y="78" width="160" height="36" rx="5"/>
<text x="270" y="101" class="t2" text-anchor="middle">one</text>
<rect class="w3" x="370" y="78" width="160" height="36" rx="5"/>
<text x="450" y="101" class="t2" text-anchor="middle">copy</text>
<rect class="w3" x="550" y="78" width="160" height="36" rx="5"/>
<text x="630" y="101" class="t2" text-anchor="middle">copy</text>
<text x="8" y="138" class="th">PlayerState</text>
<text x="8" y="154" class="t2">name, score, per player</text>
<rect class="w1" x="190" y="122" width="160" height="36" rx="5"/>
<text x="270" y="145" class="t2" text-anchor="middle">A and B</text>
<rect class="w3" x="370" y="122" width="160" height="36" rx="5"/>
<text x="450" y="145" class="t2" text-anchor="middle">A and B</text>
<rect class="w3" x="550" y="122" width="160" height="36" rx="5"/>
<text x="630" y="145" class="t2" text-anchor="middle">A and B</text>
<text x="8" y="182" class="th">Pawn / Character</text>
<text x="8" y="198" class="t2">the body</text>
<rect class="w1" x="190" y="166" width="160" height="36" rx="5"/>
<text x="270" y="189" class="t2" text-anchor="middle">all</text>
<rect class="w3" x="370" y="166" width="160" height="36" rx="5"/>
<text x="450" y="189" class="t2" text-anchor="middle">relevant ones</text>
<rect class="w3" x="550" y="166" width="160" height="36" rx="5"/>
<text x="630" y="189" class="t2" text-anchor="middle">relevant ones</text>
<text x="8" y="226" class="th">PlayerController</text>
<text x="8" y="242" class="t2">input, camera, owner RPCs</text>
<rect class="w1" x="190" y="210" width="160" height="36" rx="5"/>
<text x="270" y="233" class="t2" text-anchor="middle">A and B</text>
<rect class="w3" x="370" y="210" width="160" height="36" rx="5"/>
<text x="450" y="233" class="t2" text-anchor="middle">A only</text>
<rect class="w3" x="550" y="210" width="160" height="36" rx="5"/>
<text x="630" y="233" class="t2" text-anchor="middle">B only</text>
<text x="8" y="270" class="th">GameInstance</text>
<text x="8" y="286" class="t2">survives level loads</text>
<rect class="box" x="190" y="254" width="160" height="36" rx="5"/>
<text x="270" y="277" class="t2" text-anchor="middle">own</text>
<rect class="box" x="370" y="254" width="160" height="36" rx="5"/>
<text x="450" y="277" class="t2" text-anchor="middle">own</text>
<rect class="box" x="550" y="254" width="160" height="36" rx="5"/>
<text x="630" y="277" class="t2" text-anchor="middle">own</text>
<text x="8" y="314" class="th">Widgets, HUD</text>
<text x="8" y="330" class="t2">user interface</text>
<text x="270" y="321" class="t2" text-anchor="middle">does not exist</text>
<rect class="box" x="370" y="298" width="160" height="36" rx="5"/>
<text x="450" y="321" class="t2" text-anchor="middle">A only</text>
<rect class="box" x="550" y="298" width="160" height="36" rx="5"/>
<text x="630" y="321" class="t2" text-anchor="middle">B only</text>
</svg>
<figcaption>Where each framework object lives in a two-player dedicated-server game. The first column is authoritative, the green cells are replicated copies, and the plain cells are local to one machine. A common cause of “accessed none” errors in multiplayer Blueprints is asking for an object on a machine that never had it.</figcaption>
</figure>

The division follows one question: who needs to know? Rules live in the GameMode, which clients never see. Results that everyone needs (time left, team scores) go in the GameState, and per-player results in a PlayerState. The PlayerController is the player's will and survives death; the Pawn is a body it possesses and can lose. A **Character** is a Pawn with a capsule, a skeletal mesh and predicted movement.

**Subsystems** (`UGameInstanceSubsystem`, `UWorldSubsystem`, and so on) are the recommended place for global services such as save management, analytics, or quest tracking, instead of global variables or bloated GameInstance classes.

### Actor lifecycle

```mermaid
flowchart LR
    A["Spawn / level load"] --> B["Constructor<br/>(create default<br/>components)"]
    B --> C["OnConstruction<br/>(Construction Script)"]
    C --> D["PostInitializeComponents"]
    D --> E["BeginPlay"]
    E --> F["Tick<br/>(if enabled)"]
    F --> F
    F --> G["EndPlay<br/>(destroyed, level unloaded,<br/>or game ended)"]
    G --> H["Garbage collected"]
```

The constructor runs for the class default object as well as for each instance, so it should only set defaults and create components. Gameplay logic that touches other actors belongs in `BeginPlay`.

### Input

**Enhanced Input** is the input system in UE5; the legacy action and axis mappings are deprecated. Input Actions describe what the player can do (Jump, Move, Look), Input Mapping Contexts bind keys and controller buttons to those actions, and contexts can be added or removed at runtime (for example, a vehicle context while driving). Modifiers and triggers handle dead zones, axis swizzling, hold, tap, and chorded inputs. 

### Gameplay Ability System

The **Gameplay Ability System (GAS)** is a framework for abilities, attributes, and effects, used in Fortnite and Lyra. Abilities are replicated, predicted actions (a dash, a spell); attributes are numeric stats (health, stamina); gameplay effects modify attributes instantly, over time, or permanently; and gameplay tags label state (`State.Stunned`, `Ability.Cooldown.Dash`). GAS has a steep learning curve but provides client prediction and replication that would otherwise have to be written by hand.

## Scripting: Blueprints, C++, and Verse

### Choosing a language

| | Blueprints | C++ | Verse |
|---|-----------|-----|-------|
| Form | Visual node graphs | Native code compiled with the engine | Text language with functional-logic semantics |
| Where | All of Unreal Engine | All of Unreal Engine | Unreal Editor for Fortnite; planned for UE6 |
| Strengths | Fast iteration, accessible to designers, tight editor integration | Performance, full engine access, source control and code review, complex systems | Transactional semantics, concurrency primitives, designed for large shared codebases |
| Weaknesses | VM overhead per node; binary assets are hard to diff and merge; large graphs become unreadable | Slower iteration (compiles, restarts); steeper learning curve | Not available for standalone UE5 projects |

The standard architecture is **C++ for systems, Blueprints for content**: foundational classes, performance-critical code, and data structures are written in C++ and exposed through `UPROPERTY` and `UFUNCTION`, and designers subclass them in Blueprint to wire up specific behavior, tune values, and assign assets. **Blueprint Nativization**, which converted Blueprints to C++ at cook time in UE4, was removed in UE5; move hot paths to C++ by hand instead. **Live Coding** (Ctrl+Alt+F11) patches C++ changes into a running editor for fast iteration on function bodies, though changes to class layouts still need an editor restart.

### A C++ actor exposed to Blueprint

This pickup actor shows the usual pattern: components created in the constructor, properties and events exposed to the editor and Blueprints, and gameplay logic that runs only on the server.

```cpp
// Pickup.h
#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "Pickup.generated.h"

class USphereComponent;
class UStaticMeshComponent;

DECLARE_DYNAMIC_MULTICAST_DELEGATE_OneParam(FOnPickedUp, AActor*, Collector);

UCLASS()
class MYGAME_API APickup : public AActor
{
    GENERATED_BODY()

public:
    APickup();

    // Editable per instance in the Details panel, readable from Blueprints.
    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category = "Pickup")
    float Value = 10.f;

    // An event dispatcher that Blueprints can bind to.
    UPROPERTY(BlueprintAssignable, Category = "Pickup")
    FOnPickedUp OnPickedUp;

protected:
    virtual void BeginPlay() override;

    UPROPERTY(VisibleAnywhere, Category = "Components")
    TObjectPtr<USphereComponent> Trigger;

    UPROPERTY(VisibleAnywhere, Category = "Components")
    TObjectPtr<UStaticMeshComponent> Mesh;

    UFUNCTION()
    void HandleOverlap(UPrimitiveComponent* OverlappedComp, AActor* OtherActor,
                       UPrimitiveComponent* OtherComp, int32 OtherBodyIndex,
                       bool bFromSweep, const FHitResult& SweepResult);
};
```

```cpp
// Pickup.cpp
#include "Pickup.h"
#include "Components/SphereComponent.h"
#include "Components/StaticMeshComponent.h"

APickup::APickup()
{
    PrimaryActorTick.bCanEverTick = false;  // event-driven, so no per-frame cost
    bReplicates = true;

    Trigger = CreateDefaultSubobject<USphereComponent>(TEXT("Trigger"));
    Trigger->InitSphereRadius(64.f);
    RootComponent = Trigger;

    Mesh = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("Mesh"));
    Mesh->SetupAttachment(Trigger);
    Mesh->SetCollisionEnabled(ECollisionEnabled::NoCollision);
}

void APickup::BeginPlay()
{
    Super::BeginPlay();
    Trigger->OnComponentBeginOverlap.AddDynamic(this, &APickup::HandleOverlap);
}

void APickup::HandleOverlap(UPrimitiveComponent*, AActor* OtherActor,
                            UPrimitiveComponent*, int32, bool, const FHitResult&)
{
    if (!HasAuthority() || OtherActor == nullptr)
    {
        return;  // gameplay state changes only on the server
    }
    OnPickedUp.Broadcast(OtherActor);
    Destroy();  // destruction replicates to clients
}
```

A designer can then create a Blueprint subclass of `APickup`, assign a mesh, set `Value`, and bind `OnPickedUp` to award the item, without touching C++. The event fires only on the server, just before the actor is destroyed, so a sound or UI change that clients should notice needs replicated state (such as a score in `PlayerState`) or an RPC on an actor that survives, such as the collector.

### Blueprint types

| Type | Purpose |
|------|---------|
| Blueprint Class | A reusable actor or object type (character, weapon, door), usually subclassing a C++ class |
| Level Blueprint | Logic specific to one level (scripted events, triggers). Hard to reuse; prefer actors or level instances |
| Animation Blueprint | Per-character animation logic: state machines, blend spaces, IK |
| Widget Blueprint | User interface built with UMG (Unreal Motion Graphics) |
| Blueprint Interface | A set of function signatures that unrelated Blueprints can implement |
| Blueprint Function Library | Static utility functions callable from any Blueprint |
| Data-only Blueprint | A subclass that only overrides default values |

### Communication between objects

| Mechanism | Coupling | Use when |
|-----------|----------|----------|
| Direct reference and cast | Tight; casting loads the target class | The relationship is fixed (a weapon talking to its owning character) |
| Blueprint Interface | Loose | Many unrelated classes respond to the same message ("Interact", "TakeDamage") |
| Event Dispatcher (multicast delegate) | Loose, one-to-many | Listeners subscribe to an event (a door opened, health changed) |
| Subsystem | Global service | Game-wide managers accessed from anywhere |
| Gameplay Tags and Gameplay Messages | Very loose | Large projects where systems should not know about each other |

A common performance and memory mistake is casting to large Blueprint classes everywhere: each cast creates a hard reference, so loading one asset loads everything it references. Interfaces, soft object references (`TSoftObjectPtr`), and C++ base classes break these chains.

### Blueprint practice

- **Avoid Tick where possible.** Use events, timers, and dispatchers; if a Blueprint must tick, lower its tick interval.
- **Keep graphs small.** Collapse logic into functions and macros; move loops over large arrays and heavy math into C++.
- **Use data assets and tables for content.** Data Tables (imported from CSV or JSON), Primary Data Assets, and Curve Tables keep tunable values out of graphs.
- **Debug with the built-in tools.** Breakpoints and step-through in the Blueprint debugger, watch values, Print String, the **Visual Logger** (records gameplay state for scrubbing afterwards), and the **Gameplay Debugger** (an in-game overlay of AI and ability state).
- **Plan for source control.** Blueprints are binary assets that cannot be merged; use Perforce or Git LFS with file locking, and use the editor's Blueprint diff tool to review changes.

### Verse and the Scene Graph

**Verse** is Epic's programming language, created with Unreal Editor for Fortnite (UEFN) and first shipped there in March 2023. It is a statically typed functional-logic language with built-in concurrency and transactional semantics (failure rolls back effects). Its design team includes Simon Peyton Jones and Lennart Augustsson. The **Scene Graph** is a new entity-and-component model developed alongside it in UEFN. Verse is not available in standalone UE5; Epic has said that Verse and the Scene Graph will eventually replace Blueprints and Actors in Unreal Engine 6, with Blueprints and Actors retained in early UE6 versions.

## World building

### World Partition

**World Partition** replaces UE4's manual sublevel streaming with a single persistent world divided into a grid. At runtime the engine loads cells near streaming sources (usually the player) and unloads distant ones.

<figure class="fig">
<svg viewBox="0 0 720 326" role="img" aria-label="Grid of cells with those touching a circle around the player loaded">
<rect class="box" x="12" y="12" width="58" height="58"/>
<rect class="box" x="70" y="12" width="58" height="58"/>
<rect class="box" x="128" y="12" width="58" height="58"/>
<rect class="w1" x="186" y="12" width="58" height="58"/>
<rect class="w1" x="244" y="12" width="58" height="58"/>
<rect class="w1" x="302" y="12" width="58" height="58"/>
<rect class="box" x="360" y="12" width="58" height="58"/>
<rect class="box" x="418" y="12" width="58" height="58"/>
<rect class="box" x="476" y="12" width="58" height="58"/>
<rect class="box" x="534" y="12" width="58" height="58"/>
<rect class="box" x="592" y="12" width="58" height="58"/>
<rect class="box" x="650" y="12" width="58" height="58"/>
<rect class="box" x="12" y="70" width="58" height="58"/>
<rect class="box" x="70" y="70" width="58" height="58"/>
<rect class="w1" x="128" y="70" width="58" height="58"/>
<rect class="w1" x="186" y="70" width="58" height="58"/>
<rect class="w1" x="244" y="70" width="58" height="58"/>
<rect class="w1" x="302" y="70" width="58" height="58"/>
<rect class="w1" x="360" y="70" width="58" height="58"/>
<rect class="box" x="418" y="70" width="58" height="58"/>
<rect class="box" x="476" y="70" width="58" height="58"/>
<rect class="box" x="534" y="70" width="58" height="58"/>
<rect class="box" x="592" y="70" width="58" height="58"/>
<rect class="box" x="650" y="70" width="58" height="58"/>
<rect class="box" x="12" y="128" width="58" height="58"/>
<rect class="box" x="70" y="128" width="58" height="58"/>
<rect class="w1" x="128" y="128" width="58" height="58"/>
<rect class="w1" x="186" y="128" width="58" height="58"/>
<rect class="w1" x="244" y="128" width="58" height="58"/>
<rect class="w1" x="302" y="128" width="58" height="58"/>
<rect class="w1" x="360" y="128" width="58" height="58"/>
<rect class="box" x="418" y="128" width="58" height="58"/>
<rect class="box" x="476" y="128" width="58" height="58"/>
<rect class="box" x="534" y="128" width="58" height="58"/>
<rect class="box" x="592" y="128" width="58" height="58"/>
<rect class="box" x="650" y="128" width="58" height="58"/>
<rect class="box" x="12" y="186" width="58" height="58"/>
<rect class="box" x="70" y="186" width="58" height="58"/>
<rect class="w1" x="128" y="186" width="58" height="58"/>
<rect class="w1" x="186" y="186" width="58" height="58"/>
<rect class="w1" x="244" y="186" width="58" height="58"/>
<rect class="w1" x="302" y="186" width="58" height="58"/>
<rect class="w1" x="360" y="186" width="58" height="58"/>
<rect class="box" x="418" y="186" width="58" height="58"/>
<rect class="box" x="476" y="186" width="58" height="58"/>
<rect class="box" x="534" y="186" width="58" height="58"/>
<rect class="box" x="592" y="186" width="58" height="58"/>
<rect class="box" x="650" y="186" width="58" height="58"/>
<rect class="box" x="12" y="244" width="58" height="58"/>
<rect class="box" x="70" y="244" width="58" height="58"/>
<rect class="w1" x="128" y="244" width="58" height="58"/>
<rect class="w1" x="186" y="244" width="58" height="58"/>
<rect class="w1" x="244" y="244" width="58" height="58"/>
<rect class="w1" x="302" y="244" width="58" height="58"/>
<rect class="box" x="360" y="244" width="58" height="58"/>
<rect class="box" x="418" y="244" width="58" height="58"/>
<rect class="box" x="476" y="244" width="58" height="58"/>
<rect class="box" x="534" y="244" width="58" height="58"/>
<rect class="box" x="592" y="244" width="58" height="58"/>
<rect class="box" x="650" y="244" width="58" height="58"/>
<circle class="s2" cx="264.3" cy="162.8" r="116"/>
<circle class="f2" cx="264.3" cy="162.8" r="7"/>
<text x="276.3" y="167.8" class="th">player</text>
<text x="568.8" y="104.8" class="th" text-anchor="middle">HLOD proxies only</text>
<text x="220.3" y="100.8" class="th">loaded: full actors</text>
<text x="568.8" y="220.8" class="t2" text-anchor="middle">one cell = 128 m</text>
<text x="12" y="322" class="t2">range 256 m</text>
</svg>
<figcaption>A runtime grid with 128 m cells and a 256 m loading range (example settings), to scale. Cells that touch the circle around the player are loaded: 22 of 60 here. Smaller cells waste less memory at the rim but stream more often.</figcaption>
</figure>

- **One File Per Actor (OFPA)** saves each actor in its own file, so several people can edit the same area and source control conflicts are per actor, not per level.
- **Data Layers** group actors that can be loaded or unloaded together, in the editor or at runtime (for example, a quest-dependent version of a village).
- **Hierarchical LODs (HLODs)** are generated proxy meshes that stand in for unloaded cells at a distance, so the horizon never goes empty.
- **Level Instances** and **Packed Level Actors** let a group of actors be authored once and placed many times.

Large open worlds must also manage **traversal stutter**, frame-time spikes caused by loading and initializing actors as the player moves; see [Performance and profiling](#performance-and-profiling).

### Landscape and terrain

The **Landscape** system provides heightmap terrain with non-destructive edit layers, sculpting and painting tools, landscape splines for roads and rivers, and runtime virtual texturing to blend terrain materials efficiently. The **Water** plugin adds oceans, lakes, and rivers that shape the landscape and interact with buoyancy. **Mesh Terrain** (5.8, Experimental) is a next-generation mesh-based terrain system intended to support overhangs, caves, and other shapes a heightmap cannot represent.

### Procedural Content Generation (PCG)

The **PCG framework** (Experimental in 5.2, Production-Ready in 5.7) generates content from rule graphs rather than manual placement. A typical scattering graph samples points on a surface, filters them by density, slope, height, or distance to splines, randomizes transforms, and spawns meshes or actors at the surviving points:

```mermaid
flowchart LR
    S["Surface Sampler<br/>(points on landscape)"] --> F["Filters<br/>density, slope,<br/>exclusion splines"]
    F --> T["Transform Points<br/>random scale,<br/>rotation, offset"]
    T --> M["Static Mesh Spawner<br/>(instanced meshes)"]
```

Graphs can be regenerated in the editor when their inputs change or executed at runtime around the player (**PCG runtime generation**), and can use GPU execution for large point counts. Graphs are reusable across levels, and subgraphs package common steps. UE 5.8 adds non-destructive manual edits on top of generated results. The **Procedural Vegetation Editor** (Experimental) generates tree and plant meshes, including Nanite foliage, inside the engine.

## Animation and characters

Character animation flows through a chain of assets:

```mermaid
flowchart LR
    Skel["Skeleton<br/>(bone hierarchy)"] --> Mesh["Skeletal Mesh"]
    Anims["Animation Sequences,<br/>Montages, Blend Spaces"] --> ABP["Animation Blueprint<br/>(state machines,<br/>motion matching, IK)"]
    Mesh --> ABP
    CR["Control Rig<br/>(procedural rigging)"] --> ABP
    ABP --> Pose["Final pose<br/>each frame"]
    PA["Physics Asset"] --> Pose
```

| Asset or system | Role |
|-----------------|------|
| Skeleton and Skeletal Mesh | The bone hierarchy and the mesh skinned to it |
| Animation Sequence | A single clip (idle, run, jump) |
| Animation Montage | A clip with sections and notifies, triggered from gameplay (attacks, reloads) |
| Blend Space | Blends clips over one or two parameters, such as speed and direction |
| Animation Blueprint | Runtime logic that selects and blends animations each frame |
| Control Rig | Node-based rigging and procedural animation in engine; also used to animate in Sequencer |
| IK Rig and IK Retargeter | Retarget animations between skeletons with different proportions |
| Physics Asset | Collision bodies per bone for ragdolls and physical reactions |

**Motion Matching** (introduced in 5.4) replaces much of a hand-built state machine with a search: each frame it finds the pose in an animation database whose pose and future trajectory best match the character's current state and desired movement, producing natural transitions without authoring every blend. **Choosers** (Production-Ready in 5.5) select assets from tables of conditions. Animators can also keyframe directly in the editor using Control Rig and Sequencer's animation mode, reducing round trips to external DCC tools.

**MetaHuman** creates realistic digital humans with facial rigs. Since 5.6, **MetaHuman Creator** runs inside the editor, and **MetaHuman Animator** captures facial performance from video, including from a single camera. **Mutable** (Production-Ready in 5.8) generates customizable skeletal meshes, materials, and textures at runtime for character creators.

## Visual effects: Niagara

**Niagara** is Unreal's particle and simulation system; it replaced the older Cascade system.

| Concept | Role |
|---------|------|
| System | A complete effect placed in the world (an explosion) |
| Emitter | One particle source within a system (debris, smoke, sparks) |
| Module | A stackable script on an emitter (spawn rate, initial velocity, gravity, color over life, collision) |
| Parameter | A value passed in from gameplay or between emitters |

Emitters can simulate on the CPU or GPU; GPU simulation handles millions of particles. Effects can sample scene depth, collide with geometry, read skeletal meshes, and receive events from gameplay through **Niagara Data Channels**. **Niagara Fluids** provides grid-based 2D and 3D fluid simulation for smoke, fire, and water effects.

## Audio: MetaSounds

The general theory of game audio (buses, attenuation, occlusion, the listener model, adaptive music) is covered in [Audio Design](../gamedev/audio-design.html). In Unreal, that theory is implemented through **Sound Waves** (imported audio), **Sound Cues** (legacy node graphs for simple randomization and mixing), and **MetaSounds**.

**MetaSounds** are node-based digital signal processing graphs that run on the audio render thread with sample-accurate timing. A MetaSound can synthesize sound (oscillators, filters, envelopes) and manipulate samples, driven by parameters set from Blueprint or C++:

- An engine sound whose pitch and timbre follow RPM continuously, instead of crossfading recorded loops.
- Footsteps and weapon sounds that vary procedurally from a few samples, reducing the memory budget.
- Presets that inherit a MetaSound graph and override only exposed parameters, in the same way as Material Instances.

MetaSounds are the recommended choice for new audio work; Sound Cues remain adequate for basic playback. Related systems include **Quartz** (a sample-accurate musical clock for quantizing gameplay events to the beat), **Audio Modulation** (control buses for mixing and ducking), **Submixes** for bus routing and effects, and **Audio Insights** (Production-Ready in 5.8) for profiling and debugging audio.

Sounds are placed in the world through an **Audio Component** on an actor, with an **Attenuation** asset defining distance falloff, spatialization (including HRTF binaural plugins), occlusion, and reverb sends.

## Physics: Chaos

**Chaos** is Unreal's physics engine and has been the default since UE 5.0, replacing NVIDIA PhysX.

| Feature | Description |
|---------|-------------|
| Rigid bodies and collision | Core simulation for physics-driven actors and ragdolls |
| Chaos Destruction | Geometry Collections pre-fractured into hierarchical pieces that break under strain, with caching for cinematic destruction |
| Chaos Vehicles | Wheeled vehicle simulation with suspension, tire, and drivetrain models; 5.8 adds a Modular Vehicle system built from components |
| Chaos Cloth | Cloth simulation for characters; Production-Ready in 5.8, with the Panel Cloth editor for authoring garments |
| Chaos Flesh | Finite-element simulation of soft tissue deformation |
| Physics Control | Physically driven animation that blends simulation with animated targets |
| Networked physics | Replication modes for physics objects, including predictive interpolation and resimulation |

## Networking and multiplayer

Unreal uses an **authoritative server** model. The server owns the game state, and **replication** sends changes to clients.

- **Actor replication** sends actors and their replicated properties (`UPROPERTY(Replicated)` or `ReplicatedUsing` to trigger a callback on change) to clients for which the actor is relevant.
- **Remote procedure calls** (`UFUNCTION(Server)`, `Client`, `NetMulticast`) send function calls across the network, reliably or unreliably.
- **Ownership and roles** (`HasAuthority()`, local role and remote role) determine which machine may run which logic.
- **Relevancy and priority** limit what each client receives, and **dormancy** stops checking actors that rarely change.
- **Character Movement Component** and the newer **Mover** plugin provide client-side movement prediction with server correction.

**Iris** is the newer replication system, designed for higher player and object counts with less CPU cost per connection. The 5.8 release notes call it production-ready, while the 5.9 manual still marks it Experimental. It is opt-in: the older system remains the default. The engine-agnostic techniques behind all of this (prediction, reconciliation, lag compensation, interest management) are covered in [Multiplayer Networking](../gamedev/multiplayer-networking.html).

## Performance and profiling

UE5 games are frequently criticized for two kinds of hitching: **shader compilation stutter** (a pipeline state object is compiled the first time a material and mesh combination is drawn) and **traversal stutter** (actors are loaded and initialized as the player moves through a streamed world). Both are addressable but need deliberate work.

| Tool or technique | Purpose |
|-------------------|---------|
| `stat unit`, `stat fps`, `stat gpu` | Quick on-screen frame, game thread, render thread, and GPU timings |
| Unreal Insights | Timeline profiler for CPU, GPU, memory, loading, and networking; the main profiling tool |
| GPU Visualizer (`ProfileGPU`) and RenderDoc or PIX | Per-pass GPU cost and draw inspection |
| Nanite, Lumen, and VSM visualization modes | Show overdraw, cluster counts, cache misses, and shadow page use |
| PSO precaching and bundled PSO caches | Compile shader pipelines ahead of first use to reduce stutter |
| Scalability settings and device profiles | Quality tiers per platform and user setting |
| Significance Manager, tick intervals, and object pooling | Reduce game-thread cost for many actors |
| Mass Entity | Data-oriented framework for simulating thousands of agents (crowds, traffic) |
| Size Map and Reference Viewer | Find hard references that inflate memory and load times |

Profile on target hardware in packaged (Test or Shipping) builds; editor timings are not representative. General techniques are covered in [Performance Optimization](../optimization/) and [GPU Optimization](../optimization/gpu-optimization.html).

## Platforms and industries

Unreal targets Windows, macOS, Linux, iOS, Android, PlayStation 5, Xbox Series X|S, Nintendo platforms, and XR headsets through OpenXR. Experimental browser builds arrived in 5.9, for Blueprint-only projects and without Nanite, Virtual Shadow Maps or hardware ray tracing. Mobile and standalone VR typically use the forward renderer without Nanite and Lumen; the **Mobile Forward** renderer is being brought to feature parity with the desktop forward renderer for PC VR.

| Industry | Unreal features used |
|----------|---------------------|
| Film and television | In-camera VFX on LED volumes with nDisplay, Live Link camera tracking, Sequencer, Movie Render Graph (Production-Ready in 5.8), Path Tracer (Production-Ready in 5.5), USD interchange |
| Architecture and design | Datasmith and Interchange import from CAD and BIM tools, Twinmotion, path-traced stills, VR reviews |
| Automotive | Real-time configurators with hardware ray tracing, HMI prototyping, driving simulation |
| Simulation and training | Geospatial data through Cesium, Pixel Streaming for browser delivery, Learning Agents for reinforcement-learning-based AI |

### AI tooling in the editor

The experimental **Unreal MCP** plugin (5.8, much extended in 5.9) is a Model Context Protocol server through which AI agents can inspect a project, build levels and profile performance. **Unreal Canvas** (5.9, Experimental) is a shared workspace for generating images and meshes. The **Neural Network Engine (NNE)** runs trained models (for example, ML deformers for muscle and cloth deformation) at runtime, and **Learning Agents** trains game agents with reinforcement and imitation learning.

## Unreal Engine 6

Epic revealed **Unreal Engine 6** in May 2026 with *Rocket League* as its first title. Details from State of Unreal in June 2026:

- UE6 merges Unreal Engine and Unreal Editor for Fortnite into one toolchain.
- **Verse** and the **Scene Graph** are intended to eventually replace Blueprints and Actors; early UE6 versions retain both.
- Early access is targeted for the end of 2027, with a full release 12 to 18 months later.

UE5 remains the engine for projects shipping before then. Designing gameplay around components, data assets, and clean C++ interfaces, rather than large monolithic Blueprints, is the most practical way to prepare a UE5 codebase for the transition.

## Resources

- [Unreal Engine documentation](https://dev.epicgames.com/documentation/en-us/unreal-engine): reference, release notes, and feature status lists for each version
- [Epic Developer Community](https://dev.epicgames.com/community/): tutorials, courses, and learning paths
- [Unreal Engine public roadmap](https://portal.productboard.com/epicgames/): planned and in-progress features
- *Nanite: A Deep Dive* (Brian Karis, SIGGRAPH 2021 Advances in Real-Time Rendering course): the design of Nanite in detail

## See also

- [Game Development](../gamedev/): the loop, state machines and ECS without the Unreal vocabulary
- [Multiplayer Networking](../gamedev/multiplayer-networking.html): the prediction and rewind behind Character Movement
- [3D Rendering](../graphics/3d-rendering.html): the theory behind Nanite, Lumen and shadow maps
- [Shader Programming](../graphics/shaders.html): what a material graph compiles to
- [GPU Optimization](../optimization/gpu-optimization.html): reading a GPU profile
