---
layout: docs
title: VR & AR Development
description: "How headsets and phone AR work: the frame pipeline, stereo and foveated rendering, OpenXR and WebXR, tracking, comfort and spatial UI."
permalink: /docs/vr-ar/
---

**Extended reality (XR)** covers virtual reality (VR), which replaces the user's view of the world, and augmented or mixed reality (AR/MR), which adds synthetic content to it. What sets XR apart from other real-time graphics is that the display is attached to the head. An error that would be a dropped frame on a monitor becomes the world moving when it should not, and the inner ear notices. Device facts on this page are as of December 2026.

Four constraints shape almost every XR design decision:

| Constraint | Why it matters |
|------------|----------------|
| **Latency is comfort** | Motion-to-photon latency above roughly 20 ms, or a dropped frame, is perceived as the world "swimming" and is a leading cause of simulator sickness. |
| **Every frame is rendered twice** | Two eyes at 72–120 Hz and 2K to 4K per eye. Multiview, foveation and reprojection exist to claw back that cost. |
| **Input is spatial** | Hands, tracked controllers, eyes and voice replace mouse and keyboard; UI lives at a depth and angle, not at pixel coordinates. |
| **AR must understand the room** | Tracking, plane and mesh detection, occlusion, anchors and light estimation make virtual objects appear physically present. |

**Prerequisites.** 3D math (vectors, quaternions, homogeneous transforms), a game engine ([Game Development Hub](../gamedev/)), the rendering pipeline ([3D Graphics & Rendering](../graphics/3d-rendering.html)) and profiling ([Performance Optimization](../optimization/)). For phone AR add Swift (ARKit) or Kotlin (ARCore).

## The XR Landscape

### The reality–virtuality continuum

Milgram and Kishino (1994) described a continuum from the unmodified physical world to a fully synthetic one. Modern devices blur the categories: a passthrough headset such as Quest 3 or Vision Pro spans the whole range in software.

```mermaid
flowchart LR
    R["Real environment<br/>no synthetic content"] --> AR["Augmented reality<br/>overlays registered to the world<br/><i>phone AR, smart glasses</i>"]
    AR --> MR["Mixed reality<br/>virtual content occluded by and<br/>interacting with real geometry<br/><i>Quest 3, Vision Pro, Galaxy XR</i>"]
    MR --> V["Virtual reality<br/>fully synthetic view<br/><i>PC VR, PSVR2, Steam Frame</i>"]
```

Moving right, the system renders more and relies less on the real world: the engineering problem shifts from *world understanding* (AR) toward *rendering throughput and comfort* (VR).

### Headsets (late 2026)

| Device | Released | Platform / OS | Per-eye resolution | Refresh | Eye tracking | Notes |
|--------|----------|---------------|--------------------|---------|--------------|-------|
| Meta Quest 3 | Oct 2023 | Meta Horizon OS (Android-based) | 2064 × 2208 | 72–120 Hz | No | Pancake lenses, colour passthrough, depth sensor; the reference standalone MR device |
| Meta Quest 3S | Sep 2024 | Meta Horizon OS | 1832 × 1920 | 72–120 Hz | No | Budget model with Fresnel lenses, same XR2 Gen 2 chip as Quest 3 |
| Apple Vision Pro (M5) | Oct 2025 | visionOS | ~3660 × 3200 (micro-OLED) | up to 120 Hz | Yes | M5 refresh of the 2024 M2 model (which topped out at 100 Hz); eyes-and-pinch input |
| Samsung Galaxy XR | Oct 2025 | Android XR | 3552 × 3840 (micro-OLED) | 60–90 Hz | Yes | First Android XR headset; Snapdragon XR2+ Gen 2 |
| Valve Steam Frame | Sep 2026 | SteamOS (Arm) | 2160 × 2160 LCD | 72–144 Hz (144 experimental) | Yes | Standalone and PC streaming; monochrome passthrough; *foveated streaming* spends encoder bitrate where the user looks |
| PlayStation VR2 | Feb 2023 | PS5 (PC via adapter) | 2000 × 2040 OLED | 90/120 Hz | Yes | Eye-tracked foveated rendering in shipping titles |

Specifications change with firmware; treat the table as orientation, not a procurement sheet. Announced for spring 2027 is **Meta VR Glasses**, a headset of about 100 g that moves the processor and battery into a pocket puck. Older devices still common in the field include Quest 2 and Quest Pro (both discontinued), Valve Index and HTC Vive-family PC headsets.

### AR glasses and phones

| Category | Examples | Development surface |
|----------|----------|---------------------|
| Phone / tablet AR | iPhone and iPad (ARKit), Android (ARCore) | ARKit + RealityKit, ARCore, Unity AR Foundation, WebXR (Android Chrome) |
| Optical see-through MR | Xreal Aura (Oct 2026, Android XR, tethered to a puck, 70° field of view), Magic Leap 2, HoloLens 2 | Android XR SDK or OpenXR. Microsoft ended HoloLens 2 production in 2024 and supports it only through 2027, so it is a maintenance target |
| Display smart glasses | Meta Ray-Ban Display (2025, monocular HUD with an EMG "Neural Band" wristband) | Mobile and web apps for the display, in developer preview since May 2026; glanceable UI and an AI assistant |
| Camera/audio glasses | Ray-Ban Meta, Oakley Meta | No display; camera and assistant integrations |

## The XR Frame Pipeline

The core engineering loop of any headset is: predict where the head (and eyes, and hands) will be when photons leave the display, render for that pose, then correct the image at the last moment for whatever the prediction got wrong.

```mermaid
sequenceDiagram
    participant S as Sensors (IMU + cameras)
    participant R as XR runtime / compositor
    participant A as Application
    participant G as GPU
    participant D as Display
    A->>R: xrWaitFrame (throttle to display rate)
    R-->>A: predicted display time
    A->>R: xrLocateViews(predicted time)
    R-->>A: predicted eye poses + FOV
    A->>G: record and submit stereo frame
    A->>R: xrEndFrame (layers: projection, quad, ...)
    S->>R: latest head pose (~1 ms before scan-out)
    R->>G: reproject / timewarp to latest pose, lens distortion
    G->>D: scan-out
```

<figure class="fig fig--wide">
<svg viewBox="0 0 720 305" role="img" aria-label="Timeline of CPU, GPU, compositor and display work for successive frames at 90 hertz">
  <defs><marker id="xr-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <path class="grid" d="M110.0 34.0L110.0 262.0"/>
  <text class="t2" x="110" y="26" text-anchor="middle">0.0 ms</text>
  <path class="grid" d="M272.2 34.0L272.2 262.0"/>
  <text class="t2" x="272" y="26" text-anchor="middle">11.1 ms</text>
  <path class="grid" d="M434.4 34.0L434.4 262.0"/>
  <text class="t2" x="434" y="26" text-anchor="middle">22.2 ms</text>
  <path class="grid" d="M596.7 34.0L596.7 262.0"/>
  <text class="t2" x="597" y="26" text-anchor="middle">33.3 ms</text>
  <text class="th" x="98" y="71" text-anchor="end">CPU</text>
  <text class="th" x="98" y="119" text-anchor="end">GPU</text>
  <text class="th" x="98" y="167" text-anchor="end">Compositor</text>
  <text class="th" x="98" y="215" text-anchor="end">Display</text>
  <rect class="hot" x="110.0" y="50" width="131.4" height="32" rx="3"/>
  <text x="176" y="71" text-anchor="middle">simulate, record N</text>
  <rect class="w2" x="272.2" y="50" width="131.4" height="32" rx="3"/>
  <text x="338" y="71" text-anchor="middle">frame N + 1</text>
  <rect class="w1" x="434.4" y="50" width="131.4" height="32" rx="3"/>
  <text x="500" y="71" text-anchor="middle">frame N + 2</text>
  <rect class="hot" x="244.3" y="98" width="137.2" height="32" rx="3"/>
  <text x="313" y="119" text-anchor="middle">render N, both eyes</text>
  <rect class="w2" x="406.5" y="98" width="137.2" height="32" rx="3"/>
  <text x="475" y="119" text-anchor="middle">render N + 1</text>
  <rect class="w1" x="219.7" y="146" width="43.8" height="32" rx="3"/>
  <text x="242" y="167" text-anchor="middle">warp</text>
  <rect class="w1" x="381.9" y="146" width="43.8" height="32" rx="3"/>
  <text x="404" y="167" text-anchor="middle">warp</text>
  <rect class="hot" x="544.1" y="146" width="43.8" height="32" rx="3"/>
  <text x="566" y="167" text-anchor="middle">warp N</text>
  <rect class="w1" x="272.2" y="194" width="156.4" height="32" rx="3"/>
  <text x="350" y="215" text-anchor="middle">frame N − 2</text>
  <rect class="w1" x="434.4" y="194" width="156.4" height="32" rx="3"/>
  <text x="513" y="215" text-anchor="middle"></text>
  <text x="487" y="215" text-anchor="middle">frame N − 1</text>
  <rect class="hot" x="596.7" y="194" width="119.3" height="32" rx="3"/>
  <text x="656" y="215" text-anchor="middle">frame N</text>
  <path class="edge" d="M110.0 250H595.7" marker-end="url(#xr-a)"/>
  <text class="t2" x="285" y="268" text-anchor="middle">pose predicted at the start: 33 ms ahead</text>
  <path class="sa" d="M544.1 178V290H595.7" marker-end="url(#xr-a)"/>
  <text class="t2" x="536" y="295" text-anchor="end">pose re-read by the compositor: 3.6 ms ahead</text>
</svg>
<figcaption>An illustrative pipeline at 90 Hz, to scale. Frame N (highlighted) starts from a head pose predicted three refresh intervals ahead. Just before scan-out the compositor reads a fresh pose and warps the finished image to match it, so only the last few milliseconds of rotation go uncorrected.</figcaption>
</figure>

The numbers show why both steps are needed. A casual head turn reaches 100°/s, which is 2° in 20 ms. On a display with 25 pixels per degree, a frame drawn for a pose 20 ms old is 50 pixels out of place. Prediction removes most of that error and the final warp removes most of the rest.

Key terms:

- **Motion-to-photon latency**: time from a head movement to light reflecting it. Pose prediction makes the *effective* latency far lower than the raw pipeline depth; the target is imperceptible (about 20 ms or less).
- **Pose prediction**: the runtime extrapolates head motion to the predicted display time it hands the app. Always render with the pose from that call, never a pose you sampled yourself.
- **Late latching**: some runtimes (Meta Quest) patch the pose into GPU constant buffers after the CPU has recorded commands, shaving a frame of latency.
- **Compositor**: the runtime process that owns the display. Apps submit *layers*; the compositor applies lens distortion and chromatic-aberration correction, reprojection, and draws system UI.
- **Compositor layers**: text and UI submitted as separate quad or cylinder layers are sampled once at display resolution by the compositor, so they stay sharper than the same content rendered into the eye buffer.

### Frame budgets

$$
t_{\text{frame}} = \frac{1000\ \text{ms}}{f_{\text{refresh}}}
$$

| Refresh rate | Budget per frame | Typical use |
|--------------|------------------|-------------|
| 72 Hz | 13.9 ms | Quest default for heavy content |
| 90 Hz | 11.1 ms | PC VR baseline, Vision Pro, Galaxy XR |
| 120 Hz | 8.3 ms | Quest 3, PSVR2, Vision Pro (M5) |
| 144 Hz | 6.9 ms | Steam Frame, high-end PC VR |

CPU and GPU work are pipelined (the GPU renders frame *N* while the CPU simulates *N + 1*), so each must fit the budget independently rather than summed. On standalone hardware leave headroom: thermal throttling and the compositor itself consume part of the GPU.

### Reprojection and frame synthesis

When an app misses its deadline the runtime shows a corrected old frame rather than a stutter. The techniques differ in what they can correct:

| Technique | Corrects | Inputs | Where |
|-----------|----------|--------|-------|
| Rotational timewarp (ATW) | Head rotation only | Last frame + new orientation | Every runtime, every frame |
| Positional timewarp | Head rotation and translation | Last frame + depth buffer | Runtimes that receive depth (submit it) |
| Asynchronous SpaceWarp (ASW, PC) | Motion of objects and head | Frame history; motion estimated by the runtime | Meta PC runtime, SteamVR *Motion Smoothing* |
| Application SpaceWarp (AppSW) | Motion of objects and head | App-supplied motion vectors and depth | Meta Quest; app deliberately renders at half rate (for example 36 → 72 Hz) |

All frame synthesis produces artifacts in disoccluded regions (content revealed behind moving objects), on transparent surfaces and on fast-moving thin geometry. Treat it as a safety net or a deliberate budget tool, not a substitute for hitting frame rate.

## Rendering for XR

### Stereo rendering

Each eye needs its own view and projection matrix; the naive approach draws the scene twice.

| Technique | How it works | Cost relative to multi-pass |
|-----------|--------------|-----------------------------|
| Multi-pass | Full scene submitted once per eye | Baseline; doubles CPU draw-call cost |
| Single-pass instanced | One draw call with instance count doubled; the vertex shader selects the eye and render-target array slice | Roughly halves CPU submission cost |
| Multiview (`OVR_multiview`, `VK_KHR_multiview`, Metal vertex amplification) | Driver broadcasts one draw to two array layers; shader reads a view index | Same CPU saving, preferred on mobile/tile GPUs |
| Legacy single-pass (double-wide) | Both eyes side by side in one wide target, often via geometry shader | Superseded; avoid |

Engines expose this as a setting (Unity *Render Mode: Single Pass Instanced / Multiview*, Unreal *Instanced Stereo* / *Mobile Multi-View*). The GPU still shades both eyes' pixels, which is why pixel-side techniques matter more.

### Foveated rendering

The eye resolves fine detail only in the central ~2° of the fovea; acuity falls off steeply outside it. Foveated rendering spends shading work accordingly.

| Variant | Mechanism | Hardware |
|---------|-----------|----------|
| Fixed foveated rendering (FFR) | Lower shading rate toward lens edges, where lens blur hides it anyway | Quest family, most standalone headsets |
| Eye-tracked (dynamic) foveated rendering (ETFR / DFR) | High-rate region follows the measured gaze point | PSVR2, Vision Pro, Galaxy XR, Quest Pro |
| Foveated streaming / transport | Encoder allocates more bitrate where the user looks | Steam Frame PC streaming |

Mechanisms include variable-rate shading (VRS), fragment density maps (Vulkan) and Metal rasterization-rate maps. Savings depend on how pixel-bound the app is; eye-tracked foveation gives larger savings than fixed because the full-rate region can be much smaller. Eye-tracking latency and saccades are the limiting factor: the high-detail region must be large enough to cover gaze-prediction error.

The lab uses a simple acuity model, in which the finest resolvable angle is 1 arcminute at the gaze point and doubles by 2.3° away from it. A 2×2 or 4×4 block is allowed wherever its pixels are still finer than that limit.

{% include lab.html id="foveated-rendering" title="Foveated shading" caption="Drag the red gaze point. Then compare the two buttons: without eye tracking the user may look anywhere within about 20 degrees of centre, so the sharp region must be large and most of the saving disappears. Detail in the left image is exaggerated so that the coarse blocks are visible. Real frame-time savings are smaller, because geometry and other fixed costs do not shrink." %}

### Performance optimization

| Area | Practices |
|------|-----------|
| Rendering path | Forward (or forward+) rendering with MSAA rather than deferred plus post-process AA; deferred G-buffers are expensive on tile-based mobile GPUs and TAA smears under head motion |
| Geometry | Aggressive LOD, occlusion culling, GPU instancing, static batching |
| Shading | Baked or mixed lighting, few real-time shadowed lights, cheap materials, avoid full-screen post-processing and overdraw from transparency |
| Resolution | Use the runtime's recommended eye-buffer size; use dynamic resolution rather than letting frames drop |
| CPU | Avoid garbage-collection spikes (pooling, no per-frame allocations), move work to job systems, keep physics tick cost bounded |
| Thermals (standalone) | Choose CPU/GPU performance levels explicitly and profile after the device is warm |

Profiling tools: OVR Metrics Tool and Meta Quest Developer Hub (Quest), RenderDoc and vendor GPU profilers (Snapdragon Profiler, Arm Performance Studio), Xcode Instruments / RealityKit Trace (visionOS), Unity Profiler and Unreal Insights, PIX on Windows PC VR.

## OpenXR and the Runtime Stack

**OpenXR** (Khronos) is the cross-vendor API between applications and XR runtimes. Version 1.0 shipped in 2019 and 1.1 in April 2024, which folded several widely used extensions into core; the specification is still on 1.1.x, with revision 1.1.65 reached in late 2026. Meta, Valve (SteamVR), Pico, HTC, Magic Leap, Microsoft and Google's Android XR all ship conformant OpenXR runtimes, and Unity, Unreal and Godot use OpenXR as their primary XR backend. Apple's visionOS is the notable exception: it uses its own ARKit/RealityKit/Compositor Services APIs.

```mermaid
flowchart TB
    subgraph App["Application layer"]
        U["Unity<br/>XR Interaction Toolkit / AR Foundation"]
        UE["Unreal Engine<br/>OpenXR plugin"]
        GD["Godot / native C++"]
        WX["WebXR page<br/>(three.js, Babylon.js)"]
    end
    BR["Browser<br/>(Chromium, Quest Browser)"]
    L["OpenXR loader"]
    subgraph RT["Vendor runtimes"]
        M["Meta Horizon OS"]
        SV["SteamVR / SteamOS"]
        AX["Android XR"]
        OT["Pico, Magic Leap, ..."]
    end
    V["visionOS<br/>ARKit + RealityKit + Compositor Services"]
    U --> L
    UE --> L
    GD --> L
    WX --> BR --> L
    L --> M & SV & AX & OT
    U -. "PolySpatial / visionOS plugin" .-> V
```

Core OpenXR concepts:

| Object | Role |
|--------|------|
| `XrInstance` / `XrSystemId` | Connection to a runtime and the device it drives |
| `XrSession` | Lifecycle of rendering to the device (see state machine below) |
| `XrSpace` | Coordinate frames: `VIEW`, `LOCAL`, `LOCAL_FLOOR` (core in 1.1), `STAGE`, plus action and anchor spaces |
| `XrSwapchain` | Images the app renders into and hands to the compositor |
| Actions and action sets | Abstract input ("grab", "teleport") bound to physical controls through *interaction profiles*, so apps do not hard-code controller buttons |
| Extensions | Hand tracking (`XR_EXT_hand_tracking`, 26 joints per hand), eye gaze, passthrough, and the multi-vendor spatial-entity family (`XR_EXT_spatial_entity`, `XR_EXT_spatial_plane_tracking`, anchors, persistence) that is replacing per-vendor scene APIs; spatial containers (2026) let several apps share the space |

Session state machine — apps must only render and submit frames in the states the runtime allows:

```mermaid
stateDiagram-v2
    [*] --> IDLE: xrCreateSession
    IDLE --> READY: runtime ready
    READY --> SYNCHRONIZED: xrBeginSession
    SYNCHRONIZED --> VISIBLE: frames shown
    VISIBLE --> FOCUSED: receives input
    FOCUSED --> VISIBLE: system UI takes focus
    VISIBLE --> SYNCHRONIZED: hidden
    SYNCHRONIZED --> STOPPING: runtime requests stop
    STOPPING --> IDLE: xrEndSession
    IDLE --> EXITING: app or runtime quits
    EXITING --> [*]: xrDestroySession
```

## Engines and SDKs

| Stack | Targets | Notes |
|-------|---------|-------|
| **Unity** + OpenXR plugin, XR Interaction Toolkit 3.x, AR Foundation | Quest, Android XR, SteamVR, PSVR2, Pico; iOS/Android AR; visionOS via PolySpatial | Most XR titles ship on Unity. XRI provides interactors/interactables, locomotion providers and XR UI input; AR Foundation abstracts ARKit/ARCore/OpenXR AR features |
| **Meta XR SDKs** (Core, Interaction, Movement, Platform) for Unity and Unreal; Meta Spatial SDK (Android/Kotlin) | Quest | Built on OpenXR; add Meta-specific features (Scene API, shared spatial anchors, passthrough camera access, body tracking). Legacy OVR/"Oculus" plugins are superseded by the OpenXR-based path |
| **Unreal Engine 5** + OpenXR plugin | Quest, SteamVR, PSVR2, Android XR | Use the Forward Shading renderer with MSAA and Instanced Stereo / Mobile Multi-View; start from the VR Template. See the [Unreal Engine Guide](../technology/unreal.html) |
| **Godot 4** | OpenXR devices | Open-source; OpenXR built in, with vendor plugin for Meta/Pico extras |
| **Android XR** (Jetpack XR SDK, Jetpack Compose for XR, ARCore for Jetpack XR) | Galaxy XR, Xreal Aura | Existing Android apps run as 2D panels; spatial apps use Compose "spatial panels" and SceneCore, or Unity/OpenXR for games |
| **visionOS** (SwiftUI, RealityKit, ARKit, Reality Composer Pro) | Apple Vision Pro | Apps are windows, volumes, or full *immersive spaces*; privacy model hides raw camera and gaze data from apps (hover effects are rendered by the system) |
| **WebXR** (three.js, Babylon.js, A-Frame, PlayCanvas) | Browsers on Quest, Android XR, Android phones (AR), PC; Safari on visionOS (VR) | Zero-install distribution; see [WebXR](#webxr) |

## Input Modalities

| Modality | Strengths | Weaknesses | Typical mapping |
|----------|-----------|------------|-----------------|
| Tracked controllers | Precise, low-latency, haptics, buttons for reliable discrete actions | Must be picked up; less natural | Trigger = select/fire, grip = grab, thumbstick = locomotion or snap turn |
| Hand tracking | Natural, controller-free, social expression | Occlusion when hands overlap, no haptics, fatigue ("gorilla arm") | Pinch = select, pinch-and-drag = move, palm-up = system menu; *poke* for near UI |
| Eye gaze + pinch | Fast targeting with minimal motion (visionOS default, Android XR) | "Midas touch" risk: looking must not act by itself | Look to target, pinch to confirm |
| Head gaze + dwell | Works everywhere; accessibility fallback | Slow, fatiguing | Reticle plus dwell timer |
| Voice | Hands-free, good for text and commands | Noisy environments, privacy | Search, dictation, system commands |

Design principles: provide a *ray* for far interaction and *direct touch/poke* for near interaction; give every interaction visual (and where possible haptic or audio) feedback on hover, press and release; never require precision that hand tracking cannot deliver (targets smaller than about 1.5–2 cm are unreliable).

### Hand and body tracking

OpenXR reports **26 hand joints** (palm, wrist, and four or five joints per finger including tips); WebXR reports the same set without the palm, 25 in all. Both give position, orientation and radius for each joint. Gesture recognition is usually done in the app or SDK from joint poses (pinch strength from thumb–index tip distance). Full-body avatars on consumer headsets are mostly *inferred*: upper body from head and hand poses via inverse kinematics, legs synthesised by learned models (Meta's Movement SDK generates legs on Quest 3) rather than directly tracked.

## Locomotion and Comfort

### Why XR makes people sick

Simulator sickness is mostly a **visual–vestibular conflict**: the eyes report self-motion that the inner ear does not. Linear and especially angular *acceleration* are the strongest triggers; constant-velocity motion is tolerated better. Sensitivity varies widely between users and decreases with exposure.

A second, independent discomfort source is the **vergence–accommodation conflict (VAC)**: the eyes converge on the virtual depth of an object while focusing (accommodating) on the fixed optical focal plane of the display, typically 1–2 m. The mismatch is measured in **dioptres**, the reciprocal of distance in metres, which is why it is far worse up close. Varifocal and light-field displays remain research and prototype technology.

<figure class="fig">
<svg viewBox="0 0 720 335" role="img" aria-label="Vergence-accommodation conflict in dioptres against object distance for a 1.3 metre focal plane">
  <rect class="w3" x="242.7" y="50" width="195.3" height="240"/>
  <path class="grid" d="M70.0 290.0L650.0 290.0"/>
  <text class="t2" x="62" y="294" text-anchor="end">0</text>
  <path class="grid" d="M70.0 230.0L650.0 230.0"/>
  <text class="t2" x="62" y="234" text-anchor="end">1</text>
  <path class="grid" d="M70.0 170.0L650.0 170.0"/>
  <text class="t2" x="62" y="174" text-anchor="end">2</text>
  <path class="grid" d="M70.0 110.0L650.0 110.0"/>
  <text class="t2" x="62" y="114" text-anchor="end">3</text>
  <path class="grid" d="M70.0 50.0L650.0 50.0"/>
  <text class="t2" x="62" y="54" text-anchor="end">4</text>
  <path class="grid" d="M70.0 50.0L70.0 290.0"/>
  <text class="t2" x="70" y="308" text-anchor="middle">0.2 m</text>
  <path class="grid" d="M185.4 50.0L185.4 290.0"/>
  <text class="t2" x="185" y="308" text-anchor="middle">0.5 m</text>
  <path class="grid" d="M272.7 50.0L272.7 290.0"/>
  <text class="t2" x="273" y="308" text-anchor="middle">1 m</text>
  <path class="grid" d="M360.0 50.0L360.0 290.0"/>
  <text class="t2" x="360" y="308" text-anchor="middle">2 m</text>
  <path class="grid" d="M475.4 50.0L475.4 290.0"/>
  <text class="t2" x="475" y="308" text-anchor="middle">5 m</text>
  <path class="grid" d="M650.0 50.0L650.0 290.0"/>
  <text class="t2" x="650" y="308" text-anchor="middle">20 m</text>
  <path class="axis" d="M70 50V290H650"/>
  <text class="t2" x="360" y="328" text-anchor="middle">distance of the virtual object (log scale)</text>
  <text class="t2" x="30" y="36">conflict (dioptres)</text>
  <path class="s1" d="M77.2 52.9L78.7 56.2L80.2 59.4L81.6 62.6L83.0 65.7L84.5 68.8L85.9 71.8L87.4 74.9L88.9 77.9L90.3 80.8L91.7 83.7L93.2 86.6L94.6 89.5L96.1 92.3L97.5 95.1L99.0 97.9L100.4 100.6L101.9 103.3L103.3 105.9L104.8 108.6L106.2 111.2L107.7 113.8L109.2 116.3L110.6 118.8L112.1 121.3L113.5 123.8L115.0 126.2L116.4 128.6L117.8 131.0L119.3 133.3L120.7 135.7L122.2 137.9L123.6 140.2L125.1 142.5L126.5 144.7L128.0 146.9L129.4 149.0L130.9 151.2L132.3 153.3L133.8 155.4L135.2 157.5L136.7 159.5L138.1 161.5L139.6 163.5L141.1 165.5L142.5 167.5L143.9 169.4L145.4 171.3L146.9 173.2L148.3 175.0L149.8 176.9L151.2 178.7L152.6 180.5L154.1 182.3L155.6 184.1L157.0 185.8L158.4 187.5L159.9 189.2L161.3 190.9L162.8 192.6L164.2 194.2L165.7 195.8L167.1 197.4L168.6 199.0L170.1 200.6L171.5 202.1L172.9 203.7L174.4 205.2L175.8 206.7L177.3 208.2L178.8 209.6L180.2 211.1L181.6 212.5L183.1 213.9L184.6 215.3L186.0 216.7L187.4 218.1L188.9 219.4L190.3 220.8L191.8 222.1L193.2 223.4L194.7 224.7L196.1 226.0L197.6 227.2L199.0 228.5L200.5 229.7L202.0 230.9L203.4 232.1L204.8 233.3L206.3 234.5L207.7 235.7L209.2 236.8L210.7 238.0L212.1 239.1L213.6 240.2L215.0 241.3L216.4 242.4L217.9 243.4L219.3 244.5L220.8 245.6L222.2 246.6L223.7 247.6L225.2 248.6L226.6 249.6L228.1 250.6L229.5 251.6L230.9 252.6L232.4 253.5L233.8 254.5L235.3 255.4L236.8 256.3L238.2 257.2L239.6 258.1L241.1 259.0L242.5 259.9L244.0 260.8L245.4 261.7L246.9 262.5L248.3 263.4L249.8 264.2L251.2 265.0L252.7 265.8L254.2 266.6L255.6 267.4L257.1 268.2L258.5 269.0L259.9 269.8L261.4 270.5L262.8 271.3L264.3 272.0L265.8 272.7L267.2 273.5L268.6 274.2L270.1 274.9L271.5 275.6L273.0 276.3L274.4 277.0L275.9 277.7L277.4 278.3L278.8 279.0L280.2 279.6L281.7 280.3L283.1 280.9L284.6 281.6L286.1 282.2L287.5 282.8L288.9 283.4L290.4 284.0L291.9 284.6L293.3 285.2L294.8 285.8L296.2 286.4L297.6 286.9L299.1 287.5L300.6 288.1L302.0 288.6L303.5 289.2L304.9 289.7L306.4 289.8L307.8 289.3L309.2 288.7L310.7 288.2L312.1 287.7L313.6 287.2L315.0 286.7L316.5 286.2L317.9 285.7L319.4 285.3L320.9 284.8L322.3 284.3L323.8 283.9L325.2 283.4L326.6 282.9L328.1 282.5L329.6 282.1L331.0 281.6L332.4 281.2L333.9 280.8L335.4 280.3L336.8 279.9L338.2 279.5L339.7 279.1L341.1 278.7L342.6 278.3L344.1 277.9L345.5 277.5L346.9 277.1L348.4 276.7L349.8 276.4L351.3 276.0L352.7 275.6L354.2 275.3L355.6 274.9L357.1 274.5L358.5 274.2L360.0 273.8L361.4 273.5L362.9 273.2L364.3 272.8L365.8 272.5L367.2 272.2L368.7 271.8L370.1 271.5L371.6 271.2L373.0 270.9L374.5 270.6L375.9 270.3L377.4 270.0L378.8 269.7L380.3 269.4L381.8 269.1L383.2 268.8L384.6 268.5L386.1 268.2L387.6 268.0L389.0 267.7L390.4 267.4L391.9 267.1L393.4 266.9L394.8 266.6L396.2 266.3L397.7 266.1L399.1 265.8L400.6 265.6L402.1 265.3L403.5 265.1L404.9 264.8L406.4 264.6L407.9 264.4L409.3 264.1L410.8 263.9L412.2 263.7L413.7 263.4L415.1 263.2L416.6 263.0L418.0 262.8L419.5 262.6L420.9 262.3L422.3 262.1L423.8 261.9L425.2 261.7L426.7 261.5L428.1 261.3L429.6 261.1L431.1 260.9L432.5 260.7L433.9 260.5L435.4 260.3L436.8 260.1L438.3 260.0L439.8 259.8L441.2 259.6L442.6 259.4L444.1 259.2L445.5 259.1L447.0 258.9L448.4 258.7L449.9 258.5L451.3 258.4L452.8 258.2L454.2 258.0L455.7 257.9L457.1 257.7L458.6 257.6L460.1 257.4L461.5 257.2L462.9 257.1L464.4 256.9L465.9 256.8L467.3 256.6L468.8 256.5L470.2 256.4L471.6 256.2L473.1 256.1L474.6 255.9L476.0 255.8L477.4 255.7L478.9 255.5L480.4 255.4L481.8 255.3L483.2 255.1L484.7 255.0L486.2 254.9L487.6 254.7L489.1 254.6L490.5 254.5L492.0 254.4L493.4 254.2L494.9 254.1L496.3 254.0L497.8 253.9L499.2 253.8L500.7 253.7L502.1 253.6L503.6 253.4L505.0 253.3L506.4 253.2L507.9 253.1L509.3 253.0L510.8 252.9L512.2 252.8L513.7 252.7L515.1 252.6L516.6 252.5L518.0 252.4L519.5 252.3L521.0 252.2L522.4 252.1L523.8 252.0L525.3 251.9L526.8 251.8L528.2 251.7L529.6 251.6L531.1 251.6L532.5 251.5L534.0 251.4L535.5 251.3L536.9 251.2L538.4 251.1L539.8 251.0L541.2 251.0L542.7 250.9L544.1 250.8L545.6 250.7L547.0 250.6L548.5 250.6L550.0 250.5L551.4 250.4L552.9 250.3L554.3 250.3L555.8 250.2L557.2 250.1L558.7 250.0L560.1 250.0L561.5 249.9L563.0 249.8L564.5 249.8L565.9 249.7L567.4 249.6L568.8 249.6L570.2 249.5L571.7 249.4L573.2 249.4L574.6 249.3L576.0 249.2L577.5 249.2L579.0 249.1L580.4 249.1L581.8 249.0L583.3 248.9L584.8 248.9L586.2 248.8L587.6 248.8L589.1 248.7L590.5 248.7L592.0 248.6L593.4 248.5L594.9 248.5L596.4 248.4L597.8 248.4L599.2 248.3L600.7 248.3L602.1 248.2L603.6 248.2L605.0 248.1L606.5 248.1L608.0 248.0L609.4 248.0L610.9 247.9L612.3 247.9L613.8 247.8L615.2 247.8L616.6 247.8L618.1 247.7L619.5 247.7L621.0 247.6L622.5 247.6L623.9 247.5L625.4 247.5L626.8 247.5L628.2 247.4L629.7 247.4L631.1 247.3L632.6 247.3L634.1 247.3L635.5 247.2L637.0 247.2L638.4 247.1L639.9 247.1L641.3 247.1L642.8 247.0L644.2 247.0L645.6 247.0L647.1 246.9L648.6 246.9L650.0 246.8"/>
  <path class="axis dash" d="M70 260H650"/>
  <text class="t2" x="644" y="276" text-anchor="end">0.5 D</text>
  <text class="th" x="340" y="72" text-anchor="middle">comfortable</text>
  <text class="t2" x="340" y="90" text-anchor="middle">0.8 to 3.7 m</text>
  <text x="125" y="125">0.3 m: 2.6 D</text>
  <circle class="f2" cx="121.1" cy="136.2" r="5"/>
</svg>
<figcaption>Conflict between where the eyes converge and where they must focus, |1/d − 1/1.3|, for optics focused at 1.3 m. The 0.5 dioptre limit is a common working value, not a sharp threshold. Conflict rises steeply for near objects but never exceeds 0.77 D for distant ones, so far scenery is mild and hand-held objects are the problem.</figcaption>
</figure>

### Locomotion options

```mermaid
flowchart TD
    Q{"Does the experience need<br/>artificial movement?"} -->|No| RS["Room-scale / physical walking<br/>(most comfortable)"]
    Q -->|Yes| C{"Comfort priority?"}
    C -->|Maximum| T["Teleport + snap turn<br/>(no visual acceleration)"]
    C -->|Balanced| S["Smooth move + snap turn<br/>+ tunnelling vignette"]
    C -->|Immersion, experienced users| F["Smooth move + smooth turn<br/>(offer as opt-in)"]
    T & S & F --> O["Always: user-selectable options,<br/>seated mode, stable horizon"]
```

| Rule | Rationale |
|------|-----------|
| Never move the camera without user intent; never add camera shake, head bob or forced rotation | Unexpected visual motion is the strongest trigger |
| Keep the horizon level and provide static reference frames (cockpit, nose, floor grid) | Stable references reduce perceived self-motion |
| Snap turn in 30–45° increments by default | Removes angular acceleration entirely |
| Vignette (reduce peripheral FOV) during smooth locomotion | Peripheral optic flow drives vection |
| Use constant velocity; avoid ramps and sudden stops | Acceleration, not speed, is the problem |
| Hold frame rate; handle frame drops by degrading quality, not frame rate | Judder and swimming break comfort for everyone |

## Spatial UI

### Placement and sizing

Size UI by **visual angle**, not by metres or pixels. An element subtending angle $\theta$ at distance $d$ has height

$$
h = 2d \tan\left(\frac{\theta}{2}\right)
$$

so body text at about 1° at 1.5 m is roughly 2.6 cm tall; minimum legible sizes depend on the headset's pixels per degree.

| Guideline | Typical value |
|-----------|---------------|
| Comfortable UI distance | 1–2 m for reading panels (near the display focal plane, minimizing VAC) |
| Near (touch/poke) UI | 0.4–0.6 m, within arm's reach; short sessions only |
| Horizontal placement | Primary content within about ±30° of forward; avoid requiring head turns for routine tasks |
| Vertical placement | Slightly below eye level (about 10–15° down) |
| Text | Large, high-contrast, avoid thin fonts; submit as a compositor layer where supported |

### Anchoring

| Anchoring | Behaviour | Use for |
|-----------|-----------|---------|
| World-locked | Fixed in the room | Primary panels, objects, most UI |
| Body-locked (lazy follow) | Follows the user with damping, stays upright | Menus the user should not lose |
| Hand-anchored | Attached to a wrist or palm | Tool palettes, watches, quick menus |
| Head-locked | Fixed relative to the view | Brief alerts only; locked UI in the view is uncomfortable and blocks vision |

### Accessibility

Provide seated and standing modes with height calibration, one-handed and remappable controls, alternatives to every motion or gesture requirement, subtitles positioned in world space with speaker direction indicators, colour-blind-safe indicators, adjustable text size, and head-gaze fallbacks for eye or hand tracking. The XR Accessibility User Requirements (W3C) and platform guidelines (Meta, Apple Human Interface Guidelines for visionOS) are the standard references.

## AR Development

### How tracking works

Phones and headsets both use **visual–inertial odometry (VIO)**: high-rate IMU integration gives smooth short-term motion, and camera feature tracking corrects the drift. Building and re-localizing against a map of visual features (SLAM) lets content stay in place across the session.

```mermaid
flowchart LR
    IMU["IMU<br/>~1 kHz accel + gyro"] --> F["Sensor fusion<br/>(VIO filter / optimizer)"]
    CAM["Camera frames<br/>30-60 Hz feature tracks"] --> F
    DEP["Depth<br/>(LiDAR / ToF / stereo)"] --> SU
    F --> POSE["6DoF device pose"]
    F --> MAP["Feature map<br/>(relocalization, anchors)"]
    CAM --> SU["Scene understanding<br/>planes, mesh, semantics, depth"]
    POSE --> REN["Renderer"]
    SU --> REN
    MAP --> ANC["Anchors"] --> REN
```

Tracking degrades on textureless surfaces (white walls), in low light, with fast motion blur, and in dynamic scenes; good apps surface tracking state ("move your device slowly") instead of failing silently.

### Scene understanding

| Capability | What it gives you |
|------------|-------------------|
| Plane detection | Horizontal and vertical (and on some platforms arbitrary) planes, refined over time, with semantic classification (floor, wall, table, ceiling) |
| Scene mesh | Triangle mesh of the environment from depth sensors (LiDAR iPhones/iPads, Vision Pro, Quest 3) for physics and occlusion |
| Depth / occlusion | Per-pixel depth so real objects hide virtual ones; people occlusion via segmentation |
| Light estimation | Ambient intensity and colour, or environment probes/HDR cube maps, so virtual materials match real lighting |
| Image, object and face tracking | Anchors attached to known images, scanned objects, or faces |
| Room capture | Structured room models (Apple RoomPlan, Meta Scene API room layout) |

### ARKit vs ARCore

| Area | ARKit (Apple) | ARCore (Google) |
|------|---------------|-----------------|
| Platforms | iPhone, iPad, Vision Pro (with visionOS-specific data providers) | Android phones, Android XR (via Jetpack XR) |
| Rendering | RealityKit (SceneKit for legacy apps) | Bring your own (Filament, Sceneform community fork, Unity, Unreal) |
| Depth | LiDAR Scene Reconstruction and scene depth on LiDAR devices | Depth API from motion stereo or ToF on supported phones |
| Faces and bodies | Face tracking (TrueDepth), body motion capture | Augmented Faces |
| Room scanning | RoomPlan | — |
| Geolocation | Location anchors (supported cities) | Geospatial API (Visual Positioning System using Street View data; broad global coverage), Streetscape Geometry, rooftop anchors |
| Shared/persistent anchors | Collaborative sessions, world maps saved on device | Cloud Anchors (persistent up to 365 days) |
| Cross-platform layer | Unity AR Foundation, WebXR (not in iOS Safari) | Unity AR Foundation, WebXR (Chrome for Android) |

### Spatial anchors and shared space

An **anchor** pins a pose to features of the real environment so the runtime can keep correcting it as its map improves. Rules: anchor content near where it was placed (error grows with distance from the anchor), use one anchor per cluster of content rather than one per object, and never assume anchor poses are fixed between frames.

| Scope | Examples |
|-------|----------|
| Session / local | ARKit `ARAnchor`, ARCore anchors, OpenXR spatial anchors |
| Persistent on device | Saved ARKit world maps, visionOS `WorldAnchor`, Meta persisted spatial anchors, OpenXR anchor persistence |
| Shared across users/devices | ARCore Cloud Anchors, Meta shared spatial anchors / colocation discovery, ARKit collaborative sessions |
| Geospatial | ARCore Geospatial anchors, ARKit location anchors |

Microsoft **Azure Spatial Anchors was retired in November 2024**; apps that depended on it must migrate to platform-native or vendor anchor services.

### Passthrough mixed reality

Video-passthrough headsets (Quest 3, Vision Pro, Galaxy XR; Steam Frame in monochrome) reconstruct the real world from cameras and reproject it to the eyes, which allows full occlusion and relighting but adds latency and distortion that optical see-through (HoloLens, Magic Leap) avoids. MR apps on these devices combine passthrough with scene data (room mesh, planes) so virtual objects sit on real tables and are hidden by real furniture. Raw camera access for computer vision is now available with user permission on some platforms (Meta's Passthrough Camera API on Quest 3/3S, Android XR camera access, visionOS enterprise entitlements); otherwise apps receive only derived data.

### WebXR

The **WebXR Device API** exposes `immersive-vr` and `immersive-ar` sessions to web pages. It is supported in Chromium browsers (Chrome/Android, Edge, Quest Browser, Android XR) via OpenXR, and in Safari on visionOS for `immersive-vr` only. Safari on iOS and Firefox do not support it (December 2026). Feature modules add hand input, hit testing, anchors, plane detection, depth sensing, layers and DOM overlays; availability varies per browser. Sessions must be started from a user gesture (a click on an "Enter VR" button).

A minimal session with WebGL:

```javascript
const canvas = document.createElement('canvas');
const gl = canvas.getContext('webgl2', { xrCompatible: true });
let refSpace;

async function enterXR() {
  if (!navigator.xr || !(await navigator.xr.isSessionSupported('immersive-vr'))) {
    return; // show a non-XR fallback
  }
  // Must be called from a user-activation event handler.
  const session = await navigator.xr.requestSession('immersive-vr', {
    requiredFeatures: ['local-floor'],
    optionalFeatures: ['hand-tracking', 'bounded-floor'],
  });
  session.updateRenderState({ baseLayer: new XRWebGLLayer(session, gl) });
  refSpace = await session.requestReferenceSpace('local-floor');
  session.addEventListener('end', () => { refSpace = null; });
  session.requestAnimationFrame(onXRFrame);
}

function onXRFrame(time, frame) {
  const session = frame.session;
  session.requestAnimationFrame(onXRFrame);

  const pose = frame.getViewerPose(refSpace);
  if (!pose) return; // tracking lost this frame

  const layer = session.renderState.baseLayer;
  gl.bindFramebuffer(gl.FRAMEBUFFER, layer.framebuffer);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

  for (const view of pose.views) {           // one view per eye
    const vp = layer.getViewport(view);
    gl.viewport(vp.x, vp.y, vp.width, vp.height);
    drawScene(view.projectionMatrix, view.transform.inverse.matrix);
  }
}

document.querySelector('#enter-vr').addEventListener('click', enterXR);
```

In practice most WebXR work uses three.js (`renderer.xr`), Babylon.js (`WebXRDefaultExperience`) or A-Frame, which wrap this loop, controller input and hit testing.

## Development Workflow

| Practice | Notes |
|----------|-------|
| Test on device early and often | Simulators (Meta XR Simulator, visionOS Simulator, Android XR emulator, Immersive Web Emulator) are for logic and layout; performance, comfort and tracking behaviour can only be judged in a headset |
| Profile on the lowest-spec target | A Quest 3S or phone budget, not a desktop GPU |
| Instrument frame timing | Log app CPU/GPU time and dropped/synthesised frames per build; regressions are comfort bugs |
| Playtest with new users | Experienced developers are desensitised to motion sickness and gestures; track comfort ratings per session |
| Automate what you can | Record-and-replay of head and hand input enables repeatable performance captures |

## Emerging Directions

- **Display glasses and AI assistants.** Lightweight glasses with monocular or binocular HUDs (Meta Ray-Ban Display, with Android XR display glasses expected in 2027) shift design toward glanceable, context-aware UI driven by multimodal AI rather than full 3D scenes.
- **Neural and EMG input.** Wrist-worn surface EMG (Meta Neural Band) reads motor-neuron signals for subtle finger gestures without cameras.
- **Eye tracking as a default.** Eye-tracked foveated rendering and streaming, gaze-based targeting and social eye contact are standard on higher-end headsets and spreading downward.
- **Computing moves off the face.** Xreal Aura and the announced Meta VR Glasses put processor and battery in a pocket puck, trading a cable for a much lighter headset.
- **Open cross-vendor spatial APIs.** Ratified OpenXR spatial-entity extensions (planes, anchors, markers, persistence) are replacing vendor-specific scene APIs.
- **Display research.** Varifocal and holographic optics to resolve VAC, and wider fields of view in thinner pancake and waveguide optics.

## See also

- [Performance Optimization](../optimization/): profiling and frame-budget work; see [GPU optimization](../optimization/gpu-optimization.html) and [CPU optimization](../optimization/cpu-optimization.html) for hitting 90–120 Hz
- [3D Graphics & Rendering](../graphics/3d-rendering.html): the rasterization pipeline behind stereo, multiview and foveated rendering
- [Shaders](../graphics/shaders.html): GPU programming, quads and derivatives
- [Game Development](../gamedev/): engine fundamentals for interactive XR; [UI design](../gamedev/ui-design.html) and [audio design](../gamedev/audio-design.html) for spatial UI and sound
- [Unreal Engine](../technology/unreal.html): UE5 VR development with the forward renderer and instanced stereo
