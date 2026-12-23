---
layout: docs
title: "Game Dev: Testing & QA"
description: "How to find defects in games: playtests, automated and replay tests, performance and soak runs, triage, certification and telemetry."
permalink: /docs/gamedev/testing-qa.html
---

**Game quality assurance** looks for defects in software that is large, stateful, real-time, often non-deterministic, and judged as much on feel as on correctness. A regression in a business application produces a wrong number. A regression in a game can be a soft-lock that traps a player, a collision edge case that launches the character out of the level, or a leak that crashes a console after six hours. Unit tests rarely catch any of these, so games need several kinds of testing, arranged so that the cheap ones run first.

## Why Game Testing Is Different

Conventional QA assumes inputs can be pinned down and outputs asserted. Games strain every part of that assumption:

| Property | Consequence for testing |
|----------|-------------------------|
| **Real-time** | Bugs depend on timing; a single slow frame can change behavior. Tests must run the game loop, not just call functions. |
| **Stateful** | A bug may appear only after many hours of a particular play history. The state space is effectively unbounded. |
| **Non-deterministic** | Floating-point differences, threading, and input timing make repro steps unreliable. Reproducibility has to be engineered. |
| **Subjective** | "Is it fun?" and "does the jump feel responsive?" cannot be asserted in code. |
| **Content-heavy** | Thousands of levels, assets, and quests, each a failure point. Coverage is a content problem as much as a code problem. |
| **Platform-fragmented** | One build must work across PC hardware, several consoles, handhelds, and sometimes mobile. A bug may exist on exactly one SKU. |

No single technique suffices. Effective QA is **layered**: cheap automated checks run constantly and catch many shallow bugs, while expensive human testing and long-running soak tests catch the few deep ones. Each layer should catch what the next, more expensive layer would otherwise find later.

<figure class="fig">
<svg viewBox="0 0 724 304" role="img" aria-label="Seven layers of game testing from unit tests that answer in seconds to telemetry from live players, with how long each takes and when it runs">
  <text x="20" y="18" class="th">Layer</text>
  <text x="480" y="18" class="th">Time to an answer</text>
  <text x="610" y="18" class="th">Runs</text>
  <rect class="w1" x="20" y="28" width="170" height="30" rx="3"/>
  <text x="32" y="48">Unit tests</text>
  <text x="480" y="48" class="t2">seconds</text>
  <text x="610" y="48" class="t2">every commit</text>
  <rect class="w1" x="20" y="64" width="214" height="30" rx="3"/>
  <text x="32" y="84">Integration, smoke</text>
  <text x="480" y="84" class="t2">minutes</text>
  <text x="610" y="84" class="t2">every commit</text>
  <rect class="w1" x="20" y="100" width="258" height="30" rx="3"/>
  <text x="32" y="120">Replay, determinism</text>
  <text x="480" y="120" class="t2">minutes</text>
  <text x="610" y="120" class="t2">every commit</text>
  <rect class="w1" x="20" y="136" width="302" height="30" rx="3"/>
  <text x="32" y="156">Performance, soak</text>
  <text x="480" y="156" class="t2">hours</text>
  <text x="610" y="156" class="t2">nightly</text>
  <rect class="w3" x="20" y="172" width="346" height="30" rx="3"/>
  <text x="32" y="192">Playtests, functional QA</text>
  <text x="480" y="192" class="t2">days</text>
  <text x="610" y="192" class="t2">every build</text>
  <rect class="hot" x="20" y="208" width="390" height="30" rx="3"/>
  <text x="32" y="228">Certification</text>
  <text x="480" y="228" class="t2">days to weeks</text>
  <text x="610" y="228" class="t2">every submission</text>
  <rect class="w3" x="20" y="244" width="434" height="30" rx="3"/>
  <text x="32" y="264">Telemetry</text>
  <text x="480" y="264" class="t2">continuous</text>
  <text x="610" y="264" class="t2">live players</text>
  <text x="20" y="296" class="t2">Blue: automated. Green: people.  Outlined in the accent colour: the external gate.</text>
</svg>
<figcaption>Each layer down the list is slower and more expensive to learn from. Bar length shows order, not measured cost.</figcaption>
</figure>

A determinism bug found by a replay test in CI costs minutes. The same bug found during certification costs a failed submission and possibly a missed release date.

## Playtesting

Playtesting is the human layer. It answers questions automation cannot: whether the tutorial is understandable, whether the difficulty curve is fair, whether the core loop is enjoyable, and whether players can find the exit at all.

### Kinds of playtesting

| Type | Question answered | Testers | When |
|------|-------------------|---------|------|
| **Usability / UX** | Can players understand controls and UI without help? | New players representative of the audience | Early and continuously |
| **Design / fun** | Is the core loop engaging; is pacing right? | Target-audience players | Throughout production |
| **Balance** | Are difficulty, economy, and power curves tuned? | Mixed skill levels | Mid to late production |
| **Functional QA** | Does it work? Find and document defects. | Professional testers | Continuously |
| **Compliance** | Does the build meet platform requirements? | Specialist testers | Before each submission |
| **Compatibility** | Does it run across the hardware matrix? | Test lab or device farm | Late production and per patch |
| **Accessibility** | Can players with disabilities complete the game with the provided options? | Players with relevant disabilities, accessibility consultants | Mid production onward |

Developers, and friends of developers, are poor usability testers: they already know how the game works and unconsciously avoid the dead ends that new players walk into.

### Running a usability test

The standard method is **think-aloud observation without assistance**:

1. **Recruit representative players** who have never seen the game.
2. **Give goals, not instructions**: "reach the first save point," not "press X to open the door."
3. **Do not help.** When a tester is stuck, the stuck moment is the data. Anything that must be explained in the room will have to be explained by the shipped game.
4. **Ask testers to think aloud**, narrating what they expect and what confuses them.
5. **Record** gameplay, face, and audio. What players did is more reliable than what they say afterward.
6. **Look for patterns across sessions.** One tester disliking a jump is an opinion; five testers failing the same jump is a design defect.

Many studios run these sessions through a dedicated games user research (GUR) function, and increasingly supplement lab sessions with remote unmoderated tests using recorded builds.

### Playtest metrics

Even qualitative playtests benefit from instrumentation:

- **Time to first action** and **time to complete** each objective: spikes indicate confusion.
- **Failure and retry counts** per encounter: spikes indicate difficulty problems.
- **Drop-off point**: where players stop, the strongest retention signal.
- **Path heatmaps**: where players actually go compared with the intended route.

The same instrumentation later becomes the live [telemetry](#telemetry) system.

## Automated Testing

Automated tests are the inexpensive, continuous layer that runs on every change. For games the important families are unit tests, integration and smoke tests, and replay/determinism tests, supported by bots, image comparison, and property-based testing.

### Engine test frameworks

| Engine | Frameworks | Notes |
|--------|-----------|-------|
| **Unity** | Unity Test Framework (NUnit-based) | *Edit Mode* tests run without entering Play Mode; *Play Mode* tests run the real player loop and can yield across frames. Runs from the command line with `-runTests` for CI. |
| **Unreal Engine** | Automation Test Framework: simple/complex automation tests, **Automation Spec** (BDD style), **CQTest** (fixtures and simplified async tests), **Functional Tests** (level-based, authored in Blueprint), **Automation Driver** (simulated user input), screenshot comparison, Editor tests in Python; **Low-Level Tests** (Catch2-based) for pure unit tests; **Gauntlet** for orchestrating multi-process sessions on devices | Session Frontend runs tests interactively; `RunUAT` / Horde automate them in CI. |
| **Godot 4** | GUT (Godot Unit Test), GdUnit4 | Both run headless from the command line; GdUnit4 also supports C#. |
| **Custom engines** | GoogleTest, Catch2, doctest | Keep simulation code in libraries that link without the renderer. |

### Unit tests

Unit tests exercise pure logic in isolation: damage formulas, inventory rules, serialization, pathfinding costs, state-machine transitions. They are fast and hermetic. The prerequisite is **separating rules from the engine**: extract logic into plain classes that do not depend on rendering, frame time, or input devices.

```csharp
// Pure logic: no MonoBehaviour, no scene, fully unit-testable.
public static class DamageCalculator
{
    public static int Resolve(int baseDamage, int armor, bool isCrit)
    {
        int mitigated = Math.Max(1, baseDamage - armor);   // never below 1
        return isCrit ? mitigated * 2 : mitigated;
    }
}

public class DamageCalculatorTests
{
    [TestCase(5, 100, false, ExpectedResult = 1)]    // armor cannot reduce below 1
    [TestCase(10, 3, false, ExpectedResult = 7)]
    [TestCase(10, 3, true,  ExpectedResult = 14)]    // crit doubles mitigated damage
    public int Resolve_AppliesArmorThenCrit(int dmg, int armor, bool crit)
        => DamageCalculator.Resolve(dmg, armor, crit);
}
```

### Integration and Play Mode tests

Integration tests run part of the real game (a scene, the physics world, several systems together) and assert on behavior over multiple frames:

```csharp
using System.Collections;
using NUnit.Framework;
using UnityEngine;
using UnityEngine.SceneManagement;
using UnityEngine.TestTools;

public class PlayerPhysicsTests
{
    [UnityTest]
    public IEnumerator Player_LandsOnGround_WithinTwoSeconds()
    {
        yield return SceneManager.LoadSceneAsync("TestArena", LoadSceneMode.Single);

        var player = Object.FindAnyObjectByType<PlayerController>();
        Assert.IsNotNull(player, "TestArena has no PlayerController");
        player.transform.position = new Vector3(0, 10, 0);

        float elapsed = 0f;
        while (!player.IsGrounded && elapsed < 2f)
        {
            elapsed += Time.deltaTime;
            yield return null;                 // advance one real frame
        }
        Assert.IsTrue(player.IsGrounded, "Player never landed: gravity or collision broken");
    }
}
```

The two-second limit is not arbitrary: a 10 m drop takes $\sqrt{2 \cdot 10 / 9.81} \approx 1.43$ s, so the test allows some slack and still fails quickly. (`Object.FindObjectOfType` is deprecated, and current Unity documentation also deprecates its replacement `FindFirstObjectByType`, which depends on instance-ID ordering; use `FindAnyObjectByType`.)

**Smoke tests** are the highest-value integration tests: load every level, spawn the player, run a few hundred frames, and assert no exceptions, no error logs, no NaN transforms, and no missing references. They catch catastrophic content breakage, such as a level that crashes because a referenced asset was deleted, that no unit test sees. Pair them with **content validation**: automated checks over assets (missing references, oversized textures, invalid collision, localization strings that overflow their UI) run on import or in CI.

### Replay and determinism tests

A replay test records a session as an **initial seed plus a stream of inputs**, replays the inputs into a fresh simulation, and asserts that the simulation reaches identical state, usually by comparing a per-frame checksum of game state.

```mermaid
sequenceDiagram
    participant Rec as Recording run
    participant Log as Replay file
    participant Rep as Replay run (CI)
    Rec->>Log: seed, build ID
    loop every simulation tick
        Rec->>Log: inputs for tick N, checksum(state N)
    end
    Log->>Rep: seed, inputs
    loop every simulation tick
        Rep->>Rep: step(inputs N)
        Rep->>Rep: compare checksum(state N) with recorded value
    end
    Note over Rep: first mismatch = exact tick of divergence
```

Replay tests provide:

1. **Regression detection.** Any change that alters simulation output fails, and the failure reports the exact tick of divergence.
2. **Reproducible bug reports.** When determinism holds, a tester's input log is a perfect repro.
3. **Lockstep validation.** Deterministic lockstep netcode (common in RTS and fighting games) is a replay system running across machines; the same machinery catches desyncs. See [Multiplayer Networking](multiplayer-networking.html).

Determinism is hard to retrofit. Common sources of divergence, all of which checksum diffing exposes:

- **Floating-point differences** between compilers, instruction sets (x87, SSE, FMA contraction), and platforms. Use fixed-point arithmetic or strictly controlled float settings for authoritative simulation.
- **Unordered iteration** over hash maps and sets; sort or use ordered containers in simulation code.
- **Uninitialized memory** and RNG seeded from time or per machine; use explicit, seeded RNG streams per system.
- **Frame-rate-coupled logic**; the simulation must advance on a fixed timestep independent of rendering (see [Game Loop Architecture](./#game-loop-architecture)).
- **Multithreaded jobs** whose results are combined in completion order rather than a fixed order.

### Other automated techniques

- **Bots and monkey testing.** Scripted or navmesh-driven bots wander levels, mash inputs, and try to leave the playable area. They find collision holes and out-of-bounds exploits and double as soak-test drivers. Studios are also using reinforcement-learning and other learned agents to explore levels and exercise balance at scale; see [Game AI](../ai-ml/game-ai.html).
- **Screenshot (golden-image) tests.** Render a fixed scene and compare against an approved reference with a tolerance, catching rendering regressions. Pin GPU, driver, and quality settings, or tolerances become meaningless.
- **Property-based testing.** Generate many random valid inputs (inventories, item combinations) and assert invariants such as "total item count is conserved" instead of hand-picked cases.
- **Save/load round-trips and migration tests** over a corpus of real saves from previous versions; see [Save Systems](save-systems.html#testing-a-save-system).

### Flaky tests

Frame-based tests are prone to flakiness: they depend on load times, frame rate, and physics timing. Treat flakiness as a defect in the test or the game, not noise. Useful practices: wait on conditions with timeouts rather than fixed frame counts; run tests with a fixed timestep and fixed seeds; quarantine a flaky test (tracked, with an owner) rather than letting it train the team to ignore red builds.

## Performance and Soak Testing

A game that is functionally correct but stutters, or correct but crashes after four hours, has still failed.

### Performance testing

Performance testing verifies that the game holds its **frame budget** in worst-case scenes and catches regressions before they accumulate.

| Target | Frame budget |
|--------|-------------:|
| 30 FPS | 33.3 ms |
| 40 FPS (common 120 Hz console / handheld mode) | 25.0 ms |
| 60 FPS | 16.7 ms |
| 90 FPS (typical VR minimum) | 11.1 ms |
| 120 FPS | 8.3 ms |

The average frame time is the least informative number. Players perceive the **tail**:

<figure class="fig">
<svg viewBox="0 0 724 312" role="img" aria-label="Frame-time traces of two builds. Build A is steady near 16 milliseconds. Build B is faster on average but has a spike about once a second">
  <path class="grid" d="M56 124H486"/>
  <text x="49" y="128" class="t2" text-anchor="end">0</text>
  <path class="grid" d="M56 79H486"/>
  <text x="49" y="83" class="t2" text-anchor="end">35</text>
  <path class="grid" d="M56 34H486"/>
  <text x="49" y="38" class="t2" text-anchor="end">70</text>
  <path class="axis" d="M56 124v5"/>
  <text x="56" y="143" class="t2" text-anchor="middle">0</text>
  <path class="axis" d="M142 124v5"/>
  <text x="142" y="143" class="t2" text-anchor="middle">2</text>
  <path class="axis" d="M228 124v5"/>
  <text x="228" y="143" class="t2" text-anchor="middle">4</text>
  <path class="axis" d="M314 124v5"/>
  <text x="314" y="143" class="t2" text-anchor="middle">6</text>
  <path class="axis" d="M400 124v5"/>
  <text x="400" y="143" class="t2" text-anchor="middle">8</text>
  <path class="axis" d="M486 124v5"/>
  <text x="486" y="143" class="t2" text-anchor="middle">10</text>
  <path class="axis" d="M56 34V124H486"/>
  <text x="56" y="24" class="th">Build A: frame time (ms)</text>
  <path class="s1" d="M56 103.5L58.9 103.7L61.7 103.6L64.6 103.3L67.5 104.2L70.3 103.6L73.2 103.6L76.1 103.7L78.9 104.2L81.8 103.4L84.7 103.1L87.5 104L90.4 104.4L93.3 102.7L96.1 102.8L99 103.6L101.9 103.6L104.7 102.9L107.6 103.8L110.5 103.7L113.3 102.6L116.2 103.6L119.1 103.4L121.9 102.7L124.8 103.2L127.7 103.9L130.5 103.1L133.4 103.5L136.3 103.6L139.1 102.9L142 103.9L144.9 103.8L147.7 104.1L150.6 103.9L153.5 104L156.3 103.5L159.2 103.7L162.1 103.4L164.9 103.7L167.8 103.4L170.7 103.2L173.5 103.8L176.4 103.4L179.3 103.4L182.1 103.5L185 104L187.9 102.5L190.7 104.6L193.6 103.6L196.5 103.7L199.3 103.9L202.2 103L205.1 103.1L207.9 103.4L210.8 104.5L213.7 103.6L216.5 103.7L219.4 103.2L222.3 103.5L225.1 103.2L228 104L230.9 103.3L233.7 102.7L236.6 103.7L239.5 103.9L242.3 103.1L245.2 103.3L248.1 103.5L250.9 104L253.8 104.2L256.7 104.2L259.5 104.4L262.4 102.9L265.3 103L268.1 103.4L271 103.1L273.9 103.5L276.7 103.4L279.6 102.9L282.5 103L285.3 103.5L288.2 103.6L291.1 104.3L293.9 103.6L296.8 103.9L299.7 103.1L302.5 103.6L305.4 103.8L308.3 103.4L311.1 103.1L314 103.4L316.9 103.7L319.7 103.8L322.6 103.9L325.5 104L328.3 103.9L331.2 104.2L334.1 103.3L336.9 103.3L339.8 103.9L342.7 104.1L345.5 103.4L348.4 102.9L351.3 103.7L354.1 102.8L357 104.1L359.9 104L362.7 103.1L365.6 103.7L368.5 103.4L371.3 103.5L374.2 104L377.1 102.9L379.9 104L382.8 103.8L385.7 103.1L388.5 103.3L391.4 104L394.3 103.7L397.1 103.5L400 103.6L402.9 103.9L405.7 103.8L408.6 104.1L411.5 103.4L414.3 103.4L417.2 103.3L420.1 103.8L422.9 103.5L425.8 103.2L428.7 104.1L431.5 103.7L434.4 104.1L437.3 103.8L440.1 103.4L443 103.9L445.9 103.4L448.7 103.2L451.6 104.6L454.5 103.6L457.3 102.9L460.2 103.2L463.1 103.5L465.9 103.3L468.8 103.7L471.7 103.7L474.5 103.1L477.4 103.9L480.3 103.2L483.1 103.8"/>
  <path class="edge dash" d="M56 102.5H486"/>
  <text x="504" y="46" class="t2">mean</text>
  <text x="704" y="46" class="tm" text-anchor="end">15.9 ms</text>
  <text x="504" y="65" class="t2">95th percentile</text>
  <text x="704" y="65" class="tm" text-anchor="end">16.4 ms</text>
  <text x="504" y="84" class="t2">99th percentile</text>
  <text x="704" y="84" class="tm" text-anchor="end">16.6 ms</text>
  <text x="504" y="103" class="t2">hitches over 25 ms</text>
  <text x="704" y="103" class="tm" text-anchor="end">0</text>
  <text x="504" y="122" class="t2">1% low</text>
  <text x="704" y="122" class="tm" text-anchor="end">60 FPS</text>
  <path class="grid" d="M56 264H486"/>
  <text x="49" y="268" class="t2" text-anchor="end">0</text>
  <path class="grid" d="M56 219H486"/>
  <text x="49" y="223" class="t2" text-anchor="end">35</text>
  <path class="grid" d="M56 174H486"/>
  <text x="49" y="178" class="t2" text-anchor="end">70</text>
  <path class="axis" d="M56 264v5"/>
  <text x="56" y="283" class="t2" text-anchor="middle">0</text>
  <path class="axis" d="M142 264v5"/>
  <text x="142" y="283" class="t2" text-anchor="middle">2</text>
  <path class="axis" d="M228 264v5"/>
  <text x="228" y="283" class="t2" text-anchor="middle">4</text>
  <path class="axis" d="M314 264v5"/>
  <text x="314" y="283" class="t2" text-anchor="middle">6</text>
  <path class="axis" d="M400 264v5"/>
  <text x="400" y="283" class="t2" text-anchor="middle">8</text>
  <path class="axis" d="M486 264v5"/>
  <text x="486" y="283" class="t2" text-anchor="middle">10</text>
  <path class="axis" d="M56 174V264H486"/>
  <text x="271" y="302" class="t2" text-anchor="middle">time (s)</text>
  <text x="56" y="164" class="th">Build B: frame time (ms)</text>
  <path class="s2" d="M56 245.4L58.9 244.8L61.7 245.7L64.6 245.6L67.5 245.1L70.3 245.5L73.2 245.2L76.1 244.7L78.9 244.8L81.8 245.7L82.5 198.1L83.2 245.1L84.7 244.9L87.5 244.3L90.4 244.5L93.3 245L96.1 244.9L99 244.7L101.9 244.8L104.7 244.7L107.6 245.5L110.5 245.1L113.3 245.2L116.2 245.1L119.1 245.2L121.9 245.8L124.8 244.4L125.5 195.7L126.2 245.4L127.7 244.6L130.5 245.4L133.4 245.1L136.3 245.2L139.1 245L142 245.9L144.9 245L147.7 243.6L150.6 244.5L153.5 245.7L156.3 245.5L159.2 244.7L162.1 245.7L164.9 245.5L167.8 245.2L168.5 204L169.2 245.6L170.7 245L173.5 245.3L176.4 244.3L179.3 246.1L182.1 243.9L185 245L187.9 245.5L190.7 245.2L193.6 244.2L196.5 245.6L199.3 244.7L202.2 244.5L205.1 243.9L207.9 245.3L210.8 245.8L211.5 187L212.2 245.2L213.7 244.3L216.5 245.1L219.4 245.4L222.3 245L225.1 244.9L228 245.6L230.9 244.7L233.7 245.5L236.6 245.7L239.5 245.1L242.3 246.2L245.2 245L248.1 244.6L250.9 244.8L253.8 244.9L254.5 192.8L255.2 245.8L256.7 245.7L259.5 244.9L262.4 245.4L265.3 244.5L268.1 245.8L271 245.4L273.9 245.6L276.7 245.3L279.6 245.9L282.5 243.8L285.3 245.2L288.2 244.7L291.1 246L293.9 245.1L296.8 244.7L297.5 205.3L298.2 245.6L299.7 245.3L302.5 244.3L305.4 245.5L308.3 245.1L311.1 245L314 245.3L316.9 245.2L319.7 245.9L322.6 243.3L325.5 246L328.3 245.1L331.2 245L334.1 245.8L336.9 246.2L339.8 244L340.5 189.2L341.2 244.9L342.7 245L345.5 244.9L348.4 244.6L351.3 245.1L354.1 244.6L357 245.5L359.9 243.8L362.7 245.5L365.6 246L368.5 245.4L371.3 246.3L374.2 245.8L377.1 244.5L379.9 246.3L382.8 246.2L383.5 184.7L384.2 246.2L385.7 245.2L388.5 245.5L391.4 245.4L394.3 245.3L397.1 245.1L400 246L402.9 244.6L405.7 244.7L408.6 245.2L411.5 245L414.3 244.9L417.2 245.7L420.1 245.3L422.9 244.6L425.8 245L426.5 201.9L427.2 245.7L428.7 244.2L431.5 246.1L434.4 244.4L437.3 245.8L440.1 246.2L443 244.3L445.9 245.5L448.7 245.5L451.6 244.5L454.5 245.6L457.3 244.9L460.2 244.6L463.1 244.4L465.9 245L468.8 244.9L469.5 184.4L470.2 245.2L471.7 245.3L474.5 245.5L477.4 245.5L480.3 245.7L483.1 245.3"/>
  <path class="edge dash" d="M56 242.5H486"/>
  <text x="504" y="186" class="t2">mean</text>
  <text x="704" y="186" class="tm" text-anchor="end">15.4 ms</text>
  <text x="504" y="205" class="t2">95th percentile</text>
  <text x="704" y="205" class="tm" text-anchor="end">15.6 ms</text>
  <text x="504" y="224" class="t2">99th percentile</text>
  <text x="704" y="224" class="tm" text-anchor="end">51.3 ms</text>
  <text x="504" y="243" class="t2">hitches over 25 ms</text>
  <text x="704" y="243" class="tm" text-anchor="end">10</text>
  <text x="504" y="262" class="t2">1% low</text>
  <text x="704" y="262" class="tm" text-anchor="end">17 FPS</text>
</svg>
<figcaption>Synthetic traces, 600 frames each, with the 60 FPS budget dashed. Build B has the better mean and the better 95th percentile, and it is the one players will call broken. Only the tail metrics see the difference.</figcaption>
</figure>


| Metric | Why it matters |
|--------|----------------|
| Average frame time | Coarse health check; hides stutter entirely |
| 95th / 99th percentile frame time | At 60 FPS, one frame in a hundred is a hitch every 1.7 seconds |
| 1% and 0.1% lows | Common reporting form for the worst frames |
| Hitch count (frames over budget by a threshold) | Directly counts what players notice; also catches shader-compilation and streaming stalls |
| Memory high-water mark | Fixed-memory platforms crash rather than slow down |

Automated performance tests run a fixed camera path or scripted scenario on dedicated, stable hardware in CI, record these metrics per build, and fail or flag the build when thresholds regress. Tracking per commit turns "the game got slower this month" into "commit `a1b2c3` added 4 ms to the market scene." Shader-compilation stutter on PC deserves its own test: play through with an empty shader/PSO cache and count hitches.

Profilers are platform-specific: Unity Profiler and Profile Analyzer; Unreal Insights and `stat unit` / `stat gpu`; RenderDoc, PIX, NVIDIA Nsight, AMD Radeon GPU Profiler; Tracy and Superluminal for custom engines; and the platform-holder profilers on consoles. For fixing what the tests find, see [Performance Optimization](../optimization/), particularly [GPU](../optimization/gpu-optimization.html) and [CPU](../optimization/cpu-optimization.html) optimization.

### Soak testing

A **soak test** (endurance or stability test) leaves the game running for hours or days to surface faults that only appear over time. Platform holders require stability over extended sessions, so soak testing directly supports [certification](#certification).

Soak tests catch:

- **Memory leaks**: a few kilobytes per spawn is invisible in a five-minute test and fatal after hours on fixed-memory hardware.
- **Heap fragmentation**: without any true leak, allocation churn fragments memory until a large allocation fails.
- **Precision and overflow**: a clock kept as a 32-bit `float` in seconds has a resolution of 0.24 ms after an hour, 2 ms after six and 7.8 ms after a day, close to half a 60 FPS frame, so motion driven by it stutters. Keep time as a 64-bit integer or `double`.
- **Handle exhaustion**: file handles, audio voices, GPU descriptors, and network sockets slowly running out.
- **Thermal behavior**: throttling on mobile devices and handhelds (see [Platform-Specific Tuning](../optimization/platform-tuning.html)).

Typical setups are an **idle soak** (title screen or pause menu for 24–72 hours), a **gameplay soak** (bots or looping replays playing continuously), and a **suspend/resume soak** on consoles and mobile. Always graph memory over the whole run; a line that rises without plateauing is a leak.

<figure class="fig">
<svg viewBox="0 0 690 284" role="img" aria-label="Memory use over a 24 hour soak: one run levels off, another climbs steadily until it hits the platform limit and crashes">
  <path class="grid" d="M60 224H660"/>
  <text x="53" y="228" class="t2" text-anchor="end">8</text>
  <path class="grid" d="M60 160.7H660"/>
  <text x="53" y="164.7" class="t2" text-anchor="end">10</text>
  <path class="grid" d="M60 97.3H660"/>
  <text x="53" y="101.3" class="t2" text-anchor="end">12</text>
  <path class="grid" d="M60 34H660"/>
  <text x="53" y="38" class="t2" text-anchor="end">14</text>
  <path class="axis" d="M60 224v5"/>
  <text x="60" y="243" class="t2" text-anchor="middle">0</text>
  <path class="axis" d="M160 224v5"/>
  <text x="160" y="243" class="t2" text-anchor="middle">4</text>
  <path class="axis" d="M260 224v5"/>
  <text x="260" y="243" class="t2" text-anchor="middle">8</text>
  <path class="axis" d="M360 224v5"/>
  <text x="360" y="243" class="t2" text-anchor="middle">12</text>
  <path class="axis" d="M460 224v5"/>
  <text x="460" y="243" class="t2" text-anchor="middle">16</text>
  <path class="axis" d="M560 224v5"/>
  <text x="560" y="243" class="t2" text-anchor="middle">20</text>
  <path class="axis" d="M660 224v5"/>
  <text x="660" y="243" class="t2" text-anchor="middle">24</text>
  <path class="axis" d="M60 34V224H660"/>
  <text x="360" y="262" class="t2" text-anchor="middle">hours</text>
  <text x="30" y="24" class="t2">memory in use (GB)</text>
  <path class="s1" d="M60 184.6L63.1 183.2L66.2 184.7L69.4 183.5L72.5 180L75.6 179.3L78.8 178.6L81.9 178.9L85 161.4L88.1 160.6L91.2 160.1L94.4 160.8L97.5 159.4L100.6 159L103.8 157.5L106.9 156.2L110 171.8L113.1 172.7L116.2 172.6L119.4 172.9L122.5 173.3L125.6 173.1L128.8 171.5L131.9 171.7L135 155.5L138.1 153.7L141.2 154.7L144.4 154.4L147.5 155.3L150.6 155.8L153.8 154.7L156.9 155.2L160 169.8L163.1 168.1L166.2 169.1L169.4 170.5L172.5 168.2L175.6 168.4L178.8 168.6L181.9 168L185 152.5L188.1 152.4L191.2 153.7L194.4 151.7L197.5 151.7L200.6 154.2L203.8 152.3L206.9 152.4L210 169L213.1 168.8L216.2 168.9L219.4 167.5L222.5 168.8L225.6 167.7L228.8 169.2L231.9 167.5L235 151.6L238.1 153L241.2 152.7L244.4 151.5L247.5 152.2L250.6 152.9L253.8 153.7L256.9 153.4L260 168L263.1 169.7L266.2 167.4L269.4 169.4L272.5 167.3L275.6 169.2L278.8 167.2L281.9 168L285 152.8L288.1 152.7L291.2 152.3L294.4 152.5L297.5 153.4L300.6 153.7L303.8 152.7L306.9 151.4L310 168.2L313.1 169.9L316.2 167.6L319.4 167.9L322.5 167.3L325.6 169.6L328.8 167.8L331.9 170L335 152.3L338.1 153.5L341.2 153.6L344.4 151.6L347.5 154L350.6 152.7L353.8 151.6L356.9 153.6L360 169.5L363.1 167.4L366.2 168.8L369.4 167.9L372.5 170.1L375.6 169L378.8 169.6L381.9 168L385 154.1L388.1 151.3L391.2 154.3L394.4 152L397.5 154.3L400.6 153.5L403.8 151.8L406.9 153.8L410 169.6L413.1 168L416.2 168.9L419.4 170L422.5 167L425.6 169.7L428.8 170.1L431.9 169.1L435 152.4L438.1 152L441.2 154L444.4 153.3L447.5 154.2L450.6 152.9L453.8 151.9L456.9 152L460 167.3L463.1 167.8L466.2 167.4L469.4 167.9L472.5 168.7L475.6 169.5L478.8 168.1L481.9 169.2L485 154L488.1 152.9L491.2 151.6L494.4 153.9L497.5 152.5L500.6 153.1L503.8 152.7L506.9 153.9L510 167.1L513.1 169.3L516.2 168.2L519.4 168.8L522.5 170.1L525.6 168.4L528.8 169.7L531.9 170L535 154.2L538.1 153.8L541.2 154L544.4 152.3L547.5 152.7L550.6 151.2L553.8 151.4L556.9 151.2L560 169.4L563.1 168.8L566.2 169.4L569.4 168.3L572.5 168.2L575.6 167.6L578.8 167.9L581.9 169.4L585 153L588.1 152.7L591.2 154.3L594.4 154.2L597.5 153L600.6 154L603.8 152L606.9 153.6L610 169.9L613.1 169.6L616.2 169.4L619.4 169.5L622.5 168.5L625.6 168.7L628.8 169.2L631.9 168.1L635 153.7L638.1 151.5L641.2 151.3L644.4 152L647.5 153L650.6 152.7L653.8 152.5L656.9 154.2L660 168.8"/>
  <path class="s2" d="M60 192.3L63.1 192.7L66.2 192.3L69.4 189.4L72.5 190.1L75.6 188.9L78.8 187L81.9 187.3L85 171.8L88.1 168.9L91.2 170.2L94.4 170.6L97.5 167.8L100.6 169L103.8 167.7L106.9 165.3L110 181L113.1 182.4L116.2 180.4L119.4 179.8L122.5 178.9L125.6 179.1L128.8 177.2L131.9 178.2L135 161L138.1 160.1L141.2 157.6L144.4 159.7L147.5 156.9L150.6 158L153.8 156.1L156.9 156L160 170.9L163.1 169.3L166.2 169.8L169.4 170L172.5 169.3L175.6 168.8L178.8 165.7L181.9 165.6L185 148.1L188.1 148.3L191.2 149.7L194.4 147.1L197.5 146L200.6 145.5L203.8 145.6L206.9 145.3L210 160.2L213.1 158.4L216.2 159.4L219.4 157.9L222.5 157.4L225.6 155.2L228.8 155L231.9 154L235 137.8L238.1 138.8L241.2 138.3L244.4 136.8L247.5 136.9L250.6 135.7L253.8 134.2L256.9 132.8L260 149L263.1 147.6L266.2 149.2L269.4 147.7L272.5 145L275.6 147L278.8 145.5L281.9 145.9L285 129.4L288.1 126.1L291.2 125.2L294.4 125.6L297.5 126.5L300.6 125.3L303.8 124.9L306.9 122.8L310 137.9L313.1 138L316.2 137.1L319.4 137.7L322.5 135.7L325.6 133.7L328.8 133.7L331.9 135.1L335 117.2L338.1 115.9L341.2 116.7L344.4 114L347.5 114.7L350.6 113.3L353.8 113.5L356.9 111L360 126.8L363.1 126.8L366.2 127.5L369.4 125.9L372.5 126.5L375.6 124.1L378.8 122.5L381.9 124L385 106.5L388.1 105.9L391.2 105.5L394.4 103.8L397.5 102.4L400.6 102.5L403.8 102.6L406.9 100.3L410 117.5L413.1 115.5L416.2 115.1L419.4 114.1L422.5 113.2L425.6 114.5L428.8 112.5L431.9 112.6L435 95.2L438.1 93.6L441.2 94L444.4 95.3L447.5 93.2L450.6 91.7L453.8 90.5L456.9 90.6L460 105.2L463.1 107.1L466.2 103.5L469.4 103.5L472.5 103.2L475.6 101.6L478.8 100.9L481.9 102.8L485 84L488.1 83.5L491.2 84.6L494.4 82.2L497.5 82L500.6 82.6L503.8 80L506.9 81.4L510 95.1L513.1 95L516.2 94.9L519.4 93.2L522.5 92.8L525.6 93L528.8 89.9L531.9 92.1L535 75.8L538.1 73.6L541.2 71.8L544.4 71.7L547.5 70.7L550.6 70.9L553.8 69.6L556.9 70L560 85.4L563.1 84L566.2 84.8L569.4 84L572.5 81.2L575.6 82.3L578.8 79.8L581.9 79.1L585 63.8"/>
  <path class="edge dash" d="M60 65.7H660"/>
  <text x="64" y="58.7" class="t2">platform memory limit</text>
  <circle class="f2" cx="585" cy="65.7" r="5"/>
  <text x="585" y="54.7" text-anchor="middle">crash, hour 21</text>
  <text x="547.5" y="197.3">plateau: healthy</text>
  <text x="310" y="100.5" text-anchor="middle">leaks 170 MB per hour</text>
</svg>
<figcaption>Illustrative soak traces. The steps are level loads. In the first two hours the runs look alike; the leaking one is identified by its slope at equal points in the level cycle, long before it crashes.</figcaption>
</figure>

### Load testing

For online games, **load testing** drives hundreds or thousands of headless bot clients against the servers to find the concurrency limit, validate matchmaking and backend services, and size infrastructure before launch traffic arrives. See [Multiplayer Networking](multiplayer-networking.html).

## Bug Triage

Testing produces bugs; triage turns them into an ordered queue of work. A database of a thousand unprioritized bugs is functionally no better than none.

### A useful bug report

- **Title** that states the symptom and location.
- **Repro steps**, numbered and minimal.
- **Expected and actual** behavior.
- **Build number, platform, and hardware SKU.**
- **Evidence**: video, screenshot, crash dump and call stack, and a replay file or save file where available.
- **Repro rate**: always, intermittent (with an estimate such as 3 in 10), or once.

"Sometimes the game crashes" cannot be acted on. "Build 4471, PS5: crash when dodging during the boss intro cutscene, 10/10, dump and video attached" can be assigned immediately. In-game bug reporters that capture build, position, recent log lines, a screenshot, and the current save with one key press dramatically improve report quality.

### Severity and priority

These are separate axes, and conflating them is a classic triage error:

- **Severity** describes impact if the bug occurs: cosmetic, minor, major, crash, data loss, certification blocker.
- **Priority** is the decision about fix order, combining severity, frequency, cost to fix, risk of the fix, and time to ship.

A rare crash reachable only through a debug menu is high severity and low priority. A flicker on the main menu is low severity but may be high priority because every player sees it.

|  | Frequent | Rare |
|--|----------|------|
| **High severity** | P0: fix now | P1: fix this milestone |
| **Low severity** | P2: fix when convenient | P3: backlog or won't fix |

### Bug lifecycle

```mermaid
stateDiagram-v2
    [*] --> New
    New --> Triaged: priority and owner assigned
    New --> Closed: duplicate / not a bug
    Triaged --> InProgress
    InProgress --> Fixed: change submitted
    Fixed --> Verified: QA confirms on a new build
    Fixed --> Reopened: fix fails verification
    Verified --> Closed
    Closed --> Reopened: regression found
    Reopened --> Triaged
```

Hold triage regularly (daily near a milestone), keep a separate **certification-blocker** lane that overrides normal priority before submission, and enforce verification: a bug is closed when QA confirms the fix on a fresh build on the target platform, not when a developer says it is fixed. Link fixes to changes in version control (see [Git](../technology/git/)) so regressions can be traced.

## Certification

To release on a console, and on some storefronts, a build must pass the platform holder's **certification**: a formal test pass against a published requirements list.

| Platform holder | Requirements | Notes |
|-----------------|--------------|-------|
| Sony (PlayStation) | **TRC**: Technical Requirements Checklist | Submitted through Sony's partner portal |
| Microsoft (Xbox, including PC via Microsoft Store) | **XR**: Xbox Requirements (successor to the older TCR) | Covers areas such as Game Saves behavior, suspend/resume, and user handling |
| Nintendo (Switch, Switch 2) | **Lotcheck** against Nintendo's guidelines | |
| Valve (Steam Deck, Steam Machine, Steam Frame) | **Compatibility** review | A rating, not a release gate: Verified, Playable, Unsupported or Unknown. The newer devices have separate Verified programs: 30 FPS at 1080p for Steam Machine (Deck Verified games qualify automatically), and for games running on Steam Frame itself, 72 FPS at 1728 × 1728 per eye in VR (90 FPS when announced in March 2026) or 30 FPS at 720p in 2D. |

Certification does not judge whether a game is good; it enforces consistent behavior across the platform. Typical requirement areas:

- **Terminology**: exact platform names for hardware, buttons, accounts, and services.
- **Suspend and resume**: correct behavior when the console sleeps and wakes mid-session, including network reconnection.
- **Controller disconnection**: pause and show the correct prompt; handle controller re-pairing to a different user.
- **User and account changes**: sign-out, user switching, and multiple local users.
- **Storage**: full or unavailable storage, corrupted saves, and save indicators (see [Save Systems](save-systems.html)).
- **Network loss**: correct messaging and recovery.
- **Stability**: no crashes or hangs across extended play (supported by [soak testing](#soak-testing)).
- **Online features and safety**: parental controls, privilege checks, blocking and reporting, and text/voice chat requirements.
- **System features**: achievements or trophies, age-rating display, and required system UI.

Practical consequences:

- A failed submission costs a fix, a resubmission, and days or weeks, directly threatening a fixed launch date and any coordinated marketing.
- Many requirements are architectural (suspend/resume, user switching, save handling). Treat the requirement lists as a test suite from the start of production.
- Studios run an **internal pre-certification pass** against the checklist before submitting, so the external pass becomes a formality. Patches also go through certification, usually with a lighter process.

## Telemetry

Pre-launch testing reaches hundreds of players at most. **Telemetry** instruments the shipped game to report from every consenting session, turning the live audience into a continuous source of QA and design data.

### What to collect

- **Crashes and hangs**: call stacks and minidumps, deduplicated by signature. Services such as Sentry, Backtrace, BugSplat, and Firebase Crashlytics aggregate reports; engines provide their own crash reporters.
- **Performance**: frame-time distributions and hardware configuration sampled in the wild, exposing the long tail of GPUs and drivers no lab can cover.
- **Progression**: funnels, completion rates, and where players stop.
- **Balance and economy**: weapon pick and win rates, currency sources and sinks, encounters with abnormal death rates.
- **Behavior**: heatmaps of movement, deaths, and stuck positions.

### Pipeline

```mermaid
flowchart TB
    G["Game client<br/>(batched, sampled, versioned events)"] --> ING["Ingest endpoint"]
    ING --> ST["Event store / data warehouse"]
    ST --> DASH["Dashboards and alerts"]
    DASH --> DEC["Design and engineering decisions"]
    DEC --> PATCH["Balance patch or hotfix"]
    PATCH --> G
```

Engineering practices:

- **Send asynchronously and in batches** off the main thread; telemetry must never cost frame time or block play when the network is down.
- **Sample** high-frequency data; per-frame positions for every player are rarely needed.
- **Version every event schema** so data remains interpretable across patches.
- **Treat it as personal data.** Disclose collection, obtain consent where required, honor opt-outs, minimize and pseudonymize identifiers, and set retention limits, in line with GDPR, CCPA/CPRA, and children's-privacy rules such as COPPA. See [Privacy Engineering](../technology/cybersecurity/privacy-engineering.html).

### Closing the loop

Telemetry is only useful when it drives action. A drop-off cliff at level 3 sends designers to fix pacing, a weapon with an outlying win rate triggers a balance change, and a crash spike on one driver version triggers a hotfix or a driver-specific workaround. It is the playtest metrics described above, scaled from a room of ten to an audience of millions.

## A Continuous QA Pipeline

Mature teams run all of these layers continuously rather than as a final phase:

| Cadence | Activities |
|---------|-----------|
| Every change (CI) | Unit tests, content validation, smoke tests, replay/determinism tests, quick performance check |
| Nightly | All-levels smoke, full performance run on reference hardware, short soak, screenshot tests |
| Per build | Functional QA pass, structured playtest, bug triage |
| Per milestone | Balance playtest, compatibility / device-farm pass, accessibility review |
| Before submission | Internal pre-certification, extended soak, load test |
| Live | Crash aggregation, telemetry dashboards, hotfix process |

The underlying principle is to **shift detection left**: move each class of bug to the earliest and most automated layer that can catch it. A defect caught by a unit test in seconds does not cost a playtester an afternoon, a failed certification a week, or a player a refund. For CI infrastructure itself, see [CI/CD](../technology/ci-cd/).

## See also

- [Save Systems & Persistence](save-systems.html): save corruption resistance and migration testing
- [Multiplayer Networking](multiplayer-networking.html): deterministic lockstep and load testing
- [Performance Optimization](../optimization/): profiling and fixing what performance tests reveal
- [CI/CD](../technology/ci-cd/): build pipelines that run automated test layers
