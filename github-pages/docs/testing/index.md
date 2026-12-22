---
layout: docs
title: "Software Testing & QA"
permalink: /docs/testing/
description: "What a healthy test suite looks like, which kind of test catches which kind of bug, and the words used to talk about both."
---

**Software testing** builds justified confidence that software behaves as intended and keeps doing so as it changes. It cannot prove the absence of bugs. It can make them rarer, and it makes change safe, because a team that trusts its suite can refactor and ship continuously.

Start with [Unit & Integration Testing](unit-and-integration.html) for the everyday work: test doubles, fixtures, real databases in containers, coverage and flaky tests. [Advanced Testing](advanced-testing.html) covers the techniques that find bugs nobody thought to write an example for. This page is about the shape of the whole suite.

## The Shape of a Test Suite

### The Testing Pyramid

The **testing pyramid** (Mike Cohn, *Succeeding with Agile*, 2009) sorts tests by scope. A test low in the pyramid covers a small unit and is fast and deterministic, so there can be thousands. A test near the top exercises more of the real system and is slower and more likely to fail for unrelated reasons, so there should be few.

<figure class="fig">
<svg viewBox="0 0 720 282" role="img" aria-label="Relative amount of testing at each level in four suite shapes: pyramid, trophy, honeycomb and ice-cream cone">
<rect class="w1" x="101" y="148" width="138" height="36" rx="3"/>
<rect class="w2" x="126" y="106" width="88" height="36" rx="3"/>
<rect class="w3" x="150" y="64" width="40" height="36" rx="3"/>
<text class="th" x="170" y="252" text-anchor="middle">Pyramid</text>
<text class="t2" x="170" y="270" text-anchor="middle">logic-heavy code</text>
<rect class="w4" x="270" y="190" width="104" height="36" rx="3"/>
<rect class="w1" x="287" y="148" width="70" height="36" rx="3"/>
<rect class="w2" x="253" y="106" width="138" height="36" rx="3"/>
<rect class="w3" x="296" y="64" width="52" height="36" rx="3"/>
<text class="th" x="322" y="252" text-anchor="middle">Trophy</text>
<text class="t2" x="322" y="270" text-anchor="middle">front ends</text>
<rect class="w1" x="443" y="148" width="62" height="36" rx="3"/>
<rect class="w2" x="405" y="106" width="138" height="36" rx="3"/>
<rect class="w3" x="443" y="64" width="62" height="36" rx="3"/>
<text class="th" x="474" y="252" text-anchor="middle">Honeycomb</text>
<text class="t2" x="474" y="270" text-anchor="middle">thin microservices</text>
<rect class="w1" x="606" y="148" width="40" height="36" rx="3"/>
<rect class="w2" x="584" y="106" width="84" height="36" rx="3"/>
<rect class="w3" x="557" y="64" width="138" height="36" rx="3"/>
<text class="th" x="626" y="252" text-anchor="middle">Ice-cream cone</text>
<text class="t2" x="626" y="270" text-anchor="middle">failure shape</text>
<text class="t2" x="8" y="213">Static</text>
<text class="t2" x="8" y="171">Unit</text>
<text class="t2" x="8" y="129">Integration</text>
<text class="t2" x="8" y="87">End-to-end</text>
<text class="t2" x="8" y="36">slow, broad</text>
<path class="grid" d="M92 232L712 232"/>
<rect class="box" x="564" y="26" width="124" height="32" rx="3"/>
<text class="t2" x="626" y="46" text-anchor="middle">manual checks</text>
</svg>
<figcaption>Width is relative effort at each level; the proportions are schematic, as in the original drawings. The three on the left disagree about where the bulk goes and agree that end-to-end stays small. The cone is what remains when nobody decides.</figcaption>
</figure>

| Level | Scope | Typical speed | Flakiness | Failure points to… |
|-------|-------|---------------|-----------|--------------------|
| Unit | One function or class, no I/O | Milliseconds | Very low | A specific function |
| Integration | Several components, or one component plus a real database/queue/HTTP server | Milliseconds to seconds | Moderate | A seam between components |
| End-to-end | The deployed system via its UI or public API | Seconds to minutes | High | "Somewhere in the system" |

The argument is economic: catch each bug at the cheapest level that can catch it. Pricing arithmetic belongs in a unit test; "the order endpoint persists an order" belongs in an integration test; "a customer can check out" deserves one of a handful of end-to-end tests.

### Alternative Shapes

The pyramid predates cheap containers and component-level frameworks, and two widely cited alternatives shift weight toward the middle:

| Model | Proposed by | Emphasis | Best fit |
|-------|-------------|----------|----------|
| Pyramid | Mike Cohn (2009) | Mostly unit tests | Logic-heavy code, libraries |
| Testing trophy | Kent C. Dodds (2018) | Static analysis at the base, then mostly integration tests | Front-end applications, where most bugs are in how components combine |
| Testing honeycomb | Spotify engineering (2018) | Mostly integration tests of each service through its API, few implementation-detail unit tests | Microservices whose own logic is thin compared with their I/O |

Much of the disagreement is about words, since one team's "sociable unit test" is another's "integration test". All three agree on the fundamentals: keep end-to-end tests few, avoid tests coupled to implementation details, and make the bulk of the suite fast and deterministic. Two failure shapes are worth naming. The **ice-cream cone** has mostly manual and end-to-end tests over a thin base. The **hourglass** has many unit and end-to-end tests but a starved integration layer, so wiring bugs slip through.

### Matching Techniques to Bug Classes

Different techniques catch structurally different bugs. Example-based tests only verify the cases someone thought of; the rest of the toolbox exists to find the ones nobody did.

```mermaid
flowchart LR
    subgraph Bugs["Where the bug lives"]
        B1["Logic in one function"]
        B2["Seam: schema, serialization,<br/>transactions"]
        B3["Contract between services"]
        B4["Inputs nobody thought of"]
        B5["Weak or missing assertions"]
        B6["Load, tail latency"]
        B7["Infrastructure failure"]
        B8["Only in real traffic"]
    end
    B1 --> U["Unit tests, TDD"]
    B2 --> I["Integration tests"]
    B3 --> C["Contract tests"]
    B4 --> P["Property-based tests, fuzzing"]
    B5 --> M["Mutation testing"]
    B6 --> L["Load / performance tests"]
    B7 --> X["Chaos engineering"]
    B8 --> Pr["Canaries, feature flags"]
```

## Properties of Good Tests

Whatever the level, trustworthy tests share the properties abbreviated **F.I.R.S.T.**:

| Property | Meaning |
|----------|---------|
| **Fast** | Quick enough to run on every change, so a failure is attributed to the change that caused it |
| **Independent** | No reliance on another test's side effects or on execution order |
| **Repeatable** | Same verdict in every run and environment: no uncontrolled clock, network, randomness, or shared state |
| **Self-validating** | Pass or fail via assertions, never by a human reading output |
| **Timely** | Written with (or before, in TDD) the code, while intent is fresh |

A **flaky** test passes and fails on the same code. It is worse than a missing test, because it teaches the team that red builds can be ignored. Treat flakiness as a defect with an owner ([details](unit-and-integration.html#flaky-tests)).

**Coverage** tells you what code the suite *executed*, not what it *verified*. Use it to find untested code, not as a target to maximize. The direct measure of assertion strength is [mutation testing](advanced-testing.html#mutation-testing).

## Glossary

| Term | Definition |
|------|------------|
| System under test (SUT) | The code a test exercises and makes assertions about |
| Test double | Any stand-in for a real collaborator: dummy, stub, fake, spy, or mock |
| Fixture | The known baseline state a test runs against, plus its setup and teardown |
| Regression test | A test added to make sure a fixed bug stays fixed |
| Smoke test | A small, fast check that a build or deployment is basically working |
| Oracle | The mechanism that decides whether an output is correct (an expected value, a reference implementation, a property) |
| Hermetic test | A test with no dependencies outside what it starts itself, so it cannot be affected by other runs or external services |
| Shift-left / shift-right | Moving verification earlier (static analysis, unit tests) or into production (canaries, observability) |

## See also

- [Testing Distributed Systems](../distributed-systems/testing-distributed-systems.html): simulation, Jepsen-style checking and fault injection for multi-node systems
- [CI/CD Pipelines](../technology/ci-cd/): running tests automatically as a merge and release gate
- [Observability](../observability/): the other half of confidence, once the code is in production

### Further reading

- Kent Beck, *Test-Driven Development: By Example* (2002)
- Gerard Meszaros, *xUnit Test Patterns* (2007)
- Steve Freeman and Nat Pryce, *Growing Object-Oriented Software, Guided by Tests* (2009)
- Michael Feathers, *Working Effectively with Legacy Code* (2004)
- Titus Winters, Tom Manshreck and Hyrum Wright (eds.), *Software Engineering at Google* (2020), chapters 11 to 14
