---
layout: docs
title: CI/CD
description: "How a change travels from commit to production through an automated pipeline, and what separates continuous integration, delivery and deployment."
permalink: /docs/technology/ci-cd/
---

**CI/CD** runs every change through the same automated path: build it, test it, package it, and carry it toward production. The point is batch size. When a release holds one small change, a failure has one suspect and one thing to undo; when it holds six weeks of work, finding the cause is a project of its own. This page fixes the vocabulary and the shape of a pipeline. The pages below it cover platforms, rollout strategies and pipeline security.

<figure class="fig fig--wide">
<svg viewBox="0 0 808 262" role="img" aria-label="Seven pipeline stages from commit to observe, with bars showing that continuous integration ends at the artifact, continuous delivery ends at staging before a manual gate, and continuous deployment runs through production">
  <defs><marker id="ci-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="box" x="18" y="40" width="98" height="54" rx="6"/>
  <text class="th" x="67" y="63" text-anchor="middle">Commit</text>
  <text class="t2" x="67" y="82" text-anchor="middle">PR opened</text>
  <rect class="box" x="130" y="40" width="98" height="54" rx="6"/>
  <text class="th" x="179" y="63" text-anchor="middle">Build</text>
  <text class="t2" x="179" y="82" text-anchor="middle">compile, package</text>
  <path class="edge" d="M116 67H129" marker-end="url(#ci-a)"/>
  <rect class="box" x="242" y="40" width="98" height="54" rx="6"/>
  <text class="th" x="291" y="63" text-anchor="middle">Test</text>
  <text class="t2" x="291" y="82" text-anchor="middle">unit, lint, scan</text>
  <path class="edge" d="M228 67H241" marker-end="url(#ci-a)"/>
  <rect class="hot" x="354" y="40" width="98" height="54" rx="6"/>
  <text class="th" x="403" y="63" text-anchor="middle">Artifact</text>
  <text class="t2" x="403" y="82" text-anchor="middle">digest, signature</text>
  <path class="edge" d="M340 67H353" marker-end="url(#ci-a)"/>
  <rect class="box" x="466" y="40" width="98" height="54" rx="6"/>
  <text class="th" x="515" y="63" text-anchor="middle">Staging</text>
  <text class="t2" x="515" y="82" text-anchor="middle">integration, E2E</text>
  <path class="edge" d="M452 67H465" marker-end="url(#ci-a)"/>
  <rect class="box" x="578" y="40" width="98" height="54" rx="6"/>
  <text class="th" x="627" y="63" text-anchor="middle">Production</text>
  <text class="t2" x="627" y="82" text-anchor="middle">canary, then all</text>
  <path class="edge" d="M564 67H577" marker-end="url(#ci-a)"/>
  <rect class="box" x="690" y="40" width="98" height="54" rx="6"/>
  <text class="th" x="739" y="63" text-anchor="middle">Observe</text>
  <text class="t2" x="739" y="82" text-anchor="middle">SLOs, alerts</text>
  <path class="edge" d="M676 67H689" marker-end="url(#ci-a)"/>
  <path class="edge dash" d="M739 40V18H627V39" marker-end="url(#ci-a)"/>
  <text class="t2" x="683" y="12" text-anchor="middle">regression: roll back</text>
  <rect class="w1" x="18" y="122" width="434" height="34" rx="5"/>
  <text class="th" x="30" y="144">Continuous integration</text>
  <text class="t2" x="208" y="144">every change, verified</text>
  <rect class="w2" x="18" y="166" width="546" height="34" rx="5"/>
  <text class="th" x="30" y="188">Continuous delivery</text>
  <text class="t2" x="208" y="188">always releasable; a person presses the button</text>
  <rect class="w3" x="18" y="210" width="770" height="34" rx="5"/>
  <text class="th" x="30" y="232">Continuous deployment</text>
  <text class="t2" x="208" y="232">no manual gate</text>
  <path class="edge dash" d="M571.0 100V208"/>
  <text class="t2" x="580" y="143">promotion gate</text>
</svg>
<figcaption>The three terms cover successively longer stretches of one pipeline. Delivery and deployment differ only at the promotion gate. The highlighted artifact is built once and moves through every later stage unchanged.</figcaption>
</figure>

## Terminology

| Practice | What is automated | Where it stops |
|----------|------------------|----------------|
| **Continuous Integration (CI)** | Every change is merged to a shared main line at least daily, and each merge triggers a build plus automated tests. | A verified build artifact. |
| **Continuous Delivery** | Every verified artifact is automatically deployed to production-like environments and kept *releasable* at all times. | A human decides *when* to push to production. |
| **Continuous Deployment** | Every change that passes the pipeline goes to production with no manual gate. | Production. |

CI is a prerequisite for either form of CD, and it is worth having alone. Many teams practice continuous deployment for stateless services and continuous delivery for anything touching schemas, billing, or regulated data.

A related idea is **trunk-based development**: short-lived branches (hours to a day or two) merged frequently into `main`, with unfinished work hidden behind [feature flags](deployment.html#feature-flags) instead of long-running branches. CI only works as intended when integration is actually continuous. See [Branching Strategies](../branching.html) for how branch models interact with pipelines.

## Anatomy of a Pipeline

A pipeline is a graph of **jobs**, and each stage is a gate: if it fails, nothing after it runs. Order the gates by cost, so that a formatting mistake is reported in seconds and a browser test runs only on code that already compiles.

Several principles apply regardless of platform:

- **Build once, promote everywhere.** The artifact that passed tests (a container image digest, a signed binary) is the exact artifact deployed to staging and production. A rebuild can pick up a different base image or dependency, and then the tests vouch for something you did not ship.
- **Everything as code.** Pipeline definitions, infrastructure, and deployment manifests live in version control and are reviewed like application code.
- **Fast feedback.** Ten minutes is a common ceiling for a pull-request pipeline. Beyond that, people switch tasks while waiting and start batching changes, which defeats the purpose. Caching, parallelism and test selection keep it short (see [Platforms & Pipeline Design](platforms-and-pipelines.html#keeping-pipelines-fast)).
- **Least privilege.** Pipelines hold production credentials and publish artifacts that everyone downstream trusts, which makes them a high-value target. Short-lived OIDC credentials and pinned dependencies are the baseline (see [Security, GitOps & Operations](security-and-operations.html)).
- **Reversibility.** Every deployment strategy should have an automated path back to the previous version.

## A Minimal Pipeline

A small but realistic GitHub Actions workflow for a Node.js service. It runs CI on every pull request and push, cancels superseded runs, and deploys from `main` into a protected `production` environment. That environment can require reviewers, which is what turns this from continuous deployment into continuous delivery.

{% raw %}
```yaml
# .github/workflows/ci.yml
name: CI

on:
  push:
    branches: [main]
  pull_request:

# Default the GITHUB_TOKEN to read-only; widen per job only where needed.
permissions:
  contents: read

# A new push to a pull request cancels the run already in progress.
concurrency:
  group: ${{ github.workflow }}-${{ github.ref }}
  cancel-in-progress: ${{ github.event_name == 'pull_request' }}   # never interrupt a deploy

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-node@v7
        with:
          node-version: 26        # Active LTS as of December 2026
          cache: npm
      - run: npm ci
      - run: npm run lint
      - run: npm test
      - run: npm run build

  deploy:
    needs: test                   # only runs if every test step passed
    if: github.ref == 'refs/heads/main' && github.event_name == 'push'
    runs-on: ubuntu-latest
    environment: production       # protection rules / required reviewers apply here
    permissions:
      contents: read
      id-token: write             # mint an OIDC token for keyless cloud auth
    steps:
      - uses: actions/checkout@v7
      - run: ./scripts/deploy.sh
```
{% endraw %}

Two things are left out for brevity. The `deploy` job should consume an artifact built once in `test`, not check out the source again. And tags such as `@v7` can be moved by whoever controls the action, so production workflows should lock them to commits; see [Hardening GitHub Actions](security-and-operations.html#hardening-github-actions).

## Maturity Path

Build in this order. Each stage depends on the one before: progressive delivery without trustworthy tests only automates the outage.

| Stage | Capabilities | Signals it is working |
|-------|-------------|------------------------|
| **1. Automated build and test** | Pipeline on every PR; unit tests and lint; branch protection requiring green checks | Broken builds on `main` become rare and are fixed within an hour |
| **2. Quality and security gates** | Dependency and secret scanning; integration tests; automatic deploy to a staging environment | Vulnerable dependencies and leaked keys are caught before merge |
| **3. Fast and reliable** | Caching, parallel/sharded tests, flaky-test quarantine, merge queue | PR feedback under ~10 minutes; reruns are the exception |
| **4. Safe production release** | Immutable signed artifacts, progressive delivery (canary or blue-green), automated rollback, OIDC credentials | Deploys are routine, several per day, with low change-fail rate |
| **5. Measured and self-service** | DORA metrics, GitOps, reusable pipeline templates or an internal platform | Teams onboard new services without bespoke pipeline work |

## See also

- [Platforms & Pipeline Design](platforms-and-pipelines.html): the CI systems compared, job graphs, caching and test strategy
- [Deployment Strategies](deployment.html): rolling, blue-green and canary releases, flags, migrations and rollback
- [Security, GitOps & Operations](security-and-operations.html): secrets, supply-chain provenance, GitOps and DORA metrics
- [Branching Strategies](../branching.html): branch models and how they shape pipelines
- [Monorepos](../../advanced/monorepo/): what changes when one pipeline serves many projects
