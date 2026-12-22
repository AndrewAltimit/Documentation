---
layout: docs
title: "CI/CD: Platforms & Pipeline Design"
description: "CI/CD platforms compared, and how to shape a pipeline: job graphs, matrices, caching, sharding and a test strategy that stays fast."
permalink: /docs/technology/ci-cd/platforms-and-pipelines.html
---

Choosing a CI platform matters less than shaping the pipeline that runs on it. This page compares the platforms briefly, then covers the parts that decide how long people wait: the job graph, caching, sharding and the mix of tests.

## Core Concepts

Every CI/CD system uses much the same model, though the vocabulary differs:

| Concept | Meaning | GitHub Actions | GitLab CI/CD | Jenkins |
|---------|---------|----------------|--------------|---------|
| Definition file | Pipeline as code, versioned with the repo | `.github/workflows/*.yml` | `.gitlab-ci.yml` | `Jenkinsfile` (Groovy) |
| Run | One execution triggered by an event | workflow run | pipeline | build |
| Unit of scheduling | Runs on one machine or container | job | job | stage / `node` block |
| Step | One command or reusable action | step (`run` / `uses`) | `script` line | step |
| Executor | Machine that runs jobs | runner (hosted or self-hosted) | runner | agent |
| Reuse | Share logic across repos | reusable workflows, actions | CI/CD components, `include` | shared libraries |
| Deployment target | Named environment with protection rules | environment | environment | (plugins) |

Two properties matter more than any feature list: **where jobs run** (vendor-hosted vs your own runners, which determines cost, network access, and blast radius) and **how pipelines are composed** (reusable units that let a platform team maintain one hardened template instead of hundreds of copies).

## Platforms

### GitHub Actions

Event-driven workflows tightly integrated with GitHub repositories, pull requests, and packages. The Marketplace of third-party actions is its biggest strength and, as the `tj-actions` (2025) and Trivy (2026) compromises showed, its biggest supply-chain risk (see [Hardening GitHub Actions](security-and-operations.html#hardening-github-actions)).

{% raw %}
```yaml
# .github/workflows/python.yml
name: Python CI
on: [push, pull_request]
permissions:
  contents: read
jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        python-version: ["3.13", "3.14", "3.15"]
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with:
          python-version: ${{ matrix.python-version }}
          cache: pip
      - run: pip install -r requirements.txt
      - run: pytest -q
```
{% endraw %}

Notable capabilities:

- **Hosted runners** for Linux, Windows, and macOS, including native **arm64** Linux runners. **Larger runners** go up to 96 vCPU / 384 GB on x64 and 64 vCPU / 208 GB on arm64, and there is a GPU runner (NVIDIA T4).
- **Environments** with required reviewers, wait timers, and branch restrictions. These are the manual gate in continuous delivery.
- **Reusable workflows** (`workflow_call`) and composite actions for sharing pipelines across repositories.
- **OIDC federation** to AWS, Azure, GCP, and Vault, so no long-lived cloud keys are stored (see [OIDC federation](security-and-operations.html#oidc-federation-no-stored-cloud-keys)).
- **Merge queue**, which tests each PR against the latest `main` plus everything queued ahead of it before merging.
- **Artifact attestations** (`actions/attest`) for signed SLSA build provenance.
- **Workflow lockfiles** (generally available since October 2026), which pin every action, transitive ones included, to a commit.

**Pricing (December 2026):** standard runners are free for public repositories. Hosted-runner prices fell by up to 39% on 1 January 2026. A \$0.002 per minute charge for *self-hosted* runners was announced for March 2026 and then postponed without a new date, so check the billing documentation before planning around it.

### GitLab CI/CD

Part of GitLab's single-application DevSecOps platform, which includes the source host, registry, security scanners, and environments in one product. Pipelines are defined in `.gitlab-ci.yml`. Use `rules:` for conditions; the older `only:`/`except:` keywords are deprecated.

```yaml
# .gitlab-ci.yml
stages: [test, build, deploy]

default:
  image: node:26

test:
  stage: test
  script:
    - npm ci
    - npm test

build:
  stage: build
  script:
    - npm ci
    - npm run build
  artifacts:
    paths: [dist/]

deploy:
  stage: deploy
  needs: [build]               # DAG edge: start as soon as build finishes
  environment: production
  script:
    - ./scripts/deploy.sh dist/
  rules:
    - if: $CI_COMMIT_BRANCH == $CI_DEFAULT_BRANCH
      when: manual             # continuous delivery: a human clicks deploy
```

Notable capabilities: `needs:` for DAG pipelines that ignore stage boundaries, `parallel: matrix:` for matrix jobs, parent/child and multi-project pipelines, **CI/CD components** published to a CI/CD Catalog for versioned reuse, **merge trains** (GitLab's merge queue), and `id_tokens:` for OIDC authentication to clouds and Vault.

### Jenkins

The long-standing self-hosted automation server. Its plugin ecosystem can integrate with almost anything, and it is still common in enterprises with on-premises requirements. The cost is operational. The controller, plugins, and agents need patching, and plugin compatibility is a recurring source of breakage. Prefer **declarative** pipelines over scripted ones, and run builds in ephemeral container agents rather than on the controller.

```groovy
// Jenkinsfile (declarative)
pipeline {
    agent { docker { image 'maven:3-eclipse-temurin-21' } }
    options { timeout(time: 30, unit: 'MINUTES') }
    stages {
        stage('Build') { steps { sh 'mvn -B -DskipTests package' } }
        stage('Test') {
            steps { sh 'mvn -B test' }
            post { always { junit 'target/surefire-reports/*.xml' } }
        }
        stage('Deploy') {
            when { branch 'main' }
            steps { sh './deploy.sh' }
        }
    }
}
```

### CircleCI

A hosted CI service known for fast Docker-based executors, strong caching, and **orbs** (versioned, reusable config packages). It also offers macOS, arm, and GPU resource classes and self-hosted runners.

{% raw %}
```yaml
# .circleci/config.yml
version: 2.1
jobs:
  build-and-test:
    docker:
      - image: cimg/node:26.15
    steps:
      - checkout
      - restore_cache:
          keys: [npm-{{ checksum "package-lock.json" }}]
      - run: npm ci
      - save_cache:
          key: npm-{{ checksum "package-lock.json" }}
          paths: [~/.npm]
      - run: npm test
workflows:
  main:
    jobs: [build-and-test]
```
{% endraw %}

### Other Platforms

- **Buildkite**: a hosted control plane with agents that always run on your own infrastructure. Popular for large monorepos and security-sensitive builds because source code and secrets never leave your network.
- **Azure Pipelines**: part of Azure DevOps. Strong Windows/.NET support and multi-stage YAML pipelines.
- **Tekton**: a Kubernetes-native framework (CNCF) where tasks and pipelines are custom resources. It is usually a building block for internal platforms rather than something developers use directly. **Tekton Chains** adds signed SLSA provenance.
- **Dagger**: pipelines written as code in Go, Python, or TypeScript that run in containers, identically on a laptop and on any CI host. Version 1.0 shipped in December 2026.

### Platform Comparison

| Platform | Hosting | Config | Strengths | Trade-offs | Typical fit |
|----------|---------|--------|-----------|------------|-------------|
| GitHub Actions | SaaS, self-hosted runners | YAML | Deep GitHub integration, Marketplace, OIDC, attestations | Third-party action supply-chain risk; YAML logic gets unwieldy | Projects hosted on GitHub |
| GitLab CI/CD | SaaS or self-managed | YAML | One platform for SCM, CI, registry, and security; DAGs; components | Heavier to self-manage; best features in paid tiers | Teams wanting an all-in-one DevSecOps suite |
| Jenkins | Self-hosted | Groovy | Unlimited flexibility, huge plugin catalog | Operational burden, plugin drift, security patching | Legacy or on-prem enterprise estates |
| CircleCI | SaaS, self-hosted runners | YAML | Fast executors, caching, orbs, test splitting | Credit-based cost at scale | Speed-sensitive SaaS teams |
| Buildkite | Hybrid (your agents) | YAML | Scale, data stays in your network, dynamic pipelines | You operate the agent fleet | Large monorepos, regulated builds |
| Azure Pipelines | SaaS, self-hosted agents | YAML | Windows/.NET, Azure integration | Microsoft-centric | Azure and .NET organizations |
| Tekton | Your Kubernetes cluster | Kubernetes CRDs | Cloud-native, composable, Chains provenance | Low-level; needs a platform team | Internal developer platforms |

## Pipeline Topologies

### Linear

Stages run strictly in order: `build → test → deploy`. Easy to reason about, and fine for small projects. Total time is the sum of every stage, including stages that have nothing to do with each other.

### Directed Acyclic Graph (Fan-out / Fan-in)

Jobs declare their actual dependencies (`needs:` in both GitHub Actions and GitLab), and the scheduler runs everything whose inputs are ready. Independent checks **fan out** in parallel after the build, and a single job **fans in** once they all succeed. Wall-clock time is set by the **critical path**, the longest chain of dependent jobs, not by the sum.

<figure class="fig">
<svg viewBox="0 0 730 328" role="img" aria-label="The same eight jobs run one after another take 27 minutes; run as a dependency graph they take 12 minutes">
  <text class="th" x="20" y="20">Linear: 27 min</text>
  <rect class="w1" x="21" y="30" width="74.6667" height="30" rx="3"/>
  <text class="t2" x="58.3333" y="50" text-anchor="middle">build 3</text>
  <rect class="w3" x="97.6667" y="30" width="49.1111" height="30" rx="3"/>
  <text class="t2" x="122.222" y="50" text-anchor="middle">lint 2</text>
  <rect class="w3" x="148.778" y="30" width="74.6667" height="30" rx="3"/>
  <text class="t2" x="186.111" y="50" text-anchor="middle">scan 3</text>
  <rect class="w3" x="225.444" y="30" width="100.222" height="30" rx="3"/>
  <text class="t2" x="275.556" y="50" text-anchor="middle">unit 4</text>
  <rect class="w3" x="327.667" y="30" width="151.333" height="30" rx="3"/>
  <text class="t2" x="403.333" y="50" text-anchor="middle">integration 1: 6</text>
  <rect class="w3" x="481" y="30" width="151.333" height="30" rx="3"/>
  <text class="t2" x="556.667" y="50" text-anchor="middle">integration 2: 6</text>
  <rect class="w1" x="634.333" y="30" width="23.5556" height="30" rx="3"/>
  <text class="t2" x="646.111" y="50" text-anchor="middle">1</text>
  <rect class="w2" x="659.889" y="30" width="49.1111" height="30" rx="3"/>
  <text class="t2" x="684.444" y="50" text-anchor="middle">stg 2</text>
  <text class="th" x="20" y="98">DAG: 12 min</text>
  <rect class="w1" x="21" y="108" width="74.6667" height="26" rx="3"/>
  <text class="t2" x="58.3333" y="126" text-anchor="middle">build 3</text>
  <rect class="w3" x="97.6667" y="236" width="49.1111" height="26" rx="3"/>
  <text class="t2" x="122.222" y="254" text-anchor="middle">lint 2</text>
  <rect class="w3" x="97.6667" y="204" width="74.6667" height="26" rx="3"/>
  <text class="t2" x="135" y="222" text-anchor="middle">scan 3</text>
  <rect class="w3" x="97.6667" y="172" width="100.222" height="26" rx="3"/>
  <text class="t2" x="147.778" y="190" text-anchor="middle">unit 4</text>
  <rect class="w3" x="97.6667" y="108" width="151.333" height="26" rx="3"/>
  <text class="t2" x="173.333" y="126" text-anchor="middle">integration 1: 6</text>
  <rect class="w3" x="97.6667" y="140" width="151.333" height="26" rx="3"/>
  <text class="t2" x="173.333" y="158" text-anchor="middle">integration 2: 6</text>
  <rect class="w1" x="251" y="108" width="23.5556" height="26" rx="3"/>
  <text class="t2" x="262.778" y="126" text-anchor="middle">1</text>
  <rect class="w2" x="276.556" y="108" width="49.1111" height="26" rx="3"/>
  <text class="t2" x="301.111" y="126" text-anchor="middle">stg 2</text>
  <path class="edge dash" d="M250.0 100V276"/>
  <text class="t2" x="258" y="232">fan-in: publish waits</text>
  <text class="t2" x="258" y="249">for the slowest check</text>
  <path class="axis" d="M20 280H710.0"/>
  <path class="axis" d="M20.0 280v5"/>
  <text class="t2" x="20" y="299" text-anchor="middle">0</text>
  <path class="axis" d="M96.7 280v5"/>
  <text class="t2" x="96.6667" y="299" text-anchor="middle">3</text>
  <path class="axis" d="M173.3 280v5"/>
  <text class="t2" x="173.333" y="299" text-anchor="middle">6</text>
  <path class="axis" d="M250.0 280v5"/>
  <text class="t2" x="250" y="299" text-anchor="middle">9</text>
  <path class="axis" d="M326.7 280v5"/>
  <text class="t2" x="326.667" y="299" text-anchor="middle">12</text>
  <path class="axis" d="M403.3 280v5"/>
  <text class="t2" x="403.333" y="299" text-anchor="middle">15</text>
  <path class="axis" d="M480.0 280v5"/>
  <text class="t2" x="480" y="299" text-anchor="middle">18</text>
  <path class="axis" d="M556.7 280v5"/>
  <text class="t2" x="556.667" y="299" text-anchor="middle">21</text>
  <path class="axis" d="M633.3 280v5"/>
  <text class="t2" x="633.333" y="299" text-anchor="middle">24</text>
  <path class="axis" d="M710.0 280v5"/>
  <text class="t2" x="710" y="299" text-anchor="middle">27</text>
  <text class="t2" x="365" y="320" text-anchor="middle">minutes since the push</text>
</svg>
<figcaption>The same eight jobs, 27 runner-minutes either way. As a graph the run takes 12 minutes, which is the critical path build, integration, publish, staging. Speeding up lint or scan would now change nothing; splitting the integration shards further would.</figcaption>
</figure>

```yaml
# GitHub Actions: fan-out on `needs: build`, fan-in on a list
jobs:
  build:
    runs-on: ubuntu-latest
    steps: [{ run: make build }]
  unit:
    needs: build
    runs-on: ubuntu-latest
    steps: [{ run: make unit }]
  lint:
    needs: build
    runs-on: ubuntu-latest
    steps: [{ run: make lint }]
  publish:
    needs: [unit, lint]
    runs-on: ubuntu-latest
    steps: [{ run: make publish }]
```

Lint and type checks need only the source, so in practice let them start at time zero instead of behind `build`. Draw an edge only where one job consumes another's output. (Jobs run on separate machines: real ones also check out the source and pass outputs through artifacts.)

### Matrix

One job definition expanded over a cross-product of parameters, such as runtime versions × operating systems. Use `exclude`/`include` to trim combinations, and `fail-fast: false` when you want the full picture rather than the first failure.

```yaml
strategy:
  fail-fast: false
  matrix:
    node: [22, 24, 26]
    os: [ubuntu-latest, windows-latest, macos-latest]
    exclude:
      - os: windows-latest
        node: 22
```

GitLab's equivalent is `parallel: matrix:`. The example is $3 \times 3 - 1 = 8$ jobs, and a fourth axis with three values would make it 24. Run the full matrix on `main` or nightly and a representative subset on PRs.

### Monorepo: Affected-Target Pipelines

In a monorepo, rebuilding everything on every change does not scale. Pipelines compute the set of **affected** projects from the changed paths and the dependency graph, then build and test only those. Nx, Turborepo, Bazel, Pants, and Please all do this. At minimum, path filters (`on.push.paths`, GitLab `rules: changes:`) skip unrelated workflows. See [Monorepo Architecture](../../advanced/monorepo/) and [Monorepo Tooling](../../advanced/monorepo-tooling/).

### Build Once, Promote Everywhere

Deployment stages should consume the artifact produced by the build stage, identified by an immutable **digest**, rather than rebuilding it. Promotion then means pointing the next environment at the same digest. This guarantees that what was tested is what ships, and it makes provenance and signing meaningful.

```mermaid
flowchart LR
    CI["CI build"] -->|"push image@sha256:ab12..."| REG[("Registry")]
    REG -->|"same digest"| DEV["dev"]
    REG -->|"same digest"| STG["staging"]
    REG -->|"same digest"| PRD["production"]
```

## Keeping Pipelines Fast

Measure first: look at the critical path of a typical run and at the time jobs spend queued. The levers, roughly in the order worth trying:

| Technique | How | Typical effect |
|-----------|-----|----------------|
| **Dependency caching** | Cache package-manager stores keyed on the lockfile hash (`setup-*` actions' `cache:` input, GitLab `cache:key:files`) | Minutes saved on install steps |
| **Container layer caching** | BuildKit cache export (`--cache-to type=registry` or `type=gha`), and ordering Dockerfile layers from least to most volatile | Image builds become incremental |
| **Parallelism and sharding** | DAG fan-out; split test suites across N jobs by timing data (GitLab `parallel: N` with `CI_NODE_INDEX`, CircleCI test splitting, Playwright/Jest `--shard`) | Large at first, then limited by per-shard setup (below) |
| **Test selection** | Run only tests affected by the change (dependency graph, test impact analysis); run the full suite on `main` | Large PR-time savings in big repos |
| **Remote build cache** | Share compiled outputs across machines and developers (Bazel remote cache, Nx/Turborepo remote cache, Gradle build cache) | Unchanged targets are never rebuilt |
| **Cancel superseded runs** | `concurrency: cancel-in-progress` (GitHub), `interruptible: true` (GitLab) | Frees runners during rapid pushes |
| **Right-sized runners** | Larger or arm64 runners for CPU-bound jobs; they often cost less per completed job | Shorter compile and test times |

### How many shards?

Every shard repeats the fixed work: checkout, install, start the test runner. With $S$ minutes of setup and $W$ minutes of tests split evenly over $n$ shards,

$$t_{\text{wall}} = S + \frac{W}{n}, \qquad t_{\text{billed}} = nS + W.$$

<figure class="fig">
<svg viewBox="0 0 724 272" role="img" aria-label="Two panels: wall-clock time falls steeply then flattens as shards are added, while billed runner time rises linearly">
  <text class="th" x="14" y="22">Wall clock (min)</text>
  <path class="grid" d="M48 226.0H338"/>
  <text class="t2" x="41" y="230" text-anchor="end">0</text>
  <path class="grid" d="M48 171.7H338"/>
  <text class="t2" x="41" y="175.714" text-anchor="end">10</text>
  <path class="grid" d="M48 117.4H338"/>
  <text class="t2" x="41" y="121.429" text-anchor="end">20</text>
  <path class="grid" d="M48 63.1H338"/>
  <text class="t2" x="41" y="67.1429" text-anchor="end">30</text>
  <path class="axis" d="M48 226H338"/>
  <text class="t2" x="48" y="244" text-anchor="middle">1</text>
  <text class="t2" x="109.053" y="244" text-anchor="middle">5</text>
  <text class="t2" x="185.368" y="244" text-anchor="middle">10</text>
  <text class="t2" x="261.684" y="244" text-anchor="middle">15</text>
  <text class="t2" x="338" y="244" text-anchor="middle">20</text>
  <text class="t2" x="193" y="264" text-anchor="middle">number of shards</text>
  <path class="s1" d="M48.0 55.0L51.8 87.6L55.6 109.3L59.4 124.8L63.3 136.4L67.1 145.5L70.9 152.7L74.7 158.6L78.5 163.6L82.3 167.7L86.2 171.3L90.0 174.4L93.8 177.1L97.6 179.5L101.4 181.7L105.2 183.6L109.1 185.3L112.9 186.8L116.7 188.2L120.5 189.5L124.3 190.7L128.1 191.8L131.9 192.8L135.8 193.7L139.6 194.6L143.4 195.4L147.2 196.1L151.0 196.8L154.8 197.5L158.7 198.1L162.5 198.7L166.3 199.2L170.1 199.8L173.9 200.3L177.7 200.7L181.6 201.2L185.4 201.6L189.2 202.0L193.0 202.3L196.8 202.7L200.6 203.1L204.4 203.4L208.3 203.7L212.1 204.0L215.9 204.3L219.7 204.6L223.5 204.8L227.3 205.1L231.2 205.3L235.0 205.6L238.8 205.8L242.6 206.0L246.4 206.2L250.2 206.4L254.1 206.6L257.9 206.8L261.7 207.0L265.5 207.2L269.3 207.4L273.1 207.5L276.9 207.7L280.8 207.8L284.6 208.0L288.4 208.1L292.2 208.3L296.0 208.4L299.8 208.6L303.7 208.7L307.5 208.8L311.3 208.9L315.1 209.1L318.9 209.2L322.7 209.3L326.6 209.4L330.4 209.5L334.2 209.6L338.0 209.7"/>
  <path class="s2 dash" d="M48 217.9H338"/>
  <text class="t2" x="330" y="174.429" text-anchor="end">dashed: setup, the floor</text>
  <circle class="f1" cx="48.0" cy="55.0" r="4"/>
  <text class="t2" x="56" y="48">31.5</text>
  <circle class="f1" cx="93.8" cy="177.1" r="4"/>
  <text class="t2" x="101.789" y="170.143">9</text>
  <circle class="f1" cx="185.4" cy="201.6" r="4"/>
  <text class="t2" x="193.368" y="194.571">4.5</text>
  <text class="th" x="384" y="22">Runner time billed (min)</text>
  <path class="grid" d="M418 226.0H708"/>
  <text class="t2" x="411" y="230" text-anchor="end">0</text>
  <path class="grid" d="M418 171.7H708"/>
  <text class="t2" x="411" y="175.714" text-anchor="end">20</text>
  <path class="grid" d="M418 117.4H708"/>
  <text class="t2" x="411" y="121.429" text-anchor="end">40</text>
  <path class="grid" d="M418 63.1H708"/>
  <text class="t2" x="411" y="67.1429" text-anchor="end">60</text>
  <path class="axis" d="M418 226H708"/>
  <text class="t2" x="418" y="244" text-anchor="middle">1</text>
  <text class="t2" x="479.053" y="244" text-anchor="middle">5</text>
  <text class="t2" x="555.368" y="244" text-anchor="middle">10</text>
  <text class="t2" x="631.684" y="244" text-anchor="middle">15</text>
  <text class="t2" x="708" y="244" text-anchor="middle">20</text>
  <text class="t2" x="563" y="264" text-anchor="middle">number of shards</text>
  <path class="s1" d="M418.0 140.5L708.0 63.1"/>
  <path class="s2 dash" d="M418 144.6H708"/>
  <text class="t2" x="700" y="161.571" text-anchor="end">the tests themselves: 30</text>
  <circle class="f1" cx="418.0" cy="140.5" r="4"/>
  <text class="t2" x="426" y="131.5">31.5</text>
  <circle class="f1" cx="463.8" cy="128.3" r="4"/>
  <text class="t2" x="459.789" y="119.286" text-anchor="end">36</text>
  <circle class="f1" cx="555.4" cy="103.9" r="4"/>
  <text class="t2" x="551.368" y="94.8571" text-anchor="end">45</text>
  <circle class="f1" cx="708.0" cy="63.1" r="4"/>
  <text class="t2" x="704" y="54.1429" text-anchor="end">60</text>
</svg>
<figcaption>A 30-minute suite with 1.5 minutes of checkout and install per shard, split perfectly evenly. Four shards cut the wait from 31.5 to 9 minutes for 14% more runner time. Going from ten shards to twenty saves 1.5 minutes and costs 15 more.</figcaption>
</figure>

Two consequences. Cutting setup time (a warm dependency cache, a prebuilt image) improves both curves at once, so do it before adding shards. And an uneven split is governed by its slowest shard, so balance by recorded test durations, not by file count.

### Caches that hit

A dependency cache is only as good as its key. Key it on everything that determines its content and nothing else: operating system, architecture, runtime version and lockfile hash. A key that includes the commit SHA never hits; a key that omits the runtime version restores native modules built for another one. Provide a prefix fallback (`restore-keys` on GitHub) so that a changed lockfile starts from the previous store rather than from nothing. Cache the package manager's download store and not `node_modules`, because `npm ci` deletes `node_modules` before it installs.

### Merge queues

Consider a **merge queue** (GitHub merge queue, GitLab merge trains). It tests each PR combined with the ones ahead of it, which keeps `main` green without asking every author to rebase and rerun. [Monorepo scaling](../../advanced/monorepo-scaling/#merge-queues) shows how one works.

## Testing Strategy

Tests buy confidence with time, so run the cheap ones first and often. The classic **test pyramid** follows from that: many fast isolated tests, fewer that touch real dependencies, and a handful that drive the whole system. The durations below are targets to design for. [Testing](../../testing/) covers how to write each kind.

| Layer | Scope | When it runs | Target duration | Examples |
|-------|-------|--------------|-----------------|----------|
| Static analysis | Lint, format, type-check | Every push (also pre-commit) | under 1 min | ESLint, Ruff, `tsc`, `go vet` |
| Unit | One function or class, no I/O | Every push | under 5 min | Jest, Vitest, pytest, JUnit |
| Integration / contract | Real database or queue in containers; API contracts between services | Every PR | 5–15 min | Testcontainers, Pact |
| End-to-end | Full user flows through a browser or API against a deployed environment | Pre-merge smoke subset; full suite on staging | 10–30 min | Playwright, Cypress |
| Performance | Load and latency against SLO thresholds | On `main`, nightly, or pre-release | Varies | k6, Gatling, Locust |
| Post-deploy verification | Smoke tests and canary analysis in production | Every deploy | Minutes | Synthetic checks, [canary analysis](deployment.html#canary-releases) |

Practices that keep the suite trustworthy:

- **Treat flaky tests as defects.** Detect them automatically (reruns that change outcome), **quarantine** them out of the blocking path, and track them to a fix. Common causes are real time and sleeps (mock the clock), test-order dependence, shared state, and unpinned external services.
- **Use real dependencies in containers** (Testcontainers, service containers) rather than mocks for integration tests. It catches driver, SQL-dialect, and migration bugs that mocks hide.
- **Consumer-driven contract tests** (Pact) let microservices verify API compatibility without standing up the whole system for end-to-end tests.
- **Gate on meaningful thresholds.** Examples are coverage on changed lines rather than an absolute percentage, or a p95 latency budget in k6 `thresholds`. Blanket gates tend to be gamed.

```javascript
// k6 load test: the pipeline fails if either threshold is breached
import http from 'k6/http';
export const options = {
  vus: 50,
  duration: '2m',
  thresholds: {
    http_req_duration: ['p(95)<300'],   // ms
    http_req_failed: ['rate<0.01'],
  },
};
export default function () {
  http.get(`${__ENV.BASE_URL}/api/health`);
}
```

## See also

- [Deployment Strategies](deployment.html): what happens to the artifact next
- [Security, GitOps & Operations](security-and-operations.html): securing the pipeline itself
- [Monorepo Scaling](../../advanced/monorepo-scaling/): affected-only builds, remote caching and merge queues
- [Testing](../../testing/): writing the tests this page schedules
