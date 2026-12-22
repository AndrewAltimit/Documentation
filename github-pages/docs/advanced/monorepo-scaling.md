---
layout: docs
title: "Monorepos: Scaling & Engineering"
permalink: /docs/advanced/monorepo-scaling/
description: "Keeping a large monorepo fast: affected-target analysis, content-addressed caching, remote execution, code ownership, merge queues and Git at scale."
---

The scaling problem in a monorepo is **work amplification**. If every change rebuilds and retests all $N$ projects, a one-line edit costs $O(N)$, and because the number of changes grows with the number of projects too, total CI work grows roughly as $N^2$. Each technique on this page breaks that coupling at a different layer. Commands and versions were checked in December 2026.

| Layer | Technique | What it bounds |
|---|---|---|
| Graph | Affected-target analysis | Work to the downstream closure of the change |
| Results | Content-addressed caching | Recomputation to inputs never seen before, org-wide |
| Compute | Distributed task execution, remote execution | Wall-clock time to the critical path |
| Graph hygiene | Visibility rules, single-version policy, strict dependencies | Growth of the affected set over time |
| Process | Change-driven CI, merge queues, flaky-test quarantine | CI cost and trunk breakage per merge |
| VCS | Partial clone, sparse checkout, fsmonitor, virtual filesystems | Local disk and command latency to the area being worked on |

The first three layers compose into a single pipeline, shown below. Every one of them depends on the build graph being accurate.

```mermaid
flowchart TB
    D["Diff<br/>base..head"] --> A["Affected analysis<br/>(reverse closure)"]
    A --> K["Compute cache keys"]
    K --> Q{"Remote cache<br/>hit?"}
    Q -- "hit" --> R["Restore outputs"]
    Q -- "miss" --> X["Schedule on agents /<br/>remote executors"]
    X --> S["Upload outputs<br/>to cache"]
    R --> G["Fan-in:<br/>single required check"]
    S --> G
```

## The Build Graph

A monorepo build is modeled as a directed acyclic graph (DAG) of **targets** (Bazel, Buck2, Pants) or **projects and tasks** (Nx, Turborepo). Each node has **inputs** (sources, configuration, dependencies' outputs, toolchain, relevant environment), a **command**, and **outputs** (artifacts, test results, bundles). An edge $A \to B$ means *B depends on A*. The graph must be acyclic, because a cycle has no valid build order; every monorepo tool rejects cycles.

Graph granularity matters. **Package-level** graphs (Nx, Turborepo, Rush) are cheap to compute from manifests and imports but coarse: any change to a package invalidates all of it. **File- or action-level** graphs (Bazel, Buck2, Pants) are declared in `BUILD` files or inferred and are far more precise, at the cost of maintaining the declarations.

{% include lab.html id="build-graph" title="What does this edit rebuild?" caption="Click targets to edit them. An edit to utils reaches everything, an edit to admin almost nothing. Then switch the edit to a comment and the key to output digests: utils is recompiled, its bytes come out identical, and nothing downstream runs. Finally add workers and watch the wall clock stop at the longest chain." %}

### Affected-target analysis

Given a changeset, which targets must rebuild and retest?

1. **Map changed files to owning nodes.** These are *directly affected*.
2. **Take the downstream closure.** Everything that transitively depends on a changed node has changed inputs.
3. **Handle graph edits.** Changes to `BUILD`, `project.json`, `package.json`, lockfiles, or toolchain configuration can add or remove edges or affect every node; tools treat them conservatively.

Formally, let $G = (V,E)$ with $u \to v$ meaning "$v$ depends on $u$", and let $C \subseteq V$ be the directly changed nodes. The affected set is

$$A(C) = C \cup \{\, v \in V : \exists\, u \in C \text{ with a directed path from } u \text{ to } v \,\}.$$

It is computed by a multi-source breadth-first search over the dependents adjacency list in $O(|V| + |E|)$, and in practice only the reachable part is visited.

```python
from collections import deque

def affected(changed, dependents):
    """changed: directly changed node ids.
    dependents[u]: nodes that depend directly on u.
    Returns the downstream closure (changed nodes included)."""
    seen, queue = set(changed), deque(changed)
    while queue:
        node = queue.popleft()
        for d in dependents.get(node, ()):
            if d not in seen:
                seen.add(d)
                queue.append(d)
    return seen
```

Tool invocations:

```bash
# Nx: since version 24 this selects affected tasks, not whole projects
nx affected -t build test lint --base=origin/main --head=HEAD
nx show projects --affected --base=origin/main       # list only

# Turborepo 2.1+: compares against the default branch; in CI set the refs explicitly
TURBO_SCM_BASE=origin/main TURBO_SCM_HEAD=HEAD turbo run build test --affected
turbo run build --filter='...[origin/main]'           # older filter syntax, still supported

# Bazel: use a target-determination tool rather than hand-built rdeps queries
bazel-diff generate-hashes -w "$PWD" -b "$(which bazel)" base.json    # at the base commit
bazel-diff generate-hashes -w "$PWD" -b "$(which bazel)" head.json    # at the head commit
bazel-diff get-impacted-targets -sh base.json -fh head.json -o impacted.txt
bazel test --target_pattern_file=impacted.txt
```

For Bazel, mapping file paths to packages with shell scripts and feeding them to `rdeps()` misses changes to `.bzl` macros, `MODULE.bazel`, toolchains, and flags. **bazel-diff** (hash-based, fast) and **target-determinator** (bazel-contrib; compares configured targets at both commits, slower but more precise) exist for this. Neither is perfect: hash-based tools can under-select, and configured-graph comparison can over-select changes such as comment-only edits.

> **Soundness depends on input completeness.** Affected analysis is correct only if the graph captures every input that can change an output. A test that reads an environment variable, a build that stamps the Git SHA, a generator that calls the network, or a script that globs outside its package are **hidden inputs**: edges the tool cannot see. CI then passes on a change that broke the target. Hermetic systems sandbox actions so that undeclared inputs are unreadable; task runners rely on the `inputs` and environment declarations in `nx.json` or `turbo.json` being kept honest.
{: .warning }

### Choosing the base commit

On a pull request the base is the merge-base with the target branch (clone with `fetch-depth: 0`, or at least enough history to resolve it). On the trunk after a merge, the base should be the **last commit whose CI succeeded**, not the parent: otherwise a failed or skipped run leaves changes that are never rebuilt. `nrwl/nx-set-shas` finds that commit via the GitHub API and exports `NX_BASE`/`NX_HEAD`; the same idea applies to any tool.

```yaml
- uses: actions/checkout@v7
  with: { fetch-depth: 0 }
- uses: nrwl/nx-set-shas@v5
- run: npx nx affected -t build test lint
```

## Computation Caching: Build Once, Ever

Affected analysis shrinks the set of targets; caching ensures that no target in that set is recomputed for inputs already seen by anyone.

A target's **cache key** is a hash of everything that determines its output:

$$\mathrm{key}(t) = \mathrm{hash}\big(\mathrm{srcs}(t),\ \mathrm{cmd}(t),\ \mathrm{env}(t),\ \mathrm{toolchain}(t),\ \{\mathrm{key}(d) : d \in \mathrm{deps}(t)\}\big).$$

Because dependency keys are folded in, a change to `utils` changes the key of `api-client`, then `web`: exactly the nodes affected analysis selects. **Caching and affected analysis are two views of the same hash.** Bazel refines this: an action's key uses its dependencies' *output digests*, not their keys, so if an edit to `utils` leaves its compiled output byte-identical, downstream actions still hit the cache. This **early cutoff** needs reproducible outputs, since one embedded timestamp defeats it.

On a hit, the tool restores outputs and replays captured logs instead of running the command; a cached test run costs a download.

### Local and remote caches

A **local cache** helps one machine across branch switches. A **remote cache** shares entries across every developer and CI job: trunk CI populates it, and developers pulling the trunk get warm results for everything they did not change.

```bash
# Turborepo: Vercel Remote Cache, or any server implementing the open cache API
turbo login && turbo link
TURBO_API=https://cache.internal TURBO_TEAM=myteam TURBO_TOKEN=... turbo run build

# Nx: Nx Cloud (or a self-hosted cache server implementing Nx's remote cache API)
npx nx connect

# Bazel: any Remote Execution API (REAPI) backend - bazel-remote, BuildBuddy,
# EngFlow, NativeLink, Buildbarn, Buildfarm
bazel build //... --remote_cache=grpcs://cache.internal:443
```

Since Bazel 7, **Build without the Bytes** is the default (`--remote_download_outputs=toplevel`): intermediate outputs stay in the remote store and only the requested top-level artifacts are downloaded, which removes most network traffic from remote-cached builds.

> **Cache poisoning.** A shared cache serves whatever was stored under a key. A hidden input can put a wrong artifact there by accident, and a malicious writer can plant one deliberately. Let only trusted trunk CI write the entries that others read, and for release artifacts either rebuild without the cache or verify provenance. [Correctness and security pitfalls](../monorepo-tooling/#correctness-and-security-pitfalls) shows the arrangement.
{: .danger }

## Distributed and Remote Execution

Caching and affected analysis reduce total work. **Distribution** parallelizes what remains. Two mechanisms are often confused:

| Mechanism | Unit distributed | Coordination | Examples |
|---|---|---|---|
| **Distributed task execution (DTE)** | Whole tasks ("build app A", "test lib B") | Coordinator hands tasks to CI agents; outputs move via the remote cache | Nx Cloud workers, Rush cobuilds |
| **Remote execution (RE)** | Individual actions (one compile, one test shard) | Client submits actions to a scheduler; workers read inputs from CAS | Bazel, Buck2, Pants over REAPI |

### Distributed task execution

A coordinator computes the task graph and assigns tasks to agents in dependency order; an agent cannot start `web` until `ui` and `api-client` are built, possibly on other agents. On Nx Cloud the pool is declared in `.nx/pipelines/ci.yaml` and started early in the CI job:

```yaml
# .nx/pipelines/ci.yaml
jobs:
  main:
    workers: 3 linux-large-js
```

```yaml
# steps in your own CI provider's job
- run: npx nx-cloud start-workers
- run: npm ci
- run: npx nx affected -t build test lint e2e
```

Older workspaces declare agents in `.nx/ci-config.yaml` and call `start-nx-agents`. That file still takes precedence while it exists.

### The critical-path bound

With total work $W$, **critical path** length $L$ (the longest chain of dependent targets, weighted by duration), and $p$ workers, a greedy schedule, which never leaves a worker idle while a target is ready, finishes in time $T(p)$ with

$$\max\!\left(L,\ \frac{W}{p}\right) \le T(p) \le \frac{W}{p} + L,$$

where the lower bound holds for any schedule and the upper bound for any greedy one (Graham, 1966; Brent, 1974).

<figure class="fig">
<svg viewBox="0 0 650 304" role="img" aria-label="Log-log plot of build time against worker count, falling as one over p and then flattening at the critical path length">
  <text class="th" x="14" y="18">Build time (s)</text>
  <path class="grid" d="M66 260.0H626"/>
  <text class="t2" x="59" y="264" text-anchor="end">100</text>
  <path class="grid" d="M66 212.3H626"/>
  <text class="t2" x="59" y="216.309" text-anchor="end">300</text>
  <path class="grid" d="M66 160.0H626"/>
  <text class="t2" x="59" y="164.045" text-anchor="end">1,000</text>
  <path class="grid" d="M66 112.4H626"/>
  <text class="t2" x="59" y="116.354" text-anchor="end">3,000</text>
  <path class="grid" d="M66 60.1H626"/>
  <text class="t2" x="59" y="64.0895" text-anchor="end">10,000</text>
  <path class="axis" d="M66 260H626"/>
  <text class="t2" x="66" y="278" text-anchor="middle">1</text>
  <text class="t2" x="146" y="278" text-anchor="middle">2</text>
  <text class="t2" x="226" y="278" text-anchor="middle">4</text>
  <text class="t2" x="306" y="278" text-anchor="middle">8</text>
  <text class="t2" x="386" y="278" text-anchor="middle">16</text>
  <text class="t2" x="466" y="278" text-anchor="middle">32</text>
  <text class="t2" x="546" y="278" text-anchor="middle">64</text>
  <text class="t2" x="626" y="278" text-anchor="middle">128</text>
  <text class="t2" x="346" y="298" text-anchor="middle">workers p</text>
  <path class="s2 dash" d="M66.0 60.8L74.0 63.6L82.0 66.5L90.0 69.4L98.0 72.2L106.0 75.0L114.0 77.8L122.0 80.7L130.0 83.4L138.0 86.2L146.0 89.0L154.0 91.7L162.0 94.5L170.0 97.2L178.0 99.9L186.0 102.5L194.0 105.2L202.0 107.8L210.0 110.4L218.0 113.0L226.0 115.6L234.0 118.1L242.0 120.6L250.0 123.1L258.0 125.5L266.0 127.9L274.0 130.3L282.0 132.6L290.0 134.9L298.0 137.2L306.0 139.4L314.0 141.6L322.0 143.7L330.0 145.8L338.0 147.8L346.0 149.8L354.0 151.8L362.0 153.7L370.0 155.6L378.0 157.4L386.0 159.1L394.0 160.8L402.0 162.5L410.0 164.1L418.0 165.7L426.0 167.2L434.0 168.6L442.0 170.0L450.0 171.3L458.0 172.6L466.0 173.9L474.0 175.1L482.0 176.2L490.0 177.3L498.0 178.4L506.0 179.4L514.0 180.3L522.0 181.2L530.0 182.1L538.0 182.9L546.0 183.7L554.0 184.4L562.0 185.1L570.0 185.8L578.0 186.4L586.0 187.0L594.0 187.6L602.0 188.1L610.0 188.7L618.0 189.1L626.0 189.6"/>
  <path class="s2 dash" d="M66.0 62.7L74.0 65.7L82.0 68.7L90.0 71.7L98.0 74.8L106.0 77.8L114.0 80.8L122.0 83.8L130.0 86.8L138.0 89.8L146.0 92.8L154.0 95.8L162.0 98.8L170.0 101.8L178.0 104.8L186.0 107.9L194.0 110.9L202.0 113.9L210.0 116.9L218.0 119.9L226.0 122.9L234.0 125.9L242.0 128.9L250.0 131.9L258.0 134.9L266.0 137.9L274.0 141.0L282.0 144.0L290.0 147.0L298.0 150.0L306.0 153.0L314.0 156.0L322.0 159.0L330.0 162.0L338.0 165.0L346.0 168.0L354.0 171.0L362.0 174.0L370.0 177.1L378.0 180.1L386.0 183.1L394.0 186.1L402.0 189.1L410.0 192.1L418.0 195.1L426.0 196.4L434.0 196.4L442.0 196.4L450.0 196.4L458.0 196.4L466.0 196.4L474.0 196.4L482.0 196.4L490.0 196.4L498.0 196.4L506.0 196.4L514.0 196.4L522.0 196.4L530.0 196.4L538.0 196.4L546.0 196.4L554.0 196.4L562.0 196.4L570.0 196.4L578.0 196.4L586.0 196.4L594.0 196.4L602.0 196.4L610.0 196.4L618.0 196.4L626.0 196.4"/>
  <path class="s1" d="M66.0 62.7L146.0 92.8L226.0 122.9L306.0 153.0L386.0 182.7L466.0 196.4L546.0 196.4L626.0 196.4"/>
  <circle class="f1" cx="66.0" cy="62.7" r="4"/>
  <circle class="f1" cx="146.0" cy="92.8" r="4"/>
  <circle class="f1" cx="226.0" cy="122.9" r="4"/>
  <circle class="f1" cx="306.0" cy="153.0" r="4"/>
  <circle class="f1" cx="386.0" cy="182.7" r="4"/>
  <circle class="f1" cx="466.0" cy="196.4" r="4"/>
  <circle class="f1" cx="546.0" cy="196.4" r="4"/>
  <circle class="f1" cx="626.0" cy="196.4" r="4"/>
  <text class="t2" x="352.797" y="139.511">upper bound W/p + L</text>
  <text class="t2" x="626" y="216.394" text-anchor="end">critical path L = 433 s</text>
  <path class="edge dash" d="M421.4 200.4V260"/>
  <text class="t2" x="414.41" y="250" text-anchor="end">p = W/L = 22</text>
  <text x="157" y="80.8004">greedy schedule</text>
</svg>
<figcaption>A simulated 300-target graph with total work W = 9,413 s, scheduled greedily (longest remaining chain first). The run time follows W/p until p is close to W/L, then sticks to the critical path. At 32 workers it already equals L, so the next 96 buy nothing.</figcaption>
</figure>

Once $p$ exceeds about $W/L$, more workers barely help. The remaining lever is to shorten $L$: split a monolithic library, break long chains, or move slow end-to-end tests off the critical path.

### Remote execution (REAPI)

Hermetic build systems decompose a build into thousands of **actions**, each a fully declared (inputs, command, outputs) triple. The **Remote Execution API** (bazelbuild/remote-apis), shared by Bazel, Buck2, Pants, and others, defines:

1. **Content-Addressable Storage (CAS):** blobs keyed by digest (hash and size), deduplicated across all builds.
2. **Action Cache (AC):** maps an action digest to its result (output digests, exit code, logs).
3. **Execution service:** schedules cache-missing actions onto a worker pool.

```mermaid
sequenceDiagram
    participant C as Client (bazel / buck2)
    participant AC as Action Cache
    participant CAS as CAS
    participant E as Execution service
    participant W as Worker
    C->>AC: GetActionResult(action digest)
    alt cache hit
        AC-->>C: output digests
    else cache miss
        C->>CAS: upload missing inputs (FindMissingBlobs, BatchUpdate)
        C->>E: Execute(action digest)
        E->>W: dispatch
        W->>CAS: fetch inputs
        W->>W: run in sandbox
        W->>CAS: upload outputs
        W->>AC: store ActionResult
        E-->>C: ActionResult
    end
    C->>CAS: download top-level outputs only
```

A laptop can drive a build whose compilation runs on thousands of remote cores. The operational cost is running the farm (or buying it as a service), keeping worker images identical to the declared toolchain, and debugging actions that behave differently remotely than locally.

## Keeping the Graph Healthy

Affected analysis is only as good as the graph, and graphs degrade: every undeclared dependency is a hidden input, and every unnecessary edge enlarges the affected set of every change upstream of it.

### Visibility and module-boundary rules

Without constraints, any project can import any other and the graph drifts toward a densely connected tangle where most changes rebuild most things. **Visibility rules** declare who may depend on what, and the build fails on a forbidden edge.

```python
# Bazel BUILD file: only targets under //billing may depend on this
java_library(
    name = "internal_impl",
    srcs = glob(["impl/*.java"]),
    visibility = ["//billing:__subpackages__"],
)
```

Nx expresses the same rule with project **tags** and an ESLint rule (flat config, `eslint.config.mjs`):

```js
// eslint.config.mjs
import nx from "@nx/eslint-plugin";

export default [
  ...nx.configs["flat/base"],
  {
    files: ["**/*.ts", "**/*.tsx"],
    rules: {
      "@nx/enforce-module-boundaries": ["error", {
        depConstraints: [
          { sourceTag: "type:feature",   onlyDependOnLibsWithTags: ["type:ui", "type:util"] },
          { sourceTag: "scope:checkout", onlyDependOnLibsWithTags: ["scope:checkout", "scope:shared"] },
        ],
      }],
    },
  },
];
```

```json
{ "name": "checkout-feature", "tags": ["type:feature", "scope:checkout"] }
```

Boundary rules keep the DAG layered, stop teams reaching into each other's internals, and cap the blast radius of a low-level change.

### Single-version policy

Most large monorepos enforce a **single-version policy**: one version of each third-party dependency in the tree. It eliminates diamond conflicts and duplicate copies and makes every upgrade atomic and tested against all consumers. The cost is that upgrading a widely used dependency means fixing every consumer in one change, which is why large monorepos invest in codemods and large-scale-change tooling (Google's Rosie, for example, splits such changes into reviewable shards).

In JavaScript workspaces, pnpm and Bun [catalogs](../monorepo-tooling/#language-native-workspaces) declare each version once. Bazel resolves external dependencies with **Bzlmod** (`MODULE.bazel`) using Minimal Version Selection, producing one version per module across the graph. Bzlmod is mandatory from Bazel 9, which removed the legacy `WORKSPACE` mechanism.

### Phantom dependencies

A **phantom dependency** is imported but never declared; it resolves only because a hoisted `node_modules` happened to contain it. It is invisible to the graph, so affected analysis and caching silently ignore it, and it breaks when the hoisting changes. pnpm's isolated `node_modules` layout, Yarn Plug'n'Play, Rush's strict mode, and Bazel's sandboxing make undeclared imports fail to resolve, forcing every real edge into the declared graph.

## Code Ownership

One repository still has many owners. A `CODEOWNERS` file maps path patterns to teams; the host requests reviews from owners, and branch protection or rulesets can require their approval.

```text
# .github/CODEOWNERS - the LAST matching pattern wins
*                          @org/platform-eng
/apps/web/                 @org/web-team
/apps/web/src/checkout/    @org/checkout-team
/packages/ui-components/   @org/design-system
*.sql                      @org/data-platform
/.github/                  @org/release-eng
```

`CODEOWNERS` is path-based and flat: one owner set per file, no per-directory approval counts, and no inheritance rules beyond "last match wins". Very large repositories use hierarchical **OWNERS** files (Chromium, Google, Kubernetes via Prow), where each directory's file adds to its parents' owners and approval means an owner of every touched directory has approved. Whatever the mechanism, align ownership with graph boundaries: if each project has one owning team, the set of reviewers a change needs follows directly from the directly-changed projects, and the affected set tells you which downstream teams to notify.

## Change-Driven CI

A monorepo pipeline is driven by the change, not by the repository: compute the affected set, fan out across agents with caching, then converge on one result.

### Dynamic matrices

Because the set of jobs depends on the diff, the CI matrix is generated at runtime:

{% raw %}
```yaml
name: CI
on:
  pull_request:
    branches: [main]
jobs:
  setup:
    runs-on: ubuntu-latest
    outputs:
      apps: ${{ steps.affected.outputs.apps }}
    steps:
      - uses: actions/checkout@v7
        with: { fetch-depth: 0 }
      - uses: nrwl/nx-set-shas@v5
      - run: npm ci
      - id: affected
        run: echo "apps=$(npx nx show projects --affected --type app --json)" >> "$GITHUB_OUTPUT"

  build:
    needs: setup
    if: ${{ needs.setup.outputs.apps != '[]' }}
    strategy:
      fail-fast: false
      matrix:
        app: ${{ fromJson(needs.setup.outputs.apps) }}
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - run: npm ci
      - run: npx nx build ${{ matrix.app }} --configuration=production
```
{% endraw %}

### One required check

Branch protection needs a fixed list of required checks, but a change-driven pipeline produces a variable set of jobs (a docs-only change may run none). The standard fix is a **fan-in job** that always runs and is the only required check:

{% raw %}
```yaml
  ci-success:
    needs: [build, test, lint]
    if: always()
    runs-on: ubuntu-latest
    steps:
      - name: Fail if any needed job failed or was cancelled (skipped is fine)
        run: |
          [[ "${{ contains(needs.*.result, 'failure') }}" == "false" ]] || exit 1
          [[ "${{ contains(needs.*.result, 'cancelled') }}" == "false" ]] || exit 1
```
{% endraw %}

### Flaky tests

If $n$ independent test targets each fail spuriously with probability $f$, a run on correct code is fully green with probability $(1-f)^n \approx e^{-fn}$. At $f = 0.1\%$ and $n = 2000$ targets that is $e^{-2} \approx 0.135$: about 86% of runs on correct code fail somewhere.

<figure class="fig">
<svg viewBox="0 0 690 274" role="img" aria-label="Probability that a run with no real failure is green, against number of test targets, for three flake rates">
  <text class="th" x="14" y="18">Correct changes that pass on the first try</text>
  <path class="grid" d="M60 230.0H620"/>
  <text class="t2" x="53" y="234" text-anchor="end">0%</text>
  <path class="grid" d="M60 180.0H620"/>
  <text class="t2" x="53" y="184" text-anchor="end">25%</text>
  <path class="grid" d="M60 130.0H620"/>
  <text class="t2" x="53" y="134" text-anchor="end">50%</text>
  <path class="grid" d="M60 80.0H620"/>
  <text class="t2" x="53" y="84" text-anchor="end">75%</text>
  <path class="grid" d="M60 30.0H620"/>
  <text class="t2" x="53" y="34" text-anchor="end">100%</text>
  <path class="axis" d="M60 230H620"/>
  <text class="t2" x="60" y="248" text-anchor="middle">10</text>
  <text class="t2" x="246.667" y="248" text-anchor="middle">100</text>
  <text class="t2" x="433.333" y="248" text-anchor="middle">1,000</text>
  <text class="t2" x="620" y="248" text-anchor="middle">10,000</text>
  <text class="t2" x="340" y="268" text-anchor="middle">test targets in the run</text>
  <path class="s1" d="M60.0 30.2L66.2 30.2L72.4 30.2L78.7 30.3L84.9 30.3L91.1 30.3L97.3 30.3L103.6 30.3L109.8 30.4L116.0 30.4L122.2 30.4L128.4 30.5L134.7 30.5L140.9 30.5L147.1 30.6L153.3 30.6L159.6 30.7L165.8 30.7L172.0 30.8L178.2 30.9L184.4 30.9L190.7 31.0L196.9 31.1L203.1 31.2L209.3 31.3L215.6 31.4L221.8 31.5L228.0 31.6L234.2 31.7L240.4 31.8L246.7 32.0L252.9 32.1L259.1 32.3L265.3 32.5L271.6 32.7L277.8 32.9L284.0 33.1L290.2 33.4L296.4 33.7L302.7 34.0L308.9 34.3L315.1 34.6L321.3 35.0L327.6 35.4L333.8 35.8L340.0 36.2L346.2 36.7L352.4 37.2L358.7 37.8L364.9 38.4L371.1 39.1L377.3 39.8L383.6 40.5L389.8 41.4L396.0 42.2L402.2 43.2L408.4 44.2L414.7 45.3L420.9 46.4L427.1 47.7L433.3 49.0L439.6 50.5L445.8 52.0L452.0 53.7L458.2 55.4L464.4 57.3L470.7 59.3L476.9 61.5L483.1 63.7L489.3 66.2L495.6 68.8L501.8 71.5L508.0 74.4L514.2 77.5L520.4 80.8L526.7 84.2L532.9 87.9L539.1 91.7L545.3 95.7L551.6 99.9L557.8 104.3L564.0 108.8L570.2 113.6L576.4 118.5L582.7 123.6L588.9 128.8L595.1 134.2L601.3 139.6L607.6 145.2L613.8 150.8L620.0 156.4"/>
  <text x="591.246" y="118.414">0.01% flaky</text>
  <path class="s2" d="M60.0 32.0L66.2 32.1L72.4 32.3L78.7 32.5L84.9 32.7L91.1 32.9L97.3 33.1L103.6 33.4L109.8 33.7L116.0 34.0L122.2 34.3L128.4 34.6L134.7 35.0L140.9 35.4L147.1 35.8L153.3 36.2L159.6 36.7L165.8 37.2L172.0 37.8L178.2 38.4L184.4 39.1L190.7 39.8L196.9 40.5L203.1 41.4L209.3 42.2L215.6 43.2L221.8 44.2L228.0 45.3L234.2 46.4L240.4 47.7L246.7 49.0L252.9 50.5L259.1 52.0L265.3 53.7L271.6 55.4L277.8 57.3L284.0 59.3L290.2 61.5L296.4 63.8L302.7 66.2L308.9 68.8L315.1 71.5L321.3 74.4L327.6 77.5L333.8 80.8L340.0 84.2L346.2 87.9L352.4 91.7L358.7 95.7L364.9 99.9L371.1 104.3L377.3 108.9L383.6 113.6L389.8 118.5L396.0 123.6L402.2 128.8L408.4 134.2L414.7 139.7L420.9 145.2L427.1 150.8L433.3 156.5L439.6 162.1L445.8 167.7L452.0 173.2L458.2 178.7L464.4 183.9L470.7 189.0L476.9 193.9L483.1 198.5L489.3 202.8L495.6 206.8L501.8 210.5L508.0 213.8L514.2 216.7L520.4 219.3L526.7 221.5L532.9 223.4L539.1 225.0L545.3 226.3L551.6 227.3L557.8 228.1L564.0 228.7L570.2 229.1L576.4 229.4L582.7 229.6L588.9 229.8L595.1 229.9L601.3 229.9L607.6 230.0L613.8 230.0L620.0 230.0"/>
  <text x="427.245" y="137.95">0.1%</text>
  <path class="s3" d="M60.0 49.1L66.2 50.6L72.4 52.1L78.7 53.8L84.9 55.5L91.1 57.4L97.3 59.4L103.6 61.6L109.8 63.9L116.0 66.3L122.2 68.9L128.4 71.7L134.7 74.6L140.9 77.7L147.1 81.0L153.3 84.5L159.6 88.1L165.8 91.9L172.0 96.0L178.2 100.2L184.4 104.6L190.7 109.1L196.9 113.9L203.1 118.8L209.3 123.9L215.6 129.2L221.8 134.5L228.0 140.0L234.2 145.5L240.4 151.2L246.7 156.8L252.9 162.4L259.1 168.0L265.3 173.6L271.6 179.0L277.8 184.3L284.0 189.3L290.2 194.2L296.4 198.8L302.7 203.1L308.9 207.1L315.1 210.7L321.3 214.0L327.6 216.9L333.8 219.5L340.0 221.7L346.2 223.5L352.4 225.1L358.7 226.3L364.9 227.3L371.1 228.1L377.3 228.7L383.6 229.1L389.8 229.4L396.0 229.6L402.2 229.8L408.4 229.9L414.7 229.9L420.9 230.0L427.1 230.0L433.3 230.0L439.6 230.0L445.8 230.0L452.0 230.0L458.2 230.0L464.4 230.0L470.7 230.0L476.9 230.0L483.1 230.0L489.3 230.0L495.6 230.0L501.8 230.0L508.0 230.0L514.2 230.0L520.4 230.0L526.7 230.0L532.9 230.0L539.1 230.0L545.3 230.0L551.6 230.0L557.8 230.0L564.0 230.0L570.2 230.0L576.4 230.0L582.7 230.0L588.9 230.0L595.1 230.0L601.3 230.0L607.6 230.0L613.8 230.0L620.0 230.0"/>
  <text x="238.577" y="136.495">1%</text>
  <circle class="f2" cx="489.5" cy="203.0" r="5"/>
  <text class="t2" x="499.526" y="196.96">14%</text>
</svg>
<figcaption>Probability that a run on correct code is green, by number of targets and per-target flake rate. The marked point is the example in the text. A flake rate nobody notices in one project makes a large repository's trunk red most of the time.</figcaption>
</figure>

Retrying each failed target once turns $f$ into $f^2$ for independent flakes, which here brings the green rate from 13.5% to 99.8%. That is why retries are so tempting, and why they must be recorded: a real race condition gets the same treatment. Standard countermeasures:

- **Detect** from history: a target that both passed and failed on the same inputs (same cache key) is flaky by definition.
- **Retry** failed tests once or twice, and record retried passes as flaky signals rather than hiding them.
- **Quarantine** chronically flaky targets out of the required path, with an owner and a deadline.
- **Select tests predictively**: Meta and Google have both described models trained on historical results that choose the tests most likely to catch a given change; combined with affected analysis this cuts test cost further.

### Merge queues

When many PRs land on a busy trunk, testing each against a stale base is unsound: two PRs green in isolation can break the trunk together. A **merge queue** tests each PR against the prospective trunk, meaning the current trunk plus every PR ahead of it in the queue, and merges only if that combination passes. Queues typically **batch** PRs and **bisect** a failing batch to evict the culprit.

```mermaid
sequenceDiagram
    participant PR1
    participant PR2
    participant Q as Merge queue
    participant CI
    participant M as main
    PR1->>Q: enqueue
    PR2->>Q: enqueue
    Q->>CI: test main + PR1
    Q->>CI: test main + PR1 + PR2 (speculative)
    CI-->>Q: main + PR1 passes
    Q->>M: merge PR1
    CI-->>Q: main + PR1 + PR2 fails
    Q-->>PR2: removed from queue, author notified
```

GitHub merge queue, GitLab merge trains, and third-party services such as Mergify, Aviator and Trunk implement this; Uber's SubmitQueue added probabilistic speculation over which pending changes will pass. Because queue runs are also change-driven, affected analysis keeps each run proportional to the batch rather than the repository.

## VCS Scaling: Keeping the Working Tree Tractable

The last axis is version control. Plain Git operations like `status`, `checkout`, and `clone` scale with working-tree or history size; at millions of files and years of history they become the bottleneck. The goal is to decouple *what the repository contains* from *what is on local disk and scanned per command*.

```mermaid
flowchart TB
    R["Server: full history, all files"] --> PC["Partial clone<br/>all commits and trees; blobs on demand"]
    PC --> SC["Sparse checkout (cone mode)<br/>only chosen directories written to disk"]
    SC --> FS["fsmonitor + untracked cache<br/>status scans only changed paths"]
    FS --> WT["Developer working tree:<br/>thousands of files, fast commands"]
    R -. "alternative at the largest scale" .-> VF["Virtual filesystem<br/>(EdenFS) hydrates on first access"]
    VF -.-> WT
```

### Partial and shallow clone

```bash
# Blobless partial clone: full commit and tree history, file contents fetched lazily
git clone --filter=blob:none https://github.com/org/monorepo.git

# Git 2.49+: prefetch missing blobs in large batches instead of one at a time
git backfill --sparse

# Shallow clone: truncated history (fine for throwaway CI jobs)
git clone --depth=1 https://github.com/org/monorepo.git
```

For developers, a **blobless partial clone** is usually better than a shallow clone: `log`, `merge-base`, and affected-analysis base resolution still work, and only file contents are deferred. The cost is latency when an old blob is first needed (for example by `blame`), which `git backfill` (experimental, Git 2.49+) mitigates by fetching needed blobs in batches. A **treeless** clone (`--filter=tree:0`) is smaller still but makes history-walking commands slow; it suits CI jobs that build one commit.

### Sparse checkout

Sparse checkout writes only declared directories to disk:

```bash
git sparse-checkout set --cone apps/web packages/ui-components packages/utils
git sparse-checkout add packages/api-client     # widen later
git sparse-checkout list
```

**Cone mode** (the default since Git 2.37) restricts patterns to directory prefixes, which lets Git match in time proportional to the number of cones rather than evaluating arbitrary gitignore-style patterns against every path. Enabling the **sparse index** (`git sparse-checkout init --cone --sparse-index`, or `index.sparse=true`) also shrinks the index itself to the cone, so commands like `status` and `add` scale with the cone rather than the whole tree. A useful refinement is to derive the cone from the build graph: check out a project plus its transitive dependencies (Nx and Bazel can both list them).

### Filesystem monitor and maintenance

Without help, `git status` `lstat`s every tracked file. A **filesystem monitor** subscribes to OS change notifications so Git examines only paths that changed.

```bash
git config core.fsmonitor true        # built-in daemon: Windows, macOS; Linux since Git 2.55 (inotify)
git config core.untrackedcache true
git maintenance start                 # background prefetch, commit-graph, incremental repack
```

On Linux, the built-in daemon uses one inotify watch per directory, so very large trees may need a higher `fs.inotify.max_user_watches`; before Git 2.55, Linux users relied on Watchman through a hook. `git maintenance` keeps the commit-graph and multi-pack index current, which keeps history walks and object lookups fast as the repository grows.

### Scalar and virtual filesystems

- **Scalar**, shipped with Git since 2.38, is a one-command setup for large repositories: `scalar clone` configures a blobless partial clone, cone-mode sparse checkout (initially just the root), fsmonitor, commit-graph, multi-pack index, and scheduled background maintenance. It grew out of Microsoft's work on the Windows and Office repositories.
- **VFS for Git** (formerly GVFS) virtualized the working tree on Windows so a 300 GB repository appeared instantly and files hydrated when opened. It is in maintenance mode, and Microsoft recommends Scalar for new deployments.
- **Sapling and EdenFS** (Meta, open-sourced 2022) pair a Mercurial-derived client with a virtual filesystem that fetches file contents lazily and answers `status` from its own change journal. Google's Piper with CitC workspaces is a proprietary system in the same design space.

```bash
scalar clone https://github.com/org/monorepo.git     # creates monorepo/src as the worktree
cd monorepo/src
git sparse-checkout set apps/web packages/ui-components
```

| Technique | Reduces | Cost | Typical use |
|---|---|---|---|
| Blobless partial clone | Clone size and time | Lazy fetch latency for old blobs | Developer clones |
| Treeless / shallow clone | Clone size further | Slow or unavailable history | Single-commit CI jobs |
| Cone sparse checkout + sparse index | Disk, checkout and status time | Must manage the cone | Developers on a subset |
| fsmonitor + untracked cache | `status` and `add` latency | Daemon, inotify limits on Linux | Any large working tree |
| Scalar | Setup effort for all of the above | Opinionated defaults | Large Git monorepos |
| Virtual filesystem (EdenFS) | Everything local, down to on-access | Custom VCS and daemon | Meta-scale repositories |

## See also

- [Monorepos & Builds](../monorepo/): the trade-off, adoption and migration
- [Tooling & Build Systems](../monorepo-tooling/): the tools compared, with cache security
- [CI/CD Platforms & Pipeline Design](../../technology/ci-cd/platforms-and-pipelines.html): job graphs, sharding and caching in any repository
- [Git Protocols & Performance](../../technology/git/protocols-and-performance.html): what partial clone and the commit-graph do underneath
- References: [Remote Execution API](https://github.com/bazelbuild/remote-apis), [bazel-diff](https://github.com/Tinder/bazel-diff), [target-determinator](https://github.com/bazel-contrib/target-determinator), [Scalar](https://git-scm.com/docs/scalar), [Sapling](https://sapling-scm.com)
