---
layout: docs
title: "Monorepos: Tooling & Build Systems"
permalink: /docs/advanced/monorepo-tooling/
description: "Nx, Turborepo, moon, Lerna, Rush, Bazel, Buck2 and Pants compared: how each finds the project graph, how far to trust its cache, and how to choose."
---

A monorepo tool answers one question quickly: given this change, what has to run again? The tools differ in how they learn the dependency graph and how far you can trust the answer. This page sorts them into three tiers, shows current configuration for each, and ends with a way to choose. Versions were checked in December 2026.

## Why Tooling Matters

Without a graph-aware tool, every CI run rebuilds and retests everything, and nobody can tell what a change will break. Monorepo tools do three things:

1. **Build the project graph.** They find projects and the dependencies between them, either from explicit build files or by reading manifests and imports.
2. **Schedule tasks over the graph.** They run `build`, `test`, and `lint` in dependency order, run independent tasks in parallel, and run only the projects a change affects.
3. **Cache results by content.** They hash each task's inputs and reuse the stored outputs when the hash matches, locally or from a cache shared by the whole team and CI fleet.

The third step is where tools differ most. A cached result is correct only if the hash covers everything the task read, and the two families handle that differently:

<figure class="fig fig--wide">
<svg viewBox="0 0 736 240" role="img" aria-label="Two diagrams: a task runner lets a build read an undeclared config file, a sandbox makes that read fail">
  <defs><marker id="hi-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="20" y="20">Task runner: reads anything on disk</text>
  <rect class="box" x="20" y="34" width="150" height="96" rx="6"/>
  <text class="t2" x="32" y="54">declared inputs</text>
  <text class="tm" x="32" y="77">src/**</text>
  <text class="tm" x="32" y="97">package.json</text>
  <text class="tm" x="32" y="117">tsconfig.json</text>
  <rect class="w2" x="20" y="146" width="150" height="44" rx="6"/>
  <text class="t2" x="32" y="164">not declared</text>
  <text class="tm" x="32" y="181">config/app.yaml</text>
  <rect class="hot" x="232" y="64" width="120" height="50" rx="6"/>
  <text class="th" x="292" y="85" text-anchor="middle">task</text>
  <text class="t2" x="292" y="103" text-anchor="middle">build</text>
  <path class="edge" d="M170 88H231" marker-end="url(#hi-a)"/>
  <path class="s2 dash" d="M170 168H292V115" marker-end="url(#hi-a)"/>
  <text class="t2" x="232" y="190" text-anchor="middle">read, but not hashed</text>
  <text class="th" x="384" y="20">Sandbox: sees declared inputs only</text>
  <rect class="box" x="384" y="34" width="150" height="96" rx="6"/>
  <text class="t2" x="396" y="54">declared inputs</text>
  <text class="tm" x="396" y="77">src/**</text>
  <text class="tm" x="396" y="97">package.json</text>
  <text class="tm" x="396" y="117">tsconfig.json</text>
  <rect class="w2" x="384" y="146" width="150" height="44" rx="6"/>
  <text class="t2" x="396" y="164">not declared</text>
  <text class="tm" x="396" y="181">config/app.yaml</text>
  <rect class="hot" x="596" y="64" width="120" height="50" rx="6"/>
  <text class="th" x="656" y="85" text-anchor="middle">task</text>
  <text class="t2" x="656" y="103" text-anchor="middle">build</text>
  <path class="edge" d="M534 88H595" marker-end="url(#hi-a)"/>
  <path class="s2 dash" d="M534 168H580"/>
  <text class="th" x="585" y="175">✕</text>
  <text class="t2" x="602" y="173">no such file:</text>
  <text class="t2" x="602" y="190">the build fails</text>
  <text class="t2" x="20" y="226">Edit app.yaml: same key, stale output restored.</text>
  <text class="t2" x="384" y="226">Declare app.yaml, and edits to it change the key.</text>
</svg>
<figcaption>The bug that makes a shared cache untrustworthy. On the left the build succeeds today and serves a wrong result next month. On the right it fails on day one.</figcaption>
</figure>

## The Tool Landscape

Monorepo tools fall into three tiers that overlap:

| Tier | Tools | What it gives you | How it gets the graph |
|------|-------|-------------------|-----------------------|
| Workspace managers | npm/pnpm/Yarn/Bun workspaces, Cargo, Go, uv, Gradle | Linking, one lockfile, shared installs | Package manifests |
| Task orchestrators | Nx, Turborepo, moon, Lerna, Rush | Affected runs, parallel scheduling, task caching | Manifests + config (+ imports for Nx) |
| Hermetic build systems | Bazel, Buck2, Pants | Sandboxed, reproducible, polyglot builds with remote execution | Explicit BUILD files (Pants infers most of them) |

The tiers stack. A typical JavaScript/TypeScript monorepo runs pnpm workspaces with Turborepo or Nx on top. Rush wraps pnpm. Bazel's `rules_js` reads the pnpm lockfile. In practice you choose a workspace manager and then decide whether to add an orchestrator or move to a hermetic system.

## Task Orchestrators

### Nx

Nx is a build platform from Nrwl, the company that also maintains Lerna. It builds the project graph from `package.json`/`project.json` files and **plugins** that infer targets from tool configs. For example, `@nx/vite/plugin` sees a `vite.config.ts` and creates `build`, `test`, and `serve` targets without any per-project configuration. It then runs cacheable targets on affected projects only.

Caching is set per target with `cache: true`, and **named inputs** define what gets hashed (the older `tasksRunnerOptions`/`cacheableOperations` keys are gone). Two changes in Nx 24 (October 2026) matter for correctness:

- **`nx affected` selects tasks, not whole projects.** A pull request that edits only a spec file runs that project's `test` and skips its `build`. Workspaces upgraded from older versions keep the old behavior through `affected.legacy: true` until it is removed. `--explain` shows why a task was selected.
- **Ultracache**, an Nx Cloud feature, records the files each task reads on Nx Cloud workers and hashes later CI runs from that recording instead of from the hand-written `inputs`. Runs outside CI, and workspaces that never run on those workers, still hash declared inputs, so the declarations below still matter.

`nx.json`:

```json
{
  "$schema": "./node_modules/nx/schemas/nx-schema.json",
  "defaultBase": "main",
  "namedInputs": {
    "default": ["{projectRoot}/**/*", "sharedGlobals"],
    "production": ["default", "!{projectRoot}/**/*.spec.ts"],
    "sharedGlobals": ["{workspaceRoot}/tsconfig.base.json"]
  },
  "targetDefaults": {
    "build": {
      "dependsOn": ["^build"],
      "inputs": ["production", "^production"],
      "outputs": ["{projectRoot}/dist"],
      "cache": true
    },
    "test": {
      "inputs": ["default", "^production"],
      "cache": true
    }
  },
  "plugins": [
    { "plugin": "@nx/vite/plugin", "options": { "buildTargetName": "build" } }
  ]
}
```

`^production` means "the `production` inputs of every upstream dependency". This is how a change to a library's source invalidates the cached builds of its consumers.

```bash
nx affected -t test lint          # only tasks affected by the diff vs defaultBase
nx run-many -t build --parallel=4 # every project
nx graph                          # interactive project-graph viewer
npx nx connect                    # attach the workspace to Nx Cloud (remote cache, workers)
```

Nx Cloud provides the remote cache. **Nx Cloud workers** (formerly Nx Agents) spread tasks across CI machines. Nx also enforces **module boundaries**: a lint rule rejects imports that break tag-based dependency constraints.

**Best for:** JS/TS-centered organizations that want code generators, inferred configuration, enforced boundaries, and managed CI distribution. Nx also has plugins for Gradle, Maven, .NET, Go, and Rust.

### Turborepo

Turborepo is Vercel's task runner for JS/TS workspaces, written in Rust. It adds almost no project model of its own: packages come from the package manager's workspaces and tasks come from `package.json` scripts. `turbo.json` only declares how tasks relate to each other and what they produce.

Turborepo 2.0 (2024) renamed the top-level `pipeline` key to `tasks`. Configs that still use `pipeline` are v1 syntax. Later 2.x releases added `--affected` (2.1) and a stable `turbo query` (2.9), which exposes the package and task graph and replaces the deprecated `turbo-ignore`. Version 2.11 (September 2026) can discover Cargo, uv and Go workspaces in the same task graph; that support is experimental and behind `futureFlags`.

`turbo.json`:

```json
{
  "$schema": "https://turborepo.dev/schema.json",
  "tasks": {
    "build": {
      "dependsOn": ["^build"],
      "outputs": ["dist/**", ".next/**", "!.next/cache/**"]
    },
    "test": {
      "dependsOn": ["build"],
      "inputs": ["$TURBO_DEFAULT$", "!README.md"]
    },
    "lint": {},
    "dev": { "cache": false, "persistent": true }
  }
}
```

`^build` means "the `build` task of every workspace dependency must finish first". `$TURBO_DEFAULT$` is the default input set (all git-tracked files in the package), and the other entries adjust it.

```bash
turbo run build test                   # whole repo, cached
turbo run test --affected              # packages changed vs the base branch, plus dependents
turbo run test --filter=...[origin/main]  # same idea with explicit filter syntax
turbo query affected                   # JSON list of affected packages/tasks for CI scripting
```

**Best for:** JS/TS teams that want fast affected builds and remote caching with minimal configuration and no new project model.

### moon

[moon](https://moonrepo.dev) is a Rust-based orchestrator. It sits between Turborepo's minimalism and Bazel's rigor. Projects and tasks are declared in `moon.yml` files. Its distinguishing feature is **toolchain management**: moon pins and installs the exact Node.js, Bun, Rust, Python, or Go version each project uses, so every laptop and CI agent runs the same toolchain. moon 2.0 was released in February 2026; its toolchains are WASM plugins, configured in `.moon/toolchains.yml`.

**Best for:** multi-language web-ecosystem repos that want reproducible toolchains without adopting a hermetic build system.

### Lerna

Lerna was the original JS monorepo tool. Its focus is **versioning and publishing** many packages to a registry. Nrwl maintains it, and it delegates task running and caching to Nx. v7 (2023) removed `lerna bootstrap`, so linking is always the package manager's job. v10 (July 2026) ships as ESM only, needs Node.js 22.13 or later, and makes CI publishing fail when the checkout is behind the remote.

`lerna.json`:

```json
{
  "$schema": "node_modules/lerna/schemas/lerna-schema.json",
  "version": "independent",
  "npmClient": "pnpm",
  "command": {
    "version": { "conventionalCommits": true, "message": "chore(release): publish" }
  }
}
```

```bash
lerna run test --since origin/main   # affected run (Nx-powered)
lerna version && lerna publish from-git
```

**Best for:** library and SDK repositories whose main job is publishing packages. For publishing alone, [Changesets](https://github.com/changesets/changesets) is a widely used lighter-weight option that works with any orchestrator.

### Rush

Rush is Microsoft's monorepo manager (part of Rush Stack). It emphasizes **dependency hygiene** and governance for large JS/TS repositories:

- It installs with pnpm into a single shared lockfile and blocks **phantom dependencies**, where code imports a package it never declared.
- **Subspaces** split one huge lockfile into several, so teams can upgrade dependencies independently.
- **Cobuilds** share an incremental build across multiple CI machines.
- A build cache, policy plugins, and approved-package lists support governance.

`rush.json` (excerpt; pin the Rush and pnpm versions your repository actually uses):

```json
{
  "rushVersion": "5.183.0",
  "pnpmVersion": "10.x.x",
  "projects": [
    { "packageName": "@myorg/core", "projectFolder": "libraries/core" },
    { "packageName": "@myorg/app",  "projectFolder": "apps/main-app" }
  ]
}
```

**Best for:** large, governed JS/TS repositories where strict dependency validation and deterministic installs matter more than zero-config convenience.

## Hermetic Build Systems

Hermetic build systems require every **action** to declare its exact inputs and outputs, and they run it in a sandbox meant to hide everything else. An action is a single compiler or test invocation, which is much smaller than a whole task. Undeclared inputs can't leak in, so a cache key built from declared inputs can be trusted. That property is what makes it safe to share caches between machines and to run actions on remote workers. See [Remote Execution](../monorepo-scaling/#remote-execution-reapi).

### Bazel

Bazel is the open-source version of Google's internal Blaze. It supports Go, Java/Kotlin, C++, Python, JS/TS, Rust, and more through rule sets. **Bazel 9 (January 2026, LTS)** removed the legacy `WORKSPACE` mechanism entirely: external dependencies are declared only in `MODULE.bazel` (Bzlmod) and resolved from the [Bazel Central Registry](https://registry.bazel.build). Bazel 9 also finished moving the built-in language rules out of the core binary. The C++ rules, for example, now live in `rules_cc`. JavaScript now uses Aspect's `rules_js`, which replaced the older `rules_nodejs` and its `@npm//lodash`-style labels.

`MODULE.bazel`:

```python
module(name = "my_monorepo")

bazel_dep(name = "aspect_rules_js", version = "3.6.1")

npm = use_extension("@aspect_rules_js//npm:extensions.bzl", "npm")
npm.npm_translate_lock(name = "npm", pnpm_lock = "//:pnpm-lock.yaml")
use_repo(npm, "npm")
```

`packages/core/BUILD.bazel`:

```python
load("@aspect_rules_js//js:defs.bzl", "js_library")

js_library(
    name = "core",
    srcs = glob(["src/**/*.js"]),
    deps = [
        "//packages/utils",
        "//:node_modules/lodash",   # linked by npm_link_all_packages in the root BUILD
    ],
    visibility = ["//apps:__subpackages__"],
)
```

`visibility` is enforced at build time. A target outside `//apps/...` that depends on `core` fails to build. This is Bazel's form of the module boundaries Nx enforces with lint rules.

```bash
bazel build //...                                        # everything
bazel test //packages/...                                # a subtree
bazel query 'rdeps(//..., //packages/utils:utils)'       # everything that depends on utils
```

**Best for:** polyglot organizations that need reproducible builds, remote execution, and correctness guarantees worth a steep configuration and learning cost.

### Buck2

Buck2 is Meta's build system. It was written from scratch in Rust and open-sourced in 2023. Like Bazel it uses BUILD files and Starlark rules, but all rules, including the language rules, are written in Starlark rather than built into the core. Its execution engine is a single incremental computation graph designed for parallelism, and it was built from the start for remote execution over the same REAPI protocol Bazel uses.

**Best for:** teams that want Bazel-class hermeticity with a faster engine and are comfortable with a smaller ecosystem of open-source rules.

### Pants

Pants (v2) is a hermetic build system written in Rust and Python. Its main advantage is **dependency inference**: it reads `import` statements to build most of the graph, so BUILD files stay small. `pants tailor` generates them. It has strong support for Python, and also supports Go, JVM languages, Shell, Docker, and Helm, with remote caching and execution over REAPI.

```bash
pants tailor ::                                              # generate BUILD targets
pants --changed-since=origin/main --changed-dependents=transitive test
```

**Best for:** Python-heavy or mixed-language teams that want hermetic builds without writing the whole graph by hand.

## Language-Native Workspaces

Every major ecosystem ships a workspace feature. Workspaces link local packages together and usually share one lockfile (Go is the exception: each module keeps its own `go.sum`). That is enough for a small monorepo.

| Ecosystem | Mechanism | Declared in |
|-----------|-----------|-------------|
| npm / Yarn / Bun | `workspaces` array | root `package.json` |
| pnpm | `packages` list, `workspace:` protocol | `pnpm-workspace.yaml` |
| Rust | `[workspace] members` | root `Cargo.toml` |
| Go | multi-module workspace (Go 1.18+) | `go.work` |
| Python (uv) | `[tool.uv.workspace] members` | root `pyproject.toml` |
| JVM | multi-project / multi-module builds | `settings.gradle(.kts)` / parent `pom.xml` |

**Catalogs** address version drift in JS workspaces: dozens of `package.json` files each pinning a slightly different version of the same package. pnpm (since 9.5) and Bun (since 1.2.14) let you declare a version once and refer to it with `catalog:`:

```yaml
# pnpm-workspace.yaml
packages:
  - "packages/*"
  - "apps/*"
catalog:
  react: ^19.0.0
  typescript: ^5.9.0
```

```json
{ "dependencies": { "react": "catalog:", "@org/utils": "workspace:*" } }
```

`workspace:*` resolves an internal dependency to the source in the tree. When the package is published, pnpm rewrites it to a real version range.

## Feature Comparison

| Tool | Languages | Graph source | Remote cache | Distributed / remote execution | Hermetic |
|------|-----------|--------------|--------------|--------------------------------|----------|
| Turborepo | JS/TS; Rust, Python, Go experimental | Workspaces + `turbo.json` | Yes (Vercel or self-hosted API) | No | No |
| Nx | JS/TS first; Gradle, Maven, .NET, Go, Rust plugins | Manifests + plugin inference + imports | Yes (Nx Cloud) | Task-level (Nx Cloud workers) | No (Ultracache *records* file reads in CI) |
| moon | JS/TS, Rust, Python, Go, Bun, more | `moon.yml` + manifests | Yes (REAPI-compatible) | No | No (pinned toolchains) |
| Lerna | JS/TS | Workspaces (via Nx) | Via Nx | Via Nx | No |
| Rush | JS/TS | `rush.json` | Yes (cloud storage) | Cobuilds (task-level) | No (strict installs) |
| Bazel | Polyglot | Explicit BUILD files | Yes (REAPI) | Action-level (REAPI) | Yes |
| Buck2 | Polyglot | Explicit BUILD files | Yes (REAPI) | Action-level (REAPI) | Yes |
| Pants | Polyglot, Python-first | Inferred from imports | Yes (REAPI) | Action-level (REAPI) | Yes |

How to read the table:

- **Graph trust.** Orchestrators infer the graph cheaply. Their cache is correct only if the hashed inputs match what tasks really read, whether you declare them or, with Ultracache, a tracer records them. Hermetic tools make an undeclared input a build error. Their guarantee depends on the sandbox: Bazel's local sandbox still exposes parts of the host system, and Pants runs actions in a temporary directory unless they go remote or into a container.
- **Granularity.** Task-level distribution (Nx Cloud workers, Rush cobuilds) sends whole `build`/`test` tasks to CI machines. Action-level remote execution (Bazel, Buck2, Pants) sends individual compiler and test invocations to a worker farm, which is finer-grained and scales further but needs a hermetic graph.
- **Language scope.** Only the hermetic tier treats every language as a peer. The JS orchestrators have added other languages through plugins, but their model still centers on `package.json`.

### Equivalent Commands

| Intent | Nx | Turborepo | Bazel | Pants |
|--------|----|-----------|-------|-------|
| Test what changed | `nx affected -t test` | `turbo run test --affected` | [bazel-diff](../monorepo-scaling/#affected-target-analysis) then `bazel test` | `pants --changed-since=main --changed-dependents=transitive test` |
| Run everywhere | `nx run-many -t test` | `turbo run test` | `bazel test //...` | `pants test ::` |
| Visualize graph | `nx graph` | `turbo query` / `--graph` | `bazel query --output=graph` | `pants dependencies` |

## Remote Caching

Remote caching lets a team and its CI fleet avoid rebuilding the same artifact twice. It works the same way in every tool. The task's inputs are hashed: source files, resolved dependency versions, the command, relevant environment variables, and the hashes of upstream tasks. That hash is the cache key. On a hit, the outputs and logs are replayed. On a miss, the task runs and uploads its outputs under the key. The full mechanism, and how to measure hit rates, is covered in [Computation Caching](../monorepo-scaling/#computation-caching-build-once-ever).

```bash
# Turborepo: Vercel-hosted
turbo login && turbo link
# Turborepo: self-hosted server implementing the Remote Cache API
export TURBO_API="https://cache.internal.example.com" TURBO_TEAM="myteam" TURBO_TOKEN="..."

# Nx: Nx Cloud
npx nx connect
```

```text
# .bazelrc: any REAPI-compatible cache or build farm
build --remote_cache=grpcs://cache.internal.example.com
build --remote_upload_local_results=false       # developers read only
build:ci --remote_upload_local_results=true     # trusted CI writes
build:rbe --remote_executor=grpcs://rbe.internal.example.com
```

### Correctness and Security Pitfalls

A shared cache is only as trustworthy as its keys and its write path:

- **Undeclared inputs.** The figure above. Environment variables cause it as often as files. Turborepo's strict environment mode, which hides undeclared variables from tasks, and Nx's Ultracache both help.
- **Non-deterministic outputs.** Timestamps, absolute paths, or hostnames embedded in artifacts make otherwise identical builds differ. Use `SOURCE_DATE_EPOCH` and deterministic bundler settings.
- **Toolchain skew.** Artifacts from a different compiler or Node.js version can be replayed unless the toolchain is part of the key. Pin toolchains (Bazel toolchains, moon, `.nvmrc` plus Corepack) and hash them.
- **Cache poisoning.** If jobs on untrusted pull-request branches can write to the cache that `main` reads, an attacker can upload a malicious artifact under a legitimate key. The key matches because the source is unchanged; what the attacker altered is the CI workflow, which is not part of the key. Nx disclosed this class of attack as **CVE-2025-36852 ("CREEP")**, and in May 2026 deprecated its bucket-backed cache packages (`@nx/s3-cache`, `@nx/gcs-cache`, `@nx/azure-cache`, `@nx/shared-fs-cache`) because one read-write credential covering the whole bucket cannot be made safe.

<figure class="fig">
<svg viewBox="0 0 730 220" role="img" aria-label="Pull-request jobs write to a per-branch cache scope and only read the trunk scope; trunk jobs write the trunk scope; release builds read the trunk scope only">
  <defs><marker id="tr-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="w2" x="20" y="40" width="170" height="56" rx="6"/>
  <text class="th" x="105" y="64" text-anchor="middle">Pull-request job</text>
  <text class="t2" x="105" y="83" text-anchor="middle">runs unreviewed code</text>
  <rect class="w1" x="20" y="150" width="170" height="56" rx="6"/>
  <text class="th" x="105" y="174" text-anchor="middle">Trunk job</text>
  <text class="t2" x="105" y="193" text-anchor="middle">runs reviewed code</text>
  <rect class="box" x="300" y="40" width="150" height="56" rx="6"/>
  <text class="th" x="375" y="64" text-anchor="middle">PR scope</text>
  <text class="t2" x="375" y="83" text-anchor="middle">one per branch</text>
  <rect class="hot" x="300" y="150" width="150" height="56" rx="6"/>
  <text class="th" x="375" y="174" text-anchor="middle">Trunk scope</text>
  <text class="t2" x="375" y="193" text-anchor="middle">trusted artifacts</text>
  <rect class="box" x="560" y="95" width="150" height="56" rx="6"/>
  <text class="th" x="635" y="119" text-anchor="middle">Release build</text>
  <text class="t2" x="635" y="138" text-anchor="middle">developers, deploys</text>
  <path class="edge" d="M190 68H299" marker-end="url(#tr-a)"/>
  <text class="t2" x="245" y="60" text-anchor="middle">read, write</text>
  <path class="edge" d="M190 178H299" marker-end="url(#tr-a)"/>
  <text class="t2" x="245" y="199" text-anchor="middle">read, write</text>
  <path class="edge dash" d="M300 158L180 97" marker-end="url(#tr-a)"/>
  <text class="t2" x="262" y="122">read only</text>
  <path class="edge" d="M450 178L559 136" marker-end="url(#tr-a)"/>
  <text class="t2" x="520" y="177">read only</text>
</svg>
<figcaption>Arrows show what may flow where. No path leads from a pull-request job to the scope that releases read. A single shared read-write token collapses the two scopes into one.</figcaption>
</figure>

Signing artifacts (Turborepo's `remoteCache.signature` with `TURBO_REMOTE_CACHE_SIGNATURE_KEY`) helps only if untrusted jobs do not hold the signing key.

## Choosing a Tool

Language mix decides most of it, then scale, then whether your main job is building applications or publishing packages.

```mermaid
flowchart TD
    start{"Languages beyond<br/>JS/TS in the<br/>same build graph?"}
    start -- No --> size{"Early-stage or<br/>few packages?"}
    size -- Yes --> ws["Workspaces only<br/>(add an orchestrator later)"]
    size -- No --> pub{"Main job is<br/>publishing packages?"}
    pub -- Yes --> lerna["Lerna or Changesets<br/>+ an orchestrator"]
    pub -- No --> gov{"Strict dependency<br/>governance at<br/>very large scale?"}
    gov -- Yes --> rush["Rush"]
    gov -- No --> gen{"Want generators,<br/>boundaries, managed<br/>CI distribution?"}
    gen -- Yes --> nx["Nx"]
    gen -- No --> turbo["Turborepo"]
    start -- Yes --> herm{"Need hermetic builds<br/>/ remote execution?"}
    herm -- No --> moonnx["moon, or Nx<br/>with language plugins"]
    herm -- Yes --> py{"Python-heavy,<br/>want inferred graph?"}
    py -- Yes --> pants["Pants"]
    py -- No --> bb["Bazel<br/>(or Buck2)"]
```

### Cost of Adoption

| Factor | Workspaces / Turborepo | Nx / moon / Rush | Bazel / Buck2 / Pants |
|--------|------------------------|------------------|------------------------|
| Migration effort | An afternoon | Days to weeks | Months for a large codebase (every target needs BUILD rules; Pants infers most of them) |
| Operational surface | Optional hosted cache | Hosted cache/agents or self-hosted | Remote cache and execution farm you run and secure, or a commercial provider |
| Learning curve | `package.json` scripts | A tool-specific project model | Starlark, hermeticity, toolchain rules |
| Reversibility | High | Moderate | Low: a large, sticky investment |

Start with the most reversible step that solves today's problem. Workspaces plus Turborepo or Nx covers most JS/TS repositories. Move to a hermetic system when language mix, cache correctness, or build scale forces it. Hermetic migrations are usually done incrementally, one language or subtree at a time.

## See also

- [Monorepos & Builds](../monorepo/): the trade-off against many repositories, and how to migrate
- [Scaling & Engineering](../monorepo-scaling/): affected analysis, caching and remote execution in depth
- [Please Build](../../technology/please-build.html): a smaller Bazel-style system, covered end to end
- Tool documentation: [Nx](https://nx.dev), [Turborepo](https://turborepo.dev), [moon](https://moonrepo.dev), [Lerna](https://lerna.js.org), [Rush](https://rushjs.io), [Bazel](https://bazel.build), [Buck2](https://buck2.build), [Pants](https://www.pantsbuild.org)
