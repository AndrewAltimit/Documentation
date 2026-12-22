---
layout: docs
title: "Git: Branching Strategies"
description: "GitHub Flow, GitLab Flow, Git Flow and trunk-based development compared, and when to merge, rebase or squash."
permalink: /docs/technology/branching.html
---

A **branching strategy** is a team's agreement about where unfinished work lives and how it reaches production. This page explains the cost that every strategy is trying to control, helps you choose among the four common ones, and then covers the decision they all share: merge, rebase or squash. Feature flags, branch protection, merge queues and release branches are in [Advanced Branching](advanced-branching-techniques.html).

## Overview

Every strategy trades between two things:

- **Integration cost.** The longer two lines of work stay apart, the more they collide when they meet.
- **Release control.** A separate branch lets you stabilise, version and patch one release while other work continues.

Long-lived branches buy release control and pay in integration cost. That cost does not grow in a straight line. If you change $rT$ files in $T$ days while $n$ colleagues change $nrT$, the expected number of files you both touched, out of $F$ active ones, is

$$
\frac{(rT)(nrT)}{F} = \frac{n r^2 T^2}{F}.
$$

<figure class="fig">
<svg viewBox="0 0 710 296" role="img" aria-label="Probability that a branch overlaps with others, against branch lifetime, for 3, 10 and 30 colleagues.">
<path class="grid" d="M60 250.0H690"/>
<text x="52" y="254" class="t2" text-anchor="end">0%</text>
<path class="grid" d="M60 193.5H690"/>
<text x="52" y="197.5" class="t2" text-anchor="end">25%</text>
<path class="grid" d="M60 137.0H690"/>
<text x="52" y="141" class="t2" text-anchor="end">50%</text>
<path class="grid" d="M60 80.5H690"/>
<text x="52" y="84.5" class="t2" text-anchor="end">75%</text>
<path class="grid" d="M60 24.0H690"/>
<text x="52" y="28" class="t2" text-anchor="end">100%</text>
<text x="60" y="268" class="t2" text-anchor="middle">0</text>
<text x="123" y="268" class="t2" text-anchor="middle">1</text>
<text x="186" y="268" class="t2" text-anchor="middle">2</text>
<text x="249" y="268" class="t2" text-anchor="middle">3</text>
<text x="312" y="268" class="t2" text-anchor="middle">4</text>
<text x="375" y="268" class="t2" text-anchor="middle">5</text>
<text x="438" y="268" class="t2" text-anchor="middle">6</text>
<text x="501" y="268" class="t2" text-anchor="middle">7</text>
<text x="564" y="268" class="t2" text-anchor="middle">8</text>
<text x="627" y="268" class="t2" text-anchor="middle">9</text>
<text x="690" y="268" class="t2" text-anchor="middle">10</text>
<path class="axis" d="M60 250H690"/>
<text x="375" y="288" class="t2" text-anchor="middle">Branch lifetime (working days)</text>
<text x="60" y="14" class="t2">Chance that someone else changed one of your files</text>
<path class="s1" d="M60.0 250.0L67.9 248.3L75.8 243.3L83.6 235.2L91.5 224.4L99.4 211.4L107.2 196.5L115.1 180.5L123.0 163.8L130.9 147.1L138.8 130.8L146.6 115.2L154.5 100.7L162.4 87.6L170.2 76.0L178.1 65.8L186.0 57.1L193.9 49.9L201.8 43.9L209.6 39.1L217.5 35.3L225.4 32.3L233.2 30.0L241.1 28.3L249.0 27.0L256.9 26.1L264.8 25.4L272.6 25.0L280.5 24.6L288.4 24.4L296.2 24.3L304.1 24.2L312.0 24.1L319.9 24.1L327.8 24.0L335.6 24.0L343.5 24.0L351.4 24.0L359.2 24.0L367.1 24.0L375.0 24.0L382.9 24.0L390.8 24.0L398.6 24.0L406.5 24.0L414.4 24.0L422.2 24.0L430.1 24.0L438.0 24.0L445.9 24.0L453.8 24.0L461.6 24.0L469.5 24.0L477.4 24.0L485.2 24.0L493.1 24.0L501.0 24.0L508.9 24.0L516.8 24.0L524.6 24.0L532.5 24.0L540.4 24.0L548.2 24.0L556.1 24.0L564.0 24.0L571.9 24.0L579.8 24.0L587.6 24.0L595.5 24.0L603.4 24.0L611.2 24.0L619.1 24.0L627.0 24.0L634.9 24.0L642.8 24.0L650.6 24.0L658.5 24.0L666.4 24.0L674.2 24.0L682.1 24.0L690.0 24.0"/>
<text x="172" y="60" class="th" text-anchor="end">30 colleagues</text>
<path class="s2" d="M60.0 250.0L67.9 249.4L75.8 247.8L83.6 245.0L91.5 241.1L99.4 236.3L107.2 230.5L115.1 223.9L123.0 216.6L130.9 208.6L138.8 200.0L146.6 191.0L154.5 181.7L162.4 172.1L170.2 162.5L178.1 152.8L186.0 143.2L193.9 133.7L201.8 124.5L209.6 115.7L217.5 107.1L225.4 99.0L233.2 91.4L241.1 84.2L249.0 77.5L256.9 71.4L264.8 65.7L272.6 60.5L280.5 55.8L288.4 51.6L296.2 47.8L304.1 44.5L312.0 41.5L319.9 38.9L327.8 36.6L335.6 34.6L343.5 32.9L351.4 31.4L359.2 30.1L367.1 29.0L375.0 28.1L382.9 27.4L390.8 26.7L398.6 26.2L406.5 25.8L414.4 25.4L422.2 25.1L430.1 24.9L438.0 24.7L445.9 24.6L453.8 24.4L461.6 24.3L469.5 24.3L477.4 24.2L485.2 24.2L493.1 24.1L501.0 24.1L508.9 24.1L516.8 24.1L524.6 24.0L532.5 24.0L540.4 24.0L548.2 24.0L556.1 24.0L564.0 24.0L571.9 24.0L579.8 24.0L587.6 24.0L595.5 24.0L603.4 24.0L611.2 24.0L619.1 24.0L627.0 24.0L634.9 24.0L642.8 24.0L650.6 24.0L658.5 24.0L666.4 24.0L674.2 24.0L682.1 24.0L690.0 24.0"/>
<text x="240.1" y="110.396" class="th">10 colleagues</text>
<path class="s3" d="M60.0 250.0L67.9 249.8L75.8 249.3L83.6 248.5L91.5 247.3L99.4 245.8L107.2 244.0L115.1 241.8L123.0 239.4L130.9 236.7L138.8 233.7L146.6 230.4L154.5 226.9L162.4 223.1L170.2 219.1L178.1 214.9L186.0 210.5L193.9 206.0L201.8 201.2L209.6 196.4L217.5 191.4L225.4 186.4L233.2 181.2L241.1 176.0L249.0 170.7L256.9 165.4L264.8 160.1L272.6 154.8L280.5 149.5L288.4 144.3L296.2 139.1L304.1 133.9L312.0 128.9L319.9 123.9L327.8 119.0L335.6 114.2L343.5 109.5L351.4 104.9L359.2 100.5L367.1 96.2L375.0 92.1L382.9 88.1L390.8 84.2L398.6 80.5L406.5 76.9L414.4 73.5L422.2 70.2L430.1 67.1L438.0 64.1L445.9 61.3L453.8 58.7L461.6 56.1L469.5 53.7L477.4 51.5L485.2 49.4L493.1 47.4L501.0 45.5L508.9 43.8L516.8 42.1L524.6 40.6L532.5 39.2L540.4 37.9L548.2 36.6L556.1 35.5L564.0 34.5L571.9 33.5L579.8 32.6L587.6 31.8L595.5 31.0L603.4 30.4L611.2 29.7L619.1 29.2L627.0 28.6L634.9 28.2L642.8 27.7L650.6 27.3L658.5 27.0L666.4 26.6L674.2 26.4L682.1 26.1L690.0 25.9"/>
<text x="403.9" y="98.6868" class="th">3 colleagues</text>
</svg>
<figcaption>A deliberately simple model: everyone changes 4 files a day, spread evenly over 1,000 active files. Real changes cluster in hot files, so real curves are steeper. The shape is the point: the risk grows with the <em>square</em> of the lifetime.</figcaption>
</figure>

The chance of at least one overlap is $1-e^{-x}$, where $x$ is that number. With 10 colleagues it is 15% for a one-day branch, 47% for two days and 98% for five. Splitting a five-day branch into five one-day branches also cuts the *expected number* of overlaps for the same work by a factor of five, from 4.0 to 5 × 0.16 = 0.8. This is the argument for small, frequent merges, and it applies whichever strategy you choose.

| | GitHub Flow | GitLab Flow | Git Flow | Trunk-based |
|---|---|---|---|---|
| Long-lived branches | `main` | `main` plus environment or release branches | `main` and `develop` | `main` (plus short-lived release branches, optionally) |
| Typical branch lifetime | Hours to days | Hours to days | Days to weeks | Hours; at most a day or two |
| Release model | Deploy on merge | Promote through environments, or maintain versioned branches | Scheduled, versioned releases | Continuous, from the trunk |
| Supports multiple versions in production | No | Yes (release branches) | Yes | Via release branches cut from trunk |
| Ceremony | Low | Medium | High | Low process, high engineering discipline |
| Needs | CI on pull requests | CI plus deployment pipeline per environment | Release management | Fast, reliable CI; feature flags; often a merge queue |
| Typical fit | Web apps and SaaS | Staged deployments, regulated environments, on-premises products | Installable or embedded software with supported versions | High-velocity teams, monorepos |

## Choosing a strategy

The deciding questions are how you release and how many versions you support, not team size alone.

```mermaid
flowchart TD
    Q1{"Do you support several<br/>released versions at once?<br/>(installable software, firmware, LTS)"}
    Q1 -- Yes --> Q2{"Is the release process<br/>scheduled and heavyweight?"}
    Q2 -- Yes --> GF["Git Flow<br/>(or trunk + release branches)"]
    Q2 -- No --> GLR["GitLab Flow with<br/>release branches"]
    Q1 -- No --> Q3{"Must changes pass through<br/>gated environments<br/>(staging, pre-prod) on a schedule?"}
    Q3 -- Yes --> GLE["GitLab Flow with<br/>environment branches"]
    Q3 -- No --> Q4{"Is CI fast and trusted,<br/>and are feature flags available?"}
    Q4 -- Yes --> TBD["Trunk-based development"]
    Q4 -- No --> GHF["GitHub Flow"]
```

**If in doubt, start with GitHub Flow.** Move toward trunk-based development as your tests and feature flags mature. Add environment or release branches when you need staged promotion or supported versions. Use Git Flow only if you really do ship versioned releases on a schedule.

Two points that often mislead:

- **Regulation does not require Git Flow.** Auditors need a record of what was deployed, when and with whose approval. Signed tags and deployment logs provide that as well as branches do.
- **Team size does not require more branches.** Google and Meta run some of the largest trunk-based repositories. Large teams need more automation (merge queues, code owners, fast builds).

## GitHub Flow

GitHub Flow has one long-lived branch, `main`, which is always deployable. Every change is made on a short-lived branch and merged through a pull request after review and CI.

```mermaid
gitGraph
    commit id: "init"
    branch feature/login
    checkout feature/login
    commit id: "add form"
    commit id: "add tests"
    checkout main
    merge feature/login id: "PR #12"
    branch fix/typo
    checkout fix/typo
    commit id: "fix copy"
    checkout main
    merge fix/typo id: "PR #13"
    commit id: "deploy"
```

The steps, as GitHub documents them:

1. **Create a branch** from `main` with a short, descriptive name.
2. **Make changes**, committing and pushing to the branch.
3. **Open a pull request** to request review; CI runs on every push.
4. **Address review comments** with further commits.
5. **Merge** the pull request once approved and green. Many teams deploy automatically on merge. Some deploy the branch to a preview environment first.
6. **Delete the branch.**

```bash
git switch main && git pull
git switch -c feature/add-user-authentication
# ...edit, then:
git add -p
git commit -m "Add user authentication"
git push -u origin feature/add-user-authentication
# open the pull request, e.g. with the GitHub CLI:
gh pr create --fill
```

**Practices that make it work:**

- Keep pull requests small and focused, for the reviewer as much as for the merge.
- Protect `main` with required reviews and required status checks, so nothing merges without CI passing (see [branch protection](advanced-branching-techniques.html#branch-protection-and-rulesets)).
- Use prefixes such as `feature/`, `fix/` and `chore/` so branch lists stay readable.
- Deploy soon after merging, so the change that broke production is easy to identify.

## GitLab Flow

GitLab Flow adds long-lived **downstream branches** to GitHub Flow for teams that cannot deploy every merge straight to production. It has two forms, and teams use whichever matches their release model.

### Environment branches

Each long-lived branch represents a deployment environment. Changes are merged to `main` first, then promoted by merging `main` into `staging`, and `staging` into `production`, each merge triggering that environment's deployment.

<figure class="fig fig--wide">
<svg viewBox="0 0 700 240" role="img" aria-label="Commits A to D on main. Staging merges main twice, and production merges the first staging merge.">
<text x="14" y="57" class="th">main</text>
<text x="14" y="127" class="th">staging</text>
<text x="14" y="197" class="th">production</text>
<path class="edge" d="M150 52H530"/>
<path class="edge" d="M150 52C190 52 190 122 230 122H630"/>
<path class="edge" d="M150 52C190 52 180 192 240 192H530"/>
<path class="s2" d="M350 52C395 52 385 122 430 122"/>
<path class="s2" d="M530 52C575 52 585 122 630 122"/>
<path class="s2" d="M430 122C475 122 485 192 530 192"/>
<circle class="f1" cx="150" cy="52" r="15"/>
<text x="150" y="57" class="inv th" text-anchor="middle">A</text>
<circle class="f1" cx="250" cy="52" r="15"/>
<text x="250" y="57" class="inv th" text-anchor="middle">B</text>
<circle class="f1" cx="350" cy="52" r="15"/>
<text x="350" y="57" class="inv th" text-anchor="middle">C</text>
<circle class="f1" cx="530" cy="52" r="15"/>
<text x="530" y="57" class="inv th" text-anchor="middle">D</text>
<circle class="f2" cx="430" cy="122" r="15"/>
<text x="430" y="127" class="inv th" text-anchor="middle">S1</text>
<circle class="f2" cx="630" cy="122" r="15"/>
<text x="630" y="127" class="inv th" text-anchor="middle">S2</text>
<circle class="f3" cx="530" cy="192" r="15"/>
<text x="530" y="197" class="inv th" text-anchor="middle">P1</text>
<text x="430" y="156" class="t2" text-anchor="middle">promote B, C</text>
<text x="630" y="156" class="t2" text-anchor="middle">promote D</text>
<text x="530" y="226" class="t2" text-anchor="middle">release B, C</text>
</svg>
<figcaption>Promotion runs one way, from <code>main</code> to <code>staging</code> to <code>production</code>. D is being tested in staging while production still runs B and C. S1, S2 and P1 are merge commits, so <code>git log production..staging</code> lists what is waiting for release.</figcaption>
</figure>

```bash
# Feature work goes through a merge request into main, as in GitHub Flow.
# Promotion is a merge in one direction only:
git switch staging    && git merge --no-ff main    && git push
git switch production && git merge --no-ff staging && git push
```

> **Environment branches can rebuild what you tested.** Merging into `production` usually starts a new build, so the artifact that passed in staging is not the one you deploy. The alternative is to keep only `main`, build each commit once, and promote the same image digest through environments by changing deployment configuration (see [CI/CD](ci-cd/)).
{: .warning }

### Release branches

For software shipped to customers, long-lived branches represent released versions (`2-3-stable`, `2-4-stable`). A release branch is cut from `main` when a version is ready; after that it receives only bug fixes.

### Upstream first

In both forms, changes flow in one direction. A bug fix is merged to `main` first and then cherry-picked or merged into the downstream branches. Fixing only the release or production branch risks the bug reappearing in the next release.

```bash
# The fix was merged to main as commit abc1234; backport it to a release branch
git switch 2-4-stable
git cherry-pick -x abc1234   # -x records the original commit hash in the message
```

## Git Flow

Git Flow, described by Vincent Driessen in 2010, uses two permanent branches (`main` for released code and `develop` for integration) and three kinds of supporting branches, each with fixed rules for where it starts and where it merges.

```mermaid
gitGraph
    commit id: "v0.9" tag: "v0.9"
    branch develop
    checkout develop
    commit id: "dev work"
    branch feature/login
    checkout feature/login
    commit id: "login 1"
    commit id: "login 2"
    checkout develop
    merge feature/login
    branch release/1.0
    checkout release/1.0
    commit id: "bump version"
    commit id: "rc fix"
    checkout main
    merge release/1.0 tag: "v1.0"
    checkout develop
    merge release/1.0
    checkout main
    branch hotfix/1.0.1
    checkout hotfix/1.0.1
    commit id: "urgent fix"
    checkout main
    merge hotfix/1.0.1 tag: "v1.0.1"
    checkout develop
    merge hotfix/1.0.1
```

| Branch | Lifetime | Branches from | Merges into | Purpose |
|--------|----------|---------------|-------------|---------|
| `main` | Permanent | (root) | (none) | Released code only; every commit is a tagged release |
| `develop` | Permanent | `main` | (none) | Integration line for completed features |
| `feature/*` | Temporary | `develop` | `develop` | One feature each |
| `release/*` | Temporary | `develop` | `main` and `develop` | Stabilize a release: version bump, fixes, no new features |
| `hotfix/*` | Temporary | `main` | `main` and `develop` (or the open release branch) | Urgent fix to the released version |

Driessen added a note to the original article in 2020 recommending a simpler workflow such as GitHub Flow for teams doing continuous delivery of web software, and reserving Git Flow for software that is explicitly versioned or must support multiple versions in the wild. Its costs are real: features wait in `develop` until the next release, `develop` and `main` can drift, and every hotfix must be merged twice.

### Tooling

The `git flow` commands are provided by an extension, not by Git itself. The original `nvie/gitflow` scripts and the widely used `git-flow-avh` fork are no longer maintained. [git-flow-next](https://github.com/gittower/git-flow-next), maintained by the makers of the Tower Git client, replaces them with the same command set (2.1.0, September 2026).

```bash
git flow init                          # choose branch names and prefixes
git flow feature start login           # branch feature/login from develop
git flow feature finish login          # merge into develop, delete the branch
git flow release start 1.0.0           # branch release/1.0.0 from develop
git flow release finish 1.0.0          # merge into main and develop, tag the release
git flow hotfix start 1.0.1            # branch hotfix/1.0.1 from main
git flow hotfix finish 1.0.1           # merge into main and develop, tag
```

The extension is a convenience. `release finish`, for example, does this, apart from your configured tag prefix:

```bash
git switch main    && git merge --no-ff release/1.0.0
git tag -a v1.0.0 -m "Release 1.0.0"
git switch develop && git merge --no-ff release/1.0.0
git branch -d release/1.0.0
```

## Trunk-based development

In trunk-based development, all developers integrate into one shared branch, the **trunk** (usually `main`), at least daily. Small teams may commit to the trunk directly; most teams use short-lived branches and pull requests that merge within hours. The premise is that many small integrations are cheaper than a few large ones: when nobody's work diverges far from the trunk, conflicts stay small.

```mermaid
gitGraph
    commit id: "A"
    branch task/a
    checkout task/a
    commit id: "a1"
    checkout main
    merge task/a
    branch task/b
    checkout task/b
    commit id: "b1"
    checkout main
    merge task/b
    branch release/2.4
    checkout main
    commit id: "fix"
    checkout release/2.4
    cherry-pick id: "fix" tag: "v2.4.1"
    checkout main
    branch task/c
    checkout task/c
    commit id: "c1"
    checkout main
    merge task/c
```

Releases are either made continuously from the trunk, or cut as **release branches** that receive only cherry-picked fixes (fixed on the trunk first) and are never merged back. That is how trunk-based teams support a released version without a `develop` branch.

### Workflow

1. Update from the trunk: `git switch main && git pull --rebase`.
2. Branch for one small task: `git switch -c task/cart-totals`.
3. Commit in small steps, rebasing onto `main` if the branch lives more than a few hours.
4. Open a pull request; CI runs the full test suite.
5. Merge when green and approved, the same day if possible, and delete the branch.

### Requirements

| Practice | Why it is needed |
|----------|------------------|
| Fast, reliable automated tests | The trunk must stay releasable; a flaky or slow suite either blocks everyone or gets ignored |
| Feature flags | Unfinished features merge behind a disabled flag instead of waiting on a branch (see [feature flags](advanced-branching-techniques.html#feature-flags-with-branching)) |
| Branch by abstraction | Large refactors proceed incrementally behind an interface, keeping the trunk working at each step |
| Merge queue | On a busy trunk, two individually green pull requests can break the build together; a queue tests each change against the latest trunk plus the changes ahead of it before merging |
| Small changes | Reviews stay fast enough to merge the same day |

GitHub's merge queue and GitLab's merge trains are built-in implementations of the merge-queue pattern. On GitHub, workflows must also trigger on the `merge_group` event to run for queued changes.

> **The failure mode is the long-lived branch.** A branch that lives for weeks brings back the large merges that trunk-based development exists to avoid. If a feature cannot land in a day or two, split it and hide the incomplete parts behind a flag.
{: .warning }

### Stacked changes

When a change is too large for one quick review, split it into a **stack** of small pull requests, each branched from the one below. Reviewers see small diffs and the author keeps working. Gerrit and Meta's Sapling are built around this model, and GitHub has supported it directly since October 2026. [Stacked Pull Requests](advanced-branching-techniques.html#stacked-pull-requests) shows how, including what goes wrong after a squash merge.

## Integrating: Merge vs. Rebase

Whichever strategy you choose, branches are eventually combined, and there are three ways to do it. **Merge keeps the existing commits and adds one that joins them. Rebase and squash create new commits with new hashes.**

<figure class="fig fig--wide">
<svg viewBox="0 0 730 320" role="img" aria-label="Commit graphs before integration and after a merge, a rebase with fast-forward, and a squash merge.">
<rect class="box" x="5" y="5" width="350" height="150" rx="8"/>
<text x="17" y="26" class="th">Before</text>
<path class="edge" d="M50 65L110 65"/>
<path class="edge" d="M50 65C80.0 65 80.0 120 110 120"/>
<path class="edge" d="M110 120L170 120"/>
<circle class="f1" cx="50" cy="65" r="14"/>
<text x="50" y="70" class="inv th" text-anchor="middle">A</text>
<circle class="f1" cx="110" cy="65" r="14"/>
<text x="110" y="70" class="inv th" text-anchor="middle">B</text>
<circle class="f2" cx="110" cy="120" r="14"/>
<text x="110" y="125" class="inv th" text-anchor="middle">F1</text>
<circle class="f2" cx="170" cy="120" r="14"/>
<text x="170" y="125" class="inv th" text-anchor="middle">F2</text>
<rect class="box" x="147.2" y="54" width="45.6" height="22" rx="4"/>
<text x="170" y="69.5" class="t2" text-anchor="middle">main</text>
<rect class="box" x="206.1" y="109" width="67.8" height="22" rx="4"/>
<text x="240" y="124.5" class="t2" text-anchor="middle">feature</text>
<rect class="box" x="375" y="5" width="350" height="150" rx="8"/>
<text x="387" y="26" class="th">Merge</text>
<path class="edge" d="M420 65L480 65"/>
<path class="edge" d="M420 65C450.0 65 450.0 120 480 120"/>
<path class="edge" d="M480 120L540 120"/>
<path class="edge" d="M480 65L615 65"/>
<path class="edge" d="M540 120C577.5 120 577.5 65 615 65"/>
<circle class="f1" cx="420" cy="65" r="14"/>
<text x="420" y="70" class="inv th" text-anchor="middle">A</text>
<circle class="f1" cx="480" cy="65" r="14"/>
<text x="480" y="70" class="inv th" text-anchor="middle">B</text>
<circle class="f3" cx="615" cy="65" r="14"/>
<text x="615" y="70" class="inv th" text-anchor="middle">M</text>
<circle class="f2" cx="480" cy="120" r="14"/>
<text x="480" y="125" class="inv th" text-anchor="middle">F1</text>
<circle class="f2" cx="540" cy="120" r="14"/>
<text x="540" y="125" class="inv th" text-anchor="middle">F2</text>
<rect class="box" x="642.2" y="54" width="45.6" height="22" rx="4"/>
<text x="665" y="69.5" class="t2" text-anchor="middle">main</text>
<rect class="box" x="576.1" y="109" width="67.8" height="22" rx="4"/>
<text x="610" y="124.5" class="t2" text-anchor="middle">feature</text>
<rect class="box" x="5" y="165" width="350" height="150" rx="8"/>
<text x="17" y="186" class="th">Rebase, then fast-forward</text>
<path class="edge" d="M50 225L110 225"/>
<path class="edge" d="M110 225L170 225"/>
<path class="edge" d="M170 225L230 225"/>
<path class="edge dash" d="M50 225C80.0 225 80.0 280 110 280"/>
<path class="edge dash" d="M110 280L170 280"/>
<circle class="f1" cx="50" cy="225" r="14"/>
<text x="50" y="230" class="inv th" text-anchor="middle">A</text>
<circle class="f1" cx="110" cy="225" r="14"/>
<text x="110" y="230" class="inv th" text-anchor="middle">B</text>
<circle class="f2" cx="170" cy="225" r="14"/>
<text x="170" y="230" class="inv th" text-anchor="middle">F1′</text>
<circle class="f2" cx="230" cy="225" r="14"/>
<text x="230" y="230" class="inv th" text-anchor="middle">F2′</text>
<circle class="box" cx="110" cy="280" r="14"/>
<text x="110" y="285" class="t2" text-anchor="middle">F1</text>
<circle class="box" cx="170" cy="280" r="14"/>
<text x="170" y="285" class="t2" text-anchor="middle">F2</text>
<rect class="box" x="272.2" y="205" width="45.6" height="22" rx="4"/>
<text x="295" y="220.5" class="t2" text-anchor="middle">main</text>
<rect class="box" x="261.1" y="230" width="67.8" height="22" rx="4"/>
<text x="295" y="245.5" class="t2" text-anchor="middle">feature</text>
<text x="192" y="285" class="t2">old copies, no branch</text>
<rect class="box" x="375" y="165" width="350" height="150" rx="8"/>
<text x="387" y="186" class="th">Squash merge</text>
<path class="edge" d="M420 225L480 225"/>
<path class="edge" d="M480 225L540 225"/>
<path class="edge" d="M420 225C450.0 225 450.0 280 480 280"/>
<path class="edge" d="M480 280L540 280"/>
<circle class="f1" cx="420" cy="225" r="14"/>
<text x="420" y="230" class="inv th" text-anchor="middle">A</text>
<circle class="f1" cx="480" cy="225" r="14"/>
<text x="480" y="230" class="inv th" text-anchor="middle">B</text>
<circle class="f3" cx="540" cy="225" r="14"/>
<text x="540" y="230" class="inv th" text-anchor="middle">S</text>
<circle class="f2" cx="480" cy="280" r="14"/>
<text x="480" y="285" class="inv th" text-anchor="middle">F1</text>
<circle class="f2" cx="540" cy="280" r="14"/>
<text x="540" y="285" class="inv th" text-anchor="middle">F2</text>
<rect class="box" x="577.2" y="214" width="45.6" height="22" rx="4"/>
<text x="600" y="229.5" class="t2" text-anchor="middle">main</text>
<rect class="box" x="576.1" y="269" width="67.8" height="22" rx="4"/>
<text x="610" y="284.5" class="t2" text-anchor="middle">feature</text>
<text x="630" y="230" class="t2">S = F1 + F2</text>
</svg>
<figcaption>All three end with the same files on <code>main</code>. They differ in what the graph records. After a squash there is no edge between S and <code>feature</code>, which is why <code>git branch --merged</code> does not list a squashed branch as merged.</figcaption>
</figure>

- **Merge** (`git switch main && git merge feature`) leaves F1 and F2 untouched. M has two parents, so the graph shows where the work started and when it landed.
- **Rebase** (`git switch feature && git rebase main`) replays each change on top of B. The messages and usually the diffs are the same, but a commit's hash covers its parent, so every copy gets a new hash. `main` can then fast-forward.
- **Squash** (`git merge --squash feature && git commit`) puts the branch's combined change into one ordinary commit. The individual commits never appear on `main`.

You can try all of these except squash on the [interactive commit graph](git-crash-course.html#practise-on-a-live-graph).

| Method | History on `main` | Preserves original commits | Good for |
|--------|-------------------|----------------------------|----------|
| Merge commit | Non-linear; shows where branches joined | Yes | Long-running or shared branches; Git Flow release and hotfix merges |
| Rebase, then fast-forward | Linear; every branch commit kept | No (new hashes) | Branches with a clean, meaningful commit series |
| Squash | Linear; one commit per pull request | No | Pull requests whose intermediate commits are noise ("fix typo", "address review") |

Two practical consequences are easy to miss. `git bisect` can only land on commits that exist on `main`, so squashing makes a regression easy to locate to a pull request but not to a step inside it. And `git log --first-parent main` turns a merge-commit history into one line per pull request, which removes most of the case for squashing purely to keep the log tidy.

GitHub, GitLab and Bitbucket let repository owners allow or forbid each method. Being consistent matters more than which one you choose.

> **The golden rule of rebasing.** Do not rebase or force-push commits that other people have based work on. Anyone who pulled the old commits now has history that the remote no longer has, and their next pull conflicts with it or brings the old commits back. On branches only you use, rewrite freely.
{: .danger }

### A force-push that overwrites a teammate

Force-pushing is how rewritten history reaches the remote, and it is where the golden rule is usually broken. Suppose Alice and Bob both work on `feature/checkout`, whose tip is `1c2b3a`:

| Step | Remote branch | What happened |
|------|---------------|---------------|
| 1. Bob pulls, then commits `e1f2a3` locally | `1c2b3a` | Bob's work sits on top of `1c2b3a` |
| 2. Alice rebases and runs `git push --force` | `0d9e8f` | Nothing of Bob's was on the remote, so nothing is lost yet |
| 3. Bob runs `git push` | `0d9e8f` | Rejected: his branch does not contain `0d9e8f` |
| 4. Bob runs `git push --force` | `e1f2a3` | Alice's rebased commits are gone from the remote |

With `--force-with-lease`, step 4 fails. Bob's `origin/feature/checkout` still says `1c2b3a`, the remote says `0d9e8f`, and Git refuses to overwrite something Bob has never seen.

There is one gap. If Bob's editor runs `git fetch` in the background between steps 2 and 4, his tracking ref moves to `0d9e8f` and the lease passes, even though he never looked. `--force-if-includes` (Git 2.30+) closes it by also requiring that the fetched tip was integrated into his local branch at some point. An alias makes the safe form the easy one:

```bash
git config --global alias.pushf "push --force-with-lease --force-if-includes"
```

On a branch that several people push to, integrate with merge and nobody needs to force-push at all.

## A note on branch names

Hosting services create new repositories with `main`. Git itself still uses `master` and prints a hint, and will switch to `main` in [Git 3.0](git/#where-git-is-heading). To choose now:

```bash
git config --global init.defaultBranch main
```

## See also

- [Advanced Branching](advanced-branching-techniques.html): feature flags, rulesets, merge queues, stacks and release branches
- [Git Crash Course](git-crash-course.html): branches from the beginning, with an interactive commit graph
- [Algorithms & Operations](git/algorithms-and-operations.html): how merge and rebase work
- [CI/CD](ci-cd/): connecting branches to pipelines and deployments
- Vincent Driessen, [A successful Git branching model](https://nvie.com/posts/a-successful-git-branching-model/): the Git Flow article, with his 2020 note
- Paul Hammant and others, [Trunk Based Development](https://trunkbaseddevelopment.com/)
- [GitHub flow](https://docs.github.com/en/get-started/using-github/github-flow) and [What is GitLab Flow?](https://about.gitlab.com/topics/version-control/what-is-gitlab-flow/)
