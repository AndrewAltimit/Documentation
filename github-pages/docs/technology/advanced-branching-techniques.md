---
layout: docs
title: "Git: Advanced Branching"
description: "Feature flags, rulesets, merge queues, stacked pull requests and release branches: what makes a branching strategy hold up on a real team."
permalink: /docs/technology/advanced-branching-techniques.html
---

A [branching strategy](branching.html) says which branches exist. The techniques here make it work under load: merging unfinished work safely, keeping `main` green when many people merge at once, reviewing large changes in small pieces, and patching versions you have already shipped.

## How the Pieces Fit

Each technique acts at a different point in a change's life. Local hooks give fast feedback, server-side rules are the gate that counts, and flags control exposure after the code is in production.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 210" role="img" aria-label="Eight stages of a change in two rows: branch, local commits, pull request, merge queue, main, deploy, release and clean up.">
<defs><marker id="pieces-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<rect class="box" x="10" y="14" width="160" height="56" rx="6"/>
<text x="90" y="38" class="th" text-anchor="middle">Branch</text>
<text x="90" y="57" class="t2" text-anchor="middle">naming convention</text>
<path class="edge" d="M170 42H188" marker-end="url(#pieces-a)"/>
<rect class="box" x="190" y="14" width="160" height="56" rx="6"/>
<text x="270" y="38" class="th" text-anchor="middle">Local commits</text>
<text x="270" y="57" class="t2" text-anchor="middle">pre-commit hooks</text>
<path class="edge" d="M350 42H368" marker-end="url(#pieces-a)"/>
<rect class="w1" x="370" y="14" width="160" height="56" rx="6"/>
<text x="450" y="38" class="th" text-anchor="middle">Pull request</text>
<text x="450" y="57" class="t2" text-anchor="middle">CI, review, code owners</text>
<path class="edge" d="M530 42H548" marker-end="url(#pieces-a)"/>
<rect class="w1" x="550" y="14" width="160" height="56" rx="6"/>
<text x="630" y="38" class="th" text-anchor="middle">Merge queue</text>
<text x="630" y="57" class="t2" text-anchor="middle">test against latest main</text>
<rect class="w1" x="10" y="124" width="160" height="56" rx="6"/>
<text x="90" y="148" class="th" text-anchor="middle">main</text>
<text x="90" y="167" class="t2" text-anchor="middle">protected by a ruleset</text>
<path class="edge" d="M170 152H188" marker-end="url(#pieces-a)"/>
<rect class="w2" x="190" y="124" width="160" height="56" rx="6"/>
<text x="270" y="148" class="th" text-anchor="middle">Deploy</text>
<text x="270" y="167" class="t2" text-anchor="middle">dormant behind a flag</text>
<path class="edge" d="M350 152H368" marker-end="url(#pieces-a)"/>
<rect class="w2" x="370" y="124" width="160" height="56" rx="6"/>
<text x="450" y="148" class="th" text-anchor="middle">Release</text>
<text x="450" y="167" class="t2" text-anchor="middle">flag from 1% to 100%</text>
<path class="edge" d="M530 152H548" marker-end="url(#pieces-a)"/>
<rect class="w2" x="550" y="124" width="160" height="56" rx="6"/>
<text x="630" y="148" class="th" text-anchor="middle">Clean up</text>
<text x="630" y="167" class="t2" text-anchor="middle">delete branch and flag</text>
<path class="edge" d="M630 70V97H90V122" marker-end="url(#pieces-a)"/>
<text x="180" y="88" class="t2" text-anchor="middle">advice: can be skipped</text>
<text x="540" y="88" class="t2" text-anchor="middle">gate: enforced by the server</text>
<text x="90" y="198" class="t2" text-anchor="middle">the gate ends here</text>
<text x="450" y="198" class="t2" text-anchor="middle">exposure: changed without a deploy</text>
</svg>
<figcaption>Three kinds of control. Checks on your machine (grey) are advice, because anyone can skip them. Checks on the server (blue) are rules. After that, the flag (orange) decides who sees the change.</figcaption>
</figure>

## Feature Branch Workflow

Every strategy builds on the same unit of work, a short-lived branch that is isolated from `main` until reviewed. The [cost of a branch grows with the square of its lifetime](branching.html#overview), so aim to merge within a day or two.

```bash
git switch main
git pull --ff-only                          # refuse to create a merge commit locally
git switch -c feature/PROJ-123-shopping-cart

# ...work, commit in small logical steps...
git add -p                                  # stage hunks deliberately
git commit -m "Add cart line-item model"

git push -u origin HEAD                     # push the current branch and track it
gh pr create --fill                         # open a PR (GitHub CLI), or use the web UI
```

### Naming Conventions

Consistent prefixes make a branch's purpose obvious and let automation act on it, for example deploying `feature/*` to preview environments or skipping heavy test suites on `docs/*`.

| Prefix | Purpose | Example |
|--------|---------|---------|
| `feature/` (or `feat/`) | New functionality | `feature/PROJ-123-user-auth` |
| `fix/` (or `bugfix/`) | Non-urgent bug fix | `fix/PROJ-456-null-cart-total` |
| `hotfix/` | Urgent fix to a released version | `hotfix/2.3.1-payment-timeout` |
| `release/` | Stabilizing a versioned release | `release/2.4` |
| `chore/` | Build, dependencies, tooling | `chore/bump-node` |
| `docs/` | Documentation only | `docs/api-pagination` |
| `refactor/` | Behaviour-preserving restructuring | `refactor/extract-pricing` |
| `test/` | Tests only | `test/cart-edge-cases` |

Keep names lowercase and hyphen-separated apart from the issue key (`PROJ-123`), which you embed so platforms such as Jira and Linear link the branch to its ticket automatically. Teams that use [Conventional Commits](https://www.conventionalcommits.org/) often reuse the same type vocabulary (`feat`, `fix`, `chore`, `docs`, `refactor`, `test`) for branch prefixes so that branches, commit messages, and changelogs agree.

## Feature Flags with Branching

A feature flag separates **deploying** code from **releasing** it. Unfinished code merges to `main` and ships to production switched off. Later it is enabled for some users, then for everyone, without another deploy. This is what makes trunk-based development workable: a long-lived branch becomes several short ones plus a flag.

```javascript
// OpenFeature JavaScript server SDK; the provider (LaunchDarkly, Unleash,
// flagd, ...) is configured once at startup and can be swapped without
// changing call sites.
import { OpenFeature } from '@openfeature/server-sdk';

const client = OpenFeature.getClient();

const useNewCheckout = await client.getBooleanValue(
  'new-checkout-flow',       // flag key
  false,                     // default if the flag service is unreachable
  { targetingKey: user.id }  // evaluation context used for targeting and % rollouts
);

return useNewCheckout ? newCheckout(cart) : legacyCheckout(cart);
```

The default matters. If the flag service is down, `false` sends everyone down the old, proven path.

A percentage rollout does not pick users at random on each request, or people would see the feature flicker. The provider hashes the flag name and the user's key into a bucket:

<figure class="fig">
<svg viewBox="0 0 720 150" role="img" aria-label="Three grids of 200 users with 5, 25 and 60 percent of them enabled; the enabled set only grows.">
<text x="20" y="20" class="th">5% rollout</text>
<text x="230" y="20" class="t2" text-anchor="end">13 of 200 on</text>
<path class="grid" d="M20 34h8v8h-8zM31 34h8v8h-8zM53 34h8v8h-8zM64 34h8v8h-8zM75 34h8v8h-8zM86 34h8v8h-8zM97 34h8v8h-8zM108 34h8v8h-8zM119 34h8v8h-8zM130 34h8v8h-8zM141 34h8v8h-8zM152 34h8v8h-8zM163 34h8v8h-8zM174 34h8v8h-8zM185 34h8v8h-8zM196 34h8v8h-8zM218 34h8v8h-8zM229 34h8v8h-8zM20 45h8v8h-8zM31 45h8v8h-8zM42 45h8v8h-8zM53 45h8v8h-8zM64 45h8v8h-8zM75 45h8v8h-8zM86 45h8v8h-8zM97 45h8v8h-8zM108 45h8v8h-8zM119 45h8v8h-8zM130 45h8v8h-8zM141 45h8v8h-8zM152 45h8v8h-8zM163 45h8v8h-8zM174 45h8v8h-8zM185 45h8v8h-8zM196 45h8v8h-8zM207 45h8v8h-8zM218 45h8v8h-8zM229 45h8v8h-8zM20 56h8v8h-8zM31 56h8v8h-8zM42 56h8v8h-8zM53 56h8v8h-8zM64 56h8v8h-8zM75 56h8v8h-8zM97 56h8v8h-8zM108 56h8v8h-8zM119 56h8v8h-8zM130 56h8v8h-8zM141 56h8v8h-8zM152 56h8v8h-8zM163 56h8v8h-8zM174 56h8v8h-8zM185 56h8v8h-8zM196 56h8v8h-8zM207 56h8v8h-8zM218 56h8v8h-8zM229 56h8v8h-8zM20 67h8v8h-8zM31 67h8v8h-8zM42 67h8v8h-8zM53 67h8v8h-8zM64 67h8v8h-8zM75 67h8v8h-8zM86 67h8v8h-8zM108 67h8v8h-8zM119 67h8v8h-8zM141 67h8v8h-8zM152 67h8v8h-8zM163 67h8v8h-8zM174 67h8v8h-8zM185 67h8v8h-8zM196 67h8v8h-8zM207 67h8v8h-8zM218 67h8v8h-8zM229 67h8v8h-8zM20 78h8v8h-8zM42 78h8v8h-8zM53 78h8v8h-8zM64 78h8v8h-8zM75 78h8v8h-8zM97 78h8v8h-8zM108 78h8v8h-8zM130 78h8v8h-8zM141 78h8v8h-8zM152 78h8v8h-8zM163 78h8v8h-8zM174 78h8v8h-8zM185 78h8v8h-8zM196 78h8v8h-8zM207 78h8v8h-8zM218 78h8v8h-8zM229 78h8v8h-8zM20 89h8v8h-8zM42 89h8v8h-8zM53 89h8v8h-8zM64 89h8v8h-8zM75 89h8v8h-8zM86 89h8v8h-8zM97 89h8v8h-8zM108 89h8v8h-8zM119 89h8v8h-8zM130 89h8v8h-8zM141 89h8v8h-8zM152 89h8v8h-8zM163 89h8v8h-8zM185 89h8v8h-8zM196 89h8v8h-8zM207 89h8v8h-8zM218 89h8v8h-8zM229 89h8v8h-8zM20 100h8v8h-8zM31 100h8v8h-8zM42 100h8v8h-8zM53 100h8v8h-8zM64 100h8v8h-8zM75 100h8v8h-8zM86 100h8v8h-8zM97 100h8v8h-8zM108 100h8v8h-8zM119 100h8v8h-8zM130 100h8v8h-8zM141 100h8v8h-8zM152 100h8v8h-8zM163 100h8v8h-8zM174 100h8v8h-8zM185 100h8v8h-8zM196 100h8v8h-8zM207 100h8v8h-8zM218 100h8v8h-8zM20 111h8v8h-8zM31 111h8v8h-8zM42 111h8v8h-8zM53 111h8v8h-8zM64 111h8v8h-8zM75 111h8v8h-8zM86 111h8v8h-8zM97 111h8v8h-8zM119 111h8v8h-8zM130 111h8v8h-8zM141 111h8v8h-8zM152 111h8v8h-8zM163 111h8v8h-8zM174 111h8v8h-8zM185 111h8v8h-8zM196 111h8v8h-8zM207 111h8v8h-8zM218 111h8v8h-8zM229 111h8v8h-8zM20 122h8v8h-8zM31 122h8v8h-8zM42 122h8v8h-8zM64 122h8v8h-8zM75 122h8v8h-8zM86 122h8v8h-8zM97 122h8v8h-8zM108 122h8v8h-8zM119 122h8v8h-8zM130 122h8v8h-8zM141 122h8v8h-8zM152 122h8v8h-8zM163 122h8v8h-8zM174 122h8v8h-8zM185 122h8v8h-8zM196 122h8v8h-8zM207 122h8v8h-8zM218 122h8v8h-8zM229 122h8v8h-8zM20 133h8v8h-8zM31 133h8v8h-8zM42 133h8v8h-8zM53 133h8v8h-8zM64 133h8v8h-8zM75 133h8v8h-8zM86 133h8v8h-8zM97 133h8v8h-8zM108 133h8v8h-8zM119 133h8v8h-8zM130 133h8v8h-8zM141 133h8v8h-8zM152 133h8v8h-8zM163 133h8v8h-8zM174 133h8v8h-8zM185 133h8v8h-8zM196 133h8v8h-8zM207 133h8v8h-8zM218 133h8v8h-8zM229 133h8v8h-8z"/>
<path class="fa" d="M42 34h8v8h-8zM207 34h8v8h-8zM86 56h8v8h-8zM97 67h8v8h-8zM130 67h8v8h-8zM31 78h8v8h-8zM86 78h8v8h-8zM119 78h8v8h-8zM31 89h8v8h-8zM174 89h8v8h-8zM229 100h8v8h-8zM108 111h8v8h-8zM53 122h8v8h-8z"/>
<text x="260" y="20" class="th">25% rollout</text>
<text x="470" y="20" class="t2" text-anchor="end">55 of 200 on</text>
<path class="grid" d="M293 34h8v8h-8zM304 34h8v8h-8zM315 34h8v8h-8zM326 34h8v8h-8zM348 34h8v8h-8zM359 34h8v8h-8zM370 34h8v8h-8zM381 34h8v8h-8zM392 34h8v8h-8zM403 34h8v8h-8zM414 34h8v8h-8zM425 34h8v8h-8zM436 34h8v8h-8zM458 34h8v8h-8zM469 34h8v8h-8zM260 45h8v8h-8zM271 45h8v8h-8zM282 45h8v8h-8zM293 45h8v8h-8zM304 45h8v8h-8zM315 45h8v8h-8zM326 45h8v8h-8zM337 45h8v8h-8zM348 45h8v8h-8zM359 45h8v8h-8zM370 45h8v8h-8zM381 45h8v8h-8zM403 45h8v8h-8zM414 45h8v8h-8zM436 45h8v8h-8zM458 45h8v8h-8zM469 45h8v8h-8zM260 56h8v8h-8zM271 56h8v8h-8zM282 56h8v8h-8zM293 56h8v8h-8zM315 56h8v8h-8zM337 56h8v8h-8zM348 56h8v8h-8zM381 56h8v8h-8zM403 56h8v8h-8zM425 56h8v8h-8zM436 56h8v8h-8zM447 56h8v8h-8zM469 56h8v8h-8zM282 67h8v8h-8zM293 67h8v8h-8zM304 67h8v8h-8zM315 67h8v8h-8zM326 67h8v8h-8zM348 67h8v8h-8zM381 67h8v8h-8zM392 67h8v8h-8zM403 67h8v8h-8zM414 67h8v8h-8zM425 67h8v8h-8zM436 67h8v8h-8zM447 67h8v8h-8zM458 67h8v8h-8zM282 78h8v8h-8zM293 78h8v8h-8zM304 78h8v8h-8zM337 78h8v8h-8zM348 78h8v8h-8zM370 78h8v8h-8zM381 78h8v8h-8zM392 78h8v8h-8zM403 78h8v8h-8zM414 78h8v8h-8zM425 78h8v8h-8zM436 78h8v8h-8zM458 78h8v8h-8zM260 89h8v8h-8zM282 89h8v8h-8zM293 89h8v8h-8zM304 89h8v8h-8zM315 89h8v8h-8zM337 89h8v8h-8zM348 89h8v8h-8zM359 89h8v8h-8zM381 89h8v8h-8zM392 89h8v8h-8zM403 89h8v8h-8zM425 89h8v8h-8zM436 89h8v8h-8zM447 89h8v8h-8zM458 89h8v8h-8zM260 100h8v8h-8zM282 100h8v8h-8zM304 100h8v8h-8zM315 100h8v8h-8zM337 100h8v8h-8zM348 100h8v8h-8zM359 100h8v8h-8zM370 100h8v8h-8zM381 100h8v8h-8zM403 100h8v8h-8zM414 100h8v8h-8zM425 100h8v8h-8zM436 100h8v8h-8zM447 100h8v8h-8zM458 100h8v8h-8zM271 111h8v8h-8zM282 111h8v8h-8zM293 111h8v8h-8zM304 111h8v8h-8zM315 111h8v8h-8zM337 111h8v8h-8zM359 111h8v8h-8zM370 111h8v8h-8zM381 111h8v8h-8zM392 111h8v8h-8zM403 111h8v8h-8zM425 111h8v8h-8zM458 111h8v8h-8zM469 111h8v8h-8zM260 122h8v8h-8zM282 122h8v8h-8zM304 122h8v8h-8zM315 122h8v8h-8zM326 122h8v8h-8zM337 122h8v8h-8zM348 122h8v8h-8zM359 122h8v8h-8zM403 122h8v8h-8zM436 122h8v8h-8zM447 122h8v8h-8zM458 122h8v8h-8zM469 122h8v8h-8zM260 133h8v8h-8zM271 133h8v8h-8zM293 133h8v8h-8zM304 133h8v8h-8zM315 133h8v8h-8zM326 133h8v8h-8zM337 133h8v8h-8zM348 133h8v8h-8zM370 133h8v8h-8zM381 133h8v8h-8zM392 133h8v8h-8zM414 133h8v8h-8zM425 133h8v8h-8zM447 133h8v8h-8zM458 133h8v8h-8zM469 133h8v8h-8z"/>
<path class="fa" d="M260 34h8v8h-8zM271 34h8v8h-8zM282 34h8v8h-8zM337 34h8v8h-8zM447 34h8v8h-8zM392 45h8v8h-8zM425 45h8v8h-8zM447 45h8v8h-8zM304 56h8v8h-8zM326 56h8v8h-8zM359 56h8v8h-8zM370 56h8v8h-8zM392 56h8v8h-8zM414 56h8v8h-8zM458 56h8v8h-8zM260 67h8v8h-8zM271 67h8v8h-8zM337 67h8v8h-8zM359 67h8v8h-8zM370 67h8v8h-8zM469 67h8v8h-8zM260 78h8v8h-8zM271 78h8v8h-8zM315 78h8v8h-8zM326 78h8v8h-8zM359 78h8v8h-8zM447 78h8v8h-8zM469 78h8v8h-8zM271 89h8v8h-8zM326 89h8v8h-8zM370 89h8v8h-8zM414 89h8v8h-8zM469 89h8v8h-8zM271 100h8v8h-8zM293 100h8v8h-8zM326 100h8v8h-8zM392 100h8v8h-8zM469 100h8v8h-8zM260 111h8v8h-8zM326 111h8v8h-8zM348 111h8v8h-8zM414 111h8v8h-8zM436 111h8v8h-8zM447 111h8v8h-8zM271 122h8v8h-8zM293 122h8v8h-8zM370 122h8v8h-8zM381 122h8v8h-8zM392 122h8v8h-8zM414 122h8v8h-8zM425 122h8v8h-8zM282 133h8v8h-8zM359 133h8v8h-8zM403 133h8v8h-8zM436 133h8v8h-8z"/>
<text x="500" y="20" class="th">60% rollout</text>
<text x="710" y="20" class="t2" text-anchor="end">115 of 200 on</text>
<path class="grid" d="M544 34h8v8h-8zM555 34h8v8h-8zM588 34h8v8h-8zM610 34h8v8h-8zM632 34h8v8h-8zM643 34h8v8h-8zM654 34h8v8h-8zM698 34h8v8h-8zM522 45h8v8h-8zM555 45h8v8h-8zM577 45h8v8h-8zM588 45h8v8h-8zM599 45h8v8h-8zM610 45h8v8h-8zM621 45h8v8h-8zM676 45h8v8h-8zM698 45h8v8h-8zM500 56h8v8h-8zM511 56h8v8h-8zM522 56h8v8h-8zM533 56h8v8h-8zM555 56h8v8h-8zM665 56h8v8h-8zM676 56h8v8h-8zM687 56h8v8h-8zM522 67h8v8h-8zM533 67h8v8h-8zM566 67h8v8h-8zM621 67h8v8h-8zM643 67h8v8h-8zM654 67h8v8h-8zM676 67h8v8h-8zM522 78h8v8h-8zM544 78h8v8h-8zM577 78h8v8h-8zM588 78h8v8h-8zM610 78h8v8h-8zM621 78h8v8h-8zM665 78h8v8h-8zM533 89h8v8h-8zM544 89h8v8h-8zM599 89h8v8h-8zM621 89h8v8h-8zM676 89h8v8h-8zM698 89h8v8h-8zM544 100h8v8h-8zM555 100h8v8h-8zM577 100h8v8h-8zM588 100h8v8h-8zM610 100h8v8h-8zM621 100h8v8h-8zM643 100h8v8h-8zM676 100h8v8h-8zM687 100h8v8h-8zM698 100h8v8h-8zM511 111h8v8h-8zM522 111h8v8h-8zM533 111h8v8h-8zM544 111h8v8h-8zM577 111h8v8h-8zM599 111h8v8h-8zM621 111h8v8h-8zM632 111h8v8h-8zM643 111h8v8h-8zM698 111h8v8h-8zM709 111h8v8h-8zM500 122h8v8h-8zM522 122h8v8h-8zM555 122h8v8h-8zM577 122h8v8h-8zM599 122h8v8h-8zM643 122h8v8h-8zM676 122h8v8h-8zM687 122h8v8h-8zM698 122h8v8h-8zM500 133h8v8h-8zM533 133h8v8h-8zM544 133h8v8h-8zM566 133h8v8h-8zM610 133h8v8h-8zM621 133h8v8h-8zM632 133h8v8h-8zM654 133h8v8h-8zM687 133h8v8h-8zM698 133h8v8h-8z"/>
<path class="fa" d="M500 34h8v8h-8zM511 34h8v8h-8zM522 34h8v8h-8zM533 34h8v8h-8zM566 34h8v8h-8zM577 34h8v8h-8zM599 34h8v8h-8zM621 34h8v8h-8zM665 34h8v8h-8zM676 34h8v8h-8zM687 34h8v8h-8zM709 34h8v8h-8zM500 45h8v8h-8zM511 45h8v8h-8zM533 45h8v8h-8zM544 45h8v8h-8zM566 45h8v8h-8zM632 45h8v8h-8zM643 45h8v8h-8zM654 45h8v8h-8zM665 45h8v8h-8zM687 45h8v8h-8zM709 45h8v8h-8zM544 56h8v8h-8zM566 56h8v8h-8zM577 56h8v8h-8zM588 56h8v8h-8zM599 56h8v8h-8zM610 56h8v8h-8zM621 56h8v8h-8zM632 56h8v8h-8zM643 56h8v8h-8zM654 56h8v8h-8zM698 56h8v8h-8zM709 56h8v8h-8zM500 67h8v8h-8zM511 67h8v8h-8zM544 67h8v8h-8zM555 67h8v8h-8zM577 67h8v8h-8zM588 67h8v8h-8zM599 67h8v8h-8zM610 67h8v8h-8zM632 67h8v8h-8zM665 67h8v8h-8zM687 67h8v8h-8zM698 67h8v8h-8zM709 67h8v8h-8zM500 78h8v8h-8zM511 78h8v8h-8zM533 78h8v8h-8zM555 78h8v8h-8zM566 78h8v8h-8zM599 78h8v8h-8zM632 78h8v8h-8zM643 78h8v8h-8zM654 78h8v8h-8zM676 78h8v8h-8zM687 78h8v8h-8zM698 78h8v8h-8zM709 78h8v8h-8zM500 89h8v8h-8zM511 89h8v8h-8zM522 89h8v8h-8zM555 89h8v8h-8zM566 89h8v8h-8zM577 89h8v8h-8zM588 89h8v8h-8zM610 89h8v8h-8zM632 89h8v8h-8zM643 89h8v8h-8zM654 89h8v8h-8zM665 89h8v8h-8zM687 89h8v8h-8zM709 89h8v8h-8zM500 100h8v8h-8zM511 100h8v8h-8zM522 100h8v8h-8zM533 100h8v8h-8zM566 100h8v8h-8zM599 100h8v8h-8zM632 100h8v8h-8zM654 100h8v8h-8zM665 100h8v8h-8zM709 100h8v8h-8zM500 111h8v8h-8zM555 111h8v8h-8zM566 111h8v8h-8zM588 111h8v8h-8zM610 111h8v8h-8zM654 111h8v8h-8zM665 111h8v8h-8zM676 111h8v8h-8zM687 111h8v8h-8zM511 122h8v8h-8zM533 122h8v8h-8zM544 122h8v8h-8zM566 122h8v8h-8zM588 122h8v8h-8zM610 122h8v8h-8zM621 122h8v8h-8zM632 122h8v8h-8zM654 122h8v8h-8zM665 122h8v8h-8zM709 122h8v8h-8zM511 133h8v8h-8zM522 133h8v8h-8zM555 133h8v8h-8zM577 133h8v8h-8zM588 133h8v8h-8zM599 133h8v8h-8zM643 133h8v8h-8zM665 133h8v8h-8zM676 133h8v8h-8zM709 133h8v8h-8z"/>
</svg>
<figcaption>Each square is a user, lit when <code>sha256(flag:user) mod 100</code> is below the percentage. Nobody who has the feature loses it as the rollout widens, and no per-user state is stored. Including the flag name in the hash keeps the same people from being first for every feature.</figcaption>
</figure>

Watch error rates and latency at each step, and compare the two groups rather than before with after. Turning a flag off takes effect in seconds, where reverting means another build and deploy. That works only while the old path still runs, so be careful with changes that cannot run both ways, such as a database migration. Make those compatible with both paths first.

### Flag lifecycle

Every flag is a branch at run time, and each one doubles the number of configurations: 10 independent flags allow 1,024. Release flags should therefore be short-lived, unlike flags that are meant to stay:

| Flag type | Lifetime | Example |
|-----------|----------|---------|
| Release toggle | Days to weeks; delete after 100% rollout | `new-checkout-flow` |
| Experiment toggle | Duration of the experiment | `pricing-page-variant-b` |
| Ops toggle / kill switch | Long-lived | `disable-recommendations-under-load` |
| Permission toggle | Long-lived | `beta-features-enabled` for a customer tier |

```mermaid
stateDiagram-v2
    [*] --> Created: flag added, default off
    Created --> Internal: enable for staff
    Internal --> Rollout: percentage rollout
    Rollout --> Internal: errors detected, dial back
    Rollout --> Full: 100% of users
    Full --> Removed: delete flag and dead code path
    Removed --> [*]
```

Give each release flag an owner and an expiry date, and open the cleanup ticket when you create the flag. In tests, cover each flag on and off by itself, plus the combination production runs now, rather than every combination.

### Tooling

[OpenFeature](https://openfeature.dev/), a CNCF incubating project, defines a vendor-neutral API with SDKs for most major languages, so application code is not tied to one vendor. Common backends:

| Tool | Model |
|------|-------|
| LaunchDarkly | Commercial service with targeting, experiments and flag-lifecycle tooling |
| Unleash, Flagsmith | Open source, self-hosted or hosted |
| GrowthBook | Open source, with an emphasis on experiments and statistics |
| flagd | OpenFeature's own lightweight daemon, configured by files or Kubernetes resources |
| AWS AppConfig | Managed AWS service: flags plus validated configuration rollout |

## Branch Protection and Rulesets

Protection turns a convention into a rule: nobody can push directly to a protected branch, delete it or force-push it, and merges need review and passing checks.

On GitHub, use **repository rulesets** rather than the older branch protection rules. Several rulesets can apply to the same branch, and the strictest setting wins. They can target branches or tags by pattern, be defined once for a whole organisation, and be read by anyone with read access. They are also JSON, so you can keep them in version control:

```json
{
  "name": "protect-main",
  "target": "branch",
  "enforcement": "active",
  "conditions": {
    "ref_name": { "include": ["~DEFAULT_BRANCH"], "exclude": [] }
  },
  "bypass_actors": [
    { "actor_id": 123456, "actor_type": "Team", "bypass_mode": "pull_request" }
  ],
  "rules": [
    { "type": "deletion" },
    { "type": "non_fast_forward" },
    { "type": "required_linear_history" },
    {
      "type": "pull_request",
      "parameters": {
        "required_approving_review_count": 1,
        "dismiss_stale_reviews_on_push": true,
        "require_code_owner_review": true,
        "require_last_push_approval": true,
        "required_review_thread_resolution": true
      }
    },
    {
      "type": "required_status_checks",
      "parameters": {
        "strict_required_status_checks_policy": false,
        "required_status_checks": [
          { "context": "build" },
          { "context": "test" }
        ]
      }
    }
  ]
}
```

Apply it with `gh api --method POST repos/OWNER/REPO/rulesets --input protect-main.json`, or manage it with the Terraform GitHub provider's `github_repository_ruleset` resource.

| Rule | Effect |
|------|--------|
| `deletion`, `non_fast_forward` | Block deleting the branch and force-pushing to it |
| `pull_request` | All changes arrive through a PR with the required approvals |
| `dismiss_stale_reviews_on_push` | New commits invalidate earlier approvals, so approval always covers the final diff |
| `require_code_owner_review` | Owners listed in `CODEOWNERS` for the touched paths must approve |
| `require_last_push_approval` | Someone other than the last pusher must approve, closing the "push after approval" gap |
| `required_status_checks` | Named CI jobs must pass; `strict_required_status_checks_policy` also requires the branch to be up to date with the base |
| `required_linear_history` | Only squash or rebase merges, no merge commits (drop it if your strategy uses merge commits) |
| `bypass_actors` | Explicit, audited exceptions instead of blanket admin bypass |

GitLab offers the equivalent through **protected branches**, **approval rules**, and **push rules**; Bitbucket through **branch restrictions** and **merge checks**.

### Merge Queues

A green check proves that a pull request passed against the `main` it was tested on, not the `main` it will land on. Suppose one pull request renames a function and another adds a call to the old name. Neither conflicts, both are green, and together they break the build.

Requiring branches to be up to date (`strict` mode) prevents this, but every merge then forces everyone else to update and rerun CI. A **merge queue** does the work for you. It builds temporary branches containing `main` plus the pull requests ahead, tests them in parallel, and advances `main` only to a state that passed:

<figure class="fig fig--wide">
<svg viewBox="0 0 730 260" role="img" aria-label="Timeline of a merge queue testing three pull requests in parallel; the second fails and the third is retested without it.">
<path class="grid" d="M210 30V214"/>
<text x="210" y="232" class="t2" text-anchor="middle">0</text>
<path class="grid" d="M310 30V214"/>
<text x="310" y="232" class="t2" text-anchor="middle">5</text>
<path class="grid" d="M410 30V214"/>
<text x="410" y="232" class="t2" text-anchor="middle">10</text>
<path class="grid" d="M510 30V214"/>
<text x="510" y="232" class="t2" text-anchor="middle">15</text>
<path class="grid" d="M610 30V214"/>
<text x="610" y="232" class="t2" text-anchor="middle">20</text>
<path class="grid" d="M710 30V214"/>
<text x="710" y="232" class="t2" text-anchor="middle">25</text>
<text x="460" y="250" class="t2" text-anchor="middle">Minutes since the pull requests were queued (one CI run takes 10)</text>
<text x="10" y="58" class="th">main + 1</text>
<rect class="w3" x="210" y="36" width="200" height="34" rx="4"/>
<text x="310" y="58" text-anchor="middle">pass</text>
<text x="10" y="103" class="th">main + 1 + 2</text>
<rect class="w2" x="210" y="81" width="200" height="34" rx="4"/>
<text x="310" y="103" text-anchor="middle">fail</text>
<text x="10" y="148" class="th">main + 1 + 2 + 3</text>
<rect class="box" x="210" y="126" width="200" height="34" rx="4"/>
<text x="310" y="148" text-anchor="middle">discarded</text>
<text x="10" y="193" class="th">main + 1 + 3</text>
<rect class="w3" x="410" y="171" width="200" height="34" rx="4"/>
<text x="510" y="193" text-anchor="middle">pass</text>
<text x="420" y="58" class="t2 th">PR 1 merges</text>
<text x="420" y="103" class="t2 th">PR 2 leaves the queue</text>
<text x="618" y="193" class="t2 th">PR 3 merges</text>
</svg>
<figcaption>Three pull requests, tested in parallel as cumulative states of <code>main</code>. PR 2 breaks in combination with PR 1, so it is ejected and everything behind it is retested. Both good changes land in 20 minutes. Testing strictly one at a time would take 30.</figcaption>
</figure>

Parallel testing is a bet that the pull requests ahead will pass. If each fails in the queue with probability $p$, a pull request with $k$ others ahead avoids a restart with probability $(1-p)^k$. At $p = 1\%$ and $k = 10$ that is 90%. At $p = 10\%$ it is 35%, and the queue spends most of its CI time on discarded runs. **Fix flaky tests before you turn on a queue.**

On GitHub, add a `merge_queue` rule to the ruleset, and make CI workflows trigger on `merge_group` as well as `pull_request`. Without that trigger the required checks never report and the queue stalls. GitLab calls the feature **merge trains**. With a queue you no longer need `strict` mode.

## Stacked Pull Requests

**Stacking** splits a large change into a chain of small, dependent branches. Each pull request targets the branch below it, so a reviewer sees one layer at a time while the author carries on with the next:

```mermaid
gitGraph
    commit id: "main"
    branch api/schema
    commit id: "schema"
    branch api/endpoints
    commit id: "endpoints"
    branch api/client
    commit id: "client"
```

The work is in keeping the stack consistent when something below changes. If `main` moves or you amend a lower layer, rebase from the *top* branch and let Git carry the others along (2.38+):

```bash
git switch api/client                     # top of the stack
git rebase --update-refs origin/main      # rebases all three branches at once
git push --force-with-lease origin api/schema api/endpoints api/client

git config --global rebase.updateRefs true   # make it the default
```

### When the bottom layer merges

A merge commit causes no trouble. A squash or rebase merge does, because the commits now on `main` are not the ones your upper branches contain:

<figure class="fig fig--wide">
<svg viewBox="0 0 730 384" role="img" aria-label="Three stages of a two-branch stack: before, after the lower pull request is squash-merged, and after rebasing the upper branch.">
<rect class="box" x="5" y="5" width="720" height="118" rx="8"/>
<text x="17" y="29" class="th">1. Before</text>
<text x="17" y="49" class="t2">two stacked branches</text>
<path class="edge" d="M300 45C335.0 45 335.0 85 370 85"/>
<path class="edge" d="M370 85L440 85"/>
<circle class="f1" cx="300" cy="45" r="14"/>
<text x="300" y="50" class="inv th" text-anchor="middle">A</text>
<circle class="f2" cx="370" cy="85" r="14"/>
<text x="370" y="90" class="inv th" text-anchor="middle">S</text>
<circle class="f3" cx="440" cy="85" r="14"/>
<text x="440" y="90" class="inv th" text-anchor="middle">E</text>
<rect class="box" x="327.2" y="34" width="45.6" height="22" rx="4"/>
<text x="350" y="49.5" class="t2" text-anchor="middle">main</text>
<rect class="box" x="339.8" y="100" width="60.4" height="22" rx="4"/>
<text x="370" y="115.5" class="t2" text-anchor="middle">schema</text>
<rect class="box" x="398.7" y="100" width="82.6" height="22" rx="4"/>
<text x="440" y="115.5" class="t2" text-anchor="middle">endpoints</text>
<rect class="box" x="5" y="133" width="720" height="118" rx="8"/>
<text x="17" y="157" class="th">2. PR 1 squash-merged</text>
<text x="17" y="177" class="t2">endpoints still contains S</text>
<path class="edge" d="M300 173L440 173"/>
<path class="edge" d="M300 173C335.0 173 335.0 213 370 213"/>
<path class="edge" d="M370 213L440 213"/>
<circle class="f1" cx="300" cy="173" r="14"/>
<text x="300" y="178" class="inv th" text-anchor="middle">A</text>
<circle class="f2" cx="440" cy="173" r="14"/>
<text x="440" y="178" class="inv th" text-anchor="middle">S*</text>
<circle class="f2" cx="370" cy="213" r="14"/>
<text x="370" y="218" class="inv th" text-anchor="middle">S</text>
<circle class="f3" cx="440" cy="213" r="14"/>
<text x="440" y="218" class="inv th" text-anchor="middle">E</text>
<rect class="box" x="467.2" y="162" width="45.6" height="22" rx="4"/>
<text x="490" y="177.5" class="t2" text-anchor="middle">main</text>
<rect class="box" x="398.7" y="228" width="82.6" height="22" rx="4"/>
<text x="440" y="243.5" class="t2" text-anchor="middle">endpoints</text>
<rect class="w4" x="545.4" y="208" width="149.2" height="22" rx="4"/>
<text x="620" y="223.5" class="t2 th" text-anchor="middle">PR 2 shows S again</text>
<rect class="box" x="5" y="261" width="720" height="118" rx="8"/>
<text x="17" y="285" class="th">3. After rebase --onto</text>
<text x="17" y="305" class="t2">only E is replayed</text>
<path class="edge" d="M300 301L370 301"/>
<path class="edge" d="M370 301L440 301"/>
<circle class="f1" cx="300" cy="301" r="14"/>
<text x="300" y="306" class="inv th" text-anchor="middle">A</text>
<circle class="f2" cx="370" cy="301" r="14"/>
<text x="370" y="306" class="inv th" text-anchor="middle">S*</text>
<circle class="f3" cx="440" cy="301" r="14"/>
<text x="440" y="306" class="inv th" text-anchor="middle">E′</text>
<rect class="box" x="347.2" y="318" width="45.6" height="22" rx="4"/>
<text x="370" y="333.5" class="t2" text-anchor="middle">main</text>
<rect class="box" x="398.7" y="318" width="82.6" height="22" rx="4"/>
<text x="440" y="333.5" class="t2" text-anchor="middle">endpoints</text>
<rect class="w3" x="549.1" y="296" width="141.8" height="22" rx="4"/>
<text x="620" y="311.5" class="t2 th" text-anchor="middle">PR 2 shows only E</text>
</svg>
<figcaption>Why a squash breaks the next layer. S* on <code>main</code> has the content of S but a different identity, so Git does not know that <code>endpoints</code> already has it. The repair is to replay only the commits above the old <code>schema</code> tip.</figcaption>
</figure>

```bash
git fetch origin
git switch api/client
git rebase --update-refs --onto origin/main api/schema   # replay only what is above api/schema
```

`--onto` names the new base, and the last argument names the old one, so keep the local `api/schema` branch until this is done.

### Tool support

GitHub made stacked pull requests generally available in October 2026. It shows the stack on each pull request, applies the trunk's rules to every layer, merges several layers as one operation, and rebases the remaining layers after the bottom one lands. Stacks across forks are not supported. The `gh stack` extension does the local work:

```bash
gh extension install github/gh-stack
gh stack init api/schema          # first branch, based on the default branch
gh stack add api/endpoints        # next layer, on top
gh stack submit                   # push and open or update the pull requests
gh stack sync                     # fetch, rebase, push after something changed
```

Graphite, `ghstack`, `spr`, git-town and Sapling offer similar workflows, some of them on other hosts.

## Release Branching Strategy

For products that ship numbered versions and support more than one of them (installed software, SDKs, mobile apps), a release branch lets a version stabilize while development continues on the mainline. Web services deployed continuously from `main` usually do not need release branches.

### Release Branch Workflow

A release branch is cut from the mainline, receives only fixes, and is tagged at release. Fixes flow back to the mainline so they are not lost.

```mermaid
gitGraph
    commit id: "A"
    commit id: "B"
    branch release/1.0
    checkout release/1.0
    commit id: "bump 1.0.0" tag: "v1.0.0"
    checkout main
    commit id: "feature C"
    commit id: "fix-42"
    checkout release/1.0
    cherry-pick id: "fix-42" tag: "v1.0.1"
    checkout main
    commit id: "feature D"
```

`fix-42` lands on `main` first and is then cherry-picked onto `release/1.0`, where the copy is tagged `v1.0.1`. Features C and D never reach the release branch.

There are two ways to keep fixes consistent between a release branch and the mainline:

| Approach | How | Used by |
|----------|-----|---------|
| **Upstream first** | Fix lands on `main` first, then is cherry-picked to each supported release branch | Trunk-based teams, Chromium, the Linux kernel stable trees |
| **Merge back** | Fix lands on the release branch, which is later merged into `main` (and `develop`) | Git Flow |

Prefer upstream first. If you forget the second step, the bug stays in an old version, where someone will notice. With merge back, a forgotten second step makes the bug reappear in the *next* release. `git cherry-pick -x` records the source commit, and `git cherry` finds the fixes you have not carried over:

```bash
git cherry -v release/1.0 main      # "+" is missing from release/1.0, "-" is already there
```

### Managing Releases

Git Flow style, with `develop` as the integration branch:

```bash
git switch -c release/2.0 develop

# only release preparation: version bump, changelog, fixes
git commit -am "Bump version to 2.0.0"

git switch main
git merge --no-ff release/2.0
git tag -a v2.0.0 -m "Release 2.0.0"
git push origin main v2.0.0

git switch develop
git merge --no-ff release/2.0             # carry stabilization fixes back
git branch -d release/2.0
```

Trunk-based style, cutting from `main` and patching upstream first:

```bash
git switch -c release/2.0 main && git push -u origin release/2.0
git tag -a v2.0.0 -m "Release 2.0.0" && git push origin v2.0.0

# later: a fix merged to main as abc1234 is back-ported
git switch release/2.0
git cherry-pick -x abc1234
git tag -a v2.0.1 -m "Release 2.0.1" && git push origin release/2.0 v2.0.1
```

Annotated tags (`-a`) carry an author, date, and message and are what `git describe` uses; sign them (`-s`) if consumers verify releases.

### Semantic Versioning with Branches

[Semantic Versioning](https://semver.org/) (`MAJOR.MINOR.PATCH`) maps naturally onto branch and tag names:

| Change | Version bump | Where it happens |
|--------|--------------|------------------|
| Breaking API change | MAJOR (`1.4.2` to `2.0.0`) | New `release/2.0` branch |
| Backward-compatible feature | MINOR (`1.4.2` to `1.5.0`) | New `release/1.5` branch |
| Backward-compatible fix | PATCH (`1.4.2` to `1.4.3`) | Commit or cherry-pick on existing `release/1.4`; tag `v1.4.3` |

Name release branches by `MAJOR.MINOR` (`release/1.4`) and let tags carry the patch number; one branch then serves every patch release in that line. Tools such as semantic-release, release-please, and changesets derive the next version and changelog from Conventional Commit messages, removing manual version bumps.

## Common Pitfalls and Solutions

| Problem | Cause | Remedy |
|---------|-------|--------|
| Frequent, painful merge conflicts | Long-lived branches drifting from `main` | Merge small PRs daily; hide unfinished work behind flags; sync often (below) |
| Re-resolving the same conflict repeatedly | Repeated rebases of a long branch | Enable `rerere` (`git config --global rerere.enabled true`) to replay recorded resolutions |
| Hundreds of stale branches | No cleanup after merge | Turn on "automatically delete head branches"; prune locally (below) |
| `main` broken by two individually green PRs | Semantic conflict between PRs tested in isolation | Merge queue |
| Teammate's commits overwritten | Plain `git push --force` on a shared branch | Use `--force-with-lease`; forbid force-push on shared branches by rule |
| Team members following different workflows | Undocumented or unenforced conventions | Document the strategy in `CONTRIBUTING.md`; enforce with rulesets and CI |

Keeping a feature branch current:

```bash
git fetch origin
git rebase origin/main          # your own branch only; merge origin/main if others share it
git push --force-with-lease
```

Only rebase branches that nobody else has based work on; see the [golden rule of rebasing](branching.html#integrating-merge-vs-rebase).

Cleaning up local branches:

```bash
git config --global fetch.prune true      # drop deleted remote-tracking refs on every fetch

# delete local branches already merged into main
git branch --merged main | grep -vE '^\*|^\+|\bmain$|\bdevelop$' | xargs -r git branch -d

# list branches whose upstream was deleted: usual after a squash merge, which
# "git branch --merged" cannot detect. Check each one, then git branch -D
git for-each-ref --format='%(refname:short) %(upstream:track)' refs/heads \
  | awk '$2 == "[gone]" {print $1}'
```

## Tools and Automation

Local hooks give fast feedback, but anyone can skip them with `--no-verify`. Rules that must hold belong on the server.

### Git Hooks

A `pre-push` hook receives each ref being pushed on standard input, so it can check the *destination* branch rather than whichever branch happens to be checked out:

```bash
#!/usr/bin/env bash
# .git/hooks/pre-push  (chmod +x)
# Refuse direct pushes to protected branches.
protected='^refs/heads/(main|develop)$'

while read -r local_ref local_sha remote_ref remote_sha; do
  if [[ "$remote_ref" =~ $protected ]]; then
    echo "pre-push: direct push to ${remote_ref#refs/heads/} is not allowed; open a pull request." >&2
    exit 1
  fi
done
exit 0
```

Hooks in `.git/hooks` are not version controlled. To share them, either commit a directory and point Git at it (`git config core.hooksPath .githooks`), or use the [pre-commit](https://pre-commit.com/) framework, which installs pinned hook versions from a checked-in config:

```yaml
# .pre-commit-config.yaml
repos:
  - repo: https://github.com/pre-commit/pre-commit-hooks
    rev: v6.0.0
    hooks:
      - id: no-commit-to-branch
        args: ['--branch', 'main', '--branch', 'develop']
      - id: check-merge-conflict
      - id: check-added-large-files
```

Run `pre-commit install` once per clone, and `pre-commit autoupdate` to bump the pinned `rev` values.

### CI/CD Integration

Server-side checks cannot be skipped. This GitHub Actions workflow rejects PRs whose branch names do not follow the convention. It needs no checkout. It passes the branch name through an environment variable because anyone who opens a pull request chooses that name. An expression written directly inside `run:` is pasted into the script before the shell parses it, so a crafted branch name could run commands.

{% raw %}
```yaml
name: Branch name
on:
  pull_request:
    branches: [main, develop]

permissions: {}

jobs:
  validate:
    runs-on: ubuntu-latest
    steps:
      - name: Validate branch name
        env:
          BRANCH: ${{ github.head_ref }}
        run: |
          if [[ ! "$BRANCH" =~ ^(feature|fix|bugfix|hotfix|release|chore|docs|refactor|test)/([A-Z]+-[0-9]+-)?[a-z0-9._-]+$ ]]; then
            echo "::error::Branch '$BRANCH' must match <type>/[KEY-123-]<lowercase-name>"
            exit 1
          fi
```
{% endraw %}

Add the job's check name (`validate`) to the ruleset's required status checks so it gates merges. If you use a merge queue, this workflow also needs `merge_group:` among its triggers and an `if: github.event_name == 'pull_request'` condition on the step, because queue runs have no `head_ref`.

## See also

- [Branching Strategies](branching.html): the workflows these techniques support
- [Conflicts & Recovery](git/conflict-and-recovery.html): resolving conflicts and undoing a bad force-push
- [CI/CD: Deployment Strategies](ci-cd/deployment.html): canary and blue-green releases, which complement flags
- [About rulesets](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-rulesets/about-rulesets), [merge queues](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/configuring-pull-request-merges/managing-a-merge-queue) and [stacked pull requests](https://docs.github.com/en/pull-requests/reference/stacked-pull-requests), GitHub Docs
- [Feature Toggles](https://martinfowler.com/articles/feature-toggles.html), Pete Hodgson: flag categories and lifecycle
