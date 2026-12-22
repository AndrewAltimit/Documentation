---
layout: docs
title: Git
description: "How Git stores and moves history, and where to find each topic: first steps, commands, team workflows, recovery and internals."
permalink: /docs/technology/git/
---

**Git** is a distributed version control system, written by Linus Torvalds in 2005 for the Linux kernel and maintained since that year by Junio Hamano. Underneath a large set of commands is a small design. Git stores every file, directory and commit as an immutable *object* named by the hash of its contents. On top of those objects sits a handful of movable *references*, such as branches. Once you can picture those two layers, most commands turn out to do one of two things: add objects, or move a reference.

## The design in one picture

<figure class="fig fig--wide">
<svg viewBox="0 0 770 330" role="img" aria-label="Two commits, their trees and their blobs. Both root trees point at the same README blob; only app.py has two versions.">
<defs><marker id="objects-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<text x="62" y="20" class="th" text-anchor="middle">References</text>
<text x="212" y="20" class="th" text-anchor="middle">Commits</text>
<text x="372" y="20" class="th" text-anchor="middle">Root trees</text>
<text x="520" y="20" class="th" text-anchor="middle">Subtrees</text>
<text x="688" y="20" class="th" text-anchor="middle">Blobs</text>
<rect class="hot" x="17" y="51" width="90" height="22" rx="4"/>
<text x="62" y="66.5" class="t2 th" text-anchor="middle">HEAD</text>
<rect class="hot" x="17" y="101" width="90" height="22" rx="4"/>
<text x="62" y="116.5" class="t2 th" text-anchor="middle">main</text>
<rect class="box" x="17" y="251" width="90" height="22" rx="4"/>
<text x="62" y="266.5" class="t2" text-anchor="middle">tag v1.0</text>
<path class="edge" d="M62 73V99" marker-end="url(#objects-a)"/>
<path class="edge" d="M107 112C130 112 130 103 150 103" marker-end="url(#objects-a)"/>
<path class="edge" d="M107 262H150" marker-end="url(#objects-a)"/>
<rect class="w1" x="152" y="80" width="120" height="46" rx="6"/>
<text x="212" y="99" class="th" text-anchor="middle">Greet the world</text>
<text x="212" y="117" class="tm" text-anchor="middle">4b507bb</text>
<rect class="w1" x="152" y="239" width="120" height="46" rx="6"/>
<text x="212" y="258" class="th" text-anchor="middle">Add app</text>
<text x="212" y="276" class="tm" text-anchor="middle">b42c1d3</text>
<path class="edge" d="M212 126V237" marker-end="url(#objects-a)"/>
<text x="220" y="186" class="t2">parent</text>
<rect class="w2" x="320" y="80" width="104" height="46" rx="6"/>
<text x="372" y="99" class="th" text-anchor="middle">/</text>
<text x="372" y="117" class="tm" text-anchor="middle">17b6cd9</text>
<rect class="w2" x="320" y="239" width="104" height="46" rx="6"/>
<text x="372" y="258" class="th" text-anchor="middle">/</text>
<text x="372" y="276" class="tm" text-anchor="middle">60546c2</text>
<path class="edge" d="M272 103H318" marker-end="url(#objects-a)"/>
<path class="edge" d="M272 262H318" marker-end="url(#objects-a)"/>
<rect class="w2" x="470" y="50" width="100" height="46" rx="6"/>
<text x="520" y="69" class="th" text-anchor="middle">src/</text>
<text x="520" y="87" class="tm" text-anchor="middle">b6dcf64</text>
<rect class="w2" x="470" y="269" width="100" height="46" rx="6"/>
<text x="520" y="288" class="th" text-anchor="middle">src/</text>
<text x="520" y="306" class="tm" text-anchor="middle">ef6ad67</text>
<path class="edge" d="M424 92C445 92 445 73 468 73" marker-end="url(#objects-a)"/>
<path class="edge" d="M424 273C445 273 445 292 468 292" marker-end="url(#objects-a)"/>
<rect class="w3" x="618" y="50" width="140" height="46" rx="6"/>
<text x="688" y="69" class="th" text-anchor="middle">app.py (new)</text>
<text x="688" y="87" class="tm" text-anchor="middle">9f69d32</text>
<rect class="hot" x="618" y="160" width="140" height="46" rx="6"/>
<text x="688" y="179" class="th" text-anchor="middle">README.md</text>
<text x="688" y="197" class="tm" text-anchor="middle">0805455</text>
<rect class="w3" x="618" y="269" width="140" height="46" rx="6"/>
<text x="688" y="288" class="th" text-anchor="middle">app.py (old)</text>
<text x="688" y="306" class="tm" text-anchor="middle">11b15b1</text>
<path class="edge" d="M570 73H616" marker-end="url(#objects-a)"/>
<path class="edge" d="M570 292H616" marker-end="url(#objects-a)"/>
<path class="edge" d="M424 112C520 112 500 176 616 176" marker-end="url(#objects-a)"/>
<path class="edge" d="M424 254C520 254 500 190 616 190" marker-end="url(#objects-a)"/>
</svg>
<figcaption>A real two-commit repository. The second commit changed only <code>src/app.py</code>, so it added one blob, one subtree, one root tree and one commit. <code>README.md</code> did not change, its hash did not change, and both snapshots point at the same blob.</figcaption>
</figure>

Read it from left to right. A branch is a name for one commit. A commit names one root tree and its parent commit. A tree lists names and points at blobs (file contents) and other trees. Several everyday facts follow from this:

| Property | Consequence |
|----------|-------------|
| **Commits are snapshots**, not diffs | Any revision can be checked out directly. A diff is computed when you ask for one. Deltas exist only as compression inside pack files |
| **Names are hashes of content** | Identical content is stored once. A commit's hash covers its tree and its parents, so it vouches for all the history behind it |
| **Objects never change** | "Rewriting" history creates new commits beside the old ones. The old ones remain until garbage collection, so most mistakes can be undone |
| **Branches are pointers** | Creating or deleting a branch writes one small reference, whatever the size of the project |
| **History is a directed acyclic graph** | Merge, rebase, bisect and `log` are graph algorithms |
| **Every clone is complete** | Committing, branching and searching history need no network, and any full clone can restore a lost server |

You can check the figure yourself. `git cat-file -p <hash>` prints any object, and `git ls-tree -r HEAD` lists the blobs in the current snapshot.

## Where to go

**Using Git**

- [Git Crash Course](../git-crash-course.html): the everyday workflow from the beginning, with an [interactive commit graph](../git-crash-course.html#practise-on-a-live-graph).
- [Command Reference](../git-reference.html): syntax by task, with the notation for naming commits and ranges.
- [Conflicts & Recovery](conflict-and-recovery.html): resolving conflicts, the reflog, undoing a force-push, repairing a damaged repository.

**Working in a team**

- [Branching Strategies](../branching.html): GitHub Flow, GitLab Flow, Git Flow and trunk-based development, and merge versus rebase versus squash.
- [Advanced Branching](../advanced-branching-techniques.html): feature flags, rulesets, merge queues, stacked pull requests and release branches.
- [Authentication & Access](auth-and-access-control.html): SSH keys, tokens, signing, single sign-on and leaked secrets.

**How it works inside**

- [Object Model & Storage](object-model.html): object types, on-disk layout, the index and references. Read this one before the next two.
- [Algorithms & Operations](algorithms-and-operations.html): merge bases, three-way merge, rebase, bisect and hooks.
- [Protocols & Performance](protocols-and-performance.html): the wire protocol, pack files, maintenance and very large repositories.

## Where Git is heading

The current release is **Git 2.98**, published on 21 December 2026. The version number jumped from 2.56 on purpose, to signal that the next major version is close. The project's plan is to publish 2.99 and 3.0 together in spring 2027 with the same features. Version 2.99 keeps today's defaults and becomes a long-term support release; 3.0 switches on the breaking changes below.

| Change | Git 2.x today | Git 3.0 plan |
|--------|-------|--------------|
| Object hash for new repositories | SHA-1 with collision detection; opt in with `git init --object-format=sha256` | SHA-256. Existing SHA-1 repositories keep working |
| Reference storage for new repositories | Loose files plus `packed-refs`; opt in with `git init --ref-storage-format=reftable` (`--ref-format` before 2.98) | [Reftable](object-model.html#ref-storage-backends) |
| Default branch name | `master`, with a hint to configure it | `main` |
| Bare repositories found by walking up directories | Accepted (`safe.bareRepository=all`) | Only when named explicitly, so that a bare repository hidden inside a clone cannot run its hooks |
| Building from source | Rust enabled by default since 2.55, but can be turned off | Rust required |
| `git whatchanged`, `git pack-redundant` | Refuse to run without `--i-still-use-this` | Removed; use `git log --raw` for the first |
| Grafts, remotes in `.git/branches/` and `.git/remotes/` | Still work | Removed; use `git replace` and configured remotes |

`git checkout` is not going away, even though `git switch` and `git restore` cover its two jobs.

A repository uses one hash function for life, and SHA-256 and SHA-1 repositories cannot exchange objects, so hosting support decides when SHA-256 is practical. GitLab and Forgejo accept SHA-256 repositories. GitHub opened a public preview in December 2026, where the format is chosen when the repository is created.

## See also

- [CI/CD](../ci-cd/): what runs after a push
- [Monorepos & Builds](../../advanced/monorepo/): Git at the scale of one repository for a whole company
- [BreakingChanges](https://git-scm.com/docs/BreakingChanges): the Git project's own list for 3.0
- [What's new in Git 2.56](https://about.gitlab.com/blog/whats-new-in-git-2-56-0/): GitLab's account of the 2.98, 2.99 and 3.0 schedule
