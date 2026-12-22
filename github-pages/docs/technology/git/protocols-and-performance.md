---
layout: docs
title: "Git Internals: Protocols, Packs & Performance"
description: "How a fetch works out what to send, how packfiles compress history, and how to keep a very large repository fast."
permalink: /docs/technology/git/protocols-and-performance.html
---

The [object model](object-model.html) explains what Git stores; this page explains how it moves and compacts that data. By the end you should be able to read a slow clone or fetch as a specific cause (too many refs, too many packs, poor deltas, too much history) and pick the feature that addresses it. Versions are current as of Git 2.98 (21 December 2026).

## Transports

Git can reach a remote repository in several ways. All of the "smart" transports run the same protocol; they differ only in how bytes get to the server-side `git upload-pack` (for fetch) or `git receive-pack` (for push) process.

| Transport | URL form | Authentication | Notes |
|-----------|----------|----------------|-------|
| **Smart HTTP(S)** | `https://host/repo.git` | HTTP auth, tokens, credential helpers | Most common; stateless request/response, works through proxies and CDNs |
| **SSH** | `git@host:repo.git`, `ssh://host/repo.git` | SSH keys | One long-lived bidirectional connection |
| **Local** | `/path/to/repo`, `file:///path` | Filesystem permissions | Plain paths hard-link objects on the same filesystem; `file://` uses the normal protocol |
| **Git daemon** | `git://host/repo.git` | None | Unauthenticated and unencrypted; read-only mirrors only |
| **Dumb HTTP** | `https://host/repo.git` | HTTP auth | Legacy: the client downloads raw files; no negotiation |

SSH keys, tokens and credential helpers are covered in [Authentication & Access Control](auth-and-access-control.html).

## Protocol Versions

The original protocol (v0, and v1, which only adds a version line) begins with the server advertising **every ref** it has. For a repository with hundreds of thousands of refs (forges store one ref per pull request), that advertisement alone can be megabytes, even when the client wants a single branch.

**Protocol v2** fixes this by making the conversation command-based: after a short capability advertisement, the client issues explicit commands and asks only for the refs it needs. It has been the default for fetch and clone since Git 2.26 (2020), and it falls back to v0 automatically when a server does not support it.

| | v0 / v1 | v2 |
|---|---|---|
| **First message** | Server lists all refs plus capabilities | Server lists capabilities and commands only |
| **Ref listing** | Always complete | `ls-refs` with prefix filters (for example, only `refs/heads/main`) |
| **Structure** | One monolithic exchange per service | Separate commands: `ls-refs`, `fetch`, `object-info` (sizes without downloading), `bundle-uri` |
| **Extensibility** | New capabilities squeezed into the ref advertisement | New commands and arguments without breaking old clients |
| **Push** | Supported | Not defined; `git push` still uses the v0 `receive-pack` exchange |

```bash
git config --global protocol.version 2              # already the default
GIT_TRACE_PACKET=1 git ls-remote origin main        # watch the pkt-line exchange
```

All versions frame messages as *pkt-lines*: a 4-hex-digit length prefix followed by the payload. The special packet `0000` (flush) ends a section, and in v2 `0001` (delimiter) separates the parts of a command.

## Fetching: Want/Have Negotiation

A fetch has to answer one question cheaply: which objects does the server have that the client lacks? The client does not list its objects. Instead it names the commits it *wants* (the remote ref tips it is missing) and the commits it *has* (its own recent commits). Once the server finds enough common commits, it knows that everything reachable from a common commit is already on the client, and sends a pack containing only the rest.

<figure class="fig">
<svg viewBox="0 0 720 172" role="img" aria-label="Commit graph during a fetch: the server wants F, the client offers Y, X and C, and the server recognises C as common">
  <defs><marker id="prA" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <path class="edge" d="M77.0 70.0L123.0 70.0"/>
  <path class="edge" d="M157.0 70.0L203.0 70.0"/>
  <path class="edge" d="M237.0 70.0L283.0 70.0"/>
  <path class="edge" d="M317.0 70.0L363.0 70.0"/>
  <path class="edge" d="M397.0 70.0L443.0 70.0"/>
  <path class="edge" d="M232.8 81.2L287.2 128.8"/>
  <path class="edge" d="M317.0 140.0L363.0 140.0"/>
  <circle class="box" cx="60" cy="70" r="16"/>
  <text class="t2" x="60" y="74.5" text-anchor="middle">A</text>
  <circle class="box" cx="140" cy="70" r="16"/>
  <text class="t2" x="140" y="74.5" text-anchor="middle">B</text>
  <circle class="box" cx="220" cy="70" r="16"/>
  <text class="t2" x="220" y="74.5" text-anchor="middle">C</text>
  <circle class="w2" cx="300" cy="70" r="16"/>
  <text class="t2" x="300" y="74.5" text-anchor="middle">D</text>
  <circle class="w2" cx="380" cy="70" r="16"/>
  <text class="t2" x="380" y="74.5" text-anchor="middle">E</text>
  <circle class="w2" cx="460" cy="70" r="16"/>
  <text class="t2" x="460" y="74.5" text-anchor="middle">F</text>
  <circle class="w1" cx="300" cy="140" r="16"/>
  <text class="t2" x="300" y="144.5" text-anchor="middle">X</text>
  <circle class="w1" cx="380" cy="140" r="16"/>
  <text class="t2" x="380" y="144.5" text-anchor="middle">Y</text>
  <text class="th" x="490" y="66">origin/main on the server</text>
  <text class="tm" x="490" y="84">want F</text>
  <text class="th" x="410" y="136">your local main</text>
  <text class="tm" x="410" y="154">have Y, have X, have C ...</text>
  <path class="edge" d="M220 40V50" marker-end="url(#prA)"/>
  <text class="th" x="220" y="30" text-anchor="middle">server: ACK C</text>
  <rect class="dash s2" x="276" y="38" width="208" height="64" rx="8"/>
  <text class="t2" x="380" y="28" text-anchor="middle">sent in the pack</text>
</svg>
<figcaption>The server has never seen X or Y, so it ignores them. C is the first commit both sides know. One acknowledged commit stands for its whole history, so C, B, A and all their files stay out of the pack.</figcaption>
</figure>

```mermaid
sequenceDiagram
    participant C as Client (git fetch)
    participant S as Server (upload-pack)
    C->>S: connect, request protocol v2
    S-->>C: capabilities: ls-refs, fetch, object-format, ...
    C->>S: ls-refs (ref-prefix refs/heads/main)
    S-->>C: 9fceb02 refs/heads/main
    C->>S: fetch: want 9fceb02, have a1b2c3, have d4e5f6, ...
    S-->>C: acknowledgments: ACK d4e5f6, ready
    S-->>C: same response: packfile over side-band
    Note over C: index-pack verifies the pack,<br/>then refs/remotes/origin/main is updated
```

Key details:

- **Haves are sent in batches**, newest first. The default `consecutive` negotiation walks back one commit at a time; `fetch.negotiationAlgorithm=skipping` jumps exponentially further back, converging faster on long divergent histories at the cost of a possibly larger pack.
- **The server replies `ready`** when it has found a common base for every want, and the pack follows in the same response. The client sends `done` only to end the negotiation itself, as in a clone, where it has nothing to offer.
- **Side-band multiplexing** carries the pack on channel 1, progress messages on channel 2 and fatal errors on channel 3 over the same stream.
- **Reachability bitmaps** (below) let the server compute "objects reachable from the wants but not from the haves" as a bitmap subtraction instead of walking the graph, which is what makes clones of very large repositories fast to start.
- **Pack reuse**: when bitmaps are available, the server can send whole runs of an existing packfile verbatim instead of re-deltifying objects.

[`remote_protocol.py`](../../../code-examples/technology/git/remote_protocol.py) simulates negotiation and delta compression; [`repository_operations.py`](../../../code-examples/technology/git/repository_operations.py) models clone, fetch and push.

## Pushing

Push runs in the other direction against `git receive-pack`, and uses the v0-style exchange even when fetches use v2.

```mermaid
sequenceDiagram
    participant C as Client (git push)
    participant S as Server (receive-pack)
    S-->>C: ref advertisement + capabilities (report-status, atomic, push-options, ...)
    C->>S: commands: "old-oid new-oid refs/heads/main"
    C->>S: thin pack with objects the server lacks
    Note over S: index-pack, connectivity check,<br/>pre-receive and update hooks
    S-->>C: report-status: "ok refs/heads/main" or "ng ... reason"
    Note over S: post-receive hook (CI triggers, notifications)
```

- Each command carries the ref's **expected old value**, so a push is a compare-and-swap. A non-fast-forward update is rejected unless forced; `--force-with-lease` makes a forced push fail if the remote ref moved since you last fetched it.
- The client sends a **thin pack**: deltas may refer to base objects the server already has but that are not in the pack. The server "fixes" the pack by appending those bases before storing it.
- `git push --atomic` requests that all ref updates in one push succeed or fail together. Without it, each ref is updated independently.
- Server-side hooks (`pre-receive`, `update`, `post-receive`) enforce policy such as protected branches, signed commits or secret scanning; see [Hooks](algorithms-and-operations.html#hooks).

### Capabilities Worth Knowing

| Capability | Direction | Purpose |
|------------|-----------|---------|
| `side-band-64k` | Both | Multiplex pack data, progress and errors |
| `ofs-delta` | Both | Allow deltas that reference their base by pack offset (smaller than by OID) |
| `thin-pack` | Both | Allow deltas against objects the receiver already has |
| `shallow`, `deepen-since`, `deepen-not` | Fetch | Truncated-history clones |
| `filter` | Fetch | Partial clone: omit objects matching a filter |
| `object-format` | Both | Negotiate SHA-1 or SHA-256 |
| `bundle-uri` | Fetch (v2) | Point the client at pre-built bundles to download first |
| `promisor-remote` | Fetch (v2) | Advertise additional remotes (for example, large-object stores) that can serve missing objects |
| `atomic`, `push-options`, `report-status` | Push | All-or-nothing pushes, free-form options for server hooks, per-ref results |

## Pack and Index Formats

A packfile stores many objects in one file, most of them as deltas against similar objects. Each `.pack` is accompanied by an `.idx` (and usually a `.rev`) with the same hash in its name.

### The Packfile (`.pack`)

<figure class="fig">
<svg viewBox="0 0 720 226" role="img" aria-label="Layout of a real packfile with six objects. The older version of a file is stored as a 65-byte delta against the newer one">
  <defs><marker id="prB" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="box" x="10" y="34" width="88" height="46" rx="3"/>
  <text class="th" x="54" y="54" text-anchor="middle">header</text>
  <text class="tm" x="54" y="72" text-anchor="middle">12</text>
  <text class="t2" x="10" y="28">0</text>
  <rect class="w1" x="102" y="34" width="72" height="46" rx="3"/>
  <text class="th" x="138" y="54" text-anchor="middle">commit</text>
  <text class="tm" x="138" y="72" text-anchor="middle">126</text>
  <text class="t2" x="102" y="28">12</text>
  <rect class="w1" x="178" y="34" width="72" height="46" rx="3"/>
  <text class="th" x="214" y="54" text-anchor="middle">commit</text>
  <text class="tm" x="214" y="72" text-anchor="middle">95</text>
  <text class="t2" x="178" y="28">138</text>
  <rect class="w1" x="254" y="34" width="136" height="46" rx="3"/>
  <text class="th" x="322" y="54" text-anchor="middle">blob (new)</text>
  <text class="tm" x="322" y="72" text-anchor="middle">2,319</text>
  <text class="t2" x="254" y="28">233</text>
  <rect class="w1" x="394" y="34" width="56" height="46" rx="3"/>
  <text class="th" x="422" y="54" text-anchor="middle">tree</text>
  <text class="tm" x="422" y="72" text-anchor="middle">44</text>
  <text class="t2" x="394" y="28">2552</text>
  <rect class="w1" x="454" y="34" width="56" height="46" rx="3"/>
  <text class="th" x="482" y="54" text-anchor="middle">tree</text>
  <text class="tm" x="482" y="72" text-anchor="middle">44</text>
  <text class="t2" x="454" y="28">2596</text>
  <rect class="w2" x="514" y="34" width="92" height="46" rx="3"/>
  <text class="th" x="560" y="54" text-anchor="middle">blob (old)</text>
  <text class="tm" x="560" y="72" text-anchor="middle">65</text>
  <text class="t2" x="514" y="28">2640</text>
  <rect class="box" x="610" y="34" width="96" height="46" rx="3"/>
  <text class="th" x="658" y="54" text-anchor="middle">checksum</text>
  <text class="tm" x="658" y="72" text-anchor="middle">20</text>
  <text class="t2" x="610" y="28">2705</text>
  <path class="edge" d="M560 82C560 118 322 118 322 86" marker-end="url(#prB)"/>
  <text class="t2" x="441" y="126" text-anchor="middle">base is 2,407 bytes back</text>
  <path class="edge dash" d="M514 84L120 164"/>
  <path class="edge dash" d="M606 84L650 164"/>
  <rect class="box" x="120" y="166" width="150" height="32" rx="3"/>
  <text class="tm" x="195" y="187" text-anchor="middle">type 6, size 62</text>
  <text class="t2" x="195" y="216" text-anchor="middle">2 bytes</text>
  <rect class="w2" x="270" y="166" width="150" height="32" rx="3"/>
  <text class="tm" x="345" y="187" text-anchor="middle">offset -2407</text>
  <text class="t2" x="345" y="216" text-anchor="middle">2 bytes</text>
  <rect class="w2" x="420" y="166" width="230" height="32" rx="3"/>
  <text class="tm" x="535" y="187" text-anchor="middle">delta program, zlib</text>
  <text class="t2" x="535" y="216" text-anchor="middle">61 bytes</text>
</svg>
<figcaption>A complete 2,725-byte pack from a two-commit repository, with the byte offset above each entry (widths not to scale). The numbers inside are packed sizes. The file is 9,234 bytes in its new version and 9,232 in its old one; the old one costs 65.</figcaption>
</figure>

Git reads pack versions 2 and 3 but writes only version 2. Each entry starts with a variable-length header whose first byte holds a 3-bit type and the low bits of the uncompressed size; further bytes (7 bits each) extend the size. Unlike loose objects, packed objects omit the `<type> <size>\0` header; Git reconstructs it when computing an object's ID.

| Type | Code | Stored as |
|------|:----:|-----------|
| `OBJ_COMMIT` | 1 | Whole object, zlib-compressed |
| `OBJ_TREE` | 2 | Whole object |
| `OBJ_BLOB` | 3 | Whole object |
| `OBJ_TAG` | 4 | Whole object |
| `OBJ_OFS_DELTA` | 6 | Delta; base identified by a negative offset within this pack |
| `OBJ_REF_DELTA` | 7 | Delta; base identified by its object ID (used in thin packs) |

### Delta Encoding

A delta is a small program that rebuilds the target object from a base. It starts with the base and target sizes, followed by two kinds of instruction:

| Instruction | First byte | Meaning |
|-------------|------------|---------|
| **Copy** | `1xxxxxxx` | Copy `size` bytes starting at `offset` in the base. The seven low bits say which of up to 4 offset bytes and 3 size bytes follow |
| **Insert** | `0xxxxxxx` (non-zero) | Append the next 1-127 literal bytes carried in the instruction |

Changing one line in a 180-line, 9 KB text file and committing it gives this:

<figure class="fig">
<svg viewBox="0 0 720 204" role="img" aria-label="A delta with two copy instructions and one insert rebuilds a 9,232-byte file from a 9,234-byte base">
  <defs><marker id="prC" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="14" y="20">Base: the new version, 9,234 bytes</text>
  <rect class="w1" x="14" y="30" width="423.012" height="34" rx="0"/>
  <rect class="box" x="437.012" y="30" width="3.81092" height="34" rx="0"/>
  <rect class="w1" x="440.823" y="30" width="263.177" height="34" rx="0"/>
  <text class="tm" x="225.506" y="52" text-anchor="middle">bytes 0 to 5,660</text>
  <text class="tm" x="572.411" y="52" text-anchor="middle">bytes 5,712 to 9,233</text>
  <path class="edge" d="M225.5 66V112" marker-end="url(#prC)"/>
  <path class="edge" d="M572.4 66V112" marker-end="url(#prC)"/>
  <text class="t2" x="233.506" y="94">copy(0, 5661): 3 bytes</text>
  <text class="t2" x="580.411" y="94">copy(5712, 3522): 5 bytes</text>
  <rect class="w1" x="14" y="116" width="423.012" height="34" rx="0"/>
  <rect class="w2" x="437.012" y="116" width="3.66147" height="34" rx="0"/>
  <rect class="w1" x="440.673" y="116" width="263.177" height="34" rx="0"/>
  <path class="edge" d="M438.8 178V154" marker-end="url(#prC)"/>
  <text class="t2" x="438.805" y="194" text-anchor="middle">insert 49 literal bytes: 50 bytes</text>
  <text class="th" x="14" y="170">Target: the old version, 9,232 bytes</text>
</svg>
<figcaption>The delta from the pack above, decoded; bars to scale. Two sizes (4 bytes) plus three instructions make 62 bytes in all.</figcaption>
</figure>

Git finds matching regions with a Rabin-style rolling hash over 16-byte blocks of the base.

Deltas can chain: a base may itself be a delta. The chain length is capped by `pack.depth` (default 50), trading smaller packs against the CPU cost of resolving long chains on read. Git usually deltifies older versions against newer ones, so the most recently used versions are the cheapest to read.

### The Pack Index (`.idx`)

A pack is only useful if an object can be found without scanning it. The version-2 index provides that lookup:

| Section | Contents |
|---------|----------|
| Header | Magic `\377tOc`, version 2 |
| Fan-out table | 256 counts: entry *i* is the number of objects whose first byte is at most *i* |
| Object names | All object IDs in the pack, sorted |
| CRC32 table | Checksum of each packed entry, so data can be copied between packs during a repack without silently propagating corruption |
| Offsets | 4-byte pack offsets; if the high bit is set, the value indexes the 8-byte table instead (for packs over 2 GiB) |
| Large offsets | 8-byte offsets |
| Trailer | Pack checksum and index checksum |

Looking up an object is a fan-out lookup on its first byte, which narrows the search to about 1/256 of the table, followed by a binary search in that slice, and then a jump to the offset in the pack.

For example, in a pack of 66,000 objects, the fan-out entry for byte `0x9e` might read 41,020 and the one for `0x9f` 41,280. An ID that starts with `9f` must then be among those 260 names, which a binary search settles in about eight comparisons instead of the seventeen a search of the whole table would take.

### Companion Files

| File | Purpose |
|------|---------|
| `pack-*.rev` | Reverse index: maps pack position to index position, so "which object is at offset X" and on-disk ordering are cheap (written by default) |
| `pack-*.bitmap` | Reachability bitmaps for selected commits (below) |
| `pack-*.mtimes` | Per-object modification times for a *cruft pack*, which holds unreachable objects until they expire |
| `pack-*.keep`, `pack-*.promisor` | Markers: do not repack this pack; objects here came from a promisor remote (partial clone) |
| `multi-pack-index` | One sorted OID index across many packs (below) |

The on-disk format of the staging-area index (`.git/index`) is a different file with a similar name; it is described in [Object Model & Storage](object-model.html#index-staging-area-structure).

## How `pack-objects` Chooses Deltas

`git pack-objects` builds every pack, whether for a push, a fetch response or a local repack. Finding a good base for each object is the expensive part, so Git uses heuristics:

1. **Enumerate** the objects to pack (by walking history, or from bitmaps).
2. **Sort** candidates by type, then by a hash of their path name, then by size, so versions of the same file end up next to each other.
3. **Slide a window** (`pack.window`, default 10) over the sorted list and try each object against the others in the window as a delta base, keeping the smallest result that respects `pack.depth`.
4. **Reuse** existing deltas from source packs wherever possible instead of recomputing them. `git repack -f` forces recomputation.

The weak point is step 2. The classic name hash is dominated by the last characters of the path, so in monorepos with many files named `index.js` or `CHANGELOG.md` in different directories, unrelated files collide and good bases fall outside the window. Two recent options address this:

| Option | Since | Effect |
|--------|-------|--------|
| `--name-hash-version=2` (`pack-objects`, `repack`) | Git 2.49 | A path hash that also considers directory names, reducing collisions between same-named files |
| `--path-walk` (`pack-objects`, `repack`) | Git 2.51, extended in 2.55 | Walk objects grouped by full path, delta each path's versions against each other, then run a normal cross-path pass. Can shrink packs of repositories with many same-named files considerably; works with blobless and sparse filters since 2.55, and alongside bitmaps and delta islands since 2.56 |

**Delta islands** (`pack.island`) solve a different problem on servers that store many forks in one object pool: they restrict deltas to bases that belong to the same fork, so a fetch of one fork never has to send an object whose base only exists in another.

## Structures for Fast Graph Queries

Large repositories are slow mainly because common operations need to walk millions of commits and objects. Git keeps several optional, rebuildable caches alongside the object store to avoid that.

| Structure | Answers | How |
|-----------|---------|-----|
| **commit-graph** | "What are this commit's parents, tree and date?", "Can A reach B?" | Fixed-width records per commit, plus *generation numbers* (corrected commit dates) that let walks stop early; can be split into incremental layers |
| **Changed-path Bloom filters** | "Did this commit touch `path`?" | A Bloom filter per commit stored in the commit-graph; `git log -- path` skips commits that definitely did not change the path |
| **Reachability bitmaps** | "Which objects are reachable from these commits?" | One EWAH-compressed bitmap per selected commit, one bit per object in the pack (or MIDX); set operations replace graph walks for clone, fetch and `rev-list --count` |
| **Multi-pack index (MIDX)** | "Where is object X?" across many packs | One sorted index spanning all packs, avoiding a lookup per pack; can carry its own bitmaps and, since Git 2.50, be written incrementally as a chain of layers |
| **Pseudo-merge bitmaps** | Reachability from thousands of ref tips at once | Precomputed bitmaps for groups of refs (Git 2.46+), useful on servers with very many refs |

```bash
git commit-graph write --reachable --changed-paths
git config commitGraph.changedPaths true        # write Bloom filters by default (Git 2.52+)
git multi-pack-index write --bitmap
git rev-list --count --all --use-bitmap-index
```

## Repository Maintenance

Loose objects accumulate with every commit and fetch, packs multiply, and caches go stale. Two front-ends clean this up:

- **`git gc`** does everything at once: packs refs, consolidates packs, writes a cruft pack for unreachable objects and prunes expired ones. On large repositories the all-into-one repack can take minutes.
- **`git maintenance`** splits the work into independent tasks that can run incrementally, on a schedule, in the background.

Many commands, such as `git commit` and `git fetch`, finish by starting `git maintenance run --auto` in the background, which does nothing until enough loose objects or packs have piled up.

| Task | What it does |
|------|--------------|
| `commit-graph` | Incrementally updates the commit-graph |
| `prefetch` | Fetches from remotes into `refs/prefetch/` so the user's next `git fetch` has little to download (does not touch `refs/remotes/`) |
| `loose-objects` | Packs loose objects in batches and deletes the loose copies |
| `incremental-repack` | Uses the MIDX to expire unreferenced packs and combine small ones, without an all-into-one repack |
| `geometric-repack` | Combines small packs and loose objects so that pack sizes stay in a geometric progression (below) |
| `gc` | Runs `git gc` |
| `pack-refs`, `reflog-expire`, `worktree-prune`, `rerere-gc` | Housekeeping for refs, reflogs, worktrees and conflict-resolution records |

Which tasks run is controlled by `maintenance.strategy`:

| Strategy | Behaviour |
|----------|-----------|
| `geometric` | Geometric repacking plus keeping auxiliary data up to date and expiring reflogs; recommended for large repositories and the default for manual `git maintenance run` since Git 2.54 |
| `incremental` | Set by `git maintenance register`/`start`: hourly `prefetch` and `commit-graph`, daily `loose-objects` and `incremental-repack`, weekly `pack-refs`; scheduled runs never call `gc` |
| `gc` | The classic behaviour: run `git gc` |
| `none` | Nothing, unless tasks are enabled individually; the default for scheduled runs until `register` or `start` sets one |

**Geometric repacking** (`git repack --geometric=2 -d`) keeps packs in a geometric progression by object count: each pack must hold at least twice as many objects as the next smaller one. When the rule is broken, Git merges the smallest packs, and keeps adding the next one up until the progression holds again. The cost follows recent growth rather than repository size.

<figure class="fig">
<svg viewBox="0 0 720 268" role="img" aria-label="Six packs before and three packs after a geometric repack with factor two">
  <text class="th" x="20" y="20">Before: six packs</text>
  <path class="axis" d="M20 186H390"/>
  <rect class="w1" x="28" y="44.784" width="46" height="141.216" rx="2"/>
  <text class="tm" x="51" y="38.784" text-anchor="middle">95,000</text>
  <text class="t2" x="81" y="206" text-anchor="middle">3.2x</text>
  <rect class="w1" x="89" y="73.0544" width="46" height="112.946" rx="2"/>
  <text class="tm" x="112" y="67.0544" text-anchor="middle">30,000</text>
  <text class="t2" x="142" y="206" text-anchor="middle">10x</text>
  <rect class="w2" x="150" y="129.527" width="46" height="56.4728" rx="2"/>
  <text class="tm" x="173" y="123.527" text-anchor="middle">3,000</text>
  <text class="t2" x="203" y="206" text-anchor="middle">2x</text>
  <rect class="w2" x="211" y="146.527" width="46" height="39.4728" rx="2"/>
  <text class="tm" x="234" y="140.527" text-anchor="middle">1,500</text>
  <text class="th" x="264" y="206" text-anchor="middle">1.7x</text>
  <rect class="w2" x="272" y="159.056" width="46" height="26.9444" rx="2"/>
  <text class="tm" x="295" y="153.056" text-anchor="middle">900</text>
  <text class="th" x="325" y="206" text-anchor="middle">1.5x</text>
  <rect class="w2" x="333" y="169" width="46" height="17" rx="2"/>
  <text class="tm" x="356" y="163" text-anchor="middle">600</text>
  <text class="th" x="440" y="20">After: three packs</text>
  <path class="axis" d="M440 186H680"/>
  <rect class="w1" x="448" y="44.784" width="46" height="141.216" rx="2"/>
  <text class="tm" x="471" y="38.784" text-anchor="middle">95,000</text>
  <text class="t2" x="501" y="206" text-anchor="middle">3.2x</text>
  <rect class="w1" x="509" y="73.0544" width="46" height="112.946" rx="2"/>
  <text class="tm" x="532" y="67.0544" text-anchor="middle">30,000</text>
  <text class="t2" x="562" y="206" text-anchor="middle">5x</text>
  <rect class="w3" x="570" y="112.527" width="46" height="73.4728" rx="2"/>
  <text class="tm" x="593" y="106.527" text-anchor="middle">6,000</text>
  <path class="s2" d="M147 222H384"/>
  <text class="t2" x="265" y="242" text-anchor="middle">rolled up: 1,500 is less than twice 900, and the</text>
  <text class="t2" x="265" y="258" text-anchor="middle">merged 3,000 would be too close to the next 3,000</text>
  <text class="t2" x="560" y="242" text-anchor="middle">every step is at least 2x</text>
</svg>
<figcaption>Objects per pack (bar height is logarithmic) and the ratio between neighbours. The two large packs are not touched, so the cost is 6,000 objects rather than 131,000. Computed with the rule in Git's <code>repack-geometry.c</code>.</figcaption>
</figure>

Git 2.55 extends this with an incremental repack strategy that compacts MIDX layers without ever repacking everything into one pack.

```bash
# Scheduled, background maintenance (systemd timers, launchd, cron or Task Scheduler)
git maintenance start
git maintenance run --task=commit-graph --task=incremental-repack
git maintenance is-needed                  # Git 2.53+: report whether tasks are due

# Manual, heavier operations
git repack --geometric=2 -d --write-midx   # incremental consolidation
git repack -a -d -f --window=250 --depth=50 --path-walk   # full re-delta; slow
git gc --prune=now                         # only when no other Git process is running
```

`git gc --aggressive` recomputes every delta with a window of 250; it can shrink a repository imported from another VCS, but on ordinary repositories it is rarely worth its cost. Pruning with `--prune=now` while another process is writing objects can corrupt the repository, which is why the default grace period is two weeks.

[`performance_optimization.py`](../../../code-examples/technology/git/performance_optimization.py) models geometric repacking, bitmap selection and pack statistics.

## Working with Large Repositories

No single technique makes a huge repository fast; each one trims a different dimension. Three of them change how much history you download:

<figure class="fig">
<svg viewBox="0 0 720 168" role="img" aria-label="Pack sizes of four kinds of clone of the Git project repository">
  <text class="tm" x="158" y="33" text-anchor="end">Full</text>
  <rect class="w1" x="168" y="14" width="400" height="28" rx="2"/>
  <text class="t2" x="368" y="33" text-anchor="middle">319 MiB, 414,729 objects</text>
  <text class="tm" x="158" y="71" text-anchor="end">--filter=blob:none</text>
  <rect class="w2" x="168" y="52" width="147.618" height="28" rx="2"/>
  <text class="t2" x="323.618" y="71">118 MiB, 250,522 objects</text>
  <text class="tm" x="158" y="109" text-anchor="end">--filter=tree:0</text>
  <rect class="w3" x="168" y="90" width="45.214" height="28" rx="2"/>
  <text class="t2" x="221.214" y="109">36 MiB, 84,356 objects</text>
  <text class="tm" x="158" y="147" text-anchor="end">--depth=1</text>
  <rect class="w4" x="168" y="128" width="16.6384" height="28" rx="2"/>
  <text class="t2" x="192.638" y="147">13 MiB, 4,987 objects</text>
</svg>
<figcaption>Pack size of <code>git clone --bare --single-branch --no-tags</code> of Git's own repository (83,337 commits, at 2.98.0), measured on 22 December 2026. With a filter, a normal clone then also downloads the blobs of the files it checks out.</figcaption>
</figure>

The blobless clone keeps every commit and directory listing, so `git log` and merges work normally, for a little over a third of the download. The shallow clone is smaller still but has no history at all.

| Technique | Trims | Command | Trade-off |
|-----------|-------|---------|-----------|
| **Shallow clone** | History depth | `git clone --depth=1` | Cheap for CI; `log`, `blame` and merge-base computation stop at the boundary, and deepening later is expensive for the server |
| **Blobless partial clone** | Historical file contents | `git clone --filter=blob:none` | Full history of commits and trees; blobs are fetched on demand, so `blame` or diffs of old revisions trigger downloads |
| **Treeless partial clone** | Historical trees and blobs | `git clone --filter=tree:0` | Smallest clone with full commit history; most history operations fetch trees on demand. Best for build machines that only check out |
| **Size-limited clone** | Large files | `--filter=blob:limit=1m` | Useful when a few binary files dominate |
| **Sparse checkout** | Files in the working tree | `git sparse-checkout set <dirs>` | Cone mode (the default) matches whole directories and is fast; combine with a blobless clone so unused blobs are never downloaded |
| **Sparse index** | Size of `.git/index` | `git sparse-checkout set --sparse-index <dirs>` | Directories outside the cone are single index entries |
| **Filesystem monitor** | `stat()` calls in `status` | `git config core.fsmonitor true` | Built-in daemon on macOS, Windows and (since 2.55) Linux |
| **Bundle URIs** | Server CPU on clone | `git clone --bundle-uri=<url>` | Client first downloads a pre-built bundle (often from a CDN), then fetches only the rest |
| **Git LFS** | Large binaries in history | `git lfs track "*.psd"` | Separate storage service; pointer files in Git |

In a blobless clone, missing blobs are fetched one at a time as commands need them, which is slow for operations that touch many files. **`git backfill`** (Git 2.49+) downloads them in batches up front, grouped by path so the server can send good deltas; since Git 2.54 it accepts revision and pathspec arguments to limit what it fetches.

```bash
# Monorepo-style setup: full history, no historical blobs, only the needed directories
git clone --filter=blob:none --sparse https://example.com/big/repo.git
cd repo
git sparse-checkout set services/payments libs/common
git backfill                        # optional: prefetch blobs for the checked-out paths' history

# Or let scalar apply the recommended settings (partial clone, sparse checkout,
# fsmonitor, background maintenance) in one step
scalar clone https://example.com/big/repo.git
```

As a blobless clone is used, it accumulates blobs again. `git repack -a -d --filter=blob:limit=1m --drop-filtered` (Git 2.56+) deletes local copies above the limit that the remote can supply.

`scalar`, shipped with Git since 2.38, is a thin wrapper that configures the features above for large repositories and registers the clone for background maintenance.

### Diagnosing Repository Size and Speed

```bash
git count-objects -vH                 # loose vs packed objects, size on disk
git repo structure                    # Git 2.52+: counts and sizes of refs and objects
git verify-pack -v .git/objects/pack/pack-*.idx | sort -k3 -n | tail   # largest objects
GIT_TRACE2_PERF=1 git status          # per-phase timings
GIT_TRACE_PACKET=1 git fetch          # protocol traffic
```

For a deeper audit (largest blobs, widest trees, longest delta chains), the third-party `git-sizer` tool reports repository metrics against thresholds known to cause trouble at hosting providers.

## See also

- [Object Model & Storage](object-model.html): the objects and on-disk layout these protocols transfer
- [Algorithms & Operations](algorithms-and-operations.html): diff, merge, rebase and bisect
- [Authentication & Access](auth-and-access-control.html): credentials for SSH and HTTPS remotes
- [Git Command Reference](../git-reference.html): clone, fetch, push, gc and maintenance command syntax
