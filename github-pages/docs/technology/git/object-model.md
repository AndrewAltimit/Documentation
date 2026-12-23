---
layout: docs
title: "Git Internals: Object Model & Storage"
description: "What Git stores and how: blobs, trees, commits and tags named by their hash, plus the index and the references that point into them."
permalink: /docs/technology/git/object-model.html
---

Git is a content-addressable object store with a version-control interface built on top. Once you know the four object types and how they are named, most of Git's behaviour stops being surprising: why branches are cheap, why a rebase changes every later commit ID, why deleted work can usually be found again. This page builds the store from the bottom up, then adds the index and the references. Packfiles and the network protocol are on [Protocols & Performance](protocols-and-performance.html).

## Content-Addressable Storage

The object database is a key-value store. The key is the hash of an object's contents, the *object ID* (OID); the value is the object itself. Nothing in the store can be edited in place: changing a single byte produces a different hash and therefore a different object.

Every object is hashed with a short header that records its type and size:

```text
<type> SP <size in bytes> NUL <content>
```

The OID is `SHA-1(header + content)` in a default repository, or `SHA-256(header + content)` in a SHA-256 repository. A *loose* object is that same byte string compressed with zlib and written to `.git/objects/<first 2 hex digits>/<remaining digits>`.

<figure class="fig">
<svg viewBox="0 0 720 268" role="img" aria-label="Byte layout of a blob object and of a tree object that embeds the blob ID, each hashed with SHA-1 to give its own ID">
  <defs><marker id="omA" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="10" y="20">Blob for greeting.txt: 13 bytes</text>
  <rect class="w1" x="10" y="32" width="98" height="30" rx="3"/>
  <text class="tm" x="59" y="52" text-anchor="middle">blob 6\0</text>
  <text class="t2" x="59" y="79" text-anchor="middle">header, 7 bytes</text>
  <rect class="box" x="108" y="32" width="84" height="30" rx="3"/>
  <text class="tm" x="150" y="52" text-anchor="middle">hello\n</text>
  <text class="t2" x="150" y="79" text-anchor="middle">content, 6</text>
  <path class="edge" d="M200 47H262" marker-end="url(#omA)"/>
  <text class="t2" x="231" y="39" text-anchor="middle">SHA-1</text>
  <text class="tm" x="272" y="52">ce013625030ba8dba906f756967f9e9ca394464a</text>
  <text class="th" x="10" y="130">Tree for the directory that holds it: 48 bytes</text>
  <rect class="w1" x="10" y="142" width="112" height="30" rx="3"/>
  <text class="tm" x="66" y="162" text-anchor="middle">tree 40\0</text>
  <text class="t2" x="66" y="189" text-anchor="middle">header, 8</text>
  <rect class="box" x="122" y="142" width="98" height="30" rx="3"/>
  <text class="tm" x="171" y="162" text-anchor="middle">100644 </text>
  <text class="t2" x="171" y="189" text-anchor="middle">mode, 7</text>
  <rect class="box" x="220" y="142" width="182" height="30" rx="3"/>
  <text class="tm" x="311" y="162" text-anchor="middle">greeting.txt\0</text>
  <text class="t2" x="311" y="189" text-anchor="middle">name, 13</text>
  <rect class="w3" x="402" y="142" width="280" height="30" rx="3"/>
  <text class="tm" x="542" y="162" text-anchor="middle">ce013625…a394464a</text>
  <text class="t2" x="542" y="189" text-anchor="middle">the blob ID as 20 raw bytes</text>
  <path class="edge" d="M542 60V136" marker-end="url(#omA)"/>
  <path class="edge" d="M346 200V236" marker-end="url(#omA)"/>
  <text class="t2" x="356" y="222">SHA-1</text>
  <text class="tm" x="346" y="256" text-anchor="middle">57e9529754dc514a3ec10db2ff882018fbe1fcbf</text>
</svg>
<figcaption>Drawn to scale, one byte per unit. The file name is in the tree, never in the blob, so renaming a file writes a new tree and no new blob. Because the tree contains the blob's ID, a change to the file must change the tree's ID too.</figcaption>
</figure>

Three properties follow directly from this design:

| Property | Why it holds | Consequence |
|----------|--------------|-------------|
| **Deduplication** | Identical content always hashes to the same OID | A file that appears in 1,000 commits, or is copied or renamed, is stored once |
| **Integrity** | An OID is a checksum of the object it names | Corruption is detectable; `git fsck` re-hashes objects to verify them |
| **Tamper-evidence** | Commits and trees embed the OIDs of what they point to | A commit ID commits to its entire tree and history (a Merkle DAG) |

The OID of a blob depends only on its bytes, never on its filename or location. You can reproduce Git's hashing with a few lines of Python:

```python
import hashlib, zlib

content = b"hello\n"
header = f"blob {len(content)}\0".encode()

oid = hashlib.sha1(header + content).hexdigest()   # ce013625030ba8dba906f756967f9e9ca394464a
loose = zlib.compress(header + content)             # bytes stored under .git/objects/ce/
```

```bash
$ echo "hello" | git hash-object --stdin
ce013625030ba8dba906f756967f9e9ca394464a
```

### Change one byte

The repository below has two files at the top level, one in `src/`, and a single commit. Its object IDs are computed from your text by the same rule Git uses, so a real repository with these contents produces the same IDs. It opens with one character added to `src/main.py`. Undo that, then try changing only the commit message, or only the time.

{% include lab.html id="git-objects" title="Hash a small repository" caption="Select any object to see the exact bytes that are hashed. Editing src/main.py makes four objects new (the blob, src/, the root tree and the commit) and leaves the other two alone. Editing the message, or committing one second later, makes only a new commit." %}

A small edit to the input flips about half of the 160 bits in the commit ID. That is why an ID can serve as a checksum: no nearby input gives a nearby hash.

[`content_addressable_storage.py`](../../../code-examples/technology/git/content_addressable_storage.py) builds trees, commits and tags the same way in Python, and reproduces the commit IDs in the figure [below](#the-object-graph).

### Hash Functions: SHA-1 and SHA-256

Git was designed around SHA-1, which is no longer collision-resistant (the 2017 SHAttered attack produced two colliding PDFs, and the 2020 "Shambles" chosen-prefix attack made practical forgeries cheaper). Git's response has two parts:

| | SHA-1 repositories | SHA-256 repositories |
|---|---|---|
| **Status** | Default for new repositories in Git 2.x | Supported; opt in with `git init --object-format=sha256` or `init.defaultObjectFormat=sha256` |
| **OID length** | 20 bytes (40 hex digits) | 32 bytes (64 hex digits) |
| **Collision defence** | Git uses a hardened SHA-1 implementation (SHA-1DC) that detects the known collision-attack patterns and refuses such objects | Collision resistance of SHA-256 itself |
| **Interoperability** | Works with every forge and tool | You cannot push or fetch between a SHA-256 and a SHA-1 repository. GitLab and Forgejo host SHA-256 repositories; GitHub has offered them in public preview since 3 December 2026 |

A repository's hash is fixed when it is created. SHA-256 becomes the default for new repositories in Git 3.0, and SHA-1 repositories stay fully supported. As of Git 2.98 (21 December 2026) there is still no finished translation layer that would let one repository exchange objects with both kinds of remote. Before choosing SHA-256, check that your tools accept 64-digit IDs: scripts that match `[0-9a-f]{40}` are the usual casualty. The [Git hub](./) lists the other planned 3.0 changes.

## The Four Object Types

| Object | Represents | Points to | Content |
|--------|------------|-----------|---------|
| **Blob** | File contents | Nothing | Raw bytes only; no name, mode or timestamp |
| **Tree** | One directory level | Blobs, sub-trees and (for submodules) commits | Sorted list of `(mode, name, OID)` entries |
| **Commit** | A snapshot plus its place in history | Exactly one tree and zero or more parent commits | Tree, parents, author, committer, optional signature, message |
| **Tag** (annotated) | A named, signable pointer | Any object, usually a commit | Target OID and type, tag name, tagger, message, optional signature |

A lightweight tag is not an object at all: it is only a reference under `refs/tags/` that points straight at a commit.

### Trees and File Modes

A tree is a binary list of entries, each encoded as `<mode> SP <name> NUL <raw OID bytes>`. `git cat-file -p` renders it in a readable form:

```bash
$ git cat-file -p 'HEAD^{tree}'
100644 blob 0805455a24b6c68fbc38d0fa5d121f735984285d	README.md
100644 blob ce013625030ba8dba906f756967f9e9ca394464a	greeting.txt
040000 tree 417851adf15bb424f22bae1866a6c3f1a6c0739c	src
```

Git records only a handful of modes; it does not store full Unix permissions, ownership or timestamps.

| Mode | Meaning |
|------|---------|
| `100644` | Regular file |
| `100755` | Executable file |
| `120000` | Symbolic link (the blob holds the link target) |
| `040000` | Sub-directory (a tree); stored as `40000`, without the leading zero |
| `160000` | Gitlink: a submodule, recorded as a commit OID in another repository |

Because a tree is itself hashed, an unchanged directory keeps its OID from one commit to the next, and its whole subtree is shared rather than copied. Comparing two trees can therefore skip any sub-tree whose OID has not changed, which is why `git diff` between distant commits of a large project is fast.

### Commits

A commit is a small text object:

```bash
$ git cat-file -p HEAD
tree d87b810b9bc691a5f0130af7ddff0ade467fe3eb
parent 9becb69f55124866b46ce310fe9eb398df6c4de3
author Jane Dev <jane@example.com> 1758531600 +0200
committer Jane Dev <jane@example.com> 1758531600 +0200

Say hello
```

| Header | Notes |
|--------|-------|
| `tree` | Exactly one; the full snapshot of the project |
| `parent` | None for a root commit, one for an ordinary commit, two or more for a merge |
| `author` / `committer` | Name, email, Unix timestamp and UTC offset. They differ after a rebase, cherry-pick or `git am`: the author wrote the change, the committer applied it |
| `gpgsig` | Optional OpenPGP, SSH or X.509 signature over the rest of the commit (see [Authentication & Access Control](auth-and-access-control.html)) |
| `encoding`, `mergetag` | Optional: non-UTF-8 message encoding, and embedded signed tags of merged commits |

A commit stores a complete snapshot, not a diff. Diffs are computed on demand by comparing trees, and delta compression happens separately, inside packfiles.

### Annotated Tags

```bash
$ git cat-file -p v1.0
object a56fb301552460c0a7b45a3c8d62c538d83ad531
type commit
tag v1.0
tagger Jane Dev <jane@example.com> 1758531600 +0200

Release 1.0
```

If the tag is signed, the signature follows the message. Since the object carries its own name, target and tagger, a signed tag stays verifiable even if the `refs/tags/v1.0` reference is later moved or deleted.

## The Object Graph

Commits point to trees and parents; trees point to blobs and sub-trees. The result is a Merkle directed acyclic graph (DAG): history is the commit chain, and each commit roots a tree of the project at that moment.

<figure class="fig">
<svg viewBox="0 0 720 344" role="img" aria-label="Object graph of two commits. The second commit adds new objects for the changed file, its directory, the root tree and the commit, and shares two unchanged blobs with the first">
  <defs><marker id="omB" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <path class="edge" d="M476 63H246" marker-end="url(#omB)"/>
  <text class="t2" x="361" y="55" text-anchor="middle">parent</text>
  <path class="edge" d="M160 86V116" marker-end="url(#omB)"/>
  <path class="edge" d="M571 86V116" marker-end="url(#omB)"/>
  <path class="edge" d="M120 162L80 202" marker-end="url(#omB)"/>
  <path class="edge" d="M170 162L262 202" marker-end="url(#omB)"/>
  <path class="edge" d="M200 162L400 202" marker-end="url(#omB)"/>
  <path class="edge" d="M611 162L642 202" marker-end="url(#omB)"/>
  <path class="edge" d="M561 162L462 202" marker-end="url(#omB)"/>
  <path class="edge" d="M531 162L324 202" marker-end="url(#omB)"/>
  <path class="edge" d="M75 248V288" marker-end="url(#omB)"/>
  <path class="edge" d="M647 248V288" marker-end="url(#omB)"/>
  <rect class="w1" x="76" y="40" width="168" height="46" rx="4"/>
  <text class="th" x="160" y="59" text-anchor="middle">commit C1</text>
  <text class="tm" x="160" y="77" text-anchor="middle">9becb69</text>
  <rect class="w2" x="478" y="40" width="186" height="46" rx="4"/>
  <text class="th" x="571" y="59" text-anchor="middle">commit C2 (main)</text>
  <text class="tm" x="571" y="77" text-anchor="middle">a56fb30</text>
  <rect class="w1" x="95" y="118" width="130" height="46" rx="4"/>
  <text class="th" x="160" y="137" text-anchor="middle">tree /</text>
  <text class="tm" x="160" y="155" text-anchor="middle">73dad99</text>
  <rect class="w2" x="506" y="118" width="130" height="46" rx="4"/>
  <text class="th" x="571" y="137" text-anchor="middle">tree /</text>
  <text class="tm" x="571" y="155" text-anchor="middle">d87b810</text>
  <rect class="w1" x="15" y="204" width="120" height="46" rx="4"/>
  <text class="th" x="75" y="223" text-anchor="middle">tree src/</text>
  <text class="tm" x="75" y="241" text-anchor="middle">37a4b05</text>
  <rect class="w1" x="220" y="204" width="140" height="46" rx="4"/>
  <text class="th" x="290" y="223" text-anchor="middle">blob README.md</text>
  <text class="tm" x="290" y="241" text-anchor="middle">0805455</text>
  <rect class="w1" x="370" y="204" width="140" height="46" rx="4"/>
  <text class="th" x="440" y="223" text-anchor="middle">blob greeting.txt</text>
  <text class="tm" x="440" y="241" text-anchor="middle">ce01362</text>
  <rect class="w2" x="587" y="204" width="120" height="46" rx="4"/>
  <text class="th" x="647" y="223" text-anchor="middle">tree src/</text>
  <text class="tm" x="647" y="241" text-anchor="middle">417851a</text>
  <rect class="w1" x="15" y="290" width="120" height="46" rx="4"/>
  <text class="th" x="75" y="309" text-anchor="middle">blob main.py</text>
  <text class="tm" x="75" y="327" text-anchor="middle">b80e322</text>
  <rect class="w2" x="587" y="290" width="120" height="46" rx="4"/>
  <text class="th" x="647" y="309" text-anchor="middle">blob main.py</text>
  <text class="tm" x="647" y="327" text-anchor="middle">11b15b1</text>
  <text class="t2" x="365" y="274" text-anchor="middle">shared by both commits</text>
  <text class="t2" x="160" y="24" text-anchor="middle">"Add greeting"</text>
  <text class="t2" x="571" y="24" text-anchor="middle">"Say hello": edits src/main.py</text>
</svg>
<figcaption>The same repository after a second commit that edits only <code>src/main.py</code>. Four objects are new (right). The new root tree points back at the two blobs that did not change, so a commit is a full snapshot that costs only what changed.</figcaption>
</figure>

Two consequences are worth stating precisely:

- **History cannot be rewritten in place.** Amending a commit, rebasing or filtering history creates *new* commits with new IDs; the old ones remain in the object store until nothing references them and garbage collection removes them. This is what makes the reflog-based recovery described in [Conflict Resolution & Recovery](conflict-and-recovery.html) possible.
- **A commit ID authenticates everything beneath it.** Signing one commit (or tag) vouches for the whole tree and all ancestors, provided the hash function is collision-resistant.

### Building a Commit by Hand

`git add` and `git commit` are built from *plumbing* commands that can be run directly. The session below performs the same steps without the porcelain:

```bash
# 1. Write a blob into the object store
$ echo "hello" > greeting.txt
$ git hash-object -w greeting.txt
ce013625030ba8dba906f756967f9e9ca394464a

# 2. Stage it: add an index entry (mode, OID, path)
$ git update-index --add --cacheinfo 100644,ce013625030ba8dba906f756967f9e9ca394464a,greeting.txt

# 3. Turn the index into a tree object
$ git write-tree
57e9529754dc514a3ec10db2ff882018fbe1fcbf

# 4. Create a commit pointing at that tree (add -p <parent> for non-root commits)
$ git commit-tree 57e95297 -m "Add greeting"
a7c3...                      # depends on author, timestamp and message

# 5. Move the branch to the new commit
$ git update-ref refs/heads/main a7c3...

# Inspect any object
$ git cat-file -t ce013625   # blob
$ git cat-file -s ce013625   # 6 (bytes)
$ git cat-file -p ce013625   # hello
```

The blob and tree OIDs above are deterministic: anyone running these commands gets the same values. The commit OID differs per run because it includes the author and timestamp.

## On-Disk Layout

```text
.git/
├── HEAD                  # symbolic ref, e.g. "ref: refs/heads/main"
├── config                # repository-level configuration
├── index                 # the staging area (binary)
├── objects/
│   ├── ce/0136...        # loose objects: zlib-compressed, one file per object
│   ├── info/
│   │   ├── alternates    # optional: other object stores to borrow from
│   │   └── commit-graph  # optional: precomputed commit metadata
│   └── pack/
│       ├── pack-<hash>.pack     # many objects, delta-compressed
│       ├── pack-<hash>.idx      # OID -> offset lookup for one pack
│       ├── pack-<hash>.rev      # reverse index (offset -> position)
│       ├── pack-<hash>.bitmap   # optional reachability bitmaps
│       └── multi-pack-index     # optional: one lookup across all packs
├── refs/                 # "files" backend: one file per loose ref
│   ├── heads/            #   branches
│   ├── tags/
│   └── remotes/          #   remote-tracking branches
├── packed-refs           # "files" backend: many refs in one sorted file
├── reftable/             # "reftable" backend (replaces refs/ + packed-refs)
├── logs/                 # reflogs (files backend)
├── hooks/
└── info/exclude          # repository-local ignore rules
```

New objects are written loose. Over time, `git gc` or `git maintenance` moves them into packfiles, where similar objects are stored as deltas against each other; a mature repository keeps nearly all of its objects packed. Pack, index, bitmap and multi-pack-index formats are described in [Protocols & Performance](protocols-and-performance.html#pack-and-index-formats).

Two auxiliary structures speed up history walks without changing the object model:

- **commit-graph** caches each commit's tree, parents, commit date and *generation number* in a compact, memory-mappable file, so walks such as `git log --graph` or merge-base computation avoid inflating commit objects. It can also store *changed-path Bloom filters*, which let `git log -- <path>` skip commits that certainly did not touch the path.
- **alternates** let one repository read objects from another's store, which is how forges share objects between forks and how `git clone --reference` saves disk space.

Repositories are initialized with the formats fixed at creation time:

```bash
git init                                # SHA-1 objects, "files" ref backend
git init --bare                         # no working tree (servers, mirrors)
git init --object-format=sha256         # SHA-256 objects
git init --ref-format=reftable          # reftable refs (Git 2.45+)
```

Git 2.98 renamed the last option to `--ref-storage-format`, with `init.defaultRefStorageFormat` as the matching setting. The older spellings shown here still work as aliases.

## Index (Staging Area) Structure

The index, stored in `.git/index`, is a flat, sorted list of every tracked path together with the blob OID staged for it and a cached copy of the file's `stat()` data. It serves three purposes:

1. **The proposed next commit.** `git write-tree` (and therefore `git commit`) builds tree objects directly from it.
2. **A change-detection cache.** If a file's size, mtime, inode and other `stat` fields still match the cached values, `git status` assumes the file is unchanged and skips re-hashing it.
3. **Merge-conflict storage.** During a conflicted merge a path has up to three entries, at *stages* 1 (common ancestor), 2 (ours) and 3 (theirs), instead of the usual single stage-0 entry.

The file format (documented in `gitformat-index(5)`):

| Section | Contents |
|---------|----------|
| **Header** | Signature `DIRC` ("dircache"), version (2, 3 or 4), entry count |
| **Entries**, sorted by path | ctime and mtime (seconds and nanoseconds), dev, ino, mode, uid, gid, file size, object ID (20 or 32 bytes), 16-bit flags (including the merge stage and name length), and the path |
| **Extensions** | Optional, each tagged with a 4-byte signature and length (table below) |
| **Trailer** | Hash of everything above |

<figure class="fig">
<svg viewBox="0 0 720 128" role="img" aria-label="Layout of one index entry for README.md, 72 bytes, drawn to scale">
  <text class="th" x="18" y="20">cached stat() data, 40 bytes</text>
  <text class="th" x="398" y="20">what is staged</text>
  <rect class="w1" x="18" y="32" width="76" height="34" rx="2"/>
  <text class="tm" x="56" y="54" text-anchor="middle">ctime</text>
  <text class="t2" x="56" y="84" text-anchor="middle">8</text>
  <rect class="w1" x="94" y="32" width="76" height="34" rx="2"/>
  <text class="tm" x="132" y="54" text-anchor="middle">mtime</text>
  <text class="t2" x="132" y="84" text-anchor="middle">8</text>
  <rect class="w1" x="170" y="32" width="38" height="34" rx="2"/>
  <text class="tm" x="189" y="54" text-anchor="middle">dev</text>
  <text class="t2" x="189" y="84" text-anchor="middle">4</text>
  <rect class="w1" x="208" y="32" width="38" height="34" rx="2"/>
  <text class="tm" x="227" y="54" text-anchor="middle">ino</text>
  <text class="t2" x="227" y="84" text-anchor="middle">4</text>
  <rect class="w2" x="246" y="32" width="38" height="34" rx="2"/>
  <text class="tm" x="265" y="54" text-anchor="middle">mode</text>
  <text class="t2" x="265" y="84" text-anchor="middle">4</text>
  <rect class="w1" x="284" y="32" width="38" height="34" rx="2"/>
  <text class="tm" x="303" y="54" text-anchor="middle">uid</text>
  <text class="t2" x="303" y="84" text-anchor="middle">4</text>
  <rect class="w1" x="322" y="32" width="38" height="34" rx="2"/>
  <text class="tm" x="341" y="54" text-anchor="middle">gid</text>
  <text class="t2" x="341" y="84" text-anchor="middle">4</text>
  <rect class="w1" x="360" y="32" width="38" height="34" rx="2"/>
  <text class="tm" x="379" y="54" text-anchor="middle">size</text>
  <text class="t2" x="379" y="84" text-anchor="middle">4</text>
  <rect class="w2" x="398" y="32" width="190" height="34" rx="2"/>
  <text class="tm" x="493" y="54" text-anchor="middle">object ID</text>
  <text class="t2" x="493" y="84" text-anchor="middle">20</text>
  <rect class="box" x="588" y="32" width="19" height="34" rx="2"/>
  <text class="t2" x="597.5" y="84" text-anchor="middle">2</text>
  <path class="edge" d="M597.5 90V104"/>
  <text class="t2" x="597.5" y="118" text-anchor="middle">flags: stage, name length</text>
  <rect class="w2" x="607" y="32" width="95" height="34" rx="2"/>
  <text class="tm" x="654.5" y="54" text-anchor="middle">README.md\0</text>
  <text class="t2" x="654.5" y="84" text-anchor="middle">10</text>
</svg>
<figcaption>One version 2 entry in a SHA-1 repository, to scale, with field sizes in bytes. Entries are padded with NULs to a multiple of 8. Blue fields exist only so that <code>git status</code> can skip re-reading unchanged files; orange fields are all that ends up in a tree.</figcaption>
</figure>

Versions differ only in entry encoding: version 3 adds extended flags (used for `skip-worktree` and `intent-to-add`), and version 4 prefix-compresses each path against the previous one, which substantially shrinks the index in repositories with deep directory trees.

| Extension | Signature | Purpose |
|-----------|-----------|---------|
| Cache tree | `TREE` | Tree OIDs for unchanged directories, so `write-tree` reuses them instead of rehashing |
| Resolve undo | `REUC` | Remembers conflicted stages after resolution so `git checkout -m` can recreate the conflict |
| Split index | `link` | Stores most entries in a shared base index and only changes in `.git/index`, making writes cheaper in huge repositories |
| Untracked cache | `UNTR` | Caches directory listings to speed up detection of untracked files |
| File system monitor | `FSMN` | Records the last token from a file-system watcher so only reported paths are re-checked |
| End of index entry / index entry offset table | `EOIE`, `IEOT` | Allow the index to be loaded with multiple threads |
| Sparse directory entries | `sdir` | Marks a *sparse index*, where whole directories outside a sparse-checkout cone are represented by a single tree entry |

With the built-in file-system monitor (`core.fsmonitor=true`, available on macOS and Windows and, since Git 2.55, on Linux) and a sparse index, `git status` in a very large monorepo touches only the files that actually changed rather than every tracked path.

```bash
git ls-files --stage              # mode, OID, stage number, path
git ls-files --debug README.md    # cached stat fields for one entry
git update-index --index-version 4
```

## The Three Trees

Most day-to-day commands move content between three snapshots of the project, conventionally called the "three trees":

| Tree | Stored in | Represents | Updated by |
|------|-----------|------------|------------|
| **HEAD** | The commit that `HEAD` resolves to | The last committed snapshot | `git commit`, `git reset`, `git switch` |
| **Index** | `.git/index` | The proposed next snapshot | `git add`, `git restore --staged`, `git reset` |
| **Working tree** | Files on disk | Your current edits | Your editor, `git restore`, `git switch` |

<figure class="fig">
<svg viewBox="0 0 720 312" role="img" aria-label="The three trees, the commands that copy between them, and how far each mode of git reset reaches">
  <defs><marker id="omD" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="box" x="20" y="20" width="180" height="58" rx="6"/>
  <text class="th" x="110" y="45" text-anchor="middle">HEAD</text>
  <text class="t2" x="110" y="64" text-anchor="middle">last commit</text>
  <rect class="hot" x="270" y="20" width="180" height="58" rx="6"/>
  <text class="th" x="360" y="45" text-anchor="middle">Index</text>
  <text class="t2" x="360" y="64" text-anchor="middle">next commit</text>
  <rect class="box" x="520" y="20" width="180" height="58" rx="6"/>
  <text class="th" x="610" y="45" text-anchor="middle">Working tree</text>
  <text class="t2" x="610" y="64" text-anchor="middle">files on disk</text>
  <path class="edge" d="M520 36H452" marker-end="url(#omD)"/>
  <text class="tm" x="485" y="28" text-anchor="middle">add</text>
  <path class="edge" d="M450 62H518" marker-end="url(#omD)"/>
  <text class="tm" x="485" y="80" text-anchor="middle">restore</text>
  <path class="edge" d="M270 36H202" marker-end="url(#omD)"/>
  <text class="tm" x="235" y="28" text-anchor="middle">commit</text>
  <path class="edge" d="M200 62H268" marker-end="url(#omD)"/>
  <text class="tm" x="235" y="80" text-anchor="middle">restore</text>
  <text class="tm" x="235" y="95" text-anchor="middle">--staged</text>
  <text class="t2" x="235" y="132" text-anchor="middle">git diff --staged compares</text>
  <path class="s1" d="M110 142H360"/>
  <text class="t2" x="235" y="160" text-anchor="middle">HEAD with index</text>
  <text class="t2" x="485" y="132" text-anchor="middle">git diff compares</text>
  <path class="s2" d="M360 142H610"/>
  <text class="t2" x="485" y="160" text-anchor="middle">index with working tree</text>
  <text class="th" x="20" y="196">What git reset &lt;commit&gt; overwrites</text>
  <rect class="w3" x="20" y="208" width="180" height="26" rx="4"/>
  <text class="tm" x="30" y="226">--soft</text>
  <rect class="w3" x="20" y="242" width="430" height="26" rx="4"/>
  <text class="tm" x="30" y="260">--mixed (default)</text>
  <rect class="w2" x="20" y="276" width="680" height="26" rx="4"/>
  <text class="tm" x="30" y="294">--hard</text>
  <text class="t2" x="212" y="226">moves the branch only; changes stay staged</text>
  <text class="t2" x="462" y="260">also unstages; files untouched</text>
  <text class="t2" x="690" y="294" text-anchor="end">uncommitted edits are lost</text>
</svg>
<figcaption>Read the lower half as columns under the three trees: each reset mode overwrites everything its bar passes under. Only <code>--hard</code> reaches files on disk.</figcaption>
</figure>

`git status` is a comparison of the three: "Changes to be committed" is HEAD versus the index, and "Changes not staged for commit" is the index versus the working tree. `git diff` shows index versus working tree; `git diff --staged` shows HEAD versus index.

`git reset <commit>` always moves the current branch, and so `HEAD`; the mode decides how far the change propagates. `--soft` is the usual way to squash the last few commits. `--hard` is the only one of the three that can destroy work that was never committed. Commits that `reset` moves away from remain reachable through the reflog. The [full list of modes](algorithms-and-operations.html#reset-restore-and-switch) includes the safer `--keep`.

## References

A reference ("ref") is a human-readable name for an OID. Branches, tags and remote-tracking branches are all refs; together with the reflog and the index they decide which objects are reachable, and so which survive garbage collection.

| Kind | Namespace | Points to | Moved by |
|------|-----------|-----------|----------|
| Branch | `refs/heads/*` | A commit | `commit`, `merge`, `reset`, `rebase` |
| Tag | `refs/tags/*` | A commit (lightweight) or a tag object (annotated) | Not moved by convention |
| Remote-tracking branch | `refs/remotes/<remote>/*` | The last known position of a remote branch | `fetch` |
| Notes, stash, others | `refs/notes/*`, `refs/stash`, ... | Commits used by those features | Their respective commands |
| Symbolic ref | `HEAD` and others | Another ref, e.g. `ref: refs/heads/main` | `switch`, `checkout` |
| Root ref | `ORIG_HEAD`, `CHERRY_PICK_HEAD`, ... | The previous tip, or the commit being applied | `merge`, `rebase`, `reset`, `cherry-pick` |
| Pseudoref | `FETCH_HEAD`, `MERGE_HEAD` only | OIDs plus extra data, kept in plain files outside the ref backend | `fetch`, `merge` |

When `HEAD` holds an OID instead of a symbolic ref, the repository is in *detached HEAD* state: new commits are made, but no branch moves to include them.

```mermaid
flowchart LR
    HEAD(["HEAD"]) -->|symbolic| main(["refs/heads/main"])
    main --> C3["C3"]
    feat(["refs/heads/feature"]) --> C4["C4"]
    tag(["refs/tags/v1.0"]) --> T["tag object v1.0"]
    T --> C1["C1"]
    origin(["refs/remotes/origin/main"]) --> C2["C2"]
    C3 --> C2 --> C1
    C4 --> C2
```

### Ref Storage Backends

Git has two ways to store refs. A repository uses one or the other, chosen at `git init` time or converted later.

| | `files` backend (default in Git 2.x) | `reftable` backend (Git 2.45+) |
|---|---|---|
| **Layout** | One file per loose ref under `refs/`, plus a sorted `packed-refs` file | A stack of binary, block-based tables in `reftable/`, listed in `tables.list` |
| **Reflogs** | Separate text files under `logs/` | Stored in the same tables |
| **Atomic multi-ref updates** | Per-ref lock files; a crash mid-transaction can leave a partial update | One new table per transaction, so updates are atomic |
| **Deleting one ref from many** | Rewrites all of `packed-refs` | Writes a small tombstone record |
| **Case-insensitive filesystems** | `refs/heads/Foo` and `refs/heads/foo` collide on macOS and Windows | No collisions; names are data, not filenames |
| **Scale** | Slows down with hundreds of thousands of refs | Prefix compression and binary search keep lookups fast; tables are compacted geometrically |

The reftable format originated in JGit and is used by large Git hosts. It becomes the default for new repositories in Git 3.0. Existing repositories can be converted in place:

```bash
git refs migrate --ref-format=reftable      # Git 2.46+; not yet for repositories with worktrees
git rev-parse --show-ref-format             # "files" or "reftable"
```

### Updating Refs Safely

Whatever the backend, ref updates go through a *ref transaction*. Each update can carry an expected old value, making it a compare-and-swap: if another process moved the ref first, the update fails instead of silently overwriting it. `git update-ref --stdin` exposes transactions to scripts, and `git push --atomic` asks the server to apply all ref updates of a push together or not at all.

Every change to a branch or to `HEAD` is also appended to its *reflog*, a local-only history of where the ref has pointed. Reflog entries keep otherwise unreachable commits alive, by default for 30 days, which is the safety net behind `git reset`, `git rebase` and `git commit --amend`.

```bash
git reflog show main                        # where main has pointed
git update-ref refs/heads/main NEW OLD      # only succeeds if main is currently OLD
git for-each-ref --format='%(refname) %(objectname:short)' refs/heads/
```

[`reference_management.py`](../../../code-examples/technology/git/reference_management.py) is a Python model of the `files` backend, with lock files, expected old values, `packed-refs` and reflogs. Real Git can read the refs it writes.

## Repository Configuration

Configuration is read from several files, with later levels overriding earlier ones:

| Level | File | Option |
|-------|------|--------|
| System | `/etc/gitconfig` (path varies by install) | `git config --system` |
| Global (user) | `~/.gitconfig` or `~/.config/git/config` | `git config --global` |
| Repository | `.git/config` | `git config --local` (default when writing) |
| Worktree | `.git/worktrees/<name>/config.worktree` | `git config --worktree` (requires `extensions.worktreeConfig`) |
| Command line | `git -c key=value ...` | Applies to one invocation |

`include.path` and `includeIf.<condition>.path` pull in other files, for example to use a work email address only for repositories under `~/work/`. `git config list --show-origin` shows each value together with the file it came from.

Settings that relate to the object and ref model:

```bash
git config --global init.defaultBranch main          # Git 3.0 will default to "main"
git config --global init.defaultObjectFormat sha256  # hash for new repositories (Git 2.47+)
git config --global init.defaultRefFormat reftable   # ref backend (Git 2.47+)
git config --global core.fsmonitor true              # built-in filesystem watcher
git config --global index.skipHash true              # skip the index trailer hash (faster writes on big indexes)
git config --global core.autocrlf input              # normalise CRLF to LF on commit (Linux/macOS)
```

## See also

- [Protocols & Performance](protocols-and-performance.html): packfiles, the wire protocol and repository maintenance
- [Algorithms & Operations](algorithms-and-operations.html): diff, merge, rebase and bisect, built on this object model
- [Conflicts & Recovery](conflict-and-recovery.html): using the reflog and `fsck` to recover lost commits
- [Git Command Reference](../git-reference.html): the day-to-day commands that manipulate these objects
