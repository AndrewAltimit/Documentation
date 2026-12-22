---
layout: docs
title: "Git Internals: Algorithms & Advanced Operations"
description: "How Git diffs, merges, rebases and bisects, and the everyday operations and hooks built on those algorithms."
permalink: /docs/technology/git/algorithms-and-operations.html
---

Almost every command that combines or rewrites history comes down to four operations on the [object store](object-model.html): **diff** two files, find a **merge base**, run a **three-way merge**, and **replay** commits onto a new parent. Knowing them explains why a merge conflicts, why a rebase conflicts repeatedly, and why bisect needs only ten tests for a thousand commits. Command syntax is in the [Git Command Reference](../git-reference.html); resolving conflicts and recovering lost work is on [Conflicts & Recovery](conflict-and-recovery.html).

## Diff algorithms

Git stores snapshots, so every diff is computed when you ask for it. A line diff is a shortest-path problem. Put the old file along the top of a grid and the new file down the side. A step right deletes a line, a step down inserts one, and where the two lines are equal a diagonal step keeps the line at no cost. The shortest diff is the path from corner to corner with the fewest right and down steps.

Eugene Myers' 1986 algorithm finds it by asking, for $d = 0, 1, 2, \dots$, how far any path with exactly $d$ edits can get on each diagonal. The first $d$ that reaches the far corner is the answer. The worst-case cost is $O(ND)$ for $N$ total lines and $D$ differences, so comparing two nearly identical files is fast however long they are.

{% include lab.html id="diff-algorithm" title="Myers' diff on the edit graph" caption="Each letter stands for one line. Step d up from 0: numbered points show the furthest reach with exactly d edits, and nothing outside that frontier is ever examined. ABCABBA to CBABAC is the example in Myers' paper and needs 5 edits. Try two equal strings, then two with nothing in common." %}

Git's implementation adds a linear-space divide-and-conquer version and gives up on optimality for very expensive inputs unless you pass `--minimal`. The shortest diff is not always the most readable, though, which is why there are alternatives:

| Algorithm | Idea | Selected by |
|-----------|------|-------------|
| `myers` | Fewest changed lines, with shortcuts for hard inputs | Default for `git diff`, `log` and `blame` |
| `minimal` | Myers without the shortcuts | `--minimal` |
| `patience` | Anchor on lines that occur exactly once in both files, then recurse between anchors | `--patience` |
| `histogram` | Patience extended to anchor on the least frequent common lines | `--histogram`; the default inside `ort` merges |

<figure class="fig">
<svg viewBox="0 0 720 436" role="img" aria-label="The same change shown by the Myers and histogram diff algorithms. Myers interleaves two functions; histogram shows one deleted and one added">
  <text class="th" x="10" y="20">Myers (default for git diff)</text>
  <rect class="w2" x="10" y="32" width="340" height="18"/>
  <text class="tm" x="18" y="45.5">-</text>
  <text class="tm" x="34" y="45.5">int read_all(int fd)</text>
  <rect class="w3" x="10" y="50" width="340" height="18"/>
  <text class="tm" x="18" y="63.5">+</text>
  <text class="tm" x="34" y="63.5">int shut(int fd)</text>
  <text class="tm" x="18" y="81.5"> </text>
  <text class="tm" x="34" y="81.5">{</text>
  <rect class="w2" x="10" y="86" width="340" height="18"/>
  <text class="tm" x="18" y="99.5">-</text>
  <text class="tm" x="64" y="99.5">while (more(fd))</text>
  <rect class="w2" x="10" y="104" width="340" height="18"/>
  <text class="tm" x="18" y="117.5">-</text>
  <text class="tm" x="64" y="117.5">{</text>
  <rect class="w2" x="10" y="122" width="340" height="18"/>
  <text class="tm" x="18" y="135.5">-</text>
  <text class="tm" x="94" y="135.5">pull(fd);</text>
  <rect class="w2" x="10" y="140" width="340" height="18"/>
  <text class="tm" x="18" y="153.5">-</text>
  <text class="tm" x="64" y="153.5">}</text>
  <rect class="w2" x="10" y="158" width="340" height="18"/>
  <text class="tm" x="18" y="171.5">-</text>
  <text class="tm" x="64" y="171.5">return 0;</text>
  <rect class="w3" x="10" y="176" width="340" height="18"/>
  <text class="tm" x="18" y="189.5">+</text>
  <text class="tm" x="64" y="189.5">return close(fd);</text>
  <text class="tm" x="18" y="207.5"> </text>
  <text class="tm" x="34" y="207.5">}</text>
  <rect class="w2" x="10" y="230" width="340" height="18"/>
  <text class="tm" x="18" y="243.5">-</text>
  <text class="tm" x="34" y="243.5">int shut(int fd)</text>
  <rect class="w3" x="10" y="248" width="340" height="18"/>
  <text class="tm" x="18" y="261.5">+</text>
  <text class="tm" x="34" y="261.5">int check(int fd)</text>
  <text class="tm" x="18" y="279.5"> </text>
  <text class="tm" x="34" y="279.5">{</text>
  <rect class="w2" x="10" y="284" width="340" height="18"/>
  <text class="tm" x="18" y="297.5">-</text>
  <text class="tm" x="64" y="297.5">return close(fd);</text>
  <rect class="w3" x="10" y="302" width="340" height="18"/>
  <text class="tm" x="18" y="315.5">+</text>
  <text class="tm" x="64" y="315.5">if (fd &lt; 0)</text>
  <rect class="w3" x="10" y="320" width="340" height="18"/>
  <text class="tm" x="18" y="333.5">+</text>
  <text class="tm" x="64" y="333.5">{</text>
  <rect class="w3" x="10" y="338" width="340" height="18"/>
  <text class="tm" x="18" y="351.5">+</text>
  <text class="tm" x="94" y="351.5">fail(fd);</text>
  <rect class="w3" x="10" y="356" width="340" height="18"/>
  <text class="tm" x="18" y="369.5">+</text>
  <text class="tm" x="64" y="369.5">}</text>
  <rect class="w3" x="10" y="374" width="340" height="18"/>
  <text class="tm" x="18" y="387.5">+</text>
  <text class="tm" x="64" y="387.5">return 0;</text>
  <text class="tm" x="18" y="405.5"> </text>
  <text class="tm" x="34" y="405.5">}</text>
  <text class="th" x="370" y="20">Histogram (default for merges)</text>
  <rect class="w2" x="370" y="32" width="340" height="18"/>
  <text class="tm" x="378" y="45.5">-</text>
  <text class="tm" x="394" y="45.5">int read_all(int fd)</text>
  <rect class="w2" x="370" y="50" width="340" height="18"/>
  <text class="tm" x="378" y="63.5">-</text>
  <text class="tm" x="394" y="63.5">{</text>
  <rect class="w2" x="370" y="68" width="340" height="18"/>
  <text class="tm" x="378" y="81.5">-</text>
  <text class="tm" x="424" y="81.5">while (more(fd))</text>
  <rect class="w2" x="370" y="86" width="340" height="18"/>
  <text class="tm" x="378" y="99.5">-</text>
  <text class="tm" x="424" y="99.5">{</text>
  <rect class="w2" x="370" y="104" width="340" height="18"/>
  <text class="tm" x="378" y="117.5">-</text>
  <text class="tm" x="454" y="117.5">pull(fd);</text>
  <rect class="w2" x="370" y="122" width="340" height="18"/>
  <text class="tm" x="378" y="135.5">-</text>
  <text class="tm" x="424" y="135.5">}</text>
  <rect class="w2" x="370" y="140" width="340" height="18"/>
  <text class="tm" x="378" y="153.5">-</text>
  <text class="tm" x="424" y="153.5">return 0;</text>
  <rect class="w2" x="370" y="158" width="340" height="18"/>
  <text class="tm" x="378" y="171.5">-</text>
  <text class="tm" x="394" y="171.5">}</text>
  <rect class="w2" x="370" y="176" width="340" height="18"/>
  <text class="tm" x="378" y="189.5">-</text>
  <text class="tm" x="378" y="207.5"> </text>
  <text class="tm" x="394" y="207.5">int shut(int fd)</text>
  <text class="tm" x="378" y="225.5"> </text>
  <text class="tm" x="394" y="225.5">{</text>
  <text class="tm" x="378" y="243.5"> </text>
  <text class="tm" x="424" y="243.5">return close(fd);</text>
  <text class="tm" x="378" y="261.5"> </text>
  <text class="tm" x="394" y="261.5">}</text>
  <rect class="w3" x="370" y="266" width="340" height="18"/>
  <text class="tm" x="378" y="279.5">+</text>
  <rect class="w3" x="370" y="284" width="340" height="18"/>
  <text class="tm" x="378" y="297.5">+</text>
  <text class="tm" x="394" y="297.5">int check(int fd)</text>
  <rect class="w3" x="370" y="302" width="340" height="18"/>
  <text class="tm" x="378" y="315.5">+</text>
  <text class="tm" x="394" y="315.5">{</text>
  <rect class="w3" x="370" y="320" width="340" height="18"/>
  <text class="tm" x="378" y="333.5">+</text>
  <text class="tm" x="424" y="333.5">if (fd &lt; 0)</text>
  <rect class="w3" x="370" y="338" width="340" height="18"/>
  <text class="tm" x="378" y="351.5">+</text>
  <text class="tm" x="424" y="351.5">{</text>
  <rect class="w3" x="370" y="356" width="340" height="18"/>
  <text class="tm" x="378" y="369.5">+</text>
  <text class="tm" x="454" y="369.5">fail(fd);</text>
  <rect class="w3" x="370" y="374" width="340" height="18"/>
  <text class="tm" x="378" y="387.5">+</text>
  <text class="tm" x="424" y="387.5">}</text>
  <rect class="w3" x="370" y="392" width="340" height="18"/>
  <text class="tm" x="378" y="405.5">+</text>
  <text class="tm" x="424" y="405.5">return 0;</text>
  <rect class="w3" x="370" y="410" width="340" height="18"/>
  <text class="tm" x="378" y="423.5">+</text>
  <text class="tm" x="394" y="423.5">}</text>
</svg>
<figcaption>Real <code>git diff</code> output for one edit: <code>read_all</code> was deleted and <code>check</code> added after <code>shut</code>. Both diffs are correct. Myers matches the braces it finds first and scatters the change over the file; histogram anchors on the rare line <code>int shut(int fd)</code> and shows what was done.</figcaption>
</figure>

`git config --global diff.algorithm histogram` makes the readable version the default everywhere.

## Merge bases

A **merge base** is a best common ancestor of two commits: a commit reachable from both that is not an ancestor of any other common ancestor. Git computes it by walking the commit graph backwards from both tips in generation-number order (using the commit-graph file when present) and painting commits as reachable from one side, the other, or both.

```bash
git merge-base main feature           # one best common ancestor
git merge-base --all main feature     # every best common ancestor
git merge-base --is-ancestor A B      # exit 0 if A is an ancestor of B
git merge-base --fork-point main      # where the branch forked, using main's reflog
```

In a simple branch there is exactly one merge base. A **criss-cross merge**, where two branches have each merged the other, leaves *two* equally good bases, and neither is an ancestor of the other:

```mermaid
flowchart LR
    A((A)) --> B1((B1)) --> M1((M1)) --> X((ours))
    A --> C1((C1)) --> M2((M2)) --> Y((theirs))
    B1 --> M2
    C1 --> M1
```

Here both `B1` and `C1` are best common ancestors of `ours` and `theirs`. Picking either one arbitrarily can resurrect changes the other side already reverted. Git's `ort` strategy instead merges the merge bases together first, producing a **virtual merge base**, and uses that as the ancestor for the real merge. This is the "recursive" idea that gave the old strategy its name.

## Three-Way Merge Algorithm

A three-way merge compares two versions of a file (**ours** and **theirs**) against their merge base. The base is what makes automatic merging possible: in a two-way comparison, a line that differs between the branches could have been changed by either side, but against the base Git can tell which side changed it.

The rule for each region is short. If only one side differs from the base, take that side. If both sides made the same change, take it once. If both changed it in different ways, stop and ask.

<figure class="fig">
<svg viewBox="0 0 720 248" role="img" aria-label="Three-way merge of a seven-line file: single-sided changes are taken automatically and only the line both sides changed differently conflicts">
  <text class="th" x="16" y="20">Ours</text>
  <text class="th" x="161" y="20">Base</text>
  <text class="th" x="306" y="20">Theirs</text>
  <text class="th" x="468" y="20">Result</text>
  <rect class="w1" x="10" y="32" width="135" height="24" rx="3"/>
  <text class="tm" x="17" y="49">host = db2</text>
  <rect class="box" x="155" y="32" width="135" height="24" rx="3"/>
  <text class="tm" x="162" y="49">host = db1</text>
  <rect class="box" x="300" y="32" width="135" height="24" rx="3"/>
  <text class="tm" x="307" y="49">host = db1</text>
  <rect class="box" x="462" y="32" width="110" height="24" rx="3"/>
  <text class="tm" x="469" y="49">host = db2</text>
  <path class="edge" d="M439 44H457"/>
  <text class="t2" x="582" y="49">only ours changed</text>
  <rect class="box" x="10" y="62" width="135" height="24" rx="3"/>
  <text class="tm" x="17" y="79">user = app</text>
  <rect class="box" x="155" y="62" width="135" height="24" rx="3"/>
  <text class="tm" x="162" y="79">user = app</text>
  <rect class="box" x="300" y="62" width="135" height="24" rx="3"/>
  <text class="tm" x="307" y="79">user = app</text>
  <rect class="box" x="462" y="62" width="110" height="24" rx="3"/>
  <text class="tm" x="469" y="79">user = app</text>
  <path class="edge" d="M439 74H457"/>
  <rect class="w1" x="10" y="92" width="135" height="24" rx="3"/>
  <text class="tm" x="17" y="109">port = 6432</text>
  <rect class="box" x="155" y="92" width="135" height="24" rx="3"/>
  <text class="tm" x="162" y="109">port = 5432</text>
  <rect class="w2" x="300" y="92" width="135" height="24" rx="3"/>
  <text class="tm" x="307" y="109">port = 6432</text>
  <rect class="box" x="462" y="92" width="110" height="24" rx="3"/>
  <text class="tm" x="469" y="109">port = 6432</text>
  <path class="edge" d="M439 104H457"/>
  <text class="t2" x="582" y="109">same change twice</text>
  <rect class="box" x="10" y="122" width="135" height="24" rx="3"/>
  <text class="tm" x="17" y="139">log = info</text>
  <rect class="box" x="155" y="122" width="135" height="24" rx="3"/>
  <text class="tm" x="162" y="139">log = info</text>
  <rect class="box" x="300" y="122" width="135" height="24" rx="3"/>
  <text class="tm" x="307" y="139">log = info</text>
  <rect class="box" x="462" y="122" width="110" height="24" rx="3"/>
  <text class="tm" x="469" y="139">log = info</text>
  <path class="edge" d="M439 134H457"/>
  <rect class="w1" x="10" y="152" width="135" height="24" rx="3"/>
  <text class="tm" x="17" y="169">timeout = 30</text>
  <rect class="box" x="155" y="152" width="135" height="24" rx="3"/>
  <text class="tm" x="162" y="169">timeout = 10</text>
  <rect class="w2" x="300" y="152" width="135" height="24" rx="3"/>
  <text class="tm" x="307" y="169">timeout = 60</text>
  <rect class="hot" x="462" y="152" width="110" height="24" rx="3"/>
  <text class="tm" x="469" y="169">30 or 60 ?</text>
  <path class="edge" d="M439 164H457"/>
  <text class="th" x="582" y="169">CONFLICT</text>
  <rect class="box" x="10" y="182" width="135" height="24" rx="3"/>
  <text class="tm" x="17" y="199">ssl = on</text>
  <rect class="box" x="155" y="182" width="135" height="24" rx="3"/>
  <text class="tm" x="162" y="199">ssl = on</text>
  <rect class="box" x="300" y="182" width="135" height="24" rx="3"/>
  <text class="tm" x="307" y="199">ssl = on</text>
  <rect class="box" x="462" y="182" width="110" height="24" rx="3"/>
  <text class="tm" x="469" y="199">ssl = on</text>
  <path class="edge" d="M439 194H457"/>
  <rect class="box" x="10" y="212" width="135" height="24" rx="3"/>
  <text class="tm" x="17" y="229">retries = 3</text>
  <rect class="box" x="155" y="212" width="135" height="24" rx="3"/>
  <text class="tm" x="162" y="229">retries = 3</text>
  <rect class="w2" x="300" y="212" width="135" height="24" rx="3"/>
  <text class="tm" x="307" y="229">retries = 5</text>
  <rect class="box" x="462" y="212" width="110" height="24" rx="3"/>
  <text class="tm" x="469" y="229">retries = 5</text>
  <path class="edge" d="M439 224H457"/>
  <text class="t2" x="582" y="229">only theirs changed</text>
</svg>
<figcaption>Coloured cells differ from the base. Without the base column, every line where the two sides differ would be a question; with it, only <code>timeout</code> needs a person.</figcaption>
</figure>

Git applies the rule to hunks rather than single lines, and changes on directly adjacent lines also conflict, because their order is part of what a merge must decide.

The whole merge proceeds in two levels:

1. **Tree level.** Git diffs base→ours and base→theirs as trees, pairing entries by path and detecting renames (by default, a deleted and an added file that are at least 50% similar are treated as a rename; tune with `-X find-renames=<n>`). Paths changed on only one side are taken wholesale without reading their contents.
2. **Content level.** For paths changed on both sides, Git runs a line-based three-way merge of the blobs (`xdiff`, with the histogram diff by default) and applies the rule above per hunk.

Conflicts can therefore be **content conflicts** (overlapping hunks) or **structural conflicts** at the tree level: modify/delete, rename/delete, rename/rename to different names, add/add of different content, or directory/file collisions. Both kinds leave the path unmerged in the index; see [Resolving merge conflicts](conflict-and-recovery.html#resolving-merge-conflicts).

Conflicting hunks are written to the working tree with [conflict markers](conflict-and-recovery.html#conflict-markers).

### Merging without a working tree

Because `ort` works entirely on in-memory trees, a merge can be computed without touching the index or working tree. `git merge-tree --write-tree` (Git 2.38+) prints the resulting tree ID and any conflicts, and exits 0 for a clean merge or 1 for a conflicted one. Forges use this to test mergeability of pull requests on bare repositories, and it is a cheap way to preview a merge locally:

```bash
git merge-tree --write-tree main feature >/dev/null && echo "merges cleanly"
```

[`three_way_merge.py`](../../../code-examples/technology/git/three_way_merge.py) is a short teaching implementation with conflict detection.

## Merge strategies

A merge *strategy* decides how the merge base is chosen and how trees are combined. Git picks a strategy automatically; you override it with `-s`.

| Strategy | Use | Notes |
|----------|-----|-------|
| **ort** | Default for two-head merges since Git 2.34 | "Ostensibly Recursive's Twin." Builds a virtual base from multiple merge bases; much faster than its predecessor and better at renames and directory renames. |
| **recursive** | Legacy name | The default until Git 2.33. Since Git 2.50 `-s recursive` is a synonym for `ort`; the old implementation was removed. |
| **resolve** | Simple two-head merge | Uses a single merge base, no virtual base, limited rename handling. Rarely needed. |
| **octopus** | Merging three or more heads | The automatic choice for more than two heads. Refuses any merge that needs manual resolution. |
| **ours** | Recording that a branch is superseded | Creates a merge commit whose tree is exactly the current tree; the other side's changes are discarded. |
| **subtree** | Merging a project into a subdirectory | A modified `ort` that shifts one tree to match the other's directory layout. |

**Strategy options** (`-X`) tune `ort` rather than replacing it:

- `-X ours` / `-X theirs`: resolve *conflicting hunks* in favour of one side; non-conflicting changes from both sides still merge. Not the same as `-s ours`, which ignores the other tree entirely.
- `-X ignore-space-change`, `-X ignore-all-space`, `-X ignore-cr-at-eol`, `-X renormalize`: whitespace and line-ending handling.
- `-X find-renames=<n>`, `-X no-renames`: rename detection sensitivity.
- `-X diff-algorithm=<name>`: change the diff used to align the two sides. `ort` already defaults to `histogram`, whatever `diff.algorithm` says.
- `-X subtree=<path>`: an explicit subtree prefix.

```bash
git merge feature                 # fast-forward if possible, else a merge commit
git merge --no-ff feature         # always create a merge commit
git merge --ff-only feature       # refuse unless a fast-forward is possible
git merge --squash feature        # stage the combined changes; no merge commit
git merge -s ours obsolete        # mark 'obsolete' merged, keep our tree
git merge b1 b2 b3                # octopus merge
git merge -X theirs feature       # prefer their side on conflicting hunks
```

[`merge_strategies.py`](../../../code-examples/technology/git/merge_strategies.py) has teaching implementations of the recursive, octopus and subtree strategies.

### Fast-forward versus merge commit

If the current branch is an ancestor of the branch being merged, there is nothing to combine: Git moves the branch pointer forward (a **fast-forward**) and creates no commit. Otherwise, or with `--no-ff`, it creates a merge commit with two parents.

### Merge versus rebase

Both integrate one branch's work into another. A **merge** preserves the actual topology with a merge commit; a **rebase** rewrites the branch's commits so they appear to have been made on top of the latest base, giving a linear history.

<figure class="fig">
<svg viewBox="0 0 720 290" role="img" aria-label="One starting history and the graphs produced by merge, rebase and squash merge">
  <defs><marker id="alA" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="10" y="20">Before</text>
  <text class="t2" x="10" y="39">feature (B1, B2) left main at M2</text>
  <path class="edge" d="M41.0 66.0L69.0 66.0"/>
  <path class="edge" d="M101.0 66.0L129.0 66.0"/>
  <path class="edge" d="M97.5 76.0L132.5 104.0"/>
  <path class="edge" d="M161.0 114.0L189.0 114.0"/>
  <circle class="w1" cx="25" cy="66" r="15"/>
  <text class="t2" x="25" y="70.5" text-anchor="middle">M1</text>
  <circle class="w1" cx="85" cy="66" r="15"/>
  <text class="t2" x="85" y="70.5" text-anchor="middle">M2</text>
  <circle class="w1" cx="145" cy="66" r="15"/>
  <text class="t2" x="145" y="70.5" text-anchor="middle">M3</text>
  <circle class="w2" cx="145" cy="114" r="15"/>
  <text class="t2" x="145" y="118.5" text-anchor="middle">B1</text>
  <circle class="w2" cx="205" cy="114" r="15"/>
  <text class="t2" x="205" y="118.5" text-anchor="middle">B2</text>
  <text class="th" x="380" y="20">git merge feature</text>
  <text class="t2" x="380" y="39">one new commit with two parents</text>
  <path class="edge" d="M411.0 66.0L439.0 66.0"/>
  <path class="edge" d="M471.0 66.0L499.0 66.0"/>
  <path class="edge" d="M467.5 76.0L502.5 104.0"/>
  <path class="edge" d="M531.0 114.0L559.0 114.0"/>
  <circle class="w1" cx="395" cy="66" r="15"/>
  <text class="t2" x="395" y="70.5" text-anchor="middle">M1</text>
  <circle class="w1" cx="455" cy="66" r="15"/>
  <text class="t2" x="455" y="70.5" text-anchor="middle">M2</text>
  <circle class="w1" cx="515" cy="66" r="15"/>
  <text class="t2" x="515" y="70.5" text-anchor="middle">M3</text>
  <circle class="w2" cx="515" cy="114" r="15"/>
  <text class="t2" x="515" y="118.5" text-anchor="middle">B1</text>
  <circle class="w2" cx="575" cy="114" r="15"/>
  <text class="t2" x="575" y="118.5" text-anchor="middle">B2</text>
  <path class="edge" d="M531.0 66.0L619.0 66.0"/>
  <path class="edge" d="M587.5 104.0L622.5 76.0"/>
  <circle class="w3" cx="635" cy="66" r="15"/>
  <text class="t2" x="635" y="70.5" text-anchor="middle">M4</text>
  <text class="th" x="10" y="172">git rebase main (on feature)</text>
  <text class="t2" x="10" y="191">two new commits; the old two are unreferenced</text>
  <path class="edge" d="M41.0 218.0L69.0 218.0"/>
  <path class="edge" d="M101.0 218.0L129.0 218.0"/>
  <path class="edge dash" d="M97.5 228.0L132.5 256.0"/>
  <path class="edge dash" d="M161.0 266.0L189.0 266.0"/>
  <circle class="w1" cx="25" cy="218" r="15"/>
  <text class="t2" x="25" y="222.5" text-anchor="middle">M1</text>
  <circle class="w1" cx="85" cy="218" r="15"/>
  <text class="t2" x="85" y="222.5" text-anchor="middle">M2</text>
  <circle class="w1" cx="145" cy="218" r="15"/>
  <text class="t2" x="145" y="222.5" text-anchor="middle">M3</text>
  <circle class="box" cx="145" cy="266" r="15"/>
  <text class="t2" x="145" y="270.5" text-anchor="middle">B1</text>
  <circle class="box" cx="205" cy="266" r="15"/>
  <text class="t2" x="205" y="270.5" text-anchor="middle">B2</text>
  <path class="edge" d="M161.0 218.0L189.0 218.0"/>
  <path class="edge" d="M221.0 218.0L249.0 218.0"/>
  <circle class="w3" cx="205" cy="218" r="15"/>
  <text class="t2" x="205" y="222.5" text-anchor="middle">B1'</text>
  <circle class="w3" cx="265" cy="218" r="15"/>
  <text class="t2" x="265" y="222.5" text-anchor="middle">B2'</text>
  <text class="th" x="380" y="172">git merge --squash, then commit</text>
  <text class="t2" x="380" y="191">one new commit; no link to feature</text>
  <path class="edge" d="M411.0 218.0L439.0 218.0"/>
  <path class="edge" d="M471.0 218.0L499.0 218.0"/>
  <path class="edge" d="M467.5 228.0L502.5 256.0"/>
  <path class="edge" d="M531.0 266.0L559.0 266.0"/>
  <circle class="w1" cx="395" cy="218" r="15"/>
  <text class="t2" x="395" y="222.5" text-anchor="middle">M1</text>
  <circle class="w1" cx="455" cy="218" r="15"/>
  <text class="t2" x="455" y="222.5" text-anchor="middle">M2</text>
  <circle class="w1" cx="515" cy="218" r="15"/>
  <text class="t2" x="515" y="222.5" text-anchor="middle">M3</text>
  <circle class="w2" cx="515" cy="266" r="15"/>
  <text class="t2" x="515" y="270.5" text-anchor="middle">B1</text>
  <circle class="w2" cx="575" cy="266" r="15"/>
  <text class="t2" x="575" y="270.5" text-anchor="middle">B2</text>
  <path class="edge" d="M531.0 218.0L559.0 218.0"/>
  <circle class="w3" cx="575" cy="218" r="15"/>
  <text class="t2" x="575" y="222.5" text-anchor="middle">S</text>
</svg>
<figcaption>The same two-commit branch integrated three ways. Green commits are new objects. Merge keeps B1 and B2 and records where they came from; rebase replaces them; squash leaves Git unaware that the branch was ever merged.</figcaption>
</figure>

| | Merge | Rebase |
|---|-------|--------|
| History shape | True graph | Linear |
| Existing commit hashes | Preserved | Replaced with new commits |
| Records when integration happened | Yes | No |
| Conflicts resolved | Once, in the merge commit | Per replayed commit (possibly repeatedly) |
| Safe on shared branches | Yes | No; never rebase commits others have based work on |

The rule for rebasing: rewrite only commits that nobody else has built on. Rewriting published history forces every collaborator to recover by hand (see [Undoing a pushed rebase](conflict-and-recovery.html#undoing-a-pushed-rebase-or-force-push)). Team conventions for choosing between the two are covered in [Branching Strategies](../branching.html).

## Rebase and the sequencer

`git rebase` replays a range of commits onto a new base. It is driven by the **sequencer**, the same engine behind multi-commit cherry-pick and revert, which keeps its state in `.git/rebase-merge/` so a rebase can stop and resume.

1. Compute the commits to replay: those reachable from the branch but not from the upstream (`upstream..branch`), skipping any whose patch is already upstream (matched by `git patch-id`).
2. Write a **todo list** and record the original tip (in the state directory, and as `ORIG_HEAD`).
3. Detach `HEAD` at the new base.
4. For each todo entry, cherry-pick the commit: a three-way merge whose base is the commit's parent, "ours" is the current `HEAD`, and "theirs" is the commit.
5. On conflict, stop; the user resolves and runs `git rebase --continue`.
6. When the list is empty, point the branch at the final commit and reattach `HEAD`.

Each replayed commit has a new parent and therefore a new hash, which is why rebase rewrites history.

```mermaid
stateDiagram-v2
    [*] --> Planning: git rebase upstream
    Planning --> Replaying: todo list written, HEAD detached
    Replaying --> Stopped: conflict or edit
    Stopped --> Replaying: --continue or --skip
    Stopped --> Aborted: --abort
    Replaying --> Done: todo list empty
    Done --> [*]: branch ref updated
    Aborted --> [*]: back to the original tip
```

### Choosing what to replay: `--onto`

`git rebase --onto <newbase> <upstream> <branch>` replays `upstream..branch` onto `newbase`. It is the tool for transplanting a branch that was started from the wrong place:

```mermaid
flowchart LR
    subgraph After["After git rebase --onto main featureB topic"]
        direction LR
        M2(["M: main"]) --> U1((T1')) --> U2(["T2': topic"])
    end
    subgraph Before
        direction LR
        M1(["M: main"]) --> A1((A)) --> B1(["B: featureB"]) --> T1((T1)) --> T2(["T2: topic"])
    end
```

`topic` (T1, T2) was started from `featureB`; after the rebase its two commits sit directly on `main`, without A and B. `featureB` itself is unchanged.

### Interactive rebase

`git rebase -i` opens the todo list in an editor before replaying:

| Command | Effect |
|---------|--------|
| `pick` | Replay the commit unchanged |
| `reword` | Replay, then stop to edit the message |
| `edit` | Replay, then stop so the snapshot can be amended |
| `squash` | Fold into the previous commit and combine both messages |
| `fixup` | Fold into the previous commit and keep only the previous message (`fixup -C` keeps this one's message instead) |
| `drop` | Omit the commit |
| `exec` | Run a shell command; a non-zero exit stops the rebase |
| `break` | Stop here; resume with `--continue` |
| `label`, `reset`, `merge` | Recreate merge topology (generated by `--rebase-merges`) |
| `update-ref` | Move another branch to this point (generated by `--update-refs`) |

```bash
git rebase main                        # replay the current branch onto main
git rebase -i main                     # edit the todo list first
git rebase -i --autosquash main        # move fixup!/squash! commits next to their targets
git rebase --rebase-merges main        # keep merge commits (replaced --preserve-merges, removed in 2.34)
git rebase --update-refs main          # also move branches stacked on top (Git 2.38+)
git rebase -x "make test" main         # run tests after every replayed commit
git rebase --continue | --skip | --abort
```

`--update-refs` (or `rebase.updateRefs=true`) matters for **stacked branches**: when `part-2` is built on `part-1`, rebasing `part-2` also moves `part-1` to its rewritten commit, instead of leaving it pointing at the old history. A worked squash/fixup example is in [Interactive rebase and squashing](conflict-and-recovery.html#interactive-rebase-and-squashing).

[`rebase_bisect.py`](../../../code-examples/technology/git/rebase_bisect.py) has teaching implementations of rebase and bisect.

## Rewriting without a working tree: `replay` and `history`

Rebase needs a working tree and replays one commit at a time through it. Two newer, still **experimental** commands rewrite history directly in the object store, which makes them fast and usable in bare repositories on servers:

| Command | Purpose |
|---------|---------|
| `git replay` | A plumbing-level rebase for servers and scripts. Replays a revision range with `--onto <newbase>`, `--advance <branch>` (cherry-pick-like), or `--revert <branch>`. Since Git 2.53 it updates all affected refs in one atomic transaction by default; `--ref-action=print` prints `update-ref` commands instead. `--linearize` (2.56) flattens merges. It stops rather than leaving conflicts to resolve. |
| `git history` | A user-facing command for common edits to a single past commit: `reword` changes a message, `split` divides a commit in two, `fixup` (2.55) folds staged changes into it, `drop` (2.56) removes it. `squash <range>` (2.98) folds a range into one commit. By default every descendant local branch moves too. It refuses to replay merges and anything that would conflict, and does not run hooks. |

```bash
git replay --onto main topic~3..topic           # rebase topic's last 3 commits onto main
git history reword HEAD~4                       # edit an old commit message
git history split HEAD~2                        # split a commit into two
git history squash HEAD~3..HEAD                 # fold the last three into one (Git 2.98+)
```

Both commands are marked experimental in their documentation, so their options may still change.

## Bisect: binary search over history

`git bisect` finds the commit that introduced a change (usually a regression) by binary search. Given one *bad* and at least one *good* commit, the candidate set is every commit reachable from bad but not from any good commit. Git checks out the candidate that splits that set most evenly, weighted by reachability so that either answer eliminates about half the remaining commits. Finding the culprit among N candidates takes about $\lceil \log_2 N \rceil$ tests: 1,000 commits need about 10 steps.

<figure class="fig">
<svg viewBox="0 0 720 262" role="img" aria-label="Bisect over sixteen candidate commits, testing 8, 12, 10 and 11 to find the first bad commit, 11">
  <text class="t2" x="4" y="51">Test 1</text>
  <circle class="box" cx="62" cy="46" r="14"/>
  <text class="t2" x="62" y="50.5" text-anchor="middle">0</text>
  <circle class="w1" cx="101.5" cy="46" r="14"/>
  <text class="t2" x="101.5" y="50.5" text-anchor="middle">1</text>
  <circle class="w1" cx="141" cy="46" r="14"/>
  <text class="t2" x="141" y="50.5" text-anchor="middle">2</text>
  <circle class="w1" cx="180.5" cy="46" r="14"/>
  <text class="t2" x="180.5" y="50.5" text-anchor="middle">3</text>
  <circle class="w1" cx="220" cy="46" r="14"/>
  <text class="t2" x="220" y="50.5" text-anchor="middle">4</text>
  <circle class="w1" cx="259.5" cy="46" r="14"/>
  <text class="t2" x="259.5" y="50.5" text-anchor="middle">5</text>
  <circle class="w1" cx="299" cy="46" r="14"/>
  <text class="t2" x="299" y="50.5" text-anchor="middle">6</text>
  <circle class="w1" cx="338.5" cy="46" r="14"/>
  <text class="t2" x="338.5" y="50.5" text-anchor="middle">7</text>
  <circle class="w3" cx="378" cy="46" r="14"/>
  <text class="t2" x="378" y="50.5" text-anchor="middle">8</text>
  <circle class="w1" cx="417.5" cy="46" r="14"/>
  <text class="t2" x="417.5" y="50.5" text-anchor="middle">9</text>
  <circle class="w1" cx="457" cy="46" r="14"/>
  <text class="t2" x="457" y="50.5" text-anchor="middle">10</text>
  <circle class="w1" cx="496.5" cy="46" r="14"/>
  <text class="t2" x="496.5" y="50.5" text-anchor="middle">11</text>
  <circle class="w1" cx="536" cy="46" r="14"/>
  <text class="t2" x="536" y="50.5" text-anchor="middle">12</text>
  <circle class="w1" cx="575.5" cy="46" r="14"/>
  <text class="t2" x="575.5" y="50.5" text-anchor="middle">13</text>
  <circle class="w1" cx="615" cy="46" r="14"/>
  <text class="t2" x="615" y="50.5" text-anchor="middle">14</text>
  <circle class="w1" cx="654.5" cy="46" r="14"/>
  <text class="t2" x="654.5" y="50.5" text-anchor="middle">15</text>
  <circle class="w1" cx="694" cy="46" r="14"/>
  <text class="t2" x="694" y="50.5" text-anchor="middle">16</text>
  <text class="t2" x="378" y="74" text-anchor="middle">good</text>
  <text class="t2" x="4" y="95">Test 2</text>
  <circle class="box" cx="62" cy="90" r="14"/>
  <circle class="box" cx="101.5" cy="90" r="14"/>
  <circle class="box" cx="141" cy="90" r="14"/>
  <circle class="box" cx="180.5" cy="90" r="14"/>
  <circle class="box" cx="220" cy="90" r="14"/>
  <circle class="box" cx="259.5" cy="90" r="14"/>
  <circle class="box" cx="299" cy="90" r="14"/>
  <circle class="box" cx="338.5" cy="90" r="14"/>
  <circle class="box" cx="378" cy="90" r="14"/>
  <circle class="w1" cx="417.5" cy="90" r="14"/>
  <circle class="w1" cx="457" cy="90" r="14"/>
  <circle class="w1" cx="496.5" cy="90" r="14"/>
  <circle class="w2" cx="536" cy="90" r="14"/>
  <text class="t2" x="536" y="94.5" text-anchor="middle">12</text>
  <circle class="w1" cx="575.5" cy="90" r="14"/>
  <circle class="w1" cx="615" cy="90" r="14"/>
  <circle class="w1" cx="654.5" cy="90" r="14"/>
  <circle class="w1" cx="694" cy="90" r="14"/>
  <text class="t2" x="536" y="118" text-anchor="middle">bad</text>
  <text class="t2" x="4" y="139">Test 3</text>
  <circle class="box" cx="62" cy="134" r="14"/>
  <circle class="box" cx="101.5" cy="134" r="14"/>
  <circle class="box" cx="141" cy="134" r="14"/>
  <circle class="box" cx="180.5" cy="134" r="14"/>
  <circle class="box" cx="220" cy="134" r="14"/>
  <circle class="box" cx="259.5" cy="134" r="14"/>
  <circle class="box" cx="299" cy="134" r="14"/>
  <circle class="box" cx="338.5" cy="134" r="14"/>
  <circle class="box" cx="378" cy="134" r="14"/>
  <circle class="w1" cx="417.5" cy="134" r="14"/>
  <circle class="w3" cx="457" cy="134" r="14"/>
  <text class="t2" x="457" y="138.5" text-anchor="middle">10</text>
  <circle class="w1" cx="496.5" cy="134" r="14"/>
  <circle class="w1" cx="536" cy="134" r="14"/>
  <circle class="box" cx="575.5" cy="134" r="14"/>
  <circle class="box" cx="615" cy="134" r="14"/>
  <circle class="box" cx="654.5" cy="134" r="14"/>
  <circle class="box" cx="694" cy="134" r="14"/>
  <text class="t2" x="457" y="162" text-anchor="middle">good</text>
  <text class="t2" x="4" y="183">Test 4</text>
  <circle class="box" cx="62" cy="178" r="14"/>
  <circle class="box" cx="101.5" cy="178" r="14"/>
  <circle class="box" cx="141" cy="178" r="14"/>
  <circle class="box" cx="180.5" cy="178" r="14"/>
  <circle class="box" cx="220" cy="178" r="14"/>
  <circle class="box" cx="259.5" cy="178" r="14"/>
  <circle class="box" cx="299" cy="178" r="14"/>
  <circle class="box" cx="338.5" cy="178" r="14"/>
  <circle class="box" cx="378" cy="178" r="14"/>
  <circle class="box" cx="417.5" cy="178" r="14"/>
  <circle class="box" cx="457" cy="178" r="14"/>
  <circle class="w2" cx="496.5" cy="178" r="14"/>
  <text class="t2" x="496.5" y="182.5" text-anchor="middle">11</text>
  <circle class="w1" cx="536" cy="178" r="14"/>
  <circle class="box" cx="575.5" cy="178" r="14"/>
  <circle class="box" cx="615" cy="178" r="14"/>
  <circle class="box" cx="654.5" cy="178" r="14"/>
  <circle class="box" cx="694" cy="178" r="14"/>
  <text class="t2" x="496.5" y="206" text-anchor="middle">bad</text>
  <text class="t2" x="62" y="20" text-anchor="middle">good</text>
  <text class="t2" x="694" y="20" text-anchor="middle">bad</text>
  <text class="t2" x="4" y="227">Result</text>
  <circle class="box" cx="62" cy="222" r="14"/>
  <circle class="box" cx="101.5" cy="222" r="14"/>
  <circle class="box" cx="141" cy="222" r="14"/>
  <circle class="box" cx="180.5" cy="222" r="14"/>
  <circle class="box" cx="220" cy="222" r="14"/>
  <circle class="box" cx="259.5" cy="222" r="14"/>
  <circle class="box" cx="299" cy="222" r="14"/>
  <circle class="box" cx="338.5" cy="222" r="14"/>
  <circle class="box" cx="378" cy="222" r="14"/>
  <circle class="box" cx="417.5" cy="222" r="14"/>
  <circle class="box" cx="457" cy="222" r="14"/>
  <circle class="hot" cx="496.5" cy="222" r="14"/>
  <circle class="box" cx="536" cy="222" r="14"/>
  <circle class="box" cx="575.5" cy="222" r="14"/>
  <circle class="box" cx="615" cy="222" r="14"/>
  <circle class="box" cx="654.5" cy="222" r="14"/>
  <circle class="box" cx="694" cy="222" r="14"/>
  <text class="th" x="496.5" y="227" text-anchor="middle">11</text>
  <text class="th" x="496.5" y="252" text-anchor="middle">first bad commit</text>
</svg>
<figcaption>The commits Git tests when 0 is good, 16 is bad and the bug arrived in 11. Blue commits are still suspects at the start of each test: 16, then 8, 4 and 2.</figcaption>
</figure>

```bash
git bisect start
git bisect bad                    # current HEAD is broken
git bisect good v2.4.0            # this release was fine
# Git checks out a midpoint; test it and report:
git bisect good | bad | skip
git bisect run ./test.sh          # automate the whole search
git bisect log > bisect.log       # save the session; git bisect replay bisect.log redoes it
git bisect reset                  # return to the original branch
```

Details worth knowing:

- **`git bisect run` exit codes:** 0 means good, 125 means skip (untestable), 1 to 127 other than 125 mean bad, and anything else aborts the bisect. A script that fails to *build* should exit 125, not 1.
- **Terms:** when hunting for a change that is not a bug (such as a performance improvement), `git bisect start --term-old=slow --term-new=fast`, or use the built-in `old`/`new` terms, avoids mental inversion.
- **`--first-parent`:** `git bisect start --first-parent` follows only the first parent of merges, so the search identifies which merged pull request introduced the change rather than descending into its commits.
- **Cleaning up:** `--reset-when-found` (Git 2.56+), given to `start` or `run`, returns you to where you began as soon as the culprit is reported.
- **Paths:** `git bisect start bad good -- src/net/` restricts candidates to commits touching those paths.

## Cherry-pick

Cherry-pick applies the change introduced by existing commits onto the current branch as new commits. Internally it is a three-way merge with the picked commit's parent as base, the current `HEAD` as ours, and the picked commit as theirs, the same step rebase repeats for every commit. Typical uses are backporting a fix to a release branch and salvaging one commit from an abandoned branch.

```bash
git cherry-pick <sha>              # apply one commit
git cherry-pick A..B               # commits after A up to B (A excluded)
git cherry-pick A^..B              # A through B inclusive
git cherry-pick -x <sha>           # add "(cherry picked from commit …)" to the message
git cherry-pick -n <sha>           # apply to index and working tree only
git cherry-pick -m 1 <merge-sha>   # pick a merge, diffing against parent 1
git cherry-pick --continue | --skip | --abort
```

Because each pick is a new commit, picking the same change onto two branches and later merging them yields two commits with the same patch. The merge is usually clean, and `-x` records the relationship for anyone reading the history later. When rebasing, such duplicates are dropped automatically because their `patch-id` matches.

## Stash

A stash entry is an ordinary commit stored under `refs/stash`, with the stack of entries kept in that ref's reflog. Each entry is a merge-shaped commit:

```mermaid
flowchart RL
    W["W: working-tree state<br/>(stash@{0})"] --> H["H: HEAD when stashed"]
    W --> I["I: index state"]
    I --> H
    W -.-> U["U: untracked files<br/>(only with -u)"]
```

`W`'s first parent is the commit you were on, its second parent `I` records the staged changes, and an optional third parent records untracked files. This structure is why a dropped stash can be recovered with `git fsck` (see [Recovering a dropped stash](conflict-and-recovery.html#fsck-finding-commits-the-reflog-forgot)).

```bash
git stash push -m "wip: parser"        # stash tracked changes with a label
git stash push -u                      # include untracked files
git stash push -p                      # choose hunks interactively
git stash push -- path/to/file         # stash only some paths
git stash list
git stash show -p stash@{1}            # view an entry as a patch
git stash apply stash@{1}              # restore, keep the entry
git stash pop                          # restore and drop the top entry
git stash branch fix-parser stash@{0}  # new branch at the stash's base, then apply
git stash export --to-ref refs/stashes/backup   # turn the stash stack into pushable commits
git stash import refs/stashes/backup            # restore an exported stack
```

`git stash branch` is the reliable route when a stash no longer applies cleanly: it recreates the original base commit, applies the stash there, and drops it only on success. `export` and `import` (added in Git 2.51) convert the stash stack into a normal commit chain that can be pushed and fetched, so stashes can move between machines. For anything long-lived, a WIP commit on a branch is still easier to find than a stash.

## Reset, restore, and switch

`git reset` moves the current branch to another commit and, depending on mode, overwrites the index and working tree. The modes are a ladder of how much they touch:

| Mode | Moves branch | Resets index | Resets working tree | Typical use |
|------|:---:|:---:|:---:|-------------|
| `--soft` | Yes | No | No | Squash the last *n* commits: changes stay staged for a new commit |
| `--mixed` (default) | Yes | Yes | No | Unstage everything but keep edits |
| `--keep` | Yes | Yes | Only files that differ between the commits | Move the branch but abort rather than lose local edits |
| `--hard` | Yes | Yes | Yes | Discard all local changes; **uncommitted work is lost** |

```bash
git reset --soft HEAD~3        # collapse the last three commits into staged changes
git reset                      # unstage everything
git reset --hard origin/main   # match the remote exactly
```

Commits "lost" to a reset remain reachable through the reflog; see [Reflog: recovering lost commits](conflict-and-recovery.html#reflog-recovering-lost-commits). Uncommitted changes discarded by `--hard` are not recoverable unless they were once staged, in which case `git fsck --lost-found` may find their blobs.

Two commands introduced in Git 2.23 split `git checkout`'s overloaded roles and are the clearer choice for everyday work:

| Task | `checkout` form | Newer form |
|------|-----------------|------------|
| Switch branches | `git checkout topic` | `git switch topic` |
| Create and switch | `git checkout -b topic` | `git switch -c topic` |
| Discard working-tree edits to a file | `git checkout -- file` | `git restore file` |
| Unstage a file | `git reset file` | `git restore --staged file` |
| Restore a file from another commit | `git checkout abc123 -- file` | `git restore --source=abc123 file` |

## Revert

`git revert` creates a new commit that applies the inverse of an existing one. It does not rewrite history, so it is the correct way to undo a change on a shared branch.

```bash
git revert <sha>                  # new commit undoing <sha>
git revert -n A..B                # stage the inverse of a range, commit once
git revert -m 1 <merge-sha>       # undo a merge relative to its first parent
```

Reverting a merge needs `-m` to name the mainline parent. The revert undoes the merge's *content*, but the merged commits remain in history as ancestors, so a later attempt to merge the same branch again brings in only changes made after the original merge. To reintroduce the whole branch, revert the revert first.

## Inspecting history

These commands are read-only and always safe.

```bash
git log --oneline --graph --all          # topology of every branch
git log --follow -- path                 # one file's history across renames
git log -S 'retryCount'                  # commits that add or remove the string ("pickaxe")
git log -G 'retry[A-Z][a-z]+'            # commits whose diff matches a regex
git log -L :parse_header:src/http.c      # history of one function
git log main..feature                    # commits on feature not yet on main
git log main...feature --left-right      # commits unique to each side

git diff --staged                        # index vs HEAD
git range-diff main old-feature feature  # compare two versions of a rebased branch

git blame -L 40,60 path                  # line authorship for a range
git blame --ignore-revs-file .git-blame-ignore-revs path   # skip reformatting (automatic in 2.98)
```

`git range-diff` is the standard way to review what changed between two iterations of a rebased branch, since ordinary diffs between rewritten branches are dominated by upstream changes. A `.git-blame-ignore-revs` file at the root of the repository, listing mass-reformatting commits, keeps `blame` pointing at meaningful changes. Git 2.98 reads it automatically; earlier versions need `blame.ignoreRevsFile`. GitHub's blame view honours it too.

## Hooks

Hooks are programs Git runs at defined points in its workflow. A non-zero exit from a `pre-*` hook (and a few others such as `commit-msg`) aborts the operation, which makes hooks useful as guardrails. They are not copied by `clone`, so teams distribute them through a framework (pre-commit, Husky, Lefthook), a tracked directory selected with `core.hooksPath`, or configuration.

**Client-side hooks**

| Hook | Runs | Common use |
|------|------|------------|
| `pre-commit` | Before the commit message is requested | Lint and format staged files, run fast tests, scan for secrets |
| `prepare-commit-msg` | Before the editor opens | Pre-fill a template or ticket number |
| `commit-msg` | After the message is written | Enforce a message format such as Conventional Commits |
| `post-commit` | After the commit is created | Notifications |
| `pre-rebase` | Before a rebase starts | Refuse to rebase protected branches |
| `post-checkout`, `post-merge` | After checkout/switch and merge | Reinstall dependencies, regenerate files |
| `post-rewrite` | After `commit --amend` and rebase | Update external references to old hashes |
| `pre-push` | Before objects are sent | Run the full test suite |

**Server-side hooks** run on the receiving repository during a push and cannot be bypassed by the client:

| Hook | Runs | Common use |
|------|------|------------|
| `pre-receive` | Once per push, before any ref is updated | Policy checks on the whole push; reject all refs or none |
| `update` | Once per ref being updated | Per-branch permission checks |
| `post-receive` | After all refs are updated | Trigger CI, deployments, notifications |
| `report` | After ref updates, before the client gets its status (Git 2.98+) | Filter or amend the status report |
| `reference-transaction` | At each stage of every ref transaction | Auditing and replication of ref changes |

Hosted forges do not let you install arbitrary server hooks; they provide the same guarantees through branch protection rules, required status checks, push rulesets and secret-scanning push protection.

### Config-based hooks

Since Git 2.54 hooks can also be declared in configuration, which allows several commands per event and central management through system or global config. Git 2.55 added optional parallel execution.

```ini
[hook "linter"]
    event = pre-commit
    event = pre-push
    command = ~/bin/linter --staged

[hook "msgcheck"]
    event = commit-msg
    command = ~/bin/check-message
```

```bash
git hook list pre-commit          # hooks configured for an event, including .git/hooks
git hook run pre-commit           # run them by hand
```

Each hook can be disabled with `hook.<name>.enabled=false`; since Git 2.98, `hook.<event>.enabled=false` silences an event entirely, including the script in `.git/hooks`. `hook.jobs` runs hooks concurrently, but only if every configured hook for that event sets `hook.<name>.parallel=true`. Hooks that share the index or the message file, among them `pre-commit` and `commit-msg`, always run one at a time.

### Example `pre-commit` hook

```sh
#!/bin/sh
# .git/hooks/pre-commit: reject commits that fail lint or add debug output
set -e

npm run --silent lint || { echo "Lint failed; commit aborted." >&2; exit 1; }

if git diff --cached -U0 | grep -E '^\+.*console\.(log|debug)\(' >/dev/null; then
    echo "Remove console.log/debug calls before committing." >&2
    exit 1
fi
```

The check examines only added lines of the staged diff (`^\+`), so existing debug statements elsewhere in a file do not block unrelated commits. Any hook can be bypassed locally with `git commit --no-verify`, so treat client-side hooks as convenience and enforce policy on the server or in CI.

## See also

- [Object Model & Storage](object-model.html): the commit graph and object store these algorithms operate on
- [Conflicts & Recovery](conflict-and-recovery.html): resolving conflicts and recovering lost commits
- [Protocols & Performance](protocols-and-performance.html): the commit-graph file, pack formats, and maintenance
- [Branching Strategies](../branching.html): GitHub Flow, GitLab Flow, Git Flow and trunk-based development
- [Algorithm Design Techniques](../../algorithms/design-techniques.html): dynamic programming and edit distance, the family of problems a line diff belongs to
