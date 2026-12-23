---
layout: docs
title: "Algorithms: Core Data Structures"
description: "Arrays, lists, hash tables, search trees, heaps and tries: how each is laid out, what it costs, and how to choose."
permalink: /docs/algorithms/data-structures.html
---

A data structure is a decision about which questions will be cheap. A sorted array answers "what lies between these two keys?" at once and makes insertion expensive; a hash table does the reverse. After this page you should be able to pick a structure from the operations a program performs, and to predict where the choice will hurt.

## Choosing a structure

| You mostly need | Use | Find | Insert | Delete | In order? |
|---|---|---|---|---|---|
| Access by position, scans | dynamic array | $O(n)$ | $O(1)^*$ at the end | $O(n)$ | insertion order |
| Access by exact key | hash table | $O(1)^\dagger$ | $O(1)^{*\dagger}$ | $O(1)^\dagger$ | no |
| Ranges, nearest key, sorted iteration | balanced tree or B-tree | $O(\log n)$ | $O(\log n)$ | $O(\log n)$ | yes |
| The same, but data rarely changes | sorted array | $O(\log n)$ | $O(n)$ | $O(n)$ | yes |
| The smallest item, repeatedly | binary heap | $O(1)$ for the minimum | $O(\log n)$ | $O(\log n)$ for the minimum | no |
| First in first out, or both ends | ring buffer (deque) | $O(n)$ | $O(1)^*$ at the ends | $O(1)$ at the ends | insertion order |
| Prefixes of strings | trie | $O(L)$ | $O(L)$ | $O(L)$ | yes |

$^*$ amortised. $^\dagger$ expected, given a good hash function. $L$ is the key length.

When unsure, start with an array, and move to a hash table when lookups by key appear. Most other choices need a reason: order, a priority, a prefix, or a latency limit.

## Arrays and lists

An array stores items side by side, so the address of item $i$ is `base + i * size`: one multiplication and one load for any $i$. A **dynamic array** (Python `list`, C++ `vector`, Java `ArrayList`, Rust `Vec`) adds spare capacity at the end and grows by a constant factor when full, which makes appending [$O(1)$ amortised](./#amortised-analysis). The factor trades memory for copying. C++ libraries use 2 or 1.5; CPython 3.14 grows by about one eighth, so a list wastes little memory and copies more often.

A **linked list** stores each item in its own node with a pointer to the next. Inserting or removing costs $O(1)$, *once you hold a pointer to the place*. Finding the place costs $O(n)$, and the walk is slow for a reason the operation count does not show.

<figure class="fig">
<svg viewBox="0 0 700 318" role="img" aria-label="An array packed into one cache line compared with linked list nodes scattered in memory">
  <defs><marker id="ds-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="20" y="24">Array of 4-byte integers</text>
  <rect class="w1" x="20" y="36" width="41" height="34"/>
  <text x="40.5" y="58" text-anchor="middle">7</text>
  <rect class="w1" x="61" y="36" width="41" height="34"/>
  <text x="81.5" y="58" text-anchor="middle">3</text>
  <rect class="w1" x="102" y="36" width="41" height="34"/>
  <text x="122.5" y="58" text-anchor="middle">9</text>
  <rect class="w1" x="143" y="36" width="41" height="34"/>
  <text x="163.5" y="58" text-anchor="middle">4</text>
  <rect class="w1" x="184" y="36" width="41" height="34"/>
  <text x="204.5" y="58" text-anchor="middle">1</text>
  <rect class="w1" x="225" y="36" width="41" height="34"/>
  <text x="245.5" y="58" text-anchor="middle">8</text>
  <rect class="w1" x="266" y="36" width="41" height="34"/>
  <text x="286.5" y="58" text-anchor="middle">2</text>
  <rect class="w1" x="307" y="36" width="41" height="34"/>
  <text x="327.5" y="58" text-anchor="middle">6</text>
  <rect class="w1" x="348" y="36" width="41" height="34"/>
  <text x="368.5" y="58" text-anchor="middle">5</text>
  <rect class="w1" x="389" y="36" width="41" height="34"/>
  <text x="409.5" y="58" text-anchor="middle">0</text>
  <rect class="w1" x="430" y="36" width="41" height="34"/>
  <text x="450.5" y="58" text-anchor="middle">3</text>
  <rect class="w1" x="471" y="36" width="41" height="34"/>
  <text x="491.5" y="58" text-anchor="middle">8</text>
  <rect class="w1" x="512" y="36" width="41" height="34"/>
  <text x="532.5" y="58" text-anchor="middle">7</text>
  <rect class="w1" x="553" y="36" width="41" height="34"/>
  <text x="573.5" y="58" text-anchor="middle">1</text>
  <rect class="w1" x="594" y="36" width="41" height="34"/>
  <text x="614.5" y="58" text-anchor="middle">9</text>
  <rect class="w1" x="635" y="36" width="41" height="34"/>
  <text x="655.5" y="58" text-anchor="middle">2</text>
  <path class="edge" d="M20 80V88H676V80"/>
  <text class="t2" x="348" y="106" text-anchor="middle">one 64-byte cache line: a single miss brings in 16 items</text>
  <text class="th" x="20" y="146">Linked list of the same integers</text>
  <rect class="w2" x="20" y="166" width="38" height="34"/>
  <rect class="box" x="58" y="166" width="62" height="34"/>
  <text x="39" y="188" text-anchor="middle">7</text>
  <text class="t2" x="89" y="188" text-anchor="middle">next</text>
  <rect class="w2" x="470" y="166" width="38" height="34"/>
  <rect class="box" x="508" y="166" width="62" height="34"/>
  <text x="489" y="188" text-anchor="middle">3</text>
  <text class="t2" x="539" y="188" text-anchor="middle">next</text>
  <rect class="w2" x="170" y="236" width="38" height="34"/>
  <rect class="box" x="208" y="236" width="62" height="34"/>
  <text x="189" y="258" text-anchor="middle">9</text>
  <text class="t2" x="239" y="258" text-anchor="middle">next</text>
  <rect class="w2" x="560" y="236" width="38" height="34"/>
  <rect class="box" x="598" y="236" width="62" height="34"/>
  <text x="579" y="258" text-anchor="middle">4</text>
  <text class="t2" x="629" y="258" text-anchor="middle">next</text>
  <rect class="w2" x="320" y="166" width="38" height="34"/>
  <rect class="box" x="358" y="166" width="62" height="34"/>
  <text x="339" y="188" text-anchor="middle">1</text>
  <text class="t2" x="389" y="188" text-anchor="middle">next</text>
  <rect class="w2" x="20" y="236" width="38" height="34"/>
  <rect class="box" x="58" y="236" width="62" height="34"/>
  <text x="39" y="258" text-anchor="middle">8</text>
  <text class="t2" x="89" y="258" text-anchor="middle">next</text>
  <path class="edge" d="M120 176C200 146 380 146 468 176" marker-end="url(#ds-a)"/>
  <path class="edge" d="M500 202C480 226 330 224 272 246" marker-end="url(#ds-a)"/>
  <path class="edge" d="M270 262C360 292 500 286 558 260" marker-end="url(#ds-a)"/>
  <path class="edge" d="M600 234C560 212 480 214 422 194" marker-end="url(#ds-a)"/>
  <path class="edge" d="M340 202C300 226 180 222 122 246" marker-end="url(#ds-a)"/>
  <text class="t2" x="360" y="306" text-anchor="middle">each node 24 bytes or more after headers, usually on a different line: up to one miss per item</text>
</svg>
<figcaption>The same sequence stored two ways. Both take Θ(n) steps to traverse. The array lets the hardware fetch ahead; the list hides each address inside the previous node, so the loads must happen one after another.</figcaption>
</figure>

Summing ten million integers on the desktop used for this section's measurements took 0.11 ns per item from an array and 109 ns from a list whose nodes had been shuffled in memory. Inserting in the middle of an array must move everything after it, but moving is a sequential copy at many gigabytes per second, so arrays win even there up to surprisingly large sizes.

Linked lists earn their place when nodes belong to several structures at once (an LRU cache threads a list through the entries of a hash table), when an item's address must not change, or when lists are spliced whole.

**Stacks** need only the end of an array. **Queues** need both ends, and removing from the front of a plain array is $O(n)$ because the rest shifts. The usual answer is a **ring buffer**: a fixed block with `head` and `count`, where position `(head + i) mod capacity` holds the $i$-th item. In Python use `collections.deque`; `list.pop(0)` in a loop is a common accidental quadratic.

## Hash tables

A hash table turns a key into a position. A hash function maps the key to a large integer, and the integer is reduced to one of $m$ slots. If every key had its own slot, a lookup would be one array access. Keys do collide, and sooner than intuition suggests: with 23 keys in 365 slots a collision is already more likely than not. The design question is what to do then.

- **Separate chaining** keeps a small list per slot. Removal is simple and the table can hold more keys than slots, but every step along a chain is another pointer to follow.
- **Open addressing** stores all keys in the array. If a slot is taken, the insertion *probes* others in a fixed sequence, and lookups follow the same sequence until they meet the key or an empty slot. **Linear probing** tries the next slot, then the next. **Double hashing** steps by a stride computed from the key.

{% include lab.html id="hash-table" title="Collisions, load and clustering" caption="Each stack shows how many entries must be examined to find the key in that slot. Raise the number of keys and watch runs form under linear probing: a run grows faster the longer it is. Tap a slot to search for an absent key. Then switch to keys that are multiples of 32, reduced by a plain modulo. Every key in this table now wants slot 0, and the average hit leaves its curve although the load factor has not changed." %}

### Load factor

The cost depends on the **load factor** $\alpha = n/m$, not on $n$. For a hash function that behaves randomly, the expected number of entries examined is:

| Method | Key present | Key absent (or insertion) | Absent, $\alpha = 0.5$ | Absent, $\alpha = 0.9$ |
|---|---|---|---:|---:|
| Chaining | $1 + \alpha/2$ | $\alpha$ | 0.5 | 0.9 |
| Double hashing | $\frac{1}{\alpha} \ln \frac{1}{1-\alpha}$ | $\frac{1}{1-\alpha}$ | 2 | 10 |
| Linear probing | $\frac12\left(1 + \frac{1}{1-\alpha}\right)$ | $\frac12\left(1 + \frac{1}{(1-\alpha)^2}\right)$ | 2.5 | 50.5 |

The $1/(1-\alpha)$ has a simple reading. Each probe finds a free slot with probability $1-\alpha$, and an event of probability $p$ takes $1/p$ tries on average. Linear probing is worse because its probes are not independent: a run of $k$ full slots catches any key that hashes into it, with probability about $k/m$, and then becomes $k+1$ long. This is **primary clustering**.

Linear probing is still the basis of the fastest tables. Four probes into neighbouring slots usually touch a single cache line, while four double-hashing probes touch four. The remedy for clustering is to keep $\alpha$ moderate and resize when it is exceeded, copying everything to a table twice the size. This is amortised $O(1)$ per insertion, by the same argument as for dynamic arrays.

### Deletion

With open addressing a slot cannot simply be emptied, because a probe sequence for another key may pass through it and would now stop early. Either leave a **tombstone** ("deleted, keep looking"), which must be counted towards the load and cleaned up at the next rebuild, or, with linear probing, shift later members of the run back into the hole.

### What production tables do

| Table | Collisions | Resizes at |
|---|---|---|
| CPython 3.14 `dict` | open addressing; the probe sequence mixes in the high hash bits; entries kept in a separate dense array, which preserves insertion order | 2/3 full |
| Java `HashMap` | chaining; a bucket reaching 8 entries becomes a red-black tree once the table has 64 or more slots | 3/4 |
| C++ `std::unordered_map` | chaining, in effect required by the standard's bucket interface and stable references | 1 (default) |
| Abseil `flat_hash_map`, Rust `HashMap` | open addressing in the Swiss table design: one metadata byte per slot, 7 bits of which come from the hash | 7/8 |
| Go 1.24 and later `map` | Swiss tables in groups of 8, split into tables of at most 1,024 entries so that growth is incremental | 7/8 |

The Swiss table idea is worth knowing. A lookup compares 7 hash bits against a group of 8 or 16 metadata bytes with one vector instruction, and only visits slots whose bits match. A wrong slot matches with probability 1/128, so nearly every lookup inspects one real key, even in a table that is 80% full.

Theory is still moving here as well. In 2025 Farach-Colton, Krapivin and Kuszmaul showed that open addressing without moving keys can reach [far better probe bounds in very full tables](https://arxiv.org/abs/2501.02305) than had been conjectured since 1985.

### Where hash tables fail

- **Bad hash functions.** The worst case is $O(n)$ per operation. Taking `k % m` with $m$ a power of two keeps only the low bits, so aligned addresses, or any multiples of a large power of two, collapse onto a few slots. Mix the bits first.
- **Attackers.** If outsiders choose the keys and know the function, they can send keys that all collide and turn linear work into quadratic. Python, Rust and others therefore use a keyed hash (SipHash) with a random key per process for strings.
- **Mutable keys.** Changing a key after insertion changes its hash and loses the entry. Equal keys must also have equal hashes, so override both methods or neither.
- **Order.** Ranges, "next larger key" and sorted output are unavailable. That is what trees are for.

## Search trees

A **binary search tree** keeps smaller keys to the left of each node and larger ones to the right. A lookup discards a subtree at every step, so its cost is the height. Nothing in that rule keeps the height small.

<figure class="fig">
<svg viewBox="0 0 700 290" role="img" aria-label="A degenerate binary search tree next to a balanced one holding the same keys">
  <text class="th" x="20" y="24">Inserted 1, 2, 3, … 7</text>
  <text class="th" x="290" y="24">Inserted 4, 2, 6, 1, 3, 5, 7</text>
  <path class="edge" d="M30 56L60 92"/>
  <path class="edge" d="M60 92L90 128"/>
  <path class="edge" d="M90 128L120 164"/>
  <path class="edge" d="M120 164L150 200"/>
  <path class="edge" d="M150 200L180 236"/>
  <path class="edge" d="M180 236L210 272"/>
  <circle class="w2" cx="30" cy="56" r="16"/>
  <text x="30" y="61" text-anchor="middle">1</text>
  <circle class="w2" cx="60" cy="92" r="16"/>
  <text x="60" y="97" text-anchor="middle">2</text>
  <circle class="w2" cx="90" cy="128" r="16"/>
  <text x="90" y="133" text-anchor="middle">3</text>
  <circle class="w2" cx="120" cy="164" r="16"/>
  <text x="120" y="169" text-anchor="middle">4</text>
  <circle class="w2" cx="150" cy="200" r="16"/>
  <text x="150" y="205" text-anchor="middle">5</text>
  <circle class="w2" cx="180" cy="236" r="16"/>
  <text x="180" y="241" text-anchor="middle">6</text>
  <circle class="w2" cx="210" cy="272" r="16"/>
  <text x="210" y="277" text-anchor="middle">7</text>
  <path class="edge" d="M470 64L370 134"/>
  <path class="edge" d="M470 64L570 134"/>
  <path class="edge" d="M370 134L320 204"/>
  <path class="edge" d="M370 134L420 204"/>
  <path class="edge" d="M570 134L520 204"/>
  <path class="edge" d="M570 134L620 204"/>
  <circle class="w1" cx="470" cy="64" r="16"/>
  <text x="470" y="69" text-anchor="middle">4</text>
  <circle class="w1" cx="370" cy="134" r="16"/>
  <text x="370" y="139" text-anchor="middle">2</text>
  <circle class="w1" cx="570" cy="134" r="16"/>
  <text x="570" y="139" text-anchor="middle">6</text>
  <circle class="w1" cx="320" cy="204" r="16"/>
  <text x="320" y="209" text-anchor="middle">1</text>
  <circle class="w1" cx="420" cy="204" r="16"/>
  <text x="420" y="209" text-anchor="middle">3</text>
  <circle class="w1" cx="520" cy="204" r="16"/>
  <text x="520" y="209" text-anchor="middle">5</text>
  <circle class="w1" cx="620" cy="204" r="16"/>
  <text x="620" y="209" text-anchor="middle">7</text>
  <text class="t2" x="30" y="240">height 7: finding 7</text>
  <text class="t2" x="30" y="258">takes 7 comparisons</text>
  <text class="t2" x="470" y="258" text-anchor="middle">height 3: any key takes at most 3</text>
</svg>
<figcaption>Two valid search trees over the same seven keys. Insertion order alone decides the shape of an unbalanced tree. At a million keys the difference is 1,000,000 levels against 20.</figcaption>
</figure>

Inserting $n$ keys in *random* order gives an expected depth of about $1.39 \log_2 n$ per lookup. Real data often arrives sorted, so practical trees rebalance as they go. The tool is the rotation.

<figure class="fig">
<svg viewBox="0 0 700 270" role="img" aria-label="Tree rotation moving node x above node y and reattaching subtree B">
  <defs><marker id="ds-r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <path class="edge" d="M150 50L90 110"/>
  <path class="edge" d="M150 50L210 110"/>
  <path class="edge" d="M90 110L50 170"/>
  <path class="edge" d="M90 110L130 170"/>
  <path class="w3" d="M50 170L20 228H80Z"/>
  <text class="ti" x="50" y="214" text-anchor="middle">A</text>
  <path class="w4" d="M130 170L100 228H160Z"/>
  <text class="ti" x="130" y="214" text-anchor="middle">B</text>
  <path class="w7" d="M210 110L180 168H240Z"/>
  <text class="ti" x="210" y="154" text-anchor="middle">C</text>
  <circle class="w1" cx="150" cy="50" r="18"/>
  <text class="ti" x="150" y="55" text-anchor="middle">y</text>
  <circle class="w1" cx="90" cy="110" r="18"/>
  <text class="ti" x="90" y="115" text-anchor="middle">x</text>
  <path class="edge" d="M530 50L470 110"/>
  <path class="edge" d="M530 50L590 110"/>
  <path class="edge" d="M590 110L550 170"/>
  <path class="edge" d="M590 110L630 170"/>
  <path class="w3" d="M470 110L440 168H500Z"/>
  <text class="ti" x="470" y="154" text-anchor="middle">A</text>
  <path class="w4" d="M550 170L520 228H580Z"/>
  <text class="ti" x="550" y="214" text-anchor="middle">B</text>
  <path class="w7" d="M630 170L600 228H660Z"/>
  <text class="ti" x="630" y="214" text-anchor="middle">C</text>
  <circle class="w1" cx="530" cy="50" r="18"/>
  <text class="ti" x="530" y="55" text-anchor="middle">x</text>
  <circle class="w1" cx="590" cy="110" r="18"/>
  <text class="ti" x="590" y="115" text-anchor="middle">y</text>
  <path class="edge" d="M280 120H410" marker-end="url(#ds-r)"/>
  <text class="th" x="345" y="108" text-anchor="middle">rotate right</text>
  <path class="edge" d="M410 150H280" marker-end="url(#ds-r)"/>
  <text class="th" x="345" y="172" text-anchor="middle">rotate left</text>
  <text class="t2" x="345" y="256" text-anchor="middle">in-order sequence on both sides: A, x, B, y, C</text>
</svg>
<figcaption>A rotation changes three links and lifts one side by a level. Every key in B lies between x and y, so hanging B on the other node keeps the order intact.</figcaption>
</figure>

| Scheme | Rule | Height at most | Character |
|---|---|---|---|
| AVL | heights of siblings differ by at most 1 | $1.44 \log_2 n$ | shallower, more rebalancing |
| Red-black | no two consecutive red nodes; equal number of black nodes on every path | $2 \log_2(n+1)$ | at most two rotations per insertion, three per deletion; Java `TreeMap`, typical C++ `std::map` |
| Treap, skip list | random priorities or levels | $O(\log n)$ expected | simple code; [skip lists](probabilistic-structures.html) suit concurrency |
| B-tree | nodes hold many keys and stay at least half full | $O(\log_B n)$ | built for blocks of memory or disk |

### B-trees

Every step down a binary tree is a pointer to somewhere else, and usually a cache miss. A **B-tree** makes nodes as large as a block and searches inside the block, where access is cheap.

<figure class="fig">
<svg viewBox="0 0 700 276" role="img" aria-label="A B-tree with a wide root and children, with a table of keys reachable per level">
  <text class="th" x="20" y="24">B-tree with 4 KB nodes (about 250 keys each)</text>
  <path class="edge" d="M230 68L110 104"/>
  <path class="edge" d="M290 68L350 104"/>
  <path class="edge" d="M350 68L590 104"/>
  <rect class="w3" x="20" y="104" width="45" height="28"/>
  <text class="t2" x="42.5" y="123" text-anchor="middle">12</text>
  <rect class="w3" x="65" y="104" width="45" height="28"/>
  <text class="t2" x="87.5" y="123" text-anchor="middle">25</text>
  <rect class="w3" x="110" y="104" width="45" height="28"/>
  <text class="t2" x="132.5" y="123" text-anchor="middle">…</text>
  <rect class="w3" x="155" y="104" width="45" height="28"/>
  <text class="t2" x="177.5" y="123" text-anchor="middle">88</text>
  <path class="edge" d="M50 132L50 160"/>
  <rect class="box" x="24" y="160" width="52" height="20"/>
  <path class="edge" d="M110 132L110 160"/>
  <rect class="box" x="84" y="160" width="52" height="20"/>
  <path class="edge" d="M170 132L170 160"/>
  <rect class="box" x="144" y="160" width="52" height="20"/>
  <rect class="w3" x="260" y="104" width="45" height="28"/>
  <text class="t2" x="282.5" y="123" text-anchor="middle">120</text>
  <rect class="w3" x="305" y="104" width="45" height="28"/>
  <text class="t2" x="327.5" y="123" text-anchor="middle">131</text>
  <rect class="w3" x="350" y="104" width="45" height="28"/>
  <text class="t2" x="372.5" y="123" text-anchor="middle">…</text>
  <rect class="w3" x="395" y="104" width="45" height="28"/>
  <text class="t2" x="417.5" y="123" text-anchor="middle">190</text>
  <path class="edge" d="M290 132L290 160"/>
  <rect class="box" x="264" y="160" width="52" height="20"/>
  <path class="edge" d="M350 132L350 160"/>
  <rect class="box" x="324" y="160" width="52" height="20"/>
  <path class="edge" d="M410 132L410 160"/>
  <rect class="box" x="384" y="160" width="52" height="20"/>
  <rect class="w3" x="500" y="104" width="45" height="28"/>
  <text class="t2" x="522.5" y="123" text-anchor="middle">215</text>
  <rect class="w3" x="545" y="104" width="45" height="28"/>
  <text class="t2" x="567.5" y="123" text-anchor="middle">240</text>
  <rect class="w3" x="590" y="104" width="45" height="28"/>
  <text class="t2" x="612.5" y="123" text-anchor="middle">…</text>
  <rect class="w3" x="635" y="104" width="45" height="28"/>
  <text class="t2" x="657.5" y="123" text-anchor="middle">288</text>
  <path class="edge" d="M530 132L530 160"/>
  <rect class="box" x="504" y="160" width="52" height="20"/>
  <path class="edge" d="M590 132L590 160"/>
  <rect class="box" x="564" y="160" width="52" height="20"/>
  <path class="edge" d="M650 132L650 160"/>
  <rect class="box" x="624" y="160" width="52" height="20"/>
  <rect class="w1" x="230" y="40" width="60" height="28"/>
  <text class="t2" x="260" y="59" text-anchor="middle">100</text>
  <rect class="w1" x="290" y="40" width="60" height="28"/>
  <text class="t2" x="320" y="59" text-anchor="middle">200</text>
  <rect class="w1" x="350" y="40" width="60" height="28"/>
  <text class="t2" x="380" y="59" text-anchor="middle">…</text>
  <rect class="w1" x="410" y="40" width="60" height="28"/>
  <text class="t2" x="440" y="59" text-anchor="middle">24,900</text>
  <text class="th" x="20" y="214">levels</text>
  <text class="t2" x="180" y="214" text-anchor="middle">1</text>
  <text class="t2" x="300" y="214" text-anchor="middle">2</text>
  <text class="t2" x="420" y="214" text-anchor="middle">3</text>
  <text class="t2" x="540" y="214" text-anchor="middle">4</text>
  <text class="th" x="20" y="238">keys reachable</text>
  <text class="t2" x="180" y="238" text-anchor="middle">250</text>
  <text class="t2" x="300" y="238" text-anchor="middle">62,500</text>
  <text class="t2" x="420" y="238" text-anchor="middle">15.6 million</text>
  <text class="t2" x="540" y="238" text-anchor="middle">3.9 billion</text>
  <text class="th" x="20" y="262">binary tree levels</text>
  <text class="t2" x="180" y="262" text-anchor="middle">8</text>
  <text class="t2" x="300" y="262" text-anchor="middle">16</text>
  <text class="t2" x="420" y="262" text-anchor="middle">24</text>
  <text class="t2" x="540" y="262" text-anchor="middle">32</text>
</svg>
<figcaption>Making nodes wide makes the tree shallow. Fan-out 250 is typical of small keys in a 4 KB page; the last row is the height of a perfectly balanced binary tree over the same keys.</figcaption>
</figure>

This is not only for disks. Rust's ordered map is a B-tree with up to 11 keys per node, because cache lines reward the same layout. The disk-based version, including splits and the B+ variant that chains its leaves, is covered under [storage engines](../technology/database-design/storage-internals.html#b-trees).

### Trees against hash tables, measured

<figure class="fig">
<svg viewBox="0 0 700 330" role="img" aria-label="Log-log chart of measured lookup time for linear scan, binary search, a red-black tree and a hash table">
  <path class="grid" d="M60 237.5H560"/>
  <text class="t2" x="52" y="241.473" text-anchor="end">10</text>
  <path class="grid" d="M60 156.1H560"/>
  <text class="t2" x="52" y="160.139" text-anchor="end">100</text>
  <path class="grid" d="M60 74.8H560"/>
  <text class="t2" x="52" y="78.8059" text-anchor="end">1,000</text>
  <path class="grid" d="M60.0 36V280"/>
  <text class="t2" x="60" y="298" text-anchor="middle">4</text>
  <path class="grid" d="M150.9 36V280"/>
  <text class="t2" x="150.909" y="298" text-anchor="middle">64</text>
  <path class="grid" d="M241.8 36V280"/>
  <text class="t2" x="241.818" y="298" text-anchor="middle">1,024</text>
  <path class="grid" d="M332.7 36V280"/>
  <text class="t2" x="332.727" y="298" text-anchor="middle">16 K</text>
  <path class="grid" d="M423.6 36V280"/>
  <text class="t2" x="423.636" y="298" text-anchor="middle">262 K</text>
  <path class="grid" d="M560.0 36V280"/>
  <text class="t2" x="560" y="298" text-anchor="middle">16.8 M</text>
  <path class="axis" d="M60 36V280H560"/>
  <text class="t2" x="310" y="320" text-anchor="middle">keys stored (log scale)</text>
  <text class="t2" x="16" y="24">nanoseconds per lookup (log scale)</text>
  <path class="s4" d="M60.0 265.7L82.7 256.1L105.5 250.6L128.2 239.7L150.9 224.6L173.6 212.3L196.4 190.7L241.8 144.0L287.3 99.9"/>
  <text class="th" x="279.273" y="97.8665" text-anchor="end">linear scan</text>
  <path class="s1" d="M60.0 257.3L82.7 241.2L105.5 231.0L128.2 220.0L150.9 213.0L173.6 208.2L196.4 202.3L241.8 193.4L287.3 189.7L332.7 178.9L378.2 169.2L423.6 162.3L469.1 150.4L514.5 126.4L560.0 100.4"/>
  <text class="th" x="568" y="104.38">sorted array</text>
  <path class="s2" d="M60.0 257.3L82.7 242.4L105.5 235.1L128.2 225.3L150.9 219.1L173.6 213.3L196.4 204.4L241.8 193.1L287.3 181.0L332.7 167.8L378.2 141.2L423.6 89.7L469.1 78.2L514.5 67.1L560.0 52.2"/>
  <text class="th" x="568" y="56.2083">red-black tree</text>
  <path class="s3" d="M60.0 253.8L82.7 268.1L105.5 264.9L128.2 252.7L150.9 251.6L173.6 252.7L196.4 253.8L241.8 249.1L287.3 246.7L332.7 239.3L378.2 231.3L423.6 210.4L469.1 171.7L514.5 172.0L560.0 171.0"/>
  <text class="th" x="568" y="174.977">hash table</text>
</svg>
<figcaption>Measured time to find a random present 4-byte key (GCC 14, -O2; <code>std::map</code>, <code>std::unordered_map</code>, <code>std::lower_bound</code>). Every curve that reaches large sizes bends upwards where its data outgrows a cache. At 16.8 million keys the tree takes 1896 ns, the sorted array 485 and the hash table 66. Below about 64 keys, reading the whole array in order beats binary search.</figcaption>
</figure>

The tree and the sorted array perform nearly the same number of comparisons. The gap between them is memory layout. For a table that is built once and then only read, a sorted array with binary search is smaller and faster than a tree and still supports ranges.

A balanced tree also accepts extra information. Store the size of each subtree in its root and "the $k$-th smallest" and "how many keys are below $x$" take $O(\log n)$. Store the maximum endpoint and it becomes an interval tree. Any value that can be computed from a node's children survives rotations.

## Heaps and priority queues

A **priority queue** returns the smallest (or largest) item on demand: the next event in a simulation, the next deadline in a scheduler, the nearest vertex in [Dijkstra's algorithm](graphs-and-search.html#dijkstras-algorithm). Full sorting would do more work than required. A **binary heap** maintains only one rule: no parent is larger than its children.

<figure class="fig">
<svg viewBox="0 0 700 316" role="img" aria-label="A binary heap of ten items drawn as a tree and as the array that stores it">
  <path class="sa" d="M350 40L210 95"/>
  <path class="edge" d="M350 40L490 95"/>
  <path class="edge" d="M210 95L130 150"/>
  <path class="sa" d="M210 95L290 150"/>
  <path class="edge" d="M490 95L420 150"/>
  <path class="edge" d="M490 95L560 150"/>
  <path class="edge" d="M130 150L90 205"/>
  <path class="edge" d="M130 150L170 205"/>
  <path class="sa" d="M290 150L250 205"/>
  <circle class="hot" cx="350" cy="40" r="17"/>
  <text x="350" y="45" text-anchor="middle">2</text>
  <rect class="hot" x="60" y="250" width="58" height="34"/>
  <text x="89" y="272" text-anchor="middle">2</text>
  <text class="t2" x="89" y="302" text-anchor="middle">0</text>
  <circle class="hot" cx="210" cy="95" r="17"/>
  <text x="210" y="100" text-anchor="middle">5</text>
  <rect class="hot" x="118" y="250" width="58" height="34"/>
  <text x="147" y="272" text-anchor="middle">5</text>
  <text class="t2" x="147" y="302" text-anchor="middle">1</text>
  <circle class="w1" cx="490" cy="95" r="17"/>
  <text x="490" y="100" text-anchor="middle">3</text>
  <rect class="w1" x="176" y="250" width="58" height="34"/>
  <text x="205" y="272" text-anchor="middle">3</text>
  <text class="t2" x="205" y="302" text-anchor="middle">2</text>
  <circle class="w1" cx="130" cy="150" r="17"/>
  <text x="130" y="155" text-anchor="middle">9</text>
  <rect class="w1" x="234" y="250" width="58" height="34"/>
  <text x="263" y="272" text-anchor="middle">9</text>
  <text class="t2" x="263" y="302" text-anchor="middle">3</text>
  <circle class="hot" cx="290" cy="150" r="17"/>
  <text x="290" y="155" text-anchor="middle">6</text>
  <rect class="hot" x="292" y="250" width="58" height="34"/>
  <text x="321" y="272" text-anchor="middle">6</text>
  <text class="t2" x="321" y="302" text-anchor="middle">4</text>
  <circle class="w1" cx="420" cy="150" r="17"/>
  <text x="420" y="155" text-anchor="middle">8</text>
  <rect class="w1" x="350" y="250" width="58" height="34"/>
  <text x="379" y="272" text-anchor="middle">8</text>
  <text class="t2" x="379" y="302" text-anchor="middle">5</text>
  <circle class="w1" cx="560" cy="150" r="17"/>
  <text x="560" y="155" text-anchor="middle">4</text>
  <rect class="w1" x="408" y="250" width="58" height="34"/>
  <text x="437" y="272" text-anchor="middle">4</text>
  <text class="t2" x="437" y="302" text-anchor="middle">6</text>
  <circle class="w1" cx="90" cy="205" r="17"/>
  <text x="90" y="210" text-anchor="middle">12</text>
  <rect class="w1" x="466" y="250" width="58" height="34"/>
  <text x="495" y="272" text-anchor="middle">12</text>
  <text class="t2" x="495" y="302" text-anchor="middle">7</text>
  <circle class="w1" cx="170" cy="205" r="17"/>
  <text x="170" y="210" text-anchor="middle">10</text>
  <rect class="w1" x="524" y="250" width="58" height="34"/>
  <text x="553" y="272" text-anchor="middle">10</text>
  <text class="t2" x="553" y="302" text-anchor="middle">8</text>
  <circle class="hot" cx="250" cy="205" r="17"/>
  <text x="250" y="210" text-anchor="middle">7</text>
  <rect class="hot" x="582" y="250" width="58" height="34"/>
  <text x="611" y="272" text-anchor="middle">7</text>
  <text class="t2" x="611" y="302" text-anchor="middle">9</text>
  <text class="ti" x="20" y="272">a</text>
  <text class="t2" x="20" y="302">index</text>
</svg>
<figcaption>One heap, two views. The child links are arithmetic: item i has children at 2i+1 and 2i+2. The highlighted path (indices 9, 4, 1, 0) is all that an insertion at the end can disturb.</figcaption>
</figure>

- **Insert:** append, then swap upwards while smaller than the parent. $O(\log n)$ at worst; on random data the item climbs only about a level or two.
- **Remove the minimum:** move the last item to the root, then swap it down with its smaller child. $O(\log n)$.
- **Build from $n$ items:** sift down every internal node, last to first. This is $O(n)$, not $O(n \log n)$: half the nodes are leaves and do nothing, a quarter move one level at most, an eighth two, and $n \sum_k k/2^{k+1} = n$.

The largest $k$ of a long stream need only a min-heap of size $k$. Its root is the weakest of the current best, so each newcomer either beats it or is discarded:

```python
import heapq

def top_k(stream, k):
    heap = []
    for x in stream:
        if len(heap) < k:
            heapq.heappush(heap, x)
        elif x > heap[0]:
            heapq.heapreplace(heap, x)   # pop the smallest, push x
    return sorted(heap, reverse=True)

print(top_k([5, 1, 9, 3, 7, 8, 2], 3))   # [9, 8, 7]
```

That uses $O(k)$ memory and $O(n \log k)$ time at worst. A heap does not support searching, and lowering the priority of an item buried inside it requires knowing its position. The usual workaround is *lazy deletion*: push a second entry and skip the outdated one when it surfaces.

A heap with four children per node is shallower and often faster in practice, because four siblings can share a cache line. Fibonacci heaps have better amortised bounds for lowering priorities, and constants large enough that they are rarely used.

## Tries

A **trie** stores strings by their characters: each edge is a letter, and a key is a path from the root.

<figure class="fig fig--small">
<svg viewBox="0 0 700 288" role="img" aria-label="A trie holding seven words that share prefixes">
  <path class="edge" d="M350 34L210 90"/>
  <path class="edge" d="M350 34L500 90"/>
  <path class="edge" d="M210 90L210 146"/>
  <path class="edge" d="M500 90L500 146"/>
  <path class="edge" d="M210 146L130 202"/>
  <path class="edge" d="M210 146L290 202"/>
  <path class="edge" d="M500 146L440 202"/>
  <path class="edge" d="M500 146L570 202"/>
  <path class="edge" d="M130 202L70 258"/>
  <path class="edge" d="M130 202L190 258"/>
  <circle class="box" cx="350" cy="34" r="15"/>
  <circle class="box" cx="210" cy="90" r="15"/>
  <text class="tm" x="210" y="95" text-anchor="middle">c</text>
  <circle class="box" cx="500" cy="90" r="15"/>
  <text class="tm" x="500" y="95" text-anchor="middle">d</text>
  <circle class="box" cx="210" cy="146" r="15"/>
  <text class="tm" x="210" y="151" text-anchor="middle">a</text>
  <circle class="hot" cx="500" cy="146" r="15"/>
  <text class="tm" x="500" y="151" text-anchor="middle">o</text>
  <text class="t2" x="521" y="151">do</text>
  <circle class="hot" cx="130" cy="202" r="15"/>
  <text class="tm" x="130" y="207" text-anchor="middle">r</text>
  <text class="t2" x="151" y="207">car</text>
  <circle class="hot" cx="290" cy="202" r="15"/>
  <text class="tm" x="290" y="207" text-anchor="middle">t</text>
  <text class="t2" x="311" y="207">cat</text>
  <circle class="hot" cx="440" cy="202" r="15"/>
  <text class="tm" x="440" y="207" text-anchor="middle">g</text>
  <text class="t2" x="461" y="207">dog</text>
  <circle class="hot" cx="570" cy="202" r="15"/>
  <text class="tm" x="570" y="207" text-anchor="middle">t</text>
  <text class="t2" x="591" y="207">dot</text>
  <circle class="hot" cx="70" cy="258" r="15"/>
  <text class="tm" x="70" y="263" text-anchor="middle">d</text>
  <text class="t2" x="91" y="263">card</text>
  <circle class="hot" cx="190" cy="258" r="15"/>
  <text class="tm" x="190" y="263" text-anchor="middle">e</text>
  <text class="t2" x="211" y="263">care</text>
</svg>
<figcaption>A trie of <em>do, car, card, care, cat, dog, dot</em>. Highlighted nodes end a word. Everything under a node shares its prefix, so listing completions of “car” means walking one subtree.</figcaption>
</figure>

A lookup costs $O(L)$ whatever the number of keys, and prefix questions are natural: completion, longest matching prefix (how [routers choose a route](../technology/networking/routing.html)), sorted listing. The price is memory, since a node with 256 child pointers takes 2 KB on a 64-bit machine. Practical variants merge chains of single children (radix trees) and adapt the node size to the number of children (adaptive radix trees).

## Common mistakes

- **Searching a list inside a loop.** `if x in seen` with `seen` a list is quadratic overall. Make it a set.
- **Optimising the wrong operation.** A structure with $O(1)$ insertion that is scanned a thousand times per insertion is the wrong choice.
- **Using a tree where order is never used.** Compare the last two curves in the lookup chart.
- **Ignoring overhead per item.** In a language with boxed objects, a map from integer to integer can take many times the 8 or 16 bytes of its contents. Arrays of primitives, or two parallel arrays, often shrink it enough to fit in cache.
- **Sharing without synchronisation.** A hash table that resizes while another thread reads it can return nonsense. See [concurrency](../languages/concurrency.html).

## See also

- [Algorithms overview](./): growth rates, amortised analysis and the memory hierarchy.
- [Graphs and search](graphs-and-search.html): heaps, queues and union-find at work.
- [Probabilistic data structures](probabilistic-structures.html): Bloom filters, sketches and skip lists.
- [Indexing and queries](../technology/database-design/indexing-and-queries.html): choosing among hash, tree and other indexes in a database.
