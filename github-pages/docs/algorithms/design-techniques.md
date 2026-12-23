---
layout: docs
title: "Algorithms: Algorithm Design Techniques"
description: "Divide and conquer, greedy choice, dynamic programming, backtracking, randomisation and reductions, each through one worked problem and the argument that proves it."
permalink: /docs/algorithms/design-techniques.html
---

Most algorithms you will write are instances of a handful of strategies. This page works one problem through each, and concentrates on two questions that decide whether a technique applies: what structure must the problem have, and what argument shows that the result is correct?

| Technique | Structure it needs | Proof to look for | Worked here |
|---|---|---|---|
| Divide and conquer | Independent subproblems of the same kind, cheap to combine | Induction, plus a recurrence for the cost | Karatsuba multiplication |
| Greedy | A locally best choice that is always safe | Exchange argument | Interval scheduling |
| Dynamic programming | Subproblems that overlap, and optimal answers built from optimal sub-answers | Case analysis on the last decision | Edit distance |
| Backtracking | Partial solutions that can be rejected early | Pruning never discards a solution | N queens |
| Randomisation | Most choices are good, but an adversary could find the bad ones | Expectation, or error amplification | Quicksort, checking a matrix product |
| Reduction | The problem is another one in disguise | Yes-instances map to yes-instances, both ways | 3-SAT to independent set |

A practical order of attack: write the brute force first, to pin down the problem and to have something to test against. Look for a reduction to a problem with a library solution. Then ask whether subproblems repeat (dynamic programming) or are independent (divide and conquer), and try a greedy rule only alongside an attempt to break it.

## Divide and conquer

Split the input, solve the parts recursively, combine. The gain comes from the recurrence, so the design work lies in reducing the number of subproblems or the cost of combining them.

### Worked problem: multiplying large integers

Schoolbook multiplication of two $n$-digit numbers takes $\Theta(n^2)$ digit products. Split each number in half, with $B$ a power of the base:

$$x = aB + b, \qquad y = cB + d, \qquad xy = ac\,B^2 + (ad + bc)\,B + bd.$$

That is four half-size products, and $T(n) = 4T(n/2) + \Theta(n)$ is still $\Theta(n^2)$: splitting alone gains nothing. Karatsuba's observation (1960) was that the middle term needs only one new product, because the other two are already known:

$$ad + bc = (a+b)(c+d) - ac - bd.$$

For $1234 \times 5678$ with $B = 100$: $ac = 12 \cdot 56 = 672$, $bd = 34 \cdot 78 = 2652$, and $(12+34)(56+78) = 46 \cdot 134 = 6164$. The middle term is $6164 - 672 - 2652 = 2840$, and

$$6{,}720{,}000 + 284{,}000 + 2{,}652 = 7{,}006{,}652.$$

Three products instead of four gives $T(n) = 3T(n/2) + \Theta(n) = \Theta(n^{\log_2 3}) \approx \Theta(n^{1.585})$. Ten levels of recursion need $3^{10} = 59{,}049$ leaf products instead of $4^{10} = 1{,}048{,}576$.

```python
def karatsuba(x, y):
    if x < 2**64 or y < 2**64:          # small enough: use the machine's product
        return x * y
    h = max(x.bit_length(), y.bit_length()) // 2
    mask = (1 << h) - 1
    a, b = x >> h, x & mask
    c, d = y >> h, y & mask
    ac, bd = karatsuba(a, c), karatsuba(b, d)
    mid = karatsuba(a + b, c + d) - ac - bd
    return (ac << 2 * h) + (mid << h) + bd
```

The base case matters in practice. Additions and bookkeeping make Karatsuba slower on small inputs, so real libraries switch over at a measured threshold: CPython's integers use it only above 70 internal digits of 30 bits, about 2,100 bits. Splitting into more pieces (Toom-Cook) and evaluating at roots of unity (the [fast Fourier transform](../math/fourier-and-signals.html)) push the exponent towards 1. Harvey and van der Hoeven (2021) reached $O(n \log n)$, though only at sizes of no practical use.

### Reading a recurrence

For $T(n) = a\,T(n/b) + \Theta(n^c)$, level $j$ of the recursion tree holds $a^j$ subproblems of size $n/b^j$, so its work is

$$a^j \left(\frac{n}{b^j}\right)^{c} = n^c \left(\frac{a}{b^c}\right)^{j}.$$

This is a geometric series, and the **master theorem** is the statement of which end of it dominates.

<figure class="fig">
<svg viewBox="0 0 720 232" role="img" aria-label="Bars showing work per recursion level for three recurrences">
<text class="th" x="124" y="18" text-anchor="middle">Quickselect, a = 1, b = 2</text>
<text class="t2" x="124" y="37" text-anchor="middle">n + n/2 + n/4 + …</text>
<rect class="w1" x="29" y="50" width="190" height="19" rx="2"/>
<rect class="w1" x="76.5" y="75" width="95" height="19" rx="2"/>
<rect class="w1" x="100.2" y="100" width="47.5" height="19" rx="2"/>
<rect class="w1" x="112.1" y="125" width="23.8" height="19" rx="2"/>
<rect class="w1" x="118.1" y="150" width="11.9" height="19" rx="2"/>
<rect class="w1" x="121" y="175" width="5.9" height="19" rx="2"/>
<text class="t2" x="124" y="222" text-anchor="middle">total Θ(n): the root dominates</text>
<text class="th" x="360" y="18" text-anchor="middle">Merge sort, a = 2, b = 2</text>
<text class="t2" x="360" y="37" text-anchor="middle">n at each of log n levels</text>
<rect class="w2" x="305" y="50" width="110" height="19" rx="2"/>
<rect class="w2" x="305" y="75" width="110" height="19" rx="2"/>
<rect class="w2" x="305" y="100" width="110" height="19" rx="2"/>
<rect class="w2" x="305" y="125" width="110" height="19" rx="2"/>
<rect class="w2" x="305" y="150" width="110" height="19" rx="2"/>
<rect class="w2" x="305" y="175" width="110" height="19" rx="2"/>
<text class="t2" x="360" y="222" text-anchor="middle">total Θ(n log n): every level counts</text>
<text class="th" x="596" y="18" text-anchor="middle">Karatsuba, a = 3, b = 2</text>
<text class="t2" x="596" y="37" text-anchor="middle">n · (3/2)ʲ at level j</text>
<rect class="w3" x="582" y="50" width="28" height="19" rx="2"/>
<rect class="w3" x="575" y="75" width="42" height="19" rx="2"/>
<rect class="w3" x="564.5" y="100" width="63" height="19" rx="2"/>
<rect class="w3" x="548.8" y="125" width="94.5" height="19" rx="2"/>
<rect class="w3" x="525.1" y="150" width="141.8" height="19" rx="2"/>
<rect class="w3" x="489.7" y="175" width="212.6" height="19" rx="2"/>
<text class="t2" x="596" y="222" text-anchor="middle">total Θ(n<tspan dy="-5">1.585</tspan><tspan dy="5">)</tspan>: the leaves dominate</text>
</svg>
<figcaption>Work per level of the recursion tree, drawn to scale within each panel (levels 0 to 5, linear work outside the recursive calls). Whether the bars shrink, stay level or grow is all the master theorem asks.</figcaption>
</figure>

- $a < b^c$: the root dominates, and $T(n) = \Theta(n^c)$.
- $a = b^c$: all $\log_b n$ levels cost the same, and $T(n) = \Theta(n^c \log n)$.
- $a > b^c$: the leaves dominate, and $T(n) = \Theta(n^{\log_b a})$.

The picture also says where to optimise. In a leaf-heavy recursion, remove a subproblem or tune the base case; in a root-heavy one, only the combine step matters.

### Getting more out of the combine step

A combine step that already runs can often answer another question at no extra asymptotic cost. An **inversion** is a pair that is out of order, and a list of $n$ items can have $n(n-1)/2$ of them. Merge sort counts them all in $O(n \log n)$: when the merge takes an element from the right half, every element still waiting in the left half is larger, and each forms one inversion.

```python
def sort_and_count(a):
    if len(a) <= 1:
        return a, 0
    m = len(a) // 2
    left, x = sort_and_count(a[:m])
    right, y = sort_and_count(a[m:])
    merged, i, inv = [], 0, x + y
    for r in right:
        while i < len(left) and left[i] <= r:
            merged.append(left[i])
            i += 1
        inv += len(left) - i            # everything left over exceeds r
        merged.append(r)
    return merged + left[i:], inv

assert sort_and_count([2, 4, 1, 3, 5]) == ([1, 2, 3, 4, 5], 3)
```

## Greedy algorithms

A greedy algorithm commits to the choice that looks best now and never reconsiders. The code is short and fast. The difficulty is that several rules usually look reasonable and most of them are wrong.

### Worked problem: interval scheduling

Given intervals $[s_i, f_i)$ that all want the same room, accept as many non-overlapping ones as possible. The correct rule is to take the interval that **finishes first**, discard everything that clashes, and repeat.

```python
def max_intervals(intervals):
    chosen, free_at = [], float("-inf")
    for start, finish in sorted(intervals, key=lambda iv: iv[1]):
        if start >= free_at:
            chosen.append((start, finish))
            free_at = finish
    return chosen
```

**Exchange argument.** Let $g_1$ be the greedy first choice and take any optimal schedule $o_1, o_2, \dots, o_k$ in time order. By the greedy rule $f(g_1) \le f(o_1) \le s(o_2)$, so replacing $o_1$ by $g_1$ creates no clash, and the schedule still has $k$ intervals. So some optimal schedule starts with $g_1$. What remains is the same problem on the intervals that start after $f(g_1)$, and induction finishes the proof.

<figure class="fig">
<svg viewBox="0 0 720 212" role="img" aria-label="Exchange argument for interval scheduling, and two greedy rules that fail">
<text class="th" x="8" y="18">Exchange argument</text>
<text class="th" x="400" y="18">Rules that fail</text>
<text class="t2" x="8" y="52">optimal</text>
<rect class="w2" x="85" y="37" width="100" height="22" rx="3"/><text class="t2" x="135" y="53" text-anchor="middle">o₁</text>
<rect class="w2" x="200" y="37" width="65" height="22" rx="3"/><text class="t2" x="232.5" y="53" text-anchor="middle">o₂</text>
<rect class="w2" x="280" y="37" width="70" height="22" rx="3"/><text class="t2" x="315" y="53" text-anchor="middle">o₃</text>
<text class="t2" x="8" y="96">greedy</text>
<rect class="w1" x="75" y="81" width="70" height="22" rx="3"/><text class="t2" x="110" y="97" text-anchor="middle">g₁</text>
<rect class="w1" x="157" y="81" width="78" height="22" rx="3"/><text class="t2" x="196" y="97" text-anchor="middle">g₂</text>
<rect class="w1" x="245" y="81" width="70" height="22" rx="3"/><text class="t2" x="280" y="97" text-anchor="middle">g₃</text>
<text class="t2" x="8" y="140">swapped</text>
<rect class="w1" x="75" y="125" width="70" height="22" rx="3"/><text class="t2" x="110" y="141" text-anchor="middle">g₁</text>
<rect class="w2" x="200" y="125" width="65" height="22" rx="3"/><text class="t2" x="232.5" y="141" text-anchor="middle">o₂</text>
<rect class="w2" x="280" y="125" width="70" height="22" rx="3"/><text class="t2" x="315" y="141" text-anchor="middle">o₃</text>
<path class="edge dash" d="M145 74V154"/>
<path class="edge dash" d="M185 30V154"/>
<text class="t2" x="8" y="182">g₁ finishes no later than o₁, so putting it in</text>
<text class="t2" x="8" y="200">o₁’s place cannot collide with o₂. Same count.</text>
<text class="t2" x="400" y="44">earliest start: picks 1, optimum 3</text>
<rect class="hot" x="405" y="52" width="290" height="22" rx="3"/>
<rect class="w2" x="425" y="78" width="70" height="22" rx="3"/>
<rect class="w2" x="510" y="78" width="75" height="22" rx="3"/>
<rect class="w2" x="600" y="78" width="75" height="22" rx="3"/>
<text class="t2" x="400" y="134">shortest first: picks 1, optimum 2</text>
<rect class="hot" x="523" y="142" width="54" height="22" rx="3"/>
<rect class="w2" x="415" y="168" width="125" height="22" rx="3"/>
<rect class="w2" x="560" y="168" width="125" height="22" rx="3"/>
</svg>
<figcaption>Left: the first choice of an optimal schedule can be replaced by the greedy one at no cost; repeating this turns the optimum into the greedy schedule. Right: plausible rules where no such swap exists. The highlighted interval is chosen first and blocks the rest.</figcaption>
</figure>

The template transfers directly: take an optimal solution that differs from yours, find the first difference, swap in your choice, and show that the result is still feasible and no worse. The same argument proves:

- **Huffman coding**: the two rarest symbols can be moved to the deepest sibling leaves without lengthening the code (see [Information & Coding Theory](../advanced/information-coding-theory/)).
- **Minimum spanning trees**: the lightest edge across any cut can replace whichever crossing edge the tree uses (see [Graphs & Search](graphs-and-search.html)).
- **Minimising maximum lateness**: if two adjacent jobs are out of deadline order, swapping them never makes the worst lateness larger.

### When greedy fails

Give each interval a weight and ask for the largest total. The exchange breaks at once, because $g_1$ may be worth less than $o_1$. One meeting worth 10 that overlaps two worth 1 each defeats the earliest-finish rule. The decision now depends on the value of what each choice leaves available, and that is the question dynamic programming answers.

Coin change shows how fragile a greedy rule can be. Taking the largest coin first is optimal for denominations 1, 5, 10, 25. For 1, 3, 4 it pays 6 as $4+1+1$ when $3+3$ is better.

> **Test a greedy rule before trusting it.** Compare it with brute force on thousands of random tiny inputs. A wrong rule usually fails within seconds, and the failing case shows you why.
{: .tip }

A greedy rule that is not optimal may still be provably close. That is the subject of [Approximation Algorithms](../advanced/approximation-algorithms/).

## Dynamic programming

Dynamic programming is recursion in which the same subproblem is never solved twice. It needs **optimal substructure** (an optimal answer contains optimal answers to subproblems) and **overlapping subproblems** (there are few distinct ones, reached by many routes).

The bridge from greedy is the weighted version of the interval problem. Sort by finish time and let $V(j)$ be the best value using only the first $j$ intervals. Interval $j$ is either skipped or taken, and if it is taken, the next candidate is $p(j)$, the last interval that finishes by the time $j$ starts:

$$V(j) = \max\bigl(V(j-1),\; w_j + V(p(j))\bigr), \qquad V(0) = 0.$$

Rather than guess which case is right, evaluate both. There are only $n + 1$ states, so this costs $O(n)$ after sorting and binary-searching for the $p(j)$.

### Worked problem: edit distance

How many single-character insertions, deletions and substitutions turn one string into another? This **Levenshtein distance** drives spelling correction and fuzzy search, and with other costs it becomes biological sequence alignment.

Write the two strings above one another with gaps, and look at the **last column** of the best alignment. There are three possibilities: the last characters are paired, the last character of $a$ is deleted, or the last character of $b$ is inserted. Whatever precedes that column must itself be an optimal alignment of the shorter prefixes, or we could substitute a better one. With $D(i,j)$ the distance between the first $i$ characters of $a$ and the first $j$ of $b$:

$$D(i,j) = \min \begin{cases} D(i-1,\,j-1) + [a_i \ne b_j] & \text{keep or substitute} \\ D(i-1,\,j) + 1 & \text{delete } a_i \\ D(i,\,j-1) + 1 & \text{insert } b_j \end{cases}$$

with $D(i,0) = i$ and $D(0,j) = j$. Each cell depends only on its left, upper and upper-left neighbours, so any order that respects those three arrows works.

{% include lab.html id="edit-distance" title="Edit distance table and traceback" caption="Type two words. Press Play or Step to fill the table, then hover over or tap any cell to see which of its three neighbours it came from and the alignment for those two prefixes. Compare the number of cells with the number of calls the same recursion makes when it does not store results." %}

For *kitten* and *sitting* the answer is 3: substitute k by s, substitute e by i, insert g. The table has 56 cells. The same recursion without a table makes 29,737 calls, and for two 20-letter words it makes about $3.9 \times 10^{14}$ calls against 441 cells.

```python
def edit_script(a, b):
    m, n = len(a), len(b)
    D = [[i + j if i == 0 or j == 0 else 0 for j in range(n + 1)]
         for i in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            D[i][j] = min(D[i-1][j-1] + (a[i-1] != b[j-1]),
                          D[i-1][j] + 1,
                          D[i][j-1] + 1)
    ops, i, j = [], m, n                        # walk back along the choices
    while i or j:
        if i and j and D[i][j] == D[i-1][j-1] + (a[i-1] != b[j-1]):
            if a[i-1] != b[j-1]:
                ops.append(f"substitute {a[i-1]} by {b[j-1]}")
            i, j = i - 1, j - 1
        elif i and D[i][j] == D[i-1][j] + 1:
            ops.append(f"delete {a[i-1]}")
            i -= 1
        else:
            ops.append(f"insert {b[j-1]}")
            j -= 1
    return D[m][n], ops[::-1]
```

**Cost.** Time and space are $\Theta(mn)$. If only the distance is needed, two rows are enough. Hirschberg's algorithm recovers the full alignment in linear space at about twice the time, by finding where the optimal path crosses the middle row and recursing on both sides: divide and conquer applied to a dynamic program. If the distance is known to be at most $k$, only a diagonal band of width $2k+1$ can matter, which costs $O(kn)$.

**Limits.** Under the strong exponential time hypothesis no exact algorithm runs in $O(n^{2-\delta})$ for any constant $\delta > 0$ (Backurs and Indyk, 2015), so large improvements must come from approximation or from small distances. See [fine-grained complexity](../advanced/complexity-theory/).

### Designing the state

The state is what the future needs to know about the past. Too little and the recurrence is wrong; too much and the table is too big. A reliable procedure:

1. Describe a solution as a sequence of decisions, and look at the last one.
2. Ask what must be known for the remaining problem to be self-contained. That is the state.
3. Write the recurrence as a minimum, maximum or sum over the last decision, with base cases.
4. Count states times work per state. This is the running time, before any code is written.
5. Choose memoised recursion (simpler, visits only reachable states) or a table (no recursion limit, allows rows to be discarded).

| Problem | State | Last decision | Time |
|---|---|---|---|
| Weighted intervals | first $j$ by finish time | take or skip $j$ | $O(n \log n)$ |
| Longest common subsequence | prefixes $i, j$ | match, or drop one end | $O(mn)$ |
| 0/1 knapsack, capacity $W$ | first $i$ items, capacity left | take or skip $i$ | $O(nW)$ |
| Matrix chain order | subchain $i..j$ | where the outermost product splits | $O(n^3)$ |
| Longest increasing subsequence | subsequence ending at $i$ | the element before $i$ | $O(n^2)$, or $O(n \log n)$ with binary search |
| Travelling salesman (Held-Karp) | set visited, current city | the city before | $O(2^n n^2)$ |

The knapsack bound is **pseudo-polynomial**. It is polynomial in the number $W$ but exponential in the number of bits needed to write $W$, which is how it coexists with the problem being NP-hard.

> **The common failure is a state that forgets something.** Longest *simple* path looks like shortest path with the sign flipped, but the best path from $u$ to $v$ and the best from $v$ to $w$ may share vertices. The subproblems interact, optimal substructure fails, and repairing it means carrying the set of visited vertices in the state.
{: .warning }

## Backtracking

When nothing better is available, search. Backtracking builds a solution one decision at a time and abandons a partial solution as soon as it cannot be completed. The worst case stays exponential, so everything depends on how early branches are cut.

### Worked problem: N queens

Place $n$ queens on an $n \times n$ board with no two sharing a row, column or diagonal. Two decisions do most of the work. Placing exactly one queen per row removes the row constraint by construction. Checking each queen as it is placed, rather than checking complete boards, cuts whole subtrees.

<figure class="fig">
<svg viewBox="0 0 580 272" role="img" aria-label="Backtracking search tree for the four queens problem">
<path class="edge" d="M240 30L84 86"/>
<path class="sa" d="M240 30L201 86"/>
<path class="sa" d="M240 30L279 86"/>
<path class="edge" d="M240 30L396 86"/>
<path class="edge" d="M84 86L45 142"/>
<path class="edge" d="M84 86L123 142"/>
<path class="edge" d="M123 142L123 198"/>
<path class="sa" d="M201 86L201 142"/>
<path class="sa" d="M201 142L201 198"/>
<path class="sa" d="M201 198L201 254"/>
<path class="sa" d="M279 86L279 142"/>
<path class="sa" d="M279 142L279 198"/>
<path class="sa" d="M279 198L279 254"/>
<path class="edge" d="M396 86L357 142"/>
<path class="edge" d="M396 86L435 142"/>
<path class="edge" d="M357 142L357 198"/>
<circle class="hot" cx="240" cy="30" r="14"/>
<text class="th" x="240" y="35" text-anchor="middle">·</text>
<circle class="box" cx="84" cy="86" r="14"/>
<text x="84" y="91" text-anchor="middle">1</text>
<circle class="box" cx="45" cy="142" r="14"/>
<text x="45" y="147" text-anchor="middle">3</text>
<text class="t2" x="45" y="172" text-anchor="middle">dead end</text>
<circle class="box" cx="123" cy="142" r="14"/>
<text x="123" y="147" text-anchor="middle">4</text>
<circle class="box" cx="123" cy="198" r="14"/>
<text x="123" y="203" text-anchor="middle">2</text>
<text class="t2" x="123" y="228" text-anchor="middle">dead end</text>
<circle class="hot" cx="201" cy="86" r="14"/>
<text class="th" x="201" y="91" text-anchor="middle">2</text>
<circle class="hot" cx="201" cy="142" r="14"/>
<text class="th" x="201" y="147" text-anchor="middle">4</text>
<circle class="hot" cx="201" cy="198" r="14"/>
<text class="th" x="201" y="203" text-anchor="middle">1</text>
<circle class="hot" cx="201" cy="254" r="14"/>
<text class="th" x="201" y="259" text-anchor="middle">3</text>
<circle class="hot" cx="279" cy="86" r="14"/>
<text class="th" x="279" y="91" text-anchor="middle">3</text>
<circle class="hot" cx="279" cy="142" r="14"/>
<text class="th" x="279" y="147" text-anchor="middle">1</text>
<circle class="hot" cx="279" cy="198" r="14"/>
<text class="th" x="279" y="203" text-anchor="middle">4</text>
<circle class="hot" cx="279" cy="254" r="14"/>
<text class="th" x="279" y="259" text-anchor="middle">2</text>
<circle class="box" cx="396" cy="86" r="14"/>
<text x="396" y="91" text-anchor="middle">4</text>
<circle class="box" cx="357" cy="142" r="14"/>
<text x="357" y="147" text-anchor="middle">1</text>
<circle class="box" cx="357" cy="198" r="14"/>
<text x="357" y="203" text-anchor="middle">3</text>
<text class="t2" x="357" y="228" text-anchor="middle">dead end</text>
<circle class="box" cx="435" cy="142" r="14"/>
<text x="435" y="147" text-anchor="middle">2</text>
<text class="t2" x="435" y="172" text-anchor="middle">dead end</text>
<text class="t2" x="480" y="34">empty board</text>
<text class="t2" x="480" y="90">row 1 placed</text>
<text class="t2" x="480" y="146">row 2</text>
<text class="t2" x="480" y="202">row 3</text>
<text class="t2" x="480" y="258">row 4</text>
</svg>
<figcaption>The complete backtracking tree for 4 queens: 17 nodes, against 4⁴ = 256 full assignments. Each circle gives the column of the queen placed in that row. A branch stops as soon as no column in the next row is safe. The highlighted paths are the two solutions, 2-4-1-3 and its mirror image 3-1-4-2.</figcaption>
</figure>

For 8 queens the effect of each idea can be counted:

| Search | Candidates |
|---|---|
| Any 8 of 64 squares | 4,426,165,368 |
| One queen per row | 16,777,216 |
| One per row and column (permutations) | 40,320 |
| Backtracking, partial boards visited | 2,057 |

The last row includes the empty board and all 92 solutions. Bit masks make the safety test a single operation:

```python
def count_queens(n):
    full = (1 << n) - 1
    def place(cols, diag, anti):        # squares attacked in the current row
        if cols == full:
            return 1
        total, free = 0, full & ~(cols | diag | anti)
        while free:
            q = free & -free            # lowest free square
            free ^= q
            total += place(cols | q, (diag | q) << 1, (anti | q) >> 1)
        return total
    return place(0, 0, 0)

assert count_queens(8) == 92
```

### Cutting more branches

- **Order decisions by constraint.** Branch on the variable with the fewest legal values left. Failures then happen near the root, where they save most.
- **Propagate.** After each decision, delete values that have become impossible elsewhere. This often solves easy Sudoku puzzles with no search at all.
- **Break symmetry.** Fix one representative of each class of equivalent solutions. For $n$ queens, searching half the first row and doubling almost halves the work.
- **Bound.** For optimisation, compute an optimistic bound on what a branch could still achieve, often from a [linear relaxation](../math/optimization.html), and drop the branch if it cannot beat the best solution found. This is **branch and bound**, the core of integer programming solvers.
- **Learn from failure.** Modern SAT solvers record the combination of decisions that caused each conflict as a new constraint, so the same dead end is never explored again.

Before writing a serious search of your own, try a SAT, constraint or integer programming solver. They implement all of these.

## Randomisation

A deterministic algorithm with a rare bad case is exposed to anyone who can find that case, including users who innocently sort data that is already sorted. Random choices move the uncertainty out of the input and into the algorithm's own coin flips.

- A **Las Vegas** algorithm is always correct; its running time is random.
- A **Monte Carlo** algorithm has a fixed running time; its answer is wrong with a small, bounded probability.

### Las Vegas: quicksort with a random pivot

Quicksort that always picks the first element compares every pair on sorted input. With a random pivot the expected cost is $\Theta(n \log n)$ on *every* input, and the proof avoids recurrences altogether.

Let $z_1 < z_2 < \dots < z_n$ be the keys in sorted order. Two keys $z_i < z_j$ are compared exactly when one of them is the first pivot chosen among $z_i, \dots, z_j$: a pivot strictly between them sends them to different sides, and a pivot outside the range leaves them together. Each of those $j-i+1$ keys is equally likely to be first, so the pair is compared with probability $2/(j-i+1)$. By linearity of expectation,

$$E[\text{comparisons}] = \sum_{i<j} \frac{2}{j-i+1} = 2(n+1)H_n - 4n \approx 1.39\, n \log_2 n,$$

where $H_n = 1 + 1/2 + \dots + 1/n$. No independence is needed, and that is why the method is so widely useful. For $n = 1000$ the formula gives 10,986.

<figure class="fig">
<svg viewBox="0 0 720 262" role="img" aria-label="Histogram of quicksort comparison counts over 20000 random runs">
<rect class="w1" x="84.0333" y="214.471" width="20.2667" height="0.529412" rx="0"/>
<rect class="w1" x="105.7" y="210.294" width="20.2667" height="4.70588" rx="0"/>
<rect class="w1" x="127.367" y="191.412" width="20.2667" height="23.5882" rx="0"/>
<rect class="w1" x="149.033" y="153.118" width="20.2667" height="61.8824" rx="0"/>
<rect class="w1" x="170.7" y="109.235" width="20.2667" height="105.765" rx="0"/>
<rect class="w1" x="192.367" y="67.2941" width="20.2667" height="147.706" rx="0"/>
<rect class="w1" x="214.033" y="45" width="20.2667" height="170" rx="0"/>
<rect class="w1" x="235.7" y="62.4118" width="20.2667" height="152.588" rx="0"/>
<rect class="w1" x="257.367" y="81.7647" width="20.2667" height="133.235" rx="0"/>
<rect class="w1" x="279.033" y="111.706" width="20.2667" height="103.294" rx="0"/>
<rect class="w1" x="300.7" y="135.412" width="20.2667" height="79.5882" rx="0"/>
<rect class="w1" x="322.367" y="152.412" width="20.2667" height="62.5882" rx="0"/>
<rect class="w1" x="344.033" y="169.529" width="20.2667" height="45.4706" rx="0"/>
<rect class="w1" x="365.7" y="185.471" width="20.2667" height="29.5294" rx="0"/>
<rect class="w1" x="387.367" y="195.294" width="20.2667" height="19.7059" rx="0"/>
<rect class="w1" x="409.033" y="201.059" width="20.2667" height="13.9412" rx="0"/>
<rect class="w1" x="430.7" y="206.588" width="20.2667" height="8.41176" rx="0"/>
<rect class="w1" x="452.367" y="209.765" width="20.2667" height="5.23529" rx="0"/>
<rect class="w1" x="474.033" y="211.294" width="20.2667" height="3.70588" rx="0"/>
<rect class="w1" x="495.7" y="213.353" width="20.2667" height="1.64706" rx="0"/>
<rect class="w1" x="517.367" y="213.529" width="20.2667" height="1.47059" rx="0"/>
<rect class="w1" x="539.033" y="214.294" width="20.2667" height="0.705882" rx="0"/>
<rect class="w1" x="560.7" y="214.353" width="20.2667" height="0.647059" rx="0"/>
<rect class="w1" x="582.367" y="214.824" width="20.2667" height="0.176471" rx="0"/>
<rect class="w1" x="604.033" y="214.824" width="20.2667" height="0.176471" rx="0"/>
<rect class="w1" x="625.7" y="214.882" width="20.2667" height="0.117647" rx="0"/>
<rect class="w1" x="647.367" y="214.941" width="20.2667" height="0.0588235" rx="0"/>
<path class="axis" d="M40 215H690"/>
<text class="t2" x="40" y="233" text-anchor="middle">9,000</text>
<text class="t2" x="148.333" y="233" text-anchor="middle">10,000</text>
<text class="t2" x="256.667" y="233" text-anchor="middle">11,000</text>
<text class="t2" x="365" y="233" text-anchor="middle">12,000</text>
<text class="t2" x="473.333" y="233" text-anchor="middle">13,000</text>
<text class="t2" x="581.667" y="233" text-anchor="middle">14,000</text>
<text class="t2" x="690" y="233" text-anchor="middle">15,000</text>
<text class="t2" x="365" y="254" text-anchor="middle">comparisons to sort 1,000 distinct keys</text>
<path class="s2" d="M255.2 30V215"/>
<text x="263.15" y="38">expected value 10,986</text>
<text class="t2" x="690" y="120" text-anchor="end">first-element pivot on sorted input:</text>
<text class="t2" x="690" y="138" text-anchor="end">499,500 every time, about 80 plot</text>
<text class="t2" x="690" y="156" text-anchor="end">widths to the right</text>
<path class="edge" d="M600 172H685" marker-end="url(#dt-a1)"/>
<defs><marker id="dt-a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
</svg>
<figcaption>Randomised quicksort on one fixed input, 20,000 runs with different random pivots (simulated; bins of 200). The slowest run took 14,702 comparisons. The spread belongs to the coin flips, not to the input, so there is no bad input to find.</figcaption>
</figure>

**Quickselect** uses the same partition but recurses into one side only, to find the $k$-th smallest element. A pivot lands in the middle half of the current range with probability $1/2$, which cuts the range to at most $3/4$ of its size, so the expected number of rounds per such cut is at most 2. The total expected cost is at most $2n(1 + 3/4 + (3/4)^2 + \cdots) = 8n$ comparisons, which is linear. The constant is generous: a careful analysis gives about $3.4n$ in the worst case, the median.

```python
import random

def quickselect(a, k):
    """k-th smallest, counting from 0."""
    while True:
        p = random.choice(a)
        lo = [x for x in a if x < p]
        hi = [x for x in a if x > p]
        equal = len(a) - len(lo) - len(hi)
        if k < len(lo):
            a = lo
        elif k < len(lo) + equal:
            return p
        else:
            a, k = hi, k - len(lo) - equal
```

### Monte Carlo: checking a matrix product

Someone claims that $AB = C$ for $n \times n$ matrices. Recomputing the product takes $O(n^3)$ by the usual method. **Freivalds' check** picks a random vector $r$ of zeros and ones and compares $A(Br)$ with $Cr$, which is three matrix-vector products and $O(n^2)$ work.

If the claim is true the check always passes. If it is false, $M = AB - C$ has some entry $M_{ij} \ne 0$. Fix every coordinate of $r$ except $r_j$. The two possible values of $r_j$ give two different values of $(Mr)_i$, so at most one of them is zero, and the check misses the error with probability at most $1/2$. Independent repetitions multiply: after 20 rounds a false claim survives with probability at most $2^{-20}$, below one in a million.

```python
import numpy as np

def product_is_plausible(A, B, C, rounds=20, rng=np.random.default_rng()):
    """Integer matrices; entries must be small enough not to overflow."""
    for _ in range(rounds):
        r = rng.integers(0, 2, C.shape[1])
        if not np.array_equal(A @ (B @ r), C @ r):
            return False                # certain: the product is wrong
    return True                         # wrong with probability <= 2**-rounds
```

The same amplification supports primality testing and polynomial identity testing. It relies on one-sided error; when an algorithm can err in either direction, repeat it and take the majority. Randomisation can also save memory instead of time, which is the subject of [Probabilistic Data Structures](probabilistic-structures.html).

## Reductions

A reduction from $A$ to $B$ turns any instance of $A$ into an instance of $B$ with the same answer. It can be read in two directions:

- **To solve $A$:** if $B$ is easy, so is $A$. Assigning workers to jobs becomes a maximum flow problem by adding a source and a sink and giving every edge capacity 1. No new algorithm is needed.
- **To show that $B$ is hard:** if $A$ is known to be hard, then so is $B$, because a fast algorithm for $B$ would give one for $A$.

> **Direction matters.** To prove your problem hard, reduce a known hard problem *to yours*. Reducing yours to SAT shows only that a SAT solver can handle it, which is useful, but says nothing about hardness.
{: .key }

### Worked problem: independent set is NP-hard

**Independent set** asks whether a graph has $k$ vertices with no edge between any two. Reduce from 3-SAT. For each clause draw a triangle with one vertex per literal, join every pair of contradictory literals ($x$ and $\lnot x$) in different clauses, and set $k$ to the number of clauses.

<figure class="fig">
<svg viewBox="0 0 720 240" role="img" aria-label="Graph built from a three clause formula">
<path class="edge" d="M110 60L60 150"/>
<path class="edge" d="M60 150L160 150"/>
<path class="edge" d="M110 60L160 150"/>
<path class="edge" d="M360 60L310 150"/>
<path class="edge" d="M310 150L410 150"/>
<path class="edge" d="M360 60L410 150"/>
<path class="edge" d="M610 60L560 150"/>
<path class="edge" d="M560 150L660 150"/>
<path class="edge" d="M610 60L660 150"/>
<path class="s2 dash" d="M110 60Q235.0 60.0 360 60"/>
<path class="s2 dash" d="M110 60Q360.0 -15.0 610 60"/>
<path class="s2 dash" d="M160 150Q285.0 212.0 410 150"/>
<path class="s2 dash" d="M160 150Q410.0 280.0 660 150"/>
<path class="s2 dash" d="M60 150Q310.0 255.0 560 150"/>
<path class="s2 dash" d="M310 150Q435.0 195.0 560 150"/>
<circle class="hot" cx="110" cy="60" r="20"/>
<text class="th" x="110" y="65" text-anchor="middle">x₁</text>
<circle class="box" cx="60" cy="150" r="20"/>
<text x="60" y="155" text-anchor="middle">x₂</text>
<circle class="box" cx="160" cy="150" r="20"/>
<text x="160" y="155" text-anchor="middle">¬x₃</text>
<circle class="box" cx="360" cy="60" r="20"/>
<text x="360" y="65" text-anchor="middle">¬x₁</text>
<circle class="hot" cx="310" cy="150" r="20"/>
<text class="th" x="310" y="155" text-anchor="middle">x₂</text>
<circle class="box" cx="410" cy="150" r="20"/>
<text x="410" y="155" text-anchor="middle">x₃</text>
<circle class="box" cx="610" cy="60" r="20"/>
<text x="610" y="65" text-anchor="middle">¬x₁</text>
<circle class="box" cx="560" cy="150" r="20"/>
<text x="560" y="155" text-anchor="middle">¬x₂</text>
<circle class="hot" cx="660" cy="150" r="20"/>
<text class="th" x="660" y="155" text-anchor="middle">x₃</text>
<text class="t2" x="110" y="120" text-anchor="middle">clause 1</text>
<text class="t2" x="360" y="120" text-anchor="middle">clause 2</text>
<text class="t2" x="610" y="120" text-anchor="middle">clause 3</text>
</svg>
<figcaption>The formula (x₁ ∨ x₂ ∨ ¬x₃) ∧ (¬x₁ ∨ x₂ ∨ x₃) ∧ (¬x₁ ∨ ¬x₂ ∨ x₃) as a graph. Solid edges allow one vertex per clause; dashed edges join contradictory literals. The highlighted independent set of size 3 reads off as x₁ = x₂ = x₃ = true.</figcaption>
</figure>

- *Satisfiable implies independent set.* Pick one true literal from each clause. No two share a triangle, and two true literals cannot contradict each other, so the $k$ chosen vertices are independent.
- *Independent set implies satisfiable.* A set of size $k$ has exactly one vertex in each triangle, because two in the same one would be adjacent. Make the chosen literals true. The dashed edges guarantee that this is consistent, and every clause contains a true literal.

The graph has $3k$ vertices and is built in polynomial time, so a polynomial algorithm for independent set would solve 3-SAT. Both directions of the proof are needed; forgetting the second is the usual mistake.

### Lower bounds by reduction

The idea works for problems that are not NP-hard too. Suppose you could compute a planar convex hull faster than $n \log n$ in the algebraic decision tree model. Map numbers $x_1, \dots, x_n$ to points $(x_i, x_i^2)$ on a parabola. Every point is on the hull, and walking round the hull visits them in sorted order. Sorting would then beat its own $\Omega(n \log n)$ lower bound. The reduction costs $O(n)$, so the hull problem inherits the bound.

Once a problem is known to be hard, the useful questions change. Are the instances small enough for backtracking? Is a parameter small enough for a pseudo-polynomial dynamic program? Will an [approximation](../advanced/approximation-algorithms/) do? Can a solver handle the cases that actually occur?

## See also

- [Graphs & Search](graphs-and-search.html): greedy choice and dynamic programming applied to paths and trees.
- [Probabilistic Data Structures](probabilistic-structures.html): randomisation used to save memory.
- [Computational Complexity](../advanced/complexity-theory/): NP-completeness and fine-grained lower bounds in full.
- [Approximation Algorithms](../advanced/approximation-algorithms/): guarantees for problems with no efficient exact algorithm.
- [Algorithmic Optimization](../optimization/algorithmic-optimization.html): applying these ideas to a slow program.
