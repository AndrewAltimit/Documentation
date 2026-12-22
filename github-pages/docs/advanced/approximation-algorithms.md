---
layout: docs
title: "Approximation Algorithms & Hardness"
description: "Fast algorithms with provable guarantees for problems too hard to solve exactly, and the theory that shows when no better guarantee is possible."
permalink: /docs/advanced/approximation-algorithms/
---

Finding the shortest delivery route is NP-hard. Finding one at most 50% longer than the shortest takes a page of code, and the 50% is a theorem about every possible map, not an average over test cases.

An **approximation algorithm** runs in polynomial time and returns a feasible solution whose cost is provably within a fixed factor of optimal on *every* instance. The complementary theory, **hardness of approximation**, proves that for many problems no polynomial-time algorithm can beat a specific factor unless P = NP. For a growing list of problems the two meet exactly.

<figure class="fig">
<svg viewBox="0 0 720 352" role="img" aria-label="For nine problems, the range of approximation ratios that is NP-hard, the range that is achieved, and the unknown gap between">
<path class="grid" d="M230 40L230 310"/>
<text class="t2" x="230" y="330" text-anchor="middle">1</text>
<path class="grid" d="M327.917 40L327.917 310"/>
<text class="t2" x="327.917" y="330" text-anchor="middle">1.25</text>
<path class="grid" d="M425.833 40L425.833 310"/>
<text class="t2" x="425.833" y="330" text-anchor="middle">1.5</text>
<path class="grid" d="M523.75 40L523.75 310"/>
<text class="t2" x="523.75" y="330" text-anchor="middle">1.75</text>
<path class="grid" d="M621.667 40L621.667 310"/>
<text class="t2" x="621.667" y="330" text-anchor="middle">2</text>
<path class="grid" d="M700 40L700 310"/>
<text x="218" y="60" text-anchor="end">Metric TSP</text>
<rect class="w2" x="230" y="44" width="3.56061" height="22" rx="2"/>
<rect class="box" x="233.561" y="44" width="192.273" height="22" rx="2"/>
<rect class="w3" x="425.833" y="44" width="274.167" height="22" rx="2"/>
<text x="218" y="90" text-anchor="end">Steiner tree</text>
<rect class="w2" x="230" y="74" width="4.12281" height="22" rx="2"/>
<rect class="box" x="234.123" y="74" width="147.176" height="22" rx="2"/>
<rect class="w3" x="381.299" y="74" width="318.701" height="22" rx="2"/>
<text x="218" y="120" text-anchor="end">Uncapacitated facility location</text>
<rect class="w2" x="230" y="104" width="181.342" height="22" rx="2"/>
<rect class="box" x="411.342" y="104" width="9.79167" height="22" rx="2"/>
<rect class="w3" x="421.133" y="104" width="278.867" height="22" rx="2"/>
<text x="218" y="150" text-anchor="end">MAX-CUT (reciprocal)</text>
<rect class="w2" x="230" y="134" width="54.1386" height="22" rx="2"/>
<rect class="w3" x="284.139" y="134" width="415.861" height="22" rx="2"/>
<text x="218" y="180" text-anchor="end">MAX-E3-SAT (reciprocal)</text>
<rect class="w2" x="230" y="164" width="55.9524" height="22" rx="2"/>
<rect class="w3" x="285.952" y="164" width="414.048" height="22" rx="2"/>
<text x="218" y="210" text-anchor="end">Bin packing (absolute)</text>
<rect class="w2" x="230" y="194" width="195.833" height="22" rx="2"/>
<rect class="w3" x="425.833" y="194" width="274.167" height="22" rx="2"/>
<text x="218" y="240" text-anchor="end">Metric k-median</text>
<rect class="w2" x="230" y="224" width="288.172" height="22" rx="2"/>
<rect class="w3" x="518.172" y="224" width="181.828" height="22" rx="2"/>
<text x="218" y="270" text-anchor="end">Vertex cover</text>
<rect class="w2" x="230" y="254" width="391.667" height="22" rx="2"/>
<rect class="w3" x="621.667" y="254" width="78.3333" height="22" rx="2"/>
<text x="218" y="300" text-anchor="end">Metric k-center</text>
<rect class="w2" x="230" y="284" width="391.667" height="22" rx="2"/>
<rect class="w3" x="621.667" y="284" width="78.3333" height="22" rx="2"/>
<text class="t2" x="465" y="348" text-anchor="middle">approximation ratio (1 = optimal)</text>
<rect class="w2" x="230" y="12" width="16" height="14" rx="2"/>
<text class="t2" x="252" y="24">NP-hard to reach</text>
<rect class="box" x="390" y="12" width="16" height="14" rx="2"/>
<text class="t2" x="412" y="24">unknown</text>
<rect class="w3" x="490" y="12" width="16" height="14" rx="2"/>
<text class="t2" x="512" y="24">achieved in polynomial time</text>
</svg>
<figcaption>Where the two theories meet, as of December 2026. A bar with no grey is solved: the known algorithm is the best possible. Metric TSP has the widest gap here. The MAX-CUT, vertex cover and <em>k</em>-median thresholds rest on results from autumn 2026 (<a href="#the-unique-games-conjecture">see below</a>).</figcaption>
</figure>

The page assumes NP-completeness and reductions ([Complexity Theory](../complexity-theory/)), linear programming duality ([Optimization](../../math/optimization.html)) and basic probability.

## Approximation Ratios

> **Definition (approximation ratio).** Let $\mathrm{OPT}(I)$ be the optimal objective value of instance $I$. A polynomial-time algorithm $A$ is an **$\alpha$-approximation** if for every instance $I$ it returns a feasible solution with
>
> $$\mathrm{cost}(A(I)) \leq \alpha \cdot \mathrm{OPT}(I) \quad (\text{minimization}, \ \alpha \geq 1), \qquad \mathrm{val}(A(I)) \geq \alpha \cdot \mathrm{OPT}(I) \quad (\text{maximization}, \ \alpha \leq 1).$$
>
> The ratio may be a function of the input size, e.g. $\alpha(n) = \ln n$. For a randomized algorithm, the expected cost is bounded.
{: .key }

This page follows the convention used in most of the literature: minimization ratios are at least 1, maximization ratios at most 1 (the Goemans–Williamson MAX-CUT algorithm is a "0.878-approximation"). Some texts invert maximization ratios so that every $\alpha \geq 1$; the two are reciprocals.

**Proving a ratio without knowing OPT.** The optimum cannot be computed, so every ratio proof compares the algorithm's output to a **computable bound** on OPT: a lower bound for minimization (a matching, an LP optimum, a dual solution, an MST) or an upper bound for maximization (total edge weight, an SDP optimum). Finding a bound that is both computable and close to OPT is the central craft of the field, and each technique below is a different answer to it. The best ratio provable against a given relaxation is limited by its **integrality gap**.

**Other guarantee types.**

- *Additive*: $\mathrm{cost} \leq \mathrm{OPT} + c$. Rare for NP-hard problems, but edge colouring with $\Delta + 1$ colours (Vizing) is one example, and bin packing admits $\mathrm{OPT} + O(\log \mathrm{OPT})$ bins (Hoberg & Rothvoss, 2017).
- *Asymptotic*: $\mathrm{cost} \leq \alpha\,\mathrm{OPT} + c$, which matters when small instances are hard for trivial reasons (bin packing again).
- *Bicriteria*: the solution may violate a constraint by a bounded factor, e.g. use $(1+\epsilon)k$ facilities instead of $k$.

## Approximability Classes

Problems sort into classes by the best ratio achievable in polynomial time. Each inclusion is strict unless P = NP.

| Class | Guarantee | Representative problems |
|---|---|---|
| PO | exact, polynomial time | shortest path, max matching, min cut |
| FPTAS | $1+\epsilon$ in time $\mathrm{poly}(n, 1/\epsilon)$ | knapsack, subset-sum optimization |
| PTAS | $1+\epsilon$ in time $\mathrm{poly}(n)$ for each fixed $\epsilon$ | Euclidean TSP, planar independent set, makespan scheduling |
| APX | some constant $\alpha$ | vertex cover, metric TSP, MAX-3-SAT, MAX-CUT, $k$-center |
| log-APX | $O(\log n)$ | set cover, dominating set |
| poly-APX | $n^{c}$ for some $c < 1$ | max clique, max independent set, graph colouring |

A problem is **APX-hard** if every APX problem reduces to it by an approximation-preserving (PTAS or L-) reduction; an APX-hard problem has no PTAS unless P = NP. MAX-3-SAT, vertex cover, MAX-CUT, and metric TSP are all APX-complete. Before the PCP theorem this class was studied as MAX-SNP (Papadimitriou & Yannakakis, 1991), which is where the reductions come from; the PCP theorem is what made APX-hardness imply "no PTAS".

## Greedy and Combinatorial Algorithms

The simplest paradigm makes locally optimal choices and proves a global guarantee through a **charging argument** that pays for the algorithm's cost using the lower bound on OPT.

### Vertex cover via maximal matching

**Problem.** Given $G = (V,E)$, find a smallest $S \subseteq V$ touching every edge.

**Algorithm.** Repeatedly pick any uncovered edge $(u,v)$, add both endpoints to $S$, and delete all edges incident to $u$ or $v$.

**Analysis.** The picked edges form a matching $M$. Any cover contains at least one endpoint of each matched edge, and these are distinct, so $\mathrm{OPT} \geq \lvert M\rvert$. The algorithm returns $2\lvert M\rvert \leq 2\,\mathrm{OPT}$ vertices. No $(2-\epsilon)$-approximation exists unless P = NP ([below](#vertex-cover)), so this three-line algorithm is optimal.

The "smarter" greedy that repeatedly takes a maximum-degree vertex is only an $H_\Delta = \Theta(\log \Delta)$-approximation: greedier is not better.

### Set cover: the harmonic greedy bound

**Problem.** Universe $U$ of $n$ elements; sets $S_1,\dots,S_m$ with costs $c_j > 0$. Find a cheapest subfamily covering $U$.

**Algorithm.** Repeatedly choose the set minimizing cost per newly covered element, $c_j / \lvert S_j \setminus C\rvert$, where $C$ is the covered set.

**Theorem.** Greedy is an $H_n$-approximation, $H_n = \sum_{k=1}^{n} 1/k \leq \ln n + 1$.

**Proof.** When element $e$ is first covered by chosen set $S_j$, charge it $\mathrm{price}(e) = c_j/\lvert S_j\setminus C\rvert$; the prices sum to the algorithm's cost. Fix a set $S^{\star}$ of an optimal cover and list its elements $e_1,\dots,e_k$ in the reverse of the order greedy covers them. Just before $e_i$ is covered, at least $i$ elements of $S^{\star}$ are uncovered, so $S^{\star}$ itself offers price at most $c(S^{\star})/i$, and greedy picks something no worse:

$$\sum_{e \in S^{\star}} \mathrm{price}(e) \leq c(S^{\star}) \sum_{i=1}^{k} \frac{1}{i} = H_k\, c(S^{\star}) \leq H_n\, c(S^{\star}).$$

Summing over the sets of the optimal cover, which together contain every element, gives $\mathrm{ALG} \leq H_n \cdot \mathrm{OPT}$. $\blacksquare$

The analysis is tight, as the following family shows:

<figure class="fig">
<svg viewBox="0 0 720 236" role="img" aria-label="Thirty elements in two rows; greedy picks four dashed column blocks of size 16, 8, 4 and 2 while the two rows alone cover everything">
<circle class="f1" cx="70" cy="70" r="6"/>
<circle class="f2" cx="70" cy="124" r="6"/>
<circle class="f1" cx="100" cy="70" r="6"/>
<circle class="f2" cx="100" cy="124" r="6"/>
<circle class="f1" cx="130" cy="70" r="6"/>
<circle class="f2" cx="130" cy="124" r="6"/>
<circle class="f1" cx="160" cy="70" r="6"/>
<circle class="f2" cx="160" cy="124" r="6"/>
<circle class="f1" cx="190" cy="70" r="6"/>
<circle class="f2" cx="190" cy="124" r="6"/>
<circle class="f1" cx="220" cy="70" r="6"/>
<circle class="f2" cx="220" cy="124" r="6"/>
<circle class="f1" cx="250" cy="70" r="6"/>
<circle class="f2" cx="250" cy="124" r="6"/>
<circle class="f1" cx="280" cy="70" r="6"/>
<circle class="f2" cx="280" cy="124" r="6"/>
<circle class="f1" cx="310" cy="70" r="6"/>
<circle class="f2" cx="310" cy="124" r="6"/>
<circle class="f1" cx="340" cy="70" r="6"/>
<circle class="f2" cx="340" cy="124" r="6"/>
<circle class="f1" cx="370" cy="70" r="6"/>
<circle class="f2" cx="370" cy="124" r="6"/>
<circle class="f1" cx="400" cy="70" r="6"/>
<circle class="f2" cx="400" cy="124" r="6"/>
<circle class="f1" cx="430" cy="70" r="6"/>
<circle class="f2" cx="430" cy="124" r="6"/>
<circle class="f1" cx="460" cy="70" r="6"/>
<circle class="f2" cx="460" cy="124" r="6"/>
<circle class="f1" cx="490" cy="70" r="6"/>
<circle class="f2" cx="490" cy="124" r="6"/>
<rect class="s1" x="50" y="48" width="460" height="44" rx="10"/>
<rect class="s2" x="50" y="102" width="460" height="44" rx="10"/>
<rect class="axis dash" x="54" y="36" width="236" height="122" rx="8"/>
<text class="t2" x="172" y="176" text-anchor="middle">pick 1</text>
<text class="t2" x="172" y="28" text-anchor="middle">16</text>
<rect class="axis dash" x="294" y="36" width="116" height="122" rx="8"/>
<text class="t2" x="352" y="176" text-anchor="middle">pick 2</text>
<text class="t2" x="352" y="28" text-anchor="middle">8</text>
<rect class="axis dash" x="414" y="36" width="56" height="122" rx="8"/>
<text class="t2" x="442" y="176" text-anchor="middle">pick 3</text>
<text class="t2" x="442" y="28" text-anchor="middle">4</text>
<rect class="axis dash" x="474" y="36" width="26" height="122" rx="8"/>
<text class="t2" x="487" y="176" text-anchor="middle">4</text>
<text class="t2" x="487" y="28" text-anchor="middle">2</text>
<text x="530" y="75">row A: 15 elements</text>
<text x="530" y="129">row B: 15 elements</text>
<text class="t2" x="54" y="204">Greedy compares 16 new elements with 15 and takes the dashed block. Then 8 against 7, 4 against 3, 2 against 1.</text>
<text class="th" x="54" y="224">Greedy uses 4 sets. The optimum is the two rows.</text>
</svg>
<figcaption>An instance that fools greedy. Each block beats a row by exactly one element. Doubling the length adds another greedy pick while the optimum stays at 2, so the ratio grows like log <em>n</em>.</figcaption>
</figure>

Greedy is also essentially optimal among all efficient algorithms: approximating set cover within $(1-\epsilon)\ln n$ is NP-hard ([below](#set-cover-hardness)).

```python
def greedy_set_cover(universe, subsets, costs):
    """Weighted greedy set cover; returns indices of chosen sets.

    Guarantee: cost <= H_n * OPT, where n = len(universe).
    """
    uncovered = set(universe)
    chosen = []
    while uncovered:
        best, best_ratio = None, float("inf")
        for j, s in enumerate(subsets):
            new = len(s & uncovered)
            if new and costs[j] / new < best_ratio:
                best, best_ratio = j, costs[j] / new
        if best is None:
            raise ValueError("universe cannot be covered by the given subsets")
        chosen.append(best)
        uncovered -= subsets[best]
    return chosen
```

A priority queue with lazy re-evaluation (ratios only increase as elements get covered) makes this run in near-linear time in the total size of the sets.

### Metric k-center: farthest-point traversal

**Problem.** Given points in a metric space and an integer $k$, choose $k$ centers minimizing the maximum distance from any point to its nearest center.

**Algorithm (Gonzalez, 1985).** Pick any point; then repeatedly add the point farthest from the current centers, until there are $k$.

**Analysis.** Let $r$ be the distance from the farthest point $p$ to the chosen centers at the end. The $k$ centers plus $p$ are $k+1$ points pairwise at distance at least $r$, so two of them share a cluster in the optimal solution, and by the triangle inequality $r \leq 2\,\mathrm{OPT}$. The ratio 2 is tight: $(2-\epsilon)$-approximation is NP-hard (Hsu & Nemhauser, 1979), by a reduction from dominating set.

### Local search

Start from any feasible solution and apply improving local moves until none exists. For MAX-CUT, moving any vertex whose majority of incident edge weight lies on its own side gives a local optimum in which every vertex has at least half its incident weight cut, hence a $\tfrac12$-approximation. Local search with swaps of $p$ facilities gives a $(3 + 2/p)$-approximation for metric $k$-median (Arya et al., 2004). The ratio proof compares a local optimum to the global one through a carefully chosen set of test swaps. After two decades of refinements by other methods, reaching $2 + \epsilon$ in 2025 (Cohen-Addad, Grandoni, Lee, Schwiegelshohn and Svensson), a Lean-checked 2026 algorithm from OpenAI attains $1 + 2/e + \epsilon \approx 1.74$, which matches the known hardness bound.

## LP Relaxation and Rounding

Write the problem as an integer linear program, relax integrality, solve the LP in polynomial time, and **round** the fractional optimum to an integral solution while bounding the loss. For minimization the LP optimum is a lower bound on OPT, which is exactly the computable bound a ratio proof needs.

> **Definition (integrality gap).** For a minimization problem and a relaxation,
>
> $$\text{integrality gap} = \sup_{I}\ \frac{\mathrm{OPT}_{\mathrm{IP}}(I)}{\mathrm{OPT}_{\mathrm{LP}}(I)}.$$
>
> Any algorithm whose analysis compares only against $\mathrm{OPT}_{\mathrm{LP}}$ cannot prove a ratio better than the integrality gap.
{: .key }

### Vertex cover: threshold rounding

The weighted vertex cover ILP minimizes $\sum_v w_v x_v$ subject to $x_u + x_v \geq 1$ for every edge and $x_v \in \{0,1\}$. Relax to $0 \leq x_v \leq 1$, solve, and include $v$ iff $x_v \geq \tfrac12$.

Every edge has an endpoint with $x \geq \tfrac12$, so the rounded set is a cover, and $\mathbb{1}[x_v \geq \tfrac12] \leq 2x_v$ gives

$$\sum_v w_v\, \mathbb{1}\!\left[x_v \geq \tfrac12\right] \leq 2 \sum_v w_v x_v = 2\,\mathrm{OPT}_{\mathrm{LP}} \leq 2\,\mathrm{OPT}.$$

On a triangle with unit weights the LP sets every $x_v = \tfrac12$ for a value of 1.5, the rounded cover takes all three vertices, and the optimum is 2. The method handles arbitrary weights, where the matching argument does not directly apply. The integrality gap is $2 - 2/n$ (on $K_n$, all $x_v = \tfrac12$ is feasible with value $n/2$, but any cover needs $n-1$ vertices), so no analysis that compares only with this LP can beat 2. The LP also has *half-integral* extreme points (Nemhauser & Trotter, 1975): every vertex with $x_v = 1$ can be fixed into the cover and every $x_v = 0$ excluded, which is a standard kernelization step in parameterized algorithms.

### Randomized rounding: set cover

Solve the set-cover LP ($\sum_{j : e \in S_j} x_j \geq 1$ for each element), then in each of $\lceil 2\ln n\rceil$ independent rounds include each set $S_j$ with probability $x_j$. In one round element $e$ stays uncovered with probability $\prod_{j \ni e}(1-x_j) \leq e^{-\sum_{j\ni e} x_j} \leq 1/e$, so after $2\ln n$ rounds it is uncovered with probability at most $1/n^2$, and a union bound shows every element is covered with probability at least $1 - 1/n$. The expected cost is $O(\log n)\cdot\mathrm{OPT}_{\mathrm{LP}}$, recovering the greedy bound by a different route.

### Iterative rounding

Jain (2001) showed that every extreme point of the LP for the survivable network design problem has a variable of value at least $\tfrac12$. Rounding that variable up, fixing it, and re-solving the residual LP gives a 2-approximation. Iterative rounding has since become a general technique (Lau, Ravi & Singh, 2011), and it underlies the best Steiner tree algorithm ($\ln 4 + \epsilon \approx 1.39$; Byrka, Grandoni, Rothvoss & Sanità, 2013).

## The Primal-Dual Method

LP rounding solves the LP explicitly. The **primal-dual** method never does: it grows a feasible dual solution and uses dual constraints that become tight to decide which primal variables to set. By weak duality every feasible dual value is at most OPT, so if the primal cost is at most $\alpha$ times the dual value, the algorithm is an $\alpha$-approximation. The result is usually a fast combinatorial algorithm with no LP solver involved.

The pattern is always the same. Start with an empty (infeasible) primal solution and a zero (feasible) dual. While some primal constraint is unsatisfied, raise its dual variable until a dual constraint becomes tight, and add the matching element to the solution. At the end, delete elements that turned out to be redundant, in reverse order.

**Vertex cover.** The dual of the vertex-cover LP has a variable $y_e \geq 0$ for each edge and a constraint $\sum_{e \ni v} y_e \leq w_v$ for each vertex. Repeatedly take an uncovered edge and raise $y_e$ until one endpoint's constraint is tight; add that vertex to the cover (Bar-Yehuda & Even, 1981). Each chosen vertex is paid for exactly by the dual on its edges, and each edge is counted by at most its two endpoints:

$$\sum_{v \in C} w_v = \sum_{v \in C}\ \sum_{e \ni v} y_e \leq 2 \sum_{e} y_e \leq 2\,\mathrm{OPT}.$$

**Beyond vertex cover.** The primal-dual method with reverse deletion gives the 2-approximation for Steiner forest (Agrawal, Klein & Ravi, 1995; Goemans & Williamson, 1995) and a 3-approximation for uncapacitated facility location (Jain & Vazirani, 2001). The best known facility-location ratio, 1.488 (Li, 2013), is close to the hardness threshold of 1.463 (Guha & Khuller, 1999).

## Semidefinite Programming: MAX-CUT

**Problem.** Partition the vertices of a weighted graph into two sides to maximize the total weight of edges crossing the cut. A uniformly random cut already achieves half the total weight, a $\tfrac12$-approximation.

**Goemans–Williamson (1995).** MAX-CUT can be written as maximizing $\sum_{(i,j)\in E} w_{ij}\frac{1 - x_i x_j}{2}$ over $x_i \in \{-1,+1\}$. Relax each $x_i$ to a unit vector $\mathbf{v}_i \in \mathbb{R}^n$:

$$\max \sum_{(i,j) \in E} w_{ij}\, \frac{1 - \langle \mathbf{v}_i, \mathbf{v}_j\rangle}{2} \quad \text{subject to} \quad \lVert \mathbf{v}_i \rVert = 1,$$

which is a semidefinite program in the Gram matrix $X_{ij} = \langle\mathbf{v}_i,\mathbf{v}_j\rangle$, solvable to any precision in polynomial time. Round with a **random hyperplane**: draw a Gaussian vector $\mathbf{r}$ and put $i$ on the side given by the sign of $\langle\mathbf{v}_i,\mathbf{r}\rangle$. Edge $(i,j)$ is cut with probability $\theta_{ij}/\pi$, where $\theta_{ij}$ is the angle between the vectors, while it contributes $(1-\cos\theta_{ij})/2$ to the SDP. Comparing term by term,

$$\alpha_{\mathrm{GW}} = \min_{0 < \theta \leq \pi} \frac{\theta/\pi}{(1-\cos\theta)/2} \approx 0.87856.$$

<figure class="fig">
<svg viewBox="0 0 720 346" role="img" aria-label="Left: cut probability and SDP contribution of an edge against the angle between its vectors. Right: their ratio with minimum 0.8786">
<path class="grid" d="M70 300L400 300"/>
<text class="t2" x="62" y="304" text-anchor="end">0</text>
<path class="grid" d="M70 170L400 170"/>
<text class="t2" x="62" y="174" text-anchor="end">0.5</text>
<path class="grid" d="M70 40L400 40"/>
<text class="t2" x="62" y="44" text-anchor="end">1</text>
<path class="grid" d="M70 40L70 300"/>
<text class="t2" x="70" y="318" text-anchor="middle">0°</text>
<path class="grid" d="M152.5 40L152.5 300"/>
<text class="t2" x="152.5" y="318" text-anchor="middle">45°</text>
<path class="grid" d="M235 40L235 300"/>
<text class="t2" x="235" y="318" text-anchor="middle">90°</text>
<path class="grid" d="M317.5 40L317.5 300"/>
<text class="t2" x="317.5" y="318" text-anchor="middle">135°</text>
<path class="grid" d="M400 40L400 300"/>
<text class="t2" x="400" y="318" text-anchor="middle">180°</text>
<path class="axis" d="M70 300L400 300"/>
<path class="axis" d="M70 300L70 40"/>
<text class="t2" x="235" y="338" text-anchor="middle">angle θ between the two vectors</text>
<text class="t2" x="30" y="28">per edge</text>
<path class="s1" d="M70.0 300.0L75.5 295.7L81.0 291.3L86.5 287.0L92.0 282.7L97.5 278.3L103.0 274.0L108.5 269.7L114.0 265.3L119.5 261.0L125.0 256.7L130.5 252.3L136.0 248.0L141.5 243.7L147.0 239.3L152.5 235.0L158.0 230.7L163.5 226.3L169.0 222.0L174.5 217.7L180.0 213.3L185.5 209.0L191.0 204.7L196.5 200.3L202.0 196.0L207.5 191.7L213.0 187.3L218.5 183.0L224.0 178.7L229.5 174.3L235.0 170.0L240.5 165.7L246.0 161.3L251.5 157.0L257.0 152.7L262.5 148.3L268.0 144.0L273.5 139.7L279.0 135.3L284.5 131.0L290.0 126.7L295.5 122.3L301.0 118.0L306.5 113.7L312.0 109.3L317.5 105.0L323.0 100.7L328.5 96.3L334.0 92.0L339.5 87.7L345.0 83.3L350.5 79.0L356.0 74.7L361.5 70.3L367.0 66.0L372.5 61.7L378.0 57.3L383.5 53.0L389.0 48.7L394.5 44.3L400.0 40.0"/>
<path class="s2" d="M70.0 300.0L75.5 299.8L81.0 299.3L86.5 298.4L92.0 297.2L97.5 295.6L103.0 293.6L108.5 291.4L114.0 288.8L119.5 285.8L125.0 282.6L130.5 279.0L136.0 275.2L141.5 271.0L147.0 266.6L152.5 261.9L158.0 257.0L163.5 251.8L169.0 246.4L174.5 240.8L180.0 235.0L185.5 229.0L191.0 222.9L196.5 216.6L202.0 210.2L207.5 203.6L213.0 197.0L218.5 190.3L224.0 183.6L229.5 176.8L235.0 170.0L240.5 163.2L246.0 156.4L251.5 149.7L257.0 143.0L262.5 136.4L268.0 129.8L273.5 123.4L279.0 117.1L284.5 111.0L290.0 105.0L295.5 99.2L301.0 93.6L306.5 88.2L312.0 83.0L317.5 78.1L323.0 73.4L328.5 69.0L334.0 64.8L339.5 61.0L345.0 57.4L350.5 54.2L356.0 51.2L361.5 48.6L367.0 46.4L372.5 44.4L378.0 42.8L383.5 41.6L389.0 40.7L394.5 40.2L400.0 40.0"/>
<path class="axis" d="M314.86 107.08L314.86 80.4152"/>
<circle class="f1" cx="314.86" cy="107.08" r="4"/>
<circle class="f2" cx="314.86" cy="80.4152" r="4"/>
<text class="t2" x="249.667" y="60.8" text-anchor="end">SDP value (1 − cos θ)/2</text>
<text class="t2" x="253.333" y="190.8">cut probability θ/π</text>
<text class="th" x="318.86" y="133.6">133.6°</text>
<path class="grid" d="M480 300L700 300"/>
<text class="t2" x="472" y="304" text-anchor="end">0.8</text>
<path class="grid" d="M480 213.333L700 213.333"/>
<text class="t2" x="472" y="217.333" text-anchor="end">1</text>
<path class="grid" d="M480 126.667L700 126.667"/>
<text class="t2" x="472" y="130.667" text-anchor="end">1.2</text>
<path class="grid" d="M480 40L700 40"/>
<text class="t2" x="472" y="44" text-anchor="end">1.4</text>
<path class="grid" d="M487.857 40L487.857 300"/>
<text class="t2" x="487.857" y="318" text-anchor="middle">45°</text>
<path class="grid" d="M558.571 40L558.571 300"/>
<text class="t2" x="558.571" y="318" text-anchor="middle">90°</text>
<path class="grid" d="M629.286 40L629.286 300"/>
<text class="t2" x="629.286" y="318" text-anchor="middle">135°</text>
<path class="grid" d="M700 40L700 300"/>
<text class="t2" x="700" y="318" text-anchor="middle">180°</text>
<path class="axis" d="M480 300L700 300"/>
<path class="axis" d="M480 300L480 40"/>
<text class="t2" x="590" y="338" text-anchor="middle">θ</text>
<text class="t2" x="440" y="28">ratio of the two</text>
<path class="s3" d="M511.4 68.9L516.1 91.1L520.9 111.0L525.6 128.9L530.3 145.0L535.0 159.5L539.7 172.5L544.4 184.3L549.1 195.0L553.9 204.6L558.6 213.3L563.3 221.2L568.0 228.2L572.7 234.5L577.4 240.1L582.1 245.1L586.9 249.4L591.6 253.2L596.3 256.5L601.0 259.2L605.7 261.5L610.4 263.3L615.1 264.6L619.9 265.5L624.6 265.9L629.3 265.9L634.0 265.5L638.7 264.7L643.4 263.4L648.1 261.7L652.9 259.6L657.6 257.1L662.3 254.1L667.0 250.7L671.7 246.9L676.4 242.6L681.1 237.8L685.9 232.5L690.6 226.6L695.3 220.3L700.0 213.3"/>
<path class="axis dash" d="M480 265.954L700 265.954"/>
<circle class="f3" cx="627.023" cy="265.954" r="4.5"/>
<text class="th" x="574.286" y="283.954">minimum 0.8786</text>
</svg>
<figcaption>Where 0.878 comes from. An edge whose vectors are at angle θ earns the orange amount in the relaxation but is cut with the blue probability. The worst ratio, at about 134°, bounds the loss on every edge and so on every graph.</figcaption>
</figure>

This constant is optimal unless P = NP ([below](#max-cut-hardness)). The same SDP-plus-rounding template gives the best known algorithms for MAX-2-SAT, MAX-DICUT, and, via Raghavendra's theorem, every constraint satisfaction problem.

```python
import cvxpy as cp
import numpy as np

def goemans_williamson(n, edges, weights, trials=50, seed=0):
    """MAX-CUT via the GW SDP relaxation and random-hyperplane rounding.

    Expected cut >= 0.878 * OPT. Returns (boolean side per vertex, cut weight).
    """
    X = cp.Variable((n, n), PSD=True)                 # Gram matrix of unit vectors
    objective = sum(w * (1 - X[i, j]) / 2 for (i, j), w in zip(edges, weights))
    cp.Problem(cp.Maximize(objective), [cp.diag(X) == 1]).solve()

    # Factor X = V V^T; clip tiny negative eigenvalues from solver round-off.
    evals, evecs = np.linalg.eigh(X.value)
    V = evecs * np.sqrt(np.clip(evals, 0, None))      # row i is vector v_i

    rng = np.random.default_rng(seed)
    best_side, best_val = None, -np.inf
    for _ in range(trials):
        side = V @ rng.standard_normal(n) >= 0        # random hyperplane
        val = sum(w for (i, j), w in zip(edges, weights) if side[i] != side[j])
        if val > best_val:
            best_side, best_val = side, val
    return best_side, best_val
```

**Hierarchies.** LP and SDP relaxations can be systematically strengthened by lift-and-project hierarchies (Sherali–Adams, Lasserre / Sum-of-Squares). Level $r$ is solvable in time $n^{O(r)}$. Understanding what constant levels can and cannot do is a central research programme: for example, Raghavendra (2008) showed that for every CSP the basic SDP already achieves the best ratio possible given the Unique Games Conjecture, so stronger hierarchies do not help for these problems.

## Metric TSP

The travelling salesman problem with arbitrary edge weights cannot be approximated within any polynomial-time computable factor unless P = NP (a Hamiltonian-cycle reduction with huge weights on non-edges). With the **triangle inequality** it becomes one of the best-studied problems in the field.

{% include lab.html id="tsp-approximation" title="Approximating the shortest tour" caption="Drag the cities. The Show menu steps through the Christofides algorithm: the tree, the matching that repairs its odd vertices (orange), and the tour after shortcuts. All ratios are against the exact optimum, computed for up to 12 cities. Random maps rarely come near the bounds. The hard case is a strip of triangles whose ratio would tend to 1.5 if it kept growing." %}

**Double-tree (2-approximation).** Deleting an edge from an optimal tour gives a spanning tree, so $\mathrm{MST} \leq \mathrm{OPT}$. Doubling the MST gives an Eulerian multigraph; walking an Euler tour and shortcutting repeated vertices (allowed by the triangle inequality) yields a tour of cost at most $2\,\mathrm{MST}$.

**Christofides–Serdyukov (1.5-approximation, 1976).** Doubling the whole tree is wasteful: an Euler tour only needs every degree to be even. So fix just the vertices $O$ of odd degree in the tree $T$ (there is always an even number of them) by adding a minimum-weight perfect matching $M$ on $O$. Then $T + M$ is Eulerian, and shortcutting its Euler tour costs at most $\mathrm{cost}(T) + \mathrm{cost}(M)$.

Shortcutting an optimal tour to the vertices of $O$ gives a cycle of cost at most OPT, which splits into two perfect matchings on $O$; the cheaper one costs at most $\mathrm{OPT}/2$. With $\mathrm{cost}(T) \leq \mathrm{OPT}$, the total is at most $1.5\,\mathrm{OPT}$.

**Beyond 3/2.** For over 40 years 1.5 was the best known ratio. Karlin, Klein & Oveis Gharan (STOC 2021) gave a randomized $(\tfrac32 - \epsilon)$-approximation for some $\epsilon > 10^{-36}$, by sampling the spanning tree from a max-entropy distribution fitted to the Held–Karp LP solution; it was later derandomized (Karlin, Klein & Oveis Gharan, 2023), and Gurvits, Klein & Leake (2024) improved the constant slightly using real-stable-polynomial capacity bounds. The improvement is tiny, but it broke a long-standing barrier. The integrality gap of the Held–Karp (subtour) LP is known to lie between $4/3$ and $3/2$ and is conjectured to be $4/3$.

**Hardness and variants.** The best hardness bound for metric TSP is tiny: $123/122$ (Karpinski, Lampis & Schmied, 2015), then $117/116$ (Chlebík & Chlebíková), then $111/110$ with a gadget found by AlphaEvolve ([2025 preprint](https://arxiv.org/abs/2509.18057)). That leaves a wide gap below 1.5. Euclidean TSP has a PTAS ([below](#when-a-ptas-but-no-fptas-exists)). Asymmetric TSP, long stuck at $O(\log n)$-type bounds, received its first constant-factor approximation from Svensson, Tarnawski & Végh (2018), since improved to $22 + \epsilon$ by Traub & Vygen.

## Approximation Schemes: PTAS and FPTAS

> **Definitions (PTAS, EPTAS, FPTAS).** A **PTAS** is a family of algorithms that, for each fixed $\epsilon > 0$, return a $(1+\epsilon)$-approximation (or $(1-\epsilon)$ for maximization) in time polynomial in $n$. The dependence on $\epsilon$ may be arbitrary, e.g. $n^{O(1/\epsilon)}$.
>
> An **EPTAS** has running time $f(1/\epsilon)\cdot n^{O(1)}$, with the exponent of $n$ independent of $\epsilon$. An **FPTAS** has running time polynomial in both $n$ and $1/\epsilon$.
{: .key }

A strongly NP-hard problem (NP-hard even when all numbers are bounded by a polynomial in $n$) with integer objective bounded polynomially in the unary input size has no FPTAS unless P = NP: choosing $\epsilon < 1/\mathrm{OPT}$ would solve it exactly.

### FPTAS for 0/1 knapsack

**Problem.** Items with values $v_i$ and weights $w_i$; maximize total value subject to total weight at most $W$. Discard items with $w_i > W$ first.

**Exact DP.** $\mathrm{DP}[p]$ = minimum weight achieving value exactly $p$. Running time $O(nV)$ with $V = \sum_i v_i$, which is pseudo-polynomial: $V$ can be exponential in the number of bits in the input.

**Scaling.** Let $v_{\max} = \max_i v_i$ and $K = \epsilon\, v_{\max}/n$. Run the DP on rounded values $\tilde v_i = \lfloor v_i/K \rfloor \leq n/\epsilon$. The scaled total is at most $n^2/\epsilon$, so the DP takes $O(n^3/\epsilon)$ time.

**Accuracy.** Let $S^{\star}$ be optimal and $S$ the returned set. Since $S$ is optimal for the rounded values and each item loses less than $K$ to rounding,

$$\sum_{i \in S} v_i \geq K\sum_{i\in S}\tilde v_i \geq K\sum_{i \in S^{\star}}\tilde v_i \geq \sum_{i \in S^{\star}} v_i - nK = \mathrm{OPT} - \epsilon\, v_{\max} \geq (1-\epsilon)\,\mathrm{OPT},$$

using $\mathrm{OPT} \geq v_{\max}$ (every remaining item fits on its own). $\blacksquare$

```python
def knapsack_fptas(values, weights, W, eps):
    """(1 - eps)-approximation for 0/1 knapsack in O(n^3 / eps) time.

    Returns (indices of chosen items, their true total value).
    """
    items = [i for i in range(len(values)) if weights[i] <= W and values[i] > 0]
    if not items:
        return [], 0
    K = eps * max(values[i] for i in items) / len(items)
    scaled = {i: int(values[i] // K) for i in items}
    P = sum(scaled.values())

    INF = float("inf")
    dp = [0] + [INF] * P              # dp[p] = min weight reaching scaled value p
    took = []                         # took[k][p]: item k was used to improve dp[p]
    for i in items:
        s, w = scaled[i], weights[i]
        row = [False] * (P + 1)
        for p in range(P, s - 1, -1):  # downward: each item used at most once
            if dp[p - s] + w < dp[p]:
                dp[p] = dp[p - s] + w
                row[p] = True
        took.append(row)

    p = max(q for q in range(P + 1) if dp[q] <= W)
    chosen = []
    for k in range(len(items) - 1, -1, -1):   # walk the DP back to recover items
        if took[k][p]:
            chosen.append(items[k])
            p -= scaled[items[k]]
    return chosen, sum(values[i] for i in chosen)
```

### When a PTAS but no FPTAS exists

**Euclidean TSP** in fixed dimension has a PTAS (Arora, 1998; Mitchell, 1999), based on a randomly shifted quadtree dissection in which an optimal tour can be assumed to cross each cell boundary only at a few "portals"; dynamic programming over the quadtree then finds the best portal-respecting tour. Being strongly NP-hard, it has no FPTAS. Many problems on planar graphs admit PTASs through Baker's technique (decompose into bounded-treewidth layers).

**Bin packing** shows why asymptotic ratios matter. Deciding whether items fit into 2 bins is the NP-hard PARTITION problem, so no algorithm achieves ratio below $3/2$ unless P = NP. Yet there is an **asymptotic PTAS** using at most $(1+\epsilon)\,\mathrm{OPT} + 1$ bins (Fernandez de la Vega & Lueker, 1981), and the $\mathrm{OPT} + O(\log \mathrm{OPT})$ additive bound noted earlier. A Lean-checked 2026 result from OpenAI shows that $\mathrm{OPT} + c$ is NP-hard for every constant $c$, so some growing additive term is unavoidable. First Fit Decreasing uses at most $\tfrac{11}{9}\mathrm{OPT} + \tfrac{6}{9}$ bins, which is tight (Dósa, 2007).

## Hardness of Approximation

NP-hardness of exact optimization says nothing about approximation: knapsack is NP-hard yet has an FPTAS. Inapproximability needs its own tool, the **gap-producing reduction**.

> **Gap reductions.** To show that $\alpha$-approximating a maximization problem $\Pi$ is NP-hard, give a polynomial-time reduction from an NP-complete language $L$ to instances of $\Pi$ such that
>
> - if $x \in L$, then $\mathrm{OPT} \geq c$ (completeness);
> - if $x \notin L$, then $\mathrm{OPT} < s$ (soundness), with $s < c$.
>
> An algorithm with ratio better than $s/c$ would separate the two cases and decide $L$. So no $(s/c + \epsilon)$-approximation exists unless P = NP. Once one problem has a gap, **gap-preserving reductions** transfer it to others.
{: .key }

Ordinary Karp reductions do not produce usable gaps. An unsatisfiable 3-CNF formula may still have all but one of its $m$ clauses satisfiable, a gap of $1 - 1/m$ that vanishes as $m$ grows. Creating a *constant* gap is exactly what the PCP theorem does.

## The PCP Theorem

A **probabilistically checkable proof** system for a language $L$ is a randomized polynomial-time verifier $V$ that, given input $x$ and oracle access to a proof string $\pi$, tosses $r(n)$ random coins and reads $q(n)$ bits of $\pi$. $\mathrm{PCP}(r, q)$ is the class of languages with such a verifier that accepts a correct proof of $x \in L$ with probability 1 and accepts any purported proof of $x \notin L$ with probability at most $\tfrac12$.

> **Theorem (PCP theorem; Arora & Safra 1998, Arora, Lund, Motwani, Sudan & Szegedy 1998).**
>
> $$\mathrm{NP} = \mathrm{PCP}(O(\log n),\ O(1)).$$
>
> Every NP statement has a proof format that can be checked, with constant soundness error, by reading a **constant number of bits** of the proof at locations chosen with $O(\log n)$ random bits.
{: .key }

The conference versions appeared in 1992. Dinur (2007) gave a considerably simpler, combinatorial proof by **gap amplification**: starting from a CSP with an inverse-polynomial gap, repeatedly apply graph powering (which multiplies the gap) followed by alphabet reduction (which restores the constant-size alphabet at a constant loss), doubling the gap each round until it is constant.

**Equivalent CSP form.** There is a constant $\rho < 1$ such that, given a 3-CNF formula, it is NP-hard to distinguish satisfiable formulas from those in which at most a $\rho$ fraction of the clauses can be simultaneously satisfied. The equivalence is direct: with $O(\log n)$ random bits the verifier has only polynomially many possible tests, and writing each one as a constant-size constraint on the proof bits yields a CSP whose satisfiable fraction equals the acceptance probability.

```mermaid
flowchart LR
    NP["NP instance x"] --> ENC["Robust proof encoding<br/>(error-correcting codes)"]
    ENC --> V["Verifier: O(log n) coins,<br/>reads O(1) proof bits"]
    V --> CSP["poly-many local tests<br/>= a constraint system"]
    CSP --> GAP["x in L: all satisfiable<br/>x not in L: at most rho fraction"]
    GAP --> RED["Gap-preserving reductions"]
    RED --> INAP["Inapproximability of<br/>MAX-3-SAT, clique, set cover, ..."]
```

Hence MAX-3-SAT has no PTAS unless P = NP, and neither does any APX-hard problem.

**Optimal thresholds via Label Cover.** Most sharp results start from **Label Cover**, a two-prover version of the PCP theorem whose soundness is driven arbitrarily close to 0 by Raz's parallel repetition theorem (1998), and then compose it with a problem-specific "inner" test built from long codes and Fourier analysis over the Boolean cube. Håstad (2001) used this to prove that for every $\epsilon > 0$ it is NP-hard to approximate MAX-E3-SAT (exactly three literals per clause) better than $\tfrac78 + \epsilon$. A uniformly random assignment satisfies $\tfrac78$ of the clauses in expectation, so **the trivial algorithm is optimal**. Håstad's 3-query PCP, whose tests are linear equations mod 2, gives the matching $\tfrac12 + \epsilon$ bound for MAX-E3-LIN-2.

## Inapproximability Results

### Set cover: the greedy threshold {#set-cover-hardness}

Feige (1998) showed that set cover cannot be approximated within $(1-\epsilon)\ln n$ unless $\mathrm{NP} \subseteq \mathrm{DTIME}(n^{O(\log\log n)})$. Building on Moshkovitz's projection games conjecture work, Dinur & Steurer (2014) derived the same threshold from P &ne; NP alone. Together with greedy's $H_n \leq \ln n + 1$, set cover's approximability is settled up to lower-order terms.

### Max clique: nothing works {#max-clique-n1-epsilon}

Håstad (1999) proved that max clique cannot be approximated within $n^{1-\epsilon}$ for any $\epsilon > 0$ unless NP = ZPP; Zuckerman (2007) derandomized the construction to rely only on P &ne; NP. Since outputting a single vertex is an $n$-approximation, clique is essentially completely inapproximable; the same holds for independent set and for chromatic number. Even a strong promise does not help with colouring: given a graph that *is* 3-colourable, finding a colouring with any fixed number of colours is NP-hard (Fei, Minzer & Wang, and independently OpenAI, both autumn 2026).

### Vertex cover

Dinur & Safra (2005) proved vertex cover NP-hard to approximate within $1.3606$. The **2-to-2 Games Theorem** of Khot, Minzer & Safra (2018), proved through a sequence of papers with Dinur and Kindler on expansion in Grassmann graphs, improved this to $\sqrt{2} - \epsilon \approx 1.414$. Khot & Regev (2008) had shown that the Unique Games Conjecture implies $2 - \epsilon$, matching the simple algorithms above. The 2026 proof of that conjecture makes the bound unconditional apart from P &ne; NP, and OpenAI released a direct reduction for vertex cover alongside it.

### The Unique Games Conjecture

A **unique game** is a CSP over a large alphabet $[k]$ in which every constraint on a pair of variables $(u,v)$ is a bijection $\pi_{uv}$: each value of $u$ is consistent with exactly one value of $v$.

> **Unique Games Conjecture (Khot, 2002).** For every $\delta > 0$ there is an alphabet size $k$ such that, given a unique game over $[k]$, it is NP-hard to distinguish instances in which at least a $(1-\delta)$ fraction of constraints can be satisfied from instances in which at most a $\delta$ fraction can.
{: .key }

Deciding whether a unique game is *fully* satisfiable is easy (fix one variable and propagate), so the statement is about near-satisfiable instances. Its importance is what it implies:

- vertex cover is hard to approximate within $2 - \epsilon$ (Khot & Regev, 2008);
- the Goemans–Williamson constant $\alpha_{\mathrm{GW}}$ is optimal for MAX-CUT (Khot, Kindler, Mossel & O'Donnell, 2007, using the Majority Is Stablest theorem of Mossel, O'Donnell & Oleszkiewicz);
- for **every** CSP, the basic SDP relaxation with an appropriate rounding achieves the optimal ratio (Raghavendra, 2008).

> **Status, December 2026.** After 24 years the conjecture has a proof. OpenAI released it on 6 October 2026, produced by an internal model and accompanied by a Lean formalization. Khot, Håstad, Minzer, Moshkovitz and others studied it, and [Moshkovitz](https://eccc.weizmann.ac.il/report/2026/353/) and [Fortnow](https://github.com/fortnow/ai-papers/blob/main/unique-games-theorem-expository.pdf) have circulated expositions. Specialists now speak of the Unique Games *Theorem*. It had not yet appeared in a refereed venue.
{: .warning }

The road there is instructive. The 2-to-2 theorem (2018) already implied that it is NP-hard to tell unique games that are about $\tfrac12$-satisfiable from those that are at most $\delta$-satisfiable, which is half of the way. On the other side, Arora, Barak & Steurer (2010) solve unique games in subexponential time $\exp(n^{\mathrm{poly}(\delta)})$, so under the Exponential Time Hypothesis, then still believed, any reduction from 3SAT had to blow up the instance size by a large polynomial, which ruled out the simplest kinds of proof. In October 2026 Fei, Minzer & Wang obtained a 4-to-1 version with perfect completeness, which is what gives the colouring result above.

### MAX-CUT hardness

MAX-CUT is NP-hard to approximate better than $\alpha_{\mathrm{GW}} \approx 0.87856$. The bound follows from the Unique Games theorem through the 2007 reduction, and OpenAI also gave a direct proof with a Lean formalization. Before 2026 the best bound assuming only P &ne; NP was $\tfrac{16}{17} \approx 0.941$ (Håstad 2001, via a gadget of Trevisan, Sorkin, Sudan & Williamson). It is a strange kind of theorem: a constant that comes out of the geometry of random hyperplanes turns out to be the exact limit of all efficient algorithms for a problem about graphs.

## Summary of Known Bounds

Minimization ratios are at least 1 and maximization ratios at most 1, except that clique is quoted as a factor lost. The hardness column assumes only P &ne; NP. **(2026)** marks bounds that rest on proofs released in autumn 2026.

| Problem | Best known algorithm | Hardness (unless P = NP) | Status |
|---|---|---|---|
| Knapsack | FPTAS | NP-hard to solve exactly | settled |
| Euclidean TSP (fixed dim.) | PTAS (Arora; Mitchell) | no FPTAS (strongly NP-hard) | settled |
| Bin packing | $3/2$; APTAS; $\mathrm{OPT} + O(\log \mathrm{OPT})$ | $3/2 - \epsilon$; $\mathrm{OPT} + c$ **(2026)** | settled (absolute ratio) |
| Metric $k$-center | 2 (farthest point) | $2 - \epsilon$ | tight |
| Vertex cover | 2 (matching, LP, primal-dual) | $2 - \epsilon$ **(2026)** | tight |
| Metric TSP | just below $1.5$ (Karlin, Klein & Oveis Gharan) | $111/110$ | wide gap |
| Metric $k$-median | $1 + 2/e + \epsilon \approx 1.74$ **(2026)** | $1 + 2/e - \epsilon$ | tight |
| Steiner tree | $\ln 4 + \epsilon \approx 1.39$ | $96/95$ | open |
| Uncapacitated facility location | 1.488 | 1.463 | nearly tight |
| MAX-E3-SAT | $7/8$ (random assignment) | $7/8 + \epsilon$ (Håstad) | tight |
| MAX-CUT | $0.87856$ (Goemans–Williamson) | $\alpha_{\mathrm{GW}} + \epsilon$ **(2026)** | tight |
| Set cover | $H_n \leq \ln n + 1$ (greedy) | $(1 - \epsilon)\ln n$ (Dinur & Steurer) | tight |
| Max clique / independent set | $O(n (\log\log n)^2 / \log^3 n)$ (Feige, 2004) | $n^{1-\epsilon}$ (Zuckerman) | essentially tight |
| General TSP (no triangle inequality) | none | no computable factor | settled |

Three regimes are visible. Problems with **approximation schemes** (knapsack, Euclidean TSP) can be solved to any accuracy. **Constant-factor** problems (vertex cover, $k$-center, MAX-CUT, MAX-3-SAT, metric TSP) have a finite threshold, now known exactly for all of these but TSP. **Strongly inapproximable** problems (set cover at $\Theta(\log n)$, clique at $n^{1-\epsilon}$) admit no good factor at all.

## Research Directions

- **Metric TSP.** Closing the gap between $111/110$ and roughly $1.5$, and determining whether the Held–Karp integrality gap is $4/3$.
- **Beyond worst case.** Worst-case ratios are pessimistic for many practical inputs. Smoothed analysis, stability and perturbation-resilience assumptions, and **learning-augmented algorithms** (algorithms that use possibly-wrong predictions, with guarantees that degrade gracefully as prediction error grows) study when better guarantees are achievable.
- **Fine-grained and parameterized approximation.** When polynomial-time approximation is hopeless, what ratios are achievable in time $f(k)\cdot n^{O(1)}$ or $2^{o(n)}$? Most lower bounds here assumed the Exponential Time Hypothesis or its gap version. With ETH [refuted in 2026](../complexity-theory/#fine-grained-and-parameterized-complexity) they need new foundations.
- **Hierarchies.** Characterizing what constant rounds of Sherali–Adams and Sum-of-Squares can achieve, and proving lower bounds for them, gives unconditional evidence of hardness within broad algorithm families.

## References

1. Williamson, D. P., & Shmoys, D. B. (2011). *The Design of Approximation Algorithms*. Cambridge University Press. (Free PDF from the authors.)
2. Vazirani, V. V. (2001). *Approximation Algorithms*. Springer.
3. Arora, S., & Barak, B. (2009). *Computational Complexity: A Modern Approach*. Cambridge University Press.
4. Arora, S., Lund, C., Motwani, R., Sudan, M., & Szegedy, M. (1998). "Proof Verification and the Hardness of Approximation Problems." *JACM* 45(3).
5. Dinur, I. (2007). "The PCP Theorem by Gap Amplification." *JACM* 54(3).
6. Håstad, J. (2001). "Some Optimal Inapproximability Results." *JACM* 48(4).
7. Goemans, M. X., & Williamson, D. P. (1995). "Improved Approximation Algorithms for Maximum Cut and Satisfiability Problems Using Semidefinite Programming." *JACM* 42(6).
8. Khot, S. (2002). "On the Power of Unique 2-Prover 1-Round Games." *STOC*.
9. Khot, S., Minzer, D., & Safra, M. (2018). "Pseudorandom Sets in Grassmann Graph Have Near-Perfect Expansion." *FOCS*.
10. Dinur, I., & Steurer, D. (2014). "Analytical Approach to Parallel Repetition." *STOC*.
11. Karlin, A. R., Klein, N., & Oveis Gharan, S. (2021). "A (Slightly) Improved Approximation Algorithm for Metric TSP." *STOC*.
12. Raghavendra, P. (2008). "Optimal Algorithms and Inapproximability Results for Every CSP?" *STOC*.
13. OpenAI (2026). "The Unique Games Theorem," with companion papers on MAX-CUT, vertex cover and $k$-median. [Preprints](https://github.com/openai/math).
14. Fei, Y., Minzer, D., & Wang, S. (2026). [arXiv:2610.12378](https://arxiv.org/abs/2610.12378). Hardness of colouring 3-colourable graphs through 4-to-1 games.

## See also

- [Complexity Theory](../complexity-theory/): P, NP and reductions, behind every hardness result here
- [Optimization](../../math/optimization.html): linear programming and duality
- [Information & Coding Theory](../information-coding-theory/): error-correcting codes, the core ingredient of PCP constructions
- [Algorithm design techniques](../../algorithms/design-techniques.html): greedy and dynamic programming for problems they solve exactly
