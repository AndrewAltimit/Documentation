---
layout: docs
title: "Topology & Geometry in Computation"
description: "Counting holes with linear algebra: how it finds shape in data, and why it proves that some distributed tasks cannot be solved."
permalink: /docs/advanced/topology-and-geometry-in-computation/
---

Topology studies what survives when a shape is stretched and bent: how many pieces it has, how many loops, how many enclosed voids. These counts can be computed with linear algebra, and they answer two questions that look unrelated. What shape does a cloud of data points have, once noise is ignored? And which coordination problems can no asynchronous distributed system ever solve?

Both answers use the same pipeline. A **simplicial complex** encodes a space as a finite list of points, edges, triangles and their higher analogues. **Homology** turns that list into vector spaces whose dimensions, the Betti numbers, count holes: $b_0$ components, $b_1$ loops, $b_2$ voids. Continuous maps become linear maps, so an impossible linear map proves an impossible continuous one. **Persistent homology** follows the holes across all scales of a data set; the **protocol complex** applies the same reasoning to the reachable states of a distributed system.

The page assumes linear algebra and a little abstract algebra (quotients). The later sections use the shared-memory model from [Distributed Systems Theory](../distributed-systems-theory/).

```mermaid
flowchart TD
    SC["Simplicial complex<br/>(combinatorial shape)"] --> CC["Chain complex<br/>boundary maps"]
    CC --> HOM["Homology<br/>H_k = ker / im"]
    HOM --> FUN["Functoriality<br/>maps induce maps on H_k"]
    FUN --> PH["Persistent homology<br/>filtration to barcode"]
    FUN --> ASC["Asynchronous computability<br/>protocol complex"]
    PH --> TDA["Topological data analysis"]
    ASC --> IMP["Impossibility and solvability results"]
```

## Topological Foundations

### What Topology Keeps and What It Forgets

Geometry keeps distances and angles. Topology discards them and keeps only what is preserved by *homeomorphisms*, which are continuous bijections with continuous inverses. A coffee mug and a doughnut are topologically the same because each has exactly one handle.

**Definition (Topological space).** A **topological space** is a set $X$ with a collection $\tau$ of subsets (the *open sets*) such that $\varnothing, X \in \tau$, $\tau$ is closed under arbitrary unions, and $\tau$ is closed under finite intersections. A map $f: X \to Y$ is **continuous** if preimages of open sets are open. $X$ and $Y$ are **homeomorphic** ($X \cong Y$) if there is a continuous bijection with continuous inverse.

Homeomorphism is too rigid to compute with directly, so applied topology works with the coarser relation of **homotopy equivalence**. Two maps $f, g: X \to Y$ are *homotopic* if one can be continuously deformed into the other. Two spaces satisfy $X \simeq Y$ if there are maps $f: X \to Y$ and $g: Y \to X$ whose composites are homotopic to the identities. Homology is a *homotopy invariant*: homotopy-equivalent spaces have isomorphic homology. We may therefore replace an awkward continuous space by any convenient combinatorial model of the same homotopy type.

### From Spaces to Invariants

Homology is a **functor**. A continuous map $f: X \to Y$ induces linear maps $f_*: H_k(X) \to H_k(Y)$ for every $k$, with $(g \circ f)_* = g_* \circ f_*$ and $(\mathrm{id})_* = \mathrm{id}$. So if no linear maps between the homologies can satisfy a required equation, no continuous map between the spaces exists. 

A classic use shows the pattern. Can a disk be continuously pushed onto its boundary circle while every boundary point stays fixed? Such a map $r$ and the inclusion $i$ of the circle would satisfy $r \circ i = \mathrm{id}$, hence $r_* \circ i_* = \mathrm{id}$ on $H_1$ of the circle, which is one-dimensional. That composite passes through $H_1$ of the disk, which is $0$, so it is also $0$. The map cannot exist. The impossibility theorems below have the same form.

## Simplicial Complexes

**Definition (Abstract simplicial complex).** Given a finite vertex set $V$, an **abstract simplicial complex** $K$ is a collection of nonempty subsets of $V$ (the **simplices**) that is closed under taking nonempty subsets: if $\sigma \in K$ and $\varnothing \neq \tau \subseteq \sigma$, then $\tau \in K$. A simplex with $k+1$ vertices is a **$k$-simplex** of **dimension** $k$, and its nonempty subsets are its **faces**.

A 0-simplex is a vertex, a 1-simplex an edge, a 2-simplex a filled triangle, and a 3-simplex a solid tetrahedron. The **geometric realization** $\lvert K\rvert$ is built by taking one standard geometric simplex for each abstract simplex and gluing them along shared faces. The result is a genuine topological space, but every invariant on this page is computed from the combinatorial list $K$ alone.

A complex need not be simplicial. **Cubical complexes** index cells by pixels or voxels and are the natural model for images and volumetric data. **Cell (CW) complexes** allow cells with arbitrary attaching maps. The homology theory below carries over to both with the appropriate boundary maps.

### Building Complexes from Data

Real input is usually a point cloud $X = \{x_1, \dots, x_n\}$ in a metric space, not a complex. Two standard constructions turn distances into a complex that depends on a scale parameter $\varepsilon$.

**Definition (Vietoris–Rips and Čech complexes).** For a finite metric space $X$ and scale $\varepsilon > 0$:

- The **Vietoris–Rips complex** $\mathrm{VR}_\varepsilon(X)$ contains a simplex $\{x_{i_0}, \dots, x_{i_k}\}$ whenever every pairwise distance satisfies $d(x_{i_a}, x_{i_b}) \le \varepsilon$. (It is the *clique complex* of the $\varepsilon$-neighborhood graph.)
- The **Čech complex** $\check{\mathrm{C}}_\varepsilon(X)$ contains $\{x_{i_0}, \dots, x_{i_k}\}$ whenever the closed balls $\bar B(x_{i_a}, \varepsilon/2)$ have a common point.

The Rips complex needs only pairwise distances, so it is cheap to build and very widely used. The Čech complex is geometrically faithful: by the **Nerve Theorem**, $\check{\mathrm{C}}_\varepsilon(X)$ is homotopy equivalent to the union of the balls. It is, however, expensive to test.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 285" role="img" aria-label="Three disks that overlap in pairs but have no common point. The Cech complex has a hollow triangle and the Rips complex a filled one">
<circle class="w1" cx="130" cy="190" r="54" fill-opacity="0.45"/>
<circle class="w1" cx="230" cy="190" r="54" fill-opacity="0.45"/>
<circle class="w1" cx="180" cy="103.4" r="54" fill-opacity="0.45"/>
<path class="s2" d="M130 190L230 190L180 103.4Z"/>
<circle class="f1" cx="130" cy="190" r="5.5"/>
<circle class="f1" cx="230" cy="190" r="5.5"/>
<circle class="f1" cx="180" cy="103.4" r="5.5"/>
<text x="180" y="24" class="th" text-anchor="middle">Čech: hollow, one loop</text>
<text x="180" y="270" class="t2" text-anchor="middle">pairs of disks meet, all three do not</text>
<circle class="w1" cx="490" cy="190" r="54" fill-opacity="0.45"/>
<circle class="w1" cx="590" cy="190" r="54" fill-opacity="0.45"/>
<circle class="w1" cx="540" cy="103.4" r="54" fill-opacity="0.45"/>
<path class="w3" d="M490 190L590 190L540 103.4Z"/>
<circle class="f1" cx="490" cy="190" r="5.5"/>
<circle class="f1" cx="590" cy="190" r="5.5"/>
<circle class="f1" cx="540" cy="103.4" r="5.5"/>
<text x="540" y="24" class="th" text-anchor="middle">Vietoris–Rips: filled, no loop</text>
<text x="540" y="270" class="t2" text-anchor="middle">pairs of disks meet, so the triangle is added</text>
</svg>
<figcaption>Three points at mutual distance 1, at scale ε = 1.08. The disks have radius 0.54 and overlap in pairs, but the centre of the triangle is 1/√3 ≈ 0.577 from each point, so a small gap remains. Čech sees the gap and Rips fills it. Once ε reaches 2/√3 ≈ 1.155 the two agree again.</figcaption>
</figure>

The two complexes interleave. In Euclidean space $\mathbb{R}^d$, Jung's theorem gives

$$\check{\mathrm{C}}_{\varepsilon}(X) \subseteq \mathrm{VR}_{\varepsilon}(X) \subseteq \check{\mathrm{C}}_{\sqrt{2}\,\varepsilon}(X),$$

and in a general metric space the right-hand factor becomes $2$. An interleaving of this kind is all persistence needs: the two complexes carry the same long-lived features, up to a bounded rescaling of $\varepsilon$.

For low-dimensional Euclidean data, the **alpha complex** is usually preferable. It is the subcomplex of the Delaunay triangulation obtained by intersecting each ball with its Voronoi cell. The Nerve Theorem still applies, so it has the same homotopy type as the Čech complex, but it has far fewer simplices.

**Worked Example: a complex on four points.** Take the four corners of a unit square, with side length $1$ and diagonal $\sqrt 2 \approx 1.41$, and build $\mathrm{VR}_\varepsilon$.

- **$\varepsilon < 1$:** four isolated vertices, so $b_0 = 4$.
- **$1 \le \varepsilon < \sqrt 2$:** the four sides become edges but the diagonals do not. $K$ is a 4-cycle with one 1-dimensional hole, so $b_0 = 1$ and $b_1 = 1$.
- **$\varepsilon \ge \sqrt 2$:** both diagonals appear, every triple is pairwise within $\varepsilon$, so all four triangles and the tetrahedron fill in. $K$ is contractible and $b_1 = 0$.

The loop is *born* at $\varepsilon = 1$ and *dies* at $\varepsilon = \sqrt 2$. Three of the four components die at $\varepsilon = 1$ when they merge, and one survives indefinitely. These birth–death pairs are exactly what persistent homology records.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 350" role="img" aria-label="Rips complex of the four corners of a unit square at three scales, and its barcode">
<circle class="f1" cx="60" cy="30" r="6"/>
<circle class="f1" cx="150" cy="30" r="6"/>
<circle class="f1" cx="60" cy="120" r="6"/>
<circle class="f1" cx="150" cy="120" r="6"/>
<text x="105" y="150" class="th" text-anchor="middle">ε &lt; 1</text>
<text x="105" y="168" class="t2" text-anchor="middle">four components</text>
<path class="s2" d="M290 30H380V120H290Z"/>
<circle class="f1" cx="290" cy="30" r="6"/>
<circle class="f1" cx="380" cy="30" r="6"/>
<circle class="f1" cx="290" cy="120" r="6"/>
<circle class="f1" cx="380" cy="120" r="6"/>
<text x="335" y="150" class="th" text-anchor="middle">1 ≤ ε &lt; √2</text>
<text x="335" y="168" class="t2" text-anchor="middle">one component, one loop</text>
<rect class="w3" x="520" y="30" width="90" height="90" rx="0"/>
<path class="edge" d="M520 30L610 120M610 30L520 120"/>
<circle class="f1" cx="520" cy="30" r="6"/>
<circle class="f1" cx="610" cy="30" r="6"/>
<circle class="f1" cx="520" cy="120" r="6"/>
<circle class="f1" cx="610" cy="120" r="6"/>
<text x="565" y="150" class="th" text-anchor="middle">ε ≥ √2</text>
<text x="565" y="168" class="t2" text-anchor="middle">the loop is filled</text>
<path class="grid" d="M410 190V322M538.4 190V322"/>
<path class="s1" d="M100 204H660" stroke-width="7"/>
<path class="s1" d="M100 219H410" stroke-width="7"/>
<path class="s1" d="M100 234H410" stroke-width="7"/>
<path class="s1" d="M100 249H410" stroke-width="7"/>
<text x="30" y="232" class="th">H₀</text>
<text x="30" y="293" class="th">H₁</text>
<path class="s2" d="M410 288H538.4"/>
<text x="668" y="208" class="th">∞</text>
<path class="axis" d="M100 322H670"/>
<text x="100" y="340" class="t2" text-anchor="middle">0</text>
<text x="410" y="340" class="t2" text-anchor="middle">1</text>
<text x="538.4" y="340" class="t2" text-anchor="middle">√2</text>
<text x="680" y="327" class="ti">ε</text>
</svg>
<figcaption>Top: the Rips complex of four square corners at three scales. Bottom: its barcode. Four components are born at 0; three die at ε = 1, when the sides connect them, and one never dies. The loop lives exactly on [1, √2).</figcaption>
</figure>

## Simplicial Homology

Homology turns a complex into a sequence of vector spaces whose dimensions count holes. We work over a field $\mathbb{F}$, most often $\mathbb{F}_2 = \mathbb{Z}/2$, which removes the need to track orientation signs. The chain groups are then vector spaces, and so are the homology groups. Over $\mathbb{Z}$, homology can also contain *torsion* (for example $H_1(\mathbb{RP}^2;\mathbb{Z}) = \mathbb{Z}/2$), which field coefficients either lose or detect depending on the characteristic.

### Chains, Boundaries, Cycles

**Definition (Chain complex).** Let $C_k(K)$ be the $\mathbb{F}$-vector space with basis the $k$-simplices of $K$. The **boundary map** $\partial_k : C_k \to C_{k-1}$ sends an oriented simplex to the alternating sum of its codimension-one faces:

$$\partial_k [v_0, v_1, \dots, v_k] = \sum_{i=0}^{k} (-1)^i [v_0, \dots, \hat v_i, \dots, v_k],$$

where $\hat v_i$ means that $v_i$ is omitted. The sequence $(C_k, \partial_k)$ is the **chain complex** of $K$.

Homology rests on one fact: a boundary has no boundary.

$$\partial_{k-1} \circ \partial_k = 0 \quad\Longleftrightarrow\quad \operatorname{im} \partial_{k} \subseteq \ker \partial_{k-1}.$$

Elements of $Z_k := \ker \partial_k$ are **cycles**, closed chains such as loops with no endpoints. Elements of $B_k := \operatorname{im}\partial_{k+1}$ are **boundaries**, cycles that bound a higher-dimensional region. Since $B_k \subseteq Z_k$, we can form the quotient.

**Definition (Homology and Betti numbers).** The **$k$-th homology group** is the quotient vector space

$$H_k(K) = Z_k / B_k = \ker \partial_k \,/\, \operatorname{im}\partial_{k+1}.$$

Its dimension is the **$k$-th Betti number** $b_k = \dim_{\mathbb F} H_k(K)$. In low dimensions, $b_0$ counts connected components, $b_1$ independent loops, and $b_2$ enclosed voids. A cycle that is *not* a boundary represents a genuine hole. Taking the quotient by $B_k$ discards holes that have been filled in.

**Worked Example: homology of a hollow triangle.** Let $K$ be the boundary of a triangle, with vertices $\{a,b,c\}$, edges $\{ab, bc, ca\}$, and no 2-simplex. Over $\mathbb{F}_2$:

- $\partial_1(ab) = a+b$, and similarly for the other edges. The chain $z = ab + bc + ca$ has $\partial_1 z = (a+b)+(b+c)+(c+a) = 0$, so $z \in Z_1$.
- There are no 2-simplices, so $B_1 = \operatorname{im}\partial_2 = 0$.
- $\partial_1$ has rank $2$ on the 3-dimensional edge space, so $\dim Z_1 = 1$ and $H_1 = Z_1 = \langle z\rangle$. This gives $b_1 = 1$, one loop.
- The figure is connected, so $b_0 = 3 - \operatorname{rank}\partial_1 = 1$.

The **Euler characteristic** provides a check: $\chi = b_0 - b_1 = 0$, which matches $\#\text{vertices} - \#\text{edges} = 3 - 3 = 0$. In general the **Euler–Poincaré formula** says $\chi = \sum_k (-1)^k b_k = \sum_k (-1)^k \,\#\{k\text{-simplices}\}$. 

### Computing Homology

Over a field, Betti numbers are determined by the ranks of the boundary matrices (rank–nullity):

$$b_k = \dim C_k - \operatorname{rank}\partial_k - \operatorname{rank}\partial_{k+1}.$$

Gaussian elimination gives each rank. When torsion matters, the Smith normal form over $\mathbb{Z}$ is used instead. Dense elimination costs $O(n^3)$ in the number of simplices $n$, and matrix-multiplication-time algorithms reach $O(n^\omega)$. In practice the boundary matrices are extremely sparse, and persistence uses a column-reduction algorithm designed for filtrations, described below.

**Cohomology** is the dual theory: cochains $C^k = \operatorname{Hom}(C_k, \mathbb F)$ with the transposed coboundary $\delta^k$. Over a field it has the same Betti numbers. Its extra structure (the cup product) and its better computational behavior on Rips filtrations are the reasons Ripser computes persistent *co*homology.

## Persistent Homology and TDA

Single-scale homology forces a choice of $\varepsilon$. If it is too small, the complex is a set of isolated points. If it is too large, everything merges into one solid simplex. **Persistent homology** avoids the choice by computing homology at all scales at once and recording when each feature is born and when it dies.

{% include lab.html id="persistent-homology" title="Growing disks and the barcode" caption="Drag the scale (or the line in the barcode) and watch components merge and loops open and fill. The orange cycle is a representative of the loop whose bar is currently crossed. Drag one point of the noisy circle into the middle: the long bar shortens a great deal, because Rips persistence is sensitive to outliers. Then compare the random points, where no loop bar is much longer than the rest." %}

### Filtrations and the Persistence Module

**Definition (Filtration and persistence module).** A **filtration** of $K$ is a nested family of subcomplexes indexed by a scale parameter:

$$\varnothing = K_0 \subseteq K_1 \subseteq \cdots \subseteq K_N = K.$$

Applying $H_k(-;\mathbb F)$ and the maps induced by inclusion gives a **persistence module**, a sequence of vector spaces connected by linear maps:

$$H_k(K_0) \to H_k(K_1) \to \cdots \to H_k(K_N).$$

For $i \le j$, the map $H_k(K_i) \to H_k(K_j)$ records which homology classes survive from scale $i$ to scale $j$.

A class is **born** at the first index where it appears. It **dies** at the first index where it becomes a boundary or merges into an older class (the *elder rule*: when two classes merge, the younger one dies). The **persistence** of a feature is $\text{death} - \text{birth}$.

**Structure Theorem (decomposition into intervals).** Over a field, a pointwise finite-dimensional persistence module indexed by a totally ordered set decomposes **uniquely**, up to isomorphism and reordering, as a direct sum of *interval modules* $\mathbb{I}[b, d)$. Each interval module is $\mathbb F$ on $[b,d)$ and zero elsewhere, with identity maps inside the interval. Each interval is one **bar**, and the multiset of bars is a complete invariant of the module. (Zomorodian and Carlsson, 2005, for finite filtrations; Crawley-Boevey, 2015, in general.)

The collection of bars is the **barcode**. Plotting each bar as a point $(b,d)$ gives the equivalent **persistence diagram**. Long bars, whose points lie far from the diagonal $b=d$, are robust topological features. Short bars are usually noise.

**Worked Example: a noisy circle.** Sample $200$ points near the unit circle with small radial jitter and build the Vietoris–Rips filtration.

- **$H_0$:** at $\varepsilon=0$ there are 200 components. They merge quickly as $\varepsilon$ grows, so the $H_0$ barcode is one infinite bar (the connected circle) plus 199 short ones.
- **$H_1$:** a single long bar appears once $\varepsilon$ is large enough to bridge the widest gap in the ring, here at $0.17$. It dies when triangles span the middle. For a perfect unit circle that happens at $\sqrt 3 \approx 1.73$, the side of an inscribed equilateral triangle; with noise the inner points allow a smaller triangle, and here the bar ends at $1.58$. That bar is the circle's loop.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 380" role="img" aria-label="Persistence diagram of 200 noisy points on a circle. One loop point stands far above the diagonal; every other point is close to it or to the origin">
<path class="grid" d="M70 30V330M70 330H370"/>
<text x="70" y="348" class="t2" text-anchor="middle">0</text>
<text x="62" y="334" class="t2" text-anchor="end">0</text>
<path class="grid" d="M153.3 30V330M70 246.7H370"/>
<text x="153.3" y="348" class="t2" text-anchor="middle">0.5</text>
<text x="62" y="250.7" class="t2" text-anchor="end">0.5</text>
<path class="grid" d="M236.7 30V330M70 163.3H370"/>
<text x="236.7" y="348" class="t2" text-anchor="middle">1</text>
<text x="62" y="167.3" class="t2" text-anchor="end">1</text>
<path class="grid" d="M320 30V330M70 80H370"/>
<text x="320" y="348" class="t2" text-anchor="middle">1.5</text>
<text x="62" y="84" class="t2" text-anchor="end">1.5</text>
<path class="box" d="M70 330L370 30L70 30Z" fill-opacity="0"/>
<path class="axis" d="M70 330H370M70 330V30"/>
<circle class="f1" cx="70" cy="329.5" r="2.6"/>
<circle class="f1" cx="70" cy="329.2" r="2.6"/>
<circle class="f1" cx="70" cy="328.9" r="2.6"/>
<circle class="f1" cx="70" cy="328.2" r="2.6"/>
<circle class="f1" cx="70" cy="328.1" r="2.6"/>
<circle class="f1" cx="70" cy="328.1" r="2.6"/>
<circle class="f1" cx="70" cy="328.1" r="2.6"/>
<circle class="f1" cx="70" cy="327.8" r="2.6"/>
<circle class="f1" cx="70" cy="327.6" r="2.6"/>
<circle class="f1" cx="70" cy="327.5" r="2.6"/>
<circle class="f1" cx="70" cy="327.4" r="2.6"/>
<circle class="f1" cx="70" cy="327.4" r="2.6"/>
<circle class="f1" cx="70" cy="327.1" r="2.6"/>
<circle class="f1" cx="70" cy="327.1" r="2.6"/>
<circle class="f1" cx="70" cy="327" r="2.6"/>
<circle class="f1" cx="70" cy="327" r="2.6"/>
<circle class="f1" cx="70" cy="327" r="2.6"/>
<circle class="f1" cx="70" cy="327" r="2.6"/>
<circle class="f1" cx="70" cy="326.9" r="2.6"/>
<circle class="f1" cx="70" cy="326.8" r="2.6"/>
<circle class="f1" cx="70" cy="326.8" r="2.6"/>
<circle class="f1" cx="70" cy="326.7" r="2.6"/>
<circle class="f1" cx="70" cy="326.6" r="2.6"/>
<circle class="f1" cx="70" cy="326.6" r="2.6"/>
<circle class="f1" cx="70" cy="326.3" r="2.6"/>
<circle class="f1" cx="70" cy="326.3" r="2.6"/>
<circle class="f1" cx="70" cy="326.1" r="2.6"/>
<circle class="f1" cx="70" cy="326" r="2.6"/>
<circle class="f1" cx="70" cy="325.8" r="2.6"/>
<circle class="f1" cx="70" cy="325.6" r="2.6"/>
<circle class="f1" cx="70" cy="325.6" r="2.6"/>
<circle class="f1" cx="70" cy="325.5" r="2.6"/>
<circle class="f1" cx="70" cy="325.4" r="2.6"/>
<circle class="f1" cx="70" cy="325.2" r="2.6"/>
<circle class="f1" cx="70" cy="325.2" r="2.6"/>
<circle class="f1" cx="70" cy="325.1" r="2.6"/>
<circle class="f1" cx="70" cy="325.1" r="2.6"/>
<circle class="f1" cx="70" cy="324.9" r="2.6"/>
<circle class="f1" cx="70" cy="324.9" r="2.6"/>
<circle class="f1" cx="70" cy="324.8" r="2.6"/>
<circle class="f1" cx="70" cy="324.8" r="2.6"/>
<circle class="f1" cx="70" cy="324.7" r="2.6"/>
<circle class="f1" cx="70" cy="324.7" r="2.6"/>
<circle class="f1" cx="70" cy="324.6" r="2.6"/>
<circle class="f1" cx="70" cy="324.5" r="2.6"/>
<circle class="f1" cx="70" cy="324.5" r="2.6"/>
<circle class="f1" cx="70" cy="324.5" r="2.6"/>
<circle class="f1" cx="70" cy="324.4" r="2.6"/>
<circle class="f1" cx="70" cy="324.3" r="2.6"/>
<circle class="f1" cx="70" cy="324.3" r="2.6"/>
<circle class="f1" cx="70" cy="324.1" r="2.6"/>
<circle class="f1" cx="70" cy="324.1" r="2.6"/>
<circle class="f1" cx="70" cy="324.1" r="2.6"/>
<circle class="f1" cx="70" cy="324" r="2.6"/>
<circle class="f1" cx="70" cy="323.9" r="2.6"/>
<circle class="f1" cx="70" cy="323.8" r="2.6"/>
<circle class="f1" cx="70" cy="323.7" r="2.6"/>
<circle class="f1" cx="70" cy="323.7" r="2.6"/>
<circle class="f1" cx="70" cy="323.7" r="2.6"/>
<circle class="f1" cx="70" cy="323.5" r="2.6"/>
<circle class="f1" cx="70" cy="323.4" r="2.6"/>
<circle class="f1" cx="70" cy="323.4" r="2.6"/>
<circle class="f1" cx="70" cy="323.4" r="2.6"/>
<circle class="f1" cx="70" cy="323.4" r="2.6"/>
<circle class="f1" cx="70" cy="323.3" r="2.6"/>
<circle class="f1" cx="70" cy="323.2" r="2.6"/>
<circle class="f1" cx="70" cy="323.2" r="2.6"/>
<circle class="f1" cx="70" cy="323.1" r="2.6"/>
<circle class="f1" cx="70" cy="323" r="2.6"/>
<circle class="f1" cx="70" cy="323" r="2.6"/>
<circle class="f1" cx="70" cy="322.9" r="2.6"/>
<circle class="f1" cx="70" cy="322.9" r="2.6"/>
<circle class="f1" cx="70" cy="322.8" r="2.6"/>
<circle class="f1" cx="70" cy="322.8" r="2.6"/>
<circle class="f1" cx="70" cy="322.7" r="2.6"/>
<circle class="f1" cx="70" cy="322.6" r="2.6"/>
<circle class="f1" cx="70" cy="322.6" r="2.6"/>
<circle class="f1" cx="70" cy="322.5" r="2.6"/>
<circle class="f1" cx="70" cy="322.5" r="2.6"/>
<circle class="f1" cx="70" cy="322.4" r="2.6"/>
<circle class="f1" cx="70" cy="322.3" r="2.6"/>
<circle class="f1" cx="70" cy="322.2" r="2.6"/>
<circle class="f1" cx="70" cy="322.2" r="2.6"/>
<circle class="f1" cx="70" cy="322" r="2.6"/>
<circle class="f1" cx="70" cy="321.9" r="2.6"/>
<circle class="f1" cx="70" cy="321.9" r="2.6"/>
<circle class="f1" cx="70" cy="321.8" r="2.6"/>
<circle class="f1" cx="70" cy="321.7" r="2.6"/>
<circle class="f1" cx="70" cy="321.7" r="2.6"/>
<circle class="f1" cx="70" cy="321.7" r="2.6"/>
<circle class="f1" cx="70" cy="321.7" r="2.6"/>
<circle class="f1" cx="70" cy="321.6" r="2.6"/>
<circle class="f1" cx="70" cy="321.6" r="2.6"/>
<circle class="f1" cx="70" cy="321.6" r="2.6"/>
<circle class="f1" cx="70" cy="321.4" r="2.6"/>
<circle class="f1" cx="70" cy="321.4" r="2.6"/>
<circle class="f1" cx="70" cy="321.3" r="2.6"/>
<circle class="f1" cx="70" cy="321.3" r="2.6"/>
<circle class="f1" cx="70" cy="321.3" r="2.6"/>
<circle class="f1" cx="70" cy="321.2" r="2.6"/>
<circle class="f1" cx="70" cy="321.2" r="2.6"/>
<circle class="f1" cx="70" cy="321.2" r="2.6"/>
<circle class="f1" cx="70" cy="321.1" r="2.6"/>
<circle class="f1" cx="70" cy="321.1" r="2.6"/>
<circle class="f1" cx="70" cy="321" r="2.6"/>
<circle class="f1" cx="70" cy="320.9" r="2.6"/>
<circle class="f1" cx="70" cy="320.7" r="2.6"/>
<circle class="f1" cx="70" cy="320.7" r="2.6"/>
<circle class="f1" cx="70" cy="320.7" r="2.6"/>
<circle class="f1" cx="70" cy="320.6" r="2.6"/>
<circle class="f1" cx="70" cy="320.6" r="2.6"/>
<circle class="f1" cx="70" cy="320.5" r="2.6"/>
<circle class="f1" cx="70" cy="320.5" r="2.6"/>
<circle class="f1" cx="70" cy="320.4" r="2.6"/>
<circle class="f1" cx="70" cy="320.4" r="2.6"/>
<circle class="f1" cx="70" cy="320.4" r="2.6"/>
<circle class="f1" cx="70" cy="320.3" r="2.6"/>
<circle class="f1" cx="70" cy="320" r="2.6"/>
<circle class="f1" cx="70" cy="319.9" r="2.6"/>
<circle class="f1" cx="70" cy="319.8" r="2.6"/>
<circle class="f1" cx="70" cy="319.8" r="2.6"/>
<circle class="f1" cx="70" cy="319.7" r="2.6"/>
<circle class="f1" cx="70" cy="319.7" r="2.6"/>
<circle class="f1" cx="70" cy="319.7" r="2.6"/>
<circle class="f1" cx="70" cy="319.6" r="2.6"/>
<circle class="f1" cx="70" cy="319.6" r="2.6"/>
<circle class="f1" cx="70" cy="319.6" r="2.6"/>
<circle class="f1" cx="70" cy="319.6" r="2.6"/>
<circle class="f1" cx="70" cy="319.5" r="2.6"/>
<circle class="f1" cx="70" cy="319.4" r="2.6"/>
<circle class="f1" cx="70" cy="319.1" r="2.6"/>
<circle class="f1" cx="70" cy="319.1" r="2.6"/>
<circle class="f1" cx="70" cy="318.8" r="2.6"/>
<circle class="f1" cx="70" cy="318.8" r="2.6"/>
<circle class="f1" cx="70" cy="318.8" r="2.6"/>
<circle class="f1" cx="70" cy="318.7" r="2.6"/>
<circle class="f1" cx="70" cy="318.7" r="2.6"/>
<circle class="f1" cx="70" cy="318.6" r="2.6"/>
<circle class="f1" cx="70" cy="318.6" r="2.6"/>
<circle class="f1" cx="70" cy="318.5" r="2.6"/>
<circle class="f1" cx="70" cy="318.3" r="2.6"/>
<circle class="f1" cx="70" cy="318.2" r="2.6"/>
<circle class="f1" cx="70" cy="318.2" r="2.6"/>
<circle class="f1" cx="70" cy="318" r="2.6"/>
<circle class="f1" cx="70" cy="317.9" r="2.6"/>
<circle class="f1" cx="70" cy="317.9" r="2.6"/>
<circle class="f1" cx="70" cy="317.8" r="2.6"/>
<circle class="f1" cx="70" cy="317.8" r="2.6"/>
<circle class="f1" cx="70" cy="317.8" r="2.6"/>
<circle class="f1" cx="70" cy="317.7" r="2.6"/>
<circle class="f1" cx="70" cy="317.5" r="2.6"/>
<circle class="f1" cx="70" cy="317.4" r="2.6"/>
<circle class="f1" cx="70" cy="317.3" r="2.6"/>
<circle class="f1" cx="70" cy="317.3" r="2.6"/>
<circle class="f1" cx="70" cy="317.2" r="2.6"/>
<circle class="f1" cx="70" cy="317" r="2.6"/>
<circle class="f1" cx="70" cy="316.9" r="2.6"/>
<circle class="f1" cx="70" cy="316.9" r="2.6"/>
<circle class="f1" cx="70" cy="316.7" r="2.6"/>
<circle class="f1" cx="70" cy="316.6" r="2.6"/>
<circle class="f1" cx="70" cy="316.5" r="2.6"/>
<circle class="f1" cx="70" cy="316.5" r="2.6"/>
<circle class="f1" cx="70" cy="316.5" r="2.6"/>
<circle class="f1" cx="70" cy="316.4" r="2.6"/>
<circle class="f1" cx="70" cy="316.2" r="2.6"/>
<circle class="f1" cx="70" cy="316.1" r="2.6"/>
<circle class="f1" cx="70" cy="316.1" r="2.6"/>
<circle class="f1" cx="70" cy="316" r="2.6"/>
<circle class="f1" cx="70" cy="315.9" r="2.6"/>
<circle class="f1" cx="70" cy="315.9" r="2.6"/>
<circle class="f1" cx="70" cy="315.9" r="2.6"/>
<circle class="f1" cx="70" cy="315.6" r="2.6"/>
<circle class="f1" cx="70" cy="315.6" r="2.6"/>
<circle class="f1" cx="70" cy="315.5" r="2.6"/>
<circle class="f1" cx="70" cy="315.5" r="2.6"/>
<circle class="f1" cx="70" cy="315.2" r="2.6"/>
<circle class="f1" cx="70" cy="314.7" r="2.6"/>
<circle class="f1" cx="70" cy="314.7" r="2.6"/>
<circle class="f1" cx="70" cy="314.5" r="2.6"/>
<circle class="f1" cx="70" cy="314.4" r="2.6"/>
<circle class="f1" cx="70" cy="314.4" r="2.6"/>
<circle class="f1" cx="70" cy="313.8" r="2.6"/>
<circle class="f1" cx="70" cy="312.8" r="2.6"/>
<circle class="f1" cx="70" cy="312.5" r="2.6"/>
<circle class="f1" cx="70" cy="312.5" r="2.6"/>
<circle class="f1" cx="70" cy="312.4" r="2.6"/>
<circle class="f1" cx="70" cy="312.1" r="2.6"/>
<circle class="f1" cx="70" cy="312.1" r="2.6"/>
<circle class="f1" cx="70" cy="311.7" r="2.6"/>
<circle class="f1" cx="70" cy="310.4" r="2.6"/>
<circle class="f1" cx="70" cy="309.6" r="2.6"/>
<circle class="f1" cx="70" cy="309" r="2.6"/>
<circle class="f1" cx="70" cy="309" r="2.6"/>
<circle class="f1" cx="70" cy="309" r="2.6"/>
<circle class="f1" cx="70" cy="308.8" r="2.6"/>
<circle class="f1" cx="70" cy="308.4" r="2.6"/>
<circle class="f1" cx="70" cy="307.3" r="2.6"/>
<circle class="f1" cx="70" cy="305.4" r="2.6"/>
<circle class="f1" cx="70" cy="301" r="2.6"/>
<circle class="f2" cx="101.2" cy="296.8" r="3.4"/>
<circle class="f2" cx="98.3" cy="67" r="7"/>
<circle class="f2" cx="92.4" cy="306" r="3.4"/>
<circle class="f2" cx="90.6" cy="305.3" r="3.4"/>
<circle class="f2" cx="90.5" cy="309.2" r="3.4"/>
<circle class="f2" cx="90.3" cy="308.4" r="3.4"/>
<circle class="f2" cx="90.1" cy="306.2" r="3.4"/>
<circle class="f2" cx="89.7" cy="304.6" r="3.4"/>
<circle class="f2" cx="88.8" cy="308.2" r="3.4"/>
<circle class="f2" cx="87.1" cy="311.3" r="3.4"/>
<circle class="f2" cx="86.3" cy="309.2" r="3.4"/>
<circle class="f2" cx="85.1" cy="314.5" r="3.4"/>
<circle class="f2" cx="81.6" cy="315.7" r="3.4"/>
<circle class="f2" cx="81.3" cy="318.4" r="3.4"/>
<circle class="f2" cx="81.1" cy="318.8" r="3.4"/>
<circle class="f2" cx="81.1" cy="318.7" r="3.4"/>
<circle class="f2" cx="80" cy="317.5" r="3.4"/>
<text x="220" y="370" class="t2" text-anchor="middle">birth</text>
<text x="70" y="20" class="t2">death</text>
<text x="112.3" y="72" class="th">the circle: [0.17, 1.58)</text>
<text x="430" y="120" class="t2">H₀: 199 finite bars, all born at 0</text>
<circle class="f1" cx="418" cy="116" r="4"/>
<text x="430" y="148" class="t2">H₁: 17 bars, one of them long</text>
<circle class="f2" cx="418" cy="144" r="4"/>
<text x="410" y="200" class="t2">Distance above the diagonal</text>
<text x="410" y="218" class="t2">is the length of the bar.</text>
<text x="410" y="246" class="t2">Second-longest loop: 0.03</text>
</svg>
<figcaption>Persistence diagram computed by the listing under Computation and Tooling (Ripser, 200 points, 5% radial noise). One H₁ point stands far from the diagonal. By the stability theorem, moving every sample by at most δ moves no point of this diagram by more than 2δ in either coordinate, so the gap cannot close until the noise is comparable to the circle itself.</figcaption>
</figure>

The gap between the one long bar and the short ones is what TDA relies on: **persistence ranks features by lifetime**, which separates signal from sampling noise without a hand-picked scale. Lifetime is not the same as importance, though. In some applications the many short bars carry the information, as a measure of texture or curvature.

### The Stability Theorem

Persistence would be of little use if a tiny perturbation of the data could scramble the diagram. The **stability theorem** rules this out. Diagrams are compared with the **bottleneck distance** $W_\infty(D_1, D_2)$: the smallest $\delta$ for which there is a bijection between the points of $D_1$ and $D_2$ that moves every point by at most $\delta$ in the $\ell^\infty$ norm. Points may be matched to the diagonal.

**Stability Theorem (Cohen-Steiner–Edelsbrunner–Harer, 2007).** If $f, g: \lvert K\rvert \to \mathbb{R}$ are tame functions whose sublevel-set filtrations have persistence diagrams $D_f, D_g$, then

$$W_\infty(D_f, D_g) \le \lVert f - g \rVert_\infty.$$

For point clouds (Chazal–de Silva–Oudot, 2014), the Rips diagrams of two finite metric spaces satisfy $W_\infty \le 2\, d_{GH}(X,Y)$ in the diameter convention used here, where $d_{GH}$ is the Gromov–Hausdorff distance. The Hausdorff distance between two samples of the same space bounds $d_{GH}$. Persistence is therefore **Lipschitz**: a small perturbation of the input produces a small change in the diagram, so short bars stay short. The bound uses the worst single point, which is why one outlier in the middle of a circle can do real damage; density-aware filtrations and multiparameter persistence address this.

Stability is the property that justifies statistics on diagrams. It allows confidence sets, bootstrap bands that separate significant bars from noise, and the use of diagrams as inputs to learning algorithms.

### The Persistence Algorithm

The **standard algorithm** computes the barcode by reducing the *filtered boundary matrix* $D$, whose rows and columns are ordered by the time each simplex enters the filtration. Columns are processed left to right. Each column is reduced by adding earlier columns until its lowest nonzero entry, $\mathrm{low}(j)$, is not shared with any earlier column. After reduction:

- a column that becomes zero belongs to a **positive** simplex, which creates a cycle (a birth);
- a nonzero column $j$ with $\mathrm{low}(j) = i$ belongs to a **negative** simplex, which kills the class born at simplex $i$. This gives the bar $[t_i, t_j)$;
- a positive simplex that is never paired gives an infinite bar.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 305" role="img" aria-label="The seven by seven boundary matrix of a filled triangle before and after column reduction. Pivots pair b with ab, c with bc, and ca with abc">
<defs><marker id="tp-red" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<text x="30" y="20" class="th">Boundary matrix, in order of entry</text>
<text x="77" y="48" class="tm" text-anchor="middle">a</text>
<text x="50" y="77" class="tm" text-anchor="end">a</text>
<text x="111" y="48" class="tm" text-anchor="middle">b</text>
<text x="50" y="111" class="tm" text-anchor="end">b</text>
<text x="145" y="48" class="tm" text-anchor="middle">c</text>
<text x="50" y="145" class="tm" text-anchor="end">c</text>
<text x="179" y="48" class="tm" text-anchor="middle">ab</text>
<text x="50" y="179" class="tm" text-anchor="end">ab</text>
<text x="213" y="48" class="tm" text-anchor="middle">bc</text>
<text x="50" y="213" class="tm" text-anchor="end">bc</text>
<text x="247" y="48" class="tm" text-anchor="middle">ca</text>
<text x="50" y="247" class="tm" text-anchor="end">ca</text>
<text x="281" y="48" class="tm" text-anchor="middle">abc</text>
<text x="50" y="281" class="tm" text-anchor="end">abc</text>
<rect class="box" x="60" y="55" width="34" height="34" rx="0"/>
<rect class="box" x="60" y="89" width="34" height="34" rx="0"/>
<rect class="box" x="60" y="123" width="34" height="34" rx="0"/>
<rect class="box" x="60" y="157" width="34" height="34" rx="0"/>
<rect class="box" x="60" y="191" width="34" height="34" rx="0"/>
<rect class="box" x="60" y="225" width="34" height="34" rx="0"/>
<rect class="box" x="60" y="259" width="34" height="34" rx="0"/>
<rect class="box" x="94" y="55" width="34" height="34" rx="0"/>
<rect class="box" x="94" y="89" width="34" height="34" rx="0"/>
<rect class="box" x="94" y="123" width="34" height="34" rx="0"/>
<rect class="box" x="94" y="157" width="34" height="34" rx="0"/>
<rect class="box" x="94" y="191" width="34" height="34" rx="0"/>
<rect class="box" x="94" y="225" width="34" height="34" rx="0"/>
<rect class="box" x="94" y="259" width="34" height="34" rx="0"/>
<rect class="box" x="128" y="55" width="34" height="34" rx="0"/>
<rect class="box" x="128" y="89" width="34" height="34" rx="0"/>
<rect class="box" x="128" y="123" width="34" height="34" rx="0"/>
<rect class="box" x="128" y="157" width="34" height="34" rx="0"/>
<rect class="box" x="128" y="191" width="34" height="34" rx="0"/>
<rect class="box" x="128" y="225" width="34" height="34" rx="0"/>
<rect class="box" x="128" y="259" width="34" height="34" rx="0"/>
<rect class="box" x="162" y="55" width="34" height="34" rx="0"/>
<text x="179" y="77" class="th" text-anchor="middle">1</text>
<rect class="box" x="162" y="89" width="34" height="34" rx="0"/>
<text x="179" y="111" class="th" text-anchor="middle">1</text>
<rect class="box" x="162" y="123" width="34" height="34" rx="0"/>
<rect class="box" x="162" y="157" width="34" height="34" rx="0"/>
<rect class="box" x="162" y="191" width="34" height="34" rx="0"/>
<rect class="box" x="162" y="225" width="34" height="34" rx="0"/>
<rect class="box" x="162" y="259" width="34" height="34" rx="0"/>
<rect class="box" x="196" y="55" width="34" height="34" rx="0"/>
<rect class="box" x="196" y="89" width="34" height="34" rx="0"/>
<text x="213" y="111" class="th" text-anchor="middle">1</text>
<rect class="box" x="196" y="123" width="34" height="34" rx="0"/>
<text x="213" y="145" class="th" text-anchor="middle">1</text>
<rect class="box" x="196" y="157" width="34" height="34" rx="0"/>
<rect class="box" x="196" y="191" width="34" height="34" rx="0"/>
<rect class="box" x="196" y="225" width="34" height="34" rx="0"/>
<rect class="box" x="196" y="259" width="34" height="34" rx="0"/>
<rect class="box" x="230" y="55" width="34" height="34" rx="0"/>
<text x="247" y="77" class="th" text-anchor="middle">1</text>
<rect class="box" x="230" y="89" width="34" height="34" rx="0"/>
<rect class="box" x="230" y="123" width="34" height="34" rx="0"/>
<text x="247" y="145" class="th" text-anchor="middle">1</text>
<rect class="box" x="230" y="157" width="34" height="34" rx="0"/>
<rect class="box" x="230" y="191" width="34" height="34" rx="0"/>
<rect class="box" x="230" y="225" width="34" height="34" rx="0"/>
<rect class="box" x="230" y="259" width="34" height="34" rx="0"/>
<rect class="box" x="264" y="55" width="34" height="34" rx="0"/>
<rect class="box" x="264" y="89" width="34" height="34" rx="0"/>
<rect class="box" x="264" y="123" width="34" height="34" rx="0"/>
<rect class="box" x="264" y="157" width="34" height="34" rx="0"/>
<text x="281" y="179" class="th" text-anchor="middle">1</text>
<rect class="box" x="264" y="191" width="34" height="34" rx="0"/>
<text x="281" y="213" class="th" text-anchor="middle">1</text>
<rect class="box" x="264" y="225" width="34" height="34" rx="0"/>
<text x="281" y="247" class="th" text-anchor="middle">1</text>
<rect class="box" x="264" y="259" width="34" height="34" rx="0"/>
<text x="400" y="20" class="th">After reduction, with pivots</text>
<text x="447" y="48" class="tm" text-anchor="middle">a</text>
<text x="420" y="77" class="tm" text-anchor="end">a</text>
<text x="481" y="48" class="tm" text-anchor="middle">b</text>
<text x="420" y="111" class="tm" text-anchor="end">b</text>
<text x="515" y="48" class="tm" text-anchor="middle">c</text>
<text x="420" y="145" class="tm" text-anchor="end">c</text>
<text x="549" y="48" class="tm" text-anchor="middle">ab</text>
<text x="420" y="179" class="tm" text-anchor="end">ab</text>
<text x="583" y="48" class="tm" text-anchor="middle">bc</text>
<text x="420" y="213" class="tm" text-anchor="end">bc</text>
<text x="617" y="48" class="tm" text-anchor="middle">ca</text>
<text x="420" y="247" class="tm" text-anchor="end">ca</text>
<text x="651" y="48" class="tm" text-anchor="middle">abc</text>
<text x="420" y="281" class="tm" text-anchor="end">abc</text>
<rect class="box" x="430" y="55" width="34" height="34" rx="0"/>
<rect class="box" x="430" y="89" width="34" height="34" rx="0"/>
<rect class="box" x="430" y="123" width="34" height="34" rx="0"/>
<rect class="box" x="430" y="157" width="34" height="34" rx="0"/>
<rect class="box" x="430" y="191" width="34" height="34" rx="0"/>
<rect class="box" x="430" y="225" width="34" height="34" rx="0"/>
<rect class="box" x="430" y="259" width="34" height="34" rx="0"/>
<rect class="box" x="464" y="55" width="34" height="34" rx="0"/>
<rect class="box" x="464" y="89" width="34" height="34" rx="0"/>
<rect class="box" x="464" y="123" width="34" height="34" rx="0"/>
<rect class="box" x="464" y="157" width="34" height="34" rx="0"/>
<rect class="box" x="464" y="191" width="34" height="34" rx="0"/>
<rect class="box" x="464" y="225" width="34" height="34" rx="0"/>
<rect class="box" x="464" y="259" width="34" height="34" rx="0"/>
<rect class="box" x="498" y="55" width="34" height="34" rx="0"/>
<rect class="box" x="498" y="89" width="34" height="34" rx="0"/>
<rect class="box" x="498" y="123" width="34" height="34" rx="0"/>
<rect class="box" x="498" y="157" width="34" height="34" rx="0"/>
<rect class="box" x="498" y="191" width="34" height="34" rx="0"/>
<rect class="box" x="498" y="225" width="34" height="34" rx="0"/>
<rect class="box" x="498" y="259" width="34" height="34" rx="0"/>
<rect class="box" x="532" y="55" width="34" height="34" rx="0"/>
<text x="549" y="77" class="th" text-anchor="middle">1</text>
<rect class="box" x="532" y="89" width="34" height="34" rx="0"/>
<rect class="box" x="532" y="123" width="34" height="34" rx="0"/>
<rect class="box" x="532" y="157" width="34" height="34" rx="0"/>
<rect class="box" x="532" y="191" width="34" height="34" rx="0"/>
<rect class="box" x="532" y="225" width="34" height="34" rx="0"/>
<rect class="box" x="532" y="259" width="34" height="34" rx="0"/>
<rect class="box" x="566" y="55" width="34" height="34" rx="0"/>
<rect class="box" x="566" y="89" width="34" height="34" rx="0"/>
<text x="583" y="111" class="th" text-anchor="middle">1</text>
<rect class="box" x="566" y="123" width="34" height="34" rx="0"/>
<rect class="box" x="566" y="157" width="34" height="34" rx="0"/>
<rect class="box" x="566" y="191" width="34" height="34" rx="0"/>
<rect class="box" x="566" y="225" width="34" height="34" rx="0"/>
<rect class="box" x="566" y="259" width="34" height="34" rx="0"/>
<rect class="box" x="600" y="55" width="34" height="34" rx="0"/>
<rect class="box" x="600" y="89" width="34" height="34" rx="0"/>
<rect class="box" x="600" y="123" width="34" height="34" rx="0"/>
<rect class="box" x="600" y="157" width="34" height="34" rx="0"/>
<rect class="box" x="600" y="191" width="34" height="34" rx="0"/>
<rect class="box" x="600" y="225" width="34" height="34" rx="0"/>
<rect class="box" x="600" y="259" width="34" height="34" rx="0"/>
<rect class="box" x="634" y="55" width="34" height="34" rx="0"/>
<rect class="box" x="634" y="89" width="34" height="34" rx="0"/>
<rect class="box" x="634" y="123" width="34" height="34" rx="0"/>
<rect class="box" x="634" y="157" width="34" height="34" rx="0"/>
<text x="651" y="179" class="th" text-anchor="middle">1</text>
<rect class="box" x="634" y="191" width="34" height="34" rx="0"/>
<text x="651" y="213" class="th" text-anchor="middle">1</text>
<rect class="box" x="634" y="225" width="34" height="34" rx="0"/>
<rect class="box" x="634" y="259" width="34" height="34" rx="0"/>
<rect class="hot" x="532" y="89" width="34" height="34" rx="0"/>
<text x="549" y="111" class="th" text-anchor="middle">1</text>
<rect class="hot" x="566" y="123" width="34" height="34" rx="0"/>
<text x="583" y="145" class="th" text-anchor="middle">1</text>
<rect class="hot" x="634" y="225" width="34" height="34" rx="0"/>
<text x="651" y="247" class="th" text-anchor="middle">1</text>
<text x="340" y="150" class="t2" text-anchor="middle">add bc,</text>
<text x="340" y="167" class="t2" text-anchor="middle">then ab,</text>
<text x="340" y="184" class="t2" text-anchor="middle">to column ca</text>
<path class="edge" d="M305 198H378" marker-end="url(#tp-red)"/>
</svg>
<figcaption>Reduction for a triangle whose simplices enter in the order a, b, c, ab, bc, ca, abc. Column ca shares its lowest 1 with bc; adding bc and then ab empties it, so ca creates a loop, ab + bc + ca. The pivots pair b with ab, c with bc, and the loop born at ca with abc, which fills it. Vertex a is never paired: it is the component that lives forever.</figcaption>
</figure>

```python
import numpy as np

def persistence_pairs(D):
    """Standard persistence reduction over F2.

    D: square 0/1 NumPy array, the filtered boundary matrix, with
       rows and columns in filtration order. It is modified in place.
    Returns (pairs, essential): birth-death simplex index pairs and the
    indices of simplices that create classes which never die.
    """
    n = D.shape[1]
    low_to_col = {}                       # pivot row -> column that owns it
    pairs = []
    for j in range(n):
        while D[:, j].any():
            low = np.flatnonzero(D[:, j])[-1]
            k = low_to_col.get(low)
            if k is None:
                low_to_col[low] = j       # simplex `low` is born, `j` kills it
                pairs.append((low, j))
                break
            D[:, j] ^= D[:, k]            # add the earlier column (mod 2)
    paired = {i for p in pairs for i in p}
    essential = [j for j in range(n) if j not in paired and not D[:, j].any()]
    return pairs, essential

# The filled triangle of the figure: a, b, c, ab, bc, ca, abc
D = np.zeros((7, 7), dtype=np.uint8)
for col, faces in {3: (0, 1), 4: (1, 2), 5: (0, 2), 6: (3, 4, 5)}.items():
    D[list(faces), col] = 1
pairs, essential = persistence_pairs(D)
assert [(int(i), j) for i, j in pairs] == [(1, 3), (2, 4), (5, 6)] and essential == [0]
```

The worst case is cubic in the number of simplices. Real complexes are sparse, however, and production implementations (PHAT, Ripser, GUDHI) add further optimizations. **Clearing** (the twist) skips columns already known to reduce to zero. **Apparent pairs** are read off without any reduction. Computing **cohomology** makes clearing far more effective on Rips filtrations. Together these make very large Rips filtrations practical on one machine.

### Applications of TDA

- **Shape of data.** Recovering loops, voids, and branching from high-dimensional point clouds. Examples include the $H_1$ circle and Klein-bottle structure in natural-image patch statistics, the toroidal population activity of grid cells in neuroscience, and branching trajectories in single-cell genomics.
- **Featurization for machine learning.** Persistence diagrams are converted into vectors (*persistence images*, *landscapes*, *silhouettes*) or compared with kernels (the sliced-Wasserstein kernel, for example) so they can feed standard classifiers. This connects to the kernel methods in [AI Mathematics](../ai-mathematics/).
- **Materials and molecules.** Persistence of atomic configurations characterizes pore geometry in porous materials, medium-range order in glasses, and protein-ligand binding sites.
- **Sensor coverage.** Homological criteria can certify that a network of range-limited sensors covers a region with no holes, *without* knowing the sensors' coordinates.
- **Time series.** Sliding-window (Takens) embeddings turn periodic behavior into a persistent $H_1$ loop, which gives a topological detector for periodicity.
- **Analysis of learned representations.** Persistence of activation and embedding point clouds is used to study how the topology of data changes through the layers of a neural network, and to compare representations across models.

## Topology in Distributed Computing

Combinatorial topology also settles what asynchronous distributed systems *can and cannot* compute. The **asynchronous computability theorem** of Herlihy and Shavit recasts solvability as the existence of a simplicial map. Herlihy–Shavit and Saks–Zaharoglou shared the 2004 Gödel Prize for the topological proofs that wait-free $k$-set agreement is impossible. Borowsky and Gafni obtained the same result independently in 1993.

### Encoding Computation as Topology

In the wait-free shared-memory model, $n+1$ processes communicate through atomic read–write registers. Any subset of them may run at arbitrary relative speeds or crash. A *wait-free* protocol must let every non-faulty process finish in a bounded number of its own steps, whatever the others do. The key idea is to encode global states as simplices.

**Definition (Input, output, and protocol complexes).**

- The **input complex** $\mathcal I$ has one vertex per (process id, input value) pair. Its simplices are sets of such vertices with distinct process ids, each a consistent assignment of inputs to a group of processes.
- The **output complex** $\mathcal O$ is defined in the same way for output values. Its simplices are the *legal* joint outputs.
- A **task** is a carrier map $\Delta$ that assigns to each input simplex the subcomplex of output simplices allowed for it.
- The **protocol complex** $\mathcal P$ is the complex of reachable final states. Each vertex is one process's local view (its id together with everything it has read), and each simplex is a set of views that can occur together in a single execution.

A protocol *solves* the task if there is a **simplicial map** $\delta : \mathcal P \to \mathcal O$, a vertex map that sends simplices to simplices, that is *carried by* $\Delta$. In other words, each process's final view is mapped to an output that is legal for the inputs actually present. Simplicial maps are the combinatorial counterpart of continuous maps, so solvability becomes the topological question of whether $\mathcal P$ can be mapped into $\mathcal O$ compatibly with $\Delta$.

**Asynchronous Computability Theorem (Herlihy–Shavit, 1999).** A task $(\mathcal I, \mathcal O, \Delta)$ is **wait-free solvable** by $n+1$ asynchronous processes using read–write registers **if and only if** there exist a chromatic subdivision $\mathrm{Div}(\mathcal I)$ of the input complex and a color-preserving simplicial map

$$\delta : \mathrm{Div}(\mathcal I) \to \mathcal O$$

that is carried by $\Delta$.

The reason is geometric. One round of the *immediate-snapshot* protocol, in which each process writes its value and then takes an atomic snapshot of memory, produces the **standard chromatic subdivision** of each participating simplex. Repeated rounds iterate that subdivision, and any wait-free read–write protocol can be simulated in this iterated model. A subdivision refines a simplex into smaller pieces without tearing it, changing its connectivity, or creating holes: its geometric realization is homeomorphic to the original. Every impossibility result below comes from this fact.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 312" role="img" aria-label="One immediate-snapshot round turns an edge into three edges and a triangle into thirteen triangles">
<text x="20" y="24" class="th">Two processes: 3 edges</text>
<text x="430" y="24" class="th">Three processes: 13 triangles</text>
<path class="edge" d="M30 75H330"/>
<circle class="f1" cx="30" cy="75" r="8"/>
<circle class="f2" cx="330" cy="75" r="8"/>
<text x="180" y="66" class="t2" text-anchor="middle">before: one input edge</text>
<text x="30" y="100" class="t2" text-anchor="middle">P</text>
<text x="330" y="100" class="t2" text-anchor="middle">Q</text>
<path class="edge" d="M30 150H330"/>
<circle class="f1" cx="30" cy="150" r="8"/>
<text x="30" y="174" class="t2" text-anchor="middle">P saw</text>
<text x="30" y="190" class="t2" text-anchor="middle">P</text>
<circle class="f2" cx="130" cy="150" r="8"/>
<text x="130" y="174" class="t2" text-anchor="middle">Q saw</text>
<text x="130" y="190" class="t2" text-anchor="middle">P, Q</text>
<circle class="f1" cx="230" cy="150" r="8"/>
<text x="230" y="174" class="t2" text-anchor="middle">P saw</text>
<text x="230" y="190" class="t2" text-anchor="middle">P, Q</text>
<circle class="f2" cx="330" cy="150" r="8"/>
<text x="330" y="174" class="t2" text-anchor="middle">Q saw</text>
<text x="330" y="190" class="t2" text-anchor="middle">Q</text>
<text x="80" y="140" class="t2" text-anchor="middle">P first</text>
<text x="180" y="140" class="t2" text-anchor="middle">together</text>
<text x="280" y="140" class="t2" text-anchor="middle">Q first</text>
<text x="180" y="222" class="t2" text-anchor="middle">after one round: still one connected path</text>
<path class="box" d="M490 265L560 265L595 228.6Z"/>
<path class="box" d="M490 265L574 192.2L525 204.3Z"/>
<path class="box" d="M490 265L574 192.2L595 228.6Z"/>
<path class="box" d="M630 265L700 265L595 228.6Z"/>
<path class="box" d="M616 192.2L700 265L665 204.3Z"/>
<path class="box" d="M616 192.2L700 265L595 228.6Z"/>
<path class="box" d="M560 143.7L574 192.2L595 83Z"/>
<path class="box" d="M616 192.2L630 143.7L595 83Z"/>
<path class="box" d="M616 192.2L574 192.2L595 83Z"/>
<path class="box" d="M630 265L560 265L595 228.6Z"/>
<path class="box" d="M560 143.7L574 192.2L525 204.3Z"/>
<path class="box" d="M616 192.2L630 143.7L665 204.3Z"/>
<path class="hot" d="M616 192.2L574 192.2L595 228.6Z"/>
<circle class="f1" cx="490" cy="265" r="6"/>
<circle class="f1" cx="630" cy="265" r="6"/>
<circle class="f1" cx="616" cy="192.2" r="6"/>
<circle class="f1" cx="560" cy="143.7" r="6"/>
<circle class="f2" cx="560" cy="265" r="6"/>
<circle class="f2" cx="574" cy="192.2" r="6"/>
<circle class="f2" cx="700" cy="265" r="6"/>
<circle class="f2" cx="630" cy="143.7" r="6"/>
<circle class="f3" cx="595" cy="228.6" r="6"/>
<circle class="f3" cx="525" cy="204.3" r="6"/>
<circle class="f3" cx="665" cy="204.3" r="6"/>
<circle class="f3" cx="595" cy="83" r="6"/>
<text x="474" y="279" class="th" text-anchor="middle">P</text>
<text x="708" y="279" class="th" text-anchor="middle">Q</text>
<text x="595" y="69" class="th" text-anchor="middle">R</text>
<text x="595" y="300" class="t2" text-anchor="middle">centre: all three run together</text>
</svg>
<figcaption>One round of immediate snapshot. Each small simplex is one possible execution, and each vertex is one process with what it saw; colours mark the process. Two executions that share a vertex are indistinguishable to that process. The pieces fill the original edge or triangle with no gap, for any number of rounds.</figcaption>
</figure>

### Impossibility via Connectivity

A subdivision preserves connectivity. A task is therefore unsolvable whenever its output complex is less connected than the task requires of the image of any subdivision of the input. The canonical example is **consensus**.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 275" role="img" aria-label="The input complex for binary consensus is a connected square; the output complex is two separate edges">
<defs><marker id="tp-con" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<text x="30" y="30" class="th">Inputs, after one round</text>
<text x="440" y="30" class="th">Allowed outputs</text>
<path class="edge" d="M60 80L230 80"/>
<path class="edge" d="M230 80L230 230"/>
<path class="edge" d="M230 230L60 230"/>
<path class="edge" d="M60 230L60 80"/>
<circle class="f2" cx="116.7" cy="80" r="6"/>
<circle class="f1" cx="173.3" cy="80" r="6"/>
<circle class="f1" cx="230" cy="130" r="6"/>
<circle class="f2" cx="230" cy="180" r="6"/>
<circle class="f2" cx="173.3" cy="230" r="6"/>
<circle class="f1" cx="116.7" cy="230" r="6"/>
<circle class="f1" cx="60" cy="180" r="6"/>
<circle class="f2" cx="60" cy="130" r="6"/>
<circle class="f1" cx="60" cy="80" r="9"/>
<text x="42" y="85" class="t2" text-anchor="end">P=0</text>
<circle class="f2" cx="230" cy="80" r="9"/>
<text x="248" y="85" class="t2">Q=0</text>
<circle class="f1" cx="230" cy="230" r="9"/>
<text x="248" y="235" class="t2">P=1</text>
<circle class="f2" cx="60" cy="230" r="9"/>
<text x="42" y="235" class="t2" text-anchor="end">Q=1</text>
<text x="145" y="64" class="t2" text-anchor="middle">must decide 0</text>
<text x="145" y="258" class="t2" text-anchor="middle">must decide 1</text>
<text x="145" y="160" class="t2" text-anchor="middle">mixed inputs: either</text>
<path class="edge" d="M300 155H415" marker-end="url(#tp-con)"/>
<text x="357" y="143" class="ti" text-anchor="middle">δ ?</text>
<path class="edge" d="M460 80H640"/>
<path class="edge" d="M460 230H640"/>
<circle class="f1" cx="460" cy="80" r="9"/>
<circle class="f2" cx="640" cy="80" r="9"/>
<text x="460" y="108" class="t2" text-anchor="middle">P decides 0</text>
<text x="640" y="108" class="t2" text-anchor="middle">Q decides 0</text>
<circle class="f1" cx="460" cy="230" r="9"/>
<circle class="f2" cx="640" cy="230" r="9"/>
<text x="460" y="258" class="t2" text-anchor="middle">P decides 1</text>
<text x="640" y="258" class="t2" text-anchor="middle">Q decides 1</text>
<text x="550" y="160" class="t2" text-anchor="middle">no edge joins the two</text>
</svg>
<figcaption>Binary consensus for two processes. The left side is connected and stays connected however many rounds subdivide it; the right side has two pieces. The top edge must map to the upper piece and the bottom edge to the lower one, so some small edge in between would have to be torn. That edge is an execution in which P and Q decide differently.</figcaption>
</figure>

**Worked Example: why wait-free consensus is impossible.** Consider two processes that must agree on a bit. The input complex has four vertices, $P{:}0, P{:}1, Q{:}0, Q{:}1$, and an edge joining every $P$ vertex to every $Q$ vertex. It is a 4-cycle and in particular **connected**. The output complex for binary consensus consists of the two edges "both decide 0" and "both decide 1", which are **disjoint**.

Validity requires the edge $\{P{:}0, Q{:}0\}$ to be mapped into "both decide 0" and $\{P{:}1, Q{:}1\}$ into "both decide 1". The mixed edge $\{P{:}0, Q{:}1\}$ joins these two regions, and any subdivision of it is still a connected path from a 0-deciding vertex to a 1-deciding vertex. A simplicial map sends connected complexes to connected complexes, so the path would have to land inside a single component of the output. It cannot. Wait-free consensus is therefore impossible. This is the shared-memory, topological counterpart of the [FLP impossibility result](../distributed-systems-theory/), obtained from connectivity alone.

The framework grades tasks by how much connectivity they require:

- **Consensus** fails because of a $0$-dimensional obstruction, disconnection. It is impossible wait-free even for two processes.
- **$k$-set agreement** requires that at most $k$ distinct input values be decided among $n+1$ processes. It is wait-free solvable if and only if $k \ge n+1$, where the trivial protocol in which each process decides its own input works. The lower bound uses **Sperner's lemma**: every subdivision of an $n$-simplex whose vertices are colored consistently with the boundary contains a fully colored ("rainbow") small simplex. That simplex is an execution in which $n+1$ distinct values are decided, so $n$-set agreement is impossible. Here a classical combinatorial-topology lemma is exactly a lower bound in computing.
- **Renaming** requires processes to pick distinct names from a small namespace. For $n+1$ processes, $2n+1$ names always suffice. Castañeda and Rajsbaum proved that $2n$ names suffice **if and only if $n+1$ is not a prime power**. This corrected an error in the original topological lower-bound proof, and the number-theoretic condition comes from the topology of the associated *weak symmetry breaking* task.

> **Solvability is a property of the task, not of the protocol.** A task is solvable exactly when its output complex can receive a sufficiently fine subdivision of the inputs in a way the task allows. Bivalency arguments, as in FLP, are the lowest-dimensional case: they show that a connected set of executions cannot be split in two.
{: .key }

The same approach extends well beyond read–write registers. Adding objects such as test-and-set or compare-and-swap, or tolerating only $t$ crashes, changes which protocol complexes can be built. This gives geometric characterizations of $t$-resilient computation, of message-passing models, and of the levels of Herlihy's **consensus hierarchy**, which connects to the consensus-number theory in [Distributed Systems Theory](../distributed-systems-theory/).

## Computation and Tooling

| Library | Language | Strengths |
|---------|----------|-----------|
| **GUDHI** | C++ / Python | Broadest coverage: Rips, alpha, Čech, witness, cubical, and simplex-tree complexes; persistence, representations, and scikit-learn-style estimators. Actively released (3.13.0 in July 2026). |
| **Ripser** / **ripser.py** | C++ / Python | Very fast Vietoris–Rips persistence using cohomology, clearing, and apparent pairs. The standard baseline. |
| **Ripser++** | CUDA / Python | GPU port of Ripser, with large speedups on big Rips filtrations. |
| **PHAT / DIPHA** | C++ | Reference implementations of matrix reduction, shared-memory and distributed. |
| **Dionysus 2** | C++ / Python | Zigzag persistence, cohomology, and persistent cohomology circular coordinates. |
| **giotto-tda, scikit-tda (persim, kmapper)** | Python | Integration with scikit-learn pipelines, Mapper graphs, diagram distances, and vectorizations. |
| **multipers, RIVET** | Python / C++ | Two- and multi-parameter persistence. multipers supports PyTorch autodiff. |
| **TopoX (TopoNetX, TopoModelX)** | Python | Data structures and neural layers for topological deep learning on simplicial and cell complexes. |

A minimal persistence computation on a point cloud:

```python
import numpy as np
from ripser import ripser
from persim import plot_diagrams

rng = np.random.default_rng(0)

# Sample a noisy circle: 200 points with radial jitter
theta = rng.uniform(0, 2 * np.pi, 200)
r = 1.0 + 0.05 * rng.standard_normal(200)
X = np.column_stack([r * np.cos(theta), r * np.sin(theta)])

# Vietoris-Rips persistence in dimensions 0 and 1
dgms = ripser(X, maxdim=1)["dgms"]   # dgms[0]: H0 pairs, dgms[1]: H1 pairs

h1 = dgms[1]
lifetimes = h1[:, 1] - h1[:, 0]
print("most persistent H1 bar:", h1[lifetimes.argmax()])   # about [0.17, 1.58)

plot_diagrams(dgms, show=False)
```

**Complexity in practice.** A Rips complex on $n$ points has up to $\binom{n}{k+1}$ simplices of dimension $k$, so the size grows combinatorially in $n$ and exponentially in dimension. Several mitigations are standard:

- cap the maximum homology dimension, since $H_0$ and $H_1$ are often enough;
- truncate the filtration at a threshold radius;
- use **sparse Rips** (Sheehy), which approximates the filtration with a guaranteed multiplicative error and has linear size;
- build **witness complexes** on a small set of landmark points;
- use **alpha complexes** in low ambient dimension, which have the exact homotopy type with far fewer simplices;
- use **cubical complexes** for image and voxel data.

## Research Frontiers

- **Multiparameter persistence.** Filtering by two or more parameters at once (for example scale *and* density, which makes the result robust to outliers) produces modules over $\mathbb{F}[x_1, \dots, x_m]$. These have no complete discrete invariant analogous to the barcode. Current work focuses on computable, stable partial invariants: the rank invariant, fibered barcodes, signed barcodes, Hilbert-function decompositions, and multiparameter landscapes. Libraries such as multipers make these usable in machine-learning pipelines.
- **Topological deep learning.** Message passing on simplicial, cell, and combinatorial complexes, sheaf neural networks, and differentiable persistence layers bring higher-order topology into trainable models. The persistence map is differentiable almost everywhere, and its subgradients are well characterized, so topological losses and regularizers can be optimized with ordinary gradient descent.
- **Statistical foundations.** Confidence sets for persistence diagrams, bootstrap and subsampling procedures, Fréchet means in diagram space, and limit theorems for persistence summaries give TDA a rigorous inferential basis.
- **Beyond wait-free.** Topological characterizations of $t$-resilient, message-passing, Byzantine, and dynamic-network models. The relationship between higher-dimensional connectivity and the round and space complexity of tasks such as set agreement is still only partly understood.
- **Dynamics and directed data.** Zigzag persistence for time-varying complexes, directed flag complexes for connectomes and other directed networks, and persistence of dynamical systems through Conley-index methods.

## References

1. Edelsbrunner, H., & Harer, J. (2010). *Computational Topology: An Introduction*. AMS.
2. Hatcher, A. (2002). *Algebraic Topology*. Cambridge University Press. (Standard reference for simplicial homology.)
3. Carlsson, G. (2009). "Topology and Data." *Bulletin of the AMS*, 46(2).
4. Zomorodian, A., & Carlsson, G. (2005). "Computing Persistent Homology." *Discrete & Computational Geometry*, 33.
5. Cohen-Steiner, D., Edelsbrunner, H., & Harer, J. (2007). "Stability of Persistence Diagrams." *Discrete & Computational Geometry*, 37.
6. Chazal, F., de Silva, V., & Oudot, S. (2014). "Persistence stability for geometric complexes." *Geometriae Dedicata*, 173.
7. Otter, N., Porter, M. A., Tillmann, U., Grindrod, P., & Harrington, H. A. (2017). "A roadmap for the computation of persistent homology." *EPJ Data Science*, 6.
8. Bauer, U. (2021). "Ripser: efficient computation of Vietoris–Rips persistence barcodes." *Journal of Applied and Computational Topology*, 5.
9. Botnan, M. B., & Lesnick, M. (2023). "An Introduction to Multiparameter Persistence." In *Representations of Algebras and Related Structures*, EMS Press.
10. Herlihy, M., & Shavit, N. (1999). "The Topological Structure of Asynchronous Computability." *Journal of the ACM*, 46(6).
11. Saks, M., & Zaharoglou, F. (2000). "Wait-Free k-Set Agreement Is Impossible: The Topology of Public Knowledge." *SIAM Journal on Computing*, 29(5).
12. Herlihy, M., Kozlov, D., & Rajsbaum, S. (2013). *Distributed Computing Through Combinatorial Topology*. Morgan Kaufmann.
13. Castañeda, A., & Rajsbaum, S. (2010, 2012). "New combinatorial topology bounds for renaming: the lower bound" and "... the upper bound." *Distributed Computing* and *Journal of the ACM*.

## See also

- [Distributed Systems Theory](../distributed-systems-theory/): FLP and consensus numbers, the operational side of the impossibility results here
- [Category Theory & Type Theory](../category-and-type-theory/): functors in general, and types read as spaces
- [Mathematics of AI](../ai-mathematics/): the kernel methods that consume persistence-based features
- [Linear Algebra](../../math/linear-algebra.html): rank, kernel and image, which is all that homology needs
- [Topological Phases of Matter](../../physics/condensed-matter/emergent-phases.html): topology as a physical invariant
