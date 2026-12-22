---
layout: docs
title: "Algorithms: Graphs & Search"
description: "Representing graphs, traversing them, finding shortest paths and spanning trees, and guiding a search with a heuristic."
permalink: /docs/algorithms/graphs-and-search.html
---

A graph is a set of **vertices** joined by **edges**. Road maps, package dependencies, web links, call graphs and the states of a puzzle all fit, and once a problem is phrased that way a small set of algorithms applies. This page covers that set: how to store a graph, two ways to traverse it, how to find cheapest routes and networks, and how to search when the graph is too large to visit in full.

Throughout, $n$ is the number of vertices and $m$ the number of edges. Edges may be directed or undirected, and may carry **weights** (distance, cost, time).

## Representation

<figure class="fig">
<svg viewBox="0 0 700 316" role="img" aria-label="A six-vertex directed graph and its matrix, adjacency list and CSR representations">
  <defs><marker id="g-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="20" y="24">Directed graph</text>
  <path class="edge" d="M62.0 129.5L116.5 81.9" marker-end="url(#g-a)"/>
  <path class="edge" d="M62.0 150.5L116.5 198.1" marker-end="url(#g-a)"/>
  <path class="edge" d="M145.2 75.1L202.9 94.3" marker-end="url(#g-a)"/>
  <path class="edge" d="M130.0 194.0L130.0 88.0" marker-end="url(#g-a)"/>
  <path class="edge" d="M140.1 197.6L208.6 113.9" marker-end="url(#g-a)"/>
  <path class="edge" d="M145.7 213.1L212.3 226.5" marker-end="url(#g-a)"/>
  <path class="edge" d="M232.1 110.4L276.3 148.3" marker-end="url(#g-a)"/>
  <path class="edge" d="M240.4 217.9L278.3 173.7" marker-end="url(#g-a)"/>
  <circle class="w1" cx="50" cy="140" r="16"/>
  <text x="50" y="145" text-anchor="middle">0</text>
  <circle class="w1" cx="130" cy="70" r="16"/>
  <text x="130" y="75" text-anchor="middle">1</text>
  <circle class="w1" cx="130" cy="210" r="16"/>
  <text x="130" y="215" text-anchor="middle">2</text>
  <circle class="w1" cx="220" cy="100" r="16"/>
  <text x="220" y="105" text-anchor="middle">3</text>
  <circle class="w1" cx="230" cy="230" r="16"/>
  <text x="230" y="235" text-anchor="middle">4</text>
  <circle class="w1" cx="290" cy="160" r="16"/>
  <text x="290" y="165" text-anchor="middle">5</text>
  <text class="th" x="350" y="24">Adjacency matrix, n² bits</text>
  <text class="t2" x="385" y="48" text-anchor="middle">0</text>
  <text class="t2" x="362" y="70" text-anchor="middle">0</text>
  <rect class="box" x="374" y="54" width="22" height="22"/>
  <rect class="w2" x="396" y="54" width="22" height="22"/>
  <text class="t2" x="407" y="70" text-anchor="middle">1</text>
  <rect class="w2" x="418" y="54" width="22" height="22"/>
  <text class="t2" x="429" y="70" text-anchor="middle">1</text>
  <rect class="box" x="440" y="54" width="22" height="22"/>
  <rect class="box" x="462" y="54" width="22" height="22"/>
  <rect class="box" x="484" y="54" width="22" height="22"/>
  <text class="t2" x="407" y="48" text-anchor="middle">1</text>
  <text class="t2" x="362" y="92" text-anchor="middle">1</text>
  <rect class="box" x="374" y="76" width="22" height="22"/>
  <rect class="box" x="396" y="76" width="22" height="22"/>
  <rect class="box" x="418" y="76" width="22" height="22"/>
  <rect class="w2" x="440" y="76" width="22" height="22"/>
  <text class="t2" x="451" y="92" text-anchor="middle">1</text>
  <rect class="box" x="462" y="76" width="22" height="22"/>
  <rect class="box" x="484" y="76" width="22" height="22"/>
  <text class="t2" x="429" y="48" text-anchor="middle">2</text>
  <text class="t2" x="362" y="114" text-anchor="middle">2</text>
  <rect class="box" x="374" y="98" width="22" height="22"/>
  <rect class="w2" x="396" y="98" width="22" height="22"/>
  <text class="t2" x="407" y="114" text-anchor="middle">1</text>
  <rect class="box" x="418" y="98" width="22" height="22"/>
  <rect class="w2" x="440" y="98" width="22" height="22"/>
  <text class="t2" x="451" y="114" text-anchor="middle">1</text>
  <rect class="w2" x="462" y="98" width="22" height="22"/>
  <text class="t2" x="473" y="114" text-anchor="middle">1</text>
  <rect class="box" x="484" y="98" width="22" height="22"/>
  <text class="t2" x="451" y="48" text-anchor="middle">3</text>
  <text class="t2" x="362" y="136" text-anchor="middle">3</text>
  <rect class="box" x="374" y="120" width="22" height="22"/>
  <rect class="box" x="396" y="120" width="22" height="22"/>
  <rect class="box" x="418" y="120" width="22" height="22"/>
  <rect class="box" x="440" y="120" width="22" height="22"/>
  <rect class="box" x="462" y="120" width="22" height="22"/>
  <rect class="w2" x="484" y="120" width="22" height="22"/>
  <text class="t2" x="495" y="136" text-anchor="middle">1</text>
  <text class="t2" x="473" y="48" text-anchor="middle">4</text>
  <text class="t2" x="362" y="158" text-anchor="middle">4</text>
  <rect class="box" x="374" y="142" width="22" height="22"/>
  <rect class="box" x="396" y="142" width="22" height="22"/>
  <rect class="box" x="418" y="142" width="22" height="22"/>
  <rect class="box" x="440" y="142" width="22" height="22"/>
  <rect class="box" x="462" y="142" width="22" height="22"/>
  <rect class="w2" x="484" y="142" width="22" height="22"/>
  <text class="t2" x="495" y="158" text-anchor="middle">1</text>
  <text class="t2" x="495" y="48" text-anchor="middle">5</text>
  <text class="t2" x="362" y="180" text-anchor="middle">5</text>
  <rect class="box" x="374" y="164" width="22" height="22"/>
  <rect class="box" x="396" y="164" width="22" height="22"/>
  <rect class="box" x="418" y="164" width="22" height="22"/>
  <rect class="box" x="440" y="164" width="22" height="22"/>
  <rect class="box" x="462" y="164" width="22" height="22"/>
  <rect class="box" x="484" y="164" width="22" height="22"/>
  <text class="th" x="540" y="24">Adjacency lists</text>
  <rect class="w1" x="540" y="54" width="24" height="20"/>
  <text class="t2" x="552" y="69" text-anchor="middle">0</text>
  <rect class="box" x="574" y="54" width="24" height="20"/>
  <text class="t2" x="586" y="69" text-anchor="middle">1</text>
  <rect class="box" x="602" y="54" width="24" height="20"/>
  <text class="t2" x="614" y="69" text-anchor="middle">2</text>
  <rect class="w1" x="540" y="76" width="24" height="20"/>
  <text class="t2" x="552" y="91" text-anchor="middle">1</text>
  <rect class="box" x="574" y="76" width="24" height="20"/>
  <text class="t2" x="586" y="91" text-anchor="middle">3</text>
  <rect class="w1" x="540" y="98" width="24" height="20"/>
  <text class="t2" x="552" y="113" text-anchor="middle">2</text>
  <rect class="box" x="574" y="98" width="24" height="20"/>
  <text class="t2" x="586" y="113" text-anchor="middle">1</text>
  <rect class="box" x="602" y="98" width="24" height="20"/>
  <text class="t2" x="614" y="113" text-anchor="middle">3</text>
  <rect class="box" x="630" y="98" width="24" height="20"/>
  <text class="t2" x="642" y="113" text-anchor="middle">4</text>
  <rect class="w1" x="540" y="120" width="24" height="20"/>
  <text class="t2" x="552" y="135" text-anchor="middle">3</text>
  <rect class="box" x="574" y="120" width="24" height="20"/>
  <text class="t2" x="586" y="135" text-anchor="middle">5</text>
  <rect class="w1" x="540" y="142" width="24" height="20"/>
  <text class="t2" x="552" y="157" text-anchor="middle">4</text>
  <rect class="box" x="574" y="142" width="24" height="20"/>
  <text class="t2" x="586" y="157" text-anchor="middle">5</text>
  <rect class="w1" x="540" y="164" width="24" height="20"/>
  <text class="t2" x="552" y="179" text-anchor="middle">5</text>
  <text class="th" x="350" y="222">Compressed sparse row (CSR)</text>
  <text class="t2" x="350" y="248">offsets</text>
  <text class="t2" x="350" y="290">targets</text>
  <rect class="w1" x="410" y="233" width="28" height="22"/>
  <text class="t2" x="424" y="249" text-anchor="middle">0</text>
  <rect class="w1" x="438" y="233" width="28" height="22"/>
  <text class="t2" x="452" y="249" text-anchor="middle">2</text>
  <rect class="hot" x="466" y="233" width="28" height="22"/>
  <text class="t2" x="480" y="249" text-anchor="middle">3</text>
  <rect class="hot" x="494" y="233" width="28" height="22"/>
  <text class="t2" x="508" y="249" text-anchor="middle">6</text>
  <rect class="w1" x="522" y="233" width="28" height="22"/>
  <text class="t2" x="536" y="249" text-anchor="middle">7</text>
  <rect class="w1" x="550" y="233" width="28" height="22"/>
  <text class="t2" x="564" y="249" text-anchor="middle">8</text>
  <rect class="w1" x="578" y="233" width="28" height="22"/>
  <text class="t2" x="592" y="249" text-anchor="middle">8</text>
  <rect class="box" x="410" y="275" width="28" height="22"/>
  <text class="t2" x="424" y="291" text-anchor="middle">1</text>
  <rect class="box" x="438" y="275" width="28" height="22"/>
  <text class="t2" x="452" y="291" text-anchor="middle">2</text>
  <rect class="box" x="466" y="275" width="28" height="22"/>
  <text class="t2" x="480" y="291" text-anchor="middle">3</text>
  <rect class="hot" x="494" y="275" width="28" height="22"/>
  <text class="t2" x="508" y="291" text-anchor="middle">1</text>
  <rect class="hot" x="522" y="275" width="28" height="22"/>
  <text class="t2" x="536" y="291" text-anchor="middle">3</text>
  <rect class="hot" x="550" y="275" width="28" height="22"/>
  <text class="t2" x="564" y="291" text-anchor="middle">4</text>
  <rect class="box" x="578" y="275" width="28" height="22"/>
  <text class="t2" x="592" y="291" text-anchor="middle">5</text>
  <rect class="box" x="606" y="275" width="28" height="22"/>
  <text class="t2" x="620" y="291" text-anchor="middle">5</text>
</svg>
<figcaption>One graph, three encodings. In CSR the neighbours of vertex 2 are <code>targets[offsets[2]:offsets[3]]</code>, highlighted: two flat arrays, no pointers, and a neighbour scan is one sequential read.</figcaption>
</figure>

| Representation | Space | Is $u \to v$ an edge? | List neighbours of $u$ | Suits |
|---|---|---|---|---|
| Adjacency matrix | $n^2$ bits | $O(1)$ | $O(n)$ | small or dense graphs, matrix methods |
| Adjacency lists | $O(n + m)$ | $O(\deg u)$ | $O(\deg u)$ | graphs that change |
| CSR | $O(n + m)$, two arrays | $O(\log \deg u)$ if sorted | $O(\deg u)$, sequential | large graphs that do not |

Most real graphs are **sparse**: $m$ is a small multiple of $n$. For a million vertices and ten million directed edges, a bit matrix takes 125 GB. CSR with 4-byte indices takes 44 MB.

Many graphs are never stored at all. In a puzzle, or on a grid map, a function that generates the neighbours of a state is enough.

## Traversal: BFS and DFS

Both traversals visit everything reachable from a start vertex in $O(n + m)$ time. They keep a collection of discovered vertices still to be processed. If it is a queue, the search is breadth-first; if a stack, depth-first.

<figure class="fig">
<svg viewBox="0 0 700 270" role="img" aria-label="The same graph traversed breadth-first and depth-first, with visit numbers and tree edges">
  <text class="th" x="20" y="22">Breadth-first</text>
  <path class="sa" d="M180 40L90 105"/>
  <path class="sa" d="M180 40L180 105"/>
  <path class="sa" d="M180 40L270 105"/>
  <path class="sa" d="M90 105L60 175"/>
  <path class="sa" d="M90 105L145 175"/>
  <path class="edge dash" d="M180 105L145 175"/>
  <path class="sa" d="M270 105L270 175"/>
  <path class="sa" d="M60 175L180 240"/>
  <path class="edge dash" d="M145 175L180 240"/>
  <path class="edge dash" d="M270 175L180 240"/>
  <circle class="w1" cx="180" cy="40" r="17"/>
  <text class="th" x="180" y="45" text-anchor="middle">1</text>
  <text class="ti" x="202" y="44">a</text>
  <circle class="w2" cx="90" cy="105" r="17"/>
  <text class="th" x="90" y="110" text-anchor="middle">2</text>
  <text class="ti" x="112" y="109">b</text>
  <circle class="w2" cx="180" cy="105" r="17"/>
  <text class="th" x="180" y="110" text-anchor="middle">3</text>
  <text class="ti" x="202" y="109">c</text>
  <circle class="w2" cx="270" cy="105" r="17"/>
  <text class="th" x="270" y="110" text-anchor="middle">4</text>
  <text class="ti" x="292" y="109">d</text>
  <circle class="w3" cx="60" cy="175" r="17"/>
  <text class="th" x="60" y="180" text-anchor="middle">5</text>
  <text class="ti" x="82" y="179">e</text>
  <circle class="w3" cx="145" cy="175" r="17"/>
  <text class="th" x="145" y="180" text-anchor="middle">6</text>
  <text class="ti" x="167" y="179">f</text>
  <circle class="w3" cx="270" cy="175" r="17"/>
  <text class="th" x="270" y="180" text-anchor="middle">7</text>
  <text class="ti" x="292" y="179">g</text>
  <circle class="w4" cx="180" cy="240" r="17"/>
  <text class="th" x="180" y="245" text-anchor="middle">8</text>
  <text class="ti" x="202" y="244">h</text>
  <text class="th" x="370" y="22">Depth-first</text>
  <path class="sa" d="M530 40L440 105"/>
  <path class="edge dash" d="M530 40L530 105"/>
  <path class="edge dash" d="M530 40L620 105"/>
  <path class="sa" d="M440 105L410 175"/>
  <path class="edge dash" d="M440 105L495 175"/>
  <path class="sa" d="M530 105L495 175"/>
  <path class="sa" d="M620 105L620 175"/>
  <path class="sa" d="M410 175L530 240"/>
  <path class="sa" d="M495 175L530 240"/>
  <path class="sa" d="M620 175L530 240"/>
  <circle class="w1" cx="530" cy="40" r="17"/>
  <text class="th" x="530" y="45" text-anchor="middle">1</text>
  <text class="ti" x="552" y="44">a</text>
  <circle class="w2" cx="440" cy="105" r="17"/>
  <text class="th" x="440" y="110" text-anchor="middle">2</text>
  <text class="ti" x="462" y="109">b</text>
  <circle class="w2" cx="530" cy="105" r="17"/>
  <text class="th" x="530" y="110" text-anchor="middle">6</text>
  <text class="ti" x="552" y="109">c</text>
  <circle class="w2" cx="620" cy="105" r="17"/>
  <text class="th" x="620" y="110" text-anchor="middle">8</text>
  <text class="ti" x="642" y="109">d</text>
  <circle class="w3" cx="410" cy="175" r="17"/>
  <text class="th" x="410" y="180" text-anchor="middle">3</text>
  <text class="ti" x="432" y="179">e</text>
  <circle class="w3" cx="495" cy="175" r="17"/>
  <text class="th" x="495" y="180" text-anchor="middle">5</text>
  <text class="ti" x="517" y="179">f</text>
  <circle class="w3" cx="620" cy="175" r="17"/>
  <text class="th" x="620" y="180" text-anchor="middle">7</text>
  <text class="ti" x="642" y="179">g</text>
  <circle class="w4" cx="530" cy="240" r="17"/>
  <text class="th" x="530" y="245" text-anchor="middle">4</text>
  <text class="ti" x="552" y="244">h</text>
</svg>
<figcaption>Numbers give the visiting order from <em>a</em>, neighbours taken alphabetically; colours give distance from <em>a</em>. Breadth-first finishes each distance before starting the next. Depth-first reaches <em>d</em> last, by a five-edge route, although it is adjacent to <em>a</em>.</figcaption>
</figure>

```python
from collections import deque

def bfs(graph, start):
    """Distance in edges from start to every reachable vertex."""
    dist = {start: 0}
    queue = deque([start])
    while queue:
        u = queue.popleft()
        for v in graph[u]:
            if v not in dist:          # mark when discovered, not when removed
                dist[v] = dist[u] + 1
                queue.append(v)
    return dist
```

**Breadth-first search** visits vertices in order of distance, so it finds paths with the fewest edges. Its weakness is memory: the frontier can hold a large share of the graph. In a search tree with branching factor $b$, depth $d$ means about $b^d$ stored states. When the start and goal are both known, searching from both ends until the frontiers meet explores about $2b^{d/2}$ states instead. For $b = 10$ and $d = 8$, that is 20,000 rather than 100 million.

**Depth-first search** keeps only the current path plus its pending branches. Its value lies in structure rather than distance. The moments at which a vertex is entered and left nest like brackets, and that classifies every edge. An edge to a vertex still on the current path is a **back edge**, and a directed graph has a cycle exactly when DFS finds one.

Recursion is the natural way to write DFS, and it overflows the call stack on long paths (CPython stops at 1,000 frames by default). Use an explicit stack for graphs of unknown shape.

### Topological order

A directed acyclic graph can be listed so that every edge points forward: a valid order for building packages, running migrations or evaluating spreadsheet cells. Kahn's algorithm repeatedly removes a vertex with no remaining prerequisites.

```python
from collections import deque

def topological_order(graph):
    """graph[u] lists the vertices that depend on u; every vertex is a key."""
    waiting = {u: 0 for u in graph}
    for u in graph:
        for v in graph[u]:
            waiting[v] += 1
    ready = deque(u for u in graph if waiting[u] == 0)
    order = []
    while ready:
        u = ready.popleft()
        order.append(u)
        for v in graph[u]:
            waiting[v] -= 1
            if waiting[v] == 0:
                ready.append(v)
    if len(order) < len(graph):
        raise ValueError("cycle")
    return order

needed_by = {"libc": ["ssl", "app"], "ssl": ["http"], "http": ["app"], "app": []}
print(topological_order(needed_by))
# ['libc', 'ssl', 'http', 'app']
```

Everything in `ready` at one moment can run in parallel. Processing vertices in topological order also solves shortest *and* longest paths on such graphs in $O(n + m)$, whatever the sign of the weights. The longest path is the **critical path** of a project: no number of workers finishes sooner.

### Components

In an undirected graph, one traversal from each unvisited vertex labels the connected components. In a directed graph the useful notion is the **strongly connected component**: a maximal set of vertices that can all reach each other. Tarjan's algorithm finds them with a single DFS. Contracting each component to a point always leaves an acyclic graph, so circular imports, for example, can be reported as groups and the rest ordered.

## Shortest paths

With weights, the path with the fewest edges may not be the cheapest. Every algorithm here is built on one step, **relaxation**: if going through $u$ improves the best known distance to $v$, record it.

$$
d(v) \leftarrow \min\bigl(d(v),\; d(u) + w(u, v)\bigr)
$$

They differ in the order in which they relax edges.

| Situation | Algorithm | Time |
|---|---|---|
| Unweighted | BFS | $O(n + m)$ |
| Acyclic | relax in topological order | $O(n + m)$ |
| Weights 0 or 1 | BFS with a deque (0-edges go to the front) | $O(n + m)$ |
| Weights $\ge 0$ | Dijkstra, binary heap | $O((n + m) \log n)$ |
| Any weights, no negative cycle | Bellman-Ford | $O(nm)$ |
| One target, distance estimate available | A* | at most Dijkstra's vertices, usually far fewer |
| All pairs, dense | Floyd-Warshall | $O(n^3)$, five lines of code |

### Dijkstra's algorithm

Keep tentative distances. Repeatedly take the unsettled vertex with the smallest one, declare it final, and relax its outgoing edges.

<figure class="fig">
<svg viewBox="0 0 700 256" role="img" aria-label="A weighted graph and the table of tentative distances as Dijkstra settles each vertex">
  <defs><marker id="g-d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <path class="edge" d="M53.4 119.6L115.0 71.7" marker-end="url(#g-d)"/>
  <text class="th" x="77.0188" y="89.7384" text-anchor="middle">4</text>
  <path class="sa" d="M53.4 140.4L115.0 188.3" marker-end="url(#g-d)"/>
  <text class="th" x="92.9812" y="159.738" text-anchor="middle">1</text>
  <path class="sa" d="M147.0 60.0L211.0 60.0" marker-end="url(#g-d)"/>
  <text class="th" x="180" y="52" text-anchor="middle">1</text>
  <path class="sa" d="M130.0 183.0L130.0 79.0" marker-end="url(#g-d)"/>
  <text class="th" x="117" y="135" text-anchor="middle">2</text>
  <path class="edge" d="M147.0 200.0L211.0 200.0" marker-end="url(#g-d)"/>
  <text class="th" x="180" y="192" text-anchor="middle">5</text>
  <path class="sa" d="M243.4 189.6L305.0 141.7" marker-end="url(#g-d)"/>
  <text class="th" x="267.019" y="159.738" text-anchor="middle">3</text>
  <path class="sa" d="M230.0 77.0L230.0 181.0" marker-end="url(#g-d)"/>
  <text class="th" x="243" y="135" text-anchor="middle">1</text>
  <path class="edge" d="M243.4 70.4L305.0 118.3" marker-end="url(#g-d)"/>
  <text class="th" x="272.181" y="81.3384" text-anchor="middle">6</text>
  <circle class="w1" cx="40" cy="130" r="17"/>
  <text class="ti" x="40" y="135" text-anchor="middle">s</text>
  <circle class="w1" cx="130" cy="60" r="17"/>
  <text class="ti" x="130" y="65" text-anchor="middle">a</text>
  <circle class="w1" cx="130" cy="200" r="17"/>
  <text class="ti" x="130" y="205" text-anchor="middle">b</text>
  <circle class="w1" cx="230" cy="60" r="17"/>
  <text class="ti" x="230" y="65" text-anchor="middle">d</text>
  <circle class="w1" cx="230" cy="200" r="17"/>
  <text class="ti" x="230" y="205" text-anchor="middle">c</text>
  <circle class="w1" cx="320" cy="130" r="17"/>
  <text class="ti" x="320" y="135" text-anchor="middle">t</text>
  <text class="th" x="390" y="34">settled</text>
  <text class="ti" x="476" y="34" text-anchor="middle">s</text>
  <text class="ti" x="514" y="34" text-anchor="middle">b</text>
  <text class="ti" x="552" y="34" text-anchor="middle">a</text>
  <text class="ti" x="590" y="34" text-anchor="middle">d</text>
  <text class="ti" x="628" y="34" text-anchor="middle">c</text>
  <text class="ti" x="666" y="34" text-anchor="middle">t</text>
  <text class="ti" x="410" y="66" text-anchor="middle">s</text>
  <rect class="hot" x="460" y="48" width="32" height="26"/>
  <text class="th" x="476" y="66" text-anchor="middle">0</text>
  <text class="t2" x="514" y="66" text-anchor="middle">1</text>
  <text class="t2" x="552" y="66" text-anchor="middle">4</text>
  <text class="t2" x="590" y="66" text-anchor="middle">∞</text>
  <text class="t2" x="628" y="66" text-anchor="middle">∞</text>
  <text class="t2" x="666" y="66" text-anchor="middle">∞</text>
  <text class="ti" x="410" y="98" text-anchor="middle">b</text>
  <rect class="hot" x="460" y="80" width="32" height="26"/>
  <text class="th" x="476" y="98" text-anchor="middle">0</text>
  <rect class="hot" x="498" y="80" width="32" height="26"/>
  <text class="th" x="514" y="98" text-anchor="middle">1</text>
  <text class="t2" x="552" y="98" text-anchor="middle">3</text>
  <text class="t2" x="590" y="98" text-anchor="middle">∞</text>
  <text class="t2" x="628" y="98" text-anchor="middle">6</text>
  <text class="t2" x="666" y="98" text-anchor="middle">∞</text>
  <text class="ti" x="410" y="130" text-anchor="middle">a</text>
  <rect class="hot" x="460" y="112" width="32" height="26"/>
  <text class="th" x="476" y="130" text-anchor="middle">0</text>
  <rect class="hot" x="498" y="112" width="32" height="26"/>
  <text class="th" x="514" y="130" text-anchor="middle">1</text>
  <rect class="hot" x="536" y="112" width="32" height="26"/>
  <text class="th" x="552" y="130" text-anchor="middle">3</text>
  <text class="t2" x="590" y="130" text-anchor="middle">4</text>
  <text class="t2" x="628" y="130" text-anchor="middle">6</text>
  <text class="t2" x="666" y="130" text-anchor="middle">∞</text>
  <text class="ti" x="410" y="162" text-anchor="middle">d</text>
  <rect class="hot" x="460" y="144" width="32" height="26"/>
  <text class="th" x="476" y="162" text-anchor="middle">0</text>
  <rect class="hot" x="498" y="144" width="32" height="26"/>
  <text class="th" x="514" y="162" text-anchor="middle">1</text>
  <rect class="hot" x="536" y="144" width="32" height="26"/>
  <text class="th" x="552" y="162" text-anchor="middle">3</text>
  <rect class="hot" x="574" y="144" width="32" height="26"/>
  <text class="th" x="590" y="162" text-anchor="middle">4</text>
  <text class="t2" x="628" y="162" text-anchor="middle">5</text>
  <text class="t2" x="666" y="162" text-anchor="middle">10</text>
  <text class="ti" x="410" y="194" text-anchor="middle">c</text>
  <rect class="hot" x="460" y="176" width="32" height="26"/>
  <text class="th" x="476" y="194" text-anchor="middle">0</text>
  <rect class="hot" x="498" y="176" width="32" height="26"/>
  <text class="th" x="514" y="194" text-anchor="middle">1</text>
  <rect class="hot" x="536" y="176" width="32" height="26"/>
  <text class="th" x="552" y="194" text-anchor="middle">3</text>
  <rect class="hot" x="574" y="176" width="32" height="26"/>
  <text class="th" x="590" y="194" text-anchor="middle">4</text>
  <rect class="hot" x="612" y="176" width="32" height="26"/>
  <text class="th" x="628" y="194" text-anchor="middle">5</text>
  <text class="t2" x="666" y="194" text-anchor="middle">8</text>
  <text class="ti" x="410" y="226" text-anchor="middle">t</text>
  <rect class="hot" x="460" y="208" width="32" height="26"/>
  <text class="th" x="476" y="226" text-anchor="middle">0</text>
  <rect class="hot" x="498" y="208" width="32" height="26"/>
  <text class="th" x="514" y="226" text-anchor="middle">1</text>
  <rect class="hot" x="536" y="208" width="32" height="26"/>
  <text class="th" x="552" y="226" text-anchor="middle">3</text>
  <rect class="hot" x="574" y="208" width="32" height="26"/>
  <text class="th" x="590" y="226" text-anchor="middle">4</text>
  <rect class="hot" x="612" y="208" width="32" height="26"/>
  <text class="th" x="628" y="226" text-anchor="middle">5</text>
  <rect class="hot" x="650" y="208" width="32" height="26"/>
  <text class="th" x="666" y="226" text-anchor="middle">8</text>
</svg>
<figcaption>Each row is the state after settling one vertex; highlighted distances are final. Vertex <em>a</em> is first seen at distance 4 and improved to 3 when <em>b</em> is settled. The coloured edges form the shortest-path tree.</figcaption>
</figure>

```python
import heapq

def dijkstra(graph, start):
    """graph[u] is a list of (v, weight), weights >= 0."""
    dist, parent, done = {start: 0}, {}, set()
    heap = [(0, start)]
    while heap:
        d, u = heapq.heappop(heap)
        if u in done:
            continue                  # an outdated, longer entry
        done.add(u)
        for v, w in graph[u]:
            if d + w < dist.get(v, float("inf")):
                dist[v] = d + w
                parent[v] = u
                heapq.heappush(heap, (d + w, v))
    return dist, parent
```

**Why the smallest is final.** Any other route to that vertex must leave the settled region through some other unsettled vertex, whose distance is already at least as large, and the rest of the route cannot make it shorter. The last step needs non-negative weights.

**How it fails.** Take edges $s \to a$ with weight 2, $s \to b$ with weight 3 and $b \to a$ with weight $-2$. Dijkstra settles $a$ at 2. The true distance is 1, through $b$. Adding a constant to all weights does not repair this, because it penalises paths with more edges.

**Bellman-Ford** makes no assumption about order. It relaxes all $m$ edges $n - 1$ times, enough because a shortest path has at most $n - 1$ edges. If another round still improves something, there is a **negative cycle** and no shortest path exists. That test finds arbitrage in currency tables, using $-\log(\text{rate})$ as weight. Run between neighbours that each know only their own links, it is the distance-vector [routing protocol](../technology/networking/routing.html).

These classical bounds are not the last word. In 2025 Duan, Mao, Mao, Shu and Yin gave a [deterministic $O(m \log^{2/3} n)$ algorithm](https://arxiv.org/abs/2504.17033) for directed graphs with non-negative real weights. It beats Dijkstra asymptotically on sparse graphs by not settling vertices in sorted order. For negative integer weights, a [near-linear randomised algorithm](https://arxiv.org/abs/2203.03456) has been known since 2022. Both are advances in theory; Dijkstra and its accelerated relatives remain what people run.

## Heuristic search: A*

Dijkstra explores in all directions equally, because it knows nothing about where the goal is. Often there is a cheap estimate $h(v)$ of the remaining distance, such as the straight line on a map. A* orders its queue by

$$
f(v) = g(v) + h(v)
$$

where $g$ is the cost so far. The four classic searches are one algorithm with different priorities:

| Search | Priority | Finds a cheapest path? |
|---|---|---|
| BFS | order of discovery | only if all steps cost the same |
| Dijkstra | $g$ | yes, for weights $\ge 0$ |
| Greedy best-first | $h$ | no |
| A* | $g + h$ | yes, if $h$ never overestimates |

{% include lab.html id="pathfinding" title="Four searches on a map you can edit" caption="Draw or erase cells, and drag S or G. The line below the map compares all four searches on the current map. On rough ground BFS and greedy search return a path of cost 41 where 29 is possible. In the dead end, greedy search is drawn to the wall. On the open field A* expands only the cells on its path." %}

The heuristic has two properties to check:

- **Admissible:** $h(v)$ never exceeds the true remaining cost. Then A* returns an optimal path. When the goal is removed from the queue its $f$ is its cost, and every open alternative has an optimistic estimate at least that large.
- **Consistent:** $h(u) \le w(u,v) + h(v)$ on every edge, a triangle inequality. Then $f$ never decreases along a path and no vertex needs to be expanded twice. A heuristic that is admissible but inconsistent can require reopening vertices.

With $h = 0$, A* is Dijkstra. With a perfect $h$ it walks straight to the goal. In between, a larger admissible estimate never does harm: with consistent heuristics, one that is closer to the truth expands no more vertices, ties aside.

Choosing $h$:

- **Grids:** Manhattan distance for 4 directions; for 8 directions with diagonal cost $\sqrt2$, the octile distance $\max(\Delta x, \Delta y) + (\sqrt2 - 1)\min(\Delta x, \Delta y)$. Multiply by the *cheapest* cost per step. Using an average cost overestimates and loses optimality.
- **Puzzles:** solve a relaxed version exactly. For the sliding-tile puzzle, let tiles pass through each other and the cost is the sum of Manhattan distances.
- **Speed over optimality:** the priority $g + \varepsilon h$ with $\varepsilon > 1$ and an admissible $h$ returns a path at most $\varepsilon$ times the optimum, often after far fewer expansions.

Ties matter more than one expects. On an open grid every cell in the rectangle between start and goal has the same $f$. Preferring larger $g$ on ties, as the lab does, goes straight for the goal; the opposite rule fills the rectangle.

A* fails by running out of memory, since it stores every vertex it has seen. **IDA\*** repeats a depth-first search with a growing bound on $f$, trading repeated work for memory proportional to the path length.

### Continental road networks

Navigation services cannot afford even a good A* per request. They preprocess. The [standard survey](https://arxiv.org/abs/1504.05140) of the field compares methods on a road network of Western Europe with 18 million vertices:

| Method | Preprocessing | Vertices scanned | Query time |
|---|---:|---:|---:|
| Dijkstra | none | 9.3 million | 2.2 s |
| Bidirectional Dijkstra | none | 4.9 million | 1.2 s |
| Contraction hierarchies | 5 min | 280 | 0.11 ms |
| Hub labelling | 37 min | none | 0.56 µs |

(Bast and others, 2015, single core, travel times.) A **contraction hierarchy** ranks vertices by importance and adds shortcut edges that skip the unimportant ones. A query then searches only upwards from both ends, as a driver leaves side streets for a motorway and returns to side streets at the end.

## Minimum spanning trees

Connect all vertices of an undirected graph as cheaply as possible: cables between buildings, or the links used for single-linkage clustering. The answer is a tree, and greedy choice is safe because of the **cut property**: split the vertices into two groups in any way, and a cheapest edge between the groups belongs to some minimum spanning tree. If a tree used another crossing edge instead, swapping it for the cheapest one would not raise the total.

- **Kruskal:** go through edges from cheapest to dearest and keep each one that joins two different components. $O(m \log n)$, dominated by sorting.
- **Prim:** grow one tree, always adding the cheapest edge leaving it. This is Dijkstra's loop with the edge weight as priority instead of the distance.

A minimum spanning tree minimises the *total*. The route between two given vertices inside it may be far from shortest.

### Union-find

Kruskal needs to know whether two vertices are already connected, while components keep merging. **Union-find** keeps each component as a tree whose root is its representative.

<figure class="fig">
<svg viewBox="0 0 700 276" role="img" aria-label="Path compression in a union-find tree">
  <defs><marker id="g-u" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="20" y="24">Before find(1)</text>
  <text class="th" x="400" y="24">After</text>
  <path class="edge" d="M68.9 236.7L90.0 205.0" marker-end="url(#g-u)"/>
  <path class="edge" d="M108.9 176.7L130.0 145.0" marker-end="url(#g-u)"/>
  <path class="edge" d="M148.9 116.7L170.0 85.0" marker-end="url(#g-u)"/>
  <path class="edge" d="M228.7 118.7L192.7 82.7" marker-end="url(#g-u)"/>
  <path class="edge" d="M154.9 174.8L145.7 147.1" marker-end="url(#g-u)"/>
  <path class="edge" d="M74.3 122.8L163.9 78.0" marker-end="url(#g-u)"/>
  <path class="edge" d="M442.5 140.0L515.9 81.2" marker-end="url(#g-u)"/>
  <path class="edge" d="M497.2 135.7L522.0 86.1" marker-end="url(#g-u)"/>
  <path class="edge" d="M546.1 134.5L534.4 87.5" marker-end="url(#g-u)"/>
  <path class="edge" d="M598.7 138.7L542.7 82.7" marker-end="url(#g-u)"/>
  <path class="edge" d="M656.1 142.1L545.6 78.9" marker-end="url(#g-u)"/>
  <path class="edge" d="M550.0 199.0L550.0 168.0" marker-end="url(#g-u)"/>
  <circle class="hot" cx="60" cy="250" r="16"/>
  <text x="60" y="255" text-anchor="middle">1</text>
  <circle class="hot" cx="100" cy="190" r="16"/>
  <text x="100" y="195" text-anchor="middle">2</text>
  <circle class="hot" cx="140" cy="130" r="16"/>
  <text x="140" y="135" text-anchor="middle">3</text>
  <circle class="w1" cx="180" cy="70" r="16"/>
  <text x="180" y="75" text-anchor="middle">4</text>
  <circle class="w1" cx="240" cy="130" r="16"/>
  <text x="240" y="135" text-anchor="middle">5</text>
  <circle class="w1" cx="160" cy="190" r="16"/>
  <text x="160" y="195" text-anchor="middle">6</text>
  <circle class="w1" cx="60" cy="130" r="16"/>
  <text x="60" y="135" text-anchor="middle">7</text>
  <circle class="w1" cx="530" cy="70" r="16"/>
  <text x="530" y="75" text-anchor="middle">4</text>
  <circle class="hot" cx="430" cy="150" r="16"/>
  <text x="430" y="155" text-anchor="middle">1</text>
  <circle class="hot" cx="490" cy="150" r="16"/>
  <text x="490" y="155" text-anchor="middle">2</text>
  <circle class="hot" cx="550" cy="150" r="16"/>
  <text x="550" y="155" text-anchor="middle">3</text>
  <circle class="w1" cx="610" cy="150" r="16"/>
  <text x="610" y="155" text-anchor="middle">5</text>
  <circle class="w1" cx="670" cy="150" r="16"/>
  <text x="670" y="155" text-anchor="middle">7</text>
  <circle class="w1" cx="550" cy="215" r="16"/>
  <text x="550" y="220" text-anchor="middle">6</text>
  <path class="edge" d="M290 130H385" marker-end="url(#g-u)"/>
</svg>
<figcaption>Path compression. Looking up the representative of 1 walks through 2 and 3 to the root 4, then points all three straight at it. The next lookup of any of them takes one step.</figcaption>
</figure>

```python
class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x):
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:              # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return False
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a                         # smaller tree under larger
        self.size[a] += self.size[b]
        return True

def kruskal(n, edges):
    """edges: (weight, u, v). Returns the edges of a minimum spanning forest."""
    uf = UnionFind(n)
    return [(w, u, v) for w, u, v in sorted(edges) if uf.union(u, v)]

print(kruskal(4, [(4, 0, 1), (1, 1, 2), (3, 0, 2), (7, 2, 3), (5, 1, 3)]))
# [(1, 1, 2), (3, 0, 2), (5, 1, 3)]
```

Union by size alone keeps trees below $\log_2 n$ levels of links. Adding path compression brings the amortised cost per operation to $O(\alpha(n))$, where $\alpha$ is the inverse Ackermann function, at most 4 for any input that could be stored. The structure handles merging only; if edges can also be *removed*, much heavier machinery is needed.

## Flows and matchings

Give each directed edge a capacity and ask how much can be sent from a source $s$ to a sink $t$. The **max-flow min-cut theorem** says the maximum equals the smallest total capacity whose removal separates $s$ from $t$, so finding the flow also finds the bottleneck.

The Ford-Fulkerson method repeatedly finds a path with spare capacity and pushes flow along it. The essential trick is that pushing flow over an edge creates capacity in the *reverse* direction, which lets a later path undo an earlier choice. Choosing each path by BFS (Edmonds-Karp) bounds the work at $O(nm^2)$; Dinic's algorithm improves this to $O(n^2 m)$ and is fast in practice.

The modelling matters more than the algorithm. Assigning workers to jobs is a flow problem: source to each worker, worker to each job they can do, job to sink, all with capacity 1. Integer capacities guarantee an integer solution, so nobody is assigned half a job.

## Easy and hard neighbours

Small changes of wording move a graph problem across the boundary of tractability:

| Efficient | NP-hard |
|---|---|
| Shortest path | Longest simple path |
| Use every *edge* once (Euler tour) | Visit every *vertex* once (Hamiltonian cycle) |
| Cheapest tree joining *all* vertices | Cheapest tree joining a *chosen subset* (Steiner tree) |
| Colouring with 2 colours | Colouring with 3 colours |
| Minimum cut | Maximum cut |

If a problem lands on the right, use small instances, special structure, or [approximation](../advanced/approximation-algorithms/). [Complexity theory](../advanced/complexity-theory/) explains how such problems are proved hard.

## Common mistakes

- **Marking vertices when removed from the BFS queue** instead of when added. The same vertex is queued many times, and dense graphs blow up.
- **Using Dijkstra with negative weights.** It returns wrong answers without any warning.
- **Forgetting disconnected parts.** One traversal covers one component. Loop over all vertices.
- **Summing floating-point weights and testing equality.** Compare with a tolerance, or use integer weights.
- **Building the graph explicitly when it can be generated.** For grids and puzzles the edges are implied.

## See also

- [Core data structures](data-structures.html): the queues, heaps and hash tables used here.
- [Algorithm design techniques](design-techniques.html): greedy arguments and dynamic programming in general.
- [Routing and switching](../technology/networking/routing.html): shortest paths computed by the network itself.
- [Approximation algorithms](../advanced/approximation-algorithms/): what to do about the travelling salesman.
