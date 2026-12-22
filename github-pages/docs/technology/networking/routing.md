---
layout: docs
title: "Networking: Routing & Switching"
description: "How routers pick a path: longest-prefix match, link-state and distance-vector algorithms, OSPF, BGP and its security, NAT and VLANs."
permalink: /docs/technology/networking/routing.html
---

**Routing** chooses a path for packets across interconnected networks; **switching** moves frames between hosts inside one. This page follows both, starting with what a router does to a single packet and working outwards: how its forwarding table is computed, how that differs inside one organization (OSPF, IS-IS) and between tens of thousands of them (BGP), and what NAT and VLANs do at the edge.

## Control Plane and Data Plane

Every router does two separate jobs:

- The **control plane** runs routing protocols, exchanges reachability information with neighbours, and computes the best path to every destination. Its output is the **Routing Information Base (RIB)**.
- The **data plane** (forwarding plane) moves each arriving packet to an output interface, as fast as possible, using a compact **Forwarding Information Base (FIB)** derived from the RIB. In hardware routers the FIB lives in TCAM or specialised lookup memory on the line card.

<figure class="fig fig--wide">
<svg viewBox="0 0 740 310" role="img" aria-label="The control plane collects routes from connected interfaces, static configuration, OSPF or IS-IS and BGP into the RIB, and installs the best ones into the FIB, which the data plane uses to forward packets.">
  <defs><marker id="cp-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="box" x="10" y="28" width="720" height="128" rx="8"/>
  <rect class="box" x="10" y="196" width="720" height="104" rx="8"/>
  <text class="th" x="22" y="48">Control plane</text>
  <text class="t2" x="124" y="48">CPU, milliseconds to seconds</text>
  <text class="th" x="22" y="290">Data plane</text>
  <text class="t2" x="104" y="290">ASIC or NIC, nanoseconds per packet</text>
  <rect class="w1" x="30" y="60" width="118" height="20" rx="3"/>
  <text class="t2" x="89" y="75" text-anchor="middle">Connected</text>
  <path class="edge" d="M150 70L286 88" marker-end="url(#cp-a)"/>
  <rect class="w1" x="30" y="83" width="118" height="20" rx="3"/>
  <text class="t2" x="89" y="98" text-anchor="middle">Static</text>
  <path class="edge" d="M150 93L286 96" marker-end="url(#cp-a)"/>
  <rect class="w1" x="30" y="106" width="118" height="20" rx="3"/>
  <text class="t2" x="89" y="121" text-anchor="middle">OSPF / IS-IS</text>
  <path class="edge" d="M150 116L286 104" marker-end="url(#cp-a)"/>
  <rect class="w1" x="30" y="129" width="118" height="20" rx="3"/>
  <text class="t2" x="89" y="144" text-anchor="middle">BGP</text>
  <path class="edge" d="M150 139L286 112" marker-end="url(#cp-a)"/>
  <rect class="w2" x="290" y="72" width="190" height="56" rx="5"/>
  <text class="th" x="385" y="96" text-anchor="middle">RIB</text>
  <text class="t2" x="385" y="115" text-anchor="middle">every candidate route</text>
  <path class="edge" d="M385 130V212" marker-end="url(#cp-a)"/>
  <text class="t2" x="396" y="180">install the best route per prefix</text>
  <rect class="hot" x="290" y="216" width="190" height="56" rx="5"/>
  <text class="th" x="385" y="240" text-anchor="middle">FIB</text>
  <text class="t2" x="385" y="259" text-anchor="middle">prefix to interface, next hop</text>
  <rect class="w3" x="30" y="226" width="118" height="36" rx="5"/>
  <text x="89" y="249" text-anchor="middle">packet in</text>
  <rect class="w3" x="592" y="226" width="118" height="36" rx="5"/>
  <text x="651" y="249" text-anchor="middle">packet out</text>
  <path class="edge" d="M150 244H286" marker-end="url(#cp-a)"/>
  <path class="edge" d="M482 244H588" marker-end="url(#cp-a)"/>
  <text class="t2" x="218" y="236" text-anchor="middle">longest match</text>
</svg>
<figcaption>Routing protocols never touch ordinary packets. They maintain the RIB; the FIB is the compact copy that every packet is matched against.</figcaption>
</figure>

The split is what makes [software-defined networking](programmable-networks.html) possible: once the control plane is a separate process, it can move to a central controller.

### Longest-Prefix Match

A forwarding table maps **prefixes** (CIDR blocks, see [Layers & Addressing](fundamentals.html)) to next hops. When several prefixes contain the destination, the **most specific one (the longest prefix) wins**:

<figure class="fig fig--wide">
<svg viewBox="0 0 740 222" role="img" aria-label="Prefixes drawn as nested bars. The destination 10.1.2.3 lies inside 0.0.0.0/0, 10.0.0.0/8, 10.1.0.0/16 and 10.1.2.0/24; the /24 is the longest match and wins.">
  <defs><marker id="lp-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="box" x="20" y="46" width="700" height="34" rx="3"/>
  <text class="tm" x="30" y="68">0.0.0.0/0</text>
  <text class="t2" x="710" y="68" text-anchor="end">to the ISP</text>
  <rect class="w1" x="110" y="90" width="540" height="34" rx="3"/>
  <text class="tm" x="120" y="112">10.0.0.0/8</text>
  <text class="t2" x="640" y="112" text-anchor="end">to 192.168.1.1</text>
  <rect class="w2" x="240" y="134" width="330" height="34" rx="3"/>
  <text class="tm" x="250" y="156">10.1.0.0/16</text>
  <text class="t2" x="560" y="156" text-anchor="end">to 192.168.1.2</text>
  <rect class="hot" x="360" y="178" width="150" height="34" rx="3"/>
  <text class="tm th" x="370" y="200">10.1.2.0/24</text>
  <text class="th" x="522" y="200">longest match: to 192.168.1.3</text>
  <rect class="w3" x="600" y="134" width="44" height="34" rx="3"/>
  <text class="t2" x="652" y="156">10.2.0.0/16</text>
  <path class="s2 dash" d="M475 30V212"/>
  <text class="th" x="475" y="22" text-anchor="middle">packet to 10.1.2.3</text>
</svg>
<figcaption>Prefixes are nested ranges of addresses (widths not to scale). The destination falls inside four of the five; the narrowest wins, whatever its metric or source.</figcaption>
</figure>

Longest-prefix match is what allows aggregation (an ISP advertises one /16 upstream) while still permitting exceptions (a customer's more-specific /24 can be routed elsewhere). It is also what makes prefix hijacks effective: a more-specific announcement attracts traffic away from the legitimate, less-specific one. In 2008 Pakistan Telecom announced 208.65.153.0/24, meant only as a local block, and it escaped worldwide. YouTube was announcing 208.65.152.0/22, which contains it, so within minutes most of the internet sent YouTube's traffic to Pakistan.

### Choosing Between Sources: Administrative Distance

When two protocols offer a route to the *same* prefix length, the router needs a tie-breaker between sources before it can compare metrics (which are not comparable across protocols). Cisco calls this **administrative distance**; Juniper calls it **route preference**. Lower is more trusted. Common Cisco defaults:

| Route source | Administrative distance |
|--------------|-------------------------|
| Directly connected | 0 |
| Static | 1 |
| eBGP | 20 |
| EIGRP (internal) | 90 |
| OSPF | 110 |
| IS-IS | 115 |
| RIP | 120 |
| iBGP | 200 |

Setting a static route's distance above the dynamic protocol's (for example 250) makes a **floating static route**: a backup that installs only when the dynamic route disappears.

## Static Routing

A static route is a manually configured entry. It needs no protocol, costs no CPU, and never changes unless an operator changes it, which is both the benefit and the problem. Static routes suit stub networks with a single exit (a branch office, a home network, a server's default gateway) and fail badly anywhere topology changes.

On Linux, routes are managed with `ip route` from iproute2 (the older `route` command from net-tools is deprecated):

```bash
# Show the IPv4 and IPv6 routing tables
ip route show
ip -6 route show

# Ask the kernel which route it would use for a destination (runs the real lookup)
ip route get 10.1.2.3

# Add a route and a default route
sudo ip route add 10.0.0.0/8 via 192.168.1.1 dev eth0
sudo ip route add default via 192.168.1.254 metric 100

# A backup default with a worse metric (used only if the first disappears)
sudo ip route add default via 192.168.2.254 metric 200

# Delete a route
sudo ip route del 10.0.0.0/8
```

Routes added with `ip route` do not survive a reboot; persistent configuration belongs in the distribution's network manager (netplan, NetworkManager, systemd-networkd).

## Routing Algorithms

Dynamic routing protocols are built on one of two families of shortest-path algorithm. Both find least-cost paths through a weighted graph of routers and links; they differ in what each router knows.

| | Link-state | Distance-vector |
|--|-----------|-----------------|
| Each router knows | The full topology (every link and its cost) | Only its neighbours' distance estimates |
| Algorithm | Dijkstra (shortest-path first) | Distributed Bellman–Ford |
| What is sent | Its own links, flooded to every router | Its distance to everywhere, to neighbours only |
| Convergence | Fast; every router recomputes locally | Slower; news propagates hop by hop |
| Failure mode | Memory/CPU cost of the full map | Routing loops, count-to-infinity |
| Protocols | OSPF, IS-IS | RIP, EIGRP (an advanced variant), BGP (path-vector) |

### Link-State: Dijkstra's Algorithm

Every router floods a description of its own links to all others, so each builds an identical **link-state database** and independently runs Dijkstra from itself as root. The result is a shortest-path tree; the first hop along each branch becomes the next hop in the RIB.

```python
import heapq

def dijkstra(graph: dict[str, dict[str, int]], source: str):
    """Shortest-path tree from `source`.

    graph maps each router to {neighbour: link_cost}.
    Returns (distance, first_hop) dicts: first_hop[d] is the neighbour of
    `source` that packets for d should be forwarded to.
    """
    dist = {source: 0}
    first_hop: dict[str, str | None] = {source: None}
    pq = [(0, source)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue                      # stale queue entry
        for v, cost in graph[u].items():
            nd = d + cost
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                # Neighbours of the source are their own first hop;
                # everything else inherits the first hop of its predecessor.
                first_hop[v] = v if u == source else first_hop[u]
                heapq.heappush(pq, (nd, v))
    return dist, first_hop

topology = {
    "A": {"B": 10, "C": 1},
    "B": {"A": 10, "D": 1},
    "C": {"A": 1, "D": 1},
    "D": {"B": 1, "C": 1},
}
dist, nh = dijkstra(topology, "A")
# dist["B"] == 3 (A-C-D-B, not the direct 10-cost link); nh["B"] == "C"
```

<figure class="fig fig--small">
<svg viewBox="0 0 600 236" role="img" aria-label="Four routers. The direct link from A to B costs 10; the path A, C, D, B costs 3 and forms the shortest-path tree.">
  <defs><marker id="sp-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <path class="edge dash" d="M80 115L360 45"/>
  <path class="sa" d="M80 115L220 185"/>
  <path class="sa" d="M220 185L500 185"/>
  <path class="sa" d="M500 185L360 45"/>
  <text x="205" y="68" text-anchor="middle">10</text>
  <text class="th" x="140" y="168" text-anchor="middle">1</text>
  <text class="th" x="360" y="206" text-anchor="middle">1</text>
  <text class="th" x="446" y="112" text-anchor="middle">1</text>
  <circle class="hot" cx="80" cy="115" r="19"/>
  <text class="th" x="80" y="120" text-anchor="middle">A</text>
  <text class="t2" x="80" y="85" text-anchor="middle">distance 0</text>
  <circle class="hot" cx="360" cy="45" r="19"/>
  <text class="th" x="360" y="50" text-anchor="middle">B</text>
  <text class="t2" x="360" y="17" text-anchor="middle">distance 3, via C</text>
  <circle class="hot" cx="220" cy="185" r="19"/>
  <text class="th" x="220" y="190" text-anchor="middle">C</text>
  <text class="t2" x="220" y="227" text-anchor="middle">distance 1, via C</text>
  <circle class="hot" cx="500" cy="185" r="19"/>
  <text class="th" x="500" y="190" text-anchor="middle">D</text>
  <text class="t2" x="500" y="227" text-anchor="middle">distance 2, via C</text>
</svg>
<figcaption>The tree Dijkstra builds from A for the topology in the listing. The direct link to B (dashed) costs 10 and goes unused; three cheap hops cost 3. Only the first hop, C, is installed in A’s forwarding table.</figcaption>
</figure>

With a binary heap this runs in $O((V + E)\log V)$ time. Production implementations add **incremental SPF** (recompute only the affected part of the tree) and **equal-cost multi-path (ECMP)**: when several paths tie, the router keeps all of them and hashes each flow (by its 5-tuple) onto one, spreading load without reordering packets inside a flow.

### Distance-Vector: Bellman–Ford

Each router keeps a vector of its best-known distance to every destination and periodically sends it to its neighbours. On receipt, it applies the Bellman–Ford relaxation:

$$
D_x(y) = \min_{v \in N(x)} \left\{ c(x, v) + D_v(y) \right\}
$$

where $N(x)$ is the set of neighbours of router $x$, $c(x,v)$ is the link cost, and $D_v(y)$ is neighbour $v$'s advertised distance to $y$.

The weakness is **count-to-infinity**. Take routers in a line, A–B–C–D, and let the A–B link fail. B has lost its route, but C still advertises "A, 2 hops", a route that goes *through B*. B cannot know that, so it adopts the route at 3 hops. C then hears 3 from B and moves to 4, and the two count upward together while packets for A bounce between them. RIP defines 16 as infinity to end this, which also limits its networks to 15 hops.

{% include lab.html id="distance-vector" title="Count to infinity" caption="Step through the exchange rounds, or press Play. Link A–B fails in round 2 and bad news travels slowly. Switch to split horizon and the line topology recovers in three rounds. Then try the triangle, where split horizon alone is not enough: the stale route chases itself around the loop." %}

**Split horizon** (never advertise a route back to the neighbour it was learned from) and its stronger form **poison reverse** (advertise it back as infinite) prevent two-router loops. Longer loops need triggered updates and hold-down timers, which only shorten the problem. EIGRP's DUAL algorithm removes it by accepting a new next hop only if that neighbour's own distance is smaller than any distance this router has recently had, a *feasibility condition* that guarantees the neighbour is not routing back through it.

**Path-vector** protocols (BGP) extend the idea by carrying the whole list of networks a route has traversed. A router that sees its own AS number in the path rejects the route, which makes loops impossible without needing a global view.

## Interior Gateway Protocols

An **interior gateway protocol (IGP)** routes within a single administrative domain: an enterprise, a campus, a data centre, or one ISP's backbone.

| Protocol | Type | Metric | Standard | Where it is used today |
|----------|------|--------|----------|------------------------|
| RIPv2 / RIPng | Distance-vector | Hop count (max 15) | RFC 2453 / RFC 2080 | Labs and legacy only |
| EIGRP | Advanced distance-vector (DUAL) | Composite (bandwidth + delay by default) | Cisco; informational RFC 7868 | Cisco-centric enterprises |
| OSPFv2 / OSPFv3 | Link-state | Cost (from interface bandwidth) | RFC 2328 / RFC 5340 | Enterprises, many ISPs |
| IS-IS | Link-state | Cost (configured) | ISO 10589, RFC 1195 | Large ISP backbones, some data centres |

### OSPF

OSPF (Open Shortest Path First) is the most widely deployed open IGP. Its operation has three phases:

1. **Neighbour discovery.** Routers send Hello packets (IP protocol 89, multicast 224.0.0.5) on each interface; matching timers, area, and subnet form an adjacency. On broadcast segments a **Designated Router (DR)** and backup are elected so each router peers with two routers instead of every other one.
2. **Database synchronisation.** Adjacent routers exchange **link-state advertisements (LSAs)** until their link-state databases are identical. LSAs carry a sequence number and age, and are refreshed every 30 minutes.
3. **SPF calculation.** Each router runs Dijkstra over the database and installs the results.

The default cost of an interface is a reference bandwidth divided by the interface bandwidth. The traditional reference of 100 Mbps makes every link of 100 Mbps or faster cost 1, so 1 Gbps and 100 Gbps links look identical; on modern networks set a higher reference (for example `auto-cost reference-bandwidth 400000` for 400 Gbps) consistently on every router, or set costs explicitly.

**Areas** keep the design scalable. Flooding is contained within an area, and **Area Border Routers (ABRs)** summarise one area's prefixes into another. Every area must attach to the **backbone, area 0**:

```mermaid
flowchart TB
    subgraph A0["Area 0 (backbone)"]
        R1["ABR 1"] --- CORE["Core router"] --- R2["ABR 2"]
        CORE --- ASBR["ASBR"]
    end
    subgraph A1["Area 1"]
        H1["Routers + LANs"] --- R1
    end
    subgraph A2["Area 2 (stub)"]
        H2["Routers + LANs"] --- R2
    end
    ASBR --- EXT(["External routes<br/>(BGP, static)"])
```

| LSA type | Originated by | Describes | Scope |
|----------|---------------|-----------|-------|
| 1: Router | Every router | Its own links and costs | Area |
| 2: Network | DR on a broadcast segment | Routers attached to the segment | Area |
| 3: Summary | ABR | Prefixes from other areas | Area |
| 4: ASBR summary | ABR | How to reach an ASBR | Area |
| 5: External | ASBR | Routes redistributed from outside OSPF | Whole domain |
| 7: NSSA external | ASBR in an NSSA | External routes in a not-so-stubby area | NSSA only |

Stub and totally-stubby areas block type 5 (and type 3) LSAs, replacing them with a default route. This suits branch sites that have only one way out.

### IS-IS

IS-IS (Intermediate System to Intermediate System) is the other link-state IGP. It uses the same Dijkstra core but runs directly over Layer 2 rather than over IP, uses a two-level hierarchy (Level 1 within an area, Level 2 between areas) instead of a mandatory backbone area, and carries new information as extensible TLVs. That extensibility is why large service providers favour it: IPv6, traffic-engineering attributes, and segment-routing labels were added without a new protocol version. See [Programmable Networks](programmable-networks.html) for MPLS and segment routing, which typically ride on IS-IS or OSPF.

## BGP: Routing Between Networks

The internet is a network of **autonomous systems (ASes)**: networks under one administrative control, each identified by a 32-bit AS number (originally 16-bit). The **Border Gateway Protocol, version 4** (RFC 4271) is the only protocol used to exchange routes between them. In early December 2026 the global table held about **1.09 million IPv4 prefixes** originated by roughly **80,000 ASes** (APNIC's weekly routing table report, 5 December 2026); the IPv6 table is about a quarter of that size. Long-term trends are charted at [bgp.potaroo.net](https://bgp.potaroo.net/).

BGP differs from an IGP in almost every respect. It is not trying to find the *shortest* path; it is trying to find the *path that satisfies policy* (commercial relationships, traffic engineering, security), and it scales by exchanging only best paths, incrementally.

### Sessions and Messages

BGP runs over TCP port 179 between explicitly configured neighbours. A session between different ASes is **eBGP**; a session within one AS is **iBGP**, which distributes externally learned routes to the AS's other border routers. Because iBGP does not re-advertise iBGP-learned routes (its loop-prevention rule), every iBGP speaker would need a session to every other, a full mesh of $n(n-1)/2$ sessions (4,950 for 100 routers), so large networks use **route reflectors** instead.

| Message | Purpose |
|---------|---------|
| OPEN | Start a session; negotiate AS number, hold time, and capabilities (4-byte ASNs, address families, add-path) |
| UPDATE | Advertise new routes (NLRI + path attributes) and/or withdraw old ones |
| KEEPALIVE | Prove liveness; typically sent every third of the hold time (commonly 60 s of a 180 s hold time, or 30/90 s) |
| NOTIFICATION | Report an error and close the session |
| ROUTE-REFRESH | Ask a peer to resend its routes after a policy change |

Hold timers detect a dead peer slowly; production networks pair BGP with **BFD** (Bidirectional Forwarding Detection) for sub-second failure detection.

The session itself is a finite-state machine:

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Connect: start
    Connect --> OpenSent: TCP established, OPEN sent
    Connect --> Active: TCP failed
    Active --> OpenSent: TCP established, OPEN sent
    Active --> Connect: retry
    OpenSent --> OpenConfirm: valid OPEN received
    OpenConfirm --> Established: KEEPALIVE received
    Established --> Established: UPDATE / KEEPALIVE
    OpenSent --> Idle: error
    OpenConfirm --> Idle: error / hold timer
    Established --> Idle: NOTIFICATION / hold timer
```

A session stuck in **Active** is the classic misconfiguration symptom: the router is trying and failing to establish TCP (wrong neighbour address, ACL blocking port 179, or no route to the peer).

### Path Attributes and Best-Path Selection

Each route carries **path attributes**. The important ones:

| Attribute | Meaning | Scope |
|-----------|---------|-------|
| AS_PATH | The ASes the route has passed through; used for loop detection and as a length metric | Carried everywhere |
| NEXT_HOP | The address to forward to | Carried everywhere |
| ORIGIN | How the route entered BGP: IGP, EGP, or incomplete | Carried everywhere |
| LOCAL_PREF | Operator preference for an exit point (higher wins) | Within one AS only |
| MED (MULTI_EXIT_DISC) | A hint to a neighbouring AS about which of your links to use (lower wins) | Sent to one neighbour AS |
| COMMUNITY / LARGE_COMMUNITY | Tags that trigger policy (for example "do not export", "prepend 2x toward Europe") | Optional, transitive |

When a router holds several routes for the same prefix, it applies the decision process in order, stopping at the first step that breaks the tie. The common vendor ordering is:

1. Discard routes whose NEXT_HOP is unreachable.
2. Highest **weight** (Cisco-specific, local to the router).
3. Highest **LOCAL_PREF**.
4. Prefer routes originated locally.
5. Shortest **AS_PATH**.
6. Lowest **ORIGIN** (IGP < EGP < incomplete).
7. Lowest **MED**, by default compared only between routes from the same neighbouring AS.
8. Prefer **eBGP** over iBGP.
9. Lowest IGP cost to the NEXT_HOP ("hot-potato" routing: hand traffic off at the nearest exit).
10. Oldest eBGP route, then lowest router ID, then lowest neighbour address.

Because LOCAL_PREF is evaluated before AS_PATH length, **policy beats distance**: an operator that sets a higher LOCAL_PREF on routes from a customer will use that customer path even if a peer offers a shorter one.

### Policy: Customers, Peers, and Providers

Inter-domain routing is shaped by money. Two ASes typically have one of two relationships: **customer–provider** (the customer pays for transit) or **settlement-free peering** (two networks exchange their own and their customers' traffic for free). The resulting export rules (the Gao–Rexford model) are:

| Route learned from | Export to customers | Export to peers | Export to providers |
|--------------------|---------------------|-----------------|---------------------|
| A customer | Yes | Yes | Yes |
| A peer | Yes | No | No |
| A provider | Yes | No | No |

Paths that follow these rules are **valley-free**: traffic climbs from customer to provider, crosses at most one peering link, and descends. It never goes down to a customer and back up again. Import policy usually mirrors the economics: LOCAL_PREF customer > peer > provider, so a network prefers routes it is paid to carry.

<figure class="fig fig--wide">
<svg viewBox="0 0 740 322" role="img" aria-label="Two copies of an AS hierarchy. On the left traffic goes from ISP X up to its provider, across a peering link and down to ISP Y. On the right it goes down through a shared customer S and up again.">
  <defs><marker id="gr-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="180" y="20" text-anchor="middle">Valley-free path from X to Y</text>
  <path class="edge dash" d="M100 70L260 70"/>
  <path class="edge" d="M100 70L100 170"/>
  <path class="edge" d="M260 70L260 170"/>
  <path class="edge" d="M100 170L180 260"/>
  <path class="edge" d="M260 170L180 260"/>
  <text class="t2" x="180" y="61" text-anchor="middle">peers</text>
  <rect class="box" x="56" y="54" width="88" height="32" rx="4"/>
  <text x="100" y="75" text-anchor="middle">Transit 1</text>
  <rect class="box" x="216" y="54" width="88" height="32" rx="4"/>
  <text x="260" y="75" text-anchor="middle">Transit 2</text>
  <rect class="box" x="56" y="154" width="88" height="32" rx="4"/>
  <text x="100" y="175" text-anchor="middle">ISP X</text>
  <rect class="box" x="216" y="154" width="88" height="32" rx="4"/>
  <text x="260" y="175" text-anchor="middle">ISP Y</text>
  <rect class="box" x="136" y="244" width="88" height="32" rx="4"/>
  <text x="180" y="265" text-anchor="middle">Customer S</text>
  <path class="sa" d="M40 178V62Q40 38 64 38H296Q320 38 320 62V178" marker-end="url(#gr-a)"/>
  <text class="t2" x="180" y="130" text-anchor="middle">up, across once, down</text>
  <text class="t2" x="180" y="300" text-anchor="middle">Every network on the path is paid by a customer</text>
  <text class="th" x="550" y="20" text-anchor="middle">Route leak through a customer</text>
  <path class="edge dash" d="M470 70L630 70"/>
  <path class="edge" d="M470 70L470 170"/>
  <path class="edge" d="M630 70L630 170"/>
  <path class="edge" d="M470 170L550 260"/>
  <path class="edge" d="M630 170L550 260"/>
  <text class="t2" x="550" y="61" text-anchor="middle">peers</text>
  <rect class="box" x="426" y="54" width="88" height="32" rx="4"/>
  <text x="470" y="75" text-anchor="middle">Transit 1</text>
  <rect class="box" x="586" y="54" width="88" height="32" rx="4"/>
  <text x="630" y="75" text-anchor="middle">Transit 2</text>
  <rect class="box" x="426" y="154" width="88" height="32" rx="4"/>
  <text x="470" y="175" text-anchor="middle">ISP X</text>
  <rect class="box" x="586" y="154" width="88" height="32" rx="4"/>
  <text x="630" y="175" text-anchor="middle">ISP Y</text>
  <rect class="w2" x="506" y="244" width="88" height="32" rx="4"/>
  <text x="550" y="265" text-anchor="middle">Customer S</text>
  <path class="s2" d="M422 192V240Q422 288 470 288H630Q678 288 678 240V192" marker-end="url(#gr-a)"/>
  <text class="t2" x="550" y="130" text-anchor="middle">down, then up</text>
  <text class="t2" x="550" y="310" text-anchor="middle">S carries traffic between its two providers for free</text>
</svg>
<figcaption>Solid links are customer to provider (provider above), the dashed link is peering. On the right, S re-advertised Y’s routes to X. X prefers routes learned from customers, so the leak attracts the traffic even though S cannot carry it.</figcaption>
</figure>

A **route leak** is a violation of these rules, usually by accident. The classic case is the one drawn on the right: a multi-homed customer re-advertises one provider's routes to the other and becomes unintended transit.

### A Minimal eBGP Configuration

An example using [FRRouting](https://frrouting.org/), the open-source routing suite used on Linux routers, SONiC switches, and in Kubernetes networking. Recent FRR releases refuse to import or export any eBGP route until a policy is applied (`bgp ebgp-requires-policy`, on by default), which prevents the accidental full-table leak:

```text
router bgp 64500
 bgp router-id 192.0.2.1
 neighbor 198.51.100.1 remote-as 64501
 neighbor 198.51.100.1 description transit-provider
 !
 address-family ipv4 unicast
  network 203.0.113.0/24
  neighbor 198.51.100.1 prefix-list OUR-PREFIXES out
  neighbor 198.51.100.1 route-map FROM-TRANSIT in
 exit-address-family
!
ip prefix-list OUR-PREFIXES seq 10 permit 203.0.113.0/24
!
route-map FROM-TRANSIT permit 10
 set local-preference 100
```

The outbound prefix-list is the important part: it ensures this AS only ever announces its own address space.

### BGP Inside the Data Centre

BGP is also used as an IGP. Large data centres build Clos (leaf–spine) fabrics where every switch runs eBGP with a private ASN, as described in RFC 7938. BGP's simple, per-session state and fine-grained policy scale better there than flooding a link-state database across tens of thousands of switches, and ECMP across spines comes for free. The same fabrics commonly run **EVPN** (a BGP address family) to carry Layer-2 and Layer-3 overlays over VXLAN.

## Routing Security

BGP was designed for a small community of trusted operators: by default a router believes whatever its neighbours announce. Any AS can originate any prefix, and a more-specific announcement wins by longest-prefix match. Besides the 2008 YouTube hijack [described above](#longest-prefix-match), notable incidents include the June 2019 route leak through a small ISP that briefly diverted traffic for large parts of the internet. The October 2021 Facebook outage was the opposite failure: a maintenance command disconnected Facebook's backbone, and its DNS sites, seeing no data centres, withdrew their own routes as designed.

The defences are layered:

| Mechanism | What it validates | Status |
|-----------|-------------------|--------|
| Prefix filtering (IRR-based) | Customers only announce their registered prefixes | Standard practice; IRR data quality varies |
| **RPKI Route Origin Validation (ROV)** | The *origin* AS is authorised to announce the prefix | Widely deployed by large transit and cloud networks |
| **ASPA** (Autonomous System Provider Authorization) | The AS_PATH follows declared customer–provider relationships (catches leaks and many forged paths) | Submitted to the IESG as a proposed standard in 2026, not yet an RFC in December; roughly 2,400 objects registered by mid-2026; verification in OpenBGPD and BIRD |
| BGPsec (RFC 8205) | Every hop of the AS_PATH is cryptographically signed | Standardised, but effectively undeployed due to cost |
| MANRS | Operator commitment to filtering, anti-spoofing, and coordination | Industry programme |

**RPKI** (Resource Public Key Infrastructure) lets the holder of an address block sign a **Route Origin Authorization (ROA)** stating which AS may originate it and the maximum prefix length allowed. Routers fetch validated ROA data from a local validator over the RTR protocol and classify every route:

```mermaid
flowchart TD
    RIR["RIR trust anchors<br/>(ARIN, RIPE, APNIC, ...)"] --> REPO["Signed ROAs<br/>in RPKI repositories"]
    REPO --> VAL["Relying-party validator<br/>(Routinator, rpki-client)"]
    VAL -->|RTR protocol| RTR["Border router"]
    ANN(["BGP UPDATE:<br/>prefix + origin AS"]) --> RTR
    RTR --> V{"Covered by a ROA?"}
    V -->|No| NF["NotFound: accept"]
    V -->|Yes, origin and length match| OK["Valid: accept"]
    V -->|Yes, mismatch| BAD["Invalid: drop"]
```

ROV stops accidental mis-originations and naive hijacks, but not an attacker who forges the correct origin AS at the end of a fake path. That gap is what ASPA and BGPsec address.

## NAT (Network Address Translation)

Network Address Translation rewrites IP addresses (and usually ports) as packets cross a boundary. It was introduced as a stop-gap for IPv4 address exhaustion and became permanent. Almost every home and enterprise network sits behind it.

| Type | Mapping | Typical use |
|------|---------|-------------|
| Static NAT | One private address ↔ one public address, permanently | Exposing a single internal server |
| Dynamic NAT | Private addresses draw from a pool of public addresses | Rare today |
| **PAT / NAPT / "masquerade"** | Many private addresses share one public address, distinguished by port | Home routers, cloud NAT gateways |
| **CGNAT** (carrier-grade NAT) | A second PAT layer inside the ISP, using 100.64.0.0/10 (RFC 6598) | Mobile networks and IPv4-short ISPs |
| NAT64 / DNS64 | IPv6-only clients reach IPv4 servers | IPv6-only mobile and data-centre networks |

With PAT, the router keeps a translation table keyed by the connection and rewrites the source address and port on the way out, and the destination on the way back:

```mermaid
sequenceDiagram
    participant H as Host 192.168.1.10
    participant R as NAT router<br/>(public 203.0.113.5)
    participant S as Server 198.51.100.7
    H->>R: src 192.168.1.10:51000 → dst 198.51.100.7:443
    Note over R: Allocate public port 40001<br/>record 40001 ↔ 192.168.1.10:51000
    R->>S: src 203.0.113.5:40001 → dst 198.51.100.7:443
    S->>R: src 198.51.100.7:443 → dst 203.0.113.5:40001
    Note over R: Look up 40001, rewrite destination
    R->>H: src 198.51.100.7:443 → dst 192.168.1.10:51000
```

Consequences worth knowing:

- **Inbound connections fail by default**: there is no table entry until an inside host sends first. Port forwarding (a static entry), UPnP/PCP, or NAT traversal (STUN, TURN and ICE, used by WebRTC) work around it.
- **NAT is not a firewall**, though it blocks unsolicited inbound traffic as a side effect. Stateful filtering is a separate policy.
- **State is finite.** One public address has about 64,000 ports per destination; CGNAT deployments must ration ports per subscriber and log mappings for abuse tracing.
- Idle mappings time out (UDP mappings often after 30 seconds to a few minutes), which is why long-lived connections send keepalives.

On Linux, PAT is a single nftables rule (nftables has replaced iptables as the kernel's packet-filtering framework):

```bash
sudo nft add table ip nat
sudo nft add chain ip nat postrouting '{ type nat hook postrouting priority srcnat; }'
sudo nft add rule ip nat postrouting oifname "eth0" masquerade
sudo sysctl -w net.ipv4.ip_forward=1
```

IPv6 removes the address shortage that motivated NAT, and end-to-end addressing is the norm there; the cloud equivalent is covered in [Cloud Networking](cloud-networking.html).

## Switching and VLANs

Within one Layer-2 network, **switches** forward Ethernet frames by MAC address. A switch is a **learning bridge**:

1. On each incoming frame it records *source MAC → ingress port* in its MAC address table (entries age out after about 300 seconds by default).
2. It looks up the *destination MAC*. If known, it forwards out that one port; if unknown, or if the address is broadcast, it **floods** out every port in the same VLAN except the ingress port.

Flooding is what makes Layer 2 plug-and-play, and also what makes loops catastrophic: Ethernet frames have no TTL, so a looped broadcast circulates forever (a **broadcast storm**). The **Spanning Tree Protocol** family prevents this by electing a root bridge and blocking redundant ports until they are needed. The original 802.1D STP took 30–50 seconds to converge; **Rapid STP** (802.1w, now part of 802.1Q) converges in about a second, and **MSTP** runs separate trees per VLAN group. Modern data centres avoid the problem altogether by routing at every switch (leaf–spine Layer 3) and carrying any needed Layer-2 segments in overlays.

### VLANs (IEEE 802.1Q)

A **Virtual LAN** splits one physical switch fabric into several isolated broadcast domains. Hosts in different VLANs cannot talk at Layer 2 even on the same switch; traffic between them must be routed, which is where security policy is enforced. Typical uses are separating departments, guest Wi-Fi, voice phones, IoT devices, and management interfaces.

A frame crossing a **trunk** link (switch to switch, or switch to router/hypervisor) carries a 4-byte 802.1Q tag inserted after the source MAC address:

<figure class="fig fig--wide">
<svg viewBox="0 0 740 234" role="img" aria-label="An Ethernet frame without and with the 4-byte 802.1Q tag, which is inserted between the source address and the type field. The tag holds TPID, PCP, DEI and a 12-bit VLAN ID.">
  <rect class="w1" x="20" y="26" width="120" height="38"/>
  <text x="80" y="44" text-anchor="middle">Destination</text>
  <text class="t2" x="80" y="59" text-anchor="middle">6 B</text>
  <rect class="w1" x="140" y="26" width="120" height="38"/>
  <text x="200" y="44" text-anchor="middle">Source</text>
  <text class="t2" x="200" y="59" text-anchor="middle">6 B</text>
  <rect class="box" x="260" y="26" width="80" height="38"/>
  <text x="300" y="44" text-anchor="middle">Type</text>
  <text class="t2" x="300" y="59" text-anchor="middle">2 B</text>
  <rect class="box" x="340" y="26" width="230" height="38"/>
  <text x="455" y="44" text-anchor="middle">Payload</text>
  <text class="t2" x="455" y="59" text-anchor="middle">46 to 1500 B</text>
  <rect class="box" x="570" y="26" width="60" height="38"/>
  <text x="600" y="44" text-anchor="middle">FCS</text>
  <text class="t2" x="600" y="59" text-anchor="middle">4 B</text>
  <rect class="w1" x="20" y="112" width="120" height="38"/>
  <text x="80" y="130" text-anchor="middle">Destination</text>
  <text class="t2" x="80" y="145" text-anchor="middle">6 B</text>
  <rect class="w1" x="140" y="112" width="120" height="38"/>
  <text x="200" y="130" text-anchor="middle">Source</text>
  <text class="t2" x="200" y="145" text-anchor="middle">6 B</text>
  <rect class="hot" x="260" y="112" width="90" height="38"/>
  <text x="305" y="130" text-anchor="middle">802.1Q tag</text>
  <text class="t2" x="305" y="145" text-anchor="middle">4 B</text>
  <rect class="box" x="350" y="112" width="80" height="38"/>
  <text x="390" y="130" text-anchor="middle">Type</text>
  <text class="t2" x="390" y="145" text-anchor="middle">2 B</text>
  <rect class="box" x="430" y="112" width="230" height="38"/>
  <text x="545" y="130" text-anchor="middle">Payload</text>
  <text class="t2" x="545" y="145" text-anchor="middle">46 to 1500 B</text>
  <rect class="box" x="660" y="112" width="60" height="38"/>
  <text x="690" y="130" text-anchor="middle">FCS</text>
  <text class="t2" x="690" y="145" text-anchor="middle">4 B</text>
  <text class="th" x="20" y="18">Untagged frame (access port)</text>
  <text class="th" x="20" y="104">Tagged frame (trunk port)</text>
  <path class="edge dash" d="M260 150L20 184M350 150L720 184"/>
  <rect class="box" x="20" y="184" width="350" height="38"/>
  <text x="195" y="202" text-anchor="middle">TPID 0x8100</text>
  <text class="t2" x="195" y="217" text-anchor="middle">16 bits</text>
  <rect class="box" x="370" y="184" width="65.6" height="38"/>
  <text class="t2" x="402.8" y="202" text-anchor="middle">PCP</text>
  <text class="t2" x="402.8" y="217" text-anchor="middle">3</text>
  <rect class="box" x="435.6" y="184" width="21.9" height="38"/>
  <text class="t2" x="446.6" y="202" text-anchor="middle">DEI</text>
  <text class="t2" x="446.6" y="217" text-anchor="middle">1</text>
  <rect class="hot" x="457.5" y="184" width="262.5" height="38"/>
  <text x="588.8" y="202" text-anchor="middle">VLAN ID (1 to 4094)</text>
  <text class="t2" x="588.8" y="217" text-anchor="middle">12 bits</text>
</svg>
<figcaption>Where the tag goes. The PCP bits carry a priority class, DEI marks frames that may be dropped first, and VLAN IDs 0 and 4095 are reserved.</figcaption>
</figure>

**Access ports** belong to one VLAN and carry untagged frames to end hosts; **trunk ports** carry many VLANs, tagged. The one untagged VLAN on a trunk is the **native VLAN**. Leave it unused, since mismatches and VLAN-hopping attacks exploit it.

```mermaid
flowchart LR
    subgraph SW1["Switch 1"]
        P1["Gi0/1 access<br/>VLAN 10"]
        P2["Gi0/2 access<br/>VLAN 20"]
    end
    subgraph SW2["Switch 2"]
        P3["Gi0/1 access<br/>VLAN 10"]
    end
    PC1["Sales PC"] --- P1
    PC2["Guest PC"] --- P2
    PC3["Sales PC"] --- P3
    SW1 ===|"Trunk: tagged 10, 20"| SW2
    SW1 ===|"Trunk"| RTR["Router / L3 switch<br/>inter-VLAN routing"]
```

Cisco IOS-style configuration:

```text
vlan 10
 name Sales
vlan 20
 name Guest
!
interface GigabitEthernet0/1
 switchport mode access
 switchport access vlan 10
 spanning-tree portfast
!
interface GigabitEthernet0/24
 switchport mode trunk
 switchport trunk allowed vlan 10,20
 switchport trunk native vlan 999
 switchport nonegotiate
```

Linux creates a VLAN sub-interface on a trunk like this:

```bash
sudo ip link add link eth0 name eth0.10 type vlan id 10
sudo ip addr add 10.10.0.1/24 dev eth0.10
sudo ip link set eth0.10 up
```

**Inter-VLAN routing** is done either by a router with one sub-interface per VLAN on a single trunk ("router on a stick") or, more commonly, by a Layer-3 switch with a **switched virtual interface (SVI)** per VLAN acting as each subnet's default gateway.

The 12-bit VLAN ID limits a network to 4,094 segments, too few for multi-tenant clouds. **VXLAN** (RFC 7348) encapsulates Ethernet frames in UDP (port 4789) with a 24-bit segment ID (about 16 million segments) and lets Layer-2 segments stretch over a routed Layer-3 fabric, typically with BGP EVPN as its control plane.

## See also

- [Layers & Addressing](fundamentals.html): prefixes, masks and the subnet calculator.
- [Programmable Networks](programmable-networks.html): SDN, MPLS, segment routing and EVPN overlays.
- [Cloud Networking](cloud-networking.html): route tables, NAT gateways and anycast in a VPC.
- [Graphs & Search](../../algorithms/graphs-and-search.html): Dijkstra and Bellman–Ford as algorithms.
- [Attacks & Network Defense](../cybersecurity/attacks-and-defense.html): attacks on network infrastructure.
