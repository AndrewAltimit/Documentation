---
layout: docs
title: "Networking: Cloud Networking"
description: "Virtual networks, address plans, routing, filtering, load balancing, CDNs, NAT and private endpoints, and what each costs you when it is wrong."
permalink: /docs/technology/networking/cloud-networking.html
---

A cloud network is a data-centre network turned into API resources: address space, routers, firewalls, NAT boxes and load balancers that exist as configuration on the provider's fabric. The ideas are ordinary networking. What changes is that a wrong route table or an open security group takes seconds to create and nobody walks past the cable. This page works from the address plan upwards, using AWS names, with the Azure and Google Cloud equivalents where they differ.

## Virtual networks

A **virtual private cloud** (VPC) is an isolated network inside a provider's infrastructure, with your own address range, routing and gateways. The "wires" are [overlays](programmable-networks.html#overlays-vxlan-geneve-and-evpn): the hypervisor or a card in the host wraps each packet and delivers it to the host of the destination. There is no broadcast domain and no switch to configure. In AWS nothing enters or leaves until you attach a gateway and add a route to it.

| Concept | AWS | Azure | Google Cloud |
|---------|-----|-------|--------------|
| Virtual network | VPC (regional) | Virtual Network, VNet (regional) | VPC network (**global**; subnets are regional) |
| Subnet scope | One Availability Zone | Whole region | Whole region |
| Instance-level firewall | Security group (stateful) | Network security group, NSG (stateful; on subnet or NIC) | VPC firewall rules and policies (stateful) |
| Subnet-level stateless filter | Network ACL | (none; NSGs cover it) | (none) |
| Internet access | Internet gateway | Implicit, via public IP, NAT gateway, or load balancer | Implicit, via external IP or Cloud NAT |
| Outbound-only NAT | NAT gateway | NAT Gateway | Cloud NAT |
| Private access to managed services | Gateway/interface endpoints, PrivateLink | Private Endpoint / Private Link | Private Service Connect, Private Google Access |
| Hub for many networks | Transit Gateway, Cloud WAN | Virtual WAN, hub VNet | Network Connectivity Center |
| Dedicated private circuit | Direct Connect | ExpressRoute | Cloud Interconnect |

The scope difference matters for design. In AWS a subnet lives in one Availability Zone, so a highly available tier needs one subnet per zone; in Azure and Google Cloud a single subnet spans the region.

### Choosing an Address Range

A VPC is defined by one or more CIDR blocks, which fix how many addresses it has and, more importantly, whether it can ever be connected to other networks. **Two networks with overlapping ranges cannot route to each other** without NAT. Renumbering a running network means touching every machine in it, so this is the decision that is hardest to undo. Private ranges come from RFC 1918:

| Range | CIDR | Addresses | Typical use |
|-------|------|-----------|-------------|
| `10.0.0.0` to `10.255.255.255` | `10.0.0.0/8` | ~16.7M | Enterprise plans, subdivided per region, account, and environment |
| `172.16.0.0` to `172.31.255.255` | `172.16.0.0/12` | ~1M | Mid-size plans; note Docker's default bridge uses `172.17.0.0/16` |
| `192.168.0.0` to `192.168.255.255` | `192.168.0.0/16` | ~65K | Home and lab networks; avoid for cloud to prevent VPN clashes |

Practical rules:

- **Allocate from a central plan** (a spreadsheet at small scale, an IP address manager such as AWS VPC IPAM at larger scale) so that no two VPCs, on-premises sites, or partner networks overlap.
- **Size for growth.** A /16 per VPC is common; container platforms consume addresses fast, because each Kubernetes pod can take a VPC IP. Secondary CIDRs can be added later, and some teams place pod networks in the CGNAT range `100.64.0.0/10` to save RFC 1918 space.
- **Expect reserved addresses.** AWS reserves the first four and the last address of every subnet (network, VPC router, DNS, future use, broadcast), so a /24 has 251 usable addresses. Azure also reserves five; Google Cloud reserves four.
- **Plan IPv6 too.** Globally unique IPv6 blocks (in AWS, a /56 per VPC and a /64 per subnet) cannot overlap with anybody else's.

For the subnet arithmetic itself, see [Layers & Addressing](fundamentals.html#subnetting-and-cidr).

```python
import ipaddress

def plan_subnets(vpc_cidr: str, new_prefix: int, reserved: int = 5):
    """Split a VPC range into equal subnets, accounting for cloud reservations."""
    for subnet in ipaddress.ip_network(vpc_cidr).subnets(new_prefix=new_prefix):
        yield str(subnet), subnet.num_addresses - reserved

# A /16 split into /20s: 16 subnets of 4,091 usable addresses each (AWS rules)
for cidr, usable in list(plan_subnets("10.0.0.0/16", 20))[:3]:
    print(cidr, usable)
```

## Subnets and Route Tables

Subnets divide a VPC into segments; each subnet is associated with a route table that decides where its traffic goes. Together they implement the public/private split that almost every cloud architecture uses.

### Public and Private Subnets

Nothing about a subnet itself is public or private; **the route table decides**. A subnet is public if its route table sends the default route `0.0.0.0/0` to an **internet gateway** and its instances have public addresses. A private subnet has no such route: its default route points at a **NAT gateway** (outbound only), a firewall appliance, a transit gateway, or nowhere.

The canonical layout spreads each tier across at least two Availability Zones:

<figure class="fig fig--wide">
<svg viewBox="0 0 720 412" role="img" aria-label="VPC with two availability zones. Each zone has a public subnet with load balancer nodes, a private application subnet and a private data subnet. The internet gateway reaches only the public subnets. The application subnets reach out through a NAT gateway">
<defs><marker id="cl-v" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<rect class="box" x="20" y="74" width="560" height="330" rx="8"/>
<text class="th" x="34" y="96">VPC 10.0.0.0/16</text>
<path class="edge dash" d="M120 106H335V396H120Z"/>
<text class="th" x="132" y="125">Zone A</text>
<rect class="w1" x="132" y="136" width="190" height="62" rx="5"/>
<text class="th" x="227" y="154" text-anchor="middle">load balancer node</text>
<text class="tm" x="227" y="172" text-anchor="middle">10.0.0.0/24</text>
<text class="t2" x="227" y="189" text-anchor="middle">default → internet gateway</text>
<rect class="w3" x="132" y="222" width="190" height="62" rx="5"/>
<text class="th" x="227" y="240" text-anchor="middle">application servers</text>
<text class="tm" x="227" y="258" text-anchor="middle">10.0.10.0/24</text>
<text class="t2" x="227" y="275" text-anchor="middle">default → NAT gateway</text>
<rect class="w4" x="132" y="308" width="190" height="62" rx="5"/>
<text class="th" x="227" y="326" text-anchor="middle">database</text>
<text class="tm" x="227" y="344" text-anchor="middle">10.0.20.0/24</text>
<text class="t2" x="227" y="361" text-anchor="middle">no default route</text>
<path class="edge" d="M227 198V220" marker-end="url(#cl-v)"/>
<path class="edge" d="M227 284V306" marker-end="url(#cl-v)"/>
<path class="edge dash" d="M350 106H565V396H350Z"/>
<text class="th" x="553" y="125" text-anchor="end">Zone B</text>
<rect class="w1" x="362" y="136" width="190" height="62" rx="5"/>
<text class="th" x="457" y="154" text-anchor="middle">load balancer node</text>
<text class="tm" x="457" y="172" text-anchor="middle">10.0.1.0/24</text>
<text class="t2" x="457" y="189" text-anchor="middle">default → internet gateway</text>
<rect class="w3" x="362" y="222" width="190" height="62" rx="5"/>
<text class="th" x="457" y="240" text-anchor="middle">application servers</text>
<text class="tm" x="457" y="258" text-anchor="middle">10.0.11.0/24</text>
<text class="t2" x="457" y="275" text-anchor="middle">default → NAT gateway</text>
<rect class="w4" x="362" y="308" width="190" height="62" rx="5"/>
<text class="th" x="457" y="326" text-anchor="middle">database</text>
<text class="tm" x="457" y="344" text-anchor="middle">10.0.21.0/24</text>
<text class="t2" x="457" y="361" text-anchor="middle">no default route</text>
<path class="edge" d="M457 198V220" marker-end="url(#cl-v)"/>
<path class="edge" d="M457 284V306" marker-end="url(#cl-v)"/>
<text class="t2" x="32" y="164">Public</text>
<text class="t2" x="32" y="250">Private</text>
<text class="t2" x="32" y="266">app</text>
<text class="t2" x="32" y="336">Private</text>
<text class="t2" x="32" y="352">data</text>
<rect class="box" x="290" y="6" width="100" height="34" rx="5"/>
<text class="th" x="340" y="28" text-anchor="middle">Internet</text>
<rect class="hot" x="275" y="57" width="130" height="34" rx="5"/>
<text class="th" x="340" y="79" text-anchor="middle">Internet gateway</text>
<path class="edge" d="M340 40V55" marker-start="url(#cl-v)" marker-end="url(#cl-v)"/>
<path class="edge" d="M300 91L245 134" marker-end="url(#cl-v)"/>
<path class="edge" d="M380 91L440 134" marker-end="url(#cl-v)"/>
<rect class="w2" x="604" y="222" width="106" height="62" rx="5"/>
<text class="th" x="657" y="250" text-anchor="middle">NAT gateway</text><text class="t2" x="657" y="267" text-anchor="middle">outbound only</text>
<path class="s2 dash" d="M552 253H602" marker-end="url(#cl-v)"/>
<path class="s2 dash" d="M657 222V74H407" marker-end="url(#cl-v)"/>
<path class="s2 dash" d="M216 284V296H580V268H602" marker-end="url(#cl-v)"/>
</svg>
<figcaption>The standard three-tier layout. The subnets differ only in their default route. Inbound traffic (solid) can reach only the load balancer; application servers can start connections outward through NAT (dashed); the database has no path to the internet in either direction. The NAT gateway belongs to the VPC and is drawn outside only to keep the lines apart.</figcaption>
</figure>

Inbound requests terminate at the load balancer in the public tier; application servers in private subnets are unreachable from the internet but can reach out through NAT for patches and APIs; the data tier has no internet path at all. The [VPC path lab](../aws/networking.html#following-a-packet) on the AWS page lets you send packets through such a layout and see which rule stops them.

### How a Route Table Decides

Route tables use the same **longest-prefix-match** rule as any IP router: among the routes whose prefix contains the destination, the most specific wins. Every VPC route table has an implicit `local` route for the VPC's own CIDR, so traffic within the VPC always stays inside it; everything else falls through to broader routes and finally to the default `0.0.0.0/0`.

| Destination | Target | Effect |
|-------------|--------|--------|
| `10.0.0.0/16` | local | Traffic within the VPC |
| `10.50.0.0/16` | pcx-1234 (peering) | Traffic to a peered VPC |
| `192.168.0.0/16` | tgw-5678 (transit gateway) | Traffic to on-premises via the hub |
| `0.0.0.0/0` | nat-9abc | Everything else leaves through NAT |

```python
import ipaddress

def route_lookup(dest_ip: str, routes: list[tuple[str, str]]) -> str | None:
    """Return the target of the longest matching prefix, as a VPC router does."""
    dest = ipaddress.ip_address(dest_ip)
    matches = [(ipaddress.ip_network(cidr), target) for cidr, target in routes
               if dest in ipaddress.ip_network(cidr)]
    return max(matches, key=lambda m: m[0].prefixlen)[1] if matches else None

routes = [("10.0.0.0/16", "local"), ("10.50.0.0/16", "pcx-1234"),
          ("192.168.0.0/16", "tgw-5678"), ("0.0.0.0/0", "nat-9abc")]
print(route_lookup("10.0.20.5", routes))      # local
print(route_lookup("192.168.4.1", routes))    # tgw-5678
print(route_lookup("203.0.113.7", routes))    # nat-9abc
```

### Stateful and Stateless Filtering

AWS has two filtering layers, and the difference between them is a common source of broken connectivity:

| | Security group | Network ACL |
|---|---|---|
| Attached to | Network interface (instance, load balancer, endpoint) | Subnet |
| State | **Stateful**: return traffic for an allowed flow is allowed automatically | **Stateless**: each packet is evaluated alone, so return traffic needs its own rule |
| Rules | Allow only | Allow and deny, evaluated in rule-number order |
| Can reference | Other security groups (e.g. "allow 5432 from the app tier's SG") | CIDR blocks only |
| Typical role | Primary, fine-grained policy | Coarse subnet backstop, explicit deny lists |

With a NACL, forgetting to allow the **ephemeral port range** (1024-65535) for return traffic is the classic mistake: requests leave, replies are dropped. Security groups avoid this, and their ability to reference each other expresses tier-to-tier policy without hard-coding addresses, which is why they carry most of the policy in practice. Azure NSGs and Google Cloud firewall rules are also stateful. The mechanics of stateful inspection are covered in [Performance, QoS & Security](performance-and-security.html#firewalls).

## Connecting Networks

Organisations end up with many VPCs, split by team, environment and region, plus on-premises sites. Three patterns connect them.

<figure class="fig">
<svg viewBox="0 0 720 332" role="img" aria-label="Six VPCs joined by fifteen peering links on the left, and the same six joined to one central hub by six attachments on the right">
<path class="edge" d="M170 60L256.6 110"/>
<path class="edge" d="M170 60L256.6 210"/>
<path class="edge" d="M170 60L170 260"/>
<path class="edge" d="M170 60L83.4 210"/>
<path class="edge" d="M170 60L83.4 110"/>
<path class="edge" d="M256.6 110L256.6 210"/>
<path class="edge" d="M256.6 110L170 260"/>
<path class="edge" d="M256.6 110L83.4 210"/>
<path class="edge" d="M256.6 110L83.4 110"/>
<path class="edge" d="M256.6 210L170 260"/>
<path class="edge" d="M256.6 210L83.4 210"/>
<path class="edge" d="M256.6 210L83.4 110"/>
<path class="edge" d="M170 260L83.4 210"/>
<path class="edge" d="M170 260L83.4 110"/>
<path class="edge" d="M83.4 210L83.4 110"/>
<path class="s1" d="M550 160L550 60"/>
<path class="s1" d="M550 160L636.6 110"/>
<path class="s1" d="M550 160L636.6 210"/>
<path class="s1" d="M550 160L550 260"/>
<path class="s1" d="M550 160L463.4 210"/>
<path class="s1" d="M550 160L463.4 110"/>
<circle class="box" cx="170" cy="60" r="19"/>
<text class="th" x="170" y="65" text-anchor="middle">A</text>
<circle class="box" cx="256.6" cy="110" r="19"/>
<text class="th" x="256.6" y="115" text-anchor="middle">B</text>
<circle class="box" cx="256.6" cy="210" r="19"/>
<text class="th" x="256.6" y="215" text-anchor="middle">C</text>
<circle class="box" cx="170" cy="260" r="19"/>
<text class="th" x="170" y="265" text-anchor="middle">D</text>
<circle class="box" cx="83.4" cy="210" r="19"/>
<text class="th" x="83.4" y="215" text-anchor="middle">E</text>
<circle class="box" cx="83.4" cy="110" r="19"/>
<text class="th" x="83.4" y="115" text-anchor="middle">F</text>
<circle class="box" cx="550" cy="60" r="19"/>
<text class="th" x="550" y="65" text-anchor="middle">A</text>
<circle class="box" cx="636.6" cy="110" r="19"/>
<text class="th" x="636.6" y="115" text-anchor="middle">B</text>
<circle class="box" cx="636.6" cy="210" r="19"/>
<text class="th" x="636.6" y="215" text-anchor="middle">C</text>
<circle class="box" cx="550" cy="260" r="19"/>
<text class="th" x="550" y="265" text-anchor="middle">D</text>
<circle class="box" cx="463.4" cy="210" r="19"/>
<text class="th" x="463.4" y="215" text-anchor="middle">E</text>
<circle class="box" cx="463.4" cy="110" r="19"/>
<text class="th" x="463.4" y="115" text-anchor="middle">F</text>
<circle class="hot" cx="550" cy="160" r="30"/>
<text class="th" x="550" y="165" text-anchor="middle">hub</text>
<text class="th" x="170" y="24" text-anchor="middle">Peering mesh</text>
<text class="th" x="550" y="24" text-anchor="middle">Transit hub</text>
<text class="t2" x="170" y="304" text-anchor="middle">6 VPCs: 15 links</text>
<text class="t2" x="170" y="322" text-anchor="middle">50 VPCs: 1,225 links</text>
<text class="t2" x="550" y="304" text-anchor="middle">6 VPCs: 6 attachments</text>
<text class="t2" x="550" y="322" text-anchor="middle">50 VPCs: 50 attachments</text>
</svg>
<figcaption>The same six VPCs connected both ways. Peering links are not transitive, so every pair that talks needs its own; the count grows with the square of the number of networks. A hub trades that for one more hop and a per-GB processing charge.</figcaption>
</figure>

| Pattern | How it works | Strengths | Limits |
|---------|--------------|-----------|--------|
| **VPC peering** | Direct link between two VPCs | No bandwidth bottleneck, no per-GB processing charge within a zone, simple | Non-transitive (A to B and B to C do not give A to C); full mesh of $n$ VPCs needs $n(n-1)/2$ links; no overlapping CIDRs |
| **Transit hub** (Transit Gateway, Cloud WAN, Azure Virtual WAN, Network Connectivity Center) | Every VPC and VPN attaches to a central router | Transitive routing with $n$ attachments; route tables per attachment for segmentation; central inspection point | Per-attachment and per-GB charges; one more hop |
| **Service-level connectivity** (PrivateLink, VPC Lattice, Private Service Connect) | Expose one *service*, not a whole network | Works across overlapping CIDRs and accounts; consumer sees only the service | Per-service setup; TCP/HTTP services rather than arbitrary IP traffic |

Hybrid connectivity to on-premises uses either a **site-to-site VPN** over the internet (IPsec; quick to set up, but with variable latency and limited bandwidth per tunnel) or a **dedicated circuit** such as AWS Direct Connect, Azure ExpressRoute, or Google Cloud Interconnect (private, predictable latency, ports from 1 to 400 Gb/s at selected locations, weeks to provision). Production designs often run a VPN as the backup path for a dedicated circuit, with BGP choosing between them. Provider-specific detail is in [AWS Networking](../aws/networking.html).

## Load Balancing

A **load balancer** spreads incoming traffic across a pool of backends so that no single server is overwhelmed, failed servers leave the rotation, and the pool can grow behind one stable name. In the cloud the balancer is itself a managed, horizontally scaled service.

### Layer 4 and Layer 7

| | Layer 4 (transport) | Layer 7 (application) |
|---|---|---|
| Operates on | TCP/UDP flows | HTTP(S), HTTP/2, HTTP/3, gRPC requests |
| Can see | IP addresses, ports | Hosts, paths, headers, cookies, methods |
| Routing by | Flow hash, connection count | Host and path rules, header values, weights |
| Features | Very low latency, any protocol, static IPs, client IP preserved | TLS termination, content routing, redirects, authentication, WAF |
| AWS | Network Load Balancer | Application Load Balancer |
| Azure | Load Balancer | Application Gateway, Front Door (global) |
| Google Cloud | Network Load Balancer (passthrough / proxy) | Application Load Balancer |
| Software | HAProxy (TCP mode), IPVS, Katran | Envoy, NGINX, HAProxy (HTTP mode) |

A Layer 4 balancer forwards connections without parsing them: fast and protocol-agnostic, but unable to route on a URL. A Layer 7 balancer terminates the application protocol, so it can send `/api/*` to one fleet and `/static/*` to another, terminate TLS, add headers, and apply a web application firewall, at the cost of more work per request.

A third kind, the **Gateway Load Balancer** (AWS; Azure has an equivalent), operates at Layer 3. It distributes whole packets, wrapped in GENEVE encapsulation, across a fleet of firewall or inspection appliances, so third-party security appliances can scale horizontally in the traffic path.

### Balancing Algorithms

| Algorithm | Picks | Suits |
|-----------|-------|-------|
| Round robin | Next backend in rotation | Uniform, short requests |
| Weighted round robin | Rotation biased by capacity | Mixed instance sizes, canary releases |
| Least outstanding requests / least connections | Backend with the fewest in-flight requests | Variable request durations (the ALB option for this) |
| Power of two choices | The less loaded of two random backends | Large pools; avoids herding on one "least loaded" server |
| Flow hash (5-tuple) | Hash of source/destination IP, ports, protocol | L4 balancers; keeps a flow on one backend |
| Consistent hashing (ring, Maglev) | Hash of a key such as client IP or session ID | Cache affinity; minimal reshuffling when backends change |

<figure class="fig">
<svg viewBox="0 0 720 294" role="img" aria-label="99th percentile response time against utilisation for four balancing policies: random is worst, then round robin, then two random choices, then least loaded">
<path class="grid" d="M60 250H560"/>
<text class="t2" x="53" y="254" text-anchor="end">0</text>
<path class="grid" d="M60 206H560"/>
<text class="t2" x="53" y="210" text-anchor="end">10</text>
<path class="grid" d="M60 162H560"/>
<text class="t2" x="53" y="166" text-anchor="end">20</text>
<path class="grid" d="M60 118H560"/>
<text class="t2" x="53" y="122" text-anchor="end">30</text>
<path class="grid" d="M60 74H560"/>
<text class="t2" x="53" y="78" text-anchor="end">40</text>
<path class="grid" d="M60 30H560"/>
<text class="t2" x="53" y="34" text-anchor="end">50</text>
<text class="t2" x="60" y="268" text-anchor="middle">30%</text>
<text class="t2" x="136.9" y="268" text-anchor="middle">40%</text>
<text class="t2" x="213.8" y="268" text-anchor="middle">50%</text>
<text class="t2" x="290.8" y="268" text-anchor="middle">60%</text>
<text class="t2" x="367.7" y="268" text-anchor="middle">70%</text>
<text class="t2" x="444.6" y="268" text-anchor="middle">80%</text>
<text class="t2" x="521.5" y="268" text-anchor="middle">90%</text>
<path class="axis" d="M60 250H560"/>
<text class="t2" x="310" y="288" text-anchor="middle">utilisation of the pool</text>
<text class="t2" x="8" y="14">99th-percentile response time (multiples of mean service time)</text>
<clipPath id="cl-lb"><rect x="60" y="24" width="500" height="230"/></clipPath>
<path class="s2" d="M60 221.1L136.9 216.2L213.8 209.5L290.8 199.3L367.7 182.5L406.2 168.9L444.6 148.7L483.1 114.9L521.5 47.4L544.6 -14L560 -14" clip-path="url(#cl-lb)"/>
<path class="s4" d="M60 228.8L136.9 227.2L213.8 224.4L290.8 219.7L367.7 211.7L406.2 205.1L444.6 195.5L483.1 179L521.5 146L544.6 108.7L560 51.4" clip-path="url(#cl-lb)"/>
<path class="s1" d="M60 227.9L136.9 226.7L213.8 225.3L290.8 223.2L367.7 220.7L406.2 219L444.6 216.8L483.1 214.2L521.5 210.1L544.6 206.1L560 202" clip-path="url(#cl-lb)"/>
<path class="s3" d="M60 229.7L136.9 229.7L213.8 229.7L290.8 229.7L367.7 229.6L406.2 229.5L444.6 229.1L483.1 228.4L521.5 226.9L544.6 225.4L560 223.6" clip-path="url(#cl-lb)"/>
<text x="502.3" y="56.4" text-anchor="end">random</text>
<text x="568" y="55.4">round robin</text>
<text x="568" y="204">two random choices</text>
<text x="568" y="233.6">least loaded</text>
</svg>
<figcaption>Simulated pool of 50 servers with Poisson arrivals and exponentially distributed service times (the random curve is the exact M/M/1 result). At 90% utilisation the 99th percentile is 46 service times with random assignment, 24 with round robin, 9 when each request goes to the less loaded of two random servers, and 5 with perfect global knowledge. Two samples recover most of the benefit.</figcaption>
</figure>

Round robin equalises the *number* of requests, not the work, and with uneven request times some servers queue while others idle. Least-loaded is best in this model, but it needs an accurate, instantaneous view of every backend. When several balancers act on stale counts they all pick the same "least loaded" server at once. Two random choices needs only two counts and spreads the herd, which is why it is a common choice in service meshes and proxies.

### Health checks and draining

A balancer is only as good as its view of which backends are healthy. It probes each target (TCP connect, `GET /healthz`, or the gRPC health protocol) and removes targets that fail a threshold of consecutive checks, restoring them once they pass. Two related settings prevent errors during deployments: **connection draining** (deregistration delay) lets in-flight requests finish before a target is removed, and a **slow start** period ramps traffic to newly added targets. Health checks should test the process's ability to serve, not its dependencies; a check that fails when the database is slow will remove every backend at once.

### Regional and Global Balancing

- **Regional** balancers spread traffic across targets in one region's zones; they are the standard front door for an application. With **cross-zone load balancing** a node in one zone may send to targets in another, which evens load but can incur inter-zone data charges.
- **Global** balancing steers users across *regions*. **DNS-based** steering (Route 53 latency or geolocation routing, Azure Traffic Manager) answers each lookup with a nearby region's address, but reacts only as fast as resolvers honour TTLs. **Anycast-based** steering (AWS Global Accelerator, Google Cloud's global load balancers, Azure Front Door) announces one IP address from many edge locations, so failover happens at the routing layer in seconds.

## Content Delivery Networks and Anycast

### Content Delivery Networks

A **content delivery network (CDN)** caches responses at **points of presence (PoPs)** close to users, so a request for an image, script, or video segment is answered nearby instead of crossing continents to the origin. Modern CDNs (CloudFront, Cloudflare, Akamai, Fastly, Azure Front Door, Google Cloud CDN) also terminate TLS and HTTP/3 at the edge, absorb DDoS attacks, run WAF rules, and execute code at the edge.

A CDN is a cache hierarchy: edge PoPs, often a regional tier, and optionally an **origin shield** that collapses misses from all PoPs into one request to the origin. On a miss, the edge fetches from the next tier and stores the object for its TTL; later requests are hits. Tuning a CDN is largely about the **hit ratio**, through:

- `Cache-Control` headers (`max-age`, `s-maxage`, `stale-while-revalidate`) set deliberately by the origin;
- a **cache key** that includes only what varies the response (not every query parameter or cookie);
- versioned asset URLs (`app.3f9c2.js`) so that objects can be cached for a year and invalidated by renaming.

If a fraction $h$ of requests hit the edge, the expected latency is

$$L_{\text{avg}} = h \, L_{\text{edge}} + (1 - h) \, L_{\text{origin}}$$

A miss visits the edge first, so $L_{\text{origin}}$ includes the edge trip. With 10 ms to the edge and a further 120 ms to the origin, a 90% hit ratio gives $0.9 \times 10 + 0.1 \times 130 = 22$ ms.

<figure class="fig">
<svg viewBox="0 0 720 256" role="img" aria-label="Average latency falls linearly from 130 to 10 milliseconds as hit ratio rises; origin requests fall from 1000 to 0">
<text class="th" x="30" y="18">Average latency</text>
<text class="t2" x="30" y="36">ms</text>
<path class="grid" d="M60 210H330"/>
<text class="t2" x="54" y="214" text-anchor="end">0</text>
<path class="grid" d="M60 156.7H330"/>
<text class="t2" x="54" y="160.7" text-anchor="end">50</text>
<path class="grid" d="M60 103.3H330"/>
<text class="t2" x="54" y="107.3" text-anchor="end">100</text>
<path class="grid" d="M60 50H330"/>
<text class="t2" x="54" y="54" text-anchor="end">150</text>
<text class="t2" x="60" y="228" text-anchor="middle">0%</text>
<text class="t2" x="127.5" y="228" text-anchor="middle">25%</text>
<text class="t2" x="195" y="228" text-anchor="middle">50%</text>
<text class="t2" x="262.5" y="228" text-anchor="middle">75%</text>
<text class="t2" x="330" y="228" text-anchor="middle">100%</text>
<path class="axis" d="M60 210H330"/>
<text class="t2" x="195" y="248" text-anchor="middle">cache hit ratio</text>
<path class="s1" d="M60 71.3L330 199.3"/>
<circle class="f1" cx="303" cy="186.5" r="5"/>
<circle class="f1" cx="327.3" cy="198.1" r="5"/>
<text class="t2" x="295" y="200.5" text-anchor="end">90%: 22 ms</text>
<text class="t2" x="334" y="156.1" text-anchor="end">99%: 11 ms</text>
<text class="th" x="390" y="18">Requests reaching the origin</text>
<text class="t2" x="390" y="36">of every 1,000</text>
<path class="grid" d="M420 210H690"/>
<text class="t2" x="414" y="214" text-anchor="end">0</text>
<path class="grid" d="M420 170H690"/>
<text class="t2" x="414" y="174" text-anchor="end">250</text>
<path class="grid" d="M420 130H690"/>
<text class="t2" x="414" y="134" text-anchor="end">500</text>
<path class="grid" d="M420 90H690"/>
<text class="t2" x="414" y="94" text-anchor="end">750</text>
<path class="grid" d="M420 50H690"/>
<text class="t2" x="414" y="54" text-anchor="end">1000</text>
<text class="t2" x="420" y="228" text-anchor="middle">0%</text>
<text class="t2" x="487.5" y="228" text-anchor="middle">25%</text>
<text class="t2" x="555" y="228" text-anchor="middle">50%</text>
<text class="t2" x="622.5" y="228" text-anchor="middle">75%</text>
<text class="t2" x="690" y="228" text-anchor="middle">100%</text>
<path class="axis" d="M420 210H690"/>
<text class="t2" x="555" y="248" text-anchor="middle">cache hit ratio</text>
<path class="s2" d="M420 50L690 210"/>
<circle class="f2" cx="663" cy="194" r="5"/>
<circle class="f2" cx="687.3" cy="208.4" r="5"/>
<text class="t2" x="655" y="204" text-anchor="end">90%: 100</text>
<text class="t2" x="694" y="174.4" text-anchor="end">99%: 10</text>
</svg>
<figcaption>A 10 ms edge and a 120 ms origin fetch behind it. Going from 90% to 99% halves an average latency users barely notice, but cuts origin load tenfold. The last few points of hit ratio are worth chasing for the origin, not for the average.</figcaption>
</figure>

The average also hides the misses: at 90%, the slowest tenth of requests still take 130 ms, so the 95th percentile has not improved at all.

### Anycast

CDNs, global load balancers, and public DNS resolvers reach the nearest PoP with **anycast**: the same IP prefix is announced over BGP from many locations at once, and each user's packets follow ordinary internet routing to whichever announcement is closest in BGP terms.

| Mode | Delivery | Examples |
|------|----------|----------|
| Unicast | One address, one destination | Ordinary traffic |
| Anycast | One address, the *nearest* of many destinations | CDNs, `1.1.1.1`, `8.8.8.8`, DNS root servers |
| Multicast | One address, *every* subscribed receiver | IPTV and market data inside managed networks |
| Broadcast | Every host on the link (IPv4 only) | ARP, DHCP discovery |

Anycast delivers three properties at once: low latency (the nearest PoP answers), load distribution (traffic splits along routing boundaries), and resilience (withdraw a PoP's announcement and traffic reroutes to the next nearest). It also dilutes volumetric DDoS attacks across every PoP. "Nearest" means nearest in BGP path terms, which usually but not always matches geography. The routing mechanics are covered in [Routing & Switching](routing.html#bgp-routing-between-networks).

## NAT and Egress

Private subnets have no inbound path from the internet, but their workloads still need to reach package registries, OS updates, and third-party APIs. **Source NAT** provides outbound connectivity without inbound exposure.

### How Outbound NAT Works

A NAT gateway holds one or more public IP addresses. When a private instance opens a connection, the gateway rewrites the source address and port to one of its own, records the mapping, and forwards the packet. Replies match the mapping and are translated back. A packet arriving from the internet that matches no mapping is dropped, so nothing outside can open a connection inward.

```mermaid
sequenceDiagram
    participant App as App 10.0.10.25
    participant NAT as NAT gateway (public 198.51.100.7)
    participant API as api.example.com 203.0.113.50
    App->>NAT: SYN src 10.0.10.25:41000 dst 203.0.113.50:443
    Note over NAT: record 198.51.100.7:1024 = 10.0.10.25:41000
    NAT->>API: SYN src 198.51.100.7:1024 dst 203.0.113.50:443
    API->>NAT: SYN-ACK dst 198.51.100.7:1024
    Note over NAT: look up mapping, rewrite destination
    NAT->>App: SYN-ACK dst 10.0.10.25:41000
    API--xNAT: unsolicited packet to 198.51.100.7:2222 (no mapping, dropped)
```

Many hosts share each public IP and are told apart by port, so a NAT gateway can run out of source ports for one busy destination. AWS allows about 55,000 simultaneous connections per public IP to each unique destination (IP, port, protocol); adding IPs to the gateway raises the limit. Symptoms of **port exhaustion** are intermittent connection failures to a single popular endpoint, such as an object store or a SaaS API.

A **zonal** NAT gateway serves one Availability Zone, so resilient designs deploy one per zone with per-zone route tables. AWS's **regional** mode (November 2025) spans every zone where the VPC has workloads behind a single ID, needs no public subnet, and supports up to 32 IPs per zone against 8 for a zonal gateway. Expansion into a new zone can take up to an hour, during which traffic crosses zones. It does not support private NAT (translation between private networks). The general NAT and PAT mechanism is covered in [Routing & Switching](routing.html#nat-network-address-translation).

### Egress Control and Cost

Egress is a security and a cost concern as well as a connectivity one.

- **Egress filtering.** Restricting *where* private workloads may connect (allow-listing domains through a firewall or proxy) limits data exfiltration and command-and-control traffic after a compromise. Managed options include AWS Network Firewall, Azure Firewall, and Google Cloud's Secure Web Proxy; this is a core element of [zero-trust](../cybersecurity/) designs.
- **Explicit outbound by default.** Azure has ended implicit "default outbound access" for new networks: with API versions released after 31 March 2026, subnets in new VNets are private by default and need an explicit NAT Gateway, load balancer outbound rule, public IP, or firewall to reach the internet. Existing VNets are unchanged.
- **Data processing and transfer charges.** Providers charge for traffic leaving the cloud and between zones and regions, but not for inbound traffic. In AWS us-east-1 (December 2026) a NAT gateway costs USD 0.045 per hour plus USD 0.045 per GB processed (a regional NAT gateway bills the hourly rate per zone it spans), and traffic between Availability Zones costs USD 0.01 per GB in each direction. Pulling 10 TB of container images and backups a month through NAT costs about USD 450 in processing alone, against USD 33 for the gateway itself. Sending object-storage traffic through a gateway endpoint (below) removes that charge.
- **Public IPv4 charges.** AWS has billed every public IPv4 address, attached or idle, at USD 0.005 per hour since February 2024, which makes address-hungry designs visibly expensive and is a practical push toward IPv6.
- **IPv6 egress.** IPv6 needs no address sharing, so no translation is required. An **egress-only internet gateway** keeps the "outbound allowed, inbound blocked" property for IPv6 without NAT. IPv6-only subnets can still reach IPv4-only services through **NAT64 and DNS64** on the NAT gateway.

## Service Networking

### Private Service Endpoints

Calling a managed service (object storage, a database, a queue) by its public name sends traffic out through NAT or the internet gateway, costing egress and widening exposure. **Private endpoints** bring the service into the VPC instead:

- **Gateway endpoints** (AWS, for S3 and DynamoDB) add a route-table entry for the service's prefix list. Traffic stays on the provider network and the endpoint itself is free.
- **Interface endpoints** (AWS PrivateLink, Azure Private Endpoint, Google Cloud Private Service Connect) place a network interface with a private IP in your subnet. Private DNS makes the service's usual hostname resolve to that IP, and security groups control who may use it. The same mechanism publishes your own services to other accounts or customers, even when their CIDRs overlap with yours.

### Service Discovery and Service Mesh

In a dynamic environment, clients find instances by *name*:

- **DNS-based discovery.** The platform registers healthy instances under a service name and clients resolve it: Kubernetes cluster DNS, AWS Cloud Map, private DNS zones.
- **Application-layer service networking.** **Amazon VPC Lattice** and similar services provide L7 routing, authentication, and authorisation between services across VPCs and accounts without peering or transit gateways.
- **Service mesh.** A mesh (Istio, Linkerd, Cilium) moves discovery, load balancing, mutual TLS, retries, and traffic shifting out of application code into the data plane. The classic data plane is an Envoy **sidecar** per pod; **Istio ambient mode** (generally available since Istio 1.24, November 2024) replaces sidecars with a per-node proxy for L4 and mTLS plus optional per-namespace "waypoint" proxies for L7, which cuts resource overhead. AWS App Mesh reached end of support on 30 September 2026; AWS directs users to ECS Service Connect or VPC Lattice.

How this plays out inside a cluster is covered in [Kubernetes networking](../kubernetes/fundamentals-networking.html).

## The Shared-Responsibility Model

The **shared-responsibility model** says where the provider's duties end and yours begin, usually summarised as security *of* the cloud (provider) against security *in* the cloud (customer).

| Layer | IaaS (VMs, VPCs) | PaaS (managed DBs, app platforms) | SaaS |
|-------|------------------|-----------------------------------|------|
| Data classification, encryption choices, access | Customer | Customer | Customer |
| Identity and access (IAM) | Customer | Customer | Customer |
| Application code | Customer | Customer | Provider |
| Network controls (security groups, routes, subnet placement, egress) | Customer | Shared: customer configures access, provider runs the network | Provider |
| Runtime and guest OS | Customer | Provider | Provider |
| Hypervisor, physical network, SDN fabric | Provider | Provider | Provider |
| Facilities, hardware, power | Provider | Provider | Provider |

Almost everything on this page falls on the customer side. The provider guarantees that the fabric works and that tenants are isolated from one another; you decide whether a database lands in a public subnet or a security group opens port 22 to `0.0.0.0/0`. Providers increasingly offer account-wide guardrails to catch such mistakes, such as **VPC Block Public Access** in AWS and Azure's private-by-default subnets, and **VPC flow logs** record accepted and rejected flows for audit and troubleshooting. The broader principles are covered in [Cybersecurity](../cybersecurity/) and [Cloud & Container Security](../cybersecurity/cloud-and-container-security.html).

## See also

- [AWS Networking](../aws/networking.html): the same ideas in one provider, with a packet-path lab.
- [Routing & Switching](routing.html): longest-prefix match, NAT, and the BGP behind anycast.
- [Performance, QoS & Security](performance-and-security.html): queueing, firewalls and flow telemetry.
- [Programmable Networks](programmable-networks.html): the overlays and SDN the cloud is built on.
- [Kubernetes Networking](../kubernetes/fundamentals-networking.html): Services, Ingress, Gateway API and network policies.
