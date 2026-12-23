---
layout: docs
title: "AWS: Networking"
description: "How to lay out a VPC, get traffic in and out of it cheaply, connect it to others, and serve users through load balancers, CloudFront, API Gateway and Route 53."
permalink: /docs/technology/aws/networking.html
---

AWS networking has two halves. Inside a Region, **Amazon VPC** provides isolated IP networks in which subnets, route tables, gateways, and firewalls determine what can reach what. At the edge, **Elastic Load Balancing, Amazon CloudFront, Amazon API Gateway, and Amazon Route 53** accept traffic from users and deliver it to those private networks. After reading this page you should be able to lay out a VPC, say why a given packet does or does not arrive, and predict what moving a gigabyte will cost. Limits and prices (US East, N. Virginia) were checked in December 2026. For protocol-level background, see [Networking Fundamentals](../networking/) and [Cloud Networking](../networking/cloud-networking.html).

## How a request reaches an application

```mermaid
flowchart LR
    U([User]) --> R53[Route 53<br/>DNS]
    R53 --> CF["CloudFront edge<br/>+ AWS WAF"]
    CF -- cache hit --> U
    CF -- cache miss --> ALB["Application Load Balancer<br/>(public or VPC origin)"]
    subgraph VPC
        ALB --> T1[Target in AZ-a]
        ALB --> T2[Target in AZ-b]
        T1 --> DB[(Database<br/>isolated subnet)]
        T2 --> DB
    end
```

DNS resolves the hostname to the nearest CloudFront edge. Cached responses return from the edge; cache misses travel over the AWS backbone to the origin, usually an Application Load Balancer, which spreads requests across healthy targets in several Availability Zones. Security groups at each hop admit only the traffic expected from the previous hop.

## Amazon VPC

A **VPC** is a logically isolated network in one Region with one or more IPv4 CIDR blocks (between /16 and /28) and optionally IPv6. It spans every Availability Zone in the Region; each **subnet** lives in exactly one AZ. AWS reserves five addresses in every subnet (network address, VPC router, DNS, one for future use, and broadcast), so a /24 provides 251 usable addresses.

### Building blocks

| Component | Scope | Purpose |
|---|---|---|
| **Subnet** | One AZ | Address range whose route table determines whether it is public, private, or isolated |
| **Route table** | Subnet association | Longest-prefix-match routing to local, gateway, endpoint, peering, or Transit Gateway targets |
| **Internet gateway (IGW)** | VPC | Two-way internet access for resources with public IPs; horizontally scaled, no bandwidth limit, no charge |
| **Egress-only internet gateway** | VPC | Outbound-only internet access for IPv6 |
| **NAT gateway** | AZ, or Regional | Outbound-only IPv4 internet access for private resources |
| **Security group** | Network interface | Stateful allow-list firewall; can reference other security groups |
| **Network ACL** | Subnet | Stateless, ordered allow/deny rules; a coarse second layer |
| **VPC endpoint** | VPC | Private access to AWS services or PrivateLink services without traversing the internet |
| **VPC Flow Logs** | VPC, subnet, or ENI | Records of accepted and rejected flows, delivered to CloudWatch Logs, S3, or Firehose |

A subnet is **public** if its route table sends `0.0.0.0/0` to an internet gateway, **private** if it sends it to a NAT gateway, and **isolated** if it has no default route at all. Nothing else distinguishes them: "public" is a property of the route table, not of the subnet.

### Security groups and network ACLs

| | Security group | Network ACL |
|---|---|---|
| Attached to | Elastic network interface (instance, task, Lambda ENI, load balancer) | Subnet |
| State | **Stateful**: return traffic is allowed automatically | **Stateless**: return traffic (ephemeral ports 1024-65535) needs an explicit rule |
| Rules | Allow only | Allow and deny, evaluated in rule-number order |
| Sources | CIDRs, prefix lists, **other security groups** | CIDRs only |
| Default | Deny all inbound, allow all outbound | Default NACL allows all |

Security groups are the primary control. Referencing security groups instead of IP ranges ("the database accepts port 5432 from the app tier's security group") keeps rules correct as instances scale in and out. By default a security group holds 60 rules per direction and an interface takes 5 groups. Network ACLs are best reserved for broad subnet-level denies, such as blocking a known-bad range.

### Reference design: three tiers across AZs

<figure class="fig fig--wide">
<svg viewBox="0 0 770 356" role="img" aria-label="A 16 by 16 grid showing a slash 16 VPC to scale: three slash 24 public subnets, three slash 20 private subnets, three slash 24 isolated subnets and eleven unused rows, each tier linked to its route table">
  <defs><marker id="vpc-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="52" y="20">VPC 10.0.0.0/16</text>
  <text class="t2" x="52" y="40">one row = /20, one cell = /24</text>
  <text class="t2" x="46" y="69" text-anchor="end">0</text>
  <text class="t2" x="46" y="87" text-anchor="end">16</text>
  <text class="t2" x="46" y="105" text-anchor="end">32</text>
  <text class="t2" x="46" y="123" text-anchor="end">48</text>
  <text class="t2" x="46" y="141" text-anchor="end">64</text>
  <text class="t2" x="46" y="159" text-anchor="end">80</text>
  <text class="t2" x="46" y="177" text-anchor="end">96</text>
  <text class="t2" x="46" y="195" text-anchor="end">112</text>
  <text class="t2" x="46" y="213" text-anchor="end">128</text>
  <text class="t2" x="46" y="231" text-anchor="end">144</text>
  <text class="t2" x="46" y="249" text-anchor="end">160</text>
  <text class="t2" x="46" y="267" text-anchor="end">176</text>
  <text class="t2" x="46" y="285" text-anchor="end">192</text>
  <text class="t2" x="46" y="303" text-anchor="end">208</text>
  <text class="t2" x="46" y="321" text-anchor="end">224</text>
  <text class="t2" x="46" y="339" text-anchor="end">240</text>
  <rect class="box" x="52" y="56" width="288" height="288" rx="0"/>
  <path class="grid" d="M52 74h288"/>
  <path class="grid" d="M52 92h288"/>
  <path class="grid" d="M52 110h288"/>
  <path class="grid" d="M52 128h288"/>
  <path class="grid" d="M52 146h288"/>
  <path class="grid" d="M52 164h288"/>
  <path class="grid" d="M52 182h288"/>
  <path class="grid" d="M52 200h288"/>
  <path class="grid" d="M52 218h288"/>
  <path class="grid" d="M52 236h288"/>
  <path class="grid" d="M52 254h288"/>
  <path class="grid" d="M52 272h288"/>
  <path class="grid" d="M52 290h288"/>
  <path class="grid" d="M52 308h288"/>
  <path class="grid" d="M52 326h288"/>
  <path class="grid" d="M70 56v288M88 56v288M106 56v288M124 56v288M142 56v288M160 56v288M178 56v288M196 56v288M214 56v288M232 56v288M250 56v288M268 56v288M286 56v288M304 56v288M322 56v288"/>
  <rect class="w1" x="52" y="56" width="18" height="18" rx="0"/>
  <rect class="w2" x="52" y="74" width="288" height="18" rx="0"/>
  <text class="t2" x="196" y="88" text-anchor="middle">private, AZ a: 4,091 usable</text>
  <rect class="w3" x="52" y="128" width="18" height="18" rx="0"/>
  <rect class="w1" x="70" y="56" width="18" height="18" rx="0"/>
  <rect class="w2" x="52" y="92" width="288" height="18" rx="0"/>
  <text class="t2" x="196" y="106" text-anchor="middle">private, AZ b: 4,091 usable</text>
  <rect class="w3" x="70" y="128" width="18" height="18" rx="0"/>
  <rect class="w1" x="88" y="56" width="18" height="18" rx="0"/>
  <rect class="w2" x="52" y="110" width="288" height="18" rx="0"/>
  <text class="t2" x="196" y="124" text-anchor="middle">private, AZ c: 4,091 usable</text>
  <rect class="w3" x="88" y="128" width="18" height="18" rx="0"/>
  <text class="t2" x="196" y="250.4" text-anchor="middle">unallocated: 11 rows for growth</text>
  <rect class="w1" x="424" y="56" width="336" height="80" rx="6"/>
  <text class="th" x="436" y="77">Public subnets</text>
  <text class="tm" x="748" y="77" text-anchor="end">10.0.0-2.0/24</text>
  <rect class="box" x="430" y="88" width="324" height="20" rx="2"/>
  <text class="tm" x="440" y="103">10.0.0.0/16</text>
  <text x="590" y="103">local</text>
  <rect class="box" x="430" y="110" width="324" height="20" rx="2"/>
  <text class="tm" x="440" y="125">0.0.0.0/0</text>
  <text x="590" y="125">internet gateway</text>
  <path class="edge" d="M106 65H376V96H420" marker-end="url(#vpc-a)"/>
  <rect class="w2" x="424" y="152" width="336" height="102" rx="6"/>
  <text class="th" x="436" y="173">Private subnets</text>
  <text class="tm" x="748" y="173" text-anchor="end">10.0.16, .32, .48.0/20</text>
  <rect class="box" x="430" y="184" width="324" height="20" rx="2"/>
  <text class="tm" x="440" y="199">10.0.0.0/16</text>
  <text x="590" y="199">local</text>
  <rect class="box" x="430" y="206" width="324" height="20" rx="2"/>
  <text class="tm" x="440" y="221">S3 prefix list</text>
  <text x="590" y="221">gateway endpoint</text>
  <rect class="box" x="430" y="228" width="324" height="20" rx="2"/>
  <text class="tm" x="440" y="243">0.0.0.0/0</text>
  <text x="590" y="243">NAT gateway</text>
  <path class="edge" d="M340 101H384V203H420" marker-end="url(#vpc-a)"/>
  <rect class="w3" x="424" y="274" width="336" height="58" rx="6"/>
  <text class="th" x="436" y="295">Isolated subnets</text>
  <text class="tm" x="748" y="295" text-anchor="end">10.0.64-66.0/24</text>
  <rect class="box" x="430" y="306" width="324" height="20" rx="2"/>
  <text class="tm" x="440" y="321">10.0.0.0/16</text>
  <text x="590" y="321">local</text>
  <path class="edge" d="M106 137H366V303H420" marker-end="url(#vpc-a)"/>
</svg>
<figcaption>The reference VPC drawn to scale: area is address count. The three private /20s hold almost all the usable addresses because that is where tasks, functions and pods live. The route table on the right is the only thing that makes a subnet public, private or isolated.</figcaption>
</figure>

- **Public subnets** hold only things that must accept internet traffic or provide egress: load balancer nodes and NAT gateways. They can be small.
- **Private subnets** hold application compute. Size them generously; containers (with `awsvpc` networking), Lambda functions in a VPC, and EKS pods each consume an IP address.
- **Isolated subnets** hold databases and caches with no route to the internet.
- **Gateway endpoints** for S3 and DynamoDB are free and keep that traffic off the NAT gateway.

The /20 boundaries are not arbitrary: a subnet must start on a multiple of its own size, so 10.0.16.0, 10.0.32.0 and 10.0.48.0 are valid /20s and 10.0.10.0 is not. Leaving the lower half of the grid empty lets you add a fourth AZ or another tier without renumbering.

Plan the VPC CIDR so it does not overlap with on-premises networks or other VPCs you may connect later; overlapping ranges cannot be routed between. **Amazon VPC IP Address Manager (IPAM)** allocates non-overlapping ranges across an Organization.

### Following a packet

Three checks decide whether a connection works. The **route table** picks the most specific matching route. The **security group** allows the connection and remembers it. The **network ACL** judges each packet on its own, replies included.

{% include lab.html id="vpc-path" title="Follow a connection through the VPC" caption="Start with the app reading from S3, then switch the gateway endpoint on: a more specific route takes the traffic off the NAT gateway and the per-GB charge disappears. Then clear the return-ports rule to see the classic network ACL mistake, where requests leave but replies never arrive." %}

A failed route or a dropped packet looks the same to the client: a **timeout**. "Connection refused" means the packet arrived and nothing was listening, so look at the application instead. **VPC Reachability Analyzer** performs this trace on your real configuration, and Flow Logs show which packets were rejected.

### Egress: NAT gateways, endpoints, and IPv6

NAT gateways are convenient but are often the largest networking charge: an hourly fee **plus a per-GB processing fee** on every byte, on top of normal data transfer (in US East, USD 0.045 per hour and USD 0.045 per GB). Three decisions control that cost and the availability of egress:

1. **Availability mode.** A classic **zonal** NAT gateway lives in one public subnet and one AZ; highly available designs need one per AZ, each with its own route table entries. A **regional** NAT gateway is a single resource that expands automatically into every AZ where the VPC has workloads (it can take up to an hour to expand into a newly used AZ). It needs no public subnet, supports up to 32 IP addresses per AZ instead of 8, and can be routed to from every private subnet with one route table. It is billed per hour for each AZ it covers, so it costs the same as one zonal gateway per AZ. Regional mode does not support private NAT; use zonal NAT gateways for private (VPC-to-VPC) address translation.
2. **VPC endpoints.** Traffic to AWS services does not need the internet. **Gateway endpoints** (S3, DynamoDB) are route-table entries and have no charge. **Interface endpoints** (AWS PrivateLink) place an ENI in your subnets for most other services (ECR, CloudWatch Logs, Secrets Manager, STS, SQS, and so on) and are billed USD 0.01 per hour per AZ and USD 0.01 per GB.
3. **IPv6.** Dual-stack subnets with an egress-only internet gateway give outbound internet access with no NAT charge. AWS charges **USD 0.005 per hour for every public IPv4 address** (in use or idle) since February 2024, which also makes IPv6 and private subnets more attractive.

**Worked example.** A VPC in three AZs pulls 10 TB a month from S3 and 300 GB a month of container images from ECR.

| Path | Hourly, USD per month | Per GB, USD per month |
|---|---|---|
| NAT gateways in 3 AZs | 3 x 0.045 x 730 = 99 | S3: 10,000 x 0.045 = 450 |
| S3 gateway endpoint | 0 | 0 |
| One interface endpoint in 3 AZs | 3 x 0.01 x 730 = 22 | 0.01, against 0.045 through NAT |

The S3 gateway endpoint saves USD 450 a month for a single route-table entry. An interface endpoint saves USD 0.035 per GB, so it pays for itself above 22 / 0.035, about 630 GB a month. ECR stores image layers in S3, so the free gateway endpoint already carries most of that 300 GB, and an interface endpoint for ECR would be justified only by a wish to remove internet access altogether.

**VPC Block Public Access** is an account- and Region-wide switch that authoritatively blocks internet gateway traffic, either in both directions or ingress only (NAT and egress-only gateways still work), regardless of route tables and security groups. Specific VPCs or subnets can be excluded. It is a strong guardrail for accounts that should never be internet-facing. **VPC Encryption Controls** do the same for encryption in transit: monitor mode reports flows that are not encrypted, and enforce mode blocks them.

### Connecting networks

```mermaid
flowchart LR
    Q{What needs to connect?}
    Q -->|Two VPCs, few pairs| PEER["VPC peering<br/>non-transitive, no bandwidth charge within an AZ"]
    Q -->|Many VPCs and on-premises| TGW["Transit Gateway<br/>hub-and-spoke routing, route domains"]
    Q -->|Global WAN across Regions| CWAN["Cloud WAN<br/>policy-defined global network"]
    Q -->|Expose one service to other VPCs/accounts| PL["PrivateLink<br/>endpoint service behind an NLB"]
    Q -->|Service-to-service across VPCs and accounts,<br/>with auth and L7 routing| LAT["VPC Lattice<br/>service network, IAM auth policies"]
    Q -->|On-premises data center| HYB["Site-to-Site VPN (fast to set up)<br/>or Direct Connect (dedicated, predictable)"]
```

<figure class="fig fig--small">
<svg viewBox="0 0 560 280" role="img" aria-label="Six VPCs fully connected by fifteen peering connections, beside the same six VPCs each attached once to a Transit Gateway">
  <path class="edge" d="M130.0 38.0L209.7 84.0"/>
  <path class="edge" d="M130.0 38.0L209.7 176.0"/>
  <path class="edge" d="M130.0 38.0L130.0 222.0"/>
  <path class="edge" d="M130.0 38.0L50.3 176.0"/>
  <path class="edge" d="M130.0 38.0L50.3 84.0"/>
  <path class="edge" d="M209.7 84.0L209.7 176.0"/>
  <path class="edge" d="M209.7 84.0L130.0 222.0"/>
  <path class="edge" d="M209.7 84.0L50.3 176.0"/>
  <path class="edge" d="M209.7 84.0L50.3 84.0"/>
  <path class="edge" d="M209.7 176.0L130.0 222.0"/>
  <path class="edge" d="M209.7 176.0L50.3 176.0"/>
  <path class="edge" d="M209.7 176.0L50.3 84.0"/>
  <path class="edge" d="M130.0 222.0L50.3 176.0"/>
  <path class="edge" d="M130.0 222.0L50.3 84.0"/>
  <path class="edge" d="M50.3 176.0L50.3 84.0"/>
  <circle class="w1" cx="130.0" cy="38.0" r="19"/>
  <text x="130" y="43" text-anchor="middle">A</text>
  <circle class="w1" cx="209.7" cy="84.0" r="19"/>
  <text x="209.674" y="89" text-anchor="middle">B</text>
  <circle class="w1" cx="209.7" cy="176.0" r="19"/>
  <text x="209.674" y="181" text-anchor="middle">C</text>
  <circle class="w1" cx="130.0" cy="222.0" r="19"/>
  <text x="130" y="227" text-anchor="middle">D</text>
  <circle class="w1" cx="50.3" cy="176.0" r="19"/>
  <text x="50.3257" y="181" text-anchor="middle">E</text>
  <circle class="w1" cx="50.3" cy="84.0" r="19"/>
  <text x="50.3257" y="89" text-anchor="middle">F</text>
  <path class="edge" d="M430 130L430.0 38.0"/>
  <path class="edge" d="M430 130L509.7 84.0"/>
  <path class="edge" d="M430 130L509.7 176.0"/>
  <path class="edge" d="M430 130L430.0 222.0"/>
  <path class="edge" d="M430 130L350.3 176.0"/>
  <path class="edge" d="M430 130L350.3 84.0"/>
  <rect class="hot" x="396" y="112" width="68" height="36" rx="6"/>
  <text class="th" x="430" y="135" text-anchor="middle">TGW</text>
  <circle class="w1" cx="430.0" cy="38.0" r="19"/>
  <text x="430" y="43" text-anchor="middle">A</text>
  <circle class="w1" cx="509.7" cy="84.0" r="19"/>
  <text x="509.674" y="89" text-anchor="middle">B</text>
  <circle class="w1" cx="509.7" cy="176.0" r="19"/>
  <text x="509.674" y="181" text-anchor="middle">C</text>
  <circle class="w1" cx="430.0" cy="222.0" r="19"/>
  <text x="430" y="227" text-anchor="middle">D</text>
  <circle class="w1" cx="350.3" cy="176.0" r="19"/>
  <text x="350.326" y="181" text-anchor="middle">E</text>
  <circle class="w1" cx="350.3" cy="84.0" r="19"/>
  <text x="350.326" y="89" text-anchor="middle">F</text>
  <text x="130" y="268" text-anchor="middle">Peering: 15 connections</text>
  <text x="430" y="268" text-anchor="middle">Transit Gateway: 6 attachments</text>
</svg>
<figcaption>Peering is not transitive, so <em>n</em> VPCs need <em>n</em>(<em>n</em> - 1)/2 connections, with routes on both sides of each. A Transit Gateway needs one attachment per VPC but charges for each attachment-hour and each GB.</figcaption>
</figure>

| Option | Layer | Transitive | Overlapping CIDRs | Best for |
|---|---|---|---|---|
| VPC peering | 3 | No | Not allowed | A small number of VPC pairs |
| Transit Gateway | 3 | Yes, via route tables | Not allowed | Tens to thousands of VPCs plus VPN/Direct Connect |
| Cloud WAN | 3 | Yes | Not allowed | Multi-Region networks managed by policy |
| PrivateLink | 4 (TCP, UDP) | N/A, one-way | **Allowed** | Publishing a service to consumers you do not want to route to |
| VPC Lattice | 7 (HTTP, gRPC) and TCP | N/A | **Allowed** | Service-to-service connectivity with IAM-based authorization, without managing routes |

A Transit Gateway costs USD 0.05 per hour for each attachment plus USD 0.02 per GB, so six VPCs cost about USD 219 a month before any traffic. Peering has no hourly or processing charge, only normal data transfer. For two or three VPCs, peer them.

## Elastic Load Balancing

Load balancers spread traffic across targets (instances, IP addresses, containers, Lambda functions) in multiple AZs, remove unhealthy targets using health checks, and terminate TLS.

| Load balancer | Layer | Protocols | Distinguishing features | Use for |
|---|---|---|---|---|
| **Application (ALB)** | 7 | HTTP/1.1, HTTP/2, gRPC, WebSocket | Host, path, header, query-string, and method routing; weighted target groups; OIDC/Cognito authentication; AWS WAF; Lambda targets | Web applications and HTTP APIs |
| **Network (NLB)** | 4 | TCP, UDP, TLS, QUIC | Static IP (or Elastic IP) per AZ; millions of requests per second; preserves client IP; security groups; PrivateLink endpoint services | Non-HTTP protocols, very high throughput, static IP requirements |
| **Gateway (GWLB)** | 3 | IP (GENEVE encapsulation) | Transparent insertion of third-party firewalls and inspection appliances | Centralised network inspection |
| **ELB for Envoy** | 7 | Whatever your Envoy configuration defines | Runs your own Envoy configuration as a managed, scaling proxy (new in late 2026) | Teams that need Envoy features an ALB lacks |
| **Classic (CLB)** | 4/7 | HTTP, TCP | Previous generation | Migrate to ALB or NLB |

Behaviour that matters in practice:

- **Health checks** should hit a lightweight endpoint that verifies the process can serve requests, not deep dependencies; a database blip that fails every target's health check takes the whole service offline.
- **Deregistration delay** (connection draining, default 300 seconds) holds a target in rotation for in-flight requests during deployments. Lower it for short requests to speed up deploys.
- **Cross-zone load balancing** is on by default for ALBs and off by default for NLBs; with it off, each AZ's node only uses targets in its own AZ.
- **Slow start** and **least outstanding requests** routing on ALB avoid overwhelming newly registered or slower targets.

```bash
aws elbv2 create-target-group --name web-tg \
  --protocol HTTP --port 8080 --target-type ip --vpc-id vpc-0abc123 \
  --health-check-path /health --health-check-interval-seconds 15 \
  --healthy-threshold-count 2 --unhealthy-threshold-count 3
```

## Amazon CloudFront

CloudFront is AWS's content delivery network. It terminates TLS and HTTP/2 or HTTP/3 connections at edge locations close to users, serves cached responses from there, and forwards cache misses to the origin over the AWS backbone through regional edge caches. Even uncacheable dynamic traffic benefits from shorter TLS handshakes and a better network path.

### Origins

| Origin | Securing it |
|---|---|
| **S3 bucket** | **Origin Access Control (OAC)**: the bucket stays private and its policy allows only the CloudFront distribution. OAC replaces the legacy Origin Access Identity and supports SSE-KMS |
| **VPC origin** (ALB, NLB, or EC2 instance in a private subnet) | CloudFront reaches the resource through a service-managed ENI; the origin has no public address, and its security group allows only the CloudFront prefix list or the service-managed security group |
| **Public ALB or custom HTTP origin** | Restrict inbound traffic to the CloudFront managed prefix list and require a secret custom header, or move to a VPC origin |
| **API Gateway, Lambda function URL** | Service-specific access controls (for example, OAC for Lambda function URLs) |

**Origin groups** provide failover to a secondary origin on specified error codes, and **Origin Shield** adds a central caching layer in front of the origin to raise the cache hit ratio.

### Caching

Caching behaviour is configured per path pattern (**cache behavior**) with reusable policies:

- A **cache policy** defines the cache key (which headers, cookies, and query strings vary the response) and TTLs. Every value added to the cache key lowers the hit ratio, so include only what changes the response.
- An **origin request policy** controls what is forwarded to the origin *without* becoming part of the cache key.
- A **response headers policy** adds security headers (HSTS, CSP), CORS headers, and `Server-Timing`.

Use long TTLs with content-hashed filenames (`app.3f9c2a.js`) for static assets so deployments never need invalidation; invalidations beyond the free monthly allowance are billed per path. Keep short or zero TTLs for HTML and personalised responses.

### Edge compute

| | **CloudFront Functions** | **Lambda@Edge** |
|---|---|---|
| Runtime | JavaScript, 2 MB memory, 10 KB of code | Node.js, Python |
| Runs at | Every edge location | Regional edge caches |
| Triggers | Viewer request / viewer response | Viewer and origin request/response |
| Execution time | Sub-millisecond | Up to 30 s |
| Network access | One call per invocation, to an origin of the same distribution, 1 s limit | Yes |
| Request body access | No | Yes |
| Typical use | URL rewrites, redirects, header normalisation, simple token checks | Auth against external services, origin selection, body manipulation |

**CloudFront KeyValueStore** gives CloudFront Functions a low-latency key-value lookup (for redirects or feature flags) without redeploying the function.

AWS WAF web ACLs attach to CloudFront distributions (as well as ALBs and API Gateway) to filter requests before they reach the origin; AWS Shield Standard DDoS protection applies to all CloudFront distributions at no charge. See [Security](security.html).

## Amazon API Gateway

API Gateway is a managed front door for APIs backed by Lambda, HTTP services, or direct AWS service integrations. It offers three API types:

| Feature | **REST API** | **HTTP API** | **WebSocket API** |
|---|---|---|---|
| Price, first tier | USD 3.50 per million requests | USD 1.00 per million requests | USD 1.00 per million messages, plus 0.25 per million connection-minutes |
| Endpoint types | Edge-optimized, Regional, Private | Regional | Regional |
| Authorization | IAM, Cognito, JWT authorizers (since 2026), Lambda authorizers, resource policies | IAM, JWT authorizers (Cognito or any OIDC issuer), Lambda authorizers | IAM, Lambda authorizers |
| API keys and usage plans (per-client throttling and quotas) | Yes | No | No |
| Request validation and body transformation | Yes | Parameter mapping only | Route selection and templates |
| Caching | Yes | No | No |
| AWS WAF | Yes | No | No |
| Response streaming | Yes | No | Not applicable |
| X-Ray tracing | Yes | No | No |
| Private integrations (ALB, NLB) | Yes | Yes, plus Cloud Map | No |

Choose **HTTP APIs** for straightforward Lambda or HTTP proxies; choose **REST APIs** when you need usage plans, WAF, caching, request validation, private endpoints, or response streaming. REST API integrations time out after 29 seconds by default (HTTP APIs allow up to 30); for longer operations, return `202 Accepted` and complete the work asynchronously, or use response streaming.

```bash
# REST API: throttle and meter a client tier
aws apigateway create-usage-plan --name basic \
  --api-stages apiId=a1b2c3d4e5,stage=prod \
  --throttle burstLimit=100,rateLimit=50 \
  --quota limit=100000,period=MONTH

# HTTP API: JWT authorizer against a Cognito user pool
aws apigatewayv2 create-authorizer --api-id a1b2c3d4e5 \
  --name cognito-jwt --authorizer-type JWT \
  --identity-source '$request.header.Authorization' \
  --jwt-configuration Audience=my-app-client-id,Issuer=https://cognito-idp.us-east-1.amazonaws.com/us-east-1_EXAMPLE
```

**API Gateway or ALB?** An ALB costs USD 0.0225 per hour plus USD 0.008 per load balancer capacity unit (LCU) per hour, about USD 22 a month with one LCU in use. An HTTP API reaches that at roughly 22 million requests a month, or 8 per second on average. Beyond that the ALB is cheaper, and it supports long-lived connections, gRPC and WebSockets. API Gateway adds API management (keys, quotas, validation, per-client throttling) and scales to zero cost at zero traffic. Many architectures use API Gateway for public, partner-facing APIs and an ALB for high-volume first-party traffic.

For API design itself (resource modelling, versioning, pagination, error formats), see [API Design](../../api-design/).

## Amazon Route 53

Route 53 provides public and private DNS, domain registration, and health checks. **Alias records** point a name (including the zone apex, `example.com`) at AWS resources such as CloudFront, ALBs, and API Gateway without a CNAME and without query charges.

| Routing policy | Behaviour | Use |
|---|---|---|
| Simple | One record set | Single endpoint |
| Weighted | Split by weight | Canary and blue/green cut-overs |
| Latency-based | Lowest-latency Region for the resolver | Active-active multi-Region |
| Failover | Primary/secondary driven by health checks | Active-passive disaster recovery |
| Geolocation / geoproximity | By user location, with optional bias | Data residency, regional content |
| IP-based | By client CIDR | Routing specific networks to specific endpoints |
| Multivalue answer | Up to eight healthy records | Simple client-side load spreading |
| AZ affinity (private zones) | The resource in the AZ the query came from, then wider | Keeping service-to-service traffic inside an AZ |

**Route 53 Resolver** handles DNS inside VPCs; inbound and outbound Resolver endpoints connect it with on-premises DNS, and **Resolver DNS Firewall** blocks lookups of malicious or unapproved domains. **AWS Global Accelerator** is the alternative to DNS-based steering when clients need two static anycast IP addresses and sub-minute failover independent of DNS caching.

## Common pitfalls

| Pitfall | Consequence | Fix |
|---|---|---|
| One zonal NAT gateway for all AZs | Egress fails when that AZ fails; cross-AZ data charges | One zonal NAT gateway per AZ, or a regional NAT gateway |
| All AWS API traffic through NAT | Large per-GB NAT processing charges (ECR image pulls and S3 are common culprits) | Gateway endpoints for S3/DynamoDB; interface endpoints for high-volume services |
| `0.0.0.0/0` on SSH or RDP | Instances exposed to internet-wide scanning | Session Manager instead of SSH; no inbound admin ports |
| IP-based security group rules between tiers | Rules break as instances and tasks scale | Reference security groups |
| Overlapping CIDRs | VPCs cannot be peered or routed through Transit Gateway | Plan with IPAM; PrivateLink or VPC Lattice when overlap is unavoidable |
| Undersized private subnets | IP exhaustion blocks scaling of ECS tasks, Lambda ENIs, EKS pods | Use /20 or larger for compute subnets; add secondary CIDRs or IPv6 |
| Public S3 origin behind CloudFront | Users bypass the CDN, WAF, and access controls | Origin Access Control with a private bucket |
| Frequent `/*` invalidations | Invalidation charges and cold caches | Content-hashed filenames, long TTLs |
| Unused Elastic IPs and public IPv4 addresses | USD 0.005 per hour each, in use or idle | Release them; prefer private subnets and IPv6 |

## See also

- [Networking Fundamentals](../networking/): TCP/IP, DNS and routing underneath all this
- [Cloud Networking](../networking/cloud-networking.html): the same design problems across providers
- [Security & Identity](security.html): WAF, Shield and IAM
- [Cost Optimization](cost.html): data transfer in the context of the whole bill
- [Troubleshooting](troubleshooting.html): working through a connection that fails
- [Kubernetes](../kubernetes/): EKS networking builds on these VPC primitives
