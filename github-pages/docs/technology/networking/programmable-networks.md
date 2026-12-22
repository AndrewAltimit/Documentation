---
layout: docs
title: "Networking: Programmable Networks"
description: "SDN, P4, eBPF, NFV and segment routing: how the control plane, the switch pipeline and the path itself became software, and where each approach worked."
permalink: /docs/technology/networking/programmable-networks.html
---

A traditional router bundles three things in one closed box: a **control plane** that decides where packets go, a **data plane** that forwards them, and silicon that fixes which protocols it can understand. Programmable networking pulls these apart and gives each an open interface. The gain is that network behaviour can be changed, tested and rolled back like other software. The cost is that you now own that software, inside a time budget of a few nanoseconds per packet.

## From Appliances to Software

| Layer | Traditional | Programmable | Technologies |
|-------|-------------|--------------|------------|
| Control plane | Distributed routing protocols in vendor firmware on every box | Logically centralized controller, or open routing stacks | SDN controllers, OpenFlow, P4Runtime, gNMI; FRRouting |
| Network operating system | Vendor-integrated | Open NOS on merchant silicon ("white box") | SONiC, Linux-based NOSes |
| Switch data plane | Fixed-function ASIC | Reconfigurable match-action pipeline | P4 |
| Host data plane | Kernel network stack | Verified programs attached to kernel hooks, or kernel bypass | eBPF/XDP, DPDK |
| Network functions | Dedicated hardware appliances | Software on commodity servers or Kubernetes | NFV (VNFs, CNFs), service chaining |
| Forwarding fabric | Independent IP lookup at every hop | Path or service encoded in the packet | MPLS, Segment Routing, SRv6 |

## Software-Defined Networking

**Software-defined networking** (SDN) moves the control plane out of individual devices into a logically centralized controller that has a global view of the network, computes forwarding state, and installs it in comparatively simple switches. Distributed routing converges on *a* consistent answer; a program that sees every link and demand can look for a *good* one.

### Architecture

<figure class="fig fig--wide">
<svg viewBox="0 0 720 268" role="img" aria-label="Left: three routers each containing a control plane and a data plane and exchanging routes. Right: applications above a controller that programs three switches containing only data planes">
<defs><marker id="pn-p" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="th" x="20" y="20">Traditional: every box decides for itself</text>
<text class="th" x="400" y="20">SDN: one program decides, boxes forward</text>
<rect class="box" x="20" y="110" width="96" height="130" rx="6"/>
<rect class="w2" x="28" y="120" width="80" height="48" rx="5"/>
<text class="th" x="68" y="140" text-anchor="middle">control</text>
<text class="t2" x="68" y="157" text-anchor="middle">OSPF, BGP</text>
<rect class="w1" x="28" y="178" width="80" height="52" rx="5"/>
<text class="th" x="68" y="198" text-anchor="middle">data</text>
<text class="t2" x="68" y="216" text-anchor="middle">forwarding</text>
<path class="edge dash" d="M116 144H130" marker-start="url(#pn-p)" marker-end="url(#pn-p)"/>
<rect class="box" x="132" y="110" width="96" height="130" rx="6"/>
<rect class="w2" x="140" y="120" width="80" height="48" rx="5"/>
<text class="th" x="180" y="140" text-anchor="middle">control</text>
<text class="t2" x="180" y="157" text-anchor="middle">OSPF, BGP</text>
<rect class="w1" x="140" y="178" width="80" height="52" rx="5"/>
<text class="th" x="180" y="198" text-anchor="middle">data</text>
<text class="t2" x="180" y="216" text-anchor="middle">forwarding</text>
<path class="edge dash" d="M228 144H242" marker-start="url(#pn-p)" marker-end="url(#pn-p)"/>
<rect class="box" x="244" y="110" width="96" height="130" rx="6"/>
<rect class="w2" x="252" y="120" width="80" height="48" rx="5"/>
<text class="th" x="292" y="140" text-anchor="middle">control</text>
<text class="t2" x="292" y="157" text-anchor="middle">OSPF, BGP</text>
<rect class="w1" x="252" y="178" width="80" height="52" rx="5"/>
<text class="th" x="292" y="198" text-anchor="middle">data</text>
<text class="t2" x="292" y="216" text-anchor="middle">forwarding</text>
<text class="t2" x="180" y="92" text-anchor="middle">neighbours exchange routes; each computes its own table</text>
<rect class="box" x="400" y="36" width="300" height="30" rx="5"/>
<text class="th" x="550" y="56" text-anchor="middle">applications: policy, traffic engineering</text>
<rect class="w2" x="400" y="92" width="300" height="48" rx="5"/>
<text class="th" x="550" y="113" text-anchor="middle">controller</text><text class="t2" x="550" y="130" text-anchor="middle">topology, paths, desired state</text>
<path class="edge" d="M550 66V90" marker-start="url(#pn-p)" marker-end="url(#pn-p)"/>
<text class="t2" x="558" y="84">northbound API</text>
<rect class="box" x="400" y="178" width="92" height="62" rx="6"/>
<rect class="w1" x="407" y="185" width="78" height="48" rx="5"/>
<text class="th" x="446" y="205" text-anchor="middle">data</text>
<text class="t2" x="446" y="222" text-anchor="middle">flow tables</text>
<path class="edge" d="M446 140V176" marker-start="url(#pn-p)" marker-end="url(#pn-p)"/>
<rect class="box" x="504" y="178" width="92" height="62" rx="6"/>
<rect class="w1" x="511" y="185" width="78" height="48" rx="5"/>
<text class="th" x="550" y="205" text-anchor="middle">data</text>
<text class="t2" x="550" y="222" text-anchor="middle">flow tables</text>
<path class="edge" d="M550 140V176" marker-start="url(#pn-p)" marker-end="url(#pn-p)"/>
<rect class="box" x="608" y="178" width="92" height="62" rx="6"/>
<rect class="w1" x="615" y="185" width="78" height="48" rx="5"/>
<text class="th" x="654" y="205" text-anchor="middle">data</text>
<text class="t2" x="654" y="222" text-anchor="middle">flow tables</text>
<path class="edge" d="M654 140V176" marker-start="url(#pn-p)" marker-end="url(#pn-p)"/>
<text class="t2" x="550" y="258" text-anchor="middle">southbound API: P4Runtime, gNMI, OpenFlow</text>
</svg>
<figcaption>What SDN moves. The orange control plane leaves the boxes and becomes one program with a view of the whole network; the blue forwarding hardware stays where it was, now filled in through an open interface.</figcaption>
</figure>

- The **controller** (historically ONOS, OpenDaylight, Ryu, Faucet) maintains the topology and computes forwarding decisions.
- The **southbound API** programs devices: OpenFlow for flow tables, P4Runtime for P4 pipelines, and NETCONF or gNMI with YANG models for configuration and telemetry.
- The **northbound API** lets applications express what they want (a path with a latency bound, isolation between tenants) without touching individual devices. **Intent-based networking** pushes this further: operators declare an outcome and the system derives, applies, and continuously verifies the configuration.

### OpenFlow and the Match-Action Abstraction

OpenFlow (McKeown et al., 2008) launched SDN. Its abstraction is the **flow table**, an ordered list of entries, each with:

- a **match** over header fields (ingress port, Ethernet addresses, VLAN, IP addresses, TCP/UDP ports, and so on),
- **actions** (output to a port, drop, rewrite a field, push or pop a tag, send to the controller),
- a **priority** (the highest-priority matching entry wins),
- **counters** and **timeouts** (idle and hard).

A packet that matches no entry hits the **table-miss** entry, which usually sends it to the controller in a **packet-in** message. The controller decides what to do, installs a rule with a **flow-mod** so later packets of the flow stay in the hardware fast path, and releases the current packet with a **packet-out**:

```mermaid
sequenceDiagram
    participant H1 as Host A
    participant SW as Switch
    participant C as Controller
    H1->>SW: First packet of a new flow
    Note over SW: No matching entry (table miss)
    SW->>C: packet-in (headers, ingress port)
    C->>SW: flow-mod (match, actions, idle timeout)
    C->>SW: packet-out (forward this packet)
    SW->>SW: Later packets match the new entry at line rate
```

OpenFlow 1.1 and later generalized the single table into a **multi-table pipeline** with metadata passed between tables, and added **group tables** for multipath, multicast, and fast failover. The last specification, OpenFlow 1.5.1, dates from 2015.

A reactive learning switch shows the controller's side of the loop:

```python
from collections import defaultdict

class LearningSwitchApp:
    """Reactive L2 learning switch, the 'hello world' of SDN controllers.

    The controller sees only table misses (packet-in). It learns which port
    each source MAC is behind and, once the destination is known, installs
    a flow so the switch forwards the rest of the traffic itself."""

    def __init__(self, channel):
        self.channel = channel                  # sends flow-mod / packet-out
        self.mac_to_port = defaultdict(dict)    # switch id -> {mac: port}

    def on_switch_connect(self, dpid):
        # Table-miss entry: lowest priority, match everything, punt to controller
        self.channel.flow_mod(dpid, priority=0, match={}, actions=["CONTROLLER"])

    def on_packet_in(self, dpid, in_port, src, dst, frame):
        table = self.mac_to_port[dpid]
        table[src] = in_port                    # learn where src lives
        out_port = table.get(dst)
        if out_port is None:                    # unknown destination: flood
            self.channel.packet_out(dpid, frame, actions=["FLOOD"])
            return
        self.channel.flow_mod(dpid, priority=10,
                              match={"in_port": in_port, "eth_dst": dst},
                              actions=[f"OUTPUT:{out_port}"], idle_timeout=300)
        self.channel.packet_out(dpid, frame, actions=[f"OUTPUT:{out_port}"])
```

### Design Choices

| Choice | Option A | Option B |
|---|---|---|
| Flow installation | **Reactive**: first packet of each flow goes to the controller. Economical with table space; adds setup latency and makes the controller a bottleneck under churn. | **Proactive**: rules computed and pushed before traffic arrives. No per-flow round trips; needs larger tables and full knowledge of expected traffic. |
| Controller placement | **Centralized** view, implemented as a replicated cluster (ONOS uses Raft-based distributed stores) so the view survives failures | **Hybrid**: distributed routing protocols keep basic reachability; the controller only overrides selected paths |

Production networks overwhelmingly choose proactive installation and hybrid control, because a data plane that depends on a reachable controller for every new flow is fragile.

### SDN in Practice

Pure OpenFlow networks, with dumb switches and a central brain, remained a niche. The SDN idea succeeded in other forms:

- **Wide-area traffic engineering.** Google's B4 (2013) and Microsoft's SWAN (2013) use central controllers to allocate inter-data-centre WAN capacity, running links far hotter than distributed routing would allow.
- **Overlay and cloud networking.** Cloud VPCs and platforms such as VMware NSX implement tenant networks in software on the hosts, with a controller programming virtual switches; see [Cloud Networking](cloud-networking.html).
- **SD-WAN.** Enterprise branch networks steer traffic across broadband, LTE, and MPLS links under central policy.
- **Controllers speaking routing protocols.** In provider networks the "controller" is often a path computation element (PCE) that learns topology through BGP-LS and programs Segment Routing policies with PCEP or BGP, leaving the distributed IGP in place.
- **Model-driven management.** gNMI, gNOI, and OpenConfig YANG models give a vendor-neutral, programmable interface for configuration and streaming telemetry.
- **Open network operating systems.** SONiC, originally from Microsoft and now a Linux Foundation project, runs on switches from many vendors and is widely deployed in hyperscale data centres.

Institutionally, the Open Networking Foundation, which stewarded OpenFlow, ONOS, and P4, merged into the Linux Foundation in December 2023.

> The distributed routing protocols that SDN complements or replaces (OSPF, BGP, per-hop shortest-path forwarding) are covered in [Routing & Switching](routing.html).

## P4: Programming the Switch Pipeline

OpenFlow can only match the header fields its switch ASIC was built to parse. **P4** (Programming Protocol-independent Packet Processors; Bosshart et al., 2014) goes a level lower: the program defines which headers exist, how they are parsed, and what tables process them. New protocols can then be deployed without new silicon.

### The PISA Pipeline

P4 programs target the **Protocol-Independent Switch Architecture** (PISA) or a variation of it:

<figure class="fig fig--wide">
<svg viewBox="0 0 720 300" role="img" aria-label="P4 pipeline of parser, ingress, queues, egress and deparser, with one ingress table expanded to show three entries; destination 10.7.1.9 matches the 10.7.0.0/16 row">
<defs><marker id="pn-q" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<rect class="w1" x="84" y="40" width="96" height="50" rx="5"/>
<text class="th" x="132" y="62" text-anchor="middle">Parser</text><text class="t2" x="132" y="79" text-anchor="middle">headers out</text>
<path class="edge" d="M66 65H82" marker-end="url(#pn-q)"/>
<rect class="w1" x="198" y="40" width="96" height="50" rx="5"/>
<text class="th" x="246" y="62" text-anchor="middle">Ingress</text><text class="t2" x="246" y="79" text-anchor="middle">match, act</text>
<path class="edge" d="M180 65H196" marker-end="url(#pn-q)"/>
<rect class="box" x="312" y="40" width="96" height="50" rx="5"/>
<text class="th" x="360" y="62" text-anchor="middle">Queues</text><text class="t2" x="360" y="79" text-anchor="middle">fixed function</text>
<path class="edge" d="M294 65H310" marker-end="url(#pn-q)"/>
<rect class="w1" x="426" y="40" width="96" height="50" rx="5"/>
<text class="th" x="474" y="62" text-anchor="middle">Egress</text><text class="t2" x="474" y="79" text-anchor="middle">match, act</text>
<path class="edge" d="M408 65H424" marker-end="url(#pn-q)"/>
<rect class="w1" x="540" y="40" width="96" height="50" rx="5"/>
<text class="th" x="588" y="62" text-anchor="middle">Deparser</text><text class="t2" x="588" y="79" text-anchor="middle">headers in</text>
<path class="edge" d="M522 65H538" marker-end="url(#pn-q)"/>
<path class="edge" d="M636 65H652" marker-end="url(#pn-q)"/>
<text x="20" y="70">packet</text>
<text x="656" y="70">packet</text>
<text class="t2" x="84" y="24">blue: defined by your P4 program</text>
<path class="edge dash" d="M210 90L84 124M282 90L636 124"/>
<rect class="box" x="84" y="124" width="552" height="146" rx="6"/>
<text class="th" x="98" y="146">ipv4_lpm, one match-action table</text>
<text class="t2" x="98" y="170">key: dstAddr (lpm)</text>
<text class="t2" x="300" y="170">action</text>
<text class="t2" x="430" y="170">parameters</text>
<path class="grid" d="M98 178H622"/>
<text class="tm" x="98" y="200">10.0.0.0/8</text>
<text class="tm" x="300" y="200">ipv4_forward</text>
<text class="tm" x="430" y="200">port 1, MAC …:01</text>
<rect class="hot" x="92" y="208" width="536" height="22" rx="3"/>
<text class="tm" x="98" y="224">10.7.0.0/16</text>
<text class="tm" x="300" y="224">ipv4_forward</text>
<text class="tm" x="430" y="224">port 4, MAC …:04</text>
<text class="tm" x="98" y="248">default</text>
<text class="tm" x="300" y="248">drop</text>
<text class="tm" x="430" y="248"></text>
<text class="t2" x="360" y="292" text-anchor="middle">program fixes the columns; control plane fills the rows over P4Runtime</text>
</svg>
<figcaption>The PISA pipeline, with the table from the program below opened up. A packet for 10.7.1.9 matches both prefixes; the longer one wins (highlighted), its action runs with the stored parameters, and the packet moves on. Each stage takes a fixed time, which is why the pipeline runs at line rate whatever the program does.</figcaption>
</figure>

1. The **parser** is a state machine that extracts headers into typed structures; the programmer defines the protocol graph.
2. **Ingress match-action** stages look up extracted fields in tables and run actions (rewrite headers, set metadata, choose an egress port, drop).
3. The **traffic manager** queues, schedules, and replicates packets (fixed function).
4. **Egress match-action** stages apply per-output-port processing.
5. The **deparser** serializes the possibly modified headers back onto the wire.

The P4 compiler maps the program onto a target (a switch ASIC, SmartNIC or DPU, FPGA, or a software switch such as BMv2), and the control plane fills tables at runtime through **P4Runtime**, a gRPC API.

### A Minimal P4 Program

The program below targets the `v1model` architecture of the BMv2 reference software switch. It parses Ethernet and IPv4, forwards by longest-prefix match, decrements the TTL and recomputes the checksum. The parts that carry the idea:

```text
header ipv4_t {
    bit<4>  version;    bit<4>  ihl;       bit<8>  diffserv;
    bit<16> totalLen;   bit<16> identification;
    bit<3>  flags;      bit<13> fragOffset;
    bit<8>  ttl;        bit<8>  protocol;  bit<16> hdrChecksum;
    bit<32> srcAddr;    bit<32> dstAddr;
}

state parse_ipv4 { pkt.extract(hdr.ipv4); transition accept; }

action ipv4_forward(bit<48> nextHopMac, bit<9> port) {
    std.egress_spec      = port;
    hdr.ethernet.srcAddr = hdr.ethernet.dstAddr;
    hdr.ethernet.dstAddr = nextHopMac;
    hdr.ipv4.ttl         = hdr.ipv4.ttl - 1;
}

table ipv4_lpm {
    key            = { hdr.ipv4.dstAddr: lpm; }
    actions        = { ipv4_forward; drop; }
    size           = 1024;
    default_action = drop();
}
```

<details markdown="1">
<summary>The complete program</summary>

```text
#include <core.p4>
#include <v1model.p4>

const bit<16> TYPE_IPV4 = 0x0800;

header ethernet_t {
    bit<48> dstAddr;
    bit<48> srcAddr;
    bit<16> etherType;
}

header ipv4_t {
    bit<4>  version;    bit<4>  ihl;       bit<8>  diffserv;
    bit<16> totalLen;   bit<16> identification;
    bit<3>  flags;      bit<13> fragOffset;
    bit<8>  ttl;        bit<8>  protocol;  bit<16> hdrChecksum;
    bit<32> srcAddr;    bit<32> dstAddr;
}

struct headers_t  { ethernet_t ethernet; ipv4_t ipv4; }
struct metadata_t { }

parser MyParser(packet_in pkt, out headers_t hdr,
                inout metadata_t meta, inout standard_metadata_t std) {
    state start {
        pkt.extract(hdr.ethernet);
        transition select(hdr.ethernet.etherType) {
            TYPE_IPV4: parse_ipv4;
            default:   accept;
        }
    }
    state parse_ipv4 {
        pkt.extract(hdr.ipv4);
        transition accept;
    }
}

control MyIngress(inout headers_t hdr, inout metadata_t meta,
                  inout standard_metadata_t std) {
    action drop() { mark_to_drop(std); }

    action ipv4_forward(bit<48> nextHopMac, bit<9> port) {
        std.egress_spec      = port;
        hdr.ethernet.srcAddr = hdr.ethernet.dstAddr;
        hdr.ethernet.dstAddr = nextHopMac;
        hdr.ipv4.ttl         = hdr.ipv4.ttl - 1;
    }

    table ipv4_lpm {
        key            = { hdr.ipv4.dstAddr: lpm; }
        actions        = { ipv4_forward; drop; }
        size           = 1024;
        default_action = drop();
    }

    apply {
        if (hdr.ipv4.isValid() && hdr.ipv4.ttl > 1) {
            ipv4_lpm.apply();
        } else {
            drop();
        }
    }
}

control MyVerifyChecksum(inout headers_t hdr, inout metadata_t meta) { apply { } }
control MyEgress(inout headers_t hdr, inout metadata_t meta,
                 inout standard_metadata_t std) { apply { } }

control MyComputeChecksum(inout headers_t hdr, inout metadata_t meta) {
    apply {
        update_checksum(hdr.ipv4.isValid(),
            { hdr.ipv4.version, hdr.ipv4.ihl, hdr.ipv4.diffserv,
              hdr.ipv4.totalLen, hdr.ipv4.identification, hdr.ipv4.flags,
              hdr.ipv4.fragOffset, hdr.ipv4.ttl, hdr.ipv4.protocol,
              hdr.ipv4.srcAddr, hdr.ipv4.dstAddr },
            hdr.ipv4.hdrChecksum, HashAlgorithm.csum16);
    }
}

control MyDeparser(packet_out pkt, in headers_t hdr) {
    apply { pkt.emit(hdr.ethernet); pkt.emit(hdr.ipv4); }
}

V1Switch(MyParser(), MyVerifyChecksum(), MyIngress(), MyEgress(),
         MyComputeChecksum(), MyDeparser()) main;
```

</details>

The program defines the *shape* of the `ipv4_lpm` table but none of its entries; a controller installs routes at runtime over P4Runtime, exactly as a routing daemon would program a conventional FIB.

### Match Kinds

| Match kind | Semantics | Typical hardware | Used for |
|---|---|---|---|
| `exact` | Key equals value | Hash table in SRAM | MAC tables, tunnel IDs, flow state |
| `lpm` | Longest matching prefix wins | TCAM or algorithmic LPM | IP routing |
| `ternary` | Value and mask, with priority | TCAM | ACLs, firewall rules, classification |
| `range` | Key within an interval | TCAM (expanded) | Port ranges |

### What a Programmable Data Plane Enables

- **In-band Network Telemetry (INT).** Each switch appends its identity, queue depth, and timestamps to packets as they pass, giving per-packet, per-hop visibility of where latency accumulates, far beyond what sampled counters can show.
- **In-network computing.** Stateful registers let switches keep per-flow state and run algorithms at line rate: count-min sketches for heavy-hitter detection, load balancing, key-value caching (NetCache), and aggregation of gradients for distributed training (SwitchML).
- **Custom protocols and encapsulations** deployed as software updates rather than hardware refreshes.

The constraints are what make line rate possible: a hardware pipeline has a fixed number of stages, each table is applied at most once per packet, memory per stage is small, and there are no unbounded loops. Software targets remove these limits at orders of magnitude lower throughput.

### Status in 2026

The language is stable: the current P4<sub>16</sub> specification is version 1.2.5 (October 2024), and P4Runtime reached version 1.6.0 in October 2026. The hardware landscape has shifted. Intel's Tofino line was the flagship programmable switch ASIC, but Intel stopped developing new Tofino generations in 2023; its software development kit has since been released as open source (`open-p4studio`). P4 activity has moved toward SmartNICs and DPUs (with the **Portable NIC Architecture**, PNA), FPGAs, and software targets, including backends of the reference compiler `p4c` that generate DPDK and eBPF code. The P4 project is now hosted by the Linux Foundation.

## eBPF and XDP: The Programmable Host

**eBPF** lets verified programs run inside the Linux kernel, attached to hooks throughout the network stack, without writing kernel modules. The kernel's **verifier** proves each program terminates and only accesses memory it is allowed to, then a JIT compiles it to native code. Programs keep state and communicate with user space through **maps** (hash tables, arrays, ring buffers).

For networking, two hooks matter most. **XDP** runs in the network driver before the kernel allocates anything for the packet, so it can drop, bounce or redirect at the lowest possible cost. **tc** runs later, when the packet's full metadata exists, and in both directions. Hooks at `connect()` can do better still: rewriting a service address once per connection removes per-packet NAT altogether. The verifier, maps, all attach points and a working XDP filter are on [Kernel Networking & eBPF](../../linux/networking-and-ebpf.html).

Compared with P4, eBPF trades speed for generality. A switch pipeline forwards terabits per second with tiny per-flow memory; a host handles its own traffic, with gigabytes of state, on programs that can be replaced without interrupting a connection.

eBPF is a mainstream data plane in its own right. **Cilium**, a CNCF graduated project, implements Kubernetes networking, network policy, load balancing, and observability entirely in eBPF; Meta's **Katran** is an XDP-based L4 load balancer; large CDNs drop DDoS traffic with XDP; and the `netkit` device (Linux 6.7) gives containers an eBPF-programmable interface with host-level performance. See [Kubernetes networking](../kubernetes/fundamentals-networking.html) for the CNI context.

## Network Function Virtualization

**Network function virtualization** (NFV) replaces dedicated appliances (firewalls, load balancers, broadband gateways, mobile packet cores) with software running on commodity servers. Functions can be deployed in minutes, scaled with demand, and chained together.

### The ETSI Reference Architecture

```mermaid
flowchart TB
    subgraph MANO["Management and orchestration (MANO)"]
        NFVO["NFV orchestrator"]
        VNFM["VNF manager"]
        VIM["Virtualized infrastructure manager<br/>(OpenStack, Kubernetes)"]
        NFVO --> VNFM --> VIM
    end
    subgraph FUNCS["Network functions"]
        V1["vFirewall"]
        V2["vRouter"]
        V3["5G UPF"]
    end
    NFVI["NFV infrastructure: compute, storage, network"]
    FUNCS --> NFVI
    VNFM -.->|lifecycle| FUNCS
    VIM -.->|resources| NFVI
```

- **NFVI** is the compute, storage, and network substrate.
- **VNFs** are the functions themselves, originally packaged as virtual machines. The industry has largely moved to **CNFs** (cloud-native network functions) packaged as containers and managed by Kubernetes, with projects such as Nephio automating their deployment.
- **MANO** instantiates, scales, heals, and chains functions from declarative descriptors.

The 5G core is NFV's largest success: its functions (AMF, SMF, UPF, and others) are specified as services and are typically deployed as CNFs; see [Wireless & Mobile](wireless-and-mobile.html).

NFV and SDN are complementary. NFV virtualizes *what* a function is; SDN or segment routing steers *how* traffic reaches it. **Service function chaining** (SFC) sends a flow through an ordered list of functions (for example firewall, then IDS, then load balancer) regardless of where each runs, encoding the chain with the Network Service Header (NSH, RFC 8300) or an SRv6 segment list.

### Fast Packet Processing

<figure class="fig">
<svg viewBox="0 0 720 262" role="img" aria-label="Time available per packet: 1230 nanoseconds at 10 gigabits with full-size packets, 67 with minimum size, 123 and 6.7 at 100 gigabits, 1.7 at 400 gigabits, compared with about 100 nanoseconds for a memory access">
<path class="grid" d="M190 30V214"/>
<text class="t2" x="190" y="232" text-anchor="middle">1</text>
<path class="grid" d="M330.6 30V214"/>
<text class="t2" x="330.6" y="232" text-anchor="middle">10</text>
<path class="grid" d="M471.3 30V214"/>
<text class="t2" x="471.3" y="232" text-anchor="middle">100</text>
<path class="grid" d="M611.9 30V214"/>
<text class="t2" x="611.9" y="232" text-anchor="middle">1,000</text>
<path class="axis" d="M190 214H640"/>
<text class="t2" x="415" y="252" text-anchor="middle">nanoseconds per packet (logarithmic)</text>
<text class="t2" x="180" y="55" text-anchor="end">10 Gb/s, 1,538 B on wire</text>
<rect class="w1" x="190" y="38" width="434.5" height="24" rx="2"/>
<text x="631.5" y="55">1,230 ns</text>
<text class="t2" x="180" y="89" text-anchor="end">10 Gb/s, 84 B</text>
<rect class="w1" x="190" y="72" width="257" height="24" rx="2"/>
<text x="439" y="89" text-anchor="end">67.2 ns</text>
<text class="t2" x="180" y="123" text-anchor="end">100 Gb/s, 1,538 B</text>
<rect class="w1" x="190" y="106" width="293.9" height="24" rx="2"/>
<text x="490.9" y="123">123 ns</text>
<text class="t2" x="180" y="157" text-anchor="end">100 Gb/s, 84 B</text>
<rect class="w1" x="190" y="140" width="116.3" height="24" rx="2"/>
<text x="313.3" y="157">6.7 ns</text>
<text class="t2" x="180" y="191" text-anchor="end">400 Gb/s, 84 B</text>
<rect class="w1" x="190" y="174" width="31.7" height="24" rx="2"/>
<text x="228.7" y="191">1.7 ns</text>
<path class="s2 dash" d="M471.3 26V214"/>
<text class="t2" x="471.3" y="18" text-anchor="middle">one main-memory access, about 100 ns</text>
</svg>
<figcaption>Time between packets on a saturated link, counting preamble and inter-frame gap (84 bytes on the wire for the smallest frame, 1,538 for a 1,500-byte packet). At 100 Gb/s a core has less than a tenth of one memory access per small packet, so software must batch, spread load over cores, and keep its state in cache.</figcaption>
</figure>

A 100 Gb/s NIC can deliver 148.8 million minimum-size packets per second. A function that sends each one through the general-purpose kernel stack cannot keep up. Production NFV relies on:

| Technique | How it works | Trade-off |
|---|---|---|
| DPDK | Poll-mode user-space drivers bypass the kernel; dedicated cores, hugepages, lockless rings | Very high throughput; cores spin at 100% and the kernel's tools and stack are bypassed |
| eBPF/XDP | Processing in the driver, inside the kernel | Keeps kernel integration and tooling; constrained programming model |
| SR-IOV | NIC exposes many virtual functions assigned directly to VMs or containers | Near-native I/O; live migration and policy enforcement become harder |
| SmartNICs and DPUs | Offload switching, encryption, storage, and whole virtual switches to the NIC's own processors (NVIDIA BlueField, AMD Pensando, Intel IPU, AWS Nitro) | Frees host CPUs and isolates the infrastructure from tenants; vendor-specific programming models |

## Label and Segment Forwarding

Plain IP forwarding makes an independent longest-prefix-match decision at every router. That is robust but gives little control over *which* path a flow takes. Label and segment forwarding encode a path or a service into the packet so the core simply follows instructions.

### MPLS

**Multiprotocol Label Switching** forwards on short labels rather than IP addresses. A 32-bit label stack entry sits between the layer-2 and layer-3 headers:

| Field | Bits | Purpose |
|---|---|---|
| Label | 20 | Forwarding identifier, meaningful only to the receiving router |
| Traffic Class (TC) | 3 | QoS class (formerly "EXP") |
| Bottom of Stack (S) | 1 | Set on the last entry; labels can be stacked |
| TTL | 8 | Loop protection, copied from or to the IP TTL |

```mermaid
flowchart LR
    CE1["Customer<br/>site A"] --> PE1["Ingress PE<br/>push label 100"]
    PE1 -->|"100"| P1["P router<br/>swap 100 to 200"]
    P1 -->|"200"| P2["Penultimate P<br/>pop"]
    P2 -->|"IP"| PE2["Egress PE<br/>IP lookup"]
    PE2 --> CE2["Customer<br/>site B"]
```

The ingress **label edge router** classifies a packet into a forwarding equivalence class and **pushes** a label; each **label switching router** **swaps** it with an exact-match lookup; the label is **popped** at or just before the egress (penultimate-hop popping). Labels are distributed by LDP, or by RSVP-TE for explicitly routed traffic-engineering tunnels.

MPLS remains the backbone of service-provider networks because of what the label stack enables:

- **Traffic engineering**: explicit label-switched paths pinned along non-shortest routes to balance load or meet latency constraints.
- **VPNs**: BGP/MPLS **L3VPN** (RFC 4364) carries many customers' overlapping address spaces across one core, with an outer transport label and an inner VPN label. For layer-2 services, **EVPN** (RFC 7432) has largely replaced VPLS.
- **Fast reroute**: precomputed backup paths restore traffic within about 50 ms of a link failure.

### Segment Routing

**Segment Routing** (SR, RFC 8402) keeps source routing through labels but removes the per-tunnel signalling state of LDP and RSVP-TE. The ingress node encodes a path as an ordered list of **segments**; transit routers execute the top segment and move to the next, holding no per-flow state.

- A **prefix (node) segment** means "go to node X by the shortest path" (loose routing).
- An **adjacency segment** means "leave through this specific link" (strict routing).
- Segments are advertised as **segment identifiers** (SIDs) by IS-IS or OSPF extensions, so any head end or controller can build explicit paths from the link-state database. Prefix SIDs are indices into a network-wide label block (the SRGB); adjacency SIDs are local to one router.

```python
def sr_mpls_label_stack(path, prefix_sid, adj_sid, srgb_base=16000):
    """Turn an explicit hop list into an SR-MPLS label stack (top label first).

    prefix_sid: {node: index}  -> label srgb_base + index, shortest path to node
    adj_sid:    {(a, b): label} -> local label that forces the a->b link
    Hops listed in adj_sid are pinned (strict); others use shortest paths (loose).
    """
    stack = []
    for a, b in zip(path, path[1:]):
        if (a, b) in adj_sid:
            stack.append(adj_sid[(a, b)])
        else:
            stack.append(srgb_base + prefix_sid[b])
    return stack

# Force the R2->R3 link, then reach R5 by shortest path
print(sr_mpls_label_stack(["R1", "R2", "R3", "R5"],
                          prefix_sid={"R2": 2, "R3": 3, "R5": 5},
                          adj_sid={("R2", "R3"): 24023}))
# [16002, 24023, 16005]
```

A real head end compresses this further, emitting a prefix SID only where the shortest path would diverge from the intended one. Because paths are just lists, SR also enables **TI-LFA** (topology-independent loop-free alternate) fast reroute, where each router precomputes a repair segment list that protects against any single link or node failure.

SR has two data planes:

- **SR-MPLS**: segments are MPLS labels, reusing existing MPLS hardware with a simpler control plane.
- **SRv6**: segments are IPv6 addresses carried in a **Segment Routing Header** (SRH, RFC 8754).

### SRv6 Network Programming

In SRv6 a SID is a 128-bit IPv6 address structured as **locator:function:argument**. The locator is a routable prefix that brings the packet to a node; the function tells that node what to do with it. RFC 8986 defines the standard behaviours:

| Behaviour | Action at the node owning the SID |
|---|---|
| End | Endpoint: advance to the next segment in the SRH and forward |
| End.X | Advance and send out a specific adjacency (the SRv6 adjacency SID) |
| End.DT4 / End.DT6 / End.DT46 | Decapsulate and look up the inner packet in a VRF table (L3VPN) |
| End.DX2 | Decapsulate and send the inner Ethernet frame out an interface (L2VPN) |
| H.Encaps | Head end: wrap the packet in an outer IPv6 header with an SRH |

Because a SID can mean "deliver to VPN 42" or "send through this firewall", SRv6 unifies the underlay (traffic engineering), overlay (VPN), and service chaining in one IPv6-native mechanism with no MPLS in the core, which has made it attractive for 5G transport. Its main cost was header size, since each full SID takes 16 bytes. **Compressed SIDs** (RFC 9800, June 2025) pack several short micro-SIDs into one 128-bit container.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 232" role="img" aria-label="Encapsulation overhead to scale: VXLAN 50 bytes, SR-MPLS with five labels 20 bytes, SRv6 with five full SIDs 112 bytes, SRv6 with five micro-SIDs 40 bytes">
<defs><marker id="pn-e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="th" x="10" y="34">VXLAN</text>
<text class="t2" x="10" y="50">tenant overlay, IPv4</text>
<rect class="box" x="170" y="20" width="56" height="30"/>
<text class="t2" x="198" y="40" text-anchor="middle">Ethernet</text>
<rect class="w1" x="226" y="20" width="80" height="30"/>
<text class="t2" x="266" y="40" text-anchor="middle">IPv4</text>
<rect class="w3" x="306" y="20" width="32" height="30"/>
<text class="t2" x="322" y="40" text-anchor="middle">UDP</text>
<rect class="w4" x="338" y="20" width="32" height="30"/>
<text class="t2" x="354" y="40" text-anchor="middle">VNI</text>
<text x="378" y="40">50 bytes</text>
<text class="th" x="10" y="88">SR-MPLS</text>
<text class="t2" x="10" y="104">5 labels</text>
<rect class="w2" x="170" y="74" width="16" height="30"/>
<rect class="w2" x="186" y="74" width="16" height="30"/>
<rect class="w2" x="202" y="74" width="16" height="30"/>
<rect class="w2" x="218" y="74" width="16" height="30"/>
<rect class="w2" x="234" y="74" width="16" height="30"/>
<text x="258" y="94">20 bytes</text>
<text class="th" x="10" y="142">SRv6</text>
<text class="t2" x="10" y="158">5 full SIDs, reduced</text>
<rect class="w1" x="170" y="128" width="160" height="30"/>
<text class="t2" x="250" y="148" text-anchor="middle">IPv6 (SID 1 as destination)</text>
<rect class="w3" x="330" y="128" width="32" height="30"/>
<text class="t2" x="346" y="148" text-anchor="middle">SRH</text>
<rect class="w2" x="362" y="128" width="64" height="30"/>
<text class="t2" x="394" y="148" text-anchor="middle">SID</text>
<rect class="w2" x="426" y="128" width="64" height="30"/>
<text class="t2" x="458" y="148" text-anchor="middle">SID</text>
<rect class="w2" x="490" y="128" width="64" height="30"/>
<text class="t2" x="522" y="148" text-anchor="middle">SID</text>
<rect class="w2" x="554" y="128" width="64" height="30"/>
<text class="t2" x="586" y="148" text-anchor="middle">SID</text>
<text x="626" y="148">112 bytes</text>
<text class="th" x="10" y="196">SRv6, compressed</text>
<text class="t2" x="10" y="212">5 micro-SIDs</text>
<rect class="w1" x="170" y="182" width="160" height="30"/>
<text class="t2" x="250" y="202" text-anchor="middle">IPv6, all 5 in destination</text>
<text x="338" y="202">40 bytes</text>
</svg>
<figcaption>Bytes added in front of the tenant packet, to scale. SRv6 rows use reduced encapsulation, which carries the first SID in the destination address and only the rest in the routing header. With a 32-bit block and 16-bit micro-SIDs, up to six fit in the address itself and the routing header disappears.</figcaption>
</figure>

### Overlays: VXLAN, Geneve, and EVPN

Data-centre and cloud networks carry tenant layer-2 and layer-3 networks over a routed IP fabric using encapsulation:

- **VXLAN** (RFC 7348) wraps Ethernet frames in UDP (port 4789) with a 24-bit network identifier, allowing about 16 million segments instead of 4,094 VLANs.
- **Geneve** (RFC 8926) generalizes this with extensible option fields and is used by several cloud and virtual-switch implementations.
- **BGP EVPN** is the control plane: instead of flooding to learn MAC addresses, tunnel endpoints advertise MAC and IP bindings through BGP, enabling distributed gateways and multi-homing.

## The IPv6 Transition

SRv6 and much modern infrastructure assume IPv6, yet the internet still runs both protocols. Google's measurement of its users touched 50% IPv6 for the first time on 28 March 2026 and has hovered just below since (48.7% in mid-June), while APNIC's differently weighted measurement put worldwide capability at 42%. France and India are above 70%; many enterprise networks remain IPv4-only. Transition mechanisms fall into three families:

| Family | Mechanism | How it works | Status |
|---|---|---|---|
| Dual stack | Hosts run both protocols | Clients race IPv6 and IPv4 connections and prefer IPv6 (Happy Eyeballs, RFC 8305) | The default for most networks; does not relieve IPv4 address scarcity |
| Tunnelling | 6in4, GRE | IPv6 carried inside IPv4 across legacy segments | Still used for manual tunnels |
| | 6to4, Teredo | Automatic tunnels derived from IPv4 addresses | Obsolete; 6to4 anycast deprecated (RFC 7526), Teredo disabled by default |
| | DS-Lite (RFC 6333) | IPv4 carried over an IPv6-only access network to a provider NAT | Used by some broadband ISPs |
| Translation | NAT64 + DNS64 (RFC 6146, 6147) | IPv6-only clients reach IPv4-only servers through a stateful translator | Standard on IPv6-only mobile networks |
| | 464XLAT (RFC 6877) | Client-side stateless translator plus provider NAT64, so IPv4-only applications work on IPv6-only networks | Deployed by major mobile carriers; built into Android |
| | MAP-E / MAP-T | Stateless sharing of IPv4 addresses across subscribers | Used by some ISPs |

NAT64 with DNS64 is the core of IPv6-only access:

```mermaid
sequenceDiagram
    participant C as IPv6-only client
    participant D as DNS64 resolver
    participant N as NAT64 gateway
    participant S as IPv4-only server 192.0.2.33
    C->>D: AAAA? legacy.example
    Note over D: No AAAA record exists, only A 192.0.2.33
    D-->>C: AAAA 64:ff9b::c000:221 (synthesized)
    C->>N: IPv6 packet to 64:ff9b::c000:221
    N->>S: IPv4 packet from pool address to 192.0.2.33
    S-->>N: IPv4 reply
    N-->>C: IPv6 reply
```

The trend is toward **IPv6-only** networks with translation at the edge. The **IPv6-mostly** pattern lets dual-stack-capable clients signal (via DHCPv4 option 108, RFC 8925) that they can operate without IPv4, so the network assigns IPv4 addresses only to devices that still need them.

The IPv6 header also suits programmable forwarding: a fixed 40-byte base header, no router fragmentation (sources rely on path-MTU discovery), no header checksum, and a chain of **extension headers**. SRv6 uses exactly that extension-header mechanism to carry its segment list.

## See also

- [Kernel Networking & eBPF](../../linux/networking-and-ebpf.html): the host data plane in detail.
- [Routing & Switching](routing.html): the distributed control plane that SDN complements.
- [Cloud Networking](cloud-networking.html): virtual networks built on these overlays.
- [Modern Architecture](modern-architecture.html): AI-cluster fabrics, traffic models and research directions.
- [Wireless & Mobile](wireless-and-mobile.html#the-5g-core-5gc-and-service-based-architecture): the 5G core as network functions.
