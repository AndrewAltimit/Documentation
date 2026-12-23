---
layout: docs
title: "Networking: Layers & Addressing"
description: "How packets are wrapped, layer by layer, and how IPv4, IPv6 and CIDR prefixes divide address space."
permalink: /docs/technology/networking/fundamentals.html
---

Networks are built as a stack of layers, each solving one problem and hiding its details from the layer above. After this page you should be able to read a packet capture from the Ethernet header inwards, say which address changes at which hop, and divide an address block into subnets without a calculator (there is one [below](#subnetting-and-cidr) to check yourself against).

## Layered Models

A layered model is a division of labour. Each layer offers a service to the one above ("deliver these bytes to that host") and relies on the one below, so a layer can be replaced without disturbing the rest. That is why the same browser works over Wi-Fi, Ethernet, or 5G, and why QUIC could replace TCP for HTTP/3 without any change to IP.

### The OSI Model

The seven-layer **Open Systems Interconnection** model (ISO 7498, 1984; now ISO/IEC 7498-1:1994) is a *vocabulary* more than a blueprint. The protocols it was designed for largely lost to TCP/IP, but its layer numbers stuck: "an L7 load balancer", "an L2 switch" and "an L3 VPN" all refer to it.

| # | Layer | Responsibility | Unit of data (PDU) | Examples |
|---|-------|----------------|--------------------|----------|
| 7 | Application | Network services used by programs | Message | HTTP, DNS, SMTP, SSH |
| 6 | Presentation | Data representation, encoding, encryption | Message | TLS (loosely), UTF-8, ASN.1 |
| 5 | Session | Opening, managing, and closing dialogues | Message | NetBIOS sessions, RPC (loosely) |
| 4 | Transport | End-to-end delivery between *processes*; ports, reliability, flow control | Segment (TCP) / datagram (UDP) | TCP, UDP, QUIC |
| 3 | Network | Delivery between *hosts* across networks; addressing and routing | Packet | IPv4, IPv6, ICMP |
| 2 | Data link | Delivery between neighbours on one link; framing, error detection | Frame | Ethernet, Wi-Fi (802.11), PPP |
| 1 | Physical | Bits as signals on a medium | Bit / symbol | Copper, fibre, radio |

Layers 5 and 6 have no clean counterpart in the internet stack. TLS, for example, performs presentation-layer work (encryption) but runs as a library inside the application on top of TCP; QUIC folds transport, encryption, and session management into one protocol. Treat the OSI numbering as a map, not a rule that every protocol fits exactly one box.

### The TCP/IP Model

The internet runs on the four-layer **TCP/IP** (or Internet) model defined in RFC 1122. It merges OSI layers 5–7 into a single application layer and layers 1–2 into a link layer.

| TCP/IP layer | OSI equivalent | Adds | Example protocols | Addressing |
|--------------|----------------|------|-------------------|------------|
| Application | 5–7 | Application data and semantics | HTTP, DNS, TLS, SSH | URLs, hostnames |
| Transport | 4 | Ports, reliability, congestion control | TCP, UDP, QUIC | Port numbers |
| Internet | 3 | Global addressing and routing | IPv4, IPv6, ICMP | IP addresses |
| Link | 1–2 | Framing and delivery on one link | Ethernet, 802.11, cellular | MAC addresses |

The design principle at the centre is the **end-to-end argument**: keep the network core (IP) simple and stateless, and put reliability, ordering, and security in the end hosts. IP promises only *best-effort* delivery; packets may be lost, duplicated, or reordered, and TCP or QUIC on the hosts repairs that.

### Encapsulation

On the way down the sending stack, each layer treats everything it receives from above as opaque payload and prepends its own header (Ethernet also appends a trailer, the frame check sequence). The receiver strips the headers in reverse order, each layer reading only its own.

<figure class="fig fig--wide">
<svg viewBox="0 0 740 346" role="img" aria-label="Application data gains a TCP header, then an IP header, then an Ethernet header and trailer. Bars drawn to scale show that headers cost six percent of a full-size packet and nearly all of a one-byte one.">
  <rect class="w4" x="254" y="18" width="356" height="32"/>
  <text x="432" y="39" text-anchor="middle">application data</text>
  <text class="t2" x="620" y="39">data</text>
  <rect class="w3" x="176" y="62" width="78" height="32"/>
  <text x="215" y="83" text-anchor="middle">TCP</text>
  <rect class="w4" x="254" y="62" width="356" height="32"/>
  <text x="432" y="83" text-anchor="middle">application data</text>
  <text class="t2" x="620" y="83">segment</text>
  <rect class="w2" x="98" y="106" width="78" height="32"/>
  <text x="137" y="127" text-anchor="middle">IP</text>
  <rect class="w3" x="176" y="106" width="78" height="32"/>
  <text x="215" y="127" text-anchor="middle">TCP</text>
  <rect class="w4" x="254" y="106" width="356" height="32"/>
  <text x="432" y="127" text-anchor="middle">application data</text>
  <text class="t2" x="620" y="127">packet</text>
  <rect class="w1" x="20" y="150" width="78" height="32"/>
  <text x="59" y="171" text-anchor="middle">Ethernet</text>
  <rect class="w2" x="98" y="150" width="78" height="32"/>
  <text x="137" y="171" text-anchor="middle">IP</text>
  <rect class="w3" x="176" y="150" width="78" height="32"/>
  <text x="215" y="171" text-anchor="middle">TCP</text>
  <rect class="w4" x="254" y="150" width="356" height="32"/>
  <text x="432" y="171" text-anchor="middle">application data</text>
  <rect class="w1" x="610" y="150" width="56" height="32"/>
  <text x="638" y="171" text-anchor="middle">FCS</text>
  <text class="t2" x="676" y="171">frame</text>
  <text class="th" x="20" y="232">Full-size packet, to scale: 1,538 byte times for 1,448 bytes of data (94%)</text>
  <rect class="box" x="20" y="241" width="3.6" height="24"/>
  <rect class="w1" x="23.6" y="241" width="6.4" height="24"/>
  <rect class="w2" x="30" y="241" width="9.1" height="24"/>
  <rect class="w3" x="39.1" y="241" width="14.6" height="24"/>
  <rect class="w4" x="53.7" y="241" width="659" height="24"/>
  <rect class="w1" x="712.7" y="241" width="1.8" height="24"/>
  <rect class="box" x="714.5" y="241" width="5.5" height="24"/>
  <text class="th" x="20" y="300">One keystroke of data, same scale: 90 byte times for 1 byte (1%)</text>
  <rect class="box" x="20" y="309" width="3.6" height="24"/>
  <rect class="w1" x="23.6" y="309" width="6.4" height="24"/>
  <rect class="w2" x="30" y="309" width="9.1" height="24"/>
  <rect class="w3" x="39.1" y="309" width="14.6" height="24"/>
  <rect class="f4" x="53.7" y="309" width="0.5" height="24"/>
  <rect class="w1" x="54.1" y="309" width="1.8" height="24"/>
  <rect class="box" x="56" y="309" width="5.5" height="24"/>
  <text class="t2" x="73.4" y="325">preamble 8, Ethernet 14, IP 20, TCP 32, data 1, FCS 4, inter-frame gap 12</text>
</svg>
<figcaption>Top: each layer wraps what it was given. Bottom: what that costs on the wire, including the preamble and mandatory gap between frames. This is why a well-tuned gigabit link delivers about 941 Mbit/s of TCP payload, and why many tiny packets are expensive.</figcaption>
</figure>

Typical header sizes on an Ethernet link:

| Header | Size | Notes |
|--------|------|-------|
| Ethernet II | 14 B header + 4 B FCS trailer | An 802.1Q VLAN tag adds 4 B |
| IPv4 | 20 B minimum | Up to 60 B with options |
| IPv6 | 40 B fixed | Options move to extension headers |
| TCP | 20 B minimum | Commonly 32 B with timestamps |
| UDP | 8 B | Ports, length, checksum |

The **maximum transmission unit (MTU)** is the largest IP packet a link carries; standard Ethernet is 1500 bytes, so a TCP segment over IPv4 carries at most 1460 bytes of data (1500 − 20 − 20). Tunnels add their own headers and shrink what is left: WireGuard costs 60 bytes over IPv4 and 80 over IPv6, so it defaults to an MTU of 1420.

IPv4 routers may fragment oversized packets, although most senders forbid it by setting the Don't Fragment flag. IPv6 routers never fragment. In both cases the router drops the packet and returns an ICMP "too big" message, and the sender lowers its packet size (**Path MTU Discovery**). If a firewall discards those messages, small exchanges work and large ones hang: the handshake completes, then the first full-size packet vanishes silently.

## Layer 2: Links and MAC Addresses

The link layer moves frames between devices that share a link: one Ethernet segment, one VLAN, or one Wi-Fi network.

- A **MAC address** is a 48-bit identifier written as six hex octets, e.g. `00:1b:44:11:3a:b7`. The first three octets are traditionally the vendor's Organizationally Unique Identifier. Modern phones and laptops use **randomised MAC addresses** per network for privacy (the "locally administered" bit is set), so a MAC is no longer a stable device identity.
- A **switch** learns which MAC addresses live behind which port by reading source addresses, then forwards each frame only to the port where its destination lives. Frames to unknown destinations, and broadcasts to `ff:ff:ff:ff:ff:ff`, are flooded to every port in the VLAN. The set of hosts a broadcast reaches is the **broadcast domain**; VLANs split one switch into several ([Routing & Switching](routing.html#switching-and-vlans)).
- **Address resolution** joins layers 2 and 3. Before sending an IPv4 packet to a neighbour, a host broadcasts an **ARP** request ("who has 10.0.1.7?") and caches the reply. IPv6 replaces ARP with **Neighbor Discovery (NDP)**, which uses ICMPv6 and multicast instead of broadcast.

MAC addresses never cross a router. At every IP hop the frame is rebuilt with new source and destination MACs, while the IP addresses inside stay the same. Follow one packet from a laptop to a server through two routers, R1 and R2, with no NAT involved:

| Link | Source MAC | Destination MAC | Source IP | Destination IP | TTL |
|---|---|---|---|---|---|
| Laptop to R1 | Laptop | R1, LAN side | 198.51.100.20 | 203.0.113.10 | 64 |
| R1 to R2 | R1, WAN side | R2, near side | 198.51.100.20 | 203.0.113.10 | 63 |
| R2 to server | R2, far side | Server | 198.51.100.20 | 203.0.113.10 | 62 |

The IP pair names the ends of the journey, the MAC pair names the ends of the current link, and the TTL counts hops so that a packet caught in a routing loop eventually dies. `traceroute` exploits that last field: it sends packets with TTL 1, 2, 3 and so on, and notes which router reports each one expired.

## Layer 3: IP Addressing

An IP address identifies an interface and, through its prefix, the network the interface belongs to. Routers forward on the prefix alone; only the last router needs to know about the individual host.

### IPv4

<figure class="fig fig--wide">
<svg viewBox="0 0 740 210" role="img" aria-label="IPv4 header laid out in rows of 32 bits: version, header length, DSCP, ECN, total length, identification, flags, fragment offset, time to live, protocol, checksum, source and destination address.">
  <text class="t2" x="36.8" y="16" text-anchor="middle">0</text>
  <text class="t2" x="208.8" y="16" text-anchor="middle">8</text>
  <text class="t2" x="380.8" y="16" text-anchor="middle">16</text>
  <text class="t2" x="552.8" y="16" text-anchor="middle">24</text>
  <text class="t2" x="703.3" y="16" text-anchor="middle">31</text>
  <rect class="box" x="26" y="26" width="86" height="34"/>
  <text x="69" y="48" text-anchor="middle">Version</text>
  <rect class="box" x="112" y="26" width="86" height="34"/>
  <text x="155" y="48" text-anchor="middle">IHL</text>
  <rect class="w3" x="198" y="26" width="129" height="34"/>
  <text x="262.5" y="48" text-anchor="middle">DSCP</text>
  <rect class="w3" x="327" y="26" width="43" height="34"/>
  <text x="348.5" y="48" text-anchor="middle">ECN</text>
  <rect class="box" x="370" y="26" width="344" height="34"/>
  <text x="542" y="48" text-anchor="middle">Total length</text>
  <rect class="box" x="26" y="60" width="344" height="34"/>
  <text x="198" y="82" text-anchor="middle">Identification</text>
  <rect class="box" x="370" y="60" width="64.5" height="34"/>
  <text x="402.3" y="82" text-anchor="middle">Flags</text>
  <rect class="box" x="434.5" y="60" width="279.5" height="34"/>
  <text x="574.3" y="82" text-anchor="middle">Fragment offset</text>
  <rect class="w4" x="26" y="94" width="172" height="34"/>
  <text x="112" y="116" text-anchor="middle">TTL</text>
  <rect class="w4" x="198" y="94" width="172" height="34"/>
  <text x="284" y="116" text-anchor="middle">Protocol</text>
  <rect class="box" x="370" y="94" width="344" height="34"/>
  <text x="542" y="116" text-anchor="middle">Header checksum</text>
  <rect class="w1" x="26" y="128" width="688" height="34"/>
  <text x="370" y="150" text-anchor="middle">Source address</text>
  <rect class="w1" x="26" y="162" width="688" height="34"/>
  <text x="370" y="184" text-anchor="middle">Destination address</text>
</svg>
<figcaption>The 20-byte IPv4 header, 32 bits per row. Routers match on the destination, decrement the TTL (and so must update the checksum) and may use the DSCP and ECN bits to queue or mark the packet. Protocol 6 is TCP, 17 UDP, 1 ICMP.</figcaption>
</figure>

IPv4 addresses are 32 bits, written as four decimal octets (`192.0.2.10`), for about 4.3 billion addresses. IANA handed its last blocks to the regional registries in 2011, and the registries now issue only small final allocations or run waiting lists. IPv4 survives on address reuse: private ranges behind **NAT**, carrier-grade NAT (CGNAT) at ISPs, and a secondary market where addresses are bought and sold. Cloud providers now bill for public IPv4 addresses directly (see [Cloud Networking](cloud-networking.html#egress-control-and-cost)).

#### Classful Addressing (Historical)

Until 1993, the leading bits of an address fixed its network size: Class A (`0.0.0.0/8` to `127.0.0.0/8`, 16.7 million hosts each), Class B (`128.0.0.0/16` to `191.255.0.0/16`, 65,534 hosts), Class C (`192.0.0.0/24` to `223.255.255.0/24`, 254 hosts). An organization with 300 hosts had to take either two Class Cs or a Class B that was 99.5% empty. The first swelled routing tables and the second wasted addresses, so **CIDR** (RFC 1519, now RFC 4632) replaced classes with arbitrary-length prefixes. "Class C" is still heard as slang for a /24, but no protocol uses classes any more. Class D (`224.0.0.0/4`) survives as the multicast range.

#### Special-Purpose IPv4 Ranges

| Block | Purpose | Defined in |
|-------|---------|------------|
| `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16` | Private addressing; not routed on the internet | RFC 1918 |
| `100.64.0.0/10` | Shared address space for carrier-grade NAT | RFC 6598 |
| `127.0.0.0/8` | Loopback (`127.0.0.1` is "this host") | RFC 1122 |
| `169.254.0.0/16` | Link-local; self-assigned when DHCP fails. Clouds serve instance metadata at `169.254.169.254` | RFC 3927 |
| `192.0.2.0/24`, `198.51.100.0/24`, `203.0.113.0/24` | Documentation and examples only | RFC 5737 |
| `224.0.0.0/4` | Multicast | RFC 5771 |
| `0.0.0.0/8` | "This network"; `0.0.0.0/0` as a route means *default* | RFC 1122 |
| `255.255.255.255/32` | Limited broadcast | RFC 919 |

### IPv6

IPv6 uses 128-bit addresses written as eight groups of four hex digits. Leading zeros in a group may be dropped, and one run of all-zero groups may be replaced by `::`:

```
2001:0db8:0000:0000:0000:ff00:0042:8329
2001:db8::ff00:42:8329            (compressed form, RFC 5952)
```

Scarcity is not a design constraint. The standard subnet size is a **/64**, which leaves 64 bits for the interface identifier, and a typical site receives a /48 (65,536 subnets) or an ISP customer a /56. A global unicast address therefore reads as a routing hierarchy:

<figure class="fig fig--wide">
<svg viewBox="0 0 740 166" role="img" aria-label="A 128-bit IPv6 address divided into a 48-bit global routing prefix, a 16-bit subnet number and a 64-bit interface identifier.">
  <rect class="w1" x="30" y="48" width="255" height="44"/>
  <text class="th" x="157.5" y="75" text-anchor="middle">Global routing prefix</text>
  <text class="t2" x="157.5" y="112" text-anchor="middle">48 bits: the site</text>
  <rect class="w2" x="285" y="48" width="85" height="44"/>
  <text class="th" x="327.5" y="75" text-anchor="middle">Subnet</text>
  <text class="t2" x="327.5" y="112" text-anchor="middle">16 bits</text>
  <rect class="w3" x="370" y="48" width="340" height="44"/>
  <text class="th" x="540" y="75" text-anchor="middle">Interface identifier</text>
  <text class="t2" x="540" y="112" text-anchor="middle">64 bits: the host (SLAAC, DHCPv6 or manual)</text>
  <text class="tm" x="72.5" y="34" text-anchor="middle">2001</text>
  <text class="tm" x="157.5" y="34" text-anchor="middle">0db8</text>
  <text class="tm" x="242.5" y="34" text-anchor="middle">85a3</text>
  <text class="tm" x="327.5" y="34" text-anchor="middle">0012</text>
  <text class="tm" x="412.5" y="34" text-anchor="middle">8c1f</text>
  <text class="tm" x="497.5" y="34" text-anchor="middle">2ae4</text>
  <text class="tm" x="582.5" y="34" text-anchor="middle">70d2</text>
  <text class="tm" x="667.5" y="34" text-anchor="middle">9b36</text>
  <path class="edge" d="M30 128V136H369V128"/>
  <text class="t2" x="200" y="154" text-anchor="middle">/64: the subnet prefix a router advertises</text>
</svg>
<figcaption>A global unicast address, to scale. Each hexadecimal group is 16 bits, so in a site with a /48 the fourth group is simply the subnet number.</figcaption>
</figure>

| Prefix | Type | Notes |
|--------|------|-------|
| `2000::/3` | Global unicast | Publicly routable addresses |
| `fc00::/7` (in practice `fd00::/8`) | Unique local (ULA) | Private addressing, the analogue of RFC 1918 |
| `fe80::/10` | Link-local | Present on every IPv6 interface; used by NDP and routing protocols |
| `ff00::/8` | Multicast | Replaces broadcast entirely |
| `::1/128` | Loopback | |
| `::/128` | Unspecified | Source address before one is assigned |
| `64:ff9b::/96` | NAT64 well-known prefix | Embeds IPv4 addresses for IPv6-only clients |
| `2001:db8::/32` | Documentation | |

Other differences from IPv4 that matter in practice:

- **No broadcast.** Functions that used broadcast (ARP, DHCP discovery) use multicast to specific groups instead.
- **Stateless address autoconfiguration (SLAAC).** Routers advertise the /64 prefix; hosts form their own addresses, usually with randomised interface identifiers (RFC 8981) rather than the older MAC-derived EUI-64. DHCPv6 is optional. Android does not take individual addresses from it, so a network that offers only stateful DHCPv6 excludes those devices. In 2025 Android added support for requesting a whole *prefix* over DHCPv6 instead (RFC 9762), which suits large networks where tracking many addresses per device is costly.
- **Several addresses per interface** are normal: a link-local, one or more global addresses, and temporary privacy addresses.
- **No NAT by default.** Every host can have a globally unique address; inbound access is controlled by stateful firewalls rather than by address translation.

#### Adoption and Transition

The share of Google's users arriving over IPv6 first passed 50% on 28 March 2026 and has hovered just below that line since. It is higher on weekends, when traffic shifts from offices to homes and phones, and varies widely by country: [Internet Society figures](https://pulse.internetsociety.org/en/blog/18-years-later-ipv6-reaches-majority/) at the time put France at 73%, India at 72% and Spain at 10%. Most networks therefore run **dual-stack** (both protocols side by side, with clients preferring IPv6 through *Happy Eyeballs*, RFC 8305). Mobile carriers and some large enterprises run **IPv6-only** networks and reach the remaining IPv4 internet through **NAT64/DNS64** (the DNS server synthesises IPv6 addresses inside `64:ff9b::/96`, and a gateway translates) or **464XLAT**, which also covers applications that hard-code IPv4 literals.

## Subnetting and CIDR

A **subnet** is a contiguous block of addresses that share a prefix. CIDR notation writes the prefix length after a slash: in `192.168.1.0/24`, the first 24 bits identify the network and the remaining 8 identify hosts. The equivalent **subnet mask** has the prefix bits set to 1, here `255.255.255.0`.

Subnetting limits broadcast domains, gives each segment its own security policy, and lets routers summarise many subnets as one route.

{% include lab.html id="subnet" title="Subnet calculator" caption="Click bits to flip them, or type an address. Move the prefix boundary and watch the block double or halve. Then split it: each extra subnet bit doubles the number of subnets and halves their size. Try a /26 of 192.168.1.130 and predict the network address first." %}

### Subnet Arithmetic

For an IPv4 prefix of length $p$, the block contains $2^{32-p}$ addresses. The first (all host bits 0) is the **network address** and the last (all host bits 1) is the **broadcast address**, so on an ordinary LAN

$$N_{\text{usable}} = 2^{32-p} - 2$$

Two exceptions: a **/31** has two usable addresses for point-to-point links, with no network or broadcast address (RFC 3021), and a **/32** identifies a single host (loopbacks, host routes). Cloud providers reserve more: AWS keeps five addresses in every subnet, Azure five, and Google Cloud four.

| Prefix | Mask | Addresses | Usable hosts (LAN) | Typical use |
|--------|------|-----------|--------------------|-------------|
| /8 | 255.0.0.0 | 16,777,216 | 16,777,214 | Whole private space `10.0.0.0/8` |
| /16 | 255.255.0.0 | 65,536 | 65,534 | A cloud VPC or a campus |
| /20 | 255.255.240.0 | 4,096 | 4,094 | A large cloud subnet or Kubernetes pod range |
| /24 | 255.255.255.0 | 256 | 254 | A typical LAN or cloud subnet |
| /27 | 255.255.255.224 | 32 | 30 | A small server segment |
| /30 | 255.255.255.252 | 4 | 2 | Legacy point-to-point link |
| /31 | 255.255.255.254 | 2 | 2 | Point-to-point link (RFC 3021) |
| /32 | 255.255.255.255 | 1 | 1 | Single host, loopback |

### Worked Example

Dissecting `10.0.37.200/20`:

1. A /20 leaves 12 host bits, so blocks are $2^{12} = 4096$ addresses, which step through the third octet in increments of 16.
2. The third octet, 37, falls in the block starting at 32 (32–47).
3. The third octet is therefore 32 in the network address and 47 in the last address; the fourth octet runs from 0 to 255.
4. Network address `10.0.32.0`; broadcast `10.0.47.255`; usable hosts `10.0.32.1`–`10.0.47.254` (4,094).

The same calculation in Python's standard library:

```python
import ipaddress

iface = ipaddress.ip_interface("10.0.37.200/20")
net = iface.network
print(net)                    # 10.0.32.0/20
print(net.netmask)            # 255.255.240.0
print(net.broadcast_address)  # 10.0.47.255
print(net.num_addresses - 2)  # 4094 usable on a LAN

# Carve the /20 into four /22s
print([str(s) for s in net.subnets(new_prefix=22)])
# ['10.0.32.0/22', '10.0.36.0/22', '10.0.40.0/22', '10.0.44.0/22']
```

### Variable-Length Subnet Masks

Subnets do not have to be the same size. **VLSM** allocates each segment only what it needs, largest first so that blocks stay aligned. Splitting `10.0.0.0/22` (1,024 addresses) for an office:

| Segment | Hosts needed | Allocation | Range |
|---------|--------------|------------|-------|
| Engineering | 400 | `10.0.0.0/23` | 10.0.0.0 – 10.0.1.255 |
| Guest Wi-Fi | 200 | `10.0.2.0/24` | 10.0.2.0 – 10.0.2.255 |
| Sales | 100 | `10.0.3.0/25` | 10.0.3.0 – 10.0.3.127 |
| Servers | 50 | `10.0.3.128/26` | 10.0.3.128 – 10.0.3.191 |
| Router links | 2 each | `10.0.3.192/31`, `10.0.3.194/31`, … | from 10.0.3.192 |

<figure class="fig fig--wide">
<svg viewBox="0 0 740 142" role="img" aria-label="A block of 1024 addresses divided to scale into a /23, a /24, a /25, a /26 and a remaining /26.">
  <rect class="w1" x="20" y="30" width="350" height="56"/>
  <text class="th" x="195" y="55" text-anchor="middle">Engineering</text>
  <text class="tm" x="195" y="74" text-anchor="middle">10.0.0.0/23</text>
  <rect class="w2" x="370" y="30" width="175" height="56"/>
  <text class="th" x="457.5" y="55" text-anchor="middle">Guest Wi-Fi</text>
  <text class="tm" x="457.5" y="74" text-anchor="middle">10.0.2.0/24</text>
  <rect class="w3" x="545" y="30" width="87.5" height="56"/>
  <text class="th" x="588.8" y="55" text-anchor="middle">Sales</text>
  <text class="t2" x="588.8" y="74" text-anchor="middle">10.0.3.0/25</text>
  <rect class="w4" x="632.5" y="30" width="43.8" height="56"/>
  <rect class="box" x="676.3" y="30" width="43.8" height="56"/>
  <path class="edge" d="M654.375 88V104H635.234375"/>
  <text class="t2" x="632.5" y="109" text-anchor="end">Servers 10.0.3.128/26</text>
  <path class="edge" d="M698.125 88V126H635.234375"/>
  <text class="t2" x="632.5" y="131" text-anchor="end">Router links and spare, from 10.0.3.192</text>
  <text class="t2" x="20" y="20">10.0.0.0</text>
  <text class="t2" x="370" y="20" text-anchor="middle">10.0.2.0</text>
  <text class="t2" x="545" y="20" text-anchor="middle">10.0.3.0</text>
  <text class="t2" x="720" y="20" text-anchor="end">10.0.3.255</text>
</svg>
<figcaption>The plan above, to scale. Every block starts at a multiple of its own size, which is what makes largest-first allocation work without gaps.</figcaption>
</figure>

The reverse operation, **route summarisation** (supernetting), advertises the whole plan upstream as the single route `10.0.0.0/22`. Plan address space so that it summarises cleanly, and so that it does not overlap with networks you may later need to connect to. Overlapping ranges are the most expensive mistake in [cloud network design](cloud-networking.html#choosing-an-address-range).

### How a Host Uses the Mask

The mask decides whether a packet is delivered directly or handed to a router. The host ANDs the destination address with its own mask and compares the result with its own network address:

```mermaid
flowchart TD
    P["Packet for destination D"] --> Q{"D AND mask<br/>= my network?"}
    Q -- yes --> L["On-link: resolve D's MAC<br/>(ARP / NDP), send frame to D"]
    Q -- no --> G["Off-link: resolve the default<br/>gateway's MAC, send frame to gateway"]
    G --> R["Router repeats the decision<br/>using longest-prefix match"]
```

In IPv6 the same decision uses the on-link prefixes learned from Router Advertisements. Routers extend the idea by choosing among many prefixes with **longest-prefix match**, covered in [Routing & Switching](routing.html).

## See also

- [Routing & Switching](routing.html): longest-prefix match, routing protocols, NAT and VLANs.
- [Transport & Protocols](transport-and-protocols.html): what TCP, UDP and QUIC add on top of IP.
- [Cloud Networking](cloud-networking.html): CIDR planning applied to VPCs and subnets.
- [Programmable Networks](programmable-networks.html#the-ipv6-transition): transition mechanisms in more depth.
