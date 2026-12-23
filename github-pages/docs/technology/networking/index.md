---
layout: docs
title: Networking
permalink: /docs/technology/networking/
description: "How data crosses a network, from the bits of an address to TCP, BGP, queues, cloud networks and radio links."
---

Networks look complicated because many small mechanisms run at once. This section takes them one at a time: how hosts are addressed, how packets find a path, how the ends agree on a sending rate, and what goes wrong at each step. A useful first question for any network feature or fault is *which devices, and which layer, are involved?* The figure below answers it for a single web request.

<figure class="fig fig--wide">
<svg viewBox="0 0 728 250" role="img" aria-label="Seven devices between a laptop and a web server, each drawn with the protocol layers it processes. HTTP, TLS and TCP exist only at the two ends, IP at every router, and the link layer at every device.">
  <defs><marker id="np-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="52" y="22" text-anchor="middle">Laptop</text>
  <text class="t2" x="52" y="40" text-anchor="middle">host</text>
  <rect class="w1" x="10" y="198" width="84" height="30" rx="3"/>
  <text x="52" y="218" text-anchor="middle">Link</text>
  <rect class="w2" x="10" y="164" width="84" height="30" rx="3"/>
  <text x="52" y="184" text-anchor="middle">IP</text>
  <rect class="w3" x="10" y="130" width="84" height="30" rx="3"/>
  <text x="52" y="150" text-anchor="middle">TCP</text>
  <rect class="w4" x="10" y="96" width="84" height="30" rx="3"/>
  <text x="52" y="116" text-anchor="middle">TLS</text>
  <rect class="w4" x="10" y="62" width="84" height="30" rx="3"/>
  <text x="52" y="82" text-anchor="middle">HTTP</text>
  <text class="th" x="156" y="22" text-anchor="middle">Wi-Fi AP</text>
  <rect class="w1" x="114" y="198" width="84" height="30" rx="3"/>
  <text x="156" y="218" text-anchor="middle">Link</text>
  <text class="th" x="260" y="22" text-anchor="middle">Home router</text>
  <text class="t2" x="260" y="40" text-anchor="middle">NAT</text>
  <rect class="w1" x="218" y="198" width="84" height="30" rx="3"/>
  <text x="260" y="218" text-anchor="middle">Link</text>
  <rect class="w2" x="218" y="164" width="84" height="30" rx="3"/>
  <text x="260" y="184" text-anchor="middle">IP</text>
  <text class="th" x="364" y="22" text-anchor="middle">ISP router</text>
  <text class="t2" x="364" y="40" text-anchor="middle">OSPF / IS-IS</text>
  <rect class="w1" x="322" y="198" width="84" height="30" rx="3"/>
  <text x="364" y="218" text-anchor="middle">Link</text>
  <rect class="w2" x="322" y="164" width="84" height="30" rx="3"/>
  <text x="364" y="184" text-anchor="middle">IP</text>
  <text class="th" x="468" y="22" text-anchor="middle">Border router</text>
  <text class="t2" x="468" y="40" text-anchor="middle">BGP</text>
  <rect class="w1" x="426" y="198" width="84" height="30" rx="3"/>
  <text x="468" y="218" text-anchor="middle">Link</text>
  <rect class="w2" x="426" y="164" width="84" height="30" rx="3"/>
  <text x="468" y="184" text-anchor="middle">IP</text>
  <text class="th" x="572" y="22" text-anchor="middle">Switch</text>
  <rect class="w1" x="530" y="198" width="84" height="30" rx="3"/>
  <text x="572" y="218" text-anchor="middle">Link</text>
  <text class="th" x="676" y="22" text-anchor="middle">Web server</text>
  <text class="t2" x="676" y="40" text-anchor="middle">host</text>
  <rect class="w1" x="634" y="198" width="84" height="30" rx="3"/>
  <text x="676" y="218" text-anchor="middle">Link</text>
  <rect class="w2" x="634" y="164" width="84" height="30" rx="3"/>
  <text x="676" y="184" text-anchor="middle">IP</text>
  <rect class="w3" x="634" y="130" width="84" height="30" rx="3"/>
  <text x="676" y="150" text-anchor="middle">TCP</text>
  <rect class="w4" x="634" y="96" width="84" height="30" rx="3"/>
  <text x="676" y="116" text-anchor="middle">TLS</text>
  <rect class="w4" x="634" y="62" width="84" height="30" rx="3"/>
  <text x="676" y="82" text-anchor="middle">HTTP</text>
  <path class="edge" d="M98 77H630" marker-end="url(#np-a)"/>
  <path class="edge" d="M98 111H630" marker-end="url(#np-a)"/>
  <path class="edge" d="M98 145H630" marker-end="url(#np-a)"/>
  <text class="t2" x="364" y="72" text-anchor="middle">request and response</text>
  <text class="t2" x="364" y="106" text-anchor="middle">encryption and server identity</text>
  <text class="t2" x="364" y="140" text-anchor="middle">reliable, ordered bytes; congestion control</text>
  <path class="edge" d="M96 179H216" marker-end="url(#np-a)"/>
  <path class="edge" d="M304 179H320" marker-end="url(#np-a)"/>
  <path class="edge" d="M408 179H424" marker-end="url(#np-a)"/>
  <path class="edge" d="M512 179H632" marker-end="url(#np-a)"/>
  <path class="edge" d="M96 213H112" marker-end="url(#np-a)"/>
  <path class="edge" d="M200 213H216" marker-end="url(#np-a)"/>
  <path class="edge" d="M304 213H320" marker-end="url(#np-a)"/>
  <path class="edge" d="M408 213H424" marker-end="url(#np-a)"/>
  <path class="edge" d="M512 213H528" marker-end="url(#np-a)"/>
  <path class="edge" d="M616 213H632" marker-end="url(#np-a)"/>
  <text class="t2" x="104" y="246" text-anchor="middle">Wi-Fi</text>
  <text class="t2" x="208" y="246" text-anchor="middle">Ethernet</text>
  <text class="t2" x="312" y="246" text-anchor="middle">fibre</text>
  <text class="t2" x="416" y="246" text-anchor="middle">fibre</text>
  <text class="t2" x="520" y="246" text-anchor="middle">Ethernet</text>
  <text class="t2" x="624" y="246" text-anchor="middle">Ethernet</text>
</svg>
<figcaption>One request, seen as layers. HTTP, TLS and TCP run only in the two end hosts. Routers read as far as IP, switches and access points only the link header. (A home router with NAT cheats: it also rewrites TCP ports.)</figcaption>
</figure>

## Anatomy of a web request

Suppose a browser fetches a small page from a server 80 ms of round-trip time away, over HTTP/2, with nothing cached. The packets make the trip several times before any content arrives:

| Step | What happens | Time | Explained in |
|---|---|---|---|
| Join the network | Radio association, then an address and default gateway from DHCP or SLAAC | Already done | [Wireless & Mobile](wireless-and-mobile.html), [Layers & Addressing](fundamentals.html) |
| Look up the name | DNS query to a nearby resolver, which has the answer cached | about 10 ms | [DNS](transport-and-protocols.html#dns) |
| Open a connection | TCP three-way handshake | 80 ms | [TCP](transport-and-protocols.html#tcp-reliable-byte-streams) |
| Authenticate and encrypt | TLS 1.3 handshake | 80 ms | [Cryptography](../cybersecurity/cryptography.html#tls-in-practice) |
| Request and first byte | HTTP `GET`, plus server time | 80 ms + server | [HTTP](transport-and-protocols.html#http) |
| **Total** | | **about 250 ms + server** | |

Every packet in that exchange is forwarded independently, by longest-prefix match on its destination ([Routing & Switching](routing.html)), and may wait in a queue at any hop ([Performance, QoS & Security](performance-and-security.html)).

Notice what is missing: bandwidth. For a small page, a faster access link changes almost nothing, because the time is spent on round trips. The remedies are fewer of them (QUIC combines the TCP and TLS handshakes and saves 80 ms here; connection reuse saves both) or shorter ones (a [CDN](cloud-networking.html) edge 10 ms away cuts the three trips from 240 ms to 30 ms).

## Pages in this section

| Page | Read it to |
|------|-------|
| [Layers & Addressing](fundamentals.html) | Read packet headers and plan an address space; includes a subnet calculator |
| [Routing & Switching](routing.html) | Follow a packet across routers, OSPF areas, BGP policy, NAT and VLANs |
| [Transport & Protocols](transport-and-protocols.html) | Understand TCP, QUIC, HTTP, DNS, DHCP and SSH, and watch congestion control algorithms compete |
| [Performance, QoS & Security](performance-and-security.html) | Predict queueing delay, fix bufferbloat, filter traffic and troubleshoot a slow path |
| [Cloud Networking](cloud-networking.html) | Design VPCs, subnets, load balancing and egress |
| [Wireless & Mobile](wireless-and-mobile.html) | See how Wi-Fi and cellular share a radio channel |
| [Programmable Networks](programmable-networks.html) | Work with SDN, P4, eBPF/XDP, MPLS and segment routing |
| [Modern Architecture](modern-architecture.html) | Explore realistic traffic models, AI-cluster fabrics and research directions |

Start with Layers & Addressing. Routing and Transport can follow in either order, and Performance builds on both. The last four are independent of one another.

## Core ideas

- **Layering separates concerns.** Each layer depends only on the service of the one below. The same browser works over Wi-Fi, fibre or 5G, and QUIC could be deployed over an unchanged IP network.
- **IP forwards, the ends deliver.** IP moves packets hop by hop with no guarantees. TCP, QUIC or the application decides what to do about loss, order and duplication.
- **Performance is a queueing problem.** Distance sets a floor on latency. Above it, delay and loss come mostly from queues at the busiest link, and [grow without bound](performance-and-security.html#queueing-models) as that link fills.
- **Routing optimizes inside a network and negotiates between them.** OSPF and IS-IS compute shortest paths within one organization. BGP picks paths that satisfy commercial policy among some 80,000 of them.
- **Control and forwarding are separate.** Deciding where packets go and moving them are different jobs at different speeds. That split makes [programmable networks](programmable-networks.html) possible.

## See also

- [Kernel Networking & eBPF](../../linux/networking-and-ebpf.html): what happens to a packet inside a Linux host.
- [Docker Networking](../docker/docker-networking.html) and [Kubernetes Networking](../kubernetes/fundamentals-networking.html): the same primitives, assembled for containers.
- [AWS Networking](../aws/networking.html): VPCs and connectivity in one provider.
- [Attacks & Network Defense](../cybersecurity/attacks-and-defense.html): how these protocols are abused.
