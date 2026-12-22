---
layout: docs
title: "Linux: Kernel Networking & eBPF"
description: "The path of a packet through the Linux kernel, where it can be filtered or lost, nftables and connection tracking, and eBPF as a safe way to program the kernel."
permalink: /docs/linux/networking-and-ebpf.html
---

Between the cable and `recv()`, a packet passes through half a dozen queues and hooks. Knowing the order answers most practical questions: why `tcpdump` shows a packet that never arrives, which counter reveals a drop, why a firewall rule is never reached, and where an eBPF program should attach.

## The path of a packet

<figure class="fig fig--wide">
<svg viewBox="0 0 720 388" role="img" aria-label="Path of a packet through the kernel. Receive: NIC ring, NAPI poll, XDP, socket buffer allocation, tc ingress, PREROUTING, routing, then INPUT and the socket queue or FORWARD. Send: socket, routing, OUTPUT, POSTROUTING, qdisc, driver.">
<defs><marker id="lx-pkt" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="th" x="10" y="18">Receive</text>
<rect class="box" x="10" y="30" width="104" height="44" rx="5"/>
<text class="th" x="62" y="49" text-anchor="middle">NIC ring</text>
<text class="t2" x="62" y="66" text-anchor="middle">DMA, then IRQ</text>
<rect class="box" x="134" y="30" width="104" height="44" rx="5"/>
<text class="th" x="186" y="49" text-anchor="middle">NAPI poll</text>
<text class="t2" x="186" y="66" text-anchor="middle">softirq</text>
<rect class="w2" x="258" y="30" width="104" height="44" rx="5"/>
<text class="th" x="310" y="49" text-anchor="middle">XDP</text>
<text class="t2" x="310" y="66" text-anchor="middle">hook</text>
<rect class="box" x="382" y="30" width="104" height="44" rx="5"/>
<text class="th" x="434" y="49" text-anchor="middle">sk_buff, GRO</text>
<text class="t2" x="434" y="66" text-anchor="middle">allocate, merge</text>
<rect class="w2" x="506" y="30" width="104" height="44" rx="5"/>
<text class="th" x="558" y="49" text-anchor="middle">tc ingress</text>
<text class="t2" x="558" y="66" text-anchor="middle">hook</text>
<path class="edge" d="M114 52H132" marker-end="url(#lx-pkt)"/>
<path class="edge" d="M238 52H256" marker-end="url(#lx-pkt)"/>
<path class="edge" d="M362 52H380" marker-end="url(#lx-pkt)"/>
<path class="edge" d="M486 52H504" marker-end="url(#lx-pkt)"/>
<path class="s6 dash" d="M496 22V96"/>
<text class="t2" x="496" y="112" text-anchor="middle">tcpdump taps here</text>
<rect class="w1" x="478" y="140" width="134" height="44" rx="5"/>
<text class="th" x="545" y="159" text-anchor="middle">PREROUTING</text>
<text class="t2" x="545" y="176" text-anchor="middle">conntrack, DNAT</text>
<rect class="box" x="338" y="140" width="110" height="44" rx="5"/>
<text x="393" y="167" text-anchor="middle">routing</text>
<path class="edge" d="M610 52H670V126H544V138" marker-end="url(#lx-pkt)"/>
<path class="edge" d="M478 162H450" marker-end="url(#lx-pkt)"/>
<rect class="w1" x="160" y="140" width="134" height="44" rx="5"/>
<text class="th" x="227" y="159" text-anchor="middle">INPUT</text>
<text class="t2" x="227" y="176" text-anchor="middle">filter</text>
<rect class="box" x="10" y="140" width="120" height="44" rx="5"/>
<text class="th" x="70" y="159" text-anchor="middle">socket queue</text>
<text class="t2" x="70" y="176" text-anchor="middle">then epoll wakes</text>
<path class="edge" d="M338 162H296" marker-end="url(#lx-pkt)"/>
<path class="edge" d="M160 162H132" marker-end="url(#lx-pkt)"/>
<text class="t2" x="316" y="154" text-anchor="middle">local</text>
<rect class="w1" x="326" y="212" width="134" height="44" rx="5"/>
<text class="th" x="393" y="231" text-anchor="middle">FORWARD</text>
<text class="t2" x="393" y="248" text-anchor="middle">filter</text>
<path class="edge" d="M393 184V211" marker-end="url(#lx-pkt)"/>
<text class="t2" x="400" y="202">not for this host</text>
<text class="th" x="10" y="272">Send</text>
<rect class="box" x="10" y="284" width="120" height="44" rx="5"/>
<text class="th" x="70" y="303" text-anchor="middle">socket</text>
<text class="t2" x="70" y="320" text-anchor="middle">TCP, segmentation</text>
<rect class="box" x="150" y="284" width="110" height="44" rx="5"/>
<text x="205" y="311" text-anchor="middle">routing</text>
<rect class="w1" x="280" y="284" width="110" height="44" rx="5"/>
<text class="th" x="335" y="303" text-anchor="middle">OUTPUT</text>
<text class="t2" x="335" y="320" text-anchor="middle">filter</text>
<rect class="w1" x="410" y="284" width="124" height="44" rx="5"/>
<text class="th" x="472" y="303" text-anchor="middle">POSTROUTING</text>
<text class="t2" x="472" y="320" text-anchor="middle">SNAT</text>
<rect class="w2" x="554" y="284" width="72" height="44" rx="5"/>
<text class="th" x="590" y="303" text-anchor="middle">tc, qdisc</text>
<text class="t2" x="590" y="320" text-anchor="middle">queueing</text>
<rect class="box" x="646" y="284" width="66" height="44" rx="5"/>
<text class="th" x="679" y="303" text-anchor="middle">driver</text>
<text class="t2" x="679" y="320" text-anchor="middle">NIC ring</text>
<path class="edge" d="M130 306H148" marker-end="url(#lx-pkt)"/>
<path class="edge" d="M260 306H278" marker-end="url(#lx-pkt)"/>
<path class="edge" d="M390 306H408" marker-end="url(#lx-pkt)"/>
<path class="edge" d="M534 306H552" marker-end="url(#lx-pkt)"/>
<path class="edge" d="M626 306H644" marker-end="url(#lx-pkt)"/>
<path class="edge" d="M460 234C480 234 472 262 472 282" marker-end="url(#lx-pkt)"/>
<path class="s6 dash" d="M636 262V338"/>
<text class="t2" x="712" y="356" text-anchor="end">tcpdump taps here</text>
<rect class="w1" x="10" y="366" width="16" height="14" rx="2"/>
<text class="t2" x="32" y="378">netfilter hook</text>
<rect class="w2" x="150" y="366" width="16" height="14" rx="2"/>
<text class="t2" x="172" y="378">eBPF attach point</text>
</svg>
<figcaption>The packet path with every place you can filter, rewrite or observe. Note where <code>tcpdump</code> sits: it shows incoming packets that nftables will go on to drop, and never shows incoming packets that XDP dropped or outgoing ones that nftables dropped.</figcaption>
</figure>

### Receiving

1. **Ring buffer.** The network card copies the packet into memory by DMA, at a slot the driver prepared, and raises an interrupt.
2. **NAPI poll.** The interrupt handler only disables further interrupts and schedules a *softirq*. The softirq then polls the ring for a batch of packets. Under load the CPU stays in polling mode, which prevents it from spending all its time on interrupts. When softirq work runs too long, it moves to the `ksoftirqd/N` thread.
3. **XDP.** If a program is attached, it sees the raw frame before the kernel allocates anything for it.
4. **sk_buff.** The kernel builds its packet descriptor. **GRO** merges consecutive segments of one TCP stream into a single large packet, so the rest of the stack runs once instead of up to 45 times.
5. **tc ingress**, then **netfilter**, then routing decides whether the packet is for this host.
6. **Socket.** TCP finds the socket by the four-tuple, appends the data to its receive queue, and wakes the thread waiting in `epoll_wait()` or `recv()`.

### Sending

`send()` copies data into the socket's send buffer and returns. TCP transmits when the windows allow. The packet passes routing and netfilter, then enters a **queueing discipline** (qdisc), usually `fq_codel` or `fq`, which decides the order and may pace or drop. Large sends travel the stack as one packet of up to 64 KiB, and the card cuts it into segments (**TSO**).

> **`tcpdump` sees different things in each direction.** Its tap is below netfilter on both sides. A capture that shows a SYN arriving proves the network delivered it, not that the firewall accepted it. A capture that does not show your reply leaving means the reply was dropped inside the host.
{: .key }

### The time budget

A minimum-size Ethernet frame occupies 84 bytes on the wire, counting preamble and gap. That sets how long the kernel has for each packet on one core:

| Link | Packets per second, minimum size | Time per packet |
|---|---|---|
| 1 Gb/s | 1.49 million | 672 ns |
| 10 Gb/s | 14.9 million | 67 ns |
| 100 Gb/s | 149 million | 6.7 ns |

A single access to main memory takes roughly 100 ns. At 10 Gb/s, no per-packet path that misses the cache can keep up on one core. The remedies are to spread work over cores, to batch (NAPI, GRO, TSO), and to decide early (XDP). Spreading is done by the card, which hashes the addresses and ports to pick a receive queue, one per CPU (**RSS**). One very large flow always lands on one core.

## Listening sockets and their queues

A listening socket has two queues, and confusing them wastes many hours.

<figure class="fig">
<svg viewBox="0 0 720 190" role="img" aria-label="A listening TCP socket keeps half-open connections in the SYN queue and completed ones in the accept queue until the application calls accept.">
<defs><marker id="lx-acc" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<rect class="box" x="10" y="60" width="120" height="120" rx="5"/>
<text class="th" x="70" y="84" text-anchor="middle">clients</text>
<rect class="w1" x="210" y="40" width="170" height="76" rx="5"/>
<text class="th" x="295" y="64" text-anchor="middle">SYN queue</text>
<text class="t2" x="295" y="84" text-anchor="middle">half open, waiting for</text>
<text class="t2" x="295" y="100" text-anchor="middle">the final ACK</text>
<rect class="w2" x="450" y="40" width="150" height="76" rx="5"/>
<text class="th" x="525" y="64" text-anchor="middle">accept queue</text>
<text class="t2" x="525" y="84" text-anchor="middle">established, waiting</text>
<text class="t2" x="525" y="100" text-anchor="middle">for the application</text>
<rect class="box" x="630" y="54" width="82" height="48" rx="5"/>
<text class="tm" x="671" y="83" text-anchor="middle">accept()</text>
<path class="edge" d="M130 70H208" marker-end="url(#lx-acc)"/>
<text class="t2" x="168" y="62" text-anchor="middle">SYN</text>
<path class="edge" d="M208 100H132" marker-end="url(#lx-acc)"/>
<text class="t2" x="170" y="118" text-anchor="middle">SYN-ACK</text>
<path class="edge" d="M380 78H448" marker-end="url(#lx-acc)"/>
<text class="t2" x="414" y="70" text-anchor="middle">ACK</text>
<path class="edge" d="M600 78H628" marker-end="url(#lx-acc)"/>
<text class="t2" x="210" y="140">limit: tcp_max_syn_backlog</text>
<text class="t2" x="210" y="157">full: SYN cookies take over</text>
<text class="t2" x="450" y="140">limit: min(backlog, somaxconn)</text>
<text class="t2" x="450" y="157">full: new SYNs are dropped and the</text>
<text class="t2" x="450" y="174">client retries on a timer</text>
</svg>
<figcaption>The two queues behind a listening socket. The right-hand one fills when the application is slow, not when the network is.</figcaption>
</figure>

When a server is too slow to call `accept()`, the second queue fills. To show it, we called `listen(2)`, never accepted, and opened six connections:

```console
$ ss -ltn 'sport = :9000'
State  Recv-Q Send-Q Local Address:Port Peer Address:Port
LISTEN 3      2          127.0.0.1:9000      0.0.0.0:*

$ nstat -az TcpExtListenOverflows TcpExtListenDrops
TcpExtListenOverflows           12                 0.0
TcpExtListenDrops               12                 0.0
```

For a listening socket, `Send-Q` is the limit and `Recv-Q` the current length. Three connections were accepted (the kernel admits one more than the limit), and the other three stayed in `SYN-SENT`, retrying. A client sees connections that take almost exactly one second longer, or two, or three. (Since Linux 6.5 the first few SYN retries are one second apart; older clients back off at 1, 3 and 7 seconds.)

The limit is the smaller of the `listen()` argument and `net.core.somaxconn`, which has been 4096 since Linux 5.4. Raising only one of them does nothing. A longer queue absorbs bursts; it does not help a server that is permanently too slow.

## Netfilter and nftables

**Netfilter** is a set of five hooks in the packet path. **nftables** is the current way to attach rules to them. The `iptables` command on modern distributions is usually a compatibility front end to the same engine.

```text
table inet filter {
  set admin { type ipv4_addr; flags interval; elements = { 10.0.0.0/8, 192.168.1.10 } }

  chain input {
    type filter hook input priority filter; policy drop;

    ct state established,related accept
    ct state invalid drop
    iif "lo" accept
    meta l4proto { icmp, ipv6-icmp } accept
    tcp dport 22 ip saddr @admin accept
    tcp dport { 80, 443 } accept
    counter comment "dropped by policy"
  }
}
```

Check the file with `nft -c -f rules.nft`, load it with `nft -f`; the whole file is applied atomically. Four points explain how it works:

- **Order.** Almost all packets belong to existing connections, so the first rule accepts them after one lookup.
- **Sets** are hash tables or interval trees. Matching 10,000 addresses costs one lookup, where 10,000 separate rules would be tried one after another.
- **ICMP must be allowed.** Path-MTU discovery and all of IPv6 neighbour discovery depend on it.
- **`accept` is not final.** It ends the current chain, but another base chain on the same hook with a later priority still sees the packet and may drop it. `drop` is final. This matters when Docker or a VPN client installs its own tables.

Changing a remote firewall can lock you out. Schedule the undo first:

```bash
sudo sh -c 'nft list ruleset > /root/before.nft'
sudo systemd-run --on-active=2min /bin/sh -c 'nft flush ruleset; nft -f /root/before.nft'
sudo nft -f /etc/nftables.conf      # still connected? then stop the timer unit it printed
```

To see why a packet is dropped, mark it and watch it pass each rule:

```bash
sudo nft insert rule inet filter input ip saddr 203.0.113.7 meta nftrace set 1
sudo nft monitor trace
```

### Connection tracking

Stateful rules and NAT rely on **conntrack**, a table of every flow through the host. Each entry takes memory, and the table has a limit, `net.netfilter.nf_conntrack_max` (262,144 on our test machine). When it is full, new connections are dropped, and the kernel logs `nf_conntrack: table full, dropping packet`. The symptom on a busy NAT gateway or Kubernetes node is that new connections fail at random while existing ones work well. Compare `nf_conntrack_count` with the limit, and consider `notrack` rules for traffic that needs no state.

## eBPF

**eBPF** runs small programs inside the kernel, at chosen points, without a module and without the risk of a crash. It is used for load balancing, packet filtering, tracing, security policy and even CPU scheduling.

```mermaid
flowchart LR
    C["Restricted C"] -->|clang| O["BPF bytecode<br/>+ type info"]
    O -->|"bpf()"| V{"Verifier"}
    V -->|rejected| X["Error with log"]
    V -->|accepted| J["JIT compiled,<br/>attached to a hook"]
    J <-->|maps| U["User-space<br/>program"]
```

**The verifier** simulates every path through the program before it is loaded. It tracks what each register may contain and rejects anything it cannot prove safe: an unchecked pointer, a read past the end of the packet, a loop that may not terminate. A program may use 512 bytes of stack, and the verifier gives up after examining one million instructions.

**Maps** are the memory of eBPF: hash tables, arrays, ring buffers and others, shared between programs and user space.

**CO-RE** (compile once, run everywhere) uses type information in the kernel (`/sys/kernel/btf/vmlinux`) to adjust field offsets at load time. One binary then works on many kernel versions.

| Attach point | Runs when | Typical use |
|---|---|---|
| XDP | A frame arrives, before `sk_buff` | DDoS filtering, load balancing |
| tc (tcx) | A packet enters or leaves an interface | Container networking, both directions |
| cgroup hooks | A process in the group connects, binds or sends | Service load balancing at `connect()` |
| Tracepoints, fentry/fexit | A kernel event or function runs | Observability |
| uprobes | A user-space function runs | Tracing TLS libraries, databases |
| LSM hooks | The kernel makes a security decision | Policy enforcement |
| `struct_ops` | The kernel calls a replaceable component | TCP congestion control, `sched_ext` schedulers |

### An XDP filter

This program drops packets from addresses listed in a map and counts them. We compiled and ran it on Linux 6.18.

```c
// clang -O2 -g -target bpf -c xdp_drop.bpf.c -o xdp_drop.bpf.o
#include <linux/bpf.h>
#include <linux/if_ether.h>
#include <linux/ip.h>
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_endian.h>

struct {
    __uint(type, BPF_MAP_TYPE_LRU_HASH);
    __uint(max_entries, 65536);
    __type(key, __u32);      /* source address, network byte order */
    __type(value, __u64);    /* packets dropped */
} blocked SEC(".maps");

SEC("xdp")
int drop_blocked(struct xdp_md *ctx)
{
    void *data = (void *)(long)ctx->data;
    void *end  = (void *)(long)ctx->data_end;

    struct ethhdr *eth = data;
    struct iphdr *ip = (void *)(eth + 1);
    if ((void *)(ip + 1) > end)              /* the verifier insists on this check */
        return XDP_PASS;
    if (eth->h_proto != bpf_htons(ETH_P_IP))
        return XDP_PASS;

    __u64 *hits = bpf_map_lookup_elem(&blocked, &ip->saddr);
    if (!hits)
        return XDP_PASS;
    __sync_fetch_and_add(hits, 1);
    return XDP_DROP;
}

char LICENSE[] SEC("license") = "GPL";
```

Attach it to one end of a virtual cable, block the other end, and ping:

```console
# ip link set dev veth0 xdp obj xdp_drop.bpf.o sec xdp
# bpftool map update name blocked key 10 9 0 2 value 0 0 0 0 0 0 0 0
# ip netns exec client ping -c 3 -W 1 10.9.0.1
3 packets transmitted, 0 received, 100% packet loss, time 2047ms
# bpftool map dump name blocked
[{ "key": 33556746, "value": 3 }]
# ip link set dev veth0 xdp off
```

Remove the bounds check and the kernel refuses to load the program:

```text
; if (eth->h_proto != bpf_htons(ETH_P_IP))
1: (71) r1 = *(u8 *)(r2 +13)
invalid access to packet, off=13 size=1, R2(id=0,off=13,r=0)
R2 offset is outside of the packet
```

The log reads: register 2 points at the packet, the program wants byte 13, and the proven readable range (`r=0`) is empty.

An XDP program returns one of five verdicts: `XDP_PASS` to the normal stack, `XDP_DROP`, `XDP_TX` back out of the same interface, `XDP_REDIRECT` to another interface, CPU or user-space socket (AF_XDP), and `XDP_ABORTED` for errors. *Native* mode runs in the driver and gives the performance; *generic* mode works with any driver but only after the `sk_buff` exists, which is useful for testing and little else.

### Limits and risks

- Loading most programs needs `CAP_BPF` with `CAP_NET_ADMIN` or `CAP_PERFMON`, or root. Most distributions disable unprivileged eBPF. A container with these capabilities can observe the whole host.
- Tracing programs that read kernel structures depend on kernel internals. CO-RE handles moved fields, not removed ones.
- A program on a busy path costs time for every event. Attaching to a function called ten million times per second is noticeable however short the program is.
- The verifier can reject correct code. Error messages have improved, but simplifying the program is often the fix.

[Programmable Networks](../technology/networking/programmable-networks.html) covers eBPF beside P4 and SDN, and [Kubernetes Networking](../technology/kubernetes/fundamentals-networking.html) shows it replacing kube-proxy.

## Where packets are lost

Work from the wire upwards. Counters that *increase* matter; totals since boot do not.

| Place | Look at | Usual cause |
|---|---|---|
| NIC ring | `ethtool -S eth0`, fields such as `rx_missed`, `rx_no_buffer` | CPU too slow to empty it; raise with `ethtool -G`, spread interrupts |
| Softirq backlog | `/proc/net/softnet_stat`, second column | One CPU handles all packets; use RSS or RPS |
| Netfilter | `nft list ruleset` counters, `nftrace` | A rule, or a full conntrack table |
| Routing | `nstat -az IpExtInNoRoutes TcpExtIPReversePathFilter` | No route back; reverse-path filter |
| Accept queue | `nstat -az TcpExtListenOverflows` | Application slow to `accept()` |
| UDP socket buffer | `nstat -az UdpRcvbufErrors`, `ss -uam` | Application slow to read |
| Send side | `tc -s qdisc`, `nstat -az TcpRetransSegs` | Shaping, or loss elsewhere |

Since Linux 5.17 the kernel attaches a reason to each dropped packet, and one bpftrace command covers most of this table:

```bash
sudo bpftrace -e 'tracepoint:skb:kfree_skb /args.reason > 1/ { @[args.reason, kstack(4)] = count(); }'
```

Sending a UDP datagram to a closed port on the test machine produced:

```text
@[SKB_DROP_REASON_NO_SOCKET,
        sk_skb_reason_drop+164
        __udp4_lib_rcv+1418
        udp_rcv+41
        ip_protocol_deliver_rcu+190
]: 1
```

## Tuning, in order of usefulness

Defaults are good for most servers. Before changing anything, find the counter that shows the problem.

1. **Buffers for long, fast paths.** One TCP connection needs a window of bandwidth × round-trip time. 10 Gb/s over 80 ms needs 100 MB, more than the default maximum receive buffer (up to 32 MiB, depending on RAM and kernel version). Raise the third value of `net.ipv4.tcp_rmem` and `tcp_wmem`, and leave the first two.
2. **Congestion control.** The default is CUBIC. BBR (`net.ipv4.tcp_congestion_control=bbr`) can do much better on long paths with random loss.
3. **Ephemeral ports.** A client or proxy opening many short connections to one destination address and port can use only 28,232 local ports (32768 to 60999), each held for a minute in `TIME_WAIT`. That is about 470 new connections per second. Reuse connections first; widen `net.ipv4.ip_local_port_range` second.
4. **`SO_REUSEPORT`.** Lets several processes listen on one port, each with its own accept queue.

Copying a block of sysctl settings from a blog post usually sets values that were defaults years ago, or worse than the present ones.

## See also

- [Transport & Protocols](../technology/networking/transport-and-protocols.html): TCP itself, windows and congestion control.
- [Programmable Networks](../technology/networking/programmable-networks.html): SDN, P4 and where eBPF fits.
- [Docker Networking](../technology/docker/docker-networking.html): bridges, veth pairs and NAT in use.
- [Diagnosing a Live System](diagnostics.html): `ss`, `nstat` and bpftrace as part of a method.
