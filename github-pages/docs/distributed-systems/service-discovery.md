---
layout: docs
title: "Distributed Systems: Service Discovery & Configuration"
description: "How a caller finds a healthy instance of another service, how quickly dead ones disappear, and how configuration reaches a running fleet safely."
permalink: /docs/distributed-systems/service-discovery.html
---

**Service discovery** is how a caller turns a logical service name such as `payments` into the network address of a healthy instance, in a fleet where instances start, stop, and move all the time. **Dynamic configuration** is the closely related problem of changing how running instances behave (timeouts, feature flags, rate limits) without redeploying them. Two decisions shape any design, *where* the lookup runs and *how* the caller reads the registry, and one number tells you whether it is any good: how long callers keep picking an instance that is already dead.

## The Problem

Inside one process, calling another component is a function call. In a distributed system, the callee is a set of processes on different hosts, each with its own IP address and port, and that set keeps changing:

- **Autoscaling** adds and removes instances from minute to minute.
- **Schedulers** such as Kubernetes and Nomad reschedule containers onto other hosts, giving them new IP addresses.
- **Failures** turn a working address into one that drops or refuses traffic until someone removes it.
- **Deployments** add instances running the new version and drain the old ones.

Hard-coded addresses therefore go stale almost immediately. Service discovery adds a level of indirection between a stable **logical identity** (`payments`) and its current **locations** (`10.4.2.7:8080`, `10.4.5.1:8080`, and so on). Every implementation does the same four things:

```mermaid
flowchart LR
    Reg["1. Registration<br/>instance is added<br/>to the registry"] --> Health["2. Health checking<br/>dead or unready<br/>instances are removed"]
    Health --> Disc["3. Discovery<br/>caller resolves the<br/>name to instances"]
    Disc --> LB["4. Load balancing<br/>one instance is<br/>chosen per request"]
    LB -.->|instance fails| Health
```

The **service registry** is the authoritative mapping from service name to the current set of instances, with their addresses, health, and metadata such as zone, version, and weight. The designs below differ in who keeps the registry accurate and who reads it.

## Client-Side vs Server-Side Discovery

The first design decision is where the lookup and instance-selection logic runs.

```mermaid
flowchart TD
    subgraph CS["Client-side discovery"]
        C1["Client with a<br/>discovery-aware library"] -->|1. query| R1[("Registry")]
        R1 -->|2. instance list| C1
        C1 -->|3. call chosen instance| S1["Instance"]
    end
    subgraph SS["Server-side discovery"]
        C2["Client with no<br/>discovery logic"] -->|1. call stable address| LB2["Load balancer<br/>or proxy"]
        LB2 -.->|watches| R2[("Registry")]
        LB2 -->|2. forward| S2["Instance"]
    end
```

| | Client-side | Server-side |
|---|---|---|
| Where selection happens | In the calling process | In a load balancer, proxy, or kernel dataplane |
| Extra network hop | No | Yes, unless the proxy runs on the same node |
| Language support | Needs a client library for every language | Any client that can open a connection |
| Routing context | Can use application knowledge (request hashing for cache locality, zone preference) | Limited to what the proxy can see in the request |
| Operational cost | Library upgrades across every service | Running a highly available proxy tier |
| Examples | gRPC name resolvers and LB policies, Spring Cloud LoadBalancer with Eureka or Consul, Finagle | Kubernetes `ClusterIP` Services, AWS ALB/NLB target groups, NGINX or HAProxy with a registry-driven upstream |

Netflix's Eureka registry and Ribbon client were the canonical client-side stack of the 2010s. Ribbon has been retired (Spring Cloud replaced it with Spring Cloud LoadBalancer in 2020), and Eureka is the one Spring Cloud Netflix component still maintained.

A **service mesh** combines the two. A proxy running next to each workload (an Envoy sidecar in classic Istio, a per-node `ztunnel` plus optional waypoint proxies in Istio's ambient mode, which became GA in Istio 1.24 in November 2024, or Linkerd's Rust micro-proxy) does client-side-style discovery and load balancing. The application only sees a plain hostname, as with server-side discovery. **Proxyless gRPC** goes one step further: the gRPC library itself speaks the mesh's discovery protocol ([xDS](#xds-the-control-plane-protocol)), so there is no proxy at all.

```python
# Client-side discovery against Consul's health API.
import random
import requests

def healthy_instances(service, consul="http://localhost:8500"):
    r = requests.get(f"{consul}/v1/health/service/{service}",
                     params={"passing": "true"}, timeout=2)
    r.raise_for_status()
    # Service.Address may be empty, in which case the node address applies
    return [(e["Service"]["Address"] or e["Node"]["Address"], e["Service"]["Port"])
            for e in r.json()]

def call(service, path):
    instances = healthy_instances(service)
    if not instances:
        raise RuntimeError(f"no healthy instances of {service}")
    host, port = random.choice(instances)          # naive load balancing
    return requests.get(f"http://{host}:{port}{path}", timeout=2)
```

## Discovery in Kubernetes

Kubernetes is the most common discovery system in use today, and it is a third-party, server-side design by default.

```mermaid
flowchart LR
    Pod["Pod passes<br/>readiness probe"] --> Ctl["EndpointSlice<br/>controller"]
    Ctl -->|writes| ES[("EndpointSlices<br/>(API server, etcd)")]
    ES -->|watch| KP["kube-proxy or<br/>eBPF dataplane"]
    ES -->|watch| DNS["CoreDNS"]
    ES -->|watch| Mesh["Mesh control plane<br/>(istiod, Linkerd)"]
    Client["Client pod"] -->|payments.default.svc.cluster.local| DNS
    DNS -->|ClusterIP| Client
    Client -->|packets to ClusterIP| KP
    KP -->|DNAT to a ready pod| Target["Backend pod"]
```

- **Services and EndpointSlices.** A `Service` selects pods by label. The EndpointSlice controller records each matching pod's IP, port, readiness, and zone in **EndpointSlice** objects. The older `Endpoints` API was deprecated in Kubernetes 1.33 (April 2025). Newer features such as dual-stack networking and traffic distribution exist only in EndpointSlices, so any tooling that reads endpoints should use them.
- **DNS.** CoreDNS answers `payments.<namespace>.svc.cluster.local` with the Service's stable `ClusterIP`. It also serves SRV records for named ports.
- **Dataplane.** kube-proxy or an eBPF dataplane such as Cilium translates the virtual `ClusterIP` to a ready pod IP on each node. kube-proxy still defaults to iptables on Linux as of Kubernetes 1.38. The nftables mode, stable since 1.33, is the recommended replacement; IPVS mode was deprecated in 1.35 and is [planned for removal in 1.40](https://kubernetes.io/blog/2026/11/16/ipvs-removal/).
- **Headless Services** (`clusterIP: None`) skip the virtual IP. DNS returns the pod IPs directly, for client-side load balancing (for example with gRPC) or for stateful sets whose members need stable individual names.
- **Topology-aware routing.** Setting `spec.trafficDistribution` on a Service prefers nearby endpoints. `PreferSameZone` (the new name of `PreferClose`) and `PreferSameNode` have been stable since Kubernetes 1.35, and both fall back to more distant endpoints when no local one is ready. Keeping traffic in-zone reduces both latency and cross-zone data-transfer cost.

Across clusters and outside Kubernetes, the same role is filled by the Multi-Cluster Services API (`ServiceExport` and `ServiceImport`), mesh federation, Consul, or cloud registries such as AWS Cloud Map, which ECS Service Connect is built on. [Kubernetes Networking](../technology/kubernetes/fundamentals-networking.html) covers Services, kube-proxy, and Ingress and Gateway API in more depth.

## DNS-Based vs API-Based Discovery

The second design decision is the protocol clients use to read the registry. DNS works everywhere. A dedicated API gives fresher and richer data.

| Dimension | DNS | Registry API (Consul, etcd, xDS) |
|-----------|-----|----------------------------------|
| Client support | Universal | Needs a library, agent, or proxy |
| Data | Addresses (A/AAAA); ports, priority, and weight (SRV) | Full metadata: zone, version, weights, health, tags |
| Freshness | Limited by TTL and by caches you do not control | Changes pushed within milliseconds to seconds |
| Load balancing | Record order or client choice; little control | Caller sees the full set and chooses |
| Failure behavior | Stale records keep sending traffic to dead instances | Subscribers see removals almost immediately |

### DNS-Based Discovery

The registry acts as a DNS server. Consul answers `payments.service.consul` with A records for passing instances only. An SRV query also returns ports and weights:

```bash
# Consul's DNS interface listens on port 8600 by default.
dig @127.0.0.1 -p 8600 payments.service.consul +short
# 10.4.2.7
# 10.4.5.1

dig @127.0.0.1 -p 8600 payments.service.consul SRV +short
# 1 1 8080 0a040207.addr.dc1.consul.
# 1 1 8080 0a040501.addr.dc1.consul.
```

The advantage is that nothing in the client changes: any process that can resolve a hostname can use it. The cost is **staleness**, because DNS was designed for records that rarely change and caching happens at many layers:

- **Recursive resolvers** (the node-local cache, `systemd-resolved`, `dnsmasq`, NodeLocal DNSCache) respect TTLs, but some enforce a minimum.
- **The JVM caches lookups itself** for 30 seconds by default (`networkaddress.cache.ttl`), regardless of the record's TTL. Before JDK 24 it cached them forever if a security manager was installed. glibc does not cache at all unless `nscd` or a local resolver is in use.
- **Connection pools** keep connections to an address open long after its DNS record has changed. This is often the largest source of staleness in practice: long-lived HTTP/2 and gRPC connections never re-resolve unless the client is told to (for example with a maximum connection age on the server).

Consul serves service records with a TTL of 0 by default for this reason. Low TTLs, healthy-only answers, and a bounded connection lifetime reduce staleness, but DNS-based discovery is always somewhat eventual. The newer **SVCB and HTTPS** record types (RFC 9460, 2023) let DNS carry ports, ALPN protocols, and alternative endpoints, which closes some of the gap with SRV for HTTP clients.

### API-Based Discovery and Watches

With a registry API, the caller (or its proxy) subscribes to changes instead of polling a cached answer. Consul's **blocking queries** are the simplest form. The client sends the last index it saw, and the server holds the request open until something changes or the wait times out. etcd and ZooKeeper provide watch streams. The client-side code is still a plain request loop, but updates arrive as soon as the data changes.

```python
# Consul blocking query: returns as soon as the healthy set changes.
import requests

def watch_service(service, consul="http://localhost:8500"):
    index = 0
    while True:
        r = requests.get(f"{consul}/v1/health/service/{service}",
                         params={"passing": "true", "index": index, "wait": "55s"},
                         timeout=65)
        r.raise_for_status()
        new_index = int(r.headers["X-Consul-Index"])
        if new_index < index:           # index went backwards (e.g. snapshot restore): reset
            new_index = 0
        if new_index != index:
            index = new_index
            yield [(e["Service"]["Address"] or e["Node"]["Address"], e["Service"]["Port"])
                   for e in r.json()]
```

### xDS: The Control-Plane Protocol

**xDS** began as Envoy's discovery API and is now the common protocol between service-mesh control planes and their data planes: Envoy, proxyless gRPC clients and, with resource types of its own, Istio's ztunnel. A control plane (istiod, Consul, Kuma, Google Cloud Service Mesh, or a custom one built with `go-control-plane`) watches the registry and streams configuration to every proxy over one gRPC stream (ADS, the aggregated discovery service):

| Resource | Discovery service | Describes |
|----------|-------------------|-----------|
| Listener | LDS | Ports and protocols the proxy accepts |
| Route | RDS | How requests are matched to clusters (paths, headers, weights) |
| Cluster | CDS | Upstream services and their load-balancing, timeout, and circuit-breaking settings |
| Endpoint | EDS | The current healthy instances of each cluster, with zone and weight |
| Secret | SDS | TLS certificates and keys for mTLS |

```mermaid
flowchart LR
    Reg[("Registry<br/>(K8s API, Consul)")] -->|watch| CP["Control plane<br/>(istiod, etc.)"]
    CP -->|ADS stream:<br/>LDS, RDS, CDS, EDS, SDS| E1["Envoy"]
    CP -->|ADS stream| G1["Proxyless gRPC<br/>client"]
    E1 -->|traffic| Svc["Service instances"]
    G1 -->|traffic| Svc
```

Discovery through xDS carries more than addresses: it also delivers routing rules, retry and timeout policies, outlier-detection settings, and certificates. This is how a mesh applies the [resilience patterns](resilience-patterns.html) outside application code.

### Choosing a Registry

| Registry | Consistency | Replication | Built for | Discovery interface |
|----------|-------------|-------------|-----------|---------------------|
| Kubernetes API (etcd) | CP | Raft | Container orchestration | Watches on EndpointSlices; DNS via CoreDNS |
| etcd | CP | Raft | Reliable key-value store for coordination | KV plus leases plus watch (gRPC) |
| Consul | CP catalog; gossip for node liveness | Raft among servers; Serf/SWIM gossip | Turnkey discovery, health checks, KV, mesh | DNS, HTTP API with blocking queries, xDS |
| ZooKeeper | CP | Zab | Coordination (locks, ephemeral nodes) | Custom client; ephemeral znodes plus watches |
| Eureka | AP | Peer-to-peer copying, no consensus | Availability of the registry above all | REST; clients cache the full registry |

etcd and ZooKeeper are general coordination stores that discovery is built on. An instance creates a key or ephemeral znode tied to its lease or session, and readers watch the prefix. Consul provides discovery, health checking, DNS, multi-datacenter federation, and a mesh control plane in one product. (Consul, like other HashiCorp products, moved from the MPL to the Business Source License in 2023, and IBM completed its acquisition of HashiCorp in February 2025. Check the license terms if you embed or redistribute it.)

The CP registries follow the [CAP theorem](consensus-and-coordination.html#cap-theorem): during a partition, the minority side cannot write, so every reader sees one consistent membership list. Eureka made the opposite choice deliberately. Its servers keep serving possibly stale registrations during a partition, and a "self-preservation" mode stops them from expiring instances en masse when many heartbeats stop at once, on the theory that a network problem is more likely than a mass failure. Clients of any registry should cache the last known instance list and keep using it if the registry becomes unreachable. A registry outage should stop *changes* to routing, not routing itself.

## Registration: Self vs Third-Party

The registry can only be as accurate as the process that adds and removes entries.

```mermaid
flowchart TD
    subgraph Self["Self-registration"]
        I1["Instance"] -->|register on start<br/>heartbeat while alive<br/>deregister on shutdown| R1[("Registry")]
    end
    subgraph Third["Third-party registration"]
        Sched["Scheduler or registrar<br/>(Kubernetes, Nomad, ECS)"] -->|observes lifecycle| I2["Instance"]
        Sched -->|registers and deregisters<br/>on its behalf| R2[("Registry")]
    end
```

- **Self-registration.** The instance calls the registry's API itself: it registers at startup, heartbeats against a lease or TTL, and deregisters on graceful shutdown. No extra component is needed, but every service depends on the registry client, and an instance that crashes leaves its entry behind until the lease expires.
- **Third-party registration.** A registrar that already knows instance lifecycles maintains the entries. Kubernetes is the standard example: the scheduler and kubelet know when a pod starts, becomes ready, and terminates, and the EndpointSlice controller updates the registry accordingly. Nomad with its built-in service catalog, ECS with Cloud Map, and Consul's catalog sync for Kubernetes work the same way. Application code has no discovery logic at all, which is why this model has largely won.

```python
# Self-registration in Consul with a TTL check, so a crashed instance expires.
import socket
import requests

class ConsulRegistration:
    def __init__(self, name, port, consul="http://localhost:8500"):
        self.name, self.port, self.consul = name, port, consul
        self.id = f"{name}-{socket.gethostname()}-{port}"

    def register(self):
        requests.put(f"{self.consul}/v1/agent/service/register", json={
            "ID": self.id, "Name": self.name, "Port": self.port,
            "Check": {
                "CheckID": f"{self.id}-ttl",
                "TTL": "15s",                                # heartbeat at least every 15 s
                "DeregisterCriticalServiceAfter": "1m",      # remove after 1 min critical
            },
        }, timeout=2).raise_for_status()

    def heartbeat(self):                                     # call every ~5 s
        requests.put(f"{self.consul}/v1/agent/check/pass/{self.id}-ttl", timeout=2)

    def deregister(self):
        requests.put(f"{self.consul}/v1/agent/service/deregister/{self.id}", timeout=2)
```

## Health-Checking Integration

Registration adds instances. Health checking removes the ones that can no longer serve. Discovery without health checking is harmful, because it keeps sending traffic to instances that drop or refuse it. How long that lasts is the detection time plus every cache between the registry and the caller:

<figure class="fig">
<svg viewBox="0 0 740 290" role="img" aria-label="Worst-case time during which callers still pick a dead instance, for five detection paths, to scale in seconds.">
  <path class="grid" d="M300 24L300 246"/>
  <text class="t2" x="300" y="262" text-anchor="middle">0</text>
  <path class="grid" d="M352.5 24L352.5 246"/>
  <text class="t2" x="352.5" y="262" text-anchor="middle">10</text>
  <path class="grid" d="M405 24L405 246"/>
  <text class="t2" x="405" y="262" text-anchor="middle">20</text>
  <path class="grid" d="M457.5 24L457.5 246"/>
  <text class="t2" x="457.5" y="262" text-anchor="middle">30</text>
  <path class="grid" d="M510 24L510 246"/>
  <text class="t2" x="510" y="262" text-anchor="middle">40</text>
  <path class="grid" d="M562.5 24L562.5 246"/>
  <text class="t2" x="562.5" y="262" text-anchor="middle">50</text>
  <path class="grid" d="M615 24L615 246"/>
  <text class="t2" x="615" y="262" text-anchor="middle">60</text>
  <path class="grid" d="M667.5 24L667.5 246"/>
  <text class="t2" x="667.5" y="262" text-anchor="middle">70</text>
  <path class="grid" d="M720 24L720 246"/>
  <text class="t2" x="720" y="262" text-anchor="middle">80</text>
  <text class="t2" x="510" y="282" text-anchor="middle">seconds after the crash (worst case)</text>
  <text x="290" y="45" text-anchor="end">Outlier detection in the proxy</text>
  <text class="t2" x="290" y="62" text-anchor="end">5 failed requests</text>
  <circle class="f3" cx="300" cy="48" r="6"/>
  <text class="t2" x="307.875" y="52">as soon as traffic fails</text>
  <text x="290" y="88" text-anchor="end">Consul TTL check, API watch</text>
  <text class="t2" x="290" y="105" text-anchor="end">TTL 15 s</text>
  <rect class="w1" x="300" y="78" width="78.75" height="26" rx="2"/>
  <text class="t2" x="384.75" y="96">15 s</text>
  <text x="290" y="131" text-anchor="end">Readiness probe, Service IP</text>
  <text class="t2" x="290" y="148" text-anchor="end">5 s × 3, 1 s timeout</text>
  <rect class="w1" x="300" y="121" width="84" height="26" rx="2"/>
  <text class="t2" x="390" y="139">16 s</text>
  <text x="290" y="174" text-anchor="end">Same, headless Service + JVM client</text>
  <text class="t2" x="290" y="191" text-anchor="end">+ 30 s DNS TTL, + 30 s JVM cache</text>
  <rect class="w1" x="300" y="164" width="84" height="26" rx="2"/>
  <rect class="w4" x="384" y="164" width="157.5" height="26" rx="2"/>
  <rect class="w2" x="541.5" y="164" width="157.5" height="26" rx="2"/>
  <text x="290" y="217" text-anchor="end">Whole node loses power</text>
  <text class="t2" x="290" y="234" text-anchor="end">lease grace period 50 s</text>
  <rect class="w1" x="300" y="207" width="262.5" height="26" rx="2"/>
  <text class="t2" x="568.5" y="225">50 s</text>
  <text class="t2" x="342" y="182" text-anchor="middle">probe</text>
  <text class="t2" x="462.75" y="182" text-anchor="middle">resolver</text>
  <text class="t2" x="620.25" y="182" text-anchor="middle">JVM</text>
  <text class="t2" x="704" y="182">76 s</text>
</svg>
<figcaption>Detection time plus every cache on the way, using the settings on this page and ignoring sub-second propagation. The rows describe a crash in which the process or node stops answering; a clean shutdown that deregisters first skips the detection part.</figcaption>
</figure>

| Mechanism | How it works | Detects | Misses |
|-----------|-------------|---------|--------|
| TTL / heartbeat (push) | Instance must report "alive" periodically | Crashes and hangs | An instance that heartbeats but cannot serve |
| Active probe (pull) | Agent or kubelet calls `/ready`, opens a TCP connection, or calls gRPC `Health/Check` | Unready or broken instances | Problems visible only from other network locations |
| Gossip (SWIM) | Nodes probe each other at random and spread suspicions | Node failures, in seconds, at scale | Service-level problems on a live node |
| Passive (outlier detection) | Proxy ejects hosts that return consecutive 5xx errors or time out | Instances failing real traffic | Nothing until real traffic fails |

Production systems combine several. Kubernetes uses readiness probes to control EndpointSlice membership, Consul pairs agent-run checks with gossip-based node liveness (see [SWIM](failure-detection.html#swim)), and a mesh adds passive outlier detection on top.

**Readiness controls discovery, liveness controls restarts.** A pod failing its readiness probe is marked not-ready in its EndpointSlices, so the dataplane and mesh stop routing to it, but it is not restarted. A failing liveness probe restarts the container but does not by itself change discovery. Mixing the two causes restart loops, or traffic sent to instances that answer every request with 503. [Resilience Patterns](resilience-patterns.html#health-checks) covers probe design, including why liveness must not check shared dependencies.

```yaml
# Readiness gates Service membership; liveness gates restarts.
apiVersion: apps/v1
kind: Deployment
metadata:
  name: payments
spec:
  replicas: 3
  selector:
    matchLabels: { app: payments }
  template:
    metadata:
      labels: { app: payments }
    spec:
      containers:
        - name: payments
          image: registry.example.com/payments:2.4.1
          ports:
            - containerPort: 8080
          readinessProbe:              # failing: removed from EndpointSlices
            httpGet: { path: /readyz, port: 8080 }
            periodSeconds: 5
            failureThreshold: 3
          livenessProbe:               # failing: container restarted
            httpGet: { path: /livez, port: 8080 }
            periodSeconds: 10
            failureThreshold: 3
```

Health signals are noisy, so use thresholds: a `failureThreshold` so one lost probe does not evict a healthy instance, and a grace window (Consul's `DeregisterCriticalServiceAfter`) so a quick crash and restart does not lose the registration. Removal also takes time to propagate: the registry, then DNS or xDS, then every client or proxy. Graceful shutdown should therefore stop reporting ready and keep serving for a few seconds before exiting.

## Load Balancing After Discovery

Discovery produces a set of instances. The load-balancing policy chooses one per request (or per connection) and has a large effect on tail latency. The cheapest improvement available is to look at two random instances instead of one:

<figure class="fig">
<svg viewBox="0 0 720 320" role="img" aria-label="Fraction of servers with at least k requests at 90 percent load, random choice against two choices.">
  <path class="grid" d="M70 30L690 30"/>
  <text class="t2" x="62" y="34" text-anchor="end">100%</text>
  <path class="grid" d="M70 76.4L690 76.4"/>
  <text class="t2" x="62" y="80.4" text-anchor="end">10%</text>
  <path class="grid" d="M70 122.8L690 122.8"/>
  <text class="t2" x="62" y="126.8" text-anchor="end">1%</text>
  <path class="grid" d="M70 169.2L690 169.2"/>
  <text class="t2" x="62" y="173.2" text-anchor="end">0.1%</text>
  <path class="grid" d="M70 215.6L690 215.6"/>
  <text class="t2" x="62" y="219.6" text-anchor="end">0.01%</text>
  <path class="grid" d="M70 262L690 262"/>
  <text class="t2" x="62" y="266" text-anchor="end">0.001%</text>
  <text class="t2" x="70" y="280" text-anchor="middle">0</text>
  <text class="t2" x="173.333" y="280" text-anchor="middle">5</text>
  <text class="t2" x="276.667" y="280" text-anchor="middle">10</text>
  <text class="t2" x="380" y="280" text-anchor="middle">15</text>
  <text class="t2" x="483.333" y="280" text-anchor="middle">20</text>
  <text class="t2" x="586.667" y="280" text-anchor="middle">25</text>
  <text class="t2" x="690" y="280" text-anchor="middle">30</text>
  <path class="axis" d="M70 262L690 262"/>
  <text class="t2" x="380" y="304" text-anchor="middle">k, requests at a server (waiting or in service)</text>
  <text class="t2" x="10" y="16">servers with at least k requests</text>
  <path class="s2" d="M70.0 30.0L90.7 32.1L111.3 34.2L132.0 36.4L152.7 38.5L173.3 40.6L194.0 42.7L214.7 44.9L235.3 47.0L256.0 49.1L276.7 51.2L297.3 53.4L318.0 55.5L338.7 57.6L359.3 59.7L380.0 61.8L400.7 64.0L421.3 66.1L442.0 68.2L462.7 70.3L483.3 72.5L504.0 74.6L524.7 76.7L545.3 78.8L566.0 81.0L586.7 83.1L607.3 85.2L628.0 87.3L648.7 89.4L669.3 91.6L690.0 93.7"/>
  <circle class="f2" cx="70" cy="30" r="3.5"/>
  <circle class="f2" cx="90.6667" cy="32.1231" r="3.5"/>
  <circle class="f2" cx="111.333" cy="34.2463" r="3.5"/>
  <circle class="f2" cx="132" cy="36.3694" r="3.5"/>
  <circle class="f2" cx="152.667" cy="38.4926" r="3.5"/>
  <circle class="f2" cx="173.333" cy="40.6157" r="3.5"/>
  <circle class="f2" cx="194" cy="42.7389" r="3.5"/>
  <circle class="f2" cx="214.667" cy="44.862" r="3.5"/>
  <circle class="f2" cx="235.333" cy="46.9852" r="3.5"/>
  <circle class="f2" cx="256" cy="49.1083" r="3.5"/>
  <circle class="f2" cx="276.667" cy="51.2315" r="3.5"/>
  <circle class="f2" cx="297.333" cy="53.3546" r="3.5"/>
  <circle class="f2" cx="318" cy="55.4778" r="3.5"/>
  <circle class="f2" cx="338.667" cy="57.6009" r="3.5"/>
  <circle class="f2" cx="359.333" cy="59.7241" r="3.5"/>
  <circle class="f2" cx="380" cy="61.8472" r="3.5"/>
  <circle class="f2" cx="400.667" cy="63.9704" r="3.5"/>
  <circle class="f2" cx="421.333" cy="66.0935" r="3.5"/>
  <circle class="f2" cx="442" cy="68.2167" r="3.5"/>
  <circle class="f2" cx="462.667" cy="70.3398" r="3.5"/>
  <circle class="f2" cx="483.333" cy="72.463" r="3.5"/>
  <circle class="f2" cx="504" cy="74.5861" r="3.5"/>
  <circle class="f2" cx="524.667" cy="76.7092" r="3.5"/>
  <circle class="f2" cx="545.333" cy="78.8324" r="3.5"/>
  <circle class="f2" cx="566" cy="80.9555" r="3.5"/>
  <circle class="f2" cx="586.667" cy="83.0787" r="3.5"/>
  <circle class="f2" cx="607.333" cy="85.2018" r="3.5"/>
  <circle class="f2" cx="628" cy="87.325" r="3.5"/>
  <circle class="f2" cx="648.667" cy="89.4481" r="3.5"/>
  <circle class="f2" cx="669.333" cy="91.5713" r="3.5"/>
  <circle class="f2" cx="690" cy="93.6944" r="3.5"/>
  <path class="s1" d="M70.0 30.0L90.7 32.1L111.3 36.4L132.0 44.9L152.7 61.8L173.3 95.8L194.0 163.8"/>
  <circle class="f1" cx="70" cy="30" r="3.5"/>
  <circle class="f1" cx="90.6667" cy="32.1231" r="3.5"/>
  <circle class="f1" cx="111.333" cy="36.3694" r="3.5"/>
  <circle class="f1" cx="132" cy="44.862" r="3.5"/>
  <circle class="f1" cx="152.667" cy="61.8472" r="3.5"/>
  <circle class="f1" cx="173.333" cy="95.8176" r="3.5"/>
  <circle class="f1" cx="194" cy="163.758" r="3.5"/>
  <text class="th" x="421.333" y="52.0935">one random server</text>
  <text class="th" x="206" y="168.759">shorter of two random queues</text>
</svg>
<figcaption>Servers at 90% load with random arrivals and service times, in the limit of many servers. With random choice the fraction holding at least <em>k</em> requests is 0.9<sup><em>k</em></sup>; with two choices it is 0.9<sup>2<sup><em>k</em></sup>−1</sup> (Vvedenskaya et al., 1996; Mitzenmacher, 1996). The mean number of requests per server falls from 9 to 2.4.</figcaption>
</figure>

Two choices remove most of the queueing, and unlike "always pick the least loaded" they do not stampede: many clients with the same slightly stale view would all send to the same instance.

| Policy | How it chooses | Good for |
|--------|---------------|----------|
| Round robin | Rotates through the instances | Uniform instances and request costs |
| Weighted round robin | Rotation proportional to weights, which may come from server-reported load | Mixed instance sizes; gradual traffic shifts |
| Least request / power of two choices (P2C) | Picks two instances at random and sends to the one with fewer outstanding requests | Variable request costs; Istio's default. Linkerd picks between two by recent latency instead; plain Envoy defaults to round robin |
| Ring hash / Maglev | [Consistent hashing](replication-strategies.html#which-nodes-hold-a-key) on a request key | Cache affinity and sticky sessions with minimal reshuffling when instances change |
| Zone-aware / locality | Prefers the caller's zone, spills over when it is unhealthy or overloaded | Lower latency and cross-zone cost |

gRPC deserves a specific note. HTTP/2 multiplexes every request over one long-lived connection, so a connection-level (L4) load balancer such as a plain `ClusterIP` pins each client to one backend. Use request-level balancing: a gRPC client with a headless Service and the `round_robin` policy (the default policy, `pick_first`, uses a single connection), an L7 proxy or mesh, or proxyless gRPC with xDS.

## Dynamic Configuration

Service discovery says *where* a service is. **Dynamic configuration** controls *how it behaves*: feature flags, timeouts, log levels, rate limits, routing weights. The goal is to change these at runtime without a redeploy. The same stores used for discovery (Consul KV, etcd, the Kubernetes API) often hold configuration too, because the problem is the same: get a change from one writer to every running instance quickly and consistently.

### Watch, Validate, Swap

Instances watch a key or prefix, validate each new value, and swap it in atomically. If validation fails, they keep the last known good value.

```mermaid
sequenceDiagram
    participant Op as Operator / CD pipeline
    participant KV as Config store
    participant I as Instance (x N)
    Op->>KV: CAS write config/payments (expect version 41)
    KV-->>Op: ok, version 42
    KV-->>I: watch fires (version 42)
    I->>I: parse and validate
    alt valid
        I->>I: atomically swap, report version 42
    else invalid
        I->>I: keep version 41, raise alert
    end
```

```python
# Watch a JSON config document in Consul KV; validate before swapping in.
import base64, json, logging, threading, time
import requests

log = logging.getLogger(__name__)

class DynamicConfig:
    def __init__(self, key, validate, consul="http://localhost:8500"):
        self.key, self.validate, self.consul = key, validate, consul
        self.current, self.version = {}, 0
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self):
        index = 0
        while True:
            try:
                r = requests.get(f"{self.consul}/v1/kv/{self.key}",
                                 params={"index": index, "wait": "55s"}, timeout=65)
                if r.status_code != 404:                  # 404: key not created yet, keep waiting
                    r.raise_for_status()
                new_index = int(r.headers["X-Consul-Index"])
                index = new_index if new_index >= index else 0
                if r.status_code == 404:
                    continue
                entry = r.json()[0]
                candidate = json.loads(base64.b64decode(entry["Value"]))
                self.validate(candidate)                  # raises on a bad config
                self.current, self.version = candidate, entry["ModifyIndex"]  # atomic rebind
            except Exception as exc:
                log.warning("config %s rejected or unavailable: %s", self.key, exc)  # keep last known good
                time.sleep(1)                             # do not spin while Consul is down

    def get(self, name, default=None):
        return self.current.get(name, default)
```

On Kubernetes, the usual equivalent is a **ConfigMap** mounted as a volume. The kubelet updates the mounted files after a delay of up to about a minute by default (its sync period plus cache TTL), and the application watches the files. ConfigMaps consumed as environment variables or through `subPath` mounts are **not** updated; those require a pod restart, which tools such as Reloader automate by rolling the Deployment.

### Making Config Changes Safe

Pushing configuration to a whole fleet at once is a deployment without a deployment's safeguards. The same precautions apply:

- **Versioned, compare-and-set writes.** Use etcd transactions on `mod_revision` or Consul's `?cas=<index>` so two operators cannot silently overwrite each other, and have each instance report the version it is running.
- **Validate before applying.** Validate against a schema in CI and again inside each instance before swapping, and keep the last known good value. A bad value pushed everywhere at once is a fleet-wide outage.
- **Roll out in stages.** Instant propagation to 100% of instances removes the blast-radius limit a phased deployment provides. Scope configuration by deployment ring (canary, then 10%, then everyone), or put risky changes behind a percentage-based flag.
- **Make reloads idempotent and non-disruptive.** Reapplying the same value should do nothing, and a change that rebuilds a connection pool must drain in-flight work first.
- **Audit and roll back.** Keep a history of who changed what and when, and make returning to the previous version a single action.

Feature-flag platforms (LaunchDarkly, Unleash, Flagsmith, flagd) add targeting, percentage rollouts, and audit logs on top of this basic watch mechanism. **OpenFeature**, a CNCF incubating project, standardizes the SDK API so application code is not tied to one vendor.

## One Problem Seen Twice

Service discovery and dynamic configuration are the same problem seen twice: delivering a small, frequently changing piece of authoritative state (an address set or a config value) from a consistent store to a large fleet of consumers, quickly, while tolerating the store being briefly unreachable. The same three habits serve both. Watch instead of polling, keep the last known good copy, and never let the store be a dependency of the request path.

## See also

- [Failure Detection & Gossip](failure-detection.html): heartbeats, phi-accrual detection, and the SWIM protocol Consul uses
- [Resilience Patterns](resilience-patterns.html): probe design, timeouts, retries and circuit breakers
- [Microservices](microservices-and-event-driven.html#service-mesh): API gateways and service meshes
- [Kubernetes Networking](../technology/kubernetes/fundamentals-networking.html): Services, EndpointSlices, DNS and Ingress
