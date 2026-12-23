---
layout: docs
title: "Docker: Production Patterns"
description: "What changes when containers leave the laptop: limits, health-gated rollouts, secrets, network segmentation and logging in Compose, then the same on a Swarm cluster, with two reference architectures."
permalink: /docs/technology/docker/advanced.html
---

This page covers what changes when containers move from a laptop to production: replication, resource governance, health-gated rolling updates, secrets, network segmentation, and logging, expressed first with **Docker Compose** and then across a cluster with **Docker Swarm**. It closes with two reference architectures (a microservices storefront and an ML model-serving platform) and guidance on when to move to Kubernetes. It assumes familiarity with images, Dockerfiles, and Compose. Multi-container patterns (sidecar, ambassador, init) and image hardening are on [Design Patterns](docker-design-patterns.html); alternative runtimes (gVisor, Kata, Firecracker, WebAssembly) are on [Container Runtimes](../container-runtimes.html).

## What Production Adds

The image that runs in production is the same artifact that ran in CI. What differs is everything around it:

| Concern | Failure it prevents | Compose / Swarm mechanism |
|---------|---------------------|---------------------------|
| Replication | One crash takes the service down | `deploy.replicas`, Swarm scheduling |
| Resource governance | One service starves its neighbors, or the host OOM-kills the wrong process | `deploy.resources.limits` and `reservations` |
| Health checking | Traffic sent to a process that is up but not working | `healthcheck`, `depends_on: service_healthy` |
| Zero-downtime updates | Deploys cause outages; bad versions stay live | `update_config`, `rollback_config` (Swarm) |
| Secret management | Credentials leaked through images, `docker inspect`, or logs | `secrets:` mounted under `/run/secrets` |
| Network segmentation | A compromised front end reaches the database | Multiple networks, `internal: true` |
| Log management | Unbounded log files fill the disk | Logging driver with rotation |

## Reference Architectures

Most containerized systems follow one of a few shapes, and the shape determines which concerns dominate.

The common ones are **microservices** behind a gateway, a **worker pool** draining a queue, a **stateless web tier** behind a load balancer, and **batch jobs** that run to completion. The first contains most of the others:

```mermaid
flowchart TB
    Internet((Internet)) --> GW["API gateway<br/>(replicated)"]
    subgraph frontend["frontend network"]
        GW
    end
    subgraph backend["backend network (internal: no external route)"]
        P["product service<br/>(N replicas)"]
        O["order service<br/>(N replicas)"]
        C[("Redis cache")]
        PDB[("product DB")]
        ODB[("order DB")]
        K[("Kafka")]
        W["workers<br/>(consume events)"]
    end
    GW --> P
    GW --> O
    P --> C
    P --> PDB
    O --> ODB
    O -->|order events| K
    K --> W
```

The gateway is the only service attached to the public network. Everything else, including every data store, sits on an internal network with no route to or from the outside.

## Compose in Production

Compose files are the usual deployment descriptor for single-host production and, through `docker stack deploy`, for Swarm. The same format covers both, but the two consumers honor different parts of it.

### What each tool honors

| Compose key | `docker compose up` (single host) | `docker stack deploy` (Swarm) |
|-------------|-----------------------------------|-------------------------------|
| `deploy.replicas` | Yes (runs N containers) | Yes |
| `deploy.resources` (limits, reservations, GPU devices) | Yes | Yes |
| `deploy.update_config`, `rollback_config` | Ignored | Yes |
| `deploy.placement` | Ignored | Yes |
| `depends_on` | Yes (with conditions) | Ignored: services must tolerate dependencies starting in any order |
| `build:` | Yes | Ignored: images must come from a registry |
| `secrets:` | From a file or environment variable, bind-mounted | Swarm secrets (`external: true`) or files |
| `healthcheck` | Yes | Yes (also gates rolling updates) |

The top-level `version:` key is obsolete: current Compose ignores it and warns. Omit it.

### Structuring files per environment

Keep one base file and layer environment-specific differences on top:

```bash
# compose.yaml holds the service graph; compose.prod.yaml adds limits, replicas, logging
docker compose -f compose.yaml -f compose.prod.yaml up -d --wait
```

Later files override or extend earlier ones key by key. `--wait` blocks until services are running and healthy, which makes the command usable as a deployment step. Other structuring features: `include:` pulls in another project's Compose file (with its own relative paths), and `profiles:` marks optional services (debug tools, one-off admin jobs) that start only when their profile is enabled.

### Replicas, resources, and update policy

```yaml
services:
  product-service:
    image: registry.example.com/product-service:${VERSION:?set VERSION}
    deploy:
      replicas: 5
      resources:
        limits:
          cpus: "2"
          memory: 2G
        reservations:
          cpus: "0.5"
          memory: 1G
      update_config:
        parallelism: 2            # replace 2 replicas per batch
        delay: 10s                # pause between batches
        monitor: 30s              # a task that dies this soon after starting counts as failed
        failure_action: rollback
        order: start-first        # start new task before stopping the old one
      restart_policy:
        condition: on-failure
        max_attempts: 3
```

- **Limits vs. reservations.** A *limit* is enforced by the kernel through cgroups: CPU above it is throttled, and memory above it gets the container OOM-killed. A *reservation* is used by the Swarm scheduler to place the task only on a node with that much unreserved capacity. Set memory limits on every service; a service without one can exhaust the host. The two limits fail differently: memory kills, CPU stalls.

<figure class="fig">
<svg viewBox="0 0 720 242" role="img" aria-label="CPU bandwidth control. Eight busy threads under a limit of 2 CPUs spend the 200 ms quota in the first 25 ms of each 100 ms period and are then stopped for 75 ms.">
  <defs><marker id="pa1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <path class="axis dash" d="M92 26V178"/>
  <text class="t2" x="92.0" y="196" text-anchor="middle">0</text>
  <path class="grid" d="M192 26V178"/>
  <text class="t2" x="192.0" y="196" text-anchor="middle">50</text>
  <path class="axis dash" d="M292 26V178"/>
  <text class="t2" x="292.0" y="196" text-anchor="middle">100</text>
  <path class="grid" d="M392 26V178"/>
  <text class="t2" x="392.0" y="196" text-anchor="middle">150</text>
  <path class="axis dash" d="M492 26V178"/>
  <text class="t2" x="492.0" y="196" text-anchor="middle">200</text>
  <path class="grid" d="M592 26V178"/>
  <text class="t2" x="592.0" y="196" text-anchor="middle">250</text>
  <path class="axis dash" d="M692 26V178"/>
  <text class="t2" x="692.0" y="196" text-anchor="middle">300</text>
  <text class="t2" x="392" y="216" text-anchor="middle">wall-clock time (ms)</text>
  <text class="th" x="14" y="18">8 threads, --cpus 2, period 100 ms</text>
  <text class="t2" x="82" y="42" text-anchor="end">thread 1</text>
  <rect class="f1" x="92.0" y="30" width="50.0" height="14" rx="1"/>
  <rect class="f1" x="292.0" y="30" width="50.0" height="14" rx="1"/>
  <rect class="f1" x="492.0" y="30" width="50.0" height="14" rx="1"/>
  <text class="t2" x="82" y="60" text-anchor="end">thread 2</text>
  <rect class="f1" x="92.0" y="48" width="50.0" height="14" rx="1"/>
  <rect class="f1" x="292.0" y="48" width="50.0" height="14" rx="1"/>
  <rect class="f1" x="492.0" y="48" width="50.0" height="14" rx="1"/>
  <text class="t2" x="82" y="78" text-anchor="end">thread 3</text>
  <rect class="f1" x="92.0" y="66" width="50.0" height="14" rx="1"/>
  <rect class="f1" x="292.0" y="66" width="50.0" height="14" rx="1"/>
  <rect class="f1" x="492.0" y="66" width="50.0" height="14" rx="1"/>
  <text class="t2" x="82" y="96" text-anchor="end">thread 4</text>
  <rect class="f1" x="92.0" y="84" width="50.0" height="14" rx="1"/>
  <rect class="f1" x="292.0" y="84" width="50.0" height="14" rx="1"/>
  <rect class="f1" x="492.0" y="84" width="50.0" height="14" rx="1"/>
  <text class="t2" x="82" y="114" text-anchor="end">thread 5</text>
  <rect class="f1" x="92.0" y="102" width="50.0" height="14" rx="1"/>
  <rect class="f1" x="292.0" y="102" width="50.0" height="14" rx="1"/>
  <rect class="f1" x="492.0" y="102" width="50.0" height="14" rx="1"/>
  <text class="t2" x="82" y="132" text-anchor="end">thread 6</text>
  <rect class="f1" x="92.0" y="120" width="50.0" height="14" rx="1"/>
  <rect class="f1" x="292.0" y="120" width="50.0" height="14" rx="1"/>
  <rect class="f1" x="492.0" y="120" width="50.0" height="14" rx="1"/>
  <text class="t2" x="82" y="150" text-anchor="end">thread 7</text>
  <rect class="f1" x="92.0" y="138" width="50.0" height="14" rx="1"/>
  <rect class="f1" x="292.0" y="138" width="50.0" height="14" rx="1"/>
  <rect class="f1" x="492.0" y="138" width="50.0" height="14" rx="1"/>
  <text class="t2" x="82" y="168" text-anchor="end">thread 8</text>
  <rect class="f1" x="92.0" y="156" width="50.0" height="14" rx="1"/>
  <rect class="f1" x="292.0" y="156" width="50.0" height="14" rx="1"/>
  <rect class="f1" x="492.0" y="156" width="50.0" height="14" rx="1"/>
  <text class="t2" x="217.0" y="107" text-anchor="middle">throttled 75 ms</text>
  <text class="t2" x="417.0" y="107" text-anchor="middle">throttled 75 ms</text>
  <text class="t2" x="617.0" y="107" text-anchor="middle">throttled 75 ms</text>
  <text class="t2" x="14" y="232">8 threads x 25 ms = 200 ms of CPU, the whole quota for the period</text>
</svg>
<figcaption>Why a service can be slow while its average CPU looks fine. The limit is a time budget per 100 ms period, not a set of cores. A request that arrives just after the quota runs out waits up to 75 ms. Check <code>nr_throttled</code> in <code>/sys/fs/cgroup/cpu.stat</code>, and size thread pools to the limit rather than to the host's core count.</figcaption>
</figure>

- **`start-first` vs. `stop-first`.** `start-first` briefly runs old and new tasks side by side, so capacity never drops, at the cost of headroom during the rollout. `stop-first` (the default) needs no spare capacity but removes a batch before its replacements are ready. Services that bind a fixed host port in `mode: host` must use `stop-first`.
- **`${VERSION:?...}`** makes the deploy fail if the variable is unset, rather than silently pulling an empty or `latest` tag. Deploying by digest (`image: repo/app@sha256:...`) is stricter still.

The same limits apply to single containers: `docker run --memory 1g --memory-reservation 750m --cpus 2 --pids-limit 256 my-app`.

### Health checks gate the rollout

A rolling update is only as safe as the signal that a new replica works. A health check provides that signal:

```yaml
services:
  product-service:
    healthcheck:
      test: ["CMD", "/app/healthcheck"]    # or ["CMD", "curl", "-fsS", "http://localhost:8080/healthz"]
      interval: 10s
      timeout: 3s
      retries: 3
      start_period: 40s        # failures during startup do not count
      start_interval: 2s       # probe quickly during start_period
```

The check runs *inside* the container, so the command must exist in the image. Minimal and distroless images usually lack `curl`; ship a small health-check binary or a subcommand of the application itself. Kubernetes ignores the image's `HEALTHCHECK` and uses its own liveness, readiness, and startup probes.

### Secrets and network segmentation

Secrets are mounted as files under `/run/secrets/<name>` (in-memory under Swarm) rather than passed as environment variables, which appear in `docker inspect`, crash dumps, and child processes. Many official images accept a `*_FILE` variant of their configuration variables:

```yaml
services:
  product-db:
    image: postgres:18
    environment:
      POSTGRES_PASSWORD_FILE: /run/secrets/db_password
    secrets: [db_password]

secrets:
  db_password:
    external: true    # Swarm: created with `docker secret create db_password -`
    # single host alternative:  file: ./secrets/db_password.txt
```

Segmentation puts public-facing services on one network and data stores on another marked `internal: true`, which has no gateway to the outside: a database there cannot be reached from the internet even if a port is misconfigured, and a compromised service on it cannot open outbound connections.

```yaml
networks:
  frontend:
    driver: overlay
    driver_opts:
      encrypted: "true"   # IPsec between Swarm nodes
  backend:
    driver: overlay
    driver_opts:
      encrypted: "true"
    internal: true
```

On a single host, drop the `driver` and `driver_opts` lines and the same file creates bridge networks. [Networking](docker-networking.html#network-security) covers the underlying mechanics and firewall integration.

### Logging

The default `json-file` logging driver does not rotate logs, so a chatty container can fill the host's disk. Configure rotation daemon-wide in `/etc/docker/daemon.json` (applies to containers created afterwards):

```json
{
  "log-driver": "local",
  "log-opts": { "max-size": "10m", "max-file": "5" }
}
```

The `local` driver stores compressed, rotated logs and still supports `docker logs`. For centralized logging, either ship from the host (an agent reading container logs) or use a driver such as `fluentd`, `gelf`, `syslog`, or `awslogs` per service with `logging:` in Compose. Applications should log to stdout/stderr, not to files inside the container.

### GPUs

Compose reserves GPUs through the device-reservation syntax (requires the NVIDIA Container Toolkit on the host):

```yaml
services:
  inference:
    image: registry.example.com/model-server:2.1.0
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1            # or: device_ids: ["0"]
              capabilities: [gpu]
```

## Docker Swarm

Swarm mode is Docker Engine's built-in orchestrator. `docker swarm init` turns an Engine into a cluster manager; other hosts join as managers or workers; and services, stacks, secrets, configs, and overlay networks become cluster-wide objects. Swarm remains part of Docker Engine and still receives fixes, including security ones: Engine 29.9.3 (November 2026) repaired encrypted overlays that silently lost encryption after a `firewalld` reload (CVE-2026-115538), so keep Swarm nodes at least that current. New orchestration work in the wider ecosystem is built for Kubernetes.

```bash
docker swarm init --advertise-addr 10.0.0.11                 # first manager
docker swarm join-token worker                               # prints the join command
docker swarm join --token <token> 10.0.0.11:2377             # on each worker
docker node ls
docker service create --name web --replicas 3 -p 80:80 nginx:1.30
docker service scale web=5
```

### Cluster topology: managers and workers

**Managers** hold the cluster state in a Raft-replicated store and make scheduling decisions; **workers** run tasks. Managers can also run workloads, but in production they are usually drained (`docker node update --availability drain <manager>`) so application load cannot destabilize the control plane.

Raft needs a **quorum**, a strict majority of managers, to change cluster state. With $2m+1$ managers the cluster tolerates $m$ manager failures:

| Managers | Quorum | Manager failures tolerated |
|----------|--------|----------------------------|
| 1 | 1 | 0 |
| 3 | 2 | 1 |
| 5 | 3 | 2 |
| 7 | 4 | 3 |

<figure class="fig">
<svg viewBox="0 0 720 226" role="img" aria-label="Three manager layouts after losing one zone. Three managers in three zones keep two of three and have quorum. Four managers in two zones keep two of four and lose quorum. Five managers in three zones keep three of five and have quorum.">
  <defs><marker id="pa2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="12" y="20">3 managers, 3 zones</text>
  <rect class="axis dash" x="8.0" y="32" width="69.3" height="130" rx="6"/>
  <text class="t2" x="42.7" y="154" text-anchor="middle">a, down</text>
  <circle class="axis dash" cx="42.7" cy="70" r="15"/>
  <path class="s2" d="M36.7 64L48.7 76M48.7 64L36.7 76"/>
  <rect class="box" x="85.3" y="32" width="69.3" height="130" rx="6"/>
  <text class="t2" x="120.0" y="154" text-anchor="middle">zone b</text>
  <circle class="w1" cx="120.0" cy="70" r="15"/>
  <text class="th" x="120.0" y="75" text-anchor="middle">M</text>
  <rect class="box" x="162.7" y="32" width="69.3" height="130" rx="6"/>
  <text class="t2" x="197.4" y="154" text-anchor="middle">zone c</text>
  <circle class="w1" cx="197.4" cy="70" r="15"/>
  <text class="th" x="197.4" y="75" text-anchor="middle">M</text>
  <text class="th" x="120" y="190" text-anchor="middle">2 of 3 left: quorum holds</text>
  <text class="t2" x="120" y="210" text-anchor="middle">deploys and rescheduling continue</text>
  <text class="th" x="252" y="20">4 managers, 2 zones</text>
  <rect class="axis dash" x="248.0" y="32" width="108.0" height="130" rx="6"/>
  <text class="t2" x="302.0" y="154" text-anchor="middle">a, down</text>
  <circle class="axis dash" cx="302.0" cy="70" r="15"/>
  <path class="s2" d="M296.0 64L308.0 76M308.0 64L296.0 76"/>
  <circle class="axis dash" cx="302.0" cy="112" r="15"/>
  <path class="s2" d="M296.0 106L308.0 118M308.0 106L296.0 118"/>
  <rect class="box" x="364.0" y="32" width="108.0" height="130" rx="6"/>
  <text class="t2" x="418.0" y="154" text-anchor="middle">zone b</text>
  <circle class="w1" cx="418.0" cy="70" r="15"/>
  <text class="th" x="418.0" y="75" text-anchor="middle">M</text>
  <circle class="w1" cx="418.0" cy="112" r="15"/>
  <text class="th" x="418.0" y="117" text-anchor="middle">M</text>
  <text class="th" x="360" y="190" text-anchor="middle">2 of 4 left: no quorum</text>
  <text class="t2" x="360" y="210" text-anchor="middle">deploys and rescheduling stop</text>
  <text class="th" x="492" y="20">5 managers, 3 zones</text>
  <rect class="axis dash" x="488.0" y="32" width="69.3" height="130" rx="6"/>
  <text class="t2" x="522.7" y="154" text-anchor="middle">a, down</text>
  <circle class="axis dash" cx="522.7" cy="70" r="15"/>
  <path class="s2" d="M516.7 64L528.7 76M528.7 64L516.7 76"/>
  <circle class="axis dash" cx="522.7" cy="112" r="15"/>
  <path class="s2" d="M516.7 106L528.7 118M528.7 106L516.7 118"/>
  <rect class="box" x="565.3" y="32" width="69.3" height="130" rx="6"/>
  <text class="t2" x="600.0" y="154" text-anchor="middle">zone b</text>
  <circle class="w1" cx="600.0" cy="70" r="15"/>
  <text class="th" x="600.0" y="75" text-anchor="middle">M</text>
  <circle class="w1" cx="600.0" cy="112" r="15"/>
  <text class="th" x="600.0" y="117" text-anchor="middle">M</text>
  <rect class="box" x="642.7" y="32" width="69.3" height="130" rx="6"/>
  <text class="t2" x="677.4" y="154" text-anchor="middle">zone c</text>
  <circle class="w1" cx="677.4" cy="70" r="15"/>
  <text class="th" x="677.4" y="75" text-anchor="middle">M</text>
  <text class="th" x="600" y="190" text-anchor="middle">3 of 5 left: quorum holds</text>
  <text class="t2" x="600" y="210" text-anchor="middle">deploys and rescheduling continue</text>
</svg>
<figcaption>Losing zone a in three layouts. The fourth manager buys nothing: the quorum rises to 3, and in a 2 + 2 split losing either zone loses it.</figcaption>
</figure>

An even count adds failure points without adding tolerance: 4 managers need 3 for quorum, so they tolerate only 1 failure, the same as 3. Use 3 or 5 managers spread across failure domains; beyond that, Raft replication overhead grows with no practical gain. If quorum is lost, running tasks keep running, but no changes (deploys, rescheduling after failures) are possible until quorum is restored or the cluster is recovered with `docker swarm init --force-new-cluster` on a surviving manager.

### Overlay networking and the routing mesh

Overlay networks span all nodes: a task on one node reaches a task on another by service name, with traffic tunneled in VXLAN and optionally encrypted with IPsec. Each service name resolves to a virtual IP that load-balances across its healthy tasks. The underlay details (ports 2377, 7946, 4789, MTU) are on [Networking](docker-networking.html#multi-host-networking-with-overlay).

A published port uses the **ingress routing mesh** by default: every node listens on the port and forwards each connection to a healthy task on any node through IPVS. An external load balancer can therefore target all nodes without knowing where the tasks run.

```mermaid
flowchart LR
    LB["External load balancer"] --> N1["node 1 :80"]
    LB --> N2["node 2 :80"]
    LB --> N3["node 3 :80"]
    N1 -->|IPVS via ingress overlay| T1["task on node 2"]
    N1 --> T2["task on node 3"]
    N2 --> T1
    N3 --> T2
```

The mesh adds a hop and replaces the client's source address with an internal one. When a service needs the real client IP, or the extra hop matters, publish in **host mode** instead: only nodes running a task listen, and each task binds the host port directly (so run at most one task per node, typically as a `mode: global` service).

```yaml
    ports:
      - target: 80
        published: 80
        protocol: tcp
        mode: host
```

### Rolling updates and rollback

`docker service update` (or re-running `docker stack deploy` with a new image) replaces tasks in batches according to `update_config`:

<figure class="fig">
<svg viewBox="0 0 720 398" role="img" aria-label="Ready replicas over time during a rolling update of six replicas, computed for three configurations.">
  <defs><marker id="pa3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="44" y="24">stop-first, with health check</text>
  <text class="t2" x="706" y="24" text-anchor="end">lowest 4 ready, peak 6 running, done at 86 s</text>
  <path class="axis" d="M44 112H706"/>
  <text class="t2" x="36" y="116" text-anchor="end">0</text>
  <path class="grid" d="M44 86H706"/>
  <text class="t2" x="36" y="90" text-anchor="end">2</text>
  <path class="grid" d="M44 60H706"/>
  <text class="t2" x="36" y="64" text-anchor="end">4</text>
  <path class="grid" d="M44 34H706"/>
  <text class="t2" x="36" y="38" text-anchor="end">6</text>
  <path class="s2" d="M44 34H44V60H56.8V60H184.8V34H248.8V60H261.6V60H389.6V34H453.6V60H466.4V60H594.4V34H706"/>
  <text class="th" x="44" y="146">start-first, with health check</text>
  <text class="t2" x="706" y="146" text-anchor="end">lowest 6 ready, peak 8 running, done at 80 s</text>
  <path class="axis" d="M44 234H706"/>
  <text class="t2" x="36" y="238" text-anchor="end">0</text>
  <path class="grid" d="M44 208H706"/>
  <text class="t2" x="36" y="212" text-anchor="end">2</text>
  <path class="grid" d="M44 182H706"/>
  <text class="t2" x="36" y="186" text-anchor="end">4</text>
  <path class="grid" d="M44 156H706"/>
  <text class="t2" x="36" y="160" text-anchor="end">6</text>
  <path class="s1" d="M44 156H44V156H172V156H184.8V156H236V156H364V156H376.8V156H428V156H556V156H568.8V156H706"/>
  <text class="th" x="44" y="268">start-first, no health check</text>
  <text class="t2" x="706" y="268" text-anchor="end">lowest 2 ready, peak 8 running, done at 20 s</text>
  <path class="axis" d="M44 356H706"/>
  <text class="t2" x="36" y="360" text-anchor="end">0</text>
  <path class="grid" d="M44 330H706"/>
  <text class="t2" x="36" y="334" text-anchor="end">2</text>
  <path class="grid" d="M44 304H706"/>
  <text class="t2" x="36" y="308" text-anchor="end">4</text>
  <path class="grid" d="M44 278H706"/>
  <text class="t2" x="36" y="282" text-anchor="end">6</text>
  <path class="s2" d="M44 278H44V304H56.8V304H108V330H120.8V330H172V330H184.8V330H236V304H300V278H706"/>
  <text class="t2" x="44.0" y="374" text-anchor="middle">0</text>
  <text class="t2" x="172.0" y="374" text-anchor="middle">20</text>
  <text class="t2" x="300.0" y="374" text-anchor="middle">40</text>
  <text class="t2" x="428.0" y="374" text-anchor="middle">60</text>
  <text class="t2" x="556.0" y="374" text-anchor="middle">80</text>
  <text class="t2" x="684.0" y="374" text-anchor="middle">100</text>
  <text class="t2" x="375" y="390" text-anchor="middle">seconds since docker stack deploy</text>
</svg>
<figcaption>Replicas able to serve during an update with <code>parallelism: 2</code>, <code>delay: 10s</code>, six replicas, a 20 s application startup and a 2 s stop. Computed from SwarmKit's update loop. Without a health check Swarm treats a started process as ready, so <code>start-first</code> removes the old replicas while the new ones are still booting.</figcaption>
</figure>

Internally the updater runs `parallelism` workers. Each takes one task, replaces it, waits for the replacement to reach the running state (which, with a health check, means *healthy*), sleeps for `delay`, and takes the next. `monitor` does not slow this down: it is how long after starting a task's death still counts against the rollout.

A task counts as failed if it never becomes healthy, or if it dies within the `monitor` window after it starts running (5 s by default, which is too short to catch a leak or a crash on the first real request). `max_failure_ratio` (default 0) sets how many failures are tolerated before `failure_action` triggers.

### A production stack

Placement constraints pin tasks to suitable nodes; placement preferences spread them across failure domains:

```yaml
# stack.yml  ->  docker stack deploy -c stack.yml shop
services:
  web:
    image: registry.example.com/web:${VERSION:?}
    deploy:
      replicas: 6
      placement:
        constraints: [node.role == worker]
        preferences:
          - spread: node.labels.zone      # balance across zones
      update_config:
        parallelism: 2
        delay: 15s
        monitor: 30s
        order: start-first
        failure_action: rollback
      rollback_config:
        parallelism: 0                    # 0 = roll back all tasks at once
        order: stop-first
      resources:
        limits: { cpus: "1", memory: 512M }
    networks: [frontend, backend]

  db:
    image: postgres:18
    deploy:
      replicas: 1
      placement:
        constraints: [node.labels.storage == ssd]
    environment:
      POSTGRES_PASSWORD_FILE: /run/secrets/db_password
    secrets: [db_password]
    volumes:
      - db-data:/var/lib/postgresql       # PostgreSQL 18+ image layout
    networks: [backend]

networks:
  frontend:
    driver: overlay
    driver_opts: { encrypted: "true" }
  backend:
    driver: overlay
    driver_opts: { encrypted: "true" }
    internal: true

volumes:
  db-data:

secrets:
  db_password:
    external: true
```

The database is pinned to one labeled node because a `local` volume exists only on the node that created it. Swarm has no built-in replicated storage; stateful services need either node pinning, a volume plugin backed by shared storage, or (commonly) a managed database outside the cluster.

Day-to-day operations:

```bash
docker node update --label-add zone=a --label-add storage=ssd node-3
docker stack deploy -c stack.yml shop               # create or update the stack
docker service ps shop_web                          # task-level rollout progress
docker service update --image registry.example.com/web:2.4.0 shop_web
docker service rollback shop_web                    # revert to the previous spec
docker node update --availability drain node-5      # move tasks off for maintenance
```

Swarm secrets are stored encrypted in the Raft log, sent only to nodes running a service that uses them, and mounted into containers on an in-memory filesystem.

### Swarm vs. Kubernetes

| Factor | Docker Swarm | Kubernetes |
|--------|--------------|------------|
| Setup | Built into Docker Engine; a cluster in minutes | Separate distribution (managed EKS/GKE/AKS, k3s, kubeadm) |
| Configuration | Compose files | Kubernetes manifests, Helm, Kustomize |
| Learning curve | Small | Large |
| Scheduling | Constraints, preferences, replicated or global | Affinity/anti-affinity, taints, topology spread, priorities, custom schedulers |
| Autoscaling | None built in | Horizontal/vertical Pod autoscaling, cluster autoscaling (Cluster Autoscaler, Karpenter) |
| Storage | Volume plugins | CSI drivers, dynamic provisioning, StatefulSets |
| Extensibility | Limited | CRDs and operators, service meshes, GitOps tooling |
| Ecosystem and managed offerings | Small | Very large; every major cloud |
| Good fit | Small teams, a handful of nodes, Compose-centric workflows | Large fleets, multi-team platforms, complex scheduling |

## Reference Architecture: Microservices Storefront

The stack below expresses the microservices diagram above as one Swarm stack: a gateway on the public network, independently scaled services each with its own database (database-per-service), a cache, and Kafka for asynchronous order events. It is illustrative; production data stores are frequently managed services rather than containers in the cluster.

```yaml
# stack.production.yml  ->  docker stack deploy -c stack.production.yml shop
services:
  gateway:
    image: registry.example.com/api-gateway:${VERSION:?}
    ports:
      - "443:8443"
    deploy:
      replicas: 3
      resources:
        limits: { cpus: "2", memory: 1G }
      update_config: { parallelism: 1, order: start-first, failure_action: rollback }
    secrets: [jwt_key]
    environment:
      JWT_KEY_FILE: /run/secrets/jwt_key
    networks: [frontend, backend]

  product-service:
    image: registry.example.com/product-service:${VERSION:?}
    deploy:
      replicas: 5
      resources:
        limits: { cpus: "1", memory: 512M }
      update_config: { parallelism: 2, delay: 10s, failure_action: rollback }
    environment:
      DB_HOST: product-db
      CACHE_HOST: redis
    networks: [backend]

  order-service:
    image: registry.example.com/order-service:${VERSION:?}
    deploy:
      replicas: 3
      resources:
        limits: { cpus: "1", memory: 512M }
    environment:
      DB_HOST: order-db
      KAFKA_BOOTSTRAP_SERVERS: kafka:9092
    networks: [backend]

  product-db:
    image: postgres:18
    deploy:
      placement: { constraints: [node.labels.db == product] }
    environment:
      POSTGRES_PASSWORD_FILE: /run/secrets/product_db_password
    secrets: [product_db_password]
    volumes: [product-data:/var/lib/postgresql]
    networks: [backend]

  order-db:
    image: postgres:18
    deploy:
      placement: { constraints: [node.labels.db == order] }
    environment:
      POSTGRES_PASSWORD_FILE: /run/secrets/order_db_password
    secrets: [order_db_password]
    volumes: [order-data:/var/lib/postgresql]
    networks: [backend]

  redis:
    image: redis:8-alpine
    command: ["redis-server", "--maxmemory", "1gb", "--maxmemory-policy", "allkeys-lru"]
    networks: [backend]

  # Single-node Kafka in KRaft mode (Kafka 4.x has no ZooKeeper)
  kafka:
    image: apache/kafka:4.4.0
    deploy:
      placement: { constraints: [node.labels.kafka == true] }
    environment:
      KAFKA_NODE_ID: 1
      KAFKA_PROCESS_ROLES: broker,controller
      KAFKA_LISTENERS: PLAINTEXT://:9092,CONTROLLER://:9093
      KAFKA_ADVERTISED_LISTENERS: PLAINTEXT://kafka:9092
      KAFKA_CONTROLLER_LISTENER_NAMES: CONTROLLER
      KAFKA_LISTENER_SECURITY_PROTOCOL_MAP: CONTROLLER:PLAINTEXT,PLAINTEXT:PLAINTEXT
      KAFKA_CONTROLLER_QUORUM_VOTERS: 1@kafka:9093
      KAFKA_OFFSETS_TOPIC_REPLICATION_FACTOR: 1
      KAFKA_LOG_DIRS: /var/lib/kafka/data
    volumes: [kafka-data:/var/lib/kafka/data]
    networks: [backend]

networks:
  frontend:
    driver: overlay
    driver_opts: { encrypted: "true" }
  backend:
    driver: overlay
    driver_opts: { encrypted: "true" }
    internal: true

volumes:
  product-data:
  order-data:
  kafka-data:

secrets:
  jwt_key:
    external: true
  product_db_password:
    external: true
  order_db_password:
    external: true
```

Design points:

- **Only the gateway publishes a port** and joins `frontend`; every data store is on the internal `backend` network.
- **Separate credentials per database**, so a compromise of one service does not expose the other's data.
- **No `depends_on`.** Swarm ignores it, so each service must retry its connections at startup; this is also what makes it survive a dependency restarting later.
- **Stateful services are pinned** to labeled nodes because their volumes are node-local.
- **Kafka 4.x runs in KRaft mode.** ZooKeeper support was removed in Kafka 4.0; older examples with a `zookeeper` service do not work with current images. A production cluster runs three or more brokers with replication factor 3.

As a system like this grows, the usual pressure points are autoscaling on custom metrics, per-request traffic policy (canaries, retries, mTLS between services), and operators for stateful components, which is typically when teams move it to Kubernetes.

## Reference Architecture: ML Model Serving

Model serving is a long-running, replicated, health-checked **service**; training is a **batch job** that requests accelerators, runs to completion, and exits. The two halves use containers differently.

### Serving image

A multi-stage build compiles dependencies in a builder stage and copies only the virtual environment into a slim, non-root runtime image:

```dockerfile
# syntax=docker/dockerfile:1
FROM python:3.13-slim AS builder
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential \
 && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements.txt

FROM python:3.13-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --system --uid 10001 --create-home ml
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1
WORKDIR /app
COPY --chown=ml:ml src/ ./src/
USER ml

# Uses only the standard library, so no curl is needed in the image
HEALTHCHECK --interval=15s --timeout=3s --start-period=60s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=2)"]

EXPOSE 8080
CMD ["gunicorn", "--bind", "0.0.0.0:8080", "--workers", "2", "--timeout", "120", "src.app:app"]
```

Model weights are deliberately not copied into the image. Multi-gigabyte weights make every image push and pull slow and couple model releases to code releases; they are usually mounted from a volume or object storage at startup, or distributed as separate OCI artifacts. Large-language-model serving typically uses a purpose-built server image (vLLM, TensorRT-LLM, llama.cpp) instead of a custom web app, with the same service concerns: GPU reservation, readiness gated on the model being loaded, and long start periods.

### Training job

Training is expressed as a run-to-completion job. GPU scheduling, per-job resource requests, and retry limits are the reason this is usually a Kubernetes `Job` rather than a Swarm service:

```yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: train-model
spec:
  backoffLimit: 2                      # retries before the Job is marked failed
  ttlSecondsAfterFinished: 86400       # clean up a day after completion
  template:
    spec:
      restartPolicy: Never
      nodeSelector:
        nvidia.com/gpu.product: NVIDIA-H100-80GB-HBM3   # label set by GPU feature discovery
      containers:
        - name: train
          image: registry.example.com/ml-training:3.2.0
          args: ["--epochs=100", "--batch-size=64", "--lr=0.001"]
          resources:
            requests: { cpu: "8", memory: 64Gi }
            limits: { nvidia.com/gpu: 2, memory: 64Gi }
          volumeMounts:
            - { name: dataset, mountPath: /data, readOnly: true }
            - { name: output,  mountPath: /output }
      volumes:
        - name: dataset
          persistentVolumeClaim: { claimName: training-dataset }
        - name: output
          persistentVolumeClaim: { claimName: model-output }
```

GPUs are an extended resource: they are requested through `limits` only, and cannot be shared or overcommitted without additional configuration (time-slicing or MIG).

## Choosing an Orchestration Level

```mermaid
flowchart TD
    Q1{"More than one host?"} -->|No| C["Compose on a single host<br/>(restart policies, --wait, healthchecks)"]
    Q1 -->|Yes| Q2{"Need autoscaling, operators,<br/>advanced scheduling, or a<br/>multi-team platform?"}
    Q2 -->|No| Q3{"Prefer to run the<br/>control plane yourself?"}
    Q2 -->|Yes| K["Kubernetes<br/>(usually a managed service)"]
    Q3 -->|Yes| S["Docker Swarm"]
    Q3 -->|No| M["Managed container service<br/>(ECS, Cloud Run, Azure Container Apps)"]
```

Managed container services are a frequently overlooked middle ground: they run images from a registry with scaling and rolling deploys, and no cluster to operate.

## See also

- [Design Patterns](docker-design-patterns.html): sidecar, ambassador, adapter, init, and hardened images
- [Networking](docker-networking.html): overlay networks, port publishing and firewall integration
- [Storage &amp; Security](storage-security.html): volumes, secrets and container hardening
- [Kubernetes](../kubernetes/): when Swarm stops being enough
- [Consensus and Coordination](../../distributed-systems/consensus-and-coordination.html): how Raft works underneath a manager quorum
- [Compose deploy specification](https://docs.docker.com/reference/compose-file/deploy/) and [Raft in Swarm mode](https://docs.docker.com/engine/swarm/raft/) in the Docker documentation
