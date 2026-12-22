---
layout: docs
title: "Docker: Design Patterns"
description: "Four ways to put a helper container next to an application (sidecar, ambassador, adapter, init), in Compose and Kubernetes, and the image and runtime patterns that keep the result small and contained."
permalink: /docs/technology/docker/docker-design-patterns.html
---

A production workload is rarely one container. Operational concerns such as log shipping, TLS, protocol translation, and one-time setup are usually handled by **helper containers** that run beside the application and share some of its resources. The recurring arrangements have names: **sidecar**, **ambassador**, **adapter**, and **init**. Burns and Oppenheimer catalogued the first three in [*Design Patterns for Container-based Distributed Systems*](https://www.usenix.org/conference/hotcloud16/workshop-program/presentation/burns) (USENIX HotCloud 2016). All four are now supported directly by Kubernetes and approximated in Docker Compose. This page describes each pattern and how to express it in both, then covers the **image and runtime security patterns** (minimal base images, least privilege, runtime detection) that production containers are expected to follow.

## Why Helper Containers

An application image should contain the application. When cross-cutting tooling is baked into it instead, every change to the log shipper or proxy configuration forces an application rebuild, the image grows (with more CVEs), and the application's release cycle becomes coupled to the platform team's. Running the concern in a separate container keeps each image single-purpose and lets the helper be reused across many applications and upgraded independently.

What makes this possible is that containers can **share namespaces and volumes**:

| Shared resource | Enables | Compose | Kubernetes Pod |
|-----------------|---------|---------|----------------|
| Network namespace | Helper reachable on `localhost`; can intercept traffic | `network_mode: "service:<name>"` | Always shared by all containers in a Pod |
| Volume | Helper reads files the app writes (logs, sockets, config) | Named volume mounted in both services | `emptyDir` or other volume mounted in both |
| PID namespace | Helper can see and signal the app's processes | `pid: "service:<name>"` | `shareProcessNamespace: true` |
| Lifecycle | Helper starts before / stops after the app | Approximated with `depends_on` | Native: init containers and sidecar containers |

Kubernetes has a unit for co-scheduled containers, the **Pod**. Compose does not: each service is scheduled separately, and the grouping is expressed through the sharing options above. On a single host this is close enough; across a Swarm cluster, services that share a volume or namespace must also be constrained to the same node.

<figure class="fig">
<svg viewBox="0 0 720 420" role="img" aria-label="Four helper-container patterns. Init runs first and exits. Sidecar reads files the app writes to a shared volume and ships them. Ambassador proxies the connections the app makes to localhost. Adapter translates the app's own metrics into a standard format for a monitoring system.">
  <defs><marker id="da1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="box" x="8" y="8" width="346" height="198" rx="8"/>
  <text class="th" x="22" y="30">Init</text>
  <text class="t2" x="22" y="48">Runs once, must succeed, then is gone</text>
  <rect class="axis dash" x="18" y="60" width="222" height="136" rx="6"/>
  <rect class="w2" x="28" y="98" width="76" height="40" rx="5"/>
  <text x="66" y="123" text-anchor="middle">migrate</text>
  <path class="edge" d="M104 118H134" marker-end="url(#da1)"/>
  <text class="t2" x="120" y="92" text-anchor="middle">exit 0</text>
  <rect class="hot" x="140" y="98" width="84" height="40" rx="5"/>
  <text class="th" x="182.0" y="123" text-anchor="middle">app</text>
  <path class="edge" d="M66 138V168H246" marker-end="url(#da1)"/>
  <rect class="box" x="252" y="148" width="90" height="40" rx="5"/>
  <text x="297" y="173" text-anchor="middle">database</text>
  <rect class="box" x="366" y="8" width="346" height="198" rx="8"/>
  <text class="th" x="380" y="30">Sidecar</text>
  <text class="t2" x="380" y="48">Works on local files or processes</text>
  <rect class="axis dash" x="376" y="60" width="222" height="136" rx="6"/>
  <rect class="hot" x="386" y="72" width="84" height="40" rx="5"/>
  <text class="th" x="428.0" y="97" text-anchor="middle">app</text>
  <rect class="w1" x="510" y="72" width="78" height="40" rx="5"/>
  <text x="549" y="97" text-anchor="middle">shipper</text>
  <rect class="w4" x="438" y="140" width="104" height="34" rx="5"/>
  <text x="490" y="162" text-anchor="middle">log volume</text>
  <path class="edge" d="M428 112V157H434" marker-end="url(#da1)"/>
  <path class="edge" d="M542 157H564V116" marker-end="url(#da1)"/>
  <path class="edge" d="M588 92H606" marker-end="url(#da1)"/>
  <rect class="box" x="612" y="72" width="92" height="40" rx="5"/>
  <text x="658" y="97" text-anchor="middle">log store</text>
  <text class="t2" x="388" y="132">writes</text>
  <text class="t2" x="556" y="133" text-anchor="end">reads</text>
  <rect class="box" x="8" y="214" width="346" height="198" rx="8"/>
  <text class="th" x="22" y="236">Ambassador</text>
  <text class="t2" x="22" y="254">Owns the network connections</text>
  <rect class="axis dash" x="18" y="266" width="222" height="136" rx="6"/>
  <rect class="hot" x="26" y="300" width="70" height="40" rx="5"/>
  <text class="th" x="61.0" y="325" text-anchor="middle">app</text>
  <rect class="w1" x="150" y="300" width="80" height="40" rx="5"/>
  <text x="190" y="325" text-anchor="middle">proxy</text>
  <path class="edge" d="M96 320H146" marker-end="url(#da1)"/>
  <text class="t2" x="121" y="312" text-anchor="middle">plain</text>
  <text class="t2" x="130" y="368" text-anchor="middle">app dials localhost:15432</text>
  <path class="edge" d="M230 320H256" marker-end="url(#da1)"/>
  <rect class="box" x="262" y="300" width="82" height="40" rx="5"/>
  <text x="303" y="325" text-anchor="middle">database</text>
  <text class="t2" x="282" y="358" text-anchor="middle">mTLS, retries</text>
  <rect class="box" x="366" y="214" width="346" height="198" rx="8"/>
  <text class="th" x="380" y="236">Adapter</text>
  <text class="t2" x="380" y="254">Changes the shape of the interface</text>
  <rect class="axis dash" x="376" y="266" width="222" height="136" rx="6"/>
  <rect class="hot" x="386" y="300" width="70" height="40" rx="5"/>
  <text class="th" x="421.0" y="325" text-anchor="middle">app</text>
  <rect class="w1" x="500" y="300" width="84" height="40" rx="5"/>
  <text x="542" y="325" text-anchor="middle">exporter</text>
  <path class="edge" d="M500 320H460" marker-end="url(#da1)"/>
  <text class="t2" x="480" y="312" text-anchor="middle">polls</text>
  <text class="t2" x="386" y="368">own format in, OpenMetrics out</text>
  <rect class="box" x="612" y="300" width="92" height="40" rx="5"/>
  <text x="658" y="325" text-anchor="middle">Prometheus</text>
  <path class="edge" d="M612 320H588" marker-end="url(#da1)"/>
  <text class="t2" x="650" y="358" text-anchor="middle">scrapes</text>
</svg>
<figcaption>The dashed outline is what the containers share: a Pod in Kubernetes, or a set of Compose services with a common volume or network namespace. Arrows point from the side that initiates.</figcaption>
</figure>

## Sidecar Pattern

A **sidecar** extends the application without the application knowing about it, typically by sharing a volume. The canonical example is log forwarding: the application writes log files, and the sidecar tails them and ships each line to a backend.

```yaml
# compose.yaml
services:
  app:
    image: my-app:1.4.0
    volumes:
      - logs:/var/log/app

  log-forwarder:
    image: fluent/fluent-bit:5.2
    volumes:
      - logs:/var/log/app:ro
      - ./fluent-bit.yaml:/fluent-bit/etc/fluent-bit.yaml:ro
    command: ["-c", "/fluent-bit/etc/fluent-bit.yaml"]
    depends_on: [app]

volumes:
  logs:
```

The application mounts the volume read-write; the forwarder mounts it read-only. No network hop or logging API is involved.

### Native sidecars in Kubernetes

Historically, a Kubernetes sidecar was just another entry in `containers`, which caused two problems: the sidecar could start *after* the app (a proxy not yet ready when the app made its first call), and a Job never completed because the sidecar kept running after the main container exited. Kubernetes 1.28 introduced **native sidecar containers**, stable since 1.33: an entry in `initContainers` with `restartPolicy: Always`.

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: app-with-log-shipper
spec:
  initContainers:
    - name: log-shipper
      image: fluent/fluent-bit:5.2
      restartPolicy: Always          # makes this a sidecar, not a one-shot init
      volumeMounts:
        - name: logs
          mountPath: /var/log/app
          readOnly: true
  containers:
    - name: app
      image: my-app:1.4.0
      volumeMounts:
        - name: logs
          mountPath: /var/log/app
  volumes:
    - name: logs
      emptyDir: {}
```

<figure class="fig">
<svg viewBox="0 0 720 338" role="img" aria-label="Two timelines. With a classic sidecar the app starts before the log shipper is ready and on shutdown both get SIGTERM together, so the last logs are lost. With a native sidecar the shipper starts first and stops last.">
  <defs><marker id="da2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="14" y="20">Classic: both listed in containers</text>
  <text x="14" y="54">shipper</text>
  <text x="14" y="92">app</text>
  <rect class="box" x="90" y="36" width="100" height="26" rx="3"/>
  <rect class="w1" x="190" y="36" width="350" height="26" rx="3"/>
  <text class="t2" x="365.0" y="54" text-anchor="middle">shipping logs</text>
  <text class="t2" x="140.0" y="54" text-anchor="middle">starting</text>
  <rect class="hot" x="100" y="74" width="420" height="26" rx="3"/>
  <rect class="w4" x="520" y="74" width="120" height="26" rx="3"/>
  <text class="t2" x="310.0" y="92" text-anchor="middle">serving</text>
  <text class="t2" x="580.0" y="92" text-anchor="middle">draining</text>
  <rect class="f2" x="100" y="104" width="90" height="7" rx="1"/>
  <rect class="f2" x="540" y="104" width="100" height="7" rx="1"/>
  <text class="t2" x="100" y="128">app runs before the shipper is ready</text>
  <text class="t2" x="470" y="128">shipper exits first: last lines lost</text>
  <path class="axis dash" d="M520 30V104"/>
  <text class="t2" x="526" y="24">SIGTERM to both</text>
  <text class="th" x="14" y="164">Native: initContainers with restartPolicy: Always</text>
  <text x="14" y="198">shipper</text>
  <text x="14" y="236">app</text>
  <rect class="box" x="90" y="180" width="80" height="26" rx="3"/>
  <rect class="w1" x="170" y="180" width="510" height="26" rx="3"/>
  <text class="t2" x="425.0" y="198" text-anchor="middle">shipping logs</text>
  <text class="t2" x="130.0" y="198" text-anchor="middle">starting</text>
  <rect class="hot" x="180" y="218" width="340" height="26" rx="3"/>
  <rect class="w4" x="520" y="218" width="120" height="26" rx="3"/>
  <text class="t2" x="350.0" y="236" text-anchor="middle">serving</text>
  <text class="t2" x="580.0" y="236" text-anchor="middle">draining</text>
  <text class="t2" x="100" y="272">app waits for the startup probe</text>
  <text class="t2" x="470" y="272">shipper gets SIGTERM after the app exits</text>
  <path class="axis dash" d="M520 174V248"/>
  <text class="t2" x="526" y="168">SIGTERM to app</text>
  <path class="edge" d="M90 296H700" marker-end="url(#da2)"/>
  <text class="t2" x="90" y="316">time</text>
  <rect class="f2" x="340" y="308" width="26" height="7" rx="1"/>
  <text class="t2" x="374" y="316">app is writing logs that nobody ships</text>
</svg>
<figcaption>The two failure windows (solid orange bars) that native sidecars close. Durations are illustrative; the ordering is what Kubernetes guarantees.</figcaption>
</figure>

A native sidecar starts before the main containers, in declaration order with other init containers, restarts on failure, does not block Job completion, and is terminated only after the main containers have exited, so it can ship the application's last log lines or proxy its final requests.

Common sidecars: log shippers (Fluent Bit, Vector, the OpenTelemetry Collector), configuration and secret reloaders (Vault Agent, config watchers), certificate rotators, and service-mesh proxies. Give each sidecar explicit CPU and memory limits; a leaking helper should not starve the application.

## Ambassador Pattern

An **ambassador** is a proxy that brokers the application's network connections. The application talks to `localhost` as if the dependency were local; the ambassador handles discovery, TLS, retries, timeouts, and circuit breaking.

```yaml
# compose.yaml
services:
  envoy:
    image: envoyproxy/envoy:v1.40-latest
    volumes:
      - ./envoy.yaml:/etc/envoy/envoy.yaml:ro
    ports:
      - "8080:8080"                  # inbound traffic enters via the proxy

  app:
    image: my-app:1.4.0
    network_mode: "service:envoy"    # share envoy's network namespace
    environment:
      DATABASE_URL: postgres://app@localhost:15432/app   # envoy listens here
```

`network_mode: "service:envoy"` places the application in the proxy's network namespace; they share one loopback interface and one port space. When the app connects to `localhost:15432`, Envoy accepts the connection and forwards it to the real database, adding mutual TLS, connection pooling, and retries. Ports must be published on the service that owns the namespace (`envoy`), not on `app`.

> **The namespace owner is a single point of failure.** If the `envoy` container is recreated, `app` keeps pointing at the old, dead namespace and must be recreated too. In a Pod this cannot happen, because a separate infrastructure container (`pause`) owns the namespace.
{: .warning }

The ambassador decouples the application from the *topology* of its dependencies: moving the database, adding replicas, or enforcing mTLS changes proxy configuration, not the application. An inbound ambassador works the same way in reverse, terminating TLS and applying rate limits before passing plain HTTP to the app.

### Service meshes: sidecar and sidecar-less

A service mesh automates the ambassador pattern fleet-wide: Istio or Linkerd inject a proxy next to every workload, and a control plane configures all of them. The per-Pod proxy has costs (memory per replica, an extra hop, restarts to upgrade the proxy), which led to **sidecar-less** designs. Istio's **ambient mode** (generally available since Istio 1.24, late 2024) splits the proxy into a per-node layer-4 component (`ztunnel`) that provides mTLS, plus optional per-namespace **waypoint** proxies for layer-7 policy. Cilium's service mesh similarly moves much of the work into eBPF and per-node proxies.

| | Sidecar proxy per Pod | Per-node / ambient |
|---|---|---|
| Isolation between workloads | Strong (one proxy each) | Shared node component |
| Resource overhead | Grows with replica count | Grows with node count |
| Proxy upgrade | Restart every workload | Upgrade node components |
| L7 features | Always available | Opt-in waypoint proxies |

The pattern, a proxy that owns the application's network connections, is unchanged; only where the proxy runs differs.

## Adapter Pattern

An **adapter** presents the application's output through a standard interface. The ambassador adapts *connections*; the adapter adapts *data and interfaces*, most often to expose a legacy or third-party application's metrics, logs, or health in the format the platform expects.

```yaml
# compose.yaml
services:
  legacy-app:
    image: legacy-app:2.3            # exposes stats in its own format at /legacy/stats

  metrics-adapter:
    image: example/legacy-exporter:1.0   # placeholder: an exporter for this app
    environment:
      LEGACY_APP_URL: http://legacy-app:8080/legacy/stats
    ports:
      - "9100:9100"                  # Prometheus scrapes /metrics here
```

The adapter polls the proprietary endpoint, converts each value into Prometheus/OpenMetrics text format, and serves it on `/metrics`. Neither the application nor the monitoring system changes. Real examples are the Prometheus exporter ecosystem (`redis_exporter`, `postgres_exporter`, the JMX exporter), log normalizers that turn unstructured output into structured JSON, and health shims that translate an application-specific status into an HTTP `200`/`503` for probes.

### Choosing between the three

| Pattern | Mediates | Coupling to the app | Canonical example |
|---------|----------|---------------------|-------------------|
| **Sidecar** | Local resources (files, sockets, processes) | Shared volume or PID namespace | Log shipper tailing a shared volume |
| **Ambassador** | Outbound or inbound connections | Shared network namespace (`localhost`) | Envoy providing mTLS and discovery |
| **Adapter** | The shape of the app's external interface | Network or volume, read-only | Prometheus exporter for a legacy app |

The terms overlap in practice: a mesh proxy is often called a "sidecar" because of how it is deployed, even though its job is the ambassador's. The distinction that matters is what the helper mediates.

## Init Containers

An **init container** runs to completion before the application starts; if it fails, the application does not start. It is the pattern for work that must happen once, before the app, and must block startup on failure: schema migrations, waiting for a dependency, fetching configuration, or fixing volume permissions.

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: web
spec:
  initContainers:
    - name: wait-for-db
      image: busybox:1.37
      command: ['sh', '-c', 'until nc -z db 5432; do echo waiting for db; sleep 2; done']
    - name: migrate
      image: registry.example.com/migrations:1.4.0
      command: ['/app/migrate', 'up']
      env:
        - name: DATABASE_URL
          valueFrom:
            secretKeyRef: { name: db-admin, key: url }
  containers:
    - name: web
      image: registry.example.com/web:1.4.0
      ports:
        - containerPort: 8080
```

Init containers run sequentially in declaration order. If one fails, the kubelet retries it according to the Pod's `restartPolicy`, and `web` never sees a partially migrated schema.

In Compose, the equivalent is a one-shot service plus `depends_on` conditions:

```yaml
services:
  db:
    image: postgres:18
    environment:
      POSTGRES_PASSWORD: example
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U postgres"]
      interval: 5s
      retries: 10

  migrate:
    image: registry.example.com/migrations:1.4.0
    command: ["/app/migrate", "up"]
    depends_on:
      db:
        condition: service_healthy
    restart: "no"

  web:
    image: registry.example.com/web:1.4.0
    depends_on:
      migrate:
        condition: service_completed_successfully
      db:
        condition: service_healthy
        restart: true          # restart web if Compose restarts db
```

`service_completed_successfully` starts `web` only after `migrate` exits with status 0.

A separate container rather than a startup script keeps migration tooling and database-admin credentials out of the application image: the init container can use a different image and a more privileged identity, and then it is gone. Two caveats: with many replicas, every Pod runs its init containers, so migrations must be idempotent or guarded by a lock; and large schema changes are often better run as a separate Job in the deployment pipeline than as an init step in every Pod.

## Image Security Patterns

The composition patterns decide how containers run together. The next patterns decide what is inside an image and what the process may do.

### Distroless and hardened base images

A **distroless** image contains the application and its runtime dependencies and nothing else: no shell, no package manager, no coreutils. An attacker who achieves code execution has no `sh`, `curl`, or `apt` to work with, the image has far fewer packages to accumulate CVEs, and it pulls faster.

```dockerfile
# syntax=docker/dockerfile:1
FROM golang:1.27 AS build
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY . .
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /out/app .

FROM gcr.io/distroless/static-debian13:nonroot
COPY --from=build /out/app /app
ENTRYPOINT ["/app"]
```

`CGO_ENABLED=0` produces a statically linked binary, so the runtime image needs no libc. The `:nonroot` tag already sets `USER` to UID 65532.

<figure class="fig">
<svg viewBox="0 0 720 365" role="img" aria-label="Compressed download size of 13 common base images for linux/amd64, from 0.86 MB for distroless static to 414 MB for python:3.13.">
  <defs><marker id="da3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <path class="grid" d="M226.0 22V355"/>
  <text class="t2" x="226.0" y="14" text-anchor="middle">0</text>
  <path class="grid" d="M331.0 22V355"/>
  <text class="t2" x="331.0" y="14" text-anchor="middle">100 MB</text>
  <path class="grid" d="M436.0 22V355"/>
  <text class="t2" x="436.0" y="14" text-anchor="middle">200 MB</text>
  <path class="grid" d="M541.0 22V355"/>
  <text class="t2" x="541.0" y="14" text-anchor="middle">300 MB</text>
  <path class="grid" d="M646.0 22V355"/>
  <text class="t2" x="646.0" y="14" text-anchor="middle">400 MB</text>
  <text class="tm" x="216" y="42" text-anchor="end">distroless/static-debian13</text>
  <rect class="f3" x="226" y="28" width="1.5" height="18" rx="2"/>
  <text class="t2" x="233.9" y="42">0.86 no shell</text>
  <text class="tm" x="216" y="67" text-anchor="end">alpine:3.25</text>
  <rect class="f1" x="226" y="53" width="4.1" height="18" rx="2"/>
  <text class="t2" x="237.1" y="67">3.9</text>
  <text class="tm" x="216" y="92" text-anchor="end">chainguard/wolfi-base</text>
  <rect class="f1" x="226" y="78" width="8.6" height="18" rx="2"/>
  <text class="t2" x="241.6" y="92">8.2</text>
  <text class="tm" x="216" y="117" text-anchor="end">distroless/base-debian13</text>
  <rect class="f3" x="226" y="103" width="10.0" height="18" rx="2"/>
  <text class="t2" x="243.0" y="117">9.5 no shell</text>
  <text class="tm" x="216" y="142" text-anchor="end">distroless/python3-debian13</text>
  <rect class="f3" x="226" y="128" width="23.7" height="18" rx="2"/>
  <text class="t2" x="256.7" y="142">22.6 no shell</text>
  <text class="tm" x="216" y="167" text-anchor="end">debian:trixie-slim</text>
  <rect class="f1" x="226" y="153" width="31.4" height="18" rx="2"/>
  <text class="t2" x="264.4" y="167">29.9</text>
  <text class="tm" x="216" y="192" text-anchor="end">ubuntu:26.04</text>
  <rect class="f1" x="226" y="178" width="44.3" height="18" rx="2"/>
  <text class="t2" x="277.3" y="192">42.2</text>
  <text class="tm" x="216" y="217" text-anchor="end">python:3.13-slim</text>
  <rect class="f1" x="226" y="203" width="45.3" height="18" rx="2"/>
  <text class="t2" x="278.3" y="217">43.1</text>
  <text class="tm" x="216" y="242" text-anchor="end">distroless/nodejs24-debian13</text>
  <rect class="f3" x="226" y="228" width="58.5" height="18" rx="2"/>
  <text class="t2" x="291.5" y="242">55.7 no shell</text>
  <text class="tm" x="216" y="267" text-anchor="end">node:24-slim</text>
  <rect class="f1" x="226" y="253" width="85.3" height="18" rx="2"/>
  <text class="t2" x="318.3" y="267">81.3</text>
  <text class="tm" x="216" y="292" text-anchor="end">golang:1.27</text>
  <rect class="f1" x="226" y="278" width="332.9" height="18" rx="2"/>
  <text class="t2" x="565.9" y="292">317.1</text>
  <text class="tm" x="216" y="317" text-anchor="end">node:24</text>
  <rect class="f1" x="226" y="303" width="430.9" height="18" rx="2"/>
  <text class="t2" x="663.9" y="317">410.4</text>
  <text class="tm" x="216" y="342" text-anchor="end">python:3.13</text>
  <rect class="f1" x="226" y="328" width="435.2" height="18" rx="2"/>
  <text class="t2" x="668.2" y="342">414.5</text>
</svg>
<figcaption>Compressed layer totals for <code>linux/amd64</code>, read from the registry manifests on 22 December 2026. The full language images carry a compiler toolchain. That is right for a build stage and wrong for the stage you ship.</figcaption>
</figure>

Google's [distroless images](https://github.com/GoogleContainerTools/distroless) (currently based on Debian 13) are tiered by how much runtime the language needs:

| Image | Adds | For |
|-------|------|-----|
| `static-debian13` | CA certificates, tzdata, `/etc/passwd` | Static Go and Rust binaries |
| `base-debian13` | glibc, OpenSSL | Dynamically linked native binaries |
| `cc-debian13` | libgcc, libstdc++ | C/C++ and some Rust binaries |
| `java17-`, `java21-`, `java25-debian13` | A JRE | JVM applications |
| `nodejs22-`, `nodejs24-`, `nodejs26-debian13` | Node.js | Node applications |
| `python3-debian13` | CPython | Python applications (dependencies copied in from a build stage) |

Each is published with `:latest`, `:nonroot`, `:debug`, and `:debug-nonroot` tags; the `debug` variants add a BusyBox shell for troubleshooting.

Distroless is one of several **minimal, hardened image** families:

| Family | Characteristics |
|--------|-----------------|
| Google distroless | Debian packages, no shell; free |
| Chainguard Images | Built on the Wolfi distribution, rebuilt continuously for low CVE counts; `-dev` variants include a shell and package manager |
| [Docker Hardened Images](https://docs.docker.com/dhi/) | Maintained by Docker on Debian and Alpine; non-root by default; signed SBOMs, VEX, and SLSA Build Level 3 provenance; the core catalog is free under Apache 2.0, with paid tiers for remediation SLAs |
| `scratch` | Empty; you supply everything (CA certificates and `/etc/passwd` included) |

The build-and-runtime split of dev and runtime variants follows the multi-stage pattern in [Dockerfiles](dockerfiles.html#multi-stage-builds): compile in the variant with tools, ship the one without.

**Debugging without a shell.** `docker exec -it app sh` fails on a distroless container because there is no `sh`. Instead, attach a tools container to its namespaces, which leaves the production image unchanged:

```bash
# Docker: a tools container sharing the target's network and PID namespaces
docker run --rm -it --network container:app --pid container:app nicolaka/netshoot

# Docker Desktop: docker debug attaches a toolbox shell without modifying the image
docker debug app

# Kubernetes: an ephemeral debug container targeting the app's process namespace
kubectl debug -it pod/web --image=busybox:1.37 --target=web
```

### Least privilege at runtime

The image should run as non-root; the runtime specification should remove what the process does not need:

```yaml
# compose.yaml
services:
  server:
    image: registry.example.com/server:1.4.0
    user: "65532:65532"
    read_only: true                 # immutable root filesystem
    tmpfs:
      - /tmp                        # writable scratch space only where needed
    cap_drop: [ALL]                 # no Linux capabilities
    security_opt:
      - no-new-privileges:true      # setuid binaries cannot escalate
    pids_limit: 256
```

The Kubernetes equivalent is a `securityContext` with `runAsNonRoot: true`, `readOnlyRootFilesystem: true`, `allowPrivilegeEscalation: false`, `capabilities: { drop: [ALL] }`, and `seccompProfile: { type: RuntimeDefault }`, which together satisfy the Pod Security Standards *restricted* profile.

What each control blocks, and the default capability set, are covered in [Storage &amp; Security](storage-security.html#running-containers-securely); mapping container root to an unprivileged host user is in [Container Runtimes](../container-runtimes.html#user-namespaces-and-rootless-containers).

## Runtime Security Patterns

Hardening shrinks the attack surface; **runtime detection** catches what gets through anyway. The pattern is to observe system calls and container behavior, compare them against expected behavior, and alert on or block deviations.

[Falco](https://falco.org/), a CNCF graduated project, taps the kernel's syscall stream (with its modern eBPF probe by default) and evaluates each event against rules:

```yaml
# custom-rules.yaml
- list: web_allowed_processes
  items: [nginx, node]

- rule: Unexpected process in web container
  desc: A process not on the allowlist started in a web-tier container
  condition: >
    spawned_process and container
    and container.image.repository = "registry.example.com/web"
    and not proc.name in (web_allowed_processes)
  output: >
    Unexpected process in web container
    (command=%proc.cmdline user=%user.name container=%container.name image=%container.image.repository)
  priority: WARNING
  tags: [container, process]
```

`spawned_process` and `container` are macros from Falco's default ruleset. The rule fires when anything other than the expected processes starts in the web image, such as a shell spawned through a remote-code-execution bug. It pairs well with distroless images, where the legitimate process set is a single binary and any other process is anomalous by construction.

Runtime detection is the last layer in a chain of controls, each covering a different point in an image's life:

| Stage | Tools | Catches |
|-------|-------|---------|
| Build | Multi-stage builds, minimal bases | Tools and packages an attacker would use |
| Scan and attest | Docker Scout, Trivy, Grype; SBOM and SLSA provenance; cosign or Notation signatures | Known CVEs; images of unknown origin |
| Admission | Kyverno, OPA Gatekeeper, Pod Security Admission, signature-verification policies | Privileged, root, unsigned, or unapproved-registry workloads |
| Runtime detection and enforcement | Falco, Tetragon (eBPF, can kill offending processes) | Exploitation of unknown bugs, attacker activity inside a container |

No single layer is sufficient: a clean scan says nothing about zero-days, and a runtime alert comes too late if a privileged container was admitted.

## Putting the Patterns Together

```mermaid
flowchart TB
    subgraph Pod["Pod: web"]
        Init["init: migrate<br/>(exits before app)"]
        App["app<br/>distroless, non-root,<br/>read-only FS"]
        Amb["sidecar: Envoy<br/>(ambassador, mTLS)"]
        Side["sidecar: log shipper"]
        Init -.-> App
        App <-->|localhost| Amb
        App -->|shared volume| Side
    end
    Amb <-->|mTLS| Deps[("Other services,<br/>database")]
    Side --> Logs[("Log store")]
    Falco["Falco / Tetragon<br/>(node agent)"] -.->|observes syscalls| Pod
```

The init container ensures the schema exists before the app starts; the application image contains only the application and runs with least privilege; the ambassador handles encryption and discovery; the sidecar ships logs; and a node agent watches every container for anomalous behavior. Each component owns one concern.

## See also

- [Production Patterns](advanced.html): Compose in production, Swarm and reference architectures
- [Networking](docker-networking.html): shared network namespaces and Compose networking
- [Registries &amp; Supply Chain](registry.html): signing, SBOMs and provenance
- [Kubernetes: Workloads](../kubernetes/workloads.html): Pods, Jobs and init containers at scale
- [Kubernetes documentation: sidecar containers](https://kubernetes.io/docs/concepts/workloads/pods/sidecar-containers/)
