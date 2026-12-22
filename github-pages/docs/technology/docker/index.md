---
layout: docs
title: Docker
description: "What Docker does, how an image travels from source code to running containers, and where each topic is covered."
permalink: /docs/technology/docker/
---

Docker packages a program together with the files it needs into an **image**, and runs that image as a **container**: an ordinary Linux process that sees its own filesystem, network and process table. The same image runs on a laptop, a CI runner and a production host, so "which library versions are installed there?" stops being a question about the host.

<figure class="fig fig--wide">
<svg viewBox="0 0 750 350" role="img" aria-label="A Dockerfile and source are built into an image of four layers: Python base, apt packages, pip packages and application code. The registry stores each layer once by digest. Host A pulls all four layers; Host B, which already has the previous release, pulls only the changed application layer. Each host runs two containers, each with its own writable layer.">
<defs><marker id="ix-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="box" x="10" y="96" width="120" height="108" rx="4"/>
  <text class="th" x="70" y="122" text-anchor="middle">Source</text>
  <text class="tm" x="70" y="146" text-anchor="middle">Dockerfile</text>
  <text class="tm" x="70" y="166" text-anchor="middle">requirements</text>
  <text class="tm" x="70" y="186" text-anchor="middle">src/</text>
  <path class="edge" d="M130 150H188" marker-end="url(#ix-a)"/>
  <text class="t2" x="159" y="140" text-anchor="middle">build</text>
  <text class="th" x="250" y="56" text-anchor="middle">Image</text>
  <rect class="w1" x="192" y="68" width="130" height="26" rx="3"/>
  <text x="257" y="86" text-anchor="middle">app code</text>
  <rect class="w2" x="192" y="97" width="130" height="62" rx="3"/>
  <text x="257" y="125" text-anchor="middle">pip packages</text>
  <text class="t2" x="257" y="142" text-anchor="middle">425 MB</text>
  <rect class="w3" x="192" y="162" width="130" height="30" rx="3"/>
  <text x="257" y="182" text-anchor="middle">apt packages</text>
  <rect class="w4" x="192" y="195" width="130" height="50" rx="3"/>
  <text x="257" y="217" text-anchor="middle">python:3.14-slim</text>
  <text class="t2" x="257" y="234" text-anchor="middle">136 MB</text>
  <path class="edge" d="M324 150H384" marker-end="url(#ix-a)"/>
  <text class="t2" x="353" y="140" text-anchor="middle">push</text>
  <rect class="box" x="388" y="62" width="120" height="190" rx="6"/>
  <text class="th" x="448" y="54" text-anchor="middle">Registry</text>
  <text class="t2" x="448" y="84" text-anchor="middle">blobs by digest</text>
  <rect class="w1" x="406" y="98" width="84" height="26" rx="3"/>
  <text class="tm" x="448" y="115" text-anchor="middle">sha256:9c…</text>
  <rect class="w2" x="406" y="134" width="84" height="26" rx="3"/>
  <text class="tm" x="448" y="151" text-anchor="middle">sha256:41…</text>
  <rect class="w3" x="406" y="170" width="84" height="26" rx="3"/>
  <text class="tm" x="448" y="187" text-anchor="middle">sha256:e7…</text>
  <rect class="w4" x="406" y="206" width="84" height="26" rx="3"/>
  <text class="tm" x="448" y="223" text-anchor="middle">sha256:b0…</text>
  <path class="edge" d="M508 110H566V86H584" marker-end="url(#ix-a)"/>
  <path class="edge" d="M508 210H566V252H584" marker-end="url(#ix-a)"/>
  <text class="t2" x="540" y="102" text-anchor="middle">pull</text>
  <text class="t2" x="540" y="202" text-anchor="middle">pull</text>
  <rect class="box" x="588" y="20" width="150" height="140" rx="6"/>
  <text class="th" x="663" y="40" text-anchor="middle">Host A</text>
  <rect class="box dash" x="604" y="50" width="56" height="18" rx="3"/>
  <rect class="box dash" x="666" y="50" width="56" height="18" rx="3"/>
  <rect class="w1" x="604" y="72" width="118" height="13" rx="2"/>
  <rect class="w2" x="604" y="88" width="118" height="13" rx="2"/>
  <rect class="w3" x="604" y="104" width="118" height="13" rx="2"/>
  <rect class="w4" x="604" y="120" width="118" height="13" rx="2"/>
  <text class="t2" x="663" y="152" text-anchor="middle">first pull: all 4 layers</text>
  <rect class="box" x="588" y="186" width="150" height="140" rx="6"/>
  <text class="th" x="663" y="206" text-anchor="middle">Host B</text>
  <rect class="box dash" x="604" y="216" width="56" height="18" rx="3"/>
  <rect class="box dash" x="666" y="216" width="56" height="18" rx="3"/>
  <rect class="w1" x="604" y="238" width="118" height="13" rx="2"/>
  <rect class="box" x="604" y="254" width="118" height="13" rx="2"/>
  <rect class="box" x="604" y="270" width="118" height="13" rx="2"/>
  <rect class="box" x="604" y="286" width="118" height="13" rx="2"/>
  <text class="t2" x="663" y="318" text-anchor="middle">next release: 1 layer</text>
  <text class="t2" x="744" y="342" text-anchor="end">dashed: writable layer per container; grey: already on the host</text>
</svg>
<figcaption>The life of an image. Layers are the unit of storage and transfer: Host B already holds the previous release, so deploying a code change moves the 0.8 MB application layer and not the other 575 MB. Sizes are unpacked, from a FastAPI and scikit-learn image built for this page.</figcaption>
</figure>

The figure contains most of the ideas in this section:

- **Building** turns a Dockerfile into a stack of layers. Unchanged layers are reused, so the order of the steps decides how long a rebuild takes. See [Dockerfiles &amp; CI/CD](dockerfiles.html).
- **Storing and shipping** happens per layer, addressed by SHA-256 digest. A tag is a movable name; a digest is the content. See [Registries &amp; Supply Chain](registry.html).
- **Running** adds one thin writable layer per container and starts a process. That layer is deleted with the container, so data belongs in volumes. See [Storage &amp; Security](storage-security.html).
- **Connecting** containers uses virtual networks with built-in name lookup. See [Networking](docker-networking.html).

The image and runtime formats are vendor-neutral [OCI](https://opencontainers.org/) standards. An image built with Docker runs unchanged under Kubernetes, Podman and the cloud container services.

## Where to start

| You want to | Read |
|---|---|
| Understand what a container actually is | [Fundamentals](fundamentals.html) |
| Look up a command | [Command Essentials](../docker-essentials.html) |
| Write an image that is small, quick to rebuild and stops cleanly | [Dockerfiles &amp; CI/CD](dockerfiles.html) |
| Work out why a container cannot be reached, or can be when it should not | [Networking](docker-networking.html) |
| Keep data, back it up, and harden a container | [Storage &amp; Security](storage-security.html) |
| Publish, sign and scan images | [Registries &amp; Supply Chain](registry.html) |
| Combine helper containers with an application | [Design Patterns](docker-design-patterns.html) |
| Run Compose or Swarm in production | [Production Patterns](advanced.html) |
| Go below Docker, to runc, containerd, gVisor or Firecracker | [Container Runtimes](../container-runtimes.html) |

New to Docker: read Fundamentals, then Dockerfiles. The rest can be read in any order.

## When a container is the wrong tool

Containers share the host's kernel. That is why they start quickly and pack densely, and it is also their limit:

- **Hostile code from different tenants** needs a stronger boundary than a shared kernel. Use virtual machines or a [sandboxed runtime](../container-runtimes.html).
- **A different operating system or kernel version** needs a VM. Docker Desktop itself runs Linux containers inside one on macOS and Windows.
- **Many machines** need a scheduler. Docker Engine manages one host; [Kubernetes](../kubernetes/) or [Swarm](advanced.html#docker-swarm) places containers across several.

[Containers vs. virtual machines](fundamentals.html#containers-vs-virtual-machines) covers the comparison in detail.

## Versions

These pages describe Docker Engine 29 (29.10.2 is current as of December 2026) and Compose v5. If a tutorial tells you to set `DOCKER_BUILDKIT=1`, type `docker-compose` with a hyphen, or start a Compose file with `version:`, it is out of date; [what changed in recent releases](fundamentals.html#docker-engine-in-2026) lists the rest.

## See also

- [Kubernetes](../kubernetes/): running containers across a cluster
- [CI/CD](../ci-cd/): the pipelines that build and deploy images
- [AWS Compute](../aws/compute.html): ECS, Fargate and EKS
