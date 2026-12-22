---
layout: docs
title: "Platform & Cloud"
description: "How code becomes a running service: Linux, containers, Kubernetes, cloud infrastructure, version control and delivery pipelines."
permalink: /docs/technology/
---

This section covers the machinery between a developer's commit and a service that answers requests. The tools look unrelated, but each one hands a specific thing to the next. Following a single change through them is the quickest way to see what each is for.

<figure class="fig fig--wide">
<svg viewBox="0 0 820 408" role="img" aria-label="A change moves from a Git commit through CI, which builds an image, to a registry, then to a manifest applied to Kubernetes, which places a pod on a node where the container runtime starts a Linux process. Terraform provisions the AWS resources underneath">
  <defs><marker id="hub-a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L8 4L0 8z"/></marker></defs>
  <text class="th" x="10" y="22">Ship it</text>
  <text class="t2" x="66" y="22">each step passes on a more concrete name for the same change</text>
  <rect class="w1" x="10" y="38" width="178" height="112" rx="6"/>
  <text class="th" x="24" y="62">1. Git</text>
  <text class="t2" x="24" y="84">You merge a reviewed</text>
  <text class="t2" x="24" y="101">change into main</text>
  <text class="tm" x="24" y="134">commit 9f3c1e7</text>
  <rect class="w1" x="218" y="38" width="178" height="112" rx="6"/>
  <text class="th" x="232" y="62">2. CI</text>
  <text class="t2" x="232" y="84">Tests the commit and</text>
  <text class="t2" x="232" y="101">builds a Docker image</text>
  <text class="tm" x="232" y="134">shop:9f3c1e7</text>
  <rect class="w1" x="426" y="38" width="178" height="112" rx="6"/>
  <text class="th" x="440" y="62">3. Registry</text>
  <text class="t2" x="440" y="84">Stores the image under</text>
  <text class="t2" x="440" y="101">a hash of its contents</text>
  <text class="tm" x="440" y="134">sha256:4be1...</text>
  <rect class="w1" x="634" y="38" width="176" height="112" rx="6"/>
  <text class="th" x="648" y="62">4. Deployment</text>
  <text class="t2" x="648" y="84">CD writes that digest</text>
  <text class="t2" x="648" y="101">into a manifest</text>
  <text class="tm" x="648" y="134">image: shop@sha...</text>
  <path class="edge" d="M188 94H214" marker-end="url(#hub-a)"/>
  <path class="edge" d="M396 94H422" marker-end="url(#hub-a)"/>
  <path class="edge" d="M604 94H630" marker-end="url(#hub-a)"/>
  <text class="th" x="10" y="190">Run it</text>
  <rect class="w2" x="426" y="204" width="384" height="78" rx="6"/>
  <text class="th" x="440" y="228">5. Kubernetes</text>
  <text class="t2" x="440" y="250">Compares the manifest with the cluster, creates</text>
  <text class="t2" x="440" y="266">a pod and picks a node for it</text>
  <path class="edge" d="M722 150V200" marker-end="url(#hub-a)"/>
  <rect class="w2" x="218" y="204" width="178" height="78" rx="6"/>
  <text class="th" x="232" y="228">6. Runtime</text>
  <text class="t2" x="232" y="250">containerd pulls the</text>
  <text class="t2" x="232" y="266">image and unpacks it</text>
  <path class="edge" d="M426 239H400" marker-end="url(#hub-a)"/>
  <rect class="hot" x="10" y="204" width="178" height="78" rx="6"/>
  <text class="th" x="24" y="228">7. Linux process</text>
  <text class="t2" x="24" y="250">Namespaces, cgroups:</text>
  <text class="tm" x="24" y="266">PID 1 in the pod</text>
  <path class="edge" d="M218 239H192" marker-end="url(#hub-a)"/>
  <path class="edge dash" d="M515 150V178H307V200" marker-end="url(#hub-a)"/>
  <text class="t2" x="322" y="170">pull by digest</text>
  <text class="th" x="10" y="314">Underneath</text>
  <rect class="w3" x="10" y="328" width="594" height="66" rx="6"/>
  <text class="th" x="24" y="352">AWS</text>
  <text class="t2" x="24" y="376">machines, networks, load balancers, the registry, the cluster's control plane, IAM</text>
  <rect class="w3" x="634" y="328" width="176" height="66" rx="6"/>
  <text class="th" x="648" y="352">Terraform</text>
  <text class="t2" x="648" y="376">provisions all of it</text>
  <path class="edge" d="M634 361H608" marker-end="url(#hub-a)"/>
</svg>
<figcaption>One change, seven steps. The names matter: a tag such as <code>shop:9f3c1e7</code> can be moved to another image, but a digest cannot, so deploying by digest lets you trace a running process back to exactly one build.</figcaption>
</figure>

Three ideas recur at almost every step:

- **Declare, then reconcile.** Kubernetes manifests and Terraform files both say what should exist, not how to get there. Kubernetes keeps correcting differences continuously; Terraform does so only when you run it.
- **Immutable artifacts.** Commits and image digests are hashes of their contents. You replace them instead of editing them, which is what makes rollback and caching trustworthy.
- **It is all Linux underneath.** A container is an ordinary process with a restricted view of its machine. When every abstraction above it fails to explain a problem, the answer is usually in the [kernel's own accounting](../linux/diagnostics.html).

## Where to start

| If you want to | Read, in order |
|------|-----------------|
| Get productive from nothing | [Git Crash Course](git-crash-course.html), [Docker](docker/), [CI/CD](ci-cd/) |
| Run services on a cluster | [Docker](docker/), [Kubernetes](kubernetes/), [Deployment Strategies](ci-cd/deployment.html) |
| Build cloud infrastructure | [AWS](aws/), [Terraform](terraform/), [Enterprise Patterns](terraform/patterns.html) |
| Debug what is already running | [Linux](../linux/), [Diagnosing a Live System](../linux/diagnostics.html), [Kubernetes Operations](kubernetes/operations.html) |
| Keep a large codebase fast | [Branching Strategies](branching.html), [Monorepos](../advanced/monorepo/), [Please Build](please-build.html) |

## All topics

{% include section-map.html id="platform" %}

## See also

- [Systems & Engineering](../systems/): networking, databases, security, distributed systems, observability and testing
- [AI & Machine Learning](../artificial-intelligence/): models and the pipelines that serve them
- [Reference Sheets](../reference/): command and configuration cheat sheets
