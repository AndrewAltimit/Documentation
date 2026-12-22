---
layout: docs
title: Kubernetes
description: "How Kubernetes runs containers across a cluster: which object does what, what changed recently, and when it is worth the overhead. Current to v1.38 (December 2026)."
permalink: /docs/technology/kubernetes/
---

**Kubernetes** (K8s) is an open-source system for deploying, scaling and operating containerized applications across a cluster of machines. It grew out of Google's internal cluster managers (Borg and Omega), was open-sourced in 2014, and was the first project donated to the Cloud Native Computing Foundation (CNCF). It is now the common substrate for running containers in production, offered as a managed service by every major cloud (EKS, GKE, AKS and others) and by many on-premises distributions.

Its central idea is **declarative reconciliation**: you store a description of the desired state (which images, how many replicas, how they are reached) in the cluster's API, and a set of independent controllers continuously drive the real world toward it. Restarting crashed containers, replacing lost machines, rolling out new versions and scaling with load all follow from that one mechanism.

## One Application, Object by Object

<figure class="fig fig--wide">
<svg viewBox="0 0 720 380" role="img" aria-label="A typical application: clients reach a Gateway, which routes to a Service, which balances over the pods of a Deployment. An autoscaler sets the pod count, a ConfigMap and Secret supply settings, and the pods use a database run by a StatefulSet with a persistent volume.">
<defs><marker id="ka" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L8 4L0 8z"/></marker></defs>
<rect class="box" x="118" y="14" width="590" height="352" rx="10"/><text class="t2" x="132" y="36">namespace: shop</text><rect class="box" x="10" y="120" width="84" height="44" rx="6"/><text x="52" y="147" text-anchor="middle">Clients</text><rect class="w1" x="136" y="112" width="112" height="60" rx="6"/><text class="th" x="192" y="138" text-anchor="middle">Gateway</text><text class="t2" x="192" y="157" text-anchor="middle">+ HTTPRoute</text><rect class="w1" x="284" y="112" width="104" height="60" rx="6"/><text class="th" x="336" y="138" text-anchor="middle">Service</text><text class="t2" x="336" y="157" text-anchor="middle">stable address</text><rect class="w2" x="424" y="70" width="130" height="196" rx="8"/><text class="th" x="489" y="92" text-anchor="middle">Deployment</text><rect class="box" x="438" y="104" width="102" height="40" rx="6"/><text class="tm" x="489" y="129" text-anchor="middle">web-7c9d8-x4k</text><rect class="box" x="438" y="154" width="102" height="40" rx="6"/><text class="tm" x="489" y="179" text-anchor="middle">web-7c9d8-qz2</text><rect class="box" x="438" y="204" width="102" height="40" rx="6"/><text class="tm" x="489" y="229" text-anchor="middle">web-7c9d8-m8t</text><rect class="w3" x="424" y="20" width="130" height="30" rx="6"/><text x="489" y="40" text-anchor="middle">HPA: how many</text><path class="edge" d="M489 50V68" marker-end="url(#ka)"/><rect class="w4" x="284" y="206" width="104" height="60" rx="6"/><text class="th" x="336" y="232" text-anchor="middle">ConfigMap</text><text class="t2" x="336" y="251" text-anchor="middle">and Secret</text><path class="edge" d="M388 236H422" marker-end="url(#ka)"/><path class="edge" d="M94 142H134" marker-end="url(#ka)"/><path class="edge" d="M248 142H282" marker-end="url(#ka)"/><path class="edge" d="M388 142H422" marker-end="url(#ka)"/><rect class="w1" x="590" y="70" width="104" height="48" rx="6"/><text class="th" x="642" y="99" text-anchor="middle">Service db</text><path class="edge" d="M554 94H588" marker-end="url(#ka)"/><rect class="w2" x="590" y="148" width="104" height="118" rx="8"/><text class="th" x="642" y="170" text-anchor="middle">StatefulSet</text><rect class="box" x="602" y="182" width="80" height="34" rx="6"/><text x="642" y="204" text-anchor="middle">Pod db-0</text><text class="t2" x="642" y="246" text-anchor="middle">fixed name</text><path class="edge" d="M642 118V146" marker-end="url(#ka)"/><rect class="w5" x="590" y="294" width="104" height="54" rx="6"/><text class="th" x="642" y="317" text-anchor="middle">Volume</text><text class="t2" x="642" y="336" text-anchor="middle">(PVC)</text><path class="edge" d="M642 266V292" marker-end="url(#ka)"/><rect class="box" x="136" y="294" width="418" height="54" rx="6"/><text class="t2" x="345" y="317" text-anchor="middle">Requests, limits, probes and network policy apply to every pod</text><text class="t2" x="345" y="336" text-anchor="middle">RBAC decides who may change any of these objects</text>
</svg>
<figcaption>One application as Kubernetes sees it. Apart from the pods, which the Deployment and StatefulSet create, each box is an API object you declare. Nothing here names a machine: the scheduler picks the nodes.</figcaption>
</figure>

## Guides

Read the first three pages in order if you are new to Kubernetes. Each later page can be read on its own.

| Page | Read it to |
|------|--------|
| [Architecture and Core Objects](fundamentals.html) | Understand the control plane, the reconciliation loop, Pods, Deployments and labels. Includes a cluster simulator |
| [Networking and Configuration](fundamentals-networking.html) | Follow a packet through a Service, expose an application, write a NetworkPolicy, inject configuration, set up RBAC |
| [Health and Resources](fundamentals-resources.html) | Choose probes, requests and limits, predict scheduling and eviction, and tune the Horizontal Pod Autoscaler |
| [Workloads and Storage](workloads.html) | Run StatefulSets, DaemonSets, Jobs and CronJobs, attach volumes, harden pods |
| [Stateful Workloads](persistence.html) | Run databases: volume binding, StatefulSet guarantees, snapshots, backup and recovery |
| [Operations](operations.html) | Use kubectl and Helm well, troubleshoot by symptom, upgrade a cluster |
| [Advanced Topics](advanced.html) | Extend the API with CRDs and Operators; service mesh, GitOps, multi-tenancy, GPUs |

## Release Status

Kubernetes publishes three minor releases a year, each patched for about 14 months. Control planes are upgraded one minor version at a time, so a cluster needs attention at least once a year. Managed services typically sell extended support beyond the upstream date.

<figure class="fig">
<svg viewBox="0 0 720 212" role="img" aria-label="Support windows of the four Kubernetes minor releases that receive patches in December 2026">
<path class="grid" d="M82 24V184"/><text class="t2" x="82" y="202" text-anchor="middle">Jan 2026</text><path class="grid" d="M208 24V184"/><text class="t2" x="208" y="202" text-anchor="middle">Jul 2026</text><path class="grid" d="M337 24V184"/><text class="t2" x="337" y="202" text-anchor="middle">Jan 2027</text><path class="grid" d="M464 24V184"/><text class="t2" x="464" y="202" text-anchor="middle">Jul 2027</text><path class="grid" d="M593 24V184"/><text class="t2" x="593" y="202" text-anchor="middle">Jan 2028</text><rect class="w4" x="71" y="32" width="307" height="26" rx="4"/><text class="th" x="50" y="50" text-anchor="end">v1.35</text><text class="t2" x="83" y="50">17 Dec 2025</text><text class="t2" x="385" y="50">ends 28 Feb 2027</text><rect class="w1" x="159" y="69" width="303" height="26" rx="4"/><text class="th" x="50" y="87" text-anchor="end">v1.36</text><text class="t2" x="171" y="87">22 Apr 2026</text><text class="t2" x="469" y="87">ends 28 Jun 2027</text><rect class="w1" x="248" y="106" width="299" height="26" rx="4"/><text class="th" x="50" y="124" text-anchor="end">v1.37</text><text class="t2" x="260" y="124">26 Aug 2026</text><text class="t2" x="554" y="124">ends 28 Oct 2027</text><rect class="w1" x="326" y="143" width="307" height="26" rx="4"/><text class="th" x="50" y="161" text-anchor="end">v1.38</text><text class="t2" x="338" y="161">16 Dec 2026</text><text class="t2" x="626" y="161" text-anchor="end">ends 28 Feb 2028</text><path class="axis dash" d="M330 22V184"/><text class="t2" x="335" y="16">22 Dec 2026</text>
</svg>
<figcaption>First release and end of patch support for each minor version. v1.35 is in its last weeks: anything still on it has until 28 February 2027. Source: <a href="https://kubernetes.io/releases/">kubernetes.io/releases</a>.</figcaption>
</figure>

### Recent Changes Worth Knowing

| Change | Release | Where covered |
|--------|---------|---------------|
| Pod-level resource budgets, and resizing them in place, stable | v1.38 | [Health and Resources](fundamentals-resources.html#pod-level-resources) |
| Stricter validation: IPv4 addresses with leading zeros and similar forms are rejected in new or changed fields | v1.38 | [Release notes](https://kubernetes.io/blog/2026/12/16/kubernetes-v1-38-release/) |
| HPA scale to zero (beta, on by default); per-HPA tolerance stable | v1.37 | [Health and Resources](fundamentals-resources.html#scaling-to-zero) |
| User namespaces for pods stable | v1.36 | [Workloads and Storage](workloads.html#workload-security) |
| Service `externalIPs` deprecated | v1.36 | [Networking](fundamentals-networking.html#service-types) |
| In-place resize of container CPU and memory stable | v1.35 | [Health and Resources](fundamentals-resources.html#in-place-resize) |
| cgroup v1 deprecated; the kubelet refuses cgroup v1 hosts by default | v1.35 | [Operations](operations.html#cluster-upgrades) |
| kube-proxy `ipvs` mode deprecated; disabled by default from v1.40, removed in v1.43 | v1.35 | [Networking](fundamentals-networking.html#how-kube-proxy-implements-services) |
| Dynamic Resource Allocation for GPUs and other devices stable | v1.34 | [Advanced Topics](advanced.html#gpus-and-other-accelerators) |
| Community `ingress-nginx` controller retired, March 2026 | | [Networking](fundamentals-networking.html#ingress) |
| Helm 3 security patches end on 10 February 2027; Helm 4 is current | | [Operations](operations.html#helm-4) |

## When Kubernetes Fits

Kubernetes solves hard problems but brings its own operational weight: a control plane to upgrade every few months, networking, storage and security layers to choose and maintain, and a large API to learn. It pays off when that cost is spread over many services or teams.

| Situation | Reasonable choice |
|-----------|-------------------|
| One application, one or a few hosts | Docker Compose or a single VM; a PaaS |
| A handful of stateless services on one cloud | A serverless container service (AWS ECS/Fargate, Google Cloud Run, Azure Container Apps) |
| Many services, several teams, need for self-service deployment | Managed Kubernetes (EKS, GKE, AKS) |
| Portability across clouds or on-premises, or a large platform-engineering investment | Kubernetes, managed or self-hosted |
| Edge, IoT or small footprints | Lightweight distributions (k3s, k0s, MicroK8s) |
| Mixed containers, VMs and binaries with a simpler scheduler | HashiCorp Nomad |

If containers themselves are new to you, start with [Docker](../docker/).

## See also

- [Docker](../docker/): images and containers, the unit Kubernetes schedules
- [Container Runtimes](../container-runtimes.html): containerd, CRI-O and the CRI
- [AWS compute](../aws/compute.html): EKS and the alternatives on AWS
- [Terraform](../terraform/): provisioning clusters and cloud resources as code
- [CI/CD](../ci-cd/): delivery pipelines into a cluster
- [Observability](../../observability/): metrics, logs, traces and SLOs
