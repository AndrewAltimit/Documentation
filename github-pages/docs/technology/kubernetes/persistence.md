---
layout: docs
title: "Kubernetes: Stateful Workloads & Persistence"
description: "How Kubernetes keeps data and identity when Pods move: claims and volumes, StorageClasses, StatefulSets, headless Services, snapshots and disaster recovery."
permalink: /docs/technology/kubernetes/persistence.html
---

Kubernetes treats Pods as disposable, but databases, message brokers and search clusters must keep their data and identity when a Pod is rescheduled. This page explains the pieces that make that possible (claims, volumes, StatefulSets, headless Services), the settings that decide whether data survives a mistake, and how to plan recovery. Feature stages are given as of Kubernetes v1.38 (December 2026).

## The Storage Object Model

Kubernetes separates a *request* for storage from the storage that satisfies it, so that application manifests never name a disk technology, a zone, or a cloud volume ID.

| Object | Scope | Owned by | Answers |
|--------|-------|----------|---------|
| **PersistentVolumeClaim (PVC)** | Namespace | Application author | How much storage, which access mode, which class? |
| **PersistentVolume (PV)** | Cluster | Admin or provisioner | What real storage exists, and where? |
| **StorageClass** | Cluster | Cluster admin | How is a PV created on demand, with which fixed parameters? |
| **VolumeAttributesClass** | Cluster | Cluster admin | Which *mutable* performance settings (IOPS, throughput) apply, and can they change later? |
| **CSI driver** | Node + controller Pods | Storage vendor | How are volumes created, attached, mounted, expanded, and snapshotted? |

The PVC is the contract. A Pod references a PVC by name; the PVC binds to exactly one PV; the PV describes real storage that a CSI driver attaches and mounts. The indirection is what makes the same manifest portable across clouds and on-premises clusters.

```mermaid
flowchart LR
    Pod["Pod<br/>volumes: persistentVolumeClaim data"] -->|by name| PVC["PVC data<br/>20Gi, RWO, class fast-ssd"]
    PVC -->|storageClassName| SC["StorageClass fast-ssd<br/>provisioner ebs.csi.aws.com"]
    SC -->|CSI CreateVolume| PV[("PV pvc-7f3a…<br/>EBS gp3 volume")]
    PVC -.-|bound 1:1| PV
    PV -.->|"CSI attach + mount<br/>on the Pod's node"| Pod
```

Almost all modern storage is provided through **CSI** (Container Storage Interface) drivers running in the cluster. The old in-tree cloud volume plugins (`awsElasticBlockStore`, `gcePersistentDisk`, `azureDisk`, and others) have been migrated to CSI, and existing objects that use them are transparently redirected to the corresponding CSI driver.

### Static and Dynamic Provisioning

**Static provisioning.** An administrator creates PV objects that describe existing storage, such as an NFS export or a pre-existing cloud disk. When a PVC appears, the PV controller binds it to an unbound PV whose capacity, access modes, and `storageClassName` satisfy it. If nothing matches, the PVC stays `Pending`. Static provisioning is mainly used to import existing data.

**Dynamic provisioning.** The common case. The PVC names a StorageClass; the class's CSI provisioner creates a new volume sized to the claim, writes a matching PV, and binds it.

```yaml
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: data
spec:
  accessModes: ["ReadWriteOnce"]
  storageClassName: fast-ssd     # triggers dynamic provisioning
  resources:
    requests:
      storage: 20Gi
```

The `storageClassName` field has three distinct meanings:

| Value | Behaviour |
|-------|-----------|
| A class name | Dynamic provisioning with that class (or static binding to a PV of that class) |
| Omitted | Use the cluster's **default StorageClass** (annotated `storageclass.kubernetes.io/is-default-class: "true"`). If no default exists yet, the PVC waits, and is assigned the default retroactively once one is created (stable since v1.28) |
| `""` (empty string) | Disable dynamic provisioning; bind only to a PV that also has no class |

### Binding Mode: Immediate or WaitForFirstConsumer

The StorageClass field `volumeBindingMode` decides *when* the volume is created.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 262" role="img" aria-label="Immediate binding strands a Pod in the wrong zone; WaitForFirstConsumer creates the disk in the zone the scheduler picked">
  <defs><marker id="kp-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="4" y="18">Immediate</text>
  <text class="t2" x="4" y="36">the disk is created before the Pod is placed</text>
  <rect class="box" x="4" y="46" width="162" height="166" rx="8"/>
  <text class="t2" x="85" y="64" text-anchor="middle">zone a</text>
  <rect class="box" x="174" y="46" width="162" height="166" rx="8"/>
  <text class="t2" x="255" y="64" text-anchor="middle">zone b</text>
  <path class="w2" d="M44 155a41 5 0 0 1 82 0v34a41 5 0 0 1 -82 0z"/><path class="w2" d="M44 155a41 5 0 0 0 82 0"/>
  <text x="85" y="180" text-anchor="middle">disk</text>
  <text class="t2" x="85" y="86" text-anchor="middle">node full</text>
  <rect class="box" x="34" y="94" width="102" height="30" rx="4"/>
  <text class="t2" x="85" y="114" text-anchor="middle">no room</text>
  <rect class="box" x="204" y="94" width="102" height="30" rx="4"/>
  <text class="t2" x="255" y="114" text-anchor="middle">free node</text>
  <path class="s2 dash" d="M206 126L132 158"/>
  <text class="t2" x="196" y="162">cannot attach</text>
  <text class="t2" x="196" y="178">across zones</text>
  <text class="t2" x="4" y="232">1. PVC created: disk lands in zone a.</text>
  <text class="t2" x="4" y="250">2. Only zone b has room. The Pod stays Pending.</text>
  <text class="th" x="380" y="18">WaitForFirstConsumer</text>
  <text class="t2" x="380" y="36">the scheduler goes first</text>
  <rect class="box" x="380" y="46" width="162" height="166" rx="8"/>
  <text class="t2" x="461" y="64" text-anchor="middle">zone a</text>
  <rect class="box" x="550" y="46" width="162" height="166" rx="8"/>
  <text class="t2" x="631" y="64" text-anchor="middle">zone b</text>
  <rect class="box" x="410" y="94" width="102" height="30" rx="4"/>
  <text class="t2" x="461" y="114" text-anchor="middle">no room</text>
  <rect class="w3" x="580" y="94" width="102" height="30" rx="4"/>
  <text x="631" y="114" text-anchor="middle">Pod</text>
  <path class="w3" d="M590 155a41 5 0 0 1 82 0v34a41 5 0 0 1 -82 0z"/><path class="w3" d="M590 155a41 5 0 0 0 82 0"/>
  <text x="631" y="180" text-anchor="middle">disk</text>
  <path class="edge" d="M631 126V148" marker-end="url(#kp-a)"/>
  <text class="t2" x="380" y="232">1. The Pod is assigned to the free node in zone b.</text>
  <text class="t2" x="380" y="250">2. The disk is created in zone b and attached.</text>
</svg>
<figcaption>Zonal disks can only attach to nodes in their own zone, so the order of the two decisions matters.</figcaption>
</figure>

- **Immediate** provisions as soon as the PVC exists, before any Pod is scheduled, so the disk's zone is chosen without knowing where the Pod can run.
- **WaitForFirstConsumer** leaves the PVC `Pending` until a Pod uses it. The scheduler picks a node from the Pod's other constraints and records it on the claim; the provisioner creates the disk in that node's zone, and the PV carries a `nodeAffinity` that keeps the Pod in the zone from then on.

That last point has a cost: once the disk exists, the Pod can only ever run in its zone. A zone outage takes the member down, which is why replicated systems put each member in a different zone.

Use `WaitForFirstConsumer` for any zonal block storage (EBS, Persistent Disk, Azure Disk, local volumes). `Immediate` is only appropriate for storage reachable from every node, such as a regional file service.

## StorageClasses

A StorageClass is a named recipe for creating PVs. A cluster usually offers a few tiers: a default general-purpose class, a high-performance class, and a shared-filesystem class.

```yaml
apiVersion: storage.k8s.io/v1
kind: StorageClass
metadata:
  name: fast-ssd
provisioner: ebs.csi.aws.com
parameters:
  type: gp3
  iops: "5000"
  throughput: "250"          # MiB/s
  encrypted: "true"
reclaimPolicy: Retain          # keep the disk if the PVC is deleted
allowVolumeExpansion: true     # PVCs of this class can grow
volumeBindingMode: WaitForFirstConsumer
```

| Field | Purpose | Recommendation |
|-------|---------|----------------|
| `provisioner` | CSI driver that creates the volume | Match the platform (EBS, PD, Azure Disk, Ceph RBD, Longhorn) |
| `parameters` | Driver-specific settings: disk type, IOPS, encryption, filesystem | Enable encryption at rest |
| `reclaimPolicy` | Fate of the PV when its PVC is deleted (default `Delete`) | `Retain` for irreplaceable data |
| `allowVolumeExpansion` | Whether PVCs can be enlarged in place | `true` |
| `volumeBindingMode` | When to provision | `WaitForFirstConsumer` for zonal storage |
| `allowedTopologies` | Restrict provisioning to certain zones | Use when only some zones have capacity |
| `mountOptions` | Mount flags passed to the node | For example NFS `nconnect=8`, `hard` |

Most StorageClass fields are immutable. To change them, create a new class and migrate.

### Changing Performance Later: VolumeAttributesClass

StorageClass parameters are fixed at creation, so historically moving a database from 3,000 to 10,000 IOPS meant either a new volume and a data copy, or an out-of-band change in the cloud console that Kubernetes knew nothing about. **VolumeAttributesClass** (stable since v1.34) separates *mutable* attributes into their own class. A PVC references one with `volumeAttributesClassName`, and editing that field asks the CSI driver to modify the live volume through the CSI `ModifyVolume` call, without detaching it.

```yaml
apiVersion: storage.k8s.io/v1
kind: VolumeAttributesClass
metadata:
  name: gp3-high
driverName: ebs.csi.aws.com
parameters:          # names are driver-specific
  iops: "10000"
  throughput: "500"
```

```bash
kubectl patch pvc data-postgres-0 \
  -p '{"spec":{"volumeAttributesClassName":"gp3-high"}}'
```

The driver must implement `ModifyVolume`, and the backend's own limits still apply; EBS, for example, allows four modifications per volume in a rolling 24 hours, each starting after the previous one has completed. Progress is reported in the PVC's `status.currentVolumeAttributesClassName` and `status.modifyVolumeStatus`.

### Reclaim Policy and the PV Lifecycle

The reclaim policy is the most consequential storage setting, because it decides whether deleting a PVC also destroys the data.

| Policy | On PVC deletion | Use for |
|--------|-----------------|---------|
| **Delete** | PV and backing volume are deleted | Caches, CI scratch, anything reproducible |
| **Retain** | PV becomes `Released`; the volume and its data survive | Databases and anything you cannot lose |
| **Recycle** | Deprecated; do not use | (Previously scrubbed the volume for reuse) |

```mermaid
stateDiagram-v2
    [*] --> Available: PV created (static) or provisioned
    Available --> Bound: PVC binds
    [*] --> Bound: dynamic provisioning binds immediately
    Bound --> Released: PVC deleted (Retain)
    Bound --> [*]: PVC deleted (Delete), volume removed
    Released --> Available: admin clears spec.claimRef
    Released --> [*]: admin deletes PV and volume
    Bound --> Failed: reclamation error
```

A `Released` PV still records the old claim's UID in `spec.claimRef`, so Kubernetes will not bind it to a new PVC automatically. Reusing it is a deliberate human step: inspect the data, then clear `claimRef` to make the PV `Available`, or pre-bind it by setting `volumeName` on the new PVC. With the `Delete` policy, a PV deletion-protection finalizer (stable since v1.33) ensures the backing volume is also deleted even if someone deletes the PV object before its PVC, preventing orphaned cloud disks.

### Volume Expansion

With `allowVolumeExpansion: true`, a volume is grown by raising the PVC's request. Volumes can never shrink.

```bash
kubectl patch pvc data-postgres-0 \
  -p '{"spec":{"resources":{"requests":{"storage":"50Gi"}}}}'
kubectl get pvc data-postgres-0 -o jsonpath='{.status.allocatedResourceStatuses}'
```

The CSI controller enlarges the backend volume, then the node plugin grows the filesystem. Online expansion of in-use volumes has been stable since v1.24, so no Pod restart is normally needed. If the backend cannot satisfy the new size, the request can be lowered again to a value that still exceeds the current capacity, and Kubernetes retries with the smaller size (recovery from failed expansion, stable since v1.34). Previously the only escape was a manual PV/PVC rebind.

StatefulSet `volumeClaimTemplates` are immutable, so resizing a StatefulSet's storage means patching each PVC individually. Update the template for future replicas by deleting the StatefulSet with `--cascade=orphan` (which leaves Pods and PVCs running) and re-creating it with the larger size.

## Access Modes

Access modes state how a volume may be mounted. They are properties of the storage technology, not preferences.

| Mode | Short | Meaning | Typical backends |
|------|-------|---------|------------------|
| **ReadWriteOnce** | RWO | Read-write by Pods on **one node** | Block storage: EBS, Persistent Disk, Azure Disk, Ceph RBD |
| **ReadOnlyMany** | ROX | Read-only by many nodes | File storage, volumes cloned from snapshots |
| **ReadWriteMany** | RWX | Read-write by many nodes | File storage: EFS, Azure Files, Filestore, NFS, CephFS |
| **ReadWriteOncePod** | RWOP | Read-write by exactly **one Pod** in the cluster | CSI drivers only; stable since v1.29 |

Two traps catch most people:

1. **RWO is per node, not per Pod.** Two Pods scheduled on the same node can both mount an RWO volume read-write. For a guaranteed single writer (for example, to rule out two database primaries during a rollout) use **ReadWriteOncePod**; the scheduler will not place a second Pod that uses the claim.
2. **Block storage cannot be RWX.** A block device attaches to one node at a time, so an RWX claim against an EBS or Persistent Disk class stays `Pending`. Shared read-write access needs a file-based backend, with the consistency and latency costs of a network filesystem. (The exception is multi-attach disks such as EBS io2, which some drivers offer as RWX with `volumeMode: Block`; the application must then coordinate the writers itself.)

The `volumeMode` field is separate: `Filesystem` (default) mounts a formatted filesystem, while `Block` presents a raw block device to the container, which some databases and storage systems prefer.

## StatefulSets: Identity, Storage, and Ordering

A Deployment treats its Pods as interchangeable: random names, no per-Pod storage, and replacement in any order. Clustered stateful systems break that model because each member has a role and its own data: a Postgres primary and its replicas, Kafka brokers that own specific partitions, Elasticsearch nodes that hold specific shards. The **StatefulSet** controller provides the three guarantees they need:

1. **Stable network identity.** Pod names are `<statefulset>-<ordinal>` and survive rescheduling.
2. **Stable per-Pod storage.** Each ordinal gets its own PVC, which follows the Pod to whatever node it lands on.
3. **Ordered, controlled lifecycle.** Creation, scaling, and updates proceed in a predictable order.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 270" role="img" aria-label="When a node is lost, the StatefulSet recreates db-1 with the same name on another node and attaches the same volume">
  <defs><marker id="kp-b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="6" y="18">Before</text>
  <rect class="box" x="6" y="30" width="106" height="86" rx="6"/>
  <text class="t2" x="59" y="48" text-anchor="middle">node 1</text>
  <rect class="w1" x="20" y="58" width="78" height="24" rx="4"/>
  <text class="tm" x="59" y="75" text-anchor="middle">db-0</text>
  <path class="w1" d="M15 183a44 5 0 0 1 88 0v32a44 5 0 0 1 -88 0z"/><path class="w1" d="M15 183a44 5 0 0 0 88 0"/>
  <text class="t2" x="59" y="207" text-anchor="middle">data-db-0</text>
  <path class="edge" d="M59 84V176" marker-end="url(#kp-b)"/>
  <rect class="box" x="118" y="30" width="106" height="86" rx="6"/>
  <text class="t2" x="171" y="48" text-anchor="middle">node 2</text>
  <rect class="w2" x="132" y="58" width="78" height="24" rx="4"/>
  <text class="tm" x="171" y="75" text-anchor="middle">db-1</text>
  <path class="w2" d="M127 183a44 5 0 0 1 88 0v32a44 5 0 0 1 -88 0z"/><path class="w2" d="M127 183a44 5 0 0 0 88 0"/>
  <text class="t2" x="171" y="207" text-anchor="middle">data-db-1</text>
  <path class="edge" d="M171 84V176" marker-end="url(#kp-b)"/>
  <rect class="box" x="230" y="30" width="106" height="86" rx="6"/>
  <text class="t2" x="283" y="48" text-anchor="middle">node 3</text>
  <rect class="w1" x="244" y="58" width="78" height="24" rx="4"/>
  <text class="tm" x="283" y="75" text-anchor="middle">db-2</text>
  <path class="w1" d="M239 183a44 5 0 0 1 88 0v32a44 5 0 0 1 -88 0z"/><path class="w1" d="M239 183a44 5 0 0 0 88 0"/>
  <text class="t2" x="283" y="207" text-anchor="middle">data-db-2</text>
  <path class="edge" d="M283 84V176" marker-end="url(#kp-b)"/>
  <text class="th" x="376" y="18">After node 2 is lost</text>
  <rect class="box" x="376" y="30" width="106" height="86" rx="6"/>
  <text class="t2" x="429" y="48" text-anchor="middle">node 1</text>
  <rect class="w1" x="390" y="58" width="78" height="24" rx="4"/>
  <text class="tm" x="429" y="75" text-anchor="middle">db-0</text>
  <path class="w1" d="M385 183a44 5 0 0 1 88 0v32a44 5 0 0 1 -88 0z"/><path class="w1" d="M385 183a44 5 0 0 0 88 0"/>
  <text class="t2" x="429" y="207" text-anchor="middle">data-db-0</text>
  <rect class="box" x="488" y="30" width="106" height="86" rx="6"/>
  <text class="t2" x="541" y="48" text-anchor="middle">node 2 (lost)</text>
  <path class="w2" d="M497 183a44 5 0 0 1 88 0v32a44 5 0 0 1 -88 0z"/><path class="w2" d="M497 183a44 5 0 0 0 88 0"/>
  <text class="t2" x="541" y="207" text-anchor="middle">data-db-1</text>
  <rect class="box" x="600" y="30" width="106" height="86" rx="6"/>
  <text class="t2" x="653" y="48" text-anchor="middle">node 3</text>
  <rect class="w1" x="614" y="86" width="78" height="24" rx="4"/>
  <text class="tm" x="653" y="103" text-anchor="middle">db-2</text>
  <rect class="w2" x="614" y="56" width="78" height="24" rx="4"/>
  <text class="tm" x="653" y="73" text-anchor="middle">db-1</text>
  <path class="w1" d="M609 183a44 5 0 0 1 88 0v32a44 5 0 0 1 -88 0z"/><path class="w1" d="M609 183a44 5 0 0 0 88 0"/>
  <text class="t2" x="653" y="207" text-anchor="middle">data-db-2</text>
  <path class="edge" d="M429 84V176" marker-end="url(#kp-b)"/>
  <path class="s2" d="M613 70L562 175" marker-end="url(#kp-b)"/>
  <path class="edge" d="M653 112V176" marker-end="url(#kp-b)"/>
  <text class="t2" x="6" y="244">DNS: db-1.db-headless → 10.0.2.17</text>
  <text class="t2" x="376" y="244">DNS: db-1.db-headless → 10.0.3.42</text>
  <text class="t2" x="6" y="262">Peers address members by name, not by IP.</text>
  <text class="t2" x="376" y="262">Same name, same data, new IP and new node.</text>
</svg>
<figcaption>The ordinal ties a name to a claim. The replacement <code>db-1</code> gets the claim <code>data-db-1</code> wherever it runs, and peers find it under the same DNS name.</figcaption>
</figure>

```yaml
apiVersion: apps/v1
kind: StatefulSet
metadata:
  name: postgres
spec:
  serviceName: postgres-headless     # the governing headless Service
  replicas: 3
  podManagementPolicy: OrderedReady  # default; immutable after creation
  updateStrategy:
    type: RollingUpdate
    rollingUpdate:
      partition: 0
  persistentVolumeClaimRetentionPolicy:
    whenDeleted: Retain              # default: keep data if the StatefulSet is deleted
    whenScaled: Retain               # default: keep data for scaled-down ordinals
  selector:
    matchLabels:
      app: postgres
  template:
    metadata:
      labels:
        app: postgres
    spec:
      terminationGracePeriodSeconds: 60
      containers:
      - name: postgres
        image: postgres:18
        env:
        - name: POSTGRES_PASSWORD
          valueFrom:
            secretKeyRef: {name: postgres-auth, key: password}
        ports:
        - containerPort: 5432
          name: pg
        volumeMounts:
        - name: data
          mountPath: /var/lib/postgresql   # PostgreSQL 18+ image layout
  volumeClaimTemplates:              # one PVC per ordinal
  - metadata:
      name: data
    spec:
      accessModes: ["ReadWriteOncePod"]
      storageClassName: fast-ssd
      resources:
        requests:
          storage: 50Gi
```

The mount path matters. From PostgreSQL 18, the official image stores data in a version-specific `PGDATA` (`/var/lib/postgresql/18/docker`) and declares its volume at `/var/lib/postgresql`; for 17 and earlier the volume must be mounted at `/var/lib/postgresql/data`. Mount 17 or earlier at the parent directory and the database goes to an anonymous volume, which is lost when the Pod is replaced. The 18 image refuses to start if it finds a volume at the old path. The image also sets up no replication: this manifest alone gives three independent servers, which is one reason to use an [operator](#operators-over-hand-built-statefulsets).

### Stable Identity

The ordinal is sticky: if `postgres-1` is deleted, its replacement is also `postgres-1` and reattaches `data-postgres-1`. Each Pod carries the labels `statefulset.kubernetes.io/pod-name` and `apps.kubernetes.io/pod-index` (stable since v1.32), so a Service or a monitoring rule can select one specific member. Ordinals start at 0 by default; `.spec.ordinals.start` (stable since v1.31) can start them elsewhere, which lets a StatefulSet be split or migrated across clusters without renumbering members.

When a whole node fails, the replacement is not immediate. Kubernetes cannot tell a dead node from an unreachable one whose Pod is still writing, so the old Pod stays `Terminating` and no second `postgres-1` is created. Once you have confirmed that the machine is off, taint it to release its Pods and volumes at once (non-graceful node shutdown, stable since v1.28):

```bash
kubectl taint node worker-2 node.kubernetes.io/out-of-service=nodeshutdown:NoExecute
```

Deleting the Node object also releases its Pods, and cloud controllers do that automatically when the instance no longer exists. Never apply the taint to a node that may still be running: two writers on one volume corrupt it.

### Per-Ordinal Storage

The controller creates one PVC per Pod from each `volumeClaimTemplate`, named `<template>-<statefulset>-<ordinal>`:

```bash
$ kubectl get pvc -l app=postgres
NAME              STATUS   VOLUME        CAPACITY   ACCESS MODES   STORAGECLASS
data-postgres-0   Bound    pvc-a1b2...   50Gi       RWOP           fast-ssd
data-postgres-1   Bound    pvc-c3d4...   50Gi       RWOP           fast-ssd
data-postgres-2   Bound    pvc-e5f6...   50Gi       RWOP           fast-ssd
```

By default these PVCs **outlive** the StatefulSet: scaling down or deleting it leaves the claims, and their data, in place, and scaling back up reattaches them. `persistentVolumeClaimRetentionPolicy` (stable since v1.32) changes this per event: `whenScaled: Delete` removes the PVCs of ordinals removed by a scale-down, and `whenDeleted: Delete` removes all of them when the StatefulSet is deleted. Neither applies when a Pod is merely rescheduled after a node failure; the existing PVC is always reattached.

### Ordering and Updates

`podManagementPolicy` governs **scaling**:

| | OrderedReady (default) | Parallel |
|---|---|---|
| Scale up | 0, 1, 2 in turn; each waits for the previous to be Running and Ready | All at once |
| Scale down | Highest ordinal first, one at a time | All at once |
| Use when | Members must join an existing quorum in order | Members self-organise (many modern clustered systems) |

`updateStrategy` governs **template changes**, independently of the policy above. The `partition` field turns a rolling update into a staged one:

<figure class="fig">
<svg viewBox="0 0 720 212" role="img" aria-label="A staged StatefulSet rollout: lowering the partition from 5 to 4, 2 and 0 updates members from the highest ordinal down">
  <text class="tm" x="8" y="53">partition: 5</text>
  <rect class="box" x="140" y="34" width="60" height="28" rx="4"/>
  <text x="170" y="53" text-anchor="middle">v1</text>
  <rect class="box" x="206" y="34" width="60" height="28" rx="4"/>
  <text x="236" y="53" text-anchor="middle">v1</text>
  <rect class="box" x="272" y="34" width="60" height="28" rx="4"/>
  <text x="302" y="53" text-anchor="middle">v1</text>
  <rect class="box" x="338" y="34" width="60" height="28" rx="4"/>
  <text x="368" y="53" text-anchor="middle">v1</text>
  <rect class="box" x="404" y="34" width="60" height="28" rx="4"/>
  <text x="434" y="53" text-anchor="middle">v1</text>
  <text class="t2" x="484" y="53">template changed, nothing happens</text>
  <text class="tm" x="8" y="97">partition: 4</text>
  <rect class="box" x="140" y="78" width="60" height="28" rx="4"/>
  <text x="170" y="97" text-anchor="middle">v1</text>
  <rect class="box" x="206" y="78" width="60" height="28" rx="4"/>
  <text x="236" y="97" text-anchor="middle">v1</text>
  <rect class="box" x="272" y="78" width="60" height="28" rx="4"/>
  <text x="302" y="97" text-anchor="middle">v1</text>
  <rect class="box" x="338" y="78" width="60" height="28" rx="4"/>
  <text x="368" y="97" text-anchor="middle">v1</text>
  <rect class="w3" x="404" y="78" width="60" height="28" rx="4"/>
  <text class="th" x="434" y="97" text-anchor="middle">v2</text>
  <text class="t2" x="484" y="97">canary: only db-4</text>
  <text class="tm" x="8" y="141">partition: 2</text>
  <rect class="box" x="140" y="122" width="60" height="28" rx="4"/>
  <text x="170" y="141" text-anchor="middle">v1</text>
  <rect class="box" x="206" y="122" width="60" height="28" rx="4"/>
  <text x="236" y="141" text-anchor="middle">v1</text>
  <rect class="w3" x="272" y="122" width="60" height="28" rx="4"/>
  <text class="th" x="302" y="141" text-anchor="middle">v2</text>
  <rect class="w3" x="338" y="122" width="60" height="28" rx="4"/>
  <text class="th" x="368" y="141" text-anchor="middle">v2</text>
  <rect class="w3" x="404" y="122" width="60" height="28" rx="4"/>
  <text class="th" x="434" y="141" text-anchor="middle">v2</text>
  <text class="t2" x="484" y="141">half-way</text>
  <text class="tm" x="8" y="185">partition: 0</text>
  <rect class="w3" x="140" y="166" width="60" height="28" rx="4"/>
  <text class="th" x="170" y="185" text-anchor="middle">v2</text>
  <rect class="w3" x="206" y="166" width="60" height="28" rx="4"/>
  <text class="th" x="236" y="185" text-anchor="middle">v2</text>
  <rect class="w3" x="272" y="166" width="60" height="28" rx="4"/>
  <text class="th" x="302" y="185" text-anchor="middle">v2</text>
  <rect class="w3" x="338" y="166" width="60" height="28" rx="4"/>
  <text class="th" x="368" y="185" text-anchor="middle">v2</text>
  <rect class="w3" x="404" y="166" width="60" height="28" rx="4"/>
  <text class="th" x="434" y="185" text-anchor="middle">v2</text>
  <text class="t2" x="484" y="185">complete</text>
  <text class="tm" x="170" y="22" text-anchor="middle">db-0</text>
  <text class="tm" x="236" y="22" text-anchor="middle">db-1</text>
  <text class="tm" x="302" y="22" text-anchor="middle">db-2</text>
  <text class="tm" x="368" y="22" text-anchor="middle">db-3</text>
  <text class="tm" x="434" y="22" text-anchor="middle">db-4</text>
</svg>
<figcaption>Ordinals at or above the partition run the new template. Lower the number step by step to widen the rollout; raise it back to stop. If the primary is <code>db-0</code>, it is updated last.</figcaption>
</figure>

| Strategy | Behaviour |
|----------|-----------|
| `RollingUpdate` (default) | Replace Pods from the highest ordinal down, one at a time, waiting for each to become Ready (plus `minReadySeconds`) |
| `RollingUpdate` + `partition: N` | Only ordinals ≥ N are updated; lower ordinals stay on (and are recreated at) the old revision. Used for canaries and staged rollouts |
| `RollingUpdate` + `maxUnavailable` | Replace up to this many Pods at once (beta, enabled by default since v1.37). Speeds up large sets whose members tolerate it |
| `OnDelete` | Never replace automatically; new Pods pick up the template only when you delete old ones. Used when an operator or a human sequences upgrades |
| `Recreate` | Delete every Pod, then create new ones; for software that cannot run two versions at once (beta, enabled by default since v1.38) |

**Stuck rollouts.** With `OrderedReady` and `RollingUpdate`, a template that never becomes Ready halts the rollout at that Pod. Reverting the template is not enough on its own: the controller keeps waiting for the broken Pod. After reverting, delete the Pods that were created from the bad revision so they are recreated from the good one. `podManagementPolicy` cannot be changed on an existing StatefulSet, so switching to `Parallel` is not an option mid-incident.

## Headless Services: DNS for Peers

A normal ClusterIP Service gives one virtual IP and load-balances across Pods, which is exactly wrong when a client must reach a *specific* member, such as the primary or the leader of a partition. A **headless Service** (`clusterIP: None`) allocates no virtual IP. DNS returns the individual Pod addresses instead, and combined with a StatefulSet's `serviceName`, each Pod gets its own stable DNS name.

```yaml
apiVersion: v1
kind: Service
metadata:
  name: postgres-headless
spec:
  clusterIP: None                  # headless
  publishNotReadyAddresses: true   # peers can find each other while bootstrapping
  selector:
    app: postgres
  ports:
  - port: 5432
    name: pg
```

Each Pod is then resolvable as `<pod>.<service>.<namespace>.svc.<cluster-domain>`:

```text
postgres-0.postgres-headless.default.svc.cluster.local
postgres-1.postgres-headless.default.svc.cluster.local
postgres-2.postgres-headless.default.svc.cluster.local
```

`publishNotReadyAddresses: true` matters for clustered systems: members often need to discover each other *before* they pass readiness (forming a quorum is what makes them ready), and by default DNS only publishes Ready Pods. Keep it on the peer-discovery Service only, never on the Service clients use.

A common layout pairs two Services: the headless one for replication and peer discovery, and a regular ClusterIP Service whose selector matches only the current primary (for example `role: primary`) for client writes, with an optional third for read replicas.

## Snapshots, Backup, and Disaster Recovery

### Volume Snapshots

CSI `VolumeSnapshot` objects (stable since v1.20) capture a point-in-time copy of a PVC at the storage layer. They require the external snapshot controller, the snapshot CRDs, and a driver that supports snapshots, which most managed Kubernetes offerings install.

```yaml
apiVersion: snapshot.storage.k8s.io/v1
kind: VolumeSnapshot
metadata:
  name: postgres-0-2026-12-22
spec:
  volumeSnapshotClassName: csi-snapclass
  source:
    persistentVolumeClaimName: data-postgres-0
---
# Restore: a new PVC whose dataSource is the snapshot
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: data-postgres-0-restored
spec:
  storageClassName: fast-ssd
  dataSource:
    apiGroup: snapshot.storage.k8s.io
    kind: VolumeSnapshot
    name: postgres-0-2026-12-22
  accessModes: ["ReadWriteOnce"]
  resources:
    requests:
      storage: 50Gi
```

A PVC can also use another PVC as its `dataSource` to **clone** a volume, and **volume populators** (`dataSourceRef`) fill a new volume from arbitrary custom sources. **VolumeGroupSnapshot** (`groupsnapshot.storage.k8s.io/v1`, stable since v1.36, implemented by the CSI external snapshotter) snapshots several PVCs at the same instant, for applications whose data and logs live on separate volumes.

### Snapshots Are Not Backups

Snapshots are fast and convenient, but two properties disqualify them as the only copy of your data:

1. **Shared fate.** Snapshots usually live in the same storage system, region, and account as the source. A regional outage, an account compromise, or a ransomware actor with delete permissions takes both.
2. **Crash consistency.** A block-level snapshot of a running database captures the disk as if the power had been cut. Well-behaved engines recover from their write-ahead log, but application-consistent copies need the engine's cooperation: a checkpoint or freeze hook before the snapshot, or the engine's own backup tooling.

### A Layered Backup Strategy

| Layer | Tooling | Protects against |
|-------|---------|------------------|
| Volume snapshots | CSI `VolumeSnapshot`, scheduled by Velero or the storage platform | Accidental deletion, fast rollback before risky changes |
| Engine-level backups | Continuous WAL archiving plus base backups (pgBackRest, Barman, CloudNativePG's backup plugin), `mongodump` | Logical corruption, point-in-time recovery, restore to another version |
| Off-site copies | Object storage replicated to another region **and** account, with object lock (immutability) | Regional loss, account compromise, ransomware |
| Cluster state | Velero or GitOps repositories for manifests, plus the layers above for data | Losing the whole cluster; rebuilding namespaces elsewhere |

[Velero](https://velero.io/) is the most widely used open-source tool for the cluster layer. It backs up Kubernetes objects, triggers CSI snapshots or copies volume data to object storage with its file-system backup, and restores whole namespaces into another cluster. Test restores on a schedule and time them; the measurement is your real RTO.

### Recovery Objectives

Two targets drive every disaster-recovery design. The **recovery point objective (RPO)** is how much data you can afford to lose; the **recovery time objective (RTO)** is how long the service may be down.

<figure class="fig">
<svg viewBox="0 0 720 230" role="img" aria-label="Timeline from the last recoverable data through the failure to service restored; RPO is the loss before the failure, RTO the outage after it">
  <defs><marker id="kp-c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <path class="axis" d="M30 120H706" marker-end="url(#kp-c)"/>
  <path class="axis" d="M40 116v8"/>
  <text class="t2" x="40" y="140" text-anchor="middle">00:00</text>
  <path class="axis" d="M170 116v8"/>
  <text class="t2" x="170" y="140" text-anchor="middle">04:00</text>
  <path class="axis" d="M300 116v8"/>
  <text class="t2" x="300" y="140" text-anchor="middle">08:00</text>
  <path class="axis" d="M430 116v8"/>
  <text class="t2" x="430" y="140" text-anchor="middle">12:00</text>
  <path class="axis" d="M560 116v8"/>
  <text class="t2" x="560" y="140" text-anchor="middle">16:00</text>
  <path class="axis" d="M690 116v8"/>
  <text class="t2" x="690" y="140" text-anchor="middle">20:00</text>
  <rect class="fa" x="102" y="96" width="6" height="24" rx="1"/>
  <text class="t2" x="105" y="88" text-anchor="middle">nightly dump</text>
  <path class="s2" d="M495 40V120"/>
  <text class="th" x="495" y="32" text-anchor="middle">failure 14:00</text>
  <rect class="w2" x="105" y="42" width="388" height="24" rx="3"/>
  <text class="t2" x="300" y="58" text-anchor="middle">nightly dump: RPO 12 h of writes lost</text>
  <rect class="w3" x="488" y="96" width="5" height="20" rx="1"/>
  <text class="t2" x="483" y="110" text-anchor="end">WAL streaming: RPO seconds</text>
  <rect class="w3" x="497" y="154" width="11.375" height="22" rx="2"/>
  <text class="t2" x="515" y="170">promote standby: RTO minutes</text>
  <rect class="w4" x="497" y="190" width="130" height="22" rx="3"/>
  <text class="t2" x="562" y="206" text-anchor="middle">restore 4 TiB: 4 h</text>
</svg>
<figcaption>RPO is measured backwards from the failure, RTO forwards. The two are set by different mechanisms: how often data leaves the primary, and how quickly something else can take over. (The restore bar assumes about 300 MiB/s.)</figcaption>
</figure>

For stateful systems the highest-leverage pattern is **asynchronous replication to a standby in another region** (Postgres streaming replication, Kafka MirrorMaker 2 or cluster linking, database-native cross-region replicas) backed by off-site backups. Replication keeps RPO low; the backup is the floor you fall back to when replication faithfully copies a mistake, such as a dropped table.

## Production Patterns

### Operators Over Hand-Built StatefulSets

A StatefulSet provides identity and storage but knows nothing about the software inside it: it cannot promote a replica, rebalance partitions, or take a consistent backup. That knowledge lives in **operators**, controllers that encode an experienced administrator's runbook as a reconcile loop ([Advanced Topics](advanced.html#custom-resource-definitions)). For production databases and brokers an operator is the default choice.

Notably, several leading operators no longer use StatefulSets at all. **CloudNativePG** manages Postgres Pods and PVCs directly, and **Strimzi** manages Kafka brokers through its own `StrimziPodSet` resource. Owning the Pods lets them choose which instance to update or remove, resize storage per instance, and sequence failover in ways the generic StatefulSet ordering cannot express. The storage and identity concepts on this page still apply; only the controller changes.

### PostgreSQL with High Availability

The shape of a highly available Postgres cluster, whether built by an operator or by hand:

- **Three instances**, each with its own RWO or RWOP volume, spread across zones with topology spread constraints.
- **Streaming replication** from the primary to the replicas, discovered through per-instance DNS names.
- **A primary Service** that selects the current primary by label (`role: primary`); failover moves the label, so clients follow the new primary. A read-only Service selects replicas.
- **ReadWriteOncePod** on data volumes, so no second Pod can mount a primary's disk during a botched failover.
- **Continuous WAL archiving to object storage** plus scheduled base backups for point-in-time recovery.

```yaml
# CloudNativePG: the operator creates Pods, PVCs, Services, and backups from this
apiVersion: postgresql.cnpg.io/v1
kind: Cluster
metadata:
  name: orders-db
spec:
  instances: 3
  storage:
    storageClass: fast-ssd
    size: 50Gi
```

With CloudNativePG this produces `orders-db-rw` (primary), `orders-db-ro` (replicas), and `orders-db-r` (any instance) Services, and handles failover and switchover. Other mature Postgres operators include Crunchy Postgres for Kubernetes (PGO), the Zalando Postgres Operator, and Percona's operator; these typically combine StatefulSets with Patroni for failover.

### Kafka: Brokers with Stable Identity

Kafka maps closely onto per-instance identity, because each broker has a fixed node ID and owns specific partition replicas:

- **Node ID from the ordinal or pod-set index**, so partition assignments survive rescheduling.
- **Per-broker DNS names** that each broker advertises. Clients must reach the specific leader of each partition, which a load-balanced ClusterIP would break; external access needs one address per broker (a load balancer or node port each, or a Gateway with TLS passthrough and SNI routing).
- **KRaft** controllers for metadata. Kafka 4.0 (2025) removed ZooKeeper, and current Strimzi releases support only KRaft.
- **A large RWO log volume per broker**, chosen for throughput as much as capacity. Tiered storage can move older log segments to object storage.
- **Durability from replication**, not from the disk: with replication factor 3, `min.insync.replicas=2` and producers using `acks=all`, any one broker and its volume can be lost without losing acknowledged writes.

### Redis and Valkey: Cache or Store

For Redis and its Linux Foundation fork **Valkey**, the right design depends on whether the data can be lost:

| Need | Workload | Storage | Persistence |
|------|----------|---------|-------------|
| Ephemeral cache | Deployment | None or `emptyDir` | Off; the cache re-warms after a restart |
| Durable single instance | StatefulSet, 1 replica | RWO PVC | AOF (append-only file) |
| High availability | StatefulSet + Sentinel | RWO PVC per Pod | AOF + replication; Sentinel promotes a replica |
| Sharded at scale | StatefulSet in cluster mode | RWO PVC per Pod | AOF + replication; keyspace split into 16,384 hash slots |

A pure cache is the one stateful-looking workload that is correctly run as a stateless Deployment: persistence there only adds I/O and slower restarts.

## Common Pitfalls

| Pitfall | Consequence | Remedy |
|---------|-------------|--------|
| Treating RWO as "one Pod" | Two Pods on one node both write the volume | Use `ReadWriteOncePod` for single-writer data |
| Requesting RWX from block storage | PVC `Pending` forever | Use a file backend (EFS, Azure Files, Filestore, CephFS) |
| `Immediate` binding for zonal disks | Volume in one zone, Pod needs another; Pod unschedulable | `volumeBindingMode: WaitForFirstConsumer` |
| `Delete` reclaim policy on the default class | Deleting a PVC (or a namespace) destroys the data | `Retain` for important data, plus backups |
| Snapshots as the only backup | Snapshot lost with the source; crash-consistent only | Engine-level backups, off-site, immutable |
| Expecting StatefulSet deletion to remove data | Orphaned PVCs and cloud disks keep costing money | Clean up deliberately, or set `persistentVolumeClaimRetentionPolicy` |
| Editing `volumeClaimTemplates` to resize | Update rejected (field is immutable) | Patch each PVC; re-create the StatefulSet with `--cascade=orphan` |
| Wrong mount path for the database image | Data written to an ephemeral anonymous volume, or the container refuses to start | Mount where the image declares its volume (Postgres 18+: `/var/lib/postgresql`) |
| Rollout stuck on an un-Ready ordinal | Update halts indefinitely | Revert the template, then delete the Pods from the bad revision |

## See Also

- [Workloads & Storage](workloads.html): the other workload controllers and the ephemeral volume types
- [Networking & Configuration](fundamentals-networking.html): Services, headless Services, and DNS
- [Advanced Topics](advanced.html#operators-and-the-reconcile-loop): how operators work
- [Distributed Databases](../database-design/distributed-and-nosql.html): replication and consistency from the database's side
- [AWS Storage](../aws/storage.html): EBS, EFS, and snapshots behind the CSI drivers
