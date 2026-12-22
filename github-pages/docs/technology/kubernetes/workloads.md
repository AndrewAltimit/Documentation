---
layout: docs
title: "Kubernetes: Workloads & Storage"
description: "The controllers that run Pods (Deployment, StatefulSet, DaemonSet, Job, CronJob), how rollouts and autoscaling behave, the volume types, and workload security."
permalink: /docs/technology/kubernetes/workloads.html
---

Kubernetes runs applications through **workload controllers**: API objects that create and replace Pods to match a declared shape. This page helps you pick one, predict what a rollout or an autoscaler will do before you try it in production, choose a volume type, and lock a workload down. Feature stages are given as of Kubernetes v1.38 (December 2026).

[Architecture & Core Objects](fundamentals.html) introduces Pods, ReplicaSets and Deployments; [Stateful Workloads](persistence.html) is the reference for storage and StatefulSets; [Health & Resources](fundamentals-resources.html) covers probes, requests and limits, and the autoscaler's algorithm.

## Choosing a Workload Controller

Every controller manages Pods from a template; they differ in *how many* Pods, *where*, and *for how long*.

<figure class="fig">
<svg viewBox="0 0 720 372" role="img" aria-label="Where four workload controllers place their Pods on three nodes: a Deployment, a StatefulSet with one disk per Pod, a DaemonSet with one Pod per node, and a Job whose Pods finish">
  <rect class="box" x="4" y="4" width="346" height="178" rx="8"/>
  <text class="th" x="18" y="26">Deployment</text>
  <text class="t2" x="18" y="44">4 interchangeable replicas, placed anywhere</text>
  <rect class="box" x="18" y="56" width="103" height="112" rx="5"/>
  <text class="t2" x="69" y="160" text-anchor="middle">node 1</text>
  <rect class="box" x="125" y="56" width="103" height="112" rx="5"/>
  <text class="t2" x="176" y="160" text-anchor="middle">node 2</text>
  <rect class="box" x="232" y="56" width="103" height="112" rx="5"/>
  <text class="t2" x="283" y="160" text-anchor="middle">node 3</text>
  <rect class="w1" x="26" y="66" width="87" height="24" rx="4"/>
  <text class="tm" x="69.5" y="82.5" text-anchor="middle">web-x7k2p</text>
  <rect class="w1" x="133" y="66" width="87" height="24" rx="4"/>
  <text class="tm" x="176.5" y="82.5" text-anchor="middle">web-m4qzd</text>
  <rect class="w1" x="240" y="66" width="87" height="24" rx="4"/>
  <text class="tm" x="283.5" y="82.5" text-anchor="middle">web-9rwtb</text>
  <rect class="w1" x="133" y="96" width="87" height="24" rx="4"/>
  <text class="tm" x="176.5" y="112.5" text-anchor="middle">web-c8vjn</text>
  <rect class="box" x="370" y="4" width="346" height="178" rx="8"/>
  <text class="th" x="384" y="26">StatefulSet</text>
  <text class="t2" x="384" y="44">3 members, each with a name and a disk</text>
  <rect class="box" x="384" y="56" width="103" height="112" rx="5"/>
  <text class="t2" x="435" y="160" text-anchor="middle">node 1</text>
  <rect class="box" x="491" y="56" width="103" height="112" rx="5"/>
  <text class="t2" x="542" y="160" text-anchor="middle">node 2</text>
  <rect class="box" x="598" y="56" width="103" height="112" rx="5"/>
  <text class="t2" x="649" y="160" text-anchor="middle">node 3</text>
  <rect class="w2" x="392" y="66" width="87" height="24" rx="4"/>
  <text class="tm" x="435.5" y="82.5" text-anchor="middle">db-0</text>
  <path class="edge" d="M435.5 90v13"/>
  <path class="w2" d="M400 108a35.5 5 0 0 1 71 0v24a35.5 5 0 0 1 -71 0z"/><path class="w2" d="M400 108a35.5 5 0 0 0 71 0"/>
  <text class="t2" x="435.5" y="127" text-anchor="middle">data-db-0</text>
  <rect class="w2" x="499" y="66" width="87" height="24" rx="4"/>
  <text class="tm" x="542.5" y="82.5" text-anchor="middle">db-1</text>
  <path class="edge" d="M542.5 90v13"/>
  <path class="w2" d="M507 108a35.5 5 0 0 1 71 0v24a35.5 5 0 0 1 -71 0z"/><path class="w2" d="M507 108a35.5 5 0 0 0 71 0"/>
  <text class="t2" x="542.5" y="127" text-anchor="middle">data-db-1</text>
  <rect class="w2" x="606" y="66" width="87" height="24" rx="4"/>
  <text class="tm" x="649.5" y="82.5" text-anchor="middle">db-2</text>
  <path class="edge" d="M649.5 90v13"/>
  <path class="w2" d="M614 108a35.5 5 0 0 1 71 0v24a35.5 5 0 0 1 -71 0z"/><path class="w2" d="M614 108a35.5 5 0 0 0 71 0"/>
  <text class="t2" x="649.5" y="127" text-anchor="middle">data-db-2</text>
  <rect class="box" x="4" y="190" width="346" height="178" rx="8"/>
  <text class="th" x="18" y="212">DaemonSet</text>
  <text class="t2" x="18" y="230">exactly one Pod on every node</text>
  <rect class="box" x="18" y="242" width="103" height="112" rx="5"/>
  <text class="t2" x="69" y="346" text-anchor="middle">node 1</text>
  <rect class="box" x="125" y="242" width="103" height="112" rx="5"/>
  <text class="t2" x="176" y="346" text-anchor="middle">node 2</text>
  <rect class="box" x="232" y="242" width="103" height="112" rx="5"/>
  <text class="t2" x="283" y="346" text-anchor="middle">node 3</text>
  <rect class="w3" x="26" y="252" width="87" height="24" rx="4"/>
  <text class="tm" x="69.5" y="268.5" text-anchor="middle">log-b5fzk</text>
  <rect class="w3" x="133" y="252" width="87" height="24" rx="4"/>
  <text class="tm" x="176.5" y="268.5" text-anchor="middle">log-tq8ds</text>
  <rect class="w3" x="240" y="252" width="87" height="24" rx="4"/>
  <text class="tm" x="283.5" y="268.5" text-anchor="middle">log-w2hpl</text>
  <rect class="box" x="370" y="190" width="346" height="178" rx="8"/>
  <text class="th" x="384" y="212">Job</text>
  <text class="t2" x="384" y="230">completions: 5, parallelism: 2</text>
  <rect class="box" x="384" y="242" width="103" height="112" rx="5"/>
  <text class="t2" x="435" y="346" text-anchor="middle">node 1</text>
  <rect class="box" x="491" y="242" width="103" height="112" rx="5"/>
  <text class="t2" x="542" y="346" text-anchor="middle">node 2</text>
  <rect class="box" x="598" y="242" width="103" height="112" rx="5"/>
  <text class="t2" x="649" y="346" text-anchor="middle">node 3</text>
  <rect class="box" x="392" y="252" width="87" height="24" rx="4"/>
  <text class="t2" x="435.5" y="268.5" text-anchor="middle">job-0 done</text>
  <rect class="box" x="499" y="252" width="87" height="24" rx="4"/>
  <text class="t2" x="542.5" y="268.5" text-anchor="middle">job-1 done</text>
  <rect class="box" x="606" y="252" width="87" height="24" rx="4"/>
  <text class="t2" x="649.5" y="268.5" text-anchor="middle">job-2 done</text>
  <rect class="w4" x="392" y="282" width="87" height="24" rx="4"/>
  <text class="tm" x="435.5" y="298.5" text-anchor="middle">job-3</text>
  <rect class="w4" x="606" y="282" width="87" height="24" rx="4"/>
  <text class="tm" x="649.5" y="298.5" text-anchor="middle">job-4</text>
</svg>
<figcaption>The same three nodes under four controllers. What differs is what the controller counts: replicas, named members, nodes, or successful completions.</figcaption>
</figure>

| Controller | Runs | Pod identity | Typical workloads |
|------------|------|--------------|-------------------|
| **Deployment** | N interchangeable replicas, indefinitely | Random names, no per-Pod storage | Web services, APIs, stateless workers |
| **StatefulSet** | N ordered replicas, indefinitely | Stable names (`db-0`, `db-1`) and per-Pod volumes | Databases, brokers, consensus systems |
| **DaemonSet** | One Pod per (selected) node | Tied to its node | Log shippers, metrics agents, CNI and CSI node plugins |
| **Job** | Pods until a number of completions succeed | Optional completion index | Batch processing, migrations, ML training |
| **CronJob** | A Job on a schedule | One Job per run | Backups, reports, periodic clean-up |

```mermaid
flowchart TD
    Q1{"Does it run to<br/>completion?"} -- yes --> Q2{"On a schedule?"}
    Q2 -- yes --> CJ[CronJob]
    Q2 -- no --> J[Job]
    Q1 -- no --> Q3{"One copy on<br/>every node?"}
    Q3 -- yes --> DS[DaemonSet]
    Q3 -- no --> Q4{"Needs stable identity<br/>or per-replica storage?"}
    Q4 -- yes --> Q5{"A mature operator<br/>exists for it?"}
    Q5 -- yes --> OP["Operator<br/>(custom resource)"]
    Q5 -- no --> SS[StatefulSet]
    Q4 -- no --> D[Deployment]
```

A bare Pod has no controller: if its node fails, nothing recreates it. Use bare Pods only for one-off debugging.

## Deployments: Predicting a Rollout

A Deployment replaces Pods by running two ReplicaSets side by side and shifting replicas from the old to the new. Two numbers bound every step. With `replicas: 10` and the default 25% for both:

- `maxSurge` rounds **up**: at most 10 + 3 = 13 Pods requested at once.
- `maxUnavailable` rounds **down**: at least 10 − 2 = 8 Pods available at all times.

The controller creates 3 new Pods straight away, removes 2 old ones, and uses the freed room for 2 more new Pods. It then waits: five new Pods are starting, and nothing else moves until one is *available* (Ready for `minReadySeconds`). With a 20-second start-up the rollout takes two such waits, 40 seconds. With `maxSurge: 1, maxUnavailable: 0` it takes ten, 200 seconds, but never drops below full capacity.

{% include lab.html id="rolling-update" title="Rolling update of ten replicas" caption="Start with the defaults, then choose the bad image: the rollout stops with 8 old Pods still serving. Now remove the readiness probe and watch the controller replace every old Pod before a single new one can answer. Move the pointer over the chart to read off a moment." %}

Three consequences are worth remembering:

- **The readiness probe is the safety mechanism.** The controller only knows what the probe tells it. Without one, a container that has started counts as available, and a slow or broken version replaces the old one within seconds.
- **A bad image stalls, it does not roll back.** After `progressDeadlineSeconds` (600 by default) the Deployment reports `ProgressDeadlineExceeded` and keeps waiting. Run `kubectl rollout undo deployment/web`, or let the delivery tool do it (`helm upgrade --rollback-on-failure`, Argo Rollouts, Flagger).
- **`maxSurge` counts requested Pods, not running ones.** Pods that are shutting down are not included, so nodes briefly need room for more than `replicas + maxSurge`. The count appears in `.status.terminatingReplicas` (beta, on by default since v1.35).

Set `maxUnavailable: 0` when every replica is needed for the load, `maxSurge: 0` when there is no spare capacity (a GPU per Pod, for example), and `strategy.type: Recreate` when two versions must never run together. The strategy fields and the ReplicaSet mechanics are described in [Architecture & Core Objects](fundamentals.html#deployments).

## StatefulSets

A StatefulSet gives each replica a stable name (`db-0`, `db-1`), a stable DNS entry through a headless Service, and its own PersistentVolumeClaim. Pods are created in ordinal order and updated from the highest ordinal down. Use one when replicas are *not* interchangeable: each has its own data or its own role.

For production databases, prefer an **operator** (CloudNativePG, Strimzi and similar) that understands the software's failover and backup procedures. Ordering guarantees, stuck rollouts, DNS and backup are covered in [Stateful Workloads](persistence.html#statefulsets-identity-storage-and-ordering).

## DaemonSets

A **DaemonSet** runs one copy of a Pod on every node, or on every node matching a `nodeSelector` or node affinity. When a node joins the cluster it receives the Pod; when the node leaves, the Pod is garbage-collected. DaemonSets are how node-level infrastructure is deployed: log collectors, metrics exporters, the kube-proxy and CNI agents, CSI node plugins, and security sensors.

```yaml
apiVersion: apps/v1
kind: DaemonSet
metadata:
  name: log-agent
  namespace: logging
spec:
  selector:
    matchLabels:
      app: log-agent
  updateStrategy:
    type: RollingUpdate
    rollingUpdate:
      maxUnavailable: 10%    # update 10% of nodes at a time
  template:
    metadata:
      labels:
        app: log-agent
    spec:
      priorityClassName: system-node-critical   # evicted last under pressure
      tolerations:
      - operator: Exists                          # run on tainted nodes too
      containers:
      - name: fluent-bit
        image: fluent/fluent-bit:5.2.2
        resources:
          requests: {cpu: 50m, memory: 64Mi}
          limits: {memory: 256Mi}
        volumeMounts:
        - name: varlog
          mountPath: /var/log
          readOnly: true
      volumes:
      - name: varlog
        hostPath:
          path: /var/log
```

Points specific to DaemonSets:

- **Scheduling.** DaemonSet Pods are placed by the default scheduler (with node affinity pinning each Pod to its node), and the controller automatically adds tolerations for conditions such as `not-ready`, `unreachable`, and `disk-pressure`, so agents keep running on unhealthy nodes. Tolerating *all* taints, as above, is appropriate for true infrastructure agents and wrong for ordinary applications.
- **Updates.** `RollingUpdate` replaces Pods node by node, governed by `maxUnavailable`. Setting `maxSurge` instead starts the new Pod before stopping the old one on each node, which avoids a gap in coverage for agents that can briefly run twice. `OnDelete` updates a node only when its Pod is deleted manually.
- **Resource cost multiplies.** A request of 100m CPU is 100m on *every* node. Keep agent requests small and set a memory limit, because a leaking agent on every node degrades the whole cluster at once.
- **Priority.** Give node-critical agents a high `priorityClassName` so the kubelet evicts them last under resource pressure.

## Jobs

A **Job** runs Pods until a specified number complete successfully, retrying failures up to a limit. Where a Deployment keeps Pods running, a Job is done when its work is done.

| Field | Meaning | Default |
|-------|---------|---------|
| `completions` | Successful Pods required for the Job to succeed | 1 |
| `parallelism` | Maximum Pods running at once | 1 |
| `completionMode` | `NonIndexed`, or `Indexed`: each Pod gets a completion index (0 to completions−1) in the `JOB_COMPLETION_INDEX` env var and a stable hostname | `NonIndexed` |
| `backoffLimit` | Pod failures tolerated before the Job fails, with exponential back-off between retries | 6 |
| `backoffLimitPerIndex` | Retry budget per index in Indexed Jobs, so one bad shard cannot consume the whole budget (stable since v1.33) | unset |
| `podFailurePolicy` | Rules on exit codes and Pod conditions: `FailJob`, `FailIndex`, `Ignore`, or `Count` (stable since v1.31) | unset |
| `successPolicy` | Declare success early, for example when index 0 (a leader) succeeds (stable since v1.33) | all completions |
| `podReplacementPolicy` | `Failed`: start a replacement only once the old Pod has fully terminated, avoiding two copies at once (stable since v1.34) | `TerminatingOrFailed`; `Failed` if `podFailurePolicy` is set |
| `activeDeadlineSeconds` | Wall-clock limit for the whole Job | none |
| `ttlSecondsAfterFinished` | Delete the finished Job and its Pods after this many seconds | none (kept forever) |
| `suspend` | Pause the Job (no new Pods); used by batch queueing systems such as Kueue | false |

An Indexed Job that processes 100 shards, ten at a time, fails fast on a known bad exit code, and does not count node disruptions against its retry budget:

```yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: reindex-shards
spec:
  completions: 100
  parallelism: 10
  completionMode: Indexed
  backoffLimitPerIndex: 2           # each shard may fail twice
  maxFailedIndexes: 5               # give up if more than 5 shards fail
  ttlSecondsAfterFinished: 86400
  podFailurePolicy:
    rules:
    - action: FailIndex             # exit 42 = bad input; don't retry this shard
      onExitCodes:
        containerName: worker
        operator: In
        values: [42]
    - action: Ignore                # preemption, drain, eviction: retry for free
      onPodConditions:
      - type: DisruptionTarget
  template:
    spec:
      restartPolicy: Never          # required by podFailurePolicy
      containers:
      - name: worker
        image: registry.example.com/reindexer:3.2
        args: ["--shard=$(JOB_COMPLETION_INDEX)"]
        resources:
          requests: {cpu: "1", memory: 2Gi}
          limits: {memory: 2Gi}
```

`restartPolicy: OnFailure` restarts failed containers in place instead of creating new Pods; it is simpler, but the Pod-level policies above require `Never`. For batch at scale, **Kueue** (quota and queueing), **JobSet** (groups of related Jobs) and Kubeflow Trainer build on the Job API rather than replacing it; gang scheduling is covered in [Advanced Topics](advanced.html#batch-ai-and-gang-scheduling).

## CronJobs

A **CronJob** creates a Job on a cron schedule. The schedule is the easy part. What needs a decision is what happens when a run is still going, or the controller was down, at the next scheduled time.

```yaml
apiVersion: batch/v1
kind: CronJob
metadata:
  name: nightly-backup
spec:
  schedule: "30 2 * * *"            # 02:30 every day
  timeZone: "Europe/London"          # IANA zone; stable since v1.27
  concurrencyPolicy: Forbid          # never run two at once
  startingDeadlineSeconds: 600       # a run more than 10 min late is dropped
  successfulJobsHistoryLimit: 3
  failedJobsHistoryLimit: 5
  jobTemplate:
    spec:
      backoffLimit: 2
      activeDeadlineSeconds: 3600
      template:
        spec:
          restartPolicy: Never
          containers:
          - name: backup
            image: registry.example.com/pg-backup:1.8
```

<figure class="fig">
<svg viewBox="0 0 720 322" role="img" aria-label="Timeline of a CronJob scheduled every five minutes whose second run takes eight minutes, under four concurrency settings">
  <path class="grid" d="M178 34V286"/>
  <text class="t2" x="178" y="24" text-anchor="middle">0 min</text>
  <path class="grid" d="M280 34V286"/>
  <text class="t2" x="280" y="24" text-anchor="middle">5 min</text>
  <path class="grid" d="M382 34V286"/>
  <text class="t2" x="382" y="24" text-anchor="middle">10 min</text>
  <path class="grid" d="M484 34V286"/>
  <text class="t2" x="484" y="24" text-anchor="middle">15 min</text>
  <path class="grid" d="M586 34V286"/>
  <text class="t2" x="586" y="24" text-anchor="middle">20 min</text>
  <path class="grid" d="M688 34V286"/>
  <text class="t2" x="688" y="24" text-anchor="middle">25 min</text>
  <text class="tm" x="8" y="24">schedule: */5</text>
  <text class="th" x="8" y="64">Allow</text>
  <text class="t2" x="8" y="81">overlaps</text>
  <path class="grid" d="M8 98H712"/>
  <rect class="w1" x="178" y="46" width="59.2" height="22" rx="4"/>
  <text class="t2" x="207.6" y="61.5" text-anchor="middle">#1</text>
  <rect class="w2" x="280" y="46" width="161.2" height="22" rx="4"/>
  <text class="t2" x="360.6" y="61.5" text-anchor="middle">#2</text>
  <rect class="w1" x="382" y="70" width="59.2" height="22" rx="4"/>
  <text class="t2" x="411.6" y="85.5" text-anchor="middle">#3</text>
  <rect class="w1" x="484" y="46" width="59.2" height="22" rx="4"/>
  <text class="t2" x="513.6" y="61.5" text-anchor="middle">#4</text>
  <rect class="w1" x="586" y="46" width="59.2" height="22" rx="4"/>
  <text class="t2" x="615.6" y="61.5" text-anchor="middle">#5</text>
  <text class="th" x="8" y="126">Forbid</text>
  <text class="t2" x="8" y="143">no deadline</text>
  <path class="grid" d="M8 160H712"/>
  <rect class="w1" x="178" y="116" width="59.2" height="22" rx="4"/>
  <text class="t2" x="207.6" y="131.5" text-anchor="middle">#1</text>
  <rect class="w2" x="280" y="116" width="161.2" height="22" rx="4"/>
  <text class="t2" x="360.6" y="131.5" text-anchor="middle">#2</text>
  <rect class="w4" x="443.2" y="116" width="59.2" height="22" rx="4"/>
  <text class="t2" x="472.8" y="131.5" text-anchor="middle">#3</text>
  <rect class="w4" x="504.4" y="116" width="59.2" height="22" rx="4"/>
  <text class="t2" x="534" y="131.5" text-anchor="middle">#4</text>
  <rect class="w1" x="586" y="116" width="59.2" height="22" rx="4"/>
  <text class="t2" x="615.6" y="131.5" text-anchor="middle">#5</text>
  <text class="t2" x="447.2" y="153">started late</text>
  <text class="th" x="8" y="188">Forbid</text>
  <text class="t2" x="8" y="205">60 s deadline</text>
  <path class="grid" d="M8 222H712"/>
  <rect class="w1" x="178" y="178" width="59.2" height="22" rx="4"/>
  <text class="t2" x="207.6" y="193.5" text-anchor="middle">#1</text>
  <rect class="w2" x="280" y="178" width="161.2" height="22" rx="4"/>
  <text class="t2" x="360.6" y="193.5" text-anchor="middle">#2</text>
  <rect class="w1" x="484" y="178" width="59.2" height="22" rx="4"/>
  <text class="t2" x="513.6" y="193.5" text-anchor="middle">#4</text>
  <rect class="w1" x="586" y="178" width="59.2" height="22" rx="4"/>
  <text class="t2" x="615.6" y="193.5" text-anchor="middle">#5</text>
  <text class="t2" x="463.6" y="215" text-anchor="middle">#3 never runs</text>
  <text class="th" x="8" y="250">Replace</text>
  <text class="t2" x="8" y="267">kills the old run</text>
  <path class="grid" d="M8 284H712"/>
  <rect class="w1" x="178" y="240" width="59.2" height="22" rx="4"/>
  <text class="t2" x="207.6" y="255.5" text-anchor="middle">#1</text>
  <rect class="w2" x="280" y="240" width="100" height="22" rx="4"/>
  <text class="t2" x="330" y="255.5" text-anchor="middle">#2</text>
  <rect class="w1" x="382" y="240" width="59.2" height="22" rx="4"/>
  <text class="t2" x="411.6" y="255.5" text-anchor="middle">#3</text>
  <rect class="w1" x="484" y="240" width="59.2" height="22" rx="4"/>
  <text class="t2" x="513.6" y="255.5" text-anchor="middle">#4</text>
  <rect class="w1" x="586" y="240" width="59.2" height="22" rx="4"/>
  <text class="t2" x="615.6" y="255.5" text-anchor="middle">#5</text>
  <text class="t2" x="378" y="277" text-anchor="end">#2 terminated</text>
  <text class="t2" x="8" y="310">Run #2 is slow (8 min instead of 3).</text>
</svg>
<figcaption>A slow run meets the next schedule. <code>Forbid</code> alone does not drop run #3: the controller starts the most recent missed run as soon as the slow one finishes, unless <code>startingDeadlineSeconds</code> has expired.</figcaption>
</figure>

| Field | Options and behaviour |
|-------|----------------------|
| `concurrencyPolicy` | `Allow` (default): runs may overlap. `Forbid`: do not start a run while one is active. `Replace`: kill the running Job and start the new one |
| `startingDeadlineSeconds` | How late a run may start. Unset means no limit, so a missed run starts as soon as it can. Values under 10 are unsafe because the controller checks every 10 seconds |
| `timeZone` | Interpret `schedule` in an IANA time zone instead of the controller's. Local times that daylight saving skips or repeats (often 01:00 to 03:00) may run zero times or twice |
| `suspend` | Stop creating Jobs. On resume, without a deadline, the most recent missed run starts immediately |

After an outage the controller starts one Job for the most recent missed schedule, never one per missed run. In rare cases a run can also be created twice or not at all, so make scheduled work **idempotent**.

## Sidecar Containers

A **sidecar** is a helper container that runs beside the main container for the Pod's whole life: a log shipper, a mesh proxy, a secrets refresher. Declare it as an init container with `restartPolicy: Always` (stable since v1.33):

```yaml
spec:
  initContainers:
  - name: log-shipper
    image: fluent/fluent-bit:5.2.2
    restartPolicy: Always          # this line makes it a sidecar
  containers:
  - name: app
    image: registry.example.com/app:4.1
```

Declared this way it starts before the application, stops after it, and does not keep a Job from completing. Listed under `containers` instead, it does none of those. The full lifecycle and the related patterns are in [Operations](operations.html#native-sidecars).

## Storage at a Glance

Container filesystems are ephemeral: when a container restarts, anything it wrote to its own filesystem is gone. **Volumes** attach storage to a Pod with a defined lifetime, and choosing one is mostly a question of what the data has to outlive.

<figure class="fig">
<svg viewBox="0 0 720 250" role="img" aria-label="Which storage survives a container restart, a Pod moving to another node, and deletion of the claim">
  <path class="edge dash" d="M280 44V236"/>
  <text class="t2" x="280" y="20" text-anchor="middle">container</text>
  <text class="t2" x="280" y="36" text-anchor="middle">restarts</text>
  <path class="edge dash" d="M430 44V236"/>
  <text class="t2" x="430" y="20" text-anchor="middle">Pod replaced on</text>
  <text class="t2" x="430" y="36" text-anchor="middle">another node</text>
  <path class="edge dash" d="M590 44V236"/>
  <text class="t2" x="590" y="20" text-anchor="middle">PVC deleted</text>
  <text class="t2" x="590" y="36" text-anchor="middle">(reclaim: Retain)</text>
  <text class="th" x="8" y="66">Container filesystem</text>
  <text class="t2" x="8" y="82">writable layer</text>
  <rect class="w2" x="156" y="54" width="122" height="28" rx="4"/>
  <text class="t2" x="217" y="73" text-anchor="middle">data A</text>
  <rect class="box" x="282" y="54" width="146" height="28" rx="4"/>
  <text class="t2" x="355" y="73" text-anchor="middle">empty</text>
  <rect class="box" x="432" y="54" width="278" height="28" rx="4"/>
  <text class="t2" x="571" y="73" text-anchor="middle">empty</text>
  <text class="th" x="8" y="114">emptyDir</text>
  <text class="t2" x="8" y="130">on the node</text>
  <rect class="w4" x="156" y="102" width="272" height="28" rx="4"/>
  <text class="t2" x="292" y="121" text-anchor="middle">data A</text>
  <rect class="box" x="432" y="102" width="278" height="28" rx="4"/>
  <text class="t2" x="571" y="121" text-anchor="middle">empty</text>
  <text class="th" x="8" y="162">PVC</text>
  <text class="t2" x="8" y="178">on a network disk</text>
  <rect class="w1" x="156" y="150" width="432" height="28" rx="4"/>
  <text class="t2" x="372" y="169" text-anchor="middle">data A, re-attached to the new node</text>
  <rect class="w1" x="592" y="150" width="118" height="28" rx="4"/>
  <text class="t2" x="651" y="169" text-anchor="middle">PV Released</text>
  <text class="th" x="8" y="210">hostPath</text>
  <text class="t2" x="8" y="226">path on one node</text>
  <rect class="w3" x="156" y="198" width="272" height="28" rx="4"/>
  <text class="t2" x="292" y="217" text-anchor="middle">data A</text>
  <rect class="box" x="432" y="198" width="278" height="28" rx="4"/>
  <text class="t2" x="571" y="217" text-anchor="middle">new node's files, whatever they are</text>
</svg>
<figcaption>What each kind of volume survives. Only the claim follows the Pod to another node; with <code>reclaimPolicy: Delete</code> its last segment would be gone too.</figcaption>
</figure>

| Volume type | Lifetime | Use for |
|-------------|----------|---------|
| `emptyDir` | The Pod (survives container restarts) | Scratch space, caches, sharing files between containers; `medium: Memory` for tmpfs |
| `configMap`, `secret`, `downwardAPI`, `projected` | The Pod; content updated from the API | Configuration files, credentials, Pod metadata, bound service-account tokens |
| `image` | The Pod; read-only | Mounting an OCI image or artifact (model weights, static data) without baking it into the app image (stable since v1.36) |
| Generic ephemeral volume | The Pod; provisioned through a StorageClass | Large per-Pod scratch space that the node disk cannot provide |
| `persistentVolumeClaim` | Independent of any Pod | Durable data: databases, uploads, queues |
| `hostPath` | The node | Node agents only; a security risk for ordinary workloads |

### Persistent Volumes

A Pod names a **PersistentVolumeClaim (PVC)**: "20 GiB, ReadWriteOnce, class `fast-ssd`". The **StorageClass** tells a **CSI driver** how to create a matching **PersistentVolume (PV)**, and the claim binds to it. Two points cause most of the surprises:

- **ReadWriteOnce means one *node*, not one Pod.** Use ReadWriteOncePod for a guaranteed single writer.
- **ReadWriteMany needs a file system service** (EFS, Azure Files, Filestore, NFS, CephFS). Block disks cannot provide it.

[Stateful Workloads](persistence.html#the-storage-object-model) covers provisioning, access modes, reclaim policies, expansion, snapshots and backup.

### Troubleshooting Claims

| Symptom | Usual cause | Check |
|---------|-------------|-------|
| PVC `Pending` | No default StorageClass; class name typo; RWX requested from block storage; `WaitForFirstConsumer` waiting for a Pod (normal) | `kubectl describe pvc`, events from the provisioner |
| Pod `ContainerCreating`, `FailedAttachVolume` | Volume still attached to a failed node; zone mismatch; node's volume-attachment limit reached | `kubectl describe pod`, `kubectl get volumeattachment` |
| PVC stuck `Terminating` | `kubernetes.io/pvc-protection` finalizer: a Pod still uses it | Find and delete the Pod using the claim |
| PV `Released` | PVC deleted under a `Retain` policy; data kept on purpose | Reuse by clearing `spec.claimRef`, or delete deliberately |

## Scaling Workloads

Kubernetes scales at three layers, and production clusters usually combine them: more Pods, bigger Pods, and more nodes to put them on.

```mermaid
flowchart LR
    M[Metrics:<br/>CPU, memory, custom, events] --> HPA["HPA / KEDA<br/>changes replica count"]
    M --> VPA["VPA<br/>changes Pod requests"]
    HPA --> P["Pending Pods<br/>(no node fits)"]
    VPA --> P
    P --> NA["Cluster Autoscaler / Karpenter<br/>adds nodes"]
    NA -.->|consolidation removes under-used nodes| NA
```

### Horizontal: More Replicas

The **HorizontalPodAutoscaler** compares a metric with its target every 15 seconds and sets `replicas` in proportion. If five Pods run at 90% against a target of 60%, it asks for ⌈5 × 90/60⌉ = 8. The formula, metric types and `behavior` fields are in [Health & Resources](fundamentals-resources.html#horizontal-pod-autoscaling). What the formula does not show is how the loop behaves over time:

{% include lab.html id="autoscaler" title="Autoscaler against a load curve" caption="One Pod handles 100 requests/s at 100% of its CPU request and is throttled at 200%. With repeated bursts, lengthen the scale-down window from 300 s to 600 s: the Pods survive the gap between bursts. With one spike, raise the start-up time and watch the overload last until the new Pods are Ready." %}

- **The scale-down window buys stability with money.** Scaling down uses the *highest* recommendation of the last `stabilizationWindowSeconds` (300 by default). If load returns more often than that, a longer window avoids tearing Pods down just before they are needed.
- **The target is your headroom.** New Pods arrive a sync period plus a start-up later. At a 60% target the running Pods can absorb 1.67 times the load before they exceed their requests; at 90%, only 1.11 times.
- **Saturated Pods hide demand.** A Pod at its CPU limit reports the limit, however long its queue is, so the autoscaler climbs in steps instead of jumping to the right size. Request rate or queue depth does not saturate and is often the better metric.

The tolerance that suppresses small corrections (10% by default) can be set per HPA through `behavior.scaleUp.tolerance` and `behavior.scaleDown.tolerance` (stable since v1.37). `minReplicas: 0` for HPAs driven by object or external metrics has been beta and on by default since v1.37. **KEDA** adds event sources such as queue depth, Kafka lag and cron windows, and scales to zero on any version.

### Vertical: Bigger Pods

The **Vertical Pod Autoscaler** (an add-on from the Kubernetes autoscaler project, not part of the core) watches actual usage and recommends or applies CPU and memory *requests*.

```yaml
apiVersion: autoscaling.k8s.io/v1
kind: VerticalPodAutoscaler
metadata:
  name: api-vpa
spec:
  targetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: api
  updatePolicy:
    updateMode: InPlaceOrRecreate   # resize running Pods; evict only if that fails
  resourcePolicy:
    containerPolicies:
    - containerName: "*"
      controlledResources: ["memory"]   # leave CPU to the HPA
      minAllowed: {memory: 128Mi}
      maxAllowed: {memory: 4Gi}
```

| `updateMode` | Behaviour |
|--------------|-----------|
| `Off` | Recommendations only, in the VPA's status. A safe way to right-size by hand |
| `Initial` | Apply requests only when Pods are created |
| `Recreate` | Evict Pods whose requests differ significantly from the recommendation (respecting PodDisruptionBudgets) |
| `InPlaceOrRecreate` | Resize running Pods in place, falling back to eviction (generally available since VPA 1.6) |
| `InPlace` | Resize in place or wait, never evict (alpha since VPA 1.7, behind the `InPlace` feature gate) |
| `Auto` | Deprecated; currently equivalent to `Recreate`. Use an explicit mode |

Do not let an HPA and a VPA act on the same resource: the VPA raises CPU requests, which lowers utilisation, which makes the HPA scale in. A common split is HPA on CPU (or a custom metric) and VPA on memory.

### In-Place Pod Resize

Since v1.35, CPU and memory requests and limits of a *running* Pod can be changed without recreating it. The change goes through the Pod's `resize` subresource:

```bash
kubectl patch pod api-7d9c5 --subresource resize --patch \
  '{"spec":{"containers":[{"name":"api","resources":{"requests":{"cpu":"1"}}}]}}'
kubectl get pod api-7d9c5 -o jsonpath='{.status.containerStatuses[0].resources}'
```

Each container's `resizePolicy` says whether a change needs a container restart, which a JVM that sizes its heap at start does. If the node lacks room, the Pod reports `PodResizePending` and nothing is evicted. Editing a Deployment's template still triggers a normal rollout; resizing acts on individual Pods and is mainly used by the VPA. Pod-level `resources`, one budget shared by all containers of a Pod, and their in-place resize are stable since v1.38. Details are in [Health & Resources](fundamentals-resources.html#in-place-resize).

### Nodes: Cluster Autoscaler and Karpenter

When Pods are `Pending` because no node has room, a node autoscaler adds capacity; when nodes are under-used, it drains and removes them.

| | Cluster Autoscaler | Karpenter |
|---|---|---|
| Model | Resizes predefined node groups (ASGs, managed node pools) | Launches individual instances chosen to fit the pending Pods |
| Instance choice | Fixed per node group | Any type allowed by a `NodePool` (families, sizes, Spot or On-Demand, architectures) |
| Scale-down | Removes nodes below a utilisation threshold | **Consolidation**: replaces or removes nodes to pack workloads more cheaply |
| Availability | All major clouds | AWS (v1 API since 2024); Azure, managed as AKS node auto-provisioning; other clouds through separately maintained providers of varying maturity |

Both honour PodDisruptionBudgets when removing nodes, so every production workload that must stay available during node churn needs a PDB.

## Workload Security

### Pod Security Standards

The built-in **Pod Security Admission** controller (stable since v1.25, replacing the removed PodSecurityPolicy) enforces three profiles per namespace:

| Profile | Allows | Intended for |
|---------|--------|--------------|
| **Privileged** | Everything | System components, node agents, CNI and CSI plugins |
| **Baseline** | Blocks known privilege escalations: host namespaces, privileged containers, `hostPath`, added dangerous capabilities | Most applications with little change |
| **Restricted** | Baseline plus: must run as non-root, drop all capabilities, no privilege escalation, seccomp `RuntimeDefault` or `Localhost` | Security-sensitive and multi-tenant workloads |

Each namespace can set a profile in three modes: `enforce` rejects violating Pods, `audit` records them in the audit log, and `warn` returns a warning to the client. Rolling out `warn` and `audit` first reveals offenders without breaking deployments.

```yaml
apiVersion: v1
kind: Namespace
metadata:
  name: payments
  labels:
    pod-security.kubernetes.io/enforce: restricted
    pod-security.kubernetes.io/enforce-version: v1.38   # pin the policy version
    pod-security.kubernetes.io/warn: restricted
    pod-security.kubernetes.io/audit: restricted
```

A container spec that passes the `restricted` profile:

```yaml
spec:
  securityContext:
    runAsNonRoot: true
    runAsUser: 10001
    fsGroup: 10001
    seccompProfile:
      type: RuntimeDefault
  containers:
  - name: api
    image: registry.example.com/api:2.7
    securityContext:
      allowPrivilegeEscalation: false
      readOnlyRootFilesystem: true      # not required by the profile, but recommended
      capabilities:
        drop: ["ALL"]
```

For stronger isolation, **user namespaces** (`hostUsers: false` in the Pod spec, stable since v1.36) map the container's root user to an unprivileged user on the host, so a container escape does not yield host root. Policy beyond the three profiles, such as required labels, allowed registries, or signed images, is enforced with **ValidatingAdmissionPolicy** (CEL expressions, built in since v1.30) or with Kyverno or OPA Gatekeeper.

### Service Accounts and API Access

Every Pod runs as a **ServiceAccount**. Give each application its own, grant it the narrowest RBAC Role it needs, and turn off the API token for Pods that never call the Kubernetes API:

```yaml
apiVersion: v1
kind: ServiceAccount
metadata:
  name: api
  namespace: payments
automountServiceAccountToken: false
```

Mounted tokens are short-lived, audience-bound, and rotated by the kubelet; long-lived Secret-based tokens are no longer created automatically. Cloud workload-identity features (EKS Pod Identity and IRSA, GKE Workload Identity Federation, AKS Workload Identity) exchange these tokens for cloud credentials, so no static cloud keys need to be stored in Secrets. Roles, bindings, and least-privilege design are covered in [Networking & Configuration](fundamentals-networking.html#rbac-and-serviceaccounts).

**Secrets are not encrypted by default.** Base64 in a Secret manifest is an encoding, not encryption, and etcd stores Secrets in plain text unless encryption at rest is configured (KMS v2, stable since v1.29, or the managed equivalent enabled on the cluster). Restrict `get`/`list` on Secrets through RBAC, and consider an external store (a cloud secrets manager via the External Secrets Operator or the Secrets Store CSI driver) for high-value credentials.

## Common Pitfalls

| Pitfall | Consequence | Remedy |
|---------|-------------|--------|
| No readiness probe on a Deployment | Rollouts replace working Pods with ones that cannot serve yet | Add a [readiness probe](fundamentals-resources.html#probes); keep liveness checks shallow |
| No memory limit | One leaking Pod pushes the node into memory pressure and evictions | Set memory limits (commonly equal to requests) |
| Tight CPU limits on latency-sensitive services | Throttling even when the node is idle | Set CPU requests; use CPU limits sparingly |
| CronJob work that is not idempotent | Duplicate or missed runs corrupt data | Design for repeated runs; use `Forbid` with a starting deadline |
| Jobs without `ttlSecondsAfterFinished` | Thousands of finished Jobs and Pods clutter the API | Set a TTL or history limits |
| Proxy sidecar as a regular container in a Job | The Job never completes | Use a native sidecar (`restartPolicy: Always` init container) |
| HPA and VPA on the same resource | The autoscalers fight | Split resources, or use VPA in `Off` mode for recommendations |
| No PodDisruptionBudget | Node drains and consolidation can take down all replicas | Define a [PDB](operations.html#node-maintenance) for every service that must stay available |
| Assuming Secrets are encrypted | Credentials readable from etcd or backups | Encrypt at rest; restrict RBAC; use an external store |

## See Also

- [Health & Resources](fundamentals-resources.html): probes, requests and limits, QoS, and the HPA algorithm
- [Stateful Workloads](persistence.html): storage in depth, StatefulSets, and backup
- [Operations](operations.html): kubectl, Helm, observability, troubleshooting, and upgrades
- [Advanced Topics](advanced.html): custom controllers, scheduling, and accelerators
- [CI/CD Deployment](../ci-cd/deployment.html): canary and blue-green releases
