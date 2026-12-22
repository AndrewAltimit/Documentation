---
layout: docs
title: "Docker: Fundamentals"
description: "What a container is at the kernel level, how layered images work, and how containers start, stop and use resources."
permalink: /docs/technology/docker/fundamentals.html
---

A container is a normal Linux process that the kernel shows a restricted view of the system. An image is the filesystem and settings that process starts from. Nearly every surprise in day-to-day Docker follows from those two sentences: why data vanishes, why deleting files does not shrink an image, why `docker stop` hangs for ten seconds, and why root in a container is a security concern.

## Core Concepts

| Term | What it is |
|------|------------|
| **Image** | An immutable, content-addressed bundle: an ordered stack of filesystem layers plus a JSON config (entrypoint, environment, user, exposed ports). Defined by the [OCI Image Specification](https://github.com/opencontainers/image-spec). |
| **Container** | An instance of an image: its layers, a private writable layer, and one or more processes confined by namespaces and cgroups. |
| **Dockerfile** | The recipe BuildKit executes to produce an image. See [Dockerfiles &amp; CI/CD](dockerfiles.html). |
| **Registry** | An HTTP service that stores and serves images. See [Registries &amp; Supply Chain](registry.html). |
| **Volume** | Docker-managed storage that outlives any container. See [Storage &amp; Security](storage-security.html). |
| **Network** | A virtual network containers attach to. See [Networking](docker-networking.html). |
| **Compose** | A YAML description of a multi-container application, run with `docker compose`. |

An image is to a container what a program file is to a process: many containers can run from one image, each with its own state.

## Containers vs. Virtual Machines

A virtual machine virtualizes hardware, and each guest boots its own kernel. A container virtualizes the operating system's view: processes share the host kernel, which gives each group its own files, process IDs and network.

<figure class="fig">
<svg viewBox="0 0 720 250" role="img" aria-label="Containers: three applications with their libraries sit directly on one shared Linux kernel. Virtual machines: each application sits on its own guest kernel, above a hypervisor.">
  <text class="th" x="180" y="22" text-anchor="middle">Containers</text>
  <text class="th" x="540" y="22" text-anchor="middle">Virtual machines</text>
  <rect class="w1" x="20" y="92" width="100" height="56" rx="4"/>
  <text x="70" y="116" text-anchor="middle">App A</text>
  <text class="t2" x="70" y="136" text-anchor="middle">libs, runtime</text>
  <rect class="w1" x="380" y="36" width="100" height="56" rx="4"/>
  <text x="430" y="60" text-anchor="middle">App A</text>
  <text class="t2" x="430" y="80" text-anchor="middle">libs, runtime</text>
  <rect class="hot" x="380" y="96" width="100" height="52" rx="4"/>
  <text x="430" y="118" text-anchor="middle">Guest kernel</text>
  <text class="t2" x="430" y="137" text-anchor="middle">+ OS services</text>
  <rect class="w1" x="130" y="92" width="100" height="56" rx="4"/>
  <text x="180" y="116" text-anchor="middle">App B</text>
  <text class="t2" x="180" y="136" text-anchor="middle">libs, runtime</text>
  <rect class="w1" x="490" y="36" width="100" height="56" rx="4"/>
  <text x="540" y="60" text-anchor="middle">App B</text>
  <text class="t2" x="540" y="80" text-anchor="middle">libs, runtime</text>
  <rect class="hot" x="490" y="96" width="100" height="52" rx="4"/>
  <text x="540" y="118" text-anchor="middle">Guest kernel</text>
  <text class="t2" x="540" y="137" text-anchor="middle">+ OS services</text>
  <rect class="w1" x="240" y="92" width="100" height="56" rx="4"/>
  <text x="290" y="116" text-anchor="middle">App C</text>
  <text class="t2" x="290" y="136" text-anchor="middle">libs, runtime</text>
  <rect class="w1" x="600" y="36" width="100" height="56" rx="4"/>
  <text x="650" y="60" text-anchor="middle">App C</text>
  <text class="t2" x="650" y="80" text-anchor="middle">libs, runtime</text>
  <rect class="hot" x="600" y="96" width="100" height="52" rx="4"/>
  <text x="650" y="118" text-anchor="middle">Guest kernel</text>
  <text class="t2" x="650" y="137" text-anchor="middle">+ OS services</text>
  <rect class="hot" x="20" y="156" width="320" height="40" rx="4"/>
  <text x="180" y="181" text-anchor="middle">One shared Linux kernel</text>
  <rect class="box" x="20" y="204" width="320" height="36" rx="4"/>
  <text x="180" y="227" text-anchor="middle">Hardware (or a VM)</text>
  <rect class="box" x="380" y="156" width="320" height="40" rx="4"/>
  <text x="540" y="181" text-anchor="middle">Hypervisor: KVM, Hyper-V, ESXi</text>
  <rect class="box" x="380" y="204" width="320" height="36" rx="4"/>
  <text x="540" y="227" text-anchor="middle">Hardware</text>
</svg>
<figcaption>Highlighted boxes are kernels. Three containers share one; three VMs boot three. The runtime (dockerd, containerd) is not in the picture because it is not in the path: it starts the process and then only supervises it.</figcaption>
</figure>

| Property | Containers | Virtual machines |
|----------|------------|------------------|
| Kernel | Shared with the host | One per VM |
| Startup | Time to start a process | Time to boot an operating system |
| Memory | About what the process uses | Guest kernel and services on top |
| Boundary | Kernel namespaces, cgroups, seccomp, LSMs. A kernel bug can be an escape path | Hardware virtualization, a much smaller attack surface |
| Guest OS | Must match the host kernel family | Any the hypervisor supports |
| Suits | Services, CI jobs, dense packing of trusted code | Other operating systems, hostile multi-tenancy |

The two combine. Cloud container hosts are usually VMs, and sandboxed runtimes such as gVisor, Kata Containers and Firecracker put a VM-like boundary around each container. See [Container Runtimes](../container-runtimes.html).

### What containers do not guarantee

An image fixes the user-space files. It does not fix the kernel or the hardware:

- **Kernel features.** A workload that needs a recent system call or cgroup v2 controller fails on an older kernel, whatever the image contains.
- **CPU architecture.** An `amd64` image needs emulation on `arm64`, which is slow. Publish [multi-platform images](dockerfiles.html#multi-platform-images).
- **Hardware.** GPU access needs the host's driver plus the NVIDIA Container Toolkit or an equivalent (`docker run --gpus all ...`).
- **OS family.** Linux containers need a Linux kernel. Docker Desktop on macOS and Windows supplies one in a VM.

## The Isolation Primitives

The kernel has no "container" object. `runc` starts a process inside a set of **namespaces** (which control what it can see) and a **cgroup** (which controls how much it can use), with reduced privileges.

<figure class="fig">
<svg viewBox="0 0 720 280" role="img" aria-label="Table comparing one process seen from the host and from the container. PID 27181 is PID 1 inside; root filesystem, network, hostname and cgroup path differ; user id 0 and the kernel are the same on both sides.">
  <rect class="box" x="16" y="34" width="330" height="236" rx="6"/>
  <text class="th" x="181" y="24" text-anchor="middle">Seen from the host</text>
  <rect class="hot" x="374" y="34" width="330" height="236" rx="6"/>
  <text class="th" x="539" y="24" text-anchor="middle">Seen from inside the container</text>
  <rect class="w2" x="22" y="194" width="676" height="62" rx="4"/>
  <text class="t2" x="30" y="62">PID</text>
  <text class="tm" x="104" y="62">27181</text>
  <text class="t2" x="388" y="62">PID</text>
  <text class="tm" x="462" y="62">1</text>
  <text class="t2" x="30" y="92">Root /</text>
  <text class="tm" x="104" y="92">overlay mount on the host</text>
  <text class="t2" x="388" y="92">Root /</text>
  <text class="tm" x="462" y="92">python:3.14-slim files</text>
  <text class="t2" x="30" y="122">Network</text>
  <text class="tm" x="104" y="122">veth end on a bridge</text>
  <text class="t2" x="388" y="122">Network</text>
  <text class="tm" x="462" y="122">eth0, own localhost</text>
  <text class="t2" x="30" y="152">Hostname</text>
  <text class="tm" x="104" y="152">the host name</text>
  <text class="t2" x="388" y="152">Hostname</text>
  <text class="tm" x="462" y="152">c5ec358b2514</text>
  <text class="t2" x="30" y="182">cgroup</text>
  <text class="tm" x="104" y="182">/…/c5ec358b2514…</text>
  <text class="t2" x="388" y="182">cgroup</text>
  <text class="tm" x="462" y="182">/</text>
  <text class="t2" x="30" y="212">User</text>
  <text class="tm" x="104" y="212">uid 0 (real root)</text>
  <text class="t2" x="388" y="212">User</text>
  <text class="tm" x="462" y="212">uid 0</text>
  <text class="t2" x="30" y="242">Kernel</text>
  <text class="tm" x="104" y="242">6.18</text>
  <text class="t2" x="388" y="242">Kernel</text>
  <text class="tm" x="462" y="242">6.18</text>
</svg>
<figcaption>One <code>sleep</code> process in a default container, read through <code>/proc</code> on both sides (Engine 29.9). Five views differ because five namespaces differ. The shaded rows are the same on both sides, and they are the security story: without user namespaces, root inside is root outside, and the kernel is always shared.</figcaption>
</figure>

| Mechanism | What it isolates or limits | Visible effect |
|-----------|----------------------------|----------------|
| **mount** namespace | Filesystem view | The image's root filesystem, not the host's |
| **PID** namespace | Process IDs | The entrypoint is PID 1; host processes are invisible |
| **network** namespace | Interfaces, routes, ports, firewall | Its own `eth0` and its own `localhost` |
| **UTS** namespace | Hostname | `hostname` returns the container ID or `--hostname` |
| **IPC** namespace | System V IPC, POSIX message queues | No shared memory with other containers by default |
| **cgroup** namespace | cgroup hierarchy view | The container sees its own cgroup as `/` |
| **time** namespace | Boot and monotonic clocks | Private by default on supported kernels since Engine 29.5 |
| **user** namespace | UID and GID mapping | **Off by default.** With `userns-remap` or rootless mode, container root maps to an unprivileged host UID |
| **cgroups v2** | CPU, memory, I/O, process count | `--cpus`, `--memory`, `--pids-limit` |
| **Capabilities** | Slices of root's privileges | Docker keeps 14 and drops the rest; `--cap-drop ALL` drops those too |
| **seccomp** | Allowed system calls | The default profile blocks several dozen dangerous ones |
| **AppArmor / SELinux** | Mandatory access control | Profiles such as `docker-default` or the `container_t` type |

[Running containers securely](storage-security.html#running-containers-securely) covers how to tighten these.

### What the resource limits do

**`--memory` is a wall.** If the container's cgroup exceeds the limit and nothing can be reclaimed, the kernel's OOM killer kills a process in it, usually the application. The exit code is 137 and `docker inspect` reports `OOMKilled: true`.

**`--cpus` is a budget, not a core count.** `--cpus 1` writes `100000 100000` to `cpu.max`: 100 ms of CPU time per 100 ms period, spendable on any number of cores at once.

<figure class="fig">
<svg viewBox="0 0 712 210" role="img" aria-label="Timeline of four busy threads in a container with a one CPU limit. In each 100 ms period all four threads run for 25 ms, using up the 100 ms quota, and are then frozen for 75 ms.">
  <path class="grid" d="M112 30V164"/>
  <text class="t2" x="112" y="182" text-anchor="middle">0</text>
  <path class="grid" d="M256 30V164"/>
  <text class="t2" x="256" y="182" text-anchor="middle">100</text>
  <path class="grid" d="M400 30V164"/>
  <text class="t2" x="400" y="182" text-anchor="middle">200</text>
  <path class="grid" d="M544 30V164"/>
  <text class="t2" x="544" y="182" text-anchor="middle">300</text>
  <path class="grid" d="M688 30V164"/>
  <text class="t2" x="688" y="182" text-anchor="middle">400</text>
  <text class="t2" x="100" y="52" text-anchor="end">thread 1</text>
  <rect class="f1" x="112" y="36" width="36" height="22" rx="2"/>
  <rect class="box dash" x="148" y="36" width="108" height="22" rx="2"/>
  <rect class="f1" x="256" y="36" width="36" height="22" rx="2"/>
  <rect class="box dash" x="292" y="36" width="108" height="22" rx="2"/>
  <rect class="f1" x="400" y="36" width="36" height="22" rx="2"/>
  <rect class="box dash" x="436" y="36" width="108" height="22" rx="2"/>
  <rect class="f1" x="544" y="36" width="36" height="22" rx="2"/>
  <rect class="box dash" x="580" y="36" width="108" height="22" rx="2"/>
  <text class="t2" x="100" y="83" text-anchor="end">thread 2</text>
  <rect class="f1" x="112" y="67" width="36" height="22" rx="2"/>
  <rect class="box dash" x="148" y="67" width="108" height="22" rx="2"/>
  <rect class="f1" x="256" y="67" width="36" height="22" rx="2"/>
  <rect class="box dash" x="292" y="67" width="108" height="22" rx="2"/>
  <rect class="f1" x="400" y="67" width="36" height="22" rx="2"/>
  <rect class="box dash" x="436" y="67" width="108" height="22" rx="2"/>
  <rect class="f1" x="544" y="67" width="36" height="22" rx="2"/>
  <rect class="box dash" x="580" y="67" width="108" height="22" rx="2"/>
  <text class="t2" x="100" y="114" text-anchor="end">thread 3</text>
  <rect class="f1" x="112" y="98" width="36" height="22" rx="2"/>
  <rect class="box dash" x="148" y="98" width="108" height="22" rx="2"/>
  <rect class="f1" x="256" y="98" width="36" height="22" rx="2"/>
  <rect class="box dash" x="292" y="98" width="108" height="22" rx="2"/>
  <rect class="f1" x="400" y="98" width="36" height="22" rx="2"/>
  <rect class="box dash" x="436" y="98" width="108" height="22" rx="2"/>
  <rect class="f1" x="544" y="98" width="36" height="22" rx="2"/>
  <rect class="box dash" x="580" y="98" width="108" height="22" rx="2"/>
  <text class="t2" x="100" y="145" text-anchor="end">thread 4</text>
  <rect class="f1" x="112" y="129" width="36" height="22" rx="2"/>
  <rect class="box dash" x="148" y="129" width="108" height="22" rx="2"/>
  <rect class="f1" x="256" y="129" width="36" height="22" rx="2"/>
  <rect class="box dash" x="292" y="129" width="108" height="22" rx="2"/>
  <rect class="f1" x="400" y="129" width="36" height="22" rx="2"/>
  <rect class="box dash" x="436" y="129" width="108" height="22" rx="2"/>
  <rect class="f1" x="544" y="129" width="36" height="22" rx="2"/>
  <rect class="box dash" x="580" y="129" width="108" height="22" rx="2"/>
  <text class="t2" x="116" y="22">runs 25 ms</text>
  <text class="t2" x="202" y="51" text-anchor="middle">frozen 75 ms</text>
  <text class="t2" x="400" y="202" text-anchor="middle">time (ms)</text>
</svg>
<figcaption><code>--cpus 1</code> with four busy threads. The quota is 100 ms of CPU time per 100 ms period, not one core: four threads spend it in 25 ms, then every thread is frozen until the next period.</figcaption>
</figure>

In a test with this setup, 42 of 45 periods were throttled (`nr_throttled` in `/sys/fs/cgroup/cpu.stat`). The average looks like one core, but a request that arrives just after the quota is spent waits up to 75 ms. If a service has poor tail latency at modest CPU use, check that counter, then lower the thread count to match the limit or raise the limit. Runtimes that size thread pools from the host's core count make this worse.

## Images and Layers

Each Dockerfile instruction that changes files (`RUN`, `COPY`, `ADD`, and `WORKDIR` when it creates a directory) produces one read-only layer. A union filesystem, overlayfs on Linux, stacks the layers and adds one **writable layer** per container.

<figure class="fig fig--wide">
<svg viewBox="0 0 724 392" role="img" aria-label="Overlay filesystem: five files as columns and layers as rows. The merged view shows the topmost version of each file. A configuration file edited at run time exists both as the original in layer 4 and as an edited copy in the writable layer. A build artefact in layer 2 is hidden by a whiteout in layer 3, but still occupies 40 MB.">
  <text class="tm" x="200" y="24" text-anchor="middle">/bin/sh</text>
  <text class="tm" x="314" y="24" text-anchor="middle">/app/main.py</text>
  <text class="tm" x="428" y="24" text-anchor="middle">/app/app.conf</text>
  <text class="tm" x="542" y="24" text-anchor="middle">/tmp/build.o</text>
  <text class="tm" x="656" y="24" text-anchor="middle">/app/out.log</text>
  <text class="th" x="8" y="55">Merged view</text>
  <text class="t2" x="8" y="72">what a process sees</text>
  <rect class="box" x="142" y="36" width="568" height="46" rx="4"/>
  <rect class="w4" x="150" y="42" width="100" height="34" rx="3"/>
  <text x="200" y="63" text-anchor="middle">base</text>
  <rect class="w3" x="264" y="42" width="100" height="34" rx="3"/>
  <text x="314" y="63" text-anchor="middle">app v1</text>
  <rect class="w1" x="378" y="42" width="100" height="34" rx="3"/>
  <text x="428" y="63" text-anchor="middle">edited</text>
  <rect class="w1" x="606" y="42" width="100" height="34" rx="3"/>
  <text x="656" y="63" text-anchor="middle">new file</text>
  <text class="th" x="8" y="125">Writable layer</text>
  <text class="t2" x="8" y="142">per container</text>
  <rect class="box" x="142" y="106" width="568" height="46" rx="4"/>
  <rect class="w1" x="378" y="112" width="100" height="34" rx="3"/>
  <text x="428" y="133" text-anchor="middle">copy, edited</text>
  <rect class="w1" x="606" y="112" width="100" height="34" rx="3"/>
  <text x="656" y="133" text-anchor="middle">new file</text>
  <text class="th" x="8" y="183">Layer 4</text>
  <text class="t2" x="8" y="200">COPY . /app</text>
  <rect class="box" x="142" y="164" width="568" height="46" rx="4"/>
  <rect class="w3" x="264" y="170" width="100" height="34" rx="3"/>
  <text x="314" y="191" text-anchor="middle">app v1</text>
  <rect class="w3" x="378" y="170" width="100" height="34" rx="3"/>
  <text x="428" y="191" text-anchor="middle">original</text>
  <text class="th" x="8" y="241">Layer 3</text>
  <text class="t2" x="8" y="258">RUN rm build.o</text>
  <rect class="box" x="142" y="222" width="568" height="46" rx="4"/>
  <rect class="box dash" x="492" y="228" width="100" height="34" rx="3"/>
  <text class="t2" x="542" y="249" text-anchor="middle">whiteout</text>
  <text class="th" x="8" y="299">Layer 2</text>
  <text class="t2" x="8" y="316">RUN make</text>
  <rect class="box" x="142" y="280" width="568" height="46" rx="4"/>
  <rect class="w2" x="492" y="286" width="100" height="34" rx="3"/>
  <text x="542" y="307" text-anchor="middle">40 MB</text>
  <text class="th" x="8" y="357">Layer 1</text>
  <text class="t2" x="8" y="374">FROM</text>
  <rect class="box" x="142" y="338" width="568" height="46" rx="4"/>
  <rect class="w4" x="150" y="344" width="100" height="34" rx="3"/>
  <text x="200" y="365" text-anchor="middle">base</text>
</svg>
<figcaption>Look down each column: the first entry met is the one the process sees. Editing <code>/app/app.conf</code> copied the whole file up first. Deleting <code>/tmp/build.o</code> in a later step hid it with a whiteout, but its bytes stay in Layer 2 and are still pushed and pulled.</figcaption>
</figure>

Four consequences:

- **Sharing.** Layers are identified by digest. Ten containers from one image, or ten images on one base, store each common layer once on disk and share its pages in memory.
- **Copy-up.** The first write to a file from a lower layer copies the entire file. In a test, appending one byte to a 500 MiB file grew the container by 524 MB; the second append was free. Changing only the mode with `chmod` costs the same copy. Databases and logs belong in a [volume](storage-security.html#volumes).
- **Deletion does not shrink images.** Creating a 100 MiB file in one `RUN` and deleting it in the next gives a 105 MB layer plus a 4 kB whiteout. Doing both in one `RUN` gives 4 kB in total. Anyone with the image can also read the "deleted" file, which matters if it was a password.
- **Persistence stops at `docker rm`.** The writable layer survives stop and start, and goes with the container.

### Where the layers live

On a fresh Engine 29 install, containerd's image store keeps both the compressed layers (as pulled) and an unpacked snapshot of each, under `/var/lib/containerd`. `docker images` therefore shows two numbers:

```text
IMAGE              DISK USAGE   CONTENT SIZE
python:3.14-slim        182MB           46MB
```

*Content size* is what travels over the network. *Disk usage* is compressed plus unpacked, so it looks larger than the same image did on older engines. Hosts upgraded from before Engine 29 keep the classic `overlay2` store under `/var/lib/docker` until they are migrated.

```bash
docker image history python:3.14-slim   # layers, and the instruction behind each
docker image inspect --format '{% raw %}{{json .RootFS.Layers}}{% endraw %}' python:3.14-slim
docker ps -s                            # size of each container's writable layer
docker system df                        # images, containers, volumes, build cache
```

How layers are cached between builds is covered in [Dockerfiles](dockerfiles.html#layers-and-the-build-cache).

## The Container Lifecycle

```mermaid
flowchart LR
    I["Image"] -->|create| C(["Created"])
    C -->|start| R(["Running"])
    I -->|run| R
    R <-->|"pause / unpause"| P(["Paused"])
    R -->|"stop, kill, or<br/>PID 1 ends"| E(["Exited"])
    E -->|start| R
    E -->|rm| X["Gone"]
```

A container runs exactly as long as its **PID 1**. When that process ends, on its own or through `docker stop`, the container has exited, whatever else was running in it. A restart policy (`--restart unless-stopped`) starts it again automatically. The writable layer, logs and exit code remain until `docker rm`, which is why stopped containers still use disk.

### Stopping, signals and PID 1

`docker stop` sends `SIGTERM` (or the image's `STOPSIGNAL`) to PID 1, waits 10 seconds by default (`--timeout`), then sends `SIGKILL`. Two things commonly prevent a clean exit:

1. **A shell is PID 1.** `CMD python app.py` runs as `/bin/sh -c "python app.py"`. On Debian-based images the shell stays as PID 1 and does not pass the signal on.
2. **The kernel protects PID 1.** For any other process, an unhandled `SIGTERM` is fatal. For PID 1 of a namespace it is ignored unless the program installed a handler. An application that never thought about signals exits promptly on your laptop and ignores `docker stop` in a container.

The results of `docker stop` on a small Python program, on Engine 29:

| How it was started | PID 1 | App has no handler | App handles `SIGTERM` |
|---|---|---|---|
| `CMD ["python", "app.py"]` | `python` | 137, killed at timeout | **0, clean shutdown** |
| `CMD python app.py`, Debian base | `/bin/sh -c` | 137, killed at timeout | 137, handler never runs |
| `CMD python app.py`, Alpine base | `python`; its `sh` replaces itself | 137, killed at timeout | **0, clean shutdown** |
| `--init` with `["python", "app.py"]` | `docker-init` | 143, stops at once | **0, clean shutdown** |
| `--init` with `python app.py`, Debian base | `docker-init`, then `sh` | 143, stops at once | 143, handler never runs |

So: use the exec form (a JSON array) and handle `SIGTERM` in the application. `--init` adds a small init (tini) that forwards signals and reaps orphaned zombie processes. It makes stopping quick, but it signals only its direct child, so it does not repair a shell-form command.

| Exit code | Meaning |
|---|---|
| 0 | PID 1 finished normally |
| 125, 126, 127 | `docker run` itself failed; command not executable; command not found |
| 137 | 128 + 9, `SIGKILL`: out of memory, a stop timeout, or `docker kill` |
| 143 | 128 + 15, `SIGTERM`: terminated by the signal without handling it |

## How Docker Is Built

The `docker` command is only a client. It calls a REST API, normally on the Unix socket `/var/run/docker.sock`, and a chain of smaller programs does the work.

```mermaid
flowchart LR
    CLI["docker CLI,<br/>Compose, SDKs"] -->|"REST over<br/>docker.sock"| D["dockerd"]
    D --> BK["BuildKit<br/>(builds)"]
    D --> NET["Networking<br/>(bridges, NAT, DNS)"]
    D -->|gRPC| CT["containerd<br/>(images, snapshots)"]
    CT --> S1["shim, one<br/>per container"]
    S1 --> R1["runc<br/>(sets up, then exits)"]
    R1 --> P1(["your process"])
```

| Component | Responsibility |
|-----------|----------------|
| `docker` CLI | Parses commands and calls the Engine API. Can target a remote engine with `docker context` or `DOCKER_HOST`. |
| `dockerd` | The Engine: API server, networking, volumes, integration of the rest. |
| BuildKit | Executes Dockerfiles as a dependency graph. `docker buildx` is its full CLI. |
| containerd | Stores images, manages snapshots, supervises containers. Also the runtime under most Kubernetes clusters. |
| shim | Holds a container's output streams and exit status. With `"live-restore": true` in `daemon.json`, containers keep running while `dockerd` restarts. |
| runc | Reference implementation of the [OCI Runtime Specification](https://github.com/opencontainers/runtime-spec). Creates the namespaces and cgroup, starts the process, exits. |

> **Access to `docker.sock` is root on the host.** Anyone who can call the API can start a container that mounts `/`. That includes members of the `docker` group and any container the socket is mounted into. [Rootless mode](https://docs.docker.com/engine/security/rootless/) runs the whole daemon as an unprivileged user.
{: .warning }

**Docker Desktop** bundles the Engine, Compose, BuildKit and Kubernetes in a managed VM for macOS, Windows and Linux. Commercial use in larger companies (Docker's threshold is 250 employees or 10 million US dollars in annual revenue) needs a paid subscription. Docker Engine on Linux is open source and free. Podman, nerdctl, Colima and OrbStack are alternatives that run the same images.

## Everyday Commands

The core loop, on one container. [Command Essentials](../docker-essentials.html) has the full task-organized list.

```bash
docker build -t my-app:dev .                          # image from ./Dockerfile
docker run -d --name api \
  --memory 512m --cpus 1 \
  -p 127.0.0.1:8080:5000 \
  --mount type=volume,src=api-data,dst=/var/lib/api \
  --restart unless-stopped \
  my-app:dev
docker logs -f --tail 100 api                         # its stdout and stderr
docker exec -it api sh                                # a second process inside it
docker stop api && docker rm api                      # the volume api-data remains
```

### Multi-container applications with Compose

```yaml
# compose.yaml
services:
  web:
    build: .
    ports:
      - "127.0.0.1:5000:5000"
    environment:
      REDIS_URL: redis://cache:6379
    depends_on:
      cache:
        condition: service_healthy
  cache:
    image: redis:8-alpine
    healthcheck:
      test: ["CMD", "redis-cli", "ping"]
      interval: 5s
```

`docker compose up -d` creates a network, builds `web` if its image is missing, starts `cache`, waits for its health check, then starts `web`. Services find each other by name, so `web` reaches Redis at `cache:6379`. `docker compose down` removes the containers and the network but keeps named volumes; `-v` deletes those too.

## Networking in Brief

By default a container joins a private bridge network, gets an address there, and reaches the outside through NAT. Nothing outside the host can reach it until a port is published with `-p`. On a network you create (Compose creates one for you), containers find each other by name; on the default `bridge` network they do not. [Networking](docker-networking.html) has the details, including why published ports bypass `ufw`.

## Common Pitfalls

| Pitfall | What happens | Fix |
|---------|--------------|-----|
| Data in the writable layer | Deleted with the container; slow first writes | Use a volume |
| Deploying `:latest` | The tag moves, so two hosts can run different code | Pin a version, deploy by digest |
| Running as root | Container root is host root unless user namespaces are on | Set `USER` to a non-root UID in the image |
| Shell-form `CMD` | `SIGTERM` never reaches the app; slow, unclean stops | Exec form, and handle the signal |
| Publishing on all addresses | The port is open to the network even if `ufw` denies it | `-p 127.0.0.1:...` for local services |
| Unbounded logs | The default `json-file` driver never rotates, and the disk fills | Set `max-size` and `max-file`, or use the `local` driver, in `daemon.json` |
| Mounting `docker.sock` | Gives the container root on the host | Avoid it, or put a filtering socket proxy in front |

## Docker Engine in 2026

Defaults that older tutorials get wrong. Engine 29.10.2 is current as of December 2026.

| Change | Since | Effect |
|--------|-------|--------|
| BuildKit is the default builder | Engine 23.0 | `DOCKER_BUILDKIT=1` is unnecessary |
| Compose is a CLI plugin | v1 ended in 2023 | `docker compose`, not `docker-compose`. The `version:` key is ignored with a warning |
| Unpublished ports are blocked from the LAN | Engine 28.0 | Neighbours can no longer route directly to a container's bridge address |
| containerd image store on fresh installs | Engine 29.0 (November 2025) | Multi-platform images and attestations in the local store. Not used with `userns-remap` |
| Docker Content Trust removed from the CLI | Engine 29.0 | Use cosign or Notation; see [image signing](registry.html#image-signing) |
| cgroup v1 deprecated | Engine 29.0 | Supported until at least May 2029 |
| nftables firewall backend, experimental | Engine 29.0 | `"firewall-backend": "nftables"` in `daemon.json` |
| Minimum API version | Raised to 1.44 in 29.0, lowered to 1.40 in 29.3 | Clients from Docker 19.03 on work again |
| Private time namespace by default | Engine 29.5 | On supported kernels |
| Image mounts are stable | Engine 29.7 | `--mount type=image` is no longer experimental |

Source: the [Engine release notes](https://docs.docker.com/engine/release-notes/).

## See also

- [Dockerfiles &amp; CI/CD](dockerfiles.html): writing images that build quickly and stay small
- [Networking](docker-networking.html): drivers, name lookup, published ports and firewalls
- [Storage &amp; Security](storage-security.html): volumes, backups and hardening
- [Container Runtimes](../container-runtimes.html): containerd, CRI-O, gVisor, Kata, Wasm
- [Kubernetes](../kubernetes/): containers across many hosts
