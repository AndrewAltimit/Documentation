---
layout: docs
title: "Container Runtimes & Alternatives"
description: "What happens beneath docker run, layer by layer, and how to choose between an ordinary container, gVisor, a microVM and WebAssembly when the code inside is not trusted."
permalink: /docs/technology/container-runtimes.html
---

A **container runtime** is the software that turns a container image into a running, isolated process. "Docker" is a product built from several such components, and since 2015 the industry has standardized the interfaces between them: an image format, a runtime specification, and a Kubernetes-facing API. Because of those standards, each layer can be replaced independently. This page describes the layers (OCI specifications, low-level runtimes such as runc and crun, high-level runtimes such as containerd and CRI-O), the sandboxed alternatives that add a stronger isolation boundary (gVisor, Kata Containers, Firecracker microVMs), and WebAssembly as a different kind of workload altogether. Along the way it [builds a container by hand](#building-a-container-by-hand) from shell commands. Along the way it [builds a container by hand](#building-a-container-by-hand) from shell commands. It closes with a guide to choosing an isolation boundary.

For building images and everyday use, see the [Docker section](docker/). For scheduling containers across machines, see [Kubernetes](kubernetes/), which talks to any of the runtimes below through the Container Runtime Interface.

*Versions cited are current as of December 2026.*

## The container stack

Running `docker run nginx` passes through several independent programs:

<figure class="fig">
<svg viewBox="0 0 720 470" role="img" aria-label="The container stack as processes: docker CLI and kubelet at the top, dockerd, containerd or CRI-O, a shim per container, the OCI runtime which exits after start, and the container process on the Linux kernel. The interface between each pair is labelled.">
  <defs><marker id="ca1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="14" y="18">Process</text>
  <text class="th" x="500" y="18">Lifetime</text>
  <rect class="box" x="14" y="28" width="170" height="38" rx="5"/>
  <text x="99.0" y="52" text-anchor="middle">docker CLI</text>
  <rect class="box" x="290" y="28" width="170" height="38" rx="5"/>
  <text x="375.0" y="52" text-anchor="middle">kubelet</text>
  <text x="500" y="45">One command / one per node</text>
  <text class="t2" x="500" y="62">docker, nerdctl; kubelet</text>
  <rect class="w1" x="14" y="104" width="170" height="38" rx="5"/>
  <text x="99.0" y="128" text-anchor="middle">dockerd</text>
  <text x="500" y="121">Daemon</text>
  <text class="t2" x="500" y="138">API, networks, volumes, builds</text>
  <rect class="w1" x="14" y="180" width="280" height="38" rx="5"/>
  <text x="154.0" y="204" text-anchor="middle">containerd</text>
  <rect class="w1" x="330" y="180" width="130" height="38" rx="5"/>
  <text x="395.0" y="204" text-anchor="middle">CRI-O</text>
  <text x="500" y="197">Daemon</text>
  <text class="t2" x="500" y="214">images, snapshots, supervision</text>
  <rect class="w3" x="14" y="256" width="280" height="38" rx="5"/>
  <text x="154.0" y="280" text-anchor="middle">containerd-shim-runc-v2</text>
  <rect class="w3" x="330" y="256" width="130" height="38" rx="5"/>
  <text x="395.0" y="280" text-anchor="middle">conmon</text>
  <text x="500" y="273">As long as the container</text>
  <text class="t2" x="500" y="290">holds stdio and exit status</text>
  <rect class="w2" x="14" y="332" width="446" height="38" rx="5"/>
  <text x="237.0" y="356" text-anchor="middle">runc, crun or youki</text>
  <text x="500" y="349">Exits once started</text>
  <text class="t2" x="500" y="366">sets up, starts, leaves</text>
  <path class="edge" d="M99 66V100" marker-end="url(#ca1)"/>
  <text class="t2" x="108" y="88">Engine API (HTTP)</text>
  <path class="edge" d="M99 142V176" marker-end="url(#ca1)"/>
  <text class="t2" x="108" y="164">gRPC</text>
  <path class="edge" d="M350 66V84H262V176" marker-end="url(#ca1)"/>
  <path class="edge" d="M395 66V176" marker-end="url(#ca1)"/>
  <text class="th" x="404" y="124">CRI</text>
  <text class="t2" x="404" y="140">(gRPC)</text>
  <path class="edge" d="M150 218V252" marker-end="url(#ca1)"/>
  <text class="t2" x="159" y="240">shim API (ttRPC)</text>
  <path class="edge" d="M395 218V252" marker-end="url(#ca1)"/>
  <path class="edge" d="M150 294V328" marker-end="url(#ca1)"/>
  <path class="edge" d="M395 294V328" marker-end="url(#ca1)"/>
  <text class="th" x="159" y="316">OCI bundle</text>
  <text class="t2" x="230" y="316">config.json + rootfs</text>
  <path class="edge" d="M60 370V404" marker-end="url(#ca1)"/>
  <text class="t2" x="69" y="392">clone, cgroups, seccomp, pivot_root, exec</text>
  <rect class="hot" x="14" y="410" width="446" height="24" rx="5"/>
  <text class="th" x="237" y="427" text-anchor="middle">your process (PID 1 in its namespace)</text>
  <text x="500" y="427">The container itself</text>
  <rect class="box" x="14" y="440" width="692" height="26" rx="5"/>
  <text x="360" y="458" text-anchor="middle">Linux kernel: namespaces, cgroups, capabilities, seccomp, LSMs, overlayfs</text>
</svg>
<figcaption>Everything below the CRI and the OCI bundle is replaceable, because those two interfaces (bold) are standards. gVisor and Kata usually plug in one row higher, as their own containerd shims (<code>containerd-shim-runsc-v1</code>, <code>containerd-shim-kata-v2</code>), and keep a user-space kernel or a VM running beside the workload.</figcaption>
</figure>

| Layer | Responsibility | Examples |
|-------|----------------|----------|
| Client | User-facing commands, image builds, Compose | `docker`, `podman`, `nerdctl`, `kubectl` (via the kubelet) |
| High-level runtime | Pull and store images, manage snapshots, networking setup, container lifecycle, API | `dockerd`, **containerd**, **CRI-O**, Podman (as a library, no daemon) |
| Shim or monitor | Parent of the container process; holds its stdio and exit status so the daemon can restart without killing containers | `containerd-shim-runc-v2`, `conmon` |
| Low-level (OCI) runtime | Create namespaces and cgroups, apply security policy, start the process | **runc**, **crun**, **youki**, **runsc**, **Kata** |

Two standard boundaries make the stack modular:

- **The OCI runtime specification** sits between the high-level and low-level runtime. Any OCI-compliant runtime can be substituted at the bottom.
- **The Kubernetes Container Runtime Interface (CRI)** sits between the kubelet and the high-level runtime. Kubernetes removed its built-in Docker integration (dockershim) in v1.24 (2022); it now talks to containerd or CRI-O directly, and images built with Docker run unchanged because they are OCI images.

Docker Engine itself delegates to containerd and runc. Since Docker Engine 29, new installations also use containerd's image store rather than Docker's older storage drivers, so Docker and containerd share one set of images.

### What happens on `docker run`

1. The **CLI** sends `POST /containers/create`, then `/start`, to `dockerd`.
2. **containerd** pulls and unpacks the image if it is missing, prepares an overlayfs snapshot as the root filesystem, and starts a **shim** for the container. The shim's bundle holds the generated `config.json`.
3. The shim runs **`runc create`**. runc clones a process into new namespaces and applies cgroups, capabilities and seccomp. That process then blocks just before `exec`, which leaves a window for network setup and hooks.
4. The shim runs **`runc start`**, the blocked process execs the image's entrypoint, and runc exits.
5. The shim remains as the parent, collecting stdio and the exit code.

You can see the result on any Linux Docker host, where the container's process hangs off a shim and no runc is left:

```bash
docker run -d --name web nginx
pid=$(docker inspect -f '{% raw %}{{.State.Pid}}{% endraw %}' web)
ps -o pid,ppid,comm -p "$pid" -p "$(ps -o ppid= -p "$pid")"    # nginx and its containerd-shim
pgrep -x runc || echo "no runc running"
```

The low-level runtime does not stay running. It sets the process up, starts it and exits. The shim remains, which is why containerd or dockerd can be upgraded or restarted without stopping running containers.

## Kernel primitives

On Linux, a "container" is an ordinary process with a restricted view of the system. The runtime assembles it from kernel features:

| Primitive | What it isolates or limits |
|-----------|---------------------------|
| **Namespaces** | What the process can see: `pid` (process IDs), `net` (interfaces, routes, ports), `mnt` (mount table), `uts` (hostname), `ipc`, `user` (UID/GID mapping), `cgroup`, `time` |
| **cgroups (v2)** | How much it can use: CPU weight and quota, memory limit, I/O bandwidth, number of processes |
| **Capabilities** | Which fragments of root privilege it holds (for example `CAP_NET_BIND_SERVICE` without full root) |
| **seccomp** | Which system calls it may make; Docker's default profile blocks around 44 of 300-plus |
| **LSMs** (AppArmor, SELinux) | Mandatory access control on files, mounts and other resources |
| **Root filesystem** | An overlay of read-only image layers plus a writable layer, entered with `pivot_root` |

All containers on a host share one kernel. That is the source of their speed and density, and also their main security weakness: a kernel vulnerability reachable from inside a container can compromise the host. Every sandboxed runtime later on this page exists to change that.

**cgroup v1 is being retired.** Kubernetes deprecated cgroup v1 in v1.35, where the kubelet refuses to start on a cgroup v1 node unless `failCgroupV1: false` is set. Removal of the code will come no earlier than v1.38. Docker Engine 29 also deprecates cgroup v1. Current distributions use cgroup v2 by default.

## Building a container by hand

The kernel has no "create container" call. This section makes a container from shell commands, one kernel feature at a time, so that each part of the isolation can be seen arriving. The quick version, a single `unshare` line, is in [Processes &amp; Memory](../linux/processes-and-memory.html); this one goes as far as a layered image, resource limits and reduced privileges.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 524" role="img" aria-label="Kernel features and the isolation each provides. What the process can see: mount, PID, network, UTS, IPC and cgroup namespaces and overlayfs. How much it can use: the memory, cpu and pids controllers. What it may do: user namespace, capabilities, no_new_privs, and, added by a runtime, seccomp and AppArmor or SELinux.">
  <text class="th" x="8" y="18">What it can see</text>
  <text class="t2" x="712" y="18" text-anchor="end">namespaces and the root filesystem</text>
  <rect class="w1" x="8" y="28" width="224" height="66" rx="5"/>
  <text class="th" x="18" y="47">mount namespace</text>
  <text x="18" y="66">its own mount table</text>
  <text class="t2" x="18" y="84">pivot_root drops the host root</text>
  <rect class="w1" x="248" y="28" width="224" height="66" rx="5"/>
  <text class="th" x="258" y="47">overlayfs</text>
  <text x="258" y="66">image layers + a private top</text>
  <text class="t2" x="258" y="84">writes never reach the image</text>
  <rect class="w1" x="488" y="28" width="224" height="66" rx="5"/>
  <text class="th" x="498" y="47">PID namespace</text>
  <text x="498" y="66">shell is PID 1</text>
  <text class="t2" x="498" y="84">PID 3663 on the host</text>
  <rect class="w1" x="8" y="104" width="224" height="66" rx="5"/>
  <text class="th" x="18" y="123">network namespace</text>
  <text x="18" y="142">lo and eth0, 10.99.0.2</text>
  <text class="t2" x="18" y="160">one end of a veth pair</text>
  <rect class="w1" x="248" y="104" width="224" height="66" rx="5"/>
  <text class="th" x="258" y="123">UTS namespace</text>
  <text x="258" y="142">hostname box</text>
  <text class="t2" x="258" y="160">host name unchanged</text>
  <rect class="w1" x="488" y="104" width="224" height="66" rx="5"/>
  <text class="th" x="498" y="123">IPC, cgroup namespaces</text>
  <text x="498" y="142">own shared memory, cgroup /</text>
  <text class="t2" x="498" y="160">host cgroup is /box</text>
  <text class="th" x="8" y="206">How much it can use</text>
  <text class="t2" x="712" y="206" text-anchor="end">cgroup v2 controllers</text>
  <rect class="w2" x="8" y="216" width="224" height="66" rx="5"/>
  <text class="th" x="18" y="235">memory</text>
  <text x="18" y="254">64 MiB, no swap</text>
  <text class="t2" x="18" y="272">over the limit: killed</text>
  <rect class="w2" x="248" y="216" width="224" height="66" rx="5"/>
  <text class="th" x="258" y="235">cpu</text>
  <text x="258" y="254">50 ms in every 100 ms</text>
  <text class="t2" x="258" y="272">over the limit: throttled</text>
  <rect class="w2" x="488" y="216" width="224" height="66" rx="5"/>
  <text class="th" x="498" y="235">pids</text>
  <text x="498" y="254">32 processes</text>
  <text class="t2" x="498" y="272">over the limit: fork fails</text>
  <text class="th" x="8" y="318">What it may do</text>
  <text class="t2" x="712" y="318" text-anchor="end">identity and privilege</text>
  <rect class="w3" x="8" y="328" width="224" height="66" rx="5"/>
  <text class="th" x="18" y="347">user namespace</text>
  <text x="18" y="366">UID 0 inside</text>
  <text class="t2" x="18" y="384">UID 100000 on the host</text>
  <rect class="w3" x="248" y="328" width="224" height="66" rx="5"/>
  <text class="th" x="258" y="347">capabilities</text>
  <text x="258" y="366">3 of 41 kept</text>
  <text class="t2" x="258" y="384">root without root powers</text>
  <rect class="w3" x="488" y="328" width="224" height="66" rx="5"/>
  <text class="th" x="498" y="347">no_new_privs</text>
  <text x="498" y="366">setuid files gain nothing</text>
  <text class="t2" x="498" y="384">set for good, and inherited</text>
  <rect class="box dash" x="8" y="404" width="344" height="66" rx="5"/>
  <text class="th" x="18" y="423">seccomp</text>
  <text x="18" y="442">which system calls it may make</text>
  <text class="t2" x="18" y="460">not in the script; the runtime adds it</text>
  <rect class="box dash" x="368" y="404" width="344" height="66" rx="5"/>
  <text class="th" x="378" y="423">AppArmor, SELinux</text>
  <text x="378" y="442">mandatory rules on files and mounts</text>
  <text class="t2" x="378" y="460">not in the script; the runtime adds it</text>
  <rect class="hot" x="8" y="486" width="704" height="30" rx="5"/>
  <text class="th" x="360" y="506" text-anchor="middle">One host kernel enforces all of it, and every container shares that kernel</text>
</svg>
<figcaption>A container is the sum of independent features, each of which can be left out. The values are the ones from the container built below. The dashed boxes are the parts the script leaves to a real runtime.</figcaption>
</figure>

### A disposable host

A privileged Docker container serves as the "host", which keeps the mounts, cgroups and network devices off your own machine's configuration. `/lab` is a tmpfs because overlayfs cannot put its writable layer on another overlay, which is what the container's own root is.

```bash
docker run -it --rm --privileged --name lab --tmpfs /lab:exec debian:trixie-slim
```

`--privileged` removes most of Docker's protection, so use it only for experiments like this. The output below comes from an x86-64 machine with Linux 6.18, Debian 13's util-linux 2.41 and Docker Engine 29.9; some of it is shortened. ID-mapped mounts on tmpfs need Linux 6.3 or later. Every command runs inside the lab, as its root:

```bash
apt-get update -qq && apt-get install -y -qq curl iproute2 iputils-ping uidmap runc >/dev/null 2>&1
echo root:100000:65536 | tee -a /etc/subuid >> /etc/subgid      # IDs that root may hand out

# a cgroup that delegates controllers may not hold processes itself, so move ours to a leaf
cd /sys/fs/cgroup && mkdir host
for p in $(cat cgroup.procs); do echo $p > host/cgroup.procs; done 2>/dev/null
echo "+cpu +memory +pids" > cgroup.subtree_control
```

### An image in two layers

A base image is a tar file. This one is Alpine's, 8.4 MB unpacked. A second layer is made the way a Dockerfile `RUN` makes one: mount an overlay whose lower directory is the base, run a command in it, and keep the upper directory, which holds only what changed.

```bash
cd /lab && mkdir base tools upper work root
curl -sO https://dl-cdn.alpinelinux.org/alpine/v3.25/releases/x86_64/alpine-minirootfs-3.25.1-x86_64.tar.gz
echo "b1382140c8e6c1b83d2aa7a1e2f1ea96d049110e9e75f79ea64af63ec0fa5a53  alpine-minirootfs-3.25.1-x86_64.tar.gz" | sha256sum -c
tar -xpf alpine-minirootfs-*.tar.gz -C base

mount -t overlay overlay -o lowerdir=base,upperdir=tools,workdir=work root
cp /etc/resolv.conf root/etc/
chroot root apk add --no-cache setpriv
umount root
du -sh base tools
```

```text
alpine-minirootfs-3.25.1-x86_64.tar.gz: OK
(1/3) Installing libcap-ng (0.9.6-r0)
(2/3) Installing libeconf (0.8.8-r0)
(3/3) Installing setpriv (2.42.4-r3)
8.4M	base
188K	tools
```

The container's root will be host UID 100000, but the files in the layers belong to UID 0. An **ID-mapped mount** shifts ownership in the view and leaves the disk alone, so many containers with different mappings can share a layer. The final overlay stacks both layers under an empty writable directory:

```bash
mkdir -p idmap/base idmap/tools
for l in base tools; do
  mount --bind -o X-mount.idmap=b:0:100000:65536 $l idmap/$l
done
stat -c '%u:%g %n' base/etc/shadow idmap/base/etc/shadow

rm -rf work && mkdir work && chown 100000:100000 upper
mount -t overlay overlay \
  -o lowerdir=idmap/tools:idmap/base,upperdir=upper,workdir=work root
```

```text
0:42 base/etc/shadow
100000:100042 idmap/base/etc/shadow
```

### Limits

A cgroup is a directory, and its limits are files in it. The child cgroup allows 64 MiB of memory with no swap, half a CPU, and 32 processes:

```bash
mkdir /sys/fs/cgroup/box && cd /sys/fs/cgroup/box
echo 64M > memory.max
echo 0 > memory.swap.max
echo "50000 100000" > cpu.max      # 50 ms of CPU time in every 100 ms
echo 32 > pids.max
```

### Namespaces and pivot_root

`unshare` will create the namespaces and run the script below as PID 1 inside them. The script still sees the host's files when it starts. It mounts what the container needs, makes the overlay its root, and detaches the old root, after which no path leads back to the host's filesystem. `chroot` would only change where path lookup starts: the host's mounts would remain in the mount table, and a process with `CAP_SYS_CHROOT` can walk out of a chroot.

```bash
cat > /lab/enter.sh <<'EOF'
#!/bin/bash
set -e
cd /lab
hostname box

# a mount point to pivot into, and the kernel filesystems for this container
mount --rbind root root
mount -t proc proc root/proc
mount -t sysfs -o ro sysfs root/sys
mount -t tmpfs -o mode=755 tmpfs root/dev
for d in null zero full random urandom tty; do
  touch root/dev/$d
  mount --bind /dev/$d root/dev/$d
done

# swap the root mount, then detach the old one
mkdir -p root/.old
cd root
pivot_root . .old
cd /
umount -l /.old
rmdir /.old

# keep three capabilities, forbid gaining more, and become the program
exec setpriv --bounding-set=-all,+kill,+net_bind_service,+audit_write \
  --no-new-privs "$@"
EOF
```

Devices are bind-mounted because a user namespace may not create device nodes. `mode=755` on `/dev` matters: with tmpfs's default of 1777, the kernel refuses `open(O_CREAT)` on a device owned by someone else in a sticky directory, and `dd of=/dev/null` fails with "Permission denied".

Now join the cgroup and go in. The subshell joins first, so everything it starts is limited from its first instruction:

```bash
(
  echo $BASHPID > /sys/fs/cgroup/box/cgroup.procs
  exec unshare --user --map-users=0:100000:65536 --map-groups=0:100000:65536 \
    --setuid 0 --setgid 0 \
    --mount --pid --fork --net --uts --ipc --cgroup \
    bash /lab/enter.sh /bin/sh
)
```

```text
/ # id -u; hostname; ps
0
box
PID   USER     TIME  COMMAND
    1 root      0:00 /bin/sh
   25 root      0:00 ps
/ # cat /proc/self/uid_map /proc/self/cgroup
         0     100000      65536
0::/
/ # grep -E 'CapEff|NoNew' /proc/self/status
CapEff:	0000000020000420
NoNewPrivs:	1
/ # hostname x
hostname: sethostname: Operation not permitted
/ # mount -t tmpfs t /mnt
mount: permission denied (are you root?)
```

`20000420` in hexadecimal has bits 5, 10 and 29 set: `CAP_KILL`, `CAP_NET_BIND_SERVICE` and `CAP_AUDIT_WRITE`. The process is UID 0 in its namespace and still may not set the hostname, because that needs `CAP_SYS_ADMIN`, which was dropped from the bounding set.

From a second terminal on the host (`docker exec -it lab bash`), the same shell is an ordinary process with an ordinary PID and an unprivileged UID:

```bash
lsns -t pid -o NS,PID,UID,COMMAND
pid=$(lsns -nt pid -o PID | tail -1 | tr -d ' ')
grep -E '^Uid|NSpid' /proc/$pid/status
```

```text
        NS   PID    UID COMMAND
4026533101     1      0 bash
4026533416  3663 100000 /bin/sh
Uid:	100000	100000	100000	100000
NSpid:	3663	1
```

### A network cable

A new network namespace contains one loopback interface, and that is down. A **veth pair** is a virtual cable; put one end in the container's namespace and configure both ends from the host:

```bash
ip link add veth-box type veth peer name eth0 netns $pid
ip addr add 10.99.0.1/24 dev veth-box
ip link set veth-box up
nsenter -t $pid --net bash -c '
  ip link set lo up
  ip addr add 10.99.0.2/24 dev eth0
  ip link set eth0 up'
ping -c 2 10.99.0.2
```

```text
64 bytes from 10.99.0.2: icmp_seq=1 ttl=64 time=0.341 ms
64 bytes from 10.99.0.2: icmp_seq=2 ttl=64 time=0.033 ms
```

The container can now reach the host at 10.99.0.1 and nothing else. Docker connects the host ends to a bridge and adds NAT rules for the way out; see [Docker networking](docker/docker-networking.html).

### Testing the limits

In the container, a 40 MiB buffer fits and a 100 MiB buffer does not. A loop that wants a whole CPU for ten seconds gets five seconds of it, and the 40 background processes stop short:

```text
/ # dd if=/dev/zero of=/dev/null bs=40M count=1
41943040 bytes (40.0MB) copied, 0.036250 seconds, 1.1GB/s
/ # dd if=/dev/zero of=/dev/null bs=100M count=1
Killed
/ # time timeout 10 sh -c "while :; do :; done"
real	0m 10.04s
user	0m 5.05s
/ # sh -c 'for i in $(seq 40); do sleep 1 & done'
sh: line 0: can't fork: Resource temporarily unavailable
```

The host sees the reasons in the cgroup's files. `memory.events` reads `oom_kill 1`, `pids.events` reads `max 1`, and `cpu.stat` rose by 5.05 s of usage with 101 throttled periods, one for each 100 ms of the loop. The limits fail differently: too much memory kills, too much CPU only slows.

Writes go to the upper directory. After `echo hello > /etc/note; rm /etc/motd` in the container, the host shows the new file, and the deletion as a **whiteout**, a character device numbered 0, 0:

```text
# ls -ln /lab/upper/etc
c--------- 2      0      0 0, 0 Dec 23 00:05 motd
-rw-r--r-- 1 100000 100000    6 Dec 23 00:05 note
```

`base/etc/motd` is untouched. Typing `exit` ends PID 1. The kernel then destroys the namespaces, and the veth pair with them, but `upper` stays on disk. That is what a stopped Docker container is, and `docker rm` deletes it.

### What runc adds

runc makes the same kernel calls from Go and C, driven by a [bundle](#the-runtime-bundle) instead of a script. As a check, a default `runc spec` bundle run in the same lab gave the same `CapEff`, `20000420`, and the same `NoNewPrivs`. The rest is what the script leaves out:

| Area | The script | runc |
|---|---|---|
| System calls | All of them | Loads the seccomp filter in `config.json`. `runc spec` writes none; Docker and containerd supply one |
| `/proc` and `/sys` | Whole `/proc` mounted | Masks `/proc/kcore`, `/proc/keys`, `/sys/firmware` and others; makes `/proc/sys` and `/proc/sysrq-trigger` read-only |
| Devices | Six bind mounts | A full `/dev` with `pts`, `shm` and `mqueue`, plus an eBPF device filter on the cgroup |
| Mandatory access control | None | Applies the AppArmor profile or SELinux label |
| Lifecycle | One command, one terminal | `create` and `start` as separate steps, with hooks between them for networking; saved state for `exec`, `kill` and `delete` |
| Hostile images | Trusts every path in the image | Resolves mount targets so that a symlink in the image cannot point them at the host, protects its own binary from being overwritten, and closes stray file descriptors |
| User namespace | Always | Only if the bundle asks. `runc spec` and Docker's defaults do not, so there the script is the stricter one |

The user namespace also covers some of the gaps. In the script's container, writing `/proc/sys/kernel/panic` and reading `/proc/kcore` both failed with "Permission denied", because those files belong to the real UID 0. The "Hostile images" row has no such cover, and the [runc vulnerabilities](#runc) listed below were found there. Use the script to learn from and runc to run things.

## The Open Container Initiative (OCI)

The **Open Container Initiative**, founded in 2015 under the Linux Foundation, maintains three specifications:

| Specification | Defines | Current version |
|---------------|---------|-----------------|
| [**Image**](https://github.com/opencontainers/image-spec) | Image layout: a manifest listing content-addressed layer tarballs and a JSON config (entrypoint, environment, architecture); multi-architecture index | 1.1 (2024) |
| [**Runtime**](https://github.com/opencontainers/runtime-spec) | The filesystem bundle (a root filesystem plus `config.json`) and the lifecycle operations a runtime must implement | 1.3 (November 2025) |
| [**Distribution**](https://github.com/opencontainers/distribution-spec) | The registry HTTP API for pushing and pulling, derived from the Docker Registry v2 protocol | 1.1 (2024) |

Version 1.1 of the image and distribution specifications standardized **artifacts** and the **referrers API**. Registries can now store arbitrary content (Helm charts, SBOMs, signatures, WebAssembly modules, ML model weights) and link it to an image, which is how tools such as Sigstore cosign and Notation attach signatures and attestations.

### The runtime bundle

A low-level runtime knows nothing about registries or layers. It receives a directory containing an extracted root filesystem and a `config.json`, and starts a process as described. You can build a bundle by hand:

```bash
mkdir -p mybundle/rootfs && cd mybundle
docker export "$(docker create alpine)" | tar -C rootfs -xf -   # flatten an image into rootfs/
runc spec                                                       # write a default config.json
sudo runc run demo                                              # create and start in one step
```

An abridged `config.json`:

```json
{
  "ociVersion": "1.3.0",
  "process": {
    "user": { "uid": 1000, "gid": 1000 },
    "args": ["/usr/bin/myapp", "--serve"],
    "env": ["PATH=/usr/local/bin:/usr/bin:/bin"],
    "cwd": "/",
    "capabilities": {
      "bounding": ["CAP_NET_BIND_SERVICE"],
      "effective": ["CAP_NET_BIND_SERVICE"],
      "permitted": ["CAP_NET_BIND_SERVICE"]
    },
    "noNewPrivileges": true
  },
  "root": { "path": "rootfs", "readonly": true },
  "linux": {
    "namespaces": [
      { "type": "pid" }, { "type": "network" }, { "type": "ipc" },
      { "type": "uts" }, { "type": "mount" }, { "type": "cgroup" }
    ],
    "resources": {
      "memory": { "limit": 536870912 },
      "cpu": { "quota": 50000, "period": 100000 },
      "pids": { "limit": 256 }
    },
    "seccomp": {
      "defaultAction": "SCMP_ACT_ERRNO",
      "architectures": ["SCMP_ARCH_X86_64"],
      "syscalls": [
        { "names": ["read", "write", "openat", "close", "..."], "action": "SCMP_ACT_ALLOW" }
      ]
    }
  }
}
```

The whole isolation policy is in this file: which namespaces to create, the cgroup limits (here 512 MiB of memory and half a CPU), the capability set, and a seccomp allowlist. The file says *what* isolation to provide, not *how*. runc implements it with kernel namespaces; gVisor and Kata read the same file and implement equivalent isolation with a user-space kernel or a virtual machine. That separation is what lets sandboxed runtimes slot in unnoticed.

The runtime specification defines a small lifecycle that every runtime implements:

```mermaid
stateDiagram-v2
    [*] --> creating: create
    creating --> created: environment ready
    created --> running: start
    running --> stopped: process exits or kill
    created --> stopped: kill
    stopped --> [*]: delete
```

## Low-level runtimes

### runc

**runc** is the reference OCI runtime, extracted from Docker in 2015 and written in Go. It is the default in Docker, containerd and most Kubernetes distributions. It is a command-line tool with no daemon: given a bundle, it creates namespaces, configures cgroups, applies capabilities, seccomp and LSM policy, pivots into the root filesystem and executes the process.

```bash
sudo runc list               # containers known to this runc state directory
sudo runc exec demo sh       # run another process inside a container
sudo runc kill demo KILL     # the demo is a shell as PID 1, which ignores TERM
sudo runc delete demo
```

The current release series is 1.6 (November 2026). Each minor series is supported for about a year: at 1.6.0 the 1.3 series went out of support, 1.5 gets security and significant fixes, and 1.4 only high-severity ones until April 2027. runc has a history of container-escape vulnerabilities in the narrow window when it prepares the container's filesystem, from CVE-2019-5736 (overwriting the host runc binary) to CVE-2024-21626 ("Leaky Vessels", a leaked file descriptor) and a group of mount-race issues disclosed in November 2025 (CVE-2025-31133, CVE-2025-52565 and CVE-2025-52881). Keeping runc patched is a routine but important part of host maintenance.

### crun and youki

**crun** (Red Hat) implements the same specification in C. It starts containers faster and uses less memory than runc because it has no Go runtime to initialize, which matters at high density. It is the default in Podman on Fedora and RHEL and a drop-in replacement for runc elsewhere. crun can also run WebAssembly modules through an embedded Wasm engine (see [Running Wasm in container infrastructure](#running-wasm-in-container-infrastructure)).

**youki** is a Rust implementation and a CNCF sandbox project, motivated by Rust's memory safety for code that manipulates namespaces and file descriptors.

| | runc | crun | youki |
|---|---|---|---|
| Language | Go | C | Rust |
| Maintainer | OCI | Red Hat / containers project | CNCF sandbox |
| Default in | Docker, containerd, most Kubernetes | Podman (Fedora, RHEL) | (opt-in) |
| Relative start-up time | Baseline | Fastest | Between the two |
| Wasm support | No | Yes (compile-time option) | Experimental |

## High-level runtimes

### containerd

**containerd** is a daemon that handles everything the low-level runtime ignores: pulling and verifying images, storing content, managing filesystem snapshots, and the container lifecycle, exposed over a gRPC API. It graduated from the CNCF in 2019 and is the most widely deployed Kubernetes runtime; Docker uses it internally.

For each container (or each Kubernetes pod), containerd starts a **shim** that becomes the container's parent. The shim interface is also the main extension point: alternative runtimes such as Kata, gVisor and the Wasm shims plug in as containerd shims (for example `io.containerd.kata.v2` or `io.containerd.wasmtime.v1`).

containerd 2.0 (November 2024) removed long-deprecated APIs and introduced a new configuration format (version 3). The project now designates long-term-support releases: as of December 2026, 2.3 is the newest LTS line (supported until April 2028), 2.0 has extended support until March 2027, and 2.4 is the latest feature release. The 1.7 line reached end of life on 30 September 2026.

```bash
nerdctl run -d --name web -p 8080:80 nginx   # Docker-compatible CLI for containerd
nerdctl ps
ctr -n k8s.io containers list                # low-level debugging client
crictl ps                                    # talks CRI, works with containerd or CRI-O
```

### CRI-O

**CRI-O** implements the Kubernetes CRI and nothing else. It pulls images, manages pod sandboxes and delegates to an OCI runtime (runc or crun), with no build tooling or general-purpose API. Its minor versions track Kubernetes minor versions one to one. It is the runtime in Red Hat OpenShift and a common choice for clusters that want the smallest possible node runtime.

### Podman

**Podman** offers a Docker-compatible CLI without a central daemon. Each `podman run` forks a small `conmon` monitor and invokes the OCI runtime directly, so containers are ordinary child processes of the user who started them. This makes **rootless** operation natural and integrates well with systemd (through Quadlet unit files). Podman can also serve the Docker API over a socket for tools that expect it.

containerd and CRI-O are interchangeable at the CRI boundary; runc, crun, gVisor and Kata are interchangeable at the OCI boundary. "Docker versus containerd versus CRI-O" is therefore rarely an either-or choice: the products sit at different layers.

## User namespaces and rootless containers

By default, root inside a container is root on the host (UID 0), constrained only by capabilities, seccomp and LSMs. **User namespaces** map container UIDs to an unprivileged range on the host, so a process that escapes the container arrives as an unprivileged user.

<figure class="fig">
<svg viewBox="0 0 720 232" role="img" aria-label="UID mapping. Without a user namespace container UID 0 is host UID 0. With a mapping of 0 100000 65536, container UIDs 0 to 65535 become host UIDs 100000 to 165535, so container root is host UID 100000.">
  <defs><marker id="ca2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="14" y="18">Without a user namespace</text>
  <text class="t2" x="14" y="44">in the container</text>
  <text class="t2" x="72" y="142">on the host</text>
  <rect class="w2" x="14" y="52" width="96" height="34" rx="5"/>
  <text class="tm" x="62" y="74" text-anchor="middle">UID 0</text>
  <rect class="w2" x="14" y="150" width="96" height="34" rx="5"/>
  <text class="tm" x="62" y="172" text-anchor="middle">UID 0</text>
  <path class="edge" d="M62 86V146" marker-end="url(#ca2)"/>
  <rect class="w1" x="124" y="52" width="96" height="34" rx="5"/>
  <text class="tm" x="172" y="74" text-anchor="middle">UID 1000</text>
  <rect class="w1" x="124" y="150" width="96" height="34" rx="5"/>
  <text class="tm" x="172" y="172" text-anchor="middle">UID 1000</text>
  <path class="edge" d="M172 86V146" marker-end="url(#ca2)"/>
  <rect class="w1" x="234" y="52" width="96" height="34" rx="5"/>
  <text class="tm" x="282" y="74" text-anchor="middle">UID 10001</text>
  <rect class="w1" x="234" y="150" width="96" height="34" rx="5"/>
  <text class="tm" x="282" y="172" text-anchor="middle">UID 10001</text>
  <path class="edge" d="M282 86V146" marker-end="url(#ca2)"/>
  <text class="t2" x="14" y="210">An escaped root process is host root.</text>
  <text class="th" x="374" y="18">With the map  0 100000 65536</text>
  <text class="t2" x="374" y="44">in the container</text>
  <text class="t2" x="432" y="142">on the host</text>
  <rect class="w2" x="374" y="52" width="96" height="34" rx="5"/>
  <text class="tm" x="422" y="74" text-anchor="middle">UID 0</text>
  <rect class="w1" x="374" y="150" width="96" height="34" rx="5"/>
  <text class="tm" x="422" y="172" text-anchor="middle">100000</text>
  <path class="edge" d="M422 86V146" marker-end="url(#ca2)"/>
  <rect class="w1" x="484" y="52" width="96" height="34" rx="5"/>
  <text class="tm" x="532" y="74" text-anchor="middle">UID 1000</text>
  <rect class="w1" x="484" y="150" width="96" height="34" rx="5"/>
  <text class="tm" x="532" y="172" text-anchor="middle">101000</text>
  <path class="edge" d="M532 86V146" marker-end="url(#ca2)"/>
  <rect class="w1" x="594" y="52" width="96" height="34" rx="5"/>
  <text class="tm" x="642" y="74" text-anchor="middle">UID 10001</text>
  <rect class="w1" x="594" y="150" width="96" height="34" rx="5"/>
  <text class="tm" x="642" y="172" text-anchor="middle">110001</text>
  <path class="edge" d="M642 86V146" marker-end="url(#ca2)"/>
  <text class="t2" x="374" y="210">An escaped root process is UID 100000,</text>
  <text class="t2" x="374" y="226">which owns nothing on the host.</text>
</svg>
<figcaption>The mapping is three numbers in <code>/proc/&lt;pid&gt;/uid_map</code>: first container UID, first host UID, length. Capabilities follow the same rule: container root is privileged only over resources its own namespace owns.</figcaption>
</figure>

- **Rootless Docker and Podman** run the whole engine as a normal user inside a user namespace.
- **Kubernetes** supports user namespaces per pod with `hostUsers: false`. The feature [reached stable in v1.36](https://kubernetes.io/blog/2026/04/23/kubernetes-v1-36-userns-ga/) (April 2026). It requires Linux 6.3 or later, containerd 2.0+ or CRI-O 1.25+, and runc 1.2+ or crun 1.9+.

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: userns-demo
spec:
  hostUsers: false          # root in the pod maps to an unprivileged host UID
  containers:
  - name: app
    image: nginx
```

User namespaces are the cheapest large security improvement available for ordinary containers, and they mitigate several of the runc escapes listed above.

## Sandboxed runtimes

Sandboxed runtimes keep the OCI interface, so orchestrators and image tooling do not change, but put a stronger boundary between the workload and the host kernel. The two main designs take opposite routes.

<figure class="fig">
<svg viewBox="0 0 720 424" role="img" aria-label="Four stacks side by side. runc: the process calls the host kernel directly. gVisor: a user-space kernel called the Sentry handles system calls. Kata or Firecracker: a guest kernel and a virtual machine monitor sit between. WebAssembly: a bytecode module can only call imported host functions.">
  <defs><marker id="ca3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="90" y="20" text-anchor="middle">runc / crun</text>
  <rect class="hot" x="8" y="32" width="164" height="60" rx="5"/>
  <text x="90" y="67.0" text-anchor="middle">your process</text>
  <path class="edge" d="M90 94V262" marker-end="url(#ca3)"/>
  <rect class="box" x="10" y="204" width="160" height="38" rx="5"/>
  <text class="t2" x="90" y="220" text-anchor="middle">direct system calls</text>
  <text class="t2" x="90" y="236" text-anchor="middle">filtered by seccomp</text>
  <text class="th" x="270" y="20" text-anchor="middle">gVisor</text>
  <rect class="hot" x="188" y="32" width="164" height="60" rx="5"/>
  <text x="270" y="67.0" text-anchor="middle">your process</text>
  <text class="t2" x="192" y="107">all syscalls</text>
  <rect class="w3" x="188" y="114" width="164" height="56" rx="5"/>
  <text x="270" y="147.0" text-anchor="middle">Sentry</text>
  <path class="edge" d="M270 172V262" marker-end="url(#ca3)"/>
  <rect class="box" x="190" y="204" width="160" height="38" rx="5"/>
  <text class="t2" x="270" y="220" text-anchor="middle">a short allowlist</text>
  <text class="t2" x="270" y="236" text-anchor="middle">from the Sentry only</text>
  <text class="th" x="450" y="20" text-anchor="middle">Kata, Firecracker</text>
  <rect class="hot" x="368" y="32" width="164" height="60" rx="5"/>
  <text x="450" y="67.0" text-anchor="middle">your process</text>
  <text class="t2" x="372" y="107">all syscalls</text>
  <rect class="w3" x="368" y="114" width="164" height="38" rx="5"/>
  <text x="450" y="138.0" text-anchor="middle">guest kernel</text>
  <rect class="w4" x="368" y="158" width="164" height="34" rx="5"/>
  <text x="450" y="180.0" text-anchor="middle">VMM (user space)</text>
  <path class="edge" d="M450 194V262" marker-end="url(#ca3)"/>
  <rect class="box" x="370" y="204" width="160" height="38" rx="5"/>
  <text class="t2" x="450" y="220" text-anchor="middle">KVM + virtio</text>
  <text class="t2" x="450" y="236" text-anchor="middle">device emulation</text>
  <text class="th" x="630" y="20" text-anchor="middle">WebAssembly</text>
  <rect class="hot" x="548" y="32" width="164" height="60" rx="5"/>
  <text x="630" y="67.0" text-anchor="middle">wasm module</text>
  <text class="t2" x="552" y="107">imported functions</text>
  <rect class="w3" x="548" y="114" width="164" height="56" rx="5"/>
  <text x="630" y="147.0" text-anchor="middle">runtime + WASI</text>
  <path class="edge" d="M630 172V262" marker-end="url(#ca3)"/>
  <rect class="box" x="550" y="204" width="160" height="38" rx="5"/>
  <text class="t2" x="630" y="220" text-anchor="middle">whatever the host</text>
  <text class="t2" x="630" y="236" text-anchor="middle">function chooses to do</text>
  <rect class="w2" x="8" y="266" width="704" height="34" rx="5"/>
  <text class="th" x="360" y="288" text-anchor="middle">Host kernel (shared by every column)</text>
  <text class="th" x="8" y="326">An escape needs:</text>
  <text class="t2" x="90" y="350" text-anchor="middle">a kernel bug</text>
  <text class="t2" x="90" y="367" text-anchor="middle">and the host is lost</text>
  <text class="t2" x="270" y="350" text-anchor="middle">a Sentry bug, then</text>
  <text class="t2" x="270" y="367" text-anchor="middle">a host kernel bug</text>
  <text class="t2" x="450" y="350" text-anchor="middle">a guest kernel bug, then</text>
  <text class="t2" x="450" y="367" text-anchor="middle">a VMM or KVM bug</text>
  <text class="t2" x="630" y="350" text-anchor="middle">a compiler or runtime bug</text>
  <text class="t2" x="630" y="367" text-anchor="middle">(add a process sandbox)</text>
  <text class="th" x="8" y="398">Compatibility:</text>
  <text class="t2" x="90" y="418" text-anchor="middle">any Linux binary</text>
  <text class="t2" x="270" y="418" text-anchor="middle">most Linux binaries</text>
  <text class="t2" x="450" y="418" text-anchor="middle">any Linux binary</text>
  <text class="t2" x="630" y="418" text-anchor="middle">code compiled to Wasm</text>
</svg>
<figcaption>What stands between untrusted code and the shared host kernel. The grey box is what still reaches that kernel. Moving right buys fewer reachable kernel entry points and pays for them in memory (a guest kernel), in system-call cost (gVisor), or in what you can run at all (Wasm).</figcaption>
</figure>

### gVisor

**gVisor** (Google) runs as the OCI runtime `runsc`. Its **Sentry** component is an application kernel written in Go that implements the Linux system-call interface in user space. The container's system calls are intercepted (by the default *systrap* platform, or with hardware virtualization on the *KVM* platform) and handled by the Sentry, which itself makes only a small, seccomp-restricted set of calls to the host kernel. File access goes through a separate **Gofer** process or a directly mounted filesystem.

- **Isolation:** the host kernel's large system-call surface is replaced by gVisor's much smaller one, written in a memory-safe language.
- **Cost:** system-call-heavy and I/O-heavy workloads pay a noticeable overhead; a small number of system calls and `/proc` or `/sys` behaviors are not implemented.
- **Use for:** running untrusted code at high density without a VM per workload. It underpins GKE Sandbox and Google's serverless platforms.

```bash
# Docker: register runsc in /etc/docker/daemon.json, then select it per container
docker run --rm --runtime=runsc hello-world
```

### Kata Containers

**Kata Containers** runs each pod inside a lightweight virtual machine with its own guest kernel. A hardware-virtualization boundary (Intel VT-x, AMD-V, Arm virtualization extensions) separates the workload from the host; a kernel exploit inside the pod compromises only that disposable VM. [Kata 4.0](https://katacontainers.io/blog/kata-containers-4-0-0-release-overview/) (July 2026) made the runtime's Rust rewrite the default. It supports QEMU, Cloud Hypervisor and Dragonball, a VMM that runs inside the shim process. Firecracker is supported only through the older Go runtime, which is deprecated and gets fixes at least until Kata 5.0.

- **Isolation:** VM-grade, with container ergonomics and full Linux compatibility, since the guest runs a real kernel.
- **Cost:** a guest kernel per pod means more memory and slower start-up than runc (typically hundreds of milliseconds). Nested virtualization is needed to run it inside cloud VMs that do not expose bare-metal virtualization.
- **Use for:** hostile multi-tenancy, compliance regimes that require VM isolation, and confidential computing (Kata is the basis of the CNCF Confidential Containers project, which runs pods inside hardware-encrypted VMs such as AMD SEV-SNP and Intel TDX).

### Selecting a runtime in Kubernetes

A **RuntimeClass** names a handler configured in the node's containerd or CRI-O. Pods opt in by name, and the optional `overhead` field lets the scheduler account for the sandbox's own memory and CPU:

```yaml
apiVersion: node.k8s.io/v1
kind: RuntimeClass
metadata:
  name: kata
handler: kata              # must match a runtime configured on the node
overhead:
  podFixed:
    memory: "160Mi"
    cpu: "250m"
---
apiVersion: v1
kind: Pod
metadata:
  name: untrusted-job
spec:
  runtimeClassName: kata
  containers:
  - name: job
    image: registry.example.com/untrusted:1.0
```

### Comparison

| Property | runc / crun | gVisor | Kata Containers |
|----------|-------------|--------|-----------------|
| Isolation boundary | Shared host kernel | User-space application kernel | Per-pod VM with guest kernel |
| Host kernel exposure | Full syscall surface (filtered by seccomp) | Small allowlisted set | Via the VMM and virtio devices |
| Start-up | Fastest | Fast | Slower (hundreds of ms) |
| Linux compatibility | Native | Most, not all | Native (real kernel) |
| Memory overhead | Minimal | Low to moderate | Highest (guest kernel per pod) |
| Needs hardware virtualization | No | No (optional KVM platform) | Yes |
| Typical use | Trusted workloads | Untrusted code at density | Hostile tenants, compliance, confidential computing |

## Firecracker microVMs

**Firecracker** (AWS, open source since 2018) is a **virtual machine monitor**, a minimal replacement for QEMU, written in Rust and built on Linux KVM. It powers AWS Lambda and AWS Fargate. It is not an OCI runtime itself; it launches **microVMs** with only the devices a serverless workload needs: virtio network, block and vsock devices, a serial console, and a minimal keyboard controller used only to reset the VM.

Its published [specification](https://github.com/firecracker-microvm/firecracker/blob/main/SPECIFICATION.md), most of it enforced in CI, sets these limits:

- The VMM starts within 8 ms of CPU time (6 to 60 ms wall clock) to API readiness.
- A guest reaches `/sbin/init` within **125 ms** of the start instruction.
- The VMM's own memory overhead is **5 MiB or less** for a 1 vCPU, 128 MiB microVM.

Each Firecracker process runs inside a **jailer** that applies namespaces, cgroups, a seccomp filter and a chroot, so a compromised VMM is itself contained.

```mermaid
flowchart LR
    REQ["Function invocation"] --> SCHED["Placement service"]
    SCHED --> J["jailer<br/>(namespaces, cgroups,<br/>seccomp, chroot)"]
    J --> FC["Firecracker VMM<br/>(one process per microVM)"]
    FC -->|KVM| VM["microVM<br/>guest kernel + runtime + function"]
```

Firecracker connects to the container world through **Kata Containers**, whose deprecated Go runtime can use it as its VMM, and through **firecracker-containerd**, which lets containerd run OCI containers inside microVMs. Firecracker is the isolation engine; those projects make it speak OCI.

Choose Firecracker (usually through a platform built on it) when you need VM-grade isolation with fast start-up at high density, the serverless and sandboxed-code-execution case. For long-running services, an ordinary container or an ordinary VM is simpler.

The VM-per-container pattern has spread beyond servers. Apple's open-source [`container`](https://github.com/apple/container) tool (1.0 in June 2026, for macOS 26 on Apple silicon) runs each Linux container in its own lightweight VM rather than placing all containers in one shared Linux VM as Docker Desktop does.

## WebAssembly

WebAssembly (Wasm) is a different kind of workload rather than a stronger wall around a Linux process. runc, gVisor and Kata all run an ordinary Linux binary and differ in how strongly they isolate it. A Wasm runtime executes a portable **bytecode module** inside a virtual machine that starts with no access to anything outside its own linear memory.

### Properties

- **Portable.** The same `.wasm` file runs on x86-64, Arm64 or any other architecture with a runtime, so there is no per-architecture image build.
- **Sandboxed by construction.** A module can only call functions its host explicitly provides. There is no ambient access to files, network or environment to take away.
- **Fast to start.** A precompiled module instantiates in microseconds to a few milliseconds, with no kernel, init process or filesystem setup.
- **Small.** Modules are typically kilobytes to a few megabytes.
- **Language support varies.** Rust, C and C++ compile to Wasm well; Go (including TinyGo), C#/.NET, Kotlin and others have working toolchains; languages that rely on a large dynamic runtime or native extensions (much of Python's scientific stack, for example) are harder.

### WASI

Core Wasm can compute but cannot open a file or a socket. The **WebAssembly System Interface (WASI)**, developed in the W3C WebAssembly Community Group, defines standard interfaces for doing so, based on capabilities the host grants.

| Version | Released | Model |
|---------|----------|-------|
| WASI 0.1 ("preview 1") | 2019 onward | POSIX-like functions on a single module; still widely supported |
| WASI 0.2 ("preview 2") | January 2024 | Rebuilt on the **Component Model**; interfaces defined in WIT, including `wasi:cli`, `wasi:filesystem`, `wasi:sockets`, `wasi:http` |
| WASI 0.3 | June 2026 | Native async in the Component Model (`async func`, `stream<T>`, `future<T>`); `wasi:io` folded into the canonical ABI |

Capabilities are granted at launch. A module sees only the directories and resources the host pre-opens:

```bash
# Build a Rust program for WASI 0.2
cargo build --release --target wasm32-wasip2

# Run it with Wasmtime, granting access to ./data only (visible to the guest as /data)
wasmtime run --dir ./data::/data target/wasm32-wasip2/release/app.wasm /data/input.txt
```

Without `--dir`, the same program's attempt to open the file fails, because the module was never given a handle to any directory.

**WASIX** is a separate set of POSIX extensions (threads, `fork`, signals, full sockets) defined by Wasmer. It eases porting existing POSIX software but is not part of the WASI standard and is supported mainly by Wasmer's runtime.

### The Component Model

The Component Model lets modules written in different languages call each other through typed interfaces described in **WIT** (Wasm Interface Type), with the runtime handling data conversion. No shared memory layout or foreign-function glue is needed.

```wit
package example:service@0.1.0;

interface handler {
  record request {
    path: string,
    body: list<u8>,
  }
  record response {
    status: u16,
    body: list<u8>,
  }
  handle: func(req: request) -> response;
}

world service {
  export handler;
}
```

A component that exports `handler` can be written in Rust and called from a host or another component written in Go or JavaScript. For HTTP services, the standard `wasi:http/proxy` world plays this role, and frameworks such as Fermyon Spin and wasmCloud build on it.

### Runtimes

| Runtime | Maintainer | Notes |
|---------|------------|-------|
| **Wasmtime** | Bytecode Alliance | Reference implementation of WASI 0.2/0.3 and the Component Model; Cranelift compiler |
| **WasmEdge** | CNCF | Edge and AI-inference focus; embedded by crun |
| **Wasmer** | Wasmer Inc. | WASIX, package registry |
| **WAMR** | Bytecode Alliance | Interpreter and AOT modes for microcontrollers and embedded devices |

### Running Wasm in container infrastructure

Wasm modules can be packaged as OCI images or artifacts, stored in ordinary registries, and scheduled by Kubernetes. Two integration points exist:

- **crun** built with a Wasm handler detects Wasm images (flagged with the annotation `module.wasm.image/variant=compat-smart`) and runs the module in an embedded engine such as WasmEdge or Wasmtime instead of executing a Linux binary.
- **runwasi** is a containerd project that provides shims running modules directly under containerd (for example `io.containerd.wasmtime.v1`). The Spin shim used by **SpinKube** builds on it.

```toml
# /etc/containerd/config.toml (containerd 2.x, config version 3)
[plugins.'io.containerd.cri.v1.runtime'.containerd.runtimes.wasmtime]
  runtime_type = "io.containerd.wasmtime.v1"
```

```yaml
apiVersion: node.k8s.io/v1
kind: RuntimeClass
metadata:
  name: wasmtime
handler: wasmtime
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: wasm-app
spec:
  replicas: 3
  selector:
    matchLabels: { app: wasm-app }
  template:
    metadata:
      labels: { app: wasm-app }
    spec:
      runtimeClassName: wasmtime
      containers:
      - name: app
        image: registry.example.com/wasm-app:1.0
        resources:
          limits: { memory: "32Mi", cpu: "100m" }
```

The orchestrator treats the pod like any other; only the node's runtime knows it is executing bytecode. An earlier approach, **Krustlet** (a replacement kubelet written in Rust for Wasm workloads), is no longer maintained; the shim-based approach replaced it.

### Where Wasm fits

Wasm's advantage is start-up time, footprint and a capability-based sandbox, not steady-state speed: compiled Wasm usually runs somewhat slower than equivalent native code. It suits:

- Serverless and edge functions where cold start dominates latency (Fastly Compute, Cloudflare Workers, Spin on Kubernetes).
- Plugin systems that must run third-party code safely inside a host application (Envoy and proxy filters, databases, editors, games).
- Small, stateless request handlers in scale-to-zero platforms.

It is a poor fit for existing applications with large native dependencies, heavy threading, or reliance on Linux-specific behavior. Wasm complements containers rather than replacing them.

## Choosing a runtime

Choose the lightest isolation boundary that meets your trust and compatibility requirements.

```mermaid
flowchart TD
    T{"Does untrusted or<br/>third-party code run<br/>next to other tenants?"}
    T -- No --> STD["Standard runtime<br/>runc or crun, via containerd or CRI-O<br/>+ user namespaces, seccomp"]
    T -- Yes --> C{"Is the code compiled<br/>to WebAssembly,<br/>or can it be?"}
    C -- Yes --> WASM["Wasm runtime<br/>(Wasmtime, WasmEdge, Spin)"]
    C -- No --> V{"Need VM-grade isolation,<br/>full syscall compatibility,<br/>or confidential computing?"}
    V -- Yes --> KATA["Kata Containers<br/>or Firecracker microVMs"]
    V -- No --> GV["gVisor"]
```

| Requirement | Choice | Reason |
|-------------|--------|--------|
| Trusted internal workloads | **runc** or **crun** via containerd, CRI-O, Docker or Podman | Fastest, fully compatible, universal tooling |
| Hardened ordinary containers | The above plus **user namespaces**, rootless mode, a tight seccomp profile | Large security gain with no compatibility cost |
| Kubernetes node runtime | **containerd** or **CRI-O** | Both implement the CRI and delegate to any OCI runtime |
| Untrusted code at high density | **gVisor** | Small host-kernel exposure without a VM per workload |
| Hostile multi-tenancy or compliance | **Kata Containers** | Hardware-virtualization boundary with container tooling |
| Per-request isolation at serverless scale | **Firecracker** (directly or through firecracker-containerd) | Guest boot within 125 ms, a few MiB of VMM overhead |
| Instant start, tiny footprint, safe plugins | **WebAssembly / WASI** | Capability sandbox, microsecond-to-millisecond instantiation |

Three axes decide most cases:

1. **Trust.** If only your own code runs on the host, a standard container is almost always right. Add a sandbox when something untrusted shares a host with something it must not reach.
2. **Start-up and density.** Scale-to-zero and per-request isolation push toward Firecracker (VM-grade) or Wasm (lightweight sandbox).
3. **Compatibility.** runc and Kata run any Linux binary unchanged; gVisor runs most; Wasm runs only code compiled for it.

## See also

- [Docker Fundamentals](docker/fundamentals.html): namespaces, layers and the everyday container workflow
- [Docker: Storage &amp; Security](docker/storage-security.html): hardening an ordinary container before reaching for a sandbox
- [Kubernetes](kubernetes/): orchestrating any OCI runtime through the CRI
- [Cloud and Container Security](cybersecurity/cloud-and-container-security.html): threat models for multi-tenant platforms
- [Processes &amp; Memory](../linux/processes-and-memory.html): the kernel side of a container
- Upstream documentation: [containerd](https://containerd.io/), [CRI-O](https://cri-o.io/), [gVisor](https://gvisor.dev/docs/), [Kata Containers](https://katacontainers.io/), [WASI](https://wasi.dev/)
