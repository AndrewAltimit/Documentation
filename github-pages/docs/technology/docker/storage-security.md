---
layout: docs
title: "Docker: Storage & Security"
description: "Where container data lives and how to keep it: copy-on-write, volumes, bind mounts, tmpfs and backups. Then how to harden the image, the runtime and the host around it."
permalink: /docs/technology/docker/storage-security.html
---

Storage decides what survives when a container is removed; security decides who and what can reach that data, and the host, while the container runs. The two are coupled: a database volume that outlives its container is the most valuable thing an attacker can reach, and a secret copied into an image layer is a storage decision with a security consequence. This page covers Docker's mount types, backup and restore, and the layered controls that harden images, builds, secrets, the container runtime, and the host. Network isolation, also a security control, has its own page: [Docker: Networking](docker-networking.html).

## Docker Storage: Volumes, Bind Mounts, and tmpfs

A container's root filesystem is a stack: the image's read-only layers with one thin **writable layer** on top, joined by overlayfs. Reads fall through the stack to the topmost copy of a file. Writes always land in the writable layer, which is deleted with the container. Three operations follow from that:

- **Modify** a file that lives in the image and the kernel first copies the *whole file* up into the writable layer. The size of the edit does not matter.
- **Delete** a file from the image and nothing is freed. overlayfs records a **whiteout**, a character device numbered 0/0, that hides the name.
- **Create** a file and it exists only in the writable layer.

{% include lab.html id="overlayfs" title="Copy-up and whiteouts" caption="Each column is a file and each row a layer, newest on top. Append a single byte to <b>data.db</b> and watch 512 MB get copied. Then delete <b>build.tar</b> and commit: the container no longer sees it, but the image has not shrunk." %}

This is measurable. Overwriting one byte of a 512 MiB file baked into an image took 30 seconds the first time on a busy Docker Desktop host, and 5 milliseconds the second time, when the copy already existed. `docker ps -s` then reported a 537 MB writable layer for that one changed byte. (On filesystems with reflinks, such as XFS and Btrfs, the kernel can clone the extents instead, which makes the first write cheap too.)

```bash
docker run -d --name cow my-image-with-big-file
docker exec cow sh -c 'printf x | dd of=/big.db bs=1 conv=notrunc'
docker ps -s --filter name=cow     # SIZE: writable layer (virtual: layer + image)
docker diff cow                    # A added, C changed, D deleted, relative to the image
```

Anything that must persist, be shared, or be written heavily belongs in a **mount** instead, which bypasses the stack entirely.

<figure class="fig">
<svg viewBox="0 0 720 318" role="img" aria-label="Five paths inside a container and what backs each one: the writable layer, a volume, a host directory, host memory, and another image, with what happens to the data when the container goes away.">
  <defs><marker id="sa1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="14" y="22">Path in the container</text>
  <text class="th" x="236" y="22">What it really is</text>
  <text class="th" x="536" y="22">What survives</text>
  <rect class="box" x="14" y="36" width="176" height="44" rx="5"/>
  <text class="tm" x="24" y="54">/</text>
  <text class="t2" x="24" y="71">everything not mounted</text>
  <path class="edge" d="M190 58H230" marker-end="url(#sa1)"/>
  <rect class="box" x="236" y="36" width="280" height="44" rx="5"/>
  <text x="248" y="54">Writable layer over the image</text>
  <text class="t2" x="248" y="71">overlayfs, copy-on-write</text>
  <text x="536" y="63">Deleted by docker rm</text>
  <rect class="w1" x="14" y="92" width="176" height="44" rx="5"/>
  <text class="tm" x="24" y="110">/var/lib/postgresql</text>
  <text class="t2" x="24" y="127">volume</text>
  <path class="edge" d="M190 114H230" marker-end="url(#sa1)"/>
  <rect class="w1" x="236" y="92" width="280" height="44" rx="5"/>
  <text x="248" y="110">Volume pgdata</text>
  <text class="t2" x="248" y="127">/var/lib/docker/volumes/pgdata/_data</text>
  <text x="536" y="119">Kept until volume rm</text>
  <rect class="w2" x="14" y="148" width="176" height="44" rx="5"/>
  <text class="tm" x="24" y="166">/app</text>
  <text class="t2" x="24" y="183">bind mount</text>
  <path class="edge" d="M190 170H230" marker-end="url(#sa1)"/>
  <rect class="w2" x="236" y="148" width="280" height="44" rx="5"/>
  <text x="248" y="166">Host directory</text>
  <text class="t2" x="248" y="183">~/project, the same inodes</text>
  <text x="536" y="175">It is the host file</text>
  <rect class="w4" x="14" y="204" width="176" height="44" rx="5"/>
  <text class="tm" x="24" y="222">/tmp</text>
  <text class="t2" x="24" y="239">tmpfs</text>
  <path class="edge" d="M190 226H230" marker-end="url(#sa1)"/>
  <rect class="w4" x="236" y="204" width="280" height="44" rx="5"/>
  <text x="248" y="222">Host memory</text>
  <text class="t2" x="248" y="239">size-capped, may swap</text>
  <text x="536" y="231">Gone when it stops</text>
  <rect class="w3" x="14" y="260" width="176" height="44" rx="5"/>
  <text class="tm" x="24" y="278">/tools</text>
  <text class="t2" x="24" y="295">image mount</text>
  <path class="edge" d="M190 282H230" marker-end="url(#sa1)"/>
  <rect class="w3" x="236" y="260" width="280" height="44" rx="5"/>
  <text x="248" y="278">Another image</text>
  <text class="t2" x="248" y="295">its layers, read-only</text>
  <text x="536" y="287">Nothing to lose</text>
</svg>
<figcaption>One container, five kinds of storage. Only the first row goes through copy-on-write. The other four are ordinary mounts that bypass the image layers, so they run at the speed of whatever backs them.</figcaption>
</figure>

| Mount type | Backed by | Lifecycle | Typical use | Caveats |
|------------|-----------|-----------|-------------|---------|
| **Volume** | Directory managed by Docker, or a volume driver | Independent of containers; removed only explicitly | Databases, uploads, any persistent state | Host path is an implementation detail; back it up yourself |
| **Bind mount** | Any host path | Tied to the host filesystem | Source code in development, host config files | Host-dependent, inherits host ownership, container can modify host files |
| **tmpfs** | Host memory (may be swapped) | Discarded when the container stops | Scratch space, runtime sockets, PID files, secrets in flight | Consumes RAM; Linux only |
| **Image mount** | Layers of another image, read-only | Lives with the container | Bringing debug tools or shared assets into a container | Requires the containerd image store |
| **Named pipe** | Windows named pipe | Host-defined | Windows containers talking to the Engine API | Windows only |

> **Prefer `--mount` in scripts.** Its options are named, and a bind source that does not exist is an error. The short `-v` form silently creates an empty, root-owned host directory when a path is wrong. Neither form catches a misspelled volume name: both create a new, empty volume.
{: .tip }

### Volumes

Named volumes are the default choice for persistent data. Docker owns their lifecycle, they work the same on every platform (including Docker Desktop, where bind mounts cross a VM boundary and are slower), and they can be backed by drivers for NFS, CIFS, or cloud block storage.

```bash
docker volume create pgdata
docker run -d --name db \
  -e POSTGRES_PASSWORD=example \
  --mount type=volume,source=pgdata,target=/var/lib/postgresql \
  postgres:18

docker volume ls
docker volume inspect pgdata          # driver, mountpoint, labels
docker volume ls -f dangling=true     # volumes attached to no container
docker volume rm pgdata
```

The official image moved its mount point in version 18. Up to 17 the volume goes at `/var/lib/postgresql/data`; from 18 it goes one level up, and data lives in a versioned subdirectory so `pg_upgrade --link` can work within one mount.

Behaviors worth knowing:

- **Pre-population.** When an *empty* volume is mounted over a directory that already contains files in the image, Docker copies those files into the volume first. Add `volume-nocopy` to disable this. Bind mounts never pre-populate; they hide the image's content.
- **Subpaths.** One volume can serve several containers at different subdirectories: `--mount type=volume,src=logs,dst=/var/log/app1,volume-subpath=app1`. The subdirectory must already exist in the volume.
- **Anonymous volumes.** A `VOLUME` instruction in an image, or `-v /data` without a name, creates a volume with a random name. These accumulate and are the usual reason a Docker host fills up; `docker run --rm` removes a container's anonymous volumes with it, and `docker volume prune` removes unused anonymous volumes (add `-a` to include unused named volumes).

In Compose, declare volumes at the top level and reference them by name:

```yaml
services:
  db:
    image: postgres:18
    environment:
      POSTGRES_PASSWORD: example
    volumes:
      - pgdata:/var/lib/postgresql
volumes:
  pgdata: {}
```

`docker compose down` keeps named volumes; `docker compose down -v` deletes them.

### Bind Mounts

A bind mount exposes a host path directly. There is no copy and no indirection, which is what makes it useful for development and risky in production.

```bash
# Live-edit source in a dev container
docker run --rm -it -p 3000:3000 \
  --mount type=bind,source="$(pwd)",target=/app \
  -w /app node:24 npm run dev

# Read-only config file
docker run -d \
  --mount type=bind,source="$(pwd)/nginx.conf",target=/etc/nginx/nginx.conf,readonly \
  nginx:1.30
```

- **Shadowing.** A bind mount hides whatever the image had at the target path. Mounting a project directory over `/app` also hides the image's `/app/node_modules`; a common workaround is an extra anonymous volume at `/app/node_modules`. For Compose development loops, `docker compose watch` (file sync and rebuild on change) avoids bind mounts entirely.
- **Ownership.** Files keep their host UID/GID. If the container runs as UID 1000 and the host files belong to another UID, writes fail. Match the UID with `--user` or `user:`, or adjust ownership on the host. On SELinux hosts, add the `:z` (shared) or `:Z` (private) suffix with `-v` so Docker relabels the content.
- **Blast radius.** Never bind-mount sensitive host paths (`/`, `/etc`, `/var/run/docker.sock`) into untrusted containers. Mount read-only whenever the container only needs to read.

### tmpfs Mounts

A tmpfs mount lives in memory and disappears when the container stops.

```bash
docker run -d --read-only \
  --tmpfs /tmp:rw,size=64m,mode=1777 \
  --tmpfs /run:rw,size=8m \
  my-app:1.4.2
```

Always set `size=`: tmpfs consumes host RAM, counts against the container's memory limit, and an unbounded mount can drive the host into memory pressure. tmpfs pages can be written to swap, so "never touches disk" holds only on hosts without swap or with encrypted swap. The natural pairing is a `--read-only` root filesystem with small tmpfs mounts for the few paths that must be writable.

### Image Mounts

An image mount makes another image's filesystem available read-only at a chosen path, without adding it to the container's own image. It is useful for bringing a tool-rich image into a minimal (distroless) container for debugging, or for sharing read-only assets such as model weights or static files across containers built from different images. Image mounts require the containerd image store, the default on fresh Docker Engine 29 installs.

### Sharing Data Between Containers

Several containers can mount the same volume. Grant the least access that works, and remember that Docker does not coordinate concurrent writers: file locking is the application's job.

```bash
docker volume create shared-logs
docker run -d --name app      --mount type=volume,src=shared-logs,dst=/var/log/app        my-app
docker run -d --name shipper  --mount type=volume,src=shared-logs,dst=/logs,readonly       log-shipper
```

### Backup and Restore

Docker does not back up volumes. The portable approach runs a short-lived helper container that mounts the volume and streams a tarball to the host:

```bash
# Backup (source mounted read-only)
docker run --rm \
  --mount type=volume,src=pgdata,dst=/source,readonly \
  --mount type=bind,src="$(pwd)",dst=/backup \
  alpine:3.25 tar czf /backup/pgdata-$(date +%F).tar.gz -C /source .

# Restore into a fresh volume
docker volume create pgdata-restored
docker run --rm \
  --mount type=volume,src=pgdata-restored,dst=/target \
  --mount type=bind,src="$(pwd)",dst=/backup,readonly \
  alpine:3.25 tar xzf /backup/pgdata-2026-12-22.tar.gz -C /target
```

For production data:

- **Use the application's consistent backup tool for databases.** A `tar` of a live database directory can capture a torn, mid-write state. Prefer `pg_dump`/`pg_basebackup`, `mysqldump`, or `mongodump` (run with `docker exec`), or stop the container during a file-level copy.
- **Restore into a new volume**, verify it, then switch the service over; never extract over live data.
- **Test restores regularly.** An untested backup is a hypothesis.
- **Use storage snapshots where available.** Volume drivers backed by LVM, ZFS, or cloud disks can take block-level snapshots that are faster and crash-consistent, though not portable across backends.

## Docker Security Best Practices

Container isolation depends on a shared kernel, so no single setting makes a container safe. The goal is **defense in depth**: each layer assumes the one before it may fail.

| Layer | Threat it addresses | Key controls |
|-------|---------------------|--------------|
| Image | Known-vulnerable or malicious packages | Minimal or hardened base, pinned digests, scanning, signature verification |
| Build | Credentials leaking into layers or build logs | BuildKit secret and SSH mounts, multi-stage builds, `.dockerignore` |
| Runtime | A compromised process escalating or escaping | Non-root user, capability drop, `no-new-privileges`, seccomp, LSM profiles, read-only rootfs |
| Resources | Denial of service against the host or neighbors | `--memory`, `--cpus`, `--pids-limit`, ulimits, log rotation |
| Network | Lateral movement, accidental exposure | Segmented user-defined networks, loopback-bound ports ([Networking](docker-networking.html)) |
| Host | Daemon or kernel compromise | Updates, rootless mode, socket protection, CIS Docker Benchmark |

### Image Security

A container is only as trustworthy as the layers it is built from.

- **Start from a minimal, maintained base.** Fewer packages means fewer CVEs and fewer tools for an attacker. Options, roughly from largest to smallest: `-slim` Debian variants, Alpine, Wolfi/Chainguard images, Google distroless, and `scratch` for static binaries. [Docker Hardened Images](https://docs.docker.com/dhi/) provide non-root, distroless-style variants of common bases with signed SBOMs, VEX statements, and SLSA Build Level 3 provenance; their core catalog is free under Apache 2.0.
- **Pin versions, and pin digests for production.** `FROM python:3.13-slim@sha256:...` makes builds reproducible; let Dependabot or Renovate propose digest bumps so pins do not go stale.
- **Keep build tooling out of the runtime image.** Compile in a builder stage and copy only the artifact into the final stage; see [Dockerfiles &amp; CI/CD](dockerfiles.html).
- **Never put secrets in layers.** Anyone who can pull an image can unpack every layer, including files deleted in later layers, and `docker history` shows `ARG` and `ENV` values.
- **Scan, sign, and attest.** Vulnerability scanning, signing, SBOMs, and provenance are covered in depth on [Registries &amp; Supply Chain](registry.html#vulnerability-scanning).

### Running Containers Securely

**Run as a non-root user.** Without user namespaces, UID 0 in a container is UID 0 on the host; a kernel or runtime bug that lets a process escape then yields host root. Set the user in the image:

```dockerfile
FROM python:3.13-slim
RUN useradd --system --uid 10001 --no-create-home app
WORKDIR /app
COPY --chown=app:app . .
USER 10001
CMD ["python", "app.py"]
```

Use a numeric `USER` so that orchestrators (for example Kubernetes `runAsNonRoot`) can verify it without resolving `/etc/passwd`. Then tighten the runtime:

```bash
docker run -d --name api \
  --user 10001:10001 \
  --read-only --tmpfs /tmp:size=64m \
  --cap-drop ALL \
  --security-opt no-new-privileges=true \
  --memory 512m --cpus 1 --pids-limit 200 \
  -p 127.0.0.1:8080:8080 \
  my-api:1.4.2
```

| Control | What it does |
|---------|--------------|
| `--user` / `USER` | Runs PID 1 as an unprivileged UID. |
| `--read-only` | Makes the root filesystem immutable; add tmpfs mounts for paths that need writes. |
| `--cap-drop ALL` / `--cap-add` | Removes Linux capabilities; add back only what is needed (for example `CHOWN`, `SETUID` and `SETGID` for an image that starts as root and then switches user). Ports below 1024 need no capability: since Engine 20.10 Docker lets any user in a container bind them, except with `--network host`. |
| `--security-opt no-new-privileges=true` | Prevents gaining privileges through setuid/setgid binaries or file capabilities. |
| seccomp | Filters syscalls. The default profile blocks around 44 of the 300-plus system calls (for example `kexec_load`, `reboot`, `io_uring_setup` and kernel-module loading); supply a tighter custom profile with `--security-opt seccomp=profile.json`. Never use `seccomp=unconfined` in production. |
| AppArmor / SELinux | Mandatory access control. Keep the `docker-default` AppArmor profile or the SELinux `container_t` type enabled. |
| `--memory`, `--cpus`, `--pids-limit` | Contain runaway or malicious resource use; `--pids-limit` stops fork bombs. |

<figure class="fig">
<svg viewBox="0 0 720 372" role="img" aria-label="All 41 Linux capabilities. Fourteen are kept by default in a Docker container; the rest are dropped.">
  <defs><marker id="sa2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="12" y="20">Kept by default (14)</text>
  <rect class="w1" x="12" y="30" width="168" height="23" rx="4"/>
  <text class="tm" x="20" y="46">CHOWN</text>
  <rect class="w1" x="188" y="30" width="168" height="23" rx="4"/>
  <text class="tm" x="196" y="46">DAC_OVERRIDE</text>
  <rect class="w1" x="364" y="30" width="168" height="23" rx="4"/>
  <text class="tm" x="372" y="46">FOWNER</text>
  <rect class="w1" x="540" y="30" width="168" height="23" rx="4"/>
  <text class="tm" x="548" y="46">FSETID</text>
  <rect class="w1" x="12" y="58" width="168" height="23" rx="4"/>
  <text class="tm" x="20" y="74">KILL</text>
  <rect class="w1" x="188" y="58" width="168" height="23" rx="4"/>
  <text class="tm" x="196" y="74">SETGID</text>
  <rect class="w1" x="364" y="58" width="168" height="23" rx="4"/>
  <text class="tm" x="372" y="74">SETUID</text>
  <rect class="w1" x="540" y="58" width="168" height="23" rx="4"/>
  <text class="tm" x="548" y="74">SETPCAP</text>
  <rect class="w1" x="12" y="86" width="168" height="23" rx="4"/>
  <text class="tm" x="20" y="102">NET_BIND_SERVICE</text>
  <rect class="w1" x="188" y="86" width="168" height="23" rx="4"/>
  <text class="tm" x="196" y="102">NET_RAW</text>
  <rect class="w1" x="364" y="86" width="168" height="23" rx="4"/>
  <text class="tm" x="372" y="102">SYS_CHROOT</text>
  <rect class="w1" x="540" y="86" width="168" height="23" rx="4"/>
  <text class="tm" x="548" y="102">MKNOD</text>
  <rect class="w1" x="12" y="114" width="168" height="23" rx="4"/>
  <text class="tm" x="20" y="130">AUDIT_WRITE</text>
  <rect class="w1" x="188" y="114" width="168" height="23" rx="4"/>
  <text class="tm" x="196" y="130">SETFCAP</text>
  <text class="th" x="12" y="168">Dropped by default (27)</text>
  <rect class="box" x="12" y="178" width="168" height="23" rx="4"/>
  <text class="tm" x="20" y="194">DAC_READ_SEARCH</text>
  <rect class="box" x="188" y="178" width="168" height="23" rx="4"/>
  <text class="tm" x="196" y="194">LINUX_IMMUTABLE</text>
  <rect class="box" x="364" y="178" width="168" height="23" rx="4"/>
  <text class="tm" x="372" y="194">NET_BROADCAST</text>
  <rect class="w2" x="540" y="178" width="168" height="23" rx="4"/>
  <text class="tm" x="548" y="194">NET_ADMIN</text>
  <rect class="box" x="12" y="206" width="168" height="23" rx="4"/>
  <text class="tm" x="20" y="222">IPC_LOCK</text>
  <rect class="box" x="188" y="206" width="168" height="23" rx="4"/>
  <text class="tm" x="196" y="222">IPC_OWNER</text>
  <rect class="w2" x="364" y="206" width="168" height="23" rx="4"/>
  <text class="tm" x="372" y="222">SYS_MODULE</text>
  <rect class="box" x="540" y="206" width="168" height="23" rx="4"/>
  <text class="tm" x="548" y="222">SYS_RAWIO</text>
  <rect class="w2" x="12" y="234" width="168" height="23" rx="4"/>
  <text class="tm" x="20" y="250">SYS_PTRACE</text>
  <rect class="box" x="188" y="234" width="168" height="23" rx="4"/>
  <text class="tm" x="196" y="250">SYS_PACCT</text>
  <rect class="w2" x="364" y="234" width="168" height="23" rx="4"/>
  <text class="tm" x="372" y="250">SYS_ADMIN</text>
  <rect class="box" x="540" y="234" width="168" height="23" rx="4"/>
  <text class="tm" x="548" y="250">SYS_BOOT</text>
  <rect class="box" x="12" y="262" width="168" height="23" rx="4"/>
  <text class="tm" x="20" y="278">SYS_NICE</text>
  <rect class="box" x="188" y="262" width="168" height="23" rx="4"/>
  <text class="tm" x="196" y="278">SYS_RESOURCE</text>
  <rect class="box" x="364" y="262" width="168" height="23" rx="4"/>
  <text class="tm" x="372" y="278">SYS_TIME</text>
  <rect class="box" x="540" y="262" width="168" height="23" rx="4"/>
  <text class="tm" x="548" y="278">SYS_TTY_CONFIG</text>
  <rect class="box" x="12" y="290" width="168" height="23" rx="4"/>
  <text class="tm" x="20" y="306">LEASE</text>
  <rect class="box" x="188" y="290" width="168" height="23" rx="4"/>
  <text class="tm" x="196" y="306">AUDIT_CONTROL</text>
  <rect class="box" x="364" y="290" width="168" height="23" rx="4"/>
  <text class="tm" x="372" y="306">MAC_OVERRIDE</text>
  <rect class="box" x="540" y="290" width="168" height="23" rx="4"/>
  <text class="tm" x="548" y="306">MAC_ADMIN</text>
  <rect class="box" x="12" y="318" width="168" height="23" rx="4"/>
  <text class="tm" x="20" y="334">SYSLOG</text>
  <rect class="box" x="188" y="318" width="168" height="23" rx="4"/>
  <text class="tm" x="196" y="334">WAKE_ALARM</text>
  <rect class="box" x="364" y="318" width="168" height="23" rx="4"/>
  <text class="tm" x="372" y="334">BLOCK_SUSPEND</text>
  <rect class="box" x="540" y="318" width="168" height="23" rx="4"/>
  <text class="tm" x="548" y="334">AUDIT_READ</text>
  <rect class="box" x="12" y="346" width="168" height="23" rx="4"/>
  <text class="tm" x="20" y="362">PERFMON</text>
  <rect class="box" x="188" y="346" width="168" height="23" rx="4"/>
  <text class="tm" x="196" y="362">BPF</text>
  <rect class="box" x="364" y="346" width="168" height="23" rx="4"/>
  <text class="tm" x="372" y="362">CHECKPOINT_RESTORE</text>
  <text class="t2" x="182" y="168">orange: grants most often misused to escape or to reconfigure the host</text>
</svg>
<figcaption>Root in a default container holds 14 of the 41 capabilities in Linux 6.x (decoded from <code>CapEff: 00000000a80425fb</code> in <code>/proc/self/status</code>). A typical web service needs none of them, which is why <code>--cap-drop ALL</code> is the right starting point. <code>--privileged</code> grants all 41.</figcaption>
</figure>

**Avoid `--privileged`.** It disables seccomp, AppArmor/SELinux confinement, and the capability drop, and exposes all host devices; a privileged container is effectively root on the host. If a workload needs one device or one capability, grant exactly that (`--device`, `--cap-add`).

**Treat `docker.sock` as root.** Mounting `/var/run/docker.sock` into a container (common for CI agents, reverse proxies, and dashboards) lets that container start a privileged container and take over the host. If unavoidable, put a filtering socket proxy in front of it that allows only the API calls needed.

### Host Hardening

- **Rootless mode.** [Rootless Docker](https://docs.docker.com/engine/security/rootless/) runs the daemon and containers as an ordinary user, so a full daemon compromise yields only that user's privileges. Trade-offs include restricted networking performance, no binding to ports below 1024 without extra configuration, and limited cgroup support on older setups.
- **User-namespace remapping.** With `userns-remap` in `daemon.json`, container UID 0 maps to an unprivileged range on the host while the daemon still runs as root. It rules out `--network host`, `--pid host` and (without `--userns=host`) `--privileged`, and it is not available with the containerd image store, so image mounts and local attestations are lost.
- **Keep the kernel, runc, and Engine patched.** Container escapes are usually kernel or runtime vulnerabilities, such as CVE-2019-5736, CVE-2024-21626 and the November 2025 mount races in runc. Updates are the only fix. Engine ships security fixes several times a year, so follow the [release notes](https://docs.docker.com/engine/release-notes/29/).
- **cgroup v2.** cgroup v1 is deprecated as of Engine 29; cgroup v2 provides better resource accounting and is required by newer features.
- **Audit.** The CIS Docker Benchmark, and the `docker-bench-security` script that implements it, check daemon, host, and container configuration against published recommendations.

### Secrets Management

The rule is *mount, do not bake*: deliver secrets as files at build time or run time so they never enter an image layer, the image config, or `docker inspect` output.

| Stage | Mechanism | Notes |
|-------|-----------|-------|
| Build | BuildKit secret mounts (`RUN --mount=type=secret`) | Available only to the `RUN` step that mounts it; never written to a layer or the cache key. |
| Build | BuildKit SSH mounts (`RUN --mount=type=ssh`) | Forwards the host SSH agent for cloning private repositories. |
| Run (Compose) | Compose `secrets:` | Mounted read-only at `/run/secrets/<name>` from a file or environment variable. |
| Run (Swarm) | Docker secrets | Encrypted in the Raft store, delivered to tasks as tmpfs files. |
| Run (production) | External secret manager | Vault, AWS Secrets Manager, GCP Secret Manager, Azure Key Vault, fetched at startup or injected by the orchestrator. |
| Development | `--env-file .env` | Convenient; keep `.env` out of version control and out of the build context. |

Build-time secret, using the current Dockerfile syntax:

```dockerfile
# syntax=docker/dockerfile:1
FROM python:3.13-slim
RUN --mount=type=secret,id=pip_token,env=PIP_TOKEN \
    pip install --index-url "https://__token__:${PIP_TOKEN}@pypi.example.com/simple" private-pkg
```

```bash
docker build --secret id=pip_token,env=PIP_TOKEN -t my-app .   # from the shell's environment
```

Runtime secrets with Compose:

```yaml
services:
  db:
    image: postgres:18
    environment:
      POSTGRES_PASSWORD_FILE: /run/secrets/db_password
    secrets:
      - db_password
secrets:
  db_password:
    file: ./secrets/db_password.txt
```

Prefer file-mounted secrets over environment variables even at run time: environment variables appear in `docker inspect`, are inherited by every child process, are readable through `/proc/<pid>/environ`, and frequently end up in logs and crash reports. Many official images support a `*_FILE` variant of their password variables for this reason.

## Troubleshooting Common Docker Issues

Most storage and security problems surface as permission errors, a full disk, or a container that exits immediately.

### Debugging Containers

**Container exits immediately:**

```bash
docker ps -a --filter name=api                      # status and exit code
docker logs api                                     # the process's own error output
docker inspect api --format '{% raw %}{{.State.ExitCode}} {{.State.OOMKilled}} {{.State.Error}}{% endraw %}'
docker run --rm -it --entrypoint sh my-api:1.4.2    # explore the image by hand
```

Exit code 137 with `OOMKilled=true` means the memory limit was hit; 126 or 127 usually means the entrypoint is not executable or does not exist in the image.

**Permission and mount problems:**

```bash
docker inspect api --format '{% raw %}{{json .Mounts}}{% endraw %}'
docker exec api id                  # UID/GID the process runs as
docker exec api ls -ln /data        # numeric ownership of the mounted files
```

Most "permission denied" errors on mounts are UID mismatches between the container user and the files. On SELinux hosts, an unlabeled bind mount produces the same symptom; add `:z` or `:Z`.

**Disk usage:**

```bash
docker system df -v                 # images, containers, volumes, build cache
```

### Common Error Solutions

| Error | Likely cause | Fix |
|-------|--------------|-----|
| `Cannot connect to the Docker daemon` | Daemon not running, or wrong context | `sudo systemctl start docker`; check `docker context ls` and `DOCKER_HOST` |
| `permission denied ... docker.sock` | User lacks socket access | Use `sudo`, rootless Docker, or add the user to the `docker` group (root-equivalent; log out and back in) |
| `no space left on device` | Images, build cache, logs, or volumes | `docker system df`, then `docker builder prune`, `docker image prune -a`; rotate logs |
| `permission denied` on a mount | UID mismatch or SELinux label | Align `--user` with file ownership; `:z`/`:Z` on SELinux |
| `Read-only file system` | Container started with `--read-only` | Add a sized `--tmpfs` for the path that needs writes |
| `exec format error` | Image built for another CPU architecture | Pull or build the right platform (`--platform linux/arm64`) |

**Reclaiming space safely:**

```bash
docker system prune                 # stopped containers, unused networks, dangling images, build cache
docker volume prune                 # unused anonymous volumes only
docker system prune -a --volumes    # all of the above, every unused image, and anonymous volumes
docker volume prune -a              # every unused volume, named ones included: destructive
```

Since Engine 23, both `docker system prune --volumes` and `docker volume prune` leave named volumes alone. Only `docker volume prune -a` removes them, and "unused" there means no container refers to the volume, so a database whose container was removed for an upgrade qualifies.

For telling "running" from "working", see [health checks](advanced.html#health-checks-gate-the-rollout).

## See also

- [Fundamentals](fundamentals.html): images, layers and the engine architecture
- [Registries &amp; Supply Chain](registry.html): scanning, signing, SBOMs and provenance
- [Container Runtimes](../container-runtimes.html): gVisor and Kata, when a shared kernel is not enough
- [Cloud and Container Security](../cybersecurity/cloud-and-container-security.html): the wider threat model
- [Filesystems &amp; Storage](../../linux/filesystems-and-storage.html): what sits under a volume
