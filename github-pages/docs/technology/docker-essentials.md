---
layout: docs
title: "Docker: Command Essentials"
permalink: /docs/technology/docker-essentials.html
description: "Everyday Docker and Compose commands, organized by task: containers, images, networks, volumes, debugging and cleanup."
---

A working reference for the Docker commands used day to day, grouped by what you are trying to do. For the ideas behind them, start with [Fundamentals](docker/fundamentals.html). Commands are for Docker Engine 29 and Compose v5, current as of December 2026.

## Core concepts

<figure class="fig fig--wide">
<svg viewBox="0 0 780 348" role="img" aria-label="Map of Docker commands. build turns a Dockerfile into an image; push and pull move images to and from a registry; run turns an image into a running container; stop and start move it between running and exited; rm deletes it. Volumes and networks attach at run time.">
<defs><marker id="cm-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="box" x="10" y="140" width="120" height="60" rx="6"/>
  <text class="th" x="70" y="167" text-anchor="middle">Dockerfile</text>
  <text class="t2" x="70" y="185" text-anchor="middle">+ context</text>
  <rect class="w1" x="250" y="140" width="130" height="60" rx="6"/>
  <text class="th" x="315" y="167" text-anchor="middle">Image</text>
  <text class="t2" x="315" y="185" text-anchor="middle">read-only layers</text>
  <rect class="hot" x="510" y="140" width="150" height="60" rx="6"/>
  <text class="th" x="585" y="167" text-anchor="middle">Container</text>
  <text class="t2" x="585" y="185" text-anchor="middle">running process</text>
  <rect class="box" x="250" y="12" width="130" height="52" rx="6"/>
  <text class="th" x="315" y="35" text-anchor="middle">Registry</text>
  <text class="t2" x="315" y="53" text-anchor="middle">Docker Hub, GHCR</text>
  <rect class="box" x="510" y="290" width="150" height="48" rx="6"/>
  <text class="th" x="585" y="319" text-anchor="middle">Container, exited</text>
  <rect class="w3" x="510" y="12" width="150" height="52" rx="6"/>
  <text class="th" x="585" y="43" text-anchor="middle">Volume, network</text>
  <path class="edge" d="M130 170H246" marker-end="url(#cm-a)"/>
  <text class="tm" x="188" y="160" text-anchor="middle">build -t</text>
  <path class="edge" d="M298 140V68" marker-end="url(#cm-a)"/>
  <text class="tm" x="290" y="106" text-anchor="end">push</text>
  <path class="edge" d="M332 64V136" marker-end="url(#cm-a)"/>
  <text class="tm" x="340" y="106">pull</text>
  <path class="edge" d="M380 170H506" marker-end="url(#cm-a)"/>
  <text class="tm" x="443" y="160" text-anchor="middle">run</text>
  <path class="edge" d="M585 136V68" marker-end="url(#cm-a)"/>
  <text class="tm" x="594" y="106">-v, --network</text>
  <path class="edge" d="M550 200V286" marker-end="url(#cm-a)"/>
  <text class="tm" x="542" y="240" text-anchor="end">stop</text>
  <text class="t2" x="542" y="258" text-anchor="end">or it exits</text>
  <path class="edge" d="M620 290V204" marker-end="url(#cm-a)"/>
  <text class="tm" x="628" y="248">start</text>
  <text class="tm" x="668" y="166">exec  logs  cp</text>
  <text class="tm" x="668" y="184">stats  inspect</text>
  <text class="tm" x="668" y="318">rm</text>
  <text class="tm" x="315" y="222" text-anchor="middle">history</text>
  <text class="tm" x="315" y="240" text-anchor="middle">tag  rmi</text>
</svg>
<figcaption>Most commands are an arrow between two objects or a question asked of one. <code>docker run</code> does up to three things: pull if the image is missing, create the container, start it.</figcaption>
</figure>

| Object | What it is | Lifetime |
|--------|------------|----------|
| **Image** | Read-only filesystem layers plus settings, referenced by `name:tag` or digest | Until deleted; shared between containers |
| **Container** | A process started from an image, with a thin writable layer | The writable layer is lost on `docker rm` |
| **Volume** | Storage managed by Docker, mounted into containers | Independent of any container |
| **Network** | A virtual network containers attach to | Independent of any container |

Treat containers as disposable and keep state in volumes or external services.

### Command forms

Docker groups commands by object (`docker container ...`, `docker image ...`). The older top-level shortcuts remain supported and are what most people type; both forms appear below.

| Shortcut | Full form |
|----------|-----------|
| `docker ps` | `docker container ls` |
| `docker run` / `exec` / `logs` / `rm` | `docker container run` / `exec` / `logs` / `rm` |
| `docker images` | `docker image ls` |
| `docker rmi` | `docker image rm` |
| `docker build` | `docker buildx build` (BuildKit) |

## Containers

### Running a container

```bash
docker run <image>                          # run in the foreground
docker run -d --name web -p 8080:80 nginx   # detached, named, port published
docker run --rm -it ubuntu:24.04 bash       # interactive shell, deleted on exit
docker run --rm -e LOG_LEVEL=debug --env-file .env <image>
docker run -d --restart unless-stopped <image>
```

| Flag | Effect | Typical use |
|------|--------|-------------|
| `-d` | Run detached in the background | Long-running services |
| `-it` | Keep STDIN open and allocate a TTY | Shells and REPLs |
| `--rm` | Remove the container when it exits | One-off and test containers |
| `--name <name>` | Assign a stable name | Referring to it without the ID |
| `-p host:container` | Publish a container port on the host | Exposing a web server; `-p 127.0.0.1:8080:80` binds to localhost only |
| `-v src:dst` / `--mount` | Mount a volume or host directory | Persistent data, live-reloading source |
| `-e KEY=value`, `--env-file` | Set environment variables | Configuration |
| `--network <net>` | Attach to a network | Letting containers reach each other by name |
| `--restart <policy>` | `no`, `on-failure[:N]`, `always`, `unless-stopped` | Services that should survive crashes and reboots |
| `-u uid:gid` | Run as a specific user | Avoiding root; matching host file ownership |
| `--memory 512m`, `--cpus 1.5` | Resource limits (cgroups) | Preventing one container from starving the host |
| `--init` | Run a minimal init as PID 1 | Reaping zombie processes, prompt stops |
| `--read-only` | Make the root filesystem read-only | Hardening |
| `--platform linux/amd64` | Choose an image architecture | Running amd64 images on arm64 hosts (emulated) |

Arguments after the image name replace the image's default `CMD`; use `--entrypoint` to replace the `ENTRYPOINT`.

### Lifecycle

```bash
docker ps                     # running containers
docker ps -a                  # all containers, including exited
docker stop <container>       # SIGTERM, then SIGKILL after 10 s (-t to change)
docker start <container>
docker restart <container>
docker kill <container>       # SIGKILL immediately (or -s <signal>)
docker rm <container>         # remove an exited container
docker rm -f <container>      # SIGKILL, then remove
docker container prune        # remove all exited containers
```

If every `docker stop` takes the full ten seconds, the application is not receiving or not handling `SIGTERM`. The usual cause is a shell-form `CMD`; see [stopping, signals and PID 1](docker/fundamentals.html#stopping-signals-and-pid-1).

### Working inside a container

```bash
docker exec -it <container> sh              # shell in a running container (bash if installed)
docker exec <container> env                 # run a single command
docker exec -u root -it <container> sh      # as a different user

docker logs <container>                     # stdout/stderr so far
docker logs -f --tail 100 <container>       # follow, starting from the last 100 lines
docker logs --since 10m -t <container>      # last 10 minutes, with timestamps

docker cp <container>:/etc/nginx/nginx.conf ./nginx.conf   # container to host
docker cp ./site <container>:/usr/share/nginx/html        # host to container
```

## Images

### Building

```bash
docker build -t myapp:1.4 .                         # build from ./Dockerfile
docker build -t myapp:dev -f docker/Dockerfile.dev .
docker build --target test -t myapp:test .          # stop at a named multi-stage stage
docker build --build-arg VERSION=1.4 -t myapp:1.4 .
docker build --secret id=npmrc,src=$HOME/.npmrc .   # secret available only during the build
docker build --no-cache -t myapp:1.4 .              # ignore the layer cache
docker build --pull -t myapp:1.4 .                  # re-pull base images first

# Multi-platform image, pushed directly to a registry
docker buildx build --platform linux/amd64,linux/arm64 -t ghcr.io/me/myapp:1.4 --push .
```

The final `.` is the **build context**: the directory sent to the builder. Keep it small with a `.dockerignore` (exclude `.git`, `node_modules`, build output and secrets); it speeds builds and prevents files from leaking into images. Build secrets passed with `--secret` are mounted with `RUN --mount=type=secret,id=npmrc` and never stored in a layer, unlike `ARG` or `ENV`.

`docker init` (included with Docker Desktop) generates a starter `Dockerfile`, `.dockerignore` and `compose.yaml` for common languages. See [Dockerfiles](docker/dockerfiles.html) for writing your own.

### Pulling, tagging and publishing

```bash
docker pull postgres:19                      # tag
docker pull nginx@sha256:<digest>            # exact, immutable content
docker images                                # list local images
docker tag myapp:1.4 ghcr.io/me/myapp:1.4    # add a registry-qualified name
docker login ghcr.io
docker push ghcr.io/me/myapp:1.4
docker rmi myapp:1.4                         # remove a tag (and the image if unreferenced)
```

A tag such as `postgres:19` is a mutable pointer that the publisher can move; a digest (`@sha256:...`) always refers to the same bytes. Pin digests, or at least specific version tags, in production and CI; avoid `latest`.

### Inspecting

```bash
docker image inspect <image>                 # full metadata as JSON
docker history <image>                       # layers and the instruction that created each
docker image ls --digests                    # show content digests
docker scout cves <image>                    # vulnerability scan (Docker Scout)
```

## Compose

**Compose** runs multi-container applications described in a YAML file (`compose.yaml` by convention; `docker-compose.yml` is still recognised). It is a CLI plugin, invoked as `docker compose`; the hyphenated `docker-compose` v1 reached end of life in 2023. Omit the top-level `version:` key, which is obsolete and only produces a warning.

```yaml
# compose.yaml
services:
  web:
    build: .
    ports:
      - "8080:8000"
    environment:
      DATABASE_URL: postgres://postgres:dev@db:5432/postgres
    depends_on:
      db:
        condition: service_healthy     # wait for the healthcheck, not just container start
    develop:
      watch:                           # used by `docker compose watch`
        - action: sync
          path: ./src
          target: /app/src
        - action: rebuild
          path: requirements.txt

  db:
    image: postgres:19
    environment:
      POSTGRES_PASSWORD: dev
    volumes:
      - pgdata:/var/lib/postgresql     # path for PostgreSQL 18 and later
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U postgres"]
      interval: 5s
      retries: 10

volumes:
  pgdata:
```

Compose creates a network for the project, and each service is reachable from the others by its service name (`db` above).

```bash
docker compose up -d                 # create and start everything in the background
docker compose up -d --build --wait  # rebuild images, wait until services are healthy
docker compose watch                 # sync or rebuild on file changes (develop.watch)
docker compose ps                    # service status
docker compose logs -f web           # follow one service's logs
docker compose exec db psql -U postgres
docker compose run --rm web pytest   # one-off command in a new container
docker compose up -d --scale web=3   # run several replicas (drop fixed host ports first)
docker compose config                # print the fully resolved configuration
docker compose down                  # stop and remove containers and networks
docker compose down -v               # also remove named volumes (destroys data)
```

Use `compose.override.yaml` (merged automatically) or `-f` with several files to layer development settings over a base file, and `profiles:` to keep optional services (debug tools, seed jobs) out of the default `up`.

## Networking

```bash
docker network ls
docker network create appnet
docker run -d --name api --network appnet myapi
docker run --rm --network appnet curlimages/curl http://api:8000/health
docker network connect appnet <container>
docker network disconnect appnet <container>
docker network inspect appnet
docker network rm appnet
```

| Driver | Behaviour | Use for |
|--------|-----------|---------|
| `bridge` (default) | Private network on one host, NAT to the outside | Most single-host setups |
| `host` | Shares the host's network stack; no isolation, no port mapping | Maximum network performance on Linux |
| `none` | Loopback only | Fully isolated jobs |
| `overlay` | Spans multiple Docker hosts (Swarm) | Multi-host services |
| `macvlan` / `ipvlan` | Container gets an address on the physical LAN | Appliances that must look like LAN devices |

Containers on a **user-defined** bridge network can resolve each other by container name through Docker's embedded DNS; containers on the default `bridge` network cannot. Create a network (or let Compose create one) whenever containers need to talk. See [Docker Networking](docker/docker-networking.html#default-bridge-vs-user-defined-bridge).

## Storage

```bash
docker volume create pgdata
docker volume ls
docker volume inspect pgdata
docker volume rm pgdata
docker volume prune              # unused anonymous volumes
docker volume prune -a           # unused named volumes too (destroys data)

# Named volume (Docker-managed) vs bind mount (host path)
docker run -e POSTGRES_PASSWORD=dev -v pgdata:/var/lib/postgresql postgres:19
docker run -v "$PWD":/app -w /app node:26 npm test
docker run --mount type=bind,src="$PWD",dst=/app,readonly node:26 ls /app
docker run --mount type=tmpfs,dst=/tmp <image>
```

| Type | Data lives | Best for |
|------|------------|----------|
| **Named volume** | Docker's storage area (`/var/lib/docker/volumes` on Linux) | Databases and any persistent service data |
| **Bind mount** | An existing host path | Source code during development, config files |
| **tmpfs** | Host memory only | Scratch space and secrets that must not touch disk |

`-v` creates a missing host directory silently; `--mount` fails instead, which catches typos. Back up a volume by mounting it into a throwaway container: `docker run --rm -v pgdata:/data -v "$PWD":/backup alpine tar czf /backup/pgdata.tgz -C /data .` (stop the database first, or use its own dump tool). See [Docker Storage & Security](docker/storage-security.html).

## Debugging

```bash
docker stats                            # live CPU, memory, network, I/O per container
docker top <container>                  # processes inside the container
docker inspect <container>              # full configuration and state as JSON
docker port <container>                 # published port mappings
docker diff <container>                 # files changed in the writable layer
docker events --since 30m               # daemon events: starts, dies, OOM kills
```

{% raw %}
```bash
# Extract single fields with Go templates
docker inspect -f '{{.State.Status}} {{.State.ExitCode}} {{.State.OOMKilled}}' <container>
docker inspect -f '{{json .NetworkSettings.Networks}}' <container>
docker ps --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}'
```
{% endraw %}

| Symptom | First checks |
|---------|--------------|
| Container exits immediately | `docker logs <c>`; `docker ps -a` for the exit code. The container lives only as long as its main process stays in the foreground |
| Exit code 137 | Killed by `SIGKILL`. If `docker inspect` shows `OOMKilled: true`, raise `--memory` or fix the leak; if not, a `docker stop` timed out |
| Exit code 125, 126, 127 | `docker run` failed; command not executable; command not found |
| Port reachable that should not be | Published ports bypass `ufw`: bind to `127.0.0.1`, or see [firewall integration](docker/docker-networking.html#firewall-integration) |
| Port not reachable | `docker port <c>`; confirm the app listens on `0.0.0.0`, not `127.0.0.1`, inside the container |
| Containers cannot reach each other | Same user-defined network? Use the container or service name, not `localhost` |
| Permission denied on a bind mount | UID mismatch between container user and host files; run with `-u "$(id -u):$(id -g)"` |
| Image has no shell (distroless, scratch) | Attach a tools container to its namespaces: `docker run --rm -it --network container:<c> --pid container:<c> nicolaka/netshoot` |

## Disk cleanup

Images, stopped containers and build cache accumulate quickly. `docker system df` shows where the space went.

| Command | Removes |
|---------|---------|
| `docker container prune` | Stopped containers |
| `docker image prune` | Dangling images (untagged layers left behind by rebuilds) |
| `docker image prune -a` | Every image not used by a container |
| `docker volume prune` | Unused anonymous volumes (add `-a` for named volumes) |
| `docker builder prune` | BuildKit build cache |
| `docker system prune` | Stopped containers, unused networks, dangling images and build cache |
| `docker system prune -a --volumes` | All of the above plus every unused image and unused anonymous volumes |

```bash
docker system df -v                          # detailed usage
docker container prune --filter "until=24h"  # only stopped containers created over a day ago
docker image prune -a --filter "until=168h"  # unused images older than a week
```

Volume pruning deletes data permanently. Check `docker volume ls` before adding `--volumes` or `-a`.

## Common recipes

```bash
# Throwaway shells and runtimes
docker run --rm -it alpine sh
docker run --rm -it -v "$PWD":/work -w /work python:3.15 python
docker run --rm -v "$PWD":/app -w /app node:26 npm run build

# Local PostgreSQL for development
docker run -d --name pg -e POSTGRES_PASSWORD=dev \
  -p 127.0.0.1:5432:5432 -v pgdata:/var/lib/postgresql postgres:19

# Network checks from inside the Docker network
docker run --rm --network appnet nicolaka/netshoot dig api
docker run --rm curlimages/curl -sI https://example.com

# Which image and command is a container running?
docker inspect -f '{% raw %}{{.Config.Image}} {{.Config.Cmd}}{% endraw %}' <container>
```

## See also

- [Docker: Fundamentals](docker/fundamentals.html): images, layers, namespaces, signals, and [what changed in recent releases](docker/fundamentals.html#docker-engine-in-2026)
- [Dockerfiles &amp; CI/CD](docker/dockerfiles.html): caching, multi-stage builds and secrets
- [Networking](docker/docker-networking.html): published ports, name lookup and firewalls
- [Storage &amp; Security](docker/storage-security.html): volumes, backups and hardening
- [Docker CLI reference](https://docs.docker.com/reference/cli/docker/) and [Compose file reference](https://docs.docker.com/reference/compose-file/) (Docker documentation)
