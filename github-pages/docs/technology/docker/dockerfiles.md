---
layout: docs
title: "Docker: Dockerfiles & CI/CD"
description: "Writing images that rebuild in seconds, ship without build tools or secrets, and stop cleanly, and building them in CI."
permalink: /docs/technology/docker/dockerfiles.html
---

A Dockerfile is judged on four things: how long a rebuild takes after a one-line change, how much the final image carries that production does not need, whether anything secret leaks into it, and whether the process stops cleanly. Most of the advice on this page serves one of the four. Runtime behaviour is covered in [Fundamentals](fundamentals.html); publishing and signing in [Registries &amp; Supply Chain](registry.html).

## A Minimal Dockerfile

```dockerfile
# syntax=docker/dockerfile:1
FROM python:3.14-slim
WORKDIR /app

# Dependency list first: the install below is reused until this file changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Source last: editing it invalidates only this step and what follows
COPY . .

USER 10001
EXPOSE 5000
CMD ["python", "app.py"]
```

```bash
docker build -t my-app:dev .
docker run --rm -p 127.0.0.1:8080:5000 my-app:dev   # host port 8080 -> container port 5000
```

The final `.` is the [build context](#the-build-context-and-dockerignore), the directory `COPY` can read from. The first line selects the Dockerfile *frontend*, which BuildKit downloads at build time. `docker/dockerfile:1` means the latest stable 1.x (1.29 as of December 2026), so new syntax works without upgrading the Engine. Put it at the top of every Dockerfile.

## How a Build Works

`docker build` runs on **BuildKit**. The client offers the build context to a builder, which parses the Dockerfile into a dependency graph, runs independent branches in parallel, skips stages the requested target does not need, and exports the result.

```mermaid
flowchart LR
    DF["Dockerfile"] --> FE["Frontend<br/>(parses)"]
    FE --> LLB["Dependency graph<br/>of steps"]
    CTX["Build context<br/>(minus .dockerignore)"] --> EXEC
    LLB --> EXEC["Execute in parallel,<br/>reuse cached steps"]
    EXEC --> LOCAL["Local image store"]
    EXEC --> REG[("Registry<br/>--push")]
    EXEC --> FILES["Files<br/>--output"]
```

### Layers and the build cache

A step is reused when its parent step was reused and its own inputs are unchanged. The inputs depend on the instruction:

- **`RUN`**: the command text and any build arguments in scope. BuildKit does not know that the internet changed, so `RUN apt-get update` stays cached for as long as its text and parents do.
- **`COPY` and `ADD`**: a checksum of the files' contents, names and permissions. Modification times are ignored, so a fresh `git clone` still hits the cache; `chmod` does not.

Once one step misses, **every later step in that stage runs again**. The order of instructions therefore decides how long the common rebuild takes.

{% include lab.html id="layer-cache" title="Which layers rebuild?" caption="COPY . . is selected and sits above the dependency install, so every source edit pays for pip again. Move it down one step. Then change requirements.txt instead, and switch on the cache mount. Click a step to select it. Times are illustrative; the previous build is assumed to have used the same order." %}

Order steps from least to most frequently changed: base image, system packages, dependency list and install, then source. A build on this pattern with a FastAPI, pandas and scikit-learn image spent 69 s in `pip install`; after an edit to `app.py`, that step was `CACHED`.

Two consequences are easy to miss. A step with a side effect outside the image, such as a deploy or a database migration, may silently not run because it is cached. And `apt-get update` in its own `RUN` leaves a stale package index behind a later `apt-get install`; keep both in one instruction.

## Instruction Reference

| Instruction | Effect | Notes |
|-------------|--------|-------|
| `FROM image [AS name]` | Starts a stage from a base image | Pin a tag, or a digest (`@sha256:...`) for reproducibility |
| `RUN cmd` | Executes a command and commits the result as a layer | Supports `--mount`, `--network`, heredocs |
| `COPY src dest` | Copies files from the context or another stage | `--from`, `--chown`, `--chmod`, `--link`, `--exclude`, `--parents` |
| `ADD src dest` | `COPY` plus remote URLs, Git repositories and automatic extraction of local tarballs | See [COPY vs. ADD](#copy-vs-add) |
| `WORKDIR path` | Sets the working directory, creating it if missing | Prefer it over `RUN cd ...` |
| `ENV key=value` | Sets a variable in the build *and* the final image | Persists into running containers |
| `ARG name[=default]` | Declares a build-time variable (`--build-arg`) | Visible in build history; never use it for secrets |
| `USER user[:group]` | Sets the user for later `RUN` steps and the container | Numeric UIDs let Kubernetes `runAsNonRoot` verify it |
| `EXPOSE port[/proto]` | Documents a listening port | Does *not* publish it; see [Port Publishing](docker-networking.html#port-publishing) |
| `CMD [...]` | Default command, or default arguments to `ENTRYPOINT` | Replaced by arguments to `docker run` |
| `ENTRYPOINT [...]` | Fixed executable for the container | Replaced only by `--entrypoint` |
| `HEALTHCHECK CMD ...` | Command the Engine runs to judge health | Used by Compose `service_healthy` and Swarm; ignored by Kubernetes |
| `LABEL key=value` | Adds metadata | Use the `org.opencontainers.image.*` keys |
| `STOPSIGNAL sig` | Signal sent by `docker stop` | Default `SIGTERM` |
| `SHELL [...]` | Shell used by shell-form instructions | Mostly for Windows, or `bash -o pipefail` |

### Shell form vs. exec form

`RUN`, `CMD` and `ENTRYPOINT` accept two syntaxes:

| | Exec form `["prog", "arg"]` | Shell form `prog arg` |
|---|---|---|
| Runs as | `prog` directly | `/bin/sh -c "prog arg"` |
| Expands `$HOME` | No | Yes |
| Needs a shell in the image | No, so it works on distroless and `scratch` | Yes |
| `SIGTERM` from `docker stop` | Reaches the program | Usually stops at the shell |

Use exec form for `CMD` and `ENTRYPOINT`. The program must still handle `SIGTERM` itself, because the kernel ignores unhandled signals to PID 1. [Stopping, signals and PID 1](fundamentals.html#stopping-signals-and-pid-1) shows what happens in each combination, including why `--init` does not fix a shell-form command.

### CMD and ENTRYPOINT together

`ENTRYPOINT` fixes *what* runs; `CMD` supplies default *arguments*:

```dockerfile
ENTRYPOINT ["python", "-m", "myapp"]
CMD ["--port", "8080"]
```

| Invocation | Process started |
|------------|-----------------|
| `docker run img` | `python -m myapp --port 8080` |
| `docker run img --port 9000` | `python -m myapp --port 9000` |
| `docker run --entrypoint sh img` | `sh` |

A common pattern is an `ENTRYPOINT` script that does some setup and ends with `exec "$@"`. The `exec` replaces the script with the `CMD`, so the application becomes PID 1 and receives signals.

### COPY vs. ADD

Prefer `COPY`. `ADD` silently extracts local tar archives, so its behaviour depends on the input. It is the better choice for a remote file, because `ADD --checksum=sha256:...` verifies the download, and for a Git repository at a fixed tag (`ADD https://github.com/org/repo.git#v1.2.0 /src`).

### ARG and ENV

`ARG` values exist only during the build; `ENV` values persist into the container. An `ARG` before the first `FROM` is visible only to `FROM` lines, and must be declared again inside a stage:

```dockerfile
ARG PYTHON_VERSION=3.14
FROM python:${PYTHON_VERSION}-slim
ARG APP_VERSION
LABEL org.opencontainers.image.version=$APP_VERSION
```

## Multi-Stage Builds

Compiling a program needs a compiler; running it does not. A Dockerfile with several `FROM` lines builds in one stage and copies only the result into another.

<figure class="fig fig--wide">
<svg viewBox="0 0 760 250" role="img" aria-label="Image sizes to scale. A single-stage Go image is 1083 megabytes in six layers. The same program in a distroless final stage is 11.6 megabytes and in scratch 5.9 megabytes.">
  <text class="th" x="60" y="26">Single stage on golang:1.27: 1,083 MB unpacked, 342 MB to pull</text>
  <rect class="w4" x="60" y="38" width="79.7637" height="46" rx="2"/>
  <text x="99.8818" y="58" text-anchor="middle">Debian</text>
  <text class="t2" x="99.8818" y="76" text-anchor="middle">135 MB</text>
  <rect class="w3" x="139.764" y="38" width="38.2866" height="46" rx="2"/>
  <rect class="w3" x="178.05" y="38" width="119.941" height="46" rx="2"/>
  <text x="238.021" y="58" text-anchor="middle">apt packages</text>
  <text class="t2" x="238.021" y="76" text-anchor="middle">203 MB</text>
  <rect class="w3" x="297.991" y="38" width="169.572" height="46" rx="2"/>
  <text x="382.777" y="58" text-anchor="middle">gcc, headers</text>
  <text class="t2" x="382.777" y="76" text-anchor="middle">287 MB</text>
  <rect class="w2" x="467.563" y="38" width="174.889" height="46" rx="2"/>
  <text x="555.007" y="58" text-anchor="middle">Go toolchain</text>
  <text class="t2" x="555.007" y="76" text-anchor="middle">296 MB</text>
  <rect class="w1" x="642.452" y="38" width="57.6662" height="46" rx="2"/>
  <text x="671.285" y="58" text-anchor="middle">build</text>
  <text class="t2" x="671.285" y="76" text-anchor="middle">97.6 MB</text>
  <text class="th" x="60" y="122">distroless/static: 11.6 MB unpacked, 3.4 MB to pull</text>
  <rect class="f4" x="60" y="132" width="3.39734" height="30" rx="0"/>
  <rect class="f1" x="63.3973" y="132" width="3.46824" height="30" rx="0"/>
  <text class="th" x="60" y="196">scratch: 5.9 MB unpacked, 2.5 MB to pull</text>
  <rect class="f1" x="60" y="206" width="3.46824" height="30" rx="0"/>
  <text class="t2" x="72" y="226">the 5.9 MB binary, and nothing else</text>
  <text class="t2" x="76" y="152">the same binary plus CA certificates, time zones and /etc/passwd</text>
</svg>
<figcaption>One Go HTTP server, three final stages, layer widths to scale (measured December 2026, amd64). Everything in the top bar except a 5.9 MB binary is build tooling that production never runs, and that a scanner would report on.</figcaption>
</figure>

```dockerfile
# syntax=docker/dockerfile:1
FROM golang:1.27 AS build
WORKDIR /src
COPY . .
RUN CGO_ENABLED=0 go build -ldflags="-s -w" -o /out/app .

FROM gcr.io/distroless/static-debian13:nonroot
COPY --from=build /out/app /app
ENTRYPOINT ["/app"]
```

Interpreted languages gain less, because the runtime has to ship, but the principle holds: a front end needs Node.js to build and only a web server to run. Stages also give you a place for tests:

```mermaid
flowchart LR
    deps["deps<br/>npm ci"] --> build["build<br/>npm run build"]
    deps --> test["test<br/>npm test"]
    build -->|"COPY --from=build<br/>/app/dist"| runtime["runtime<br/>nginx:alpine"]
```

```dockerfile
# syntax=docker/dockerfile:1
FROM node:26 AS deps
WORKDIR /app
COPY package.json package-lock.json ./
RUN --mount=type=cache,target=/root/.npm npm ci

FROM deps AS build
COPY . .
RUN npm run build

FROM deps AS test
COPY . .
RUN npm test

FROM nginx:alpine AS runtime
COPY --from=build /app/dist /usr/share/nginx/html
```

BuildKit builds only what the target needs. `docker build .` produces the last stage and never runs `test`; `docker build --target test .` runs the tests. **A test stage that nothing depends on is skipped, not passed**, so CI has to request it by name.

`COPY --from` also accepts another image. `COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /bin/uv` takes one binary from it.

## BuildKit Features

### Cache mounts

A cache mount keeps a directory, such as a package manager's download cache, across builds *without* storing it in a layer. When a dependency changes, the install step still reruns, but fetches only what is new:

```dockerfile
# syntax=docker/dockerfile:1
FROM golang:1.27 AS build
WORKDIR /src
COPY go.mod go.sum ./
RUN --mount=type=cache,target=/go/pkg/mod go mod download
COPY . .
RUN --mount=type=cache,target=/go/pkg/mod \
    --mount=type=cache,target=/root/.cache/go-build \
    CGO_ENABLED=0 go build -o /out/app .
```

Every step that needs the directory must mount it. With `pip`, mount `/root/.cache/pip` and drop `--no-cache-dir`, which would defeat it. Cache mounts live in the builder and are not included in exported caches, so ephemeral CI runners start without them.

### Secret and SSH mounts

Anything passed with `ARG`, set with `ENV` or copied into a layer can be recovered from the image or its history, even if a later step deletes it. A **secret mount** exposes the value to one `RUN`, as a file or an environment variable, and never writes it to a layer:

```dockerfile
# syntax=docker/dockerfile:1
FROM node:26
WORKDIR /app
COPY package.json package-lock.json .npmrc ./
RUN --mount=type=secret,id=npm_token,env=NPM_TOKEN npm ci
# Private Git dependencies, through the host's SSH agent
RUN --mount=type=ssh git clone git@github.com:org/private-lib.git
```

```bash
docker build --secret id=npm_token,env=NPM_TOKEN --ssh default .
```

Here `.npmrc` holds only the reference `${NPM_TOKEN}`, not the token. The SSH step also needs the server's host key in `known_hosts`.

### Heredocs

```dockerfile
# syntax=docker/dockerfile:1
FROM debian:trixie-slim
RUN <<EOF
set -eux
apt-get update
apt-get install -y --no-install-recommends curl ca-certificates
rm -rf /var/lib/apt/lists/*
EOF

COPY <<EOF /etc/app/config.yaml
log_level: info
EOF
```

A heredoc is one `RUN`, so the cleanup lands in the same layer as the install, without `&& \` chains. Keep the `set -e`: without it, only the last command's exit status counts.

### Other COPY and RUN options

| Option | Purpose |
|--------|---------|
| `COPY --link` | Creates the layer independently of those below it, so a new base image does not invalidate it |
| `COPY --exclude=*.md` | Filters files out of one copy |
| `COPY --parents` | Preserves the source directory structure, for example every `package.json` of a monorepo |
| `COPY --chmod=0755`, `--chown=10001` | Sets mode or owner without a second layer holding a second copy of the file |
| `RUN --network=none` | Fails if the step tries to reach the network |
| `RUN --mount=type=bind,...` | Reads context files in a `RUN` without copying them into a layer |

### Build checks

BuildKit lints the Dockerfile on every build and warns about shell-form `CMD`, secrets in `ARG` or `ENV`, undefined variables and similar. `docker build --check .` runs only the checks. To make violations fail the build:

```dockerfile
# syntax=docker/dockerfile:1.29
# check=error=true
```

Pin the frontend's minor version when you do this. Otherwise a check added in a later release can break CI without a change on your side.

## The Build Context and .dockerignore

BuildKit transfers only the context files a build refers to, but `COPY . .` refers to all of them. Without a `.dockerignore`, that includes the Git history, local dependencies and `.env`. The image grows, secrets leak, and any commit invalidates the step because `.git` changed.

```text
# .dockerignore
.git
**/node_modules
**/__pycache__
*.log
.env
.env.*
Dockerfile*
compose*.yaml
dist/
```

A file named after a specific Dockerfile (`api.Dockerfile.dockerignore` beside `api.Dockerfile`) takes precedence over the root one, which helps in monorepos.

## Multi-Platform Images

One tag can point at an **index** with a variant per platform, and each client pulls the one that matches it.

```bash
docker buildx build --platform linux/amd64,linux/arm64 -t ghcr.io/org/app:1.4.0 --push .
```

| Method | Speed | Fits |
|---|---|---|
| Emulation (QEMU) | Slow for compilation | Installing packages, small projects |
| Cross-compilation in a native stage | Fast | Go, Rust, .NET |
| Native builders for each architecture | Fast | C and C++, or anything that cannot cross-compile |

Cross-compilation uses the platform arguments BuildKit supplies. The build stage runs on the builder's own architecture and targets the requested one:

```dockerfile
# syntax=docker/dockerfile:1
FROM --platform=$BUILDPLATFORM golang:1.27 AS build
ARG TARGETOS TARGETARCH
WORKDIR /src
COPY . .
RUN CGO_ENABLED=0 GOOS=$TARGETOS GOARCH=$TARGETARCH go build -o /out/app .

FROM gcr.io/distroless/static-debian13:nonroot
COPY --from=build /out/app /app
ENTRYPOINT ["/app"]
```

The containerd image store, the default on fresh Engine 29 installs, can also hold multi-platform images locally. The older store could not.

## Best Practices

| Practice | Why |
|----------|-----|
| Order steps from least to most frequently changed | Keeps the slow steps cached |
| Install and clean up in the same `RUN` | Deleting in a later layer frees nothing |
| Pin the base by version, and by digest where reproducibility matters | Tags move. Let Renovate or Dependabot raise the digest |
| Choose a small runtime base: `-slim`, distroless, a hardened image | Fewer packages to patch and pull; see [Design Patterns](docker-design-patterns.html#distroless-and-hardened-base-images) |
| Update the base image instead of running `apt-get upgrade` | The upgrade is cached and unpinned |
| Pass secrets with `--mount=type=secret` only | `ARG`, `ENV` and `COPY` are recoverable |
| Run as a non-root numeric UID | Limits what a compromise can do |
| Exec-form `CMD`, and handle `SIGTERM` | Clean shutdown |
| Label with `org.opencontainers.image.source` and `.revision` | Links an image back to its commit |

## Building Images in CI/CD

A pipeline turns a commit into a tested, scanned image in a registry, then deploys it by the digest that the push produced. A tag can move between test and deploy; a digest cannot.

```mermaid
flowchart LR
    C["Commit"] --> T["Test<br/>--target test"]
    T --> B["Build"]
    B --> S["Scan"]
    S -->|pass| P["Push with SBOM<br/>and provenance"]
    S -->|fail| F(["Stop"])
    P --> D["Deploy<br/>by digest"]
```

### GitHub Actions

{% raw %}
```yaml
# .github/workflows/image.yml
name: image
on:
  push:
    branches: [main]
    tags: ['v*']
  pull_request:

permissions:
  contents: read
  packages: write        # push to GHCR

jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7

      - uses: docker/setup-buildx-action@v4

      - uses: docker/login-action@v4
        if: github.event_name != 'pull_request'
        with:
          registry: ghcr.io
          username: ${{ github.actor }}
          password: ${{ secrets.GITHUB_TOKEN }}

      - uses: docker/build-push-action@v7
        with:
          target: test
          cache-from: type=gha
          cache-to: type=gha,mode=max,scope=test

      - id: meta
        uses: docker/metadata-action@v6
        with:
          images: ghcr.io/${{ github.repository }}
          tags: |
            type=ref,event=branch
            type=semver,pattern={{version}}
            type=sha

      - uses: docker/build-push-action@v7
        with:
          push: ${{ github.event_name != 'pull_request' }}
          tags: ${{ steps.meta.outputs.tags }}
          labels: ${{ steps.meta.outputs.labels }}
          cache-from: |
            type=gha
            type=gha,scope=test
          cache-to: type=gha,mode=max
          provenance: mode=max
          sbom: true
```
{% endraw %}

Pull requests build and test but do not push. `metadata-action` derives tags from the branch, version tag and commit. `provenance` and `sbom` attach attestations to the pushed image; [a hardened pipeline](registry.html#putting-it-together-a-hardened-pipeline) adds scanning, signing and verification. Major versions are those current in December 2026.

### GitLab CI/CD

GitLab runners commonly use Docker-in-Docker, with TLS between the job and the `dind` service:

```yaml
# .gitlab-ci.yml
build:
  image: docker:29
  services:
    - docker:29-dind
  variables:
    DOCKER_TLS_CERTDIR: "/certs"
  before_script:
    - echo "$CI_REGISTRY_PASSWORD" | docker login -u "$CI_REGISTRY_USER" --password-stdin "$CI_REGISTRY"
    - docker context create ci
    - docker buildx create --use ci
  script:
    - >
      docker buildx build
      --cache-from type=registry,ref=$CI_REGISTRY_IMAGE:buildcache
      --cache-to type=registry,ref=$CI_REGISTRY_IMAGE:buildcache,mode=max
      -t $CI_REGISTRY_IMAGE:$CI_COMMIT_SHA
      --push .
```

The explicit context is needed because Buildx cannot create a builder directly from the TLS environment variables. Docker-in-Docker requires a privileged runner. Where that is not acceptable, use rootless BuildKit (`moby/buildkit:rootless`) or Buildah.

### Caching in CI

An ephemeral runner starts with an empty builder, so every build is a cold build unless the cache is exported:

| Backend | `--cache-to` / `--cache-from` | Fits |
|---------|-------------------------------|------|
| GitHub Actions cache | `type=gha` | GitHub-hosted runners, within the repository's cache quota |
| Registry | `type=registry,ref=<repo>:buildcache` | Any CI with registry access; shared across branches |
| Inline | `type=inline` | Simple setups; cannot cache intermediate stages |
| Local directory | `type=local,dest=...` | Self-hosted runners with persistent disks |
| S3, Azure Blob | `type=s3`, `type=azblob` | Large caches in cloud storage |

`mode=max` exports the layers of every stage. The default, `mode=min`, exports only those in the final image, so a multi-stage build would still recompile from scratch. A persistent remote builder avoids export altogether and keeps cache mounts too.

## See also

- [Fundamentals](fundamentals.html): layers, copy-on-write, and signals at run time
- [Registries &amp; Supply Chain](registry.html): tags, digests, signing, SBOMs and scanning
- [Design Patterns](docker-design-patterns.html): distroless and hardened base images
- [CI/CD](../ci-cd/): pipelines beyond the image build
- [Dockerfile reference](https://docs.docker.com/reference/dockerfile/) and [build checks](https://docs.docker.com/build/checks/) (Docker documentation)
