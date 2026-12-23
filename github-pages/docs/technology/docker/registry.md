---
layout: docs
title: "Docker: Registries & Supply Chain"
description: "How registries store images by digest, why tags are not enough, and how signatures, SBOMs, scans and provenance prove that an image is the one you built."
permalink: /docs/technology/docker/registry.html
---

A registry is where images live between `docker build` and `docker run`. What runs in production, what a scanner reports, and what an auditor accepts all depend on the integrity of that distribution step. This page covers how registries store and address images, why deployments should use digests rather than tags, how to choose and operate a registry, and the supply-chain controls (signing, SBOMs, vulnerability scanning, and build provenance) that let you prove an image is the one your pipeline built from source you control.

## How a Registry Works

A registry is an HTTP service implementing the [OCI Distribution Specification](https://github.com/opencontainers/distribution-spec), the standardized successor to the Docker Registry HTTP API v2. It stores two kinds of objects, both **content-addressed** by the SHA-256 digest of their bytes:

- **Blobs**: compressed layer tarballs and the image's JSON config.
- **Manifests**: small JSON documents listing the config blob and the ordered layer blobs (each by digest and size) that make up one image for one platform.

A multi-platform image adds an **image index** (Docker calls it a *manifest list*): a manifest whose entries point to per-platform manifests such as `linux/amd64` and `linux/arm64`. The client selects the entry matching its platform. A **tag** is the only mutable object: a name in a repository that currently points to some manifest or index digest.

<figure class="fig">
<svg viewBox="0 0 720 424" role="img" aria-label="The objects behind python:3.13-slim. A tag points to an index of 10,373 bytes, which lists 8 platform manifests; the amd64 manifest of 1,746 bytes lists one config and four layers, the first of which is also used by nginx:1.30.">
  <defs><marker id="ra1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="w2" x="14" y="14" width="190" height="48" rx="24"/>
  <text class="th" x="109" y="35" text-anchor="middle">python:3.13-slim</text>
  <text class="t2" x="109" y="52" text-anchor="middle">tag: a mutable name</text>
  <path class="edge" d="M204 38H256" marker-end="url(#ra1)"/>
  <rect class="box" x="262" y="8" width="250" height="60" rx="5"/>
  <text class="th" x="274" y="28">Image index</text>
  <text class="tm" x="274" y="45">sha256:608ead88b4be</text>
  <text class="t2" x="274" y="61">10,373 bytes, 8 platforms</text>
  <path class="edge" d="M330 68V100" marker-end="url(#ra1)"/>
  <path class="edge" d="M480 68V84H606V100" marker-end="url(#ra1)"/>
  <rect class="w1" x="196" y="106" width="268" height="60" rx="5"/>
  <text class="th" x="208" y="126">Manifest, linux/amd64</text>
  <text class="tm" x="208" y="143">sha256:493c6c74ffc9</text>
  <text class="t2" x="208" y="159">1,746 bytes</text>
  <rect class="box" x="512" y="106" width="194" height="60" rx="5"/>
  <text class="th" x="524" y="126">Manifest, linux/arm64</text>
  <text class="tm" x="524" y="143">sha256:fef1bf0551bb</text>
  <text class="t2" x="524" y="159">plus 6 more platforms</text>
  <path class="edge" d="M196 136H100V200" marker-end="url(#ra1)"/>
  <rect class="box" x="14" y="206" width="172" height="60" rx="5"/>
  <text class="th" x="26" y="226">Config (JSON)</text>
  <text class="tm" x="26" y="243">sha256:1aa6f25f1b9e</text>
  <text class="t2" x="26" y="259">5,664 bytes</text>
  <path class="edge" d="M330 166V200" marker-end="url(#ra1)"/>
  <text class="th" x="262" y="222">Layers (compressed blobs), bar length to scale</text>
  <text class="tm" x="214" y="251">95e67d9a68c4</text>
  <rect class="f3" x="312" y="236" width="230.0" height="22" rx="2"/>
  <text class="t2" x="550.0" y="252">29.9 MB  debian:trixie-slim base</text>
  <text class="tm" x="214" y="287">44740977dfa3</text>
  <rect class="f1" x="312" y="272" width="9.6" height="22" rx="2"/>
  <text class="t2" x="329.6" y="288">1.2 MB  ca-certificates, tzdata</text>
  <text class="tm" x="214" y="323">6412bac4b93d</text>
  <rect class="f1" x="312" y="308" width="91.7" height="22" rx="2"/>
  <text class="t2" x="411.7" y="324">11.9 MB  CPython</text>
  <text class="tm" x="214" y="359">4eff9693f143</text>
  <rect class="f1" x="312" y="344" width="2" height="22" rx="2"/>
  <text class="t2" x="322" y="360">249 bytes  python3 symlinks</text>
  <rect class="w2" x="14" y="384" width="172" height="32" rx="16"/>
  <text class="th" x="100" y="405" text-anchor="middle">nginx:1.30</text>
  <path class="edge dash" d="M186 400H198V246H206" marker-end="url(#ra1)"/>
  <text class="t2" x="214" y="406">A different image whose manifest lists the same first digest: stored and pulled once.</text>
</svg>
<figcaption>What <code>python:3.13-slim</code> resolved to on Docker Hub on 22 December 2026. Every arrow except the first is a digest, so the 64 hex characters of the index digest fix all 43 MB beneath it. The green layer is shared with <code>nginx:1.30</code>.</figcaption>
</figure>

You can walk the same graph from a terminal:

```bash
docker buildx imagetools inspect python:3.13-slim --raw | jq .    # the index
docker buildx imagetools inspect --raw \
  python@sha256:493c6c74ffc9a9c235ac232846b1fef2820e08dcdf3ac3218b31a9ca074ff66d | jq .layers
```

Half the entries in a real index have the platform `unknown/unknown`. Those are BuildKit attestations (SBOM and provenance), one per platform, not broken builds.

Push and pull both reduce to exchanging blobs and manifests by digest. The client uploads only blobs the registry does not already have, the registry deduplicates layers shared across images, and the client verifies every byte it downloads against the digest that named it.

The digest of the top-level manifest or index therefore pins the entire image transitively: it covers the config and every layer, because they are referenced by their own digests. Change anything inside the image and the top-level digest changes. That property is what makes deploying by digest trustworthy.

> **Two digests per layer.** The manifest names the digest of the *compressed* blob. The config lists the `diff_id`, the digest of the *uncompressed* tar. They never match, and recompressing a layer changes the first but not the second, which is why the layers in a manifest look nothing like the `RootFS.Layers` list in `docker image inspect`.

{% include lab.html id="image-digests" title="What notices a changed image?" caption="A miniature image with real SHA-256 digests. Pick a scenario and compare the three ways a host can decide what to run. Objects whose bytes changed are marked, and the change climbs as far as someone recomputes it." %}

Two results are worth remembering. Corrupting a blob without touching the manifest is caught by every client, even one that pulls by tag, because the bytes no longer hash to the name they were requested under. Pushing a whole new image over a tag is caught by nothing except a pinned digest or a signature check.

### Artifacts and the Referrers API

Registries now store more than images. OCI Image and Distribution Specifications v1.1 (2024) standardized two additions that the supply-chain tools below depend on:

- **Artifacts.** A manifest can carry an `artifactType` and arbitrary blobs, so Helm charts, WebAssembly modules, SBOMs, signatures, and ML model files can be pushed to the same registry with the same authentication and replication.
- **The `subject` field and Referrers API.** An artifact can declare that it refers to another manifest (its *subject*). The registry indexes these links, and a client can ask "what refers to `sha256:c3d4...`?" to discover the signatures, SBOMs, and provenance attached to an image.

```mermaid
flowchart BT
    SIG["Signature<br/>(cosign / Notation)"] -->|subject| IMG["Image manifest<br/>sha256:c3d4..."]
    SBOM["SBOM<br/>(SPDX / CycloneDX)"] -->|subject| IMG
    PROV["Provenance<br/>(SLSA / in-toto)"] -->|subject| IMG
    VEX["VEX statement"] -->|subject| IMG
```

Registries without referrers support fall back to a tag-naming convention (for example cosign's `sha256-<digest>.sig` tags). BuildKit, by contrast, stores its SBOM and provenance attestations as extra entries inside the image index.

### Image Reference Anatomy

<figure class="fig">
<svg viewBox="0 0 720 112" role="img" aria-label="Anatomy of an image reference: host ghcr.io, repository acme/web-api, tag 1.4.2, digest sha256 9f86d08.">
  <defs><marker id="ra2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="box" x="14" y="14" width="108" height="44" rx="5"/>
  <text class="tm" x="68.0" y="41" text-anchor="middle">ghcr.io</text>
  <text class="th" x="68.0" y="82" text-anchor="middle">host</text>
  <rect class="w1" x="123" y="14" width="152" height="44" rx="5"/>
  <text class="tm" x="199.0" y="41" text-anchor="middle">/acme/web-api</text>
  <text class="th" x="199.0" y="82" text-anchor="middle">repository</text>
  <rect class="w2" x="276" y="14" width="98" height="44" rx="5"/>
  <text class="tm" x="325.0" y="41" text-anchor="middle">:1.4.2</text>
  <text class="th" x="325.0" y="82" text-anchor="middle">tag, mutable</text>
  <rect class="w3" x="375" y="14" width="330" height="44" rx="5"/>
  <text class="tm" x="540.0" y="41" text-anchor="middle">@sha256:9f86d081884c7d65...</text>
  <text class="th" x="540.0" y="82" text-anchor="middle">digest, immutable</text>
</svg>
<figcaption>An image reference. Everything but the repository name is optional.</figcaption>
</figure>

| Part | Example | Notes |
|------|---------|-------|
| Host (registry) | `ghcr.io` | Omitted means Docker Hub (`docker.io`, served from `registry-1.docker.io`) |
| Repository | `acme/web-api` | On Docker Hub a bare name such as `nginx` means `library/nginx` (Docker Official Images) |
| Tag | `1.4.2` | Mutable; defaults to `latest` if omitted |
| Digest | `sha256:9f86d08...` | Immutable; when present, the registry resolves the digest and the tag is ignored |

When both are present the digest wins and the tag is informational only; Docker does not check that the tag still points at that digest. Renovate and Dependabot understand `tag@digest` references and update both together.

## Choosing a Registry

All mainstream registries speak the OCI distribution protocol, so `docker`, `buildx`, `crane`, `oras`, `skopeo`, and `cosign` work against any of them. They differ in hosting model, identity integration, and extra features.

| Registry | Hosting | Authentication | Notable features | Typical fit |
|----------|---------|----------------|------------------|-------------|
| **Docker Hub** | SaaS (Docker) | Docker ID, personal or organization access tokens | Docker Official Images, Docker Hardened Images, Scout analysis | Public images, base images |
| **GitHub Container Registry** (`ghcr.io`) | SaaS (GitHub) | `GITHUB_TOKEN` in Actions, PATs | Permissions inherited from repositories, artifact attestations | Projects hosted on GitHub |
| **Amazon ECR** | SaaS (AWS) | IAM; 12-hour tokens | Tag immutability, pull-through cache, enhanced scanning (Inspector), cross-region replication | ECS, EKS, Lambda |
| **Google Artifact Registry** | SaaS (Google Cloud) | IAM, service accounts, workload identity | Multi-format (containers, language packages), remote and virtual repositories; successor to the retired Container Registry (`gcr.io`) | GKE, Cloud Run |
| **Azure Container Registry** | SaaS (Azure) | Microsoft Entra ID, repository-scoped tokens | Geo-replication, Notation integration, ACR Tasks | AKS, Azure pipelines |
| **Harbor** | Self-hosted (CNCF graduated) | Local users, OIDC, LDAP | Project RBAC, Trivy scanning, signature enforcement, replication, proxy cache | On-premises and air-gapped environments |
| **Quay** | SaaS or self-hosted (Red Hat) | Robot accounts, OIDC | Clair scanning, mirroring | OpenShift environments |

### Authenticating and Pushing

Only the login step differs between providers, because each has its own credential source.

```bash
# Docker Hub
docker login -u myuser                       # prompts for an access token
docker tag myapp:1.4.2 myuser/myapp:1.4.2
docker push myuser/myapp:1.4.2

# GitHub Container Registry
echo "$GHCR_TOKEN" | docker login ghcr.io -u my-gh-user --password-stdin
docker push ghcr.io/acme/myapp:1.4.2

# Amazon ECR (repository must already exist)
aws ecr get-login-password --region us-east-1 \
  | docker login --username AWS --password-stdin 123456789012.dkr.ecr.us-east-1.amazonaws.com
docker push 123456789012.dkr.ecr.us-east-1.amazonaws.com/myapp:1.4.2

# Google Artifact Registry (registers gcloud as a Docker credential helper)
gcloud auth configure-docker us-docker.pkg.dev
docker push us-docker.pkg.dev/my-project/my-repo/myapp:1.4.2
```

`docker login` stores credentials in the OS keychain when a credential helper (`credsStore` in `~/.docker/config.json`) is configured, and otherwise base64-encoded in that file, which is effectively plaintext. In CI, prefer short-lived identity-based credentials: GitHub Actions' `GITHUB_TOKEN` for GHCR, or OIDC federation to AWS, Google Cloud, or Azure, rather than long-lived stored passwords.

### Docker Hub Rate Limits and Mirrors

Docker Hub limits image pulls per 6-hour window: 100 for unauthenticated clients (counted per IPv4 address or IPv6 /64 subnet) and 200 for authenticated Personal accounts, with higher limits on paid plans. CI fleets behind a shared NAT address exhaust the anonymous limit quickly. A blocked pull returns HTTP 429. The usual mitigations are (limits as of December 2026):

- **Authenticate** every pull in CI, even for public images.
- **Use a pull-through cache**: Harbor proxy projects, ECR pull-through cache rules, Artifact Registry remote repositories, or a self-hosted `registry:3` in proxy mode. The Docker daemon's `registry-mirrors` setting in `daemon.json` redirects Docker Hub pulls (only) to such a mirror.
- **Copy critical base images** into your own registry with `crane copy` or `skopeo copy`, which also protects builds from upstream outages and deletions.

### Harbor

[Harbor](https://goharbor.io/) is the CNCF-graduated open-source registry. On top of storage it adds project-level RBAC, integrated Trivy scanning with deployment gating on severity, cosign and Notation signature enforcement, tag retention and immutability rules, replication to and from other registries, and proxy-cache projects. It is the common choice for on-premises or air-gapped environments where images cannot leave the perimeter. Clients use it like any other registry:

```bash
docker login harbor.internal.example.com
docker push harbor.internal.example.com/platform/myapp:1.4.2
```

### Storage Growth and Garbage Collection

Deleting a tag removes only the pointer. The manifest and its blobs remain until the registry's garbage collector finds them unreferenced. Every managed registry offers lifecycle or retention policies (for example "keep the last 30 `sha-*` tags; expire untagged manifests after 7 days"); configure them early, because CI that pushes on every commit produces thousands of images. Retention rules must not delete digests that production still references.

## Tagging Strategy and Immutability

Tags are mutable by default, and that mutability is a leading cause of "works in CI, breaks in production" incidents: two builds can both be tagged `latest`, the last push wins, and tomorrow's pull may return a different image than today's.

### Why `latest` Is a Trap

`latest` has no special meaning to a registry; it is simply the tag used when none is specified. It does not guarantee the newest or the most stable build. A deployment of `myapp:latest` depends on push order and on which hosts have a cached copy, so two replicas can run different code. Pin deployments to an explicit tag, and in production to a digest.

### A Workable Tagging Scheme

Give each build several tags so that people and automation each get a stable handle:

| Tag style | Example | Mutability | Use |
|-----------|---------|------------|-----|
| Commit ID | `sha-a1b2c3d` | Immutable by convention | Deployments, rollbacks, correlating incidents with commits |
| Exact version | `1.4.2` | Should be immutable | Releases |
| Rolling minor / major | `1.4`, `1` | Moves forward | Consumers who want the latest patch |
| Channel | `stable`, `edge` | Moves forward | Human convenience only |

```bash
# One build, several tags pointing at the same digest (BuildKit)
docker buildx build \
  -t ghcr.io/acme/myapp:1.4.2 \
  -t ghcr.io/acme/myapp:1.4 \
  -t ghcr.io/acme/myapp:sha-$(git rev-parse --short HEAD) \
  --platform linux/amd64,linux/arm64 \
  --push .
```

In GitHub Actions, `docker/metadata-action` derives this set of tags and the standard OCI labels (`org.opencontainers.image.source`, `.revision`, `.version`) from the Git ref automatically.

### Enforcing Immutability

Convention is not enough; make the registry reject overwrites, and deploy by digest so tags cannot affect what runs.

- **Amazon ECR**: set the repository's tag mutability to `IMMUTABLE`.
- **Harbor**: define per-project immutability rules on tag patterns such as `v*`.
- **Google Artifact Registry**: enable immutable tags on the repository.
- **Everywhere**: resolve the tag to a digest once, at release time, and reference `image@sha256:...` in deployment manifests.

```bash
aws ecr create-repository --repository-name myapp \
  --image-tag-mutability IMMUTABLE

# Resolve a tag to its digest
docker buildx imagetools inspect ghcr.io/acme/myapp:1.4.2 \
  --format '{% raw %}{{.Manifest.Digest}}{% endraw %}'
crane digest ghcr.io/acme/myapp:1.4.2          # equivalent, with go-containerregistry
```

## The Software Supply Chain Problem

A pinned digest proves the bytes have not changed since you recorded it. It does not prove who built the image, from what source, or whether it contains known-vulnerable components. Real attacks target exactly those gaps. In March 2026 an intruder with stolen credentials [force-pushed 76 of the 77 version tags](https://github.com/aquasecurity/trivy/security/advisories/GHSA-69fq-xp46-6x23) of `aquasecurity/trivy-action`, so pipelines that ran a *security scanner* by tag ran a credential stealer instead (CVE-2026-33634). Pipelines pinned to a commit SHA were unaffected.

Each control closes a different gap, and none closes all of them:

<figure class="fig">
<svg viewBox="0 0 720 340" role="img" aria-label="Which supply-chain control stops which attack. Source review covers malicious commits, provenance covers build tampering partly and stolen push credentials, signatures cover stolen credentials and swapped tags, digests cover swapped tags, scanning covers known vulnerable dependencies.">
  <defs><marker id="ra3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="box" x="213" y="10" width="90" height="28" rx="5"/>
  <text class="th" x="258" y="29" text-anchor="middle">Commit</text>
  <text class="t2" x="258" y="56" text-anchor="middle">malicious code</text>
  <text class="t2" x="258" y="71" text-anchor="middle">merged</text>
  <path class="edge" d="M303 24H311"/>
  <rect class="box" x="313" y="10" width="90" height="28" rx="5"/>
  <text class="th" x="358" y="29" text-anchor="middle">Build</text>
  <text class="t2" x="358" y="56" text-anchor="middle">step altered</text>
  <text class="t2" x="358" y="71" text-anchor="middle">mid-build</text>
  <path class="edge" d="M403 24H411"/>
  <rect class="box" x="413" y="10" width="90" height="28" rx="5"/>
  <text class="th" x="458" y="29" text-anchor="middle">Push</text>
  <text class="t2" x="458" y="56" text-anchor="middle">image pushed with</text>
  <text class="t2" x="458" y="71" text-anchor="middle">stolen token</text>
  <path class="edge" d="M503 24H511"/>
  <rect class="box" x="513" y="10" width="90" height="28" rx="5"/>
  <text class="th" x="558" y="29" text-anchor="middle">Registry</text>
  <text class="t2" x="558" y="56" text-anchor="middle">tag moved to</text>
  <text class="t2" x="558" y="71" text-anchor="middle">another image</text>
  <path class="edge" d="M603 24H611"/>
  <rect class="box" x="613" y="10" width="90" height="28" rx="5"/>
  <text class="th" x="658" y="29" text-anchor="middle">Contents</text>
  <text class="t2" x="658" y="56" text-anchor="middle">dependency with</text>
  <text class="t2" x="658" y="71" text-anchor="middle">a known CVE</text>
  <path class="grid" d="M14 84H706"/>
  <text x="14" y="111">Code review, protected branches</text>
  <circle class="f1" cx="258" cy="105" r="9"/>
  <path class="axis" d="M354 105H362"/>
  <path class="axis" d="M454 105H462"/>
  <path class="axis" d="M554 105H562"/>
  <path class="axis" d="M654 105H662"/>
  <path class="grid" d="M14 126H706"/>
  <text x="14" y="153">Digest pinning</text>
  <path class="axis" d="M254 147H262"/>
  <path class="axis" d="M354 147H362"/>
  <path class="axis" d="M454 147H462"/>
  <circle class="f1" cx="558" cy="147" r="9"/>
  <path class="axis" d="M654 147H662"/>
  <path class="grid" d="M14 168H706"/>
  <text x="14" y="195">Signature, identity checked</text>
  <path class="axis" d="M254 189H262"/>
  <path class="axis" d="M354 189H362"/>
  <circle class="f1" cx="458" cy="189" r="9"/>
  <circle class="f1" cx="558" cy="189" r="9"/>
  <path class="axis" d="M654 189H662"/>
  <path class="grid" d="M14 210H706"/>
  <text x="14" y="237">Provenance, source checked</text>
  <path class="axis" d="M254 231H262"/>
  <circle class="s1" cx="358" cy="231" r="8"/>
  <path class="f1" d="M358 223A8 8 0 0 0 358 239z"/>
  <circle class="f1" cx="458" cy="231" r="9"/>
  <circle class="f1" cx="558" cy="231" r="9"/>
  <path class="axis" d="M654 231H662"/>
  <path class="grid" d="M14 252H706"/>
  <text x="14" y="279">SBOM + vulnerability scan</text>
  <path class="axis" d="M254 273H262"/>
  <path class="axis" d="M354 273H362"/>
  <path class="axis" d="M454 273H462"/>
  <path class="axis" d="M554 273H562"/>
  <circle class="f1" cx="658" cy="273" r="9"/>
  <path class="grid" d="M14 294H706"/>
  <circle class="f1" cx="22" cy="318" r="8"/>
  <text class="t2" x="38" y="323">stops it</text>
  <circle class="s1" cx="120" cy="318" r="7"/>
  <path class="f1" d="M120 311A7 7 0 0 0 120 325z"/>
  <text class="t2" x="136" y="323">partly: SLSA Build L3 isolates builds, but a malicious step in the real workflow still gets real provenance</text>
</svg>
<figcaption>Attack points from commit to running container (columns) against controls (rows). Digest pinning alone proves only that nothing changed since you looked. The useful combination is provenance or a signature with the identity checked, plus scanning.</figcaption>
</figure>

| Control | Question it answers | Common tools |
|---------|---------------------|--------------|
| **Digest pinning** | Did the bytes change? | OCI digests |
| **Signing** | Did an identity we trust publish this digest? | cosign (Sigstore), Notation |
| **SBOM** | What components are inside? | Syft, BuildKit, Docker Scout |
| **Vulnerability scan** | Do those components have known CVEs, and do they matter? | Trivy, Grype, Docker Scout, registry scanners |
| **Provenance** | Which source, builder, and parameters produced it? | SLSA provenance via BuildKit, GitHub artifact attestations |

A mature pipeline produces all of these as OCI artifacts stored next to the image and enforces them at deploy time. The rest of this page takes them in turn and then assembles the pipeline.

## Image Signing

Signing binds a cryptographic identity to an image **digest**, so a verifier can reject anything not signed by an expected identity. Always sign and verify digests, never tags. For a multi-platform image, `cosign sign` covers the index digest. Add `--recursive` if anything downstream verifies the per-platform manifests.

### cosign (Sigstore)

[cosign](https://docs.sigstore.dev/cosign/signing/overview/), from the OpenSSF Sigstore project, is the most widely used signer. It supports two modes.

**Keyless** (the default and recommended mode). cosign obtains a short-lived X.509 certificate from Sigstore's [Fulcio](https://docs.sigstore.dev/certificate_authority/overview/) CA, binding the signature to an OIDC identity such as a specific GitHub Actions workflow. The signing event is recorded in the [Rekor](https://docs.sigstore.dev/logging/overview/) transparency log, so there is no long-lived private key to store, leak, or rotate, and every signature is publicly auditable.

```bash
# In CI with an ambient OIDC token (GitHub Actions: permissions id-token: write)
cosign sign --yes ghcr.io/acme/myapp@sha256:9f86d08...

# Verify: who signed (identity) AND which OIDC provider vouched for them (issuer)
cosign verify ghcr.io/acme/myapp@sha256:9f86d08... \
  --certificate-identity 'https://github.com/acme/myapp/.github/workflows/release.yml@refs/tags/v1.4.2' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
```

Verification must check both the identity and the issuer. Use an exact identity, or a tightly anchored `--certificate-identity-regexp` such as `'^https://github\.com/acme/myapp/\.github/workflows/release\.yml@refs/tags/v'`; a loose pattern like `https://github.com/acme/.*` accepts any workflow in any repository of the organization.

**Key-based.** You manage a key pair, optionally in a KMS (`--key awskms://...`, `gcpkms://...`, `azurekms://...`, `hashivault://...`). This suits air-gapped environments that cannot reach the public Sigstore services.

```bash
cosign generate-key-pair
cosign sign --key cosign.key ghcr.io/acme/myapp@sha256:9f86d08...
cosign verify --key cosign.pub ghcr.io/acme/myapp@sha256:9f86d08...
```

cosign 3.x (3.1.7 as of December 2026) writes and reads the standardized **Sigstore bundle** format by default. The 2.x line still receives fixes. In GitHub Actions, `sigstore/cosign-installer` 4.0 or later is required to install cosign 3.x; the action has no moving `v4` tag, so name a full version.

### Notation (Notary Project)

[Notation](https://notaryproject.dev/) is the CNCF Notary Project's signer. It also stores signatures as OCI artifacts, but is built around conventional X.509 PKI and declarative trust policies rather than Sigstore's keyless model. It fits organizations with an existing certificate authority or key management service, and is integrated with Azure Container Registry and Key Vault, AWS Signer, and Harbor.

```bash
notation sign   $REGISTRY/myapp@sha256:9f86d08...
notation verify $REGISTRY/myapp@sha256:9f86d08...   # evaluated against trustpolicy.json
```

### Docker Content Trust (retired)

Docker Content Trust (DCT), built on Notary v1 and The Update Framework, signed **tags** rather than digests and stored trust data on a separate Notary server. It has been retired: Docker Engine 29 (November 2025) removed DCT from the Docker CLI, so `DOCKER_CONTENT_TRUST=1` no longer signs or verifies anything with the stock CLI, and the Notary v1 service at `notary.docker.io` was scheduled to shut down on 8 December 2026 (it answered `410 Gone` when checked on 22 December). A pull that still runs with `DOCKER_CONTENT_TRUST=1` on an older CLI therefore fails; unset it, and move signing to cosign or Notation.

### Choosing a Signer

Use **cosign** for keyless signing from CI and the broadest tool support. Use **Notation** if you already operate a certificate authority or KMS and want trust policies rooted in it.

## Software Bill of Materials (SBOM)

An SBOM is a machine-readable inventory of an image's contents: OS packages, language dependencies, versions, licenses, and file locations. It turns "do we use log4j anywhere?" into a query: image `sha256:9f86...` contains `log4j-core 2.14.1` in `/app/lib`. When a new CVE is published, you search stored SBOMs instead of re-scanning every image.

Two formats dominate: **SPDX** (Linux Foundation; ISO/IEC 5962) and **CycloneDX** (OWASP; also standardized as ECMA-424). Most tools emit both. Regulation is uneven. In the EU, the Cyber Resilience Act requires manufacturers to draw up an SBOM for products with digital elements; its main obligations apply from 11 December 2027, and reporting of exploited vulnerabilities has applied since 11 September 2026. In the US, [OMB memo M-26-05](https://www.whitehouse.gov/wp-content/uploads/2026/01/M-26-05-Adopting-a-Risk-based-Approach-to-Software-and-Hardware-Security.pdf) (January 2026) withdrew the government-wide attestation requirement and left SBOMs to each agency.

### Generating an SBOM

[Syft](https://github.com/anchore/syft) catalogs an existing image:

```bash
syft ghcr.io/acme/myapp:1.4.2                                   # table
syft ghcr.io/acme/myapp:1.4.2 -o cyclonedx-json=sbom.cdx.json   # CycloneDX
syft ghcr.io/acme/myapp:1.4.2 -o spdx-json=sbom.spdx.json       # SPDX
```

BuildKit can generate the SBOM during the build (using a Syft-based scanner) and attach it to the image as an attestation. Build-time generation can also scan intermediate stages, which catches components that a scan of the final filesystem misses:

```bash
docker buildx build --sbom=true --provenance=mode=max \
  -t ghcr.io/acme/myapp:1.4.2 --push .

docker buildx imagetools inspect ghcr.io/acme/myapp:1.4.2 \
  --format '{% raw %}{{ json .SBOM }}{% endraw %}'
```

Attaching the SBOM to the image, rather than leaving it in a CI artifact bucket, means anyone who can pull the image can also retrieve its bill of materials. Attestations require the containerd image store or a push to a registry; the classic image store cannot hold them locally.

## Vulnerability Scanning

A scanner matches the components in an image, taken from its SBOM or by inspecting the filesystem, against vulnerability data from sources such as the NVD, the GitHub Advisory Database, OSV, and distribution security trackers, and reports matching CVEs by severity.

### Scanners

[Trivy](https://github.com/aquasecurity/trivy) (Aqua Security) and [Grype](https://github.com/anchore/grype) (Anchore) are the leading open-source scanners; both scan images, filesystems, or existing SBOMs. `docker scout cves` is built into Docker Desktop and the CLI and adds base-image upgrade recommendations. Managed registries (ECR with Amazon Inspector, Artifact Registry, ACR with Defender for Cloud, Harbor with Trivy) scan on push.

```bash
trivy image --severity HIGH,CRITICAL --ignore-unfixed --exit-code 1 ghcr.io/acme/myapp:1.4.2
trivy sbom sbom.cdx.json                         # scan an existing SBOM, no image pull

grype ghcr.io/acme/myapp:1.4.2 --fail-on high
grype sbom:./sbom.spdx.json

docker scout cves ghcr.io/acme/myapp:1.4.2
docker scout recommendations ghcr.io/acme/myapp:1.4.2
```

### Making Results Actionable

Raw CVE counts are noise without policy.

- **Gate on severity and fixability.** Fail builds on High and Critical findings that have a fix available (`--ignore-unfixed` in Trivy, `--only-fixed` in Grype); report the rest.
- **Record exceptions with a reason and an expiry.** Use a `.trivyignore` file or, better, a **VEX** (Vulnerability Exploitability eXchange) document stating that a CVE is `not_affected` because, for example, the vulnerable function is never called. Trivy and Grype both consume OpenVEX, and Docker Hardened Images ship VEX statements with each image.
- **Re-scan continuously.** An image that was clean at build time accumulates CVEs as new ones are disclosed. Re-scan deployed digests on a schedule, not only on push.
- **Reduce what there is to scan.** Minimal and hardened bases (distroless, Wolfi/Chainguard, Docker Hardened Images, `scratch`) contain far fewer packages; see [Storage &amp; Security](storage-security.html#image-security) and [Dockerfiles &amp; CI/CD](dockerfiles.html).

## Provenance and SLSA

Signing proves *who* published an image; provenance records *how it was built*: the source repository and commit, the builder, the build parameters, and the input materials such as base images. Signed provenance lets a verifier reject an image that did not come from the expected repository and pipeline, which defends against compromised developer machines, tampered builds, and images pushed by stolen credentials.

### SLSA

[SLSA](https://slsa.dev/) (Supply-chain Levels for Software Artifacts, pronounced "salsa") is an OpenSSF framework of incrementally stronger requirements. The current specification, v1.2, defines a **Build track** and a **Source track**. The Build track levels are:

| Build level | Requirement | What it defends against |
|-------------|-------------|-------------------------|
| **L0** | None | Nothing |
| **L1** | Provenance exists, describing how the artifact was built | Mistakes; enables inventory and debugging |
| **L2** | Built on a hosted build platform that generates and signs the provenance | Tampering after the build |
| **L3** | Hardened build platform: runs are isolated from each other and signing material is inaccessible to user-defined build steps | Tampering during the build, including by a compromised build step |

### Generating and Verifying Provenance

BuildKit emits SLSA provenance in in-toto format and attaches it to the image:

```bash
docker buildx build --provenance=mode=max --sbom=true \
  -t ghcr.io/acme/myapp:1.4.2 --push .

docker buildx imagetools inspect ghcr.io/acme/myapp:1.4.2 \
  --format '{% raw %}{{ json .Provenance }}{% endraw %}'
```

`mode=max` records the full build definition, including build arguments; do not pass secrets as build arguments (use secret mounts), since they would appear in the provenance.

GitHub [artifact attestations](https://docs.github.com/actions/security-guides/using-artifact-attestations-to-establish-provenance-for-builds) sign SLSA provenance with Sigstore from inside a workflow (the public-good instance for public repositories, GitHub's private instance for private ones) and can push it to the registry as a referrer. Verification uses the GitHub CLI:

```bash
gh attestation verify oci://ghcr.io/acme/myapp:1.4.2 --owner acme
```

## Putting It Together: a Hardened Pipeline

The workflow below builds a multi-platform image with BuildKit SBOM and provenance attestations, gates on a vulnerability scan, keyless-signs the digest with cosign, and publishes a GitHub build-provenance attestation. Action versions are current as of December 2026. They are shown as tags for readability; in production pin every one to a full commit SHA, for the reason the trivy-action incident demonstrates.

```yaml
# .github/workflows/release.yml
name: release
on:
  push:
    tags: ["v*"]

permissions:
  contents: read
  packages: write           # push to GHCR
  id-token: write           # OIDC token for keyless signing
  attestations: write       # GitHub artifact attestations
  artifact-metadata: write

env:
  IMAGE: ghcr.io/{% raw %}${{ github.repository }}{% endraw %}

jobs:
  release:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7

      - uses: docker/setup-buildx-action@v4

      - uses: docker/login-action@v4
        with:
          registry: ghcr.io
          username: {% raw %}${{ github.actor }}{% endraw %}
          password: {% raw %}${{ secrets.GITHUB_TOKEN }}{% endraw %}

      - id: meta
        uses: docker/metadata-action@v6
        with:
          images: {% raw %}${{ env.IMAGE }}{% endraw %}

      # 1. Build and push with SBOM + provenance attached
      - id: build
        uses: docker/build-push-action@v7
        with:
          platforms: linux/amd64,linux/arm64
          push: true
          tags: {% raw %}${{ steps.meta.outputs.tags }}{% endraw %}
          labels: {% raw %}${{ steps.meta.outputs.labels }}{% endraw %}
          sbom: true
          provenance: mode=max

      # 2. Gate on fixable High/Critical vulnerabilities
      - uses: aquasecurity/trivy-action@v0.36.0
        with:
          image-ref: {% raw %}${{ env.IMAGE }}@${{ steps.build.outputs.digest }}{% endraw %}
          severity: HIGH,CRITICAL
          ignore-unfixed: true
          exit-code: "1"

      # 3. Keyless-sign the digest (identity = this workflow at this ref)
      - uses: sigstore/cosign-installer@v4.1.4
      - run: cosign sign --yes "{% raw %}${{ env.IMAGE }}@${{ steps.build.outputs.digest }}{% endraw %}"

      # 4. GitHub build-provenance attestation, pushed to the registry
      - uses: actions/attest@v4
        with:
          subject-name: {% raw %}${{ env.IMAGE }}{% endraw %}
          subject-digest: {% raw %}${{ steps.build.outputs.digest }}{% endraw %}
          push-to-registry: true
```

Note the order. The image is already in the registry, under its release tag, before the scan runs, because attestations and multi-platform indexes need a push. What a failed scan withholds is the *signature*. That is only a gate if something refuses unsigned images.

At deploy time an admission controller, such as Kyverno's `ImageValidatingPolicy` (which replaced the `verifyImages` rules of the `ClusterPolicy` type retired in Kyverno 1.20) or Sigstore's policy-controller in [Kubernetes](../kubernetes/), checks the signature identity, issuer, and required attestations before a pod may start, and can rewrite tags to digests. The check is equivalent to:

```bash
cosign verify ghcr.io/acme/myapp@sha256:9f86d08... \
  --certificate-identity-regexp '^https://github\.com/acme/myapp/\.github/workflows/release\.yml@refs/tags/v' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
```

## See also

- [Dockerfiles &amp; CI/CD](dockerfiles.html): building small images in the first place
- [Storage &amp; Security](storage-security.html): hardening the container once it runs
- [CI/CD Security and Operations](../ci-cd/security-and-operations.html): protecting the pipeline that holds the signing identity
- [Cryptography](../../advanced/cryptography/): why a hash can stand in for 43 MB
