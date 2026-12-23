---
layout: docs
title: "Terraform: State & Modules"
description: "What state records and how to store, lock and change it safely, and how to write, version and test reusable modules."
permalink: /docs/technology/terraform/state-modules.html
---

**State** is Terraform's record of which real objects it manages. **Modules** are how you package configuration for reuse. Most serious Terraform accidents are state accidents, so this page starts there: what state holds, where to keep it, and how to rename, adopt or release resources without destroying them. The second half covers writing, versioning and testing modules. Everything here is current for Terraform 1.17 (December 2026), and version notes mark newer features.

## How State Works

Configuration says there should be an `aws_instance.web`. It does not say which of the machines in your account that is. State holds the answer: a JSON document mapping each resource address to a real object's ID and last-known attributes. A plan is therefore decided by which of three places a resource appears in.

<figure class="fig fig--wide">
<svg viewBox="0 0 760 352" role="img" aria-label="Six cases of a resource being present or absent in configuration, state and the real world, with the resulting plan: no change, create, destroy, recreate, invisible, forget">
  <text class="th" x="78" y="24" text-anchor="middle">Configuration</text>
  <text class="th" x="222" y="24" text-anchor="middle">State</text>
  <text class="th" x="366" y="24" text-anchor="middle">Real world</text>
  <text class="th" x="460" y="24">Plan</text>
  <path class="axis" d="M10 36H750"/>
  <path class="grid" d="M10 88H750M10 140H750M10 192H750M10 244H750M10 296H750"/>
  <path class="edge" d="M138 62H162M282 62H306"/>
  <path class="edge" d="M282 166H306M138 218H162"/>
  <rect class="w1" x="18" y="46" width="120" height="32" rx="6"/><text class="tm" x="78" y="66" text-anchor="middle">web</text>
  <rect class="w2" x="162" y="46" width="120" height="32" rx="6"/><text class="tm" x="222" y="66" text-anchor="middle">web = i-0abc</text>
  <rect class="w3" x="306" y="46" width="120" height="32" rx="6"/><text class="tm" x="366" y="66" text-anchor="middle">i-0abc</text>
  <text x="460" y="59">No change, or update/replace</text><text class="t2" x="460" y="77">if the arguments differ</text>
  <rect class="w1" x="18" y="98" width="120" height="32" rx="6"/><text class="tm" x="78" y="118" text-anchor="middle">api</text>
  <text x="460" y="111">Create</text><text class="t2" x="460" y="129">new block, nothing recorded yet</text>
  <rect class="w2" x="162" y="150" width="120" height="32" rx="6"/><text class="tm" x="222" y="170" text-anchor="middle">old = i-0def</text>
  <rect class="w3" x="306" y="150" width="120" height="32" rx="6"/><text class="tm" x="366" y="170" text-anchor="middle">i-0def</text>
  <text x="460" y="163">Destroy</text><text class="t2" x="460" y="181">the block was deleted, or renamed</text>
  <rect class="w1" x="18" y="202" width="120" height="32" rx="6"/><text class="tm" x="78" y="222" text-anchor="middle">job</text>
  <rect class="w2" x="162" y="202" width="120" height="32" rx="6"/><text class="tm" x="222" y="222" text-anchor="middle">job = i-0fed</text>
  <text x="460" y="215">Create again</text><text class="t2" x="460" y="233">deleted by hand; refresh noticed</text>
  <rect class="w3" x="306" y="254" width="120" height="32" rx="6"/><text class="tm" x="366" y="274" text-anchor="middle">i-0123</text>
  <text x="460" y="267">Nothing: Terraform cannot see it</text><text class="t2" x="460" y="285">created by hand; import to adopt</text>
  <rect class="w2" x="162" y="306" width="120" height="32" rx="6"/><text class="tm" x="222" y="326" text-anchor="middle">tmp = i-0456</text>
  <text x="460" y="319">Nothing to destroy</text><text class="t2" x="460" y="337">gone from both; the entry is dropped</text>
</svg>
<figcaption>State decides ownership. The third and fifth rows are the ones that hurt: renaming a block looks exactly like deleting it, and losing a state entry turns a managed object into an invisible one.</figcaption>
</figure>

Before comparing, Terraform **refreshes**: it asks each provider for the current attributes of every object in state, so that changes made by hand (*drift*) appear in the plan.

### What the State File Contains

| Field | Purpose |
|-------|---------|
| `resources[].instances[]` | Resource address → provider object ID and all known attributes |
| Dependencies | Recorded per instance, so Terraform can destroy in the right order even after the configuration that declared the dependency is gone |
| `outputs` | Root-module output values (readable by other configurations) |
| `serial` | Incremented on every write; backends reject stale writes |
| `lineage` | UUID fixed when the state is created; prevents pushing one state over an unrelated one |
| `terraform_version`, provider schema versions | Used to upgrade state formats when tooling changes |

Two consequences follow. First, deleting a state entry makes Terraform *forget* an object, not destroy it. Second, **state contains every attribute providers return, including secrets**. Database passwords, generated keys, and tokens are stored in plaintext JSON unless kept out by the mechanisms in [Keeping Secrets Out of State](#keeping-secrets-out-of-state). Treat the state store as sensitive data.

Use `terraform plan -refresh-only` to see drift without proposing configuration changes, and `terraform apply -refresh-only` to accept the drifted values into state.

## Backends: Where State Lives

A **backend** determines where state is stored and whether it can be locked. The default `local` backend writes `terraform.tfstate` in the working directory, which is adequate only for experiments: it cannot be shared, has no locking, and is one `rm` away from loss.

A remote backend gives you four things: every engineer and CI runner sees the same state, a lock stops two applies running at once, old versions can be restored, and access goes through IAM and encryption at rest.

| Backend | Storage | Locking |
|---------|---------|---------|
| `s3` | Amazon S3 object | Native S3 lockfile (`use_lockfile`); DynamoDB table (deprecated) |
| `gcs` | Google Cloud Storage object | Built in |
| `azurerm` | Azure Blob Storage | Blob lease, built in |
| `cloud` block (HCP Terraform / Terraform Enterprise) | Managed | Built in, plus run queue, policy checks, and state history UI |
| `pg`, `consul`, `kubernetes`, `http` | Various | Backend-specific |

### S3 Backend with Native Locking

Since Terraform 1.11 the S3 backend can lock by writing a lock object next to the state file using S3 conditional writes, so no separate lock table is needed. DynamoDB-based locking (`dynamodb_table`) is **deprecated** and scheduled for removal in a future minor version; new configurations should use `use_lockfile`.

```hcl
terraform {
  required_version = ">= 1.11"

  backend "s3" {
    bucket       = "acme-terraform-state"
    key          = "prod/network/terraform.tfstate"
    region       = "us-east-1"
    encrypt      = true
    use_lockfile = true # writes prod/network/terraform.tfstate.tflock
  }
}
```

The role that runs Terraform needs `s3:GetObject`, `s3:PutObject` and `s3:DeleteObject` on the `.tflock` object as well as access to the state itself. OpenTofu supports the same argument since 1.10.

To migrate an existing DynamoDB-locked backend, set `use_lockfile = true` *alongside* `dynamodb_table` (both locks are acquired during the transition), run `terraform init -reconfigure`, and remove `dynamodb_table` once every user and pipeline runs a Terraform version that supports S3 locking.

```mermaid
sequenceDiagram
    participant A as Engineer A (apply)
    participant B as CI runner (apply)
    participant S3 as S3 bucket
    A->>S3: PUT state.tflock (If-None-Match: *)
    S3-->>A: 200 OK, lock acquired
    B->>S3: PUT state.tflock (If-None-Match: *)
    S3-->>B: 412 Precondition Failed, lock held
    Note over B: Error acquiring the state lock (retries up to -lock-timeout)
    A->>S3: GET state, plan and apply, PUT state (serial + 1)
    A->>S3: DELETE state.tflock
    B->>S3: PUT state.tflock (If-None-Match: *)
    S3-->>B: 200 OK, lock acquired
```

If a process dies while holding a lock, release it with `terraform force-unlock <LOCK_ID>`, but only after confirming no run is still in progress.

### Bootstrapping the State Bucket

The bucket that stores state must exist before any configuration can use it, so it is created by a small bootstrap configuration applied with local state, which is then optionally migrated into the bucket it created:

```hcl
resource "aws_s3_bucket" "state" {
  bucket = "acme-terraform-state"

  lifecycle {
    prevent_destroy = true
  }
}

resource "aws_s3_bucket_versioning" "state" {
  bucket = aws_s3_bucket.state.id
  versioning_configuration {
    status = "Enabled" # every state write is recoverable
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "state" {
  bucket = aws_s3_bucket.state.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "aws:kms"
    }
  }
}

resource "aws_s3_bucket_public_access_block" "state" {
  bucket                  = aws_s3_bucket.state.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}
```

After the first apply, add a `backend "s3"` block and run `terraform init -migrate-state` to copy the local state into the bucket.

### Backend Configuration Rules

- **No variables or expressions in `backend` blocks.** Terraform initializes the backend before it evaluates variables. (OpenTofu 1.8 and later allow variables and locals here if their values are known at `init`.) Supply environment-specific values with *partial configuration*: `terraform init -backend-config=backends/prod.s3.tfbackend`.
- **One state per blast radius.** Split state by environment and by component (network, data, compute) so a bad apply or a corrupted file affects one slice, plans stay fast, and IAM can restrict who may write production networking.
- **Never commit state to Git.** Add `*.tfstate`, `*.tfstate.*`, and `.terraform/` to `.gitignore`. Do commit `.terraform.lock.hcl`, the provider dependency lock file.

## Changing State Safely

Renaming a resource, moving it into a module, adopting something created by hand, or handing something to another tool all change which address owns which object. Unless you say so, a renamed resource looks like "destroy the old address, create the new one".

Prefer **configuration blocks**. They sit in `.tf` files, are reviewed like code, appear in the plan, and take effect during apply with everything else. The **CLI state commands** change state immediately, with no plan and no review, so keep them for one-off repairs.

| Goal | Config-driven block | CLI equivalent |
|------|--------------------|----------------|
| Rename or move a resource / module | `moved { from, to }` (1.1) | `terraform state mv` |
| Adopt an existing remote object | `import { to, id }` (1.5; `for_each` in 1.7; allowed inside modules in 1.16) | `terraform import` |
| Stop managing an object without destroying it | `removed { from; lifecycle { destroy = false } }` (1.7) | `terraform state rm` |
| Inspect state | none | `terraform state list`, `terraform state show [-json]` |
| Back up / restore raw state | none | `terraform state pull` / `terraform state push` |
| Force re-creation | none | `terraform apply -replace=ADDRESS` (replaces the deprecated `taint`) |

### Renaming and Moving: `moved`

```hcl
# The resource used to be declared at the root as aws_instance.web
moved {
  from = aws_instance.web
  to   = module.webserver.aws_instance.main
}
```

The plan reports the object as moved, not replaced. Since 1.8, `moved` also works between *different* resource types where the provider supports it, for example from `aws_security_group_rule` to `aws_vpc_security_group_ingress_rule`.

Module authors should leave `moved` blocks in place for at least one major version so that every caller's state is upgraded; removing them early turns the move back into a destroy-and-create for anyone who skipped a version.

### Adopting Existing Resources: `import`

```hcl
import {
  to = aws_s3_bucket.data
  id = "acme-legacy-data"
}
```

Running `terraform plan -generate-config-out=generated.tf` writes starter HCL for any import target that has no resource block yet. Review and tidy the generated code, which spells out every attribute including defaults, then apply. After the import succeeds the `import` block can be deleted or kept as documentation. Importing many objects is a `for_each` over a map:

```hcl
import {
  for_each = var.legacy_buckets # map: logical name => bucket name
  to       = aws_s3_bucket.legacy[each.key]
  id       = each.value
}
```

If you do not have a list of IDs, [`terraform query`](advanced.html#finding-unmanaged-resources-terraform-query) can ask the provider for one.

### Releasing Ownership: `removed`

```hcl
removed {
  from = aws_s3_bucket.archive

  lifecycle {
    destroy = false # forget the object, leave it running
  }
}
```

With `destroy = false` the bucket is dropped from state but continues to exist; without it (the default is `destroy = true`) Terraform destroys the object. This is the reviewable replacement for `terraform state rm`.

### Rules for Manual State Surgery

- Run `terraform state pull > backup.tfstate` before any CLI state command; with a versioned bucket you also have the previous object versions.
- Do not edit the JSON by hand. If you must, bump `serial` and push with `terraform state push`, which refuses writes with a lower serial or different lineage unless forced.
- After any change, `terraform plan` should show **no changes** for the affected resources. Anything else means configuration and state disagree.

## Keeping Secrets Out of State

Because state stores every attribute, a password passed to `aws_db_instance.password` ends up in plaintext in the state file (and in plan files). Marking a variable `sensitive = true` only redacts it from CLI output, so it is still persisted. Newer language features avoid storing it at all:

| Mechanism | Since | Effect |
|-----------|-------|--------|
| `sensitive = true` on variables and outputs | Variables since 0.14 | Redacted in plan/apply output; **still stored** in state |
| Ephemeral input variables and outputs (`ephemeral = true`) | 1.10 | Value available during a run, never written to state or plan files |
| `ephemeral` resource blocks | 1.10 | Read a value (e.g. a secret from AWS Secrets Manager or Vault) for the duration of a run only |
| Write-only arguments (conventionally suffixed `_wo`, e.g. `password_wo`) | 1.11 | Provider receives the value; Terraform never stores it. Paired with a `*_wo_version` argument that you bump to trigger rotation |

```hcl
ephemeral "aws_secretsmanager_secret_version" "db" {
  secret_id = "prod/db/master"
}

resource "aws_db_instance" "main" {
  # ...
  password_wo         = ephemeral.aws_secretsmanager_secret_version.db.secret_string
  password_wo_version = 2 # increment to push a new password
}
```

[Advanced Topics](advanced.html#ephemeral-values-and-write-only-arguments) explains how these work and where the value can still leak. Write-only support is added argument by argument, so check the provider documentation. OpenTofu has supported all of this since 1.11.

### Encrypting state with OpenTofu

A backend such as S3 encrypts state at rest, but anyone who can read the object reads the plaintext. OpenTofu (since 1.7) can encrypt state and plan files on the client, so the backend only ever holds ciphertext:

```hcl
terraform {
  encryption {
    key_provider "aws_kms" "main" {
      kms_key_id = "alias/tofu-state"
      region     = "us-east-1"
      key_spec   = "AES_256"
    }

    method "aes_gcm" "main" {
      keys = key_provider.aws_kms.main
    }

    state {
      method = method.aes_gcm.main
    }

    plan {
      method = method.aes_gcm.main
    }
  }
}
```

Other key providers include GCP KMS, OpenBao and a passphrase (`pbkdf2`). To convert existing state, add an `unencrypted` method in a `fallback` block for one apply, then remove it. Back up the key: without it the state cannot be read. Terraform has no equivalent, and a Terraform binary cannot read state encrypted this way.

## Workspaces

A **CLI workspace** is a named, separate state instance for the same configuration and backend. Every configuration starts in `default`.

```bash
terraform workspace new staging      # create and switch
terraform workspace select prod      # switch
terraform workspace list             # -json output since 1.16
terraform workspace show             # print current
```

With the S3 backend, non-default workspaces are stored under `env:/<workspace>/<key>` (the prefix is set by `workspace_key_prefix`). The current name is available as `terraform.workspace`:

```hcl
locals {
  instance_types = {
    dev     = "t3.micro"
    staging = "t3.small"
    prod    = "m7i.large"
  }
  # Indexing fails with "Invalid index" in an unexpected workspace,
  # which doubles as a guard against typos like `terraform workspace new prdo`.
  instance_type = local.instance_types[terraform.workspace]
}

resource "aws_s3_bucket" "data" {
  bucket = "${var.project}-${terraform.workspace}-data"
}
```

### Workspaces vs. Separate Root Modules

HashiCorp's own guidance is that CLI workspaces suit *temporary or near-identical* copies of infrastructure (a feature-branch environment, a load-test replica) and are **not** appropriate when environments need separate credentials, access controls, or meaningfully different configuration. Every workspace shares one backend and one set of credentials, and nothing on screen shows which workspace an `apply` targets.

| | CLI workspaces | Directory per environment | HCP Terraform workspaces |
|---|---|---|---|
| Configuration | Identical for all | Can differ; share code via modules | One config per workspace (or VCS path) |
| State isolation | Same backend, different key | Separate backends possible | Fully separate |
| Credentials / access control | Shared | Per directory / pipeline | Per workspace, with RBAC |
| Visibility of target env | Hidden (`terraform workspace show`) | Explicit in path | Explicit in UI and runs |
| Good for | Ephemeral or near-identical copies | Long-lived environments (dev/staging/prod) | Teams using HCP Terraform |

A common production layout is a directory per environment that calls shared modules:

```
infra/
├── modules/
│   ├── network/
│   └── service/
└── envs/
    ├── dev/      # main.tf calls ../../modules/*, backend key dev/...
    ├── staging/
    └── prod/     # separate backend, stricter IAM role
```

Note that *HCP Terraform workspaces* are a different concept from CLI workspaces: each one is a separate unit with its own state, variables, permissions, and run history, closer to the "directory per environment" column.

## Outputs and Sharing Data Between Configurations

**Outputs** expose values from a module. In a child module they are the module's return values; in a root module they are printed after `apply`, queryable with `terraform output [-json]`, and stored in state where other configurations can read them.

```hcl
output "private_subnet_ids" {
  description = "Private subnet IDs, one per AZ"
  value       = aws_subnet.private[*].id
}

output "db_endpoint" {
  description = "Writer endpoint of the primary database"
  value       = aws_db_instance.main.endpoint
  sensitive   = true # redacted in CLI output, still stored in state
}
```

Splitting infrastructure into several states (network, data, services) means later layers need values from earlier ones. The options, from tightest to loosest coupling:

| Method | How | Trade-off |
|--------|-----|-----------|
| `terraform_remote_state` data source | Reads the other configuration's root outputs from its backend | Simple, but the reader needs access to the **entire** state file (including its secrets) and is coupled to the producer's backend layout |
| Published values | Producer writes values to SSM Parameter Store, Consul, etc.; consumer reads with a data source | Consumer needs only read access to specific keys; producer can change backends freely |
| Provider data sources | Look up the object directly (`data "aws_vpc"` filtered by tag) | No coupling to Terraform at all; depends on consistent tagging |
| HCP Terraform `tfe_outputs` | Reads outputs only, not the full state | Requires HCP Terraform / Enterprise |

```hcl
data "terraform_remote_state" "network" {
  backend = "s3"
  config = {
    bucket = "acme-terraform-state"
    key    = "prod/network/terraform.tfstate"
    region = "us-east-1"
  }
}

resource "aws_instance" "app" {
  # ...
  subnet_id = data.terraform_remote_state.network.outputs.private_subnet_ids[0]
}
```

Within one team, `terraform_remote_state` is fine. Across a team boundary, publish values or look objects up by tag, so that reading a VPC ID does not also grant access to another team's secrets.

## Modules

A **module** is any directory of `.tf` files. The directory where you run Terraform is the **root module**; modules it calls with `module` blocks are **child modules**. A module behaves like a function: input variables are parameters, resources are the body, outputs are return values, and its internals are not addressable from outside.

### Why and When to Modularize

Modules pay off when the same pattern is deployed more than once (a service with its load balancer, alarms, and IAM role; a standard VPC) or when a platform team wants to encode guardrails, such as encryption on and public access off, so consumers cannot forget them. They cost indirection: every extra layer is another interface to version and another place to look during an incident.

- Extract a module when a pattern is genuinely reused or needs enforced defaults, not preemptively.
- Keep module trees shallow (root → a layer of composable modules), and prefer composition (passing one module's outputs into another at the root) over modules that call modules that call modules.
- A module that wraps a single resource and passes every argument through adds nothing; call the resource directly.

### Module Structure

```
modules/webserver/
├── main.tf        # resources
├── variables.tf   # inputs, with types, descriptions, validation
├── outputs.tf     # outputs
├── versions.tf    # required_version and required_providers
├── README.md      # usage; terraform-docs can generate the inputs/outputs tables
└── tests/
    └── webserver.tftest.hcl
```

**variables.tf**: type every input, describe it, and validate what you can:

```hcl
variable "name" {
  type        = string
  description = "Name tag and prefix for all resources"

  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{2,30}$", var.name))
    error_message = "name must be 3-31 chars: lowercase letters, digits, hyphens."
  }
}

variable "instance_type" {
  type        = string
  description = "EC2 instance type"
  default     = "t3.micro"
}

variable "scaling" {
  description = "Auto Scaling settings"
  type = object({
    min     = number
    max     = number
    desired = optional(number) # optional attributes since 1.3
  })
  default = { min = 1, max = 2 }
}
```

**main.tf**: resources use the inputs:

```hcl
data "aws_ami" "al2023" {
  most_recent = true
  owners      = ["amazon"]
  filter {
    name   = "name"
    values = ["al2023-ami-*-x86_64"]
  }
}

resource "aws_instance" "web" {
  ami           = data.aws_ami.al2023.id
  instance_type = var.instance_type
  tags          = { Name = var.name }
}
```

**outputs.tf** and **versions.tf**:

```hcl
output "public_ip" {
  description = "Public IP of the web server"
  value       = aws_instance.web.public_ip
}
```

```hcl
terraform {
  required_version = ">= 1.7"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = ">= 5.0" # modules set a floor; root modules pin
    }
  }
}
```

A reusable module should declare the providers it needs but **not** contain `provider` blocks; configuration (region, credentials, assumed role) belongs to the root module and is inherited or passed explicitly.

### Calling Modules

```hcl
module "web" {
  source   = "./modules/webserver"
  for_each = { prod = "m7i.large", canary = "t3.small" } # module for_each since 0.13

  name          = "web-${each.key}"
  instance_type = each.value
}

# A module aliased to another region via an explicit provider mapping
module "web_dr" {
  source    = "./modules/webserver"
  providers = { aws = aws.us_west_2 }
  name      = "web-dr"
}

output "prod_ip" {
  value = module.web["prod"].public_ip
}
```

`count`, `for_each`, `depends_on`, and `providers` all work on `module` blocks. Referencing `module.web["prod"].public_ip` only exposes what the module declares as outputs.

### How Modules Compose

A root module wires child modules together, passing one module's outputs as another's inputs. Terraform builds a single dependency graph across all of them, so `module.compute` waits for the specific network values it references, not the whole network module.

```mermaid
flowchart TB
    Root["Root module<br/>(envs/prod)"]
    Root --> Net["module.network<br/>VPC, subnets, NAT"]
    Root --> DB["module.database<br/>RDS, subnet group"]
    Root --> Comp["module.compute<br/>ALB, ASG, IAM role"]
    Net -->|"vpc_id, private_subnet_ids"| Comp
    Net -->|"private_subnet_ids"| DB
    DB -->|"endpoint, security_group_id"| Comp
```

### Module Sources and Versioning

| Source | `source` value | Versioning |
|--------|---------------|------------|
| Local path | `"./modules/vpc"` | Versioned with the calling repo |
| Public Terraform Registry | `"terraform-aws-modules/vpc/aws"` | `version = "~> 6.0"` |
| Private registry (HCP Terraform) | `"app.terraform.io/acme/vpc/aws"` | `version` constraint |
| Git (any host) | `"git::https://github.com/acme/tf-modules.git//vpc?ref=v1.4.0"` | Tag or commit in `ref` |
| GitHub shorthand | `"github.com/acme/tf-modules//vpc?ref=v1.4.0"` | Tag or commit in `ref` |
| S3 / GCS archive | `"s3::https://s3.amazonaws.com/acme-modules/vpc-1.4.0.zip"` | Encoded in the object key |

Since Terraform 1.15 (OpenTofu 1.8), `source` and `version` may use variables and locals whose values are known at `init`. The `version` argument only works for registry sources; for Git sources pin with `?ref=`, ideally to a tag or full commit SHA. The `//subdir` syntax selects a directory within a repository. Run `terraform init -upgrade` to pick up newer versions allowed by a constraint.

```hcl
module "vpc" {
  source  = "terraform-aws-modules/vpc/aws"
  version = "~> 6.0" # any 6.x, never 7.0

  name            = "prod"
  cidr            = "10.0.0.0/16"
  azs             = ["us-east-1a", "us-east-1b", "us-east-1c"]
  private_subnets = ["10.0.1.0/24", "10.0.2.0/24", "10.0.3.0/24"]
  public_subnets  = ["10.0.101.0/24", "10.0.102.0/24", "10.0.103.0/24"]
}
```

Before adopting a community module, read its inputs and code, check release cadence and open issues, and confirm its provider constraints match yours. Well-maintained modules (the `terraform-aws-modules` collection, for example) save substantial effort; abandoned ones inherit their bugs into your infrastructure.

Module authors should follow semantic versioning: a removed variable, a renamed output, or a change that forces resource replacement is a **major** version, and address changes inside the module should ship with `moved` blocks.

### Testing Modules

`terraform test` (since 1.6) runs `*.tftest.hcl` files, each a sequence of `run` blocks that plan or apply the module and assert on the result. With `command = plan` and mocked providers (since 1.7) tests run without cloud credentials; with `command = apply` they create real infrastructure and destroy it afterwards.

```hcl
# tests/webserver.tftest.hcl
mock_provider "aws" {
  mock_data "aws_ami" {
    defaults = { id = "ami-0123456789abcdef0" }
  }
}

variables {
  name = "web-test"
}

run "uses_default_instance_type" {
  command = plan

  assert {
    condition     = aws_instance.web.instance_type == "t3.micro"
    error_message = "default instance type should be t3.micro"
  }
}

run "rejects_bad_names" {
  command = plan
  variables {
    name = "Bad_Name"
  }
  expect_failures = [var.name]
}
```

See [Enterprise Patterns](patterns.html) for testing levels beyond the module (integration tests, policy checks).

## Common Pitfalls

| Pitfall | Consequence | Remedy |
|---------|-------------|--------|
| State committed to Git | Secrets leaked in history; merge conflicts corrupt state | Remote backend; ignore `*.tfstate*` |
| No locking | Two applies at once overwrite each other's state | `use_lockfile = true` (S3) or a backend with built-in locking |
| Unversioned state bucket | A bad write or deletion is unrecoverable | Enable bucket versioning |
| Renaming without `moved` | Plan destroys and re-creates the resource | Add a `moved` block |
| Unpinned module versions | An upstream release silently changes infrastructure | Registry `version` constraints, Git `?ref=` |
| Deep module nesting | Every change touches several layers and releases | Modularize reused patterns only; compose at the root |

## See also

- [Core Concepts](core-concepts.html): HCL, providers, and how a plan is computed
- [Enterprise Patterns](patterns.html): dividing state between teams, CI/CD, and policy
- [Advanced Topics](advanced.html): ephemeral values, troubleshooting, and dependency cycles
