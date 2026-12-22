---
layout: docs
title: "Terraform: Core Concepts"
description: "How to write Terraform configuration, read a plan, and predict what will be created, changed, replaced or destroyed, and in what order."
permalink: /docs/technology/terraform/core-concepts.html
---

By the end of this page you should be able to read a Terraform configuration, predict what `plan` will say about a change to it, and spot the plans that would hurt. Examples target Terraform 1.17 and AWS provider 6.x, and unless a note says otherwise they work unchanged with OpenTofu (`tofu` in place of `terraform`).

Terraform is a single binary. Install it from HashiCorp's packages, or with a version manager such as `tfenv` or `mise` so that each repository can pin its own version in a committed `.terraform-version` or `mise.toml` file. `terraform-ls`, or the official VS Code extension built on it, adds completion and go-to-definition.

## Declarative configuration

Terraform is **declarative**. You write down the end state you want, not the steps to reach it.

| Imperative script | Terraform configuration |
|-------------------|-------------------------|
| "Create a VPC, then a subnet, then an instance; if the subnet exists, skip it..." | "There is a VPC, a subnet in it, and an instance in the subnet" |
| You choose the order | Terraform works out the order from references |
| A re-run may create duplicates unless every step checks first | Re-running is idempotent: no change means an empty plan |
| After a partial failure, only the script's logs record what happened | State records exactly which objects were created |

The price of this model is that Terraform only knows about objects recorded in its state. Anything created outside Terraform is invisible to it until you [import it](state-modules.html#adopting-existing-resources-import), and changes made by hand to objects it does manage show up as **drift**.

## Configuration structure

A **root module** is the directory you run Terraform in. Terraform loads every `*.tf` file in that directory as a single configuration. File names don't affect behavior. By convention, code is split into `main.tf`, `variables.tf`, `outputs.tf`, `providers.tf` (or `versions.tf`), plus files named after what they contain (`network.tf`, `iam.tf`, and so on). Subdirectories are not loaded automatically. They become **modules** only when a `module` block calls them.

HCL is built from **blocks** (a type, zero or more labels, and a body), **arguments** (`name = expression`), and **expressions**. The block types you will meet:

| Block | Purpose |
|-------|---------|
| `terraform { }` | Settings for Terraform itself: required version, required providers, backend |
| `provider "aws" { }` | Configures a provider (region, credentials, default tags) |
| `resource "type" "name" { }` | An infrastructure object Terraform creates and manages |
| `data "type" "name" { }` | A read-only lookup of something that already exists |
| `ephemeral "type" "name" { }` | A short-lived value (such as a token or generated password) that is never written to plan or state (1.10+) |
| `variable "name" { }` | An input to the module |
| `locals { }` | Named intermediate values |
| `output "name" { }` | A value exposed to the caller or CLI |
| `module "name" { }` | Calls a child module |
| `moved`, `import`, `removed` | Refactor, adopt, or forget objects through code review (see [State & Modules](state-modules.html#changing-state-safely)) |
| `check "name" { }` | Assertions that warn without blocking the apply |
| `action "type" "name" { }` | A provider operation outside create, update and delete (Terraform 1.14+; see [Actions](advanced.html#actions)) |

Every resource has an **address**, `<type>.<name>`, such as `aws_s3_bucket.logs`. Resources inside modules or loops get extra parts: `module.net.aws_subnet.private["a"]`. Addresses are how you refer to objects in expressions, in the CLI (`terraform state show ADDRESS`), and in the plan output.

### A minimal configuration

```hcl
terraform {
  required_version = ">= 1.10"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}

provider "aws" {
  region = "us-east-1" # credentials come from the environment, never from this file

  default_tags {
    tags = { ManagedBy = "terraform" }
  }
}

resource "aws_s3_bucket" "logs" {
  bucket_prefix = "app-logs-" # AWS appends a unique suffix; bucket names are global
}

resource "aws_s3_bucket_versioning" "logs" {
  bucket = aws_s3_bucket.logs.id # reference: creates an implicit dependency

  versioning_configuration {
    status = "Enabled"
  }
}
```

Since AWS provider v4, S3 bucket settings such as versioning, encryption, lifecycle rules, and policy are separate resources. They are no longer nested blocks inside `aws_s3_bucket`. Many large providers have been reorganized the same way, so each resource maps to a single API object.

## The core workflow

| Command | What it does |
|---------|--------------|
| `terraform init` | Configures the backend, downloads providers and modules into `.terraform/`, and writes or verifies `.terraform.lock.hcl`. Safe to re-run; run it again after changing providers, modules, or the backend. |
| `terraform fmt` | Rewrites files to canonical style (`-check -recursive` in CI) |
| `terraform validate` | Checks syntax, types, and references without calling any cloud API |
| `terraform plan` | Refreshes state and computes the proposed changes. `-out=tfplan` saves the plan so that exactly this plan can be applied later. |
| `terraform apply` | Executes a plan: a freshly computed one after a confirmation prompt, or a saved `tfplan` with no prompt |
| `terraform destroy` | Plans and applies the deletion of everything in state (the same as `apply -destroy`) |

In automation, always use a saved plan: `plan -out=tfplan` in one step and `apply tfplan` in a later one. Terraform refuses to apply a saved plan if state has changed since the plan was made, so the change a reviewer approved is exactly the change that runs.

## How a plan is computed

`terraform plan` runs in three phases:

1. **Refresh.** For every resource in state, the provider reads the real object and Terraform updates its in-memory copy of state. This is how out-of-band changes (drift) are found.
2. **Diff.** For every resource in configuration, Terraform compares the configured arguments with the refreshed state. The provider decides whether each difference can be applied in place or needs the object replaced. For example, changing an EC2 instance's `ami` forces replacement, while changing `instance_type` is an in-place update. "In place" does not mean harmless: that one stops and starts the machine.
3. **Order.** The resulting actions are placed on the dependency graph.

Each resource ends up with one action:

| Symbol | Action | Meaning |
|--------|--------|---------|
| `+` | create | In configuration, not in state |
| `~` | update in-place | Exists; some arguments differ and can be changed on the live object |
| `-/+` | replace (destroy first) | A change that forces a new object; the old object is deleted before the new one is created |
| `+/-` | replace (create first) | As above, with `create_before_destroy = true` |
| `-` | destroy | In state, no longer in configuration |
| `<=` | read | A data source that can only be read during apply because it depends on unknown values |
| (none) | no-op | Nothing to do |

Here is what a replacement looks like. The line to look for is `# forces replacement`: it names the argument that is costing you the object.

```text
  # aws_instance.web must be replaced
-/+ resource "aws_instance" "web" {
      ~ ami           = "ami-0aaa1111bbbb2222c" -> "ami-0ddd3333eeee4444f" # forces replacement
      ~ id            = "i-0abc123def4567890" -> (known after apply)
      ~ private_ip    = "10.0.1.17" -> (known after apply)
        instance_type = "t3.micro"
        # (unchanged attributes hidden)
    }

  # aws_route53_record.web will be updated in-place
  ~ resource "aws_route53_record" "web" {
        name    = "web.internal.example.com"
      ~ records = ["10.0.1.17"] -> (known after apply)
    }

Plan: 1 to add, 1 to change, 1 to destroy.
```

A replacement counts once under "add" and once under "destroy". So a plan that reports anything to destroy when you expected none deserves a second look.

Values that won't be known until apply, such as an ID assigned by the cloud, appear as `(known after apply)`. Three options change the refresh phase:

- `terraform plan -refresh-only` shows drift only and proposes updating state to match reality without touching infrastructure. It replaces the deprecated `terraform refresh` command.
- `terraform plan -refresh=false` skips the refresh phase. It is faster, but it cannot see drift.
- `terraform plan -minimal-refresh` (1.17) plans from recorded state first, then refreshes only the objects that plan would change. It is a middle ground for large states, blind to drift in everything else.

## The dependency graph

Terraform builds a directed acyclic graph (DAG) of resources, data sources, and modules. A reference such as `aws_subnet.app.id` adds an edge automatically. When a dependency can't be expressed as a reference, for example an IAM policy that must exist before a Lambda function is invoked, `depends_on` adds the edge explicitly.

On `apply`, Terraform walks the graph and runs any operation whose prerequisites are complete, up to 10 at a time by default (`-parallelism=N`). Creates and updates run dependency first, and destroys run in the opposite order. A replacement is both, which is where the ordering becomes interesting. Try it on a small web server:

{% include lab.html id="terraform-plan" title="Plan and apply" caption="Edit the blocks and compare with what is already in state. Start with a new AMI and note how long the web server is gone, then turn on create_before_destroy. Next, set the AMI back to unchanged, turn the option off, and rename the security group. The ordering rules were checked against Terraform 1.17.3 and OpenTofu 1.13; the durations are illustrative." %}

What to take from it:

- **Changes cascade through unknown values.** A new subnet means a new `subnet_id`, which forces a new instance, which has a new private IP, which updates the DNS record. One edited line became four operations.
- **The default replacement order has a gap.** Destroy first, then create, leaves nothing running in between. `create_before_destroy` closes the gap, and the old object is removed only after everything that pointed at it has moved over.
- **A correct plan can still fail to apply.** Terraform orders operations by references in your configuration, but the cloud has rules of its own. AWS refuses to delete a security group that is attached to a running instance, so replacing the group with the default order stalls until it times out. The AWS provider documentation recommends `create_before_destroy` on security groups for this reason.
- **`create_before_destroy` spreads.** Every dependency of a resource that has it inherits it, because otherwise the order would be circular. The setting is also remembered in state. If you delete such a resource's block in the same change that replaces one of its dependencies, apply stops with `Error: Cycle`. Split that into two changes.

A true cycle, such as two security groups whose inline rules reference each other, is an error before anything runs. [Advanced Topics](advanced.html#dependency-cycles) shows how to break one.

`terraform graph` prints the graph in DOT format for Graphviz, and since 1.16 as Mermaid with `-format=mermaid`.

## Providers

A provider is a plugin binary that implements resources, data sources, and, in newer protocol versions, ephemeral resources, functions, list resources, and actions for one API. Terraform starts the provider as a subprocess during each run and communicates with it over gRPC.

### Source addresses and version constraints

Each provider is identified by a **source address** in the form `[hostname/]namespace/type`. The hostname defaults to the public registry, so `hashicorp/aws` means `registry.terraform.io/hashicorp/aws` (or `registry.opentofu.org/hashicorp/aws` under OpenTofu). Version constraints use these operators:

| Constraint | Allows | Typical use |
|------------|--------|-------------|
| `"= 6.12.0"` | Exactly that version | Rarely needed; the lock file already pins exact versions |
| `"~> 6.0"` | `>= 6.0, < 7.0` | Root modules: accept minor releases, block the next major release |
| `"~> 6.12.0"` | `>= 6.12.0, < 6.13.0` | Patch releases only |
| `">= 5.0, < 7.0"` | A range | Reusable modules: declare the widest range you actually test |

Reusable modules should declare minimum versions. The root module decides the exact version.

### The dependency lock file

`terraform init` records the exact version and package checksums of every selected provider in `.terraform.lock.hcl`. **Commit this file.** It makes every machine and CI runner install byte-for-byte the same provider. `terraform init -upgrade` moves providers to the newest version the constraints allow. If your team uses several operating systems, run `terraform providers lock -platform=linux_amd64 -platform=linux_arm64 -platform=darwin_arm64` so the lock file holds checksums for every platform.

### Configuration, aliases, and authentication

```hcl
provider "aws" {
  region = "us-east-1"
}

# A second configuration of the same provider, selected with `provider = aws.replica`
provider "aws" {
  alias  = "replica"
  region = "eu-west-1"

  assume_role {
    role_arn = "arn:aws:iam::111122223333:role/terraform-deployer"
  }
}

resource "aws_s3_bucket" "replica" {
  provider      = aws.replica
  bucket_prefix = "replica-"
}
```

AWS provider 6.0 (June 2025) added a per-resource `region` argument to most AWS resources. Placing the same account's resources in several regions no longer needs one alias per region: `region = "eu-west-1"` on the resource is enough. Aliases are still the way to target a different account or role.

Never put credentials in `.tf` files. They end up in version control and often in state. Preferred sources, from best to worst:

| Source | Where it fits |
|--------|---------------|
| Workload identity / OIDC federation (GitHub Actions, GitLab, HCP Terraform dynamic credentials) | CI/CD: short-lived credentials, no stored secret |
| Instance or pod roles (EC2 instance profile, EKS Pod Identity, GKE/AKS workload identity) | Runners inside the cloud |
| SSO / CLI login sessions (`aws sso login`, `gcloud auth application-default login`, `az login`) | Engineers' workstations |
| Static access keys in environment variables | Last resort; rotate them and scope them tightly |

## Resources and data sources

A `resource` block means Terraform owns the object's lifecycle. A `data` block reads something Terraform does not manage, such as an AMI ID, an existing VPC, or the current account ID, and makes its attributes available to other blocks:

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
  instance_type = "t3.micro"
}
```

Data sources are read during plan whenever their arguments are known. If an argument depends on a value that won't exist until apply, the read is deferred to apply time (`<=` in the plan).

## Meta-arguments

Meta-arguments are handled by Terraform itself, not by the provider, and work on every resource type.

### `count` and `for_each`

Both create several instances from one block. The difference is how instances are addressed:

| | `count = N` | `for_each = map or set` |
|---|---|---|
| Instance address | `aws_subnet.private[0]` | `aws_subnet.private["us-east-1a"]` |
| Removing a middle element | Shifts every later index, so those instances are replaced | Affects only that key |
| Best for | "0 or 1" toggles (`count = var.enabled ? 1 : 0`), identical copies | Almost everything else |

<figure class="fig fig--wide">
<svg viewBox="0 0 760 320" role="img" aria-label="Removing subnet b from a list of three. With count, index 1 is replaced and index 2 destroyed. With for_each only the instance with key b is destroyed">
  <text class="th" x="10" y="22">count: identity is the position</text>
  <text class="th" x="400" y="22">for_each: identity is the key</text>
  <text class="t2" x="110" y="48">before</text><text class="t2" x="236" y="48">after removing b</text>
  <text class="t2" x="500" y="48">before</text><text class="t2" x="626" y="48">after removing b</text>
  <text class="tm" x="10" y="85">[0]</text><text class="tm" x="10" y="145">[1]</text><text class="tm" x="10" y="205">[2]</text>
  <rect class="box" x="60" y="60" width="126" height="40" rx="6"/><text class="tm" x="123" y="85" text-anchor="middle">a 10.0.1.0/24</text>
  <rect class="box" x="60" y="120" width="126" height="40" rx="6"/><text class="tm" x="123" y="145" text-anchor="middle">b 10.0.2.0/24</text>
  <rect class="box" x="60" y="180" width="126" height="40" rx="6"/><text class="tm" x="123" y="205" text-anchor="middle">c 10.0.3.0/24</text>
  <rect class="box" x="226" y="60" width="126" height="40" rx="6"/><text class="tm" x="289" y="85" text-anchor="middle">a 10.0.1.0/24</text>
  <rect class="w5" x="226" y="120" width="126" height="40" rx="6"/><text class="tm" x="289" y="145" text-anchor="middle">c 10.0.3.0/24</text>
  <rect class="w8" x="226" y="180" width="126" height="40" rx="6"/><text class="tm" x="289" y="205" text-anchor="middle">nothing</text>
  <path class="edge" d="M186 80H226M186 140H226M186 200H226"/>
  <text class="t2" x="10" y="250"><tspan class="tm">-/+ [1]</tspan> new cidr_block forces replacement</text>
  <text class="t2" x="10" y="272"><tspan class="tm">-   [2]</tspan> index no longer exists</text>
  <text class="th" x="10" y="304">1 to add, 2 to destroy</text>
  <text class="tm" x="400" y="85">["a"]</text><text class="tm" x="400" y="145">["b"]</text><text class="tm" x="400" y="205">["c"]</text>
  <rect class="box" x="456" y="60" width="126" height="40" rx="6"/><text class="tm" x="519" y="85" text-anchor="middle">a 10.0.1.0/24</text>
  <rect class="box" x="456" y="120" width="126" height="40" rx="6"/><text class="tm" x="519" y="145" text-anchor="middle">b 10.0.2.0/24</text>
  <rect class="box" x="456" y="180" width="126" height="40" rx="6"/><text class="tm" x="519" y="205" text-anchor="middle">c 10.0.3.0/24</text>
  <rect class="box" x="622" y="60" width="126" height="40" rx="6"/><text class="tm" x="685" y="85" text-anchor="middle">a 10.0.1.0/24</text>
  <rect class="w8" x="622" y="120" width="126" height="40" rx="6"/><text class="tm" x="685" y="145" text-anchor="middle">nothing</text>
  <rect class="box" x="622" y="180" width="126" height="40" rx="6"/><text class="tm" x="685" y="205" text-anchor="middle">c 10.0.3.0/24</text>
  <path class="edge" d="M582 80H622M582 140H622M582 200H622"/>
  <text class="t2" x="400" y="250"><tspan class="tm">-   ["b"]</tspan> key no longer exists</text>
  <text class="th" x="400" y="304">0 to add, 1 to destroy</text>
</svg>
<figcaption>The same edit, deleting the middle of three subnets. With <code>count</code>, subnet c is destroyed and rebuilt along with everything in it, and its replacement may be rejected for overlapping the old one, which has not gone yet.</figcaption>
</figure>

```hcl
variable "subnets" {
  type = map(object({ cidr = string, az = string }))
}

resource "aws_subnet" "private" {
  for_each = var.subnets

  vpc_id            = aws_vpc.main.id
  cidr_block        = each.value.cidr
  availability_zone = each.value.az
  tags              = { Name = "private-${each.key}" }
}
```

`for_each` keys must be known at plan time. A key computed from another resource's ID fails with "Invalid for_each argument". Build keys from input values instead.

### `depends_on` and `provider`

`depends_on = [aws_iam_role_policy.x]` adds a dependency edge that isn't visible from references. Use it sparingly, because it makes Terraform treat more values as unknown during planning. `provider = aws.replica` selects an aliased provider configuration.

### `lifecycle`

```hcl
resource "aws_lb_target_group" "app" {
  # ...

  lifecycle {
    create_before_destroy = true
    prevent_destroy       = false
    ignore_changes        = [tags["LastDeployedBy"]]
    replace_triggered_by  = [terraform_data.app_version]

    precondition {
      condition     = var.port > 1024
      error_message = "Application ports must be unprivileged."
    }
  }
}
```

| Option | Effect | Typical use |
|--------|--------|-------------|
| `create_before_destroy` | On replacement, build the new object before deleting the old one | Load balancers, certificates, launch templates; anything that must not have a gap |
| `prevent_destroy` | Any plan that would destroy the object fails | Production databases and buckets holding data |
| `ignore_changes` | Ignore differences in the listed attributes (or `all`) | Attributes changed by autoscalers or external tools |
| `replace_triggered_by` | Replace this resource when a referenced resource or attribute changes | Recreate instances when a config artifact changes |
| `precondition` / `postcondition` | Assertions checked before and after the object is planned or applied; a failure stops the run | Guarding assumptions about inputs or data-source results |
| `destroy = false` | Removing the resource from configuration forgets it (drops it from state) instead of deleting it | Handing an object over to another tool or stack (Terraform 1.16, OpenTofu 1.12) |

`prevent_destroy` only protects an object while its block stays in configuration. If you delete the block, the protection goes with it. Rely on provider-level safeguards such as `deletion_protection` on databases as well.

## Variables, locals, and outputs

### Input variables

```hcl
variable "environment" {
  type        = string
  description = "Deployment environment."

  validation {
    condition     = contains(["dev", "staging", "prod"], var.environment)
    error_message = "environment must be dev, staging, or prod."
  }
}

variable "instance_type" {
  type    = string
  default = "t3.micro"

  validation {
    # Since 1.9, validation may reference other variables and objects
    condition     = var.environment == "prod" || startswith(var.instance_type, "t3.")
    error_message = "Non-production environments are limited to t3 instance types."
  }
}

variable "db_password" {
  type      = string
  sensitive = true # redacted in CLI output, but on its own still stored in state
  ephemeral = true # 1.10+: never written to plan or state; usable only in ephemeral contexts
}
```

Types are `string`, `number`, `bool`, and the collection and structural types `list(T)`, `set(T)`, `map(T)`, `object({...})`, and `tuple([...])`. `object` attributes can be marked `optional(type, default)`, so callers need to pass only the fields they care about.

### Where variable values come from

Terraform loads values in this order, and a later source overrides an earlier one:

1. `default` in the `variable` block
2. `TF_VAR_<name>` environment variables
3. `terraform.tfvars`, then `terraform.tfvars.json`
4. `*.auto.tfvars` and `*.auto.tfvars.json`, in lexical filename order
5. `-var` and `-var-file` options, in the order they appear on the command line

A variable with no default and no value is required. Terraform prompts for it interactively, or fails when run with `-input=false`, which is what CI should use.

### Locals and outputs

`locals` name intermediate expressions so they are written once. `output` blocks expose values to the CLI (`terraform output -json`) and to calling modules. Outputs can be marked `sensitive` or `ephemeral`. See [State & Modules](state-modules.html#outputs-and-sharing-data-between-configurations) for how outputs are shared between configurations.

```hcl
locals {
  name_prefix = "${var.project}-${var.environment}"
  common_tags = { Project = var.project, Environment = var.environment }
}

output "bucket_arn" {
  value       = aws_s3_bucket.logs.arn
  description = "ARN of the log bucket."
}
```

## Expressions and functions

HCL expressions cover most of what configuration needs without a general-purpose language:

| Feature | Example |
|---------|---------|
| Interpolation and templates | `"${local.name_prefix}-web"`, `templatefile("user_data.sh.tftpl", { port = 8080 })` |
| Conditional | `var.environment == "prod" ? 3 : 1` |
| `for` expression | `{ for s in aws_subnet.private : s.availability_zone => s.id }` |
| Splat | `aws_instance.web[*].private_ip` |
| Safe navigation | `try(var.settings.logging.level, "info")`, `can(regex("^t3\\.", var.type))` |
| Type conversion | `tolist(...)`, `tomap(...)`, and in 1.15+ `convert(value, type)` |
| Provider-defined functions (1.8+) | `provider::aws::arn_parse(var.role_arn).account_id` |

`terraform console` opens a REPL against the current configuration and state. It is the fastest way to test an expression before committing it.

## Common mistakes

- **Applying without reading the plan.** Most unintended deletions were visible as a `-` or `-/+` that nobody read. Look hardest at replacements of anything that holds data.
- **Replacing a resource when you meant to rename it.** Changing a block's label looks like "delete one, create another". Add a [`moved` block](state-modules.html#renaming-and-moving-moved).
- **Not committing `.terraform.lock.hcl`, or committing `.terraform/`.** The lock file belongs in version control. The `.terraform/` plugin cache and `*.tfstate` files do not.
- **Unbounded provider constraints in root modules.** Without `~>` the next major provider release is picked up by the first `init -upgrade`, and major releases (AWS v5 to v6, for example) contain breaking changes.
- **Trusting `sensitive = true` to protect a secret.** It hides the value in output but not in state. See [Ephemeral values](advanced.html#ephemeral-values-and-write-only-arguments).
- **Using `count` for collections.** Use `for_each` with stable keys.

## See also

- [State & Modules](state-modules.html): remote state, locking, workspaces, and reusable modules
- [Enterprise Patterns](patterns.html): layout, CI/CD, policy, and testing at team scale
- [Advanced Topics](advanced.html): ephemeral values, actions, troubleshooting
