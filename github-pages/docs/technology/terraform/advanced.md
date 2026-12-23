---
layout: docs
title: "Terraform: Advanced Topics"
description: "Keeping secrets out of state, actions and queries, dynamic blocks and checks, troubleshooting, and what each Terraform and OpenTofu release added."
permalink: /docs/technology/terraform/advanced.html
---

These are the parts of Terraform you need once the basics are routine: secrets that never touch disk, operations that are not create, update or delete, assertions about running systems, and a guide to what goes wrong. The page ends with a release history of Terraform and OpenTofu, current as of December 2026. Renaming, importing and releasing resources is covered in [State & Modules](state-modules.html#changing-state-safely).

## Ephemeral values and write-only arguments

Before Terraform 1.10, any value that passed through a resource argument, variable or output ended up in plan files and state. Marking it `sensitive` only hid it on screen. Two features now let a secret pass through a run without being stored:

- **Ephemeral values** (Terraform 1.10, OpenTofu 1.11): `ephemeral` resource blocks, plus variables and outputs marked `ephemeral = true`, exist only in memory. They are opened again in each phase, so a generated password differs between plan and apply. They may be used only in provider configuration, other ephemeral values, and write-only arguments.
- **Write-only arguments** (Terraform 1.11, OpenTofu 1.11): resource arguments, usually suffixed `_wo`, that the provider sends to the API and Terraform never records. Since nothing is recorded, Terraform cannot tell when the value changes. A companion argument such as `password_wo_version` does that job: increase it to push a new value.

<figure class="fig fig--wide">
<svg viewBox="0 0 760 292" role="img" aria-label="Where a database password ends up. A plain value is visible in CLI output, the plan file and state; a sensitive variable is hidden only in CLI output; an ephemeral value sent to a write-only argument appears in none of them">
  <text class="th" x="300" y="24" text-anchor="middle">CLI output</text>
  <text class="th" x="430" y="24" text-anchor="middle">Plan file</text>
  <text class="th" x="560" y="24" text-anchor="middle">State</text>
  <text class="th" x="690" y="24" text-anchor="middle">Cloud API</text>
  <path class="axis" d="M10 38H750"/>
  <path class="grid" d="M10 122H750M10 206H750"/>
  <text class="th" x="10" y="68">Plain value</text><text class="tm" x="10" y="92">password = var.pw</text>
  <text class="th" x="10" y="152">Sensitive variable</text><text class="tm" x="10" y="176">sensitive = true</text>
  <text class="th" x="10" y="236">Ephemeral, write-only</text><text class="tm" x="10" y="260">password_wo = var.pw</text>
  <rect class="w8" x="245" y="58" width="110" height="44" rx="6"/><text class="tm" x="300" y="85" text-anchor="middle">hunter2</text>
  <rect class="w8" x="375" y="58" width="110" height="44" rx="6"/><text class="tm" x="430" y="85" text-anchor="middle">hunter2</text>
  <rect class="w8" x="505" y="58" width="110" height="44" rx="6"/><text class="tm" x="560" y="85" text-anchor="middle">hunter2</text>
  <rect class="box" x="635" y="58" width="110" height="44" rx="6"/><text class="tm" x="690" y="85" text-anchor="middle">hunter2</text>
  <rect class="box" x="245" y="142" width="110" height="44" rx="6"/><text class="t2" x="300" y="169" text-anchor="middle">(sensitive)</text>
  <rect class="w8" x="375" y="142" width="110" height="44" rx="6"/><text class="tm" x="430" y="169" text-anchor="middle">hunter2</text>
  <rect class="w8" x="505" y="142" width="110" height="44" rx="6"/><text class="tm" x="560" y="169" text-anchor="middle">hunter2</text>
  <rect class="box" x="635" y="142" width="110" height="44" rx="6"/><text class="tm" x="690" y="169" text-anchor="middle">hunter2</text>
  <rect class="box" x="245" y="226" width="110" height="44" rx="6"/><text class="t2" x="300" y="253" text-anchor="middle">(write-only)</text>
  <rect class="box" x="375" y="226" width="110" height="44" rx="6"/><text class="t2" x="430" y="253" text-anchor="middle">null</text>
  <rect class="box" x="505" y="226" width="110" height="44" rx="6"/><text class="t2" x="560" y="253" text-anchor="middle">null</text>
  <rect class="box" x="635" y="226" width="110" height="44" rx="6"/><text class="tm" x="690" y="253" text-anchor="middle">hunter2</text>
</svg>
<figcaption>Where the password can be read afterwards; red cells are leaks. Providers mark many password arguments sensitive themselves, which moves the first row to the second. The API must receive it in every case. Only the last row keeps it out of files that get copied into buckets and CI artifacts.</figcaption>
</figure>

```hcl
ephemeral "random_password" "db" {
  length           = 32
  override_special = "!#$%&*()-_=+[]{}<>:?" # RDS rejects / @ " and spaces
}

resource "aws_db_instance" "main" {
  identifier          = "app"
  engine              = "postgres"
  instance_class      = "db.t4g.medium"
  allocated_storage   = 50
  username            = "app_admin"
  password_wo         = ephemeral.random_password.db.result
  password_wo_version = 2 # bump to rotate
}

# The same value, from the same phase, stored where the application can read it
resource "aws_secretsmanager_secret_version" "db" {
  secret_id                = aws_secretsmanager_secret.db.id
  secret_string_wo         = ephemeral.random_password.db.result
  secret_string_wo_version = 2 # bump together with the database
}
```

A generated ephemeral password is not stored anywhere, so write it to a secret store in the same run, as above, or generate it in the store and read it with an `ephemeral` block. For RDS, `manage_master_user_password = true` avoids handling the password at all.

> **`terraform_data` with a `store` block is the opposite tool.** Added in Terraform 1.16, it accepts an ephemeral value and deliberately saves it in state so that later runs can use it. That is useful for values that must stay stable, but it puts a secret back into the file you were keeping it out of.
{: .warning }

## Generating configuration

### Dynamic blocks

`dynamic` generates repeated **nested blocks** (not resources) from a collection:

```hcl
variable "ingress_rules" {
  type = map(object({
    port        = number
    cidr_blocks = list(string)
  }))
}

resource "aws_security_group" "web" {
  name   = "web"
  vpc_id = var.vpc_id

  dynamic "ingress" {
    for_each = var.ingress_rules
    content {
      description = ingress.key
      from_port   = ingress.value.port
      to_port     = ingress.value.port
      protocol    = "tcp"
      cidr_blocks = ingress.value.cidr_blocks
    }
  }
}
```

Use `dynamic` only when the number of blocks really depends on input. A configuration made mostly of `dynamic` blocks is hard to read. That usually means the module is trying to wrap a provider resource one-to-one, and such a module adds little value. Where a provider offers separate resources for the repeated items, prefer them. For AWS security groups, `aws_vpc_security_group_ingress_rule` with `for_each` gives each rule its own address.

### Code generation around Terraform

When HCL's expressions stop being enough, teams generate Terraform instead of writing it:

- **Terragrunt** generates backend and provider blocks and wires the dependencies between stacks.
- **JSON configuration** (`*.tf.json`) is a complete alternative syntax for HCL. Any language can emit it.
- **Pulumi** or the AWS CDK replace HCL with a general-purpose language entirely.

Terraform 1.15 also allows variables and locals in module `source` and `version` arguments. Terraform 1.17 extended this to provider requirements. Computing versions like these used to be a common reason to add a wrapper tool. OpenTofu introduced the idea in 1.8, for module sources and backend settings.

## Validating assumptions

| Mechanism | Evaluated | On failure |
|-----------|-----------|------------|
| `variable` `validation` | Plan, when the value is known | Error; the run stops |
| `precondition` / `postcondition` in `lifecycle` | Before or after the resource is planned or applied | Error; the run stops |
| `check` block with `assert` (and an optional scoped `data` source) | End of every plan and apply | **Warning** only |

`check` blocks describe health properties of the running system. They are useful because they run on every plan, including scheduled drift-detection runs:

```hcl
check "site_is_up" {
  data "http" "home" {
    url = "https://${aws_lb.app.dns_name}/healthz"
  }

  assert {
    condition     = data.http.home.status_code == 200
    error_message = "Health endpoint returned ${data.http.home.status_code}."
  }
}
```

## Actions

Terraform 1.14 introduced **actions**: operations defined by a provider that don't fit the CRUD model, such as invoking a Lambda function, creating a snapshot, or running an Ansible playbook. An action can be tied to a resource's lifecycle events or invoked on demand:

```hcl
action "aws_lambda_invoke" "warm_cache" {
  config {
    function_name = aws_lambda_function.cache_warmer.function_name
    payload       = jsonencode({ reason = "deploy" })
  }
}

resource "aws_ecs_service" "app" {
  # ...

  lifecycle {
    action_trigger {
      events  = [after_create, after_update]
      actions = [action.aws_lambda_invoke.warm_cache]
    }
  }
}
```

```bash
# Run just the action, excluding all other changes
terraform apply -invoke=action.aws_lambda_invoke.warm_cache
```

Actions do not change state. They replace most uses of `local-exec` provisioners and `null_resource` triggers for "do something after X" logic, and unlike those, they appear in the plan. Terraform 1.16 added `before_destroy` and `after_destroy` events, and `on_failure = halt | taint | continue`. OpenTofu has no actions.

## Finding unmanaged resources: `terraform query`

To bring an existing estate under management you first need to know what is there. Since Terraform 1.14, a `*.tfquery.hcl` file can declare `list` blocks that ask a provider to enumerate objects, filtered by tags or other criteria:

```hcl
# legacy.tfquery.hcl
list "aws_instance" "unmanaged" {
  provider = aws

  config {
    filter {
      name   = "tag:Team"
      values = ["payments"]
    }
  }
}
```

`terraform query` prints what it finds. `terraform query -generate-config-out=found.tf` also writes [`import` blocks](state-modules.html#adopting-existing-resources-import) and matching resource configuration for each object, ready to tidy and apply. The provider has to implement list support for each resource type. OpenTofu has no equivalent.

## Troubleshooting

Start from the phase that failed, because each phase can only fail in a few ways:

| Phase | Usual cause | First move |
|-------|-------------|------------|
| `init` | Registry or network access, backend credentials, lock file checksums | Check which identity and mirror are in use; `init -upgrade` if constraints changed |
| `validate`, `plan` | Type errors, a cycle, or a `for_each` key that is not known yet | `terraform console` for expressions; see the sections below |
| `plan`, access denied | Wrong account or role | `aws sts get-caller-identity`, then `assume_role` and the OIDC trust policy |
| `apply` | Permissions, quotas, name conflicts, or a rule of the cloud API that the graph cannot see | Fix the cause and plan again; finished work is already in state |
| Any, state lock | Another run, or one that crashed | Find the run named in the error before you unlock |

### State problems

Terraform has no transactions. An apply that fails partway leaves every successful operation recorded in state. Objects that were created but whose setup then failed are marked **tainted** and will be replaced on the next apply. The fix is almost always to correct the cause and run `plan`/`apply` again, not to edit state.

| Situation | Response |
|-----------|----------|
| Lock left behind by a crashed run | Confirm no run is active, then `terraform force-unlock LOCK_ID` |
| Resource deleted outside Terraform | The next plan's refresh notices and proposes to recreate it; delete its configuration if it should stay gone |
| Resource created outside Terraform | `import` block (plus `-generate-config-out`) |
| Wrong address after a refactor | `moved` block |
| Object must be recreated even though its configuration is unchanged | `terraform apply -replace=ADDRESS` (the older `terraform taint` is deprecated) |
| Drift you want to accept into state | `terraform apply -refresh-only` (replaces the deprecated `terraform refresh`) |
| State corrupted or mangled | Restore a previous object version from the backend bucket (enable versioning), or `terraform state push` a backup taken with `state pull` |

### Dependency cycles

Two resources that reference each other form a cycle. Security groups whose inline rules point at each other are the classic example:

```hcl
# Cycle: web references app, app references web
resource "aws_security_group" "web" {
  ingress {
    from_port       = 443
    to_port         = 443
    protocol        = "tcp"
    security_groups = [aws_security_group.app.id]
  }
}

resource "aws_security_group" "app" {
  egress {
    from_port       = 443
    to_port         = 443
    protocol        = "tcp"
    security_groups = [aws_security_group.web.id]
  }
}
```

To break the cycle, create the groups without rules and attach each rule as its own resource. The rules depend on both groups, but the groups no longer depend on each other:

<figure class="fig fig--wide">
<svg viewBox="0 0 760 226" role="img" aria-label="Left: web and app security groups reference each other, forming a cycle. Right: two rule resources each reference both groups, and the groups reference nothing">
  <defs><marker id="adv-a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L8 4L0 8z"/></marker></defs>
  <text class="th" x="10" y="22">Inline rules: a cycle</text>
  <text class="th" x="376" y="22">Separate rules: no cycle</text>
  <rect class="w8" x="10" y="92" width="110" height="46" rx="6"/><text class="tm" x="65" y="120" text-anchor="middle">sg web</text>
  <rect class="w8" x="206" y="92" width="110" height="46" rx="6"/><text class="tm" x="261" y="120" text-anchor="middle">sg app</text>
  <path class="edge" d="M65 92C75 46 251 46 260 88" marker-end="url(#adv-a)"/>
  <path class="edge" d="M261 138C251 184 75 184 66 142" marker-end="url(#adv-a)"/>
  <text class="t2" x="163" y="54" text-anchor="middle">ingress refers to app</text>
  <text class="t2" x="163" y="190" text-anchor="middle">egress refers to web</text>
  <rect class="w2" x="376" y="46" width="170" height="46" rx="6"/><text class="tm" x="461" y="74" text-anchor="middle">rule app_from_web</text>
  <rect class="w2" x="580" y="46" width="170" height="46" rx="6"/><text class="tm" x="665" y="74" text-anchor="middle">rule web_to_app</text>
  <rect class="w1" x="406" y="164" width="110" height="46" rx="6"/><text class="tm" x="461" y="192" text-anchor="middle">sg web</text>
  <rect class="w1" x="610" y="164" width="110" height="46" rx="6"/><text class="tm" x="665" y="192" text-anchor="middle">sg app</text>
  <path class="edge" d="M441 92V160" marker-end="url(#adv-a)"/>
  <path class="edge" d="M491 92L632 160" marker-end="url(#adv-a)"/>
  <path class="edge" d="M635 92L494 160" marker-end="url(#adv-a)"/>
  <path class="edge" d="M685 92V160" marker-end="url(#adv-a)"/>
</svg>
<figcaption>Arrows mean "refers to". On the left neither group can be created first. On the right both groups come first, in parallel, and then both rules.</figcaption>
</figure>

```hcl
resource "aws_security_group" "web" {
  name   = "web"
  vpc_id = var.vpc_id
}

resource "aws_security_group" "app" {
  name   = "app"
  vpc_id = var.vpc_id
}

resource "aws_vpc_security_group_ingress_rule" "app_from_web" {
  security_group_id            = aws_security_group.app.id
  referenced_security_group_id = aws_security_group.web.id
  ip_protocol                  = "tcp"
  from_port                    = 443
  to_port                      = 443
}

resource "aws_vpc_security_group_egress_rule" "web_to_app" {
  security_group_id            = aws_security_group.web.id
  referenced_security_group_id = aws_security_group.app.id
  ip_protocol                  = "tcp"
  from_port                    = 443
  to_port                      = 443
}
```

The same approach works for IAM (roles and policy attachments), for routes (route tables and `aws_route`), and for any other case where a "container" resource and its "entries" can be managed separately. Don't mix inline rules and standalone rule resources on the same security group, because the two will fight over the rule set.

### Unknown values in `for_each` and `count`

`Invalid for_each argument ... The "for_each" map includes keys derived from resource attributes that cannot be determined until apply` means a key depends on something that doesn't exist yet. Build keys from input variables or static names, and put the unknown IDs only in the *values*:

```hcl
# Bad: keys are subnet IDs that are unknown until apply
for_each = toset(aws_subnet.private[*].id)

# Good: keys are known names; IDs are values
for_each = { for k, s in aws_subnet.private : k => s.id }
```

### Other frequent errors

| Symptom | Cause | Fix |
|---------|-------|-----|
| `Error: Inconsistent dependency lock file` | Constraints changed or the lock file is missing a platform | `terraform init -upgrade`, or `terraform providers lock` for every platform |
| `Provider produced inconsistent final plan` / `inconsistent result after apply` | A provider bug, usually with computed or normalized values | Upgrade the provider; report it with a `TF_LOG=trace` capture |
| Perpetual diff on every plan | The API normalizes the value (JSON policies, case, defaults) or another tool modifies it | Normalize with `jsonencode`, set the default explicitly, or `ignore_changes` |
| `BucketAlreadyExists` / name conflicts | Globally unique names | `bucket_prefix`, or append the account ID or region |
| Validation using `regex()` errors instead of failing cleanly | `regex` raises an error when it finds no match | Wrap it: `can(regex("^t3\\.", var.type))` |
| `Error acquiring the state lock` in CI | Two pipelines running the same stack | Serialize runs per stack; `-lock-timeout=5m` |

### Debugging tools

```bash
# Logging: TRACE, DEBUG, INFO, WARN, ERROR; split core vs provider logs
export TF_LOG=DEBUG
export TF_LOG_PROVIDER=TRACE
export TF_LOG_PATH=terraform-debug.log

# Evaluate expressions against real config and state
terraform console
> cidrsubnet("10.0.0.0/16", 8, 1)
"10.0.1.0/24"

# Machine-readable plan and state for jq / policy tools
terraform plan -out=tfplan
terraform show -json tfplan | jq -r '.resource_changes[] | select(.change.actions != ["no-op"]) | .address'
terraform state show -json aws_instance.web   # -json added in 1.16

# Dependency graph (DOT; render with Graphviz)
terraform graph | dot -Tsvg > graph.svg
```

## Release history

### Terraform

| Version | Released | Highlights |
|---------|----------|------------|
| 1.5 | June 2023 | `import` blocks with `-generate-config-out`; `check` blocks |
| 1.6 | October 2023 | `terraform test` GA; first release under BUSL 1.1 |
| 1.7 | January 2024 | Mock providers for tests; `removed` blocks; `for_each` in `import` |
| 1.8 | April 2024 | Provider-defined functions; `moved` between resource types |
| 1.9 | June 2024 | Validation rules may reference other variables and objects; `templatestring` function |
| 1.10 | November 2024 | Ephemeral resources, variables, and outputs; S3 backend native locking (preview) |
| 1.11 | February 2025 | Write-only arguments; S3 native locking GA (DynamoDB locking deprecated); `test -junit-xml` GA |
| 1.12 | May 2025 | OCI Object Storage backend |
| 1.13 | August 2025 | `terraform stacks` CLI command; test files must declare the external variables they use |
| 1.14 | November 2025 | Actions; list resources and `terraform query` |
| 1.15 | April 2026 | `deprecated` attribute on variables and outputs; variables and locals in module `source`/`version`; `convert` function; `validate` checks the backend block; S3 backend supports `aws login`; Windows ARM64 builds |
| 1.16 | August 2026 | `import` inside modules; `store` block on `terraform_data`; `lifecycle { destroy = false }`; action trigger `on_failure`; `-json` for `state show` and `workspace list`; Mermaid output from `terraform graph`; `console -scope` |
| 1.17 | October 2026 | Terraform Policy generally available (`-policies`); `-minimal-refresh`; variables and locals in provider requirements; mocked ephemeral resources in tests |

Outside the CLI, HCP Terraform Stacks is generally available. HashiCorp also publishes a Terraform MCP server, which lets AI coding assistants look up current provider schemas and HCP Terraform workspaces instead of relying on training data.

### OpenTofu

OpenTofu forked from Terraform 1.5 and has diverged since then. Features that first appeared in OpenTofu, or exist only there:

| Version | Released | Highlights |
|---------|----------|------------|
| 1.6 | January 2024 | First stable release; the OpenTofu registry; the test framework |
| 1.7 | April 2024 | Client-side state and plan encryption; provider-defined functions; `removed` blocks; loopable `import` |
| 1.8 | July 2024 | Early evaluation: variables and locals in backend config and module sources; `.tofu` files that override `.tf` for dual-tool modules |
| 1.9 | January 2025 | `for_each` on provider blocks; `-exclude` flag (the inverse of `-target`) |
| 1.10 | June 2025 | Providers and modules distributed through OCI registries; S3 native locking |
| 1.11 | December 2025 | Ephemeral values; `enabled` meta-argument (inside `lifecycle`) as a clearer alternative to `count = cond ? 1 : 0` |
| 1.12 | May 2026 | `prevent_destroy` can reference variables; `destroy = false` lifecycle option; import by resource identity; `init` records checksums for every platform |
| 1.13 | September 2026 | `-lint` and symbol libraries of reusable functions and types (both experimental); `convert` function; Windows ARM64; WinRM provisioner connection removed. Supported until 1 August 2027 |

### Provider major versions

Large providers ship breaking changes only in major releases, roughly yearly. Read the upgrade guide before raising a `~>` constraint:

| Provider | Current major | Released |
|----------|---------------|----------|
| `hashicorp/aws` | 6.x: per-resource `region` argument, which removes most per-region provider aliases | June 2025 |
| `hashicorp/azurerm` | 5.x | July 2026 |
| `hashicorp/google` | 8.x | August 2026 |

## Further reading

- Yevgeniy Brikman, *Terraform: Up & Running* (3rd edition, O'Reilly, 2022)
- Kief Morris, *Infrastructure as Code* (3rd edition, O'Reilly, 2025)
- [Terraform documentation](https://developer.hashicorp.com/terraform) and [OpenTofu documentation](https://opentofu.org/docs/), including the upgrade guide for each version

## See also

- [Core Concepts](core-concepts.html): plan actions, ordering, and meta-arguments
- [State & Modules](state-modules.html): backends, `moved` and `import`, module design
- [Enterprise Patterns](patterns.html): stack layout, CI/CD, policy, testing
