---
layout: docs
title: "Terraform: Enterprise Patterns"
description: "Running Terraform across many teams: dividing state, accounts and regions, plan and apply from CI, policy, testing, and scale."
permalink: /docs/technology/terraform/patterns.html
---

Terraform run by one engineer from a laptop needs almost no structure. Run by dozens of teams against hundreds of accounts, it needs a lot, and most of that structure answers one question: how much can a single apply break, and who had to agree to it? This page covers the patterns that have held up at that scale. It assumes [State & Modules](state-modules.html).

## Splitting configuration into stacks

A **stack** (also called a root module or workspace) is one unit of `plan`/`apply` with its own state. How you draw stack boundaries is the most consequential design decision in a Terraform estate:

- **Blast radius.** A single apply can only damage what is in that stack's state.
- **Speed.** Plan time grows with the number of resources that have to be refreshed. Every resource costs at least one API read per plan, so a stack of several thousand is slow and runs into rate limits.
- **Ownership.** One stack should have one owning team and one approval path.
- **Rate of change.** Keep things that change daily, such as application services, apart from things that change yearly, such as the account baseline and core networking.

A common arrangement is a set of **layers**, each consuming outputs from the layers below it.

<figure class="fig fig--wide">
<svg viewBox="0 0 760 336" role="img" aria-label="Four layers of stacks. Applications change daily and are owned by product teams; shared services, platform baseline and bootstrap change less and less often and affect more and more when they break">
  <defs><marker id="pat-a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L8 4L0 8z"/></marker></defs>
  <text class="th" x="10" y="22">Layer, one box per state</text>
  <text class="th" x="452" y="22">Changes</text>
  <text class="th" x="560" y="22">A bad apply can break</text>
  <text class="t2" x="10" y="56">3. Applications</text>
  <rect class="w1" x="10" y="64" width="96" height="34" rx="6"/><text class="tm" x="58" y="86" text-anchor="middle">checkout</text>
  <rect class="w1" x="116" y="64" width="96" height="34" rx="6"/><text class="tm" x="164" y="86" text-anchor="middle">search</text>
  <rect class="w1" x="222" y="64" width="96" height="34" rx="6"/><text class="tm" x="270" y="86" text-anchor="middle">billing</text>
  <rect class="w1" x="328" y="64" width="96" height="34" rx="6"/><text class="tm" x="376" y="86" text-anchor="middle">reports</text>
  <text x="452" y="86">daily</text><text x="560" y="86">one service</text>
  <text class="t2" x="10" y="130">2. Shared services</text>
  <rect class="w2" x="10" y="138" width="202" height="34" rx="6"/><text class="tm" x="111" y="160" text-anchor="middle">eks-prod</text>
  <rect class="w2" x="222" y="138" width="202" height="34" rx="6"/><text class="tm" x="323" y="160" text-anchor="middle">data-prod</text>
  <text x="452" y="160">weekly</text><text x="560" y="160">every service using it</text>
  <text class="t2" x="10" y="204">1. Platform baseline</text>
  <rect class="w4" x="10" y="212" width="202" height="34" rx="6"/><text class="tm" x="111" y="234" text-anchor="middle">network</text>
  <rect class="w4" x="222" y="212" width="202" height="34" rx="6"/><text class="tm" x="323" y="234" text-anchor="middle">security-baseline</text>
  <text x="452" y="234">monthly</text><text x="560" y="234">an environment</text>
  <text class="t2" x="10" y="278">0. Bootstrap</text>
  <rect class="w8" x="10" y="286" width="414" height="34" rx="6"/><text class="tm" x="217" y="308" text-anchor="middle">accounts, state buckets, CI identities</text>
  <text x="452" y="308">yearly</text><text x="560" y="308">everything, CI included</text>
  <path class="edge" d="M436 320V68" marker-end="url(#pat-a)"/>
</svg>
<figcaption>Values flow upward only, from the lower layers to the ones that use them. The closer to the bottom, the fewer people should be able to apply and the more reviewers a change should need. Frequencies are typical, not rules.</figcaption>
</figure>

### Directories, workspaces, or an orchestrator

| Approach | How environments differ | Good for | Watch out for |
|----------|------------------------|----------|---------------|
| Directory per environment (`envs/prod/`, `envs/dev/`) calling shared modules | Separate root modules with their own backend config and `.tfvars` | Most teams; explicit and easy to review | Boilerplate that is copied between directories |
| CLI workspaces (`terraform workspace select prod`) | Same code, one state per workspace | Short-lived, near-identical copies (feature environments) | Environments that must differ in structure; easy to apply to the wrong workspace |
| Terragrunt (1.0 in March 2026) | A wrapper that generates backend and provider config and runs many stacks in dependency order; works with either tool | Large multi-account estates that want DRY configuration | An extra tool and file format to learn |
| HCP Terraform Stacks | `.tfcomponent.hcl` and `.tfdeploy.hcl` files describe components and their deployments (GA, HCP Terraform only) | Organizations already on HCP Terraform | Not available in the open-source CLI or OpenTofu |

### Sharing data between stacks

Higher layers need IDs from lower ones, such as a VPC ID or subnet IDs. Prefer either looking the object up by tag with a data source, or having the producer publish values to a parameter store. `terraform_remote_state` is simpler, but it requires read access to the producer's whole state, secrets included, so keep it inside a team. [State & Modules](state-modules.html#outputs-and-sharing-data-between-configurations) compares the options.

## Multi-account and multi-region

Large AWS estates use AWS Organizations, typically managed with Control Tower or Account Factory for Terraform (AFT). Accounts are grouped into organizational units by purpose: security and log archive, shared networking, workload accounts per environment, and sandboxes. Terraform runs in a central CI account and **assumes a deployment role** in each target account, so no long-lived keys exist in workload accounts.

```hcl
variable "target_account_id" { type = string }

provider "aws" {
  region = "us-east-1"

  assume_role {
    role_arn     = "arn:aws:iam::${var.target_account_id}:role/terraform-deployer"
    session_name = "terraform-ci"
  }
}
```

For multiple regions within one account, AWS provider 6.x accepts a `region` argument on most resources, so a single provider block can serve every region:

```hcl
variable "regions" {
  type    = set(string)
  default = ["us-east-1", "eu-west-1"]
}

resource "aws_s3_bucket" "regional_artifacts" {
  for_each      = var.regions
  region        = each.key
  bucket_prefix = "artifacts-${each.key}-"
}
```

Before provider 6.0 (and still, when every region needs a different account or role), each region required its own aliased `provider` block. Every module call also had to pass the right alias explicitly, because Terraform does not allow `for_each` over provider configurations. OpenTofu 1.9+ does allow `for_each` on provider blocks.

## Module governance

| Practice | Why |
|----------|-----|
| Publish modules to a private registry or tag them in Git (`?ref=v3.2.0`) and pin callers to a version | Consumers upgrade deliberately, not by accident |
| Follow semantic versioning; a breaking input or output change is a major release | Callers can use `~> 3.2` safely |
| Mark retiring inputs and outputs with `deprecated = "..."` (Terraform 1.15+) | Callers get a warning before the next major version removes them |
| Use `moved` blocks when renaming resources inside a module | A module upgrade doesn't force callers to destroy and recreate |
| Generate docs with `terraform-docs`; keep an `examples/` directory | Makes self-service possible |
| Put `terraform test` suites in `tests/` and run them in CI | Every release is checked the same way |
| Keep modules small and composable (network, cluster, service) rather than one "platform" module | Easier to test, version, and reason about |

## CI/CD workflow

Production applies should happen only from a pipeline, never from a laptop. The usual flow plans on the pull request and, after approval, applies that same saved plan. The important boundary is between credentials: code nobody has reviewed yet must never run with permission to write.

<figure class="fig fig--wide">
<svg viewBox="0 0 780 356" role="img" aria-label="Three lanes: on a pull request, static checks, plan with a read-only role, and policy; after approval, apply of the saved plan with a write role; nightly, a plan that raises an alert on drift">
  <defs><marker id="pat-b" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L8 4L0 8z"/></marker></defs>
  <rect class="box" x="6" y="8" width="768" height="122" rx="6"/>
  <text class="th" x="20" y="32">Pull request</text><text class="t2" x="112" y="32">read-only role</text>
  <rect class="w1" x="20" y="48" width="150" height="66" rx="6"/><text class="th" x="32" y="70">Static checks</text><text class="t2" x="32" y="89">fmt, validate, TFLint,</text><text class="t2" x="32" y="105">Checkov or Trivy</text>
  <rect class="w1" x="206" y="48" width="160" height="66" rx="6"/><text class="th" x="218" y="70">Plan</text><text class="tm" x="218" y="94">plan -out=tfplan</text>
  <rect class="w1" x="402" y="48" width="160" height="66" rx="6"/><text class="th" x="414" y="70">Policy</text><text class="t2" x="414" y="89">OPA, Sentinel or</text><text class="t2" x="414" y="105">Terraform Policy</text>
  <rect class="w1" x="598" y="48" width="162" height="66" rx="6"/><text class="th" x="610" y="70">Comment on the PR</text><text class="t2" x="610" y="89">plan text and</text><text class="t2" x="610" y="105">cost difference</text>
  <path class="edge" d="M170 81H202" marker-end="url(#pat-b)"/><path class="edge" d="M366 81H398" marker-end="url(#pat-b)"/><path class="edge" d="M562 81H594" marker-end="url(#pat-b)"/>
  <rect class="box" x="6" y="148" width="768" height="102" rx="6"/>
  <text class="th" x="20" y="172">After approval</text><text class="t2" x="128" y="172">write role, behind an environment gate</text>
  <rect class="hot" x="598" y="184" width="162" height="52" rx="6"/><text class="th" x="610" y="206">A person approves</text><text class="t2" x="610" y="225">the plan, not just code</text>
  <rect class="w2" x="402" y="184" width="160" height="52" rx="6"/><text class="th" x="414" y="206">Apply</text><text class="tm" x="414" y="225">apply tfplan</text>
  <rect class="w2" x="206" y="184" width="160" height="52" rx="6"/><text class="th" x="218" y="206">State updated</text><text class="t2" x="218" y="225">lock released</text>
  <path class="edge" d="M679 114V180" marker-end="url(#pat-b)"/><path class="edge" d="M598 210H566" marker-end="url(#pat-b)"/><path class="edge" d="M402 210H370" marker-end="url(#pat-b)"/>
  <rect class="box" x="6" y="268" width="768" height="82" rx="6"/>
  <text class="th" x="20" y="292">Nightly</text><text class="t2" x="78" y="292">read-only role</text>
  <rect class="w3" x="206" y="282" width="230" height="54" rx="6"/><text class="th" x="218" y="304">Plan the main branch</text><text class="tm" x="218" y="324">plan -detailed-exitcode</text>
  <rect class="w3" x="500" y="282" width="260" height="54" rx="6"/><text class="th" x="512" y="304">Exit code 2: something drifted</text><text class="t2" x="512" y="324">open an issue for the owning team</text>
  <path class="edge" d="M436 309H496" marker-end="url(#pat-b)"/>
</svg>
<figcaption>If state changes between plan and apply, Terraform rejects the saved plan and the pipeline has to plan again. That is what makes approving a plan meaningful.</figcaption>
</figure>

Practices that make this safe:

- **Treat `plan` as code execution.** Planning runs provider binaries and `external` data sources from the branch, so a pull request can do whatever the plan role can. Do not plan untrusted forks automatically, and remember that a role able to read state can read the secrets in it.
- **Short-lived credentials.** The runner authenticates with OIDC federation (for example GitHub Actions to an AWS IAM role, or HCP Terraform dynamic credentials). Give the plan job a read-only role and the apply job a write role gated by environment protection rules.
- **Apply exactly what was reviewed.** Store the binary `tfplan` as a pipeline artifact and apply that file. Restrict who can download it, since a plan file can contain secrets in plaintext.
- **One run per stack at a time.** State locking prevents corruption, but the pipeline should also queue runs per stack, so that two merged PRs don't race each other.
- **Drift detection.** `terraform plan -detailed-exitcode` returns 0 for no changes, 1 for an error, and 2 when changes are present. On a `main` branch that is fully applied, 2 means drift.
- **`-input=false` and `-lock-timeout=5m`** in every automated command.

Tools that implement this loop include Atlantis (self-hosted, driven by PR comments), HCP Terraform and Terraform Enterprise, commercial platforms (Spacelift, env0, Scalr), and plain GitHub Actions or GitLab CI jobs. For generic pipeline design see [CI/CD Platforms and Pipelines](../ci-cd/platforms-and-pipelines.html).

## Policy as code

Static scanners check the source. Policy engines check the **plan**, which has resolved values, module expansions, and the actual actions (create, delete, replace). `terraform show -json tfplan` produces a machine-readable plan that any policy engine can read.

| Engine | Where it runs | Language |
|--------|---------------|----------|
| Terraform Policy | HCP Terraform, and the CLI's `-policies` flag (generally available since Terraform 1.17, October 2026) | HCL |
| Sentinel | HCP Terraform / Terraform Enterprise policy sets | Sentinel |
| OPA | HCP Terraform policy sets, Spacelift, env0, or any CI via `conftest` | Rego |
| Checkov / Trivy custom policies | CI, on source or plan JSON | Python/YAML, Rego |

**Terraform Policy** is HashiCorp's newest option. It can check providers and modules during `init`, before they are downloaded, and values after apply, whereas Sentinel and OPA see only the plan. Sentinel and OPA remain supported. A rule reads like the configuration it checks:

```hcl
# policies/encrypted_ebs.policy.hcl
resource_policy "aws_ebs_volume" "encrypted" {
  enforce {
    condition     = attrs.encrypted == true
    error_message = "EBS volume is not encrypted"
  }
}
```

**OPA** works with any CI system and with OpenTofu. This Rego policy for `conftest` rejects deleting any RDS instance and requires a `CostCenter` tag on every new resource:

```rego
package terraform.plan

import rego.v1

deny contains msg if {
  rc := input.resource_changes[_]
  rc.type == "aws_db_instance"
  "delete" in rc.change.actions
  msg := sprintf("%s would be deleted; database deletions need a break-glass change", [rc.address])
}

deny contains msg if {
  rc := input.resource_changes[_]
  "create" in rc.change.actions
  "tags_all" in object.keys(rc.change.after) # taggable; includes provider default_tags
  not rc.change.after.tags_all.CostCenter
  msg := sprintf("%s is missing the CostCenter tag", [rc.address])
}
```

```bash
terraform plan -out=tfplan
terraform show -json tfplan > plan.json
conftest test plan.json --policy policy/ --namespace terraform.plan   # the default namespace is main
```

Guardrails that exist outside Terraform, such as AWS Service Control Policies, Azure Policy, and GCP organization policies, remain the final line of defense. Policy checks in CI can be bypassed by anyone who can run Terraform some other way.

## Security

### Scanning and linting

| Tool | Checks | Command |
|------|--------|---------|
| `terraform validate` | Syntax, types, references | `terraform validate` |
| TFLint | Provider-aware lint rules: invalid instance types, deprecated syntax, naming | `tflint --recursive` |
| Checkov | Hundreds of misconfiguration and compliance rules (CIS, PCI, HIPAA mappings) | `checkov -d .` |
| Trivy | Misconfiguration scanning; the successor to tfsec, which Aqua Security has moved into Trivy | `trivy config .` |
| Infracost | Monthly cost estimate; its CI integrations comment the difference on the PR | `infracost scan .` |

### Secrets and state

Anyone who can read state can read every secret in it. In order of importance:

1. **Keep secrets out of state** with [ephemeral values and write-only arguments](advanced.html#ephemeral-values-and-write-only-arguments), or let the platform own the secret entirely, as with RDS `manage_master_user_password = true`.
2. **Limit who can read state.** Allow only the CI roles in the bucket policy, and avoid `terraform_remote_state` across teams.
3. **Encrypt and version the backend.** Use SSE-KMS and object versioning on S3, or the equivalent elsewhere. OpenTofu can also [encrypt state on the client](state-modules.html#encrypting-state-with-opentofu).

## Testing infrastructure code

| Level | What it checks | Tooling | Cost |
|-------|----------------|---------|------|
| Static | Format, syntax, lint, misconfiguration | `fmt`, `validate`, TFLint, Checkov, Trivy | Seconds, no cloud access |
| Unit (plan-only) | Module logic: conditionals, naming, `for_each` keys, validations | `terraform test` with `command = plan` and mock providers | Seconds, no cloud access |
| Integration | Real resources are created and behave correctly | `terraform test` with `command = apply`, or Terratest (Go) | Minutes, costs money |
| End-to-end | The whole stack works (HTTP responds, failover happens) | Terratest, custom smoke tests | Slowest; nightly or pre-release |

The native framework reads `*.tftest.hcl` files from `tests/`; [State & Modules](state-modules.html#testing-modules) has a worked example. Plan-only tests catch the bugs modules actually have: wrong conditionals, unstable `for_each` keys, and validation that lets bad input through.

```bash
terraform test                  # run all suites
terraform test -junit-xml=tests.xml   # CI-friendly report (GA in 1.11)
```

Terratest is still useful when a test needs general-purpose logic, such as HTTP checks with retries, SSH, or cross-cloud assertions:

```go
func TestWebServer(t *testing.T) {
    opts := terraform.WithDefaultRetryableErrors(t, &terraform.Options{
        TerraformDir: "../examples/webserver",
        Vars:         map[string]interface{}{"instance_type": "t3.micro"},
    })
    defer terraform.Destroy(t, opts)
    terraform.InitAndApply(t, opts)

    url := "http://" + terraform.Output(t, opts, "public_ip")
    http_helper.HttpGetWithRetry(t, url, nil, 200, "OK", 30, 5*time.Second)
}
```

Run static checks and plan-only tests on every PR. Integration tests belong in a nightly job or before a module release, in a dedicated sandbox account that an automated cleanup tool (such as `aws-nuke`) wipes regularly.

## Performance at scale

| Symptom | Likely cause | Remedy |
|---------|--------------|--------|
| `plan` takes many minutes | Too many resources in one state; refresh calls every API | Split the stack. `-minimal-refresh` (Terraform 1.17) refreshes only what would change; `-refresh=false` skips refresh entirely |
| `ThrottlingException` / `Rate exceeded` | Parallel refresh against rate-limited APIs | Lower `-parallelism`; raise the provider's `max_retries`; split stacks |
| Slow `init` in CI | Providers re-downloaded on every run | Set `TF_PLUGIN_CACHE_DIR` and cache it, or use a provider network mirror |
| Long chains of sequential creates | A deep dependency graph (A → B → C → ...) | Remove unnecessary `depends_on`, especially on whole modules |

`-target` narrows a plan to certain addresses and their dependencies. It is meant for recovering from mistakes, not for routine use. Every targeted apply leaves the rest of the configuration unapplied, and Terraform prints a warning to that effect. If you find yourself targeting regularly, the stack is too big.

## Reference architectures

These short sketches show how the patterns above combine for common requirements.

### Multi-region active/passive failover

One regional module is instantiated in two regions, so the regions cannot drift apart. DNS health checks move traffic when the primary fails.

```hcl
module "primary" {
  source = "./modules/regional-stack"
  region = "us-east-1"
  role   = "primary"
}

module "secondary" {
  source = "./modules/regional-stack"
  region = "us-west-2"
  role   = "secondary"
}

resource "aws_route53_health_check" "primary" {
  fqdn              = module.primary.alb_dns_name
  type              = "HTTPS"
  resource_path     = "/healthz"
  failure_threshold = 3
}

resource "aws_route53_record" "app_primary" {
  zone_id         = var.zone_id
  name            = "app.example.com"
  type            = "A"
  set_identifier  = "primary"
  health_check_id = aws_route53_health_check.primary.id

  failover_routing_policy {
    type = "PRIMARY"
  }

  alias {
    name                   = module.primary.alb_dns_name
    zone_id                = module.primary.alb_zone_id
    evaluate_target_health = true
  }
}
# ...a matching SECONDARY record points at module.secondary
```

Decide the recovery time and recovery point objectives (RTO and RPO) first, because they determine whether data replication is asynchronous (cross-region read replicas, S3 replication) or needs a global database. Terraform can recreate the stateless tier in minutes. It cannot restore data, so test restores and failover on a schedule.

### Self-service environments for many teams

A platform team publishes an opinionated module and a single root stack instantiates it per team from a map:

```hcl
module "team_env" {
  source   = "app.terraform.io/acme/team-environment/aws"
  version  = "~> 4.1"
  for_each = var.teams # map(object({ budget_usd = number, node_count = optional(number, 3) }))

  team_name  = each.key
  node_count = each.value.node_count
  budget_usd = each.value.budget_usd
}
```

The module builds in the guardrails: network policy, tagging, budget alarms, and nightly scale-to-zero outside production. Onboarding a team then means one PR that adds a map entry. Internal developer portals such as Backstage often generate exactly this PR.

### Regulated data (compliance by default)

For HIPAA, PCI DSS, or similar regimes, make the secure configuration the only one the module can produce, rather than a set of flags callers must remember:

- Encryption with customer-managed KMS keys is always on and is not exposed as a variable.
- Public access blocks, TLS-only bucket policies, and access logging are part of the module.
- Organization-wide CloudTrail with log file validation writes to a separate log-archive account, with S3 Object Lock for immutability.
- Retention periods come from policy. HIPAA requires compliance documentation to be kept for six years, and medical-record retention is set by state law. Encode these values as module defaults and review them with compliance staff.
- Plan-time policy (OPA or Sentinel) and nightly Checkov scans produce the audit evidence.

### Incremental migration (strangler fig)

To replace a monolith without a cutover weekend, put a routing layer in front of it, such as an ALB with weighted target groups, API Gateway, or a service mesh. Then shift traffic one route at a time. With Terraform, the weights are just variables, so each step is a reviewed PR that can be reverted:

```hcl
resource "aws_lb_listener_rule" "orders" {
  listener_arn = aws_lb_listener.https.arn
  priority     = 100

  condition {
    path_pattern { values = ["/api/orders/*"] }
  }

  action {
    type = "forward"
    forward {
      target_group {
        arn    = aws_lb_target_group.monolith.arn
        weight = 100 - var.orders_service_weight
      }
      target_group {
        arn    = aws_lb_target_group.orders_service.arn
        weight = var.orders_service_weight # 0 -> 10 -> 50 -> 100
      }
    }
  }
}
```

Each increase should wait for error-rate and latency dashboards to stay healthy. A progressive-delivery controller can automate this, but the Terraform version keeps every step visible in Git history.

## Pitfalls at scale

- **Floating versions.** Module sources without a `ref` and providers without `~>` turn an unrelated `init -upgrade` into a surprise upgrade.
- **Auto-apply without a reviewed plan.** Merging a pull request approves the code. It does not approve what the plan will do. Show the plan and require approval for production.
- **Policy only in CI.** Anyone with cloud credentials can go around it. Back it with SCPs or organization policies.
- **A platform module for everything.** When one module wraps the network, cluster and services, no team can upgrade one part without the others.

## See also

- [State & Modules](state-modules.html): backends, locking, workspaces, module design
- [CI/CD Security, GitOps & Operations](../ci-cd/security-and-operations.html): protecting the pipeline that holds these credentials
- [Cloud and Container Security](../cybersecurity/cloud-and-container-security.html): cloud controls that complement policy as code
- [AWS Architecture](../aws/architecture.html): account structure and complete designs
