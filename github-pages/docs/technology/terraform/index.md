---
layout: docs
title: Terraform
description: "Declarative infrastructure as code with Terraform and OpenTofu: how they work, how they differ, and which to choose."
permalink: /docs/technology/terraform/
---

**Terraform** turns a text description of infrastructure into the API calls that make it real. You declare the networks, machines, DNS records and permissions you want in HCL, the HashiCorp Configuration Language. Terraform compares that with what it built last time, shows you the difference as a **plan**, and carries the plan out when you approve it. **OpenTofu** is the open-source fork, with the same language and workflow; almost everything in this section applies to both.

As of December 2026 the current releases are Terraform **1.17** and OpenTofu **1.13**.

## How it works

Every run compares three records of the same infrastructure: what you wrote, what Terraform remembers, and what the cloud reports.

<figure class="fig fig--wide">
<svg viewBox="0 0 760 372" role="img" aria-label="Terraform compares configuration asking for t3.small, state recording i-0abc as t3.micro, and the live object reported by the provider, and produces a plan with one in-place update">
  <defs><marker id="tfi-a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L8 4L0 8z"/></marker></defs>
  <rect class="w1" x="10" y="14" width="236" height="104" rx="6"/>
  <text class="th" x="24" y="38">Configuration: what you want</text>
  <text class="tm" x="24" y="64">"aws_instance" "web" {</text>
  <text class="tm" x="24" y="86">instance_type = "t3.small"</text>
  <text class="t2" x="24" y="107">.tf files, in Git</text>
  <rect class="w2" x="10" y="138" width="236" height="104" rx="6"/>
  <text class="th" x="24" y="162">State: what you own</text>
  <text class="tm" x="24" y="188">aws_instance.web = i-0abc</text>
  <text class="tm" x="24" y="210">instance_type = "t3.micro"</text>
  <text class="t2" x="24" y="231">JSON, in a shared backend</text>
  <rect class="w3" x="10" y="262" width="236" height="100" rx="6"/>
  <text class="th" x="24" y="286">Reality: what exists</text>
  <text class="tm" x="24" y="312">i-0abc is a t3.micro</text>
  <text class="t2" x="24" y="343">behind the cloud's API</text>
  <rect class="hot" x="330" y="104" width="170" height="172" rx="6"/>
  <text class="th" x="415" y="130" text-anchor="middle">Terraform Core</text>
  <text class="t2" x="415" y="160" text-anchor="middle">1. refresh state</text>
  <text class="t2" x="415" y="182" text-anchor="middle">2. compare</text>
  <text class="t2" x="415" y="204" text-anchor="middle">3. order by graph</text>
  <text class="t2" x="415" y="238" text-anchor="middle">knows graphs and types,</text>
  <text class="t2" x="415" y="256" text-anchor="middle">nothing about clouds</text>
  <path class="edge" d="M246 66C300 66 290 140 326 140" marker-end="url(#tfi-a)"/>
  <path class="edge" d="M246 190H326" marker-start="url(#tfi-a)" marker-end="url(#tfi-a)"/>
  <rect class="box" x="330" y="312" width="170" height="50" rx="6"/>
  <text class="th" x="415" y="333" text-anchor="middle">Provider plugin</text>
  <text class="t2" x="415" y="352" text-anchor="middle">one per API, e.g. aws</text>
  <path class="edge" d="M415 276V308" marker-start="url(#tfi-a)" marker-end="url(#tfi-a)"/>
  <text class="t2" x="424" y="298">gRPC</text>
  <path class="edge" d="M326 337H250" marker-start="url(#tfi-a)" marker-end="url(#tfi-a)"/>
  <text class="t2" x="288" y="329" text-anchor="middle">API</text>
  <rect class="box" x="560" y="104" width="190" height="172" rx="6"/>
  <text class="th" x="574" y="130">Plan</text>
  <text class="tm" x="574" y="160">~ aws_instance.web</text>
  <text class="tm" x="586" y="184">instance_type</text>
  <text class="tm" x="586" y="206">t3.micro -&gt; t3.small</text>
  <text class="t2" x="574" y="238">0 to add, 1 to change,</text>
  <text class="t2" x="574" y="256">0 to destroy</text>
  <path class="edge" d="M500 190H556" marker-end="url(#tfi-a)"/>
</svg>
<figcaption>State is what links a block in your files to one particular object in the cloud. Without it Terraform could not tell "make this machine bigger" from "create a machine".</figcaption>
</figure>

Core is a fairly small program: it reads configuration, builds a dependency graph and compares values. Everything specific to a service lives in a **provider**, a separate binary with its own release schedule. That split explains much of how Terraform behaves. Whether changing an argument updates an object or replaces it is the provider's decision, and most upgrade surprises come from provider releases rather than from Terraform itself.

Terraform is not a configuration-management tool. It creates and configures things that have an API, but it does not manage packages or files inside a running machine. That job belongs to image builders, cloud-init, Ansible or [container images](../docker/).

## Where to start

Read Core Concepts, then State & Modules; the other two can wait until you need them.

| Page | Read it to |
|------|------------|
| [Core Concepts](core-concepts.html) | Write configuration, read a plan, and predict what will be updated, replaced or destroyed, with an interactive plan |
| [State & Modules](state-modules.html) | Store state safely, rename or adopt resources without destroying them, and write reusable modules |
| [Enterprise Patterns](patterns.html) | Divide a large estate, run plan and apply from CI, enforce policy, and test |
| [Advanced Topics](advanced.html) | Keep secrets out of state, use actions and queries, break dependency cycles, and look up what each release added |

## What it buys you

The gain is not that typing HCL is faster than clicking in a console. It is that a change becomes something you can review before it happens. The plan is a diff of production, the pull request records who approved it, and running the same modules with different inputs keeps staging similar to production. A scheduled plan also turns undocumented console edits into an alert instead of a discovery made during an outage.

The costs are real too. State has to be stored, locked and protected, because it can contain secrets. Someone has to keep providers up to date. And anyone who changes things by hand is now working against the tool. For a single static site, or an experiment you will delete tomorrow, the console is fine.

## Terraform vs. OpenTofu

On 10 August 2023 HashiCorp moved Terraform from the Mozilla Public License (MPL 2.0) to the Business Source License (BUSL 1.1), effective from version 1.6. A group of vendors and community members forked the last MPL code as OpenTofu, now a Linux Foundation project in the CNCF Sandbox. HashiCorp became part of IBM in February 2025.

<figure class="fig fig--wide">
<svg viewBox="0 0 760 268" role="img" aria-label="Timeline to scale of Terraform and OpenTofu minor releases from June 2023 to December 2026, with the OpenTofu line branching off after Terraform 1.5 when the licence changed in August 2023">
  <path class="grid" d="M154.2 34V236"/>
  <text class="t2" x="154.2" y="256" text-anchor="middle">2024</text>
  <path class="grid" d="M348.7 34V236"/>
  <text class="t2" x="348.7" y="256" text-anchor="middle">2025</text>
  <path class="grid" d="M542.6 34V236"/>
  <text class="t2" x="542.6" y="256" text-anchor="middle">2026</text>
  <path class="s1" d="M46.3 86H77.7"/>
  <path class="s2" d="M77.7 86H731.2"/>
  <path class="s1" d="M77.7 86C99.7 86 99.5 186 159.0 186H731.2"/>
  <path class="edge dash" d="M77.7 44V86"/>
  <text class="t2" x="83.7" y="50">10 Aug 2023: MPL 2.0 to BUSL 1.1</text>
  <text class="th" x="736.0" y="50" text-anchor="end">Terraform (BUSL 1.1)</text>
  <text class="th" x="736.0" y="150" text-anchor="end">OpenTofu (MPL 2.0)</text>
  <circle class="f1" cx="46.3" cy="86" r="5.5"/><text class="t2" x="46.3" y="109" text-anchor="middle">1.5</text>
  <circle class="f2" cx="106.9" cy="86" r="5.5"/><text class="t2" x="106.9" y="109" text-anchor="middle">1.6</text>
  <circle class="f2" cx="162.7" cy="86" r="5.5"/><text class="t2" x="162.7" y="109" text-anchor="middle">1.7</text>
  <circle class="f2" cx="207.3" cy="86" r="5.5"/><text class="t2" x="207.3" y="109" text-anchor="middle">1.8</text>
  <circle class="f2" cx="248.2" cy="86" r="5.5"/><text class="t2" x="248.2" y="109" text-anchor="middle">1.9</text>
  <circle class="f2" cx="330.1" cy="86" r="5.5"/><text class="t2" x="330.1" y="109" text-anchor="middle">1.10</text>
  <circle class="f2" cx="378.9" cy="86" r="5.5"/><text class="t2" x="378.9" y="109" text-anchor="middle">1.11</text>
  <circle class="f2" cx="419.3" cy="86" r="5.5"/><text class="t2" x="419.3" y="109" text-anchor="middle">1.12</text>
  <circle class="f2" cx="471.4" cy="86" r="5.5"/><text class="t2" x="471.4" y="109" text-anchor="middle">1.13</text>
  <circle class="f2" cx="519.7" cy="86" r="5.5"/><text class="t2" x="519.7" y="109" text-anchor="middle">1.14</text>
  <circle class="f2" cx="605.3" cy="86" r="5.5"/><text class="t2" x="605.3" y="109" text-anchor="middle">1.15</text>
  <circle class="f2" cx="668.5" cy="86" r="5.5"/><text class="t2" x="668.5" y="109" text-anchor="middle">1.16</text>
  <circle class="f2" cx="698.3" cy="86" r="5.5"/><text class="t2" x="698.3" y="109" text-anchor="middle">1.17</text>
  <circle class="f1" cx="159.0" cy="186" r="5.5"/><text class="t2" x="159.0" y="209" text-anchor="middle">1.6</text>
  <circle class="f1" cx="217.9" cy="186" r="5.5"/><text class="t2" x="217.9" y="209" text-anchor="middle">1.7</text>
  <circle class="f1" cx="265.8" cy="186" r="5.5"/><text class="t2" x="265.8" y="209" text-anchor="middle">1.8</text>
  <circle class="f1" cx="352.9" cy="186" r="5.5"/><text class="t2" x="352.9" y="209" text-anchor="middle">1.9</text>
  <circle class="f1" cx="441.1" cy="186" r="5.5"/><text class="t2" x="441.1" y="209" text-anchor="middle">1.10</text>
  <circle class="f1" cx="530.4" cy="186" r="5.5"/><text class="t2" x="530.4" y="209" text-anchor="middle">1.11</text>
  <circle class="f1" cx="613.3" cy="186" r="5.5"/><text class="t2" x="613.3" y="209" text-anchor="middle">1.12</text>
  <circle class="f1" cx="687.1" cy="186" r="5.5"/><text class="t2" x="687.1" y="209" text-anchor="middle">1.13</text>
</svg>
<figcaption>Minor releases, to scale. Matching version numbers after 1.5 do not mean matching features: ephemeral values arrived in Terraform 1.10 and OpenTofu 1.11, and state encryption exists only in OpenTofu.</figcaption>
</figure>

| | Terraform | OpenTofu |
|--------|-----------|----------|
| License | BUSL 1.1. Production use is allowed, except offering it to third parties, hosted or embedded, in competition with IBM's paid versions. Each release becomes MPL 2.0 four years after publication | MPL 2.0 |
| Steward | HashiCorp, an IBM company | Linux Foundation (CNCF Sandbox) |
| Registry | registry.terraform.io | registry.opentofu.org, which carries the widely used public providers and modules; also OCI registries |
| Managed service | HCP Terraform (free up to 500 managed resources), Terraform Enterprise | Third parties such as Spacelift, env0, Scalr and Harness |
| Only here | [Actions](advanced.html#actions), `terraform query`, Terraform Policy, `-minimal-refresh`, Stacks (HCP Terraform) | [State encryption](state-modules.html#encrypting-state-with-opentofu), `for_each` on providers, `-exclude`, the `enabled` meta-argument, `.tofu` files |

**Which to choose.** For most organizations the license itself changes nothing: running Terraform on your own infrastructure is permitted. Choose OpenTofu if you need an OSI-approved license, sell something that embeds the tool, or want state encrypted before it leaves the machine. Choose Terraform if you use HCP Terraform, or want actions, queries and first-party policy. Both read the same `.tf` files and use the same provider protocol, so a module that sticks to shared features runs on either. Commit to one per code base, because each now ships syntax the other rejects.

```bash
# Terraform: HashiCorp's packages, or a version manager such as tfenv or mise
terraform version

# OpenTofu: installer script, or Homebrew, apt and others
curl -fsSL https://get.opentofu.org/install-opentofu.sh | sh -s -- --install-method standalone
tofu version
```

## Alternatives

| Tool | Model | Consider it when |
|------|-------|-------|
| Pulumi | TypeScript, Python, Go, C# or Java programs; the same desired-state engine, and Terraform providers through a bridge | Your team wants real loops, types and unit tests in a language it already uses |
| AWS CloudFormation and CDK | AWS-native templates; the CDK compiles code to them. AWS keeps the state | You use only AWS. See [AWS Infrastructure as Code](../aws/iac.html) |
| Crossplane | Kubernetes controllers reconcile cloud resources continuously, with no separate plan step | You already run everything through the Kubernetes API |

CDK for Terraform (CDKTF), which generated Terraform JSON from general-purpose languages, was archived on 10 December 2025. Do not start new work with it; a community fork, CDK Terrain, carries on the code.

## See also

- [AWS](../aws/): the most common target
- [CI/CD](../ci-cd/): the pipelines that run `plan` and `apply`
- [Kubernetes](../kubernetes/): the same declare-and-reconcile idea, applied continuously
