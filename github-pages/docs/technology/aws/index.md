---
layout: docs
title: AWS Cloud Services
description: "How AWS is put together: Regions and Availability Zones, accounts, shared responsibility and pricing, with a guide to each service area."
permalink: /docs/technology/aws/
---

**Amazon Web Services (AWS)** rents computing by the hour, request and gigabyte: more than 200 managed services, from virtual machines and object storage to databases and machine learning, all driven through APIs. You need only a few dozen of them, and four ideas explain most of how they behave: where a resource lives, which account owns it, who is responsible for each layer, and what is being metered. This page covers those four, and the guides cover the services.

## Guides

| Guide | Read it to |
|---|---|
| [Compute](compute.html) | Choose between EC2, containers and Lambda, and find the cost break-even |
| [Storage](storage.html) | Pick an S3 storage class, EBS volume or shared file system |
| [Databases](databases.html) | Choose between RDS, Aurora, DSQL and DynamoDB, and design keys that scale |
| [Networking](networking.html) | Lay out a VPC, trace a packet through it, and put a load balancer or CDN in front |
| [Security & Identity](security.html) | Write least-privilege IAM policies, encrypt with KMS, detect threats |
| [Monitoring & Messaging](monitoring.html) | Alarm on the right metrics; decouple services with SQS, SNS and EventBridge |
| [Infrastructure as Code](iac.html) | Define all of it in CloudFormation or the CDK |
| [Cost Optimization](cost.html) | Read the bill and reduce it |
| [Architecture & Case Studies](architecture.html) | See complete designs, from a static site to multi-Region |
| [Troubleshooting](troubleshooting.html) | Diagnose common failures and run an incident |

## Core concepts

### Global infrastructure

As of December 2026 AWS runs 39 Regions containing 123 Availability Zones. Where a resource lives in that hierarchy tells you what can take it down.

<figure class="fig fig--wide">
<svg viewBox="0 0 760 510" role="img" aria-label="Nested map of AWS service scopes: global edge services, Regional services such as S3 and DynamoDB, and a VPC that spans three Availability Zones, each holding its own subnets, instances, EBS volumes and database instances">
  <rect class="w5" x="10" y="34" width="740" height="62" rx="6"/>
  <text class="th" x="24" y="56">Global services</text>
  <text class="t2" x="24" y="78">edge sites worldwide</text>
  <rect class="box" x="238" y="48" width="104" height="34" rx="6"/>
  <text x="290" y="70" text-anchor="middle">Route 53</text>
  <rect class="box" x="358" y="48" width="104" height="34" rx="6"/>
  <text x="410" y="70" text-anchor="middle">CloudFront</text>
  <rect class="box" x="478" y="48" width="124" height="34" rx="6"/>
  <text x="540" y="70" text-anchor="middle">AWS WAF, Shield</text>
  <rect class="box" x="618" y="48" width="104" height="34" rx="6"/>
  <text x="670" y="70" text-anchor="middle">IAM</text>
  <rect class="w1" x="10" y="108" width="740" height="392" rx="6"/>
  <text class="th" x="24" y="130">Region, e.g. us-east-1</text>
  <text class="t2" x="24" y="150">Regional services: you call an API; AWS spreads them over the AZs</text>
  <rect class="box" x="24" y="162" width="109" height="34" rx="6"/>
  <text x="78.5" y="184" text-anchor="middle">S3</text>
  <rect class="box" x="145" y="162" width="109" height="34" rx="6"/>
  <text x="199.5" y="184" text-anchor="middle">DynamoDB</text>
  <rect class="box" x="266" y="162" width="109" height="34" rx="6"/>
  <text x="320.5" y="184" text-anchor="middle">SQS / SNS</text>
  <rect class="box" x="387" y="162" width="109" height="34" rx="6"/>
  <text x="441.5" y="184" text-anchor="middle">Lambda</text>
  <rect class="box" x="508" y="162" width="109" height="34" rx="6"/>
  <text x="562.5" y="184" text-anchor="middle">API Gateway</text>
  <rect class="box" x="629" y="162" width="109" height="34" rx="6"/>
  <text x="683.5" y="184" text-anchor="middle">ECR, KMS</text>
  <rect class="w3" x="24" y="210" width="712" height="278" rx="6"/>
  <text class="th" x="38" y="232">Your VPC</text>
  <text class="t2" x="118" y="232">spans every AZ in the Region</text>
  <rect class="box" x="36" y="244" width="688" height="36" rx="6"/>
  <text class="t2" x="380" y="267" text-anchor="middle">Elastic Load Balancing, NAT, Aurora cluster volume, EFS: one resource with a part in each AZ</text>
  <rect class="w2" x="36" y="292" width="224" height="184" rx="6"/>
  <text class="th" x="48" y="313">Availability Zone a</text>
  <rect class="box" x="48" y="324" width="200" height="40" rx="6"/>
  <text x="58" y="342">Subnet</text>
  <text class="tm" x="58" y="358">10.0.16.0/20</text>
  <rect class="box" x="48" y="374" width="96" height="40" rx="6"/>
  <text x="96" y="399" text-anchor="middle">EC2, tasks</text>
  <rect class="box" x="152" y="374" width="96" height="40" rx="6"/>
  <text x="200" y="399" text-anchor="middle">EBS volume</text>
  <rect class="box" x="48" y="424" width="200" height="40" rx="6"/>
  <text x="148" y="449" text-anchor="middle">Database writer</text>
  <rect class="w2" x="268" y="292" width="224" height="184" rx="6"/>
  <text class="th" x="280" y="313">Availability Zone b</text>
  <rect class="box" x="280" y="324" width="200" height="40" rx="6"/>
  <text x="290" y="342">Subnet</text>
  <text class="tm" x="290" y="358">10.0.32.0/20</text>
  <rect class="box" x="280" y="374" width="96" height="40" rx="6"/>
  <text x="328" y="399" text-anchor="middle">EC2, tasks</text>
  <rect class="box" x="384" y="374" width="96" height="40" rx="6"/>
  <text x="432" y="399" text-anchor="middle">EBS volume</text>
  <rect class="box" x="280" y="424" width="200" height="40" rx="6"/>
  <text x="380" y="449" text-anchor="middle">Database reader</text>
  <rect class="w2" x="500" y="292" width="224" height="184" rx="6"/>
  <text class="th" x="512" y="313">Availability Zone c</text>
  <rect class="box" x="512" y="324" width="200" height="40" rx="6"/>
  <text x="522" y="342">Subnet</text>
  <text class="tm" x="522" y="358">10.0.48.0/20</text>
  <rect class="box" x="512" y="374" width="96" height="40" rx="6"/>
  <text x="560" y="399" text-anchor="middle">EC2, tasks</text>
  <rect class="box" x="616" y="374" width="96" height="40" rx="6"/>
  <text x="664" y="399" text-anchor="middle">EBS volume</text>
  <rect class="box" x="512" y="424" width="200" height="40" rx="6"/>
  <text x="612" y="449" text-anchor="middle">Database reader</text>
</svg>
<figcaption>Where common services live. The box a resource sits in is the largest failure it can suffer on its own: losing an AZ takes its subnets, instances and EBS volumes with it, while Regional services keep running from the other AZs.</figcaption>
</figure>

| Unit | What it is | Design implication |
|---|---|---|
| **Region** | A geographic area (`us-east-1`, `eu-central-1`) with several Availability Zones, isolated from other Regions | Choose for latency to users, data-residency law, service availability and price. Data stays in the Region unless you replicate it |
| **Availability Zone (AZ)** | One or more data centers with independent power, cooling and networking, within about 100 km of the other AZs and linked to them by low-latency fibre | The unit of fault isolation. Run production in at least two, preferably three |
| **Edge location** | Point of presence for CloudFront, Route 53 and Global Accelerator | Content and DNS served close to users |
| **Local Zone, Wavelength, Outposts** | AWS compute and storage in metro areas, 5G networks or your own data center, attached to a parent Region | For single-digit-millisecond latency to a particular place |

Two details cause trouble in practice:

- **AZ names are not the same data center in every account.** In older accounts `us-east-1a` is mapped to a physical zone per account. Use **AZ IDs** (`use1-az1`) when coordinating placement across accounts.
- **Some global services are controlled from `us-east-1`.** IAM, Route 53, CloudFront and Organizations keep serving from everywhere, but changes to them go through that Region. This is why CloudFront certificates must be issued there, and why a recovery plan should not depend on editing IAM or DNS records during a `us-east-1` incident.

### Accounts and organizations

An **AWS account** is the fundamental boundary for resources, permissions, quotas and billing. Production environments use many accounts rather than one, because a mistake or a stolen credential in one account cannot reach the others:

- **AWS Organizations** groups accounts into organizational units (OUs), consolidates billing, and applies **service control policies (SCPs)** and **resource control policies (RCPs)** that cap what any identity or resource in those accounts can do.
- **AWS Control Tower** sets up a multi-account landing zone with log-archive and audit accounts, guardrails and account vending.
- **IAM Identity Center** gives people single sign-on to all accounts with short-lived credentials, replacing IAM users and access keys.

A common layout gives security tooling, logging, shared networking, and each workload's development, staging and production environments their own accounts. See [Security & Identity](security.html).

### Shared responsibility

AWS secures the cloud itself: facilities, hardware, the hypervisor and the managed-service software. You secure what you put in it. The line between the two moves with the service.

<figure class="fig fig--wide">
<svg viewBox="0 0 750 270" role="img" aria-label="Table of who manages each layer for EC2, Fargate, Lambda, RDS and S3: the customer always owns data and access policy, and AWS takes over more layers from left to right">
  <text class="th" x="234" y="30" text-anchor="middle">EC2</text>
  <text class="th" x="346" y="30" text-anchor="middle">ECS on Fargate</text>
  <text class="th" x="458" y="30" text-anchor="middle">Lambda</text>
  <text class="th" x="570" y="30" text-anchor="middle">RDS</text>
  <text class="th" x="682" y="30" text-anchor="middle">S3, DynamoDB</text>
  <text x="164" y="67" text-anchor="end">Data and access policy</text>
  <rect class="w2" x="181" y="47" width="106" height="30" rx="4"/>
  <text x="234" y="67" text-anchor="middle">You</text>
  <rect class="w2" x="293" y="47" width="106" height="30" rx="4"/>
  <text x="346" y="67" text-anchor="middle">You</text>
  <rect class="w2" x="405" y="47" width="106" height="30" rx="4"/>
  <text x="458" y="67" text-anchor="middle">You</text>
  <rect class="w2" x="517" y="47" width="106" height="30" rx="4"/>
  <text x="570" y="67" text-anchor="middle">You</text>
  <rect class="w2" x="629" y="47" width="106" height="30" rx="4"/>
  <text x="682" y="67" text-anchor="middle">You</text>
  <text x="164" y="103" text-anchor="end">Application code</text>
  <rect class="w2" x="181" y="83" width="106" height="30" rx="4"/>
  <text x="234" y="103" text-anchor="middle">You</text>
  <rect class="w2" x="293" y="83" width="106" height="30" rx="4"/>
  <text x="346" y="103" text-anchor="middle">You</text>
  <rect class="w2" x="405" y="83" width="106" height="30" rx="4"/>
  <text x="458" y="103" text-anchor="middle">You</text>
  <text class="t2" x="570" y="103" text-anchor="middle">none</text>
  <text class="t2" x="682" y="103" text-anchor="middle">none</text>
  <text x="164" y="139" text-anchor="end">Runtime, libraries</text>
  <rect class="w2" x="181" y="119" width="106" height="30" rx="4"/>
  <text x="234" y="139" text-anchor="middle">You</text>
  <rect class="w2" x="293" y="119" width="106" height="30" rx="4"/>
  <text x="346" y="139" text-anchor="middle">You</text>
  <rect class="w1" x="405" y="119" width="106" height="30" rx="4"/>
  <text x="458" y="139" text-anchor="middle">AWS</text>
  <rect class="w1" x="517" y="119" width="106" height="30" rx="4"/>
  <text x="570" y="139" text-anchor="middle">AWS</text>
  <rect class="w1" x="629" y="119" width="106" height="30" rx="4"/>
  <text x="682" y="139" text-anchor="middle">AWS</text>
  <text x="164" y="175" text-anchor="end">Operating system</text>
  <rect class="w2" x="181" y="155" width="106" height="30" rx="4"/>
  <text x="234" y="175" text-anchor="middle">You</text>
  <rect class="w1" x="293" y="155" width="106" height="30" rx="4"/>
  <text x="346" y="175" text-anchor="middle">AWS</text>
  <rect class="w1" x="405" y="155" width="106" height="30" rx="4"/>
  <text x="458" y="175" text-anchor="middle">AWS</text>
  <rect class="w1" x="517" y="155" width="106" height="30" rx="4"/>
  <text x="570" y="175" text-anchor="middle">AWS</text>
  <rect class="w1" x="629" y="155" width="106" height="30" rx="4"/>
  <text x="682" y="175" text-anchor="middle">AWS</text>
  <text x="164" y="211" text-anchor="end">Capacity and scaling</text>
  <rect class="w2" x="181" y="191" width="106" height="30" rx="4"/>
  <text x="234" y="211" text-anchor="middle">You</text>
  <rect class="box" x="293" y="191" width="106" height="30" rx="4"/>
  <text x="346" y="211" text-anchor="middle">Shared</text>
  <rect class="w1" x="405" y="191" width="106" height="30" rx="4"/>
  <text x="458" y="211" text-anchor="middle">AWS</text>
  <rect class="box" x="517" y="191" width="106" height="30" rx="4"/>
  <text x="570" y="211" text-anchor="middle">Shared</text>
  <rect class="w1" x="629" y="191" width="106" height="30" rx="4"/>
  <text x="682" y="211" text-anchor="middle">AWS</text>
  <text x="164" y="247" text-anchor="end">Hardware, facilities</text>
  <rect class="w1" x="181" y="227" width="106" height="30" rx="4"/>
  <text x="234" y="247" text-anchor="middle">AWS</text>
  <rect class="w1" x="293" y="227" width="106" height="30" rx="4"/>
  <text x="346" y="247" text-anchor="middle">AWS</text>
  <rect class="w1" x="405" y="227" width="106" height="30" rx="4"/>
  <text x="458" y="247" text-anchor="middle">AWS</text>
  <rect class="w1" x="517" y="227" width="106" height="30" rx="4"/>
  <text x="570" y="247" text-anchor="middle">AWS</text>
  <rect class="w1" x="629" y="227" width="106" height="30" rx="4"/>
  <text x="682" y="247" text-anchor="middle">AWS</text>
</svg>
<figcaption>Who patches, scales and secures each layer. "Shared" means AWS does the work inside limits you set, such as task counts or instance class. The top row never moves.</figcaption>
</figure>

Moving to the right reduces operational work but not responsibility for data. Most breaches of AWS environments come from the top row: over-broad IAM permissions, leaked access keys and publicly exposed storage.

### Pricing model

Every service meters some mix of four things. Knowing which one dominates tells you what to optimize.

| Meter | Examples (US East, December 2026) | How to reduce it |
|---|---|---|
| **Time provisioned** | m8g.large, USD 0.090 per hour; NAT gateway, USD 0.045 per hour | Stop idle resources, right-size, commit with Savings Plans, or use Spot |
| **Requests and work done** | Lambda, USD 0.20 per million requests plus GB-seconds; DynamoDB, USD 0.625 per million writes | Batch, cache, shorten |
| **Data stored** | S3 Standard, USD 0.023 per GB-month; gp3, USD 0.08 | Lifecycle rules, deletion |
| **Data moved** | Internet egress, USD 0.09 per GB after the first 100 GB a month; between AZs, USD 0.01 per GB in each direction; inbound, free | Endpoints, a CDN, AZ-local traffic |

The last row surprises people most, because it depends on architecture rather than on any one resource. **Savings Plans and Reserved Instances** discount steady usage in exchange for a one- or three-year commitment, and **Spot** discounts spare capacity that can be reclaimed with two minutes' notice. New accounts receive up to USD 200 in credits. Set a budget alert before launching anything; [Cost Optimization](cost.html) shows how.

### Well-Architected Framework

The **AWS Well-Architected Framework** is AWS's review checklist, organized into six pillars: operational excellence, security, reliability, performance efficiency, cost optimization and sustainability. The Well-Architected Tool in the console walks a workload through the questions and records improvement items. Its main value is in making trade-offs explicit, such as paying for a third AZ to gain reliability.

## How the services fit together

A typical web workload draws on every guide at once. Requests enter through the edge, run on compute in private subnets, and store state in managed databases and S3. Security controls govern every layer, and code and monitoring wrap the whole system.

```mermaid
flowchart LR
    Users([Users]) --> Edge["Edge<br/>Route 53, CloudFront,<br/>ALB or API Gateway"]
    Edge --> Compute["Compute<br/>EC2, ECS, Lambda"]
    Compute --> DB["Databases<br/>Aurora, DynamoDB,<br/>ElastiCache"]
    Compute --> Storage["Storage<br/>S3, EBS, EFS"]
    Compute --> Msg["Messaging<br/>SQS, SNS, EventBridge"]
    Msg --> Compute
```

## Learning path

| Stage | Build this | Guides |
|---|---|---|
| **Foundations** | A secured account with a budget, and one small application on Lambda or a container with a managed database | [Security](security.html), [Compute](compute.html), [Storage](storage.html) |
| **Production-ready** | The same application across three AZs behind a load balancer, defined in code, with alarms | [Networking](networking.html), [IaC](iac.html), [Monitoring](monitoring.html) |
| **Scale and efficiency** | Queues between services, caching, a data model that matches the queries, and a bill you can explain | [Databases](databases.html), [Cost](cost.html) |
| **Organization-wide** | Many accounts with central guardrails, shared networking and a tested recovery plan | [Architecture](architecture.html) |

## See also

- [Terraform](../terraform/): infrastructure as code across providers
- [Kubernetes](../kubernetes/): container orchestration, including the concepts behind EKS
- [Networking Fundamentals](../networking/): the protocols underneath VPC design
- [Distributed Systems](../../distributed-systems/): consistency, replication and failure handling
