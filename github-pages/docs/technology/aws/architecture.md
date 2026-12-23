---
layout: docs
title: "AWS: Architecture & Case Studies"
description: "Six reference architectures from static sites to multi-Region, and what real outages and migrations teach about failure isolation."
permalink: /docs/technology/aws/architecture.html
---

AWS services are building blocks; reliability, cost and operability come from how they are put together. This page gives the design principles, six reference architectures in rough order of complexity, and case studies in which the principles were tested. Start with the simplest pattern that meets your requirements. Each step up buys something specific and adds something else to operate.

## Design Principles

### The Well-Architected Framework

AWS's **Well-Architected Framework** organizes design review around six pillars. It is less a checklist than a set of questions to ask of every workload; the free **Well-Architected Tool** in the console records the answers and tracks remediation.

| Pillar | Central question | Typical practices |
|--------|------------------|-------------------|
| **Operational excellence** | Can we run, observe, and change this safely? | Infrastructure as code, small reversible deployments, runbooks, post-incident reviews |
| **Security** | Is every layer protected and every action attributable? | Least-privilege IAM, encryption everywhere, centralized logging, multi-account isolation |
| **Reliability** | Does it recover from failure and scale with demand? | Multi-AZ by default, health checks and automatic replacement, backups tested by restore, quotas monitored |
| **Performance efficiency** | Are we using the right resource types, and do we re-evaluate them? | Managed and serverless services, caching, current instance generations, load testing |
| **Cost optimization** | Do we pay only for the value we get? | Right-sizing, commitments for steady load, Spot, scaling to zero, cost attribution (see [Cost Optimization](cost.html)) |
| **Sustainability** | Are we minimizing the resources needed per unit of work? | High utilization, efficient instance types (such as Graviton), data lifecycle policies |

### Fault isolation boundaries

AWS is built from nested failure domains: data centers inside Availability Zones, zones inside Regions. An architecture survives the loss of a boundary only if it spans it.

- **Availability Zones** have independent power, cooling, and networking, and are close enough for synchronous replication. Running across **at least two AZs, preferably three**, is the baseline for production.
- **Regions** are fully independent. Spanning Regions protects against Regional events but brings asynchronous replication, higher latency between copies, and much more operational complexity; it is justified by explicit recovery objectives, not by default.
- **Cells** are copies of a whole stack that each serve a subset of customers or traffic. A bad deployment or poison request then affects one cell rather than everyone. AWS uses cell-based designs extensively in its own services.
- **Static stability** means a system keeps working during a failure *without* needing to make changes, for example by pre-provisioning enough capacity in the surviving AZs instead of relying on launching new instances during an incident (control-plane APIs are often the first thing to degrade).

<figure class="fig fig--small">
<svg viewBox="0 0 710 232" role="img" aria-label="Capacity per zone needed to survive the loss of one zone with two, three and four zones">
  <text class="th" x="122" y="20" text-anchor="middle">2 AZs</text>
  <rect class="w2" x="70" y="45" width="48" height="125" rx="3"/>
  <text x="94" y="112.5" text-anchor="middle">100%</text>
  <rect class="w1" x="126" y="45" width="48" height="125" rx="3"/>
  <text x="150" y="112.5" text-anchor="middle">100%</text>
  <text x="122" y="190" text-anchor="middle">pay for 200%</text>
  <text class="th" x="318" y="20" text-anchor="middle">3 AZs</text>
  <rect class="w2" x="238" y="107.5" width="48" height="62.5" rx="3"/>
  <text x="262" y="143.75" text-anchor="middle">50%</text>
  <rect class="w1" x="294" y="107.5" width="48" height="62.5" rx="3"/>
  <text x="318" y="143.75" text-anchor="middle">50%</text>
  <rect class="w1" x="350" y="107.5" width="48" height="62.5" rx="3"/>
  <text x="374" y="143.75" text-anchor="middle">50%</text>
  <text x="318" y="190" text-anchor="middle">pay for 150%</text>
  <text class="th" x="570" y="20" text-anchor="middle">4 AZs</text>
  <rect class="w2" x="462" y="128.333" width="48" height="41.6667" rx="3"/>
  <text x="486" y="154.167" text-anchor="middle">33%</text>
  <rect class="w1" x="518" y="128.333" width="48" height="41.6667" rx="3"/>
  <text x="542" y="154.167" text-anchor="middle">33%</text>
  <rect class="w1" x="574" y="128.333" width="48" height="41.6667" rx="3"/>
  <text x="598" y="154.167" text-anchor="middle">33%</text>
  <rect class="w1" x="630" y="128.333" width="48" height="41.6667" rx="3"/>
  <text x="654" y="154.167" text-anchor="middle">33%</text>
  <text x="570" y="190" text-anchor="middle">pay for 133%</text>
  <path class="axis" d="M52 170H700"/>
  <text class="t2" x="8" y="49">100%</text>
  <path class="grid" d="M44 45H700"/>
  <text class="t2" x="70" y="220">Lose any one zone (first bar in each group) and the rest still add up to 100% of peak.</text>
</svg>
<figcaption>Static stability as arithmetic: with <i>n</i> zones each must run 1/(<i>n</i> − 1) of peak. Going from two zones to three cuts the standing overhead from 100% to 50%, which is why three is the usual choice.</figcaption>
</figure>

Relying on Auto Scaling to add the missing third after a zone fails is cheaper, but it bets on being able to launch instances during an outage, when everyone else in the Region is trying to do the same.

## Reference Architectures

### Pattern 1: Static website

A static site (documentation, marketing, a single-page application) needs no servers at all.

```mermaid
flowchart LR
    U([Users]) -->|DNS| R53[Route 53]
    U -->|HTTPS| CF[CloudFront<br/>ACM certificate, WAF]
    CF -->|Origin Access Control| S3[(S3 bucket<br/>private)]
    CF -. optional .-> Fn[CloudFront Functions<br/>redirects, headers]
```

| Component | Role |
|-----------|------|
| **S3** | Stores the built files; the bucket stays private |
| **CloudFront** | Serves content from edge locations, terminates TLS with an **ACM** certificate (issued in us-east-1 for CloudFront), caches aggressively |
| **Origin Access Control (OAC)** | Lets only CloudFront read the bucket; replaces the older Origin Access Identity |
| **Route 53** | Alias records pointing the domain at the distribution |

Use the S3 REST endpoint with OAC rather than the S3 *website* endpoint, which supports only HTTP and requires a public bucket. Cost is typically a few dollars a month or less for modest traffic. **Evolution:** add API Gateway and Lambda (Pattern 3) for dynamic features.

### Pattern 2: Three-tier web application

The classic presentation / application / data split, deployed across AZs.

```mermaid
flowchart TB
    U([Users]) --> CF[CloudFront + WAF]
    CF --> ALB
    subgraph VPC[VPC]
        subgraph Pub[Public subnets, AZ a and b]
            ALB[Application Load Balancer]
            NAT[NAT gateways]
        end
        subgraph App[Private app subnets]
            A1[App instance or task<br/>AZ a]
            A2[App instance or task<br/>AZ b]
        end
        subgraph Data[Private data subnets]
            DB1[(Aurora writer<br/>AZ a)]
            DB2[(Aurora replica<br/>AZ b)]
            Cache[(ElastiCache<br/>Multi-AZ)]
        end
    end
    ALB --> A1
    ALB --> A2
    A1 --> DB1
    A2 --> DB1
    A1 -. reads .-> DB2
    A1 --> Cache
    A2 --> Cache
    A1 -. outbound .-> NAT
```

| Tier | Services | Notes |
|------|----------|-------|
| Edge | CloudFront, AWS WAF | Caches static assets; filters common attacks before they reach the VPC |
| Load balancing | Application Load Balancer | Spans public subnets in each AZ; health checks drive replacement |
| Application | EC2 Auto Scaling group, or ECS/EKS services | Stateless; sessions in ElastiCache or DynamoDB so any instance can serve any user |
| Data | RDS Multi-AZ or Aurora; ElastiCache | Private subnets only; security groups allow traffic from the app tier alone |

Keep the application tier stateless so scaling and replacement are routine. Add VPC gateway endpoints for S3 and DynamoDB so that traffic avoids NAT charges. **Evolution:** move the app tier to containers on Fargate, or split hot paths into serverless functions.

### Pattern 3: Serverless API and event-driven processing

```mermaid
flowchart LR
    C([Clients]) --> APIGW[API Gateway<br/>auth, throttling]
    APIGW --> F1[Lambda<br/>order API]
    F1 --> DDB[(DynamoDB)]
    F1 -->|OrderPlaced event| EB[EventBridge bus]
    EB --> Q1[SQS queue] --> F2[Lambda<br/>payment]
    EB --> Q2[SQS queue] --> F3[Lambda<br/>notifications]
    EB --> SF[Step Functions<br/>fulfilment workflow]
    DDB -. stream .-> F4[Lambda<br/>projections / search index]
```

| Component | Role |
|-----------|------|
| **API Gateway** (or Lambda function URLs, or an ALB) | HTTP front door with authentication (Cognito, JWT, IAM) and throttling |
| **Lambda** | One function per bounded piece of logic |
| **DynamoDB** | Storage that scales with Lambda without connection limits |
| **EventBridge** | Routes domain events to consumers by rule, decoupling producers from consumers |
| **SQS** | Buffers work between services, absorbs bursts, and retries with a dead-letter queue |
| **Step Functions** / Lambda durable functions | Multi-step workflows with retries, timeouts, and compensation |

Each part scales independently and costs nothing when idle. The engineering burden moves to the seams: **make every consumer idempotent** (events can be delivered more than once), set dead-letter queues and alarms on them, propagate trace context (X-Ray or OpenTelemetry), and watch for downstream systems that cannot scale as fast as Lambda. Very fine-grained decomposition has real overhead; see the [Prime Video case](#prime-video-when-serverless-granularity-costs-too-much) below.

### Pattern 4: Data and analytics pipeline

```mermaid
flowchart LR
    KDS[Kinesis Data Streams<br/>or Amazon MSK]
    DMS[DMS / zero-ETL<br/>database changes]
    KDS --> FH[Amazon Data Firehose]
    KDS --> Flink[Managed Service for<br/>Apache Flink: real-time]
    FH --> Lake[(S3 data lake<br/>Parquet / Apache Iceberg)]
    DMS --> Lake
    Lake --> Cat[Glue Data Catalog<br/>+ Lake Formation permissions]
    Cat --> Q[Athena, Redshift,<br/>EMR, Quick Sight]
```

The design separates **ingestion**, **storage**, **cataloguing**, and **compute**, so each scales and is paid for independently, and the lake in S3 remains the durable source of truth. Current practice stores analytical tables in an open table format, usually **Apache Iceberg** (managed natively by **S3 Tables**), which adds transactions, schema evolution, and time travel on top of Parquet files and lets Athena, Redshift, EMR, and non-AWS engines share the same data. Older material uses other names for three of these: Kinesis Data Firehose (now Amazon Data Firehose), Kinesis Data Analytics (Managed Service for Apache Flink) and QuickSight (Quick Sight, part of the Quick suite).

### Pattern 5: Container microservices

```mermaid
flowchart TB
    U([Clients]) --> ALB[ALB / API Gateway]
    subgraph Cluster[ECS cluster or EKS cluster]
        S1[Service A<br/>Fargate tasks]
        S2[Service B<br/>Fargate tasks]
        S3[Service C<br/>Managed Instances / nodes]
    end
    ALB --> S1
    S1 <-->|Service Connect or<br/>VPC Lattice| S2
    S2 <--> S3
    ECR[(ECR images)] -.-> Cluster
    CICD[CI/CD pipeline] -->|push image,<br/>update service| ECR
    S1 --> D1[(Service A's database)]
    S2 --> D2[(Service B's database)]
```

| Concern | AWS option |
|---------|------------|
| Orchestration | **ECS** for simplicity and deep AWS integration; **EKS** for the Kubernetes API and ecosystem |
| Capacity | **Fargate** by default; ECS Managed Instances, EKS Auto Mode, or Karpenter-managed nodes for specialised hardware or density |
| Images | **ECR** with image scanning and immutable tags |
| Service-to-service traffic | **ECS Service Connect** (ECS), **VPC Lattice** (across VPCs, accounts, and compute types), or Istio/Linkerd on EKS |
| Discovery | **AWS Cloud Map** (used by Service Connect) or Kubernetes DNS |
| Deployment | Rolling or blue/green with automatic rollback on alarms |

**AWS App Mesh**, previously the standard answer for a managed service mesh, reached end of support on 30 September 2026. Service Connect and VPC Lattice are the replacements. Give each service its own datastore so teams can deploy independently, and resist splitting services more finely than team boundaries require.

### Pattern 6: Multi-Region

Multi-Region designs are chosen from a spectrum defined by the **recovery point objective (RPO)**, how much data loss is acceptable, and the **recovery time objective (RTO)**, how long recovery may take:

| Strategy | Secondary Region runs | Typical RPO / RTO | Relative cost |
|----------|-----------------------|-------------------|---------------|
| **Backup and restore** | Nothing; backups are copied there | Hours / hours to a day | Lowest |
| **Pilot light** | Data replication only; compute is off or at zero | Minutes / tens of minutes | Low |
| **Warm standby** | A scaled-down but working copy of the full stack | Seconds to minutes / minutes | Medium |
| **Multi-site active/active** | Full stacks serving live traffic in every Region | Near zero (zero with synchronous stores) / near zero | Highest |

```mermaid
flowchart TB
    U([Users worldwide]) --> R53[Route 53 latency routing<br/>+ health checks, or Global Accelerator]
    R53 --> RA
    R53 --> RB
    subgraph RA[Region A]
        AppA[App tier] --> DDBA[(DynamoDB<br/>global table replica)]
        AppA --> AurA[(Aurora Global DB<br/>primary)]
    end
    subgraph RB[Region B]
        AppB[App tier] --> DDBB[(DynamoDB<br/>global table replica)]
        AppB --> AurB[(Aurora Global DB<br/>secondary, read-only)]
    end
    DDBA <-->|replication| DDBB
    AurA -->|storage replication,<br/>typically under 1 s| AurB
```

Data is the hard part. DynamoDB global tables accept writes in every Region (last-writer-wins by default, or multi-Region strong consistency across three Regions); Aurora Global Database has one writer Region and promotes a secondary on failover; Aurora DSQL offers active-active strongly consistent SQL across peered Regions. Whatever the store, the application must tolerate replication lag or pay the latency of synchronous replication.

Operational rules that separate multi-Region designs that work from those that do not:

- **Fail over with data-plane actions** (health-check-driven DNS, Application Recovery Controller routing controls) rather than by creating resources during the incident.
- **Exercise the failover regularly**, including failing back, for example with AWS Fault Injection Service. Assume an untested secondary Region does not work.
- **Audit hidden dependencies** on a single Region: identity providers, CI/CD, secrets, DNS management, and global services whose control planes live in one Region.

## Case Studies

The following are drawn from the companies' own engineering publications and AWS's public post-event summaries. Figures are as published at the time.

### Netflix: cloud-native from the ground up

**Background.** After a major database corruption in 2008 halted DVD shipping for three days, Netflix decided to move off its own data centers. The migration to AWS took until January 2016 and was deliberately *not* a lift-and-shift: Netflix rebuilt nearly all of its technology as hundreds of microservices, moved from a monolithic relational database to distributed NoSQL stores, and adopted continuous delivery.

**What runs where.** AWS hosts the control plane: sign-up, browsing, personalization, recommendations, playback authorization, and the data platform. The video bytes themselves do **not** come from AWS; they are served by **Open Connect**, Netflix's own CDN of appliances placed inside ISP networks and at interconnection points. This split, a cloud control plane with a purpose-built delivery network, is common at very large media scale.

**Resilience practices.**

- **Chaos engineering.** Chaos Monkey (introduced in 2011, open-sourced in 2012) randomly terminates production instances so that every service is built to survive instance loss. Later tools extended this to larger failures, up to evacuating an entire AWS Region (Chaos Kong).
- **Multi-Region active-active.** Netflix runs its services in several AWS Regions, each able to take over another's traffic, with data replicated between Regions by its Cassandra and EVCache tiers.
- **Open-source tooling** such as Spinnaker (continuous delivery), Eureka (discovery), and Zuul (edge gateway) came out of this work.

**Lesson.** Resilience came from assuming failure is constant and testing that assumption continuously in production, not from any single AWS feature.

Source: [Completing the Netflix Cloud Migration](https://about.netflix.com/en/news/completing-the-netflix-cloud-migration) (Netflix, 2016).

### Slack: sharding and cellular architecture

**Data tier.** Slack originally sharded MySQL by workspace. As large enterprise customers grew beyond what one shard could hold, and products such as shared channels between organizations broke the one-workspace-per-shard assumption, Slack migrated to **Vitess**, which shards MySQL flexibly (for example by channel) behind a single query interface. The migration ran from 2017 to the end of 2020; at the time Vitess served about 2.3 million queries per second at peak.

**Gray AZ failure.** On 30 June 2021 a network problem in a single AZ caused user-visible errors even though Slack ran across several AZs: the failure was partial, so health checks did not remove the bad AZ, and services kept sending it traffic. Slack's response was to restructure into **AZ-aligned cells**:

```mermaid
flowchart TB
    Edge[Edge load balancers - Envoy<br/>weighted by AZ] --> CA
    Edge --> CB
    Edge --> CC
    subgraph CA[Cell: AZ a]
        SA[Services] --> DA[(Data replicas)]
    end
    subgraph CB[Cell: AZ b]
        SB[Services] --> DB[(Data replicas)]
    end
    subgraph CC[Cell: AZ c - drained]
        SC[Services] --> DC[(Data replicas)]
    end
    Op([Operator or automation]) -->|set AZ c weight to 0| Edge
```

Services talk only to other services in the same AZ, so an AZ can be removed from service by changing edge weights. Drains propagate in seconds, against a goal of removing traffic from an impaired AZ in under five minutes.

**Lesson.** Multi-AZ deployment is not the same as AZ fault isolation. Being able to *drain* a failure domain quickly, without diagnosing it first, handles partial failures that health checks miss.

Sources: [Scaling Datastores at Slack with Vitess](https://slack.engineering/scaling-datastores-at-slack-with-vitess/) (2020); [Slack's Migration to a Cellular Architecture](https://slack.engineering/slacks-migration-to-a-cellular-architecture/) (2023).

### Prime Video: when serverless granularity costs too much

In 2023 Amazon's Prime Video team described a stream-quality monitoring tool originally built as distributed components orchestrated by **Step Functions**, with **Lambda** functions exchanging video frames through **S3**. At scale, the per-state-transition orchestration charges and the S3 traffic between steps dominated cost, and the system hit scaling limits well below its target load. The team consolidated the components into a single process running on **ECS**, passing data in memory, and reported infrastructure cost reductions of over 90% while scaling further.

**Lesson.** The right granularity depends on the data flow. Serverless orchestration is cheap for coarse-grained, event-driven steps, and expensive when high-volume data has to cross a network boundary between every step. Reassess the decomposition when the workload's shape changes.

### AWS us-east-1, October 2025: Regional dependencies

Late on 19 October 2025, a latent race condition in DynamoDB's automated DNS management removed every IP address from the service's endpoint in US East (N. Virginia). DynamoDB itself was back in under three hours. Many AWS services depend on it internally, though, and their recovery took until the next afternoon.

<figure class="fig fig--wide">
<svg viewBox="0 0 724 278" role="img" aria-label="Gantt chart of the October 2025 us-east-1 event by service">
  <path class="grid" d="M168.4 10V232"/>
  <text class="t2" x="168.361" y="250" text-anchor="middle">0:00</text>
  <path class="grid" d="M241.8 10V232"/>
  <text class="t2" x="241.803" y="250" text-anchor="middle">2:00</text>
  <path class="grid" d="M315.2 10V232"/>
  <text class="t2" x="315.246" y="250" text-anchor="middle">4:00</text>
  <path class="grid" d="M388.7 10V232"/>
  <text class="t2" x="388.689" y="250" text-anchor="middle">6:00</text>
  <path class="grid" d="M462.1 10V232"/>
  <text class="t2" x="462.131" y="250" text-anchor="middle">8:00</text>
  <path class="grid" d="M535.6 10V232"/>
  <text class="t2" x="535.574" y="250" text-anchor="middle">10:00</text>
  <path class="grid" d="M609.0 10V232"/>
  <text class="t2" x="609.016" y="250" text-anchor="middle">12:00</text>
  <path class="grid" d="M682.5 10V232"/>
  <text class="t2" x="682.459" y="250" text-anchor="middle">14:00</text>
  <text x="140" y="36" text-anchor="end">DynamoDB</text>
  <rect class="w2" x="161.016" y="20" width="105.268" height="24" rx="3"/>
  <text class="t2" x="167.016" y="37">API unreachable</text>
  <text x="140" y="72" text-anchor="end">STS</text>
  <rect class="w2" x="162.852" y="56" width="53.8579" height="24" rx="3"/>
  <rect class="w2" x="481.104" y="56" width="53.8579" height="24" rx="3"/>
  <text x="140" y="108" text-anchor="end">EC2 launches</text>
  <rect class="w2" x="161.016" y="92" width="208.087" height="24" rx="3"/>
  <text class="t2" x="167.016" y="109">fail</text>
  <rect class="w4" x="369.104" y="92" width="307.235" height="24" rx="3"/>
  <text class="t2" x="375.104" y="109">throttled, new hosts without network until 10:36</text>
  <text x="140" y="144" text-anchor="end">Network LB</text>
  <rect class="w4" x="370.328" y="128" width="317.639" height="24" rx="3"/>
  <text class="t2" x="376.328" y="145">health checks flap, then failover off at 9:36</text>
  <text x="140" y="180" text-anchor="end">Lambda</text>
  <rect class="w2" x="162.852" y="164" width="93.6393" height="24" rx="3"/>
  <text class="t2" x="168.852" y="181">errors</text>
  <rect class="w4" x="256.492" y="164" width="132.197" height="24" rx="3"/>
  <text class="t2" x="262.492" y="181">SQS backlog</text>
  <rect class="w4" x="427.858" y="164" width="263.781" height="24" rx="3"/>
  <text class="t2" x="433.858" y="181">short of capacity, throttled</text>
  <text x="140" y="216" text-anchor="end">ECS, EKS, Fargate</text>
  <rect class="w4" x="159.18" y="200" width="535.519" height="24" rx="3"/>
  <text class="t2" x="165.18" y="217">container launches fail or lag</text>
  <path class="s1 dash" d="M257.1 8V232"/>
  <text class="t2" x="261.104" y="270">DNS restored 2:25</text>
  <text class="t2" x="609.016" y="270" text-anchor="middle">20 October 2025, Pacific time</text>
</svg>
<figcaption>The root fault lasted under three hours; the tail lasted almost twelve more. EC2 had lost the leases on its own hosts and collapsed while rebuilding them, and that congestion then broke load balancer health checks. Times from the AWS post-event summary.</figcaption>
</figure>

**Lessons.**

- A single-Region architecture inherits the availability of that Region's shared dependencies, however many AZs it spans.
- Recovery plans that need to **launch** capacity or **change** configuration during an incident are exposed to the same control-plane impairments; static stability (pre-provisioned capacity, data-plane failover) is what kept well-prepared workloads running.
- Identity and authentication paths (STS, SSO) are dependencies too; check that failover procedures can run when they are degraded.

Source: [Summary of the Amazon DynamoDB Service Disruption in the Northern Virginia (US-EAST-1) Region](https://aws.amazon.com/message/101925/) (AWS, 2025).

### 2026: when a zone, or two, really is lost

Two events in 2026 were physical. On 7 May a cooling failure in one us-east-1 zone (`use1-az4`) overheated racks, which shut down and took their EC2 instances and EBS volumes with them; other zones kept running, and AWS shifted traffic away from the affected one. This is the case that multi-AZ design is built for.

The other is not. On 1 March drone strikes [hit two of the three zones](https://www.theregister.com/2026/03/02/amazon_outages_middle_east/) of the UAE Region (`me-central-1`) and damaged a site in Bahrain (`me-south-1`). AWS advised customers to restore from backups in other Regions and to move workloads out.

**Lessons.**

- Zones are independent with respect to power, cooling and networking. They are not independent with respect to events on the scale of a city.
- Quorum systems spread over three zones survive the loss of one, not two.
- Keep a copy of data and of the means to rebuild (templates, images, secrets) in another Region, even when the recovery objective is as loose as a day. If data must stay in one country that has a single Region, decide in advance what happens when that Region is gone.

## See also

- [Database Services](databases.html) - RDS, Aurora, DynamoDB global tables
- [Networking & Content Delivery](networking.html) - VPC, load balancers, and CloudFront
- [Infrastructure as Code](iac.html) - Build these patterns with CloudFormation, CDK, or Terraform
- [Resilience Patterns](../../distributed-systems/resilience-patterns.html) - Bulkheads, retries, and circuit breakers in general
