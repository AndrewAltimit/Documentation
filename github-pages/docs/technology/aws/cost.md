---
layout: docs
title: "AWS: Cost Optimization"
description: "Where AWS spend comes from, how to see it, and how to size the commitments and design choices that reduce it."
permalink: /docs/technology/aws/cost.html
---

AWS bills for what you provision and what you move, not for what you meant to use. Two habits remove most waste: look at where the bytes and the idle hours go before buying any discount, and size commitments with arithmetic instead of by feel. Prices of individual services are on the [Compute](compute.html#purchasing-options), [Storage](storage.html) and [Database](databases.html) pages.

## Where the Money Goes

Most AWS bills are dominated by a few categories:

| Cost driver | What is billed | Frequent sources of waste |
|-------------|----------------|---------------------------|
| **Compute** | Instance-seconds (EC2, RDS, ElastiCache, OpenSearch), vCPU/GB-seconds (Fargate, Lambda) | Over-sized instances, idle non-production environments, no commitment coverage for steady load |
| **Storage** | GB-months by storage class, plus requests and retrievals | Everything in S3 Standard, unattached EBS volumes, old snapshots, logs kept forever |
| **Data transfer** | GB leaving AWS, crossing Regions, or crossing AZs; NAT gateway processing | Chatty cross-AZ traffic, S3/DynamoDB traffic routed through NAT, uncached internet egress |
| **Idle managed resources** | Hourly charges regardless of use | NAT gateways, load balancers, public IPv4 addresses, provisioned databases in test accounts |
| **Licensing and support** | Per-hour licence-included instances, support plan percentage | Windows/SQL Server licence-included instances where BYOL or Linux would do |

Support plans are changing: the Developer, Business and Enterprise On-Ramp plans end on 1 January 2027 (outside GovCloud); their successors are Business Support+ (from 29 USD per account per month) and Enterprise Support (from 5,000 USD per month).

### Data transfer

Data transfer is the line item teams most often fail to predict, because it depends on architecture and not on any single resource. Inbound traffic from the internet is free. The rest depends on the path:

<figure class="fig fig--wide">
<svg viewBox="0 0 760 254" role="img" aria-label="Bar chart of the cost of moving one terabyte along eight paths, from zero to 135 dollars">
  <text x="262" y="27" text-anchor="end">Same AZ, private addresses</text>
  <path class="axis" d="M270 12v22"/>
  <text class="th" x="278" y="28">$0</text>
  <text x="262" y="57" text-anchor="end">S3 or DynamoDB via gateway endpoint</text>
  <path class="axis" d="M270 42v22"/>
  <text class="th" x="278" y="58">$0</text>
  <text x="262" y="87" text-anchor="end">S3 to CloudFront</text>
  <path class="axis" d="M270 72v22"/>
  <text class="th" x="278" y="88">$0</text>
  <text x="262" y="117" text-anchor="end">Between AZs in one Region</text>
  <rect class="w1" x="270" y="102" width="47" height="22" rx="3"/>
  <text class="th" x="325" y="118">$20</text>
  <text class="t2" x="363" y="118">$0.01 out + $0.01 in</text>
  <text x="262" y="147" text-anchor="end">us-east-1 to most other Regions</text>
  <rect class="w1" x="270" y="132" width="47" height="22" rx="3"/>
  <text class="th" x="325" y="148">$20</text>
  <text class="t2" x="363" y="148">$0.02</text>
  <text x="262" y="177" text-anchor="end">S3 through a NAT gateway, same Region</text>
  <rect class="w2" x="270" y="162" width="105.75" height="22" rx="3"/>
  <text class="th" x="383.75" y="178">$45</text>
  <text class="t2" x="421.75" y="178">$0.045 processing</text>
  <text x="262" y="207" text-anchor="end">To the internet</text>
  <rect class="w2" x="270" y="192" width="211.5" height="22" rx="3"/>
  <text class="th" x="489.5" y="208">$90</text>
  <text class="t2" x="527.5" y="208">$0.09, first 10 TB tier</text>
  <text x="262" y="237" text-anchor="end">To the internet through NAT</text>
  <rect class="w2" x="270" y="222" width="317.25" height="22" rx="3"/>
  <text class="th" x="595.25" y="238">$135</text>
  <text class="t2" x="639.25" y="238">$0.09 + $0.045</text>
</svg>
<figcaption>Cost of moving 1 TB (1,000 GB) at us-east-1 list prices, December 2026, before the 100 GB monthly free allowance and excluding hourly charges. Reading the same objects from S3 costs nothing through a gateway endpoint and 45 USD through NAT; the route table decides which.</figcaption>
</figure>

Consequences for design:

- **Gateway VPC endpoints for S3 and DynamoDB are free** and remove NAT processing charges for that traffic. Interface endpoints (PrivateLink) for other services cost an hourly fee plus a small per-GB charge, which is usually still cheaper than NAT for heavy traffic.
- **Cross-AZ traffic** is the price of high availability. Keep chatty service-to-service calls AZ-local where possible (topology-aware routing in Kubernetes, AZ-affinity in service discovery) while still deploying across AZs.
- **CloudFront** absorbs egress: transfer from AWS origins to CloudFront is free, and CloudFront's own egress is cheaper than EC2 egress and includes a monthly free allowance.
- **Public IPv4 addresses** cost 0.005 USD per hour each (about 3.65 USD a month), including idle Elastic IPs.

## The Cost Management Loop

Cost optimization is continuous. The FinOps Foundation describes it as three repeating phases; AWS tools map onto each.

```mermaid
flowchart LR
    Inform["Inform<br/>tags, Cost Explorer,<br/>CUR 2.0 / FOCUS exports"] --> Optimize["Optimize<br/>Cost Optimization Hub,<br/>Compute Optimizer, commitments"]
    Optimize --> Operate["Operate<br/>budgets, anomaly detection,<br/>tag and SCP policies"]
    Operate --> Inform
```

| Tool | Purpose |
|------|---------|
| **Cost Explorer** | Interactive charts and a query API over the last 13 months (up to 38 months at monthly granularity when enabled); forecasts; Savings Plans and RI recommendations |
| **AWS Budgets** | Thresholds on cost, usage, or commitment coverage/utilization, with email/SNS alerts and optional **budget actions** (apply an IAM policy or SCP, stop EC2/RDS instances) |
| **Cost Anomaly Detection** | Machine-learning monitors per service, account, cost category, or tag; alerts when spend deviates from the learned pattern |
| **Data Exports** | Scheduled billing data in S3: **CUR 2.0**, **FOCUS 1.2** (the vendor-neutral FinOps Open Cost and Usage Specification), cost optimization recommendations, and carbon emissions. Query with Athena or load into a BI tool |
| **Cost Optimization Hub** | Consolidates and de-duplicates savings opportunities (right-sizing, idle resources, Graviton migration, Savings Plans, RIs) across accounts and Regions, priced with your actual discounts |
| **AWS Compute Optimizer** | The engine behind rightsizing and idle recommendations for EC2, ASGs, EBS, Lambda, Fargate, RDS, and more |
| **Cost allocation tags and Cost Categories** | Attribute spend to teams, products, and environments |

Legacy Cost and Usage Reports (CUR) still work, but new setups should use CUR 2.0 through Data Exports, which has a fixed schema, supports SQL column selection, and can be delivered as Parquet.

### Querying costs

The Cost Explorer API answers most questions without an export:

```bash
# November 2026 cost by service
aws ce get-cost-and-usage \
  --time-period Start=2026-11-01,End=2026-12-01 \
  --granularity MONTHLY \
  --metrics UnblendedCost \
  --group-by Type=DIMENSION,Key=SERVICE \
  --query 'ResultsByTime[0].Groups[].[Keys[0],Metrics.UnblendedCost.Amount]' \
  --output text | sort -t$'\t' -k2 -rn | head -15
```

For resource-level or tag-level analysis over long periods, query a CUR 2.0 export with Athena:

```sql
-- Top resources by cost for one team tag in November 2026 (CUR 2.0 schema)
SELECT line_item_product_code          AS service,
       line_item_resource_id           AS resource,
       SUM(line_item_unblended_cost)   AS cost
FROM   cur2
WHERE  line_item_usage_start_date >= TIMESTAMP '2026-11-01 00:00:00'
  AND  line_item_usage_start_date <  TIMESTAMP '2026-12-01 00:00:00'
  AND  resource_tags['user_team'] = 'payments'
GROUP  BY 1, 2
ORDER  BY cost DESC
LIMIT  20;
```

## Budgets and Alerts

Every account, including sandboxes, should have a budget and an anomaly monitor from day one. They cost little or nothing (Cost Anomaly Detection has no charge) and they are the only thing standing between a misconfigured loop and a five-figure invoice.

```hcl
# Monthly budget with a forecast warning and an actual-spend alert
resource "aws_budgets_budget" "monthly" {
  name         = "${var.environment}-monthly"
  budget_type  = "COST"
  limit_amount = var.monthly_budget_usd
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 80
    threshold_type             = "PERCENTAGE"
    notification_type          = "FORECASTED"
    subscriber_email_addresses = [var.cost_alert_email]
  }

  notification {
    comparison_operator       = "GREATER_THAN"
    threshold                 = 100
    threshold_type            = "PERCENTAGE"
    notification_type         = "ACTUAL"
    subscriber_sns_topic_arns = [aws_sns_topic.cost_alerts.arn]
  }
}

# Per-service budget, e.g. to catch a runaway Lambda or data-transfer bill
resource "aws_budgets_budget" "per_service" {
  for_each     = var.service_budgets # { "AWS Lambda" = 200, "Amazon Elastic Compute Cloud - Compute" = 3000 }
  name         = "${var.environment}-${each.key}"
  budget_type  = "COST"
  limit_amount = each.value
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  cost_filter {
    name   = "Service"
    values = [each.key]
  }

  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 90
    threshold_type             = "PERCENTAGE"
    notification_type          = "ACTUAL"
    subscriber_email_addresses = [var.cost_alert_email]
  }
}

# Anomaly detection across all services, alerting on anomalies of 100 USD or more
resource "aws_ce_anomaly_monitor" "services" {
  name              = "${var.environment}-services"
  monitor_type      = "DIMENSIONAL"
  monitor_dimension = "SERVICE"
}

resource "aws_ce_anomaly_subscription" "services" {
  name             = "${var.environment}-anomalies"
  frequency        = "IMMEDIATE" # IMMEDIATE requires an SNS subscriber
  monitor_arn_list = [aws_ce_anomaly_monitor.services.arn]

  subscriber {
    type    = "SNS"
    address = aws_sns_topic.cost_alerts.arn
  }

  threshold_expression {
    dimension {
      key           = "ANOMALY_TOTAL_IMPACT_ABSOLUTE"
      match_options = ["GREATER_THAN_OR_EQUAL"]
      values        = ["100"]
    }
  }
}
```

The SNS topic needs a resource policy allowing `budgets.amazonaws.com` and `costalerts.amazonaws.com` to publish. Budgets also track **Savings Plans and RI utilization and coverage**, which is how to be alerted when a commitment is going unused.

## Commitment Discounts

Commitments trade flexibility for price: you agree to spend a fixed amount per hour (Savings Plans) or to run specific resources (Reserved Instances) for one or three years. Longer terms and more upfront payment give larger discounts. The maximum figures below need a three-year term, except for Database Savings Plans, which exist only as one-year, no-upfront plans.

| Commitment | Maximum discount | Applies to | Flexibility |
|------------|------------------|-----------|-------------|
| **Compute Savings Plans** | 66% | EC2, Fargate, Lambda | Any instance family, size, Region, OS, or tenancy |
| **EC2 Instance Savings Plans** | 72% | EC2 | One instance family in one Region; any size, OS, tenancy |
| **Database Savings Plans** | 35% serverless, 20% provisioned instances | Aurora, RDS, DynamoDB, ElastiCache (Valkey only), DocumentDB, Neptune, Keyspaces, Timestream (InfluxDB only), DMS, OpenSearch Service | Any engine, size or Region, but instances must be generation 7 or newer |
| **SageMaker AI Savings Plans** | 64% | SageMaker AI instances | Any instance family, size, Region, or component |
| **Reserved Instances / reserved nodes** | Up to about 72% | EC2, RDS, ElastiCache, OpenSearch, Redshift, MemoryDB, DynamoDB reserved capacity | Tied to instance attributes; Convertible EC2 RIs can be exchanged |

### Sizing a commitment

A commitment is billed every hour, used or not. Suppose the discount is 28%. Covering one more dollar per hour of usage costs 0.72 USD every hour and saves 1 USD in each hour that usage is there, so it pays if usage reaches that level at least 72% of the time. That gives the rule:

> **Commit up to the level that is in use at least (1 − discount) of the hours.** At a 28% discount that is close to the overnight floor. At 66% it is well up the side of the daily peak, and leaving some of the commitment idle at night is still the cheapest choice.
{: .key }

{% include lab.html id="commitment-sizing" title="Size a commitment" caption="It opens slightly above average usage, with idle commitment every night. Move the covered usage to the green dot, then raise the discount and watch the dot climb the side of the peak. Push the commitment past about $18 an hour, well short of the peak, and the bill is already above plain On-Demand." %}

With the opening load (a 10 USD/h base and a weekday peak 2.5 times as high) and a 28% discount, the best commitment covers about 10.4 USD/h and saves 19.9%. Covering the average, 14.1 USD/h, saves only 13.8%. The console asks for the *discounted* figure, so covering 10.4 USD/h of usage means entering 10.4 × 0.72 = 7.5 USD/h.

Two adjustments to the arithmetic. Usage you expect to shrink, or to move to Spot, should not be counted. And coverage from the lab assumes one discount rate, while real plans apply to the most heavily discounted usage first.

Practical guidance:

- **Right-size first, then commit.** A commitment locks in the current footprint; shrinking afterwards leaves the commitment underused.
- **Buy in tranches.** Purchase part of the recommended commitment every month or quarter instead of all at once, so commitments expire at staggered dates and track changing usage.
- **Prefer Compute Savings Plans** unless usage is certain to stay on one EC2 family in one Region; the extra discount of EC2 Instance Savings Plans rarely justifies the lock-in for evolving workloads.
- **Purchase from the management (payer) account** in AWS Organizations so discounts float to wherever matching usage occurs.
- **Watch utilization and coverage together.** Low utilization means you bought too much; 100% utilization with low coverage means you could buy more.
- **Mistakes are briefly reversible.** A plan with a commitment of 100 USD/h or less can be returned within seven days of purchase, in the same calendar month.

## Optimization Levers by Area

### Compute

| Lever | Typical effect | Notes |
|-------|----------------|-------|
| **Right-size** | Each size step down halves the instance price | Use Compute Optimizer with memory metrics from the CloudWatch agent; downsize one step at a time |
| **Move to Graviton** | AWS quotes up to 40% better price-performance; measure your workload | Needs arm64 builds; managed services (RDS, ElastiCache, OpenSearch, Lambda, Fargate) usually switch with a configuration change |
| **Spot** | Up to 90% off On-Demand | For interruptible, diversified workloads; see [Spot Instances](compute.html#spot-instances) |
| **Schedule non-production** | 64% off when running 12 hours on weekdays (60 of 168 hours) | Stop dev/test EC2 and RDS nights and weekends (the *Instance Scheduler on AWS* solution, EventBridge Scheduler, or ASG scheduled actions) |
| **Scale to zero** | Idle cost near zero | Lambda, Fargate tasks scaled to zero, Aurora Serverless v2 (can pause at 0 ACUs) |
| **Tune Lambda memory** | Varies | More memory adds CPU and can lower cost for CPU-bound functions; measure with AWS Lambda Power Tuning |

### Storage

- **S3 storage classes.** Use **S3 Intelligent-Tiering** for data with unknown or changing access patterns: it moves objects between tiers automatically for a small per-object monitoring fee. Use lifecycle rules where access patterns are known.
- **Minimum durations and sizes.** Standard-IA and One Zone-IA bill at least 30 days and 128 KB per object; Glacier Flexible Retrieval at least 90 days; Glacier Deep Archive at least 180 days. Transitioning many small or short-lived objects can *increase* cost.
- **Clean up incomplete multipart uploads and old versions**, which are billed but invisible in normal listings.
- **EBS:** migrate gp2 to **gp3** (about 20% cheaper per GB, with IOPS and throughput provisioned independently), delete unattached volumes, and apply retention to snapshots with Amazon Data Lifecycle Manager or AWS Backup.
- **CloudWatch Logs:** set retention on every log group; the default is to keep logs forever. Use the Essentials log class (formerly Infrequent Access) for logs that are rarely queried.

```hcl
resource "aws_s3_bucket_lifecycle_configuration" "logs" {
  bucket = aws_s3_bucket.logs.id

  rule {
    id     = "tier-and-expire-logs"
    status = "Enabled"
    filter {} # applies to the whole bucket

    transition {
      days          = 30
      storage_class = "STANDARD_IA"
    }
    transition {
      days          = 90
      storage_class = "GLACIER" # Glacier Flexible Retrieval
    }
    expiration {
      days = 365
    }
    noncurrent_version_expiration {
      noncurrent_days = 30
    }
  }

  rule {
    id     = "abort-incomplete-uploads"
    status = "Enabled"
    filter {}

    abort_incomplete_multipart_upload {
      days_after_initiation = 7
    }
  }
}
```

### Databases

- **Database Savings Plans** (up to 35%) cover steady database spend across engines and Regions; RDS and ElastiCache reserved instances remain an alternative for fixed footprints.
- **Aurora I/O-Optimized** removes per-request I/O charges for a higher instance and storage price; AWS suggests it when I/O is more than about 25% of an Aurora cluster's spend.
- **RDS Extended Support** adds a per-vCPU-hour charge when a database stays on a major engine version past its end of standard support. Upgrading on schedule avoids it.
- **DynamoDB:** on-demand capacity (its price was halved in November 2024) is the right default; switch to provisioned with auto scaling for steady, predictable traffic. The **Standard-IA table class** lowers storage cost for tables where storage dominates.
- **ElastiCache for Valkey** is priced 20% lower (node-based) and 33% lower (serverless) than Redis OSS for the same node types, and existing Redis OSS reserved nodes carry over.

### Networking

- Add **gateway endpoints** for S3 and DynamoDB in every VPC that uses them.
- Use **one NAT gateway per AZ** only where resilience requires it; in development VPCs a single NAT gateway (or none, with endpoints) is often enough.
- Put **CloudFront** in front of public content and APIs to reduce origin egress.
- Release unused **Elastic IPs** and prefer IPv6 or private addressing where clients support it.

## Governance and Attribution

Costs that cannot be attributed to an owner do not get fixed.

1. **Define a small tag schema** (for example `Owner`, `Environment`, `CostCenter`, `Project`) and **activate the tags as cost allocation tags** in the Billing console; tags do not appear in cost data until activated, and are not applied retroactively.
2. **Enforce it** with tag policies in AWS Organizations (standardising keys and allowed values), SCPs or IaC checks that deny untagged resource creation, and AWS Config rules to find drift.
3. **Group spend with Cost Categories** (rules over accounts, tags, and services) to produce team- or product-level views, including for shared costs such as support or networking.
4. **Use an account per workload and environment.** Account boundaries give clean attribution for resources that cannot be tagged and limit the blast radius of mistakes.

```json
{
  "tags": {
    "Environment": {
      "tag_key":   { "@@assign": "Environment" },
      "tag_value": { "@@assign": ["Production", "Staging", "Development"] },
      "enforced_for": { "@@assign": ["ec2:instance", "rds:db", "s3:bucket"] }
    },
    "CostCenter": {
      "tag_key": { "@@assign": "CostCenter" }
    }
  }
}
```

A tag policy's `enforced_for` only blocks *non-compliant* values on the listed resource types; it does not require the tag to be present. Requiring tags needs an SCP with an `aws:RequestTag` condition, or checks in the deployment pipeline.

## Common Cost Surprises

| Surprise | Cause | Prevention |
|----------|-------|------------|
| Large NAT gateway bill | S3, DynamoDB, or ECR traffic from private subnets routed through NAT | Gateway endpoints for S3 and DynamoDB (ECR image layers are served from S3, so they use it too); interface endpoints for the ECR API if the subnet has no NAT |
| Cross-AZ transfer charges | Replication, chatty microservices, or load balancer cross-zone traffic | AZ-local routing; review `DataTransfer-Regional-Bytes` usage types |
| Bill continues after "deleting" a project | Snapshots, unattached EBS volumes, Elastic IPs, idle load balancers, log groups | Account-level cleanup, tags on everything, AWS Resource Explorer to search by tag |
| Runaway Lambda or Step Functions cost | Recursive triggers or retry storms | Per-service budgets, anomaly detection, reserved concurrency caps |
| Old engine versions cost more | Extended Support fees: an EKS cluster goes from 0.10 to 0.60 USD per hour, RDS adds a per-vCPU charge | Track engine and Kubernetes version end-of-support dates |
| Unused commitments | Workload migrated or shrank after purchasing RIs/Savings Plans | Right-size first, buy in tranches, alert on utilization |

## See also

- [Compute Services](compute.html) - Purchasing options, Spot, and Lambda pricing
- [Storage Services](storage.html) - S3 storage classes and EBS volume types
- [Database Services](databases.html) - Choosing capacity modes and engines
- [Networking & Content Delivery](networking.html) - VPC endpoints, NAT, and CloudFront
- [Terraform](../terraform/) - The HCL used in the examples above
