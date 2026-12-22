---
layout: docs
title: "AWS: Storage"
description: "S3 and its storage classes, EBS volumes, and the EFS and FSx file systems: how each behaves, what it really costs, and how to protect the data."
permalink: /docs/technology/aws/storage.html
---

AWS storage comes in three access models: **object** storage reached over an HTTP API (Amazon S3), **block** volumes attached to a single instance (Amazon EBS), and **file** systems mounted by many clients at once (Amazon EFS and the Amazon FSx family). This page helps you choose among them, pick the right class or volume type, and avoid the charges that catch people out. Limits were checked in December 2026; prices are from the AWS price list for US East (N. Virginia) in the same month and vary by Region.

## Storage models at a glance

| | Object (S3) | Block (EBS) | File (EFS / FSx) |
|---|---|---|---|
| **Access** | HTTPS API (`GetObject`, `PutObject`) | Raw device; you create the file system | NFS or SMB mount (FSx Lustre: Lustre client) |
| **Attached to** | Nothing; any authorized client anywhere | One EC2 instance in one AZ (io1/io2 Multi-Attach allows several) | Many instances, containers, and on-premises hosts |
| **Scope** | Regional (most classes span 3+ AZs) | Single AZ (optionally mirrored to a second) | Regional or One Zone |
| **Capacity** | Unlimited; objects up to 50 TB | Provisioned per volume, up to 64 TiB | Elastic (EFS) or provisioned (FSx) |
| **Latency** | Roughly 100-200 ms first byte for small objects; single-digit ms for Express One Zone | Sub-ms (io2) to single-digit ms | About 1 ms reads on EFS Standard |
| **Billing** | GB-month stored + requests + retrieval + egress | GB-month provisioned, or used on gp3a/io2a (+ IOPS and throughput) | GB-month used (EFS) or provisioned (FSx) + throughput |
| **Typical use** | Data lakes, media, backups, static assets, ML datasets | Boot volumes, databases, single-node applications | Shared content, home directories, HPC scratch, lift-and-shift apps |

```mermaid
flowchart TD
    Start([Where should this data live?]) --> Q1{Accessed through an API<br/>rather than a mounted path?}
    Q1 -->|Yes| Q1a{Tabular analytics<br/>or vector search?}
    Q1a -->|Iceberg tables| TB[(S3 Tables)]
    Q1a -->|Embeddings| VB[(S3 Vectors)]
    Q1a -->|General objects| S3[(S3 general<br/>purpose bucket)]
    Q1 -->|No, needs a file system| Q2{Shared by<br/>multiple clients?}
    Q2 -->|No, one instance| EBS[(EBS volume)]
    Q2 -->|Yes, over data in S3| S3F[(S3 Files)]
    Q2 -->|Yes, other files| Q3{Protocol or<br/>workload?}
    Q3 -->|Linux NFS, elastic| EFS[(EFS)]
    Q3 -->|Windows SMB / AD| FSxW[(FSx for<br/>Windows File Server)]
    Q3 -->|HPC / ML training| FSxL[(FSx for Lustre)]
    Q3 -->|NetApp features,<br/>multiprotocol| FSxN[(FSx for NetApp ONTAP)]
```

## Amazon S3

S3 stores **objects** (data plus metadata) under **keys** in **buckets**. There is no directory hierarchy; the `/` in `logs/2026/09/app.log` is just part of the key, which the console presents as folders. S3 is designed for 99.999999999% (eleven nines) durability by storing data redundantly across at least three Availability Zones for most storage classes.

### Core behavior

| Property | Current behavior |
|----------|------------------|
| Consistency | Strong read-after-write consistency for all PUT, DELETE and LIST operations (since December 2020) |
| Object size | Up to 50 TB via multipart upload; 5 GB maximum for a single `PUT` |
| Request rate | At least 3,500 writes and 5,500 reads per second **per prefix**; spread hot keys over prefixes to scale further |
| Default encryption | Every new object encrypted with SSE-S3 (since January 2023) |
| Default access | New buckets have Block Public Access on and ACLs disabled (Object Ownership = bucket owner enforced) since April 2023 |
| Conditional writes | `If-None-Match: *` (create only if absent) and `If-Match: <etag>` (compare-and-swap) on `PutObject` and `CompleteMultipartUpload` |

Conditional writes let S3 act as a coordination point: several writers can race to create a lock or manifest object and exactly one succeeds, without a separate database.

### Bucket types

| Bucket type | Purpose |
|-------------|---------|
| **General purpose** | The standard S3 bucket; all storage classes except Express One Zone |
| **Directory bucket** | Holds S3 Express One Zone data in a single AZ (or Local Zone) you choose; hierarchical namespace, session-based auth, single-digit-ms latency |
| **Table bucket (S3 Tables)** | Apache Iceberg tables with automatic compaction, snapshot expiry and unreferenced-file cleanup; queried by Athena, Redshift, EMR, Spark |
| **Vector bucket (S3 Vectors)** | Stores vector embeddings in indexes with similarity queries (sub-second, down to ~100 ms for frequent queries); backs Bedrock Knowledge Bases and can offload OpenSearch vector storage |

**S3 Files** (new in 2026) goes the other way and presents an ordinary bucket as a shared NFS file system to EC2, ECS, EKS and Lambda. It keeps recently used small files on a fast EFS-based layer (USD 0.30 per GB-month for that active data only), streams large reads directly from S3, and synchronizes changes in both directions. The bucket remains the authoritative copy, so file-based tools can work on S3 data without a copy step.

Table and vector buckets use their own IAM namespaces (`s3tables`, `s3vectors`) and always have Block Public Access enabled.

### Storage classes

Pick a class by how often data is read and how quickly it must be available.

<figure class="fig fig--wide">
<svg viewBox="0 0 750 392" role="img" aria-label="Log-log chart of S3 storage price against first-byte latency: Express One Zone at 110 dollars per terabyte-month and single-digit milliseconds, down to Deep Archive at 0.99 dollars and 12 to 48 hours">
  <path class="grid" d="M110 321.1H730"/>
  <text class="t2" x="102" y="325.078" text-anchor="end">$1</text>
  <path class="grid" d="M110 198.9H730"/>
  <text class="t2" x="102" y="202.925" text-anchor="end">$10</text>
  <path class="grid" d="M110 76.8H730"/>
  <text class="t2" x="102" y="80.7718" text-anchor="end">$100</text>
  <path class="grid" d="M110.0 40V340"/>
  <text class="t2" x="110" y="358" text-anchor="middle">1 ms</text>
  <path class="grid" d="M182.6 40V340"/>
  <text class="t2" x="182.612" y="358" text-anchor="middle">10 ms</text>
  <path class="grid" d="M255.2 40V340"/>
  <text class="t2" x="255.223" y="358" text-anchor="middle">100 ms</text>
  <path class="grid" d="M327.8 40V340"/>
  <text class="t2" x="327.835" y="358" text-anchor="middle">1 s</text>
  <path class="grid" d="M456.9 40V340"/>
  <text class="t2" x="456.949" y="358" text-anchor="middle">1 min</text>
  <path class="grid" d="M586.1 40V340"/>
  <text class="t2" x="586.064" y="358" text-anchor="middle">1 h</text>
  <path class="grid" d="M664.4 40V340"/>
  <text class="t2" x="664.425" y="358" text-anchor="middle">12 h</text>
  <path class="grid" d="M708.1 40V340"/>
  <text class="t2" x="708.142" y="358" text-anchor="middle">48 h</text>
  <path class="axis" d="M110 340H730"/>
  <text class="t2" x="420" y="382" text-anchor="middle">time to first byte (log scale)</text>
  <text class="t2" x="110" y="26">storage, USD per TB-month (log scale)</text>
  <rect class="f1" x="106.0" y="66.7" width="77.3" height="10" rx="5"/>
  <text class="th" x="190.885" y="69.7155">Express One Zone</text>
  <text class="t2" x="190.885" y="85.7155">reads $0.0006 per GB, one AZ</text>
  <rect class="f2" x="251.2" y="149.7" width="29.9" height="10" rx="5"/>
  <text class="th" x="287.692" y="153.739">Standard</text>
  <text class="t2" x="287.692" y="169.739">reads free</text>
  <rect class="f3" x="251.2" y="182.1" width="29.9" height="10" rx="5"/>
  <text class="th" x="287.692" y="195.087">Standard-IA</text>
  <text class="t2" x="287.692" y="211.087">reads $0.01 per GB</text>
  <rect class="f4" x="251.2" y="242.5" width="29.9" height="10" rx="5"/>
  <text class="th" x="287.692" y="249.535">Glacier Instant Retrieval</text>
  <text class="t2" x="287.692" y="265.535">reads $0.03 per GB</text>
  <rect class="f5" x="452.9" y="248.1" width="58.8" height="10" rx="5"/>
  <rect class="f5" x="616.7" y="248.1" width="51.7" height="10" rx="5"/>
  <path class="edge dash" d="M513.7 253.1H614.7"/>
  <text class="th" x="730" y="207.124" text-anchor="end">Glacier Flexible Retrieval</text>
  <text class="t2" x="730" y="223.124" text-anchor="end">expedited minutes, $0.03 per GB;</text>
  <text class="t2" x="730" y="239.124" text-anchor="end">bulk 5 to 12 h, free</text>
  <rect class="f6" x="660.4" y="316.6" width="51.7" height="10" rx="5"/>
  <text class="th" x="650.425" y="317.611" text-anchor="end">Glacier Deep Archive</text>
  <text class="t2" x="650.425" y="333.611" text-anchor="end">restore 12 h ($0.02) or 48 h ($0.0025)</text>
</svg>
<figcaption>S3 storage price against wait. Three classes share the same latency at prices six times apart: what separates them is the charge to read. Prices: AWS price list, US East (N. Virginia), December 2026; 100 to 200 ms is AWS's guidance for typical small-object latency.</figcaption>
</figure>

| Class | Access pattern | Min. duration | Storage, USD per GB-month | Read fee, USD per GB |
|-------|----------------|---------------|----------------------|------------|
| **Express One Zone** | Very frequent, latency-sensitive, single AZ | None | 0.11 | 0.0006 |
| **Standard** | Frequent | None | 0.023 | None |
| **Intelligent-Tiering** | Unknown or changing | None | 0.023, 0.0125, 0.004 by tier | None; 0.0025 per 1,000 objects a month for monitoring |
| **Standard-IA** | About monthly | 30 days | 0.0125 | 0.01 |
| **One Zone-IA** | About monthly, re-creatable data | 30 days | 0.01 | 0.01 |
| **Glacier Instant Retrieval** | About quarterly | 90 days | 0.004 | 0.03 |
| **Glacier Flexible Retrieval** | About yearly, after a restore | 90 days | 0.0036 | 0.03 expedited, 0.01 standard, bulk free |
| **Glacier Deep Archive** | Rarely, after a restore | 180 days | 0.00099 | 0.02 standard, 0.0025 bulk |

#### What a class really costs

The storage price is only part of the bill. For large objects the break-even between two classes is the storage saving divided by the extra read fee:

- Standard against Standard-IA: (23 - 12.5) / 10, or 1.05 full reads a month.
- Standard-IA against Glacier Instant Retrieval: (12.5 - 4) / (30 - 10), or 0.43 full reads a month.

So Standard-IA is the cheapest choice only for data read in full between about 0.43 and 1.05 times a month. Data read less often than that belongs in Glacier Instant Retrieval, which is just as fast.

{% include lab.html id="s3-storage-cost" title="S3 classes, all charges included" caption="Drag across the chart to change how often the data is read. Then shrink the objects to 8 KB: per-object charges and the 128 KB minimum make the cold classes dearer than Standard at any read rate. Then cut the lifetime to 7 days. Requests, reads and early-deletion charges are included; data transfer is not." %}

Points that change the arithmetic:

- The IA and Glacier Instant Retrieval classes bill a **minimum 128 KB** per object and charge **per-GB retrieval**; small or frequently read objects can cost more there than in Standard.
- **Intelligent-Tiering** moves each object between Frequent, Infrequent (after 30 days without access) and Archive Instant (after 90 days) tiers with no retrieval fees. Objects under 128 KB are not monitored and stay in the Frequent tier. It is the safe default when access patterns are unknown, and since late 2026 you can make it the default class of a bucket, so that uploads without a storage-class header land there.
- Glacier Flexible Retrieval and Deep Archive objects must be **restored** (`RestoreObject`) before they can be read, and each archived object carries 40 KB of billable metadata, so archive large objects or bundles, not millions of tiny files.
- One Zone-IA and Express One Zone keep data in a single AZ and do not survive the loss of that AZ. Use them only for data you can re-create or that is replicated elsewhere.

### Lifecycle rules

Lifecycle configuration transitions or expires objects automatically. Below is a common pattern for logs, plus two rules every versioned bucket should have:

```json
{
  "Rules": [
    {
      "ID": "logs-tiering",
      "Filter": { "Prefix": "logs/" },
      "Status": "Enabled",
      "Transitions": [
        { "Days": 30, "StorageClass": "STANDARD_IA" },
        { "Days": 90, "StorageClass": "GLACIER" }
      ],
      "Expiration": { "Days": 365 }
    },
    {
      "ID": "expire-old-versions",
      "Filter": {},
      "Status": "Enabled",
      "NoncurrentVersionExpiration": { "NoncurrentDays": 30, "NewerNoncurrentVersions": 3 }
    },
    {
      "ID": "abort-incomplete-mpu",
      "Filter": {},
      "Status": "Enabled",
      "AbortIncompleteMultipartUpload": { "DaysAfterInitiation": 7 }
    }
  ]
}
```

```bash
aws s3api put-bucket-lifecycle-configuration \
  --bucket my-bucket --lifecycle-configuration file://lifecycle.json
```

<figure class="fig fig--wide">
<svg viewBox="0 0 720 302" role="img" aria-label="Cumulative cost of storing one terabyte for a year: a straight line to 276 dollars in Standard, and a line that flattens at each transition to about 80 dollars">
  <path class="grid" d="M70 250H690"/>
  <text class="t2" x="62" y="254" text-anchor="end">$0</text>
  <path class="grid" d="M70 183.333H690"/>
  <text class="t2" x="62" y="187.333" text-anchor="end">$100</text>
  <path class="grid" d="M70 116.667H690"/>
  <text class="t2" x="62" y="120.667" text-anchor="end">$200</text>
  <path class="grid" d="M70 50H690"/>
  <text class="t2" x="62" y="54" text-anchor="end">$300</text>
  <text class="t2" x="70" y="270" text-anchor="middle">0</text>
  <text class="t2" x="120.959" y="270" text-anchor="middle">30</text>
  <text class="t2" x="222.877" y="270" text-anchor="middle">90</text>
  <text class="t2" x="375.753" y="270" text-anchor="middle">180</text>
  <text class="t2" x="528.63" y="270" text-anchor="middle">270</text>
  <text class="t2" x="690" y="270" text-anchor="middle">365</text>
  <path class="axis" d="M70 250H690"/>
  <text class="t2" x="380" y="292" text-anchor="middle">days since upload</text>
  <text class="t2" x="70" y="20">cumulative storage cost of 1 TB</text>
  <path class="edge dash" d="M121.0 50V250"/>
  <path class="edge dash" d="M222.9 50V250"/>
  <text class="t2" x="228.877" y="62">to Glacier Flexible</text>
  <text class="t2" x="126.959" y="62">to Std-IA</text>
  <path class="s1" d="M70.0 250.0L690.0 66.0"/>
  <path class="s2" d="M70.0 250.0L121.0 234.8L222.9 218.2L690.0 196.5"/>
  <text x="571.589" y="88.7671" text-anchor="end">all in Standard: $276 a year</text>
  <text x="690" y="218.531" text-anchor="end">with the lifecycle rule: $80 a year</text>
</svg>
<figcaption>The <code>logs-tiering</code> rule above applied to 1 TB of 128 MB log objects. Two transitions cut the yearly storage bill from USD 276 to 80, transition requests included, provided nobody reads the old logs.</figcaption>
</figure>

Transitions only move data "down" the waterfall toward colder classes, and objects smaller than 128 KB are not transitioned by default, because the per-object request charge outweighs the savings. Use **S3 Storage Lens** and **Storage Class Analysis** to find prefixes worth tiering.

### Data protection

| Mechanism | Protects against | Notes |
|-----------|------------------|-------|
| **Versioning** | Overwrites and deletes | A delete adds a delete marker; prior versions remain and are billed until expired |
| **Object Lock** | Deletion or overwrite by anyone, including admins (ransomware, insider) | WORM retention in *governance* or *compliance* mode, plus legal holds; requires versioning |
| **Replication (CRR / SRR)** | Regional outage, account compromise | Replicate to another Region or account; S3 Replication Time Control adds a 15-minute SLA |
| **AWS Backup for S3** | Logical corruption; centralized retention | Point-in-time restores, backup vaults with Vault Lock |
| **MFA Delete** | Version deletion with stolen credentials | Root-only to enable; Object Lock is usually the more practical control |

### Access control and encryption

Since 2023 a new bucket is private by default. Keep it that way:

```bash
# Account-wide guardrail: no bucket in this account can become public
aws s3control put-public-access-block --account-id 111122223333 \
  --public-access-block-configuration \
  BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true

# Use SSE-KMS with an S3 Bucket Key instead of the SSE-S3 default
aws s3api put-bucket-encryption --bucket my-bucket \
  --server-side-encryption-configuration '{
    "Rules": [{
      "ApplyServerSideEncryptionByDefault": {
        "SSEAlgorithm": "aws:kms",
        "KMSMasterKeyID": "arn:aws:kms:us-east-1:111122223333:key/EXAMPLE-KEY-ID"
      },
      "BucketKeyEnabled": true
    }]
  }'
```

Grant access with IAM and bucket policies, not ACLs. For many consumers of one bucket, **S3 Access Points** give each application its own policy and optional VPC-only restriction. **VPC gateway endpoints** for S3 are free and keep traffic from private subnets off NAT gateways, which otherwise charge per GB processed. See [Security & Identity](security.html) for policy evaluation and KMS.

### Serving static websites

The S3 *website endpoint* (`aws s3 website`) serves only HTTP and requires a publicly readable bucket. The current pattern keeps the bucket private and serves it through **CloudFront with Origin Access Control (OAC)**, which adds HTTPS, custom domains via ACM, caching, and WAF:

```mermaid
flowchart LR
    User([Browser]) -->|HTTPS| CF[CloudFront distribution<br/>ACM certificate, WAF]
    CF -->|SigV4-signed via OAC| B[(Private S3 bucket<br/>Block Public Access on)]
```

```bash
# Build output is uploaded with sync; --delete removes files no longer in the build
aws s3 sync ./dist s3://my-site-bucket --delete
aws cloudfront create-invalidation --distribution-id E123EXAMPLE --paths "/index.html"
```

The bucket policy allows `s3:GetObject` only to the `cloudfront.amazonaws.com` service principal with an `aws:SourceArn` condition naming the distribution. The older Origin Access Identity (OAI) mechanism is legacy; use OAC for new distributions.

### Performance

- Use **multipart upload** for objects over roughly 100 MB and parallelize parts; the AWS CLI and SDK transfer managers (built on the AWS Common Runtime) do this automatically.
- Use **byte-range GETs** to read large objects in parallel.
- **Transfer Acceleration** routes long-distance uploads through CloudFront edge locations.
- For request-heavy analytics, ML training data loaders, and checkpointing, **Express One Zone** in the same AZ as compute reduces both latency and request cost. **Mountpoint for Amazon S3** exposes a bucket as a local file system for read-heavy workloads. It is not fully POSIX-compliant (existing files cannot be modified in place, for example); use S3 Files when you need full file semantics.

## Amazon EBS

EBS provides network-attached block volumes for EC2. A volume lives in one Availability Zone, attaches to an instance in that AZ, and persists independently of the instance. Instance store (local NVMe on some instance types) is faster but ephemeral: its data is lost when the instance stops or terminates.

### Volume types

| Type | Media | Max IOPS | Max throughput | Size | Use for |
|------|-------|----------|----------------|------|---------|
| **gp3** | SSD | 80,000 (3,000 included) | 2,000 MiB/s (125 included) | 1 GiB - 64 TiB | Default for boot volumes and most workloads |
| **gp3a** | SSD | 80,000 (none included) | 2,000 MiB/s (none included) | 1 GiB - 64 TiB | Volumes with a lot of free space: billed for data stored, not size |
| **gp2** | SSD | 16,000 (3 IOPS/GiB, burst to 3,000 below 1 TiB) | 250 MiB/s | 1 GiB - 16 TiB | Legacy; migrate to gp3 |
| **io2 / io2a** | SSD | 256,000 (1,000 IOPS/GiB) | 4,000 MiB/s | 4 GiB - 64 TiB | Latency-critical databases; 99.999% durability; under 500 µs average latency |
| **io1** | SSD | 64,000 (50 IOPS/GiB) | 1,000 MiB/s | 4 GiB - 16 TiB | Legacy; io2 is more durable at the same storage price |
| **st1** | HDD | 500 | 500 MiB/s | 125 GiB - 16 TiB | Large sequential reads/writes: log processing, data warehouses |
| **sc1** | HDD | 250 | 250 MiB/s | 125 GiB - 16 TiB | Cold, rarely read sequential data |

<figure class="fig fig--wide">
<svg viewBox="0 0 720 350" role="img" aria-label="IOPS limits against volume size for gp2, gp3 and io2 volumes on log axes">
  <path class="grid" d="M80 300.0H680"/>
  <text class="t2" x="72" y="304" text-anchor="end">100</text>
  <path class="grid" d="M80 223.7H680"/>
  <text class="t2" x="72" y="227.714" text-anchor="end">1,000</text>
  <path class="grid" d="M80 187.3H680"/>
  <text class="t2" x="72" y="191.317" text-anchor="end">3,000</text>
  <path class="grid" d="M80 131.9H680"/>
  <text class="t2" x="72" y="135.857" text-anchor="end">16,000</text>
  <path class="grid" d="M80 78.5H680"/>
  <text class="t2" x="72" y="82.5357" text-anchor="end">80,000</text>
  <path class="grid" d="M80 40.0H680"/>
  <text class="t2" x="72" y="44" text-anchor="end">256,000</text>
  <path class="grid" d="M80.0 40V300"/>
  <text class="t2" x="80" y="318" text-anchor="middle">1 GiB</text>
  <path class="grid" d="M251.4 40V300"/>
  <text class="t2" x="251.429" y="318" text-anchor="middle">16</text>
  <path class="grid" d="M393.8 40V300"/>
  <text class="t2" x="393.797" y="318" text-anchor="middle">160</text>
  <path class="grid" d="M508.6 40V300"/>
  <text class="t2" x="508.571" y="318" text-anchor="middle">1 TiB</text>
  <path class="grid" d="M610.6 40V300"/>
  <text class="t2" x="610.614" y="318" text-anchor="middle">5.3 TiB</text>
  <path class="grid" d="M680.0 40V300"/>
  <text class="t2" x="680" y="318" text-anchor="middle">16 TiB</text>
  <path class="axis" d="M80 300H680"/>
  <text class="t2" x="380" y="340" text-anchor="middle">volume size (log scale)</text>
  <text class="t2" x="80" y="24">IOPS (log scale)</text>
  <path class="s3" d="M165.7 177.8L422.9 40.0L680.0 40.0"/>
  <path class="s1" d="M80.0 187.3L190.8 187.3L393.8 78.5L680.0 78.5"/>
  <path class="s2" d="M80.0 300.0L296.8 300.0L610.6 131.9L680.0 131.9"/>
  <path class="s2 dash" d="M296.8 192.3H507.1"/>
  <text x="432.664" y="31">io2 maximum: 1,000 per GiB</text>
  <text x="432.664" y="69.5357">gp3 maximum: 500 per GiB</text>
  <text x="512.998" y="210.71">gp2: 3 per GiB, fixed</text>
  <text class="t2" x="308.083" y="209.317">gp2 burst credits</text>
  <text class="t2" x="88.6415" y="178.317">gp3 included</text>
</svg>
<figcaption>What a volume of a given size can deliver. gp2 performance is tied to size, so people used to buy empty terabytes to get IOPS. gp3 includes 3,000 IOPS at any size and sells the rest separately, up to the line shown.</figcaption>
</figure>

gp3 decouples performance from size: you provision IOPS (up to 500 per GiB) and throughput (up to 0.25 MiB/s per provisioned IOPS) independently. Suppose a small database needs 100 GiB at 6,000 IOPS:

| Volume | What you have to buy | USD per month |
|---|---|---|
| gp3 | 100 GiB at 0.08, plus 3,000 extra IOPS at 0.005 | 23 |
| gp2 | 2,000 GiB at 0.10, to reach 3 IOPS per GiB | 200 |
| io2 | 100 GiB at 0.125, plus 6,000 IOPS at 0.065 | 403 |

io2 earns its price through latency, durability and very high IOPS, not through capacity. Every instance type also has its own **EBS bandwidth and IOPS cap**, which is often the real bottleneck: check it before paying for a faster volume.

**Adaptive volumes** (gp3a and io2a, new in 2026) bill for the data stored on the volume instead of its provisioned size, and stop billing for deleted blocks once the file system issues TRIM. The storage rate matches gp3 and io2 up to 500 GB of data and is lower beyond that. gp3a has no included performance: its minimum of 1,000 IOPS and 125 MiB/s adds USD 10 a month, so it cannot beat gp3 until more than about 125 GB of the volume is empty. Matching gp3's included 3,000 IOPS costs USD 20 and moves that point to about 250 GB.

**Multi-AZ volumes** keep a synchronous copy of a gp3 or io2 volume in a second AZ. Storage and IOPS cost twice as much and each write waits for the inter-AZ round trip. They give highly available storage to software that cannot replicate itself.

### Changing volumes

Elastic Volumes lets you increase size, change type, or adjust IOPS and throughput while the volume is in use:

```bash
aws ec2 modify-volume --volume-id vol-0abc123 --volume-type gp3 --size 200 --iops 6000 --throughput 250
aws ec2 describe-volumes-modifications --volume-ids vol-0abc123   # new settings apply from "optimizing" on
```

Two constraints catch people out. A volume can be modified up to four times in a rolling 24 hours, and each change must reach `completed` before the next can start, which can take hours. And growing a volume does not grow the file system. Extend the partition and file system inside the guest:

```bash
sudo growpart /dev/nvme0n1 1        # if the file system sits on a partition
sudo xfs_growfs -d /                # XFS
sudo resize2fs /dev/nvme0n1p1       # ext4
```

Volumes cannot be shrunk; to reduce size, copy the data to a new, smaller volume, or move to gp3a and stop paying for the empty part.

### Snapshots and encryption

Snapshots are incremental, block-level backups stored in S3 (managed by AWS, not visible in your buckets). Only changed blocks are stored after the first snapshot, yet each snapshot can restore a complete volume.

| Feature | Purpose |
|---------|---------|
| **Data Lifecycle Manager / AWS Backup** | Scheduled snapshots with retention; AWS Backup adds cross-account and cross-Region copies and vault locking |
| **Multi-volume snapshots** | Crash-consistent snapshots of all volumes on an instance at one point in time |
| **Snapshot Archive tier** | About 75% cheaper storage for snapshots kept 90+ days; restores take up to 72 hours |
| **Recycle Bin** | Retention rules that let you recover accidentally deleted snapshots and AMIs |
| **Fast Snapshot Restore** | Volumes created from the snapshot deliver full performance immediately, avoiding lazy-loading latency |
| **Provisioned initialization rate** | Loads the snapshot in the background at a rate you choose (100-300 MiB/s), for a per-GB fee |
| **Snapshot Lock** | WORM protection for snapshots against deletion |

Volumes restored from a snapshot load blocks lazily from S3 on first read; a database on a freshly restored volume can be slow until every block has been read once, unless you use Fast Snapshot Restore or a provisioned initialization rate.

Turn on **EBS encryption by default** in every Region you use so every new volume and snapshot copy is encrypted with KMS; encryption has no measurable performance cost on Nitro instances.

```bash
aws ec2 enable-ebs-encryption-by-default --region us-east-1
aws ec2 create-snapshot --volume-id vol-0abc123 --description "pre-upgrade" \
  --tag-specifications 'ResourceType=snapshot,Tags=[{Key=purpose,Value=pre-upgrade}]'
```

## Amazon EFS

EFS is a managed NFSv4.1 file system that grows and shrinks automatically. Thousands of EC2 instances, ECS tasks, EKS pods, Lambda functions and on-premises hosts (over VPN or Direct Connect) can mount it concurrently.

| Setting | Options | Guidance |
|---------|---------|----------|
| File system type | **Regional** (data in multiple AZs) or **One Zone** | Regional for production; One Zone is cheaper for dev or re-creatable data |
| Throughput mode | **Elastic** (default), Provisioned, Bursting | Elastic scales automatically and bills per GB transferred; Provisioned suits steady high throughput |
| Performance mode | **General Purpose**, Max I/O | Always General Purpose; Max I/O is previous generation, has higher latency, and does not work with Elastic throughput |
| Storage classes | **Standard**, **Infrequent Access**, **Archive** | Lifecycle policies move files not accessed for N days to IA and then Archive, and back on access if configured |

Regional file systems with Elastic throughput reach roughly 1 ms read and 2.7 ms write latency, 20 to 60 GiB/s of aggregate read throughput depending on Region, and 1,500 MiB/s per client when mounted with a recent `amazon-efs-utils` (2.0 or later) or the EFS CSI driver; other clients are limited to 500 MiB/s. Because every operation crosses the network, EFS is slow for workloads dominated by small-file metadata operations (such as `npm install` or large Git checkouts) compared with an EBS volume.

EFS Standard costs USD 0.30 per GB-month, nearly four times gp3, but you pay only for what is stored; Infrequent Access is 0.016 and Archive 0.008. Elastic throughput adds USD 0.03 per GB read and 0.06 per GB written. A lifecycle policy to IA therefore matters more here than any other setting.

```bash
# Mount with the EFS mount helper: TLS in transit and IAM authorization
sudo mount -t efs -o tls,iam fs-0123456789abcdef0:/ /mnt/efs

# /etc/fstab entry
# fs-0123456789abcdef0:/ /mnt/efs efs _netdev,tls,iam 0 0
```

**Access points** give each application a fixed POSIX user and root directory within a shared file system, which is how containers and Lambda functions should mount EFS.

## Amazon FSx

FSx runs full-featured third-party file systems as a managed service when EFS's NFS semantics are not the right fit.

| Service | Protocols | Strengths | Typical workloads |
|---------|-----------|-----------|-------------------|
| **FSx for Windows File Server** | SMB | Active Directory integration, NTFS ACLs, DFS namespaces, shadow copies | Windows applications, user shares, SQL Server on SMB |
| **FSx for Lustre** | Lustre (POSIX) | Hundreds of GB/s, millions of IOPS, sub-ms latency; links to an S3 bucket as a data repository | HPC, ML training, media rendering |
| **FSx for NetApp ONTAP** | NFS, SMB, iSCSI, NVMe/TCP | Snapshots, clones, SnapMirror replication, deduplication and compression, automatic tiering | Migrating NetApp estates, multiprotocol shares, VMware Cloud on AWS |
| **FSx for OpenZFS** | NFS | ZFS snapshots and clones, very low latency, Intelligent-Tiering storage option | Linux workloads moving from ZFS or NAS appliances |

## Moving and bridging data

| Need | Service |
|------|---------|
| One-time or scheduled online transfer between on-premises storage, other clouds, and S3/EFS/FSx | **DataSync** |
| On-premises applications reading and writing cloud storage through a local cache | **Storage Gateway** (S3 File Gateway, Volume Gateway, Tape Gateway; FSx File Gateway has been closed to new customers since October 2024) |
| SFTP/FTPS/AS2 endpoints in front of S3 or EFS | **Transfer Family** |
| Physical transfer of very large data sets | **AWS Data Transfer Terminal** (bring your own disks to an AWS site). Snowball Edge is closed to new customers |
| Centralized backup policies across services and accounts | **AWS Backup** |

## Use case reference

| Use case | Recommended | Why |
|----------|-------------|-----|
| Static website or SPA | S3 + CloudFront (OAC) | Private bucket, HTTPS, global caching, no servers |
| Relational database on EC2 | EBS gp3, or io2 Block Express for strict latency | Low-latency block I/O; consider RDS/Aurora instead of self-managing |
| Application logs | S3 with lifecycle rules | Cheap, durable, queryable with Athena |
| File-based tools over a data lake | S3 Files | One copy of the data, NFS semantics, pay for the active set |
| Shared web or CMS content | EFS with access points | Many writers, elastic capacity |
| Kubernetes persistent volumes | EBS CSI for single-pod volumes; EFS CSI for `ReadWriteMany` | Matches single-writer vs shared semantics |
| Analytics data lake | S3 (Parquet/Iceberg), or S3 Tables for managed Iceberg | Decouples storage from Athena, EMR, Redshift, Spark |
| ML training data | S3, fronted by FSx for Lustre or Express One Zone for throughput | Keeps GPUs fed without copying to local disk |
| RAG embeddings at low query volume | S3 Vectors | Far cheaper than an always-on vector database for infrequent queries |
| Long-term compliance archive | S3 Glacier Deep Archive with Object Lock | Lowest cost per GB, WORM retention |
| Windows file shares | FSx for Windows File Server | Native SMB and Active Directory |

## Common pitfalls

- **Public buckets.** Keep account-level Block Public Access on and serve public content through CloudFront. Treat any request to disable Block Public Access as a design smell.
- **Unbounded versioning costs.** Every overwrite keeps the old version. Pair versioning with `NoncurrentVersionExpiration`.
- **Incomplete multipart uploads.** Abandoned parts are billed indefinitely and invisible in normal listings; add an `AbortIncompleteMultipartUpload` rule.
- **Lifecycle transitions of tiny objects.** Transition and minimum-size charges can exceed the savings for objects under 128 KB.
- **One Zone classes for irreplaceable data.** An AZ loss destroys it.
- **Root volumes deleted with the instance.** Root volumes default to `DeleteOnTermination=true`; other volumes default to `false`. Know which you have, and snapshot before terminating.
- **Staying on gp2.** gp3 is cheaper and faster for almost every volume; migrate in place with `modify-volume`.
- **Instance limits hiding behind volume limits.** A 64,000 IOPS volume on an instance capped at 20,000 EBS IOPS delivers 20,000.
- **NAT gateway charges for S3 traffic.** Add a free S3 gateway endpoint to VPCs with private subnets.

## See also

- [Compute](compute.html): instance store, and Lambda with S3 and EFS
- [Databases](databases.html): managed alternatives to running a database on EBS
- [Networking](networking.html): the free S3 gateway endpoint and origin access control
- [Security & Identity](security.html): bucket policies, KMS and data perimeters
- [Cost Optimization](cost.html): finding storage waste across accounts
