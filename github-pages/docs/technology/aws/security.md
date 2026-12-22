---
layout: docs
title: "AWS: Security & Identity"
description: "How AWS decides whether a request is allowed, and how to set up accounts, credentials, encryption, detection and edge protection around that decision."
permalink: /docs/technology/aws/security.html
---

AWS security is mostly about controlling *who can call which API on which resource*, then proving that control holds over time. This page works outward from that decision: account boundaries, IAM and policy evaluation, credentials for workloads, encryption, detection, and edge protection.

## Shared responsibility

AWS secures the infrastructure that runs the cloud: data centers, hardware, hypervisors and the global network. The customer secures everything configured *in* the cloud: identities, permissions, network rules, data classification, encryption settings, and application code. For managed services the line moves (AWS patches the RDS engine; you still own the database users and security groups), but identity and data are always on the customer side. Most publicly documented AWS breaches trace back to that side: a public bucket, a leaked access key, an `0.0.0.0/0` rule on an admin port, or an over-broad role.

The controls on this page map onto four questions:

| Question | Main risk | Primary services |
|----------|-----------|------------------|
| Who can act, and on what? | Stolen credentials, privilege escalation | Organizations, IAM Identity Center, IAM, Access Analyzer |
| Is the data unreadable if it leaks? | Exfiltration, lost snapshots | KMS, service default encryption, Secrets Manager |
| Is something bad happening now? | Intrusion, drift, vulnerable software | CloudTrail, GuardDuty, Inspector, Macie, Config, Security Hub |
| Can hostile traffic reach the workload? | DDoS, injection, scraping | WAF, Shield, security groups, Network Firewall |

## Account structure and organization guardrails

The AWS account is the strongest isolation boundary AWS offers: IAM permissions, quotas and most resources do not cross accounts unless explicitly shared. Mature environments therefore use many accounts (per workload and per environment) grouped under **AWS Organizations**, usually set up through **AWS Control Tower** or an equivalent landing-zone tool.

```mermaid
flowchart TB
    Mgmt["Management account<br/>billing, Organizations only"]
    Mgmt --> Root((Org root))
    Root --> SecOU["Security OU"]
    Root --> InfraOU["Infrastructure OU"]
    Root --> WlOU["Workloads OU"]
    SecOU --> LogArch["Log archive<br/>org CloudTrail, Config"]
    SecOU --> Audit["Security tooling<br/>delegated admin for GuardDuty,<br/>Security Hub, Inspector"]
    InfraOU --> Net["Network<br/>Transit Gateway, egress"]
    WlOU --> Prod["Prod OU"]
    WlOU --> NonProd["Non-prod OU"]
    Prod --> AppP["app-prod"]
    NonProd --> AppD["app-dev"]
```

Keep the management account empty of workloads: service control policies do not apply to it, so anything running there is outside your guardrails. Delegate security services to a dedicated security-tooling account and send org-wide CloudTrail and Config data to a separate log-archive account that application teams cannot modify.

### Organization policy types

Organization policies never grant permissions; they set the maximum that identity and resource policies can grant.

| Policy | Restricts | Typical use |
|--------|-----------|-------------|
| **Service control policy (SCP)** | What principals *in* member accounts can do | Deny leaving the org, disabling CloudTrail/GuardDuty, using unapproved Regions |
| **Resource control policy (RCP)** | What *any* principal, including external ones, can do to resources in member accounts | Enforce a data perimeter: buckets, keys, queues, secrets and roles reachable only by identities in the organization |
| **Declarative policies** | Service configuration baselines (e.g. EC2 settings) | Block public AMI sharing, require IMDSv2 across the org |

RCPs close a gap SCPs could not: an SCP cannot stop a principal from *another* organization using a permissive bucket policy, but an RCP attached to your OU can. They launched in November 2024 with five services and by December 2026 cover more than 80, including S3, KMS, SQS, SNS, DynamoDB, ECR, Secrets Manager and STS. Neither type affects the management account or service-linked roles.

Both have hard size limits: 10,240 characters and ten attachments per root, OU or account for SCPs; 5,120 characters and five attachments (one taken by the mandatory `RCPFullAWSAccess`) for RCPs.

### Root user

Every account has a root user that bypasses IAM. Use it only for the handful of tasks that require it (closing a standalone account, restoring a locked-out administrator, a few billing tasks). AWS now enforces MFA for root sign-in, and in an organization you can enable **centralized root access management**: the management account (or a delegated IAM administrator) can delete root passwords, access keys and MFA devices from member accounts, and perform the few root-only actions, such as unlocking an S3 bucket whose policy denies everyone, as short-lived privileged sessions. New accounts created in the organization then have no root credentials at all.

## IAM: identities and permissions

### Identity types

| Identity | Credential | Use for |
|----------|-----------|---------|
| **IAM Identity Center user** | SSO sign-in, short-lived role sessions per account | All human access, federated from Okta, Entra ID, Google, or the built-in directory |
| **IAM role** | Temporary STS credentials (15 min to 12 h) | Workloads, cross-account access, CI/CD, humans via Identity Center permission sets |
| **IAM user** | Long-lived password and/or access keys | Only where nothing else works (some third-party tools); avoid for people |
| **Root user** | Account owner credentials | Root-only tasks; otherwise removed or locked away |

The rule that prevents most incidents: **no long-lived access keys**. A role hands out credentials that expire and rotate automatically; an access key sits in a file, environment variable, or git history until someone finds it.

### Policy types

| Type | Attached to | Grants? | Notes |
|------|-------------|---------|-------|
| Identity-based policy | User, group, role | Yes | AWS-managed, customer-managed, or inline |
| Resource-based policy | Bucket, key, queue, role trust policy, etc. | Yes | Names a `Principal`; the only way to grant cross-account access without assuming a role |
| Permissions boundary | User or role | No (caps) | Lets teams create roles without escalating beyond the boundary |
| Session policy | An `AssumeRole` session | No (caps) | Narrows a single session |
| SCP / RCP | Org root, OU, account | No (caps) | See above |

### Policy evaluation

Two kinds of policy *grant*: identity policies, attached to the caller, and resource policies, attached to the thing being called. Everything else (SCPs, RCPs, permissions boundaries, session policies) only *caps* what a grant can achieve. So effective permission is an intersection, and an explicit `Deny` in any of them ends the matter.

<figure class="fig fig--wide">
<svg viewBox="0 0 726 294" role="img" aria-label="Matrix of six actions against four policy types; only s3 GetObject and kms Decrypt are allowed by every row">
  <text class="t2" x="234" y="18" text-anchor="middle">s3:</text>
  <text class="t2" x="234" y="34" text-anchor="middle">GetObject</text>
  <text class="t2" x="322" y="18" text-anchor="middle">s3:</text>
  <text class="t2" x="322" y="34" text-anchor="middle">PutObject</text>
  <text class="t2" x="410" y="18" text-anchor="middle">sqs:</text>
  <text class="t2" x="410" y="34" text-anchor="middle">SendMessage</text>
  <text class="t2" x="498" y="18" text-anchor="middle">kms:</text>
  <text class="t2" x="498" y="34" text-anchor="middle">Decrypt</text>
  <text class="t2" x="586" y="18" text-anchor="middle">iam:</text>
  <text class="t2" x="586" y="34" text-anchor="middle">CreateUser</text>
  <text class="t2" x="674" y="18" text-anchor="middle">ec2:</text>
  <text class="t2" x="674" y="34" text-anchor="middle">RunInstances</text>
  <text class="th" x="8" y="64">Identity policy</text>
  <text class="t2" x="8" y="80">grants</text>
  <rect class="w1" x="193" y="46" width="82" height="40" rx="5"/>
  <path class="s1" d="M227.0 66L232.0 72L242.0 59"/>
  <rect class="w1" x="281" y="46" width="82" height="40" rx="5"/>
  <path class="s1" d="M315.0 66L320.0 72L330.0 59"/>
  <rect class="w1" x="369" y="46" width="82" height="40" rx="5"/>
  <path class="s1" d="M403.0 66L408.0 72L418.0 59"/>
  <rect class="w1" x="457" y="46" width="82" height="40" rx="5"/>
  <path class="s1" d="M491.0 66L496.0 72L506.0 59"/>
  <rect class="w1" x="545" y="46" width="82" height="40" rx="5"/>
  <path class="s1" d="M579.0 66L584.0 72L594.0 59"/>
  <rect class="box" x="633" y="46" width="82" height="40" rx="5"/>
  <path class="s2" d="M668.0 60L680.0 72M680.0 60L668.0 72"/>
  <text class="th" x="8" y="112">SCP</text>
  <text class="t2" x="8" y="128">caps</text>
  <rect class="w1" x="193" y="94" width="82" height="40" rx="5"/>
  <path class="s1" d="M227.0 114L232.0 120L242.0 107"/>
  <rect class="w1" x="281" y="94" width="82" height="40" rx="5"/>
  <path class="s1" d="M315.0 114L320.0 120L330.0 107"/>
  <rect class="w1" x="369" y="94" width="82" height="40" rx="5"/>
  <path class="s1" d="M403.0 114L408.0 120L418.0 107"/>
  <rect class="w1" x="457" y="94" width="82" height="40" rx="5"/>
  <path class="s1" d="M491.0 114L496.0 120L506.0 107"/>
  <rect class="box" x="545" y="94" width="82" height="40" rx="5"/>
  <path class="s2" d="M580.0 108L592.0 120M592.0 108L580.0 120"/>
  <rect class="w1" x="633" y="94" width="82" height="40" rx="5"/>
  <path class="s1" d="M667.0 114L672.0 120L682.0 107"/>
  <text class="th" x="8" y="160">Permissions boundary</text>
  <text class="t2" x="8" y="176">caps</text>
  <rect class="w1" x="193" y="142" width="82" height="40" rx="5"/>
  <path class="s1" d="M227.0 162L232.0 168L242.0 155"/>
  <rect class="w1" x="281" y="142" width="82" height="40" rx="5"/>
  <path class="s1" d="M315.0 162L320.0 168L330.0 155"/>
  <rect class="w1" x="369" y="142" width="82" height="40" rx="5"/>
  <path class="s1" d="M403.0 162L408.0 168L418.0 155"/>
  <rect class="w1" x="457" y="142" width="82" height="40" rx="5"/>
  <path class="s1" d="M491.0 162L496.0 168L506.0 155"/>
  <rect class="box" x="545" y="142" width="82" height="40" rx="5"/>
  <path class="s2" d="M580.0 156L592.0 168M592.0 156L580.0 168"/>
  <rect class="w1" x="633" y="142" width="82" height="40" rx="5"/>
  <path class="s1" d="M667.0 162L672.0 168L682.0 155"/>
  <text class="th" x="8" y="208">Session policy</text>
  <text class="t2" x="8" y="224">caps</text>
  <rect class="w1" x="193" y="190" width="82" height="40" rx="5"/>
  <path class="s1" d="M227.0 210L232.0 216L242.0 203"/>
  <rect class="box" x="281" y="190" width="82" height="40" rx="5"/>
  <path class="s2" d="M316.0 204L328.0 216M328.0 204L316.0 216"/>
  <rect class="box" x="369" y="190" width="82" height="40" rx="5"/>
  <path class="s2" d="M404.0 204L416.0 216M416.0 204L404.0 216"/>
  <rect class="w1" x="457" y="190" width="82" height="40" rx="5"/>
  <path class="s1" d="M491.0 210L496.0 216L506.0 203"/>
  <rect class="box" x="545" y="190" width="82" height="40" rx="5"/>
  <path class="s2" d="M580.0 204L592.0 216M592.0 204L580.0 216"/>
  <rect class="box" x="633" y="190" width="82" height="40" rx="5"/>
  <path class="s2" d="M668.0 204L680.0 216M680.0 204L668.0 216"/>
  <path class="axis" d="M8 240H718"/>
  <text class="th" x="8" y="266">Effective</text>
  <text class="t2" x="8" y="282">every row allows</text>
  <rect class="hot" x="193" y="248" width="82" height="40" rx="5"/>
  <path class="s1" d="M227.0 268L232.0 274L242.0 261"/>
  <rect class="box" x="281" y="248" width="82" height="40" rx="5"/>
  <path class="s2" d="M316.0 262L328.0 274M328.0 262L316.0 274"/>
  <rect class="box" x="369" y="248" width="82" height="40" rx="5"/>
  <path class="s2" d="M404.0 262L416.0 274M416.0 262L404.0 274"/>
  <rect class="hot" x="457" y="248" width="82" height="40" rx="5"/>
  <path class="s1" d="M491.0 268L496.0 274L506.0 261"/>
  <rect class="box" x="545" y="248" width="82" height="40" rx="5"/>
  <path class="s2" d="M580.0 262L592.0 274M592.0 262L580.0 274"/>
  <rect class="box" x="633" y="248" width="82" height="40" rx="5"/>
  <path class="s2" d="M668.0 262L680.0 274M680.0 262L668.0 274"/>
</svg>
<figcaption>One role session in one account, with no resource policy involved. Read each column downwards: the action survives only if every row allows it. The boundary and SCP allow <code>ec2:RunInstances</code>, but they are caps, so without a grant it stays denied.</figcaption>
</figure>

Resource policies add the subtlety. Within one account a bucket or queue policy can grant access without help from the identity policy, and how far that grant reaches depends on which principal it names. Set the policies below and follow the decision.

{% include lab.html id="iam-evaluation" title="Follow an IAM decision" caption="It opens on a classic surprise: the role's policy allows the action, but a permissions boundary that never mentions S3 still blocks it. Now set the resource policy to the role ARN (still denied), then to the session ARN (allowed). Then switch to different accounts and see which grants stop being enough." %}

What to take from it:

- **The principal in a resource policy matters.** Naming the account (`arn:aws:iam::111122223333:root`) grants nothing by itself; it lets that account's IAM policies decide. Naming the **role ARN** grants without an identity policy, but a boundary or session policy that does not allow the action still blocks it. Naming the **role session ARN**, or an IAM user, is a direct grant that only an explicit deny or an organization policy can stop.
- **Across accounts, both sides must allow.** AWS evaluates the request once in the caller's account and once in the resource's account. SCPs apply on the caller's side, RCPs on the resource's side.
- **KMS keys and role trust policies are exceptions.** Their resource policy must always allow the principal, even within one account. The default KMS key policy does this by naming the account, which is why IAM policies normally work for keys.

The error message says which check failed; [Troubleshooting](troubleshooting.html#accessdenied-and-permission-errors) shows how to read it.

### Anatomy of a policy

A bucket policy that lets one role read objects, and refuses any request not sent over TLS:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "AppRoleRead",
      "Effect": "Allow",
      "Principal": { "AWS": "arn:aws:iam::111122223333:role/app-reader" },
      "Action": "s3:GetObject",
      "Resource": "arn:aws:s3:::my-app-bucket/*"
    },
    {
      "Sid": "DenyInsecureTransport",
      "Effect": "Deny",
      "Principal": "*",
      "Action": "s3:*",
      "Resource": ["arn:aws:s3:::my-app-bucket", "arn:aws:s3:::my-app-bucket/*"],
      "Condition": { "Bool": { "aws:SecureTransport": "false" } }
    }
  ]
}
```

- **Effect**: `Allow` or `Deny`; explicit `Deny` always wins.
- **Principal**: who the statement applies to (resource policies only).
- **Action**: API operations as `service:Operation`. Avoid `s3:*` in allows.
- **Resource**: exact ARNs. Note the bucket ARN and object ARN (`/*`) are different resources.
- **Condition**: context checks such as `aws:SecureTransport`, `aws:PrincipalOrgID`, `aws:SourceVpce`, `aws:MultiFactorAuthPresent`, or tag keys for attribute-based access control (ABAC).

### Least privilege with IAM Access Analyzer

Guessing permissions produces either broken deploys or `AdministratorAccess`. IAM Access Analyzer turns it into a data-driven loop:

| Capability | What it does |
|------------|--------------|
| External access findings | Flags resources (buckets, keys, roles, queues, etc.) shared outside your account or organization |
| Internal access findings | Shows which principals inside the organization can reach critical resources |
| Unused access findings | Reports unused roles, access keys, passwords, and unused services/actions in attached policies |
| Policy generation | Builds a policy from a role's actual CloudTrail activity |
| Policy validation and custom checks | Lints policies and, in CI, fails a change that grants new access or public access |

A practical sequence: grant a broad but bounded policy in development, generate a policy from observed activity, review it, deploy that to production, then watch unused-access findings to trim further.

### Common IAM mistakes

- **Daily use of root or long-lived admin users.** Use Identity Center with short sessions; keep break-glass access audited.
- **Access keys in code, AMIs, or CI variables.** Use roles and OIDC federation; scan repositories with a secret scanner and enable GitHub or GitLab push protection.
- **Wildcards on both action and resource.** `"Action": "*"` on `"Resource": "*"` is administrator access regardless of the policy's name.
- **`iam:PassRole` on `*`.** Lets a principal hand any role, including admin roles, to a service it controls. Scope it to specific role ARNs and use the `iam:PassedToService` condition.
- **Trust policies that trust a whole account** (`arn:aws:iam::<id>:root`) when a single role was intended, or third-party trust without an `sts:ExternalId` condition (the confused-deputy problem).

## Credentials for workloads

Workloads should obtain temporary credentials from the platform, never from a stored key.

| Workload | Mechanism |
|----------|-----------|
| EC2 | Instance profile, delivered through the instance metadata service. Require **IMDSv2** (session-token based), which blocks the SSRF-to-metadata attacks that affected IMDSv1 |
| Lambda, ECS/Fargate | Execution role / task role |
| EKS pods | **EKS Pod Identity** (simpler, no OIDC provider per cluster) or IAM Roles for Service Accounts (IRSA) |
| CI/CD (GitHub Actions, GitLab) | OIDC federation: the pipeline's signed token is exchanged for a role session via `sts:AssumeRoleWithWebIdentity` |
| On-premises servers | IAM Roles Anywhere, using X.509 certificates from your CA |

The trust policy is where OIDC federation is secured. This one allows only the `main` branch of one GitHub repository to assume the role:

```json
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Principal": {
      "Federated": "arn:aws:iam::111122223333:oidc-provider/token.actions.githubusercontent.com"
    },
    "Action": "sts:AssumeRoleWithWebIdentity",
    "Condition": {
      "StringEquals": {
        "token.actions.githubusercontent.com:aud": "sts.amazonaws.com",
        "token.actions.githubusercontent.com:sub": "repo:example-org/example-repo:ref:refs/heads/main"
      }
    }
  }]
}
```

Omitting or wildcarding the `sub` condition lets *any* repository on GitHub assume the role.

> **The subject format changed in 2026.** Repositories created, renamed or transferred since 15 July 2026 send a subject with immutable numeric IDs: `repo:example-org@OWNER-ID/example-repo@REPO-ID:ref:refs/heads/main`. The name-only form above still applies to older repositories that have not opted in. A trust policy written for one form rejects the other, and the new form stops someone who re-registers a deleted organization name from inheriting its access.
{: .warning }

Application secrets that cannot be replaced by roles (database passwords, third-party API keys) belong in **Secrets Manager**, which supports automatic rotation, or in SSM Parameter Store `SecureString` parameters for simpler cases.

## Data protection and KMS

### Encryption defaults

| Layer | Current state | What to do |
|-------|---------------|------------|
| S3 at rest | All new objects encrypted with SSE-S3 by default since January 2023 | Use SSE-KMS where you need key-policy control or per-request audit; enable S3 Bucket Keys to cut KMS request costs |
| EBS at rest | Opt-in per account and Region | Turn on EBS encryption by default in every Region you use |
| RDS, DynamoDB, EFS | Encryption chosen at creation (DynamoDB always encrypts) | Enable at creation; an unencrypted RDS instance must be re-created from an encrypted snapshot copy |
| In transit | TLS on all AWS API endpoints | Deny non-TLS access in resource policies; use ACM certificates on load balancers and CloudFront |

### KMS keys

KMS stores keys in FIPS 140-validated HSMs; plaintext key material never leaves the service. There are three ownership models:

| Key type | Who controls the key policy | Rotation | Visible in CloudTrail |
|----------|----------------------------|----------|------------------------|
| AWS owned | The AWS service | Service-defined | No |
| AWS managed (`aws/s3`, `aws/ebs`, ...) | AWS; you can view it | Yearly, automatic | Yes |
| Customer managed | You | Optional automatic (default 365 days, custom period configurable) and on-demand rotation | Yes |

Use customer managed keys when you need to control who can decrypt independently of who can read the storage, share encrypted data across accounts, or revoke access by disabling the key. Rotation replaces only the current key material; KMS keeps old material to decrypt existing ciphertext, so rotation needs no re-encryption and no code change.

Services use **envelope encryption**: KMS generates a data key, the service encrypts data locally with the plaintext data key and stores only the KMS-encrypted copy beside the data.

```mermaid
sequenceDiagram
    participant S as Service (e.g. S3, EBS)
    participant K as AWS KMS
    S->>K: GenerateDataKey(KeyId)
    K-->>S: plaintext data key + encrypted data key
    Note over S: Encrypt data with plaintext key,<br/>discard plaintext key,<br/>store encrypted key with data
    S->>K: Decrypt(encrypted data key)
    Note over K: Key policy + IAM checked,<br/>call logged to CloudTrail
    K-->>S: plaintext data key
```

Because every decrypt is an authorized, logged KMS call, the key policy becomes a second, independent access control on the data: a principal with `s3:GetObject` but without `kms:Decrypt` on the key gets `AccessDenied`.

## Detection and posture management

Prevention eventually fails, so the second half of AWS security is visibility. The services divide the work as follows:

| Service | Answers | Inputs |
|---------|---------|--------|
| **CloudTrail** | Who called which API, when, from where | Management events (always, 90 days searchable free), data events (opt-in, e.g. S3 object reads, Lambda invokes) |
| **Config** | What did this resource look like, and does it comply? | Resource configuration history evaluated against rules |
| **GuardDuty** | Is something malicious happening? | CloudTrail, VPC flow logs, DNS logs, plus optional protection plans |
| **Inspector** | Which workloads have known vulnerabilities? | Continuous CVE and network-reachability scanning of EC2, ECR images, Lambda |
| **Macie** | Where is sensitive data stored? | Automated discovery and classification of S3 objects (PII, credentials) |
| **Security Hub CSPM** | Do we meet a benchmark? | Config-based controls for AWS Foundational Security Best Practices, CIS AWS Foundations (up to v5.0.0), NIST SP 800-53 and 800-171, PCI DSS, and AI workloads |
| **Security Hub** | What should we fix first? | Correlates GuardDuty, Inspector, Macie and CSPM findings into exposure findings and attack paths (OCSF format) |
| **Detective** | What is the scope of this incident? | Graph of CloudTrail, flow logs and findings for investigation |

In 2025 AWS relaunched **Security Hub** as a unified security operations service that correlates signals across GuardDuty, Inspector, Macie and posture checks, surfacing *exposure findings* (a vulnerable, internet-reachable instance with an over-privileged role is one prioritized issue rather than three unrelated alerts) and visual attack paths. The original compliance-checking service continues as **Security Hub CSPM**, which still produces ASFF control findings and a per-standard security score.

GuardDuty's foundational analysis of CloudTrail, VPC flow logs and DNS logs needs no agents. Additional **protection plans** extend it: S3 Protection (data events), EKS audit-log monitoring, Runtime Monitoring (agent-based, for EKS, ECS/Fargate and EC2), Malware Protection for EC2 and for S3 uploads, Malware Protection for AWS Backup, RDS login-activity monitoring, Lambda network activity, and AI Protection (Bedrock, Bedrock AgentCore and SageMaker AI). A newly enabled account gets most plans switched on for a 30-day trial (not Runtime Monitoring, or Malware Protection for S3 and for AWS Backup), so decide what to keep before it ends; plans released later must be enabled by hand. **Extended Threat Detection** correlates individual signals into multi-stage attack sequence findings.

```mermaid
flowchart LR
    CT[CloudTrail] --> GD[GuardDuty]
    Flow[VPC flow + DNS logs] --> GD
    Res[Resource configs]
    Wl[EC2 / ECR / Lambda]
    S3d[S3 data]
    Res --> CFG[Config] --> CSPM[Security Hub CSPM]
    Wl --> INS[Inspector]
    S3d --> MAC[Macie]
    GD --> SH[Security Hub<br/>correlation, exposure findings]
    INS --> SH
    MAC --> SH
    CSPM --> SH
    SH --> EB[EventBridge to<br/>tickets and chat]
```

Operational practices that matter more than any individual service:

- Enable an **organization trail** covering all Regions, delivered to the log-archive account with S3 Object Lock or restrictive bucket policies so an attacker cannot erase their tracks.
- Enable GuardDuty, Security Hub and Inspector **organization-wide in every Region**, including Regions you do not use; attackers favor them. An SCP that denies unused Regions complements this.
- To query CloudTrail beyond the 90-day event history, send events to CloudWatch Logs or query the trail's S3 bucket with Athena. **CloudTrail Lake** closed to new customers on 31 May 2026.
- Use delegated administration so findings aggregate in the security account, and enable cross-Region aggregation.
- Route high-severity findings through EventBridge to a human queue first; automate remediation only for well-understood, low-blast-radius fixes (revoking a public ACL, isolating an instance's security group).

## Edge and network protection

| Control | Protects against | Where it sits |
|---------|------------------|---------------|
| **AWS WAF** | Injection, XSS, bots, credential stuffing, request floods | CloudFront, ALB, API Gateway (REST APIs), AppSync, Cognito, Amplify, Verified Access |
| **Shield Standard** | Common layer 3/4 DDoS | All AWS edge and Regional endpoints, free and automatic |
| **Shield Advanced** | Large or targeted DDoS; includes a response team and cost protection for scaling during attacks | Paid subscription per organization |
| **Security groups** | Unwanted connections to an ENI | Stateful, allow-only, per network interface |
| **Network ACLs** | Coarse subnet-level blocks | Stateless, ordered allow/deny rules |
| **Network Firewall** | Egress filtering, IDS/IPS, domain allow-lists | Dedicated firewall endpoints in the VPC |
| **Firewall Manager** | Drift in WAF, Shield, SG and firewall policy across accounts | Organization-wide policy enforcement |

Start WAF with AWS managed rule groups (Core rule set, Known bad inputs, IP reputation, and the language-specific sets such as SQL database) plus a rate-based rule, and run new rules in **Count** mode before switching them to **Block**. Rate-based rules count requests per aggregation key (IP, forwarded IP, header, or custom keys) over a 1, 2, 5 or 10 minute evaluation window, with a minimum limit of 10 requests. Bot Control and Fraud Control (account-takeover and account-creation prevention) are paid managed rule groups for automated-traffic problems.

## Defense in depth

No layer is reliable alone. What matters is that the layers fail for *different* reasons, so one mistake does not open all of them. Three common incidents, and what still stands in the way:

| | Leaked access key | Bucket policy opened to `*` | Remote code execution in the app |
|---|---|---|---|
| **Edge** (WAF) | No help: the call goes to the AWS API | No help | May block a known payload |
| **Network** | An SCP or role condition on `aws:SourceVpce` or `aws:SourceIp` rejects calls from outside | Same condition in the bucket policy | Security group and egress rules limit where the process can connect |
| **Identity** | Damage limited to that principal's permissions | No help: no identity is needed | Damage limited to the task role; credentials expire within hours |
| **Organization** | SCP blocks unused Regions and disabling of logs | S3 Block Public Access or an RCP refuses the outsider | SCP as at left |
| **Data** (KMS key policy) | `kms:Decrypt` needed as well | Anonymous callers cannot decrypt SSE-KMS objects | No help if the role can decrypt |
| **Detection** | GuardDuty: use from an unusual location | Access Analyzer: external access finding | GuardDuty Runtime Monitoring |

Read a column for its gaps. The last one is the hardest: an attacker inside the application holds the application's own rights, so the size of the task role decides how bad the day gets.

## Reference Terraform baseline

This enables the core detection services in a single account (AWS provider v6). In an organization, run the equivalent from the delegated administrator account with the organization-level resources (`aws_guardduty_organization_configuration`, `aws_securityhub_organization_configuration`). Protection plans and Inspector scan types are billed separately after their trials, so enable what your workloads need.

<details markdown="1">
<summary>Terraform listing: Security Hub CSPM, GuardDuty, Inspector, Access Analyzer, KMS, alerts, WAF</summary>

```hcl
data "aws_caller_identity" "current" {}
data "aws_region" "current" {}

locals {
  region = data.aws_region.current.region
}

# --- Security Hub CSPM: subscribe to chosen standards explicitly ---
resource "aws_securityhub_account" "this" {
  enable_default_standards  = false
  control_finding_generator = "SECURITY_CONTROL" # consolidated control findings
}

resource "aws_securityhub_standards_subscription" "fsbp" {
  standards_arn = "arn:aws:securityhub:${local.region}::standards/aws-foundational-security-best-practices/v/1.0.0"
  depends_on    = [aws_securityhub_account.this]
}

resource "aws_securityhub_standards_subscription" "cis" {
  standards_arn = "arn:aws:securityhub:${local.region}::standards/cis-aws-foundations-benchmark/v/5.0.0"
  depends_on    = [aws_securityhub_account.this]
}

# --- GuardDuty: detector plus protection plans as "features" ---
# (the older `datasources` block is deprecated; newer plans exist only as features)
resource "aws_guardduty_detector" "this" {
  enable                       = true
  finding_publishing_frequency = "FIFTEEN_MINUTES"
}

resource "aws_guardduty_detector_feature" "plans" {
  for_each    = toset(["S3_DATA_EVENTS", "EKS_AUDIT_LOGS", "EBS_MALWARE_PROTECTION", "RDS_LOGIN_EVENTS", "LAMBDA_NETWORK_LOGS"])
  detector_id = aws_guardduty_detector.this.id
  name        = each.value
  status      = "ENABLED"
}

resource "aws_guardduty_detector_feature" "runtime" {
  detector_id = aws_guardduty_detector.this.id
  name        = "RUNTIME_MONITORING"
  status      = "ENABLED"

  additional_configuration {
    name   = "EKS_ADDON_MANAGEMENT"
    status = "ENABLED"
  }
  additional_configuration {
    name   = "ECS_FARGATE_AGENT_MANAGEMENT"
    status = "ENABLED"
  }
}

# --- Inspector and Access Analyzer ---
resource "aws_inspector2_enabler" "this" {
  account_ids    = [data.aws_caller_identity.current.account_id]
  resource_types = ["EC2", "ECR", "LAMBDA", "LAMBDA_CODE"]
}

resource "aws_accessanalyzer_analyzer" "external" {
  analyzer_name = "external-access"
  type          = "ACCOUNT" # ORGANIZATION from the delegated admin account
}

resource "aws_accessanalyzer_analyzer" "unused" {
  analyzer_name = "unused-access"
  type          = "ACCOUNT_UNUSED_ACCESS"

  configuration {
    unused_access {
      unused_access_age = 90
    }
  }
}

# --- Encryption defaults and a customer managed key ---
resource "aws_ebs_encryption_by_default" "this" {
  enabled = true
}

resource "aws_kms_key" "data" {
  description             = "Application data key"
  enable_key_rotation     = true
  rotation_period_in_days = 180
  deletion_window_in_days = 30
  # Supply an explicit key policy in production; the default grants the
  # account's IAM administrators control of the key.
}

# --- Route high-severity CSPM findings to a responder ---
resource "aws_cloudwatch_event_rule" "high_findings" {
  name = "securityhub-high-findings"
  event_pattern = jsonencode({
    source        = ["aws.securityhub"]
    "detail-type" = ["Security Hub Findings - Imported"]
    detail = {
      findings = {
        Severity = { Label = ["CRITICAL", "HIGH"] }
        Workflow = { Status = ["NEW"] }
      }
    }
  })
}

resource "aws_cloudwatch_event_target" "notify" {
  rule = aws_cloudwatch_event_rule.high_findings.name
  arn  = var.security_alerts_sns_topic_arn
}

# --- WAF web ACL with managed rules and a rate limit ---
resource "aws_wafv2_web_acl" "app" {
  name  = "app-web-acl"
  scope = "REGIONAL" # "CLOUDFRONT" must be created in us-east-1

  default_action {
    allow {}
  }

  rule {
    name     = "aws-common"
    priority = 1
    override_action {
      none {}
    }
    statement {
      managed_rule_group_statement {
        vendor_name = "AWS"
        name        = "AWSManagedRulesCommonRuleSet"
      }
    }
    visibility_config {
      cloudwatch_metrics_enabled = true
      metric_name                = "aws-common"
      sampled_requests_enabled   = true
    }
  }

  rule {
    name     = "rate-limit-per-ip"
    priority = 2
    action {
      block {}
    }
    statement {
      rate_based_statement {
        limit                 = 1000
        evaluation_window_sec = 300
        aggregate_key_type    = "IP"
      }
    }
    visibility_config {
      cloudwatch_metrics_enabled = true
      metric_name                = "rate-limit-per-ip"
      sampled_requests_enabled   = true
    }
  }

  visibility_config {
    cloudwatch_metrics_enabled = true
    metric_name                = "app-web-acl"
    sampled_requests_enabled   = true
  }
}
```

</details>

## See also

- [Networking & Content Delivery](networking.html) - VPC design, security groups, CloudFront
- [Troubleshooting](troubleshooting.html) - diagnosing `AccessDenied` and connectivity failures
- [Infrastructure as Code](iac.html) - managing security configuration as code
- [Cloud and Container Security](../cybersecurity/cloud-and-container-security.html) - provider-neutral cloud security concepts
- [Cybersecurity](../cybersecurity/) - general security fundamentals
