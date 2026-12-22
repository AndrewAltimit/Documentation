---
layout: docs
title: "AWS: Troubleshooting"
description: "How to find the cause of permission errors, unreachable instances, throttling, memory and timeout failures and slow applications, plus a checklist for incidents."
permalink: /docs/technology/aws/troubleshooting.html
---

This page goes from symptom to cause for the failures that come up most: permission errors, unreachable instances, throttling, exhausted memory and time limits, and slow applications. It ends with a checklist for the first hour of a production incident, including a suspected credential compromise.

Commands use AWS CLI v2. Replace the example IDs, and run them with the same profile and Region as the failing workload; many "mysterious" failures turn out to be a different identity or Region from the one you assumed.

## Triage method

Most AWS failures fall into four categories. Classify the symptom first, then open the matching section.

| Category | Typical symptom | First check |
|----------|-----------------|-------------|
| **Permissions** | `AccessDenied`, `UnauthorizedOperation`, `403`, `KMS.AccessDeniedException` | `aws sts get-caller-identity`; read the full error message |
| **Networking** | Timeouts, `Connection refused`, target unhealthy | Security groups, route tables, VPC Reachability Analyzer |
| **Limits** | `Throttling`, `Rate exceeded`, `LimitExceeded`, `InsufficientInstanceCapacity` | Service Quotas, CloudWatch usage metrics |
| **Configuration** | Resource "not found", wrong behavior after a deploy | Region and account, recent CloudTrail write events, IaC drift |

```mermaid
flowchart TD
    S([Something is failing]) --> E{Is there an<br/>error message?}
    E -->|AccessDenied / 403| P[Permissions]
    E -->|Throttling / Rate exceeded| L[Limits]
    E -->|Not found / invalid| C[Configuration:<br/>account, Region, name]
    E -->|No error, just hangs| N[Networking]
    E -->|Process killed / timeout| R[Resource exhaustion:<br/>memory, timeout, concurrency]
    E -->|Works, but slowly| Perf[Performance:<br/>tracing, DB, cache]
    P & L & C & N & R & Perf --> Q{Did anything change<br/>recently?}
    Q -->|Yes| CT[Correlate with CloudTrail<br/>and deploy history]
```

Two questions resolve a surprising share of incidents before any deep diagnosis: *who am I, and where am I?* and *what changed?*

```bash
# Identity, account and Region actually in use (env vars override the profile)
aws sts get-caller-identity
aws configure list            # shows where each setting came from

# Any command: print the signed request, endpoint and retries
aws s3 ls s3://my-bucket --debug 2>&1 | grep -Ei 'endpoint|retry|error'
```

## AccessDenied and permission errors

### Read the message

Most services now name the policy type that caused the denial, and often the policy itself:

<figure class="fig fig--wide">
<svg viewBox="0 0 724 279" role="img" aria-label="An AccessDenied message split into principal, action, resource, policy type and policy ARN">
  <text class="tm" x="10" y="25">User:</text>
  <rect class="w1" x="54.3" y="8" width="419.7" height="25" rx="4"/>
  <text class="tm" x="60.3" y="25">arn:aws:sts::111122223333:assumed-role/app-role/i-0abc</text>
  <text class="t2" x="60.3" y="50">Who actually called. A surprise here means wrong credentials.</text>
  <text class="tm" x="10" y="80">is not authorized to perform:</text>
  <rect class="w3" x="235.5" y="63" width="102.6" height="25" rx="4"/>
  <text class="tm" x="241.5" y="80">s3:GetObject</text>
  <text class="t2" x="241.5" y="105">The action to look for. It can differ from the CLI command name.</text>
  <text class="tm" x="10" y="135">on resource:</text>
  <rect class="w4" x="107.15" y="118" width="268.7" height="25" rx="4"/>
  <text class="tm" x="113.15" y="135">&quot;arn:aws:s3:::reports/2026/q4.csv&quot;</text>
  <text class="t2" x="113.15" y="160">Compare character by character with the Resource in the policy.</text>
  <rect class="w2" x="9" y="173" width="381.95" height="25" rx="4"/>
  <text class="tm" x="15" y="190">with an explicit deny in a service control policy</text>
  <text class="t2" x="15" y="215">Which policy decided: a Deny here, so adding an Allow is useless.</text>
  <rect class="w5" x="9" y="228" width="495.2" height="25" rx="4"/>
  <text class="tm" x="15" y="245">arn:aws:organizations::777788889999:policy/o-.../p-examplepolicy</text>
  <text class="t2" x="15" y="270">The exact policy, when it is a managed one in your organization.</text>
</svg>
<figcaption>An <code>AccessDenied</code> message answers five questions. Read all of it before changing any policy.</figcaption>
</figure>

"No ... policy allows" means something is missing. "Explicit deny" means something is in the way.

| Message fragment | Meaning | Where to fix |
|------------------|---------|--------------|
| `because no identity-based policy allows the ... action` | Nothing grants the action | Add the action and correct resource ARN to the role or user policy |
| `with an explicit deny in an identity-based policy` | A `Deny` in the caller's own policies | Find the deny statement or its condition |
| `with an explicit deny in a resource-based policy` | Bucket, key, queue or other resource policy denies | The resource's policy (often a TLS or VPC-endpoint condition) |
| `... in a service control policy` / `resource control policy` | An organization guardrail | Management or delegated-admin account; not fixable locally |
| `because no permissions boundary allows`, or `no session policy allows` | Granted, but above the caller's ceiling | The boundary attached to the role, or the `AssumeRole` call |
| `Encoded authorization failure message` (EC2 and some others) | Details are encoded | `aws sts decode-authorization-message` |

If several policy types deny a request, the message names only one, so a second denial may appear after you fix the first. The order of evaluation is in [Security](security.html#policy-evaluation), with a lab to try combinations.

```bash
# Decode EC2-style failures (the caller needs sts:DecodeAuthorizationMessage)
aws sts decode-authorization-message --encoded-message "<blob>" \
  --query DecodedMessage --output text | jq .
```

### Narrow the cause

```mermaid
flowchart TD
    A([AccessDenied]) --> W{get-caller-identity shows<br/>the expected role and account?}
    W -->|No| Fix1[Fix credential chain:<br/>profile, env vars, instance/task role]
    W -->|Yes| M{Message names an<br/>explicit deny?}
    M -->|Yes| Fix2[Find the Deny: SCP / RCP,<br/>resource policy, boundary]
    M -->|No| K{Data encrypted with<br/>a KMS key?}
    K -->|Yes| Fix3[Grant kms:Decrypt / GenerateDataKey<br/>in the key policy and IAM]
    K -->|No| X{Cross-account<br/>resource?}
    X -->|Yes| Fix4[Both the identity policy and<br/>the resource policy must allow]
    X -->|No| Fix5[Add the action with the exact ARN:<br/>bucket vs bucket/*, Region, account]
```

Test a hypothesis with the IAM policy simulator. It needs the **role** ARN, not the assumed-role session ARN that `get-caller-identity` returns:

```bash
# arn:aws:sts::111122223333:assumed-role/app-role/session -> arn:aws:iam::111122223333:role/app-role
aws iam simulate-principal-policy \
  --policy-source-arn arn:aws:iam::111122223333:role/app-role \
  --action-names s3:GetObject \
  --resource-arns 'arn:aws:s3:::my-bucket/data/report.csv' \
  --query 'EvaluationResults[].[EvalActionName,EvalDecision]' --output table
```

The simulator does not reproduce every factor (resource policies in other accounts, some condition keys), so confirm against the real call in CloudTrail, where denied requests carry an `errorCode`:

```bash
aws cloudtrail lookup-events --max-results 50 \
  --lookup-attributes AttributeKey=Username,AttributeValue=app-role-session \
  --query 'Events[].CloudTrailEvent' --output text \
  | jq -c 'select(.errorCode != null) | {eventName, errorCode, errorMessage}'
```

### Frequent root causes

- **Wrong resource ARN shape.** `s3:ListBucket` applies to `arn:aws:s3:::bucket`; `s3:GetObject` applies to `arn:aws:s3:::bucket/*`. A policy with only one of them fails the other.
- **KMS.** Reading an SSE-KMS object or an encrypted EBS snapshot needs `kms:Decrypt` on the key, and the key policy must allow it; S3 then reports `AccessDenied` even though the S3 permissions are correct.
- **Cross-account access** needs an allow on both sides; KMS keys used cross-account need the key policy *and* the caller's IAM policy.
- **Missing `iam:PassRole`** when creating a Lambda function, ECS task, or EC2 instance with a role.
- **Lambda in a VPC** failing to create network interfaces: the execution role needs the `AWSLambdaVPCAccessExecutionRole` managed policy (or equivalent `ec2:CreateNetworkInterface` permissions). A service-linked role is not the fix.
- **Wrong credentials picked up.** Environment variables (`AWS_ACCESS_KEY_ID`, `AWS_PROFILE`) take precedence over config files and instance roles; a stale variable in a CI job or shell is a classic cause.
- **Expired session.** `ExpiredToken` or `InvalidClientTokenId` after an SSO session lapses: run `aws sso login --profile <name>`.

## Cannot reach an instance

### Prefer connecting without SSH

Before debugging port 22, consider not using it. **Systems Manager Session Manager** gives a shell over an outbound HTTPS connection from the SSM Agent, needing no inbound rule, key pair or public IP, and every session is logged. **EC2 Instance Connect Endpoint** provides SSH or RDP to instances in private subnets without a bastion host.

```bash
aws ssm start-session --target i-0abc123def456
aws ec2-instance-connect ssh --instance-id i-0abc123def456 --connection-type eice
```

If Session Manager itself cannot connect, the instance lacks the `AmazonSSMManagedInstanceCore` permissions in its instance profile, the agent is not running, or the subnet has no route to the SSM endpoints (NAT gateway or `ssm`, `ssmmessages` and `ec2messages` interface endpoints).

### Walk the network path

A packet must pass every hop below, and the way the connection fails says roughly how far it got.

<figure class="fig fig--wide">
<svg viewBox="0 0 750 140" role="img" aria-label="Seven hops from client to service, grouped by the symptom a failure there produces">
  <defs><marker id="net-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="hot" x="6" y="14" width="94" height="38" rx="5"/>
  <text class="t2" x="53" y="38" text-anchor="middle">Client</text>
  <path class="edge" d="M100 33h12" marker-end="url(#net-a)"/>
  <rect class="box" x="112" y="14" width="94" height="38" rx="5"/>
  <text class="t2" x="159" y="38" text-anchor="middle">Internet gateway</text>
  <path class="edge" d="M206 33h12" marker-end="url(#net-a)"/>
  <text class="t2" x="159" y="72" text-anchor="middle">no public IP</text>
  <rect class="box" x="218" y="14" width="94" height="38" rx="5"/>
  <text class="t2" x="265" y="38" text-anchor="middle">Route table</text>
  <path class="edge" d="M312 33h12" marker-end="url(#net-a)"/>
  <text class="t2" x="265" y="72" text-anchor="middle">no route to igw</text>
  <rect class="box" x="324" y="14" width="94" height="38" rx="5"/>
  <text class="t2" x="371" y="38" text-anchor="middle">Network ACL</text>
  <path class="edge" d="M418 33h12" marker-end="url(#net-a)"/>
  <text class="t2" x="371" y="72" text-anchor="middle">in: port, out: 1024+</text>
  <rect class="box" x="430" y="14" width="94" height="38" rx="5"/>
  <text class="t2" x="477" y="38" text-anchor="middle">Security group</text>
  <path class="edge" d="M524 33h12" marker-end="url(#net-a)"/>
  <text class="t2" x="477" y="72" text-anchor="middle">no inbound rule</text>
  <rect class="box" x="536" y="14" width="94" height="38" rx="5"/>
  <text class="t2" x="583" y="38" text-anchor="middle">Guest OS</text>
  <path class="edge" d="M630 33h12" marker-end="url(#net-a)"/>
  <text class="t2" x="583" y="72" text-anchor="middle">nothing listening</text>
  <rect class="box" x="642" y="14" width="94" height="38" rx="5"/>
  <text class="t2" x="689" y="38" text-anchor="middle">Service</text>
  <text class="t2" x="689" y="72" text-anchor="middle">wrong path, 5xx</text>
  <path class="edge" d="M112 84v8h412v-8"/>
  <text class="th" x="318" y="112" text-anchor="middle">dropped silently</text>
  <text x="318" y="130" text-anchor="middle">connection times out</text>
  <path class="edge" d="M536 84v8h94v-8"/>
  <text class="th" x="583" y="112" text-anchor="middle">answered: RST</text>
  <text class="t2" x="583" y="130" text-anchor="middle">refused at once</text>
  <path class="edge" d="M642 84v8h94v-8"/>
  <text class="th" x="689" y="112" text-anchor="middle">connected</text>
  <text class="t2" x="689" y="130" text-anchor="middle">HTTP error</text>
</svg>
<figcaption>The symptom locates the fault. A timeout means a packet vanished, so look at the first four checks; a refusal means the packet reached the host and nothing was listening.</figcaption>
</figure>

| Check | Command or place | What to look for |
|-------|------------------|------------------|
| Instance health | `aws ec2 describe-instance-status --instance-ids i-...` | Both system and instance status checks `ok`; a failed system check means move the instance (stop/start) |
| Public address | `aws ec2 describe-instances --instance-ids i-... --query 'Reservations[].Instances[].PublicIpAddress'` | A public IPv4 or Elastic IP, if reaching it from the internet |
| Route table | `aws ec2 describe-route-tables --filters Name=association.subnet-id,Values=subnet-...` | `0.0.0.0/0` to an `igw-` for public subnets (a subnet with no explicit association uses the main route table) |
| Network ACL | `aws ec2 describe-network-acls --filters Name=association.subnet-id,Values=subnet-...` | Inbound allow for the port **and** outbound allow for ephemeral ports 1024-65535 |
| Security group | `aws ec2 describe-security-groups --group-ids sg-...` | Inbound rule for the port from your source CIDR or security group |
| Guest OS | EC2 serial console or `aws ec2 get-console-output --instance-id i-...` | Boot errors, `sshd` not running, full disk, host firewall |

**VPC Reachability Analyzer** automates the walk: it analyzes the configuration between a source and destination and names the blocking component.

```bash
PATH_ID=$(aws ec2 create-network-insights-path \
  --source igw-0abc123 --destination i-0abc123def456 \
  --protocol tcp --destination-port 22 \
  --query NetworkInsightsPath.NetworkInsightsPathId --output text)
ANALYSIS_ID=$(aws ec2 start-network-insights-analysis \
  --network-insights-path-id "$PATH_ID" \
  --query NetworkInsightsAnalysis.NetworkInsightsAnalysisId --output text)
aws ec2 describe-network-insights-analyses \
  --network-insights-analysis-ids "$ANALYSIS_ID" \
  --query 'NetworkInsightsAnalyses[0].[Status,NetworkPathFound,Explanations[0].ExplanationCode]'
```

If SSH genuinely must be opened, allow only your current address, never `0.0.0.0/0`:

```bash
MY_IP=$(curl -s https://checkip.amazonaws.com)
aws ec2 authorize-security-group-ingress --group-id sg-0abc123 \
  --ip-permissions "IpProtocol=tcp,FromPort=22,ToPort=22,IpRanges=[{CidrIp=${MY_IP}/32,Description=temp-admin}]"
```

For load-balanced services, check target health first: `aws elbv2 describe-target-health --target-group-arn ...` reports the reason (`Target.Timeout`, `Target.ResponseCodeMismatch`, `Target.FailedHealthChecks`), which usually points at the security group between the load balancer and targets or a wrong health-check path.

## Throttling and quotas

AWS APIs enforce request-rate limits per account and Region, and services enforce resource quotas. The error codes differ by service:

| Code | Typical source |
|------|----------------|
| `Throttling`, `ThrottlingException` | Most control-plane APIs (CloudFormation, IAM, CloudWatch) |
| `RequestLimitExceeded` | EC2 API |
| `TooManyRequestsException` | Lambda, API Gateway |
| `SlowDown` (HTTP 503) | S3, when a prefix exceeds its request rate |
| `ProvisionedThroughputExceededException` | DynamoDB provisioned tables, Kinesis shards |
| `LimitExceededException`, `ServiceQuotaExceededException` | A resource quota, not a rate: retrying will not help |

### Retry correctly

All AWS SDKs already retry throttling errors. Configure the retry mode rather than wrapping calls in your own loop:

```python
import boto3
from botocore.config import Config

# "standard": exponential backoff with jitter. "adaptive" also slows the whole client
# down, which suits a client that talks to one throttled resource.
cfg = Config(retries={"mode": "standard", "max_attempts": 10})
ec2 = boto3.client("ec2", config=cfg)
```

The same settings are available as `AWS_RETRY_MODE` and `AWS_MAX_ATTEMPTS` environment variables or `retry_mode` / `max_attempts` in `~/.aws/config`, which also apply to the CLI. When you do need a manual loop (for example around a batch of calls), use capped exponential backoff with full jitter. The randomness matters more than the exponent:

<figure class="fig fig--wide">
<svg viewBox="0 0 724 332" role="img" aria-label="Two histograms of calls per tenth of a second from 70 throttled clients, with and without jitter">
  <text class="th" x="52" y="16">Exponential backoff, no jitter</text>
  <path class="grid" d="M52 140H716"/>
  <text class="t2" x="46" y="144" text-anchor="end">0</text>
  <path class="grid" d="M52 91.1111H716"/>
  <text class="t2" x="46" y="95.1111" text-anchor="end">40</text>
  <path class="grid" d="M52 42.2222H716"/>
  <text class="t2" x="46" y="46.2222" text-anchor="end">80</text>
  <rect class="f2" x="52" y="54.4" width="1.8" height="85.6"/>
  <rect class="f2" x="62" y="66.7" width="1.8" height="73.3"/>
  <rect class="f2" x="82" y="78.9" width="1.8" height="61.1"/>
  <rect class="f2" x="122" y="91.1" width="1.8" height="48.9"/>
  <rect class="f2" x="202" y="103.3" width="1.8" height="36.7"/>
  <rect class="f2" x="362" y="115.6" width="1.8" height="24.4"/>
  <rect class="f2" x="682" y="127.8" width="1.8" height="12.2"/>
  <path class="s3" d="M52 127.778H716"/>
  <path class="axis" d="M52 140H716"/>
  <text x="716" y="34" text-anchor="end">280 calls, all served after 31.6 s</text>
  <text class="th" x="52" y="166">Exponential backoff, full jitter</text>
  <path class="grid" d="M52 290H716"/>
  <text class="t2" x="46" y="294" text-anchor="end">0</text>
  <path class="grid" d="M52 241.111H716"/>
  <text class="t2" x="46" y="245.111" text-anchor="end">40</text>
  <path class="grid" d="M52 192.222H716"/>
  <text class="t2" x="46" y="196.222" text-anchor="end">80</text>
  <rect class="f1" x="52" y="193.4" width="1.8" height="96.6"/>
  <rect class="f1" x="54" y="268.0" width="1.8" height="22.0"/>
  <rect class="f1" x="56" y="272.9" width="1.8" height="17.1"/>
  <rect class="f1" x="58" y="277.8" width="1.8" height="12.2"/>
  <rect class="f1" x="60" y="276.6" width="1.8" height="13.4"/>
  <rect class="f1" x="62" y="281.4" width="1.8" height="8.6"/>
  <rect class="f1" x="64" y="285.1" width="1.8" height="4.9"/>
  <rect class="f1" x="66" y="286.3" width="1.8" height="3.7"/>
  <rect class="f1" x="68" y="288.8" width="1.8" height="1.2"/>
  <rect class="f1" x="70" y="288.8" width="1.8" height="1.2"/>
  <rect class="f1" x="72" y="287.6" width="1.8" height="2.4"/>
  <rect class="f1" x="74" y="287.6" width="1.8" height="2.4"/>
  <path class="s3" d="M52 277.778H716"/>
  <path class="axis" d="M52 290H716"/>
  <text x="716" y="184" text-anchor="end">152 calls, all served after 1.2 s</text>
  <text class="t2" x="52" y="308" text-anchor="middle">0</text>
  <text class="t2" x="152" y="308" text-anchor="middle">5</text>
  <text class="t2" x="252" y="308" text-anchor="middle">10</text>
  <text class="t2" x="352" y="308" text-anchor="middle">15</text>
  <text class="t2" x="452" y="308" text-anchor="middle">20</text>
  <text class="t2" x="552" y="308" text-anchor="middle">25</text>
  <text class="t2" x="652" y="308" text-anchor="middle">30</text>
  <text class="t2" x="384" y="326" text-anchor="middle">seconds</text>
  <text class="t2" x="716" y="270" text-anchor="end">limit: 10 calls per 0.1 s</text>
</svg>
<figcaption>Seventy clients are throttled together by an API that serves 10 calls per 0.1 s. Without jitter they return together too: each wave serves ten and rejects the rest, while the API sits idle in between. Random delays use the same capacity continuously. Simulated with base 0.5 s and cap 20 s. The jittered panel is one random run; in repeated runs the last client usually gets through after 1.3 to 2.5 s.</figcaption>
</figure>

```python
import random, time

def backoff_delays(base=0.5, cap=20.0, attempts=8):
    for n in range(attempts):
        yield random.uniform(0, min(cap, base * 2 ** n))   # "full jitter"
```

Beyond retries: batch operations (`SendMessageBatch`, `BatchWriteItem`), cache describe/list results instead of polling, and replace polling with EventBridge events or waiters.

### Check and raise quotas

```bash
# EC2 On-Demand Standard instances quota, measured in vCPUs (not instance count)
aws service-quotas get-service-quota --service-code ec2 --quota-code L-1216C47A

# Request an increase; track it with list-requested-service-quota-change-history
aws service-quotas request-service-quota-increase \
  --service-code ec2 --quota-code L-1216C47A --desired-value 256
```

Many quotas publish usage to CloudWatch (namespace `AWS/Usage`), so you can alarm at 80% of a quota before it becomes an outage. `InsufficientInstanceCapacity` is different: AWS lacks capacity for that instance type in that AZ right now. Retry in another AZ, allow several instance types (Auto Scaling mixed-instances policies, EC2 Fleet), or reserve capacity ahead with On-Demand Capacity Reservations.

## Lambda and container failures

### Memory

| Platform | Signature of running out of memory |
|----------|------------------------------------|
| Lambda | `Runtime exited with error: signal: killed` or `Runtime.OutOfMemory`; `Max Memory Used` equals `Memory Size` in the `REPORT` line |
| ECS | Stopped reason `OutOfMemoryError: Container killed due to memory usage`; exit code `137` |
| EKS | Pod status `OOMKilled`; `kubectl describe pod` shows `Last State: Terminated, Reason: OOMKilled` |

Every Lambda invocation ends with a `REPORT` log line. CloudWatch Logs Insights summarizes it:

```
filter @type = "REPORT"
| stats max(@maxMemoryUsed / 1000 / 1000) as maxMemMB,
        max(@memorySize / 1000 / 1000) as configuredMB,
        pct(@duration, 99) as p99ms,
        count(@initDuration) as coldStarts
  by bin(1h)
```

Lambda allocates CPU in proportion to memory (a full vCPU at 1,769 MB), so raising memory often shortens duration enough to cost the same or less. **AWS Lambda Power Tuning** measures this trade-off for a specific function.

```bash
aws lambda update-function-configuration --function-name my-function --memory-size 1024
```

### Timeouts and concurrency

- **Lambda timeout** (maximum 1,800 seconds): the log shows `Task timed out after N seconds`. Common causes are a downstream call without its own timeout, a VPC function trying to reach the internet without a NAT gateway or VPC endpoint, or a database connection pool exhausted by many concurrent invocations (use RDS Proxy).
- **API Gateway 504**: the REST API integration timeout defaults to 29 seconds (Regional and private REST APIs can request a higher limit); HTTP APIs allow up to 30 seconds. Long work belongs in an asynchronous pattern (queue plus status endpoint).
- **Lambda throttling (`429`, `TooManyRequestsException`)**: the account's Regional concurrency quota or a function's reserved concurrency is exhausted. Check the `Throttles` and `ConcurrentExecutions` metrics.

## Slow applications

### Trace first

Distributed tracing shows where the time goes across services. **AWS X-Ray SDKs and the X-Ray daemon entered maintenance mode on 25 February 2026** (security fixes only); new instrumentation should use **OpenTelemetry**, through the AWS Distro for OpenTelemetry (ADOT) or the CloudWatch agent, which still send traces to X-Ray and CloudWatch Application Signals.

```bash
# Python: zero-code OpenTelemetry instrumentation of boto3, requests, Flask/Django, DB drivers
pip install opentelemetry-distro opentelemetry-exporter-otlp
opentelemetry-bootstrap -a install
OTEL_SERVICE_NAME=orders opentelemetry-instrument python app.py
```

For Lambda, enable active tracing and add the ADOT Lambda layer, or use Application Signals for Lambda. See [Distributed Tracing](../../observability/tracing.html) for concepts.

### Common bottlenecks

| Layer | Evidence | Typical fix |
|-------|----------|-------------|
| Database | High `DBLoad`, top SQL in CloudWatch Database Insights (it replaced the Performance Insights console in mid-2026; Standard mode keeps 7 days) | Index the top queries, add read replicas, cache |
| Connections | Many short Lambda invocations, `too many connections` | RDS Proxy or a connection pool |
| EBS | `VolumeQueueLength` high; `BurstBalance` falling on gp2 | Move to gp3 and provision IOPS/throughput; check the instance's EBS bandwidth limit |
| CPU credits | `CPUCreditBalance` at zero on T-family instances | Unlimited mode or a non-burstable instance type |
| CDN | Low `CacheHitRate` on CloudFront | Tighten the cache key (fewer headers, cookies, query strings); set `Cache-Control` |
| Cross-AZ / NAT | High latency and data-processing charges | VPC endpoints, keep chatty services in the same AZ |

For PostgreSQL on RDS or Aurora, `pg_stat_statements` ranks queries by cost. The timing columns are `total_exec_time` and `mean_exec_time` in PostgreSQL 13 and later (they were `total_time` and `mean_time` before):

```sql
SELECT query,
       calls,
       round(total_exec_time::numeric, 1) AS total_ms,
       round(mean_exec_time::numeric, 2)  AS mean_ms,
       rows
FROM pg_stat_statements
ORDER BY total_exec_time DESC
LIMIT 10;
```

CloudFront metrics live in `us-east-1` with the dimension `Region=Global`; `CacheHitRate` requires the distribution's additional metrics to be enabled.

```bash
aws cloudwatch get-metric-statistics --region us-east-1 \
  --namespace AWS/CloudFront --metric-name CacheHitRate \
  --dimensions Name=DistributionId,Value=E123EXAMPLE Name=Region,Value=Global \
  --statistics Average --period 3600 \
  --start-time "$(date -u -d '-24 hours' +%FT%TZ)" --end-time "$(date -u +%FT%TZ)"
```

## Emergency response playbook

When production is down, work the phases in order. Assign an incident lead and a scribe before touching anything, and keep a timestamped log; it becomes the post-incident review.

```mermaid
flowchart LR
    A["0-5 min<br/>Assess<br/>scope, AWS health,<br/>alarms, recent changes"] --> B["5-15 min<br/>Mitigate<br/>roll back, fail over,<br/>scale, shed load"]
    B --> C["15-60 min<br/>Stabilize<br/>confirm recovery,<br/>communicate, watch"]
    C --> D["After<br/>Review<br/>root cause, actions,<br/>alarms and runbooks"]
```

### Assess (first 5 minutes)

```bash
# Is it AWS? Account-specific events. The Health API needs Business Support+,
# Enterprise Support or Unified Operations; the console dashboard is free.
aws health describe-events --region us-east-1 \
  --filter eventStatusCodes=open,eventTypeCategories=issue

# What is alarming?
aws cloudwatch describe-alarms --state-value ALARM \
  --query 'MetricAlarms[].[AlarmName,StateReason]' --output table

# What changed? Write (non-read-only) API calls in the last hour
aws cloudtrail lookup-events --max-results 50 \
  --lookup-attributes AttributeKey=ReadOnly,AttributeValue=false \
  --start-time "$(date -u -d '-1 hour' +%FT%TZ)" \
  --query 'Events[].[EventTime,EventName,Username]' --output table
```

Also check the deployment pipeline history. A deploy, configuration change, or certificate expiry within the last hour is the most likely cause, and rolling it back is usually the fastest mitigation.

### Mitigate by symptom

| Symptom | Check | Common mitigation |
|---------|-------|-------------------|
| Everything returns 5xx | Load balancer target health, Auto Scaling activity, recent deploy | Roll back; restore desired capacity; fail over via Route 53 health checks |
| Database connection errors | `DatabaseConnections` vs `max_connections`, failover events, security groups | RDS Proxy, kill runaway sessions, scale instance, trigger failover |
| API Gateway 5xx | Lambda `Errors`, `Throttles`, integration latency | Raise reserved concurrency, roll back function version via alias |
| Queue backlog growing | SQS `ApproximateAgeOfOldestMessage`, consumer errors | Scale consumers; move poison messages to a DLQ |
| Single-AZ impairment | AWS Health, per-AZ metrics | Zonal shift with Application Recovery Controller to move load balancer traffic away from the AZ |

### Suspected credential compromise

Treat unexplained resource creation (often GPU instances in unused Regions), IAM changes, or a GuardDuty finding such as `UnauthorizedAccess:IAMUser/InstanceCredentialExfiltration` as a security incident:

1. **Contain.** Deactivate the exposed access key (`aws iam update-access-key --status Inactive`). For a role, use **Revoke active sessions** in the IAM console, which attaches a policy denying all sessions issued before now (`aws:TokenIssueTime`).
2. **Scope.** Search CloudTrail across all Regions for the key or session. Look for new IAM users, keys, roles, trust-policy changes, and launched resources.
3. **Eradicate.** Delete attacker-created resources and identities; rotate any secrets the principal could read.
4. **Recover and learn.** Replace long-lived keys with roles, and add SCPs that deny unused Regions.

AWS Security Incident Response (included with Enterprise Support) and the AWS Customer Incident Response Team can assist. See [Incident Response](../cybersecurity/incident-response.html) for the general process.

### After the incident

Write a blameless review covering timeline, impact, root cause, and why detection took as long as it did. Aim to leave behind at least one new alarm, runbook entry or guardrail.

## See also

- [Monitoring & Messaging](monitoring.html) - CloudWatch metrics, logs, alarms, and dashboards
- [Security & Identity](security.html) - IAM policy evaluation, GuardDuty, and Security Hub
- [Networking & Content Delivery](networking.html) - VPC routing, security groups, and NACLs
- [Compute Services](compute.html) - EC2 and Lambda limits and configuration
