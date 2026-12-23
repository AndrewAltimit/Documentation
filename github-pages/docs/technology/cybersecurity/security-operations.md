---
layout: docs
title: "Cybersecurity: Security Operations"
description: "How a security operations center finds attacks that got past prevention: log pipelines, detection engineering, the base-rate problem, threat hunting and offensive validation."
permalink: /docs/technology/cybersecurity/security-operations.html
---

**Security operations** is the continuous work of detecting and stopping attacks that got past preventive controls. The central difficulty is arithmetic, not tooling: malicious events are a tiny fraction of everything logged, so a detection rule can be 99.99% accurate and still bury the people reading its output. This page covers the operations center, the data it runs on, how detections are built and [why most alerts are false](#the-base-rate-problem), and how hunting and offensive testing find what the rules miss. What happens once an alert is confirmed is in [Incident Response](incident-response.html).

```mermaid
flowchart LR
    SRC["Telemetry<br/>(endpoint, identity,<br/>cloud, network, SaaS)"] --> PIPE["Log pipeline<br/>(collect, normalize,<br/>enrich, store)"]
    PIPE --> DET["Detections<br/>(rules, analytics, UEBA)"]
    DET --> TRI["Triage<br/>(SOAR + analysts)"]
    TRI -->|confirmed| IR["Incident response"]
    TRI -->|benign| TUNE["Tuning"]
    HUNT["Threat hunting"] --> PIPE
    HUNT -->|new rule| DET
    VAL["Offensive validation"] -->|coverage gaps| DET
    TUNE --> DET
```

## The Security Operations Center

A **SOC** is the team, processes, and tooling that monitor an environment, analyze what they see, and start the response. Preventive controls such as firewalls, EDR, and access policy lower the number of successful attacks, but never to zero. The SOC exists to catch what they miss.

### Staffing Model

The traditional SOC is organized in tiers, with an alert escalating as it proves real and serious:

| Role | Responsibility |
|------|----------------|
| **Tier 1: triage analyst** | Reviews incoming alerts, closes false positives, escalates credible ones |
| **Tier 2: incident responder** | Investigates and scopes confirmed incidents, starts containment |
| **Tier 3: threat hunter / forensic analyst** | Proactive hunting, malware analysis, complex intrusions |
| **Detection engineer** | Writes, tests, and tunes detections; owns the detection content library |
| **SOC manager** | Metrics, staffing, escalation to leadership, process improvement |

The tiered model's classic failure mode is the **Tier 1 treadmill**: analysts spend their shifts on low-value alerts, fatigue sets in, and real attacks get closed as noise. Most SOCs now push repetitive triage onto automation (SOAR playbooks and, increasingly, AI triage assistants) and flatten the tiers so analysts work incidents end to end. Platforms that correlate alerts from several products into a single incident help, because the analyst starts from one attack story instead of a dozen unrelated alerts.

Many organizations don't run a 24×7 SOC in-house. They buy **MDR** (managed detection and response) or run a hybrid model where a provider covers after-hours triage and the internal team owns detection content and response decisions.

### SOC Metrics

SOC metrics measure speed, signal quality, and coverage:

| Metric | Definition | What it tells you |
|--------|------------|-------------------|
| **MTTD** (mean time to detect) | Compromise → detection | How long attackers operate unseen (**dwell time**) |
| **MTTC** (mean time to contain) | Detection → containment | How fast the SOC stops the damage once it knows; for time to full resolution (MTTR), see [Incident Response](incident-response.html#mttd-and-mttr-measuring-response-performance) |
| **Precision** | Real alerts / all alerts | Detection quality; low precision burns out analysts |
| **Alerts per analyst per shift** | Workload | Capacity and tuning pressure |
| **ATT&CK coverage** | Techniques with a tested detection / techniques in scope | Where detection is missing |
| **Automation rate** | Alerts closed or enriched with no human action | How far automation has taken over routine triage |

Dashboards often label benign alerts ÷ all alerts the "false-positive rate". Statistically that is the false *discovery* rate, 1 − precision. The false-positive *rate* is benign alerts ÷ all benign events, which is thousands of times smaller, and confusing the two is how a bad rule gets described as 99.99% accurate.

For outside reference, Mandiant's *M-Trends 2026* reports a global median dwell time of **14 days** for intrusions investigated in 2025, up from 11 the year before. Espionage and North Korean IT-worker cases had a median of 122 days, longer than the 90 days of logs many organizations keep. Exploits were again the most common initial vector (32%), voice phishing rose to second (11%), and 52% of victims first found the evidence themselves. Medians hide a skewed distribution, so track percentiles (p50, p90), not just means.

```python
from statistics import median, quantiles

def soc_scorecard(incidents, alerts, analyst_shifts):
    """Weekly scorecard. Timestamps are datetimes; incidents are confirmed intrusions."""
    dwell   = [(i.detected_at  - i.compromised_at).total_seconds() / 3600 for i in incidents]
    contain = [(i.contained_at - i.detected_at).total_seconds()   / 3600 for i in incidents]
    benign  = sum(1 for a in alerts if a.disposition == "benign")
    return {
        "dwell_hours_p50":   median(dwell) if dwell else None,
        "dwell_hours_p90":   quantiles(dwell, n=10)[-1] if len(dwell) >= 2 else None,
        "contain_hours_p50": median(contain) if contain else None,
        "precision": round(1 - benign / len(alerts), 3) if alerts else None,
        "alerts_per_analyst_shift": round(len(alerts) / max(analyst_shifts, 1), 1),
    }
```

## SIEM and the Log Pipeline

A **SIEM** (security information and event management) system ingests logs from across the environment, normalizes them, correlates events, and raises alerts. Detection quality depends entirely on the data underneath it: a SIEM cannot alert on a source it never collected or a field it cannot parse.

### Pipeline Stages

```mermaid
flowchart LR
    S["Sources<br/>(IdP, EDR, DNS,<br/>cloud audit, SaaS, app)"] --> C["Collection<br/>(agents, syslog,<br/>API pulls)"]
    C --> R["Route &amp; reduce<br/>(filter, sample,<br/>drop noise)"]
    R --> N["Normalize &amp; enrich<br/>(schema, asset,<br/>identity, intel)"]
    N --> H["Hot tier<br/>(indexed search)"]
    N --> L["Cold / lake tier<br/>(cheap, slow)"]
    H --> D["Detect &amp; correlate"]
    D --> A["Alerts &amp; dashboards"]
```

- **Collection**: agents, syslog, streaming, or API pulls from cloud and SaaS providers. The hard problem is *completeness*: any source you don't collect is a blind spot, and identity and SaaS logs are now as important as endpoint and network data.
- **Routing and reduction**: a **telemetry pipeline** (tools such as Cribl, Vector, or the OpenTelemetry Collector) sits ahead of the SIEM to filter, sample, and reshape events. Because most SIEMs price on ingest volume, dropping predictably useless data before it lands is a direct cost lever and a way to keep the index fast.
- **Normalization and enrichment**: raw logs arrive in dozens of formats and must be mapped to a common schema (so "source IP" is the same field everywhere) and enriched with context: geolocation, asset criticality, resolved user identity, and threat-intel reputation. Open schemas such as the **Open Cybersecurity Schema Framework (OCSF)** and Elastic's ECS reduce the per-source parser sprawl that used to dominate this stage.
- **Storage tiering**: telemetry is large and expensive, so SIEMs split **hot** (recent, fast to search) from **cold or data-lake** tiers (older, cheap object storage, slower to query). The split directly bounds how far back an investigation can reach. **Security data lake** architectures (Amazon Security Lake on OCSF, Google SecOps, Microsoft Sentinel's data lake tier) decouple cheap long-term retention from the query engine so retention is no longer rationed as tightly.

### The Modern Platform

The market has largely folded standalone SIEM, endpoint, and response tooling into unified platforms:

- **XDR** (extended detection and response) correlates detections across endpoint, identity, email, network, and cloud instead of leaving each in its own console. Vendors increasingly ship SIEM and XDR as one product: Microsoft, for example, has been moving Sentinel into the Defender portal.
- **SOAR** (security orchestration, automation, and response) runs playbooks that enrich an alert, isolate a host, or disable an account automatically, so analysts handle exceptions rather than every event. SOAR is now usually a feature of the platform rather than a separate purchase.
- **UEBA** (user and entity behavior analytics) builds behavioral baselines and flags deviations, catching attacks no static rule anticipated, such as a compromised account suddenly pulling gigabytes from a repository it never touched before.
- **AI assistants**: LLM-based "SOC copilots" now summarize incidents, draft queries from natural language, and propose response steps. They accelerate triage but need the same skepticism as any junior analyst; their output is a starting point, not a verdict.

### Detection Queries

SIEM detections are searches over the normalized data, written in the platform's language (SPL in Splunk, KQL in Microsoft Sentinel, YARA-L in Google SecOps) or in **Sigma**, a portable YAML format that converts to many of them. A canonical example is brute-force login detection, here in SPL:

```text
index=auth action=failure
| stats count by src, user
| where count > 5
```

An attacker who throttles evades that fixed threshold: four attempts, wait, four more. A sliding window over a longer period closes the gap:

```text
index=auth action=failure
| bin _time span=1h
| stats count by _time, src, user
| streamstats time_window=24h sum(count) as total by src, user
| where total > 10
```

Password spraying, one password tried against many accounts, never trips either rule, because each user sees one failure. It needs the opposite grouping, distinct *users* per source:

```text
index=auth action=failure
| bin _time span=1h
| stats dc(user) as users, count by _time, src
| where users > 20
```

A sprayer with a pool of proxy addresses defeats this one in turn, and the next rule groups by user agent, network owner or tenant-wide failure rate. Each step moves from a number to a behavior.

## Detection Engineering

**Detection engineering** builds, tests, and maintains the detections the SOC runs on. Detections are software, not one-time configuration, and need the same lifecycle: version control, code review, automated testing, and continuous tuning. Mature teams manage rules as code ("detection-as-code") in a Git repository with CI that validates and deploys them.

### The Detection Lifecycle

1. **Hypothesis.** Name the attacker behavior and the log source that would show it.
2. **Develop** the rule against that source.
3. **Test** it twice: replay the attack to prove it fires, and run it over weeks of ordinary data to count what else it matches.
4. **Deploy** it silently first, then with alerts on.
5. **Tune and monitor.** Track precision per rule, and confirm on a schedule that it still fires.
6. **Revise or retire** it when the log format, the environment or the technique changes.

A good detection is anchored to attacker *behavior*, not to a single indicator. Matching a file hash is trivial to evade: recompile, and the hash changes. Matching a technique forces the attacker to change how they operate.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 296" role="img" aria-label="Pyramid of Pain with six levels from hash values at the base to tactics, techniques and procedures at the top, each with an example and the cost of evading it.">
  <path class="w1" d="M142 26H198L216 66H124Z"/>
  <text x="170" y="52" class="th" text-anchor="middle">TTPs</text>
  <text x="338" y="44">LSASS memory read by an unsigned process</text>
  <text x="338" y="61" class="t2">tough: change how they work</text>
  <path class="grid" d="M220 68H712"/>
  <path class="w1" d="M122 70H218L237 110H103Z"/>
  <text x="170" y="96" class="th" text-anchor="middle">Tools</text>
  <text x="338" y="88">Mimikatz, a specific C2 framework</text>
  <text x="338" y="105" class="t2">challenging: find or build another</text>
  <path class="grid" d="M241 112H712"/>
  <path class="w4" d="M101 114H239L257 154H83Z"/>
  <text x="170" y="140" class="th" text-anchor="middle">Artifacts</text>
  <text x="338" y="132">a URI pattern, a mutex, a pipe name</text>
  <text x="338" y="149" class="t2">annoying: edit and redeploy</text>
  <path class="grid" d="M261 156H712"/>
  <path class="w4" d="M81 158H259L277 198H63Z"/>
  <text x="170" y="184" class="th" text-anchor="middle">Domain names</text>
  <text x="338" y="176">login-example.net</text>
  <text x="338" y="193" class="t2">simple: register another</text>
  <path class="grid" d="M281 200H712"/>
  <path class="w8" d="M61 202H279L298 242H42Z"/>
  <text x="170" y="228" class="th" text-anchor="middle">IP addresses</text>
  <text x="338" y="220">198.51.100.7</text>
  <text x="338" y="237" class="t2">easy: rent another server</text>
  <path class="grid" d="M302 244H712"/>
  <path class="w8" d="M40 246H300L318 286H22Z"/>
  <text x="170" y="272" class="th" text-anchor="middle">Hash values</text>
  <text x="338" y="264">one build of one file</text>
  <text x="338" y="281" class="t2">trivial: recompile</text>
  <path class="grid" d="M322 288H712"/>
  <text x="338" y="14" class="t2">example indicator, and what it costs the attacker to evade</text>
</svg>
<figcaption>David Bianco's Pyramid of Pain. Rules at the base are precise and cheap to write but expire as soon as the attacker rebuilds; rules at the top survive a change of tooling. Threat-intelligence feeds mostly supply the bottom three rows.</figcaption>
</figure>

A web server process has almost no legitimate reason to start a command shell, so the following Sigma rule catches most web shells regardless of which one was uploaded:

```yaml
title: Shell spawned by an IIS worker process
status: experimental
logsource:
  category: process_creation
  product: windows
detection:
  selection:
    ParentImage|endswith: '\w3wp.exe'
    Image|endswith:
      - '\cmd.exe'
      - '\powershell.exe'
      - '\pwsh.exe'
  condition: selection
falsepositives:
  - Applications that shell out by design; exclude by exact command line
level: high
tags:
  - attack.persistence
  - attack.t1505.003
```

### MITRE ATT&CK Coverage

The **MITRE ATT&CK** framework catalogs real-world adversary *tactics* (the goal: Persistence, Lateral Movement) and *techniques* (the method: T1053 Scheduled Task/Job). Detection engineers map rules to techniques to build a **coverage matrix** showing what they can detect, what they can't, and where to invest next. The ATT&CK Navigator is the standard tool for visualizing this heatmap.

ATT&CK is a moving target, and mappings need maintenance twice a year:

- **v18** (October 2025) replaced the free-text "Detections" on each technique with structured **Detection Strategies** and **Analytics**, and deprecated Data Sources in favor of Data Components.
- **v19** (April 2026) split the Enterprise tactic *Defense Evasion* in two: **Stealth** (which keeps the ID TA0005) for hiding from working defenses, and **Defense Impairment** (TA0112) for breaking them. T1562 *Impair Defenses* and its sub-techniques were reissued under new IDs, so old rule tags no longer resolve.
- **v20** (October 2026) added Enterprise techniques for attacks on and with AI systems, including direct and indirect prompt injection.

```python
def coverage_report(detections, techniques_in_scope):
    covered = {d.technique_id for d in detections if d.enabled and d.tested}
    gaps = [t for t in techniques_in_scope if t.id not in covered]
    return {
        "coverage_pct": round(100 * len(covered) / len(techniques_in_scope), 1),
        # Prioritize gaps by how often the technique appears in real intrusions
        "priority_gaps": [t.id for t in sorted(gaps, key=lambda t: -t.prevalence)[:10]],
    }
```

Coverage percentages flatter more than they inform: a detection that exists but is disabled, untested, or drowned in false positives is not real coverage. Weight the matrix by technique prevalence in your threat model, and treat "tested and tuned" as the bar, not "written."

### The base-rate problem

Suppose a rule catches 90% of malicious events and fires on only 1 benign event in 10,000. It sounds excellent. Now run it over 10 million events a day, 10 of them malicious:

- real alerts: $10 \times 0.9 = 9$
- false alerts: $10{,}000{,}000 \times 0.0001 = 1{,}000$
- precision: $9 / 1{,}009 \approx 0.9\%$

More than 99% of the alerts are false. If the team can work 200 a day, it sees a fifth of the queue and, on average, fewer than two of the nine real alerts in it. In general, with $N_b$ benign and $N_m$ malicious events,

$$
\text{precision} = \frac{N_m \cdot \text{TPR}}{N_m \cdot \text{TPR} + N_b \cdot \text{FPR}}
$$

Since $N_b$ is enormous, the false-positive rate decides the outcome. Raising the detection rate from 90% to 100% adds one real alert; cutting false positives tenfold removes 900. The practical way to get there is to require independent signals to agree: two rules that are each wrong once in 10,000 are both wrong once in 100 million, at the cost of missing 19% of attacks instead of 10%.

{% include lab.html id="alert-triage" title="Will anyone see the real alert?" caption="Each signal catches 90% of malicious events; everything else is yours to set. Find the false-positive rate at which the queue fits the team, then double the event volume. Turning on two signals assumes they are fully independent, which real rules never quite are." %}

The same arithmetic, applied to a medical test, is in [Probability and Statistics](../../math/probability-and-statistics.html).

### Tuning: Fighting False Positives

Four ways to raise precision, roughly in order of effort:

- **Narrow the population.** Run the rule only on servers, only on privileged accounts, or only where the parent process is unusual. Fewer benign events enter the calculation.
- **Allow-listing** known-benign behavior (the backup server *should* touch every host at 02:00).
- **Thresholds and aggregation** so a burst becomes one alert, not a hundred.
- **Risk-based alerting**: accumulate small risk scores per user or host across many weak signals and alert when an entity crosses a threshold. This is the two-signal idea generalized.

## Continuous Monitoring

Detections fire on events; continuous monitoring is the broader practice of knowing the security *state* of the environment, including whether the defenses themselves still work. It spans several layers:

- **Telemetry health**: are all expected log sources still reporting? A source that silently goes dark is a blind spot, and disabling logging is a common attacker step. Monitoring for the *absence* of expected data matters as much as monitoring the data.
- **Configuration and posture**: continuous checks that controls hold: are storage buckets still private, is MFA still enforced, did anyone expose a management port? Cloud posture drift is a leading cause of breaches.
- **Vulnerability and patch state**: ongoing scanning so newly disclosed CVEs are matched against the asset inventory quickly, since exploitation of known vulnerabilities remains a top initial vector.
- **Identity and access**: privilege escalation, dormant accounts reactivating, impossible-travel logins, and abuse of OAuth/SaaS grants.

```python
def detect_silent_sources(expected_sources, last_seen, now, max_gap=3600):
    """Alert on the absence of telemetry. Times are Unix seconds."""
    silent = [(src, now - last_seen.get(src, 0))
              for src in expected_sources
              if now - last_seen.get(src, 0) > max_gap]
    return sorted(silent, key=lambda x: -x[1])
```

The mindset overlaps with **Zero Trust**: assume compromise is always possible and verify continuously rather than trusting that yesterday's secure state still holds. (See [Attacks & Network Defense → Zero Trust](attacks-and-defense.html#zero-trust-never-trust-always-verify).)

## Threat Hunting

Not every attacker trips an alert. **Threat hunting** is the proactive, hypothesis-driven search for adversaries that evaded automated detection. Where the SIEM asks "did a known-bad thing happen?", the hunter asks "if a capable attacker were already inside, where would I find them?"

A hunt starts from a hypothesis grounded in attacker behavior, such as "an attacker maintaining persistence would likely register a scheduled task or service on a server that normally has none." The hunter queries the data to confirm or refute it, and every productive hunt feeds back into detection engineering as a new automated rule, so the same hunt never has to be run by hand twice.

### Detecting Beaconing Statistically

Beaconing, malware calling home to its command-and-control server at regular intervals, is one of the most productive hunts because it is hard to hide completely. Even with jitter, callback timing tends to cluster. A hunter quantifies regularity with the coefficient of variation of the inter-arrival gaps:

$$
CV = \frac{\sigma}{\mu}
$$

where $\mu$ is the mean gap between connections and $\sigma$ their standard deviation. Events arriving at random have $CV = 1$; bursty human traffic is well above 1; a perfect timer gives 0. A beacon whose sleep is varied uniformly by a fraction $\pm j$ has $CV = j/\sqrt{3}$, which gives a feel for thresholds: 0.1 catches jitter up to about 17%, and 0.3 catches about 50%.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 294" role="img" aria-label="Five rows of connection times over one hour: beacons with 0, 20 and 50 percent jitter, random arrivals and human browsing, with the measured coefficient of variation of each.">
  <text x="150" y="51" text-anchor="end">Beacon, no jitter</text>
  <path class="grid" d="M160 58H630"/>
  <path class="s2" d="M160.4 34v24M168.1 34v24M175.9 34v24M183.7 34v24M191.5 34v24M199.3 34v24M207.0 34v24M214.8 34v24M222.6 34v24M230.7 34v24M238.6 34v24M246.4 34v24M254.2 34v24M261.9 34v24M269.7 34v24M277.5 34v24M285.4 34v24M293.2 34v24M301.1 34v24M308.9 34v24M316.7 34v24M324.7 34v24M332.6 34v24M340.4 34v24M348.2 34v24M356.1 34v24M364.1 34v24M371.9 34v24M379.7 34v24M387.6 34v24M395.4 34v24M403.2 34v24M411.1 34v24M418.9 34v24M426.8 34v24M434.7 34v24M442.3 34v24M450.2 34v24M458.0 34v24M465.7 34v24M473.5 34v24M481.4 34v24M489.2 34v24M496.9 34v24M504.8 34v24M512.6 34v24M520.6 34v24M528.4 34v24M536.3 34v24M544.2 34v24M552.0 34v24M559.8 34v24M567.7 34v24M575.6 34v24M583.4 34v24M591.1 34v24M599.0 34v24M606.6 34v24M614.5 34v24M622.4 34v24"/>
  <text x="712" y="51" class="th" text-anchor="end">0.01</text>
  <text x="150" y="93" text-anchor="end">Beacon, 20% jitter</text>
  <path class="grid" d="M160 100H630"/>
  <path class="s2" d="M163.9 76v24M172.0 76v24M181.1 76v24M188.0 76v24M197.0 76v24M203.8 76v24M213.1 76v24M221.3 76v24M229.4 76v24M238.7 76v24M247.5 76v24M256.2 76v24M262.7 76v24M270.1 76v24M276.6 76v24M283.5 76v24M290.4 76v24M299.4 76v24M306.0 76v24M313.2 76v24M321.1 76v24M330.0 76v24M339.3 76v24M347.8 76v24M354.7 76v24M362.7 76v24M371.1 76v24M377.6 76v24M386.0 76v24M393.4 76v24M401.5 76v24M409.9 76v24M418.2 76v24M426.1 76v24M434.1 76v24M441.0 76v24M448.9 76v24M455.5 76v24M463.3 76v24M471.2 76v24M479.9 76v24M487.4 76v24M493.8 76v24M501.7 76v24M508.6 76v24M517.2 76v24M524.7 76v24M532.1 76v24M541.2 76v24M548.7 76v24M556.1 76v24M563.4 76v24M571.2 76v24M577.8 76v24M585.8 76v24M594.9 76v24M602.9 76v24M611.5 76v24M620.8 76v24M629.7 76v24"/>
  <text x="712" y="93" class="th" text-anchor="end">0.11</text>
  <text x="150" y="135" text-anchor="end">Beacon, 50% jitter</text>
  <path class="grid" d="M160 142H630"/>
  <path class="s2" d="M164.2 118v24M174.6 118v24M180.5 118v24M188.2 118v24M194.8 118v24M200.8 118v24M209.1 118v24M215.6 118v24M224.3 118v24M232.8 118v24M237.5 118v24M244.9 118v24M251.9 118v24M261.3 118v24M265.9 118v24M271.2 118v24M279.1 118v24M286.2 118v24M295.3 118v24M301.9 118v24M307.3 118v24M318.5 118v24M324.4 118v24M329.4 118v24M335.5 118v24M342.1 118v24M347.8 118v24M355.9 118v24M367.2 118v24M372.1 118v24M379.2 118v24M388.4 118v24M399.2 118v24M411.0 118v24M416.0 118v24M424.2 118v24M435.0 118v24M439.3 118v24M447.8 118v24M453.1 118v24M463.0 118v24M474.3 118v24M482.4 118v24M486.4 118v24M490.8 118v24M498.0 118v24M508.6 118v24M514.3 118v24M523.5 118v24M530.6 118v24M536.6 118v24M546.0 118v24M552.3 118v24M559.2 118v24M569.1 118v24M576.9 118v24M586.9 118v24M594.9 118v24M600.1 118v24M607.5 118v24M618.2 118v24M626.6 118v24"/>
  <text x="712" y="135" class="th" text-anchor="end">0.27</text>
  <text x="150" y="177" text-anchor="end">Random arrivals</text>
  <path class="grid" d="M160 184H630"/>
  <path class="s1" d="M160.0 160v24M163.5 160v24M180.8 160v24M186.8 160v24M192.9 160v24M208.1 160v24M237.8 160v24M256.9 160v24M267.4 160v24M269.6 160v24M277.6 160v24M281.4 160v24M308.6 160v24M315.4 160v24M332.1 160v24M343.1 160v24M343.7 160v24M357.8 160v24M371.0 160v24M387.9 160v24M397.1 160v24M413.9 160v24M420.9 160v24M426.6 160v24M427.6 160v24M439.1 160v24M455.1 160v24M469.3 160v24M471.6 160v24M472.2 160v24M496.2 160v24M504.4 160v24M512.8 160v24M521.0 160v24M527.8 160v24M528.5 160v24M543.1 160v24M554.2 160v24M593.4 160v24M593.5 160v24M603.8 160v24M605.6 160v24M609.9 160v24M615.6 160v24M619.3 160v24"/>
  <text x="712" y="177" class="th" text-anchor="end">0.79</text>
  <text x="150" y="219" text-anchor="end">Person browsing</text>
  <path class="grid" d="M160 226H630"/>
  <path class="s1" d="M161.1 202v24M161.3 202v24M164.7 202v24M164.9 202v24M166.7 202v24M167.2 202v24M167.7 202v24M169.9 202v24M170.9 202v24M173.4 202v24M175.1 202v24M175.6 202v24M197.0 202v24M197.0 202v24M200.3 202v24M200.5 202v24M201.8 202v24M204.5 202v24M204.8 202v24M205.9 202v24M208.9 202v24M210.0 202v24M210.6 202v24M211.6 202v24M214.6 202v24M215.2 202v24M215.5 202v24M216.6 202v24M217.4 202v24M217.8 202v24M217.8 202v24M218.8 202v24M219.6 202v24M220.8 202v24M221.9 202v24M222.1 202v24M223.0 202v24M223.8 202v24M223.9 202v24M224.7 202v24M224.7 202v24M243.8 202v24M249.9 202v24M257.3 202v24M257.3 202v24M258.3 202v24M259.8 202v24M260.2 202v24M260.3 202v24M260.5 202v24M261.0 202v24M261.1 202v24M261.7 202v24M264.0 202v24M264.8 202v24M265.3 202v24M265.3 202v24M265.8 202v24M266.5 202v24M269.8 202v24M272.7 202v24M273.1 202v24M276.5 202v24M277.7 202v24M278.4 202v24M290.0 202v24M290.7 202v24M291.2 202v24M292.1 202v24M293.6 202v24M296.9 202v24M297.1 202v24M298.3 202v24M298.7 202v24M298.7 202v24M301.2 202v24M301.8 202v24M302.8 202v24M303.1 202v24M303.8 202v24M329.9 202v24M330.0 202v24M330.7 202v24M331.3 202v24M331.3 202v24M332.3 202v24M332.7 202v24M333.0 202v24M333.4 202v24M334.7 202v24M334.9 202v24M335.5 202v24M336.6 202v24M337.8 202v24M338.4 202v24M338.4 202v24M338.5 202v24M339.7 202v24M340.1 202v24M340.4 202v24M340.9 202v24M341.4 202v24M342.4 202v24M344.6 202v24M345.1 202v24M345.7 202v24M347.0 202v24"/>
  <text x="712" y="219" class="th" text-anchor="end">2.20</text>
  <text x="712" y="20" class="t2" text-anchor="end">measured CV</text>
  <path class="axis" d="M160 248H630"/>
  <path class="axis" d="M160.0 248v5"/>
  <text x="160" y="268" class="t2" text-anchor="middle">0</text>
  <path class="axis" d="M238.3 248v5"/>
  <text x="238.333" y="268" class="t2" text-anchor="middle">10</text>
  <path class="axis" d="M316.7 248v5"/>
  <text x="316.667" y="268" class="t2" text-anchor="middle">20</text>
  <path class="axis" d="M395.0 248v5"/>
  <text x="395" y="268" class="t2" text-anchor="middle">30</text>
  <path class="axis" d="M473.3 248v5"/>
  <text x="473.333" y="268" class="t2" text-anchor="middle">40</text>
  <path class="axis" d="M551.7 248v5"/>
  <text x="551.667" y="268" class="t2" text-anchor="middle">50</text>
  <path class="axis" d="M630.0 248v5"/>
  <text x="630" y="268" class="t2" text-anchor="middle">60</text>
  <text x="395" y="286" class="t2" text-anchor="middle">minutes; each tick is one outbound connection</text>
</svg>
<figcaption>Simulated connection times with a mean gap of 60 s for the first four rows. Jitter spreads a beacon, but even 50% jitter leaves it far more regular than random arrivals, whose coefficient of variation is 1 on average (0.79 in this short sample).</figcaption>
</figure>

Legitimate software is regular too: update checks, telemetry and monitoring agents all score as beacons. Regularity therefore ranks candidates; it does not convict them. Hunters combine it with rare destinations, uniform request sizes and unusual TLS fingerprints (JA4).

```python
import statistics

def beaconing_score(timestamps, cv_threshold=0.3):
    if len(timestamps) < 20:
        return None  # too few points to judge regularity
    gaps = [t2 - t1 for t1, t2 in zip(timestamps, timestamps[1:])]
    mean = statistics.mean(gaps)
    if mean == 0:
        return None
    cv = statistics.pstdev(gaps) / mean
    return {"coefficient_of_variation": round(cv, 3), "likely_beacon": cv < cv_threshold}
```

Other high-yield hunts look for data staging before exfiltration (large uploads to rare destinations, long DNS queries suggesting tunneling), living-off-the-land use of built-in admin tools, and anomalous OAuth consent grants in cloud tenants.

## Offensive Validation

Defenses are only as good as their last test. Offensive validation deliberately probes your own systems to find what a real adversary would find first, and to confirm the SOC can *see* it.

### Pentest vs. Vulnerability Scan vs. Red Team

These terms are routinely conflated but answer different questions:

| Activity | Question it answers | Scope | Stealth |
|----------|---------------------|-------|---------|
| **Vulnerability scan** | What known weaknesses exist? | Broad, automated | None |
| **Penetration test** | Can a weakness be exploited, and how far? | Defined target | Usually overt |
| **Red team** | Can a realistic adversary reach an objective without being caught? | Whole org, objective-driven | Covert |
| **BAS / continuous validation** | Do our controls still catch known techniques, today? | Broad, automated, safe | Overt |

A **penetration test** follows a fixed sequence (reconnaissance, scanning, exploitation, reporting) under an explicit, signed **rules of engagement** and scope. The deliverable is a prioritized report: each finding with reproduction steps, impact, and remediation guidance. **Breach and attack simulation (BAS)** tools automate the safe replay of known techniques on a continuous schedule, filling the long gap between annual pentests.

### Red, Blue, and Purple Teaming

The most mature validation mirrors real attack and defense with dedicated roles:

```mermaid
flowchart LR
    R["Red team<br/>(offense:<br/>emulate adversary)"] -->|attacks| T["Target<br/>environment"]
    B["Blue team<br/>(defense:<br/>SOC, detection)"] -->|monitors / responds| T
    R <-->|share TTPs| P["Purple team<br/>(collaboration)"]
    B <-->|share gaps| P
    P -->|new detections| B
```

- **Red team**: emulates a specific adversary (usually using ATT&CK-mapped techniques) against the whole organization to test whether the blue team can *detect and respond*, not merely whether a vulnerability exists. Success is measured against an objective ("reach the crown-jewel database without being caught"), and the blue team is typically not warned.
- **Blue team**: the defenders: SOC, detection engineers, and responders working to detect, contain, and evict the red team.
- **Purple team**: not a separate team but a *mode of collaboration*. Red executes a technique, blue checks whether it fired, and if not, a detection is engineered on the spot. Purple teaming turns an adversarial exercise into a fast feedback loop that directly improves coverage. Adversary-emulation tooling (Atomic Red Team, MITRE Caldera, and commercial C2 frameworks under strict authorization) drives the exercises.

The output of a purple-team engagement is a measurable improvement in ATT&CK coverage: every missed technique becomes a new, tested detection, closing the loop back to [detection engineering](#detection-engineering).

## See also

- [Incident Response & Forensics](incident-response.html): what happens once a SOC alert becomes a confirmed incident
- [Foundations & Research](operations-and-response.html): formal security models and current research
- [Compliance & Governance](compliance-and-governance.html): how these metrics reach the board
- [Attacks & Network Defense](attacks-and-defense.html): the attacks this work detects and responds to
- [Application Security](application-and-cloud-security.html): securing the systems the SOC monitors
