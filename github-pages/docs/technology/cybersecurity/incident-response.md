---
layout: docs
title: "Cybersecurity: Incident Response & Forensics"
description: "What to do in the first hour of a breach and after it: containment, evidence, notification deadlines, forensics and post-incident review."
permalink: /docs/technology/cybersecurity/incident-response.html
---

**Incident response** is the rehearsed process of containing an attack, removing the attacker and restoring service. **Digital forensics** reconstructs what happened without altering the evidence. The two pull against each other, since the fastest way to stop an attack often destroys the record of it, and most of the judgement on this page concerns that trade. If you are in an incident now, go to [the first steps](#the-golden-hour-first-steps-matter) and the [notification deadlines](#regulatory-notification-deadlines). How attacks are found in the first place is in [Security Operations](security-operations.html).

## The Incident Response Lifecycle

Under the pressure of a live breach, responders should execute a rehearsed plan rather than improvise. Two reference models dominate, and they describe the same work at different granularities:

- **SANS PICERL**: six phases: Preparation, Identification, Containment, Eradication, Recovery, Lessons learned.
- **NIST SP 800-61**: Revision 2 (2012) used four phases: Preparation; Detection & Analysis; Containment, Eradication & Recovery; Post-Incident Activity. **Revision 3 (April 2025)** retires that standalone lifecycle and instead maps incident response onto the six functions of the NIST Cybersecurity Framework 2.0, treating IR as part of ongoing risk management rather than a separate process.

```mermaid
flowchart LR
    subgraph Before["Preparation (continuous)"]
        GV["Govern"]
        ID["Identify"]
        PR["Protect"]
    end
    subgraph During["Incident response"]
        DE["Detect"]
        RS["Respond"]
        RC["Recover"]
    end
    Before --> DE --> RS --> RC
    RC -->|"lessons learned (Identify: Improvement)"| Before
```

The SP 800-61r3 view: Govern, Identify, and Protect are the preparation that happens continuously; Detect, Respond, and Recover are the incident itself; and lessons learned flow back into every function through the CSF's *Improvement* category.

| SANS PICERL | NIST SP 800-61r2 | CSF 2.0 function (SP 800-61r3) | Core question |
|-------------|------------------|--------------------------------|---------------|
| Preparation | Preparation | Govern, Identify, Protect | Are we ready before anything happens? |
| Identification | Detection & Analysis | Detect | Is this an incident, and how bad? |
| Containment | Containment, Eradication & Recovery | Respond | How do we stop it spreading? |
| Eradication | Containment, Eradication & Recovery | Respond | How do we remove the attacker? |
| Recovery | Containment, Eradication & Recovery | Recover | How do we return to normal safely? |
| Lessons learned | Post-Incident Activity | Identify (Improvement) | How do we prevent a repeat? |

### Preparation

Preparation determines how well every later phase goes and is the highest-leverage investment.

- **Incident response plan**: written, approved by leadership, and rehearsed. It defines roles (incident commander, technical lead, communications lead, legal and privacy counsel, executive sponsor), severity levels, escalation thresholds, and who may authorize disruptive actions such as taking production offline or engaging law enforcement.
- **Contacts and retainers**: an out-of-hours call tree including outside counsel, the cyber-insurance carrier (many policies require using approved IR firms and notifying the carrier promptly), an IR retainer firm, and law enforcement contacts.
- **Telemetry**: EDR on endpoints and servers, centralized logs with enough retention to cover typical dwell time (90 days hot and a year or more archived is common), cloud audit logs (AWS CloudTrail, Azure Activity Log, Google Cloud Audit Logs) enabled in every account and region.
- **Out-of-band communication**: a channel the attacker cannot read. If email or the corporate chat tenant is compromised, responders discussing the incident there tip off the attacker.
- **Playbooks**: scenario-specific runbooks (ransomware, business email compromise, cloud credential leak, data exfiltration, insider).
- **Resilience**: offline or immutable backups that have been test-restored, and "break-glass" administrator accounts that do not depend on the identity provider being healthy.
- **Tabletop exercises**: walking the team through a simulated incident, including executives and legal, so the first use of the plan is not during a real breach. CISA publishes free tabletop exercise packages.

### Detection and Analysis

Detection turns an **event** (any observable occurrence) into an **incident** (an event that violates policy or threatens assets). Sources include SIEM and EDR alerts, user reports, threat-intelligence matches, threat hunting, and external parties such as law enforcement, a customer, or the attacker's ransom note. Analysis answers four questions:

- **Is it real?** True positive or false positive.
- **What is the scope?** One host, one account, or the whole identity plane.
- **How severe is it?** Driven by data sensitivity, business impact, and attacker capability.
- **What is the attacker's objective?** Ransomware, espionage, fraud, or disruption, mapped where possible to MITRE ATT&CK techniques.

A simple severity scale keeps escalation consistent:

| Severity | Typical definition | Response |
|----------|-------------------|----------|
| SEV-1 (critical) | Confirmed breach of sensitive data, active ransomware, or outage of critical services | Incident commander, executives, and counsel engaged immediately; 24/7 response |
| SEV-2 (high) | Confirmed compromise, contained scope, no confirmed data loss | Dedicated response team during extended hours |
| SEV-3 (medium) | Suspicious activity or single compromised low-value asset | Handled by on-shift SOC analysts |
| SEV-4 (low) | Policy violation or blocked attempt | Ticketed and trended |

Speed and accuracy here are measured by [MTTD](#mttd-and-mttr-measuring-response-performance).

### Containment

Containment stops the damage from growing.

- **Short-term containment**: immediate actions: network-isolate hosts through EDR, disable or reset compromised accounts, **revoke sessions and tokens** (resetting a password does not invalidate existing OAuth refresh tokens or session cookies), block attacker infrastructure.
- **Long-term containment**: temporary controls that let the business operate while eradication is prepared: emergency patches, tightened segmentation, conditional-access policies, additional monitoring on the affected segment.

Two tensions govern containment decisions:

- **Evidence versus speed.** Powering a host off destroys memory-resident evidence (encryption keys, injected code, network connections). Network isolation severs attacker control while keeping the machine running for acquisition.
- **Tipping off the attacker.** Containing one foothold while others remain can prompt the attacker to accelerate, deploying ransomware early or destroying logs. For a sophisticated intrusion, responders often scope fully first and then contain all known footholds simultaneously.

### Eradication

Eradication removes every attacker foothold: malware, web shells, persistence mechanisms (scheduled tasks, services, startup items, cloud IAM users and access keys, OAuth app grants, mailbox forwarding rules) and attacker-created accounts. It also closes the initial access vector. **Assume there is more than one**: finding one web shell means hunting for the others. Rebuilding hosts from known-good images is usually safer than cleaning in place. After an Active Directory compromise, eradication includes resetting the `krbtgt` account password twice (the domain honors the current and previous keys, so one reset leaves forged "golden tickets" valid), waiting at least the maximum ticket lifetime (10 hours by default) between resets so that legitimate tickets survive, and rotating service-account credentials.

### Recovery

Recovery restores operations and verifies that systems are clean: restore from backups taken **before** the compromise (and scan them, since attackers target backups and sometimes plant persistence in them), rebuild, validate that the entry vector is closed, and bring systems back in tiers with heightened monitoring for the attacker's return. Recovery objectives (RTO and RPO) set in advance by the business-continuity plan decide which systems come back first.

### Lessons Learned

Within about two weeks of closure, the team holds a [post-incident review](#post-incident-review-and-lessons-learned) that captures what happened, what worked, and concrete, owned improvements. This is where the loop closes.

## Playbooks for Common Incident Types

Scenario-specific playbooks turn the generic lifecycle into concrete first actions.

| Incident type | Key first actions | Common pitfalls |
|---------------|-------------------|-----------------|
| **Ransomware** | Isolate affected segments; disable compromised admin accounts; protect and verify backups; identify the strain and check for a public decryptor (No More Ransom); determine whether data was exfiltrated (double extortion) | Rebooting encrypted hosts; restoring into an environment the attacker still controls; paying without legal review (sanctions risk) |
| **Business email compromise** | Revoke sessions and reset credentials; remove malicious inbox rules and OAuth grants; contact the bank immediately to recall fraudulent transfers; review mailbox audit logs for accessed data | Resetting the password but leaving session tokens and forwarding rules in place |
| **Cloud credential leak** | Deactivate the key; review the audit log for everything the key did; check for new IAM users, keys, roles, and compute (crypto-mining); rotate secrets the key could read | Deleting the key before recording its activity; checking only one region |
| **Data exfiltration** | Identify what data left, from where, and when; preserve network and proxy logs; engage counsel early to assess notification duties | Under-scoping; assuming encrypted data is safe without checking key exposure |
| **Insider threat** | Coordinate with HR and legal before acting; preserve evidence quietly; restrict access proportionately | Alerting the subject; evidence handling that is not defensible in employment or criminal proceedings |
| **Supply-chain compromise** | Identify affected versions and where they run; block known indicators; follow the vendor's advisory; hunt for post-exploitation activity | Treating the vendor patch as the end of the incident |

## The Golden Hour: First Steps Matter

The most common early mistakes are instinctive: rebooting the machine, deleting the malware, or wiping the host before anyone has captured evidence or scoped the intrusion.

A workable order for the first hour:

1. **Validate, then declare.** Once the alert is credible, declare an incident and name an incident commander. Declaring activates roles and authority, and it is cheap to downgrade later.
2. **Open a timeline.** Keep a single record of who did what and when, in UTC. It is an operational tool and may become a legal record.
3. **Move to an out-of-band channel.** Assume the attacker can read corporate mail and chat.
4. **Capture volatile evidence.** Do not power the host off. Take memory, connections and running processes first.
5. **Contain.** Isolate the host on the network, revoke sessions, disable accounts. *If damage is spreading now, as with ransomware that is still encrypting, swap steps 4 and 5: isolate first and lose some evidence.*
6. **Preserve logs.** Attackers clear them and default retention ages them out, so export what covers the suspected period.
7. **Scope.** Hunt for the same indicators and techniques on other hosts and accounts, and look for persistence.
8. **Check the clocks.** Ask counsel which [notification deadlines](#regulatory-notification-deadlines) have started. Several run from *awareness*, not from the end of the investigation.

### Order of Volatility

RFC 3227 (*Guidelines for Evidence Collection and Archiving*) orders evidence from most to least volatile. Collect in this order, because touching a volatile tier can change the ones below it.

| Order | Evidence | Typical lifetime | Collection |
|-------|----------|------------------|------------|
| 1 | CPU registers, cache | Nanoseconds | Rarely collected directly |
| 2 | Routing and ARP tables, process table, kernel statistics, **memory** | Seconds to minutes | Memory image (WinPmem, AVML, LiME); EDR live response |
| 3 | Temporary file systems | Minutes to hours | Live collection (Velociraptor, KAPE) |
| 4 | Disk | Days to years | Forensic image |
| 5 | Remote logging and monitoring data | Retention-dependent | SIEM export, cloud audit logs |
| 6 | Physical configuration, network topology | Long-lived | Documentation, photographs |
| 7 | Archival media and backups | Years | Preserve copies |

```bash
# Linux memory acquisition with Microsoft AVML (static binary, no kernel module)
sudo ./avml /mnt/evidence/host01-mem.lime
sha256sum /mnt/evidence/host01-mem.lime > /mnt/evidence/host01-mem.lime.sha256

# Write evidence to external or network storage, never to the suspect disk,
# which would overwrite unallocated space that may hold deleted artifacts.
```

## Regulatory Notification Deadlines

A breach often starts several legal clocks at once. Most run from when the organization becomes *aware* of the incident, so counsel should be engaged in the first hour, not after recovery. The early EU deadlines arrive long before the investigation has answers; they expect a short, provisional statement that later reports correct.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 358" role="img" aria-label="Log-scale timeline of notification deadlines after awareness for DORA, NIS2, CRA, GDPR, SEC, California and HIPAA.">
  <path class="grid" d="M212.2 24V310"/>
  <text x="212.164" y="328" class="t2" text-anchor="middle">4 h</text>
  <path class="grid" d="M350.2 24V310"/>
  <text x="350.206" y="328" class="t2" text-anchor="middle">24 h</text>
  <path class="grid" d="M434.8 24V310"/>
  <text x="434.846" y="328" class="t2" text-anchor="middle">72 h</text>
  <path class="grid" d="M500.1 24V310"/>
  <text x="500.124" y="328" class="t2" text-anchor="middle">1 week</text>
  <path class="grid" d="M612.2 24V310"/>
  <text x="612.243" y="328" class="t2" text-anchor="middle">30 days</text>
  <path class="grid" d="M665.6 24V310"/>
  <text x="665.645" y="328" class="t2" text-anchor="middle">60 days</text>
  <text x="180" y="51" text-anchor="end">DORA (EU finance)</text>
  <path class="edge" d="M190 46H621.9"/>
  <circle class="f1" cx="350.2" cy="46" r="6"/>
  <text x="350.206" y="36" class="t2" text-anchor="middle">initial</text>
  <circle class="f2" cx="457.0" cy="46" r="6"/>
  <text x="457.009" y="36" class="t2" text-anchor="middle">intermediate</text>
  <circle class="f3" cx="621.9" cy="46" r="6"/>
  <text x="621.886" y="36" class="t2" text-anchor="middle">final</text>
  <text x="180" y="91" text-anchor="end">NIS2 (EU)</text>
  <path class="edge" d="M190 86H619.6"/>
  <circle class="f1" cx="350.2" cy="86" r="6"/>
  <text x="350.206" y="76" class="t2" text-anchor="middle">early warning</text>
  <circle class="f2" cx="434.8" cy="86" r="6"/>
  <text x="434.846" y="76" class="t2" text-anchor="middle">notification</text>
  <circle class="f3" cx="619.6" cy="86" r="6"/>
  <text x="619.586" y="76" class="t2" text-anchor="middle">final</text>
  <text x="180" y="131" text-anchor="end">CRA (EU products)</text>
  <path class="edge" d="M190 126H619.6"/>
  <circle class="f1" cx="350.2" cy="126" r="6"/>
  <text x="350.206" y="116" class="t2" text-anchor="middle">early warning</text>
  <circle class="f2" cx="434.8" cy="126" r="6"/>
  <text x="434.846" y="116" class="t2" text-anchor="middle">notification</text>
  <circle class="f3" cx="619.6" cy="126" r="6"/>
  <text x="619.586" y="116" class="t2" text-anchor="middle">final *</text>
  <text x="180" y="171" text-anchor="end">GDPR (EU, UK)</text>
  <path class="edge" d="M190 166H434.8"/>
  <circle class="f2" cx="434.8" cy="166" r="6"/>
  <text x="434.846" y="156" class="t2" text-anchor="middle">regulator</text>
  <text x="180" y="211" text-anchor="end">SEC 8-K (US listed)</text>
  <path class="edge" d="M190 206H457.0"/>
  <circle class="f2" cx="457.0" cy="206" r="6"/>
  <text x="457.009" y="196" class="t2" text-anchor="middle">8-K †</text>
  <text x="180" y="251" text-anchor="end">California</text>
  <path class="edge" d="M190 246H612.2"/>
  <circle class="f3" cx="612.2" cy="246" r="6"/>
  <text x="612.243" y="236" class="t2" text-anchor="middle">residents</text>
  <text x="180" y="291" text-anchor="end">HIPAA (US health)</text>
  <path class="edge" d="M190 286H665.6"/>
  <circle class="f3" cx="665.6" cy="286" r="6"/>
  <text x="665.645" y="276" class="t2" text-anchor="middle">individuals, HHS</text>
  <path class="axis" d="M190 310H712"/>
  <text x="450" y="348" class="t2" text-anchor="middle">time since awareness (log scale)</text>
</svg>
<figcaption>Outer limits, drawn from the moment of awareness. DORA also requires the initial notification within 4 hours of classifying the incident as major. * For a severe incident; for an exploited vulnerability the final report is due 14 days after a fix is available. † Four business days, counted from the finding that the incident is material, not from awareness.</figcaption>
</figure>

| Regime | Scope | Deadline |
|--------|-------|----------|
| **GDPR** (EU/UK) | Personal-data breaches | Supervisory authority within **72 hours** of awareness, unless the breach is unlikely to pose a risk; affected individuals "without undue delay" if high risk |
| **NIS2** (EU) | Significant incidents at essential and important entities | Early warning within **24 hours**; notification within **72 hours**; final report within **one month** of the notification |
| **DORA** (EU financial sector, applies from January 2025) | Major ICT-related incidents | Initial notification within **4 hours** of classifying the incident as major and no later than **24 hours** after awareness; intermediate report within 72 hours of the initial one; final report within one month of the last intermediate report |
| **EU Cyber Resilience Act** (reporting applies from 11 September 2026) | Manufacturers of products with digital elements | Actively exploited vulnerabilities and severe incidents: early warning within **24 hours**, notification within 72 hours, through ENISA's Single Reporting Platform. Final report 14 days after a fix is available (vulnerability) or one month after the notification (incident) |
| **SEC Form 8-K Item 1.05** (US public companies) | Material cybersecurity incidents | Within **four business days** of determining the incident is material |
| **HIPAA** (US health) | Breaches of unsecured protected health information | Individuals without unreasonable delay and within **60 days**; HHS on the same deadline for 500 or more individuals (otherwise in a yearly report); the media when more than 500 residents of one state are affected |
| **US state breach laws** | Personal information of state residents | All 50 states have laws; deadlines range from "without unreasonable delay" to fixed windows of 30–60 days. California has required notice within **30 calendar days** of discovery since January 2026 |
| **CIRCIA** (US critical infrastructure) | Covered cyber incidents and ransom payments | The statute sets 72 hours for incidents and 24 hours for ransom payments, but neither binds until the final rule takes effect. The rule went to White House review in October 2026; we found no sign of publication by December 2026 |
| **PCI DSS** | Compromise of cardholder data | Per card-brand and acquirer rules; typically immediate notification of the acquiring bank |

**What may change.** The European Commission's Digital Omnibus proposal (November 2025) would route GDPR, NIS2 and DORA reports through one EU entry point and give GDPR notifications 96 hours, for high-risk breaches only. In the US, trade groups have asked the SEC to rescind Item 1.05. As of December 2026 we found neither adopted, so the table stands.

Contracts add further obligations: cloud customers, B2B clients, and cyber-insurance policies commonly require notice within 24–72 hours.

## Digital Forensics

Forensics reconstructs what happened in a way that is technically accurate and, if needed, defensible in court or arbitration. The cardinal rule is to **work on verified copies, never originals**.

### The Forensic Disciplines

| Discipline | Evidence | Answers | Common tools |
|------------|----------|---------|--------------|
| **Memory** | RAM image | Running and hidden processes, injected code, network connections, decrypted keys; catches fileless malware | Volatility 3, MemProcFS |
| **Disk** | Bit-for-bit image | Deleted files, file-system timestamps, registry, browser history, execution artifacts (Prefetch, Amcache, ShimCache) | Autopsy / The Sleuth Kit, X-Ways, FTK, EnCase |
| **Endpoint triage** | Targeted artifact collection at scale | Which of thousands of hosts show the indicator | Velociraptor, KAPE, EDR live response |
| **Network** | Packet captures, flow logs, proxy and DNS logs | Command-and-control, lateral movement, exfiltration volumes | Wireshark, Zeek, Arkime |
| **Log and timeline** | Logs from many sources | A single ordered narrative (a "super timeline") | Plaso (log2timeline), Timesketch, SIEM |
| **Cloud** | Control-plane audit logs, snapshots, identity-provider logs | Which identity did what, from where, via which API | CloudTrail Lake, Microsoft Sentinel/Defender, Google Security Operations |

### Memory Analysis

Memory analysis looks for anomalies against known-good behavior: processes with the wrong parent (a Word process spawning PowerShell), executables running from temporary directories, unbacked executable memory regions (a sign of injection), and connections to unfamiliar infrastructure. Volatility 3 is the current framework (Volatility 2 and Rekall are no longer developed):

```bash
pip install volatility3                      # installs the `vol` command

vol -f host01.mem windows.info               # OS build, capture time
vol -f host01.mem windows.pstree             # process tree: look for odd parent/child pairs
vol -f host01.mem windows.cmdline            # full command lines (encoded PowerShell, LOLBins)
vol -f host01.mem windows.netscan            # sockets and connections with owning PIDs
vol -f host01.mem windows.malfind            # executable memory not backed by a file on disk
vol -f host01.mem -o dump/ windows.dumpfiles --pid 4242   # extract files mapped by a process
```

### Acquiring Evidence Soundly

A forensically sound acquisition is **complete** (every sector, including unallocated space and slack) and **verifiable** (its integrity can be proven later).

- **Write-blockers**: hardware or software that makes the source device read-only during imaging.
- **Bit-for-bit imaging**: raw (`dd`, `dc3dd`) or the Expert Witness format (E01, via `ewfacquire` or FTK Imager), which stores case metadata and embedded hashes. For failing drives, `ddrescue` recovers readable sectors first and logs the unreadable ones.
- **Cryptographic hashing**: hash the source and the image at acquisition; matching hashes prove the copy is identical, and re-hashing at every later step proves it has not changed. SHA-256 is standard; MD5 and SHA-1 still appear alongside it for tool compatibility but should not be relied on alone.

```bash
# 1. Hash the source through a write-blocker
sha256sum /dev/sdb | tee source.sha256

# 2. Image it (dc3dd hashes while imaging and logs errors)
dc3dd if=/dev/sdb of=evidence.img hash=sha256 log=acquisition.log

# 3. Verify the image matches the source
sha256sum evidence.img | tee image.sha256

# 4. Analyze only working copies; the original image stays sealed.
#    A later re-hash that differs from image.sha256 means the evidence
#    can no longer be shown to be unaltered.
```

### Cloud and Ephemeral Environments

In cloud and container environments there is often no disk to pull and the "host" may already be gone. The evidence shifts to the control plane:

- **Audit logs are primary evidence.** CloudTrail, Azure Activity and Entra ID sign-in logs, and Google Cloud Audit Logs record which identity called which API, from which IP, with which credentials. Many data-plane events, such as S3 object reads, are not logged unless enabled beforehand.
- **Snapshot before you touch.** Snapshot volumes and capture memory before terminating or rebuilding a compromised instance; move it to an isolation security group rather than stopping it. Changing the security group does not cut connections AWS is already tracking, so an attacker's open session can survive; add a network ACL deny on the subnet if it must end now.
- **Containers are short-lived.** Runtime telemetry (EDR or eBPF sensors such as Falco and Tetragon) and centrally shipped logs are often the only record of what happened inside a pod.
- **Identity is the perimeter.** Cloud intrusions typically start with stolen credentials or tokens, so identity-provider and SaaS audit logs matter as much as host artifacts.

```bash
# AWS: preserve, then isolate, a suspect EC2 instance
aws ec2 create-snapshot --volume-id vol-0abc1234 \
  --description "IR-2026-042 host01 root volume" \
  --tag-specifications 'ResourceType=snapshot,Tags=[{Key=case,Value=IR-2026-042}]'
aws ec2 modify-instance-attribute --instance-id i-0def5678 --groups sg-0123456789abcdef0   # no inbound or outbound rules
aws ec2 create-tags --resources i-0def5678 --tags Key=case,Value=IR-2026-042

# Deactivate (not delete) a leaked access key so its history stays attributable
aws iam update-access-key --user-name ci-deploy \
  --access-key-id AKIAEXAMPLEKEYID --status Inactive
```

## Chain of Custody

Technically accurate evidence is worthless if its integrity can be challenged. **Chain of custody** is the documented, unbroken record of who handled each item of evidence, when, why, and how it was stored, from collection to final disposition. A gap invites the argument that the evidence was altered, and in legal proceedings it may be excluded.

Each entry records **what** the item is (description, serial number, acquisition hash), **who** handed it over and who received it, **when** (date and time, UTC), **where** it was stored between transfers, and **why** it moved.

| Date / time (UTC) | Item | Action | From → To | Hash verified |
|-------------------|------|--------|-----------|---------------|
| 2026-06-06 02:14 | HDD, S/N WD-1234 | Collected and imaged | Host → Forensic lead | `a1b2…` recorded |
| 2026-06-06 03:40 | evidence.img | Working copy made | Forensic lead → Analyst | `a1b2…` match |
| 2026-06-08 09:00 | HDD, S/N WD-1234 | Sealed for storage | Forensic lead → Evidence safe | `a1b2…` match |

Safeguards that keep the chain intact: tamper-evident bags and seals, restricted and logged access to evidence storage, hash re-verification at every transfer, and a single authoritative custody log. For digital-only evidence, write-once (object-lock) storage with access logging plays the role of the evidence safe. The acquisition hash is the anchor that makes the chain provable rather than merely asserted.

## Post-Incident Review and Lessons Learned

An incident is not closed until the organization has learned from it. The **post-incident review** (retrospective, after-action review, or post-mortem) is held soon after recovery while memories are fresh, and produces a written report and a tracked list of improvements.

### Run It Blameless

The review asks *why the system allowed* an error, not who made it. Blame drives incidents underground: people hide mistakes, reporting slows, and the next breach is detected later. Reward early reporting, including of one's own mistakes.

### The Questions to Answer

Walk the attack backward along the kill chain:

| Question | Typical improvement |
|----------|---------------------|
| What was the initial access vector? | Patch, harden, or add MFA to that entry point |
| How did the attacker escalate and move laterally? | Tiered administration, segmentation, credential hygiene |
| What data or systems were accessed? | Data-access logging, DLP, encryption |
| How long were they present before detection? | New detections for each observed technique |
| Where did the response lose time? | Pre-approved actions, access for responders, clearer ownership |
| What was missing? | Runbook, log source, tool, contact |

A durable report format is **summary / timeline / root cause and contributing factors / what went well / what went wrong / action items**. Every action item needs an owner and a due date and should be tracked in the normal ticketing system; an improvement that is written down but never implemented is a vulnerability waiting to be re-exploited.

## MTTD and MTTR: Measuring Response Performance

Two averages dominate reporting: the **mean time to detect** (MTTD) runs from compromise to detection, and the **mean time to respond** (MTTR) from detection to resolution. Two shorter intervals inside MTTR are more useful for finding delays: time to acknowledge (MTTA), which grows with alert fatigue, and time to contain (MTTC), the point at which damage stops growing.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 216" role="img" aria-label="Incident timeline from compromise to resolution showing the intervals measured by time to detect, acknowledge, contain and resolve.">
  <defs><marker id="sbM" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <path class="axis" d="M30 128H700" marker-end="url(#sbM)"/>
  <rect class="w2" x="40" y="120" width="290" height="16" rx="0"/>
  <rect class="w3" x="330" y="120" width="210" height="16" rx="0"/>
  <rect class="w1" x="540" y="120" width="140" height="16" rx="0"/>
  <path class="axis" d="M40 110V146"/>
  <text x="40" y="162" class="th" text-anchor="start">Compromise</text>
  <text x="40" y="179" class="t2" text-anchor="start">day 0</text>
  <path class="axis" d="M330 110V146"/>
  <text x="330" y="162" class="th" text-anchor="middle">Detected</text>
  <text x="330" y="179" class="t2" text-anchor="middle">day 9, 02:14</text>
  <path class="axis" d="M420 110V146"/>
  <text x="420" y="162" class="th" text-anchor="middle">Acknowledged</text>
  <text x="420" y="179" class="t2" text-anchor="middle">02:31</text>
  <path class="axis" d="M540 110V146"/>
  <text x="540" y="162" class="th" text-anchor="middle">Contained</text>
  <text x="540" y="179" class="t2" text-anchor="middle">06:50</text>
  <path class="axis" d="M680 110V146"/>
  <text x="680" y="162" class="th" text-anchor="end">Resolved</text>
  <text x="680" y="179" class="t2" text-anchor="end">day 13</text>
  <path class="edge" d="M40 98V92H330V98"/>
  <text x="185" y="86" text-anchor="middle">time to detect (dwell time)</text>
  <path class="edge" d="M330 98V92H420V98"/>
  <text x="375" y="86" text-anchor="middle">acknowledge</text>
  <path class="edge" d="M330 68V62H540V68"/>
  <text x="435" y="56" text-anchor="middle">time to contain</text>
  <path class="edge" d="M330 38V32H680V38"/>
  <text x="505" y="26" text-anchor="middle">time to resolve</text>
  <text x="185" y="206" class="t2" text-anchor="middle">attacker unobserved</text>
  <text x="435" y="206" class="t2" text-anchor="middle">damage still growing</text>
  <text x="610" y="206" class="t2" text-anchor="middle">cleaning up</text>
</svg>
<figcaption>One incident, not to scale. Containment is the interval that limits damage, so report it separately: a resolution time dominated by rebuilding servers says little about how fast the attacker was stopped.</figcaption>
</figure>

$$
\text{MTTD} = \frac{1}{N} \sum_{i=1}^{N} \left( t^{\text{detect}}_i - t^{\text{compromise}}_i \right)
\qquad
\text{MTTR} = \frac{1}{N} \sum_{i=1}^{N} \left( t^{\text{resolved}}_i - t^{\text{detect}}_i \right)
$$

where the sums run over the $N$ incidents in the measurement window. For comparison, Mandiant's M-Trends 2026 put the global median dwell time at 14 days for intrusions investigated in 2025: about 9 days when the victim found the intrusion itself and 25 when an outsider did.

**Do not report the mean alone.** Incident timings are heavy-tailed. Take ten incidents with dwell times of 1, 1, 2, 2, 3, 4, 5, 8, 14 and 210 days. The mean is 25 days, longer than nine of the ten; the median is 3.5. One old intrusion discovered this quarter will make MTTD jump even if detection improved. Report the median and a high percentile, show the outliers separately, and break the numbers down by incident type so they point to a playbook that needs work.

## See also

- [Security Operations](security-operations.html): SIEM, detection engineering, and threat hunting that feed incident response
- [Compliance & Governance](compliance-and-governance.html): the regulations and frameworks that shape response obligations
- [Privacy Engineering](privacy-engineering.html): personal-data breach handling and DPIAs
- [Attacks & Network Defense](attacks-and-defense.html): ransomware, social engineering, and the attacks that trigger incidents
- [Cloud & Container Security](cloud-and-container-security.html): cloud logging and runtime detection
- [Cryptography](cryptography.html): the hashing behind forensic integrity
