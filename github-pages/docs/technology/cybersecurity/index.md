---
layout: docs
title: Cybersecurity
permalink: /docs/technology/cybersecurity/
description: "How attacks work and how systems are defended: cryptography, application, network and cloud security, and the operations that keep them running."
---

**Cybersecurity** protects systems and data against people who are trying to defeat the protection. That adversary is what separates it from reliability engineering: a disk fails at random, but an attacker looks for the one case you did not consider. The aim is not perfection. It is to make realistic attacks unlikely, visible, and survivable at a cost the organization can bear.

## How the Topics Fit Together

An intrusion is a path through several layers, and each kind of attack takes a different path.

<figure class="fig fig--wide">
<svg viewBox="0 0 744 312" role="img" aria-label="Matrix of three attacks against five layers of defence, showing which layer each attack bypasses and which control should stop it">
  <text class="th" x="185" y="20" text-anchor="middle">Edge</text>
  <text class="th" x="307" y="20" text-anchor="middle">Identity</text>
  <text class="th" x="429" y="20" text-anchor="middle">Host or build</text>
  <text class="th" x="551" y="20" text-anchor="middle">Application</text>
  <text class="th" x="673" y="20" text-anchor="middle">Data</text>
  <text class="th" x="4" y="64">Phished</text>
  <text class="th" x="4" y="82">password</text>
  <rect class="box dash" x="128" y="34" width="114" height="68" rx="5"/>
  <text class="t2" x="185" y="64" text-anchor="middle">traffic looks</text>
  <text class="t2" x="185" y="82" text-anchor="middle">normal</text>
  <rect class="w1" x="250" y="34" width="114" height="68" rx="5"/>
  <text class="t2" x="307" y="64" text-anchor="middle">passkeys: nothing</text>
  <text class="t2" x="307" y="82" text-anchor="middle">to phish</text>
  <rect class="w3" x="372" y="34" width="114" height="68" rx="5"/>
  <text class="t2" x="429" y="64" text-anchor="middle">device posture</text>
  <text class="t2" x="429" y="82" text-anchor="middle">check</text>
  <rect class="w3" x="494" y="34" width="114" height="68" rx="5"/>
  <text class="t2" x="551" y="64" text-anchor="middle">least</text>
  <text class="t2" x="551" y="82" text-anchor="middle">privilege</text>
  <rect class="w3" x="616" y="34" width="114" height="68" rx="5"/>
  <text class="t2" x="673" y="64" text-anchor="middle">access</text>
  <text class="t2" x="673" y="82" text-anchor="middle">alerts</text>
  <text class="th" x="4" y="146">Exploited</text>
  <text class="th" x="4" y="164">VPN gateway</text>
  <rect class="w1" x="128" y="116" width="114" height="68" rx="5"/>
  <text class="t2" x="185" y="146" text-anchor="middle">patch KEV</text>
  <text class="t2" x="185" y="164" text-anchor="middle">entries in days</text>
  <rect class="box dash" x="250" y="116" width="114" height="68" rx="5"/>
  <text class="t2" x="307" y="146" text-anchor="middle">no login</text>
  <text class="t2" x="307" y="164" text-anchor="middle">needed</text>
  <rect class="box dash" x="372" y="116" width="114" height="68" rx="5"/>
  <text class="t2" x="429" y="146" text-anchor="middle">no EDR on the</text>
  <text class="t2" x="429" y="164" text-anchor="middle">appliance</text>
  <rect class="w3" x="494" y="116" width="114" height="68" rx="5"/>
  <text class="t2" x="551" y="154" text-anchor="middle">segmentation</text>
  <rect class="w3" x="616" y="116" width="114" height="68" rx="5"/>
  <text class="t2" x="673" y="146" text-anchor="middle">immutable</text>
  <text class="t2" x="673" y="164" text-anchor="middle">backups</text>
  <text class="th" x="4" y="228">Poisoned</text>
  <text class="th" x="4" y="246">dependency</text>
  <rect class="box dash" x="128" y="198" width="114" height="68" rx="5"/>
  <text class="t2" x="185" y="228" text-anchor="middle">arrives with</text>
  <text class="t2" x="185" y="246" text-anchor="middle">your build</text>
  <rect class="box dash" x="250" y="198" width="114" height="68" rx="5"/>
  <text class="t2" x="307" y="228" text-anchor="middle">runs as your</text>
  <text class="t2" x="307" y="246" text-anchor="middle">service</text>
  <rect class="w1" x="372" y="198" width="114" height="68" rx="5"/>
  <text class="t2" x="429" y="228" text-anchor="middle">pinning,</text>
  <text class="t2" x="429" y="246" text-anchor="middle">cool-down</text>
  <rect class="w3" x="494" y="198" width="114" height="68" rx="5"/>
  <text class="t2" x="551" y="228" text-anchor="middle">sandbox,</text>
  <text class="t2" x="551" y="246" text-anchor="middle">egress rules</text>
  <rect class="w3" x="616" y="198" width="114" height="68" rx="5"/>
  <text class="t2" x="673" y="228" text-anchor="middle">scoped, short-</text>
  <text class="t2" x="673" y="246" text-anchor="middle">lived keys</text>
  <rect class="w1" x="128" y="290" width="20" height="16" rx="3"/>
  <text class="t2" x="156" y="303">should stop it here</text>
  <rect class="w3" x="330" y="290" width="20" height="16" rx="3"/>
  <text class="t2" x="358" y="303">limits the damage</text>
  <rect class="box dash" x="520" y="290" width="20" height="16" rx="3"/>
  <text class="t2" x="548" y="303">never sees it</text>
</svg>
<figcaption>Three common intrusions read left to right. Each one bypasses different layers entirely, which is why no single control is enough and why the layers must not share a failure mode.</figcaption>
</figure>

Two lessons follow. First, find the layer where an attack can be *stopped* outright, and put the strongest control there: origin-bound credentials for phishing, fast patching for exposed appliances, pinning for dependencies. Second, assume that control sometimes fails and make the remaining layers independent of it. A backup that the stolen administrator account can delete is not a second layer.

| Layer | Guide |
|-------|-------|
| Data, keys and protocols | [Cryptography](cryptography.html) |
| Application code and APIs | [Application Security](application-and-cloud-security.html) |
| Cloud, containers and workload identity | [Cloud & Container Security](cloud-and-container-security.html) |
| Network, people and suppliers | [Attacks & Network Defense](attacks-and-defense.html) |
| Detection | [Security Operations](security-operations.html) |
| Response and evidence | [Incident Response & Forensics](incident-response.html) |
| Law, audit and risk | [Compliance & Governance](compliance-and-governance.html) |
| Personal data | [Privacy Engineering](privacy-engineering.html) |
| What a security proof means | [Foundations & Research](operations-and-response.html) |

## Core Concepts

| Concept | Meaning |
|---------|---------|
| **CIA triad** | The properties being protected: **confidentiality** (only authorized parties can read), **integrity** (no unauthorized change), **availability** (it works when needed). |
| **Threat model** | A statement of what you protect, from whom, and how they could attack. A control only means something relative to one: disk encryption stops a laptop thief, not malware running as the logged-in user. |
| **Attack surface** | Every point an attacker can touch: exposed services, APIs, identities, dependencies, people. Removing surface is usually cheaper than defending it. |
| **Defense in depth** | Independent layers, so one failure is not a full compromise. |
| **Least privilege** | Each user and workload gets only the access it needs, for only as long as it needs it. This sets the *blast radius* of a compromise. |
| **Zero trust** | Network location grants nothing. Every request is authorized on identity, device state and context ([details](attacks-and-defense.html#zero-trust-never-trust-always-verify)). |
| **Assume breach** | Some attack will succeed, so budget for detection, containment and recovery as well as prevention. |

**A threat model in four questions.** For any design, write down: *What are we building? What can go wrong? What will we do about it? Did we do a good enough job?* For a photo-sharing service the second question might yield "someone guesses another user's photo URL", "a stolen laptop has a valid session", and "an administrator browses private albums". Each has a different control (object-level authorization, short sessions with revocation, access logging with review), and a firewall addresses none of them.

## The Threat Landscape

Techniques change quickly, but the ways in are stable. Two large 2026 reports, covering mostly 2025 incidents, agree on the first one:

| Initial access | Mandiant M-Trends 2026 | Verizon DBIR 2026 |
|----------------|------------------------|-------------------|
| Vulnerability exploitation | 32% (first, for the sixth year running) | 31% (first, for the first time) |
| Stolen or abused credentials | 9% | 13% |
| Voice phishing | 11% (second) | reported under other categories |

The percentages are not directly comparable: Mandiant counts its own investigations with an identified vector, and Verizon a broad set of breaches from many contributors. The DBIR also finds credential abuse *somewhere* in 39% of breaches, and a third party involved in 48%. Several patterns sit behind the numbers:

- **Edge devices are exploited at scale.** VPN gateways and firewalls face the internet, run with high privilege, and rarely host endpoint detection.
- **Attackers log in.** Phishing kits relay the real login page and steal the session after MFA succeeds; callers talk help desks into resetting it. Passkeys and strict reset procedures address the cause.
- **Ransomware is a data-theft business.** Most groups steal data before encrypting, and some no longer bother to encrypt.
- **Suppliers multiply the damage.** Self-spreading malware in package registries was a recurring event through 2025 and 2026.
- **AI works for both sides.** It makes lures and voice clones cheap and speeds up alert triage. Agents that read untrusted text are a new target in their own right.

> **The basics still stop most intrusions.** Patch internet-facing systems in days, starting with CISA's Known Exploited Vulnerabilities catalog. Use phishing-resistant MFA. Remove standing administrator rights. Keep backups that a stolen administrator account cannot delete. Collect enough logs to see what gets through.
{: .key }

## Protecting Passwords: A Worked Example

Password storage shows threat modeling in miniature. The assumption is that the user table *will* be stolen, as LinkedIn's was in 2012 (about 117 million password hashes from it, unsalted SHA-1, went on sale in 2016). The question is what the thief can then do.

| Stored value | What the thief can do |
|--------------|-----------------------|
| Plaintext | Read every password |
| Unsalted fast hash (MD5, SHA-1, SHA-256) | Look up common passwords in precomputed tables, and test one guess against all accounts at once |
| Salted fast hash | No tables, one account at a time, but still billions of guesses per second on one GPU |
| Salted slow, memory-hard hash (Argon2id, scrypt) | Thousands of guesses per second or fewer, so only weak passwords fall |
| Passkey public key | Nothing: there is no secret on the server |

Each row defeats one attacker capability, and only the last defeats phishing and password reuse too. [Cryptography: Password Hashing](cryptography.html#password-hashing) has the measured speeds, parameters and code.

## Suggested Reading Paths

- **Software engineers**: [Cryptography](cryptography.html), [Application Security](application-and-cloud-security.html), [Cloud & Container Security](cloud-and-container-security.html), [Privacy Engineering](privacy-engineering.html).
- **Defenders**: [Attacks & Network Defense](attacks-and-defense.html), [Security Operations](security-operations.html), [Incident Response & Forensics](incident-response.html).
- **Managers and auditors**: [Compliance & Governance](compliance-and-governance.html), [Incident Response & Forensics](incident-response.html), [Privacy Engineering](privacy-engineering.html).
- **Theory**: [Cryptography](cryptography.html), [Foundations & Research](operations-and-response.html), [Advanced Cryptography](../../advanced/cryptography/).

## References and Further Reading

**Books.** Anderson, *Security Engineering* (3rd ed., free online) for the whole field. Aumasson, *Serious Cryptography* (2nd ed., 2024), then Boneh and Shoup, *A Graduate Course in Applied Cryptography* (free online). Zalewski, *The Tangled Web*, on why browsers behave as they do.

**Standards to keep open.** OWASP [Top 10](https://top10.owasp.org/2025/), ASVS and [Cheat Sheet Series](https://cheatsheetseries.owasp.org/); NIST Cybersecurity Framework 2.0, SP 800-53, SP 800-61r3 and SP 800-207; [MITRE ATT&CK](https://attack.mitre.org/); CIS Controls and Benchmarks; the [CISA KEV catalog](https://www.cisa.gov/known-exploited-vulnerabilities-catalog).

**Practice, legally.** [PortSwigger Web Security Academy](https://portswigger.net/web-security), picoCTF, OverTheWire, Hack The Box, TryHackMe, and CloudGoat for AWS. Bug bounty programs publish the scope you may test; anything outside a written scope is unauthorized access.

**Code for this section.** [cryptographic_foundations.py](https://github.com/andrewaltimit/Documentation/blob/main/github-pages/code-examples/technology/cybersecurity/cryptographic_foundations.py), [ml_security.py](https://github.com/andrewaltimit/Documentation/blob/main/github-pages/code-examples/technology/cybersecurity/ml_security.py), [memory_forensics.py](https://github.com/andrewaltimit/Documentation/blob/main/github-pages/code-examples/technology/cybersecurity/memory_forensics.py), [advanced_attacks.py](https://github.com/andrewaltimit/Documentation/blob/main/github-pages/code-examples/technology/cybersecurity/advanced_attacks.py).

## See also

- [Networking](../networking/): the protocols that network security defends
- [AWS Security](../aws/security.html): these ideas applied to one cloud
- [Docker: Storage & Security](../docker/storage-security.html): container isolation in practice
- [Quantum Computing](../quantumcomputing.html): the hardware behind the post-quantum migration
