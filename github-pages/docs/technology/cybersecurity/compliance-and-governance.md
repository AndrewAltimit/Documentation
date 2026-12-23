---
layout: docs
title: "Cybersecurity: Compliance & Governance"
description: "Which security rules apply and since when, how audits and frameworks fit together, and how to decide what risk reduction is worth paying for."
permalink: /docs/technology/cybersecurity/compliance-and-governance.html
---

**Security governance** decides which risks matter, who owns them, and how controls are chosen, funded and checked. **Compliance** is the part of that work driven by outside obligations: laws, contracts and certifications. This page explains what the main rules require and [when each takes effect](#cybersecurity-regulation), how one set of controls can satisfy most of them, and how to put a [money value on risk](#quantitative-risk-analysis) well enough to decide what to fund. Building privacy law into systems is covered in [Privacy Engineering](privacy-engineering.html). Nothing here is legal advice.

## Regulations, Standards, and Frameworks

Compliance obligations come in four kinds, and confusing them causes both over- and under-investment:

| Kind | Imposed by | Examples | Consequence of failure |
|------|-----------|----------|------------------------|
| **Regulation** | Law, for anyone in scope | GDPR, NIS2, DORA, HIPAA, SEC disclosure rules | Fines, enforcement orders, personal liability for executives |
| **Contractual standard** | Commercial agreements | PCI DSS (card brands), customer security addenda | Loss of the ability to process cards, lost contracts, breach-related fines |
| **Voluntary attestation or certification** | Chosen by the organization, usually because customers demand it | SOC 2, ISO/IEC 27001, CSA STAR, FedRAMP (for US federal sales) | Lost deals; no direct legal penalty |
| **Program framework** | Adopted as internal scaffolding | NIST CSF 2.0, CIS Controls, NIST SP 800-53 | None directly; they organize the work that satisfies everything above |

These overlap heavily. The efficient approach is a single **control set** with shared evidence, mapped to every obligation in scope, rather than one parallel program per framework:

| Control | PCI DSS 4.0.1 | ISO/IEC 27001:2022 Annex A | SOC 2 | NIST CSF 2.0 | NIS2 Art. 21(2) |
|---|---|---|---|---|---|
| Authentication and MFA | 8.3–8.5 | A.5.17, A.8.5 | CC6.1 | PR.AA | (j) |
| Encryption and keys | 3, 4 | A.8.24 | CC6.1, CC6.7 | PR.DS | (h) |
| Logging and monitoring | 10 | A.8.15, A.8.16 | CC7.2 | DE.CM, DE.AE | (b), as part of incident handling |
| Vulnerability management | 6.3, 11.3 | A.8.8 | CC7.1 | ID.RA | (e) |
| Incident response | 12.10 | A.5.24–A.5.28 | CC7.3–CC7.5 | RS, RC | (b), and Art. 23 |
| Suppliers | 12.8 | A.5.19–A.5.23 | CC9.2 | GV.SC | (d) |

One MFA rollout with one set of evidence answers a whole row. What differs is scope and strictness: PCI DSS prescribes details, ISO 27001 and SOC 2 ask you to justify and evidence your own choice, and NIS2 asks for measures proportionate to the risk.

Compliance is a floor, not a measure of security: organizations with clean audit reports are breached too. Compliance works best as a **by-product** of a risk-driven program.

## Privacy Regulation

### GDPR

The EU General Data Protection Regulation (applicable since May 2018; mirrored in the UK GDPR) gives people enforceable rights over data about them. Processing requires one of six **lawful bases** (consent, contract, legal obligation, vital interests, public task, or legitimate interests) and a defined purpose.

- **Principles (Article 5)**: lawfulness, fairness and transparency; purpose limitation; data minimization; accuracy; storage limitation; integrity and confidentiality; and **accountability**, meaning the controller must be able to *demonstrate* compliance, which in practice means records of processing, data protection impact assessments (DPIAs), and documented decisions.
- **Data-subject rights**: access, rectification, erasure, restriction, portability, and objection (including to profiling). Each is an engineering requirement: you cannot honor an erasure request if you cannot find all of a person's data.
- **Security of processing (Article 32)**: "appropriate technical and organisational measures", explicitly naming encryption and pseudonymization.
- **Privacy by design and by default (Article 25)**: protections belong in the design, and the most protective setting must be the default.
- **Breach notification**: to the supervisory authority within **72 hours** of becoming aware of a personal-data breach, and to affected individuals without undue delay when the risk to them is high (see [Incident Response](incident-response.html#regulatory-notification-deadlines)).
- **International transfers**: data leaving the EU needs an adequacy decision (for the US, the 2023 Data Privacy Framework, which the EU General Court upheld in September 2025; an appeal, C-703/25 P, was lodged with the Court of Justice), standard contractual clauses, or binding corporate rules.
- **Penalties**: up to **€20 million or 4% of worldwide annual turnover**, whichever is higher. DLA Piper counted €7.1 billion in fines from May 2018 to January 2026. The largest is still €1.2 billion against Meta (2023), for EU–US data transfers.

### The Global Privacy Landscape

| Jurisdiction | Law | Notes |
|--------------|-----|-------|
| EU / UK | GDPR / UK GDPR | The template for most later laws |
| United States | No comprehensive federal law | Twenty-four state laws, counting Florida's narrower one; Oklahoma and Louisiana (effective January 2027), Alabama (May 2027) and Vermont (January 2028) joined in 2026. Also sector laws: HIPAA (health), GLBA (finance), COPPA (children) |
| China | PIPL (2021) | Consent-centric; data localization and security assessments for cross-border transfers |
| India | DPDP Act (2023) | Rules notified November 2025; the main duties on notice, consent, security and breach reporting apply from May 2027 |
| Brazil | LGPD (2020) | Closely modeled on GDPR |

### AI Regulation

The **EU AI Act** (Regulation 2024/1689, in force since August 2024) regulates AI systems by risk tier. An amending regulation, the "Digital Omnibus on AI" (2026/1744, in force since 27 July 2026), postponed the heaviest duties shortly before they were due:

| Applies from | What |
|---|---|
| 2 February 2025 | Prohibited practices, such as social scoring |
| 2 August 2025 | Obligations on providers of general-purpose AI models |
| 2 August 2026 | General application, including most transparency duties (Art. 50) and enforcement powers |
| 2 December 2026 | New ban on systems that generate child sexual abuse material or non-consensual intimate imagery; machine-readable marking of AI output for generators already on the market before August 2026 |
| **2 December 2027** | High-risk systems listed in Annex III (hiring, credit, education, law enforcement and others); originally August 2026 |
| **2 August 2028** | High-risk AI embedded in regulated products (Annex I) |

The Act applies alongside GDPR wherever AI systems process personal data. **ISO/IEC 42001** (2023) provides a certifiable AI management system standard analogous to ISO 27001, and the **NIST AI Risk Management Framework** is the common voluntary reference in the US.

## Cybersecurity Regulation

A newer wave of regulation targets security directly rather than through privacy, and increasingly makes **boards and senior management personally accountable**.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 306" role="img" aria-label="Timeline from 2024 to 2028 of when PCI DSS 4.0.1, NIS2, DORA, the Cyber Resilience Act, the EU AI Act and the CCPA regulations take effect.">
  <path class="grid" d="M150.0 20V278"/>
  <path class="grid" d="M262.0 20V278"/>
  <path class="grid" d="M374.0 20V278"/>
  <path class="grid" d="M486.0 20V278"/>
  <path class="grid" d="M598.0 20V278"/>
  <path class="grid" d="M710.0 20V278"/>
  <text x="206" y="296" class="t2" text-anchor="middle">2024</text>
  <text x="318" y="296" class="t2" text-anchor="middle">2025</text>
  <text x="430" y="296" class="t2" text-anchor="middle">2026</text>
  <text x="542" y="296" class="t2" text-anchor="middle">2027</text>
  <text x="654" y="296" class="t2" text-anchor="middle">2028</text>
  <text x="140" y="53" text-anchor="end">PCI DSS 4.0.1</text>
  <path class="grid" d="M150 48H710"/>
  <path class="s1" d="M199.7 48H710"/>
  <circle class="f1" cx="199.7" cy="48" r="6"/>
  <text x="199.737" y="38" class="t2" text-anchor="middle">published</text>
  <circle class="f1" cx="289.9" cy="48" r="6"/>
  <text x="289.877" y="38" class="t2" text-anchor="middle">all v4 requirements</text>
  <text x="140" y="95" text-anchor="end">NIS2</text>
  <path class="grid" d="M150 90H710"/>
  <path class="s1" d="M238.9 90H710"/>
  <circle class="f1" cx="238.9" cy="90" r="6"/>
  <text x="238.912" y="80" class="t2" text-anchor="middle">transposition due</text>
  <text x="140" y="137" text-anchor="end">DORA</text>
  <path class="grid" d="M150 132H710"/>
  <path class="s1" d="M266.9 132H710"/>
  <circle class="f1" cx="266.9" cy="132" r="6"/>
  <text x="266.912" y="122" class="t2" text-anchor="middle">applies</text>
  <text x="140" y="179" text-anchor="end">CRA</text>
  <path class="grid" d="M150 174H710"/>
  <path class="s1" d="M255.4 174H710"/>
  <circle class="f1" cx="255.4" cy="174" r="6"/>
  <text x="255.43" y="164" class="t2" text-anchor="middle">in force</text>
  <circle class="f1" cx="451.7" cy="174" r="6"/>
  <text x="451.737" y="164" class="t2" text-anchor="middle">reporting</text>
  <circle class="box" cx="591.7" cy="174" r="6"/>
  <text x="591.737" y="164" class="t2" text-anchor="middle">full</text>
  <text x="140" y="221" text-anchor="end">EU AI Act</text>
  <path class="grid" d="M150 216H710"/>
  <path class="s1" d="M271.6 216H710"/>
  <circle class="f1" cx="271.6" cy="216" r="6"/>
  <text x="271.64" y="206" class="t2" text-anchor="middle">bans</text>
  <circle class="f1" cx="327.6" cy="216" r="6"/>
  <text x="327.64" y="206" class="t2" text-anchor="middle">GPAI</text>
  <circle class="f1" cx="439.6" cy="216" r="6"/>
  <text x="439.64" y="206" class="t2" text-anchor="middle">general</text>
  <circle class="box" cx="589.0" cy="216" r="6"/>
  <text x="588.974" y="206" class="t2" text-anchor="middle">high risk</text>
  <text x="140" y="263" text-anchor="end">CCPA rules</text>
  <path class="grid" d="M150 258H710"/>
  <path class="s1" d="M374.0 258H710"/>
  <circle class="f1" cx="374.0" cy="258" r="6"/>
  <text x="374" y="248" class="t2" text-anchor="middle">in effect</text>
  <circle class="box" cx="486.0" cy="258" r="6"/>
  <text x="492" y="248" class="t2" text-anchor="start">ADMT</text>
  <circle class="box" cx="626.0" cy="258" r="6"/>
  <text x="626" y="248" class="t2" text-anchor="middle">first audits</text>
  <path class="sa dash" d="M483.1 20V278"/>
  <text x="488.114" y="14" class="t2" text-anchor="middle">December 2026</text>
  <path class="axis" d="M150 278H710"/>
</svg>
<figcaption>Filled markers are in effect as of December 2026. The AI Act dates reflect the July 2026 amendment, which moved the high-risk duties from August 2026 to December 2027 (August 2028 for AI built into regulated products).</figcaption>
</figure>


| Regulation | Scope | Key obligations |
|------------|-------|-----------------|
| **NIS2 Directive** (EU; transposition was due 17 October 2024. Most member states now have laws in force; the Commission took Ireland, Spain, France and the Netherlands to court over delays in July 2026) | "Essential" and "important" entities across 18 sectors (energy, transport, health, digital infrastructure, ICT service providers, manufacturing, and more) | Risk-management measures (Art. 21) including supply-chain security; 24-hour early warning and 72-hour incident notification; management bodies must approve measures and receive training, and can be held liable |
| **DORA** (EU; applies from 17 January 2025) | Banks, insurers, investment firms, and their critical ICT providers | ICT risk management, major-incident reporting, resilience testing including threat-led penetration testing, and oversight of critical third-party ICT providers |
| **Cyber Resilience Act** (EU; in force December 2024) | Manufacturers of hardware and software products with digital elements sold in the EU | Vulnerability and incident reporting since **11 September 2026**; secure-by-design requirements, vulnerability handling, security updates for the support period, and SBOMs from **11 December 2027** |
| **SEC cybersecurity disclosure rules** (US, from December 2023) | US-listed public companies | Disclose material incidents on Form 8-K within four business days of determining materiality; describe risk management, strategy, and governance annually in Form 10-K. Trade groups have petitioned to rescind the 8-K item; it remained in effect at our last check (December 2026) |
| **HIPAA Security Rule** (US) | Healthcare providers, plans, clearinghouses, and their business associates | Administrative, physical, and technical safeguards for electronic protected health information; risk analysis; breach notification. A stricter rewrite proposed in January 2025 is not expected to be final before July 2027 |
| **CMMC 2.0** (US; in defense contracts since November 2025) | Defense contractors handling Federal Contract Information or Controlled Unclassified Information | Three levels: Level 1 (basic safeguarding, self-assessed), Level 2 (the 110 requirements of NIST SP 800-171 Rev. 2, self- or third-party assessed), Level 3 (adds selected SP 800-172 requirements, government-assessed). Mandatory third-party assessment was due on 10 November 2026 but was **suspended on 13 July 2026** pending a program review; self-assessments still apply |

## PCI DSS: Protecting Payment Card Data

Any organization that stores, processes, or transmits payment card data must comply with the **Payment Card Industry Data Security Standard**, a contractual requirement enforced by the card brands through acquiring banks. It is not a law, but non-compliance can mean fines, higher processing fees, and ultimately losing the ability to accept cards.

**Version status.** PCI DSS v3.2.1 was retired in March 2024 and v4.0 at the end of 2024; **v4.0.1** (June 2024, a clarification release) is current as of December 2026. The 51 "future-dated" v4.0 requirements became mandatory on **31 March 2025**, so the full v4 standard is in force.

The standard has six goals and twelve principal requirements:

| Goal | Principal requirements |
|------|------------------------|
| Build and maintain a secure network and systems | 1. Network security controls · 2. Secure configurations |
| Protect account data | 3. Protect stored account data · 4. Strong cryptography in transit over open networks |
| Maintain a vulnerability management program | 5. Anti-malware · 6. Secure systems and software |
| Implement strong access control | 7. Need-to-know access · 8. Identify users and authenticate · 9. Physical access |
| Regularly monitor and test networks | 10. Log and monitor all access · 11. Test security regularly |
| Maintain an information security policy | 12. Organizational policies and programs |

Notable changes in v4:

- **MFA for all non-console access** into the cardholder data environment, not just remote and administrative access (Req. 8.4.2). Ordinary user accounts that log in only with phishing-resistant factors, such as passkeys, are exempt.
- **Payment-page script integrity**: inventory, authorize, and monitor every script on payment pages, and detect unauthorized changes to them (Req. 6.4.3 and 11.6.1), in response to Magecart-style web skimming.
- **Targeted risk analyses** that let organizations set the frequency of some controls themselves, and a **customized approach** that allows alternative controls meeting a requirement's stated objective.
- Stronger password requirements (12 characters minimum) and automated log review.

### Scope Reduction

The most effective PCI strategy is to keep card data out of your systems, because every system that stores, processes or transmits it is in scope, and so is every system that can connect to one that does.

```mermaid
flowchart LR
    B["Customer browser"] -->|"card entered in processor-hosted field or redirect"| PSP["Payment processor<br/>(stores PAN)"]
    PSP -->|"opaque token"| APP["Your application"]
    APP -->|"charge token"| PSP
    APP --> DB[("Your database<br/>tokens only")]
```

With hosted payment fields or a redirect, the primary account number (PAN) never touches your servers, which can reduce the assessment to the shortest self-assessment questionnaire (SAQ A). Since January 2025, SAQ A no longer includes 6.4.3 and 11.6.1, but e-commerce merchants must confirm that their site is not susceptible to script attacks that could affect the payment system: embedding a hosted field in a page full of third-party scripts is not a free pass. Tokens are useless outside the processor, so a stolen token database does not expose card numbers.

When PAN must be stored, v4 requires:

```python
# PCI DSS v4.0.1, Requirement 3 (illustrative only).
#
# 3.3.1  Sensitive authentication data (full track data, CVV2/CVC2, PIN/PIN
#        block) must NOT be retained after authorization, even encrypted.
# 3.4.1  PAN is masked when displayed: at most the BIN (first 6 or 8 digits)
#        and the last 4 digits are visible, and only to roles that need more.
# 3.5.1  PAN is rendered unreadable wherever it is stored: strong
#        cryptography with managed keys, truncation, index tokens, or
#        keyed cryptographic hashes of the entire PAN.

def mask_pan(pan: str) -> str:
    return pan[:6] + "*" * (len(pan) - 10) + pan[-4:]

def store_pan(pan: str) -> None:
    ciphertext = kms_encrypt(key_id="pan-key", plaintext=pan.encode())  # key in KMS/HSM
    db.insert("cards", pan_encrypted=ciphertext, pan_display=mask_pan(pan))
```

## Attestation: SOC 2 and ISO/IEC 27001

Regulations say what you must do; attestations are how you **prove to customers** that you do it. Enterprise procurement typically asks for a SOC 2 Type II report or an ISO 27001 certificate before signing.

**SOC 2**, defined by the AICPA, is an auditor's report on a service organization's controls against the **Trust Services Criteria**: Security (the mandatory "common criteria"), plus optionally Availability, Processing Integrity, Confidentiality, and Privacy. A **Type I** report assesses whether controls are suitably *designed* at a point in time; a **Type II** report tests whether they *operated effectively* over a period (typically 6–12 months) and is the one customers expect. The organization defines its own controls; the auditor opines on them.

**ISO/IEC 27001** specifies an **information security management system (ISMS)** and is certified by an accredited certification body. Its core is a risk-based cycle: assess risks, select controls to treat them, record the choices and justifications in a **Statement of Applicability**, and improve continuously through internal audit and management review. **Annex A** lists 93 reference controls in four themes (organizational, people, physical, technological) in the 2022 revision; certificates against the older 2013 edition expired when the transition period ended on 31 October 2025. Certification runs on a three-year cycle with annual surveillance audits.

| Aspect | SOC 2 | ISO/IEC 27001 |
|--------|-------|---------------|
| Output | CPA firm's attestation report (Type I or II), shared under NDA | Public certificate from an accredited body |
| Origin | AICPA (US) | ISO/IEC (international) |
| Structure | Trust Services Criteria; organization-defined controls | ISMS requirements (clauses 4–10) + Annex A controls |
| Coverage period | Point in time (Type I) or a review period (Type II) | Three-year cycle with annual surveillance |
| Typical buyers | North American SaaS customers | Global, especially Europe and Asia |

Related schemes include **ISO/IEC 27701** (privacy management; the October 2025 edition can be certified without ISO 27001), **ISO/IEC 27017/27018** (cloud security and cloud PII), **CSA STAR** (cloud), **ISO/IEC 42001** (AI), and **FedRAMP** (US federal cloud authorization). Compliance-automation platforms that continuously collect evidence from cloud APIs, identity providers, and ticketing systems have made "continuous compliance" the norm for smaller companies, replacing annual screenshot-gathering.

## Building a Security Program

A security *program* turns individual controls into a sustained, improving practice. It needs a **governance structure** (who owns risk, who approves exceptions, how the board is informed), a **risk-management process**, and an **operational backbone** of policies, standards, training, and metrics. The CISO role typically reports to the CEO, CIO, or general counsel; regulations such as NIS2 and the SEC rules now require the board itself to oversee cybersecurity risk.

### NIST Cybersecurity Framework 2.0

The **NIST CSF 2.0** (February 2024) is the most widely used program framework. Version 2.0 broadened it from critical infrastructure to all organizations and added a sixth function, **Govern**, which informs the other five.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 234" role="img" aria-label="The six functions of the NIST Cybersecurity Framework 2.0: Govern spans Identify, Protect, Detect, Respond and Recover.">
  <rect class="hot" x="20" y="20" width="680" height="52" rx="6"/>
  <text x="360" y="42" class="th" text-anchor="middle">Govern</text>
  <text x="360" y="61" class="t2" text-anchor="middle">strategy, roles, policy, oversight, supply-chain risk</text>
  <path class="edge" d="M84 72V92"/>
  <rect class="box" x="20" y="92" width="128" height="92" rx="6"/>
  <text x="84" y="114" class="th" text-anchor="middle">Identify</text>
  <text x="84" y="134" class="t2" text-anchor="middle">assets</text>
  <text x="84" y="151" class="t2" text-anchor="middle">risk</text>
  <text x="84" y="168" class="t2" text-anchor="middle">improvement</text>
  <path class="edge" d="M222 72V92"/>
  <rect class="box" x="158" y="92" width="128" height="92" rx="6"/>
  <text x="222" y="114" class="th" text-anchor="middle">Protect</text>
  <text x="222" y="134" class="t2" text-anchor="middle">identity, data</text>
  <text x="222" y="151" class="t2" text-anchor="middle">platforms</text>
  <text x="222" y="168" class="t2" text-anchor="middle">training</text>
  <path class="edge" d="M360 72V92"/>
  <rect class="w2" x="296" y="92" width="128" height="92" rx="6"/>
  <text x="360" y="114" class="th" text-anchor="middle">Detect</text>
  <text x="360" y="134" class="t2" text-anchor="middle">monitoring</text>
  <text x="360" y="151" class="t2" text-anchor="middle">event analysis</text>
  <path class="edge" d="M498 72V92"/>
  <rect class="w2" x="434" y="92" width="128" height="92" rx="6"/>
  <text x="498" y="114" class="th" text-anchor="middle">Respond</text>
  <text x="498" y="134" class="t2" text-anchor="middle">management</text>
  <text x="498" y="151" class="t2" text-anchor="middle">mitigation</text>
  <text x="498" y="168" class="t2" text-anchor="middle">communication</text>
  <path class="edge" d="M636 72V92"/>
  <rect class="w2" x="572" y="92" width="128" height="92" rx="6"/>
  <text x="636" y="114" class="th" text-anchor="middle">Recover</text>
  <text x="636" y="134" class="t2" text-anchor="middle">restoration</text>
  <text x="636" y="151" class="t2" text-anchor="middle">communication</text>
  <path class="edge" d="M20 200V206H286V200"/>
  <text x="153" y="224" class="t2" text-anchor="middle">continuous preparation</text>
  <path class="edge" d="M296 200V206H700V200"/>
  <text x="498" y="224" class="t2" text-anchor="middle">during and after an incident</text>
</svg>
<figcaption>The six functions run at the same time, not in sequence. Govern, new in version 2.0, sets the direction for the other five. The names under each are abbreviated from its categories.</figcaption>
</figure>

The CSF is used through **Profiles**: a *current* profile of what the organization does today and a *target* profile of where it needs to be. The gap between them is the roadmap. Its **Tiers** (Partial, Risk Informed, Repeatable, Adaptive) describe how rigorous the organization's risk-management practices are. The CSF deliberately does not prescribe controls; it points to control catalogs through informative references.

### Control Catalogs

| Catalog | Size and structure | Best for |
|---------|--------------------|----------|
| **CIS Controls v8.1** | 18 controls with prioritized safeguards in three Implementation Groups (IG1 = essential cyber hygiene for every organization) | Small and mid-sized organizations deciding what to do first |
| **NIST SP 800-53 Rev. 5** | Over 1,000 controls and enhancements in 20 families, with low/moderate/high baselines | US federal systems (FISMA, FedRAMP) and highly regulated environments |
| **ISO/IEC 27002:2022** | Implementation guidance for the 93 Annex A controls | ISO 27001 programs |
| **NIST SP 800-171** | 110 requirements for protecting CUI in Rev. 2, the edition CMMC uses; Rev. 3 (2024) reorganized them into 97 | US defense and federal contractors (CMMC Level 2) |

### Risk Assessment

A program cannot protect everything equally, so it begins by deciding what matters most. For each important asset (customer data, source code, payment systems, production availability), risk assessment asks what threatens it, how exposed it is, and what the impact of compromise would be. Assets are identified from inventories and data-flow mapping; threats from threat intelligence and [threat modeling](application-and-cloud-security.html); vulnerabilities from scanning, penetration tests, and audits.

Most organizations start with **qualitative** assessment: each risk is scored for likelihood and impact on a 1–5 scale, and the product places it on a 5×5 heat map. This is fast and good for ranking, but the scores are ordinal (a "4" is not twice a "2"), multiplying them is mathematically dubious, and it cannot answer "is this control worth its cost?"

### Quantitative Risk Analysis

The classic quantitative model expresses risk as expected annual loss:

$$
\text{SLE} = \text{Asset Value} \times \text{Exposure Factor}, \qquad \text{ALE} = \text{SLE} \times \text{ARO}
$$

where the **single loss expectancy (SLE)** is the cost of one occurrence, the **exposure factor** is the fraction of the asset's value lost in one event (0 to 1), and the **annualized rate of occurrence (ARO)** is the expected number of events per year. A control is economically justified when it reduces ALE by more than it costs:

$$
\text{Control Value} = \left(\text{ALE}_{\text{before}} - \text{ALE}_{\text{after}}\right) - \text{Annual Cost of Control}
$$

**Worked example.** A customer database is valued at \$5,000,000. A ransomware event would make it unusable (exposure factor 0.8), so SLE = \$4,000,000. Such an event is estimated at once per 10 years (ARO = 0.1):

$$
\text{ALE}_{\text{before}} = 4{,}000{,}000 \times 0.1 = 400{,}000 \text{ per year}
$$

Immutable backups plus EDR are estimated to cut the rate to once per 50 years (ARO = 0.02) at an operating cost of \$120,000 per year:

$$
\text{ALE}_{\text{after}} = 4{,}000{,}000 \times 0.02 = 80{,}000, \qquad
\text{Control Value} = (400{,}000 - 80{,}000) - 120{,}000 = 200{,}000 \text{ per year}
$$

The controls return \$200,000 of net annual risk reduction, so they are justified on these estimates. The useful follow-up is how wrong the estimates can be: the controls break even when they prevent \$120,000 of expected loss, a cut in ARO of 0.03, so they pay for themselves even if they lower the rate only from 0.10 to 0.07.

Single-point estimates hide the real uncertainty. The **FAIR** model (Factor Analysis of Information Risk, standardized by The Open Group as Open FAIR) decomposes risk into *loss event frequency* and *loss magnitude*, expresses each as a range (minimum, most likely, maximum), and runs a Monte Carlo simulation to produce a **loss exceedance curve**, the probability that annual losses exceed any given amount.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 296" role="img" aria-label="Loss exceedance curves before and after a control: the probability that annual loss exceeds each amount.">
  <path class="grid" d="M70.0 20V250"/>
  <text x="70" y="268" class="t2" text-anchor="middle">100k</text>
  <path class="grid" d="M294.0 20V250"/>
  <text x="294" y="268" class="t2" text-anchor="middle">1M</text>
  <path class="grid" d="M450.6 20V250"/>
  <text x="450.569" y="268" class="t2" text-anchor="middle">5M</text>
  <path class="grid" d="M518.0 20V250"/>
  <text x="518" y="268" class="t2" text-anchor="middle">10M</text>
  <path class="grid" d="M70 25.9H630"/>
  <text x="62" y="29.9145" class="t2" text-anchor="end">10%</text>
  <path class="grid" d="M70 100.6H630"/>
  <text x="62" y="104.61" class="t2" text-anchor="end">1%</text>
  <path class="grid" d="M70 175.3H630"/>
  <text x="62" y="179.305" class="t2" text-anchor="end">0.1%</text>
  <path class="grid" d="M70 250.0H630"/>
  <text x="62" y="254" class="t2" text-anchor="end">0.01%</text>
  <path class="s2" d="M70.0 27.6L78.1 27.6L86.2 27.6L94.3 27.6L102.5 27.6L110.6 27.6L118.7 27.7L126.8 27.7L134.9 27.7L143.0 27.8L151.2 27.8L159.3 27.9L167.4 28.0L175.5 28.1L183.6 28.2L191.7 28.4L199.9 28.6L208.0 28.8L216.1 29.1L224.2 29.4L232.3 29.8L240.4 30.3L248.6 30.8L256.7 31.3L264.8 32.0L272.9 32.7L281.0 33.6L289.1 34.6L297.2 35.6L305.4 36.8L313.5 38.1L321.6 39.6L329.7 41.2L337.8 42.9L345.9 44.7L354.1 46.7L362.2 48.9L370.3 51.3L378.4 53.8L386.5 56.5L394.6 59.4L402.8 62.5L410.9 65.7L419.0 69.2L427.1 72.9L435.2 76.8L443.3 81.0L451.4 85.4L459.6 90.1L467.7 94.9L475.8 99.9L483.9 105.2L492.0 110.8L500.1 116.6L508.3 122.5L516.4 129.1L524.5 135.9L532.6 142.3L540.7 149.1L548.8 156.6L557.0 164.1L565.1 171.8L573.2 180.2L581.3 188.5L589.4 196.9L597.5 206.2L605.7 214.8L613.8 224.7L621.9 233.5L630.0 244.9"/>
  <path class="s1" d="M70.0 78.3L78.1 78.3L86.2 78.3L94.3 78.3L102.5 78.4L110.6 78.4L118.7 78.4L126.8 78.4L134.9 78.5L143.0 78.5L151.2 78.6L159.3 78.6L167.4 78.7L175.5 78.8L183.6 79.0L191.7 79.1L199.9 79.4L208.0 79.6L216.1 79.9L224.2 80.2L232.3 80.6L240.4 81.1L248.6 81.6L256.7 82.3L264.8 83.0L272.9 83.8L281.0 84.7L289.1 85.7L297.2 86.8L305.4 88.1L313.5 89.5L321.6 90.8L329.7 92.5L337.8 94.3L345.9 96.2L354.1 98.3L362.2 100.6L370.3 103.2L378.4 105.8L386.5 108.6L394.6 111.7L402.8 114.9L410.9 118.3L419.0 122.0L427.1 126.0L435.2 130.2L443.3 134.4L451.4 138.8L459.6 143.7L467.7 148.9L475.8 154.1L483.9 159.6L492.0 165.1L500.1 171.2L508.3 176.4L516.4 183.1L524.5 190.2L532.6 196.9L540.7 204.5L548.8 212.1L557.0 218.3L565.1 226.6L573.2 234.8L581.3 243.3"/>
  <circle class="f2" cx="450.6" cy="84.9" r="5"/>
  <text x="459.569" y="78.9469" class="th">1.6%</text>
  <circle class="f1" cx="450.6" cy="138.4" r="5"/>
  <text x="459.569" y="132.363" class="th">0.3%</text>
  <path class="axis" d="M70 20V250H630"/>
  <text x="100" y="53">before: one event in 10 years</text>
  <text x="100" y="103">after: one event in 50 years</text>
  <text x="350" y="288" class="t2" text-anchor="middle">annual loss, US dollars (log scale)</text>
  <text x="74" y="14" class="t2">chance of losing more than this in a year</text>
</svg>
<figcaption>Two million simulated years: Poisson event counts, lognormal cost per event with a median of 2 million dollars. Read it as a sentence: without the control there is about a 1.6% chance of losing more than 5 million in a year; with it, about 0.3%.</figcaption>
</figure>

The "before" curve comes from this model:

```python
import numpy as np

rng = np.random.default_rng(42)
years = 100_000

# Loss events per year ~ Poisson(0.1); each event's cost ~ lognormal
# with a median of $2M and a heavy right tail. Output: mean about $0.3M,
# P(loss > $5M) about 1.7% (1.6% with more simulated years), 95th percentile about $2M.
events = rng.poisson(0.1, size=years)
annual_loss = np.array([
    rng.lognormal(mean=np.log(2e6), sigma=0.9, size=n).sum() for n in events
])

print(f"Expected annual loss:       ${annual_loss.mean():,.0f}")
print(f"P(annual loss > $5M):       {np.mean(annual_loss > 5e6):.1%}")
print(f"95th percentile annual loss: ${np.percentile(annual_loss, 95):,.0f}")
```

Two things show up here that the ALE hides. In nine years out of ten the loss is zero, so \$300,000 "per year" never actually happens; and the largest losses are many times the average. A board can act on "there is about a 1.6% chance of losing more than \$5M this year, and this control cuts it to 0.3%" in a way it cannot act on "risk score 16, red".

### Risk Treatment and the Risk Register

Each assessed risk receives one of four treatments:

| Treatment | Meaning | Example |
|-----------|---------|---------|
| **Mitigate** | Reduce likelihood or impact with controls | MFA, faster patching, immutable backups |
| **Transfer** | Shift financial impact to a third party | Cyber insurance; outsourcing card handling to a PCI-compliant processor |
| **Avoid** | Stop the risky activity | Stop collecting data you do not need |
| **Accept** | Knowingly tolerate the residual risk | Documented sign-off on a low risk that is expensive to fix |

The output is a **risk register**, a living record of risks with owners, scores, treatments and review dates:

| ID | Risk | Owner | Inherent | Treatment | Residual | Review |
|----|------|-------|----------|-----------|----------|--------|
| R-014 | Ransomware encrypts production and backups | CIO | High | Mitigate: immutable backups, EDR, tiered admin | Medium | Quarterly |
| R-022 | Leaked cloud access key used for data theft | Head of Platform | High | Mitigate: short-lived credentials, secret scanning | Low | Quarterly |
| R-031 | Legacy HR system cannot enforce MFA | CHRO | Medium | Accept until replacement in Q2; compensating network restriction | Medium | Monthly |

Accepting a risk is legitimate, but only as an explicit, time-bound decision by someone with the authority to own the consequences. Transfer is limited too: cyber-insurance policies exclude many scenarios (state-backed "acts of war" exclusions are a recurring point of dispute) and increasingly require baseline controls such as MFA and EDR as a condition of cover.

## Third-Party and Supply-Chain Risk

Most organizations now depend on hundreds of SaaS providers, open-source packages, and managed services, each of which extends the attack surface; incidents at MOVEit (2023), Snowflake customer tenants (2024), and CrowdStrike's faulty update (2024) each affected thousands of downstream organizations. CSF 2.0 moved supply-chain risk management into the Govern function (GV.SC), and NIS2 and DORA make it a legal obligation.

A proportionate vendor-risk process:

1. **Tier vendors** by the data they hold and how critical they are to operations.
2. **Assess** proportionately, with a SOC 2 report or ISO certificate plus a standard questionnaire (SIG, CAIQ) for most; deeper review for critical vendors.
3. **Contract** for security obligations, breach notification windows, audit rights, and exit plans.
4. **Monitor** continuously: renewed reports, breach news, and security ratings.
5. For software, require an **SBOM** and track vulnerable components (see [Attacks & Network Defense](attacks-and-defense.html) for supply-chain attacks).

## People and Culture

Two organizations with identical tooling can differ widely in practice, depending on whether people report mistakes quickly and whether the secure path is also the easy one.

**Security awareness and phishing simulation.** Training remains a regulatory expectation (PCI DSS, HIPAA, and NIS2 all require it), but the evidence for its effect is weaker than vendors suggest: a large 2025 study of about 19,500 employees at UC San Diego Health found no significant link between recent annual training and falling for simulated phishing, and little effect from training shown after a failed test. The lure mattered far more: 1.8% clicked a message about an Outlook password and 30.8% one about vacation policy. Sturdier levers are:

- **Phishing-resistant authentication**: FIDO2 security keys and passkeys cannot be phished by a look-alike site, which removes the most damaging consequence of a click.
- **Easy, blameless reporting**: a one-click "report phish" button and fast feedback. The **report rate** and time-to-report are better metrics than the click rate, because one early report can protect the whole organization.
- **Short, just-in-time guidance** at the point of risk (e.g. external-sender and look-alike-domain banners) rather than annual lectures.
- **Never punishing** people who click simulated phish; punishment teaches people to hide real incidents.

**Make the secure path the easy path.** If the password manager, single sign-on, the approved cloud account, and the hardened CI pipeline are easier than the workarounds, security happens by default. When they are harder, people route around them ("shadow IT" and, increasingly, unsanctioned AI tools). **Security champions**, engineers in each team with extra training and a direct line to the security team, scale this without a proportional increase in security headcount.

## Measuring Success

Good security metrics are **outcome-oriented**, tied to risk, and trended over time. Counts such as attacks blocked or training sessions delivered say nothing about risk.

### Key Metrics

| Metric | What it tells you | Direction |
|--------|-------------------|-----------|
| Median time to detect | How long attackers go unnoticed | Lower |
| Median time to contain and to resolve | How fast incidents are stopped once detected | Lower |
| Critical vulnerabilities remediated within SLA (%) | Whether vulnerability management works; track known-exploited (CISA KEV) vulnerabilities separately | Higher, toward 100% |
| MFA coverage, phishing-resistant MFA coverage (%) | Identity control gaps | Higher, toward 100% |
| EDR and logging coverage of assets (%) | Blind spots | Higher, toward 100% |
| Phishing report rate and time-to-report | Human detection capability | Higher / lower |
| Open high risks past treatment date | Governance discipline | Lower |
| Total residual annualized loss (from the risk register) | Overall risk exposure | Lower over time |

The last metric ties the program back to money, but it is an estimate built on estimates: show its range and its trend, not a single figure. Definitions and pitfalls of the timing metrics are in [Incident Response](incident-response.html#mttd-and-mttr-measuring-response-performance). Board reporting should lead with a few such outcome measures and the top risks, not operational detail.

### Maturity Models

Metrics show how controls perform today; a **maturity model** describes how capable the program is and where to invest next. A common generic scale, derived from CMMI:

| Level | Characteristics |
|-------|-----------------|
| 1. Initial | Ad hoc and dependent on individual heroics; success is not repeatable |
| 2. Repeatable | Basic processes are followed but not documented or consistent across teams |
| 3. Defined | Processes are documented, standardized, and applied organization-wide |
| 4. Managed | Metrics drive decisions; performance is measured against targets |
| 5. Optimizing | Continuous improvement based on data and threat intelligence |

The goal is not Level 5 everywhere, which is rarely cost-justified, but a *deliberate* target per capability based on the risk it addresses. A startup may rationally sit at Level 2 for physical security while pushing to Level 4 for its software supply chain. Domain-specific alternatives include the NIST CSF Tiers, **CMMC** levels for defense contractors, the OWASP **SAMM** for software security, and the **C2M2** model for energy and critical infrastructure.

## See also

- [Incident Response & Forensics](incident-response.html): breach handling and regulatory notification deadlines
- [Security Operations](security-operations.html): the monitoring and detection a program governs
- [Privacy Engineering](privacy-engineering.html): implementing GDPR and CCPA requirements in systems
- [Attacks & Network Defense](attacks-and-defense.html): the threats a risk register defends against
- [Application Security](application-and-cloud-security.html): threat modeling and secure development
- [Cryptography](cryptography.html): the encryption GDPR and PCI DSS require
