---
layout: docs
title: "Cybersecurity: Privacy Engineering"
description: "How privacy obligations become architecture: collecting less, masking and tokenization, k-anonymity and differential privacy, consent, and data-subject rights."
permalink: /docs/technology/cybersecurity/privacy-engineering.html
---

Security keeps attackers out. Privacy controls what an organization does with the data it legitimately holds, so a perfectly encrypted system that is never breached can still violate privacy by collecting too much, keeping it too long, or using it for something the person never agreed to. **Privacy engineering** turns those obligations into things a system can enforce: schemas that collect less, pipelines that tokenize, queries that add calibrated noise, and consent records that gate each use.

The controls on this page attach to a data lifecycle: each stage has a technique that limits exposure.

```mermaid
flowchart LR
    A["Collect"] --> B["Store"]
    B --> C["Use / analyze"]
    C --> D["Share"]
    D --> E["Retain"]
    E --> F["Delete"]
    A -.- a["Minimization,<br/>consent, purpose binding"]
    B -.- b["Encryption,<br/>tokenization, access control"]
    C -.- c["Masking,<br/>differential privacy"]
    D -.- d["Consent check,<br/>opt-out / GPC"]
    E -.- e["Retention schedule,<br/>legal hold"]
    F -.- f["Erasure,<br/>crypto-shredding"]
```

## Privacy by Design

"Privacy by Design" (PbD), formalized by Ann Cavoukian in the 1990s and later written into GDPR Article 25 as **data protection by design and by default**, is the principle that privacy must be engineered into systems from the start rather than bolted on after launch. The seven foundational principles, in engineering terms:

| Principle | What it means in code/architecture |
|-----------|-------------------------------------|
| **Proactive, not reactive** | Threat-model privacy harms during design review, before the first row is collected |
| **Privacy as the default** | Opt-in, not opt-out; the most protective setting ships enabled |
| **Privacy embedded into design** | Minimization and access control are schema/IAM concerns, not a banner |
| **Full functionality (positive-sum)** | Look for designs that serve the feature and the subject, rather than trading one off |
| **End-to-end security** | Encrypt at rest and in transit across the full data lifecycle |
| **Visibility and transparency** | Data flows are documented, auditable, and explainable to subjects |
| **Respect for user privacy** | User-centric defaults, clear notices, easy rights exercise |

### Privacy by Default in Practice

The "by default" half of Article 25 is the one most often violated. It says the *factory setting* must be the privacy-protective one.

```python
# ANTI-PATTERN: privacy is opt-out, defaults leak data
class UserProfile:
    def __init__(self):
        self.share_with_partners = True    # on by default: non-compliant
        self.public_profile = True          # exposed unless user hunts for the toggle
        self.retain_forever = True

# PRIVACY BY DEFAULT: most protective setting ships enabled
class UserProfile:
    def __init__(self):
        self.share_with_partners = False   # requires explicit opt-in
        self.public_profile = False        # visible to the user only
        self.purpose = "account_management" # bound to a declared purpose
        self.retention_days = 365           # bounded, not "forever"
```

### The Privacy Threat Model: LINDDUN

Where security threat modeling uses STRIDE, privacy engineering uses **LINDDUN**, a mnemonic for seven privacy threat categories checked against every element of a system's data-flow diagram:

| Threat | The risk |
|--------|----------|
| **L**inking | Correlating records back to one person across sources |
| **I**dentifying | Re-identifying someone behind a "pseudonym" |
| **N**on-repudiation | A subject cannot plausibly deny an action they wanted private |
| **D**etecting | Inferring that someone is in the dataset from observable side effects |
| **D**ata disclosure | Excessive or unnecessary exposure of personal data |
| **U**nawareness | The subject cannot understand or act on their rights |
| **N**on-compliance | The system's practice diverges from its stated policy or the law |

For each data flow, store, and process, you ask "which of these can happen here?" and add a control. *Linking* and *Identifying* are behind the best-known re-identification cases, covered under [linkage attacks](#why-removing-names-is-not-enough). The LINDDUN project now also publishes a lightweight card-deck variant (LINDDUN GO) for faster workshops.

## Data Minimization and Retention

Two of the strongest, cheapest privacy controls are simply **collecting less** and **keeping it for less time**. Data you never collected cannot be breached, subpoenaed, sold, or misused.

### Minimization: Collect Only What the Purpose Requires

GDPR Article 5(1)(c) requires personal data to be "adequate, relevant and limited to what is necessary." The engineering test is the **purpose binding** question: for each field, *which declared purpose makes this column necessary?* If none, drop it.

```python
# The minimization checklist, encoded as a schema gate
REQUIRED_FOR = {
    "email":        {"account_login", "transactional_email"},
    "shipping_addr":{"order_fulfillment"},
    "date_of_birth":{"age_verification"},          # store age band, not raw DOB, if possible
    # "phone":      collected "just in case" -> NO declared purpose -> reject
}

def validate_collection(field, active_purposes):
    needed_by = REQUIRED_FOR.get(field, set())
    if not (needed_by & active_purposes):
        raise PrivacyViolation(
            f"Field '{field}' has no purpose justifying collection"
        )
```

Common minimization moves:

- **Derive, don't store.** Keep an `age_band` ("25-34"), not a raw date of birth; a `country`, not a precise GPS fix.
- **Truncate at the edge.** Drop the last octet of an IP, round timestamps to the hour.
- **Reference, don't copy.** Hold a tokenized handle to data in a system of record rather than replicating PII into every microservice.

### Retention: Keep It Only as Long as the Purpose Lasts

"Storage limitation" (Article 5(1)(e)) requires data to be kept "no longer than is necessary." Implement it as a **retention schedule**, a per-category TTL with automated, logged deletion:

```python
from datetime import timedelta

# Retention schedule: category -> max age, enforced by a scheduled job
RETENTION = {
    "session_logs":      timedelta(days=30),
    "order_history":     timedelta(days=365 * 7),   # tax/accounting obligation
    "marketing_profile": timedelta(days=180),
    "support_tickets":   timedelta(days=365 * 2),
}

def enforce_retention(now):
    for category, max_age in RETENTION.items():
        cutoff = now - max_age
        deleted = db.execute(                       # table name comes from the dict above
            f"DELETE FROM {category} WHERE created_at < %s", (cutoff,)).rowcount
        audit_log.record("retention_deletion", category=category,
                         rows=deleted, cutoff=cutoff)  # prove compliance later
```

Note the tension with **legal hold** and statutory retention: tax records, KYC/AML data, and litigation holds *override* a delete request. A correct retention engine knows the difference between "the user asked us to forget them" and "the law requires us to keep this for seven years."

> **Crypto-shredding.** When physical deletion is impractical (immutable backups, append-only logs), encrypt each subject's data under a per-subject key and *destroy the key* to leave the ciphertext unreadable. It is the usual way to honor erasure against backups. It works only if the keys are never written to those same backups, and the ciphertext must use an algorithm expected to outlast the retention period.

## PII Discovery, Masking, and Tokenization

You cannot protect data you cannot find. Mature programs run continuous **PII discovery** (data classification) across databases, object storage, logs, and data lakes, then apply masking or tokenization to reduce exposure.

### Discovery and Classification

Classification scanners combine pattern matching (regex for emails, SSNs, card numbers with Luhn validation), dictionary/NER models for names and addresses, and column-statistics heuristics. Cloud-native tools (AWS Macie, Google Cloud DLP, Microsoft Purview) tag findings with a sensitivity level that downstream access policies key off.

```python
import re

# Validators are stronger than naked regex: a Luhn check rejects most false positives
def looks_like_card(s):
    digits = [int(c) for c in s if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    # Luhn checksum
    total, parity = 0, len(digits) % 2
    for i, d in enumerate(digits):
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0

PII_PATTERNS = {
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "ssn":   re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "ipv4":  re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
}
```

### Why removing names is not enough

Deleting the name column does not make a table anonymous. In the 1990s Latanya Sweeney identified the medical records of the governor of Massachusetts in a "de-identified" state employee dataset by matching postcode, birth date and sex against the voter roll. The same kind of join, on a handful of film ratings and dates, identified subscribers in the Netflix Prize data in 2008.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 244" role="img" aria-label="Two tables joined on postcode, birth date and sex, which re-identifies one patient; generalizing the fields makes each combination shared by several people.">
  <text x="10" y="18" class="th">Released medical records, names removed</text>
  <text x="400" y="18" class="th">Public voter roll</text>
  <rect class="box" x="4" y="28" width="326" height="26" rx="0"/>
  <rect class="box" x="394" y="28" width="322" height="26" rx="0"/>
  <rect class="hot" x="4" y="54" width="326" height="32" rx="0"/>
  <rect class="hot" x="394" y="54" width="322" height="32" rx="0"/>
  <text x="14" y="46" class="t2">ZIP</text>
  <text x="74" y="46" class="t2">Birth date</text>
  <text x="174" y="46" class="t2">Sex</text>
  <text x="214" y="46" class="t2">Diagnosis</text>
  <text x="404" y="46" class="t2">Name</text>
  <text x="484" y="46" class="t2">ZIP</text>
  <text x="544" y="46" class="t2">Birth date</text>
  <text x="644" y="46" class="t2">Sex</text>
  <text x="14" y="75" class="tm">02138</text>
  <text x="74" y="75" class="tm">1948-05-17</text>
  <text x="174" y="75" class="tm">F</text>
  <text x="214" y="75" class="th">hypertension</text>
  <text x="404" y="75" class="th">J. Doe</text>
  <text x="484" y="75" class="tm">02138</text>
  <text x="544" y="75" class="tm">1948-05-17</text>
  <text x="644" y="75" class="tm">F</text>
  <path class="grid" d="M4 118H330"/>
  <path class="grid" d="M394 118H716"/>
  <text x="14" y="107" class="tm">02139</text>
  <text x="74" y="107" class="tm">1962-03-09</text>
  <text x="174" y="107" class="tm">M</text>
  <text x="214" y="107">asthma</text>
  <text x="404" y="107">A. Smith</text>
  <text x="484" y="107" class="tm">02141</text>
  <text x="544" y="107" class="tm">1962-03-09</text>
  <text x="644" y="107" class="tm">M</text>
  <path class="grid" d="M4 150H330"/>
  <path class="grid" d="M394 150H716"/>
  <text x="14" y="139" class="tm">02138</text>
  <text x="74" y="139" class="tm">1971-11-20</text>
  <text x="174" y="139" class="tm">F</text>
  <text x="214" y="139">fracture</text>
  <text x="404" y="139">R. Lee</text>
  <text x="484" y="139" class="tm">02140</text>
  <text x="544" y="139" class="tm">1980-01-15</text>
  <text x="644" y="139" class="tm">F</text>
  <path class="sa" d="M330 70H394"/>
  <text x="362" y="62" class="t2" text-anchor="middle">join</text>
  <text x="10" y="186" class="th">After generalizing to 3-digit ZIP and birth decade:</text>
  <rect class="w3" x="4" y="198" width="326" height="30" rx="0"/>
  <text x="14" y="218" class="tm">021**   194*   F</text>
  <text x="170" y="218">shared by k = 5 people</text>
  <text x="400" y="212">No unique match, so the join fails. But if all</text>
  <text x="400" y="231">five have the same diagnosis it still leaks.</text>
</svg>
<figcaption>Illustrative data. Neither table is sensitive on its own terms: one has no names, the other no diagnoses. Postcode, birth date and sex are <em>quasi-identifiers</em>, and together they are close to unique.</figcaption>
</figure>

**k-anonymity** is the direct countermeasure: generalize or suppress quasi-identifiers until every combination is shared by at least $k$ records. Its limits are worth knowing before relying on it:

- **Homogeneity.** If all $k$ people share the sensitive value, the attacker learns it without singling anyone out. **l-diversity** and **t-closeness** add conditions on the sensitive column.
- **Dimensionality.** With dozens of attributes nearly everyone is unique, and the generalization needed destroys the data. Location traces and purchase histories cannot usefully be k-anonymized.
- **Composition.** Two releases that are each k-anonymous can be intersected to identify people.

The definition describes the output table and has to guess what the attacker already knows. [Differential privacy](#differential-privacy-in-practice) makes a promise about the process instead, which holds whatever they know. Under GDPR this is the line between *pseudonymized* data, which is still personal data for whoever can re-identify it, and *anonymous* data, which is out of scope.

### Masking vs. Tokenization vs. Encryption

These three solve different problems:

| Technique | Reversible? | Format-preserving? | Typical use |
|-----------|-------------|--------------------|-------------|
| **Masking / redaction** | No (static) | Often | Non-prod test data, UI display (`****1234`), logs |
| **Tokenization** | Yes, via a token vault | Yes | Payment cards (PCI scope reduction), SSNs, analytics joins |
| **Encryption** | Yes, with the key | No (ciphertext) | Data at rest/in transit, anywhere you need the value back |

**Masking** irreversibly replaces a value, optionally preserving format. **Static masking** produces a sanitized copy (e.g., a scrubbed staging database); **dynamic masking** rewrites query results at read time based on the caller's role.

```python
def mask_pan(card_number):
    # PCI-style display masking: first 6 + last 4 visible, rest hidden
    n = len(card_number)
    return card_number[:6] + "*" * (n - 10) + card_number[-4:]

def mask_email(addr):
    user, _, domain = addr.partition("@")
    head = user[0] if user else ""
    return f"{head}***@{domain}"
```

**Tokenization** swaps a sensitive value for a non-sensitive surrogate (the *token*) and stores the mapping in a hardened **token vault**. The token has *no mathematical relationship* to the original, so there is no key to steal and nothing to brute-force without access to the vault. For card data, this lets systems that hold only tokens, cannot detokenize, and are segmented from the vault fall **outside PCI DSS scope**. A plain hash does not have this property: a 16-digit card number with a known prefix and check digit has few enough possibilities to try them all.

```python
import secrets

class TokenVault:
    """Maps sensitive values to random surrogates. The vault is the only
    PCI-in-scope component; everything downstream stores tokens only."""
    def __init__(self):
        self._to_token = {}   # value -> token (deterministic for join stability)
        self._to_value = {}   # token -> value

    def tokenize(self, value):
        if value in self._to_token:          # deterministic: same value -> same token
            return self._to_token[value]      # so analytics joins still work
        token = "tok_" + secrets.token_urlsafe(16)
        self._to_token[value] = token
        self._to_value[token] = value
        return token

    def detokenize(self, token):
        # Access-controlled, audited, and rate-limited in a real vault
        return self._to_value[token]

# Application & analytics see only "tok_..."; raw PANs never leave the vault.
```

**Format-preserving encryption (FPE)** is a middle ground: ciphertext that keeps the original format (a 16-digit "card number" maps to another 16-digit string), useful when a legacy schema demands a specific shape but you still need reversibility under a key. NIST specifies FPE in SP 800-38G. Use **FF1** over a large domain. The other original mode, FF3, was attacked by Durak and Vaudenay in 2017, and Beyne later found a weakness in the tweak schedule that also affects its repair, FF3-1. NIST's second draft of SP 800-38G Rev. 1 (February 2025) drops FF3 altogether and raises the minimum domain size for FF1. Where the fixed format is the only reason for FPE, tokenization avoids the question.

## Differential Privacy in Practice

Masking and tokenization protect *records*. They do nothing against **inference attacks**, where someone learns about an individual from aggregate statistics. Ask for the total salary of all employees, then the total excluding Alice, and subtraction gives Alice's salary, though both answers were "only aggregates". **Differential privacy (DP)** is the rigorous defense: add enough random noise that the two answers cannot be told apart reliably.

### The Definition

A randomized mechanism $M$ is **ε-differentially private** if, for any two datasets $D$ and $D'$ that differ in a single individual's record, and for every set $S$ of possible outputs:

$$
\Pr[M(D) \in S] \le e^{\varepsilon} \cdot \Pr[M(D') \in S]
$$

Whether or not *your* record is present, the distribution of outputs barely changes, so the output cannot reveal much about you in particular. It can still reveal facts about the population that apply to you; DP does not hide that smoking causes cancer.

What does a value of ε mean? Suppose an attacker thinks it is 50:50 whether you are in the data. After seeing the output, their belief can rise to at most $e^{\varepsilon}/(1+e^{\varepsilon})$:

| ε | Factor on the odds, $e^{\varepsilon}$ | Belief can rise from 50% to at most |
|---|---|---|
| 0.1 | 1.11 | 52.5% |
| 0.5 | 1.65 | 62.2% |
| 1 | 2.72 | 73.1% |
| 3 | 20.1 | 95.3% |
| 10 | 22,026 | 99.995% |

These are worst cases, but an ε of 10 in one release promises almost nothing on paper.

**Composition.** Privacy loss adds up. Answering $k$ queries at ε each costs up to $k\varepsilon$ in total, because independent noise averages out: the mean of $k$ answers has $\sqrt{k}$ times less error than one. A curator therefore fixes a total **privacy budget** and stops answering when it is spent.

The relaxed (ε, δ)-DP allows a small failure probability δ (kept far below $1/n$ for a dataset of $n$ people):

$$
\Pr[M(D) \in S] \le e^{\varepsilon} \cdot \Pr[M(D') \in S] + \delta
$$

The **Gaussian mechanism** (normally distributed noise) satisfies this version. With it, total ε grows roughly as $\sqrt{k}$ rather than $k$ for many small queries, and tighter accounting (Rényi DP, zero-concentrated DP) is what makes training models with DP-SGD practical. For choosing and defending ε in a real deployment, NIST published **SP 800-226, *Guidelines for Evaluating Differential Privacy Guarantees*** (2025), which catalogs the hazards that quietly void the guarantee: an unclear definition of "one individual's data", floating-point leaks, unbounded sensitivity.

### The Laplace Mechanism

For a numeric query $f$, DP is achieved by adding noise calibrated to the query's **sensitivity**, the most the answer can change when one person's record changes:

$$
\Delta f = \max_{D, D'} \lvert f(D) - f(D') \rvert
$$

Add Laplace noise with scale $b = \Delta f / \varepsilon$:

$$
M(D) = f(D) + \mathrm{Laplace}\!\left(0, \frac{\Delta f}{\varepsilon}\right)
$$

A count has $\Delta f = 1$, so at ε = 0.5 the noise has scale 2 and is within ±6 about 95% of the time ($\Pr[\vert \text{noise} \vert > t] = e^{-t/b}$). That is negligible on a count of 10,000 and ruinous on a count of 5. The noise does not depend on the size of the dataset, which is why DP suits large populations and struggles with small subgroups.

{% include lab.html id="differential-privacy" title="Spending a privacy budget" caption="An attacker who already knows everyone else asks for the same count repeatedly. Left: the two possible worlds overlap, so one answer says little. Right: belief accumulates, but never leaves the shaded region. Raise ε per query, then lower the budget and watch the curator refuse." %}

```python
import numpy as np

def dp_count(true_count, epsilon, rng):
    # Adding or removing one person changes a count by at most 1.
    return true_count + rng.laplace(0.0, 1.0 / epsilon)

def dp_mean(values, lower, upper, epsilon, rng):
    # Clamp to a range chosen WITHOUT looking at the data, and center it, so that
    # adding or removing one person moves the sum by at most half the range.
    mid, half = (lower + upper) / 2, (upper - lower) / 2
    centered = np.clip(values, lower, upper) - mid
    # Two queries, so split the budget between them.
    noisy_sum   = centered.sum() + rng.laplace(0.0, half / (epsilon / 2))
    noisy_count = len(centered)  + rng.laplace(0.0, 1.0 / (epsilon / 2))
    return float(np.clip(mid + noisy_sum / max(noisy_count, 1.0), lower, upper))

rng = np.random.default_rng()
salaries = rng.lognormal(np.log(60_000), 0.4, size=1_000)
print(dp_mean(salaries, 0, 200_000, epsilon=1.0, rng=rng))   # typically within a few hundred
```

This shows the mathematics. For real releases use a vetted library such as OpenDP or Google's differential-privacy library: sampling Laplace noise in ordinary floating point leaves gaps in the possible outputs that can reveal the true value.

### Local vs. Central DP, and Real Deployments

- **Central DP** trusts a curator to hold raw data and add noise to released aggregates (smaller noise). The **US Census Bureau** used it for the 2020 redistricting data, with a total ε of 19.61, far above what textbooks recommend and an illustration of how hard the utility trade-off is.
- **Local DP** has each *user* randomize their own value before it ever leaves the device (larger noise, but no trusted curator). For a count over $n$ people the error grows as $\sqrt{n}$ instead of staying constant. Apple's keyboard and emoji telemetry uses local DP, and Google's **RAPPOR** in Chrome pioneered the approach for browser statistics.

> **What DP does not do.** It protects against inference from outputs. It does not protect the raw data the curator holds, so it adds to access control, encryption and minimization rather than replacing them. Choosing ε is a policy decision and should be published along with the statistics.
{: .warning }

## Consent Management

Several legal bases permit processing (contract, legal obligation, legitimate interest), but **consent** is the one that requires the most engineering. Under GDPR, valid consent must be **freely given, specific, informed, and unambiguous**, captured by a clear affirmative action. Pre-ticked boxes and "by using this site you agree" banners are invalid. Consent is often the wrong basis: if the service cannot run without the processing, contract is the honest one, and consent that cannot be refused is not freely given.

A **Consent Management Platform (CMP)** must do four things well:

1. **Capture** granular, per-purpose consent with a clear affirmative action.
2. **Store** an immutable, timestamped record (proof of consent is the controller's burden).
3. **Enforce** it: every downstream process checks consent before acting.
4. **Honor withdrawal**: withdrawing must be as easy as granting, and it propagates.

```python
from dataclasses import dataclass, field
from datetime import datetime, timezone

@dataclass(frozen=True)            # immutable: an audit record, never edited
class ConsentRecord:
    subject_id: str
    purpose: str                   # "analytics", "marketing_email", ...
    granted: bool
    timestamp: datetime
    policy_version: str            # which notice the subject actually saw
    method: str = "explicit_optin"

class ConsentLedger:
    def __init__(self):
        self._events = []          # append-only history

    def record(self, subject_id, purpose, granted, policy_version):
        self._events.append(ConsentRecord(
            subject_id, purpose, granted,
            datetime.now(timezone.utc), policy_version))

    def has_consent(self, subject_id, purpose):
        # Latest event wins; default-deny if no affirmative grant exists
        relevant = [e for e in self._events
                    if e.subject_id == subject_id and e.purpose == purpose]
        return bool(relevant) and relevant[-1].granted

# Enforcement: the gate every processing path must pass through
def send_marketing_email(subject_id, ledger):
    if not ledger.has_consent(subject_id, "marketing_email"):
        raise PrivacyViolation("No valid consent for marketing_email")
    ...
```

The CCPA/CPRA model inverts the default: most processing is permitted, but consumers have a **right to opt out** of the "sale" or "sharing" of personal information, surfaced through a "Do Not Sell or Share My Personal Information" link and honored automatically via the **Global Privacy Control (GPC)** browser signal. As of 2026 about a dozen states require businesses to honor GPC or an equivalent signal, among them California, Colorado, Connecticut, Delaware, Minnesota, Montana, Nebraska, New Hampshire, New Jersey, Oregon and Texas. California enforces it. Opt-out failures cost Sephora \$1.2M (2022), Healthline \$1.55M (2025) and Disney \$2.75M (February 2026). The largest CCPA settlement so far, \$12.75M with General Motors (announced May 2026, subject to court approval), was the state's first over **data minimization**: driving data collected for a car service was sold to data brokers. California's **AB 566** requires browsers to offer a built-in opt-out signal from **January 1, 2027**, which will turn GPC from an extension that few install into an ordinary setting.

A CMP should handle both the GDPR opt-in world and the CCPA opt-out world from one consent ledger.

## The Practical Side of GDPR and CCPA

Beyond consent, both regimes grant data subjects/consumers a set of **rights** that the system must be able to service within a deadline: one month under GDPR (extendable by two for complex requests), 45 days under the CCPA (extendable once by 45). The hard part is the engineering to find, export, and delete a single person's data spread across dozens of services and backups.

### Data Subject Rights, as Engineering Requirements

| Right (GDPR / CCPA term) | What the system must be able to do |
|--------------------------|-------------------------------------|
| **Access / Right to Know** | Assemble *all* data about a subject across every store into a portable export |
| **Erasure / Deletion** ("right to be forgotten") | Delete or crypto-shred across primaries, replicas, caches, logs, and backups |
| **Rectification** | Correct inaccurate data and propagate the fix downstream |
| **Portability** | Export in a structured, machine-readable, interoperable format |
| **Restriction / Opt-out** | Suppress processing for specific purposes without deleting |
| **Object / Do Not Sell** | Stop "sale"/"sharing"; honor the GPC signal |

The deletion right exposes the **distributed-deletion problem**: a `subject_id` may appear in the orders DB, the analytics warehouse, the email provider, the CDN logs, and last night's backup. A **Data Subject Access Request (DSAR)** orchestrator fans the request out to every registered system and tracks completion.

```python
# DSAR orchestrator: fan out to every system that might hold the subject's data
SYSTEMS = ["users_db", "orders_db", "analytics_dw", "email_provider", "cdn_logs"]

def handle_erasure_request(subject_id, deadline_days=30):
    job = DsarJob(subject_id, kind="erasure", deadline_days=deadline_days)
    for system in SYSTEMS:
        # Each connector knows how to find + delete (or crypto-shred) the subject
        result = connectors[system].erase(subject_id)
        job.record(system, result)
    # Backups: defer to crypto-shred or schedule deletion on next backup rotation
    job.note("backups", "key destroyed; ciphertext unrecoverable")
    audit_log.record("erasure_completed", subject=subject_id, systems=SYSTEMS)
    return job
```

### Breach Notification and DPIAs

Two operational obligations bridge privacy and the [incident response](incident-response.html#the-incident-response-lifecycle) process:

- **Breach notification.** GDPR Article 33 requires notifying the supervisory authority within **72 hours** of becoming aware of a personal-data breach; affected individuals must be told without undue delay if there is high risk to them. All the clocks, side by side, are under [notification deadlines](incident-response.html#regulatory-notification-deadlines).
- **Data Protection Impact Assessment (DPIA).** Required (Article 35) before high-risk processing: large-scale profiling, sensitive categories, systematic monitoring. The DPIA documents the data flows, the LINDDUN-style risks, and the mitigations, and is the artifact regulators ask for first.

### GDPR vs. CCPA/CPRA at a Glance

| Dimension | GDPR (EU) | CCPA / CPRA (California) |
|-----------|-----------|--------------------------|
| **Scope** | Organizations established in the EU, plus those elsewhere that offer goods or services to people in the EU or monitor their behavior there | For-profit businesses serving Californians that exceed \$26.6M revenue (\$28.5M from 2027) or a data-volume threshold |
| **Default** | Processing needs a lawful basis; consent is one of six | Processing allowed; consumer may opt out of sale and sharing |
| **Key control** | Lawful basis and purpose, per activity | "Do Not Sell or Share" link and GPC |
| **Erasure** | Right to erasure, with exceptions | Right to delete, with exceptions |
| **Breach window** | 72 hours to the authority | 30 calendar days to residents (state breach law, since January 2026) |
| **Penalty ceiling** | Up to €20M or 4% of global turnover, whichever is higher | \$2,663 per violation, \$7,988 if intentional or involving under-16s; \$2,849 and \$8,547 from January 1, 2027 |

"Per violation" is what gives the California figures weight, since each affected consumer can count.

California's regulations on automated decisions, risk assessment and audits took effect on **January 1, 2026** and phase in:

| Obligation | Deadline |
|---|---|
| Notice, access and opt-out for automated decision-making technology (ADMT) used in significant decisions | January 1, 2027 |
| Risk assessments for high-risk processing already under way before 2026 | December 31, 2027; attestation and summary filed by April 1, 2028 |
| Annual independent cybersecurity audit | First report April 1, 2028 (revenue above \$100M), 2029 (\$50M to \$100M), 2030 (below \$50M) |

Building for the stricter regime first (a documented purpose for every field, minimal collection, consent where it is the basis) covers most of the looser one. The exceptions are specific mechanisms, such as the opt-out link and GPC handling, that GDPR has no equivalent for.

## See also

- [Foundations & Research](operations-and-response.html): secure multi-party computation and other research on computing with private data
- [Cryptography](cryptography.html): the encryption, hashing, and key management underpinning crypto-shredding and tokenization
- [Cloud & Container Security](cloud-and-container-security.html): the identity and access controls that enforce purpose binding
- [Attacks & Network Defense](attacks-and-defense.html): how the breaches that trigger notification obligations actually happen
- [Database Design](../database-design/): schema design, where minimization and retention are ultimately enforced
- [AWS](../aws/security.html): cloud DLP, classification, and key-management services for privacy controls
