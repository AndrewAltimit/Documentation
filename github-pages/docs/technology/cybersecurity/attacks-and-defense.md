---
layout: docs
title: "Cybersecurity: Attacks & Network Defense"
description: "How intrusions unfold and what stops them: firewalls, zero trust, phishing, supply-chain attacks, ransomware, side channels, and attacks on machine learning and hardware."
permalink: /docs/technology/cybersecurity/attacks-and-defense.html
---

Defending a network means building layered controls and knowing how attackers get past each one. This page starts with network defenses and zero trust, follows a typical intrusion from entry to impact, and then takes the attack classes that dominate current incidents: social engineering, supply-chain compromise and ransomware. It ends with attacks that go beneath software: side channels, machine learning and hardware. The [section overview](./) shows how these layers fit together.

## Network defenses

### Firewalls

A firewall enforces rules about which traffic may cross a boundary. Each generation was a response to attacks the previous one could not see:

<figure class="fig fig--wide">
<svg viewBox="0 0 744 240" role="img" aria-label="Matrix showing which parts of an HTTPS request five kinds of firewall can read">
  <text class="t2" x="238" y="18" text-anchor="middle">IP address</text>
  <text class="t2" x="238" y="34" text-anchor="middle"></text>
  <text class="t2" x="328" y="18" text-anchor="middle">ports, flags</text>
  <text class="t2" x="328" y="34" text-anchor="middle"></text>
  <text class="t2" x="418" y="18" text-anchor="middle">connection</text>
  <text class="t2" x="418" y="34" text-anchor="middle">state</text>
  <text class="t2" x="508" y="18" text-anchor="middle">server name</text>
  <text class="t2" x="508" y="34" text-anchor="middle">(TLS SNI)</text>
  <text class="t2" x="598" y="18" text-anchor="middle">URL, headers</text>
  <text class="t2" x="598" y="34" text-anchor="middle">(HTTP)</text>
  <text class="t2" x="688" y="18" text-anchor="middle">body</text>
  <text class="t2" x="688" y="34" text-anchor="middle">(HTTP)</text>
  <text x="188" y="64" text-anchor="end">Packet filter</text>
  <rect class="w1" x="196" y="44" width="84" height="30" rx="3"/>
  <text class="t2" x="238" y="64" text-anchor="middle">sees</text>
  <rect class="w1" x="286" y="44" width="84" height="30" rx="3"/>
  <text class="t2" x="328" y="64" text-anchor="middle">sees</text>
  <rect class="box dash" x="376" y="44" width="84" height="30" rx="3"/>
  <rect class="box dash" x="466" y="44" width="84" height="30" rx="3"/>
  <rect class="box dash" x="556" y="44" width="84" height="30" rx="3"/>
  <rect class="box dash" x="646" y="44" width="84" height="30" rx="3"/>
  <text x="188" y="102" text-anchor="end">Stateful firewall</text>
  <rect class="w1" x="196" y="82" width="84" height="30" rx="3"/>
  <text class="t2" x="238" y="102" text-anchor="middle">sees</text>
  <rect class="w1" x="286" y="82" width="84" height="30" rx="3"/>
  <text class="t2" x="328" y="102" text-anchor="middle">sees</text>
  <rect class="w1" x="376" y="82" width="84" height="30" rx="3"/>
  <text class="t2" x="418" y="102" text-anchor="middle">sees</text>
  <rect class="box dash" x="466" y="82" width="84" height="30" rx="3"/>
  <rect class="box dash" x="556" y="82" width="84" height="30" rx="3"/>
  <rect class="box dash" x="646" y="82" width="84" height="30" rx="3"/>
  <text x="188" y="140" text-anchor="end">Next-generation firewall</text>
  <rect class="w1" x="196" y="120" width="84" height="30" rx="3"/>
  <text class="t2" x="238" y="140" text-anchor="middle">sees</text>
  <rect class="w1" x="286" y="120" width="84" height="30" rx="3"/>
  <text class="t2" x="328" y="140" text-anchor="middle">sees</text>
  <rect class="w1" x="376" y="120" width="84" height="30" rx="3"/>
  <text class="t2" x="418" y="140" text-anchor="middle">sees</text>
  <rect class="w4" x="466" y="120" width="84" height="30" rx="3"/>
  <text class="t2" x="508" y="140" text-anchor="middle">if no ECH</text>
  <rect class="box dash" x="556" y="120" width="84" height="30" rx="3"/>
  <rect class="box dash" x="646" y="120" width="84" height="30" rx="3"/>
  <text x="188" y="178" text-anchor="end">NGFW + TLS inspection</text>
  <rect class="w1" x="196" y="158" width="84" height="30" rx="3"/>
  <text class="t2" x="238" y="178" text-anchor="middle">sees</text>
  <rect class="w1" x="286" y="158" width="84" height="30" rx="3"/>
  <text class="t2" x="328" y="178" text-anchor="middle">sees</text>
  <rect class="w1" x="376" y="158" width="84" height="30" rx="3"/>
  <text class="t2" x="418" y="178" text-anchor="middle">sees</text>
  <rect class="w1" x="466" y="158" width="84" height="30" rx="3"/>
  <text class="t2" x="508" y="178" text-anchor="middle">sees</text>
  <rect class="w1" x="556" y="158" width="84" height="30" rx="3"/>
  <text class="t2" x="598" y="178" text-anchor="middle">sees</text>
  <rect class="w1" x="646" y="158" width="84" height="30" rx="3"/>
  <text class="t2" x="688" y="178" text-anchor="middle">sees</text>
  <text x="188" y="216" text-anchor="end">WAF (behind TLS end point)</text>
  <rect class="w1" x="196" y="196" width="84" height="30" rx="3"/>
  <text class="t2" x="238" y="216" text-anchor="middle">via proxy</text>
  <rect class="box dash" x="286" y="196" width="84" height="30" rx="3"/>
  <rect class="box dash" x="376" y="196" width="84" height="30" rx="3"/>
  <rect class="w1" x="466" y="196" width="84" height="30" rx="3"/>
  <text class="t2" x="508" y="216" text-anchor="middle">sees</text>
  <rect class="w1" x="556" y="196" width="84" height="30" rx="3"/>
  <text class="t2" x="598" y="216" text-anchor="middle">sees</text>
  <rect class="w1" x="646" y="196" width="84" height="30" rx="3"/>
  <text class="t2" x="688" y="216" text-anchor="middle">sees</text>
</svg>
<figcaption>What each device can read of one HTTPS request. Blank cells are blind spots: a rule cannot match what the device cannot see. Encrypted Client Hello removes the server name from the third row.</figcaption>
</figure>

| Generation | Decides on | Stops | Misses |
|------------|-----------|-------|--------|
| Packet filter | Individual packet headers (IP, port, protocol) | Traffic to unexposed ports | Anything riding an allowed port; spoofed replies |
| Stateful | Connection state (new, established, related) | Unsolicited inbound packets pretending to be replies | Malicious content inside legitimate sessions |
| Next-generation (NGFW) | Application identity, user identity, payload signatures | Known exploits and disallowed applications on standard ports | Encrypted payloads unless TLS inspection is enabled; novel attacks |
| Web application firewall (WAF) | HTTP semantics: parameters, headers, bodies | Common injection and scanner patterns | Logic flaws and access-control bugs (see [Application Security](application-and-cloud-security.html)) |
| Cloud security groups / microsegmentation | Workload identity or tags, per instance or pod | Lateral movement between workloads | Abuse of permitted flows |

A minimal host firewall with Linux **nftables** (the successor to iptables) shows the essentials of a stateful default-deny policy, including two rules that naive examples forget: accepting established replies and loopback traffic.

```bash
# /etc/nftables.conf
table inet filter {
  chain input {
    type filter hook input priority 0; policy drop;
    ct state established,related accept   # replies to connections we opened
    ct state invalid drop
    iif "lo" accept                        # local services talking to each other
    meta l4proto { icmp, ipv6-icmp } accept  # needed for PMTU discovery and IPv6
    tcp dport { 80, 443 } accept
    ip saddr 10.20.0.0/24 tcp dport 22 accept  # SSH from the admin network only
  }
}
```

TLS inspection (decrypting, inspecting, and re-encrypting traffic at a proxy) restores visibility into encrypted flows but concentrates risk: the inspection device holds a trusted CA key, breaks certificate pinning, and must itself be patched and hardened. Many organizations now inspect selectively and rely more on endpoint telemetry.

### Segmentation

A perimeter firewall decides who gets in. Segmentation decides what an intruder can reach afterwards, and most of the damage in a serious incident happens afterwards.

<figure class="fig fig--wide">
<svg viewBox="0 0 724 266" role="img" aria-label="The same seven hosts on a flat network, where one compromised laptop can reach everything, and on a segmented network, where it can reach one application">
  <defs><marker id="seg-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="163" y="18" text-anchor="middle">Flat network</text>
  <path class="s2" d="M92 130L112 60"/>
  <path class="s2" d="M92 130L112 130"/>
  <path class="s2" d="M92 130L112 200"/>
  <path class="s2" d="M92 130L108 95H208L224 60"/>
  <path class="s2" d="M92 130L108 165H208L224 138"/>
  <path class="s2" d="M92 130L108 165H208L224 200"/>
  <rect class="w2" x="4" y="110" width="88" height="40" rx="5"/>
  <text class="t2" x="48" y="135" text-anchor="middle">Laptop</text>
  <rect class="w2" x="114" y="40" width="88" height="40" rx="5"/>
  <text class="t2" x="158" y="65" text-anchor="middle">HR app</text>
  <rect class="w2" x="114" y="110" width="88" height="40" rx="5"/>
  <text class="t2" x="158" y="135" text-anchor="middle">File server</text>
  <rect class="w2" x="114" y="180" width="88" height="40" rx="5"/>
  <text class="t2" x="158" y="205" text-anchor="middle">CI runner</text>
  <rect class="w2" x="226" y="40" width="88" height="40" rx="5"/>
  <text class="t2" x="270" y="65" text-anchor="middle">Database</text>
  <rect class="w2" x="226" y="110" width="88" height="40" rx="5"/>
  <text class="t2" x="270" y="127" text-anchor="middle">Domain</text>
  <text class="t2" x="270" y="143" text-anchor="middle">controller</text>
  <rect class="w2" x="226" y="180" width="88" height="40" rx="5"/>
  <text class="t2" x="270" y="205" text-anchor="middle">Backups</text>
  <text class="th" x="553" y="18" text-anchor="middle">Segmented, with an identity-aware proxy</text>
  <rect class="box dash" x="496" y="32" width="104" height="56" rx="8"/>
  <rect class="box dash" x="496" y="102" width="104" height="56" rx="8"/>
  <rect class="box dash" x="496" y="172" width="104" height="56" rx="8"/>
  <rect class="box dash" x="608" y="32" width="104" height="56" rx="8"/>
  <rect class="box dash" x="608" y="102" width="104" height="56" rx="8"/>
  <rect class="box dash" x="608" y="172" width="104" height="56" rx="8"/>
  <path class="s2" d="M472 118L502 72"/>
  <path class="edge" d="M592 60H612" marker-end="url(#seg-a)"/>
  <rect class="w2" x="384" y="110" width="88" height="40" rx="5"/>
  <text class="t2" x="428" y="135" text-anchor="middle">Laptop</text>
  <rect class="w2" x="504" y="40" width="88" height="40" rx="5"/>
  <text class="t2" x="548" y="65" text-anchor="middle">HR app</text>
  <rect class="w3" x="504" y="110" width="88" height="40" rx="5"/>
  <text class="t2" x="548" y="135" text-anchor="middle">File server</text>
  <rect class="w3" x="504" y="180" width="88" height="40" rx="5"/>
  <text class="t2" x="548" y="205" text-anchor="middle">CI runner</text>
  <rect class="w3" x="616" y="40" width="88" height="40" rx="5"/>
  <text class="t2" x="660" y="65" text-anchor="middle">Database</text>
  <rect class="w3" x="616" y="110" width="88" height="40" rx="5"/>
  <text class="t2" x="660" y="127" text-anchor="middle">Domain</text>
  <text class="t2" x="660" y="143" text-anchor="middle">controller</text>
  <rect class="w3" x="616" y="180" width="88" height="40" rx="5"/>
  <text class="t2" x="660" y="205" text-anchor="middle">Backups</text>
  <text class="t2" x="163" y="256" text-anchor="middle">reach from one infected laptop: 6 of 6</text>
  <text class="t2" x="553" y="256" text-anchor="middle">reach: 1 of 6, through a logged, authenticated path</text>
</svg>
<figcaption>Orange marks what a compromised laptop can open a connection to. Segmentation does not prevent the first infection. It turns the attacker's next step from a scan into another exploit, and the denied attempts into alerts.</figcaption>
</figure>

Start with the paths attackers depend on: workstation to workstation (rarely needed at all), workstation to domain controller management ports, and anything to the backup network. Deny those, log the denials, and an infected laptop scanning its neighbors becomes one of the clearest alerts you can have.

### VPNs and zero-trust network access

A **VPN** creates an encrypted tunnel so that traffic crossing an untrusted network (public Wi-Fi, the internet between sites) cannot be read or modified in transit.

| Protocol | Characteristics |
|----------|-----------------|
| **WireGuard** | Small codebase, fixed modern cryptography (Curve25519, ChaCha20-Poly1305), in the Linux kernel since 5.6; basis of many commercial VPNs and mesh products |
| **IPsec (IKEv2)** | Standards-based, ubiquitous in site-to-site links and native OS clients; complex to configure |
| **TLS/SSL VPN** | Runs over TCP/UDP 443, traverses restrictive networks; typical of enterprise remote-access appliances |

Two caveats shape current practice. First, a VPN protects the path, not the endpoints: a remote-access VPN that drops a user onto a flat internal network grants far more reach than the user needs. Second, internet-facing VPN and edge appliances have themselves become a leading initial-access vector. Mass exploitation of Citrix NetScaler ("Citrix Bleed", 2023), Ivanti Connect Secure (2024), and Fortinet and Palo Alto gateways has made patch speed on edge devices a first-order concern, and new entries for such products kept arriving in CISA's exploited-vulnerabilities catalog through 2026.

**Zero-trust network access (ZTNA)** replaces network-level access with per-application access: the user authenticates to a broker, device posture is checked, and a connection is brokered to one specific application rather than to a subnet. See [Zero Trust](#zero-trust-never-trust-always-verify) below.

### Intrusion detection and prevention

An **IDS** watches traffic or host activity and raises alerts; an **IPS** sits inline and can block. Detection approaches:

- **Signature-based**: match known-bad patterns. Precise, but blind to novel attacks and to encrypted payloads.
- **Anomaly-based**: model normal behavior (flows, volumes, protocols) and flag deviations. Catches the unknown at the cost of false positives.
- **Protocol analysis**: parse traffic into structured logs (connections, DNS queries, TLS handshakes, HTTP requests) for hunting and correlation.

The open-source standards are **Suricata** and **Snort** (signature IDS/IPS) and **Zeek** (network security monitoring and protocol logging). A Suricata rule flagging a UNION-based SQL injection attempt in a request URI:

```text
alert http any any -> $HOME_NET any (msg:"Possible SQLi - UNION SELECT in URI"; \
  flow:established,to_server; http.uri; content:"union"; nocase; \
  content:"select"; nocase; distance:0; classtype:web-application-attack; \
  sid:1000001; rev:1;)
```

> **Why good detectors still drown analysts.** Suppose 10 million events a day include 100 malicious ones, and a detector catches 99% of attacks with a false-positive rate of only 0.1%. It raises 99 true alerts and about 10,000 false ones, so an alert is real 1% of the time. When attacks are rare, the false-positive rate matters far more than the detection rate. Correlating several weak signals before alerting is the standard remedy.
{: .key }

Because most traffic is now encrypted, network detection increasingly relies on metadata (TLS fingerprints such as JA4, DNS, flow records), while **endpoint detection and response (EDR)** provides the process-level visibility the network has lost. Alerts from all of these feed the SIEM described in [Security Operations](security-operations.html).

## Zero Trust: Never Trust, Always Verify

The perimeter model assumed that anything inside the corporate network could be trusted. Remote work, cloud services, and attackers who reliably get *some* foothold broke that assumption. **Zero Trust** treats the network as hostile and evaluates every access request on its own merits (identity, device health, and context) regardless of where it originates. It is the principle behind modern cloud [IAM](cloud-and-container-security.html#iam-the-keys-to-your-kingdom) as much as network design.

**NIST SP 800-207** defines the reference architecture: a **policy decision point** (policy engine plus policy administrator) decides, and a **policy enforcement point** sits in front of every resource and enforces the decision per session.

```mermaid
flowchart LR
    S["Subject<br/>(user + device)"] --> PEP["Policy enforcement point<br/>(identity-aware proxy, ZTNA broker, sidecar)"]
    PEP --> R["Resource<br/>(app, API, data)"]
    PEP <-->|"allow / deny<br/>per session"| PDP["Policy decision point<br/>(policy engine + administrator)"]
    IDP["Identity provider<br/>MFA, risk signals"] --> PDP
    MDM["Device posture<br/>EDR, patch level, compliance"] --> PDP
    TI["Threat intel, logs,<br/>behavior analytics"] --> PDP
```

Core tenets:

- **Authenticate and authorize every session**, using strong (preferably phishing-resistant) authentication and current device posture.
- **Least-privilege, per-resource access** rather than network-level access.
- **Assume breach**: segment so that a compromised workload or account has a small blast radius, and log everything needed to detect misuse.
- **Continuously re-evaluate**: a session's trust can be revoked when risk signals change.

CISA's **Zero Trust Maturity Model** (v2.0, 2023) organizes adoption into five pillars (Identity, Devices, Networks, Applications and Workloads, and Data), each progressing through Traditional, Initial, Advanced, and Optimal stages. Zero Trust is an architecture adopted incrementally, not a product; in practice most programs start with identity (SSO, phishing-resistant MFA, conditional access) and replacing flat VPN access with per-application access.

## How intrusions unfold

Real attacks are campaigns, not single exploits. **MITRE ATT&CK** catalogs observed adversary behavior as *tactics* (the goal of a step) and *techniques* (how it is achieved), and has become the shared vocabulary for detection engineering and threat intelligence. A condensed view:

<figure class="fig fig--wide">
<svg viewBox="0 0 736 344" role="img" aria-label="Seven stages of an intrusion, each with what the attacker does and one signal a defender can look for">
  <defs><marker id="kc-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <rect class="w2" x="6" y="28" width="168" height="62" rx="5"/>
  <text class="th" x="90" y="20" text-anchor="middle">1. Get in</text>
  <text class="t2" x="90" y="55" text-anchor="middle">phish, exploit, or</text>
  <text class="t2" x="90" y="73" text-anchor="middle">use a stolen login</text>
  <rect class="w1" x="6" y="94" width="168" height="50" rx="5"/>
  <text class="t2" x="90" y="115" text-anchor="middle">login from a new</text>
  <text class="t2" x="90" y="133" text-anchor="middle">device or country</text>
  <path class="edge" d="M175 59H189" marker-end="url(#kc-a)"/>
  <rect class="w2" x="190" y="28" width="168" height="62" rx="5"/>
  <text class="th" x="274" y="20" text-anchor="middle">2. Stay in</text>
  <text class="t2" x="274" y="55" text-anchor="middle">run code, add a</text>
  <text class="t2" x="274" y="73" text-anchor="middle">service or account</text>
  <rect class="w1" x="190" y="94" width="168" height="50" rx="5"/>
  <text class="t2" x="274" y="115" text-anchor="middle">new autorun entry,</text>
  <text class="t2" x="274" y="133" text-anchor="middle">new admin user</text>
  <path class="edge" d="M359 59H373" marker-end="url(#kc-a)"/>
  <rect class="w2" x="374" y="28" width="168" height="62" rx="5"/>
  <text class="th" x="458" y="20" text-anchor="middle">3. Gain power</text>
  <text class="t2" x="458" y="55" text-anchor="middle">raise privileges,</text>
  <text class="t2" x="458" y="73" text-anchor="middle">disable defenses</text>
  <rect class="w1" x="374" y="94" width="168" height="50" rx="5"/>
  <text class="t2" x="458" y="115" text-anchor="middle">security agent</text>
  <text class="t2" x="458" y="133" text-anchor="middle">stops reporting</text>
  <path class="edge" d="M543 59H557" marker-end="url(#kc-a)"/>
  <rect class="w2" x="558" y="28" width="168" height="62" rx="5"/>
  <text class="th" x="642" y="20" text-anchor="middle">4. Look around</text>
  <text class="t2" x="642" y="55" text-anchor="middle">dump credentials,</text>
  <text class="t2" x="642" y="73" text-anchor="middle">map the network</text>
  <rect class="w1" x="558" y="94" width="168" height="50" rx="5"/>
  <text class="t2" x="642" y="115" text-anchor="middle">directory queries</text>
  <text class="t2" x="642" y="133" text-anchor="middle">from a workstation</text>
  <rect class="w2" x="98" y="190" width="168" height="62" rx="5"/>
  <text class="th" x="182" y="182" text-anchor="middle">5. Move</text>
  <text class="t2" x="182" y="217" text-anchor="middle">reuse credentials</text>
  <text class="t2" x="182" y="235" text-anchor="middle">on other hosts</text>
  <rect class="w1" x="98" y="256" width="168" height="50" rx="5"/>
  <text class="t2" x="182" y="277" text-anchor="middle">workstation logs in</text>
  <text class="t2" x="182" y="295" text-anchor="middle">to workstation</text>
  <path class="edge" d="M267 221H281" marker-end="url(#kc-a)"/>
  <rect class="w2" x="282" y="190" width="168" height="62" rx="5"/>
  <text class="th" x="366" y="182" text-anchor="middle">6. Take</text>
  <text class="t2" x="366" y="217" text-anchor="middle">gather and copy</text>
  <text class="t2" x="366" y="235" text-anchor="middle">data out</text>
  <rect class="w1" x="282" y="256" width="168" height="50" rx="5"/>
  <text class="t2" x="366" y="277" text-anchor="middle">large upload to a</text>
  <text class="t2" x="366" y="295" text-anchor="middle">new destination</text>
  <path class="edge" d="M451 221H465" marker-end="url(#kc-a)"/>
  <rect class="w2" x="466" y="190" width="168" height="62" rx="5"/>
  <text class="th" x="550" y="182" text-anchor="middle">7. Cause harm</text>
  <text class="t2" x="550" y="217" text-anchor="middle">encrypt, destroy</text>
  <text class="t2" x="550" y="235" text-anchor="middle">or extort</text>
  <rect class="w1" x="466" y="256" width="168" height="50" rx="5"/>
  <text class="t2" x="550" y="277" text-anchor="middle">backups deleted,</text>
  <text class="t2" x="550" y="295" text-anchor="middle">mass file changes</text>
  <rect class="w2" x="6" y="322" width="20" height="14" rx="3"/>
  <text class="t2" x="34" y="334">what the attacker does</text>
  <rect class="w1" x="230" y="322" width="20" height="14" rx="3"/>
  <text class="t2" x="258" y="334">one signal the defender can look for</text>
</svg>
<figcaption>A condensed form of the ATT&amp;CK enterprise tactics. Steps 4 and 5 repeat for every new host, which gives the defender several chances to notice.</figcaption>
</figure>

It is often said that a defender must stop everything while an attacker needs one success. Inside the network the odds reverse: the attacker must stay unnoticed at *every* stage, and the defender needs to catch only one. Mapping detections to ATT&CK techniques shows where coverage is thin.

## Social engineering

Tricking a person is often easier than breaking a system, and generative AI has made convincing, personalized lures cheap. In Mandiant's 2025 investigations, voice phishing overtook email phishing as a way in (11% against 6% of cases with a known vector).

| Technique | Mechanism | Primary countermeasure |
|-----------|-----------|------------------------|
| Phishing / spear phishing | Deceptive email, often personalized from public data | Email authentication, link and attachment sandboxing, reporting culture |
| Adversary-in-the-middle (AiTM) phishing | Proxy kits relay the real login page and steal the session cookie *after* MFA succeeds | Phishing-resistant MFA (passkeys, FIDO2 keys), token binding, conditional access |
| MFA fatigue | Repeated push prompts until the user approves one | Number matching, rate limits, phishing-resistant factors |
| Help-desk and vishing | Caller impersonates an employee to reset passwords or enroll a new MFA device | Strict identity verification for resets; call-backs to known numbers |
| Smishing and QR phishing | SMS or QR codes move the lure off the protected corporate channel | User awareness; mobile threat defense |
| Business email compromise (BEC) | Impersonated or compromised executive or vendor requests a payment or bank-detail change | Out-of-band verification of payment changes; dual approval |
| Deepfake voice and video | Synthetic audio or video of an executive on a call | Procedural verification that does not depend on recognizing a voice or face |

**Why passkeys stop a relayed login.** An adversary-in-the-middle site passes everything through to the real one, so a password, a texted code and a push approval all work for the attacker as well as for you. A passkey does not, because the *browser* writes the site's true address into what gets signed:

```mermaid
sequenceDiagram
    participant U as User and browser
    participant P as Relay at examp1e.com
    participant R as Real site example.com
    U->>P: password, then one-time code
    P->>R: same password and code
    R-->>P: session cookie (attacker is in)
    Note over U,R: With a passkey instead
    R->>P: random challenge
    P->>U: same challenge
    Note over U: Browser is on examp1e.com, so it offers no passkey for example.com
    U--xP: nothing to relay
```

The protection comes from the protocol, not from the user noticing a wrong letter. It lasts only as long as weaker fallbacks (SMS, a help-desk reset) are not left open beside it.

**BEC remains one of the costliest crimes reported to the FBI**: the IC3's 2025 report attributes about \$3.05 billion in losses to it, out of \$20.9 billion in total reported cybercrime losses. Help-desk social engineering drove several major 2023–2025 intrusions attributed to the "Scattered Spider" cluster, including the 2023 MGM Resorts outage.

**Email authentication** makes domain spoofing detectable. SPF lists authorized sending servers, DKIM signs messages, and DMARC tells receivers what to do when both fail and aligns them with the visible `From` domain. Since February 2024, Google and Yahoo require SPF, DKIM, and a DMARC record from bulk senders. A domain should progress to `p=reject`:

```text
_dmarc.example.com.  TXT  "v=DMARC1; p=reject; rua=mailto:dmarc-reports@example.com; adkim=s; aspf=s"
```

## Supply-chain attacks

Compromising one supplier reaches all its customers at once, and the victims install the malicious code themselves because it arrives through a trusted channel. Attackers have targeted every link from a developer's workstation to the running artifact:

<figure class="fig fig--wide">
<svg viewBox="0 0 744 232" role="img" aria-label="The software supply chain from developer to customer, with an attack, an incident and a defense for each link">
  <defs><marker id="sc-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="t2" x="6" y="86">attack</text>
  <text class="t2" x="6" y="150">seen in</text>
  <text class="t2" x="6" y="196">defense</text>
  <rect class="box" x="62" y="8" width="126" height="36" rx="5"/>
  <text class="th" x="125" y="31" text-anchor="middle">Developer</text>
  <rect class="w2" x="62" y="54" width="126" height="56" rx="5"/>
  <rect class="w3" x="62" y="166" width="126" height="56" rx="5"/>
  <text class="t2" x="125" y="146" text-anchor="middle">npm 2025</text>
  <text class="t2" x="125" y="78" text-anchor="middle">stolen token,</text>
  <text class="t2" x="125" y="96" text-anchor="middle">phished maintainer</text>
  <text class="t2" x="125" y="190" text-anchor="middle">passkeys,</text>
  <text class="t2" x="125" y="208" text-anchor="middle">no long-lived tokens</text>
  <path class="edge" d="M189 26H198" marker-end="url(#sc-a)"/>
  <rect class="box" x="199" y="8" width="126" height="36" rx="5"/>
  <text class="th" x="262" y="31" text-anchor="middle">Source</text>
  <rect class="w2" x="199" y="54" width="126" height="56" rx="5"/>
  <rect class="w3" x="199" y="166" width="126" height="56" rx="5"/>
  <text class="t2" x="262" y="146" text-anchor="middle">xz Utils</text>
  <text class="t2" x="262" y="78" text-anchor="middle">malicious commit,</text>
  <text class="t2" x="262" y="96" text-anchor="middle">planted maintainer</text>
  <text class="t2" x="262" y="190" text-anchor="middle">two-person review,</text>
  <text class="t2" x="262" y="208" text-anchor="middle">source track</text>
  <path class="edge" d="M326 26H335" marker-end="url(#sc-a)"/>
  <rect class="box" x="336" y="8" width="126" height="36" rx="5"/>
  <text class="th" x="399" y="31" text-anchor="middle">Build / CI</text>
  <rect class="w2" x="336" y="54" width="126" height="56" rx="5"/>
  <rect class="w3" x="336" y="166" width="126" height="56" rx="5"/>
  <text class="t2" x="399" y="146" text-anchor="middle">SolarWinds, TanStack</text>
  <text class="t2" x="399" y="78" text-anchor="middle">poisoned action,</text>
  <text class="t2" x="399" y="96" text-anchor="middle">cache or runner</text>
  <text class="t2" x="399" y="190" text-anchor="middle">isolated builds,</text>
  <text class="t2" x="399" y="208" text-anchor="middle">actions pinned to SHA</text>
  <path class="edge" d="M463 26H472" marker-end="url(#sc-a)"/>
  <rect class="box" x="473" y="8" width="126" height="36" rx="5"/>
  <text class="th" x="536" y="31" text-anchor="middle">Registry</text>
  <rect class="w2" x="473" y="54" width="126" height="56" rx="5"/>
  <rect class="w3" x="473" y="166" width="126" height="56" rx="5"/>
  <text class="t2" x="536" y="146" text-anchor="middle">dependency confusion</text>
  <text class="t2" x="536" y="78" text-anchor="middle">swapped or</text>
  <text class="t2" x="536" y="96" text-anchor="middle">lookalike package</text>
  <text class="t2" x="536" y="190" text-anchor="middle">signatures,</text>
  <text class="t2" x="536" y="208" text-anchor="middle">provenance check</text>
  <path class="edge" d="M600 26H609" marker-end="url(#sc-a)"/>
  <rect class="box" x="610" y="8" width="126" height="36" rx="5"/>
  <text class="th" x="673" y="31" text-anchor="middle">Your system</text>
  <rect class="w2" x="610" y="54" width="126" height="56" rx="5"/>
  <rect class="w3" x="610" y="166" width="126" height="56" rx="5"/>
  <text class="t2" x="673" y="146" text-anchor="middle">every customer</text>
  <text class="t2" x="673" y="78" text-anchor="middle">installed at once,</text>
  <text class="t2" x="673" y="96" text-anchor="middle">scripts run</text>
  <text class="t2" x="673" y="190" text-anchor="middle">lockfile, cool-down,</text>
  <text class="t2" x="673" y="208" text-anchor="middle">admission policy</text>
</svg>
<figcaption>Each link has been attacked in practice, and each needs its own control. A signature on the last box says nothing about a compromise in the first three.</figcaption>
</figure>

| Year | Incident | Link compromised | Notes |
|------|----------|------------------|-------|
| 2020 | **SolarWinds Orion** | Build system | Trojanized update shipped to roughly 18,000 customers; a small subset selected for follow-on intrusion |
| 2021 | **Log4Shell** (CVE-2021-44228) | Ubiquitous dependency | Not an attack on the supply chain but a vulnerability in it; showed how few organizations knew where they used a component |
| 2023 | **3CX** | Build system, via an upstream compromise | Trojanized desktop client; the intrusion itself began with a trojanized third-party trading application, so one supply-chain attack caused another |
| 2023 | **MOVEit Transfer** (CVE-2023-34362) | Third-party file-transfer product | Zero-day SQL injection mass-exploited by the Cl0p group; data stolen from thousands of organizations |
| 2024 | **xz Utils** (CVE-2024-3094) | Maintainer trust | Multi-year social-engineering campaign to become a co-maintainer, then a backdoor targeting SSH; caught shortly before reaching stable distributions |
| 2025 | **tj-actions/changed-files** (CVE-2025-30066) | CI component | Popular GitHub Action retagged to malicious code that dumped CI secrets into build logs |
| 2025 | **npm maintainer phishing and the "Shai-Hulud" worm** | Package registry | Phished maintainers' packages (including `chalk` and `debug`) were republished with malware; a self-propagating worm then used stolen npm tokens to infect hundreds more packages |
| 2026 | **Trivy and LiteLLM** (March) | CI component, then registry | A poisoned release of the Trivy scanner's GitHub Action stole secrets, which led to malicious LiteLLM versions on PyPI: a security tool as the way in |
| 2026 | **TanStack** (May) | Build pipeline | A pull-request workflow, a poisoned CI cache and a token read from runner memory let attackers publish 84 malicious versions of 42 npm packages through the project's own pipeline, *with valid provenance* |

### Supply-Chain Defense: Knowing and Trusting What You Ship

A mature program makes every artifact **inventoried** (SBOM), **attributable** (build provenance) and **verifiable** (signatures checked at deploy time), and re-evaluates it as new vulnerabilities and supplier incidents emerge.

#### Software bills of materials (SBOM)

An SBOM is a machine-readable inventory of every component, direct and transitive, in an artifact, with versions, suppliers, licenses, and ideally hashes. When the next Log4Shell lands, current SBOMs turn "are we affected?" from a weeks-long hunt into a query.

| Aspect | CycloneDX | SPDX |
|--------|-----------|------|
| Steward | OWASP; standardized as ECMA-424 | Linux Foundation; ISO/IEC 5962 |
| Emphasis | Security use cases: vulnerabilities, VEX, services, ML and crypto inventories (CBOM) | Licensing and compliance; SPDX 3.0 added security and AI profiles |
| Encodings | JSON, XML, Protobuf | JSON(-LD), YAML, RDF, tag-value |
| Component identity | PURL, CPE, SWID | PURL, CPE |

Both meet the U.S. NTIA minimum elements. **VEX** (Vulnerability Exploitability eXchange) statements accompany an SBOM to say whether a CVE in a bundled component is actually exploitable in the product, which cuts through the noise from transitive dependencies.

```bash
# Generate an SBOM from a built image, then scan it separately
syft registry.example/app:1.4.2 -o cyclonedx-json > sbom.cdx.json
grype sbom:sbom.cdx.json --fail-on high
```

#### SLSA: provenance for the build

[SLSA](https://slsa.dev/) (Supply-chain Levels for Software Artifacts) is a framework of incremental requirements for making artifact origin tamper-evident. Its central deliverable is signed **provenance**: an attestation that "the artifact with this digest was built from this source revision by this builder with these parameters." The current specification, **SLSA v1.2** (November 2025), has two tracks. The Build track is the older:

| Build track level | Requirement | Defends against |
|-------------------|-------------|-----------------|
| L0 | None | Nothing |
| L1 | Provenance exists (may be unsigned) | Mistakes; gives basic transparency |
| L2 | Provenance generated and signed by a hosted build platform | Tampering after the build; forged provenance |
| L3 | Hardened, isolated builds; signing keys inaccessible to build steps | A compromised build script forging provenance or tampering with other builds |

The **Source track**, added in v1.2, applies the same idea to repositories: from basic version control up to enforced change-management controls such as mandatory review, so that provenance can vouch for *how* the source revision came to be.

```yaml
# Shape of a SLSA v1 provenance predicate (in-toto attestation)
_type: https://in-toto.io/Statement/v1
subject:
  - name: registry.example/app
    digest: { sha256: "9f86d081..." }
predicateType: https://slsa.dev/provenance/v1
predicate:
  buildDefinition:
    buildType: https://actions.github.io/buildtypes/workflow/v1
    externalParameters:
      workflow: { repository: "https://github.com/example-org/app", ref: "refs/tags/v1.4.2" }
  runDetails:
    builder: { id: "https://github.com/actions/runner/github-hosted" }
```

#### Signing and verification

Provenance and SBOMs matter only if they are signed and checked at admission. **Sigstore** is the de facto open ecosystem:

- **cosign** signs container images and arbitrary blobs and attaches signatures and attestations to the registry as OCI artifacts.
- **Fulcio** issues short-lived certificates bound to an OIDC identity (a CI workflow or a developer's SSO account), enabling **keyless signing**: there is no long-lived private key to steal.
- **Rekor** is an append-only transparency log recording every signature, so misuse of an identity is publicly auditable.

npm and PyPI now publish Sigstore-backed provenance and attestations for packages built on supported CI systems, and GitHub offers artifact attestations built on the same components.

```bash
# Keyless signing and attestation in CI
cosign sign --yes registry.example/app@sha256:<digest>
cosign attest --yes --type cyclonedx --predicate sbom.cdx.json registry.example/app@sha256:<digest>

# Verification at deploy time: valid signature AND expected signer identity
cosign verify \
  --certificate-identity-regexp '^https://github.com/example-org/' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com \
  registry.example/app@sha256:<digest>
```

Admission controllers (Kyverno's `ImageValidatingPolicy`, Sigstore policy-controller, OPA Gatekeeper) enforce these checks in Kubernetes, rejecting images without valid provenance from an approved identity; see [Cloud & Container Security](cloud-and-container-security.html#admission-control-and-policy-as-code).

> **Provenance says where, not whether it is safe.** It proves that an artifact came from a given builder and source. It catches a file swapped after the build, or one built on a laptop. It does not catch a compromised build: SolarWinds was tampered with *inside* the build, and the TanStack packages of May 2026 carried valid attestations. Those need isolated builds (L3), strict limits on what may trigger a release, and a delay before adoption.
{: .warning }

#### Dependency hygiene

- **Software composition analysis**: `pip-audit`, `npm audit`, OSV-Scanner, Grype, Trivy, Dependabot, and Renovate match dependencies against advisory databases ([OSV](https://osv.dev/), GitHub Advisories, NVD) and propose upgrades.
- **Lockfiles with hashes**: `package-lock.json`, `poetry.lock`/`uv.lock`, `go.sum`, `Cargo.lock`, and `pip --require-hashes` pin exact versions *and* digests, so a republished artifact is detected.
- **Delay adoption**: a cooldown (for example, not installing package versions less than a few days old) avoids most malicious releases, which are usually detected and pulled within hours to days. Renovate's `minimumReleaseAge`, npm's `min-release-age` and similar settings implement this. Exempt urgent security fixes.
- **Internal proxies and namespace control**: a registry mirror (Artifactory, Nexus, a Go module proxy) gives a quarantine point and defeats **dependency confusion**, where a public package impersonates a private package name with a higher version number.
- **CI hygiene**: pin third-party actions to full commit SHAs rather than mutable tags (the tj-actions lesson), give workflows the minimum token permissions, never run untrusted pull-request code in a workflow that holds secrets or shares a cache with releases, block dependency install scripts (the default since npm 12, July 2026; `npm ci --ignore-scripts` before that), and use short-lived OIDC credentials instead of stored secrets. See [CI/CD Security and Operations](../ci-cd/security-and-operations.html).

#### Third-party risk management

Software and services bought from vendors are part of the attack surface:

- **Assurance evidence**: standardized questionnaires (SIG, CAIQ) backed by independent reports (**SOC 2 Type II**, **ISO/IEC 27001** certification).
- **Contract terms**: breach-notification deadlines, patch SLAs, sub-processor disclosure, and a right to assess.
- **Continuous monitoring**: attack-surface and security-rating services, plus vendor advisories, between annual reviews.
- **Tiering**: depth of review proportional to blast radius: a vendor whose code runs in your build, or who holds production data, warrants far more scrutiny than a marketing tool.

## Ransomware

Ransomware has evolved from opportunistic file encryption into an organized criminal industry. Most operations run as **ransomware-as-a-service (RaaS)**: developers supply the malware and leak site, affiliates perform intrusions, and **initial-access brokers** sell footholds. **Double extortion**, stealing data before encrypting it and threatening to publish, is the norm, and some groups (such as Cl0p in the MOVEit campaign) skip encryption entirely and extort on stolen data alone.

The stages follow the general pattern above, with one addition: before encrypting, the attacker destroys whatever would let you recover.

Reported figures understate the damage: the FBI IC3 received more than 3,600 ransomware complaints in 2025 with about \$32 million in reported losses, a figure that leaves out lost business, recovery costs and the many incidents never reported.

| Stage | What the attacker does | Defense |
|-------|------------------------|---------|
| Initial access | Phishing, edge-device exploit, valid VPN or RDP login | Patch internet-facing devices fast; phishing-resistant MFA on VPN, email and remote access; no exposed RDP |
| Privilege and movement | Reaches domain administrator, spreads with RDP, SMB and remote tools | Tiered administration, LAPS or equivalent for local passwords, segmentation, tamper-protected EDR |
| Exfiltration | Copies data for leak-site extortion | Egress monitoring; alerts on large transfers to unusual destinations |
| Inhibit recovery | Deletes backups and shadow copies, disables EDR | **Immutable or offline backups** in a separately administered account |
| Encryption | Hits hypervisors and servers together, often at night | Hypervisor hardening (ESXi is a favored target); behavioral detection |
| Extortion | Ransom note, leak threats | Tested restores with a measured recovery time; an incident plan and retainer ([Incident Response](incident-response.html)) |

The traditional **3-2-1 backup rule** (three copies, two media, one offsite) is now usually extended to **3-2-1-1-0**: one copy immutable or air-gapped, and zero errors in regular restore tests. Backups whose deletion requires only the same domain-admin credentials the attacker has stolen do not count.

## Side-channel and fault-injection attacks

Side-channel attacks recover secrets not from flaws in an algorithm but from **physical or microarchitectural byproducts of computing it**: execution time, cache state, power draw, electromagnetic emanation, or sound. Fault-injection attacks go further and actively disturb the hardware to make it skip a check.

### Timing attacks

Any operation whose running time depends on secret data leaks that data. The classic example is comparing a secret with an early-exit loop:

```python
import hmac, hashlib

# VULNERABLE: returns at the first differing byte, so response time
# reveals how many leading bytes of the attacker's guess are correct
def verify_signature_leaky(expected: bytes, provided: bytes) -> bool:
    if len(expected) != len(provided):
        return False
    for a, b in zip(expected, provided):
        if a != b:
            return False
    return True

# SAFE: constant-time comparison of a webhook HMAC
def verify_signature(secret: bytes, body: bytes, provided_hex: str) -> bool:
    expected = hmac.new(secret, body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, provided_hex)
```

To see what the leak is worth, take a 32-byte tag. Guessing it blind takes up to $256^{32} \approx 10^{77}$ tries. If timing reveals when the first byte is right, the attacker finds that byte in at most 256 tries, then the second, and so on: $32 \times 256 = 8192$ guesses, each repeated enough times to average out the noise. Real networks are noisy and byte-level differences are tiny, but averaging works, and the same principle governs cryptographic implementations: modern libraries use constant-time arithmetic and avoid secret-dependent branches and table lookups.

### Microarchitectural side channels

Shared CPU state can leak across security boundaries. **Spectre** and **Meltdown** (2018) showed that speculative execution leaves secret-dependent traces in the cache that another process, or JavaScript in a browser, can measure, and a long series of variants (MDS, Retbleed, Downfall, Inception, and others) followed. Mitigations combine microcode updates, kernel changes (page-table isolation, retpolines), compiler hardening, browser process isolation and reduced timer precision, and, for the most sensitive multi-tenant workloads, avoiding core sharing between trust domains. **Rowhammer**, which flips DRAM bits by rapidly accessing neighboring rows, is the fault-injection counterpart that software can trigger remotely; ECC and target-row-refresh reduce but do not eliminate it.

### Physical side channels and fault injection

With physical access, an attacker can both observe finer signals and perturb the device:

| Attack | Mechanism | Countermeasures |
|--------|-----------|-----------------|
| Simple / differential power analysis (SPA/DPA) | Correlate power traces with hypotheses about key bits; DPA uses statistics over many traces | Masking (randomly splitting secrets into shares), hiding (constant-power logic, random delays), dual-rail circuits |
| Electromagnetic analysis, TEMPEST | Near-field probes or remote capture of compromising emanations | Shielding, Faraday enclosures, filtered power |
| Acoustic and optical | Sound of components; photon emission or laser probing of decapsulated dies | Physical shielding, active meshes |
| Voltage, clock, EM, and laser fault injection ("glitching") | Induce a fault at the instant of a check, e.g. a secure-boot signature comparison | Redundant and inverted checks, control-flow integrity, glitch sensors, randomized timing |
| Cold-boot | Chill DRAM to preserve contents after power loss and read residual keys | Memory encryption (AMD SME, Intel TME), keys held in TPM or secure element, wiping keys on sleep |

## Machine Learning Under Attack

Machine-learning systems add attack surfaces that conventional controls do not cover. **MITRE ATLAS** extends ATT&CK-style tactics and techniques to ML systems.

| Attack | Stage | Goal | Main defenses |
|--------|-------|------|---------------|
| Adversarial examples (evasion) | Inference | Small input perturbation causes misclassification | Adversarial training, input preprocessing, certified robustness for narrow cases |
| Data poisoning and backdoors | Training | Corrupt training data so the model misbehaves, possibly only on a trigger | Data provenance, dataset curation and filtering, anomaly detection on training data |
| Model extraction | Inference API | Clone a model by querying it | Rate limiting, query monitoring, returning labels rather than full probability vectors, watermarking |
| Membership inference and data extraction | Inference | Learn whether a record was in the training set, or recover memorized training data | Differential privacy in training, deduplication, output filtering |
| Model supply chain | Distribution | Malicious model files (e.g. Python pickle payloads that execute on load) | Safe formats such as `safetensors`, signature verification, scanning model artifacts |
| Prompt injection | LLM application | Instructions hidden in data hijack an LLM agent's tools | Least agency, human confirmation, treating model output as untrusted; see [Application Security](application-and-cloud-security.html#llm-and-agentic-application-security) |

The canonical evasion attack, the **Fast Gradient Sign Method (FGSM)**, perturbs an input $x$ in the direction that most increases the loss $J$ of a model with parameters $\theta$ for the true label $y$, bounded by a small step $\epsilon$:

$$x_{\text{adv}} = x + \epsilon \cdot \operatorname{sign}\left(\nabla_x J(\theta, x, y)\right)$$

**Why an invisible change is enough.** Take a linear score $w \cdot x$ over a $224 \times 224$ color image, which has 150,528 inputs. FGSM moves every input by $\epsilon$ in the direction of its weight's sign, so the score shifts by $\epsilon \sum_i \lvert w_i \rvert$. With $\epsilon = 2/255$ (two brightness levels) and an average $\lvert w_i \rvert$ of only 0.01, the shift is $0.0078 \times 150{,}528 \times 0.01 \approx 11.8$, enough to overturn a confident decision. Many tiny nudges all push the same way. Random noise of the same size would mostly cancel out.

Iterative variants (PGD) are stronger, and physical versions such as stickers on road signs or patterned eyeglass frames carry the attack into the real world. Adversarial training helps against the perturbations it was trained on and costs some accuracy; no general defense is known.

## Physical & Hardware Attacks

An attacker who can touch the hardware, or who controls part of its supply chain, works below the layer that software trusts. An unlocked rack, a cloned badge, or an implanted device makes good cryptography irrelevant.

### Facility access control

Physical defense is layered like network defense, with concentric zones of increasing control:

```mermaid
flowchart LR
    P["Perimeter<br/>fencing, CCTV, vehicle barriers"] --> L["Lobby<br/>visitor sign-in, ID check, escort"]
    L --> F["Data hall<br/>badge + PIN/biometric, mantrap"]
    F --> C["Cage / rack<br/>locked cabinets, per-cage access"]
    C --> S["Server<br/>locked bezel, port blockers, intrusion switch"]
```

- **Mantraps (access-control vestibules)** admit one person at a time, defeating tailgating.
- **Multi-factor physical access**: badge plus PIN or biometric, because RFID badges, especially legacy 125 kHz proximity cards, are easily cloned.
- **Anti-passback** refuses a badge that never badged out, catching credentials passed back to another person.
- **Scoped, time-boxed, logged access** reconciled against change tickets, with camera coverage for non-repudiation.
- **Environmental and tamper sensors**: door-ajar, cage motion, and vibration sensors on high-value racks.

### Tamper evidence, resistance, and response

A determined attacker with physical possession usually gets in eventually. The realistic goals are to make tampering **evident** and, for the most sensitive components, to make the device **respond** by destroying its secrets:

| Property | Examples | FIPS 140-3 physical security |
|----------|----------|------------------------------|
| Tamper-evident | Void-on-removal seals, security tape, chassis-intrusion switches logging a firmware event | Level 2 |
| Tamper-resistant | Hardened enclosures, epoxy potting, anti-drill meshes | Level 3 (with response) |
| Tamper-responsive | Mesh, voltage, temperature, and light sensors that trigger immediate key **zeroization** | Level 3–4; Level 4 adds protection against environmental attacks |

Hardware that has been out of your control (returned from repair, shipped, or seized) should be treated as compromised until inspected. **Evil-maid** attacks (brief access to an unattended laptop to implant a bootkit) are countered with measured boot and full-disk encryption keys sealed to the TPM, ideally with a pre-boot PIN.

### Hardware roots of trust

Keys held in general-purpose memory are exposed to many of the attacks above, so high-assurance systems keep them in dedicated hardware that performs cryptographic operations without exporting key material:

| Component | Role | Typical use |
|-----------|------|-------------|
| **HSM** (hardware security module) | Tamper-responsive appliance or card; keys generated and used inside a certified boundary (commonly FIPS 140-3 Level 3); accessed via PKCS#11, KMIP, or JCE | PKI root CAs, payment PIN processing, code-signing keys, cloud KMS back ends |
| **TPM 2.0** | Motherboard or firmware crypto-processor; records boot measurements in PCRs | Measured boot, remote attestation, sealing disk-encryption keys to a known-good boot chain |
| **Secure element / enclave** | Isolated on-chip processor | Payment cards, SIMs, passports; Apple Secure Enclave, Android StrongBox; passkey private keys |
| **Confidential computing** | CPU-enforced encrypted, attested VMs or enclaves (AMD SEV-SNP, Intel TDX, Arm CCA) | Protecting workloads from a compromised host or cloud operator |

Even if the host OS is fully compromised, an attacker can request *operations* from an HSM or TPM but cannot extract the key, and the module's policy and rate limits bound the damage. The most sensitive keys should additionally require quorum (M-of-N) authorization and audit logging.

### Biometric presentation attacks

Biometrics are not secrets: faces, fingerprints, and voices are observable and reproducible. A **presentation attack** (the ISO/IEC 30107 term) submits a forged trait to a sensor:

| Modality | Common spoofs |
|----------|---------------|
| Fingerprint | Latent prints cast in gelatin, glue, or conductive silicone; high-resolution photographs |
| Face | Printed photos, screen replay, 3D masks; deepfake video injected into remote identity-verification flows |
| Voice | Recordings and AI voice clones (the same technology behind vishing) |
| Iris | High-resolution photographs, printed contact lenses |

Defenses center on **presentation attack detection (PAD)**, also called liveness detection: *active* challenges (blink, turn, speak a random phrase) and *passive* signals only a live trait produces (depth from structured light or time-of-flight, blood flow, skin texture). Remote identity verification must also defend against **injection attacks**, in which synthetic video bypasses the camera entirely via a virtual camera driver. Biometrics should unlock a local credential (as with passkeys, where the biometric never leaves the device) rather than serve as a standalone remote authenticator, and stored templates should be protected or cancelable so that a database breach does not permanently compromise a trait that cannot be changed. ISO/IEC 30107-3 and the FIDO Alliance biometric certification program define how PAD performance is tested.

## See also

- [Security Operations](security-operations.html): detection engineering and threat hunting
- [Incident Response & Forensics](incident-response.html): what to do when an attack succeeds
- [Application Security](application-and-cloud-security.html): injection, SSRF, authentication and LLM application risks
- [Cloud & Container Security](cloud-and-container-security.html): IAM, workload identity and admission control
- [CI/CD Security and Operations](../ci-cd/security-and-operations.html): hardening the build pipeline
