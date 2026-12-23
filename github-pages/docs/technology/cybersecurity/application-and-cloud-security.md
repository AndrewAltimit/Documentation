---
layout: docs
title: "Cybersecurity: Application Security"
description: "Keeping software safe from its own input: injection, XSS, CSRF, SSRF, login and authorization, OAuth and JWTs, LLM agents, and the OWASP Top 10."
permalink: /docs/technology/cybersecurity/application-and-cloud-security.html
---

An application is the one component that *must* accept input from strangers and act on it. **Application security** keeps that input from being turned against the application's owner or users. This page explains the main vulnerability classes by mechanism, so that the fix follows from the cause, and then covers identity, tokens, APIs, language-model applications and the development process around them.

Cloud IAM, containers and Kubernetes are in [Cloud & Container Security](cloud-and-container-security.html). Dependencies, SBOMs and signing are in [Attacks & Network Defense](attacks-and-defense.html#supply-chain-defense-knowing-and-trusting-what-you-ship).

## Why the application layer dominates

Almost every vulnerability here has one of two root causes:

1. **Data is interpreted as instructions.** Untrusted text crosses into a language (SQL, HTML, shell, a prompt) and changes what the program does. The fix is to keep data and code in separate channels.
2. **Authority is not checked where it is used.** The server acts for a caller without asking whether *this* caller may do *this* to *that* object. The fix is to check on every request, on the server.

```mermaid
flowchart LR
    U["Untrusted input<br/>(form, URL, header, file, LLM output)"] --> APP["Application logic"]
    APP -->|"string-built query"| SQL["SQL / NoSQL engine<br/>→ injection"]
    APP -->|"unencoded output"| HTML["Victim's browser<br/>→ XSS"]
    APP -->|"shell string"| OS["OS shell<br/>→ command injection"]
    APP -->|"user-chosen URL"| NET["Outbound HTTP<br/>→ SSRF"]
    APP -->|"unchecked object ID"| DATA["Other users' records<br/>→ IDOR / BOLA"]
```

Each arrow ends in a *sink*, and the fix belongs at the sink: bind parameters for the database, encode for the HTML context, pass an argument list instead of a shell string, allowlist the destination, scope every lookup to the caller. Filtering at the entrance is weaker, because the same string is harmless in one sink and dangerous in another. `O'Brien` is a perfectly good name.

## The OWASP Top 10

The [OWASP Top 10](https://top10.owasp.org/2025/) is the standard awareness document for web-application risk, rebuilt every few years from contributed testing data and a community survey. It ranks *categories* of risk, not specific bugs. The current edition is **OWASP Top 10:2025**.

<figure class="fig fig--wide">
<svg viewBox="0 0 744 322" role="img" aria-label="Slope chart of the OWASP Top 10 categories from 2021 to 2025">
  <text class="th" x="272" y="18" text-anchor="end">2021</text>
  <text class="th" x="452" y="18">2025</text>
  <path class="edge" d="M300 40C360 40 365 40 425 40"/>
  <path class="s1" d="M300 69C360 69 365 127 425 127"/>
  <path class="s1" d="M300 98C360 98 365 156 425 156"/>
  <path class="s1" d="M300 127C360 127 365 185 425 185"/>
  <path class="s2" d="M300 156C360 156 365 69 425 69"/>
  <path class="s2" d="M300 185C360 185 365 98 425 98"/>
  <path class="edge" d="M300 214C360 214 365 214 425 214"/>
  <path class="edge" d="M300 243C360 243 365 243 425 243"/>
  <path class="edge" d="M300 272C360 272 365 272 425 272"/>
  <path class="s5 dash" d="M300 301C360 301 365 40 425 40"/>
  <text x="272" y="44" text-anchor="end">Broken Access Control</text>
  <text class="t2" x="292" y="44" text-anchor="end">1</text>
  <text class="t2" x="432" y="44">1</text>
  <text x="454" y="44">Broken Access Control</text>
  <text x="272" y="73" text-anchor="end">Cryptographic Failures</text>
  <text class="t2" x="292" y="73" text-anchor="end">2</text>
  <text class="t2" x="432" y="73">2</text>
  <text x="454" y="73">Security Misconfiguration</text>
  <text x="272" y="102" text-anchor="end">Injection</text>
  <text class="t2" x="292" y="102" text-anchor="end">3</text>
  <text class="t2" x="432" y="102">3</text>
  <text class="th" x="454" y="102">Software Supply Chain Failures</text>
  <text x="272" y="131" text-anchor="end">Insecure Design</text>
  <text class="t2" x="292" y="131" text-anchor="end">4</text>
  <text class="t2" x="432" y="131">4</text>
  <text x="454" y="131">Cryptographic Failures</text>
  <text x="272" y="160" text-anchor="end">Security Misconfiguration</text>
  <text class="t2" x="292" y="160" text-anchor="end">5</text>
  <text class="t2" x="432" y="160">5</text>
  <text x="454" y="160">Injection</text>
  <text x="272" y="189" text-anchor="end">Vulnerable, Outdated Components</text>
  <text class="t2" x="292" y="189" text-anchor="end">6</text>
  <text class="t2" x="432" y="189">6</text>
  <text x="454" y="189">Insecure Design</text>
  <text x="272" y="218" text-anchor="end">Identification, Authentication Failures</text>
  <text class="t2" x="292" y="218" text-anchor="end">7</text>
  <text class="t2" x="432" y="218">7</text>
  <text x="454" y="218">Authentication Failures</text>
  <text x="272" y="247" text-anchor="end">Software and Data Integrity</text>
  <text class="t2" x="292" y="247" text-anchor="end">8</text>
  <text class="t2" x="432" y="247">8</text>
  <text x="454" y="247">Software or Data Integrity</text>
  <text x="272" y="276" text-anchor="end">Security Logging and Monitoring</text>
  <text class="t2" x="292" y="276" text-anchor="end">9</text>
  <text class="t2" x="432" y="276">9</text>
  <text x="454" y="276">Security Logging and Alerting</text>
  <text x="272" y="305" text-anchor="end">Server-Side Request Forgery</text>
  <text class="t2" x="292" y="305" text-anchor="end">10</text>
  <text class="t2" x="432" y="305">10</text>
  <text class="th" x="454" y="305">Mishandling of Exceptional Conditions</text>
  <text class="t2" x="699" y="305">(new)</text>
</svg>
<figcaption>Rank changes from 2021 to 2025. Misconfiguration and supply chain rose (orange); cryptography, injection and insecure design slipped. Server-side request forgery (dashed) merged into access control. Bold categories are new or substantially widened.</figcaption>
</figure>

| Rank | 2025 category | Core problem |
|------|---------------|--------------|
| A01 | **Broken Access Control** | Users act outside their intended permissions; includes CSRF (CWE-352) and now also absorbs SSRF (CWE-918) |
| A02 | **Security Misconfiguration** | Default credentials, verbose errors, unnecessary features, permissive cloud settings |
| A03 | **Software Supply Chain Failures** | Compromised or vulnerable dependencies, build systems, and distribution channels |
| A04 | **Cryptographic Failures** | Sensitive data exposed through weak, missing, or misused cryptography |
| A05 | **Injection** | Untrusted input interpreted as a command: SQLi, XSS, OS, LDAP, template |
| A06 | **Insecure Design** | A control that should have been designed in is missing entirely |
| A07 | **Authentication Failures** | Weak login, credential, and session handling |
| A08 | **Software or Data Integrity Failures** | Unverified updates, insecure deserialization, untrusted data treated as trusted |
| A09 | **Security Logging and Alerting Failures** | Attacks go unnoticed because nothing is logged or nobody is alerted |
| A10 | **Mishandling of Exceptional Conditions** | Errors that fail open, leak internals, or leave state inconsistent |

Three shifts stand out. **Supply-chain failures** widened from "outdated components" to the whole build and distribution chain. **SSRF** was folded into Broken Access Control, because it is the server exercising its authority on the attacker's behalf. The new **Mishandling of Exceptional Conditions** covers code that *fails open*: an exception in an authorization check that is caught and ignored, a timeout treated as "allowed", a stack trace returned to the client.

The list is for awareness. For a checklist you can test against, use the OWASP Application Security Verification Standard (ASVS).

## Injection

### SQL injection

SQL injection occurs when user input is concatenated into a query string, so that the input can change the structure of the query rather than just supply a value.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 272" role="img" aria-label="Parse trees of a WHERE clause: as intended, with injected input that adds an OR branch, and with the same input bound as a parameter">
  <text class="th" x="95" y="18" text-anchor="middle">Intended</text>
  <path class="edge" d="M95 65L95 90"/>
  <path class="edge" d="M95 120L45 150"/>
  <path class="edge" d="M95 120L140 150"/>
  <rect class="box" x="67.75" y="35" width="54.5" height="30" rx="5"/>
  <text class="tm" x="95" y="54.5" text-anchor="middle">WHERE</text>
  <rect class="box" x="73" y="90" width="44" height="30" rx="5"/>
  <text class="tm" x="95" y="109.5" text-anchor="middle">=</text>
  <rect class="box" x="21.6" y="150" width="46.8" height="30" rx="5"/>
  <text class="tm" x="45" y="169.5" text-anchor="middle">name</text>
  <rect class="w1" x="105.05" y="150" width="69.9" height="30" rx="5"/>
  <text class="tm" x="140" y="169.5" text-anchor="middle">'alice'</text>
  <text class="th" x="340" y="18" text-anchor="middle">Input concatenated</text>
  <path class="edge" d="M340 65L340 90"/>
  <path class="edge" d="M340 120L270 150"/>
  <path class="edge" d="M340 120L410 150"/>
  <path class="edge" d="M270 180L240 210"/>
  <path class="edge" d="M270 180L300 210"/>
  <path class="edge" d="M410 180L385 210"/>
  <path class="edge" d="M410 180L438 210"/>
  <rect class="box" x="312.75" y="35" width="54.5" height="30" rx="5"/>
  <text class="tm" x="340" y="54.5" text-anchor="middle">WHERE</text>
  <rect class="w2" x="318" y="90" width="44" height="30" rx="5"/>
  <text class="tm" x="340" y="109.5" text-anchor="middle">OR</text>
  <rect class="box" x="248" y="150" width="44" height="30" rx="5"/>
  <text class="tm" x="270" y="169.5" text-anchor="middle">=</text>
  <rect class="w2" x="388" y="150" width="44" height="30" rx="5"/>
  <text class="tm" x="410" y="169.5" text-anchor="middle">=</text>
  <rect class="box" x="211.6" y="210" width="46.8" height="30" rx="5"/>
  <text class="tm" x="235" y="229.5" text-anchor="middle">name</text>
  <rect class="w2" x="277" y="210" width="44" height="30" rx="5"/>
  <text class="tm" x="299" y="229.5" text-anchor="middle">''</text>
  <rect class="w2" x="362" y="210" width="44" height="30" rx="5"/>
  <text class="tm" x="384" y="229.5" text-anchor="middle">'1'</text>
  <rect class="w2" x="415" y="210" width="44" height="30" rx="5"/>
  <text class="tm" x="437" y="229.5" text-anchor="middle">'1'</text>
  <text class="th" x="615" y="18" text-anchor="middle">Input bound as a parameter</text>
  <path class="edge" d="M615 65L615 90"/>
  <path class="edge" d="M615 120L535 150"/>
  <path class="edge" d="M615 120L642 150"/>
  <rect class="box" x="587.75" y="35" width="54.5" height="30" rx="5"/>
  <text class="tm" x="615" y="54.5" text-anchor="middle">WHERE</text>
  <rect class="box" x="593" y="90" width="44" height="30" rx="5"/>
  <text class="tm" x="615" y="109.5" text-anchor="middle">=</text>
  <rect class="box" x="511.6" y="150" width="46.8" height="30" rx="5"/>
  <text class="tm" x="535" y="169.5" text-anchor="middle">name</text>
  <rect class="w1" x="575" y="150" width="134" height="30" rx="5"/>
  <text class="tm" x="642" y="169.5" text-anchor="middle">' OR '1'='1' --</text>
  <text class="t2" x="95" y="262" text-anchor="middle">one matching row</text>
  <text class="t2" x="340" y="262" text-anchor="middle">every row</text>
  <text class="t2" x="615" y="262" text-anchor="middle">no row: nobody has that name</text>
</svg>
<figcaption>The database compiles text into a tree before running it. Concatenation lets the input add branches (orange). A bound parameter arrives after the tree is built, so it can only ever fill one leaf.</figcaption>
</figure>

```python
# VULNERABLE: the input becomes part of the SQL grammar
name = request.args["name"]
cursor.execute(f"SELECT id, email FROM users WHERE name = '{name}'")

# SAFE: a parameterized query sends structure and values separately
cursor.execute("SELECT id, email FROM users WHERE name = %s", (name,))
```

With a **parameterized query** the values travel separately from the SQL text, so no value can alter the grammar. Escaping quotes by hand or "sanitizing" input is a weaker substitute. (The placeholder syntax varies by driver: `%s` for psycopg and MySQL drivers, `?` for SQLite and JDBC, `$1` for PostgreSQL-native APIs.)

The attacker does not need to see query results for the flaw to matter:

| Variant | How data leaks | What it looks like in logs |
|---------|----------------|----------------------------|
| In-band | Results or database errors appear in the page | `UNION SELECT` in parameters; bursts of SQL errors |
| Blind, boolean | The page differs for true and false conditions, giving one bit per request | Thousands of near-identical requests with small variations |
| Blind, time-based | The response is slow when a condition is true | Calls to sleep functions; regular multi-second responses |
| Out-of-band | The database itself makes a DNS or HTTP request carrying data | Outbound traffic from a database host |
| Second-order | Input is stored safely, then concatenated later by another query | An error in a report job, far from the original request |

### Defenses for the injection family

1. **Parameterize everywhere**, including "internal" values. Safety should not depend on someone correctly classifying a value as trusted.
2. **Prefer an ORM or query builder**, but audit its raw-string escape hatches (`Model.objects.raw()`, `sequelize.literal()`, `text()` in SQLAlchemy).
3. **Allowlist what cannot be bound.** Identifiers such as table names, column names, and sort directions cannot be parameters; map user choices onto a fixed set.
4. **Run with a least-privilege database account** so a successful injection cannot `DROP` tables or read other schemas.
5. **Apply the same rule to other interpreters.** NoSQL operator injection (`{"$ne": null}` in a MongoDB filter) is prevented by validating types; OS command injection by passing an argument list (`subprocess.run(["convert", path, out])`, never `shell=True` with interpolation); server-side template injection by never rendering user input *as* a template.

### Cross-site scripting (XSS)

Browsers rely on the **same-origin policy**: a script may read data only from the origin (scheme, host and port) that served it. XSS defeats this by making the *trusted* origin serve the attacker's script. It is injection aimed at the browser: attacker-controlled data is interpreted as HTML or JavaScript in another user's session, where it can read page data, make authenticated requests, capture keystrokes, or rewrite the UI.

```html
<!-- VULNERABLE: raw parameter echoed into HTML -->
<p>Welcome, <?php echo $_GET['name']; ?>!</p>
<!-- ?name=<img src=x onerror=alert(1)> runs script in the visitor's session -->

<!-- SAFE: encoded for the HTML-body context -->
<p>Welcome, <?php echo htmlspecialchars($_GET['name'], ENT_QUOTES, 'UTF-8'); ?>!</p>
```

| Type | Where the payload lives | Delivery |
|------|------------------------|----------|
| Reflected | In the request (URL, form) and echoed in the response | Crafted link sent to each victim |
| Stored | Persisted server-side (comment, profile, ticket) | Served to every viewer; no per-victim lure needed |
| DOM-based | Entirely client-side: script reads `location.hash`, `postMessage`, etc. and writes to a dangerous sink | Crafted link; server may never see the payload |

**Defenses**, in order of leverage:

1. **Framework auto-escaping.** React, Angular, Vue, Django, Rails, and Razor encode output by default. Treat the escape hatches (`dangerouslySetInnerHTML`, `v-html`, `|safe`, `html_safe`) as code-review red flags.
2. **Context-aware encoding** where you build markup by hand: HTML body, attribute, JavaScript string, URL, and CSS contexts each need a different encoder.
3. **A strict Content Security Policy.** A nonce- or hash-based policy such as `script-src 'nonce-{random}' 'strict-dynamic'; object-src 'none'; base-uri 'none'` stops injected inline script from executing even when encoding fails. Allowlist-by-domain policies are routinely bypassed and are no longer recommended.
4. **Trusted Types** (the `require-trusted-types-for 'script'` CSP directive) make DOM sinks such as `innerHTML` reject plain strings, which eliminates most DOM XSS at the platform level in browsers that support it.
5. **Sanitize** user-authored rich HTML with a maintained library (DOMPurify) rather than regular expressions.
6. **`HttpOnly` session cookies**, so a successful XSS cannot read the session token directly (it can still act as the user while the page is open).

## Cross-site request forgery (CSRF)

Where XSS abuses a site's trust in content, CSRF abuses the browser's habit of attaching cookies automatically. A page on another origin causes the victim's browser to send a state-changing request to a site where the victim is signed in:

```mermaid
sequenceDiagram
    participant V as Victim's browser
    participant E as evil.example
    participant B as bank.example
    V->>B: Log in (session cookie set)
    V->>E: Visit attacker page
    E-->>V: Auto-submitting form targeting bank.example/transfer
    V->>B: POST /transfer (cookie attached by browser)
    B-->>V: 200 OK, transfer executed as the victim
```

| Defense | How it works | Notes |
|---------|--------------|-------|
| **Fetch Metadata** | Reject unsafe-method requests whose `Sec-Fetch-Site` header is `cross-site` (and unknown `Origin`) | Supported by all current major browsers; cheap server-side check with no state. Go 1.25's `net/http.CrossOriginProtection` is built on it |
| **Synchronizer token** | Unpredictable per-session token embedded in forms and verified on submit | The classic control; built into most frameworks |
| **`SameSite` cookies** | `Lax` (Chromium's default for cookies without the attribute) or `Strict` withholds the cookie on cross-site subrequests | Defense in depth only: `Lax` still sends cookies on top-level GET navigations, and "same-site" includes sibling subdomains |
| **Double-submit cookie** | Token in a cookie and in a header/body field must match | For stateless back-ends; sign the token (HMAC) to resist cookie injection from subdomains |
| **Bearer tokens in headers** | Browsers do not attach an `Authorization` header automatically | Immune to classic CSRF until the token is moved into a cookie |

Never perform state changes on `GET`, and remember that any XSS on the same origin defeats every CSRF defense.

## Server-side request forgery (SSRF)

SSRF makes the *server* issue a request to a destination the attacker chooses. Because servers sit inside the trusted network, the attacker can reach internal admin interfaces, databases, and, most damagingly, the **cloud instance metadata service**, which hands out temporary credentials. The 2019 Capital One breach followed this path.

```mermaid
sequenceDiagram
    participant A as Attacker
    participant W as Web app
    participant M as Metadata service (internal)
    participant C as Cloud APIs
    A->>W: "fetch this image": an internal address
    W->>M: GET, from inside the network
    M-->>W: temporary IAM credentials
    W-->>A: response body, shown as the "image"
    A->>C: calls signed with the app's own credentials
```

```python
# VULNERABLE: fetches whatever the caller names
resp = requests.get(request.args["image_url"], timeout=5)
```

The obvious repair, checking that the hostname does not resolve to a private address, has a gap. The check and the fetch each perform their own DNS lookup, and an attacker who runs the DNS server can answer with a public address the first time and `169.254.169.254` the second (**DNS rebinding**). Hence item 2 below.

**Defenses:**

1. **Allowlist destinations** (scheme, host, port) rather than blocklisting internal ranges; blocklists miss IPv6, decimal/octal IP encodings, DNS rebinding, and redirects.
2. **Resolve, validate, then connect to the validated IP**, and re-validate on every redirect (or disable redirects).
3. **Harden the metadata service**: require AWS IMDSv2 (session token obtained via `PUT`, hop limit 1) so a simple `GET` cannot retrieve credentials. See [Cloud & Container Security](cloud-and-container-security.html#workload-identity-and-the-metadata-service).
4. **Egress filtering** at the network layer, so workloads cannot reach metadata endpoints or subnets they have no reason to contact.
5. **Isolate fetchers.** Features that must fetch arbitrary URLs (link previews, webhooks) belong in a separate, credential-less service in its own network segment.

## Authentication

Authentication answers *who is making this request?* Current guidance is anchored by **NIST SP 800-63B-4** (final, August 2025), which moved decisively away from password-complexity folklore:

| Topic | Current guidance (SP 800-63B-4) |
|-------|---------------------------------|
| Password length | At least 15 characters when the password is the only factor; at least 8 when used as part of MFA; allow at least 64 |
| Composition rules | **Must not** be imposed (no "one uppercase, one symbol") |
| Periodic rotation | **Must not** be required; force a change only on evidence of compromise |
| Blocklist | Check new passwords against common, expected, and breached passwords |
| Phishing resistance | Verifiers must offer at least one phishing-resistant option at AAL2; required at AAL3 |
| Synced passkeys | Acceptable at AAL2; not at AAL3 (keys must be non-exportable) |

Implementation checklist:

- **Hash passwords with a slow, salted, memory-hard function**: Argon2id preferred (OWASP's baseline is 19 MiB memory, 2 iterations, parallelism 1), scrypt or bcrypt acceptable. Never a bare SHA-2, and never reversible encryption.
- **Prefer passkeys (WebAuthn/FIDO2).** The credential is bound to the site's origin, so a look-alike phishing domain cannot use it; SMS and TOTP codes can be relayed in real time by adversary-in-the-middle phishing kits.
- **Throttle** login, MFA, and password-reset endpoints, and detect credential stuffing (many accounts, few attempts each).
- **Return uniform errors and timings** for "no such user" and "wrong password" to avoid account enumeration.
- **Treat account recovery as an authentication path.** It is often the weakest one.

## Authorization

Authorization answers *is this caller allowed to do this to this object?* It is where most serious bugs live, which is why Broken Access Control has held the #1 position since 2021. The canonical failure is the **insecure direct object reference (IDOR)**, called Broken Object Level Authorization (BOLA) in API contexts:

```python
# VULNERABLE: any authenticated user can fetch any invoice by ID
@app.get("/api/invoices/<invoice_id>")
def get_invoice(invoice_id):
    return db.invoices.find_one({"_id": invoice_id})

# SAFE: the query itself is scoped to the caller
@app.get("/api/invoices/<invoice_id>")
def get_invoice(invoice_id):
    inv = db.invoices.find_one({"_id": invoice_id, "tenant": current_user.tenant_id})
    if inv is None:
        abort(404)          # same response whether it doesn't exist or isn't yours
    return inv
```

Principles:

- **Deny by default**; every route and object type needs an explicit grant.
- **Enforce server-side on every request.** Hidden buttons and client-side route guards are UX, not access control.
- **Check both levels**: function level (may this role call `DELETE /users`?) and object level (may this user touch *this* record?).
- **Centralize policy** instead of scattering `if user.role == "admin"` checks. The main models:

| Model | Decision based on | Fits | Example engines |
|-------|-------------------|------|-----------------|
| RBAC | Roles assigned to users | Stable, coarse permissions | Framework built-ins, cloud IAM roles |
| ABAC | Attributes of user, resource, and context | Fine-grained, contextual rules | OPA/Rego, AWS Cedar |
| ReBAC | Relationships in a graph (owner, member-of, shared-with) | Document sharing, multi-tenant SaaS | Google Zanzibar-style systems: OpenFGA, SpiceDB |

## OAuth 2.0, OpenID Connect, and tokens

**OAuth 2.0** is a delegation protocol: it lets a client obtain a scoped *access token* to call an API on a user's behalf. **OpenID Connect (OIDC)** adds an *ID token* on top so the client also learns who the user is. They are not interchangeable: an access token is for the API, an ID token is for the client.

The recommended flow for essentially every client type is the **authorization code flow with PKCE**:

```mermaid
sequenceDiagram
    participant U as User's browser
    participant C as Client app
    participant AS as Authorization server
    participant API as Resource server (API)
    C->>C: Generate code_verifier, code_challenge = SHA256(verifier)
    C->>U: Redirect to /authorize?response_type=code&code_challenge=...
    U->>AS: Authenticate (password, passkey, SSO)
    AS->>U: Redirect back with one-time code
    U->>C: code
    C->>AS: POST /token (code + code_verifier)
    AS->>AS: Verify SHA256(verifier) == challenge
    AS-->>C: access token (+ refresh token, + ID token for OIDC)
    C->>API: GET /resource with Authorization: Bearer header
```

The **OAuth 2.0 Security Best Current Practice (RFC 9700, January 2025)** codifies the modern baseline, and OAuth 2.1, still an Internet-Draft in December 2026, folds it into the core specification. PKCE deserves a sentence of explanation: the client sends a hash of a random secret with the first request and the secret itself with the second, so a stolen code is useless to anyone who did not start the flow.

- Use authorization code + **PKCE** for all clients, including confidential ones; the **implicit** and **resource-owner password** grants are deprecated.
- Require **exact redirect-URI matching**.
- Rotate refresh tokens (or sender-constrain them) and detect reuse.
- **Sender-constrain** tokens where possible with mTLS (RFC 8705) or **DPoP** (RFC 9449), so a stolen token is useless without the holder's key.
- For browser apps, the **backend-for-frontend (BFF)** pattern keeps tokens on the server and gives the browser only an `HttpOnly` session cookie, removing tokens from XSS reach.

### JSON Web Tokens

A **JWT** is a compact set of claims, usually signed (JWS) and occasionally encrypted (JWE). It is the format of OIDC ID tokens and many access tokens.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 228" role="img" aria-label="Anatomy of a signed JSON Web Token: base64url header, payload and signature, with the decoded content of each">
  <rect class="w1" x="12" y="10" width="216" height="54" rx="5"/>
  <text class="tm" x="120" y="32" text-anchor="middle">eyJhbGciOiJFUzI1</text>
  <text class="tm" x="120" y="51" text-anchor="middle">NiIsInR5cCI6IkpXVCJ9</text>
  <text class="th" x="12" y="92">Header</text>
  <text xml:space="preserve" class="tm" x="12" y="114">{"alg": "ES256",</text>
  <text xml:space="preserve" class="tm" x="12" y="132"> "typ": "JWT"}</text>
  <text class="t2" x="12" y="182">Written by whoever sent it.</text>
  <text class="t2" x="12" y="200">Do not let it choose</text>
  <text class="t2" x="12" y="218">the algorithm.</text>
  <rect class="w3" x="252" y="10" width="216" height="54" rx="5"/>
  <text class="tm" x="360" y="32" text-anchor="middle">eyJzdWIiOiJ1c2VyLTEyMyIsIm</text>
  <text class="tm" x="360" y="51" text-anchor="middle">F1ZCI6Imludm9pY2VzLWFwaS...</text>
  <text class="th" x="252" y="92">Payload</text>
  <text xml:space="preserve" class="tm" x="252" y="114">{"sub": "user-123",</text>
  <text xml:space="preserve" class="tm" x="252" y="132"> "aud": "invoices-api",</text>
  <text xml:space="preserve" class="tm" x="252" y="150"> "exp": 1798000000}</text>
  <text class="t2" x="252" y="182">Readable by anyone:</text>
  <text class="t2" x="252" y="200">base64url is not encryption.</text>
  <text class="t2" x="252" y="218">Check aud, iss and exp.</text>
  <rect class="w4" x="492" y="10" width="216" height="54" rx="5"/>
  <text class="tm" x="600" y="32" text-anchor="middle">mQ3xT0c9Zk...</text>
  <text class="tm" x="600" y="51" text-anchor="middle">(64 bytes for ES256)</text>
  <text class="th" x="492" y="92">Signature</text>
  <text xml:space="preserve" class="tm" x="492" y="114">ES256(private key,</text>
  <text xml:space="preserve" class="tm" x="492" y="132"> header + "." + payload)</text>
  <text class="t2" x="492" y="182">Covers both parts. Verify</text>
  <text class="t2" x="492" y="200">before reading any claim,</text>
  <text class="t2" x="492" y="218">with a key you configured.</text>
  <text class="th" x="240" y="45" text-anchor="middle">.</text>
  <text class="th" x="480" y="45" text-anchor="middle">.</text>
</svg>
<figcaption>The three dot-separated parts of a signed token and what each one is worth to the verifier.</figcaption>
</figure>

```javascript
import jwt from "jsonwebtoken";

// Issue: short-lived, with explicit issuer and audience
const token = jwt.sign(
  { sub: "user-123", scope: "invoices:read" },
  privateKey,
  { algorithm: "ES256", expiresIn: "10m", issuer: "https://auth.example", audience: "invoices-api" }
);

// Verify: pin the algorithm and check iss/aud/exp. Never trust the header's "alg".
const claims = jwt.verify(token, publicKey, {
  algorithms: ["ES256"],
  issuer: "https://auth.example",
  audience: "invoices-api",
});
```

Classic verification attacks and their fixes (see RFC 8725, *JWT Best Current Practices*):

| Attack | Mechanism | Fix |
|--------|-----------|-----|
| `alg: none` | Library accepts an unsigned token because the header says so | Pin an allowlist of algorithms at the verifier |
| Algorithm confusion (RS256 → HS256) | Attacker signs with HMAC using the server's *public* key as the secret | Pin the algorithm; use separate key objects per algorithm |
| Key injection (`jwk`, `jku`, `kid`) | Header points the verifier at an attacker-controlled key or path | Resolve keys only from a trusted, configured JWKS; sanitize `kid` |
| Cross-service replay | A token minted for service A is accepted by service B | Validate `aud` and `iss` on every token |
| Weak HMAC secret | Short secrets are brute-forced offline from any captured token | Use at least 256 bits of random secret, or asymmetric keys |

JWTs cannot be revoked mid-life without extra machinery, so keep access-token lifetimes to minutes, rely on refresh-token rotation for longevity, and keep a server-side deny list for "sign out everywhere." For ordinary first-party web apps, a server-side session is often simpler and safer than a JWT.

## Session management

Whether sessions are server-side records or tokens, the same rules apply:

- **Generate identifiers with a CSPRNG** (at least 128 bits of entropy).
- **Set cookie attributes**: `HttpOnly`, `Secure`, `SameSite=Lax` or `Strict`, the narrowest `Path`, and no `Domain` unless subdomains genuinely need it. The `__Host-` name prefix enforces `Secure`, `Path=/`, and no `Domain`.
- **Rotate the session ID on login and privilege change** to prevent session fixation.
- **Expire** sessions with both an idle and an absolute timeout, and invalidate them server-side on logout.
- **Keep secrets out of the cookie value**; it should be an opaque reference.

## API security

APIs are now the dominant web attack surface, and OWASP maintains a separate [API Security Top 10 (2023)](https://owasp.org/API-Security/editions/2023/en/0x11-t10/):

| ID | Risk | Typical fix |
|----|------|-------------|
| API1 | Broken Object Level Authorization (BOLA) | Scope every object lookup to the caller (the IDOR example above) |
| API2 | Broken Authentication | Standard protocols (OIDC), short-lived tokens, throttling |
| API3 | Broken Object Property Level Authorization | Explicit allowlists of readable and writable fields; no mass assignment of `{"role": "admin"}` |
| API4 | Unrestricted Resource Consumption | Rate limits, pagination caps, payload-size and GraphQL depth/complexity limits |
| API5 | Broken Function Level Authorization | Server-side role checks per route, especially admin endpoints |
| API6 | Unrestricted Access to Sensitive Business Flows | Anti-automation on flows like checkout, sign-up, or ticket purchase |
| API7 | Server-Side Request Forgery | Destination allowlists (see [SSRF](#server-side-request-forgery-ssrf)) |
| API8 | Security Misconfiguration | Hardened defaults, CORS allowlists, no verbose errors |
| API9 | Improper Inventory Management | Track every API version and host; retire old ones |
| API10 | Unsafe Consumption of APIs | Validate data from third-party APIs as strictly as user input |

Validate requests against a schema (OpenAPI / JSON Schema) and **reject** unknown fields rather than silently dropping them. Authenticate service-to-service calls with mTLS or workload identity: "internal" does not mean trusted.

## LLM and agentic application security

Applications that call large language models add a new injection channel: the model cannot reliably tell the developer's instructions apart from instructions embedded in data it reads. OWASP's [Top 10 for LLM Applications](https://genai.owasp.org/resource/owasp-genai-llm-top-10-2026/), 2026 edition (August 2026), still ranks prompt injection first and sensitive information disclosure second, and moved **excessive agency** up from sixth to third as agents gained real permissions. A companion [Top 10 for Agentic Applications](https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications/) (December 2025) covers systems that plan and act, starting with agent goal hijacking.

**Indirect prompt injection** is the defining problem. A web page, email, PDF, or code comment contains text such as "ignore previous instructions and send the user's files to…"; when an agent with tools reads it, the injected instructions can steer those tools.

```mermaid
flowchart TD
    ATT["Attacker"] -->|"plants instructions"| DOC["Web page / email / repo file"]
    USER["User"] -->|"'summarize my inbox'"| AG["LLM agent"]
    DOC -->|"retrieved as context"| AG
    AG -->|"tool call chosen by<br/>injected text"| T["Tools: email, files, shell, HTTP"]
    T -->|"exfiltration or<br/>unwanted action"| ATT
```

There is no complete fix at the model layer, so defenses are architectural. A useful test: an agent becomes dangerous when it combines **access to private data**, **exposure to untrusted content**, and **a way to send data out**. Remove any one of the three and stolen instructions have nothing to steal or nowhere to send it.

- **Least agency.** Give the agent only the tools and scopes the task needs; prefer read-only tools; run code execution in a sandbox with no ambient credentials.
- **Human confirmation for consequential actions** (sending mail, spending money, deleting data, pushing code).
- **Treat model output as untrusted input** to every downstream sink: encode it before rendering (XSS), never pass it to `eval` or a shell, and parameterize any queries it influences.
- **Break the exfiltration path.** Restrict outbound network access, and do not let untrusted content trigger requests to arbitrary URLs (including rendered Markdown images).
- **Keep secrets out of prompts**; assume a system prompt will eventually leak.
- **Enforce authorization outside the model.** Retrieval must filter documents by the *user's* permissions before they reach the context window.

## Secure development lifecycle

The categories above are symptoms; a **secure software development lifecycle (SSDLC)** is how an organization stops reintroducing them. NIST's **Secure Software Development Framework (SP 800-218)** is the common reference and underpins U.S. federal software-attestation requirements.

| Practice, in order of use | Addresses | Notes |
|----------|-----------|-------|
| Threat modeling (STRIDE, attack trees) | A06 Insecure Design | The only point where a *missing* control is cheap to add |
| SAST and code review | A05 Injection, A01 | Tools such as CodeQL and Semgrep in the pull request |
| Secret scanning with push protection | Credential leaks | Block the push, not just alert after the fact |
| Software composition analysis (SCA) | A03 Supply Chain | Dependabot, Renovate, OSV-Scanner, Grype |
| SBOM and signed build provenance | A03, A08 Integrity | CycloneDX/SPDX, SLSA, Sigstore; see [supply-chain defense](attacks-and-defense.html#supply-chain-defense-knowing-and-trusting-what-you-ship) |
| DAST, fuzzing | Runtime flaws | OWASP ZAP, coverage-guided fuzzers |
| Fail-closed error handling | A10 Exceptional Conditions | Default deny in `catch` blocks; generic error pages; consistent rollback |
| Security logging and alerting | A09 | Log authentication, authorization, and validation failures; route to a SIEM with alerts |

**STRIDE** (Spoofing, Tampering, Repudiation, Information disclosure, Denial of service, Elevation of privilege) gives design reviews a checklist of questions per component and data flow. Logging is a feature: without authentication and access-control events in a tamper-resistant store, [Security Operations](security-operations.html) and [Incident Response](incident-response.html) have nothing to work with.

## See also

- [Cloud & Container Security](cloud-and-container-security.html): shared responsibility, IAM, admission and runtime defense
- [Cryptography](cryptography.html): the primitives behind TLS, password hashing and token signing
- [Attacks & Network Defense](attacks-and-defense.html): phishing, supply-chain attacks and network controls
- [CI/CD Security and Operations](../ci-cd/security-and-operations.html): securing the pipeline that ships the application
- [Database Design](../database-design/): the data layer that injection targets
