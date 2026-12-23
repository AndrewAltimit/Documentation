---
layout: docs
title: "Cybersecurity: Cryptography"
description: "Which algorithm to use, how it fails, and what changed recently: authenticated encryption, password hashing, TLS 1.3, certificates and the post-quantum migration."
permalink: /docs/technology/cybersecurity/cryptography.html
---

Most other security controls rest on cryptography, and most cryptographic failures come from using a sound algorithm the wrong way. This page covers the working primitives, how TLS 1.3 and the Web PKI combine them, the move to post-quantum algorithms, and the arithmetic behind RSA, elliptic curves and secret sharing. Two interactive figures let you break things safely. For definitions and proofs, see [Advanced Cryptography](../../advanced/cryptography/).

## The Primitives at a Glance

Real systems combine a small set of primitives, each of which does one job. The usual mistake is to use one where another was needed: encrypting without authenticating, or hashing passwords with a fast hash.

| Primitive | Guarantees | Current recommendation | Avoid |
|-----------|-----------|------------------------|-------|
| Authenticated encryption (AEAD) | Confidentiality + integrity | AES-256-GCM, ChaCha20-Poly1305 | ECB mode; CBC without a MAC; RC4, 3DES |
| Cryptographic hash | Collision/preimage resistance | SHA-256/384, SHA-3, BLAKE2/BLAKE3 | MD5, SHA-1 |
| Message authentication code | Integrity + authenticity (shared key) | HMAC-SHA-256, KMAC, Poly1305 (inside AEAD) | `hash(key + message)` (length extension) |
| Password hashing | Slow, memory-hard verification | Argon2id, scrypt, bcrypt | Any fast hash, even salted |
| Key derivation | Derive several keys from one strong secret | HKDF | Ad hoc hashing |
| Key exchange / KEM | Establish a shared secret | X25519; hybrid X25519MLKEM768 | Static RSA key transport; finite-field DH under 2048 bits |
| Digital signature | Authenticity anyone can verify | Ed25519, ECDSA P-256, RSA-PSS; ML-DSA for PQ | RSA PKCS#1 v1.5 for new designs; DSA |
| Random number generation | Unpredictable keys and nonces | OS CSPRNG (`getrandom`, `secrets`, `os.urandom`) | `random`, `Math.random`, time-seeded PRNGs |

> **Do not design your own.** Use a vetted high-level library (libsodium, Google Tink, the Python `cryptography` package, Go's `crypto/*`) and prefer its misuse-resistant interfaces to raw primitives.
{: .key }

## Symmetric Encryption

Symmetric ciphers use one secret key for both encryption and decryption. They are fast (AES runs at many GB/s with the AES-NI or ARMv8 crypto instructions) and carry almost all bulk data; public-key cryptography is used only to agree on or transport the symmetric key.

### Authenticated Encryption (AEAD)

A cipher alone hides a message but does not protect it from change: in many modes an attacker who flips a ciphertext bit flips the same plaintext bit, and servers that react differently to bad padding have repeatedly leaked whole messages through **padding oracles**. Modern designs therefore use **AEAD** (authenticated encryption with associated data), which encrypts and authenticates in one operation and refuses to decrypt anything that has been modified. The "associated data" is authenticated but not encrypted. It is typically a header, record number, or user ID that ties the ciphertext to its context, so that a valid ciphertext cannot be moved to another record.

```python
import os
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

key = AESGCM.generate_key(bit_length=256)
aead = AESGCM(key)

nonce = os.urandom(12)                  # 96-bit nonce: MUST be unique per key
header = b"user-id=42"                  # authenticated, not encrypted
ciphertext = aead.encrypt(nonce, b"Meet me at midnight", header)

# Decryption verifies the tag first; any tampering raises InvalidTag
plaintext = aead.decrypt(nonce, ciphertext, header)
```

The one rule AES-GCM does not forgive is **nonce reuse**. Encrypting two messages under the same key and nonce leaks their XOR and lets an attacker recover the authentication key and forge messages. Random 96-bit nonces are safe for roughly $2^{32}$ messages per key; beyond that, use a counter nonce, rotate keys, or choose a nonce-misuse-resistant mode such as **AES-GCM-SIV** (RFC 8452). **ChaCha20-Poly1305** (RFC 8439) is the standard alternative on CPUs without AES hardware, where software AES is both slow and prone to cache-timing leaks; **XChaCha20-Poly1305** extends the nonce to 192 bits so random nonces are always safe.

Some wrappers remove the nonce from your hands: the `cryptography` package's `Fernet` format (AES-128-CBC with HMAC-SHA-256) generates its IV internally and suits "encrypt this blob". libsodium's `secretbox` takes a 192-bit nonce from the caller, large enough to fill from `randombytes_buf` every time.

### Block Cipher Modes

AES encrypts exactly 16 bytes. A **mode** says how to use it on anything longer, and the choice matters more than the key size. The lab below runs real AES-128 on a picture, four bytes per pixel, so one block covers four pixels.

{% include lab.html id="block-cipher-modes" title="One cipher, three modes" caption="Start with ECB: AES is unbroken here, yet the picture is readable, because equal blocks give equal ciphertext. Change some pixels by a single brightness level (noise) and the outline fades, although ECB is no safer than before. Then change the view. Without a tag, every mode decrypts altered data without complaint, and CTR lets the attacker choose the change. With a repeated IV, CTR leaks both pictures at once." %}

CTR's behavior under tampering and nonce reuse is exactly what GCM inherits if its tag is ignored or its nonce repeats, since GCM is CTR plus an authentication tag.

| Mode | Authenticated | Parallelizable | Notes |
|------|---------------|----------------|-------|
| ECB | No | Yes | Identical blocks give identical ciphertext, which leaks structure. Do not use for data. |
| CBC | No | Decrypt only | Needs a random IV and a separate MAC (encrypt-then-MAC); padding-oracle history |
| CTR | No | Yes | Turns a block cipher into a stream cipher; needs a MAC |
| GCM | Yes | Yes | CTR + GHASH; the default AEAD in TLS; catastrophic on nonce reuse |
| GCM-SIV | Yes | Partly | Nonce reuse only reveals whether two messages were identical |
| XTS | No | Yes | Disk encryption (sector-addressed, no room for a tag) |

### Key Sizes and Quantum Computers

AES-128 provides 128-bit security against classical attack. Grover's algorithm gives a quantum computer only a square-root speed-up on key search, and it parallelizes poorly, so NIST continues to treat AES-128 as acceptable; AES-256 is the conservative choice for long-lived data and is required by the NSA's CNSA 2.0 suite.

## Hashing, MACs, and Password Storage

A cryptographic hash maps any input to a fixed-size digest such that finding a collision (two inputs with the same digest) or a preimage (an input for a given digest) is infeasible. Hashes underpin signatures, integrity checks, commitments, and forensic evidence handling.

- **MD5** and **SHA-1** are broken for collision resistance. The 2017 SHAttered attack produced two different PDFs with the same SHA-1 hash, and chosen-prefix collisions followed in 2020. NIST will disallow SHA-1 in validated modules after 2030.
- **SHA-2** (SHA-256, SHA-384, SHA-512) is the workhorse and remains secure. Its Merkle–Damgård construction is vulnerable to **length extension**, which is why a hash-based MAC should be HMAC rather than `SHA256(key || message)`.
- **SHA-3** (Keccak, FIPS 202) uses a different sponge construction and is immune to length extension; its XOFs SHAKE128/256 appear throughout the post-quantum standards.
- **BLAKE2** and **BLAKE3** are fast, secure non-NIST alternatives widely used in software (e.g. WireGuard, content-addressed storage).

### Password Hashing

Password databases are stolen routinely, so the stored value must make offline guessing expensive. SHA-256 was designed to be fast, which is the wrong property here.

<figure class="fig">
<svg viewBox="0 0 760 244" role="img" aria-label="Bar chart on a log time axis of the time for one GPU to try every eight character lowercase and digit password under five hash functions">
  <path class="grid" d="M190.0 14V214"/>
  <text class="t2" x="190" y="234" text-anchor="middle">1 s</text>
  <path class="grid" d="M278.9 14V214"/>
  <text class="t2" x="278.908" y="234" text-anchor="middle">1 min</text>
  <path class="grid" d="M367.8 14V214"/>
  <text class="t2" x="367.815" y="234" text-anchor="middle">1 h</text>
  <path class="grid" d="M436.8 14V214"/>
  <text class="t2" x="436.826" y="234" text-anchor="middle">1 day</text>
  <path class="grid" d="M511.0 14V214"/>
  <text class="t2" x="510.969" y="234" text-anchor="middle">1 month</text>
  <path class="grid" d="M565.0 14V214"/>
  <text class="t2" x="564.957" y="234" text-anchor="middle">1 year</text>
  <path class="grid" d="M665.0 14V214"/>
  <text class="t2" x="664.957" y="234" text-anchor="middle">100 years</text>
  <text x="180" y="41" text-anchor="end">NTLM (unsalted MD4)</text>
  <rect class="w2" x="190" y="22" width="45.9407" height="26" rx="3"/>
  <text class="th" x="243.941" y="40">8 s</text>
  <text x="180" y="79" text-anchor="end">SHA-256</text>
  <rect class="w2" x="190" y="60" width="100.411" height="26" rx="3"/>
  <text class="th" x="298.411" y="78">102 s</text>
  <text x="180" y="117" text-anchor="end">bcrypt, cost 5</text>
  <rect class="w1" x="190" y="98" width="348.32" height="26" rx="3"/>
  <text class="th" x="546.32" y="116">107 days</text>
  <text x="180" y="155" text-anchor="end">bcrypt, cost 10</text>
  <rect class="w1" x="190" y="136" width="423.578" height="26" rx="3"/>
  <text class="th" x="621.578" y="154">9 years</text>
  <text x="180" y="193" text-anchor="end">bcrypt, cost 12</text>
  <rect class="w1" x="190" y="174" width="453.681" height="26" rx="3"/>
  <text class="th" x="651.681" y="192">38 years</text>
</svg>
<figcaption>Time for one RTX 5090 to try all 36<sup>8</sup> (2.8 trillion) random eight-character passwords of lowercase letters and digits, on a logarithmic axis. Computed from published Hashcat benchmarks (340 GH/s NTLM, 27.7 GH/s SHA-256, 304.8 kH/s bcrypt at cost 5; each cost step halves the bcrypt rate). Passwords chosen by people fall far sooner, because attackers try likely ones first.</figcaption>
</figure>

A **salt**, a random value stored with each hash, defeats precomputed tables and stops one guess from being tested against every account. It does not slow an attacker who targets a single account. That takes a function that is deliberately **slow**, and preferably **memory-hard**: if each guess needs tens of megabytes, a GPU with thousands of cores runs out of memory bandwidth long before it runs out of cores.

The OWASP Password Storage Cheat Sheet recommends, in order of preference:

| Algorithm | Minimum parameters (OWASP) | Notes |
|-----------|----------------------------|-------|
| **Argon2id** | 19 MiB memory, 2 iterations, parallelism 1 | Winner of the 2015 Password Hashing Competition; RFC 9106 |
| **scrypt** | $N = 2^{17}$, $r = 8$, $p = 1$ | Memory-hard; older and widely available |
| **bcrypt** | Cost factor 10 or more | For legacy systems; input limit of 72 bytes; not memory-hard |
| **PBKDF2-HMAC-SHA-256** | 600,000 iterations | Only when FIPS 140 validation is required |

```python
from argon2 import PasswordHasher          # pip install argon2-cffi
from argon2.exceptions import VerifyMismatchError

ph = PasswordHasher()                       # Argon2id, RFC 9106 low-memory profile (64 MiB)

stored = ph.hash("correct horse battery staple")
# '$argon2id$v=19$m=65536,t=3,p=4$<salt>$<hash>': salt and parameters are embedded

def login(stored_hash: str, attempt: str) -> bool:
    try:
        ph.verify(stored_hash, attempt)     # constant-time comparison
    except VerifyMismatchError:
        return False
    if ph.check_needs_rehash(stored_hash):  # parameters raised since this hash was made
        ...                                 # re-hash `attempt` and update the stored value
    return True
```

Because the salt and cost are stored in the hash string, you can raise the cost over time and upgrade each user at their next login. Benchmark on your own servers: a few hundred milliseconds per login is common, and the login endpoint needs a rate limit so that the hashing itself cannot be used to exhaust it.

## Public-Key Cryptography

Symmetric encryption leaves one problem unsolved: two parties who have never met need a shared key, and sending it over the network exposes it. Public-key (asymmetric) cryptography, introduced by Diffie and Hellman in 1976 and made practical by Rivest, Shamir, and Adleman in 1977, solves it with key pairs whose public half can be published freely.

Public-key primitives are used for two purposes, never for bulk data:

- **Key establishment**: agreeing on a symmetric key (Diffie–Hellman, or a key encapsulation mechanism).
- **Digital signatures**: proving who produced a message (certificates, software updates, Git commits, JWTs).

### Diffie–Hellman Key Exchange

Each party combines its own private number with the other's public number, and both arrive at the same secret. With the tiny public values $p = 23$, $g = 5$:

- Alice picks $a = 6$ and sends $A = 5^6 \bmod 23 = 8$.
- Bob picks $b = 15$ and sends $B = 5^{15} \bmod 23 = 19$.
- Alice computes $19^6 \bmod 23 = 2$. Bob computes $8^{15} \bmod 23 = 2$. Both hold $g^{ab}$.

An eavesdropper has 5, 23, 8 and 19, and must find which exponent of 5 gives 8. Computing a power takes about $\log_2 a$ steps by repeated squaring. Undoing it, the **discrete logarithm**, has no comparable shortcut.

{% include lab.html id="diffie-hellman" title="Diffie–Hellman with an attacker on the wire" caption="Eve tries exponents in order until one matches Alice's public value. The points she passes show no trend to follow, so nothing tells her she is getting closer. Raise p and compare the two work figures: Alice's grows with the number of digits, Eve's with the number itself. Then switch to Mallory, who solves nothing at all and still reads everything." %}

Real groups make Eve's side hopeless: X25519 needs about $2^{126}$ operations with the best generic method. (For primes, smarter algorithms than Eve's exist, which is why finite-field groups need 2048 bits or more.)

Mallory is a different problem. Plain Diffie–Hellman does not say *who* is on the other end, so real protocols **sign** the exchange; TLS signs the handshake transcript with the server's certificate key. Using fresh **ephemeral** keys for every session adds **forward secrecy**: stealing the signing key later does not decrypt past sessions.

### RSA, Elliptic Curves, and Key Sizes

**RSA** rests on the difficulty of factoring $n = pq$. **Elliptic-curve cryptography (ECC)** rests on the elliptic-curve discrete logarithm problem: given points $P$ and $Q = kP$, find $k$. The best known attacks on ECC are fully exponential, while factoring has sub-exponential algorithms (the general number field sieve), so ECC reaches the same security with far smaller keys and faster operations.

| Security strength (bits) | Symmetric | RSA / finite-field DH modulus | ECC key | Status (NIST SP 800-57) |
|--------------------------|-----------|-------------------------------|---------|--------------------------|
| 80 | 2TDEA | 1024 | 160 | Disallowed |
| 112 | 3TDEA (encryption disallowed since 2024) | 2048 | 224 | Minimum acceptable today |
| 128 | AES-128 | 3072 | 256 (P-256, Curve25519) | Recommended |
| 192 | AES-192 | 7680 | 384 (P-384) | High assurance |
| 256 | AES-256 | 15360 | 512+ (P-521) | High assurance |

In practice:

- **Curve25519 / Ed25519** (RFC 7748, RFC 8032) are the modern defaults for key exchange (X25519) and signatures (Ed25519): fast, constant-time by design, and free of the invalid-curve and bad-randomness pitfalls of older ECDSA implementations.
- **ECDSA with P-256** remains ubiquitous in the Web PKI and hardware tokens. Its signatures need a unique secret nonce per signature. Reusing one (as in the 2010 PlayStation 3 key leak) reveals the private key, so implementations should derive nonces deterministically (RFC 6979).
- **RSA** is still the most common certificate key type. Use at least 2048-bit keys, 3072-bit for 128-bit strength, **OAEP** padding for encryption and **PSS** for signatures. "Textbook" RSA without padding is deterministic and malleable, and PKCS#1 v1.5 encryption padding is the source of the Bleichenbacher oracle family (ROBOT, 2017).

Both RSA and ECC fall to Shor's algorithm on a large quantum computer; see [the quantum threat](#the-quantum-threat-why-we-need-new-cryptography).

### Hybrid Encryption and KEMs

Public-key operations are slow and can only process short inputs, so everything that "encrypts with a public key" is really **hybrid**: a public-key step establishes a random symmetric key, and an AEAD encrypts the data. Modern designs express the public-key step as a **key encapsulation mechanism (KEM)** — `Encaps(pk)` returns a shared secret and a ciphertext, `Decaps(sk, ct)` recovers the secret — which is also the interface of the post-quantum ML-KEM. **HPKE** (Hybrid Public Key Encryption, RFC 9180) standardizes this pattern and is used by Encrypted Client Hello and Messaging Layer Security (MLS, RFC 9420).

## TLS in Practice

**TLS (Transport Layer Security)** is where these primitives come together into a negotiated, authenticated, forward-secret channel; it secures HTTPS, most API traffic, SMTP between mail servers, and service-mesh traffic. TLS 1.3 is the current version, published in 2018 as RFC 8446 and reissued with clarifications as RFC 9846 in July 2026 (same version number, compatible on the wire). TLS 1.2 remains widely deployed and acceptable with modern cipher suites, though it receives no new features, while SSL 3.0, TLS 1.0, and TLS 1.1 are formally deprecated (RFC 8996).

### The TLS 1.3 Handshake

TLS 1.2 needed two round trips before application data could flow. TLS 1.3 needs one, because the client no longer waits to be told which key-exchange group to use: it *guesses*, sending an ephemeral public key (a "key share") for its preferred group in the first message. If the server accepts that group, both sides can derive keys immediately; if not, the server sends a `HelloRetryRequest` and the handshake costs an extra round trip.

<figure class="fig fig--wide">
<svg viewBox="0 0 710 456" role="img" aria-label="Three time-space diagrams comparing the round trips of TLS 1.2 over TCP, TLS 1.3 over TCP and TLS 1.3 inside QUIC">
  <defs><marker id="tls-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="105" y="18" text-anchor="middle">TLS 1.2 over TCP</text>
  <text class="t2" x="20" y="40" text-anchor="middle">client</text>
  <text class="t2" x="190" y="40" text-anchor="middle">server</text>
  <path class="axis" d="M20 48V394"/>
  <path class="axis" d="M190 48V394"/>
  <path class="edge dash" d="M23 54L186 95"/>
  <g transform="translate(105 66.5) rotate(13.6)"><text class="t2" x="0" y="0" text-anchor="middle">SYN</text></g>
  <path class="edge dash" d="M187 95L24 136"/>
  <g transform="translate(105 107.5) rotate(-13.6)"><text class="t2" x="0" y="0" text-anchor="middle">SYN-ACK</text></g>
  <path class="s2" d="M23 136L186 177"/>
  <g transform="translate(105 148.5) rotate(13.6)"><text class="t2" x="0" y="0" text-anchor="middle">ClientHello</text></g>
  <path class="s2" d="M187 177L24 218"/>
  <g transform="translate(105 189.5) rotate(-13.6)"><text class="t2" x="0" y="0" text-anchor="middle">cert, key share</text></g>
  <path class="s2" d="M23 218L186 259"/>
  <g transform="translate(105 230.5) rotate(13.6)"><text class="t2" x="0" y="0" text-anchor="middle">key share, Finished</text></g>
  <path class="s2" d="M187 259L24 300"/>
  <g transform="translate(105 271.5) rotate(-13.6)"><text class="t2" x="0" y="0" text-anchor="middle">Finished</text></g>
  <path class="s3" d="M23 300L186 341"/>
  <g transform="translate(105 312.5) rotate(13.6)"><text class="t2" x="0" y="0" text-anchor="middle">request</text></g>
  <path class="s3" d="M187 341L24 382"/>
  <g transform="translate(105 353.5) rotate(-13.6)"><text class="t2" x="0" y="0" text-anchor="middle">response</text></g>
  <text class="th" x="105" y="418" text-anchor="middle">first response byte: 4 round trips</text>
  <text class="th" x="350" y="18" text-anchor="middle">TLS 1.3 over TCP</text>
  <text class="t2" x="265" y="40" text-anchor="middle">client</text>
  <text class="t2" x="435" y="40" text-anchor="middle">server</text>
  <path class="axis" d="M265 48V394"/>
  <path class="axis" d="M435 48V394"/>
  <path class="edge dash" d="M268 54L431 95"/>
  <g transform="translate(350 66.5) rotate(13.6)"><text class="t2" x="0" y="0" text-anchor="middle">SYN</text></g>
  <path class="edge dash" d="M432 95L269 136"/>
  <g transform="translate(350 107.5) rotate(-13.6)"><text class="t2" x="0" y="0" text-anchor="middle">SYN-ACK</text></g>
  <path class="s2" d="M268 136L431 177"/>
  <g transform="translate(350 148.5) rotate(13.6)"><text class="t2" x="0" y="0" text-anchor="middle">Hello + key share</text></g>
  <path class="s1" d="M432 177L269 218"/>
  <g transform="translate(350 189.5) rotate(-13.6)"><text class="t2" x="0" y="0" text-anchor="middle">key share, {cert}</text></g>
  <path class="s3" d="M268 218L431 259"/>
  <g transform="translate(350 230.5) rotate(13.6)"><text class="t2" x="0" y="0" text-anchor="middle">{Finished}, request</text></g>
  <path class="s3" d="M432 259L269 300"/>
  <g transform="translate(350 271.5) rotate(-13.6)"><text class="t2" x="0" y="0" text-anchor="middle">response</text></g>
  <text class="th" x="350" y="418" text-anchor="middle">first response byte: 3 round trips</text>
  <text class="th" x="595" y="18" text-anchor="middle">TLS 1.3 in QUIC</text>
  <text class="t2" x="510" y="40" text-anchor="middle">client</text>
  <text class="t2" x="680" y="40" text-anchor="middle">server</text>
  <path class="axis" d="M510 48V394"/>
  <path class="axis" d="M680 48V394"/>
  <path class="s2" d="M513 54L676 95"/>
  <g transform="translate(595 66.5) rotate(13.6)"><text class="t2" x="0" y="0" text-anchor="middle">Hello + key share</text></g>
  <path class="s1" d="M677 95L514 136"/>
  <g transform="translate(595 107.5) rotate(-13.6)"><text class="t2" x="0" y="0" text-anchor="middle">key share, {cert}</text></g>
  <path class="s3" d="M513 136L676 177"/>
  <g transform="translate(595 148.5) rotate(13.6)"><text class="t2" x="0" y="0" text-anchor="middle">{Finished}, request</text></g>
  <path class="s3" d="M677 177L514 218"/>
  <g transform="translate(595 189.5) rotate(-13.6)"><text class="t2" x="0" y="0" text-anchor="middle">response</text></g>
  <text class="th" x="595" y="418" text-anchor="middle">first response byte: 2 round trips</text>
  <path class="edge dash" d="M10 442h26"/>
  <text class="t2" x="42" y="446">transport setup</text>
  <path class="s2" d="M160 442h26"/>
  <text class="t2" x="192" y="446">handshake, mostly clear</text>
  <path class="s1" d="M330 442h26"/>
  <text class="t2" x="362" y="446">handshake, mostly encrypted</text>
  <path class="s3" d="M556 442h26"/>
  <text class="t2" x="588" y="446">application data</text>
</svg>
<figcaption>Time runs downward, to scale: each slanted line is half a round trip. Braces mark encrypted messages. On a 100 ms mobile path, moving from TLS 1.2 to 1.3 saves 100 ms on every new connection, and the server certificate stops being visible to the network.</figcaption>
</figure>

In order, a full TLS 1.3 handshake is:

1. **ClientHello**: versions, cipher suites, a key share (usually X25519MLKEM768), signature algorithms and the server name.
2. **ServerHello**: the chosen suite and the server's key share. Both sides now derive handshake keys with HKDF, and everything after this point is encrypted.
3. **Certificate, CertificateVerify, Finished**: the server's identity, a signature over the whole transcript so far, and a MAC over it. The signature is what defeats Mallory.
4. **Client Finished**, sent together with the first request.

The one name still visible is the server name (SNI) in the `ClientHello`. That leak is closed by **Encrypted Client Hello (ECH)**, published as RFC 9849 in March 2026. ECH encrypts the real `ClientHello` under a public key the server publishes in its DNS `HTTPS` record (RFC 9460), leaving only a shared, innocuous outer name visible. Chrome and Firefox have supported ECH since 2023, and OpenSSL gained it in version 4.0 (April 2026).

| Area | TLS 1.2 | TLS 1.3 |
|------|---------|---------|
| Handshake latency | 2-RTT | 1-RTT (0-RTT on resumption) |
| Forward secrecy | Optional (static-RSA key transport allowed) | Mandatory (ephemeral (EC)DHE or hybrid KEM only) |
| Bulk ciphers | CBC, 3DES, AEAD (RC4 until banned in 2015) | AEAD only |
| Renegotiation | Yes (source of attacks) | Removed (replaced by key update) |
| Compression | Allowed (enabled CRIME) | Removed |
| Certificate privacy | Sent in cleartext | Encrypted |
| Downgrade protection | Weak | Signed transcript plus a sentinel in `ServerHello.random` |

Removing static-RSA key transport is the most important change. Under TLS 1.2 anyone who later obtained the server's private key could decrypt *recorded* traffic; under TLS 1.3 each session key comes from ephemeral values, so forward secrecy is the default. (Resumption with a bare pre-shared key, without a fresh key share, is the exception.)

> **0-RTT data can be replayed.** A resuming client can send data in its first flight, encrypted under a pre-shared key from an earlier session. An attacker can capture and resend it, so accept it only for requests that are safe to repeat: a `GET`, never a `POST` that moves money.
{: .warning }

### Cipher Suites and Key-Exchange Groups

A TLS 1.2 cipher suite bundled four choices into one name; TLS 1.3 names only the AEAD cipher and the hash used by HKDF, and negotiates the key-exchange group and signature algorithm in separate extensions.

<figure class="fig fig--small">
<svg viewBox="0 0 560 140" role="img" aria-label="The parts of a TLS 1.2 and a TLS 1.3 cipher suite name">
  <text class="th" x="0" y="27">TLS 1.2</text>
  <rect class="box" x="64" y="6" width="36.6" height="32" rx="3"/>
  <text class="tm" x="82.3" y="27" text-anchor="middle">TLS</text>
  <rect class="w1" x="106.6" y="6" width="53" height="32" rx="3"/>
  <text class="tm" x="133.1" y="27" text-anchor="middle">ECDHE</text>
  <text class="t2" x="127" y="56" text-anchor="middle">exchange</text>
  <rect class="w4" x="165.6" y="6" width="36.6" height="32" rx="3"/>
  <text class="tm" x="183.9" y="27" text-anchor="middle">RSA</text>
  <text class="t2" x="189" y="56" text-anchor="middle">signature</text>
  <rect class="box" x="208.2" y="6" width="44.8" height="32" rx="3"/>
  <text class="tm" x="230.6" y="27" text-anchor="middle">WITH</text>
  <rect class="w3" x="259" y="6" width="102.2" height="32" rx="3"/>
  <text class="tm" x="310.1" y="27" text-anchor="middle">AES_128_GCM</text>
  <text class="t2" x="310.1" y="56" text-anchor="middle">bulk cipher</text>
  <rect class="w5" x="367.2" y="6" width="61.2" height="32" rx="3"/>
  <text class="tm" x="397.8" y="27" text-anchor="middle">SHA256</text>
  <text class="t2" x="397.8" y="56" text-anchor="middle">key derivation</text>
  <text class="th" x="0" y="103">TLS 1.3</text>
  <rect class="box" x="64" y="82" width="36.6" height="32" rx="3"/>
  <text class="tm" x="82.3" y="103" text-anchor="middle">TLS</text>
  <rect class="w3" x="106.6" y="82" width="102.2" height="32" rx="3"/>
  <text class="tm" x="157.7" y="103" text-anchor="middle">AES_128_GCM</text>
  <text class="t2" x="157.7" y="132" text-anchor="middle">bulk cipher</text>
  <rect class="w5" x="214.8" y="82" width="61.2" height="32" rx="3"/>
  <text class="tm" x="245.4" y="103" text-anchor="middle">SHA256</text>
  <text class="t2" x="245.4" y="132" text-anchor="middle">key derivation</text>
  <text class="t2" x="330" y="103">key exchange and signature are</text>
  <text class="t2" x="330" y="121">negotiated separately</text>
</svg>
<figcaption>The same algorithms, named in each version. Splitting the choices apart is why TLS 1.3 needs five suites instead of hundreds.</figcaption>
</figure>

TLS 1.3 defines five suites: `TLS_AES_128_GCM_SHA256` (mandatory to implement), `TLS_AES_256_GCM_SHA384`, `TLS_CHACHA20_POLY1305_SHA256`, `TLS_AES_128_CCM_SHA256`, and `TLS_AES_128_CCM_8_SHA256` (truncated tag, marked "not recommended" by IANA; for constrained IoT only). Servers normally apply their own preference order. Sensible defaults:

- **AES-GCM** where the CPU has AES instructions (virtually all servers and modern phones); **ChaCha20-Poly1305** otherwise.
- **Hybrid post-quantum key exchange**: `X25519MLKEM768` first, with `X25519` as the fallback. It is standardized in RFC 10024 (August 2026). Chrome, Edge, and Firefox offer it by default, OpenSSL has done so since 3.5 (April 2025), and major CDNs negotiate it. Its main cost is size: the client key share grows from 32 to 1,216 bytes, which occasionally breaks middleboxes that assume the `ClientHello` fits in one packet.
- For TLS 1.2 clients, allow only ECDHE suites with AEAD ciphers.

```bash
# What did the server negotiate? (OpenSSL 3.5+ can offer the hybrid group)
openssl s_client -connect example.com:443 -tls1_3 \
  -groups X25519MLKEM768:X25519 </dev/null 2>/dev/null \
  | grep -E "Protocol|Cipher|Negotiated TLS1.3 group|Peer Temp Key"

# Enumerate every protocol/suite a server accepts (audits)
nmap --script ssl-enum-ciphers -p 443 example.com
```

The Mozilla SSL Configuration Generator publishes maintained "modern" and "intermediate" server configurations for nginx, Apache, HAProxy, and others, and is the simplest way to avoid hand-tuning suite lists.

### Certificates and the Web PKI

Encryption by itself proves nothing about *who* is on the other end. A certificate binds a public key to a domain name and is signed by a **Certificate Authority (CA)** that the client's trust store already trusts. The server proves it holds the matching private key by signing the handshake transcript (`CertificateVerify`).

```mermaid
flowchart TD
    R["Root CA<br/>self-signed, in OS/browser trust store, kept offline"] -->|signs| I["Intermediate CA<br/>online, issues day to day"]
    I -->|signs| L["Leaf certificate<br/>SAN: example.com, server public key"]
    L -->|logged in| CT["Certificate Transparency logs<br/>(SCTs embedded in the leaf)"]
    L -->|presented in handshake with the intermediate| C["Client validates chain, name, dates, revocation, CT"]
```

- **Chain of trust.** Roots stay offline; intermediates do the signing so a compromised intermediate can be revoked without distrusting the root. The server must send the leaf *and* its intermediates — sending only the leaf is a common misconfiguration that breaks clients without a cached intermediate.
- **Validation levels.** Domain Validation (DV) proves control of the domain; Organization (OV) and Extended Validation (EV) add identity checks. The encryption is identical, browsers no longer display EV specially, and the vast majority of certificates are DV.
- **Certificate Transparency (CT, RFC 6962).** Every publicly trusted certificate must be logged in public, append-only Merkle-tree logs; Chrome, Safari and Firefox reject certificates without signed log receipts (SCTs). CT does not stop mis-issuance but makes it detectable: domain owners can monitor the logs (e.g. via crt.sh) for certificates they did not request.
- **CAA records** (RFC 8659) in DNS restrict which CAs may issue for a domain.

### Automated Issuance and Shrinking Lifetimes

**ACME** (RFC 8555) and **Let's Encrypt** (launched 2015) turned certificate management from an annual manual chore into an automated, free process:

1. The ACME client creates an account key and orders a certificate for `example.com`.
2. The CA issues a **challenge**: `http-01` (serve a token under `/.well-known/acme-challenge/`), `dns-01` (publish a TXT record; required for wildcards), or `tls-alpn-01`.
3. The client satisfies it, the CA validates, and the client submits a CSR and receives the certificate.
4. The client renews automatically, ideally when the CA tells it to via **ACME Renewal Information (ARI)** rather than on a fixed schedule.

```bash
certbot --nginx -d example.com -d www.example.com   # issue and install
certbot renew --dry-run                              # test the renewal timer
```

Short lifetimes limit the damage from an undetected key compromise and reduce reliance on revocation, and the industry is shortening them on a fixed schedule. CA/Browser Forum ballot SC-081 (2025) reduces the maximum lifetime of publicly trusted TLS certificates in steps:

| From | Maximum validity | Domain-validation reuse |
|------|------------------|-------------------------|
| Before 15 March 2026 | 398 days | 398 days |
| 15 March 2026 | 200 days | 200 days |
| 15 March 2027 | 100 days | 100 days |
| 15 March 2029 | 47 days | 10 days |

Let's Encrypt still issues 90-day certificates by default (December 2026). Its default drops to 64 days on 10 February 2027 and to 45 days on 16 February 2028, when authorization reuse also falls to 7 hours. Opt-in profiles already offer 45-day and 6-day certificates. At these lifetimes manual renewal is not workable, and a renewal timer hard-coded to 60 days will fail.

### Revocation

Sometimes a certificate must die before it expires: the key leaks, the domain changes hands, or the CA mis-issued it. Revocation has historically been the weakest part of the PKI:

- **CRLs**: the CA publishes signed lists of revoked serial numbers. Historically large and infrequently fetched.
- **OCSP**: the client asks the CA about one certificate in real time. It adds latency, leaks every site a user visits to the CA, and browsers **soft-fail** when the responder is unreachable, so an attacker who can block the query suppresses revocation. **OCSP stapling** and the **must-staple** extension tried to fix this but never achieved wide deployment.
- **Browser-pushed revocation**: Chrome's CRLSets and Firefox's CRLite aggregate revocation data at the vendor and ship it to the browser, avoiding per-connection lookups.

The industry has now largely abandoned OCSP. The CA/Browser Forum made OCSP optional and CRLs mandatory for publicly trusted CAs, and Let's Encrypt removed OCSP URLs from its certificates in May 2025 and shut its responders down in August 2025, along with must-staple support. The resulting model is **CRLs aggregated by browsers, plus lifetimes short enough that an unrevoked compromised certificate expires quickly**.

### DANE

Browsers trust hundreds of CAs, any of which can issue for any domain; the 2011 DigiNotar compromise produced fraudulent Google certificates used against users in Iran. **DANE** (RFC 6698) lets a domain owner instead publish the expected key in a DNSSEC-signed **TLSA** record:

```text
_25._tcp.mail.example.com.  IN  TLSA  3 1 1  <SHA-256 of the public key>
```

The three numbers say: usage 3, trust exactly this key with no CA needed; selector 1, match the public key rather than the whole certificate; matching type 1, compare SHA-256 hashes.

Browsers never adopted DANE for HTTPS (CT solved the mis-issuance-detection problem without a DNSSEC dependency). Its success is **SMTP**: DANE turns opportunistic, trivially downgradeable STARTTLS between mail servers into authenticated, mandatory encryption. MTA-STS (RFC 8461) is the non-DNSSEC alternative for mail.

### Mutual TLS (mTLS)

In ordinary TLS only the server presents a certificate; the client authenticates later with a password or token. **Mutual TLS** adds a `CertificateRequest` from the server, and the client responds with its own `Certificate` and `CertificateVerify`, so both ends are cryptographically authenticated before any application data flows.

mTLS is impractical for public websites but is the backbone of machine-to-machine trust:

- **Service meshes and zero-trust networks**: Istio, Linkerd, and Consul give every workload a short-lived certificate (commonly a SPIFFE identity issued by SPIRE or the mesh's own CA) and enforce mTLS on all internal traffic, so identity comes from the certificate rather than the network location.
- **Partner and financial APIs**: open-banking APIs commonly require client certificates or certificate-bound tokens.
- **Device fleets**: IoT devices provisioned with unique certificates at manufacture.

Its operational cost is certificate lifecycle at scale, which is why meshes pair it with automated internal CAs issuing certificates that live for hours, the pattern ACME brought to the public web. Note that the public Web PKI is separating the two uses: under Chrome's root program, certificates issued from 15 March 2027 may carry only the server-authentication usage, so mTLS client certificates must come from a private CA.

## The Quantum Threat: Why We Need New Cryptography

**Shor's algorithm** factors integers and computes discrete logarithms in polynomial time on a fault-tolerant quantum computer, breaking RSA, finite-field Diffie–Hellman, and all elliptic-curve schemes. Symmetric cryptography and hashes are affected only by Grover's quadratic speed-up and remain safe at current sizes.

No cryptographically relevant quantum computer exists yet, but resource estimates keep falling. In 2019 Gidney and Ekerå estimated that factoring RSA-2048 would take about 20 million noisy qubits for eight hours; Gidney's 2025 revision put it at under one million noisy qubits running for under a week. In March 2026 a Google team estimated that 256-bit elliptic curves would fall to fewer than 500,000 physical qubits in minutes, so ECC may go first. The largest machines today have on the order of a thousand physical qubits and a few dozen logical ones, against more than a thousand very reliable logical qubits needed. The gap is large but no longer astronomical.

Two considerations make the migration urgent regardless of when that machine arrives:

- **Harvest now, decrypt later.** An adversary can record encrypted traffic today and decrypt it once a quantum computer exists. Any data that must stay confidential for 10–20 years is already exposed if its key exchange is classical, which is why key exchange is being migrated first.
- **Migration takes a decade.** Previous transitions (SHA-1 to SHA-2, RSA to ECC, TLS 1.0 to 1.2) each took 10–20 years across the installed base of devices, firmware, protocols, and HSMs.

### Post-Quantum Standards

Post-quantum cryptography (PQC) means classical algorithms, running on ordinary computers, built on problems for which no efficient quantum algorithm is known. NIST ran an open competition from 2016 and published its first standards in August 2024:

| Standard | Algorithm (origin) | Type | Hard problem | Public key / output size |
|----------|--------------------|------|--------------|--------------------------|
| **FIPS 203** | ML-KEM (CRYSTALS-Kyber) | KEM | Module learning with errors | ML-KEM-768: 1,184 B key, 1,088 B ciphertext |
| **FIPS 204** | ML-DSA (CRYSTALS-Dilithium) | Signature | Module LWE / SIS | ML-DSA-65: 1,952 B key, 3,309 B signature |
| **FIPS 205** | SLH-DSA (SPHINCS+) | Signature | Hash functions only | SLH-DSA-128s: 32 B key, 7,856 B signature |
| FIPS 206 (not yet final, December 2026) | FN-DSA (Falcon) | Signature | NTRU lattices | Falcon-512: 897 B key, about 666 B signature |
| FIPS in development, selected March 2025 | HQC | KEM | Decoding random quasi-cyclic codes | Backup KEM with a non-lattice assumption |
| SP 800-208 | LMS, XMSS | Stateful signature | Hash functions only | Firmware/code signing; signer must never reuse state |

<figure class="fig">
<svg viewBox="0 0 760 356" role="img" aria-label="Stacked bars to scale of public key and ciphertext or signature sizes for classical and post-quantum schemes">
  <path class="grid" d="M190.0 28V330"/>
  <text class="t2" x="190" y="348" text-anchor="middle">0 B</text>
  <path class="grid" d="M303.3 28V330"/>
  <text class="t2" x="303.333" y="348" text-anchor="middle">2,000 B</text>
  <path class="grid" d="M416.7 28V330"/>
  <text class="t2" x="416.667" y="348" text-anchor="middle">4,000 B</text>
  <path class="grid" d="M530.0 28V330"/>
  <text class="t2" x="530" y="348" text-anchor="middle">6,000 B</text>
  <path class="grid" d="M643.3 28V330"/>
  <text class="t2" x="643.333" y="348" text-anchor="middle">8,000 B</text>
  <text class="th" x="8" y="46">Key exchange</text>
  <text x="180" y="75" text-anchor="end">X25519</text>
  <rect class="w1" x="190" y="60" width="1.81333" height="20" rx="0"/>
  <rect class="w4" x="191.813" y="60" width="1.81333" height="20" rx="0"/>
  <text class="t2" x="201.627" y="75">32 + 32</text>
  <text x="180" y="110" text-anchor="end">ML-KEM-768</text>
  <rect class="w1" x="190" y="95" width="67.0933" height="20" rx="0"/>
  <rect class="w4" x="257.093" y="95" width="61.6533" height="20" rx="0"/>
  <text class="t2" x="326.747" y="110">1,184 + 1,088</text>
  <text class="th" x="8" y="140">Signatures</text>
  <text x="180" y="169" text-anchor="end">Ed25519</text>
  <rect class="w1" x="190" y="154" width="1.81333" height="20" rx="0"/>
  <rect class="w4" x="191.813" y="154" width="3.62667" height="20" rx="0"/>
  <text class="t2" x="203.44" y="169">32 + 64</text>
  <text x="180" y="204" text-anchor="end">RSA-2048</text>
  <rect class="w1" x="190" y="189" width="14.5067" height="20" rx="0"/>
  <rect class="w4" x="204.507" y="189" width="14.5067" height="20" rx="0"/>
  <text class="t2" x="227.013" y="204">256 + 256</text>
  <text x="180" y="239" text-anchor="end">Falcon-512</text>
  <rect class="w1" x="190" y="224" width="50.83" height="20" rx="0"/>
  <rect class="w4" x="240.83" y="224" width="37.74" height="20" rx="0"/>
  <text class="t2" x="286.57" y="239">897 + 666</text>
  <text x="180" y="274" text-anchor="end">ML-DSA-65</text>
  <rect class="w1" x="190" y="259" width="110.613" height="20" rx="0"/>
  <rect class="w4" x="300.613" y="259" width="187.51" height="20" rx="0"/>
  <text class="t2" x="496.123" y="274">1,952 + 3,309</text>
  <text x="180" y="309" text-anchor="end">SLH-DSA-128s</text>
  <rect class="w1" x="190" y="294" width="1.81333" height="20" rx="0"/>
  <rect class="w4" x="191.813" y="294" width="445.173" height="20" rx="0"/>
  <text class="t2" x="644.987" y="309">32 + 7,856</text>
  <path class="s2 dash" d="M272.7 24V186M272.7 212V330"/>
  <text class="t2" x="278.733" y="20">one full TCP segment (1,460 B)</text>
  <rect class="w1" x="460" y="38" width="16" height="14" rx="2"/>
  <text class="t2" x="482" y="50">public key</text>
  <rect class="w4" x="570" y="38" width="16" height="14" rx="2"/>
  <text class="t2" x="592" y="50">ciphertext or signature</text>
</svg>
<figcaption>Bytes on the wire, to scale. The classical bars are barely visible. A TLS handshake carries one key exchange but several signatures and public keys, so certificates are the harder half of the migration.</figcaption>
</figure>

The practical cost of post-quantum cryptography is **size**, not speed: ML-KEM is faster than X25519 on common hardware. That explains the order of deployment. Post-quantum *key exchange* adds about 2.3 KB to a handshake and is already widespread. Post-quantum *authentication* is still being designed, because a certificate chain carries several signatures and keys. Chrome does not plan to put post-quantum X.509 certificates in its root store for now. It is working with Cloudflare on **Merkle Tree Certificates**, which replace most of those signatures with a short proof of inclusion in a signed log, with public issuance targeted for 2027.

**Lattice problems.** ML-KEM and ML-DSA rest on **learning with errors (LWE)**: given a random matrix $A$ and

$$
b = A s + e \pmod{q},
$$

where $s$ is a secret vector and $e$ a vector of small random errors, recover $s$. A one-variable taste: with $q = 97$ and secret $s = 23$, the samples $(a, b)$ could be $(5, 19)$, $(40, 46)$ and $(71, 82)$, each off by 1 from $23a \bmod 97$. With one unknown you can try all 97 values. With hundreds of unknowns the errors make elimination useless, since every row operation adds and amplifies them, and the best known classical and quantum algorithms take exponential time. "Module" LWE works over polynomial rings, which shrinks keys and speeds up arithmetic while keeping this structure.

### Migration Timeline

| Year | Milestone |
|------|-----------|
| 2016 | NIST opens the competition |
| 2022 | Kyber, Dilithium, Falcon and SPHINCS+ selected |
| 2024 | FIPS 203, 204 and 205 published (August); Chrome ships X25519MLKEM768 |
| 2025 | HQC selected as backup KEM; OpenSSL 3.5 LTS adds ML-KEM, ML-DSA and SLH-DSA |
| 2026 | TLS hybrids standardized in RFC 10024 (August); NIST IR 8547 final (October) |
| After 2030 | NIST deprecates RSA, Diffie–Hellman and elliptic-curve schemes |
| After 2035 | NIST disallows them |

**NIST IR 8547**, final since 27 October 2026, deprecates *all* quantum-vulnerable signatures and key establishment after 2030, and disallows them after 2035. The 2024 draft had deprecated only 112-bit strengths in 2030, so P-256, Ed25519 and RSA-3072 are now on the earlier date too. "Deprecated" means still usable, with the data owner accepting the risk. Hybrids stay acceptable as long as one component is approved. US federal high-value systems have earlier deadlines, under Executive Order 14412: key establishment by the end of 2030 and signatures by the end of 2031. The NSA's **CNSA 2.0** suite, for national security systems, requires the largest parameters (ML-KEM-1024, ML-DSA-87) and applies to new acquisitions from January 2027.

A workable order for the migration:

1. **Inventory** where public-key cryptography is used (a *cryptographic bill of materials*): TLS endpoints, VPNs, SSH, code signing, HSMs, embedded devices, stored encrypted data.
2. **Deploy hybrid key exchange first**: X25519MLKEM768 in TLS, `mlkem768x25519-sha256` in OpenSSH (the default since OpenSSH 10.0), so that security holds if *either* component is unbroken.
3. **Build crypto-agility**: algorithms configurable rather than hard-coded, so future changes are configuration, not rewrites.
4. **Plan signature migration** for long-lived trust anchors (firmware roots, code-signing keys) where replacing keys in the field is slowest.

## Privacy-Preserving Cryptography

Traditional encryption protects data at rest and in transit but requires decrypting it to use it. A family of techniques lets parties prove or compute things about data without revealing it. Secure multi-party computation by secret sharing is covered in [Foundations & Research](operations-and-response.html#secure-multi-party-computation) and differential privacy in [Privacy Engineering](privacy-engineering.html#differential-privacy-in-practice).

### Zero-Knowledge Proofs

A zero-knowledge proof convinces a verifier that a statement is true — "I know the private key for this public key", "this transaction balances", "I am over 18" — while revealing nothing beyond that fact. The classic example is the **Schnorr identification protocol**, in which a prover demonstrates knowledge of $x$ where $y = g^x \bmod p$, in a group of prime order $q$:

```mermaid
sequenceDiagram
    participant P as Prover (knows x)
    participant V as Verifier (knows g, y)
    P->>P: pick random r, compute commitment t = g^r
    P->>V: t
    V->>V: pick random challenge c
    V->>P: c
    P->>P: response s = r + c*x mod q
    P->>V: s
    V->>V: accept if g^s = t * y^c
```

Verification works because

$$
g^{s} = g^{r + c x} = g^{r} \cdot \left(g^{x}\right)^{c} = t \cdot y^{c} \pmod{p}.
$$

The random $r$ masks $x$ in the response, so an honest verifier learns nothing about $x$: it could have produced the same transcript alone, by picking $s$ and $c$ first and computing $t = g^s y^{-c}$. A prover who does not know $x$ can answer at most one challenge per commitment and is caught with overwhelming probability. The random $r$ must never repeat, because two responses with the same $r$ give $x = (s_1 - s_2)/(c_1 - c_2) \bmod q$. The same kind of calculation recovers a private key from reused ECDSA nonces. Replacing the verifier's challenge with a hash of the commitment, the public key and a message, $c = H(t, y, m)$ (the **Fiat–Shamir transform**), turns the protocol into a non-interactive proof. That is the Schnorr signature, on which EdDSA and Bitcoin's Taproot signatures build.

General-purpose **zk-SNARKs** (Groth16, PLONK) and **zk-STARKs** extend this to proving arbitrary computations with small proofs and fast verification. They are deployed in privacy-preserving cryptocurrencies, Ethereum "zk-rollups" that batch thousands of transactions behind one succinct proof, and anonymous credentials and age-verification schemes for digital-identity wallets. The formal definitions (completeness, soundness, zero-knowledge) are in [Advanced Cryptography](../../advanced/cryptography/#zero-knowledge-proofs).

### Homomorphic Encryption

Homomorphic encryption allows computation directly on ciphertexts: the result, when decrypted, equals the result of the same computation on the plaintexts.

- **Partially homomorphic** schemes support one operation. In **Paillier**, multiplying ciphertexts adds plaintexts, $E(m_1) \cdot E(m_2) \bmod n^2 = E(m_1 + m_2)$, which suits encrypted vote tallies and aggregate statistics. Unpadded RSA and ElGamal are multiplicatively homomorphic.
- **Fully homomorphic encryption (FHE)**, first constructed by Gentry in 2009, supports both addition and multiplication and therefore arbitrary circuits. Each operation adds noise to the ciphertext, and **bootstrapping** homomorphically refreshes it. Current schemes are lattice-based: **BGV/BFV** for exact integer arithmetic, **CKKS** for approximate real-number arithmetic (well suited to machine-learning inference), and **TFHE** for fast bootstrapping on bits and small integers.

FHE remains orders of magnitude slower than plaintext computation, but it has moved from theory to niche production: open-source libraries include OpenFHE, Microsoft SEAL, and Zama's TFHE-rs, and it is used for private set intersection, encrypted database lookups, and privacy-preserving ML inference. Hardware accelerators are an active research and commercial area.

### Garbled Circuits and Oblivious Transfer

Two millionaires want to know who is richer without telling each other what they own. Andrew Yao posed this problem in 1982. The general method he went on to develop, the **garbled circuit**, works for any function that two parties can write as a Boolean circuit. Alice turns the circuit into a set of locked tables. Bob, holding one key per wire, unlocks a path through them and sees only the final answer.

**The circuit.** To test $x > y$, read both numbers from the lowest bit up and keep one bit $c$, meaning "Alice is ahead so far". Where the bits differ, the higher position overrules everything before it, so $c$ becomes Alice's bit. Where they are equal, $c$ stays as it was:

$$
c_0 = a_0 \wedge \neg b_0, \qquad c_i = c_{i-1} \oplus \big((a_i \oplus b_i) \wedge (a_i \oplus c_{i-1})\big).
$$

Take 11 (1011) against 6 (0110). From the lowest bit, $c$ goes 1, 1, 0, 1, so Alice is richer.

**The protocol.**

1. **Garble.** For every wire Alice picks two random 128-bit **labels**, one meaning 0 and one meaning 1. For every gate she encrypts the correct output label under each of the four pairs of input labels.
2. **Order by color.** The last bit of a label is its **color**. The two labels of a wire have opposite colors, assigned at random, so the colors tell Bob which row to open but not what the labels mean.
3. **Send Alice's input.** Alice sends the tables and the labels for her own bits.
4. **Transfer Bob's input.** Bob needs the label for each of his bits. He cannot ask for it, because that would reveal the bit, and Alice cannot send both, because Bob could then evaluate the circuit on other inputs. **Oblivious transfer (OT)** solves this: Bob receives the one he chose, and Alice does not learn which.
5. **Evaluate.** Bob opens one row per gate. Alice has told him which color of the last wire means 0, so he can read the result, and he reports it to her.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 440" role="img" aria-label="Garbling one gate: Alice's truth table becomes four ciphertexts sorted by color bits. Alice sends the label for her bit directly, Bob gets the label for his bit by oblivious transfer, and together they open exactly one row">
  <defs><marker id="gc-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="115" y="20" text-anchor="middle">1. Alice's secret table</text>
  <text class="th" x="360" y="20" text-anchor="middle">2. What Alice sends</text>
  <text class="th" x="605" y="20" text-anchor="middle">3. What Bob can do</text>
  <text class="t2" x="115" y="42" text-anchor="middle">gate: a AND NOT b</text>
  <text class="t2" x="360" y="42" text-anchor="middle">rows sorted by color bits</text>
  <text class="t2" x="605" y="42" text-anchor="middle">he holds one label per wire</text>
  <text class="t2" x="35" y="66" text-anchor="middle">a</text>
  <text class="t2" x="85" y="66" text-anchor="middle">b</text>
  <text class="t2" x="135" y="66" text-anchor="middle">out</text>
  <text class="t2" x="190" y="66" text-anchor="middle">label</text>
  <rect class="box" x="10" y="76" width="210" height="32" rx="5"/>
  <text class="tm" x="35" y="97" text-anchor="middle">0</text>
  <text class="tm" x="85" y="97" text-anchor="middle">0</text>
  <text class="tm" x="135" y="97" text-anchor="middle">0</text>
  <text class="tm" x="190" y="97" text-anchor="middle">C0</text>
  <rect class="box" x="10" y="114" width="210" height="32" rx="5"/>
  <text class="tm" x="35" y="135" text-anchor="middle">0</text>
  <text class="tm" x="85" y="135" text-anchor="middle">1</text>
  <text class="tm" x="135" y="135" text-anchor="middle">0</text>
  <text class="tm" x="190" y="135" text-anchor="middle">C0</text>
  <rect class="w1" x="10" y="152" width="210" height="32" rx="5"/>
  <text class="tm" x="35" y="173" text-anchor="middle">1</text>
  <text class="tm" x="85" y="173" text-anchor="middle">0</text>
  <text class="tm" x="135" y="173" text-anchor="middle">1</text>
  <text class="tm" x="190" y="173" text-anchor="middle">C1</text>
  <rect class="box" x="10" y="190" width="210" height="32" rx="5"/>
  <text class="tm" x="35" y="211" text-anchor="middle">1</text>
  <text class="tm" x="85" y="211" text-anchor="middle">1</text>
  <text class="tm" x="135" y="211" text-anchor="middle">0</text>
  <text class="tm" x="190" y="211" text-anchor="middle">C0</text>
  <text class="t2" x="275" y="66" text-anchor="middle">colors</text>
  <text class="t2" x="385" y="66" text-anchor="middle">ciphertext</text>
  <rect class="box" x="250" y="76" width="220" height="32" rx="5"/>
  <text class="tm" x="275" y="97" text-anchor="middle">0 0</text>
  <text class="tm" x="385" y="97" text-anchor="middle">H(A1,B1) ⊕ C0</text>
  <rect class="box" x="500" y="76" width="210" height="32" rx="5"/>
  <text class="t2" x="605" y="97" text-anchor="middle">stays random</text>
  <rect class="w1" x="250" y="114" width="220" height="32" rx="5"/>
  <text class="tm" x="275" y="135" text-anchor="middle">0 1</text>
  <text class="tm" x="385" y="135" text-anchor="middle">H(A1,B0) ⊕ C1</text>
  <rect class="w1" x="500" y="114" width="210" height="32" rx="5"/>
  <text class="th" x="605" y="135" text-anchor="middle">opens: gets C1</text>
  <rect class="box" x="250" y="152" width="220" height="32" rx="5"/>
  <text class="tm" x="275" y="173" text-anchor="middle">1 0</text>
  <text class="tm" x="385" y="173" text-anchor="middle">H(A0,B1) ⊕ C0</text>
  <rect class="box" x="500" y="152" width="210" height="32" rx="5"/>
  <text class="t2" x="605" y="173" text-anchor="middle">stays random</text>
  <rect class="box" x="250" y="190" width="220" height="32" rx="5"/>
  <text class="tm" x="275" y="211" text-anchor="middle">1 1</text>
  <text class="tm" x="385" y="211" text-anchor="middle">H(A0,B0) ⊕ C0</text>
  <rect class="box" x="500" y="190" width="210" height="32" rx="5"/>
  <text class="t2" x="605" y="211" text-anchor="middle">stays random</text>
  <path class="edge" d="M222 149H246" marker-end="url(#gc-a)"/>
  <path class="edge" d="M472 130H496" marker-end="url(#gc-a)"/>
  <text class="th" x="360" y="262" text-anchor="middle">How Bob gets the two labels he needs</text>
  <rect class="box" x="10" y="278" width="340" height="150" rx="5"/>
  <text class="th" x="180" y="302" text-anchor="middle">Alice's bit, a = 1: sent directly</text>
  <rect class="w2" x="30" y="320" width="80" height="40" rx="5"/>
  <text x="70" y="345" text-anchor="middle">Alice</text>
  <rect class="w3" x="250" y="320" width="80" height="40" rx="5"/>
  <text x="290" y="345" text-anchor="middle">Bob</text>
  <path class="edge" d="M112 340H246" marker-end="url(#gc-a)"/>
  <text class="tm" x="179" y="332" text-anchor="middle">A1</text>
  <text class="t2" x="180" y="388" text-anchor="middle">A1 is a random string, so Bob</text>
  <text class="t2" x="180" y="407" text-anchor="middle">cannot tell that it stands for 1</text>
  <rect class="box" x="370" y="278" width="340" height="150" rx="5"/>
  <text class="th" x="540" y="302" text-anchor="middle">Bob's bit, b = 0: oblivious transfer</text>
  <rect class="w2" x="390" y="320" width="80" height="40" rx="5"/>
  <text x="430" y="337" text-anchor="middle">Alice</text>
  <text class="tm" x="430" y="354" text-anchor="middle">B0, B1</text>
  <rect class="w3" x="610" y="320" width="80" height="40" rx="5"/>
  <text x="650" y="337" text-anchor="middle">Bob</text>
  <text class="tm" x="650" y="354" text-anchor="middle">wants B0</text>
  <path class="edge" d="M606 332H474" marker-end="url(#gc-a)"/>
  <path class="edge" d="M474 350H606" marker-end="url(#gc-a)"/>
  <text class="t2" x="540" y="325" text-anchor="middle">masked choice</text>
  <text class="t2" x="540" y="367" text-anchor="middle">both, encrypted</text>
  <text class="t2" x="540" y="392" text-anchor="middle">Alice does not learn which he wanted;</text>
  <text class="t2" x="540" y="411" text-anchor="middle">Bob can decrypt only B0</text>
</svg>
<figcaption>The gate for the lowest bit when Alice has 11 (last bit 1) and Bob has 6 (last bit 0). Here A1 and B1 happen to have color 0, and A0 and B0 color 1. Bob's labels A1 and B0 show colors 0 and 1, so he opens the second row and gets C1. He does not know that C1 means 1.</figcaption>
</figure>

**The transfer.** This version builds on [Diffie–Hellman](#diffiehellman-key-exchange). Alice sends $S = g^s$. Bob picks a random $r$ and sends $R = g^r$ to choose message 0, or $R = S g^r$ to choose message 1. Both are uniformly random powers of $g$, so $R$ says nothing about his choice. Alice encrypts message 0 under a hash of $R^s$ and message 1 under a hash of $(R/S)^s$. Bob can compute only $S^r = g^{rs}$, which is the key for the message he chose. The other key would require $g^{s^2}$, a Diffie–Hellman problem.

```python
# Teaching code. Not for production: toy group, no protection against cheating.
import secrets
from hashlib import sha256

def H(*parts):                                   # hash to a 128-bit integer
    return int.from_bytes(sha256(repr(parts).encode()).digest()[:16], "big")

# --- Garbling: a label is a random 128-bit key; its last bit is the color bit
def new_wire():                                  # (label for 0, label for 1)
    zero = secrets.randbits(128)
    one = secrets.randbits(127) << 1 | (~zero & 1)      # opposite color
    return zero, one

def garble(f, A, B, gate_id):                    # Alice: encrypt one truth table
    C, table = new_wire(), [0] * 4
    for a in (0, 1):
        for b in (0, 1):
            row = 2 * (A[a] & 1) + (B[b] & 1)
            table[row] = H(A[a], B[b], gate_id) ^ C[f(a, b)]
    return C, table

def open_row(ka, kb, gate_id, table):            # Bob: decrypt the one row he can
    return H(ka, kb, gate_id) ^ table[2 * (ka & 1) + (kb & 1)]

# --- 1-out-of-2 oblivious transfer from Diffie-Hellman (Chou-Orlandi style)
P, G = 2**255 - 19, 2                            # toy: real use needs a vetted group

def transfer(m0, m1, choice):
    s = secrets.randbelow(P - 1)                 # Alice sends S
    S = pow(G, s, P)
    r = secrets.randbelow(P - 1)                 # Bob sends R, which hides choice
    R = pow(G, r, P) * (S if choice else 1) % P
    e0 = m0 ^ H(pow(R, s, P))                    # Alice sends both, encrypted
    e1 = m1 ^ H(pow(R * pow(S, -1, P), s, P))
    return (e1 if choice else e0) ^ H(pow(S, r, P))     # Bob can open only one

# --- The circuit "x > y", lowest bit first: where the bits differ, take a_i
AND, XOR = (lambda a, b: a & b), (lambda a, b: a ^ b)
GREATER = lambda a, b: a & (1 - b)

def comparator(n):                               # (output, function, input, input)
    gates = [("c0", GREATER, "a0", "b0")]
    for i in range(1, n):
        gates += [(f"d{i}", XOR, f"a{i}", f"b{i}"),
                  (f"m{i}", XOR, f"a{i}", f"c{i-1}"),
                  (f"t{i}", AND, f"d{i}", f"m{i}"),
                  (f"c{i}", XOR, f"c{i-1}", f"t{i}")]
    return gates

def richer(x, y, n=4):
    gates = comparator(n)
    # 1. Alice picks labels for the inputs and garbles every gate
    wires = {f"{p}{i}": new_wire() for p in "ab" for i in range(n)}
    tables = []
    for g, (out, f, u, v) in enumerate(gates):
        wires[out], table = garble(f, wires[u], wires[v], g)
        tables.append(table)
    final = gates[-1][0]
    decode = wires[final][0] & 1                 # color that means "0"
    # 2. Alice sends tables, decode and the labels for her own bits
    held = {f"a{i}": wires[f"a{i}"][x >> i & 1] for i in range(n)}
    # 3. Bob fetches the labels for his bits by oblivious transfer
    for i in range(n):
        held[f"b{i}"] = transfer(*wires[f"b{i}"], y >> i & 1)
    # 4. Bob evaluates gate by gate, then tells Alice the answer
    for g, (out, _, u, v) in enumerate(gates):
        held[out] = open_row(held[u], held[v], g, tables[g])
    return bool(held[final] & 1 ^ decode)

print(richer(11, 6), richer(6, 11), richer(7, 7))       # True False False
```

> **For teaching only.** The 255-bit group is far too small for discrete logarithms modulo a prime, and nothing here runs in constant time. The protocol is also only **semi-honest** secure: a cheating Alice could garble a different circuit, such as one that outputs a bit of Bob's fortune, and Bob could report a false answer. Garble afresh for every run, because a second set of labels for the same tables lets Bob learn more than one answer. For real work use a maintained library such as EMP-toolkit or MP-SPDZ.
{: .warning }

**What it costs.** The four-bit comparison has 13 gates. At four 16-byte rows each, the tables take 832 bytes, plus one transfer per bit of Bob's input. Practical systems make XOR gates free and need two ciphertexts per AND gate (the half-gates method, 2015). This circuit has one AND-type gate per bit, so comparing two 32-bit numbers then takes 32 gates, or 1 KiB. The answer itself still leaks: Bob, with 6, learns that Alice has at least 7. The other main family of protocols, and what MPC does not protect, are in [Foundations & Research](operations-and-response.html#secure-multi-party-computation).

## Mathematical Foundations

### RSA

Key generation, encryption, and decryption:

$$
n = p q, \qquad \varphi(n) = (p - 1)(q - 1), \qquad e d \equiv 1 \pmod{\varphi(n)}
$$

$$
c = m^{e} \bmod n, \qquad m = c^{d} \bmod n
$$

Decryption works because $ed = 1 + k\varphi(n)$ for some integer $k$, and by Euler's theorem $m^{\varphi(n)} \equiv 1 \pmod n$ for $m$ coprime to $n$, so

$$
c^{d} = m^{e d} = m \cdot \left(m^{\varphi(n)}\right)^{k} \equiv m \pmod{n}
$$

(the result also holds for the rare $m$ sharing a factor with $n$, by the Chinese remainder theorem). The public key is $(n, e)$; the private key is $d$, which is easy to compute from $\varphi(n)$ but, as far as anyone knows, requires factoring $n$ to obtain. Standards use $e = 65537$ and many implementations use the Carmichael function $\lambda(n) = \operatorname{lcm}(p-1, q-1)$ in place of $\varphi(n)$, which gives a smaller but equivalent $d$.

```python
# Toy RSA with tiny primes, illustrative only. Real RSA uses a 2048+ bit
# modulus and OAEP/PSS padding; unpadded ("textbook") RSA is insecure.
p, q = 61, 53
n = p * q                    # 3233
phi = (p - 1) * (q - 1)      # 3120
e = 17                       # coprime with phi
d = pow(e, -1, phi)          # modular inverse (Python 3.8+): 2753

m = 65
c = pow(m, e, n)             # 2790
assert pow(c, d, n) == m     # decrypts back to 65
```

### Elliptic Curves

A short-Weierstrass elliptic curve over the prime field $\mathbb{F}_p$ is the set of points satisfying

$$
y^{2} = x^{3} + a x + b \pmod{p},
$$

together with a point at infinity $\mathcal{O}$ acting as the identity. Adding $P = (x_1, y_1)$ and $Q = (x_2, y_2)$ uses the slope of the line through them (or the tangent, when doubling):

$$
\lambda =
\begin{cases}
\dfrac{y_2 - y_1}{x_2 - x_1} & P \neq Q \\[2ex]
\dfrac{3 x_1^{2} + a}{2 y_1} & P = Q
\end{cases}
\qquad
x_3 = \lambda^{2} - x_1 - x_2, \qquad
y_3 = \lambda (x_1 - x_3) - y_1 .
$$

<figure class="fig">
<svg viewBox="0 0 720 346" role="img" aria-label="Left: adding two points on an elliptic curve over the reals by drawing a line and reflecting. Right: the points of a curve over the field with 97 elements, with multiples of G marked">
  <path class="axis" d="M20 165H325"/>
  <path class="axis" d="M170 15V315"/>
  <path class="s1" d="M320.8 301.1L312.8 289.4L304.9 278.3L297.1 267.7L289.5 257.7L282.0 248.2L274.7 239.3L267.5 231.0L260.4 223.3L253.4 216.3L246.6 210.0L239.9 204.6L233.4 200.2L227.0 196.8L220.7 194.7L214.6 193.7L208.6 193.8L202.7 194.9L197.0 196.5L191.4 198.5L185.9 200.7L180.6 203.0L175.4 205.2L170.3 207.3L165.4 209.3L160.6 211.0L156.0 212.6L151.4 214.0L147.1 215.2L142.8 216.1L138.7 216.8L134.7 217.3L130.9 217.6L127.2 217.7L123.6 217.6L120.2 217.3L116.8 216.8L113.7 216.0L110.6 215.2L107.7 214.1L105.0 212.9L102.3 211.5L99.8 209.9L97.5 208.2L95.3 206.4L93.2 204.5L91.2 202.4L89.4 200.2L87.7 197.9L86.2 195.5L84.7 193.0L83.5 190.4L82.3 187.8L81.3 185.1L80.4 182.3L79.7 179.5L79.1 176.7L78.6 173.8L78.3 170.9L78.1 167.9L78.0 165.0L78.1 162.1L78.3 159.1L78.6 156.2L79.1 153.3L79.7 150.5L80.4 147.7L81.3 144.9L82.3 142.2L83.5 139.6L84.7 137.0L86.2 134.5L87.7 132.1L89.4 129.8L91.2 127.6L93.2 125.5L95.3 123.6L97.5 121.8L99.8 120.1L102.3 118.5L105.0 117.1L107.7 115.9L110.6 114.8L113.7 114.0L116.8 113.2L120.2 112.7L123.6 112.4L127.2 112.3L130.9 112.4L134.7 112.7L138.7 113.2L142.8 113.9L147.1 114.8L151.4 116.0L156.0 117.4L160.6 119.0L165.4 120.7L170.3 122.7L175.4 124.8L180.6 127.0L185.9 129.3L191.4 131.5L197.0 133.5L202.7 135.1L208.6 136.2L214.6 136.3L220.7 135.3L227.0 133.2L233.4 129.8L239.9 125.4L246.6 120.0L253.4 113.7L260.4 106.7L267.5 99.0L274.7 90.7L282.0 81.8L289.5 72.3L297.1 62.3L304.9 51.7L312.8 40.6L320.8 28.9"/>
  <path class="edge" d="M34.8 124.1L305.2 136.5"/>
  <path class="edge dash" d="M227.5 132.9V197.1"/>
  <circle class="f1" cx="92" cy="126.757" r="5"/>
  <circle class="f1" cx="190.8" cy="131.272" r="5"/>
  <circle class="f2" cx="227.526" cy="132.95" r="4"/>
  <circle class="fa" cx="227.526" cy="197.05" r="6"/>
  <text class="ti" x="86" y="116.757">P</text>
  <text class="ti" x="188.8" y="121.272">Q</text>
  <text class="ti" x="238" y="190">P + Q</text>
  <text class="t2" x="170" y="336" text-anchor="middle">over the real numbers</text>
  <path class="axis" d="M405 17.4V315H702.6"/>
  <circle class="f1" cx="405" cy="284" r="2.6"/>
  <circle class="f1" cx="405" cy="45.3" r="2.6"/>
  <circle class="f1" cx="408.1" cy="181.7" r="2.6"/>
  <circle class="f1" cx="408.1" cy="147.6" r="2.6"/>
  <circle class="f1" cx="414.3" cy="296.4" r="2.6"/>
  <circle class="f1" cx="414.3" cy="32.9" r="2.6"/>
  <circle class="f1" cx="417.4" cy="169.3" r="2.6"/>
  <circle class="f1" cx="417.4" cy="160" r="2.6"/>
  <circle class="f1" cx="436" cy="249.9" r="2.6"/>
  <circle class="f1" cx="436" cy="79.4" r="2.6"/>
  <circle class="f1" cx="439.1" cy="262.3" r="2.6"/>
  <circle class="f1" cx="439.1" cy="67" r="2.6"/>
  <circle class="f1" cx="442.2" cy="305.7" r="2.6"/>
  <circle class="f1" cx="442.2" cy="23.6" r="2.6"/>
  <circle class="f1" cx="457.7" cy="284" r="2.6"/>
  <circle class="f1" cx="457.7" cy="45.3" r="2.6"/>
  <circle class="f1" cx="467" cy="209.6" r="2.6"/>
  <circle class="f1" cx="467" cy="119.7" r="2.6"/>
  <circle class="f1" cx="470.1" cy="240.6" r="2.6"/>
  <circle class="f1" cx="470.1" cy="88.7" r="2.6"/>
  <circle class="f1" cx="473.2" cy="299.5" r="2.6"/>
  <circle class="f1" cx="473.2" cy="29.8" r="2.6"/>
  <circle class="f1" cx="476.3" cy="240.6" r="2.6"/>
  <circle class="f1" cx="476.3" cy="88.7" r="2.6"/>
  <circle class="f1" cx="479.4" cy="308.8" r="2.6"/>
  <circle class="f1" cx="479.4" cy="20.5" r="2.6"/>
  <circle class="f1" cx="482.5" cy="206.5" r="2.6"/>
  <circle class="f1" cx="482.5" cy="122.8" r="2.6"/>
  <circle class="f1" cx="488.7" cy="293.3" r="2.6"/>
  <circle class="f1" cx="488.7" cy="36" r="2.6"/>
  <circle class="f1" cx="491.8" cy="209.6" r="2.6"/>
  <circle class="f1" cx="491.8" cy="119.7" r="2.6"/>
  <circle class="f1" cx="494.9" cy="181.7" r="2.6"/>
  <circle class="f1" cx="494.9" cy="147.6" r="2.6"/>
  <circle class="f1" cx="498" cy="315" r="2.6"/>
  <circle class="f1" cx="504.2" cy="293.3" r="2.6"/>
  <circle class="f1" cx="504.2" cy="36" r="2.6"/>
  <circle class="f1" cx="519.7" cy="246.8" r="2.6"/>
  <circle class="f1" cx="519.7" cy="82.5" r="2.6"/>
  <circle class="f1" cx="522.8" cy="293.3" r="2.6"/>
  <circle class="f1" cx="522.8" cy="36" r="2.6"/>
  <circle class="f1" cx="525.9" cy="296.4" r="2.6"/>
  <circle class="f1" cx="525.9" cy="32.9" r="2.6"/>
  <circle class="f1" cx="541.4" cy="253" r="2.6"/>
  <circle class="f1" cx="541.4" cy="76.3" r="2.6"/>
  <circle class="f1" cx="547.6" cy="237.5" r="2.6"/>
  <circle class="f1" cx="547.6" cy="91.8" r="2.6"/>
  <circle class="f1" cx="550.7" cy="259.2" r="2.6"/>
  <circle class="f1" cx="550.7" cy="70.1" r="2.6"/>
  <circle class="f1" cx="556.9" cy="209.6" r="2.6"/>
  <circle class="f1" cx="556.9" cy="119.7" r="2.6"/>
  <circle class="f1" cx="560" cy="256.1" r="2.6"/>
  <circle class="f1" cx="560" cy="73.2" r="2.6"/>
  <circle class="f1" cx="566.2" cy="225.1" r="2.6"/>
  <circle class="f1" cx="566.2" cy="104.2" r="2.6"/>
  <circle class="f1" cx="569.3" cy="240.6" r="2.6"/>
  <circle class="f1" cx="569.3" cy="88.7" r="2.6"/>
  <circle class="f1" cx="572.4" cy="277.8" r="2.6"/>
  <circle class="f1" cx="572.4" cy="51.5" r="2.6"/>
  <circle class="f1" cx="575.5" cy="296.4" r="2.6"/>
  <circle class="f1" cx="575.5" cy="32.9" r="2.6"/>
  <circle class="f1" cx="578.6" cy="290.2" r="2.6"/>
  <circle class="f1" cx="578.6" cy="39.1" r="2.6"/>
  <circle class="f1" cx="587.9" cy="215.8" r="2.6"/>
  <circle class="f1" cx="587.9" cy="113.5" r="2.6"/>
  <circle class="f1" cx="606.5" cy="215.8" r="2.6"/>
  <circle class="f1" cx="606.5" cy="113.5" r="2.6"/>
  <circle class="f1" cx="612.7" cy="181.7" r="2.6"/>
  <circle class="f1" cx="612.7" cy="147.6" r="2.6"/>
  <circle class="f1" cx="615.8" cy="315" r="2.6"/>
  <circle class="f1" cx="622" cy="215.8" r="2.6"/>
  <circle class="f1" cx="622" cy="113.5" r="2.6"/>
  <circle class="f1" cx="631.3" cy="271.6" r="2.6"/>
  <circle class="f1" cx="631.3" cy="57.7" r="2.6"/>
  <circle class="f1" cx="634.4" cy="253" r="2.6"/>
  <circle class="f1" cx="634.4" cy="76.3" r="2.6"/>
  <circle class="f1" cx="640.6" cy="253" r="2.6"/>
  <circle class="f1" cx="640.6" cy="76.3" r="2.6"/>
  <circle class="f1" cx="653" cy="284" r="2.6"/>
  <circle class="f1" cx="653" cy="45.3" r="2.6"/>
  <circle class="f1" cx="662.3" cy="243.7" r="2.6"/>
  <circle class="f1" cx="662.3" cy="85.6" r="2.6"/>
  <circle class="f1" cx="665.4" cy="200.3" r="2.6"/>
  <circle class="f1" cx="665.4" cy="129" r="2.6"/>
  <circle class="f1" cx="668.5" cy="234.4" r="2.6"/>
  <circle class="f1" cx="668.5" cy="94.9" r="2.6"/>
  <circle class="f1" cx="671.6" cy="228.2" r="2.6"/>
  <circle class="f1" cx="671.6" cy="101.1" r="2.6"/>
  <circle class="f1" cx="674.7" cy="231.3" r="2.6"/>
  <circle class="f1" cx="674.7" cy="98" r="2.6"/>
  <circle class="f1" cx="677.8" cy="187.9" r="2.6"/>
  <circle class="f1" cx="677.8" cy="141.4" r="2.6"/>
  <circle class="f1" cx="687.1" cy="194.1" r="2.6"/>
  <circle class="f1" cx="687.1" cy="135.2" r="2.6"/>
  <circle class="f1" cx="690.2" cy="265.4" r="2.6"/>
  <circle class="f1" cx="690.2" cy="63.9" r="2.6"/>
  <circle class="f1" cx="699.5" cy="218.9" r="2.6"/>
  <circle class="f1" cx="699.5" cy="110.4" r="2.6"/>
  <circle class="f1" cx="702.6" cy="315" r="2.6"/>
  <circle class="fa" cx="414.3" cy="296.4" r="5"/>
  <text class="ti" x="423.3" y="298.4">G</text>
  <circle class="fa" cx="653" cy="284" r="5"/>
  <text class="ti" x="662" y="286">2G</text>
  <circle class="fa" cx="653" cy="45.3" r="5"/>
  <text class="ti" x="662" y="50.3">3G</text>
  <circle class="fa" cx="414.3" cy="32.9" r="5"/>
  <text class="ti" x="423.3" y="37.9">4G</text>
  <path class="edge dash" d="M405 164.7H702.6"/>
  <text class="t2" x="553.8" y="336" text-anchor="middle">over F₉₇ (99 affine points)</text>
</svg>
<figcaption>Left: the line through P and Q meets the curve once more; reflecting that point gives P + Q. Right: the curve used in the listing below. The same algebra modulo 97 leaves only the mirror symmetry about the dashed line, and successive multiples of G jump around with no visible order. That disorder is what makes the discrete logarithm hard.</figcaption>
</figure>

A private key is a scalar $k$; the public key is $Q = kG$ for a fixed base point $G$, computed with $O(\log k)$ doublings and additions. Recovering $k$ from $Q$ is the elliptic-curve discrete logarithm problem. Bitcoin uses secp256k1 ($a = 0$, $b = 7$); TLS mostly uses P-256 and Curve25519 (the latter in Montgomery form, with a different but equivalent formula).

```python
# Toy elliptic-curve arithmetic. Production code must be constant-time,
# validate points, and come from a vetted library. Never deploy code like this.
O = None  # point at infinity

def ec_add(P, Q, a, p):
    if P is O: return Q
    if Q is O: return P
    (x1, y1), (x2, y2) = P, Q
    if x1 == x2 and (y1 + y2) % p == 0:
        return O                                   # P + (-P) = O
    if P == Q:
        lam = (3 * x1 * x1 + a) * pow(2 * y1, -1, p) % p
    else:
        lam = (y2 - y1) * pow(x2 - x1, -1, p) % p
    x3 = (lam * lam - x1 - x2) % p
    return (x3, (lam * (x1 - x3) - y1) % p)

def ec_mul(k, P, a, p):
    """Double-and-add: O(log k) group operations."""
    R = O
    while k:
        if k & 1:
            R = ec_add(R, P, a, p)
        P = ec_add(P, P, a, p)
        k >>= 1
    return R

# y^2 = x^3 + 2x + 3 over F_97, point G = (3, 6)
G = (3, 6)
print([ec_mul(k, G, a=2, p=97) for k in range(1, 6)])
# [(3, 6), (80, 10), (80, 87), (3, 91), None]  -> G has order 5: 5G = O.
# Real curves use a base point of large prime order (about 2^256 for P-256).
```

### Shamir's Secret Sharing

Shamir's scheme splits a secret $s$ into $n$ shares such that any $k$ of them reconstruct it and any $k - 1$ reveal nothing. The dealer picks a random polynomial of degree $k - 1$ over $\mathbb{F}_p$ with constant term $s$ and hands out points on it:

$$
f(x) = s + a_1 x + a_2 x^{2} + \cdots + a_{k-1} x^{k-1} \pmod{p}, \qquad \text{share}_i = (i, f(i)).
$$

Any $k$ points determine a unique polynomial of degree $k - 1$, and Lagrange interpolation at $x = 0$ recovers the secret:

$$
s = f(0) = \sum_{i=1}^{k} y_i \prod_{j \neq i} \frac{x_j}{x_j - x_i} \pmod{p}.
$$

With only $k - 1$ points, every possible secret is consistent with exactly one polynomial, so the scheme is secure even against unlimited computing power.

<figure class="fig">
<svg viewBox="0 0 720 264" role="img" aria-label="Two panels showing a two of n secret sharing scheme as lines: one point allows many lines, two points fix one line">
  <path class="axis" d="M40 24V220H330"/>
  <text class="th" x="185" y="14" text-anchor="middle">One share: any secret fits</text>
  <text class="t2" x="102" y="238" text-anchor="middle">1</text>
  <text class="t2" x="164" y="238" text-anchor="middle">2</text>
  <text class="t2" x="226" y="238" text-anchor="middle">3</text>
  <text class="t2" x="288" y="238" text-anchor="middle">4</text>
  <text class="t2" x="185" y="256" text-anchor="middle">x (share number)</text>
  <path class="axis" d="M400 24V220H690"/>
  <text class="th" x="545" y="14" text-anchor="middle">Two shares: only one line, one secret</text>
  <text class="t2" x="462" y="238" text-anchor="middle">1</text>
  <text class="t2" x="524" y="238" text-anchor="middle">2</text>
  <text class="t2" x="586" y="238" text-anchor="middle">3</text>
  <text class="t2" x="648" y="238" text-anchor="middle">4</text>
  <text class="t2" x="545" y="256" text-anchor="middle">x (share number)</text>
  <path class="s7" d="M40 202L292.96 18.4"/>
  <circle class="f7" cx="40" cy="202" r="4"/>
  <path class="s1" d="M40 166L319 44.5"/>
  <circle class="f1" cx="40" cy="166" r="4"/>
  <path class="s7" d="M40 130L319 89.5"/>
  <circle class="f7" cx="40" cy="130" r="4"/>
  <path class="s7" d="M40 94L319 134.5"/>
  <circle class="f7" cx="40" cy="94" r="4"/>
  <path class="s7" d="M40 58L319 179.5"/>
  <circle class="f7" cx="40" cy="58" r="4"/>
  <circle class="fa" cx="164" cy="112" r="6"/>
  <text x="164" y="150" text-anchor="middle">share 2</text>
  <path class="s1" d="M400 166L679 44.5"/>
  <circle class="fa" cx="524" cy="112" r="6"/>
  <circle class="fa" cx="648" cy="58" r="6"/>
  <circle class="f1" cx="400" cy="166" r="6"/>
  <text x="534" y="130">share 2</text>
  <text x="640" y="84">share 4</text>
  <text x="412" y="186">secret = f(0) = 3</text>
</svg>
<figcaption>A 2-of-n scheme drawn over the real numbers. The secret is the height at x = 0. One share lies on a line through every possible secret, so it carries no information; a second share fixes the line. Real schemes work modulo a prime, where all secrets are exactly equally likely.</figcaption>
</figure>

It is used to split root-CA and HSM master keys among custodians, to "unseal" HashiCorp Vault, and — generalized into threshold signatures — in multi-party cryptocurrency custody.

```python
import secrets

PRIME = 2**127 - 1   # a Mersenne prime; the field must exceed the secret

def split(secret: int, k: int, n: int, p: int = PRIME):
    coeffs = [secret] + [secrets.randbelow(p) for _ in range(k - 1)]
    def f(x):
        return sum(c * pow(x, i, p) for i, c in enumerate(coeffs)) % p
    return [(x, f(x)) for x in range(1, n + 1)]

def combine(shares, p: int = PRIME):
    secret = 0
    for i, (xi, yi) in enumerate(shares):
        num, den = 1, 1
        for j, (xj, _) in enumerate(shares):
            if i != j:
                num = num * xj % p
                den = den * (xj - xi) % p
        secret = (secret + yi * num * pow(den, -1, p)) % p
    return secret

shares = split(123456789, k=3, n=5)      # 3-of-5
assert combine(shares[:3]) == 123456789
assert combine([shares[0], shares[2], shares[4]]) == 123456789
```

## Common Failure Modes

Deployed cryptography rarely fails because an algorithm is broken; it fails in how it is used.

| Failure | Example | Mitigation |
|---------|---------|------------|
| Nonce/IV reuse | AES-GCM nonce repeated under one key; ECDSA nonce reuse (PS3) | Library-managed nonces, GCM-SIV, deterministic ECDSA or Ed25519 |
| Ciphertext or padding not authenticated | CBC padding oracles (POODLE, Lucky 13) | AEAD only |
| Weak randomness | Debian OpenSSL bug (2008) left 32,768 possible keys | OS CSPRNG; never seed from time or PIDs |
| Timing side channels | Early-exit MAC comparison; table-based AES | Constant-time comparison (`hmac.compare_digest`) and implementations |
| Poor key management | Keys in source code, never rotated | KMS/HSM, envelope encryption, rotation, secret scanning |
| Downgrade attacks | FREAK, Logjam forcing export-grade crypto | Remove legacy options; TLS 1.3 transcript protection |
| Fast password hashing | Unsalted SHA-1/MD5 password dumps | Argon2id / scrypt / bcrypt |
| Implementation bugs | Heartbleed (2014) read server memory | Memory-safe implementations, fuzzing, prompt patching |

## See also

- [Advanced Cryptography](../../advanced/cryptography/): reductions, formal zero-knowledge definitions and post-quantum theory
- [Foundations & Research](operations-and-response.html): what a security proof promises, and multi-party computation
- [Application Security](application-and-cloud-security.html): tokens, sessions, and where encryption meets application code
- [Networking: Performance & Security](../networking/performance-and-security.html): VPNs and network-layer protection
- [Quantum Computing](../quantumcomputing.html): the hardware behind the post-quantum threat
